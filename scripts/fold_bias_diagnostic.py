#!/usr/bin/env python3
"""把 few-shot 的 query 误差拆成「系统性偏移」与「形状误差」两部分。

对每个 ``folds/<case>/best_ms_hto.pt`` 重新在 query（被留出 case 的全部样本）上推理，
用三种口径报 MAE：

    raw       原始预测（与 ``fold.json`` 的 ``full`` 一致）
    debiased  每个 fold 减掉一个常数（预测减真值的平均偏移，只用 1 个标量）
    centered  每个样本各自对齐均值（把自身的空间均值换成真值均值，等价于盲基线的口径）

``raw`` 与 ``debiased`` 差得多，说明误差主要是 case 级温度偏移；``centered`` 则衡量
「把温区告诉模型之后，形状还能预测得多准」。后两者用到 query 真值，属于 oracle 诊断。

用法示例：

    python3 scripts/fold_bias_diagnostic.py outputs/level5_few_shot_loco
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ms_hto.data.ic_thermbench import (
    MatThermalDataset,
    leave_one_case_out_indices,
    load_case_manifest,
    resolve_dataset_dir,
    sample_count,
)
from ms_hto.training import choose_device, load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _mae(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.abs(prediction - target).mean())


@torch.inference_mode()
def _collect(
    model, loader: DataLoader, standardizer, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        output = model(inputs, use_condition=True).squeeze(1)
        predictions.append(
            standardizer.denormalize_target(output).cpu().numpy().reshape(len(output), -1)
        )
        targets.append(
            standardizer.denormalize_target(target.to(device)).cpu().numpy().reshape(len(target), -1)
        )
    return np.concatenate(predictions), np.concatenate(targets)


def diagnose_fold(fold_dir: Path, directory: Path, scope: str, device: torch.device) -> dict:
    record = json.loads((fold_dir / "fold.json").read_text(encoding="utf-8"))
    settings = record["settings"]
    total = sample_count(directory)
    cases = load_case_manifest(directory, total=total)
    _, query = leave_one_case_out_indices(cases, fold_dir.name)
    model, standardizer, _ = load_checkpoint(fold_dir / record["best_checkpoint"], device)
    dataset = MatThermalDataset(directory, scope, "few_shot_query", standardizer, indices=query)
    loader = DataLoader(
        dataset,
        batch_size=int(settings["batch_size"]),
        shuffle=False,
        num_workers=int(settings["num_workers"]),
    )
    predictions, targets = _collect(model, loader, standardizer, device)
    bias = float((predictions - targets).mean())
    debiased = predictions - bias
    centered = predictions - predictions.mean(axis=1, keepdims=True) + targets.mean(
        axis=1, keepdims=True
    )
    return {
        "case": fold_dir.name,
        "samples": int(len(predictions)),
        "bias_K": bias,
        "raw_mae_K": _mae(predictions, targets),
        "debiased_mae_K": _mae(debiased, targets),
        "centered_mae_K": _mae(centered, targets),
        "target_mean_K": float(targets.mean()),
        "prediction_mean_K": float(predictions.mean()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="few-shot query 误差分解诊断")
    parser.add_argument("runs", nargs="+", help="ms-hto few-shot 的输出目录")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "train_data/s5"))
    parser.add_argument("--scope", default="level5")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", help="可选的 JSON 汇总路径")
    args = parser.parse_args()

    device = choose_device(args.device)
    directory = resolve_dataset_dir(args.data_root, args.scope)
    print("| run | fold | bias (pred-truth) | raw MAE | debiased MAE | centered MAE |")
    print("|" + "---|" * 6)
    results: dict[str, list[dict]] = {}
    for run in args.runs:
        run_dir = Path(run).expanduser().resolve()
        rows = []
        for fold_dir in sorted((run_dir / "folds").iterdir()):
            if not (fold_dir / "fold.json").is_file():
                continue
            row = diagnose_fold(fold_dir, directory, args.scope, device)
            rows.append(row)
            print(
                f"| {run_dir.name} | {row['case']} | {row['bias_K']:+.2f} K "
                f"| {row['raw_mae_K']:.3f} | {row['debiased_mae_K']:.3f} "
                f"| {row['centered_mae_K']:.3f} |",
                flush=True,
            )
        if rows:
            results[run_dir.name] = rows
            mean = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != "case"}
            print(
                f"| {run_dir.name} | mean | {mean['bias_K']:+.2f} K "
                f"| {mean['raw_mae_K']:.3f} | {mean['debiased_mae_K']:.3f} "
                f"| {mean['centered_mae_K']:.3f} |"
            )
    if args.output:
        target = Path(args.output).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
