#!/usr/bin/env python3
"""S5 的零样本下界：直接用别的档位（默认 S4）训练好的模型，逐 case 评 S5。

这是 leave-one-case-out 协议里「一步都不训练」的对照，和 ``fold_bias_diagnostic.py``
用的是同一套 query 划分，因此数字可以直接比较：

    zero-shot  模型原始预测（使用 checkpoint 自带的归一化统计量）
    constant   常数场 = checkpoint 的 ``target_mean``（看模型是否比「猜归一化中心」强）
    blind      每个样本自身的空间均值（输入盲基线）
    bias       mean(pred - truth)，配合 ``|bias| ≈ MAE`` 判断是否只是整场平移

用法示例：

    python3 scripts/s5_zeroshot_baseline.py --checkpoint outputs/level4_full30/best_ms_hto.pt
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


def evaluate_case(
    model, directory: Path, scope: str, case: str, standardizer, device: torch.device, batch_size: int
) -> dict:
    total = sample_count(directory)
    cases = load_case_manifest(directory, total=total)
    _, query = leave_one_case_out_indices(cases, case)
    dataset = MatThermalDataset(directory, scope, "few_shot_query", standardizer, indices=query)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    absolute: list[float] = []
    squared: list[float] = []
    constant: list[float] = []
    blind: list[float] = []
    bias: list[float] = []
    model.eval()
    with torch.inference_mode():
        for inputs, target in loader:
            inputs = inputs.to(device, non_blocking=True)
            output = model(inputs, use_condition=True).squeeze(1)
            prediction = standardizer.denormalize_target(output)
            truth = standardizer.denormalize_target(target.to(device))
            error = prediction - truth
            absolute.append(float(error.abs().mean()))
            squared.append(float((error**2).mean()))
            constant.append(float((standardizer.target_mean - truth).abs().mean()))
            blind.append(float((truth.mean(dim=(1, 2), keepdim=True) - truth).abs().mean()))
            bias.append(float(error.mean()))
    return {
        "case": case,
        "samples": len(dataset),
        "zero_shot_mae_K": float(np.mean(absolute)),
        "zero_shot_rmse_K": float(np.sqrt(np.mean(squared))),
        "constant_mae_K": float(np.mean(constant)),
        "blind_mae_K": float(np.mean(blind)),
        "bias_K": float(np.mean(bias)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="S5 零样本下界（逐 case）")
    parser.add_argument("--checkpoint", required=True, help="用于零样本推理的 checkpoint")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "train_data/s5"))
    parser.add_argument("--scope", default="level5")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", help="可选的 JSON 汇总路径")
    args = parser.parse_args()

    device = choose_device(args.device)
    directory = resolve_dataset_dir(args.data_root, args.scope)
    cases = sorted(set(load_case_manifest(directory, total=sample_count(directory))))
    model, standardizer, _ = load_checkpoint(args.checkpoint, device)
    print(f"checkpoint {args.checkpoint}")
    print(f"target_mean {standardizer.target_mean:.3f} K / target_std {standardizer.target_std:.3f} K")
    print("| case | zero-shot MAE | RMSE | constant MAE | blind MAE | bias |")
    print("|" + "---|" * 6)
    rows = []
    for case in cases:
        row = evaluate_case(model, directory, args.scope, case, standardizer, device, args.batch_size)
        rows.append(row)
        print(
            f"| {case} | {row['zero_shot_mae_K']:.3f} K | {row['zero_shot_rmse_K']:.3f} K "
            f"| {row['constant_mae_K']:.3f} K | {row['blind_mae_K']:.3f} K | {row['bias_K']:+.3f} K |",
            flush=True,
        )
    mean = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("zero_shot_mae_K", "zero_shot_rmse_K", "constant_mae_K", "blind_mae_K", "bias_K")
    }
    print(
        f"| **mean** | **{mean['zero_shot_mae_K']:.3f} K** | **{mean['zero_shot_rmse_K']:.3f} K** "
        f"| {mean['constant_mae_K']:.3f} K | {mean['blind_mae_K']:.3f} K | {mean['bias_K']:+.3f} K |"
    )
    if args.output:
        target = Path(args.output).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"checkpoint": args.checkpoint, "cases": rows, "mean": mean}
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
