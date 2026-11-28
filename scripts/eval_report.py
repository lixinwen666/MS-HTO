#!/usr/bin/env python3
"""在 IC-ThermBench 某个 split 上生成可复查的评估产物。

``ms-hto evaluate`` 只写出一个聚合的 ``metrics.json``（MAE/RMSE/最大误差），
复查时没法看单个样本、也没法画图。本脚本额外落盘三份文件：

    <output>/per_sample.csv     逐样本 MAE / RMSE / 最大误差 / 热点温度误差
    <output>/eval_samples.npz   若干样本的功率输入、真值、预测（直接喂给绘图脚本）
    <output>/summary.json       聚合指标 + 逐样本误差分布（p50/p90/p99/最差样本）

用法示例：

    python3 scripts/eval_report.py \\
        --checkpoint outputs/level2/best_ms_hto.pt \\
        --data-root train_data/s2 \\
        --scope level2 \\
        --split test \\
        --output outputs/level2/eval_report
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ms_hto.data.ic_thermbench import MatThermalDataset, resolve_dataset_dir
from ms_hto.training import choose_device, is_parent_only_state, load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _percentiles(values: np.ndarray) -> dict[str, float]:
    return {f"p{p}": float(np.percentile(values, p)) for p in (50, 90, 95, 99, 100)}


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 IC-ThermBench 逐样本评估报告")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "train_data" / "s2"))
    parser.add_argument(
        "--scope", choices=("level2", "level3", "level4", "level5"), default="level2"
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--dump-samples", type=int, default=128,
        help="写入 npz 的样本数（默认 128，0 表示不写 npz）",
    )
    parser.add_argument(
        "--output", default="outputs/level2/eval_report",
        help="产物目录（默认 outputs/level2/eval_report）",
    )
    args = parser.parse_args()

    device = choose_device(args.device)
    model, standardizer, checkpoint = load_checkpoint(args.checkpoint, device)
    parent_only = is_parent_only_state(checkpoint["model_state"])
    directory = resolve_dataset_dir(args.data_root, args.scope)
    dataset = MatThermalDataset(directory, args.scope, args.split, standardizer=standardizer)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    input_mean = standardizer.input_mean.view(-1, 1, 1)
    input_std = standardizer.input_std.view(-1, 1, 1)
    rows: list[dict[str, object]] = []
    dumped: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    absolute_sum = 0.0
    square_sum = 0.0
    max_absolute = 0.0
    pixels = 0

    model.eval()
    with torch.inference_mode():
        for inputs, target in loader:
            inputs = inputs.to(device)
            target = target.to(device)
            prediction = standardizer.denormalize_target(
                (
                    model.predict_parent(inputs)
                    if parent_only
                    else model(inputs, use_condition=True)
                ).squeeze(1)
            )
            truth = standardizer.denormalize_target(target)
            error = prediction - truth
            absolute_sum += float(error.abs().sum().item())
            square_sum += float(error.square().sum().item())
            max_absolute = max(max_absolute, float(error.abs().max().item()))
            pixels += error.numel()

            sample_abs = error.abs().flatten(1)
            sample_sq = error.square().flatten(1)
            for offset in range(error.shape[0]):
                flat_truth = truth[offset].flatten()
                hotspot = int(flat_truth.argmax())
                rows.append(
                    {
                        "index": int(dataset.indices[len(rows)]),
                        "mae_K": float(sample_abs[offset].mean().item()),
                        "rmse_K": float(sample_sq[offset].mean().sqrt().item()),
                        "max_abs_error_K": float(sample_abs[offset].max().item()),
                        "target_mean_K": float(truth[offset].mean().item()),
                        "target_max_K": float(flat_truth[hotspot].item()),
                        "target_min_K": float(truth[offset].min().item()),
                        "pred_max_K": float(prediction[offset].max().item()),
                        "hotspot_pred_K": float(prediction[offset].flatten()[hotspot].item()),
                        "hotspot_error_K": float(error[offset].flatten()[hotspot].item()),
                    }
                )
            if args.dump_samples > 0 and len(dumped) < args.dump_samples:
                raw_inputs = inputs * input_std.to(device) + input_mean.to(device)
                for offset in range(error.shape[0]):
                    if len(dumped) >= args.dump_samples:
                        break
                    dumped.append(
                        (
                            raw_inputs[offset].cpu().numpy().astype(np.float32),
                            truth[offset].cpu().numpy().astype(np.float32),
                            prediction[offset].cpu().numpy().astype(np.float32),
                        )
                    )

    csv_path = output_dir / "per_sample.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {
                key: f"{value:.6f}" if isinstance(value, float) else value
                for key, value in row.items()
            }
            for row in rows
        )

    npz_path: Path | None = None
    if dumped:
        npz_path = output_dir / "eval_samples.npz"
        np.savez_compressed(
            npz_path,
            power=np.stack([item[0] for item in dumped]),
            target=np.stack([item[1] for item in dumped]),
            prediction=np.stack([item[2] for item in dumped]),
            index=np.array([row["index"] for row in rows[: len(dumped)]], dtype=np.int64),
        )

    sample_mae = np.array([float(row["mae_K"]) for row in rows])
    sample_rmse = np.array([float(row["rmse_K"]) for row in rows])
    hotspot_error = np.array([float(row["hotspot_error_K"]) for row in rows])
    worst = int(sample_mae.argmax())
    summary = {
        "scope": args.scope,
        "split": args.split,
        "samples": len(rows),
        "data_directory": str(directory),
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "checkpoint_stage": checkpoint.get("stage"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "metrics": {
            "mae_K": absolute_sum / pixels,
            "rmse_K": (square_sum / pixels) ** 0.5,
            "max_abs_error_K": max_absolute,
        },
        "per_sample_mae_K": _percentiles(sample_mae),
        "per_sample_rmse_K": _percentiles(sample_rmse),
        "hotspot_error_K": _percentiles(hotspot_error),
        "worst_sample": rows[worst],
        "artifacts": {
            "per_sample_csv": str(csv_path),
            "samples_npz": str(npz_path) if npz_path else None,
        },
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
