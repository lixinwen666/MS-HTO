#!/usr/bin/env python3
"""把一个（或多个）检查点的测试误差拆成「电平（DC）」与「形状」两项。

``MSE`` 严格可加（不是近似）：

    MSE_total = MSE_level + MSE_shape
    MSE_level = mean((mean_i p - mean_i t)^2)          # 逐样本均值误差
    MSE_shape = mean(((p - mean p) - (t - mean t))^2)  # 去均值后的场误差

因此 ``RMSE_total^2 = level_RMSE^2 + shape_RMSE^2``，可以直接读「平方误差里有多少
是电平造成的」（``dc_share``）。这正是 ``level_branch`` 要打的目标：训练集划分上
S2 的电平占了信号能量的 59.1%（``level_std=15.18 K`` / ``target_std=19.74 K``），只看总 RMSE
无法判断改进来自哪一半。打开 ``level_branch`` 的检查点还会额外报告 ``headMAE``：
只跑主干、不经过 Refiner 的电平头对真值均值的误差，用来区分「电平头没学好」
和「场分支把电平带歪了」。

除均值/方差外，每个 run 还给出三组诊断：

* ``level_p50/p90/p99/max_K`` 与 ``level_frac_over_0p5_K``：逐样本 ``|电平误差|`` 的
  分位数与尾部占比——MAE 上升但 RMSE 下降时，看这里就知道是「少量大偏差」变成了
  「更多小偏差」；
* ``level_slope`` / ``level_corr``：逐样本「预测电平 ~ 真值电平」的回归斜率与相关系数，
  ``slope < 1`` 表示把电平往均值压（收缩），可以区分「没学到」与「学到了但幅度不够」；
* ``level_head_slope`` / ``level_head_corr``（仅 ``level_branch``）：同口径的电平头版本。

用法示例（A/B 两个检查点并排）：

    python3 scripts/level_ab_report.py \\
        --checkpoint outputs/level2_parentbig_fullinj/best_ms_hto.pt \\
        --checkpoint outputs/level2_ab_level_seed42/best_ms_hto.pt \\
        --data-root train_data/s2 --scope level2 --split test \\
        --json outputs/level2_ab_level_branch.json

``--checkpoint`` 同时接受 **MS-HTO 检查点**与 **零分解基线检查点**
（`ms_hto.models.baselines`，``model_config`` 里带 ``arch`` 键），因此可以
把「全分辨率 FNO / 全图 U-Net」直接放进同一张电平-形状分解表（§11.13）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ms_hto.baselines import load_baseline_checkpoint
from ms_hto.data.ic_thermbench import MatThermalDataset, resolve_dataset_dir
from ms_hto.training import choose_device, is_parent_only_state, load_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_any_checkpoint(
    path: str | Path, device: torch.device
) -> tuple[torch.nn.Module, object, dict, str]:
    """同时支持 MS-HTO 与零分解基线检查点，返回 ``(model, standardizer, ckpt, kind)``。

    ``kind`` 为 ``"ms_hto"`` 或 ``"baseline"``。基线检查点的 ``model_config`` 带
    ``arch`` 键（见 `ms_hto.models.baselines`），据此分流；两条路径都不会静默
    加载错模型。
    """
    checkpoint = torch.load(
        Path(path).expanduser(), map_location=device, weights_only=False
    )
    config = checkpoint.get("model_config") if isinstance(checkpoint, dict) else None
    if isinstance(config, dict) and "arch" in config:
        model, standardizer, checkpoint = load_baseline_checkpoint(path, device)
        return model, standardizer, checkpoint, "baseline"
    model, standardizer, checkpoint = load_checkpoint(path, device)
    return model, standardizer, checkpoint, "ms_hto"


def decompose_level_error(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, float]:
    """``(N,H,W)`` 的预测/真值 → 电平与形状两项指标（单位 K）。"""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction/target shape mismatch: {prediction.shape} vs {target.shape}"
        )
    axis = tuple(range(1, prediction.ndim))
    error = prediction - target
    level_error = prediction.mean(axis=axis) - target.mean(axis=axis)
    shape_error = (prediction - prediction.mean(axis=axis, keepdims=True)) - (
        target - target.mean(axis=axis, keepdims=True)
    )
    total_mse = float(np.mean(np.square(error)))
    level_mse = float(np.mean(np.square(level_error)))
    shape_mse = float(np.mean(np.square(shape_error)))
    level_abs = np.abs(level_error)
    predicted_level = prediction.mean(axis=axis)
    true_level = target.mean(axis=axis)
    return {
        "mae_K": float(np.mean(np.abs(error))),
        "rmse_K": float(np.sqrt(total_mse)),
        "level_mae_K": float(np.mean(level_abs)),
        "level_rmse_K": float(np.sqrt(level_mse)),
        "level_bias_K": float(np.mean(level_error)),
        "level_slope": _slope(predicted_level, true_level),
        "level_corr": _pearson(predicted_level, true_level),
        "level_p50_K": float(np.percentile(level_abs, 50)),
        "level_p90_K": float(np.percentile(level_abs, 90)),
        "level_p99_K": float(np.percentile(level_abs, 99)),
        "level_max_K": float(level_abs.max()),
        "level_frac_over_0p5_K": float(np.mean(level_abs > 0.5)),
        "shape_mae_K": float(np.mean(np.abs(shape_error))),
        "shape_rmse_K": float(np.sqrt(shape_mse)),
        "dc_share": level_mse / total_mse if total_mse > 0 else 0.0,
    }


def _slope(predicted: np.ndarray, truth: np.ndarray) -> float:
    """``predicted = a + b * truth`` 的最小二乘斜率 ``b``（收缩诊断）。"""
    variance = float(np.var(truth))
    if variance == 0.0:
        return float("nan")
    return float(np.cov(predicted, truth, bias=True)[0, 1] / variance)


def _pearson(predicted: np.ndarray, truth: np.ndarray) -> float:
    predicted = predicted - predicted.mean()
    truth = truth - truth.mean()
    denominator = float(np.sqrt(np.sum(predicted**2) * np.sum(truth**2)))
    if denominator == 0.0:
        return float("nan")
    return float(np.sum(predicted * truth) / denominator)


def _infer(
    checkpoint_path: str,
    directory: Path,
    scope: str,
    split: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> tuple[dict[str, float], dict[str, object]]:
    model, standardizer, checkpoint, kind = load_any_checkpoint(checkpoint_path, device)
    parent_only = kind == "ms_hto" and is_parent_only_state(checkpoint["model_state"])
    level_branch = bool(getattr(model, "level_branch", False))
    dataset = MatThermalDataset(directory, scope, split, standardizer=standardizer)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    head_levels: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for inputs, target in loader:
            inputs = inputs.to(device)
            if parent_only:
                prediction = model.predict_parent(inputs)
            elif kind == "baseline":
                prediction = model(inputs)
            else:
                prediction = model(inputs, use_condition=True)
            predictions.append(
                standardizer.denormalize_target(prediction.squeeze(1)).cpu().numpy()
            )
            targets.append(standardizer.denormalize_target(target).cpu().numpy())
            if level_branch:
                # 只跑主干取电平头，用来把「电平头好不好」和「场分支好不好」分开
                head_levels.append(
                    (
                        standardizer.level_mean
                        + standardizer.level_std
                        * model.predict_level(inputs).reshape(-1)
                    )
                    .cpu()
                    .numpy()
                )
    truth = np.concatenate(targets)
    metrics = decompose_level_error(np.concatenate(predictions), truth)
    if head_levels:
        head_level = np.concatenate(head_levels)
        truth_level = truth.mean(axis=(1, 2))
        head_error = head_level - truth_level
        metrics["level_head_mae_K"] = float(np.mean(np.abs(head_error)))
        metrics["level_head_rmse_K"] = float(np.sqrt(np.mean(np.square(head_error))))
        metrics["level_head_bias_K"] = float(np.mean(head_error))
        metrics["level_head_slope"] = _slope(head_level, truth_level)
        metrics["level_head_corr"] = _pearson(head_level, truth_level)
    info = {
        "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
        "stage": checkpoint.get("stage"),
        "epoch": checkpoint.get("epoch"),
        "kind": kind,
        "arch": checkpoint["model_config"].get("arch", "ms_hto"),
        "parameters": int(
            sum(parameter.numel() for parameter in model.parameters())
        ),
        "level_branch": bool(checkpoint["model_config"].get("level_branch", False)),
        "parent_only_state": parent_only,
        "samples": int(truth.shape[0]),
    }
    return metrics, info


def main() -> int:
    parser = argparse.ArgumentParser(description="电平 / 形状误差分解报告")
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="可重复；多个检查点会并排比较（第一个作为基准算相对变化）",
    )
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "train_data" / "s2"))
    parser.add_argument(
        "--scope", choices=("level2", "level3", "level4", "level5"), default="level2"
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--json", help="把逐检查点结果写成 JSON")
    args = parser.parse_args()

    device = choose_device(args.device)
    directory = resolve_dataset_dir(args.data_root, args.scope)
    rows = []
    for checkpoint_path in args.checkpoint:
        metrics, info = _infer(
            checkpoint_path,
            directory,
            args.scope,
            args.split,
            device,
            args.batch_size,
            args.num_workers,
        )
        rows.append({"name": Path(checkpoint_path).parent.name, **info, **metrics})

    print(f"== {args.scope} / {args.split}  ({directory})")
    print(
        f"{'run':<32} {'params':>10} {'MAE':>7} {'RMSE':>7} {'lvlMAE':>7} "
        f"{'lvlRMSE':>8} {'shapeRMSE':>9} {'bias':>7} {'DC%':>6} {'slope':>6} "
        f"{'headMAE':>8}"
    )
    for row in rows:
        head = row.get("level_head_mae_K")
        head_text = "-" if head is None else f"{head:8.4f}"
        print(
            f"{row['name']:<32} {row['parameters']:10,d} {row['mae_K']:7.4f} "
            f"{row['rmse_K']:7.4f} "
            f"{row['level_mae_K']:7.4f} {row['level_rmse_K']:8.4f} "
            f"{row['shape_rmse_K']:9.4f} {row['level_bias_K']:+7.3f} "
            f"{100 * row['dc_share']:6.1f} {row['level_slope']:6.3f} {head_text:>8}"
        )
    if any("level_head_mae_K" in row for row in rows):
        print("   headMAE = 电平头（predict_level，不经过 Refiner）对真值均值的 MAE")
    print(
        "   slope   = 逐样本「预测电平 ~ 真值电平」的回归斜率，1.0 为无收缩；"
        "<1 表示把电平往均值压"
    )

    if len(rows) > 1:
        first, last = rows[0], rows[-1]
        for key, label in (
            ("rmse_K", "RMSE"),
            ("level_rmse_K", "电平 RMSE"),
            ("shape_rmse_K", "形状 RMSE"),
            ("mae_K", "MAE"),
        ):
            change = (
                100 * (last[key] / first[key] - 1.0) if first[key] else float("nan")
            )
            print(
                f"   {label:<10} {first[key]:.4f} → {last[key]:.4f} K ({change:+.1f}%)"
                f"   [Δ={last[key] - first[key]:+.4f} K]"
            )

    if args.json:
        output_path = Path(args.json).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {
                    "scope": args.scope,
                    "split": args.split,
                    "data_directory": str(directory),
                    "runs": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
