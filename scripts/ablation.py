#!/usr/bin/env python3
"""在 IC-ThermBench 某个 split 上复现"基线 + 三阶段消融"对照表。

``docs/s2_experiment_report.md`` §5.3 的每个数字都出自本脚本：

    baseline 0a  常数场（该 split 的像素均值）
    baseline 0b  每样本空间均值
    A            Parent FNO only          (best_global.pt)
    B            Parent + Refiner         (best_local_pretrain.pt, use_condition=False)
    C            Parent + Refiner + 条件   (best_ms_hto.pt,          use_condition=True)

注意：``best_global.pt`` 的 ``model_state`` 只含 Parent 子模块的参数（无 ``parent.`` 前缀），
所以 A 行单独构造模型并加载 Parent，而不是走 ``load_checkpoint``（后者要求完整权重）。

用法：

    python3 scripts/ablation.py --data-root train_data/s2 --scope level2 --split test \\
        --checkpoint-dir outputs/level2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from ms_hto.data.ic_thermbench import (
    MatThermalDataset,
    resolve_dataset_dir,
    split_indices,
)
from ms_hto.models.ms_hto import MSHTO
from ms_hto.training import (
    choose_device,
    configure_model_level,
    evaluate_full_model,
    evaluate_parent,
    load_checkpoint,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PIXEL_BASELINE_LIMIT = 8192  # 逐像素基线最多读这么多帧，避免一次性把整个 split 读进内存


def _metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    error = prediction - truth
    return {
        "mae_K": float(np.abs(error).mean()),
        "rmse_K": float(np.sqrt(np.square(error).mean())),
        "max_abs_error_K": float(np.abs(error).max()),
    }


def _pixel_baselines(
    directory: Path, scope: str, split: str
) -> list[tuple[str, dict[str, float]]]:
    output_path = next(
        path for path in directory.glob("*.mat") if "output" in path.name.lower()
    )
    with h5py.File(output_path, "r") as file:
        total = file["data"].shape[0]
        indices = split_indices(total, scope, split)[:PIXEL_BASELINE_LIMIT]
        fields = np.asarray(file["data"][indices][:, 0], dtype=np.float32)
    pixels = fields.reshape(fields.shape[0], -1)
    spatial_mean = np.repeat(
        pixels.mean(axis=1, keepdims=True), pixels.shape[1], axis=1
    )
    constant = np.full_like(pixels, float(pixels.mean()))
    return [
        ("baseline: constant field", _metrics(constant, pixels)),
        ("baseline: per-sample spatial mean", _metrics(spatial_mean, pixels)),
    ]


def _loader(
    directory: Path,
    scope: str,
    split: str,
    standardizer,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, MatThermalDataset]:
    dataset = MatThermalDataset(directory, scope, split, standardizer=standardizer)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return loader, dataset


def build_parent_only(
    parent_state: dict, standardizer: "ICStandardizer", device: torch.device
) -> MSHTO:
    """用 ``best_global.pt`` 的内容重建「只有 Parent」的模型。

    ``level_branch=True`` 时，``predict_parent`` 的组合输出需要
    ``level_std`` / ``residual_std`` 才能把 ``(电平, 去均值残差场)`` 换回物理温度，
    所以必须像 ``load_checkpoint`` 那样调用 ``configure_model_level``，否则 A 行直接抛异常。
    """
    model = MSHTO(**parent_state["model_config"]).to(device)
    model.parent.load_state_dict(parent_state["model_state"])
    configure_model_level(model, standardizer)
    return model.eval()


def main() -> int:
    parser = argparse.ArgumentParser(description="IC-ThermBench 基线与三阶段消融对照")
    parser.add_argument(
        "--checkpoint-dir", default=str(PROJECT_ROOT / "outputs" / "level2")
    )
    parser.add_argument(
        "--data-root", default=str(PROJECT_ROOT / "train_data" / "s2")
    )
    parser.add_argument(
        "--scope", choices=("level2", "level3", "level4", "level5"), default="level2"
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    device = choose_device(args.device)
    directory = resolve_dataset_dir(args.data_root, args.scope)
    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()

    rows = _pixel_baselines(directory, args.scope, args.split)

    # A. 只有 Parent：best_global.pt 里存的是 Parent 子模块的 state_dict
    _, standardizer, _ = load_checkpoint(
        checkpoint_dir / "best_local_pretrain.pt", device
    )
    parent_state = torch.load(
        checkpoint_dir / "best_global.pt", map_location=device, weights_only=False
    )
    parent_only = build_parent_only(parent_state, standardizer, device)
    loader, dataset = _loader(
        directory, args.scope, args.split, standardizer, args.batch_size, args.num_workers
    )
    rows.append(
        (
            "A. Parent FNO only",
            evaluate_parent(parent_only, loader, standardizer, device),
        )
    )

    # B. 完整模型，但不给 Parent 条件
    model, standardizer, _ = load_checkpoint(
        checkpoint_dir / "best_local_pretrain.pt", device
    )
    loader, dataset = _loader(
        directory, args.scope, args.split, standardizer, args.batch_size, args.num_workers
    )
    rows.append(
        (
            "B. Parent + Refiner (no condition)",
            evaluate_full_model(model, loader, standardizer, device, use_condition=False),
        )
    )

    # C. 完整模型 + Parent 条件（最终权重）
    model, standardizer, checkpoint = load_checkpoint(
        checkpoint_dir / "best_ms_hto.pt", device
    )
    loader, dataset = _loader(
        directory, args.scope, args.split, standardizer, args.batch_size, args.num_workers
    )
    rows.append(
        (
            "C. Parent + Refiner + condition",
            evaluate_full_model(model, loader, standardizer, device, use_condition=True),
        )
    )

    print(
        f"scope={args.scope} split={args.split} samples={len(dataset)} "
        f"checkpoint_dir={checkpoint_dir}"
    )
    print(
        f"best_ms_hto.pt: stage={checkpoint.get('stage')} epoch={checkpoint.get('epoch')}"
    )
    print("| variant                            |   MAE K |  RMSE K | max abs K |")
    print("|------------------------------------|---------|---------|-----------|")
    for name, metrics in rows:
        print(
            f"| {name:<34} | {metrics['mae_K']:7.3f} | {metrics['rmse_K']:7.3f} "
            f"| {metrics['max_abs_error_K']:9.2f} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
