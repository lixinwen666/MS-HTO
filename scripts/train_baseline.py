#!/usr/bin/env python3
"""训练并评估一个「零分解」外部基线（全分辨率 FNO / 全图 U-Net）。

这是 ``docs/s2_experiment_report.md`` §11.13 的实现：协议与 MS-HTO 的 Child
阶段逐项对齐（同一份数据划分、同一份标准化统计、同一个归一化空间 MSE、
同一条「按 val RMSE 留最优」规则），只是**没有 Parent/Child 分解**。

用法：

    # 全分辨率 FNO（modes=20, width=32 → 3,282,305 参数）
    python3 scripts/train_baseline.py --arch fno_full --scope level2 \
        --data-root train_data/s2 --output outputs/level2_baseline_fno --epochs 30

    # 全图 3 尺度 U-Net（base=80 → 2,944,641 参数）
    python3 scripts/train_baseline.py --arch unet_full --scope level2 \
        --data-root train_data/s2 --output outputs/level2_baseline_unet --epochs 30

    # FNO + U-Net 并行残差：T = FNO(x) + UNet(x)（默认 → 3,151,682 参数）
    python3 scripts/train_baseline.py --arch fno_unet_parallel --scope level2 \
        --data-root train_data/s2 --output outputs/level2_baseline_parallel --epochs 30

    # SAU-FNO（DAC 2025，U-Net 逐层旁路 + 自注意力；默认 → 3,162,447 参数）
    python3 scripts/train_baseline.py --arch sau_fno --scope level2 \
        --data-root train_data/s2 --output outputs/level2_baseline_sau_fno --epochs 200 \
        --lr-scheduler cosine --snapshot-epochs 100,150,200

产物：``best.pt`` / ``history.csv`` / ``normalization.json`` / ``run_config.json``
/ ``test_metrics.json``（``--no-eval-test`` 可跳过最后一步）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ms_hto.baselines import (
    evaluate_baseline,
    load_baseline_checkpoint,
    train_baseline,
)
from ms_hto.data.ic_thermbench import (
    MatThermalDataset,
    compute_standardizer,
    resolve_dataset_dir,
)
from ms_hto.models.baselines import (
    BASELINE_ARCHITECTURES,
    baseline_config,
    baseline_parameters,
    build_baseline,
)
from ms_hto.training import choose_device, set_seed

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _loaders(
    data_directory: Path,
    scope: str,
    standardizer,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    def make(split: str, shuffle: bool) -> DataLoader:
        dataset = MatThermalDataset(
            data_directory, scope, split, standardizer=standardizer
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=num_workers > 0,
        )

    return make("train", True), make("val", False), make("test", False)


def main() -> int:
    parser = argparse.ArgumentParser(description="train a no-decomposition baseline")
    parser.add_argument("--arch", choices=BASELINE_ARCHITECTURES, required=True)
    parser.add_argument("--scope", choices=("level2", "level3", "level4"), default="level2")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lr-scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--snapshot-epochs",
        type=str,
        default="",
        help="逗号分隔的 epoch 编号，额外保存 epoch{N}.pt（例如 30,60）",
    )
    parser.add_argument("--no-eval-test", action="store_true")
    # 架构参数：默认值就是 §11.13 里对齐到 3.15M 的那组
    # （fno_full: width/modes/layers；unet_full: base-channels/scales；
    #   fno_unet_parallel 同时用 width/modes/layers + base-channels/scales）
    parser.add_argument(
        "--width", type=int, default=None, help="fno_full / fno_unet_parallel: 隐层宽度"
    )
    parser.add_argument(
        "--modes", type=int, default=None, help="fno_full / fno_unet_parallel: 谱模态数"
    )
    parser.add_argument(
        "--layers", type=int, default=None, help="fno_full / fno_unet_parallel: 谱卷积层数"
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=None,
        help="unet_full / fno_unet_parallel: 第一级通道数",
    )
    parser.add_argument(
        "--scales", type=int, default=None, help="unet_full / fno_unet_parallel: 尺度数"
    )
    # SAU-FNO（DAC 2025, arXiv:2510.15968）专用：论文结构 = [L, M, 投影层数]
    parser.add_argument(
        "--fourier-layers", type=int, default=None, help="sau_fno: L，纯 Fourier 层数"
    )
    parser.add_argument(
        "--unet-layers", type=int, default=None, help="sau_fno: M，U-Fourier 层数"
    )
    parser.add_argument(
        "--bypass-base", type=int, default=None, help="sau_fno: 层内 U-Net 第一级通道"
    )
    parser.add_argument(
        "--bypass-levels", type=int, default=None, help="sau_fno: 层内 U-Net 尺度数"
    )
    parser.add_argument(
        "--projection-layers", type=int, default=None, help="sau_fno: 投影层数"
    )
    parser.add_argument(
        "--attention-dim", type=int, default=None, help="sau_fno: Q/K/V 的通道数 d"
    )
    parser.add_argument(
        "--attention-chunk", type=int, default=None, help="sau_fno: 注意力分块大小"
    )
    parser.add_argument(
        "--no-attention", action="store_true", help="sau_fno: 去掉自注意力（退化为 U-FNO）"
    )
    parser.add_argument(
        "--no-attention-residual",
        action="store_true",
        help="sau_fno: 复现论文 Eq.(10) 的字面形式（注意力块不加残差）",
    )
    parser.add_argument(
        "--no-coordinates",
        action="store_true",
        help="sau_fno: 不拼 (x,y) 坐标通道",
    )
    args = parser.parse_args()

    data_root = (
        Path(args.data_root).expanduser().resolve()
        if args.data_root
        else PROJECT_ROOT / "train_data" / f"s{args.scope[-1]}"
    )
    data_directory = resolve_dataset_dir(data_root, args.scope)
    output_directory = Path(args.output).expanduser().resolve()
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {output_directory}; choose a fresh path"
        )
    output_directory.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    set_seed(args.seed)

    standardizer = compute_standardizer(data_directory, args.scope)
    standardizer.save(output_directory / "normalization.json")
    train_loader, val_loader, test_loader = _loaders(
        data_directory,
        args.scope,
        standardizer,
        args.batch_size,
        args.num_workers,
        device,
    )
    in_channels = MatThermalDataset(
        data_directory, args.scope, "train"
    ).input_channels
    if args.arch == "fno_full":
        kwargs = {
            "width": 32 if args.width is None else args.width,
            "modes": 20 if args.modes is None else args.modes,
            "layers": 4 if args.layers is None else args.layers,
        }
    elif args.arch == "unet_full":
        kwargs = {
            "base_channels": 80 if args.base_channels is None else args.base_channels,
            "scales": 3 if args.scales is None else args.scales,
        }
    elif args.arch == "fno_unet_parallel":
        # 默认 (20, 8, 4) + base 80 → 3,151,682 参数
        kwargs = {
            "fno_width": 20 if args.width is None else args.width,
            "fno_modes": 8 if args.modes is None else args.modes,
            "fno_layers": 4 if args.layers is None else args.layers,
            "unet_base_channels": 80 if args.base_channels is None else args.base_channels,
            "unet_scales": 3 if args.scales is None else args.scales,
        }
    else:  # sau_fno：默认 width=48, modes=12, L=2, M=2, bypass=31 → 3,162,447 参数
        kwargs = {
            key: value
            for key, value in {
                "width": args.width,
                "modes": args.modes,
                "fourier_layers": args.fourier_layers,
                "unet_layers": args.unet_layers,
                "bypass_base": args.bypass_base,
                "bypass_levels": args.bypass_levels,
                "projection_layers": args.projection_layers,
                "attention_dim": args.attention_dim,
                "attention_chunk": args.attention_chunk,
            }.items()
            if value is not None
        }
        if args.no_attention:
            kwargs["attention"] = False
        if args.no_attention_residual:
            kwargs["attention_residual"] = False
        if args.no_coordinates:
            kwargs["use_coordinates"] = False
    model = build_baseline(args.arch, in_channels, **kwargs).to(device)
    snapshots = tuple(
        int(value) for value in args.snapshot_epochs.split(",") if value.strip()
    )

    print(f"arch: {args.arch} | config: {baseline_config(model)}", flush=True)
    print(f"parameters: {baseline_parameters(model):,}", flush=True)
    print(f"data: {data_directory} | device: {device}", flush=True)
    (output_directory / "run_config.json").write_text(
        json.dumps(
            {
                "arch": args.arch,
                "scope": args.scope,
                "data_directory": str(data_directory),
                "device": str(device),
                "model": baseline_config(model),
                "parameters": baseline_parameters(model),
                "training": {
                    "batch_size": args.batch_size,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "lr_scheduler": args.lr_scheduler,
                    "epochs": args.epochs,
                    "num_workers": args.num_workers,
                    "seed": args.seed,
                    "snapshot_epochs": list(snapshots),
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    best_path = train_baseline(
        model,
        train_loader,
        val_loader,
        standardizer,
        device,
        output_directory,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        lr_scheduler=args.lr_scheduler,
        snapshot_epochs=snapshots,
    )
    print(f"best checkpoint: {best_path}", flush=True)

    if args.no_eval_test:
        return 0
    model, standardizer, checkpoint = load_baseline_checkpoint(best_path, device)
    metrics = evaluate_baseline(model, test_loader, standardizer, device)
    payload = {
        "arch": args.arch,
        "parameters": baseline_parameters(model),
        "checkpoint": str(best_path),
        "epoch": checkpoint["epoch"],
        "stage": checkpoint["stage"],
        "scope": args.scope,
        "split": "test",
        **{name: float(value) for name, value in metrics.items()},
    }
    (output_directory / "test_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"test | MAE {metrics['mae_K']:.4f} K | RMSE {metrics['rmse_K']:.4f} K "
        f"| max abs {metrics['max_abs_error_K']:.2f} K",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
