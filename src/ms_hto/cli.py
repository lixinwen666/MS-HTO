from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ms_hto.data.ic_thermbench import (
    MatThermalDataset,
    compute_standardizer,
    input_channels,
    resolve_dataset_dir,
)
from ms_hto.few_shot import FewShotSettings, run_leave_one_case_out
from ms_hto.models.ms_hto import REFINER_ARCHITECTURES, MSHTO
from ms_hto.training import (
    choose_device,
    evaluate_full_model,
    evaluate_parent,
    is_parent_only_state,
    load_checkpoint,
    set_seed,
    train_pipeline,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "ic_thermbench_s2.json"
#: Child 换成图核网络的同一份 S2 预设（对齐 A/B：只有 ``refiner_arch`` 与
#: GNO 的宽度/分块不同，见 ``docs/s2_gno_child_report.md``）。
GNO_CONFIG = PROJECT_ROOT / "configs" / "ic_thermbench_s2_gno.json"


def _default_data_root(scope: str) -> Path:
    """仓库约定的数据位置：``train_data/s<N>/<scope>_steady``（见 README「准备数据」）。"""

    return PROJECT_ROOT / "train_data" / f"s{scope[-1]}"


def _default_output_dir(scope: str) -> Path:
    """默认把训练产物写进仓库内的 ``outputs/<scope>``，不依赖任何固定用户路径。"""

    return PROJECT_ROOT / "outputs" / scope


def _read_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError(f"configuration must be a JSON object: {config_path}")
    return config


def _loader(
    dataset: MatThermalDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def _train(args: argparse.Namespace) -> None:
    if args.scope == "level5":
        raise ValueError(
            "S5 is reserved for held-out evaluation in this prototype; train on S2-S4"
        )
    config = _read_config(args.config)
    if args.scope is not None:
        config["scope"] = args.scope
    for key, value in vars(args).items():
        if key in config and value is not None:
            config[key] = value
    # 「显式电平」开关不在预设 JSON 里也能用命令行打开
    if args.level_branch:
        config["level_branch"] = True
    if args.level_loss_weight is not None:
        config["level_loss_weight"] = args.level_loss_weight
    # Child 算子族也不在预设 JSON 里：命令行显式给值才覆盖
    if args.refiner_arch is not None:
        config["refiner_arch"] = args.refiner_arch
    if args.gno_layers is not None:
        config["gno_layers"] = args.gno_layers
    if args.gno_radius is not None:
        config["gno_radius"] = args.gno_radius
    scope = config["scope"]
    data_root = args.data_root or _default_data_root(scope)
    data_directory = resolve_dataset_dir(data_root, scope)
    output_value = args.output or str(_default_output_dir(scope))
    output_directory = Path(output_value).expanduser().resolve()
    if output_directory.exists() and any(output_directory.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {output_directory}; choose a fresh path"
        )
    output_directory.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    seed = int(config["seed"])
    set_seed(seed)
    print(f"scope: {scope}", flush=True)
    print(f"data: {data_directory}", flush=True)
    print(f"device: {device}", flush=True)
    train_unscaled = MatThermalDataset(data_directory, scope, "train")
    standardizer = compute_standardizer(data_directory, scope)
    if train_unscaled.input_channels != standardizer.input_channels:
        raise ValueError("input-channel count changed while computing statistics")
    standardizer.save(output_directory / "normalization.json")
    train_dataset = MatThermalDataset(
        data_directory, scope, "train", standardizer=standardizer
    )
    val_dataset = MatThermalDataset(
        data_directory, scope, "val", standardizer=standardizer
    )
    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    train_loader = _loader(
        train_dataset, batch_size, num_workers, device, shuffle=True
    )
    val_loader = _loader(val_dataset, batch_size, num_workers, device, shuffle=False)
    model = MSHTO(
        in_channels=train_dataset.input_channels,
        coarse_size=int(config["coarse_size"]),
        patch_size=int(config["patch_size"]),
        patch_overlap=int(config["patch_overlap"]),
        width=int(config["width"]),
        fno_modes=int(config["fno_modes"]),
        unet_base_channels=int(config["unet_base_channels"]),
        patch_batch_size=int(config["patch_batch_size"]),
        condition_injection=str(config.get("condition_injection", "bottleneck")),
        level_branch=bool(config.get("level_branch", False)),
        refiner_arch=str(config.get("refiner_arch", "unet")),
        gno_layers=int(config.get("gno_layers", 8)),
        gno_radius=int(config.get("gno_radius", 1)),
    ).to(device)
    gno_summary = (
        {"gno_layers": model.refiner.layers, "gno_radius": model.refiner.radius}
        if model.refiner_arch == "gno"
        else {}
    )
    run_config = {
        "scope": scope,
        "data_directory": str(data_directory),
        "output_directory": str(output_directory),
        "device": str(device),
        "model": {
            "in_channels": model.in_channels,
            "coarse_size": model.coarse_size,
            "patch_size": model.patch_size,
            "patch_overlap": model.patch_overlap,
            "width": int(config["width"]),
            "fno_modes": int(config["fno_modes"]),
            "unet_base_channels": int(config["unet_base_channels"]),
            "patch_batch_size": model.patch_batch_size,
            "condition_injection": model.refiner.condition_injection,
            "level_branch": model.level_branch,
            "refiner_arch": model.refiner_arch,
            "refiner_parameters": sum(p.numel() for p in model.refiner.parameters()),
            **gno_summary,
        },
        "training": {
            "batch_size": batch_size,
            "learning_rate": float(config["learning_rate"]),
            "weight_decay": float(config["weight_decay"]),
            "lr_scheduler": str(config.get("lr_scheduler", "none")),
            "level_loss_weight": float(config.get("level_loss_weight", 1.0)),
            "epochs_global": int(config["epochs_global"]),
            "epochs_local_pretrain": int(config["epochs_local_pretrain"]),
            "epochs_conditional": int(config["epochs_conditional"]),
            "num_workers": num_workers,
            "seed": seed,
        },
    }
    (output_directory / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    checkpoint = train_pipeline(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        standardizer=standardizer,
        device=device,
        output_dir=output_directory,
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        epochs_global=int(config["epochs_global"]),
        epochs_local_pretrain=int(config["epochs_local_pretrain"]),
        epochs_conditional=int(config["epochs_conditional"]),
        lr_scheduler=str(config.get("lr_scheduler", "none")),
        level_loss_weight=float(config.get("level_loss_weight", 1.0)),
    )
    print(f"best checkpoint: {checkpoint}", flush=True)


def _few_shot(args: argparse.Namespace) -> None:
    """S5 leave-one-case-out few-shot：每个 case 轮流当 query。"""
    config = _read_config(args.config)
    config["scope"] = args.scope or "level5"
    for key, value in vars(args).items():
        if key in config and value is not None:
            config[key] = value
    if getattr(args, "level_branch", False):
        config["level_branch"] = True
    if getattr(args, "refiner_arch", None) is not None:
        config["refiner_arch"] = args.refiner_arch
    if getattr(args, "gno_layers", None) is not None:
        config["gno_layers"] = args.gno_layers
    if getattr(args, "gno_radius", None) is not None:
        config["gno_radius"] = args.gno_radius
    scope = config["scope"]
    data_root = args.data_root or _default_data_root(scope)
    output_value = args.output or str(PROJECT_ROOT / "outputs" / f"{scope}_few_shot_loco")
    folds = None
    if args.folds:
        folds = [part.strip() for part in args.folds.split(",") if part.strip()]
        if not folds:
            raise ValueError("--folds must name at least one case")
    support_per_case = args.support_per_case
    if support_per_case is not None and support_per_case <= 0:
        support_per_case = None
    settings = FewShotSettings(
        epochs_global=int(config["epochs_global"]),
        epochs_local_pretrain=int(config["epochs_local_pretrain"]),
        epochs_conditional=int(config["epochs_conditional"]),
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        lr_scheduler=str(config.get("lr_scheduler", "none")),
        batch_size=int(config["batch_size"]),
        num_workers=int(config["num_workers"]),
        support_per_case=support_per_case,
        val_fraction=float(args.val_fraction),
        seed=int(config["seed"]),
        level_loss_weight=float(config.get("level_loss_weight", 1.0)),
    )
    model_config = {
        "coarse_size": int(config["coarse_size"]),
        "patch_size": int(config["patch_size"]),
        "patch_overlap": int(config["patch_overlap"]),
        "width": int(config["width"]),
        "fno_modes": int(config["fno_modes"]),
        "unet_base_channels": int(config["unet_base_channels"]),
        "patch_batch_size": int(config["patch_batch_size"]),
        "condition_injection": str(config.get("condition_injection", "bottleneck")),
        "level_branch": bool(config.get("level_branch", False)),
        "refiner_arch": str(config.get("refiner_arch", "unet")),
        "gno_layers": int(config.get("gno_layers", 8)),
        "gno_radius": int(config.get("gno_radius", 1)),
    }
    print(f"scope: {scope}", flush=True)
    print(f"data root: {Path(data_root).expanduser().resolve()}", flush=True)
    print(f"output: {Path(output_value).expanduser().resolve()}", flush=True)
    print(f"device: {choose_device(args.device)}", flush=True)
    if args.init_from:
        print(f"warm start: {args.init_from}", flush=True)
    if args.standardizer_from:
        print(f"normalization: {args.standardizer_from}", flush=True)
    run_leave_one_case_out(
        data_root=data_root,
        output_dir=output_value,
        scope=scope,
        settings=settings,
        model_config=model_config,
        folds=folds,
        device=args.device,
        init_from=args.init_from,
        standardizer_from=args.standardizer_from,
    )


def _evaluate(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    model, standardizer, checkpoint = load_checkpoint(args.checkpoint, device)
    parent_only = is_parent_only_state(checkpoint["model_state"])
    scope = args.scope
    data_directory = resolve_dataset_dir(args.data_root or _default_data_root(scope), scope)
    dataset = MatThermalDataset(
        data_directory,
        scope,
        args.split,
        standardizer=standardizer,
    )
    if dataset.input_channels != model.in_channels:
        raise ValueError(
            f"checkpoint expects {model.in_channels} channels but dataset has "
            f"{dataset.input_channels}"
        )
    loader = _loader(
        dataset,
        args.batch_size,
        args.num_workers,
        device,
        shuffle=False,
    )
    metrics = (
        evaluate_parent(model, loader, standardizer, device)
        if parent_only
        else evaluate_full_model(
            model,
            loader,
            standardizer,
            device,
            use_condition=True,
        )
    )
    result = {
        "scope": scope,
        "split": args.split,
        "samples": len(dataset),
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "checkpoint_stage": checkpoint.get("stage"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "evaluated": "parent" if parent_only else "full",
        "metrics": metrics,
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def _smoke_test(device_name: str) -> None:
    device = choose_device(device_name)
    values = torch.randn(2, 3, 32, 32, device=device)
    combinations = [
        (condition_injection, refiner_arch)
        for refiner_arch in REFINER_ARCHITECTURES
        for condition_injection in ("bottleneck", "full")
    ]
    for condition_injection, refiner_arch in combinations:
        model = MSHTO(
            in_channels=3,
            coarse_size=16,
            patch_size=16,
            patch_overlap=8,
            width=8,
            fno_modes=4,
            unet_base_channels=8,
            patch_batch_size=16,
            condition_injection=condition_injection,
            refiner_arch=refiner_arch,
            gno_layers=2,
        ).to(device)
        with torch.no_grad():
            parent = model.predict_parent(values)
            unconditioned = model(values, use_condition=False)
            conditioned = model(values, use_condition=True)
        if parent.shape != (2, 1, 32, 32):
            raise RuntimeError(f"unexpected parent shape: {tuple(parent.shape)}")
        if conditioned.shape != parent.shape or unconditioned.shape != parent.shape:
            raise RuntimeError("unexpected refined temperature shape")
        if not torch.isfinite(conditioned).all():
            raise RuntimeError("model produced non-finite values")
        if not torch.allclose(conditioned, unconditioned, atol=1e-6, rtol=1e-6):
            raise RuntimeError(
                "zero-initialized parent conditioning changed the initial output "
                f"({condition_injection}, {refiner_arch})"
            )
    print(
        f"MS-HTO smoke test passed on {device} "
        "(refiner_arch: unet, gno | condition_injection: bottleneck, full)",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ms-hto")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train the three-stage model")
    train_parser.add_argument(
        "--data-root",
        default=None,
        help=(
            "目录，含 levelN_steady/ 或直接放 .mat 对；默认 <仓库>/train_data/s<N>"
            "（见 README「准备数据」）"
        ),
    )
    train_parser.add_argument("--scope", choices=("level2", "level3", "level4", "level5"))
    train_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    train_parser.add_argument("--output")
    train_parser.add_argument("--device", default="auto")
    for option in (
        "coarse_size",
        "patch_size",
        "patch_overlap",
        "width",
        "fno_modes",
        "unet_base_channels",
        "patch_batch_size",
        "batch_size",
        "num_workers",
        "seed",
        "epochs_global",
        "epochs_local_pretrain",
        "epochs_conditional",
    ):
        train_parser.add_argument(f"--{option.replace('_', '-')}", type=int)
    train_parser.add_argument("--learning-rate", type=float)
    train_parser.add_argument("--weight-decay", type=float)
    train_parser.add_argument(
        "--condition-injection",
        choices=("bottleneck", "full"),
        help=(
            "Parent 条件注入方式：bottleneck=只在 4×4 bottleneck 注入（历史口径，默认）；"
            "full=每个 decoder 尺度都注入 FiLM + 全局上下文向量"
        ),
    )
    train_parser.add_argument(
        "--refiner-arch",
        choices=REFINER_ARCHITECTURES,
        help=(
            "Child 的算子族：unet=Patch-UNet（默认、历史口径）；"
            "gno=图核网络（固定 Chebyshev 图上的图核积分，见 models/gno.py）"
        ),
    )
    train_parser.add_argument(
        "--gno-layers",
        type=int,
        help="GNO 的图核积分层数（--refiner-arch gno 时生效，默认 8）",
    )
    train_parser.add_argument(
        "--gno-radius",
        type=int,
        help=(
            "GNO 的邻域半径：1=3×3 图（9 邻居），2=5×5 图（25 邻居）；"
            "默认 1（实测 radius=2 的单步耗时约 ×2）"
        ),
    )
    train_parser.add_argument(
        "--level-branch",
        action="store_true",
        default=None,
        help=(
            "显式电平分解：Parent 全局出口预测逐样本均值，场分支只拟合去均值残差，"
            "损失为 MSE(残差) + w*MSE(电平)（见 docs/s2_model_diagnostics.md「电平」）"
        ),
    )
    train_parser.add_argument(
        "--level-loss-weight",
        type=float,
        help="电平损失权重 λ（默认 1.0，两项各自按自身尺度归一化后等权）",
    )
    train_parser.add_argument(
        "--lr-scheduler",
        help=(
            "none=整阶段固定 lr（默认）；cosine=按阶段内 step 数余弦退火到 5%%；"
            "也可逐阶段写 3 个，如 none,none,cosine"
        ),
    )

    evaluate_parser = subparsers.add_parser("evaluate", help="evaluate an MS-HTO checkpoint")
    evaluate_parser.add_argument("--checkpoint", required=True)
    evaluate_parser.add_argument(
        "--data-root",
        default=None,
        help="默认 <仓库>/train_data/s<N>（见 README「准备数据」）",
    )
    evaluate_parser.add_argument(
        "--scope", choices=("level2", "level3", "level4", "level5"), required=True
    )
    evaluate_parser.add_argument("--split", choices=("val", "test"), default="test")
    evaluate_parser.add_argument("--device", default="auto")
    evaluate_parser.add_argument("--batch-size", type=int, default=8)
    evaluate_parser.add_argument("--num-workers", type=int, default=0)
    evaluate_parser.add_argument("--output", default="metrics.json")

    few_shot_parser = subparsers.add_parser(
        "few-shot", help="S5 leave-one-case-out few-shot adaptation"
    )
    few_shot_parser.add_argument(
        "--data-root", default=str(PROJECT_ROOT / "train_data" / "s5")
    )
    few_shot_parser.add_argument("--scope", choices=("level2", "level3", "level4", "level5"))
    few_shot_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    few_shot_parser.add_argument("--output")
    few_shot_parser.add_argument("--device", default="auto")
    few_shot_parser.add_argument(
        "--init-from",
        help="可选的 warm start 检查点（如 S4 的 best_ms_hto.pt，通道数需一致）",
    )
    few_shot_parser.add_argument(
        "--standardizer-from",
        help=(
            "改用固定归一化统计量（某个 run 的 normalization.json 或运行目录），"
            "默认在 support 上统计"
        ),
    )
    few_shot_parser.add_argument(
        "--folds", help="逗号分隔的留出 case，默认留出每一个 case 各跑一次"
    )
    few_shot_parser.add_argument(
        "--support-per-case",
        type=int,
        default=200,
        help="每个来源 case 取多少样本（K）；<=0 表示用全部样本",
    )
    few_shot_parser.add_argument("--val-fraction", type=float, default=0.1)
    few_shot_parser.add_argument("--batch-size", type=int)
    few_shot_parser.add_argument("--num-workers", type=int)
    for option in (
        "coarse_size",
        "patch_size",
        "patch_overlap",
        "width",
        "fno_modes",
        "unet_base_channels",
        "patch_batch_size",
        "seed",
        "epochs_global",
        "epochs_local_pretrain",
        "epochs_conditional",
    ):
        few_shot_parser.add_argument(f"--{option.replace('_', '-')}", type=int)
    few_shot_parser.add_argument("--learning-rate", type=float)
    few_shot_parser.add_argument("--weight-decay", type=float)
    few_shot_parser.add_argument("--lr-scheduler")
    few_shot_parser.add_argument(
        "--level-branch", action="store_true", default=None, help="打开显式电平分解"
    )
    few_shot_parser.add_argument(
        "--condition-injection", choices=("bottleneck", "full")
    )
    few_shot_parser.add_argument("--refiner-arch", choices=REFINER_ARCHITECTURES)
    few_shot_parser.add_argument("--gno-layers", type=int)
    few_shot_parser.add_argument("--gno-radius", type=int)

    smoke_parser = subparsers.add_parser("smoke", help="run a synthetic forward-pass check")
    smoke_parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "train":
            _train(args)
        elif args.command == "few-shot":
            _few_shot(args)
        elif args.command == "evaluate":
            _evaluate(args)
        else:
            _smoke_test(args.device)
    except (FileNotFoundError, FileExistsError, KeyError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
