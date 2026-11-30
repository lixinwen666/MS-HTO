"""S5 的 leave-one-case-out（LOCO）few-shot 评估协议。

单个 fold 的流程（被留出的 case 完全不参与训练与归一化）：

1. ``support`` = 其余 4 个 case 的样本，可用 ``support_per_case`` 限制每个
   case 的样本数（few-shot 的 K）；``query`` = 被留出 case 的全部样本；
2. 归一化统计量只在 support 上统计（不泄漏 query）；
3. support 内部再按 case 分层切出 ``val_fraction`` 做早停，三段式训练复用
   ``train_pipeline``（global → local_pretrain → conditional）；
4. 同时报告 Parent-only、去掉条件分支（Refiner 无 condition）以及「输入盲」
   基线（把每个样本自身的空间均值当预测），用来判断模型是否真的学到了东西。

之所以要按 case 留一，是因为 S5 的 5 个 case 分布差异极大（block 统计显示
Case12 的 ``T`` 均值 392 K、Case13 只有 320 K），用 S4 权重直接 zero-shot
迁移到 S5 完全不可用（MAE 14.5 K），必须给出「换 case 还能剩多少」的量化口径。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from ms_hto.data.ic_thermbench import (
    ICStandardizer,
    MatThermalDataset,
    compute_standardizer,
    input_channels,
    leave_one_case_out_indices,
    load_case_manifest,
    load_standardizer,
    resolve_dataset_dir,
    sample_count,
    stratified_holdout_indices,
)
from ms_hto.metrics import MetricAccumulator
from ms_hto.models.ms_hto import MSHTO
from ms_hto.training import (
    choose_device,
    evaluate_full_model,
    evaluate_parent,
    is_parent_only_state,
    load_checkpoint,
    set_seed,
    train_pipeline,
)


@dataclass
class FewShotSettings:
    """一个 fold 的训练超参；默认值与 ``configs/ic_thermbench_s2.json`` 一致。"""

    epochs_global: int = 30
    epochs_local_pretrain: int = 30
    epochs_conditional: int = 20
    learning_rate: float = 1.0e-3
    weight_decay: float = 1.0e-4
    lr_scheduler: str = "none"
    batch_size: int = 8
    num_workers: int = 0
    support_per_case: int | None = 200
    val_fraction: float = 0.1
    seed: int = 42
    level_loss_weight: float = 1.0


def _make_loader(
    dataset: MatThermalDataset,
    settings: FewShotSettings,
    device: torch.device,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=settings.batch_size,
        shuffle=shuffle,
        num_workers=settings.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=settings.num_workers > 0,
    )


@torch.inference_mode()
def evaluate_blind_baseline(
    loader: DataLoader,
    standardizer: ICStandardizer,
    device: torch.device,
) -> dict[str, float]:
    """输入盲基线：把每个样本自身的空间均值当作预测（不做任何温度场预测）。"""
    metrics = MetricAccumulator()
    for _, target in loader:
        target_k = standardizer.denormalize_target(target.to(device))
        prediction = target_k.mean(dim=(1, 2), keepdim=True).expand_as(target_k)
        metrics.update(prediction, target_k)
    return metrics.compute()


def _relative_gain(new: float, base: float) -> float:
    if base == 0:
        return 0.0
    return (base - new) / base * 100.0


def run_fold(
    *,
    directory: Path,
    scope: str,
    cases: Sequence[str],
    held_out_case: str,
    fold_index: int,
    settings: FewShotSettings,
    model_config: dict[str, Any],
    output_dir: Path,
    device: torch.device,
    init_from: str | Path | None = None,
    standardizer_from: str | Path | None = None,
) -> dict[str, Any]:
    """训练并评估一个 leave-one-case-out fold，结果写入 ``output_dir/fold.json``。"""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"{output_dir} is not empty; choose a fresh few-shot run directory"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = settings.seed + fold_index
    set_seed(seed)

    support, query = leave_one_case_out_indices(
        cases,
        held_out_case,
        support_per_case=settings.support_per_case,
        seed=seed,
    )
    standardizer = (
        compute_standardizer(directory, scope, indices=support)
        if standardizer_from is None
        else load_standardizer(standardizer_from)
    )
    if standardizer.input_channels != input_channels(directory):
        raise ValueError(
            f"{standardizer_from} stores {standardizer.input_channels} input channels "
            f"but the dataset provides {input_channels(directory)}"
        )
    train_indices, val_indices = stratified_holdout_indices(
        cases, support, settings.val_fraction, seed=seed
    )

    train_dataset = MatThermalDataset(
        directory, scope, "few_shot_train", standardizer, indices=train_indices
    )
    val_dataset = MatThermalDataset(
        directory, scope, "few_shot_val", standardizer, indices=val_indices
    )
    query_dataset = MatThermalDataset(
        directory, scope, "few_shot_query", standardizer, indices=query
    )

    config = dict(model_config)
    config["in_channels"] = train_dataset.input_channels
    if init_from is None:
        model = MSHTO(**config).to(device)
    else:
        initial, _, checkpoint = load_checkpoint(init_from, device)
        if is_parent_only_state(checkpoint["model_state"]):
            raise ValueError(
                f"{init_from} only stores Parent weights; the few-shot warm start "
                "needs a full checkpoint such as best_ms_hto.pt"
            )
        if initial.in_channels != train_dataset.input_channels:
            raise ValueError(
                f"{init_from} expects {initial.in_channels} input channels but the "
                f"dataset provides {train_dataset.input_channels}"
            )
        config = dict(checkpoint["model_config"])
        model = initial

    print(
        f"[fold {held_out_case}] support {len(support)} "
        f"(train {len(train_indices)} / val {len(val_indices)}), "
        f"query {len(query)}, seed {seed}",
        flush=True,
    )

    best_path = train_pipeline(
        model=model,
        train_loader=_make_loader(train_dataset, settings, device, shuffle=True),
        val_loader=_make_loader(val_dataset, settings, device, shuffle=False),
        standardizer=standardizer,
        device=device,
        output_dir=output_dir,
        learning_rate=settings.learning_rate,
        weight_decay=settings.weight_decay,
        epochs_global=settings.epochs_global,
        epochs_local_pretrain=settings.epochs_local_pretrain,
        epochs_conditional=settings.epochs_conditional,
        lr_scheduler=settings.lr_scheduler,
        level_loss_weight=settings.level_loss_weight,
    )
    trained, trained_standardizer, checkpoint = load_checkpoint(best_path, device)
    trained.eval()

    query_loader = _make_loader(query_dataset, settings, device, shuffle=False)
    metrics = {
        "full": evaluate_full_model(
            trained, query_loader, trained_standardizer, device, use_condition=True
        ),
        "full_without_condition": evaluate_full_model(
            trained, query_loader, trained_standardizer, device, use_condition=False
        ),
        "parent": evaluate_parent(trained, query_loader, trained_standardizer, device),
        "blind_sample_mean": evaluate_blind_baseline(
            query_loader, trained_standardizer, device
        ),
    }
    metrics["gain_vs_parent_pct"] = {
        "mae": _relative_gain(metrics["full"]["mae_K"], metrics["parent"]["mae_K"]),
        "rmse": _relative_gain(metrics["full"]["rmse_K"], metrics["parent"]["rmse_K"]),
    }
    metrics["gain_vs_blind_pct"] = {
        "mae": _relative_gain(
            metrics["full"]["mae_K"], metrics["blind_sample_mean"]["mae_K"]
        ),
        "rmse": _relative_gain(
            metrics["full"]["rmse_K"], metrics["blind_sample_mean"]["rmse_K"]
        ),
    }

    record: dict[str, Any] = {
        "held_out_case": held_out_case,
        "scope": scope,
        "data": str(directory),
        "seed": seed,
        "support_samples": int(len(support)),
        "train_samples": int(len(train_indices)),
        "val_samples": int(len(val_indices)),
        "query_samples": int(len(query)),
        "support_per_case": settings.support_per_case,
        "val_fraction": settings.val_fraction,
        "settings": asdict(settings),
        "model_config": config,
        "init_from": None if init_from is None else str(init_from),
        "standardizer_source": (
            "support" if standardizer_from is None else str(standardizer_from)
        ),
        "best_checkpoint": best_path.name,
        "best_stage": checkpoint.get("stage"),
        "best_epoch": checkpoint.get("epoch"),
        "best_validation": checkpoint.get("validation"),
        "standardizer": trained_standardizer.to_dict(),
        "metrics": metrics,
    }
    (output_dir / "fold.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[fold {held_out_case}] full MAE {metrics['full']['mae_K']:.4f} K | "
        f"RMSE {metrics['full']['rmse_K']:.4f} K | blind MAE "
        f"{metrics['blind_sample_mean']['mae_K']:.4f} K",
        flush=True,
    )
    return record


METRIC_KEYS = ("mae_K", "rmse_K", "max_abs_error_K")


def _aggregate(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    sections = ("full", "full_without_condition", "parent", "blind_sample_mean")
    summary: dict[str, dict[str, float]] = {}
    for section in sections:
        values = {
            key: [record["metrics"][section][key] for record in records]
            for key in METRIC_KEYS
        }
        summary[section] = {
            f"{key}_{stat}": float(getattr(np, stat)(samples))
            for key, samples in values.items()
            for stat in ("mean", "median", "min", "max")
        }
    return summary


def _print_summary(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    aggregate = _aggregate(records)
    print("\n=== leave-one-case-out summary (query = held-out case) ===")
    print(
        f"{'case':<10}{'full MAE':>10}{'full RMSE':>11}{'parent MAE':>12}"
        f"{'blind MAE':>11}{'gain%':>8}"
    )
    for record in records:
        metrics = record["metrics"]
        print(
            f"{record['held_out_case']:<10}{metrics['full']['mae_K']:>10.4f}"
            f"{metrics['full']['rmse_K']:>11.4f}"
            f"{metrics['parent']['mae_K']:>12.4f}"
            f"{metrics['blind_sample_mean']['mae_K']:>11.4f}"
            f"{metrics['gain_vs_parent_pct']['mae']:>7.1f}%"
        )
    for stat in ("mean", "median"):
        print(
            f"{stat:<10}{aggregate['full'][f'mae_K_{stat}']:>10.4f}"
            f"{aggregate['full'][f'rmse_K_{stat}']:>11.4f}"
            f"{aggregate['parent'][f'mae_K_{stat}']:>12.4f}"
            f"{aggregate['blind_sample_mean'][f'mae_K_{stat}']:>11.4f}"
        )
    return aggregate


def run_leave_one_case_out(
    data_root: str | Path,
    output_dir: str | Path,
    *,
    scope: str = "level5",
    settings: FewShotSettings | None = None,
    model_config: dict[str, Any] | None = None,
    folds: Sequence[str] | None = None,
    device: str | torch.device = "auto",
    init_from: str | Path | None = None,
    standardizer_from: str | Path | None = None,
) -> dict[str, Any]:
    """跑完整的 LOCO few-shot：每个 case 轮流当 query，最后汇总到 ``summary.json``。"""
    settings = settings or FewShotSettings()
    if model_config is None:
        raise ValueError("model_config is required to build the model")
    if isinstance(device, str):
        device = choose_device(device)

    directory = resolve_dataset_dir(data_root, scope)
    total = sample_count(directory)
    cases = load_case_manifest(directory, total=total)
    available = sorted(set(cases))
    selected = list(folds) if folds else available
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError(f"unknown fold(s) {unknown}; available: {available}")

    channels = input_channels(directory)
    resolved_model_config = dict(model_config)
    resolved_model_config["in_channels"] = channels

    output_path = Path(output_dir).expanduser().resolve()
    summary_path = output_path / "summary.json"
    if summary_path.exists():
        raise FileExistsError(
            f"{summary_path} already exists; choose a fresh output directory"
        )
    output_path.mkdir(parents=True, exist_ok=True)

    run_config = {
        "protocol": "leave-one-case-out few-shot",
        "data": str(directory),
        "scope": scope,
        "samples": total,
        "cases": available,
        "folds": selected,
        "settings": asdict(settings),
        "model_config": resolved_model_config,
        "init_from": None if init_from is None else str(init_from),
        "standardizer_source": (
            "support" if standardizer_from is None else str(standardizer_from)
        ),
        "device": str(device),
    }
    (output_path / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"leave-one-case-out few-shot: {len(selected)} fold(s) over "
        f"{len(available)} case(s), {total} samples, device {device}",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    for fold_index, held_out_case in enumerate(selected):
        records.append(
            run_fold(
                directory=directory,
                scope=scope,
                cases=cases,
                held_out_case=held_out_case,
                fold_index=fold_index,
                settings=settings,
                model_config=model_config,
                output_dir=output_path / "folds" / held_out_case,
                device=device,
                init_from=init_from,
                standardizer_from=standardizer_from,
            )
        )

    summary = {
        "protocol": "leave-one-case-out few-shot",
        "cases": available,
        "folds": selected,
        "per_fold": {record["held_out_case"]: record["metrics"] for record in records},
        "aggregate": _print_summary(records),
        "settings": asdict(settings),
        "init_from": None if init_from is None else str(init_from),
        "standardizer_source": (
            "support" if standardizer_from is None else str(standardizer_from)
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {summary_path}")
    return summary

