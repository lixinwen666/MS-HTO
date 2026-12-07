from __future__ import annotations

import copy
import csv
import math
import random
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ms_hto.data.ic_thermbench import ICStandardizer
from ms_hto.metrics import MetricAccumulator
from ms_hto.models.ms_hto import MSHTO


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch build")
    return device


def model_config(model: MSHTO) -> dict[str, Any]:
    parent_layer = model.parent.input_projection
    config: dict[str, Any] = {
        "in_channels": model.in_channels,
        "coarse_size": model.coarse_size,
        "patch_size": model.patch_size,
        "patch_overlap": model.patch_overlap,
        "width": parent_layer.out_channels,
        "fno_modes": model.parent.spectral_layers[0].modes,
        "unet_base_channels": model.refiner.base_channels,
        "patch_batch_size": model.patch_batch_size,
        "condition_injection": model.refiner.condition_injection,
        "level_branch": model.level_branch,
        "refiner_arch": model.refiner_arch,
    }
    if model.refiner_arch == "gno":
        # U-Net checkpoint 里不写这个键，保持老检查点逐字节可复现
        config["gno_layers"] = model.refiner.layers
        config["gno_radius"] = model.refiner.radius
    return config


def configure_model_level(model: MSHTO, standardizer: ICStandardizer) -> None:
    """把标准器里的电平/残差尺度注入 ``level_branch`` 模型。

    组合输出需要知道 ``level_std`` / ``residual_std`` 才能把
    ``(电平, 去均值残差场)`` 换回物理温度，因此训练前与加载检查点后都必须调用；
    对 ``level_branch=False`` 的模型是空操作。
    """
    if not model.level_branch:
        return
    if not standardizer.has_level_statistics:
        raise ValueError(
            "level_branch model needs level statistics in the standardizer, but this "
            "checkpoint/normalization only stores target_mean/target_std; retrain with "
            "this version (or turn level_branch off)"
        )
    model.configure_level_scales(
        level_std=standardizer.level_std,
        residual_std=standardizer.residual_std,
        level_mean=standardizer.level_mean,
        target_mean=standardizer.target_mean,
        target_std=standardizer.target_std,
    )


def _level_targets(
    target: torch.Tensor, standardizer: ICStandardizer
) -> tuple[torch.Tensor, torch.Tensor]:
    """归一化目标 → ``(归一化电平 (B,1,1), 归一化残差场 (B,H,W))``。"""
    physical = standardizer.denormalize_target(target)
    return standardizer.split_target(physical)


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def _save_checkpoint(
    path: Path,
    model: MSHTO,
    standardizer: ICStandardizer,
    stage: str,
    state_dict: dict[str, torch.Tensor],
    epoch: int,
    validation: dict[str, float],
) -> None:
    torch.save(
        {
            "stage": stage,
            "model_config": model_config(model),
            "model_state": state_dict,
            "standardizer": standardizer.to_dict(),
            "epoch": epoch,
            "validation": validation,
        },
        path,
    )


def _append_history(
    history_path: Path,
    stage: str,
    epoch: int,
    train_loss: float,
    validation: dict[str, float],
) -> None:
    exists = history_path.exists()
    with history_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("stage", "epoch", "train_loss", "val_rmse_K", "val_mae_K"),
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "stage": stage,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_rmse_K": validation["rmse_K"],
                "val_mae_K": validation["mae_K"],
            }
        )


@torch.inference_mode()
def evaluate_parent(
    model: MSHTO,
    loader: DataLoader,
    standardizer: ICStandardizer,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    metrics = MetricAccumulator()
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        prediction = model.predict_parent(inputs).squeeze(1)
        metrics.update(
            standardizer.denormalize_target(prediction),
            standardizer.denormalize_target(target),
        )
    return metrics.compute()


@torch.inference_mode()
def evaluate_full_model(
    model: MSHTO,
    loader: DataLoader,
    standardizer: ICStandardizer,
    device: torch.device,
    use_condition: bool,
) -> dict[str, float]:
    model.eval()
    metrics = MetricAccumulator()
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        prediction = model(inputs, use_condition=use_condition).squeeze(1)
        metrics.update(
            standardizer.denormalize_target(prediction),
            standardizer.denormalize_target(target),
        )
    return metrics.compute()


LR_SCHEDULERS = ("none", "cosine")


def parse_lr_schedulers(value: str) -> tuple[str, str, str]:
    """把 ``lr_scheduler`` 拆成 (global, local_pretrain, conditional) 三个名字。

    单个名字（``"cosine"``）作用于全部三个阶段；也可逐阶段指定，如
    ``"none,none,cosine"``（前两个阶段固定 lr，条件微调阶段余弦退火）。
    A/B 实验表明这两段的最优选择不同，故保留逐阶段覆盖能力。
    """
    names = [part.strip() for part in str(value).split(",")]
    if len(names) == 1:
        names = names * 3
    if len(names) != 3:
        raise ValueError(
            f"lr_scheduler must name 1 or 3 stages, got {len(names)}: {value!r}"
        )
    for name in names:
        if name not in LR_SCHEDULERS:
            raise ValueError(f"unsupported lr scheduler: {name}")
    return names[0], names[1], names[2]


def _make_optimizer(
    parameters,
    *,
    learning_rate: float,
    weight_decay: float,
    scheduler_name: str,
    total_steps: int,
) -> tuple[torch.optim.Optimizer, Any | None]:
    """每个阶段独立建优化器；``lr_scheduler`` 只影响该阶段内部的学习率曲线。

    ``none``（默认）→ 整阶段固定 lr（与历史实验口径一致）；
    ``cosine``      → 按**本阶段的 step 总数**做余弦退火到 ``lr*0.05``。
    注意每个阶段都会重新建优化器，因此 lr 在阶段起点会“重置”回 ``learning_rate``。
    """
    optimizer = torch.optim.AdamW(
        parameters, lr=learning_rate, weight_decay=weight_decay
    )
    if scheduler_name == "none":
        return optimizer, None
    if scheduler_name != "cosine":
        raise ValueError(f"unsupported lr scheduler: {scheduler_name}")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps, 1), eta_min=learning_rate * 0.05
    )
    return optimizer, scheduler


def _train_parent_epoch(
    model: MSHTO,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    standardizer: ICStandardizer | None = None,
    level_loss_weight: float = 1.0,
    scheduler: Any | None = None,
) -> float:
    model.parent.train()
    loss_sum = 0.0
    sample_count = 0
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if model.level_branch:
            level_target, residual_target = _level_targets(target, standardizer)
            coarse_target = F.interpolate(
                residual_target.unsqueeze(1),
                size=(model.coarse_size, model.coarse_size),
                mode="area",
            )
            prediction, level_prediction = model.predict_parent_coarse(inputs)
            loss = F.mse_loss(prediction, coarse_target) + level_loss_weight * (
                F.mse_loss(level_prediction.reshape(-1), level_target.reshape(-1))
            )
        else:
            coarse_target = F.interpolate(
                target.unsqueeze(1),
                size=(model.coarse_size, model.coarse_size),
                mode="area",
            )
            prediction = model.predict_parent_coarse(inputs)[0]
            loss = F.mse_loss(prediction, coarse_target)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += float(loss.detach().item()) * inputs.shape[0]
        sample_count += inputs.shape[0]
    return loss_sum / max(sample_count, 1)


def _train_refiner_epoch(
    model: MSHTO,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_condition: bool,
    *,
    standardizer: ICStandardizer | None = None,
    level_loss_weight: float = 1.0,
    scheduler: Any | None = None,
) -> float:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if model.level_branch:
            level_target, residual_target = _level_targets(target, standardizer)
            residual_prediction, level_prediction = model(
                inputs, use_condition=use_condition, return_components=True
            )
            loss = F.mse_loss(residual_prediction.squeeze(1), residual_target) + (
                level_loss_weight
                * F.mse_loss(level_prediction.reshape(-1), level_target.reshape(-1))
            )
        else:
            prediction = model(inputs, use_condition=use_condition).squeeze(1)
            loss = F.mse_loss(prediction, target)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += float(loss.detach().item()) * inputs.shape[0]
        sample_count += inputs.shape[0]
    return loss_sum / max(sample_count, 1)


def _train_stage(
    *,
    stage: str,
    epochs: int,
    model: MSHTO,
    train_loader: DataLoader,
    val_loader: DataLoader,
    standardizer: ICStandardizer,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    device: torch.device,
    output_dir: Path,
    history_path: Path,
    use_condition: bool | None,
    train_epoch: Callable[..., float],
    level_loss_weight: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    best_rmse = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_metrics: dict[str, float] | None = None
    checkpoint_path = output_dir / f"best_{stage}.pt"
    overall_path = output_dir / "best_ms_hto.pt"
    overall_rmse = math.inf
    if stage != "global" and overall_path.is_file():
        previous = torch.load(overall_path, map_location="cpu", weights_only=False)
        overall_rmse = float(previous["validation"]["rmse_K"])
    for epoch in range(1, epochs + 1):
        if stage == "global":
            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                device,
                standardizer=standardizer,
                level_loss_weight=level_loss_weight,
                scheduler=scheduler,
            )
            validation = evaluate_parent(model, val_loader, standardizer, device)
            state = _cpu_state_dict(model.parent)
        else:
            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                device,
                use_condition,
                standardizer=standardizer,
                level_loss_weight=level_loss_weight,
                scheduler=scheduler,
            )
            validation = evaluate_full_model(
                model,
                val_loader,
                standardizer,
                device,
                use_condition=bool(use_condition),
            )
            state = _cpu_state_dict(model)
        _append_history(history_path, stage, epoch, train_loss, validation)
        print(
            f"{stage:>20} | epoch {epoch:03d}/{epochs:03d} "
            f"| loss {train_loss:.6f} | val RMSE {validation['rmse_K']:.4f} K "
            f"| MAE {validation['mae_K']:.4f} K",
            flush=True,
        )
        if validation["rmse_K"] < best_rmse:
            best_rmse = validation["rmse_K"]
            best_state = state
            best_metrics = validation
            _save_checkpoint(
                checkpoint_path,
                model,
                standardizer,
                stage,
                state,
                epoch,
                validation,
            )
        if stage != "global" and validation["rmse_K"] < overall_rmse:
            overall_rmse = validation["rmse_K"]
            _save_checkpoint(
                overall_path,
                model,
                standardizer,
                stage,
                state,
                epoch,
                validation,
            )
    if best_state is None or best_metrics is None:
        raise RuntimeError(f"training stage {stage} produced no checkpoint")
    if stage == "global":
        model.parent.load_state_dict(best_state)
    else:
        model.load_state_dict(best_state)
    return best_state, best_metrics


def train_pipeline(
    model: MSHTO,
    train_loader: DataLoader,
    val_loader: DataLoader,
    standardizer: ICStandardizer,
    device: torch.device,
    output_dir: str | Path,
    learning_rate: float,
    weight_decay: float,
    epochs_global: int,
    epochs_local_pretrain: int,
    epochs_conditional: int,
    lr_scheduler: str = "none",
    level_loss_weight: float = 1.0,
) -> Path:
    """三阶段训练。

    ``lr_scheduler`` 接受单个名字（``"cosine"`` → 三个阶段都用余弦退火）或
    逗号分隔的三个名字（``"none,none,cosine"`` → 只有条件微调阶段退火）。

    ``level_loss_weight`` 只在 ``model.level_branch=True`` 时起作用：总损失为
    ``MSE(残差场) + weight * MSE(电平)``，两项都以各自尺度归一化，因此默认 ``1.0``
    就是「等权」。
    """
    if min(epochs_global, epochs_local_pretrain, epochs_conditional) < 1:
        raise ValueError("all three training stages require at least one epoch")
    if level_loss_weight < 0:
        raise ValueError("level_loss_weight must be non-negative")
    configure_model_level(model, standardizer)
    scheduler_global, scheduler_local, scheduler_conditional = parse_lr_schedulers(
        lr_scheduler
    )
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    history_path = output_path / "history.csv"
    if history_path.exists():
        raise FileExistsError(
            f"{history_path} already exists; choose a fresh output directory to avoid "
            "mixing training histories"
        )

    parent_optimizer, parent_scheduler = _make_optimizer(
        model.parent.parameters(),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        scheduler_name=scheduler_global,
        total_steps=max(len(train_loader), 1) * epochs_global,
    )
    _train_stage(
        stage="global",
        epochs=epochs_global,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        standardizer=standardizer,
        optimizer=parent_optimizer,
        scheduler=parent_scheduler,
        device=device,
        output_dir=output_path,
        history_path=history_path,
        use_condition=None,
        train_epoch=_train_parent_epoch,
        level_loss_weight=level_loss_weight,
    )

    for parameter in model.parent.parameters():
        parameter.requires_grad_(False)
    for parameter in model.refiner.parameters():
        parameter.requires_grad_(True)
    for parameter in model.refiner.condition_parameters():
        parameter.requires_grad_(False)
    local_optimizer, local_scheduler = _make_optimizer(
        model.refiner.parameters(),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        scheduler_name=scheduler_local,
        total_steps=max(len(train_loader), 1) * epochs_local_pretrain,
    )
    _train_stage(
        stage="local_pretrain",
        epochs=epochs_local_pretrain,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        standardizer=standardizer,
        optimizer=local_optimizer,
        scheduler=local_scheduler,
        device=device,
        output_dir=output_path,
        history_path=history_path,
        use_condition=False,
        train_epoch=_train_refiner_epoch,
        level_loss_weight=level_loss_weight,
    )

    for parameter in model.refiner.condition_parameters():
        parameter.requires_grad_(True)
    conditional_optimizer, conditional_scheduler = _make_optimizer(
        model.refiner.parameters(),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        scheduler_name=scheduler_conditional,
        total_steps=max(len(train_loader), 1) * epochs_conditional,
    )
    _train_stage(
        stage="conditional",
        epochs=epochs_conditional,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        standardizer=standardizer,
        optimizer=conditional_optimizer,
        scheduler=conditional_scheduler,
        device=device,
        output_dir=output_path,
        history_path=history_path,
        use_condition=True,
        train_epoch=_train_refiner_epoch,
        level_loss_weight=level_loss_weight,
    )
    final_checkpoint = output_path / "best_ms_hto.pt"
    if not final_checkpoint.is_file():
        raise RuntimeError("training completed without producing best_ms_hto.pt")
    return final_checkpoint


def is_parent_only_state(state: dict[str, torch.Tensor]) -> bool:
    """判断 ``model_state`` 是否只含 Parent 子模块的权重。

    ``best_global.pt``（阶段 ①）保存的是 ``model.parent.state_dict()``，其键**没有**
    ``parent.`` 前缀，直接喂给 ``MSHTO.load_state_dict`` 会报 Unexpected key(s)。
    完整模型的键一定以 ``parent.`` 或 ``refiner.`` 开头，因此用前缀即可区分。
    """
    return bool(state) and not any(
        key.startswith(("parent.", "refiner.")) for key in state
    )


def load_checkpoint(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[MSHTO, ICStandardizer, dict[str, Any]]:
    """加载 MS-HTO 检查点。

    同时支持三种产物：``best_global.pt``（仅 Parent）、``best_local_pretrain.pt`` 与
    ``best_ms_hto.pt``（完整模型）。只有 Parent 权重时，Refiner 保持随机初始化，
    调用方应使用 ``evaluate_parent`` 评估。
    """
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser(),
        map_location=device,
        weights_only=False,
    )
    if not isinstance(checkpoint, dict) or not {
        "model_config",
        "model_state",
        "standardizer",
    }.issubset(checkpoint):
        raise ValueError(f"{checkpoint_path} is not a valid MS-HTO checkpoint")
    model = MSHTO(**checkpoint["model_config"]).to(device)
    state = checkpoint["model_state"]
    if is_parent_only_state(state):
        model.parent.load_state_dict(state)
    else:
        model.load_state_dict(state)
    standardizer = ICStandardizer.from_dict(checkpoint["standardizer"])
    configure_model_level(model, standardizer)
    return model, standardizer, checkpoint
