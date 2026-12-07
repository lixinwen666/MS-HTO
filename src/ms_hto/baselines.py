"""单阶段基线训练：全分辨率 FNO / 全图 U-Net 的「零分解」对照实验。

协议刻意与 MS-HTO 的 Child 阶段逐项对齐（这样两张表才能并排放）：

- **数据**：同一个 `MatThermalDataset` 的 train/val 划分，同一份
  `compute_standardizer` 统计（只用 train 段、无泄漏）；
- **损失**：target 归一化空间 MSE —— 与 `_train_refiner_epoch` 在
  `level_branch=False` 时用的损失完全相同；
- **优化器**：`AdamW(lr=1e-3, weight_decay=1e-4)`，`lr_scheduler` 支持
  `none`（固定 lr，与满量主实验口径一致）/ `cosine`；
- **选点**：每个 epoch 在 val（1200 样本）上算 K 单位 MAE/RMSE，
  按 val RMSE 留最优 —— 与 `train_pipeline` 同一条规则；
- **产物**：`best.pt`（最优）+ `history.csv`（列名与 `train_pipeline` 逐列相同）
  + 可选的 `epoch{N}.pt` 快照（用来做「不同 epoch 预算」的同参数量对照）。

与 MS-HTO 唯一的差别就是**没有 Parent/Child 分解、只有一个阶段**，这正是
``docs/s2_experiment_report.md`` §11.13 要量出来的那个变量。
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ms_hto.data.ic_thermbench import ICStandardizer
from ms_hto.metrics import MetricAccumulator
from ms_hto.models.baselines import baseline_config, baseline_from_config


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in module.state_dict().items()
    }


def save_baseline_checkpoint(
    path: Path,
    model: nn.Module,
    standardizer: ICStandardizer,
    epoch: int,
    validation: dict[str, float],
) -> None:
    torch.save(
        {
            "stage": "baseline",
            "model_config": baseline_config(model),
            "model_state": _cpu_state_dict(model),
            "standardizer": standardizer.to_dict(),
            "epoch": epoch,
            "validation": validation,
        },
        path,
    )


def load_baseline_checkpoint(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[nn.Module, ICStandardizer, dict[str, Any]]:
    """加载基线检查点，返回 ``(model, standardizer, checkpoint)``（模型已 ``eval()``）。"""
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser(), map_location=device, weights_only=False
    )
    if not isinstance(checkpoint, dict) or not {
        "model_config",
        "model_state",
        "standardizer",
    }.issubset(checkpoint):
        raise ValueError(f"{checkpoint_path} is not a valid baseline checkpoint")
    model = baseline_from_config(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    standardizer = ICStandardizer.from_dict(checkpoint["standardizer"])
    return model.eval(), standardizer, checkpoint


@torch.inference_mode()
def evaluate_baseline(
    model: nn.Module,
    loader: DataLoader,
    standardizer: ICStandardizer,
    device: torch.device,
) -> dict[str, float]:
    """与 `training.evaluate_full_model` 同口径，只是基线前向没有 ``use_condition``。"""
    model.eval()
    metrics = MetricAccumulator()
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        prediction = model(inputs).squeeze(1)
        metrics.update(
            standardizer.denormalize_target(prediction),
            standardizer.denormalize_target(target),
        )
    return metrics.compute()


def _append_history(
    history_path: Path,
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
                "stage": "baseline",
                "epoch": epoch,
                "train_loss": train_loss,
                "val_rmse_K": validation["rmse_K"],
                "val_mae_K": validation["mae_K"],
            }
        )


def _make_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    scheduler_name: str,
    total_steps: int,
) -> tuple[torch.optim.Optimizer, Any | None]:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    if scheduler_name == "none":
        return optimizer, None
    if scheduler_name != "cosine":
        raise ValueError(f"unsupported lr scheduler: {scheduler_name!r}")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps, 1), eta_min=learning_rate * 0.05
    )
    return optimizer, scheduler


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: Any | None,
) -> float:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for inputs, target in loader:
        inputs = inputs.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(inputs).squeeze(1)
        loss = F.mse_loss(prediction, target)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += float(loss.detach().item()) * inputs.shape[0]
        sample_count += inputs.shape[0]
    return loss_sum / max(sample_count, 1)


def train_baseline(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    standardizer: ICStandardizer,
    device: torch.device,
    output_dir: str | Path,
    *,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 30,
    lr_scheduler: str = "none",
    snapshot_epochs: tuple[int, ...] = (),
) -> Path:
    """单阶段训练一个基线，返回最优检查点路径（``output_dir/best.pt``）。

    ``snapshot_epochs`` 会在这些 epoch 末尾额外存一份 ``epoch{N:03d}.pt``，
    用来回答「给基线 30 pass 还是 60 pass」这类预算敏感的问题
    （MS-HTO 满量是 ``30/30/20``，即 Parent 30 pass、Child 50 pass）。
    """
    if epochs < 1:
        raise ValueError("baseline training needs at least one epoch")
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    history_path = output_path / "history.csv"
    if history_path.exists():
        raise FileExistsError(
            f"{history_path} already exists; choose a fresh output directory to avoid "
            "mixing training histories"
        )
    optimizer, scheduler = _make_optimizer(
        model,
        learning_rate,
        weight_decay,
        lr_scheduler,
        max(len(train_loader), 1) * epochs,
    )
    best_rmse = math.inf
    best_epoch = -1
    best_metrics: dict[str, float] | None = None
    best_path = output_path / "best.pt"
    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, device, scheduler)
        validation = evaluate_baseline(model, val_loader, standardizer, device)
        _append_history(history_path, epoch, train_loss, validation)
        print(
            f"{'baseline':>20} | epoch {epoch:03d}/{epochs:03d} "
            f"| loss {train_loss:.6f} | val RMSE {validation['rmse_K']:.4f} K "
            f"| MAE {validation['mae_K']:.4f} K",
            flush=True,
        )
        if epoch in snapshot_epochs:
            save_baseline_checkpoint(
                output_path / f"epoch{epoch:03d}.pt",
                model,
                standardizer,
                epoch,
                validation,
            )
        if validation["rmse_K"] < best_rmse:
            best_rmse = validation["rmse_K"]
            best_epoch = epoch
            best_metrics = validation
            save_baseline_checkpoint(best_path, model, standardizer, epoch, validation)
    if best_metrics is None:
        raise RuntimeError("baseline training produced no checkpoint")
    print(
        f"baseline best: epoch {best_epoch} | val RMSE {best_metrics['rmse_K']:.4f} K "
        f"| MAE {best_metrics['mae_K']:.4f} K",
        flush=True,
    )
    return best_path
