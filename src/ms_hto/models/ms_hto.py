from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ms_hto.models.fno import FNO2d
from ms_hto.models.gno import GraphKernelRefiner
from ms_hto.models.patches import assemble_refined_field
from ms_hto.models.refiner import PatchRefiner

#: Child（局部细化器）可选的算子族：``unet``=Patch-UNet（默认、历史口径），
#: ``gno``=图核网络（Graph Neural Operator，见 ``models/gno.py``）。
REFINER_ARCHITECTURES = ("unet", "gno")


class MSHTO(nn.Module):
    """Global FNO predictor followed by a conditioned local residual refiner.

    ``refiner_arch``：Child 的算子族。``"unet"`` 是 ``PatchRefiner``（3 尺度卷积
    U-Net，默认）；``"gno"`` 把同一个 patch 变成 256 个节点，用固定邻域图上的
    图核积分做消息传递（``GraphKernelRefiner``）。两者的接口、条件注入语义与
    零初始化约定完全一致，只有 ``gno`` 会用到 ``gno_layers`` / ``gno_radius``。

    ``level_branch=True`` 打开「显式电平」分解：目标写成一维电平与残差场之和

    ``T = level + T_residual``，其中 ``level = mean(T)``。

    ``level`` 由 Parent 主干的全局出口（``FNO2d.level_head``）预测，
    ``T_residual`` 由 Parent 场 + Refiner 残差预测，并**强制去掉空间均值**：
    电平只由电平头负责，场分支既不需要也无法偷偷拟合直流分量。

    两个分支各自按自身尺度归一化（``level_std`` / ``residual_std``），损失里两项
    等权，等价于把形状误差的相对权重放大 ``(target_std/residual_std)²`` 倍——
    这正是「总方差被电平主导、形状误差被淹没」的解药（实测 S2 电平占信号能量
    59.1%，S4 占 86.9%）。

    组合回 target-normalized 单位在 ``forward`` 内部完成，因此
    ``evaluate_*`` / ``scripts/eval_report.py`` 等下游代码无需改动。
    """

    def __init__(
        self,
        in_channels: int,
        coarse_size: int = 16,
        patch_size: int = 16,
        patch_overlap: int = 8,
        width: int = 32,
        fno_modes: int = 6,
        unet_base_channels: int = 32,
        patch_batch_size: int = 32,
        condition_injection: str = "bottleneck",
        level_branch: bool = False,
        refiner_arch: str = "unet",
        gno_layers: int = 8,
        gno_radius: int = 1,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        if refiner_arch not in REFINER_ARCHITECTURES:
            raise ValueError(
                f"unsupported refiner_arch: {refiner_arch!r}; "
                f"choose from {REFINER_ARCHITECTURES}"
            )
        if coarse_size < 4:
            raise ValueError("coarse_size must be at least 4")
        if patch_size < 4:
            raise ValueError("patch_size must be at least 4")
        if not 0 <= patch_overlap < patch_size:
            raise ValueError("patch_overlap must be in [0, patch_size)")
        self.in_channels = in_channels
        self.coarse_size = coarse_size
        self.patch_size = patch_size
        self.patch_overlap = patch_overlap
        self.patch_batch_size = patch_batch_size
        self.level_branch = bool(level_branch)
        self.refiner_arch = refiner_arch
        self.parent = FNO2d(
            in_channels, width=width, modes=fno_modes, level_head=self.level_branch
        )
        if refiner_arch == "gno":
            self.refiner = GraphKernelRefiner(
                in_channels,
                base_channels=unet_base_channels,
                condition_injection=condition_injection,
                layers=gno_layers,
                radius=gno_radius,
            )
        else:
            self.refiner = PatchRefiner(
                in_channels,
                base_channels=unet_base_channels,
                condition_injection=condition_injection,
            )
        # (level_std, residual_std, level_mean, target_mean, target_std)，单位 K；
        # 由 training.configure_model_level 在训练 / 加载检查点时注入。
        self._level_scales: tuple[float, float, float, float, float] | None = None

    def configure_level_scales(
        self,
        level_std: float,
        residual_std: float,
        level_mean: float,
        target_mean: float,
        target_std: float,
    ) -> None:
        """注入组合输出所需的物理尺度（K）。"""
        if not self.level_branch:
            raise ValueError("configure_level_scales requires level_branch=True")
        if min(level_std, residual_std, target_std) <= 0:
            raise ValueError("level_std, residual_std and target_std must be positive")
        self._level_scales = (
            float(level_std),
            float(residual_std),
            float(level_mean),
            float(target_mean),
            float(target_std),
        )

    @property
    def level_scales_configured(self) -> bool:
        return self._level_scales is not None

    @staticmethod
    def _mean_free(field: torch.Tensor) -> torch.Tensor:
        return field - field.mean(dim=(-2, -1), keepdim=True)

    def _compose_level(self, field: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        """``(去均值残差场, 归一化电平)`` → target-normalized 全场。"""
        if self._level_scales is None:
            raise RuntimeError(
                "level_branch model needs level statistics before inference; call "
                "training.configure_model_level(model, standardizer) or load the "
                "checkpoint through training.load_checkpoint"
            )
        level_std, residual_std, level_mean, target_mean, target_std = self._level_scales
        physical = (
            level_std * level.view(-1, 1, 1, 1)
            + residual_std * field
            + (level_mean - target_mean)
        )
        return physical / target_std

    def predict_parent_coarse(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """coarse 网格上的 ``(去均值残差场, 归一化电平)``；阶段 ① 的损失用它。"""
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError(
                f"expected input (B,{self.in_channels},H,W), got {tuple(values.shape)}"
            )
        coarse_input = F.adaptive_avg_pool2d(
            values, output_size=(self.coarse_size, self.coarse_size)
        )
        if not self.level_branch:
            return self.parent(coarse_input), None
        field, level = self.parent.forward_with_level(coarse_input)
        return self._mean_free(field), level

    def predict_parent_residual(
        self, values: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """全分辨率 ``(去均值残差场, 归一化电平)``。

        ``level_branch=False`` 时不做去均值：此时全场（含电平）都由场分支预测，
        抹掉直流分量会直接丢掉电平（Val RMSE 会退化到 ``level_std`` 量级）。
        """
        field, level = self.predict_parent_coarse(values)
        field = F.interpolate(
            field, size=values.shape[-2:], mode="bilinear", align_corners=False
        )
        if level is None:
            return field, None
        return self._mean_free(field), level

    def predict_level(self, values: torch.Tensor) -> torch.Tensor:
        """只跑 Parent 主干取归一化电平 ``(B,1)``（诊断用，不经过 Refiner）。"""
        if not self.level_branch:
            raise ValueError("predict_level requires level_branch=True")
        coarse_input = F.adaptive_avg_pool2d(
            values, output_size=(self.coarse_size, self.coarse_size)
        )
        hidden = self.parent.encode(coarse_input)
        return self.parent.level_head(hidden.mean(dim=(2, 3)))

    def predict_parent(self, values: torch.Tensor) -> torch.Tensor:
        field, level = self.predict_parent_residual(values)
        if level is None:
            return field
        return self._compose_level(field, level)

    def forward(
        self,
        values: torch.Tensor,
        use_condition: bool = True,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """返回 target-normalized 全场；``return_components=True`` 时返回
        ``(去均值残差场, 归一化电平)`` 供 ``level_branch`` 的两项损失使用。"""
        parent_field, level = self.predict_parent_residual(values)
        field = assemble_refined_field(
            self.refiner,
            values,
            parent_field,
            patch_size=self.patch_size,
            overlap=self.patch_overlap,
            patch_batch_size=self.patch_batch_size,
            use_condition=use_condition,
        )
        if level is None:
            if return_components:
                raise ValueError("return_components requires level_branch=True")
            return field
        field = self._mean_free(field)
        if return_components:
            return field, level
        return self._compose_level(field, level)
