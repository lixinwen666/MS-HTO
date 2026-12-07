from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


CONDITION_INJECTIONS = ("bottleneck", "full")


class ConditionInjection(nn.Module):
    """一个尺度上的条件注入：FiLM（逐通道 scale/shift）+ 全局上下文偏置。

    三部分都零初始化，因此 ``scale = 1 + 0``、``shift = 0``、``context = 0``，
    初始输出与「完全没有条件」逐位相同——阶段 ② 的无条件预训练不受影响，
    阶段 ③ 才把这个注入通道打开（与 ``condition_projection`` 的设计一致）。

    每个尺度的条件都是**同一张** Parent 场双线性缩放到该尺度后的结果，
    所以一个 patch 内的相对布局信息在不同尺度上都可用
    （`docs/s2_model_diagnostics.md` §4 的 oracle 实验表明：条件准不准才是瓶颈，
    而不是条件带宽——`oracle32` 反而比 `oracle16` 差）。
    """

    def __init__(self, channels: int, context_channels: int = 32) -> None:
        super().__init__()
        self.scale_shift = nn.Conv2d(1, 2 * channels, kernel_size=1)
        nn.init.zeros_(self.scale_shift.weight)
        nn.init.zeros_(self.scale_shift.bias)
        self.context = nn.Sequential(
            nn.Linear(1, context_channels),
            nn.GELU(),
            nn.Linear(context_channels, channels),
        )
        nn.init.zeros_(self.context[2].weight)
        nn.init.zeros_(self.context[2].bias)

    def forward(self, hidden: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = self.scale_shift(condition).chunk(2, dim=1)
        summary = self.context(condition.mean(dim=(2, 3)))
        return hidden * (1.0 + scale) + shift + summary[..., None, None]


class PatchRefiner(nn.Module):
    """Predicts local residuals; parent conditioning starts as an exact no-op.

    ``condition_injection``:

    - ``"bottleneck"``（默认，历史口径）：只在 4×4 bottleneck 用一个零初始化的
      1×1 conv 把 Parent 加进去，等价于 4× 池化的低频图。
    - ``"full"``：在每个 decoder 尺度（bottleneck / ×2 / ×4）都注入
      ``ConditionInjection``（FiLM + 全局上下文向量），让 Child 能在全分辨率上
      用上 Parent 的场。两种模式的初始输出完全一致，都严格等于「无残差」。
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        condition_injection: str = "bottleneck",
    ) -> None:
        super().__init__()
        if condition_injection not in CONDITION_INJECTIONS:
            raise ValueError(
                f"unsupported condition_injection: {condition_injection!r}; "
                f"choose from {CONDITION_INJECTIONS}"
            )
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.condition_injection = condition_injection
        self.encoder1 = ConvBlock(in_channels, base_channels)
        self.encoder2 = ConvBlock(base_channels, base_channels * 2)
        self.bottleneck = ConvBlock(base_channels * 2, base_channels * 4)
        if condition_injection == "bottleneck":
            self.condition_projection = nn.Conv2d(1, base_channels * 4, kernel_size=1)
            nn.init.zeros_(self.condition_projection.weight)
            nn.init.zeros_(self.condition_projection.bias)
            self._condition_module_names = ("condition_projection",)
            self._condition_scales = ("bottleneck",)
        else:
            self.condition_bottleneck = ConditionInjection(base_channels * 4)
            self.condition_decoder2 = ConditionInjection(base_channels * 2)
            self.condition_decoder1 = ConditionInjection(base_channels)
            self._condition_module_names = (
                "condition_bottleneck",
                "condition_decoder2",
                "condition_decoder1",
            )
            self._condition_scales = ("bottleneck", "decoder2", "decoder1")
        self.decoder2 = ConvBlock(base_channels * 4 + base_channels * 2, base_channels * 2)
        self.decoder1 = ConvBlock(base_channels * 2 + base_channels, base_channels)
        self.residual_head = nn.Conv2d(base_channels, 1, kernel_size=1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def condition_parameters(self) -> list[nn.Parameter]:
        """条件路径上的参数：阶段 ② 冻结、阶段 ③ 解冻。"""
        return [
            parameter
            for name in self._condition_module_names
            for parameter in getattr(self, name).parameters()
        ]

    def _apply_condition(
        self,
        scale: str,
        hidden: torch.Tensor,
        parent_condition: torch.Tensor | None,
    ) -> torch.Tensor:
        if parent_condition is None or scale not in self._condition_scales:
            return hidden
        if parent_condition.shape[-2:] == hidden.shape[-2:]:
            condition = parent_condition
        else:
            condition = F.interpolate(
                parent_condition,
                size=hidden.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        if self.condition_injection == "bottleneck":
            return hidden + self.condition_projection(condition)
        return getattr(self, f"condition_{scale}")(hidden, condition)

    def forward(
        self, values: torch.Tensor, parent_condition: torch.Tensor | None
    ) -> torch.Tensor:
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError(
                f"expected input (B,{self.in_channels},H,W), got {tuple(values.shape)}"
            )
        if values.shape[-2] < 4 or values.shape[-1] < 4:
            raise ValueError("patch dimensions must each be at least 4")
        skip1 = self.encoder1(values)
        skip2 = self.encoder2(F.avg_pool2d(skip1, kernel_size=2))
        hidden = self.bottleneck(F.avg_pool2d(skip2, kernel_size=2))
        hidden = self._apply_condition("bottleneck", hidden, parent_condition)
        hidden = F.interpolate(
            hidden, size=skip2.shape[-2:], mode="bilinear", align_corners=False
        )
        hidden = self.decoder2(torch.cat((hidden, skip2), dim=1))
        hidden = self._apply_condition("decoder2", hidden, parent_condition)
        hidden = F.interpolate(
            hidden, size=skip1.shape[-2:], mode="bilinear", align_corners=False
        )
        hidden = self.decoder1(torch.cat((hidden, skip1), dim=1))
        hidden = self._apply_condition("decoder1", hidden, parent_condition)
        return self.residual_head(hidden)
