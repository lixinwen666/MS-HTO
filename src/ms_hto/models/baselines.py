"""同参数量外部基线：全分辨率 FNO、全图卷积 U-Net、「FNO+U-Net 并行残差」
与 SAU-FNO（DAC 2025 的 U-Net 逐层旁路 + 自注意力 FNO）。

四个基线都**不做粗-细分解**：一次前向直接 3 通道输入 → 1 通道温度场，
训练目标与 MS-HTO 的 Child 阶段完全相同（target 归一化空间 MSE），
因此可以和 `train_pipeline` 的产物放进同一张指标表
（见 ``docs/s2_experiment_report.md`` §11.13）。

之所以要这些基线：MS-HTO 的结论一直是「Child 算子不是瓶颈，Parent 才是」，
但那只在**框架内部**成立。要回答「同参数量下别的方法行不行」，必须有
不吃 Parent/Child 分解的对照 —— 否则无法排除「分阶段训练本身」的贡献。

口径（与 §2 的参数量表同源，`sum(p.numel())`，cfloat 记 1）：

===============  ========================================  ==========
arch             配置                                       参数量
===============  ========================================  ==========
``fno_full``     `width=32, modes=20, layers=4`（64×64）     3,282,305
``unet_full``    `base_channels=80`（3 尺度，64×64）          2,944,641
``ms_hto``       现役 U-Net Child + Parent 扩容               3,150,019
``fno_unet_parallel``  FNO 低频 + U-Net 局部残差并行相加      3,151,682
``sau_fno``      `width=48, modes=12, L=2, M=2, bypass=31`  3,162,447
===============  ========================================  ==========

四个基线都刻意贴近 3.15M：`fno_full` 高 4.2%、`unet_full` 低 6.5%、
``fno_unet_parallel`` 只高 0.05%、``sau_fno`` 高 0.39%。
``fno_unet_parallel`` 是「并行」框架：两个分支**同时读同一份原始输入**，
FNO 出低频场、U-Net 出局部热点残差，最终 ``T = FNO(x) + UNet(x)``。
``sau_fno`` 则是**逐层串联**：每个 U-Fourier 层里 ``σ(K+U+W)``，U-Net 作为
层内旁路，最后过自注意力块（见 `ms_hto.models.sau_fno` 的文档与论文对照表）。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ms_hto.models.fno import FNO2d
from ms_hto.models.refiner import ConvBlock
from ms_hto.models.sau_fno import SAUFNO2d

BASELINE_ARCHITECTURES = (
    "fno_full",
    "unet_full",
    "fno_unet_parallel",
    "sau_fno",
)


class FullResolutionFNO(nn.Module):
    """直接在 64×64 全分辨率上做谱卷积的 FNO（无 coarse 下采样、无 Child）。

    和 Parent 用的是同一个 `FNO2d` 实现，区别只在**输入分辨率**：
    Parent 先把 64×64 平均池化到 16×16 再做 modes=6 的谱卷积，
    这里保持全分辨率并把 modes 提到 20（否则高频根本进不来）。
    """

    def __init__(
        self,
        in_channels: int,
        width: int = 32,
        modes: int = 20,
        layers: int = 4,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        self.in_channels = in_channels
        self.width = width
        self.modes = modes
        self.layers = layers
        self.network = FNO2d(
            in_channels, width=width, modes=modes, layers=layers, level_head=False
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class FullImageUNet(nn.Module):
    """把 Child 的 3 尺度卷积 U-Net 直接铺到整张 64×64 图上（无 patch、无 Parent）。

    结构与 `PatchRefiner` 的编码器/解码器同构（`ConvBlock` = 2×(3×3 conv +
    GroupNorm + GELU)，平均池化下采样、双线性上采样 + 跳连拼接），
    只是输入不再是 16×16 patch、也不再接收 Parent 条件。这样两个基线与
    MS-HTO 的差别就被限制在「有没有粗-细分解」这一件事上。
    """

    def __init__(
        self, in_channels: int, base_channels: int = 80, scales: int = 3
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        if scales < 2:
            raise ValueError("scales must be at least 2")
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.scales = scales
        channels = [base_channels * 2**index for index in range(scales)]
        self.encoders = nn.ModuleList()
        previous = in_channels
        for value in channels:
            self.encoders.append(ConvBlock(previous, value))
            previous = value
        self.decoders = nn.ModuleList()
        for index in range(scales - 1, 0, -1):
            self.decoders.append(
                ConvBlock(channels[index] + channels[index - 1], channels[index - 1])
            )
        self.head = nn.Conv2d(channels[0], 1, kernel_size=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError(
                f"expected input (B,{self.in_channels},H,W), got {tuple(values.shape)}"
            )
        skips: list[torch.Tensor] = []
        hidden = values
        for index, encoder in enumerate(self.encoders):
            if index:
                hidden = F.avg_pool2d(hidden, kernel_size=2)
            hidden = encoder(hidden)
            if index < len(self.encoders) - 1:
                skips.append(hidden)
        for decoder in self.decoders:
            skip = skips.pop()
            hidden = F.interpolate(
                hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            hidden = decoder(torch.cat((hidden, skip), dim=1))
        return self.head(hidden)


class ParallelFNOUNet(nn.Module):
    """FNO 与 U-Net **并行**读同一份原始输入，最终 ``T = FNO(x) + UNet(x)``。

    这是「FNO + U-Net 并行」的新框架，和 MS-HTO 的「FNO Parent → U-Net Child」
    串联不同：两个分支互不看对方的输出，**同时**从原始功率图出发——

    - ``low_frequency``：``FullResolutionFNO``，感受野是全局谱卷积，负责长程热扩散
      与低频温度趋势（对应报告里 FNO 强、U-Net 弱的低频项）；
    - ``residual``：``FullImageUNet``，感受野是局部 3×3 卷积，负责「功率图 → 热点」
      的局部空间对应（报告里 U-Net 强、FNO 弱的高频项）。

    两个分支输出同分辨率的 1 通道场，直接相加。``zero_init_residual=True``（默认）
    时把 U-Net 的 1×1 输出头零初始化，于是初始模型严格等于纯 FNO 输出、
    残差分支从 0 开始学——与 ``PatchRefiner.residual_head`` 的零初始化约定一致。

    参数量刻意贴近 MS-HTO 的 3.15M（默认配置见 ``baseline_config``），
    这样它能和 ``fno_full`` / ``unet_full`` / MS-HTO 放进同一张对照表。
    """

    def __init__(
        self,
        in_channels: int,
        fno_width: int = 20,
        fno_modes: int = 8,
        fno_layers: int = 4,
        unet_base_channels: int = 80,
        unet_scales: int = 3,
        zero_init_residual: bool = True,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        self.in_channels = in_channels
        self.fno_width = fno_width
        self.fno_modes = fno_modes
        self.fno_layers = fno_layers
        self.unet_base_channels = unet_base_channels
        self.unet_scales = unet_scales
        self.zero_init_residual = bool(zero_init_residual)
        self.low_frequency = FullResolutionFNO(
            in_channels, width=fno_width, modes=fno_modes, layers=fno_layers
        )
        self.residual = FullImageUNet(
            in_channels, base_channels=unet_base_channels, scales=unet_scales
        )
        if self.zero_init_residual:
            nn.init.zeros_(self.residual.head.weight)
            nn.init.zeros_(self.residual.head.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        # 两路并行读同一份原始输入；FNO 出低频场，U-Net 出局部残差，直接相加。
        return self.low_frequency(values) + self.residual(values)


def build_baseline(arch: str, in_channels: int, **kwargs) -> nn.Module:
    """按名字构造基线；未知关键字直接报错，避免配置漂移被静默忽略。"""
    if arch == "fno_full":
        return FullResolutionFNO(in_channels, **kwargs)
    if arch == "unet_full":
        return FullImageUNet(in_channels, **kwargs)
    if arch == "fno_unet_parallel":
        return ParallelFNOUNet(in_channels, **kwargs)
    if arch == "sau_fno":
        return SAUFNO2d(in_channels, **kwargs)
    raise ValueError(
        f"unsupported baseline arch: {arch!r}; choose from {BASELINE_ARCHITECTURES}"
    )



def baseline_from_config(config: dict) -> nn.Module:
    """从检查点里的 ``model_config`` 还原基线模型。"""
    config = dict(config)
    arch = config.pop("arch")
    return build_baseline(arch, **config)


def baseline_config(model: nn.Module) -> dict:
    """给检查点用的 ``model_config``（必须是 `baseline_from_config` 的逆）。"""
    if isinstance(model, FullResolutionFNO):
        return {
            "arch": "fno_full",
            "in_channels": model.in_channels,
            "width": model.width,
            "modes": model.modes,
            "layers": model.layers,
        }
    if isinstance(model, FullImageUNet):
        return {
            "arch": "unet_full",
            "in_channels": model.in_channels,
            "base_channels": model.base_channels,
            "scales": model.scales,
        }
    if isinstance(model, ParallelFNOUNet):
        return {
            "arch": "fno_unet_parallel",
            "in_channels": model.in_channels,
            "fno_width": model.fno_width,
            "fno_modes": model.fno_modes,
            "fno_layers": model.fno_layers,
            "unet_base_channels": model.unet_base_channels,
            "unet_scales": model.unet_scales,
            "zero_init_residual": model.zero_init_residual,
        }
    if isinstance(model, SAUFNO2d):
        return {
            "arch": "sau_fno",
            "in_channels": model.in_channels,
            "width": model.width,
            "modes": model.modes,
            "fourier_layers": model.fourier_layers,
            "unet_layers": model.unet_layers,
            "bypass_base": model.bypass_base,
            "bypass_levels": model.bypass_levels,
            "projection_layers": model.projection_layers,
            "attention_dim": model.attention_dim,
            "attention_residual": model.attention_residual,
            "attention_chunk": model.attention_chunk,
            "attention": model.attention,
            "use_coordinates": model.use_coordinates,
        }
    raise ValueError(f"not a baseline model: {type(model).__name__}")


def baseline_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
