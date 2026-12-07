"""SAU-FNO：Self-Attention U-Net Fourier Neural Operator 的复现。

文献
----
Z. Huang, H. Wang, W. Yang, M. Tang, D. Xie, T.-J. Lin, Y. Zhang, W. W. Xing,
L. He, "Self-Attention to Operator Learning-based 3D-IC Thermal Simulation",
DAC 2025, arXiv:2510.15968v2（下文 §/Eq. 编号均指该版本）。

论文结构（Fig. 1 / Eq. 7–11）
----------------------------
::

    a(x) --P--> [L 个 Fourier 层] --> [M 个 U-Fourier 层] --> 自注意力块 --Q--> T(x)

        纯 Fourier 层 (Eq. 6)：v <- σ(K v + W v)
        U-Fourier 层  (Eq. 8)：v <- σ(K v + U v + W v)

- ``K``：谱卷积，直接用本仓库 `fno.SpectralConv2d`（低秩截断 + 反变换）；
- ``U``：**层内** U-Net 旁路（§III-A「integrating a U-Net bypass in each
  U-Fourier layer」），拿本层的隐特征图做局部 3×3 卷积补高频，见 `UNetBypass`；
- ``W``：1×1 线性算子；``σ`` = GELU（§II-B 明确用 GELU，不是 ReLU）；
- 自注意力块（§III-B）：**只加在最后一层之后**——论文实测「加在所有层后」
  与「只加最后一层或两层」效果接近，故为省算力只留一处。

与 MS-HTO 及其它基线的结构差别（这是本类存在的意义）
--------------------------------------------------
1. U-Net 是**逐层旁路相加** ``σ(K+U+W)``，既不是 MS-HTO 的「Parent 低频场 →
   Child 16×16 patch 细化」两段式，也不是 `ParallelFNOUNet` 的「两个独立分支
   输出相加」；
2. 注意力只在最后、且是空间 softmax + 通道门控的联合形式（`SelfAttentionBlock`）；
3. 论文原版在 64×64 上跑 ``width=32``、结构 ``[12, 12, 2]``（= [L, M, 投影层数]），
   参数量远超 3.15M；做同参数量对比时必须把 L/M/旁路宽度压下来，因此全部可配，
   默认值取「3.15M 预算下能放得下的配置」（见 `sau_fno_default_config`）。

口径提醒：``modes`` 决定谱截断。64×64 输入上 ``modes=12`` 对应 64/12 ≈ 5.33 px
的最短波长，与 MS-HTO Parent 的带宽（32 粗格 / 12 模态 × 2 px ≈ 5.33 px）
**同一量级**；``modes=8`` 则只有 8 px，比 Parent 更粗——这正是旧并行基线吃亏的
地方之一。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ms_hto.models.fno import SpectralConv2d


class UNetBypass(nn.Module):
    """U-Fourier 层内部的 U-Net 旁路 ``U``（§III-A）。

    论文原版：编码器 4 层 3×3 卷积 + ReLU，特征图 [64, 128, 256, 512]；
    解码器用双线性插值 + 3×3 卷积回到 [512, 256, 128, 64]。

    本实现结构同构（平均池化下采样、跳连拼接、双线性上采样、ReLU、3×3 卷积），
    只把 ``base``/``levels`` 参数化，以便把参数量压进 3.15M 预算：``levels`` 个
    尺度对应通道 ``base·2^i``，最后用 3×3 卷积映回 ``channels``。
    """

    def __init__(self, channels: int, base: int = 16, levels: int = 3) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        if base < 1:
            raise ValueError("base must be positive")
        if levels < 1:
            raise ValueError("levels must be at least 1")
        self.channels = channels
        self.base = base
        self.levels = levels
        widths = [base * 2**index for index in range(levels)]
        self.encoders = nn.ModuleList()
        previous = channels
        for value in widths:
            self.encoders.append(
                nn.Sequential(
                    nn.Conv2d(previous, value, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                )
            )
            previous = value
        self.decoders = nn.ModuleList()
        for index in range(levels - 1, 0, -1):
            self.decoders.append(
                nn.Sequential(
                    nn.Conv2d(
                        widths[index] + widths[index - 1],
                        widths[index - 1],
                        kernel_size=3,
                        padding=1,
                    ),
                    nn.ReLU(inplace=True),
                )
            )
        self.head = nn.Conv2d(widths[0], channels, kernel_size=3, padding=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = values
        skips: list[torch.Tensor] = []
        for index, encoder in enumerate(self.encoders):
            if index:
                hidden = F.avg_pool2d(hidden, kernel_size=2)
            hidden = encoder(hidden)
            skips.append(hidden)
        skips.pop()  # 最深层是瓶颈，不做跳连
        for decoder in self.decoders:
            skip = skips.pop()
            hidden = F.interpolate(
                hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            hidden = decoder(torch.cat((hidden, skip), dim=1))
        return self.head(hidden)


class SelfAttentionBlock(nn.Module):
    """§III-B / Fig. 2 的自注意力块：空间 softmax 注意力 + 通道门控。

    Eq. (9)：``Q = Wq Vt``、``K = Wk Vt``、``s_ij = Q_i^T K_j``、
    ``As = softmax_i(s_ij)``、``Ac = Wh Vt``；四个算子都是 1×1 卷积，
    因此保留 mesh-invariance（论文特别强调这一点）。

    Eq. (10) 原文写作 ``Vt' = As ⊗ Ac``，但 ``As`` 是 ``[B,N,N]``、``Ac`` 是
    ``[B,C,N]``，逐元素乘在维度上并不成立。按其 Fig. 2 与被引的 non-local 算子
    （Wang et al. 2018，即论文引文 [29]）的通用形式，这里取
    ``Vt' = Wp(As @ V) ⊙ Ac``，其中 ``V = Wv Vt``：

    - ``As @ V``：标准的自注意力聚合（全局/长程依赖）；
    - ``⊙ Ac``：通道门控，``Ac`` 不做 softmax，与论文一致；
    - ``residual=True``（默认）再加回 ``Vt``，使该块初值接近恒等。论文未明写
      残差，故留了关闭开关（``--no-attention-residual`` 可复现字面形式），
      并把它作为敏感性项写进报告。

    ``N = H·W = 4096``，``As`` 是 4096²，因此按**查询**分块（``chunk``）计算：
    分块只切查询维，数学上与一次性计算等价。``chunk=0`` 表示不分块。
    """

    def __init__(
        self,
        channels: int,
        dim: int | None = None,
        residual: bool = True,
        chunk: int = 1024,
        channel_gate: bool = True,
    ) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        self.channels = channels
        self.dim = channels if dim is None else int(dim)
        if self.dim < 1:
            raise ValueError("dim must be positive")
        self.residual = bool(residual)
        self.chunk = int(chunk)
        self.channel_gate = bool(channel_gate)
        self.query = nn.Conv2d(channels, self.dim, kernel_size=1)
        self.key = nn.Conv2d(channels, self.dim, kernel_size=1)
        self.value = nn.Conv2d(channels, self.dim, kernel_size=1)
        self.channel = nn.Conv2d(channels, channels, kernel_size=1)
        self.project: nn.Module = (
            nn.Identity()
            if self.dim == channels
            else nn.Conv2d(self.dim, channels, kernel_size=1)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = values.shape
        scale = self.dim**-0.5
        query = self.query(values).flatten(2) * scale  # (B,d,N)
        key = self.key(values).flatten(2)
        value = self.value(values).flatten(2)
        tokens = query.shape[-1]
        step = tokens if self.chunk <= 0 else min(self.chunk, tokens)
        chunks: list[torch.Tensor] = []
        for start in range(0, tokens, step):
            block = query[:, :, start : start + step]
            scores = torch.softmax(
                torch.einsum("bdn,bdm->bnm", block, key), dim=-1
            )
            chunks.append(torch.einsum("bnm,bdm->bdn", scores, value))
        spatial = torch.cat(chunks, dim=-1).view(batch, self.dim, height, width)
        spatial = self.project(spatial)
        if self.channel_gate:
            spatial = spatial * self.channel(values)
        if self.residual:
            spatial = values + spatial
        return spatial


class UFourierLayer(nn.Module):
    """Eq. (8)：``v <- σ(K v + U v + W v)``（谱卷积 + U-Net 旁路 + 1×1 线性）。"""

    def __init__(
        self,
        channels: int,
        modes: int,
        bypass_base: int = 16,
        bypass_levels: int = 3,
    ) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(channels, channels, modes)
        self.bypass = UNetBypass(channels, base=bypass_base, levels=bypass_levels)
        self.local = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.gelu(
            self.spectral(values) + self.bypass(values) + self.local(values)
        )


class FourierLayer(nn.Module):
    """Eq. (6) 的纯 Fourier 层：``v <- σ(K v + W v)``。"""

    def __init__(self, channels: int, modes: int) -> None:
        super().__init__()
        self.spectral = SpectralConv2d(channels, channels, modes)
        self.local = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spectral(values) + self.local(values))


class SAUFNO2d(nn.Module):
    """SAU-FNO：提升 → L 个 Fourier 层 → M 个 U-Fourier 层 → 注意力 → 投影。

    超参数与论文的对应关系：

    ==================  ====================================================
    本类参数             论文含义
    ==================  ====================================================
    ``width``           提升后的通道数 c（论文 "width"）
    ``modes``           谱截断模态数（论文未写死，follow [34][35]）
    ``fourier_layers``  L，纯 Fourier 层数（结构里的第一个数）
    ``unet_layers``     M，U-Fourier 层数（结构里的第二个数）
    ``projection_layers`` 投影 Q 的层数（结构里的第三个数）
    ``bypass_base/level`` 层内 U-Net 的宽度/尺度数（原版 4 层 [64..512]）
    ==================  ====================================================
    """

    def __init__(
        self,
        in_channels: int,
        width: int = 48,
        modes: int = 12,
        fourier_layers: int = 2,
        unet_layers: int = 2,
        bypass_base: int = 31,
        bypass_levels: int = 3,
        projection_layers: int = 2,
        attention_dim: int | None = None,
        attention_residual: bool = True,
        attention_chunk: int = 1024,
        attention: bool = True,
        use_coordinates: bool = True,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
        if width < 1:
            raise ValueError("width must be positive")
        if fourier_layers < 0 or unet_layers < 0:
            raise ValueError("layer counts must be non-negative")
        if fourier_layers + unet_layers < 1:
            raise ValueError("at least one Fourier layer is required")
        if projection_layers < 1:
            raise ValueError("projection_layers must be at least 1")
        self.in_channels = in_channels
        self.width = width
        self.modes = modes
        self.fourier_layers = fourier_layers
        self.unet_layers = unet_layers
        self.bypass_base = bypass_base
        self.bypass_levels = bypass_levels
        self.projection_layers = projection_layers
        self.attention_dim = width if attention_dim is None else int(attention_dim)
        self.attention_residual = bool(attention_residual)
        self.attention_chunk = int(attention_chunk)
        self.attention = bool(attention)
        self.use_coordinates = bool(use_coordinates)

        lifted = in_channels + (2 if self.use_coordinates else 0)
        self.input_projection = nn.Conv2d(lifted, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            FourierLayer(width, modes) for _ in range(fourier_layers)
        )
        self.unet_spectral_layers = nn.ModuleList(
            UFourierLayer(width, modes, bypass_base, bypass_levels)
            for _ in range(unet_layers)
        )
        self.self_attention: SelfAttentionBlock | None = (
            SelfAttentionBlock(
                width,
                dim=self.attention_dim,
                residual=self.attention_residual,
                chunk=self.attention_chunk,
            )
            if self.attention
            else None
        )
        modules: list[nn.Module] = []
        for _ in range(projection_layers - 1):
            modules.extend((nn.Conv2d(width, width, kernel_size=1), nn.GELU()))
        modules.append(nn.Conv2d(width, 1, kernel_size=1))
        self.output_projection = nn.Sequential(*modules)

    @staticmethod
    def _coordinates(values: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = values.shape
        y = torch.linspace(-1.0, 1.0, height, device=values.device, dtype=values.dtype)
        x = torch.linspace(-1.0, 1.0, width, device=values.device, dtype=values.dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=0)
        return grid.unsqueeze(0).expand(batch, -1, -1, -1)

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        """提升 + 谱卷积主干 + 注意力：返回 ``(B,width,H,W)`` 隐特征。"""
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError(
                f"expected input (B,{self.in_channels},H,W), got {tuple(values.shape)}"
            )
        if self.use_coordinates:
            hidden = self.input_projection(
                torch.cat((values, self._coordinates(values)), dim=1)
            )
        else:
            hidden = self.input_projection(values)
        for layer in self.spectral_layers:
            hidden = layer(hidden)
        for layer in self.unet_spectral_layers:
            hidden = layer(hidden)
        if self.self_attention is not None:
            hidden = self.self_attention(hidden)
        return hidden

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.output_projection(self.encode(values))


def sau_fno_default_config(in_channels: int, **overrides: object) -> dict:
    """3.15M 预算下对齐 MS-HTO（3,150,019）的默认配置。

    ``width=48, modes=12, L=2, M=2, bypass_base=31``——总参数 3,162,447（+0.39%），
    4 个谱层与 ``fno_full`` 的层数一致，modes=12 与 Parent 的 5.33 px 带宽对齐。
    """
    config: dict = {
        "arch": "sau_fno",
        "in_channels": in_channels,
        "width": 48,
        "modes": 12,
        "fourier_layers": 2,
        "unet_layers": 2,
        "bypass_base": 31,
        "bypass_levels": 3,
        "projection_layers": 2,
        "attention_dim": 48,
        "attention_residual": True,
        "attention_chunk": 1024,
        "attention": True,
        "use_coordinates": True,
    }
    config.update(overrides)
    return config
