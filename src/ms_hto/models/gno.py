"""图核网络（Graph Neural Operator, GNO）版本的局部细化器。

结构对应 Li et al. 2020（*Neural Operator: Graph Kernel Network for PDEs*）的
迭代式图核积分

```text
v_{t+1}(x) = σ( W v_t(x) + (1/|N(x)|) Σ_{y∈N(x)} κ(v_t(x), v_t(y)) v_t(y) )
```

与本仓库 U-Net 版 ``PatchRefiner`` 一一对应的三件事：

1. **节点 = patch 内的像素**（16×16 → 256 个节点），消息传递在像素网格上做，
   因此算子的感受野是「层数 × 邻域半径」，不受 3×3 卷积核的限制；
2. **邻域图是 patch 内固定的 ``(2r+1)²`` 网格窗口**（默认 ``radius=1`` → 3×3 图、
   9 个邻居含自身；``radius=2`` → 5×5 图、25 个邻居），边界零填充——与
   ``nn.Conv2d`` 的口径一致，patch 之间再由 Hann 权重叠接；``F.unfold`` 一次
   取出全部邻居，比逐边 ``gather`` 快一个量级（int64 索引的带宽比数据本身还贵）；
   ``radius=2`` 在 16×16 patch 上只多覆盖 2 个像素，实测耗时约 ×2，故默认 1；
3. **核 κ 用「点积 + 逐邻域位置偏置 + softmax 归一化」近似**，即在固定图上做一次
   单头注意力：``κ(v_x, v_y) ∝ exp(⟨q(x), k(y)⟩/√C + b_{y-x})``。相比原文用 MLP
   做核，点积核的参数量/算力低一个量级，才能在 256 个节点上跑得动；
   位置偏置 ``b`` 只依赖相对位移（平移不变），所以这个核仍是卷积核的推广。

初始化约定与 U-Net 版严格一致：``residual_head`` 与条件路径全部零初始化，
初始输出逐位等于 0——阶段 ② 的无条件预训练、阶段 ③ 才打开条件注入
（``docs/s2_model_diagnostics.md`` §3–§4）。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ms_hto.models.refiner import CONDITION_INJECTIONS, ConditionInjection, _group_count


def neighbourhood_offsets(radius: int = 1) -> tuple[tuple[int, int], ...]:
    """Chebyshev 环 1..radius 的全部偏移，不含自身（ring-1 为 8 邻域）。

    仅用于文档/测试里描述「5×5 窗口 = 中心 + ring-1 + ring-2」这层几何关系；
    热路径走 :func:`neighbourhood_patches` 的 ``unfold``。
    """
    if radius < 1:
        raise ValueError("radius must be at least 1")
    offsets: list[tuple[int, int]] = []
    for ring in range(1, radius + 1):
        for di in range(-ring, ring + 1):
            for dj in range(-ring, ring + 1):
                if max(abs(di), abs(dj)) == ring:
                    offsets.append((di, dj))
    return tuple(offsets)


def neighbourhood_patches(field: torch.Tensor, radius: int = 1) -> torch.Tensor:
    """把固定邻域图上的邻居堆成 ``(B,(2r+1)^2,C,H*W)``，零填充边界。

    ``F.unfold`` 一次取出 ``(2r+1)²`` 窗口内的全部邻居（含自身），等价于在稠密
    网格图上的邻接查询；比逐个边 ``shift``/``gather`` 快一个量级
    （后者需要 8 字节 int64 索引，读索引就比读数据贵）。
    边界用零填充，与 ``nn.Conv2d`` 的口径一致；patch 之间还有 Hann 权重叠接。
    """
    if radius < 1:
        raise ValueError("radius must be at least 1")
    window = 2 * radius + 1
    patches = F.unfold(field, kernel_size=window, padding=radius)
    batch, _, nodes = patches.shape
    return patches.view(batch, -1, window * window, nodes).permute(0, 2, 1, 3)


def _coordinate_grid(field: torch.Tensor) -> torch.Tensor:
    """patch 内的归一化坐标 ``(1,2,H,W)``，范围 [-1,1]。"""
    height, width = field.shape[-2:]
    y = torch.linspace(-1.0, 1.0, height, device=field.device, dtype=field.dtype)
    x = torch.linspace(-1.0, 1.0, width, device=field.device, dtype=field.dtype)
    return torch.stack(
        (y[:, None].expand(height, width), x[None, :].expand(height, width))
    )


class GraphKernelBlock(nn.Module):
    """一步图核积分 + 逐点 MLP，两者都是残差连接。"""

    def __init__(
        self,
        channels: int,
        radius: int = 1,
        mlp_ratio: int = 2,
    ) -> None:
        super().__init__()
        if radius < 1:
            raise ValueError("radius must be at least 1")
        self.radius = radius
        self.norm_kernel = nn.GroupNorm(_group_count(channels), channels)
        self.query = nn.Conv2d(channels, channels, kernel_size=1)
        self.key = nn.Conv2d(channels, channels, kernel_size=1)
        self.value = nn.Conv2d(channels, channels, kernel_size=1)
        # 逐邻域位置偏置：只依赖相对位移，因此平移不变（卷积核的特例）
        self.kernel_bias = nn.Parameter(torch.zeros((2 * radius + 1) ** 2))
        self.projection = nn.Conv2d(channels, channels, kernel_size=1)
        hidden_channels = mlp_ratio * channels
        self.norm_mlp = nn.GroupNorm(_group_count(channels), channels)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, kernel_size=1),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        values = self.norm_kernel(hidden)
        batch, channels, height, width = values.shape
        query = self.query(values).flatten(2).unsqueeze(1)  # (B,1,C,N)
        key = neighbourhood_patches(self.key(values), self.radius)  # (B,k,C,N)
        value = neighbourhood_patches(self.value(values), self.radius)
        # 核 κ(v_x, v_y) ∝ exp(⟨q(x), k(y)⟩/√C + b_{y-x})，softmax 逐节点归一化
        logits = (query * key).sum(dim=2) * channels**-0.5
        logits = logits + self.kernel_bias.view(1, -1, 1)
        weights = torch.softmax(logits, dim=1)  # (B,k,N)
        message = (weights.unsqueeze(2) * value).sum(dim=1)  # (B,C,N)
        hidden = hidden + self.projection(message.view(batch, channels, height, width))
        return hidden + self.mlp(self.norm_mlp(hidden))



class GraphKernelRefiner(nn.Module):
    """与 :class:`ms_hto.models.refiner.PatchRefiner` 接口一致的 GNO 细化器。

    ``condition_injection`` 语义沿用 U-Net 版：

    - ``"bottleneck"``（默认）：条件只在入口注入一次（零初始化 1×1 conv），
      相当于 U-Net 里「只在 4×4 bottleneck 加低频图」的历史口径；
    - ``"full"``：每一层图核积分之前都做 ``ConditionInjection``
      （FiLM + 全局上下文向量），Child 因此在全分辨率上都能用上 Parent 场。
    """

    def __init__(
        self,
        in_channels: int,
        base_channels: int = 32,
        condition_injection: str = "bottleneck",
        layers: int = 8,
        radius: int = 1,
        mlp_ratio: int = 2,
    ) -> None:
        super().__init__()
        if condition_injection not in CONDITION_INJECTIONS:
            raise ValueError(
                f"unsupported condition_injection: {condition_injection!r}; "
                f"choose from {CONDITION_INJECTIONS}"
            )
        if layers < 1:
            raise ValueError("layers must be at least 1")
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.layers = layers
        self.radius = radius
        self.condition_injection = condition_injection
        # 输入特征 = 归一化输入通道 + patch 内归一化坐标（算子本身没有隐式位置）
        self.input_projection = nn.Conv2d(in_channels + 2, base_channels, kernel_size=1)
        if condition_injection == "bottleneck":
            self.condition_projection = nn.Conv2d(1, base_channels, kernel_size=1)
            nn.init.zeros_(self.condition_projection.weight)
            nn.init.zeros_(self.condition_projection.bias)
            self._condition_module_names: tuple[str, ...] = ("condition_projection",)
        else:
            for index in range(layers):
                self.add_module(
                    f"condition_layer{index}", ConditionInjection(base_channels)
                )
            self._condition_module_names = tuple(
                f"condition_layer{index}" for index in range(layers)
            )
        self.blocks = nn.ModuleList(
            GraphKernelBlock(base_channels, radius=radius, mlp_ratio=mlp_ratio)
            for _ in range(layers)
        )
        self.output_norm = nn.GroupNorm(_group_count(base_channels), base_channels)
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

    def forward(
        self, values: torch.Tensor, parent_condition: torch.Tensor | None = None
    ) -> torch.Tensor:
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError(
                f"expected input (B,{self.in_channels},H,W), got {tuple(values.shape)}"
            )
        if values.shape[-2] < 2 or values.shape[-1] < 2:
            raise ValueError("patch dimensions must each be at least 2")
        height, width = values.shape[-2:]
        coordinates = _coordinate_grid(values).expand(values.shape[0], -1, -1, -1)
        hidden = self.input_projection(torch.cat((values, coordinates), dim=1))
        condition = parent_condition
        if condition is not None and condition.shape[-2:] != (height, width):
            condition = F.interpolate(
                condition, size=(height, width), mode="bilinear", align_corners=False
            )
        if self.condition_injection == "bottleneck" and condition is not None:
            hidden = hidden + self.condition_projection(condition)
        for index, block in enumerate(self.blocks):
            if self.condition_injection != "bottleneck" and condition is not None:
                hidden = getattr(self, f"condition_layer{index}")(hidden, condition)
            hidden = block(hidden)
        return self.residual_head(F.gelu(self.output_norm(hidden)))
