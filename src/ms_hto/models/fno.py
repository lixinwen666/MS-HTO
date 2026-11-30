from __future__ import annotations

import torch
from torch import nn


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        self.weight_top = nn.Parameter(
            scale
            * torch.rand(
                in_channels, out_channels, modes, modes, dtype=torch.cfloat
            )
        )
        self.weight_bottom = nn.Parameter(
            scale
            * torch.rand(
                in_channels, out_channels, modes, modes, dtype=torch.cfloat
            )
        )

    @staticmethod
    def _multiply_modes(
        values: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", values, weights)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = values.shape
        spectrum = torch.fft.rfft2(values, norm="ortho")
        output = torch.zeros(
            batch,
            self.out_channels,
            height,
            width // 2 + 1,
            dtype=spectrum.dtype,
            device=values.device,
        )
        modes_h = min(self.modes, max(1, (height - 1) // 2))
        modes_w = min(self.modes, width // 2 + 1)
        output[:, :, :modes_h, :modes_w] = self._multiply_modes(
            spectrum[:, :, :modes_h, :modes_w],
            self.weight_top[:, :, :modes_h, :modes_w],
        )
        output[:, :, -modes_h:, :modes_w] = self._multiply_modes(
            spectrum[:, :, -modes_h:, :modes_w],
            self.weight_bottom[:, :, :modes_h, :modes_w],
        )
        return torch.fft.irfft2(output, s=(height, width), norm="ortho")


class FNO2d(nn.Module):
    """谱卷积主干 + 一个可选的全局标量出口。

    ``level_head=True`` 时额外给出 ``forward_with_level``：在共享主干之上，
    用 ``GlobalAvgPool → MLP`` 输出一个标量（逐样本电平）。之所以把池化放在
    **主干之后**，是因为电平是全局泛函（与布局有关），先池化输入会丢掉布局信息
    ——``docs/s2_model_diagnostics.md`` 的探针显示「全局矩 + 二次项」对 S2 电平只能
    做到 MAE 1.93 K，远差于让网络自己看场。
    """

    def __init__(
        self,
        in_channels: int,
        width: int = 32,
        modes: int = 6,
        layers: int = 4,
        level_head: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.input_projection = nn.Conv2d(in_channels + 2, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            SpectralConv2d(width, width, modes) for _ in range(layers)
        )
        self.local_layers = nn.ModuleList(
            nn.Conv2d(width, width, kernel_size=1) for _ in range(layers)
        )
        self.output_projection = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width, 1, kernel_size=1),
        )
        self.level_head: nn.Sequential | None = (
            nn.Sequential(
                nn.Linear(width, width),
                nn.GELU(),
                nn.Linear(width, 1),
            )
            if level_head
            else None
        )

    @staticmethod
    def _coordinates(values: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = values.shape
        y = torch.linspace(-1.0, 1.0, height, device=values.device, dtype=values.dtype)
        x = torch.linspace(-1.0, 1.0, width, device=values.device, dtype=values.dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=0)
        return grid.unsqueeze(0).expand(batch, -1, -1, -1)

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        """共享谱卷积主干：``forward`` 与 ``forward_with_level`` 都复用这一段。"""
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError(
                f"expected input (B,{self.in_channels},H,W), got {tuple(values.shape)}"
            )
        hidden = self.input_projection(
            torch.cat((values, self._coordinates(values)), dim=1)
        )
        for spectral, local in zip(self.spectral_layers, self.local_layers):
            hidden = torch.nn.functional.gelu(spectral(hidden) + local(hidden))
        return hidden

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.output_projection(self.encode(values))

    def forward_with_level(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 ``(场, 电平)``：场为 ``(B,1,H,W)``，电平为 ``(B,1)``（均为归一化单位）。"""
        if self.level_head is None:
            raise ValueError("this FNO2d was built without a level head")
        hidden = self.encode(values)
        level = self.level_head(hidden.mean(dim=(2, 3)))
        return self.output_projection(hidden), level

