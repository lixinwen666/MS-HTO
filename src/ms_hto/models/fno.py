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
    def __init__(
        self,
        in_channels: int,
        width: int = 32,
        modes: int = 6,
        layers: int = 4,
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

    @staticmethod
    def _coordinates(values: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = values.shape
        y = torch.linspace(-1.0, 1.0, height, device=values.device, dtype=values.dtype)
        x = torch.linspace(-1.0, 1.0, width, device=values.device, dtype=values.dtype)
        grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((grid_x, grid_y), dim=0)
        return grid.unsqueeze(0).expand(batch, -1, -1, -1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError(
                f"expected input (B,{self.in_channels},H,W), got {tuple(values.shape)}"
            )
        hidden = self.input_projection(
            torch.cat((values, self._coordinates(values)), dim=1)
        )
        for spectral, local in zip(self.spectral_layers, self.local_layers):
            hidden = torch.nn.functional.gelu(spectral(hidden) + local(hidden))
        return self.output_projection(hidden)
