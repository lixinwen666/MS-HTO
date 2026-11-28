from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ms_hto.models.fno import FNO2d
from ms_hto.models.patches import assemble_refined_field
from ms_hto.models.refiner import PatchRefiner


class MSHTO(nn.Module):
    """Global FNO predictor followed by a conditioned local residual refiner."""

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
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels must be positive")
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
        self.parent = FNO2d(in_channels, width=width, modes=fno_modes)
        self.refiner = PatchRefiner(
            in_channels,
            base_channels=unet_base_channels,
            condition_injection=condition_injection,
        )

    def predict_parent(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 4 or values.shape[1] != self.in_channels:
            raise ValueError(
                f"expected input (B,{self.in_channels},H,W), got {tuple(values.shape)}"
            )
        coarse_input = F.adaptive_avg_pool2d(
            values, output_size=(self.coarse_size, self.coarse_size)
        )
        coarse_prediction = self.parent(coarse_input)
        return F.interpolate(
            coarse_prediction,
            size=values.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(
        self, values: torch.Tensor, use_condition: bool = True
    ) -> torch.Tensor:
        parent_field = self.predict_parent(values)
        return assemble_refined_field(
            self.refiner,
            values,
            parent_field,
            patch_size=self.patch_size,
            overlap=self.patch_overlap,
            patch_batch_size=self.patch_batch_size,
            use_condition=use_condition,
        )
