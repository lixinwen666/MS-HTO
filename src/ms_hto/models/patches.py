from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _padded_size(size: int, patch_size: int, stride: int) -> int:
    if size <= patch_size:
        return patch_size
    steps = math.ceil((size - patch_size) / stride)
    return patch_size + steps * stride


def _hann_window(patch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    one_dimensional = torch.hann_window(
        patch_size, periodic=False, device=device, dtype=dtype
    ).clamp_min(0.05)
    return torch.outer(one_dimensional, one_dimensional)


def assemble_refined_field(
    refiner: nn.Module,
    values: torch.Tensor,
    parent_field: torch.Tensor,
    patch_size: int,
    overlap: int,
    patch_batch_size: int = 32,
    use_condition: bool = True,
) -> torch.Tensor:
    """把 ``(values, 条件)`` 逐 patch 送进 Child，再按 Hann 权重拼回全场。

    ``refiner`` 可以是 U-Net 版 :class:`~ms_hto.models.refiner.PatchRefiner`，
    也可以是 GNO 版 :class:`~ms_hto.models.gno.GraphKernelRefiner`——两者签名相同：
    ``refiner(patch (B,C,P,P), condition (B,1,P,P) | None) -> residual (B,1,P,P)``。
    """
    if values.ndim != 4 or parent_field.shape != (
        values.shape[0],
        1,
        values.shape[2],
        values.shape[3],
    ):
        raise ValueError("values and parent_field must have shapes (B,C,H,W) and (B,1,H,W)")
    if not 0 <= overlap < patch_size:
        raise ValueError("overlap must be in [0, patch_size)")
    if patch_batch_size < 1:
        raise ValueError("patch_batch_size must be positive")

    stride = patch_size - overlap
    batch, channels, height, width = values.shape
    padded_h = _padded_size(height, patch_size, stride)
    padded_w = _padded_size(width, patch_size, stride)
    pad = (0, padded_w - width, 0, padded_h - height)
    padded_values = F.pad(values, pad, mode="replicate")
    padded_parent = F.pad(parent_field, pad, mode="replicate")
    value_columns = F.unfold(padded_values, kernel_size=patch_size, stride=stride)
    parent_columns = F.unfold(padded_parent, kernel_size=patch_size, stride=stride)
    patch_count = value_columns.shape[-1]
    value_patches = (
        value_columns.transpose(1, 2)
        .reshape(batch * patch_count, channels, patch_size, patch_size)
    )
    parent_patches = (
        parent_columns.transpose(1, 2)
        .reshape(batch * patch_count, 1, patch_size, patch_size)
    )

    residuals = []
    for start in range(0, value_patches.shape[0], patch_batch_size):
        stop = start + patch_batch_size
        condition = parent_patches[start:stop] if use_condition else None
        residuals.append(refiner(value_patches[start:stop], condition))
    residual_patches = torch.cat(residuals, dim=0).reshape(
        batch, patch_count, patch_size * patch_size
    )
    window = _hann_window(patch_size, values.device, values.dtype).reshape(1, 1, -1)
    weighted_columns = (residual_patches * window).transpose(1, 2)
    residual_sum = F.fold(
        weighted_columns,
        output_size=(padded_h, padded_w),
        kernel_size=patch_size,
        stride=stride,
    )
    weight_columns = window.transpose(1, 2).expand(1, -1, patch_count)
    weights = F.fold(
        weight_columns,
        output_size=(padded_h, padded_w),
        kernel_size=patch_size,
        stride=stride,
    )
    residual = residual_sum / weights.clamp_min(torch.finfo(values.dtype).eps)
    return (padded_parent + residual)[..., :height, :width]
