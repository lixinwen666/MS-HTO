from __future__ import annotations

import torch


def temperature_metrics(
    prediction: torch.Tensor, target: torch.Tensor
) -> dict[str, float]:
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes differ: {prediction.shape} vs {target.shape}"
        )
    error = prediction.float() - target.float()
    return {
        "mae_K": float(error.abs().mean().item()),
        "rmse_K": float(error.square().mean().sqrt().item()),
        "max_abs_error_K": float(error.abs().max().item()),
    }


class MetricAccumulator:
    def __init__(self) -> None:
        self.absolute_sum = 0.0
        self.square_sum = 0.0
        self.max_absolute = 0.0
        self.count = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        if prediction.shape != target.shape:
            raise ValueError(
                f"prediction and target shapes differ: {prediction.shape} vs {target.shape}"
            )
        error = (prediction.float() - target.float()).abs()
        self.absolute_sum += float(error.sum().item())
        self.square_sum += float(error.square().sum().item())
        self.max_absolute = max(self.max_absolute, float(error.max().item()))
        self.count += error.numel()

    def compute(self) -> dict[str, float]:
        if self.count == 0:
            raise ValueError("cannot compute metrics without any pixels")
        return {
            "mae_K": self.absolute_sum / self.count,
            "rmse_K": (self.square_sum / self.count) ** 0.5,
            "max_abs_error_K": self.max_absolute,
        }
