#!/usr/bin/env python3
"""把满量模型的测试误差按「频段 / patch 相位 / 梯度 / 边界 / 平滑度」拆开。

只读 ``scripts/eval_report.py`` 写出的 ``eval_samples.npz``（``power``/``target``/``prediction``），
不重新推理，因此可以在任何一次评估产物上直接跑。回答的问题：

1. 误差功率落在哪个频段？低 k（整体电平、低频形状）还是高 k（细节、热点）？
   若误差集中在 k<=4，说明瓶颈是**全局路径**（Parent 与标准化中心），
   换更强的局部算子（GNO / U-Net 变体）能改善的高频段只占很小一部分。
2. 误差是否随 patch 相位（``i % stride``）变化？用来判断 Hann 加权的拼接是否有残留缝。
3. 误差是否集中在高 |grad T| 像素（热点与边界）？
4. 输出是"过平滑"还是"带噪"？对预测做高斯模糊 / 反锐化后 MAE 变好还是变差。

用法示例：

    python3 scripts/error_decomposition.py outputs/level4_full30/eval_report/eval_samples.npz
    python3 scripts/error_decomposition.py outputs/level4_full30/eval_report --stride 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def radial_power(field: np.ndarray) -> np.ndarray:
    """``|rfft2|^2`` 按半径分箱后对样本取均值（``field`` 形状 ``(N,H,W)``，已去均值）。"""
    spectrum = np.abs(np.fft.rfft2(field, norm="ortho")) ** 2
    height, width = field.shape[-2:]
    ky = np.fft.fftfreq(height)[:, None]
    kx = np.fft.rfftfreq(width)[None, :]
    radius = np.sqrt(ky**2 + kx**2) * height
    bins = np.arange(0, height // 2 + 1)
    index = np.digitize(radius.ravel(), bins) - 1
    power = spectrum.reshape(field.shape[0], -1)
    totals = np.zeros((field.shape[0], bins.size - 1))
    for sample in range(field.shape[0]):
        np.add.at(totals[sample], np.clip(index, 0, bins.size - 2), power[sample])
    return totals.mean(axis=0)


def gaussian_blur(field: np.ndarray, sigma: float) -> np.ndarray:
    """可分离高斯模糊，边界用 ``edge`` 复制（与 ``F.pad(..., mode="replicate")`` 一致）。"""
    radius = max(1, int(round(3 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-(offsets**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    padded = np.pad(field, ((0, 0), (0, 0), (radius, radius)), mode="edge")
    out = sum(k * padded[..., i : i + field.shape[-1]] for i, k in enumerate(kernel))
    padded = np.pad(out, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    return sum(k * padded[:, i : i + field.shape[1], :] for i, k in enumerate(kernel))


def resolve_npz(path: Path) -> Path:
    if path.is_dir():
        return path / "eval_samples.npz"
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="eval_samples.npz 或其所在目录")
    parser.add_argument("--stride", type=int, default=8, help="patch stride（默认 16-8=8）")
    parser.add_argument("--bands", default="1,4,12", help="频段切分用的 k 上界，逗号分隔")
    args = parser.parse_args()

    data = np.load(resolve_npz(args.path).expanduser())
    target = data["target"].astype(np.float64)
    prediction = data["prediction"].astype(np.float64)
    error = prediction - target
    abs_error = np.abs(error)
    print(f"== {args.path}  samples={target.shape[0]}  MAE={abs_error.mean():.4f} K")

    err_power = radial_power(error - error.mean(axis=(1, 2), keepdims=True))
    truth_power = radial_power(target - target.mean(axis=(1, 2), keepdims=True))
    total = err_power.sum()
    bounds = [int(value) for value in args.bands.split(",")]
    print("\n-- 误差功率的频段分布")
    low = 0
    for upper in bounds:
        share = 100 * err_power[low + 1 : upper + 1].sum() / total
        label = f"k<={upper}" if low == 0 else f"k={low + 1}-{upper}"
        print(f"  {label:<9} {share:6.2f}%")
        low = upper
    share = 100 * err_power[low + 1 :].sum() / total
    print(f"  {'k>=' + str(low + 1):<9} {share:6.2f}%")

    print("\n-- 逐 k：误差功率 / 真值功率（比值越大 = 该频率重建越差）")
    for k in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        if k >= err_power.size:
            break
        ratio = err_power[k] / max(truth_power[k], 1e-12)
        print(f"  k={k:>2}  误差 {err_power[k]:10.3f}  真值 {truth_power[k]:10.3f}  比 {ratio:6.3f}")

    phases = np.array(
        [
            [abs_error[:, i :: args.stride, j :: args.stride].mean() for j in range(args.stride)]
            for i in range(args.stride)
        ]
    )
    print(f"\n-- patch 相位（mod {args.stride}）")
    print(
        f"  全局 {abs_error.mean():.4f} K，相位最小 {phases.min():.4f} / 最大 {phases.max():.4f} K，"
        f"极差 {phases.max() - phases.min():.4f} K，变异系数 {phases.std() / phases.mean() * 100:.2f}%"
    )

    grad_y, grad_x = np.gradient(target, axis=(1, 2))
    gradient = np.hypot(grad_x, grad_y)
    edges = np.quantile(gradient, np.linspace(0, 1, 11))
    print("\n-- 按 |grad T| 十分位统计 MAE")
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (gradient >= low) & (gradient <= high)
        if mask.any():
            print(f"  {low:6.2f}-{high:6.2f}: MAE {abs_error[mask].mean():.4f} K（{100 * mask.mean():.1f}% 像素）")

    means = target.mean(axis=(1, 2))
    print("\n-- 按样本真值均值四分位统计偏差")
    quantiles = np.quantile(means, [0, 0.25, 0.5, 0.75, 1.0])
    for low, high in zip(quantiles[:-1], quantiles[1:]):
        mask = (means >= low) & (means <= high)
        print(
            f"  T̄ {low:7.2f}-{high:7.2f}: bias {error[mask].mean():+7.3f} K，"
            f"MAE {abs_error[mask].mean():6.4f} K"
        )

    print("\n-- 到边界距离上的 MAE")
    for ring in range(4):
        region = abs_error.copy()
        region[:, ring + 1 : -(ring + 1), ring + 1 : -(ring + 1)] = np.nan
        print(f"  ring {ring}: MAE {np.nanmean(region):.4f} K")

    print("\n-- 模糊 / 锐化后的 MAE（判断过平滑还是带噪）")
    for sigma in (0.4, 0.7, 1.0):
        print(f"  blur σ={sigma}: MAE {np.abs(gaussian_blur(prediction, sigma) - target).mean():.4f} K")
    blurred = gaussian_blur(prediction, 0.7)
    for amount in (0.25, 0.5):
        sharp = prediction + amount * (prediction - blurred)
        print(f"  unsharp x{amount}: MAE {np.abs(sharp - target).mean():.4f} K")


if __name__ == "__main__":
    main()
