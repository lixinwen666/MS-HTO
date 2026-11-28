#!/usr/bin/env python3
"""把满量模型的电平误差归因到 Parent，并用「真值条件」测出 Child 的上限。

三个诊断共用一个 checkpoint，全部只做推理：

1. **偏差继承**：分别统计 ``Parent`` 与完整模型的 per-sample 偏差 RMS，以及两者的相关系数。
   相关系数接近 1 说明完整模型的电平误差是从 Parent 继承下来的。
2. **条件 oracle**：不改变任何权重，只把 Child 的条件从「Parent 预测」换成
   「真值 area-pool 到 16×16 再 bilinear 升采样」（与 Parent 输出带宽相同）。
   MAE 大幅下降 → 瓶颈在全局路径；几乎不变 → 才是 Child 的局部能力不足。
   ``32`` 那种额外给更高带宽，用来检查是不是"条件带宽不够"。
3. **电平可预测性**：用输入功率的全局统计量（逐通道均值 / top-1% 均值 / 标准差）
   线性回归 per-sample 偏差，奇偶对半分做 hold-out。``r`` 接近 0 说明偏差依赖空间布局，
   不是几个全局矩能读出来的，必须由全局算子建模。

用法示例：

    python3 scripts/condition_oracle.py --checkpoint outputs/level4_full30/best_ms_hto.pt \\
        --data-root train_data/s4 --scope level4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ms_hto.data.ic_thermbench import MatThermalDataset, resolve_dataset_dir
from ms_hto.models.patches import assemble_refined_field
from ms_hto.training import choose_device, load_checkpoint


def refined(model, inputs: torch.Tensor, parent_field: torch.Tensor) -> torch.Tensor:
    return assemble_refined_field(
        model.refiner,
        inputs,
        parent_field,
        patch_size=model.patch_size,
        overlap=model.patch_overlap,
        patch_batch_size=model.patch_batch_size,
    ).squeeze(1)


def global_features(power: np.ndarray) -> np.ndarray:
    samples, channels, height, width = power.shape
    flat = power.reshape(samples, channels, height * width)
    top = np.sort(flat, axis=-1)[..., -max(1, int(0.01 * height * width)) :].mean(-1)
    return np.concatenate([flat.mean(-1), top, flat.std(-1)], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--data-root",
        default=None,
        help="数据目录（含 levelN_steady/）；默认 <仓库>/train_data/s<N>",
    )
    parser.add_argument("--scope", default="level4")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=0, help="只用前 N 个样本（0 = 全部）")
    parser.add_argument("--json", type=Path, help="把结果同时写到这个 JSON")
    args = parser.parse_args()

    device = choose_device(args.device)
    model, standardizer, _ = load_checkpoint(Path(args.checkpoint).expanduser(), device)
    data_root = args.data_root or (
        Path(__file__).resolve().parents[1] / "train_data" / f"s{args.scope[-1]}"
    )
    dataset = MatThermalDataset(
        resolve_dataset_dir(data_root, args.scope),
        args.scope,
        args.split,
        standardizer=standardizer,
    )
    loader = DataLoader(dataset, batch_size=8)
    scale = float(standardizer.target_std)
    shift = float(standardizer.target_mean)

    buckets: dict[str, list[torch.Tensor]] = {
        key: [] for key in ("power", "truth", "parent", "full", "oracle16", "oracle32")
    }
    seen = 0
    with torch.inference_mode():
        for inputs, target in loader:
            inputs = inputs.to(device)
            truth = target.unsqueeze(1).to(device)
            buckets["power"].append(inputs.cpu())
            buckets["truth"].append(target.cpu())
            parent = model.predict_parent(inputs)
            buckets["parent"].append(parent.squeeze(1).cpu())
            buckets["full"].append(refined(model, inputs, parent).cpu())
            for size, key in ((16, "oracle16"), (32, "oracle32")):
                coarse = F.interpolate(truth, size=(size, size), mode="area")
                condition = F.interpolate(
                    coarse, size=truth.shape[-2:], mode="bilinear", align_corners=False
                )
                buckets[key].append(refined(model, inputs, condition).cpu())
            seen += inputs.shape[0]
            if args.limit and seen >= args.limit:
                break
    tensors = {
        key: torch.cat(value).numpy().astype(np.float64) * scale + shift
        for key, value in buckets.items()
    }
    truth = tensors["truth"]
    print(f"== {args.scope}/{args.split}: {truth.shape[0]} samples")

    report: dict[str, object] = {
        "scope": args.scope,
        "split": args.split,
        "samples": int(truth.shape[0]),
    }
    for key in ("parent", "full", "oracle16", "oracle32"):
        error = tensors[key] - truth
        bias = error.mean(axis=(1, 2))
        entry = {
            "mae_K": float(np.abs(error).mean()),
            "rmse_K": float(np.sqrt((error**2).mean())),
            "bias_rms_K": float(np.sqrt((bias**2).mean())),
            "debiased_mae_K": float(np.abs(error - bias[:, None, None]).mean()),
        }
        report[key] = entry
        print(
            f"  {key:<9} MAE {entry['mae_K']:6.4f} K | RMSE {entry['rmse_K']:6.4f} K | "
            f"bias RMS {entry['bias_rms_K']:6.4f} K | 去偏 MAE {entry['debiased_mae_K']:6.4f} K"
        )

    parent_bias = (tensors["parent"] - truth).mean(axis=(1, 2))
    full_bias = (tensors["full"] - truth).mean(axis=(1, 2))
    correlation = float(np.corrcoef(parent_bias, full_bias)[0, 1])
    report["bias_correlation_parent_full"] = correlation
    print(f"  bias 相关 r(Parent, Full) = {correlation:+.3f}（完整模型的电平误差主要继承自 Parent）")

    features = global_features(tensors["power"])
    features = (features - features.mean(0)) / (features.std(0) + 1e-9)
    features = np.concatenate([features, np.ones((len(features), 1))], axis=1)
    odd = np.zeros(len(parent_bias), dtype=bool)
    odd[1::2] = True
    weights = np.linalg.lstsq(features[~odd], parent_bias[~odd], rcond=None)[0]
    holdout = float(np.corrcoef(parent_bias[odd], features[odd] @ weights)[0, 1])
    report["parent_bias_holdout_r"] = holdout
    print(
        f"  Parent 偏差能否由输入功率全局统计量线性预测：hold-out r = {holdout:+.3f}"
        f"（|bias| 均值 {np.abs(parent_bias).mean():.4f} K）"
    )

    if args.json is not None:
        args.json.expanduser().write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"written: {args.json}")


if __name__ == "__main__":
    main()

