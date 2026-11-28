#!/usr/bin/env python3
"""逐 fold 诊断 leave-one-case-out 的 few-shot 结果。

对每个 ``folds/<case>/fold.json`` 打印：support 上估出的归一化统计量、
被留出 case 的真实温度分布、两者均值差 ``Δmean``，以及 full / Parent / 盲基线 MAE。
``Δmean`` 与 MAE 同步变化，说明误差主要来自 case 级温度偏移（归一化口径），
而不是网络没学到物理。

用法示例：

    python3 scripts/fold_diagnostics.py outputs/level5_few_shot_loco outputs/level5_few_shot_loco_fixednorm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from ms_hto.data.ic_thermbench import resolve_dataset_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _case_target_stats(directory: Path, manifest: list[dict[str, object]]) -> dict[str, tuple[float, float]]:
    grouped: dict[str, list[int]] = {}
    for index, entry in enumerate(manifest):
        grouped.setdefault(str(entry["case"]), []).append(index)
    stats: dict[str, tuple[float, float]] = {}
    with h5py.File(directory / "output.mat", "r") as file:
        targets = file["data"]
        for case, positions in grouped.items():
            values = np.asarray(targets[positions, 0], dtype=np.float64)
            stats[case] = (float(values.mean()), float(values.std()))
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="few-shot fold 级诊断")
    parser.add_argument("runs", nargs="+", help="ms-hto few-shot 的输出目录")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "train_data/s5"))
    parser.add_argument("--scope", default="level5")
    args = parser.parse_args()

    directory = resolve_dataset_dir(args.data_root, args.scope)
    manifest_path = directory / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else []
    )
    stats = _case_target_stats(directory, manifest) if manifest else {}

    print(
        "| run | fold | support T mean/std | query T mean/std | Δmean "
        "| full MAE | parent MAE | blind MAE |"
    )
    print("|" + "---|" * 9)
    for run in args.runs:
        run_dir = Path(run).expanduser().resolve()
        for fold in sorted((run_dir / "folds").iterdir()):
            record_path = fold / "fold.json"
            if not record_path.is_file():
                print(f"| {run_dir.name} | {fold.name} | (in progress) | | | | | |")
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            standardizer = record["standardizer"]
            metrics = record["metrics"]
            case_mean, case_std = stats.get(fold.name, (float("nan"), float("nan")))
            print(
                "| {run} | {case} | {smean:.2f} / {sstd:.2f} | {qmean:.2f} / {qstd:.2f} "
                "| {delta:+.2f} | {full:.3f} | {parent:.3f} | {blind:.3f} |".format(
                    run=run_dir.name,
                    case=fold.name,
                    smean=standardizer["target_mean"],
                    sstd=standardizer["target_std"],
                    qmean=case_mean,
                    qstd=case_std,
                    delta=case_mean - standardizer["target_mean"],
                    full=metrics["full"]["mae_K"],
                    parent=metrics["parent"]["mae_K"],
                    blind=metrics["blind_sample_mean"]["mae_K"],
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
