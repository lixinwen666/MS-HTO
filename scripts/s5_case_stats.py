#!/usr/bin/env python3
"""统计 S5 每个 case 的输入通道分布与目标温度分布。

行是 case、列是输入通道的 mean/std，最后一列是该 case 的目标温度 mean/std。
用途：判断「case 级温度偏移」能不能从输入里读出来——如果不能，那么任何
leave-one-case-out 协议的绝对 K 误差都会被 case 之间的系统性偏移主导。

用法示例：

    python3 scripts/s5_case_stats.py --data-root train_data/s5 --scope level5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from ms_hto.data.ic_thermbench import resolve_dataset_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _manifest_positions(manifest: list[dict[str, object]]) -> dict[str, list[int]]:
    positions: dict[str, list[int]] = {}
    for index, entry in enumerate(manifest):
        positions.setdefault(str(entry["case"]), []).append(index)
    return positions


def main() -> int:
    parser = argparse.ArgumentParser(description="S5 各 case 的通道与温度统计")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "train_data/s5"))
    parser.add_argument("--scope", default="level5")
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=5,
        help="算帧级相关时的采样间隔（默认每 5 帧取一帧）",
    )
    args = parser.parse_args()

    directory = resolve_dataset_dir(args.data_root, args.scope)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} not found")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    positions = _manifest_positions(manifest)

    input_path = directory / "input.mat"
    output_path = directory / "output.mat"
    with h5py.File(input_path, "r") as file:
        channels = int(file["data"].shape[1])

    print("| case | " + " | ".join(f"ch{c} mean/std" for c in range(channels)) + " | T mean / std |")
    print("|" + "---|" * (channels + 2))
    for case in sorted(positions):
        selected = positions[case]
        with h5py.File(input_path, "r") as file:
            inputs = np.asarray(file["data"][selected, :, 0], dtype=np.float64)
        with h5py.File(output_path, "r") as file:
            targets = np.asarray(file["data"][selected, 0], dtype=np.float64)
        cells = [
            f"{inputs[:, c].mean():.2f} / {inputs[:, c].std():.2f}" for c in range(channels)
        ]
        print(
            f"| {case} | "
            + " | ".join(cells)
            + f" | {targets.mean():.2f} / {targets.std():.2f} |"
        )

    rows: list[list[float]] = []
    with h5py.File(input_path, "r") as input_file, h5py.File(
        output_path, "r"
    ) as output_file:
        inputs = input_file["data"]
        targets = output_file["data"]
        for index in range(0, int(inputs.shape[0]), max(1, args.frame_stride)):
            frame = np.asarray(inputs[index, :, 0], dtype=np.float64)
            target = np.asarray(targets[index, 0], dtype=np.float64)
            rows.append([float(frame[c].mean()) for c in range(channels)] + [float(target.mean())])
    values = np.asarray(rows)
    if len(values) > 2:
        print(
            f"\n帧级 Pearson 相关（每 {args.frame_stride} 帧取一帧，共 {len(values)} 帧）："
        )
        for channel in range(values.shape[1] - 1):
            r = float(np.corrcoef(values[:, channel], values[:, -1])[0, 1])
            print(f"  ch{channel} vs T mean: r = {r:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
