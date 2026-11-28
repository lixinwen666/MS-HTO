#!/usr/bin/env python3
"""把下载到的 IC-ThermBench 压缩包整理成项目要求的目录布局。

压缩包内部的层级（例如 ``level2-5_steady/level2_steady/input.mat``）并不固定，
而 :func:`ms_hto.data.ic_thermbench.resolve_dataset_dir` 只接受下面两种布局：

    <data-root>/levelN_steady/{input*.mat,output*.mat}
    <data-root>/{input*.mat,output*.mat}

本脚本负责解压、按范围挑出唯一的一对 ``input*.mat`` / ``output*.mat``，
把它们平铺到目标目录，并在有 ``h5py`` 时校验形状与通道数。

用法示例：

    python3 scripts/prepare_dataset.py \\
        --zip ~/Downloads/level2-5_steady.zip \\
        --scope level2 \\
        --dest /home/lixinwen/MS-HTO/train_data/s2
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("level2", "level3", "level4", "level5")


def _scope_dest(scope: str) -> Path:
    """scope ``level2`` 的默认目标目录是 ``train_data/s2``。"""
    return PROJECT_ROOT / "train_data" / f"s{scope.removeprefix('level')}"


def _safe_extract(archive: zipfile.ZipFile, target: Path) -> None:
    """解压到 target，拒绝绝对路径和 ``..`` 形式的成员。"""
    target_resolved = target.resolve()
    for member in archive.infolist():
        destination = (target / member.filename).resolve()
        if destination != target_resolved and target_resolved not in destination.parents:
            raise ValueError(f"压缩包中含有越界路径: {member.filename}")
    archive.extractall(target)


def _mat_pairs(root: Path) -> list[tuple[Path, Path]]:
    """在 root 下按目录配对 ``input*.mat`` 与 ``output*.mat``。"""
    inputs: dict[Path, list[Path]] = {}
    outputs: dict[Path, list[Path]] = {}
    for path in root.rglob("*.mat"):
        name = path.name.lower()
        if "input" in name:
            inputs.setdefault(path.parent, []).append(path)
        elif "output" in name:
            outputs.setdefault(path.parent, []).append(path)
    pairs: list[tuple[Path, Path]] = []
    for directory, found_inputs in inputs.items():
        found_outputs = outputs.get(directory, [])
        if len(found_inputs) == 1 and len(found_outputs) == 1:
            pairs.append((found_inputs[0], found_outputs[0]))
    return sorted(pairs)


def _name_matches_scope(name: str, scope: str) -> bool:
    """目录名是否等于目标范围，如 ``level2``、``level2_steady``、``s2_steady``。

    注意 ``level2-5_steady`` 这类汇总目录必须以 ``_`` 分隔才算匹配，
    否则打包了多个 level 的压缩包会把它们全部误判为同一范围。
    """
    short = f"s{scope.removeprefix('level')}"
    lowered = name.lower()
    for token in (scope, short):
        if lowered == token:
            return True
        if lowered.startswith(token) and lowered[len(token) :].startswith("_"):
            return True
    return False


def _matches_scope(pair: tuple[Path, Path], scope: str, root: Path) -> bool:
    """判断某个 .mat 对的所在目录是否指向目标范围。"""
    for path in pair:
        for part in path.relative_to(root).parts[:-1]:
            if _name_matches_scope(part, scope):
                return True
    return False


def _select_pair(
    pairs: list[tuple[Path, Path]], scope: str, root: Path
) -> tuple[Path, Path]:
    scoped = [pair for pair in pairs if _matches_scope(pair, scope, root)]
    if len(scoped) == 1:
        return scoped[0]
    if len(pairs) == 1 and not scoped:
        return pairs[0]
    candidates = scoped if scoped else pairs
    listing = "\n".join(
        f"  - {input_path.relative_to(root)} + {output_path.relative_to(root)}"
        for input_path, output_path in candidates
    )
    raise ValueError(
        f"无法在压缩包中唯一确定 {scope} 的 input/output 对，"
        f"匹配到 {len(candidates)} 组:\n{listing}"
    )


def _describe(pair: tuple[Path, Path], scope: str) -> dict[str, object] | None:
    """用 h5py 校验数据形状；环境缺少 h5py 时返回 None 并给出提示。"""
    try:
        import h5py
    except ImportError:
        print("提示: 当前 Python 环境没有 h5py，跳过形状/通道校验。", flush=True)
        return None

    input_path, output_path = pair
    with h5py.File(input_path, "r") as input_file, h5py.File(
        output_path, "r"
    ) as output_file:
        if "data" not in input_file or "data" not in output_file:
            raise ValueError("两个 .mat 文件都必须包含名为 'data' 的数据集")
        input_shape = tuple(input_file["data"].shape)
        output_shape = tuple(output_file["data"].shape)

    if len(input_shape) != 5 or len(output_shape) != 4:
        raise ValueError(
            "期望 input [B,P,Z,X,Y] 和 output [B,Z,X,Y]，实际为 "
            f"{input_shape} 与 {output_shape}"
        )
    if input_shape[0] != output_shape[0]:
        raise ValueError(f"样本数不一致: {input_shape[0]} vs {output_shape[0]}")
    if tuple(input_shape[2:]) != tuple(output_shape[1:]):
        raise ValueError(f"空间维度不一致: {input_shape[2:]} vs {output_shape[1:]}")
    if input_shape[2] != 1:
        raise ValueError(f"当前原型只支持单层 Z=1，实际 Z={input_shape[2]}")

    total = int(input_shape[0])
    # 与 ms_hto.data.ic_thermbench.split_indices 保持一致的固定划分。
    trainval_end = int(total * 0.8)
    train_end = int(trainval_end * 0.9)
    if scope == "level5":
        splits = {"train": 0, "val": 0, "test": total}
    else:
        splits = {
            "train": train_end,
            "val": trainval_end - train_end,
            "test": total - trainval_end,
        }
    return {
        "input_shape": list(input_shape),
        "output_shape": list(output_shape),
        "samples": total,
        "input_channels": int(input_shape[1]),
        "splits": splits,
    }


def prepare(zip_path: Path, dest: Path, scope: str, keep_zip: bool, force: bool) -> int:
    zip_path = zip_path.expanduser().resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"找不到压缩包: {zip_path}")
    if scope not in SCOPES:
        raise ValueError(f"不支持的范围: {scope}（可选 {', '.join(SCOPES)}）")
    dest = dest.expanduser().resolve()
    if dest.exists():
        existing = sorted(
            path.name for path in dest.iterdir() if path.suffix.lower() == ".mat"
        )
        if existing and not force:
            raise FileExistsError(
                f"目标目录已包含 .mat 文件: {existing}；确认覆盖请加 --force"
            )
    dest.mkdir(parents=True, exist_ok=True)

    print(f"压缩包: {zip_path}", flush=True)
    print(f"目标目录: {dest}", flush=True)
    with tempfile.TemporaryDirectory(prefix=".ingest-", dir=dest.parent) as temp_dir:
        extract_root = Path(temp_dir)
        with zipfile.ZipFile(zip_path) as archive:
            _safe_extract(archive, extract_root)
        pairs = _mat_pairs(extract_root)
        if not pairs:
            raise ValueError(f"压缩包内没有找到 input*.mat / output*.mat 配对: {zip_path}")
        pair = _select_pair(pairs, scope, extract_root)
        others = [item for item in pairs if item != pair]
        if others:
            print("压缩包内还有其它范围（本次未处理）:", flush=True)
            for other_input, _ in others:
                print(f"  - {other_input.parent.relative_to(extract_root)}", flush=True)

        summary = _describe(pair, scope)
        for source in pair:
            target = dest / source.name
            if target.exists():
                target.unlink()
            shutil.move(str(source), str(target))
            print(f"已写入: {target}", flush=True)

    if not keep_zip:
        zip_path.unlink()
        print(f"已删除压缩包: {zip_path}", flush=True)

    if summary is not None:
        print(
            f"样本数 {summary['samples']}，输入通道 {summary['input_channels']}，"
            f"输入形状 {summary['input_shape']}，输出形状 {summary['output_shape']}",
            flush=True,
        )
        splits = summary["splits"]
        print(
            f"划分: train {splits['train']} / val {splits['val']} / test {splits['test']}",
            flush=True,
        )

    print("\n下一步:", flush=True)
    print(
        f"  ms-hto train --data-root {dest} --scope {scope} "
        f"--output {PROJECT_ROOT / 'outputs' / scope} --device auto",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", required=True, help="已下载的 IC-ThermBench 压缩包")
    parser.add_argument("--scope", choices=SCOPES, default="level2")
    parser.add_argument("--dest", help="解压后的数据目录，默认 train_data/sN")
    parser.add_argument("--delete-zip", action="store_true", help="整理成功后删除压缩包")
    parser.add_argument("--force", action="store_true", help="允许覆盖目标目录中的 .mat")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    dest = Path(args.dest) if args.dest else _scope_dest(args.scope)
    try:
        prepare(
            zip_path=Path(args.zip),
            dest=dest,
            scope=args.scope,
            keep_zip=not args.delete_zip,
            force=args.force,
        )
    except (FileExistsError, FileNotFoundError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
