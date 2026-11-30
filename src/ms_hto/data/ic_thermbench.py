from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def resolve_dataset_dir(root: str | Path, scope: str) -> Path:
    root_path = Path(root).expanduser().resolve()
    scope = scope.lower()
    if scope not in {"level2", "level3", "level4", "level5"}:
        raise ValueError(f"unsupported IC-ThermBench scope: {scope}")
    candidates = (root_path / f"{scope}_steady", root_path)
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        input_files = list(candidate.glob("*input*.mat"))
        output_files = list(candidate.glob("*output*.mat"))
        if len(input_files) == 1 and len(output_files) == 1:
            return candidate
    expected = root_path / f"{scope}_steady"
    raise FileNotFoundError(
        f"could not find one input*.mat and one output*.mat under {expected} "
        f"(or directly under {root_path})"
    )


def _find_mat_file(directory: Path, keyword: str) -> Path:
    matches = [
        path
        for path in directory.glob("*.mat")
        if keyword in path.name.lower()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one {keyword}*.mat in {directory}, found {len(matches)}"
        )
    return matches[0]


def _read_sample(
    input_file: h5py.File, output_file: h5py.File, index: int
) -> tuple[np.ndarray, np.ndarray]:
    input_sample = np.asarray(input_file["data"][index], dtype=np.float32)
    output_sample = np.asarray(output_file["data"][index], dtype=np.float32)
    if input_sample.ndim != 4 or output_sample.ndim != 3:
        raise ValueError(
            "expected one sample with input [P,Z,X,Y] and output [Z,X,Y], "
            f"got {input_sample.shape} and {output_sample.shape}"
        )
    if input_sample.shape[1] != 1 or output_sample.shape[0] != 1:
        raise ValueError(
            "this 2-D prototype requires Z=1; extend the model and loader for "
            f"multi-layer volumes (got input Z={input_sample.shape[1]}, "
            f"output Z={output_sample.shape[0]})"
        )
    if tuple(input_sample.shape[1:]) != tuple(output_sample.shape):
        raise ValueError(
            f"input/output spatial dimensions differ: {input_sample.shape} vs "
            f"{output_sample.shape}"
        )
    # Official archive order is [B,P,Z,X,Y] / [B,Z,X,Y].
    inputs = np.transpose(input_sample[:, 0, :, :], (0, 2, 1)).copy()
    target = np.transpose(output_sample[0], (1, 0)).copy()
    return inputs, target


def split_indices(total: int, scope: str, split: str) -> np.ndarray:
    if total < 3:
        raise ValueError(f"need at least 3 samples, got {total}")
    if scope not in {"level2", "level3", "level4", "level5"}:
        raise ValueError(f"unsupported IC-ThermBench scope: {scope}")
    if split not in {"train", "val", "test"}:
        raise ValueError(f"split must be train, val, or test; got {split}")
    if scope == "level5":
        if split != "test":
            raise ValueError(
                "S5 is a held-out evaluation set; its few-shot adaptation split "
                "requires the released manifest and is not used for training"
            )
        return np.arange(total, dtype=np.int64)
    trainval_end = int(total * 0.8)
    train_end = int(trainval_end * 0.9)
    if split == "train":
        return np.arange(0, train_end, dtype=np.int64)
    if split == "val":
        return np.arange(train_end, trainval_end, dtype=np.int64)
    return np.arange(trainval_end, total, dtype=np.int64)


MANIFEST_NAME = "manifest.json"


def sample_count(directory: str | Path) -> int:
    """返回数据集样本数（只读 .mat 的形状，不加载数据本体）。"""
    directory = Path(directory).resolve()
    with h5py.File(_find_mat_file(directory, "input"), "r") as input_file:
        if "data" not in input_file:
            raise KeyError("input .mat must contain a dataset named 'data'")
        return int(input_file["data"].shape[0])


def input_channels(directory: str | Path) -> int:
    """返回输入通道数（只读 .mat 的形状，不加载数据本体）。"""
    directory = Path(directory).resolve()
    with h5py.File(_find_mat_file(directory, "input"), "r") as input_file:
        if "data" not in input_file:
            raise KeyError("input .mat must contain a dataset named 'data'")
        shape = input_file["data"].shape
        if len(shape) != 5:
            raise ValueError(f"expected 5-D input [B,P,Z,X,Y], got {shape}")
        return int(shape[1])


def load_case_manifest(
    directory: str | Path, total: int | None = None
) -> list[str]:
    """读取 ``manifest.json``，返回与 ``.mat`` 样本顺序对齐的 case 标签。

    S5 的 manifest 形如 ``[{"case": "Case11", "index": 0}, ...]``：列表按 case
    分块，块内 ``index`` 是该 case 内部的序号，**列表位置**才对应 ``.mat`` 的
    样本下标。这一点用「块内统计几乎一致、跨块统计差异很大」验证过（例如
    Case12 的 ``T`` 均值 392 K、Case13 只有 320 K，而各自前后半块的均值差异
    < 2 K），因此这里按位置取 ``case`` 字段，而不是用 ``index`` 字段。
    """
    directory = Path(directory).resolve()
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"missing {MANIFEST_NAME} under {directory}; the per-case few-shot "
            "protocol needs the released manifest"
        )
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{manifest_path} must contain a non-empty JSON list")
    cases: list[str] = []
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict) or "case" not in entry:
            raise ValueError(
                f"{manifest_path}: entry {position} must be an object with a 'case' key"
            )
        case = entry["case"]
        if not isinstance(case, str) or not case:
            raise ValueError(f"{manifest_path}: entry {position} has an empty case name")
        cases.append(case)
    if total is not None and len(cases) != total:
        raise ValueError(
            f"{manifest_path} lists {len(cases)} samples but the .mat files hold {total}"
        )
    return cases


def _case_groups(cases: Sequence[str]) -> dict[str, np.ndarray]:
    labels = np.asarray(cases, dtype=object)
    if labels.ndim != 1:
        raise ValueError("case labels must be one-dimensional")
    if any(not isinstance(case, str) or not case for case in labels):
        raise ValueError("case labels must be non-empty strings")
    if np.unique(labels).size < 2:
        raise ValueError("need at least two distinct cases")
    return {case: np.flatnonzero(labels == case) for case in sorted(set(labels))}


def leave_one_case_out_indices(
    cases: Sequence[str],
    held_out_case: str,
    support_per_case: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """按 case 做留一划分：support 来自其余 case，query 是被留出的整个 case。

    ``support_per_case`` 为 ``None`` 时使用其余 case 的全部样本；否则每个 case
    用固定种子随机抽 ``support_per_case`` 个（这样不同 fold 的抽样互不相同，
    但同一 fold 可复现）。
    """
    groups = _case_groups(cases)
    if held_out_case not in groups:
        raise ValueError(
            f"unknown held-out case {held_out_case!r}; available: {sorted(groups)}"
        )
    if support_per_case is not None and support_per_case < 1:
        raise ValueError("support_per_case must be positive or None")
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    for case, indices in groups.items():
        if case == held_out_case:
            continue
        chosen = indices
        if support_per_case is not None and indices.size > support_per_case:
            picked = rng.choice(indices.size, size=support_per_case, replace=False)
            chosen = indices[np.sort(picked)]
        chunks.append(chosen.astype(np.int64, copy=False))
    support = np.sort(np.concatenate(chunks))
    query = groups[held_out_case].astype(np.int64, copy=False)
    return support, query


def stratified_holdout_indices(
    cases: Sequence[str],
    indices: Sequence[int],
    fraction: float,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """把一个样本子集按 case 分层切成 (train, val)，用于 support 内部的早停。"""
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"validation fraction must be in (0, 1), got {fraction}")
    chosen = _validate_explicit_indices(indices, len(cases))
    labels = np.asarray(cases, dtype=object)[chosen]
    rng = np.random.default_rng(seed)
    train_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    for case in sorted(set(labels)):
        positions = np.flatnonzero(labels == case)
        if positions.size < 2:
            train_chunks.append(chosen[positions])
            continue
        val_count = int(round(positions.size * fraction))
        val_count = min(max(val_count, 1), positions.size - 1)
        shuffled = positions[rng.permutation(positions.size)]
        val_chunks.append(chosen[np.sort(shuffled[:val_count])])
        train_chunks.append(chosen[np.sort(shuffled[val_count:])])
    if not val_chunks:
        raise ValueError(
            "no case has enough support samples to build a validation split; "
            "increase support_per_case"
        )
    return (
        np.sort(np.concatenate(train_chunks)).astype(np.int64, copy=False),
        np.sort(np.concatenate(val_chunks)).astype(np.int64, copy=False),
    )


def _validate_explicit_indices(
    indices: Sequence[int], total: int
) -> np.ndarray:
    array = np.asarray(indices, dtype=np.int64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("explicit indices must be a non-empty 1-D sequence")
    if array.min() < 0 or array.max() >= total:
        raise ValueError(
            f"explicit indices must lie in [0, {total - 1}], got "
            f"[{array.min()}, {array.max()}]"
        )
    return array


class ICStandardizer:
    """输入/输出的标准化统计量。

    除了全体像素的 ``target_mean`` / ``target_std``，还可以携带一组**电平统计量**
    （``level_mean`` / ``level_std`` / ``residual_std``）：把 ``T`` 拆成逐样本均值
    ``level`` 与去均值残差 ``T - level`` 之后的尺度。三项要么都有、要么都没有，
    缺少它们时老行为（只按 ``target_std`` 归一化）完全不变。
    """

    def __init__(
        self,
        input_mean: list[float],
        input_std: list[float],
        target_mean: float,
        target_std: float,
        level_mean: float | None = None,
        level_std: float | None = None,
        residual_std: float | None = None,
    ) -> None:
        if len(input_mean) != len(input_std) or not input_mean:
            raise ValueError("input mean/std must have equal, nonzero channel counts")
        if any(value <= 0 for value in input_std) or target_std <= 0:
            raise ValueError("standard deviations must be positive")
        provided = [level_mean, level_std, residual_std]
        if any(value is None for value in provided) != all(
            value is None for value in provided
        ):
            raise ValueError(
                "level statistics must be provided together "
                "(level_mean, level_std, residual_std)"
            )
        if level_mean is not None and (level_std <= 0 or residual_std <= 0):
            raise ValueError("level/residual standard deviations must be positive")
        self.input_mean = torch.tensor(input_mean, dtype=torch.float32)
        self.input_std = torch.tensor(input_std, dtype=torch.float32)
        self.target_mean = float(target_mean)
        self.target_std = float(target_std)
        self.level_mean = None if level_mean is None else float(level_mean)
        self.level_std = None if level_std is None else float(level_std)
        self.residual_std = None if residual_std is None else float(residual_std)

    @property
    def input_channels(self) -> int:
        return len(self.input_mean)

    @property
    def has_level_statistics(self) -> bool:
        return self.level_std is not None

    def normalize_inputs(self, values: torch.Tensor) -> torch.Tensor:
        mean = self.input_mean.to(device=values.device).view(1, -1, 1, 1)
        std = self.input_std.to(device=values.device).view(1, -1, 1, 1)
        return (values - mean) / std

    def normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        return (target - self.target_mean) / self.target_std

    def denormalize_target(self, target: torch.Tensor) -> torch.Tensor:
        return target * self.target_std + self.target_mean

    def _require_level_statistics(self, name: str) -> None:
        if not self.has_level_statistics:
            raise ValueError(
                f"{name} needs level statistics, but this standardizer only stores "
                "target_mean/target_std (old normalization.json)"
            )

    def normalize_level(self, level: torch.Tensor) -> torch.Tensor:
        """逐样本均值（物理 K）→ 归一化电平。"""
        self._require_level_statistics("normalize_level")
        return (level - self.level_mean) / self.level_std

    def denormalize_level(self, value: torch.Tensor) -> torch.Tensor:
        self._require_level_statistics("denormalize_level")
        return value * self.level_std + self.level_mean

    def normalize_residual(self, residual: torch.Tensor) -> torch.Tensor:
        """去均值残差场（物理 K）→ 归一化残差。"""
        self._require_level_statistics("normalize_residual")
        return residual / self.residual_std

    def split_target(self, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """物理目标 ``(B,H,W)`` → ``(归一化电平 (B,1,1), 归一化残差场 (B,H,W))``。"""
        level = target.mean(dim=(-2, -1), keepdim=True)
        return self.normalize_level(level), self.normalize_residual(target - level)

    def to_dict(self) -> dict[str, Any]:
        values: dict[str, Any] = {
            "input_mean": self.input_mean.tolist(),
            "input_std": self.input_std.tolist(),
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }
        if self.has_level_statistics:
            values["level_mean"] = self.level_mean
            values["level_std"] = self.level_std
            values["residual_std"] = self.residual_std
        return values

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ICStandardizer":
        return cls(
            input_mean=values["input_mean"],
            input_std=values["input_std"],
            target_mean=values["target_mean"],
            target_std=values["target_std"],
            level_mean=values.get("level_mean"),
            level_std=values.get("level_std"),
            residual_std=values.get("residual_std"),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )


class MatThermalDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        directory: str | Path,
        scope: str,
        split: str,
        standardizer: ICStandardizer | None = None,
        indices: Sequence[int] | None = None,
    ) -> None:
        self.directory = Path(directory).resolve()
        self.scope = scope
        self.split = split
        self.input_path = _find_mat_file(self.directory, "input")
        self.output_path = _find_mat_file(self.directory, "output")
        with h5py.File(self.input_path, "r") as input_file, h5py.File(
            self.output_path, "r"
        ) as output_file:
            if "data" not in input_file or "data" not in output_file:
                raise KeyError("both .mat files must contain a dataset named 'data'")
            input_shape = input_file["data"].shape
            output_shape = output_file["data"].shape
        if len(input_shape) != 5 or len(output_shape) != 4:
            raise ValueError(
                "expected input [B,P,Z,X,Y] and output [B,Z,X,Y], "
                f"got {input_shape} and {output_shape}"
            )
        if input_shape[0] != output_shape[0]:
            raise ValueError(
                f"input/output sample counts differ: {input_shape[0]} vs {output_shape[0]}"
            )
        if tuple(input_shape[2:]) != tuple(output_shape[1:]):
            raise ValueError(
                f"input/output [Z,X,Y] dimensions differ: {input_shape[2:]} vs "
                f"{output_shape[1:]}"
            )
        if input_shape[2] != 1:
            raise ValueError(
                f"this prototype requires a single z-layer, got Z={input_shape[2]}"
            )
        self.input_channels = int(input_shape[1])
        if indices is None:
            self.indices = split_indices(input_shape[0], scope, split)
        else:
            self.indices = _validate_explicit_indices(indices, input_shape[0])
        self.standardizer = standardizer
        self._input_handle: h5py.File | None = None
        self._output_handle: h5py.File | None = None
        self._handle_pid: int | None = None
        if standardizer is not None and standardizer.input_channels != self.input_channels:
            raise ValueError(
                f"standardizer has {standardizer.input_channels} input channels, "
                f"but dataset has {self.input_channels}"
            )

    def __len__(self) -> int:
        return int(self.indices.size)

    def _handles(self) -> tuple[h5py.File, h5py.File]:
        pid = os.getpid()
        if self._handle_pid != pid or self._input_handle is None:
            self._close_handles()
            self._input_handle = h5py.File(self.input_path, "r")
            self._output_handle = h5py.File(self.output_path, "r")
            self._handle_pid = pid
        if self._output_handle is None:
            raise RuntimeError("failed to open the output .mat file")
        return self._input_handle, self._output_handle

    def _close_handles(self) -> None:
        for handle in (self._input_handle, self._output_handle):
            if handle is not None:
                handle.close()
        self._input_handle = None
        self._output_handle = None
        self._handle_pid = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_input_handle"] = None
        state["_output_handle"] = None
        state["_handle_pid"] = None
        return state

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        inputs_np, target_np = _read_sample(*self._handles(), index)
        inputs = torch.from_numpy(inputs_np)
        target = torch.from_numpy(target_np)
        if self.standardizer is not None:
            inputs = self.standardizer.normalize_inputs(inputs.unsqueeze(0)).squeeze(0)
            target = self.standardizer.normalize_target(target)
        return inputs, target


def compute_standardizer(
    directory: str | Path,
    scope: str,
    chunk_size: int = 64,
    indices: Sequence[int] | None = None,
) -> ICStandardizer:
    """统计输入/输出的均值方差。

    ``indices`` 为空时按标准训练划分统计；few-shot 协议传入 support 下标，
    保证归一化统计量只见过来源 case，不泄漏被留出 case 的信息。
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    directory = Path(directory).resolve()
    input_path = _find_mat_file(directory, "input")
    output_path = _find_mat_file(directory, "output")
    with h5py.File(input_path, "r") as input_file, h5py.File(
        output_path, "r"
    ) as output_file:
        input_data = input_file["data"]
        output_data = output_file["data"]
        if input_data.ndim != 5 or output_data.ndim != 4:
            raise ValueError("expected HDF5 .mat datasets with 5-D input and 4-D output")
        total = input_data.shape[0]
        if indices is None:
            selected = split_indices(total, scope, "train")
        else:
            selected = _validate_explicit_indices(indices, total)
            if np.any(np.diff(selected) < 0):
                raise ValueError(
                    "explicit indices must be sorted ascending for chunked HDF5 reads"
                )
        channels = input_data.shape[1]
        input_sum = np.zeros(channels, dtype=np.float64)
        input_square_sum = np.zeros(channels, dtype=np.float64)
        target_sum = 0.0
        target_square_sum = 0.0
        level_sum = 0.0
        level_square_sum = 0.0
        residual_square_sum = 0.0
        sample_count = 0
        pixel_count = 0
        for start in range(0, len(selected), chunk_size):
            chunk_indices = selected[start : start + chunk_size]
            inputs = np.asarray(input_data[chunk_indices], dtype=np.float64)
            targets = np.asarray(output_data[chunk_indices], dtype=np.float64)
            inputs = np.transpose(inputs[:, :, 0, :, :], (0, 1, 3, 2))
            targets = np.transpose(targets[:, 0, :, :], (0, 2, 1))
            input_sum += inputs.sum(axis=(0, 2, 3))
            input_square_sum += np.square(inputs).sum(axis=(0, 2, 3))
            target_sum += float(targets.sum())
            target_square_sum += float(np.square(targets).sum())
            flat_targets = targets.reshape(targets.shape[0], -1)
            levels = flat_targets.mean(axis=1)
            level_sum += float(levels.sum())
            level_square_sum += float(np.square(levels).sum())
            residual_square_sum += float(
                np.square(flat_targets - levels[:, None]).sum()
            )
            sample_count += targets.shape[0]
            pixel_count += targets.shape[0] * targets.shape[1] * targets.shape[2]
    if pixel_count == 0 or sample_count == 0:
        raise ValueError("the selected split contains no pixels")
    input_mean = input_sum / pixel_count
    input_variance = np.maximum(input_square_sum / pixel_count - input_mean**2, 1e-12)
    target_mean = target_sum / pixel_count
    target_variance = max(target_square_sum / pixel_count - target_mean**2, 1e-12)
    level_mean = level_sum / sample_count
    level_variance = max(level_square_sum / sample_count - level_mean**2, 1e-12)
    residual_variance = max(residual_square_sum / pixel_count, 1e-12)
    return ICStandardizer(
        input_mean=input_mean.tolist(),
        input_std=np.sqrt(input_variance).tolist(),
        target_mean=target_mean,
        target_std=float(np.sqrt(target_variance)),
        level_mean=float(level_mean),
        level_std=float(np.sqrt(level_variance)),
        residual_std=float(np.sqrt(residual_variance)),
    )


def load_standardizer(path: str | Path) -> ICStandardizer:
    """从 ``normalization.json``（或包含该文件的运行目录）恢复归一化统计量。

    few-shot 默认用 support 自己统计（避免泄漏留出 case）；当 support 与 query 的
    温区跨度差异过大时，可以改用某个预训练 run 的固定统计量做对照。
    """
    source = Path(path).expanduser().resolve()
    if source.is_dir():
        source = source / "normalization.json"
    if not source.is_file():
        raise FileNotFoundError(f"{source} not found; expected a normalization.json")
    values = json.loads(source.read_text(encoding="utf-8"))
    return ICStandardizer.from_dict(values)
