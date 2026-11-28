import json
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch

from ms_hto.cli import build_parser
from ms_hto.data.ic_thermbench import (
    MatThermalDataset,
    compute_standardizer,
    input_channels,
    leave_one_case_out_indices,
    load_case_manifest,
    load_standardizer,
    sample_count,
    stratified_holdout_indices,
)
from ms_hto.few_shot import FewShotSettings, run_fold

CASES = ("Case11", "Case12", "Case13")


def write_synthetic_dataset(
    directory: Path,
    samples_per_case: int = 3,
    cases: Sequence[str] = CASES,
    channels: int = 3,
    height: int = 8,
    width: int = 6,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """写一个带 manifest 的合成数据集；数值里编码了 case 序号和样本序号。"""
    total = samples_per_case * len(cases)
    input_data = np.zeros((total, channels, 1, height, width), dtype=np.float32)
    output_data = np.zeros((total, 1, height, width), dtype=np.float32)
    labels: list[str] = []
    entries: list[dict[str, object]] = []
    position = 0
    for case_index, case in enumerate(cases):
        for sample in range(samples_per_case):
            for channel in range(channels):
                for x in range(height):
                    for y in range(width):
                        input_data[position, channel, 0, x, y] = (
                            case_index * 1000
                            + sample * 100
                            + channel * 10
                            + x
                            + y * 0.1
                        )
            for x in range(height):
                for y in range(width):
                    output_data[position, 0, x, y] = (
                        300 + case_index * 50 + sample + x * 0.5 + y * 0.25
                    )
            labels.append(case)
            entries.append({"case": case, "index": sample})
            position += 1
    with h5py.File(directory / "input.mat", "w") as file:
        file.create_dataset("data", data=input_data)
    with h5py.File(directory / "output.mat", "w") as file:
        file.create_dataset("data", data=output_data)
    (directory / "manifest.json").write_text(json.dumps(entries), encoding="utf-8")
    return input_data, output_data, labels


def test_sample_count_and_input_channels_read_shapes_only(tmp_path) -> None:
    input_data, _, _ = write_synthetic_dataset(tmp_path, channels=4, height=8, width=6)

    assert sample_count(tmp_path) == input_data.shape[0]
    assert input_channels(tmp_path) == 4


def test_load_case_manifest_maps_positions_to_cases(tmp_path) -> None:
    _, _, labels = write_synthetic_dataset(tmp_path, samples_per_case=2)

    assert load_case_manifest(tmp_path, total=len(labels)) == labels
    assert load_case_manifest(tmp_path) == labels


def test_load_case_manifest_rejects_count_mismatch(tmp_path) -> None:
    _, _, labels = write_synthetic_dataset(tmp_path, samples_per_case=2)

    try:
        load_case_manifest(tmp_path, total=len(labels) + 1)
    except ValueError as error:
        assert "lists" in str(error)
    else:
        raise AssertionError("manifest/data count mismatch should be rejected")


def test_load_case_manifest_requires_manifest_file(tmp_path) -> None:
    write_synthetic_dataset(tmp_path, samples_per_case=2)
    (tmp_path / "manifest.json").unlink()

    try:
        load_case_manifest(tmp_path)
    except FileNotFoundError as error:
        assert "manifest.json" in str(error)
    else:
        raise AssertionError("missing manifest should be reported")


def test_leave_one_case_out_keeps_held_out_case_entirely_in_query() -> None:
    labels = ["Case11"] * 3 + ["Case12"] * 3 + ["Case13"] * 3

    support, query = leave_one_case_out_indices(labels, "Case12")

    assert query.tolist() == [3, 4, 5]
    assert support.tolist() == [0, 1, 2, 6, 7, 8]
    assert not set(support.tolist()) & set(query.tolist())


def test_leave_one_case_out_caps_support_per_case_deterministically() -> None:
    labels = ["Case11"] * 5 + ["Case12"] * 5

    first, query = leave_one_case_out_indices(
        labels, "Case12", support_per_case=2, seed=7
    )
    second, _ = leave_one_case_out_indices(labels, "Case12", support_per_case=2, seed=7)

    assert query.tolist() == [5, 6, 7, 8, 9]
    assert first.tolist() == second.tolist()
    assert first.size == 2
    assert set(first.tolist()).issubset(set(range(5)))


def test_leave_one_case_out_rejects_unknown_case() -> None:
    labels = ["Case11"] * 2 + ["Case12"] * 2
    try:
        leave_one_case_out_indices(labels, "Case99")
    except ValueError as error:
        assert "Case99" in str(error)
    else:
        raise AssertionError("unknown held-out case should be rejected")


def test_stratified_holdout_splits_every_source_case() -> None:
    labels = ["Case11"] * 4 + ["Case12"] * 4
    support = np.arange(8, dtype=np.int64)

    train, val = stratified_holdout_indices(labels, support, 0.5, seed=0)

    assert sorted(np.concatenate([train, val]).tolist()) == support.tolist()
    assert not set(train.tolist()) & set(val.tolist())
    assert set(val.tolist()) & {0, 1, 2, 3}
    assert set(val.tolist()) & {4, 5, 6, 7}
    assert train.size == 4 and val.size == 4


def test_stratified_holdout_rejects_bad_fraction() -> None:
    labels = ["Case11"] * 4 + ["Case12"] * 4
    try:
        stratified_holdout_indices(labels, np.arange(8), 1.5)
    except ValueError as error:
        assert "fraction" in str(error)
    else:
        raise AssertionError("fraction outside (0, 1) should be rejected")


def test_dataset_accepts_explicit_indices(tmp_path) -> None:
    _, output_data, _ = write_synthetic_dataset(tmp_path, samples_per_case=3)
    indices = [4, 1]

    dataset = MatThermalDataset(tmp_path, "level5", "few_shot_query", indices=indices)

    assert len(dataset) == 2
    assert dataset.input_channels == 3
    for position, sample_index in enumerate(indices):
        inputs, target = dataset[position]
        expected = np.transpose(output_data[sample_index, 0], (1, 0))
        assert inputs.shape == (3, 6, 8)
        assert target.shape == (6, 8)
        np.testing.assert_allclose(target.numpy(), expected)


def test_dataset_rejects_out_of_range_indices(tmp_path) -> None:
    _, _, labels = write_synthetic_dataset(tmp_path, samples_per_case=3)
    try:
        MatThermalDataset(tmp_path, "level5", "few_shot_query", indices=[len(labels)])
    except ValueError as error:
        assert "explicit indices" in str(error)
    else:
        raise AssertionError("out-of-range indices should be rejected")


def test_compute_standardizer_restricts_statistics_to_indices(tmp_path) -> None:
    input_data, output_data, _ = write_synthetic_dataset(tmp_path, samples_per_case=3)
    selected = np.array([0, 1, 2], dtype=np.int64)  # 只取 Case11，避免跨 case 均摊

    standardizer = compute_standardizer(
        tmp_path, "level5", chunk_size=2, indices=selected
    )
    full = compute_standardizer(tmp_path, "level2", chunk_size=2)

    inputs = np.transpose(input_data[selected, :, 0, :, :], (0, 1, 3, 2))
    targets = np.transpose(output_data[selected, 0, :, :], (0, 2, 1))
    np.testing.assert_allclose(
        standardizer.input_mean, inputs.mean(axis=(0, 2, 3)).tolist(), rtol=1e-6
    )
    np.testing.assert_allclose(standardizer.target_mean, targets.mean(), rtol=1e-6)
    # Case11 的均值显著低于全量均值（Case12/13 更热），说明 indices 生效了
    assert standardizer.target_mean < full.target_mean


def test_compute_standardizer_requires_sorted_indices(tmp_path) -> None:
    write_synthetic_dataset(tmp_path, samples_per_case=3)
    try:
        compute_standardizer(tmp_path, "level5", indices=[2, 0])
    except ValueError as error:
        assert "sorted" in str(error)
    else:
        raise AssertionError("unsorted indices should be rejected for chunked reads")


def test_load_standardizer_reads_file_or_run_directory(tmp_path) -> None:
    write_synthetic_dataset(tmp_path, samples_per_case=2)
    full = compute_standardizer(tmp_path, "level5", indices=[0, 1, 2])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    full.save(run_dir / "normalization.json")

    for source in (run_dir, run_dir / "normalization.json"):
        loaded = load_standardizer(source)
        assert loaded.input_channels == full.input_channels
        np.testing.assert_allclose(
            loaded.to_dict()["input_mean"], full.to_dict()["input_mean"], rtol=1e-6
        )
        assert loaded.target_mean == full.target_mean
        assert loaded.target_std == full.target_std

    try:
        load_standardizer(tmp_path / "missing.json")
    except FileNotFoundError as error:
        assert "normalization.json" in str(error)
    else:
        raise AssertionError("a missing normalization file should raise")


def test_run_fold_rejects_standardizer_with_wrong_channel_count(tmp_path) -> None:
    directory = tmp_path / "level5_synthetic"
    directory.mkdir()
    _, _, labels = write_synthetic_dataset(directory, samples_per_case=3, channels=3)
    wrong = {
        "input_mean": [0.0, 0.0],
        "input_std": [1.0, 1.0],
        "target_mean": 300.0,
        "target_std": 10.0,
    }
    (tmp_path / "norm.json").write_text(json.dumps(wrong), encoding="utf-8")
    try:
        run_fold(
            directory=directory,
            scope="level5",
            cases=labels,
            held_out_case="Case12",
            fold_index=0,
            settings=FewShotSettings(),
            model_config=tiny_model_config(),
            output_dir=tmp_path / "fold",
            device=torch.device("cpu"),
            standardizer_from=tmp_path / "norm.json",
        )
    except ValueError as error:
        assert "input channels" in str(error)
    else:
        raise AssertionError("a standardizer with the wrong channel count should raise")


def tiny_model_config() -> dict[str, int]:
    return {
        "coarse_size": 4,
        "patch_size": 4,
        "patch_overlap": 2,
        "width": 4,
        "fno_modes": 2,
        "unet_base_channels": 4,
        "patch_batch_size": 4,
    }


def test_run_fold_end_to_end_writes_fold_json(tmp_path) -> None:
    directory = tmp_path / "level5_synthetic"
    directory.mkdir()
    _, _, labels = write_synthetic_dataset(directory, samples_per_case=4)
    settings = FewShotSettings(
        epochs_global=1,
        epochs_local_pretrain=1,
        epochs_conditional=1,
        batch_size=2,
        support_per_case=4,
        val_fraction=0.25,
        seed=3,
    )
    output_dir = tmp_path / "fold"

    record = run_fold(
        directory=directory,
        scope="level5",
        cases=labels,
        held_out_case="Case12",
        fold_index=0,
        settings=settings,
        model_config=tiny_model_config(),
        output_dir=output_dir,
        device=torch.device("cpu"),
    )

    assert (output_dir / "fold.json").is_file()
    assert (output_dir / "best_ms_hto.pt").is_file()
    assert (output_dir / "history.csv").is_file()
    # support = 其余两个 case 的全部 8 个样本，query = 留出 case 的 4 个样本
    assert record["support_samples"] == 8
    assert record["train_samples"] + record["val_samples"] == 8
    assert record["query_samples"] == 4
    assert record["held_out_case"] == "Case12"
    assert record["standardizer_source"] == "support"
    for section in ("full", "full_without_condition", "parent", "blind_sample_mean"):
        assert np.isfinite(record["metrics"][section]["mae_K"])
        assert record["metrics"][section]["mae_K"] > 0.0


def test_run_fold_rejects_reused_output_directory(tmp_path) -> None:
    directory = tmp_path / "level5_synthetic"
    directory.mkdir()
    _, _, labels = write_synthetic_dataset(directory, samples_per_case=3)
    output_dir = tmp_path / "fold"
    output_dir.mkdir()
    (output_dir / "stale.txt").write_text("x", encoding="utf-8")
    try:
        run_fold(
            directory=directory,
            scope="level5",
            cases=labels,
            held_out_case="Case12",
            fold_index=0,
            settings=FewShotSettings(),
            model_config=tiny_model_config(),
            output_dir=output_dir,
            device=torch.device("cpu"),
        )
    except FileExistsError as error:
        assert "not empty" in str(error)
    else:
        raise AssertionError("a non-empty fold directory should be rejected")


def test_cli_few_shot_defaults() -> None:
    args = build_parser().parse_args(["few-shot"])

    assert args.command == "few-shot"
    assert args.scope is None
    assert args.folds is None
    assert args.support_per_case == 200
    assert args.val_fraction == 0.1
    assert args.init_from is None
    assert args.standardizer_from is None
    assert args.data_root.endswith("train_data/s5")


def test_cli_few_shot_accepts_overrides() -> None:
    args = build_parser().parse_args(
        [
            "few-shot",
            "--folds",
            "Case12,Case15",
            "--support-per-case",
            "50",
            "--init-from",
            "outputs/level4_full30/best_ms_hto.pt",
            "--epochs-global",
            "10",
        ]
    )

    assert args.folds == "Case12,Case15"
    assert args.support_per_case == 50
    assert args.epochs_global == 10

