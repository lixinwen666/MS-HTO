"""显式电平分解（``level_branch``）的回归测试。

覆盖四件事：

1. 标准器统计量的恒等式 ``target_var = level_var + residual_var``（ANOVA），
   以及老 ``normalization.json``（没有电平统计量）仍能加载；
2. 组合输出与 ``(电平, 去均值残差场)`` 的分量严格一致，且预测的空间均值
   完全由电平头决定；
3. 检查点往返（``level_branch`` 写进 ``model_config``，尺度从标准器恢复）；
4. 三阶段训练在 ``level_branch`` 下能跑通并落盘可加载的检查点。
"""

import h5py
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ms_hto.cli import build_parser
from ms_hto.data.ic_thermbench import (
    ICStandardizer,
    MatThermalDataset,
    compute_standardizer,
    split_indices,
)
from ms_hto.models.ms_hto import MSHTO
from ms_hto.training import (
    configure_model_level,
    load_checkpoint,
    model_config,
    train_pipeline,
)


def _write_dataset(directory, samples: int = 8, size: int = 16) -> None:
    """电平随样本变化、形状固定 → 电平方差与残差方差都可解析核对。"""
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(samples, 3, 1, size, size)).astype(np.float32)
    outputs = np.zeros((samples, 1, size, size), dtype=np.float32)
    grid = np.linspace(-1.0, 1.0, size)
    shape = (grid[None, :] ** 2 - grid[:, None] ** 2).astype(np.float32)  # 均值为 0
    for sample in range(samples):
        outputs[sample, 0] = 300.0 + 10.0 * sample + 2.0 * shape
    with h5py.File(directory / "input.mat", "w") as file:
        file.create_dataset("data", data=inputs)
    with h5py.File(directory / "output.mat", "w") as file:
        file.create_dataset("data", data=outputs)


def _standardizer() -> ICStandardizer:
    return ICStandardizer(
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        300.0,
        20.0,
        level_mean=300.0,
        level_std=12.0,
        residual_std=16.0,
    )


def _model(level_branch: bool = True) -> MSHTO:
    return MSHTO(
        in_channels=3,
        coarse_size=8,
        patch_size=8,
        patch_overlap=4,
        width=8,
        fno_modes=3,
        unet_base_channels=8,
        patch_batch_size=8,
        condition_injection="full",
        level_branch=level_branch,
    )


def test_level_statistics_satisfy_variance_identity(tmp_path) -> None:
    _write_dataset(tmp_path)
    standardizer = compute_standardizer(tmp_path, "level2", chunk_size=3)

    assert standardizer.has_level_statistics
    # 逐样本均值的均值 == 全体像素均值
    assert standardizer.level_mean == pytest.approx(
        standardizer.target_mean, abs=1e-8
    )
    # 方差分解：Var(T) = Var(mean(T)) + mean(Var(T - mean(T)))
    assert standardizer.level_std**2 + standardizer.residual_std**2 == pytest.approx(
        standardizer.target_std**2, rel=1e-9
    )
    # 场景里电平是 300 + 10*i 的等差数列，std = 10*sqrt((k^2-1)/12)
    train_samples = len(split_indices(8, "level2", "train"))
    expected_level_std = 10.0 * np.sqrt((train_samples**2 - 1) / 12.0)
    assert standardizer.level_std == pytest.approx(expected_level_std, rel=1e-6)


def test_old_normalization_json_loads_without_level_statistics() -> None:
    legacy = {
        "input_mean": [0.0, 1.0, 2.0],
        "input_std": [1.0, 1.0, 1.0],
        "target_mean": 338.28,
        "target_std": 19.742,
    }
    standardizer = ICStandardizer.from_dict(legacy)

    assert not standardizer.has_level_statistics
    assert standardizer.to_dict() == legacy
    with pytest.raises(ValueError, match="level statistics"):
        standardizer.normalize_level(torch.zeros(1))


def test_level_statistics_must_be_provided_together() -> None:
    with pytest.raises(ValueError, match="provided together"):
        ICStandardizer([0.0], [1.0], 300.0, 10.0, level_mean=300.0)
    with pytest.raises(ValueError, match="must be positive"):
        ICStandardizer(
            [0.0], [1.0], 300.0, 10.0, level_mean=300.0, level_std=0.0, residual_std=1.0
        )


def test_level_branch_needs_statistics_before_inference() -> None:
    model = _model()
    assert not model.level_scales_configured
    with pytest.raises(RuntimeError, match="level statistics before inference"):
        model(torch.zeros(1, 3, 16, 16))
    with pytest.raises(ValueError, match="level statistics"):
        configure_model_level(
            model, ICStandardizer([0.0] * 3, [1.0] * 3, 300.0, 20.0)
        )



def test_composed_output_is_level_plus_mean_free_residual() -> None:
    model = _model().eval()
    standardizer = _standardizer()
    configure_model_level(model, standardizer)
    with torch.no_grad():
        # 破坏零初始化，否则残差项恒为 0，这个等式没有信息量
        model.refiner.residual_head.weight.normal_(0.0, 0.1)
        model.refiner.residual_head.bias.normal_()
        for parameter in model.refiner.condition_parameters():
            parameter.normal_(0.0, 0.1)
        inputs = torch.randn(2, 3, 16, 16)
        composed = model(inputs, use_condition=True)
        residual, level = model(inputs, use_condition=True, return_components=True)

    assert composed.shape == (2, 1, 16, 16)
    # 残差场严格去均值：电平只有电平头一个来源
    torch.testing.assert_close(
        residual.mean(dim=(-2, -1)), torch.zeros(2, 1), atol=1e-5, rtol=0.0
    )
    # 物理温度 = level_mean + level_std * L + residual_std * R
    physical = standardizer.denormalize_target(composed)
    expected_mean = standardizer.level_mean + standardizer.level_std * level
    torch.testing.assert_close(
        physical.mean(dim=(-2, -1)), expected_mean, atol=1e-4, rtol=0.0
    )
    torch.testing.assert_close(
        physical,
        expected_mean[..., None, None] + standardizer.residual_std * residual,
        atol=1e-4,
        rtol=0.0,
    )


def test_level_branch_initial_output_equals_composed_parent() -> None:
    model = _model().eval()
    configure_model_level(model, _standardizer())
    inputs = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        refined = model(inputs)
        parent = model.predict_parent(inputs)
    # Refiner 是零初始化，初始输出必须与 Parent 完全一致
    torch.testing.assert_close(refined, parent)


def test_level_branch_checkpoint_round_trip(tmp_path) -> None:
    model = _model()
    standardizer = _standardizer()
    configure_model_level(model, standardizer)
    with torch.no_grad():
        model.refiner.residual_head.bias.normal_()
        inputs = torch.randn(2, 3, 16, 16)
        expected = model(inputs).clone()
    path = tmp_path / "level.pt"
    torch.save(
        {
            "stage": "conditional",
            "model_config": model_config(model),
            "model_state": model.state_dict(),
            "standardizer": standardizer.to_dict(),
            "epoch": 7,
            "validation": {"rmse_K": 0.9, "mae_K": 0.5},
        },
        path,
    )

    loaded, loaded_standardizer, checkpoint = load_checkpoint(
        path, torch.device("cpu")
    )

    assert checkpoint["model_config"]["level_branch"] is True
    assert loaded.level_branch
    assert loaded.level_scales_configured
    assert loaded_standardizer.level_std == pytest.approx(standardizer.level_std)
    with torch.no_grad():
        torch.testing.assert_close(loaded(inputs), expected)


def test_legacy_model_config_defaults_to_no_level_branch() -> None:
    model = _model(level_branch=False)
    config = model_config(model)
    config.pop("level_branch")  # 2026-11-30 之前保存的 model_config
    restored = MSHTO(**config)
    assert not restored.level_branch
    assert restored.parent.level_head is None


def test_train_pipeline_with_level_branch_writes_loadable_checkpoint(tmp_path) -> None:
    dataset_dir = tmp_path / "data"
    dataset_dir.mkdir()
    _write_dataset(dataset_dir, samples=10)
    standardizer = compute_standardizer(dataset_dir, "level2", chunk_size=4)
    train_dataset = MatThermalDataset(
        dataset_dir, "level2", "train", standardizer, indices=list(range(7))
    )
    val_dataset = MatThermalDataset(
        dataset_dir, "level2", "val", standardizer, indices=[7, 8, 9]
    )
    model = _model()
    output_dir = tmp_path / "run"

    best = train_pipeline(
        model=model,
        train_loader=DataLoader(train_dataset, batch_size=4, shuffle=False),
        val_loader=DataLoader(val_dataset, batch_size=4, shuffle=False),
        standardizer=standardizer,
        device=torch.device("cpu"),
        output_dir=output_dir,
        learning_rate=1e-3,
        weight_decay=0.0,
        epochs_global=1,
        epochs_local_pretrain=1,
        epochs_conditional=1,
    )

    assert best == output_dir / "best_ms_hto.pt"
    history = (output_dir / "history.csv").read_text(encoding="utf-8").splitlines()
    assert len(history) == 4  # 表头 + 三个阶段各一行
    for line in history[1:]:
        assert np.isfinite(float(line.split(",")[2]))

    loaded, _, checkpoint = load_checkpoint(best, torch.device("cpu"))
    assert checkpoint["model_config"]["level_branch"] is True
    assert checkpoint["standardizer"]["level_std"] == pytest.approx(
        standardizer.level_std
    )
    with torch.no_grad():
        prediction = loaded(torch.randn(2, 3, 16, 16))
    assert prediction.shape == (2, 1, 16, 16)
    assert torch.isfinite(prediction).all()


def test_cli_exposes_level_branch_flags() -> None:
    parser = build_parser()
    defaults = parser.parse_args(["train"])
    assert defaults.level_branch is None
    assert defaults.level_loss_weight is None
    args = parser.parse_args(["train", "--level-branch", "--level-loss-weight", "0.5"])
    assert args.level_branch is True
    assert args.level_loss_weight == 0.5
    assert parser.parse_args(["few-shot", "--level-branch"]).level_branch is True


def _load_script(name: str):
    """诊断脚本没有可 import 的包路径，按 ``tests/test_diagnostics_scripts.py`` 的方式加载。"""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"diagnostics_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_disabled_level_branch_keeps_the_dc_component() -> None:
    """``level_branch=False`` 时电平仍由场分支负责，不能把均值抹掉。

    回归用例：``predict_parent_residual`` 一度无条件 ``_mean_free``，
    使基线（无电平分支）模型的预测均值恒为 0，Val RMSE 退化到 ``level_std``
    量级（S2 ≈15 K），而训练损失看起来一切正常。
    """
    torch.manual_seed(0)
    model = _model(level_branch=False)
    with torch.no_grad():
        model.parent.output_projection[-1].bias.fill_(0.75)
    inputs = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        field, level = model.predict_parent_residual(inputs)
        coarse = model.parent(
            F.adaptive_avg_pool2d(inputs, (model.coarse_size, model.coarse_size))
        )
    assert level is None
    assert abs(float(field.mean())) > 0.5, "DC 分量被误抹掉"
    assert float(field.mean()) == pytest.approx(float(coarse.mean()), abs=0.1)


def test_level_ab_report_decomposition_is_exact() -> None:
    module = _load_script("level_ab_report")
    rng = np.random.default_rng(1)
    target = rng.normal(300.0, 5.0, size=(4, 12, 12))
    # 形状误差：逐样本零均值的噪声场；电平误差：整体 -2 K
    shape_noise = rng.normal(0.0, 0.5, size=target.shape)
    shape_noise -= shape_noise.mean(axis=(1, 2), keepdims=True)
    prediction = target - 2.0 + shape_noise

    metrics = module.decompose_level_error(prediction, target)

    # 平方误差严格可加：rmse^2 == level_rmse^2 + shape_rmse^2
    assert metrics["rmse_K"] ** 2 == pytest.approx(
        metrics["level_rmse_K"] ** 2 + metrics["shape_rmse_K"] ** 2, rel=1e-10
    )
    # 常数偏置下电平误差就是 -2 K，形状误差只剩噪声
    assert metrics["level_bias_K"] == pytest.approx(-2.0, abs=1e-9)
    assert metrics["level_rmse_K"] == pytest.approx(2.0, abs=1e-9)
    assert metrics["shape_rmse_K"] == pytest.approx(0.5, rel=0.05)
    assert metrics["shape_mae_K"] == pytest.approx(0.4, rel=0.05)  # 0.5*sqrt(2/pi)
    assert metrics["dc_share"] == pytest.approx(4.0 / (4.0 + 0.25), rel=0.05)
    assert metrics["level_corr"] == pytest.approx(1.0, abs=1e-9)
    # 只有常数偏置时斜率仍为 1（偏置只进截距）
    assert metrics["level_slope"] == pytest.approx(1.0, abs=1e-9)
    # 电平被压向均值一半 → 回归斜率严格 0.5（收缩诊断）
    shrunk = target + (-0.5 * target.mean(axis=(1, 2)))[:, None, None]
    shrunk_metrics = module.decompose_level_error(shrunk, target)
    assert shrunk_metrics["level_slope"] == pytest.approx(0.5, abs=1e-9)
    assert shrunk_metrics["level_bias_K"] < 0.0
    # 完美预测退化时不除零
    assert module.decompose_level_error(target, target)["dc_share"] == 0.0
    # 形状也对时电平误差与总 RMSE 一致（纯直流误差）
    offset = module.decompose_level_error(target + 3.0, target)
    assert offset["shape_rmse_K"] == pytest.approx(0.0, abs=1e-12)
    assert offset["dc_share"] == pytest.approx(1.0)
    # 电平误差的尾部统计：p50 <= p90 <= p99 <= max，且 p99 与 max 能抓到离群样本
    assert (
        metrics["level_p50_K"]
        <= metrics["level_p90_K"]
        <= metrics["level_p99_K"]
        <= metrics["level_max_K"]
    )
    assert metrics["level_p50_K"] == pytest.approx(
        np.median(np.abs(prediction - target).mean(axis=(1, 2))), abs=1e-9
    )
    outlier = target.copy()
    outlier[0] += 25.0  # 只有一个样本电平偏 25 K
    flagged = module.decompose_level_error(outlier, target)
    assert flagged["level_max_K"] == pytest.approx(25.0)
    assert flagged["level_mae_K"] == pytest.approx(25.0 / 4)
    assert flagged["level_frac_over_0p5_K"] == pytest.approx(0.25)
    assert metrics["level_frac_over_0p5_K"] == pytest.approx(1.0)  # 全部偏 2 K


def test_level_ab_report_runs_on_checkpoints(tmp_path, capsys) -> None:
    import json

    module = _load_script("level_ab_report")
    dataset_dir = tmp_path / "level2_steady"
    dataset_dir.mkdir()
    _write_dataset(dataset_dir, samples=8)
    standardizer = _standardizer()

    paths = []
    for name, level_branch in (("run_base", False), ("run_level", True)):
        model = _model(level_branch=level_branch)
        configure_model_level(model, standardizer)
        directory = tmp_path / name
        directory.mkdir()
        path = directory / "best_ms_hto.pt"
        torch.save(
            {
                "stage": "conditional",
                "model_config": model_config(model),
                "model_state": model.state_dict(),
                "standardizer": standardizer.to_dict(),
                "epoch": 1,
            },
            path,
        )
        paths.append(path)

    json_path = tmp_path / "report.json"
    argv = ["level_ab_report.py"]
    for path in paths:
        argv += ["--checkpoint", str(path)]
    argv += [
        "--data-root", str(tmp_path),
        "--scope", "level2",
        "--split", "val",
        "--device", "cpu",
        "--batch-size", "2",
        "--json", str(json_path),
    ]
    import sys

    original = sys.argv
    sys.argv = argv
    try:
        assert module.main() == 0
    finally:
        sys.argv = original

    stdout = capsys.readouterr().out
    assert "run_base" in stdout and "run_level" in stdout
    assert "电平 RMSE" in stdout and "形状 RMSE" in stdout
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert [row["name"] for row in report["runs"]] == ["run_base", "run_level"]
    assert [row["level_branch"] for row in report["runs"]] == [False, True]
    for row in report["runs"]:
        assert row["rmse_K"] > 0
        assert 0.0 <= row["dc_share"] <= 1.0
        assert row["samples"] > 0
        # 未训练的随机权重下电平预测与真值几乎不相关，但指标必须落在合法区间；
        # 合成数据集的 val 可能只有 1 个样本，此时电平方差为 0，斜率/相关系数无定义（nan）
        assert np.isnan(row["level_corr"]) or -1.0 <= row["level_corr"] <= 1.0
        assert np.isnan(row["level_slope"]) or np.isfinite(row["level_slope"])
    # 电平头只在打开 level_branch 时可用
    assert "level_head_mae_K" not in report["runs"][0]
    assert report["runs"][1]["level_head_mae_K"] >= 0.0
    # 场分支去均值 + 电平头 = 完整输出，所以两路电平必须逐个样本一致
    assert report["runs"][1]["level_head_slope"] == pytest.approx(
        report["runs"][1]["level_slope"], rel=1e-4, nan_ok=True
    )

