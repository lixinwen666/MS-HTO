"""诊断脚本（`scripts/error_decomposition.py` / `scripts/condition_oracle.py`）的冒烟测试。

两个脚本都是「只读产物 + 打印报告」的形态，没有入口函数签名可断言，所以这里既测
可单独调用的数值辅助函数，也直接跑一次 ``main()`` 并对 stdout 做结构断言，
避免 argparse 名称/参数漂移或 npz 字段约定变化后悄悄失效。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from ms_hto.data.ic_thermbench import ICStandardizer
from ms_hto.models.ms_hto import MSHTO
from ms_hto.training import configure_model_level

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"diagnostics_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def smooth_field(samples: int, size: int = 32) -> np.ndarray:
    axis = np.linspace(0.0, 1.0, size, dtype=np.float64)
    base = np.sin(2 * np.pi * axis[:, None]) + np.cos(2 * np.pi * axis[None, :])
    return np.repeat(base[None, :, :], samples, axis=0)


def test_radial_power_puts_smooth_error_in_low_bins() -> None:
    module = load_script("error_decomposition")
    smooth = smooth_field(4)
    smooth_power = module.radial_power(smooth - smooth.mean(axis=(1, 2), keepdims=True))
    checker = np.indices((4, 32, 32)).sum(axis=0) % 2 * 1.0
    checker_power = module.radial_power(checker - checker.mean(axis=(1, 2), keepdims=True))
    # 低频场：前两档占绝大部分；棋盘格：能量压在最后几档
    assert smooth_power[:3].sum() > 0.95 * smooth_power.sum()
    assert checker_power[-4:].sum() > 0.9 * checker_power.sum()


def test_gaussian_blur_preserves_shape_and_reduces_contrast() -> None:
    module = load_script("error_decomposition")
    field = np.random.default_rng(0).normal(size=(2, 16, 24))
    blurred = module.gaussian_blur(field, 0.7)
    assert blurred.shape == field.shape
    assert blurred.std() < field.std()


def test_resolve_npz_accepts_directory_or_file(tmp_path) -> None:
    module = load_script("error_decomposition")
    assert module.resolve_npz(tmp_path) == tmp_path / "eval_samples.npz"
    assert module.resolve_npz(tmp_path / "a.npz") == tmp_path / "a.npz"


def test_error_decomposition_main_prints_all_sections(tmp_path, monkeypatch, capsys) -> None:
    module = load_script("error_decomposition")
    target = smooth_field(6) * 3.0 + 350.0
    prediction = target + 0.4 * smooth_field(6) + 0.05
    np.savez(tmp_path / "eval_samples.npz", target=target, prediction=prediction)
    monkeypatch.setattr(sys, "argv", ["error_decomposition.py", str(tmp_path)])
    module.main()
    out = capsys.readouterr().out
    for section in (
        "误差功率的频段分布",
        "逐 k：误差功率 / 真值功率",
        "patch 相位",
        "按 |grad T| 十分位统计 MAE",
        "到边界距离上的 MAE",
        "模糊 / 锐化后的 MAE",
    ):
        assert section in out
    shares = [
        float(line.strip().split()[-1].rstrip("%"))
        for line in out.splitlines()
        if line.strip().startswith("k") and line.strip().endswith("%")
    ]
    assert len(shares) == 4
    assert abs(sum(shares) - 100.0) < 0.05


def make_model() -> MSHTO:
    return MSHTO(
        in_channels=3,
        coarse_size=8,
        patch_size=8,
        patch_overlap=4,
        width=8,
        fno_modes=3,
        unet_base_channels=8,
        patch_batch_size=8,
    )


def test_global_features_shape_and_top_slice() -> None:
    module = load_script("condition_oracle")
    power = np.random.default_rng(0).random((5, 3, 8, 8))
    features = module.global_features(power)
    assert features.shape == (5, 9)
    assert np.all(features[:, 3:6] >= features[:, :3])  # top-1% 均值 >= 全局均值


def test_refined_matches_model_forward_with_same_parent_field() -> None:
    module = load_script("condition_oracle")
    model = make_model().eval()
    inputs = torch.randn(2, 3, 17, 21)
    with torch.no_grad():
        # 打破零初始化，否则残差恒为 0，这个等式没有信息量
        model.refiner.residual_head.weight.normal_(0.0, 0.1)
        model.refiner.residual_head.bias.normal_()
        for parameter in model.refiner.condition_parameters():
            parameter.normal_(0.0, 0.1)
        parent_field = model.predict_parent(inputs)
        direct = model(inputs, use_condition=True).squeeze(1)
        via_script = module.refined(model, inputs, parent_field)
    assert via_script.shape == direct.shape
    torch.testing.assert_close(via_script, direct)


def test_ablation_parent_only_honours_level_branch() -> None:
    """A 行（只有 Parent）必须像 ``load_checkpoint`` 一样注入电平尺度。

    ``level_branch=True`` 的 ``predict_parent`` 需要 ``level_std`` / ``residual_std``
    才能把 ``(电平, 去均值残差场)`` 换回物理温度；漏掉 ``configure_model_level``
    时脚本会直接抛 ``RuntimeError``（历史上 ``level_branch`` 检查点就是这个表现）。
    """
    module = load_script("ablation")
    config = {
        "in_channels": 3,
        "coarse_size": 8,
        "patch_size": 8,
        "patch_overlap": 4,
        "width": 8,
        "fno_modes": 3,
        "unet_base_channels": 8,
        "patch_batch_size": 8,
        "level_branch": True,
    }
    model = MSHTO(**config).eval()
    standardizer = ICStandardizer(
        input_mean=[0.0, 0.0, 0.0],
        input_std=[1.0, 1.0, 1.0],
        target_mean=340.0,
        target_std=20.0,
        level_mean=340.0,
        level_std=19.0,
        residual_std=6.5,
    )
    # 参照模型也要注入尺度，否则 ``model.predict_parent`` 自己就会抛异常
    configure_model_level(model, standardizer)
    parent_state = {
        "model_config": config,
        "model_state": model.parent.state_dict(),
        "standardizer": standardizer.to_dict(),
        "stage": "global",
        "epoch": 1,
    }
    parent_only = module.build_parent_only(
        parent_state, standardizer, torch.device("cpu")
    )
    inputs = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        standalone = parent_only.predict_parent(inputs)
        from_full = model.predict_parent(inputs)
    torch.testing.assert_close(standalone, from_full)
    assert not parent_only.training
