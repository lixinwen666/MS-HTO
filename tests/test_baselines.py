"""零分解基线（`ms_hto.models.baselines` / `ms_hto.baselines`）的测试。

覆盖三件事：

1. **参数量**必须与 `docs/s2_experiment_report.md` §11.13 的表格一致
   （3,282,305 / 2,944,641），否则「同参数量对比」这句话就不成立；
2. 前向形状与 `build_baseline` / `baseline_from_config` 的往返；
3. `train_baseline` 的单阶段循环真的会训练、按 val RMSE 留最优、
   把 `history.csv` 写成与 `train_pipeline` 相同的列。
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from ms_hto.baselines import (
    evaluate_baseline,
    load_baseline_checkpoint,
    train_baseline,
)
from ms_hto.data.ic_thermbench import ICStandardizer
from ms_hto.models.baselines import (
    FullImageUNet,
    FullResolutionFNO,
    ParallelFNOUNet,
    baseline_config,
    baseline_from_config,
    baseline_parameters,
    build_baseline,
)
from ms_hto.models.ms_hto import MSHTO
from ms_hto.models.sau_fno import SAUFNO2d, SelfAttentionBlock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

#: §11.13 表格里的两行（`sum(p.numel())`，cfloat 记 1）+ 并行残差框架 + SAU-FNO
EXPECTED_PARAMETERS = {
    "fno_full": 3_282_305,
    "unet_full": 2_944_641,
    "fno_unet_parallel": 3_151_682,
    "sau_fno": 3_162_447,
}


def standardizer() -> ICStandardizer:
    return ICStandardizer([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 340.0, 20.0)


def synthetic_loader(
    samples: int, size: int = 32, batch_size: int = 4, seed: int = 0
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(samples, 3, size, size, generator=generator)
    # 与 MatThermalDataset 的约定一致：target 是 (B,H,W)，没有通道维
    target = inputs.mean(dim=1) * 0.5 + 0.25
    return DataLoader(TensorDataset(inputs, target), batch_size=batch_size)


def test_parameter_counts_match_the_report_table() -> None:
    fno = build_baseline("fno_full", 3, width=32, modes=20, layers=4)
    unet = build_baseline("unet_full", 3, base_channels=80)
    parallel = build_baseline("fno_unet_parallel", 3)
    sau_fno = build_baseline("sau_fno", 3)
    assert baseline_parameters(fno) == EXPECTED_PARAMETERS["fno_full"]
    assert baseline_parameters(unet) == EXPECTED_PARAMETERS["unet_full"]
    assert baseline_parameters(parallel) == EXPECTED_PARAMETERS["fno_unet_parallel"]
    assert baseline_parameters(sau_fno) == EXPECTED_PARAMETERS["sau_fno"]
    # 并行框架刻意贴近 MS-HTO 的 3,150,019，差距应在 0.1% 以内
    assert abs(baseline_parameters(parallel) - 3_150_019) / 3_150_019 < 1e-3
    # SAU-FNO 受 [L, M, bypass_base] 的整数约束，只能贴到 0.5% 以内
    assert abs(baseline_parameters(sau_fno) - 3_150_019) / 3_150_019 < 5e-3


@pytest.mark.parametrize("arch", ["fno_full", "unet_full"])
def test_forward_returns_single_channel_field(arch: str) -> None:
    model = build_baseline(arch, 3, **({"width": 8, "modes": 4, "layers": 2}
                                      if arch == "fno_full" else {"base_channels": 8}))
    output = model(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 1, 32, 32)


def test_unet_full_handles_odd_sizes_via_size_matched_upsampling() -> None:
    model = FullImageUNet(3, base_channels=8, scales=3)
    # 40 → 20 → 10，上采样按 skip 的形状对齐，不要求 2 的幂
    assert model(torch.randn(1, 3, 40, 40)).shape == (1, 1, 40, 40)
    with pytest.raises(ValueError, match="expected input"):
        model(torch.randn(1, 2, 40, 40))


def test_parallel_fno_unet_forward_is_sum_of_two_branches() -> None:
    model = ParallelFNOUNet(
        3,
        fno_width=8,
        fno_modes=4,
        fno_layers=2,
        unet_base_channels=8,
        zero_init_residual=False,
    )
    values = torch.randn(2, 3, 32, 32)
    output = model(values)
    assert output.shape == (2, 1, 32, 32)
    # 并行相加：输出严格等于两路输出之和（两路都读同一份原始输入）
    expected = model.low_frequency(values) + model.residual(values)
    assert torch.allclose(output, expected)


def test_parallel_fno_unet_zero_init_residual_starts_as_pure_fno() -> None:
    model = ParallelFNOUNet(
        3,
        fno_width=8,
        fno_modes=4,
        fno_layers=2,
        unet_base_channels=8,
        zero_init_residual=True,
    )
    values = torch.randn(2, 3, 32, 32)
    # 残差头零初始化 → U-Net 分支初始输出恒为 0 → 整体等于纯 FNO
    assert torch.count_nonzero(model.residual(values)) == 0
    assert torch.allclose(model(values), model.low_frequency(values))


def test_sau_fno_forward_returns_single_channel_field() -> None:
    model = build_baseline(
        "sau_fno",
        3,
        width=8,
        modes=4,
        fourier_layers=1,
        unet_layers=1,
        bypass_base=4,
        bypass_levels=2,
        attention_dim=8,
        attention_chunk=256,
    )
    output = model(torch.randn(2, 3, 32, 32))
    assert output.shape == (2, 1, 32, 32)
    with pytest.raises(ValueError, match="expected input"):
        model(torch.randn(2, 2, 32, 32))


def test_sau_fno_layers_are_additive_fourier_unet_and_linear() -> None:
    """Eq.(6)/(8)：纯 Fourier 层 = K+W，U-Fourier 层 = K+U+W，都过 GELU。"""
    model = build_baseline(
        "sau_fno",
        3,
        width=8,
        modes=4,
        fourier_layers=1,
        unet_layers=1,
        bypass_base=4,
        bypass_levels=2,
        attention_dim=8,
        attention=False,
    )
    hidden = torch.randn(2, 8, 32, 32)
    plain = model.spectral_layers[0]
    mixed = model.unet_spectral_layers[0]
    expected_plain = torch.nn.functional.gelu(
        plain.spectral(hidden) + plain.local(hidden)
    )
    assert torch.allclose(plain(hidden), expected_plain)
    expected_mixed = torch.nn.functional.gelu(
        mixed.spectral(hidden) + mixed.bypass(hidden) + mixed.local(hidden)
    )
    assert torch.allclose(mixed(hidden), expected_mixed)


def test_sau_fno_attention_ablation_removes_the_block() -> None:
    with_attention = build_baseline("sau_fno", 3, attention=True)
    without = build_baseline("sau_fno", 3, attention=False)
    assert isinstance(with_attention.self_attention, SelfAttentionBlock)
    assert without.self_attention is None
    # 去掉注意力会少掉 Q/K/V/门控/投影这几个 1×1 卷积
    assert baseline_parameters(without) < baseline_parameters(with_attention)


def test_sau_fno_chunked_attention_matches_unchunked() -> None:
    chunked = SelfAttentionBlock(8, dim=8, chunk=64)
    whole = SelfAttentionBlock(8, dim=8, chunk=0)
    whole.load_state_dict(chunked.state_dict())
    values = torch.randn(1, 8, 16, 16)
    assert torch.allclose(chunked(values), whole(values), atol=1e-6)


def test_sau_fno_attention_residual_is_identity_when_output_zeroed() -> None:
    block = SelfAttentionBlock(8, dim=8, residual=True, chunk=0)
    # 通道门控（权重 + 偏置）置零 → 注意力输出为 0 → 只剩下残差
    torch.nn.init.zeros_(block.channel.weight)
    torch.nn.init.zeros_(block.channel.bias)
    values = torch.randn(1, 8, 8, 8)
    assert torch.allclose(block(values), values)

    plain = SelfAttentionBlock(8, dim=8, residual=False, chunk=0)
    torch.nn.init.zeros_(plain.channel.weight)
    torch.nn.init.zeros_(plain.channel.bias)
    assert torch.count_nonzero(plain(values)) == 0


def test_baseline_config_round_trips() -> None:
    fno = FullResolutionFNO(3, width=16, modes=6, layers=3)
    unet = FullImageUNet(3, base_channels=16, scales=2)
    parallel = ParallelFNOUNet(
        3,
        fno_width=16,
        fno_modes=6,
        fno_layers=2,
        unet_base_channels=16,
        unet_scales=2,
    )
    sau = SAUFNO2d(
        3,
        width=8,
        modes=4,
        fourier_layers=1,
        unet_layers=1,
        bypass_base=4,
        bypass_levels=2,
        attention_dim=8,
        attention_chunk=256,
    )
    for model in (fno, unet, parallel, sau):
        config = baseline_config(model)
        rebuilt = baseline_from_config(config)
        assert type(rebuilt) is type(model)
        assert baseline_parameters(rebuilt) == baseline_parameters(model)
        # 权重可以逐位加载
        rebuilt.load_state_dict(model.state_dict())


def test_build_baseline_rejects_unknown_arch() -> None:
    with pytest.raises(ValueError, match="unsupported baseline arch"):
        build_baseline("deeponet", 3)


def test_baseline_config_rejects_foreign_module() -> None:
    with pytest.raises(ValueError, match="not a baseline model"):
        baseline_config(torch.nn.Linear(2, 2))


def test_train_baseline_writes_history_and_best_checkpoint(tmp_path) -> None:
    torch.manual_seed(0)
    model = FullResolutionFNO(3, width=8, modes=4, layers=2)
    standardizer_value = standardizer()
    train_loader = synthetic_loader(16, batch_size=8, seed=1)
    val_loader = synthetic_loader(8, batch_size=8, seed=2)
    best = train_baseline(
        model,
        train_loader,
        val_loader,
        standardizer_value,
        torch.device("cpu"),
        tmp_path,
        epochs=2,
        snapshot_epochs=(1,),
    )
    assert best.name == "best.pt" and best.is_file()
    assert (tmp_path / "epoch001.pt").is_file()

    with (tmp_path / "history.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    assert set(rows[0]) == {
        "stage",
        "epoch",
        "train_loss",
        "val_rmse_K",
        "val_mae_K",
    }
    # loss 必须真的在下降，否则这个 smoke test 抓不到「训练没接上」的 bug
    assert float(rows[1]["train_loss"]) < float(rows[0]["train_loss"])

    reloaded, loaded_standardizer, checkpoint = load_baseline_checkpoint(
        best, torch.device("cpu")
    )
    assert checkpoint["stage"] == "baseline"
    assert loaded_standardizer.target_mean == pytest.approx(340.0)
    metrics = evaluate_baseline(
        reloaded, val_loader, loaded_standardizer, torch.device("cpu")
    )
    assert metrics["mae_K"] > 0 and metrics["rmse_K"] >= metrics["mae_K"]


def test_train_baseline_refuses_to_reuse_a_history(tmp_path) -> None:
    model = FullResolutionFNO(3, width=8, modes=4, layers=2)
    loader = synthetic_loader(8)
    kwargs = dict(
        train_loader=loader,
        val_loader=loader,
        standardizer=standardizer(),
        device=torch.device("cpu"),
        output_dir=tmp_path,
        epochs=1,
    )
    train_baseline(model, **kwargs)
    with pytest.raises(FileExistsError, match="already exists"):
        train_baseline(model, **kwargs)


def load_script(name: str):
    """把 ``scripts/<name>.py`` 当模块导入（脚本没有 pakcage，只能按路径加载）。"""
    import importlib.util
    from types import ModuleType

    spec = importlib.util.spec_from_file_location(
        f"baseline_script_{name}", SCRIPTS / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_baseline_checkpoint_rejects_foreign_file(tmp_path) -> None:
    path = tmp_path / "not-a-checkpoint.pt"
    torch.save({"weights": {}}, path)
    with pytest.raises(ValueError, match="not a valid baseline checkpoint"):
        load_baseline_checkpoint(path, torch.device("cpu"))


def test_level_ab_report_dispatches_baseline_and_mshto_checkpoints(tmp_path) -> None:
    """`scripts/level_ab_report.py` 必须能同时读两种检查点（否则没法放进同一张表）。"""
    from ms_hto.baselines import save_baseline_checkpoint
    from ms_hto.training import model_config

    module = load_script("level_ab_report")
    model = FullResolutionFNO(3, width=8, modes=4, layers=2)
    baseline_path = tmp_path / "baseline.pt"
    save_baseline_checkpoint(
        baseline_path, model, standardizer(), epoch=7, validation={"rmse_K": 1.0}
    )
    loaded, loaded_standardizer, _, kind = module.load_any_checkpoint(
        baseline_path, torch.device("cpu")
    )
    assert kind == "baseline"
    assert isinstance(loaded, FullResolutionFNO)
    assert loaded_standardizer.target_mean == pytest.approx(340.0)

    mshto = MSHTO(
        in_channels=3,
        coarse_size=8,
        patch_size=8,
        patch_overlap=4,
        width=8,
        fno_modes=3,
        unet_base_channels=8,
        patch_batch_size=8,
    )
    mshto_path = tmp_path / "mshto.pt"
    torch.save(
        {
            "stage": "conditional",
            "model_config": model_config(mshto),
            "model_state": mshto.state_dict(),
            "standardizer": standardizer().to_dict(),
            "epoch": 3,
            "validation": {"rmse_K": 1.5, "mae_K": 1.1},
        },
        mshto_path,
    )
    _, _, _, kind = module.load_any_checkpoint(mshto_path, torch.device("cpu"))
    assert kind == "ms_hto"
