"""GNO 版 Child（``models/gno.py``）与 U-Net 版 ``PatchRefiner`` 的接口/语义对齐。

这些测试锁住三件事：

1. 图上的邻域取值与「显式窗口」逐位一致（``unfold`` 的索引排布没写反）；
2. 接口与 ``PatchRefiner`` 完全同构——初始残差严格为 0、条件路径零初始化、
   ``condition_parameters()`` 就是阶段 ② 要冻结的那批参数；
3. ``model_config`` / ``MSHTO(**config)`` 能把 GNO 的超参（层数、半径）完整往返，
   而 U-Net 检查点里不会多出 ``gno_*`` 键（老 checkpoint 仍逐字节可复现）。
"""

import pytest
import torch
from torch.nn import functional as F

from ms_hto.models.gno import (
    GraphKernelRefiner,
    neighbourhood_offsets,
    neighbourhood_patches,
)
from ms_hto.models.ms_hto import REFINER_ARCHITECTURES, MSHTO
from ms_hto.models.refiner import PatchRefiner
from ms_hto.training import model_config


def _model(arch: str, **overrides) -> MSHTO:
    kwargs = {
        "in_channels": 3,
        "coarse_size": 8,
        "patch_size": 8,
        "patch_overlap": 4,
        "width": 8,
        "fno_modes": 3,
        "unet_base_channels": 8,
        "patch_batch_size": 8,
        "condition_injection": "full",
        "level_branch": True,
        "refiner_arch": arch,
    }
    kwargs.update(overrides)
    return MSHTO(**kwargs)


def test_neighbourhood_offsets_follow_chebyshev_rings() -> None:
    # ring-1 = 8 邻域，ring-2 再加 16 条边
    assert len(neighbourhood_offsets(1)) == 8
    assert len(neighbourhood_offsets(2)) == 24
    assert (0, 0) not in neighbourhood_offsets(2)
    with pytest.raises(ValueError, match="at least 1"):
        neighbourhood_offsets(0)


def test_neighbourhood_patches_matches_explicit_windows() -> None:
    torch.manual_seed(0)
    field = torch.randn(2, 3, 5, 7)
    for radius in (1, 2):
        patches = neighbourhood_patches(field, radius)
        window = 2 * radius + 1
        assert patches.shape == (2, window * window, 3, 5 * 7)
        padded = F.pad(field, (radius,) * 4)
        for node in range(5 * 7):
            row, column = divmod(node, 7)
            expected = padded[..., row : row + window, column : column + window]
            torch.testing.assert_close(
                patches[:, :, :, node].permute(0, 2, 1), expected.reshape(2, 3, -1)
            )
    with pytest.raises(ValueError, match="at least 1"):
        neighbourhood_patches(field, 0)


def test_gno_refiner_matches_unet_interface_at_init() -> None:
    values = torch.randn(4, 3, 8, 8)
    condition = torch.randn(4, 1, 8, 8)
    for arch in REFINER_ARCHITECTURES:
        model = _model(arch).eval()
        with torch.no_grad():
            conditioned = model.refiner(values, condition)
            unconditioned = model.refiner(values, None)
        assert conditioned.shape == (4, 1, 8, 8)
        # 与 U-Net 版同样的零初始化约定：初始残差逐位为 0
        assert torch.count_nonzero(conditioned) == 0
        assert torch.count_nonzero(unconditioned) == 0


def test_gno_refiner_rejects_bad_inputs() -> None:
    refiner = GraphKernelRefiner(3, base_channels=8, layers=2)
    with pytest.raises(ValueError, match="expected input"):
        refiner(torch.randn(2, 4, 8, 8))
    with pytest.raises(ValueError, match="at least 2"):
        refiner(torch.randn(2, 3, 1, 8))
    with pytest.raises(ValueError, match="unsupported condition_injection"):
        GraphKernelRefiner(3, base_channels=8, condition_injection="none")
    with pytest.raises(ValueError, match="layers must be at least 1"):
        GraphKernelRefiner(3, base_channels=8, layers=0)
    with pytest.raises(ValueError, match="radius must be at least 1"):
        GraphKernelRefiner(3, base_channels=8, radius=0)


def test_gno_condition_parameters_are_the_film_layers() -> None:
    full = GraphKernelRefiner(3, base_channels=8, condition_injection="full", layers=3)
    expected = sum(
        parameter.numel()
        for name in ("condition_layer0", "condition_layer1", "condition_layer2")
        for parameter in getattr(full, name).parameters()
    )
    assert sum(p.numel() for p in full.condition_parameters()) == expected
    # 真实配置（C=128, L=4）下条件路径约占 3.5% 的参数，阶段 ② 冻结才有意义
    realistic = GraphKernelRefiner(
        3, base_channels=128, condition_injection="full", layers=4
    )
    condition = sum(p.numel() for p in realistic.condition_parameters())
    total = sum(p.numel() for p in realistic.parameters())
    assert 0 < condition < 0.05 * total

    bottleneck = GraphKernelRefiner(
        3, base_channels=8, condition_injection="bottleneck", layers=3
    )
    assert [p.shape for p in bottleneck.condition_parameters()] == [
        torch.Size([8, 1, 1, 1]),
        torch.Size([8]),
    ]
    # 两种模式的参数键集合互斥，与 U-Net 版同样的口径
    assert not any(key.startswith("condition_layer") for key in bottleneck.state_dict())
    assert not any(key.startswith("condition_projection") for key in full.state_dict())


def test_gno_condition_path_starts_as_noop_then_takes_effect() -> None:
    torch.manual_seed(0)
    refiner = GraphKernelRefiner(
        3, base_channels=8, condition_injection="full", layers=2
    )
    with torch.no_grad():
        # 先打开输出通路，否则零初始化的 residual_head 会掩盖条件路径的差异
        refiner.residual_head.weight.normal_(0.0, 0.1)
    values = torch.randn(4, 3, 8, 8)
    condition = torch.randn(4, 1, 8, 8)
    with torch.no_grad():
        before = refiner(values, condition)
        without = refiner(values, None)
    torch.testing.assert_close(before, without)

    with torch.no_grad():
        refiner.condition_layer0.scale_shift.weight.normal_(0.0, 0.1)
        after = refiner(values, condition)
    assert not torch.allclose(before, after)


def test_gno_child_trains_end_to_end_with_level_branch() -> None:
    torch.manual_seed(0)
    model = _model("gno", gno_layers=2, gno_radius=1, coarse_size=4, patch_size=8)
    model.configure_level_scales(20.0, 16.0, 300.0, 300.0, 32.0)
    values = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        # 零初始化的 residual_head 会把梯度完全挡在门外，先把它打开
        model.refiner.residual_head.weight.normal_(0.0, 0.1)
    output = model(values)
    assert output.shape == (2, 1, 16, 16)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    # 图核积分必须真的接进了计算图：逐邻域位置偏置要有梯度
    gradient = model.refiner.blocks[0].kernel_bias.grad
    assert gradient is not None
    assert gradient.abs().sum() > 0


def test_model_config_roundtrips_gno_knobs() -> None:
    model = _model("gno", gno_layers=3, gno_radius=2)
    config = model_config(model)
    assert config["refiner_arch"] == "gno"
    assert config["gno_layers"] == 3
    assert config["gno_radius"] == 2

    restored = MSHTO(**config)
    # 结构一致到可以严格加载原权重（U-Net 检查点换 GNO 会直接报 size mismatch）
    assert set(restored.state_dict()) == set(model.state_dict())
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.configure_level_scales(20.0, 16.0, 300.0, 300.0, 32.0)
    model.configure_level_scales(20.0, 16.0, 300.0, 300.0, 32.0)
    values = torch.randn(2, 3, 16, 16)
    model.eval()
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(values), model(values))


def test_unet_model_config_keeps_legacy_keys() -> None:
    config = model_config(_model("unet"))
    # 老 checkpoint 的 model_config 里没有 gno_* 键，这里也不能多出来
    assert config["refiner_arch"] == "unet"
    assert "gno_layers" not in config
    assert "gno_radius" not in config
    assert isinstance(MSHTO(**config).refiner, PatchRefiner)


def test_unknown_refiner_arch_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported refiner_arch"):
        _model("transformer")
