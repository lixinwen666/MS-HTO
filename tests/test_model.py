import h5py
import numpy as np
import torch

from ms_hto.data.ic_thermbench import (
    MatThermalDataset,
    compute_standardizer,
    split_indices,
)
from ms_hto.models.ms_hto import MSHTO


def make_model(condition_injection: str = "bottleneck") -> MSHTO:
    return MSHTO(
        in_channels=3,
        coarse_size=8,
        patch_size=8,
        patch_overlap=4,
        width=8,
        fno_modes=3,
        unet_base_channels=8,
        patch_batch_size=8,
        condition_injection=condition_injection,
    )


def test_zero_initialized_condition_is_initially_noop() -> None:
    for mode in ("bottleneck", "full"):
        model = make_model(mode).eval()
        inputs = torch.randn(2, 3, 19, 23)
        with torch.no_grad():
            parent = model.predict_parent(inputs)
            output = model(inputs)
            unconditioned = model(inputs, use_condition=False)
        assert output.shape == (2, 1, 19, 23)
        torch.testing.assert_close(output, parent)
        torch.testing.assert_close(output, unconditioned)


def test_condition_injection_modes_switch_parameter_layout() -> None:
    legacy = make_model("bottleneck")
    full = make_model("full")
    legacy_keys = set(legacy.state_dict())
    full_keys = set(full.state_dict())
    # 历史口径保持不变：老 checkpoint 仍能严格加载
    assert "refiner.condition_projection.weight" in legacy_keys
    assert not {
        key for key in legacy_keys if key.startswith("refiner.condition_bottleneck")
    }
    # full 模式只有多尺度 FiLM，没有旧的 1×1 conv
    assert "refiner.condition_bottleneck.scale_shift.weight" in full_keys
    assert "refiner.condition_decoder2.scale_shift.weight" in full_keys
    assert "refiner.condition_decoder1.scale_shift.weight" in full_keys
    assert "refiner.condition_projection.weight" not in full_keys
    # 条件路径参数很少（真实配置下 8,480 / 3,147,618 ≈ 0.27%）
    legacy_condition = sum(p.numel() for p in legacy.refiner.condition_parameters())
    full_condition = sum(p.numel() for p in full.refiner.condition_parameters())
    assert legacy_condition == 2 * 8 * 4
    assert full_condition > legacy_condition
    assert full_condition < 0.1 * sum(p.numel() for p in full.parameters())


def test_full_condition_injection_receives_gradient_and_uses_condition() -> None:
    model = make_model("full")
    with torch.no_grad():
        # residual_head 与条件路径都是零初始化，先打破零初始化再检查两者是否真的接上
        model.refiner.residual_head.weight.normal_(0.0, 0.1)
        model.refiner.residual_head.bias.normal_()
        for parameter in model.refiner.condition_parameters():
            parameter.normal_(0.0, 0.1)
    inputs = torch.randn(2, 3, 17, 21)
    conditioned = model(inputs, use_condition=True)
    with torch.no_grad():
        unconditioned = model(inputs, use_condition=False)
    assert not torch.allclose(conditioned, unconditioned)
    conditioned.square().mean().backward()
    for parameter in model.refiner.condition_parameters():
        assert parameter.grad is not None
        assert parameter.grad.abs().sum() > 0


def test_condition_injection_rejects_unknown_mode() -> None:
    try:
        make_model("graph")
    except ValueError as error:
        assert "unsupported condition_injection" in str(error)
    else:
        raise AssertionError("unknown injection mode should be rejected")


def test_forward_and_backward_on_padded_overlap_grid() -> None:
    model = make_model()
    inputs = torch.randn(1, 3, 17, 21, requires_grad=True)
    output = model(inputs)
    assert output.shape == (1, 1, 17, 21)
    output.square().mean().backward()
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()


def test_ic_thermbench_fixed_split_sizes() -> None:
    assert len(split_indices(15_000, "level2", "train")) == 10_800
    assert len(split_indices(15_000, "level2", "val")) == 1_200
    assert len(split_indices(15_000, "level2", "test")) == 3_000
    assert len(split_indices(5_000, "level5", "test")) == 5_000


def test_s5_cannot_be_used_as_standard_training_data() -> None:
    try:
        split_indices(5_000, "level5", "train")
    except ValueError as error:
        assert "held-out" in str(error)
    else:
        raise AssertionError("S5 training split should be rejected")


def test_hdf5_mat_loader_transposes_axes_and_normalizes(tmp_path) -> None:
    input_data = np.zeros((5, 3, 1, 4, 4), dtype=np.float32)
    output_data = np.zeros((5, 1, 4, 4), dtype=np.float32)
    for sample in range(5):
        for channel in range(3):
            for x in range(4):
                for y in range(4):
                    input_data[sample, channel, 0, x, y] = (
                        sample * 1000 + channel * 100 + x * 10 + y
                    )
                    output_data[sample, 0, x, y] = 300 + sample + x + y
    with h5py.File(tmp_path / "input.mat", "w") as file:
        file.create_dataset("data", data=input_data)
    with h5py.File(tmp_path / "output.mat", "w") as file:
        file.create_dataset("data", data=output_data)

    standardizer = compute_standardizer(tmp_path, "level2", chunk_size=2)
    dataset = MatThermalDataset(tmp_path, "level2", "train", standardizer)
    inputs, target = dataset[0]
    assert inputs.shape == (3, 4, 4)
    assert target.shape == (4, 4)
    expected_raw = input_data[0, 2, 0, 2, 3]
    expected_normalized = (
        expected_raw - standardizer.input_mean[2]
    ) / standardizer.input_std[2]
    torch.testing.assert_close(inputs[2, 3, 2], expected_normalized)
