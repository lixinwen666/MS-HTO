import json

import torch

from ms_hto.cli import (
    DEFAULT_CONFIG,
    GNO_CONFIG,
    PROJECT_ROOT,
    _default_data_root,
    _default_output_dir,
    build_parser,
)
from ms_hto.data.ic_thermbench import ICStandardizer
from ms_hto.models.gno import GraphKernelRefiner
from ms_hto.models.ms_hto import MSHTO
from ms_hto.training import (
    _make_optimizer,
    is_parent_only_state,
    load_checkpoint,
    model_config,
    parse_lr_schedulers,
)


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


def standardizer() -> ICStandardizer:
    return ICStandardizer([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 300.0, 10.0)


def save_checkpoint(tmp_path, model: MSHTO, state, stage: str):
    path = tmp_path / f"best_{stage}.pt"
    torch.save(
        {
            "stage": stage,
            "model_config": model_config(model),
            "model_state": state,
            "standardizer": standardizer().to_dict(),
            "epoch": 3,
            "validation": {"rmse_K": 1.5, "mae_K": 1.1},
        },
        path,
    )
    return path


def test_is_parent_only_state_detects_prefix_less_state_dict() -> None:
    model = make_model()
    # best_global.pt 存的是 model.parent.state_dict()，键没有 parent./refiner. 前缀
    assert is_parent_only_state(model.parent.state_dict())
    assert not is_parent_only_state(model.state_dict())
    assert not is_parent_only_state({})


def test_load_checkpoint_accepts_parent_only_global_checkpoint(tmp_path) -> None:
    model = make_model()
    state = {name: value.clone() for name, value in model.parent.state_dict().items()}
    path = save_checkpoint(tmp_path, model, state, "global")

    loaded, loaded_standardizer, checkpoint = load_checkpoint(
        path, torch.device("cpu")
    )

    assert checkpoint["stage"] == "global"
    assert checkpoint["epoch"] == 3
    assert loaded_standardizer.target_mean == 300.0
    for name, value in loaded.parent.state_dict().items():
        torch.testing.assert_close(value, state[name])


def test_load_checkpoint_accepts_full_model_checkpoint(tmp_path) -> None:
    model = make_model()
    state = {name: value.clone() for name, value in model.state_dict().items()}
    path = save_checkpoint(tmp_path, model, state, "local_pretrain")

    loaded, _, _ = load_checkpoint(path, torch.device("cpu"))

    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, state[name])


def test_full_condition_injection_survives_checkpoint_round_trip(tmp_path) -> None:
    model = MSHTO(
        in_channels=3,
        coarse_size=8,
        patch_size=8,
        patch_overlap=4,
        width=8,
        fno_modes=3,
        unet_base_channels=8,
        patch_batch_size=8,
        condition_injection="full",
    )
    state = {name: value.clone() for name, value in model.state_dict().items()}
    path = save_checkpoint(tmp_path, model, state, "conditional")

    loaded, _, checkpoint = load_checkpoint(path, torch.device("cpu"))

    assert checkpoint["model_config"]["condition_injection"] == "full"
    assert loaded.refiner.condition_injection == "full"
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, state[name])


def test_legacy_bottleneck_checkpoint_still_loads(tmp_path) -> None:
    """老 checkpoint 的 model_config 没有 condition_injection，默认回到 bottleneck。"""
    model = make_model()
    checkpoint = {
        "stage": "conditional",
        "model_config": {
            key: value
            for key, value in model_config(model).items()
            if key != "condition_injection"
        },
        "model_state": {name: value.clone() for name, value in model.state_dict().items()},
        "standardizer": standardizer().to_dict(),
        "epoch": 20,
        "validation": {"rmse_K": 0.9816, "mae_K": 0.5896},
    }
    path = tmp_path / "legacy.pt"
    torch.save(checkpoint, path)

    loaded, _, _ = load_checkpoint(path, torch.device("cpu"))

    assert loaded.refiner.condition_injection == "bottleneck"


def test_load_checkpoint_rejects_invalid_file(tmp_path) -> None:
    path = tmp_path / "not_a_checkpoint.pt"
    torch.save({"model_state": {}}, path)
    try:
        load_checkpoint(path, torch.device("cpu"))
    except ValueError as error:
        assert "not a valid MS-HTO checkpoint" in str(error)
    else:
        raise AssertionError("invalid checkpoint should be rejected")


def test_lr_scheduler_none_keeps_learning_rate_fixed() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer, scheduler = _make_optimizer(
        [parameter],
        learning_rate=1e-3,
        weight_decay=0.0,
        scheduler_name="none",
        total_steps=10,
    )
    assert scheduler is None
    for _ in range(10):
        optimizer.step()
    assert optimizer.param_groups[0]["lr"] == 1e-3


def test_lr_scheduler_cosine_decays_to_minimum() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer, scheduler = _make_optimizer(
        [parameter],
        learning_rate=1e-3,
        weight_decay=0.0,
        scheduler_name="cosine",
        total_steps=10,
    )
    assert scheduler is not None
    for _ in range(10):
        optimizer.step()
        scheduler.step()
    # eta_min = learning_rate * 0.05
    assert optimizer.param_groups[0]["lr"] < 1e-3 * 0.1


def test_lr_scheduler_rejects_unknown_name() -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    try:
        _make_optimizer(
            [parameter],
            learning_rate=1e-3,
            weight_decay=0.0,
            scheduler_name="step",
            total_steps=10,
        )
    except ValueError as error:
        assert "unsupported lr scheduler" in str(error)
    else:
        raise AssertionError("unknown scheduler should be rejected")


def test_cli_train_accepts_lr_scheduler_flag() -> None:
    args = build_parser().parse_args(["train", "--lr-scheduler", "cosine"])
    assert args.lr_scheduler == "cosine"
    assert build_parser().parse_args(["train"]).lr_scheduler is None


def test_parse_lr_schedulers_broadcasts_single_name() -> None:
    assert parse_lr_schedulers("cosine") == ("cosine", "cosine", "cosine")
    assert parse_lr_schedulers("none") == ("none", "none", "none")


def test_parse_lr_schedulers_accepts_per_stage_names() -> None:
    assert parse_lr_schedulers("none,none,cosine") == ("none", "none", "cosine")
    # 允许空格，便于写 JSON/命令行
    assert parse_lr_schedulers("none, none ,cosine") == ("none", "none", "cosine")


def test_parse_lr_schedulers_rejects_bad_arity_or_name() -> None:
    for value in ("none,cosine", "none,none,cosine,cosine"):
        try:
            parse_lr_schedulers(value)
        except ValueError as error:
            assert "1 or 3 stages" in str(error)
        else:
            raise AssertionError(f"arity of {value!r} should be rejected")
    try:
        parse_lr_schedulers("none,none,step")
    except ValueError as error:
        assert "unsupported lr scheduler" in str(error)
    else:
        raise AssertionError("unknown per-stage scheduler should be rejected")


def test_cli_train_accepts_per_stage_scheduler_flag() -> None:
    args = build_parser().parse_args(["train", "--lr-scheduler", "none,none,cosine"])
    assert parse_lr_schedulers(args.lr_scheduler) == ("none", "none", "cosine")


def test_cli_train_accepts_condition_injection_flag() -> None:
    parser = build_parser()
    assert parser.parse_args(["train"]).condition_injection is None
    assert parser.parse_args(["train", "--condition-injection", "full"]).condition_injection == (
        "full"
    )
    assert parser.parse_args(
        ["few-shot", "--condition-injection", "full"]
    ).condition_injection == "full"
    try:
        parser.parse_args(["train", "--condition-injection", "graph"])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("unknown injection mode should be rejected by the CLI")


def test_default_config_selects_full_condition_injection() -> None:
    """P0' 的 A/B 结论：全尺度注入在 S2/S4 上各好约 5%，默认预设切到 full。

    CLI / 模型构造的默认值仍是 ``bottleneck``：这样 2026-11-26 之前产出的 checkpoint
    （``model_config`` 里没有该字段或写着 bottleneck）仍按原样加载与复现。
    """

    config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert config["condition_injection"] == "full"
    assert build_parser().parse_args(["train"]).condition_injection is None
    assert make_model().refiner.condition_injection == "bottleneck"


def test_gno_checkpoint_survives_round_trip(tmp_path) -> None:
    """``evaluate`` 只用 checkpoint 里的 ``model_config`` 重建模型，GNO 必须能原样重建。"""
    model = MSHTO(
        in_channels=3,
        coarse_size=8,
        patch_size=8,
        patch_overlap=4,
        width=8,
        fno_modes=3,
        unet_base_channels=8,
        patch_batch_size=8,
        condition_injection="full",
        refiner_arch="gno",
        gno_layers=2,
        gno_radius=2,
    )
    state = {name: value.clone() for name, value in model.state_dict().items()}
    path = save_checkpoint(tmp_path, model, state, "conditional")

    loaded, _, checkpoint = load_checkpoint(path, torch.device("cpu"))

    assert checkpoint["model_config"]["refiner_arch"] == "gno"
    assert checkpoint["model_config"]["gno_layers"] == 2
    assert checkpoint["model_config"]["gno_radius"] == 2
    assert isinstance(loaded.refiner, GraphKernelRefiner)
    assert loaded.refiner.radius == 2
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, state[name])


def test_cli_train_accepts_refiner_arch_flags() -> None:
    parser = build_parser()
    assert parser.parse_args(["train"]).refiner_arch is None
    assert parser.parse_args(["train"]).gno_layers is None
    assert parser.parse_args(["train"]).gno_radius is None
    args = parser.parse_args(
        ["train", "--refiner-arch", "gno", "--gno-layers", "4", "--gno-radius", "1"]
    )
    assert (args.refiner_arch, args.gno_layers, args.gno_radius) == ("gno", 4, 1)
    assert parser.parse_args(["few-shot", "--refiner-arch", "gno"]).refiner_arch == "gno"
    assert parser.parse_args(["few-shot", "--gno-radius", "2"]).gno_radius == 2
    try:
        parser.parse_args(["train", "--refiner-arch", "transformer"])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("unknown refiner arch should be rejected by the CLI")


def test_gno_preset_config_builds_gno_child() -> None:
    """``configs/ic_thermbench_s2_gno.json`` 与 ``_train`` 的 kwargs 映射保持一致。"""
    config = json.loads(GNO_CONFIG.read_text(encoding="utf-8"))
    assert config["refiner_arch"] == "gno"
    assert config["gno_layers"] == 4
    assert config["gno_radius"] == 1
    # 与 U-Net 对照跑共用同一份数据/三阶段/优化器/seed，只换 Child
    assert config["epochs_global"] == 30
    assert config["epochs_local_pretrain"] == 30
    assert config["epochs_conditional"] == 20
    assert config["condition_injection"] == "full"
    assert config["level_branch"] is True
    assert config["seed"] == 42

    model = MSHTO(
        in_channels=3,
        coarse_size=config["coarse_size"],
        patch_size=config["patch_size"],
        patch_overlap=config["patch_overlap"],
        width=config["width"],
        fno_modes=config["fno_modes"],
        unet_base_channels=config["unet_base_channels"],
        patch_batch_size=config["patch_batch_size"],
        condition_injection=config["condition_injection"],
        level_branch=config["level_branch"],
        refiner_arch=config["refiner_arch"],
        gno_layers=config["gno_layers"],
        gno_radius=config["gno_radius"],
    )
    assert isinstance(model.refiner, GraphKernelRefiner)
    assert (model.refiner.layers, model.refiner.radius) == (4, 1)
    # 参数量与 U-Net Child（481,313）同量级，A/B 才不是「拿容量换架构」
    refiner_parameters = sum(p.numel() for p in model.refiner.parameters())
    assert 0.9 < refiner_parameters / 481_313 < 1.5


def test_cli_default_paths_are_repo_relative() -> None:
    """仓库被克隆到任何目录/任何用户下都能直接跑：默认路径不得写死绝对路径。

    历史版本把 ``/home/lixinwen/ic_therm_bench_data`` 写死在 ``--data-root`` 默认值里，
    并把输出目录写成 ``/home/lixinwen/MS-HTO/outputs/<scope>``，换机器即失效。
    """

    parser = build_parser()
    assert parser.parse_args(["train"]).data_root is None
    assert (
        parser.parse_args(["evaluate", "--checkpoint", "m.pt", "--scope", "level4"]).data_root
        is None
    )
    # 关键点：默认路径由包位置推导（PROJECT_ROOT），与当前用户名 / home 目录无关
    for scope in ("level2", "level3", "level4", "level5"):
        assert _default_data_root(scope) == PROJECT_ROOT / "train_data" / f"s{scope[-1]}"
        assert _default_output_dir(scope) == PROJECT_ROOT / "outputs" / scope
