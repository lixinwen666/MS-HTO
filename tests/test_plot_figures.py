"""`scripts/plot_figures.py` 的冒烟测试。

绘图需要 matplotlib（可选依赖 ``.[plots]``）和 `outputs/` 下的中间产物；缺任何一样就整体 skip，
这样干净克隆（中间产物被 .gitignore 排除）和没装 matplotlib 的机器都不会误报失败。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("matplotlib")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
NPZ = PROJECT_ROOT / "outputs" / "level2_full30" / "eval_report" / "eval_samples.npz"

pytestmark = pytest.mark.skipif(
    not NPZ.exists(),
    reason=f"需要本地中间产物 {NPZ.relative_to(PROJECT_ROOT)}（在 .gitignore 里，需先跑 scripts/eval_report.py）",
)


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"plot_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_registry_covers_all_six_figures() -> None:
    module = load_script("plot_figures")
    assert sorted(module.FIGURES) == ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6"]


def test_history_reindexes_stages_into_cumulative_epochs(tmp_path, monkeypatch) -> None:
    module = load_script("plot_figures")
    run = tmp_path / "run"
    run.mkdir()
    (run / "history.csv").write_text(
        "stage,epoch,train_loss,val_rmse_K,val_mae_K\n"
        "global,1,4.0,3.5,2.7\n"
        "global,2,3.0,2.5,2.0\n"
        "local_pretrain,1,2.0,2.3,1.8\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(module, "OUTPUTS", tmp_path)
    xs, ys, spans = module._history("run")
    # 第二个阶段的 epoch 从 1 重新计数，拼成累计 epoch 后必须是 1,2,3 而不是 1,2,1
    assert xs == [1, 2, 3]
    assert ys == [3.5, 2.5, 2.3]
    assert spans == [(0, 2, "global"), (2, 1, "local_pretrain")]


def test_main_writes_one_png_per_figure(tmp_path, monkeypatch) -> None:
    module = load_script("plot_figures")
    out = tmp_path / "figures"
    monkeypatch.setattr(sys, "argv", ["plot_figures.py", "--all", "--out", str(out)])
    module.main()
    for name in sorted(module.FIGURES):
        matches = list(out.glob(f"{name}_*.png"))
        assert len(matches) == 1, f"{name} 应该正好生成 1 个 PNG，实际 {matches}"
        assert matches[0].stat().st_size > 20_000, f"{name} 的 PNG 太小，可能画空图"
