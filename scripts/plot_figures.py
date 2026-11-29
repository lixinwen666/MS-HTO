#!/usr/bin/env python3
"""把 `outputs/` 下的指标与逐样本产物画成报告用图（只依赖 numpy + matplotlib）。

每张图对应 `docs/` 里的一条已经写死的结论，默认输出到 ``docs/figures/``：

    fig1_field_triptych.png   最差测试样本的 输入/真值/预测/误差 四联图（定性）
    fig2_error_spectrum.png   径向误差功率谱（S2 vs S4），标注 k<=1 与 k>=13 占比
    fig3_training_curves.png  三阶段验证 RMSE 曲线（可多 run 叠加）
    fig4_p0prime.png          P0' 2x2 测试 MAE + 条件 oracle16 参考线
    fig5_s5_loco.png          S5 LOCO 逐 fold MAE 与 raw/debiased/centered 三档
    fig6_regimes.png          插值 / 盲基线 / 零样本 / LOCO 四种口径对比（对数轴）

图上文字统一用英文：服务器上通常没有中文字体（DejaVu 无 CJK 字形，中文会变成方块），
中文说明放在文档与 PPT 的图注里。

用法::

    python3 scripts/plot_figures.py --all
    python3 scripts/plot_figures.py --fig fig4 --fig fig6 --out /tmp/figs

数据缺失时不会静默出空图：该图报错并计入退出码，其余图照常生成。
``eval_samples.npz`` / ``summary.json`` 等中间产物在 ``.gitignore`` 里，
所以 fig1/fig2/fig5 只能在跑过评估的机器上复现（见 README「结果图表」）。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = PROJECT_ROOT / "outputs"
DEFAULT_OUT = PROJECT_ROOT / "docs" / "figures"

# 复用误差分解脚本里的径向分档，保证图和 `docs/s2_model_diagnostics.md` 的数字同源。
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from error_decomposition import radial_power  # noqa: E402

STAGE_LABEL = {"global": "1 global", "local_pretrain": "2 refiner", "conditional": "3 cond-tune"}

BLUE, RED, GREY, GREEN, ORANGE = "#1f77b4", "#d62728", "#7f7f7f", "#2ca02c", "#ff7f0e"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def _json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path.relative_to(PROJECT_ROOT)}")
    with path.open() as handle:
        return json.load(handle)


def _test_mae(run: str) -> float:
    """`outputs/<run>/test_metrics.json` 的测试集 MAE（K）。"""
    return float(_json(OUTPUTS / run / "test_metrics.json")["metrics"]["mae_K"])


def _samples(run: str) -> dict[str, np.ndarray]:
    """`outputs/<run>/eval_report/eval_samples.npz`（`scripts/eval_report.py` 写的逐样本产物）。"""
    path = OUTPUTS / run / "eval_report" / "eval_samples.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"缺少 {path.relative_to(PROJECT_ROOT)}（先跑 scripts/eval_report.py 生成逐样本产物）"
        )
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def _save(fig: plt.Figure, out: Path, name: str) -> str:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def _history(run: str) -> tuple[list[int], list[float], list[tuple[int, int, str]]]:
    """读 `history.csv`，把逐阶段重新计数的 epoch 拼成累计 epoch。

    返回 ``(累计 epoch, val RMSE, [(起始 epoch, 长度, stage)])``，阶段起点用来画分隔线。
    """
    path = OUTPUTS / run / "history.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path.relative_to(PROJECT_ROOT)}")
    stages: list[tuple[str, list[tuple[int, float]]]] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            stage = row["stage"]
            if not stages or stages[-1][0] != stage:
                stages.append((stage, []))
            stages[-1][1].append((int(row["epoch"]), float(row["val_rmse_K"])))
    xs: list[int] = []
    ys: list[float] = []
    spans: list[tuple[int, int, str]] = []
    offset = 0
    for stage, rows in stages:
        spans.append((offset, len(rows), stage))
        xs.extend(offset + epoch for epoch, _ in rows)
        ys.extend(value for _, value in rows)
        offset += len(rows)
    return xs, ys, spans


def fig1_field_triptych(out: Path) -> str:
    """最差样本的四联图：输入功率 / 真值 / 预测 / 误差，看误差的空间形态。"""
    data = _samples("level2_full30")
    target = data["target"].astype(np.float64)
    prediction = data["prediction"].astype(np.float64)
    power = data["power"].astype(np.float64)
    error = prediction - target
    per_sample = np.abs(error).mean(axis=(1, 2))
    index = int(np.argmax(per_sample))
    sample_id = int(data["index"][index]) if "index" in data else index

    truth, pred, err = target[index], prediction[index], error[index]
    low = float(min(truth.min(), pred.min()))
    high = float(max(truth.max(), pred.max()))
    peak = float(np.abs(err).max())
    panels = [
        (power[index, 0], "input ch0: power", "viridis", None, None),
        (truth, "ground truth T (K)", "magma", low, high),
        (pred, "prediction (K)", "magma", low, high),
        (err, "error pred - true (K)", "coolwarm", -peak, peak),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4), constrained_layout=True)
    for ax, (field, title, cmap, vmin, vmax) in zip(axes, panels):
        image = ax.imshow(field, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(
        f"S2 full-budget model, worst of {target.shape[0]} evaluated samples "
        f"(id={sample_id}): MAE {per_sample[index]:.3f} K, max |error| {peak:.2f} K",
        fontsize=10,
    )
    return _save(fig, out, "fig1_field_triptych.png")


def fig2_error_spectrum(out: Path) -> str:
    """径向误差功率谱：误差几乎全落在 k<=1，k>=13 只占几个百分点。"""
    runs = [("S2 (3 ch)", "level2_full30", BLUE), ("S4 (7 ch)", "level4_full30", RED)]
    fig, ax = plt.subplots(figsize=(6.8, 4.0), constrained_layout=True)
    top = blended_transform_factory(ax.transData, ax.transAxes)
    for label, run, color in runs:
        data = _samples(run)
        error = data["prediction"].astype(np.float64) - data["target"].astype(np.float64)
        spectrum = radial_power(error - error.mean(axis=(1, 2), keepdims=True))
        share = spectrum / spectrum.sum()
        k = np.arange(share.size)
        low = share[1:2].sum() * 100
        mid = share[2:5].sum() * 100
        high = share[13:].sum() * 100
        ax.plot(
            k[1:],
            share[1:],
            color=color,
            marker="o",
            markersize=2.2,
            linewidth=1.4,
            label=f"{label}: k<=1 {low:.1f}%, k=2-4 {mid:.1f}%, k>=13 {high:.1f}%",
        )
    ax.axvspan(0.5, 1.5, color=GREY, alpha=0.15, zorder=0)
    ax.axvline(13, color=GREY, linestyle="--", linewidth=1)
    ax.text(1.0, 0.9, "k<=1", ha="center", va="top", color="0.3", transform=top)
    ax.text(13.5, 0.72, "k>=13", ha="left", va="top", color="0.3", transform=top)
    ax.set_yscale("log")
    ax.set_xlim(0, 32)
    ax.set_xlabel("radial frequency k (cycles per 64-pixel field)")
    ax.set_ylabel("share of error power")
    ax.set_title("error power spectrum: the error lives at k<=1")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, out, "fig2_error_spectrum.png")


def fig3_training_curves(out: Path) -> str:
    """三阶段验证曲线：Parent 阶段决定下限，两个 Child 阶段的边际收益很小。"""
    runs = [
        ("S2 30/30/20, parent 32/48/12", "level2_full30", BLUE, "-"),
        ("S2 30/30/20 + cosine", "level2_full30_cosine", GREEN, "--"),
        ("S4 30/30/20, parent 32/48/12", "level4_full30", RED, "-"),
        ("S2 2/2/2, parent 16/32/6", "level2", GREY, ":"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    top = blended_transform_factory(ax.transData, ax.transAxes)
    spans: list[tuple[int, int, str]] = []
    for label, run, color, style in runs:
        xs, ys, run_spans = _history(run)
        ax.plot(xs, ys, color=color, linestyle=style, linewidth=1.5, label=label)
        if run == "level2_full30":
            spans = run_spans
    for offset, length, stage in spans:
        if offset:
            ax.axvline(offset, color=GREY, linewidth=0.8, alpha=0.6)
        ax.text(
            offset + length / 2,
            0.98,
            STAGE_LABEL.get(stage, stage),
            ha="center",
            va="top",
            color="0.35",
            fontsize=8,
            transform=top,
        )
    ax.set_ylim(bottom=0)
    ax.set_xlabel("cumulative epoch")
    ax.set_ylabel("validation RMSE (K)")
    ax.set_title("three-stage training: stage 1 sets the floor")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
    return _save(fig, out, "fig3_training_curves.png")


def fig4_p0prime(out: Path) -> str:
    """P0' 2x2：全尺度条件注入在 S2/S4 都赢 -5%，但只有 S2 越过 oracle16 天花板。"""
    entries = [
        ("S2\nbottleneck", "level2_parentbig_full", "#9ecae1"),
        ("S2\nfull", "level2_parentbig_fullinj", BLUE),
        ("S4\nbottleneck", "level4_parentbig_full", "#fcae91"),
        ("S4\nfull", "level4_parentbig_fullinj", RED),
    ]
    maes = [_test_mae(run) for _, run, _ in entries]
    oracles = [float(_json(OUTPUTS / run / "oracle_test.json")["oracle16"]["mae_K"]) for _, run, _ in entries]
    xs = np.arange(len(entries))
    fig, ax = plt.subplots(figsize=(6.6, 4.2), constrained_layout=True)
    ax.bar(xs, maes, width=0.6, color=[color for _, _, color in entries], edgecolor="white")
    for x, mae, oracle in zip(xs, maes, oracles):
        ax.hlines(oracle, x - 0.42, x + 0.42, color="0.15", linestyle="--", linewidth=1.2)
        ax.text(x, max(mae, oracle) + 0.03, f"{mae:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(maes + oracles) * 1.25)
    ax.set_xticks(xs)
    ax.set_xticklabels([label for label, _, _ in entries])
    ax.set_ylabel("test MAE (K)")
    ax.set_title("P0': full-scale condition injection vs bottleneck")
    ax.text(
        0.5,
        0.94,
        f"S2 beats oracle16 by {oracles[1] - maes[1]:.3f} K; "
        f"S4 is still {maes[3] - oracles[3]:.3f} K above it",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8,
        color="0.3",
    )
    handles = [
        Line2D([], [], color="0.15", linestyle="--", label="oracle16 ceiling"),
        Line2D([], [], color="none", label=f"full vs bottleneck: S2 {(maes[1] / maes[0] - 1) * 100:+.1f}%, "
                                           f"S4 {(maes[3] / maes[2] - 1) * 100:+.1f}%"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    return _save(fig, out, "fig4_p0prime.png")


def fig5_s5_loco(out: Path) -> str:
    """S5 LOCO：逐 fold 原始误差 + bias/shape 分解，说明误差主体是温区偏移。"""
    diag = _json(OUTPUTS / "s5_bias_diagnostic.json")
    order = [
        ("K=200", "level5_few_shot_loco"),
        ("K=50", "level5_few_shot_loco_k50"),
        ("cosine", "level5_few_shot_loco_cosine"),
        ("S4 warm start", "level5_few_shot_loco_s4init"),
        ("fixed norm", "level5_few_shot_loco_fixednorm"),
    ]
    runs = [(label, diag[key]) for label, key in order if key in diag]
    if not runs:
        raise FileNotFoundError("outputs/s5_bias_diagnostic.json 里没有可画的 LOCO 运行")
    blind = float(
        _json(OUTPUTS / "level5_few_shot_loco" / "summary.json")["aggregate"]["blind_sample_mean"]["mae_K_mean"]
    )

    labels = [label for label, _ in runs]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.6, 4.2), constrained_layout=True)
    rng = np.random.default_rng(0)
    top = 0.0
    for i, (_, rows) in enumerate(runs):
        values = [float(row["raw_mae_K"]) for row in rows]
        mean = float(np.mean(values))
        top = max(top, max(values))
        ax0.bar(i, mean, width=0.62, color=BLUE if i == 0 else "#9ecae1", edgecolor="white")
        ax0.scatter(i + rng.uniform(-0.16, 0.16, len(values)), values, s=16, color="0.15", zorder=3)
        ax0.text(i, mean + 0.7, f"{mean:.1f}", ha="center", fontsize=8)
    ax0.axhline(blind, color=GREEN, linestyle="--", linewidth=1.2)
    ax0.legend(
        handles=[Line2D([], [], color=GREEN, linestyle="--", label=f"blind baseline {blind:.2f} K")],
        loc="upper right",
        fontsize=8,
    )

    parts = [
        ("raw_mae_K", "raw", "#bdbdbd"),
        ("debiased_mae_K", "de-biased (offset removed)", "#fdae6b"),
        ("centered_mae_K", "centered (shape only)", "#3182bd"),
    ]
    width = 0.26
    for i, (_, rows) in enumerate(runs):
        for j, (key, name, color) in enumerate(parts):
            mean = float(np.mean([float(row[key]) for row in rows]))
            ax1.bar(
                i + (j - 1) * width,
                mean,
                width=width,
                color=color,
                edgecolor="white",
                label=name if i == 0 else None,
            )
            ax1.text(i + (j - 1) * width, mean + 0.6, f"{mean:.1f}", ha="center", fontsize=7)

    for ax in (ax0, ax1):
        ax.set_xticks(range(len(runs)))
        ax.set_xticklabels(labels, rotation=15, ha="right")
    ax0.set_ylim(0, top * 1.12)
    ax1.set_ylim(0, top * 1.12)
    ax0.set_ylabel("MAE (K)")
    ax0.set_title("raw MAE per fold (bar = mean, dots = folds)")
    ax1.set_title("mean over folds: bias vs shape")
    ax1.legend(loc="upper right", fontsize=8)
    return _save(fig, out, "fig5_s5_loco.png")


def fig6_regimes(out: Path) -> str:
    """四种口径的误差量级：同 case 插值 < 盲基线 << 零样本 < 跨 case LOCO。"""
    zero = _json(OUTPUTS / "s5_zeroshot_baseline.json")["mean"]
    diag = _json(OUTPUTS / "s5_bias_diagnostic.json")
    loco = {key: float(np.mean([float(row["raw_mae_K"]) for row in rows])) for key, rows in diag.items()}
    entries = [
        ("S2 interp\n(same case)", _test_mae("level2_parentbig_fullinj"), BLUE),
        ("S3 interp\n(same case)", _test_mae("level3_full30"), "#6baed6"),
        ("S4 interp\n(same case)", _test_mae("level4_parentbig_fullinj"), "#2171b5"),
        ("blind\n(sample mean)", float(zero["blind_mae_K"]), GREEN),
        ("S4 -> S5\nzero-shot", float(zero["zero_shot_mae_K"]), ORANGE),
    ]
    if loco:
        entries.append(("S5 LOCO\nbest run", min(loco.values()), RED))
        if "level5_few_shot_loco" in loco:
            entries.append(("S5 LOCO\nK=200", loco["level5_few_shot_loco"], "#a50f15"))

    fig, ax = plt.subplots(figsize=(8.0, 4.2), constrained_layout=True)
    xs = np.arange(len(entries))
    ax.bar(xs, [value for _, value, _ in entries], width=0.62, color=[color for _, _, color in entries])
    for x, (_, value, _) in zip(xs, entries):
        ax.text(x, value * 1.08, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    if loco:
        low, high = min(loco.values()), max(loco.values())
        ax.axhspan(low, high, color=RED, alpha=0.08, zorder=0)
        ax.text(
            0.0,
            high * 1.35,
            f"LOCO spread {low:.1f}-{high:.1f} K = {low / float(zero['blind_mae_K']):.1f}-"
            f"{high / float(zero['blind_mae_K']):.1f}x the blind baseline",
            ha="left",
            fontsize=8,
            color=RED,
        )
    ax.set_yscale("log")
    ax.set_ylim(0.2, 90)
    ax.set_xticks(xs)
    ax.set_xticklabels([label for label, _, _ in entries])
    ax.set_ylabel("MAE (K, log scale)")
    ax.set_title("error scale by evaluation regime")
    return _save(fig, out, "fig6_regimes.png")


FIGURES = {
    "fig1": fig1_field_triptych,
    "fig2": fig2_error_spectrum,
    "fig3": fig3_training_curves,
    "fig4": fig4_p0prime,
    "fig5": fig5_s5_loco,
    "fig6": fig6_regimes,
}


def main() -> None:
    _style()
    parser = argparse.ArgumentParser(
        description="把 outputs/ 下的指标画成 docs/figures/ 里的报告用图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--fig", action="append", choices=sorted(FIGURES), help="只画指定图，可重复")
    parser.add_argument("--all", action="store_true", help="画全部 6 张（等价于不传 --fig）")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"输出目录（默认 {DEFAULT_OUT.relative_to(PROJECT_ROOT)}）",
    )
    args = parser.parse_args()

    names = sorted(FIGURES) if args.all or not args.fig else args.fig
    out = args.out.expanduser().resolve()
    failures: list[tuple[str, str]] = []
    for name in names:
        try:
            path = Path(FIGURES[name](out))
        except FileNotFoundError as error:
            failures.append((name, str(error)))
            print(f"[跳过] {name}: {error}")
            continue
        print(f"[完成] {name}: {path}（{path.stat().st_size / 1024:.0f} KiB）")
    if failures:
        print(
            f"\n{len(failures)}/{len(names)} 张图缺少数据；缺的都是 .gitignore 里的中间产物，"
            "需要先按 README 跑对应的评估/汇总脚本。",
            file=sys.stderr,
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
