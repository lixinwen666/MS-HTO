#!/usr/bin/env python3
"""把若干 S5 leave-one-case-out few-shot 运行汇总成 markdown 表格。

``ms-hto few-shot`` 每次运行都会写出 ``summary.json``（含 ``per_fold`` 与
``aggregate``）和 ``run_config.json``。本脚本把它们并排打印出来，便于在报告
里直接粘贴，也便于对比不同 K / lr_scheduler / warm start 配置。

用法示例：

    python3 scripts/few_shot_report.py \\
        outputs/level5_few_shot_loco \\
        outputs/level5_few_shot_loco_s4init \\
        --output docs/s5_few_shot_table.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    summary_path = run_dir / "summary.json"
    config_path = run_dir / "run_config.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"{summary_path} not found; run ms-hto few-shot first")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else {}
    )
    return summary, config


def _label(run_dir: Path, config: dict[str, Any]) -> str:
    settings = config.get("settings", {})
    support = settings.get("support_per_case")
    k = "all" if support is None else str(support)
    parts = [run_dir.name, f"K={k}", f"lr={settings.get('lr_scheduler', '?')}"]
    init_from = config.get("init_from")
    parts.append("init=S4" if init_from else "init=scratch")
    return " / ".join(parts)


def _fold_table(name: str, summary: dict[str, Any]) -> list[str]:
    lines = [
        f"#### {name}",
        "",
        "| fold | full MAE | full RMSE | parent MAE | blind MAE | gain vs parent |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for case, metrics in summary["per_fold"].items():
        lines.append(
            "| {case} | {mae:.4f} | {rmse:.4f} | {parent:.4f} | {blind:.4f} | {gain:+.1f}% |".format(
                case=case,
                mae=metrics["full"]["mae_K"],
                rmse=metrics["full"]["rmse_K"],
                parent=metrics["parent"]["mae_K"],
                blind=metrics["blind_sample_mean"]["mae_K"],
                gain=metrics["gain_vs_parent_pct"]["mae"],
            )
        )
    aggregate = summary["aggregate"]
    lines.append(
        "| **mean** | **{mae:.4f}** | **{rmse:.4f}** | {parent:.4f} | {blind:.4f} | |".format(
            mae=aggregate["full"]["mae_K_mean"],
            rmse=aggregate["full"]["rmse_K_mean"],
            parent=aggregate["parent"]["mae_K_mean"],
            blind=aggregate["blind_sample_mean"]["mae_K_mean"],
        )
    )
    lines.append(
        "| median | {mae:.4f} | {rmse:.4f} | {parent:.4f} | {blind:.4f} | |".format(
            mae=aggregate["full"]["mae_K_median"],
            rmse=aggregate["full"]["rmse_K_median"],
            parent=aggregate["parent"]["mae_K_median"],
            blind=aggregate["blind_sample_mean"]["mae_K_median"],
        )
    )
    lines.append("")
    return lines


def _config_table(rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = [
        "| 运行 | folds | full MAE | full RMSE | parent MAE | blind MAE | full/blind |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, summary in rows:
        aggregate = summary["aggregate"]
        full_mae = aggregate["full"]["mae_K_mean"]
        blind_mae = aggregate["blind_sample_mean"]["mae_K_mean"]
        lines.append(
            "| {name} | {folds} | {mae:.4f} | {rmse:.4f} | {parent:.4f} | {blind:.4f} | {ratio:.2f}× |".format(
                name=name,
                folds=len(summary["folds"]),
                mae=full_mae,
                rmse=aggregate["full"]["rmse_K_mean"],
                parent=aggregate["parent"]["mae_K_mean"],
                blind=blind_mae,
                ratio=blind_mae / full_mae if full_mae else float("nan"),
            )
        )
    lines.append("")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="汇总 S5 few-shot 运行结果")
    parser.add_argument("runs", nargs="+", help="ms-hto few-shot 的输出目录")
    parser.add_argument("--output", help="把 markdown 写入该文件（默认只打印）")
    args = parser.parse_args()

    rows: list[tuple[str, dict[str, Any]]] = []
    lines: list[str] = []
    for run in args.runs:
        run_dir = Path(run).expanduser().resolve()
        summary, config = _load(run_dir)
        rows.append((_label(run_dir, config), summary))

    lines = _config_table(rows)
    for name, summary in rows:
        lines.extend(_fold_table(name, summary))
    text = "\n".join(lines)
    print(text)
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
        print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
