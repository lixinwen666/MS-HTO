# P0' 结果（2026-11-26，全部完成）

## 一句话
全尺度条件注入（`full`）在满量 30/30/20 上稳定赢历史 `bottleneck` 口径 **−5.2%（S2）/ −5.3%（S4）MAE**，
代价只有 **+8,224 参数（+0.26%）**；默认预设已切到 `full`。

## 2×2 结果（四张卡并行，`coarse 32 / width 48 / modes 12`，seed 42，全部 30/30/20）

| level | 注入口径 | Parent 测试 MAE | ② best val | ③ best val | ③ 相对 ② | 测试 MAE | 测试 RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S2 | `bottleneck` | 0.5387 | 0.8195 | 0.8193 | −0.02% | 0.4142 | 0.6983 |
| S2 | `full` | 0.4969 | 0.8017 | 0.7767 | −3.1% | **0.3927（−5.2%）** | **0.6642** |
| S4 | `bottleneck` | 1.4597 | 1.8755 | 1.8570 | −1.0% | 1.3002 | 1.8081 |
| S4 | `full` | 1.4511 | 1.8289 | 1.7511 | −4.3% | **1.2314（−5.3%）** | **1.7100** |

## 条件 oracle（同 checkpoint，`--split test`）

| level / 口径 | Parent | 完整模型 | `oracle16` | `oracle32` |
| --- | --- | --- | --- | --- |
| S2 `bottleneck` | 0.5387 | 0.4142 | 0.4112 | 0.2139 |
| S2 `full` | 0.4969 | **0.3927** | 0.4288 | 0.2061 |
| S4 `bottleneck` | 1.4597 | 1.3002 | 0.6545 | 0.5121 |
| S4 `full` | 1.4511 | **1.2314** | 0.5369 | 0.4723 |

- S2 的 `full` 完整模型（0.3927）**低于自己的 `oracle16`（0.4288）** → 16×16 不再是上限。
- S4 仍是 `oracle16` 的 2.3×，bias RMS 1.06 K、`r(bias_Parent, bias_Full)=0.97` → 下一步是 Parent 的准确度。

## 相对旧满量基线的累计收益
- S2：0.5896 → 0.4142（Parent 扩容 + 跑满预算，−29.7%）→ 0.3927（全尺度注入，累计 **−33.4%**）
- S4：1.3467 → 1.3002（−3.5%）→ 1.2314（累计 **−8.6%**）

## 代码 / 文档 / 测试改动
- `src/ms_hto/models/refiner.py`：`ConditionInjection`（FiLM + 零初始化全局上下文），三尺度注入；
  docstring 补了「条件准确度是瓶颈，不是带宽」的引证。
- `configs/ic_thermbench_s2.json`：`condition_injection` → `"full"`（CLI / `MSHTO` 默认仍是
  `bottleneck`，旧 checkpoint 原位加载）。
- `tests/test_training.py`：新增 `test_default_config_selects_full_condition_injection`。
- `tests/test_diagnostics_scripts.py`（上一轮新增）：两个诊断脚本的 smoke 测试。
- `README.md`、`docs/s2_model_diagnostics.md`（§0/§4/§7/§9/§11）、
  `docs/s2_experiment_report.md`（§11.10 收尾 + 新增 §11.11）：写入上面的数字与结论。
- `pytest -q`：**49 passed**。

## 复现
```bash
# 训练（2×2，每卡一个）
CUDA_VISIBLE_DEVICES=0 .venv/bin/ms-hto train --data-root train_data/s4 --scope level4 \
  --output outputs/level4_parentbig_full --coarse-size 32 --width 48 --fno-modes 12 \
  --condition-injection bottleneck --epochs-global 30 --epochs-local-pretrain 30 --epochs-conditional 20
# 评估 + oracle
.venv/bin/ms-hto evaluate --checkpoint outputs/level4_parentbig_full/best_ms_hto.pt \
  --data-root train_data/s4 --scope level4 --split test \
  --output outputs/level4_parentbig_full/test_metrics.json
.venv/bin/python scripts/condition_oracle.py \
  --checkpoint outputs/level4_parentbig_full/best_ms_hto.pt \
  --data-root train_data/s4 --scope level4 --json outputs/level4_parentbig_full/oracle_test.json
# 汇总（临时脚本）
.venv/bin/python /tmp/ab_table.py
```

