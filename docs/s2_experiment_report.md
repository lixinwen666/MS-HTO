# MS-HTO × IC-ThermBench S2 实验报告

> 生成日期：2026-11-25　数据集：IC-ThermBench S2（`level2_steady`）　代码版本：本地 `MS-HTO` 仓库（无 git 元数据）
> 所有数字均来自本机实测产物：`outputs/level2/`（短程 2/2/2）、`outputs/level2_full30/`（满量 30/30/20）、
> `outputs/level2_full30_cosine/`（A/B）、`outputs/level3_short/`、`outputs/level4_short/`（跨 level 短程）、
> `outputs/level3_full30/`、`outputs/level4_full30/`（跨 level 满量）下的
> `history.csv`、`run_config.json`、`test_metrics*.json`、`eval_report/*`；
> S5（留出集）的跨 case few-shot 见独立报告 [`docs/s5_few_shot_report.md`](s5_few_shot_report.md)
> 与 `outputs/level5_few_shot_loco*/`、`outputs/s5_bias_diagnostic.json`、`outputs/s5_zeroshot_baseline.json`；
> 误差归因（频谱 / 拼接缝 / 条件 oracle / Parent 扩容 A/B）见 [`docs/s2_model_diagnostics.md`](s2_model_diagnostics.md)
> 与 `outputs/level2_short_patch32/`、`outputs/level2_parentbig/`。

## 0. 摘要

| 项目 | 结果 |
|---|---|
| 任务 | 3 通道功率图 (3×64×64) → 稳态温度场 (64×64)，单位 K |
| 数据划分 | 15000 样本 → train 10800 / val 1200 / test 3000（72% / 8% / 20%） |
| 模型 | MS-HTO = 全局 FNO Parent + 局部 Patch-UNet Refiner（带 Parent 条件），**773,506 参数** |
| 训练 | 三阶段（全局 → 局部无监督条件预训练 → 条件微调），AdamW，MSE，短程 2/2/2 epoch |
| 训练耗时 | **3 分 32 秒**（单卡 RTX 4090，10800 样本/epoch）；满量 30/30/20 实测 **49.6 分钟** |
| 验证集 | RMSE 3.4502 K → **1.6081 K**（−53.4%），MAE 2.5174 → 1.1895 K |
| 测试集（3000 样本） | **MAE 1.121 K / RMSE 1.511 K / 最大绝对误差 16.39 K** |
| 满量 30/30/20（§11.2） | val 最优 1.0802 K；测试 **MAE 0.5896 / RMSE 0.9816 K**（max 15.97 K） |
| 只给 ③ 阶段加 cosine（§11.3） | 同预算，测试 **MAE 0.5299 / RMSE 0.9000 K**（逐样本配对 79.8% 更优） |
| 跨 level 满量（§11.8） | S3（4 通道）**MAE 0.7173 / RMSE 1.0187 K**；S4（7 通道）**1.3467 / 1.8472 K**（各约 54 分钟） |
| 跨 case 留出（§11.9，S5） | leave-one-case-out 微调 **23.19–30.49 K**，零样本 15.36 K，**均差于盲基线 4.994 K** |
| 误差归因（§11.10） | 误差功率 87.7% 在 `k<=4`；条件换真值 MAE 0.590 → **0.415 K**；Parent 扩容后测试 **0.467 K（−20.8%）** |
| 相对精度 | 温度动态范围中位数 46.8 K → RMSE 约为量程的 3.2%（短程）/ **2.0%**（满量） |
| 消融收益 | Parent 单独 2.026 K → 加 Refiner 1.400 K（−30.9%）→ 加条件 1.121 K（−19.9%） |
| 最强基线对比 | 每样本空间均值 10.159 K → 本模型 1.121 K，**9.1×**（满量后 17.2×） |
| **同参数量外部基线（§11.13）** | 零分解的全图 U-Net（2.94M，单阶段 60 epoch）**反超** MS-HTO 3.15M：**MAE 0.2531 / RMSE 0.3927 K** vs 0.3858 / 0.6478（把 MS-HTO 训到 60/20/20 也只到 0.3595 / 0.6267，§11.15）；全分辨率 FNO（3.28M）0.3814 / 0.6222 略优于 MS-HTO 30/30/20、但不如其 60/20/20 |
| 热点温度精度 | 54.0% 样本误差 <1 K，83.6% <2 K，几乎无系统偏置（均值 −0.000 K） |

**一句话结论**：Pipeline 完全打通、可复现；短程 6 epoch（3.5 分钟）就在 S2 测试集拿到 1.12 K MAE，
训满 30/30/20 后降到 **0.59 K（−47%）**，且三阶段设计每一步都有明确增益；再把条件微调阶段的 lr
改成余弦退火可进一步到 **0.53 K**。6 epoch 时模型处于欠拟合区间（§5.1 判断），训满后转为轻度过拟合
（train/val ≈ 2.5×，§11.6），但 val 选点保证测试指标不劣化。

**但要如实写进结论的那一条**（§11.13）：以上「每一步都有增益」只在**框架内部**成立。
补上同参数量的零分解基线后，**一个朴素的 2.94M 全图 U-Net（单阶段 60 epoch）在所有指标上都优于
3.15M 的 MS-HTO**（MAE 0.2531 vs 0.3858 K、RMSE 0.3927 vs 0.6478 K）。
这个差距**不能**用「MS-HTO 没训够」解释：把 MS-HTO 自己加到 60/20/20（Parent 60 epoch + `none`，
最优仍在最后一轮，即仍未收敛）后也只到 **0.3595 / 0.6267 K**（MAE −6.8%、RMSE −3.3%，§11.15），
**RMSE 仍是对手的 1.60 倍**。
也就是说，Parent/Child 粗-细分解在 S2 上没有带来结构优势，它是**实现复杂度**而不是**精度来源**。

## 1. 数据集与任务

**来源**：HuggingFace `day3/IC-ThermBench-S2-S5`（通过 `hf-mirror.com` 镜像下载），
由 `scripts/fetch_dataset_hf.py --scope level2` 落盘到 `train_data/s2/level2_steady/`。

| 文件 | 大小 | 形状 | 说明 |
|---|---|---|---|
| `input.mat` | 737,282,048 B (703 MiB) | `data (15000, 3, 1, 64, 64) float32` | 3 通道功率/热源分布，取值 0–300 |
| `output.mat` | 245,762,048 B (234 MiB) | `data (15000, 1, 64, 64) float32` | 稳态温度场，302–402 K |

- 本章所有数字只针对 **S2**。S3/S4/S5 的实际形状（输入通道 4/7/7，S5 为 5000 帧、5 个 case 的留出集）见 §11.1，
  它们的输入通道数与 S2 不同，**不能直接复用 S2 的权重**。

通道特性（抽 600 帧统计）：通道 0 是**双峰/稀疏**分布（47.4% 像素恰为 0、16.7% >290，中位数仅 12），
对应 `input_std(87.84) ≫ input_mean(46.93)`；通道 1/2 是 0–55 的平滑分布（几乎无 0 值）。
这解释了为什么通道 0 是最难拟合的一路输入。

- 数据完整性：文件长度与 `N×C×1×64×64×4 + 2048` 完全一致；抽检首/中/尾各 200 帧无 NaN/Inf。
- 张量约定：`MatThermalDataset` 读取为 `[B,P,Z,X,Y] / [B,Z,X,Y]`，其中 `Z=1`（当前原型仅支持单层），
  内部转置为 `(C,H,W)` 供网络使用；`X/Y` 方向转置对统计量无影响。
- 划分策略：`split_indices` 固定顺序切分（`trainval_end=int(15000*0.8)=12000`，`train_end=int(12000*0.9)=10800`），
  **不打乱**、**无泄漏**（test 段 12000–14999 完全未参与归一化统计与训练）。
- 归一化：只用 train 段统计（`compute_standardizer(chunk_size=64)`）：
  - 输入均值 `[46.93, 22.02, 21.87]`，标准差 `[87.84, 14.33, 14.71]`
    → 通道 0 的 std 远大于均值，说明该通道稀疏/双峰（大量 0 与约 300），是 3 通道中最难学的一路。
  - 目标 `338.280 ± 19.742 K`，训练在归一化空间做 MSE，评估时反归一化回 K。

## 2. 模型结构

**MS-HTO**（`src/ms_hto/models/ms_hto.py`）：`Parent FNO` 输出粗解 → `PatchRefiner` 逐 patch 预测残差 → Hann 窗加权拼回。

| 模块 | 结构 | 参数量 |
|---|---|---|
| Parent `FNO2d` | 1×1 投影(3+2 坐标通道→32) → 4×[SpectralConv2d(32,6×6 modes) + 1×1 Conv] + GELU → 1×1(32→32)+GELU+1×1(32→1) | 300,417 |
| Refiner `PatchRefiner` | 3 级 UNet（通道 32/64/128，`GroupNorm`+`GELU`），16×16 patch 上两次 avg_pool → 4×4 bottleneck；`condition_projection`(1→128) 与 `residual_head`(32→1) **零初始化** | 473,089 |
| **合计** | | **773,506**（Parent 38.8% / Refiner 61.2%） |

关键设计点：

1. **粗-细解耦**：Parent 只在 16×16 粗网格上做谱卷积（`adaptive_avg_pool2d` 下采样），
   感受野覆盖全图，负责低频温度格局；Refiner 只看 16×16 局部 patch，负责高频细节。
2. **条件化非破坏性启动**：`condition_projection` 与 `residual_head` 零初始化，
   因此阶段 2 开始时 Refiner 输出恒为 0，模型等价于纯 Parent —— 训练不会从"随机扰动 Parent"起步。
3. **patch 拼接**：`patch_size=16`、`overlap=8`（stride 8），64×64 → **49 个 patch/帧**；
   残差用 2D Hann 窗加权、按窗权重和归一化后 `fold` 回全图，避免拼接缝。


## 3. 训练设置

三阶段串行（`src/ms_hto/training.py::train_pipeline`），全部用**归一化空间 MSE**、固定 epoch 数、按 val RMSE 选最优权重：

| 阶段 | 训什么 | 冻结 | 条件 | 损失 | epoch |
|---|---|---|---|---|---|
| ① `global` | Parent FNO | Refiner（未参与） | — | MSE(粗网格 16×16 预测, `area` 下采样真值) | 2 |
| ② `local_pretrain` | 整个 Refiner | Parent、`condition_projection` | `use_condition=False` | MSE(全图 K 归一化) | 2 |
| ③ `conditional` | 整个 Refiner | Parent | `use_condition=True` | MSE(全图 K 归一化) | 2 |

超参数（`configs/ic_thermbench_s2.json`，运行时已写入 `outputs/level2/run_config.json`）：

```json
{"coarse_size":16,"patch_size":16,"patch_overlap":8,"width":32,"fno_modes":6,
 "unet_base_channels":32,"patch_batch_size":32,"batch_size":8,
 "learning_rate":1e-3,"weight_decay":1e-4,
 "epochs_global":2,"epochs_local_pretrain":2,"epochs_conditional":2,
 "num_workers":0,"seed":42}
```

- 优化器：`AdamW(lr=1e-3, weight_decay=1e-4)`，**每个阶段重新建优化器**（Parent 与 Refiner 各自一份）。
- **无**学习率调度、**无** AMP/混合精度、**无**数据增强、**无** early stopping、**无**梯度裁剪、**无**多卡并行。
- 检查点：`best_{stage}.pt`（本阶段最优）+ `best_ms_hto.pt`（跨阶段全局最优，本次落在 `conditional` epoch 2）。
- 每个 epoch 结束在 val（1200 样本）上算 K 单位 MAE/RMSE，追加写入 `history.csv`。

**注意**：本次是**短程验证性训练**（每阶段仅 2 epoch，共 6 / 80 epoch），目的是打通
"数据 → 训练 → 评估 → 逐样本产物"链路并拿到可引用的基线数字，不是收敛配置。

## 4. 实验环境与耗时

| 项 | 值 |
|---|---|
| GPU | 4× NVIDIA RTX 4090（48 GB），**仅用 1 张**，训练峰值显存 ≈ 0.86 GiB |
| CPU 侧 | `num_workers=0`（主进程内 h5py 逐样本读取） |
| 软件 | Python 3.10.12、PyTorch 2.5.1+cu124、CUDA 12.4、numpy 1.26.4、h5py 3.11.0、驱动 595.99.02 |

实测耗时（用 checkpoint 写盘时间戳分段计时）：

| 阶段 | 2 epoch 总时长 | 每 epoch（均值） | 稳态每 epoch |
|---|---|---|---|
| 归一化统计（扫 12000 帧） | 2.7 s | — | — |
| ① `global` | 22.8 s | 11.4 s（含 CUDA 预热） | ~7.5 s |
| ② `local_pretrain` | 91.8 s | 45.9 s | ~45.5 s |
| ③ `conditional` | 97.2 s | 48.6 s | ~46.5 s |
| **总计** | **211.8 s = 3 分 32 秒** | | |

- 按默认 30/30/20 外推：`30×7.5 + 30×45.5 + 20×46.5 ≈ 2520 s ≈ 42 分钟`（**95% 时间在两个 Child 阶段**）。
- 推理吞吐：测试 3000 样本 **8.21 s**（365 样本/s、1.50 M 像素/s）；`scripts/eval_report.py` 含 CSV/npz 落盘约 1 分钟。
- `--num-workers 8` A/B：局部预训练 45.87→45.45 s、条件微调 48.62→46.42 s，**基本无收益**
  → 瓶颈在 GPU（49 patch/帧的 UNet 前向/反向），不是数据加载；941 MiB 数据可常驻 page cache。
- 多卡不会自动加速（未实现 DDP）；显存余量极大，**增大 `batch_size` 是更现实的提速手段**。

## 5. 实验结果

### 5.1 训练/验证曲线（`outputs/level2/history.csv`）

`loss` 为归一化空间 MSE，右列为换算回 K 的等效 RMSE（`sqrt(loss) × 19.742`）：

| 阶段 | epoch | train loss | ≈train RMSE (K) | val RMSE (K) | val MAE (K) |
|---|---|---|---|---|---|
| global | 1 | 0.105184 | 6.403 | 3.4502 | 2.5174 |
| global | 2 | 0.019218 | 2.737 | 2.8294 | 2.0959 |
| local_pretrain | 1 | 0.012411 | 2.199 | 2.1316 | 1.5744 |
| local_pretrain | 2 | 0.009009 | 1.874 | 2.0351 | 1.4696 |
| conditional | 1 | 0.007493 | 1.709 | 1.8191 | 1.3269 |
| conditional | 2 | 0.005840 | 1.509 | **1.6081** | **1.1895** |

- 阶段内下降：`global` −18.0%、`local_pretrain` −4.5%、`conditional` −11.6%；val RMSE 全程 −53.4%。
- `local_pretrain` 第 1 个 epoch 就跳到 2.13 K（Parent 单独是 2.83 K），说明**局部修正本身就是大头**；
  该阶段 2 epoch 内只再降 4.5%，是被 epoch 数限制（它是收益最大但本轮训得最不充分的阶段之一）。
- 最后一个 epoch 训练 RMSE 1.509 K ≈ 测试 1.511 K → **train/test 无可见差距**，当前是欠拟合而非过拟合。
  ⚠️ 这个判断**只对 6-epoch 成立**：训满 30/30/20 后 train RMSE 降到 0.43 K 而 val 卡在 1.08 K
  （train/val ≈ 2.5×），过拟合已经出现，见 §11.6。

![三阶段验证曲线](figures/fig3_training_curves.png)

*图：四个 run 的验证 RMSE（`history.csv`），横轴是把各阶段 epoch 拼接后的累计 epoch
（`scripts/plot_figures.py --fig fig3`）。蓝色 S2 满量、绿色 S2 满量 + cosine、红色 S4 满量都在
**第一个（Parent）阶段**拿到绝大部分降幅，两个 Child 阶段只把曲线压平；灰色点线是 2/2/2 短程。*

### 5.2 测试集指标（3000 样本，`test_metrics.json` 与 `eval_report/summary.json` 逐位一致）

| 指标 | 值 |
|---|---|
| MAE | **1.1214 K** |
| RMSE | **1.5111 K** |
| 最大绝对误差 | **16.389 K** |
| 单样本 MAE p50 / p90 / p95 / p99 / max | 0.995 / 1.771 / 2.088 / 2.813 / 4.542 K |
| 单样本 RMSE p50 / p90 / p95 / p99 / max | 1.240 / 2.157 / 2.507 / 3.435 / 5.484 K |
| MAE <1 K 的样本占比 | 50.5% |
| MAE <1.5 K / <2 K 的样本占比 | 81.7% / 94.1% |
| MAE >3 K 的样本占比 | 0.8% |
| 单像素绝对误差 >5 K 的样本占比 | 38.2% |
| 单像素绝对误差 >10 K 的样本占比 | 2.0% |

- 验证集 RMSE 1.608 K vs 测试集 1.511 K → 测试甚至略好，**val 选点没有过拟合**（1200 样本的 val 有 ±0.1 K 级的抽样波动）。
- 相对量程：测试样本峰值 326.3–402.1 K、空间跨度中位数 46.8 K，RMSE 1.511 K ≈ 量程的 **3.2%**。

### 5.3 消融与基线（同一测试集、同一标准器，实测重跑）

| # | 方案 | 说明 | MAE (K) | RMSE (K) | max abs (K) |
|---|---|---|---|---|---|
| 0a | 常数场（该 split 像素均值 338.3 K） | 平凡基线（若用 train 均值则 16.577 K） | 16.586 | 19.808 | 63.68 |
| 0b | 每样本空间均值（上界型基线） | 只知道平均温度 | 10.159 | 12.674 | 43.22 |
| A | **Parent FNO only** | `best_global.pt` | 2.026 | 2.718 | 19.24 |
| B | Parent + Refiner（无条件） | `best_local_pretrain.pt` | 1.400 | 1.929 | 20.18 |
| C | Parent + Refiner + 条件 | `best_ms_hto.pt` | **1.121** | **1.511** | **16.39** |

增益分解：

- **局部精修（A→B）**：MAE −30.9%、RMSE −29.0% —— Patch-UNet 残差修正是最大收益来源。
- **Parent 条件（B→C）**：MAE −19.9%、RMSE −21.7% —— 把 Parent 的全局场作为输入条件，
  比"无条件下凭局部 patch 自己猜全局水平"明显更准；这也验证了 `condition_projection` 零初始化 + 解冻微调的设计。
- **端到端（A→C）**：MAE −44.7%、RMSE −44.4%；相对 0b 基线提升 **9.1×**。
- 注意 A→B 的 `max abs` 反而略升（19.24→20.18 K），C 才回落到 16.39 K：
  无条件 Refiner 在少数极值样本上会过度修正，条件化后这一现象被抑制。

### 5.4 误差分布与成因分析（基于 `per_sample.csv` + `eval_samples.npz`）

| 维度 | 观察 |
|---|---|
| 热点（真值最热点）误差 | 均值 **−0.000 K**、中位数 +0.035 K；49.2% 低估 / 50.8% 高估 → **无系统偏置** |
| 热点误差绝对值 | 54.0% 样本 <1 K、83.6% <2 K；最差 −10.53 K、最好 +7.08 K |
| 预测峰值 vs 真值峰值 | 平均 **+0.768 K**（略偏高），中位数 +0.696 K → 并非简单"压平峰值"，峰值附近反而略有过冲 |
| 误差与温度水平 | `corr(MAE, 样本峰值温度) = +0.184`，`corr(MAE, 空间跨度) = +0.133` → **相关性弱** |
| 温度分箱（按峰值四分位） | <335 K: MAE 0.938 / 335–364 K: 1.111 / 364–380 K: **1.372** / >380 K: 1.063 → 呈**驼峰**，最热一档反而好于第三档 |
| 空间位置 | 边缘 8 像素带 MAE 1.084 K vs 内部 1.126 K（**0.96×**）→ 无边界/拼接缝伪影 |
| 误差集中度 | 38% 样本存在 >5 K 的局部误差像素，但整体 MAE 仅 1.12 K → 误差是**高度局部化**的少数尖峰，而非整场偏移 |

**解读**：误差不是"越热越差"的简单外推问题，也不是边界效应，而是**特定功率分布图案下的局部尖峰**——
典型是峰值高、热点尖锐（空间梯度大）的样本；64×64 网格 + 16×16 patch + 谱截断到 6 个模态，
在这类图案上会丢失最尖的那一格。这也解释了为什么 `MAE` 很好但 `max abs` 达 16 K。

最差 5 个样本（按 max abs）：

| 样本 index | MAE (K) | max abs (K) | 真值峰值 (K) | 热点误差 (K) | 预测峰值 (K) |
|---|---|---|---|---|---|
| 14968 | 4.13 | **16.39** | 382.2 | −2.99 | 379.4 |
| 13048 | 4.54 | 14.70 | 401.9 | **−10.53** | 391.8 |
| 13058 | 3.73 | 14.65 | 379.9 | +0.30 | 381.5 |
| 13768 | 2.78 | 14.32 | 401.5 | −6.03 | 395.6 |
| 12828 | 2.92 | 12.44 | 384.5 | −3.87 | 382.6 |

（`index` 是原始 .mat 中的全局样本号；`index=13048` 也是 MAE 最大者。）

## 6. 结论

1. **链路完全打通且可复现**：数据获取（HF 镜像）→ 归一化统计 → 三阶段训练 → 聚合评估 → 逐样本产物，
   全流程有脚本、有随机种子、有落盘记录，`pytest` 5 项全过，任何一步都能一键重跑。
2. **短程训练即达到可用精度**：6 个 epoch、3.5 分钟、单张 4090，测试集 **MAE 1.12 K / RMSE 1.51 K**，
   约为温度量程的 3.2%；80% 以上样本 MAE <1.5 K，94% <2 K。
3. **三阶段设计每一步都有效，且可归因**：Parent 2.03 K → +Refiner 1.40 K（−31%）→ +条件 1.12 K（−20%）；
   局部精修贡献最大，Parent 条件贡献次之，二者叠加比单独 Parent 好 44.7%。
4. **热点温度几乎无偏**：热点误差均值 ≈ 0 K、中位数 +0.04 K，54% 样本 <1 K、84% <2 K，
   说明模型没有系统性的"温度压低"倾向，适合做热点监测类指标。
5. **误差形态是"少数局部尖峰"而非"整场偏差"**：整体 MAE 1.12 K，但 38% 样本含 >5 K 单点误差、
   最大 16.4 K；误差与温度水平相关性弱（r=+0.18），与边界位置无关（边缘 0.96×），
   指向**尖锐热点图案上的高频细节丢失**（patch 化 + 6 模态谱截断）。
6. **当前处于欠拟合区间**：训练 RMSE 1.509 K ≈ 测试 1.511 K，val RMSE 每阶段仍在下降，
   说明继续训练（30/30/20，约 42 分钟）大概率还能改善，尤其收益最大的 `local_pretrain` 只训了 2 个 epoch。

## 7. 局限与风险（引用这些数字时必须说明）

| # | 局限 | 影响 |
|---|---|---|
| 1 | **只训 6 个 epoch（默认 80 的 7.5%）**，无收敛保证 | 指标是「下限参考」；满量 30/30/20 已补在 §11.2（0.5896 K），§5 的逐项分析仍基于 6-epoch |
| 2 | **单随机种子（42）**，无重复实验 | 无 error bar，无法判断 1.12 vs 1.15 K 这类差异是否显著 |
| 3 | val 仅 1200 样本 | 选点噪声约 ±0.1 K 量级 |
| 4 | 仅 S2、单层（Z=1）、64×64 | 结果不能直接外推到 S3/S4/S5 或多层封装 |
| 5 | S5 按数据集许可为**留出评估集**（`split_indices` 直接禁止 train/val）；跨 case 的 few-shot 协议见 [`docs/s5_few_shot_report.md`](s5_few_shot_report.md) | 跨 case 绝对精度不可用（23–30 K vs 盲基线 4.99 K），只证明了同 case 插值 |
| 6 | 无学习率调度、无 AMP、无增强、无梯度裁剪 | lr 调度已补（`--lr-scheduler`，§11.3 A/B）；AMP 与增强仍未做 |
| 7 | 曾缺同参数量外部基线；**已补**（§11.13，2026-12-02）：全分辨率 FNO 与全图 3 尺度 U-Net，同数据/同损失/同选点规则 | 结论对 MS-HTO 不利：**零分解的全图 U-Net（2.94M）在 MAE/RMSE/形状项上反超 3.15M 的 MS-HTO**。仍缺 DeepONet/PINN 一类对照与多种子 |
| 8 | `--num-workers 0` 逐样本 h5py 读取 | 更大数据集（S4/S5）上可能成为瓶颈，本次已验证 64×64 规模下不是 |

## 8. 下一步建议（按性价比排序）

1. ~~**跑满默认 30/30/20**（≈42 分钟）→ 看 val/test 是否继续下降~~ ✅ **已做**（实测 49.6 分钟）：
   测试 MAE 1.121 → **0.5896 K**（−47.4%），见 §11.2；下一步是把 ③ 阶段改成 cosine（§11.3/§11.7）。
2. **3 个种子（42/43/44）** 复跑，报告 mean ± std；短程 2/2/2 每轮只要 3.5 分钟，成本极低。
3. **针对 max abs（16 K）单独优化**：对 `|error|` 大的像素加权（如 focal/Charbonnier 或按真值温度加权 MSE），
   或提高谱模态（6→8/10）、减小 patch（16→8 且 overlap 保持 50%）以保留更尖的热点。
4. ~~**补跨 level 迁移**：S2 训练 → S3/S4 零样本与少样本微调（S5 只做评估，遵守数据许可）~~ ✅ **已做**：
   S3/S4 满量见 §11.8（0.7173 / 1.3467 K），S5 的 leave-one-case-out few-shot 见
   [`docs/s5_few_shot_report.md`](s5_few_shot_report.md)（跨 case 23–30 K，不如盲基线）。
5. ~~**同参数量外部基线对比**（纯 UNet 64×64、纯 FNO 全分辨率），用于判定 MS-HTO 的结构优势是否真实。~~
   ✅ **已做**（§11.13）：结论是**结构优势不成立** —— 全图 U-Net 2.94M 反超 MS-HTO 3.15M
   （MAE 0.3746 vs 0.3858 K、RMSE 0.5314 vs 0.6478 K）。下一步应是把「Parent 粗解」改成
   「全分辨率卷积主干」，或直接以全图 U-Net 作为新基线继续做容量/损失改进。
6. **工程侧**：把 `eval_report.py` 接入训练结束自动调用；修 `load_checkpoint` 不支持 `best_global.pt` 的问题（见 §10）。

## 9. 复现步骤与产物清单

```bash
cd ~/MS-HTO

# 1) 取数据（HF 镜像，可断点续传）
python3 scripts/fetch_dataset_hf.py --scope level2 --dest train_data/s2

# 2) 短程训练（本次报告对应的配置）
ms-hto train --data-root train_data/s2 --scope level2 --output outputs/level2 --device auto \
  --epochs-global 2 --epochs-local-pretrain 2 --epochs-conditional 2

# 3) 聚合评估
ms-hto evaluate --checkpoint outputs/level2/best_ms_hto.pt --data-root train_data/s2 \
  --scope level2 --split test --output outputs/level2/test_metrics.json

# 4) 逐样本产物（CSV + npz + 分布统计）
python3 scripts/eval_report.py --checkpoint outputs/level2/best_ms_hto.pt --data-root train_data/s2 \
  --scope level2 --split test --output outputs/level2/eval_report

# 5) 基线 + 三阶段消融对照表（本报告 §5.3）
python3 scripts/ablation.py --data-root train_data/s2 --scope level2 --split test \
  --checkpoint-dir outputs/level2
```

| 产物 | 内容 |
|---|---|
| `outputs/level2/run_config.json` | 本次实际使用的模型/训练超参 |
| `outputs/level2/normalization.json` | 归一化统计（train 段） |
| `outputs/level2/history.csv` | 6 个 epoch 的 loss / val RMSE / val MAE |
| `outputs/level2/best_{global,local_pretrain,conditional}.pt` | 各阶段最优权重 |
| `outputs/level2/best_ms_hto.pt` | 跨阶段最优（`conditional` ep2），4.3 MB |
| `outputs/level2/test_metrics.json` | 聚合测试指标 |
| `outputs/level2/eval_report/per_sample.csv` | 3000 行逐样本指标（10 列） |
| `outputs/level2/eval_report/eval_samples.npz` | 128 个样本的输入/真值/预测（可直接画图） |
| `outputs/level2/eval_report/summary.json` | 聚合指标 + p50/p90/p95/p99 + 最差样本 |

## 10. 补充：过程中发现的问题与顺手修复

1. **`load_checkpoint` 无法加载 `best_global.pt` —— 已修复**：
   `best_global.pt` 的 `model_state` 只有 `parent` 子模块的键（无 `parent.` 前缀），
   旧版 `load_checkpoint` 直接 `model.load_state_dict()` 会报 missing/unexpected keys。
   现在的实现（`src/ms_hto/training.py`）用键前缀判定，不依赖 `stage` 字段：
   ```python
   def is_parent_only_state(state):
       return bool(state) and not any(k.startswith(("parent.", "refiner.")) for k in state)
   ...
   if is_parent_only_state(state): model.parent.load_state_dict(state)
   else:                           model.load_state_dict(state)
   ```
   同时 `ms-hto evaluate` 与 `scripts/eval_report.py` 会检测这种情况、改用 `predict_parent`
   推理，并在 JSON 里输出 `"evaluated": "parent"`（避免拿随机初始化的 Refiner 去算指标）。
   回归测试见 `tests/test_training.py`（4 条：仅 Parent / 完整模型 / 前缀判定 / 非法文件）。
   **端到端验证**：`ms-hto evaluate --checkpoint outputs/level2/best_global.pt` 正常返回
   `MAE 2.026 / RMSE 2.718 / max 19.24 K`，与消融表 A 行逐位一致（修复前此处直接抛异常）。
2. **`ms-hto evaluate` 只写聚合指标**（324 B），无法复查单样本——已由新增 `scripts/eval_report.py` 补齐。
3. **数据下载坑**：Google Drive 直链在本机不可达，浏览器下载会被截断（实测只拿到 3%）；
   hf-mirror 的 CDN 对"结束位置正好等于 EOF"的区间请求会返回 0 字节，`fetch_dataset_hf.py` 已改用开区间
   （`-r start-`）规避，并做了按块续传与幂等校验。
4. **文档坑**：`ms-hto evaluate --output` 是**文件路径**，`scripts/eval_report.py --output` 是**目录**，
   README 已分别注明，避免混用。
5. README 的"耗时参考"一节已按实测值重写（短程：global ~8 s/epoch、local ~46 s、cond ~47 s；
   满量 30/30/20 单卡独占约 41 分钟，两卡并行时单 epoch 慢约 20%；`num_workers` 无效、单卡不并行）。
6. **`scripts/ablation.py` 的 A 行（只有 Parent）在 `level_branch=True` 的检查点上直接抛异常 —— 已修复**：
   旧代码自己 `MSHTO(**model_config)` + `parent.load_state_dict()`，漏了
   `configure_model_level(model, standardizer)`，于是 `predict_parent` 在 `_compose_level`
   里报 `RuntimeError: level_branch model needs level statistics`。现在抽成
   `build_parent_only(parent_state, standardizer, device)`，与 `load_checkpoint` 走同一条注入路径；
   回归测试 `tests/test_diagnostics_scripts.py::test_ablation_parent_only_honours_level_branch`
   断言「单独重建的 Parent」与「完整模型里的 Parent」输出逐位相同。

## 11. 满量训练与多 level 核查（2026-11-25 补跑）

§1–§10 的结论都基于 **6 个 epoch 的短程训练 + 只有 S2 一份数据**。本轮补做了三件事：
把 S2 训满默认的 30/30/20、做一次 lr 调度 A/B、并把 S3/S4/S5 也拉下来核查形状后跑通。

### 11.1 数据到底全不全：S2–S5 实读形状

之前「只有 S2」的判断是对的——`train_data/` 里只有 `s2/`，S3/S4/S5 从未下载。
本轮用 `scripts/fetch_dataset_hf.py --scope level3 level4 level5` 补齐后，`h5py` 直读结果：

| scope | `input.mat` | `output.mat` | 帧数 | 说明 |
|---|---|---|---|---|
| S2 `level2` | `(15000, 3, 1, 64, 64)` 703 MiB | `(15000, 1, 64, 64)` 234 MiB | 15000 | 与 §1 一致 |
| S3 `level3` | `(15000, 4, 1, 64, 64)` 938 MiB | `(15000, 1, 64, 64)` 234 MiB | 15000 | 输入 **4 通道** |
| S4 `level4` | `(15000, 7, 1, 64, 64)` 1641 MiB | `(15000, 1, 64, 64)` 234 MiB | 15000 | 输入 **7 通道** |
| S5 `level5` | `(5000, 7, 1, 64, 64)` 547 MiB | `(5000, 1, 64, 64)` 78 MiB | 5000 | 留出集，**5 个 case × 1000 帧** |

- 四个 level 的 `output.mat` 都是单通道 64×64 温度场、`Z=1`，与现有模型假设一致。
- **输入通道数 3→4→7 递增**，所以「S2 训练的模型直接评 S3/S4/S5」在维度上就不成立
  （`input_projection` 尺寸不同）；跨 level 必须先训对应通道数的模型，或加 channel adapter。
- S5 的 `manifest.json`（169,450 B）是 `[{"case": "Case11", "index": 0}, ...]` 共 5000 条：
  5 个独立 case（Case11–Case15）各 1000 帧、`index` 在 case 内 0–999 重新计数。
  这正是上游 few-shot 划分的依据——**case 是分组单位，不能按帧随机切分**。

**顺带修掉一个真实 bug**：`manifest.json` 只有 169 KB，hf-mirror 的 CDN 对小文件会**忽略 `Range`**，
对每个分段请求都返回整个文件；脚本把响应追加进 `.part*`，于是各 part 按重试次数膨胀
（日志里 `169450/42363 B`、`400.0% 1/0 MiB`），永远等不到期望长度，30 次重试后抛错。
现在 `fetch_dataset_hf.py` 对 < 4 MiB 的文件改走**整文件下载 + `Content-Length` 校验**
（`download_single`，含 3 次重试），S5 的 `input.mat`/`output.mat`/`manifest.json` 均校验通过。
（之前对「结束位置正好等于 EOF」的区间请求也要用开区间 `-r start-`，这个规避仍然保留。）

### 11.2 S2 满量 30/30/20 的结果

命令（单卡 4090，输出目录 `outputs/level2_full30/`）：

```bash
ms-hto train --data-root train_data/s2 --scope level2 \
  --epochs-global 30 --epochs-local-pretrain 30 --epochs-conditional 20 \
  --output outputs/level2_full30
```

逐阶段最优验证集指标（`history.csv`）：

| 阶段 | epoch 数 | 最优 val RMSE (K) | 出现在 | 末轮 val RMSE (K) | 末轮 val MAE (K) |
|---|---|---|---|---|---|
| ① `global` | 30 | 1.5925 | ep 29 | 1.6693 | 1.1288 |
| ② `local_pretrain` | 30 | 1.1551 | ep 17 | 1.1841 | 0.7153 |
| ③ `conditional` | 20 | 1.0802 | ep 19 | 1.0813 | 0.6640 |

测试集（3000 样本，`test_metrics*.json`）：

| 方案 | checkpoint | MAE (K) | RMSE (K) | max abs (K) |
|---|---|---|---|---|
| A′ Parent only（30 ep，ep29 权重） | `best_global.pt` | 0.9448 | 1.4591 | 18.59 |
| B′ Parent + Refiner（无条件，30 ep，ep17 权重） | `best_local_pretrain.pt` | 0.6287 | 1.0457 | 16.54 |
| C′ 完整三阶段（30/30/20，ep19 权重） | `best_ms_hto.pt` | **0.5896** | **0.9816** | **15.97** |

与 §5.3 的 6-epoch 版本逐行对比（同测试集、同标准器）：

| 方案 | 6-epoch MAE / RMSE | 满量 MAE / RMSE | MAE 降幅 |
|---|---|---|---|
| A Parent only | 2.026 / 2.718 | 0.9448 / 1.4591 | −53.4% |
| B Parent + Refiner | 1.400 / 1.929 | 0.6287 / 1.0457 | −55.1% |
| C 完整三阶段 | 1.121 / 1.511 | **0.5896 / 0.9816** | **−47.4%** |

- 三个阶段的**相对增益顺序不变**（A→B 的局部精修仍是最大头：MAE −33.5%；B→C 条件注入 −6.2%），
  但绝对差距被压缩：训满后 Parent 本身就很强（0.945 K），Refiner 与条件的边际收益变小。
- 测试 RMSE 0.9816 K ≈ 该 split 空间跨度（中位数 46.8 K）的 **2%**；单样本 MAE p50 0.405 / p90 1.189 /
  p99 2.588 K，最差样本 `index 14848`（4.77 K）**没有热点击中偏移**（`hotspot_error −10.17 K`），
  与 6-epoch 的失败模式一致。
- **有过拟合迹象，但不是过拟合到坏掉**：详见 §11.6。
- 墙钟：`run_config.json` 06:33:47 → `best_ms_hto.pt` 07:23:26 ≈ **49.6 分钟 / 80 epoch**（37 s/epoch，
  当时另一张卡在跑 cosine 分支）；训练结束后 4 次评估（Parent / 无条件 / 完整 / 逐样本报告）合计 **31 s**。

### 11.3 lr 现在是固定还是随 step 下降？

**原来的实现是固定的**（这一点此前必须写清楚）：`AdamW(lr=1e-3, weight_decay=1e-4)`，
**没有任何 scheduler**；三个阶段各自新建优化器，所以 lr 曲线是「1e-3 平 → 阶段切换回到 1e-3 平」，
相当于 3 次 warm restart 但没有衰减。`run_config.json` 里也只有 `learning_rate`，无衰减相关字段。

本轮把这件事变成可选项，**默认行为不变**（不影响已有结果）：

- 配置键 `lr_scheduler`：`none`（默认，整阶段固定 lr）/ `cosine`（按**本阶段** step 总数余弦退火到 `lr×0.05`）。
- CLI：`ms-hto train ... --lr-scheduler cosine`，并写进 `run_config.json`。
- 实现：`training.py::_make_optimizer`；step 在每个 mini-batch `optimizer.step()` 之后推进，
  `total_steps = len(train_loader) × 本阶段 epoch 数`，因此**每个阶段各有一条完整余弦曲线**。
- 单测：`tests/test_training.py` 覆盖「none 保持恒定」「cosine 退到 ~5%」「非法名字报错」「CLI 接受该参数」。

A/B（同数据、种子 42、同超参，仅 lr 曲线不同；两张卡各跑一个 run，故单 epoch 比 §4 慢约 5%）：

| run | ① global 最优 val | ② local 最优 val | ③ conditional 最优 val | test Parent | test Parent+Refiner | test 完整 | 墙钟 |
|---|---|---|---|---|---|---|---|
| 固定 lr（默认） | 1.5925 (ep29) | 1.1551 (ep17) | 1.0802 (ep19) | 0.9448 / 1.4591 | 0.6287 / 1.0457 | 0.5896 / 0.9816 / 15.97 | 49.6 min |
| cosine → 5% | 1.6958 (ep30) | 1.2340 (ep9) | **1.0091** (ep20) | 0.9682 / 1.5317 | 0.6560 / 1.0967 | **0.5299 / 0.9000 / 12.97** | 52.6 min |

（test 三列 = MAE / RMSE / max_abs_error，单位 K；两个 run 都在 `outputs/level2_full30*`）

**结论不是「cosine 更差」，而是分阶段反转：前两阶段 cosine 全面更差，条件微调阶段 cosine 明显更好，
最终测试集指标反而胜出（MAE −10.1%、RMSE −8.3%、最差样本 15.97 → 12.97 K）。**

逐阶段证据（`history.csv` 逐 epoch 对比）：

1. **① global**：两条曲线的前 17 个 epoch 几乎重合，ep17 cosine 甚至略好（1.765 vs 1.790）；
   但从 ep18 起 cosine 的 lr 已降到 ~3e-4，val 在 1.70–1.76 之间冻住，而固定 lr 还能继续在
   1.59–1.75 之间波动 → 终值 1.696 vs 1.669，**最优值 1.5925 是固定 lr 在 ep29 撞上的**。
   test Parent 0.9682 vs 0.9448（+2.5%）。
2. **② local_pretrain**：cosine 从**第 1 个 epoch 就落后**（1.339 vs 1.279）——它继承了一个更差的
   Parent（1.696），而衰减中的 lr 又不足以及时纠正；30 个 epoch 里 val 一直卡在 1.23–1.25，
   固定 lr 则能压到 1.155。test 0.6560 vs 0.6287（+4.3%）。
3. **③ conditional 是反转点**：cosine 起点明显更差（ep1 1.227 vs 1.156），但 **ep5 就反超**
   （1.121 vs 1.140），之后单调下降到 **1.0091**；固定 lr 则在 1.08–1.14 之间反复抖动
   （ep16–20：1.096 / 1.080 / 1.088 / 1.081），最后 5 个 epoch 净收益 ≈ 0。
   test 0.5299 vs 0.5896（**MAE −10.1%**）、RMSE 0.9000 vs 0.9816（−8.3%）。

机制：前两阶段的瓶颈是**欠拟合/数据本身**（val 在 1.59 / 1.16 附近抖动，train/val ≈ 1.9–2.2，见 §11.6），
这时提前压小 lr 等于少走有效步，只能更差；第三阶段的瓶颈是**优化精度**（固定 lr=1e-3 在 1.08 附近形成
噪声地板），退火恰好把这个地板拿掉。另外一个结构性因素：每阶段新建 AdamW，lr 在阶段起点重置，
所以「3 条短余弦」与「1 条长余弦」并不等价，`T_max` 必须按本阶段 step 数算。

这个差距不是抽样噪声——用两个 run 的 `eval_report/per_sample.csv` 做**逐样本配对检验**（bootstrap 4000 次）：

| 指标 | 平均差（固定 − cosine） | 95% CI | t | cosine 更优的样本 |
|---|---|---|---|---|
| MAE | **+0.0598 K** | [+0.0549, +0.0647] | +24.5 | 2395/3000 = **79.8%** |
| RMSE | +0.0845 K | [+0.0790, +0.0903] | +29.3 | 2466/3000 = 82.2% |
| max_abs_error | +0.4282 K | [+0.4009, +0.4553] | +31.1 | 2345/3000 = 78.2% |

因此 `--lr-scheduler` 已扩展为**可逐阶段指定**（`none` / `cosine` / `none,none,cosine` 这样的 3 元写法），
并用 `none,none,cosine` 起了一个 hybrid run（`outputs/level2_full30_hybrid`），预期既保住 ①② 的进度、
又拿到 ③ 的退火收益；结果出来后在 §11.7 补。另一个待验证点：cosine 的 ③ 阶段最优就是**最后一轮**
（1.0091@ep20，仍在下降），说明 20 个 epoch 可能不够，hybrid 若同样末轮最优，应把
`epochs_conditional` 加到 30–40。

### 11.4 跨 level 冒烟：S3（4 通道）/ S4（7 通道）

同一份代码、只换 `--data-root/--scope`，`3/3/2` 个 epoch 跑通（`outputs/level3_short`、`outputs/level4_short`）：

| level | ① global val RMSE | ② local val RMSE | ③ conditional val RMSE | 测试 MAE | 测试 RMSE | 测试 max abs |
|---|---|---|---|---|---|---|
| S3（4 通道） | 2.3906 | 1.7812 | 1.5871 | **1.191** | **1.579** | 13.96 |
| S4（7 通道） | 3.8388 | 3.0593 | 2.8859 | **2.128** | **2.847** | 21.95 |

- 通道数、温度量程变化都不需要改代码：`MSHTO(in_channels=P)` 由 `input.mat` 的 `shape[1]` 自动定维。
- 「局部精修 > 条件注入」的收益顺序在 S3/S4 上同样成立（S3：2.39→1.78→1.59；S4：3.84→3.06→2.89），
  说明结构不是只对 S2 有效。
- 但 S4 的 8 个 epoch 远未收敛（val 仍在下降、测试 MAE 2.13 K），这些数字只说明**链路通**；
  满量 30/30/20 的结果见 §11.8（S3 0.7173 K / S4 1.3467 K）。

### 11.5 本轮代码改动与验证

| 改动 | 文件 | 验证 |
|---|---|---|
| 新增 `--lr-scheduler`（默认 `none`；可写 1 个名字或 3 个逐阶段名字，如 `none,none,cosine`） | `src/ms_hto/training.py`（`parse_lr_schedulers`、`_make_optimizer`）、`src/ms_hto/cli.py`、`configs/ic_thermbench_s2.json` | `pytest` **17 passed**；A/B 见 §11.3（cosine 在 ③ 阶段反超） |
| hybrid run（`none,none,cosine`，30/30/20） | `outputs/level2_full30_hybrid` | 训练中，结果补 §11.7 |
| 修小文件分段下载卡死 | `scripts/fetch_dataset_hf.py`（`download_single`） | S5 的 `.mat` + `manifest.json` 全部校验通过 |
| README 补各 level 形状/通道、lr 语义、`best_global.pt` 支持 | `README.md` | 与实测形状一致 |

仍未做：3 个种子（§7 第 2 条）、AMP、同参数量外部基线。S5 的评估已补：跨 case 的
leave-one-case-out few-shot 在 [`docs/s5_few_shot_report.md`](s5_few_shot_report.md)（`ms-hto few-shot`），
零样本/微调都不如盲基线，说明绝对温区没有迁移。

### 11.6 过拟合核查：train loss 一直在降，val 早就平了

`history.csv` 的 `train_loss` 是归一化空间 MSE，换回 K 用 `sqrt(loss) × 19.742`（= 目标 std）。
把它和同一 epoch 的 val RMSE 并列，train/val 比值的演化非常清楚：

| run / 阶段 | 选点 | train RMSE (K) | val RMSE (K) | val/train |
|---|---|---|---|---|
| 6-epoch ① `global` | ep2 | 2.737 | 2.829 | 1.03 |
| 6-epoch ② `local_pretrain` | ep2 | 1.874 | 2.035 | 1.09 |
| 6-epoch ③ `conditional` | ep2 | 1.509 | 1.608 | 1.07 |
| 30-epoch ① `global` | ep29（val 最优） | 0.823 | 1.593 | 1.93 |
| 30-epoch ① `global` | ep30（末轮） | 0.799 | 1.669 | 2.09 |
| 30-epoch ② `local_pretrain` | ep17（val 最优） | 0.530 | 1.155 | 2.18 |
| 30-epoch ② `local_pretrain` | ep30（末轮） | 0.474 | 1.184 | 2.50 |
| 30-epoch ③ `conditional` | ep19（val 最优） | 0.437 | 1.080 | 2.47 |
| 30-epoch ③ `conditional` | ep20（末轮） | 0.434 | 1.081 | 2.49 |
| cosine ③ `conditional` | ep20（末轮） | 0.367 | **1.009** | 2.75 |

结论（**§5.1 里「train ≈ val、是欠拟合」的判断只对 6-epoch 成立，训满后必须改口**）：

1. **过拟合确实出现了**：6-epoch 时 train/val 比值 1.03–1.09（典型欠拟合）；30/30/20 时升到 **1.9–2.5**，
   train RMSE 掉到 0.43 K，而 val 卡在 1.08 K。也就是说剩下的训练误差主要是"记住了 train 的
   10800 帧"，而不是可泛化的规律。
2. **但模型没有过拟合到坏掉**：val 的最优点（1.080 K）与末轮（1.081 K）几乎相同，测试集 RMSE 0.9816 K
   甚至**低于** val 的 1.080 K——说明 val（1200 样本、连续仿真区间）本身有 ±0.02–0.03 K 的抽样波动，
   测试集没有崩。真正的风险是"**无收益的继续训练**"，不是"精度反转"。
3. **各阶段的拐点**：① 在 ep29（之后 ep30 变差）；② 在 **ep17** 触底，之后 13 个 epoch 全在 1.16–1.19 抖动
   （末轮比最优点差 0.029 K）；③ 在 ep19 触底、ep20 基本持平。所以 30/30/20 这个预算里，
   **② 的 30 个 epoch 有约 13 个是浪费的**，实际有效预算接近 30/17/19。
4. **train/val 比值本身不是优化目标**：cosine run 的 ③ 阶段比值更大（2.75 vs 2.47）却拿到了更好的
   val（1.009 vs 1.080）和测试（0.5299 vs 0.5896）。说明这里真正的问题是「**优化器能不能继续下降**」，
   而不是「记住了多少」——固定 lr 在 1.08 附近撞到的是 lr 噪声地板，不是泛化上限。想让 val 更低，
   首选改 lr 曲线（§11.3），其次才是正则化。
5. **对策（按性价比排序）**：
   - 直接加**早停**（patience ≈ 4–5 个 epoch，判据用 val RMSE）——不改模型就能省 40% 的 ② 训练时间；
     当前 `best_*.pt` 已按 val 选点，所以**报告里的数字不受影响**，省的是算力。
   - 提高 `weight_decay`（1e-4 → 1e-3）或给 Refiner 加 dropout 做一次 A/B；
   - 数据侧：train 段 10800 帧是**连续仿真**的相邻时刻，帧间高度相关，等效样本数远小于 10800；
     想继续压低误差，扩数据（S3/S4 迁移、或多工况）比加 epoch 更有效。
   - 不建议单纯加 epoch：② 已经证明加 13 个 epoch val 不降反升。

### 11.7 hybrid lr 曲线（`none,none,cosine`）

按 §11.3 的分阶段结论，前两阶段保留固定 lr、只给条件微调阶段加余弦退火，
30/30/20、种子 42、其余超参与 A/B 完全一致：

```bash
ms-hto train --data-root train_data/s2 --scope level2 \
  --lr-scheduler none,none,cosine --output outputs/level2_full30_hybrid
```

状态：**已完成**（09:03 启动 → 09:48 结束，49 分钟）。与固定 lr、全 cosine 在同一测试集（3000 样本）上的对比：

| run | ① global 最优 val | ② local 最优 val | ③ conditional 最优 val | test Parent | test Parent+Refiner | test 完整 |
|---|---|---|---|---|---|---|
| 固定 lr（`none`） | 1.5925 @ep29 | 1.1551 @ep17 | 1.0802 @ep19 | 0.9448 / 1.4591 | 0.6287 / 1.0457 | 0.5896 / 0.9816 |
| 全 cosine | 1.6958 @ep30 | 1.2340 @ep9 | 1.0091 @ep20 | 0.9682 / 1.5317 | 0.6560 / 1.0967 | **0.5299 / 0.9000** |
| hybrid（`none,none,cosine`） | 1.5925 @ep29 | 1.1586 @ep17 | 1.1075 @ep20 | 0.9448 / 1.4591 | 0.6290 / 1.0472 | 0.5931 / 1.0024 |

按事先写下的判读标准：hybrid 的 ① 与固定 lr **完全一致**（同种子、同数据：Parent 测试 0.9448 / 1.4591 逐位相同），
② 只差 0.0035（1.1586 vs 1.1551，来自 CUDA 的非确定性）；但 ③ 单独退火**没有**拿到 cosine 的收益——
最终 MAE 0.5931 反而略差于固定 lr 的 0.5896，离全 cosine 的 0.5299 很远。所以**两段收益不可叠加**：
③ 的退火收益依赖 ①② 也用 cosine 得到的更平滑的权重。此外 hybrid ③ 的最优点同样落在最后一轮
（ep20，1.1075 仍在下降），说明 20 个 epoch 对该阶段偏少，与 §11.3 的观察一致。

结论：要最好的绝对精度就用 `--lr-scheduler cosine`（三阶段统一）；`none,none,cosine` 已从 README 的推荐里移除，
只保留为“可逐阶段指定”的能力演示。

### 11.8 满量 30/30/20：S3（4 通道）与 S4（7 通道）

§11.4 的 `3/3/2` 只证明链路通。把同一份超参（30/30/20、seed 42、`lr_scheduler none`、`batch_size 8`、
`num_workers 0`）原样用到 S3/S4，两张卡各跑一个：

```bash
ms-hto train --data-root train_data/s3 --scope level3 --output outputs/level3_full30 --device cuda
ms-hto train --data-root train_data/s4 --scope level4 --output outputs/level4_full30 --device cuda
```

02:41:55 同时启动，S3 于 03:35:32、S4 于 03:36:53 结束（**53.6 / 55.0 分钟**，与 S2 满量的 49.6 分钟同量级）。

| level | ① global 最优 val | ② local 最优 val | ③ conditional 最优 val | 测试 Parent | 测试 Parent+Refiner | 测试完整 |
|---|---|---|---|---|---|---|
| S2（`none`，§11.2） | 1.5925 @ep29 | 1.1551 @ep17 | 1.0802 @ep19 | 0.9448 / 1.4591 | 0.6287 / 1.0457 | **0.5896 / 0.9816** |
| S3（4 通道） | 1.4696 @ep30 | 1.0181 @ep27 | 1.0133 @ep16 | 1.0509 / 1.4873 | 0.7229 / 1.0242 | **0.7173 / 1.0187** |
| S4（7 通道） | 2.3576 @ep30 | 1.8681 @ep20 | 1.8413 @ep20 | 1.7746 / 2.3823 | 1.3592 / 1.8627 | **1.3467 / 1.8472** |

表中每格为 MAE / RMSE（K，3000 个测试样本）；「Parent」评 `best_global.pt`，「Parent+Refiner」评
`best_local_pretrain.pt`，「完整」评 `best_ms_hto.pt`（`test_metrics*.json`）。

误差分布与输入盲基线（盲基线 = 预测每个样本自身的空间均值，本轮用 h5py 重算测试集 3000 样本）：

| level | 最大绝对误差 | 逐样本 MAE p50 / p99 | 最差样本 MAE | 热点温度误差 p50 / p95 | 盲基线 MAE / RMSE | 模型 / 盲基线 |
|---|---|---|---|---|---|---|
| S2 | 15.97 K | – | – | – | 10.159 K / – | 17.2× |
| S3 | 12.00 K | 0.664 / 1.708 | 2.748 K | −0.063 / 1.118 K | 7.967 / 10.251 K | 11.1× |
| S4 | 15.85 K | 1.197 / 4.190 | 9.705 K | −0.074 / 2.501 K | 7.757 / 10.044 K | 5.76× |

读法与要点：

1. **误差随输入通道数单调上升**：0.5896（3 通道）→ 0.7173（4 通道，+21.7%）→ 1.3467 K（7 通道，+128%）。
   S4 不只是均值更差，分布也更重尾：逐样本 MAE 的 p99 为 4.19 K、最差样本 9.71 K，而 S3 只有 1.71 K / 2.75 K。
2. **Refiner 仍是主要收益，条件分支在 S3/S4 上几乎失效**：Parent → Parent+Refiner 的测试 MAE 分别降
   −31.2%（S3 1.0509 → 0.7229）与 −23.4%（S4 1.7746 → 1.3592）；但再加条件分支只再降 0.8% / 0.9%
   （→ 0.7173 / → 1.3467），而 S2 上是 −6.2%。条件分支的作用是把 Parent 的低频场注入 Child，
   S3/S4 的 Parent 本身更差（1.05 / 1.77 K），可注入的信息量不足，这与 §11.2 的结论一致：
   **Parent 的质量决定条件分支的上限**。
3. **两个 run 的 ① 都停在最后一轮**（1.4696@ep30、2.3576@ep30，曲线仍在下降），S4 的 ③ 也是末轮最优
   （1.8413@ep20）。所以 S3/S4 目前的瓶颈是**训练预算**而非结构：按 S2 的 A/B（§11.3），下一步应先换
   `--lr-scheduler cosine` 并把 `epochs_global` 加到 40–60，再谈改结构。
4. 绝对值仍远好于盲基线（S3 11.1×、S4 5.76×，与 S2 的 17.2× 同量级），说明「全局 FNO Parent +
   局部 Patch-UNet Refiner + 条件注入」这套结构对 4/7 通道档位同样成立，不只是 S2 的特例。

### 11.9 跨 level 的另一半：S5 留出集（跨 case 而非跨 channel）

上表的 5.76–17.2× 都是**同一 case 内的插值**（训练与测试同属一个 case 的同一温区）。S5 是
held-out 档位，5 个 case 的 `T` 均值跨 319.6–392.3 K，只能按 case 留一评估
（`ms-hto few-shot`，见 [`docs/s5_few_shot_report.md`](s5_few_shot_report.md)）：

| 口径 | 测试 MAE | 相对盲基线 |
| --- | --- | --- |
| S2/S3/S4 满量（同 case 插值） | 0.590 / 0.717 / 1.347 K | 好 5.8–17.2× |
| S4 满量权重零样本评 S5（`outputs/s5_zeroshot_baseline.json`） | 15.363 K | 差 3.1× |
| S5 leave-one-case-out 微调（5 组，最好 S4 warm start 23.19 K） | 23.19–30.49 K | 差 4.6–6.1× |
| 盲基线（每样本自身空间均值） | 4.994 K | — |

也就是说：**同 case 插值已经可用，跨 case 的绝对温区还没有迁移过去**——§11.8 的 0.59–1.35 K
不能外推成「换一个没见过的 case 也能用」。误差分解（`outputs/s5_bias_diagnostic.json`）显示
**20/25 个 fold（80%）里 `|bias| ≈ raw MAE`**（逐像素误差同号），把每个 fold 减掉一个常数后
MAE 从 29.49 → 13.40 K，说明模型主要丢掉的是「这个 case 在哪个温区」这一条标量信息，而不是场的形状。
### 11.10 误差归因：该动 Parent，还是换 Child 的算子？（2026-11-26 补充）

起因：想知道「把 Child 的 U-Net 换成 GNO / 更强的神经算子」是否值得。用满量 checkpoint 做了
三组零训练成本的诊断（脚本 `scripts/error_decomposition.py`、`scripts/condition_oracle.py`，
细节与完整表格见 [`docs/s2_model_diagnostics.md`](s2_model_diagnostics.md)）：

| 诊断 | S2 | S4 | 读数 |
| --- | --- | --- | --- |
| 误差功率在 `k<=1` / `k<=4` / `k>=13` 的占比 | 59.7% / 87.7% / 2.9% | 52.8% / 85.1% / 3.2% | 残差几乎全在低频，局部算子擅长的高频段没多少可修 |
| 误差在 patch 相位（mod 8）上的变异系数 | 1.94% | 2.18% | Hann 加权后拼接缝不是误差源 |
| 条件换真值（同权重前向）后的 MAE | 0.5896 → **0.4148 K** | 1.3467 → **0.7919 K** | 同一个 U-Net 只要条件准就能到 0.41/0.79 K |
| `r(bias_Parent, bias_Full)` | +0.846 | +0.948 | 完整模型的电平误差是从 Parent 继承的 |

顺带两个真跑的 A/B（都在 S2、同 seed 42）：

- **Child 上下文翻倍**（`patch 16/8 → 32/16`，2/2/2）：测试 MAE 1.121 → **1.030 K（−8.2%）**，
  RMSE 1.511 → 1.408 K。上下文的收益只有个位数，与「低频优先」的判断一致。
- **Parent 扩容**（`coarse 16→32 / width 32→48 / modes 6→12`，全局阶段 30 epoch，`lr_scheduler=none`）：
  val RMSE **1.5925 → 0.9577 K（−39.9%）**；配 **1 个 epoch** 的 Child 预训练、条件阶段完全没跑，
  测试已是 **MAE 0.4669 / RMSE 0.7696 K**（基线满量 30/30/20 为 0.5896 / 0.9816 K，**−20.8%**）。
  产物 `outputs/level2_parentbig/`。S4（7 通道）同配置的全局阶段 val RMSE **2.3576 → 2.0376 K（−13.6%）**，
  但只训 1 epoch Child 的端到端测试是 1.3839 K，比基线 1.3467 K 略差 —— S4 需要完整 30/30/20 才能定论
  （已跑满，见 §11.11：S2 0.4142 K、S4 1.3002 K；叠上全尺度条件注入后 0.3927 / 1.2314 K）。

结论：**当前性价比最高的动作是把 Parent 做强（分辨率/带宽/容量）并把条件注入路径加宽
（现在只在 4×4 bottleneck 用一个零初始化 1×1 conv 注入），而不是替换 Child 的算子族。**
GNO 在本数据集（固定 64×64 规则网格）既拿不到它的优势场景，也对不上误差所在的频段。

> 2026-11-30 补：上面这条是**推断**，现在有了实测——把 Child 真的换成图核网络
> （`--refiner-arch gno`，`configs/ic_thermbench_s2_gno.json`）跑满 30/30/20，
> 同一 test 集、同一标准器、同 seed 的对齐 A/B：测试 MAE **0.3858 → 0.4261 K（+10.4%）**、
> RMSE **0.6478 → 0.6435 K（−0.7%）**。分解开来是「**形状项 −6.0%（GNO 赢）、电平项 +78.5%
> （Parent 轨迹偏移，GNO 的 Parent test MAE 0.4782 → 0.5240 K）**」，所以 §11.10 的判断成立：
> 瓶颈在 Parent，不在 Child 的算子族。完整表格见
> [`docs/s2_gno_child_report.md`](s2_gno_child_report.md)。

### 11.11 P0'：把条件注入从 bottleneck 扩到全尺度（2026-11-26 补充）

§11.10 的结论是「加宽注入路径」，这一节把它做成开关并量化成本。新增 `ConditionInjection`
（FiLM 的逐通道 scale/shift + 32 维零初始化全局上下文向量），在 Child 的三个 decoder 尺度
（4×4 bottleneck / 半分辨率 / 全分辨率）注入**同一张** Parent 场（双线性缩放到该尺度）：

| 口径 | 注入点 | 条件参数 | 模型总参数（S2 / 3 通道） | 模型总参数（S4 / 7 通道） |
| --- | --- | --- | --- | --- |
| `bottleneck`（历史默认） | 仅 4×4 bottleneck，1 个零初始化 1×1 conv | 256 | 3,139,394 | 3,140,738 |
| `full`（P0'） | bottleneck + decoder2 + decoder1，每处 FiLM + 全局上下文 | 8,480 | 3,147,618 | 3,148,962 |

两种口径的差值都是 **+8,224 参数（+0.26%）**，条件参数 256 → 8,480。

用 `--condition-injection {bottleneck,full}` 选择（`train` 与 `few-shot` 都有；默认预设
`configs/ic_thermbench_s2.json` 在本轮 A/B 之后已切到 `"full"`，`MSHTO(...)` 与 CLI 的默认值仍是
`bottleneck` 以便旧 checkpoint 原位加载；实际取值会写进 `run_config.model.condition_injection`）。

两个设计约束都有测试兜底：

- **零初始化 ⇒ 阶段 ② 逐位不变**：`scale = 1 + 0`、`shift = 0`、`context = 0`，所以两种口径在
  初始化时都严格等于「无残差」，阶段 ② 的无条件预训练不受影响，只有阶段 ③ 解冻条件参数后
  才真正打开这条通道（`test_zero_initialized_condition_is_initially_noop` 对两种口径都断言，
  `ms-hto smoke` 也会跑一遍并检查）。
- **旧 checkpoint 仍可加载**：缺 `condition_injection` 字段时回退 `"bottleneck"` 并严格加载
  （`test_legacy_bottleneck_checkpoint_still_loads`）。

满量 30/30/20 的 2×2（S2 / S4 × `bottleneck` / `full`，`coarse 32 / width 48 / modes 12`，
同 seed 42）产物目录：

- `outputs/level2_parentbig_full/`（S2，`bottleneck`）
- `outputs/level2_parentbig_fullinj/`（S2，`full`）
- `outputs/level4_parentbig_full/`（S4，`bottleneck`）
- `outputs/level4_parentbig_fullinj/`（S4，`full`）

一个必须注意的实验细节：`full` 口径的 Child 参数更多，**权重初始化消耗的随机数不同**，于是
后续 DataLoader 的 shuffle 序列随之改变 —— 所以两种口径的 **Parent 阶段不是逐位相同**的
（`bottleneck` 口径的全局阶段与 §11.10 那次 `outputs/level2_parentbig/` 逐位一致，可作对照）。
因此 A/B 表里要同时列出各自的 Parent val RMSE，差值必须相对它来读。

**A/B 结果（2026-11-26 07:06 收工，四张卡各跑一个，全部 30/30/20）**

| level | 注入口径 | Parent 测试 MAE | ② best val RMSE | ③ best val RMSE | 测试 MAE | 测试 RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| S2 | `bottleneck` | 0.5387 K | 0.8195（ep24） | 0.8193（ep12） | 0.4142 K | 0.6983 K |
| S2 | `full` | 0.4969 K | 0.8017（ep15） | **0.7767（ep17）** | **0.3927 K（−5.2%）** | **0.6642 K（−4.9%）** |
| S4 | `bottleneck` | 1.4597 K | 1.8755（ep24） | 1.8570（ep20） | 1.3002 K | 1.8081 K |
| S4 | `full` | 1.4511 K | 1.8289（ep21） | **1.7511（ep20）** | **1.2314 K（−5.3%）** | **1.7100 K（−5.4%）** |

三点读数：

1. **`full` 在两个 level 上都赢**，幅度一致（MAE −5.2% / −5.3%），代价只有 +0.26% 参数，
   而且两个 level 的 Parent 测试误差只是小幅变化（0.5387→0.4969、1.4597→1.4511），
   所以差距不是「Parent 碰巧更好」带来的。
2. **历史口径下阶段 ③ 几乎是空转**：S2 的 ②→③ 只有 0.8195 → 0.8193（−0.02%），S4 −1.0%；
   换成 `full` 后才是 −3.1% / −4.3%。这正面解释了 §11.10 里「条件分支只带来 −6.2%」的现象：
   不是条件没用，是 **4×4 那一条通道太窄**，Child 看不到足够细的 Parent 结构。
3. 相对旧的满量基线（S2 0.5896 / S4 1.3467 K），本轮累计 **S2 −33.4%**、**S4 −8.6%**；
   其中「Parent 扩容 + 跑满 30/30/20」单独贡献 S2 −29.7%（0.5896 → 0.4142）、
   S4 −3.5%（1.3467 → 1.3002），剩下的 ~5% 来自条件通道 —— 这也和
   「S4 的 Parent 改善幅度本来就小（−13.6% vs S2 −39.9%）」一致。

同一批 checkpoint 上重跑 `scripts/condition_oracle.py --split test`（产物 `oracle_test.json`）：

| level / 口径 | Parent | 完整模型 | `oracle16` | `oracle32` |
| --- | --- | --- | --- | --- |
| S2 `bottleneck` | 0.5387 | 0.4142 | 0.4112 | 0.2139 |
| S2 `full` | 0.4969 | **0.3927** | 0.4288 | 0.2061 |
| S4 `bottleneck` | 1.4597 | 1.3002 | 0.6545 | 0.5121 |
| S4 `full` | 1.4511 | **1.2314** | 0.5369 | 0.4723 |

- **S2 的完整模型（0.3927）已经低于 `oracle16`（0.4288）**：16×16 这个带宽不再是上限。
  （注意 `oracle16` 是「真值 → 16×16 → 升采样」，它本身丢掉了 16×16 以上的信息；模型比它好，
  说明全尺度注入让 Child 能吃 16×16 以外的 Parent 结构。）
- **S4 仍远高于它的 `oracle16`（1.2314 vs 0.5369，2.3×）**，且 `bias_rms` 1.06 K、
  Parent / 完整模型的 per-sample 偏差相关 0.97 → 剩下的误差**还是 Parent 的电平误差**，
  不是注入带宽。下一步该动的是 Parent 的准确度（更多 epoch / cosine / 容量），不是继续加宽通道。
- 两边 `oracle32` 都还低得多（0.2061 / 0.4723），说明注入通道还有余量 —— 但它要靠**更准的 Parent**
  才能兑现，把真值换成 32×32 只是给出上限。

**结论与默认值**：`full` 在两个 level 上都是免费收益，因此把**默认预设**
`configs/ic_thermbench_s2.json` 的 `condition_injection` 切成 `"full"`；
`MSHTO(...)` 与 CLI 的默认值仍保留 `bottleneck`，这样 2026-11-26 之前产出的 checkpoint
（`model_config` 里没有该字段或写着 `bottleneck`）仍然原位加载、旧表格可以逐位复现
（`train --condition-injection bottleneck`）。这条默认值的取舍有测试钉住：
`test_default_config_selects_full_condition_injection`。



### 11.12 同参数量对照：3.15M（U-Net Child）vs 3.22M（GNO Child）（2026-12-02 补充）

「同参数量下别的方法怎么样」这个问题，本轮能回答的只有**框架内部**：两个 3.2M 档的模型
（同一份 S2 数据、同一 30/30/20 协议、同 `--level-branch`、同一 seed 42）在**同一个测试集**
上重跑 `scripts/ablation.py`（本次修复了 A 行，见 §10 第 6 条），把「基线 → Parent → +Child →
+条件」四段全部摊开：

| 变体 | 参数量 | MAE K | RMSE K | max abs K |
| --- | --- | --- | --- | --- |
| baseline：常数场（split 均值） | — | 16.586 | 19.808 | 63.68 |
| baseline：每样本空间均值 | — | 10.159 | 12.674 | 43.22 |
| A. Parent only（U-Net 这一轮的 Parent） | 2,668,706 | 0.478 | 0.772 | 12.50 |
| A. Parent only（GNO 这一轮的 Parent） | 2,668,706 | 0.524 | 0.815 | 13.71 |
| B. Parent + Child（无条件）· U-Net | 3,150,019 | 0.390 | 0.656 | 11.32 |
| B. Parent + Child（无条件）· GNO | 3,219,015 | 0.459 | 0.713 | 12.92 |
| C. 完整（+Parent 条件）· U-Net + `level_branch` | 3,150,019 | **0.386** | 0.648 | 11.01 |
| C. 完整（+Parent 条件）· GNO + `level_branch` | 3,219,015 | 0.426 | **0.643** | **10.18** |

（参数量按 `sum(p.numel())` 实算，cfloat 记 1，与 §2 同口径；两轮 Parent 都是
`width=48 / modes=12 / coarse_size=32` 再加 `level_head` 的 2,401，Child 分别是
481,313（U-Net，`full` 注入）与 550,309（GNO，C=128/L=4/R=1）。）

读数：

1. **同参数量下，C 行的差（+10.4% MAE）几乎全部由各自 A 行的差（+9.6%）带过来**：
   Child 相对自己 Parent 的增益是 −18.4%（U-Net 0.478→0.390）与 −12.4%（GNO 0.524→0.459），
   再叠加条件后是 −1.0% / −7.1%。也就是说**这一档参数里，换算子带来的差别小于换 Parent 带来的差别**。
2. GNO 的 RMSE（0.643 vs 0.648）与 max abs（10.18 vs 11.01 K）反而更好，MAE 差在电平项
   （`level_head_mae == level_mae`，见 `docs/s2_gno_child_report.md` §5）——「形状赢、电平输」
   在消融表里也能看到：GNO 的 ②→③ 增益（−7.1%）明显大于 U-Net（−1.0%）。
3. 两轮 A 行不同（0.478 vs 0.524）是 **Parent 相位 RNG 消耗差异导致 DataLoader shuffle 不同**
   （`docs/s2_gno_child_report.md` §8），因此比较 B/C 必须同时看各自的 A 行，不能跨轮直接相减。
4. 外部同参数量基线当时还是空白 —— 已在 **§11.13** 补上，结论是**零分解的全图 U-Net 反超**。

### 11.13 同参数量外部基线（零分解）：全图 U-Net 反超 MS-HTO（2026-12-02 补充）

§7 第 7 条从第一版就挂着「没和外部基线同参数量比较」。本轮把它补上：

- 模型 [`src/ms_hto/models/baselines.py`](../src/ms_hto/models/baselines.py)
- 单阶段训练 [`src/ms_hto/baselines.py`](../src/ms_hto/baselines.py)
- CLI [`scripts/train_baseline.py`](../scripts/train_baseline.py)

两个基线都**不做任何粗-细分解**：一次前向直接 `3 通道功率图 → 1 通道温度场`。

| 基线 | 结构 | 参数量 | 与 MS-HTO 的关系 |
| --- | --- | --- | --- |
| `fno_full` | 全分辨率 FNO：64×64 上直接做谱卷积，width 32 / modes 20 / 4 层 | 3,282,305（+4.2%） | Parent 的算子搬到全分辨率，模态数放大 3.3× |
| `unet_full` | 全图 3 尺度卷积 U-Net：base 80，`ConvBlock` 与 Child 同构 | 2,944,641（−6.5%） | Child 的算子铺满全图，去掉 patch 与 Parent |

协议与 Child 阶段逐项对齐：同一 train/val/test 划分、同一份 `compute_standardizer` 统计、
同一个归一化空间 MSE、`AdamW(1e-3, 1e-4)`、`batch_size=8`、每个 epoch 在 val（1200 样本）
上算 K 单位指标并按 val RMSE 留最优。**唯一的差别是只有一个训练阶段**，也没有 Parent 条件。

**S2 test（3000 样本）统一重跑 `scripts/level_ab_report.py`**（`outputs/level2_baseline_vs_mshto.json`）：

| 模型 | 参数量 | epoch 预算 | MAE K | RMSE K | 电平 MAE | 电平 RMSE | 形状 RMSE | max abs K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MS-HTO（U-Net Child + `level_branch`） | 3,150,019 | 30/30/20（Child 50 pass） | 0.3858 | 0.6478 | 0.1181 | 0.1633 | 0.6269 | 11.01 |
| **MS-HTO（同配置加到 60/20/20，§11.15）** | 3,150,019 | **60/20/20（Child 40 pass）** | **0.3595** | **0.6267** | **0.1027** | **0.1398** | **0.6110** | 11.04 |
| MS-HTO（GNO Child + `level_branch`） | 3,219,015 | 30/30/20 | 0.4261 | 0.6435 | 0.2108 | 0.2587 | 0.5892 | 10.18 |
| **`unet_full`（全图 U-Net）** | **2,944,641** | **60（单阶段）** | **0.2531** | **0.3927** | **0.0752** | **0.1002** | **0.3797** | **8.31** |
| `fno_full`（全分辨率 FNO） | 3,282,305 | 60（单阶段） | 0.3814 | 0.6222 | 0.1226 | 0.1685 | 0.5990 | 11.72 |

同一条 30-epoch 预算下的读数（`epoch030.pt` 快照，`outputs/level2_baseline_snapshot30_vs_mshto.json`）：

| 模型 | batch | MAE K | RMSE K | 电平 MAE | 形状 RMSE |
| --- | --- | --- | --- | --- | --- |
| `unet_full` | 8 | 0.3746 | 0.5314 | 0.1606 | 0.4896 |
| `fno_full` | 8 | 0.5373 | 0.7838 | 0.2566 | 0.7030 |
| `unet_full` | 32 | 0.5792 | 0.7970 | 0.1486 | 0.7712 |
| `fno_full` | 32 | 0.6553 | 0.9724 | 0.3240 | 0.8557 |

读数：

1. **零分解的全图 U-Net 在每一项上都赢 MS-HTO**：MAE −34.4%（0.3858→0.2531）、
   RMSE −39.4%（0.6478→0.3927）、形状 RMSE −39.4%（0.6269→0.3797）、max abs 11.01→8.31 K，
   **连专门做电平的 `level_head` 那一项也输**（电平 MAE 0.1181 → 0.0752）。
   而且它**参数更少**（2.94M vs 3.15M），30-epoch 预算下就已经赢（0.3746 / 0.5314）。
2. 所以 **「粗-细分解带来结构优势」这句话在本任务上不成立**。§11.10 的归因（Child 才是干活的那个、
   Parent 只是误差来源）在这里得到闭合验证：把 Child 的算子铺满全图、把 Parent 整个删掉，反而更好。
   Parent 的 16×16 粗解在 64×64 上是**信息瓶颈**，不是有用的归纳偏置。
3. **全分辨率 FNO 明显更差**（0.3814 / 0.6222，30-epoch 时 0.5373 / 0.7838）。把谱算子搬到 64×64、
   modes 从 6 放大到 20，只把 MAE 从 Parent 的 0.478 拉到 0.381，仍显著差于同参数量的卷积 U-Net。
   结合 §5.4 / §11.10 的频率分析（误差功率 87.7% 在 `k<=4`，误差是**低频偏置**而不是高频细节），
   可以判定：缺的不是「更宽的谱表达」，而是「功率图 → 热点位置」的**局部空间对应关系**，
   而这正是卷积的强项。
4. `batch=32`（未同步放大 lr）两个基线都明显变差（0.5792 / 0.6553），说明 lr 与 batch 需要同调；
   主表统一用 `batch=8`（与 Parent 阶段、与 MS-HTO 的 `batch_size` 一致）。
   这两个 bs32 run 在 epoch 39 / 34 被人为停止（GPU 让给主表），因此只引用它们的 **epoch030.pt**
   快照；目录里的 `best.pt` 是"截至停止时最优"，不要当成 60-epoch 结果引用。
5. 两个基线都**没有做 lr 调优**（固定 1e-3，与 MS-HTO 主实验同参），U-Net 在 epoch 49 取到 val 最优后
   仍有波动 —— 也就是说这个结论是「未调优的基线已经赢」，差距不是靠调参得来的。

复现：

```bash
python3 scripts/train_baseline.py --arch unet_full --scope level2 \
  --data-root train_data/s2 --output outputs/level2_baseline_unet_seed42 \
  --epochs 60 --snapshot-epochs 30 --batch-size 8
python3 scripts/train_baseline.py --arch fno_full --scope level2 \
  --data-root train_data/s2 --output outputs/level2_baseline_fno_seed42 \
  --epochs 60 --snapshot-epochs 30 --batch-size 8
python3 scripts/level_ab_report.py \
  --checkpoint outputs/level2_ab_level_seed42/best_ms_hto.pt \
  --checkpoint outputs/level2_gno_seed42/best_ms_hto.pt \
  --checkpoint outputs/level2_baseline_unet_seed42/best.pt \
  --checkpoint outputs/level2_baseline_fno_seed42/best.pt \
  --scope level2 --split test --json outputs/level2_baseline_vs_mshto.json
```

单卡耗时：`unet_full` 56.5 s/epoch、`fno_full` 47.2 s/epoch（batch 8，含每 epoch 的 val 评估约
再加 2–3 s），60 epoch ≈ 57 / 48 分钟，与 MS-HTO 满量 30/30/20 的 49.6 分钟同量级。

**局限**：单种子；只比了 S2；`unet_full` 没有做容量扫描（2.94M 是刻意对齐 3.15M 的点）；
基线只用了 MSE（没有 `level_branch` 那种显式分解损失，所以它的电平项误差是「顺带」学出来的）。
即便如此，方向是清楚的：**下一步的投入应该放在「全分辨率卷积主干 + 更细的容量/损失调优」，
而不是继续维护 Parent/Child 分解**。

#### 11.13.1 并行残差框架 `T = FNO(x) + UNet(x)`（2026-12-03 补充）

§11.13 说明「谱表达」与「局部卷积」各有所短，于是直接验证最朴素的融合：**两个分支并联、同读原始输入**，
`T = FNO(x) + UNet(x)`；与 MS-HTO 的「FNO Parent → U-Net Child」串联不同，两路互不看对方输出。

- 实现：[`ParallelFNOUNet`](../src/ms_hto/models/baselines.py)，`BASELINE_ARCHITECTURES` 第三项
- 默认配置（刻意对齐 3.15M）：FNO `width 20 / modes 8 / 4 层` + 全图 U-Net `base 80 / 3 尺度`
- `zero_init_residual=True`：把 U-Net 的 1×1 输出头零初始化，**初始模型严格等于纯 FNO**，
  残差分支从 0 开始学（与 `PatchRefiner.residual_head` 同一约定，有单测覆盖）
- 参数量 **3,151,682**，与 MS-HTO 的 3,150,019 差 **+0.05%**

同协议（60 epoch、batch 8、`AdamW(1e-3,1e-4)`、按 val RMSE 选点、seed 42）：

| 模型 | 参数量 | MAE K | RMSE K | 电平 MAE | 电平 RMSE | 形状 RMSE | max abs K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `unet_full` | 2,944,641 | **0.2531** | **0.3927** | **0.0752** | **0.1002** | **0.3797** | **8.31** |
| `fno_unet_parallel` | 3,151,682 | 0.3040 | 0.4601 | 0.0988 | 0.1310 | 0.4411 | 9.71 |
| MS-HTO（U-Net Child + `level_branch`） | 3,150,019 | 0.3858 | 0.6478 | 0.1181 | 0.1633 | 0.6269 | 11.01 |
| `fno_full` | 3,282,305 | 0.3814 | 0.6222 | 0.1226 | 0.1685 | 0.5990 | 11.72 |

读数（`outputs/level2_baseline_parallel_report.json`、`outputs/level2_baseline_parallel_seed42/`）：

1. **并联有效，但只到「中间水位」**：相对纯 FNO，RMSE 0.6222→0.4601（**−26.0%**）、形状 RMSE
   0.5990→0.4411（−26.4%）；相对 MS-HTO 全项更好（RMSE −29.0%、电平 MAE 0.1181→0.0988）。
   但**仍全面不如同构的纯 U-Net**（RMSE +17.2%、形状 RMSE +16.2%）。
2. **原因是容量被平分**：FNO(20/8/4) 只占 ~0.21M，剩下 ~2.94M 才给 U-Net——正好等于 `unet_full` 的总量，
   但 `unet_full` 的全部 2.94M 都在「功率图→热点」这条通路上；并行框架里 FNO 分走了预算却不提供该能力。
   电平项能赢 MS-HTO（0.0988 vs 0.1181）也印证 FNO 的全局谱卷积确实在**低频/电平**上有用，
   但它补不上高频局部对应的容量缺口。
3. **收敛**：val RMSE 30 epoch 时 0.6133、60 epoch 最优 0.5063（epoch 59），**后 30 epoch 又降 17.4%**，
   尾 10 epoch 相对波动 8.08%。同为 60 epoch 的 `fno_full` / `unet_full` 分别是 8.59% / 7.99%，
   且三者最优 epoch 都在 49–60（`fno_full` 取在第 60 epoch，即仍未到顶）——**60 epoch 也不够**。
   说明若要走这条路线，`--epochs` 应显著大于 60 并配 `cosine`，或先给 U-Net 分支加容量
   （`unet_base_channels=96` 起）再谈融合；单纯加大 FNO 分支无益。

```bash
python3 scripts/train_baseline.py --arch fno_unet_parallel --scope level2 \
  --data-root train_data/s2 --output outputs/level2_baseline_parallel_seed42 \
  --epochs 60 --snapshot-epochs 30 --batch-size 8 --seed 42
```

#### 11.13.2 并行残差的容量再分配：把预算还给 U-Net（2026-12-03 补充）

§11.13.1 把劣势归因于「容量被平分」，但这个解释必须先证伪两个混淆因素，否则
「融合无用」只能是猜测：

- **H1（容量）**：给 U-Net 更多容量、只给 FNO 极小分支，劣势是否消失？
- **H2（初始化）**：`zero_init_residual=True` 让 U-Net 分支从 0 起步，是不是拖慢了它？

四个 60-epoch run（同协议、seed 42、`--lr-scheduler none`，全部在 `outputs/` 下）：

| run | FNO 分支 | U-Net base | 参数量 | MAE K | RMSE K | 电平 MAE | 形状 RMSE | max abs K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `level2_baseline_parallel_seed42`（§11.13.1 原配置） | 20/8/4（0.207M） | 80 | 3,151,682 | 0.3040 | 0.4601 | 0.0988 | 0.4411 | 9.71 |
| `level2_parallel_rebal_seed42`（H1：同预算再分配） | 16/8/2（0.066M） | 82 | 3,159,998 | **0.2768** | **0.4067** | **0.0696** | **0.3962** | **7.10** |
| `level2_parallel_plus5pct_seed42`（H1 加强：U-Net 拿满） | 16/8/2（0.066M） | 84 | 3,312,562 | 0.2810 | 0.4142 | 0.0724 | 0.4023 | 7.24 |
| `level2_parallel_nozeroinit_seed42`（H2：关掉零初始化） | 16/8/2（0.066M） | 84 | 3,312,562 | 0.3359 | 0.4829 | 0.0847 | 0.4705 | 9.31 |
| `unet_full`（纯 U-Net 上界） | — | 80 | 2,944,641 | 0.2531 | 0.3927 | 0.0752 | 0.3797 | 8.31 |

读数（`outputs/level2_parallel_rebalance_report.json`）：

1. **H1 成立但只能补掉大部分缺口**：同预算把 FNO 从 0.207M 砍到 0.066M、U-Net 从 base 80 提到 82，
   RMSE 0.4601→**0.4067（−11.6%）**、MAE −8.9%、max abs 9.71→7.10 K。这确认了 §11.13.1 的归因，
   但也说明**即使按最有利的方式分配，并行残差仍输给纯 U-Net（+3.6% RMSE）**。
2. **再给预算也没用**：把总量加到 3,312,562（比 `unet_full` 多 12.5%，U-Net 分支 base 84 已**大于**
   `unet_full` 的 80），RMSE 仍 0.4142——**没有比 base 82 更好**。也就是说 FNO 分支不是「容量不够」，
   而是**在 U-Net 已经覆盖的函数空间里重复支付**：它能贡献的只剩电平项，而电平项（0.0696）纯 U-Net
   本来就能做到 0.0752，残差融合没有新增可达区域。
3. **H2 被证伪**：同样 3,312,562 参数，关掉零初始化反而 **RMSE 0.4142→0.4829（+16.6%）**，
   且训练早期出现 val RMSE 2.14 K 的尖峰（`history.csv` 第 25 epoch）。零初始化是**帮助**而非负担，
   §11.13.1 的读数不需要打折扣。
4. **容量解释与「谱先验有用」并不矛盾**：并行残差的电平 RMSE 0.0696 优于 MS-HTO 的 0.1633 与
   `fno_full` 的 0.1685，说明 FNO 的全局谱卷积确实擅长低频；但 S2 上 59.1% 的信号能量在电平、
   而**误差的 94.9% 在形状项**（0.3962²/0.4067²），融合把钱花在了已经够用的那一半。

结论：并行残差路线在 S2 上**到此为止**——不是实现 bug（单测覆盖输出相加、零初始化、配置往返），
而是「FNO 的谱先验 ⊂ U-Net 已能表达的函数类」；要继续挖融合收益，得换成 U-Net 表达不了的
结构先验（例如直接在物理算子层面耦合，而不是输出场相加）。

```bash
# H1：同预算再分配
python3 scripts/train_baseline.py --arch fno_unet_parallel --scope level2 \
  --data-root train_data/s2 --output outputs/level2_parallel_rebal_seed42 \
  --epochs 60 --snapshot-epochs 30 --batch-size 8 --seed 42 \
  --width 16 --modes 8 --layers 2 --base-channels 82
# H1 加强：总量 +5%，U-Net base 84 拿满（关掉零初始化即为 H2 对照组，见 /tmp 脚本写法）
python3 scripts/train_baseline.py --arch fno_unet_parallel --scope level2 \
  --data-root train_data/s2 --output outputs/level2_parallel_plus5pct_seed42 \
  --epochs 60 --snapshot-epochs 30 --batch-size 8 --seed 42 \
  --width 16 --modes 8 --layers 2 --base-channels 84
```

### 11.14 30/30/20 到底收敛了吗？（2026-12-03 核查）

在继续加模型之前先回头查账：**现有 `outputs/` 里的满量 30/30/20 run，各阶段是否真的收敛？**
做法是对每个 run 的 `history.csv` 逐 stage 统计三个量——最优 epoch 位置、尾窗（最后 25% epoch）
的相对跨度 `(max−min)/min`、以及「最后一 epoch 相对尾窗均值的变化」。

| stage | 预算 | 最优 epoch 分布 | 尾窗相对跨度 | 判定 |
| --- | --- | --- | --- | --- |
| `global`（Parent 单独预训练） | 30 | **全部落在 27–30/30** | 3.5% – 25.9%（`cosine` 例外：0.31%） | **未收敛**，且部分 unstable |
| `local_pretrain`（Child 预训练） | 30 | 9–27/30 | 0.44% – 1.45% | **已收敛**（个别 run 尾部轻微过拟合） |
| `conditional`（条件分支） | 20 | 12–20/20 | 0.10% – 1.46% | **已收敛**，后段基本平坦 |

关键读数：

1. **Parent（`global`）是唯一的短板**：13 个 run 里最优 val RMSE 无一例外出现在**最后 4 个 epoch（27–30/30）**，
   即 30 epoch 时模型仍在下降。尾窗跨度普遍 3.5%–9%，`level4_ab_level_seed42` 甚至到 **25.9%**
   （best 1.7069 @ ep27，最后一 epoch 反弹到 2.2065，`lastN_gain = −14.35%`）。
   这说明 **Parent 的 30 epoch 既不够、也不稳**，而 Parent 的误差会作为条件传进 Child。
2. **`local_pretrain` 已经收敛**，尾窗跨度全都 < 1.5%，最优 epoch 中位数在 17–24；继续训练收益很小，
   部分 run 末尾轻微上翘（`lastN_gain` 为负），是过拟合而非欠拟合。
3. **`conditional` 已经收敛**（尾窗 ≤ 1.5%，且 `conditional` 的 best 常在第 20 epoch，
   但相对尾窗均值只再涨 0.1–0.8%），继续加 epoch 的边际收益 < 1%。
4. **`cosine` 能显著压平 Parent 的尾巴**：`level2_full30_cosine` 的 `global` 尾窗跨度只有 **0.31%**
   （`none` / `hybrid` 同配置是 7.3%），代价是 best 出现在第 30 epoch——即「还在降但降得很有规律」。
5. 外部佐证（三个单阶段基线，60 epoch）：`fno_unet_parallel` 从 30 → 60 epoch，val RMSE
   0.6133 → 0.5063（**−17.4%**），而 60 epoch 尾 10 epoch 仍有 **8.08%** 波动；`fno_full` 8.59%
   （最优就在**第 60 epoch**）、`unet_full` 7.99%（最优第 49）。即 **30 epoch 明显偏短，60 epoch
   也未见顶**——这与 Parent 30 epoch 未收敛是同一个现象：S2 上 1e-3 固定 lr 的收敛速度就是这么慢。

**结论与建议（不改现有结论的前提）**：

- 已发布的 30/30/20 数字应标注为「**Parent 未完全收敛下的结果**」，而不是「充分训练后的上限」；
  但 Child 与条件阶段已收敛，所以「Child 不是瓶颈、Parent 是」的定性和 §11.10/§11.13 的结论**不受影响**——
  因为即使给 Parent 更多 epoch，§11.13 里全图 U-Net 的优势来源（去掉分解）依然成立。
- 若要把 S2 的绝对指标再压一档：Child 可以缩到 ~20/12，因为 `local_pretrain`/`conditional` 早就收敛，
  多给的 epoch 只是过拟合预算。Parent 该给多少 epoch、`cosine` 到底值不值，**已在 §11.15 实测并修正**：
  60 epoch + `none` 最好，`cosine` 只压平曲线不降 RMSE。

### 11.15 把建议落地：60/20/20 实测（2026-12-03 补充）

§11.14 的建议必须自己先验证一遍，否则「Parent 没训够」会变成一句万能的托辞。做法是**只改预算**：
模型/超参/数据/seed 与 `outputs/level2_ab_level_seed42` 逐项相同（`coarse 32 / width 48 / modes 12 /
`condition_injection=full` / `level_branch` / λ=1 / batch 8 / AdamW(1e-3, 1e-4) / seed 42），
只把 30/30/20 换成 **60/20/20**，并同时跑 `none` 与 `cosine` 两条 lr 轨迹：

```bash
ms-hto train --scope level2 --data-root train_data/s2 \
  --output outputs/level2_e60_l20_c20_none_seed42 --device cuda:0 \
  --coarse-size 32 --width 48 --fno-modes 12 --unet-base-channels 32 \
  --condition-injection full --level-branch --level-loss-weight 1.0 \
  --batch-size 8 --seed 42 --epochs-global 60 --epochs-local-pretrain 20 \
  --epochs-conditional 20 --lr-scheduler none        # 另一条：--lr-scheduler cosine
```

**S2 test（3000 样本，`outputs/level2_e60_vs_30_report.json`）**：

| 预算 / lr | 参数量 | MAE K | RMSE K | 电平 MAE | 电平 RMSE | 形状 RMSE | max abs K | 相对 30/30/20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30/30/20 `none`（已发布） | 3,150,019 | 0.3858 | 0.6478 | 0.1181 | 0.1633 | 0.6269 | **11.01** | — |
| **60/20/20 `none`** | 3,150,019 | **0.3595** | **0.6267** | **0.1027** | **0.1398** | **0.6110** | 11.04 | **MAE −6.8% / RMSE −3.3%** |
| 60/20/20 `cosine` | 3,150,019 | 0.3506 | 0.6520 | 0.0943 | 0.1570 | 0.6328 | 13.12 | MAE −9.1% / RMSE **+0.6%** |

分阶段收敛读数（`history.csv`，尾窗 = 最后 25% epoch 的相对跨度）：

| 预算 / lr | `global` best | 尾窗 | `local_pretrain` best | 尾窗 | `conditional` best | 尾窗 |
| --- | --- | --- | --- | --- | --- | --- |
| 30/30/20 `none` | 0.8981 @ 29/30 | 6.66% | 0.7691 @ 27/30 | 1.32% | 0.7599 @ 15/20 | 0.93% |
| 60/20/20 `none` | **0.8399 @ 59/60** | 4.03% | **0.7434 @ 10/20** | 0.90% | 0.7356 @ **1**/20 | 0.77% |
| 60/20/20 `cosine` | 0.8710 @ 50/60 | **0.78%** | 0.7803 @ 17/20 | 0.20% | 0.7761 @ 20/20 | 0.17% |

读数：

1. **加 epoch 确实有效，但只有 −3.3% RMSE**：Parent 从 0.8981 → 0.8399（−6.5%）带动
   `local_pretrain` 0.7691 → 0.7434（−3.3%）、最终 val 0.7666 → 0.7366；测试端 MAE −6.8%、RMSE −3.3%。
   收益主要落在**电平项**（电平 MAE −13.0%、电平 RMSE −14.4%），形状项只 −2.5%——
   与 §11.10「Parent 的误差主要是低频/电平」完全一致。
2. **60 epoch 的 Parent 仍未收敛**：`none` 的最优 epoch 是 **59/60**（不是某个中间点），尾窗还有 4.03%。
   即「Parent 该给更多 epoch」这个判断是对的，但**边际收益很薄**——翻倍的 Parent 预算只换来 3% 的端到端 RMSE。
   这也把 §11.13 的结论彻底钉住：哪怕 Parent 训到收敛，MS-HTO 仍落后 `unet_full`（0.6267 vs 0.3927，**1.60×**）。
3. **`cosine` 不该用于这一段**：它确实把尾窗从 4.03% 压到 0.78%（§11.14 的观察可复现），
   MAE 也更好（0.3506），但 **RMSE 反而变差（0.6520 vs 0.6267）、max abs 从 11.04 涨到 13.12**。
   lr 退到 5% 以后少量大误差样本不再被压，`RMSE` 对尾部敏感，于是「曲线更平滑」≠「指标更好」。
   而且 `local_pretrain` 在 `cosine` 下已经**明显变差**（0.7803 vs 0.7434）：patch 级预训练只跑 20 epoch，
   过早退火等于没训够。
4. **条件阶段几乎没有贡献**：`none` 下 `conditional` 的 best 出现在 **第 1 个 epoch**（0.7356），
   之后 20 个 epoch 都在 0.7356–0.7474 之间平着走。这不是「收敛」，而是**这一段没有可学的增量**——
   Parent 变好、Child 预训练变好之后，条件微调能做的只剩噪声。这解释了为什么「加 Child epoch」从来没
   带来过收益（§11.14 第 2/3 条），也说明**该改的是结构，不是预算**。
5. **代价**：单卡 60/20/20 约 **55–60 分钟**（Parent 60×~10 s + Child 40×~50 s，与 30/30/20 的 49.6 分钟同量级），
   只为 3.3% 的 RMSE。要复现 S2 的最好 MS-HTO 数字，用这条命令而不是默认配置。

**给后续实验的修正建议**（替代 §11.14 末尾那条）：

- 想在 S2 上压绝对值：`--epochs-global 60 --lr-scheduler none`，Child 保持 20/20 即可（再少也行）；
  **不要**对 Child 阶段用 `cosine`，也别指望条件阶段能救。
- 想验证「分解本身有没有用」：不必再靠加 epoch，因为 §11.13 的 2.94M 全图 U-Net 在同样甚至更少预算下
  已经赢了 1.6 倍；下一步该做的是把 Parent 的「电平预测」直接交给一个全分辨率卷积主干（去掉 patch 分解）。



### 11.16 Parent 再加到 100 epoch：收益基本耗尽（2026-12-04 补充）

§11.15 的结论是「60 epoch 的 Parent 仍在降，但只换来 −3.3% RMSE」。自然的追问是**再翻一倍会不会有事**。
做法照旧只改一个量：把 `--epochs-global` 从 60 提到 **100**（Child 保持 20/20），其余（`coarse 32 /
width 48 / modes 12 / condition_injection=full / level_branch / λ=1 / batch 8 / AdamW(1e-3,1e-4) /
seed 42`）逐项不变，`none` 与 `cosine` 各跑一条。

```bash
ms-hto train --scope level2 --data-root train_data/s2 \
  --output outputs/level2_e100_l20_c20_none_seed42 --device cuda:0 \
  --coarse-size 32 --width 48 --fno-modes 12 --unet-base-channels 32 \
  --condition-injection full --level-branch --level-loss-weight 1.0 \
  --batch-size 8 --seed 42 --epochs-global 100 --epochs-local-pretrain 20 \
  --epochs-conditional 20 --lr-scheduler none        # 另一条：--lr-scheduler cosine
```

**可复现性先过关**：因为 seed 与全部超参不变，100 ep run 的 Parent 前 60 个 epoch 应与 60 ep run
**逐位相同**。实测 `max |val_rmse(60ep,ep≤60) − val_rmse(100ep,ep≤60)| = 0.0 K`（60/60 个 epoch 完全重合），
所以下面两条曲线的差别只来自「多出的 40 个 epoch」。

**Parent 阶段（`global`，val RMSE K）**：

| 预算 / lr | best | 出现位置 | 尾窗跨度 | 最后 10 轮最优 | 备注 |
| --- | --- | --- | --- | --- | --- |
| 30/30/20 `none` | 0.8981 | ep 29/30 | 6.66% | — | 最优在倒数第二轮 |
| 60/20/20 `none` | 0.8399 | ep 59/60 | 4.03% | 0.8399 | 最优在倒数第二轮 |
| **100/20/20 `none`** | **0.8246** | **ep 98/100** | 6.58% | 0.8246 | 最优仍在倒数第三轮 |
| 60/20/20 `cosine` | 0.8710 | ep 50/60 | 0.78% | — | 曲线平但更高 |
| 100/20/20 `cosine` | 0.8431 | ep 74/100 | 0.65% | — | 尾窗最平，但 best 更高 |

读数：

1. **Parent 从 60 → 100 只多降 1.8%**（0.8399 → 0.8246），远小于 30 → 60 的 6.5%。
   对 lr 恒为 1e-3 的 AdamW 来说，这条曲线已经进入「抖动下降」段：尾窗跨度 6.58%（比 60 ep 的 4.03% 还大），
   说明**每次刷新最优都靠运气式的单轮波动**，而不是稳定收敛。
2. **「最优 epoch = 最后一轮/倒数第二轮」在三档预算里全部成立**（29/30、59/60、98/100）。
   这条规律本身就是结论：**瓶颈不是 epoch 数，而是固定 lr 让它无法收敛到稳定点**。
   继续加到 200 ep 的预期收益可以用 30→60（−6.5%）→ 60→100（−1.8%）的趋势外推：
   边际收益按 ~1/3 递减，200 ep 大约只能再拿到 0.6%。
3. **`cosine` 在大预算下仍然不划算**：它把尾窗压平，但 best 值本身更高（60 ep: 0.8710 vs 0.8399）。
   退火曲线在 Parent 这种「还需要大步走」的阶段等于提前刹车，§11.15 第 3 条在 100 ep 上重复出现。

### 11.17 S4（7 通道）上再加 `level_branch`：1.2314 → 1.1284 K（2026-12-07 补充）

§11.8 的 S4 满量读数是 1.3467 K（旧 Parent 16/6/32），§11.11 把 Parent 扩容 + `full` 注入后降到
**1.2314 K**，但那两条都**没有** `level_branch`。`level_branch` 在 S2 上是标配（§11.10），
可在 S4 上从未在同一配置下验证过「加了会不会更好」。本轮把 **S2 现役配置原样搬到 S4** 跑满 30/30/20：

```bash
ms-hto train --data-root train_data/s4 --scope level4 \
  --output outputs/level4_ab_level_seed42 --device cuda \
  --coarse-size 32 --patch-size 16 --patch-overlap 8 --width 48 --fno-modes 12 \
  --unet-base-channels 32 --patch-batch-size 32 \
  --condition-injection full --level-branch --level-loss-weight 1.0 \
  --batch-size 8 --seed 42 --epochs-global 30 --epochs-local-pretrain 30 \
  --epochs-conditional 20 --lr-scheduler none
```

**S4（7 通道、15000 帧、3000 测试样本）目前全部读数**：

| 产物 | Parent 配置 | 条件注入 | `level_branch` | 预算 | test MAE | test RMSE | max abs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `level4_short` | 16 / 6 / w32 | `bottleneck` | 否 | 3/3/2 | 2.1282 | 2.8468 | 21.95 |
| `level4_full30` | 16 / 6 / w32 | `bottleneck` | 否 | 30/30/20 | 1.3467 | 1.8472 | 15.85 |
| `level4_parentbig` | 32 / 12 / w48 | `bottleneck` | 否 | 30/**1**/1 | 1.3839 | 1.9044 | 17.19 |
| `level4_parentbig_full` | 32 / 12 / w48 | `bottleneck` | 否 | 30/30/20 | 1.3002 | 1.8081 | 16.57 |
| `level4_parentbig_fullinj` | 32 / 12 / w48 | `full` | 否 | 30/30/20 | 1.2314 | 1.7100 | 16.13 |
| **`level4_ab_level_seed42`** | 32 / 12 / w48 | `full` | **是** | 30/30/20 | **1.1284** | **1.5832** | 18.05 |

读数：

1. **`level_branch` 在 S4 上同样有效**：MAE **1.2314 → 1.1284（−8.4%）**、RMSE **1.7100 → 1.5832（−7.4%）**，
   参数只 +1,344（3,150,019 → 3,151,363，全部来自 7 通道的 `input_projection`）。S2 上同一步是 −6.2%（§11.10），
   即**分解在 7 通道档位上不但没坏，收益还略大**。
2. **但收益的构成与 S2 完全相反**：S2 上 `level_branch` 主要修**电平**（电平 MAE 0.1181 → 0.1027），
   S4 上电平项反而**变差**（0.7346 → 0.8503），收益全部来自**形状项**（0.9723 → 0.7210）。
   原因是 S4 的 Parent 电平本身就不准（Parent test MAE 1.4511 K、`bias_rms` 1.06 K）：
   把均值从场分支剥离后，电平头在没有足够信息时会把误差「锁死」，而场分支只管形状、反而更专注。
3. **误差结构完全不同**：`dc_share` **0.585**（S2 只有 0.064）→ S4 的**近 6 成误差在电平**。
   对照 `oracle16`（真值 → 16×16 → 上采样）0.5369，1.1284 仍是天花板的 **2.1×**；
   而 S2 的 0.3927 已经**低于**自己的 `oracle16`（0.4288）。两侧的瓶颈不是同一个东西。
4. **仍未收敛，且 Parent 曲线不稳定**：`global` best 1.7069 出现在 **ep27/30**、末轮反弹到 2.2065
   （尾窗 29.3%）——`level_branch` 把 Parent 的目标改成「残差 MSE + 电平 MSE」，两者在 S4 上的量级
   不匹配时曲线会抖；`local_pretrain` / `conditional` 的尾窗只有 0.70% / 0.42%，即**后两段是收敛的**。
   S4 上还没试过 `cosine` 或更长预算，`level_loss_weight` 也没扫过。

**缺口（必须写明的限制）**：S4 上**没有任何参数对齐的基线**——`unet_full` / `fno_full` /
`sau_fno` / `fno_unet_parallel` 一次都没在 S4 上跑过（S2 上做的 §11.13 对照没有跨 level 复现）。
所以「S4 上 MS-HTO 的 1.1284 K 算好还是算差」目前只能对**盲基线**（7.757 K，好 6.9×）和
**自己的 oracle 天花板**（0.5369 K，差 2.1×）作答，**不能**说「分解在 S4 上仍/不再必要」。
要回答后者，需要把 `--arch unet_full --base-channels 83` 与 `--arch sau_fno` 在同一份 S4 数据上各跑一次。

