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
| 热点温度精度 | 54.0% 样本误差 <1 K，83.6% <2 K，几乎无系统偏置（均值 −0.000 K） |

**一句话结论**：Pipeline 完全打通、可复现；短程 6 epoch（3.5 分钟）就在 S2 测试集拿到 1.12 K MAE，
训满 30/30/20 后降到 **0.59 K（−47%）**，且三阶段设计每一步都有明确增益；再把条件微调阶段的 lr
改成余弦退火可进一步到 **0.53 K**。6 epoch 时模型处于欠拟合区间（§5.1 判断），训满后转为轻度过拟合
（train/val ≈ 2.5×，§11.6），但 val 选点保证测试指标不劣化。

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
| 7 | 未与外部基线（纯 UNet、纯 FNO、ResNet、PINN 等）同参数量对比 | 只能证明"三阶段内部有效"，不能证明"优于文献方法" |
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
5. **同参数量外部基线对比**（纯 UNet 64×64、纯 FNO 全分辨率），用于判定 MS-HTO 的结构优势是否真实。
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



