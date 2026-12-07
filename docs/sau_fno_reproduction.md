# SAU-FNO 复现与对照（DAC 2025）

本文档记录 SAU-FNO 在 **IC-ThermBench S2（level2）** 上的复现口径、与论文的逐条
对照、与 MS-HTO / 其它同参数量基线的差异，以及复现时必须自己拍板的几处
「论文没写清楚」的细节。

## 1. 为什么要复现它

论文：Z. Huang, H. Wang, W. Yang, M. Tang, D. Xie, T.-J. Lin, Y. Zhang,
W. W. Xing, L. He, **"Self-Attention to Operator Learning-based 3D-IC Thermal
Simulation"**, DAC 2025, [arXiv:2510.15968v2](https://arxiv.org/abs/2510.15968)。

选它做外部对照的理由是**同赛道、同问题形态**，不是随便找个 FNO 变体：

| 维度 | 论文 | 本仓库 S2 |
| --- | --- | --- |
| 任务 | 3D-IC 稳态热仿真（功率图 → 温度场） | 同 |
| 网格 | 高保真 64×64，低保真 40×40 | 64×64 |
| 求解器 | MTA（FDM 类） | 数据自带（同一批仿真） |
| 判据 | RMSE / MAPE / Max（结温）/ Mean | RMSE / MAE / max abs（K） |

也就是说，它是「FNO + 卷积补救 + 注意力」这条路线的**最新代表**，正好对应我们
一直在争论的那件事：**粗-细分解（MS-HTO 的 Parent→Child）到底是不是必要的**。
SAU-FNO 的答案是「不需要分解，把 U-Net 塞进每个谱层里，最后加一层注意力」。

## 2. 论文架构与实现的逐条对照

论文结构（Fig. 1 / Eq. 7–11）：

```
a(x) --P--> [L 个 Fourier 层] --> [M 个 U-Fourier 层] --> 自注意力块 --Q--> T(x)

    纯 Fourier 层 (Eq. 6)：v <- σ(K v + W v)
    U-Fourier 层  (Eq. 8)：v <- σ(K v + U v + W v)
```

| 论文 | 本仓库实现 | 说明 |
| --- | --- | --- |
| 提升 `P` | `SAUFNO2d.input_projection` | 1×1 卷积；默认额外拼 (x,y) 坐标通道，与 `fno_full` 一致（`--no-coordinates` 可关） |
| 谱卷积 `K` | `fno.SpectralConv2d` | 直接复用现有实现，低秩截断 + 正交归一 FFT |
| U-Net 旁路 `U` | `sau_fno.UNetBypass` | 层**内**旁路：3×3+ReLU 编码、平均池化、跳连、双线性上采样，最后 3×3 映回 |
| 线性项 `W` | `FourierLayer.local` / `UFourierLayer.local` | 1×1 卷积 |
| 激活 `σ` | `F.gelu` | 论文 §II-B 明确写 GELU |
| 自注意力 | `sau_fno.SelfAttentionBlock` | 1×1 卷积出 Q/K/V + 通道门控，多个 1×1 保 mesh-invariance |
| 投影 `Q` | `output_projection` | `projection_layers` 个 1×1+GELU，最后一层到 1 通道 |
| 注意力位置 | 只在最后一层之后 | 论文实测「加在所有层后」与「只加最后一层」接近，故只留一处 |

## 3. 与其它基线 / MS-HTO 的结构差别（一句话版）

| 框架 | 卷积与谱卷积如何结合 | 是否分解 |
| --- | --- | --- |
| `fno_full` | 纯谱层 | 否 |
| `unet_full` | 纯卷积 | 否 |
| `fno_unet_parallel` | 两**分支**并行、输出相加 | 否 |
| **`sau_fno`** | U-Net 作为**每个谱层内的旁路**相加（`σ(K+U+W)`）+ 末端自注意力 | 否 |
| MS-HTO | Parent 出低频场 → Child 在 16×16 patch 上细化 | **是**（粗-细两段） |

## 4. 参数对齐

MS-HTO 现役配置 3,150,019（Parent `FNO2d(48,12,4)` + Child `PatchRefiner(base=32)`）。
论文原版是 64×64 上 `width=32` + 结构 `[12, 12, 2]`，参数量远超此预算，因此
**必须压缩 L/M/旁路宽度**才能做同参数量对比。扫描（`width∈{32..64}`、`modes∈{8,10,12}`、
`L,M∈{1,2,3}`、`bypass_base∈{12..40}`）后取：

```
width=48, modes=12, L=2, M=2, bypass_base=31, projection_layers=2, d=48
→ 3,162,447 参数（比 MS-HTO 高 0.39%）
```

四个对照点的参数预算（全部在 ±0.7% 内）：

| 架构 | 配置 | 参数量 | 相对 MS-HTO |
| --- | --- | --- | --- |
| MS-HTO | `coarse 32 / modes 12 / base 32` | 3,150,019 | — |
| `sau_fno` | `width 48 / modes 12 / L2 M2 / bypass 31` | 3,162,447 | +0.39% |
| `sau_fno --no-attention`（=U-FNO 消融） | 同上，去掉注意力块 | 3,153,039 | +0.10% |
| `unet_full` | `base 83 / scales 3` | 3,169,356 | +0.61% |
| `fno_unet_parallel` | `48 / 12 / 4 + base 32` | 3,139,138 | -0.35% |

`modes=12` 不是随手选的：64×64 上 `modes=12` 的最短波长是 64/12 ≈ 5.33 px，
与 MS-HTO Parent 的带宽（32 粗格 / 12 模态 × 2 px）完全一致。旧并行基线用
`modes=8`（8 px，比 Parent 更粗）是它的一个隐性劣势。

### 4.1 唯一没对齐的一维：epoch / lr 预算

参数量、数据、划分、归一化、batch、seed、选点准则全部逐项相同，**只有训练预算不同**：
基线是 200 epoch + cosine（为让每条基线都跑到收敛），而 MS-HTO 的已收敛读数来自
60/20/20（Parent 60 个全图 epoch + Child 两段各 20 个 patch epoch，共 100 个 pass，
`lr` 恒为 1e-3）。这个缺口的量化与处置：

| MS-HTO 预算 / lr | 总 pass | test MAE | test RMSE | `global` best（val） | 尾窗跨度 |
| --- | --- | --- | --- | --- | --- |
| 30/30/20 `none` | 80 | 0.3858 | 0.6478 | 0.8981 @ **29/30** | 6.66% |
| 60/20/20 `none` | 100 | **0.3595** | **0.6267** | 0.8399 @ **59/60** | 4.03% |
| 100/20/20 `none` | 140 | 0.3578 | 0.6294 | 0.8246 @ **98/100** | 6.58% |
| 100/20/20 `cosine` | 140 | 0.3404 | 0.6365 | 0.8431 @ 74/100 | **0.65%** |
| 200/20/20 `none`（补跑中） | 240 | — | — | — | — |

两个读数：

1. **Parent 的边际收益在快速衰减**：30→60 是 −6.5%，60→100 只有 −1.8%，按此趋势 200 ep 大约再
   −0.6%。端到端更钝：60→100 的 MAE −0.5%、RMSE +0.4%（基本不动）。
2. **`global` 的最优 epoch 在四档预算里全落在最后 1/3**（29/30、59/60、98/100、74/100），
   说明瓶颈不是 epoch 数而是**固定 lr=1e-3 让曲线停在「抖动下降」段**（`none` 的尾窗从
   4.03% 涨到 6.58%）。

为了不让这张对照表里混着两套预算，已排队补两条**严格同预算**的 run
（`scratch/launch_v3.sh`，等 4 卡矩阵结束后自动启动）：

```bash
# (a) 单支 FNO 也给 200 epoch + cosine（它的已发布行只有 60 epoch / lr 恒定）
scripts/train_baseline.py --arch fno_full --width 32 --modes 20 --layers 4 \
  --epochs 200 --lr-scheduler cosine --batch-size 8 --seed 42 \
  --output outputs/level2_v3_fno_full_seed42

# (b) MS-HTO 加到 200 个全图 epoch，其余（Child 20/20、lr=1e-3 恒定）不变
ms-hto train --scope level2 --data-root train_data/s2 \
  --output outputs/level2_v3_mshto_e200_seed42 \
  --coarse-size 32 --width 48 --fno-modes 12 --unet-base-channels 32 \
  --condition-injection full --level-branch --level-loss-weight 1.0 \
  --batch-size 8 --seed 42 --epochs-global 200 --epochs-local-pretrain 20 \
  --epochs-conditional 20 --lr-scheduler none
```


## 5. 论文没写清、必须自己拍板的五处

1. **`width=2` 是笔误**。论文 §IV-A 写「Chip1/2 用 width 2，Chip3 翻倍到 64」，
   自相矛盾（2 → 64 不是翻倍）。我们按通道维语义取 width = 隐层通道数。
2. **`modes` 没给**，只说 follow [34][35]。我们用 `modes=12` 与 Parent 带宽对齐；
   `modes=20` 在本预算下**放不下**（4 个谱层就 7.4M），这也解释了为什么带宽对齐
   在 3.15M 预算内只能选 12。
3. **Eq. (10) `Vt' = As ⊗ Ac` 维度不成立**（`As` 是 `[B,N,N]`、`Ac` 是 `[B,C,N]`）。
   按其 Fig. 2 与被引的 non-local 算子（引文 [29]），实现为
   `Vt' = Wp(As @ V) ⊙ Ac`（先标准注意力聚合，再通道门控）。
4. **注意力块有没有残差没写**。默认加残差（`attention_residual=True`，初始接近恒等），
   并提供 `--no-attention-residual` 复现字面形式；这是敏感性项，不是结论项。
5. **优化器口径**。论文用 Adam `lr=1e-4 / wd=1e-5`、>200 epoch。为了和 MS-HTO 及
   其它基线**同一条协议**（AdamW `1e-3 / 1e-4` + cosine + 200 epoch + batch 8 +
   seed 42 + 按 val RMSE 留最优），主结果用 1e-3。论文的 1e-4 属于后续敏感性实验。

另外，论文的 **transfer learning（低保真预训练 → 高保真微调）在 S2 上没有对应物**：
S2 只有一份 64×64 数据，没有低保真版本，所以复现的是「高保真从头训练」这一支。

## 6. 复现命令

```bash
# 主结果：SAU-FNO，3,162,447 参数，200 epoch + cosine
CUDA_VISIBLE_DEVICES=0 python3 scripts/train_baseline.py --arch sau_fno --scope level2 \
  --data-root train_data/s2 --output outputs/level2_v2_sau_fno_seed42 \
  --epochs 200 --lr-scheduler cosine --batch-size 8 --seed 42 \
  --snapshot-epochs 100,150,200

# 消融：去掉注意力（退化为 U-FNO），3,153,039 参数
CUDA_VISIBLE_DEVICES=1 python3 scripts/train_baseline.py --arch sau_fno --no-attention \
  --scope level2 --data-root train_data/s2 \
  --output outputs/level2_v2_ufno_ablation_seed42 \
  --epochs 200 --lr-scheduler cosine --batch-size 8 --seed 42 \
  --snapshot-epochs 100,150,200

# 电平-形状分解（可同时吃 MS-HTO 与基线检查点）
python3 scripts/level_ab_report.py \
  --checkpoint outputs/level2_v2_sau_fno_seed42/best.pt \
  --checkpoint outputs/level2_e60_l20_c20_none_seed42/best_ms_hto.pt \
  --data-root train_data/s2 --scope level2 --split test \
  --json outputs/level2_v2_converged_report.json
```

## 7. 结果

> 待 4 卡矩阵跑完填入（收敛判据：150→200 增益 < 0.5%、最优 epoch ≤ 180、
> 最后 20 epoch 相对极差 < 1%、cosine 跑到 0）。跑完用
> `outputs/level2_v2_converged_report.json` 与各 run 的 `test_metrics.json` 补表。

## 8. 已知限制

- 只在 S2（单层、64×64）上复现；论文的 3D（多层 Z 方向）与 5000 样本/芯片的规模
  都没有对应数据。
- `modes/L/M/bypass_base` 是为参数量对齐而压缩的，**不是**论文的超参；因此本文的
  「SAU-FNO」应读作「SAU-FNO 结构 + 3.15M 预算」。
- 注意力是 `O(N²)`（N=4096），实现按查询分块（`--attention-chunk`），
  分块与一次性计算逐位等价（有单测覆盖），但显存/速度随 `--attention-chunk` 变化。
