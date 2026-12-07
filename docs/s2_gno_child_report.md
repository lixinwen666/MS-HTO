# S2 Child 算子替换：U-Net → 图核网络（GNO）

本轮只改一件事：把 MS-HTO 的 **Child（局部细化器）** 从 3 尺度卷积 U-Net
（`models/refiner.py::PatchRefiner`）换成 **图核网络**（`models/gno.py::GraphKernelRefiner`，
Li et al. 2020, *Neural Operator: Graph Kernel Network for PDEs*），
其余一切——数据切分、标准器、Parent 主干、三阶段训练流程、优化器、随机种子、
评估口径——与 §11.11 的 U-Net 对照跑**完全一致**。

为什么还是值得跑一次：`docs/s2_experiment_report.md` §11.10 用零训练成本的诊断
**预判**了「换 Child 的算子族不划算」（误差功率 87.7% 落在 `k≤4` 的低频段，
而局部算子的强项是高频），但那是推断而非实测。本文把这条预判变成一次真跑的 A/B，
顺带把 GNO 的实现、复杂度、耗时、以及「对齐口径」的复现命令固化成可复用的资产。

## 1. 图核网络的定义

原文的迭代式是

```text
v_{t+1}(x) = σ( W v_t(x) + (1/|N(x)|) Σ_{y∈N(x)} κ(v_t(x), v_t(y)) · v_t(y) )
```

本仓库的实现与它的对应关系：

| 原文 | 本仓库（`models/gno.py`） | 说明 |
| --- | --- | --- |
| 图节点 | patch 内的 256 个像素 | 16×16 的 patch 就是一个 256 节点图，消息传递在像素网格上做 |
| 邻域 `N(x)` | 固定的 `(2r+1)²` 网格窗口（含自身） | `r=1` → 3×3 / 9 邻居（默认），`r=2` → 5×5 / 25 邻居 |
| 边界 | 零填充 | 与 `nn.Conv2d` 同口径；patch 之间由 Hann 权重叠接负责连续性 |
| 核 `κ(a,b)` | `exp(⟨q(a), k(b)⟩/√C + b_{y−x})` 再按节点 softmax | 单头点积注意力 + **逐邻域位置偏置**；`b` 只依赖相对位移 ⇒ 核是平移不变卷积核的推广 |
| 迭代 `v_{t+1}` | `GraphKernelBlock`：图核积分 + 逐点 2 层 MLP，各带残差 | `gno_layers` 层，默认 8，本轮 A/B 用 4 |
| `W v_t` | `message` 的 1×1 投影（残差加回） | |
| `σ` | GELU | |

三个实现细节决定了它能不能跑得动：

1. **邻域用 `F.unfold` 取，不用逐边 `gather`**。最初的写法是给每条边做一次
   `shift`/索引，实测瓶颈是 int64 索引的带宽（读索引比读数据贵），
   换成一次 `unfold`（`neighbourhood_patches`）后快了约一个量级，
   数值上完全等价（`test_neighbourhood_patches_matches_explicit_windows` 逐位对照）。
2. **核用点积而不是 MLP**。原文的核是两层 MLP，算在 256 个节点 × 25 邻居上太贵；
   点积核（单头注意力）把核的参数量与算力各降一个量级，而平移不变性由
   逐邻域位置偏置 `b` 保住。
3. **零初始化约定与 U-Net 版严格一致**：`residual_head` 与条件路径（`ConditionInjection`
   或 `condition_projection`）全部零初始化，于是模型初始输出的残差逐位为 0
   （`test_gno_refiner_matches_unet_interface_at_init`）。这样阶段 ② 的无条件预训练、
   阶段 ③ 才打开条件注入的三阶段流程无需任何改动就能复用。

`condition_injection` 的语义也照搬 U-Net 版：`bottleneck` = 只在入口用 1 个零初始化
1×1 conv 注入一次；`full`（本轮用这个）= 每层图核积分前都插一个 `ConditionInjection`
（FiLM + 32 维全局上下文向量），条件路径参数 19,200（占 GNO 子网 3.5%），阶段 ② 冻结。

## 2. 参数与耗时对照

同一个 S2 配置（`in_channels=3, coarse 32, patch 16/8, width 48, modes 12`）：

| Child | 子网参数 | 模型总参数 | 条件路径参数 | 单步耗时（bs=8, RTX 4090） |
| --- | --- | --- | --- | --- |
| `unet`（`base_channels=32`，pbs=32） | 481,313 | 3,150,019 | 8,480 | 56.2 ms |
| `gno`（`C=128, L=4, r=1`，pbs=64） | 550,309（+14.3%） | 3,219,015（+2.2%） | 19,200 | 75.8 ms |

耗时表（同一台 4090，`ms/step` 含 forward+backward+AdamW；`pbs` = `patch_batch_size`，
每个 batch 8 个样本 × 49 个 patch = 392 个 patch 分块送入 Child）：

| 配置 | 子网参数 | pbs | ms/step |
| --- | --- | --- | --- |
| `unet base=32` | 481.3k | 32 | 56.2 |
| `unet base=32` | 481.3k | 64 | 34.9 |
| `unet base=32` | 481.3k | 128 | 25.0 |
| `gno C=64 L=4 r=1` | 144.2k | 64 | 61.5 |
| `gno C=96 L=4 r=1` | 314.5k | 64 | 63.3 |
| **`gno C=128 L=4 r=1`（本轮）** | 550.3k | 64 | 75.8 |
| `gno C=96 L=6 r=1` | 471.3k | 64 | 96.3 |
| `gno C=64 L=8 r=1` | 287.9k | 32 / 128 / 392 | 175.2 / 91.7 / 89.3 |
| `gno C=64 L=8 r=2` | 288.0k | 128 | 181.2 |

读法：

- 选 `C=128, L=4, r=1, pbs=64` 是因为它在**参数上最接近** U-Net 的 481k（550k，+14%），
  而单步耗时只有 U-Net（pbs=32）的 1.35 倍；若按等 pbs 比较则是 2.2 倍（75.8 vs 34.9）。
- `r=2`（25 邻居）比 `r=1`（9 邻居）贵约 2 倍，而 16×16 的 patch 上 5×5 窗口只多覆盖
  2 个像素，所以默认 `gno_radius=1`。
- 耗时随**层数**近似线性、随宽度很弱（`C=64→128` 只涨 23%），说明 pbs=64 时仍有相当一部分
  时间在 kernel launch / 逐层 Python 开销上；把 pbs 加到 128/392 的收益在 `L=8` 时只有 ~3%，
  不值得为它改变显存占用。

## 3. 协议对齐：哪些完全一样，哪些故意不同

对照跑是 `outputs/level2_ab_level_seed42`（U-Net + `level_branch`，S2，seed 42）。
两边的差异**只有 Child 的算子族与它在算子内部的分块/宽度**，其余逐项相同：

| 环节 | U-Net 对照（`level2_ab_level_seed42`） | GNO（`level2_gno_seed42`） | 是否对齐 |
| --- | --- | --- | --- |
| 数据 | `train_data/s2/level2_steady`，S2 全量 | 同 | ✅ |
| 切分 | `split_indices`：train 72% / val 8% / test 20%（=3000 样本） | 同 | ✅ |
| 标准器 | `compute_standardizer` 的输入均值/方差 + 目标均值/方差 + `level_std`/`residual_std` | 同 | ✅ |
| Parent 主干 | FNO `coarse 32 / width 48 / modes 12` | 同 | ✅ |
| Child patch | `patch_size 16 / overlap 8`（49 patch/样本）+ Hann 叠接 | 同 | ✅ |
| 三阶段 | ① Parent 全局 30 epoch → ② 无条件 Child 预训练 30 epoch → ③ 条件微调 20 epoch | 同 | ✅ |
| 损失 | 目标-归一化 MSE，`level_loss_weight=1.0`（电平项与去均值残差场项等权） | 同 | ✅ |
| 优化器 | AdamW `lr 1e-3 / wd 1e-4`，`lr_scheduler=none`，`batch_size=8` | 同 | ✅ |
| 条件注入 | `full`（每尺度 FiLM + 全局上下文） | 同（GNO 是每层注入） | ✅ |
| seed | 42 | 42 | ✅ |
| Child 算子 | `PatchRefiner`（3 尺度卷积 U-Net，`base_channels=32`，481,313 参数） | `GraphKernelRefiner`（`C=128, L=4, r=1`，550,309 参数） | ❌ 本轮自变量 |
| `patch_batch_size` | 32 | 64 | ⚠️ 只影响分块；Child 内是 GroupNorm、没有 BatchNorm，逐样本统计与分块大小无关 |
| 评估 | `ms-hto evaluate`（test，3000 样本）+ `scripts/level_ab_report.py`（电平/形状分解） | 完全相同的命令 | ✅ |

⚠️ 关于 `patch_batch_size`：它**不改变数学结果**，只改「392 个 patch 分几块送进 Child」。
Child 内部归一化用的是 `GroupNorm`（组内跨通道+空间统计，逐样本，与 batch 无关），
所以 32 与 64 的数值路径逐位等价；它纯属耗时开关——同一个 `C=64, L=8, r=1` 的子网，
pbs 从 32 提到 128 时单步耗时 175 ms → 92 ms。

⚠️ 关于 `unet_base_channels`：这个键在 GNO 里被复用为「GNO 的通道数 `C`」，
所以 `configs/ic_thermbench_s2_gno.json` 里写的是 `128`（= 550k 参数，对齐 U-Net 的 481k），
不是 U-Net 的 32。`run_config.json` 会写明 `refiner_arch` / `refiner_parameters` /
`gno_layers` / `gno_radius`，不会混淆。

## 4. 复现命令

```bash
cd /home/lixinwen/MS-HTO

# ① 训练（S2 全量 30/30/20，seed 42，Child = GNO）
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m ms_hto.cli train \
    --config configs/ic_thermbench_s2_gno.json \
    --output outputs/level2_gno_seed42

# ② 与 U-Net 对照跑完全相同的两把评估（同一 test 集、同一标准器）
.venv/bin/python -m ms_hto.cli evaluate \
    --checkpoint outputs/level2_gno_seed42/best_ms_hto.pt \
    --data-root train_data/s2 --scope level2 --split test \
    --output outputs/level2_gno_seed42/test_metrics.json

.venv/bin/python scripts/level_ab_report.py \
    --checkpoint outputs/level2_ab_level_seed42/best_ms_hto.pt \
    --checkpoint outputs/level2_gno_seed42/best_ms_hto.pt \
    --data-root train_data/s2 --scope level2 --split test \
    --json outputs/level2_gno_vs_unet.json
```

命令行开关（`train` 与 `few-shot` 都有）：`--refiner-arch {unet,gno}`、
`--gno-layers N`、`--gno-radius {1,2}`；不写就是历史口径（U-Net + `bottleneck`），
旧 checkpoint 原位可加载（`model_config` 里不写 `gno_*` 键）。

一个必须写在前面的实验细节：**两个 run 的 Parent 阶段不是逐位相同的**。
`set_seed(42)` 在建模之前调用，Parent 的权重初始化因此一致；但 Child 的构造发生在
Parent 之后，U-Net 与 GNO 消耗的随机数个数不同，于是后续 `DataLoader` 的 shuffle
序列随之偏移——Parent 的训练轨迹会有零点几个百分点的差异。所以下表把两个 run 的
Parent 指标并列写出来，Child 阶段的差值要相对各自的 Parent 读数来读
（`docs/s2_experiment_report.md` §11.11 记录过同一现象）。

## 5. 结果（S2 test 3000 样本 / val 1200 样本）

### 5.1 分阶段 val RMSE

| 阶段 | U-Net Child（`level2_ab_level_seed42`） | GNO Child（`level2_gno_seed42`） | 相对 |
| --- | --- | --- | --- |
| ① `global`（Parent） | 0.8981 K @ep29 | 0.9321 K @ep30 | **+3.8%** |
| ② `local_pretrain` | 0.7691 K @ep27 | 0.8181 K @ep23 | +6.4% |
| ③ `conditional` | 0.7599 K @ep15 | **0.7237 K @ep14** | **−4.8%** |
| ③ 相对 ② | −1.2% | **−11.5%** | — |
| ③ best val MAE | 0.4451 K | 0.4798 K | +7.8% |

读法：① 阶段两边是**同一个 Parent 架构**，差异只来自 `DataLoader` 的 shuffle 序列偏移
（见 §4 末尾），所以 +3.8% 可以当作本次 A/B 的**噪声底**；② 的 +6.4% 是在这个噪声底之上的
真实差距；③ 阶段 GNO 反过来领先 4.8%，而且它从 ② 到 ③ 的收益（−11.5%）是 U-Net（−1.2%）的近十倍。

### 5.2 Parent 与完整模型（test）

`best_global.pt`（纯 Parent，`ms-hto evaluate --checkpoint .../best_global.pt`）：

| run | 测试 MAE | 测试 RMSE | max abs |
| --- | --- | --- | --- |
| U-Net Child 的 Parent | **0.4782 K** | **0.7724 K** | 12.50 K |
| GNO Child 的 Parent | 0.5240 K（+9.6%） | 0.8151 K（+5.5%） | 13.71 K |

`best_ms_hto.pt`（完整模型，`ms-hto evaluate`）：

| run | 测试 MAE | 测试 RMSE | max abs |
| --- | --- | --- | --- |
| U-Net Child（`level2_ab_level_seed42`） | **0.3858 K** | 0.6478 K | 11.01 K |
| GNO Child（`level2_gno_seed42`） | 0.4261 K（+10.4%） | **0.6435 K（−0.7%）** | **10.18 K（−7.5%）** |

### 5.3 电平 / 形状分解（`outputs/level2_gno_vs_unet.json`）

| run | MAE | RMSE | 电平 MAE | 电平 RMSE | 形状 MAE | 形状 RMSE | bias | `dc_share` | slope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net Child | **0.3858** | 0.6478 | **0.1181** | **0.1633** | 0.3633 | 0.6269 | −0.030 K | 6.4% | 0.999 |
| GNO Child | 0.4261 | **0.6435** | 0.2108 | 0.2587 | **0.3530** | **0.5892** | −0.130 K | 16.2% | 1.008 |

## 6. 怎么读这张表

1. **电平项不是 Child 的事**。`level_branch` 下 `T = level + T_residual`，Child 只出零均值残差，
   电平由 Parent 的电平头决定——`level_ab_report.py` 里 `level_head_mae_K` 与 `level_mae_K`
   逐位相同（0.21080118 / 0.21080118）就是证据。所以「电平 MAE 0.1181 → 0.2108（+78.5%）」
   要整条记在 Parent 的账上：§5.2 里 GNO 的 Parent test MAE 本来就高 9.6%，
   电平 bias 也从 −0.030 K 掉到 −0.130 K。
2. **Child 该负责的那部分，GNO 是赢的**：形状 RMSE 0.6269 → 0.5892（**−6.0%**）、
   形状 MAE −2.8%，max abs 也小了 7.5%。这正是总 RMSE 反而 −0.7% 的来源。
3. **条件利用率明显更高**：③ 相对 ② 的 val 收益 −1.2% → −11.5%。U-Net 的条件注入只落在
   3 个 decoder 尺度上，GNO 是 4 个 block **每层**都注入（每层一次 FiLM + 全局上下文）。
4. **val 与 test 会给出相反结论**：GNO 的 ③ best val 比 U-Net 低 4.8%，但 test MAE 高 10.4%。
   两个原因：val 只有 1200 样本，且 GNO 的 Parent 在 val 上只差 3.8%、在 test 上差 9.6%；
   再者 val 用的是 RMSE（偏形状项，GNO 强），test 主表用 MAE（偏电平偏差，GNO 弱）。
   **引用时必须 MAE 与 RMSE 一起给，不能只报 val。**

## 7. 结论

- 与 `docs/s2_experiment_report.md` §11.10 的推断一致：**换 Child 算子不是当前瓶颈**。
  GNO 把形状误差压低了 6.0%，但总 MAE 的 +10.4% 回退完全来自 Parent 的轨迹偏移。
- 代价：子网参数 481,313 → 550,309（+14.3%），单步 56.2 → 75.8 ms（§2 表，pbs 32 vs 64，
  等 pbs 比是 2.2×）。
- 所以「把 Child 换成 GNO」在本数据集上不是一个划算的答案：同样的算力投到 Parent 上，
  S2 端到端能拿到 −33.4%（`docs/s2_model_diagnostics.md` §7）。
- 要下定论还差三件事：3 个 seed（噪声底 ≥3.8%）、让两个 run 的 `DataLoader` 序列一致
  （Parent 训练结束后重置 seed，或显式固定 generator）、以及把 `patch_batch_size` 也统一。
- **2026-12-02 补充（会削弱「该调 Parent」这条建议的适用范围）**：同参数量零分解基线显示，
  2.94M 全图 U-Net（单阶段 60 epoch）在 S2 test 上全面优于 3.15M 的 MS-HTO
  （MAE 0.2531 vs 0.3858 / RMSE 0.3927 vs 0.6478 K）。所以「Parent 是瓶颈」只在
  **保留粗-细分解这个前提**下成立；更根本的结论是这层分解本身没有收益。
  见 `docs/s2_experiment_report.md` §11.13。

## 8. 局限与风险（引用这些数字时必须说明）

1. **单 seed、单 level**。本表只有 S2 + seed 42 的一次 A/B；`docs/s2_experiment_report.md`
   §11.11 记录过「换个小改动就会让 DataLoader 的 shuffle 序列漂移，A/B 的差值里含
   零点几个百分点的随机成分」，所以 GNO 与 U-Net 的差距只有在**明显超过**这个量级时
   才能算「架构差异」。要下定论至少需要 3 个 seed。
2. **核是近似**。原文的 `κ` 是两层 MLP，本实现换成「单头点积 + 逐邻域位置偏置」的
   注意力形式。这是为算力做的取舍：参数量与算力各降一个量级，但也意味着
   「GNO 不如 U-Net」的结论只适用于**这个廉价版本**，不能推广到原文的 MLP 核。
3. **算子不是严格平移同变的**。`GraphKernelBlock` 里用了 `GroupNorm`（与 U-Net 版
   的 `ConvBlock`、ViT 一样），它在「通道组 × 全图」上统计，会把 patch 的全局统计
   混进每个节点；核本身是平移同变的，但整层不是。若要严格同变，应换成不含空间
   统计的归一化（例如只做逐通道 LayerNorm 的仿射项）。
4. **参数不对等到小数点**。GNO Child 550,309 vs U-Net Child 481,313（+14.3%），
   总参数 3,219,015 vs 3,150,019（+2.2%）。选配时就近对齐，没有做参数扫描；
   「GNO 更差/更好」里仍含容量差异的成分。
5. **`patch_batch_size` 不同**（64 vs 32）。数值上逐位等价（无 BatchNorm），
   但它让两个 run 的显存占用与单步耗时不可直接相减比较；真正的算力对照看 §2 的表。
6. **Parent 阶段不是逐位相同的**（见 §4 末尾、§5.1 的 ① 行：同架构差 3.8%），所以 Child
   阶段的收益要相对各自的 Parent 读数来读，不能把「GNO 的测试 MAE 减去 U-Net 的 Parent MAE」
   当作 Refiner 的增益。本轮两个 Parent 的 test MAE 是 0.4782 与 0.5240（差 9.6%），
   这一项就吃掉了 Child 侧 6% 的形状收益。

