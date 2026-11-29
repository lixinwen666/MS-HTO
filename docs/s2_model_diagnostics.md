# MS-HTO 误差归因：该换 Child 的算子，还是该换 Parent？

> 日期：2026-11-26　对象：S2（3 通道）与 S4（7 通道）满量模型
> `outputs/level2_full30/`、`outputs/level4_full30/`（均为 30/30/20、`lr_scheduler=none`、seed 42）
> 新增诊断脚本：`scripts/error_decomposition.py`、`scripts/condition_oracle.py`
> 新增 A/B 产物：`outputs/level2_short_patch32/`（Child 上下文）、
> `outputs/level2_parentbig/`、`outputs/level4_parentbig/`（Parent 扩容）、
> `outputs/level{2,4}_parentbig_full{,_inj}/`（满量 Parent 扩容 × 条件注入口径，见 §11）
> 姊妹报告：[`docs/s2_experiment_report.md`](s2_experiment_report.md)（训练/跨 level）、
> [`docs/s5_few_shot_report.md`](s5_few_shot_report.md)（跨 case 留出）

## 0. 结论

**当前瓶颈不在 Child（Patch-UNet）的算子表达力，而在 Parent（FNO）的全局低频场与电平。**
把 Child 换成 GNO 之类的「更强局部算子」预期收益很小；同样的算力投到 Parent 的分辨率/带宽/容量
与条件注入路径上，收益大一个量级。

| 证据 | 观测（S2 / S4） | 含义 |
|---|---|---|
| 误差频谱 | 误差功率 59.7% / 52.8% 在 `k<=1`，87.7% / 85.1% 在 `k<=4`，`k>=13` 仅 2.9% / 3.2% | 局部算子擅长的高频段几乎没有误差可修 |
| 拼接缝 | patch 相位（mod 8）上的变异系数 1.94% / 2.18%，极差 0.045 / 0.111 K | Hann 加权后拼接不是误差源 |
| 条件 oracle | 权重不变，只把 Child 条件换成「真值降采样」：0.5896 → **0.4148 K（−29.6%）**、1.3467 → **0.7919 K（−41.2%）** | 同一个 U-Net 只要条件准，就能做到 0.41 / 0.79 K → Child 不是瓶颈 |
| 满量 A/B（§11） | Parent 扩容 + 跑满 30/30/20，再把条件注入从 `bottleneck` 换成全尺度 `full`：S2 **0.4142 → 0.3927 K（−5.2%）**、S4 **1.3002 → 1.2314 K（−5.3%）**，代价 +0.26% 参数 | 条件通道确实是第二杠杆，但**加宽通道即可拿满**；S4 剩下的 2.3× 差距仍在 Parent 的电平精度上 |

## 1. 误差频谱：残差几乎全在低频

对 `eval_report/eval_samples.npz`（128 个测试样本）做 `|rfft2|^2` 按半径分箱（`scripts/error_decomposition.py`）：

| 频段 | S2 占误差功率 | S4 占误差功率 |
|---|---|---|
| `k<=1`（整体电平 + 一次谐波） | **59.70%** | **52.79%** |
| `k=2..4`（低频形状） | 27.96% | 32.29% |
| `k=5..12`（中频） | 9.42% | 11.71% |
| `k>=13`（细节 / 热点） | **2.92%** | **3.21%** |

逐 k 的「误差功率 / 真值功率」：S2 从 0.4%（k=1）单调升到 2.1%（k=8）后基本持平，
**各频段的相对重建误差几乎一样**——没有任何频段是算子「表达不出来」的；
S4 在 k=8 处到 8.6%（相对 S2 差 4 倍），但那一带绝对功率只占 3.2%。

推论：把 Child 换成同类但更强的**局部**算子，对 MAE 的边际贡献上限约等于 `k>=13` 的那 3%；
要动另外 85%，必须动全局低频信息。

![S2 / S4 径向误差功率谱](figures/fig2_error_spectrum.png)

*图：`scripts/plot_figures.py --fig fig2` 重算的径向谱。两条曲线在 `k<=1` 就占到 59.7% / 52.8%，
之后单调衰减；`k=32` 的翘尾是 Nyquist 角点分箱（单 bin 聚合 32 个角点像素）的聚合效应，
不计入上表的频段统计。*

## 2. 拼接缝、边界、平滑度：都不是误差源

- **拼接缝**：误差在 `i % 8`、`j % 8` 上的 64 个相位均值，极差 0.045 K（S2）/ 0.111 K（S4），
  变异系数 1.94% / 2.18%。Hann 窗 + `F.fold` 的加权平均已经把缝压掉了。
- **边界**：到边距离 0/1/2/3 像素的 MAE 为 0.601/0.592/0.583/0.576 K（S2）、
  1.515/1.459/1.419/1.388 K（S4），边界只差 2–9%，`replicate` padding 无明显伪影。
- **过/欠平滑**：对预测做高斯模糊后 MAE 变化 S2 `σ=0.4` 0.5896→0.5879（−0.3%）、
  `σ=1.0` → 0.6058（+2.7%）；反锐化（unsharp）一律变差。S4 `σ=0.7` 1.3120→1.3096（−0.2%）。
  → 输出略偏「锐」，**不是缺细节**。再往上加高频容量没有收益。
- **高梯度区**：按 `|grad T|` 十分位统计，S2 MAE 从 0.389 单调升到 0.990 K（2.5×），
  S4 从 1.004 升到 1.819 K（1.8×）。热点/边缘是最难的一档，但它只占 10% 像素。

## 3. 电平误差是 Parent 的，Child 只是继承

同一批 3000 个测试样本，分别统计 `Parent` 单独与完整模型（`scripts/condition_oracle.py`）：

| | Parent MAE | Parent bias RMS | Full MAE | Full bias RMS | `r(bias_parent, bias_full)` | Child 残差均值 RMS |
|---|---|---|---|---|---|---|
| S2 | 0.9448 K | 0.3389 K | 0.5896 K | 0.2684 K | **+0.846** | 0.2068 K |
| S4 | 1.7746 K | 1.3131 K | 1.3467 K | 1.1232 K | **+0.948** | 0.5091 K |

完整模型的 per-sample 偏差与 Parent 几乎同源；Child 只把它挪动 0.2 K（S2）/ 0.5 K（S4）。
「完美去掉 per-sample 偏差」的收益：S2 0.5896 → 0.5692 K（−3.5%，bias RMS 仅 0.235 K），
S4 1.3467 → 1.0855 K（**−18.7%**，bias RMS 1.069 K、`|bias|` 均值 0.965 K）。

这与 S5 的跨 case 诊断一致：那里 20/25 个 fold 满足 `|bias| ≈ MAE`，去偏后 29.49 → 13.40 K。
**「温区/电平」是贯穿跨 channel 与跨 case 的同一条主线。**

## 4. 条件 oracle：Child 的真实上限

不训练、不改权重，只把 `assemble_refined_field` 的 `parent_field` 换掉：

| | MAE | RMSE | bias RMS | 相对 `pred` |
|---|---|---|---|---|
| S2 `pred`（Parent 预测作条件） | 0.5896 K | 0.9816 K | 0.2684 K | — |
| S2 `oracle16`（真值 → 16×16 → 升采样，同 Parent 带宽） | **0.4148 K** | **0.5678 K** | 0.2059 K | **−29.6% / −42.2%** |
| S2 `oracle32`（真值 32×32 条件） | 0.5506 K | 0.7735 K | 0.2022 K | −6.6% |
| S4 `pred` | 1.3467 K | 1.8472 K | 1.1232 K | — |
| S4 `oracle16` | **0.7919 K** | **1.0330 K** | 0.4955 K | **−41.2% / −44.1%** |
| S4 `oracle32` | 0.9285 K | 1.2281 K | 0.4966 K | −31.1% |

两点读数：

1. **同一个 U-Net，只要条件准，就能做到 0.41 / 0.79 K** —— Child 的容量与算子族不是瓶颈。
2. `oracle32` 比 `oracle16` 更差：Child 是在 16×16 条件的分布上训练的，更高带宽的条件它用不上，
   说明它已经在**用尽条件给出的信息**，缺的是条件的**准确度**，不是带宽。

> 上表的 0.4148 / 0.7919 K 是在**旧的小 Parent**（`coarse 16 / w32 / m6`）上量的。
> Parent 扩容并跑满 30/30/20 之后，同一批 checkpoint 上的天花板变成（`outputs/level*_parentbig_full*/oracle_test.json`）：
> S2 `bottleneck` 0.4112 / `full` 0.4288 K，S4 `bottleneck` 0.6545 / `full` 0.5369 K（`oracle16`）；
> `oracle32` 分别是 0.2139 / 0.2061 / 0.5121 / 0.4723 K。
> 其中 **S2 `full` 的完整模型（0.3927 K）已经低于它自己的 `oracle16`**，见 §11。

## 5. 电平误差不是几个全局统计量能读出来的

用输入功率的全局矩（逐通道均值 / top-1% 均值 / 标准差；S2 9 维、S4 21 维）
线性回归 Parent 的 per-sample 偏差，奇偶对半分做 hold-out：

| | hold-out `r` | 偏差绝对值均值 |
|---|---|---|
| S2 | **−0.079** | 0.250 K |
| S4 | **−0.047** | 0.965 K |

→ 「加一个标量 head / 后处理线性校准」这条路无效：偏差依赖空间布局，必须由全局算子自己学。
（跨 case 场景另说：那里有 support 集，可以直接 fit 一个 per-case 的 offset/scale，见 S5 报告。）

## 6. 便宜 A/B ①：把 Child 的上下文翻倍（patch 16→32）

同 seed、同短程 2/2/2、其余超参不变，只把 `patch_size/overlap` 从 16/8 改成 32/16
（patch 数 49 → 9，感受野约 16 → 40 px，产物 `outputs/level2_short_patch32/`，
指标在其 `test_metrics.json`）：

| | 测试 MAE | 测试 RMSE | max abs |
|---|---|---|---|
| patch 16 / overlap 8 | 1.121 K | 1.511 K | 16.39 K |
| patch 32 / overlap 16 | **1.030 K（−8.2%）** | **1.408 K（−6.8%）** | 13.94 K |

上下文确实能换来个位数收益——与 §1 的判断一致（局部算子/上下文是次要项），
但它是**零代码改动**的收益，值得保留。

## 7. 便宜 A/B ②：把 Parent 做强（这才是主要杠杆）

Parent 扩容：`coarse_size 16 → 32`（少一次 4× 池化，能看到 32×32 的功率分布）、
`width 32 → 48`、`fno_modes 6 → 12`，Parent 参数 300,417 → 2,666,305（总参数 773,506 → 3,139,394）。
仍用 `lr_scheduler=none`（S2 上把全局阶段也换成 cosine 反而更差：1.6958 vs 1.5925 K）。

| S2 全局阶段（30 epoch 内 val RMSE 最优） | 值 |
|---|---|
| baseline（coarse 16 / w32 / m6） | 1.5925 K @ep29 |
| 扩容（coarse 32 / w48 / m12） | **0.9577 K @ep30（−39.9%）** |
| 同 epoch 对照 | ep7 2.235 → **1.408**；ep14 1.855 → **1.144** |

端到端验证分两步。先看只跑「Parent 扩容 + 1 epoch 局部预训练」（`outputs/level2_parentbig/`，
指标在 `test_metrics.json`；③ 阶段完全没跑）：

| 配置 | 测试 MAE | 测试 RMSE | max abs |
|---|---|---|---|
| baseline 满量 30/30/20 | 0.5896 K | 0.9816 K | 15.97 K |
| 扩容 Parent + 1 epoch 局部预训练 | **0.4669 K（−20.8%）** | **0.7696 K（−21.6%）** | 13.17 K |

这还**没有**训练条件阶段（条件投影仍是零初始化，等价于关掉条件），−21% 完全来自 Parent。

跑满 30/30/20 之后（`outputs/level2_parentbig_full/`，见 §11）：测试 **0.4142 / 0.6983 K（−29.7%）**，
比 1-epoch 版本又多 −11%；再叠上全尺度条件注入（`full`）是 **0.3927 / 0.6642 K（−33.4%）**。

S4（7 通道）同配置：全局阶段 val RMSE **2.3576 → 2.0376 K（−13.6%）**；
1 epoch 的 Child 只能到测试 1.3839 / 1.9044 K（比基线 1.3467 / 1.8472 K 差 2.8%），
但跑满 30/30/20 后是 **1.3002 / 1.8081 K（−3.5%）**，叠上 `full` 注入到 **1.2314 / 1.7100 K（−8.6%）**。
所以 §11.10 里「S4 这一格还没跑满、结论暂不写死」的那条现在有答案了：
**S4 的 Parent 改善幅度（−13.6%）远小于 S2（−39.9%），Child 必须跑满预算才能把剩下的部分吃掉。**

## 8. 为什么我不建议先上 GNO（以及什么情况下会选它）

1. **网格是规则的 64×64**：GNO 的一层就是「半径 `r` 内的邻居消息传递」，
   表达力被同感受野的 conv / attention / FNO 覆盖；它的优势场景（非规则几何、mesh-free、
   跨分辨率迁移）在本数据集里都不存在（所有样本固定 64×64，几何不随样本变化）。
2. **误差不在它擅长的频段**（§1：`k>=13` 只占 3%）。
3. **工程成本**：本机只有 `torch` + `numpy`（没有 `torch_geometric`），要自己写建图与邻居采样，
   每个 forward 都要重建图；而 §7 的 Parent 扩容只改三个超参，就拿到了 −40% 的 Parent 误差 / −21% 的端到端 MAE。
4. **如果算力一定要花在 Child 的「更强算子」上**，我会选**全分辨率 FNO（64×64，modes 16–24）**
   而不是 GNO：它同时解决无缝、感受野、条件可全尺度注入三个问题，还能直接复用 `fno.py`。
   DeepONet 的 branch/trunk 分解对「电平」问题确实对口（trunk 可以是坐标基 + 常数基），
   但那本质上是给全局路径换参数化——不如直接把 Parent 做强（§7 已验证）。

## 9. 建议的改进路线（按性价比排序）

| 优先级 | 改动 | 理由 | 预期 | 成本 |
|---|---|---|---|---|
| **P0** | Parent 扩容：`coarse 32 / width 48 / modes 12`，30–60 epoch | §3/§7：Parent 携带 100% 的电平误差，且 30 epoch 仍在降 | Parent val −40%（S2）/ −14%（S4），S2 端到端 **−21%** | 3 个超参 |
| **P0'** | 全尺度条件注入：现在 Child 只在 4×4 bottleneck 通过一个零初始化 1×1 conv 看到 Parent（等价于 4× 池化的低频图），改成每个 decoder 尺度都注入 + 拼一个全局上下文向量 | §4：条件准不准决定成败，而现有注入通道太窄（满量消融里条件分支只带来 0.6287 → 0.5896 K，−6.2%） | 吃满 §4 的 0.41/0.79 K 上限的一部分 | ~120 行（**已实现并验证**：`--condition-injection full`，+0.26% 参数；满量 A/B 实测 −5.2% / −5.3%，见 §11） |
| **P1** | 扩容后重跑满量 30/30/20，③ 阶段用 `none,none,cosine` | §11.3 已证 ③ 阶段 cosine 值 −10% | 再 −5~10% | 50–60 min/level |
| **P2** | 损失整形：高梯度区加权 / 梯度一致性项 | §2：高梯度 10% 像素的 MAE 是低梯度区的 2.5 倍，S4 热点 p95 误差 2.5 K | 改善尾部（RMSE/p99） | ~20 行 |
| **P3** | 8 折对称 TTA + 3 seed 集成 | 无架构风险、可叠加 | −3~8% | 推理 ×8 / 训练 ×3 |
| **P4** | 全分辨率 FNO Child（64×64, modes 16–24） | 若 P0/P0' 之后高频/中频占比上升，再上算子 | 视残余频谱而定 | ~150 行 |
| **P5** | GNO / 图神经算子 | 需要非规则网格或几何泛化时才值得 | 本数据集预期 ≈0 | 大 |

跨 case（S5）方向另算：那里主要矛盾是「温区不可迁移」（zero-shot 15.36 K、LOCO 23–30 K、
盲基线 4.994 K），**换算子完全不影响这条结论**；正确的动作是显式的温区条件或 per-case 校准
（用 support 集 fit 一个 offset/scale），见 S5 报告 §4/§5。

## 10. 复现命令

```bash
# 误差频谱 / 拼接缝 / 梯度 / 边界 / 平滑度
.venv/bin/python scripts/error_decomposition.py outputs/level2_full30/eval_report/eval_samples.npz
.venv/bin/python scripts/error_decomposition.py outputs/level4_full30/eval_report/eval_samples.npz

# Parent 偏差继承 + 条件 oracle + 电平可预测性
.venv/bin/python scripts/condition_oracle.py \
    --checkpoint outputs/level2_full30/best_ms_hto.pt --data-root train_data/s2 --scope level2
.venv/bin/python scripts/condition_oracle.py \
    --checkpoint outputs/level4_full30/best_ms_hto.pt --data-root train_data/s4 --scope level4

# A/B ①：Child 上下文翻倍（3.5 分钟级）
.venv/bin/ms-hto train --data-root train_data/s2 --scope level2 \
    --output outputs/level2_short_patch32 --patch-size 32 --patch-overlap 16 \
    --epochs-global 2 --epochs-local-pretrain 2 --epochs-conditional 2

# A/B ②：Parent 扩容（全局阶段 30 epoch）
.venv/bin/ms-hto train --data-root train_data/s2 --scope level2 \
    --output outputs/level2_parentbig --coarse-size 32 --width 48 --fno-modes 12 \
    --epochs-global 30 --epochs-local-pretrain 1 --epochs-conditional 1

# 满量 30/30/20：Parent 扩容 × 条件注入口径（§11 的 2×2 对照，四张卡各跑一个）
# levelN ∈ {level2, level4}，口径 ∈ {bottleneck, full}
CUDA_VISIBLE_DEVICES=0 .venv/bin/ms-hto train --data-root train_data/s2 --scope level2 \
    --output outputs/level2_parentbig_full --coarse-size 32 --width 48 --fno-modes 12 \
    --condition-injection bottleneck --epochs-global 30 --epochs-local-pretrain 30 \
    --epochs-conditional 20
CUDA_VISIBLE_DEVICES=3 .venv/bin/ms-hto train --data-root train_data/s2 --scope level2 \
    --output outputs/level2_parentbig_fullinj --coarse-size 32 --width 48 --fno-modes 12 \
    --condition-injection full --epochs-global 30 --epochs-local-pretrain 30 \
    --epochs-conditional 20
# S4（7 通道）同配置，把 --data-root/--scope/--output 换成 s4/level4/level4_parentbig_*
CUDA_VISIBLE_DEVICES=1 .venv/bin/ms-hto train --data-root train_data/s4 --scope level4 \
    --output outputs/level4_parentbig_fullinj --coarse-size 32 --width 48 --fno-modes 12 \
    --condition-injection full --epochs-global 30 --epochs-local-pretrain 30 \
    --epochs-conditional 20

# 跑完后：测试集指标 + 条件 oracle（判 P0' 是否吃到了 §4 的上限）
.venv/bin/ms-hto evaluate --checkpoint outputs/level2_parentbig_fullinj/best_ms_hto.pt \
    --data-root train_data/s2 --scope level2 --split test \
    --output outputs/level2_parentbig_fullinj/test_metrics.json
.venv/bin/python scripts/condition_oracle.py \
    --checkpoint outputs/level2_parentbig_fullinj/best_ms_hto.pt \
    --data-root train_data/s2 --scope level2 --json outputs/level2_parentbig_fullinj/oracle_test.json
```

注意：`full` 口径的 Child 参数更多，权重初始化消耗的随机数不同，会改变后续 DataLoader 的
shuffle 序列，所以两种口径的 **Parent 阶段不是逐位相同**（`bottleneck` 口径与
`outputs/level*_parentbig/` 逐位一致）；A/B 时必须同时看各自的 Parent val RMSE。

## 11. 满量 A/B ③：Parent 扩容 × 全尺度条件注入（P0'）

四张卡并行、每个 run 都是 30/30/20（`coarse 32 / width 48 / fno_modes 12`、seed 42），
`bottleneck` 与新增的 `full`（FiLM 注入三个 decoder 尺度 + 全局上下文，+8,224 参数 / +0.26%）
各跑 S2 与 S4 一格：

| level | 注入口径 | Parent 测试 MAE | ② best val | ③ best val | ③ 相对 ② | 测试 MAE | 测试 RMSE |
|---|---|---|---|---|---|---|---|
| S2 | `bottleneck` | 0.5387 K | 0.8195 | 0.8193 | −0.02% | 0.4142 K | 0.6983 K |
| S2 | `full` | 0.4969 K | 0.8017 | **0.7767** | **−3.1%** | **0.3927 K（−5.2%）** | **0.6642 K（−4.9%）** |
| S4 | `bottleneck` | 1.4597 K | 1.8755 | 1.8570 | −1.0% | 1.3002 K | 1.8081 K |
| S4 | `full` | 1.4511 K | 1.8289 | **1.7511** | **−4.3%** | **1.2314 K（−5.3%）** | **1.7100 K（−5.4%）** |

同一批 checkpoint 上的条件 oracle（`scripts/condition_oracle.py --split test`，
产物在各 run 目录的 `oracle_test.json`）：

| level / 口径 | Parent | 完整模型 | `oracle16` | `oracle32` | bias RMS（完整模型） |
|---|---|---|---|---|---|
| S2 `bottleneck` | 0.5387 | 0.4142 | 0.4112 | 0.2139 | 0.190 K |
| S2 `full` | 0.4969 | **0.3927** | 0.4288 | 0.2061 | 0.182 K |
| S4 `bottleneck` | 1.4597 | 1.3002 | 0.6545 | 0.5121 | 1.055 K |
| S4 `full` | 1.4511 | **1.2314** | 0.5369 | 0.4723 | 1.060 K |

![P0' 2×2 与 oracle16 天花板](figures/fig4_p0prime.png)

*图：四个 run 的测试 MAE（`test_metrics.json`）与同一 checkpoint 上的 `oracle16`
（`oracle_test.json`，虚线）。S2 的 `full` 柱已经压到自己的虚线以下，S4 的两根柱都远在虚线之上——
这就是「S2 卡 16×16 带宽、S4 卡 Parent 电平」的图形版本。*

三条结论：

1. **`full` 在两个 level 上都赢，幅度一致（−5.2% / −5.3%），代价只有 +0.26% 参数**；
   两个 level 的 Parent 测试误差只是小幅变化（S2 0.5387 → 0.4969、S4 1.4597 → 1.4511），
   所以不是「Parent 碰巧更好」带来的。
2. **旧口径下阶段 ③ 几乎空转**（S2 −0.02%、S4 −1.0%）：§4 里「条件只带来 −6.2%」不是条件没用，
   而是 4×4 那一条通道太窄；换成 `full` 后 ③ 阶段变成 −3.1% / −4.3%。
3. **S2 的完整模型已经打到它自己的 `oracle16` 以下**（0.3927 < 0.4288）：16×16 带宽不再是上限。
   而 **S4 仍是 2.3× `oracle16`**，`bias_rms` 1.06 K、Parent/完整模型偏差相关 0.97 ——
   S4 剩下的误差依旧是 **Parent 的电平误差**，下一杠杆是 Parent 的准确度（epoch / cosine / 容量），
   不是继续加宽注入通道。

默认值随之切换：`configs/ic_thermbench_s2.json` 的 `condition_injection` 改为 `"full"`；
`MSHTO(...)` 与 CLI 的默认值保留 `bottleneck`，旧 checkpoint 与原表格仍可原位复现
（`--condition-injection bottleneck`，回归测试 `test_default_config_selects_full_condition_injection`）。



