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

> 2026-11-30 实测：GNO（`--refiner-arch gno`）在 S2 上跑满 30/30/20 并与 U-Net 对齐 A/B，
> 结果是**形状项 −6.0%、电平项 +78.5%、总 MAE +10.4%**（电平项的差异来自 Parent 轨迹偏移，
> 不是算子本身）。即上面第 1–3 条成立，第 4 条「全分辨率 FNO 更对口」尚未实测。
> 完整表格见 [`docs/s2_gno_child_report.md`](s2_gno_child_report.md)。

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

## 12. 显式电平分支：把「电平 + 形状」拆成两条通路（`--level-branch`）

§3–§5 的结论是「剩下的差在 Parent 的电平上，而且电平是布局的函数、不是几个全局矩的函数」。
§11 又把 Parent 的容量与条件带宽加到了头，于是这次直接改**参数化**而不是继续加料：

```
T = level + T_residual,      level = mean(T)
```

| 通路 | 结构 | 输出单位 | 约束 |
|---|---|---|---|
| 电平 | 共享谱卷积主干 → `GlobalAvgPool` → `Linear(width,width)+GELU+Linear(width,1)`（占 +2,401 参数，S2 `full` 口径 3,147,618 → 3,150,019，**+0.076%**） | `(300+15.18·z) K` | 逐样本标量 |
| 残差场 | Parent 的 `output_projection`（与基线同一个卷积）+ Refiner | `12.62·z K` | **强制去均值**：`_mean_free` 在 Parent 出口和 `forward` 各做一次 |

三个设计选择及其理由：

1. **池化放在主干之后，而不是输入上。** §5 的探针用「输入全局矩 + 二次项」只能做到 1.93 K MAE；
   电平要看的是**布局**，所以让 FNO 先在 32×32 上把场编码出来，再对特征图做全局平均。
   `predict_level` 可以只跑主干量这条通路的电平精度（不经过 Refiner），实测值见 §12.2。
2. **残差场强制去均值。** 直流分量只有一个来源，两个头不会「互相挪电平」——这也让
   `predict_parent_coarse` 的初始输出与基线 Parent 的输出在电平上严格一致（回归测试
   `test_level_branch_initial_output_equals_composed_parent`）。
3. **两项损失各自按自身尺度归一化**（`level_std` = 15.18 K，`residual_std` = 12.62 K，
   由 `compute_standardizer` 用 ANOVA 恒等式 `target_var = level_var + residual_var` 一起统计，
   S2 实测 `19.742² = 15.180² + 12.622²`）：

   ```
   loss = MSE(residual/12.62) + λ · MSE(level/15.18),   λ = --level-loss-weight（默认 1.0）
   ```

   基线只有一个 `MSE(T/19.742)`，形状误差的相对权重被压成 `(12.62/19.74)² = 0.41`；
   拆开后 `λ=1` 就是电平与形状**等权**，形状误差的相对权重放大 **2.4×**。S4 更极端：
   全量数据上 `level_std = 27.15 K` / `target_std = 29.12 K`（电平占 **86.9%** 的能量），
   放大倍数是 `(29.12/10.55)² = 7.6×`——这也是下一步把同一 A/B 搬到 S4 的理由。

顺带一个必须记住的坑：这次改动一开始把 `_mean_free` 无条件加进了 `predict_parent_residual`，
`level_branch=False` 的基线因此丢掉了直流分量——训练损失看起来一切正常（0.008），
Val RMSE 却卡在 **15.45 K**（≈ `level_std`）几乎不降。修好后基线逐 epoch 位级复现历史
（`2.5740 / 2.1133 / 1.8401 / …`，与 `outputs/level2_parentbig_fullinj` 完全一致），
回归测试是 `test_disabled_level_branch_keeps_the_dc_component`。

A/B 口径（`/tmp/ab_base.json` vs `/tmp/ab_level.json`，两卡并行、同 seed 42、30/30/20、
`coarse 32 / width 48 / modes 12 / full`）：唯一差别是 `level_branch` 与 `level_loss_weight`。

```bash
# 基线（= 历史口径）
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m ms_hto.cli train --config /tmp/ab_base.json \
  --output outputs/level2_ab_base_seed42
# 电平分支
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m ms_hto.cli train --config /tmp/ab_level.json \
  --output outputs/level2_ab_level_seed42
# 拆解报告（电平 / 形状两项，平方误差严格可加）
python3 scripts/level_ab_report.py \
  --checkpoint outputs/level2_ab_base_seed42/best_ms_hto.pt \
  --checkpoint outputs/level2_ab_level_seed42/best_ms_hto.pt \
  --data-root train_data/s2 --scope level2 --split test \
  --json outputs/level2_ab_level_branch.json
```

### 12.1 分阶段 val RMSE（1200 个验证样本）

| 阶段 | 基线 best@epoch | 电平分支 best@epoch | 相对 |
|---|---|---|---|
| ① global | 0.9194 @28 | **0.8981 @29** | −2.3% |
| ② local_pretrain | 0.8027 @15 | **0.7691 @27** | −4.2% |
| ③ conditional | 0.7752 @17 | **0.7599 @15** | −2.0% |

三段都更早收敛、且每一段的底都更低；②的收益最大——那一段正好是「只练场分支」的阶段，
电平不再和形状抢同一份梯度。

### 12.2 测试集（3000 样本）的误差拆解

`best_global.pt`（纯 Parent，`ms-hto evaluate`）：

| run | 测试 MAE | 测试 RMSE |
|---|---|---|
| 基线 | 0.4969 K | 0.7970 K |
| 电平分支 | **0.4782 K（−3.8%）** | **0.7724 K（−3.1%）** |

`best_ms_hto.pt`（完整模型，`scripts/level_ab_report.py`，
`RMSE² = 电平 RMSE² + 形状 RMSE²`）：

| run | 测试 MAE | 测试 RMSE | 电平 MAE | 电平 RMSE | 形状 RMSE | bias | `dc_share` | 最大误差 |
|---|---|---|---|---|---|---|---|---|
| 基线（= `level2_parentbig_fullinj`） | 0.3914 K | 0.6629 K | 0.1137 K | 0.1809 K | 0.6377 K | −0.029 K | 7.5% | 11.87 K |
| `--level-branch` λ=1 | **0.3858 K（−1.4%）** | **0.6478 K（−2.3%）** | 0.1181 K | **0.1633 K（−9.7%）** | **0.6269 K（−1.7%）** | −0.030 K | **6.4%** | **11.01 K（−7.3%）** |

（第一行与 §11 表里的 0.3927 / 0.6642 只差 0.3%：同一份配置重训不是逐比特可复现的，
refiner 阶段从第 4 位小数开始分叉；① 阶段是逐比特一致的，见 §12 末尾。）

四条读数：

1. **电平项是主要收益来源**（RMSE −9.7%），**形状项也真的降了**（−1.7%）——把它拆开才看得见，
   而在只看总 RMSE 的口径里，这两项加起来只有 −2.3%。
2. **电平 MAE 反而略升**（0.1137 → 0.1181，+3.9%），因为电平头把误差分布从「少数大偏差」
   改成了「更多小偏差」（逐样本 `|电平误差|`，`scripts/level_ab_report.py` 的 JSON 里）：

   | run | 均值 | p50 | p90 | p99 | 最大 | `>0.5 K` 占比 |
   |---|---|---|---|---|---|---|
   | 基线 | 0.1137 | **0.0681** | 0.2608 | 0.6886 | 1.8055 | 2.5% |
   | `--level-branch` | 0.1181 | 0.0866 | **0.2551** | **0.5224（−24%）** | **0.9021（−50%）** | **1.3%** |

   也就是说基线那 0.18 K 的电平 RMSE 其实来自 **1–2.5% 的离群样本**（最大偏 1.8 K），
   显式电平头把尾巴砍掉一半、代价是中位数从 0.068 K 涨到 0.087 K。
   对「最大绝对误差」这类指标这是净赚（总最大误差 11.87 → 11.01 K）。
3. `headMAE == 电平 MAE`（0.118084 vs 0.118084，差 <1e-6 K）：完整模型的逐样本均值**完全**
   由电平头给出，场分支没有偷渡直流分量——这是 `_mean_free` 的设计承诺，这条等式就是它的验收指标。
   反过来说，**现在剩下的电平误差就是电平头本身的误差**，要再降只能改进这条通路
   （更宽的隐层 / 让 Refiner 的条件也参与电平，而不是继续调 λ）。
   收缩诊断（`slope`，逐样本「预测电平 ~ 真值电平」）也给不出问题：0.9978 → 0.9990，
   两边的电平都在正常跟踪真值。
4. 形状误差的绝对量仍然占大头（0.627 K vs 总 0.648 K，`dc_share` 只有 6.4%），
   说明这条线的天花板已经不在电平上：**下一步该练形状**（更大 patch / 更深的 Refiner），
   而不是继续加权 λ。

### 12.3 S4 上的同口径 A/B：收益更大，但**来自相反的一侧**

配置与 §12 完全同源（`coarse 32 / width 48 / modes 12 / full`、seed 42、30/30/20，val 1200 /
test 3000），唯一的差别仍是 `level_branch`；产物 `outputs/level4_parentbig_fullinj`（基线，与
§11 同一个 run）与 `outputs/level4_ab_level_seed42`（电平分支）。

分阶段 val RMSE：

| 阶段 | 基线 best@epoch | 电平分支 best@epoch | 相对 |
|---|---|---|---|
| ① global | 2.0048 @27 | **1.7069 @27** | −14.9% |
| ② local_pretrain | 1.8289 @21 | **1.6222 @14** | −11.3% |
| ③ conditional | 1.7511 @20 | **1.6092 @18** | −8.1% |

测试集拆解：

| run | 测试 MAE | 测试 RMSE | 电平 MAE | 电平 RMSE | 形状 RMSE | bias | `dc_share` | slope |
|---|---|---|---|---|---|---|---|---|
| 基线 | 1.2314 K | 1.7100 K | 0.7346 K | 1.0596 K | 1.3421 K | −0.025 K | 38.4% | 0.9955 |
| `--level-branch` λ=1 | **1.1284 K（−8.4%）** | **1.5832 K（−7.4%）** | 0.8503 K（+15.7%） | 1.2105 K（**+14.2%**） | **1.0205 K（−24.0%）** | −0.208 K | 58.5% | 0.9827 |

（`slope` = 逐样本「预测电平 ~ 真值电平」的回归斜率，1.0 为无收缩。`ms-hto evaluate` 的最大绝对
误差同时从 16.13 K 变成 **18.05 K**——电平变差直接体现在那里。）

四条读数：

1. **总误差的收益比 S2 大一个量级**（−7.4% vs −2.3%），方向和 §12 末尾的预测一致：电平占的
   能量越多（86.9% vs 59.1%），把 DC 从「和形状抢梯度」的场分支里拆出去的回报越大。
   val 上同向（1.7511 → 1.6092，−8.1%），不是测试集挑出来的。
2. **但收益全部来自形状，电平项反而变差**：形状 RMSE −24.0%，电平 RMSE **+14.2%**
   （1.06 → 1.21 K），偏置 −0.025 → −0.208 K。整条分布都在变差而不是只有尾部：
   逐样本 `|电平误差|` 的 p50 0.509 → 0.606 K、p99 3.83 → 4.16 K、`>0.5 K` 占比 50.7% → 57.2%，
   `ms-hto evaluate` 的最大绝对误差 16.13 → 18.05 K。`dc_share` 38.4% → 58.5%：
   改完之后 **S4 的主要误差源变成了电平**，而 S2 改完之后主要误差源是形状。
3. **不是电平头坏了，更像是小头扛不住 S4 的摆幅**：head 的 `corr` 0.99918（场分支 0.99926）、
   `slope` 0.9827（场分支 0.9955）——它在正常跟踪，只是**系统性低估 0.21 K 并收缩 1.7%**。
   基线把 DC 交给 3.1 M 参数的输出层（每个像素都给梯度），在 σ(level)=27.15 K 的摆幅上就是比
   2,401 参数的 `GlobalAvgPool → MLP` 更准；`headMAE == 电平 MAE`（0.8503）说明这 0.21 K
   就是头自己的误差，不是场分支漏过去的。
4. **结论：显式电平是「拿电平头的容量换场分支的自由」。** 在 S2（DC 小、形状是瓶颈）几乎白拿
   −2.3%；在 S4（DC 大、形状更难）换来 −24% 的形状误差，代价是电平 +14%。要两头都要，
   下一步该给电平头加容量/输入（更宽的头、把条件嵌入也喂进去），或者先验证「加大 λ 能否补回
   这 0.2 K」（`--level-loss-weight 2`），而不是继续在 S2 上调 λ。

同一个改动在两个 level 上对电平项的作用方向相反，这件事本身就说明**只看总 RMSE 会把结构读反**：
S2 上「电平 −9.7% + 形状 −1.7%」，S4 上「电平 +14.2% + 形状 −24.0%」，总 RMSE 却都变好。

## 13. 补充：同参数量零分解基线（2026-12-02）

本文档所有「该动 Parent / 该加条件带宽」的结论都以**保留 Parent-Child 分解**为前提。
补上同参数量基线后这个前提本身被动摇了：2.94M 全图 U-Net（单阶段 60 epoch，无 Parent、无 patch）
在 S2 test 上 **MAE 0.2531 / RMSE 0.3927 K**，优于 3.15M MS-HTO 的 0.3858 / 0.6478 K，
且电平项（0.0752 vs 0.1181）也更好；全分辨率 FNO（3.28M）只有 0.3814 / 0.6222 K。
换句话说，本文档里「条件 oracle 换真值能到 0.4148 K」这类上界，**已经被一个不做分解的
普通卷积网络在不换条件的情况下超过了**（0.2531 K）—— 这些诊断量化的是
「在分解框架内如何变好」，不是「这个框架是不是必要的」。
实现与复现见 `docs/s2_experiment_report.md` §11.13 与 `scripts/train_baseline.py`。





