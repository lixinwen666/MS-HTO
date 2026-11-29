# MS-HTO × IC-ThermBench S5 实验报告：leave-one-case-out few-shot

## 1. 为什么 S5 需要单独协议

S5（`level5_steady`）是 IC-ThermBench 的 held-out 档位：输入 `(5000, 7, 1, 64, 64)`、输出
`(5000, 1, 64, 64)`，由 5 个 case × 1000 帧组成，随包发布 `manifest.json`。直接拿它当训练集是不允许的，
`split_indices()` 也明确拒绝 `level5` 的 `train`/`val`
（见 `tests/test_model.py::test_s5_cannot_be_used_as_standard_training_data`）。

三个必须先查清的事实（本次实测）：

1. **manifest 的 `index` 是 case 内序号，不是全局下标**。`manifest.json` 是 5000 条
   `{"case": "Case11", "index": 0..999}`，按 case 分块；只有**列表位置**对应 `.mat` 的样本下标。
2. **块内统计一致、跨块统计差异大**，说明按位置对齐是对的：

   | 块（位置） | case | 输入通道均值（7 个） | `T` 均值 ± std | `T` 范围 | 前半块 `T` 均值 | 后半块 `T` 均值 |
   |---|---|---|---|---|---|---|
   | 0–999 | Case11 | 2.74 / 36.35 / 36.35 / 31.98 / 312.85 / 5387 / 0.01 | 331.35 ± 13.26 | 299.5–384.1 | 331.72 | 330.97 |
   | 1000–1999 | Case12 | 57.21 / 19.00 / 19.00 / 55.20 / 313.09 / 4959 / 0.02 | 392.25 ± 37.26 | 311.0–523.2 | 393.78 | 390.72 |
   | 2000–2999 | Case13 | 8.95 / 29.00 / 28.35 / 24.42 / 313.25 / 5471 / 0.01 | 319.62 ± 9.44 | 298.7–350.0 | 319.77 | 319.47 |
   | 3000–3999 | Case14 | 35.79 / 17.00 / 17.00 / 60.56 / 313.09 / 5438 / 0.03 | 335.37 ± 16.87 | 299.9–407.0 | 335.41 | 335.33 |
   | 4000–4999 | Case15 | 16.22 / 17.55 / 17.55 / 66.70 / 312.95 / 4994 / 0.03 | 336.92 ± 13.87 | 302.8–386.6 | 336.51 | 337.33 |

   case 间 `T` 均值跨越 319.6–392.3 K（73 K），而块内前后半差 < 2 K。
3. **跨档位直接迁移不可用**：把 S4（同为 7 通道）的模型零样本用到 S5，MAE 14.48 K / RMSE 19.27 K /
   最大误差 81.97 K（`outputs/level5_zeroshot_from_s4`，用 S4 短训练 checkpoint `outputs/level4_short`，
   5000 个样本一起评），比「每个样本猜自身均值」的 4.99 K 还差 2.9 倍；
   全局偏置 +11.84 K，去掉偏置后仍有 6.54 K。换成 S4 满量 checkpoint、按 LOCO 的 query 逐 case 评，
   均值 15.36 K（逐 case 5.68–21.98 K，`outputs/s5_zeroshot_baseline.json`，见 §4.1），结论不变。
   用 S5 自己的 oracle 归一化重算反而更差（完整模型 20.59 K），说明问题不是量纲，而是跨 case 迁移本身。

所以 S5 的正确问法是「**换一个没见过的 case、只给少量样本，还能剩多少精度**」，这需要按 case 留一的协议。

## 2. 协议定义（leave-one-case-out few-shot）

对每个 fold（留出 case `c`）：

1. `query` = case `c` 的全部 1000 个样本；
2. `support` = 其余 4 个 case 的样本，每个 case 取 `K` 个（默认 200，共 800）；
3. **归一化统计量只在 support 上估计**（`compute_standardizer(..., indices=support)`），
   被留出的 case 既不参与训练也不参与归一化；为把「归一化」与「迁移」两件事分开，
   另跑一组 `--standardizer-from` 对照，固定用 S4 训练集的统计量（见 §4.4）；
4. support 内部按 case **分层**再留 `val_fraction`（默认 10%，即每 case 20/200）做早停，
   三段式训练（global → local_pretrain → conditional）与 S2 完全同一套 `train_pipeline`；
5. 报告 4 组指标：完整模型（`use_condition=True`）、去掉条件分支（`use_condition=False`）、
   Parent-only，以及**输入盲基线**——把每个样本自身的空间均值当预测（不读输入，只用真值）。

「输入盲基线」是这个协议里最重要的对照：S5 的单个 case 内部温度场非常均匀（例如 Case13 的
`T` std 只有 9.44 K），猜自身均值的 MAE 只有 1.72 K。如果模型连这个都打不过，就说明它的「预测」
其实是在靠 case 级先验凑数。

## 3. 实现与用法

- 数据层（`src/ms_hto/data/ic_thermbench.py`）：`load_case_manifest()`（按位置对齐 case）、
  `leave_one_case_out_indices()`、`stratified_holdout_indices()`、`MatThermalDataset(indices=...)`、
  `compute_standardizer(..., indices=...)`、`load_standardizer()`（读 `normalization.json`）、
  `sample_count()`/`input_channels()`。
- 协议层（`src/ms_hto/few_shot.py`）：`FewShotSettings`、`run_fold()`、`run_leave_one_case_out()`，
  支持 `--init-from`（用 S4 完整 checkpoint warm start，通道数必须一致）与
  `--standardizer-from`（固定归一化统计量，默认 support-only）。
- CLI：`ms-hto few-shot`；汇总脚本：`scripts/few_shot_report.py`；诊断脚本：
  `scripts/fold_diagnostics.py`（归一化统计量 vs query 真实温区）、
  `scripts/fold_bias_diagnostic.py`（偏移/形状分解）、
  `scripts/s5_zeroshot_baseline.py`（零样本下界）、
  `scripts/s5_case_stats.py`（case 级通道统计）。
- 测试：`tests/test_few_shot.py`（manifest 对齐、留一划分、分层切分、显式 indices、
  support-only 归一化、`load_standardizer()`、端到端 fold、输出目录保护、通道数不匹配保护、CLI 参数）。

```bash
ms-hto few-shot --data-root train_data/s5 --output outputs/level5_few_shot_loco \
  --support-per-case 200 --device cuda

python3 scripts/few_shot_report.py outputs/level5_few_shot_loco \
  --output docs/s5_few_shot_table.md
```

## 4. 结果

5 个 fold 全跑（每个 fold 30/30/20、`batch_size 8`、`num_workers 0`、seed 42 起逐 fold +1），
单次运行约 25 分钟（RTX 4090）。表中「full」= `best_ms_hto.pt`（Parent+Refiner+条件注入），
「parent」= `best_global.pt`，「blind」= 输入盲基线（预测每个样本自身的空间均值）；
所有数字是 5 个 fold 的均值，逐 fold 明细见 [`docs/s5_few_shot_table.md`](s5_few_shot_table.md)。

### 4.1 主实验与对照组（K=200/case，从零训练）

| 运行 | K | lr | init | full MAE | full RMSE | parent MAE | blind MAE | full/blind |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 零样本对照 `outputs/s5_zeroshot_baseline.json`（不训练） | 0 | — | S4 满量 `best_ms_hto.pt` | 15.363 K | 18.705 K | — | 4.994 K | 0.31× |
| `level5_few_shot_loco` | 200 | none | scratch | 29.485 K | 34.315 K | 30.023 K | 4.994 K | 0.17× |
| `level5_few_shot_loco_k50` | 50 | none | scratch | 25.766 K | 30.409 K | 26.088 K | 4.994 K | 0.19× |
| `level5_few_shot_loco_cosine` | 200 | cosine | scratch | 28.627 K | 33.325 K | 29.054 K | 4.994 K | 0.17× |
| `level5_few_shot_loco_s4init` | 200 | none | S4 `best_ms_hto.pt` | **23.194 K** | **25.865 K** | 23.491 K | 4.994 K | 0.22× |
| `level5_few_shot_loco_fixednorm` | 200 | none | scratch（固定 S4 归一化） | 30.490 K | 35.196 K | 30.631 K | 4.994 K | 0.16× |

结论很直接：**在 leave-one-case-out 口径下，模型（15–30 K）远不如「猜每个样本自身的均值」（4.994 K）**。
这与 S2–S4 上 0.59–1.35 K 的成绩不矛盾——那是同一 case 内的插值；换成没见过的 case，
误差跳升一个数量级。§4.4/§4.5 说明这不是训练不充分，而是**case 级绝对温度不可迁移**。

值得单独指出的是零样本那一行：**不训练（S4 权重直接评 S5，15.36 K）反而比任何一组 LOCO
微调都好**（最好的 `s4init` 是 23.19 K），Case12 差得最夸张（10.05 K vs 52.38 K）。
原因在 §4.4 已经排除过归一化：LOCO 的 support 来自 4 个温区差异极大的 case（320–392 K），
微调学到的「平均温区」与留出 case 无关（§4.5 的 r = −0.08），反而覆盖掉了 S4 权重里已经部分成立的标定。
**「多给 800 个样本」在跨 case 口径下是负收益**，这也是 §5 结论的核心证据之一。

### 4.2 K 从 200 降到 50 反而更好

`K=50`（每 case 50 个样本，共 200）比 `K=200`（共 800）的均值低 3.7 K（25.77 vs 29.49）。
这不是「样本越少越好」，而是两条 run 的误差都由 case 级偏移主导（§4.5），
而偏移的方向/幅度对 support 的抽样很敏感：K=50 时 support 统计量噪声更大，恰好让
Case14 大幅改善（34.33 → 17.48 K），而 Case15 略升（9.30 → 10.56 K）。
换句话说，**这个区间的差异说明不了 few-shot 的数据效率**，只说明协议不稳。

### 4.3 S4 warm start 是唯一稳定的增益

用 S4 满量模型的完整 checkpoint 初始化（S4/S5 都是 7 通道，通道数一致）后，
5 个 fold 里 3 个变好、均值 23.19 K（−21.3% vs 从零），Case11 从 24.15 → 13.01 K、
Case14 从 34.33 → 12.77 K；但 Case13（18.99 → 18.41）与 Case12（60.66 → 52.38）仍然是
几十 K 的量级。也就是说 warm start 让模型「更会用输入」，却依然改不了 case 级温区的错位。

`cosine` 学习率在 S5 上没有 S2 那样的收益（28.63 vs 29.49，−2.9%，方向一致但不显著），
与 §4.5 的判断一致：**瓶颈不在优化，而在信息**。

### 4.4 固定归一化（S4 统计量）没有改善

`--standardizer-from outputs/level4_full30/normalization.json` 把归一化从 support 换成
S4 训练集的固定统计量（`target_mean 356.30 K / std 29.17 K`），以排除「support 统计量随 fold 漂移」这个变量。
5 个 fold 全部跑完（约 22 分钟）：

| fold | support-only raw MAE | 固定 S4 归一化 raw MAE | Δ | 归一化中心 → query 真值均值 |
| --- | --- | --- | --- | --- |
| Case11 | 24.146 K | 23.366 K | −0.780 K | −24.9 K |
| Case12 | 60.663 K | 59.530 K | −1.133 K | +35.9 K |
| Case13 | 18.985 K | 18.529 K | −0.456 K | −36.7 K |
| Case14 | 34.334 K | 41.042 K | +6.708 K | −20.9 K |
| Case15 | 9.296 K | 9.980 K | +0.684 K | −19.4 K |
| **均值** | **29.485 K** | **30.490 K** | **+1.005 K** | — |

把归一化中心整体挪动 19–37 K，MAE 只变化 −1.1 ~ +0.7 K（Case14 例外，+6.7 K），
**方向和幅度都不跟随中心偏移**。这说明误差不是「归一化量纲」造成的，而是一个 fold 内
模型输出与真值之间的整体错位（§4.5），换中心只是把这种错位换个位置。
结论：**固定归一化不可行，瓶颈在模型没有把「输入里的功率水平」映射成绝对温度**（§4.6）。

### 4.5 误差分解：case 级偏移 vs 形状误差

用 [`scripts/fold_bias_diagnostic.py`](scripts/fold_bias_diagnostic.py) 重新在每个 fold 的
`best_ms_hto.pt` 上推理，把 query 误差拆成三档（`outputs/s5_bias_diagnostic.json`）：

| 运行 | bias = mean(pred−truth) | raw MAE | debiased MAE | centered MAE | pred 均值范围 |
| --- | --- | --- | --- | --- | --- |
| K=200 从零 | −5.40 K | 29.485 K | 13.404 K | 4.478 K | 307.2–369.7 K |
| K=50 从零 | −8.55 K | 25.766 K | 12.235 K | 4.224 K | 311.0–352.1 K |
| K=200 cosine | −6.19 K | 28.627 K | 12.928 K | 4.575 K | 306.8–366.3 K |
| K=200 S4 warm start | −7.78 K | 23.194 K | **9.490 K** | 4.437 K | 318.3–356.3 K |
| K=200 固定 S4 归一化 | −2.99 K | 30.490 K | 12.878 K | 4.703 K | 308.0–376.4 K |

- `debiased` = 每个 fold 只减掉**一个常数**（该 fold 预测减真值的平均偏移）；
- `centered` = 每个样本各自把自身的空间均值换成真值均值（等价于盲基线的口径，属 oracle 诊断）。

![S5 LOCO 逐 fold 误差与 bias/shape 分解](figures/fig5_s5_loco.png)

*图：左 = 5 个 run 的逐 fold 原始 MAE（柱为均值、黑点为单个 fold），绿虚线是盲基线 4.99 K；
右 = 同一批 fold 的 raw / debiased / centered 均值（`scripts/plot_figures.py --fig fig5`）。
五组柱子的 centered 都在 4.2–4.7 K，与盲基线同量级，而 raw 是 23–30 K。*

逐 fold 的 bias 从 −64.2 K（K=50 的 Case12）到 +41.0 K（固定归一化的 Case14）不等，而 `debiased`
一减就是一倍以上的改善（29.49 → 13.40 K）。**一个 fold 一个标量就能解释掉一半以上的误差**，
说明主因是整体温区错位；`centered` 只剩 4.2–4.7 K，与盲基线（4.99 K）同一水平，
说明「形状」这一层模型也没有比「平坦场」强多少（Case15 例外，centered 仅 1.7–3.6 K）。

一个更锐利的细节：**20/25 个 fold 的 `|bias|` 与 `raw MAE` 只差 0.001–0.01 K**（4 组 run 的
Case11–Case14 全部命中，再加 S4 warm start 的 Case15）。`|bias| = MAE` 意味着逐像素误差几乎全部同号——
预测就是把真值整场平移了一个常数，几乎没有「这边高那边低」的抵消。5 个例外全部是 Case15
（差值 1.4–4.8 K），它恰好是形状最平坦、盲基线最低（2.41 K）的 case。配合 `centered` 的 2.6–6.6 K，
可以下结论：**模型把场的形状学得不错，但把「这个 case 应该在哪条等温线上」丢了**。

更直接的证据是逐 case 的预测均值：**5 个 fold 的预测均值（306–376 K）与真值均值
（319.6–392.3 K）几乎不相关**——用固定归一化那一组算，5 个 case 上两者的 Pearson r = **−0.08**
（K=200 从零同样是 −0.08）。Case12 的真值均值最高（392.3 K）却总被低估 52–64 K，
Case14 反而被高估最多。也就是说模型的 case 级输出既不跟随归一化中心、也不跟随真值：
**绝对温区的信息根本没有进入模型**，这不是「偏移方向错了」，而是「没有方向」。

### 4.6 为什么 case 级温区学不到：通道统计

[`scripts/s5_case_stats.py`](scripts/s5_case_stats.py) 的逐 case 通道统计（每 case 1000 帧）：

| case | ch0（功率，mean/std） | ch1 = ch2 | ch3 | ch4（≈313 K 基底） | ch5 | ch6 | 目标 T mean/std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Case11 | 2.74 / 4.44 | 36.35 / 21.32 | 31.98 / 45.58 | 312.85 / 8.65 | 5387 / 5166 | 0.01 / 0.01 | 331.35 / 13.26 |
| Case12 | 57.21 / 53.92 | 19.00 / 11.14 | 55.20 / 49.08 | 313.09 / 8.62 | 4959 / 4812 | 0.02 / 0.02 | 392.25 / 37.26 |
| Case13 | 8.95 / 17.78 | 29.00 / 17.01 | 24.42 / 41.63 | 313.25 / 8.76 | 5471 / 5197 | 0.01 / 0.01 | 319.62 / 9.44 |
| Case14 | 35.79 / 90.62 | 17.00 / 9.97 | 60.56 / 48.28 | 313.09 / 8.58 | 5438 / 5155 | 0.03 / 0.03 | 335.37 / 16.87 |
| Case15 | 16.22 / 11.91 | 17.55 / 10.29 | 66.70 / 46.61 | 312.95 / 8.59 | 4994 / 5023 | 0.03 / 0.03 | 336.92 / 13.87 |

帧级相关（每 5 帧取一帧，1000 帧）与目标均值：`ch0 +0.690`、`ch6 +0.519`、`ch5 −0.358`、
`ch4 +0.252`，其余 |r| < 0.35。也就是说 **ch0 的功率水平是唯一和温区强相关的输入**，
但它只解释了 48% 的方差，且 case 之间并不单调（Case11 的 ch0 最低 2.74，T 却不是最低；
Case14 的 ch0 35.79 > Case15 16.22，T 却更低）。ch1 = ch2 两列完全相同，ch4 在 5 个 case 上
几乎不动（±0.4 K），都没有 case 级信息量。

所以 LOCO 的正确描述是：**给定 4 个 case 的 800 个样本，模型能学会这 4 个 case 的「功率 → 温区」
查表（support 上 val MAE 1 K 量级），但学不到跨 case 的物理外推**；第 5 个 case 的温区落在表外，
输出就退化到一个与它无关的水平上（逐 case 预测均值 306–376 K，与真值均值相关 r = −0.08），
误差 ≈ |case 均值 − 模型输出水平|，而后者既不是 support 均值也不是归一化中心（§4.4）。

## 5. 讨论

### 5.1 四个口径要分开看

| 口径 | 数据 | 测试 MAE | 说明 |
| --- | --- | --- | --- |
| 同 case 插值 | S2 / S3 / S4 满量（§11.2、§11.8） | 0.590 / 0.717 / 1.347 K | 训练与测试来自同一 case 的同一温区 |
| 跨 case 零样本 | S4 权重直接评 S5 | 15.363 K | 不训练，只换数据 |
| 跨 case 外推 | S5 LOCO（本报告） | 23.19–30.49 K | 留出 case 完全不参与训练与归一化 |
| 输入盲 | S5 query | 4.994 K | 预测每个样本自身的空间均值（oracle 均值） |

模型在同 case 插值上比盲基线好 5.8–17.2 倍，在跨 case 外推上却比盲基线差 3.1–6.1 倍。
**这不是同一件事的两个数字，而是两种能力**：S2–S4 证明「给定温区，能重建场」，S5 证明
「温区本身没有被迁移」。论文里必须同时报告这两条，否则 0.59 K 会被误读成「可用于新 case」。
更值得注意的是**零样本（15.36 K）优于所有微调结果**：在跨 case 口径下，S5 的 800 个 support
样本是负收益，说明问题不在「样本不够」，而在「样本覆盖的温区与目标温区无对应关系」。

![四种评估口径的误差量级](figures/fig6_regimes.png)

*图：同一批 checkpoint 在四种口径下的 MAE（对数轴，`scripts/plot_figures.py --fig fig6`）。
同 case 插值 0.39–1.23 K 在盲基线（4.99 K）之下，跨 case 的零样本（15.36 K）与 LOCO（23.19–30.49 K）
在它之上——粉色带是 5 个 LOCO run 的均值区间。*

### 5.2 Refiner 与条件分支在 LOCO 下失效

逐 fold 的 `full vs parent` 增益只有 +0.3% 到 +7.7%（4 组 run 的均值 1.4%–2.5%），
且 K=50 的 Case14（−1.2%）、cosine 的 Case14（−1.5%）都是负的；
`full_without_condition` 与 `full` 的均值差 ≤ 0.03 K（逐 fold −0.02 ~ +0.09 K，见 `fold.json`）。
这与 S2 的结论一致：
**条件分支只是把 Parent 的场注入 Child，Parent 的绝对温区错了，注入的就是错的低频**。
在 LOCO 下 Parent MAE 本身就有 23–30 K，Refiner 再怎么修也修不回来。

### 5.3 下一步（按性价比排序）

1. **给模型显式的 case 级标定**：ch0（功率）均值与目标温区的帧级相关是 +0.69，把
   `mean(ch0)`、`mean(ch4)` 这类全局统计量走 FiLM 注入 Parent，比让 UNet 自己从 64×64 里
   推温区更靠谱；这也是 S2–S4 上「条件注入」那一套的另一种用法（注入标量统计而不是粗场）。
2. **per-sample 归一化**：用输入自身的统计量做标准化，让「绝对温区」由模型显式输出，
   而不是隐含在 support 的 `target_mean` 里；本报告 §4.4 已经证明固定 S4 统计量也救不回来，
   所以必须让温区成为显式的预测目标。
3. **把 `centered MAE` 作为标准指标**：它把「温区」与「形状」分开，能防止用盲基线刷低 MAE。
   `scripts/fold_bias_diagnostic.py` 已经可以直接产出。
4. **换协议**：真正的工程问题不是「5 个 S5 case 互相留一」，而是「S2–S4 预训练 + 少量 S5 标定
   样本」；需要 S5 每个 case 内部再切出标定集/测试集，并按 case 报告，而不是按样本随机切。

### 5.4 结论

在 leave-one-case-out 口径下，MS-HTO 的绝对精度不可用（23–30 K vs 盲基线 4.994 K，甚至不如
不作任何微调的零样本 15.36 K），误差的 55%（K=200：29.49 → 13.40 K）可以由每个 fold 一个常数
偏移解释掉，剩下的 4.2–4.7 K 与「平坦场」同量级。S4 warm start 是唯一稳定的增益（−21.3%），
cosine 与 K 的变化都不显著。**S5 的价值在于把「迁移」这件事量化出来**：它明确告诉我们，
模型目前学到的是 case 内的「功率 → 温度场」映射，而不是跨 case 的标定关系；下一步应当显式建模
温区，而不是继续加网络容量。

## 6. 局限

1. **只有 5 个 case，且每个 fold 的 query 是同一 case 的 1000 帧**；帧间高度相关，等效样本数远小于 1000，
   fold 之间的差异主要反映 case 难度，不能当作独立同分布样本做显著性检验。
2. **support 只来自 S5 的其余 4 个 case**：这既不是「S2–S4 预训练 + S5 微调」的迁移口径，也不是
   「只用 K 个样本从零训练」的极端口径，读数字时要同时看 K 与 init。
3. **case 内温度场非常均匀**，输入盲基线就很强（Case13 仅 1.72 K），所以绝对 MAE 低不等于学到了物理；
   必须同时看 full/blind 比值与 Parent→Refiner 的增益。
4. 归一化统计只来自 support：本报告用 `--standardizer-from`（固定 S4 统计量）做了对照，
   证明**归一化口径不是主因**（§4.4）；但 per-sample 归一化仍未实现，它可能改变结论，属于后续工作。
5. 每个 fold 仍然跑完整的三阶段训练（30/30/20），成本高于真正的「少样本微调」；
   本轮没有做「冻结 Parent、只训 Refiner」的省算力变体。

## 7. 复现步骤

```bash
cd ~/MS-HTO

# 1) 数据（S5 需要 input.mat / output.mat / manifest.json 三个文件）
python3 scripts/fetch_dataset_hf.py --scope level5 --dest train_data/s5

# 2) 主实验：从零训练，K=200/case
ms-hto few-shot --data-root train_data/s5 --output outputs/level5_few_shot_loco \
  --support-per-case 200 --device cuda

# 2b) 其余三组：K=50、cosine、S4 warm start
ms-hto few-shot --data-root train_data/s5 --output outputs/level5_few_shot_loco_k50 \
  --support-per-case 50 --device cuda
ms-hto few-shot --data-root train_data/s5 --output outputs/level5_few_shot_loco_cosine \
  --support-per-case 200 --lr-scheduler cosine --device cuda
ms-hto few-shot --data-root train_data/s5 --output outputs/level5_few_shot_loco_s4init \
  --support-per-case 200 --init-from outputs/level4_full30/best_ms_hto.pt --device cuda

# 2c) 固定归一化对照（排除 support 统计量随 fold 漂移）
ms-hto few-shot --data-root train_data/s5 --output outputs/level5_few_shot_loco_fixednorm \
  --support-per-case 200 --standardizer-from outputs/level4_full30/normalization.json --device cuda

# 3) 汇总成 markdown
python3 scripts/few_shot_report.py \
  outputs/level5_few_shot_loco outputs/level5_few_shot_loco_k50 \
  outputs/level5_few_shot_loco_cosine outputs/level5_few_shot_loco_s4init \
  outputs/level5_few_shot_loco_fixednorm \
  --output docs/s5_few_shot_table.md

# 4) 诊断：零样本下界、case 级通道统计、逐 fold 归一化错位、误差分解（raw / debiased / centered）
python3 scripts/s5_zeroshot_baseline.py --checkpoint outputs/level4_full30/best_ms_hto.pt \
  --output outputs/s5_zeroshot_baseline.json
python3 scripts/s5_case_stats.py --data-root train_data/s5
python3 scripts/fold_diagnostics.py outputs/level5_few_shot_loco outputs/level5_few_shot_loco_fixednorm
python3 scripts/fold_bias_diagnostic.py \
  outputs/level5_few_shot_loco outputs/level5_few_shot_loco_k50 \
  outputs/level5_few_shot_loco_cosine outputs/level5_few_shot_loco_s4init \
  --output outputs/s5_bias_diagnostic.json

# 5) 单测（manifest 对齐、留一划分、support-only 归一化、load_standardizer、端到端 fold）
pytest tests/test_few_shot.py -q
```

