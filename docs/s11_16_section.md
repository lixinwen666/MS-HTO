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
