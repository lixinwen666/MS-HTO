# MS-HTO

MS-HTO 是面向 IC 稳态温度场预测的多尺度分层神经算子原型，采用“全局粗预测 + 局部残差细化”的双分支方案。当前版本针对 IC-ThermBench S2–S5 的 `64×64×1` 网格实现二维原型；它不把单层数据伪装成完整的 3D 温度体，也不包含数据集中没有提供的 TSV/微凸块显式几何信息。

## 架构与训练阶段

1. **全局 Parent：** 在粗网格上运行 FNO2D，学习长程热扩散和低频温度趋势，再插值回原分辨率。
2. **局部 Child：** 将归一化后的输入与 Parent 场切成重叠 patch，由 U-Net 输出局部温度残差；用 Hann 窗加权重叠组装。
3. **条件注入：** Child 在 `bottleneck` / `×2` / `×4` 三个 decoder 尺度上用 FiLM（逐通道 scale+shift）+ 全局上下文向量注入 Parent patch（`condition_injection=full`）；
   历史口径 `condition_injection=bottleneck` 只在 4×4 瓶颈处用一个 `1×1` 线性映射。两种模式的注入参数与残差输出头都是零初始化，
   因此开始时 Parent 条件不改变 Child 分支输出。

训练按三个阶段执行：

1. 只训练 Parent，在粗网格监督全局场。
2. 固定 Parent，关闭 Parent 条件映射，预训练局部残差分支。
3. 解冻零初始化的 Parent 条件映射，条件微调局部分支。

每个阶段依据验证集 RMSE 保存最佳权重。最终模型为 `best_ms_hto.pt`。

**当前瓶颈（实测，S2/S4 满量模型）**：误差功率 59.7%/52.8% 落在 `k<=1`、87.7%/85.1% 在 `k<=4`，
`k>=13` 仅 2.9%/3.2%；patch 相位上的误差变异系数只有 1.94%/2.18%（拼接不是误差源）；
把 Child 的条件换成「真值降采样」（权重不变）后 MAE 从 0.5896/1.3467 K 降到 **0.4148/0.7919 K**。
也就是说，**瓶颈是 Parent 的全局低频场与电平，不是 Child 的局部算子表达力**。
把 Parent 从 `coarse 16 / width 32 / modes 6` 扩到 `coarse 32 / width 48 / modes 12`（30 epoch）：
S2 全局阶段 val RMSE **1.5925 → 0.9577 K（−39.9%）**。再把条件注入从 `bottleneck` 扩到
全尺度（`full`，只多 0.26% 参数）并跑满 30/30/20，测试集 **MAE 0.4142 → 0.3927 K（−5.2%）**，
S4 同口径 **1.3002 → 1.2314 K（−5.3%）**；S2 的 0.3927 K 已经低于旧模型上量到的 `oracle16`
天花板（0.4148 K），S4 则仍明显高于它的天花板（0.5369 K）——**S4 还卡在 Parent 的电平误差上**
（Parent 偏差 RMS 1.16 K，与完整模型 per-sample 偏差的相关系数 0.97）。
诊断脚本与改进路线见 [`docs/s2_model_diagnostics.md`](docs/s2_model_diagnostics.md)
（`scripts/error_decomposition.py`、`scripts/condition_oracle.py`）。

## 数据格式与适用范围

数据适配器实现了 IC-ThermBench 官方 S2–S5 `.mat` 文件约定：

- `input.mat["data"]`：`(B, P, Z, X, Y)`，输入通道数 `P` 随范围为 3、4 或 7。
- `output.mat["data"]`：`(B, Z, X, Y)`，温度单位 K。
- 当前模型要求 `Z=1`，转换后输入为 `(B,P,Y,X)`、目标为 `(B,Y,X)`。
- S2–S4 使用基准固定的、不打乱样本索引的划分：最后 20% 测试；前 80% 中前 90% 训练、后 10% 验证。只在训练部分估计归一化统计量。
- S5 仅开放为 held-out 测试集：普通训练（`ms-hto train --scope level5`）会被拒绝，按 case 的留一 few-shot 协议请用 `ms-hto few-shot`（见下文）。

数据文件需由用户通过项目官方入口获取并解压，例如：

```text
train_data/s2/                 # 默认位置，也可用 --data-root 指向任意目录
└── level2_steady/
    ├── input.mat
    └── output.mat
```

`.mat` 文件需为 HDF5-backed MATLAB 格式。S2 数据可用 [`scripts/fetch_dataset_hf.py`](scripts/fetch_dataset_hf.py) 从
`hf-mirror.com` 拉取（见下文「准备数据」）；未准备数据时项目不会自动联网下载，也不会宣称已完成真实数据训练。

### 从官方压缩包整理数据

官方下载的压缩包通常是 `level2-5_steady.zip`，内部层级可能是
`level2-5_steady/level2_steady/input.mat`，与上面的目录约定并不一致。用
[`scripts/prepare_dataset.py`](scripts/prepare_dataset.py) 一步完成解压、挑选范围、平铺和校验：

```bash
python3 scripts/prepare_dataset.py \
  --zip ~/MS-HTO/train_data/s2/level2-5_steady.zip \
  --scope level2 \
  --dest ~/MS-HTO/train_data/s2
```

脚本会：

- 拒绝含 `../` 等越界路径的压缩包成员；
- 在多个 level 中只挑出 `--scope` 对应的那一对 `input*.mat` / `output*.mat`，其余 level 仅提示未处理；
- 把两个文件平铺到 `--dest`，因此可以直接 `--data-root <dest>` 训练；
- 在环境装了 `h5py` 时校验 `[B,P,Z,X,Y]` / `[B,Z,X,Y]`、`Z=1`、通道数与样本数，并打印 train/val/test 划分；
- 目标目录已有 `.mat` 时默认报错，确认覆盖需加 `--force`；`--delete-zip` 可在整理成功后删除压缩包。

## 安装

```bash
cd ~/MS-HTO
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

如需读取非 HDF5 的传统 MATLAB `.mat` 文件，可额外安装 `python -m pip install -e ".[classic-mat]"`；IC-ThermBench 发布的 HDF5 `.mat` 不需要 SciPy。

### 安装到 EDA1（pypi.org 被墙、但国内镜像可用）

EDA1 实测（2026-11）：`pypi.org` / `zenodo.org` 返回 403，但 `mirrors.aliyun.com`、`pypi.tuna.tsinghua.edu.cn`、
`repo.huaweicloud.com` 与 `download.pytorch.org` 均可访问。系统 `setuptools` 仅 59.6.0，不认 `pyproject.toml`
的 `src` 布局，所以必须建 venv 后升级构建工具（实测环境：Linux x86_64 / glibc 2.35 / CPython 3.10.12 / 4×RTX 4090 48G）。

⚠️ 直接用 `pip install torch` 会极慢：pip 单连接从镜像 CDN 拉 nvidia wheel 只有约 160 kB/s
（cudnn 635 MB ≈ 1 小时），而同一 URL 用 `curl`（HTTP/2）可达 2.5–3 MB/s。因此按下述两步走：

1. 并行下载 wheelhouse（约 2.9 GB，含全部 CUDA 运行时；6 线程 curl，实测 325 s）：

   ```bash
   cd ~/MS-HTO
   python3 scripts/fetch_wheels_linux.py --dest ./wheels \
       --requirements requirements-lock.txt          # 补齐 pip/setuptools/wheel 与测试依赖
   ```

   脚本从 torch wheel 自身的 METADATA 解析依赖版本，所以换 `--torch-version/--cuda` 无需改代码；
   会自动排除 `aarch64/armv7l/win/macosx` 的包，并按索引的 `data-requires-python` 跳过要求 Python≥3.11 的新版本
   （例如 `filelock 4.3.x`、`networkx 3.5+`）。已存在的 wheel 按「包名+版本」去重，可反复运行续传。

2. 离线安装并自检：

   ```bash
   bash scripts/install_offline.sh            # 自动使用 ./wheels
   ```

   `install_offline.sh` 依次完成：校验 wheelhouse 齐全 → `python3 -m venv .venv` → 离线升级 pip/setuptools/wheel →
   安装 [`requirements-lock.txt`](requirements-lock.txt) → `pip install -e ".[test]" --no-build-isolation` →
   打印 torch/CUDA 状态并跑 `ms-hto smoke`。

3. 锁定版本：numpy 1.26.4 / h5py 3.11.0 / torch 2.5.1+cu124 / pytest 8.3.3（外加测试依赖的传递依赖）。
   wheelhouse 里 torch 文件名带本地标签（`torch-2.5.1+cu124`），PEP 440 下 `==2.5.1` 仍可匹配。

#### 备选：完全隔离的机器（连镜像也不通）

此时在能上网的 Windows 上交叉下载同一套 wheel，再整体拷过去：

```powershell
cd <本地仓库目录>
powershell -ExecutionPolicy Bypass -File .\scripts\fetch_wheels.ps1   # 只要 CPU 版: -TorchBuild cpu
scp -r "$env:USERPROFILE\Downloads\ms_hto_wheels" <user>@<eda1-host>:~/MS-HTO/wheels/
```

```bash
cd ~/MS-HTO && bash scripts/install_offline.sh   # 自动定位 wheels/ 或 wheels/<子目录>/
```

## 运行

### 准备数据

上游把 S2–S5 张量放在 Google Drive 与 HuggingFace（Zenodo 只是引用 DOI），EDA1 到 Google 不可达、
但国内镜像 `hf-mirror.com` 可直连，所以用仓库脚本拉取：

```bash
python3 scripts/fetch_dataset_hf.py --scope level2        # S2 → train_data/s2/level2_steady/
python3 scripts/fetch_dataset_hf.py --all --dest ./data   # S2–S5 全量（约 4.4 GB）
```

脚本按 4 段并发 curl 下载、断点续传、按 `Content-Length` 校验大小，可反复运行（已完整的文件直接跳过）。
小于 4 MiB 的文件（如 S5 的 `manifest.json`）走整文件下载：hf-mirror 的 CDN 对小文件会忽略 `Range`，
分段续传会让 `.part*` 膨胀并卡死（见报告 §11.1）。
已验证的数据形状（`h5py` 直读 `input.mat["data"]` / `output.mat["data"]`）：

| scope | input.mat | output.mat | 帧数 |
|---|---|---|---|
| S2 `level2` | `(15000, 3, 1, 64, 64)`，703 MiB | `(15000, 1, 64, 64)`，234 MiB | 15000 |
| S3 `level3` | `(15000, 4, 1, 64, 64)`，938 MiB | `(15000, 1, 64, 64)`，234 MiB | 15000 |
| S4 `level4` | `(15000, 7, 1, 64, 64)`，1641 MiB | `(15000, 1, 64, 64)`，234 MiB | 15000 |
| S5 `level5` | `(5000, 7, 1, 64, 64)`，547 MiB | `(5000, 1, 64, 64)`，78 MiB | 5000（held-out，5 个 case × 1000） |

float32，输入 0–300（功率，通道 0 稀疏双峰），输出约 302–402 K。**输入通道数随 level 从 3→4→7 递增**，
所以 `MSHTO(in_channels=...)` 是按数据自动定维的，S2 的权重不能直接用于 S3/S4（通道维度不匹配）。

也可以手动准备：解压官方 `level2-5_steady.zip` 后放到 `train_data/s2/` 下，`prepare_dataset.py` 会把
`<任意嵌套>/input*.mat` + `output*.mat` 这一对平铺到 `train_data/s2/`：

```bash
python3 scripts/prepare_dataset.py --zip ~/Downloads/level2-5_steady.zip --scope level2 --dest train_data/s2
```

> 注意：浏览器从 Google Drive 下大文件容易截断（实测拿到的 4.1 MB「zip」只有 `output.mat` 的 3%，
> `unzip -t` 会报 `End-of-central-directory signature not found`）。下载后务必用 `unzip -t` 校验。

### 训练与评估

合成数据冒烟测试（不需要数据集）：

```bash
ms-hto smoke --device cpu
```

使用默认配置训练 S2。数据目录要求符合上面的布局；训练输出会写入专用的输出目录，不会覆盖数据：

```bash
ms-hto train \
  --data-root train_data/s2 \
  --scope level2 \
  --output outputs/level2 \
  --device auto
```

默认超参数见 [`configs/ic_thermbench_s2.json`](configs/ic_thermbench_s2.json)。可通过命令行覆盖，例如 `--epochs-global 2 --epochs-local-pretrain 2 --epochs-conditional 2` 做短程检查
（4×RTX 4090 上约 3 分钟；实测 val RMSE 3.45 K → 1.61 K，测试集 MAE 1.12 K / RMSE 1.51 K）。

学习率默认在**每个阶段内固定**为 `learning_rate`（1e-3），且三个阶段各自新建 AdamW（相当于 3 次 lr 重启）。
需要阶段内衰减时加 `--lr-scheduler cosine`：按该阶段的 step 总数做余弦退火到 `learning_rate × 0.05`。
也可以**逐阶段**指定 3 个名字（逗号分隔，顺序为 global / local_pretrain / conditional）：

```bash
ms-hto train --data-root train_data/s2 --scope level2 \
  --output outputs/level2_hybrid --lr-scheduler none,none,cosine
```

配置项 `lr_scheduler` 会原样写进 `run_config.json`（`none`、`cosine` 或 `none,none,cosine`）。
满量 30/30/20 的 A/B（S2 测试集 3000 样本）实测三种口径：

| `lr_scheduler` | 测试 MAE | 测试 RMSE | 最大绝对误差 |
| --- | --- | --- | --- |
| `none` | 0.5896 K | 0.9816 K | 15.97 K |
| `cosine` | **0.5299 K** | **0.9000 K** | **12.97 K** |
| `none,none,cosine` | 0.5931 K | 1.0024 K | 15.98 K |

也就是说“只在条件微调阶段退火”并不能叠加前两阶段的收益：hybrid 的前两阶段与同种子的 `none`
完全一致，最终精度也落在 `none` 附近（0.5931 vs 0.5896），而**三阶段全用 `cosine` 才是最好的口径**
（MAE −10.1%、RMSE −8.3%，逐样本配对检验 79.8% 样本更优）。所以想要最好的绝对精度，用 `--lr-scheduler cosine`。
`--num-workers`、`--learning-rate`、`--weight-decay` 同样可通过命令行覆盖。

#### Parent 条件注入的两种口径（`--condition-injection`）

| 口径 | 注入位置 | 条件参数 | 说明 |
| --- | --- | --- | --- |
| `bottleneck`（历史口径；模型/CLI 的默认值） | 只有 4×4 bottleneck | 256（`1×1` conv 1→128） | 等价于把 Parent 压到 4 倍池化分辨率再相加 |
| `full`（**默认预设**，`configs/ic_thermbench_s2.json`） | bottleneck / ×2 / ×4 三个 decoder 尺度 | 8,480（FiLM + 全局上下文 MLP） | 每个尺度都做逐通道 scale/shift，并拼接一个「条件场均值 → 32 维隐层 → 逐通道偏置」的全局上下文向量 |

两种口径的注入参数全部零初始化（`scale=1+0`、`shift=0`、`context=0`），所以**阶段 ② 的无条件预训练与 `bottleneck` 完全等价**，
条件通道只在阶段 ③ 被打开；`full` 只多 8,224 个参数（S2 / 3 通道：3,139,394 → 3,147,618；S4 / 7 通道：3,140,738 → 3,148,962，均为 +0.26%）。

满量 30/30/20 的 A/B（`coarse 32 / width 48 / modes 12`、seed 42、同卡同预算，
产物在 `outputs/level{2,4}_parentbig_full{,_inj}/`）：

| 口径 | S2 测试 MAE / RMSE | S4 测试 MAE / RMSE | ③ 阶段相对 ② 的 val 收益 |
| --- | --- | --- | --- |
| `bottleneck` | 0.4142 / 0.6983 K | 1.3002 / 1.8081 K | −0.02%（S2，几乎空转）/ −1.0% |
| `full` | **0.3927 / 0.6642 K（−5.2%）** | **1.2314 / 1.7100 K（−5.3%）** | **−3.1% / −4.3%** |

也就是说，历史口径下阶段 ③ 基本没起作用（条件分辨率太窄），换成 `full` 后条件通道才真正开始工作。
**因此默认预设 `configs/ic_thermbench_s2.json` 已切到 `full`**；`--condition-injection bottleneck`
仍然保留，用于原位复现 2026-11-26 之前的结果（模型构造与 CLI 的默认值也仍是 `bottleneck`，
旧 checkpoint 的加载行为不变）。

```bash
ms-hto train --data-root train_data/s2 --scope level2 \
  --output outputs/level2_fullinj --condition-injection full
```

`condition_injection` 会写进 `run_config.json` 与 checkpoint 的 `model_config`；旧 checkpoint（没有该字段）自动回落到
`bottleneck`，`ms-hto evaluate --checkpoint ...` 不需要额外参数。`ms-hto smoke` 会同时跑两种口径。

#### 显式电平分支（`--level-branch`）

目标改写为 `T = level + T_residual`：

| 分量 | 由谁预测 | 归一化尺度 | 约束 |
| --- | --- | --- | --- |
| 电平 `level = mean(T)` | Parent 主干 → 全局平均池化 → 2 层 MLP（`FNO2d.level_head`，+2,401 参数 / +0.076%） | `level_std` | 标量，逐样本 |
| 残差场 `T_residual` | Parent 场 + Refiner（与基线完全相同的通路） | `residual_std` | **强制去均值**，直流分量只有电平头一个来源 |

两个尺度由 `compute_standardizer` 一起统计，并用 ANOVA 恒等式 `target_var = level_var + residual_var`
自检（`normalization.json` 新增 `level_mean / level_std / residual_std` 三个字段，**三者要么都有要么都没有**；
缺字段的老文件按「无电平统计」加载，行为不变）。损失是两项之和：

```
loss = MSE(residual_pred, residual_target) + λ · MSE(level_pred, level_target)     # λ = --level-loss-weight，默认 1.0
```

两项各自除以自身尺度，所以 `λ=1` 就是「电平与形状等权」。这正好对症当前的问题：全量 15000 个样本上
S2 的电平占信号能量 **59.1%**（`15.21² / 19.78²`）、S4 占 **86.9%**（`27.15² / 29.12²`），
基线用一个总 MSE 时形状误差的权重被压成 `(residual_std/target_std)²`；等权之后形状误差的
相对权重放大 **≈2.4×（S2）/ ≈7.6×（S4）**。

```bash
# A/B：基线（不开电平分支，就是历史口径）
ms-hto train --data-root train_data/s2 --scope level2 \
  --output outputs/level2_ab_base --coarse-size 32 --width 48 --fno-modes 12 \
  --condition-injection full

# 打开电平分支
ms-hto train --data-root train_data/s2 --scope level2 \
  --output outputs/level2_ab_level --coarse-size 32 --width 48 --fno-modes 12 \
  --condition-injection full --level-branch --level-loss-weight 1.0
```

`level_branch` 默认 `False`（`MSHTO(...)`、CLI、`model_config` 都是），`--level-branch` 只负责「打开」
（配置文件里写了 `true` 想临时关掉，就删掉该字段或换一个配置文件）；旧 checkpoint 加载路径完全不变；
打开后 checkpoint 里的 `model_config.level_branch=True`，`ms-hto evaluate` / `scripts/eval_report.py`
不用加参数（组合回 target-normalized 单位在 `MSHTO.forward` 内部完成，下游只看到全场预测）。

把误差拆成电平 / 形状两项（平方误差严格可加，`RMSE² = 电平 RMSE² + 形状 RMSE²`）：

```bash
python3 scripts/level_ab_report.py \
  --checkpoint outputs/level2_ab_base/best_ms_hto.pt \
  --checkpoint outputs/level2_ab_level/best_ms_hto.pt \
  --data-root train_data/s2 --scope level2 --split test \
  --json outputs/level2_ab_level_branch.json
```

满量 A/B（30/30/20、seed 42、`coarse 32 / width 48 / modes 12 / full`，两卡并行；S2 测试集
3000 样本，产物在 `outputs/level2_ab_{base,level}_seed42/`）：

| 口径 | 测试 MAE | 测试 RMSE | 电平 RMSE | 形状 RMSE | 最大误差 |
| --- | --- | --- | --- | --- | --- |
| 基线（≈ `outputs/level2_parentbig_fullinj`） | 0.3914 K | 0.6629 K | 0.1809 K | 0.6377 K | 11.87 K |
| `--level-branch`（λ=1） | **0.3858 K（−1.4%）** | **0.6478 K（−2.3%）** | **0.1633 K（−9.7%）** | **0.6269 K（−1.7%）** | **11.01 K（−7.3%）** |

收益主要落在电平项（−9.7%），形状项也降了（−1.7%）——只看总 RMSE 的话两项加起来只有 −2.3%。
分阶段 val 与逐样本尾部分布（基线的大偏差来自 1–2.5% 的离群样本）见
[`docs/s2_model_diagnostics.md`](docs/s2_model_diagnostics.md) §12.1–§12.2。

同一份配置换到 S4（电平占 86.9% 的能量，产物 `outputs/level4_parentbig_fullinj` vs
`outputs/level4_ab_level_seed42`）结果**方向相反**：

| 口径 | 测试 MAE | 测试 RMSE | 电平 RMSE | 形状 RMSE | `dc_share` |
| --- | --- | --- | --- | --- | --- |
| 基线 | 1.2314 K | 1.7100 K | 1.0596 K | 1.3421 K | 38.4% |
| `--level-branch` | **1.1284 K（−8.4%）** | **1.5832 K（−7.4%）** | 1.2105 K（**+14.2%**） | **1.0205 K（−24.0%）** | 58.5% |

总误差收益比 S2 大得多（−7.4% vs −2.3%），但这次是**用变差的电平换来的**：形状 RMSE 掉了 24%，
电平 RMSE 涨了 14%（电平头在 σ(level)≈27 K 的摆幅上容量不够）。也就是说这是一个
「拿电平头容量换场分支自由」的取舍，哪一个更值取决于该 level 上 DC 与形状谁更难——
拆解报告是唯一能看出方向的手段。细节与收缩诊断见同一份文档 §12.3。


同一套超参（30/30/20、`none`、seed 42）直接换 `--scope/--data-root` 也能在 S3/S4 上满量收敛，3000 个测试样本：

| level | 输入通道 | 测试 MAE | 测试 RMSE | 最大绝对误差 | 输入盲基线 MAE | 模型 / 盲基线 |
| --- | --- | --- | --- | --- | --- | --- |
| S2 `level2` | 3 | **0.5896 K** | 0.9816 K | 15.97 K | 10.16 K | 17.2× |
| S3 `level3` | 4 | **0.7173 K** | 1.0187 K | 12.00 K | 7.97 K | 11.1× |
| S4 `level4` | 7 | **1.3467 K** | 1.8472 K | 15.85 K | 7.76 K | 5.76× |

误差随通道数 3→4→7 单调上升，但都远好于「预测每个样本自身空间均值」的盲基线。分阶段曲线、
Refiner/条件分支的逐级增益（S3 −31.2% / −0.8%，S4 −23.4% / −0.9%）和“Parent 阶段 30 epoch 仍不够”
的判断见 [`docs/s2_experiment_report.md`](docs/s2_experiment_report.md) §11.8。

> 上表是**默认小 Parent**（`coarse 16 / width 32 / modes 6`）的基线。把 Parent 扩到
> `coarse 32 / width 48 / modes 12` 并跑满 30/30/20 后，S2/S4 分别做到 **0.4142 / 1.3002 K**；
> 再叠上全尺度条件注入（现在的默认预设）是 **0.3927 / 1.2314 K**。数字与对照见上文
> 「Parent 条件注入的两种口径」与 [`docs/s2_model_diagnostics.md`](docs/s2_model_diagnostics.md) §11。

耗时参考（单张 RTX 4090，`batch_size 8`，train/val = 10800/1200，`num_workers 0`）：Parent 全局阶段约 8 s/epoch
（首个 epoch 含 CUDA 预热约 12 s），Child 局部预训练约 46 s/epoch，条件微调约 47 s/epoch。
因此默认 30/30/20 轮 ≈ **40–50 分钟**（2/2/2 短程实测 3 分 32 秒；满量 30/30/20 实测 **49.6 分钟**
= 06:33:47 → 07:23:26，两张卡各跑一个 run 时；按上面的单 epoch 时延推算单卡独占约 43 分钟），
其中 95% 的时间花在两个 Child 阶段；
评估 3000 个测试样本约 8 s。实测把 `--num-workers` 调到 8 几乎没有变化（局部预训练 46 s → 45 s），
说明瓶颈在 GPU 而不是数据加载。训练脚本未做多卡并行，多张卡不会自动加速。

在 S2 测试集评估：

```bash
ms-hto evaluate \
  --checkpoint outputs/level2/best_ms_hto.pt \
  --data-root train_data/s2 \
  --scope level2 \
  --split test \
  --output outputs/level2/test_metrics.json
```

评估输出包括 K 单位的 MAE、RMSE 和最大绝对误差。`--checkpoint` 也接受阶段①的 `best_global.pt`：
该文件只含 Parent 权重，`load_checkpoint` 会自动识别并改用 `predict_parent` 推理，
输出里的 `"evaluated": "parent"` 表明这次评的是纯 Parent（Refiner 是随机初始化的，不能用来算指标）。
需要逐样本细看时用 [`scripts/eval_report.py`](scripts/eval_report.py)，
它除聚合指标外还会写出 `per_sample.csv`（每个样本的 MAE/RMSE/最大误差/热点温度误差）、
`eval_samples.npz`（功率输入 + 真值 + 预测，可直接画图）和带 p50/p90/p99/最差样本的 `summary.json`：

```bash
python3 scripts/eval_report.py \
  --checkpoint outputs/level2/best_ms_hto.pt \
  --data-root train_data/s2 \
  --scope level2 \
  --split test \
  --output outputs/level2/eval_report
```

完整实验记录（数据/参数/曲线/消融/误差分析/局限）见 [`docs/s2_experiment_report.md`](docs/s2_experiment_report.md)；
基线与三阶段消融可用 `python3 scripts/ablation.py --data-root train_data/s2` 复现。

### S5 leave-one-case-out few-shot

S5 只能做 held-out 评估：`ms-hto train` 会直接拒绝 `--scope level5`。它的 5 个 case 分布差异很大
（按 1000 样本一块统计，Case12 的 `T` 均值 392 K、Case13 只有 320 K），并且 `manifest.json` 里的
`index` 只是 **case 内**序号，必须按列表位置对齐样本。因此 S5 走独立的 few-shot 协议：
每个 fold 留出一个 case 当 query（1000 个样本），support 只取其余 4 个 case，归一化统计量也只在
support 上计算（不泄漏 query），support 内部再按 case 分层留 `--val-fraction`（默认 10%）做早停。

```bash
# 5 个 case 轮流当 query；每个来源 case 抽 200 个支持样本（K=200，共 800 个）
ms-hto few-shot \
  --data-root train_data/s5 \
  --output outputs/level5_few_shot_loco \
  --support-per-case 200 \
  --device cuda

# 用 S4 的完整检查点 warm start（S4/S5 都是 7 通道），只跑指定 fold
ms-hto few-shot \
  --data-root train_data/s5 \
  --output outputs/level5_few_shot_loco_s4init \
  --init-from outputs/level4_full30/best_ms_hto.pt \
  --folds Case12,Case13 \
  --device cuda

# 改用固定归一化统计量（S4 训练集的 normalization.json），隔离“归一化口径”的影响
ms-hto few-shot \
  --data-root train_data/s5 \
  --output outputs/level5_few_shot_loco_fixednorm \
  --standardizer-from outputs/level4_full30/normalization.json \
  --device cuda
```

`--standardizer-from` 只影响归一化，不改变「留出 case 不参与训练」这一点。默认的 support-only
统计量在 case 之间温区跨度很大时会明显偏离 query 的温区（Case12 的 query 均值比 support 高 61 K），
但实测把归一化换成 S4 的固定统计量（`target_mean 356.30 K`）后 5 个 fold 的均值反而从 29.49 升到
30.49 K（`outputs/level5_few_shot_loco_fixednorm`）——**归一化口径不是主因**，见报告 §4.4。

**在 leave-one-case-out 口径下模型的绝对精度不可用**：5 个 fold 的 full MAE 为 23.2–30.5 K
（最好的一组是 S4 warm start 的 23.19 K），比输入盲基线（预测每个样本自身的空间均值，4.994 K）
差 4.6–6.1 倍，甚至不如**不训练、直接用 S4 权重零样本评 S5**（`scripts/s5_zeroshot_baseline.py`，
15.36 K）。这些数字与 S2–S4 满量的 0.59–1.35 K 不矛盾：那是同一 case 内的插值，
S5 衡量的是跨 case 的**温区迁移**，而后者目前没有学到——见
[`docs/s5_few_shot_report.md`](docs/s5_few_shot_report.md) §4.5/§5。

每次运行写 `run_config.json` 与 `summary.json`，每个 fold 一个子目录 `folds/<case>/`
（含 `fold.json`、`history.csv` 和阶段 checkpoint）。`fold.json` 同时记录 Parent-only、
去掉条件分支（`use_condition=False`）、完整模型，以及**输入盲基线**（把每个样本自身的空间均值
当预测）的 MAE/RMSE/最大误差，用来判断模型是否真的优于“猜均值”。
`--support-per-case <= 0` 表示用其余 case 的全部样本（4×1000 = 4000 个），不属于 few-shot 口径。
更多结果与讨论见 [`docs/s5_few_shot_report.md`](docs/s5_few_shot_report.md)；多个运行可以用
[`scripts/few_shot_report.py`](scripts/few_shot_report.py) 并排汇总成 markdown 表格，
逐 fold 的「归一化统计量 vs query 真实温区」诊断用
[`scripts/fold_diagnostics.py`](scripts/fold_diagnostics.py)，误差的偏移/形状分解用
[`scripts/fold_bias_diagnostic.py`](scripts/fold_bias_diagnostic.py)，零样本下界用
[`scripts/s5_zeroshot_baseline.py`](scripts/s5_zeroshot_baseline.py)，case 级通道/温度统计用
[`scripts/s5_case_stats.py`](scripts/s5_case_stats.py)：

```bash
python3 scripts/few_shot_report.py \
  outputs/level5_few_shot_loco \
  outputs/level5_few_shot_loco_s4init \
  --output docs/s5_few_shot_table.md

python3 scripts/fold_diagnostics.py outputs/level5_few_shot_loco outputs/level5_few_shot_loco_fixednorm
python3 scripts/fold_bias_diagnostic.py outputs/level5_few_shot_loco outputs/level5_few_shot_loco_s4init \
  --output outputs/s5_bias_diagnostic.json
python3 scripts/s5_zeroshot_baseline.py --checkpoint outputs/level4_full30/best_ms_hto.pt \
  --output outputs/s5_zeroshot_baseline.json
python3 scripts/s5_case_stats.py --data-root train_data/s5
```

项目测试：

```bash
pytest
```

## 结果图表

[`docs/figures/`](docs/figures/) 下的 6 张图由 [`scripts/plot_figures.py`](scripts/plot_figures.py) 从 `outputs/` 的指标与
逐样本产物生成（图上文字用英文，避免服务器缺中文字体时出现方块；中文结论写在各文档的图注里）：

```bash
python -m pip install -e ".[plots]"        # matplotlib 是可选依赖
# 本机 pypi.org 不可达时：python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple 'matplotlib>=3.8'
python3 scripts/plot_figures.py --all      # 或 --fig fig4 --fig fig6，--out 可改目录
```

| 图 | 结论 | 数据源 |
|---|---|---|
| `fig1_field_triptych.png` | 最差样本的误差是**平滑低频偶极**，不是局部噪声/拼接缝 | `outputs/level2_full30/eval_report/eval_samples.npz` |
| `fig2_error_spectrum.png` | 误差功率 59.7% / 52.8% 在 `k<=1`，`k>=13` 只有 2.9% / 3.2% | 同上（S2）+ `level4_full30` |
| `fig3_training_curves.png` | 三阶段里**Parent 阶段定下限**，两个 Child 阶段只把曲线压平 | 4 个 run 的 `history.csv` |
| `fig4_p0prime.png` | `full` 注入两档都赢 −5%，但只有 S2 越过 `oracle16` | `test_metrics.json` + `oracle_test.json` |
| `fig5_s5_loco.png` | LOCO 的误差主体是**温区偏移**，centered 后只剩 4.2–4.7 K | `outputs/s5_bias_diagnostic.json` |
| `fig6_regimes.png` | 插值 0.39–1.23 K < 盲基线 4.99 K ≪ 零样本 15.36 K < LOCO 23.19–30.49 K | 上述 + `s5_zeroshot_baseline.json` |

`fig1` / `fig2` 读 `eval_samples.npz`（被 `.gitignore` 排除，需先跑 `scripts/eval_report.py`）；
`fig5` 还额外读 `outputs/level5_few_shot_loco/summary.json` 里的盲基线（同样被排除，需先跑
`ms-hto few-shot` 与 [`scripts/fold_bias_diagnostic.py`](scripts/fold_bias_diagnostic.py)）；
`fig3` / `fig4` / `fig6` 只读已入库的 `history.csv`、`test_metrics.json`、`oracle_test.json`、
`s5_bias_diagnostic.json`、`s5_zeroshot_baseline.json`，克隆下来即可复现。

### 误差是低频偏置，不是局部算子不够强

![最差测试样本的四联图](docs/figures/fig1_field_triptych.png)

*S2 满量模型 128 个被评估样本里最差的一个（id=12078，MAE 4.756 K、max |error| 15.97 K）：热点位置对得上，
误差场却是一整片南北偶极（上半 −15 K、下半 +10 K）。这正是 §「当前瓶颈」说的 Parent 电平误差。*

![径向误差功率谱](docs/figures/fig2_error_spectrum.png)

*误差功率集中在 `k<=1` 且随 k 单调衰减；`k=32` 的翘尾是 Nyquist 角点分箱的聚合效应，不计入频段统计。*

### 三阶段训练与 P0'

![三阶段验证曲线](docs/figures/fig3_training_curves.png)

*横轴是拼接后的累计 epoch（`history.csv` 里每个阶段的 epoch 都从 1 开始）。*

![P0' 2x2 与 oracle16 天花板](docs/figures/fig4_p0prime.png)

*虚线是同一 checkpoint 上用「真值降采样」当条件（权重不变）的 `oracle16` 天花板。*

### S5：跨 case 的温区迁移没有学到

![S5 LOCO 逐 fold 误差与分解](docs/figures/fig5_s5_loco.png)

![四种评估口径的误差量级](docs/figures/fig6_regimes.png)

## 输出文件

训练目录中包含：

- `best_global.pt`：验证集最佳 Parent 权重。
- `best_local_pretrain.pt`：Child 无 Parent 条件预训练权重。
- `best_conditional.pt`：条件微调阶段最佳权重。
- `best_ms_hto.pt`：跨局部预训练和条件微调阶段按验证 RMSE 选出的最佳模型。
- `normalization.json`、`run_config.json`、`history.csv`：归一化参数、运行配置和逐轮指标。

`ms-hto evaluate` 的 `--output` 写单个聚合指标文件；`scripts/eval_report.py` 的 `--output` 是目录，
其中包含 `per_sample.csv`、`eval_samples.npz`、`summary.json`。

## 数据许可与引用

IC-ThermBench S2–S5 数据采用 CC BY 4.0；再分发或发表结果时应按其数据许可要求署名并标注改动。请引用 IC-ThermBench 项目与其 DOI：<https://doi.org/10.5281/zenodo.21992816>。具体许可边界见项目的 [LICENSE-DATA](https://github.com/Day333/ThermalBench/blob/main/LICENSE-DATA) 和 [数据格式说明](https://github.com/Day333/ThermalBench/blob/main/docs/DATASETS.md)。

## 当前限制

- 仅支持二维、单层 (`Z=1`) 稳态温度场。真实 3D/瞬态建模需要体数据、时间变量和相应模型扩展。
- 当前 patch 为规则网格滑窗；未使用 TSV、微凸块或界面拓扑图，因此 Child 是局部 U-Net，不是 PI-GNN。
- 未实现图神经算子（GNO）：网格是固定的 64×64 规则网格，GNO 的优势（非规则几何、mesh-free、跨分辨率迁移）用不上，
  且实测误差集中在低频（见上），换局部算子收益极小；若将来引入不规则版图或几何泛化再考虑。
- S5 的 few-shot 目前只实现了 leave-one-case-out 协议（`ms-hto few-shot`），基于物理方程的残差损失、在线自适应与自动下载仍未包含。
- 代码和合成冒烟测试可验证实现通路；模型精度必须在取得数据后训练并测试，不能从冒烟测试推断。
