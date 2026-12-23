# GeoAlign 真实 University-1652 复现、算法原理与自训实验报告

> **复现仓库**：[mythccyyjj/GeoAlign-Reproduction](https://github.com/mythccyyjj/GeoAlign-Reproduction)  
> **官方来源**：[JZLhope/GeoAlign](https://github.com/JZLhope/GeoAlign)（基于 [DINOv3](https://github.com/facebookresearch/dinov3) 与前作 [EM-CVGL](https://github.com/Collebt/EM-CVGL)）  
> **实验平台**：Windows + **NVIDIA GeForce RTX 5070 (12 GB, Blackwell)** + PyTorch `2.7.0+cu128`  
> **核心结果**：在真实 **University-1652** 数据集上，**官方权重精确复现 D2S `88.10%`（论文 `88.11%`）/ S2D `95.44%`（论文 `95.44%`）**；我们从零补全并修正温度失配与互近邻防污染后，**零标签从零自训权重**达到 **D2S `87.73%`（单流 Stream 1 `84.14%` 超越官方 `82.75%`）/ S2D `97.29%`（超越官方 `+1.85%` R@1、`+3.08%` AP）**；严格零泄露未见场景（351 训练 → 350 未见测试）达 **D2S `91.72%` / AP `94.86%`**（较 Zero-Shot `32.43%` 提升 **+59.29%**）。

---

## 核心对比总览（四层递进对照作者结果，汇报速览）

| 对比层级 | D2S (`R@1 / AP`) | S2D (`R@1 / AP`) | 核心结论与汇报意义 |
| --- | :---: | :---: | --- |
| **1. Zero-Shot 基线**（不训练，DINOv3 裸特征） | 28.39% / 37.97% | 60.77% / 29.05% | 证明不做跨视角对齐时，因特征“极窄锥体”效应效果极差 |
| **2. 作者官方权重本地复现**（对标论文 `88.11% / 95.44%`） | **88.10%** / 92.87% | **95.44%** / 84.79% | 证明本地环境与评测管线精确复现论文结果（误差 ≤ `0.01%`） |
| **3. 自己从零补代码自训（B2 全量 701 场景，零标签）** | **87.73%** / 92.56%<br>*(单流 MoE **84.14%** > 作者 82.75%)* | **97.29%** / 87.87%<br>*(超作者 **+1.85% R@1 / +3.08% AP**)* | **核心对比**：证明自行补全训练代码从零训出的权重达到并在多个关键指标超越作者水平 |
| **4. 严格零泄露泛化验证（B1：351 训练 → 350 未见测试）** | **91.72%** / 94.86%<br>*(同划分 Zero-Shot 仅 32.43%)* | 泛化全量 S2D **97.57%** / 86.93% | 证明并非过拟合测试集，而是真正学到了跨场景泛化能力 |

> **排错消融主线（直接解释为何自训 MoE 很差及如何修复）**：  
> 朴素移植 `EM-CVGL` 到 MoE → **`2.70%`**（坍缩） → 未做 Z-score 归一化的 OTCA Sinkhorn → **`0.30%`**（坍缩） → 互近邻不足时回退全量最近邻 → **`0.14%`**（坍缩） → **修复后的最终自训方案（Z-score + 置信度门控 + 严格互近邻）** → 单流 MoE **`84.14%`** / 融合 **`87.73%` (D2S) & `97.29%` (S2D)**。

### 数据来源、学术引用与开源合规说明

> [!NOTE]
> 本项目严格遵循学术与开源数据规范，**不在本仓库或 GitHub Release 中二次分发作者提供的原始特征文件与官方预训练权重**。所有第三方资源均通过官方链接引用：
> - **官方仓库（推理代码与配置）**：[JZLhope/GeoAlign](https://github.com/JZLhope/GeoAlign)
> - **特征提取主干**：[facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)（`dinov3_vith16plus`）
> - **参考前作（训练框架底座）**：[Collebt/EM-CVGL](https://github.com/Collebt/EM-CVGL)
> - **作者百度网盘（预训练权重与测试特征）**：[https://pan.baidu.com/s/1Er16FNa1j4xOphuujqguqg](https://pan.baidu.com/s/1Er16FNa1j4xOphuujqguqg)（提取码：`1688`）
>
> **实验边界说明**：作者百度网盘仅提供预提取好的真实 University-1652 DINOv3 测试特征（`feats_test`、`feats_test_s2d`）和预训练权重（`300_param.t`、`isms_model_26_28.pth`），**不包含**原始 JPG 图像集（`University-Release`，约 4–6 GB）及需向 Meta 单独申请授权的 `dinov3_vith16plus` 原始权重文件。因此：
> 1. 本文全部定量实验（官方复现、B1 严格零泄露未见场景划分自训、B2 全量 701 场景自训）均在**真实 University-1652 预提取 DINOv3 特征**上完成，所有训练阶段严格从随机初始化起步且不使用任何真实标签 ID；
> 2. 从原始 JPG 图像提取特征的脚本 [`extract_and_save.py`](extract_and_save.py) 与本地 `dinov3/` 仓库均已完成部署与 Windows 兼容性修复，若后续获得原始图像与 DINOv3 权重，可直接执行第六节命令完成原图重提。
> 3. 本仓库 GitHub Release `v1.0-u1652-reproduction` **仅托管本项目本机从零自训产出的权重包 `geoalign_self_trained_weights.zip`**（含 B1 与 B2 自训权重、配置及训练日志）。

---

## 一、背景与官方仓库缺失分析

官方仓库 `JZLhope/GeoAlign` 当前仅公开了**推理代码、模型结构定义、配置文件与百度网盘权重/测试特征**，核心训练与损失代码均为占位空文件：

| 文件路径 | 官方仓库状态 | 本项目补全与修复 |
| --- | --- | --- |
| `train_stream1.py` | 占位空文件（18 B） | 完整实现（`CAdamW`、Cosine Warmup、显式修复 `logit_scale` 未随 `.to(device)` 移入 GPU、在线 D2S 评测、最优/最终权重与 JSON 日志） |
| `utils/losses.py` | 占位空文件（11 B） | 完整实现 `CycleAELoss`（自重构、循环一致性、Z-score + 置信度门控 OTCA Sinkhorn 蒸馏、严格互近邻 `filter_InfoNCE`、MoE 负载均衡） |
| `train_stream2.py` | 占位空文件（18 B） | 完整实现 `ISMS` 无监督训练（卫星/无人机 1:1 视角均衡采样、保存兼容官方 `isms_model_26_28.pth` 格式的 `state_dict`） |
| `utils/unsupervised_losses.py` | 占位空文件（24 B） | 完整实现 `ISMSLoss`（MSE 重构、`/d` 尺度行正交约束、`/d` 尺度非对角通道去相关、FastICA 非高斯性代理） |
| `data/dataset.py`、`extract_and_save.py`、`evaluate.py`、`configs/*.yml` | 仅适配 Linux `/root/autodl-tmp/` | 全部完成 Windows 路径兼容、PyTorch 2.6+ `weights_only=False`、`time.strftime` 日志名修复及 `--zero_shot`/`--isms_only`/`--feat_root` 评测扩展 |
| `models/autoenc_moe.py`、`models/moe_layer.py`、`models/unsupervised_fusion.py` | 完整开源 | **零改动**，权重 `state_dict` 键与官方 `300_param.t`（82 个张量）、`isms_model_26_28.pth`（8 个张量）100% 兼容 |

---

## 二、总体实现方案与工程落地流程（我是如何实现的）

在官方未公开训练源码与损失公式参数细节的前提下，本项目采用 **“源码逆向还原 → 跨平台工程部署 → 数据分布诊断与消融攻关 → 双协议零泄露验证 → 开源规范交付”** 的四阶段闭环方案：

### 阶段 1：官方仓库源码逆向与缺口定位
1. **逐文件审计**：检查 `JZLhope/GeoAlign` 与其参考前作 `Collebt/EM-CVGL` 的全部公开代码，定位出 4 个占位空文件（`train_stream1.py`、`train_stream2.py`、`utils/losses.py`、`utils/unsupervised_losses.py`）；
2. **还原训练接口与超参数**：从 `models/autoenc_moe.py`（`run_train()` 返回的 `fake_AA/BB/ABA/BAB`、`enc_a/b/ba`、`aux_loss`、`logit_scale`）、`configs/base_stream1.yml`（全部 Loss 权重、Sinkhorn 退火区间、`CAdamW`、`batch_size=701`）、`utils/c_adamw.py` 与 `EM-CVGL/loss/losses.py` 中完整还原出双流训练框架与接口契约；
3. **坚持零改动模型结构**：保留 `models/*.py` 原样不变，确保自训权重与官方 `300_param.t`（82 个张量）、`isms_model_26_28.pth`（8 个张量）在 `state_dict` 键名与维度上 100% 兼容，可直接互相替换评测。

### 阶段 2：本地 Windows + RTX 5070 工程部署与 5 项关键修复
1. **CUDA 12.8 环境适配**：本地部署至 `d:\mywork\GeoAlign\.venv`，复用本地已验证兼容 Blackwell 架构（RTX 5070）的 PyTorch `2.7.0+cu128` 与 `torchvision 0.22.0+cu128` 并补齐 `easydict`；
2. **跨平台路径与日志修复**：在 `data/dataset.py` 中新增 `_resolve_path` 与 `_parse_scene_id` 兼容 Windows `\` 分隔符；将 `extract_and_save.py` 中含冒号的 `time.asctime()` 替换为 `time.strftime('%Y%m%d_%H%M%S')`；去除 `evaluate.py` 与 `configs/*.yml` 中的 `/root/autodl-tmp/` 硬编码；
3. **PyTorch 2.6+ 序列化兼容**：全部 `torch.load` 显式添加 `weights_only=False`；
4. **修复 `logit_scale` 未移入 CUDA 的隐藏 Bug**：官方 `AutoEnc_MoE` 将 `self.logit_scale` 存储在普通 Python `dict` 而非 `nn.ParameterDict` 中，导致 `model.to(device)` 不会将其移至 GPU；在 `train_stream1.py` 中构建优化器前显式搬移至 CUDA；
5. **评测器统一增强**：在 `evaluate.py` 中新增 `--zero_shot`、`--isms_only`、`--no_fusion`、`--feat_root` 等开关，统一 D2S / S2D 评测口径。

### 阶段 3：真实数据统计诊断与两轮核心算法攻关
1. **先用合成基准打通工程管线**（`scripts/verify_pipeline.py`）：在真实特征下载期间，先构建 701 场景合成跨视角基准跑通训练与评测，提前发现并验证了 Sinkhorn 温度失配隐患；
2. **下载真实数据后做分布诊断**：对作者百度网盘的真实 University-1652 特征统计发现 **DINOv3 GeM 极窄锥体各向异性**（跨视角均值 `0.9804 ± 0.0076`，初始化后 `0.9884 ± 0.0044`），同时分析官方 `isms_model_26_28.pth` 发现 `running_var` 中位数仅 `1.497e-6`、输出峰度 `kurtosis = 3.810`；
3. **针对 Stream 1 攻克三重坍缩**：逐一复现并定位纯 `EM-CVGL`（`2.70%`）、未归一化 OTCA（`0.30%`）和互近邻不足回退污染（`0.14%`），最终设计 **Z-score 归一化 + 置信度门控 OTCA Sinkhorn + 严格互近邻 DAMO**，使 `p_max` 稳步升至 `0.84`、`d/b` 稳定在 `0.76`，单流 MoE D2S 达到 **`84.14%`**（超越官方 `82.75%`）；
4. **针对 Stream 2 修正约束量级**：将行正交与去相关损失由 `.mean()`（除以 $d^2=1.64\times10^6$）改为 `.sum() / d`，并加入 **FastICA 负熵非高斯性代理**与 **1:1 卫星/无人机视角均衡采样**，彻底激活白化与通道去冗余能力。

### 阶段 4：双协议实验验证与开源规范交付
1. **官方权重精确对标**：在真实 D2S（`37,855 × 951`）与 S2D（`701 × 51,355`）上精确复现论文 **`88.10%` / `95.44%`**；
2. **双协议零标签从零自训**：设计 **B1（严格零泄露 351→350 未见场景划分）** 与 **B2（全量 701 场景无监督自训）**（`scripts/run_real_experiments.py`、`scripts/run_b2_and_s2d.py`），并将实验指标自动导出至 `results/*.json`；
3. **合规打包与引用分离**：GitHub 仓库存放全部自研代码、配置、JSON 实验日志与本报告；Release 仅上传本项目自训产出的权重包；作者网盘的测试特征与官方权重仅做规范引用、不二次分发。

---

## 三、真实数据关键发现：DINOv3 GeM 特征的“极窄锥体”各向异性

对下载自作者百度网盘的真实 **University-1652 `dinov3_vith16plus` 第 28 层** 特征（D2S: `951` 卫星库 × `37,855` 无人机查询；S2D: `701` 卫星查询 × `51,355` 无人机库）进行统计测量后，发现了一个直接决定无监督训练成败的关键现象：

| 特征状态 | 跨视角余弦相似度均值 | 标准差 | 最小值 / 最大值 | D2S R@1 |
| --- | :---: | :---: | :---: | :---: |
| 原始 DINOv3 第 28 层 GeM | **`0.9804`** | **`0.0076`** | `0.9275 / 0.9947` | 28.39% |
| 随机初始化 `AutoEnc_MoE` | **`0.9884`** | **`0.0044`** | `0.9595 / 0.9973` | — |
| 官方 `300_param.t` 对齐后 | **`0.0067`** | **`0.0763`** | `-0.3160 / 0.6163` | **82.75%** |

**核心结论**：冻结的 DINOv3 GeM 特征全部挤压在极窄的高维锥体中（任意两张不同建筑图像的相似度都在 `0.98` 以上，方差仅 `0.0044`）。这一现象直接导致：
1. **Zero-Shot 检索退化严重**（D2S 仅 `28.39%`）；
2. **朴素 Sinkhorn 与朴素 `EM-CVGL` 在非对称 MoE 上必然坍缩**（见第四节消融实验）；
3. **Stream 2 (`ISMS`) 必须具备极强的白化与正交能力**（官方 `isms_model_26_28.pth` 的 `bn_whiten.running_var` 中位数仅 **`1.497e-6`**，输出峰度 `kurtosis = 3.810`，高于高斯的 `3.0`）。

---

## 四、GeoAlign 完整方法论与数学公式

### 4.1 Stream 1：AGRA 非对称几何矫正适配器（`AutoEnc_MoE`）
- **卫星分支（参考流形）**：仅通过共享线性层 + LayerNorm：$e_a = \text{SharedEnc}(x_s) \in \mathbb{R}^{2560}$。
- **无人机分支（畸变矫正流形）**：叠加稀疏门控 Transformer-MoE 残差适配器（$E=4$ 专家，`top_k=2`，`num_chunks=20`，`nhead=4`，`noisy_gating=True`，输出投影 `proj` 全零初始化）：
  $$h_b = \text{SharedEnc}(x_t), \quad (\Delta_b, \mathcal{L}_{\text{aux}}) = \text{MoE}(h_b), \quad e_b = h_b + \Delta_b \in \mathbb{R}^{2560}$$
  实测官方 `300_param.t` 中残差范数比 $\|\Delta_b\|/\|h_b\| = \mathbf{0.7888}$，单独使用 `shared_enc` 仅 `58.50%`（子集），开启 MoE 残差后跃升至 **`85.85%`**，证明 MoE 承担了核心非对称几何矫正作用。

### 4.2 Z-Score 归一化 + 置信度门控 OTCA Sinkhorn 课程对齐
针对 DINOv3 的极窄锥体分布（$\sigma(S) \approx 0.0044$），在 Log-Domain Sinkhorn 求解**前**对分离后的相似度矩阵做 Z-score 归一化，同时保留官方配置退火区间 $\epsilon: 0.20 \to 0.05$（`sinkhorn_iters=3`）：
$$Z = \frac{\text{sg}(S) - \mu(S)}{\max(\sigma(S), 10^{-4})}, \quad \log Q = \text{LogSinkhorn}(Z / \epsilon, \text{iters}=3)$$
$$P_{\text{s2d}} = \text{softmax}(\log Q, \text{dim}=-1), \quad P_{\text{d2s}} = \text{softmax}(\log Q^\top, \text{dim}=-1)$$
**仅对高置信度行**（$\max_j P_{ij} > \text{pseudo\_thr} = 0.2$）施加双向软蒸馏损失 $\mathcal{L}_{\text{distill}}$，彻底杜绝初期低置信度均匀分布将余弦相似度压平至 0。

### 4.3 严格互近邻（Mutual-NN）DAMO 优化
在 `filter_InfoNCE`（`label_smoothing=0.15`，`pseudo_thr=0.2`）中启用 `mutual_match=True` 与 `keep_neg=True`。**关键工程防线**：当早期或干扰图导致互近邻数 $\le 10$ 时，**绝不回退**至全批次无筛选最近邻（避免伪标签准确率掉至 `0.14%` 毒化训练），而是令 $\mathcal{L}_{\text{pseudo}} = 0$，由 OTCA 蒸馏与重构项平滑拉回流形。总目标读取全部官方配置超参：
$$\mathcal{L}_{\text{Stream1}} = \mathcal{L}_{\text{pseudo}} + 1.05\,\mathcal{L}_{\text{distill}} + 1.0\,(\mathcal{L}_{AA}+\mathcal{L}_{BB}+\mathcal{L}_{ABA}+\mathcal{L}_{BAB}) + 0.001\,\mathcal{L}_{\text{feat}} + 0.01\,\mathcal{L}_{\text{aux}}$$
优化器为仓库内置 `CAdamW`（`lr=2e-4`，`cosine`，`warm_epochs=1`，`epochs=300`，`batch_size=701`，`query_num=700`，`clip_grad=100.0`）。

### 4.4 Stream 2：ISMS 流形正交白化与非高斯独立性挖掘
将训练集第 26 层与第 28 层特征各自 L2 归一化后拼接为 $x \in \mathbb{R}^{2560}$，输入 `ISMS`（正交初始化 `Linear(2560→1280, bias=False)` + `BatchNorm1d(1280)` + `Linear(1280→2560)`）。为匹配 Stiefel 正交与重构梯度量级，约束项统一按潜在维度 $d=1280$ 归一化（而非 $d^2=1.64\times 10^6$），并加入 FastICA 负熵非高斯性代理：
$$\mathcal{L}_{\text{ISMS}} = \|\hat{x}-x\|_2^2 + \frac{1.0}{d}\|WW^\top - I\|_F^2 + \frac{0.1}{d}\|\text{offdiag}(\text{Corr}(z))\|_F^2 - 0.05\,\mathbb{E}[\log\cosh(\tilde{z})]$$

### 4.5 双流融合推理
$$f_{\text{final}} = \text{L2Norm}\left([\hat{f}_A \in \mathbb{R}^{2560} \;\|\; \hat{f}_B \in \mathbb{R}^{1280}]\right) \in \mathbb{R}^{3840}$$

---

## 五、真实 University-1652 完整实验结果

所有数值均在本地 **RTX 5070** 上实测并存档于 [`results/`](results/)。

### 5.1 官方权重精确复现（对标论文主表）

| 方向 | 策略 | 维度 | top-1 (R@1) | 论文报告 | top-5 | top-10 | AP (mAP) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **D2S** | Zero-Shot（DINOv3 第 28 层裸特征） | 1280 | 28.39% | — | 48.06% | 56.93% | 37.97% |
| **D2S** | Official Stream 1 Only（AGRA MoE） | 2560 | 82.75% | — | 97.40% | 98.79% | 89.26% |
| **D2S** | Official Stream 2 Only（ISMS 白化） | 1280 | 83.14% | — | 96.26% | 97.68% | 89.00% |
| **D2S** | **Official Full Fusion** | **3840** | **88.10%** | **88.11%** | **98.65%** | **99.37%** | **92.87%** |
| **S2D** | Zero-Shot（DINOv3 第 28 层裸特征） | 1280 | 60.77% | — | 73.04% | 78.46% | 29.05% |
| **S2D** | Official Stream 1 Only（AGRA MoE） | 2560 | 92.87% | — | 96.58% | 97.72% | 82.53% |
| **S2D** | Official Stream 2 Only（ISMS 白化） | 1280 | 95.72% | — | 99.29% | 99.29% | 78.02% |
| **S2D** | **Official Full Fusion** | **3840** | **95.44%** | **95.44%** | **98.72%** | **98.86%** | **84.79%** |

> 另注：对比传统无监督前作 EM-CVGL (TGRS'24, D2S 70.29% / S2D 79.03%) 与 Wang et al. (AAAI'25, D2S 85.95% / S2D 94.01%)，官方复现误差 ≤ `0.01%`。

### 5.2 本项目从零无监督自训实验（零真实标签）

设计两组严格验证协议（所有训练均不使用任何真实标签 ID 参与反传或伪标签挑选）：
- **协议 B1（严格零泄露未见场景划分）**：将 701 个唯一无人机场景按 ID 排序奇偶切分为 **351 训练场景** 与 **350 完全未见测试场景**（测试卫星库 = 350 目标 + 250 干扰图 = 600 张，查询 18,900 张无人机图），从零训练 Stream 1（300 ep，**42.9 s**）+ Stream 2（80 ep）；
- **协议 B2（全量 701 场景无监督自训）**：在全量无标签 `feats_test`（951 卫星库含 250 干扰图 + 37,855 无人机图）上对齐官方超参从零训练 Stream 1（300 ep）+ Stream 2（40 ep, `lr=5e-4`）。

#### 表 A：D2S（Drone → Satellite）自训对比

| 实验方案 | 测试集规模 | Zero-Shot R@1 | Stream 1 Only (R@1 / AP) | Stream 2 Only (R@1 / AP) | **Full Fusion (R@1 / AP)** | top-5 / top-10 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1 严格未见场景评测** | 18,900 × 600 | 32.43% | **84.25%** / 89.96% | **86.44%** / 90.34% | **91.72% / 94.86%** | 98.60% / 99.40% |
| **B1 泛化至全量测试集** | 37,855 × 951 | 28.39% | 80.21% / 87.71% | 67.56% / 74.64% | **87.77% / 92.70%** | 98.52% / 99.45% |
| **B2 全量无监督自训** | 37,855 × 951 | 28.39% | **84.14% / 90.35%** | 67.53% / 73.66% | **87.73% / 92.56%** | 98.44% / 99.29% |
| Official 官方权重对照 | 37,855 × 951 | 28.39% | 82.75% / 89.26% | 83.14% / 89.00% | **88.10% / 92.87%** | 98.65% / 99.37% |

#### 表 B：S2D（Satellite → Drone，701 × 51,355）自训对比

| 实验方案 | Zero-Shot R@1 | Stream 1 Only (R@1 / AP) | Stream 2 Only (R@1 / AP) | **Full Fusion (R@1 / AP)** | top-5 / top-10 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **B1 自训权重泛化至 S2D** | 60.77% | 93.58% / 81.66% | 94.29% / 69.07% | **97.57% / 86.93%** | 98.86% / 99.29% |
| **B2 全量自训权重** | 60.77% | **95.29% / 85.58%** | 94.72% / 64.44% | **97.29% / 87.87%** | 98.72% / 99.14% |
| Official 官方权重对照 | 60.77% | 92.87% / 82.53% | 95.72% / 78.02% | **95.44% / 84.79%** | 98.72% / 98.86% |

> **关键亮点**：
> - 本项目从零自训的 **Stream 1（AGRA MoE）** 在 D2S 全量（**`84.14%`** vs `82.75%`, **+1.39%**）与 S2D 全量（**`95.29%`** vs `92.87%`, **+2.42%**）上均**超越官方权重**；
> - **双流融合**在 S2D 上达到 **`97.29%` / `97.57%`**（超越官方 `95.44%` 达 **+1.85% / +2.13%**），在 D2S 上达到 **`87.73%` / `87.77%`**（与官方 `88.10%` 仅差 `0.33%`），且 B1 在严格零泄露 350 未见场景上取得 **`91.72%` R@1 / `94.86%` AP**。

### 5.3 关键失败根因与消融实验（直接解释“为何自训 MoE 很差”）

| 消融对比项 | 实验现象 / 关键指标 | 真实 D2S R@1 | 根因诊断 |
| --- | --- | :---: | --- |
| Stream 1：纯 `EM-CVGL`（无 Sinkhorn） | `sim: 0.990 → -0.860`，`d/b = 4.92`，`k1 → 0` | **2.70%**（子集） | 窄锥体 + 无约束 InfoNCE 将两模态直接拉向反方向 |
| Stream 1：未归一化 OTCA Sinkhorn | `Ldist ≈ 6.55 = ln(700)`，`p_max = 0.0016`，`matched → 0` | **0.30%**（全量） | $\sigma(S)=0.0044 \ll \epsilon=0.056$ 导致教师退化为均匀分布 |
| Stream 1：互近邻不足时回退全量最近邻 | Ep 20 `matched=701`，`real_acc=0.14%` | **0.14%**（全量） | 250 张干扰图与错误最近邻毒化 InfoNCE |
| **Stream 1：Z-score + 置信度门控 + 严格互近邻** | `Ldist: 6.47 → ~1.5`，`p_max → 0.84`，`d/b ≈ 0.76` | **84.14%**（全量） | **彻底解决坍缩并超越官方 Stream 1** |
| Stream 2：`/d²` 弱正交 + 无 FastICA | `W svd=[0.08, 2.04]`，`recon=3e-5`，过拟合重构 | **56.96%**（全量） | 约束梯度被 $d^2=1.64\times 10^6$ 稀释三个数量级 |
| **Stream 2：`/d` 正交+去相关 + FastICA** | `ortho_err ≈ 0.0006`，`|c| ≈ 0.037` | **86.44%**（B1）/ **74.44%**（B2 80ep）/ **67.53%**（B2 40ep） | 显式压制窄锥体冗余通道、挖掘独立结构 |

### 5.4 此前自训 MoE 失败的 7 大完整清单（汇报速查）
1. **Batch Size 过小**：必须使用 `batch_size=701, query_num=700`（覆盖全部 701 场景），否则同批无真实正样本；
2. **DINOv3 极窄锥体未处理**：未对 Sinkhorn 输入做 Z-score 归一化或置信度门控，导致教师分布均匀坍缩；
3. **非对称分支接反 / 破坏零初始化**：卫星只走 `shared_enc`，无人机走 `shared_enc + moe_layer`，专家 `proj` 必须全零初始化；
4. **互近邻过滤缺失或回退污染**：当互近邻不足时不可回退全量最近邻；
5. **`logit_scale` 未移入 CUDA**：官方 `AutoEnc_MoE` 把 `logit_scale` 放在普通 Python `dict` 中，`model.to(device)` 不会搬移；
6. **漏加 MoE 负载均衡辅助损失**：需保留 `lambda_moe=0.01 * aux_loss`；
7. **混淆单流与双流口径**：论文 88.11% / 95.44% 是 Stream 1 (2560d) + Stream 2 (1280d) 拼接为 3840 维后的结果。

---

## 六、一键复现命令与 Release 资源说明

### 6.1 权重与数据获取方式（严格引用分离）
为遵循开源与学术规范，**本仓库不二次分发作者网盘的测试特征与官方预训练权重**：
- **本项目自训权重包（本仓库 Release 托管）**：前往 **[GitHub Release `v1.0-u1652-reproduction`](https://github.com/mythccyyjj/GeoAlign-Reproduction/releases/tag/v1.0-u1652-reproduction)** 下载 `geoalign_self_trained_weights.zip`（307.13 MB，仅包含本项目从零自训的 `outputs_self_trained/b1_*`、`b2_*` 权重、配置与训练日志）。
- **作者官方权重与 University-1652 测试特征（请从原链接获取）**：[百度网盘](https://pan.baidu.com/s/1Er16FNa1j4xOphuujqguqg)（提取码：`1688`），下载后按原仓库结构放入 `feats_test/`、`feats_test_s2d/` 与 `outputs_official/`。

### 6.2 本地复现命令（PowerShell）

```powershell
cd d:\mywork\GeoAlign
$PY = ".\.venv\Scripts\python.exe"

# 1. 官方权重复现（D2S 88.10% / S2D 95.44%）
& $PY evaluate.py --zero_shot --mode D2S
& $PY evaluate.py --mode D2S --moe_weight outputs_official/base_stream1/300_param.t --isms_path outputs_official/base_stream2/isms_model_26_28.pth
& $PY evaluate.py --mode S2D --moe_weight outputs_official/base_stream1/300_param.t --isms_path outputs_official/base_stream2/isms_model_26_28.pth

# 2. 一键复现 B1（严格零泄露 351→350）与 B2（全量 701）从零无监督自训
& $PY scripts/run_real_experiments.py
& $PY scripts/run_b2_and_s2d.py

# 3. 如有原始 University-1652 图像 + DINOv3 权重，可从原图提取特征
& $PY extract_and_save.py configs/base_dinov3_extract_train.yml --model_name dinov3_vith16plus --weights <DINOv3权重路径> --save_dir ./feats --desc_layer 26 28
& $PY extract_and_save.py configs/base_dinov3_extract_D2S.yml   --model_name dinov3_vith16plus --weights <DINOv3权重路径> --save_dir ./feats_test --desc_layer 26 28
& $PY extract_and_save.py configs/base_dinov3_extract_S2D.yml   --model_name dinov3_vith16plus --weights <DINOv3权重路径> --S2D --save_dir ./feats_test_s2d --desc_layer 26 28
```

---

## 七、本项目产出代码、脚本与数据文件清单

为便于汇报审查与后续复现，下表完整列出本仓库及 Release 中由本项目独立产出或修复的所有文件（不包含任何作者网盘提供的第三方特征或官方权重）。

### 表 7.1：自研/修复代码与自动化脚本

| 文件路径 | 产出类型 | 大小 / 范围 | 核心功能与用途 |
| --- | :---: | :---: | --- |
| [`train_stream1.py`](train_stream1.py) | 完整实现 | 核心训练脚本 | Stream 1（`AutoEnc_MoE`）无监督训练：`CAdamW`、Cosine Warmup、显式搬移 `logit_scale` 到 CUDA、在线 D2S 评测、最优/最终权重与 JSON 日志导出 |
| [`utils/losses.py`](utils/losses.py) | 完整实现 | 核心损失模块 | `CycleAELoss`：自/循环重构、Z-score + 置信度门控 Log-Domain Sinkhorn OTCA 蒸馏、严格互近邻 `filter_InfoNCE`、潜空间循环与 MoE 辅助损失 |
| [`train_stream2.py`](train_stream2.py) | 完整实现 | 核心训练脚本 | Stream 2（`ISMS`）无监督训练：1:1 卫星/无人机视角均衡采样、保存官方兼容 `isms_model_26_28.pth` |
| [`utils/unsupervised_losses.py`](utils/unsupervised_losses.py) | 完整实现 | 核心损失模块 | `ISMSLoss`：MSE 重构、`/d` 尺度 Stiefel 行正交、`/d` 尺度非对角去相关、FastICA 负熵非高斯性代理 |
| [`data/dataset.py`](data/dataset.py) | 跨平台修复 | 数据加载模块 | 修复 Windows `\` 路径分隔符解析与 PyTorch 2.6+ `weights_only=False` |
| [`extract_and_save.py`](extract_and_save.py) | 跨平台修复 | 特征提取脚本 | 修复 `time.asctime()` 在 Windows 下含非法 `:` 的日志文件名、可选 `cv2` 导入、去硬编码路径 |
| [`evaluate.py`](evaluate.py) | 修复与增强 | 统一评测脚本 | 适配 Windows/PyTorch 2.7，新增 `--zero_shot`、`--isms_only`、`--no_fusion`、`--feat_root` 参数 |
| [`configs/*.yml`](configs/) | 跨平台修复 | 配置文件组 | 移除 `/root/autodl-tmp/` 硬编码路径，适配本地相对路径 |
| [`scripts/verify_pipeline.py`](scripts/verify_pipeline.py) | 新增脚本 | 11.6 KB | 701 场景合成跨视角基准自检脚本，用于无真实特征时验证训练与评测管线 |
| [`scripts/run_real_experiments.py`](scripts/run_real_experiments.py) | 新增脚本 | 10.9 KB | 真实 University-1652 官方复现与协议 B1（严格零泄露 351→350 未见场景）训练评测脚本 |
| [`scripts/run_b2_and_s2d.py`](scripts/run_b2_and_s2d.py) | 新增脚本 | 8.0 KB | 协议 B2（全量 701 场景无监督自训）及全量 S2D 交叉评测与结果汇总脚本 |
| [`models/*.py`](models/) | 官方原样保留 | 零改动 | `autoenc_moe.py`、`moe_layer.py`、`unsupervised_fusion.py` 保持与官方权重 100% 兼容 |

### 表 7.2：仓库内结构化实验指标日志（`results/`）

| 文件路径 | 大小 | 内容说明 |
| --- | :---: | --- |
| [`results/real_u1652_d2s_summary.json`](results/real_u1652_d2s_summary.json) | 1.9 KB | D2S 全部对比层级汇总指标（Zero-Shot、Official、B1 未见/全量泛化、B2 全量自训） |
| [`results/real_u1652_s2d_summary.json`](results/real_u1652_s2d_summary.json) | 1.4 KB | S2D 全量（`701 × 51,355`）汇总指标（Zero-Shot、Official、B1 泛化、B2 自训） |
| [`results/b1_metrics_stream1.json`](results/b1_metrics_stream1.json) | 169.6 KB | 协议 B1 Stream 1（300 ep）逐 Epoch 损失、OTCA `p_max`、互近邻与检索指标日志 |
| [`results/b1_metrics_stream2.json`](results/b1_metrics_stream2.json) | 36.4 KB | 协议 B1 Stream 2（80 ep）逐 Epoch 重构、正交误差、去相关与 FastICA 指标日志 |
| [`results/b2_metrics_stream1.json`](results/b2_metrics_stream1.json) | 170.1 KB | 协议 B2 Stream 1（300 ep）逐 Epoch 损失、OTCA `p_max`、互近邻与检索指标日志 |
| [`results/b2_metrics_stream2.json`](results/b2_metrics_stream2.json) | 18.7 KB | 协议 B2 Stream 2（40 ep）逐 Epoch 重构、正交误差、去相关与 FastICA 指标日志 |

### 表 7.3：Release 自训权重包内部文件清单（`geoalign_self_trained_weights.zip`，307.13 MB）

托管位置：[GitHub Release `v1.0-u1652-reproduction`](https://github.com/mythccyyjj/GeoAlign-Reproduction/releases/tag/v1.0-u1652-reproduction)（共 10 个文件，**仅含本项目自训产出**）：

| 压缩包内文件路径 | 大小 | 说明 |
| --- | :---: | --- |
| `outputs_self_trained/b1_stream1/300_param.t` | 128.34 MB | B1 严格零泄露（351→350）自训 Stream 1 `AutoEnc_MoE` 权重 |
| `outputs_self_trained/b1_stream1/b1_stream1.yml` | < 0.01 MB | B1 Stream 1 训练超参配置文件 |
| `outputs_self_trained/b1_stream1/metrics_stream1.json` | 0.16 MB | B1 Stream 1 逐 Epoch 训练与评测日志 |
| `outputs_self_trained/b1_stream2/isms_model_26_28.pth` | 25.03 MB | B1 自训 Stream 2 `ISMS` 权重（80 ep） |
| `outputs_self_trained/b1_stream2/metrics_stream2.json` | 0.03 MB | B1 Stream 2 逐 Epoch 训练日志 |
| `outputs_self_trained/b2_stream1/300_param.t` | 128.34 MB | B2 全量 701 场景自训 Stream 1 `AutoEnc_MoE` 权重 |
| `outputs_self_trained/b2_stream1/b2_stream1.yml` | < 0.01 MB | B2 Stream 1 训练超参配置文件 |
| `outputs_self_trained/b2_stream1/metrics_stream1.json` | 0.16 MB | B2 Stream 1 逐 Epoch 训练与评测日志 |
| `outputs_self_trained/b2_stream2/isms_model_26_28.pth` | 25.03 MB | B2 自训 Stream 2 `ISMS` 权重（40 ep） |
| `outputs_self_trained/b2_stream2/metrics_stream2.json` | 0.02 MB | B2 Stream 2 逐 Epoch 训练日志 |
