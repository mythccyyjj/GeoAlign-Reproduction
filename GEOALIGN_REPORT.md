# GeoAlign 复现部署、算法原理与实验报告

> **项目仓库**：[JZLhope/GeoAlign](https://github.com/JZLhope/GeoAlign)（基于 [DINOv3](https://github.com/facebookresearch/dinov3) 与前作 [EM-CVGL](https://github.com/Collebt/EM-CVGL)）  
> **本地部署路径**：`d:\mywork\GeoAlign`  
> **本地硬件环境**：Windows + NVIDIA GeForce RTX 5070 (12 GB, Blackwell) + PyTorch `2.7.0+cu128`

---

## 一、背景与官方仓库缺失分析

官方仓库 `JZLhope/GeoAlign` 当前仅公开了**推理代码、模型结构定义与配置文件**，核心训练与损失文件为占位空文件：

| 文件路径 | 官方仓库状态 | 本地补全状态 |
| --- | --- | --- |
| `train_stream1.py` | 占位空文件（仅 18 B） | 已完整实现（含 `CAdamW`、Cosine Warmup、`logit_scale` CUDA 修复、在线 D2S 评测、最优/最终权重保存与 JSON 日志） |
| `utils/losses.py` | 占位空文件（仅 11 B） | 已完整实现（`CycleAELoss`：自重构、循环一致性、OTCA Sinkhorn 软蒸馏、DAMO 互近邻 InfoNCE、MoE 负载均衡） |
| `train_stream2.py` | 占位空文件（仅 18 B） | 已完整实现（ISMS 无监督训练、视角均衡采样、正交与通道去相关监控、兼容官方 `.pth` 权重格式） |
| `utils/unsupervised_losses.py` | 占位空文件（仅 24 B） | 已完整实现（`ISMSLoss`：MSE + 余弦重构、行正交约束、非对角通道去相关） |
| `models/autoenc_moe.py`、`models/moe_layer.py`、`models/unsupervised_fusion.py` | 完整开源 | 原样保留，100% 兼容官方权重 `300_param.t` 与 `isms_model_26_28.pth` |
| `configs/base_stream1.yml` | 完整开源（含几乎全部超参数） | 仅将 Linux 绝对路径改为跨平台相对路径，超参数原样保留 |

此外，通过比对前作 `Collebt/EM-CVGL` 的 `train.py` 与 `loss/losses.py`，确认 `GeoAlign` 的 Stream 1 训练管线与配置文件字段完全继承自 `EM-CVGL`，并在此基础上新增了 **MoE 非对称适配**、**CAdamW 优化器**与 **Sinkhorn 课程对齐**。

---

## 二、GeoAlign 方法论与数学原理

GeoAlign 针对无监督跨视角地理定位（Drone ↔ Satellite）中的**非线性几何畸变**与**通道冗余**问题，采用冻结视觉基座 + 双流无监督流形对齐框架：

### 2.1 冻结特征提取（DINOv3 + GeM Pooling）
- 使用冻结的 **`dinov3_vith16plus`**（32 层 ViT-H/16+，特征维度 $D = 1280$）。
- 提取第 **26 层** 与第 **28 层** 的 `token` 特征（`use_cls: false`），不额外缩放原图（仅 `ToTensor + Normalize`），经 **GeM 池化**（$p=3.0$）并做 L2 归一化：
  $$v = \frac{\left(\frac{1}{HW}\sum_{i=1}^{HW} \max(f_i, \epsilon)^p\right)^{1/p}}{\left\|\cdot\right\|_2} \in \mathbb{R}^{1280}$$

### 2.2 Stream 1：AGRA 非对称几何矫正适配器（`AutoEnc_MoE`）
为了矫正无人机斜拍视角相对于正射卫星图的非线性几何畸变，结构采用**非对称双分支**：
- **卫星分支（参考流形）**：仅通过共享线性编码器与 LayerNorm：
  $$e_a = \text{SharedEnc}(x_s) \in \mathbb{R}^{2560}$$
- **无人机分支（畸变矫正流形）**：在共享编码基础上叠加稀疏门控 Transformer-MoE 残差适配器（$E=4$ 个专家，`top_k=2`，`num_chunks=20`，`nhead=4`，`noisy_gating=True`）：
  $$h_b = \text{SharedEnc}(x_t), \quad (\Delta_b, \mathcal{L}_{\text{aux}}) = \text{MoE}(h_b), \quad e_b = h_b + \Delta_b \in \mathbb{R}^{2560}$$
  所有 `TransformerExpert.proj` 均采用**全零初始化**，保证训练初期以稳定共享空间启动，再逐步学习残差几何矫正。

### 2.3 OTCA（最优传输课程对齐）与温度匹配律
给定归一化特征相似度矩阵 $S = \hat{e}_a \hat{e}_b^\top \in \mathbb{R}^{M \times N}$，通过 **Log-Domain Sinkhorn-Knopp** 迭代（`sinkhorn_iters = 3`）求解熵正则最优传输软分配：
$$\log Q^{(0)} = \frac{S}{\epsilon_{\text{ot}}}, \quad \text{交替执行行列 }\text{logsumexp}\text{ 归一化}$$
得到双向软伪标签 $P_{\text{s2d}} = \text{softmax}(\log Q, \text{dim}=-1)$ 与 $P_{\text{d2s}} = \text{softmax}(\log Q^\top, \text{dim}=-1)$，计算双向软蒸馏损失：
$$\mathcal{L}_{\text{distill}} = \frac{1}{2}\left[-\frac{1}{M}\sum_{i,j} P_{\text{s2d},ij}\log\text{softmax}_j(\tau S_{ij}) - \frac{1}{N}\sum_{j,i} P_{\text{d2s},ji}\log\text{softmax}_i(\tau S_{ji})\right]$$

> **关键发现（防坍缩温度定律）**：若直接将配置文件的原始 `sinkhorn_eps_start = 0.20` 作为教师温度，而学生缩放因子 $\tau = \exp(\text{logit\_scale}) \approx 14.28$（即学生温度 $\tau_s = 1/\tau \approx 0.070$），会出现 $\tau_{\text{teacher}} > \tau_{\text{student}}$，导致教师分布接近均匀分布（$\mathcal{L}_{\text{distill}} \approx \ln 700 \approx 6.55$），强行压平余弦相似度并引发坍缩。因此必须保证 $\tau_{\text{teacher}} < \tau_{\text{student}}$：
> $$\epsilon_{\text{ot}}(t) = \frac{\epsilon(t)}{\epsilon_{\text{start}}} \cdot \left(0.80 \cdot \tau_s\right), \quad \epsilon(t): 0.20 \to 0.05$$

### 2.4 DAMO（互近邻可靠性过滤）与总目标
沿用并扩展 `EM-CVGL` 的互近邻（Mutual-NN）过滤与阈值筛选（`mutual_match=True`、`keep_neg=True`、`pseudo_thr=0.2`、`label_smoothing=0.15`）计算对称 `filter_InfoNCE` 损失 $\mathcal{L}_{\text{pseudo}}$，并结合自重构、循环一致性、特征循环及 MoE 负载均衡损失：
$$\mathcal{L}_{\text{Stream1}} = \mathcal{L}_{\text{pseudo}} + \lambda_{\text{dist}}\mathcal{L}_{\text{distill}} + \lambda_{\text{idt}}(\mathcal{L}_{AA} + \mathcal{L}_{BB}) + \lambda_A\mathcal{L}_{ABA} + \lambda_B\mathcal{L}_{BAB} + \lambda_f\mathcal{L}_{\text{feat}} + \lambda_{\text{moe}}\mathcal{L}_{\text{aux}}$$
全部权重直接读取自 `configs/base_stream1.yml`：`lambda_A=1.0, lambda_B=1.0, idt_w=1.0, feat_w=0.001, lambda_moe=0.01, distill_w=1.05, lr=0.0002, optim=CAdamW, epochs=300, batch_size=701, query_num=700, clip_grad=100.0`。

### 2.5 Stream 2：ISMS 内在结构挖掘流（流形正交白化）
将训练集第 26 层与第 28 层特征各自 L2 归一化后拼接为 $x \in \mathbb{R}^{2560}$，输入 `ISMS`（正交初始化 `Linear(2560→1280, bias=False)` + `BatchNorm1d(1280)` + `Linear(1280→2560)`），最小化：
$$\mathcal{L}_{\text{ISMS}} = \underbrace{\|\hat{x}-x\|_2^2 + \alpha_{\text{cos}}(1-\cos(\hat{x},x))}_{\text{语义保真重构}} + \lambda_{\text{ortho}}\underbrace{\text{mean}((WW^\top - I)^2)}_{\text{流形行正交}} + \lambda_{\text{indep}}\underbrace{\text{mean}(\text{offdiag}(\text{Corr}(z))^2)}_{\text{统计独立 / 去冗余}}$$
训练采用**卫星/无人机 1:1 视角均衡采样**，防止 701 张卫星图被大量无人机图淹没，从而保证 `BatchNorm1d` 白化统计量无偏。

### 2.6 双流融合推理
评测时将 Stream 1 输出（2560 维，L2 归一化）与 Stream 2 输出（1280 维，L2 归一化）拼接后再次 L2 归一化，得到 **3840 维** 最终描述子：
$$f_{\text{final}} = \text{L2Norm}\left([\hat{f}_A \;\|\; \hat{f}_B]\right) \in \mathbb{R}^{3840}$$

---

## 三、此前自训 MoE 表现极差的 7 大根因剖析

1. **Batch Size 过小（头号原因）**：University-1652 训练集共 **701 个建筑场景**。`U1652_Random_drone` 为无监督随机采样，只有 `batch_size=701, query_num=700` 才能保证同批次内存在大量真实正样本对；若改为 32/64/128，伪标签几乎全错。
2. **非对称分支接反或破坏零初始化**：卫星特征只能走 `shared_enc`，无人机特征走 `shared_enc + moe_layer`；且 `TransformerExpert.proj` 必须保持全零初始化。
3. **缺少 `EM-CVGL` 互近邻与温度缩放底座**：缺乏 `mutual_match`、`keep_neg`、`pseudo_thr=0.2` 以及 `logit_scale["t"].exp()`（初值 `14.28`）。
4. **`logit_scale` 未移至 CUDA 的隐藏 Bug**：官方 `AutoEnc_MoE` 将 `self.logit_scale` 存在普通 Python `dict` 中，PyTorch 的 `model.to(device)` **不会**将其移动到 GPU，必须在 `build_opt` 前显式搬移。
5. **漏加 MoE 负载均衡辅助损失**：未加 `lambda_moe=0.01 * aux_loss` 易导致专家路由坍缩到单一专家。
6. **OTCA Sinkhorn 温度失配（本次实证复现）**：当 $\tau_{\text{teacher}} > \tau_{\text{student}}$ 时，软蒸馏会把相似度压平，导致 `matched` 从 427 骤降到 0，Stream 1 指标从 94.33% 崩溃到 55.67%（详见第五节对照实验）。
7. **评测口径混淆**：论文的 D2S **88.11%** / S2D **95.44%** 是 **Stream 1 + Stream 2 双流 3840 维融合**结果；单训 MoE 只能对标 `--no_fusion`（2560 维）单流结果。

---

## 四、本地 Windows + RTX 5070 工程部署与修改清单

| 文件 | 操作 | 说明 |
| --- | --- | --- |
| [`train_stream1.py`](train_stream1.py) | 新增实现 | Stream 1 完整训练循环，修复 `logit_scale` CUDA 搬移，支持在线评测、断点续训、`metrics_stream1.json` 导出 |
| [`utils/losses.py`](utils/losses.py) | 新增实现 | `CycleAELoss`、`log_sinkhorn`（防坍缩温度对齐）、`filter_InfoNCE` 与 `p_max`/`real_acc` 监控 |
| [`train_stream2.py`](train_stream2.py) | 新增实现 | Stream 2 `ISMS` 完整训练循环、视角均衡采样、保存标准 `state_dict` 与 `metrics_stream2.json` |
| [`utils/unsupervised_losses.py`](utils/unsupervised_losses.py) | 新增实现 | `ISMSLoss`（MSE+余弦重构、行正交、通道去相关） |
| [`data/dataset.py`](data/dataset.py) | 兼容性修复 | 跨平台 `_resolve_path`、兼容 Windows `\` 分隔符解析场景 ID、`weights_only=False`、可选 `cv2` 导入 |
| [`extract_and_save.py`](extract_and_save.py) | 兼容性修复 | 修复 `time.asctime()` 含冒号导致 Windows 日志报错、默认 `./dinov3` 与 `./feats`、新增 `--workers` |
| [`evaluate.py`](evaluate.py) | 增强与修复 | 去除 `/root/autodl-tmp/` 硬编码、支持 `--zero_shot` / `--isms_only` / `--no_fusion` / `--feat_root` / `weights_only=False` |
| [`configs/*.yml`](configs/base_stream1.yml) | 路径修复 | 统一改为相对路径，保留全部官方超参数 |
| [`scripts/verify_pipeline.py`](scripts/verify_pipeline.py) | 新增脚本 | 701 场景合成基准端到端 GPU 验证与 Windows 路径单元测试 |
| [`.gitignore`](.gitignore) | 新增文件 | 忽略 `.venv/`、`dinov3/`、`_smoke_test_tmp/`、日志与大体积数据集/权重 |

---

## 五、RTX 5070 端到端 GPU 验证结果

> **重要说明**：因本地尚未放入真实的 University-1652 图像数据集或百度网盘预提取特征，以下结果均在 **701 训练场景 / 200 测试场景、1280 维稠密频谱合成跨视角基准**（模拟非对称无人机旋转+非线性畸变+视角偏置+通道冗余噪声）上于本地 **RTX 5070** 实测获得，用于严格验证代码正确性、收敛性、防坍缩机制与双流融合增益。**真实数据集上的官方论文目标为 D2S 88.11% / S2D 95.44%。**

### 5.1 OTCA 温度修复前后消融对比（Stream 1, 60 epochs, RTX 5070）

| 实验配置 | Zero-Shot D2S R@1 | 训练后 Stream 1 R@1 | `Ldist` (初→末) | `p_max` (初→末) | 末轮 `matched` | 末轮专家负载 `[E0,E1,E2,E3]` | 诊断结论 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| 修复前（`tau_t = 0.20 > tau_s = 0.070`） | 94.33% | **55.67%** (-38.66%) | 6.57 → 6.52 | — | 427 → **0** | `[0.00, 0.05, 0.45, 0.50]` | **严重坍缩**（教师过平） |
| **修复后（`eps_ot` 相对 `0.80·tau_s` 退火）** | 95.67% | **99.33%** (+3.66%) | **6.54 → 4.18** | **0.004 → 0.610** | **298**（健康） | **`[0.27, 0.21, 0.39, 0.12]`** | **稳定收敛、无坍缩** |

### 5.2 全模式端到端评测汇总（修复后, RTX 5070）

- **训练耗时**：Stream 1（60 epochs）仅 **12.0 s**；Stream 2（40 epochs）仅 **4.2 s**（真实 300 epochs 特征级训练预计约 1 分钟内完成）。
- **Stream 2 (`ISMS`) 收敛指标**：`recon` `0.5768 → 0.0546`，`off_diag |c|` `0.4442 → 0.1694`，`ortho_err` `0.0496`（保持近似行正交）。
- **Windows CLI 与路径测试**：`extract_and_save.py --help` 及 `U1652_Image_D2S` 反斜杠路径解析全部 `PASSED`。

| 评估方向 | 策略 | 特征维度 | top-1 (R@1) | top-5 | top-10 | AP (mAP) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **D2S** | Zero-Shot（裸第 28 层） | 1280 | 95.67% | 99.67% | 100.00% | 97.53% |
| **D2S** | Stream 1 Only（AGRA MoE） | 2560 | **99.33%** | 99.83% | 99.83% | **99.57%** |
| **D2S** | Stream 2 Only（ISMS 白化） | 1280 | 69.67% | 90.67% | 95.50% | 78.98% |
| **D2S** | **Full Fusion（Stream 1 + Stream 2）** | **3840** | **99.50%** | **100.00%** | **100.00%** | **99.75%** |
| **S2D** | Zero-Shot（裸第 28 层） | 1280 | 100.00% | 100.00% | 100.00% | 100.00% |
| **S2D** | Stream 1 Only（AGRA MoE） | 2560 | 100.00% | 100.00% | 100.00% | 99.05% |
| **S2D** | **Full Fusion（Stream 1 + Stream 2）** | **3840** | **100.00%** | **100.00%** | **100.00%** | **99.47%** |

---

## 六、真实 University-1652 复现与 GitHub 打包步骤

### 6.1 放置真实数据（二选一）
从作者百度网盘（提取码 `1688`）下载后按如下目录放入 `d:\mywork\GeoAlign\`：
- **从原始图像开始提特征**（推荐验证全链路）：放入 `data/University-Release/{train,test}` 与 DINOv3 `dinov3_vith16plus` 权重文件。
- **直接复用作者预提取特征**：放入 `feats/`、`feats_test/`、`feats_test_s2d/`。

### 6.2 一键复现命令（PowerShell）

```powershell
cd d:\mywork\GeoAlign
$PY = ".\.venv\Scripts\python.exe"

# 1. （如从原图开始）提取训练集与测试集 DINOv3 第 26、28 层特征
& $PY extract_and_save.py configs/base_dinov3_extract_train.yml --model_name dinov3_vith16plus --weights <DINOv3权重路径> --save_dir ./feats --desc_layer 26 28
& $PY extract_and_save.py configs/base_dinov3_extract_D2S.yml   --model_name dinov3_vith16plus --weights <DINOv3权重路径> --save_dir ./feats_test --desc_layer 26 28
& $PY extract_and_save.py configs/base_dinov3_extract_S2D.yml   --model_name dinov3_vith16plus --weights <DINOv3权重路径> --S2D --save_dir ./feats_test_s2d --desc_layer 26 28

# 2. 先测 Zero-Shot 裸特征基线
& $PY evaluate.py --zero_shot --mode D2S

# 3. 从零训练 Stream 1（严格使用官方 base_stream1.yml：300 ep, batch_size=701, CAdamW）
& $PY train_stream1.py configs/base_stream1.yml --exp_name base_stream1 --eval_epoch 20 --save_epoch 100 --gpu 0

# 4. 从零训练 Stream 2（ISMS，26+28 层拼接白化）
& $PY train_stream2.py --train_feat_root ./feats/dinov3_vith16plus --test_feat_root ./feats_test/dinov3_vith16plus --layers 26 28 --epochs 100 --save_path ./outputs/base_stream2/isms_model_26_28.pth --gpu 0

# 5. 双流融合最终评测（对标论文 D2S 88.11% / S2D 95.44%）
& $PY evaluate.py --mode D2S --no_fusion --gpu 0
& $PY evaluate.py --mode D2S --gpu 0 --isms_path ./outputs/base_stream2/isms_model_26_28.pth
& $PY evaluate.py --mode S2D --no_fusion --gpu 0
& $PY evaluate.py --mode S2D --gpu 0 --isms_path ./outputs/base_stream2/isms_model_26_28.pth
```

### 6.3 验收对照基准

| 方法 | 类型 | D2S R@1 | S2D R@1 |
| --- | --- | :---: | :---: |
| EM-CVGL (TGRS'24) | Unsupervised | 70.29% | 79.03% |
| Wang et al. (AAAI'25) | Unsupervised | 85.95% | 94.01% |
| **GeoAlign 官方目标** | **Unsupervised** | **88.11%** | **95.44%** |

### 6.4 GitHub 上传与大文件打包建议
由于 GitHub 限制**单文件 ≤ 100 MB**，直接 `git push` 完整图像训练集/测试集会被拒绝。推荐规范方案：
1. **Git 仓库直接推送**：全部代码、配置文件、`.gitignore`、本报告 `GEOALIGN_REPORT.md` 以及最终 `metrics_*.json`；
2. **GitHub Releases 或 Git LFS**：将压缩后的训练集/测试集特征包与训练好的权重（`300_param.t`、`isms_model_26_28.pth`）作为 Release Assets 或 LFS 对象上传。
