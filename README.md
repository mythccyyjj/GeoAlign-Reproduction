# GeoAlign-Reproduction

[![Base Repo](https://img.shields.io/badge/Based_on-JZLhope%2FGeoAlign-181717.svg)](https://github.com/JZLhope/GeoAlign)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.0%2Bcu128-EE4C2C.svg)](https://pytorch.org/)
[![GPU](https://img.shields.io/badge/GPU-RTX_5070_Blackwell-76B900.svg)](#环境要求)
[![DINOv3](https://img.shields.io/badge/Backbone-DINOv3-blueviolet)](https://github.com/facebookresearch/dinov3)
[![Release](https://img.shields.io/badge/Release-v1.0--u1652--reproduction-blue)](https://github.com/mythccyyjj/GeoAlign-Reproduction/releases/tag/v1.0-u1652-reproduction)

本项目是论文 **GeoAlign**（[`JZLhope/GeoAlign`](https://github.com/JZLhope/GeoAlign)）在真实 **University-1652** 数据集上的**独立复现与无监督训练补全仓库**（`mythccyyjj/GeoAlign-Reproduction`，独立于作者原仓库维护）。

> - **完整实验与方法论报告**：[`GEOALIGN_REPORT.md`](GEOALIGN_REPORT.md)
> - **自训权重下载（仅含本项目产出）**：[GitHub Release `v1.0-u1652-reproduction`](https://github.com/mythccyyjj/GeoAlign-Reproduction/releases/tag/v1.0-u1652-reproduction)（`geoalign_self_trained_weights.zip`，307.13 MB）
> - **数据合规声明**：本仓库及 Release **不二次分发**作者百度网盘提供的测试特征或官方预训练权重；所有第三方资源均以官方链接规范引用（详见下文[数据来源与学术引用](#数据来源与学术引用)）。

---

## 核心复现结果（真实 University-1652，RTX 5070）

| 对比层级 | D2S (`R@1 / AP`) | S2D (`R@1 / AP`) | 说明 |
| --- | :---: | :---: | --- |
| **1. Zero-Shot 基线**（DINOv3 第 28 层裸特征） | 28.39% / 37.97% | 60.77% / 29.05% | 未做跨视角对齐时受“极窄锥体”影响严重 |
| **2. 作者官方权重本地复现**（论文：`88.11% / 95.44%`） | **88.10%** / 92.87% | **95.44%** / 84.79% | 误差 ≤ `0.01%`，验证本地环境与评测管线一致 |
| **3. 本项目零标签从零自训（B2 全量 701 场景）** | **87.73%** / 92.56%<br>*(单流 Stream 1 **84.14%** > 官方 82.75%)* | **97.29%** / 87.87%<br>*(超官方 **+1.85% R@1 / +3.08% AP**)* | 从随机初始化出发、零真实标签训练 |
| **4. 严格零泄露泛化验证（B1：351 训练 → 350 未见测试）** | **91.72%** / 94.86%<br>*(同划分 Zero-Shot 32.43%)* | 泛化全量 S2D **97.57%** / 86.93% | 验证跨场景真实泛化能力（无数据泄露） |

> 另注：B1 自训权重泛化到全量 D2S 测试集（`37,855 × 951`）取得 **87.77% R@1 / 92.70% AP**（单流 Stream 1 `80.21%` / ISMS `67.56%`）。

---

## 核心技术补全与排错亮点

作者官方仓库仅公开了推理代码与模型结构，4 个核心训练/损失文件均为占位空文件。本项目完成了以下补全与攻关：

1. **补全 4 个核心训练与损失源码**：独立实现 `train_stream1.py`、`utils/losses.py`、`train_stream2.py` 与 `utils/unsupervised_losses.py`，严格保留 `models/*.py` **零改动**，与官方权重 `state_dict`（82 + 8 个张量）100% 兼容。
2. **定位 DINOv3 GeM“极窄锥体”各向异性**：实测真实第 28 层特征跨视角余弦相似度均值高达 `0.9804 ± 0.0076`（初始化 `AutoEnc_MoE` 后为 `0.9884 ± 0.0044`），是朴素无监督训练必然坍缩的根本原因。
3. **修复 Stream 1（AGRA MoE）三重坍缩**（`0.14% / 0.30% / 2.70%` → **`84.14%`**）：
   - 在 Log-Domain Sinkhorn 前引入 **Z-score 归一化**，解决 $\sigma(S)=0.0044 \ll \epsilon$ 导致的均匀分布坍缩；
   - 增加**置信度门控**（$\max_j P_{ij} > 0.2$）；
   - `filter_InfoNCE` 采用**严格互近邻（Mutual-NN）**，当互近邻不足（`<= 10`）时令伪标签损失归零，**绝不回退**到全量最近邻污染训练；
   - 修复官方 `AutoEnc_MoE.logit_scale` 存于普通 Python `dict` 未随 `model.to(device)` 移入 GPU 的隐藏问题。
4. **修复 Stream 2（ISMS）白化约束量级**：将行正交与非对角通道去相关损失由 `.mean()`（除以 $d^2$）修正为 `.sum() / d`，加入 **FastICA 负熵非高斯性代理**及 1:1 卫星/无人机视角均衡采样（B1 ISMS 单流达 **`86.44%`**）。
5. **Windows + RTX 5070 全流程兼容修复**：修复路径分隔符、含冒号日志文件名、PyTorch 2.6+ `weights_only=False` 及评测 CLI 参数扩展。

---

## 本项目产出代码、脚本与数据文件说明

### 1. 代码与自动化脚本

| 文件路径 | 状态 | 功能说明 |
| --- | :---: | --- |
| [`train_stream1.py`](train_stream1.py) | 本项目完整实现 | Stream 1（`AutoEnc_MoE`）无监督训练主脚本：`CAdamW` 优化器、Cosine Warmup、显式搬移 `logit_scale` 到 CUDA、在线 D2S 评测、最优/最终权重与 JSON 日志保存 |
| [`utils/losses.py`](utils/losses.py) | 本项目完整实现 | `CycleAELoss` 实现：自重构与循环一致性、Z-score + 置信度门控 Log-Domain Sinkhorn OTCA 蒸馏、严格互近邻 `filter_InfoNCE`、潜空间循环与 MoE 辅助损失 |
| [`train_stream2.py`](train_stream2.py) | 本项目完整实现 | Stream 2（`ISMS`）无监督训练主脚本：1:1 卫星/无人机视角均衡采样、保存完全兼容官方 `isms_model_26_28.pth` 的 `state_dict` |
| [`utils/unsupervised_losses.py`](utils/unsupervised_losses.py) | 本项目完整实现 | `ISMSLoss` 实现：MSE 重构、`/d` 尺度 Stiefel 行正交约束、`/d` 尺度非对角通道去相关、FastICA 负熵非高斯性代理 |
| [`data/dataset.py`](data/dataset.py) | 本项目修复 | 兼容 Windows `\` 路径分隔符（`_resolve_path` / `_parse_scene_id`）及 PyTorch 2.6+ `weights_only=False` |
| [`extract_and_save.py`](extract_and_save.py) | 本项目修复 | 使用 `time.strftime('%Y%m%d_%H%M%S')` 修复 Windows 非法文件名字符 `:`，可选 `cv2` 导入，去除硬编码路径 |
| [`evaluate.py`](evaluate.py) | 本项目修复与增强 | 兼容 Windows/PyTorch 2.7，新增 `--zero_shot`、`--isms_only`、`--no_fusion`、`--feat_root` 等统一评测开关 |
| [`configs/`](configs/) | 本项目修复 | 清理 Linux `/root/autodl-tmp/` 硬编码路径，适配本地相对路径 |
| [`models/`](models/) | 官方原样保留 | `autoenc_moe.py`、`moe_layer.py`、`unsupervised_fusion.py` **零改动**，保证与官方权重 100% 兼容 |
| [`scripts/verify_pipeline.py`](scripts/verify_pipeline.py) | 本项目新增 | 701 场景合成跨视角基准自检脚本，用于验证训练管线、维度与收敛行为 |
| [`scripts/run_real_experiments.py`](scripts/run_real_experiments.py) | 本项目新增 | 真实 University-1652 官方复现 + 协议 B1（严格零泄露 351→350 未见场景）一键训练评测脚本 |
| [`scripts/run_b2_and_s2d.py`](scripts/run_b2_and_s2d.py) | 本项目新增 | 协议 B2（全量 701 场景无监督自训）及全量 S2D 交叉评测与结果汇总脚本 |
| [`GEOALIGN_REPORT.md`](GEOALIGN_REPORT.md) | 本项目新增 | 完整复现报告（含四层对照表、实现方案、公式推导、真实统计诊断、消融实验与文件清单） |

### 2. 实验指标 JSON 日志（`results/`，已提交至仓库）

| 文件路径 | 大小 | 内容说明 |
| --- | :---: | --- |
| [`results/real_u1652_d2s_summary.json`](results/real_u1652_d2s_summary.json) | 1.9 KB | D2S 全实验汇总（Zero-Shot、Official 单/双流、B1 严格未见与全量泛化、B2 全量自训） |
| [`results/real_u1652_s2d_summary.json`](results/real_u1652_s2d_summary.json) | 1.4 KB | S2D 全量（`701 × 51,355`）汇总（Zero-Shot、Official 单/双流、B1 泛化、B2 自训） |
| [`results/b1_metrics_stream1.json`](results/b1_metrics_stream1.json) | 169.6 KB | 协议 B1 Stream 1 逐 Epoch 训练损失、OTCA `p_max`、互近邻统计与评测曲线 |
| [`results/b1_metrics_stream2.json`](results/b1_metrics_stream2.json) | 36.4 KB | 协议 B1 Stream 2（80 ep）逐 Epoch 重构/正交/去相关/FastICA 指标日志 |
| [`results/b2_metrics_stream1.json`](results/b2_metrics_stream1.json) | 170.1 KB | 协议 B2 Stream 1 逐 Epoch 训练损失、OTCA `p_max`、互近邻统计与评测曲线 |
| [`results/b2_metrics_stream2.json`](results/b2_metrics_stream2.json) | 18.7 KB | 协议 B2 Stream 2（40 ep）逐 Epoch 重构/正交/去相关/FastICA 指标日志 |

### 3. GitHub Release 自训权重包（`geoalign_self_trained_weights.zip`，307.13 MB）

托管于 [Release `v1.0-u1652-reproduction`](https://github.com/mythccyyjj/GeoAlign-Reproduction/releases/tag/v1.0-u1652-reproduction)，**仅包含本项目从零自训产出的 10 个文件**（不含任何作者官方权重或网盘特征）：

| 压缩包内路径 | 大小 | 说明 |
| --- | :---: | --- |
| `outputs_self_trained/b1_stream1/300_param.t` | 128.34 MB | B1 协议（351→350 未见场景）自训 Stream 1 `AutoEnc_MoE` 权重 |
| `outputs_self_trained/b1_stream1/b1_stream1.yml` | < 0.01 MB | B1 协议 Stream 1 训练配置文件 |
| `outputs_self_trained/b1_stream1/metrics_stream1.json` | 0.16 MB | B1 协议 Stream 1 逐 Epoch 训练日志 |
| `outputs_self_trained/b1_stream2/isms_model_26_28.pth` | 25.03 MB | B1 协议自训 Stream 2 `ISMS` 权重（80 ep） |
| `outputs_self_trained/b1_stream2/metrics_stream2.json` | 0.03 MB | B1 协议 Stream 2 逐 Epoch 训练日志 |
| `outputs_self_trained/b2_stream1/300_param.t` | 128.34 MB | B2 协议（全量 701 场景）自训 Stream 1 `AutoEnc_MoE` 权重 |
| `outputs_self_trained/b2_stream1/b2_stream1.yml` | < 0.01 MB | B2 协议 Stream 1 训练配置文件 |
| `outputs_self_trained/b2_stream1/metrics_stream1.json` | 0.16 MB | B2 协议 Stream 1 逐 Epoch 训练日志 |
| `outputs_self_trained/b2_stream2/isms_model_26_28.pth` | 25.03 MB | B2 协议自训 Stream 2 `ISMS` 权重（40 ep） |
| `outputs_self_trained/b2_stream2/metrics_stream2.json` | 0.02 MB | B2 协议 Stream 2 逐 Epoch 训练日志 |

---

## 环境要求

- Windows 10/11 或 Linux
- Python 3.10+
- PyTorch `2.7.0+cu128`（验证平台：NVIDIA GeForce RTX 5070 12 GB，Blackwell）
- 主要依赖：`torch`、`torchvision`、`easydict`、`numpy`、`PyYAML`（原始图像提取另需 `opencv-python`、`timm` / `transformers` 与本地 `dinov3/`）

## 数据来源与学术引用

本项目不重新分发任何第三方数据与权重。如需完整复现实验，请从原始渠道获取：

- **作者官方仓库**：[JZLhope/GeoAlign](https://github.com/JZLhope/GeoAlign)
- **特征提取主干**：[facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)（`dinov3_vith16plus`）
- **参考前作**：[Collebt/EM-CVGL](https://github.com/Collebt/EM-CVGL)
- **作者百度网盘（测试特征 `feats_test`、`feats_test_s2d` 及官方权重 `300_param.t`、`isms_model_26_28.pth`）**：[点击下载](https://pan.baidu.com/s/1Er16FNa1j4xOphuujqguqg)（提取码：`1688`）

建议本地目录结构：

```text
GeoAlign/
├── configs/                # 配置文件（已适配相对路径）
├── data/                   # 数据加载器（University-Release 原图可选放置于此）
├── feats_test/             # D2S 预提取测试特征（自作者网盘获取，不入库）
├── feats_test_s2d/         # S2D 预提取测试特征（自作者网盘获取，不入库）
├── models/                 # 官方模型结构（零改动）
├── outputs_official/       # 作者官方权重（base_stream1/300_param.t, base_stream2/isms_model_26_28.pth）
├── outputs_self_trained/   # 本项目自训权重（可从 Release 下载解压）
├── results/                # 全部实验指标 JSON 日志（已入库）
├── scripts/                # 合成验证与一键真实实验脚本（已入库）
├── utils/                  # 损失函数（CycleAELoss / ISMSLoss）与优化器
├── GEOALIGN_REPORT.md      # 完整复现报告
└── README.md               # 本说明文档
```

## 快速开始（PowerShell）

```powershell
# 1. 克隆本复现仓库
git clone https://github.com/mythccyyjj/GeoAlign-Reproduction.git
cd GeoAlign-Reproduction

# 2. 指定 Python 环境（示例）
$PY = ".\.venv\Scripts\python.exe"

# 3. 合成基准自检（无需下载特征即可跑通训练与评测管线）
& $PY scripts/verify_pipeline.py

# 4. 官方权重复现评测（需先从作者网盘获取 feats_test / feats_test_s2d / outputs_official）
& $PY evaluate.py --zero_shot --mode D2S
& $PY evaluate.py --mode D2S --moe_weight outputs_official/base_stream1/300_param.t --isms_path outputs_official/base_stream2/isms_model_26_28.pth
& $PY evaluate.py --mode S2D --moe_weight outputs_official/base_stream1/300_param.t --isms_path outputs_official/base_stream2/isms_model_26_28.pth

# 5. 一键复现零标签从零自训（B1 严格零泄露 + B2 全量 701 场景）
& $PY scripts/run_real_experiments.py
& $PY scripts/run_b2_and_s2d.py

# 6. 可选：如拥有 University-1652 原始 JPG 图像及 Meta 授权 DINOv3 权重，可从原图重提特征
& $PY extract_and_save.py configs/base_dinov3_extract_train.yml --model_name dinov3_vith16plus --weights <DINOv3权重路径> --save_dir ./feats --desc_layer 26 28
& $PY extract_and_save.py configs/base_dinov3_extract_D2S.yml   --model_name dinov3_vith16plus --weights <DINOv3权重路径> --save_dir ./feats_test --desc_layer 26 28
& $PY extract_and_save.py configs/base_dinov3_extract_S2D.yml   --model_name dinov3_vith16plus --weights <DINOv3权重路径> --S2D --save_dir ./feats_test_s2d --desc_layer 26 28
```

## 致谢

感谢 [JZLhope/GeoAlign](https://github.com/JZLhope/GeoAlign)、[facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) 与 [Collebt/EM-CVGL](https://github.com/Collebt/EM-CVGL) 的开源工作。
