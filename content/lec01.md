本讲为 MIT 6.5940《微型机器学习与高效 AI 计算》（TinyML and Efficient AI Computing，2026 年秋季版，课程主页 `https://efficientml.ai`）的开篇导论，共 91 页讲义。主讲人为 MIT EECS 副教授、NVIDIA 杰出科学家韩松（Song Han）。本讲系统阐释了深度学习算力需求与硬件供给之间的剪刀差，全景梳理了视觉、语言、多模态、具身智能与科学计算领域的高效 AI 核心突破，对比了云端 GPU、边缘 SoC/DSP/NPU 与微控制器（MCU）的硬件演进曲线，并详细介绍了本课程的知识架构、实验体系与考核规范。

## 1. 课程主讲人与核心研究背景（Slides 1–2）

本课程由 **韩松（Song Han）** 教授主讲（MIT EECS 副教授，NVIDIA 杰出科学家，`@SongHan_MIT`）。讲义封面图像由 MIT HAN Lab 研发的高效文生图模型 **SANA** 生成。

主讲人学术与产业履历要点：

- **教育背景**：清华大学本科学位；斯坦福大学博士学位，师从计算机体系结构大师 **Bill Dally** 教授。
- **代表性学术成果**：
  - **Deep Compression**（深度压缩）：获 **ICLR 最佳论文奖**（Best Paper Award）。
  - **EIE**（高效推理引擎，Efficient Inference Engine）：入选 **ISCA 50 年历史上引用量前五的论文**（Top-5 cited paper in 50 years of ISCA）。
  - **AWQ**（激活感知权重量化，Activation-aware Weight Quantization）：获 **MLSys 最佳论文奖**。
- **产业创业与荣誉**：深鉴科技（**DeePhi**，现隶属 AMD）联合创始人、**OmniML**（现隶属 NVIDIA）联合创始人；获评《麻省理工科技评论》“35 岁以下科技创新 35 人”（TR35）、NSF Career Award、IEEE “AI's 10 to Watch: The Future of AI” 奖及斯隆研究奖（Sloan Research Fellowship）。

---

## 2. 核心驱动力：AI 算力供需鸿沟与模型压缩（Slides 3–5）

### 2.1 模型参数规模与硬件显存容量的剪刀差（Slides 3–4）

现代深度神经网络（尤其是大语言模型）的参数量以指数级速度膨胀，而单芯片 GPU/TPU 的显存容量增长远滞后于模型规模的扩张。**模型压缩与高效 AI 计算正是弥合算力需求与硬件供给之间鸿沟的关键桥梁**。

下表整理了 2017–2026 年间代表性语言模型参数规模与同期旗舰 AI 芯片显存容量的对比（对数尺度演化）：

| 年份区间 | 代表性语言模型 | 模型参数量（Billion） | 同期旗舰硬件芯片 | 单卡显存容量（GB） |
| :--- | :--- | :---: | :--- | :---: |
| 2017 | Transformer | 0.05B | NVIDIA P100 | 16 GB |
| 2018 | GPT / BERT | 0.11B / 0.34B | NVIDIA V100 / TPUv3 | 32 GB / 32 GB |
| 2019 | GPT-2 / MegatronLM | 1.5B / 8.3B | — | — |
| 2020–2021 | GPT-3 / MT-NLG | 175B / 530B | NVIDIA A100 (40GB / 80GB) | 40 GB / 80 GB |
| 2023–2024 | GPT-MoE-1.8T\* | 1,800B | Google TPUv5p / NVIDIA B200 | 96 GB / 192 GB |
| 2025–2026 | Grok-3 | 2,700B | Google TPUv7 / NVIDIA R200 | 192 GB / 288 GB |

从 2017 年的 Transformer（0.05B）到 2025–2026 年的 Grok-3（2,700B），模型参数量增长了约 $54,000\times$；而同期单卡显存仅从 P100 的 16 GB 增长至 R200 的 288 GB（约 $18\times$）。

### 2.2 剪枝与稀疏化研究的爆发及硬件原生支持（Slide 5）

自 2015 年以来，**剪枝与稀疏化（Pruning and Sparsity）** 领域的学术论文发表数量呈现爆发式增长，横跨算法设计与系统实现两个维度（论文索引仓库：`https://github.com/mit-han-lab/pruning-sparsity-publications`）。算法创新已直接推动硬件微架构演进——例如 **NVIDIA Ampere 架构的 Sparse Tensor Core** 原生支持 **2:4 结构化稀疏**（每 4 个连续权重中至少有 2 个为零），将理论计算吞吐直接翻倍。

---

## 3. 无处不在的深度学习（上）：视觉感知与生成模型（Slides 6–33）

深度学习已全面渗透至 **视觉（Vision）、语言（Language）与多模态（Multimodal）** 三大领域，但其计算代价极为高昂。如何在保证精度的同时让模型变得轻量且高速，是贯穿全课的核心命题（Slides 6–7）。

### 3.1 图像分类的超越人类精度与计算代价（Slides 8–10）

在 ImageNet 图像分类竞赛中，深度神经网络推动 Top-5 错误率大幅下降，并于 2015 年起超越人类水平（5.1%）：

| 年份 | 2010 | 2011 | 2012 (AlexNet) | 2013 | 2014 (GoogLeNet) | 2015 (ResNet) | 2016 | 2017 (SENet) | 人类基准 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ImageNet Top-5 错误率 (%)** | 28.2 | 25.8 | 16.4 | 11.7 | 6.7 | 3.6 | 3.0 | **2.3** | 5.1 |

然而，**高准确率伴随高昂的计算代价**（Slide 9，引自 Deng et al., IEEE 2020）：手工设计的经典卷积网络（如 MobileNetV1、IGCV3-D、InceptionV2/V3、DenseNet-121/169/264、ResNet-50/101、ResNeXt-50/101、DPN-92、Xception）往往需要高达 4B–9B MACs 与 16M–64M 参数量，方可将 ImageNet Top-1 准确率推升至 77%–80%。

**神经架构搜索（NAS）与 AutoML 显著降低了计算成本**（Slide 10）：相比手工网络，EfficientNet、ProxylessNAS、MobileNetV2/V3、AmoebaNet、PNASNet、ShuffleNet、DARTS、NASNet-A 等方法持续将帕累托前沿推向“更低 MACs、更高 Top-1 精度”的左上角。其中，韩松团队提出的 **Once-for-All（OFA）** [Cai et al., ICLR 2020] 仅用 **595M MACs** 即达到 **80.0% ImageNet Top-1 准确率**，相比同等精度的手工架构减少了 **$14\times$ 计算量**。

### 3.2 手机端与微控制器（MCU）上的高效视觉与端侧训练（Slides 11–15）

- **手机端日常视觉应用（Slides 11–12）**：高效深度学习使端侧隐私推理成为日常体验，包括 iPhone 相册智能标签（Photo Tags）、本地隐私人物识别（*Recognizing People in Photos Through Private On-Device Machine Learning*, Apple 2021），以及移动端实时 2D 人体姿态估计 **Lite Pose** [Wang et al., CVPR 2022]。
- **微控制器上的微型视觉推理（Slide 13）**：**MCUNet** [Lin et al., NeurIPS 2020] 将 TinyML 带入极度资源受限的物联网（IoT）微控制器（如 ARM Cortex-M7 + OpenMV 摄像头），实现了实时人体检测（Person Detection）与口罩佩戴检测（Facial Mask Detection）。
- **边缘与微控制器上的高效端侧训练（Slides 14–15）**：
  - **为何需要端侧学习（On-Device Learning）**：智能边缘设备本地采集的新数据往往包含用户隐私，无法上传至云端服务器。端侧持续适配（Continual Adaptation）具备**更好的隐私保护、更低的云端通信与算力成本、高度个性化定制以及终身学习（Lifelong Learning）**优势。
  - **核心挑战**：训练过程需保存中间激活、梯度与优化器状态，其显存与计算开销远高于推理，极难装入仅有数百 KB SRAM 的边缘硬件。
  - **MCUNetV3 突破**：通过三大协同技术——**(1) 量化感知缩放（Quantization-aware Scaling, QAS）**、**(2) 稀疏层/张量更新（Sparse Layer/Tensor Update）**、**(3) 微型训练引擎（Tiny Training Engine, TTE）+ 算子重排序（Operator Reordering）**——成功将训练峰值内存压缩至 **256 KB SRAM 约束以内**，相较云端框架实现约 **$2300\times$** 内存缩减：

| 训练框架 / 优化阶段 | 峰值训练内存 | 相对前一阶段压缩比 | 备注 |
| :--- | :---: | :---: | :--- |
| PyTorch（云端） | 652 MB | — | 标准云端训练基线 |
| TensorFlow（云端） | 303 MB | — | 标准云端训练基线 |
| MNN（边缘框架） | 41.5 MB | — | 移动端推理/训练引擎 |
| + Tiny Training Engine (TTE) | 5.7 MB | $7.3\times$ | 消除运行期解释开销与图编译优化 |
| + Quantization-aware Scaling (QAS) | 2.9 MB | $2.0\times$ | 稳定 INT8 量化训练梯度尺度 |
| + Sparse Layer/Tensor Update | 355 KB | $8.8\times$ | 仅更新高贡献层/通道以削减激活缓存 |
| + Operator Reordering | **141 KB** | $2.4\times$ | 算子调度重排，总计相对云端达 **$2300\times$** 缩减（满足 256 KB 约束） |

### 3.3 高分辨率可提示分割：SAM 与 EfficientViT-SAM（Slides 16–19）

Meta 发布的 **Segment Anything（SAM）** [Kirillov et al., ICCV 2023] 开创了可提示通用图像分割范式，但其重型 ViT-H 图像编码器推理极慢。**EfficientViT-SAM** [Cai et al., ICCV 2023]（在线演示 `https://evitsam.hanlab.ai/`）采用 **多尺度线性注意力（Multi-Scale Linear Attention）** 进行高分辨率稠密预测，大幅加速 SAM：

- 在 A100 GPU（TensorRT FP16）基准测试中，相比 SAM-ViT-H（零样本 COCO mAP 约 46.5），EfficientViT-SAM 在保持甚至超越其零样本分割精度的同时（EfficientViT-SAM-XL / L 达 47.5–47.8 mAP，显著高于 MobileSAM 的 38.7、EdgeSAM 的 42.1、EfficientSAM 的 44.4），实现了 **$16.5\times$（XL 系列）至 $48.9\times$（L 系列）的端到端吞吐加速**（吞吐量跃升至数百 image/s）。
- 实测对比中，**EfficientViT-SAM-XL1 达到 182 image/s**，而原始 **SAM（ViT-H）仅为 11 image/s**。

### 3.4 从判别式到生成式：扩散模型与高效图像/3D/视频生成（Slides 20–30）

生成式 AI（如 Midjourney、Stable Diffusion）能够根据自然语言提示词生成逼真图像，例如“扮演疯狂科学家混合发光化学药剂的泰迪熊”、“1960 年代海报风格中宛如宇宙行星的一碗汤”、“宇航员在火星骑马的照片”。然而，生成模型的训练与推理成本极为惊人：仅训练 **Stable Diffusion** 就耗费了 **600,000 美元**（256 块 A100 GPU，累计 15 万 GPU 小时）（Slide 20）。

#### 生成模型的计算量远超判别式模型且随分辨率超二次方增长（Slide 21）

- **跨模型单步/单次推理计算量对比**：

| 模型 | 参数量 | 输入 / 生成设定 | 计算量（T MACs） | 相对倍率 |
| :--- | :---: | :--- | :---: | :---: |
| ViT-H | 0.6B | $518 \times 518$ 图像输入 | 1.02 T | $1\times$（基线） |
| Llama3 | 8B | 1024 Context + 512 Output | 11.2 T | 约 $11\times$ ViT-H |
| FLUX.1 | 12B | $1\text{K} \times 1\text{K}$ 图像，**单步去噪** | 37.2 T | **$3.3\times$ Llama3 / $36\times$ ViT-H** |
| CogVideoX | 5.6B | $480 \times 720$，49 帧视频，**单步去噪** | 332 T | **$8.9\times$ FLUX.1** |

- **分辨率缩放瓶颈**：在 FLUX.1 上，随着图像边长从 $1024$ 提升至 $1536, 2048, 2560, 3072, 3584, 4096$，计算量飙升至接近 $2,000\text{ T MACs}$，呈现**随分辨率超二次方（Super-Quadratic）增长**趋势。

#### 高效图像生成四大代表工作（Slides 22–27）

1. **GAN Compression** [Li et al., CVPR 2020]（Slide 22）：通过剪枝将条件 GAN 计算量降低 **$9\text{--}21\times$**：
   - **CycleGAN（马→斑马）**：57G → 2.7G MACs（$21\times$）；在 NVIDIA Jetson Xavier GPU 实测中，原始 CycleGAN（56.8G MACs，12.1 FPS，FID 61.5）经压缩后降至 **3.50G MACs（$16.2\times$）**、速度提升至 **40.0 FPS（$3.3\times$）**，且 FID 反而从 61.5 优化至 **53.6**（FID 越低质量越好）。
   - **Pix2pix（边缘→鞋）**：57G → 4.8G MACs（$12\times$）。
   - **GauGAN（Cityscapes 街景）**：281G → 31.7G MACs（$9\times$）。
2. **Anycost GAN** [Lin et al., CVPR 2021]（Slides 23–24）：针对交互式修图在移动端（如 iPad、笔记本）运行过慢的问题，借鉴 Once-for-All 思想**一次训练（Train once）**得到弹性生成器：交互草稿阶段运行低开销小网络实现实时预览，最终定稿阶段切换至大网络输出高质量成图。支持 $1\times, 0.7\times, 0.5\times, 0.4\times, 0.2\times$ 五档计算预算与阶梯定价（0.01 美元 → 0.002 美元），在 $0.2\times$ 预算下仍保持良好视觉质量。
3. **SIGE：空间稀疏推理** [Li et al., NeurIPS 2022]（Slide 25）：在局部图像修复（Inpainting）与编辑（SDEdit）场景下，仅对被修改的空间区域执行计算，在 NVIDIA RTX 3090 上将 Stable Diffusion 加速超 $4\times$：
   - **图像修复（11.6% 遮罩区域）**：1855 GMACs / 369 ms → **514 GMACs（$3.6\times$）/ 95.0 ms（$3.9\times$）**。
   - **图像编辑（Stable Diffusion + SDEdit，2.9% 编辑区域）**：1855 GMACs / 369 ms → **353 GMACs（$5.3\times$）/ 76.4 ms（$4.8\times$）**。
4. **DistriFusion：分布式并行加速高分辨率扩散生成**（Slides 26–27）：
   - **单卡基线（1 GPU）**：907 T MACs，延迟 **12.3 s**。
   - **朴素切分并行（Naïve Parallelization，4 GPUs）**：单卡 190 T MACs（减少 $4.8\times$），延迟 3.14 s（$3.9\times$），但因分块间缺乏全局上下文交互，**出现严重的物体重复伪影（Duplicated Subjects）**。
   - **DistriFusion（4 GPUs）**：单卡 227 T MACs（减少 $4.0\times$），延迟 **4.16 s（$3.0\times$ 加速）**，且**完全消除拼接伪影**。

#### 3D 生成与视频生成前沿（Slides 28–30）

- **3D 生成（Slide 28）**：以 **One-2-3-45++** 为代表的扩散模型已能从单张参考图像直接生成高保真 3D 物体资产。
- **视频生成（Slides 29–30）**：以 Google **Imagen Video**（`https://imagen.research.google/video/`）为代表的文生视频扩散模型能够依据自然语言描述生成高真实度动态视频；正如原论文所指出，视频建模是远比图像更艰巨的任务，**即便在 5.6B 参数规模下其性能仍远未饱和**，对高效计算提出了更严苛的要求。

![Lecture 1 Slide 29：Google Imagen Video 文生视频扩散模型生成的 12 组多样化真实感视频帧示例（涵盖动物运动、流体倒咖啡、城市车流、自然景观与冰激凌融化等），底部强调“视频建模是更困难的任务，模型规模达到 5.6B 时性能仍未饱和”](/assets/images/lec01_s29.png)

### 3.5 从 2D 视觉走向 3D 视觉与自动驾驶感知（Slides 31–33）

- **自动驾驶的算力重负（Slide 31）**：以 Waymo Driver 为例，为完成实时环境感知，车辆后备箱塞满了整套高性能计算工作站。
- **Fast-LiDARNet** [Liu et al., ICRA 2021]（Slide 32）：通过算法与系统协同设计加速激光雷达点云 3D 感知，使帧率突破“过慢而无法安全驾驶”的瓶颈，达到 **30+ FPS 实时性能**。
- **BEVFusion** [Liu et al., 2022]（Slide 33）：在统一的鸟瞰图（Bird's-Eye View, BEV）特征空间中实现高效的多传感器（相机 + 激光雷达）与多任务融合，同步完成 **3D 目标检测**（汽车、行人、卡车）与 **BEV 地图语义分割**（可行驶区域、车道分隔线、人行道、斑马线、护栏）。

---

## 4. 无处不在的深度学习（中）：自然语言处理与大语言模型（Slides 34–53）

### 4.1 典型语言应用与高效神经机器翻译（Slides 34–38）

深度学习驱动了 **ChatGPT** 对话式大语言模型、**GitHub Copilot** 上下文代码补全以及 **神经机器翻译（NMT）**（如 Google Translate 与 iPhone 端侧实时对话翻译）。

在高效 NMT 方面，**Lite Transformer**（长短程注意力机制，Long-Short Range Attention）[Wu et al., ICLR 2020] 结合量化与剪枝，在英法（En-Fr）翻译任务上实现了 **$18.2\times$ 模型压缩且 BLEU 分数不降反升**（Slide 38）：

| 模型配置 | 模型体积（MB） | 阶段压缩比 | En-Fr 翻译 BLEU 分数 |
| :--- | :---: | :---: | :---: |
| 原始 Transformer | 176.0 MB | — | 39.5 |
| Lite Transformer | 69.2 MB | $2.5\times$ | 39.6 |
| + 量化（Quantization） | 17.3 MB | $4.0\times$ | 39.6 |
| + 量化与剪枝（Quantization & Pruning） | **9.7 MB** | $1.8\times$（总计 **$18.2\times$**） | **39.9** |

### 4.2 大语言模型的涌现能力与参数膨胀（Slides 39–44）

大语言模型随规模扩张展现出令人惊叹的**涌现行为（Emergent Behaviors）**：

- **零样本/少样本上下文学习（Zero/Few-shot Learning）**（Slides 39–40，Brown et al., GPT-3, 2020）。
- **思维链推理（Chain-of-Thought, CoT）**（Slides 41–43，Wei et al., 2022）：引导模型输出分步推理过程，在复杂算术与逻辑任务上带来质变。

然而，这些能力均以极其庞大的模型规模为代价（Slide 44）：按 FP16 存储计算，2017–2022 年间语言模型从 Transformer（0.05B）、GPT（0.11B）、BERT（0.34B）、GPT-2（1.5B）、MegatronLM（8.3B）、T-NLG（17B）一路攀升至 GPT-3（175B）与 MT-NLG（530B），远远超出 TPUv2（16 GB）、V100/TPUv3（32 GB）乃至 A100（40/80 GB）的单卡显存容量。

### 4.3 高效大语言模型：Token 剪枝、低比特量化与端侧部署（Slides 45–53）

1. **SpAtten：级联 Token 剪枝** [Wang et al., HPCA 2021]（Slide 45）：将注意力概率矩阵按列（垂直方向）累加，得到各 Token 的累积重要性分数（例如 `0.4, 1.0, 0.3, 1.2, 1.7, ...`），动态剪除重要性分数过低的冗余 Token，减少后续层计算与访存开销。
2. **为何必须在边缘端运行 LLM（Slides 46, 48）**：
   - 在笔记本电脑、汽车、机器人等终端本地运行 Copilot（代码补全、办公助手、游戏对话）极具价值；
   - 这些设备资源受限、功耗敏感，且常处于**离线断网环境**；
   - **数据隐私与安全**：用户不愿将个人敏感数据上传云端，同时端侧部署支持高度**个性化定制**。
3. **LLM 量化与 TinyChat / TinyChatEngine 系统（Slides 47–52）**：
   - 依托 **SmoothQuant** 与 **AWQ（Activation-aware Weight Quantization）** 低比特量化算法，解决 LLM 显存装不下与解码带宽受限的难题。
   - **TinyChatEngine**（`https://github.com/mit-han-lab/TinyChatEngine`）：完全从零基于 C/C++ 构建的压缩推理引擎，易于安装并移植至各类边缘平台。
   - **TinyChat**（`https://tinychat.hanlab.ai`，`https://github.com/mit-han-lab/llm-awq`）：提供全 Python 用户接口，灵活支持 LLaMA、MPT、Falcon 等主流模型。实测性能如下：

| 部署硬件平台 | 模型与精度配置 | 生成吞吐（tokens/s） | 加速比 / 亮点 |
| :--- | :--- | :---: | :--- |
| NVIDIA Jetson Orin Nano（约 7 GB 可用显存） | 7B LLM（W4A16, AWQ） | 流畅本地部署 | 仅凭 ~7 GB 显存运行 7B 模型 |
| NVIDIA Jetson Orin | LLaMA-2-7B（W4A16, AWQ） | **30 tokens/s** | 边缘 GPU 实时交互 |
| NVIDIA Jetson Orin | LLaMA-2-13B（W4A16, AWQ） | **17 tokens/s** | 边缘端运行 130 亿参数模型 |
| NVIDIA RTX 4090 | LLaMA-2-7B（FP16 基线） | 50 tokens/s | $1.0\times$ |
| NVIDIA RTX 4090 | LLaMA-2-7B（W4A16, AWQ） | **166 tokens/s**（exLLaMA 设定下达 **195 tokens/s**） | **$3.3\times$ 加速** |

4. **手机端 LLM 应用（Slide 53）**：如 **Apple Intelligence** 在 iPhone 上提供端侧摘要（Summarization）、智能回复（Smart Reply）与写作辅助工具（Writing Tools）。

---

## 5. 无处不在的深度学习（下）：多模态、具身智能、博弈与科学发现（Slides 54–68）

### 5.1 视觉-语言大模型（VLM）与 VILA（Slides 54–64）

- **LLaVA 与 AWQ 4-bit 量化（Slides 55–56）**：LLaVA（使用 13B LLaMA 作为语言底座）实现了通用视觉-语言理解；**AWQ** [Lin et al., 2023] 将视觉-语言模型量化至 **4-bit**，依然保持出色的多模态理解质量。
- **VILA：视觉-语言模型预训练方法论** [Lin et al., CVPR 2024]（`https://vila.mit.edu/`，Slides 57–64）：
  - **五大核心经验法则（Slide 57）**：
    1. **数据与训练配方比网络架构更关键**（Data and training recipe matters more than architecture）。
    2. 仅做视觉指令微调（Visual Instruction Tuning）不够，必须引入**视觉-语言预训练**。
    3. 仅有图文对（Image-text pairs）不够，**交错图文数据（Interleaved image-text data）**至关重要。
    4. 实现视觉上下文学习（Visual In-Context Learning）需要**解冻（Unfreeze）LLM 骨干**。
    5. 在训练中**重新混入纯文本数据（Re-blending text-only data）**可有效恢复纯文本能力。
  - **多模态能力展示（Slides 58–63）**：视频内容理解（识别足球进球与球员庆祝）、时序动作预测（搅拌机内放入草莓→即将开机打成果昔；研钵放香料→即将研磨）、视觉少样本上下文推理（输入 `<image> Boston. <image> Toronto. <image>` → 准确识别并输出 `San Francisco`），以及细粒度地标识别与文化历史描述（准确识别意大利庞贝古城遗址并生成详尽解说）。
  - **端侧部署（Slide 64）**：经过压缩与系统优化，VILA 可直接在 **MacBook M1 CPU** 上本地流畅运行。

### 5.2 具身智能 VLA、博弈与科学发现（Slides 65–68）

- **视觉-语言-动作模型（Vision-Language-Action, VLA）**（Slides 65–66）：机器人 Transformer 依据自然语言指令直接控制机械臂完成操作，经过高效部署后可在 **笔记本电脑 RTX 5090 GPU 上以 15 Hz 频率实时闭环控制**。
- **博弈 AI — AlphaGo**（Nature 2016，Slide 67）：结合深度神经网络与蒙特卡洛树搜索以 4–1 战胜李世石，但其算力消耗惊人——动用 **1,920 颗 CPU 与 280 块 GPU**，**每盘棋电费高达 3,000 美元**。
- **科学发现 — AlphaFold 2**（Nature 2021，Slide 68）：破解生物学界 50 年难题（蛋白质三维结构预测），计算预测结果与实验测定高度吻合；其训练消耗了 **16 块 TPUv3（128 个 TPUv3 核心）连续运行数周**。

---

## 6. 深度学习三支柱与全谱系 AI 硬件演进（Slides 69–80）

### 6.1 深度学习三支柱与软硬件协同趋势（Slides 69–71）

深度学习的成功建立在 **算法（Algorithm）、硬件（Hardware）与数据（Data）** 三大支柱之上（Slide 69）。

![Lecture 1 Slide 69：深度学习的三大支柱——算法（以 AlexNet 论文与核心代码为代表）、硬件（以 NVIDIA RTX 3090 GPU 与芯片电路为代表）以及数据（以 ImageNet 大规模数据集与二进制数据流为代表）](/assets/images/lec01_s69.png)

- **微架构对量化与剪枝的原生支持带来巨大收益（Slide 70）**：引自 Bill Dally（*GPUs, Machine Learning, and EDA*）与 M. Horowitz 等人的研究，数据格式从 **FP32 → FP16 → INT8**、计算形态从 **稠密（Dense）→ 稀疏（Sparse）** 演进，配合专用指令与单元（8 位整数 4 元素向量点积、半精度矩阵乘加、整数矩阵乘加），显著提升了芯片能效与吞吐。
- **先进工艺节点下软件创新的主导地位（Slide 71）**：随着芯片制程进入先进工艺节点，**软件与算法开发成本在总成本结构中占据主导地位**。因此，本课程核心聚焦于为高效 AI 计算设计全新的算法与系统软件。

### 6.2 云端 AI 硬件：NVIDIA GPU 十年演进（2016–2026，Slide 72）

| 芯片型号（发布年份） | 稠密 FP16 算力（TOPs） | 显存容量（GB） | 显存带宽（GB/s） | 功耗 TDP（W） |
| :--- | :---: | :---: | :---: | :---: |
| **P100**（2016） | 18.7 | 16 | 732 | 250 |
| **V100 SXM**（2017） | 125 | 32 | 900 | 300 |
| **A100 SXM**（2020） | 312 | 80 | 2,039 | 400 |
| **H100 SXM**（2022） | 990 | 80 | 3,350 | 700 |
| **B100 SXM**（2024） | 1,750 | 192 | 8,000 | 700 |
| **Rubin GPU**（2026） | 4,000 | 288 | 22,000 | 2,300 |

### 6.3 边缘 AI 硬件：NVIDIA Jetson、Qualcomm Hexagon 与 Apple Neural Engine（Slides 73–75）

#### NVIDIA Jetson 模块化系统（System on Module, SOM，Slide 73）

Jetson 是集成了 GPU、CPU、内存、电源管理及高速接口的完整边缘计算模组：

| Jetson 型号 | AI 算力（TOPs） | 功耗（W） | 内存（GB） |
| :--- | :---: | :---: | :---: |
| Nano | 0.5 | 10 | 4 |
| TX2 | 1.3 | 15 | 4 |
| Xavier NX | 21.0 | 20 | 8 |
| AGX Xavier | 32.0 | 30 | 16 |
| AGX Orin 32GB | 200.0 | 40 | 32 |
| AGX Orin 64GB | 275.0 | 60 | 64 |
| AGX Thor 128GB | 1,035.0 | 130 | 128 |

#### Qualcomm Hexagon DSP（高通骁龙移动平台，Slide 74）

Hexagon 是高通面向低功耗多场景应用的数字信号处理器（DSP）家族：

| 骁龙平台 | AI 算力（TOPs） | 功耗（W） | 内存（GB） |
| :--- | :---: | :---: | :---: |
| Snapdragon 845 (S845) | 3 | 9 | 4 |
| Snapdragon 855 (S855) | 7 | 10 | 8 |
| Snapdragon 865 (S865) | 15 | 10 | 12 |
| Snapdragon 888 (S888) | 26 | 10 | 16 |
| Snapdragon 8 Gen 1 (S8G1) | 52 | 10 | 16 |

#### Apple Neural Engine（苹果神经网络引擎 ANE，Slide 75）

ANE 是集成于 Apple Silicon 中的高能效、高吞吐机器学习推理加速引擎（各代芯片典型整机峰值功耗维持在 6–8 W 区间）：

| Apple 芯片 | A11 | A12 | A13 | A14 | A15 | A16 | A17 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ANE 算力（TOPs）** | 0.6 | 5 | 6 | 11 | 15.8 | 17 | 35 |
| **内存（GB）** | 3 | 4 | 4 | 6 | 6 | 6 | 8 |
| **典型功耗范围（W）** | ~8 | ~6 | ~6 | ~6 | ~6 | ~6 | ~8 |

### 6.4 微控制器（MCU）与云—边—端硬件鸿沟（Slides 76–77）

**微控制器（Microcontroller, MCU）** 是专为嵌入式系统设计的紧凑型单芯片集成电路，将处理器、片上内存与 I/O 外设集成于一颗芯片之中（Slide 76）：

| MCU 开发板 / 芯片 | 整数算力（DMIPS\*） | 功耗（mW） | 片上内存 SRAM（KB） |
| :--- | :---: | :---: | :---: |
| Arduino Zero | 45 | 6 | 32 |
| Arduino DUE | 158 | 26 | 96 |
| STM32 F407VGT | 210 | 132 | 196 |
| STM32 F746NG | 462 | 360 | 320 |

> \*注：**DMIPS**（Dhrystone Million Instructions Per Second）为衡量整数计算能力的基准指标。

将云端、移动端与微型物联网端并列对比，可以直观感受到数量级的资源悬殊（Slide 77）：

| 计算层级 | 内存容量（存放中间激活 Activation） | 存储容量（存放模型权重 Weights） |
| :--- | :---: | :---: |
| **Cloud AI（云端 AI）** | 80 GB | ~TB / PB |
| **Mobile AI（移动端 AI）** | 4 GB | 256 GB |
| **Tiny AI（微控制器 MCU）** | **320 KB** | **1 MB** |

### 6.5 从“大算力深度学习”迈向“微型与高效深度学习”（Slides 78–80）

重新审视硬件、数据、算法三大支柱（Slide 78），当今深度学习的主流范式依赖**海量算力、庞大工程师团队、海量标注数据与高额碳排放**（Slide 79）；而 **Tiny Deep Learning（TinyML 与高效 AI）** 致力于反转这一不可持续的曲线——追求**更少算力、更少人力工程（自动化搜索与编译）、更少数据以及更低碳足迹**（Slide 80）。

![Lecture 1 Slide 78：重审深度学习的硬件、数据与算法三大支柱，引出从高能耗、重人力、高碳排的“大深度学习”转向绿色可持续的“微型高效深度学习（TinyML）”的范式变革](/assets/images/lec01_s78.png)

---

## 7. MIT 6.5940 课程全景、实验体系与考核规范（Slides 81–91）

### 7.1 课程定位、跨学科版图与基本安排（Slides 81–86）

MIT 6.5940 聚焦高效机器学习算法与系统，系统教授模型压缩、剪枝、量化、神经架构搜索、分布式训练、模型服务、模型并行、梯度压缩、端侧微调，以及面向大语言模型与扩散模型的专用加速技术。

![Lecture 1 Slide 82：MIT 6.5940（2026 年秋季）课程主页概览、上课时间地点、先修课要求（6.191 与 6.390），以及右侧展示的树莓派、STM32/OpenMV 微控制器、NVIDIA Jetson、智能手机等典型边缘设备与移动端实时姿态/检测/分割演示](/assets/images/lec01_s82.png)

- **课程基本物流信息（Slide 82）**：
  - 课程网站：`https://efficientml.ai`；课程录像：`https://live.efficientml.ai/`
  - 上课时间与地点：周二 / 周四 4:00–5:30 PM，教室 54-100；答疑时间（Office Hour）：周四 5:30–6:30 PM ET（54-100）。
  - 讨论与提交平台：Piazza（讨论）、Canvas（作业提交）。
  - 严格先修要求：需同时修完 **6.191（Computation Structures）** 与 **6.390（Intro to Machine Learning）**（不批准先修课豁免，本学期暂不接受跨校注册）。

- **课程三大核心技术模块（Slides 83–84）**：
  1. **高效推理（Efficient Inference）**：剪枝、量化、神经架构搜索、知识蒸馏。
  2. **高效训练（Efficient Training）**：梯度压缩、端侧训练、联邦学习。
  3. **面向特定应用的优化（Application-Specific Optimizations）**：大语言模型（LLM）、生成式内容（AIGC）、视频理解与生成、3D 点云感知。

- **跨学科定位（Slides 85–86）**：本课程横跨 **系统（System）与算法（Algorithm）**，处于 MIT EECS 学院 **AI+D（人工智能与决策）、EE（电子工程）、CS（计算机科学）** 三大学科交汇点：
  - **AI+D 关联课程**：机器学习导论（`6.3900 [6.036]`，先修）、深度学习（`6.S898`）、计算机视觉前沿（`6.8300`）。
  - **EE 关联课程**：计算结构（`6.1910 [6.004]`，先修）、深度学习硬件架构（`6.5930 [6.825]`）、微机项目实验（`6.2060 [6.115]`）。
  - **CS 关联课程**：计算机系统架构（`6.5900 [6.823]`）、软件性能工程（`6.1060 [6.172]`）、移动与传感器计算（`6.1820 [6.808]`）。

### 7.2 课程实验、成绩评定与往届优秀项目（Slides 87–90）

#### 课程实验序列（Slides 87, 89）

除热身实验 **Lab 0：PyTorch 入门（Getting Started with PyTorch）** 外，全学期包含 **5 个计分实验**：

1. **Lab 1**：GPU 基础（GPU Basics）
2. **Lab 2**：模型剪枝（Pruning）
3. **Lab 3**：神经架构搜索（Neural Architecture Search）
4. **Lab 4**：模型量化（Quantization）
5. **Lab 5**：在笔记本电脑上部署大语言模型（LLM Deployment on Laptop）——将亲手量化并部署一个本地对话机器人。**最低硬件要求**：macOS / Linux / Windows 操作系统，x86（Intel/AMD）或 ARM（Apple M1/M2）处理器，**8 GB 内存**，**5 GB 可用硬盘空间**。

#### 考核权重与迟交政策（Slide 88）

- **总评构成**：
  - **5 次实验作业**：占 **70%**（每次 $14\% \times 5$）。
  - **期末项目（Final Project，3–4 人组队）**：占 **30%**，包含开题报告 Proposal（5%）与展示 + 最终报告（25%）。
  - **附加分**：课程问卷奖励（Class Survey Bonus）。
- **迟交规则（严格执行，无例外）**：
  - 所有作业均在截止日美东时间（ET）**23:59** 在线提交。
  - 全学期共享 **6 天免扣分迟交额度**，按自然日计（每过当日 23:59 ET 计为新的 1 天）。
  - 超出 6 天额度后，每迟交 1 天扣除 **50%** 分数；超出额度满 **2 天** 后该次作业计 **0 分**。

#### 往届优秀期末项目展示（Slide 90）

课程期末项目鼓励结合真实硬件与前沿算法产出高水平系统与论文级成果，往届代表作包括：

- **$\alpha\iota\rho$: AI-Row**（Emelie, Sol, Veronica）：首个面向健全与残奥赛艇运动员的实时移动端机器学习分析系统（应用于 2022 年世界赛艇锦标赛第五名团队）。
- **SmoothQuant**：面向百亿至千亿级大语言模型的精准高效 W8A8 训练后量化方法（将激活异常值的量化难度数学等价迁移至权重，后成为工业界与学术界基石工作）。
- **面向高效关键词唤醒的知识蒸馏与量化**（Arman Dave, Julian Hamelberg）。
- **基于多阶段编译与元编程优化 TinyEngine 算子内核与实验性内核生成**（Anne Ouyang, Pranav Krishna）。
- **NoiseOut**（William Zhao, Mark Jabbour, Ian Lee）：手机端实时语音降噪增强系统。

![Lecture 1 Slide 90：往届 MIT 6.5940 优秀期末项目成果展板，涵盖实时移动端赛艇姿态分析 AI-Row、大语言模型 W8A8 量化里程碑 SmoothQuant、高效关键词唤醒蒸馏量化、TinyEngine 元编程内核优化及手机端实时语音增强 NoiseOut](/assets/images/lec01_s90.png)

### 7.3 本讲核心收获（Takeaways，Slide 91）

修完本课程后，学生将具备以下五项核心能力：

1. **掌握深度学习计算的关键效率指标**（MACs、参数量、内存占用、带宽利用率、吞吐与延迟等）。
2. **熟悉如何在资源受限平台上加速神经网络的推理与训练**。
3. **深刻理解不同效率优化技术之间的权衡取舍（Tradeoffs）**。
4. **紧跟高效 AI 领域的最新前沿研究趋势与工业界最佳实践**。
5. **获得端到端压缩并实现大语言模型、将其部署至个人笔记本电脑运行的动手实战经验**。
