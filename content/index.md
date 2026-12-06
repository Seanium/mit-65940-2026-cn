欢迎来到 **MIT 6.5940（Fall 2026）：TinyML and Efficient AI Computing（微型机器学习与高效人工智能计算）** 中文双版本学习站。本课程由麻省理工学院（MIT）EECS 系副教授、MIT HAN Lab 负责人**韩松（Song Han）教授**主讲，系统讲授跨越**算法压缩、编译与推理引擎、底层硬件架构与大规模分布式集群**的高效 AI 全栈技术体系。

本站基于 2026 秋季最新官方课程资源构建，严格逐讲覆盖全部 **20 节正式讲义（共 1,752 页原版幻灯片，L01–L20）** 与 **Lab 1 官方 GPU 源码实战（`lab1_gpu_basics`）**，完整保留 **100 张原版核心架构与实测图表**，并提供两种互补版本：

- **讲义精译版（当前版本）**：严格遵循每讲幻灯片与实验代码的原始脉络，完整翻译并梳理全部定义、定理、公式、实验表格与源码，零信息丢失，适合系统精读与查阅。
- **[交互精学版](guide/)**：在全量覆盖原课内容的基础上，补充第一性原理数学推导、硬件微架构与显存账本剖析、ASCII 流水线图解、交互式量化/KV Cache 实验室与深度自测题，适合快速建立系统直觉与工程落地能力。

<div class="announce" markdown="1">
**官方课程出处**：[MIT 6.5940 Fall 2026 课程主页（hanlab.mit.edu）](https://hanlab.mit.edu/courses/2026-fall-65940) · 课程门户：[efficientml.ai](https://efficientml.ai)。本站为开源中文学习与系统精研资料，所有讲义版权与实验原始代码归 MIT HAN Lab 及原作者所有。
</div>

---

## 一、课程核心定位与高效 AI 全栈架构

过去十年间，深度神经网络的模型规模与计算需求呈现指数级扩张：参数量从 2017 年原始 Transformer 的 $0.05\text{B}$、GPT-2 的 $1.5\text{B}$、GPT-3 的 $175\text{B}$ 跃升至万亿级 MoE 架构（$1.8\text{T}$–$2.7\text{T}$）；与此同时，单颗云端加速卡的显存容量仅从 NVIDIA P100 的 $16\text{ GB}$、A100 的 $80\text{ GB}$ 增长至 B200 的 $192\text{ GB}$ 与 R200 的 $288\text{ GB}$，而在边缘侧与物联网微控制器（MCU）端，片上 SRAM 甚至只有 $256\text{ KB}$–$320\text{ KB}$、Flash 存储仅 $1\text{ MB}$。

**模型计算/访存需求与硬件供给能力之间的巨大剪刀差**，构成了 MIT 6.5940 的根本命题。课程横跨计算机科学（CS）、电子工程（EE）与人工智能（AI+D），打通「算法设计—系统引擎—硬件硅片」三层协同优化：

![MIT 6.5940 Fall 2026 官方课程总览：面向资源受限端侧设备（Raspberry Pi、STM32 MCU、NVIDIA Jetson、智能手机）与云端大模型基础设施的高效机器学习与系统体系](/assets/images/lec01_s82.png)

高效 AI 系统的完整技术栈可概括为从上至下的三层协同架构，每一层均对应本课程的核心讲次：

```text
+======================================================================================+
|                   Layer 1 · 算法压缩与高效建模（Algorithm Compression）                   |
|--------------------------------------------------------------------------------------|
|  • 模型剪枝与稀疏化：非结构化 / 模式 / N:M (2:4) / 通道剪枝、AMC、彩票假说   [L03, L04]   |
|  • 数值表示与量化：K-Means、线性仿射、PTQ 校准、QAT (STE)、极低比特量化      [L05, L06]   |
|  • 自动化架构设计：硬件感知 NAS、ProxylessNAS、Once-for-All (OFA) 超网      [L07, L08]   |
|  • 知识迁移与紧凑结构：Logit/特征蒸馏、MobileNet 深度可分离卷积             [L09]        |
|  • 领域专用高效算法：SmoothQuant/AWQ、LoRA/QLoRA、StreamingLLM/DuoAttention [L13–L15]   |
|                      EfficientViT 线性注意力、少步扩散、SVDQuant、SANA      [L16–L18]   |
+==========================================||==========================================+
                                           ||  降低 MACs / 参数量 / 激活峰值 / KV 体积
                                           \/
+======================================================================================+
|                 Layer 2 · 编译器、推理引擎与训练运行时（Compiler & Engine）              |
|--------------------------------------------------------------------------------------|
|  • 微控制器编译引擎：TinyNAS 协同搜索、TinyEngine 编译期内存规划与算子融合   [L10, L11]   |
|  • LLM 服务与解码系统：Prefill/Decode 分离剖析、QServe (W4A8KV4)、投机解码  [L12, L13]   |
|  • 后训练与长上下文运行时：梯度/激活重计算、Ring Attention、稀疏 KV 调度     [L14, L15]   |
|  • GPU 算子与执行图优化：PyTorch Profiler、Kernel Fusion、torch.compile、   [Lab 1]      |
|                          CUDA Graphs 消除发射开销、FlashAttention IO 感知               |
|  • 大规模分布式训练引擎：Ring AllReduce、DGC 梯度压缩、ZeRO-1/2/3、         [L19, L20]   |
|                          Megatron TP、GPipe/1F1B 流水线并行、3D/序列并行                |
+==========================================||==========================================+
                                           ||  对齐硬件存储层次、算术强度与通信拓扑
                                           \/
+======================================================================================+
|                   Layer 3 · 硬件微架构与集群互联（Hardware & Cluster）                  |
|--------------------------------------------------------------------------------------|
|  • 算力与带宽建模：MACs / FLOPs、内存访存量、Roofline 屋顶线与拐点分析       [L02, Lab 1] |
|  • 稀疏与低比特硅片支持：CSR/CSC 压缩格式、EIE、NVIDIA 2:4 Sparse TensorCore [L04, L05]   |
|  • 异构部署平台谱系：MCU (256 KB SRAM) -> 移动端/笔记本 -> 云端 GPU/TPU 集群 [L01, L10]   |
|  • 集群互联与拓扑：片上 SRAM <-> HBM3 <-> NVLink/NVSwitch <-> InfiniBand    [L19, L20]   |
+======================================================================================+
```

---

## 二、Fall 2026 完整课程大纲（Syllabus）

本课程包含 **20 讲核心理论与系统课程**及 **Lab 1 官方 GPU 源码实战**，按知识递进划分为三大模块。点击下表中任意讲次链接即可直接进入对应章节的讲义精译版页面。

### 模块 I · 神经网络压缩与高效架构设计（L01–L09）

| 讲次 | 章节标题（点击阅读） | 原版讲义规模 | 核心主题与代表方法 / 系统 |
| :--- | :--- | :--- | :--- |
| **Lec 01** | [Lecture 01：导论——从 TinyML 到高效大语言模型计算](lec01/) | 91 页 | 模型规模与显存剪刀差、云/边/端硬件谱系、深度学习三支柱、课程体系与考核规则 |
| **Lec 02** | [Lecture 02：神经网络基础——MACs、参数量、内存带宽与延迟分析](lec02/) | 86 页 | Conv/Linear/Attention 复杂度计算、算术强度、Roofline 模型、理论 FLOPs 与实测延迟差异 |
| **Lec 03** | [Lecture 03：模型剪枝 I——粒度、重要性准则与结构化/非结构化稀疏](lec03/) | 71 页 | Fine-grained / Pattern / N:M（2:4）/ Vector / Channel 剪枝、幅值/梯度/二阶泰勒准则 |
| **Lec 04** | [Lecture 04：模型剪枝 II——剪枝比例分配、微调与稀疏硬件加速](lec04/) | 119 页 | 敏感度分析、AMC 强化学习自动剪枝、彩票假说（LTH）、CSR/CSC 编码、EIE 与 2:4 Sparse Tensor Core |
| **Lec 05** | [Lecture 05：模型量化 I——数值表示、K-Means 码本与线性仿射量化](lec05/) | 70 页 | FP32/FP16/BF16/FP8/INT8/INT4 数值格式、K-Means 权重共享、对称/非对称量化、Scale 与 Zero-Point |
| **Lec 06** | [Lecture 06：模型量化 II——PTQ 校准、QAT（STE）与极低比特量化](lec06/) | 80 页 | MinMax / 百分位 / KL 散度 / MSE 校准、BatchNorm 折叠、FakeQuant 与直通估计器（STE）、二值/三值与分组量化 |
| **Lec 07** | [Lecture 07：神经架构搜索（NAS）I——搜索空间、搜索策略与评估效率](lec07/) | 75 页 | 单元/网络级搜索空间、RL / 进化 / 可微搜索（DARTS）、Weight Sharing 超网与硬件延迟查表代理模型 |
| **Lec 08** | [Lecture 08：神经架构搜索（NAS）II——ProxylessNAS 与 Once-for-All](lec08/) | 108 页 | 无代理硬件直搜（ProxylessNAS）、渐进式收缩超网（OFA）、一次训练多端特化部署与碳排降低 |
| **Lec 09** | [Lecture 09：知识蒸馏（KD）与紧凑高效神经网络设计](lec09/) | 84 页 | 温度缩放软标签（Logit KD）、特征层/关系/注意力蒸馏、MobileNetV1/V2/V3 深度可分离卷积与倒残差结构 |

### 模块 II · 端侧推理引擎与大语言模型系统（L10–L15）

| 讲次 | 章节标题（点击阅读） | 原版讲义规模 | 核心主题与代表方法 / 系统 |
| :--- | :--- | :--- | :--- |
| **Lec 10** | [Lecture 10：MCUNet——256 KB SRAM 微控制器上的深度学习系统设计](lec10/) | 93 页 | TinyNAS 面向峰值激活内存的协同搜索、Patch-by-Patch 逐块推理（MCUNetV2）、微控制器端侧训练（On-Device Training） |
| **Lec 11** | [Lecture 11：TinyEngine——内存感知编译、代码生成与端侧算子融合](lec11/) | 79 页 | 编译期静态内存规划替代运行时解释器、In-place Depthwise Conv、循环展开与 ARM Cortex-M SIMD 代码生成 |
| **Lec 12** | [Lecture 12：Transformer 与大语言模型（LLM）系统计算特征剖析](lec12/) | 87 页 | 自回归解码计算图、Prefill 算力受限 vs Decode 带宽受限、KV Cache 显存增长、LLM 激活异常值（Outliers）现象 |
| **Lec 13** | [Lecture 13：LLM 高效部署——SmoothQuant、AWQ、QServe 与投机解码](lec13/) | 84 页 | SmoothQuant 平滑激活迁移、AWQ 激活感知权重保护、QServe（W4A8KV4）、TinyChat / vLLM / PagedAttention 与投机解码 |
| **Lec 14** | [Lecture 14：LLM 后训练高效系统——PEFT / LoRA、QLoRA 与对齐优化](lec14/) | 88 页 | SFT / RLHF / DPO / GRPO 后训练流程、LoRA 与 QLoRA 显存账本分析、低比特后训练与高效推理强化学习系统 |
| **Lec 15** | [Lecture 15：长上下文 LLM——StreamingLLM、稀疏注意力与 KV 压缩](lec15/) | 88 页 | Attention Sinks 机制、StreamingLLM 无限流式推理、DuoAttention、Quest 动态稀疏检索与 Ring Attention 序列并行 |

### 模块 III · 视觉/多模态、扩散模型、分布式训练与 GPU 实战（L16–L20 + Lab 1）

| 讲次 | 章节标题（点击阅读） | 原版讲义规模 | 核心主题与代表方法 / 系统 |
| :--- | :--- | :--- | :--- |
| **Lec 16** | [Lecture 16：高效视觉 Transformer（ViT）与多模态模型加速](lec16/) | 110 页 | ViT 二次复杂度瓶颈、Token 剪枝/合并（ToMe）、EfficientViT 线性注意力、VILA / 高分辨率 VLM 视觉编码优化 |
| **Lec 17** | [Lecture 17：高效扩散模型 I——少步采样、蒸馏与稀疏特征复用](lec17/) | 77 页 | DDPM 到 DDIM / DPM-Solver 少步求解、渐进/一致性蒸馏、SIGE 空间稀疏图像编辑与 DiT 架构特征分析 |
| **Lec 18** | [Lecture 18：高效扩散模型 II——SVDQuant、线性 DiT（SANA）与视频生成](lec18/) | 83 页 | SVDQuant 低秩分支吸收离群值（Nunchaku 4-bit 引擎）、SANA 线性注意力高分辨率文生图、视频生成与分布式并行（DistriFusion） |
| **Lec 19** | [Lecture 19：分布式训练 I——数据并行、集合通信与 ZeRO 显存切分](lec19/) | 103 页 | 数据并行（DP/DDP）、Ring AllReduce 带宽最优证明、深度梯度压缩（DGC）、ZeRO-1/2/3 状态切分与大 Batch 缩放 |
| **Lec 20** | [Lecture 20：分布式训练 II——张量并行、流水线并行与 3D/序列并行](lec20/) | 76 页 | Megatron-LM 张量并行（TP）、GPipe 与 1F1B 流水线并行气泡公式、计算通信重叠与万卡集群 3D 并行工程 |
| **Lab 1** | [Lab 1 源码精解：GPU 基础、性能剖析与矩阵/算子高效实现实战](lab1/) | 官方全源码 | GEMM/GEMV MACs 与 I/O 计算、Roofline 绘图、Gemma-3 解码层剖析、PyTorch Profiler / `torch.compile` / CUDA Graphs、FlashAttention |

---

## 三、官方实验体系、先修要求与考核规则

根据 Lecture 1 官方课程说明（Slides 82–90），MIT 6.5940 Fall 2026 的教学安排与实践体系如下：

### 1. 先修课程与目标受众
- **强制先修**：MIT 6.191（Computation Structures，计算机体系结构与计算系统基础）与 MIT 6.390（Intro to Machine Learning，机器学习导论）。
- **关联进阶方向**：涵盖深度学习（6.S898）、深度学习硬件架构（6.5930）、计算机系统结构（6.5900）、软件性能工程（6.1060）及移动感知计算（6.1820）的交叉核心能力。

### 2. 五大编程实验（Labs）与终端项目
本学期共设 **5 个编程实验**（占总评 $70\%$，每个 $14\%$）与 **1 个分组期末项目**（占总评 $30\%$，3–4 人一组，含开题报告 $5\%$ 与最终展示/论文报告 $25\%$）：

| 实践环节 | 主题与核心交付目标 | 对应课程模块 |
| :--- | :--- | :--- |
| **Lab 0** | Getting Started with PyTorch（环境与张量操作预备实验） | 课前预备 |
| **Lab 1** | **GPU Basics（`lab1_gpu_basics`）**：手写 GEMM、Roofline 建模、Gemma-3 解码层 Prefill/Decode 剖析、PyTorch Profiler / `torch.compile` / CUDA Graphs 与 FlashAttention 基准评测（[点击进入源码精解](lab1/)） | L01–L02, L12 |
| **Lab 2** | **Pruning**：实现细粒度/通道剪枝、敏感度扫描与微调精度恢复 | L03–L04 |
| **Lab 3** | **Neural Architecture Search**：构建搜索空间、超网采样与硬件延迟约束下的架构搜索 | L07–L08 |
| **Lab 4** | **Quantization**：实现 K-Means 码本量化、线性仿射 PTQ/QAT 与精度-延迟权衡 | L05–L06 |
| **Lab 5** | **LLM Deployment on Laptop**：将低比特量化大语言模型部署至个人笔记本电脑运行本地对话系统（最低硬件要求：x86 或 Apple Silicon ARM 处理器、8 GB 内存、5 GB 可用磁盘） | L12–L13 |
| **Final Project** | 面向真实场景的端到端高效 AI 系统创新（例如端侧实时姿态/视觉分析、低功耗关键词唤醒、TinyEngine 算子代码生成优化等） | 全课程综合 |

> **迟交政策（Late Policy）**：全学期实验累计提供 6 天免扣分宽限期（按美东时间 23:59 计天）；超出宽限期后每天扣除 $50\%$ 成绩，超出 2 天则计 0 分。

---

## 四、学习建议与阅读导航

1. **先打牢性能分析度量衡**：强烈建议按顺序先读 [Lecture 01](lec01/) 与 [Lecture 02](lec02/)，并立即结合 [Lab 1 源码精解](lab1/) 理解 **MACs / FLOPs、显存 I/O、算术强度（Arithmetic Intensity）与 Roofline 拐点**——这是贯穿后续剪枝、量化、LLM 部署与分布式并行的唯一统一标尺。
2. **善用双版本随时切换**：页面右上角提供「**交互精学版 / 讲义精译版**」一键切换按钮。遇到希望对照原讲义逐页细节或实验表格时，请留在当前**讲义精译版**；需要展开矩阵维度推导、量化误差数学证明或使用交互工具调节参数时，可随时跳转至同章节的 **[交互精学版](guide/)**。
3. **术语与符号约定**：
   - 本站统一区分 **MAC（乘加运算，Multiply-Accumulate）** 与 **FLOP（浮点运算）**，遵循 $1\text{ MAC} = 2\text{ FLOPs}$；
   - 矩阵形状、张量排布、硬件带宽单位（$\text{TB/s}$、$\text{GB/s}$）与比特表示（如 `W4A16` 表示 4-bit 权重 + 16-bit 激活，`W4A8KV4` 表示 4-bit 权重 + 8-bit 激活 + 4-bit KV Cache）均与原版讲义及工业界主流推理框架保持严格一致。

<div class="next-section" markdown="1">
准备出发：从 [Lecture 01：导论——从 TinyML 到高效大语言模型计算](lec01/) 开始第一讲，或前往 [交互精学版总览](guide/) 体验交互式量化实验室与全栈第一性原理导图 →
</div>
