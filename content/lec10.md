本讲是 MIT 6.5940（TinyML and Efficient AI Computing）第 10 讲，由 Song Han 教授主讲，系统介绍微型机器学习（TinyML）的核心概念、微控制器（MCU）上的极致资源挑战、面向超低内存约束的 **MCUNet** 与 **MCUNetV2** 软硬件协同设计框架，以及 TinyML 在视觉、音频和时序异常检测中的典型应用。

本讲大纲包含四个部分：
1. 什么是 TinyML？
2. 理解 TinyML 面临的核心挑战
3. 微型神经网络设计（MCUNet 与 MCUNetV2）
4. TinyML 典型应用：微型视觉、微型音频与微型时序/异常检测

---

## 一、什么是 TinyML？

### 1.1 当今 AI 模型规模过于庞大

近年来，深度学习与大语言模型参数规模呈指数级膨胀，远超单卡 GPU/TPU 显存的增长速度。我们需要全新的算法与硬件设计，以迈向**微型机器学习（TinyML）**与**绿色人工智能（Green AI）**——实现**低能耗（Low Energy）、低延迟（Low Latency）、低成本（Low Cost）与更强的隐私保护（Better Privacy）**。

下表汇总了课程幻灯片（Slide 4）展示的 2017–2026 年代表性大模型参数规模与同期 GPU/TPU 显存容量演进趋势（参考文献：[1] OpenAI GPT-3 Technical Overview, Lambda Labs；[2] *The Economist* "Showdown", 2016）：

| 维度 | 代表性模型 / 硬件（按时间线 2017–2026 演进） |
| :--- | :--- |
| **模型参数量（Model Size）** | Transformer (0.05B) $\to$ GPT (0.11B) $\to$ BERT (0.34B) $\to$ GPT-2 (1.5B) $\to$ MegatronLM (8.3B) $\to$ GPT-3 (175B) $\to$ MT-NLG (530B) $\to$ GPT-MoE-1.8T (1800B) $\to$ Grok-3 (2700B) |
| **加速器显存（GPU/TPU Memory）** | P100 (16 GB) $\to$ V100 (32 GB) / TPUv3 (32 GB) $\to$ A100 (40 GB / 80 GB) $\to$ TPUv5p (96 GB) $\to$ B200 (192 GB) / TPUv7 (192 GB) $\to$ R200 (288 GB) |

### 1.2 深度学习向“微型化”演进：Cloud $\to$ Mobile $\to$ Tiny

深度学习的部署形态正沿着三个层级不断向端侧下沉（Slides 5–8）：

1. **云端 AI（Cloud AI）**：运行在数据中心的 GPU/TPU 上，终端采集的数据必须上传至云端完成推理后再回传预测结果，带来通信带宽、延迟与隐私隐患。
2. **移动端 AI（Mobile AI）**：运行在智能手机等移动终端芯片上。
3. **微型 AI（Tiny AI）**：直接将深度学习压缩部署到无处不在的**物联网设备与微控制器（IoT / Microcontrollers）**上。

将深度学习装入 IoT 微控制器具有四大核心价值（Slides 9–12）：
- **无处不在（Ubiquitous）**：全球部署着数百亿台基于微控制器的 IoT 设备（2012–2018 年出货量规模在 200 亿至 400 亿颗量级）。
- **极致低成本（Low-cost）**：单颗微控制器售价仅为 **0.1–10 美元**，让低收入群体也能负担并受益，真正推动 AI 民主化（Democratize AI）。
- **超低功耗（Low-power）**：工作功耗处于**毫瓦（mW）级**，契合绿色 AI 理念，大幅降低碳排放。
- **应用场景极为广泛**：覆盖个性化医疗健康（Personalized Healthcare）、智能制造（Smart Manufacturing）、精准农业（Precision Agriculture）、智能家居（Smart Home）等众多领域。

### 1.3 TinyML 的核心挑战：极致内存限制

TinyML 与云端 AI、移动端 AI 最大的本质区别在于**内存与存储容量小了数个数量级**，根本无法直接容纳常规深度神经网络（Slides 13–17）：

| 部署层级 | 硬件平台 | 运行内存（Memory） | 存储容量（Storage） | 相对移动端的容量差距 |
| :--- | :--- | :--- | :--- | :--- |
| **Cloud AI** | GPU / TPU | $\sim 32\text{ GB}$（及更高） | $\sim\text{TB / PB}$ | — |
| **Mobile AI** | 智能手机 | $4\text{ GB}$ | $256\text{ GB}$ | 基准 |
| **Tiny AI** | 微控制器（MCU） | **$320\text{ KB}$** | **$1\text{ MB}$** | 内存缩小约 **13,000$\times$**；存储缩小约 **100,000$\times$** |

因此，要让 DNN 适配 TinyML，**必须同时压缩权重（Weights）与激活值（Activations）**。

![Lecture 10 Slide 17：移动端 AI 与微型 AI（MCU）的硬件约束对比](/assets/images/lec10_s17.png)
*图 1（Slide 17）：移动端 AI 与 TinyML 的约束差异。智能手机端推理主要受限于延迟约束（Latency Constraint）和能耗约束（Energy Constraint）；而微控制器端除了延迟与能耗外，还面临极其严苛的**内存约束（Memory Constraint）**，这是 TinyML 区别于移动端 AI 的根本特征。*

---

## 二、理解 TinyML 的硬件与内存挑战

### 2.1 在微控制器上运行 CNN 的内存映射

在微控制器上执行卷积运算（$\text{input activation} * \text{kernel} = \text{output activation}$）时，不同张量驻留在不同的片上物理介质中（Slides 19–21）：
- **SRAM（片上静态随机存取存储器，Memory）**：存放**输入激活值（Input Activation）**与**输出激活值（Output Activation）**。
- **Flash（片上闪存，Storage；对比常规系统的 DRAM/Flash）**：存放**卷积核权重（Kernel / Weights）**。

两款典型商用微控制器的片上资源规格如下：
- **Arduino Nano 33 BLE Sense**：SRAM 为 **256 KB**，Flash 为 **1 MB**。
- **STM32 F746ZG**：SRAM 为 **320 KB**，Flash 为 **1 MB**。

![Lecture 10 Slide 21：CNN 张量在微控制器 SRAM 与 Flash 中的映射关系及典型 MCU 规格](/assets/images/lec10_s21.png)
*图 2（Slide 21）：CNN 算子在 MCU 上的存储映射。输入与输出激活特征图必须驻留在高速但容量极小的 SRAM 中，而卷积核权重静态存放在只读的 Flash 存储器中；右侧列出了 Arduino Nano 33 BLE Sense（256 KB SRAM / 1 MB Flash）和 STM32 F746ZG（320 KB SRAM / 1 MB Flash）两款基准硬件的规格。*

### 2.2 简化的内存占用估算方法

在不计入临时缓冲（Temporary Buffers，如 im2col 缓存）及二进制可执行代码体积（Binary Code Size）的前提下，MCU 内存占用可采用如下简化估算方法（Slides 22–23）：

- **Flash 占用（Flash Usage）**：
  $$\text{Flash Usage} = \text{Model Size}$$
  属于**静态占用**，整个模型的所有权重必须完整驻留在 Flash 中。
- **SRAM 占用（SRAM Usage）**：
  $$\text{SRAM Usage}_l = \text{Input Activation}_l + \text{Output Activation}_l$$
  属于**动态占用**，每一层各不相同，决定部署成败的是全网的**峰值 SRAM（Peak SRAM）**：
  $$\text{Peak SRAM} = \max_{l} \left( \text{Input Activation}_l + \text{Output Activation}_l \right)$$
  （注：权重通常不计入主 SRAM 占用，因为可以按需从 Flash 中分块部分读取。）

### 2.3 现有云端/移动端 CNN 为何无法装入 MCU？

基于上述模型对主流 CNN 的峰值 SRAM 与参数量进行评估，可以发现现有网络严重超出 MCU 预算（Slides 24–26）：

1. **相对 320 KB SRAM 约束的峰值内存超标倍数（Slide 24）**：
   - **ResNet-50（FP32）**：峰值 SRAM 约为 320 KB 限制的 **22$\times$**（约 7,000 KB）。
   - **MobileNetV2（FP32）**：峰值 SRAM 约为 320 KB 限制的 **23$\times$**（超过 7,300 KB）。
   - **MobileNetV2（INT8 量化）**：即便经过 8-bit 量化压缩，峰值 SRAM 仍约为 320 KB 限制的 **5$\times$**（约 1,600 KB），依然完全无法运行。

2. **不仅要压缩模型参数量，更必须压缩峰值激活值（Slides 25–26）**：
   在 ImageNet Top-1 准确率均达到约 **70%**（按 INT8 计算）的条件下对比三类模型：
   - **MobileNetV2-0.75 vs. ResNet-18**：MobileNetV2 将模型参数量（Param）缩小了 **4.6$\times$**，但峰值激活量（Peak Activation）反而比 ResNet-18 **增大了 1.8$\times$**。这表明 MobileNetV2 只优化了模型体积，并未缩小峰值激活内存。
   - **MCUNet vs. ResNet-18 / MobileNetV2-0.75**：MCUNet 在将参数量相对 ResNet-18 缩小 **6.1$\times$** 的同时，将峰值激活量相对 MobileNetV2-0.75 缩小了 **3.4$\times$**，真正实现了权重与激活值的双重压缩。

---

## 三、微型神经网络设计：MCUNet 与 MCUNetV2

### 3.1 MCUNet：系统-算法协同设计（System-Algorithm Co-design）

在高效深度学习领域，传统的优化范式往往将网络架构搜索与底层推理库割裂（Slides 28–34，参考：*MCUNet: Tiny Deep Learning on IoT Devices*, Lin et al., NeurIPS 2019/2020）：

- **范式 (a)：在固定推理库上搜索神经网络架构**（如 ProxylessNAS [Cai et al., ICLR 2019]、MnasNet [Tan et al., CVPR 2019]）——推理库固定不变，仅通过 NAS 调整网络模型。
- **范式 (b)：针对固定神经网络调优深度学习编译器/算子库**（如 TVM [Chen et al., OSDI 2018]）——网络结构固定，仅优化底层库。
- **范式 (c)：MCUNet 系统-算法协同设计**——将高效神经架构搜索 **TinyNAS** 与高效编译器/运行时 **TinyEngine** 纳入统一的协同闭环（`TinyNAS design` $\leftrightarrow$ `TinyEngine compile & exec.` $\leftrightarrow$ `auto-optimize`），同步优化算法架构与系统内存调度效率。

### 3.2 TinyNAS：面向微型内存约束的两阶段 NAS

传统网络架构设计依赖人类专家经验（Manual Architecture Design），而神经架构搜索（NAS）利用机器学习与计算资源实现设计自动化（Slide 35）。然而在 TinyML 场景下，直接应用现有 NAS 面临首要难题：**什么是正确的搜索空间（Search Space）？**（Slides 36–38）

搜索空间本身的质量在很大程度上决定了搜出模型的性能上限：
- **方案 1（失败）**：直接复用精心设计的移动端搜索空间（如 MnasNet 空间）。由于 MCU 与手机存在 **320 KB vs. 4 GB** 的巨大鸿沟，该空间中即便是**最小的子网络也无法装入目标微控制器**。
- **方案 2（TinyNAS）**：针对目标 IoT 设备智能定制专属搜索空间，然后再在优化后的空间中搜索子网络。

![Lecture 10 Slide 37：直接复用移动端搜索空间无法适配微控制器硬件](/assets/images/lec10_s37.png)
*图 3（Slide 37）：TinyNAS 面临的搜索空间失配问题。由于微控制器内存（320 KB）与智能手机内存（4 GB）存在四个数量级的差距，直接复用 MnasNet 等移动端搜索空间会导致即便是最小子网也无法在 MCU 上运行。*

#### 缩放 MobileNet 类搜索空间与两阶段流程（Slides 39–43）

借鉴 *Once-for-All*（Cai et al., ICLR 2020）的思想，可以通过调节**输入分辨率 $R$** 与**宽度乘子（Width Multiplier）$W$** 来缩放 MobileNet 类搜索空间，每一组 $(R^*, W^*)$ 对应一个子搜索空间：
- 原始空间 $(R=224, W=1.0)$ 适合智能手机；
- 放大后的空间 $(R=260, W=1.4)$ 适合 GPU；
- 针对规格各异的微控制器（如 STM32 F412 / F743 / H746，SRAM 为 256 KB / 320 KB / 512 KB 等），必须自动确定最匹配的 $(R^*, W^*)$。

因此，TinyNAS 提出**两阶段搜索策略（先设计搜索空间，再搜索子网络）**：
1. **阶段一：自动化搜索空间优化（Automated Search Space Optimization）**：根据目标硬件的 Memory/Storage 约束，从完整网络空间中选出最优的**分辨率（Resolution）**与**宽度乘子（Width Multiplier）**，构成优化后的搜索空间。
2. **阶段二：资源受限的模型特化（Resource-Constrained Model Specialization）**：在优化后的搜索空间内，围绕**卷积核大小（Kernel sizes）**、**通道扩展比（Expansion ratios）**与**每阶段块数（#blocks per stage）**进行神经架构搜索。

#### 阶段一详解：基于受约束子网 FLOPs 分布评估设计空间（Slides 44–47）

TinyNAS 提出了一个核心洞察：**在满足硬件内存与存储约束的前提下，子网的 FLOPs 越大 $\to$ 模型容量（Model Capacity）越大 $\to$ 越有可能取得更高的准确率。**

因此，无需训练任何网络，只需在每个候选 $(W, R)$ 搜索空间中随机采样大量子网络，筛选出满足 MCU 约束的子集，并统计它们的 **FLOPs 累积分布函数（CDF, Cumulative Probability）**（Slides 44–45）：

| 候选设计空间（宽度-分辨率） | 代表性 FLOPs 指标（M） | 分布与最终最佳准确率表现 |
| :--- | :---: | :--- |
| `w0.5-r144`（优质设计空间） | **52.0** | 全部满足约束模型 $> 41\text{ M}$ FLOPs；20% 的模型 $> 50.3\text{ M}$ FLOPs（$p=80\%$ 位于 50.3 M）；最终最佳准确率 **78.7%** |
| `w0.4-r144` / `w0.5-r128` | 46.9 | 居中设计空间（如中等曲线最终最佳准确率 **76.4%**） |
| `w0.6-r112` | 41.3 | 中等偏下 |
| `w0.4-r128` | 39.3 | 偏低 |
| `w0.7-r112` / `w0.5-r112` | 38.4 / 38.3 | 偏低 |
| `w0.3-r160` / `w0.4-r112` | 32.5 / 32.4 | 劣质设计空间（全部模型 $> 28\text{ M}$ FLOPs，仅 20% 超过 32.3 M FLOPs，$p=80\%$ 位于 32.3 M；最终最佳准确率仅 **74.2%**） |
| `w0.7-r96` | 31.4 | 劣质设计空间 |

不同 SRAM 与 Flash 组合下，TinyNAS 自动搜出的最优 $(W, R)$ 呈现清晰的硬件适配规律（Slides 46–47）：
- **Flash 增大、SRAM 不变**：选择**更大的通道数（Larger Channel / Width）与更小的分辨率（Smaller Resolution）**。
- **SRAM 增大、Flash 不变**：选择**更大的输入分辨率（Larger Resolution）**。

#### 阶段二详解与 TinyNAS 性能优势（Slides 48–50）

- **权重共享的一步式超网（One-shot NAS through Weight Sharing，Slide 48）**：训练一个包含嵌套子网的超网络（Super Network，小尺寸子网嵌套在大尺寸子网内部），在训练中随机采样并联合微调多个子网络，随后在精确硬件约束下直接演化搜索最优架构。
- **更均衡的内存利用率（Slide 49）**：对比前两个阶段的峰值内存分布，MobileNetV2 的最大单块峰值内存达到平均值的 **2.2$\times$**，存在严重的局部尖峰；而 TinyNAS 搜出的网络各块峰值内存分布更均匀，最大峰值仅为平均值的 **1.6$\times$**，从而能在同等 SRAM 容量下装入容量更大的模型。
- **全面超越手工设计与传统 NAS 模型（Slide 50）**：在 Visual Wake Words（VWW [Chowdhery et al., arXiv 2019]）数据集上对比 MCUNet、MobileNetV2、ProxylessNAS 与 Han et al.：
  - **准确率 vs. 实测延迟**：MCUNet 实现更高准确率的同时，推理速度提升 **2.4$\times$–3.4$\times$**（约 3$\times$ 加速，轻松达到 5–10 FPS 实时率）。
  - **准确率 vs. 峰值内存（256 KB MCU 约束）**：MCUNet 将峰值 SRAM 降低 **3.7$\times$**（约 4$\times$ 缩减），在 256 KB 约束内达到 $>90\%$ 准确率，而对比基线在追求高准确率时普遍触发 OOM（内存溢出）。

---

### 3.3 MCUNetV2：基于分块推理（Patch-based Inference）打破内存瓶颈

*参考论文：MCUNetV2: Memory-Efficient Patch-based Inference for Tiny Deep Learning [Lin et al., NeurIPS 2021]。*

#### CNN 逐层内存分布的高度不均衡性（Slides 51–53）

回顾 SRAM 占用取决于全网动态峰值。观察 MobileNetV2 全部 18 个块（Block 0–17）的逐层 SRAM 占用分布可以发现：
- **初始阶段（前几个 Block）**：由于空间分辨率极高，且倒残差结构做了通道扩展，峰值内存高达 **1372 KB**，远超 256 KB MCU 限制（无法装入）。
- **中后阶段（其余绝大多数 Block）**：经过多次下采样后，内存占用极低（可轻松装入 256 KB 约束），初始阶段的峰值竟比后段高出 **8$\times$**！

因此，只要能削减初始阶段的峰值内存，就能大幅压低整张网络的峰值 SRAM。

#### 关键技术 1：Patch-based Inference（逐块推理）节省内存（Slides 54–58）

以一个实际的 2 层卷积片段（`conv1, s=1` 后接 `conv2, s=2`）为例对比两种调度方式（Slides 54–55）：
- **逐层推理（Per-layer Inference）**：必须将 `conv1` 的完整输入与完整输出特征图同时存放在 SRAM 中，算完 `conv1` 后再计算 `conv2`，导致巨大的中间激活内存峰值。
- **逐块推理（Per-patch Inference）**：仅取输入图像的一小块空间区域（Patch），连续穿过 `conv1` 与 `conv2` 计算出对应的下采样输出块并写入输出缓冲区，随后释放该块的中间激活再处理下一个 Patch。在整个分块阶段结束时，只需要完整保存**最终的输出特征图**（因其空间尺寸已大幅下采样，体积远小于前序各层）。

实测内存削减效果极其显著（Slides 56–58）：
- **MobileNetV2**：峰值内存从逐层推理的 **1372 KB** 直降至逐块推理的 **172 KB**，降低 **8$\times$**，成功落入 256 KB 约束内。
- **在 STM32F746（基线 TinyEngine）上对四种主流模型的实测峰值 SRAM（KB）**：

| 模型配置 | 逐层推理（Per-layer） | 逐块推理（$2\times 2$ Patch） | 逐块推理（$3\times 3$ Patch） | 峰值 SRAM 缩减倍数 |
| :--- | :---: | :---: | :---: | :---: |
| **FBNet-A (`w0.5, r144`)** | 315 KB | 113 KB | 64 KB | **4.9$\times$** |
| **MCUNet (`w0.5, r144`)** | 300 KB | 94 KB | 51 KB | **5.9$\times$** |
| **MbV2-RD (`w0.45, r144`)** | 310 KB | 132 KB | 76 KB | **4.1$\times$** |
| **MbV2 (`w1.0, r144`)** | 234 KB | 85 KB | 56 KB | **4.2$\times$** |

#### 关键技术 2：感受野重分布（Network Redistribution）消除 Halo 重复计算开销（Slides 59–64）

分块推理并非没有代价：以 $2\times 2$ 分块连续穿过 `conv 3×3 s=2` 和 `conv 3×3 s=1` 为例（Slides 59–62），为了保证分块拼接出的输出与逐层推理在数学上完全等价，相邻输出块在反推至输入层时必须包含边界**光晕重叠区（Halo / Spatial Overlapping）**。**随着感受野（Receptive Field）增大，空间重叠区域越来越大，导致显著的重复计算（MACs）开销。**

在 MobileNetV2 上直接施加分块推理，计算量会从 **301 M MACs** 上升至 **330 M MACs**（增加 **+10%** 开销）。

MCUNetV2 提出**网络重分布（Network Redistribution）**策略来消除该开销（Slides 63–64）：
- 压缩初始分块阶段的感受野与卷积核规模，大幅缩小 Halo 重叠区；
- 将减少的模型容量重新分配（Redistribute）到后续无需分块的逐层阶段。
- 结果：总计算量重新回到 **301 M MACs**（额外开销可忽略不计），同时在图像分类、目标检测等任务上保持**同等精度**。

#### 关键技术 3：架构与推理调度的联合自动搜索（Slides 65–72）

MCUNetV2 进一步将**神经网络架构**（层数 `#layers`、通道数 `#channels`、卷积核大小 `kernel size` 等）与**推理调度策略**（分块数量 `#patches`、采用分块推理的层数 `#layers for patch-based` 以及 TinyEngine 中的其他编译旋钮）放入统一的联合自动搜索框架中协同优化。

![Lecture 10 Slide 65：MCUNetV2 神经网络架构与推理调度的联合自动搜索框架](/assets/images/lec10_s65.png)
*图 4（Slide 65）：MCUNetV2 联合自动搜索。左圈代表神经网络架构搜索维度（层数、通道数、卷积核尺寸等），右圈代表推理调度维度（分块网格数 $P\times P$、进入分块推理的层数以及 TinyEngine 编译优化旋钮），两者通过协同搜索闭环共同达成帕累托最优。*

**MCUNetV2 基准测试表现（INT8 量化，Slides 66–67）**：
- **VWW 超低内存测试（90% 准确率下峰值 SRAM）**：MCUNet 需 119 KB，MCUNetV2 仅需 **30 KB**（**4$\times$ 更小**，首次在 32 KB 内存下实现高准确度视觉唤醒）。
- **ImageNet 分类与 Pascal VOC 目标检测对比**：

| 任务与硬件平台 | 基线模型表现 | MCUNet | MCUNetV2 | MCUNetV2 相对 MCUNet 提升 |
| :--- | :--- | :---: | :---: | :---: |
| **ImageNet Top-1**（STM32F412, 256 KB SRAM） | MbV2 0.35x: 49.0% / Proxyless 0.3x: 56.2% | 60.3% | **64.9%** | **+4.6%** |
| **ImageNet Top-1**（STM32F746, 320 KB SRAM） | — | 68.5% | **71.8%** | **+3.3%** |
| **Pascal VOC mAP**（STM32F746, 320 KB SRAM） | MbV2+CMSIS: 31.6% | 51.4% | **68.3%** | **+16.9%** |

**解剖 MCUNetV2 搜出的网络结构（以 VWW 样本架构 `MB{expansion}_{k_size}x{k_size}` 为例，Slides 68–72）**：
1. **分块阶段（Per-patch stage）采用小卷积核**：抑制感受野过快增长，降低空间重叠（Halo）重复计算。
2. **中间阶段采用较小的通道扩展比（Expansion Ratio）**：因为从分块切回逐层推理时，特征图空间尺寸仍偏大，小扩展比用于压低该阶段峰值 SRAM；而在**后段（Later stage）采用大扩展比**，在低空间分辨率下低成本大幅增强模型表达能力。
3. **更大的输入分辨率**：对于 VWW 这类对空间细节敏感的任务，MCUNetV2 突破内存瓶颈支持更高的输入分辨率（突破了 MCUNet 原本受限于 $128\times 128$ 的天花板）。

---

## 四、TinyML 典型应用场景

### 4.1 微型视觉（Tiny Vision）

#### 1. ImageNet 级微型图像分类（Slides 74–75）

借助 MCUNet 等软硬件协同技术，微控制器上的视觉模型从“玩具级应用（Toy Applications）”跃升至真实世界级（Real-life）ImageNet 分类精度。在 **INT4 量化**下，各款商用 STM32 MCU 的 ImageNet Top-1 准确率对比如下（Slide 75）：

| 模型与目标硬件（SRAM / Flash） | ImageNet Top-1 准确率 | 说明 |
| :--- | :---: | :--- |
| MobileNetV2 + CMSIS-NN（基线） | 53.8% | 传统手动架构与通用算子库基线 |
| MCUNet @ STM32F412 (256 KB / 1 MB) | 62.0% | 256 KB 极低内存 |
| MCUNet @ STM32F746 (320 KB / 1 MB) | 63.5% | 主流中端 MCU |
| MCUNet @ STM32F765 (512 KB / 1 MB) | 65.9% | 更大片上 SRAM |
| **MCUNet @ STM32H743 (512 KB / 2 MB)** | **70.7%** | 较基线提升 **+17%**，**首次在商用 MCU 上突破 70% ImageNet 准确率** |

#### 2. 视觉唤醒词（Visual Wake Words, VWW，Slides 76–77）

视觉唤醒词（VWW [Chowdhery et al., arXiv 2019]）是语音唤醒词（如“Hey Siri” / “OK Google”）在视觉领域的对应任务，用于判断画面中是否出现人（`Person` vs. `Not-person`）。
- 它作为常开（Always-on）的极低功耗前端触发器，仅在检测到镜头前有人出现时才唤醒后端开销高得多的重型 ML 流水线（如人脸识别系统），平时后端完全保持休眠（`idle`），从而节省海量系统能耗。

![Lecture 10 Slide 76：视觉唤醒词（VWW）级联激活人脸识别流水线示意图](/assets/images/lec10_s76.png)
*图 5（Slide 76）：视觉唤醒词（VWW）的工作机制。上方展示 (a) ‘Person’ 与 (b) ‘Not-person’ 场景；下方流水线中，轻量级 VWW TinyML 模型持续监测画面，当画面无人时后端人脸识别模型保持休眠（idle），仅当 VWW 检测到人（✓）时才触发后端模型识别出目标身份（“Steve”）。*

#### 3. 微型目标检测（Tiny Object Detection，Slides 78–80）

目标检测需要密集的空间定位预测（Dense Prediction），因此对输入图像分辨率尤为敏感。MCUNetV2 的分块推理打破了早期层内存瓶颈，使 MCU 能够容纳更高的输入分辨率，从而在微控制器上实现了**人脸/口罩检测（Face/Mask Detection）**与**行人检测（Person Detection）**，显著超越既有方法。

#### 4. 微型端侧训练（Tiny On-Device Training，Slide 81）

除了推理之外，甚至可以在微控制器上直接进行端侧学习以适应新任务（*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]），课程在后续章节中对此进行深入展开。

---

### 4.2 微型音频（Tiny Audio）

音频是 TinyML 在日常生活中的重要落地场景，涵盖**音频关键词唤醒（Keyword Spotting, KWS）**、**语音识别（Speech Recognition）**与**主动降噪（Noise Canceling）**等（Slides 82–86，参考：*Convolutional Neural Networks for Small-footprint Keyword Spotting*, Sainath et al., Google Research 2017）。

#### 案例分析：关键词唤醒（Keyword Spotting，Slide 84）

参考 *Hello Edge: Keyword Spotting on Microcontrollers*（Zhang et al., arXiv 2018），关键词唤醒的通用流水线分为三步：
1. **输入分帧（Input Framing）**：将长度为 $L$ 的时域音频信号切分为帧长为 $l$、帧移步长为 $s$ 的重叠音频帧，总帧数为：
   $$T = \frac{L - l}{s} + 1$$
2. **人工特征提取（Human-engineered Features）**：将时域波形转换为一组频域谱系数（Spectral Coefficients，如 MFCC / 梅尔频谱）。
3. **神经网络推理（Neural Network）**：输入频谱特征图，输出各个关键词类别的概率分布。

#### 为什么 CNN 在小足迹关键词唤醒上优于全连接 DNN？（Slide 85）

在同等乘法计算量（Matching Multiplies）下，CNN 架构显著优于传统 DNN，核心原因有两点：
- 语音的时频谱表征在**时间维度与频率维度上都具有强烈的局部相关性**，全连接 DNN 忽略了这种二维局部结构；
- 不同说话人的语速、语调差异会在语音信号中引发**平移变化（Translational Variance）**，DNN 缺乏显式建模平移不变性的机制，而 CNN 通过局部权重共享天然适应此类变化。

进一步地，借助 **MCUNet 的软硬件协同设计与硬件特性刻画（Hardware Characterization）**，可在 Speech Commands 语音指令数据集上大幅提升端侧推理效率（Slide 86）。

---

### 4.3 微型时序与异常检测（Tiny Time Series / Anomaly Detection）

端侧异常检测广泛应用于**视频监控（Video Surveillance）**、**医疗健康监测（Health Care）**、**欺诈与对抗攻击防御（Prevent Fraud / Adversary Attacks）**以及工业质检（参考：MVTec AD 数据集；*Real-world Anomaly Detection in Surveillance Videos*, arXiv:1801.04264，Slides 87–88）。

#### 使用自编码器（Autoencoders）进行异常检测（Slides 89–91）

自编码器是一种以重构自身输入为目标的神经网络（理想情况下输出 $x' = x$）：
- **编码器（Encoder）**：将输入 $x$ 压缩为低维的**编码向量（Code Vector / 潜在表征 $r$）**，提取输入的抽象特征；
- **解码器（Decoder）**：从低维编码向量 $r$ 重构出输出 $x'$。

**工作流程**：
- **训练阶段（Training）**：仅使用正常样本，最小化输入与重构输出之间的**重构误差（Reconstruction Error）**。
- **推理阶段（Inference）**：输入实时采集的数据（Live Data），计算重构误差；若满足判定条件
  $$\text{if } (\text{error} > \text{threshold}) \implies \text{anomaly input}$$
  则告警检测到异常。

**自编码器的三大核心特性（Slide 91）**：
1. **无监督学习（Unsupervised）**：训练过程无需人工标注异常标签（工业场景中异常样本极其稀缺且形态未知）。
2. **数据特异性（Data-specific）**：模型只能有效压缩并重构与训练分布相似的正常数据，面对未见过的异常模式会产生显著偏高的重构误差。
3. **有损压缩（Lossy）**：重构输出 $x'$ 不会与输入 $x$ 完全一致。

#### 实战案例：风扇异常检测（Fan Anomaly Detection，Slide 92）

在 **Arduino Nano 33 BLE Sense** 上实时监测风扇运行异常：
- **常用异常检测方法**：K-means 聚类、自编码器（Autoencoders）、高斯混合模型（GMMs）。
- **典型硬件约束**：
  - **SRAM**：256 KB
  - **Flash**：1 MB
  - **CPU**：ARM Cortex-M4 @ 64 MHz

---

## 五、本讲总结（Slide 93）

本讲系统梳理了 TinyML 与 MCUNet 的完整技术脉络：
1. **什么是 TinyML**：面向数十亿颗低成本、毫瓦级功耗 MCU 的端侧深度学习范式；
2. **TinyML 的核心挑战**：相比移动端缩小上万倍的 SRAM（256–320 KB）与 Flash（1 MB）限制，要求同时压缩模型权重与峰值激活；
3. **微型神经网络设计**：MCUNet 通过 TinyNAS（两阶段搜索空间优化 + 权重共享超网）与 TinyEngine 的软硬件协同设计打破内存与算力瓶颈；MCUNetV2 通过分块推理（Patch-based Inference）、感受野重分布与架构-调度联合搜索将峰值 SRAM 再降 4–8$\times$；
4. **日常生活中的应用**：覆盖微型视觉（ImageNet 分类、VWW、目标检测、端侧训练）、微型音频（关键词唤醒 KWS）以及微型时序与异常检测（自编码器风扇监测）。
