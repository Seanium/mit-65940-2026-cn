本讲为 MIT 6.5940（TinyML and Efficient AI Computing）第 7 讲 **神经架构搜索（Neural Architecture Search, NAS）第一部分**。在前序课程讨论了剪枝与量化等“给定拓扑结构上的模型压缩”之后，本讲从神经网络底层原语算子与经典高效模块出发，系统剖析人工设计的瓶颈，并全面展开神经架构搜索（NAS）的核心范式：搜索空间（Cell 级与 Network 级）、面向 TinyML 内存约束的搜索空间设计，以及五大主流搜索策略（网格搜索、随机搜索、强化学习、梯度下降/可微搜索与进化搜索）。

---

## 1. 课程导言：效率与精度的权衡及 NAS 全景

深度学习部署始终面临**效率（Efficiency）**与**精度（Accuracy）**之间的核心权衡。模型效率由三大硬件指标共同刻画：
- **存储开销（Storage）**：权重参数与中间激活所占用的 Flash / DRAM / SRAM 容量；
- **推理延迟（Latency）**：端到端前向推理耗时；
- **能耗（Energy）**：完成单次推理所消耗的焦耳数（尤其受限于访存能耗）。

本讲及下一讲围绕**神经架构搜索（NAS）**展开，整体课程路线图如下：

1. **基础原语算子（Primitive Operations）**（本讲）
2. **经典基础模块（Classic Building Blocks）**（本讲）
3. **神经架构搜索导论（Introduction to NAS）**（本讲）
   - 什么是 NAS？
   - 搜索空间（Search Space）
   - 搜索空间设计（Design the Search Space）
   - 搜索策略（Search Strategy）
4. **高效与硬件感知 NAS（Efficient and Hardware-aware NAS）**（第 8 讲）
   - 性能评估策略（Performance Estimation Strategy）
   - 硬件感知 NAS（Hardware-aware NAS）
   - 零样本 NAS（Zero-shot NAS）
   - 神经架构-硬件协同搜索（Neural-hardware Architecture Co-search）
5. **NAS 跨领域应用（NAS Applications）**（第 8 讲）：NLP、GAN、点云（Point Cloud）、姿态估计（Pose）。

---

## 2. 基础原语算子回顾（Primitive Operations）

在分析复杂模块与设计 NAS 搜索空间之前，需要统一各基础算子的张量形状与乘加运算量（MACs）记号（以下 MACs 计算均取批次大小 $n=1$ 且忽略偏置项 bias）。

### 2.1 符号约定

| 符号 | 含义 | 符号 | 含义 |
| :--- | :--- | :--- | :--- |
| $n$ | 批次大小（Batch Size） | $w_i, w_o$ | 输入/输出特征图宽度（Input/Output Width） |
| $c_i$ | 输入通道数（Input Channels） | $k_h, k_w$ | 卷积核高度/宽度（Kernel Height/Width） |
| $c_o$ | 输出通道数（Output Channels） | $g$ | 分组卷积的组数（Groups） |
| $h_i, h_o$ | 输入/输出特征图高度（Input/Output Height） | $s, p$ | 步长（Stride）与填充（Padding） |

对于步长为 $s$、填充为 $p$ 的卷积操作，输出特征图空间尺寸满足：

$$h_o = \left\lfloor \frac{h_i + 2p - k_h}{s} \right\rfloor + 1, \quad w_o = \left\lfloor \frac{w_i + 2p - k_w}{s} \right\rfloor + 1$$

### 2.2 全连接层 / 线性层（Fully-Connected / Linear Layer）

多层感知机（MLP）的核心算子是全连接/线性层，等价于矩阵乘法 $Y = X W^T + b$：
- **输入特征**：$X \in \mathbb{R}^{n \times c_i}$
- **输出特征**：$Y \in \mathbb{R}^{n \times c_o}$
- **权重**：$W \in \mathbb{R}^{c_o \times c_i}$
- **偏置**：$b \in \mathbb{R}^{c_o}$
- **MACs（$n=1$）**：$c_o \cdot c_i$

### 2.3 标准卷积层（Convolution Layer）

卷积同时在**通道维度（Channel Dimension）**与**空间维度（Spatial Dimension）**上执行局部加权求和：
- **1D 卷积**：输入 $(n, c_i, w_i)$，输出 $(n, c_o, w_o)$，权重 $(c_o, c_i, k_w)$，偏置 $(c_o,)$；
- **2D 卷积**：输入 $(n, c_i, h_i, w_i)$，输出 $(n, c_o, h_o, w_o)$，权重 $(c_o, c_i, k_h, k_w)$，偏置 $(c_o,)$；
- **MACs（2D 卷积，$n=1$）**：$c_o \cdot c_i \cdot k_h \cdot k_w \cdot h_o \cdot w_o$。

### 2.4 分组卷积层（Grouped Convolution Layer）

分组卷积将输入通道与输出通道沿通道维均匀划分为 $g$ 组（例如 $g=2$ 相对于标准卷积 $g=1$），每组内部独立执行卷积，从而将参数量与计算量同时缩减为原来的 $1/g$：
- **输入特征**：$X : (n, c_i, h_i, w_i)$
- **输出特征**：$Y : (n, c_o, h_o, w_o)$
- **权重**：$W : (g \cdot c_o/g,\, c_i/g,\, k_h,\, k_w)$，即 $(c_o, c_i/g, k_h, k_w)$
- **偏置**：$b : (c_o,)$
- **MACs（$n=1$）**：$c_o \cdot c_i \cdot k_h \cdot k_w \cdot h_o \cdot w_o / g$

### 2.5 深度卷积层（Depthwise Convolution Layer）

深度卷积是分组卷积的极端特例，其分组数等于输入和输出通道数（$g = c_i = c_o = c$），每个通道仅使用一个独立的二维空间滤波器：
- **输入特征**：$X : (n, c, h_i, w_i)$
- **输出特征**：$Y : (n, c, h_o, w_o)$
- **权重**：$W : (c, k_h, k_w)$（等价于 $(c, 1, k_h, k_w)$）
- **偏置**：$b : (c,)$
- **MACs（$n=1$）**：$c_o \cdot k_h \cdot k_w \cdot h_o \cdot w_o$

### 2.6 $1 \times 1$ 卷积层（Pointwise Convolution Layer）

令空间核尺寸 $k_h = k_w = 1$ 即得逐点 $1\times 1$ 卷积，它不混合空间邻域，仅在每个空间像素位置上执行跨通道线性投影：
- **MACs（$n=1$）**：$c_o \cdot c_i \cdot h_o \cdot w_o$

### 2.7 基础原语算子 MACs 总结

| 算子类型（Layer） | 单样本乘加运算量 MACs（$n=1$，忽略偏置） |
| :--- | :--- |
| 线性层（Linear Layer） | $c_o \cdot c_i$ |
| 标准卷积（Convolution） | $c_o \cdot c_i \cdot k_h \cdot k_w \cdot h_o \cdot w_o$ |
| 分组卷积（Grouped Convolution） | $c_o \cdot c_i \cdot k_h \cdot k_w \cdot h_o \cdot w_o / g$ |
| 深度卷积（Depthwise Convolution） | $c_o \cdot k_h \cdot k_w \cdot h_o \cdot w_o$ |
| $1\times 1$ 卷积（$1\times 1$ Convolution） | $c_o \cdot c_i \cdot h_o \cdot w_o$ |

---

## 3. 经典神经网络基础模块（Classic Building Blocks）

现代高效神经网络架构均由上述原语算子组合而成。本节回顾五类奠基性高效模块及其计算/参数/访存特征。

### 3.1 ResNet-50：瓶颈模块（Bottleneck Block）

ResNet-50 [He et al., CVPR 2016] 在深层高通道阶段采用“先降维、再空间卷积、后升维”的三明治结构：
1. **降维**：通过 $1\times 1$ 卷积将通道数压缩 $4\times$（如 $2048 \to 512$）；
2. **空间特征提取**：将压缩后的特征图送入 $3\times 3$ 卷积（$512 \to 512$）；
3. **升维**：再通过 $1\times 1$ 卷积将通道数恢复至 $2048$（$512 \to 2048$）。

以输入/输出通道均为 $2048$、瓶颈通道为 $512$、空间尺寸 $H\times W$ 为例，对比瓶颈块与单层 $3\times 3$ 标准卷积的 MACs 与参数量：

- **瓶颈块 MACs**：
  - 第一个 $1\times 1$ 卷积：$2048 \times 512 \times H \times W \times 1 = 512 \times 512 \times H \times W \times 4$
  - 中间 $3\times 3$ 卷积：$512 \times 512 \times H \times W \times 9$
  - 最后一个 $1\times 1$ 卷积：$2048 \times 512 \times H \times W \times 1 = 512 \times 512 \times H \times W \times 4$
  - **总计**：$512 \times 512 \times H \times W \times (4 + 9 + 4) = 512 \times 512 \times H \times W \times 17$
- **直接 $3\times 3$ 卷积（$2048 \to 2048$）MACs**：
  $$2048 \times 2048 \times H \times W \times 9 = 512 \times 512 \times H \times W \times 144$$
- **计算量缩减**：$144 / 17 \approx \mathbf{8.5\times}$。

同理，去除空间因子 $H\times W$ 即得参数量对比：
- **瓶颈块参数量**：$2048\times 512\times 1 + 512\times 512\times 9 + 2048\times 512\times 1 = 512 \times 512 \times 17$
- **直接 $3\times 3$ 卷积参数量**：$2048 \times 2048 \times 9 = 512 \times 512 \times 144$
- **参数量缩减**：同样达到 $\mathbf{8.5\times}$。

### 3.2 ResNeXt：分组卷积与多路径等价性

ResNeXt [Xie et al., CVPR 2017] 将 ResNet 瓶颈块中间的 $3\times 3$ 标准卷积替换为 **$3\times 3$ 分组卷积（Grouped Convolution）**。从拓扑结构上看，分组卷积在数学上严格等价于具有相同拓扑分支的**多路径聚合模块（Multi-path Block）**，引入了除深度与宽度之外的新维度——基数（Cardinality，即分组数）。

### 3.3 MobileNet：深度可分离卷积模块（Depthwise-Separable Block）

MobileNetV1 [Howard et al., arXiv 2017] 将标准卷积彻底解耦为两步：
1. **深度卷积（Depthwise Convolution）**：作为分组卷积的极限情形（分组数等于输入通道数），专门负责在每个通道内部捕获**空间信息**；
2. **$1\times 1$ 逐点卷积（Pointwise Convolution）**：负责在**不同通道之间融合与交换信息**。

### 3.4 MobileNetV2：倒残差瓶颈模块（Inverted Bottleneck Block）

MobileNetV2 [Sandler et al., CVPR 2018] 针对深度卷积提出了“先升维、再深度卷积、后降维”的倒瓶颈设计：
- **设计动机**：深度卷积单层容量远低于标准卷积；
- **通道扩张**：先通过 $1\times 1$ 卷积将输入通道 $N$ 扩张 $6\times$ 至 $6N$，再进行 $3\times 3$ 深度卷积以提升表征能力，最后通过 $1\times 1$ 卷积投影回 $N$；
- **计算成本可控**：由于深度卷积的代价仅随通道数**线性增长**（而非标准卷积的平方增长），扩张通道后的计算开销仍然可接受。

以输入输出通道 $N = 160$、扩张后通道 $6N = 960$ 为例：
- **MACs 计算**：
  - 扩张 $1\times 1$ 卷积：$160 \times 960 \times H \times W \times 1$
  - 中间 $3\times 3$ 深度卷积：$960 \times H \times W \times 9$
  - 压缩 $1\times 1$ 卷积：$160 \times 960 \times H \times W \times 1$
  - **总计**：$960 \times H \times W \times (160 + 9 + 160) = 960 \times H \times W \times 329$
- **参数量计算**：
  $$160 \times 960 \times 1 + 960 \times 9 + 160 \times 960 \times 1 = 960 \times 329$$

**关键内存缺陷**：尽管倒瓶颈模块显著减少了参数量与 MACs，但它在**推理和训练中都不是内存高效的（Not Memory-Efficient）**：

| 场景与配置 | 基准模型 | 对比模型（倒瓶颈） | 参数量对比 | 激活内存对比 |
| :--- | :--- | :--- | :--- | :--- |
| **训练阶段**（FP32，Batch Size = 16） | ResNet-50（Params: 102 MB，Act: 626 MB） | MobileNetV2-1.4×（Params: 24 MB，Act: 707 MB） | 参数量缩小 **$4.3\times$** | 激活内存反而增大 **$1.1\times$** |
| **推理阶段**（INT8，Batch Size = 1） | ResNet-18 | MobileNetV2-0.75 | 参数量缩小 **$4.6\times$** | 峰值激活内存反而增大 **$1.8\times$** |

原因在于 $6\times$ 的高维通道扩张会在深度卷积前后产生庞大的高分辨率中间激活张量，直接推高了内存峰值。

### 3.5 ShuffleNet：$1\times 1$ 分组卷积与通道混洗（Channel Shuffle）

观察 MobileNetV2 的算力分布可见，绝大部分 MACs 集中在两层 $1\times 1$ 卷积上。ShuffleNet [Zhang et al., CVPR 2018] 进一步提出：
- 将 $1\times 1$ 标准卷积替换为 **$1\times 1$ 分组卷积**以进一步降低计算开销；
- 为解决分组卷积导致的组间信息隔离问题，引入零参数、极低开销的**通道混洗（Channel Shuffle）**操作，实现跨组通道信息交互。

### 3.6 Transformer：多头自注意力机制（Multi-Head Self-Attention, MHSA）

Transformer [Vaswani et al., NeurIPS 2017] 的核心模块为多头自注意力（MHSA），其执行流程包含四步：
1. 使用 $h$ 组不同的可学习线性投影矩阵 $W_i^Q, W_i^K, W_i^V$ 分别投影 $Q, K, V$；
2. 对这 $h$ 组投影后的 $(QW_i^Q, KW_i^K, VW_i^V)$ 并行执行**缩放点积注意力（Scaled Dot-Product Attention）**：
   $$\text{head}_i = \text{Attention}(Q W_i^Q,\, K W_i^K,\, V W_i^V) = \text{softmax}\!\left(\frac{(Q W_i^Q)(K W_i^K)^T}{\sqrt{d_k}}\right) V W_i^V$$
3. 将各注意力头的输出沿通道维拼接（Concatenate）；
4. 再次通过输出线性投影矩阵 $W^O$ 得到最终输出。

![Lecture 7 Slide 35：Transformer 多头自注意力（MHSA）四步计算流程、单头投影公式与示例句注意力权重热力图](/assets/images/lec07_s35.png)

---

## 4. 神经架构搜索导论与搜索空间（NAS & Search Space）

### 4.1 从手工设计到自动化设计

神经网络的架构设计空间涵盖**通道数（# channels）**、**层数（# layers）**、**卷积核尺寸（# kernel）**、**输入分辨率（resolution）**与**拓扑连接方式（connectivity）**等高维组合，空间极其庞大，单纯依靠人工试错（Manual Design）已无法扩展。

在 ImageNet 精度-效率权衡图（横轴 MACs 0–9 B，纵轴 Top-1 精度 69%–81%，气泡面积代表参数量 2M–64M）中：
- **手工设计网络（Handcrafted）** [Deng et al., IEEE 2020]：涵盖 MBNetV2、ShuffleNet、IGCV3-D、MobileNetV1、InceptionV2/V3、DenseNet-121/169/264、ResNet-50/101、ResNeXt-50/101、DPN-92 与 Xception；
- **AutoML / NAS 自动搜索网络** [Cai et al., ICLR 2020]：包括 DARTS、PNASNet、AmoebaNet、MobileNetV3、ProxylessNAS、EfficientNet、NASNet-A 与 Once-for-All，显著将精度-算力帕累托前沿（Pareto Frontier）推向更低 MACs 与更高精度区域。

### 4.2 NAS 的目标与三大核心组件

依据经典综述 [Elskan et al., JMLR 2019]，**NAS 的目标**是在给定的搜索空间中自动发现最优神经网络架构，以最大化所关注的目标函数（如精度、延迟/能耗等效率指标或其联合权衡）。整个 NAS 框架由三大模块构成：
1. **搜索空间（Search Space）**：定义所有候选神经网络架构的集合；
2. **搜索策略（Search Strategy）**：定义如何高效探索搜索空间；
3. **性能评估策略（Performance Estimation Strategy）**：定义如何快速、准确地评估候选架构的性能（将在第 8 讲详述）。

### 4.3 搜索空间分类：单元级（Cell-level）与网络级（Network-level）

#### （1）单元级搜索空间（Cell-level Search Space）

以 **NASNet** [Zoph et al., CVPR 2018] 为代表，单元级搜索固定宏观主干骨架（例如：输入图像 $\to$ 步长为 2 的 $3\times 3$ 卷积 $\to$ Reduction Cell $\to$ 堆叠 $N$ 个 Normal Cell $\to$ Reduction Cell $\to$ $N$ 个 Normal Cell $\to$ Reduction Cell $\to$ $N$ 个 Normal Cell $\to$ Softmax），仅搜索两种可复用微观单元的内部拓扑：
- **Normal Cell（常规单元）**：保持特征图空间分辨率不变；
- **Reduction Cell（降采样单元）**：将特征图空间高宽减半（步长为 2）。

![Lecture 7 Slide 44：NASNet 单元级搜索空间——宏观骨架与搜索得到的 Normal Cell 及 Reduction Cell 内部有向无环图结构](/assets/images/lec07_s44.png)

在 NASNet 中，一个 **RNN 控制器（Controller）** 通过循环重复 $B$ 次构建候选 Cell 的每一个内部块，每一步依次通过 Softmax 层做出 5 项决策：
1. 选择第一个输入隐状态（hidden state）；
2. 选择第二个输入隐状态；
3. 为第一个隐状态选择变换算子（如 $3\times 3$ 卷积、池化、恒等映射等）；
4. 为第二个隐状态选择变换算子；
5. 选择融合两个分支结果的方法（如逐元素相加 `add` 或通道拼接 `concat`）。

例如，单步生成的子块可以是：将隐层 A 经 `3x3 conv` 变换、隐层 B 经 `2x2 maxpool` 变换，再通过 `add` 融合生成新的隐层。

**课堂思考题（搜索空间规模估算）**：假设每步有 2 个候选输入隐状态、$M$ 种候选变换算子、$N$ 种隐状态融合方法，且每个单元包含 $B$ 个构建步/层，则 NASNet 单元搜索空间的大小是多少？
- **解答**：单步的组合数为 $2 \times 2 \times M \times M \times N = 4 M^2 N$，重复 $B$ 步后总候选数为：
  $$(2 \times 2 \times M \times M \times N)^B = 4^B M^{2B} N^B$$
- 当取 $M = 5, N = 2, B = 5$ 时，仅单元级设计空间就包含：
  $$(4 \times 25 \times 2)^5 = 200^5 = \mathbf{3.2 \times 10^{11}}$$
  种候选结构！

#### （2）网络级搜索空间（Network-level Search Space）

网络级搜索直接在完整神经网络的宏观维度上展开，允许不同阶段与不同层拥有异构配置。以 **Once-for-All (OFA)** [Cai et al., ICLR 2020]、**ProxylessNAS** [Cai et al., ICLR 2019] 与 **Auto-DeepLab** [Liu et al., CVPR 2019] 为例，主要涵盖五个搜索维度：

1. **深度维度（Depth Dimension，OFA）**：在 ResNet 骨架的 4 个阶段（Stage 1–4）中动态选择瓶颈块（Bottleneck Block）堆叠层数，例如：
   - Stage 1：$\times [1, 2, 3]$
   - Stage 2：$\times [2, 3, 4]$
   - Stage 3：$\times [3, 5, 7, 9]$
   - Stage 4：$\times [1, 2, 3]$
2. **输入分辨率维度（Resolution Dimension，OFA）**：在多档空间分辨率中选择输入尺寸，例如：
   $$[(3,128,128),\; (3,160,160),\; (3,192,192),\; (3,224,224),\; (3,256,256)]$$
3. **宽度维度（Width Dimension，OFA）**：为 Input Stem 与 Stage 1–4 分别设置弹性输出通道数，例如 Stem $[48, 64, 96]$、Stage 1 $[192, 256, 384]$、Stage 2 $[384, 512, 768]$、Stage 3 $[640, 1024, 1600]$、Stage 4 $[1280, 2048, 3200]$。

![Lecture 7 Slide 50：Once-for-All 网络级搜索空间的宽度（通道数）维度示意图，展示各 Stage 弹性通道候选与不同宽度子网结构](/assets/images/lec07_s50.png)

4. **卷积核尺寸维度（Kernel Size Dimension，ProxylessNAS）**：对于基于深度卷积的 MobileNetV2 倒瓶颈模块（如 `MB1`、`MB3`、`MB6`），逐层独立选择深度卷积核大小 $\{3\times 3,\, 5\times 5,\, 7\times 7\}$（同时可搜索扩张倍率）。如图所示，搜出的高效架构往往在不同分辨率阶段自适应搭配 $3\times 3$、$5\times 5$ 与 $7\times 7$ 卷积核（例如在下采样处与深层使用更大感受野的 `MB6 7x7` 或 `MB3 5x5`）。
5. **拓扑连接维度（Topology Connection，Auto-DeepLab）**：面向语义分割等密集预测任务，构建“网络层数 $1 \dots L$ $\times$ 空间下采样倍率 $\{4, 8, 16, 32\}$”的二维层次网格搜索空间（末端接 ASPP 模块）。网格中任意一条沿节点演进的路径即对应一种网络级拓扑架构。该统一表述能够无缝涵盖经典手工分割骨架：
   - （a）**DeepLabv3**（持续下采样至 $16\times$ 后保持恒定分辨率）；
   - （b）**Conv-Deconv / U-Net**（先逐级下采样再对称上采样）；
   - （c）**Stacked Hourglass**（周期性交替下采样与上采样）。

---

## 5. 搜索空间设计（Design the Search Space）

搜索空间本身的质量直接决定了 NAS 的精度上限——**“更好的搜索空间带来更好的最终精度（Better search space, better final accuracy）”**。

### 5.1 面向 TinyML 的搜索空间设计：MCUNet 与 TinyNAS

在 **MCUNet** [Lin et al., NeurIPS 2020] 中，**TinyNAS** 提出了一个两阶段方法：
1. **自动化搜索空间优化（Automated Search Space Optimization）**：针对目标微控制器的严苛资源预算，自动筛选最匹配的搜索空间配置（如分辨率与宽度倍率组合）；
2. **资源受限模型特化（Resource-Constrained Model Specialization）**：在优化后的搜索空间内搜索并特化最终部署子网。

### 5.2 内存是 TinyML 的核心瓶颈

TinyML 与移动端 AI（Mobile AI）存在本质差异：
- **移动端 AI**（如智能手机 iPhone 11，内存约 4 GB DRAM）主要关注**延迟约束（Latency Constraint）**与**能耗约束（Energy Constraint）**；
- **微控制器 TinyML**（如 STM32F746，片上 SRAM 仅数百 KB，而云端 NVIDIA V100 显存达 16 GB 以上）除延迟与能耗外，必须把**内存约束（Memory Constraint）**作为头等硬约束。

![Lecture 7 Slide 55：Mobile AI 与 TinyML 硬件约束对比——微控制器在延迟与能耗之外面临严苛的内存（SRAM/Flash）约束](/assets/images/lec07_s55.png)

### 5.3 基于满足约束模型的 FLOPs 分布筛选搜索空间

直接对几十个候选搜索空间分别训练超网来评估优劣代价过高。TinyNAS 的核心洞察在于**分析满足内存约束的子网的 FLOPs 分布**：
- 在相同严格内存预算下，从每个候选搜索空间随机采样大量子网并剔除超出 SRAM/Flash 上限的模型；
- 统计剩余合法子网的 FLOPs 分布（累积分布函数 CDF）；
- **核心规律**：在满足硬件内存约束的前提下，**更高的 FLOPs $\to$ 更大的模型容量 $\to$ 更有可能获得更高的精度**。因此优先选择合法模型 FLOPs 分布整体最偏右的搜索空间。

**课堂讨论**：对比 **RegNet** [Radosavovic et al., CVPR 2020] 与 **MCUNet（TinyNAS）** [Lin et al., NeurIPS 2020] 两种搜索空间设计方法各自的优缺点：
- RegNet 通过迭代训练采样模型、分析误差经验分布函数（EDF）逐步收窄设计空间，直接由真实精度驱动但需要大量模型训练开销且默认面向通用 FLOPs 区间；
- TinyNAS 通过零训练成本的“内存过滤 + FLOPs 分布分析”快速锁定最优硬件特化空间，效率极高且紧扣 MCU 内存瓶颈，但依赖“高 FLOPs 近似对应高容量/高精度”的代理假设。

---

## 6. 搜索策略（Search Strategy）

搜索策略定义了在搜索空间中寻优的具体算法。本讲系统介绍五类经典搜索策略 [Elskan et al., JMLR 2019]：网格搜索、随机搜索、强化学习、梯度下降与进化搜索。

### 6.1 网格搜索（Grid Search）

网格搜索是传统的超参数优化方法：将整个设计空间表示为各单维度候选集合的**笛卡尔积**（例如分辨率 $\in [1.0\times, 1.1\times, 1.2\times]$，宽度 $\in [1.0\times, 1.1\times, 1.2\times]$），并对每个网格点上的候选网络从头训练以获得真实精度。

下表展示了讲义中宽度与分辨率 $3\times 3$ 网格搜索的示例精度分布（其中高算力右下角组合会超出延迟约束）：

| 宽度（Width） \ 分辨率（Resolution） | $1.0\times$ | $1.1\times$ | $1.2\times$ |
| :--- | :---: | :---: | :---: |
| **$1.0\times$** | 50.0%（满足延迟） | 53.0%（满足延迟） | 54.9%（满足延迟） |
| **$1.1\times$** | 51.0%（满足延迟） | 53.5%（满足延迟） | 55.4%（超出延迟） |
| **$1.2\times$** | 52.0%（满足延迟） | 54.1%（超出延迟） | 56.2%（超出延迟） |

**典型应用：EfficientNet 复合缩放（Compound Scaling）** [Tan and Le, ICML 2019]：
相比仅单一缩放宽度（width scaling）、深度（depth scaling）或分辨率（resolution scaling），EfficientNet 使用统一的复合系数 $\phi$ 联合缩放三个维度：

$$\text{depth}: d = \alpha^\phi, \quad \text{width}: w = \beta^\phi, \quad \text{resolution}: r = \gamma^\phi$$

$$\text{s.t.} \quad \alpha \cdot \beta^2 \cdot \gamma^2 \approx 2, \quad \alpha \ge 1,\; \beta \ge 1,\; \gamma \ge 1$$

具体做法是先固定 $\phi=1$，在满足新模型总 FLOPs 约为基线模型 $2\times$ 的约束下，对 $(\alpha, \beta, \gamma)$ 执行小规模网格搜索；找到最优缩放基数后再固定 $(\alpha, \beta, \gamma)$ 并递增 $\phi$，即可系统性地生成整个 EfficientNet-B1 至 B7 家族。

### 6.2 随机搜索（Random Search）

当不同架构维度对最终精度的敏感度不均衡时（例如某一个维度高度重要，而另一维度影响微弱），网格搜索会在不重要维度上重复评估相同的重要维度取值（9 次网格采样在重要轴上仅覆盖 3 个不同点）；而**随机搜索**的每次采样几乎都落在所有维度的不同取值上（9 次采样覆盖 9 个不同点），因此在高维空间中往往能以相同评估预算找到更优解。

### 6.3 强化学习（Reinforcement Learning）

**RL-based NAS** [Zoph and Le, ICLR 2017] 将神经网络架构设计建模为**序列决策问题（Sequential Decision-Making Problem）**：
- 使用一个 **RNN 控制器** 自回归地生成候选网络各层的超参数与连接配置；
- 训练采样得到的子网并在验证集上测得精度，将其作为奖励信号（Reward）；
- 利用强化学习（策略梯度）更新 RNN 控制器参数，使其以更高概率生成高奖励架构。

### 6.4 梯度下降 / 可微搜索（Gradient Descent / Differentiable NAS）

#### （1）DARTS：可微架构搜索 [Liu et al., ICLR 2019]

为了避免离散采样带来的高昂计算成本，**DARTS** 通过 Softmax 将节点 $i$ 到节点 $j$ 边上的离散算子选择松弛为连续可微的混合算子（Mixed Operation），将节点输出表示为候选算子集合 $\mathcal{O}$ 的加权和：

$$\bar{o}^{(i,j)}(x) = \sum_{o \in \mathcal{O}} \frac{\exp(\alpha_o^{(i,j)})}{\sum_{o' \in \mathcal{O}} \exp(\alpha_{o'}^{(i,j)})}\, o(x)$$

其中 $\alpha_o^{(i,j)}$ 为连续架构参数，可通过标准反向传播与网络权重联合优化。

#### （2）硬件感知可微搜索：ProxylessNAS [Cai et al., ICLR 2019]

基于梯度的搜索同样可以直接纳入硬件延迟约束。在 **ProxylessNAS** 中，引入延迟预测模型 $F(\cdot)$（通常为回归器或硬件查表 Lookup Table），将第 $i$ 个可学习模块（Learnable Block $i$）中各候选算子的期望延迟表示为架构概率权重 $(\alpha, \beta, \sigma, \dots, \zeta)$ 的线性组合：

$$\mathbb{E}[\text{latency}_i] = \alpha \times F(\text{conv\_3x3}) + \beta \times F(\text{conv\_5x5}) + \sigma \times F(\text{identity}) + \dots + \zeta \times F(\text{pool\_3x3})$$

整网期望延迟为各模块期望延迟之和，并作为可微正则惩罚项加入总损失函数：

$$\mathbb{E}[\text{latency}] = \sum_i \mathbb{E}[\text{latency}_i]$$

$$\text{Loss} = \text{Loss}_{\text{CE}} + \lambda_1 \|w\|_2^2 + \lambda_2 \mathbb{E}[\text{latency}]$$

由此，延迟惩罚项能够直接向架构参数反传额外梯度，驱动搜索自动偏向低延迟、高精度的硬件友好算子。

![Lecture 7 Slide 66：ProxylessNAS 硬件感知梯度搜索——可学习模块多分支路径期望延迟建模与联合损失函数](/assets/images/lec07_s66.png)

### 6.5 进化搜索（Evolutionary Search）

进化搜索模拟生物自然选择与遗传演化过程（群体评估 $\to$ 优胜劣汰 $\to$ 变异与交叉 $\to$ 生成新一代），在配合权重共享超网（如 Once-for-All）时尤为高效：

1. **适应度函数（Fitness Function）**（如 **PVNAS** [Liu et al., TPAMI 2021] 与 **OFA**）：
   定义综合精度与效率的适应度函数 $F(\text{accuracy}, \text{efficiency})$。在进化循环中，从 OFA 超网采样候选子网，快速获取其延迟与精度反馈：
   - 例如给定参考点 $t = 10\text{ ms}, a = 80\%$；
   - 若新子网达到 $t = 8\text{ ms}, a = 81\%$（更低延迟、更高精度），则**保留架构（Keep Arch）**进入下一代父本池；
   - 若新子网为 $t = 12\text{ ms}, a = 78\%$（超出延迟预算或适应度低），则淘汰并**重新采样（Re-sample）**。
2. **变异操作（Mutation，OFA）**：
   - **深度变异（Mutation on Depth）**：随机增减某个 Stage 的活跃层数（例如从 Stage 1 深度 3、Stage 2 深度 3 变异为 Stage 1 深度 2、Stage 2 深度 4）；
   - **算子变异（Mutation on Operator）**：保持各阶段深度不变，随机修改若干层的模块配置（例如将原全部为 `MB6 3x3` 的 6 层结构变异为 `MB6 5x5`、`MB6 5x5`、`MB6 3x3`、`MB6 3x3`、`MB6 7x7`、`MB4 5x5`）。
3. **交叉操作（Crossover，OFA）**：
   - 给定两个父代架构（Parent 1 与 Parent 2），对网络的每一层随机从两个父代对应的算子中二选一，组合成子代架构（例如第 1、5 层继承自 Parent 2，第 2、3、4、6 层继承自 Parent 1）。

---

## 7. 本讲总结与参考文献

### 7.1 本讲要点与下讲预告

- **本讲已涵盖**：基础原语算子（MACs 与形状）、经典高效基础模块（ResNet/ResNeXt/MobileNet/ShuffleNet/Transformer）、NAS 搜索空间（Cell 级与 Network 级）、搜索空间设计（TinyNAS 内存约束分析）以及五大 NAS 搜索策略。
- **下一讲（Lecture 08）预告**：NAS 性能评估策略（Performance Estimation Strategy）、硬件感知 NAS（Hardware-aware NAS）、零样本 NAS（Zero-shot NAS）、神经-硬件协同搜索（Neural-hardware Architecture Co-search）以及跨模态 NAS 应用。

### 7.2 参考文献（References）

1. Deep Residual Learning for Image Recognition [He et al., CVPR 2016]
2. ImageNet Classification with Deep Convolutional Neural Networks [Krizhevsky et al., NeurIPS 2012]
3. Very Deep Convolutional Networks for Large-scale Image Recognition [Simonyan et al., ICLR 2015]
4. SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size [Iandola et al., arXiv 2016]
5. Aggregated Residual Transformations for Deep Neural Networks [Xie et al., CVPR 2017]
6. MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications [Howard et al., arXiv 2017]
7. MobileNetV2: Inverted Residuals and Linear Bottlenecks [Sandler et al., CVPR 2018]
8. ShuffleNet: An Extremely Efficient Convolutional Neural Network for Mobile Devices [Zhang et al., CVPR 2018]
9. Neural Architecture Search: A Survey [Elskan et al., JMLR 2019]
10. Learning Transferable Architectures for Scalable Image Recognition [Zoph et al., CVPR 2018]
11. DARTS: Differentiable Architecture Search [Liu et al., ICLR 2019]
12. MnasNet: Platform-Aware Neural Architecture Search for Mobile [Tan et al., CVPR 2019]
13. ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware [Cai et al., ICLR 2019]
14. FBNet: Hardware-Aware Efficient ConvNet Design via Differentiable Neural Architecture Search [Wu et al., CVPR 2019]
15. Designing Network Design Spaces [Radosavovic et al., CVPR 2020]
16. Single Path One-Shot Neural Architecture Search with Uniform Sampling [Guo et al., ECCV 2020]
17. Once-for-All: Train One Network and Specialize it for Efficient Deployment [Cai et al., ICLR 2020]
18. Auto-DeepLab: Hierarchical Neural Architecture Search for Semantic Image Segmentation [Liu et al., CVPR 2019]
19. NAS-FPN: Learning Scalable Feature Pyramid Architecture for Object Detection [Ghaisi et al., CVPR 2019]
20. Exploring Randomly Wired Neural Networks for Image Recognition [Xie et al., ICCV 2019]
21. MCUNet: Tiny Deep Learning on IoT Devices [Lin et al., NeurIPS 2020]
22. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks [Tan and Le, ICML 2019]
23. Neural Architecture Search with Reinforcement Learning [Zoph and Le, ICLR 2017]
24. PVNAS: 3D Neural Architecture Search with Point-Voxel Convolution [Liu et al., TPAMI 2021]
25. Regularized Evolution for Image Classifier Architecture Search [Real et al., AAAI 2019]
