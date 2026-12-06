本讲对应 MIT 6.5940（TinyML and Efficient AI Computing，主讲人：韩松教授 / MIT & NVIDIA）第 02 讲 **Basics of Neural Networks**（原始讲义共 86 页）。课程首先剖析深度学习模型规模与硬件显存容量之间不断扩大的剪刀差，继而系统梳理神经网络核心术语、主流基础算子（全连接、1D/2D 卷积、步幅与填充、分组卷积、深度卷积、池化、归一化、激活函数与 Transformer）及四大经典 CNN 架构（AlexNet、VGG-16、ResNet-50、MobileNetV2），最后建立一套覆盖存储、访存、计算、延迟、吞吐量与能耗的神经网络效率评估指标体系，并衔接 Lab 0（PyTorch 入门与实验练习）。

---

## 1. 背景与课程规划（Slides 1–5）

### 1.1 深度学习规模化与硬件供给剪刀差

近年来，深度学习模型的参数规模与计算需求呈指数级增长，而硬件算力与显存容量的增长速率明显落后：

- **摩尔定律（Moore's Law）**：硬件能力约每 2 年增长 $2\times$；
- **深度学习模型规模**：约每 2 年增长 $4\times$（实际在大语言模型阶段增速更为陡峭）。

下表汇总了讲义（Slides 2–4、81）给出的 2017–2026 年代表性模型参数规模与主流 AI 加速卡（GPU / TPU）显存容量的演变对照：

| 年份区间 | 代表性模型 | 参数规模（Billion） | 同期代表性硬件 | 显存容量（GB） |
| :--- | :--- | ---: | :--- | ---: |
| 2017 | Transformer | 0.05 B | NVIDIA P100 | 16 GB |
| 2018 | GPT / BERT | 0.11 B / 0.34 B | NVIDIA V100 / TPUv3 | 32 GB / 32 GB |
| 2019 | GPT-2 / MegatronLM | 1.5 B / 8.3 B | NVIDIA A100 (40GB) | 40 GB |
| 2021–2022 | GPT-3 / MT-NLG | 175 B / 530 B | NVIDIA A100 (80GB) | 80 GB |
| 2023 | GPT-MoE-1.8T* | 1,800 B | TPUv5p | 96 GB |
| 2025–2026 | Grok-3 | 2,700 B | NVIDIA B200 / TPUv7 / R200 | 192 GB / 192 GB / 288 GB |

**核心结论（Slide 4）**：高效深度学习技术与模型压缩（Model Compression）是弥合计算供给与计算需求之间鸿沟的关键桥梁。

### 1.2 本讲内容大纲（Slide 5）

1. **回顾神经网络核心术语**：神经元（Neuron）、突触（Synapse）、激活（Activation）、特征（Feature）、权重（Weight）、参数（Parameter）等。
2. **回顾神经网络主流基础模块**：全连接层（Fully-Connected）、卷积层（Convolution）、分组卷积（Grouped Convolution）、深度卷积（Depthwise Convolution）、池化（Pooling）、归一化（Normalization）、激活函数（Activation Function）与 Transformer。
3. **回顾经典卷积神经网络架构**：AlexNet、VGG-16、ResNet-50、MobileNetV2。
4. **引入神经网络效率评估指标**：参数量（`#Parameters`）、模型大小（Model Size）、总/峰值激活量（Total / Peak `#Activations`）、乘加操作数（MAC）、浮点运算数与算力（FLOP / FLOPS）、通用运算数与算力（OP / OPS）、延迟（Latency）、吞吐量（Throughput）及能耗（Energy）。
5. **Lab 0**：PyTorch 教程与入门实验练习。

---

## 2. 神经网络基础术语（Slides 6–7）

### 2.1 生物神经元与人工神经元模型

生物神经元由树突（Dendrite，接收输入脉冲 Impulse）、输入轴突（Input Axon）、突触（Synapse / Synaptic Terminals）、细胞体（Cell Body）以及输出轴突（Output Axon）构成。人工神经网络将其抽象为加权求和与非线性激活函数 $f(\cdot)$ 的复合运算：

$$y_j = f\!\left(\sum_i w_i x_i + b\right)$$

其中，$x_0, x_1, x_2, \dots$ 对应输入轴突传入的信号，$w_0, w_1, w_2, \dots$ 对应突触连接强度，细胞体完成 $\sum_i w_i x_i + b$ 的聚合，随后经激活函数 $f$ 生成输出轴突上的激活值 $y_j$。

### 2.2 深度神经网络与术语对照

将多层神经元串联堆叠即形成深度神经网络（Deep Neural Network，如包含 2 个隐藏层的 3 层神经网络：Layer 0 $\to$ Layer 1 $\to$ Layer 2）。在深度学习系统语境下，生物术语、算法术语与存储对象一一对应：

| 生物概念 | 算法 / 系统等价术语 | 说明 |
| :--- | :--- | :--- |
| **神经元（Neurons）** | **特征（Features）/ 激活值（Activations）** | 随输入样本动态变化，前向推理产生、反向传播需缓存 |
| **突触（Synapses）** | **权重（Weights）/ 参数（Parameters）** | 训练学得的静态张量，决定模型存储体积 |
| **隐藏层维度** | **模型宽度（Width）** | 隐藏层中神经元或通道的维度大小 |
| **网络层数** | **模型深度（Depth）** | 堆叠的可学习计算层总数 |

---

## 3. 神经网络主流基础层（Slides 8–39）

### 3.1 全连接层 / 线性层（Fully-Connected / Linear Layer，Slides 9–11）

全连接层中，**每一个输出神经元都与全部输入神经元相连**。记批大小（Batch Size）为 $n$、输入通道数为 $c_i$、输出通道数为 $c_o$：

- **单样本情形（$n = 1$，Slide 9）**：
  - 输入特征 $X: (1, c_i)$，输出特征 $Y: (1, c_o)$，权重 $W: (c_o, c_i)$，偏置 $b: (c_o,)$。
  - 逐元素表达式为：
    $$y_i = \sum_j w_{ij} x_j + b_i$$
  - 矩阵乘法形式为 $Y = X W^T + b$（向量-矩阵乘，Vector-Matrix Multiplication）。
- **批处理情形（Batch Size = $n$，Slide 10）**：
  - 输入特征 $X: (n, c_i)$，输出特征 $Y: (n, c_o)$，权重 $W: (c_o, c_i)$，偏置 $b: (c_o,)$。
  - 对应通用矩阵乘法（GEMM）：$(n, c_i) \times (c_i, c_o) \to (n, c_o)$。
- **多层感知机（MLP，Slide 11）**：将多个全连接层（配合非线性激活函数）串联堆叠（如 $x \to y \to z$），即构成多层感知机（Multilayer Perceptron）。

### 3.2 卷积层（Convolution Layer，Slides 12–30）

与全连接层不同，卷积层中的**每个输出神经元仅与输入特征局部感受野（Receptive Field）内的神经元相连**，并在整个空间维度上采用**权重共享（Weight Sharing）**机制。

#### 1D 卷积（Slides 12–17）

- **张量形状**：
  - 输入特征 $X: (n, c_i, w_i)$，输出特征 $Y: (n, c_o, w_o)$
  - 卷积核权重 $W: (c_o, c_i, k_w)$，偏置 $b: (c_o,)$
- **计算过程**：单个滤波器（Filter）形状为 $(c_i, k_w)$，沿空间宽度维度 $w_i$ 滑动计算内积，得到 1 个输出通道；堆叠 $c_o$ 个独立滤波器并共享各自权重，即可生成全部 $c_o$ 个输出通道。

#### 2D 卷积（Slides 18–30）

- **符号约定**：$n$（批大小）、$c_i$（输入通道）、$c_o$（输出通道）、$h_i, h_o$（输入/输出高度）、$w_i, w_o$（输入/输出宽度）、$k_h, k_w$（卷积核高/宽）。每个通道上的二维空间切片 $h \times w$ 称为**激活图（Activation Map）或特征图（Feature Map）**。
- **张量形状**：
  - 输入特征 $X: (n, c_i, h_i, w_i)$，输出特征 $Y: (n, c_o, h_o, w_o)$
  - 卷积核权重 $W: (c_o, c_i, k_h, k_w)$，偏置 $b: (c_o,)$
- **无填充、步幅为 1 的输出尺寸（Slide 30）**：
  $$h_o = h_i - k_h + 1, \quad w_o = w_i - k_w + 1$$
  - 示例：当 $h_i = w_i = 4$、$k_h = k_w = 3$ 时，$h_o = w_o = 4 - 3 + 1 = 2$。可见不加填充时，输出特征图尺寸会逐层缩小。

### 3.3 填充（Padding，Slide 31）

通过在输入特征图边界补值，可使输出特征图保持与输入相同的空间尺寸：

- **常见填充模式**：
  - **零填充（Zero Padding）**：在边界补 $0$（PyTorch 默认方式）。
  - **反射填充（Reflection Padding）**：以边界像素为镜面反射内部像素。
  - **复制填充（Replication Padding）**：向外延拓边缘像素值。
  - **常数填充（Constant Padding）**：以指定常数填充边界。
- 讲义展示了对 $3\times 3$ 矩阵 $\begin{bmatrix}1&2&3\\4&5&6\\7&8&9\end{bmatrix}$ 施加 $p=2$ 填充的直观对比：零填充外圈全为 $0$；反射填充按 $9,8,7,8,9\dots$ 镜像对称展开；复制填充沿角与边直接复制 $1,3,7,9$ 等边界值。
- **带填充（$s=1$）输出尺寸公式**：
  $$h_o = h_i + 2p - k_h + 1$$
  - 示例：$h_i = w_i = 5$、$k_h = k_w = 3$、$p = 1$ 时，$h_o = w_o = 5 + 2\times 1 - 3 + 1 = 5$。

### 3.4 感受野与步幅卷积（Receptive Field & Strided Convolution，Slides 32–33）

- **标准步幅 $s=1$ 卷积的感受野（Slide 32）**：
  - 单层卷积中，每个输出元素依赖输入中 $k_h \times k_w$ 的局部感受野。
  - 每额外堆叠一层步幅为 $1$ 的 $k\times k$ 卷积，感受野边长线性增加 $k - 1$。
  - 堆叠 $L$ 层后，感受野大小为：
    $$\text{RF} = L \cdot (k - 1) + 1$$
    例如：$k = 3$ 时，$L = 2 \implies \text{RF} = 5$；$L = 3 \implies \text{RF} = 7$。
  - **问题**：对于高分辨率大图像，仅靠 $s=1$ 卷积需要极深的网络才能让输出神经元“看到”整张图像。
  - **解法**：在神经网络内部执行**下采样（Downsampling）**（如步幅卷积或池化）。

- **步幅卷积层（Strided Convolution Layer，Slide 33）**：
  - 引入步幅 $s$ 后，输出空间尺寸的一般公式为（当不能整除时向下取整）：
    $$h_o = \left\lfloor \frac{h_i + 2p - k_h}{s} \right\rfloor + 1, \quad w_o = \left\lfloor \frac{w_i + 2p - k_w}{s} \right\rfloor + 1$$
  - **感受野加速扩张**：如 Slide 33 所示，当卷积核 $k=3$ 时，采用 $s=1$ 需 $L=3$ 层才获得 $7\times 7$ 感受野（$L=2$ 仅为 $5\times 5$）；而采用 $s=2$ 步幅卷积时，仅需 $L=2$ 层即可覆盖 $7\times 7$ 的输入感受野，同时将特征图尺寸减半。

![讲义第 33 页：步幅卷积层（Strided Convolution Layer）——对比 $s=2$（$L=2, k=3$ 感受野即达 $7$）与 $s=1$（$L=2$ 感受野为 $5$、$L=3$ 才达 $7$），并给出带填充 $p$ 与步幅 $s$ 的输出尺寸公式](/assets/images/lec02_s33.png)

### 3.5 分组卷积与深度卷积（Grouped & Depthwise Convolution，Slides 34–35）

#### 分组卷积（Grouped Convolution，Slide 34）

将输入通道 $c_i$ 与输出通道 $c_o$ 均分为 $g$ 组，每组内部执行更窄的独立卷积（各组互不通信）：

- **输入 / 输出形状**：$X: (n, c_i, h_i, w_i)$，$Y: (n, c_o, h_o, w_o)$。
- **权重张量形状**：共 $g$ 组，每组输出通道为 $c_o/g$、输入通道为 $c_i/g$，合并记为 $(g \cdot c_o/g,\; c_i/g,\; k_h,\; k_w)$，即 $(c_o,\; c_i/g,\; k_h,\; k_w)$。
- 当 $g = 1$ 时退化为标准卷积；当 $g = 2$ 时（如 AlexNet 部分卷积层），参数量与计算量均降至标准卷积的 $1/2$。

#### 深度卷积（Depthwise Convolution，Slide 35）

深度卷积是分组卷积的极端特例，令分组数等于通道数：$g = c_i = c_o = c$。

- **计算特性**：为每个输入通道分配一个**独立的二维空间滤波器**，仅在空间维度 $(k_h, k_w)$ 上提取特征，不做跨通道混合。
- **权重张量形状**：$(c, 1, k_h, k_w)$（简记为 $(c, k_h, k_w)$）。

### 3.6 池化层（Pooling Layer，Slide 36）

池化层用于将特征图下采样至更小的空间尺寸：

- 与卷积类似，输出神经元聚合感受野内的局部特征；通常步幅等于窗口大小（$s = k$）。
- **逐通道独立运算（Channel-independent）**，不改变通道数。
- **无任何可学习参数（No learnable parameters）**。
- **讲义 $4\times 4$ 数值示例（$k = 2,\; s = 2$）**：
  - 输入特征图：
    $$\begin{bmatrix} 5 & 0 & 1 & 7 \\ 2 & 1 & 3 & 5 \\ 0 & 2 & 3 & 1 \\ 2 & 8 & 1 & 3 \end{bmatrix}$$
  - **最大池化（Max Pooling）**输出：$\begin{bmatrix} 5 & 7 \\ 8 & 3 \end{bmatrix}$
  - **平均池化（Average Pooling）**输出：$\begin{bmatrix} 2 & 4 \\ 3 & 2 \end{bmatrix}$

### 3.7 归一化层（Normalization Layer，Slide 37）

对特征进行归一化能够显著加速优化收敛。归一化层首先在像素集合 $\mathcal{S}_i$ 上计算均值 $\mu_i$ 与标准差 $\sigma_i$ 并标准化，随后施加逐通道可学习仿射变换（缩放参数 $\gamma$ 与平移参数 $\beta$），以弥补标准化可能带来的表达能力损失：

$$\mu_i = \frac{1}{m}\sum_{k \in \mathcal{S}_i} x_k, \qquad \sigma_i = \sqrt{\frac{1}{m}\sum_{k \in \mathcal{S}_i} (x_k - \mu_i)^2 + \epsilon}$$

$$\hat{x}_i = \frac{1}{\sigma_i}(x_i - \mu_i), \qquad y_i = \gamma_{i_c} \hat{x}_i + \beta_{i_c}$$

不同归一化方法的核心区别仅在于统计集合 $\mathcal{S}_i$ 在特征张量 $(N, C, H\times W)$ 上的切片范围（引自 Group Normalization [Wu et al., ECCV 2018]）：

| 归一化类型 | 统计集合 $\mathcal{S}_i$ 跨越的维度 | 典型适用场景 |
| :--- | :--- | :--- |
| **Batch Norm (BN)** | 批维度 $N$ + 空间维度 $(H, W)$，按通道 $C$ 独立统计 | 大 Batch CNN 视觉任务（推理期可与卷积层折叠） |
| **Layer Norm (LN)** | 通道维度 $C$ + 空间维度 $(H, W)$，按样本 $N$ 独立统计 | Transformer / LLM、序列建模与小 Batch 训练 |
| **Instance Norm (IN)** | 仅空间维度 $(H, W)$，按单个样本与单个通道统计 | 风格迁移、图像生成 |
| **Group Norm (GN)** | 通道组 $C/G$ + 空间维度 $(H, W)$，按样本与分组统计 | 目标检测/分割等受限小 Batch 视觉任务 |

### 3.8 激活函数（Activation Function，Slide 38）

激活函数通常为逐元素非线性映射，使多层网络突破线性变换的表达上限。讲义列举了 6 种最常用的激活函数公式及图像形态：

| 激活函数 | 数学表达式 | 典型特征 |
| :--- | :--- | :--- |
| **Sigmoid** | $y = \dfrac{1}{1 + e^{-x}}$ | 输出压缩至 $(0, 1)$，两端易梯度饱和 |
| **ReLU** | $y = \max(0, x)$ | 计算极简、硬件友好，负半轴截断为 $0$ |
| **ReLU6** | $y = \min(\max(0, x), 6)$ | 上界截断至 $6$，便于移动端低比特量化（MobileNetV2） |
| **Leaky ReLU** | $y = \max(\alpha x, x)$ | 负半轴保留小斜率 $\alpha$，避免神经元“死亡” |
| **Swish (SiLU)** | $y = \dfrac{x}{1 + e^{-x}}$ | 平滑非单调，精度优异但含指数运算 |
| **Hard Swish** | $y = \begin{cases} 0, & x \le -3 \\ x, & x \ge 3 \\ x \cdot (x+3)/6, & \text{otherwise} \end{cases}$ | 分段多项式近似 Swish，消除 `exp` 开销，专为端侧量化设计 |

讲义同时提及了其他常见激活函数：Tanh、GELU、ELU、Mish 等。

### 3.9 Transformer（Slide 39）

引自 *Attention is All You Need* [Vaswani et al., NeurIPS 2017]。经典编码器-解码器（Encoder-Decoder）Transformer 由 $N\times$ 层堆叠构成，内部集成输入/输出词嵌入（Input/Output Embedding）、位置编码（Positional Encoding）、多头注意力（Multi-Head Attention / Masked Multi-Head Attention）、残差连接与归一化（Add & Norm）、前馈网络（Feed Forward）及输出线性分类头与 Softmax。

多头注意力将输入经线性投影拆分为 $h$ 个头，并行执行**缩放点积注意力（Scaled Dot-Product Attention）**后再拼接（Concat）并通过线性层融合：

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

![讲义第 39 页：Transformer 完整架构图（Vaswani et al., NeurIPS 2017），左侧为 Encoder-Decoder 主干，中间为 Multi-Head Attention 结构，右侧为 Scaled Dot-Product Attention 数据流及核心公式](/assets/images/lec02_s39.png)

---

## 4. 经典卷积神经网络架构回顾（Slides 40–44）

### 4.1 AlexNet（Slide 41）

*ImageNet Classification with Deep Convolutional Neural Networks* [Krizhevsky et al., NeurIPS 2012]。网络以 $3\times 224\times 224$ 图像为输入，由 5 个卷积层（含大卷积核 $11\times 11$、$5\times 5$ 及 `groups=2` 分组卷积）、3 个 $3\times 3$ 步幅 2 最大池化层与 3 个全连接层组成。利用公式 $h_o = \lfloor(h_i + 2p - k_h)/s\rfloor + 1$ 可逐层推导其输出特征图尺寸：

| 层名称 | 配置参数 | 空间尺寸推导 | 输出张量形状 ($C\times H\times W$) |
| :--- | :--- | :--- | :--- |
| Input | — | — | $3 \times 224 \times 224$ |
| Conv1 | $11\times 11$ Conv, $c_o=96$, $s=4$, $p=2$ | $\lfloor(224 + 2\times 2 - 11)/4\rfloor + 1 = 55$ | $96 \times 55 \times 55$ |
| MaxPool1 | $3\times 3$ MaxPool, $s=2$ | $(55 + 0 - 3)/2 + 1 = 27$ | $96 \times 27 \times 27$ |
| Conv2 | $5\times 5$ Conv, $c_o=256$, $p=2$, $g=2$ | $(27 + 2\times 2 - 5)/1 + 1 = 27$ | $256 \times 27 \times 27$ |
| MaxPool2 | $3\times 3$ MaxPool, $s=2$ | $(27 + 0 - 3)/2 + 1 = 13$ | $256 \times 13 \times 13$ |
| Conv3 | $3\times 3$ Conv, $c_o=384$, $p=1$ | $(13 + 2\times 1 - 3)/1 + 1 = 13$ | $384 \times 13 \times 13$ |
| Conv4 | $3\times 3$ Conv, $c_o=384$, $p=1$, $g=2$ | $(13 + 2\times 1 - 3)/1 + 1 = 13$ | $384 \times 13 \times 13$ |
| Conv5 | $3\times 3$ Conv, $c_o=256$, $p=1$, $g=2$ | $(13 + 2\times 1 - 3)/1 + 1 = 13$ | $256 \times 13 \times 13$ |
| MaxPool3 | $3\times 3$ MaxPool, $s=2$ | $(13 + 0 - 3)/2 + 1 = 6$ | $256 \times 6 \times 6$ |
| Linear1 (FC6) | Linear, $c_o=4096$ | 展平为 $256\times 6\times 6 = 9216$ | $4096$ |
| Linear2 (FC7) | Linear, $c_o=4096$ | — | $4096$ |
| Linear3 (FC8) | Linear, $c_o=1000$ | — | $1000$ |

### 4.2 VGG-16（Slide 42）

*Very Deep Convolutional Networks for Large-Scale Image Recognition* [Simonyan et al., ICLR 2015]。与 AlexNet 采用不规则大卷积核不同，VGG-16 统一采用规整的 **$3\times 3$ 卷积（`pad=1`）+ BatchNorm + ReLU** 堆叠，配合 5 个 $2\times 2$ 步幅 2 的最大池化层逐步减半分辨率、翻倍通道数，共有 16 个带权重层（13 个卷积层 + 3 个全连接层）：

- Stage 1：$2 \times (\text{Conv } 3\times 3, 64) \to \text{MaxPool } 2\times 2\;(s=2)$
- Stage 2：$2 \times (\text{Conv } 3\times 3, 128) \to \text{MaxPool } 2\times 2\;(s=2)$
- Stage 3：$3 \times (\text{Conv } 3\times 3, 256) \to \text{MaxPool } 2\times 2\;(s=2)$
- Stage 4：$3 \times (\text{Conv } 3\times 3, 512) \to \text{MaxPool } 2\times 2\;(s=2)$
- Stage 5：$3 \times (\text{Conv } 3\times 3, 512) \to \text{MaxPool } 2\times 2\;(s=2)$
- 分类头：$\text{Linear } 4096 \to \text{Linear } 4096 \to \text{Linear } 1000$。

### 4.3 ResNet-50（Slide 43）

*Deep Residual Learning for Image Recognition* [He et al., CVPR 2016]。引入**残差连接（Residual Branch）**与**瓶颈块（BottleneckBlock）**，成功将网络深度拓展至 50 层以上，并用全局平均池化（AveragePool）替代了 VGG/AlexNet 庞大的前两层全连接层：

- **主干拓扑**：
  - Stem：$\text{Image } (3\times 224\times 224) \to 7\times 7\text{ Conv}\;(64, s=2, p=3) \to 3\times 3\text{ MaxPool}\;(s=2)$
  - Stage 1：$3\times \text{BottleneckBlock}\;(c_o=256)$
  - Stage 2：$4\times \text{BottleneckBlock}\;(c_o=512$，首块 $s=2)$
  - Stage 3：$6\times \text{BottleneckBlock}\;(c_o=1024$，首块 $s=2)$
  - Stage 4：$3\times \text{BottleneckBlock}\;(c_o=2048$，首块 $s=2)$
  - 分类头：$\text{AveragePool} \to \text{Linear } (1000)$
- **瓶颈块通道演变（宽 $\to$ 窄 $\to$ 宽：$N \to N/4 \to N/4 \to N$）**：
  - 主分支：$1\times 1\text{ Conv}\;(N/4)\text{-BN-ReLU} \to 3\times 3\text{ Conv}\;(N/4, p=1, s\in\{1,2\})\text{-BN-ReLU} \to 1\times 1\text{ Conv}\;(N)\text{-BN}$，与残差支路相加后再经 ReLU。
  - 残差支路：同分辨率块直接恒等映射；下采样块（$s=2$）经 $1\times 1\text{ Conv}\;(N, s=2)\text{-BN}$ 对齐空间与通道维度。

### 4.4 MobileNetV2（Slide 44）

*MobileNetV2: Inverted Residuals and Linear Bottlenecks* [Sandler et al., CVPR 2018]。专为移动端与边缘设备设计的轻量级架构，以**倒残差瓶颈块（InvertedBottleneckBlock）**为核心，采用深度可分离卷积替代密集 $3\times 3$ 卷积：

- **主干拓扑**：
  - Stem：$\text{Image } (3\times 224\times 224) \to 3\times 3\text{ Conv}\;(32, s=2, p=1) \to 3\times 3\text{ DW-Conv}\;(32, p=1) \to 1\times 1\text{ Conv}\;(16)$
  - 倒残差阶段序列（共 16 个 InvertedBottleneckBlock）：
    - 通道 24（2 块，首块 $s=2$）$\to$ 通道 32（3 块，首块 $s=2$）$\to$ 通道 64（4 块，首块 $s=2$）$\to$ 通道 96（3 块）$\to$ 通道 160（3 块，首块 $s=2$）$\to$ 通道 320（1 块）
  - 尾部与分类头：$1\times 1\text{ Conv}\;(1280) \to \text{AveragePool} \to \text{Linear } (1000)$。
- **倒残差块通道演变（窄 $\to$ 宽 $\to$ 窄：$N \to 6N \to 6N \to N$）**：
  - $s=1$ 残差块：$1\times 1\text{ Conv}\;(6N)\text{-BN-ReLU} \to 3\times 3\text{ DW-Conv}\;(6N, p=1)\text{-BN-ReLU} \to 1\times 1\text{ Conv}\;(N)\text{-BN}$（无 ReLU 的线性瓶颈），再与输入残差相加。
  - $s=2$ 下采样块：输入通道 $M$ 先经 $1\times 1\text{ Conv}\;(6M)$ 升维，再经 $3\times 3\text{ DW-Conv}\;(6M, s=2, p=1)$ 下采样，最后经 $1\times 1\text{ Conv}\;(N)$ 降维（无残差分支）。

---

## 5. 神经网络效率评估指标（Slides 45–80）

### 5.1 效率指标全景分类（Slides 45–47）

衡量神经网络效率围绕三大目标展开：**更快（Faster，延迟/计算）**、**更小（Smaller，存储/内存）**与**更绿（Greener，能耗）**。具体代理指标分为两大维度：

- **访存与存储相关（Memory-Related）**：参数量（`#parameters`）、模型大小（`model size`）、总/峰值激活量（`total / peak #activations`）。
- **计算相关（Computation-Related）**：乘加数（`MAC`）、浮点运算数与速率（`FLOP`, `FLOPS`）、通用运算数与速率（`OP`, `OPS`）。

### 5.2 延迟、吞吐量与物理分解（Slides 48–51）

#### 延迟（Latency，Slide 48）

衡量完成**单个特定任务**的端到端时间延迟。

- **实测案例**（NVIDIA Jetson AGX Orin，TensorRT，FP16，Batch Size = 1）：
  - **SegFormer（高延迟）**：$638\text{ ms}$，精度 $82.4\text{ mIoU}$；
  - **EfficientViT（低延迟）**：$46\text{ ms}$，精度 $82.7\text{ mIoU}$（延迟降低近 $14\times$ 且精度更高）。

#### 吞吐量（Throughput，Slide 49）

衡量单位时间内系统能够处理的数据速率（如 `video/s`、`image/s`）。讲义对比了低吞吐量（$6.1\text{ video/s}$）与高吞吐量（$77.4\text{ video/s}$）视频处理系统的直观差距。

#### 延迟 vs. 吞吐量（Slide 50）

讲义提出两个经典辨析问题：*更高的吞吐量一定带来更低的延迟吗？更低的延迟一定带来更高的吞吐量吗？* 答案均是否定的：

- **Design 1**：逐张处理，延迟 $= 50\text{ ms}$，吞吐量 $= 20\text{ image/s}$；
- **Design 2**：每次批处理 4 张，单批耗时 $100\text{ ms}$，因此**延迟升至 $100\text{ ms}$**，但**吞吐量提升至 $40\text{ image/s}$**。

#### 延迟的一阶物理分解（Slide 51）

硬件执行神经网络时，数据搬运（Load Input / Load Weight / Store Output）与计算（Compute）可以流水线重叠（Overlapped）。因此，端到端延迟近似由计算时间与访存时间中的较大者决定：

$$\text{Latency} \approx \max\!\left(T_{\text{computation}},\; T_{\text{memory}}\right)$$

其中各项由**神经网络规格（NN Specification）**与**硬件规格（Hardware Specification）**共同决定：

$$T_{\text{computation}} \approx \frac{\text{Number of Operations in Neural Network Model}}{\text{Number of Operations Processor Can Process Per Second}}$$

$$T_{\text{memory}} \approx T_{\text{data movement of activations}} + T_{\text{data movement of weights}}$$

$$T_{\text{data movement of weights}} \approx \frac{\text{Neural Network Model Size}}{\text{Memory Bandwidth of Processor}}$$

$$T_{\text{data movement of activations}} \approx \frac{\text{Input Activation Size} + \text{Output Activation Size}}{\text{Memory Bandwidth of Processor}}$$

### 5.3 能耗分析（Energy Consumption，Slides 52–53）

**核心原则**：数据搬运越多 $\to$ 访存次数越多 $\to$ 能耗越高。讲义引用 Mark Horowitz 在 IEEE ISSCC 2014 给出的 45nm 0.9V 工艺下各类硬件操作的粗略能耗对照表：

| 硬件操作（45nm, 0.9V） | 绝对能耗（pJ） | 相对 32-bit Int ADD 倍数 |
| :--- | ---: | ---: |
| 32-bit int ADD | 0.1 pJ | $1\times$ |
| 32-bit float ADD | 0.9 pJ | $9\times$ |
| 32-bit Register File（寄存器堆访问） | 1.0 pJ | $10\times$ |
| 32-bit int MULT | 3.1 pJ | $31\times$ |
| 32-bit float MULT | 3.7 pJ | $37\times$ |
| 32-bit SRAM Cache（片上缓存访问） | 5.0 pJ | $50\times$ |
| **32-bit DRAM Memory（片外主存访问）** | **640 pJ** | **$6400\times$**（约为 int MULT 的 **$200\times$**） |

一次 32-bit DRAM 访问的能量消耗高达一次 32-bit 整数乘法的约 $200\times$、片上 SRAM 访问的 $128\times$。因此，降低能耗的首要矛盾往往不是减少算术运算，而是**减少片外 DRAM 数据搬运**。

![讲义第 53 页：45nm 0.9V 工艺下各类算术操作与存储层级访问的能耗对比（Horowitz, IEEE ISSCC 2014），凸显 32-bit DRAM 访存（640 pJ）约为 32-bit 整数乘法（3.1 pJ）的 200 倍](/assets/images/lec02_s53.png)

### 5.4 参数量与模型大小（`#Parameters` & Model Size，Slides 56–63）

#### 参数量公式（Slides 56–60）

参数量（`#Parameters`）指神经网络中权重张量的元素总数（通常忽略占比极小的偏置项 $b$）：

| 网络层类型 | 参数量公式（忽略偏置） |
| :--- | :--- |
| **全连接层（Linear Layer）** | $c_o \cdot c_i$ |
| **标准二维卷积（Convolution）** | $c_o \cdot c_i \cdot k_h \cdot k_w$ |
| **分组卷积（Grouped Convolution）** | $\dfrac{c_o}{g} \cdot \dfrac{c_i}{g} \cdot k_h \cdot k_w \cdot g = \dfrac{c_o \cdot c_i \cdot k_h \cdot k_w}{g}$ |
| **深度卷积（Depthwise Convolution）** | $c_o \cdot k_h \cdot k_w$（其中 $g = c_i = c_o$） |

![讲义第 58 页：各基础网络层的参数量（#Parameters）公式表与三维卷积核张量维度示意图](/assets/images/lec02_s58.png)

#### AlexNet 参数量逐层计算（Slide 61）

| 层名称 | 权重计算式 | 参数量（忽略偏置） |
| :--- | :--- | ---: |
| Conv1 ($11\times 11, 3\to 96$) | $96 \times 3 \times 11 \times 11$ | $34,848$（注：原讲义印作 `24,848`） |
| Conv2 ($5\times 5, 96\to 256, g=2$) | $256 \times 96 \times 5 \times 5 / 2$ | $307,200$ |
| Conv3 ($3\times 3, 256\to 384$) | $384 \times 256 \times 3 \times 3$ | $884,736$ |
| Conv4 ($3\times 3, 384\to 384, g=2$) | $384 \times 384 \times 3 \times 3 / 2$ | $663,552$ |
| Conv5 ($3\times 3, 384\to 256, g=2$) | $256 \times 384 \times 3 \times 3 / 2$ | $442,368$ |
| Linear1 ($9216 \to 4096$) | $4096 \times (256 \times 6 \times 6)$ | $37,748,736$ |
| Linear2 ($4096 \to 4096$) | $4096 \times 4096$ | $16,777,216$ |
| Linear3 ($4096 \to 1000$) | $1000 \times 4096$ | $4,096,000$ |
| **总计** | — | **约 $61\text{M}$**（精确值 $60,954,656$） |

#### 模型大小（Model Size，Slide 63）

模型大小衡量存储权重所需的存储空间，常用单位为 MB、KB、bits。当全网统一使用相同位宽（Bit Width）存储时：

$$\text{Model Size} = \text{\#Parameters} \times \text{Bit Width}$$

- **AlexNet 示例（$61\text{M}$ 参数）**：
  - 32-bit 浮点存储：$61\text{M} \times 4\text{ Bytes} \approx 244\text{ MB}$（注：原讲义印作 `224 MB`）；
  - 8-bit 整数存储：$61\text{M} \times 1\text{ Byte} = 61\text{ MB}$。

### 5.5 激活量（`#Activations`：总激活量与峰值激活量，Slides 65–70）

讲义用两组重要实证研究强调了容易被忽视的内存真相：**在物联网端侧推理（IoT Inference）与端侧/全网训练（Training）中，真正的内存瓶颈是激活量（`#Activations`），而非参数量（`#Parameters`）。**

1. **IoT 推理瓶颈（MCUNet [Lin et al., NeurIPS 2020]，Slides 65–67、69）**：
   - 在全部权重和激活量化为 8-bit 整数、且 ImageNet Top-1 精度均约 70% 的条件下，从 ResNet-18 切换到轻量级 MobileNetV2-0.75，参数内存缩减了 **$4.6\times$**，但**峰值激活内存仅缩减了 $1.8\times$**。
   - **MobileNetV2 极度不均衡的内存分布（Slide 67）**：由于早期高分辨率层存在 $6\times$ 通道扩张，前几个倒残差块的内存占用飙升至峰值 **$1372\text{ KB}$**，远远超出典型微控制器（MCU）仅 **$256\text{ KB}$** 的片上 SRAM 预算；而 MCUNet 则通过软硬件协同设计实现了跨块均衡的激活与权重内存分布（Slide 69）。
2. **训练内存瓶颈（TinyTL [Cai et al., NeurIPS 2020]，Slide 68）**：
   - 在 FP32 训练下，ResNet-50 参数占 $102\text{ MB}$，但需缓存以供反向传播的全部激活高达 **$707\text{ MB}$**（参数大小的 **$7\times$**）。
   - 切换至 MobileNetV2-$1.4\times$ 后，参数量下降 **$4.3\times$**，而激活内存仅下降 **$1.1\times$**，主内存瓶颈几乎没有改善。

#### AlexNet 激活量逐层计算（Slide 70）

| 张量节点 | 形状 ($C\times H\times W$) | 元素数 (`#Activations`) |
| :--- | :--- | ---: |
| Input Image | $3 \times 224 \times 224$ | $150,528$ |
| Conv1 输出 | $96 \times 55 \times 55$ | $290,400$ |
| MaxPool1 输出 | $96 \times 27 \times 27$ | $69,984$ |
| Conv2 输出 | $256 \times 27 \times 27$ | $186,624$ |
| MaxPool2 输出 | $256 \times 13 \times 13$ | $43,264$ |
| Conv3 输出 | $384 \times 13 \times 13$ | $64,896$ |
| Conv4 输出 | $384 \times 13 \times 13$ | $64,896$ |
| Conv5 输出 | $256 \times 13 \times 13$ | $43,264$ |
| MaxPool3 输出 | $256 \times 6 \times 6$ | $9,216$ |
| Linear1 输出 | $4096$ | $4,096$ |
| Linear2 输出 | $4096$ | $4,096$ |
| Linear3 输出 | $1000$ | $1,000$ |
| **总激活量（Total `#Activation`）** | 全网各层求和（训练期参考） | **$932,264$** |
| **峰值激活量（Peak `#Activation`）** | $\approx \text{\#input} + \text{\#output}$（推理期 Conv1 处取最大） | **$150,528 + 290,400 = 440,928$** |

### 5.6 乘加操作数、FLOP/FLOPS 与 OP/OPS（Slides 72–80）

#### MAC 定义与矩阵乘法公式（Slide 72）

一次**乘加操作（Multiply-Accumulate Operation, MAC）**定义为一次乘法与一次累加的组合：

$$a \leftarrow a + b \cdot c$$

- **矩阵-向量乘法（MV）**（$m\times n$ 乘以 $n\times 1$）：$\text{MACs} = m \cdot n$。
- **通用矩阵-矩阵乘法（GEMM）**（$m\times k$ 乘以 $k\times n$）：$\text{MACs} = m \cdot n \cdot k$。

#### 各基础层 MACs 公式（Batch Size $n = 1$，忽略偏置，Slides 73–76）

| 网络层类型 | MACs 公式（$n = 1$，忽略偏置） |
| :--- | :--- |
| **全连接层（Linear Layer）** | $c_o \cdot c_i$ |
| **标准二维卷积（Convolution）** | $c_i \cdot k_h \cdot k_w \cdot h_o \cdot w_o \cdot c_o$ |
| **分组卷积（Grouped Convolution）** | $(c_i / g) \cdot k_h \cdot k_w \cdot h_o \cdot w_o \cdot c_o$ |
| **深度卷积（Depthwise Convolution）** | $k_h \cdot k_w \cdot h_o \cdot w_o \cdot c_o$（$g = c_i = c_o$） |

![讲义第 74 页：各基础网络层的乘加操作数（MACs，batch size $n=1$）公式表与卷积特征图空间滑动维度示意](/assets/images/lec02_s74.png)

#### AlexNet MACs 逐层计算（Slide 77）

| 层名称 | MACs 计算式（$n = 1$） | MACs 数量 |
| :--- | :--- | ---: |
| Conv1 | $96 \times 3 \times 11 \times 11 \times 55 \times 55$ | $105,415,200$ |
| Conv2 ($g=2$) | $256 \times 96 \times 5 \times 5 \times 27 \times 27 / 2$ | $223,948,800$ |
| Conv3 | $384 \times 256 \times 3 \times 3 \times 13 \times 13$ | $149,520,384$ |
| Conv4 ($g=2$) | $384 \times 384 \times 3 \times 3 \times 13 \times 13 / 2$ | $112,140,288$ |
| Conv5 ($g=2$) | $256 \times 384 \times 3 \times 3 \times 13 \times 13 / 2$ | $74,760,192$ |
| Linear1 | $4096 \times (256 \times 6 \times 6)$ | $37,748,736$ |
| Linear2 | $4096 \times 4096$ | $16,777,216$ |
| Linear3 | $1000 \times 4096$ | $4,096,000$ |
| **总计** | — | **约 $724\text{M}$**（精确值 $724,406,816$） |

#### FLOP / FLOPS 与 OP / OPS（Slides 79–80）

- **FLOP（Floating Point Operation，浮点运算数）**：一次乘法计为 $1\text{ FLOP}$，一次加法计为 $1\text{ FLOP}$，因此 **$1\text{ MAC} = 2\text{ FLOPs}$**。
  - AlexNet 示例：$724\text{M MACs} \times 2 \approx 1.4\text{G FLOPs}$（精确值 $1.45\text{G FLOPs}$）。
- **FLOPS（Floating Point Operations Per Second，每秒浮点运算数）**：衡量硬件算力或实际执行速率：
  $$\text{FLOPS} = \frac{\text{FLOPs}}{\text{second}}$$
- **OP 与 OPS（Operation / Operations Per Second）**：神经网络中的权重与激活并不总是浮点数（量化部署常采用 INT8 / INT4 等定点运算），因此使用更通用的 **OP** 度量总计算量、**OPS** 度量计算速率：
  $$\text{OPS} = \frac{\text{OPs}}{\text{second}}$$
  - AlexNet 示例：$724\text{M MACs} \times 2 \approx 1.4\text{G OPs}$。

---

## 6. 总结、展望与参考资料（Slides 81–86）

### 6.1 当代 AI 模型过于庞大（Slides 81–83）

回顾模型与显存增长剪刀差（Slide 81），以及 Deng 等人（IEEE 2020）综述绘制的经典视觉模型 **ImageNet Top-1 准确率 vs. 计算量（0–9B MACs）与参数量（2M–64M）气泡图**（涵盖 MobileNetV1/V2、ShuffleNet、IGCV3-D、InceptionV2/V3、DenseNet-121/169/264、ResNet-50/101、ResNeXt-50/101、DPN-92、Xception），可见高精度模型往往伴随数十亿 MACs 与数千万参数。由此引出全课程的核心问题：**我们应当如何让深度学习变得更加高效？**（后续课程将依次展开剪枝、量化、NAS、知识蒸馏与端侧/LLM 系统优化）。

### 6.2 本讲要点回顾与 Lab 0（Slides 84–85）

- **神经网络基础**：术语映射（神经元输出 $\to$ 激活，突触 $\to$ 权重）、核心网络层（全连接、卷积、深度卷积、池化、归一化、激活函数与 Transformer）、经典架构（AlexNet、VGG-16、ResNet-50、MobileNetV2）。
- **神经网络效率指标**：内存与存储代价（`#Parameters`、Model Size、`#Activations`）与计算代价（MACs、FLOP/FLOPS、OP/OPS），以及延迟、吞吐量与能耗的物理联系。
- **Lab 0：Getting Started（Slide 85）**：PyTorch 基础教程与入门实验练习。

### 6.3 原始讲义参考文献（Slide 86）

1. *Convolution arithmetic* [GitHub Repo]
2. *Image Classification with CNNs* [Stanford CS231n Lecture 5]
3. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* [Ioffe et al., ICML 2015]
4. *Group Normalization* [Wu et al., ECCV 2018]
5. *ImageNet Classification with Deep Convolutional Neural Networks* [Krizhevsky et al., NeurIPS 2012]
6. *Very Deep Convolutional Networks for Large-Scale Image Recognition* [Simonyan et al., ICLR 2015]
7. *Deep Residual Learning for Image Recognition* [He et al., CVPR 2016]
8. *MobileNetV2: Inverted Residuals and Linear Bottlenecks* [Sandler et al., CVPR 2018]
9. *Model Compression and Hardware Acceleration for Neural Networks: A Comprehensive Survey* [Deng et al., IEEE 2020]
