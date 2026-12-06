本讲是 MIT 6.5940（TinyML and Efficient AI Computing，主讲人：Song Han 教授）第一部分“高效推理（Efficient Inference）”的开篇核心课程：**神经网络剪枝与稀疏化（Pruning and Sparsity, Part I）**。课程共 71 页讲义，从底层芯片访存能耗瓶颈出发，系统建立模型剪枝的数学形式化定义、生物神经科学启示与历史演进，并深入剖析**剪枝粒度（Pruning Granularity）**与**剪枝准则（Pruning Criterion）**两大核心设计维度。

---

## 一、课程定位与底层动机：访存昂贵的硬件现实

### 1.1 高效推理模块总览（Slides 1–2）

本课程第一部分“高效推理（Efficient Inference）”围绕四大核心压缩与加速技术展开：**剪枝（Pruning）**、**量化（Quantization）**、**神经架构搜索（Neural Architecture Search, NAS）**与**知识蒸馏（Knowledge Distillation）**，随后延伸至微控制器级部署（MCUNet）与端侧高效推理引擎（TinyEngine）。

![Lecture 3 Slide 2：课程第一部分“高效推理”知识版图与教学进度，展示剪枝、量化、NAS 与知识蒸馏四大支柱](/assets/images/lec03_s02.png)

### 1.2 访存能耗瓶颈：数据搬运远比计算昂贵（Slides 3–4）

为何必须压缩神经网络的权重与连接？核心矛盾在于现代计算系统的**访存墙（Memory Wall）**与能耗鸿沟：**更多的数据搬运 $\rightarrow$ 更多的内存访问 $\rightarrow$ 急剧攀升的能耗**。

根据 Mark Horowitz 在 IEEE ISSCC 2014 经典论文 *Computing's Energy Problem (and What We Can Do About it)* 给出的 45nm 工艺、0.9V 供电电压下各类基本操作的估算能耗：

| 基本操作（45nm, 0.9V） | 单次操作能耗 [pJ] | 相对能耗基准（对比 32-bit Int ADD） |
| :--- | :---: | :---: |
| 32-bit 整数加法（int ADD） | 0.1 | $1\times$ |
| 32-bit 浮点加法（float ADD） | 0.9 | $9\times$ |
| 32-bit 寄存器堆访问（Register File） | 1.0 | $10\times$ |
| 32-bit 整数乘法（int MULT） | 3.1 | $31\times$ |
| 32-bit 浮点乘法（float MULT） | 3.7 | $37\times$ |
| 32-bit 片上缓存访问（SRAM Cache） | 5.0 | $50\times$ |
| 32-bit 片外主存访问（DRAM Memory） | **640.0** | **$6400\times$（约为 32-bit 整数乘法的 $200\times$）** |

一次片外 DRAM 访问消耗的能量约是一次 32 位整数乘法能耗的 **200 倍**、片上 SRAM 访问的 **128 倍**。对于参数量动辄数千万乃至数千亿的深度神经网络而言，倘若模型无法驻留片上 SRAM，频繁从 DRAM 搬运权重将迅速耗尽移动与边缘设备的电池电量。因此，降低模型参数量与访存次数是提升深度学习能效的根本途径。

---

## 二、神经网络剪枝概述（Slides 5–22）

### 2.1 剪枝的五大核心问题与数学形式化（Slides 5–11）

神经网络剪枝（Neural Network Pruning）旨在通过移除冗余的**突触（synapses，即权重连接）**与**神经元（neurons，即节点/通道）**来缩小网络规模。整个剪枝体系可拆解为五个核心问题：

1. **剪枝入门（Introduction to Pruning）**：什么是剪枝？如何进行数学建模？
2. **确定剪枝粒度（Pruning Granularity）**：应当以何种稀疏模式（pattern）裁剪网络？
3. **确定剪枝准则（Pruning Criterion）**：应当裁剪哪些突触或神经元？
4. **确定剪枝比例（Pruning Ratio）**：每一层的目标稀疏度（如 30%、50%、70%）应当如何设定？
5. **微调与重训练（Fine-tune/Train Pruned NN）**：如何恢复并提升剪枝后模型的精度？

本讲重点聚焦前三个问题（概述、粒度、准则），后两个问题与系统硬件支持将在 Lecture 04 中展开。

**数学形式化定义（Slide 6）**：

常规神经网络训练求解的是无约束（或正则化）权重优化问题：

$$\arg\min_{\mathbf{W}} L(\mathbf{x}; \mathbf{W})$$

而神经网络剪枝可形式化为带 $L_0$ 范数稀疏约束的优化问题：

$$\arg\min_{\mathbf{W}_P} L(\mathbf{x}; \mathbf{W}_P) \quad \text{subject to} \quad \|\mathbf{W}_P\|_0 \le N$$

其中：
- $L$ 表示神经网络训练的目标损失函数；
- $\mathbf{x}$ 表示输入数据；
- $\mathbf{W}$ 表示原始稠密权重，$\mathbf{W}_P$ 表示剪枝后的稀疏权重；
- $\|\mathbf{W}_P\|_0$ 计算 $\mathbf{W}_P$ 中**非零元素的个数**；
- $N$ 表示目标保留的非零参数上限（讲义 Slide 6 正文亦记作 $\|\mathbf{W}_P\|_0 < N$，图示框内为 $\|\mathbf{W}_P\|_0 \le N$）。

### 2.2 神经科学启示：人脑中的突触剪枝（Slide 12）

剪枝并非纯粹的工程技巧，而是生物大脑发育的普遍规律。神经科学家 Peter Huttenlocher（1931–2013，*Nature* 2013；Drachman DA, *Neurology* 2004）的研究表明，人类大脑皮层神经元的突触密度随年龄呈现先激增后大幅裁剪的趋势：

- **新生儿（Newborn）**：平均每个神经元约有 **2,500 个突触**；
- **2–4 岁幼儿期**：突触快速增殖至峰值，平均每个神经元约有 **15,000 个突触**；
- **青春期至成年（Adolescence $\rightarrow$ Adult）**：经过大规模突触修剪，稳定在每个神经元约 **7,000 个突触**（约裁剪了一半以上的冗余连接）。

### 2.3 剪枝流程、精度曲线与经典模型压缩效果（Slides 13–19）

自 Yann LeCun 等人提出 *Optimal Brain Damage*（NeurIPS 1989）以及 Song Han 等人提出 *Learning Both Weights and Connections for Efficient Neural Network*（NeurIPS 2015）以来，现代深度学习剪枝形成了经典的三步管线：

1. **训练连接性（Train Connectivity）**：先正常训练原始稠密网络，学习重要连接；
2. **裁剪连接（Prune Connections）**：依据重要性准则将不重要的低幅值连接置零；
3. **重训练权重（Train Weights / Fine-tuning）**：固定稀疏拓扑结构，对剩余非零权重进行微调以恢复精度。进一步地，将第 2、3 步循环交替执行即构成**迭代剪枝与微调（Iterative Pruning and Fine-tuning）**。

![Lecture 3 Slide 16：神经网络剪枝三步管线与精度损失-剪枝率对比曲线（单纯剪枝 vs 剪枝+微调），附剪枝前后权重直方图分布演变](/assets/images/lec03_s16.png)

从 Slide 14–17 的实验曲线与权重分布直方图可以观察到三个关键现象：
- **仅做一次性剪枝（Pruning）**：当剪枝率达到 50% 以上时精度开始下滑，超过 60%–70% 后出现断崖式掉点；
- **剪枝后微调（Pruning + Fine-tuning）**：在高达约 **80%** 的参数被剪除时仍可维持近乎 $0\%$ 的精度损失；同时权重直方图经历了从“零点单峰高斯分布”$\rightarrow$“剪枝后中心被挖空的双峰分布”$\rightarrow$“微调后更平缓的双峰分布”的演变；
- **迭代剪枝与微调（Iterative Pruning and Fine-tuning）**：相比一次性剪枝微调，能将无损剪枝率进一步推高至约 **90%**。

在经典视觉卷积网络上，非结构化细粒度剪枝取得了显著的参数量与乘加运算（MACs）压缩效果（Slide 18）：

| 神经网络模型 | 剪枝前参数量 | 剪枝后参数量 | 参数量压缩比 | MACs 缩减比 |
| :--- | :---: | :---: | :---: | :---: |
| **AlexNet** | 61 M | 6.7 M | $9\times$ | $3\times$ |
| **VGG-16** | 138 M | 10.3 M | $12\times$ | $5\times$ |
| **GoogLeNet** | 7 M | 2.0 M | $3.5\times$ | $5\times$ |
| **ResNet-50** | 26 M | 7.47 M | $3.4\times$ | $6.3\times$ |
| **SqueezeNet** | 1 M | 0.38 M | $3.2\times$ | $3.5\times$ |

剪枝不仅适用于 CNN，同样适用于循环神经网络。Slide 19 展示了对图像描述模型 **NeuralTalk LSTM** 进行高比例剪枝的定性对比结果：

| 图像场景 | 原始基线模型输出（Baseline） | 剪枝后模型输出（Pruned） |
| :--- | :--- | :--- |
| 篮球运动员 | *"a basketball player in a white uniform is playing with a ball."* | **Pruned 90%**：*"a basketball player in a white uniform is playing with a basketball."* |
| 草地棕狗 | *"a brown dog is running through a grassy field."* | **Pruned 90%**：*"a brown dog is running through a grassy area."* |
| 海浪冲浪 | *"a man is riding a surfboard on a wave."* | **Pruned 90%**：*"a man in a wetsuit is riding a wave on a beach."* |
| 绿茵足球 | *"a soccer player in red is running in the field."* | **Pruned 95%**：*"a man in a red shirt and black and white black shirt is running through a field."* |

可见在 **90% 剪枝率**下，LSTM 生成的图像描述语义与基线几乎无损（甚至更贴切）；而推进到 **95% 极端剪枝率**时，开始出现轻微的重复词退化现象。

### 2.4 研究热潮与工业界稀疏硬件支持（Slides 20–22）

回顾剪枝与稀疏神经网络的学术发表趋势（Slide 20，数据来源：`mit-han-lab/pruning-sparsity-publications`）：自 1989 年 LeCun 等人发表 *Optimal Brain Damage* 后，该领域历经二十余年缓慢积累；直到 2015 年 *Deep Compression*（*Learning Both Weights and Connections*）与 2016 年 *EIE*（高效稀疏推理引擎）相继问世，相关论文数量呈指数级爆发，到 2022 年已突破每年 **3,200 篇**。

![Lecture 3 Slide 20：1989–2022 年剪枝与稀疏神经网络论文发表趋势及里程碑文献（OBD、Deep Compression、EIE）](/assets/images/lec03_s20.png)

学术突破迅速转化为工业界硬件原生支持（Slides 21–22）：
- **通用 GPU 稀疏加速**：NVIDIA Ampere 架构（如 A100 GPU）原生引入 **2:4 结构化稀疏（2:4 Sparsity）**支持，可带来 **$2\times$ 峰值算力提升**，并在 BERT 推理上实现 **$1.5\times$ 实测加速**；
- **专用稀疏硬件加速器**：学术界与工业界相继推出面向稀疏计算的定制芯片架构，包括 **EIE** [Han et al., ISCA 2016]、**ESE** [Han et al., FPGA 2017]、**SpArch** [Zhang et al., HPCA 2020] 与 **SpAtten** [Wang et al., HPCA 2021] 等；
- 结合稀疏算法与硬件协同设计，可在几乎不损失精度的前提下将模型复杂度降低 **$5\times$ 至 $50\times$**。

---

## 三、剪枝粒度（Pruning Granularity，Slides 23–43）

剪枝可以在从**非结构化（Unstructured / Irregular）**到**结构化（Structured / Regular）**的不同粒度上执行。

### 3.1 二维权重矩阵的两种极端（Slides 25–27）

以简单的二维权重矩阵（如全连接层）为例：
- **细粒度/非结构化剪枝（Fine-grained / Unstructured）**：
  - **优点**：剪枝索引位置选择极其灵活，能在更高稀疏度下保住模型精度；
  - **缺点**：非零元素分布不规则，导致访存不连续与索引存储开销，难以在常规硬件上直接加速。
- **粗粒度/结构化剪枝（Coarse-grained / Structured）**：
  - **优点**：直接剪除整行或整列，剪枝后退化为一个更小的稠密矩阵，无需特殊稀疏格式即可直接在 GPU/CPU 上加速；
  - **缺点**：索引选择的自由度受限（本质上是细粒度剪枝可行解空间的真子集），同等精度下压缩率较低。

### 3.2 四维卷积张量的五级粒度谱系（Slides 28–31, 35, 40）

卷积层的权重是一个四维张量 $[c_o, c_i, k_h, k_w]$，其中 $c_i$ 为输入通道数（input channels），$c_o$ 为输出通道/卷积核组数（output channels / filters），$k_h$ 与 $k_w$ 分别为卷积核的高度与宽度（讲义中以 $c_i=2, c_o=3, k_h=3, k_w=3$ 为例演示）。四维结构提供了丰富的粒度选择（Mao et al., CVPR-W *Exploring the granularity of sparsity in convolutional neural networks*），按**不规则（Irregular）$\rightarrow$ 规则（Regular）**依次排列为：

1. **细粒度剪枝（Fine-grained Pruning）**：任意移除单个标量权重元素；
2. **模式化剪枝（Pattern-based Pruning）**：在局部小窗口内遵循固定稀疏图案（讲义形象地比喻为 *"like Tetris :)"*，例如空间 $3\times 3$ 卷积核内的固定掩码或 N:M 稀疏）；
3. **向量级剪枝（Vector-level Pruning）**：以 1D 向量（例如沿 $k_w$、$k_h$ 或 $c_i$ 方向的一条子向量）为单位整条裁剪；
4. **卷积核级剪枝（Kernel-level Pruning）**：以完整的 $k_h \times k_w$ 二维卷积核为单位裁剪；
5. **通道级剪枝（Channel-level Pruning）**：裁剪整个输入通道或整个输出滤波器（3D Filter $[c_i, k_h, k_w]$）。

### 3.3 典型剪枝粒度案例深度剖析（Slides 32–43）

#### 1. 细粒度剪枝（Fine-grained Pruning，Slides 32–34）
- 具备最高的索引灵活性，能精准剔除冗余单点权重，因此通常能获得最高的模型压缩比（如 AlexNet $9\times$、VGG-16 $12\times$、GoogLeNet $3.5\times$、ResNet-50 $3.4\times$）；
- 可在定制稀疏加速器（如 EIE）上获得显著加速，但很难在传统商用 GPU 上直接兑现理论加速比。

#### 2. 模式化剪枝：N:M 稀疏与 NVIDIA 2:4 硬件加速（Slides 36–39）
- **定义**：N:M 稀疏（N:M Sparsity）是指在每连续的 $M$ 个元素中固定裁剪其中的 $N$ 个元素（讲义 Slide 36 原文表述为 *"in each contiguous M elements, N of them is pruned"*；在经典 **2:4 稀疏**场景下，每 4 个连续元素中有 2 个为零、2 个非零，恰好对应 **50% 稀疏度**）。
- **硬件原生支持**：NVIDIA Ampere GPU 架构及 TensorRT 原生支持 2:4 稀疏，可提供最高约 **$2\times$ 加速**。
- **紧凑压缩格式（Slide 38）**：稠密矩阵经 2:4 稀疏化后，在显存与计算单元中存储为压缩矩阵，由两部分组成：
  1. **非零值（non-zero values）**：容量缩减为原稠密矩阵的 50%；
  2. **2-bit 索引元数据（2-bit indices）**：每个非零元素仅需 2 bit 编码其在 4 元素组内的相对位置（`00`、`01`、`10`、`11`）。
- **精度保持**：在分类、检测、NLP 等多种任务上，2:4 稀疏通常能够良好维持原模型精度。

#### 3. 通道剪枝（Channel Pruning，Slides 41–43）
- **优势（Pro）**：直接减少各层通道数量（例如某网络各层按不同稀疏度 0.5 / 0.3 / 0.7 / 0.2 / 0.3 裁剪通道），最终得到一个通道数更少的标准稠密网络，**无需特殊硬件即可获得直接推理加速**；
- **劣势（Con）**：压缩比通常小于细粒度剪枝。
- **非均匀裁剪优于均匀缩放（Slides 42–43）**：不同网络层的冗余度差异显著。相比对所有层施加统一稀疏度（例如统一为 0.3 的 **Uniform Shrink / Uniform Scaling**），为各层分配差异化稀疏度的通道剪枝表现更优。借助自动化模型压缩方法 **AMC（AutoML for Model Compression, He et al., ECCV 2018）** 搜索各层最优稀疏率，在 ImageNet 精度-移动端延迟（Latency）权衡曲线上显著超越均匀缩放（具体分层稀疏率搜索方法将在下一讲深入讨论）。

---

## 四、剪枝准则（Pruning Criterion，Slides 44–69）

确定了剪枝粒度后，核心问题变为：**应当移除哪些突触（权重）或神经元（通道）？**核心原则非常直白：被移除的参数/神经元越不重要，剪枝后模型保留的性能就越好。

### 4.1 突触剪枝准则（Selection of Synapses to Prune，Slides 46–59）

考虑单个神经元计算 $y = f\left(\sum_i w_i x_i + b\right)$，以 $f(\cdot) = \text{ReLU}(\cdot)$、$\mathbf{W} = [10, -8, 0.1]$ 为例：

$$y = \text{ReLU}(10x_0 - 8x_1 + 0.1x_2)$$

若必须剪除其中一个权重，直观上 $w_2 = 0.1$ 对输出贡献最小，应优先移除。基于这一直觉，课程介绍了三类经典的突触剪枝准则：

#### 1. 基于幅值的剪枝（Magnitude-based Pruning，Slides 47–50）
幅值剪枝是最经典的启发式准则（Han et al., NeurIPS 2015；Wen et al., NeurIPS 2016），认为绝对值越大的权重越重要。设原权重矩阵为 $\mathbf{W} = \begin{bmatrix} 3 & -2 \\ 1 & -5 \end{bmatrix}$，目标剪枝率 50%：

- **逐元素 $L_1$ 幅值（Element-wise $L_1$-norm）**：
  $$\text{Importance} = |W|$$
  重要性矩阵为 $\begin{bmatrix} 3 & 2 \\ 1 & 5 \end{bmatrix}$，剪除最小的两个元素后得 $\mathbf{W}_P = \begin{bmatrix} 3 & 0 \\ 0 & -5 \end{bmatrix}$。
- **按行结构化 $L_1$ 范数（Row-wise $L_1$-norm）**：对参数结构集合 $S$ 定义
  $$\text{Importance} = \sum_{i \in S} |w_i|$$
  第 0 行重要性为 $|3|+|-2|=5$，第 1 行重要性为 $|1|+|-5|=6$，剪除第 0 行得 $\mathbf{W}_P = \begin{bmatrix} 0 & 0 \\ 1 & -5 \end{bmatrix}$。
- **按行结构化 $L_2$ 范数（Row-wise $L_2$-norm）**：
  $$\text{Importance} = \sqrt{\sum_{i \in S} |w_i|^2}$$
  第 0 行重要性为 $\sqrt{3^2 + (-2)^2} = \sqrt{13}$，第 1 行重要性为 $\sqrt{1^2 + (-5)^2} = \sqrt{26}$，同样剪除第 0 行得 $\mathbf{W}_P = \begin{bmatrix} 0 & 0 \\ 1 & -5 \end{bmatrix}$。
- **广义 $L_p$ 范数推广（Slide 50）**：对于任意参数结构集合 $\mathbf{W}(S)$，统一表示为：
  $$\|\mathbf{W}(S)\|_p = \left(\sum_{i \in S} |w_i|^p\right)^{1/p}$$

#### 2. 基于缩放因子的剪枝（Scaling-based Pruning，Slides 51–53）
针对卷积层滤波器（输出通道）剪枝，*Network Slimming* [Liu et al., ICCV 2017] 提出为每个输出通道关联一个可训练的通道缩放因子（Channel Scaling Factor）：
- 该缩放因子直接乘在该通道的输出激活特征图上，与网络权重共同参与端到端训练；
- 训练后，缩放因子绝对值极小的滤波器及其对应输出通道将被剪除（如讲义示例：Filter 0–4 的缩放因子分别为 `1.17, 0.10, 0.29, 0.56, ..., 0.82`，因此裁剪掉缩放因子最小的 Filter 1 `0.10` 和 Filter 2 `0.29`）；
- **零额外参数的工程巧思（Slide 53）**：现代 CNN 普遍在卷积后接入批归一化（Batch Normalization, BN）层：
  $$z_o = \gamma \frac{z_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}} + \beta$$
  直接复用 BN 层自带的仿射缩放参数 $\gamma$ 即可充当通道重要性度量，无需向网络结构引入任何额外参数。

#### 3. 基于二阶导数的剪枝（Second-Order-based Pruning，Slides 54–59）
不同于幅值这类启发式准则，*Optimal Brain Damage*（OBD, LeCun et al., NeurIPS 1989）从优化目标出发，直接**最小化剪枝突触所引入的损失函数误差**。

将剪枝权重 $\mathbf{W}_P = \mathbf{W} - \delta\mathbf{W}$ 引起的损失函数变化 $\delta L$ 进行泰勒级数展开：

$$\delta L = L(\mathbf{x}; \mathbf{W}) - L(\mathbf{x}; \mathbf{W}_P = \mathbf{W} - \delta\mathbf{W}) = \sum_i g_i \delta w_i + \frac{1}{2}\sum_i h_{ii} \delta w_i^2 + \frac{1}{2}\sum_{i \neq j} h_{ij} \delta w_i \delta w_j + O(\|\delta\mathbf{W}\|^3)$$

其中梯度 $g_i = \frac{\partial L}{\partial w_i}$，海森矩阵（Hessian Matrix）元素 $h_{ij} = \frac{\partial^2 L}{\partial w_i \partial w_j}$。（注：若定义误差增量 $\Delta L = L(\mathbf{x};\mathbf{W}_P)-L(\mathbf{x};\mathbf{W})$，则一阶项带负号 $-\sum g_i\delta w_i$、二阶项为正；因后续假设网络已收敛使得一阶项消去，最终二阶显著性表达式完全等价。）

OBD 引入了**三项核心假设**以简化求解：
1. **局部二次假设（Nearly Quadratic）**：目标函数 $L$ 在当前点附近近似为二次函数，忽略三阶及以上高阶余项 $O(\|\delta\mathbf{W}\|^3)$；
2. **训练收敛假设（Converged）**：神经网络已完成训练并收敛至局部极小点，梯度 $g_i \approx 0$，忽略一阶项；
3. **参数独立假设（Diagonal Approximation）**：删除不同参数所导致的误差彼此独立，忽略海森矩阵非对角交叉项 $h_{ij}\ (i \neq j)$。

在此三项假设下，删除单个权重 $w_i$（即令 $\delta w_i = w_i$ 使 $w_i \to 0$）引起的误差变化近似为：

$$\delta L_i = L(\mathbf{x}; \mathbf{W}) - L(\mathbf{x}; \mathbf{W}_P|_{w_i=0}) \approx \frac{1}{2} h_{ii} w_i^2, \quad \text{其中 } h_{ii} = \frac{\partial^2 L}{\partial w_i^2}$$

由于网络处于局部极小值，海森对角元 $h_{ii}$ 非负，因此每个权重的重要性（显著性）定义为：

$$\text{importance}_{w_i} = |\delta L_i| = \frac{1}{2} h_{ii} w_i^2$$

移除 $|\delta L_i|$ 最小的突触即可使损失函数扰动最小。但 OBD 面临显著的工程瓶颈：**海森矩阵 $\mathbf{H}$ 的计算开销极大**，难以直接扩展至超大规模深度模型。

---

### 4.2 神经元与通道剪枝准则（Selection of Neurons to Prune，Slides 60–69）

在全连接层中移除神经元（Neuron Pruning），等价于移除权重矩阵对应的整行/整列；在卷积层中则对应通道剪枝（Channel Pruning）。因此从本质上看，**神经元剪枝就是粗粒度的权重剪枝**（Slide 60）。

#### 1. 基于零激活比例的剪枝（Percentage-of-Zero-Based Pruning / APoZ，Slides 61–63）
*Network Trimming* [Hu et al., ArXiv 2017] 提出了一种数据驱动的神经元评估准则：
- **核心观察**：ReLU 激活函数会将负值截断为 0，从而在输出特征图中产生大量零值；
- **APoZ 定义**：统计验证集上每个通道输出激活中零元素所占的平均比例——**平均零激活比例（Average Percentage of Zeros, APoZ）**；
- **判定原则**：**APoZ 越小，说明该神经元/通道被激活得越频繁，其重要性越高**；反之，长期输出 0 的通道冗余度高，应优先剪除。

**讲义算例（Slides 61–63）**：假设一批次输出激活的尺寸为 $\text{Batch}=2, \text{Channel}=3, \text{Height}=4, \text{Width}=4$，每个通道包含总元素数 $2 \times 4 \times 4 = 32$：
- **Channel 0**：样本 1 有 5 个零、样本 2 有 6 个零 $\implies \text{APoZ}_0 = \frac{5 + 6}{2 \cdot 4 \cdot 4} = \frac{11}{32}$；
- **Channel 1**：样本 1 有 5 个零、样本 2 有 7 个零 $\implies \text{APoZ}_1 = \frac{5 + 7}{2 \cdot 4 \cdot 4} = \frac{12}{32}$；
- **Channel 2**：样本 1 有 6 个零、样本 2 有 8 个零 $\implies \text{APoZ}_2 = \frac{6 + 8}{2 \cdot 4 \cdot 4} = \frac{14}{32}$。

因此，Channel 2 的 APoZ 最大（零值最多、最不重要），应当最先被裁剪。

#### 2. 基于回归重建的剪枝（Regression-based Pruning，Slides 64–69）
相比直接优化整个端到端目标函数 $L(\mathbf{x}; \mathbf{W})$，*Channel Pruning for Accelerating Very Deep Neural Networks* [He et al., ICCV 2017] 将问题解耦为**逐层最小化该层输出特征图的重建误差（Reconstruction Error）**。

![Lecture 3 Slide 66：基于回归的通道剪枝示意图，通过优化裁剪后的输入激活与权重，最小化原始输出 Z 与近似输出 Ẑ 之间的误差](/assets/images/lec03_s66.png)

设某层输入激活矩阵为 $\mathbf{X} \in \mathbb{R}^{b \times c_i}$，权重转置矩阵为 $\mathbf{W}^T \in \mathbb{R}^{c_i \times c_o}$，原始输出 $\mathbf{Z} \in \mathbb{R}^{b \times c_o}$ 可按输入通道拆解为 $c_i$ 个秩-1 贡献项之和：

$$\mathbf{Z} = \mathbf{X}\mathbf{W}^T = \sum_{c=0}^{c_i - 1} \mathbf{X}_c \mathbf{W}_c^T$$

引入长度为 $c_i$ 的通道选择系数向量 $\boldsymbol{\beta}$（其中 $\beta_c = 0$ 表示裁剪第 $c$ 个输入通道），令 $N_c$ 为保留的非零通道上限，则回归剪枝问题可严格形式化为：

$$\arg\min_{\mathbf{W}, \boldsymbol{\beta}} \|\mathbf{Z} - \hat{\mathbf{Z}}\|_F^2 = \left\| \mathbf{Z} - \sum_{c=0}^{c_i - 1} \beta_c \mathbf{X}_c \mathbf{W}_c^T \right\|_F^2 \quad \text{subject to} \quad \|\boldsymbol{\beta}\|_0 \le N_c$$

![Lecture 3 Slide 69：回归剪枝的通道求和分解公式与交替求解策略（固定 W 求 β，固定 β 求 W）](/assets/images/lec03_s69.png)

该联合非凸优化问题采用**两步交替求解法**：
1. **固定 $\mathbf{W}$，求解 $\boldsymbol{\beta}$**：执行通道选择（通常将 $L_0$ 约束松弛为 $L_1$ 正则的 LASSO 回归求解稀疏 $\boldsymbol{\beta}$）；
2. **固定 $\boldsymbol{\beta}$，求解 $\mathbf{W}$**：在选定的活跃通道子集上，通过线性最小二乘更新保留权重 $\mathbf{W}$，以最小化输出重建误差 $\|\mathbf{Z} - \hat{\mathbf{Z}}\|_F^2$。

---

## 五、本讲总结与下节预告（Slides 70–71）

### 5.1 本讲核心内容回顾
- **什么是剪枝**：通过移除冗余突触与神经元，以带 $L_0$ 稀疏约束的优化降低模型参数量、计算量与访存能耗；
- **剪枝粒度谱系**：从细粒度非结构化、模式化（含 NVIDIA 2:4 稀疏）、向量级、卷积核级到通道级，权衡压缩率与硬件加速效率；
- **剪枝准则**：涵盖权重幅值（$L_1/L_2/L_p$）、BN 缩放因子、二阶泰勒展开（OBD）、零激活比例（APoZ）与逐层回归重建误差最小化。

### 5.2 下一讲（Lecture 04）预告
- 如何为每一层确定最优剪枝比例（含敏感度分析与自动化搜索 AMC）；
- 如何高效训练/微调剪枝后的稀疏网络；
- 不同剪枝粒度在系统软件与底层硬件上的加速支持。

### 5.3 课程参考文献（Slide 71）
1. *Model Compression and Hardware Acceleration for Neural Networks: A Comprehensive Survey* [Deng et al., IEEE 2020]
2. *Computing's Energy Problem (and What We Can Do About it)* [Horowitz, M., IEEE ISSCC 2014]
3. *Optimal Brain Damage* [LeCun et al., NeurIPS 1989]
4. *Learning Both Weights and Connections for Efficient Neural Network* [Han et al., NeurIPS 2015]
5. *Efficient Methods and Hardware for Deep Learning* [Han S., Stanford University]
6. *Peter Huttenlocher (1931–2013)* [Walsh, C. A., Nature 2013]
7. *Exploring the granularity of sparsity in convolutional neural networks* [Mao et al., CVPR-W]
8. *Accelerating Inference with Sparsity Using the NVIDIA Ampere Architecture and NVIDIA TensorRT*
9. *AMC: AutoML for Model Compression and Acceleration on Mobile Devices* [He et al., ECCV 2018]
10. *Learning Structured Sparsity in Deep Neural Networks* [Wen et al., NeurIPS 2016]
11. *Learning Efficient Convolutional Networks through Network Slimming* [Liu et al., ICCV 2017]
12. *Pruning Convolutional Filters with First Order Taylor Series Ranking* [Wang M.]
13. *Importance Estimation for Neural Network Pruning* [Molchanov et al., CVPR 2019]
14. *Network Trimming: A Data-Driven Neuron Pruning Approach towards Efficient Deep Architectures* [Hu et al., ArXiv 2017]
15. *Pruning Convolutional Neural Networks for Resource Efficient Inference* [Molchanov et al., ICLR 2017]
16. *Channel Pruning for Accelerating Very Deep Neural Networks* [He et al., ICCV 2017]
17. *ThiNet: A Filter Level Pruning Method for Deep Neural Network Compression* [Luo et al., ICCV 2017]
18. *SparseGPT: Massive Language Models Can be Accurately Pruned in One-Shot* [Elias Frantar, Dan Alistarh, ArXiv 2023]
