本讲为 MIT 6.5940（TinyML and Efficient AI Computing，2026 秋季）第 16 讲《Vision Transformer》完整讲义精译（原版讲义 `Lec16-Vision-Transformers.pdf`，共 110 页，主讲：韩松教授 / MIT HAN Lab，封面配图由 SANA 生成）。课程系统涵盖三大核心板块：**Vision Transformer（ViT）基础**、**高效 ViT 及其加速技术（窗口注意力、线性注意力、稀疏注意力）**，以及**面向视觉 Token 生成的自回归图像生成系统（VQ 离散化、并行自回归解码 LPD、下一尺度自回归 VAR 与混合自回归 HART）**。

---

## 一、课程大纲与全景（Slides 1–3）

本讲围绕视觉 Transformer 从**感知（Perception）**到**生成（Generation）**的效率瓶颈与架构演进展开：

1. **Vision Transformer（ViT）基础**：图像分块（Patchify）、线性投影与标准 Transformer 编码器。
2. **高效 ViT 与加速技术**：
   - **窗口注意力（Window Attention）**：Swin Transformer 及其移位窗口机制；
   - **线性注意力（Linear Attention）**：EfficientViT 多尺度线性注意力与 EfficientViT-SAM；
   - **稀疏注意力（Sparse Attention）**：SparseViT 窗口激活剪枝与资源受限搜索。
3. **自回归图像生成（Autoregressive Image Generation）**：
   - **自回归建模基础**：联合分布分解与向量量化（Vector Quantization, VQ）；
   - **高效架构与并行自回归（Parallelized Autoregressive）**：LPD（Locality-aware Parallel Decoding，ICLR 2026 Oral）；
   - **下一尺度自回归（Next-Scale Autoregressive）**：VAR（NeurIPS 2024）与混合连续-离散自回归 HART（ICLR 2025）。

---

## 二、Vision Transformer（ViT）基础（Slides 4–8）

### 2.1 将二维图像转化为图像块（Patch）序列（Slides 4–6）

经典工作 *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale*（Dosovitskiy et al., 2021）首次将标准 NLP Transformer 直接应用于图像识别，核心步骤是将二维 RGB 图像切分为不重叠的图像块序列，**每个 Patch 即对应一个视觉 Token**。

以讲义中的具体尺寸为例：

- **输入图像尺寸**：$96 \times 96 \times 3$（高 $H=96$、宽 $W=96$、通道数 $C=3$）；
- **图像块尺寸（Patch Size）**：$32 \times 32$；
- **视觉 Token 数量**：
  $$N = \frac{96}{32} \times \frac{96}{32} = 3 \times 3 = 9$$
- **单个原始 Token 维度（展平后）**：
  $$D_{\text{in}} = 3 \times 32 \times 32 = 3072$$
- **Patch 线性投影层（Linear Projection / Patch Embedding）**：将 $D_{\text{in}} = 3072$ 映射至 ViT 的隐藏层维度 $D_{\text{out}} = 768$，该投影层的参数量为：
  $$\#\text{Parameters} = 3072 \times 768 = 2{,}359{,}296 \approx 2.36\text{M}$$

### 2.2 标准 Transformer 编码器与模型变体（Slides 7–8）

将得到的 Patch 嵌入序列加上位置编码（以及用于分类的 `[CLS]` Token）后，直接输入**标准 Transformer Encoder**（由多头自注意力 MSA、前馈网络 FFN、层归一化 LayerNorm 与残差连接构成）。

**常见模型变体与命名规范**：

- **Patch Size 可选配置**：$2, 4, 8, 16, 32, \dots$（Patch 越小，空间粒度越细，Token 数量 $N$ 呈平方级暴增）；
- **命名规则**：模型规模与 Patch 尺寸组合表示，例如 **`ViT-L/16`** 表示采用 $16 \times 16$ Patch 尺寸的 ViT-Large 模型。

---

## 三、高分辨率密集预测的需求与计算挑战（Slides 9–16）

### 3.1 高分辨率对密集预测任务至关重要（Slides 10–11）

在诸多关键视觉场景中，低分辨率输入会丢失精细边界与小目标信息，高分辨率密集预测不可或缺：

1. **医学图像分割（Medical Image Segmentation）**（Slide 10）：器官、病灶与微血管的精细像素级勾画高度依赖高分辨率特征图。
2. **自动驾驶语义分割（Autonomous Driving）**（Slide 11）：在 Cityscapes 数据集上，使用 NVIDIA Jetson AGX Orin（TensorRT、FP16、Batch Size = 1）实测对比：

| 模型架构 | Cityscapes mIoU | 实测帧率（Jetson AGX Orin, TRT FP16, BS=1） |
| :--- | :---: | :---: |
| **SegFormer** | $82.4$ | $1.6\text{ FPS}$ |
| **EfficientViT** | **$82.7$** | **$21.8\text{ FPS}$（提速 $13.6\times$）** |

### 3.2 核心瓶颈：ViT 在高分辨率下的二次方复杂度爆炸（Slide 12）

讲义定量展示了两项关键矛盾：

- **精度断崖**：在 Cityscapes 上，低分辨率输入与高分辨率输入之间存在显著的 mIoU 鸿沟（Low-Res 约 $68\text{--}70$ vs High-Res 约 $74+$），因为细节与远距离小物体在低分辨率下直接消失；
- **算力爆炸**：随着输入分辨率从 $224^2 \to 1024^2 \to 2048^2$ 提升，CNN 的计算量（GMACs）仅随像素数线性增长，而标准 ViT 由于全局自注意力的二次方复杂度，计算量急剧飙升至约 **$5000\text{ GMACs}$（5K GMACs）**，在边缘端乃至云端均难以实时部署。

### 3.3 典型高分辨率基础模型：Segment Anything（SAM）（Slides 13–16）

*Segment Anything*（Kirillov et al., 2023）代表了高分辨率视觉基础模型的里程碑，其三大核心特性为：

1. **可提示图像分割（Promptable Image Segmentation）**：支持点（Point）、框（Box）、粗掩码（Mask）与文本提示，通过 **Mask Decoder 中的交叉注意力（Cross-Attention）**实现图像嵌入与多模态提示特征的融合；
2. **歧义感知设计（Ambiguity-Aware Design）**：面对单个点提示可能对应的局部/整体多义性（如“剪刀手柄” vs “整把剪刀”），一次输出多个层级掩码并附带 IoU 置信度评分；
3. **自动化数据引擎（Automatic Data Engine）**：通过人工辅助 $\to$ 半自动 $\to$ 全自动三阶段闭环，构建了包含 1100 万张图像与 10 亿个高质量掩码的 **SA-1B** 数据集。

但原始 SAM 采用重型 ViT-H 作为 $1024 \times 1024$ 图像编码器，推理开销极大，成为后续高效 ViT 改造的首要目标。

---

## 四、高效 ViT 加速技术 I：窗口注意力（Window Attention）（Slides 17–21）

代表工作：**Swin Transformer: Hierarchical Vision Transformer using Shifted Windows**（Liu et al., 2021）。

### 4.1 局部窗口注意力与层级下采样（Slide 18）

- **核心思想**：不再对全图所有 Token 执行全局自注意力，而是将特征图划分为固定大小（例如 $7 \times 7$）的局部非重叠窗口，**仅在每个窗口内部计算自注意力**；
- **线性复杂度**：由于每个窗口内的 Token 数量 $M^2$（如 $49$）为常数，总计算复杂度随图像分辨率（总 Token 数 $N$）退化为**线性复杂度** $O(N \cdot M^2 \cdot d)$；
- **层级结构（Hierarchical）**：借鉴 CNN 金字塔设计，逐阶段对特征图进行下采样（Patch Merging），自然产生多尺度特征图。

### 4.2 跨窗口信息交互瓶颈与移位窗口（Shifted Windows）（Slides 19–20）

- **缺陷（Slide 19）**：固定窗口划分导致相邻窗口之间**完全没有信息交换（No cross-window information exchange）**，感受野被锁死在局部窗口内；
- **解决方案（Slide 20）**：引入**移位操作（Shift Operation）**，在连续的两个 Transformer Block 中交替使用：
  - 第 $l$ 层：**常规窗口划分（Window Attention, W-MSA）**；
  - 第 $l+1$ 层：**移位窗口划分（Shifted Window Attention, SW-MSA）**，将窗口网格向右下平移半个窗口步长，使原本分属不同窗口的边界 Token 落入同一新窗口内，从而高效建立跨窗口连接。

### 4.3 实验结果（Slide 21）

Swin Transformer 在 ImageNet 分类上取得了优于标准 ViT 的精度，且因其层级多尺度特征与线性计算复杂度，可直接作为通用视觉骨干网络无缝赋能**目标检测（Object Detection）**与**语义/实例分割（Image Segmentation）**等下游密集预测任务。

---

## 五、高效 ViT 加速技术 II：线性注意力与 EfficientViT（Slides 22–36）

代表工作：**EfficientViT: Multi-Scale Linear Attention for High-Resolution Dense Prediction**（Cai et al., ICCV 2023）与 **EfficientViT-SAM**（Zhang et al., CVPR 2024 ELVM Workshop）。

### 5.1 用 ReLU 线性注意力替代 Softmax 注意力（Slides 24–25）

传统 Softmax 自注意力中，查询矩阵 $Q \in \mathbb{R}^{n \times d}$、键矩阵 $K \in \mathbb{R}^{n \times d}$、值矩阵 $V \in \mathbb{R}^{n \times d}$ 之间的相似度函数为非线性指数函数：

$$\operatorname{Sim}(Q, K) = \exp\!\left(\frac{Q K^T}{\sqrt{d}}\right)$$

由于存在 $\exp(\cdot)$ 非线性耦合，必须先计算 $Q K^T \in \mathbb{R}^{n \times n}$，再与 $V \in \mathbb{R}^{n \times d}$ 相乘，导致计算与访存复杂度均为 $O(n^2)$。

EfficientViT 采用硬件极其友好的 **ReLU 线性注意力（ReLU Linear Attention）**，将非线性相似度替换为可分解的线性核函数：

$$\operatorname{Sim}(Q, K) = \operatorname{ReLU}(Q)\,\operatorname{ReLU}(K)^T$$

此时，利用**矩阵乘法的结合律（Associative Property）** $(AB)C = A(BC)$，调整矩阵乘法顺序（Slide 25）：

$$\big(\operatorname{ReLU}(Q)\,\operatorname{ReLU}(K)^T\big)\,V = \operatorname{ReLU}(Q)\,\big(\operatorname{ReLU}(K)^T V\big)$$

- 先计算 $\operatorname{ReLU}(K)^T V$：矩阵维度 $(d \times n) \times (n \times d) \to (d \times d)$，计算量为 $O(n d^2)$；
- 再用 $\operatorname{ReLU}(Q)$ 左乘该 $d \times d$ 聚合矩阵：矩阵维度 $(n \times d) \times (d \times d) \to (n \times d)$，计算量为 $O(n d^2)$；
- 最后按行归一化缩放（Scale，对应 $\operatorname{ReLU}(Q)\sum_j \operatorname{ReLU}(K_j)^T$）。

由此，关于 Token 数量 $n$ 的计算复杂度由 $O(n^2)$ 降至**线性复杂度 $O(n)$**，且完全消除了硬件低效的 Softmax 指数规约算子与 $n \times n$ 注意力矩阵显存占用。

### 5.2 线性注意力的“没有免费午餐”问题与 EfficientViT 模块设计（Slides 26–28）

#### 核心缺陷（Slides 26–27）

ReLU 线性注意力并非没有代价：

1. **注意力分布不够尖锐（Flat Attention Distribution）**：与 Softmax 指数放大形成尖锐峰值不同，ReLU 线性注意力的归一化注意力分数非常平缓——这使其**擅长捕捉全局上下文（Global Context）**，但**不擅长提取局部精细信息（Local Information）**；
2. **缺乏多尺度学习能力（Lacks Multi-Scale Learning Ability）**。

在 ImageNet Top-1 准确率对比中，直接将 Softmax Attention（约 $78.4\%$）替换为裸 ReLU Linear Attention（约 $77.0\%$）会出现明显的**精度鸿沟（Acc gap）**。

#### EfficientViT 模块解法（Slide 28）

如何在不损失线性效率的前提下彻底弥合精度鸿沟？EfficientViT 在两个子层协同增强局部与多尺度表征：

1. **多尺度线性注意力（Multi-Scale Linear Attention）**：
   - 将线性投影得到的原始 $Q, K, V$ 分为多条尺度支路；
   - 主支路直接执行 ReLU Linear Attention（小物体/细粒度）；
   - 其余支路先通过轻量级 **深度卷积（DWConv，如 $3\times 3$、$5\times 5$）+ $1\times 1$ 分组卷积（1×1 GConv）** 聚合邻近 Token，生成多尺度 $Q/K/V$ Token（覆盖大物体/粗粒度上下文），再执行 ReLU Linear Attention；
   - 最后将所有尺度的输出沿通道拼接（Concat, `C`），经线性层融合输出。
2. **FFN + 深度卷积（FFN + DWConv）**：
   - 在前馈网络（FFN）中嵌入 $3 \times 3$ 深度卷积，以极低的 MACs 开销进一步增强模型的局部空间特征提取能力。

经过上述改进，**EfficientViT Module** 在 ImageNet Top-1 上完全追平并反超了 Softmax Attention 基线。

### 5.3 EfficientViT 实测结果：图像分类与语义分割（Slides 29–30）

![Lecture 16 Slide 29：EfficientViT-L 在 ImageNet 图像分类上的精度-效率帕累托前沿对比。左图为 NVIDIA Jetson AGX Orin 推理延迟（ms）对比，右图为 NVIDIA A100 GPU 吞吐量（image/s）对比，相比 FasterViT 等基线实现高达 4.2× 加速，全面超越 EfficientNetV2、ConvNeXt、Swin、CoAtNet 与 MobileViTV2。](/assets/images/lec16_s29.png)

- **图像分类（ImageNet Top-1，Slide 29）**：如上图所示，EfficientViT-L 系列在 **Jetson AGX Orin 端侧延迟（ms）** 与 **A100 GPU 吞吐量（image/s）** 两个维度均占据显著的帕累托最优前沿——在同等高精度区间（约 $85.6\%$ Top-1 Acc）下，A100 吞吐量较 FasterViT 等强基线实现高达 **$4.2\times$ 加速**，并全面领先 EfficientNetV2、ConvNeXt、Swin、CoAtNet 与 MobileViTV2。
- **语义分割（Cityscapes，Slide 30）**：在涵盖移动端、边缘端与云端的三类异构硬件上，相比 SegFormer 与 SegNeXt 均实现稳定且显著的加速：

| 评测硬件平台 | 对比基线（Cityscapes mIoU 76–84 区间） | EfficientViT 最高加速比 |
| :--- | :--- | :---: |
| **移动 CPU（Qualcomm Snapdragon 8 Gen 1，延迟单位 s）** | SegFormer / SegNeXt | **$5.8\times$ speedup** |
| **边缘 GPU（NVIDIA Jetson AGX Orin，延迟单位 ms）** | SegFormer / SegNeXt | **$2.8\times$ speedup** |
| **云端 GPU（NVIDIA A100，延迟单位 ms）** | SegFormer / SegNeXt | **$1.7\times$ speedup** |

### 5.4 EfficientViT-SAM：无损加速 Segment Anything 48.9 倍（Slides 31–36）

将 EfficientViT 应用于高分辨率基础模型 SAM（$1024 \times 1024$ 输入）：

1. **架构替换**：用 **EfficientViT** 替换 SAM 原本笨重的 ViT-H 图像编码器，保留轻量化 Prompt Encoder 与 Mask Decoder；
2. **两阶段高效训练（Slide 32）**：
   - **第一阶段（知识蒸馏）**：将原始 SAM 图像编码器的特征输出蒸馏至 EfficientViT 图像编码器；
   - **第二阶段（端到端微调）**：在完整的 **SA-1B** 数据集（1100 万张图像、10 亿个高质量掩码）上对整个模型进行端到端联合训练。
3. **实测表现（Slides 33–36）**：在 **Box Mode（框提示）**、**Point Mode（点提示）** 以及 **Everything Mode（全景分割）** 下均保持与原版 SAM 持平甚至略优的分割精度，同时实现高达 **$48.9\times$ 的吞吐加速**。

---

## 六、高效 ViT 加速技术 III：稀疏注意力与 SparseViT（Slides 37–43）

代表工作：**SparseViT: Revisiting Activation Sparsity for Efficient High-Resolution Vision Transformer**（Chen et al., CVPR 2023）。

### 6.1 核心动机：稀疏高分辨率 vs 稠密低分辨率（Slide 38）

在算力预算固定时，高分辨率视觉感知面临一个根本选择：**是用“稠密低分辨率”还是“稀疏高分辨率”？**
视觉场景存在极强的空间冗余（大面积天空、路面、墙面背景几乎不含判别信息），降低分辨率会无差别毁掉前景小目标细节；而保留高分辨率并仅对不重要的局部区域引入**激活稀疏性（Activation Sparsity）**，能把有限算力精准聚焦在前景目标上。

### 6.2 SparseViT 三步框架（Slides 39–41）

1. **Step I：非均匀稀疏度的窗口激活剪枝（Window Activation Pruning with Non-Uniform Sparsity，Slide 39）**：
   - 以 Window Attention 的**窗口（Window）为粒度**进行结构化激活剪枝（丢弃低响应/低信息量的背景窗口，跳过其自注意力与 FFN 计算），对 GPU 硬件高度友好，避免非结构化细粒度剪枝的访存不规则开销；
   - 允许不同网络层拥有**非均匀（Non-Uniform）的稀疏率**，因为浅层特征、中层特征与深层语义层对空间剪枝的敏感度截然不同。
2. **Step II：稀疏感知自适应训练（Sparsity-Aware Adaptation，Slide 40）**：
   - 类似 Once-for-All / 弹性网络思路，训练阶段随机采样不同稀疏配置，使网络权重能够自适应任意激活稀疏度，避免剪枝后精度骤降。
3. **Step III：资源受限搜索（Resource-Constrained Search，Slide 41）**：
   - 在给定硬件延迟预算（Latency Budget）下，利用进化搜索/代理评估自动搜寻最优的逐层窗口稀疏率分配方案。

### 6.3 下游任务与动态稀疏掩码可视化（Slides 42–43）

- **下游评测（Slide 42）**：在 **3D 目标检测（3D Object Detection）** 与 **2D 实例分割（2D Instance Segmentation）** 等高分辨率密集任务上均取得显著的精度-延迟帕累托提升；
- **不同延迟预算下的稀疏掩码可视化（Slide 43）**：对比 `24ms` 与 `19ms` 两个延迟预算可见，模型自动将剪枝集中在天空、地面、建筑背景等冗余窗口，同时在预算收紧至 `19ms` 时依然完整保留行人、车辆、关键前景物体所在的高分辨率窗口。

---

## 七、自回归图像生成基础（Slides 44–49）

### 7.1 从感知到生成：判别式 ViT 与生成式自回归模型（Slide 45）

视觉 Transformer 统一了视觉理解与视觉生成的底层表示（视觉 Token）：

- **判别式模型（ViT）**：视觉 Token 序列 $\longrightarrow$ 类别标签（Visual Tokens $\to$ Class Labels）；
- **生成式模型（Autoregressive Models）**：类别标签/条件提示 $\longrightarrow$ 视觉 Token 序列（Class Labels $\to$ Visual Tokens）。

自回归 Transformer 采用“输入 Token、输出下一 Token（Next Token Prediction）”范式：输入序列 `[s], 1, 2, 3, 4, 5`，逐步预测目标序列 `1, 2, 3, 4, 5`，并在每个位置计算交叉熵损失（Loss）。

### 7.2 联合分布分解与扫描顺序（Slide 46）

引用 MIT 6.S978 *Deep Generative Models*（Kaiming He, 2024）：自回归模型通过条件概率链式法则将图像 Token 的联合分布分解为条件分布的乘积：

$$p(x_1, x_2, \dots, x_N) = \prod_{i=1}^{N} p(x_i \mid x_1, x_2, \dots, x_{i-1})$$

这种分解必须依赖一个**预定义的顺序（Predefined Order）**，传统视觉自回归模型通常采用从左到右、从上到下的**光栅扫描顺序（Raster Order）**。

### 7.3 用向量量化（VQ）离散化视觉 Token（Slides 47–48）

连续的图像 Patch 难以直接套用语言模型的离散词表交叉熵预测。**向量量化（Vector Quantization, VQ）**（Slide 47）架起了桥梁：

1. **VQ Encoder** 将输入图像 $x$ 编码为连续特征图 $z_e$（连续视觉 Token）；
2. **码本查表（Codebook Lookup）**：在离散码本 $\{e_0, e_1, \dots, e_{K-1}\}$ 中为每个连续向量寻找欧氏距离最近的码本向量，得到离散整数索引 $z$ 与量化后向量 $z_q$；
3. **VQ Decoder** 将量化后的离散向量序列 $z_q$ 解码重构为图像 $x'$。

通过 VQ，二维图像被压缩为离散的码本索引序列，使自回归 Transformer 能像建模自然语言 Token 一样建模图像。

#### 深度联系：VQ 码本是 Deep Compression 的广义推广（Slide 48）

韩松教授特别指出了 VQ 与其经典工作 **Deep Compression**（Han et al., ICLR 2016 Best Paper Award）的数学同源性（“Reborn of Deep Compression”）：

- **Deep Compression 中的标量 K-Means 量化**：将 32-bit 浮点权重矩阵（如 `2.09, -0.98, 1.48, ...`）聚类到 4 个标量质心（`0: -1.00, 1: 0.00, 2: 1.50, 3: 2.00`），用 2-bit 整数索引表存储最近质心编号，并通过聚合簇内梯度微调质心；
- **自回归视觉生成中的向量 K-Means 量化（VQ）**：从“**最近标量质心查表**”推广到“**最近向量查表（Closest Vector Lookup）**”——用单个整数索引（如 `0, 2, 3, 0, 1, 3`）代表整个高维连续特征向量（码本向量 $V_0, V_1, V_2, V_3$），而非单个标量权重。

### 7.4 核心痛点：顺序生成的推理延迟瓶颈（Slide 49）

标准自回归模型必须**逐个 Token 串行解码（Sequential Token-by-Token Prediction）**——生成一张高分辨率图像往往需要数百至数千次串联前向推理，推理速度极其缓慢。以下两节将系统介绍如何让自回归视觉生成大幅提速。

---

## 八、并行自回归建模：LPD（Locality-aware Parallel Decoding）（Slides 50–83）

代表工作：**Locality-aware Parallel Decoding for Efficient Autoregressive Image Generation**（ICLR 2026 Oral）。

### 8.1 打破固定输入-输出耦合：灵活并行自回归建模（Slides 52–66）

#### 光栅顺序自回归的根本约束（Slides 52–58）

在传统光栅自回归 Transformer（`(a) Raster Order Autoregressive Modeling`）中，输入-输出结构被死死绑定，**每个 Token 同时纠缠（Entangle）了两种角色**：

1. **通过隐藏状态提供上下文（Provide Context via hidden states）**；
2. **通过输出 Logits 执行下一位生成（Enable Generation via output logits）**。

例如：第 0 步输入条件 `<C>` 输出 Token `1`；第 1 步输入 `1` 输出 `2`；第 2 步输入 `2` 输出 `3`……由于一步输入只能触发紧邻下一位置的单次输出，既无法自由改变生成顺序，也无法在同一推理步并行吐出多个目标 Token。

#### 解耦范式：位置查询 Token（Position Query Tokens）（Slides 59–66）

LPD 提出 **灵活并行自回归建模（`(b) Flexible Parallelized Autoregressive Modeling`）**，将两种角色彻底解耦：

- **上下文由已生成的输入 Token 提供（Context via input tokens）**；
- **待生成位置的预测由专门的“位置查询 Token（Position Query Tokens，记为 `P1, P2, ..., P6`）”触发（Generation via Position Query Tokens）**。

以讲义中 9 格图像的逐步演示为例：

- **Step 0**：输入条件 `<C>` 与查询 `P4` $\longrightarrow$ 模型在 `P4` 位置输出图像 Token `4`（`<C>` 不产生预测）；
- **Step 1**：将已生成的图像 Token `4` 作为新上下文送入，并同时附带两个位置查询 `P3, P5` $\longrightarrow$ 模型在单步内**并行预测**出图像 Token `3` 和 `5`；
- **Step 2**：将图像 Token `3, 5` 送入作为上下文，同时附带三个位置查询 `P1, P2, P6` $\longrightarrow$ 模型在单步内**并行预测**出图像 Token `1, 2, 6`。

借助位置查询 Token，自回归 Transformer 获得了**任意生成顺序**与**任意并行度**的完全灵活性。

### 8.2 训练与推理的系统机制（Slides 67–73）

#### 训练期：专用注意力掩码（Specialized Attention Mask，Slides 68–71）

为了在单次前向中并行训练多步上下文与多组位置查询，LPD 设计了双规则注意力掩码（以讲义提问“位置查询 `P2` 可以关注哪些 Token？”为例）：

1. **上下文注意力（Context Attention）**：允许当前 Token 关注所有**过去已经生成的上下文 Token**（包括条件 `<C>` 与先前步骤产生的真实图像 Token，如 `4, 3, 5`）；
2. **查询注意力（Query Attention）**：**同一步内的位置查询 Token 彼此互相可见（Mutual Visibility）**（如 `P2` 可见同属第 2 步的 `P1, P2, P6`），但**对未来所有步骤的 Token 不可见（Invisible to future tokens）**，从而防止信息泄露并确保后续步骤仅以真实采样出的图像 Token 为条件。

#### 推理期：融合前向传播（Fused Forward Pass，Slides 72–73）

推理阶段，每个解码步将两项操作合并到**一次融合前向传播（Fused Forward Pass）**中执行：

- **编码（Encoding）**：将上一步刚采样生成的真实图像 Token 编码并写入 **KV-Cache**（例如：已生成 Token `3 + 5` $\to$ 写入 KV-Cache）；
- **解码（Decoding）**：将当前步的所有位置查询 Token 一并送入，结合 KV-Cache 直接输出各自的预测 Logits（例如：Position Query Tokens `P1 + P2 + P6` $\to$ 并行输出 Logits），且查询 Token 自身的 KV 在该步结束后**无需**污染后续上下文缓存。

### 8.3 如何选择生成顺序与并行度：局部性感知排序（Slides 74–77）

#### 关键观察：视觉自回归注意力的强空间局部性（Slide 75）

对 LlamaGen-XL 的注意力图可视化表明，图像 Token 生成时的注意力权重高度集中在**空间邻近区域（Strong Spatial Locality）**。

#### 现有并行顺序为何失效（Slide 76）

- **光栅顺序并行（Raster Order）**：同一步内并行生成彼此紧邻的连续 Token $\longrightarrow$ **步内互依赖极强（High mutual dependency within each step）**，彼此看不到对方采样结果极易产生局部冲突与伪影；
- **随机顺序并行（Random Order）**：许多待生成 Token 距离已有上下文非常遥远 $\longrightarrow$ **条件约束过弱（Weak conditioning）**，导致生成质量大幅下降。

#### LPD 的两条局部性设计原则（Two Locality Principles，Slide 77）

为了在极高并行度下维持最高图像质量，LPD 的生成顺序必须同时满足两条空间几何原则：

1. **原则一：与已生成上下文的高邻近度（High proximity to previously generated tokens）**——确保每个待预测位置周围都有充足的近邻已知 Token 提供强条件约束；
2. **原则二：同一步并发生成 Token 之间的低邻近度（Low proximity among concurrently generated tokens）**——将同一解码步内并行预测的 Token 在二维平面上尽量分散开，最小化它们之间的条件互依赖。

### 8.4 LPD 实验结果与可视化（Slides 78–83）

- **相较光栅 Next-Token Prediction（NTP）的加速（Slide 79 & Slide 81）**：
  - ImageNet $256 \times 256$：**提速 $13\times$**；
  - ImageNet $512 \times 512$：**提速 $21\times$**；
  - Text-to-Image（文生图）$1024 \times 1024$：**提速 $61\times$**。
- **相较先前并行自回归模型的加速（Slide 80）**：在 `350M`、`700M`、`1.4B` 参数规模下，对比 PAR、RandAR、ARPG，LPD（20 步与 32 步）在保持更低 FID 的同时实现 **$3.4\times\text{--}4.2\times$ 加速**（Batch Size = 1）。

![Lecture 16 Slide 82：LPD 图像生成可视化与 XL 模型定量对比。左侧上方展示类条件生成与零样本局部编辑/外绘样例，下方展示多样化文生图（T2I）样例；右侧柱状图对比 1.4B/XL 规模下各并行 AR 模型：LPD-XL 将 FID 降至 1.92（优于 PAR-XL 2.61、RandAR-XL 2.25、ARPG-XL 2.10），同时单图延迟降至 0.66s，较 ARPG-XL（1.71s）提速 2.6×，较 PAR-XL（4.79s）提速 7.3×。](/assets/images/lec16_s82.png)

如图（Slide 82）所示，在 XL 规模模型上，LPD-XL 的各项定量指标全面领先：

| 模型（XL 规模） | FID $\downarrow$ | 单图生成延迟（s, BS=1）$\downarrow$ | 相对 LPD-XL 延迟倍数 |
| :--- | :---: | :---: | :---: |
| **PAR-XL** | $2.61$ | $4.79\text{ s}$ | $7.26\times$ |
| **RandAR-XL** | $2.25$ | $2.78\text{ s}$ | $4.21\times$ |
| **ARPG-XL** | $2.10$ | $1.71\text{ s}$ | $2.59\times$（LPD 快 $2.6\times$） |
| **LPD-XL（ours）** | **$1.92$** | **$0.66\text{ s}$** | **$1.00\times$** |

---

## 九、下一尺度自回归建模：VAR（Visual Autoregressive Modeling）（Slides 84–94）

代表工作：**Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction**（Tian et al., NeurIPS 2024）。

### 9.1 范式变革与 Stage 1：多尺度残差量化 VQVAE（Slides 85–86）

VAR 将自回归的基本单位从“下一个 Token（Next-Token）”重新定义为“**下一个分辨率尺度（Next-Scale Prediction）**”，天然契合人类“先勾勒整体轮廓、再逐级细化纹理”的由粗到细视觉规律。

![Lecture 16 Slide 86：VAR 第一阶段——多尺度残差量化 VQVAE 编码流程。图像先经 VAE 编码为特征图 f，随后由粗到细逐尺度下采样并量化为离散 Token 图 r_1 到 r_K；每个尺度重构其贡献并上采样后从 f 中减去，使 f 仅保留尚未编码的剩余细节（残差），供更细尺度继续编码。](/assets/images/lec16_s86.png)

如 Slide 86 所示，Stage 1 训练多尺度 VQVAE（为 Stage 2 提供真值 Token 序列）的编码流程如下：

1. 将输入图像编码为连续潜空间特征图 $f$；
2. 由粗到细依次遍历每一个尺度 $k = 1, 2, \dots, K$：
   - 将当前残差特征图 $f$ 下采样（Shrink）至尺度 $k$，并利用共享码本量化为离散 Token 图 $r_k$；
   - 将 $r_k$ 查表重构回特征图、上采样（Scale back up）回全分辨率，并从 $f$ 中减去；
   - 更新后的 $f$ 仅保留先前粗尺度未能捕获的**剩余细节（Residual）**，传递给下一个更细尺度；
3. 所有尺度的 Token 图集合 $\{r_1, r_2, \dots, r_K\}$ 即构成该图像的多尺度离散 Token 表示。

简而言之：**$f$ 是尚未编码的剩余残差，$r_k$ 则是第 $k$ 步捕获的当前尺度残差。**

### 9.2 VAR 多尺度残差量化完整手算示例（Slides 87–93）

为直观理解多尺度残差量化机制，讲义给出了一个完整的 $2 \times 2$ 玩具数值推导（Slides 87–92）并与真实 $256 \times 256$ 配置对照（Slide 93）：

#### 步骤 0：设定（Slide 87）

- 潜空间特征图 $F$（$2 \times 2$ 空间位置，1 通道标量）：
  $$F = \begin{bmatrix} 2 & 4 \\ 6 & 8 \end{bmatrix}$$
- 共享码本（Shared Codebook，5 个标量值）：`0: -3`, `1: -1`, `2: +1`, `3: +3`, `4: +5`；
- 尺度序列：$1 \times 1 \to 2 \times 2$；简化假设：标量特征、重复上采样（Repeat Upsampling）、恒等重构变换（Identity Transform）。

#### 步骤 1：Scale 1（$1 \times 1$）下采样求均值并量化（Slide 88）

- 初始残差 $E_0 = F$；
- 对 $E_0$ 下采样至 $1 \times 1$（求平均）：$(2 + 4 + 6 + 8) / 4 = 5$；
- 在共享码本中查最近值：$+5 \leftrightarrow \text{Token ID } 4$，得到 $1 \times 1$ Token 图：
  $$r_1 = [4]$$

#### 步骤 2：重构 Scale 1 贡献并相减得残差（Slide 89）

- 查表 $r_1 = [4] \to [5]$，重复上采样至 $2 \times 2$ 得粗尺度贡献 $\Delta F_1$，从 $F$ 中减去：
  $$E_1 = F - \Delta F_1 = \begin{bmatrix} 2 & 4 \\ 6 & 8 \end{bmatrix} - \begin{bmatrix} 5 & 5 \\ 5 & 5 \end{bmatrix} = \begin{bmatrix} -3 & -1 \\ +1 & +3 \end{bmatrix}$$

#### 步骤 3：Scale 2（$2 \times 2$）逐位置量化残差（Slide 90）

- 对 $E_1$ 的每个空间位置查共享码本最近值（`-3 -> 0`, `-1 -> 1`, `+1 -> 2`, `+3 -> 3`），得 $2 \times 2$ Token 图：
  $$r_2 = \begin{bmatrix} 0 & 1 \\ 2 & 3 \end{bmatrix}$$

#### 步骤 4：输出与重构（Slides 91–92）

- **编码输出**：$\{r_1, r_2\}$，共 $1 + 4 = 5$ 个离散 Token ID（每个 ID 结合共享码本及其尺度/位置解释）；
- **解码重构**：在全分辨率上查表并将各尺度贡献直接相加：
  $$\hat{F} = \Delta F_1 + \Delta F_2 = \begin{bmatrix} 5 & 5 \\ 5 & 5 \end{bmatrix} + \begin{bmatrix} -3 & -1 \\ +1 & +3 \end{bmatrix} = \begin{bmatrix} 2 & 4 \\ 6 & 8 \end{bmatrix} = F$$
  （注：精确零误差还原仅为本玩具示例的特例；真实高维连续向量量化通常会残留一定重构误差。）

#### 从玩具示例到真实 VAR（$256 \times 256$）配置对照（Slide 93）

| 维度 | 讲义玩具示例 | 标准 VAR（$256 \times 256$ 图像） |
| :--- | :--- | :--- |
| **潜空间特征图 $F$** | $2 \times 2 \times 1$ | $16 \times 16 \times 32$ |
| **共享码本（Codebook）** | $5$ 个标量值 | $4{,}096$ 个向量，每个维度为 $32$ |
| **尺度网格边长序列** | $1 \times 1 \to 2 \times 2$（共 2 级） | $1, 2, 3, 4, 5, 6, 8, 10, 13, 16$（共 10 级） |
| **单尺度贡献映射** | 重复上采样 / 恒等映射 | 上采样 + 可学习卷积变换（Upsample + learned transform） |
| **图像重构** | 精确还原 $F$ | 累加各尺度潜空间贡献 $\to$ 图像解码器（Image Decoder） |

### 9.3 Stage 2：VAR Transformer 训练与块级因果掩码（Slide 94）

![Lecture 16 Slide 94：VAR 第二阶段——基于多尺度 Token 序列的因果 Transformer 训练框架。以条件起始 Token [S] 开头，每步输入为累计最高分辨率特征图 f 下采样（或词嵌入上插值）至当前尺度 h_k×w_k 的表征，并行预测整个尺度的 h_k×w_k 个离散 Token r_k 并计算交叉熵损失；右侧展示分块因果注意力掩码（Block-wise causal mask），例如尺度 1、2、3 对应总序列长度 L = 1² + 2² + 3² = 14，第 k 阶段仅能看见第 1 至 k-1 阶段以及本阶段内部。](/assets/images/lec16_s94.png)

如 Slide 94 所示，Stage 2 训练 VAR Transformer 的核心机制为：

- **起始条件**：`[S]` 为携带类别或条件信息的起始 Token；
- **每步输入**：最高分辨率 $h_K \times w_K$ 的累计特征图 $f$ 下采样（或由上一尺度词嵌入经上插值 `word embedding and up-interpolation` 生成）至当前分辨率 $h_k \times w_k$；
- **每步输出**：单次前向**并行预测当前尺度的全部 $h_k \times w_k$ 个离散 Token $r_k$**，训练目标为标准的交叉熵损失（Cross-Entropy）；
- **块级因果注意力掩码（Block-wise Causal Mask）**：第 $k$ 阶段（Stage $k$）的所有 Token 彼此之间允许**全双向注意**，同时只能看见历史阶段 $1, 2, \dots, k-1$ 的 Token，对更细的未来尺度完全屏蔽。以 3 尺度 $(1\times 1, 2\times 2, 3\times 3)$ 为例，总序列长度为 $L = 1^2 + 2^2 + 3^2 = 14$。

---

## 十、混合自回归 Transformer：HART（Slides 95–109）

代表工作：**HART: Efficient Visual Generation with Hybrid Autoregressive Transformer**（Tang et al., ICLR 2025）。

### 10.1 VAR 的核心瓶颈：纯离散 Tokenizer 的重构质量上限（Slides 95–96）

尽管 VAR 极大加快了自回归速度，但讲义在 $256 \times 256$、$512 \times 512$ 与 $1024 \times 1024$ 分辨率下的可视化对比（Slides 95–96）揭示了一个根本瓶颈：**纯离散 VQ Tokenizer 存在严重的信息量化损失，导致重构图像在眼睛、毛发、文字等高频细节上出现明显失真**，远不如连续型 Tokenizer（如 MAR 采用的 KL-16 VAE）的重构上限。

### 10.2 核心洞察：连续 Token = 离散 Token + 残差 Token（Slides 98–102）

HART 提出将视觉信息自然拆解为两部分（Slide 98）：

$$\text{Continuous Tokens} = \underbrace{\text{Discrete Tokens}}_{\text{整体构图与全局结构（Big Picture）}} + \underbrace{\text{Residual Tokens}}_{\text{高频精细纹理：眼睛、发丝等（Fine Details）}}$$

#### 混合图像分词器（Hybrid Image Tokenization，Slides 99–102）

- **结构设计**：复用冻结（❄）的 Visual Encoder 与 VQ Quantizer，仅微调（🔥）Visual Decoder；
- **双路径统一**：若直接跳过 VQ Quantizer，该编码器即退化为连续型 Tokenizer；将连续特征减去所有尺度离散 Token 上采样累加后的和，即得到连续型的**残差 Token（Residual Tokens）**，交由轻量化残差扩散模块建模；
- **关键工程技巧——50%/50% 双分布解码器训练（Slides 101–102）**：
  - 在 **Tokenizer 训练阶段**：以 **50% 概率送入纯离散潜变量**、**50% 概率送入连续潜变量**来共同训练 Visual Decoder；
  - 在 **图像生成解码阶段**：**100% 送入连续潜变量**（离散预测之和 + 残差扩散预测），以逼近连续 Tokenizer 优越的重构上界（continuous rFID）。
  - **为何必须同时在离散与连续潜变量上训练解码器？（核心思考）**：残差扩散不可能做出零误差的完美预测，因此推理时“离散和 + 预测残差”所构成的潜变量实际落在**纯离散分布与纯连续分布之间的过渡地带**。若解码器只见过 100% 完美的连续潜变量，推理期带有残差预测误差的潜变量就会变成 **OOD（Out-of-Distribution，分布外输入）**，导致最终解码画质严重崩坏！

### 10.3 混合生成架构：可扩展分辨率自回归 + 残差扩散（Slides 103–105）

HART 的生成器由两大轻量协同模块构成：

1. **离散分支：可扩展分辨率自回归 Transformer（Scalable-Resolution AR Transformer，Slides 103–104）**：
   - **文本条件注入**：支持高分辨率文生图，采用**将冻结 LLM 编码的文本 Token 直接前置拼接（Prepending）到视觉 Token 序列前**的方式；相比 AdaLN 或 Cross-Attention 具有更高的参数效率。HART 注意力掩码中，文本 Token 内部全双向可见，各尺度视觉 Token 对文本全可见且相互保持块级因果掩码；
   - **分辨率可扩展性**：将官方 VAR 中的所有**绝对位置编码（Absolute PE）替换为相对位置编码（Relative PE）**，使其支持平滑的分辨率外推与插值。讲义对比显示：从 $256\text{px}$ 微调 4000 步扩展至 $512\text{px}$ 时，官方 VAR 出现明显结构撕裂，而 HART 能够自然生成高度逼真的 $512\text{px}$ 与 $1024\text{px}$ 图像。
2. **连续残差分支：轻量化残差扩散（Residual Diffusion MLP，Slide 105）**：
   - 在最后一步，仅使用一个极轻量的逐 Token **MLP 扩散头**，以自回归 Transformer 隐藏状态与离散 Token 累加和为条件，对随机噪声 $\epsilon$ 进行少量去噪步，预测出连续的残差 Token，与离散 Token 之和相加即可输入混合解码器生成高保真图像。

### 10.4 HART 对比扩散模型：4.5×–9.6× 吞吐优势与端侧部署（Slides 106–109）

#### 为什么 HART 比扩散模型快得多？（Slide 106）

- **扩散模型（Diffusion Models）**：必须在**最高分辨率**上反复运行完整的重型 Transformer 达 $T$ 步（通常 $T = 20$ 步以上），总 MACs 极高；
- **HART**：仅需 $10\text{--}14$ 个多尺度采样步，且**只有最后一步在最高分辨率上计算**，前面绝大多数步骤均在极低分辨率网格上运行，总 MACs 断崖式下降！

#### 定量吞吐与质量基准对比（Slides 106–107）

![Lecture 16 Slide 107：HART 1024×1024 高分辨率生成样例与扩散模型定量对比。右下角柱状图展示在 1024px 分辨率下，HART 取得了最高的 CLIP Score（29.1），同时吞吐量达到 2.23 img/s，相比 PixArt-Sigma（0.29 img/s）提速 7.7×，相比 SD3-Medium（0.40 img/s）提速 5.6×，相比 SD-XL（0.49 img/s）与 FLUX-schnell（0.50 img/s）提速约 4.5×。](/assets/images/lec16_s107.png)

综合 Slide 106 与 Slide 107 的完整基准数据：

| 模型 | $512\text{px}$ 吞吐量（img/s） | $1024\text{px}$ 吞吐量（img/s） | $1024\text{px}$ CLIP Score $\uparrow$ |
| :--- | :---: | :---: | :---: |
| **PixArt-Sigma** | $1.1$ | $0.29$ | $27.6$ |
| **Playground-v2.5** | $1.7$ | $0.49$ | — |
| **SD3-Medium** | — | $0.40$ | $27.8$ |
| **SD-XL** | $2.1$ | $0.49$ | $28.6$ |
| **FLUX-schnell** | — | $0.50$ | $28.1$ |
| **HART（MIT HAN Lab）** | **$10.6$（最高 $9.6\times$）** | **$2.23$（$4.5\times\text{--}7.7\times$）** | **$29.1$** |

- **定性对比（Slide 108）**：在复杂叙事、人像摄影、大场景航拍（如 Big Sur 悬崖海浪）等多组提示词下，HART 的画质与文本对齐度媲美甚至超越 SD-XL、PixArt-$\Sigma$ 与 Playground v2.5；
- **端侧交互部署（Slide 109）**：HART 可在搭载 **RTX 4090 Mobile GPU 的笔记本电脑**上以实时交互速度流畅运行。

---

## 十一、本讲总结与下讲预告（Slide 110）

本讲完整梳理了视觉 Transformer 的高效化演进脉络：

- **ViT 基础**：二维图像分块序列化的核心范式与高分辨率二次方算力墙；
- **高效判别式 ViT 三大加速支柱**：窗口注意力（Swin）、多尺度 ReLU 线性注意力（EfficientViT / EfficientViT-SAM）与窗口激活稀疏（SparseViT）；
- **高效生成式自回归视觉系统**：VQ 离散化（Deep Compression 思想的向量化演进）、局部性感知并行解码（LPD）、多尺度残差下一尺度预测（VAR）以及连续-离散混合自回归（HART）。

**下讲预告（Lecture 17）**：深入高效扩散模型（Diffusion Models）的采样加速、蒸馏与系统优化。
