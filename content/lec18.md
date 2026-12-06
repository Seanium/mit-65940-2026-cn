本讲为 MIT 6.5940（TinyML and Efficient AI Computing）**Lecture 18：高效扩散模型 II（Diffusion Models Part II）**，由韩松教授（Song Han, MIT / NVIDIA）主讲。本讲承接上一讲对扩散模型基础、深度压缩自编码器（DC-AE）与混合线性注意力（如 SANA）的介绍，全面聚焦**扩散模型与视频生成模型的推理与长上下文优化**三大支柱：**稀疏化（Sparsity）**、**量化（Quantization）**与**蒸馏（Distillation）**，涵盖 MIT HAN Lab 多项前沿工作——Sparse VideoGen（SVG / SVG2）、Radial Attention、SVDQuant / Nunchaku、DeltaQuant、Quant VideoGen 与 AnyFlow。

---

## 1. 课程导览与整体路线（Slides 1–3）

本讲的视觉示例均由 MIT HAN Lab 的高效扩散模型 **SANA**（`https://sana-gen.mit.edu/`）生成（例如提示词 *"a cyberpunk cat with a neon sign that says 'MIT'"*）。

两讲扩散模型（Diffusion Models Part I & II）的完整知识路线如下：

- **扩散模型基础（Basics of Diffusion Modeling）**（Part I 已覆盖）
  - 去噪扩散模型（Denoising Diffusion Models）
  - 条件扩散模型（Conditional Diffusion Models）
  - 潜在扩散模型（Latent Diffusion Models）
- **高效架构（Efficient Architecture）**（Part I 已覆盖）
  - 深度压缩自编码器（Deep Compression Autoencoder）
  - 混合线性注意力（Hybrid Linear Attention）
  - 长上下文建模（Long Context）
- **推理优化（Inference Optimization）**（本讲核心）
  - **稀疏化（Sparsity）**：Sparse VideoGen、Sparse VideoGen2、Radial Attention
  - **量化（Quantization）**：SVDQuant / Nunchaku、DeltaQuant、Quant VideoGen
  - **蒸馏（Distillation）**：AnyFlow

---

## 2. 推理优化之一：视频扩散模型的注意力稀疏化（Slides 4–38）

### 2.1 视频扩散模型的计算瓶颈：3D 全注意力（Slides 4–8）

以 **HunyuanVideo**（*A Systematic Framework For Large Video Generative Models*）和 **Wan 2.1** 为代表的现代视频扩散 Transformer（DiT）中，**3D 全注意力（3D Full Attention）**是决定训练与推理开销的首要瓶颈。

设序列总长度为 $L$、隐藏层维度为 $d$，则序列长度可表示为：

$$
L = f \cdot s + t
$$

其中：
- $f$ 为潜在空间的帧数（number of latent frames）；
- $s$ 为每一帧包含的视觉 Token 数（token number of each frame）；
- $t$ 为文本提示词的 Token 长度（length of text prompt tokens）。

在当前最先进的视频扩散模型中，仅仅生成一段 **5 秒**的视频，其序列长度 $L$ 通常就超过 **70k**。由于标准全注意力复杂度为 $O(L^2 d)$，无论是训练还是推理阶段，性能都被 3D 全注意力牢牢卡死。

对 HunyuanVideo 与 Wan 2.1 的注意力权重图 $\mathrm{softmax}(Q K^\top / \sqrt{d})$ 进行可视化分析，可以归纳出**三条关键稀疏观测**：

1. **观测 1（块状结构）**：注意力图呈现出非常清晰的**块状模式（block-wise pattern）**。
2. **观测 2（时间局部性）**：**相邻帧（adjacent frames）**之间的注意力得分显著更高。
3. **观测 3（空间局部性）**：在同一帧块内部，**空间相邻的 Token** 具有更高的注意力权重。

---

### 2.2 Sparse VideoGen（SVG，ICML 2025）：时空稀疏化加速（Slides 9–17）

**论文**：*Sparse VideoGen: Accelerating Video Diffusion Transformers with Spatial-Temporal Sparsity*（ICML 2025）。

#### 核心洞察：两类稀疏注意力头（Slides 10–11）

视频 DiT 中的每一个注意力头都只呈现两种稀疏模式之一，从不需要完整的稠密注意力图：

- **空间头（Spatial Heads）**：主要关注**同一帧内部**的 Token；
- **时间头（Temporal Heads）**：主要关注**跨帧但处于相同空间位置**的 Token。

进一步分析表明：
- 每个视频扩散模型中都同时存在空间头和时间头；
- 空间头与时间头的分布比例会随着**模型、提示词（prompt）以及去噪时间步（denoising step）**动态变化；
- 为每个头匹配对应的稀疏模式后，在仅保留 **~30% 密度（density）** 时即可实现视觉无损生成（$\mathrm{PSNR} \approx 29$）。

#### 在线 Profiling 分类每个注意力头（Slide 12）

由于头类型随输入和去噪步动态变化，SVG 采用轻量级**在线 Profiling（Online Profiling）**机制：
- 对每个注意力头随机采样 **1% 的 Query**；
- 分别比较空间稀疏模式与时间稀疏模式相对于全注意力的均方误差（MSE），保留 **MSE 最低**的模式；
- 整个在线 Profiling 的总计算开销仅为 **~3%**。

#### 内存布局转换（Layout Transformation）（Slides 13, 16–17）

尽管时间头在数学上稀疏，但在默认的帧优先（frame-major）排布下，跨帧同一空间位置的 Token 在显存中是**跨步且非连续（strided and non-contiguous）**的，直接执行朴素稀疏注意力无法发挥 GPU 硬件效率。

SVG 提出 **Token 维度到帧优先的转置（token $\to$ frame-major transpose）**：
- 将时间维度的稀疏块重排为显存中**连续的稠密块（dense blocks）**，充分满足 GPU 合并访存与 Tensor Core 块计算需求；
- 该变换在数学上**完全等价**，不会引入任何生成质量损失；
- 性能实测表明，布局转换比朴素稀疏注意力快 **$1.7\times$**，并且在各种稀疏密度下紧贴理论加速上限。

#### 端到端性能与画质（Slides 14–15）

各项优化逐级叠加：
- 仅使用稀疏注意力即可获得 **$1.81\times$** 加速；
- 结合高效定制内核（Layout Transform Kernel）与 **FP8** 量化，在 **HunyuanVideo** 上实现 **$2.33\times$** 端到端加速；
- 在 **CogVideoX** 上实现 **$2.28\times$** 加速；
- 生成质量维持在 $\mathrm{PSNR} \approx 28\text{–}30$（视觉无损），在 MInference 会导致主体模糊的场景下依然保持锐利细节，且完全 **Training-free（免微调）**。

---

### 2.3 Sparse VideoGen2（SVG2，NeurIPS 2025）：语义感知重排稀疏注意力（Slides 18–26）

**论文**：*Sparse VideoGen2: Accelerate Video Generation with Sparse Attention via Semantic-Aware Permutation*（NeurIPS 2025）。

#### 动机：位置分块浪费了大部分算力（Slides 19–21）

在视频生成中，3D 注意力占总运行时间的 **$>80\%$**，但理论上只需保留其中 **13%** 的关键交互即可恢复 **95%** 的召回率（Recall）。通过 Oracle 上界分析发现，先前的 SVG 与 SpargeAttn 仍存在巨大的性能与精度空间：

- 传统基于**空间/时间位置**的分块方法会把真正重要的关键 Token 分散在不同的块中；
- 位置分块的有效算力利用率仅为 **27.9%**；
- 根本原因在于：**注意力的重要性由语义（semantics）决定，而非物理位置（position）**——语义相似的 Token 会在整个时空注意力图中彼此高度关注；
- 通过**语义感知置换（Semantic-Aware Permutation）**把分散的关键 Token 聚集到连续的块中，有效算力利用率跃升至 **86.6%**。

#### 算法设计：聚类重排 + Top-$p$ 簇选择 + 质心缓存（Slides 22–24）

1. **按语义聚类与重排（Cluster and Reorder by Meaning）**：
   - 在 $Q$ 和 $K$ 上运行 **k-means 聚类**，将语义相似的 Token 归入同一簇；
   - 将每个簇重排为一个连续的块；
   - 该置换操作在数学上**可证明无损**：注意力最终输出完全不变（$O' = O$）。
2. **动态 Top-$p$ 簇选择**：
   - 使用各簇的**质心（Centroids）**近似估计簇间注意力得分，估计开销 **$<1\%$**；
   - 采用 **Top-$p$** 策略仅保留累计概率权重足够大的簇，将注意力密度进一步降低最高 **$2.3\times$**；
   - 单一超参数 $p$ 即可平滑刻画质量-速度帕累托前沿（Pareto frontier），全面超越 SVG 与 SpargeAttn。
3. **定制内核与质心缓存（Centroid Cache）**：
   - **质心缓存**：跨去噪时间步复用聚类质心，无需每步重新初始化 k-means，使 k-means 耗时骤降 **$76\times$**；
   - **动态分块内核（Dynamic-block kernels）**：支持不等长聚类块直接计算，消除传统静态分块的 Padding 计算浪费。

#### 端到端实验与消融结论（Slides 25–26）

- **HunyuanVideo**：推理时间从 **30 分钟**缩短至 **13 分钟**（**$2.30\times$** 加速），$\mathrm{PSNR} = 30.5$；
- **Wan 2.1**：推理时间从 **30 分钟**缩短至 **16 分钟**（**$1.89\times$** 加速），$\mathrm{PSNR} = 25.8$；
- 生成帧在视觉上与稠密全注意力几乎无法区分。
- **消融实验**：在选取相同数量 Token 的前提下，对比“有无语义置换”，k-means 置换在所有稀疏密度下均大幅提升 Recall，并将无效计算浪费降低约 **36%**，是 SVG2 核心收益的直接来源。

---

### 2.4 Radial Attention（NeurIPS 2025）：面向长视频生成的 $O(n \log n)$ 能量衰减稀疏注意力（Slides 27–38）

**论文**：*Radial Attention: $O(n \log n)$ Sparse Attention with Energy Decay for Long Video Generation*（NeurIPS 2025）。

#### 统一观测：时空能量衰减（Slide 28）

将注意力图从时间与空间两个维度统一审视，可以发现明确的**时空衰减（Spatiotemporal Decay）**规律：
- **时间衰减（Fig b1）**：注意力得分随帧间时间距离增大而单调衰减；
- **空间衰减（Fig b2）**：在帧内部，注意力得分随空间 Token 距离增大而单调衰减。

#### 静态 $O(L \log L)$ 放射状掩码设计（Slides 29–32）

Radial Attention 将 SVG 逐头动态变化的掩码统一压缩为**单一静态的 $O(n \log n)$ 掩码**：
- **无需在线 Profiling**，可直接用于**免训练推理加速**、**训练加速**以及**超长视频生成**。
- **对角带划分（Bands of Diagonals）**：
  - 将整个帧级注意力矩阵沿主对角线划分为若干个对角带（bands）；
  - 中心对角带保留**全计算密度**；
  - 向外每推进一个对角带，其覆盖面积扩大为上一带的 **2 倍**，同时计算密度减半为上一带的 **$1/2$**；
  - 具体在每个帧块对角线上，仅计算其中央带状区域，计算密度的衰减直观体现为**帧块内部中央对角线宽度随帧距离指数衰减**。

**复杂度推导（Slide 32）**：
- 回顾序列长度 $L = f s + t$，在实际视频长度扩展场景下，每帧 Token 数 $s$ 与文本长度 $t$ 视为常数；
- 指数倍增的对角带总数为 $2\lceil \log_2(f) \rceil - 1$；
- 由于每个对角带覆盖面积加倍而计算密度减半，**每个对角带的计算量均保持为 $O(L)$**；
- 因此，Radial Attention 的总计算复杂度为次二次的：

$$
\mathcal{O}(L \log L)
$$

#### 轻量 LoRA 微调实现 $4\times$ 长视频扩展与实验结果（Slides 33–38）

- **可训练性**：Radial Attention 掩码完全可微且可训练。仅需在 **1 个 H100 GPU 节点**上进行约 **20 小时**的 **LoRA 微调**，即可将视频生成长度扩展至原来的 **$4\times$**；由于注意力聚焦于核心时空交互，训练效率极高。
- **默认长度**：直接作为免训练（Training-free）稀疏方案提供推理加速（Slides 34–35）。
- **$4\times$ 长视频生成对比（Slides 36–37）**：

| 模型与配置 | Vision Reward | 训练开销（GPU Hours） | 推理延迟（s） | 相对提升 |
| :--- | :---: | :---: | :---: | :--- |
| Original HunyuanVideo | 0.037 | — | 2895 s | 基线 |
| HunyuanVideo + LoRA + Dense Attention | 0.133 | 746 GPU Hours | 2895 s | 质量提升，耗时不变 |
| **HunyuanVideo + LoRA + Radial Attention** | **0.134** | **171 GPU Hours（少 $4.4\times$）** | **781 s（快 $3.7\times$）** | 训练省 $4.4\times$，推理快 $3.7\times$ |
| Original Wan2.1 14B | 0.134 | — | 717 s | 基线 |
| Wan2.1 14B + LoRA + Dense Attention | 0.133 | — | 717 s | — |
| **Wan2.1 14B + LoRA + Radial Attention** | **0.165** | — | **355 s（快 $2.0\times$）** | 质量更高且推理快 $2.0\times$ |

> 注：Slide 36 展示的 4 倍长视频测试提示词为一位充满活力的骑行者在金色阳光树荫小道骑复古自行车、镜头逐渐拉近展示车把与车铃细节及远方公园湖泊的场景；Slide 37 为阳光后院中金毛犬从安静摇尾到突然跃起转圈奔跑的场景。

- **风格 LoRA 无缝融合（Slide 38）**：Radial Attention LoRA 可直接与任意风格 LoRA（Style LoRA）组合叠加，即插即用地生成**定制风格的长视频**（$\text{Style LoRA} + \text{Radial Attention LoRA} = \text{长定制风格视频}$）。

---

## 3. 推理优化之二：扩散模型低比特量化（Slides 39–72）

### 3.1 硬件 Roofline 与 W4A4 量化的必要性（Slides 40–42）

#### NVIDIA Blackwell FP4 与计算受限特性（Slide 40）

新一代 NVIDIA **B200（Blackwell）** 硬件引入原生 **FP4 Tensor Core**，峰值算力达到 FP8 Tensor Core 的 2 倍、FP16/BF16 的 4 倍：

| 精度类型（NVIDIA B200） | 峰值算力（PetaFLOPS） | 峰值乘加吞吐（PetaMACS） |
| :--- | :---: | :---: |
| **FP4 Tensor Core** | **18 PetaFLOPS** | **9 PetaMACS** |
| FP8 / INT8 | 9 PetaFLOPS | 4.5 PetaMACS |
| FP16 / BF16 | 4.5 PetaFLOPS | 2.25 PetaMACS |

从 Roofline 模型（横轴：计算强度 MACs/Number，纵轴：性能 PetaMACS）对比 `FP16×FP16`、`INT8×INT8`、`INT4×FP16` 与 `INT4×INT4` 可以得到两个关键系统结论：
- **扩散模型即使在 Batch Size = 1 时也高度处于算力受限（Compute-Bounded）区域**（区别于 LLM Decode 阶段的访存带宽受限）；
- 因此，**仅权重量化（Weight-Only Quantization，如 W4A16 / `INT4×FP16`）无法加速扩散模型的计算吞吐**——必须同时量化权重和激活（**W4A4**，即 `INT4×INT4` 或 `FP4×FP4`）才能解锁硬件 4-bit Tensor Core 算力！

#### 为什么 W4A4 量化极具挑战？（Slides 41–42）

![Lecture 18 Slide 41：PixArt-Σ 上 W4A4 量化的视觉退化对比——FP16 基线（Image Reward 0.931） vs 朴素 4-bit 量化（-1.12，画面严重崩坏） vs 平滑量化（0.508，仍有明显噪点与色彩失真）](/assets/images/lec18_s41.png)

如 Slide 41 所示，在 PixArt-$\Sigma$ 上执行 4-bit 权重和激活量化时：
- **FP16 基线**：Image Reward 为 **0.931**（海滩云景与达利风格螃蟹沙拉画面清晰细腻）；
- **朴素 W4A4 量化（Naïve Quantization）**：Image Reward 暴跌至 **-1.12**，图像彻底崩坏为彩色噪点；
- **仅使用平滑（Smoothing）**：Image Reward 恢复至 **0.508**，但海滩纹理和主体边缘仍存在显著噪点与伪影。

Slide 42 通过权重 $|W|$ 与输入激活 $|X|$ 的通道分布图揭示了根源：**权重和激活中同时存在极端的离群值（Massive Outliers）**（例如输入激活 $|X|$ 峰值可达 $10$，权重 $|W|$ 峰值可达 $2$），导致 4-bit 仅有 16 个离散量化级别时，绝大部分正常数值被挤压到极少数几个量化档位中，出现严重的**低有效比特（Low Effective Bits）**问题。

---

### 3.2 SVDQuant（ICLR 2025 Highlight）与 Nunchaku 推理引擎（Slides 43–54）

**论文**：*SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models*（ICLR 2025 Highlight）。

#### 第一步：使用平滑（Smoothing）汇聚离群值（Slides 44–49）

借鉴 SmoothQuant 的思路，先利用逐通道缩放因子将激活中的离群值迁移到权重上（$X \to \hat{X}$，$W \to \hat{W}$）：
- 随着平滑强度逐步加大（Slides 44–49 的动态演示），输入激活 $|\hat{X}|$ 的峰值从 **$10 \to 9.5 \to 9 \to 2.5 \to 2$**，通道分布变得极其平坦，**激活变得易于 4-bit 量化**；
- 但硬币的另一面是，权重 $|\hat{W}|$ 的峰值从 **$2 \to 3.6 \to 4.5$**（在真实模型权重分组统计中，权重最大值甚至飙升至接近 **20**），出现了**更多、更大的权重离群值**，导致权重变得**更难量化**。

#### 第二步：利用 16-bit 低秩分支吸收权重离群值（Slides 50–51）

既然激活离群值已被集中迁移到了平滑后的权重 $\hat{W}$ 中，SVDQuant 对 $\hat{W}$ 执行奇异值分解（SVD），提取秩为 **$r = 32$** 的低秩主成分：

$$
\hat{W} = \underbrace{L_1 L_2}_{\text{16-bit 低秩分支（无需量化）}} + \underbrace{(\hat{W} - L_1 L_2)}_{\text{残差矩阵 } R \text{（4-bit 量化）}}
$$

核心效果：
- **低秩分支 $L_1 L_2$（$\text{rank} = 32$）保持 16-bit 高精度计算**，由于其秩极小，额外参数量与计算量微乎其微，却精准吸收了 $\hat{W}$ 中的几乎所有大幅值离群值；
- **仅对残差矩阵 $R = \hat{W} - L_1 L_2$ 进行 4-bit 量化**：从 Slide 51 的分布图可见，残差 $| \hat{W} - L_1 L_2 |$ 的量化峰高从 $4.5$ 断崖式降至 **$0.05$**（真实分布最大值从 ~20 回落到 $< 2$），离群值数量和幅值均大幅缩减，使得**激活 $\hat{X}$ 与残差权重 $R$ 两者同时易于 4-bit 量化**！

#### 第三步：Nunchaku 算子融合引擎（Slide 52）

如果在 GPU 上朴素地分开执行低秩分支与 4-bit 主分支，会导致严重的**额外显存读写（Memory Access）开销**。为此，作者设计了专用推理引擎 **Nunchaku**，利用两个分支的输入输出共享特性实施**两阶段内核融合**：

- **Fused Kernel 1（共享输入 $\hat{X}$）**：将**输入激活在线量化（Quantize：$\hat{X} \to Q_{\hat{X}}, s_{\hat{X}}$）**与**低秩下投影（Down Proj.：$\hat{X} L_1$）**融合成一个核函数，只需从 HBM 读取一次高精度激活 $\hat{X}$；
- **Fused Kernel 2（共享输出）**：将 **4-bit 矩阵计算（$s_{\hat{X}} s_R Q_{\hat{X}} Q_R$）**与**低秩上投影（Up Proj.：$(\hat{X} L_1) L_2$）及其逐元素累加（$\oplus$）**融合成一个核函数，在片上寄存器/共享内存直接完成结果融合写回，彻底消除中间输出矩阵的 HBM 读写。

实测单层算子延迟对比（Slide 52）：
- **Naïve 非融合实现**：4 个独立内核耗时累计约 **461 μs**（包含 Quantize、Down Proj.、4-bit Compute、Up Proj. 四个阶段，分别占约 7 / 17 / 150 / 287 μs）；
- **Nunchaku 融合实现**：Fused Kernel 1（**22 μs**）+ Fused Kernel 2（**300 μs**）= **322 μs**，实现 **$1.43\times$** 算子级延迟加速（降低低秩分支额外开销达 $1.4\times$ 以上）。

#### 画质与端到端效率评估（Slides 53–54）

![Lecture 18 Slide 53：SVDQuant 与 SOTA 量化方法（NF4、ViDiT-Q、朴素 INT4）在 FLUX.1-dev 与 PixArt-Σ 上的生成画质、LPIPS、显存与端到端延迟对比](/assets/images/lec18_s53.png)

在 **FLUX.1-dev（25 步）** 和 **PixArt-$\Sigma$（20 步）** 上的对比结果（Slide 53）：

| 模型与量化方法 | 精度格式 | LPIPS ($\downarrow$) | DiT 显存占用 | 端到端延迟（E2E） |
| :--- | :---: | :---: | :---: | :---: |
| FLUX.1-dev BF16 | W16A16 | 0（参考） | 22.7 GiB | 111.7 s |
| NF4（QLoRA, NeurIPS 2023） | W4A16 | 0.272 | 6.9 GiB（少 $3.3\times$） | 38.6 s（快 $2.9\times$） |
| Naïve INT4 | W4A4 | 0.322 | 6.3 GiB（少 $3.6\times$） | 12.5 s（快 $8.9\times$） |
| **SVDQuant INT4** | **W4A4** | **0.223** | **6.5 GiB（少 $3.5\times$）** | **12.9 s（快 $8.7\times$）** |
| PixArt-$\Sigma$ FP16 | W16A16 | 0（参考） | — | — |
| ViDiT-Q（ICLR 2025） | W4A8 | 0.573 | — | — |
| Naïve INT4 | W4A4 | 0.762 | — | — |
| **SVDQuant INT4** | **W4A4** | **0.323** | — | — |

在多平台 GPU 上的单步推理延迟与模型体积实测（Slide 54）：

| 评估指标 | BF16 (W16A16) | NF4 (W4A16) | SVDQuant INT4 / NVFP4 (W4A4) | 提升倍数 |
| :--- | :---: | :---: | :---: | :---: |
| 模型大小（GiB） | 22.2 | 5.8（$3.8\times$） | **6.1** | 缩小 **$3.6\times$** |
| DiT 推理显存（GiB） | 22.7 | 6.9（$3.3\times$） | **6.5** | 减少 **$3.5\times$** |
| 单步延迟 · Desktop RTX 4090（ms） | 657 | 660（无加速） | **218（INT4）** | **$3.0\times$** |
| 单步延迟 · Laptop RTX 4090（ms） | 4382 | 1320（$3.3\times$） | **433（INT4）** | **$10.1\times$** |
| 单步延迟 · Desktop RTX 5090（ms） | 484 | — | **162（NVFP4）** | **$3.0\times$** |

> 注：Laptop RTX 4090（16 GB 显存）在运行 22.7 GiB 的 BF16 模型时被迫触发 CPU Offloading 导致延迟暴涨至 4382 ms；SVDQuant W4A4 既消除 Offloading 又释放 4-bit 算力，从而实现惊人的 **$10.1\times$** 端到端单步加速。Desktop RTX 5090 上原生 **NVFP4** 进一步将单步延迟压低至 162 ms。

---

### 3.3 DeltaQuant（CVPR 2026）：面向视频扩散模型的 4-bit 时空差分平滑（Slides 59–65）

**论文**：*DeltaQuant: 4-bit Video Diffusion Models with Spatiotemporal Delta Smoothing*（CVPR 2026）。

*(注：原讲义 Slides 55–58 为空白模板占位页。)*

#### 瓶颈转移：稀疏与量化注意力之后，线性层重回主导（Slide 59）

以 **Wan2.2（72K Tokens）** 为例，统计单次推理的 BF16 等效浮点运算量（PetaFLOPs）：
- **原始 BF16**：Attention 占 **9.75 PF（80.9%）**，Linear 占 **2.24 PF（18.6%）**，Other 占 0.066 PF；
- **加入 Radial Attention + SageAttention 后**：总计算量缩减 **$3.51\times$**，Attention 骤降至 **1.14 PF（33.1%）**，此时 **Linear 层占比飙升至 65.0%（2.24 PF）**，重新成为绝对性能瓶颈；
- **再叠加 DeltaQuant**：将 Linear 层计算量压缩至 **0.59 PF**，在此基础上再加速 **$1.91\times$**，累计实现 **$6.70\times$** 计算量削减！

#### 为何传统静态平滑在视频扩散中失效？（Slide 61）

![Lecture 18 Slide 61：视频扩散中激活离群值随去噪时间步剧烈漂移——基于 timestep=0 校准的固定平滑因子在 timestep=20 处反而诱发新的离群值与低有效比特问题](/assets/images/lec18_s61.png)

如 Slide 61 所示：
- 在视频扩散模型中，**激活通道幅值与离群值位置随去噪时间步（timestep）剧烈变化**（例如 `timestep = 0` 时峰值达 32 且集中在特定通道，而 `timestep = 20` 时峰值变为 8 且高幅值通道完全迁移）；
- 传统方法（如 SmoothQuant / SVDQuant 的静态平滑）只能为权重固化**唯一一组永久平滑缩放因子（permanent smoothing scale）**；
- 如果按 `timestep = 0` 校准平滑因子，虽然能将 `timestep = 0` 压平（幅值 $\le 4$，易于量化），但应用到 `timestep = 20` 时反而会在原本正常的通道上制造出**新的离群值（harder to quantize）**，导致其他通道有效比特严重不足。

#### DeltaQuant 核心思想：时空差分分解（Slides 62–63）

DeltaQuant 与 SVDQuant 形成了优美的**权重-激活对偶（Duality）**：
- **SVDQuant（针对权重）**：$16\text{-bit 权重} \approx \text{高精度低秩权重} + \text{低精度（4-bit）残差权重}$；
- **DeltaQuant（针对激活）**：利用视频特征高度的**时空局部相似性**，分解为

$$
16\text{-bit 激活 Tokens} \approx \text{高精度核心 Token（Core Token）} + \text{低精度（4-bit）差分 Tokens（Delta Tokens）}
$$

具体三步流水线（Slide 63）：
1. **3D 时空分块（Reshape into 3D Cubes）**：按时空邻近性将激活重排为 $K$ 个 3D 立方体（Tiles），形状为 $X \in \mathbb{R}^{K \times (t h w) \times C_i}$；
2. **提取高精度均值 Core Token**：计算每个 3D 立方体的均值向量 $\bar{X} = \mathrm{mean}(X) \in \mathbb{R}^{K \times C_i}$，吸收该局部时空区域共有的通道级离群值，并用高精度 $Q_{\text{high}}(\bar{X})$ 保持；
3. **4-bit 量化差分残差 Delta Tokens**：计算各 Token 相对所属立方体均值的差值 $\tilde{X} = X - \bar{X} \in \mathbb{R}^{N \times C_i}$，并采用低比特 $Q_{\text{low}}(\tilde{X})$ 量化。

Slide 63 给出了一组直观数值示例：原始 3D 立方体内的激活在三个通道上分别围绕 $-10.0, 5.0, 20.0$ 波动（跨通道动态范围极大），减去均值 Core Token 后，所有差分值 $\tilde{X}$ 瞬间收缩至 $[-1.2, +0.6]$ 的微小对称区间内，极大降低了 4-bit 量化误差。

#### 视频画质与端到端效率（Slides 64–65）

- **视觉保真度（Slide 64）**：在 Wan2.2 27B/28B 上（提示词：东京塔下花园中金色与黑曜石鳞片相间的蓝眼奇幻虎形守护兽），DeltaQuant W4A4 的感知失真指标 $\mathrm{LPIPS} = \mathbf{0.316}$，优于 SVDQuant（$0.334$）。
- **显存与延迟（Slide 65）**：
  - **模型体积**：从 26.6 GiB（BF16）缩减至 9.2 GiB（**$2.9\times$** 缩减；GGUF 4 为 8.2 GiB，$3.3\times$）；
  - **DiT 推理显存**：从 61.3 GiB（BF16）缩减至 26.8 GiB（**$2.3\times$** 缩减；GGUF 4 为 24.5 GiB，$2.5\times$）；
  - **720p 单步延迟**：BF16 基线 **96.3 s**（GGUF 4 原生 OOM）；仅叠加 Radial+Sage（BF16\*）为 63.4 s（仅 $1.5\times$）；GGUF 4\* 为 35.8 s（$2.7\times$）；**DeltaQuant\* 降至 21.1 s（$4.6\times$ 加速）**；
  - **480p 单步延迟**：BF16 基线 **48.2 s**，BF16\* 为 44.6 s，GGUF 4\* 为 13.2 s（$3.7\times$），**DeltaQuant\* 降至 6.7 s（$7.2\times$ 加速）**；
  - **全栈组合极限**：将 DeltaQuant 与少步蒸馏（Few-Step Distillation）及高效注意力联合部署，最终达成 **$112\times$** 端到端视频生成加速！

---

### 3.4 Quant VideoGen（ICML 2026）：面向自回归长视频生成的 2-Bit KV-Cache 量化（Slides 66–72）

**论文**：*Quant VideoGen: Auto-Regressive Long Video Generation via 2-Bit KV-Cache Quantization*（ICML 2026）。

#### 挑战：原始视频 KV-Cache 极难压缩到 2-Bit（Slide 67）

在自回归长视频生成中，KV-Cache 显存随生成时长线性暴涨，但直接进行超低比特量化会彻底失效：
- **Key 激活幅值可达 $\sim 10^2$**，由少数离群通道主导；
- 缓存分布极不规则，使用统一缩放因子（shared scale）会浪费大量精度；
- 朴素 INT2 量化直接崩坏：例如 LLM 经典 2-bit KV 量化方法 **KIVI** 的 PSNR 跌至 **21.6**。

#### 两阶段免训练方案（Slides 68–70）

Quant VideoGen 提出一套完全 **Training-free（无需校准数据）** 的 2-bit 量化流水线，可将量化误差从 $10^2$ 压低三个数量级至 $10^{-1}$：

1. **语义感知平滑（Semantic-Aware Smoothing，Slide 69）**：
   - 使用 **k-means** 按语义将相似的 Token 聚类分组；
   - 每个 Token 减去所在簇的**质心（Centroid）**；
   - KV 缓存分布瞬间变得规则紧凑，数值幅值塌缩至零附近。
2. **渐进式残差量化（Progressive Residual Quantization，Slide 70）**：
   - 由粗到细逐级对量化残差执行再量化（iterative residual quantization）；
   - 仅第一级残差量化即可将 MSE 降低 **$5.83\times$**；
   - 每一级捕获更精细的视觉细节，提供连续可调的质量-显存权衡（quality-memory trade-off）。

#### 显存节省、误差降幅与延迟开销（Slides 71–72）

- **显存压缩 $7\times$，质量近乎无损**：
  - **LongCat-Video**：KV-Cache 显存从 **34 GB $\to$ 5 GB**，PSNR 高达 **28.7**（远超 KIVI 的 21.6）；
  - **HY-WorldPlay**：KV-Cache 显存从 **21 GB $\to$ 4 GB**；
  - 使得 **8B 规模自回归视频模型可在单张 RTX 4090 上流畅运行**。
- **量化误差与计算开销**：
  - 语义感知平滑将 Key-cache 误差降低 **$6.93\times$（INT2） / $7.08\times$（INT4）**，Value-cache 误差降低 **$2.62\times$（INT2） / $2.65\times$（INT4）**；
  - 由于平滑聚类只需执行一次并在多步中摊销，总延迟开销 **$< 4\%$**。

---

## 4. 推理优化之三：视频扩散模型的任意步流映射蒸馏（Slides 73–83）

![Lecture 18 Slide 73：课程进度切换至推理优化第三支柱——蒸馏（Distillation），右侧展示 SANA 生成的赛博朋克猫 MIT 霓虹牌样例](/assets/images/lec18_s73.png)

### 4.1 AnyFlow：基于在线策略流映射蒸馏的任意步视频扩散模型（Slides 74–82）

**论文**：*AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation*。

#### 痛点：为什么步数越多反而画质越差？（Slides 75–76）

- **现有瓶颈（Slide 75）**：传统一致性蒸馏（Consistency-distilled）视频模型在推理时呈现出反直觉的退化——在极少步数（如 4 步）早早达到峰值后，随着测试时采样步数（NFE）增加，生成质量反而**持续下降**；而 **AnyFlow** 能够随步数增加单调提升，忠实追踪教师模型的 ODE 轨迹。
- **核心转变（Slide 76）**：从“端点映射”转向“任意时间跃迁映射”：
  - 一致性模型总是把任意时刻 $z_t$ 直接投影到终点 $z_0$，然后再重新加噪进入下一步，反复投影-重加噪引入严重误差累积；
  - **流映射（Flow Map）**直接学习任意两个时刻 $t \to r$ 之间的状态跃迁 $z_t \to z_r$，天然支持**任意步数（Any-Step）**生成。

#### 两阶段训练配方与捷径反向模拟（Slides 77–79）

1. **阶段 1：前向流映射训练（Forward Flow Map Training，Slide 77）**：
   - 采用 **MeanFlow** 目标函数，将预训练扩散模型转化为时间跃迁算子；
   - 使用 **LoRA 学生模型**在教师数据上学习转移映射；
   - 采用 **无雅可比向量积（JVP-free）** 公式化设计，完美适配大规模 **FSDP** 分布式训练扩展。
2. **用流映射为 Rollout 抄近道（Shortcut the Rollout，Slide 78）**：
   - 反向模拟（Backward Simulation）将完整的 Euler 采样 Rollout 分解为若干段捷径跃迁（例如直接用流映射跳过 $T \to t$ 和 $r \to 0$）；
   - 无论目标推理步数预算（Step Budget）是多少，训练成本都保持恒定一致。
3. **阶段 2：在线策略蒸馏（On-Policy Distillation，Slide 79）**：
   - 学生模型先执行自回归/多步自主展开（Self-Rollout）；
   - 随后利用 **分布匹配蒸馏（DMD, Distribution Matching Distillation）**，通过对比**真实速度场（Real Velocity Field）**与**伪造速度场（Fake Velocity Field）**对学生生成的 Rollout 打分并匹配教师分布；
   - 有效消除离散化误差（Discretization Error）与曝光偏差（Exposure Bias）。

#### 统一性、精度表现与可继续微调优势（Slides 80–82）

- **大一统架构（Slide 80）**：AnyFlow 是唯一同时支持**因果架构（Causal）**、**双向架构（Bidirectional）**以及**任意步推理（Any-Step）**的蒸馏方案，单一流映射配方可无缝覆盖 **1.3B 至 14B** 参数规模。
- **快时够好，慢时更优（Slide 81）**：**AnyFlow-FAR** 在 **4 NFE** 下达到 **84.05** 分，在 **32 NFE** 下进一步提升至 **84.41** 分，不仅超越 **Krea-Realtime-14B（83.25）**，而且在所有基线饱和甚至退化时独一无二地保持随步数提升。
- **蒸馏后依然保留可微调能力（Distilled, Yet Still Fine-Tunable，Slide 82）**：
  - AnyFlow 的 4-NFE 流映射学生模型在蒸馏完成后，依然可以在**机器人操控（Robotics）**与**自动驾驶（Driving）**等全新领域数据上继续微调，成功纠正机械臂姿态与运动轨迹误差；
  - 相比之下，Self-Forcing 等既有蒸馏方法在蒸馏后无法通过继续微调适配新领域。

---

## 5. 本讲总结（Slide 83）

![Lecture 18 Slide 83：扩散模型两讲完整知识体系总结——基础建模、高效架构、长上下文与推理优化三大方向（稀疏、量化、蒸馏）](/assets/images/lec18_s83.png)

至此，MIT 6.5940 关于**高效扩散模型（Part I & II）**的完整技术版图全部串联完毕：
1. **扩散模型基础**：去噪扩散、条件生成、潜在空间扩散；
2. **高效架构与长上下文**：深度压缩自编码器（DC-AE）、混合线性注意力（SANA）与长序列视频建模；
3. **推理优化三驾马车**：
   - **稀疏化**：Sparse VideoGen（时空头在线 Profiling + 布局转置）$\to$ Sparse VideoGen2（语义 k-means 置换 + Top-$p$ + 质心缓存）$\to$ Radial Attention（统一静态 $O(L \log L)$ 时空衰减掩码，支持 $4\times$ 长视频微调）；
   - **量化**：SVDQuant / Nunchaku（平滑 + 16-bit 低秩分支吸收权重离群值 + 双核融合实现 W4A4）$\to$ DeltaQuant（3D 时空立方体均值 Core Token + 4-bit Delta Token 破解跨步激活漂移）$\to$ Quant VideoGen（语义减质心 + 渐进残差实现 2-bit KV-Cache）；
   - **蒸馏**：AnyFlow（MeanFlow JVP-free 流映射 + 捷径反向模拟 + On-Policy DMD，兼得任意步单调增益、因果/双向统一与下游继续微调能力）。
