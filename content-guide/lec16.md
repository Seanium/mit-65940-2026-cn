在前面四讲（Lectures 12–15）中，我们从系统底层剖析了大语言模型（LLM）的计算瓶颈与加速方案。进入第 16 讲，视野从一维文本 Token 转向二维乃至高分辨率视觉世界：**当图像、视频进入 Transformer 后，视觉 Token 数量 $N$ 随分辨率呈平方级暴增，不仅在判别式感知（如 SAM、自动驾驶分割）与多模态大模型（VLM/VILA）中引爆四次方算力墙，也在生成式自回归视觉模型中制造了极端的串行解码延迟。** 本精学指南将从数学推导、GPU 硬件访存数据流与系统架构三重视角，彻底打通 ViT 加速、视觉 Token 压缩、高分辨率 VLM 编码与现代高效自回归视觉生成（LPD / VAR / HART）的底层逻辑。

---

## 一、系统定位与全栈学习地图

视觉 Transformer 面临的所有效率问题，归根结底都源于**二维空间信号序列化后的 Token 规模失控**。本讲的四大技术支柱在 AI 系统全栈中形成一条严密的演进闭环：

```text
                       [高分辨率视觉信号 H × W × 3]
                                    │
                  ┌─────────────────┴─────────────────┐
                  ▼                                   ▼
      【视觉感知与理解 (Perception)】       【视觉自回归生成 (Generation)】
    ViT / SAM / VLM 视觉编码器                 VQ-AR / LPD / VAR / HART
    核心瓶颈：序列长度 N = (H/P)(W/P)        核心瓶颈：逐 Token 串行解码延迟
      Attention 计算量 O(N²d) ∝ O(R⁴)        + 纯离散码本高频细节重构上限
                  │                                   │
    ┌─────────────┼─────────────┐           ┌─────────┴──────────┐
    ▼             ▼             ▼           ▼                    ▼
 局部窗口化     线性核结合律   结构化稀疏    位置查询解耦          多尺度残差与混合
 Swin Window   EfficientViT  Token 剪枝/   LPD (ICLR 26)       VAR (NeurIPS 24)
 O(N·M²·d)     O(N·d²)       合并/SparseViT 局部性并行解码       HART (ICLR 25)
    └─────────────┴─────────────┘           └─────────┬──────────┘
                  │                                   │
                  ▼                                   ▼
     [高分辨率 VLM / VILA 系统协同]         [1024px 交互式生成：4.5×–9.6× 快于扩散]
     AnyRes + 空间压缩 + 线性视觉编码
```

<div class="callout" markdown="1">
**系统工程核心视角**：评估任何视觉 Transformer 加速算法，不能只看理论 MACs/FLOPs 减少量，必须同时审视三项硬件指标——**(1) 是否消除 $N \times N$ 注意力矩阵的 HBM 读写**；**(2) 算子是否保持规则张量形状以吃满 GPU Tensor Core / 边缘 NPU 吞吐**；**(3) 在生成式解码中是否提升算术强度（Arithmetic Intensity），避免退化为纯访存受限（Memory-Bound）的逐 Token 串行执行**。
</div>

---

## 二、深度推导 I：ViT 二次方 Patch 复杂度与高分辨率显存墙

### 2.1 从二维像素到 Patch Token：精确维度与参数账本

设输入 RGB 图像张量 $X \in \mathbb{R}^{H \times W \times C}$（通常 $C=3$），图像块尺寸为 $P \times P$，ViT 隐藏维度为 $d$，注意力头数为 $h$（单头维度 $d_h = d / h$）。

1. **Patchify 与线性投影（Patch Embedding）**：
   - 生成的视觉 Token 总数为：
     $$N = \frac{H}{P} \cdot \frac{W}{P} = \frac{HW}{P^2}$$
   - 每个 Patch 展平后维数为 $D_{\text{in}} = C P^2$。在工程实现上，Patch Embedding 等价于一个卷积核大小 $k = P$、步长 $s = P$、输出通道 $d$ 的二维卷积 `Conv2d(C, d, kernel_size=P, stride=P)`：
     - 参数量：$P_{\text{emb}} = C P^2 \cdot d$（如讲义示例 $H=W=96, P=32, d=768$：$3 \times 32^2 \times 768 = 2.36\text{M}$）；
     - 计算量：$\text{MACs}_{\text{emb}} = N \cdot C P^2 d = H W C d$（与 Patch 大小 $P$ 无关，仅随像素面积线性增长）。

2. **单层标准 Transformer Block 的精确 MACs 分解**：
   标准 ViT Block 包含多头自注意力（MSA）与升维倍率 $r=4$ 的两层前馈网络（FFN）：
   - **Q/K/V 线性投影**：$3 \cdot N d^2$ MACs；
   - **缩放点积注意力（$QK^T$ 与 $AV$）**：
     $$\text{MACs}_{\text{attn}} = h \cdot \big(N \cdot N \cdot d_h + N \cdot N \cdot d_h\big) = 2 N^2 d$$
   - **输出投影 $W_O$**：$N d^2$ MACs；
   - **FFN（$d \to 4d \to d$）**：$2 \cdot N \cdot d \cdot (4d) = 8 N d^2$ MACs。

   单层总计算量为：
   $$\text{MACs}_{\text{block}} = 12 N d^2 + 2 N^2 d = 2 N d \,(6d + N)$$

### 2.2 为什么分辨率翻倍会导致“四次方灾难”？

令方形图像边长为 $R$（$H=W=R$），固定 Patch Size $P=16$，则 $N = (R/16)^2 \propto R^2$。代入上式可见：

- 线性投影与 FFN 项：$12 N d^2 \propto R^2$（与 CNN 同阶，随图像面积线性增长）；
- 全局自注意力项：**$2 N^2 d \propto R^4$（随图像边长四次方爆炸！）**。

下表直观呈现了 ViT-Base（$d=768, h=12, P=16$）在分辨率从 $224\text{px}$ 升至 $2048\text{px}$ 时，单层注意力计算量与 FP16 注意力矩阵显存的急剧恶化：

| 输入分辨率 $R \times R$ | Token 数 $N$ | 线性+FFN ($12Nd^2$) | 注意力核心 ($2N^2 d$) | 注意力占比 | 单层 $h\times N\times N$ FP16 显存（BS=1） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $224 \times 224$ | $196$ | $1.39\text{ GMACs}$ | $0.059\text{ GMACs}$ | $4.1\%$ | $0.92\text{ MB}$ |
| $512 \times 512$ | $1{,}024$ | $7.25\text{ GMACs}$ | $1.61\text{ GMACs}$ | $18.2\%$ | $25.2\text{ MB}$ |
| $1024 \times 1024$（SAM 尺度） | $4{,}096$ | $29.0\text{ GMACs}$ | $25.8\text{ GMACs}$ | **$47.1\%$** | **$402.7\text{ MB}$** |
| $2048 \times 2048$（2K 密集预测） | $16{,}384$ | $116.0\text{ GMACs}$ | **$412.3\text{ GMACs}$** | **$78.0\%$** | **$6.44\text{ GB}$（单层！）** |

**硬件级洞察**：在 $224\text{px}$ 图像分类上，注意力核心仅占 $4\%$ 的计算量；但一旦进入自动驾驶、医学分割、SAM 等 $1024\text{px}\text{--}2048\text{px}$ 场景，不仅 $2N^2d$ 迅速反超 FFN 成为绝对算力主宰，更致命的是：如果不采用 FlashAttention 等分块重算，单层 $12$ 头的 $16384 \times 16384$ 注意力概率矩阵就需要 **$6.44\text{ GB}$ 显存**，且 Softmax 必须对每一行执行 `max` 规约、`exp` 运算、求和规约与除法，在移动 CPU 和边缘 GPU（如 Jetson Orin）上带来灾难性的片外内存带宽（HBM/DRAM）延迟。这正是讲义 Slide 12 中 ViT 在 $2048^2$ 分辨率飙升至 ~5K GMACs 的数学根源。

---

## 三、深度推导 II：Window Attention 与 EfficientViT ReLU 线性注意力

面对 $O(N^2 d)$ 墙，讲义展示了两条截然不同的降维路线：**空间局部化（Window Attention）** 与 **代数结合律重排（ReLU Linear Attention）**。

### 3.1 Window Attention（Swin Transformer）的计算与硬件机制

将 $H' \times W'$ 的特征图划分为若干互不重叠的 $M \times M$ 局部窗口（默认 $M=7$），共有 $N / M^2$ 个窗口。每个窗口内仅对 $M^2$ 个 Token 做自注意力：

$$\text{MACs}_{\text{W-MSA}} = 4 N d^2 + \frac{N}{M^2} \cdot \big(2 (M^2)^2 d\big) = 4 N d^2 + 2 M^2 N d$$

当 $M=7$ 时，$M^2 = 49$ 为常数，复杂度从 $O(N^2 d)$ 降至 $O(N d)$。但为解决跨窗口零交互问题，Swin 在相邻层采用 **Cyclic Shift（循环移位）+ 批处理窗口掩码（Masked Window Attention）**：如果直接对移位后的不规则边缘窗口分别 padding，窗口数量会从 $2\times 2$ 暴增至 $3\times 3$（算力徒增）；因此 Swin 将左上边缘块循环拼接到右下边缘，保持窗口总数不变，再通过注意力掩码阻断非相邻区域的跨界注意。

**系统局限**：尽管理论复杂度变为线性，Swin 在边缘端与硬件编译上仍有三大痛点：(1) **感受野增长极慢**，必须堆叠很深才能获得全局上下文；(2) **Cyclic Shift / Window Partition / Window Reverse 产生频繁的非连续内存搬运（Memory-Bound Reshape/Transpose）**，在 Jetson Orin、移动 NPU 上开销显著；(3) 窗口内仍保留硬件昂贵的 Softmax 非线性规约。

### 3.2 EfficientViT ReLU 线性注意力：$O(N d^2)$ vs $O(N^2 d)$ 结合律推导

EfficientViT（Cai et al., ICCV 2023）另辟蹊径，从注意力核函数的代数结构入手，**在保持全图全局感受野的同时，彻底消灭 $N \times N$ 注意力矩阵与 Softmax 算子**。

#### 第一步：通用核化注意力表达与 ReLU 核替换

将标准 Softmax 自注意力写为逐行形式（对第 $i$ 个查询向量 $Q_i \in \mathbb{R}^{1 \times d_h}$）：

$$O_i = \frac{\sum_{j=1}^{N} \operatorname{Sim}(Q_i, K_j)\, V_j}{\sum_{j=1}^{N} \operatorname{Sim}(Q_i, K_j)}$$

其中标准 Softmax 对应 $\operatorname{Sim}(Q_i, K_j) = \exp\!\left(\frac{Q_i K_j^T}{\sqrt{d_h}}\right)$。只要选择非负特征映射 $\phi(\cdot) \ge 0$ 使得 $\operatorname{Sim}(Q_i, K_j) = \phi(Q_i)\,\phi(K_j)^T$（非负性保证归一化分母严格非负、权重构成合法凸组合），便可提取公因式 $\phi(Q_i)$ 到求和符号之外：

$$O_i = \frac{\sum_{j=1}^{N} \big(\phi(Q_i)\,\phi(K_j)^T\big)\, V_j}{\sum_{j=1}^{N} \phi(Q_i)\,\phi(K_j)^T} = \frac{\phi(Q_i)\left(\sum_{j=1}^{N} \phi(K_j)^T V_j\right)}{\phi(Q_i)\left(\sum_{j=1}^{N} \phi(K_j)^T\right)}$$

早期线性注意力曾采用 $\phi(x) = \operatorname{elu}(x) + 1$，但 `elu` 仍包含硬件昂贵的指数运算 `exp`。EfficientViT 直接选用硬件零成本的 **$\phi(x) = \operatorname{ReLU}(x) = \max(0, x)$**！

#### 第二步：精确矩阵乘法结合律重排与“全 1 列增广”工程技巧

写成矩阵形式，令 $\tilde{Q} = \operatorname{ReLU}(Q) \in \mathbb{R}^{N \times d_h}$，$\tilde{K} = \operatorname{ReLU}(K) \in \mathbb{R}^{N \times d_h}$，$V \in \mathbb{R}^{N \times d_h}$：

- **分子上下文矩阵**：$S = \tilde{K}^T V \in \mathbb{R}^{d_h \times d_h}$；
- **分母汇总向量**：$z = \tilde{K}^T \mathbf{1}_N \in \mathbb{R}^{d_h \times 1}$。

**实战内核融合技巧（EfficientViT 官方源码精髓）**：为了避免分别启动两次 GEMM，可以在 $V$ 的右侧拼接一列全 $1$ 向量构造增广矩阵 $V' = [V,\ \mathbf{1}_N] \in \mathbb{R}^{N \times (d_h + 1)}$，通过**单次矩阵乘法**同时算出分子与分母：

```text
[标准 Softmax 注意力：HBM 瓶颈 O(N² d_h)]
  Q (N×d_h) ──┐
              ├──▶ MatMul ──▶ [N × N 巨型矩阵写回 HBM] ──▶ Scale + Softmax (逐行 exp/sum)
  Kᵀ(d_h×N) ──┘                                                   │
                                                                  ▼
                                               MatMul with V (N×d_h) ──▶ O (N×d_h)

[EfficientViT ReLU 线性注意力：结合律重排 O(N d_h²)]
  K̃ᵀ(d_h×N) ──┐
              ├──▶ GEMM #1 ──▶ [d_h × (d_h+1) 极小汇总矩阵，常驻片上 SRAM/L1]
  V'=[V, 1] ──┘                               │  (例如 d_h=32 时仅 32×33 ≈ 2.1 KB!)
                                              ▼
  Q̃ (N×d_h) ─────────────────────▶ GEMM #2 ──▶ [分子 O_num (N×d_h) | 分母 O_den (N×1)]
                                                                  │
                                                                  ▼
                                                 逐行广播除法 O = O_num / (O_den + ε)
```

#### 第三步：精确算力对比与加速临界点

对比单头（维度 $d_h$）在两种计算顺序下的精确 MACs：

- **Softmax 注意力**：$\text{MACs}_{\text{softmax}} = 2 N^2 d_h$（不含昂贵的 `exp`/规约延迟）；
- **ReLU 线性注意力**：
  - GEMM #1（$\tilde{K}^T V'$）：$N \cdot d_h \cdot (d_h + 1)$；
  - GEMM #2（$\tilde{Q} (\tilde{K}^T V')$）：$N \cdot d_h \cdot (d_h + 1)$；
  - 合计：$\text{MACs}_{\text{linear}} = 2 N d_h (d_h + 1) \approx 2 N d_h^2$。

两者比值极其简洁：

$$\frac{\text{MACs}_{\text{softmax}}}{\text{MACs}_{\text{linear}}} \approx \frac{2 N^2 d_h}{2 N d_h^2} = \frac{N}{d_h}$$

**关键架构设计结论**：
1. **加速临界点是 $N > d_h$**；
2. 因此，EfficientViT 在多头配置中**刻意采用较小的单头维度（典型值 $d_h = 16$ 或 $32$）**！
   - 在 $1024 \times 1024$ 分辨率、Stride=16 特征图上，$N = 4096$；取 $d_h = 32$ 时，仅注意力核心计算量就狂降 **$4096 / 32 = 128\times$**，而显存中的中间矩阵体积更是从 $4096^2 = 16.7\text{M}$ 元素骤降至 $32 \times 33 = 1056$ 元素（**缩减 $15{,}800\times$**），完全锁死在片上高速缓存中！

### 3.3 为什么裸 ReLU 线性注意力掉点？多尺度局部增强如何破局

虽然 ReLU 线性注意力在硬件上近乎完美，但讲义 Slides 26–27 指出它存在“没有免费午餐”的精度短板。从信息论角度看：

- **Softmax 的指数锐化效应**：若某局部相关 Token 的点积比无关 Token 大 $5$，经 $\exp(\cdot)$ 后其权重被放大 $e^5 \approx 148\times$，注意力分布呈现低熵尖峰，极易精准锁定小目标边缘；
- **ReLU 的线性平缓效应**：$\operatorname{ReLU}(Q_i)\operatorname{ReLU}(K_j)^T$ 只是线性内积，无法对高分项做指数级拉伸，导致所有正响应 Token 分摊权重（高熵平坦分布）。它能轻松聚合全图全局语义，却对局部高频几何细节与多尺度物体极度迟钝。

**EfficientViT Module 的两记“低成本手术刀”**（Slide 28）：
1. **多尺度线性注意力（MSA）**：在计算 ReLU 线性注意力前，对 $(Q, K, V)$ 并行分支施加小核深度卷积（`DWConv 3×3`, `5×5`）与 `1×1 GConv` 生成多尺度 Token，相当于在进入全局线性汇聚前先用轻量卷积完成局部邻域聚合，赋予模型天然的多尺度感受野；
2. **FFN 内嵌 DWConv（MBConv 风格）**：在 FFN 的升维-降维之间插入 $3 \times 3$ 深度卷积（额外 MACs 仅占总计算量 $<3\%$），彻底补齐局部细节提取短板。

![Lecture 16 Slide 29：EfficientViT-L 在 ImageNet 图像分类上的精度-效率帕累托前沿对比。左图为 NVIDIA Jetson AGX Orin 端侧推理延迟（ms），右图为 NVIDIA A100 云端吞吐量（image/s），EfficientViT-L 在同等高精度区间实现高达 4.2× 的吞吐加速，显著优于 FasterViT、EfficientNetV2、ConvNeXt、Swin 与 CoAtNet。](/assets/images/lec16_s29.png)

正是凭借“**纯硬件友好算子（ReLU + 小尺寸 GEMM + DWConv）+ 线性全局感受野**”，EfficientViT 不仅在分类（A100 上 $4.2\times$ 提速）与 Cityscapes 语义分割（移动 CPU 上 $5.8\times$、Jetson Orin 上 $2.8\times$）全面领跑，更在 **EfficientViT-SAM**（Slides 31–36）中取代了 SAM 笨重的 ViT-H 编码器——先用特征蒸馏快速对齐原版 SAM 图像编码器，再在 SA-1B 上端到端微调，最终在 Box / Point / Everything 全模式下无损提速 **$48.9\times$**！

---

## 四、视觉 Token 压缩系统工程：Token 剪枝、Token 合并与 SparseViT

除改写注意力算子外，降低 ViT $O(N^2)$ 成本的另一条正交主线是**直接缩减运行时的视觉 Token 数量 $N$**。自然图像具有极高的空间冗余（背景天空、道路、纯色墙面占据大量 Patch），但不同缩减策略在**信息保留**与**GPU 硬件加速比**上存在巨大分野。

### 4.1 三大视觉 Token 压缩范式深度对比

| 压缩范式 | 代表工作 | 核心机制 | 信息保留特性 | GPU 硬件友好度与系统瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **非结构化 Token 剪枝** | DynamicViT / EViT | 按 `[CLS]` 注意力或轻量化 MLP 预测得分，直接丢弃低分 Token（仅保留 Top-$K$） | 丢弃区域信息永久丢失；对分类尚可，对分割/检测等密集任务破坏空间网格 | Batch 内不同样本保留的 Token 索引不同，引发不规则 `Gather/Scatter` 访存；密集预测需还原 2D 网格 |
| **免训练 Token 合并** | **ToMe**（Bolya et al., ICLR 2023） | 无需重训练，利用二分图软匹配（Bipartite Soft Matching）将最相似的 $r$ 对 Token 合并 | **信息不丢弃而是融合**，背景大面积相似 Patch 自动合并为少量大权重 Token | 每层固定削减 $r$ 个 Token，**同 Batch 序列长度完全一致**，无需 Padding，直接复用标准稠密 GEMM！ |
| **结构化窗口激活剪枝** | **SparseViT**（Chen et al., CVPR 2023） | 以 Window Attention 的**整块窗口（Window）**为粒度动态跳过计算，配合逐层非均匀稀疏率搜索 | 保留高分辨率前景窗口的完整像素级细节，完美适配 2D 分割与 3D 目标检测 | **硬件最友好**：直接减少送入 GEMM 的 Batch-Window 维度，零不规则稀疏索引开销，实测延迟近线性下降 |

### 4.2 Token Merging（ToMe）数学精析

在标准 ViT 每一层中，ToMe 在自注意力与 FFN 之间插入极轻量的二分图匹配模块，步骤如下：

1. **二分划分**：将当前 $N$ 个 Token 按空间奇偶交替划分为两个集合 $A$ 和 $B$（各约 $N/2$ 个），避免全对全 $O(N^2)$ 匹配开销；
2. **余弦相似度匹配**：直接使用本层已算好的注意力 Key 均值（沿头平均）作为特征摘要，为 $A$ 中每个 Token 找到 $B$ 中余弦相似度最高的邻居；
3. **Top-$r$ 合并与尺寸权重修正（Proportional Attention）**：选取相似度最高的 $r$ 条边，将相连的两个 Token 按其已代表的原始 Patch 数量 $s_i, s_j$ 做加权平均融合，新 Token 权重记为 $s_{\text{new}} = s_i + s_j$。由于合并后的一个 Token 代表多个原始 Patch，后续层计算 Softmax 注意力时必须修正对数先验偏置，以保持数学等价性：
   $$A = \operatorname{softmax}\!\left(\frac{Q K^T}{\sqrt{d_h}} + \log \mathbf{s}\right)$$
   其中 $\mathbf{s} \in \mathbb{R}^{1 \times N'}$ 为各 Token 当前代表的 Patch 数量向量（若 $s_j = 4$，等价于原本 $4$ 个完全相同的 Key 在 Softmax 分母中贡献了 $4\cdot e^{q \cdot k_j / \sqrt{d_h}} = e^{q\cdot k_j/\sqrt{d_h} + \ln 4}$）。

### 4.3 SparseViT 的系统级胜利：为什么是“窗口级非均匀稀疏”？

回到讲义 Slides 38–43 重点讲解的 **SparseViT**，它回答了一个极其关键的系统问题：**为什么在密集预测（如自动驾驶 3D 检测、2D 实例分割）中，SparseViT 选择“窗口级激活剪枝”而不是细粒度像素稀疏或低分辨率稠密输入？**

1. **稀疏高分辨率 vs 稠密低分辨率**：把 $1024\text{px}$ 下采样到 $512\text{px}$ 虽然省掉 $75\%$ 像素，但把远处行人、红绿灯的细节连同背景一起碾碎；而窗口级激活剪枝在 $1024\text{px}$ 网格上按窗口响应幅值（如 $L_2$ 范数）仅保留最关键的前景窗口，把算力全部倾斜到有价值的像素上；
2. **三阶段协同优化**：
   - **Step I（非均匀窗口剪枝）**：浅层保留较高活跃窗口比例（捕捉全局边缘），中深层大幅剪除背景窗口（高语义冗余）；
   - **Step II（稀疏感知自适应微调）**：训练期间动态采样各层稀疏率，消除“稠密训练-稀疏推理”的分布偏移；
   - **Step III（硬件延迟约束搜索）**：以实测 GPU 延迟（如 `24ms` 或 `19ms` 预算）为约束，进化搜索最优的逐层剪枝率向量 $(\rho_1, \rho_2, \dots, \rho_L)$，在固定延迟预算下将检测/分割精度推至极限。

---

## 五、系统扩展专题：VLM / VILA 高分辨率视觉编码系统工程

在现代多模态大语言模型（Vision-Language Models，如 MIT HAN Lab 的 **VILA / NVILA / LongVILA** 以及 LLaVA-NeXT、Qwen2-VL 等）中，ViT 不再是独立终点，而是作为**视觉编码前端（Vision Encoder）**直接串联到百亿参数级的 **LLM 骨干**之前。此时，高分辨率引发的效率瓶颈会从视觉编码器**级联放大到整个 LLM 推理系统**！

### 5.1 高分辨率 VLM 的双重系统账本

假设一张 $1344 \times 1344$ 的高清文档或街景图像输入 VLM：

1. **前端视觉编码墙（AnyRes / Dynamic Tile 分块机制）**：
   - 预训练视觉编码器（如 SigLIP / CLIP-ViT）通常只在 $336\text{px}$ 或 $384\text{px}$ 上训练过。直接拉大分辨率会引爆 $O(R^4)$ 注意力；
   - 工程上广泛采用 **AnyRes（动态切片）** 或 **S²（Multi-Scale Splitting）**：将高清图切分为 $3\times 3 = 9$ 个 $448\text{px}$ 局部高清 Tile，再加 $1$ 张全局缩略图，共 $10$ 个 Tile 独立送入 ViT 编码——这把 ViT 内部的注意力限制在了单个 Tile 内（类似 Window Attention！）。
2. **后端 LLM 级联爆炸（真正致命的系统瓶颈！）**：
   - 若每个 Tile 输出 $729$ 个视觉 Token（例如 SigLIP-SO400M/14 在 $378\text{px}$ 为 $27\times 27=729$），$10$ 个 Tile 直接向后端 LLM 倾倒 **$N_v = 7{,}290$ 个视觉 Token**；
   - 如果是 64 帧高分辨率视频，视觉 Token 甚至高达 **$46{,}000+$**！
   - 这些视觉 Token 进入 7B–70B LLM 后，会直接触发：
     - **Prefill 延迟暴增**：LLM 自注意力 $O(N_v^2 d_{\text{llm}})$ + FFN $O(N_v d_{\text{llm}}^2)$，首字延迟（TTFT）动辄飙升至数秒；
     - **KV Cache 显存爆仓**：视觉 Token 对应的 KV 必须常驻显存，严重挤压并发 Batch Size 与 Decode 带宽。

### 5.2 高分辨率 VLM 视觉编码的四大工程解法

以 **NVILA（MIT HAN Lab）** 等前沿高效 VLM 系统为代表，工程界通过“**先升分辨率保细节，再高倍率空间压缩**（Scale-then-Compress）”的系统设计完美化解了这一矛盾：

```text
高清原图 (如 1344×1344) / 多帧视频
        │
        ▼  [1. 高效高分辨率视觉编码：Dynamic-S2 / EfficientViT 线性视觉骨干]
   多尺度特征图 (保留 OCR/小目标高频空间细节，避免 ViT 侧 O(R⁴) 爆炸)
        │
        ▼  [2. 空间-通道折叠下采样 (Pixel Shuffle / 2×2 或 3×3 Spatial-to-Channel)]
   将 k×k 相邻 Token 拼接至通道维: (N_v, d_v) ──▶ (N_v / k², k²·d_v) ──▶ MLP ──▶ (N_v / k², d_llm)
   (视觉 Token 数量锐减 4×–9×，同时完整保留局部特征信息，而非粗暴丢弃！)
        │
        ▼  [3. 动态视觉 Token 合并 / 剪枝 (ToMe / FastV / 时空冗余裁剪)]
   在视频帧间或 LLM 浅层进一步合并静态背景 Token，压缩视觉 KV Cache
        │
        ▼  [4. 后端量化 LLM 引擎 (AWQ / QServe / TinyChat)]
   极低 TTFT 与端侧实时多模态交互
```

<div class="callout" markdown="1">
**VLM 系统设计黄金法则（Scale-then-Compress）**：在同等送入 LLM 的视觉 Token 预算（如固定 $N_v = 256$）下，**“先用高分辨率编码器提取 $1024$ 个精细特征，再通过 $2\times 2$ 空间-通道折叠（Spatial-to-Channel Projector）压回 $256$ 个 Token”** 的 OCR 与细粒度视觉理解精度，远远高于“直接用低分辨率图像编码出 $256$ 个 Token”。因为视觉编码器的参数量（~0.3B–0.4B）远小于后端 LLM（7B–70B），在前端多花少量线性编码算力（配合 EfficientViT 线性注意力更佳），换取后端 LLM $4\times\text{--}16\times$ 的 Prefill 与 KV Cache 节省，是全栈性价比最高的系统权衡！
</div>

---

## 六、自回归视觉生成系统精解：从 VQ 到 LPD、VAR 与 HART

讲义下半部分（Slides 44–110）完成了从“视觉理解”到“视觉生成”的惊艳跨越。核心命题非常清晰：**如何让自回归视觉生成既摆脱逐 Token 串行的龟速，又突破纯离散码本的画质天花板，甚至在 1024px 生成吞吐上反超扩散模型近一个数量级？**

### 6.1 向量量化（VQ）与 Deep Compression 的数学统一

将二维连续潜特征 $z_e \in \mathbb{R}^{h \times w \times d}$ 映射为离散索引的核心操作是最近邻码本查找（Codebook $\mathcal{E} = \{e_0, e_1, \dots, e_{K-1}\} \subset \mathbb{R}^d$）：

$$k^* = \arg\min_{k \in \{0, \dots, K-1\}} \| z_e(i,j) - e_k \|_2^2, \qquad z_q(i,j) = e_{k^*}$$

正如韩松教授在 Slide 48 强调的，这与 **Deep Compression（ICLR 2016）** 中的标量 K-Means 权重量化完全同构：标量量化是 $d=1$ 的特例，VQ 是推广到高维特征向量的向量聚类。由于 $\arg\min$ 不可微，反向传播采用与 QAT 相同的**直通估计器（Straight-Through Estimator, STE）**：

$$z_q = z_e + \operatorname{sg}\!\big(e_{k^*} - z_e\big)$$

其中 $\operatorname{sg}(\cdot)$ 为梯度截断算子（Stop-Gradient），配合 VQ-VAE 的重构损失 + 码本更新损失 + 承诺损失（Commitment Loss）：

$$\mathcal{L}_{\text{VQ}} = \| x - \hat{x} \|_2^2 + \| \operatorname{sg}(z_e) - e_{k^*} \|_2^2 + \beta \| z_e - \operatorname{sg}(e_{k^*}) \|_2^2$$

### 6.2 LPD（Locality-aware Parallel Decoding，ICLR 2026 Oral）系统剖析

传统光栅自回归（如 LlamaGen）在生成 $32 \times 32 = 1024$ 个视觉 Token 时，必须串行运行 $1024$ 步。每次 Decode 仅处理 $1$ 个新 Token，GPU 算术强度极低（严重 Memory-Bound，大量时间消耗在反复读取全部模型权重上）。

#### 核心创新一：角色解耦与 Position Query Tokens

LPD 敏锐地指出光栅 AR 无法并行的根本病因在于**单个 Token 同时扮演了“提供已知上下文”和“触发下一位输出 Logits”两个绑定角色**。引入不携带图像内容、仅携带二维目标坐标编码的 **位置查询 Token（Position Query Tokens, `P_i`）** 后，单步可同时查询 $m$ 个目标位置，将 $N$ 步串行解码大幅压缩至仅 $20\text{--}32$ 步！

#### 核心创新二：专用 Context + Query 注意力掩码与融合前向传播

以讲义 Slides 68–73 的 3 步并行序列为例：
- Step 0 生成 Token `4`（由 `P4` 预测）；
- Step 1 输入上下文 `4`，由 `P3, P5` 并行预测 Token `3, 5`；
- Step 2 输入上下文 `3, 5`，由 `P1, P2, P6` 并行预测 Token `1, 2, 6`。

训练期将整个序列拼接为 `[<C>, P4, 4, P3, P5, 3, 5, P1, P2, P6]`，其专用注意力掩码遵循严格的双重规则（`1` 表示可见，`0` 表示屏蔽）：

```text
Query \ Key   | <C> | P4 | 4 | P3 P5 | 3  5 | P1 P2 P6
--------------+-----+----+---+-------+------+---------
<C>           |  1  | 0  | 0 | 0  0  | 0  0 | 0  0  0
P4 (Step 0)   |  1  | 1  | 0 | 0  0  | 0  0 | 0  0  0
4  (Ctx 1)    |  1  | 0  | 1 | 0  0  | 0  0 | 0  0  0   <-- 注意：真实 Token 4 看不到 P4！
P3,P5 (Step1) |  1  | 0  | 1 | 1  1  | 0  0 | 0  0  0   <-- P3/P5 互相可见，且看到历史 <C>,4
3, 5 (Ctx 2)  |  1  | 0  | 1 | 0  0  | 1  1 | 0  0  0   <-- 真实 Token 3,5 互相可见，看不到 P4/P3/P5
P1,P2,P6(St2) |  1  | 0  | 1 | 0  0  | 1  1 | 1  1  1   <-- P2 可见 <C>, 4, 3, 5 及同组 P1,P2,P6！
```

**硬件级融合推理（Fused Forward Pass）**：推理第 $t$ 步时，把“上一步新生成的 $m_{t-1}$ 个真实图像 Token（需写入 KV Cache）”与“当前步待预测的 $m_t$ 个位置查询 Token（仅算输出 Logits、**不写入持久 KV Cache**）”拼接为长度 $m_{t-1} + m_t$ 的单个微批，**仅用一次前向传播同步完成 Encoding 与 Decoding**！这使每次读取模型权重时并行处理的 Token 数暴增数十倍，彻底将推理从 Memory-Bound 推向高利用率的计算区间。

#### 核心创新三：两条空间局部性原则的信息论本质

设第 $t$ 步并行预测的未知 Token 集合为 $S_t$，已生成上下文为 $C_{<t}$。并行采样本质上是用条件独立乘积 $\prod_{u \in S_t} p(x_u \mid C_{<t})$ 去近似真实联合分布 $p(x_{S_t} \mid C_{<t})$，其 KL 散度近似误差恰好等于集合内部的条件总相关性（Conditional Total Correlation）：

$$D_{\text{KL}}\!\left(p(x_{S_t} \mid C_{<t}) \,\Big\|\, \prod_{u \in S_t} p(x_u \mid C_{<t})\right) = \sum_{u \in S_t} H(x_u \mid C_{<t}) - H(x_{S_t} \mid C_{<t})$$

由于图像具有强空间局部相关性：
- **原则一（与 $C_{<t}$ 距离近）**最小化单点条件熵 $H(x_u \mid C_{<t})$，确保强条件约束（克服随机排序的弱条件缺陷）；
- **原则二（$S_t$ 内部点彼此距离远）**使 $x_u, x_v$ 在给定 $C_{<t}$ 后近似条件独立，直接将上述 KL 近似误差压至趋近于零（克服光栅并行的步内冲突缺陷）！

![Lecture 16 Slide 82：LPD 多任务可视化与 XL 规模定量对比。LPD-XL 在将 FID 降至 1.92 的同时，单图生成延迟降至 0.66s，较 ARPG-XL（1.71s）提速 2.6×，较 PAR-XL（4.79s）提速 7.3×，并在 1024×1024 文生图上较传统光栅 NTP 提速 61×。](/assets/images/lec16_s82.png)

### 6.3 VAR（NeurIPS 2024）多尺度残差与块级因果计算分析

不同于 LPD 在固定分辨率网格上做空间分散并行，**VAR** 直接重构了图像的自回归维度——**由粗到细逐尺度预测（Next-Scale Prediction）**。

![Lecture 16 Slide 86：VAR 第一阶段多尺度残差量化 VQVAE 架构。通过逐尺度下采样、共享码本量化、上采样重构并减去当前贡献的迭代残差机制，将图像分解为由粗到细的多尺度离散 Token 图序列 r_1, ..., r_K。](/assets/images/lec16_s86.png)

- **多尺度残差分解的本质**：类似于经典信号处理中的**拉普拉斯金字塔（Laplacian Pyramid）**。粗尺度 $r_1$ 捕获低频均值与全局色调，细尺度 $r_k$ 仅需编码前 $k-1$ 个尺度尚未还原的高频残差 $E_{k-1} = F - \sum_{i=1}^{k-1} \Delta F_i$，因而所有尺度可以**共用同一个 4,096 大小的小码本**而不会发生频段浪费。
- **步数与总序列长度定量账本**：在标准 $256 \times 256$ 配置（潜空间 $16 \times 16$，共 10 个尺度边长 $s_k \in \{1, 2, 3, 4, 5, 6, 8, 10, 13, 16\}$）下：
  - 总前向步数：从光栅 AR 的 **$256$ 步骤降至仅 $10$ 步**；
  - 总多尺度序列长度：
    $$L_{\text{total}} = \sum_{k=1}^{10} s_k^2 = 1 + 4 + 9 + 16 + 25 + 36 + 64 + 100 + 169 + 256 = 680$$
  - 虽然总 Token 数是单尺度的 $2.66\times$（$680$ vs $256$），但由于前 9 个尺度合计仅占 $424$ 个 Token，且仅需 $10$ 次推理步（每步批量并行吐出整个尺度的 $s_k^2$ 个 Token），KV Cache 高效复用，实测推理速度比光栅 AR 快数十倍！

![Lecture 16 Slide 94：VAR 第二阶段因果 Transformer 训练与块级因果掩码（Block-wise Causal Mask）。每步并行预测整个尺度 h_k×w_k 的所有离散 Token，同一尺度块内全双向交互，跨尺度严格保持从粗到细的因果依赖。](/assets/images/lec16_s94.png)

### 6.4 HART（ICLR 2025）：为何混合连续-离散能以 4.5×–9.6× 碾压扩散模型？

纯离散 VAR 在升至 $512\text{px}/1024\text{px}$ 时暴露出两大痛点：**离散 VQ 码本重构上限低（高频细节糊化）** 与 **绝对位置编码无法分辨率外推**。HART（MIT HAN Lab）通过四项精准的系统设计一次性攻克全部短板：

1. **连续-离散混合分解**：$\mathbf{z}_{\text{cont}} = \mathbf{z}_{\text{disc}} + \mathbf{z}_{\text{res}}$。用高效的 VAR 式自回归 Transformer 预测负责大局构图的离散 Token $\mathbf{z}_{\text{disc}}$，仅在最后一步挂载一个极轻量的 **逐 Token 残差扩散 MLP（Residual Diffusion MLP）** 预测负责发丝、瞳孔纹理的连续残差 $\mathbf{z}_{\text{res}}$（因为残差已是去除了全局语义的高频微扰，逐位置极小 MLP 即可在极少去噪步内高精度拟合，计算开销占比微乎其微！）。
2. **50%/50% 双分布解码器训练的 OOD 防护原理**：
   - 令纯离散潜变量分布为 $p_{\text{disc}}$，真实连续潜变量分布为 $p_{\text{cont}}$；
   - 推理时，残差扩散预测值 $\hat{\mathbf{z}}_{\text{res}}$ 必然存在微小估计误差，导致合成潜变量 $\hat{\mathbf{z}} = \mathbf{z}_{\text{disc}} + \hat{\mathbf{z}}_{\text{res}}$ 落在 $p_{\text{disc}}$ 与 $p_{\text{cont}}$ 之间的流形过渡带；
   - 如果 Decoder 仅在 $p_{\text{cont}}$ 上训练，测试期 $\hat{\mathbf{z}}$ 会落入解码器的 OOD 盲区产生伪影；通过 **50% 离散 + 50% 连续联合训练 Decoder**，强制解码器在两个分布及其插值过渡带都具备极强鲁棒性，而在推理期 **100% 启用连续路径** 吃满高画质上限！
3. **文本前置拼接 + 相对位置编码**：将冻结 LLM 文本 Token 直接前置拼入自回归序列（省去笨重的 Cross-Attention / AdaLN 额外参数），并将所有绝对位置编码替换为相对位置编码，实现 $256\text{px} \to 512\text{px} \to 1024\text{px}$ 的平滑分辨率扩展。
4. **对扩散模型的绝对计算量碾压（Slide 106–107）**：
   - 设 $1024\text{px}$ 图像对应潜空间网格为 $64 \times 64$（$N_{\max} = 4096$）。
   - **DiT / 扩散模型**（如 PixArt-$\Sigma$、SD3）：必须在最高分辨率 $N_{\max} = 4096$ 上完整运行重型 Transformer **$T = 20$ 步**，等效处理 Token 总量 $\propto 20 \times 4096 = 81{,}920$，且每步都要执行满血 $4096 \times 4096$ 注意力！
   - **HART**：采用由粗到细的 $14$ 个尺度，**仅最后一步处于 $4096$ 最高分辨率**，前 13 步分辨率极小，全部 14 步累加的等效 Token 总量仅约 $1.6\times 4096 \approx 6{,}500$——**算力比扩散模型低一个数量级**！

![Lecture 16 Slide 107：HART 在 1024×1024 分辨率下的生成画质与吞吐量基准。HART 以 29.1 的最高 CLIP Score 达到 2.23 img/s 吞吐，相比 PixArt-Sigma 提速 7.7×、相比 SD3-Medium 提速 5.6×、相比 SD-XL 与 FLUX-schnell 提速约 4.5×，并在 512px 下实现最高 9.6× 吞吐优势。](/assets/images/lec16_s107.png)

---

## 七、深度推导与工程实战自测题

{% details 自测题 1：ViT-L/16 高分辨率算力/显存爆炸与 EfficientViT 线性注意力临界点手算 %}

**题目**：考虑一个隐藏维度 $d = 1024$、Patch Size $P = 16$ 的视觉骨干网络。
1. 当输入分辨率从 $224 \times 224$ 提升至 $1024 \times 1024$ 时，视觉 Token 数量 $N$ 与单层标准 Softmax 注意力核心计算量（$2N^2 d$）分别放大了多少倍？若头数 $h = 16$，单层 FP16 注意力矩阵（未融合）显存占用是多少 MB？
2. 若将其替换为 **EfficientViT ReLU 线性注意力**，且单头维度设为 $d_h = 32$（共 $h = 32$ 头），在 $1024 \times 1024$ 分辨率下，单层注意力核心的理论 MACs 加速比是多少？单头片上上下文汇总矩阵 $\tilde{K}^T [V, \mathbf{1}]$ 的 FP16 存储占用是多少字节？

**详细解答**：
1. **分辨率放大倍率与显存**：
   - $224 \times 224$：$N_1 = (224/16)^2 = 14^2 = 196$；
   - $1024 \times 1024$：$N_2 = (1024/16)^2 = 64^2 = 4096$；
   - Token 数放大倍率：$4096 / 196 \approx \mathbf{20.90\times}$；
   - 注意力计算量放大倍率：$(N_2 / N_1)^2 = (4096 / 196)^2 \approx \mathbf{436.7\times}$（边长仅放大 $4.57\times$，注意力却暴涨 437 倍！）；
   - 单层 FP16 注意力矩阵显存（$h = 16, N_2 = 4096$, 每元素 $2\text{ B}$）：
     $$16 \times 4096 \times 4096 \times 2\text{ B} = 536{,}870{,}912\text{ B} = \mathbf{512\text{ MB}}$$
     若模型有 24 层，仅注意力权重矩阵在训练反传缓存就高达 **$12\text{ GB}$（Batch Size = 1）**！

2. **ReLU 线性注意力加速比与片上内存**：
   - 标准 Softmax 注意力核心（全 $h$ 头总计）：
     $$2 N_2^2 d = 2 \times 4096^2 \times 1024 \approx 34.36\text{ GMACs}$$
   - ReLU 线性注意力核心（全 $h = 32$ 头、每头 $d_h = 32$，采用增广全 $1$ 列）：
     $$h \cdot 2 N_2 d_h (d_h + 1) = 32 \times 2 \times 4096 \times 32 \times 33 \approx 0.2768\text{ GMACs}$$
   - 注意力核心理论加速比：
     $$\frac{34.36}{0.2768} \approx \mathbf{124.1\times} \quad \left(\approx \frac{N_2}{d_h + 1} = \frac{4096}{33}\right)$$
   - 单头片上汇总矩阵 $\tilde{K}^T [V, \mathbf{1}] \in \mathbb{R}^{32 \times 33}$ 的 FP16 体积：
     $$32 \times 33 \times 2\text{ B} = \mathbf{2{,}112\text{ Bytes} \approx 2.06\text{ KB}}$$
     完全可常驻于 GPU SM 的寄存器/L1 SRAM 中，零 HBM 写回开销！

{% enddetails %}

{% details 自测题 2：LPD 专用注意力掩码的因果一致性与 KV Cache 生命周期分析 %}

**题目**：在 LPD（Locality-aware Parallel Decoding）训练与推理框架中：
1. 为什么训练掩码必须强制规定“**位置查询 Token（`P_i`）对未来所有步骤的上下文与查询均不可见**”，而仅允许同一步内的查询彼此互见？如果错误地让 Step 2 的真实上下文 Token `3, 5` 看见了 Step 1 的位置查询 `P3, P5`，会导致什么后果？
2. 在推理阶段，假设第 $t$ 步合并输入了上一步生成的 $m_{t-1}$ 个真实 Token 与当前步待预测的 $m_t$ 个位置查询 Token，请说明这 $m_{t-1} + m_t$ 个 Token 在该步 Fused Forward Pass 结束后，各自的 KV 应当如何处理？

**详细解答**：
1. **掩码隔离原因与错误后果**：
   - 位置查询 Token `P_i` 只是触发预测的空位置占位符，**不包含实际采样出来的图像 Token 内容**；而真实图像 Token 才是经过采样确定的条件上下文；
   - 如果让后续步骤的上下文或查询看见历史 `P_i`：
     - **训练-推理失配（Train-Inference Mismatch）与显存浪费**：推理时若要保持一致，KV Cache 就必须把所有历史 `P_i` 的 KV 也永久保留下来，导致 KV Cache 体积直接翻倍（从 $N$ 变成 $2N$），且 Attention 计算量暴涨 $4\times$；
     - **信息泄露风险**：在多层 Transformer 的深层，历史 `P3, P5` 已经过深层变换携带了训练目标的预测分布，后续 Token 若注意它们，就会干扰标准条件概率 $p(x_{S_t} \mid C_{<t})$ 的严谨分解，降低采样多样性与鲁棒性。
2. **推理期 KV Cache 生命周期管理**：
   - 前 $m_{t-1}$ 个**真实已生成 Token**：执行完本步 Fused Forward Pass 后，将其各层的 $(K, V)$ **永久追加（Append）写入 KV Cache**，供后续所有步骤（$t+1, t+2, \dots$）关注；
   - 后 $m_t$ 个**位置查询 Token**：在本次 Fused Forward Pass 中仅临时参与注意力计算并输出最后的预测 Logits（采样得到本步真实 Token），步末**立即丢弃其临时 $(K, V)$，绝不写入持久 KV Cache**。这样持久 KV Cache 的最大长度严格等于图像真实 Token 数 $N$，实现零额外显存开销的融合并行加速。

{% enddetails %}

{% details 自测题 3：高分辨率 VLM（VILA / NVILA）端到端视觉 Token 压缩与 LLM 延迟收益建模 %}

**题目**：某多模态推理系统采用 `SigLIP-SO400M/14`（单 Tile 分辨率 $378 \times 378$，输出 $27 \times 27 = 729$ 个视觉 Token）作为视觉前端，接入 7B LLM（32 层、GQA 8 个 KV 头、$d_h = 128$、FP16 精度）。输入为一张高清文档图像，通过 AnyRes 切分为 $2 \times 2 = 4$ 个高清 Tile + $1$ 个全局缩略图（共 $5$ 个 Tile）。
1. 若不做任何视觉 Token 空间压缩，直接将全部视觉 Token 送入 LLM，视觉部分共产生多少个 Token？仅视觉部分的 KV Cache 显存占用是多少 MB？
2. 若在视觉编码器输出端采用 **NVILA 风格的 $3 \times 3$ 空间-通道折叠（Spatial-to-Channel Projector）**，视觉 Token 数降至多少？LLM Prefill 阶段自注意力部分的计算量（与 $N_v^2$ 成正比）和视觉 KV Cache 显存分别缩减为原来的几分之几？

**详细解答**：
1. **无压缩基线**：
   - 总视觉 Token 数：$N_v = 5 \times 729 = \mathbf{3{,}645\text{ tokens}}$；
   - 每 Token 的 LLM KV Cache 字节数（K 和 V 各占一份，FP16 = 2 字节）：
     $$2 \times 32\text{ layers} \times 8\text{ kv\_heads} \times 128\text{ dim} \times 2\text{ B} = 131{,}072\text{ B} = 128\text{ KB/token}$$
   - 仅视觉部分的 KV Cache 显存：
     $$3{,}645 \times 128\text{ KB} = 466{,}560\text{ KB} \approx \mathbf{455.6\text{ MB}}$$
     （若为 32 帧视频，单条并发请求视觉 KV 将超过 $2.9\text{ GB}$！）

2. **采用 $3 \times 3$ 空间-通道折叠压缩后**：
   - 每个 Tile 从 $27 \times 27$ 折叠为 $(27/3) \times (27/3) = 9 \times 9 = 81$ 个视觉 Token（原 $9$ 个相邻向量拼接到通道维后经 MLP 映射至 $d_{\text{llm}}$）；
   - 总视觉 Token 数锐减为：$N_v' = 5 \times 81 = \mathbf{405\text{ tokens}}$（缩减至原来的 **$1/9$**）；
   - **视觉 KV Cache 显存**：降至 $455.6 / 9 \approx \mathbf{50.6\text{ MB}}$（节省 $88.9\%$）；
   - **LLM Prefill 自注意力核心计算量**：与 $N_v^2$ 成正比，直接降至原来的 **$(1/9)^2 = 1/81$**，同时 LLM FFN Prefill 计算量也降至原来的 $1/9$，在不丢失高清文档 OCR 细粒度信息的前提下，实现端到端首字延迟（TTFT）数量级提速！

{% enddetails %}
