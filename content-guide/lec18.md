本精学指南面向 AI 基础设施与深度学习系统工程师，围绕 MIT 6.5940 **Lecture 18：高效扩散模型 II** 展开深度数学推导与硬件级系统拆解。你将透彻掌握现代图像与视频扩散模型（FLUX、PixArt-$\Sigma$、SANA、HunyuanVideo、Wan 2.1/2.2）在**算力受限（Compute-Bound）**、**3D 长序列注意力墙**、**4-bit/2-bit 离群值量化与 GPU 内核融合**、**多卡移位并行**以及**任意步流映射蒸馏**五大维度的工程本质。

---

## 1. 全栈视角：为什么扩散模型的性能瓶颈与 LLM 截然不同？

学习高效扩散系统之前，必须首先从硬件 Roofline 角度区分 **LLM 自回归解码（Decode）** 与 **扩散 Transformer（DiT）去噪推理**：

- **LLM Decode（Batch Size = 1）**：每步仅输入 1 个新 Token（矩阵-向量乘 GEMV），算术强度 $\mathrm{AI} \approx 1\text{ FLOP/Element}$，深度处于 **Memory-Bandwidth Bound（访存受限）**。因此 LLM 推理中 **W4A16（仅权重量化，如 AWQ / GPTQ）** 就能带来近 $3\sim 4\times$ 的实测提速。
- **Diffusion DiT（即使 Batch Size = 1）**：单步去噪必须并行处理整张图像的数千个 Patch Token（如 $1024\times 1024$ 图像约 $4096$ Tokens）或整段视频的数万个时空 Token（如 5 秒视频 $L > 70\text{k}$ Tokens），全部线性层都是大矩阵乘（GEMM），深度处于 **Compute Bound（算力受限）** 甚至 **Attention 二次算力墙**。

<div class="callout" markdown="1">
**核心工程洞察：扩散模型加速的“五道墙”与逐层破壁路线**

1. **Token 数量墙（架构源头）**：高倍率潜空间压缩（**DC-AE $32\times$**）+ 线性注意力（**SANA**）从源头压缩 $N$ 与注意力复杂度。
2. **多卡通信墙（高分并行）**：**DistriFusion** 移位分块并行，利用相邻时间步的特征相似性，用上一步过时激活重叠隐藏 `AllGather` 通信。
3. **3D 注意力二次墙（视频长序列）**：$L > 70\text{k}$ 时 3D Full Attention 占 $>80\%$ 耗时 $\to$ **SVG / SVG2 / Radial Attention** 将复杂度压至稀疏块或 $O(L \log L)$。
4. **线性层算力墙与量化离群值墙**：注意力加速后 Linear 层重新占 $65\%$ 算力 $\to$ W4A16 无加速，必须做 **W4A4**（**SVDQuant + Nunchaku 算子融合**、视频动态离群值 **DeltaQuant**、自回归 2-bit KV-Cache **Quant VideoGen**）。
5. **去噪步数墙（串行迭代）**：数十步 ODE 采样无法跨步并行 $\to$ **AnyFlow** 在线策略流映射蒸馏，实现 4–32 NFE 任意步单调提质。
</div>

下表汇总了高效扩散模型（Part I & II 串联）的核心系统方案与硬件机理：

| 系统 / 论文 | 攻克瓶颈 | 核心数学 / 算法机制 | 硬件级加速机理 | 关键实测收益 |
| :--- | :--- | :--- | :--- | :--- |
| **SANA**（DC-AE + Linear DiT） | 高分图像 Token 爆炸与 $O(N^2)$ 注意力 | $32\times$ 深度压缩自编码器 + ReLU 线性注意力 + Mix-FFN | 将 $O(N^2 d)$ 结合律改写为 $O(N d^2)$，Token 数骤减 $4\sim 16\times$ | 消费级 GPU 秒级生成 4K 图像 |
| **DistriFusion**（CVPR 2024） | 多卡高分推理的层间同步通信阻塞 | 移位分块并行（复用 $t-1$ 步远程 Patch 激活） | 异步 `AllGather` 与当前步计算流完全重叠 | 多卡近线性吞吐加速且近乎无损 |
| **Sparse VideoGen（SVG）**（ICML 2025） | 视频 3D Full Attention（$>80\%$ 耗时） | 在线 1% 采样区分空间头 / 时间头 | Token$\to$Frame-major 转置消除跨步访存（块加速 $1.7\times$） | HunyuanVideo **$2.33\times$**（含 FP8） |
| **Sparse VideoGen2（SVG2）**（NeurIPS 2025） | 位置分块仅 27.9% 有效算力 | $Q, K$ 语义 k-means 无损置换 + Top-$p$ 簇选 | 质心缓存加速 k-means $76\times$ + 动态块核消除 Padding | 有效算力升至 **86.6%**；HunyuanVideo **$2.30\times$** |
| **Radial Attention**（NeurIPS 2025） | 动态 Profiling 开销与长视频 $O(L^2)$ 扩展 | 统一时空能量衰减静态对角带掩码 | 静态免 Profiling 块稀疏，严格 **$O(L \log L)$** | $4\times$ 长视频训练省 **$4.4\times$**、推理快 **$3.7\times$** |
| **SVDQuant + Nunchaku**（ICLR 2025） | 单 Batch Compute-Bound 下 W4A4 离群值崩坏 | SmoothQuant 迁移 + $r=32$ 16-bit SVD 低秩吸收 | 双核融合共享输入 $\hat{X}$ 与共享输出 $Y$（核提速 $1.43\times$） | Laptop 4090 **$10.1\times$**；Desktop 4090/5090 **$3.0\times$** |
| **DeltaQuant**（CVPR 2026） | 视频扩散激活离群值跨时间步剧烈漂移 | 3D 时空立方体高精度均值 Core Token + 4-bit Delta | 实时吸收动态离群值，解开 Linear 65% 算力瓶颈 | 720p **$4.6\times$** / 480p **$7.2\times$**；全栈组合 **$112\times$** |
| **Quant VideoGen**（ICML 2026） | 自回归长视频 KV-Cache 显存墙（$>30\text{ GB}$） | 语义聚类减质心 + 渐进式残差 2-bit 量化 | 误差从 $10^2$ 降至 $10^{-1}$，平滑摊销 $<4\%$ 延迟 | KV 显存降 **$7\times$**（34 GB $\to$ 5 GB），单卡 4090 跑 8B |
| **AnyFlow** | 一致性蒸馏步数增加反退化 & 难继续微调 | MeanFlow（JVP-free）任意跃迁 $z_t\to z_r$ + On-Policy DMD | 捷径反向模拟消除曝光偏差，兼容因果/双向与 FSDP | 4 NFE 84.05 $\to$ 32 NFE 84.41，支持机器人/智驾微调 |

---

## 2. 视频扩散长序列加速：从时空稀疏到 $O(L \log L)$ 放射状注意力

### 2.1 为什么 3D Full Attention 吃掉了 80% 以上的算力？

视频 DiT 的序列长度为 $L = f \cdot s + t$（$f$ 为潜在帧数，$s$ 为每帧视觉 Token 数，$t$ 为文本 Token 数）。以 HunyuanVideo / Wan 2.2 生成 5 秒 720p 视频为例，$L \approx 72{,}000$，模型隐藏维度 $d = 3072$。我们来算一笔精确的算力账：

- **单层 3D Full Attention 算力**（$Q K^\top$ 与 $P V$ 两次核心矩阵乘）：
  $$\mathrm{FLOPs}_{\text{Attn}} = 4 L^2 d \approx 4 \times (7.2 \times 10^4)^2 \times 3072 \approx 6.37 \times 10^{13}\text{ FLOPs（单层 63.7 TFLOPs）}$$
- **单层线性投影与 FFN 算力**（QKV + O 投影 $4 \times 2 L d^2$，FFN 升维 $4d$ 再降维 $2 \times 2 L d (4d) = 16 L d^2$，合计约 $24 L d^2$）：
  $$\mathrm{FLOPs}_{\text{Linear}} = 24 L d^2 \approx 24 \times (7.2 \times 10^4) \times 3072^2 \approx 1.63 \times 10^{13}\text{ FLOPs（单层 16.3 TFLOPs）}$$
- **算力占比**：$\frac{63.7}{63.7 + 16.3} \approx \mathbf{79.6\%}$！这与 Slide 59 中实测 Wan2.2 BF16 的 Attention 占比 **80.9%**（9.75 PF vs Linear 2.24 PF）严丝合缝！

### 2.2 Sparse VideoGen（SVG）：在线 Head 分类与 GPU 合并访存布局转置

SVG 的核心发现是：视频 DiT 的注意力头天然分化为**空间头（同帧稠密）**与**时间头（跨帧同位置稠密）**，且分化随 Prompt 和去噪步动态漂移。SVG 对每个头采样 1% 的 Query 在线比对两种掩码与全注意力的 MSE（开销仅 ~3%），但在 GPU 实现上遭遇了关键的内存硬件陷阱：

```text
【默认 Frame-Major 内存布局】  形状: [f 帧, s 空间Token, d]
  帧 0: [ T(0,0) T(0,1) ... T(0,s-1) ]   <-- 空间头访问帧 0: 连续访存 (Coalesced, 高效)
  帧 1: [ T(1,0) T(1,1) ... T(1,s-1) ]
  ...
  帧 f-1:[ T(f-1,0) T(f-1,1) ... T(f-1,s-1) ]
           ^
           |___ 时间头访问空间位置 0 的所有帧: 步长 Stride = s (非连续!)
                每次加载 128B 缓存行绝大部分数据被丢弃，无法装入连续 MMA Tile

       ==================== Token -> Frame-Major 转置 ====================

【转置后 Spatial-Major 内存布局】  形状: [s 空间Token, f 帧, d]
  位置 0: [ T(0,0) T(1,0) ... T(f-1,0) ] <-- 时间头访问位置 0: 完全连续稠密块!
  位置 1: [ T(0,1) T(1,1) ... T(f-1,1) ]     直接复用 FlashAttention-2/3 稠密 Tile 内核
```

正是这一数学上完全无损的内存布局转置，彻底消除了时间头的跨步随机访存（Strided Memory Access），使稀疏注意力内核比朴素稀疏实现快 **$1.7\times$**，逼近理论速度上限；叠加 FP8 后在 HunyuanVideo 上拿到 **$2.33\times$** 端到端加速。

### 2.3 Sparse VideoGen2（SVG2）：语义感知重排的无损证明与质心缓存

SVG 依然局限于“物理位置块”：当视频中物体快速运动时，同一个语义物体在不同帧位于不同空间坐标，固定位置分块导致有效算力利用率仅 **27.9%**。

SVG2 提出对 $Q, K$ 执行 **k-means 语义聚类**，再用置换矩阵 $P \in \{0,1\}^{L \times L}$（每行每列恰有一个 1，满足正交性 $P^\top P = P P^\top = I$）把同簇 Token 重排到连续位置。下面给出该操作**严格无损（$O' = O$）**的代数证明：

设重排后的张量为 $Q' = P Q, K' = P K, V' = P V$（在实际中 $Q, K$ 可使用相同或各自簇置换 $P_Q, P_K$，以 $P_Q, P_K$ 一般形式证明如下）：

$$
O_{\text{perm}} = \mathrm{softmax}\!\left(\frac{(P_Q Q)(P_K K)^\top}{\sqrt{d}}\right)(P_K V)
$$

因为 $\mathrm{softmax}$ 逐行独立作用，行置换矩阵 $P_Q$ 可直接提到 $\mathrm{softmax}$ 外部；对每一行内的列向量做列置换 $P_K^\top$ 后再做归一化指数，结果等价于对原 $\mathrm{softmax}$ 矩阵做同样列置换 $P_K^\top$：

$$
\mathrm{softmax}\!\left(\frac{P_Q Q K^\top P_K^\top}{\sqrt{d}}\right) = P_Q \cdot \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) \cdot P_K^\top
$$

右乘 $P_K V$ 后，由 $P_K^\top P_K = I$ 立即消去 $P_K$，再左乘逆置换 $P_Q^\top$ 还原原始 Token 顺序：

$$
O' = P_Q^\top O_{\text{perm}} = P_Q^\top P_Q \cdot \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) \underbrace{P_K^\top P_K}_{I} V = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V = O
$$

**证明完毕**：语义置换本身引入 **0 数学误差**，却将分散在全图的语义高权重集中到了少数连续块中，把有效算力利用率从 **27.9%** 暴涨至 **86.6%**！在此基础上：
1. **Top-$p$ 动态簇筛选**：仅用簇质心计算粗粒度得分（开销 $<1\%$），按累积概率 $p$ 截取所需簇，将密度再砍 $2.3\times$；
2. **质心缓存（Centroid Cache）**：相邻去噪时间步中 Token 语义结构高度连续，复用上一步质心初始化使 k-means 几乎一步收敛，提速 **$76\times$**；
3. **动态变长块核（Dynamic-Block Kernels）**：原生支持不同簇大小的非均匀块矩阵乘，彻底消除补零（Padding）算力浪费。

### 2.4 Radial Attention：从能量衰减到严格 $O(L \log L)$ 的静态放射状掩码

SVG 和 SVG2 都属于“动态稀疏”，既需要在线决策开销，也难以在**训练与长视频长度外推**中直接使用。**Radial Attention** 将时空注意力衰减统一建模为一张**静态可训练的放射状对角带掩码**：

```text
           帧 0     帧 1     帧 2     帧 3     帧 4     帧 5     帧 6     帧 7
帧 0  [  ██████ | ████   | ██     | ██     | █      | █      | █      | █      ]
帧 1  [  ████   | ██████ | ████   | ██     | ██     | █      | █      | █      ]
帧 2  [  ██     | ████   | ██████ | ████   | ██     | ██     | █      | █      ]
帧 3  [  ██     | ██     | ████   | ██████ | ████   | ██     | ██     | █      ]
         ^        ^        ^--------^        ^--------------------------^
        Band 0   Band 1      Band 2                     Band 3
        距离 0   距离 1     距离 2..3                 距离 4..7
       全宽 w=s  宽 s/2      宽 s/4                    宽 s/8
      (1个对角) (2个对角)  (2×2个对角)               (2×4个对角)
```

**严格复杂度推导**：
设帧数为 $f$，每帧 Token 数为常数 $s$，文本长度 $t$ 为常数，总长度 $L = f s + t = \Theta(f s)$。将 $f \times f$ 帧级矩阵划分为对称的对角带 $k = 0, 1, \dots, K$，其中 $K = \lceil \log_2 f \rceil - 1$，加上下三角对称带总计 $2\lceil \log_2 f \rceil - 1$ 条带：

- **中心带（$k=0$）**：帧距 $\Delta f = 0$，共 $f$ 个帧块，每块全计算（宽度 $w_0 = s$），元素数为 $f \cdot s^2$。
- **第 $k$ 外带（$k \ge 1$）**：覆盖帧距 $\Delta f \in [2^{k-1}, 2^k)$，单侧包含约 $2^{k-1} \cdot f$ 个帧块（面积比上一带扩大 $2\times$），但每个 $s \times s$ 帧块内部仅保留宽度为 $w_k = \max(1, s / 2^k)$ 的中心对角带（计算密度减半为 $1/2$）。因此第 $k$ 带的总非零元素数为：
  $$\mathrm{NNZ}_k \le 2 \cdot (2^{k-1} f) \cdot \left(s \cdot \frac{s}{2^k}\right) = f s^2 = \mathcal{O}(L \cdot s) = \mathcal{O}(L)$$
- **全图总计算量**：把所有 $2\lceil \log_2 f \rceil - 1$ 个带相加，每个带贡献恒定的 $\mathcal{O}(L)$，故总计算复杂度为：
  $$\mathrm{Total\ FLOPs} = \sum_{k=0}^{K} \mathrm{NNZ}_k \cdot d = \mathcal{O}\!\left(f s^2 \log f \cdot d\right) = \mathcal{O}(L \log L)$$

由于该掩码完全静态且可微，只需在 1 台 H100 节点上用 LoRA 微调 ~20 小时（171 GPU Hours vs Dense 的 746 GPU Hours，省 **$4.4\times$**），即可将 HunyuanVideo 与 Wan2.1 14B 扩展至 **$4\times$ 长视频**，推理速度分别提升 **$3.7\times$** 与 **$2.0\times$**，还能与任意 Style LoRA 直接线性叠加。

---

## 3. 4-Bit 扩散量化深度剖析：SVDQuant / Nunchaku、DeltaQuant 与 Quant VideoGen

### 3.1 为什么单 Batch 扩散模型必须做 W4A4？（Roofline 推导）

考察 FLUX.1-dev 中一个典型 DiT 线性层：$Y = X W$，其中 $X \in \mathbb{R}^{M \times K}, W \in \mathbb{R}^{K \times N}$，以 $1024\times 1024$ 图像为例，Token 数 $M = 4096$，通道数 $K = N = 3072$。

- **计算量**：$2 M K N = 2 \times 4096 \times 3072^2 \approx 7.73 \times 10^{10}\text{ FLOPs}$。
- **FP16/BF16（2 Bytes/elem）访存量**：$2(MK + KN + MN) = 2(4096\times 3072 + 3072^2 + 4096\times 3072) \approx 6.92 \times 10^7\text{ Bytes}$。
- **算术强度（Arithmetic Intensity）**：
  $$\mathrm{AI}_{\text{BF16}} = \frac{7.73 \times 10^{10}}{6.92 \times 10^7} \approx \mathbf{1117\text{ FLOPs/Byte}}$$

对比硬件 Roofline 拐点（Ridge Point = 峰值算力 / 显存带宽）：
- **RTX 4090**：FP16 Tensor Core 330 TFLOPS / 1.0 TB/s = **330 FLOPs/Byte**；
- **NVIDIA B200**：FP16 4.5 PFLOPS / 8.0 TB/s = **562.5 FLOPs/Byte**。

因为 $1117 \gg 562.5 > 330$，扩散模型即便在 **Batch Size = 1** 时也远位于 Roofline 的**水平算力天花板（Compute-Bound）**之上！这就从第一性原理彻底解释了 Slide 40 与 Slide 54 的现象：
- **W4A16（NF4 / `INT4×FP16`）** 仅减少了权重读取字节数，但矩阵乘依然在 FP16 Tensor Core 上执行，水平屋顶高度不变，因此在 Desktop RTX 4090 上单步延迟反而从 657 ms 微增至 660 ms（反量化开销抵消收益）！
- 只有 **W4A4（`INT4×INT4` 或 Blackwell 原生 `FP4×FP4`）** 才能将水平屋顶抬升至 FP16 的 **$4\times$**（B200 上 FP4 达 18 PetaFLOPS / 9 PetaMACS），在 Desktop RTX 4090 与 RTX 5090 上均兑现 **$3.0\times$** 实测单步加速；在显存仅 16 GB 的 Laptop RTX 4090 上更因同时消除 CPU Offloading 达成 **$10.1\times$** 加速！

### 3.2 SVDQuant：为什么“先 Smooth、再 SVD 低秩吸收”能攻克 W4A4？

![Lecture 18 Slide 41：PixArt-Σ 上 W4A4 量化的视觉退化对比——FP16 基线（Image Reward 0.931） vs 朴素 4-bit 量化（-1.12） vs 平滑量化（0.508）](/assets/images/lec18_s41.png)

直接把权重和激活都压到 4-bit（仅 $2^4 = 16$ 个离散档位）时，如 Slide 41 所示，朴素 W4A4 会彻底崩坏（Image Reward $-1.12$）。下面通过两步数学变换拆解 **SVDQuant** 如何打破僵局：

#### 步骤 1：逐通道平滑（Smoothing）将激活离群值集中迁移至权重

引入对角缩放矩阵 $\Lambda = \operatorname{diag}(s_1, \dots, s_{C_{in}})$，保证矩阵乘数学等价：

$$
Y = X W = \underbrace{(X \Lambda^{-1})}_{\hat{X}} \underbrace{(\Lambda W)}_{\hat{W}}
$$

选取平滑因子 $s_j = \frac{\max_i |X_{ij}|^\alpha}{\max_k |W_{jk}|^{1-\alpha}}$（典型 $\alpha \in [0.5, 0.8]$）：
- 激活中极端的离群通道被大幅压平（Slide 44–49 演示中 $|\hat{X}|$ 峰值从 $10 \to 2$），4-bit 有效比特率大幅提升；
- **副作用**：离群值并没有消失，而是被全部转移到了 $\hat{W}$ 的对应行上！$|\hat{W}|$ 的峰值从 $2$ 膨胀至 $4.5$（真实权重分布中飙升至 ~20）。在 W8A8（256 档）下权重尚能扛住，但在 W4A4（16 档）下 $\hat{W}$ 直接崩溃，导致单纯 Smoothing 只能恢复到 Image Reward 0.508。

#### 步骤 2：截断 SVD 低秩分支精准“吸走”权重离群值

关键几何洞察：**由于 $\hat{W}$ 的大幅值离群值是被少数通道放大所主导的，它们在矩阵谱空间中高度集中于前几个最大奇异值（低秩结构）！**

对平滑后的权重 $\hat{W} \in \mathbb{R}^{C_{in} \times C_{out}}$ 做奇异值分解 $\hat{W} = U \Sigma V^\top$，截取前 $r = 32$ 个主奇异值拆成高精度低秩分支与残差：

$$
\hat{W} = \underbrace{U_{:,:r} \Sigma_{:r,:r}^{1/2}}_{L_1 \in \mathbb{R}^{C_{in}\times r}} \underbrace{\Sigma_{:r,:r}^{1/2} V_{:,:r}^\top}_{L_2 \in \mathbb{R}^{r\times C_{out}}} + \underbrace{(\hat{W} - L_1 L_2)}_{R \in \mathbb{R}^{C_{in}\times C_{out}}}
$$

从而线性层计算分解为两条并行路径：

$$
Y = \hat{X} \hat{W} \approx \underbrace{\hat{X} L_1 L_2}_{\text{16-bit 高精度低秩分支}} + \underbrace{Q_{4}(\hat{X}) Q_{4}(R)}_{\text{W4A4 低比特主分支}}
$$

- **残差动态范围骤降**：提取 $r=32$ 后，残差 $|R| = |\hat{W} - L_1 L_2|$ 的峰高从 $4.5$ 骤降至 **$0.05$**（真实分布最大值从 ~20 压回 $<2$），彻底消除离群值；
- **几乎零参数/算力开销**：对于 $C_{in} = C_{out} = 3072, r = 32$，低秩分支参数量为 $32 \times (3072 + 3072) = 1.97 \times 10^5$，仅占原权重 $3072^2 = 9.44 \times 10^6$ 的 **2.08%**；其计算量同样仅为原层的 **2.08%**！

<div data-widget="mit-quant-lab"></div>

*(试着在上方交互实验室中将位宽设为 `4 bit`，对比权重上限 `r_max = 4.5`（平滑后未吸收离群值）与 `r_max = 0.5`（SVD 吸收后残差）对应的量化步长 Scale $S$ 与最大舍入误差 $S/2$，感受动态范围压缩 $9\times$ 带来的精度跃升！)*

### 3.3 Nunchaku 引擎：如何通过双核融合把低秩开销从 43% 压至近乎为零？

既然 $r=32$ 低秩分支只占 $2.1\%$ FLOPs，为什么朴素实现（Naïve）反而会让算子延迟从 ~322 μs 暴涨到 ~461 μs（额外慢了 $1.43\times$）？

答案在于 **HBM 访存墙（Memory-Bound Overhead of Skinny GEMMs）**：
- `Down Proj`（$M \times C_{in}$ 乘 $C_{in} \times 32$）和 `Up Proj`（$M \times 32$ 乘 $32 \times C_{out}$）是典型的瘦长矩阵乘（Skinny GEMM），算术强度极低（$\mathrm{AI} \le 32$）；
- 朴素执行 4 个独立 CUDA Kernel 时，高精度的 $\hat{X} \in \mathbb{R}^{M \times C_{in}}$ 要被 Quantize 和 Down Proj **重复读 2 次**，输出矩阵 $Y \in \mathbb{R}^{M \times C_{out}}$ 要被 4-bit GEMM 和 Up Proj **重复读写 2 次**！

**Nunchaku** 发现左侧两核**共享输入 $\hat{X}$**、右侧两核**共享输出 $Y$**，将其融合为**两个高度定制的 GPU Kernel**：

```text
                       ┌─────── Fused Kernel 1 (22 μs) ───────┐
                       │         [ 仅从 HBM 读 1 次 X̂ ]        │
                       │    ┌─> Online Quantize ──> Q_X̂, s_X̂  │──┐
  HBM: X̂ (FP16) ──────>│────┤   (4-bit 打包 + 逐组Scale)       │  │
  [M × C_in]           │    └─> Down Proj (X̂·L1) ─> Z (FP16)  │  │
                       │        [M × 32, 极小!]               │  │
                       └──────────────────────────────────────┘  │
                                            │                    │
                                            v                    v
                       ┌─────── Fused Kernel 2 (300 μs) ─────────┴──────────┐
                       │                                                    │
                       │   W4A4 GEMM: (s_X̂ · s_R) · (Q_X̂ × Q_R) ──┐         │
                       │              (4-bit Tensor Core MMA)      │         │
                       │                                           v (片上寄存器)
                       │   Up Proj:   Z · L2  ─────────────────> [ ⊕ 融合累加 ] ──> HBM: Y (FP16)
                       │              (片上 Epilogue 计算)                    [仅写 1 次 Y]
                       └────────────────────────────────────────────────────┘

  性能账本 (Slide 52 实测):
  - Naïve 4-Kernel:  461 μs (Quantize + Down Proj + 4-bit Compute + Up Proj)
  - Nunchaku 2-Kernel: 22 μs + 300 μs = 322 μs  ==> 算子提速 1.43× !
```

![Lecture 18 Slide 53：SVDQuant 与 NF4、ViDiT-Q、朴素 INT4 在 FLUX.1-dev（25步）和 PixArt-Σ（20步）上的画质、LPIPS、显存与端到端延迟对比](/assets/images/lec18_s53.png)

如 Slide 53 所示，借助 SVDQuant + Nunchaku，FLUX.1-dev 在 W4A4 下不仅显存从 22.7 GiB 降至 **6.5 GiB（少 $3.5\times$）**、端到端耗时从 111.7 s 压到 **12.9 s（快 $8.7\times$）**，其感知失真指标 **LPIPS = 0.223** 甚至全面优于 16-bit 激活的 **NF4（W4A16，LPIPS = 0.272）**！

### 3.4 DeltaQuant（CVPR 2026）：破解视频扩散中跨时间步漂移的激活离群值

![Lecture 18 Slide 61：视频扩散中激活离群值随去噪时间步剧烈漂移——基于 timestep=0 校准的固定平滑因子在 timestep=20 处反而制造出新的离群值与低有效比特问题](/assets/images/lec18_s61.png)

当用 Radial Attention + SageAttention 把 Wan2.2 的注意力计算量砍掉 $8.5\times$（9.75 PF $\to$ 1.14 PF）后，**Linear 层占比反弹至 65.0%**（Slide 59），成为头号瓶颈。但把图像时代的静态平滑搬到视频扩散上会遭遇致命失效（Slide 61）：
- 视频扩散不同去噪时间步（如 $t=0$ vs $t=20$）的激活幅值与离群通道剧烈漂移；
- 权重离线固化的唯一平滑因子 $\Lambda$ 无法同时拟合所有时间步——压平了 $t=0$，却把 $t=20$ 原本正常的通道放大成了新离群值。

**DeltaQuant** 发现了与 SVDQuant 完美对称的**时空激活对偶分解**：
- **SVDQuant**：用低秩分支在**权重侧**吸收静态离群值；
- **DeltaQuant**：把视频激活按时空邻近性划分为 $K$ 个 3D 立方体（每个立方体含 $V = t_b \times h_b \times w_b$ 个 Token），提取每个立方体的均值作为**高精度 Core Token** $\bar{x}^{(k)} \in \mathbb{R}^{1 \times C_{in}}$，把各 Token 减去均值得到微小残差 **Delta Tokens** $\tilde{X}^{(k)} = X^{(k)} - \mathbf{1}\bar{x}^{(k)}$。

线性层计算因此无损分解为：

$$
X^{(k)} W = \left(\mathbf{1}\bar{x}^{(k)} + \tilde{X}^{(k)}\right) W = \mathbf{1}\underbrace{\left(\bar{x}^{(k)} W\right)}_{\text{高精度分支，仅占 } 1/V \text{ 算力}} + \underbrace{Q_{4}(\tilde{X}^{(k)}) Q_{4}(W)}_{\text{4-bit 高吞吐主分支}}
$$

**为什么它极其优雅且高效？**
1. **实时动态追踪**：均值 Core Token 是在线按当前时间步、当前局部 3D 时空块实时计算的，天然免疫任何时间步的通道幅值漂移；
2. **幅值极度收缩**：Slide 63 实例中，原始激活跨通道从 $-10.0$ 跨越到 $+20.0$，减去 3D 立方体均值后所有 Delta 瞬间坍缩到 $[-1.2, +0.6]$；
3. **极低额外开销**：每个 3D 立方体只需对 1 个 Core Token 做高精度矩阵乘，再广播加回 $V$ 个输出 Token，算力开销仅占 $1/V$，从而在 Wan2.2 上将 720p 单步加速推进至 **$4.6\times$**（96.3 s $\to$ 21.1 s）、480p 推进至 **$7.2\times$**（48.2 s $\to$ 6.7 s），联合少步蒸馏与高效注意力达成惊人的 **$112\times$ 端到端视频生成加速**！

### 3.5 Quant VideoGen（ICML 2026）：自回归长视频的 2-Bit KV-Cache 量化

对于自回归长视频模型（如 LongCat-Video、HY-WorldPlay），随着帧数增长，KV-Cache 轻松突破 34 GB。由于 Key 向量存在幅值达 $\sim 10^2$ 的离群通道，传统 LLM 2-bit 方法（KIVI）PSNR 骤降至 21.6。**Quant VideoGen** 以两步免训练组合拳解决：

1. **语义感知平滑（Semantic-Aware Smoothing）**：对 KV Token 执行 k-means 语义聚类，每个向量减去所属簇质心 $\mu_{c(i)}$，把残差幅值从 $10^2$ 压到零附近（误差直降 $6.93\times\sim 7.08\times$）；由于聚类平滑在多步推理中摊销，延迟开销 $<4\%$。
2. **渐进式残差量化（Progressive Residual Quantization）**：对零均值残差 $R^{(0)} = K - \mu_{c(i)}$ 迭代执行多级粗到细量化：
   $$\hat{R}^{(m)} = Q_{\text{low}}(R^{(m-1)}), \qquad R^{(m)} = R^{(m-1)} - \hat{R}^{(m)}, \qquad \hat{K} = \mu_{c(i)} + \sum_{m=1}^{M} \hat{R}^{(m)}$$
   第一级即可将 MSE 砍掉 **$5.83\times$**，最终把 LongCat-Video 显存从 **34 GB 压至 5 GB（$7\times$ 压缩）** 同时维持 **PSNR = 28.7**，让 8B 长视频模型跑进单张 RTX 4090。

---

## 4. 架构与多卡并行深度专题：SANA 线性 DiT 与 DistriFusion 移位分块并行

本讲幻灯片多处展示的高效生成模型 **SANA**（如 Slide 1–3、Slide 73、Slide 83）以及高分辨率扩散多卡并行框架 **DistriFusion**，共同构成了 MIT HAN Lab 扩散加速版图的另外两大基石。下面从系统与数学第一性原理展开深度解析。

### 4.1 SANA：深度压缩自编码器（DC-AE）与 ReLU 线性注意力 DiT

传统文生图 DiT（如 PixArt-$\Sigma$、FLUX）在生成 $1024\times 1024$ 乃至 $4096\times 4096$ 超高分辨率图像时面临双重算力爆炸：传统 VAE 仅做 $8\times$ 空间下采样（4K 图像仍有 $512\times 512$ 潜空间，即便 $2\times 2$ Patchify 后 Token 数仍高达 $N = 65{,}536$），且 Softmax 注意力呈 $O(N^2)$ 增长。**SANA** 从架构源头彻底重构：

#### 1) Deep Compression Autoencoder（DC-AE $32\times$ 空间压缩）
- 传统 VAE 压缩率一旦超过 $8\times$ 就会出现严重的重构画质崩坏（优化困难）；
- **DC-AE** 引入**残差自编码（Residual Autoencoding）**：在下采样块中用 Pixel-Unshuffle + 通道分组均值构成恒等快捷通路，在上采样块中用通道复制 + Pixel-Shuffle 构成快捷通路，让神经网络只需学习空间下/上采样的**残差映射**，成功将无损空间压缩比推进至 **$32\times$ 甚至 $64\times$**；
- 算力红利：对于 $1024\times 1024$ 图像，$32\times$ DC-AE 直接压缩到 $32 \times 32 = 1024$ Tokens（比传统 $8\times$ VAE 的 $128\times 128$ 减少 **$16\times$** Token，即使对比 $2\times 2$ Patchify 后的 $4096$ Tokens 也减少 **$4\times$**），二次注意力理论成本直接骤降 **$16\times \sim 256\times$**！

#### 2) ReLU Linear Attention（结合律将 $O(N^2 d)$ 改写为 $O(N d^2)$）
SANA 用 **ReLU 线性注意力**取代标准 Softmax 注意力。设非负特征核函数 $\phi(x) = \mathrm{ReLU}(x)$，第 $i$ 个 Query 的输出为：

$$
O_i = \frac{\sum_{j=1}^{N} \big(\phi(Q_i)\phi(K_j)^\top\big) V_j}{\sum_{j=1}^{N} \phi(Q_i)\phi(K_j)^\top}
= \frac{\phi(Q_i)\!\left(\sum_{j=1}^{N} \phi(K_j)^\top V_j\right)}{\phi(Q_i)\!\left(\sum_{j=1}^{N} \phi(K_j)^\top\right)}
$$

关键在于**矩阵乘法结合律的改变**：
- 先对所有 $N$ 个 Token 累加计算全局键值统计量 $S = \sum_{j=1}^N \phi(K_j)^\top V_j \in \mathbb{R}^{d_h \times d_h}$ 与归一化向量 $z = \sum_{j=1}^N \phi(K_j)^\top \in \mathbb{R}^{d_h \times 1}$，耗时仅 $O(N d_h^2)$；
- 再用每个 $\phi(Q_i)$ 左乘紧凑矩阵 $S$ 并除以标量 $\phi(Q_i) z$，耗时同样为 $O(N d_h^2)$；
- 当生成 4K 图像（$N = 16{,}384$，单头维度 $d_h = 32$）时，$N / d_h = 512$，线性注意力计算量比 Softmax 注意力低两个数量级，且**完全无需构造 $N \times N$ 注意力矩阵**，显存呈 $O(N)$ 线性扩展！

#### 3) Mix-FFN（深度卷积弥补局部聚焦能力）与无位置编码（NoPE）
纯线性注意力的固有短板是缺乏 Softmax 的尖锐局部权重聚焦能力（高频细节易模糊）。SANA 在 FFN 内部嵌入 **$3\times 3$ 深度可分离卷积（Depthwise Conv）** 组成 **Mix-FFN**：

$$
\mathrm{MixFFN}(x) = W_2 \cdot \mathrm{SiLU}\!\Big(\mathrm{DWConv}_{3\times 3}\big(W_1 x\big)\Big)
$$

$3\times 3$ 深度卷积以几乎可忽略的 FLOPs（$9 N C$ vs 线性层 $2 N C^2$）高效捕获局部高频纹理，并隐式注入了 2D 空间位置信息，使 SANA 甚至能够完全省略显式位置编码（NoPE），配合 Flow-DPM-Solver 与轻量化解码器文本编码器（Gemma2），在笔记本 GPU 上实现秒级高质量图像生成。

---

### 4.2 DistriFusion：面向高分辨率扩散多卡推理的移位分块并行（Displaced Patch Parallelism）

当我们需要在多张 GPU 上为**单个高分辨率请求（Batch Size = 1）**降低端到端延迟（TTFT / Latency）时，常规的 Data Parallelism（数据并行）完全无能为力，必须对单张图像切分空间块（Patch Parallelism）。

#### 传统 Patch Parallelism 的通信墙
将特征图沿高度切分为 $P$ 个 Patch 分配到 $P$ 张 GPU 上：
- 逐点算子（LayerNorm、MLP、SiLU）完全本地并行；
- 但 **Self-Attention** 需要所有 GPU 的全局 $K, V$，**$3\times 3$ Conv** 需要相邻 GPU 的边界 Halo 像素。若每层都执行同步 `AllGather`，GPU 算力核心必须在每一层停下来空等跨卡 PCIe/NVLink 通信，扩展效率大幅塌缩。

#### DistriFusion 的核心洞察与异步流水线设计
DistriFusion 利用了扩散采样过程独有的**跨时间步激活高度相似性（Temporal Redundancy）**：在相邻去噪步 $t$ 与 $t-1$ 之间，绝大多数层的空间特征变化极其平缓（$\|A^{(t)} - A^{(t-1)}\|_F \ll \|A^{(t)}\|_F$）。

因此，在第 $t$ 步的每一层中，GPU $p$ 采用**移位分块激活（Displaced / Stale Patch Activations）**：
1. **本地新鲜 + 远端过时**：GPU $p$ 计算本地 Patch $p$ 的最新键值 $K_p^{(t)}, V_p^{(t)}$，同时从本地缓存直接读取其他 GPU 上一步传来的过时键值 $K_q^{(t-1)}, V_q^{(t-1)}\ (q \neq p)$，拼接出完整上下文立刻执行本地 Attention 计算（**零等待！**）；
2. **后台异步通信完全隐藏**：在同一时刻，GPU $p$ 启动独立通信 Stream，异步执行 `AllGather` 将本步最新算出的 $K_p^{(t)}, V_p^{(t)}$ 广播给其他卡，更新缓存供下一步 $t-1$ 使用！

```text
GPU p 执行时间轴（第 t 步，Layer l -> Layer l+1）:

Compute Stream:  [ 计算本地 Q_p^(t), K_p^(t), V_p^(t) ]──>[ 用 K_p^(t) + 缓存 K_q^(t-1) 算 Attention ]──>[ Layer l+1 ... ]
                                                       │                                             ^
Comm Stream:                                           └──> [ 异步 AllGather 广播 K_p^(t), V_p^(t) ] ─┘ (写入缓存供 t-1 步用)
                                                              |<=========== 与计算完全重叠 ===========>|
```

**通信完全隐藏的硬件条件与工程细节**：
- **隐藏条件**：设单层特征总字节数为 $B$，互联有效带宽为 $\mathrm{BW}_{\text{net}}$，单卡计算时间为 $T_{\text{comp}}(P)$。Ring AllGather 的通信时间为 $T_{\text{comm}} = \frac{P-1}{P} \cdot \frac{B}{\mathrm{BW}_{\text{net}}}$。只要满足
  $$T_{\text{comm}} \le T_{\text{comp}}(P)$$
  跨卡通信开销就被**100% 隐藏**！由于高分辨率图像（如 $2048\times 2048$）计算量按像素数平方或线性剧增，计算时间远长于通信时间，从而逼近理想的 $P\times$ 线性加速；
- **Warm-up 步同步**：在最初的 $1\sim 4$ 个高噪声去噪步中，特征变化剧烈且缓存尚未建立，DistriFusion 采用标准同步 `AllGather` 热身；
- **GroupNorm 同步校正**：局部 Patch 统计量偏差会导致拼接缝（Seam Artifacts），DistriFusion 同样利用上一步的全局统计量缓存结合本步本地修正，彻底消除拼接边界伪影。

---

## 5. 任意步视频蒸馏：AnyFlow 如何解决一致性蒸馏的“步数退化”？

![Lecture 18 Slide 73：课程进入推理优化第三支柱——蒸馏（Distillation）](/assets/images/lec18_s73.png)

### 5.1 为什么传统一致性模型步数越多反而越差？

回顾传统一致性蒸馏（Consistency Distillation / CM）的推理过程：模型学习一个将任意噪声状态 $z_t$ 直接映射到干净数据端点 $z_0$ 的函数 $f_\theta(z_t, t) \approx z_0$。若想执行多步推理（如 $t_1 > t_2 > \dots > 0$），一致性模型被迫采用**投影-重加噪（Project-and-Renoise）**循环：

$$
\hat{z}_0^{(k)} = f_\theta(z_{t_k}, t_k), \qquad z_{t_{k+1}} = \alpha_{t_{k+1}} \hat{z}_0^{(k)} + \sigma_{t_{k+1}} \epsilon_k
$$

每增加一步，就要对并不完美的 $\hat{z}_0^{(k)}$ 注入一次新的高斯噪声 $\epsilon_k$ 并重新去噪——高频细节在反复“去噪再加噪”中被系统性平滑与侵蚀，造成 Slide 75 中基线曲线**先升后降**的怪异退化。

### 5.2 AnyFlow：流映射半群性质 + JVP-Free MeanFlow + On-Policy DMD

**AnyFlow** 将学习目标从“端点映射 $z_t \to z_0$”升级为**任意两时刻间的流映射（Flow Map）** $\Phi_\theta(z_t, t, r) \approx z_r$（其中 $0 \le r \le t \le T$）：

$$
\Phi_\theta(z_t, t, r) = z_t + (r - t) u_\theta(z_t, t, r)
$$

其中 $u_\theta(z_t, t, r)$ 为从时刻 $t$ 到 $r$ 的**平均速度场（Mean Velocity）**。理想的 ODE 流映射严格满足**半群组合性质（Semigroup Property）**：

$$
\Phi( \Phi(z_t, t, s), s, r ) = \Phi(z_t, t, r), \qquad \forall\, r \le s \le t
$$

因此：
- **推理时无需重加噪**：无论预算为 4 NFE 还是 32 NFE，只需在时间轴 $[T, 0]$ 上划分任意网格，沿着流映射直接平滑接力推进，步数越多离散步长 $|r-t|$ 越小，精度**单调逼近教师 ODE 精确解**（AnyFlow-FAR：4 NFE 84.05 $\to$ 32 NFE 84.41）；
- **Stage 1（JVP-Free MeanFlow）**：标准连续时间 MeanFlow 需要对神经网络求时间导数，依赖高阶自动微分 **JVP（Jacobian-Vector Product）**，这在 14B 参数视频模型的 FSDP 分片与定制 FlashAttention 内核下既不支持又会令显存翻倍。AnyFlow 采用有限差分/无 JVP 形式化，配合 LoRA 学生模型与**捷径反向模拟（Backward Simulation）**——把长 Euler 轨迹直接用流映射跳过 $T \to t$ 和 $r \to 0$——以恒定训练开销扩展至 14B 规模；
- **Stage 2（On-Policy DMD）**：离线教师轨迹训练仍存在**曝光偏差（Exposure Bias）**（训练见到的都是教师状态，推理时滚雪球踩到学生自己的微小误差上）。阶段 2 让模型自己 Rollout，再用教师真实速度场 $v_{\text{real}}$ 与动态训练的伪造速度场 $v_{\text{fake}}$ 之差作为分布匹配梯度，把学生自身轨迹拉回真实数据流形；
- **保留可微调性**：因为学生学到的是忠实于连续物理流（Flow Map）的完整速度转移算子而非脆弱的离散端点捷径，蒸馏后的 4-NFE 模型依然能在机器人操控、自动驾驶轨迹等下游任务上直接微调修正物理错误。

![Lecture 18 Slide 83：MIT 6.5940 高效扩散模型两讲全知识体系总览](/assets/images/lec18_s83.png)

---

## 6. 深度推导与工程自测题

{% details 自测题 1：Wan2.2（72K Tokens）的瓶颈转移与组合加速定量验证 %}
**问题**：已知 Wan2.2 某次 72K Token 视频生成的原始 BF16 计算账本为（Slide 59）：Attention 占 9.75 PF，Linear 占 2.24 PF，Other 占 0.066 PF。
1. 当叠加 Radial Attention + SageAttention 将 Attention 压缩至 1.14 PF 后，计算端到端理论加速比与新的 Linear 层算力占比；
2. 再叠加 DeltaQuant 将 Linear 层压缩至 0.59 PF 后，计算相对阶段 1 的增量加速比及相对 BF16 基线的累计加速比；
3. 从阿姆达尔定律（Amdahl's Law）角度，说明为什么“只优化 Attention”或“只量化 Linear”都无法实现大倍率加速。

**解答**：
1. **阶段 0（原始 BF16）**：
   $$\text{Total}_0 = 9.75 + 2.24 + 0.066 = 12.056\text{ PF}$$
   Attention 占比 $= 9.75 / 12.056 = \mathbf{80.87\%}$，Linear 占比 $= 2.24 / 12.056 = \mathbf{18.58\%}$。
2. **阶段 1（+Radial & SageAttention）**：
   $$\text{Total}_1 = 1.14 + 2.24 + 0.066 = 3.446\text{ PF}$$
   - 相对 BF16 加速比 $= 12.056 / 3.446 = \mathbf{3.50\times}$（与 Slide 59 标注 $3.51\times$ 一致，微小差异源于小数四舍五入）；
   - 此时 Linear 占比跃升为 $2.24 / 3.446 = \mathbf{65.00\%}$，Attention 退居次席（$1.14 / 3.446 = 33.08\%$）。
3. **阶段 2（+DeltaQuant）**：
   $$\text{Total}_2 = 1.14 + 0.59 + 0.066 = 1.796\text{ PF}$$
   - 相对阶段 1 增量加速比 $= 3.446 / 1.796 = \mathbf{1.92\times}$（Slide 59 标注 $1.91\times$）；
   - 相对 BF16 累计加速比 $= 12.056 / 1.796 = \mathbf{6.71\times}$（Slide 59 标注 $6.70\times$）。
4. **阿姆达尔定律启示**：
   - 若仅将 Linear 量化提速 $4\times$ 而不优化 Attention，总加速比上限仅为 $\frac{1}{0.809 + 0.186/4 + 0.005} \approx \mathbf{1.16\times}$；
   - 若仅把 Attention 无限加速到 0 耗时而不优化 Linear，总加速比上限也卡死在 $\frac{1}{0.186 + 0.005} \approx \mathbf{5.2\times}$；
   - 这就是系统工程中**协同联合优化（Co-Optimization）**的威力：稀疏/量化注意力解开了第一瓶颈，紧接着 W4A4 DeltaQuant 精准打掉新暴露的 65% Linear 瓶颈，两者乘性叠加突破单点上限。
{% enddetails %}

{% details 自测题 2：SVDQuant + Nunchaku 的参数开销与 HBM 显存读写流量精确核算 %}
**问题**：设 DiT 线性层维度为 $M = 4096$，$C_{in} = C_{out} = 3072$，SVD 低秩分支秩 $r = 32$。假设 FP16 占 2 字节、INT4 占 0.5 字节（忽略极小的 Scale 张量）。
1. 计算 SVDQuant 相对纯 W4A4 的额外权重显存占比；
2. 对比 **Naïve 4-Kernel 实现** 与 **Nunchaku 2-Kernel 融合实现** 在该线性层上的总 HBM 读写流量（单位 MB），解释为何仅占 2% FLOPs 的低秩分支在非融合时带来了 43% 的延迟膨胀。

**解答**：
1. **额外权重显存**：
   - 4-bit 残差权重 $Q_R$：$3072 \times 3072 \times 0.5\text{ B} = 4.719\text{ MB}$；
   - 16-bit 低秩权重 $L_1, L_2$：$(3072 \times 32 + 32 \times 3072) \times 2\text{ B} = 0.393\text{ MB}$；
   - 额外显存占比 $= 0.393 / 4.719 \approx \mathbf{8.3\%}$（相对原 FP16 权重 $18.87\text{ MB}$ 仍实现 $18.87 / (4.719 + 0.393) \approx \mathbf{3.69\times}$ 压缩，与 Slide 54 实测 $3.6\times$ 完全吻合！）。
2. **HBM 读写流量对比**（令大激活矩阵 $\hat{X}, Y$ FP16 大小 $= 4096 \times 3072 \times 2\text{ B} = \mathbf{25.17\text{ MB}}$；INT4 激活 $Q_{\hat{X}} = 6.29\text{ MB}$；低秩中间结果 $Z = \hat{X} L_1$ FP16 $= 4096 \times 32 \times 2\text{ B} = \mathbf{0.26\text{ MB}}$）：
   - **Naïve 4-Kernel 流量**：
     - Kernel 1（Quantize）：读 $\hat{X}$（25.17 MB）+ 写 $Q_{\hat{X}}$（6.29 MB）= 31.46 MB；
     - Kernel 2（Down Proj）：再读 $\hat{X}$（25.17 MB）+ 读 $L_1$（0.20 MB）+ 写 $Z$（0.26 MB）= 25.63 MB；
     - Kernel 3（4-bit GEMM）：读 $Q_{\hat{X}}$（6.29 MB）+ 读 $Q_R$（4.72 MB）+ 写 $Y_1$（25.17 MB）= 36.18 MB；
     - Kernel 4（Up Proj + Add）：读 $Z$（0.26 MB）+ 读 $L_2$（0.20 MB）+ 读 $Y_1$（25.17 MB）+ 写最终 $Y$（25.17 MB）= 50.80 MB；
     - **Naïve 总 HBM 流量 = 144.07 MB**！
   - **Nunchaku 2-Kernel 融合流量**：
     - Fused Kernel 1（Quantize + Down Proj）：读 $\hat{X}$（25.17 MB）+ 读 $L_1$（0.20 MB）+ 写 $Q_{\hat{X}}$（6.29 MB）+ 写 $Z$（0.26 MB）= 31.92 MB；
     - Fused Kernel 2（4-bit GEMM + Epilogue Up Proj）：读 $Q_{\hat{X}}$（6.29 MB）+ 读 $Q_R$（4.72 MB）+ 读 $Z$（0.26 MB）+ 读 $L_2$（0.20 MB）+ 写最终 $Y$（25.17 MB）= 36.64 MB；
     - **Nunchaku 总 HBM 流量 = 68.56 MB**！
3. **结论**：通过共享输入 $\hat{X}$ 和共享输出 $Y$，Nunchaku 直接砍掉了 **75.51 MB（52.4%）的冗余 HBM 读写流量**！在 RTX 4090（1 TB/s 带宽）上，省下的 75.5 MB 传输加上少启动 2 个 Kernel 恰好对应约 $75\sim 140\ \mu\text{s}$ 延迟，精准解释了 Slide 52 中从 461 μs 降至 322 μs（**$1.43\times$**）的硬件根源。
{% enddetails %}

{% details 自测题 3：DistriFusion 多卡通信隐藏条件与分辨率敏感度分析 %}
**问题**：假设一个 DiT 模型的单层 Attention 在 $P$ 张通过 PCIe 4.0（有效集合通信带宽 $\mathrm{BW}_{\text{net}} = 20\text{ GB/s}$）互联的 RTX 4090（FP16 有效算力 $200\text{ TFLOPS}$）上运行 DistriFusion。模型隐藏维度 $d = 2048$，FP16 精度（2 B/elem）。
1. 推导出单层 Attention 中 $K, V$ 异步 `AllGather` 通信时间 $T_{\text{comm}}$ 与单卡本地 Attention + FFN 计算时间 $T_{\text{comp}}(P)$ 随序列长度 $N$ 的标度律；
2. 判断当 $P = 4$ 时，低分辨率（$N = 256$）与高分辨率（$N = 4096$）两种场景下通信能否被计算完全隐藏？

**解答**：
1. **通信与计算标度律**：
   - **通信时间**：每层需要同步完整的 $K, V$ 两个张量（总大小 $B = 2 \times N \times d \times 2\text{ B} = 4 N d\text{ Bytes}$）。使用 Ring AllGather 时：
     $$T_{\text{comm}} = \frac{P-1}{P} \cdot \frac{4 N d}{\mathrm{BW}_{\text{net}}} \propto \mathcal{O}(N d)$$
   - **单卡本地计算时间**：每张卡分担 $N/P$ 个 Query，但要与全部 $N$ 个 $K, V$ 做注意力（$4 (N/P) N d = 4 N^2 d / P$ FLOPs），加上本地线性投影与 FFN（约 $24 (N/P) d^2$ FLOPs）：
     $$T_{\text{comp}}(P) = \frac{4 N^2 d + 24 N d^2}{P \cdot F_{\text{peak}}}$$
   - **完全隐藏判据**（$T_{\text{comm}} \le T_{\text{comp}}(P)$，两侧消去 $4 N d / P$）：
     $$(P - 1) \cdot \frac{F_{\text{peak}}}{\mathrm{BW}_{\text{net}}} \le N + 6 d$$
2. **数值代入验证**（$P = 4$，$d = 2048$，$F_{\text{peak}}/\mathrm{BW}_{\text{net}} = 200\times 10^{12} / (20\times 10^9) = 10{,}000\text{ FLOPs/Byte}$）：
   - 左侧门槛：$(4 - 1) \times 10{,}000 = 30{,}000$；
   - 低分辨率（$N = 256$）：右侧 $N + 6d = 256 + 12{,}288 = 12{,}544 < 30{,}000$，**通信无法隐藏**（如果进一步看纯 Attention 部分 $N = 256 \ll 30{,}000$，严重通信受限，甚至比单卡更慢）；
   - 高分辨率（$N = 16{,}384 \sim 32{,}768$，如 2K/4K 图像或视频，或换用 NVLink $\mathrm{BW}_{\text{net}} = 300\text{ GB/s}$ 使门槛降至 $2{,}000$）：右侧轻松超过门槛，**`AllGather` 被 100% 隐藏在计算流背后**，实现近 $P\times$ 线性推理加速！
   - **工程结论**：DistriFusion 专为高分辨率/高算力密度场景设计；同时这也解释了为什么卡数 $P$ 增大到一定程度（$P - 1$ 变大）时，必须匹配更高分辨率或更高互联带宽（NVLink）才能维持线性扩展。
{% enddetails %}
