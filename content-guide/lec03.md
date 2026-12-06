本精学指南面向系统工程师与深度学习算法研究者，对 MIT 6.5940 Lecture 03（模型剪枝与稀疏化 I）进行**硬件微架构级**与**数学优化级**的深度拆解。我们不仅完整覆盖讲义的全部核心内容与图示，还将重点补全：**六级剪枝粒度谱系（含 NVIDIA Ampere 2:4 稀疏 Tensor Core 硬件数据流与压缩率精确推导）**，以及**从 $L_1/L_2$ 幅值、一阶泰勒、二阶 OBD/OBS 海森矩阵到 SparseGPT 与 Wanda 的完整统一数学推导**。

---

## 一、系统全局视角：为什么“减参数”本质是解决访存与能耗墙

### 1.1 高效推理技术栈中的剪枝定位

在 MIT 6.5940 的高效推理体系中，**剪枝（Pruning）**、**量化（Quantization）**、**神经架构搜索（NAS）**与**知识蒸馏（KD）**从正交维度压缩计算图：剪枝减少张量中的**非零元素个数（$L_0$ 稀疏度）**，量化压缩每个非零元素的**位宽（Bit-width）**，二者联合即可实现 Deep Compression 式的乘积级压缩。

![Lecture 3 Slide 2：高效推理四大技术支柱与课程进度总览](/assets/images/lec03_s02.png)

### 1.2 从 45nm 能耗金字塔到片上 SRAM 驻留临界点

Horowitz（IEEE ISSCC 2014）给出的 45nm 工艺能耗数据揭示了 AI 系统最底层的物理约束：**算术计算几乎免费，跨层级数据搬运主导功耗与延迟**。

```text
+-------------------------------------------------------------------+
| 32-bit DRAM 片外访问   : 640.0 pJ  [████████████████████████████] | 200× int MULT
| 32-bit SRAM 片上缓存   :   5.0 pJ  [█]                            | 1.6× int MULT
| 32-bit Float MULT      :   3.7 pJ  [▌]                            |
| 32-bit Int   MULT      :   3.1 pJ  [▌]                            |
| 32-bit Register File   :   1.0 pJ  [▏]                            |
| 32-bit Float ADD       :   0.9 pJ  [▏]                            |
| 32-bit Int   ADD       :   0.1 pJ  [ ]                            | 基准 1×
+-------------------------------------------------------------------+
```

<div class="callout" markdown="1">
**系统架构洞见（SRAM 驻留相变效应）**：剪枝带来的能效收益并非线性的，而是存在**跨存储层级的相变跃迁**。例如 AlexNet 原始 FP32 权重体积为 $61\text{ M} \times 4\text{ B} = 244\text{ MB}$，远超片上 SRAM 容量（通常几 MB 至几十 MB），每次推理必须反复读写片外 DRAM（640 pJ/32-bit）。经过 $9\times$ 剪枝后降至 $6.7\text{ M}$ 参数（FP32 约 $26.8\text{ MB}$，若叠加 INT8/INT4 量化仅 $3.3\sim 6.7\text{ MB}$），模型可**完整驻留片上 SRAM**（5 pJ/32-bit），仅访存单次能耗即可暴降 **$128\times$**。这正是 LLM Decode 阶段（算术强度 $\text{AI} \approx 1\sim 2\text{ FLOP/Byte}$，严重 Memory-Bound）与 TinyML 端侧推理高度依赖稀疏与量化的根本原因。
</div>

### 1.3 优化形式化、双峰分布演变与迭代剪枝动力学

神经网络剪枝的本质是在 $L_0$ 伪范数球约束下求解经验风险最小化：

$$\mathbf{W}_P^* = \arg\min_{\mathbf{W}_P} L(\mathbf{x}; \mathbf{W}_P) \quad \text{s.t.} \quad \|\mathbf{W}_P\|_0 \le N$$

由于 $L_0$ 约束具有**非凸、不可微、组合爆炸**（从 $D$ 个权重中选 $N$ 个共有 $\binom{D}{N}$ 种稀疏拓扑，为 NP-Hard 问题）的数学特性，实际工程采用**“训练连接性 $\rightarrow$ 依据重要性准则裁剪 $\rightarrow$ 固定掩码微调”**的贪心松弛与迭代管线。

![Lecture 3 Slide 16：剪枝-微调精度曲线与权重分布直方图的三阶段演变](/assets/images/lec03_s16.png)

细看 Slide 16 中的三个直方图，可以直观理解**微调为何能将无损剪枝率从 50% 拉升至 80%–90%**：
1. **剪枝前（左图）**：经 $L_2$ Weight Decay 训练的稠密权重呈零均值单峰钟形分布，大量参数集中在 $[-0.03, +0.03]$ 附近；
2. **剪枝后、微调前（中图）**：阈值裁剪将中心区间硬挖空，形成断崖式双峰分布，此时剩余权重的分布与激活尺度失配，精度随剪枝率迅速崩塌（紫色虚线）；
3. **微调后（右图）**：被保留的活跃权重通过反向传播重新调整幅值，平滑吸收了被删连接原本承担的特征提取职责，使曲线恢复到 $0\%$ 精度损失线（绿色实线）；若将这一过程拆分为多轮小步幅**迭代剪枝（Iterative Pruning）**，每轮仅引入轻微局部扰动，网络更容易在流形上找到低损失替代路径。

![Lecture 3 Slide 20：1989–2022 剪枝研究演进与硬件协同浪潮](/assets/images/lec03_s20.png)

---

## 二、剪枝粒度谱系：算法压缩率与硬件加速比的底层博弈

在卷积神经网络中，一个卷积层权重为四维张量 $\mathbf{W} \in \mathbb{R}^{c_o \times c_i \times k_h \times k_w}$。剪枝粒度决定了**被置零权重在内存地址空间中的拓扑规则性**，直接控制两个相互冲突的指标：**算法自由度（压缩比上限）**与**硬件执行效率（访存合并、SIMD/Tensor Core 利用率、索引元数据开销）**。

```text
四维卷积权重张量 W[c_o, c_i, k_h, k_w] 的粒度切分示意（由不规则 → 规则）：

[1] Fine-grained     [2] Pattern / N:M     [3] Vector-level      [4] Kernel-level      [5] Channel-level
  (任意标量点)         (每4个留2个 / 模板)     (整行/整列1D向量)      (整片 kh×kw 2D核)     (整个 3D Filter)
  [■ □ ■]              [■ □ ■ □]             [■ ■ ■]               [□ □ □]               ╔═══╗ ╔═══╗
  [□ ■ □]              [□ ■ □ ■]             [□ □ □]               [□ □ □]  (整片抹除)    ║   ║ ║   ║ (整个输出通道
  [■ □ □]              [■ ■ □ □]             [■ ■ ■]               [□ □ □]               ╚═══╝ ╚═══╝  全张量移除)

  ←─── 自由度高 / 压缩比高 / 索引开销大 ─────────────────── 自由度低 / 无需稀疏索引 / 通用硬件直接加速 ───→
```

### 2.1 六级剪枝粒度全维度对比表

| 粒度层级 | 裁剪基本单元 | 稀疏格式与元数据开销 | GPU / CPU 加速特性 | 典型压缩比（无损） | 代表工作 / 硬件 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **1. Fine-grained（细粒度/非结构化）** | 单个标量权重 $w$ | CSR/CSC/COO，需存非零坐标索引（高开销） | 常规 GPU 极难加速（访存不合并、Warp 分化），需 >90% 稀疏度或定制硬件 | 极高（$5\times\sim 12\times$） | Deep Compression (2015), EIE (2016) |
| **2. Pattern-based（空间模板）** | $3\times 3$ 核内固定掩码集合（如保留 4/9，形如 Tetris） | 极小模板 ID（数 bit 查表），编译器静态展开 | 移动端 CPU/DSP 寄存器级代码生成，无动态分支 | 中高（$2\times\sim 3\times$） | PatDNN (ASPLOS 2020), Mao et al. |
| **3. $N:M$ 半结构化（如 2:4）** | 沿规约维每连续 $M$ 个元素保留 $N$ 个非零 | 仅需 $\log_2 M$ bit/非零值（2:4 为 2-bit 索引） | **NVIDIA Ampere/Hopper/Blackwell 原生硬件加速**，$2\times$ 峰值算力 | 固定 $2\times$（50% 稀疏） | NVIDIA A100/H100 Sparse Tensor Core |
| **4. Vector / Block-level（向量/块级）** | $1\times V$ SIMD 向量或 $B_r\times B_c$ 分块矩阵 | BSR 块索引（索引开销缩减 $B_r B_c\times$） | 匹配 SIMD 宽度（AVX-512）或 Tensor Core Tile（$16\times 16$） | 中等（$2\times\sim 4\times$） | Wen SSL (2016), Block-Sparse GPU Kernel |
| **5. Kernel-level（卷积核级）** | 单个二维卷积核 $k_h \times k_w$ | 按 $(c_o, c_i)$ 对记录非零掩码 | 适合 Winograd / Direct Conv，在 Im2Col GEMM 中仍呈细粒度块状 | 中等（$2\times\sim 3\times$） | Mao et al. (CVPR-W 2017) |
| **6. Channel / Filter-level（通道级）** | 整个 3D 滤波器 $[c_i, k_h, k_w]$ 或整行/整列神经元 | **零元数据开销**，直接收缩为更小的稠密张量 | **任意通用硬件即插即用直接加速**，且触发前后层二次方级联缩减 | 较低（$1.5\times\sim 3\times$） | Network Slimming, He ICCV'17, AMC |

### 2.2 硬件微架构解剖：为什么 NVIDIA Ampere 选择 2:4 稀疏？

首先需要澄清学术界与讲义中 **$N:M$ 命名口径的细微差异**：
- 在 NVIDIA 官方文档与主流论文（如 *Accelerating Sparsity in the NVIDIA Ampere Architecture*）中，**$N:M$ 表示每连续 $M$ 个元素中最多包含 $N$ 个非零元素**（例如 $1:4$ 表示 75% 稀疏，$2:4$ 表示 50% 稀疏）；
- 本讲 Slide 36 文字表述为 *"in each contiguous M elements, N of them is pruned"*。对于最核心的 **2:4 稀疏**，由于 $2 = 4 - 2$，两种表述恰好完全等价，均代表每 4 个连续权重中有 **2 个非零、2 个为零（50% 稀疏）**；但在阅读 $1:4$ 或 $2:8$ 等论文时务必以“$N$ 个非零 / $M$ 个元素”为行业标准核对。

**NVIDIA Ampere Sparse Tensor Core 硬件数据流**：

为何非结构化 50% 稀疏在 GPU 上几乎无法加速，而 2:4 稀疏却能实现 **$2\times$ 峰值算力**？关键在于硬件用极小面积的 **4-to-2 多路选择器（MUX）**替代了昂贵的全局动态索引解码器：

```text
原始稠密权重 A (沿 K 维 4 个元素为一组):   [ w0,  0,  0, w3 ]   (稀疏度 50%)
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 ▼                                                             ▼
      压缩非零值数组 (占 50% 显存)                                  2-bit 位置索引元数据
           [ w0, w3 ]                                              [ 00 (pos 0), 11 (pos 3) ]
                 │                                                             │
                 │                                                             ▼
                 │           稠密激活 B (4 个连续元素): [ x0, x1, x2, x3 ] ──► [ 4-to-2 硬件 MUX ]
                 │                                                             │ (按索引 00, 11 选出)
                 ▼                                                             ▼
                 └──────────────────────────► [ Tensor Core MMA 乘加阵列 ] ◄─── [ x0, x3 ]
                                              仅需 2 次 MAC 即可完成 4 元素点积！
                                              => 同等时钟周期内 K 维度吞吐翻倍 (2× Peak TOPS)
```

从微架构上看，2:4 稀疏之所以精妙，是因为它同时满足三个硬件约束：
1. **静态负载均衡（Static Load Balancing）**：每个 4 元素组内非零个数**严格恒定为 2**，不存在非结构化稀疏中不同线程/Warp 工作量不均导致的尾部拖慢（Straggler Effect）；
2. **极简寻址逻辑**：选通激活只需局部 4 选 2 MUX，无需跨寄存器堆的随机 Gather/Scatter 访存；
3. **极低元数据带宽开销**：每个非零值仅附带 2 bit 索引（详见下方自测题 1 的 FP16/INT8 精确显存与带宽压缩推导）。

### 2.3 通道剪枝的级联二次方效应与残差连接陷阱

对于相邻两层标准卷积（输入通道 $c_{l-1}$、第 $l$ 层输出通道 $c_l$、第 $l+1$ 层输出通道 $c_{l+1}$），若对第 $l$ 层执行比例为 $p$ 的输出通道剪枝：
- 第 $l$ 层参数量与 FLOPs 按 $(1 - p)$ 缩减（输出通道 $c_l \to (1-p)c_l$）；
- 第 $l+1$ 层输入通道被迫同步缩减为 $(1-p)c_l$，其参数量与 FLOPs 也按 $(1-p)$ 缩减；
- 若第 $l+1$ 层自身同样剪除 $p$ 比例输出通道，则第 $l+1$ 层的实际计算量变为原来的 **$(1-p)^2$**！例如全网每层裁剪 $30\%$ 通道（$p=0.3$），实际 FLOPs 直接降至 $0.7^2 = 49\%$（约 $2\times$ 真实加速），而非仅仅减少 $30\%$。

<div class="callout" markdown="1">
**结构化剪枝工程陷阱（Dependency Graph 耦合）**：在 ResNet（`y = x + F(x)`）、Transformer（残差流 + Multi-Head Attention）等现代架构中，不能孤立裁剪某一层的输出通道。因为残差相加要求主干分支与残差分支的输出通道索引完全对齐；同样，Transformer 中裁剪 FFN 中间维度（`d_ff`）或整个 Attention Head 是局部安全解耦的，但直接裁剪 `d_model` 则必须对全网所有层的残差通道同步施加同一掩码（这也是 DepGraph 等结构依赖分析框架的核心问题）。
</div>

---

## 三、剪枝重要性准则的完整数学谱系与大一统证明

选对“剪谁”是决定剪枝后精度上限的关键。讲义从启发式幅值一路讲到二阶海森与回归重建；本节将把课程提及与现代 LLM 稀疏化中最核心的**六大准则（$L_1/L_2$、BN Scaling、一阶泰勒、二阶 OBD/OBS、SparseGPT、Wanda，以及 APoZ 与回归剪枝）**全部纳入统一数学框架。

### 3.1 幅值剪枝（$L_1 / L_2 / L_p$）：几何直觉与两大失效边界

对结构化参数组 $\mathbf{W}(S)$，广义 $L_p$ 范数定义为：

$$\mathcal{I}_{L_p}(S) = \|\mathbf{W}(S)\|_p = \left(\sum_{i \in S} |w_i|^p\right)^{1/p}$$

**$L_1$ 与 $L_2$ 排序差异的数值反例**：在讲义 Slide 48–49 的矩阵 $\begin{bmatrix} 3 & -2 \\ 1 & -5 \end{bmatrix}$ 中，$L_1$ 与 $L_2$ 恰好都淘汰第 0 行。但二者并非总是一致：考虑矩阵 $\begin{bmatrix} 4.0 & 0.0 \\ 2.5 & 2.5 \end{bmatrix}$：
- 按 **$L_1$ 范数**：第 0 行为 $4.0$，第 1 行为 $5.0$ $\implies$ 淘汰第 0 行（偏好保留能量分散但总和大的行）；
- 按 **$L_2$ 范数**：第 0 行为 $\sqrt{16} = 4.0$，第 1 行为 $\sqrt{12.5} \approx 3.536$ $\implies$ 淘汰第 1 行（平方放大了大权重元素的统治力）。

**幅值准则在现代深度网络（尤其是 LLM）中的两大致命缺陷**：
1. **跨层尺度非不变性（Scale Non-Invariance）**：对于分段线性激活函数（如 ReLU），将第 $l$ 层权重乘以 $\alpha > 0$、同时将第 $l+1$ 层权重乘以 $1/\alpha$，网络的输入-输出数学函数**完全不变**，但两层权重的 $|w|$ 幅值被任意扭曲，导致全局幅值剪枝产生严重误判；
2. **忽略输入激活尺度（LLM Emergent Outliers）**：在大型语言模型（LLaMA、OPT 等，6.7B 以上规模）中，隐藏状态激活存在系统性的**极端离群通道（Outlier Features）**——某些特征维度 $j$ 的激活范数 $\|\mathbf{X}_j\|_2$ 比普通通道大 $10\times\sim 100\times$。此时即便对应权重 $|W_{ij}|$ 很小，乘积 $W_{ij} X_j$ 对输出依然具有决定性影响；纯幅值剪枝一旦误删离群通道对应的权重，LLM 困惑度（Perplexity）会瞬间崩盘。

### 3.2 缩放因子剪枝（Network Slimming）的完整目标函数

Liu et al.（ICCV 2017）不仅复用 BN 层的缩放参数 $\gamma$，更在训练损失中显式加入对 $\gamma$ 的 **$L_1$ 稀疏正则惩罚**：

$$\mathcal{L}_{\text{slim}} = \sum_{(x, y)} \ell\big(f(x; \mathbf{W}), y\big) + \lambda \sum_{\gamma \in \Gamma} |\gamma|$$

利用次梯度（Subgradient）或近端梯度更新，训练过程会自动把冗余通道的 $\gamma$ 压向 $0$，而重要通道的 $\gamma$ 在任务梯度拉动下维持较大值。由于 BN 已对特征做过方差归一化（$\frac{z_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2+\epsilon}}$ 均值为 0、方差为 1），$|\gamma|$ 天然消除了卷积核权重与激活尺度耦合的问题。

### 3.3 泰勒展开家族：一阶 Taylor、二阶 OBD 与 OBS 的精确推导

令原始收敛权重为 $\mathbf{w} \in \mathbb{R}^D$，剪枝引入的扰动向量为 $\delta\mathbf{w} = \mathbf{w}_P - \mathbf{w}$（若仅将第 $q$ 个权重置零，则 $\delta w_q = -w_q$）。将真实损失增量 $\Delta L = L(\mathbf{w} + \delta\mathbf{w}) - L(\mathbf{w})$ 在 $\mathbf{w}$ 处作二阶泰勒展开：

$$\Delta L(\delta\mathbf{w}) = \mathbf{g}^T \delta\mathbf{w} + \frac{1}{2} \delta\mathbf{w}^T \mathbf{H} \delta\mathbf{w} + O(\|\delta\mathbf{w}\|^3)$$

其中梯度 $\mathbf{g} = \nabla_{\mathbf{w}} L(\mathbf{w})$，海森矩阵 $\mathbf{H} = \nabla_{\mathbf{w}}^2 L(\mathbf{w})$。不同的近似假设直接衍生出四大里程碑算法：

#### 1. 一阶泰勒剪枝（First-Order Taylor, Molchanov et al., ICLR 2017 / CVPR 2019）
当模型尚未完全收敛（或在训练中途/小批量校准集上评估）时，一阶梯度 $g_q \neq 0$ 不可忽略。直接忽略二阶项，删去权重 $w_q$（令 $\delta w_q = -w_q$）的误差绝对值估计为：

$$\mathcal{I}_{\text{Taylor-1}}(w_q) = |\Delta L_q| \approx \left| g_q w_q \right| = \left| \frac{\partial L}{\partial w_q} \cdot w_q \right|$$

推广到特征图/神经元剪枝（剪除激活通道 $\mathbf{h}_m$）：$\mathcal{I}_{\text{Taylor-1}}(\mathbf{h}_m) = \left|\frac{1}{M}\sum_s \frac{\partial L}{\partial h_{m,s}} h_{m,s}\right|$。
- **优势**：仅需**一次标准反向传播**即可获取全部权重/通道的一阶重要性，完全无需计算海森矩阵，且天然具有**尺度不变性**（权重缩放 $\alpha$ 倍时，梯度同步缩放 $1/\alpha$ 倍，乘积 $g_q w_q$ 严格不变！）。

#### 2. Optimal Brain Damage（OBD, LeCun et al., NeurIPS 1989）
在局部极小点处 $\mathbf{g} \approx \mathbf{0}$，再假设 $\mathbf{H}$ 为对角矩阵（忽略权重间相关性 $h_{ij}=0, i\neq j$），且删去 $w_q$ 后**不修改其余权重**（$\delta\mathbf{w} = -w_q \mathbf{e}_q$）：

$$\mathcal{I}_{\text{OBD}}(w_q) = \Delta L_q \approx \frac{1}{2} h_{qq} w_q^2$$

#### 3. Optimal Brain Surgeon（OBS, Hassibi & Stork, NeurIPS 1993）
OBS 指出了 OBD 的关键盲区：参数之间存在强耦合（$h_{ij} \neq 0$）；当我们被迫将 $w_q$ 置零时，**可以同时微调其他未剪枝权重 $\delta\mathbf{w}$ 来主动补偿 $w_q$ 丢失的误差**！其精确带约束二次规划为：

$$\min_{\delta\mathbf{w}} \; \frac{1}{2} \delta\mathbf{w}^T \mathbf{H} \delta\mathbf{w} \quad \text{s.t.} \quad \mathbf{e}_q^T \delta\mathbf{w} + w_q = 0$$

通过拉格朗日乘子法（完整推导见下方折叠模块），可得闭式最优解与最小误差显著性：

$$\delta\mathbf{w}^* = -\frac{w_q}{[\mathbf{H}^{-1}]_{qq}} \mathbf{H}^{-1} \mathbf{e}_q, \qquad \mathcal{I}_{\text{OBS}}(w_q) = \frac{w_q^2}{2 [\mathbf{H}^{-1}]_{qq}}$$

对比 OBD 与 OBS 的核心差异：
- OBD 用海森对角元 $h_{qq}$，且删完即止；
- OBS 用**逆海森对角元的倒数** $1/[\mathbf{H}^{-1}]_{qq}$，不仅重要性排序更精准（捕捉了其他权重替补的能力），还直接给出了**闭式权重补偿更新公式 $\delta\mathbf{w}^*$**！

#### 4. SparseGPT（Frantar & Alistarh, ICML 2023）与 Wanda（Sun et al., ICLR 2024）的数学大一统

全网海森矩阵尺寸为 $D \times D$，对于百亿/千亿参数 LLM（$D = 10^{11}$）完全不可计算。现代 LLM 一次性剪枝（One-Shot Pruning）的关键突破在于**结合讲义第六节的逐层输出重建思想**：将全局损失替换成单层线性投影 $\mathbf{Y} = \mathbf{W}\mathbf{X}$ 的 $\ell_2$ 输出重建误差：

$$E(\hat{\mathbf{W}}) = \|\mathbf{W}\mathbf{X} - \hat{\mathbf{W}}\mathbf{X}\|_F^2 = \sum_{i=1}^{c_o} \left\| (\mathbf{w}_i - \hat{\mathbf{w}}_i) \mathbf{X} \right\|_2^2$$

其中输入校准激活 $\mathbf{X} \in \mathbb{R}^{c_i \times (B\cdot L)}$，权重行向量 $\mathbf{w}_i \in \mathbb{R}^{1 \times c_i}$。观察这个目标函数的两个奇迹性质：
1. **按输出行完全解耦**：不同输出通道 $i$ 之间没有交叉项；
2. **所有输出行共享同一个 $c_i \times c_i$ 局部海森矩阵**！对第 $i$ 行求二阶导立即得到：
   $$\mathbf{H} = \frac{\partial^2 E}{\partial \mathbf{w}_i^2} = 2\mathbf{X}\mathbf{X}^T \quad (\text{工程加阻尼项 } \mathbf{H} = 2\mathbf{X}\mathbf{X}^T + \lambda\mathbf{I})$$

基于这一精确局部海森矩阵，**SparseGPT** 与 **Wanda** 的内在血缘关系瞬间明朗：
- **SparseGPT**：在 $\mathbf{H} = 2\mathbf{X}\mathbf{X}^T + \lambda\mathbf{I}$ 上利用 Cholesky 分解高效计算逆海森，逐列/分块执行精确 **OBS 剪枝 + 权重残差补偿更新**，从而在几小时内无微调一次性裁剪 175B GPT 模型至 50% 稀疏度（或 2:4 稀疏）；
- **Wanda（Pruning by Weights and Activations）**：若对上述逐层重建海森矩阵 $\mathbf{H} = 2\mathbf{X}\mathbf{X}^T$ 再做一步**对角近似（即重建误差上的 OBD！）**，第 $j$ 个输入通道的对角海森元素恰好为：
  $$h_{jj} = 2 \sum_{n=1}^{BL} X_{j,n}^2 = 2 \|\mathbf{X}_j\|_2^2$$
  代入 OBD 公式并取平方根（单调变换不改变排序），立即推导出 Wanda 的核心重要性评分：
  $$S_{ij}^{\text{Wanda}} = \sqrt{\frac{1}{2} h_{jj} W_{ij}^2} = |W_{ij}| \cdot \|\mathbf{X}_j\|_2$$
  Wanda 在**每个输出通道（每一行）内部**独立比较 $S_{ij}$ 裁剪最小比例的权重：**零海森求逆、零反向传播、零权重更新**，却直接捕捉了 LLM 离群激活通道，在 LLaMA 系列上的 50% 非结构化与 2:4 稀疏剪枝中大幅超越纯幅值剪枝并逼近 SparseGPT！

```text
                       [ 全局损失二阶泰勒展开 ΔL ]
                                   │
             ┌─────────────────────┴─────────────────────┐
             ▼                                           ▼
   忽略二阶项 (未收敛/Mini-batch)               收敛假设 g ≈ 0，保留二阶项
   → 一阶 Taylor: |g_i · w_i|                            │
                                        ┌────────────────┴────────────────┐
                                        ▼                                 ▼
                             对角近似 H_ij=0 (i≠j)                保留完整 H + 权重补偿
                             → OBD (1989): ½ h_ii w_i²            → OBS (1993): w_q² / (2[H⁻¹]_qq)
                                        │                                 │
                         ┌──────────────┴──────────────┐                  │
                         ▼                             ▼                  ▼
               假设 h_ii 恒定相等               逐层重建 H = 2XXᵀ     逐层重建 H = 2XXᵀ + λI
             → 幅值剪枝: |w_i|                → Wanda (2024):         → SparseGPT (2023):
               (Han et al. 2015)                |W_ij| · ||X_j||_2      OBS + Cholesky 分块更新
```

### 3.4 神经元与通道级准则：APoZ 与逐层回归重建（Slides 61–69）

当粒度上升到通道/神经元级时，数据驱动准则相比纯静态权重幅值更具优势：

1. **APoZ（Average Percentage of Zeros）**：统计 ReLU 输出激活的零值率。需要留意的是，APoZ 高度依赖 **ReLU 的硬零截断特性**；在现代使用 GELU / SiLU (SwiGLU) 等平滑非零激活函数的 Transformer / LLM 中，输出极少出现精确的 $0.0$，此时 APoZ 需替换为**激活幅值期望 $\mathbb{E}[|h|]$** 或基于阈值的动态稀疏率。
2. **基于回归重建的通道剪枝（He et al., ICCV 2017）**：将原始输出 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T$ 按输入通道拆解为 $\sum_{c=0}^{c_i-1} \mathbf{X}_c \mathbf{W}_c^T$，最小化输出重建误差：

![Lecture 3 Slide 66：回归剪枝通过优化裁剪后的输入与权重矩阵来最小化输出特征图重建误差](/assets/images/lec03_s66.png)

![Lecture 3 Slide 69：回归剪枝的 L0 约束形式化与两步交替优化策略](/assets/images/lec03_s69.png)

两步交替求解背后的数值优化细节：
- **Step 1（固定 $\mathbf{W}$，求通道选择向量 $\boldsymbol{\beta}$）**：原 $L_0$ 约束 $\|\boldsymbol{\beta}\|_0 \le N_c$ 为 NP-Hard，工程中将其松弛为 **LASSO 问题**：
  $$\min_{\boldsymbol{\beta}} \; \frac{1}{2}\left\|\mathbf{Z} - \sum_{c=0}^{c_i-1} \beta_c \mathbf{Y}_c\right\|_F^2 + \lambda \|\boldsymbol{\beta}\|_1, \quad \text{其中 } \mathbf{Y}_c = \mathbf{X}_c \mathbf{W}_c^T$$
  逐步增大惩罚系数 $\lambda$ 直至恰好仅剩 $N_c$ 个非零 $\beta_c$（这一步等价于挑选出最具线性表征力的 $N_c$ 个输入通道，避免把高度相关的两个冗余通道同时保留！）。
- **Step 2（固定活跃通道集合 $S = \{c : \beta_c \neq 0\}$，重建权重 $\mathbf{W}_S$）**：退化为无约束线性最小二乘（OLS），直接存在闭式正规方程解：
  $$\mathbf{W}_S^{*T} = \arg\min_{\mathbf{U}} \|\mathbf{Z} - \mathbf{X}_S \mathbf{U}\|_F^2 = (\mathbf{X}_S^T \mathbf{X}_S + \epsilon \mathbf{I})^{-1} \mathbf{X}_S^T \mathbf{Z}$$
  无需任何反向传播微调，单次矩阵求逆即可大幅拉回逐层通道裁剪导致的特征误差！

### 3.5 八大剪枝重要性准则综合对照表

| 剪枝准则 | 核心评分公式 | 需校准数据？ | 需反向传播/海森？ | 是否主动补偿剩余权重？ | 适用粒度 | 现代 LLM 适用性 |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **Magnitude ($L_1/L_2$)** | $\|w_i\|$ 或 $\|\mathbf{W}(S)\|_p$ | 否 | 否 | 否 | 细粒度 / 2:4 / 行列 | 差（易误删离群通道） |
| **BN Scaling** | $\|\gamma_c\|$（配合 $L_1$ 正则） | 训练期 | 训练期 | 训练中自适应 | 通道级（Conv+BN） | 低（LLM 用 LayerNorm/RMSNorm） |
| **1st-Order Taylor** | $\|g_i w_i\|$ | 是 | 需 1 次 Backward | 否 | 细粒度 / 通道 / Head | 中高（显存占用略大） |
| **OBD (2nd-Order)** | $\frac{1}{2} h_{ii} w_i^2$ | 是 | 需对角 Hessian | 否 | 细粒度 | 低（全局 Hessian 难算） |
| **OBS (2nd-Order)** | $\frac{w_q^2}{2[\mathbf{H}^{-1}]_{qq}}$ | 是 | 需完整 $\mathbf{H}^{-1}$ | **是**（闭式更新） | 细粒度 | 极低（$O(D^3)$ 不可扩展） |
| **SparseGPT** | 逐层 $\mathbf{H}=2\mathbf{X}\mathbf{X}^T+\lambda\mathbf{I}$ OBS | 少量（~128 句） | 仅前向 + Cholesky | **是**（懒更新补偿） | 细粒度 / 2:4 | **极强**（百亿级一键剪枝） |
| **Wanda** | $\|W_{ij}\| \cdot \|\mathbf{X}_j\|_2$（行内排序） | 少量（~128 句） | **仅前向统计** | 否 | 细粒度 / 2:4 | **极强**（最快且精度极高） |
| **APoZ / 回归重建** | 零激活率 / LASSO + OLS | 是 | 仅前向 + LASSO/OLS | APoZ 否 / 回归**是** | 通道级 / 神经元级 | APoZ 弱（无 ReLU）；回归中强 |

---

## 四、深度推导、工程实现与自测思考题

{% details 自测题 1 · 硬件计算：NVIDIA 2:4 稀疏在 FP16 与 INT8 下的真实压缩率与有效带宽核算 %}
**题目**：某线性层权重矩阵维度为 $4096 \times 4096$，现对其沿规约维 $K=4096$ 施加 NVIDIA Ampere 2:4 结构化稀疏（每 4 个连续权重存 2 个非零值 + 每个非零值附带 2-bit 索引元数据）。请精确计算：
1. 在 **FP16（16-bit）** 精度下，压缩后的总显存体积、相对原稠密矩阵的空间占用比以及理论显存带宽节省比例；
2. 在 **INT8（8-bit）** 精度下重新计算上述指标，并说明为何低位宽下元数据开销占比上升；
3. 如果某模型层在 A100 上属于 **Memory-Bandwidth-Bound**（如 batch=1 的 LLM Decode），2:4 稀疏的端到端延迟加速比上限能否达到 $2.0\times$？为什么？

---

**完整解答**：

1. **FP16 精度核算**：
   - 原稠密矩阵总元素数：$4096 \times 4096 = 16{,}777{,}216$（16M）。
   - 原始显存体积：$16\text{ M} \times 2\text{ B} = \mathbf{32.00\text{ MiB}}$。
   - 每 4 个元素为一组，原占用 $4 \times 16 = 64\text{ bit}$；压缩后存储 2 个 FP16 非零值（$2 \times 16 = 32\text{ bit}$）+ 2 个 2-bit 索引（$2 \times 2 = 4\text{ bit}$），合计 **$36\text{ bit}$**。
   - 压缩后总显存体积：$32.00 \times \frac{36}{64} = \mathbf{18.00\text{ MiB}}$（其中非零值 $16\text{ MiB}$，元数据 $2\text{ MiB}$）。
   - 空间占用比：$\frac{36}{64} = \mathbf{56.25\%}$，显存带宽节省 **$43.75\%$**（有效压缩比 $64/36 \approx \mathbf{1.78\times}$）。

2. **INT8 精度核算**：
   - 原始显存体积：$16\text{ M} \times 1\text{ B} = \mathbf{16.00\text{ MiB}}$。
   - 每 4 元素组原占 $4 \times 8 = 32\text{ bit}$；压缩后占 $2 \times 8 + 2 \times 2 = \mathbf{20\text{ bit}}$。
   - 压缩后总显存体积：$16.00 \times \frac{20}{32} = \mathbf{10.00\text{ MiB}}$（非零值 $8\text{ MiB}$，元数据仍为 $2\text{ MiB}$）。
   - 空间占用比：$\frac{20}{32} = \mathbf{62.5\%}$，显存带宽节省 **$37.5\%$**（有效压缩比 $32/20 = \mathbf{1.60\times}$）。
   - **规律**：元数据位宽固定为每非零值 2 bit，随着权重位宽 $b$ 下降，相对开销 $\frac{2}{b}$ 升高（FP16 下占非零值的 $12.5\%$，INT8 下升至 $25\%$，若到 INT4 则高达 $50\%$）。

3. **Memory-Bound 场景下的真实加速比天花板**：
   - **不能达到 $2.0\times$**。Sparse Tensor Core 的 $2.0\times$ 是**峰值算力（Compute-Bound）**加速比（因为每周期跳过一半 MAC）；
   - 而在 batch=1 Decode 这类 **Memory-Bandwidth-Bound** 场景下，端到端延迟受限于从 HBM 读取“压缩权重 + 2-bit 元数据”的总字节数。因此 FP16 下理论极限加速比仅为 **$1.78\times$**，INT8 下仅为 **$1.60\times$**（叠加 Kernel 启动与激活读写开销后，实测常在 $1.3\times\sim 1.5\times$ 区间，这也与 Slide 21 中 BERT $1.5\times$ 实测加速高度吻合）。
{% enddetails %}

{% details 自测题 2 · 数学证明：OBS 最优补偿公式的完整拉格朗日推导，及 Wanda 的对角海森等价性 %}
**题目**：
1. 已知局部极小点附近二阶误差近似为 $\Delta L(\delta\mathbf{w}) = \frac{1}{2} \delta\mathbf{w}^T \mathbf{H} \delta\mathbf{w}$（$\mathbf{H}$ 正定对称）。现强制剪除第 $q$ 个权重（即约束 $\mathbf{e}_q^T \delta\mathbf{w} + w_q = 0$，其中 $\mathbf{e}_q$ 为第 $q$ 位为 1 的单位基向量）。请使用拉格朗日乘子法推导 OBS 的最优权重补偿向量 $\delta\mathbf{w}^*$ 与最小误差增量 $L_q$。
2. 证明当 $h_{ij} = 0\ (i \neq j)$ 时，OBS 公式严格退化为 OBD 公式。
3. 为什么在逐层输出重建误差 $\|\mathbf{W}\mathbf{X} - \hat{\mathbf{W}}\mathbf{X}\|_F^2$ 下，Wanda 评分 $S_{ij} = |W_{ij}|\|\mathbf{X}_j\|_2$ 恰好对应对角海森（OBD）显著性的平方根？

---

**完整推导**：

1. **构造拉格朗日函数**：
   $$\mathcal{L}(\delta\mathbf{w}, \lambda) = \frac{1}{2} \delta\mathbf{w}^T \mathbf{H} \delta\mathbf{w} + \lambda (\mathbf{e}_q^T \delta\mathbf{w} + w_q)$$
   对 $\delta\mathbf{w}$ 求导并令其为零：
   $$\nabla_{\delta\mathbf{w}} \mathcal{L} = \mathbf{H} \delta\mathbf{w} + \lambda \mathbf{e}_q = \mathbf{0} \implies \delta\mathbf{w} = -\lambda \mathbf{H}^{-1} \mathbf{e}_q$$
   代入等式约束 $\mathbf{e}_q^T \delta\mathbf{w} + w_q = 0$：
   $$-\lambda (\mathbf{e}_q^T \mathbf{H}^{-1} \mathbf{e}_q) + w_q = 0 \implies \lambda = \frac{w_q}{[\mathbf{H}^{-1}]_{qq}}$$
   回代即得**最优权重补偿更新**：
   $$\delta\mathbf{w}^* = -\frac{w_q}{[\mathbf{H}^{-1}]_{qq}} \mathbf{H}^{-1} \mathbf{e}_q$$
   （验证第 $q$ 分量：$\delta w_q^* = -\frac{w_q}{[\mathbf{H}^{-1}]_{qq}} [\mathbf{H}^{-1}]_{qq} = -w_q$，精准置零；其余分量 $k \neq q$ 按 $-\frac{w_q}{[\mathbf{H}^{-1}]_{qq}}[\mathbf{H}^{-1}]_{kq}$ 进行误差补偿！）
   将 $\delta\mathbf{w}^*$ 代回误差函数 $\Delta L$ 得**最小误差增量**：
   $$L_q = \frac{1}{2} (\delta\mathbf{w}^*)^T \mathbf{H} \delta\mathbf{w}^* = \frac{1}{2} \left(\frac{w_q}{[\mathbf{H}^{-1}]_{qq}}\right)^2 \mathbf{e}_q^T \mathbf{H}^{-1} \mathbf{H} \mathbf{H}^{-1} \mathbf{e}_q = \frac{w_q^2}{2 [\mathbf{H}^{-1}]_{qq}}$$

2. **退化至 OBD**：
   当 $\mathbf{H} = \text{diag}(h_{11}, \dots, h_{DD})$ 时，其逆矩阵为 $\mathbf{H}^{-1} = \text{diag}(h_{11}^{-1}, \dots, h_{DD}^{-1})$，因此 $[\mathbf{H}^{-1}]_{qq} = \frac{1}{h_{qq}}$，且所有非对角补偿项 $[\mathbf{H}^{-1}]_{kq} = 0$。代入 OBS 公式立得：
   $$L_q = \frac{w_q^2}{2 (1/h_{qq})} = \frac{1}{2} h_{qq} w_q^2 = \mathcal{I}_{\text{OBD}}(w_q)$$

3. **Wanda 的对角海森等价性证明**：
   对单层线性层 $\mathbf{Y} = \mathbf{W}\mathbf{X}$，第 $i$ 行的输出重建误差为 $E_i(\hat{\mathbf{w}}_i) = \|(\hat{\mathbf{w}}_i - \mathbf{w}_i)\mathbf{X}\|_2^2 = \delta\mathbf{w}_i (\mathbf{X}\mathbf{X}^T) \delta\mathbf{w}_i^T$。
   比较标准二次型 $\frac{1}{2}\delta\mathbf{w}_i \mathbf{H} \delta\mathbf{w}_i^T$ 可知局部海森矩阵精确为 $\mathbf{H} = 2\mathbf{X}\mathbf{X}^T$。
   取其第 $j$ 个对角元：
   $$h_{jj} = 2 (\mathbf{X}\mathbf{X}^T)_{jj} = 2 \sum_{n} X_{j,n}^2 = 2 \|\mathbf{X}_j\|_2^2$$
   则删去权重 $W_{ij}$ 在对角近似下的输出重建误差增量为：
   $$\Delta E_{ij} = \frac{1}{2} h_{jj} W_{ij}^2 = W_{ij}^2 \|\mathbf{X}_j\|_2^2$$
   由于单调开方不改变同一输出行内各权重的相对排序，取非负平方根即得到 Wanda 评分：
   $$S_{ij}^{\text{Wanda}} = \sqrt{\Delta E_{ij}} = |W_{ij}| \cdot \|\mathbf{X}_j\|_2$$
{% enddetails %}

{% details 工程实战 · PyTorch 实现 2:4 稀疏掩码、Wanda 剪枝与四大经典踩坑清单 %}
以下代码展示如何在 PyTorch 中以向量化方式实现**非结构化幅值剪枝**、**NVIDIA 2:4 稀疏掩码生成**以及 **Wanda（权重×激活范数）一次性剪枝**，并列出实际工程中最容易引发静默 Bug 的四个陷阱。

```python
import torch
import torch.nn as nn

@torch.no_grad()
def make_2to4_mask(score: torch.Tensor) -> torch.Tensor:
    """
    沿最后一维 (K / in_features) 生成严格的 2:4 稀疏二值掩码 (1=保留, 0=剪枝)
    score: 形状为 [out_features, in_features], 要求 in_features % 4 == 0
    """
    assert score.ndim == 2 and score.shape[1] % 4 == 0
    out_f, in_f = score.shape
    grouped = score.view(out_f, in_f // 4, 4)          # 每 4 个连续元素分为一组
    _, top2_idx = torch.topk(grouped, k=2, dim=-1)     # 选出每组重要性最大的 2 个位置
    mask = torch.zeros_like(grouped, dtype=torch.bool)
    mask.scatter_(dim=-1, index=top2_idx, value=True)
    return mask.view(out_f, in_f)

@torch.no_grad()
def prune_linear_wanda(layer: nn.Linear, X_calib: torch.Tensor,
                       sparsity: float = 0.5, use_2to4: bool = False) -> torch.Tensor:
    """
    Wanda 一次性剪枝 (Sun et al., ICLR 2024)
    X_calib: 校准激活张量, 形状 [N_tokens, in_features]
    """
    W = layer.weight.data                              # [out_features, in_features]
    # 1. 计算每个输入通道的 L2 激活范数 ||X_j||_2, 形状 [1, in_features]
    act_norm = torch.linalg.vector_norm(X_calib.float(), ord=2, dim=0, keepdim=True)
    # 2. 计算 Wanda 重要性矩阵 S_ij = |W_ij| * ||X_j||_2
    metric = W.abs().float() * act_norm.to(W.device)

    if use_2to4:
        mask = make_2to4_mask(metric)
    else:
        # 3. 关键细节：Wanda 是在“每个输出通道 (每一行) 内部”独立排序剪枝！
        k_prune = int(W.shape[1] * sparsity)
        thresh_idx = torch.argsort(metric, dim=1)[:, :k_prune]
        mask = torch.ones_like(W, dtype=torch.bool)
        mask.scatter_(dim=1, index=thresh_idx, value=False)

    layer.weight.data.mul_(mask.to(W.dtype))
    return mask
```

**工程四大经典踩坑清单（Bug Traps）**：
1. **优化器“复活”被剪枝的零权重（Resurrection Bug）**：在“剪枝 + 微调”阶段，仅在微调前执行 `W.mul_(mask)` 是远远不够的！即使梯度乘了掩码，带 **Momentum / Adam 状态缓冲区**或 **Decoupled Weight Decay (AdamW)** 的优化器在 `.step()` 后仍会把原本为 `0` 的权重重新拉成非零值。**正确做法**：每次 `optimizer.step()` 之后必须立刻再次执行 `W.data.mul_(mask)`（或使用 `torch.nn.utils.prune` 的前向重参数化 hook）。
2. **Wanda 的比较组维度写反**：Wanda 必须在**按输出行（`dim=1`，即同一个输出神经元的所有输入连接之间）**独立比较 $S_{ij}$；如果误按全层排序（global layer-wise）或按列排序（`dim=0`），在 LLM 上的困惑度会显著恶化。
3. **BatchNorm 统计量漂移**：执行结构化通道剪枝后，下一层输入的均值与方差分布立刻发生偏移；若直接评测而不先在少量训练数据上刷新 BN 的 `running_mean` / `running_var`（BN Recalibration），即使权重本身质量良好，Top-1 精度也可能骤降 10% 以上。
4. **“伪剪枝”无真实加速**：在 PyTorch 中把权重乘以 0 掩码后，底层 `nn.Linear` / `nn.Conv2d` 依然调用稠密 cuBLAS/cuDNN GEMM，显存与耗时**不会减少分毫**。真正兑现加速必须：(a) 通道剪枝后物理重建更小维度的 `nn.Conv2d`/`nn.Linear` 模块；或 (b) 2:4 稀疏通过 `torch.sparse.to_sparse_semi_structured` / cuSPARSELt / TensorRT 打包为压缩格式并调度 Sparse Tensor Core。
{% enddetails %}
