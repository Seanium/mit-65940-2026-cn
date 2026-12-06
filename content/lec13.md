本讲为 MIT 6.5940（TinyML and Efficient AI Computing，主讲人 Song Han，共 84 页幻灯片）第 13 讲 **大语言模型部署技术（LLM Deployment Techniques）** 的完整中文讲义。课程系统梳理了大语言模型在云端与边缘端高效部署的三大核心支柱：**量化（Quantization）**、**剪枝与稀疏性（Pruning & Sparsity）**以及**大语言模型服务系统（LLM Serving Systems）**，完整覆盖 SmoothQuant、AWQ、TinyChat、QServe（W4A8KV4）、Wanda、DejaVu、MoE、SpAtten、H2O、Quest、vLLM PagedAttention、Continuous Batching、FlashAttention 与 Speculative Decoding。

---

## 本讲路线图（Slides 1–3）

1. **量化（Quantization）**
   - 权重-激活联合量化：SmoothQuant
   - 仅权重量化：AWQ 与 TinyChat
   - 进阶软硬件协同实践：QServe（W4A8KV4）
2. **剪枝与稀疏性（Pruning & Sparsity）**
   - 权重稀疏性：Wanda
   - 上下文稀疏性：DejaVu、MoE（混合专家模型）
   - 注意力稀疏性：SpAtten、H2O、Quest
3. **大语言模型服务系统（LLM Serving Systems）**
   - LLM 服务性能核心指标（TTFT、TPOT、Latency、Throughput）
   - 分页注意力：PagedAttention（vLLM）
   - 连续批处理：Continuous Batching
   - IO 感知注意力：FlashAttention
   - 投机解码：Speculative Decoding

---

## 一、大语言模型量化（Quantization）

### 1.1 量化回顾与 LLM 激活离群值困境（Slides 4–8）

量化通过降低数值表示的位宽（bit-width）来压缩模型体积、减少访存带宽占用并提升硬件计算效率。回顾第 5–6 讲的仿射线性量化（Affine Quantization），连续浮点范围 $[r_{\min}, r_{\max}]$ 通过浮点缩放因子 $S$（Scale）与整数零点 $Z$（Zero point，对应浮点 $0$）映射到离散整数网格 $[q_{\min}, q_{\max}]$。例如，2-bit 二进制补码的编码映射为：`01` $\to 1$、`00` $\to 0$、`11` $\to -1$、`10` $\to -2$。

![Lecture 13 Slide 4：仿射量化将浮点区间映射到整数网格及 2-bit 二进制补码表示](/assets/images/lec13_s04.png)

然而，**朴素的量化方法在 LLM 上会出现严重的精度崩塌**（Slide 5）：
- 截至 2024 年，W8A8（8-bit 权重、8-bit 激活）量化早已成为卷积神经网络（CNN）的工业界标准，却无法直接照搬到 LLM 上。
- 根本原因在于：当 LLM 参数规模扩展至 **6.7B 以上**时，激活张量中会涌现出**系统性离群值（Systematic Outliers）**，直接套用传统的 CNN 量化方法会摧毁模型精度。

对 LLM 量化难度的解剖揭示了三条关键规律（Slides 6–8）：
1. **权重极易量化，激活极难量化**：权重分布平滑均匀，动态范围窄；而激活中存在幅值高达 $\sim 70$ 的极端离群值，直接量化会导致其余绝大多数正常数值被压缩到极少数离散档位中。
2. **离群值持续出现在固定通道中**：这些激活离群值并非随机散落，而是跨不同 token 稳定聚集在少数固定特征通道（fixed channels）上。
3. **核心思想——迁移量化难度（Migrate the Quantization Difficulty）**：既然离群值固定在某些通道上，就可以将这些通道的激活值缩小（例如 $\times 0.1$），同时将对应通道的权重值等比例放大（例如 $\times 10$）。由于权重本身分布非常平滑，放大后依然容易量化；而激活的尖峰被削平，同样变得容易量化，从而实现权重与激活的“双赢”。

---

### 1.2 SmoothQuant：权重-激活联合量化（Slides 9–16）

#### 激活平滑数学原理与三阶段流程（Slides 9–12）

SmoothQuant 引入逐通道平滑因子向量 $s \in \mathbb{R}^{C_i}$，通过数学等价变换将激活中的量化难度按可控比例迁移至权重：

$$
Y = \bigl(X \operatorname{diag}(s)^{-1}\bigr) \cdot \bigl(\operatorname{diag}(s) W\bigr) = \hat{X} \hat{W}
$$

其中第 $j$ 个输入通道的平滑因子定义为：

$$
s_j = \frac{\max(|X_j|)^{\alpha}}{\max(|W_j|)^{1-\alpha}}, \quad j = 1, 2, \dots, C_i
$$

参数 $\alpha \in [0, 1]$ 称为**迁移强度（Migration Strength）**，用于控制从激活迁移到权重的量化难度比例。

幻灯片给出了一组 $\alpha = 0.5$ 的完整数值矩阵演算示例，直观展示 SmoothQuant 的三个执行阶段：

- **原始激活矩阵 $X$（$3 \times 4$）与权重矩阵 $W$（$4 \times 4$）**：
  $$
  X = \begin{bmatrix} 2 & 16 & 2 & 9 \\ 1 & -16 & 2 & 6 \\ -2 & 8 & -1 & -9 \end{bmatrix}, \qquad
  W = \begin{bmatrix} 2 & -1 & -2 & 2 \\ 1 & -1 & -1 & 1 \\ -2 & 2 & -1 & 2 \\ 1 & -1 & 1 & 1 \end{bmatrix}
  $$
  其中 $X$ 各列（输入通道）的最大绝对值为 $\max|X| = [2,\, 16,\, 2,\, 9]$，$W$ 各行（对应输入通道）的最大绝对值为 $\max|W| = [2,\, 1,\, 2,\, 1]$。

1. **阶段一：校准阶段（Calibration Stage，离线）**
   在少量校准样本上统计各通道的 $\max|X_j|$，结合权重 $\max|W_j|$，取 $\alpha = 0.5$ 计算平滑向量：
   $$
   s = \sqrt{\frac{\max|X|}{\max|W|}} = \sqrt{\left[\frac{2}{2},\, \frac{16}{1},\, \frac{2}{2},\, \frac{9}{1}\right]} = [1,\, 4,\, 1,\, 3]
   $$

2. **阶段二：平滑融合阶段（Smoothing Stage，离线）**
   将前一层（如 LayerNorm）的输出通道除以 $s$（即生成 $\hat{X} = X \operatorname{diag}(s)^{-1}$），同时将当前层权重的输入通道乘以 $s$（即离线重参数化 $\hat{W} = \operatorname{diag}(s) W$）：
   $$
   \hat{X} = \begin{bmatrix} 2 & 4 & 2 & 3 \\ 1 & -4 & 2 & 2 \\ -2 & 2 & -1 & -3 \end{bmatrix}, \qquad
   \hat{W} = \begin{bmatrix} 2 & -1 & -2 & 2 \\ 4 & -4 & -4 & 4 \\ -2 & 2 & -1 & 2 \\ 3 & -3 & 3 & 3 \end{bmatrix}
   $$
   可见激活的最大绝对值从 $16$ 骤降至 $4$，而权重的最大绝对值仅从 $2$ 温和增至 $4$，两者矩阵乘积 $Y = \hat{X}\hat{W} = XW$ 保持严格数学等价。

3. **阶段三：推理阶段（Inference，已部署模型）**
   运行时由于平滑系数已提前融合进前后算子权重，激活 $\hat{X}$ 天然平滑且易于量化，直接执行 INT8 矩阵乘 $Y = \hat{X}\hat{W}$，不引入额外访存或缩放开销。

#### 迁移强度 $\alpha$ 消融实验与系统实现（Slides 13–14）

- **迁移强度 $\alpha$ 的权衡**（Slide 13）：合适的 $\alpha$（甜点区，如对大多数模型 $\alpha = 0.5$）可令激活与权重同时易于量化。若 $\alpha$ 过大，权重会变得难以量化；若 $\alpha$ 过小，激活仍保留过多离群值而难以量化。
- **系统实现**（Slide 14）：SmoothQuant 集成至 **FasterTransformer** 推理框架中。在 Transformer Block 内，**所有计算密集型算子（Linear 层的 Q/K/V、Projection、FC1、FC2，以及注意力中的 BMM）均执行 INT8 量化计算**，而轻量级的非矩阵算子（LayerNorm、Softmax、ReLU 与残差加法）保留在 FP16 精度。

#### SmoothQuant 精度与系统性能基准（Slides 15–16）

SmoothQuant 无需微调（without fine-tuning）即可保持模型精度，在超大规模 LLM 上同时实现推理加速与显存减半：

| 模型 | 评测指标 | FP16 | SmoothQuant (W8A8) |
| :--- | :--- | :---: | :---: |
| OPT-175B | LAMBADA 准确率 $\uparrow$ | 71.6% | 71.2% |
| BLOOM-176B | LAMBADA 准确率 $\uparrow$ | 68.2% | 68.3% |
| GLM-130B | LAMBADA 准确率 $\uparrow$ | 73.8% | 73.7% |

在 **OPT-175B** 上，SmoothQuant 仅需 **4 张 GPU** 即可替代 **8 张 GPU** 的 FP16 部署，且在各序列长度下均实现更低延迟与约 50% 的显存节省：

| 序列长度 | FP16 (8 GPUs) 延迟 (ms) | SmoothQuant (4 GPUs) 延迟 (ms) | FP16 (8 GPUs) 显存 (GB) | SmoothQuant (4 GPUs) 显存 (GB) |
| :---: | :---: | :---: | :---: | :---: |
| 128 | 139 | 122 | 369 | 182 |
| 256 | 228 | 194 | 372 | 184 |
| 512 | 432 | 366 | 378 | 189 |
| 1024 | 848 | 720 | 389 | 200 |

针对开源界广泛使用的 **LLaMA** 系列（及其变体如 Alpaca），其引入的 **SwishGLU** 激活函数进一步加大了激活量化的难度，但 SmoothQuant 仍可实现近乎无损的量化（WikiText-2 PPL $\downarrow$，Slide 16）：

| 精度设置 | LLaMA-7B | LLaMA-13B | LLaMA-30B | LLaMA-65B |
| :--- | :---: | :---: | :---: | :---: |
| FP16 | 11.51 | 10.05 | 7.53 | 6.17 |
| SmoothQuant | 11.56 | 10.08 | 7.56 | 6.20 |

---

### 1.3 AWQ：激活感知的仅权重量化（Slides 18–31）

#### 为什么单批推理需要 W4A16（Slides 18–19）

- W8A8 量化非常适合大批量云端服务（例如在 A100 312 TFLOPS GPU 上运行 LLaMA-65B 解码，batch size = 128 时进入算力受限区）。
- 但在**单请求/小批量推理（bs = 1，例如本地或边缘部署）**场景下，LLM 自回归解码阶段依然严重受限于**显存带宽（memory-bounded）**，W8A8 仍不足以打破访存瓶颈，必须引入更低位宽的**仅权重量化（Weight-Only Quantization，如 W4A16）**。
- 实测剖析（Slide 19）：
  1. **生成阶段显著慢于上下文预填充阶段**：小批量下，处理 200 个 token 的上下文（Context/Prefill）仅需 **10 ms**，而生成 20 个 token（Generation/Decode）耗时高达 **310 ms**。
  2. **RTX 4090 Roofline 分析**：低计算强度（MACs/Element 较小）对应 **W4A16 甜点区（INT4×FP16）**，而高计算强度对应 **W8A8 甜点区（INT8×INT8）**。
  3. **权重读取是绝对显存瓶颈**：在单批解码中，Attention 层的权重访存量（134 MB）是激活（1.7 MB）的 **79×**；FFN 层的权重访存量（271 MB）更是激活（0.2 MB）的 **1700×**。

#### 核心发现：1% 显著权重由激活分布决定（Slides 20–23）

分组/分块量化（Group-wise / Block-wise，如组大小 64 / 128 / 256）能在模型体积与精度之间取得更优折中。然而，直接对权重做最近舍入（Round-to-Nearest，RTN，INT3-g128）仍会导致 OPT-6.7B 在 WikiText-2 上的困惑度（PPL）从 FP16 的 **12.29** 急剧恶化至 **43.16**。

**AWQ（Activation-aware Weight Quantization，Lin et al., MLSys 2024）** 的突破性洞察在于：
1. **权重的重要性并不均等**：仅保留 **1% 的显著权重通道（salient weight channels）** 不量化，即可大幅挽回困惑度。
2. **显著通道必须依据激活分布而非权重幅值来挑选**：因为激活中存在离群值，对应大激活幅值的权重通道才决定最终输出误差；按权重幅值或随机挑选 1% 通道几乎无法改善 PPL，而按激活幅值挑选则能将 PPL 从 43.16 拉回接近 FP16 的水平。

![Lecture 13 Slide 23：AWQ 发现显著权重通道应由激活分布而非权重幅值决定，并在 OPT-6.7B 上给出消融对比](/assets/images/lec13_s23.png)

#### 通过逐通道缩放保护显著权重（无需混合精度，Slides 24–27）

直接保留 1% FP16 通道会引入硬件不友好的混合精度（mixed precision）访存与计算分支。AWQ 提出通过**等价逐通道缩放**在不引入混合精度的前提下保护显著通道：

$$
Q(w) = \Delta \cdot \operatorname{round}\!\left(\frac{w}{\Delta}\right), \qquad \Delta = \frac{\max(|w|)}{2^{N-1}}
$$

对权重矩阵与激活矩阵引入缩放因子 $s$（其中 $s^{-1}$ 可融合进前一层算子）：

$$
W X \longrightarrow Q(W \cdot s)\bigl(s^{-1} \cdot X\bigr)
$$

**为何缩放可以降低量化误差（Slide 25）**：假设采用有符号 INT4 量化，对比缩放前后的输出误差：

$$
\operatorname{Err}\bigl(Q(w) \cdot x\bigr) = \Delta \cdot \operatorname{Err}\!\left(\operatorname{Round}\!\left(\frac{w}{\Delta}\right)\right) \cdot x
$$

$$
\operatorname{Err}\!\left(Q(w \cdot s) \cdot \frac{x}{s}\right) = \Delta' \cdot \operatorname{Err}\!\left(\operatorname{Round}\!\left(\frac{w \cdot s}{\Delta'}\right)\right) \cdot x \cdot \frac{1}{s}
$$

由于舍入误差 $\operatorname{Err}(\operatorname{Round}(\cdot))$ 的绝对值期望恒约为 $0.25$，只要缩放因子 $s$ 不至于过大，放大单个显著通道通常不会改变整组权重的最大绝对值，即 $\Delta' \approx \Delta$，从而该显著通道的量化误差严格按 $\frac{1}{s}$ 比例缩小！

但在 OPT-6.7B（INT3-g128）实验中可以观察到：将显著通道放大 $1.5\times$ 时 PPL 从 43.16 降至 **14.42**，放大 $2\times$ 进一步降至 **14.07**，而放大至 $4\times$ 时反而回升至 **14.49**——因为过大的 $s$ 会抬升 $\Delta'$，进而破坏同组内的非显著通道。

为此，AWQ 构建了**激活感知的最优缩放搜索（Slide 26）**：以**输出激活重构误差**（而非权重本身误差）为优化目标，令 $s = s_X^{\alpha}$（$s_X$ 为各通道平均激活幅值），通过一维网格搜索求解最优指数 $\alpha^*$：

$$
\mathcal{L}(s) = \bigl\|Q(W \cdot s)(s^{-1} \cdot X) - W X\bigr\|, \qquad s = s_X^{\alpha}, \qquad \alpha^* = \arg\min_{\alpha} \mathcal{L}(s_X^{\alpha})
$$

**AWQ 的核心优势（Slide 27）**：
- 精度高、算法简洁、易于工程实现；
- 硬件执行效率极高（纯均匀低比特权重，无混合精度分支）；
- 相较基于二阶回归的方法（如 GPTQ），对校准集依赖度极低，数据效率与分布鲁棒性更佳；
- 天然泛化至指令微调模型（instruction-tuned models）与多模态大语言模型（VLM）。

#### AWQ 通用 LLM 与多模态 VILA 基准测试（Slides 28–31）

在 Llama-2 与 LLaMA 全系列模型上的 WikiText-2 困惑度（PPL $\downarrow$）对比（Slide 28）：

| 量化配置 | 方法 | Llama-2 7B | Llama-2 13B | Llama-2 70B | LLaMA 7B | LLaMA 13B | LLaMA 30B | LLaMA 65B |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP16 | — | 5.47 | 4.88 | 3.32 | 5.68 | 5.09 | 4.10 | 3.53 |
| **INT3-g128** | RTN | 6.66 | 5.52 | 3.98 | 7.01 | 5.88 | 4.88 | 4.24 |
| INT3-g128 | GPTQ | 6.43 | 5.48 | 3.88 | 8.81 | 5.66 | 4.88 | 4.17 |
| INT3-g128 | GPTQ-R | 6.42 | 5.41 | 3.86 | 6.53 | 5.64 | 4.74 | 4.21 |
| INT3-g128 | **AWQ** | **6.24** | **5.32** | **3.74** | **6.35** | **5.52** | **4.61** | **3.95** |
| **INT4-g128** | RTN | 5.73 | 4.98 | 3.46 | 5.96 | 5.25 | 4.23 | 3.67 |
| INT4-g128 | GPTQ | 5.69 | 4.98 | 3.42 | 6.22 | 5.23 | 4.24 | 3.66 |
| INT4-g128 | GPTQ-R | 5.63 | 4.99 | 3.43 | 5.83 | 5.20 | 4.22 | 3.66 |
| INT4-g128 | **AWQ** | **5.60** | **4.97** | **3.41** | **5.78** | **5.19** | **4.21** | **3.62** |

在视觉语言模型 **VILA**（*VILA: On Pre-training for Visual Language Models*, Lin et al., CVPR 2024，采用类 PaLM-E 架构，将视觉特征词元化后输入 LLM，演示地址 `https://vila.mit.edu`）上，AWQ INT4 量化在 12 项主流多模态基准上几乎无损保留了 GPT-4o 风格的视频与图像理解能力（Slides 29–31）：

| 模型 | 精度 | VQAv2 | GQA | VizWiz | SQA-I | VQA-T | POPE | MME | MMB | MMB-CN | SEED | llava-bench | MMVet | Average |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VILA-7B | FP16 | 80.3 | 63.1 | 59.6 | 68.0 | 62.6 | 86.3 | 1489.4 | 69.8 | 61.0 | 61.7 | 75.2 | 35.1 | 65.7 |
| VILA-7B-AWQ | INT4 | 80.1 | 63.0 | 57.8 | 68.0 | 61.9 | 85.3 | 1486.3 | 68.8 | 59.0 | 61.3 | 75.8 | 35.9 | 65.2 |
| VILA-13B | FP16 | 80.5 | 63.6 | 63.1 | 70.5 | 64.0 | 86.3 | 1553.6 | 73.8 | 66.7 | 62.8 | 78.3 | 42.6 | 68.4 |
| VILA-13B-AWQ | INT4 | 80.4 | 63.6 | 63.0 | 71.2 | 63.5 | 87.0 | 1552.9 | 73.6 | 66.3 | 62.2 | 77.6 | 42.0 | 68.2 |

---

### 1.4 TinyChat：面向边缘端的轻量级 LLM 推理引擎（Slides 32–43）

为了将 AWQ 的理论压缩优势转化为实打实的低延迟加速，MIT HAN Lab 构建了轻量级推理框架 **TinyChat**（`https://github.com/mit-han-lab/llm-awq`）：Python 原生、轻量化、易与 vLLM 等生态组合，并跨云端/桌面/笔记本/边缘 GPU 以及桌面/移动端 CPU 全面支持（Slide 33）。其两项底层核心系统优化为：

1. **硬件感知权重打包（Hardware-aware Packing，Slide 34）**：
   - 将连续的 32 个 4-bit 权重 $w_0, w_1, \dots, w_{31}$ 在离线阶段按交错顺序重排为 128-bit 打包字 $P_w = [w_0, w_{16}, w_1, w_{17}, \dots, w_{15}, w_{31}]$（每个字节低 4 位放 $w_i$，高 4 位放 $w_{i+16}$）。
   - 运行时仅需 **3 条位逻辑指令**即可一次性解包全部 32 个权重（设 128-bit 掩码 $\text{Mask} = \text{0x0F}\dots\text{0F}$）：
     $$
     W_{\text{low}} = P_w \ \& \ \text{Mask}, \qquad W_{\text{high}} = (P_w \gg 4) \ \& \ \text{Mask}
     $$
   - 该设计在 **ARM NEON** 上带来 **1.2×** 加速（各层实测吞吐从 954/400/399/215 提升至 1172/489/472/248）。

2. **算子融合（Kernel Fusion，Slide 35）**：
   - 针对访存受限算子大幅减少中间 DRAM 读写：
     - **Attention 融合核**：将 Q/K/V 投影、BMM/BMV、Softmax 与输出 BMM/BMV 融合至单个 Kernel（支持上下文阶段单核执行）；
     - **GEMM 在线反量化融合核**：在矩阵乘循环内直接由 CUDA Core 在寄存器中将 INT4 权重 $Q_{W_0}$ 结合缩放系数 $s_{W_0}$ 与零点 $z_{W_0}$ 反量化为 FP16 权重 $W_0$，随即送入 TensorCore 与激活 $X_0$ 相乘并在 FP32 中累加，彻底避免将反量化后的 FP16 权重写回显存。

#### TinyChat 多平台推理速度与竞品对比（Slides 36–42）

**对比 HuggingFace FP16（Tokens/sec，普遍超过 3× 加速，Slide 36）**：

| 硬件平台 | 配置 | Llama-2 7B | Llama-2 13B | MPT 7B | MPT 30B | Falcon 7B |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX 4090 (桌面)** | HuggingFace (FP16) | 52 | 33 | 53 | OOM | 59 |
| RTX 4090 (桌面) | TinyChat (FP16) | 62 | 49 | 63 | OOM | 110 |
| RTX 4090 (桌面) | **TinyChat (AWQ W4A16)** | **194** | **110** | **158** | **49** | **124** |
| **Jetson Orin (边缘)** | HuggingFace (FP16) | 11 | 7 | 12 | OOM | 11 |
| Jetson Orin (边缘) | TinyChat (FP16) | 12 | 9 | 12 | OOM | 9 |
| Jetson Orin (边缘) | **TinyChat (AWQ W4A16)** | **39** | **21** | **38** | **9** | **22** |
| **RTX 4070 (笔记本)** | HuggingFace / FP16 | OOM | OOM | OOM | — | OOM |
| RTX 4070 (笔记本) | **TinyChat (AWQ W4A16)** | **61** | **33** | **60** | — | **52** |

**对比主流开源量化系统（Jetson Orin 64GB，Tokens/sec，Slide 37）**：TinyChat 相比 AutoGPTQ 至少快 **2.6×**，且比 `llama.cpp` 和 `exllama` 具备更高的模型架构灵活性：

| 系统 | Llama-2 7B | Llama-2 13B | LLaMA 30B | Llama-2 70B | StarCoder 15.5B | Mistral 7B | StableCode 3B | Falcon 7B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AutoGPTQ | 13.4 | 8.0 | 2.9 | 1.3 | 6 | 14 | 10 | 3 |
| llama.cpp | 15.9 | 9.1 | 3.2 | 1.4 | — | — | — | — |
| exllama | 22.5 | 13.3 | 5.8 | 3.0 | — | — | — | — |
| **TinyChat** | **39.1** | **21.2** | **8.8** | **3.5** | **17** | **37** | **32** | **22** |

**边缘部署与 VILA 多模态加速（Slides 38–42）**：
- 在仅有约 **7 GB** 可用显存的 **NVIDIA Jetson Orin Nano**（TinyChatComputer）上，TinyChat + AWQ 即可流畅运行 7B LLM；边缘本地部署对**数据隐私与安全**、**断网离线持续运行**以及**本地定制化与个性化**至关重要。同时无缝支持个人笔记本（MSI RTX 4070、MacBook Intel/ARM CPU）。
- TinyChat 亦无缝加速 **VILA** 多模态模型，在 Orin 上相对 FP16 实现约 **3×** 加速，赋能笔记本与 AIoT 交互式视觉推理（Slide 40）：

| 模型 | 精度 | A100 (tok/s) | RTX 4090 (tok/s) | Jetson Orin (tok/s) |
| :--- | :---: | :---: | :---: | :---: |
| Llama-3-VILA1.5-8B | FP16 | 74.9 | 57.4 | 10.2 |
| **Llama-3-VILA1.5-8B-AWQ** | **INT4** | **168.9** | **150.2** | **28.7** |
| VILA1.5-13B | FP16 | 50.0 | OOM | 6.1 |
| **VILA1.5-13B-AWQ** | **INT4** | **115.9** | **105.7** | **20.6** |

#### AWQ 开源社区影响力（Slide 43）

AWQ 量化模型在 HuggingFace 上的累计下载量已达 **1900 万次**，并已被工业界与学术界几乎所有主流推理框架与云平台原生集成：NVIDIA TensorRT-LLM、HuggingFace Transformers Quantization API、UC Berkeley vLLM、InternLM LMDeploy、IBM Granite 代码大模型、Google Cloud Vertex AI、lm-sys/FastChat 以及 Intel Neural Compressor（含 SmoothQuant）。

![Lecture 13 Slide 43：AWQ 在 HuggingFace 获 1900 万次下载并被 NVIDIA TensorRT-LLM、vLLM、HuggingFace、Google Cloud 等生态广泛采纳](/assets/images/lec13_s43.png)

---

### 1.5 QServe：W4A8KV4 量化与系统协同设计（Slides 45–54）

#### 云端与边缘量化范式的割裂与统一（Slides 45–47）

在 LLM 量化实践中，云端与边缘长期存在配置割裂：
- **云端高吞吐服务主流为 W8-A8-KV8**：权重 8-bit 逐通道（Per-Channel）、激活 8-bit 逐词元（Per-Token）、KV Cache 8-bit 逐张量（Per-Tensor）。在 A100 上，INT8 TensorCore 峰值算力达 **624 TOPS（312 TMACs）**，是 FP16（312 TOPS = 156 TMACs）的 $2\times$；内存吞吐为 2T numbers/sec（1 Byte/元素）。
- **边缘低延迟推理主流为 W4-A16-KV16**：权重 4-bit 分组量化（$C_g = 128$），激活与 KV Cache 均维持 FP16。它大幅提升了低计算强度区的有效访存吞吐，但受限于 FP16 TensorCore 峰值算力。
- **QServe 的统一思路（W4A8KV4）**：结合两者之长——用 **4-bit 权重与 4-bit KV Cache** 极致节约显存带宽与显存容量，用 **8-bit 激活** 解锁 INT8 TensorCore 的双倍峰值算力，从而在宽广的计算强度区间内同时占据 Roofline 的“高斜率”与“高屋顶”！

#### 为何激进的 W4A4 在现有 GPU 上跑不过 W8A8？（Slides 48–51）

在 A100 上评测 Llama-2-7B 端到端系统吞吐（tokens/sec，Slide 48）发现，尽管存在激进的 W4A4 量化系统，其实际吞吐反而不如 TensorRT-LLM 的 W8A8：

| 推理系统与精度 | TRT-FP16 | TRT-W4A16 | TRT-W8A8 | Atom-W4A4 | QuaRot-W4A4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| A100 吞吐 (tokens/sec) | 817 | 986 | **2,104** | 1,474 | 1,468 |

激进的 W4A4 算法存在两大硬伤：（1）带来显著的精度损失；（2）**无法在当前 GPU 架构上高效运行**。核心原因在于 **GPU 量化 GEMM 主循环（Main Loop）中的 CUDA Core 操作极为昂贵**（Slides 49–51）：

1. **(a) TensorRT-LLM (W8A8)**：主循环内完全在 TensorCore 上做 INT8×INT8 并累加至 INT32；CUDA Core 仅在循环结束后的**尾声阶段（Epilogue）**执行一次 INT32→FP16 转换并乘以缩放因子 $s_W s_X$，因此硬件效率极高。
2. **(b) TensorRT-LLM (W4A16)**：每次 K 维度主循环迭代都必须调用 CUDA Core 将 INT4 权重反量化为 FP16（结合 $s_{W_0}, z_{W_0}$），引入了显著的主循环开销。
3. **(c) ATOM (W4A4)**：虽然矩阵乘本身在 INT4 TensorCore 上完成，但为了维持分组精度，必须在每次主循环迭代内调用 CUDA Core 对 **INT32 部分和（Partial Sum）** 执行反量化（INT32→FP16 并乘以 $s_{W_0} s_{X_0}$）再累加到 FP32：
   - GEMM 中部分和占用的寄存器数量远超输入操作数；
   - 因此部分和反量化需要消耗极多 CUDA Core 算力；
   - 为支持软件流水线（Software Pipelining），还必须将部分和寄存器**翻倍**，造成极其严重的寄存器压力（Register Pressure）。
4. **(d) QServe (W4A8)**：提出**渐进式分组反量化（Progressive Quantization）**：在 K 主循环内，利用**寄存器级并行（Register-Level Parallelism）**在 CUDA Core 上以纯整数运算将 INT4 权重 $Q_{W_0}^{(1)}$ 结合分组整数缩放因子 $s_{W_0}^{(1)}$ 与零点 $z_{W_0}^{(1)}$ 解压至 INT8 权重 $Q_{W_0}^{(0)}$，随后全部送入 INT8 TensorCore 做 INT8×INT8 并累加到 INT32；而 FP16 转换及通道/词元级缩放（$s_W^{(0)} s_X$）彻底移出主循环、推迟到 Epilogue 执行——既消除了主循环内的浮点转换，又彻底避免了昂贵的部分和反量化！

![Lecture 13 Slide 51：四种 GPU 量化 GEMM 主循环开销对比（TRT-W8A8、TRT-W4A16、ATOM-W4A4 与 QServe-W4A8 渐进式反量化）](/assets/images/lec13_s51.png)

#### SmoothAttention 与 QServe 端到端评估（Slides 52–54）

针对 4-bit KV Cache（KV4）量化难题，观测发现 Value（V）矩阵分布平滑，而经过 RoPE 位置编码后的 Key（post-RoPE K）缓存存在显著的通道级离群值。QServe 提出 **SmoothAttention**（Slide 52），将 K 缓存的量化难度迁移至 Query（Q）矩阵：

$$
Z = (Q \Lambda) \cdot (K \Lambda^{-1})^{T}, \qquad \Lambda = \operatorname{diag}(\lambda), \qquad \lambda_i = \max(|K_i|)^{\alpha}
$$

**W4A8KV4 精度对比（WikiText-2 PPL $\downarrow$，序列长度 2048，Slide 53）**：

| 方法 | Llama-2-7B | Llama-2-13B | Llama-2-70B | Mistral-7B | Mixtral-8x7B | Yi-34B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RTN | 6.51 | 5.40 | 3.90 | 6.52 | 5.02 | 4.91 |
| AWQ | 6.27 | 5.25 | 3.68 | 5.26 | 4.58 | 4.61 |
| Atom | 5.91 | 5.16 | 3.60 | — | 4.84 | 4.49 |
| QuaRot | 5.75 | 5.12 | 3.52 | 4.74 | 4.18 | 4.34 |
| **QServe (Ours)** | **5.73** | **5.07** | **3.46** | **4.32** | — | — |

QServe 不仅在 W4A8KV4 下取得了最优量化精度，更重要的是硬件吞吐效率远超 QuaRot 等方法。在 **A100** 与 **L40S** 上对 7 款主流大模型进行端到端归一化吞吐评测（相对基准 TRT-LLM W4A16 = 1.00，Slide 54）：
- QServe 相比 TensorRT-LLM 实现最高 **2.4×–3.5×** 加速（在 A100 上对 Llama-2-7B 达 1.68×、Mistral-7B 达 2.37×、Llama-2-70B 达 2.00×、Qwen1.5-72B 达 1.24×，几何平均 **1.88×**；在 L40S 上对 Llama-2-7B 达 3.07×、Mistral-7B 达 3.47×、Yi-34B 达 3.41×、Llama-2-70B 达 3.60×，几何平均 **3.51×**）。
- 整体上，QServe 平均超越 TensorRT-LLM (W4A16) **1.7×–3.1×**，且在大尺寸模型上有效避免了 FP16 的 OOM 问题。

---

## 二、剪枝与稀疏性（Pruning & Sparsity）

### 2.1 权重稀疏性：Wanda（Slides 56–57）

**Wanda**（*A Simple and Effective Pruning Approach for Large Language Models*, Sun et al., 2023）的核心思想与 AWQ 一脉相承：**在剪枝权重时同样不能只看权重大小，必须联合考虑输入激活的分布**。

Wanda 采用权重幅值与对应输入通道激活范数的乘积作为逐元素剪枝重要性判据：

$$
S_{ij} = |W_{ij}| \cdot \|X_j\|_2
$$

按输出行维度进行局部比较并剪除最小分值的权重。该方法无需微调或权重更新，在各种稀疏度下持续显著优于传统的纯幅值剪枝（magnitude-based pruning）。

---

### 2.2 上下文稀疏性与混合专家模型：DejaVu 与 MoE（Slides 58–60）

#### DejaVu：输入相关的上下文稀疏性（Slide 58）

- **静态稀疏性（Static Sparsity）** 在中高稀疏度下会明显损伤模型精度。
- **DejaVu**（*Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time*, Liu et al., 2023）揭示了 LLM 推理中普遍存在的**上下文稀疏性（Contextual Sparsity）**：针对每一个具体输入 token，网络中仅有很小一部分注意力头（Attention Heads）与 MLP 特征神经元被真正激活，其余大部分对当前上下文是冗余的。
- 更重要的是，这种动态稀疏模式高度可预测——利用轻量级的**异步预测头（async predictor head）**提前预测下一层需要激活的通道子集，从而在逐 token 维度大幅削减实际加载和计算的参数量，实现无损推理加速。

#### Mixture-of-Experts（MoE）：稀疏激活架构（Slides 59–60）

- **MoE（混合专家模型）**（*Switch Transformers*, Fedus et al., 2022；*A Review of Sparse Expert Models in Deep Learning*, Fedus et al., 2022）允许模型在推理时针对每个 token **仅稀疏激活部分专家参数**。
- **核心收益**：可以在**不增加单 token 推理计算量**的前提下大幅扩展模型总参数量；更多专家意味着更大的总模型容量，从而带来更低的训练损失与更优的困惑度。
- **路由机制（Router）**：门控路由器负责将不同 token 分发至对应专家；工业与学界演化出了多种路由机制（如 Token Choice Top-$k$、Expert Choice、非学习型哈希路由等）。

---

### 2.3 注意力稀疏性：SpAtten、H2O 与 Quest（Slides 61–63）

1. **SpAtten：级联词元与注意力头剪枝（Wang et al., 2020，Slide 61）**
   - 对不重要的 token 和注意力头执行**级联剪枝（Cascade Pruning）**：累计注意力权重过小的 token 在后续深层被直接剪除。
   - **V 剪枝（V Pruning）**：若某位置的 $QK^T$ 注意力分数极小，则直接跳过从内存读取对应 Value 向量 $V$ 的操作。
   - **渐进式量化（Progressive Quantization）**：先仅用低位宽（高位比特 MSB）计算注意力，仅当输出概率分布不够置信（熵较高）时，才按需读取低位比特（LSB）补足高精度计算。

2. **H2O：KV Cache 词元驱逐（Heavy-Hitter Oracle，Zhang et al., 2023，Slide 62）**
   - 针对生成式 LLM 推理中不断膨胀的 KV Cache，H2O 仅在缓存中保留两类关键 token：**局部近期词元（Local Tokens）**与累计注意力分数最高的**重击词元（Heavy Hitter Tokens，简称 H2）**，从而以固定显存预算逼近全注意力精度。

3. **Quest：查询感知稀疏性（Query-Aware Sparsity，Tang et al., 2024，Slide 63）**
   - 指出传统 KV 驱逐方法（如 H2O）的固有缺陷：依据历史注意力或当前状态永久丢弃部分 KV Cache 后，被丢弃的 token 在面对**未来的新查询（future tokens）**时可能重新变得至关重要，进而导致关键长程信息不可逆丢失。
   - **Quest** 不永久丢弃历史 KV，而是保留完整分页 KV Cache，在每次解码时基于当前 Query 动态感知并仅加载最相关的关键 KV 页面，兼顾长上下文无损精度与极低访存开销。

---

## 三、大语言模型服务系统（LLM Serving Systems）

### 3.1 LLM 服务性能核心指标与优化权衡（Slides 65–66）

参照 Databricks LLM 推理性能工程最佳实践，评估 LLM 服务系统的四大核心指标为：

1. **首字延迟（TTFT，Time To First Token）**：用户提交请求到看到第一个输出 token 的耗时，由提示词预填充（Prefill）与首个 token 生成共同决定，对实时交互体验至关重要。
2. **每输出词元耗时（TPOT，Time Per Output Token）**：解码阶段生成每个后续 token 的平均耗时，直接决定用户的流畅度感知（例如 100 ms/token = 10 tokens/sec $\approx$ 450 words/min，已快于常人阅读速度）。
3. **总延迟（Latency）**：生成完整回复的总时间：
   $$
   \text{Latency} = \text{TTFT} + \text{TPOT} \times N_{\text{output\_tokens}}
   $$
4. **系统吞吐量（Throughput）**：推理服务器跨所有并发请求每秒生成的总 token 数。

**优化目标与系统权衡（Slide 66）**：
- **核心目标**：最小化 TTFT、降低 TPOT、最大化系统 Throughput。
- **吞吐量 vs TPOT 的根本权衡**：并发处理更多请求（增大 Batch Size）能提升全局吞吐量，但会延长单个用户的 TPOT。
- **三大评估启发式规律**：
  - **输出长度（Output Length）** 主导端到端总延迟；
  - **输入长度（Input Length）** 同时影响 Prefill 延迟、KV Cache 显存占用与解码阶段的注意力访存开销；
  - **模型规模（Model Size）** 越大延迟越高，但延迟增幅通常**低于**参数量的线性比例。

---

### 3.2 KV Cache 显存挑战与 PagedAttention / vLLM（Slides 68–73）

#### KV Cache 显存占用精确计算（Slides 68–69）

在 GPT 类自回归解码中，为避免重复计算历史 token 的键（Keys）与值（Values），必须将所有历史层的 K/V 缓存在 GPU 显存中（即 **KV Cache**），每步仅需输入当前最新 Query token。

以 **Llama-2-70B（假设使用标准 MHA）** 为例，计算 FP16 KV Cache 显存占用：

$$
\text{KV Cache 显存} = \underbrace{\text{BS}}_{\text{minibatch}} \times \underbrace{80}_{\text{layers}} \times \underbrace{64}_{\text{kv-heads}} \times \underbrace{128}_{d_{\text{head}}} \times \underbrace{N}_{\text{length}} \times \underbrace{2}_{\text{K \& V}} \times \underbrace{2\text{ bytes}}_{\text{FP16}} = 2.5\text{ MB} \times \text{BS} \times N
$$

代入不同部署规模可得：
- $\text{bs} = 1,\, n_{\text{seq}} = 512$：**1.25 GB**；
- $\text{bs} = 1,\, n_{\text{seq}} = 4096$（约一篇论文长度）：**10 GB**；
- $\text{bs} = 16,\, n_{\text{seq}} = 4096$：**160 GB**——仅 KV Cache 本身就需要 **2 张 80 GB A100 GPU**，尚不包含模型权重本身！

#### 连续显存分配的三大浪费与 PagedAttention（Slides 70–73）

传统推理框架为每个请求预先分配一大块连续显存来存放 KV Cache，导致严重的显存浪费（*Efficient Memory Management for Large Language Model Serving with PagedAttention*, Kwon et al., 2023）：
1. **内部碎片（Internal Fragmentation）**：由于输出长度事先未知，只能按最大可能长度过度分配（over-allocation）。
2. **预留浪费（Reservation）**：当前解码步尚未用到、但为未来输出提前锁死的显存槽位。
3. **外部碎片（External Fragmentation）**：不同请求序列长度参差不齐，释放后形成难以复用的零散空洞。

**vLLM 与 PagedAttention 的解决方案**：
- 借鉴操作系统（OS）经典的**虚拟内存与分页（Virtual Memory & Paging）**思想，将每个序列的逻辑 KV Cache 切分为固定大小的 **KV Block（页面）**，通过**块表（Block Table）**将逻辑块动态映射到非连续的物理 GPU 显存块上，按需逐块申请，几乎彻底消除内外碎片。
- 在多请求并发服务中，不同请求的物理块可以自由交错存放并高效回收。
- **动态块映射天然支持提示词共享（Prompt Sharing）**：在并行采样（Parallel Sampling）或束搜索（Beam Search）中，多条候选输出序列可直接共享相同的前缀逻辑块指向的物理块，仅在某分支需要写入新 token 且发生分叉时触发写时复制（Copy-on-Write），进一步成倍压缩 KV 显存占用。

---

### 3.3 批处理调度：从静态批处理到 Continuous Batching（Slides 75–77）

批处理（Batching）通过同时执行多个请求来摊薄权重读取带宽并充分利用 GPU 算力。课程对比了四种演进范式：

| 批处理策略 | 工作机制 | 适用场景与优缺点 |
| :--- | :--- | :--- |
| **No Batching** | 逐个串行处理请求 | GPU 算力严重闲置，吞吐极低 |
| **Static Batching（静态批处理）** | 凑满固定批次才开始推理，需等批内最长序列结束才释放 | 适合离线批处理任务；在线场景下排队延迟高，且短序列完成后大量 GPU 槽位空转 |
| **Dynamic Batching（动态批处理）** | 凑满批次或达到最大等待超时即触发执行（类似满员或到点发车的公交车） | 适合 Stable Diffusion 等各请求推理耗时均匀一致的生成模型，平衡吞吐与延迟 |
| **Continuous Batching（连续批处理）** | **逐词元（Iteration-level）调度**：一旦批内某条序列生成结束立即退出，新请求立刻在下一解码步补位加入 | **专为变长自回归 LLM 优化**：彻底消除等待最长序列的 GPU 空转气泡，最大化吞吐 |

---

### 3.4 IO 感知精确注意力：FlashAttention（Slides 79–80）

**FlashAttention**（*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, Dao et al., 2022）针对标准注意力机制需要反复向高带宽显存（HBM）读写 $O(N^2)$ 中间注意力矩阵的瓶颈：
- 利用**分块（Tiling）**技术，将 $Q, K, V$ 切块载入高速片上 SRAM 中完成局部点积与在线 Softmax 归约，**完全避免在 HBM 中物化（materialize）庞大的 $N \times N$ 注意力矩阵**。
- 在保证数学上**严格精确（Exact Attention）**的前提下，不仅将显存复杂度从 $O(N^2)$ 降至 $O(N)$，还在 NVIDIA H100 等现代 GPU 上为训练与长上下文推理带来数倍端到端加速。

---

### 3.5 投机解码：Speculative Decoding（Slides 82–83）

自回归解码逐个生成 token，在小批量场景下严重受限于显存带宽（每读一次全模型权重仅产出 1 个 token）。**投机解码（Speculative Decoding）**（Leviathan et al., 2023）的核心理念是将大模型从**“串行生成器”转变为“并行验证器”（From Generator to Verifier）**。

系统协同运行两个模型：
- **草稿模型（Draft Model）**：参数量小、解码极快的小型 LLM（例如 7B，参数量 $N$）；
- **目标模型（Target Model）**：待加速的高精度大型 LLM（例如 175B，参数量 $10\times N$）。

**三步执行流程**：
1. **串行起草**：草稿模型快速自回归解码出 $K$ 个候选草稿 token（例如图中 `Several`、`famous`、`songs`、`are`）。
2. **并行验证**：将前缀与这 $K$ 个草稿 token 一次性**非自回归并行**送入目标大模型，仅需**单次前向传播（一次权重读取）**即可同时获得每个位置的目标概率分布。
3. **接受与修正采样**：从前向后依次校验草稿 token，持续接受直至遇到首个被拒绝的位置，在该位置依据目标分布进行修正采样（若全部 $K$ 个草稿均被接受，还可直接额外收获第 $K+1$ 个奖励 token，如图中 `composed`），在数学上严格保证输出分布与目标大模型完全一致。

![Lecture 13 Slide 83：投机解码核心范式——小模型串行自回归生成草稿，大模型单次并行前向传播完成验证](/assets/images/lec13_s83.png)

---

### 3.6 本讲总结（Slide 84）

本讲从算法压缩到底层系统构建了完整的 LLM 高效部署技术全景图：
1. **量化**：SmoothQuant 破解 W8A8 激活离群值瓶颈；AWQ 与 TinyChat 以激活感知缩放与硬件融合核攻克边缘端 W4A16 访存墙；QServe 以渐进式反量化和 SmoothAttention 统一 W4A8KV4 高吞吐服务。
2. **剪枝与稀疏性**：Wanda 结合激活范数实现无微调权重剪枝；DejaVu 与 MoE 挖掘输入相关的动态计算稀疏性；SpAtten、H2O 与 Quest 逐代演进解决长上下文注意力与 KV Cache 瓶颈。
3. **LLM 服务系统**：围绕 TTFT/TPOT/Throughput 核心指标，综合运用 PagedAttention 消除 KV 显存碎片、Continuous Batching 消除变长调度空转、FlashAttention 削减 HBM IO、Speculative Decoding 以算力换带宽加速小批解码。
