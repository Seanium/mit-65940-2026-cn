本精学导读面向 AI 基础设施工程师与系统研究者，将 MIT 6.5940 第 13 讲（LLM Deployment Techniques）的 84 页幻灯片浓缩并展开为**可推导的数学证明、硬件级流水线图解与端到端性能建模框架**。你将从 Roofline 瓶颈出发，逐层拆解 **SmoothQuant、AWQ/TinyChat、QServe（W4A8KV4）** 的量化数学与寄存器级实现，统一理解 **Wanda / DejaVu / MoE / H2O / Quest** 稀疏机制，并完整掌握 **vLLM PagedAttention、Continuous Batching、FlashAttention 与 Speculative Decoding** 的核心系统原理。

---

## 一、系统全局观：为什么 LLM 部署是一场与“内存墙”和“碎片墙”的博弈

大语言模型的推理被严格割裂为两个硬件特征截然相反的阶段：

1. **Prefill（预填充 / Context 阶段）**：并行处理全部输入提示词（长度 $L_{\text{in}}$），线性层执行大规模矩阵-矩阵乘（GEMM，$[B \cdot L_{\text{in}}, D] \times [D, D']$），计算强度高，处于 **Compute-Bound（算力受限区）**，主导 **TTFT（Time To First Token）**。
2. **Decode（自回归解码 / Generation 阶段）**：每步仅生成 1 个新 token，线性层退化为矩阵-向量乘（GEMV，$[B, D] \times [D, D']$）。每输出 1 个 token 都必须从 HBM 完整读取一次全部模型权重以及所有历史 KV Cache，严重处于 **Memory-Bandwidth-Bound（显存带宽受限区）**，主导 **TPOT（Time Per Output Token）** 与总延迟。

### 1.1 Roofline 算术强度精确建模

考虑一次线性投影 $Y = X W$，其中 $X \in \mathbb{R}^{B \times C_{\text{in}}}$，$W \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$。当单步批大小为 $B$、权重位宽为 $b_W$ bytes、激活位宽为 $b_A$ bytes 时：
- 总乘加次数（MACs）：$B \cdot C_{\text{in}} \cdot C_{\text{out}}$（即 $2 B C_{\text{in}} C_{\text{out}}$ FLOPs）；
- 总 HBM 访存字节数：$C_{\text{in}} C_{\text{out}} b_W + B C_{\text{in}} b_A + B C_{\text{out}} b_A \approx C_{\text{in}} C_{\text{out}} b_W$（当 $B \ll C_{\text{in}}, C_{\text{out}}$ 时权重访存占绝对主导——在 LLaMA 单批解码中，FFN 权重访存量高达激活的 **1700×**）。

因此，线性层的**算术强度（Arithmetic Intensity, AI）**近似为：

$$
\text{AI}_{\text{FLOP/Byte}} \approx \frac{2 B C_{\text{in}} C_{\text{out}}}{C_{\text{in}} C_{\text{out}} b_W} = \frac{2 B}{b_W}, \qquad \text{CI}_{\text{MAC/Element}} \approx B
$$

以 **NVIDIA A100（HBM2e 带宽 $2\text{ TB/s}$）** 为例，不同量化格式在 Roofline 上的拐点（Ridge Point）截然不同：

```text
性能 (TOPS)
 624 ┤                                    ┌──────────────────── INT8×INT8 (W8A8) 屋顶
     │                                  ╱ │  ┌───────────────── INT4×INT8 (W4A8 / QServe) 屋顶
     │                                ╱   │ ╱  (低CI斜率翻倍 + 高CI双倍屋顶！)
 312 ┤                   ┌──────────╱─────┼──────────────────── FP16×FP16 屋顶
     │                 ╱ │        ╱       │  ┌───────────────── INT4×FP16 (W4A16 / AWQ) 屋顶
     │               ╱   │      ╱         │ ╱
     │   W4A16甜点区 ╱    │    ╱           │╱   W8A8甜点区
   0 └──────────────┴────┴──┴─────────────┴────────────────────► 计算强度 (Batch Size B)
     0             B=1  B=78 B=156       B=312
     [Decode 单批: Memory-Bound]      [Prefill / 大批Decode: Compute-Bound]
```

| 量化范式 | 权重位宽 $b_W$ | 有效权重读取吞吐 (A100) | TensorCore 峰值 (A100) | 算力/带宽拐点 $B^*$ | 最佳适用场景 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FP16 (W16A16)** | 2 Bytes | 1.0T 元素/秒 | 312 TOPS (156 TMACs) | $B^* = 156$ | 基准对照 |
| **SmoothQuant (W8A8)** | 1 Byte | 2.0T 元素/秒 | 624 TOPS (312 TMACs) | $B^* = 156$ | 云端高并发大 Batch 服务 |
| **AWQ (W4A16)** | 0.5 Byte | 4.0T 元素/秒 | 312 TOPS (156 TMACs) | $B^* = 39$ | 边缘/单批低延迟推理（Memory-Bound 极致加速） |
| **QServe (W4A8KV4)** | 0.5 Byte | 4.0T 元素/秒 | 624 TOPS (312 TMACs) | $B^* = 78$ | 云端全区间通吃（低批省带宽、高批享 624 TOPS） |

<div class="callout" markdown="1">
**核心架构直觉（一图统领全讲）**：
- **量化（SmoothQuant / AWQ / QServe）**：降低 $b_W$ 与 KV 位宽直接抬高 Roofline 左侧斜率；降低激活位宽至 INT8 直接抬高 Roofline 顶部天花板。
- **剪枝与稀疏（Wanda / DejaVu / MoE / Quest）**：从算法侧直接削减每 token 实际需要从 HBM 加载的参数量与历史 KV 页数。
- **服务系统（PagedAttention / Continuous Batching / Speculative Decoding）**：在不牺牲精度的前提下，通过消除 KV 碎片与调度空转来**增大有效 Batch Size $B$**，或通过草稿-并行验证将单请求 $B=1$ 的 Decode 强行推高为 $B=K+1$ 的验证计算，沿着 Roofline 曲线向右上方“爬坡”！
</div>

---

## 二、量化核心数学推导与交互实验：SmoothQuant、AWQ 与 QServe

在深入具体算法前，先回顾第 5–6 讲的均匀仿射量化基础公式：对于浮点张量 $r \in [r_{\min}, r_{\max}]$，给定目标位宽 $N$（对应整数范围 $[q_{\min}, q_{\max}]$），缩放因子与零点定义为：

$$
S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}, \qquad Z = \operatorname{round}\!\left(q_{\min} - \frac{r_{\min}}{S}\right), \qquad q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{r}{S}\right) + Z,\, q_{\min},\, q_{\max}\right)
$$

![Lecture 13 Slide 4：仿射量化映射机制与 2-bit 二进制补码编码表](/assets/images/lec13_s04.png)

请在下方的交互式量化实验室中动手调节位宽、激活离群值幅值、SmoothQuant 迁移强度 $\alpha$ 以及 AWQ 显著通道缩放倍数，直观观察量化步长 $\Delta$、截断误差与重构 MSE 的实时变化：

<div data-widget="mit-quant-lab"></div>

---

### 2.1 SmoothQuant：激活-权重难度迁移的严格数学推导

当 LLM 参数超过 **6.7B** 时，激活矩阵 $X \in \mathbb{R}^{T \times C_i}$ 的极少数固定特征通道（$<1\%$）会出现幅值高达 $50\text{–}100$ 的系统性离群值，而其余通道多位于 $[-1, 1]$。若采用逐张量或逐 token 量化，步长 $\Delta_X = \max(|X|) / 127$ 被离群通道撑大数十倍，导致 99% 正常通道的有效表示位宽坍塌到仅剩 2–3 bit。

#### 定理：平滑变换的动态范围均衡证明

SmoothQuant 引入对角平滑矩阵 $\operatorname{diag}(s)$（$s \in \mathbb{R}_+^{C_i}$），对线性层执行严格等价变换：

$$
Y = X W = \bigl(X \operatorname{diag}(s)^{-1}\bigr)\bigl(\operatorname{diag}(s) W\bigr) = \hat{X} \hat{W}
$$

定义第 $j$ 个通道的平滑缩放因子（$\alpha \in [0, 1]$ 为迁移强度）：

$$
s_j = \frac{\max(|X_j|)^{\alpha}}{\max(|W_j|)^{1-\alpha}}, \qquad j = 1, 2, \dots, C_i
$$

**逐步推导平滑后的通道最大绝对值**：
1. 对平滑后激活矩阵 $\hat{X}$ 的第 $j$ 列：
   $$
   \max(|\hat{X}_j|) = \frac{\max(|X_j|)}{s_j} = \frac{\max(|X_j|)}{\max(|X_j|)^{\alpha} / \max(|W_j|)^{1-\alpha}} = \max(|X_j|)^{1-\alpha} \cdot \max(|W_j|)^{1-\alpha} = \bigl(\max(|X_j|)\max(|W_j|)\bigr)^{1-\alpha}
   $$
2. 对平滑后权重矩阵 $\hat{W}$ 的第 $j$ 行：
   $$
   \max(|\hat{W}_j|) = s_j \cdot \max(|W_j|) = \frac{\max(|X_j|)^{\alpha}}{\max(|W_j|)^{1-\alpha}} \cdot \max(|W_j|) = \max(|X_j|)^{\alpha} \cdot \max(|W_j|)^{\alpha} = \bigl(\max(|X_j|)\max(|W_j|)\bigr)^{\alpha}
   $$

**关键结论**：
- 当取 $\alpha = 0.5$ 时，**每一个通道**都满足：
  $$
  \max(|\hat{X}_j|) = \max(|\hat{W}_j|) = \sqrt{\max(|X_j|) \cdot \max(|W_j|)}
  $$
  激活与权重在逐通道上精确分担几何平均动态范围！
- 当 $\alpha \to 0$ 时，$s_j \to \max(|W_j|)^{-1}$，所有通道权重被归一化到最大值为 $1$，几乎不迁移激活离群值；
- 当 $\alpha \to 1$ 时，$s_j \to \max(|X_j|)$，所有通道激活被完全拉平至最大值为 $1$，但全部离群动态范围压向了权重 $\hat{W}$，导致权重量化崩溃。
- 对于 LLaMA 等引入 **SwishGLU**（$\operatorname{SiLU}(XW_{\text{gate}}) \odot (XW_{\text{up}})$）的架构，门控逐元素相乘会进一步放大中间激活方差，此时往往需要略高一点的 $\alpha$（如 $0.75\text{–}0.85$）将更多难度转移至权重。

#### 零运行时开销的离线算子融合（Offline Fusion）

为什么 SmoothQuant 在推理时**不增加任何乘法指令**？因为 $\operatorname{diag}(s)^{-1}$ 可以直接吸收进前驱层参数中：
- **对 QKV 投影与 FFN FC1**：其前驱算子是 `LayerNorm` 或 `RMSNorm`：$X = \gamma \odot \tilde{X} + \beta$。只需离线修改归一化层的仿射参数：
  $$
  \hat{\gamma} = \gamma \oslash s, \qquad \hat{\beta} = \beta \oslash s
  $$
  即可直接输出平滑后的激活 $\hat{X}$！
- **对 Attention Out-Proj 与 FFN FC2**：前驱是线性变换或逐元素乘，同样可将 $s^{-1}$ 吸收到前一层权重输出维度中（对无法吸收的残差分支或特殊非线性门控，仅需极少量的逐元素乘）。

在 FasterTransformer 的系统级部署中，所有 GEMM（Q/K/V、Out-Proj、FC1、FC2）和注意力 BMM 均执行 INT8 算子，仅 LayerNorm、Softmax、ReLU 与残差加保留 FP16，最终让 **OPT-175B** 的部署硬件从 8 张 GPU 减半至 **4 张 GPU**，同时端到端延迟反而下降（如 seq=1024 时从 848 ms 降至 720 ms），显存从 389 GB 压缩至 200 GB。

---

### 2.2 AWQ：显著通道缩放的误差界推导与 TinyChat 硬件协同

对于单批/边缘解码（Memory-Bound），需要将权重压到 4-bit 甚至 3-bit（W4A16 / W3A16）。AWQ（Lin et al., MLSys 2024）的出发点是：保留 1% 按**激活分布**选出的显著权重通道不量化，就能让 OPT-6.7B（INT3-g128）的 WikiText-2 PPL 从 43.16 骤降至接近 FP16（12.29）的水平——而按权重幅值或随机选择 1% 几乎无效。

![Lecture 13 Slide 23：AWQ 通过激活矩阵 $X$ 的离群通道定位显著权重行，并对比按权重/随机/激活选择 1% 未量化通道的 PPL 改善](/assets/images/lec13_s23.png)

#### 严格推导：为什么缩放 $s$ 能以纯均匀 INT4 实现“等效混合精度”？

混合精度（99% INT4 + 1% FP16）会导致 GPU warp 分化与非对齐访存，严重拖慢解码速度。AWQ 证明：**通过逐通道缩放即可在全均匀 INT4 网格内等效保护显著通道**。

设某权重分组（如 $C_g = 128$）内有权重 $w \in \mathbf{w}$，采用有符号 $N$-bit 对称量化，量化步长 $\Delta = \frac{\max(|\mathbf{w}|)}{2^{N-1}}$。对单个元素 $w$ 乘以激活 $x$，其输出量化误差为：

$$
\operatorname{Err}\bigl(Q(w) \cdot x\bigr) = \bigl|Q(w) x - w x\bigr| = \Delta \cdot \underbrace{\left|\operatorname{Round}\!\left(\frac{w}{\Delta}\right) - \frac{w}{\Delta}\right|}_{\operatorname{Err}_{\text{round}} \in [0, 0.5]} \cdot |x|
$$

在均匀假设下，舍入误差 $\operatorname{Err}_{\text{round}} \sim \mathcal{U}(0, 0.5)$，其数学期望恒为 **$\mathbb{E}[\operatorname{Err}_{\text{round}}] = 0.25$**（与数值大小无关）。

现在，将显著通道的权重放大 $s > 1$ 倍、对应激活缩小 $s$ 倍（$s^{-1}$ 离线融合进前驱层），新的分组最大绝对值对应步长为 $\Delta' = \frac{\max(|\mathbf{w}'|)}{2^{N-1}}$。此时该显著通道的输出误差变为：

$$
\operatorname{Err}\!\left(Q(w \cdot s) \cdot \frac{x}{s}\right) = \Delta' \cdot \operatorname{Err}_{\text{round}}\!\left(\frac{w \cdot s}{\Delta'}\right) \cdot \frac{|x|}{s}
$$

**对比缩放前后的期望误差比值**：

$$
\frac{\mathbb{E}\bigl[\operatorname{Err}(Q(w \cdot s) \cdot x/s)\bigr]}{\mathbb{E}\bigl[\operatorname{Err}(Q(w) \cdot x)\bigr]} = \frac{\Delta'}{\Delta} \cdot \frac{1}{s}
$$

这里隐含了 AWQ 最精妙的**临界阈值（Sweet Spot）机制**：
1. **当 $s$ 适中（$|w_{\text{salient}}| \cdot s \le \max(|\mathbf{w}|)$）时**：放大这 1% 显著通道并不会打破当前权重组的最大值，即 **$\Delta' = \Delta$**！于是显著通道的输出量化误差**无代价地精确缩小为原来的 $1/s$**，且同组其余 99% 非显著通道的误差完全不变！
2. **当 $s$ 超过临界阈值 $s_{\text{crit}} = \frac{\max(|\mathbf{w}|)}{|w_{\text{salient}}|}$ 时**：$\Delta'$ 开始随 $s$ 线性膨胀（$\Delta' \propto s$），一方面显著通道自身的增益 $\frac{\Delta'}{\Delta s}$ 趋于饱和，另一方面同组内所有非显著通道的误差会被 $\frac{\Delta'}{\Delta}$ 放大！这完美解释了 Slide 24/26 中 OPT-6.7B 的实验曲线：缩放 $1.5\times \to 14.42$，$2\times \to \mathbf{14.07}$（最优），$4\times \to 14.49$（破坏非显著通道）。

因此，AWQ 不手工设定二值缩放，而是将逐通道缩放向量参数化为通道平均激活幅值 $s_X$ 的幂函数，以**输出激活的 $L_2$ 重构误差**为目标做快速一维网格搜索（通常在 $\alpha \in [0, 1]$ 均匀取 20 个点）：

$$
\mathcal{L}(s) = \bigl\|Q(W \cdot s)\bigl(\operatorname{diag}(s)^{-1} X\bigr) - W X\bigr\|_2, \qquad s = s_X^{\alpha}, \qquad \alpha^* = \arg\min_{\alpha \in [0, 1]} \mathcal{L}(s_X^{\alpha})
$$

**为何 AWQ 比 GPTQ 泛化性更好？** GPTQ 利用校准集估算海森矩阵逆 $H^{-1} = (2 X X^T)^{-1}$ 并逐列更新剩余权重，容易过拟合到校准集分布（例如在 WikiText-2 上校准后迁移至代码、指令微调或多模态 VILA 分布时精度下降）；而 AWQ **完全不修改/回归权重数值**，仅搜索单一标量超参 $\alpha$，极大降低了对校准集样本数与分布一致性的依赖。

#### TinyChat 底层硬件协同：交错位打包与融合反量化核

为了将 W4A16 的 4× 显存带宽压缩真正转化为 3× 以上的端到端推理加速，TinyChat 解决了两大底层瓶颈：

1. **128-bit 交错权重打包（Interleaved Packing，消除移位/重排开销）**
   若将 32 个 4-bit 权重按自然顺序 `[w0, w1, ..., w31]` 顺序打包，SIMD 寄存器解包时需要繁琐的逐字节掩码与奇偶交错合并指令。TinyChat 在离线重排阶段将相邻字节组装为 `(w_{i+16}, w_i)`：

```text
128-bit 打包寄存器 Pw (共 16 Bytes = 32 个 4-bit 权重):
Byte 0       Byte 1       Byte 2             Byte 15
┌─────┬─────┬─────┬─────┬─────┬─────┬───────┬─────┬─────┐
│ w16 │ w0  │ w17 │ w1  │ w18 │ w2  │  ...  │ w31 │ w15 │
└─────┴─────┴─────┴─────┴─────┴─────┴───────┴─────┴─────┘
  hi4   lo4   hi4   lo4   hi4   lo4           hi4   lo4

运行时仅需 3 条 128-bit SIMD 位指令 (Mask = 0x0F0F...0F):
(1) W_low  = Pw & Mask           ──► [ 0|w0,  0|w1,  0|w2,  ..., 0|w15 ] (16 个有序 INT8)
(2) tmp    = Pw >> 4             ──► [ ?|w16, ?|w17, ?|w18, ..., ?|w31 ]
(3) W_high = tmp & Mask          ──► [ 0|w16, 0|w17, 0|w18, ..., 0|w31 ] (16 个有序 INT8)
```

   仅用 **3 条逻辑指令**即可完成 32 个 4-bit 权重的并行解码（ARM NEON 实测加速 **1.2×**），GPU 端亦可利用类似交错布局配合 `lop3` 位逻辑指令将 8 个 INT4 快速转为 4 组 `half2` 寄存器。

2. **寄存器级在线反量化融合 GEMM（On-the-fly Dequantization Fusion）**
   朴素实现会先启动一个 Kernel 把整层 INT4 权重反量化为 FP16 写回 HBM，再调用 `cuBLAS` 做 FP16 GEMM——这不仅白白损失了 4× 带宽优势，还会多出一次 HBM 写+读。TinyChat 将 INT4 解包与 FP16 反量化直接内联进 GEMM 主循环的寄存器中，反量化后的 `half2` 权重不落盘、直接喂给 TensorCore 乘加单元；同时将 QKV/BMM/Softmax/BMM 融合为单 Attention Kernel，最终在 RTX 4090、Jetson Orin 与 RTX 4070 上全面实现 **>3×** 加速，并使 7B 模型顺利塞入仅 7 GB 可用显存的 Jetson Orin Nano。

![Lecture 13 Slide 43：AWQ 凭借算法简洁性与硬件高效性获 1900 万次下载并融入 TensorRT-LLM、vLLM、HuggingFace 等主流生态](/assets/images/lec13_s43.png)

---

### 2.3 QServe（W4A8KV4）：两级渐进式反量化与寄存器级并行

云端服务想要兼得 **W4A16 的低带宽开销**与 **W8A8 的 624 TOPS INT8 TensorCore 峰值算力**，自然指向 **W4A8KV4**。然而在此之前，激进的 W4A4 系统（Atom、QuaRot）在 A100 上的实测吞吐（~1,470 tok/s）甚至大幅落后于 TensorRT-LLM W8A8（2,104 tok/s）。QServe 精准诊断出 GPU 量化 GEMM 的隐藏杀手：**主循环（K-loop）内的 CUDA Core 操作开销与部分和寄存器爆炸**！

![Lecture 13 Slide 51：四种 GPU 量化 GEMM 流水线剖析——对比 TRT-W8A8、TRT-W4A16、ATOM-W4A4 与 QServe-W4A8 的主循环开销](/assets/images/lec13_s51.png)

#### 四大 GPU 量化 GEMM 流水线深度对比

| 架构 | 主循环 TensorCore 指令 | 主循环内 CUDA Core 额外工作 | Epilogue 尾声工作 | 硬件瓶颈诊断 |
| :--- | :--- | :--- | :--- | :--- |
| **TRT-W8A8** | `INT8 × INT8 → INT32` | **无（0 操作）** | `INT32→FP16` 并乘 $s_W s_X$ | 主循环最纯净，但权重读取为 8-bit，低批带宽吃亏 |
| **TRT-W4A16** | `FP16 × FP16 → FP32` | 每次迭代做 `INT4→FP16` 权重反量化 | 写回 FP16 | 峰值仅 312 TOPS，且主循环频繁执行 FP16 转换 |
| **ATOM-W4A4** | `INT4 × INT4 → INT32` | 每次迭代对 **INT32 部分和**做 `INT32→FP16` 乘 $s_{W_0} s_{X_0}$ 并累加入 FP32 | 写回 FP16 | **最差**：部分和数量远大于输入，反量化算力爆炸，且软件流水线需**双倍部分和寄存器**导致严重 Register Spilling |
| **QServe-W4A8** | `INT8 × INT8 → INT32` | 仅在整数域做 **INT4→INT8 寄存器并行解压** | `INT32→FP16` 并乘 $s_W^{(0)} s_X$ | **最优**：避免主循环内任何 FP16 转换与部分和反量化，兼享 4-bit 带宽与 624 TOPS INT8 算力 |

#### 渐进式分组量化（Progressive Group Quantization）数学公式

QServe 如何做到在主循环里**只做纯整数运算**就能完成分组反量化？核心在于**两级渐进式分解**：

1. **第 0 级（逐通道对称 FP16 → INT8）**：
   $$
   W \approx s_{W}^{(0)} \cdot Q_{W}^{(0)}, \qquad s_{W}^{(0)} \in \mathbb{R}_{\text{FP16}}^{C_{\text{out}}}, \quad Q_{W}^{(0)} \in [-127, 127]_{\text{INT8}}
   $$
2. **第 1 级（逐组非对称 INT8 → INT4，组大小 $C_g = 128$）**：将 $Q_{W}^{(0)}$ 进一步量化为无符号 INT4 $Q_{W}^{(1)} \in [0, 15]$，但刻意将组内缩放因子 $s_{W}^{(1)}$ 与零点 $z_{W}^{(1)}$ 限制在 **INT8（或纯整数）** 表示：
   $$
   Q_{W}^{(0)} \approx s_{W}^{(1)} \cdot \bigl(Q_{W}^{(1)} - z_{W}^{(1)}\bigr), \qquad s_{W}^{(1)}, z_{W}^{(1)} \in \mathbb{Z}_{\text{INT8}}
   $$

代入单次 GEMM 乘加展开：

$$
Y = X W \approx \underbrace{s_X \cdot s_W^{(0)}}_{\text{推迟到 Epilogue 执行 (FP16)}} \cdot \sum_{k=0}^{K-1} Q_{X_k} \cdot \Bigl[\underbrace{s_{W_k}^{(1)} \cdot \bigl(Q_{W_k}^{(1)} - z_{W_k}^{(1)}\bigr)}_{\text{主循环内用寄存器级并行纯整数解压至 INT8}}\Bigr]
$$

**工程妙处**：由于 $Q_{W_k}^{(1)}$ 是 4-bit，$s_{W_k}^{(1)}, z_{W_k}^{(1)}$ 是 8-bit 整数，主循环内一条 32-bit 寄存器可以打包处理 4 个 INT8（利用 SIMD 字节指令 / 寄存器级并行），无需转任何浮点即可精准还原出 INT8 权重 $Q_{W_k}^{(0)}$ 喂给 INT8 TensorCore，并将所有局部和直接累加进单一组 INT32 累加寄存器中，彻底消除 ATOM 的部分和反量化灾难！

#### SmoothAttention：攻克 KV4 量化离群值

将 KV Cache 压缩至 4-bit（KV4）可令单卡支持的并发 Batch Size 翻倍。实验发现 Value 矩阵分布平稳可直接量化，而经过旋转位置编码后的 **post-RoPE Key** 存在顽固的通道离群值。QServe 借鉴 SmoothQuant 思想提出 **SmoothAttention**：

$$
Z = Q K^{T} = (Q \Lambda) \cdot (K \Lambda^{-1})^{T}, \qquad \Lambda = \operatorname{diag}(\lambda), \qquad \lambda_i = \max(|K_i|)^{\alpha}
$$

- 由于 Query 向量在在线推理中保持高精度（不存入 KV Cache），将 K 的通道离群值通过 $\Lambda^{-1}$ 平滑掉、把放大因子 $\Lambda$ 转移到 Q 上几乎不引入任何精度损失；
- **RoPE 融合注意细节**：由于 RoPE 对相邻或成对维度 $(2i, 2i+1)$ 执行二维旋转矩阵 $R_\theta$，若要将缩放矩阵 $\Lambda$ 离线无开销融合进 $W_Q$ 和 $W_K$（即满足 $R_\theta (\Lambda x) = \Lambda (R_\theta x)$），只需令每一旋转对共享相同的标量缩放因子 $\lambda_{2i} = \lambda_{2i+1} = \max\bigl(\max(|K_{2i}|), \max(|K_{2i+1}|)\bigr)^{\alpha}$，即可让对角阵与 RoPE 旋转矩阵严格可交换，实现零额外开销融合！

---

## 三、剪枝与稀疏性的统一数学视角（Wanda、DejaVu、MoE 与注意力稀疏）

除了降低单参数位宽（量化），另一条正交路径是降低**有效计算/访存的参数数量（稀疏化）**。

### 3.1 Wanda 剪枝与 AWQ 的数学同源性

对于权重矩阵 $W \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}}}$ 与校准输入激活 $X \in \mathbb{R}^{C_{\text{in}} \times N}$，若将单个权重 $W_{ij}$ 置零（即施加扰动 $\Delta W_{ij} = -W_{ij}$），该层输出矩阵的平方 Frobenius 误差增量为：

$$
\Delta \mathcal{L}_{ij} = \bigl\|(W + \Delta W) X - W X\bigr\|_F^2 = \bigl\|(-W_{ij}) X_{j,:}\bigr\|_2^2 = W_{ij}^2 \cdot \|X_{j,:}\|_2^2
$$

开平方即直接导出 **Wanda（Weights and Activations，Sun et al., 2023）** 的重要性评分公式：

$$
S_{ij} = |W_{ij}| \cdot \|X_{j,:}\|_2
$$

**深度洞察**：AWQ 发现保护大激活通道对应的权重能最小化量化误差，Wanda 发现保留 $|W_{ij}| \cdot \|X_j\|_2$ 最大的权重能最小化剪枝误差——二者在数学本质上都是最小化**输出特征重建误差** $\|( \tilde{W} - W ) X\|_F$，而非孤立地最小化权重误差 $\|\tilde{W} - W\|_F$！

### 3.2 静态稀疏 vs 上下文稀疏（DejaVu）vs 结构化条件计算（MoE）

| 维度 | 静态权重剪枝（Wanda） | 上下文稀疏（DejaVu） | 混合专家（MoE / Switch） |
| :--- | :--- | :--- | :--- |
| **稀疏模式** | 所有输入共享固定掩码 | 每个输入 token 动态预测稀疏子网 | 路由器为每个 token 选择 Top-$k$ FFN 专家 |
| **预测/调度方式** | 离线一次性剪枝 | 轻量级异步两层 MLP 预测器提前预测下层激活头/神经元 | 端到端联合训练的门控线性路由器（Token-Choice / Expert-Choice） |
| **显存容量收益** | 配合压缩格式减少静态显存 | 总参数仍需驻留显存，但大幅削减单 token **访存带宽** | 总参数极大（显存需求高），但单 token **计算量与访存量**恒定 |
| **精度表现** | 中高稀疏度（>50%）开始掉点 | 85%+ 动态稀疏下近乎无损 | 同等 FLOPs 下困惑度远优于稠密模型 |

### 3.3 长上下文注意力稀疏的演进：SpAtten $\to$ H2O $\to$ Quest

长上下文解码中，KV Cache 访存超越模型权重成为首要瓶颈。三代注意力稀疏方法呈现出清晰的演进脉络：

1. **SpAtten（硬件架构级级联剪枝）**：按累计注意力分数在深层永久裁剪不重要 token/head；对低注意力分数的 token 跳过读取 $V$；先读 MSB 低比特计算注意力，仅当分布熵过高（不置信）时按需读取 LSB。
2. **H2O（Heavy-Hitter Oracle 驱逐策略）**：利用注意力分数的高度幂律分布（Power-law），将 KV Cache 限制在固定预算内，只保留**近期滑动窗口（Local Tokens）**与历史累计注意力最高的 **Heavy Hitter（H2）**，驱逐其余 KV。
3. **Quest（Query-Aware Page Selection，查询感知检索）**：
   - **指出 H2O 的根本缺陷**：注意力重要性是**高度依赖当前 Query** 的——某段历史文本（如长文开头的密码或人名）在过去 1000 个 token 中一直无人问津，一旦被 H2O 永久驱逐，当第 1001 个 Query 突然提问该事实时，模型将发生不可逆的“失忆”。
   - **Quest 的数学核心（页级注意力上界估计）**：不丢弃任何 KV，而是以固定页大小（如每页 $P=16$ 个 token）存储完整 KV Cache，并为每一页维护极小开销的逐维度键值包络元数据 $k_{\min}, k_{\max} \in \mathbb{R}^{d}$。当新 Query $q \in \mathbb{R}^d$ 到来时，该页内任意 token 与 $q$ 的最大可能点积严格有如下解析上界：
     $$
     \max_{k \in \text{Page}} \; q^{T} k = \max_{k \in \text{Page}} \sum_{i=1}^{d} q_i k_i \;\le\; \sum_{i=1}^{d} \max\bigl(q_i k_{i,\min},\, q_i k_{i,\max}\bigr)
     $$
     仅需极小带宽读取所有页面的 $(k_{\min}, k_{\max})$ 计算上界并选出 Top-$K$ 关键页面，随后只加载这 Top-$K$ 页的完整 K/V 执行精确注意力——兼得无损长程召回与数倍解码提速！

---

## 四、LLM 服务系统深解：PagedAttention、Continuous Batching、FlashAttention 与投机解码

### 4.1 KV Cache 显存公式与 vLLM PagedAttention 架构

对层数 $L$、KV 头数 $H_{\text{kv}}$、单头维度 $d$、序列总长 $N$、批大小 $B$、单元素字节数 $b_{\text{kv}}$ 的 Transformer，KV Cache 总显存为：

$$
M_{\text{KV}} = 2 \cdot B \cdot L \cdot H_{\text{kv}} \cdot d \cdot N \cdot b_{\text{kv}}
$$

- **Llama-2-70B（假设 MHA，$L=80, H_{\text{kv}}=64, d=128, b_{\text{kv}}=2$）**：每 token 每请求占 $2 \times 80 \times 64 \times 128 \times 2 = 2.5\text{ MB}$；当 $B=16, N=4096$ 时单 KV Cache 就暴涨至 **160 GB**（需两张 80GB A100！注：Llama-2-70B 实际采用 GQA，$H_{\text{kv}}=8$，已将 KV 压缩 $8\times$ 至 20 GB，但高并发与超长上下文下 KV 依然是头号显存瓶颈）。

传统连续内存分配会导致高达 **60%–80%** 的显存浪费（内部碎片 + 未来预留 + 外部碎片）。**vLLM PagedAttention** 引入操作系统虚拟分页机制：

```text
请求 A (Prompt 共享前缀 + 分支1)           物理 GPU KV Block 池 (非连续分布)
逻辑块 0 ("Four score...")  ──┐         ┌──► [ Block #7 ] (RefCount = 2, 只读共享)
逻辑块 1 ("and seven...")   ──┼──Block──┼──► [ Block #1 ] (RefCount = 2, 只读共享)
逻辑块 2 ("years ago")      ──┤  Table  ├──► [ Block #3 ] (RefCount = 1, A 独占)
                              │         │
请求 B (并行采样分支2)         │         │
逻辑块 0 ("Four score...")  ──┘ (共享)  │
逻辑块 1 ("and seven...")   ──┘ (共享)  │
逻辑块 2 ("months ago")     ──► CoW 触发 ──► [ Block #9 ] (RefCount = 1, 写时复制新分配)
```

- **碎片率逼近零**：内部碎片仅限于每条序列的**最后一个未满逻辑块**（平均浪费半个块，例如 Block Size = 16 时占总长 $< 4\%$）；彻底消除外部碎片与预留浪费。
- **Copy-on-Write（写时复制）前缀共享**：在 Parallel Sampling / Beam Search 中，多条候选分支通过引用计数（RefCount）零拷贝共享公共前缀物理块；仅当某分支需要向 `RefCount > 1` 的尾部物理块追加不同 token 时，分配一个新物理块并拷贝旧块内容，将并行采样的 KV 显存占用压缩最高达 55%。

---

### 4.2 Continuous Batching（Iteration-Level Scheduling）执行时间线

为什么传统 Static Batching 在 LLM 服务上效率极低？因为不同用户的输出长度高度不可预测（例如从 10 token 到 1000 token 不等）。对比二者在 4 槽位 GPU 上的时间线：

```text
(a) Static Batching (请求级静态批处理 — 严重尾延迟空转气泡)
Slot 1: [Prefill S1][D][D][EOS]░░░░░░░░░░░░░░░░░░ (空闲等待 S3！)
Slot 2: [Prefill S2][D][D][D][D][D][EOS]░░░░░░░░░ (空闲等待 S3！)
Slot 3: [Prefill S3][D][D][D][D][D][D][D][D][EOS] (最慢长尾请求)
Slot 4: [Prefill S4][D][EOS]░░░░░░░░░░░░░░░░░░░░░ (空闲等待 S3！)
        └─────────────────── 必须等全批结束，S5 才能入队 ───────────────────► t

(b) Continuous Batching (Iteration-Level 连续批处理 — 零空转满载)
Slot 1: [P S1][D][D][EOS][P S5][D][D][D][D][EOS][P S7][D]...
Slot 2: [P S2][D][D][D][D][D][EOS][P S6][D][D][D][D]...
Slot 3: [P S3][D][D][D][D][D][D][D][D][EOS][P S8][D]...
Slot 4: [P S4][D][EOS][P S9][D][D][D][EOS][P S10][D]...
        └─────────────── 每个解码迭代动态进出，消除所有空转气泡 ───────────────► t
```

通过将调度粒度从“整请求级”下沉至“单次 Forward 迭代级”（Iteration-level），配合 PagedAttention 动态回收已结束请求的 KV 物理块，Continuous Batching 与 vLLM 协同可将端到端吞吐提升数倍至数十倍，同时显著降低队列排队带来的 TTFT。

---

### 4.3 FlashAttention：IO 感知分块与在线 Softmax 精确重缩放

标准注意力 $O = \operatorname{softmax}(QK^T / \sqrt{d}) V$ 需要将 $S = QK^T \in \mathbb{R}^{N \times N}$ 写回 HBM，再读回算 Softmax 写回 $P \in \mathbb{R}^{N \times N}$，再读回乘 $V$，产生 $\Theta(N^2)$ 字节的 HBM 读写与显存占用。

**FlashAttention** 将 $Q, K, V$ 切块载入高速片上 SRAM（容量 $M$，带宽远高于 HBM），关键难题在于 **Softmax 的分母归一化项依赖整行所有块**。FlashAttention 利用 **Online Safe Softmax** 递推维持严格精确性：

假设已处理完前若干 $K, V$ 块，当前维护的局部统计量为行最大值 $m_{\text{old}}$、归一化分母 $l_{\text{old}}$ 与未/已归一化输出 $O_{\text{old}}$。当新一块 $(K_j, V_j)$ 载入 SRAM 计算出局部得分块 $S_{ij} = Q_i K_j^T / \sqrt{d}$ 时：

1. 计算新块局部最大值 $m_{\text{block}} = \operatorname{rowmax}(S_{ij})$，更新全局最大值：
   $$
   m_{\text{new}} = \max(m_{\text{old}},\, m_{\text{block}})
   $$
2. 计算新块局部指数权重 $P_{ij} = \exp(S_{ij} - m_{\text{new}})$，重缩放并更新归一化分母：
   $$
   l_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} l_{\text{old}} + \operatorname{rowsum}(P_{ij})
   $$
3. 利用相同重缩放系数在线修正累积输出矩阵：
   $$
   O_{\text{new}} = \operatorname{diag}(l_{\text{new}})^{-1} \Bigl(\operatorname{diag}(l_{\text{old}}) e^{m_{\text{old}} - m_{\text{new}}} O_{\text{old}} + P_{ij} V_j\Bigr)
   $$

所有中间块 $S_{ij}, P_{ij}$ 全程驻留片上 SRAM、永不写回 HBM！总 HBM 访问量从 $\Theta(N d + N^2)$ 锐减至 $\Theta\!\left(\frac{N^2 d^2}{M}\right)$，在长序列下实现数倍精确加速与 $O(N)$ 显存占用。

---

### 4.4 Speculative Decoding（投机解码）：严格无损数学证明与加速比建模

小批量 Decode 阶段 GPU 算力严重闲置——验证 $K+1$ 个 token 与生成 1 个 token 的权重读取量几乎完全相同，因此前向耗时基本一致！**投机解码（Leviathan et al., 2023）**正是利用这一硬件非对称性，用极小的草稿模型（分布 $q$）快速串行起草 $K$ 个 token，再用目标大模型（分布 $p$）一次并行前向完成校验。

![Lecture 13 Slide 83：投机解码将大模型从串行生成器转变为并行验证器，单次前向验证 4 个草稿 token 并额外输出第 5 个奖励 token](/assets/images/lec13_s83.png)

#### 严格数学证明：拒绝采样为何 100% 保持目标模型精确分布？

给定上下文前缀，设草稿模型生成的候选 token 采样自 $x \sim q(x)$，目标大模型在该位置的真实分布为 $p(x)$。对每个草稿 token $x$ 执行如下**修正拒绝采样（Modified Rejection Sampling）**：
1. 以概率 $\min\!\left(1,\, \frac{p(x)}{q(x)}\right)$ **接受**草稿 token $x$；
2. 否则（以概率 $1 - \min\!\left(1, \frac{p(x)}{q(x)}\right)$）**拒绝** $x$，停止后续草稿校验，并从**残差分布（Residual Distribution）**中重新采样一个修正 token：
   $$
   p'(x) = \frac{\max\bigl(0,\, p(x) - q(x)\bigr)}{\sum_{x'} \max\bigl(0,\, p(x') - q(x')\bigr)}
   $$

**定理**：上述过程最终输出的随机变量 $X$ 严格服从目标分布 $P(X = x) = p(x)$，对任意词表元素 $x$ 均成立！

**完整证明**：
先计算草稿被接受的总概率 $\beta$（亦即平均单步接受率）：
$$
\beta = \sum_{x'} q(x') \min\!\left(1,\, \frac{p(x')}{q(x')}\right) = \sum_{x'} \min\bigl(q(x'),\, p(x')\bigr)
$$
因此拒绝总概率为：
$$
1 - \beta = \sum_{x'} p(x') - \sum_{x'} \min\bigl(q(x'),\, p(x')\bigr) = \sum_{x'} \bigl(p(x') - \min(q(x'), p(x'))\bigr) = \sum_{x'} \max\bigl(0,\, p(x') - q(x')\bigr)
$$
这恰好等于残差分布 $p'(x)$ 的归一化分母！

现在对任意词表 token $x$，由全概率公式计算最终输出 $x$ 的概率（来自“草稿抽中 $x$ 且被接受”或“草稿被拒绝后残差重采样抽中 $x$”）：
$$
\begin{aligned}
P(X = x) &= P(\text{draft}=x \land \text{accept}) + P(\text{reject}) \cdot p'(x) \\
&= q(x) \cdot \min\!\left(1,\, \frac{p(x)}{q(x)}\right) + (1 - \beta) \cdot \frac{\max\bigl(0,\, p(x) - q(x)\bigr)}{1 - \beta} \\
&= \min\bigl(q(x),\, p(x)\bigr) + \max\bigl(0,\, p(x) - q(x)\bigr)
\end{aligned}
$$
分两种情形检验：
- 若 $p(x) \le q(x)$：$\min(q(x), p(x)) + 0 = p(x)$；
- 若 $p(x) > q(x)$：$q(x) + (p(x) - q(x)) = p(x)$。

**证毕！** 无论草稿模型多小、与大模型偏差多大，最终输出分布与直接运行目标大模型在数学上**100% 等价**（草稿质量只影响接受率 $\alpha$ 与加速比，绝不损伤生成质量）。

#### 端到端期望加速比解析公式

设单步平均接受率为 $\alpha \in (0, 1)$，每轮草稿步数为 $K$，单步草稿耗时与目标单次验证耗时之比为 $c = T_{\text{draft}} / T_{\text{target}} \ll 1$（例如 7B 草稿相对 70B/175B 目标，$c \approx 0.05\text{–}0.1$）：

1. **单轮验证的期望有效产出 token 数**：
   - 第 $i$ 个位置（$0 \le i \le K-1$）首次被拒绝时，我们收获前 $i$ 个被接受的草稿 + 第 $i+1$ 个修正采样 token，共 $i+1$ 个有效 token，发生概率为 $\alpha^i (1 - \alpha)$；
   - 若全部 $K$ 个草稿均被接受（概率 $\alpha^K$），还能白赚目标模型最后一位产出的第 $K+1$ 个奖励 token（如 Slide 83 中的 `composed`），共 $K+1$ 个有效 token！
   - 求期望（几何级数求和）：
     $$
     \mathbb{E}[\text{tokens per round}] = \sum_{i=0}^{K-1} (i + 1)\alpha^i(1-\alpha) + (K + 1)\alpha^K = \sum_{i=0}^{K} \alpha^i = \frac{1 - \alpha^{K+1}}{1 - \alpha}
     $$
2. **单轮总耗时**：$K \cdot T_{\text{draft}} + T_{\text{target}} = (K c + 1) T_{\text{target}}$（忽略小幅验证并行增量）。
3. **端到端墙钟加速比（Wall-Clock Speedup）**：
   $$
   \text{Speedup}(K, \alpha, c) = \frac{\mathbb{E}[\text{tokens per round}] \cdot T_{\text{target}}}{(K c + 1) T_{\text{target}}} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(K c + 1)}
   $$

**工程启示**：当 $K$ 过大时，分子受限于极限 $\frac{1}{1-\alpha}$ 而趋于饱和，分母 $Kc+1$ 持续线性增长，导致加速比先升后降；因此存在最优草稿步数 $K^*$（实践中常取 $K = 4\text{–}8$）。例如当 $\alpha = 0.8, c = 0.05, K = 5$ 时，$\mathbb{E}[\text{tokens}] = \frac{1 - 0.8^6}{0.2} \approx 3.69$，单轮耗时 $1.25\, T_{\text{target}}$，无损端到端加速高达 **$2.95\times$**！

---

## 五、深度推导与工程自测题

{% details 深度自测 1：SmoothQuant 动态范围均衡与数值误差定量验证 %}
**题目**：回顾 Slide 9–12 中的激活矩阵与权重矩阵：
$$
X = \begin{bmatrix} 2 & 16 & 2 & 9 \\ 1 & -16 & 2 & 6 \\ -2 & 8 & -1 & -9 \end{bmatrix}, \qquad
W = \begin{bmatrix} 2 & -1 & -2 & 2 \\ 1 & -1 & -1 & 1 \\ -2 & 2 & -1 & 2 \\ 1 & -1 & 1 & 1 \end{bmatrix}
$$
1. 若采用极端的 **有符号 INT4（范围 $[-7, 7]$，对称逐张量量化）**，分别计算 SmoothQuant（$\alpha=0.5$）前后 $X$ 与 $W$ 的量化步长 $\Delta_X, \Delta_W$ 及矩阵乘积 $XW$ 的相对重构误差改善直观。
2. 若强行将迁移强度设为 $\alpha = 1.0$，计算新的平滑向量 $s$ 与 $\max(|\hat{X}_j|), \max(|\hat{W}_j|)$，并说明为何此时反而不如 $\alpha = 0.5$。

**解答**：
1. **原始张量对称 INT4 量化（$q_{\max} = 7$）**：
   - $\max(|X|) = 16 \implies \Delta_X = 16 / 7 \approx 2.286$。此时第 0 列与第 2 列的全部小数值（$\pm 1, \pm 2$）被量化后只剩 $0$ 或 $\pm 1$（即 $0$ 或 $\pm 2.286$），所有 $\pm 1$ 元素全部舍入成 $0$（100% 信息丢失！）。
   - $\max(|W|) = 2 \implies \Delta_W = 2 / 7 \approx 0.286$，精度极度富裕（实际上 $W$ 全为整数，直接无损）。
   - **SmoothQuant（$\alpha = 0.5$）**：$\max|X| = [2, 16, 2, 9]$，$\max|W| = [2, 1, 2, 1]$，得 $s = [1, 4, 1, 3]$。
   - 平滑后 $\max(|\hat{X}|) = 4 \implies \Delta_{\hat{X}} = 4 / 7 \approx 0.571$（步长缩小 **4×**，且 $\hat{X}$ 所有元素均为 $[-4, 4]$ 内的整数，在 INT4 网格 $[-7, 7]$ 中甚至可做到**零误差精确表示**！）；
   - 同时 $\max(|\hat{W}|) = 4 \implies \Delta_{\hat{W}} = 4 / 7 \approx 0.571$，同样落入 $[-4, 4]$ 整数区间，**权重与激活双双实现零量化误差！**
2. **当 $\alpha = 1.0$ 时**：
   - $s_j = \max(|X_j|)^1 / \max(|W_j|)^0 = [2, 16, 2, 9]$。
   - $\max(|\hat{X}_j|) = [1, 1, 1, 1]$，激活步长 $\Delta_{\hat{X}} = 1/7$；
   - 但 $\max(|\hat{W}_j|) = [4, 16, 4, 9]$，权重全局最大值暴涨至 **16**，权重步长 $\Delta_{\hat{W}} = 16/7 \approx 2.286$！原本容易量化的权重第 0、2 行（原值 $\pm 1, \pm 2$，现值 $\pm 2, \pm 4$）在步长 2.286 下将遭受严重量化失真——验证了“$\alpha$ 过大时权重变难量化”的核心规律。
{% enddetails %}

{% details 深度自测 2：AWQ 临界缩放阈值与 QServe 主循环指令瓶颈分析 %}
**题目**：
1. 在某大小为 $C_g = 128$ 的权重组中，99% 的非显著通道权重落在 $[-0.8, 0.8]$，全局最大绝对值 $\max(|\mathbf{w}|) = 0.8$；仅有一个显著通道 $w_k = 0.25$ 对应高达 $x_k = 40$ 的激活离群值（其余通道激活均值 $|x| \approx 1$）。若采用有符号 INT4 分组量化（$q_{\max} = 7$），求在不增加非显著通道误差的前提下，该显著通道允许的最大“免费”缩放倍数 $s_{\text{crit}}$ 是多少？此时该显著通道的输出期望量化误差降低了多少？
2. 解释为什么 ATOM（W4A4）即使使用了吞吐更高的 INT4 TensorCore，在 A100 上的端到端吞吐（1,474 tok/s）却远低于 TRT-W8A8（2,104 tok/s）与 QServe-W4A8？

**解答**：
1. **临界缩放阈值计算**：
   - 原始分组步长 $\Delta = 0.8 / 7 \approx 0.1143$。
   - 只要缩放后的显著权重 $|w_k \cdot s| \le \max(|\mathbf{w}|) = 0.8$，组内全局最大绝对值就不会改变，即 $\Delta' = \Delta$。
   - 因此最大“免费”缩放倍数为：
     $$
     s_{\text{crit}} = \frac{0.8}{0.25} = 3.2
     $$
   - 当取 $s = 3.2$ 时，显著通道的期望输出量化误差从 $0.25 \cdot \Delta \cdot 40 \approx 1.143$ 降至 $\frac{1.143}{3.2} \approx 0.357$（精确降低 **3.2×**），同时组内其余 127 个非显著通道的量化步长 $\Delta' = \Delta$ 保持纹丝不动！
   - 若继续将 $s$ 盲目提高到 $6.4$，则 $\Delta'$ 翻倍至 $1.6/7$，所有 127 个非显著通道误差整体翻倍，而显著通道误差停留在 $0.357$ 不再下降，净误差反升。
2. **ATOM-W4A4 的 GPU 微架构瓶颈**：
   - 为了弥补 W4A4 的严重精度损失，ATOM 必须采用细粒度分组量化（如 $C_g = 128$），导致每次 K-loop 迭代产出的 INT32 部分和不能直接累加，必须在主循环内部调用 CUDA Core 执行 `INT32 → FP16` 转换、乘以组级缩放因子 $s_{W_0} s_{X_0}$、再累加至 FP32。
   - 在典型 GEMM Tile（如 $128 \times 128 \times 64$）中，输出部分和元素数（$128 \times 128 = 16384$）远大于输入权重元素数（$128 \times 64 = 8192$），且为隐藏延迟做软件流水线需要**双缓冲（Double Buffering）部分和寄存器**，导致每线程寄存器爆表（Register Pressure / 降低 Occupancy），CUDA Core 成为绝对瓶颈，彻底吞噬了 INT4 TensorCore 的理论算力优势。
   - QServe 则通过渐进式量化在主循环内仅对较小的权重输入做纯整数寄存器并行解压（INT4→INT8），把所有 FP16 转换与缩放彻底移至循环外的 Epilogue，从而最大化 TensorCore 利用率。
{% enddetails %}

{% details 深度自测 3：KV Cache 容量规划与投机解码最优草稿步数计算 %}
**题目**：
1. 某 70B 模型有 $L=80$ 层，采用 GQA（$H_{\text{kv}} = 8$ 个 KV 头，$d = 128$），模型权重采用 QServe W4A8 量化（4-bit 权重），KV Cache 分别考虑 FP16 与 QServe KV4（4-bit）。在一张 80 GB 显存的 A100 GPU 上（预留 10 GB 给框架、激活与临时工作区），若每个并发请求的平均序列长度为 $N = 8192$，分别计算 FP16 KV Cache 与 KV4 下单卡最多能支持的最大并发 Batch Size $B_{\max}$。
2. 在投机解码系统中，草稿模型与目标模型的单步延迟比为 $c = 0.08$，实测平均单步接受率 $\alpha = 0.75$。请计算草稿步数 $K = 3, 4, 5, 6$ 对应的端到端加速比，并确定最优 $K^*$。

**解答**：
1. **单卡最大并发 Batch Size 计算**：
   - 模型权重显存（70B × 0.5 Bytes/param）：约 $35\text{ GB}$（计入少量分组缩放开销约 $36\text{ GB}$）。
   - 可用于 KV Cache 的剩余显存：$80 - 36 - 10 = 34\text{ GB}$。
   - 每请求（$N=8192$）在 **FP16**（$b_{\text{kv}} = 2$ Bytes）下的 KV 显存：
     $$
     M_{\text{KV, FP16}} = 2 \times 80 \times 8 \times 128 \times 8192 \times 2\text{ B} = 2.684 \times 10^9\text{ B} \approx 2.50\text{ GB/req}
     $$
     单卡最大并发：$B_{\max,\text{FP16}} = \lfloor 34 / 2.50 \rfloor = \mathbf{13}$。
   - 若开启 **KV4**（$b_{\text{kv}} = 0.5$ Bytes，计入极少量量化元开销约 $0.65\text{ GB/req}$）：
     $$
     B_{\max,\text{KV4}} = \lfloor 34 / 0.65 \rfloor = \mathbf{52}
     $$
     并发容量直接提升 **4×**，将 GEMM 的有效 Batch Size 从 13（严重 Memory-Bound）推升至 52（逼近 A100 W4A8 拐点 $B^*=78$），带来巨大的系统级吞吐飞跃！
2. **投机解码最优 $K^*$ 计算**：
   代入加速比公式 $\text{Speedup}(K) = \frac{1 - 0.75^{K+1}}{0.25 \cdot (0.08 K + 1)}$：
   - $K = 3$：$\frac{1 - 0.75^4}{0.25 \times 1.24} = \frac{0.6836}{0.3100} \approx \mathbf{2.205\times}$
   - $K = 4$：$\frac{1 - 0.75^5}{0.25 \times 1.32} = \frac{0.7627}{0.3300} \approx \mathbf{2.311\times}$
   - $K = 5$：$\frac{1 - 0.75^6}{0.25 \times 1.40} = \frac{0.8220}{0.3500} \approx \mathbf{2.349\times}$ （**最优 $K^* = 5$**）
   - $K = 6$：$\frac{1 - 0.75^7}{0.25 \times 1.48} = \frac{0.8665}{0.3700} \approx \mathbf{2.342\times}$ （开始下降）
   可见在 $c=0.08, \alpha=0.75$ 下，$K^* = 5$ 达到峰值加速 $2.35\times$；继续拉长草稿长度反而因尾部边际接受概率衰减（$0.75^6 \approx 0.18$）不足以抵消固定草稿耗时（$+0.08$）而拖慢速度。
{% enddetails %}
