本精学指南面向系统工程与硬件架构视角，在完整覆盖 MIT 6.5940 第 12 讲（Transformer 与 LLM）全部核心知识点的基础上，对讲义中高度浓缩的**数学推导、硬件 Roofline 算术强度剖析、KV Cache 压缩架构演进（MHA $\to$ MQA $\to$ GQA $\to$ MLA）以及大模型激活异常值通道（Activation Outliers）**进行全展开剖析，打通从算法公式到 GPU 显存带宽与量化加速（第 13–15 讲）的底层直觉。

<div class="callout" markdown="1">
**系统学习地图（Why Lecture 12 Matters）**：在课程前半段（CNN 时代），效率瓶颈的核心是减少卷积 MAC/FLOPs；而进入 Transformer 与自回归大语言模型时代后，硬件瓶颈发生了根本性转移——**Prefill 阶段是算力受限（Compute-Bound），Decode 阶段是极端显存带宽受限（Memory-Bandwidth-Bound），长上下文受限于 KV Cache 显存容量，而低比特量化受限于固定通道上的激活异常值（Outlier Channels）**。理解本讲的每一处架构设计，本质上都是在理解如何对抗这四道硬件墙。
</div>

---

## 一、从前 Transformer 到现代 Transformer：硬件并行性与数学机理

![Lecture 12 Slide 2：以 ChatGPT 为代表的大语言模型已经将 Transformer 推向通用计算底座](/assets/images/lec12_s02.png)

### 1.1 序列建模的复杂度与并行度对比

在硬件执行层面，RNN、CNN 与 Self-Attention 的根本差异在于**最长依赖路径长度（Path Length）**与**串行操作数（Sequential Operations）**：

| 架构类型 | 每层计算复杂度 | 串行操作数（制约训练并行度） | 任意两 Token 最大依赖路径 | 硬件执行特征 |
| :--- | :---: | :---: | :---: | :--- |
| **RNN / LSTM** | $O(N \cdot d^2)$ | $O(N)$（严格串行） | $O(N)$（长程梯度衰减） | 难以填满 GPU Tensor Cores，无法跨序列维并行 |
| **1D CNN（核宽 $k$）** | $O(k \cdot N \cdot d^2)$ | $O(1)$（高度并行） | $O(\log_k N)$ 或 $O(N/k)$ | 并行性好，但缺乏全局长程语义路由能力 |
| **Self-Attention** | $O(N^2 \cdot d)$ | $O(1)$（训练/Prefill 全并行） | $O(1)$（任意两 token 一步直连） | 训练与 Prefill 极度友好 Tensor Core GEMM；代价是 $O(N^2)$ 注意力矩阵与自回归 KV Cache |

### 1.2 缩放点积注意力：为什么必须除以 $\sqrt{d_k}$？

给定单头查询 $q \in \mathbb{R}^{d_k}$ 与键 $k \in \mathbb{R}^{d_k}$，假设其各分量独立同分布，满足零均值、单位方差：$\mathbb{E}[q_i] = \mathbb{E}[k_i] = 0$，$\text{Var}(q_i) = \text{Var}(k_i) = 1$。则点积内积 $z = q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的均值与方差为：

$$
\mathbb{E}[z] = \sum_{i=1}^{d_k} \mathbb{E}[q_i]\mathbb{E}[k_i] = 0, \qquad \text{Var}(z) = \sum_{i=1}^{d_k} \text{Var}(q_i)\text{Var}(k_i) = d_k
$$

当头维度 $d_k = 128$ 时，点积标准差高达 $\sqrt{128} \approx 11.3$。若直接输入 Softmax，极大值与其余项的差值可达数十，导致 $\text{Softmax}(z)$ 坍缩为近似 **One-Hot 分布**。此时 Softmax 的雅可比矩阵：

$$
\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j) \approx 0 \quad (\text{当 } p_i \to 1 \text{ 或 } 0)
$$

直接触发**梯度消失**。除以 $\sqrt{d_k}$ 后，$\text{Var}(z / \sqrt{d_k}) = 1$，使 Softmax 始终工作在梯度健康、非饱和的线性动态区间内。

### 1.3 注意力掩码与 Pre-Norm 梯度高速公路

![Lecture 12 Slide 25：编码器全局双向掩码（Global）与解码器因果下三角掩码（Causal）](/assets/images/lec12_s25.png)

- **硬件优化视角看因果掩码（Causal Mask）**：在因果自注意力中，上三角一半元素恒被屏蔽（置为 $-\infty$）。现代算子如 **FlashAttention** 在 GPU SRAM 分块调度时直接跳过全掩码上三角 Block，使因果注意力在 Prefill 阶段的有效计算量直接减半（从 $4 B S^2 d$ 降至 $2 B S^2 d$ FLOPs）。
- **Pre-Norm 为何取代 Post-Norm**：
  - **Post-Norm**：$x_{l+1} = \text{LN}(x_l + F_l(x_l))$，反向传播经过 $L$ 层时，残差主干被连乘 $L$ 个 LayerNorm 雅可比矩阵，深层网络极易出现梯度爆炸/消失，必须依赖极精细的学习率 Warmup。
  - **Pre-Norm**：$x_{l+1} = x_l + F_l(\text{LN}(x_l))$，展开至第 $L$ 层得：

$$
x_L = x_0 + \sum_{l=0}^{L-1} F_l(\text{LN}(x_l)) \implies \frac{\partial \mathcal{L}}{\partial x_0} = \frac{\partial \mathcal{L}}{\partial x_L}\left(I + \sum_{l=0}^{L-1}\frac{\partial F_l(\text{LN}(x_l))}{\partial x_0}\right)
$$

恒等项 $I$ 构成了贯通深层网络的**无损梯度高速公路**，因此 LLaMA、GPT-3 等深层模型一律采用 Pre-Norm（并进一步简化为去除均值中心化的 **RMSNorm** 以减少约 15%–30% 的归一化访存与归约开销）。

---

## 二、现代 Transformer 关键组件推导：RoPE 与 SwiGLU

### 2.1 RoPE 旋转位置嵌入与上下文插值推导

![Lecture 12 Slide 45：RoPE 通过将特征拆分为二维旋转对，使 Q 与 K 内积自然仅依赖于相对位移 m-n](/assets/images/lec12_s45.png)

对于维度为 $d$（偶数）的向量 $q_m, k_n \in \mathbb{R}^d$，RoPE 将其按相邻两维划分为 $d/2$ 个二维子平面。在第 $i$ 个子平面（基频 $\theta_i = b^{-2(i-1)/d}$，原始论文 $b = 10000$，Llama 3 增至 $b = 500000$）上，位置 $m$ 对应的 $2 \times 2$ 正交旋转矩阵为：

$$
R_{\theta_i, m} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix}
$$

利用旋转矩阵的正交群性质 $R_{\theta_i, m}^T R_{\theta_i, n} = R_{\theta_i, n-m}$，位置 $m$ 的 Query 与位置 $n$ 的 Key 在旋转后的内积为：

$$
\left(R_{\Theta, m}^d q_m\right)^T \left(R_{\Theta, n}^d k_n\right) = q_m^T \left(R_{\Theta, m}^d\right)^T R_{\Theta, n}^d k_n = q_m^T R_{\Theta, n-m}^d k_n
$$

**工程实现细节**：无需显式构造稀疏分块对角矩阵 $R_{\Theta, m}^d$（那样会带来 $O(d^2)$ 计算），只需用逐元素向量运算（$O(d)$ 复杂度）即可实现：

```text
RoPE(x, m) = [x_1, x_2, ..., x_d] ⊙ [cos(mθ_1), cos(mθ_1), ..., cos(mθ_{d/2})]
           + [-x_2, x_1, ..., x_{d-1}] ⊙ [sin(mθ_1), sin(mθ_1), ..., sin(mθ_{d/2})]
```

**为什么位置插值（Position Interpolation）有效？**
当模型仅在 $m \in [0, L_{\text{train}})$ 训练时，注意力网络只见过最大相对相角 $\Delta\phi_{\max} = L_{\text{train}} \theta_i$。直接外推到 $L' = s \cdot L_{\text{train}}$ 时，低频维度进入从未见过的分布外相角区导致注意力崩溃；而将频率缩放为 $\theta'_i = \theta_i / s$（等价于将位置映射为 $m' = m / s$），则所有相角均严格落在 $[0, L_{\text{train}}\theta_i]$ 的已训练插值区间内，仅需极少量长文本微调即可恢复高精度（后续如 NTK-aware / YaRN 则进一步按高频少缩放、低频多缩放保留局部高分辨率）。

### 2.2 SwiGLU 维度配比与算子融合

![Lecture 12 Slide 60：SwiGLU 与标准 FFN 对比、GeLU/Swish 曲线及困惑度基准测试结果](/assets/images/lec12_s60.png)

标准 FFN 含 2 个线性矩阵 $W_1 \in \mathbb{R}^{d \times 4d}$ 与 $W_2 \in \mathbb{R}^{4d \times d}$，总参数量为 $8d^2$。SwiGLU 含 3 个矩阵 $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{ff}}$ 与 $W_{\text{down}} \in \mathbb{R}^{d_{ff} \times d}$，为维持 $3 d \cdot d_{ff} = 8 d^2$ 的等参数预算，取：

$$
d_{ff} = \frac{8}{3} d \quad (\text{实际工程常向上对齐至 128 或 256 的整数倍以适配 Tensor Core Tile})
$$

例如 Llama-2-7B（$d=4096$）中 $\frac{8}{3} \times 4096 = 10922.7$，对齐 256 倍数后取 $d_{ff} = 11008$。在推理引擎（如 TensorRT-LLM、vLLM）中，通常将 $W_{\text{gate}}$ 和 $W_{\text{up}}$ 沿列拼接为一个融合权重矩阵 $W_{\text{gate\_up}} \in \mathbb{R}^{d \times 2d_{ff}}$，一次 GEMM 算完两路投影，再用单个融合 CUDA Kernel 完成 `SiLU(gate) * up`，显著减少全局显存读写次数。

---

## 三、核心系统剖析：Prefill（算力受限）vs. Decode（访存受限）

这是理解一切 LLM 推理优化（批处理、量化、投机解码、KV 压缩、PD 分离）的**第一性原理**。

### 3.1 单层 Transformer 的精确 FLOPs 与访存量建模

设模型隐藏维为 $d$，批大小为 $B$，当前步输入序列长度为 $S$（Prefill 时 $S = S_{\text{prompt}} \gg 1$；Decode 时 $S = 1$），历史上下文长度为 $S_{\text{ctx}}$，权重与激活精度为 FP16/BF16（每元素 $2\text{ Bytes}$），采用标准 MHA（$H \cdot d_h = d$）与 SwiGLU（$d_{ff} = \frac{8}{3}d$）：

1. **线性投影层（Q, K, V, O + SwiGLU 三矩阵）**：
   - **Q/K/V/O 权重参数**：$4 d^2$，计算量 $8 B S d^2$ FLOPs；
   - **SwiGLU 权重参数**：$3 \cdot d \cdot \frac{8}{3}d = 8 d^2$，计算量 $16 B S d^2$ FLOPs；
   - **单层线性投影总计**：参数量 $P_{\text{layer}} = 12 d^2$，计算量 $\text{FLOPs}_{\text{linear}} = 24 B S d^2 = 2 B S P_{\text{layer}}$。
2. **自注意力核心（$QK^T$ 与 $PV$）**：
   - **Prefill（因果掩码）**：$\text{FLOPs}_{\text{attn, prefill}} = 2 \cdot 2 B S^2 d \times \frac{1}{2} = 2 B S^2 d$（全注意力为 $4 B S^2 d$）；
   - **Decode（单 token 查询历史 $S_{\text{ctx}}$ 个 KV）**：$\text{FLOPs}_{\text{attn, decode}} = 4 B S_{\text{ctx}} d$。

### 3.2 Roofline 算术强度（Arithmetic Intensity）分水岭

硬件 **Roofline 脊点（Ridge Point）** 定义为峰值算力与 HBM 显存带宽之比：

$$
I^* = \frac{\text{Peak Compute (FLOPs/s)}}{\text{Memory Bandwidth (Bytes/s)}}
$$

以 **NVIDIA H100 SXM5** 为例：FP16 Tensor Core 稠密算力 $\approx 989\text{ TFLOPS}$，HBM3 带宽 $= 3.35\text{ TB/s}$，则脊点为：

$$
I^*_{\text{H100}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{295\text{ FLOPs/Byte}}
$$

任意算子若其算术强度 $I < 295\text{ FLOPs/Byte}$，就处于 **Memory-Bandwidth-Bound（访存受限）** 区间，算力单元大部分时间在空转等数据；若 $I \ge 295\text{ FLOPs/Byte}$，则进入 **Compute-Bound（算力受限）** 区间。

#### （1）线性层：Prefill GEMM vs. Decode GEMV

对于任一线性层 $Y = X W$（$X \in \mathbb{R}^{(BS) \times d_{\text{in}}}$，$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，FP16 = 2 Bytes）：

$$
I_{\text{linear}} = \frac{\text{FLOPs}}{\text{Bytes}} = \frac{2 \cdot (B S) \cdot d_{\text{in}} \cdot d_{\text{out}}}{2 \cdot (d_{\text{in}} d_{\text{out}} + B S d_{\text{in}} + B S d_{\text{out}})} = \frac{1}{\frac{1}{BS} + \frac{1}{d_{\text{out}}} + \frac{1}{d_{\text{in}}}}
$$

- **Prefill 阶段（例如 $B = 1, S = 2048, d_{\text{in}} = d_{\text{out}} = 4096$）**：
  - $B S = 2048$ 与 $d$ 同量级，代入得：
  $$I_{\text{linear, prefill}} = \frac{1}{\frac{1}{2048} + \frac{1}{4096} + \frac{1}{4096}} \approx \mathbf{1024\text{ FLOPs/Byte}} \gg 295$$
  - **结论**：Prefill 阶段所有线性层均为大规模矩阵-矩阵乘（GEMM），权重从 HBM 读出一次被数千个 token 充分复用，处于**强算力受限（Compute-Bound）**，TTFT（首字延迟）由 GPU 峰值 TFLOPS 决定。

- **Decode 阶段（$S = 1$，单步只生成一个 token）**：
  - 当 $B \ll d$ 时，$\frac{1}{d_{\text{in}}} + \frac{1}{d_{\text{out}}}$ 可忽略，于是得到极其简洁的黄金近似：
  $$I_{\text{linear, decode}} \approx \mathbf{B\text{ FLOPs/Byte}} \quad (\text{FP16 权重})$$
  - 当单并发 **$B = 1$** 时，算术强度仅 **$1\text{ FLOP/Byte}$**！H100 实际算力利用率不足 $\frac{1}{295} \approx \mathbf{0.34\%}$！每生成一个 token 都必须把全部模型权重（如 70B FP16 = 140 GB）从 HBM 搬运一遍，单步耗时下限 $\ge \frac{140\text{ GB}}{3.35\text{ TB/s}} \approx 41.8\text{ ms}$。
  - **W4A16 权重量化为何能直接加速 Decode？** 将权重压缩至 INT4（0.5 Byte/参数）后，搬运字节数降至 $1/4$，Decode 线性层算术强度直接提升 $4\times$（变为 $\approx 4 B$ FLOPs/Byte），单步显存读取延迟直接砍掉 75%！

#### （2）自注意力层：为什么加大 Batch Size 拯救不了 MHA 的 Decode Attention？

这是最容易被忽视的关键陷阱！在 Decode 阶段（$S=1$），批内每个请求都有**各自独立的历史上下文**，它们的 KV Cache **无法跨样本共享**。对单层 MHA 注意力：
- **计算量**：$\text{FLOPs}_{\text{attn}} = 4 B H S_{\text{ctx}} d_h$（$QK^T$ 占一半，$PV$ 占一半）；
- **访存量**：必须从 HBM 读取该批次全部 $K, V$ 缓存（FP16）：$\text{Bytes}_{\text{attn}} \approx 2 \cdot (2 B H_{kv} S_{\text{ctx}} d_h) = 4 B H_{kv} S_{\text{ctx}} d_h$ Bytes。

二者相除，分子分母中的 $B$ 与 $S_{\text{ctx}}$ **全部消去**：

$$
I_{\text{attn, decode}} = \frac{4 B H_q S_{\text{ctx}} d_h}{4 B H_{kv} S_{\text{ctx}} d_h} = \mathbf{\frac{H_q}{H_{kv}}\text{ FLOPs/Byte}} \quad (\text{FP16 KV Cache})
$$

<div class="callout" markdown="1">
**核心架构洞察**：
1. 在 **MHA**（$H_q = H_{kv}$）下，无论 Batch Size 增大到 64 还是 256，Decode 阶段的 Attention 算术强度永远锁死在 **$1\text{ FLOP/Byte}$**，绝对无法靠增大 Batch Size 走出 Memory-Bound！
2. **GQA（$H_q / H_{kv} = r$）** 让 $r$ 个不同的 Query 头复用同一个从 HBM 读入片上 SRAM 的 KV 头，使 Decode Attention 的算术强度直接提升 **$r$ 倍**（例如 GQA-8 从 $1$ 升至 $8\text{ FLOPs/Byte}$）——这不仅压缩了 $8\times$ 显存容量，更实打实削减了 $8\times$ 的 Attention 访存时间！
</div>

```text
  H100 SXM5 Roofline 模型 (FP16 Tensor Core = 989 TFLOPS, HBM3 = 3.35 TB/s)
  性能 (TFLOPS)
  1000 |                                   ____________________________  989 TFLOPS 算力天花板
       |                                 /|            ● Prefill GEMM
   300 |                               /  |              (I ≈ 1024, Compute-Bound)
       |                             /    |
   100 |                           /      |
       |                         /   ● Decode Linear (B=64, I≈64)
    30 |                       /          |
       |                     /   ● GQA-8 Attn (I≈8)
    10 |                   /              |
       |                 /                |
     3 |               ● Decode Linear (B=1, I≈1) & MHA Attn (任意B, I≈1)
       +---------------+------------------+-----------------------------> 算术强度 I (FLOPs/Byte)
       0.5             1                 295 (脊点 I*)                 2000
```

---

## 四、KV Cache 显存增长与压缩架构演进：MHA $\to$ MQA $\to$ GQA $\to$ MLA

### 4.1 KV Cache 显存增长与“权重反超临界点”

通用 KV Cache 显存公式（$b_{\text{KV}}$ 为每元素字节数，FP16 为 2，FP8/INT8 为 1，INT4 为 0.5）：

$$
\text{Mem}_{\text{KV}} = 2 \cdot B \cdot L \cdot H_{kv} \cdot d_h \cdot S \cdot b_{\text{KV}}
$$

何时 KV Cache 会超过 FP16 模型权重显存（$\text{Mem}_W \approx 2 \cdot 12 L d^2 = 24 L d^2$ Bytes，假设 MHA 时 $H_{kv} d_h = d$）？令 $\text{Mem}_{\text{KV}} = \text{Mem}_W$：

$$
4 B L d S = 24 L d^2 \implies (B \cdot S)^* = 6 d
$$

对 Llama-2-70B（$d = 8192$，若用 MHA），临界总 Token 数仅需 $(B \cdot S)^* = 6 \times 8192 \approx \mathbf{49{,}152\text{ tokens}}$（即 $BS = 24, S = 2048$ 或 $BS = 12, S = 4096$），KV Cache 就会超过整个 140 GB 的模型权重！

下方交互计算器可以实时模拟上下文长度 $L$、KV 量化位宽与 GQA 头数对 70B 级模型 KV Cache 显存及 H100 单步读取延迟地板的影响：

<div data-widget="mit-kv-budget"></div>

### 4.2 注意力 KV 压缩全景演进：MHA $\to$ MQA $\to$ GQA $\to$ MLA

除了讲义重点介绍的 **MHA / MQA / GQA**，现代超大规模开源模型（如 **DeepSeek-V2 / DeepSeek-V3 / R1**）进一步提出了 **多头潜在注意力（Multi-Head Latent Attention, MLA）**，实现了比 GQA 更高压缩率与更强表达能力的统一。

```text
MHA (H个Q, H个K, H个V)     MQA (H个Q, 1个K, 1个V)     GQA (H个Q, G个K, G个V)     MLA (低秩联合潜在压缩)
[Q1 Q2 ... QH]             [Q1 Q2 ... QH]             [Q1..Qr] ... [Q..QH]       h_t ──► W^DKV ──► c_t^KV (d_c 维)
 │  │       │                \  |   /                  \  | /       \  | /            [仅缓存 c_t^KV + k_t^R!]
[K1 K2 ... KH]                 [K1]                     [K1]   ...   [KG]        推理时矩阵吸收:
[V1 V2 ... VH]                 [V1]                     [V1]   ...   [VG]        (q_t^C W^UK)^T · c_j^KV
KV: 2·H·d_h                KV: 2·d_h                  KV: 2·G·d_h                KV: d_c + d_h^R  (远小于 2·G·d_h)
```

#### MLA（Multi-Head Latent Attention）核心数学推导

1. **低秩联合 KV 压缩**：不再分别缓存庞大的 $K_t, V_t \in \mathbb{R}^{H d_h}$，而是将输入隐状态 $h_t \in \mathbb{R}^d$ 投影到一个极低维的共享潜在向量（Latent Vector）$c_t^{KV}$：
   $$c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c} \qquad (d_c \ll H d_h, \text{ 例如 } d_c = 512)$$
   在训练或概念展开时，各头所需的 $K, V$ 通过上投影矩阵恢复：$k_t^C = W^{UK} c_t^{KV}$，$v_t^C = W^{UV} c_t^{KV}$。

2. **推理期矩阵吸收技巧（Matrix Absorption）**：如果推理时真把 $c_j^{KV}$ 还原成 $k_j^C$，访存并未省下。MLA 的精妙之处在于利用矩阵乘法结合律，将上投影矩阵 $W^{UK}$ **直接吸收到 Query 侧**：
   $$(q_t^C)^T k_j^C = (q_t^C)^T (W^{UK} c_j^{KV}) = \underbrace{\left((W^{UK})^T q_t^C\right)^T}_{\tilde{q}_t^C} c_j^{KV}$$
   同理，值上投影 $W^{UV}$ 可以直接与注意力输出矩阵 $W^O$ 相乘合并（$W^O W^{UV}$）。因此，**Decode 阶段只需从 HBM 读取单一紧凑向量 $c_j^{KV}$，完全无需还原 K/V 矩阵！**

3. **解耦 RoPE（Decoupled RoPE）解决位置编码冲突**：
   如果在 $q_t^C, k_j^C$ 上直接施加位置依赖的旋转矩阵 $R_{\Theta, m}^d$，则 $(R_m q_t^C)^T (R_n W^{UK} c_j^{KV}) = (q_t^C)^T R_{n-m} W^{UK} c_j^{KV}$——中间夹着与位置相关的 $R_{n-m}$，导致 $W^{UK}$ **无法跨位置吸收合并**！MLA 的解决方案是将每个头的 Q/K 拆为**无位置内容分量（$q^C, k^C$）**与**极小维度的共享 RoPE 分量（$q^R, k^R \in \mathbb{R}^{d_h^R}$，如 $d_h^R = 64$ 且所有头共享同一个 $k_t^R$）**，最终注意力分数为两项之和：
   $$\text{Score}_{t, j} = \tilde{q}_t^C \cdot c_j^{KV} + \text{RoPE}(q_t^R, t)^T \text{RoPE}(k_j^R, j)$$

#### 四代注意力 KV Cache 架构综合对比（以 128 头、$d_h=128$ 为基准）

| 架构 | 每层每 Token KV 缓存标量数 | 相对 MHA 压缩比 | Decode Attention 算术强度（FP16） | 表达能力与工程特点 |
| :--- | :---: | :---: | :---: | :--- |
| **MHA** | $2 H d_h = 32{,}768$ | $1\times$ | $1$ FLOP/Byte | 表达力强，但长上下文/大并发显存与带宽灾难 |
| **GQA（$G=8$）** | $2 G d_h = 2{,}048$ | $16\times$ | $16$ FLOPs/Byte | Llama-2-70B / Llama-3 / Mistral 标配，实现简单、精度接近 MHA |
| **MQA（$G=1$）** | $2 d_h = 256$ | $128\times$ | $128$ FLOPs/Byte | 极限省显存，但大模型训练稳定性与精度有损 |
| **MLA（$d_c=512, d_h^R=64$）** | $d_c + d_h^R = \mathbf{576}$ | **$56.9\times$** | 极高（所有头共享读取 $c_j^{KV}$） | 通过低秩矩阵吸收兼具**超低 KV 显存**与 **超过 MHA 的建模精度** |

---

## 五、LLM 激活异常值通道（Activation Outliers）：通往第 13 讲量化的桥梁

当 Transformer 语言模型参数规模超过约 **6.7B** 时，系统工程师在尝试将其部署为高效 W8A8（INT8 权重 + INT8 激活）或 W4A4 推理时，会遭遇一个 CNN 时代从未出现过的严重硬件障碍——**系统性涌现激活异常值（Systematic Emergent Activation Outliers）**（Dettmers et al., *LLM.int8()*; Xiao et al., *SmoothQuant*; Lin et al., *AWQ*）。

### 5.1 硬件数据分布特征：激活的“摩天大楼” vs. 权重的“平原”

对典型大语言模型（如 OPT-13B、LLaMA-7B/70B）线性层输入激活 $X \in \mathbb{R}^{T \times C_{\text{in}}}$ 与权重 $W \in \mathbb{R}^{C_{\text{in}} \times C_{\text{out}}}$ 进行统计分析，会观察到高度不对称的几何分布：
- **权重矩阵 $W$ 极其平滑**：绝大多数元素均匀分布在极窄区间内（如 $[-0.2, 0.2]$），极易量化。
- **激活矩阵 $X$ 存在极少数固定异常通道**：仅占总通道数 **$0.1\%\text{–}1\%$** 的特定特征列（Channel），其幅值比其余 99% 正常通道高出 **$20\times\text{–}100\times$**（例如异常列幅值高达 $60\text{–}100$，正常列仅 $1\text{–}3$），且这些异常通道**稳定地出现在序列中的几乎每一个 Token 上**！

```text
  激活矩阵 X [T tokens × C_in channels]                权重矩阵 W [C_in × C_out]
  通道 j:   0  1  2  3  4  [5] 6  7  8  9             通道 i
  tok 0:    1  2  1  1  2  [85] 1  2  1  1            row 0:  0.1 -0.2  0.1  0.2
  tok 1:    2  1  1  2  1  [92] 2  1  2  1            row 1: -0.1  0.1  0.2 -0.1
  tok 2:    1  1  2  1  1  [78] 1  1  1  2             ...
  tok 3:    1  2  1  1  2  [89] 1  2  1  1            row 5:  0.2 -0.1  0.1 -0.2  <-- 与 X 的异常列 j=5 相乘!
                           ▲
            固定异常通道 (Outlier Channel)
            幅值比正常通道大 50×~100×，贯穿所有 Token！
```

### 5.2 为什么传统 INT8 量化会崩溃，且 Per-Channel 激活量化无法直接上 Tensor Core？

1. **Per-Tensor / Per-Token 激活量化的精度灾难**：
   采用对称 INT8 量化时，量化步长由该行/张量最大值决定：$\Delta_X = \frac{\max |X|}{127}$。一旦第 5 列出现 $|X_{t,5}| = 92$，则 $\Delta_X \approx 0.72$；于是其余 99% 幅值在 $[-2, 2]$ 内的正常通道全部被粗暴舍入到 $\{-2, -1, 0, 1, 2\}$ 仅 **2–3 个比特的有效动态范围**，导致模型困惑度（PPL）彻底崩溃！
2. **为什么不能直接给激活做 Per-Channel（按列）量化？**
   考察矩阵乘法 $Y_{i, o} = \sum_{k=1}^{C_{\text{in}}} X_{i, k} W_{k, o}$。硬件 INT8 Tensor Core 要求先用整数乘加累加，最后再乘一个标量反量化系数。若对 $X$ 按列（$k$ 维）赋予不同缩放因子 $s_k^X$：
   $$Y_{i, o} = \sum_{k=1}^{C_{\text{in}}} \left(s_k^X \hat{X}_{i, k}\right)\left(s_o^W \hat{W}_{k, o}\right) = s_o^W \sum_{k=1}^{C_{\text{in}}} \mathbf{s_k^X} \cdot \hat{X}_{i, k} \hat{W}_{k, o}$$
   由于 $s_k^X$ 依赖于**归约求和下标 $k$**，它**无法提取到求和号 $\sum_k$ 之外**！这意味着每做一次乘加都必须切回浮点乘以 $s_k^X$，彻底丧失 INT8 Tensor Core 的吞吐优势！

### 5.3 数学等价迁移：SmoothQuant 与 AWQ 的共同出发点

只要在 $X$ 和 $W$ 之间插入一对互逆的对角缩放矩阵 $\text{diag}(s)^{-1}\text{diag}(s) = I$，即可在**不改变任何数学输出**的前提下，把激活的列缩放 $s_k$ 离线吸收进权重矩阵 $W$（或前一层的 LayerNorm 参数 $\gamma$）：

$$
Y = X W = \underbrace{\left(X \cdot \text{diag}(s)^{-1}\right)}_{\hat{X}\ (\text{激活异常峰值被压平})} \cdot \underbrace{\left(\text{diag}(s) \cdot W\right)}_{\hat{W}\ (\text{权重平滑，足以吸收缩放})}
$$

- **SmoothQuant（W8A8）**：取 $s_j = \max(|X_{:,j}|)^\alpha / \max(|W_{j,:}|)^{1-\alpha}$（典型 $\alpha=0.5$），将量化难度从极难量化的激活平摊到极易量化的权重，使 $\hat{X}$ 可直接用 **Per-Token INT8 Tensor Core** 无损加速！
- **AWQ（W4A16）**：发现在仅权重量化下，与激活异常通道对齐的那 **1% 权重通道** 决定了几乎全部量化误差；通过放大该 1% 显著权重通道 $s_j > 1$（同时等价缩小激活 $s_j^{-1}$）可大幅降低显著权重的相对舍入误差（详见第 13 讲精学指南）。

---

## 六、缩放定律、多模态 VLM 与 MoE 系统权衡

### 6.1 Chinchilla 训练最优 vs. 推理部署最优（TCO 视角）

在 Chinchilla 定律（Hoffmann et al., 2022）中，密集 Transformer 的训练计算量近似为 $C_{\text{train}} \approx 6 N D_{\text{train}}$（前向 $2 N$ + 反向对激活和权重求导 $4 N$），固定 $C_{\text{train}}$ 时精度最优的比例约为 $D_{\text{train}} \approx 20 N$（例如 7B 模型配 140B tokens）。

但在真实生产环境中，一个模型训练一次会被在线推理数十亿甚至数万亿次。全生命周期总算力为：

$$
C_{\text{total}} = \underbrace{6 N D_{\text{train}}}_{\text{一次性训练成本}} + \underbrace{2 N D_{\text{infer}}}_{\text{长期推理服务成本}}
$$

当 $D_{\text{infer}} \gg D_{\text{train}}$ 时，第二项完全主导总拥有成本（TCO）。因此，**缩小参数量 $N$、将训练数据 $D_{\text{train}}$ 推至 Chinchilla 最优点的 $10\times\text{–}100\times$**（如 Llama-2-7B 训练 2T tokens、Llama-3-8B 训练 15.6T tokens），能以极小的单次推理延迟与显存换取媲美更大模型的精度。

### 6.2 多模态 VLM 的系统开销权衡（Flamingo vs. PaLM-E / VILA）

![Lecture 12 Slide 82：VILA 视觉语言模型架构（冻结 ViT + 可训练投影器 + 视觉与文本 Token 拼接送入 LLM）与自动驾驶复杂场景推理](/assets/images/lec12_s82.png)

| 架构范式 | 代表模型 | 视觉融合机制 | 系统与推理效率特征 |
| :--- | :--- | :--- | :--- |
| **交叉注意力注入** | **Flamingo** | 冻结 LLM + Perceiver Resampler 将变长视觉图压缩为固定少数 tokens（如 27 $\to$ 5）+ 零初始化 $\tanh$ 门控交叉注意力 | **视觉 Token 数固定极短**，不挤占文本上下文与自注意力 KV Cache；但新增交叉注意力层改变了标准 LLM 推理图结构 |
| **视觉 Token 直接输入** | **PaLM-E / RT-2 / VILA** | ViT 提特征 $\to$ 投影器对齐到词嵌入维度 $\to$ 作为前缀 Token 与文本拼接送入统一 Decoder-only LLM | **架构极其统一**，直接复用所有现有 LLM 推理引擎、FlashAttention 与多模态图文交错能力；主要瓶颈在于高分辨率图像/多帧视频产生海量视觉 Token（例如单图 576+ tokens），急剧推高 Prefill 延迟与 KV Cache 占用，催生了 Token Pruning/Merging 优化 |

### 6.3 混合专家（MoE）的系统双刃剑

- **Prefill / 大吞吐优势**：假设 8 选 2（Top-2）MoE，总参数量扩大 $4\times\text{–}8\times$，但每个 token 仅激活 2 个专家，单 token FLOPs 与稠密小模型持平，模型知识容量与困惑度显著提升。
- **容量因子 $C$ 的系统权衡**：$\text{Capacity} = \frac{T}{E} \cdot C$。硬件执行偏好固定静态张量形状（避免动态内存分配）：$C$ 过小（如 $C=1.0$）会因路由负载不均引发 **Token Dropping** 损失精度；$C$ 过大（如 $C=1.5\text{–}2.0$）则导致大量空槽 **Zero-Padding 浪费算力与显存**。训练期通常需配合辅助负载均衡损失（Auxiliary Load-Balancing Loss）。
- **Decode 阶段的显存带宽悖论**：在单并发（$B=1$）Decode 时，每个 token 只读 2 个专家的权重，确实比稠密大模型更快；但一旦并发度 $B$ 增大（例如 $B=32$），32 个 token 路由后几乎会**击中全部 $E$ 个专家**，导致系统必须从 HBM 读出所有专家权重，同时跨卡部署（Expert Parallelism）引入额外的 **All-to-All 集合通信开销**。

---

## 七、深度推导与工程自测

{% details 深度自测 1：计算 Llama-3-70B（GQA）在 128K 长上下文下的 KV Cache 显存与 H100 推理瓶颈 %}
**题目**：Llama-3-70B 采用 80 层（$L=80$）、64 个 Query 头（$H_q=64$）、8 个 KV 头（$H_{kv}=8$）、头维度 $d_h=128$。假设在单张 80 GB H100（HBM 带宽 $3.35\text{ TB/s}$）上尝试推理单条长度为 $S = 128\text{K} = 131{,}072$ 的 FP16 序列（$B=1$）：
1. 仅 KV Cache 本身占用多少 GB 显存？如果退回到标准 MHA（$H_{kv}=64$）会占用多少 GB？
2. 忽略模型权重读取时间，仅读取该 128K KV Cache 在 H100 上的单步 Decode 延迟地板是多少毫秒？
3. 如果将 KV Cache 量化为 INT4（每元素 0.5 Byte），显存占用与单步读取延迟分别变为多少？

**解答**：
1. **FP16 KV Cache 显存（GQA, $H_{kv}=8$）**：
   - 每 Token KV 大小：$2 \times 80 \times 8 \times 128 \times 2\text{ B} = 327{,}680\text{ B} = 320\text{ KB}$。
   - 128K 上下文总大小：$320\text{ KB} \times 131{,}072 = 41{,}943{,}040\text{ KB} = \mathbf{40.0\text{ GB}}$。
   - 若为 **MHA（$H_{kv}=64$）**：放大 $8\times$，高达 **320.0 GB**（仅 KV Cache 就需要 4 张 80 GB H100！）。
2. **H100 单步读取延迟地板（FP16 GQA）**：
   $$t_{\text{KV, read}} = \frac{40.0\text{ GB}}{3.35\text{ TB/s}} \approx \mathbf{11.94\text{ ms/token}}$$
   注意这还不包含读取 70B 权重本身的耗时（W4A16 权重约 35 GB，读取另需 ~10.4 ms，合计单步 >22 ms）。
3. **INT4 KV Cache 量化收益**：
   - 显存降至 $40.0 / 4 = \mathbf{10.0\text{ GB}}$；
   - 单步 KV 读取延迟地板降至 $11.94 / 4 \approx \mathbf{2.99\text{ ms/token}}$。
{% enddetails %}

{% details 深度自测 2：为什么 Decode 阶段权重量化（W4A16）提速显著，而 Prefill 阶段 W4A16 反而可能变慢？ %}
**题目**：在 NVIDIA H100 GPU 上运行 7B 模型推理，相比纯 FP16（W16A16），采用仅权重量化 **W4A16**（权重存 INT4，加载至寄存器后反量化为 FP16 与 FP16 激活做矩阵乘）：
1. 在 $B=1$ 的 **Decode** 阶段，理论加速比接近多少？为什么？
2. 在 $S=2048$ 的 **Prefill** 阶段，W4A16 为何往往没有加速，甚至略慢于 FP16？什么量化方案才能加速 Prefill？

**解答**：
1. **Decode 阶段（$B=1$）**：线性层算术强度 $I_{\text{FP16}} \approx 1\text{ FLOP/Byte} \ll 295$，完全受限于 HBM 权重读取时间。W4A16 将权重字节数压缩为 $1/4$，只要反量化（INT4 $\to$ FP16）指令被掩藏在访存延迟之后，理论加速比接近 **$3\times\text{–}4\times$**（实际工程如 AWQ/Marlin 内核通常可达 $3.2\times\text{–}3.6\times$）。
2. **Prefill 阶段（$S=2048$）**：线性层算术强度 $I \approx 1024 \gg 295$，完全处于 **Compute-Bound**。W4A16 在计算核心上**仍然使用 FP16 Tensor Core**，不仅没有提升峰值算力，反而在寄存器内额外引入了 INT4 $\to$ FP16 的解包与反量化指令开销（占用 CUDA Core 发射周期），因此性能可能持平甚至略慢于原生 FP16。
3. **如何加速 Prefill？** 必须同时量化权重和激活（如 **W8A8 INT8 / FP8**，配合 SmoothQuant 解决激活异常值），从而切换到算力翻倍的 **INT8 / FP8 Tensor Core**（H100 FP8 稠密算力达 1979 TFLOPS，为 FP16 的 $2\times$）。
{% enddetails %}

{% details 深度自测 3：验证 MLA 矩阵吸收与解耦 RoPE 的必要性 %}
**题目**：设 MLA 中单头维度 $d_h = 128$，头数 $H = 128$，低秩压缩维度 $d_c = 512$，解耦 RoPE 维度 $d_h^R = 64$。
1. 请从矩阵乘法结合律角度说明：若不使用解耦 RoPE，直接对上投影后的 $k_j = W^{UK} c_j^{KV}$ 施加 RoPE，为什么无法在 Decode 阶段消除 $k_j$ 的显式物化？
2. 对比该配置下 MLA 与 GQA-8（$H_{kv}=8$）的每层每 Token KV Cache 大小，并指出 MLA 矩阵吸收会略微增加哪一部分的计算量。

**解答**：
1. **RoPE 破坏结合律吸收的数学原因**：
   若直接旋转，则第 $t$ 步 Query 与第 $j$ 步 Key 的内积为：
   $$(R_t q_t)^T (R_j W^{UK} c_j^{KV}) = q_t^T \left(R_t^T R_j\right) W^{UK} c_j^{KV} = q_t^T R_{j-t} W^{UK} c_j^{KV}$$
   矩阵 $R_{j-t}$ 依赖于**每一个历史位置 $j$**，且通常与投影矩阵 $W^{UK}$ **不满足乘法交换律**（$R_{j-t} W^{UK} \neq W^{UK} R_{j-t}$）。因此我们无法预先把 $W^{UK}$ 乘到 $q_t$ 侧生成统一的 $\tilde{q}_t$，必须针对每个历史位置 $j$ 重新恢复 $k_j$ 再做旋转，吸收失效。解耦 RoPE 将无位置语义通道与极窄的旋转位置通道分离，完美恢复了无位置分支的矩阵吸收能力。
2. **显存对比与算力代偿**：
   - **GQA-8**：$2 \times 8 \times 128 = 2048$ 标量/token/层；
   - **MLA**：$d_c + d_h^R = 512 + 64 = \mathbf{576}$ 标量/token/层，比 GQA-8 还节省 **$3.56\times$**！
   - **代偿点**：在矩阵吸收模式下，每个头的有效查询向量维度从 $d_h = 128$ 变为 $d_c = 512$（与 $c_j^{KV} \in \mathbb{R}^{512}$ 做点积），单步 Attention 点积 FLOPs 比标准 MHA 增加了 $d_c / d_h = 4\times$；但由于 Decode 阶段极度 Memory-Bound，多出来的算力几乎全部被冗余的 Tensor Core 空闲算力吸收，端到端延迟反而大幅下降！
{% enddetails %}
