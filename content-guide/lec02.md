第 02 讲表面上是在“复习神经网络基础”，实质上是在为整门 MIT 6.5940 建立**硬件可量化的性能账本（Performance Accounting）**。后续所有核心技术——剪枝、量化、NAS、MCUNet/TinyEngine、FlashAttention、AWQ/SmoothQuant 与分布式并行——本质上都是在优化本讲公式中的某一个具体分子或分母。本精学指南将讲义浓缩的公式完整展开，补充**线性层、标准卷积、深度可分离卷积与多头自注意力（Prefill / Decode）**的参数量、计算量、激活显存与算术强度推导，并基于 **Roofline 模型**彻底拆解“为何理论 FLOPs 减少 $\neq$ 实测延迟降低”。

---

## 1. 知识地图：为什么本讲是高效 AI 的底层坐标系

在系统视角下，任何一个神经网络算子跑在硬件上，只有三个硬约束：**算力上限（Compute Roof）**、**访存带宽与容量（Memory Bandwidth & Capacity）**以及**数据搬运能耗（Data Movement Energy）**。本讲的全部指标恰好精确对应这三大硬件墙，并直接索引到后续每一讲的优化武器库：

| 效率维度 | 本讲核心指标 | 决定的硬件瓶颈 | 后续课程对应的核心解法 |
| :--- | :--- | :--- | :--- |
| **静态存储** | `#Parameters`、Model Size | 片外 Flash/HBM 容量、权重读取带宽 | 剪枝（L03–04）、权重量化 AWQ/INT4（L05–06, L13） |
| **动态显存** | Total / Peak `#Activations`、KV Cache | MCU SRAM 峰值上限（256 KB）、训练 OOM、长上下文 Decode 带宽 | MCUNet Patch 推理（L10）、TinyEngine 内存规划（L11）、KV 压缩（L15） |
| **算术吞吐** | MACs、FLOPs / OPs | Tensor Core / MAC 阵列计算时间 $T_{\text{comp}}$ | 结构化剪枝（L04）、深度可分离卷积/NAS（L07–09）、线性注意力（L16, L18） |
| **端到端性能** | Latency、Throughput、Energy | $\max(T_{\text{comp}}, T_{\text{mem}})$ 与 DRAM 访存次数 | 算子融合（L11）、SmoothQuant/QServe（L13）、3D 并行通信重叠（L19–20） |

<div class="callout" markdown="1">
**核心工程认知**：衡量模型“大不大”至少要看三把尺子——**参数量（看静态权重体积）**、**激活量（看运行时峰值/训练缓存内存）**、**MACs/FLOPs（看算术工作量）**。这三者在不同层上往往呈现极端反差：在 AlexNet 中，卷积层占了 **91.9% 的计算量**却只占 **3.8% 的参数量**；全连接层占了 **96.2% 的参数量**却只占 **8.1% 的计算量**。盲目压缩单一指标往往南辕北辙。
</div>

---

## 2. 空间几何与感受野递推：步幅卷积的精确数学

讲义 Slides 30–33 给出了卷积输出尺寸与感受野的基础结论，但在设计多阶段视觉骨干网络（如 ResNet / MobileNet / ViT Patchify）时，我们需要掌握**任意步幅组合下的通用感受野递推公式**。

### 2.1 输出空间尺寸公式（含下取整边界）

给定输入高 $h_i$、卷积核高 $k_h$、单侧填充 $p$、步幅 $s$（若含膨胀率 dilation $d$，等效核宽 $k_h^{\text{eff}} = d(k_h - 1) + 1$），输出高度精确为：

$$h_o = \left\lfloor \frac{h_i + 2p - d(k_h - 1) - 1}{s} \right\rfloor + 1$$

当无膨胀（$d = 1$）时退化为讲义给出的标准形式 $h_o = \left\lfloor \frac{h_i + 2p - k_h}{s} \right\rfloor + 1$。注意向下取整符号 $\lfloor \cdot \rfloor$ 在奇数分辨率下采样时至关重要（例如 AlexNet Conv1：$\lfloor(224 + 4 - 11)/4\rfloor + 1 = \lfloor 217/4 \rfloor + 1 = 54 + 1 = 55$）。

### 2.2 跨步幅多层感受野通用递推

记第 $\ell$ 层（$\ell = 1, 2, \dots, L$）卷积核大小为 $k_\ell$、步幅为 $s_\ell$。定义第 $\ell$ 层输出特征图上**相邻两个像素在原始输入图像上对应的中心间距（累计步幅 / Jump）**为 $J_\ell$，初始输入层 $J_0 = 1$、$R_0 = 1$：

$$J_\ell = J_{\ell-1} \cdot s_\ell = \prod_{i=1}^{\ell} s_i$$

$$R_\ell = R_{\ell-1} + (k_\ell - 1) \cdot J_{\ell-1} = 1 + \sum_{\ell=1}^{L} (k_\ell - 1) \prod_{i=1}^{\ell-1} s_i$$

**代入验证 Slide 33 的对比图**：
- **情况 A（$s=1$，$k=3$）**：每层 $J_{\ell-1} = 1$，故 $R_L = 1 + 2L$。$L=2 \implies R_2 = 5$；$L=3 \implies R_3 = 7$。
- **情况 B（$s=2$，$k=3$）**：
  - 第 1 层（$J_0 = 1$）：$R_1 = 1 + (3-1)\times 1 = 3$，$J_1 = 2$；
  - 第 2 层（$J_1 = 2$）：$R_2 = 3 + (3-1)\times 2 = 7$，$J_2 = 4$；
  - 第 3 层（$J_2 = 4$）：$R_3 = 7 + (3-1)\times 4 = 15$（呈指数级增长！）。

![讲义第 33 页：步幅卷积（Strided Convolution）对比示意——$s=2$ 仅需 $L=2$ 层即可获得与 $s=1$ 需 $L=3$ 层相同的 $7\times 7$ 感受野，同时将空间分辨率与后续层计算量成倍缩减](/assets/images/lec02_s33.png)

---

## 3. 四大核心算子复杂度与显存全推导

为统一后续 Roofline 分析，记：
- $b_w$：每个权重参数占用的字节数（FP32 $= 4$，FP16/BF16 $= 2$，INT8 $= 1$，INT4 $= 0.5$）；
- $b_a$：每个激活值占用的字节数；
- $1\text{ MAC} = 2\text{ FLOPs}$（一次乘法 + 一次加法，通常忽略占比极小的偏置加法）。

![讲义第 58 页：参数量（#Parameters）公式对照与卷积权重张量维度结构](/assets/images/lec02_s58.png)

![讲义第 74 页：乘加操作数（MACs，batch size $n=1$）公式对照与空间滑动计算示意](/assets/images/lec02_s74.png)

### 3.1 全连接层 / 线性层（Linear Layer）

给定输入 $X \in \mathbb{R}^{n \times c_i}$、权重 $W \in \mathbb{R}^{c_o \times c_i}$、偏置 $b \in \mathbb{R}^{c_o}$、输出 $Y = X W^T + b \in \mathbb{R}^{n \times c_o}$：

1. **参数量（`#Params`）**：
   $$P_{\text{Linear}} = c_o c_i \quad (\text{含偏置为 } c_o c_i + c_o)$$
2. **计算量（`#MACs` 与 `#FLOPs`）**：输出矩阵共有 $n \cdot c_o$ 个元素，每个元素由长度为 $c_i$ 的点积算出：
   $$\text{MACs}_{\text{Linear}} = n \cdot c_o \cdot c_i, \qquad \text{FLOPs}_{\text{Linear}} = 2 n c_o c_i$$
3. **激活显存**：
   - 推理单层峰值激活（输入与输出同时驻留）：$M_{\text{act, inf}} = n (c_i + c_o) \cdot b_a$；
   - 训练反向传播缓存：计算 $\nabla_W L = (\nabla_Y L)^T X$ 必须保存前向输入 $X$，占 $n c_i \cdot b_a$ 字节。
4. **访存字节数与算术强度（Arithmetic Intensity, AI）**：
   在理想缓存命中（权重只读一次、输入只读一次、输出只写一次）下，总搬运字节数为 $Q = c_o c_i b_w + n(c_i + c_o) b_a$，因此：
   $$\text{AI}_{\text{Linear}}(n) = \frac{2 n c_o c_i}{c_o c_i b_w + n(c_i + c_o) b_a} = \frac{2}{\dfrac{b_w}{n} + b_a\!\left(\dfrac{1}{c_i} + \dfrac{1}{c_o}\right)}$$

<div class="callout" markdown="1">
**关键洞察——Batch Size $n$ 决定 Linear 层的硬件属性**：
- 当 $n = 1$（**GEMV**，如自回归 LLM Decode 单请求推理或 AlexNet BS=1 全连接层）：权重毫无复用，$b_w / n$ 主导分母，故 $\text{AI} \approx \frac{2}{b_w}$。在 FP16（$b_w = 2$）下，**$\text{AI} \approx 1\text{ FLOP/Byte}$**，硬件算力利用率甚至不到 1%！这就是为何权重量化到 INT4（$b_w = 0.5$）能直接把 Decode 吞吐量拉高近 $4\times$。
- 当 $n \gg 1$（**GEMM**，如大 Batch 训练或 LLM Prefill）：权重被 $n$ 个样本复用，$b_w/n \to 0$，$\text{AI} \to \frac{2 c_i c_o}{b_a(c_i + c_o)}$。例如 $c_i = c_o = 4096$、FP16 下，极限 $\text{AI}$ 可达 **$2048\text{ FLOP/Byte}$**，轻松跨入算力受限区！
</div>

### 3.2 标准二维卷积（Standard Conv2d）

输入 $X \in \mathbb{R}^{n \times c_i \times h_i \times w_i}$，权重 $W \in \mathbb{R}^{c_o \times c_i \times k_h \times k_w}$，输出 $Y \in \mathbb{R}^{n \times c_o \times h_o \times w_o}$：

1. **参数量**：$P_{\text{Conv}} = c_o c_i k_h k_w$（与空间分辨率 $h, w$ 无关，归功于权重共享）。
2. **计算量**：输出共有 $n c_o h_o w_o$ 个像素，每个像素需对 $(c_i, k_h, k_w)$ 感受野做内积：
   $$\text{MACs}_{\text{Conv}} = n \cdot c_o \cdot c_i \cdot k_h \cdot k_w \cdot h_o \cdot w_o, \qquad \text{FLOPs}_{\text{Conv}} = 2 n c_o c_i k_h k_w h_o w_o$$
3. **激活显存**：
   - 推理单层峰值激活：$M_{\text{act, inf}} = n (c_i h_i w_i + c_o h_o w_o) \cdot b_a$；
   - **工程隐藏开销（Im2col 缓冲区）**：若底层采用传统的显式 `im2col + GEMM` 实现，会将输入展开为 $(n h_o w_o,\; c_i k_h k_w)$ 矩阵，额外消耗 $k_h k_w \times$ 的临时显存（$3\times 3$ 卷积即膨胀 **$9\times$**），这也是 TinyEngine（L11）与 cuDNN Implicit GEMM 极力消除显式 `im2col` 的直接原因。
4. **算术强度**：
   $$\text{AI}_{\text{Conv}} = \frac{2 n c_o c_i k_h k_w h_o w_o}{b_w (c_o c_i k_h k_w) + b_a n (c_i h_i w_i + c_o h_o w_o)} = \frac{2}{\dfrac{b_w}{n h_o w_o} + b_a\!\left(\dfrac{h_i w_i}{c_o k_h k_w h_o w_o} + \dfrac{1}{c_i k_h k_w}\right)}$$
   对比 Linear 层可见：即便 $n = 1$，卷积核权重天然在空间上复用 **$h_o w_o$ 次**（等效于虚拟批大小 $n_{\text{eff}} = n h_o w_o$），因此卷积层的算术强度通常远高于 $n=1$ 的全连接层！

### 3.3 分组卷积与深度可分离卷积（Grouped & Depthwise Separable Conv）

将标准卷积分解为两步（MobileNet / Xception 核心构件）：
1. **深度卷积（Depthwise Conv，$g = c_i$）**：仅做空间滤波，通道间不交互；
2. **逐点卷积（Pointwise Conv，$1\times 1$ Conv）**：仅做跨通道线性组合，无空间感受野扩展。

| 指标 | 标准卷积（$k_h\times k_w$） | 分组卷积（$g$ 组） | 深度卷积（DW-Conv） | 深度可分离卷积（DW + $1\times 1$ PW） |
| :--- | :--- | :--- | :--- | :--- |
| **参数量** | $c_o c_i k_h k_w$ | $\dfrac{c_o c_i k_h k_w}{g}$ | $c_i k_h k_w$ | $c_i k_h k_w + c_i c_o$ |
| **MACs（$n=1$）** | $c_o c_i k_h k_w h_o w_o$ | $\dfrac{c_o c_i k_h k_w h_o w_o}{g}$ | $c_i k_h k_w h_o w_o$ | $c_i h_o w_o (k_h k_w + c_o)$ |
| **相对标准卷积缩减比** | $1$ | $\dfrac{1}{g}$ | $\dfrac{1}{c_o}$ | $\dfrac{1}{c_o} + \dfrac{1}{k_h k_w}$ |

以常见的 $3\times 3$ 卷积且 $c_o \gg 9$ 为例，深度可分离卷积的理论参数量与 MACs 缩减比为：

$$\frac{\text{MACs}_{\text{DSC}}}{\text{MACs}_{\text{Std}}} = \frac{1}{c_o} + \frac{1}{9} \approx \frac{1}{8} \sim \frac{1}{9}$$

#### 深度可分离卷积的两大硬件陷阱

1. **陷阱一：DW-Conv 的算术强度天花板塌缩**
   对单层 DW-Conv（$c_i = c_o = c$，步幅 $s=1$，$h_i w_i \approx h_o w_o$），其算术强度存在与通道数 $c$ 和批大小 $n$ 无关的**硬上界**：
   $$\text{AI}_{\text{DW}} = \frac{2 n c k_h k_w h_o w_o}{b_w (c k_h k_w) + b_a n c (h_i w_i + h_o w_o)} < \frac{2 k_h k_w}{b_a \cdot (1 + h_i w_i / h_o w_o)} \approx \frac{k_h k_w}{b_a}$$
   当 $k_h = k_w = 3$、FP16（$b_a = 2$）时，**即使 $n \to \infty$、$c \to \infty$，DW-Conv 的算术强度也永远不超过 $4.5\text{ FLOP/Byte}$！** 这远低于现代 GPU 数百 FLOP/Byte 的算力拐点，导致 DW-Conv 在 GPU 上极易成为纯带宽瓶颈。
2. **陷阱二：倒残差块（Inverted Residual）的峰值激活爆炸**
   MobileNetV2（Slide 44）为弥补 DW-Conv 表达能力，先用 $1\times 1$ 卷积将通道数膨胀 $t = 6\times$（$N \to 6N$），再做 $3\times 3$ DW-Conv。这导致早期高分辨率层（如 $112\times 112$ 或 $56\times 56$）的中间激活图暴涨 $6\times$：
   - 举例：当输入 $112\times 112 \times 32$ 经首层或 $56\times 56 \times 24$ 经 $6\times$ 扩张为 $56\times 56 \times 144$ 时，单这一层 DW-Conv 的输入 + 输出激活就占 $2 \times 144 \times 56 \times 56 = 903\text{ KB}$（INT8）；在讲义 Slide 67 实测的完整 MobileNetV2 中，早期块峰值内存飙升至 **$1372\text{ KB}$**，超过典型 MCU **256 KB SRAM** 的 $5\times$ 以上！这也是 MCUNet（L10）提出 Patch-by-Patch 推理与 TinyEngine（L11）提出 In-place Depthwise Conv 的根本动因。

### 3.4 多头自注意力（Multi-Head Self-Attention）与 Transformer 块

讲义 Slide 39 展示了 Transformer 架构与缩放点积注意力公式 $\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$。在现代 LLM（如 Llama / GPT 系列）中，必须严格区分 **Prefill（预填充，长度 $L$ 并行处理）** 与 **Decode（自回归解码，每步生成 1 个 token，历史上下文长度 $S$）** 两个截然不同的计算形态。

![讲义第 39 页：Transformer 架构与多头缩放点积注意力数据流（Vaswani et al., NeurIPS 2017）](/assets/images/lec02_s39.png)

设定模型维度 $d = h \cdot d_h$（$h$ 为 Query 头数，$d_h$ 为单头维度；若采用 GQA 则 KV 头数为 $h_{\text{kv}}$，令分组倍数 $r = h / h_{\text{kv}}$），批大小为 $B$，FFN 中间维度 $d_{\text{ff}}$（标准 MLP 取 $4d$，SwiGLU 三矩阵取 $\approx \frac{8}{3}d$，两者参数与计算量均为 $8 d^2$ 量级）。

#### 单层 Transformer 参数量

- **注意力线性投影**（$W_Q, W_K, W_V, W_O$）：
  $$P_{\text{Attn}} = 2 d^2 + 2 d \cdot (h_{\text{kv}} d_h) = 2 d^2\!\left(1 + \frac{1}{r}\right) \xrightarrow{\text{MHA }(r=1)} 4 d^2$$
- **前馈网络（FFN）**：$P_{\text{FFN}} = 2 d d_{\text{ff}}$（标准）或 $3 d d_{\text{ff}}$（SwiGLU），常规配置下 $P_{\text{FFN}} \approx 8 d^2$。
- **单层总参数量**（MHA 标准配置）：$P_{\text{layer}} \approx 12 d^2$（这也是估算 LLM 总参数 $P_{\text{total}} \approx 12 N_{\text{layers}} d^2$ 的经典经验式）。

#### Prefill 阶段（并行处理长度 $L$ 的输入序列）

| 子算子 | 矩阵乘法维度（按单样本展开） | MACs（批大小 $B$） | FLOPs（批大小 $B$） | 复杂度主项 |
| :--- | :--- | :--- | :--- | :--- |
| $Q, K, V$ 线性投影（MHA） | $(L, d) \times (d, 3d)$ | $3 B L d^2$ | $6 B L d^2$ | $O(B L d^2)$ |
| 相关性打分 $S = QK^T$ | $h$ 头并行：$(L, d_h) \times (d_h, L)$ | $B L^2 d$ | $2 B L^2 d$ | $O(B L^2 d)$ |
| Softmax（逐行） | $(h, L, L)$ | —（非线性） | $\approx 5 B h L^2$ | $O(B h L^2)$ |
| 权重聚合 $O_{\text{attn}} = PV$ | $h$ 头并行：$(L, L) \times (L, d_h)$ | $B L^2 d$ | $2 B L^2 d$ | $O(B L^2 d)$ |
| 输出投影 $W_O$ | $(L, d) \times (d, d)$ | $B L d^2$ | $2 B L d^2$ | $O(B L d^2)$ |
| FFN（$d_{\text{ff}}=4d$） | $(L, d)\times(d, 4d) + (L, 4d)\times(4d, d)$ | $8 B L d^2$ | $16 B L d^2$ | $O(B L d^2)$ |
| **单层 Prefill 合计** | — | **$12 B L d^2 + 2 B L^2 d$** | **$24 B L d^2 + 4 B L^2 d$** | **短序列线性、长序列二次** |

- **交叉临界长度**：令二次项 $4 B L^2 d$ 等于线性项 $24 B L d^2$，得 $L^* = 6d$。对 $d = 4096$ 的 8B 模型，当上下文长度超过 $L \approx 24\text{K}$ 时，注意力二次计算开始反超线性投影！
- **注意力激活显存爆炸（为何必须使用 FlashAttention）**：标准实现需在 HBM 中显式物化 $S$ 和 $P$ 两个 $(B, h, L, L)$ 张量，单层仅 $P$ 矩阵在 $B=1, h=32, L=32768$、FP16 下就高达 $32 \times 32768^2 \times 2\text{ B} = 68.7\text{ GB}$！而 FlashAttention 通过片上 SRAM 分块计算，将注意力显存从 $O(B h L^2)$ 降至 $O(B L d)$。

#### Decode 阶段（生成 1 个新 Token，读取长度 $S$ 的 KV Cache）

1. **KV Cache 显存占用（全模型 $N_{\text{layers}}$ 层）**：
   $$M_{\text{KV}} = 2 \cdot N_{\text{layers}} \cdot B \cdot S \cdot h_{\text{kv}} d_h \cdot b_{\text{kv}}$$
2. **单步计算量**：
   - 全部线性层（$Q,K,V,O$ + FFN）：等价于 $n = B$ 的 GEMM，约 $24 B d^2$ FLOPs（MHA），权重搬运 $12 d^2 b_w$ 字节 $\implies \text{AI}_{\text{linear-decode}} \approx \frac{2B}{b_w}$。
   - 注意力核（$q K^T$ 与 $p V$）：总计算量 $4 B S d = 4 B S (h d_h)$ FLOPs，需从 HBM 读取整份 KV Cache 共 $2 B S (h_{\text{kv}} d_h) b_{\text{kv}}$ 字节，故：
     $$\text{AI}_{\text{attn-decode}} = \frac{4 B S (h d_h)}{2 B S (h_{\text{kv}} d_h) b_{\text{kv}}} = \frac{2}{b_{\text{kv}}} \cdot \frac{h}{h_{\text{kv}}} = \frac{2r}{b_{\text{kv}}}$$

<div class="callout" markdown="1">
**极致洞察——为什么 Decode 注意力靠增大 Batch Size 也救不了**：
在线性层中，$\text{AI}_{\text{linear-decode}} \propto B$，增大 Batch Size 可以把线性层推向算力受限区；但在 Decode 注意力公式中，**分子和分母的 $B$ 和 $S$ 完全约掉了！** 因为不同并发请求拥有各自独立的 KV Cache，无法共享。对标准 MHA（$r=1$）+ FP16（$b_{\text{kv}}=2$），**无论 Batch Size 多大，$\text{AI}_{\text{attn-decode}} \equiv 1\text{ FLOP/Byte}$**！唯有通过 **GQA/MQA 提高 $r$**、**KV 量化降低 $b_{\text{kv}}$** 或 **稀疏注意力减少有效 $S$**（见 L12/L13/L15）才能突破这一带宽死结。
</div>

---

## 4. Roofline 模型：为何“理论 FLOPs 更少 $\neq$ 实测延迟更低”

### 4.1 从 Slide 51 延迟分解到 Roofline 方程

讲义 Slide 51 给出了计算与数据搬运流水重叠下的一阶延迟模型：

$$\text{Latency} \approx \max\!\left(T_{\text{comp}},\; T_{\text{mem}}\right) = \max\!\left(\frac{F}{P_{\text{peak}}},\; \frac{Q}{B_{\text{mem}}}\right)$$

其中 $F$ 为算子总浮点运算数（FLOPs），$Q$ 为最小必须搬运的总字节数（权重 + 输入激活 + 输出激活），$P_{\text{peak}}$ 为处理器峰值算力（FLOP/s），$B_{\text{mem}}$ 为显存峰值带宽（Byte/s）。

将算子可达到的实际算力定义为 $P_{\text{attain}} = \frac{F}{\text{Latency}}$，代入上式两边取倒数即可推导出著名的 **Roofline 性能上限方程**：

$$P_{\text{attain}} = \frac{F}{\max\!\left(\frac{F}{P_{\text{peak}}},\; \frac{Q}{B_{\text{mem}}}\right)} = \min\!\left(P_{\text{peak}},\; \underbrace{\frac{F}{Q}}_{\text{AI}} \cdot B_{\text{mem}}\right)$$

两条直线的交点称为该硬件平台的**算力-带宽拐点（Ridge Point）**：

$$\text{AI}^* = \frac{P_{\text{peak}}}{B_{\text{mem}}} \quad [\text{FLOP / Byte}]$$

- **当 $\text{AI} < \text{AI}^*$（Memory-Bound，访存受限区）**：实测延迟几乎完全由 $Q / B_{\text{mem}}$ 决定，**减少 FLOPs 但不减少访存字节数几乎不会带来任何加速**！
- **当 $\text{AI} \ge \text{AI}^*$（Compute-Bound，算力受限区）**：实测延迟由 $F / P_{\text{peak}}$ 决定，减少 FLOPs 才能近线性转化为延迟下降。

```text
可达算力 P_attain (log scale, TFLOPS)
  ^
  |                                      Compute-Bound (算力天花板)
  |                         +----------------------------------------- P_peak
  |                        /|   [Conv2d]  [Linear BS=256 / Prefill]
  |                       / |
  |   Memory-Bound       /  |
  |   斜率 = B_mem      /   |
  |                    /    |
  |     [DW-Conv]     /     |
  |        *         /      |
  |  [Linear BS=1]  /       |
  |  [Decode Attn] /        |
  |     *         /         |
  +--------------/----------+-----------------------------------------> 算术强度 AI (log scale, FLOP/Byte)
                0          AI* = P_peak / B_mem
                          (H100 FP16 Tensor Core 约 295 FLOP/Byte)
```

### 4.2 跨硬件平台的拐点对比与能耗耦合

不同档次硬件的算力与带宽配比迥异，直接决定了同一算子在不同设备上的瓶颈归属：

| 代表硬件平台 | 典型峰值算力 $P_{\text{peak}}$ | 峰值访存带宽 $B_{\text{mem}}$ | 拐点 $\text{AI}^* = P_{\text{peak}}/B_{\text{mem}}$ | 工程启示 |
| :--- | :--- | :--- | ---: | :--- |
| **NVIDIA H100 SXM**（FP16 Dense TC） | $989\text{ TFLOPS}$ | $3.35\text{ TB/s}$（HBM3） | **$\sim 295\text{ FLOP/B}$** | 算力极强，所有低 AI 算子（GEMV、DW-Conv、Elementwise）皆严重受限于 HBM |
| **NVIDIA Jetson AGX Orin**（FP16） | $138\text{ TFLOPS}$ | $204.8\text{ GB/s}$（LPDDR5） | **$\sim 674\text{ FLOP/B}$** | 边缘端算力/带宽比更悬殊，极度依赖算子融合与低比特访存压缩 |
| **ARM Cortex-M7 MCU**（INT8, 片上 SRAM） | $\sim 0.4\text{ GOPS}$ | $\sim 1.6\text{ GB/s}$ | **$\sim 0.25\text{ OP/B}$** | 只要激活放得进 256 KB SRAM，几乎处处算力受限；一旦溢出 SRAM 则彻底不可运行 |

同时结合讲义 Slide 53 的 Horowitz 45nm 0.9V 能耗数据：**1 次 32-bit DRAM 访存（$640\text{ pJ}$）$\approx 128\times$ 片上 SRAM 访问（$5\text{ pJ}$）$\approx 200\times$ 整数乘法（$3.1\text{ pJ}$）**。因此，**低算术强度（Memory-Bound）不仅拖慢延迟，更会造成灾难性的能效比崩塌**。

![讲义第 53 页：45nm 0.9V 工艺下算术运算与存储访问的能耗悬殊对比（Horowitz, IEEE ISSCC 2014）——片外 DRAM 访问能耗高达整数乘法的 200 倍，是移动端与数据中心能效优化的头号目标](/assets/images/lec02_s53.png)

### 4.3 导致“低 FLOPs 却更慢”的四大真实硬件成因

在工程实测中（如 Slide 48 上 Jetson AGX Orin 的 SegFormer 638 ms vs EfficientViT 46 ms，或 MobileNetV2 在 GPU 上加速远不如 FLOPs 缩减幅度），FLOPs 与延迟脱钩主要由以下四类硬件机制引起：

1. **算术强度落入访存受限区（Bandwidth Wall）**：
   - 将标准 $3\times 3$ 卷积替换为深度可分离卷积或引入大量 Reshapes、Skip-add、LayerNorm、Softmax 后，虽然 MACs 暴跌，但中间特征图的反复读写使总访存量居高不下；DW-Conv 的 $\text{AI} \le 4.5$ 导致 GPU SM 大量周期空转等待数据。
2. **碎片化核函数启动与非连续访存（Kernel Launch & Memory Coalescing）**：
   - 多分支拓扑（如 Inception / ShuffleNet 通道混洗 / 未融合的 BN+Act+Add）产生大量细粒度 CUDA Kernel，每次启动开销（约 $5\text{–}15\;\mu\text{s}$）及跨步非合并访存（Uncoalesced Access）浪费大量显存事务带宽。
3. **硬件张量核心利用率不足（Tensor Core Under-Utilization）**：
   - 现代 GPU Tensor Core 要求矩阵分块维度（$M, N, K$）为 8/16/32 的整数倍才能打满 MMA 指令吞吐；分组数过大、通道数过窄或序列过短都会造成大量零填充与 Warp 闲置。
4. **片上缓存溢出至片外 DRAM（SRAM/L2 Spill）**：
   - 如 MobileNetV2 早期块 $6\times$ 扩张导致激活图超过 L2 Cache / SRAM 容量，触发严重的 Cache Miss 与 DRAM 往返搬运，延迟与能耗同步恶化。

---

## 5. 实战验证：用 PyTorch 量化复现“FLOPs $\neq$ 延迟”（Lab 0 延伸）

本讲末尾衔接 Lab 0（PyTorch 基础练习）。下面这段精简脚本可以直接在配备 CUDA GPU 的环境中运行，精确核算并实测三组经典对照：**标准 $3\times 3$ 卷积 vs. 深度可分离卷积**，以及 **Linear ($n=1$) vs. Linear ($n=256$)**，直观验证理论 FLOPs、算术强度 AI 与实测延迟的背离。

```python
import torch
import torch.nn as nn

def bench_layer(name, layer, x, flops, bytes_moved, iters=200):
    layer = layer.cuda().half().eval()
    x = x.cuda().half()
    with torch.no_grad():
        for _ in range(20):  # warmup
            _ = layer(x)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            _ = layer(x)
        end.record()
        torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    ai = flops / bytes_moved
    tflops = (flops / (ms * 1e-3)) / 1e12
    print(f"{name:28s} | {flops/1e9:7.3f} GFLOPs | AI={ai:6.1f} F/B | {ms:6.3f} ms | {tflops:6.2f} TFLOPS")

# 1. 标准 3x3 Conv vs 深度可分离卷积 (H=W=56, C=256, BS=16, FP16)
N, C, H, W = 16, 256, 56, 56
x_img = torch.randn(N, C, H, W)
std_conv = nn.Conv2d(C, C, 3, padding=1, bias=False)
dw_conv  = nn.Conv2d(C, C, 3, padding=1, groups=C, bias=False)
pw_conv  = nn.Conv2d(C, C, 1, bias=False)

# FP16: b_w = b_a = 2 bytes
b = 2
bench_layer("Std Conv2d 3x3", std_conv, x_img,
            flops=2*N*C*C*9*H*W, bytes_moved=b*(C*C*9 + 2*N*C*H*W))
bench_layer("DW-Conv 3x3 (alone)", dw_conv, x_img,
            flops=2*N*C*9*H*W,   bytes_moved=b*(C*9 + 2*N*C*H*W))
bench_layer("PW-Conv 1x1 (alone)", pw_conv, x_img,
            flops=2*N*C*C*H*W,   bytes_moved=b*(C*C + 2*N*C*H*W))

# 2. Linear 层 BS=1 (GEMV, 访存受限) vs BS=256 (GEMM, 算力受限)
D = 4096
lin = nn.Linear(D, D, bias=False)
for bs in (1, 256):
    x_vec = torch.randn(bs, D)
    bench_layer(f"Linear 4096->4096 (BS={bs})", lin, x_vec,
                flops=2*bs*D*D, bytes_moved=b*(D*D + 2*bs*D))
```

**预期实测现象**：
1. `DW-Conv 3x3` 的 FLOPs 比 `Std Conv2d 3x3` 少了 **$256\times$**，但因为其 $\text{AI} \approx 4.5\text{ FLOP/B}$，实测耗时往往只快了 $5\text{–}15\times$，有效算力利用率极低。
2. `Linear (BS=256)` 的 FLOPs 是 `Linear (BS=1)` 的 **$256\times$**，但因为两者权重读取量相同，实测耗时往往仅增加 **$1.5\text{–}3\times$**，这正是讲义 Slide 50“批处理提升吞吐量而延迟几乎不按比例恶化”的硬件物理根源。

---

## 6. 深度推导与工程自测

{% details 自测题 1：AlexNet 的“参数-计算倒挂”与算术强度反演 %}
**题目**：利用讲义 Slides 61、70、77 的 AlexNet 数据（Batch Size $n=1$，FP32，$b_w = b_a = 4\text{ B}$）：
1. 精确核对 Conv1 参数量与全网 FP32 模型大小（排查讲义中的两处印刷笔误）；
2. 计算全部卷积层 vs. 全连接层各自占全网 `#Parameters` 与 `#MACs` 的百分比；
3. 比较 Conv2（$96\to 256, 5\times 5, g=2$，输出 $27\times 27$）与 FC1（$9216 \to 4096$）的算术强度 $\text{AI}$。

**完整解答**：
1. **精确核对**：
   - Conv1 参数量：$96 \times 3 \times 11 \times 11 = \mathbf{34,848}$（讲义 Slide 61 误印为 `24,848`）。
   - 全网精确参数量：$34,848 + 307,200 + 884,736 + 663,552 + 442,368 + 37,748,736 + 16,777,216 + 4,096,000 = \mathbf{60,954,656} \approx 61.0\text{M}$。
   - FP32 模型大小：$60,954,656 \times 4\text{ B} = 243,818,624\text{ B} \approx \mathbf{244\text{ MB}}$（按十进制 MB；按二进制 MiB 为 $232.5\text{ MiB}$；讲义 Slide 63 误印为 `224 MB`）。
2. **参数与计算倒挂比例**：
   - **卷积层合计**：参数 $2.33\text{M}$（占 **$3.83\%$**），MACs $665.78\text{M}$（占 **$91.91\%$**）；
   - **全连接层合计**：参数 $58.62\text{M}$（占 **$96.17\%$**），MACs $58.62\text{M}$（占 **$8.09\%$**）。
3. **算术强度对比（FP32，$b_w=b_a=4\text{ B}$）**：
   - **Conv2**：$\text{FLOPs} = 2 \times 223,948,800 = 447.90\text{M}$；访存字节 $Q = 4 \times (307,200 + 69,984 + 186,624) = 2.255\text{ MB}$；
     $$\text{AI}_{\text{Conv2}} = \frac{447.90\times 10^6}{2.255\times 10^6} \approx \mathbf{198.6\text{ FLOP/Byte}}$$
   - **FC1**：$\text{FLOPs} = 2 \times 37,748,736 = 75.50\text{M}$；访存字节 $Q = 4 \times (37,748,736 + 9,216 + 4,096) = 151.05\text{ MB}$；
     $$\text{AI}_{\text{FC1}} = \frac{75.50\times 10^6}{151.05\times 10^6} \approx \mathbf{0.50\text{ FLOP/Byte}}$$
   - **结论**：Conv2 的算术强度是 FC1 的近 **$400\times$**！因此在 $n=1$ 推理时，FC1 仅用 5.2% 的 FLOPs 却往往消耗巨大的访存时间与 DRAM 能耗——这也是 ResNet 引入 Global Average Pooling 直接砍掉大 FC 层的深层原因。
{% enddetails %}

{% details 自测题 2：MobileNetV2 倒残差块的峰值激活计算与 MCU SRAM 约束 %}
**题目**：考察 MobileNetV2 中一个典型的早期倒残差块（输入张量 $X$ 尺寸为 $56 \times 56 \times 24$，通道扩张倍数 $t=6$，步幅 $s=1$，INT8 量化即 $b_a = 1\text{ Byte}$）：
1. 列出块内三层（Expand $1\times 1$ $\to$ DW $3\times 3$ $\to$ Project $1\times 1$）各自所需的推理期峰值激活内存（考虑残差分支需同时保留输入 $X$ 直到最后相加）；
2. 若 MCU 仅有 $256\text{ KB}$ SRAM，为何普通逐层执行必然 OOM？至少需要缩减多少倍才能放进片上 SRAM？

**完整解答**：
1. 块内各张量元素数（INT8 下 $1\text{ element} = 1\text{ Byte}$）：
   - 输入残差张量 $X$：$24 \times 56 \times 56 = 75,264\text{ B} \approx 73.5\text{ KB}$（全程存活直至末端 `+` 运算）；
   - Expand $1\times 1$ 输出 $H_1$（$24\times 6 = 144$ 通道）：$144 \times 56 \times 56 = 451,584\text{ B} \approx 441.0\text{ KB}$；
   - DW $3\times 3$ 输出 $H_2$（$144$ 通道）：$144 \times 56 \times 56 = 451,584\text{ B} \approx 441.0\text{ KB}$；
   - Project $1\times 1$ 输出 $Y$：$24 \times 56 \times 56 = 75,264\text{ B} \approx 73.5\text{ KB}$。
   - **逐层执行的活跃内存峰值**发生在 **DW $3\times 3$ 执行瞬间**：内存中必须同时保存 $X$（残差）、$H_1$（DW 输入）与 $H_2$（DW 输出），总计：
     $$M_{\text{peak}} = 75,264 + 451,584 + 451,584 = 978,432\text{ B} \approx \mathbf{955.5\text{ KB}}$$
   - （在更靠前的 $112\times 112$ 块中，峰值进一步达到讲义 Slide 67 报告的 **$1372\text{ KB}$**。）
2. **超出 $256\text{ KB}$ 预算约 $3.7\times \sim 5.4\times$**。即使把权重全压缩到 0 字节，常规逐层推理也无法在 MCU 上启动！解决思路正是后续 L10–L11 的核心：
   - **In-place Depthwise Conv（TinyEngine）**：逐通道原地覆盖 $H_1 \to H_2$，立刻省去整份 $441\text{ KB}$ 缓冲；
   - **Patch-by-Patch 融合执行（MCUNet）**：将空间切分为小 Patch 穿过前几层再拼接，把峰值激活按空间面积平方级压进 $256\text{ KB}$ SRAM。
{% enddetails %}

{% details 自测题 3：Llama-3-8B 在 H100 上 Prefill vs. Decode 的 Roofline 延迟界推导 %}
**题目**：某 8B 规模 Transformer 模型参数为 $N_{\text{layers}}=32,\; d=4096,\; h=32,\; h_{\text{kv}}=8$（GQA $r=4$），$d_{\text{ff}}=14336$（SwiGLU 三矩阵），全 FP16 权重与 KV Cache（$b_w = b_{\text{kv}} = 2\text{ B}$）。部署于单卡 NVIDIA H100 SXM（$P_{\text{peak}} = 989\text{ TFLOPS}$，$B_{\text{mem}} = 3.35\text{ TB/s}$，$\text{AI}^* \approx 295\text{ FLOP/B}$）。请基于 Roofline 估算：
1. 单并发（$B=1$）**Prefill $L=2048$ tokens** 的算术强度与理论延迟下界；
2. 单并发（$B=1$）在上下文 $S=2048$ 处 **Decode 1 个 token** 的理论延迟下界（区分权重读取与 KV 读取），并说明为何此时优化 FLOPs 毫无意义。

**完整解答**：
首先核算单层与全模型主体参数量（不含词表嵌入）：
- 注意力：$P_{\text{Attn}} = 2 d^2 + 2 d (h_{\text{kv}} d_h) = 2(4096)^2 + 2(4096)(1024) = 41.94\text{M}$；
- FFN（SwiGLU）：$P_{\text{FFN}} = 3 d d_{\text{ff}} = 3 \times 4096 \times 14336 = 176.16\text{M}$；
- 32 层主体参数：$P_{\text{body}} = 32 \times (41.94 + 176.16)\text{M} \approx 6.98\text{B}$，FP16 权重体积 $M_W \approx \mathbf{13.96\text{ GB}}$。

1. **Prefill（$B=1, L=2048$）**：
   - 线性投影与 FFN 总计算量：$2 L P_{\text{body}} = 2 \times 2048 \times 6.98\times 10^9 \approx 28.59\text{ TFLOPs}$；
   - 32 层注意力核心 $QK^T + PV$：$32 \times 4 L^2 d = 128 \times 2048^2 \times 4096 \approx 2.20\text{ TFLOPs}$；
   - 总计 $F_{\text{prefill}} \approx \mathbf{30.79\text{ TFLOPs}}$；最小搬运字节以权重为主（激活读写远小于 $14\text{ GB}$），$Q \approx 14.5\text{ GB}$；
   - $\text{AI}_{\text{prefill}} \approx \frac{30.79\times 10^{12}}{14.5\times 10^9} \approx \mathbf{2123\text{ FLOP/B}} \gg \text{AI}^*(295)$ $\implies$ **强算力受限（Compute-Bound）**！
   - 理论延迟下界：$T_{\text{prefill}} \approx \frac{30.79\text{ TFLOPs}}{989\text{ TFLOPS}} \approx \mathbf{31.1\text{ ms}}$。

2. **Decode（$B=1, S=2048$，生成 1 token）**：
   - 线性计算量：$2 P_{\text{body}} \approx 13.96\text{ GFLOPs}$；注意力计算量：$32 \times 4 S d \approx 1.07\text{ GFLOPs}$；总计 $F_{\text{decode}} \approx \mathbf{15.03\text{ GFLOPs}}$。
   - KV Cache 体积：$M_{\text{KV}} = 2 \times 32 \times 2048 \times 1024 \times 2\text{ B} = \mathbf{268.4\text{ MB}}$；
   - 总访存字节：$Q_{\text{decode}} = M_W + M_{\text{KV}} \approx 13.96 + 0.27 = \mathbf{14.23\text{ GB}}$；
   - $\text{AI}_{\text{decode}} \approx \frac{15.03\text{ G}}{14.23\text{ G}} \approx \mathbf{1.06\text{ FLOP/B}} \ll 295$ $\implies$ **极端访存受限（Memory-Bound）**！
   - 算力时间 $T_{\text{comp}} = 15.03\text{ G} / 989\text{ T} \approx 0.015\text{ ms}$，而访存时间 $T_{\text{mem}} = 14.23\text{ GB} / 3.35\text{ TB/s} \approx \mathbf{4.25\text{ ms/token}}$（访存耗时是计算耗时的 **$280\times$**！）。因此单步 Decode 阶段把权重从 FP16 量化到 INT4（$M_W$ 缩减 $4\times$），理论上可将延迟直接压低近 $4\times$，而单纯减少 FLOPs 几乎毫无帮助。
{% enddetails %}
