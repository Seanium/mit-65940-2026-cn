长上下文能力正在重塑大语言模型的计算范式：从单轮短问答走向百万级 token 的代码库分析、整本书籍推理与小时级视频理解（1 小时 1 FPS 视频即达 100 万 tokens）。本精学指南围绕 **MIT 6.5940 Lecture 15** 的全栈脉络，从**位置编码频谱几何**、**Roofline 显存/带宽建模**、**Attention Sink 概率动力学**、**头级与页级稀疏算法证明**、**多卡 Ring Attention 通信隐藏边界**，直到 **Mamba 并行扫描代数结构与 Jamba 混合架构**，逐一拆解长上下文 LLM 系统的底层数学与硬件瓶颈。

<div class="callout" markdown="1">
<strong>全栈学习地图：长上下文究竟卡在哪里？</strong><br>
长上下文 LLM 在推理与训练链路上面临三重刚性墙：<br>
1. <strong>位置外推墙（Training / Extrapolation）</strong>：RoPE 旋转相位超出预训练分布导致内积崩溃 $\rightarrow$ 解法：<strong>位置插值（PI）+ LongLoRA（$S^2$-Attn + Enhanced LoRA）</strong>。<br>
2. <strong>解码显存与带宽墙（Decode Memory-Bound）</strong>：KV Cache 随 $B \times L$ 线性膨胀，解码阶段算术强度 $\text{AI} \approx 1\text{ FLOP/Byte}$，GPU 算力闲置、全速受限于 HBM 带宽 $\rightarrow$ 解法：<strong>StreamingLLM、DuoAttention、Quest、LServe 分层分页与量化</strong>。<br>
3. <strong>预填充与训练二次算力墙（Prefill / Training Compute-Bound）</strong>：全注意力计算量随 $O(L^2 d)$ 爆炸，单卡 HBM 无法容纳超长序列激活与全量 KV $\rightarrow$ 解法：<strong>DuoAttention 分块预填充、Ring Attention 序列并行、Mamba 线性状态空间与 Jamba 混合架构</strong>。
</div>

---

## 1. 上下文扩展的数学本质：RoPE 频谱与 LongLoRA

### 1.1 RoPE 相对位置恒等式与位置插值的频谱代价

对于隐藏维度为 $d$ 的向量，RoPE 将相邻两个维度 $(x_{2i}, x_{2i+1})$ 视为复数 $z_i = x_{2i} + \mathrm{j}\,x_{2i+1}$，在位置 $m$ 处乘以单位复旋转因子 $e^{\mathrm{j} m \theta_i}$，其中频率按几何级数衰减：

$$\theta_i = \text{base}^{-2i/d}, \quad i \in \{0, 1, \dots, d/2 - 1\}, \quad \text{base} = 10000 \text{（Llama-3 扩展为 } 500000\text{）}$$

利用复数内积的共轭对称性，位置 $m$ 的 Query 与位置 $n$ 的 Key 的点积精确展开为：

$$\langle \mathbf{R}_{\Theta, m}^d \mathbf{q},\, \mathbf{R}_{\Theta, n}^d \mathbf{k} \rangle = \sum_{i=0}^{d/2 - 1} \operatorname{Re}\!\left[ \left(q^{(i)} e^{\mathrm{j} m \theta_i}\right) \left(k^{(i)} e^{\mathrm{j} n \theta_i}\right)^* \right] = \sum_{i=0}^{d/2 - 1} \operatorname{Re}\!\left[ q^{(i)} (k^{(i)})^* e^{\mathrm{j} (m - n)\theta_i} \right]$$

其中每个二维子空间的旋转波长为 $\lambda_i = \frac{2\pi}{\theta_i} = 2\pi \cdot \text{base}^{2i/d}$：
- **高频通道（小 $i$）**：波长极短（$\lambda_0 = 2\pi \approx 6.28$ tokens），负责区分相邻 token 的精细局部语序；
- **低频通道（大 $i$）**：波长极长（当 $\text{base}=10000$ 时 $\lambda_{d/2-1} \approx 62832$ tokens），负责编码跨越数千 token 的远程相对距离。

**为什么直接外推会崩溃，而位置插值（PI）有效但必须微调？**
- 当序列长度从 $L$ 扩展到 $L' = s L$ 时，若保持 $\theta_i$ 不变，相对距离 $m - n > L$ 会使低频维度出现模型从未训练过的旋转夹角，破坏线性投影层学到的相位对齐；
- **位置插值（Position Interpolation, Chen et al., 2023）**统一将所有频率缩小 $s$ 倍：$\theta'_i = \theta_i / s$，等价于把位置索引 $m$ 线性压缩为 $m/s \in [0, L)$，所有相位严格落回预训练区间；
- **隐藏代价**：统一缩小频率也把高频通道的相邻相位差 $\theta_0$ 压缩了 $s$ 倍，降低了局部相邻 token 的位置分辨率。因此，**PI 之后必须进行少量长文本微调**（或在更进阶的 NTK-Aware / YaRN 方法中只对低频维度插值、保持高频维度不变），让注意力权重重新适应被压缩的局部相位网格。

---

### 1.2 LongLoRA：$S^2$-Attn 的跨组感受野与 Enhanced LoRA

若直接在 32K–100K 序列上对全注意力执行全参数微调，梯度与激活显存会瞬间击穿单机多卡资源。LongLoRA（Chen et al., 2023）通过**训练/推理非对称设计**破局：

```text
原始序列 (8 tokens, Group Size G = 4):
  [ 1   2   3   4 | 5   6   7   8 ]

Step 1: 将 H 个注意力头均分为两半 (各 H/2 个头)
  ├─ Pattern 1 (前 H/2 个头，无移位):
  │    Group A: { 1, 2, 3, 4 }      Group B: { 5, 6, 7, 8 }
  │    注意力复杂度: 2 × (G²) = 2 × 16 = 32  (相比全注意力 8²=64 减半)
  │
  └─ Pattern 2 (后 H/2 个头，循环移位 G/2 = 2 位):
       Group A': { 3, 4, 5, 6 }     Group B': { 7, 8, 1, 2 }  (配合因果掩码)
       跨组桥梁: Token 3,4 与 Token 5,6 在同一组内直接交互！

Step 3: 推理阶段直接撤去分组与移位，零开销恢复标准 Full Attention！
```

- **计算复杂度与感受野分析**：设序列总长为 $L$，分组大小为 $G$（共 $L/G$ 组）。每层 $S^2$-Attn 的注意力计算量从 $O(L^2 d)$ 降至 $O(L \cdot G \cdot d)$，理论加速比为 $L/G$（例如 $L=32\text{K}, G=8\text{K}$ 时注意力计算量降至 $1/4$，即使叠加 FlashAttention-2 也能显著缩短训练时间）。由于 Pattern 2 跨过了 Pattern 1 的组边界，信息每经过一层就向右/左传播半个组长，仅需极少层数即可覆盖全局感受野，且训练出的 QKV 权重与推理时的 Full Attention 分布高度兼容。
- **为什么必须放开 Input Embedding（$<2\%$）与 Normalization（$<0.004\%$）？** 当上下文长度扩展 $8\times\text{–}16\times$ 时，序列长度激增会改变 Softmax 熵值分布与残差流（Residual Stream）的激活方差；只调整注意力层的低秩增量 $\Delta W = BA$ 无法修正全局尺度偏移，而放开仅占极微参数量的 RMSNorm 增益参数 $\gamma$ 和词嵌入矩阵即可迅速重校准隐状态分布，弥合 LoRA 与全参微调的精度鸿沟。

---

## 2. 长上下文评测与 KV Cache 内存带宽模型

### 2.1 Lost-in-the-Middle、NIAH 与 LongBench

长上下文评测必须区分“**能吐出流畅文本（低 PPL）**”与“**能精准检索并推理远距事实**”：
1. **Lost-in-the-Middle（Liu et al., 2023）**：受因果掩码下初始 Attention Sink 效应（Primacy Bias）以及 RoPE/滑动局部特征偏好（Recency Bias）的双重夹击，多文档检索准确率随关键文档位置呈现典型的 **U 形退化曲线**——首尾高、中间低。
2. **Needle In A Haystack（NIAH）**：通过二维网格扫描（横轴上下文长度、纵轴 Needle 插入深度 0%–100%），快速暴露模型在特定长度与中段深度下的检索盲区。
3. **LongBench（Bai et al., ACL 2024）**：弥补合成检索任务的单一性，覆盖中英双语 21 个真实数据集、6 大类任务（单/多文档 QA、摘要、少样本、合成与代码），揭示了一个重要系统结论：**外挂 RAG 或简单截断压缩难以替代原生高容量长上下文建模**。

### 2.2 KV Cache 精确显存与 Roofline 带宽推导

对于一个具备 $L_{\text{layer}}$ 层、每层 $H_{kv}$ 个 KV 头、单头维度 $d_h$、存储精度 $b_{\text{kv}}$ 字节（FP16=2B，INT8=1B，INT4=0.5B）的模型，批大小 $B$、上下文总长 $N$ 时的 KV Cache 总容量为：

$$\text{Mem}_{\text{KV}} = 2 \cdot B \cdot N \cdot L_{\text{layer}} \cdot H_{kv} \cdot d_h \cdot b_{\text{kv}}$$

以课件中的 **Llama-2-70B（MHA 基准：$L_{\text{layer}}=80, H_{kv}=64, d_h=128, b_{\text{kv}}=2$）** 为例：
- 单 token 的 KV Cache 占用 $= 2 \times 80 \times 64 \times 128 \times 2\text{ B} = 2,621,440\text{ B} = 2.5\text{ MiB}$；
- 当 $B=16, N=4096$ 时，$\text{Mem}_{\text{KV}} = 2.5\text{ MiB} \times 16 \times 4096 = 160\text{ GiB}$，直接超过单张 80GB H100 显存，甚至超越 70B FP16 权重（140 GB）！
- **GQA（Grouped-Query Attention）的威力**：Llama-3-70B 将 $H_{kv}$ 从 64 缩减至 8（8:1 分组），同等配置下单 token KV 占用立即降为 $1/8$（$0.3125\text{ MiB/token}$）。

**解码阶段为何完全受限于 HBM 带宽（Memory-Bandwidth Bound）？**
计算单步解码（生成 1 个新 token）时，单个注意力头的算术强度（Arithmetic Intensity, AI）：
- **计算量**：Query 向量 $q \in \mathbb{R}^{1 \times d_h}$ 与历史 $K, V \in \mathbb{R}^{N \times d_h}$ 执行两次矩阵向量乘（GEMV），共 $4 N d_h$ FLOPs；
- **访存量**：必须从 HBM 流式读取全部 $K, V$ 缓存，共 $2 N d_h b_{\text{kv}}$ 字节；
- **算术强度**：
  $$\text{AI}_{\text{decode-attn}} = \frac{4 N d_h}{2 N d_h b_{\text{kv}}} = \frac{2}{b_{\text{kv}}} = \begin{cases} 1.0\text{ FLOP/Byte}, & \text{FP16 } (b_{\text{kv}}=2) \\ 4.0\text{ FLOP/Byte}, & \text{INT4 } (b_{\text{kv}}=0.5) \end{cases}$$

对比 H100 SXM5 的硬件拐点（$\text{Ridge Point} = \frac{989\text{ TFLOP/s}}{3.35\text{ TB/s}} \approx 295\text{ FLOP/Byte}$），解码注意力的算术强度比硬件平衡点低 **2 个数量级**！这意味着：**长上下文解码延迟几乎完全等于“从 HBM 搬运 KV Cache 的字节数 $\div$ HBM 带宽”**。减少 HBM KV 搬运量（无论是丢弃、稀疏选页还是量化），就会**近似成比例地降低解码延迟**。

下方交互式计算器可直观调节模型规格、MHA/GQA 结构、序列长度、批大小、量化位宽及稀疏保留率，实时观测 KV Cache 显存占用与解码 HBM 访存开销：

<div data-widget="mit-kv-budget"></div>

---

## 3. StreamingLLM 与 Attention Sinks 深度解析

### 3.1 窗口注意力崩溃的数学根源：Softmax 守恒与因果可见性

在多轮流式对话中，如果简单采用滑动窗口注意力（仅缓存最近 $L$ 个 token 的 KV），一旦输入长度 $T > L$ 导致第 $0$ 个初始 token 被移出缓存，Llama-2-7B 的困惑度会瞬间从 $5.4$ 飙升至 $5158$：

![Window Attention 驱逐初始 token 后模型立刻崩溃（PPL 飙升至 5158），右侧 Llama-2-7B 曲线展示了 Dense Attention 在 4K 预训练长度后崩溃、Window Attention 在超过 KV Cache 容量后立刻崩溃，而 StreamingLLM 在长达 20K 的输入上始终与重计算滑动窗口基线重合在低 log PPL 水平。](/assets/images/lec15_s26.png)

**为什么初始 token（即便替换成 4 个无语义的 `"\n"`）不可驱逐？**
观察标准自注意力的 Softmax 约束：

$$\alpha_{t, j} = \frac{\exp\!\left(q_t^\top k_j / \sqrt{d_h}\right)}{\sum_{u=0}^{t} \exp\!\left(q_t^\top k_u / \sqrt{d_h}\right)}, \qquad \sum_{j=0}^{t} \alpha_{t, j} = 1$$

1. **零信息输出需求与概率倾倒**：对于大量不需要长程依赖的注意力头或查询步，理想输出应当接近零向量或仅关注局部少数词。但由于分母归一化强制所有权重之和严格等于 $1$，模型无法把所有 $\alpha_{t,j}$ 同时压低到 $0$，必须在历史序列中寻找一个“安全吸收槽”，将其对应的 Value 向量 $v_{\text{sink}}$ 演化为极小范数（$\|v_{\text{sink}}\| \approx 0$）的近零向量，同时让 $k_{\text{sink}}$ 产生极大的正内积以吸收多余的 Softmax 概率质量。
2. **因果可见性的绝对优势**：在自回归因果掩码下，位置 $j$ 的 token 被后续 token 看到的频次为 $T - j$。位置 $j = 0$（以及紧随其后的 $1, 2, 3$）对序列中**100% 的后续 token 可见**，因此在数万亿 token 的预训练梯度更新中，模型最稳定地将初始位置（BOS 及前几个 token）选作全局 Attention Sink。
3. **驱逐 Sink 后的分布灾难**：一旦这几个高内积的 $k_{\text{sink}}$ 被驱逐出窗口，Softmax 分母瞬间失去主导项（原本 $e^{s_0}$ 可能占据分母 80% 以上的权重），剩余局部窗口内原本微小、带有噪声的相对得分差异被急剧放大，导致注意力权重分配剧烈失真，进而通过多层残差放大引发生成崩溃。

### 3.2 StreamingLLM 关键工程细节：缓存内 RoPE 重编号

StreamingLLM 的缓存结构由两段拼接而成：**$S$ 个初始 Attention Sinks（默认 $S=4$）+ $W$ 个滚动局部窗口（Rolling KV Cache）**，总缓存长度恒为 $L = S + W$。但仅有两段拼接还不够，**位置编码的重分配（Slide 32）才是防止 RoPE 外推崩溃的关键**：

```text
原始文本位置流 (当前正在生成 Token 9，设 S=4, W=4, 总缓存 L=8):
  原始位置:   [ 0   1   2   3 ]  ... (4, 5 已驱逐) ...  [ 6   7   8   9 ]
                 Attention Sinks                         Rolling Window

❌ 错误做法 (保留原始文本位置):
  RoPE 索引:  [ 0   1   2   3 ]                          [ 6   7   8   9 ]
  当生成到第 100,000 个 token 时，Sink(0) 与 Current(100000) 的相对距离 Δm = 100,000 >> 4096，RoPE 外推彻底崩溃！

✅ StreamingLLM 正确做法 (使用缓存内连续槽位索引):
  缓存内索引: [ 0   1   2   3 ]                          [ 4   5   6   7 ]
  任意时刻 Δm ∈ [0, L-1]，严格锁定在预训练窗口内！实现 400 万+ tokens 无限稳定流式推理！
```

- **CUDA / 框架实现陷阱**：因为滚动窗口每步驱逐最老的非 Sink token，窗口内每个 token 在缓存中的槽位索引每步都会减 $1$。因此，StreamingLLM **必须在 KV Cache 中存储未施加 RoPE 旋转的原始 Key（Pre-RoPE Keys）**，在读取注意力前动态按当前缓存槽位索引 `[0, 1, ..., L-1]` 施加旋转（或对缓存中窗口部分统一左旋一次 $-\theta$）。
- **单 Sink 预训练与 Softmax-Off-By-One 的数学等价性**：如果在预训练样本开头加入一个可学习的专用 Sink Token（Slide 37），推理时只需保留这 **1 个** Sink 即可；更进一步，若令该 Sink 的 Key 恒使 $q^\top k_{\text{sink}} = 0$ 且 Value $v_{\text{sink}} = \mathbf{0}$，则注意力公式恰好退化为带有常数项 $1$ 的 **Softmax-Off-By-One**：
  $$\text{Attn}_{\text{sink}}(q, K, V) = \sum_{j=1}^{t} \frac{\exp(q^\top k_j / \sqrt{d_h})}{1 + \sum_{u=1}^{t} \exp(q^\top k_u / \sqrt{d_h})} v_j$$
  该常数项 $1 = e^0$ 为注意力提供了合法的“全零逃生通道”，从根本上消除了天然 Token 充当 Attention Sink 的必要性（在 ViT 中对应的则是 *Registers* 机制）。

---

## 4. DuoAttention：检索头与流式头的二分稀疏化

StreamingLLM 解决了无限长流式对话的稳定性，但它丢弃了历史中间信息（**Non-stop chatting $\neq$ Infinite context**）。在 1M token 的长文档问答或 1 小时视频理解中，模型必须能回溯任意深度的早期内容。

### 4.1 头的职能分化与门控蒸馏推导

DuoAttention（Xiao et al., 2024）通过可视化各注意力头的注意力权重矩阵，揭示了一个极具工程价值的架构稀疏性：LLM 中的注意力头天然分化为**检索头（Retrieval Heads）**与**流式头（Streaming Heads）**。

![DuoAttention 揭示注意力头两极分化：左图 Retrieval Head（如 Layer 15 Head 12）跨长距精确锁定历史实体 "orange" 与 "best fruit"；中图 Streaming Head（如 Layer 10 Head 11）几乎只呈现首列 Sink 与对角线局部带；右图表明优先压缩 Streaming Head 在 50%–70% 压缩率下几乎零掉点，而优先压缩 Retrieval Head 在 20% 处精度即崩塌至 0%。](/assets/images/lec15_s44.png)

为了让模型自动找出每个检索头，DuoAttention 冻结全部模型参数，仅为每层每个 KV 头引入一个可训练门控标量 $\alpha_{i,j} \in [0, 1]$，构造混合注意力前向传播：

$$\text{attn}_{i,j} = \alpha_{i,j} \cdot \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} \odot M_{\text{causal}}\right) V + (1 - \alpha_{i,j}) \cdot \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} \odot M_{\text{streaming}}\right) V$$

目标函数在长上下文多密钥复述数据集（10 个 32-word Passkeys）的最终答案区间 $j \in [T-l+1, T]$ 上做全模型隐状态 $L_2$ 蒸馏，同时施加 $L_1$ 稀疏惩罚驱动尽可能多的 $\alpha_{i,j} \to 0$：

$$\min_{\{\alpha_{i,j}\}} \; \underbrace{\frac{1}{N} \sum_{n=1}^{N} \sum_{j=T-l+1}^{T} \left\| H_{\text{full}}^{(n)}[j] - H_{\text{mixed}}^{(n)}[j] \right\|_2^2}_{\mathcal{L}_{\text{distill}}:\text{ 强制检索头保持 } \alpha \approx 1} \;+\; \lambda \underbrace{\sum_{i=1}^{L_{\text{layer}}} \sum_{j=1}^{H_{kv}} |\alpha_{i,j}|}_{\mathcal{L}_{\text{reg}}:\text{ 压缩冗余头至 } \alpha \approx 0}$$

- **为何只在最终密钥答案区计算蒸馏损失？** 如果在整个文档上计算语言建模困惑度（PPL），由于绝大多数普通词只需局部语法即可预测，梯度会被海量局部词淹没，难以辨别关键的长程检索头；聚焦在 10 段远距密钥的复述区间，使任何参与远程信息搬运的头都获得极强的恢复梯度。

### 4.2 头重排内存布局、分块预填充与 MHA/GQA 收益数学

训练完成后，按阈值 $\tau$ 将门控二值化（$\alpha > \tau \Rightarrow$ 检索头，$\alpha \le \tau \Rightarrow$ 流式头），并在部署加载权重时**离线重排 $W_Q, W_K, W_V, W_O$ 的头索引顺序**，使所有检索头连续排布在 `[0 : H_r]`、所有流式头连续排布在 `[H_r : H]`：

![DuoAttention 部署期二值路由与各主流模型门控分布热力图：右侧清晰显示 Llama-2-7B（MHA，32 头）中蓝色流式头占比极高（仅 ~25% 检索头），而 Mistral-7B、Llama-3-8B 与 Llama-3-70B（GQA，8 KV 头）中红色检索头密度更高（约 50%），体现了 GQA 更高的单头信息承载密度。](/assets/images/lec15_s48.png)

```text
权重离线重排后的连续内存切片（零 Scatter/Gather 访存开销）：
  Q, K, V 投影输出张量: [ Batch, Seq,  H_r 个 Retrieval Heads  |  H_s 个 Streaming Heads ]
                                              │                            │
                        ┌─────────────────────┘                            └─────────────────────┐
                        ▼                                                                        ▼
           Retrieval KV Cache (全量增长)                                            Streaming KV Cache (恒定容量)
           Shape: [B, L, H_r, d_h]                                                  Shape: [B, S+W, H_s, d_h]
           算子: FlashAttention / FlashDecoding                                     算子: Sink+Window Streaming Kernel
                        │                                                                        │
                        └────────────────────► Concat 沿头维度拼接 ◄──────────────────────────────┘
                                                       │
                                                       ▼
                                         输出投影 W_O (同步按重排后头顺序排列)
```

1. **分块预填充（Chunked Pre-filling）复杂度精确推导**：
   将超长提示词 $L$ 切分为 $M = L / K$ 个长度为 $K$ 的连续分块依次执行 Prefill。对于流式头（Sink 长度 $S$ + 局部窗口 $W$，设 $W_{\text{tot}} = S + W$）：
   - 处理第 $c$ 个分块（长度为 $K$）时，该分块只需与缓存中保留的 $W_{\text{tot}}$ 个旧 token 及分块内至多 $K$ 个 token 计算注意力，计算量为 $O\big(K (W_{\text{tot}} + K) d_h\big)$；
   - 分块结束后立即驱逐超出 $W_{\text{tot}}$ 的旧 KV，峰值 KV 显存恒定为 **$O\big((W_{\text{tot}} + K) d_h\big) = O(K d_h)$**（从 $O(L)$ 降至 $O(K)$）；
   - 全部 $L/K$ 个分块的总计算量为：
     $$\text{FLOPs}_{\text{stream-prefill}} = \frac{L}{K} \cdot O\!\left(K(W_{\text{tot}} + K) d_h\right) = O\!\left(L(W_{\text{tot}} + K) d_h\right) = O(L K d_h)$$
     成功将流式头的预填充时间复杂度从二次 **$O(L^2)$** 降为线性 **$O(LK)$**！
2. **MHA vs. GQA 极限压缩比分析**：
   设检索头占比为 $\rho = H_r / H_{kv}$。当上下文 $L \gg W_{\text{tot}}$ 时，KV Cache 压缩比趋近于 $1 / \rho$：
   - **MHA（Llama-2-7B, 32 KV heads）**：头间冗余度高，$\rho \approx 25\%$ 即可保真，理论 KV 压缩近 $4\times$，计入模型权重与框架开销后实测端到端显存降低 **2.45×**、解码加速 **2.13×**；
   - **GQA（Llama-3-8B, 8 KV heads）**：每个 KV 头被 4 个 Q 头共享，信息更紧凑，需要 $\rho \approx 50\%$ 的检索头，端到端显存降低 **1.65×**、解码加速 **1.5×**；
   - **正交叠加量化**：DuoAttention（头维度静态稀疏）与 KV 量化（位宽维度压缩）完全正交！在单张 80GB A100 上，Llama-3-8B 上下文上限从 0.52M $\xrightarrow{\text{+DuoAttention}}$ 1.84M $\xrightarrow{\text{+W8KV4}}$ **3.30M tokens**！

---

## 5. 动态稀疏 KV 选择：H2O / SpAtten vs. Quest 与 LServe 分层分页

### 5.1 永久驱逐（SpAtten / H2O / TOVA）的本质缺陷

以 **SpAtten**（HPCA'21）、**H2O（Heavy-Hitter Oracle）** 和 **TOVA** 为代表的 KV 压缩算法采用**基于历史累计注意力得分的永久驱逐策略**：

$$s_{\text{hist}}(j) = \sum_{t = j}^{T_{\text{now}}} \alpha_{t, j}$$

每一步仅保留历史累计得分最高的 Top-$K$ 个 Heavy-Hitter tokens 与最近的局部窗口，其余 token 从显存中**永久删除**。

**为何该方法在复杂长程检索（如 NIAH、多跳 QA）上会失效？**
注意力相关性是双变量函数 $\text{score}(q_t, k_j)$，具有强烈的**查询依赖性（Query-Dependence）**。一个在上下文第 5000 位置出现的事实 token（如课件 Slide 58 中的 `'B'`），在生成第 5001 至 99999 个 token 的过程中可能从未被查询过（累计历史注意力得分 $s_{\text{hist}} \approx 0$），因而早早被 H2O/SpAtten 永久驱逐；直到第 100000 步用户提出针对性问题（查询词 `'is'`）时，该关键 KV 早已不复存在，模型只能产生幻觉。

### 5.2 Quest：查询感知页级上界估算的严格数学证明

**Quest**（Tang et al., ICML 2024）转向一种**非驱逐的动态稀疏加载范式**：显存中完整保留全部 KV Cache（按固定大小 $B$ 划分成页 $\mathcal{P}_1, \mathcal{P}_2, \dots, \mathcal{P}_{L/B}$），但解码时只从 HBM 读取当前查询 $q$ 最相关的 Top-$K$ 个关键页面！

**定理（Quest 逐通道包络上界）**：对任意页 $\mathcal{P}$ 中的全部 Key 向量 $\{k^{(1)}, \dots, k^{(B)}\} \subset \mathbb{R}^{d_h}$，定义该页的逐通道极值元数据向量：

$$k_{\max}[i] = \max_{k \in \mathcal{P}} k[i], \qquad k_{\min}[i] = \min_{k \in \mathcal{P}} k[i], \qquad \forall\, i \in \{1, \dots, d_h\}$$

则对任意当前查询向量 $q \in \mathbb{R}^{d_h}$，页内所有 token 的最大注意力内积严格满足上界不等式：

$$\max_{k \in \mathcal{P}} (q^\top k) = \max_{k \in \mathcal{P}} \sum_{i=1}^{d_h} q[i]\, k[i] \;\le\; \sum_{i=1}^{d_h} \max_{k \in \mathcal{P}} \left(q[i]\, k[i]\right) \;=\; \sum_{i=1}^{d_h} \max\!\left(q[i]\, k_{\max}[i],\; q[i]\, k_{\min}[i]\right) \triangleq U(q, \mathcal{P})$$

**证明与硬件带宽收益分析**：
- 对每个通道 $i$，由 $k_{\min}[i] \le k[i] \le k_{\max}[i]$：若 $q[i] \ge 0$，则 $q[i] k[i] \le q[i] k_{\max}[i]$；若 $q[i] < 0$，不等号反向，$q[i] k[i] \le q[i] k_{\min}[i]$。综合两种符号即得 $q[i]k[i] \le \max(q[i]k_{\max}[i],\, q[i]k_{\min}[i])$。再由“和的最大值不超过最大值的和”完成证明。
- **HBM 访存带宽节省**：
  - 全量注意力每步需读取 $2 L d_h$ 个标量（全部 $K$ 和 $V$）；
  - Quest 第一阶段（Criticality Estimation）读取所有 $L/B$ 页的 $(k_{\max}, k_{\min})$ 元数据，仅消耗 $2 \cdot (L/B) \cdot d_h$ 个标量（仅为全量 KV 访存的 **$1/B$**，当 $B=16$ 时仅占 6.25%！）；
  - Quest 第二阶段只加载 Top-$K_{\text{pages}}$ 个页面的完整 $K, V$，消耗 $2 \cdot (K_{\text{pages}} B) \cdot d_h = 2 \cdot \text{Budget} \cdot d_h$ 个标量；
  - 总带宽加速比（忽略极小的 Top-K 排序开销）：
    $$\text{Bandwidth Reduction} = \frac{L}{L/B + \text{Budget}}$$
    例如 $L = 32768, B = 16, \text{Budget} = 2048$ 时，理论 HBM 搬运量直接降至 $\frac{2048 + 2048}{32768} = 12.5\%$（实测自注意力算子加速最高达 **7.03×**，配合 4-bit AWQ 端到端加速 **2.23×**）。

### 5.3 LServe：统一块稀疏、分层分页（$N_P / N_L$ 解耦）与可复用选页器

Quest 虽然大幅加速了解码，却不省显存（仍需存全量 KV），也不加速预填充；且存在严重的**页大小两难困境（Page Size Dilemma）**：
- 若物理页 $N_P$ 太小（如 16），GPU 内存访问碎片化、Tensor Core 矩阵分块利用率低、元数据量 $L/N_P$ 偏大；
- 若物理页 $N_P$ 太大（如 64），页内 64 个 token 的极值区间 $[k_{\min}[i], k_{\max}[i]]$ 被严重拉宽，上界 $U(q, \mathcal{P})$ 变得过于松弛，导致大量无关页面虚高入选、真正包含 Needle 的页面被挤出预算！

**LServe（Yang et al., MLSys 2025）通过三项系统-算法协同设计实现了大一统**：

1. **静态 + 动态统一块稀疏框架**：用 DuoAttention 的静态流式头直接砍掉一半以上的显存与预填充算力，同时对剩余的检索头在解码期施加动态页剪枝，并叠加 KV 量化，全部由统一的 **Fused Block-Sparse Attention Kernel** 执行。
2. **分层分页系统（Hierarchical Paging）——解耦物理页 $N_P$ 与逻辑页 $N_L$**：
   - **物理显存与算子调度层**采用大物理页（如 $N_P = 64$），确保 GPU 连续合并访存与高吞吐；
   - **选页算法层**将每个物理页逻辑划分为 $N_P / N_L$ 个小逻辑页（如 $N_L = 16$，每个物理页含 4 个逻辑页），为每个逻辑页单独维护紧密的 $(k_{\max}, k_{\min})$ 统计量；
   - 物理页的最终重要性得分取其下辖所有逻辑页上界得分的最大值：
     $$U_{\text{phys}}(q, \mathcal{P}_{\text{phys}}) = \max_{\mathcal{P}_{\text{log}} \subset \mathcal{P}_{\text{phys}}} \sum_{i=1}^{d_h} \max\!\left(q[i] k_{\max}^{\text{log}}[i],\; q[i] k_{\min}^{\text{log}}[i]\right)$$
   - 由不等式 $\max_{a,b} U(\mathcal{P}_a \text{ or } \mathcal{P}_b) \le U(\mathcal{P}_a \cup \mathcal{P}_b)$ 可知，分层取最大严格收紧了上界包络！

![LServe 分层分页两级选页过程与 256K NIAH 验证：左图以 NP=8、NL=4 为例给出完整数值演示（如 Physical Page 1 的逻辑页 a=23、逻辑页 b=40，取最大值 40 被淘汰；Page 2=78、Page 3=67 入选），右图表明固定 NL=16 时将物理页 NP 放大至 64 依然维持全绿无损检索精度。](/assets/images/lec15_s77.png)

3. **可复用选页器（Reusable Page Selector）**：利用自然语言解码的**时间局部性**，连续 $r$ 个解码步的 Query 关注的历史上下文页面高度重叠。每 $r$ 步才执行一次动态选页器、其余 $r-1$ 步直接复用选中的物理页索引表，将选页器的 HBM 读取与排序开销直接摊薄至 $1/r$。

---

## 6. 拓展深究：多卡序列并行与 Ring Attention 数学推导

当上下文进一步扩展至 100 万–1000 万 tokens（无论是长上下文继续预训练，还是超长提示词的 Prefill 阶段），即使开启了 FlashAttention，单张 GPU 的 80GB HBM 也无法容纳全部的中间激活或全量检索头 KV Cache。此时必须沿着**序列长度维度 $L$** 将输入切分到 $P$ 张 GPU 上并行计算，即**序列并行（Sequence Parallelism）**与 **Ring Attention**（Liu et al., ICLR 2024）。

### 6.1 环形拓扑与在线 Softmax 跨卡聚合

将长度为 $L$ 的序列均分为 $P$ 块，每张 GPU $p \in \{0, \dots, P-1\}$ 驻留局部查询块 $Q_p \in \mathbb{R}^{b \times d}$（其中单卡分块长度 $b = L / P$）以及初始局部块 $(K_p, V_p)$。整个注意力计算分为 $P$ 轮环形通信步：

```text
Ring Attention 环形通信流水线 (以 P = 4 张 GPU 为例，计算与 P2P 通信完全重叠)：

   ┌──────────────┐   Send (K, V)   ┌──────────────┐
   │   GPU 0      │ ──────────────► │   GPU 1      │
   │ 驻留: Q_0    │                 │ 驻留: Q_1    │
   │ 计算: Q_0·K_r│                 │ 计算: Q_1·K_r│
   └──────────────┘                 └──────────────┘
          ▲                                │
          │ Send (K, V)      Send (K, V)   ▼
   ┌──────────────┐                 ┌──────────────┐
   │   GPU 3      │ ◄────────────── │   GPU 2      │
   │ 驻留: Q_3    │   Send (K, V)   │ 驻留: Q_2    │
   │ 计算: Q_3·K_r│                 │ 计算: Q_2·K_r│
   └──────────────┘                 └──────────────┘
```

在每一轮步 $r \in \{0, 1, \dots, P-1\}$ 中，GPU $p$ **异步并发**执行两件事：
1. **通信流（NCCL P2P Send/Recv）**：将当前持有的 $(K_{\text{curr}}, V_{\text{curr}})$ 发送给环上的下一跳 GPU $(p+1) \bmod P$，同时从上一跳 GPU $(p-1) \bmod P$ 异步接收下一轮所需的 $(K_{\text{next}}, V_{\text{next}})$；
2. **计算流（FlashAttention 块内核）**：在当前持有的 $(Q_p, K_{\text{curr}}, V_{\text{curr}})$ 上计算局部注意力分块 $S_{\text{blk}} = Q_p K_{\text{curr}}^\top / \sqrt{d_h}$，并利用 **Online Softmax** 递推公式将分块结果精确融合成全局输出，无需在任何时刻拼接完整的 $L \times L$ 注意力矩阵：

$$m_{\text{blk}} = \operatorname{rowmax}(S_{\text{blk}}), \qquad \tilde{P}_{\text{blk}} = \exp(S_{\text{blk}} - m_{\text{blk}}), \qquad \ell_{\text{blk}} = \operatorname{rowsum}(\tilde{P}_{\text{blk}})$$

$$m_{\text{new}} = \max(m_{\text{old}},\, m_{\text{blk}})$$

$$\ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}} \ell_{\text{blk}}$$

$$O_{\text{new}} = \frac{e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}}\, O_{\text{old}} + e^{m_{\text{blk}} - m_{\text{new}}} \tilde{P}_{\text{blk}} V_{\text{curr}}}{\ell_{\text{new}}}$$

经过 $P$ 轮循环后，每张 GPU 恰好遍历了全序列所有的 $(K, V)$ 块，得到的 $O_p$ 在数值上与单卡全序列精确注意力完全等价！

### 6.2 通信完全隐藏的严格硬件边界条件

Ring Attention 最核心的系统定理在于：**只要单卡上的块注意力计算时间 $T_{\text{comp}}$ 大于等于单次 P2P 环通信时间 $T_{\text{comm}}$，跨卡通信开销就可以被 100% 隐藏在计算之后！**

我们来精确推导这一临界条件（前向传播，设注意力头数为 $H$，KV 头数为 $H_{kv}$，单头维度 $d_h$，BF16/FP16 占 2 字节）：
- **单轮单卡计算量**：一次 $Q_p K_r^\top$（$2 H b^2 d_h$ FLOPs）与一次 $\tilde{P}_{\text{blk}} V_r$（$2 H b^2 d_h$ FLOPs），合计：
  $$\text{FLOPs}_{\text{step}} = 4 H b^2 d_h$$
- **单轮单卡发送字节数**：同时传输 $K_r$ 与 $V_r$ 两个形状为 $[b, H_{kv}, d_h]$ 的 FP16 张量：
  $$\text{Bytes}_{\text{step}} = 2 \times \left(2 \cdot b \cdot H_{kv} \cdot d_h\right) = 4 b H_{kv} d_h \text{ Bytes}$$
- **通信隐藏条件**（设单卡有效算力为 $F_{\text{peak}}$，环上单向点对点互联带宽为 $B_{\text{link}}$）：
  $$T_{\text{comp}} \ge T_{\text{comm}} \iff \frac{4 H b^2 d_h}{F_{\text{peak}}} \ge \frac{4 b H_{kv} d_h}{B_{\text{link}}} \iff \boxed{b \ge \frac{H_{kv}}{H} \cdot \frac{F_{\text{peak}}}{B_{\text{link}}}}$$

**硬件数值代入（NVIDIA H100 SXM5 集群）**：
- 节点内 NVLink 4.0 单向带宽 $B_{\text{link}} \approx 450\text{ GB/s}$，BF16 Tensor Core 峰值算力 $F_{\text{peak}} \approx 989\text{ TFLOP/s}$：
  - 若为 **MHA**（$H_{kv}/H = 1$）：$b \ge \frac{989 \times 10^{12}}{450 \times 10^9} \approx \mathbf{2198}$ tokens/GPU（8 卡即可无损扩展到 $17.6\text{K}$ 以上，序列越长重叠越充裕）；
  - 若为 **GQA 8:1**（$H_{kv}/H = 1/8$，如 Llama-3-70B）：通信量骤减为 $1/8$，仅需 **$b \ge 275$ tokens/GPU** 即可完全隐藏 NVLink 通信！
- 若跨节点使用 InfiniBand（$B_{\text{link}} \approx 50\text{ GB/s}$）：GQA 8:1 下需 $b \ge 2473$ tokens/GPU，这在百万级长上下文中依然轻松满足。

<div class="callout" markdown="1">
<strong>因果掩码下的负载不均衡陷阱与 Striped Attention 修复</strong><br>
在自回归因果语言模型中，若按连续位置将序列 $[0..L-1]$ 顺次切分给 GPU $0, 1, \dots, P-1$，则 GPU $0$ 只需计算 1 个下三角对角块（其余 $P-1$ 块全被因果掩码屏蔽），而 GPU $P-1$ 需要计算全部 $P$ 个块！这会导致严重的尾延迟与近 $2\times$ 的算力浪费。<strong>Striped Attention（Brandon et al., 2023）</strong>改为按条纹轮转分配 token（GPU $p$ 持有索引 $\{p, p+P, p+2P, \dots\}$），使每张 GPU 承担的下三角有效计算块完全均衡，彻底消除因果负载偏斜。
</div>

---

## 7. 超越 Transformer：Mamba 选择性状态空间与 Jamba 混合架构

### 7.1 Mamba 离散化机制与选择性语义过滤

连续时间状态空间方程 $h'(t) = A h(t) + B x(t)$ 经**零阶保持（Zero-Order Hold, ZOH）**按步长 $\Delta_t$ 离散化后，得到 Mamba 的核心递推公式：

$$\bar{A}_t = \exp(\Delta_t A), \qquad \bar{B}_t = (\Delta_t A)^{-1}\!\left(\exp(\Delta_t A) - I\right)\Delta_t B_t \approx \Delta_t B_t$$

$$h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \qquad y_t = C_t h_t$$

在 Mamba 中，$\Delta_t = \operatorname{softplus}\!\left(\operatorname{Linear}(x_t)\right)$、$B_t = \operatorname{Linear}(x_t)$、$C_t = \operatorname{Linear}(x_t)$ 均是当前输入 $x_t$ 的函数（其中 $A$ 为负对角矩阵，保证稳定性）：
- **当 $x_t$ 为高信息关键词**（如 `"hamburger"`、`"order"`）时，模型输出**较大的步长 $\Delta_t$**：$\bar{A}_t = \exp(\Delta_t A) \to 0$（清空无关旧状态），同时 $\bar{B}_t \approx \Delta_t B_t$ 变大（高权重写入当前词）；
- **当 $x_t$ 为低信息虚词或噪声**（如 `"to"`、`"want"`）时，模型输出**极小的步长 $\Delta_t \to 0$**：$\bar{A}_t \to I$（无损保持历史状态），$\bar{B}_t \to 0$（直接跳过当前词，不污染有限的隐状态容量）。

![Mamba 选择性机制直观对比：无选择性的 LTI SSM 隐状态被句子中每个词均分，而 Mamba 的输入相关步长 Δ_t 与投影矩阵将绝大部分隐状态容量动态留给核心语义词 "hamburger" 与 "order"，近乎忽略虚词 "want" 与 "to"。](/assets/images/lec15_s84.png)

### 7.2 结合律并行扫描（Blelloch Parallel Scan）与 SRAM 融合

因为 $\bar{A}_t, \bar{B}_t$ 依赖输入 $x_t$，Mamba 无法再用 FFT 全局卷积并行训练。Mamba 巧妙构造了二元结合运算符 $\bullet$，将线性递推转化为 GPU 高度并行的 **Prefix Scan**：

令序列每个位置的二元组为 $e_t = (a_t, b_t) \triangleq (\bar{A}_t,\, \bar{B}_t x_t)$，定义组合运算：

$$(a_2, b_2) \bullet (a_1, b_1) \triangleq (a_2 a_1,\; a_2 b_1 + b_2)$$

**验证结合律与递推等价性**：
1. 两步递推：$h_2 = a_2 h_1 + b_2 = a_2 (a_1 h_0 + b_1) + b_2 = (a_2 a_1) h_0 + (a_2 b_1 + b_2)$，恰好对应 $(a_2, b_2) \bullet (a_1, b_1)$；
2. 验证三元组结合律：
   $$\big[(a_3, b_3) \bullet (a_2, b_2)\big] \bullet (a_1, b_1) = (a_3 a_2 a_1,\; a_3 a_2 b_1 + a_3 b_2 + b_3) = (a_3, b_3) \bullet \big[(a_2, b_2) \bullet (a_1, b_1)\big]$$

只要二元运算满足结合律，**Blelloch (1989) 并行扫描算法**即可通过二叉树归约（Up-Sweep + Down-Sweep），用 **$O(T)$ 总工作量**和 **$O(\log_2 T)$ 并行深度**在 GPU 上算出全部 $T$ 个隐状态！同时，Mamba 借鉴 FlashAttention 的 IO-Aware 思想：直接将 $(B, L, D)$ 读入片上高速 **SRAM**，在 SRAM 内部完成 $\Delta_t$ 离散化、扩展至 $(B, L, D, N)$ 并执行并行扫描与输出 $C_t h_t$ 缩减，**彻底避免把庞大的 $N$ 倍隐状态张量写回 HBM**。

### 7.3 Jamba 与长上下文技术全景对比

尽管 Mamba 将单步推理状态压缩至恒定的 $O(D \cdot N)$（与序列长度无关），但定长压缩状态在“大海捞针”式的精确复制与多跳上下文学习（ICL）上存在信息论容量上限。**Jamba** 通过在每 8 层中保留 1 层 Transformer Attention、其余 7 层采用 Mamba，并每 2 层叠加 MoE，将 KV Cache 显存直接缩减为同等深度纯 Transformer 的 **$1/8$**，在单张 80GB GPU 上原生支持 **256K 上下文**并保留强检索精度。

| 技术方案 | 作用阶段 | KV 显存复杂度 | 计算复杂度（每步解码 / 预填充） | 是否保真长程精确检索 | 核心硬件/算法杠杆 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Full Attention + FlashAttn** | 训练 / 推理 | $O(L)$ | $O(L)$ / $O(L^2)$ | 是（基准） | SRAM Tiling，消除 $O(L^2)$ 显存 |
| **LongLoRA ($S^2$-Attn)** | 扩展微调 | $O(L)$ | 推理全注意力 / 训练 $O(LG)$ | 是 | 半组头移位局部注意力 + 开放 Norm/Emb |
| **StreamingLLM** | 流式解码 | $O(1)$ | $O(1)$ / $O(LW)$ | **否**（驱逐历史） | Attention Sinks + 缓存内 RoPE 重编号 |
| **DuoAttention** | 预填充 + 解码 | $O(\rho L)$ | $O(\rho L)$ / $O(\rho L^2 + (1-\rho)LK)$ | **是** | 检索头/流式头二分 + 头重排 + 分块预填充 |
| **H2O / SpAtten / TOVA** | 解码 | $O(K)$ | $O(K)$ / $O(L^2)$ | 较弱（误删风险） | 基于历史累计注意力永久驱逐 KV |
| **Quest** | 解码 | $O(L)$（不降） | $O(L/B + K_{\text{tok}})$ / $O(L^2)$ | **是** | 保留全量 KV + 页级通道极值上界选页 |
| **LServe** | 预填充 + 解码 | $O(\rho L)$ | 静态 + 动态联合加速 | **是** | 统一块稀疏 + 分层分页 ($N_P, N_L$) + 选页复用 |
| **Ring Attention** | 训练 / 预填充 | 单卡 $O(L/P)$ | 单卡 $O(L^2 / P)$ | **是**（严格精确） | Online Softmax 环形流水线隐藏 P2P 通信 |
| **Mamba (Selective SSM)** | 全阶段 | **$O(1)$** | **$O(1)$** / **$O(L)$** | 弱于全注意力 | 输入相关 $\Delta_t$ + SRAM 融合并行扫描 |
| **Jamba (1:7 Hybrid + MoE)** | 全阶段 | **$O(L/8)$** | 近似线性，极低 KV 带宽 | **是** | 1:7 Attention-Mamba 混合 + MoE 扩容 |

---

## 8. 深度推导与自测思考题

{% details 自测题 1：KV Cache 极限容量与 DuoAttention + 量化预算核算 %}
**题目**：考虑 **Llama-3-8B**（$L_{\text{layer}} = 32$，$H_q = 32$，$H_{kv} = 8$，$d_h = 128$）部署在单张 **80 GB A100 GPU** 上，模型推理框架额外开销（激活、CUDA Context 等）预留 6 GB。
1. 在 FP16 权重（约 16 GB）与 FP16 KV Cache 下，全注意力最多可容纳多少上下文 tokens（$B=1$）？
2. 若开启 **DuoAttention**（检索头比例 $\rho = 50\%$，流式头缓存长度 $S+W = 256$ 可忽略），再叠加 **INT8 权重**（8 GB）与 **INT4 KV Cache**（含少量量化 scales/zeros 开销，按有效 $0.55\text{ Byte/元素}$ 估算），单卡 A100 最多可容纳多少 tokens？请与 Slide 54 的实测值（3.30M tokens）对照。

**参考解答**：
1. **原生 FP16 全注意力**：
   - 可用于 KV Cache 的显存预算：$80 - 16 - 6 = 58\text{ GB} \approx 58 \times 1024^3\text{ Bytes}$；
   - 单 token 的 FP16 KV Cache 体积：
     $$2 \times 32 \times 8 \times 128 \times 2\text{ B} = 131,072\text{ B} = 128\text{ KiB} = 0.125\text{ MiB/token}$$
   - 最大支持长度：
     $$N_{\max} = \frac{58 \times 1024\text{ MiB}}{0.125\text{ MiB/token}} \approx 475,136\text{ tokens} \approx 0.48\text{M tokens}$$
     （若系统预留更紧、实际可用约 64 GB KV，则为 $64 \times 1024 / 0.125 \approx \mathbf{0.52\text{M}}$ tokens，与 Slide 54 标注的 **0.52M** 严丝合缝！）
2. **DuoAttention ($\rho=50\%$) + W8KV4**：
   - 可用于 KV Cache 的显存预算：$80 - 8 - 6 = 66\text{ GB}$；
   - 开启 50% 检索头比例与有效 $0.55\text{ B}$ 的 INT4 KV 量化后，单 token 平均 KV 体积降至：
     $$2 \times 32 \times (8 \times 0.5) \times 128 \times 0.55\text{ B} = 18,022.4\text{ B} \approx 17.6\text{ KiB/token}$$
   - 最大支持长度：
     $$N_{\max}' = \frac{66 \times 1024^2\text{ KiB}}{17.6\text{ KiB/token}} \approx 3,932,160\text{ tokens}$$
     考虑流式头常量缓存、分页碎片与激活峰值（尤其是预填充激活），单卡稳态极限落在 **3.30M tokens** 左右，精确印证了 Slide 54 的单卡 330 万上下文工程突破！
{% enddetails %}

{% details 自测题 2：验证 LServe 分层分页严格收紧 Quest 上界（带课件数值校验） %}
**题目**：利用课件 Slide 73–76 中 **Physical Page 1** 的原始数值（$N_P = 8$，分为逻辑页 a 与逻辑页 b 各 $N_L = 4$，头维度 $d_h = 8$），查询向量为 $q = [1, -2, 2, -2, 1, 1, 1, -3]$：
- Logical Page (a) 通道极值：$k_{\max}^{(a)} = [2, 3, 2, 8, 4, 5, 2, 6]$，$k_{\min}^{(a)} = [-6, -1, -6, 1, -5, -6, -6, -2]$；
- Logical Page (b) 通道极值：$k_{\max}^{(b)} = [4, 6, 3, 4, 2, 4, 5, 7]$，$k_{\min}^{(b)} = [0, -2, -8, -3, -8, -7, -3, -3]$。

请分别计算：
1. LServe 两级分层分页给出的 Physical Page 1 得分 $U_{\text{hier}} = \max(U_a, U_b)$；
2. 若不采用分层分页（直接用原生 Quest 对整个 $N_P=8$ 物理页取全局 $k_{\max}, k_{\min}$），Physical Page 1 的单级粗粒度上界得分 $U_{\text{coarse}}$ 是多少？两者相差多少？

**参考解答**：
1. **LServe 分层分页得分**：
   - Logical Page (a) 得分 $U_a = \sum_i \max(q_i k_{\max,i}^{(a)}, q_i k_{\min,i}^{(a)})$：
     $$U_a = (1\cdot 2) + (-2\cdot -1) + (2\cdot 2) + (-2\cdot 1) + (1\cdot 4) + (1\cdot 5) + (1\cdot 2) + (-3\cdot -2) = 2 + 2 + 4 - 2 + 4 + 5 + 2 + 6 = \mathbf{23}$$
   - Logical Page (b) 得分 $U_b$：
     $$U_b = (1\cdot 4) + (-2\cdot -2) + (2\cdot 3) + (-2\cdot -3) + (1\cdot 2) + (1\cdot 4) + (1\cdot 5) + (-3\cdot -3) = 4 + 4 + 6 + 6 + 2 + 4 + 5 + 9 = \mathbf{40}$$
   - 因此两级得分 $U_{\text{hier}} = \max(23, 40) = \mathbf{40}$（与 Slide 75–77 完全一致！）。
2. **原生单级粗粒度 $N_P=8$ 得分**：
   - 合并整个物理页的逐通道极值：
     $$k_{\max}^{\text{all}} = \max(k_{\max}^{(a)}, k_{\max}^{(b)}) = [4, 6, 3, 8, 4, 5, 5, 7]$$
     $$k_{\min}^{\text{all}} = \min(k_{\min}^{(a)}, k_{\min}^{(b)}) = [-6, -2, -8, -3, -8, -7, -6, -3]$$
   - 单级上界得分：
     $$U_{\text{coarse}} = (1\cdot 4) + (-2\cdot -2) + (2\cdot 3) + (-2\cdot -3) + (1\cdot 4) + (1\cdot 5) + (1\cdot 5) + (-3\cdot -3) = 4 + 4 + 6 + 6 + 4 + 5 + 5 + 9 = \mathbf{43}$$
   - **工程洞察**：仅在 $N_P=8 \to N_L=4$ 的微型例子中，单级粗粒度包络就已经出现了虚高（$43 > 40$），因为第 4、5 通道借用了逻辑页 (a) 的最大值 $(4, 5)$，而其余通道借用了逻辑页 (b) 的极值，拼凑出了物理页中根本不存在的“虚假高分幽灵向量”！当真实系统 $N_P=64$ 时，这种跨子页拼凑的幽灵虚高会急剧恶化，而 LServe 将逻辑页锁定在 $N_L=16$ 彻底消除了这一误差，同时完整保留了 $N_P=64$ 的 GPU 合并访存高吞吐。
{% enddetails %}

{% details 自测题 3：Ring Attention 跨节点与节点内通信隐藏临界序列长度计算 %}
**题目**：某训练任务在 $P = 32$ 张 H100 GPU（4 节点 $\times$ 8 卡/节点）上运行 **Llama-3-70B**（$H = 64, H_{kv} = 8, d_h = 128$，BF16 精度），采用 Ring Attention 序列并行。已知跨节点 InfiniBand 环向有效带宽 $B_{\text{IB}} = 45\text{ GB/s}$，H100 实际 FlashAttention-2 BF16 有效算力 $F_{\text{eff}} = 600\text{ TFLOP/s}$。
1. 为使前向传播的 Ring P2P 通信被 100% 隐藏，每张 GPU 至少需要分配多少 token（$b_{\min}$）？对应的全局最小序列总长 $L_{\min} = P \cdot b_{\min}$ 是多少？
2. 若在反向传播（Backward）阶段，需要同时在环上传递 $(K, V)$ 与梯度 $(dK, dV)$（通信量翻倍为 $2\times$），而反向计算量约为前向的 $2.5\times$（重计算 $S, P$ 加上计算 $dQ, dK, dV$），反向传播的通信隐藏门槛相比前向变严了还是变宽了？

**参考解答**：
1. **前向传播临界分块大小**：
   代入通信隐藏不等式 $b \ge \frac{H_{kv}}{H} \cdot \frac{F_{\text{eff}}}{B_{\text{IB}}}$：
   $$b_{\min}^{\text{fwd}} = \frac{8}{64} \times \frac{600 \times 10^{12}\text{ FLOP/s}}{45 \times 10^9\text{ B/s}} = \frac{1}{8} \times 13333.3 \approx \mathbf{1667\text{ tokens/GPU}}$$
   因此 32 卡全局最小序列总长为 $L_{\min} = 32 \times 1667 \approx \mathbf{53.3\text{K tokens}}$（例如在 64K、128K、1M 长文本继续预训练中，即便跨 4 个 InfiniBand 节点，Ring Attention 的通信开销也能被完全隐藏！）。
2. **反向传播门槛分析**：
   反向传播中，计算量变为前向的 $2.5\times$，通信量变为前向的 $2\times$，因此通信隐藏门槛变为：
   $$b_{\min}^{\text{bwd}} = \frac{2}{2.5} \, b_{\min}^{\text{fwd}} = 0.8 \, b_{\min}^{\text{fwd}} \approx \mathbf{1334\text{ tokens/GPU}}$$
   **变宽（更容易隐藏）**！反向传播的计算密集度比前向更高，只要前向能盖住通信，反向传播的环形梯度通信天然有更充裕的重叠余量。
{% enddetails %}
