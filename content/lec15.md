本讲（MIT 6.5940 Lecture 15: Long-Context LLM，主讲人 Song Han，原始幻灯片共 88 页）系统讲授长上下文大语言模型（Long-Context LLM）从上下文长度外推微调、长上下文评测方法、高效稀疏注意力与系统协同优化，到超越 Transformer 架构的状态空间模型与混合架构的完整技术栈。全讲围绕四个核心模块展开：**上下文扩展（RoPE 与 LongLoRA）**、**长上下文评测（Lost-in-the-Middle、NIAH 与 LongBench）**、**高效注意力机制与推理系统（KV Cache、StreamingLLM、DuoAttention、Quest 与 LServe）**，以及**超越 Transformer 的序列建模架构（Mamba 与 Jamba）**。

---

## 1. 上下文扩展（Context Extension）

### 1.1 回顾：旋转位置编码（RoPE）与位置插值

**旋转位置编码（Rotary Positional Embedding, RoPE）**（Su et al., 2021, *RoFormer*）是目前主流开源大语言模型（如 LLaMA 系列）广泛采用的相对位置编码实现方案。其核心思想是在二维平面中对特征向量施加与位置相关的旋转变换：

- 将维度为 $d$ 的嵌入向量拆分为 $d/2$ 个二维坐标对，每一对视为复平面上的一个二维向量；
- 根据 token 所处的绝对位置 $m$，对第 $i$ 个二维子空间施加旋转角 $m\theta_i$（其中频率基数通常取 $\theta_i = 10000^{-2i/d}$，需足够大的基数以区分更多 token）：

$$\mathbf{R}_{\Theta, m}^d \mathbf{x} = \begin{pmatrix} \cos m\theta_0 & -\sin m\theta_0 & 0 & 0 & \cdots & 0 & 0 \\ \sin m\theta_0 & \cos m\theta_0 & 0 & 0 & \cdots & 0 & 0 \\ 0 & 0 & \cos m\theta_1 & -\sin m\theta_1 & \cdots & 0 & 0 \\ 0 & 0 & \sin m\theta_1 & \cos m\theta_1 & \cdots & 0 & 0 \\ \vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\ 0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d/2-1} & -\sin m\theta_{d/2-1} \\ 0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d/2-1} & \cos m\theta_{d/2-1} \end{pmatrix} \begin{pmatrix} x_0 \\ x_1 \\ x_2 \\ x_3 \\ \vdots \\ x_{d-2} \\ x_{d-1} \end{pmatrix}$$

- **相对位置性质**：两个复向量内积的相位角等于它们相位角之差，因此经过旋转后的 Query（位于 $m$）与 Key（位于 $n$）做内积时，结果仅依赖于相对位置差 $m - n$：
  $$\langle \mathbf{R}_{\Theta, m}^d \mathbf{q}, \mathbf{R}_{\Theta, n}^d \mathbf{k} \rangle = \mathbf{q}^\top \mathbf{R}_{\Theta, n-m}^d \mathbf{k}$$

**RoPE 的核心优势：扩展上下文窗口（Position Interpolation）**（Chen et al., 2023）：

- 预训练阶段 LLM 通常受限于固定的上下文窗口（例如 LLaMA 为 2K、Llama-2 为 4K、早期 GPT-4 为 8K）。当输入长度超出预训练上限时（例如 $m \in [0, 2048 \times 2)$ 仍使用原始 $\theta'_i = \theta_i$），旋转角度落入未曾训练过的外推区域，模型性能会直接崩溃（$\times$）。
- 通过**位置插值（Position Interpolation）**缩小旋转基频（例如令 $\theta'_i = \theta_i / 2$，或按扩展倍率 $s$ 令 $\theta'_i = \theta_i / s$），可将更长的位置索引 $m \in [0, 2048 \times 2)$ 压缩映射回预训练时已见过的相位区间内（$\checkmark$）。该方法可将 LLaMA 的上下文窗口从 2K 扩展至 32K。
- **工程要点**：通过位置插值扩展上下文长度后，LLM 通常需要经过进一步的微调（Fine-tuning）才能在新长度上恢复并建立稳定的长距离依赖能力。

---

### 1.2 LongLoRA：长上下文 LLM 的高效微调

在长上下文场景下扩展模型（相关工作包括 Focused Transformer [Tworkowski et al., NeurIPS 2023] 与 LongLoRA [Chen et al., 2023]）面临两个核心瓶颈：一方面，长序列全注意力（Full Attention）的 $O(L^2)$ 计算与显存开销极高；另一方面，标准 LoRA 在长上下文微调任务中与全参数微调（Full Fine-Tuning）之间存在明显的精度鸿沟。

**LongLoRA** 提出两项关键改进以实现高效且无损的长上下文扩展微调：

#### 1. 训练期移位稀疏注意力（Shifted Sparse Attention, $S^2$-Attn）

LongLoRA 在**训练阶段**使用移位稀疏注意力降低计算开销，在**推理阶段**无缝恢复标准**全注意力（Full Attention）**，不改变模型推理架构：

1. **Step 1 — 拆分注意力头（Split）**：将多头注意力中的所有 Head 沿通道维度均分为两组（Half heads）。
2. **Step 2 — 半组移位（Shift）**：对第一组头保持原始 token 顺序（Pattern 1，Attention w/o shift）；对第二组头将 token 序列循环平移**半个分组长度（Shift by half group）**（Pattern 2，Attention w/ shift）。
   - 例如，对于 8 个 token（`1, 2, 3, 4, 5, 6, 7, 8`）且分组大小为 4 时：Pattern 1 将其划分为局部组 `{1, 2, 3, 4}` 与 `{5, 6, 7, 8}`；Pattern 2 移位后重组为跨边界的分组（如 `3, 4, 5, 6` 与 `7, 8, 1, 2` 或按半组步长偏移），从而让不同分组之间在单层内实现信息交互。
3. **Step 3 — 重塑与分组计算（Reshape / Group）**：将每个分组视为独立的短序列并行执行局部自注意力计算。

**效率与效果**：
- 即使在已经使用 FlashAttention-2 的基础上，$S^2$-Attn 仍能进一步大幅节省长上下文微调的训练小时数；
- 相比其他高效稀疏注意力变体（如固定局部窗口或扩张注意力），$S^2$-Attn 在长上下文困惑度与下游检索任务上表现更优，且推理时可直接切换回 Full Attention。

#### 2. 增强版 LoRA（Enhanced LoRA）

实验表明，在长上下文微调时仅更新注意力投影层的低秩适配器（传统 LoRA）效果不佳。LongLoRA 将以下两类参数加入可训练集合：

- **输入嵌入层（Input Embedding）**：额外可训练参数量占比 **$< 2\%$**；
- **归一化层（Normalization Layers）**：额外可训练参数量占比 **$< 0.004\%$**。

在极低的额外显存和算力代价下，Enhanced LoRA 即可达到接近全参数微调的长上下文建模精度。

#### 3. LongLoRA 检索评测结果

在 **LongChat 主题检索（Topic Retrieval）** 与 **密钥检索（Passkey Retrieval）** 任务上的评测表明，LongLoRA 能够稳定支持微调后的目标长上下文窗口检索。

---

## 2. 长上下文大语言模型评测（Evaluation of Long-Context LLMs）

### 2.1 中间迷失现象（The Lost-in-the-Middle Phenomenon）

Liu et al. (2023) 在 *Lost in the Middle: How Language Models Use Long Contexts* 中揭示了长上下文 LLM 的关键缺陷：

- **核心挑战**：尽管现代语言模型能够接收极长的文本输入，但它们很难在整个长上下文中均匀、有效地利用关键信息。
- **U 形性能曲线（U-shaped Curve）**：模型的检索与问答准确率随相关信息在上下文中所处的位置呈现明显的 U 形分布：
  - 当关键信息位于上下文**开头（Primacy）**或**结尾（Recency）**时，模型准确率很高；
  - 当关键信息位于上下文**中部（Middle）**时，模型准确率显著下降。
- **核心洞见**：模型能够生成流畅的长上下文回复，并不等价于它真正有效地处理了长上下文中的所有信息。因此，必须构建严格的基准评测体系来度量和改进长上下文利用率。

### 2.2 长上下文基准：NIAH 与 LongBench

1. **大海捞针测试（Needle In A Haystack, NIAH）**（Greg Kamradt, `LLMTest_NeedleInAHaystack`）：
   - 将一句特定的关键信息（Needle，例如：*"The best thing in San Francisco is eating a sandwich and sitting in Dolores Park on a sunny day."*）插入到一篇超长背景文档（Haystack）的不同深度位置（0% 至 100% 文档深度）；
   - 在文档末尾向模型提问（例如：*"What is the best thing to do in San Francisco?"*），检验模型在不同上下文总长度与不同插入深度下的精确召回率，常以二维热力图直观呈现。
2. **LongBench**（Bai et al., ACL 2024）：
   - **提出动机**：仅依靠合成任务（如 NIAH 或 Passkey）评测长上下文能力，与真实世界应用场景存在差距。
   - **基准构成**：包含中英双语的 **21 个数据集**，涵盖 **6 大任务类型**（单文档问答、多文档问答、摘要生成、少样本学习、合成任务与代码补全等），支持超过 **13,000+ tokens** 的长上下文，并采用 F1、ROUGE 等自动化指标评测。
   - **核心发现**：
     - 缩放位置编码（Scaled Position Embeddings）等技术能切实提升模型的长上下文理解能力；
     - 外部检索（RAG）与上下文压缩虽有帮助，但效果仍不如原生面向长上下文设计与训练的模型。

---

## 3. 高效注意力机制与推理系统（Efficient Attention Mechanisms）

### 3.1 回顾：长上下文中的 KV Cache 内存瓶颈

在自回归解码阶段，为了避免重复计算历史 token 的 Key 和 Value，系统需要将每一层、每个注意力头的历史 KV 状态缓存在显存中。以 **Llama-2-70B（假设采用标准 MHA）** 为例（引自 Databricks LLM 推理性能工程最佳实践），FP16 精度下 KV Cache 的显存占用为：

$$\text{KV Cache 显存} = \underbrace{BS}_{\text{minibatch}} \times \underbrace{80}_{\text{layers}} \times \underbrace{64}_{\text{kv-heads}} \times \underbrace{128}_{n_{\text{embd}}} \times \underbrace{N}_{\text{length}} \times \underbrace{2}_{\text{K\&V}} \times \underbrace{2\text{ bytes}}_{\text{FP16}} = 2.5\text{ MB} \times BS \times N$$

典型配置下的 KV Cache 容量如下表所示：

| 批大小 ($BS$) | 序列长度 ($N$) | KV Cache 显存占用 | 硬件影响 |
| :---: | :---: | :---: | :--- |
| $1$ | $512$ | $1.25\text{ GB}$ | 单卡轻松容纳 |
| $1$ | $4096$ | $10\text{ GB}$ | 约相当于一篇学术论文长度 |
| $16$ | $4096$ | $160\text{ GB}$ | 仅 KV Cache 即需 **2 张 80GB H100 GPU** |
| $32$ | $2048$ | $160\text{ GB}$ | 已超过 70B FP16 模型权重本体（~140 GB） |
| $64$ | $2048$ | $320\text{ GB}$ | 远超模型权重，成为绝对显存瓶颈 |

可见，随着上下文长度 $N$ 和批大小 $BS$ 的增长，KV Cache 的体积会迅速超越模型参数本身的显存占用。

---

### 3.2 StreamingLLM 与注意力汇聚（Attention Sinks）

在多轮对话等流式应用（Streaming Applications）中，部署 LLM 面临两大难题：（1）解码阶段持续增长的显存消耗；（2）主流 LLM 无法泛化到超出预训练窗口的更长文本序列。

#### 窗口注意力的局限与其他基线的困境

一种直观的思路是**窗口注意力（Window Attention）**：仅缓存最近的 $L$ 个 token 的 KV 状态，使复杂度保持在 $O(TL)$。然而，实验发现一旦输入长度超过缓存窗口大小、**最初始的 token 被驱逐（Evicted）出 KV Cache，模型会瞬间崩溃**（Llama-2-7B 困惑度 PPL 飙升至 5158）。

![Window Attention 的崩溃边界与四种注意力策略在 Llama-2-7B 上的 log PPL 对比：左图示出 Window Attention 驱逐初始 token 后 PPL 飙升至 5158，右图横轴为输入长度（0K–20K），纵轴为 log PPL，展示 Dense Attention 在超过预训练长度（约 4K）后崩溃，Window Attention 在超过 KV Cache 容量后立刻崩溃，而 StreamingLLM 与带重计算的滑动窗口基线均保持平稳低困惑度。](/assets/images/lec15_s26.png)

将三种传统策略与 StreamingLLM 并列对比（Slide 27 & 31）：

| 方法 | 计算复杂度 | Llama-2-7B 困惑度 (PPL) | 核心问题 / 特点 |
| :--- | :---: | :---: | :--- |
| **(a) Dense Attention** | $O(T^2)$ | $5641$ | 超出预训练上下文窗口后崩溃，长文本效率与效果极差 |
| **(b) Window Attention** | $O(TL)$ | $5158$ | 初始 token 一旦被驱逐，模型立即崩溃 |
| **(c) Sliding Window w/ Re-computation** | $O(TL^2)$ | $5.43$ | 每生成一个新 token 都需重算窗口内全部 KV，计算开销极大 |
| **(d) StreamingLLM (Ours)** | $O(TL)$ | **$5.40$** | 保留初始 Attention Sinks + 滚动局部窗口，高效且无限稳定 |

#### 注意力汇聚（Attention Sink）现象及其成因

- **现象定义**：序列最开始的若干 token 会获得不成比例的极高注意力分数，即便它们在语义上并不重要（该现象早在 MIT HAN Lab 的 **SpAtten** [HPCA'21] 项目中即被观测到，但直到 2023 年才得以彻底解释）。这种无视语义相关性、大量吸收注意力权重的 token 被称为 **Attention Sink**。
- **成因解析**：
  1. **Softmax 归一化约束**：Softmax 强制所有上下文 token 的注意力权重之和必须严格等于 $1$。当当前查询 token 与历史上下文没有强语义匹配时，模型必须将多余的注意力概率质量“倾倒”到某些固定 token 上；
  2. **自回归因果可见性**：在自回归语言建模中，最初始的 token 对后续**所有** token 都是可见的，因此在整个训练过程中最容易演化为稳定的“概率垃圾桶 / 汇聚点”。
- **位置 vs. 语义对照实验**：将初始 token 替换为 4 个无实际语义的换行符 `"\n"`，模型困惑度依然能够完全恢复！这证明初始 token 成为 Attention Sink 归因于其**绝对起始位置**，而非语义内容。

#### StreamingLLM 核心机制与位置编码重分配

- **核心思想**：在不进行任何额外训练的情况下，同时保留**最初始若干个 Attention Sink token 的 KV 状态**与**最近 $L$ 个 token 的滚动窗口（Rolling KV Cache）**，丢弃中间被驱逐的 token。
- **关键工程细节——缓存内位置编码重分配（Positional Encoding Assignment，Slide 32）**：
  - 在为当前 KV Cache 中的 token 施加 RoPE 时，必须使用它们**在 KV Cache 中的连续槽位索引**（例如始终分配为 `0, 1, 2, 3, 4, 5, 6, 7`），而**不是**它们在原始超长文本中的绝对位置（如 `0, 1, 2, 3, 6, 7, 8, 9`）。这保证了所有相对距离始终落在预训练窗口范围内。

#### 实验结果、单 Sink 预训练与推广

- **超长流式稳定性**：借助 StreamingLLM，Llama-2、MPT、Falcon 与 Pythia 等主流模型家族均可稳定建模长达 **400 万（4M）tokens** 的流式文本，困惑度与带重计算的滑动窗口基线持平。
- **推理加速**：相比需要每步窗口重算的基线，StreamingLLM 实现高达 **22.2× 的解码加速**。
- **Sink 数量消融与专用 Sink Token 预训练**：
  - 消融实验表明，对原生预训练模型而言，保留 **4 个 Attention Sinks** 通常即可完全恢复困惑度；
  - 若在预训练阶段为所有训练样本的开头显式添加一个可学习的专用 **Attention Sink Token**，微调/预训练完成后推理时仅需保留这 **1 个** 专用 Sink Token 即可维持稳定的流式性能。
- **其他 Transformer 架构中的 Attention Sinks**（Slide 38）：
  - **ViT**（*Vision Transformers Need Registers*）：Attention Sinks 会自发涌现在低语义的背景像素补丁（Background Pixels）上；
  - **BERT**：Attention Sinks 集中在句尾的 `[SEP]` token 上。
- **局限性反思（Slide 39）**：**持续不断对话（Non-stop chatting）$\neq$ 无限上下文记忆（Infinite context）**。被 StreamingLLM 驱逐出滚动窗口的早期 token 将无法再被关注。如何既大幅压缩 KV Cache 又完整保留长程检索能力？这引出了下一节的 **DuoAttention**。

---

### 3.3 DuoAttention：检索头（Retrieval Heads）与流式头（Streaming Heads）

在长文档总结和长视频理解等多模态任务中（例如一张 $224 \times 224$ 图像占 256 tokens，1 小时 1 FPS 视频高达 **100 万 tokens**，参见 LongVILA），长上下文部署面临严重的内存与延迟挑战：
- 以 Llama-3-8B（GQA）在 1M 上下文解码为例，全注意力 KV Cache 需消耗 **137 GB 显存**（在单张 80GB GPU 上直接 OOM），且单步解码延迟随上下文线性增长至 **92 ms/token**；
- 传统的全头统一 KV Cache 压缩方法会严重破坏模型的长上下文召回能力。

#### 核心发现：注意力头的两极分化（Retrieval Heads vs. Streaming Heads）

Xiao et al. (2024) 提出 **DuoAttention**，其核心洞见在于：**模型中并非所有注意力头都需要对全部历史上下文维持全量 KV Cache**。注意力头天然分化为两类：

- **检索头（Retrieval Heads）**（如 Layer 15 Head 12、Layer 8 Head 4/25、Layer 9 Head 8）：负责捕获序列早期与当前查询语义高度相关的关键 token，必须保留**全量 KV Cache（Full Attention）**；压缩其 KV Cache 会导致精度断崖式下跌。
- **流式头（Streaming Heads）**（如 Layer 10 Head 11、Layer 6 Head 5/27、Layer 12 Head 7）：注意力权重几乎完全集中在**初始 Attention Sinks** 和**局部最近 token**上，只需极小的常数长度 KV Cache；压缩其 KV Cache 对模型精度几乎无影响。

![DuoAttention 检索头与流式头的注意力模式对比及消融曲线：左侧热力图显示 Retrieval Head（Layer 15 Head 12）在回答 "What is the best fruit" 时精准回溯关注早期的 "best fruit" 与 "orange"；中间热力图显示 Streaming Head（Layer 10 Head 11）几乎只关注首列 Attention Sink 与主对角线局部窗口；右侧折线图表明优先将 Streaming Head 转为流式注意力在 70% 比例下仍保持近 100% 精度，而优先压缩 Retrieval Head 在仅 20% 比例时精度即跌至近 0%。](/assets/images/lec15_s44.png)

#### 基于优化的检索头识别算法（Optimization-Based Identification）

如何精准区分哪些头是检索头、哪些是流式头？DuoAttention 为每一层 $i$、每一个注意力头 $j$ 分配一个可训练门控参数 $\alpha_{i,j} \in [0, 1]$，将全注意力与流式注意力输出线性混合：

$$\text{attn}_{i,j} = \alpha_{i,j} \cdot \text{full\_attn} + (1 - \alpha_{i,j}) \cdot \text{streaming\_attn}$$

其中：

$$\text{full\_attn} = \text{softmax}(QK^\top \odot M_{\text{causal}})V, \qquad \text{streaming\_attn} = \text{softmax}(QK^\top \odot M_{\text{streaming}})V$$

训练目标由**输出隐状态蒸馏损失**与 **$L_1$ 稀疏正则项**组成（模型原始权重全部冻结，仅优化门控值 $\alpha$）：

$$\mathcal{L}_{\text{distill}} = \frac{1}{N} \sum_{i=1}^{N} \sum_{j=T-l+1}^{T} \left( H_{\text{full}}^{(i)}[j] - H_{\text{mixed}}^{(i)}[j] \right)^2$$

$$\mathcal{L}_{\text{reg}} = \sum_{i=1}^{L} \sum_{j=1}^{H} |\alpha_{i,j}|, \qquad \mathcal{L} = \mathcal{L}_{\text{distill}} + \lambda \mathcal{L}_{\text{reg}}$$

- **合成检索训练数据（Slide 47）**：在超长故事文本中嵌入 10 段长度各为 32 词的随机密钥（Passkeys），在文末要求模型依次复述这 10 段密钥，并仅在最后的密钥复述区段（长度为 $l$）计算蒸馏损失 $\mathcal{L}_{\text{distill}}$，从而专门凸显负责长程检索的注意力头。
- **极低训练开销**：仅需优化约 ~1K 个标量门控参数（例如 Llama-2-7B 为 $32\text{ 层} \times 32\text{ 头} = 1024$ 个参数），在 8 张 A100 GPU 上数小时内即可完成。

#### 部署优化：二值化、头重排与分块预填充（Chunked Pre-filling）

1. **门控二值化（Binarizing Attention）**：部署时根据阈值 $\tau$ 将训练好的 $\alpha$ 二值化：$\alpha > \tau$ 判定为检索头（使用 Full Attention 与全量 KV Cache），$\alpha \le \tau$ 判定为流式头（使用 Streaming Attention 与常数长度 KV Cache）。
2. **注意力头重排（Reordering Attention Heads）**：离线重排每一层的投影权重顺序，将所有检索头聚为一簇、所有流式头聚为另一簇。推理时即可通过连续切片（Slicing）和拼接（Concatenation）分别操作两类 KV Cache，消除非连续访存与 Gather/Scatter 开销。

![DuoAttention 部署期门控二值化与注意力头聚类重排：左侧为推理部署路由图，根据门控阈值判断为 Full Attention（检索头）或 Streaming Attention（流式头）；右侧展示 Llama-2-7B、Mistral-7B、Llama-3-8B 与 Llama-3-70B 各层各头训练所得的门控值热力图（红色高值代表检索头，蓝色低值代表流式头）。](/assets/images/lec15_s48.png)

3. **解码与分块预填充（Chunked Pre-filling，Slide 49）**：
   - **解码阶段**：系统维护两份独立的 KV Cache（检索头全量缓存、流式头仅存 Sink + Recent 常数缓存）。每步将 $Q, K, V$ 按头簇拆分后分别计算，最后拼接输出进入输出投影层；
   - **分块预填充阶段**：将长度为 $L$ 的超长提示词切分为固定大小 $K$ 的连续分块（Chunks）。对流式头而言，每处理完一个分块即丢弃中间旧 KV、仅保留 Sink 与最近局部窗口，从而将流式头预填充的**时间复杂度从 $O(L^2)$ 降至 $O(LK)$**，**显存复杂度从 $O(L)$ 降至 $O(K)$**。

#### 评测与性能收益（Slides 50–54）

- **精度保持**：在长上下文基准（NIAH、LongBench）以及短上下文通用基准（MBPP、MMLU、MT-Bench）上，DuoAttention 均保持与全注意力几乎一致的精度，不损害模型通用能力。
- **解码阶段收益（Slide 52）**：
  - 显存降低最高达 **2.45×（MHA，如 Llama-2-7B 25% 检索头）** 与 **1.65×（GQA，如 Llama-3-8B 50% 检索头）**；
  - 解码延迟加速最高达 **2.13×（MHA）** 与 **1.5×（GQA）**；例如 Llama-3-8B 在 1M 上下文下显存由 137 GB（OOM）降至 **76 GB**，单 token 延迟由 92 ms 降至 **55 ms**；Llama-2-7B 在 200K 上下文下显存由 110 GB（OOM）降至 **39 GB**，延迟由 75 ms 降至 **30 ms**。
- **预填充阶段收益（Slide 53）**：
  - 预填充延迟降低最高达 **1.73×（MHA，100K 上下文）** 与 **1.63×（GQA，320K 上下文）**；
  - 预填充显存降低最高达 **2.38×（MHA）** 与 **1.53×（GQA）**。
- **结合量化冲击单卡极限（Slide 54）**：在单张 80GB A100 GPU 上，原生全注意力最大支持 **0.52M tokens**；开启 DuoAttention 后提升至 **1.84M tokens**；进一步叠加 **8-bit 权重量化 + 4-bit KV Cache 量化** 后，单卡即可支撑高达 **3.30M（330 万）tokens** 的上下文！

---

### 3.4 Quest：查询感知稀疏注意力（Query-Aware Sparsity）

#### 既往永久驱逐类方法的局限

以 **SpAtten**（HPCA'21，根据历史累计注意力分数剪枝 token）以及 TOVA 等为代表的 KV Cache 压缩方法，依据历史或当前状态永久丢弃部分 KV。然而：
- **Token 的重要性是动态的且高度依赖于当前查询向量 $Q$**（Slide 57–58）。
- 举例：在前文语境中，token `'B'` 对之前的所有查询都不重要（累计历史注意力分数极低），但当生成到结尾的查询词 `'is'` 时，`'B'` 骤然成为最关键的召回目标。若之前基于历史分数将其永久驱逐，模型将不可逆地丢失关键信息。

#### Quest 核心思想：保留全量 KV，按页动态估算上界

**Quest**（Tang et al., ICML 2024）改变思路：**保留显存中的全部 KV Cache 不做永久丢弃**，而是将 KV Cache 组织为固定大小的**页（Pages）**。在每次解码访存成为瓶颈时，通过轻量级的**查询感知（Query-Aware）上界估算**，动态挑出最重要的常数个 Top-$K$ 页面加载到片上计算，从而大幅削减 HBM 带宽搬运量。

- **页内注意力上界估算（Slide 60）**：为了不遗漏关键 token，理想情况下应选中包含最高注意力权重 token 的页面。Quest 为每个页面维护每个通道维度的极值统计量（$k_{\max}[i]$ 与 $k_{\min}[i]$），并利用逐通道最大乘积和作为页内最高内积的上界近似：
  $$\max_{k \in \text{Page}} (q \cdot k) \le \sum_{i=1}^{d} \max\left(q[i] \cdot k_{\max}[i],\; q[i] \cdot k_{\min}[i]\right)$$
  该上界计算仅需读取极小的页级元数据，选出 Top-$K$ 页面后再对选中页面执行精确注意力计算。

#### Quest 精度与效率评测（Slides 61–67）

- **NIAH 检索（Slide 61）**：在 10K 长度的 LongChat-7b-v1.5-32k（仅用 64 token 预算）以及 100K 长度的 Yarn-Llama-2-7b-128k（仅用 1024 token 预算，约占总序列 **1%**）的密钥检索测试中，Quest 均达到近乎 100% 的召回精度。
- **超长语言建模与 LongBench（Slides 62–64）**：在 PG19 上紧密贴合全量 KV 缓存困惑度；在 LongBench 六大任务（NarrativeQA、Qasper、MultiFieldQA、HotpotQA、GovReport、TriviaQA）上，Quest 仅用 **2K token 预算** 即可匹配 Full KV Cache，而其他驱逐类基线即便分配更大预算仍有显著掉点。
- **自注意力与端到端延迟加速（Slides 65–67）**：
  - **自注意力耗时拆解（Criticality Estimation + Top-K Filtering + Approximate Attention）**：在所有序列长度下显著超越 FlashInfer，32K 长度、2048 预算下实现最高 **7.03×**（不同配置下 8K 1.69×、16K 2.92×、32K 4.86×–7.03×）的自注意力算子加速；
  - **端到端解码延迟**：序列长度从 8K 增至 32K 时，Quest 延迟几乎保持平坦。在 30K–32K 长度、2048 预算下，FP16 权重推理加速 **1.74×**（36.8 ms $\to$ 20.7 ms），配合 4-bit AWQ 权重量化后端到端加速达 **2.23×**（29.6 ms $\to$ 12.8 ms）；
  - **同等无损精度下的效率对比（Slide 67）**：在 LongBench 上为达到无损精度，TOVA 等基线几乎需要接近全量的 KV Cache（5K–24K tokens），而 Quest 仅需 512–5120 tokens，因此在同等无损精度下比基线快 **3.8×–4.54×**。

---

### 3.5 LServe：统一长上下文稀疏注意力推理系统

**LServe**（Yang et al., MLSys 2025）指出，以往的稀疏注意力方法各自为政，只能优化单一维度：
- MInference 仅加速预填充（Prefilling Dynamic Sparsity）；
- Quest 仅加速解码（Decoding Dynamic Sparsity）；
- DuoAttention 仅利用静态稀疏（Static Sparsity）节省显存与算力；
- KV Cache 量化仅压缩存储带宽。

LServe 构建了一个**统一稀疏注意力推理与内存管理系统**，将**静态稀疏（Streaming Heads）**、**动态稀疏（Page Pruning）**与**量化**统一到 GPU 友好的 **Block-Sparse Attention（块稀疏注意力）**抽象中，在预填充速度、解码速度与显存节省三个维度上同时取得最优。

#### 1. 统一混合块稀疏注意力与系统数据流（Slides 70–71）

- **统一块稀疏抽象**：所有稀疏模式均表达为块级掩码组合：
  - **(a) 通用块稀疏**：Sink Blocks + Local Blocks + 动态选中的 Contextual History Pages；
  - **(b) 流式块稀疏（Streaming）**：仅保留 Sink Blocks 与 Local Blocks（预填充并行、解码串行）；
  - **(c) 动态页剪枝（Page Pruning）**：解码时动态跳过非关键页面。
- **双路径融合算子与分级页表**：
  - 预填充与解码均使用定制的 **Fused Sparse Attention Kernel**；
  - 显存页表分离为 **Dense Head Page Table**（维护完整逻辑块到物理块地址映射，以及 `K_stats` 极值和量化 Scales & Zeros）与 **Streaming Head Page Table**（仅映射 Sink & Local 物理页）。

#### 2. 分层分页系统（Hierarchical Paging System，Slides 72–77）

- **页大小两难困境（Page Size Dilemma）**：增大物理页尺寸 $N_P$（如从 16 增至 64）可显著提高 GPU 访存合并度与解码吞吐，但会导致页内通道极值 $k_{\max}/k_{\min}$ 的包络过于宽松，稀疏选页精度随 $N_P$ 增大而明显退化（Slide 72 NIAH 热力图在 $N_P=64$ 时出现大量红区）。
- **核心解法——解耦物理页大小（$N_P$）与逻辑页大小（$N_L$）**：
  - 采用**两级选页算法（2-level selection）**：物理显存仍按较大的 $N_P$（如 64）组织以换取高吞吐；算法层面将每个物理页细分为若干较小的逻辑页（如 $N_L=16$），分别为每个逻辑页维护细粒度通道统计量 $(k_{\max}, k_{\min})$；
  - 计算当前查询 $q$ 与每个逻辑页的上界得分 $\sum_i \max(q[i]\cdot k_{\max}[i],\, q[i]\cdot k_{\min}[i])$，再取所属逻辑页得分的最大值作为该物理页的最终重要性得分。
  - **课件数值算例（Slides 73–77）**：设 $N_P=8, N_L=4, d=8$，当前查询 $q = [1, -2, 2, -2, 1, 1, 1, -3]$：
    - Physical Page 1 的 Logical Page (a) 得分 $= 1\cdot 2 + (-2)(-1) + 2\cdot 2 + (-2)(1) + 1\cdot 4 + 1\cdot 5 + 1\cdot 2 + (-3)(-2) = 23$，Logical Page (b) 得分 $= 40$ $\Rightarrow$ 物理页 1 得分 $= \max(23, 40) = 40$（丢弃 ❌）；
    - Physical Page 2：Logical (a) $= 78$，Logical (b) $= 49$ $\Rightarrow$ 物理页 2 得分 $= 78$（选中 ✅）；
    - Physical Page 3 得分 $= 67$（选中 ✅）；Physical Page 4 得分 $= 22$（丢弃 ❌）。

![LServe 分层分页系统（Hierarchical Paging）的两级选页计算图解与 256K NIAH 精度验证：左侧展示四个物理页（Physical Page 1–4）各自拆分为两个逻辑页（Logical Page a/b），先在细粒度逻辑页上计算通道极值上界和，再取最大值作为物理页得分并筛选出高分物理页（Page 2=78、Page 3=67 选中，Page 1=40、Page 4=22 丢弃）；右侧 NIAH 热力图显示在固定逻辑页 NL=16、预算 3072 条件下，将物理页 NP 从 16 扩大至 32 乃至 64 依然维持全绿高精度。](/assets/images/lec15_s77.png)

#### 3. 可复用选页器（Reusable Page Selector，Slide 78）

- 动态查询感知选页器本身在极长序列下可能成为新的延迟瓶颈。
- 分层分页的有效性说明自然语言具有**空间局部性（Spatial Locality）**；同时，相邻解码步的查询之间还具有显著的**时间局部性（Temporal Locality）**。
- 因此，LServe 允许相邻解码步**复用上一步选出的 KV 页面索引**（例如在 $T_0$ 执行一次 Dynamic Page Selector，$T_0+1$ 直接复用；$T_0+2$ 重新选页，$T_0+3$ 直接复用），大幅摊薄选页算子开销。

#### 4. LServe 精度与效率评测（Slides 79–80）

- **长上下文精度**：在 256K NIAH 上与 Dense Attention 几乎一致；在 RULER 基准（Llama-3-8B）上高度保真（32K: 91.0 vs Dense 90.5；64K: 85.6 vs 86.8；128K: 81.0 vs 83.8；160K: 79.0 vs 79.3；192K: 76.1 vs 79.6；256K: 75.7 vs 79.4），并在推理任务上保持高准确率。
- **吞吐与延迟加速**：在 A100（Llama-3-8B、Llama-2-7B）与 L40S（Llama-3-8B）上测试 16K–320K 序列解码，LServe 相比 vLLM 实现 **1.3×–2.1×** 的端到端长序列解码加速，并全面超越 MInference、DuoAttention 与 QServe，同时在基线发生 OOM 的超长区间内稳定运行。

---

## 4. 超越 Transformer（Beyond Transformers）

### 4.1 状态空间模型（SSMs）：Mamba

大语言模型的核心计算可抽象为两类基本操作：**Token 之间的信息通信**（Transformer 采用 Attention $\Rightarrow$ Mamba 采用 SSM）以及 **Token 内部的非线性变换**（MLPs）。**Mamba**（Gu & Dao, 2024）用**选择性状态空间模型（Selective State Space Models）**取代二次复杂度的自注意力机制，实现**线性时间 $O(T)$** 的长序列建模。

#### 1. 状态空间模型（SSM）基础与双重计算视角（Slide 83）

离散化后的标准线性时不变（LTI）状态空间模型定义为：

$$h_t = \bar{A} h_{t-1} + \bar{B} x_t, \qquad y_t = C h_t$$

各状态与矩阵的物理语义如下：
- **隐状态 $h_t$**：压缩表征截至当前时刻的序列历史知识；
- **输入 $x_t$**：当前步进入序列的新信息；
- **状态转移矩阵 $A$**：控制状态随时间如何遗忘或演化；
- **输入投影矩阵 $B$**：决定新输入中哪些信息应当写入隐状态；
- **输出投影矩阵 $C$**：决定如何从当前隐状态中读取信息以生成输出预测。

对于参数静态不变的标准 SSM，它天然具备**循环/卷积双重等价形式**：
- **线性循环模式（Linear Recurrence）**：用于推理阶段，单步计算与显存均为 $O(1)$；
- **全局卷积模式（Global Convolution）**：用于训练阶段，可预先构造卷积核 $\bar{K} = (C\bar{B}, C\bar{A}\bar{B}, \dots, C\bar{A}^{L-1}\bar{B})$ 并通过 $y = x * \bar{K}$ 并行计算整个序列。

#### 2. 选择机制（Selection Mechanism）：SSM $\to$ Mamba（Slide 84）

标准 SSM 的核心缺陷在于 $A, B, C$ 是与输入无关的静态参数（$A = A_\theta$ 等），导致模型对输入序列中的所有 token “一视同仁”，无法根据语义内容动态过滤噪声或重点记忆关键词。

Mamba 引入**输入依赖的选择机制（Selectivity）**：让步长 $\Delta$ 以及投影矩阵 $B, C$（进而离散化后的 $\bar{A}, \bar{B}$）成为当前输入 $x_t$ 的函数（即 $A = A_{\theta(x)}$ 等上下文相关矩阵），使每个 token 能够按自身语义需求决定状态更新强度。

![Mamba 选择性机制对比图：上方给出离散化状态方程与静态 SSM（A=A_θ）和选择性 Mamba（A=A_θ(x)）的参数化区别；下方饼图以句子 "I want to order a hamburger" 为例，无选择性的 SSM 将隐状态均匀分配给每个词，而引入选择性机制的 Mamba 将绝大部分隐状态容量聚焦于高语义词 "hamburger" 与 "order"，大幅压缩虚词 "want" 与 "to"。](/assets/images/lec15_s84.png)

#### 3. 硬件感知并行扫描（Hardware-Aware Parallel Scan，Slides 83, 85–86）

- **选择机制带来的训练难题**：一旦 $\bar{A}_t, \bar{B}_t, C_t$ 随输入 $x_t$ 动态变化，模型丧失了时不变性，**无法再展开为全局卷积核 $\bar{K}$ 进行训练**；而退回朴素 RNN 逐步循环训练在 GPU 上并行度极低。
- **并行扫描加速（Parallel Scan）**：由于线性递推满足结合律，计算 Mamba 隐状态序列的数学结构与计算数组**前缀和（Prefix Sum）**完全同构。Mamba 借鉴 **Blelloch (1989) 并行扫描算法**，并结合**硬件感知算子融合（Hardware-Aware Fusion）**——将投影、离散化（$\Delta_t$）与状态扫描全部融合在高速 **GPU SRAM** 中执行，避免将庞大的中间状态张量反复写回慢速 **GPU HBM**，实现了高速线性时间训练。

---

### 4.2 混合架构模型：Jamba

尽管纯 SSM（如 Mamba）具有 $O(1)$ 推理状态与极高吞吐，但在精确长程复制和上下文检索（In-Context Retrieval）上仍弱于带全注意力的 Transformer。**Jamba**（Lieber et al., 2024）提出将 **Transformer 层、Mamba 层与混合专家模型（MoE）** 深度交错融合的混合架构：

- **架构设计（Slide 87）**：
  - 交错排布 Attention 层与 Mamba 层以大幅削减 KV Cache 显存占用；
  - 定期引入 MoE 层以在不显著增加激活参数量的前提下扩大模型总容量；
  - 一个典型的 **Jamba Block** 包含 $l=8$ 层，其中 Attention 层与 Mamba 层比例为 **$a : m = 1 : 7$**，并且每隔 **$e = 2$** 层应用一次 MoE（共组合出 4 种基础层类型：`Transformer layer`、`Attention MoE layer`、`Mamba layer`、`Mamba MoE layer`，均采用 `RMSNorm` 前置归一化）。
- **系统收益**：因为 8 层中仅有 1 层需要存储 KV Cache（KV Cache 显存直接缩减为同等深度纯 Transformer 的 $1/8$），Jamba 在平衡高吞吐与长上下文检索精度的同时，可在**单张 80GB GPU 上直接支持 256K tokens 上下文**。

---

## 5. 本讲总结（Slide 88）

1. **上下文扩展**：通过 RoPE 位置插值将相位压缩回训练区间，并借助 LongLoRA（训练期 $S^2$-Attn 移位稀疏注意力 + 开放 Embedding/Norm 微调，推理期恢复全注意力）低成本扩展长窗口。
2. **长上下文评测**：警惕“中间迷失（Lost-in-the-Middle）”U 形退化曲线，综合采用合成探测（NIAH）与真实多任务双语基准（LongBench）评估模型真实长上下文能力。
3. **高效注意力与推理系统**：
   - 理解 KV Cache 随 $BS \times N$ 的线性爆炸；
   - **StreamingLLM** 揭示 Attention Sink 机制，通过“Sink + 滚动窗口 + 缓存内位置重编号”实现 4M 级稳定流式生成与 22.2× 加速；
   - **DuoAttention** 通过门控蒸馏区分 Retrieval Heads 与 Streaming Heads，配合头重排与分块预填充，结合量化实现单卡 A100 支撑 3.3M tokens；
   - **Quest** 以“保留全量 KV + 页级通道极值上界”实现查询感知动态稀疏，在 1%–5% 预算下实现近无损检索与最高 7.03× 注意力加速；
   - **LServe** 将静态与动态稀疏统一至块稀疏框架，以分层分页（解耦 $N_P$ 与 $N_L$）与可复用选页器实现相对 vLLM 的 1.3×–2.1× 加速。
4. **超越 Transformer**：**Mamba** 以输入相关选择机制与 SRAM 融合并行扫描突破二次复杂度，**Jamba** 以 $1:7$ Attention-Mamba 混合配比叠加 MoE 在单张 80GB GPU 上兼顾 256K 上下文精度与吞吐。
