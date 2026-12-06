本讲为 MIT 6.5940（TinyML 与高效人工智能计算）第 12 讲，由 Song Han 教授主讲，系统介绍 **Transformer 与大语言模型（LLM）** 的基础架构、核心演进变体、规模化缩放规律以及多模态大模型与混合专家（MoE）等前沿主题。全讲对应原始讲义共 87 页（`Lec12-Transformers-and-LLM.pdf`），涵盖从前 Transformer 时代的序列建模瓶颈出发，逐步构建现代大语言模型与视觉语言模型（VLM）的完整知识链路。

---

## 课程导览与应用场景（Slides 1–6）

大语言模型（Large Language Models, LLMs）与多模态大模型正在重塑人机交互与生产力工具：

- **对话式大语言模型（ChatGPT）**：能够根据自然语言指令直接生成结构化长文本（例如按周规划课程大纲、设定教学目标与先修要求）。
- **神经机器翻译（Google Translate）**：实现高质量跨语言序列到序列翻译。
- **代码生成助手（GitHub Copilot）**：基于上下文自动补全与生成程序代码。
- **多模态大语言模型（Multi-modal LLM）**：具备视觉、听觉与语音交互能力的个人助手（如支持图像输入的 ChatGPT）。

![Lecture 12 Slide 2：大语言模型典型应用 ChatGPT（GPT-4 根据提示词生成“TinyML 与高效深度学习计算”课程大纲示例）](/assets/images/lec12_s02.png)

本讲内容分为四个部分：
1. **Transformer 基础（Transformer Basics）**
2. **Transformer 架构演进变体（Transformer Design Variants）**
3. **大语言模型（Large Language Models, LLMs）**
4. **前沿主题：多模态大模型与混合专家模型（Advanced Topics: Multi-Modal LLM & MoE）**

---

## 一、Transformer 基础（Slides 7–34）

### 1.1 NLP 任务回顾与前 Transformer 时代（Slides 8–13）

自然语言处理（NLP）任务可分为两大类：
- **判别式任务（Discriminative Tasks）**：如情感分析、文本分类、文本蕴含（Textual Entailment）。例如输入句子 *"As a visual treat, the film is almost perfect."*，模型输出 **Positive / Negative** 类别标签。
- **生成式任务（Generative Tasks）**：如语言建模、机器翻译、文本摘要。例如给定前缀 *"As a visual treat, the film is almost"*，自回归预测下一个词 *"perfect."*。

在 Transformer 出现之前，序列建模主要依赖两类架构：

| 架构类型 | 典型用法 | 核心优势 | 核心局限 |
| :--- | :--- | :--- | :--- |
| **循环神经网络（RNN / LSTM）** | 双向 RNN 用于判别式编码（Encoding）；单向 RNN 用于生成式解码（Decoding） | 理论上可处理任意长度序列 | 1. 隐状态（"working memory"）难以维持长程依赖（LSTM 仅能部分缓解）<br>2. 任意两个 token 之间交互需经过 $O(\text{seq\_len})$ 步<br>3. token 间存在严格串行依赖，到达第 $n$ 个状态必须顺序执行 $n$ 步，**严重限制训练并行度** |
| **卷积神经网络（CNN）** | 文本分类等局部特征提取任务 | token 间无时序依赖，**并行扩展性更好** | 感受野受限导致**上下文信息有限**，语言并不像图像那样总具有强空间局部性，因而建模能力较弱 |

### 1.2 Transformer 整体架构概览（Slides 14–20）

*Attention Is All You Need*（Vaswani et al., 2017）提出的 Transformer 架构由以下核心流水线组成：
1. **分词（Tokenization）**：将输入文本中的词切分为一个或多个 token。例如在 OpenAI 分词器下，一段 110 个英文单词的文本会被切分为 162 个 tokens。
2. **词表示与词嵌入（Word Representation & Embedding）**：将离散 token 索引映射为连续稠密向量。
3. **Transformer 模块堆叠（Transformer Blocks）**：由多头自注意力（MHA）、前馈网络（FFN）、层归一化（LayerNorm）与残差连接（Residual Connection）构成。
4. **位置编码（Positional Encoding）**：显式注入序列顺序信息。
5. **线性预测头（Linear Head）**：输出最终词表分布或下游任务预测结果。

#### 从独热编码到词嵌入（Slides 18–19）

- **独热编码（One-Hot Encoding）**：将每个词表示为长度等于词表大小 $|V|$ 的向量，仅对应词槽位为 $1$，其余全为 $0$。当词表规模很大时，向量维度极高且极度稀疏（very sparse representation）。
- **词嵌入（Word Embedding）**：通过查找表（Look-up Table）将离散词索引映射为低维连续向量。词嵌入既可以随下游模型**端到端联合训练**，也可以采用经典预训练词向量（如 **Word2Vec**、**GloVe**）。

### 1.3 自注意力机制与多头注意力（Slides 21–25）

#### 自注意力机制（Self-Attention，Slides 21–22）

给定输入嵌入矩阵 $E \in \mathbb{R}^{N \times d}$（其中 $N$ 为序列长度，$d$ 为特征维度），自注意力通过三个线性投影生成查询（Query）、键（Key）与值（Value）矩阵：

$$
Q = E W_Q, \quad K = E W_K, \quad V = E W_V, \qquad Q, K, V \in \mathbb{R}^{N \times d}
$$

Q-K-V 设计可类比为信息检索系统（例如 YouTube 视频搜索）：
- **Query（查询）**：搜索栏中输入的文本提示；
- **Key（键）**：候选视频的标题与简介描述；
- **Value（值）**：与之对应的视频内容本身。

计算流程如下：
1. 将 $Q$ 与 $K^T$ 相乘计算内积相似度，并除以缩放因子 $\sqrt{d}$ 进行归一化，得到注意力分数矩阵 $\text{Attn} \in \mathbb{R}^{N \times N}$；
2. （可选）施加注意力掩码（Mask）；
3. 沿行维度执行 Softmax 归一化，得到注意力权重矩阵 $\text{Prob} \in \mathbb{R}^{N \times N}$；
4. 将注意力权重与 $V$ 相乘得到输出 $\text{Out} \in \mathbb{R}^{N \times d}$：

$$
\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^T}{\sqrt{d}}\right) V
$$

注意：**自注意力矩阵的维度为 $N \times N$，其时间与空间复杂度关于序列长度均为 $O(N^2)$！** 在机器翻译（如英译法）的注意力权重可视化中，注意力矩阵能够自动捕获源语言与目标语言词语之间的对齐对应关系。

#### 多头注意力（Multi-Head Attention, MHA，Slides 23–24）

单一注意力图难以同时捕捉多种语义或句法关系。多头注意力通过并行设置 $H > 1$ 个独立的 QKV 注意力分支（头），使不同注意力头专注于捕获不同子空间的语义关联；最后将各头输出沿特征维拼接（Concatenate），再通过一个线性投影矩阵融合特征：

$$
\text{MHA}(E) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W_O
$$

#### 注意力掩码（Attention Masking，Slide 25）

根据任务是否允许访问“未来” token，自注意力分为两种掩码模式：
- **全局自注意力（Global Self-Attention）**：掩码矩阵全为 $1$，序列中每个 token 都可以与所有位置（包括前文与后文）交互，用于编码器（Encoder）与掩码语言建模。
- **因果自注意力（Causal Self-Attention）**：掩码矩阵为下三角矩阵（对角线及以下为 $1$，严格上三角为 $0$，在 Softmax 前置为 $-\infty$），确保位置 $i$ 只能关注 $j \le i$ 的历史 token，防止未来信息泄露，用于自回归解码器（Decoder）与因果语言建模。

![Lecture 12 Slide 25：注意力掩码机制对比——编码器中的全局双向自注意力（全 1 矩阵）与解码器中的因果自注意力（下三角掩码矩阵）](/assets/images/lec12_s25.png)

### 1.4 前馈网络、层归一化与残差结构（Slides 26–30）

#### 前馈网络（Feed-Forward Network, FFN，Slide 27）

自注意力负责建模 token 之间的跨位置交互，但缺乏逐元素非线性特征变换。因此每个 Transformer 块在 MHA 之后接入一个逐位置前馈网络（FFN）以增强特征表达能力。原始实现为一个两层 MLP，采用**倒瓶颈（Inverted Bottleneck）**结构：先将维度从 $d$ 升维至 $4d$，经过 ReLU 或 GeLU 激活函数后再降维回 $d$：

$$
\text{FFN}(x) = \text{Activation}(x W_1 + b_1) W_2 + b_2, \qquad d \to 4d \to d
$$

#### 层归一化（Layer Normalization, LN，Slide 29）

与 CNN 中广泛使用的批归一化（BatchNorm, BN）不同，Transformer 采用 **LayerNorm（LN）**（参考文献：Shen et al., ICML 2020）：对**每个 token 自身的嵌入向量**沿特征维度计算均值与方差进行归一化，再施加可学习的仿射缩放与平移变换（$\gamma, \beta$）。

#### Pre-Norm 与 Post-Norm 模块组织（Slide 30）

将 MHA、FFN 与 LN、残差连接（Residual Connection）组合，即构成完整的 Transformer Block。根据 LN 放置位置的不同，存在两种经典拓扑：
- **Post-Norm（原始论文设计）**：先经 MHA / FFN 与残差相加，再做 LN：$x' = \text{LN}(x + \text{Sublayer}(x))$。
- **Pre-Norm（现代主流设计）**：在进入 MHA / FFN 之前先做 LN，残差分支保持恒等直连：$x' = x + \text{Sublayer}(\text{LN}(x))$。由于梯度流更平滑、**训练稳定性显著更优**，Pre-Norm 已成为现代大模型的默认选择。

### 1.5 位置编码与机器翻译结果（Slides 31–34）

自注意力与 FFN 对输入 token 顺序不敏感（置换等变性），如果不引入位置信息，Transformer 本质上只是在进行“集合编码（Set Encoding）”而非“序列编码（Sequence Encoding）”。

#### 绝对位置编码（Absolute Positional Encoding，Slide 32）

原始 Transformer 为句子中每个绝对位置 $t$ 分配唯一的位置编码向量（每个元素是 token 索引 $t$ 与特征维度 $i$ 的正弦/余弦函数），并**直接加到原始词嵌入上**以融合位置信息：

$$
PE_{(t, 2i)} = \sin\!\left(\frac{t}{10000^{2i/d}}\right), \qquad PE_{(t, 2i+1)} = \cos\!\left(\frac{t}{10000^{2i/d}}\right)
$$

#### 神经机器翻译（NMT）实验结果（Slide 34）

在 WMT 机器翻译基准上，原始 Transformer（Vaswani et al., 2017）仅需以往循环/卷积模型**极小一部分的训练计算量**，便在 BLEU 指标（衡量机器翻译输出与参考译文相似度的标准指标）上全面超越了此前发表的所有模型。

---

## 二、Transformer 架构演进变体（Slides 35–60）

尽管原始 Transformer 的核心模块被广泛沿用，社区围绕四个关键维度提出了大量重要改进：
1. **宏架构拓扑**：Encoder-Decoder（T5）、Encoder-Only（BERT）、Decoder-Only（GPT）；
2. **位置编码**：绝对位置编码 $\to$ 相对位置编码（ALiBi、RoPE 与位置插值）；
3. **KV Cache 优化**：MHA $\to$ MQA $\to$ GQA；
4. **前馈网络升级**：标准 FFN $\to$ 门控线性单元 GLU（SwiGLU / GeGLU）。

### 2.1 三大主流宏架构（Slides 38–41）

| 架构家族 | 代表模型 | 注意力掩码 | 预训练目标 | 典型下游范式 |
| :--- | :--- | :--- | :--- | :--- |
| **Encoder-Decoder** | **T5**（Raffel et al., 2019） | 编码器全局双向 + 解码器因果单向 + 交叉注意力 | 统一 Text-to-Text 文本到文本框架 | 提示词送入编码器，解码器生成答案；统一处理翻译、句法可接受性、摘要、语义相似度（0–5 分）等任务 |
| **Encoder-Only** | **BERT**（Devlin et al., 2018） | 全 1 全局双向掩码 | 1. **掩码语言模型（MLM）**：随机遮盖 15% 输入 token 并预测原词<br>2. **下一句预测（NSP）**：判断句 B 是否为句 A 的下一句（后续较少使用） | 预训练后在下游判别任务上微调（Fine-tuning） |
| **Decoder-Only** | **GPT 系列**（Radford et al., 2018） | 下三角因果单向掩码 | **下一词预测（Next Word Prediction）** | 小规模模型（如 GPT-2）需下游微调；大规模模型支持零样本（Zero-shot）与少样本（Few-shot）推理 |

### 2.2 相对位置编码：ALiBi、RoPE 与上下文外推（Slides 43–47）

#### 绝对位置编码 vs. 相对位置编码（Slide 43）

- **绝对位置编码**：将位置信息融入输入嵌入（从而同时影响 $Q, K, V$），并随网络前向传播。
- **相对位置编码**：通过直接作用于注意力分数（加偏置或旋转 $Q$ 与 $K$，**不作用于 $V$**）来引入 token 间的相对距离信息。其核心设计动机是实现长度泛化——即**“短序列训练，长序列测试（train short, test long）”**（但并非总能直接保证完美外推）。

#### ALiBi（Attention with Linear Biases，Slide 44）

*Train Short, Test Long*（Press et al., 2021）不在输入词嵌入中加位置向量，而是直接在注意力分数矩阵 $Q K^T$ 上叠加一个与相对距离成线性关系的静态偏置项（斜率 $m$ 为手工设定的几何序列常数），距离越远惩罚越大：

$$
\text{Softmax}\!\left(q_i K^T + m \cdot [-(i-1), \dots, -2, -1, 0]\right)
$$

#### 旋转位置嵌入 RoPE（Rotary Positional Embedding，Slides 45–46）

*RoFormer*（Su et al., 2021）提出的 **RoPE** 是目前最主流的相对位置编码实现（被 LLaMA 等系列广泛采用）。其核心思想是在二维平面上旋转特征向量：
1. 将维度为 $d$ 的 $Q/K$ 嵌入拆分为 $d/2$ 对，每一对 $(x_{2i-1}, x_{2i})$ 视为二维坐标（或复平面上的复数）；
2. 按 token 位置 $m$ 与各维度对应的基频 $\theta_i$ 进行旋转，其中频率集合定义为：

$$
\Theta = \left\{\theta_i = 10000^{-2(i-1)/d}, \quad i \in \{1, 2, \dots, d/2\}\right\}
$$

（基数 $10000$ 必须足够大，以便波长覆盖足够长的序列并区分更多 token。）
3. 在复数表示下，$\text{RoPE}(x, m) = x e^{i m \theta}$。两个复数向量的内积相位角天然等于二者相位差，因此只依赖于相对位置 $(m - n)$：

$$
\langle \text{RoPE}(q_j, m), \text{RoPE}(k_j, n) \rangle = \langle q_j e^{i m \theta_j}, k_j e^{i n \theta_j} \rangle = q_j \overline{k_j} e^{i (m - n)\theta_j}
$$

推广到一般 $d$ 维实数向量时，RoPE 等价于左乘一个由 $d/2$ 个 $2 \times 2$ 二维旋转矩阵构成的分块对角正交矩阵 $R_{\Theta, m}^d$。

![Lecture 12 Slide 45：旋转位置嵌入（RoPE）几何直观与复数内积推导——将 d 维向量拆分为 d/2 组二维平面旋转，使内积仅依赖相对位置差 m-n](/assets/images/lec12_s45.png)

#### RoPE 位置插值扩展上下文窗口（Slide 47）

大语言模型通常受限于预训练上下文长度（例如 LLaMA 为 2k、Llama-2 为 4k、GPT-4 早期为 8k），直接外推至更长位置（如 $m \in [0, 2048 \times 2)$ 但仍保持 $\theta'_i = \theta_i$）会导致性能崩溃。*Position Interpolation*（Chen et al., 2023）表明，可以通过**缩小旋转频率 $\theta'_i = \theta_i / s$**（例如上下文翻倍时取 $\theta'_i = \theta_i / 2$）将长序列位置索引线性插值压缩回原预训练角度范围内，从而成功将 LLaMA 的上下文窗口从 **2k 扩展至 32k**。

### 2.3 KV Cache 显存瓶颈与 MQA / GQA 优化（Slides 48–57）

#### 自回归解码中的 KV Cache（Slides 49–54）

在 GPT 风格的自回归解码（Decoding）阶段，每生成一个新 token，只需当前步的 Query，但必须与**之前所有历史 token 的 Key 和 Value** 计算注意力。为避免每步重复计算历史 token 的 $K, V$，系统将它们缓存在显存中，称为 **KV Cache**。

以 FP16（每元素 2 字节）为例，KV Cache 的显存占用公式为：

$$
\text{KV Cache 显存} = BS \times L \times H_{kv} \times d_{\text{head}} \times N \times 2\ (\text{K \& V}) \times 2\text{ bytes (FP16)}
$$

对 Llama-2 系列（$d_{\text{head}} = 128$，若采用标准 MHA）的具体测算如下：

| 模型配置 | 层数 $L$ | KV 头数 $H_{kv}$ | 每样本每 Token KV 占用 | 典型显存示例（Llama-2-70B MHA） |
| :--- | :---: | :---: | :---: | :--- |
| **Llama-2-7B** | 32 | 32 | $512\text{ KB} \times BS \times N$ | — |
| **Llama-2-13B** | 40 | 40 | $800\text{ KB} \times BS \times N$ | — |
| **Llama-2-70B（若用 MHA）** | 80 | 64 | $2.5\text{ MB} \times BS \times N$ | • $BS=1, N=512 \Rightarrow 1.25\text{ GB}$<br>• $BS=1, N=4096 \Rightarrow 10\text{ GB}$（约一篇论文长度）<br>• $BS=16, N=4096 \Rightarrow \mathbf{160\text{ GB}}$（单张 80GB A100 装不下，需 2 张 A100！） |

当固定序列长度 $N = 2048$ 并增大批大小（Batch Size）时，Llama-2-70B（MHA）的 KV Cache 体积会迅速**反超模型权重本身（约 140 GB）**：
- $BS = 32$：$32 \times 80 \times 64 \times 128 \times 2048 \times 2 \times 2\text{ B} = \mathbf{160\text{ GB}}$；
- $BS = 64$：$64 \times 80 \times 64 \times 128 \times 2048 \times 2 \times 2\text{ B} = \mathbf{320\text{ GB}}$。

#### MHA $\to$ MQA $\to$ GQA（Slides 55–57）

为削减 KV Cache 显存占用与访存带宽开销，研究者提出减少 Key/Value 的注意力头数（Shazeer 2019; Ainslie et al., 2023）：
- **多头注意力（MHA）**：$H$ 个 Query 头，对应 $H$ 个 Key/Value 头；
- **多查询注意力（MQA）**：$H$ 个 Query 头共享 **1 个** Key/Value 头（70B 模型下 KV Cache 缩小 **$64\times$**）；
- **分组查询注意力（GQA）**：$H$ 个 Query 头共享 **$G$ 个** Key/Value 头（典型设置 $G = H/8$，如 64 个 Q 头配 8 个 KV 头，KV Cache 缩小 **$8\times$**，在 $BS=64, N=2048$ 时从 320 GB 降至 **40 GB**）。

Llama-2（30B，150B tokens 训练消融实验，Touvron et al., 2023）表明：**在大模型规模下，GQA 能够几乎无损地匹配 MHA 的精度**，同时带来巨大的 KV Cache 显存与推理吞吐收益。

### 2.4 门控线性单元 GLU 与 SwiGLU（Slides 58–60）

*GLU Variants Improve Transformer*（Shazeer, 2020）证明，将标准 FFN 替换为门控线性单元（GLU）变体能够稳定降低语言模型困惑度（Perplexity, PPL）。以现代 LLM 最常用的 **SwiGLU** 为例：

$$
\text{FFN}_{\text{SwiGLU}}(x, W, V, W_2) = \left(\text{Swish}_1(x W) \otimes x V\right) W_2
$$

其中 $\otimes$ 表示逐元素乘法，包含三个权重矩阵（门控投影 $W$、值投影 $V$ 与下投影 $W_2$）。为了与标准 FFN（两矩阵 $d \to 4d \to d$，参数量 $8d^2$）保持**总参数量与计算量一致**，SwiGLU 将中间隐藏维度调整为 $\frac{8}{3}d$（$3 \times d \times \frac{8}{3}d = 8d^2$）。

常用平滑激活函数定义（Ramachandran et al., 2020; Hendrycks & Gimpel, 2016）：
- **GeLU（Sigmoid 近似）**：$y = \dfrac{x}{1 + e^{-1.702x}}$
- **Swish（$\beta=1$，即 SiLU）**：$y = \dfrac{x}{1 + e^{-x}}$

不同 FFN 变体的困惑度（PPL，越低越好）对比结果（Slide 60）：

| FFN 变体 | 65,536 步 PPL（标准差） | 524,288 步 PPL |
| :--- | :---: | :---: |
| $\text{FFN}_{\text{ReLU}}$（baseline） | 1.997 (0.005) | 1.677 |
| $\text{FFN}_{\text{GELU}}$ | 1.983 (0.005) | 1.679 |
| $\text{FFN}_{\text{Swish}}$ | 1.994 (0.003) | 1.683 |
| $\text{FFN}_{\text{GLU}}$ | 1.982 (0.006) | 1.663 |
| $\text{FFN}_{\text{Bilinear}}$ | 1.960 (0.005) | 1.648 |
| **$\text{FFN}_{\text{GEGLU}}$** | **1.942 (0.004)** | **1.633** |
| **$\text{FFN}_{\text{SwiGLU}}$** | **1.944 (0.010)** | **1.636** |
| $\text{FFN}_{\text{ReGLU}}$ | 1.953 (0.003) | 1.645 |

![Lecture 12 Slide 60：门控线性单元（SwiGLU）公式、GeLU 与 Swish 激活函数曲线对比以及不同 FFN 变体的困惑度（PPL）实验结果](/assets/images/lec12_s60.png)

---

## 三、大语言模型（LLMs）与缩放规律（Slides 61–70）

### 3.1 涌现能力与上下文学习（Slides 62–65）

- **涌现能力（Emergent Abilities，Wei et al., 2022）**：当模型参数规模跨越特定阈值后，LLM 会“突然”展现出小模型几乎不具备的能力，例如：
  - **改写算术（Modified Arithmetic）**：从示例中归纳新符号规则（如 `100 + 200 -> 301`、`1 + 1 -> 3`、`2 + 2 -> 5`）；
  - **乱序词还原（Word Unscrambling）**：将 `hte` 还原为 `the`，将 `sohpto` 还原为 `photos`。
- **GPT-3 与上下文学习（In-Context Learning, Brown et al., 2020）**：传统 NLP 遵循“预训练 + 下游微调”范式；而 175B 参数的 GPT-3 无需更新权重，即可通过两种方式泛化到新任务：
  - **零样本（Zero-shot）**：仅凭任务自然语言描述作答；
  - **少样本（Few-shot）**：在提示词中提供若干输入-输出示范样例。
  - 实验趋势表明：**模型越大，对少样本示范的利用效率越高**；且随着示范数量增加，无任务描述（no-prompt）的准确率会逐渐追平带任务描述提示的准确率。

### 3.2 代表性开源大模型演进（Slides 66–69）

| 模型家族 | 参数规模 | 关键架构与超参数配置 | 训练语料与后训练亮点 |
| :--- | :--- | :--- | :--- |
| **LLaMA**（Meta, 2023） | 7B / 13B / 33B / 65B | Decoder-only、Pre-norm、SwiGLU、RoPE、词表 32k、上下文 2048。<br>• 7B：$d=4096, H=32, L=32$<br>• 65B：$d=8192, H=64, L=80$ | 显著超越此前的开源模型，确立现代开源 LLM 架构模板 |
| **Llama 2**（Meta, 2023） | 7B / 13B / 70B | 上下文扩展至 **4k**；大模型（70B）引入 **GQA**（64 Q heads, 8 KV heads） | 训练 token 从 1T/1.4T 增至 **2T**（仍未出现饱和迹象）；推出指令微调版 **Llama-2-chat** |
| **Llama 3**（Meta） | 含旗舰 **405B** | 基础版上下文 **8K**，指令微调版支持 **128K** 长上下文 | 训练 token 跃升至 **15.6T** 多语言语料（训练 FLOPs 为 Llama 2 的 **50 倍**）；简化后训练流水线为 **SFT + 拒绝采样（RS）+ DPO** |
| **Mistral-7B** | 7B | $d=4096, H=32, H_{kv}=8, L=32$，词表 32k，上下文 **8k**；采用 **GQA** 与滑动窗口注意力（SWA，v2 起弃用） | 7B 体量性能超越 Llama-2-13B 与 Llama-34B |

### 3.3 Chinchilla 缩放定律与推理最优权衡（Slide 70）

*Training Compute-Optimal Large Language Models*（Hoffmann et al., 2022，Chinchilla Law）指出：为了在固定**训练算力预算**下达到最佳精度，必须同时按比例扩大模型参数量与训练数据量。

但本讲特别强调一个关键的系统工程视角：**一旦纳入推理部署（Inference）计算成本，最优权衡点将发生根本偏移！** 为了大幅降低长期在线推理成本，工业界倾向于**用远超 Chinchilla 最优比例的海量数据“过度训练”更小的模型**（例如 Llama-2-7B 训练了 2T tokens，远超 Chinchilla 建议的 ~140B tokens）。

---

## 四、前沿主题：多模态大模型与混合专家（Slides 71–87）

### 4.1 多模态大语言模型（Vision-Language Models, Slides 72–82）

以 GPT-4V(ision)（Yang et al., 2023）为代表，让大语言模型具备视觉理解能力主要有**两条核心架构路线**：

1. **交叉注意力注入路线（Flamingo 风格，Alayrac et al., 2022，Slides 74–78）**：
   - 保持预训练 LLM 权重**冻结（Frozen）**，在 LLM 中间层插入新的门控交叉注意力层（Gated Cross-Attention）；
   - **Perceiver Resampler**：将不同尺寸的视觉特征图（例如 `[27, dim]`）与少量可学习查询向量（例如 `Q: [5, dim]`）做交叉注意力（将视觉特征与查询拼接成 `K&V: [32, dim]`，注意力图形状 `[5, 32]`），压缩为固定数量的视觉 token（`[5, dim]`）；
   - **门控交叉注意力（Gated Cross-Attention）**：在交叉注意力与 FFN 支路引入初始化为 $0$ 的 $\tanh$ 门控系数，保证训练初期不破坏原 LLM 的语言能力；
   - 赋予模型多模态少样本上下文学习与多轮视觉对话能力。

2. **视觉 Token 直接输入路线（PaLM-E / RT-2 / VILA 风格，Slides 79–82）**：
   - **PaLM-E**（Driess et al., 2022）：将图像 `<img>` 以及具身智能体状态、神经三维表征 `<emb>` 等多模态信息直接映射为 token 序列输入统一 LLM；
   - **RT-2**（Brohan et al., 2023）：将 PaLM-E 思想拓展为视觉-语言-动作（VLA）模型，将网络知识迁移至机器人控制，直接自回归输出机械臂控制指令 token；
   - **VILA**（Lin et al., 2023）：采用“冻结 ViT 视觉编码器 $\to$ 可训练投影器（Projector）$\to$ 视觉 token 与文本词嵌入拼接输入可训练 LLM”的简洁高效架构。

在自动驾驶长尾异常场景（Corner Cases）中，视觉语言模型展现出强大的开放世界语义理解与推理能力（Slides 81–82）：
- **高速公路异常检测**：识别出“一把椅子正从卡车后部飞向空中”，并给出立即停车、保持安全距离并报警的安全建议；
- **复杂路口通行决策**：判断当前车辆不能通行，因为人行横道上有多名行人与自行车且交通灯为红灯，必须等待绿灯；
- **细粒度空间与计数推理**：准确回答修车厂画面中有 2 辆被千斤顶升起的汽车，以及有 2 个人的头部位于升起的车底下方。

![Lecture 12 Slide 82：视觉语言模型（VILA）架构示意（冻结 ViT + 可训练投影器 + LLM）与自动驾驶/复杂场景问答推理示例](/assets/images/lec12_s82.png)

### 4.2 混合专家模型（Mixture-of-Experts, MoE，Slides 83–86）

*Switch Transformers*（Fedus et al., 2022）与 *A Review of Sparse Expert Models* 系统阐述了稀疏激活的 MoE 架构：
- **核心思想**：对每个输入 token 仅**稀疏激活**一小部分专家子网络（FFN Experts），由路由器（Router）负责将工作负载分发给不同专家。
- **核心收益**：可以在**不增加单 token 推理计算量（FLOPs）**的前提下，大幅提升模型总参数量；更多专家 $\to$ 更大总容量 $\to$ 更低训练损失与更优困惑度。
- **容量因子（Capacity Factor, $C$）与负载均衡（Slide 85）**：
  - 定义每个专家最多处理的 token 容量：$\text{Expert Capacity} = \dfrac{\text{Total Tokens}}{\text{Num Experts}} \times C$。
  - 示例（6 个 tokens 分配给 3 个 experts）：
    - 当 $C = 1$ 时，每个专家最多处理 $6 / 3 \times 1 = 2$ 个 tokens；若某专家被路由了 3 个 tokens，则超出容量的 1 个 token 会被跳过（Token Dropping，直接走残差连接）；
    - 当 $C = 1.5$ 时，每个专家最多处理 $6 / 3 \times 1.5 = 3$ 个 tokens，为专家 2 和专家 3 提供冗余缓冲（Slack Capacity），减少丢弃率但会引入额外填充计算开销。
- **多样化路由机制（Slide 86）**：包括学习型 Token 选择路由、专家选择路由、无参数哈希路由等不同设计权衡。

### 4.3 本讲总结（Slide 87）

本讲系统梳理了四个核心模块：（1）Transformer 的基础组件与数学结构；（2）后 Transformer 时代的架构变体（宏架构、RoPE/ALiBi、MQA/GQA、SwiGLU）；（3）大语言模型的涌现能力、开源家族与 Chinchilla 缩放权衡；（4）多模态视觉语言模型与稀疏混合专家（MoE）前沿方向，为后续讲次深入探讨大模型量化、长上下文加速与推理引擎优化奠定坚实基础。
