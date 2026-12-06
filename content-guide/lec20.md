本精学指南面向系统工程与数学深度掌握，针对 MIT 6.5940 第 20 讲《分布式训练（下）》展开底层硬件原理、完整公式推导与集群拓扑设计方法。在保留全部 5 张核心课堂图示与完整知识点的基础上，重点补全幻灯片中高度浓缩的五大硬核推导：**Megatron-LM 张量并行的行列切分与通信量账本**、**GPipe vs 1F1B 流水线气泡率与激活显存推导**、**序列/上下文并行（Ring Attention / Ulysses / 2D LongVILA）的带宽匹配条件**、**3D 并行硬件拓扑映射与 Alpa 规划建模**，以及**梯度压缩（DGC 动量修正、PowerSGD、TernGrad）与 DGA 延迟隐藏的数学证明**。

---

## 一、全局定位：分布式训练在 AI 系统栈中的核心矛盾

从第 19 讲的数据并行（DP）与 ZeRO/FSDP 迈向千卡级大模型训练，系统架构师面临的不再是“单卡算力够不够”，而是**显存容量墙**、**互联带宽墙**与**物理延迟墙**的三重挤压：

```text
[模型规模扩张] ---> 单卡显存装不下权重/激活 ---> 必须模型切分 (TP / PP / SP)
                                                      |
[集群节点扩张] ---> 互联呈多级带宽金字塔 -----------> 混合并行拓扑映射 (3D+CP / Alpa)
                       |  机内 NVLink:  ~900 GB/s, ~1 us
                       |  机间 IB NDR:  ~50 GB/s,  ~10 us - 1 ms
                       |  广域网 WAN:   ~0.1 GB/s, ~100 ms - 1 s
                       v
               通信时间主导迭代耗时 (α-β 模型)
                 ├── 带宽瓶颈 (M / B 过大) ---> 梯度压缩 (DGC / PowerSGD / 1-Bit / TernGrad)
                 └── 延迟瓶颈 (α 过大)     ---> 延迟梯度更新 (DGA 计算-通信流水重叠)
```

![四种分布式并行化方法对比：数据并行、流水线并行、张量并行与序列并行，以及 InfiniBand EDR/HDR/NDR 带宽规格](/assets/images/lec20_s04.png)

---

## 二、Megatron-LM 张量并行（TP）：行列线性层推导与通信账本

幻灯片 Slide 4 与 Slide 6 给出了张量并行的直观特征——“按张量切分模型、单份模型副本、高利用率、低显存、高通信”。下面从矩阵分块乘法出发，精确推导 Megatron-LM 如何在每个 Transformer 层中将通信压到最低。

### 2.1 MLP 块：Column-Parallel + Row-Parallel 配对消除中间同步

考虑 Transformer 中的两层前馈网络（MLP）：

$$Z = \text{GeLU}(X A) B, \qquad X \in \mathbb{R}^{B \cdot S \times H},\; A \in \mathbb{R}^{H \times 4H},\; B \in \mathbb{R}^{4H \times H}$$

设有 $t$ 张 GPU 组成张量并行组（TP 组，为演示简洁取 $t = 2$）：

1. **第一层（列切分 Column-Parallel Linear）**：将权重 $A$ 按**列**切分为 $A = [A_1, A_2]$（每块形状 $H \times \frac{4H}{t}$），输入 $X$ 在各卡上保持一致（复制）。各卡独立计算：
   $$Y = \text{GeLU}(X [A_1, A_2]) = \big[\text{GeLU}(X A_1),\; \text{GeLU}(X A_2)\big] = [Y_1, Y_2]$$
   **关键硬件直觉**：$\text{GeLU}$ 是**逐元素（element-wise）**非线性算子，满足 $\text{GeLU}([X A_1, X A_2]) = [\text{GeLU}(X A_1), \text{GeLU}(X A_2)]$，因此在第一层与激活函数之间**完全不需要通信**！若第一层改为按行切分，则 $\text{GeLU}(X_1 A_1 + X_2 A_2) \neq \text{GeLU}(X_1 A_1) + \text{GeLU}(X_2 A_2)$，必须先做一次 All-Reduce 才能过非线性层。

2. **第二层（行切分 Row-Parallel Linear）**：将权重 $B$ 按**行**切分为 $B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$（每块形状 $\frac{4H}{t} \times H$），恰好与列切分输出 $[Y_1, Y_2]$ 的内维对齐：
   $$Z = [Y_1, Y_2] \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} = Y_1 B_1 + Y_2 B_2$$
   各卡本地算出部分和 $Z_k = Y_k B_k \in \mathbb{R}^{B \cdot S \times H}$，随后执行一次 **All-Reduce（Sum）** 得到完整输出 $Z = \sum_{k=1}^{t} Z_k$。

```text
             输入 X (各卡相同, 形状 [B*S, H])
                       |
                 [ 算子 f ]  (前向: 恒等 Identity | 反向: All-Reduce)
                 /            \
      GPU 0: X * A_1       GPU 1: X * A_2        <-- 列切分 (Column-Parallel)
          |                    |
        GeLU                 GeLU                <-- 逐元素算子, 零通信!
          |                    |
      GPU 0: Y_1 * B_1     GPU 1: Y_2 * B_2      <-- 行切分 (Row-Parallel)
                 \            /
                 [ 算子 g ]  (前向: All-Reduce   | 反向: 恒等 Identity)
                       |
             输出 Z (各卡相同, 形状 [B*S, H])
```

### 2.2 前向与反向的共轭算子 $f$ 和 $g$

为什么反向传播也只需要一次 All-Reduce？对上述两层求梯度（令损失对输出 $Z$ 的梯度为 $\bar{Z} \in \mathbb{R}^{B \cdot S \times H}$，各卡相同）：

- 经过算子 $g$ 的反向传播：各卡直接拿到相同的 $\bar{Z}$，本地计算 $\bar{B}_k = Y_k^\top \bar{Z}$ 和 $\bar{Y}_k = \bar{Z} B_k^\top$（**零通信**）。
- 经过 $\text{GeLU}$ 反向与第一层：得到各卡局部对输入 $X$ 的偏导 $\bar{X}_k = \bar{U}_k A_k^\top$（其中 $\bar{U}_k = \bar{Y}_k \odot \text{GeLU}'(X A_k)$）。由于 $X$ 同时扇出到所有 $t$ 张卡，总梯度必须求和：
  $$\bar{X} = \sum_{k=1}^{t} \bar{X}_k$$
  因此算子 $f$ 在反向传播中触发一次 **All-Reduce**！

| 自定义 Autograd 算子 | 前向传播（Forward） | 反向传播（Backward） |
| :---: | :---: | :---: |
| **$f$（位于列切分层输入端）** | 恒等映射（No-op） | **All-Reduce（Sum）** |
| **$g$（位于行切分层输出端）** | **All-Reduce（Sum）** | 恒等映射（No-op） |

### 2.3 Multi-Head Attention（MHA）的张量并行与单层总通信量

MHA 天然具备多个独立的注意力头（$N_h$ 个 Head，要求 $t \mid N_h$）：
- $W_Q, W_K, W_V$ 均按**列（Head 维度）**切分到 $t$ 张卡，每张卡独立负责 $N_h / t$ 个头的注意力分数计算与加权求和（Softmax 仅在各头内部沿序列维度进行，**无需跨卡通信**）。
- 输出投影矩阵 $W_O$ 按**行**切分，在输出端通过算子 $g$ 执行一次 **All-Reduce**。

**单层 Transformer 的精确 TP 通信账本**：
- **前向传播**：MHA 1 次 All-Reduce + MLP 1 次 All-Reduce = **2 次 All-Reduce**。
- **反向传播**：MLP 1 次 All-Reduce + MHA 1 次 All-Reduce = **2 次 All-Reduce**（若开启 Activation Checkpointing 重计算，反向前向重算会额外增加 2 次，总计 6 次）。
- 每次 All-Reduce 的张量大小为 $M = B \cdot S \cdot H \cdot b$ 字节（BF16/FP16 下 $b = 2$）。使用 Ring All-Reduce 时，单卡单次通信发送与接收总流量（按单向发送计）为 $2\frac{t-1}{t} M$ 字节。因此**未开启重计算时，单卡每层的 TP 通信总量**为：

$$V_{\text{TP, layer}} = 4 \times 2 \frac{t - 1}{t} B S H \cdot b = 8 \frac{t - 1}{t} B S H \cdot b \quad \text{bytes}$$

<div class="callout" markdown="1">
**工程要点（为何 TP 必须锁死在单机 NVLink 内）**：由于 TP 的 All-Reduce 位于每个 Transformer 层的前/反向**关键路径（Critical Path）**上，几乎无法被后续层计算掩盖。以 $B=1, S=4096, H=8192, b=2, t=8$ 为例，单层单卡通信约 $469\text{ MB}$：在 900 GB/s NVLink（实际双向/单向有效带宽约 350–450 GB/s）下仅需约 $1\text{ ms}$；若跨越 50 GB/s InfiniBand 节点边界，仅通信就暴涨至约 $10\text{ ms/层}$，80 层单步延迟高达 $0.8\text{ s}$，GPU 利用率（MFU）直接腰斩。因此**工业界铁律是 $t \le 8$（单机 GPU 数）**。
</div>

### 2.4 进阶衔接：Megatron-LM 序列并行（SP）降显存

在基础 TP 中，LayerNorm 与 Dropout 层的输入/输出激活 $X \in \mathbb{R}^{B \cdot S \times H}$ 仍在 $t$ 张卡上完整复制。Megatron-LM v3 发现：**一次 All-Reduce 在数学上等价于一次 Reduce-Scatter 加一次 All-Gather**！

$$\text{All-Reduce}(M) \;\equiv\; \text{Reduce-Scatter}(M) \;+\; \text{All-Gather}(M)$$

两者的总通信量严格相同（都是 $2\frac{t-1}{t} M$）。只要在行切分层后用 `Reduce-Scatter` 替代 `All-Reduce`，输出张量即沿**序列维度 $S$** 均匀切分到 $t$ 张卡（每卡仅存 $[B, S/t, H]$），独立完成逐 Token 的 LayerNorm 与 Dropout 后，在进入下一个列切分层前再通过 `All-Gather` 恢复完整序列——**零额外通信量，直接把非矩阵乘区的激活显存压缩 $t$ 倍**。

---

## 三、流水线并行（PP）：GPipe vs 1F1B 气泡率与显存数学推导

当模型层数多到单节点 $t=8$ 张卡也放不下权重时，必须按层切分模型到 $p$ 个流水线阶段（Stages）。流水线并行的最大痛点是**流水线气泡（Pipeline Bubble）**与**在途微批次（In-flight Micro-batches）的激活显存**。

### 3.1 GPipe 调度与气泡率公式推导

设共有 $p$ 个流水线阶段（Stages），将一个全局 mini-batch 切分为 $m$ 个微批次（micro-batches）。记单个 micro-batch 在单个阶段上的前向耗时为 $t_F$，反向耗时为 $t_B$（通常 $t_B \approx 2 t_F$）。

在 **GPipe**（All-Forward, All-Backward）调度中，所有 $m$ 个 micro-batch 必须全部完成前向后，才开始反向传播（以 $p = 4, m = 8$ 为例）：

```text
GPipe (p=4, m=8) 时空调度图（F: 前向, B: 反向, .: 气泡空闲）
Stage 0: |F1|F2|F3|F4|F5|F6|F7|F8| . | . | . | . | . | . |B8|B7|B6|B5|B4|B3|B2|B1|
Stage 1: | .|F1|F2|F3|F4|F5|F6|F7|F8 | . | . | . | . |B8|B7|B6|B5|B4|B3|B2|B1| . |
Stage 2: | .| .|F1|F2|F3|F4|F5|F6|F7 |F8 | . | . |B8|B7|B6|B5|B4|B3|B2|B1| . | . |
Stage 3: | .| .| .|F1|F2|F3|F4|F5|F6 |F7 |F8 |B8|B7|B6|B5|B4|B3|B2|B1| . | . | . |
         |<-- 填充 (p-1)t_F -->|<-- 满载 -->|    |<-- 反向排空 (p-1)t_B -->|
```

**逐步推导气泡率 $r_{\text{bubble}}$**：
1. **理想满载计算时间（无气泡）**：任意一个 Stage 必须执行 $m$ 次前向与 $m$ 次反向：
   $$T_{\text{ideal}} = m (t_F + t_B)$$
2. **气泡总时间**：以最清晰的 Stage 3（或任意 Stage 的总空隙）观察，前向启动等待 $(p - 1)$ 个 $t_F$，最后反向结束后其他 Stage 排空等待 $(p - 1)$ 个 $t_B$，因此每个 Stage 的总气泡时间为：
   $$T_{\text{bubble}} = (p - 1)(t_F + t_B)$$
3. **总迭代时间**：
   $$T_{\text{total}} = T_{\text{ideal}} + T_{\text{bubble}} = (m + p - 1)(t_F + t_B)$$
4. **流水线气泡率（Bubble Fraction）**：
   $$r_{\text{bubble}} = \frac{T_{\text{bubble}}}{T_{\text{total}}} = \frac{(p - 1)(t_F + t_B)}{(m + p - 1)(t_F + t_B)} = \frac{p - 1}{m + p - 1}$$

**GPipe 的致命短板**：为了压低气泡率（例如令 $r_{\text{bubble}} < 10\%$），必须取 $m \ge 9(p - 1)$。但 GPipe 在所有 $m$ 个前向都结束后才开始反向，意味着每个 Stage 必须同时把 **$m$ 个 micro-batch 的中间激活全部留在显存里**——峰值激活显存随 $m$ 线性爆炸（$O(m)$）！

### 3.2 1F1B 调度（PipeDream-Flush / Megatron 1F1B）：解耦气泡与显存

**1F1B（One-Forward-One-Backward）** 的核心洞察是：**只要有一个 micro-batch 到达最后一个 Stage，就立刻触发它的反向传播并释放激活显存**，使稳态阶段严格按照“做一次前向、做一次反向”的节奏交替推进：

```text
1F1B (p=4, m=8) 时空调度图（预热 Warmup -> 稳态 1F1B -> 排空 Cooldown）
Stage 0: |F1|F2|F3|F4|B1|F5|B2|F6|B3|F7|B4|F8|B5|B6|B7|B8|
Stage 1: | .|F1|F2|F3|F4|B1|F5|B2|F6|B3|F7|B4|F8|B5|B6|B7|B8| . |
Stage 2: | .| .|F1|F2|F3|B1|F4|B2|F5|B3|F6|B4|F7|B5|F8|B6|B7|B8| . | . |
Stage 3: | .| .| .|F1|B1|F2|B2|F3|B3|F4|B4|F5|B5|F6|B6|F7|B7|F8|B8| . | . | . |
         |<-- Warmup -->|<------ 1F1B 稳态 (激活即用即放) ------>|<- Cooldown ->|
```

观察上述调度图可得出两条极其漂亮的工程结论：
1. **气泡率完全不变**：Warmup 与 Cooldown 合计的空闲时间依然是 $(p - 1)(t_F + t_B)$，因此气泡率仍是：
   $$r_{\text{bubble}}^{\text{1F1B}} = \frac{p - 1}{m + p - 1}$$
2. **峰值激活显存从 $O(m)$ 骤降至 $O(p)$**：编号为 $i \in \{0, 1, \dots, p-1\}$ 的 Stage 在 Warmup 阶段最多连续发出 $p - i$ 个前向，进入稳态后每产生 1 个新前向激活立刻消费并释放 1 个旧反向激活。因此 Stage 0 峰值仅需缓存 **$p$ 个** micro-batch 的激活，Stage $p-1$ 仅需缓存 **1 个**！这让系统可以放心增大 $m$（例如 $m = 4p$ 或 $8p$）来压低气泡率，而**完全不增加激活显存**。

### 3.3 交错 1F1B（Interleaved 1F1B）：进一步压缩气泡

当 $m$ 受全局 batch size 上限约束无法继续增大时，Megatron-LM 提出将模型划分为 $v \cdot p$ 个更细的虚拟阶段（Virtual Pipeline Stages），每张卡循环负责 $v$ 个非连续块（例如 4 卡 $v=2$ 时，GPU 0 负责层块 1 和 5，GPU 1 负责层块 2 和 6）。

每块耗时缩小为 $t_F / v$ 和 $t_B / v$，气泡总时间缩小 $v$ 倍至 $\frac{p - 1}{v}(t_F + t_B)$，于是交错 1F1B 的气泡率降为：

$$r_{\text{bubble}}^{\text{Interleaved}} = \frac{p - 1}{v \cdot m + p - 1}$$

| 流水线调度方案 | 气泡率 $r_{\text{bubble}}$ | 峰值激活缓存（Stage 0） | 阶段间 P2P 通信总量 |
| :--- | :---: | :---: | :---: |
| **GPipe** | $\dfrac{p - 1}{m + p - 1}$ | $m$ 个 micro-batch | $1\times$ |
| **非交错 1F1B** | $\dfrac{p - 1}{m + p - 1}$ | $p$ 个 micro-batch | $1\times$ |
| **交错 1F1B（$v$ 虚拟块）** | $\dfrac{p - 1}{v \cdot m + p - 1}$ | $\approx p \cdot (1 + \frac{p-1}{p v})$（略增） | **$v\times$** |

---

## 四、序列并行与上下文并行（SP / CP）：从 1D Ring Attention 到 LongVILA 2D 混合并行

当上下文长度 $S$ 扩展到 $128\text{K}$ 甚至 $1\text{M}$ Token（如长视频理解模型 LongVILA）时，即使 $B = 1$，单卡也会被注意力层的 $O(S)$ 激活显存与 $O(S^2)$ 计算量撑爆。此时必须沿序列维度 $S$ 进行切分——即**上下文并行（Context Parallelism, CP）**或**序列并行（Sequence Parallelism, SP）**。

![LongVILA 中的 2D 序列并行架构：对比跨节点 1D Ring Attention 导致的节点内 900 GB/s 带宽闲置，以及节点内 All-to-All 重分区与节点间 Ring Attention 结合的 2D Attention 机制](/assets/images/lec20_s07.png)

### 4.1 1D Ring Attention 的通信-计算重叠条件

将长度为 $S$ 的序列均分到 $P$ 张卡，每张卡持有长度为 $c = S / P$ 的 $Q_i, K_i, V_i \in \mathbb{R}^{c \times H}$。在环形通信中：
- 第 $r$ 轮（$r = 0, \dots, P-1$）：每张卡使用本地固定的 $Q_i$ 与当前手头的 $(K_{(i-r)\bmod P}, V_{(i-r)\bmod P})$ 计算分块 FlashAttention（利用在线 Softmax 累乘修正统计量 $m_i, l_i$），同时通过异步点对点通信（`Isend`/`Irecv`）将当前 $(K, V)$ 块发送给环上的下一张卡。
- **通信完全隐藏的硬件条件**：每轮需要传输 $K, V$ 两个块（共 $2 \cdot B \cdot c \cdot H \cdot b$ 字节，若为 GQA 则按 $N_{kv}/N_h$ 缩小），每轮的注意力矩阵乘（$Q K^\top$ 与 $P V$）计算量为 $4 B c^2 H$ FLOPs（因果掩码下平均减半或借助 Zig-Zag 负载均衡）。要让通信被计算完全掩盖，必须满足 $T_{\text{comm}} \le T_{\text{comp}}$：

$$\frac{2 B c H \cdot b}{\text{BW}_{\text{link}}} \;\le\; \frac{4 B c^2 H}{F_{\text{GPU}}} \quad \Longrightarrow \quad c = \frac{S}{P} \;\ge\; \frac{b \cdot F_{\text{GPU}}}{2 \cdot \text{BW}_{\text{link}}}$$

代入 H100 参数感受量级（$F_{\text{GPU}} \approx 600\text{ TFLOPS}$ 有效算力，$b = 2$ 字节）：
- 若跑在节点内 NVLink（$\text{BW} \approx 450\text{ GB/s}$），仅需单卡块长 $c \ge 1333$ Token 即可完全掩盖通信；
- 若跨节点跑 1D Ring，整个环被最慢的节点间链路（$\text{BW} = 50\text{ GB/s}$）卡死，阈值飙升至 $c \ge 12{,}000$ Token！与此同时，节点内部其余 900 GB/s 的 NVLink 全互联端口全部闲置（即 Slide 7 左侧标红指出的 **Under-utilization of intra-node bandwidth**）。

### 4.2 DeepSpeed-Ulysses（All-to-All）与 LongVILA 2D 序列并行

**DeepSpeed-Ulysses** 采取了另一种正交思路：在进入 Attention 之前，用一次 **All-to-All** 集合通信完成张量重排——把“**序列切分、全注意力头**” $[B, S/P_{\text{intra}}, N_h, d_h]$ 转置为“**全序列、头切分**” $[B, S, N_h/P_{\text{intra}}, d_h]$。随后每张卡对分配到的头独立调用标准 FlashAttention，算完再用一次 All-to-All 转回序列切分。
- **优势**：All-to-All 同时激活节点内全部 NVLink 通道（900 GB/s 满血吃满），且通信量不随 $P$ 增大而反复多轮传递；
- **瓶颈**：并行度受限于注意力头数 $N_h$（尤其在 GQA 中受限于 $N_{kv}$），且跨节点做全局 All-to-All 会触发严重的跨交换机拥塞。

**LongVILA 2D Sequence Parallelism（Slide 7 右侧）**将两者按物理带宽层次解耦：
- **内层（节点内，规模 $P_{\text{intra}} \le 8$）**：执行 **Ulysses All-to-All 重分区**，跑满 900 GB/s 机内 NVLink，且 $P_{\text{intra}} \le N_{kv}$ 极易满足；
- **外层（节点间，规模 $P_{\text{inter}}$）**：执行 **Ring Attention**，仅使用跨节点 50 GB/s 点对点环形链路，且同一节点内多张 GPU 分别与相邻节点的对等 GPU 并行成环，将跨节点聚合带宽也充分打满！

---

## 五、3D（+CP）混合并行硬件拓扑映射与 Alpa 自动编译

### 5.1 3D 并行硬件拓扑映射铁律

假设集群总 GPU 数为 $N = d \times p \times t$（分别代表数据并行度 DP、流水线并行度 PP、张量并行度 TP；若叠加长上下文则将 $d$ 进一步拆分为 $d_{\text{DP}} \times d_{\text{CP}}$）。设计映射的核心准则是：**按通信强度与同步频率，从高到低依次绑定到硬件带宽金字塔的从内到外**。

| 并行维度 | 通信模式 | 同步频率与临界路径敏感度 | 推荐硬件绑定层级 |
| :--- | :--- | :--- | :--- |
| **TP（张量并行） / Ulysses-SP** | All-Reduce / All-to-All | **极高**（每层前/反向各 2 次，位于关键路径） | **最内层：单机 NVLink / NVSwitch（900 GB/s）** |
| **PP（流水线并行） / Ring-CP** | 点对点 Send/Recv | **中等**（仅跨 Stage 边界传激活，体积较小或可重叠） | **中间层：跨节点 InfiniBand（50–400 Gb/s）** |
| **DP（数据并行 / ZeRO-FSDP）** | All-Reduce / Reduce-Scatter + All-Gather | **最低**（每完整步 1 次，且反向传播期间可逐桶异步重叠） | **最外层：跨节点 / 跨机架网络（InfiniBand / RoCE）** |

**工程拓扑示例：64 卡集群（8 个节点 $\times$ 8 卡/节点）配置 $t=8, p=4, d=2$**

```text
Node 0 [GPU 0..7] ──(TP=8, NVLink 900GB/s)──> Stage 0 ──┐
Node 1 [GPU 0..7] ──(TP=8, NVLink 900GB/s)──> Stage 1   │ PP=4 (跨节点 P2P)
Node 2 [GPU 0..7] ──(TP=8, NVLink 900GB/s)──> Stage 2   │ DP 副本 0
Node 3 [GPU 0..7] ──(TP=8, NVLink 900GB/s)──> Stage 3 ──┘
       ↕  (同阶段同卡号跨节点 All-Reduce: DP=2, 与反向计算重叠)
Node 4 [GPU 0..7] ──(TP=8, NVLink 900GB/s)──> Stage 0 ──┐
Node 5 [GPU 0..7] ──(TP=8, NVLink 900GB/s)──> Stage 1   │ PP=4 (跨节点 P2P)
Node 6 [GPU 0..7] ──(TP=8, NVLink 900GB/s)──> Stage 2   │ DP 副本 1
Node 7 [GPU 0..7] ──(TP=8, NVLink 900GB/s)──> Stage 3 ──┘
```

### 5.2 Alpa 自动并行编译器：两层数学规划拆解

面对 MoE、多模态或非均匀网络，手工枚举 3D 并行组合往往次优甚至 OOM。Alpa（Slides 10–14）的关键创见是将并行策略按集群通信结构正交分解为**算子间（Inter-op）**与**算子内（Intra-op）**两级搜索：

![Alpa 统一分布式训练编译器架构与性能基准：Inter-op Pass 与 Intra-op Pass 结合代价估计完成自动搜索，在 GPT（最高 39B）上媲美手动优化系统，在 GShard MoE（最高 70B）上最高超越手动基线 8 倍](/assets/images/lec20_s14.png)

1. **内层 Intra-op Pass（0-1 整数线性规划，ILP）**：
   - 给定某个 Stage 包含的算子子图 $V_s$ 与分配到的设备子网格（如 $2 \times 4$ 网格），每个算子 $v \in V_s$ 有若干合法的切分策略（如 `matmul` 的 DP、列切分 Type 1、归约维切分 Type 2 + All-Reduce）。
   - 为每个算子引入 one-hot 决策向量 $s_v \in \{0, 1\}^{|A_v|}$（满足 $\sum_i s_{v, i} = 1$），最小化该 Stage 的单步执行总代价：
     $$\min_{\{s_v\}} \sum_{v \in V_s} s_v^\top (c_v^{\text{comp}} + c_v^{\text{comm}}) + \sum_{(u, v) \in E_s} s_u^\top R_{u,v} s_v$$
     其中 $R_{u,v}$ 为相邻算子输出/输入切分方式不匹配时的 **Resharding 通信代价矩阵**（通过线性化辅助变量转化为标准 0-1 ILP，借助商用/开源求解器在秒级求得全局最优）。
2. **外层 Inter-op Pass（动态规划，DP）**：
   - 将整个计算图的拓扑排序切分为 $S$ 个流水线 Stage，并为每个 Stage 分配子网格尺寸 $(n_s, m_s)$。
   - 回顾 1F1B 流水线总耗时（共有 $B$ 个 micro-batch）：
     $$T_{\text{pipeline}} = \sum_{s=1}^{S} t_s + (B - 1) \cdot \max_{1 \le s \le S} t_s$$
     Alpa 外层枚举最慢瓶颈 Stage 耗时上限 $t_{\max}$，内层通过 DP 最小化 $\sum t_s$（在满足单 Stage 耗时 $t_s \le t_{\max}$ 且不超显存的前提下，调用 Intra-op ILP 查表获取精确 $t_s$），最终求得整图最优流水线划分。

这解释了 Slide 14 右侧的惊人结果：对于高度规则的 GPT（39B），Alpa 自动发现了与 Megatron-LM 几乎一致的 3D 并行方案（性能持平）；而对于具有稀疏路由与不均匀专家分布的 **GShard MoE（70B）**，人工启发式规则极易失配甚至 OOM，Alpa 凭借精确代价模型自动发现最优混合切分，实现最高 **$8\times$ 加速**。

---

## 六、通信瓶颈的 $\alpha$-$\beta$ 理论模型：带宽 vs 延迟

理解第 2、3、4 部分的关键桥梁是集合通信的 **Hockney $\alpha$-$\beta$ 性能模型**。对于 $N$ 个节点参与、总数据量为 $M$ 字节的 **Ring All-Reduce**（由 $N-1$ 步 Reduce-Scatter 与 $N-1$ 步 All-Gather 组成），总耗时为：

$$T_{\text{Ring-AR}}(N, M) = \underbrace{2(N - 1)\alpha}_{\text{延迟项（与 } M \text{ 无关）}} + \underbrace{2 \frac{N - 1}{N} \cdot \frac{M}{B}}_{\text{带宽项（由传输体积主导）}}$$

其中 $\alpha$ 为单跳网络启动与传播延迟（Latency），$B$ 为链路带宽（Bandwidth）。

![不同网络延迟层级下的归一化分布式训练吞吐：从机架内 1us、同数据中心 1–10ms 到家庭无线 100ms（变慢 1.4 倍）及跨洲广域网 500ms–1s（变慢 3.5 至 5.8 倍）](/assets/images/lec20_s22.png)

![带宽与延迟的本质差异：带宽既可通过稀疏/量化梯度压缩至 0.1%，也可通过从百兆以太网、25Gbps 光纤到 400Gbps InfiniBand 的硬件升级不断提升；而延迟受限于物理光速与信号拥塞](/assets/images/lec20_s63.png)

由 $\alpha$-$\beta$ 公式一目了然：
1. **数据中心内（$\alpha \approx 1\,\mu\text{s} \sim 1\,\text{ms}$）**：第一项几乎为零，瓶颈完全落在第二项 $\frac{M}{B}$。因此解决方向是**压小分子 $M$（梯度压缩）**或**拉大分母 $B$（升级 InfiniBand/NVLink）**。
2. **无线 / 跨洲广域网（$\alpha \approx 100\,\text{ms} \sim 1\,\text{s}$）**：即便用 DGC 将 $M$ 压缩 1000 倍使带宽项趋近于零，每次同步仍要硬扛 $O(\alpha)$ 的光速往返延迟（上海到波士顿光速 RTT $\ge 162\text{ ms}$），因此**梯度压缩治标不治本，必须依靠延迟梯度平均（DGA）打破串行同步屏障**。

---

## 七、梯度压缩深度推导：DGC、PowerSGD 与梯度量化

### 7.1 DGC 动量修正的严格代数证明（为什么必须累积速度而非梯度）

这是本讲（Slides 29–43）最精妙的数学洞察。考虑单个参数 $w$ 在第 $t$ 步和第 $t+1$ 步均因梯度幅值未达阈值而被推迟发送，直到第 $t+1$ 步才触发同步更新。

1. **基准：标准 Momentum SGD（无延迟，每步都更新）**
   $$u_t = m u_{t-1} + g_t, \qquad w_t = w_{t-1} - \eta u_t$$
   $$u_{t+1} = m u_t + g_{t+1} = m^2 u_{t-1} + m g_t + g_{t+1}$$
   两步累计产生的总权重位移为：
   $$w_{t-1} - w_{t+1} = \eta (u_t + u_{t+1}) = \eta \Big[(m + m^2) u_{t-1} + (1 + m) g_t + g_{t+1}\Big]$$
   更一般地，延迟 $T$ 步期间，第 $t$ 步的梯度 $g_t$ 在连续权重更新中应累积贡献系数 $(1 + m + m^2 + \dots + m^{T-1})$，而在速度项 $u$ 中的残留系数应为 $m^{T-1}$。

2. **错误做法：直接累积梯度再算动量（无动量修正）**
   设第 $t$ 步被剪枝，将 $g_t$ 暂存在残差缓冲区，第 $t+1$ 步把累加梯度 $\tilde{g}_{t+1} = g_t + g_{t+1}$ 一次性发给服务器上的 Momentum 优化器：
   $$u_{t+1}^{\text{wrong}} = m u_{t-1} + (g_t + g_{t+1}), \qquad w_{t-1} - w_{t+1}^{\text{wrong}} = \eta \big[m u_{t-1} + g_t + g_{t+1}\big]$$
   **对比误差**：$g_t$ 完全丢失了因子 $m$（少走了一步动量惯性），旧速度 $u_{t-1}$ 少衰减了一次 $m$ 且漏掉一步位移！当稀疏度高达 $99.9\%$ 时，一个微小梯度平均要等 $\sim 1000$ 步才被发送，若忽略这上千步中的动量因子 $m \approx 0.9$，优化轨迹会彻底偏离（ResNet-110 掉点 $-1.56\%$）。

3. **DGC 正确做法：本地累积速度（Momentum Correction）**
   在每个工作节点本地维护两个状态缓冲区——速度 $u_{k,t}$ 与速度累加器 $v_{k,t}$：
   $$u_{k,t} = m \cdot u_{k,t-1} + g_{k,t}$$
   $$v_{k,t} = v_{k,t-1} + u_{k,t}$$
   每次仅对 $v_{k,t}$ 取 Top-$k$ 生成掩码 $\text{Mask}_t$ 发送给服务器，并在本地将**已发送位置**的 $u_{k,t}$ 与 $v_{k,t}$ 同时清零（未发送位置继续按上述公式滚动累积）。
   验证两步延迟的情况（第 $t$ 步未发，第 $t+1$ 步发送）：
   $$v_{t+1} = v_{t-1} + u_t + u_{t+1} = (m + m^2) u_{t-1} + (1 + m) g_t + g_{t+1}$$
   服务器收到后直接执行 $w_{t+1} = w_{t-1} - \eta v_{t+1}$，其**总权重位移与标准 Momentum SGD 逐项恒等**！

### 7.2 为什么 $99.9\%$ 稀疏度只换来 $277\times \sim 608\times$ 压缩，且在 All-Reduce 中会变稠密？

1. **压缩比折损账本（Slide 49）**：
   - 假设发送 $0.1\%$ 的非零 FP32 梯度（32 bit），同时必须附带位置索引（如游程编码 Run-Length Encoding 平均约需 16–32 bit/非零元），仅索引就使单元素开销扩大 $1.5\times \sim 2\times$（上限降至 $500\times \sim 667\times$）。
   - 此外，Bias、BatchNorm 缩放/偏移等小维度参数不参与剪枝，若模型中这类参数或全连接/卷积比例偏高（如 ResNet-50 / VGG 架构中大量 BN 与卷积层；注：原讲义 Slide 49 标注为 VGG 的 $97.49\text{ MB}$ 表格数据实际对应 DGC 原论文中的 ResNet-50 参数量），实际有效压缩比便落在 $277\times \sim 608\times$。
2. **稀疏 Ring All-Reduce 的密度膨胀公式（Slide 52）**：
   若 $N$ 张卡各自独立按概率 $d$（例如 $d = 0.001$）选出非零梯度，在 Ring All-Reduce 合并全部 $N$ 张卡的非零支撑集后，输出张量的期望非零密度为：
   $$d_{\text{out}} = 1 - (1 - d)^N \approx N \cdot d \quad (\text{当 } N d \ll 1)$$
   当 $N = 1024$ 卡时，$1 - 0.999^{1024} \approx 64.1\%$——原本极度稀疏的梯度在聚合后彻底变成了**稠密张量**，通信加速荡然无存！

### 7.3 PowerSGD：用低秩分解根治稀疏不规则性

PowerSGD（Slides 53–54）直接把 $m \times n$ 维度的误差反馈梯度矩阵 $M_t = G_t + \Delta_t$ 近似为秩为 $r$（如 $r = 2$ 或 $4$）的两个细长稠密矩阵之积 $M_t \approx P Q^\top$（其中 $P \in \mathbb{R}^{m \times r}, Q \in \mathbb{R}^{n \times r}$）：

1. **单步子空间幂迭代（复用上一步的 $Q_{t-1}$ 省去完整 SVD）**：
   - 计算 $P_t = M_t Q_{t-1} \in \mathbb{R}^{m \times r}$，对 $P_t$ 做跨卡 **稠密 All-Reduce** 并正交化得到 $\hat{P}_t = \text{Orth}(\bar{P}_t)$；
   - 计算 $Q_t = M_t^\top \hat{P}_t \in \mathbb{R}^{n \times r}$，对 $Q_t$ 做跨卡 **稠密 All-Reduce** 得到 $\bar{Q}_t$；
   - 重建低秩全局梯度 $\bar{M}_t = \hat{P}_t \bar{Q}_t^\top$，并在本地更新误差残差 $\Delta_{t+1} = M_t - \hat{P}_t Q_t^\top$。
2. **压缩比**：单步双向通信元素数由 $mn$ 降为 $r(m + n)$，压缩比为：
   $$\text{CR}_{\text{PowerSGD}} = \frac{mn}{r(m + n)}$$
   以 $m = n = 4096, r = 2$ 为例，压缩比高达 **$1024\times$**，且由于所有节点传输的 $P_t, Q_t$ 形状完全一致，可直接跑满 NCCL 稠密 Ring All-Reduce 硬件流水线。

### 7.4 梯度量化三路线数学对比与 TernGrad 无偏性证明

| 量化方法 | 量化规则与重建公式 | 是否需要误差反馈（EF） | 核心优缺点 |
| :--- | :--- | :---: | :--- |
| **1-Bit SGD**（Seide 2014） | 按列计算正/负元素均值 $\mu^+, \mu^-$，发送 1-bit 符号 + 列缩放因子 | **需要**（$\Delta_t$） | 压缩比接近 $32\times$，但需维护同尺寸残差显存 |
| **Threshold Quantization**（Strom 2015） | $|g_i + \Delta_i| \ge \tau$ 时发送 $\text{sign}(\cdot)\cdot\tau$，否则为 $0$ | **需要**（$\Delta_t$） | 兼具稀疏与 1-bit 量化，但阈值 $\tau$ 对超参极敏感 |
| **TernGrad**（Wen 2017） | $s = \|g\|_\infty$，令 $b_i \sim \text{Bernoulli}(|g_i|/s)$，输出 $s \cdot \text{sign}(g_i) \cdot b_i \in \{-s, 0, +s\}$ | **不需要**（在线无偏） | 零额外显存开销；代价是引入随机量化方差 |

**TernGrad 无偏性与方差上界推导（Slide 60）**：
记 $s = \max_j |g_j| = \|g\|_\infty$，$Q(g_i) = s \cdot \text{sign}(g_i) \cdot b_i$，其中 $P(b_i = 1) = \frac{|g_i|}{s}$：
1. **无偏性**：
   $$\mathbb{E}[Q(g_i)] = s \cdot \text{sign}(g_i) \cdot \mathbb{E}[b_i] = s \cdot \text{sign}(g_i) \cdot \frac{|g_i|}{s} = g_i$$
2. **方差上界**：
   $$\text{Var}[Q(g_i)] = s^2 \cdot \text{Var}[b_i] = s^2 \cdot \frac{|g_i|}{s}\left(1 - \frac{|g_i|}{s}\right) = s |g_i| - g_i^2 \le \frac{s^2}{4}$$
   由此可见，若梯度向量中存在个别极大离群值导致 $s = \|g\|_\infty$ 过大，量化方差会显著放大——工程中通常配合**梯度裁剪（Gradient Clipping）**或**分组量化（Layer-wise / Bucket-wise Scaling）**来抑制 $s$。

---

## 八、延迟梯度平均（DGA）：时序重叠与陈旧性修正的方差缩减本质

### 8.1 同步 SGD vs DGA 硬件流水线时序对比

设单步本地计算耗时 $T_{\text{comp}}$，单次跨节点同步通信（高延迟）耗时 $T_{\text{comm}}$。令延迟步数 $D = \lceil T_{\text{comm}} / T_{\text{comp}} \rceil$（下图取 $D = 3$）：

```text
1. 标准同步 SGD（串行阻塞，吞吐暴跌）:
计算流: | C1 | <--- 阻塞等待 Comm(1) ---> | C2 | <--- 阻塞等待 Comm(2) ---> | C3 |
通信流:      |======== Comm(1) ==========|      |======== Comm(2) ==========|

2. 延迟梯度平均 DGA (D=3，通信完全隐藏在计算背后):
计算流: | C1 | C2 | C3 | C4(用avg1) | C5(用avg2) | C6(用avg3) | ...
通信流:      |=== Comm(1) ===|
                  |=== Comm(2) ===|
                       |=== Comm(3) ===|
```

只要满足 $D \cdot T_{\text{comp}} \ge T_{\text{comm}}$，网络延迟就被完全吸收，单步有效耗时回归纯计算时间 $T_{\text{comp}}$！

### 8.2 梯度修正项的数学本质：为何比直接替换好这么多？

回顾 Slide 72 中节点 $j$ 在第 $i$ 步的 DGA 更新公式：

$$w^{(i+1, j)} = w^{(i, j)} - \eta \Big(\underbrace{\nabla w^{(i, j)}}_{\text{当前新鲜本地梯度}} + \underbrace{\overline{\nabla w}^{(i - D)} - \nabla w^{(i - D, j)}}_{\text{跨节点一致性纠偏项 } \delta_{\text{sync}}^{(i-D, j)}}\Big)$$

将平均梯度展开为所有 $K$ 个节点的均值 $\overline{\nabla w}^{(i-D)} = \frac{1}{K} \sum_{k=1}^{K} \nabla w^{(i-D, k)}$，改写括号内的修正方向：

$$\tilde{g}^{(i, j)} = \nabla w^{(i, j)} - \nabla w^{(i - D, j)} + \frac{1}{K}\sum_{k=1}^{K} \nabla w^{(i - D, k)} = \nabla w^{(i, j)} + \frac{1}{K}\sum_{k \neq j} \Big(\nabla w^{(i - D, k)} - \nabla w^{(i - D, j)}\Big)$$

这个等式深刻揭示了 DGA 在 $D=20$ 时仍仅掉点 $0.5\%$（而无修正暴跌 $4.5\%$）的两个原因：
1. **保持主梯度的新鲜度**：更新方向保留了当前模型位置 $w^{(i,j)}$ 上刚计算出的**零延迟局部梯度** $\nabla w^{(i,j)}$，避免了用 $D$ 步前的陈旧一阶导数盲目推动当前权重。
2. **SVRG 风格的跨节点方差缩减与一致性校正**：$-\nabla w^{(i-D,j)} + \overline{\nabla w}^{(i-D)}$ 在同一历史时间点 $(i-D)$ 上做差，精准提取出“其他节点与本节点之间的分布漂移差”，既把分散的本地模型拉回全局共识，又抵消了时间步偏移带来的系统性偏差；并且对所有节点求和后：
   $$\frac{1}{K} \sum_{j=1}^{K} \tilde{g}^{(i, j)} = \frac{1}{K} \sum_{j=1}^{K} \nabla w^{(i, j)} = \overline{\nabla w}^{(i)}$$
   **跨所有节点平均后的全局期望更新方向，与无延迟的理想同步 SGD 严格一致！**

---

## 九、深度推导与工程自测题

{% details 自测题 1：64 卡 H100 集群训练 70B 模型的 3D 并行通信与气泡率定量评估 %}
**题目**：某团队在 64 张 H100 GPU（8 个节点 $\times$ 8 卡/节点，机内有效单向 NVLink 带宽 $400\text{ GB/s}$，机间 IB 有效带宽 $50\text{ GB/s}$）上训练一个 80 层、隐藏维 $H = 8192$、BF16（$b = 2$ 字节）的 70B Transformer 模型。采用 3D 并行配置：$t = 8$（TP），$p = 4$（PP，每阶段 20 层），$d = 2$（DP）。全局 batch size 为 $64$ 条序列，序列长度 $S = 4096$，每条 DP 流水线分配 micro-batch 大小 $B_{\text{micro}} = 1$。

1. 计算每条流水线的 micro-batch 数 $m$，以及非交错 1F1B 下的流水线气泡率 $r_{\text{bubble}}$；若开启交错 1F1B 且虚拟阶段数 $v = 4$，气泡率降至多少？
2. 不开启重计算时，计算单卡在单次 micro-batch 前向+反向中，**单个 Stage（20 层）** 产生的 TP 总通信量与机内 NVLink 通信耗时；如果错误地将 $t=8$ 跨节点分布（受限于 50 GB/s），通信耗时将变为多少？

**完整解答**：

1. **流水线气泡率计算**：
   - 由于 $d = 2$ 个数据并行副本平分全局 batch size $64$，每条流水线负责 $64 / 2 = 32$ 条序列；已知 $B_{\text{micro}} = 1$，因此微批次数 $m = 32$。
   - **非交错 1F1B**（$p = 4, m = 32$）：
     $$r_{\text{bubble}} = \frac{p - 1}{m + p - 1} = \frac{4 - 1}{32 + 4 - 1} = \frac{3}{35} \approx 8.57\%$$
   - **交错 1F1B（$v = 4$）**：
     $$r_{\text{bubble}}^{\text{Interleaved}} = \frac{p - 1}{v \cdot m + p - 1} = \frac{3}{4 \times 32 + 3} = \frac{3}{131} \approx 2.29\%$$
     气泡率压缩近 $3.7\times$，代价是跨节点 P2P 激活通信量增大 $4\times$。

2. **TP 通信量与硬件耗时对比**：
   - 单层单次 All-Reduce 的张量体积：
     $$M = B_{\text{micro}} \cdot S \cdot H \cdot b = 1 \times 4096 \times 8192 \times 2\text{ bytes} = 67{,}108{,}864\text{ bytes} = 64\text{ MiB}$$
   - 单层前+反向共 4 次 Ring All-Reduce，单卡单层流量：
     $$V_{\text{TP, layer}} = 4 \times 2 \frac{8 - 1}{8} \times 64\text{ MiB} = 7 \times 64\text{ MiB} = 448\text{ MiB}$$
   - 单个 Stage 包含 20 层，总流量：
     $$V_{\text{TP, stage}} = 20 \times 448\text{ MiB} = 8960\text{ MiB} \approx 9.40\text{ GB}$$
   - **正确映射到机内 NVLink（400 GB/s）**：耗时约 $9.40 / 400 \approx \mathbf{23.5\text{ ms}}$。
   - **错误跨节点（50 GB/s）**：耗时暴涨 $8\times$ 至约 $\mathbf{188.0\text{ ms}}$，几乎吞噬掉整个 Stage 的计算收益。
{% enddetails %}

{% details 自测题 2：DGC 稀疏 Ring All-Reduce 密度膨胀与 PowerSGD 通信比对比 %}
**题目**：某全连接层权重矩阵形状为 $4096 \times 4096$（FP32，每元素 4 字节，共 $64\text{ MiB}$），运行在 $N = 64$ 张 GPU 的数据并行集群上。

1. 若采用独立 Top-$k$ 梯度稀疏化（保留 $d = 0.1\%$ 非零元，附带 32-bit 索引），单卡发出的压缩梯度体积是多少？压缩比是多少？
2. 若 64 张卡直接做无剪枝的稀疏 Ring All-Reduce，合并后的非零密度 $d_{\text{out}}$ 膨胀到多少？此时是否仍有显著压缩效果？
3. 改用秩 $r = 4$ 的 PowerSGD，单卡每步需要参与 All-Reduce 的稠密数据量（$P$ 与 $Q$ 两矩阵合计）是多少？压缩比是多少？

**完整解答**：

1. **DGC 单卡稀疏体积**：
   - 原始元素数：$4096 \times 4096 = 16{,}777{,}216$（$64\text{ MiB}$）。
   - 保留 $0.1\%$ 即约 $16{,}777$ 个非零元。每个非零元需 $4$ 字节值 + $4$ 字节索引 = $8$ 字节，总计 $16{,}777 \times 8 \approx 134\text{ KB} \approx 0.128\text{ MiB}$。
   - 单卡发送压缩比：$64 / 0.128 = \mathbf{500\times}$（这就是索引开销让 $99.9\%$ 稀疏度无法达到 $1000\times$ 的直观来源）。

2. **64 卡稀疏 All-Reduce 密度膨胀**：
   $$d_{\text{out}} = 1 - (1 - 0.001)^{64} \approx 1 - e^{-0.064} \approx 6.20\%$$
   非零密度瞬间膨胀 **$62\times$**！如果再乘以 COO 索引的 $2\times$ 存储开销，聚合后的体积已相当于原稠密张量的 $12.4\%$（有效压缩比跌至仅 $8\times$），且稀疏合并需要昂贵的哈希/排序开销，远不如稠密 All-Reduce 高效。

3. **PowerSGD（$r = 4$）稠密体积与压缩比**：
   - $P \in \mathbb{R}^{4096 \times 4}$ 与 $Q \in \mathbb{R}^{4096 \times 4}$ 合计元素数为 $4 \times (4096 + 4096) = 32{,}768$ 个 FP32 浮点数，总大小仅 $32{,}768 \times 4 = 128\text{ KiB} = 0.125\text{ MiB}$。
   - 压缩比：
     $$\text{CR} = \frac{4096 \times 4096}{4 \times (4096 + 4096)} = \mathbf{512\times}$$
   - 更关键的是，64 卡 All-Reduce 后结果依然是完全规则的 $128\text{ KiB}$ 稠密张量，**完全无密度膨胀、无索引开销**。
{% enddetails %}

{% details 自测题 3：高延迟广域网下 DGA 延迟步数 $D$ 的选取与陈旧性证明 %}
**题目**：某跨地域联邦/分布式集群包含 $K = 8$ 个节点，单步前向+反向本地计算耗时 $T_{\text{comp}} = 40\text{ ms}$，跨地域梯度 All-Reduce 的 RTT 与传输总耗时 $T_{\text{comm}} = 600\text{ ms}$。

1. 在标准同步 SGD 下，单步有效吞吐耗时是多少？GPU 计算利用率是多少？
2. 采用 DGA 时，为完全隐藏通信延迟，最小延迟步数 $D$ 应设为多少？此时理论加速比是多少？
3. 验证 DGA 在第 $i$ 步对所有 $K$ 个节点执行的带修正更新，其节点均值是否严格等于全局无延迟同步梯度 $\overline{\nabla w}^{(i)}$。

**完整解答**：

1. **标准同步 SGD**：
   - 计算与通信严格串行，单步耗时 $T_{\text{sync}} = T_{\text{comp}} + T_{\text{comm}} = 40 + 600 = \mathbf{640\text{ ms}}$。
   - GPU 计算利用率仅为 $40 / 640 = \mathbf{6.25\%}$。

2. **DGA 最小延迟步数 $D$ 与理论加速比**：
   - 要求 $D \cdot T_{\text{comp}} \ge T_{\text{comm}}$，故：
     $$D_{\min} = \left\lceil \frac{600}{40} \right\rceil = \mathbf{15}$$
   - 稳态下每步耗时降为 $T_{\text{comp}} = 40\text{ ms}$，相对同步 SGD 的单节点等待开销理论加速比高达 $640 / 40 = \mathbf{16\times}$（在真实系统因额外内存缓冲与少量通信调度开销略低，但如 Slide 74 所示可在 8 节点上实现 $7.1\times \sim 7.5\times$ 接近线性扩展）。

3. **跨节点平均梯度一致性验证**：
   节点 $j$ 的修正更新梯度为 $\tilde{g}^{(i, j)} = \nabla w^{(i, j)} - \nabla w^{(i - D, j)} + \overline{\nabla w}^{(i - D)}$。对 $j = 1, \dots, K$ 取算术平均：
   $$\frac{1}{K}\sum_{j=1}^{K} \tilde{g}^{(i, j)} = \underbrace{\frac{1}{K}\sum_{j=1}^{K} \nabla w^{(i, j)}}_{\overline{\nabla w}^{(i)}} - \underbrace{\frac{1}{K}\sum_{j=1}^{K} \nabla w^{(i - D, j)}}_{\overline{\nabla w}^{(i - D)}} + \frac{1}{K}\sum_{j=1}^{K} \overline{\nabla w}^{(i - D)} = \overline{\nabla w}^{(i)}$$
   历史项 $-\overline{\nabla w}^{(i - D)}$ 与 $+\overline{\nabla w}^{(i - D)}$ 精确抵消，因此跨节点平均模型权重始终沿着**零延迟的真实同步梯度方向**演化。
{% enddetails %}
