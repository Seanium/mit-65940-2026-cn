本精学指南面向系统级深度学习工程与架构视角，对 MIT 6.5940 Lecture 19（Distributed Training I）的全部核心知识点进行**数学展开、硬件级图解与工程边界剖析**。除完整覆盖讲义中的四大并行范式（DP / PP / TP / SP）外，重点深度推导 **Ring All-Reduce 与 Recursive Halving 的 $\alpha$-$\beta$ 带宽通信模型**、**Deep Gradient Compression（DGC）动量修正证明**、**大 Batch 学习率缩放与 LARS/LAMB 信任比率**，以及 **ZeRO-1/2/3 与 FSDP 的精确显存与通信账本**。

## 一、全局定位与系统瓶颈地图

在高效 AI 系统全栈中，Lecture 19 标志着课程从「单卡推理/压缩优化」跨入「多卡集群大规模训练」。单张顶级加速器（如 NVIDIA A100/H100 80 GB）面临两堵不可逾越的物理墙：

1. **算力时间墙（Compute Wall）**：训练 GPT-3 175B 需要约 $3.1 \times 10^6$ A100 GPU 小时，单卡串行需 **355 年**；即使像 TSM 视频模型（8 帧 ResNet-50，Kinetics 24 万段视频 × 100 epochs）在 6 卡单节点也需要 49 小时 50 分钟，必须借助 256 节点（1536 张 V100）才将迭代周期压至 14 分钟（$211\times$ 加速）。
2. **显存容量墙（HBM Memory Wall）**：单卡训练一个参数量为 $\Psi$ 的混合精度 Adam 模型，静态模型状态即占用 $16\Psi$ 字节。GPT-3 175B 仅模型状态就需 $175\text{B} \times 16\text{ B} = \mathbf{2.8\text{ TB}}$，远超单卡 80 GB HBM（单卡朴素数据并行上限仅 **5.0B**）。

为同时打破这两堵墙，现代分布式训练沿着**硬件互联带宽层级**与**张量计算维度**构筑了四维并行体系：

```text
+-----------------------------------------------------------------------------+
|                    集群硬件互联层级  <--->  并行维度映射                      |
+-----------------------------------------------------------------------------+
|  节点内 NVLink / NVSwitch (600–900 GB/s)  --->  张量并行 (TP) / 序列并行 (SP) |
|     特征：高通信频次（每层多次 All-Reduce / All-to-All），强依赖极低延迟与高带宽  |
+-----------------------------------------------------------------------------+
|  节点间 InfiniBand / RoCE (200–400 Gb/s)  --->  流水线并行 (PP) / 数据并行 (DP)|
|     特征：通信量相对可控或可与反向计算高度重叠（P2P 激活传递 / 梯度 All-Reduce） |
+-----------------------------------------------------------------------------+
```

![Lecture 19 Slide 97：四大并行范式总览——数据并行/序列并行切分数据维度，流水线并行按层切分模型，张量并行按层内权重张量切分模型。](/assets/images/lec19_s97.png)

---

## 二、数据并行与大 Batch 训练动力学（Linear Scaling / LARS / LAMB）

### 2.1 同步数据并行（Synchronous SGD）的数学等价性

在数据并行（DP）中，全局小批次（Global Mini-Batch）$\mathcal{B}$（大小为 $B_{\text{global}} = N \cdot B_{\text{local}}$）被均匀随机切分到 $N$ 张 GPU 上，第 $j$ 张 GPU 持有子批次 $\mathcal{B}_j$ 与完整模型副本 $w^{(t)}$。全局损失梯度满足精确线性可加性：

$$
g^{(t)} = \frac{1}{B_{\text{global}}} \sum_{x \in \mathcal{B}} \nabla \ell(x; w^{(t)}) = \frac{1}{N} \sum_{j=1}^{N} \underbrace{\left( \frac{1}{B_{\text{local}}} \sum_{x \in \mathcal{B}_j} \nabla \ell(x; w^{(t)}) \right)}_{g_j^{(t)}}
$$

只要在每次参数更新前，通过集合通信精确计算平均梯度 $g^{(t)} = \frac{1}{N}\sum_{j=1}^N g_j^{(t)}$，同步数据并行在数学上就与**单卡使用 $B_{\text{global}}$ 大批次训练完全等价**（忽略浮点加法结合律引起的极微小舍入误差）。

<div class="callout" markdown="1">
**工程洞察：PyTorch DDP 如何隐藏通信开销？**
朴素实现会等待整个反向传播结束再对所有参数做一次大 All-Reduce，导致通信完全暴露在关键路径上。工程实现（如 PyTorch `DistributedDataParallel`）将参数按反向传播的逆序分组为固定大小的 **Gradient Buckets（通常 25 MB）**：当浅层仍在执行反向计算时，已经算完梯度的深层 Bucket 立即异步触发 `AllReduce`，实现**反向计算与梯度通信的流水线重叠（Overlap）**。
</div>

### 2.2 大 Batch 训练难题：线性学习率缩放与 Warmup 推导

当我们把 GPU 数量从 1 扩展到 $k$（即 $B_{\text{global}} = k B_0$）时，每个 epoch 的参数更新步数缩减为原来的 $1/k$。如果不调整学习率，模型在相同 epoch 内走过的参数空间距离严重不足，收敛显著变慢。

**线性学习率缩放准则（Linear Scaling Rule，Goyal et al. 2017）** 提出：当 Batch Size 扩大 $k$ 倍时，学习率应同比例放大：

$$
\eta' = k \cdot \eta
$$

**其背后的数学直觉推导如下**：对比「小批次连续走 $k$ 步」与「$k$ 倍大批次走 1 步」的参数变化量：

- 小批次（步长 $\eta$）连续更新 $k$ 步：
  $$
  w_{t+k} = w_t - \eta \sum_{i=0}^{k-1} \nabla \ell(\mathcal{B}_{t+i}; w_{t+i})
  $$
- $k$ 倍大批次（步长 $\eta'$）更新 1 步：
  $$
  w'_{t+1} = w_t - \eta' \cdot \frac{1}{k} \sum_{i=0}^{k-1} \nabla \ell(\mathcal{B}_{t+i}; w_t)
  $$

若在训练稳定阶段满足局部近似 $\nabla \ell(\mathcal{B}_{t+i}; w_{t+i}) \approx \nabla \ell(\mathcal{B}_{t+i}; w_t)$，要使 $w'_{t+1} \approx w_{t+k}$，必须令 $\eta' / k = \eta$，即 **$\eta' = k\eta$**。同时，大批次使梯度估计的方差缩小为原来的 $1/k$（$\text{Var}(g_{\text{large}}) = \frac{1}{k}\text{Var}(g_{\text{small}})$），为更大的步长提供了信噪比支撑。

**为什么必须配合 Gradual Warmup？** 在训练初期（前几个 epoch），权重处于随机初始化状态，曲率剧烈变化，近似假设 $\nabla \ell(\cdot; w_{t+i}) \approx \nabla \ell(\cdot; w_t)$ 严重失效。若直接施加巨大的 $\eta' = k\eta$，单步更新就会跳出平滑盆地导致 Loss 爆炸（NaN）。因此需在前 $T_{\text{warmup}}$ 步将学习率从基准 $\eta$ 线性爬坡至 $k\eta$。

### 2.3 突破极限 Batch Size：LARS 与 LAMB 的逐层信任比率

当 Batch Size 进一步扩大到 $32\text{K}$ 甚至 $64\text{K}$ 以上（如 SUMMIT 1536 卡训练或 BERT 预训练），即便使用 Linear Scaling + Warmup 仍会泛化崩塌。You et al. 发现根本原因在于**不同网络层的权重范数 $\|w_l\|_2$ 与梯度范数 $\|\nabla L(w_l)\|_2$ 的比值存在数量级差异**：若所有层共享同一个巨大的全局学习率，梯度占比极高的层会瞬间发散，而梯度占比极小的层几乎停滞。

**1. LARS（Layer-wise Adaptive Rate Scaling，适用于 SGD+Momentum，如 ResNet/TSM 视觉大 Batch 训练）**：

为每一层 $l$ 定义独立的**信任比率（Trust Ratio）** $\lambda_l$，强制每一层的单步更新幅值与该层当前权重范数保持固定比例：

$$
\lambda_l = \eta_{\text{trust}} \cdot \frac{\|w_l\|_2}{\|\nabla L(w_l)\|_2 + \beta \|w_l\|_2}
$$

其中 $\eta_{\text{trust}} \ll 1$（典型值 $0.001$）为信任系数，$\beta$ 为权重衰减（Weight Decay）。第 $l$ 层的动量更新变为：

$$
v_l^{(t+1)} = m \cdot v_l^{(t)} + \gamma_t \cdot \lambda_l \cdot \big(\nabla L(w_l^{(t)}) + \beta w_l^{(t)}\big), \qquad w_l^{(t+1)} = w_l^{(t)} - v_l^{(t+1)}
$$

可以看到，由于分子分母的范数归一化，每层的相对更新量 $\frac{\|\Delta w_l\|_2}{\|w_l\|_2}$ 被严格锚定在 $\gamma_t \eta_{\text{trust}}$ 附近，彻底消除了跨层步长失衡。

**2. LAMB（Layer-wise Adaptive Moments Optimizer for Batch Training，适用于 AdamW，如 BERT/LLM 大 Batch 训练）**：

LAMB 将 LARS 的逐层信任比率推广到自适应二阶矩优化器（AdamW）。首先计算标准 AdamW 的未缩放更新方向 $r_l^{(t)}$：

$$
m_l^{(t)} = \beta_1 m_l^{(t-1)} + (1-\beta_1) g_l^{(t)}, \qquad v_l^{(t)} = \beta_2 v_l^{(t-1)} + (1-\beta_2) (g_l^{(t)})^2
$$

$$
\hat{m}_l^{(t)} = \frac{m_l^{(t)}}{1-\beta_1^t}, \qquad \hat{v}_l^{(t)} = \frac{v_l^{(t)}}{1-\beta_2^t}, \qquad r_l^{(t)} = \frac{\hat{m}_l^{(t)}}{\sqrt{\hat{v}_l^{(t)}} + \epsilon} + \lambda_{\text{wd}} w_l^{(t)}
$$

随后以逐层信任比率对 $r_l^{(t)}$ 进行重缩放：

$$
w_l^{(t+1)} = w_l^{(t)} - \eta_t \cdot \frac{\phi(\|w_l^{(t)}\|_2)}{\|r_l^{(t)}\|_2} \cdot r_l^{(t)}
$$

其中 $\phi(\cdot)$ 通常取截断恒等函数 $\min(\max(\|w_l\|_2, c_{\min}), c_{\max})$（防止权重接近零时锁死更新）。借助 LAMB，BERT-Large 的有效 Batch Size 可从 512 无损扩展至 **65,536**，训练时间从 3 天压缩至 **76 分钟**。

---

## 三、集合通信原语与 Ring All-Reduce 带宽数学推导

### 3.1 $\alpha$-$\beta$ 网络通信代价模型

在分布式系统分析中，两节点之间传输大小为 $M$ 字节的数据所需时间通常由经典的 **Hockney $\alpha$-$\beta$ 模型**刻画：

$$
T(M) = \alpha + \frac{M}{B} = \alpha + \beta M
$$

- $\alpha$：固定**启动延迟（Latency）**（包含软件栈开销、网络跳数传播延迟，NVLink 约数微秒，InfiniBand 约 $2\text{–}10\,\mu\text{s}$）；
- $B$（或 $\beta = 1/B$）：单节点单向可用**链路带宽（Bandwidth）**（单位：Bytes/s）。

### 3.2 为什么参数服务器（PS）在规模扩展时必然崩溃？

设模型梯度总大小为 $M$ 字节，集群有 $N$ 个 Worker 与 1 个中心 Parameter Server：

- **Push & Sum（Reduce）**：PS 必须接收全部 $N$ 个 Worker 发来的各 $M$ 字节梯度，总入站流量为 $N \cdot M$；
- **Replicate & Pull（Broadcast）**：PS 必须向全部 $N$ 个 Worker 各自发送 $M$ 字节更新权重，总出站流量为 $N \cdot M$。

即使全双工链路支持收发并行，单步通信耗时仍由中心 PS 的单机带宽决定：

$$
T_{\text{PS}} = 2\alpha + \frac{2NM}{B_{\text{PS}}} = \Theta(N)
$$

当 $N$ 从 8 增至 1024 时，中心 PS 的通信延迟暴涨 **128 倍**！这迫使现代训练系统全面转向**去中心化集合通信（All-Reduce）**。

### 3.3 Ring All-Reduce 的精确两阶段推导（Bandwidth-Optimal 证明）

注意：讲义 Slide 55 给出了环形单向传递的概念级伪代码；在实际高性能通信库（如 NVIDIA NCCL、Baidu/Horovod Ring All-Reduce）中，为了将**单卡总通信量降至与 $N$ 无关的常数级**，Ring All-Reduce 将每个节点上大小为 $M$ 字节的梯度张量**均匀切分为 $N$ 个分块（Chunks）**，每块大小为 $\frac{M}{N}$ 字节，并执行严格对称的两个阶段：

```text
假设 N = 4 张 GPU (G0, G1, G2, G3) 组成逻辑环：G0 -> G1 -> G2 -> G3 -> G0
每卡原始梯度切分为 4 块：[a0, a1, a2, a3], [b0, b1, b2, b3], [c0, c1, c2, c3], [d0, d1, d2, d3]

【阶段一：Reduce-Scatter (共 N-1 = 3 步，每步每卡收发 M/N 字节)】
  Step 1: G0送块0给G1累加; G1送块1给G2累加; G2送块2给G3累加; G3送块3给G0累加
  Step 2: G1送(a0+b0)给G2; G2送(b1+c1)给G3; G3送(c2+d2)给G0; G0送(d3+a3)给G1
  Step 3: G2送(a0+b0+c0)给G3; ...
  ==> 结束状态：每张 GPU 恰好持有一个完全归约好的块！
      G0 持有 Σ块1,  G1 持有 Σ块2,  G2 持有 Σ块3,  G3 持有 Σ块0

【阶段二：All-Gather (共 N-1 = 3 步，每步每卡收发 M/N 字节，覆盖写入不累加)】
  Step 1..3: 每卡将自己持有的完整归约块沿环向前转发，经过 N-1 步后
  ==> 结束状态：每张 GPU 均完整拥有 [Σ块0, Σ块1, Σ块2, Σ块3]！
```

下面逐项计算精确通信开销：

1. **阶段一（Reduce-Scatter）**：
   - 步数：$N - 1$ 步；
   - 每步每张 GPU 发送一个分块、同时接收一个分块（利用全双工链路，收发重叠），单向传输量 $\frac{M}{N}$ 字节；
   - 阶段耗时：$T_{\text{RS}} = (N - 1)\alpha + (N - 1)\frac{M}{N B} = (N - 1)\alpha + \frac{N-1}{N}\frac{M}{B}$。

2. **阶段二（All-Gather）**：
   - 步数：$N - 1$ 步；
   - 每步每张 GPU 单向发送/接收一个完整分块 $\frac{M}{N}$ 字节；
   - 阶段耗时：$T_{\text{AG}} = (N - 1)\alpha + \frac{N-1}{N}\frac{M}{B}$。

3. **Ring All-Reduce 总通信量与总耗时**：
   - **单卡发送总字节数**（也是单卡接收总字节数）：
     $$
     V_{\text{ring}} = 2 \cdot \frac{N - 1}{N} M < 2M
     $$
   - **总通信延迟**：
     $$
     T_{\text{ring}} = 2(N - 1)\alpha + 2 \cdot \frac{N - 1}{N} \cdot \frac{M}{B}
     $$

<div class="callout" markdown="1">
**核心定理：Ring All-Reduce 的带宽最优性（Bandwidth Optimality）**
任意 All-Reduce 算法中，每个节点至少有 $N-1$ 个外部节点的分片需要汇聚到自身（$\frac{N-1}{N}M$ 接收），并且最终结果需要扩散给其余 $N-1$ 个节点（$\frac{N-1}{N}M$ 发送），因此理论信息论下界即为 $2\frac{N-1}{N}\frac{M}{B}$。Ring All-Reduce **精确达到了带宽项的理论下界**！当张量 $M$ 足够大（带宽项主导）时，无论集群从 8 卡扩到 1024 卡，通信时间均收敛于常数 $\frac{2M}{B}$，实现完美的线性扩展！
</div>

### 3.4 Ring vs Recursive Halving-Doubling（Rabenseifner 算法）的权衡

观察 $T_{\text{ring}}$ 中的第一项 **$2(N-1)\alpha$**：当 $N$ 极大（如 4096 卡）或张量 $M$ 较小时，线性增长的延迟项 $2(N-1)\alpha$ 会反客为主，拖垮通信效率。

讲义 Slides 58–66 展示的 **Recursive Halving（递归减半）与 Recursive Doubling（递归倍增）**（MPICH 中的 Rabenseifner 算法）将通信步数从 $O(N)$ 压缩至 **$O(\log_2 N)$**：

- **朴素递归倍增（不切分数据，如 Slides 58–66 直观图示）**：经过 $\log_2 N$ 步，每步与距离 $2^k$（$k=0,1,\dots,\log_2 N - 1$）的节点互换全部数据 $M$，总耗时：
  $$
  T_{\text{RD-naive}} = (\log_2 N)\alpha + (\log_2 N)\frac{M}{B}
  $$
  步数极低，但带宽项多了 $\log_2 N$ 倍因子，适合**极小消息（Latency-bound）**。

- **Rabenseifner 算法（递归减半 Reduce-Scatter + 递归倍增 All-Gather）**：
  - 阶段一（递归减半 Reduce-Scatter）：第 $k$ 步交换一半数据（$M/2, M/4, \dots, M/N$），总数据量为 $\sum_{k=1}^{\log_2 N} \frac{M}{2^k} = \frac{N-1}{N}M$；
  - 阶段二（递归倍增 All-Gather）：第 $k$ 步反向汇总（$M/N, 2M/N, \dots, M/2$），总数据量同样为 $\frac{N-1}{N}M$；
  - 总耗时（假设 $N$ 为 2 的幂且无网络拓扑拥塞）：
    $$
    T_{\text{RHD}} = 2(\log_2 N)\alpha + 2 \cdot \frac{N - 1}{N} \cdot \frac{M}{B}
    $$

| 集合通信算法 | 通信步数（$\alpha$ 项） | 单卡发送量（$\beta$ 项） | 最佳适用区间 |
| :--- | :---: | :---: | :--- |
| Parameter Server | $2$ | $NM$（PS 瓶颈） | 异步稀疏推荐模型（Embedding 表） |
| Ring All-Reduce | $2(N-1)$ | $2\frac{N-1}{N}M$ | **中大张量、节点内 NVLink 环网** |
| Naive Recursive Doubling | $\log_2 N$ | $(\log_2 N) M$ | 极小张量（如标量/小层偏置） |
| Rabenseifner (RHD) / Tree | $2\log_2 N$ | $2\frac{N-1}{N}M$ | **超大集群（$N$ 很大）、中小张量** |

> 工程实践：NVIDIA NCCL 在运行时会根据集群规模 $N$、拓扑结构与当前张量字节数 $M$，自动在 **Ring**、**Double Binary Tree** 与 **NVLS（NVSwitch 硬件多播归约）** 之间动态切换。

---

## 四、深度梯度压缩（Deep Gradient Compression, DGC）与动量修正推导

在节点间带宽受限的环境（例如 10 Gbps / 25 Gbps 甚至普通云端以太网，相比卡内数 TB/s 显存带宽存在几个数量级的剪刀差），即便采用 Ring All-Reduce，每步传输 $2M$ 字节的稠密梯度依然会让 GPU 大量时间空等网络。韩松团队的经典工作 **Deep Gradient Compression（DGC, Lin et al., ICLR 2018，亦即讲义 Slide 33 的图源论文）** 指出：**分布式 SGD 中 99.9% 的梯度分量在单步内是冗余的**，可以将梯度通信量压缩 **$270\times\text{–}600\times$** 且不损失模型精度！

然而，如果直接暴力丢弃 99.9% 的梯度（只发送 Top-0.1% 的最大梯度），模型精度会灾难性崩塌。DGC 通过四项环环相扣的数学机制彻底解决了这一难题，其中最核心的便是**局部梯度累积**与**动量修正（Momentum Correction）**。

### 4.1 为什么朴素「局部梯度累积」在 Momentum SGD 下会失效？

设集群有 $N$ 个节点，节点 $k$ 在第 $t$ 步计算出的局部梯度为 $g_{k,t}$。为了不丢弃剩余 99.9% 的小梯度，最直觉的方法是**局部误差反馈累积（Local Gradient Accumulation）**：每个节点维护一个残差缓冲区 $v_{k,t}$，把未发送的小梯度留存下来，等到累积绝对值超过阈值时再一并发送并清零对应位置。

**对于无动量的纯 SGD（Vanilla SGD）**，这种延迟发送满足可加性：假设某坐标从 $t=0$ 到 $t=T-1$ 一直在本地累积，在第 $T$ 步才发送，那么发送的总量为 $\sum_{t=0}^{T-1} g_{k,t}$，权重最终减去的正是 $\eta \sum_{t=0}^{T-1} g_{k,t}$，与每步同步更新仅差一步步更新造成的轻微梯度陈旧（Staleness）。

**但是，一旦使用 Momentum SGD（视觉/语音/NLP 标配），朴素累积会严重破坏动量动力学！** 让我们用数学精确推导两者的差异：

1. **标准同步 Momentum SGD**（动量系数为 $m$，通常 $m=0.9$）：
   $$
   u_t = m u_{t-1} + \sum_{k=1}^{N} g_{k,t}, \qquad w_{t+1} = w_t - \eta u_t
   $$
   展开从 $t=0$ 到 $t=T-1$ 期间，权重从 $w_0$ 演化到 $w_T$ 的总增量：
   $$
   w_T - w_0 = -\eta \sum_{t=0}^{T-1} u_t = -\eta \sum_{k=1}^{N} \sum_{t=0}^{T-1} \left( \sum_{\tau=0}^{T-1-t} m^\tau \right) g_{k,t}
   $$
   可以看到，第 $t$ 步的梯度 $g_{k,t}$ 在后续 $T-1-t$ 步内持续衰减贡献，其总权重因子为等比数列和 **$1 + m + m^2 + \dots + m^{T-1-t}$**（当 $T-t$ 较大且 $m=0.9$ 时，该放大因子趋近于 $\frac{1}{1-m} = \mathbf{10}$ 倍！）。

2. **如果直接在同步端套用朴素本地累积**：节点 $k$ 直到第 $T-1$ 步才把累积的 $\sum_{t=0}^{T-1} g_{k,t}$ 一次性发出去（此前发送全为 0），那么在 $t=0, \dots, T-2$ 步中，动量缓冲区 $u_t$ 在该坐标上一直为 0，直到最后一步才加上 $\sum_{t=0}^{T-1} g_{k,t}$。于是该坐标得到的实际更新量仅为：
   $$
   \Delta w^{\text{naive}} = -\eta \sum_{k=1}^{N} \sum_{t=0}^{T-1} 1 \cdot g_{k,t}
   $$
   **缺失了整整的动量历史放大项 $\sum_{\tau=1}^{T-1-t} m^\tau g_{k,t}$！** 当稀疏度高达 99.9%（平均一个坐标每 1000 步才发送一次）时，朴素方法会丢失约 $90\%$ 的动量信号，导致优化器退化、严重掉点。

### 4.2 DGC 动量修正（Momentum Correction）的精确数学证明

为找回丢失的动量历史衰减和，DGC 在每个工作节点 $k$ 本地维护两个状态向量——**本地速度 $u_{k,t}$** 与 **本地累积器 $v_{k,t}$**，并执行如下迭代：

$$
u_{k,t} = m \cdot u_{k,t-1} + g_{k,t}
$$

$$
v_{k,t} = v_{k,t-1} + u_{k,t}
$$

**验证数学等价性**：假设某坐标从 $t=0$ 到 $t=T-1$ 未被发送（初始 $u_{k,-1}=0, v_{k,-1}=0$），我们来展开 $v_{k,T-1}$：

$$
\begin{aligned}
u_{k,0} &= g_{k,0} \\
u_{k,1} &= m g_{k,0} + g_{k,1} \\
u_{k,2} &= m^2 g_{k,0} + m g_{k,1} + g_{k,2} \\
&\;\;\vdots \\
u_{k,T-1} &= \sum_{t=0}^{T-1} m^{T-1-t} g_{k,t}
\end{aligned}
$$

将上述 $u_{k,0}, \dots, u_{k,T-1}$ 全部累加进 $v_{k,T-1}$：

$$
v_{k,T-1} = \sum_{s=0}^{T-1} u_{k,s} = \sum_{t=0}^{T-1} \left( \sum_{\tau=0}^{T-1-t} m^\tau \right) g_{k,t}
$$

当第 $T-1$ 步该坐标触发阈值并被发送、在全局直接执行 $w_T = w_0 - \eta \sum_{k=1}^N v_{k,T-1}$ 时，**它产生的总权重位移与未压缩的标准同步 Momentum SGD 完全一模一样！** 无需修改服务器/All-Reduce 逻辑，仅靠本地两行递推即实现了精确的动量历史补偿。

### 4.3 DGC 的其余三项工程保障机制

除了动量修正外，DGC 还引入了三项关键技巧来抑制 99.9% 极高稀疏度下的梯度陈旧性（Staleness）问题：

1. **局部梯度裁剪（Local Gradient Clipping）**：标准同步训练会对全局平均梯度做 $\ell_2$ 范数裁剪（阈值 $\text{thr}_G$）。由于 $N$ 个节点的独立梯度近似正交，聚合后的范数期望满足 $\mathbb{E}\left\|\sum_{k=1}^N g_k\right\|_2^2 \approx N \cdot \mathbb{E}\|g_k\|_2^2$。因此 DGC 在每个节点本地累积**之前**即进行局部裁剪，并将局部阈值缩放为：
   $$
   \text{thr}_{\text{local}} = N^{-1/2} \cdot \text{thr}_G
   $$
   防止长期延迟累积产生异常巨大的梯度脉冲冲击模型。
2. **动量因子掩码（Momentum Factor Masking）**：当某坐标在第 $t$ 步超过阈值并发送后，DGC 不仅清零累积器 $v_{k,t}$ 的该坐标，还同时**掩码清零本地速度 $u_{k,t}$ 的该坐标**（$u_{k,t} \leftarrow u_{k,t} \odot \neg\text{mask}_t$）。这阻止了已经陈旧的历史动量在未来继续沿着过时方向拖曳参数。
3. **稀疏度预热训练（Warm-up Training）**：训练前几个 epoch 参数变动剧烈，直接开启 99.9% 稀疏度会严重损害特征收敛。DGC 采用指数递增稀疏度调度（例如前 4 个 epoch 依次使用 $75\% \to 93.75\% \to 98.4375\% \to 99.6\% \to 99.9\%$），并配合前期学习率 Warmup，在 ResNet-50、DeepSpeech2 与 LSTM 语言模型上实现 $270\times\text{–}600\times$ 梯度压缩且零精度损失。

---

## 五、ZeRO-1 / 2 / 3 与 FSDP：显存切分与通信账本深度推导

### 5.1 混合精度 Adam 的 $16\Psi$ 显存构成解剖

为什么训练一个参数量为 $\Psi$ 的模型在 FP16 混合精度下每参数需要高达 **16 字节**（而不是 2 字节）？原因在于低精度更新中的**数值下溢（Underflow）问题**：当学习率 $\eta \sim 10^{-4}$ 且梯度 $g \sim 10^{-3}$ 时，权重更新量 $\eta g \sim 10^{-7}$ 远小于 FP16 最小尾数分辨率（约为当前权重幅值的 $2^{-10} \approx 10^{-3}$），直接做 `FP16_w - FP16_update` 会被舍入吞噬导致模型无法学习。

因此标准混合精度训练（Mixed-Precision Training with Adam）必须维护 5 份张量：

| 存储项 | 数值精度 | 每参数字节数 | 作用说明 |
| :--- | :---: | :---: | :--- |
| 前向/反向权重副本（Weights） | FP16 / BF16 | $2\text{ B}$ | 供 Tensor Core 高吞吐矩阵乘法使用 |
| 梯度（Gradients） | FP16 / BF16 | $2\text{ B}$ | 反向传播输出与集合通信对象 |
| 主权重副本（FP32 Master Weights） | FP32 | $4\text{ B}$ | 累积微小更新步长，防止下溢 |
| Adam 一阶动量（Momentum $m$） | FP32 | $4\text{ B}$ | 指数移动平均梯度 |
| Adam 二阶方差（Variance $v$） | FP32 | $4\text{ B}$ | 指数移动平均梯度平方 |
| **合计（Model States）** | — | **$16\text{ B}$** | **其中优化器状态 $K = 4+4+4 = 12\text{ B}$ 占 75%！** |

### 5.2 ZeRO-1 / 2 / 3 显存公式与 $N=64$ 精确核算

设数据并行度为 $N$，模型参数量为 $\Psi$。ZeRO 的核心洞见在于：**数据并行下每张 GPU 只需要更新属于自己的那 $1/N$ 参数，因此无需在每张卡上保存全部优化器状态、梯度乃至权重**。

- **Baseline DDP**：$M_0 = (2 + 2 + 12)\Psi = 16\Psi$。在 80 GB A100 上最大可放模型：$80 / 16 = \mathbf{5.0\text{B}}$。
- **ZeRO-1（切分优化器状态 $P_{os}$）**：
  $$
  M_1 = \left(2 + 2 + \frac{12}{N}\right)\Psi
  $$
  代入 $N=64$：$2 + 2 + \frac{12}{64} = 4.1875\text{ B/param}$（讲义约记 $4.2\text{ B}$），80 GB 上限：$80 / 4.1875 \approx \mathbf{19.1\text{B}}$（讲义记 $19\text{B}$）。
- **ZeRO-2（切分优化器状态 + 梯度 $P_{os+g}$）**：
  $$
  M_2 = \left(2 + \frac{2}{N} + \frac{12}{N}\right)\Psi = \left(2 + \frac{14}{N}\right)\Psi
  $$
  代入 $N=64$：$2 + \frac{14}{64} = 2.21875\text{ B/param}$（讲义约记 $2.2\text{ B}$），80 GB 上限：$80 / 2.21875 \approx \mathbf{36.1\text{B}}$（讲义记 $36\text{B}$）。
- **ZeRO-3 / PyTorch FSDP（切分优化器状态 + 梯度 + 模型权重 $P_{os+g+p}$）**：
  $$
  M_3 = \left(\frac{2}{N} + \frac{2}{N} + \frac{12}{N}\right)\Psi = \frac{16}{N}\Psi
  $$
  代入 $N=64$：$\frac{16}{64} = 0.25\text{ B/param}$，80 GB 上限：$80 / 0.25 = \mathbf{320\text{B}}$。

<div class="callout" markdown="1">
**避坑提醒：320B 是理论静态上限，而非实际可训上限！**
上述公式仅统计了**静态模型状态（Model States）**，尚未计入前向传播中必须保存供反向求导使用的**残余激活显存（Activation Memory）**以及 CUDA 上下文与临时通信缓冲区开销。实际工程中，ZeRO-3 / FSDP 通常需要与 **Activation Checkpointing（梯度检查点/重计算）** 联合使用，才能在 80 GB 显卡上真正跑满超大参数量。
</div>

### 5.3 关键追问：ZeRO 省下了 $N$ 倍显存，通信量增加了多少？

许多初学者误以为 ZeRO-1/2/3 会带来成倍的通信爆炸。下面我们基于 Ring All-Reduce 的分解公式（**$\text{AllReduce}(M) = \text{ReduceScatter}(M) + \text{AllGather}(M)$**，其中每项单卡通信量各为 $\frac{N-1}{N}M \approx M$）来精确核算每轮迭代的单卡总通信量（单位：元素数 $\Psi$，忽略 $\frac{N-1}{N} \approx 1$ 系数）：

1. **Baseline DDP**：
   - 反向传播结束后对梯度执行一次 `AllReduce` = `ReduceScatter`($\Psi$) + `AllGather`($\Psi$)；
   - **单卡总通信量 = $2\Psi$**。

2. **ZeRO-1 & ZeRO-2（免费午餐！零额外通信开销）**：
   - 反向传播中，仅对梯度执行 `ReduceScatter`($\Psi$)——此时每张卡正好收到了归约完毕的、属于自己那 $1/N$ 分区的完整梯度（ZeRO-2 更是逐层做完 `ReduceScatter` 后立即释放其余 $(N-1)/N$ 的梯度显存！）；
   - 各卡在本地用自己的 $1/N$ 优化器状态独立更新自己负责的 $1/N$ 权重；
   - 更新完毕后，执行一次 `AllGather`($\Psi$) 将各卡更新好的 $1/N$ FP16 权重广播拼接回全卡；
   - **单卡总通信量 = $\Psi + \Psi = 2\Psi$（与 Baseline DDP 完全相同！）**

3. **ZeRO-3 / PyTorch FSDP（仅 $1.5\times$ 通信换取 $N\times$ 显存缩减）**：
   - 由于平时每张卡只存 $1/N$ 权重，在**前向传播**逐层计算到第 $l$ 层前，需对该层权重执行 `AllGather` 凑齐完整权重，算完该层立即丢弃非本地分片 $\implies$ 整网前向累计通信 **$\Psi$**；
   - 在**反向传播**逐层计算到第 $l$ 层前，需再次对该层权重执行 `AllGather`（因为前向已丢弃），算完梯度后对梯度执行 `ReduceScatter` 仅保留本地 $1/N$ 梯度并丢弃权重 $\implies$ 整网反向累计通信 **$\Psi + \Psi = 2\Psi$**；
   - 更新参数时，各卡本地已有更新后的 $1/N$ 权重，无需额外通信！
   - **单卡总通信量 = $\Psi + \Psi + \Psi = 3\Psi$（仅为 Baseline DDP 的 $1.5\times$）**。

```text
ZeRO-3 / FSDP 单层计算与通信生命周期（支持预取 Prefetch 重叠）：
[前向 Layer l]  AllGather(W_l) ---> Forward(X, W_l) ---> 释放非本地 W_l
                     ^ (可在计算 Layer l-1 时异步预取，完全隐藏通信!)
[反向 Layer l]  AllGather(W_l) ---> Backward(dY, W_l) -> ReduceScatter(dW_l) -> 释放 W_l 与非本地 dW_l
[优化器更新]    各卡本地独立使用 1/N 梯度与 1/N 优化器状态更新 1/N 权重（零通信！）
```

| 方案 | 单卡显存占用 | 前向通信 | 反向通信 | 更新后通信 | 单卡总通信量 | 相对 DDP 通信倍率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline DDP | $16\Psi$ | $0$ | AllReduce ($2\Psi$) | $0$ | $2\Psi$ | $1.0\times$ |
| ZeRO-1 | $(4 + 12/N)\Psi$ | $0$ | ReduceScatter ($\Psi$) | AllGather ($\Psi$) | $2\Psi$ | **$1.0\times$** |
| ZeRO-2 | $(2 + 14/N)\Psi$ | $0$ | ReduceScatter ($\Psi$) | AllGather ($\Psi$) | $2\Psi$ | **$1.0\times$** |
| ZeRO-3 / FSDP | $(16/N)\Psi$ | AllGather ($\Psi$) | AllGather ($\Psi$) + ReduceScatter ($\Psi$) | $0$ | $3\Psi$ | **$1.5\times$** |

---

## 六、模型并行与序列并行深度剖析（PP / TP / SP）

当单卡显存放不下整个模型，或者跨节点通信带宽不足以支撑纯 FSDP 的频繁权重 `AllGather` 时，必须引入按层或按张量切分模型的并行范式。

### 6.1 流水线并行（GPipe）：气泡率精确公式与微批次权衡

![Lecture 19 Slide 75：流水线并行将 GPT-3（350 GB FP16 权重）均匀切分到 8 张 GPU，单卡权重降至 43.75 GB，成功落入 80 GB 显存预算。](/assets/images/lec19_s75.png)

设流水线划分为 $P$ 个阶段（分布在 $P$ 张 GPU 上），单个全局 Batch 切分为 $M$ 个微批次（Micro-batches），每个微批次在一个阶段上的前向耗时为 $t_f$、反向耗时为 $t_b$。

在 **GPipe**（全前向后全反向的同步调度）中：
- 总执行时间（忽略点对点激活通信时间）：
  $$
  T_{\text{total}} = (M + P - 1) t_f + (M + P - 1) t_b = (M + P - 1)(t_f + t_b)
  $$
- 每张 GPU 的有效计算时间：
  $$
  T_{\text{active}} = M (t_f + t_b)
  $$
- **设备利用率（Utilization）与流水线气泡率（Bubble Fraction）**：
  $$
  \text{Utilization} = \frac{T_{\text{active}}}{T_{\text{total}}} = \frac{M}{M + P - 1}, \qquad \text{Bubble Fraction} = \frac{P - 1}{M + P - 1}
  $$

立刻对照讲义 Slides 78 与 80 的具体数字验证：
- **朴素流水线（$P=4, M=1$）**：$\text{Utilization} = \frac{1}{1 + 4 - 1} = \frac{1}{4} = \mathbf{25\%}$，高达 $75\%$ 的时间在空转！
- **GPipe 微批次（$P=4, M=4$）**：$\text{Utilization} = \frac{4}{4 + 4 - 1} = \frac{4}{7} \approx \mathbf{57.1\%}$，与讲义标注的 $57\%$ 完全吻合！
- **工程经验法则**：为了将流水线气泡压到 $20\%$ 以下，通常要求微批次数量至少满足 **$M \ge 4P$**（例如 $P=4, M=16 \implies \text{Util} = 16/19 = 84.2\%$）。

```text
GPipe (P=4, M=4) 流水线时间轴（气泡集中在启动填充与末尾排空两端）：
GPU 0: [F0][F1][F2][F3]  ..  ..  ..  ..  ..  .. [B3][B2][B1][B0]
GPU 1:  .. [F0][F1][F2][F3]  ..  ..  ..  .. [B3][B2][B1][B0] ..
GPU 2:  ..  .. [F0][F1][F2][F3]  ..  .. [B3][B2][B1][B0] ..  ..
GPU 3:  ..  ..  .. [F0][F1][F2][F3][B3][B2][B1][B0]  ..  ..  ..
                    <--- 必须同时缓存全部 M 个微批次的激活！ --->
```

> **GPipe 的隐性瓶颈（通往 Lecture 20 的伏笔）**：由于 GPipe 必须等全部 $M$ 个微批次前向完毕才开始第一个反向，GPU 0 必须同时缓存 $M$ 个微批次的全部激活显存（空间复杂度 $O(M)$）。后续的 **1F1B（One Forward One Backward）** 调度通过交替执行前向与反向，在保持相同气泡率的同时将峰值激活缓存从 $O(M)$ 压缩至 $O(P)$。

### 6.2 张量并行（Megatron-LM）：先列后行的共轭同步推导

![Lecture 19 Slide 24：张量并行将单层神经元切分到 GPU 1/2/3 上协同计算并在层末同步，彻底消除了流水线并行的启动气泡。](/assets/images/lec19_s24.png)

![Lecture 19 Slide 27：张量并行在深层网络中逐层推进，所有 GPU 始终保持并行计算。](/assets/images/lec19_s27.png)

Megatron-LM 在 Transformer 的 MLP（FFN）和 Self-Attention 两个子层中，均采用了极其优雅的**「第一层按列切分（Column-Parallel）+ 第二层按行切分（Row-Parallel）」**配对结构。

**1. 数学证明（以 FFN 为例，验证讲义 Slides 84–87 的 `[1, 2] @ [2, 6] @ [6, 2]`）**：

考虑两层前馈网络 $Z = \text{GeLU}(X A) B$，其中 $X \in \mathbb{R}^{1 \times 2}, A \in \mathbb{R}^{2 \times 6}, B \in \mathbb{R}^{6 \times 2}$。在 2 张 GPU 上：
- 将 $A$ 按列切分为 $A = [A_1, A_2]$（各为 $2 \times 3$），将 $B$ 按行切分为 $B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$（各为 $3 \times 2$）。
- **前向传播**：
  1. 算子 $f$（前向为 **Identity / Broadcast**）：两卡拥有相同的输入 $X$；
  2. 第一层本地计算：$Y_1 = \text{GeLU}(X A_1) \in \mathbb{R}^{1 \times 3}$，$Y_2 = \text{GeLU}(X A_2) \in \mathbb{R}^{1 \times 3}$。因为 $\text{GeLU}$ 是**逐元素算子**，满足 $\text{GeLU}([X A_1, X A_2]) = [\text{GeLU}(X A_1), \text{GeLU}(X A_2)]$，所以**两层之间零通信**！
  3. 第二层本地计算：$Z_1 = Y_1 B_1$，$Z_2 = Y_2 B_2$；
  4. 算子 $g$（前向为 **All-Reduce**）：
     $$
     Z = [Y_1, Y_2] \begin{bmatrix} B_1 \\ B_2 \end{bmatrix} = Y_1 B_1 + Y_2 B_2 = Z_1 + Z_2
     $$
- **反向传播（共轭对称性！）**：
  - 已知上游传来的完整梯度 $\frac{\partial L}{\partial Z} \in \mathbb{R}^{1 \times 2}$ 在两卡上相同（因此算子 $g$ 在反向为 **Identity**！）；
  - 第二层反向：各卡本地算 $\frac{\partial L}{\partial Y_i} = \frac{\partial L}{\partial Z} B_i^\top$ 与 $\frac{\partial L}{\partial B_i} = Y_i^\top \frac{\partial L}{\partial Z}$，无需通信；
  - 第一层反向：各卡本地算 $\frac{\partial L}{\partial A_i}$ 与局部输入梯度 $\left(\frac{\partial L}{\partial X}\right)_i = \frac{\partial L}{\partial (XA_i)} A_i^\top$；
  - 算子 $f$（反向为 **All-Reduce**）：汇总得到完整输入梯度 $\frac{\partial L}{\partial X} = \left(\frac{\partial L}{\partial X}\right)_1 + \left(\frac{\partial L}{\partial X}\right)_2$！

**2. Self-Attention 的天然按头切分（Slide 88–90）**：

![Lecture 19 Slide 88：Self-Attention 的 QKV 投影按列（按注意力头）切分至多卡，各卡在本地完成独立注意力头计算，直至输出投影层末尾再做一次 All-Reduce。](/assets/images/lec19_s88.png)

多头注意力中不同 Head 的计算完全独立，将 $W_Q, W_K, W_V$ 按列（即按 Head）切分、将输出投影矩阵 $W_O$ 按行切分，使得整个 Attention 块同样只需要**前向 1 次 All-Reduce + 反向 1 次 All-Reduce**。

**3. 张量并行的通信量核算**：
对于单层 Transformer（含 1 个 Attention + 1 个 MLP），设激活张量形状为 $[b, s, h]$（Batch、序列长度、隐藏维度），FP16 下单张激活大小为 $2bsh$ 字节：
- 前向传播需 2 次 `AllReduce`（Attention 末尾 + MLP 末尾），反向传播需 2 次 `AllReduce`；
- 按 Ring All-Reduce 单卡通信量 $2\frac{T-1}{T}M$（$T$ 为 TP 并行度）计算，单卡每层总通信量为：
  $$
  V_{\text{TP-layer}} = 4 \times 2 \cdot \frac{T - 1}{T} \cdot (2bsh) = 16 \cdot \frac{T-1}{T} bsh \text{ Bytes}
  $$
由于激活通信位于**计算的关键路径上且每层触发 4 次**，张量并行对互联带宽和延迟极其敏感，工程上几乎总是严格限制在**单机节点内的 NVLink/NVSwitch 域（典型 $T \le 8$）**。

### 6.3 序列并行：DeepSpeed Ulysses vs Ring Attention

当上下文长度 $S$ 突破 100K 甚至 1M 时，激活显存（线性增长）与注意力矩阵（$O(S^2)$）令单卡彻底瘫痪。序列并行沿序列维 $S$ 切分张量至 $P$ 张卡（每卡持长 $S/P$），在 FFN 层完全零通信，核心差异体现在 Attention 层的处理：

1. **DeepSpeed Ulysses（All-to-All 维度转置）**：
   - 进入 Attention 前，对 $Q, K, V$ 执行 3 次 **All-to-All**，将 `[B, S/P, H, D]` 重排为 `[B, S, H/P, D]`；
   - 各卡本地直接调用原生 FlashAttention 计算完整序列 $S$ 上所分得的 $H/P$ 个头；
   - Attention 结束后执行 1 次 **All-to-All** 将输出转回 `[B, S/P, H, D]`；
   - **单卡总通信量**：4 次 All-to-All，每次每个节点发送 $\frac{P-1}{P} \cdot \frac{BSHD}{P} \approx \frac{bsh}{P}$ 元素，总通信量随 $P$ 增大而**反比减小**！
   - **致命约束**：并行度上限不能超过注意力头数（特别是使用 GQA 时，不能超过 KV Head 数 $H_{\text{kv}}$，否则必须复制 KV 头）。

2. **Ring Attention（分块环形传 KV + 在线 Softmax 合并）**：
   - 每卡固定持有局部 $Q_i \in \mathbb{R}^{(S/P)\times d}$，沿逻辑环异步流转 $(K_j, V_j)$ 块共 $P-1$ 步；
   - 利用 **Online Softmax（FlashAttention 同源递推）** 增量维护每行局部最大值 $m_i$、归一化分母 $l_i$ 与分子累积输出 $O_i$，无需显式存储 $S \times S$ 注意力矩阵；
   - **计算-通信完美隐藏条件**：每步本地计算量为 $4 (S/P)^2 d$ FLOPs（$Q_i K_j^\top$ 与 $P_{ij} V_j$ 各 $2(S/P)^2 d$，满块计算），通信量为传递 BF16/FP16 的 $(K_j, V_j)$ 共 $2 \times (S/P) d \times 2\text{ B} = 4 (S/P) d$ Bytes。只要满足计算时间大于等于通信时间：
     $$
     \frac{4 (S/P)^2 d}{\text{FLOPS}_{\text{GPU}}} \ge \frac{4 (S/P) d}{B_{\text{link}}} \iff \frac{S}{P} \ge \frac{\text{FLOPS}_{\text{GPU}}}{B_{\text{link}}}
     $$
     （若考虑因果掩码使有效计算减半，则下界为 $2\cdot\frac{\text{FLOPS}_{\text{GPU}}}{B_{\text{link}}}$），通信延迟即可被 **100% 隐藏**！且完全不受注意力头数 $H$ 限制，支持百万级近无限上下文训练。

---

## 七、深度推导与工程自测题

{% details 自测题 1：Ring All-Reduce 通信时间精确核算与带宽效率分析 %}
**题目**：假设在 64 张 GPU 组成的集群上采用数据并行训练一个参数量 $\Psi = 7\text{B}$ 的模型（FP16 梯度，每参数 2 字节）。节点间有效单向带宽 $B = 25\text{ GB/s}$（200 Gbps InfiniBand），单次通信启动延迟 $\alpha = 5\,\mu\text{s}$。
1. 请计算采用 **Ring All-Reduce** 完成一次全量梯度同步的精确耗时（分别列出延迟项与带宽项）。
2. 如果改用**单节点中心 Parameter Server**（同样拥有 $25\text{ GB/s}$ 网卡），完成一次同步需要多长时间？加速比是多少？

**解答**：
1. 梯度总大小 $M = 7 \times 10^9 \times 2\text{ B} = 14\text{ GB}$。
   代入 Ring All-Reduce 的 $\alpha$-$\beta$ 公式（$N=64$）：
   - **延迟项**：$2(N-1)\alpha = 2 \times 63 \times 5\,\mu\text{s} = 630\,\mu\text{s} = 0.00063\text{ s}$（几乎可忽略）；
   - **带宽项**：$2 \cdot \frac{N-1}{N} \cdot \frac{M}{B} = 2 \times \frac{63}{64} \times \frac{14\text{ GB}}{25\text{ GB/s}} = 1.96875 \times 0.56\text{ s} \approx \mathbf{1.1025\text{ s}}$；
   - **Ring 总耗时**：$T_{\text{ring}} \approx \mathbf{1.103\text{ s}}$。

2. 若使用中心 Parameter Server，PS 需接收 $64 \times 14\text{ GB}$ 梯度并广播 $64 \times 14\text{ GB}$ 权重（假设全双工收发并行，受限于单向带宽 $B$，且 Push 与 Pull 串行）：
   $$
   T_{\text{PS}} \approx \frac{2 N M}{B} = \frac{2 \times 64 \times 14\text{ GB}}{25\text{ GB/s}} = \mathbf{71.68\text{ s}}
   $$
   Ring All-Reduce 相比单机 Parameter Server 实现了 **$\frac{71.68}{1.103} \approx 65\times$** 的通信加速！这也印证了在大张量场景下，Ring All-Reduce 带宽项逼近常数 $2M/B$ 的威力。
{% enddetails %}

{% details 自测题 2：ZeRO-1 / ZeRO-2 / ZeRO-3 显存预算实战设计 %}
**题目**：现有一台 8 卡 NVIDIA H100（单卡 80 GB HBM）服务器，计划使用混合精度 AdamW（权重 FP16、梯度 FP16、优化器状态 FP32 共 12 字节）全参微调一个 **LLaMA-3 70B** 模型（$\Psi = 70 \times 10^9$）。
1. 分别计算在单机 8 卡上采用 Baseline DDP、ZeRO-1、ZeRO-2、ZeRO-3 时，**每张 GPU 的静态模型状态显存占用**。
2. 单机 8 卡仅用 ZeRO-3 是否能装下该 70B 模型的静态状态？若要将单卡静态显存压低至 35 GB 以内（为激活值与 KV/临时缓冲区预留 45 GB 空间），最少需要扩展到多少张 H100（假设全网用 FSDP）？

**解答**：
1. 混合精度 AdamW 静态状态总量 $= 16\Psi = 16 \times 70\text{ GB} = 1120\text{ GB}$。代入 $N = 8$：
   - **Baseline DDP**：$16 \times 70 = \mathbf{1120\text{ GB}}$（严重 OOM）；
   - **ZeRO-1**：$(2 + 2 + 12/8) \times 70 = 5.5 \times 70 = \mathbf{385\text{ GB}}$（OOM）；
   - **ZeRO-2**：$(2 + 2/8 + 12/8) \times 70 = 3.75 \times 70 = \mathbf{262.5\text{ GB}}$（OOM）；
   - **ZeRO-3 / FSDP**：$(16 / 8) \times 70 = 2.0 \times 70 = \mathbf{140\text{ GB}}$（仍然超过单卡 80 GB，OOM！）。

2. 要使 ZeRO-3 单卡静态模型状态 $\le 35\text{ GB}$，需满足：
   $$
   \frac{16 \times 70\text{ GB}}{N} \le 35\text{ GB} \implies N \ge \frac{1120}{35} = \mathbf{32\text{ 张 H100（即 4 台 8 卡节点）}}
   $$
   工程提示：若只有单机 8 卡而又想全参训练 70B，必须开启 **ZeRO-Offload / ZeRO-Infinity**（将 12 字节优化器状态卸载至主机 DDR5 CPU 内存，单卡显存可降至 $\frac{4}{8}\times 70 = 35\text{ GB}$），或者改用 Lecture 14 介绍的 **QLoRA** 参数高效微调。
{% enddetails %}

{% details 自测题 3：GPipe 气泡计算与 Ring Attention 重叠边界推导 %}
**题目**：
1. 在一个 8 阶段（$P=8$）的 GPipe 流水线中，如果希望设备计算利用率不低于 $80\%$，单个 Global Batch 至少需要切分为多少个微批次 $M$？
2. 在 Ring Attention 中，假设单张 H100 的 BF16 实测有效算力为 $500\text{ TFLOPS}$，GPU 间逻辑环单向互联带宽为 $200\text{ GB/s}$（NVLink 有效实测值）。为了完全隐藏环形传递 $(K, V)$ 块的通信时间，每张 GPU 上分得的局部序列长度 $S/P$ 至少应达到多少个 Token？

**解答**：
1. 代入 GPipe 利用率公式：
   $$
   \frac{M}{M + P - 1} \ge 0.8 \implies M \ge 0.8(M + 7) \implies 0.2M \ge 5.6 \implies M \ge \mathbf{28}
   $$
   若取 2 的幂次工程配置，至少需要 $M = 32$ 个微批次（此时利用率为 $32 / 39 = 82.1\%$）。

2. 对单个 Query 块（长 $L = S/P$，隐藏维 $d$）与一个 $(K, V)$ 块（各长 $L$，宽 $d$）执行块级注意力计算：
   - **计算量**：$Q K^\top$ 需 $2 L^2 d$ FLOPs，$P V$ 需 $2 L^2 d$ FLOPs，合计 $4 L^2 d$ FLOPs（单向/非因果满块）；若考虑因果掩码（Causal Mask）有效算力减半，则约 $2 L^2 d$ FLOPs；
   - **通信量**：传递 $K_j$ 和 $V_j$ 两个 BF16（2 字节）张量，合计 $2 \times L d \times 2\text{ B} = 4 L d$ Bytes；
   - 令计算时间 $\ge$ 通信时间（以满块计算为例）：
     $$
     \frac{4 L^2 d}{500 \times 10^{12}} \ge \frac{4 L d}{200 \times 10^9} \implies L \ge \frac{500 \times 10^{12}}{200 \times 10^9} = \mathbf{2500\text{ Tokens}}
     $$
   （若考虑因果掩码有效块计算减半，则需 $L \ge 5000\text{ Tokens}$）。可见每张卡只要分得几千 Token 以上的序列块，Ring Attention 就能在 NVLink 上近乎零损耗地隐藏全部跨卡通信开销。
{% enddetails %}
