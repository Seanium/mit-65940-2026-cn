本讲为 MIT 6.5940（TinyML and Efficient AI Computing，主讲人：韩松 Song Han，MIT 副教授 / NVIDIA 杰出科学家）第 20 讲《分布式训练（下）》（Distributed Training, Part II）的完整课程讲义整理。课程共 76 页幻灯片，系统覆盖四大核心主题：**混合并行与自动并行编译（Alpa）**、**分布式训练的带宽与延迟瓶颈**、**面向带宽瓶颈的梯度压缩（梯度剪枝、深度梯度压缩 DGC、PowerSGD 与梯度量化）**，以及**面向延迟瓶颈的延迟梯度平均（DGA）**。

---

## 课程大纲

本讲围绕以下四个部分展开（Slides 1–3, 15, 23, 56, 61, 75）：

1. **混合并行（Hybrid / Mixed Parallelism）与自动并行化（Auto-Parallelization）**：2D/3D 并行范式与统一分布式训练编译器 Alpa。
2. **理解分布式训练的带宽与延迟瓶颈**：通信量随模型与集群规模膨胀的扩展性瓶颈，以及不同网络层级延迟对训练吞吐的影响。
3. **梯度压缩（Gradient Compression）——突破带宽瓶颈**：
   - **梯度剪枝（Gradient Pruning）**：稀疏通信（Sparse Communication）、深度梯度压缩（Deep Gradient Compression, DGC）、低秩梯度压缩（PowerSGD）。
   - **梯度量化（Gradient Quantization）**：1-Bit SGD、阈值量化（Threshold Quantization）、三值梯度（TernGrad）。
4. **延迟梯度更新（Delayed Gradient Update）——突破延迟瓶颈**：延迟梯度平均（Delayed Gradient Averaging, DGA）及其陈旧梯度修正项。

---

## 一、混合并行与自动并行化

### 1.1 四种基本并行化方法对比

在构建混合并行策略前，首先回顾分布式训练的四种基础并行范式（Slide 4，图示引自 CMU 15-849 [Jia 2022]），同时列举数据中心常用的 InfiniBand 互联带宽规格：**EDR 100 Gb/s**、**HDR 200 Gb/s**、**NDR 400 Gb/s**。

![四种分布式并行化方法对比：数据并行、流水线并行、张量并行与序列并行，以及 InfiniBand EDR/HDR/NDR 带宽规格](/assets/images/lec20_s04.png)

| 并行策略 | 切分维度 | 模型副本数 | 计算利用率 | 显存开销 | 通信开销 | 代表优化与说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 数据并行（Data Parallelism, DP）** | 按样本切分数据 | $N$ 份副本 | 高 | 高 | 低 | 可结合 ZeRO-1/2/3 与 FSDP 切分优化器状态、梯度与参数 |
| **2. 流水线并行（Pipeline Parallelism, PP）** | 按网络层切分模型 | 单份副本 | 低（存在气泡） | 低 | 中 | 仅在阶段边界传输激活与梯度 |
| **3. 张量并行（Tensor Parallelism, TP）** | 按张量维度切分层内计算 | 单份副本 | 高 | 低 | 高 | 层内高频集合通信，依赖高带宽互联 |
| **4. 序列并行（Sequence Parallelism, SP）** | 按 Token 维度切分输入序列 | 单份副本 / 随架构 | 依赖通信隐藏 | 低（显著降低长序列激活显存） | 注意力层引入额外通信 | 解决长上下文场景下激活显存与序列维度瓶颈 |

### 1.2 混合并行（Hybrid Parallelism）：2D 与 3D 并行

单一并行方式往往在显存、通信带宽或设备利用率上存在局限，大规模训练通常组合多种并行维度（Slides 5–8）：

1. **2D 并行：数据并行 + 流水线并行（Slide 5，DeepSpeed Pipeline Tutorial）**
   - **外层（Outer）**：数据并行，例如 `[GPU1 & GPU3]` 与 `[GPU0 & GPU2]` 构成两个数据并行副本组。
   - **内层（Inner）**：流水线并行，`[GPU1, GPU3]` 与 `[GPU0, GPU2]` 各自构成一条流水线，分担模型的不同层。
2. **2D 并行：流水线并行 + 张量并行（Slide 6，Megatron-LM）**
   - 出自论文 *Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM*。
   - **外层（Outer）**：流水线并行（跨节点通信开销较低）。
   - **内层（Inner）**：张量并行（置于节点内高速互联域中承担高通信开销）。
3. **2D 序列并行（Slide 7，LongVILA）**
   - 出自论文 *LongVILA: Scaling Long-Context Visual Language Models for Long Videos*。
   - **问题所在**：若直接跨多节点采用 **1D 序列并行（Ring Attention）**，所有 GPU 串联成单一逻辑环。由于跨节点互联带宽仅约 **50 GB/s**，而节点内 NVLink 带宽高达 **900 GB/s**，单一环形通信会受限于跨节点链路，导致**节点内带宽严重利用不足（Under-utilization of intra-node bandwidth）**。
   - **LongVILA 2D Attention 方案**：
     - **节点内（Intra-node）**：采用 **All-to-All 重分区（All-to-All re-partition）**，充分利用节点内 900 GB/s 的全互联带宽，将序列切分转换为注意力头切分。
     - **节点间（Inter-node）**：采用 **Ring Attention**，在 50 GB/s 的节点间链路上按环传递 KV 块并与注意力计算重叠。

![LongVILA 中的 2D 序列并行架构：对比跨节点 1D Ring Attention 导致的节点内 900 GB/s 带宽闲置，以及节点内 All-to-All 重分区与节点间 Ring Attention 结合的 2D Attention 机制](/assets/images/lec20_s07.png)

4. **3D 并行（Slide 8，DeepSpeed）**
   - 出自 *DeepSpeed: Extreme-scale model training for everyone*。
   - 同时组合 **流水线并行（PP） + 张量并行（TP） + 数据并行（DP）**。在集群拓扑映射中，同一服务器节点内的 GPU（图示中同色 GPU）承担通信最密集的维度，跨节点承担流水线与数据并行同步。

### 1.3 自动并行化与统一分布式编译器 Alpa

#### 动机与核心挑战（Slide 9）

当模型过大无法装入单张 GPU 时，需要使用流水线并行切分模型；当单个网络层过大无法装入单张 GPU 时，需要使用张量并行切分该层。以一个包含 `x -> matmul(w1) -> relu -> matmul(w2) -> sub` 的简单计算图在 Device 1 与 Device 2 上执行为例：
- **(a) 计算图（Computation Graph）**：原始未切分算子依赖图。
- **(b) 流水线并行（Pipeline Parallelism）**：按算子边界切分，将前段 `matmul(w1) -> relu` 放入 Device 1，后段 `matmul(w2) -> sub` 放入 Device 2。
- **(c) 张量并行（Tensor Parallelism）**：将每个 `matmul` 与权重 `w1`、`w2` 按张量维度横向切分到 Device 1 与 Device 2 协同计算。

核心问题在于：**面对任意神经网络与异构集群拓扑，如何自动找到最优的并行策略组合？**

#### Alpa 的分层搜索空间（Slide 10）

**Alpa**（*Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning* [Zheng et al. 2022]）将庞大的分布式并行搜索空间（Whole Search Space）结构化为**两级分层空间（Hierarchical Space）**：

- **算子间并行（Inter-op Parallelism）**：对应流水线并行等跨算子切分，将计算图（例如节点 $A, B, C, D$）划分为多个流水线阶段（Stages）并映射到集群子网格（Device Sub-meshes）。
- **算子内并行（Intra-op Parallelism）**：对应数据并行与张量并行等算子内部切分，决定单个阶段内每个算子的输入、权重与输出张量如何在子网格设备上切分或复制。

#### 算子间并行搜索：动态规划（Slides 11–12）

给定包含 `conv`、`relu`、`add`、`avgpool`、`matmul`、`softmax` 等节点的计算图，可能存在大量将计算图切分为 Stage 1、Stage 2、Stage 3、Stage 4 的合法划分方案。Alpa 采用**动态规划（Dynamic Programming, DP）**自动搜索最优的阶段划分与设备子网格分配。

#### 算子内并行搜索：0-1 整数线性规划（Slide 13）

在单个阶段内（例如 `input -> matmul(w1) -> relu -> matmul(w2)`），以矩阵乘法算子 $c[i, j] = \sum_k a[i, k] \cdot b[k, j]$ 为例，张量可标注为**复制（Replicated）**、**按列切分（Column-partitioned）**、**按行切分（Row-partitioned）**等布局，由此衍生出多种并行执行算法：

- **数据并行（Data Parallel）**：切分输入 $a$ 的行维度，复制权重 $b$，输出 $c$ 按行切分。
- **算子并行类型 1（Operator Parallel Type 1）**：复制输入 $a$，按列切分权重 $b$，输出 $c$ 按列切分（无前向通信）。
- **算子并行类型 2（Operator Parallel Type 2）**：按归约维度 $k$ 切分 $a$（按列）和 $b$（按行），局部乘加后需额外付出 **All-Reduce 通信代价**以汇总输出 $c$。

Alpa 为阶段内的算子内并行建立统一代价模型：

$$\text{Cost} = \text{Compute Cost} + \text{Communication Cost} + \text{Resharding Cost between ops}$$

并利用 **0-1 线性规划（0-1 Integer Linear Programming, ILP）**为每个算子精确求解最优并行算法与张量切分布局。

#### Alpa 系统流程与性能基准（Slide 14）

![Alpa 统一分布式训练编译器架构与性能基准：Inter-op Pass 与 Intra-op Pass 结合代价估计完成自动搜索，在 GPT（最高 39B）上媲美手动优化系统，在 GShard MoE（最高 70B）上最高超越手动基线 8 倍](/assets/images/lec20_s14.png)

Alpa 的整体编译流程接收**计算图（Computational Graph）**与**设备集群拓扑（Device Cluster）**作为输入，经由 **Inter-op Pass**（DP）调用 **Intra-op Pass**（ILP）并通过 **Cost Estimation** 反馈阶段代价，最终输出给 **Runtime Orchestration** 自动执行，全程无需人工繁琐调参配置：

- **GPT（最高 39B 参数，1–64 GPUs）**：自动生成的并行计划吞吐（64 卡达约 3.7 PFLOPS）**持平高度定制化的手动系统**（如 Megatron-LM）。
- **GShard MoE（最高 70B 参数，1–64 GPUs）**：在复杂非对称模型结构上，自动搜索**最高超越手动基线 8 倍**（64 卡达约 2.3 PFLOPS，而手动基线在 64 卡时因配置与显存限制无法运行）。

---

## 二、分布式训练的带宽与延迟瓶颈

### 2.1 通信扩展性与网络带宽瓶颈（Slides 16–18）

大数据集与大模型带来庞大的计算量与显存需求，迫使训练走向分布式架构，而**通信（Communication）**由此成为核心开销来源（*Bandwidth-efficient deep learning* [Han et al., 2018]）。在配备 GPUDirect™ 的 20 Gbps 以太网集群上测得的分布式训练扩展性曲线揭示了三大原因：

- **高频同步需求**：每次迭代均需同步参数或梯度，通信频率极高。
- **传输数据量膨胀**：模型越大，单次同步需要传输的梯度体积越大，传输时间越长。
- **节点数放大延迟与通信开销**：参与训练的节点越多，集合通信（All-Reduce）的跳数与同步延迟越长。
- **结论**：**网络带宽直接制约分布式训练的横向扩展能力**。

### 2.2 高网络延迟对分布式训练的拖累（Slides 19–22）

除了带宽之外，网络**延迟（Latency）**在跨数据中心或广域/无线场景下会造成灾难性的吞吐下降（*Delayed Gradient Averaging: Tolerate the Communication Latency in Federated Learning* [Zhu 2021]）。

![不同网络延迟层级下的归一化分布式训练吞吐：从机架内 1us、同数据中心 1–10ms 到家庭无线 100ms（变慢 1.4 倍）及跨洲广域网 500ms–1s（变慢 3.5 至 5.8 倍）](/assets/images/lec20_s22.png)

| 网络场景 | 典型网络延迟 | 归一化吞吐表现与减速倍率 | 工程结论 |
| :--- | :---: | :---: | :--- |
| **机架内（Within a Rack）** | $1\,\mu\text{s}$ | $\approx 1.00$（基准） | 延迟可忽略 |
| **同一数据中心（Same Data Center）** | $1\,\text{ms} \sim 10\,\text{ms}$ | $\approx 0.94 \sim 0.99$ | 集群内网络延迟几乎不影响训练吞吐 |
| **无线连接（Wireless Connection）** | $100\,\text{ms}$ | 减速 **$1.4\times$** | 家庭/边缘无线网络造成可观的训练减速 |
| **跨洲广域连接（Across the World）** | $500\,\text{ms}$ / $1\,\text{s}$ | 减速 **$3.5\times$** / **$5.8\times$** | 长距离通信延迟令同步分布式训练大幅减速 |

---

## 三、梯度压缩：突破网络带宽瓶颈

回顾**参数服务器（Parameter Server, PS）**架构下的分布式训练流程（Slides 24–25）：
1. **拉取参数（Pull Parameters）**：工作节点从参数服务器获取最新模型副本；
2. **本地计算并推送梯度（Push Gradients or Parameters）**：在本地训练数据上反向传播得到局部梯度并回传；
3. **服务器端更新（Update on Server）**：聚合梯度并更新全局模型参数。

要直接削减通信传输的数据体积，主要有两条核心技术路线（Slide 25）：
- **梯度剪枝（Pruning / Sparsification）**：将绝大部分微小梯度置零，只传输少量关键非零元素。
- **梯度量化（Quantization）**：将 32-bit 浮点梯度压缩为低比特表示（如 8-bit、三值甚至 1-bit）。

### 3.1 梯度剪枝：稀疏通信、深度梯度压缩与 PowerSGD

#### 稀疏通信（Sparse Communication）（Slides 26–28）

出自 *Sparse communication for distributed gradient descent* [Alham Fikri et al. 2017] 与 *Deep Gradient Compression* [Lin et al. 2017]：
- **核心做法**：每次迭代仅按幅值大小发送 **Top-$k$ 梯度**（构成稀疏梯度 $g_t^{\text{sparse}}$）；将被裁剪掉的其余梯度保留在本地作为**误差反馈残差（Residual $\Delta_t$）**，进行**本地梯度累积（Local Gradient Accumulation）**，与下一次迭代的新梯度相加后再参与 Top-$k$ 筛选。
- **优点**：在 4 张 Nvidia Titan GPU 上的实验表明能显著加快训练速度。
- **局限性**：仅对简单网络有效，在 ResNet 等现代深层网络上会出现明显的精度退化：

| 实验设置（ResNet-110 on CIFAR-10，8 GPUs，batch size = 128） | Top-1 准确率 | 相对变化 |
| :--- | :---: | :---: |
| Baseline（无压缩） | $93.75\%$ | $0$ |
| Sparse Communication | $92.75\%$ | $-1.00\%$ |

#### 精度退化的根源：动量（Momentum）失配（Slides 29–40）

为什么带本地累积的简单稀疏通信会导致精度下降？根本原因在于**动量优化器（Momentum）**。

回顾标准动量 SGD（Vanilla Momentum SGD，[Qian 1999]），它被广泛用于 AlexNet、VGG、ResNet、Transformer、BERT 等现代网络以克服局部极小与梯度噪声振荡（Slides 30–35）：

$$u_t = m \cdot u_{t-1} + g_t$$
$$w_t = w_{t-1} - \eta \cdot u_t$$

其中 $g_t$ 为第 $t$ 步梯度，$u_t$ 为速度项（velocity），$m \in (0, 1)$ 为动量系数，$\eta$ 为学习率。每一步依次执行：获取梯度 $g_t$ $\rightarrow$ 用动量 $m$ 计算速度 $u_t$ $\rightarrow$ 用 $u_t$ 更新权重 $w_t$，并在第 $t+1$ 步基于 $m \cdot u_t + g_{t+1}$ 重复迭代。

**无动量修正的稀疏累积问题（Slides 36–40）**：在稀疏通信中，被剪掉的微小梯度 $g_t$ 被暂存在本地缓冲区，延迟至第 $t+1$ 步与 $g_{t+1}$ 累加后才触发发送。若直接将累加后的梯度送入动量更新，会漏乘中间步的动量衰减因子 $m$（等价于将 $g_t$ 错算在 $t+1$ 步而非先乘以 $m$ 再与 $g_{t+1}$ 叠加），导致**优化状态发生偏移，优化轨迹与标准 Momentum SGD 不再匹配**。

#### 深度梯度压缩（Deep Gradient Compression, DGC）（Slides 41–51）

为在高达 **$99.9\%$ 稀疏度**下实现无损收敛，DGC（[Lin et al. 2017]）提出了四项关键技术组合：

1. **动量修正（Momentum Correction，Slides 41–43）**：
   - **核心原则**：**本地累积速度项（velocity），而不是直接累积原始梯度（Accumulate the velocity, not gradients）**。
   - 在本地同步维护速度衰减与累积，使得被延迟发送的更新在最终汇总时，其方向和幅值与标准 Momentum SGD 的优化状态严格匹配。
2. **本地梯度裁剪（Local Gradient Clipping，Slide 47）**：
   - 在本地累积梯度前进行梯度裁剪，防止延迟累积后的局部梯度出现爆炸（对 LSTM 等循环网络尤为关键）。
3. **预热训练（Warm Up Training，Slides 44–46）**：
   - **动机**：训练初期网络参数变化极快，本地梯度累积和陈旧梯度会放大早期震荡。
   - **两项 Warm-up 技巧**：
     - **学习率预热（Warm up learning rate）**：在最初若干 epoch（如前 4–5 个 epoch）将学习率从 $0$ 线性平滑升温至目标值（如 $0.1$）。
     - **稀疏度预热（Warm up sparsity）**：避免稀疏度骤然跃升；在最初若干 epoch 按指数规律逐步提高稀疏度，帮助优化器平滑适应极高稀疏率。

**DGC 消融实验结果（Slide 47，99.9% 稀疏度）**：

| 方法（CIFAR-10，ResNet-110，8 GPUs） | Top-1 准确率 | 相对 Baseline |
| :--- | :---: | :---: |
| Baseline | $92.92\%$ | $0$ |
| Naive Gradient Pruning（直接剪枝） | 不收敛（Not Converge） | — |
| + Local Gradient Accumulation | $91.36\%$ | $-1.56\%$ |
| + Local Gradient Accumulation + Momentum Correction | $92.56\%$ | $-0.36\%$ |
| + Local Gradient Accumulation + Warm Up Training | $91.89\%$ | $-1.03\%$ |
| **Deep Gradient Compression（组合全部技术）** | **$93.28\%$** | **$+0.37\%$** |

| 方法（AN4 语音数据集，5-Layer LSTM，4 GPUs） | 词错误率 WER（越低越好） | 相对 Baseline |
| :--- | :---: | :---: |
| Baseline | $10.76\%$ | $0$ |
| Naive Gradient Pruning | 不收敛（Not Converge） | — |
| + Local Gradient Accumulation | $14.08\%$ | $+3.32\%$ |
| + Local Gradient Accumulation + Momentum Correction & Local Gradient Clipping | $12.92\%$ | $+2.16\%$ |
| **Deep Gradient Compression（组合全部技术）** | **$10.37\%$** | **$-0.39\%$** |

**DGC 跨任务大规模基准结果（Slides 48–51）**：

| 任务与模型 | 指标（Baseline vs DGC） | 梯度通信量（Baseline $\rightarrow$ DGC） | 压缩比 |
| :--- | :--- | :---: | :---: |
| **ImageNet — AlexNet** | Top-1: $58.17\% \rightarrow 58.20\%$（$+0.03\%$）<br>Top-5: $80.19\% \rightarrow 80.20\%$（$+0.01\%$） | $232.56\text{ MB} \rightarrow 0.39\text{ MB}$ | **$597\times$** |
| **ImageNet — VGG**（原片标注） | Top-1: $75.96\% \rightarrow 76.15\%$（$+0.19\%$）<br>Top-5: $92.91\% \rightarrow 92.97\%$（$+0.06\%$） | $97.49\text{ MB} \rightarrow 0.35\text{ MB}$ | **$277\times$** |
| **语言模型（Language Modeling）** | Perplexity: $72.30 \rightarrow 72.24$（$-0.06$） | $194.68\text{ MB} \rightarrow 0.42\text{ MB}$ | **$462\times$** |
| **语音识别（Speech Recognition）** | Test-clean WER: $9.45\% \rightarrow 9.06\%$（$-0.39\%$）<br>Test-other WER: $27.07\% \rightarrow 27.04\%$（$-0.03\%$） | $488.08\text{ MB} \rightarrow 0.74\text{ MB}$ | **$608\times$** |

**为什么 $99.9\%$ 的稀疏度实际压缩比是 $277\times \sim 608\times$ 而非 $1000\times$？（Slide 49）**
1. **索引开销（Index overhead）**：发送非零梯度值时必须附带其位置索引编码。
2. **偏置项不剪枝（Biases are not pruned）**：偏置参数及极小维度张量保持稠密传输。

#### 稀疏梯度在 All-Reduce 中的变稠密问题（Slide 52）

在去中心化的 **Ring All-Reduce** 过程中，不同工作节点保留的 Top-$k$ 非零位置各不相同。例如节点 1 与节点 2 的稀疏向量分别为 `[1, 1, 1, 0, 0]` 和 `[0, 0, 0, 1, 1]`，经过环上逐步累加后，中间结果很快变成全非零的 `[1, 1, 1, 1, 1]`——**稀疏张量在 All-Reduce 过程中越传越稠密**（*Optimizing Network Performance for Distributed DNN Training on GPU Clusters* [Sun et al. 2019]）。

两种缓解思路：
1. 采用**一致的稀疏模式 / 粗粒度稀疏（same sparsity pattern, coarse-grained sparsity）**（`arXiv:1902.06855`）。
2. 在 Ring All-Reduce 的**中间步骤再次执行剪枝**。

#### PowerSGD：低秩梯度压缩（Slides 53–54）

出自 *PowerSGD: Practical Low-Rank Gradient Compression for Distributed Optimization* [Vogels et al. 2019]：
- **动机**：克服细粒度稀疏剪枝的不规则稀疏模式，从根本上避免梯度在跨节点 All-Reduce 中变稠密。
- **方法**：放弃非结构化剪枝，改用**低秩矩阵分解（Low-Rank Factorization）**近似梯度矩阵。由于低秩分解后的因子矩阵在所有服务器上具有**完全相同的规则稠密维度**，可以直接无缝复用高效稠密 All-Reduce 通信原语。
- **加速效果（Slide 54）**：在 1 至 16 个工作节点上，无论采用 **GLOO 后端**还是 **NCCL 后端**，相比标准 SGD 与 Signum，**PowerSGD（Rank 2）** 随着节点数增加均展现出接近**线性的加速比（Linear Speedup）**。

#### 梯度剪枝方法总结对比（Slide 55）

| 方法 | 核心机制 | 特点与优势 |
| :--- | :--- | :--- |
| **Gradient Sparsification（稀疏通信）** | Top-$k$ 剪枝 + 本地梯度累积 | 仅适用于较低稀疏率与简单模型 |
| **Deep Gradient Compression（DGC）** | 动量修正 + 本地梯度裁剪 + 预热训练 | 可达 **$99.9\%$ 极高稀疏度**同时保持无损精度 |
| **PowerSGD** | 低秩分解替代细粒度剪枝 | 规则稠密因子维度一致，天然兼容 All-Reduce |

---

### 3.2 梯度量化：1-Bit SGD、阈值量化与 TernGrad

除剪枝外，**梯度量化（Gradient Quantization）**通过降低每个梯度元素的比特宽度来削减通信带宽需求（Slides 56–60）：

1. **1-Bit SGD（Slides 57–58）**
   - 出自 *1-bit stochastic gradient descent and its application to data-parallel distributed training of speech DNNs* [Seide / Frank 2014]。
   - **核心方法**：将 32-bit 浮点梯度 $g_t$ 加上上一步的量化误差残差 $\Delta_t$ 形成 $G_t = g_t + \Delta_t$，将其每个元素量化为 **1-bit**；同时引入**按列缩放因子（column-wise scaling factor）**用于反量化重建，并持续执行**量化误差累积（quantization error accumulation）**以弥补低比特截断损失。
2. **阈值量化（Threshold Quantization，Slide 59）**
   - 出自 *Scalable distributed DNN training using commodity GPU cloud computing* [Strom / Nikko 2015]。
   - **核心方法**：预先选定固定阈值 $\tau$，**$\tau$ 同时充当筛选阈值与反量化重建值**（仅发送幅值超过 $\tau$ 的位置及其符号位，其余置零），并结合**量化误差累积**。
   - **不足**：阈值 $\tau$ 需要依赖经验手工调参选择。
3. **TernGrad：三值随机量化（Slide 60）**
   - 出自 *TernGrad: Ternary Gradients to Reduce Communication in Distributed Deep Learning* [Wen et al. 2017]。
   - **核心方法**：将每个梯度元素 $g_i$ 以随机概率量化到三值集合 $\{0, +1, -1\}$（乘以全局缩放系数 $\max(|g|)$），其中取非零符号的概率为 $\frac{|g_i|}{\max(|g|)}$，严格满足**无偏期望性质**：
     $$\mathbb{E}\big[\text{Quantize}(g_i)\big] = g_i$$
   - **特点**：**无需量化误差累积（No quantization error accumulation）**，可实时在线（on the fly）完成量化与传输。

---

## 四、延迟梯度更新：突破网络延迟瓶颈

### 4.1 带宽易提，延迟难降（Slides 62–64）

分布式通信的两大物理维度呈现显著的不对称性：**“带宽容易提升，延迟很难改善（Bandwidth is Easy to Improve, Latency is Hard）”**（[Zhu 2021]）。

![带宽与延迟的本质差异：带宽既可通过稀疏/量化梯度压缩至 0.1%，也可通过从百兆以太网、25Gbps 光纤到 400Gbps InfiniBand 的硬件升级不断提升；而延迟受限于物理光速与信号拥塞](/assets/images/lec20_s63.png)

- **带宽总有办法持续提升**：
  1. **算法侧**：梯度剪枝（Sparse Communication、DGC、PowerSGD）与梯度量化（1-Bit SGD、TernGrad）可将传输数据量压缩至 $0.1\%$ 量级。
  2. **硬件侧**：网络硬件迭代不断拉高带宽上限——从家用路由器/以太网（`100 Mbps ~ 1 Gbps`），升级到服务器光纤交换机（`1 Gbps ~ 25 Gbps`），再到 Mellanox 线缆 / InfiniBand（`20 Gbps ~ 400 Gbps`）。
- **延迟极难消除的根本原因（Slide 64）**：
  1. **物理极限（Physical limits）**：即使以光速传播，信号往返上海（PVG）与波士顿（BOS）之间仍至少需要 **162 ms**。
  2. **信号拥塞（Signal congestion）**：城市办公与家庭无线环境存在严重的信道竞争与拥塞排队。

### 4.2 传统同步 SGD 的高延迟停顿问题（Slides 65–68）

在**标准分布式同步 SGD（Vanilla Distributed Synchronous SGD）**中，本地计算（Computation）与梯度通信（Communication）严格**串行交替执行**：每个 Worker 在完成一次计算后，必须阻塞等待所有节点的梯度传输与同步屏障（Synchronization Barrier）完成，才能开始下一步迭代。当网络延迟升高时，通信等待窗口剧烈拉长，GPU 绝大部分时间处于空转状态。

**核心启示（Slide 68）**：能否允许使用**陈旧梯度（Stale Gradients）**（类比课程作业允许使用延迟提交天数），从而将**通信与计算完全重叠（Overlap Communication with Computation）**？

### 4.3 延迟梯度平均（Delayed Gradient Averaging, DGA）（Slides 69–72）

**延迟梯度平均（DGA，[Zhu 2021]）**将第 $i$ 步发出的梯度同步结果**延迟 $D$ 步**，推迟到第 $(i+D)$ 步再接收并应用。在梯度于网络中传输的 $D$ 步窗口内，各工作节点无需阻塞，持续执行本地计算更新——由此将高昂的网络延迟完全隐藏在本地计算背后，使总训练时间不受通信延迟拖累。

#### 算法伪代码（Slide 71）

```python
G = {}
for iter in 1...max_iters:
    g = grad(net, data)
    send(g, id=iter)
    G[iter] = g
    avg_g = recv(id=iter - D)
    W = W - lr * (g - G[iter - D] + avg_g)
```

#### 处理陈旧性：梯度修正项（Slide 72）

以延迟 $D=3$ 为例，在第 4 步迭代时才收到第 1 步发出并完成全局平均的梯度 $\overline{\nabla w}^{(i-D)}$。如何将该陈旧梯度应用到优化器中？

- **直接替换应用（损害精度）**：
  $$w^{(i, j)} = w^{(i, j)} - \eta \overline{\nabla w}^{(i - D)}$$
- **带梯度修正项的应用（DGA 核心公式）**：
  $$w^{(i, j)} = w^{(i, j)} - \eta \left(\nabla w^{(i, j)} - \nabla w^{(i - D, j)} + \overline{\nabla w}^{(i - D)}\right)$$

其中 $\nabla w^{(i, j)}$ 是当前节点 $j$ 在第 $i$ 步刚算出的新鲜本地梯度，$\nabla w^{(i - D, j)}$ 是节点 $j$ 在 $D$ 步前缓存的旧本地梯度，$\overline{\nabla w}^{(i - D)}$ 是 $D$ 步前全局节点平均后的梯度。

**ResNet-18 on CIFAR-10 不同延迟步数 $D$ 下的精度对比（Slide 72）**：

| 延迟步数 $D$ | 无梯度修正（w/o correction） | 有梯度修正（w/ gradient correction） | 精度提升 |
| :---: | :---: | :---: | :---: |
| $D = 5$ | $88.7\%$ | **$89.2\%$** | $+0.5\%$ |
| $D = 10$ | $86.9\%$ | **$89.3\%$** | $+2.4\%$ |
| $D = 15$ | $85.5\%$ | **$89.0\%$** | $+3.5\%$ |
| $D = 20$ | $84.2\%$ | **$88.7\%$** | $+4.5\%$ |

可见随着延迟 $D$ 增大至 20 步，直接应用陈旧梯度导致准确率骤降 $4.5\%$ 以上，而引入梯度修正项后，即使在 $D = 20$ 的高延迟下仍能保持约 $88.7\% \sim 89.3\%$ 的高准确率。

### 4.4 真实集群加速比基准测试（Slides 73–74）

在视觉（Vision）与语言（Language）两类任务上，对比联邦学习标准方法 FedAvg（本地更新步数 $K=5$ 与 $K=10$）与 **DGA（$K=5, D=20$）** 在 1、2、4、8 节点上的真实加速比（Speedup）：

| 任务领域 | 方法 | 1 节点 | 2 节点 | 4 节点 | 8 节点 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Vision** | FedAvg ($K=5$) | $1.0\times$ | $0.6\times$ | $1.5\times$ | $2.6\times$ |
| **Vision** | FedAvg ($K=10$) | $1.0\times$ | $0.9\times$ | $1.9\times$ | $3.8\times$ |
| **Vision** | **DGA ($K=5, D=20$)** | **$1.0\times$** | **$1.7\times$** | **$3.7\times$** | **$7.1\times$** |
| **Language** | FedAvg ($K=5$) | $1.0\times$ | $0.7\times$ | $1.4\times$ | $3.0\times$ |
| **Language** | FedAvg ($K=10$) | $1.0\times$ | $1.0\times$ | $2.2\times$ | $4.2\times$ |
| **Language** | **DGA ($K=5, D=20$)** | **$1.1\times$** | **$1.9\times$** | **$3.9\times$** | **$7.5\times$** |

在 8 节点高延迟环境下，传统 FedAvg 甚至在 2 节点时出现负加速（$0.6\times \sim 0.7\times$），而 DGA 凭借计算与通信重叠，在 8 节点上分别取得了 **$7.1\times$（视觉）** 与 **$7.5\times$（语言）** 的近线性扩展加速比。

---

## 本讲小结与参考文献

### 核心要点回顾（Slide 75）

1. **混合并行与自动并行**：结合 DP、PP、TP 与 SP 形成 2D/3D 并行，并借助 Alpa（Inter-op 动态规划 + Intra-op 0-1 整数线性规划）实现跨模型与跨集群的自动并行搜索。
2. **通信瓶颈的双重维度**：大集群同步训练同时受限于**网络带宽**（单次梯度传输体积）与**网络延迟**（物理光速与拥塞导致的同步停顿）。
3. **梯度压缩突破带宽瓶颈**：通过 DGC（动量修正 + 本地梯度裁剪 + 预热）、PowerSGD（All-Reduce 友好的低秩分解）以及 1-Bit SGD / 阈值量化 / TernGrad 实现百倍级带宽压缩。
4. **延迟梯度更新突破延迟瓶颈**：利用 DGA 将通信与计算流水线重叠，并借助梯度修正项 $\nabla w^{(i,j)} - \nabla w^{(i-D,j)} + \overline{\nabla w}^{(i-D)}$ 消除陈旧梯度带来的精度损失。

### 课程参考文献（Slide 76）

- Alham Fikri Aji & Kenneth Heafield, *Sparse Communication for Distributed Gradient Descent*, EMNLP 2017.
- Lianmin Zheng et al., *Alpa: Automating Inter- and Intra-Operator Parallelism for Distributed Deep Learning*, OSDI 2022.
- Yujun Lin, Song Han, Huizi Mao, Yu Wang, William J. Dally, *Deep Gradient Compression: Reducing the Communication Bandwidth for Distributed Training*, ICLR 2018 (arXiv 2017).
- Thijs Vogels, Sai Praneeth Karimireddy, Martin Jaggi, *PowerSGD: Practical Low-Rank Gradient Compression for Distributed Optimization*, NeurIPS 2019.
- Frank Seide, Hao Fu, Jasha Droppo, Gang Li, Dong Yu, *1-Bit Stochastic Gradient Descent and Its Application to Data-Parallel Distributed Training of Speech DNNs*, INTERSPEECH 2014.
- Nikko Strom, *Scalable Distributed DNN Training Using Commodity GPU Cloud Computing*, INTERSPEECH 2015.
- Dan Alistarh, Demjan Grubic, Jerry Li, Ryota Tomioka, Milan Vojnovic, *QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding*, NeurIPS 2017 (arXiv 2016).
- Ligeng Zhu, Hongzhou Lin, Yao Lu, Yujun Lin, Song Han, *Delayed Gradient Averaging: Tolerate the Communication Latency in Federated Learning*, NeurIPS 2021.
- 课内引用延伸文献：Megatron-LM (Narayanan et al., SC 2021)、DeepSpeed 3D Parallelism、LongVILA (Xue et al., 2024)、TernGrad (Wen et al., NeurIPS 2017)、Qian (1999) Momentum、Sun et al. (2019) ImageNet/AlexNet in 1.5 Minutes、Han et al. (2018) Bandwidth-Efficient Deep Learning。
