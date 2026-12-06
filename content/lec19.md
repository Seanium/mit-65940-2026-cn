本讲为 MIT 6.5940（TinyML and Efficient AI Computing）第 19 讲 **Distributed Training（Part I）** 的完整中文讲义，主讲人为 MIT 副教授、NVIDIA 杰出科学家韩松（Song Han），对应原版讲义 `Lec19-Distributed-Training-I.pdf`（共 103 页）。全讲系统梳理了大模型时代分布式训练的动机、四大并行范式（数据并行、流水线并行、张量并行、序列并行）、参数服务器与集合通信原语（Ring All-Reduce 与 Recursive Halving All-Reduce）、ZeRO-1/2/3 与 FSDP 显存切分机制，以及 GPipe、Megatron-LM、DeepSpeed Ulysses 与 Ring Attention 的核心工作原理。

## 课程大纲（Slides 1–3）

本讲围绕「理解分布式训练的工作机制并提升训练效率」展开，包含以下 8 个部分：

1. 背景与动机（Background and motivation）
2. 分布式训练的并行化方法总览（Parallelization methods for distributed training）
3. 数据并行（Data parallelism）
4. 通信原语（Communication primitives）
5. 降低数据并行的显存开销：ZeRO-1 / 2 / 3 与 FSDP（Reducing memory in data parallelism: ZeRO-1 / 2 / 3 and FSDP）
6. 流水线并行（Pipeline parallelism）
7. 张量并行（Tensor parallelism）
8. 序列并行（Sequence parallelism）

---

## 一、背景与动机（Slides 4–10）

### 1.1 模型规模持续膨胀：从视觉到自然语言处理

在计算机视觉与自然语言处理两大领域，更强的模型性能始终伴随着更高的计算与参数成本：

- **视觉模型演进（Slide 4，图表引自 Once-for-All 项目主页）**：随着 ImageNet Top-1 准确率从约 70% 提升至 80% 以上，模型的参数量（从 2M 到 64M）与计算量（MACs 从不足 1B 增长至近 9B）显著攀升，涵盖 MobileNetV2、ShuffleNet、IGCV3-D、MobileNetV1、InceptionV3、DenseNet-121/169/264、ResNet-50/101、ResNeXt-50/101、DPN-92 与 Xception 等典型架构。
- **NLP 模型规模呈指数级增长（Slide 5，风格改编自 Microsoft Turing Project，数据参考 Lambda Labs《Demystifying GPT-3》）**：从 2017 年至 2021 年，NLP 模型参数量跃升超过三个数量级：
  - **Transformer（2017）**：0.05B（5000 万参数）
  - **GPT（2018）**：0.11B
  - **BERT（2018）**：0.34B
  - **GPT-2（2019）**：1.5B
  - **Megatron-LM（2019）**：8.3B
  - **T-NLG（2020）**：17B
  - **GPT-3（2020）**：175B（图表中标注为 170B；具体规模为 **1750 亿模型参数**、**800 万网页**语料、约 **300 万 GPU 小时**训练算力）。

### 1.2 单卡训练的时间瓶颈与分布式训练的必要性

大模型的训练耗时已远超单张 GPU 的承受极限（Slide 6，基于 NVIDIA A100 实测与估算）：

| 模型 | 参数量（M） | 训练时间（A100 GPU 小时） |
| :--- | :---: | :---: |
| ResNet-50 | 26 | 31 |
| ResNet-101 | 45 | 44 |
| BERT-Base | 108 | 84 |
| Turing-NLG 17B | 17,000 | 待公布（TBA） |
| GPT-3 175B | 175,000 | 3,100,000 |

如果不采用分布式训练，仅用单张 GPU 训练 GPT-3 需要耗费 **355 年**！

Slide 7 用一则研发对话形象说明了训练周期过长的痛点：老板问「上个月你做了什么？」，回答「把模型训练了 1 个 epoch」；老板再问「那下个月计划是什么？」，回答「再训练 1 个 epoch」。因此（Slide 8）：

- **开发者与研究者的时间远比硬件更宝贵**。
- 如果一项训练任务原本需要 **10 个 GPU 天**，通过分布式训练并行化，在 **1024 张 GPU** 上理想情况下仅需 **14 分钟**即可完成，从而极大地加速研发与实验迭代周期。

### 1.3 大规模分布式训练实例：SUMMIT 超算上的 TSM 视频训练

**硬件平台：SUMMIT 超级计算机（Slide 9）** 单节点配置如下：

- **CPU**：2 颗 16 核 IBM POWER9（通过双路 NVLink 互联，单侧带宽 25 GB/s）
- **GPU**：6 张 NVIDIA Tesla V100
- **内存（RAM）**：512 GB DDR4
- **存储系统**：250 PB
- **节点间网络互联**：双轨 EDR InfiniBand，带宽 200 Gbit/s

**训练任务：TSM（Temporal Shift Module for Efficient Video Understanding，Lin et al. 2019）视频识别模型（Slide 10）**：

- **模型配置**：8 帧输入的 ResNet-50 TSM 视频识别网络（通过对特征张量 $[T, C, H, W]$ 沿时间维 $T$ 将部分通道向前/向后平移、边界补零与截断，在不增加计算量的前提下实现时序建模）。
- **数据集**：Kinetics（24 万段训练视频，累计约 **660 小时**视频）训练 **100 个 epoch**。

不同集群规模下的训练耗时与精度对比如下：

| 集群配置 | 训练时间 | Top-1 准确率 |
| :--- | :---: | :---: |
| 1 个 SUMMIT 节点（6 张 GPU） | 49 小时 50 分钟 | 74.1% |
| 128 个 SUMMIT 节点（768 张 GPU） | 28 分钟 | 74.1% |
| 256 个 SUMMIT 节点（1536 张 GPU） | **14 分钟（211× 加速）** | 74.0% |

借助 1536 张 GPU 的分布式训练，该任务的训练时间实现了超过 **200 倍加速**——从接近 2 天缩短至 14 分钟，同时几乎无损保持精度（74.1% → 74.0%）。

---

## 二、分布式训练的并行化方法总览（Slides 11–31）

分布式训练主要包含四种核心并行化维度（Slide 12）：

1. **数据并行（Data Parallelism, DP）**
2. **流水线并行（Pipeline Parallelism, PP）**
3. **张量并行（Tensor Parallelism, TP）**
4. **序列并行（Sequence Parallelism, SP）**

### 2.1 数据并行（Slides 13–15）

- **切分对象**：切分训练数据（Split the data）。
- **模型放置**：所有设备（GPU 1, GPU 2, …, GPU $N$）保存**完全相同的完整模型副本（Same model across devices）**，各自处理不同的数据子集。

### 2.2 流水线并行（Slides 16–21）

- 图示引自 CMU 15-849（Jia, 2022）。
- **切分对象**：**切分模型（Split the model）**——按网络层将模型划分为多个阶段（Stages），依次放置于 GPU 1, GPU 2, …, GPU $N$ 上。
- **数据放置**：仅维护**单份数据流（Single copy of data）**，数据按流水线依次流经各个 GPU 上的模型子段。

### 2.3 张量并行（Slides 22–28）

- **切分对象**：在网络层内部对权重张量与激活进行切分，然后同步结果（**Split the activations then sync**）。
- 每张 GPU（例如 GPU 1、GPU 2、GPU 3）同时承担同一层的部分通道/神经元计算，并在关键同步点汇总激活，以继续推进至下一层计算。

![Lecture 19 Slide 24：张量并行（Tensor Parallelism）在网络第一层的并行计算示意——将单层神经元/激活划分给 GPU 1、GPU 2、GPU 3 并行计算，并在层末同步。](/assets/images/lec19_s24.png)

![Lecture 19 Slide 27：张量并行在深层网络中的连续推进示意——逐层在多张 GPU 上切分激活并执行同步，直至输出最终结果。](/assets/images/lec19_s27.png)

### 2.4 序列并行（Slides 29–31）

针对长文本训练，Transformer 激活张量的形状为：

$$
[\text{Batch Size},\ \text{Tokens},\ \text{Hidden Dimension}]
$$

- **数据并行（Data Parallelism）**：沿 **Batch 维度**切分数据（Splits Batch）。
- **序列并行（Sequence Parallelism）**：沿 **Tokens（序列长度）维度**切分数据（Splits Tokens），专门应对长上下文场景（其中 Tokens 长度可超过 **100K**），将同一长序列的不同片段分配至 GPU 1, GPU 2, …, GPU $N$ 上协同训练。

---

## 三、数据并行与参数服务器架构（Slides 32–42）

### 3.1 参数服务器（Parameter Server）框架（Slide 33）

参考 *Scaling Distributed Machine Learning with the Parameter Server*（Mu Li et al., 2014），架构图示引自 *Deep Gradient Compression*（Lin et al., 2018）。参数服务器架构将集群划分为两类不同角色：

- **参数服务器（Parameter Server, PS）**：整个训练过程的中心控制器，负责接收来自各工作节点的梯度 $\Delta W$，执行聚合与参数更新，并将聚合后的最新结果发回各工作节点。
- **工作节点（Worker Nodes）**：配备硬件加速器与数据集存储的计算节点，负责在各自切分得到的数据分片上计算局部梯度，并将其发送给参数服务器。

### 3.2 参数服务器数据并行的五步工作流（Slides 34–41）

整个基础设施由「参数服务器（维护全局神经网络模型与聚合梯度）」和「工作节点池（每个节点持有本地数据分片、本地模型副本与本地梯度）」组成，每轮迭代循环执行以下 5 个步骤：

1. **复制/拉取模型（Replicate / Pull）**：将参数服务器上的最新模型权重复制并拉取至每个工作节点，形成本地模型副本（Slide 35）。
2. **切分训练数据（Split Training Data）**：将训练数据集**随机且均匀地（Randomly but Evenly）**切分并分发至各个工作节点（Slide 36）。
3. **计算梯度（Compute Gradients）**：各工作节点基于本地模型副本和本地数据分片，独立执行前向与反向传播，计算本地梯度（Slide 37）。
4. **聚合与同步梯度（Aggregate and Synchronize Gradients / Push & Sum）**：各工作节点将本地梯度推送（Push）至参数服务器，由参数服务器完成求和/平均聚合（Slide 38）。
5. **执行梯度下降更新参数（Update Model Weights）**：参数服务器利用聚合后的全局梯度执行优化器更新步骤，刷新全局模型权重（Slide 39），随后回到第 1 步拉取最新权重并重复迭代（Slides 40–41）。

概括为完整流水链路：**Replicate → Split Data → Compute Gradients → Push & Sum → Update**。

### 3.3 单节点训练与分布式训练算法对比（Slide 42）

**单节点训练（Single Node Training）**：

对迭代轮次 $i = 0, \dots, T$：
1. 从数据集中采样批次数据 $x^{(i)}, y^{(i)}$；
2. 计算梯度：$\nabla w^{(i)} = f(x^{(i)}, y^{(i)}; w^{(i)})$；
3. 执行梯度下降步：$w^{(i+1)} = w^{(i)} - \eta \nabla w^{(i)}$（原讲义简写为就地更新 $w^{(i)} = w^{(i)} - \eta \nabla w^{(i)}$）。

**分布式训练（Distributed Training，含参数服务器与 $N$ 个工作节点 $j$）**：

对迭代轮次 $i = 0, \dots, T$：
1. **同步步骤 1**：从参数服务器复制/拉取最新模型权重（原讲义文字笔误作 `Replicate / pull gradients from parameter server`，实际语义为拉取全局权重参数 $w^{(i)}$）；
2. 各节点 $j$ 从数据集中采样本地批次 $x^{(i,j)}, y^{(i,j)}$；
3. 各节点 $j$ 计算本地梯度：$\nabla w^{(i,j)} = f(x^{(i,j)}, y^{(i,j)}; w^{(i,j)})$；
4. **同步步骤 2**：将本地梯度 $\nabla w^{(i,j)}$ 推送（Push）至参数服务器并汇总求和/平均得到全局梯度 $\nabla w^{(i)}$；
5. 在参数服务器上执行参数更新：$w^{(i,j)} = w^{(i,j)} - \eta \nabla w^{(i)}$。

可以看到，分布式数据并行相比单节点训练引入了**两次跨节点同步步骤（Two synchronization steps）**——参数拉取与梯度推送聚合。

---

## 四、通信原语与集合通信算法（Slides 43–66）

### 4.1 基础通信原语分类（Slides 44–47）

分布式训练中的通信操作（底层通常由 Socket / MPI / Gloo / NCCL 实现）按参与节点拓扑可分为三类：

1. **一对一通信（One-to-One，Slide 44）**：
   - **Send & Recv**：将数据从一个进程直接传输到另一个进程（例如节点 `n0 -> n3`），是最基础的分布式通信原语。
2. **一对多通信（One-to-Many，Slides 45–46）**：
   - **Scatter（分发）**：由根节点（如节点 0）将一个大张量切分为不同片段，分别发送给其他所有工作节点。
   - **Gather（收集）**：根节点从所有其他工作节点接收张量并拼接。例如各节点持有 `[1]`, `[2]`, `[3]`, `[4]`，经 Gather 后根节点得到 `[1, 2, 3, 4]`。
   - **Reduce（归约）**：与 Gather 类似，但在聚合过程中执行求和或求平均运算。例如 `[1]`, `[2]`, `[3]`, `[4]` 经 Reduce（求和）后根节点得到 `[1 + 2 + 3 + 4] = [10]`。
   - **Broadcast（广播）**：根节点将完全相同的张量副本发送给其他所有工作节点。
3. **多对多通信（Many-to-Many，Slide 47）**：
   - **All-Reduce（全归约）**：对所有工作节点的数据执行 Reduce，并使**每个工作节点都获得最终的归约结果**。
   - **All-Gather（全收集）**：对所有工作节点的数据执行 Gather，并使**每个工作节点都获得完整的拼接结果**。

### 4.2 参数服务器中的通信模式与带宽瓶颈（Slides 48–53）

设集群中有 $N$ 个训练工作节点（Workers）：

- **所用通信原语（Slide 50）**：
  - **Replicate & Pull**：对应 **Broadcast**（参数服务器向所有 $N$ 个工作节点广播参数）。
  - **Push & Sum**：对应 **Reduce**（将所有 $N$ 个工作节点的梯度归约平均至参数服务器）。
- **单节点带宽需求（Slide 52）**：
  - **Replicate & Pull**：每个 Worker 的带宽需求为 $O(1)$，而中心 Parameter Server 的带宽需求为 $O(N)$。
  - **Push & Sum**：每个 Worker 的带宽需求为 $O(1)$，而中心 Parameter Server 的带宽需求为 $O(N)$。
- **核心瓶颈（Slide 53）**：中心参数服务器的通信带宽需求随工作节点数量 $N$ **线性增长**，当集群规模扩大时，参数服务器会迅速成为严重瓶颈。
- **破局思路**：能否在**没有中心服务器**的情况下完成梯度聚合？答案正是 **All-Reduce**！

### 4.3 四种分布式聚合方案的演进与对比（Slides 54–57）

1. **朴素串行 All-Reduce（Sequential All-Reduce，Slide 54）**：
   - 每一步以一个节点 $i$ 为目标执行一次独立的 Reduce（步骤 1 归约至节点 0，步骤 2 归约至节点 1，…，步骤 $N$ 归约至节点 $N-1$）。
   - 伪代码：
     ```text
     For i := 0 to N:
         Allreduce(work[i])   # 讲义中指依次对各目标节点执行单次 Reduce
     ```
   - 复杂度：**时间 $O(N)$，单节点峰值带宽 $O(N)$，总带宽 $O(N)$**。

2. **环形 All-Reduce（Ring All-Reduce，Slide 55）**：
   - 将所有工作节点组织为逻辑环，每一步中每个节点仅向相邻节点执行一次点对点发送（Send）和接收合并（Recv & Merge）。
   - 伪代码：
     ```text
     For i := 0 to N:
         send(src=i, dst=(i+1)%N, data=worker[i])
         obj = recv(src=(i+1)%N, dst=i)
         worker[i] = merge(obj, worker[i])
     ```
   - 复杂度：**时间 $O(N)$，单节点峰值带宽降至 $O(1)$（显著优化），总带宽 $O(N)$**。

3. **朴素并行 All-Reduce（Parallel Reduce，Slide 56）**：
   - 在单一时间步内同时并行发起所有 $N$ 个目标节点的 Reduce 操作。
   - 伪代码：
     ```text
     Parallel for i := 0 to N:
         Allreduce(work[i])
     ```
   - 复杂度：**时间降至 $O(1)$（显著优化），单节点峰值带宽 $O(N)$，总带宽恶化至 $O(N^2)$**。

4. **四种方案综合对比（Slide 57）**：

| 分布式聚合方案 | 通信时间（步数） | 单节点峰值带宽 | 集群总带宽 |
| :--- | :---: | :---: | :---: |
| Parameter Server（参数服务器） | $O(1)$ | $O(N)$ | $O(N)$ |
| All-Reduce - Sequential（串行） | $O(N)$ | $O(N)$ | $O(N)$ |
| All-Reduce - Ring（环形） | $O(N)$ | **$O(1)$** | $O(N)$ |
| All-Reduce - Parallel（全并行） | **$O(1)$** | $O(N)$ | $O(N^2)$ |

自然引出下一个问题：能否结合 Ring 的低单节点带宽优势与 Parallel 的低步数延迟优势？

### 4.4 递归减半 All-Reduce（Recursive Halving All-Reduce，Slides 58–66）

源自 Thakur, Rabenseifner & Gropp（2005）*Optimization of collective communication operations in MPICH*。以 8 个节点（编号 1 至 8）为例，演示超立方体风格的倍距配对交换过程：

- **初始状态（Slides 58–59）**：每个节点仅持有自身局部数据（以不同颜色标识）。
- **Step 1（Slides 60–61）**：每个节点与偏移量为 **1**（offset = 1）的相邻节点配对交换并归约：`(1↔2), (3↔4), (5↔6), (7↔8)`。完成后每对节点持有 2 个节点的聚合数据。
- **Step 2（Slides 62–63）**：每个节点与偏移量为 **2**（offset = 2）的邻居配对交换并归约：`(1↔3), (2↔4), (5↔7), (6↔8)`。完成后每组 4 个节点持有 4 个节点的聚合数据。
- **Step 3（Slides 64–66）**：每个节点与偏移量为 **4**（offset = 4）的邻居配对交换并归约：`(1↔5), (2↔6), (3↔7), (4↔8)`。完成后所有 8 个节点均持有全部 8 个节点的完整归约结果。

**核心结论（Slide 66）**：对于 $N$ 个工作节点，递归减半/倍增 All-Reduce 仅需 **$\log_2(N)$ 步**即可完成全部聚合，且每一步每个节点只与一个对端通信。

---

## 五、降低数据并行的显存开销：ZeRO-1 / 2 / 3 与 FSDP（Slides 67–73）

### 5.1 数据并行的显存冗余危机（Slides 68–69）

以训练超大模型 **GPT-3 175B** 为例：仅以 FP16（每参数 2 字节）存储模型权重就需要：

$$
175\text{B} \times 2\text{ Bytes} = 350\text{ GB} > 80\text{ GB（NVIDIA A100 单卡显存上限）}
$$

即便是最顶级的 GPU 也无法装下仅模型权重本身；更何况训练过程还必须额外存储**梯度（Gradients）**与**优化器状态（Optimizer States）**。

在朴素数据并行（Baseline DP）中，$N$ 张 GPU 各自完整保存一份模型权重、梯度和优化器状态，导致严重的 $N$ 倍显存冗余，训练大模型时极易触发显存溢出（OOM）。

设 $N$ 为 GPU 数量，$\Psi$ 为模型参数量，在混合精度（FP16 权重与梯度 + FP32 Adam 优化器）训练配置下，每参数显存开销构成为：
- **模型权重（Weights）**：2 字节（FP16）
- **梯度（Gradients）**：2 字节（FP16）
- **优化器状态（Optimizer States）**：$K = 12$ 字节（来自 ZeRO 论文定义：FP32 主权重副本 4 字节 + FP32 一阶动量 4 字节 + FP32 二阶方差 4 字节）

因此，朴素数据并行下每张 GPU 的静态模型状态显存占用为：

$$
M_{\text{Baseline}} = (2 + 2 + 12)\Psi = 16\Psi\text{ Bytes}
$$

即使在拥有 80 GB 显存的 A100/H100 上，朴素数据并行可训练的最大模型规模也仅为 $80\text{ GB} / 16\text{ Bytes} = \mathbf{5.0\text{B}}$，远低于当时 175B 的 SOTA 规模。

### 5.2 DeepSpeed ZeRO 三阶段切分与 PyTorch FSDP（Slides 70–73）

源自微软 *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*（Rajbhandari et al., 2019），核心思想是通过在数据并行组内的 $N$ 张 GPU 之间**分片（Partition / Shard）**消除冗余状态：

- **ZeRO-1（Slide 70）**：切分**优化器状态（Optimizer States）**，每张 GPU 仅维护总参数的 $1/N$ 对应的优化器状态。
  $$
  M_{\text{ZeRO-1}} = \left(2 + 2 + \frac{12}{N}\right)\Psi\text{ Bytes}
  $$
  当 $N = 64$ 时，每参数约占 $4.2\text{ Bytes}$，80 GB 显存可训练模型上限提升至 $80\text{ GB} / 4.2\text{ Bytes} \approx \mathbf{19\text{B}}$。

- **ZeRO-2（Slide 71）**：切分**优化器状态 + 梯度（Optimizer States & Gradients）**。
  $$
  M_{\text{ZeRO-2}} = \left(2 + \frac{2}{N} + \frac{12}{N}\right)\Psi\text{ Bytes}
  $$
  当 $N = 64$ 时，每参数约占 $2.2\text{ Bytes}$，80 GB 显存可训练模型上限提升至 $80\text{ GB} / 2.2\text{ Bytes} \approx \mathbf{36\text{B}}$。

- **ZeRO-3（Slide 72）**：切分**优化器状态 + 梯度 + 模型权重（Optimizer States, Gradients & Weights）**，彻底消除所有模型状态冗余。
  $$
  M_{\text{ZeRO-3}} = \left(\frac{2}{N} + \frac{2}{N} + \frac{12}{N}\right)\Psi = \frac{16}{N}\Psi\text{ Bytes}
  $$
  当 $N = 64$ 时，每参数仅占 $0.25\text{ Bytes}$，80 GB 显存可训练模型上限跃升至 $80\text{ GB} / 0.25\text{ Bytes} = \mathbf{320\text{B}}$。

**工程实现（Slide 73）**：在 PyTorch 生态中，ZeRO-3 对应的官方实现即为 **FullyShardedDataParallel（简称 FSDP）**。

| 方案 | 切分内容 | 单卡显存占用（Bytes） | $N=64$ 单参数字节数 | 80 GB 单卡可训最大模型（$N=64$） |
| :--- | :--- | :---: | :---: | :---: |
| Baseline DP | 无切分（全量复制） | $(2 + 2 + 12)\Psi$ | $16.0\text{ B}$ | $5.0\text{B}$ |
| ZeRO-1 | 优化器状态 | $(2 + 2 + 12/N)\Psi$ | $\approx 4.2\text{ B}$ | $19\text{B}$ |
| ZeRO-2 | 优化器状态 + 梯度 | $(2 + 2/N + 12/N)\Psi$ | $\approx 2.2\text{ B}$ | $36\text{B}$ |
| ZeRO-3 / FSDP | 优化器状态 + 梯度 + 模型权重 | $(2/N + 2/N + 12/N)\Psi$ | $0.25\text{ B}$ | **$320\text{B}$** |

---

## 六、流水线并行（Slides 74–80）

### 6.1 按层切分模型以突破单卡显存限制（Slide 75）

与数据并行切分数据不同，**流水线并行（Pipeline Parallelism, PP）**按层切分模型并将不同层段放置到不同 GPU 上。以 GPT-3 的 350 GB FP16 权重为例，切分到 8 张 GPU 上后，每卡仅需承载：

$$
350\text{ GB} / 8\text{ cards} = 43.75\text{ GB} < 80\text{ GB}
$$

从而使超大模型能够在多卡集群上顺利部署与训练。

![Lecture 19 Slide 75：流水线并行（Pipeline Parallelism）将 GPT-3 模型按层均匀切分至 8 张 GPU，单卡权重显存由 350 GB 降至 43.75 GB（小于 A100 的 80 GB 显存上限）。](/assets/images/lec19_s75.png)

### 6.2 朴素流水线并行的设备利用率困境（Slides 76–78）

参考 *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*（Huang et al., 2018），以 4 层网络（分布在 4 张设备上）为例，记 $F_k$ 为第 $k$ 层前向传播、$B_k$ 为第 $k$ 层反向传播：

- **执行流程**：依次串行执行 $F_0 \to F_1 \to F_2 \to F_3 \to B_3 \to B_2 \to B_1 \to B_0 \to \text{Update}$。
- **严重缺陷（Slides 77–78）**：在任意时刻，**仅有一张设备处于计算状态**，其余 3 张设备全部处于空闲等待（Idle / 气泡 Bubble）状态。在这个 4 层网络的例子中，理论设备利用率仅为 **$25\%$**，资源浪费极为严重！

### 6.3 GPipe：微批次（Micro-Batch）流水线并行（Slides 79–80）

- **核心思想**：将单个大 Batch 拆分为多个更小的 **微批次（Micro-batches）**。例如将形状为 `[16, 10, 512]` 的输入张量拆分为 4 个 `[4, 10, 512]` 的微批次。
- **可行性动机**：在同一个 Batch 的计算完成并执行 Update 之前，模型权重保持不变，因此可以将不同微批次的前向传播（$F_{k,0}, F_{k,1}, F_{k,2}, F_{k,3}$）和反向传播（$B_{k,3}, B_{k,2}, B_{k,1}, B_{k,0}$）在各阶段之间以流水线方式重叠执行，最后统一聚合梯度并执行一次 Update。
- **加速效果（Slide 80）**：在 4 阶段流水线 + 4 微批次的配置下，设备利用率从朴素实现的 **25%** 提升至 **57%**（约 **2.3×–2.5×** 提升）。微批次数量（chunks）越多，流水线气泡占比越小，设备利用率越高。

---

## 七、张量并行（Slides 81–90）

### 7.1 动机与 Megatron-LM 细粒度层内切分（Slides 82–83）

即便采用微批次优化，流水线并行仍存在不可避免的流水线气泡（GPU 空闲时间）。为了在保持低显存占用的同时进一步压榨算力利用率，**张量并行（Tensor Parallelism, TP）**（源自 *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*, Shoeybi et al., 2019）采用了更细粒度的**层内切分**策略：

- 将单个权重张量 $A$ 切分为 $N$ 块 $[A_1, A_2, \dots, A_N]$，在多张 GPU 上并行完成矩阵乘法：
  $$
  Y = X A = X [A_1, A_2, A_3] = [X A_1, X A_2, X A_3] = [Y_1, Y_2, Y_3]
  $$
- 在 Megatron-LM 计算图中，使用一对共轭算子 $f$ 和 $g$ 来表示前向与反向传播中的同步原语（Identity 与 All-Reduce），使参数和蓝色激活部分高效切分于多张 GPU 之上。

### 7.2 前馈网络（FFN）的两层交替切分策略（Slides 84–87）

以具体的连续两层矩阵乘法 `[1, 2] @ [2, 6] @ [6, 2]` 在 2 张 GPU 上切分为例：

1. **第一层 Linear：按列并行切分（Column Parallel，Slides 84–85）**：
   - 将第一个权重矩阵 $A \in \mathbb{R}^{2 \times 6}$ 按列切分为 $A_1, A_2 \in \mathbb{R}^{2 \times 3}$。
   - 使用 **Broadcast** 将输入 $X \in \mathbb{R}^{1 \times 2}$ 复制到所有设备。
   - 两张 GPU 并行计算局部输出 $Y_1 = X A_1 \in \mathbb{R}^{1 \times 3}$ 和 $Y_2 = X A_2 \in \mathbb{R}^{1 \times 3}$（若中间有逐元素非线性激活函数如 GeLU，可直接在各卡局部独立计算）。

2. **第二层 Linear：按行并行切分（Row Parallel，Slide 86）**：
   - 将第二个权重矩阵 $B \in \mathbb{R}^{6 \times 2}$ 按行切分为 $B_1, B_2 \in \mathbb{R}^{3 \times 2}$。
   - 两张 GPU 直接接收上一层留在本地的 $Y_1, Y_2$，**无需任何中间通信**，分别计算局部结果 $Z_1 = Y_1 B_1$ 与 $Z_2 = Y_2 B_2$。
   - 最后通过一次 **All-Reduce（求和）** 将 $Z_1$ 与 $Z_2$ 汇总得到完整的最终输出 $Z = Z_1 + Z_2 \in \mathbb{R}^{1 \times 2}$。

**关键设计收益（Slide 87）**：第一层 GEMM 按列切分、第二层 GEMM 按行切分，使得第二层可以直接消费第一层的切分输出而省去中间通信。只要通信不成为瓶颈，所有 GPU 均能保持接近 100% 的计算利用率。

### 7.3 自注意力层（Self-Attention）的张量并行切分（Slides 88–90）

自注意力模块利用多头注意力（Multi-Head Attention）各头相互独立的天然结构，同样采用「先列后行」的配对切分方案：

1. **QKV 投影层：按列切分（Slide 88）**：
   - 将 $W_Q, W_K, W_V$ 矩阵沿列维度切分为 $(Q_1, Q_2), (K_1, K_2), (V_1, V_2)$（等价于按注意力头切分）。
   - 输入 $X$ 通过 Broadcast 分发至各设备，各设备本地并行计算对应的 $(Q'_1, K'_1, V'_1)$ 和 $(Q'_2, K'_2, V'_2)$。

![Lecture 19 Slide 88：张量并行在 Self-Attention 中对 QKV 投影层的按列切分（Column Parallel）示意图——输入 X 广播至各卡，按注意力头并行计算局部 Q'、K'、V'。](/assets/images/lec19_s88.png)

2. **局部注意力计算（Slide 89）**：
   - 各设备直接在本地独立计算各自注意力头的 $\text{Softmax}(Q'_i K'_i{}^\top) V'_i$，输出局部结果 $Y_1, Y_2$，**全程零额外通信**。

3. **输出投影层（Output Projection）：按行切分（Slide 90）**：
   - 将输出投影矩阵 $B$ 按行切分为 $B_1, B_2$。
   - 各设备无须同步即可并行计算 $Z_1 = Y_1 B_1$ 与 $Z_2 = Y_2 B_2$，最终仅需一次 **All-Reduce** 即可汇总得到完整输出 $Z = Z_1 + Z_2$。

---

## 八、序列并行（Slides 91–96）

### 8.1 序列并行的核心挑战（Slide 92）

在超长上下文训练中，将输入张量沿序列（Token）维度切分到多张 GPU：

- **在全连接层（FC / FFN）中**：不同 Token 之间彼此独立，序列并行在计算行为上**与数据并行完全等价**，无需跨卡通信。
- **在注意力层（Attention）中**：每个 Query Token 必须与**全部序列**的 Key 和 Value 计算相似度，而这些 Keys 和 Values 分散在不同的 GPU 上，因此序列并行在 Attention 层的实现极具挑战性。

### 8.2 方案一：DeepSpeed Ulysses——在注意力层重切分维度（Slide 93）

源自 *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models*（Jacobs et al., 2023）：

- **FC 层切分方式**：按 **Token（序列维）**切分——GPU 1 持有 Token 1 的全部头，GPU 2 持有 Token 2 的全部头，GPU 3 持有 Token 3 的全部头。
- **进入 Attention 前的重排通信**：通过一次 **All-to-All 集合通信**，将张量布局从「按 Token 切分」转换为「按 **Head（注意力头维）**切分」：
  - GPU 1 收集到所有 Token（Token 1, 2, 3）对应的 Head 1 的 $Q, K, V$；
  - GPU 2 收集到所有 Token 对应的 Head 2 的 $Q, K, V$；
  - GPU 3 收集到所有 Token 对应的 Head 3 的 $Q, K, V$。
- **局部 Attention 计算与逆重排**：每张 GPU 即可在本地对所负责的注意力头独立计算完整序列的 Attention（无需再通信），计算完成后再通过一次 All-to-All 还原为按 Token 切分，送入后续 FC 层。
- **约束条件**：$\#\text{GPUs} = \#\text{Partitions of Sequences} = \#\text{Partitions of Heads}$（并行度受限于注意力头总数）。

### 8.3 方案二：Ring Attention——分块环形传递与计算通信重叠（Slides 94–96）

源自 *Ring Attention with Blockwise Transformers for Near-Infinite Context*（Liu et al., 2023）：

- 每张 GPU 始终固定持有自身负责的 Query 分块（GPU 1 持有 $Q_1$，GPU 2 持有 $Q_2$，GPU 3 持有 $Q_3$）。
- 各卡将自身持有的 $(K, V)$ 分块组成一个环形队列，在**执行当前块注意力计算的同时，异步沿环将 $(K, V)$ 发送给下一张 GPU（Sending keys & values while computing）**：
  - **第 1 步（Slide 94）**：GPU 1 计算 $(Q_1, KV_1)$，GPU 2 计算 $(Q_2, KV_2)$，GPU 3 计算 $(Q_3, KV_3)$；同时沿环发送本地 $KV$ 块。
  - **第 2 步（Slide 95）**：GPU 1 计算 $(Q_1, KV_2)$，GPU 2 计算 $(Q_2, KV_3)$，GPU 3 计算 $(Q_3, KV_1)$；同时继续传递 $KV$ 块。
  - **第 3 步（Slide 96）**：GPU 1 计算 $(Q_1, KV_3)$，GPU 2 计算 $(Q_2, KV_1)$，GPU 3 计算 $(Q_3, KV_2)$。
- 经过 $N$ 轮环传后，每张 GPU 都完成了本地 $Q_i$ 与全局所有 $KV$ 块的完整注意力计算，同时实现了通信延迟对计算的充分隐藏，并且不再受注意力头数量的限制。

---

## 九、课程总结与参考文献（Slides 97–103）

### 9.1 本讲核心要点回顾（Slides 97–102）

1. **四大并行范式对比（Slide 97）**：
   - **数据并行与序列并行**：切分数据（分别切分 Batch 维与 Token 维）。
   - **流水线并行**：按网络层（Layer）切分模型。
   - **张量并行**：按层内权重张量（Tensor）切分模型。

![Lecture 19 Slide 97：分布式训练四大并行范式全景总结——数据并行/序列并行切分数据、流水线并行按层切分模型、张量并行按张量切分模型。](/assets/images/lec19_s97.png)

2. **通信原语与高效集合通信（Slides 98–99）**：理解 Send/Recv、Scatter/Gather、Reduce/Broadcast、All-Reduce/All-Gather，以及去中心化的 **Ring All-Reduce**（峰值单卡带宽 $O(1)$）与 **Recursive Halving All-Reduce**（$\log_2 N$ 通信步数）。
3. **数据并行显存优化（Slide 100）**：**ZeRO-1 / ZeRO-2 / ZeRO-3（及 PyTorch FSDP）** 通过逐级分片优化器状态、梯度与模型权重，在 64 张 80 GB GPU 上将最大可训练模型规模从 5B 提升至 19B / 36B / 320B。
4. **模型并行工程实现（Slide 101）**：利用 GPipe 微批次机制降低流水线气泡、利用 Megatron-LM「先列后行」张量切分消除冗余通信，以及利用 Ulysses 与 Ring Attention 突破超长序列训练瓶颈。

### 9.2 参考文献（Slide 103）

1. Lin, J., Gan, C., & Han, S. (2019). *TSM: Temporal Shift Module for Efficient Video Understanding*. ICCV 2019.
2. Li, M., Andersen, D. G., Park, J. W., et al. (2014). *Scaling Distributed Machine Learning with the Parameter Server*. OSDI 2014.
3. Thakur, R., Rabenseifner, R., & Gropp, W. (2005). *Optimization of Collective Communication Operations in MPICH*. IJHPCA 2005.
4. Huang, Y., Cheng, Y., Bapna, A., et al. (2018). *GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism*. NeurIPS 2019.
5. Li, S., Liu, H., Bian, Z., et al. (2021). *Colossal-AI: A Unified Deep Learning System For Large-Scale Parallel Training*.
6. Shoeybi, M., Patwary, M., Puri, R., et al. (2019). *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*.
7. Rajbhandari, S., Rasley, J., Ruwase, O., & He, Y. (2019). *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*. SC 2020.
8. Jacobs, S. A., Tanaka, M., Zhang, C., et al. (2023). *DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models*.
9. Liu, H., Zaharia, M., & Abbeel, P. (2023). *Ring Attention with Blockwise Transformers for Near-Infinite Context*. ICLR 2024.
