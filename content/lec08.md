本讲是 MIT 6.5940（TinyML and Efficient AI Computing）神经架构搜索（Neural Architecture Search, NAS）专题的下篇（对应原版讲义 `Lec08-Neural-Architecture-Search-II.pdf`，共 108 页）。在前一讲介绍了基本原语、经典构建块、NAS 搜索空间与搜索策略的基础上，本讲系统阐述 **高效与硬件感知神经架构搜索（Efficient & Hardware-Aware NAS）** 的核心技术：包括准确率评估策略的演进、消除代理任务的 **ProxylessNAS**、一次训练适配全平台的 **Once-for-All（OFA）超网** 与渐进式收缩算法、面向大语言模型的后训练架构搜索 **Jet-Nemotron（PostNAS）**、免训练的 **零样本 NAS（Zero-Shot NAS）**、神经网络与硬件加速器联合搜索 **NAAS**，以及 OFA 范式在 NLP（HAT）、三维点云（SPVNAS）、生成对抗网络（Anycost GAN）、人体姿态估计（LitePose）、量子计算（QuantumNAS）和大语言模型（Flextron）等领域的广泛应用。

## 1. 效率与精度的权衡及课程脉络（Slides 1–4）

在高效人工智能计算中，模型设计始终面临 **精度（Accuracy）** 与 **效率（Efficiency）** 之间的核心权衡，后者具体体现为三个关键维度：**存储开销（Storage）**、**推理延迟（Latency）** 与 **能耗（Energy）**。

回顾上一讲与本讲的完整知识体系：

- **上一讲（Lecture 07）回顾**：
  - 基本算子原语（Primitive operations）与经典网络构建块（Classic building blocks）；
  - 神经架构搜索（NAS）导论：什么是 NAS、搜索空间（Search space）及其设计方法、搜索策略（Search strategy）。
- **本讲（Lecture 08）核心内容**：
  1. **高效与硬件感知 NAS**：准确率评估策略（Accuracy estimation strategy）、硬件感知 NAS（ProxylessNAS、MnasNet、Once-for-All、Jet-Nemotron）；
  2. **零样本 NAS（Zero-Shot NAS）**：ZenNAS、GradSign；
  3. **神经-硬件架构联合搜索（Neural-Hardware Architecture Co-Search）**：NAAS；
  4. **NAS 多领域应用**：NLP（HAT）、点云（SPVNAS）、GAN（Anycost GAN）、姿态估计（LitePose）、移动端视觉、量子 AI（QuantumNAS）与大语言模型（Flextron）。

---

## 2. NAS 框架与准确率评估策略（Slides 5–13）

根据综述 *Neural Architecture Search: A Survey* [Elskan et al., JMLR 2019]，完整的 NAS 框架由三大核心组件构成：

1. **搜索空间（Search Space）**：定义候选神经网络架构的集合，分为单元级（Cell-level）和网络级（Network-level）；
2. **搜索策略（Search Strategy）**：定义如何探索搜索空间，包括网格搜索（Grid search）、随机搜索（Random search）、强化学习（Reinforcement learning）、梯度下降（Gradient descent）与进化搜索（Evolutionary search）；
3. **准确率评估策略（Accuracy Estimation Strategy）**：定义如何估计或预测搜索空间中某个候选架构的准确率，主要分为三类：**从头训练（Train from scratch）**、**权重继承（Inherit weight）** 与 **超网络（Hypernetwork）**。

### 2.1 从头训练（Train from Scratch，Slides 6–8）

早期的经典工作 *Neural Architecture Search with Reinforcement Learning* [Zoph et al., ICLR 2017] 采用最直接的评估方式：

- 将每个采样出的候选模型在训练集上从头训练至收敛；
- 在验证集上评估训练后的模型以获得准确率奖励 $R$。

**核心缺陷**：训练代价极其高昂。仅在小型数据集 **CIFAR-10** 上训练并评估 **12,800 个模型架构**，就需要消耗 **22,400 GPU 小时**。当迁移到 **ImageNet、COCO** 等大规模数据集时，这种逐一从头训练的范式在计算上完全不可行。

### 2.2 权重继承（Inherit Weight，Slides 9–11）

为了避免每次都从头训练，可以让子模型直接 **从父模型继承权重**，从而大幅降低训练成本：

- **Net2Net**（*Net2Net: Accelerating Learning via Knowledge Transfer* [Chen et al., ICLR 2016]）：提出了保持函数等价性的网络扩展变换操作，包括 **Net2Wider**（拓宽通道，通过复制权重并归一化保持输出不变）和 **Net2Deeper**（加深网络，通过插入恒等映射层保持输出不变）。
- **EAS**（*Efficient Architecture Search by Network Transformation* [Cai et al., AAAI 2018]）：不再由控制器直接生成完整的网络架构，而是生成 **网络变换动作（Action: Make it wider / deeper）** 来逐步更新现有父模型的架构。由于变换保留了已学知识，新架构仅需极少微调即可收敛。

### 2.3 超网络（Hypernetwork，Slides 12–13）

*SMASH: One-Shot Model Architecture Search through HyperNetworks* [Brock et al., ICLR 2018] 提出使用辅助超网络直接生成候选架构的权重：

- 在每个训练步，从搜索空间中随机采样一个候选网络架构；
- 将架构编码输入超网络（从初始节点嵌入 Initial Node Embedding 经过变换得到最终节点嵌入 Final Node Embedding，进而输出 Generated Weight），动态生成该架构对应的网络权重；
- 通过反向传播与梯度下降，直接更新超网络自身的参数。训练完成后，即可用超网络快速评估任意候选架构的相对排序。

---

## 3. 硬件感知 NAS 与 ProxylessNAS（Slides 14–35）

### 3.1 从通用模型走向硬件专用模型（Slide 15）

用一个 **通用模型（General-purpose model）** 去部署所有硬件平台往往是低效的。不同计算平台的算力、缓存层次、内存带宽和并行度截然不同，因此需要针对目标硬件定制 **专用模型（Specialized models）**：例如分别针对 **GPU、CPU、移动端（Mobile）** 以及 **树莓派（Raspberry Pi）** 定制专属架构，才能实现真正的端侧高效推理。

### 3.2 消除代理任务：ProxylessNAS（Slides 16–19）

以往的 NAS 方法计算和显存开销过大：
- **NASNet**：即便仅在 CIFAR 上搜索，也需消耗 **48,000 GPU 小时**（约相当于单卡连续运行 **5 年**）；
- **DARTS**：如果直接在 ImageNet 上进行可微搜索，将占用约 **100 GB GPU 显存**。

因此，早期工作被迫依赖 **代理任务（Proxy Tasks）**，再将搜到的架构迁移到目标任务与目标硬件上：
- 在小数据集 **CIFAR-10** 上搜索而非 ImageNet；
- 使用较小的架构搜索空间（例如更浅的深度）；
- 训练更少的轮数（Fewer epochs）；
- 使用 **FLOPs 和参数量** 代替真实硬件延迟。

然而，**代理任务上的最优架构迁移到目标任务和目标硬件上往往是次优的（Sub-optimal）**。

*ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware* [Cai et al., ICLR 2019] 实现了直接在目标任务与目标硬件上搜索（**ImageNet + 大搜索空间 + 完整训练 + 实测延迟 Profiled Latency**），其核心流程分为三步：

1. **构建过参数化超网（Over-parameterized Network）**：将每一层所有 $N$ 条候选算子路径并行放入同一个超网中；
2. **单次训练化简 NAS**：将架构搜索简化为该过参数化超网的单次联合训练过程；
3. **路径级二值化与剪枝（Path-level Binarization）**：将架构参数二值化，在每次前向传播时 **仅允许一条候选路径的激活保持活跃（Active）**，训练结束后依据架构参数剪除冗余路径。由此，训练时的显存占用从 $O(N)$ 骤降至 **$O(1)$**，使其能够直接在 ImageNet 大图上完成搜索。

### 3.3 MACs 不等于真实硬件效率（Slides 20–22）

大量硬件实测表明，理论计算量（MACs / FLOPs）与实际延迟之间存在严重错配（*ProxylessNAS*, ICLR 2019; *HAT*, ACL 2020）：

1. **相同硬件，不同缩放维度（NVIDIA GPU，Slide 21）**：在 FLOPs 同为 120M–360M 的区间内，分别进行 **隐藏层维度缩放（Hidden Dimension Scaling）** 与 **层数缩放（Layer Number Scaling）**。结果显示两者在相同 FLOPs 下延迟差异巨大——增加层数（串行依赖）会使 GPU 延迟线性飙升至近 300 ms，而增大隐藏层维度（高并行度）在 GPU 上几乎不增加延迟。
2. **相同缩放维度，不同硬件平台（Slide 22）**：同样在 120M–360M FLOPs 下扩展 Transformer 的隐藏层维度（Hidden Dim Scaling）：
   - 在 **树莓派 ARM CPU** 上，延迟从约 900 ms 显著攀升至近 1,800 ms，**受隐藏维度影响极大**；
   - 在 **NVIDIA GPU** 上，由于拥有海量并行计算核心，延迟曲线近乎水平，**基本不受隐藏维度增长的影响**。

### 3.4 将硬件反馈融入 NAS（Slides 23–32）

要搜索真正高效的硬件专用模型，必须将真实延迟引入 NAS 闭环：

1. **端侧直接实测延迟（MnasNet [Tan et al., CVPR 2019]，Slides 23–24）**：每次 NAS 采样出候选架构后，直接下发到真实手机设备上运行并测量延迟（Measured Latency）。
   - **缺点**：单设备测量 **速度慢（Slow）**；若要并发提速，则需要搭建庞大的真机集群（Phone Farm），**硬件与维护成本极高（Expensive）**。
2. **延迟预测模型（ProxylessNAS [Cai et al., ICLR 2019]，Slide 25）**：预先采集一次延迟数据集 `[Arch, Latency]`，训练轻量级 **延迟预测模型（Latency Model）**，在 NAS 循环中直接输入架构并输出 **预测延迟（Predicted Latency）**——**速度快且成本极低**。

延迟预测具体包含两种工程方案：

- **逐层延迟剖析：延迟查找表（Latency Lookup Table, LUT，Slides 26–29）**：采集逐算子延迟 `[Arch, (Op1 Lat, Op2 Lat, ...)]`，构建查找表 `{Op1: latency, Op2: latency, ...}`。评估候选架构时，只需查表累加各层算子延迟即可，且可将期望延迟写成关于架构概率的可微函数直接用于梯度反传。
- **整网延迟剖析：神经网络延迟预测器（Latency Prediction Model，Slides 30–32）**：针对存在跨层融合或非可加特性的复杂网络（如 Transformer），以 `[Arch, Latency]` 为训练数据，将 **卷积核尺寸（Kernel Size）、宽度（Width）、分辨率（Resolution）** 或 **SubTransformer 架构编码** 输入神经网络预测器（*ProxylessNAS*; *HAT*, ACL 2020），直接回归整网延迟 $\text{Predicted Latency} = f(\text{Architecture})$。Slide 32 在树莓派 ARM CPU（2–10 s 量级）上的实测对比表明，预测延迟与真实延迟高度吻合，紧密分布在 $y = x$ 对角线附近。

### 3.5 不同硬件的专用化收益（Slides 33–35）

通过 ProxylessNAS 分别针对移动端、CPU 与 GPU 进行硬件感知搜索：
- 专用化移动端模型比非专用化对照模型 **快 $1.83\times$**；
- 在 GPU 上的加速收益甚至 **更为显著**。
- Slide 35 展示了分别搜索 Mobile、CPU 与 GPU 高效模型的演化历程，不同平台最终收敛到了截然不同的网络拓扑（例如 GPU 倾向浅而宽、大卷积核以榨干并行吞吐，而移动端/CPU 倾向更均衡的深度与小峰值访存）。

---

## 4. Once-for-All（OFA）超网与渐进式收缩（Slides 36–73）

### 4.1 跨平台部署的设计效率瓶颈（Slides 36–39）

现实世界中存在极其多样化的计算平台与算力预算：从 **GPU、TPU、DSP、专用加速器（Accelerator）**，跨越六个数量级的算力场景——**云端 AI（Cloud AI，$10^{12}$ FLOPs）**、**移动 AI（Mobile AI，$10^{9}$ FLOPs）** 到 **微型 AI（Tiny AI，$10^{6}$ FLOPs）**。

传统的硬件感知 NAS（如 MnasNet）面临灾难性的 **嵌套设计成本**：

```python
For many devices:
    For search episodes:
        For training iterations:
            forward-backward()          # 搜索阶段：极度昂贵
        If good_model: break
    For post-search training iterations:
        forward-backward()              # 搜索后重训：同样昂贵
```

当目标设备或部署场景数量增加时，总设计成本呈线性爆炸：从单平台的 **40K GPU 小时**，增长到 **160K GPU 小时**，乃至面向海量终端时的 **1,600K GPU 小时**。

### 4.2 Once-for-All（OFA）核心范式：一次训练，适配万物（Slides 40–46）

*Once-for-All: Train One Network and Specialize it for Efficient Deployment* [Cai et al., ICLR 2020] 提出了一个根本性问题：**能否不再为每个平台从头训练网络，而是同时训练海量模型，将“训练”与“搜索”彻底解耦？**

- **传统 NAS 流程（昂贵）**：训练一个候选网络（耗时约 1 天）$\to$ 获取精度与延迟 $\to$ 重复 1,000 次，择优保留。
- **OFA 流程（高效）**：
  1. **一次性训练一个稀疏激活的 OFA 超网（Once-for-All Network）**：超网中包含高达 **$10^{19}$ 个子网络（Child networks）**，所有子网络与超网 **共享权重（Weight sharing）** 并进行联合训练，从而摊销（Amortize）训练成本；
  2. **秒级子网采样评估**：直接从超网中切出子网络（无需重新训练），几秒内获取其精度与延迟（例如 $t=10\text{ ms}, a=80\%$；$t=8\text{ ms}, a=81\%$；$t=12\text{ ms}, a=78\%$）；
  3. **重复采样择优**：依据目标硬件的延迟/精度反馈快速锁定最优专用子网，**零重训直接部署**。

![Lecture 8 Slide 42：Once-for-All 超网“一次训练，多端特化”示意图——同一套共享权重的超网可直接切分出稀疏激活的专用子网络，分别部署至 NVIDIA H100、RTX 4090 与 Jetson Orin 等不同算力平台。](/assets/images/lec08_s42.png)

OFA 支持跨越各类异构硬件与动态运行场景的弹性特化（Slides 42–45）：
- **GPU 算力梯队**：NVIDIA **H100**、**RTX 4090**、边缘计算模块 **Jetson Orin**；
- **微控制器（MCU）梯队**：Cortex-M7 **STM32H743**（512 KB SRAM / 2 MB Flash）、Cortex-M7 **STM32F746**（320 KB / 1 MB）、Cortex-M4 **STM32F412**（256 KB / 1 MB）；
- **智能手机梯队**：**Samsung S20、S21、S22**；
- **同设备动态功耗状态**：**满电模式（Full battery）**、**低电量模式（Low battery）** 与 **省电模式（Battery-saving mode）** 实时切换不同规模子网。

### 4.3 渐进式收缩算法（Progressive Shrinking，Slides 47–71）

同时联合训练 $10^{19}$ 个共享权重的子网络极易导致不同规模子网之间严重的梯度干扰与精度崩塌。OFA 提出 **渐进式收缩（Progressive Shrinking, PS）** 训练策略，先训练最大尺寸的完整网络（Full Network），再按照 **分辨率 $\to$ 卷积核尺寸 $\to$ 深度 $\to$ 宽度** 的顺序，由粗到细、逐维解锁弹性空间（从 Full 逐步过渡到 Partial）：

1. **第一阶段：弹性分辨率（Elastic Resolution，Slides 48–53）**
   - 保持卷积核尺寸、深度、宽度均为 Full；
   - 在每个训练 Batch 中 **随机采样输入图像分辨率**（同时兼容 Full 与 Partial 分辨率），使网络适应多尺度输入。
2. **第二阶段：弹性卷积核尺寸（Elastic Kernel Size，Slides 54–59）**
   - 保持深度与宽度为 Full，分辨率保持弹性；
   - 从完整卷积核尺寸 **$7\times 7$** 开始收缩；较小卷积核共享大卷积核的 **中心子核权重**，但为了消除不同尺寸卷积核对中心权重语义角色的冲突，引入了可学习的 **线性变换矩阵（Transformation Matrix）**：
     - $7\times 7$ 中心 $5\times 5$ 区域经过 **$25\times 25$ 变换矩阵** 映射得到 $5\times 5$ 卷积核；
     - $5\times 5$ 中心 $3\times 3$ 区域经过 **$9\times 9$ 变换矩阵** 映射得到 $3\times 3$ 卷积核。
3. **第三阶段：弹性深度（Elastic Depth，Slides 60–65）**
   - 保持宽度为 Full，分辨率与卷积核保持弹性；
   - 每个网络阶段（Unit $i$）先以完整深度训练，随后 **逐步允许跳过该单元靠后的层（Later layers）**（从完整层数逐步支持输出 $O_1, O_2, O_3$ 截断），始终保留靠前的核心特征提取层，从而平滑收缩深度。
4. **第四阶段：弹性宽度（Elastic Width，Slides 66–71）**
   - 先以完整宽度（Full width）训练；
   - 计算每个通道的 **通道重要性（Channel Importance）**（例如示意图中第一轮的 `0.02, 0.15, 0.85, 0.63`），执行 **通道排序与权重重组（Channel Sorting & Reorg.）**，将最重要的通道排列到索引最前端；
   - 收缩宽度时按前缀截取（保留最重要的通道，支持 $O_1, O_2, O_3$ 多档宽度），并在进入更窄宽度阶段前再次评估通道重要性（如第二轮的 `0.82, 0.11, 0.46`）并重排，确保任意子网宽度下都能保留最具表达力的通道。

![Lecture 8 Slide 67：Once-for-All 渐进式收缩总流程与弹性宽度阶段——上方展示由弹性分辨率、弹性卷积核尺寸、弹性深度到弹性宽度的逐级解锁（Full 到 Partial）；下方展示弹性宽度训练中基于通道重要性（0.02/0.15/0.85/0.63 与 0.82/0.11/0.46）进行通道排序与重组（reorg.），从而在多档宽度截断（O1/O2/O3）中始终保留最关键通道。](/assets/images/lec08_s67.png)

![Lecture 8 Slide 70：Once-for-All 渐进式收缩完全解锁状态——四个弹性维度（Elastic Resolution、Elastic Kernel Size、Elastic Depth、Elastic Width）全部完成从 Full 到 Partial 的渐进收缩，最终形成支持多维任意组合的高精度共享权重超网。](/assets/images/lec08_s70.png)

### 4.4 Roofline 分析与跨硬件实测表现（Slides 72–73）

**Roofline 性能分析（Slide 72）**：
- 核心硬件信条：**计算很便宜，访存很昂贵（Computation is cheap; memory is expensive）**。
- OFA 硬件感知搜出的模型具有更高的 **算术强度（Arithmetic Intensity, Ops/Byte）** $\implies$ 访存瓶颈更轻（Less memory-bounded）$\implies$ **无需修改任何硬件 RTL 电路设计**，即可显著提升硬件利用率与实际吞吐！
- 在 **Xilinx ZU3EG FPGA** 上的实测吞吐对比：
  - MobileNet-v2：**44 GOPS/s**；
  - MnasNet：**48 GOPS/s**；
  - **OFA（Ours）：76 GOPS/s**（吞吐较 MobileNet-v2 提升 $1.73\times$）。

**六大异构硬件平台 ImageNet Top-1 精度 vs 延迟对比（Slide 73）**：
OFA 在所有六类平台上全面帕累托超越 MobileNetV2 与 MobileNetV3：

| 硬件平台 | 推理配置 | 延迟区间（ms） | OFA ImageNet Top-1（%） | 对比基线（MobileNetV3 / V2，%） |
| :--- | :--- | :--- | :--- | :--- |
| **Samsung S7 Edge** | Mobile CPU | 25 – 100 | 70.5 – **76.3** | MobileNetV3: 67.4 – 75.2 |
| **Google Pixel 2** | Mobile CPU | 23 – 68 | 71.5 – **75.8** | MobileNetV3: 67.4 – 75.2 |
| **LG G8** | Mobile CPU | 7 – 25 | 71.1 – **76.4** | MobileNetV3: 67.4 – 75.2 |
| **NVIDIA GTX 1080Ti** | Batch Size = 64 | 10 – 30 | 72.6 – **76.4** | MobileNetV2: 60.3 – 72.0 |
| **Intel Xeon CPU** | Batch Size = 1 | 9 – 19 | 71.1 – **75.7** | MobileNetV2: 60.3 – 72.0 |
| **Xilinx ZU3EG FPGA** | Batch Size = 1（量化） | 3.0 – 8.0 | 67.0 – **73.7** | MobileNetV2: 59.1 – 71.5 |

---

## 5. 面向大语言模型的后训练架构搜索：Jet-Nemotron（Slides 74–77）

随着大语言模型（LLM）进入长上下文时代，从头预训练进行 NAS 的成本已完全不可承受。*Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search* [Gu et al., NeurIPS 2025] 提出了 **PostNAS**——直接在 **预训练好的 LLM 之上** 进行神经架构搜索，构建以线性注意力为主、辅以极少数全注意力层的混合（Hybrid）LLM。

### 5.1 动机：注意力的精度与效率悖论（Slides 74–75）

![Lecture 8 Slide 75：Jet-Nemotron 的核心动机——全注意力模型（如 Qwen3-1.7B-Base）精度高（37.8 MMLU-Pro）但 KV Cache 随上下文线性膨胀（7,168 MB）且吞吐极慢（61 tokens/s）；纯线性注意力模型（如 Mamba2-2.7B）状态固定（80 MB）、吞吐极快（2,507 tokens/s）但推理精度严重不足（8.6 MMLU-Pro）。目标是在不从头预训练的前提下，同时兼得全注意力的精度与线性注意力的效率。](/assets/images/lec08_s75.png)

- **全注意力（Full Attention，以 Qwen3-1.7B-Base 为例）**：KV Cache 随上下文长度线性增长；在 64K 上下文下，精度高（**37.8 MMLU-Pro**），但速度慢（**61 tokens/s**）、显存开销巨大（**7,168 MB KV Cache**）。
- **线性注意力（Linear Attention，以 Mamba2-2.7B 为例）**：在任意上下文长度下仅维持固定大小的状态（Fixed-size state）；速度极快（**2,507 tokens/s**）、缓存极小（**80 MB**），但复杂推理精度极低（**8.6 MMLU-Pro**）。
- **Jet-Nemotron 的目标**：无需从头预训练，实现 **全注意力的精度 + 线性注意力的效率**。

### 5.2 方法：PostNAS 四步架构演进（Slide 76）

以预训练模型 **Qwen2.5-1.5B** 为起点，PostNAS 的核心思想是 **冻结全部 MLP 层权重，专门搜索并替换注意力模块**（产出 Jet-Nemotron-2B，在 28 层中仅在第 15、20、21、22 等极少数位置保留全注意力或滑动窗口注意力，其余全部替换为高效线性注意力 **JetBlock**）：

1. **全注意力层定位（Full-Attention Placement）**：构建注意力超网并结合束搜索（Beam Search），发现整个模型仅需 **2–3 层** 保留全注意力即可维持核心长程检索与推理能力；
2. **线性注意力基座筛选（Linear Attention Selection）**：系统评测现有线性注意力模块，筛选出精度最高的 **Gated DeltaNet** 作为基础块；
3. **设计全新注意力块（JetBlock）**：将线性注意力与 **输入条件动态卷积（Input-conditioned Dynamic Convolution）** 结合，弥补静态短卷积的表达力短板；
4. **硬件感知搜索（Hardware-Aware Search）**：洞察到长上下文解码速度主要由 **KV Cache 大小** 决定——固定 KV Cache 总预算，在此约束下搜索最优的注意力头维度（Head Sizes）以最大化模型精度。

### 5.3 基准性能表现（Slide 77）

在 **NVIDIA H100 GPU、64K 上下文长度** 下的全面对比结果如下：

| 模型 | KV Cache（MB） | 生成吞吐（tokens/s） | MMLU（%） | MMLU-Pro（%） | BBH（%） |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | 1,792 | 241 | 59.5 | 28.9 | 44.1 |
| Qwen3-1.7B-Base | 7,168 | 61 | 60.3 | 37.8 | 54.2 |
| Llama3.2-3B | 7,168 | 60 | 54.9 | 25.0 | 47.1 |
| Gemma3n-E2B | 768 | 701 | 53.9 | 24.3 | 45.1 |
| Mamba2-2.7B | 80 | 2,507 | 25.1 | 8.6 | 25.7 |
| RWKV7-1.5B | 24 | 3,050 | 41.0 | 13.4 | 15.9 |
| **Jet-Nemotron-2B** | **154** | **2,885** | **60.8** | **39.0** | **58.3** |
| **Jet-Nemotron-4B** | **258** | **1,271** | **65.2** | **44.2** | **65.0** |

核心里程碑指标：
- 在 **64K 上下文** 下，Jet-Nemotron-2B 的生成速度比 Qwen3-1.7B-Base **快 $47\times$**，同时在 MMLU、MMLU-Pro 和 BBH 上全面超越基线；
- 在 **256K 上下文** 下，实现 **$53.6\times$ 的解码（Decoding）加速** 与 **$6.1\times$ 的预填充（Prefilling）加速**。

---

## 6. 零样本神经架构搜索：Zero-Shot NAS（Slides 78–81）

传统 NAS 甚至超网 NAS 依然需要大量 GPU 训练时间来估计候选架构的准确率。**零样本 NAS（Zero-Shot NAS）** 的核心目标是：**完全不进行模型训练，仅通过对随机初始化网络的数学特性分析，在毫秒级内直接预测其最终精度排序**（Slide 79）。本讲重点介绍两种代表性方法：**ZenNAS** 与 **GradSign**。

### 6.1 ZenNAS（Slide 80）

*Zen-NAS: A Zero-Shot NAS for High-Performance Image Recognition* [Lin et al., ICCV 2021] 通过度量网络表达能力（对输入微小扰动的灵敏度与特征缩放尺度）计算 **Zen-Score**：

1. 初始化随机输入张量 $x \sim \mathcal{N}(0, 1)$；
2. 对输入施加微小扰动，得到 $x' = x + \epsilon$；
3. 将候选神经网络 $f$ 的全部权重初始化为标准正态分布 $\mathcal{N}(0, 1)$；
4. 计算输出差分的对数（一个优秀的模型应对输入微扰保持高度灵敏与丰富表达）：
   $$z_1 = \log \| f(x') - f(x) \|$$
5. 结合 **批归一化（Batch Normalization, BN）方差项**：考虑第 $i$ 层的 BN 归一化 $x_i = (x_i - \mu_i) / \sigma_i$，计算该层各输出通道方差的均方根（或均方值）$\bar{\sigma}_i = \sqrt{\frac{1}{c_{\text{out}}} \sum_{j=1}^{c_{\text{out}}} \sigma_{i,j}^2}$，累加所有层的对数标准差：
   $$z_2 = \sum_i \log \bar{\sigma}_i$$
   最终得到该架构的零样本得分 **Zen-Score**：
   $$z = z_1 + z_2$$

### 6.2 GradSign（Slide 81）

*GradSign: Model Performance Inference with Theoretical Insights* [Zhang and Jia, ICLR 2022] 从优化景观（Optimization Landscape）的理论视角出发：

- **核心直觉**：性能更优的架构具有 **更稠密的样本级局部最优解（Denser sample-wise local minima）**——即不同样本 $(x_1, y_1)$ 与 $(x_2, y_2)$ 对应的局部极小点 $\theta_1^*$ 与 $\theta_2^*$ 之间的距离 $|\theta_1^* - \theta_2^*|$ 更小，从而对应更优的整体经验风险 $J(\theta^*)$。在这种情况下，从随机初始化点 $\theta_0$ 出发时，不同样本在该点处的 **梯度符号一致的概率更高**。
- **Algorithm 1（GradSign 算法）**：
  给定样本集 $S = \{(x_i, y_i)\}_{i=1}^{n}$，随机选取初始化参数 $\theta_0$，初始化符号矩阵 $g \in \{-1, 0, +1\}^{n \times m}$（其中 $i \in [1, n]$ 索引样本，$k \in [1, m]$ 索引参数/层维度）：
  1. 对每个样本 $i = 1, \dots, n$ 与每个维度 $k = 1, \dots, m$，计算梯度符号：
     $$g[i, k] = \operatorname{sign}\!\left( \left[\nabla_\theta \ell(f_\theta(x_i), y_i)\big|_{\theta_0}\right]_k \right)$$
  2. 聚合得到 GradSign 分数 $\tau_f$：
     $$\tau_f = \sum_{k=1}^{m} \left| \sum_{i=1}^{n} g[i, k] \right|$$
- **上界性质**：对于任意维度 $k$，均有 $\left|\sum_{i=1}^{n} g[i, k]\right| \le n$，等号成立 **当且仅当所有 $n$ 个样本在该维度上的梯度具有完全相同的符号**。$\tau_f$ 越大，说明各样本优化方向越一致，架构越易优化、最终泛化精度越高。

---

## 7. 神经-硬件架构联合搜索：NAAS（Slides 82–96）

仅优化神经网络去迁就固定硬件，或仅设计通用加速器（如 TPU [Jouppi et al., ISCA 2017]）去运行固定网络，都只探索了软硬协同空间的局部。*NAAS: Neural Accelerator Architecture Search* [Lin et al., DAC 2021] 指出：**神经网络架构与硬件加速器架构的协同设计同等重要**，在一个统一优化闭环中联合搜索加速器、编译器映射与神经网络，才能得到高度匹配的极效方案。

### 7.1 三位一体的联合设计空间（Slides 84–87）

NAAS 将设计空间划分为相互耦合的三大层次：

| 设计层次 | 核心搜索维度 | 类别划分 |
| :--- | :--- | :--- |
| **硬件加速器（Accelerator）** | Local Buffer Size、Global Buffer Size、#PEs（处理单元数）；Compute Array Size（计算阵列尺寸）、PE Connectivity（PE 互连结构） | 架构尺寸（Architectural Sizing）+ 互连参数（Connectivity Parameters） |
| **编译器映射（Compiler / Mapping）** | Loop Orders（循环次序）、Loop Tiling Size（循环分块大小）、Dataflow（数据流模式） | 时间映射（Temporal Mapping） |
| **神经网络（Neural Network）** | #Layers、#Channels、Kernel Size、Bypass、（输入/权重）量化精度（Quantization Precision） | 算法架构空间 |

**卷积循环嵌套表示（Slide 87）**：卷积张量维度记号为 Batch $N$、输出通道 $K$、输入通道 $C$、输入/输出行 $Y (Y')$、输入/输出列 $X (X')$、卷积核行 $R$、卷积核列 $S$。整个卷积执行被清晰拆分为 **时间映射（Loop Tiling & Loop Order）** 与 **空间并行（Hardware Parallelism）** 两部分：

```python
# Outer Loops: Temporal Mapping (Loop Order & Loop Tiling)
For _R in range(R / R):
  For _S in range(S / S):
    For _C in range(C / T_C):
      For _Y' in range(Y' / T_Y'):
        For _X' in range(X' / T_X'):
          For r in range(R):
            For s in range(S):
              For _k in range(K / 16):
                For _y' in range(T_Y'):
                  For _x' in range(T_X'):
                    For _c in range(T_C / 16):
                      # Inner Loops: Spatial Parallelism (HW PE Array)
                      Parallel-For _m in range(16):
                        Parallel-For _n in range(16):
                          c = _C * T_C + _c * 16 + _m   # 注：原讲义示意下标，对应输入通道并行分块
                          k = _k * 16 + _n              # 对应输出通道并行分块
                          y' = _Y' * T_Y' + _y'
                          x' = _X' * T_X' + _x'
                          y = y' + r - R
                          x = x' + s - S
                          psum[b, k, y', x'] += acts[b, c, y, x] * wgts[k, c, r, s]
```

### 7.2 非数值参数编码：基于重要性的编码（Slides 88–93）

在硬件编码向量 `[L2, L1, #PE, BW, #Dim, Dim Sizes, Parallel Dims]` 与映射编码向量 `[Loop Orders, Tiling Sizes]` 中，**Parallel Dims（并行维度选择）** 和 **Loop Orders（循环排列顺序）** 属于离散的 **非数值参数（Non-Numerical Parameters）**。

- **索引编码（Index-based Encoding）的缺陷（Slide 88）**：如果简单将排列枚举编号（如 `CRXKYS -> 0`，`CXYRSK -> 1`），索引值的加减（$+1 / -1$）不携带任何物理语义或连续性，导致进化/黑盒优化器难以搜索。
- **基于重要性的编码（Importance-based Encoding，Slides 89–93）**：
  1. **Step 1**：在编码向量中固定各卷积维度的位置 `[K, C, Y', X', R, S]`；
  2. **Step 2**：让优化器直接为每个维度分配连续/离散的 **数值重要性（Importance）**。例如 Parallel Dims 分配为 `[4, 6, 2, 2, 3, 1]`，Loop Order 分配为 `[3, 5, 2, 4, 5, 1]`；
  3. **Step 3**：按重要性值 **降序排列** 各维度：
     - **Parallel Dims 排序结果**：`C(6), K(4), R(3), X'(2), Y'(2), S(1)` $\to$ 若阵列维度数 `#Dim = 2`，则选取前 2 个维度 `C` 和 `K` 作为硬件空间并行维度（对应阵列尺寸 `Size[0]=16, Size[1]=16`）；
     - **Loop Order 排序结果**：`C(5), R(5), X'(4), K(3), Y'(2), S(1)` $\to$ 依次映射为从 **最外层（Outermost）到最内层（Innermost）** 的循环次序！
  4. **解码生成最终循环嵌套（Slide 93）**（结合 Tiling Sizes `Y'=7, X'=7, R=3, S=3`）：

```python
Parallel-For c in range(16):
  For r in range(3):
    For x' in range(7):
      Parallel-For k in range(16):
        For y' in range(7):
          For s in range(3):
            ...
```

### 7.3 联合进化优化框架与性能突破（Slides 94–96）

NAAS 将 **硬件加速器搜索、编译器映射搜索（使用 MAESTRO 硬件性能模型评估能耗延迟积 EDP）与 OFA 神经架构搜索** 集成在三层嵌套进化优化闭环中（Slide 94）：

```python
For epoch_naas in range(max_naas_epochs):
  accelerators = NAAS_generate_hardware()
  For hw in accelerators:
    For epoch_ofa in range(max_ofa_epochs):
      networks = OFA_generate_networks(accuracy)
      For nn in networks:
        map = NAAS_optimize_mappings(hw, nn)
        edp = NAAS_get_edp(hw, nn, map)       # 基于 MAESTRO 评估 EDP
        OFA_update_optimizer(nn, edp)
        best_nn, best_map, best_edp = OFA_update_best(nn, map, edp)
    NAAS_update_optimizer(hw, best_nn, best_map, best_edp)
```

**核心实验结果**：

1. **超越架构尺寸搜索的价值（Slide 95）**：相比仅搜索缓存与 PE 数量（Architectural Sizing Only），NAAS 同时联合搜索互连参数与数据流映射策略带来了成倍的 **EDP 缩减（EDP Reduction）**：

| 硬件资源预算 | 测试模型 | 仅搜索架构尺寸（EDP 缩减） | NAAS 联合搜索（EDP 缩减） |
| :--- | :--- | ---: | ---: |
| **EdgeTPU 资源预算** | VGG | $2.1\times$ | **$6.0\times$** |
| **EdgeTPU 资源预算** | MobileNet-V2 | $1.7\times$ | **$7.4\times$** |
| **NVDLA1024 资源预算** | VGG | $1.3\times$ | **$2.3\times$** |
| **NVDLA1024 资源预算** | MobileNet-V2 | $1.2\times$ | **$2.1\times$** |

2. **超越人类专家设计（Slide 96）**：相比人类手工设计的基线架构，单做硬件架构搜索即可大幅降低归一化 EDP，而 **硬件架构搜索 + Once-for-All NAS 联合优化** 实现了 **$4.4\times$ 的 EDP 缩减** 与 **$+2.7\%$ 的 Top-1 精度提升**！
   - NAAS 自动发现了一套极具反直觉特征的专用加速器微架构：**$18 \times 10$ PE 阵列**、**$K$-$X'$ 数据流**（同时并行化输出通道 $K$ 与输出空间维度 $X'$，与人类常规设计截然不同）、**496 B L1 局部缓存**、**107 KB L2 全局缓存**，通过片上网络（NoC）广播特征图与权重并在 PE 本地累加至输出缓存。

---

## 8. NAS 与 Once-for-All 的跨领域应用（Slides 97–104）

OFA“一次训练、多端特化”的范式不仅统治了图像分类，更迅速拓展至自然语言处理、三维感知、图像生成、边缘视觉、量子计算与现代大语言模型：

### 8.1 自然语言处理：HAT（Slide 98）

*HAT: Hardware-Aware Transformers for Efficient Natural Language Processing* [Wang et al., ACL 2020] 将 Once-for-All 范式引入 Transformer（构建 Once-for-All SuperTransformer），在 **WMT'14 En-Fr** 机器翻译任务、**树莓派（Raspberry Pi）** 端侧部署上对比 Google 的 Evolved Transformer：
- **推理延迟**：从 `20.9 s` 降至 **`7.8 s`**（**$2.7\times$ 加速**）；
- **模型体积**：从 `175 MB` 降至 **`48 MB`**（**$3.7\times$ 压缩**）；
- **计算量**：**$3.2\times$ 更少 FLOPs**；
- **搜索成本**：降低 **$10,148\times$**；
- **翻译精度**：BLEU 分数反超 **+0.1**。

### 8.2 三维点云理解：SPVNAS（Slide 99）

*Searching Efficient 3D Architectures with Sparse Point-Voxel Convolution* [Tang et al., ECCV 2020] 将 OFA 拓展至自动驾驶激光雷达 3D 点云分割：
- **超网训练（Super Network Training）**：设计支持 **细粒度通道数（Fine-Grained Channel）+ 弹性深度（Elastic Depth，Stage I 深度 3、Stage II 深度 2/3、Stage III 深度 1/2/3）** 的稀疏点-体素卷积超网，多卡均匀采样与权重共享；
- **进化架构搜索（Evolutionary Architecture Search）**：结合延迟预测器（Latency Predictor），通过交叉（Crossover）与变异（Mutate）按目标延迟（如 8 ms 或 12 ms）高效筛选子网；
- **实测性能**：相较经典 3D 稀疏卷积网络 MinkowskiNet 的 **3.4 FPS**，SPVNAS 达到 **9.1 FPS**（提速近 $2.7\times$）。

### 8.3 交互式图像生成与编辑：Anycost GAN（Slide 100）

*Anycost GANs for Interactive Image Synthesis and Editing* [Lin et al., CVPR 2021] 解决了传统 GAN 计算繁重、难以在移动端（如 iPad）流畅进行交互式修图的问题：
- 通过一次训练构建 Anycost OFA 生成器，推理时可根据交互阶段动态切换子网：
  - **交互草图阶段（Fast Prototyping）**：启用 **小规模子网（Small sub-net）**，以极低算力开销实现实时滑块拖拽预览；
  - **最终渲染阶段（High-Quality Finalization）**：一键切换至 **完整大规模子网（Large sub-net）**，生成与预览视觉高度一致的高保真最终图像。

### 8.4 移动端视觉与人体姿态估计：LitePose 与端侧部署（Slides 101–102）

- **LitePose**（*Lite Pose: Efficient Architecture Design for 2D Human Pose Estimation* [Wang et al., CVPR 2022]，Slide 101）：利用硬件感知 NAS 自动化设计极轻量 2D 人体姿态估计架构，实现移动端实时多人姿态跟踪。
- **OFA 端侧多任务落地（Slide 102）**：基于 OFA 设计的轻量级模型已广泛赋能手机与树莓派端侧视觉应用，涵盖 **实时车辆/行人检测（Car/Person Detection）**、**树莓派端侧视线估计（Gaze Estimation）** 与 **端侧语义分割（Segmentation）**。

### 8.5 量子人工智能：QuantumNAS（Slide 103）

*QuantumNAS: Noise-Adaptive Search for Robust Quantum Circuits* [Wang et al., HPCA 2022]（以及配套工作 *QuantumNAT*, DAC 2022; *QOC*, DAC 2022）将 OFA 与剪枝思想引入真实含噪量子计算机（NISQ）：
- **痛点**：量子比特硬件噪声（Quantum Noise）是量子神经网络（QNN）的致命瓶颈，导致模型在真机上的准确率从无噪仿真的 **87%** 暴跌至 **47%**；
- **方法**：训练一个包含多种量子门拓扑的 **超电路（Super Circuit）**，随后执行噪声感知搜索，寻找对当前量子芯片物理噪声最具鲁棒性的 **子电路（Sub-circuit）**，并剪除小幅值量子门（Small-magnitude quantum gates）；
- **效果与开源**：在真实量子计算机上的 **MNIST-4** 任务中，准确率从基线的 **47%** 跃升至 **85%**。全部算法已集成在开源量子机器学习库 **TorchQuantum**（`qmlsys.mit.edu`）中。

### 8.6 大语言模型弹性部署：Flextron（Slide 104）

*Flextron: Many-in-One Flexible Large Language Model* [Cai et al., ICML 2024] 将 Once-for-All 思想带入 7B 级大语言模型，实现 **“同一模型、同一套权重、推理期按需自适应（Same model, same weights, adaptivity during inference）”**。

![Lecture 8 Slide 104：Flextron 多合一弹性大语言模型——下方展示将预训练 LLM 转化为 Flextron 的四步流程（Step 0 预训练 LLM → Step 1 注意力头与 MLP 通道重要性排序 → Step 2 分组 → Step 3 训练延迟目标感知路由器 Router）；上方展示部署期单一 7B 模型权重无缝适配移动端（Mobile，Att 20%/10%、MLP 10%/50%）、笔记本（Laptop，Att 80%/40%、MLP 60%/80%）与云端 GPU（Cloud GPU，全量 max）三种算力档位。](/assets/images/lec08_s104.png)

将已预训练好的 LLM 转化为 Flextron 只需四个阶段：
- **Step 0（Pretrained LLM）**：输入标准预训练 Transformer（$N$ 层 Multi-Head Attention + Feed Forward MLP）；
- **Step 1（Rank heads and channels）**：按重要性对各层的注意力头（Attention Heads）与前馈网络扩展通道（Feed Forward Expansion Channels）进行排序；
- **Step 2（Group）**：将排好序的头与通道分组为嵌套的弹性子块；
- **Step 3（Train router）**：引入并训练轻量级 **路由器（Router）**，根据输入特征与外部给定的 **延迟目标（Latency target）**，在推理期动态选择每层激活的 Attention 与 MLP 比例（例如移动端激活 10%–50%，笔记本激活 40%–80%，云端 GPU 激活 100% max）。

---

## 9. 本讲小结与延伸参考文献（Slides 105–108）

### 本讲核心要点回顾（Slide 105）

- **准确率评估策略**：从昂贵的从头训练（RL-NAS），演进至权重继承（Net2Net/EAS）、超网络（SMASH）与共享权重超网；
- **硬件感知 NAS**：揭示 MACs $\neq$ 实测延迟，借助延迟查找表/预测器（ProxylessNAS）与渐进式收缩超网（Once-for-All）以及面向预训练 LLM 的 PostNAS（Jet-Nemotron），大幅摊销多硬件搜索与部署成本；
- **零样本 NAS**：ZenNAS 与 GradSign 无需训练即可零成本评估架构优劣；
- **神经-硬件联合搜索**：NAAS 通过基于重要性的编码，在统一进化闭环中同时优化神经网络、编译器数据流映射与加速器微架构；
- **跨领域应用**：HAT（NLP）、SPVNAS（3D 点云）、Anycost GAN（图像编辑）、LitePose（姿态估计）、QuantumNAS（量子电路）与 Flextron（弹性 LLM）。
- **下讲预告**：Lecture 09 将深入讲解 **知识蒸馏（Knowledge Distillation）**。

### 原版讲义完整参考文献列表（Slides 106–108）

1. *Neural Architecture Search with Reinforcement Learning* [Zoph et al., ICLR 2017]
2. *ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware* [Cai et al., ICLR 2019]
3. *Net2Net: Accelerating Learning via Knowledge Transfer* [Chen et al., ICLR 2016]
4. *Efficient Architecture Search by Network Transformation* [Cai et al., AAAI 2018]
5. *Simple And Efficient Architecture Search for Convolutional Neural Networks* [Elskan et al., arXiv 2017]
6. *Path-Level Network Transformation for Efficient Architecture Search* [Cai et al., ICML 2018]
7. *SMASH: One-Shot Model Architecture Search through HyperNetworks* [Brock et al., ICLR 2018]
8. *Efficient Neural Architecture Search via Parameter Sharing* [Pham et al., ICML 2018]
9. *HAT: Hardware-Aware Transformers for Efficient Natural Language Processing* [Wang et al., ACL 2020]
10. *Mnasnet: Platform-Aware Neural Architecture Search for Mobile* [Tan et al., CVPR 2019]
11. *Once-for-All: Train One Network and Specialize it for Efficient Deployment* [Cai et al., ICLR 2020]
12. *SNIP: Single-Shot Network Pruning based on Connection Sensitivity* [Lee et al., ICLR 2019]
13. *Picking Winning Tickets before Training by Preserving Gradient Flow* [Wang et al., ICLR 2020]
14. *Pruning Neural Networks without Any Data by Iteratively Conserving Synaptic Flow* [Tanaka et al., NeurIPS 2020]
15. *GradSign: Model Performance Inference with Theoretical Insights* [Zhang and Jia, ICLR 2022]
16. *Zen-NAS: A Zero-Shot NAS for High-Performance Image Recognition* [Lin et al., ICCV 2021]
17. *MAE-DET: Maximum Entropy Principle for Efficient Object Detection* [Sun et al., ICML 2022]
18. *NAAS: Neural Accelerator Architecture Search* [Lin et al., DAC 2021]
19. *Searching Efficient 3D Architectures with Sparse Point-Voxel Convolution* [Tang et al., ECCV 2020]
20. *Anycost GANs for Interactive Image Synthesis and Editing* [Lin et al., CVPR 2021]
21. *Lite Pose: Efficient Architecture Design for 2D Human Pose Estimation* [Wang et al., CVPR 2022]
22. *QuantumNAS: Noise-Adaptive Search for Robust Quantum Circuits* [Wang et al., HPCA 2022]
23. *QuantumNAT: Quantum Noise-Aware Training with Noise Injection, Quantization and Normalization* [Wang et al., DAC 2022]
24. *QOC: Quantum On-Chip Training with Parameter Shift and Gradient Pruning* [Wang et al., DAC 2022]
25. *Flextron: Many-in-One Flexible Large Language Model* [Cai et al., ICML 2024]
26. （补充正文新增 2025 文献）*Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search* [Gu et al., NeurIPS 2025]
