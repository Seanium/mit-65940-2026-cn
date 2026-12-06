本讲对应 MIT 6.5940（Fall 2026）第四讲 **Pruning and Sparsity Part II（神经网络剪枝与稀疏化·下）**，由韩松（Song Han）教授主讲，完整对应原版讲义 `Lec04-Pruning-II.pdf`（共 119 页幻灯片）。在第三讲建立剪枝粒度与重要性准则的基础上，本讲系统深入剪枝流程的后半程与系统落地：**逐层剪枝比例的确定**（灵敏度分析、AMC 强化学习自动剪枝、NetAdapt 平台感知迭代剪枝）、**剪枝后模型的微调与正则化训练**（单步微调、迭代剪枝微调、L1/L2 正则化），以及面向不同稀疏形态的**系统与硬件加速支持**（EIE 稀疏压缩推理引擎、NVIDIA 2:4 Sparse Tensor Core、3D 点云稀疏卷积库 TorchSparse / TorchSparse++ 与专用硬件加速器 PointAcc）。

---

## 一、神经网络剪枝全流程回顾（Slides 1–8）

神经网络剪枝通过移除冗余突触（synapses，即权重连接）与神经元（neurons，即通道/输出单元）来缩小模型规模、降低计算与存储开销。完整剪枝工作流（源自 Han et al., NeurIPS 2015 *Learning Both Weights and Connections for Efficient Neural Network*）由五个核心环节构成：

1. **剪枝问题形式化（Formulation）**：什么是剪枝？如何以数学优化形式表达？
2. **确定剪枝粒度（Pruning Granularity）**：以何种结构模式对神经网络进行剪枝？
3. **确定剪枝准则（Pruning Criterion）**：应当移除哪些突触或神经元？
4. **确定剪枝比例（Pruning Ratio）**：神经网络中每一层的目标稀疏度应设为多少？（**本讲第一节重点**）
5. **微调与重训练（Fine-tune / Train Pruned NN）**：如何恢复并进一步提升剪枝后模型的精度？（**本讲第二节重点**）

自 1989 年 LeCun 等人提出 *Optimal Brain Damage* 以来，尤其是 2015–2016 年 *Deep Compression* 与 *EIE* 问世之后，剪枝与稀疏神经网络相关研究论文数量呈指数级爆发（2020 年后年发表量已突破 3200 篇），工业界亦将其直接落入主流芯片——例如 **NVIDIA A100 GPU 引入 2:4 结构化稀疏 Tensor Core**，实现了 **2× 峰值计算性能**与 **1.5× 实测 BERT 推理加速**。

![神经网络剪枝研究发表趋势（1989–2020+，标注 Optimal Brain Damage、Deep Compression、EIE 里程碑）与 NVIDIA A100 GPU 2:4 稀疏 Tensor Core 2× 峰值算力及 1.5× BERT 实测加速示意图](/assets/images/lec04_s03.png)

### 1.1 剪枝的数学形式化

与原始密集神经网络训练目标 $\arg\min_{W} L(x; W)$ 相比，神经网络剪枝可统一形式化为带 $L_0$ 范数约束的优化问题：

$$\arg\min_{W_P} L(x; W_P) \quad \text{s.t.} \quad \|W_P\|_0 \le N$$

其中：
- $L(\cdot)$ 表示神经网络训练的目标损失函数；
- $x$ 为输入数据，$W$ 为原始密集权重，$W_P$ 为剪枝后的稀疏权重；
- $\|W_P\|_0$ 统计权重张量 $W_P$ 中的非零元素个数，$N$ 为目标非零参数上限（预算）。

### 1.2 剪枝粒度与重要性准则回顾

以卷积层权重张量 $(c_i = 2, c_o = 3, k_w = 3, k_h = 3)$ 为例（Mao et al., CVPR-W *Exploring the granularity of sparsity in convolutional neural networks*），常见剪枝粒度按**非规则（Irregular）到规则（Regular）**的光谱排列如下：

| 剪枝粒度 | 英文名称 | 规则程度 | 形态特征 |
| :--- | :--- | :--- | :--- |
| **细粒度剪枝** | Fine-grained Pruning | 最不规则（Irregular） | 独立移除任意单个权重元素 |
| **模式剪枝** | Pattern-based Pruning | 半结构化（类俄罗斯方块 Tetris 模式） | 在卷积核空间内按固定模板保留非零位 |
| **向量级剪枝** | Vector-level Pruning | 较规则 | 沿行/列或固定子向量整体置零 |
| **卷积核级剪枝** | Kernel-level Pruning | 规则 | 移除整个 $k_h \times k_w$ 卷积核 |
| **通道级剪枝** | Channel-level Pruning | 最规则（Regular） | 移除整个输入或输出通道（等价于线性层中的神经元剪枝） |

在**突触选择准则**方面，基于幅值（Magnitude-based）的剪枝认为绝对值越大的权重越重要。对元素级剪枝（Element-wise $L_1$-norm），重要性定义为 $\text{Importance} = |W|$。例如：

- 原始权重：$[3, -2, 1, -5]$
- 重要性 $|W|$：$[3, 2, 1, 5]$
- 剪枝 50% 后权重：$[3, 0, 0, -5]$

而**神经元剪枝（线性层）**与**通道剪枝（卷积层）**本质上均为粗粒度（coarse-grained）剪枝，移除整个输出行/列或通道切片。

---

## 二、确定各层剪枝比例（Section 1: Pruning Ratio，Slides 9–42）

回顾前序结论（AMC, He et al., ECCV 2018）：在 ImageNet 精度–延迟权衡曲线上，**非均匀剪枝（Non-uniform Pruning）显著优于均匀缩窄（Uniform Shrinking / Scaling）**。神经网络各层在表示能力、参数量与计算量上高度异构，核心问题随之浮现：**如何为网络中的每一层确定最优的剪枝比例（如 30%、50% 还是 70%）？**

### 2.1 逐层灵敏度分析（Sensitivity Analysis，Slides 12–25）

不同网络层对剪枝的敏感度存在显著差异：例如**第一层**直接接触原始输入像素且通道数较少，往往非常敏感；而部分中间层或全连接层则存在大量冗余。可以通过**灵敏度分析（Sensitivity Analysis）**来量化并分配各层剪枝率：

1. **选定单层**：在模型中选取第 $i$ 层 $L_i$（其余层保持密集不变）；
2. **网格扫描剪枝率**：以步长（如 $r \in \{0, 0.1, 0.2, \dots, 0.9\}$）依次对该层 $L_i$ 执行剪枝；
3. **记录精度退化**：在验证集上观测不同剪枝率对应的精度下降 $\Delta \text{Acc}_i^r$（通常剪枝率越高，精度损失越大）；
4. **遍历全部网络层**：对所有层（以 CIFAR-10 上的 VGG-11 为例，遍历 $L_0, L_1, L_2, L_3, L_4, L_5$）重复上述步骤，绘制全网络灵敏度曲线族——从曲线中可直观看出某些层（如 $L_1$）对剪枝不敏感（高剪枝率下精度仍平稳），而另一些层则极度敏感（较低剪枝率即陡降）；
5. **选定统一退化阈值 $T$**：在精度纵轴上划定一条水平退化阈值线 $T$，读取阈值线与各层曲线的交点横坐标作为对应层的剪枝率，调节 $T$ 直至整体压缩率满足目标。

**局限性反思**：灵敏度分析得到的结果是最优的吗？**未必**。因为该方法逐层孤立地测试退化，**完全忽略了层与层之间的相互作用（interaction between layers）**，本质上仍属于启发式次优策略。

### 2.2 AMC：基于强化学习的自动模型压缩（Slides 26–34）

传统确定逐层剪枝率的方法依赖人类工程师的先验经验与大量反复试错（耗时耗力且次优）。**AMC（AutoML for Model Compression and Acceleration on Mobile Devices，He et al., ECCV 2018）** 提出以硬件为中心的 AutoML“一键式（push-the-button）”方案，弥合机器学习专家、硬件专家与普通开发者之间的鸿沟，将逐层剪枝建模为**强化学习（Reinforcement Learning, RL）问题**。

![AMC（AutoML for Model Compression）强化学习自动剪枝架构：DDPG 智能体逐层输出连续稀疏度动作，并结合 Canziani et al. (2016) 精度与对数计算量关系的奖励函数 R = -Error * log(FLOP)](/assets/images/lec04_s30.png)

AMC 的强化学习建模要素如下：

- **环境（Environment）**：逐层执行的通道剪枝（或细粒度剪枝）过程（$\text{Layer } t-1 \to \text{Layer } t \to \text{Layer } t+1$）；
- **状态（State）$s_t$**：描述第 $t$ 层几何与计算特征的嵌入向量 $s_t = [N, C, H, W, i, \dots]$，涵盖层索引、输入/输出通道数、卷积核尺寸、FLOPs、已削减与剩余计算量等特征；
- **动作（Action）$a_t \in [0, 1)$**：一个**连续数值**，表示第 $t$ 层的剪枝稀疏比例（例如 50%）；
- **智能体（Agent）**：采用 **DDPG（Deep Deterministic Policy Gradient，深度确定性策略梯度）**（含 Actor–Critic 与 Embedding 模块），专门用于支持**连续动作空间**输出；
- **奖励函数（Reward）**：
  - **精度–计算量联合权衡（Accuracy-Guaranteed / Pareto 探索）**：依据 Canziani et al. (2016) 对实用深度网络的分析，模型精度大致随计算量的对数 $\log(\text{FLOP})$ 线性增长，因此设计奖励：
    $$R = -\text{Error} \cdot \log(\text{FLOP})$$
  - **资源硬约束（Resource-Constrained Compression）**：
    $$R = \begin{cases} -\text{Error}, & \text{if satisfies constraints} \\ -\infty, & \text{if not} \end{cases}$$
  - **真实硬件延迟约束**：同样可以引入预先构建的**硬件延迟查表（Lookup Table, LUT）**直接以实测延迟为约束进行优化。

#### AMC 实验现象与结果

1. **超越人类专家**：对比韩松博士论文中由人类专家手工调优的剪枝方案，AMC AutoML 自动搜索获得了更小的模型体积与更高的压缩比。
2. **自动发现网络架构规律（ResNet-50 剪枝策略，Figure 14）**：RL 智能体在 ResNet-50 四个残差阶段（Residual Block 1–4）上学习到的稀疏度曲线呈现周期性波峰与波谷——智能体自动领悟到 **$3 \times 3$ 卷积层冗余度更高，可施以更高剪枝率**；而 **$1 \times 1$ 卷积层冗余度较低，应保留更多参数**。
3. **MobileNet-v1 移动端实测加速（Slide 34）**：在配备高通骁龙 SoC 的 Samsung Galaxy S7 Edge 上，使用 TF-Lite 单核、Batch size = 1（面向移动端低延迟场景）实测结果如下：

| 模型（Model） | 计算量（MAC） | ImageNet Top-1 精度 | 实测延迟（Latency*） | 加速比（Speedup） | 内存占用（Memory） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1.0 MobileNet** | 569M | 70.6% | 119.0 ms | 1.0× | 20.1 MB |
| **AMC (50% FLOPs)** | 285M | 70.5% | 64.4 ms | 1.8× | 14.3 MB |
| **AMC (50% Time)** | 272M | 70.2% | 59.7 ms | **2.0×** | 13.2 MB |
| **0.75 MobileNet** | 325M | 68.4% | 69.5 ms | 1.7× | 14.8 MB |

> \* 测试环境：TF-Lite，Samsung Galaxy S7 Edge（Qualcomm Snapdragon SoC），单核，Batch size = 1。可见在接近同等延迟下，AMC (50% FLOPs) 比均匀缩窄的 `0.75 MobileNet` 精度高出 **+2.1%**（70.5% vs 68.4%），且更快、更省内存。

### 2.3 NetAdapt：基于规则的平台感知渐进式剪枝（Slides 35–42）

**NetAdapt（Platform-Aware Neural Network Adaptation for Mobile Applications，Yang et al., ECCV 2018）** 提出了一种基于规则的迭代/渐进式方法，用于自动搜索满足全局硬件资源约束（如延迟、能耗）的逐层剪枝率。以延迟约束为例，其迭代流程如下：

1. **设定单轮资源削减步长**：每轮迭代设定人工定义的延迟削减目标 $\Delta R$；
2. **逐层候选试剪**：遍历网络中的每一层 $L_k$（如图示中 $k \in A\text{–}Z$），依据预先构建的**硬件查表（LUT）**单独剪枝层 $L_k$，使整网延迟恰好下降 $\Delta R$；
3. **短期微调与评估**：对每个候选方案执行**短期微调（Short-term fine-tune，例如 10k 次迭代）**，并在验证集上测量各自微调后的精度 $\text{Acc}_A, \text{Acc}_B, \text{Acc}_C, \dots, \text{Acc}_Z$；
4. **贪心择优提交**：选择精度最高的那个层剪枝方案作为本轮迭代的确定结果；
5. **循环迭代**：重复步骤 1–4，直至累计延迟降幅满足全局资源约束；
6. **长期微调**：对最终得到的模型执行**长期微调（Long-term fine-tune）**，彻底恢复精度。

**核心优势**：由于 NetAdapt 具备渐进迭代的特性，单次运行即可自然产出**一系列覆盖不同开销与精度权衡的模型族（model series）**，产出的模型数量等于迭代轮数（`#models = #iterations`）。

---

## 三、剪枝后模型的微调与训练（Section 2: Fine-tuning / Training，Slides 43–55）

完成剪枝粒度、准则与各层比例确定后，如何恢复并最大化稀疏模型的精度？本节系统阐述三项关键训练技术（Han et al., NeurIPS 2015；Liu et al., ICCV 2017）。

### 3.1 剪枝后微调（Fine-tuning Pruned Neural Networks，Slide 45）

Han et al. (NeurIPS 2015) 确立了经典的三阶段范式：**训练连接性（Train Connectivity）$\to$ 剪枝连接（Prune Connections）$\to$ 重训练权重（Train Weights）**。

- 直接剪枝后（尤其在较高剪枝率下，如 $>50\%$），模型精度会显著下滑；
- 对保留下来的稀疏连接执行**微调（Fine-tuning）**可以有效恢复精度，并将无损剪枝比例大幅推高；
- **工程经验法则**：微调阶段的学习率（Learning Rate）通常设为原始初始学习率的 **$1/100$ 或 $1/10$**。

### 3.2 迭代剪枝与微调（Iterative Pruning，Slides 46–53）

将“剪枝 + 微调”定义为一次迭代（one iteration），**迭代剪枝（Iterative Pruning）** 不再一次性激进裁剪至目标稀疏度，而是在每轮迭代中**逐步提高目标稀疏度**（例如 $30\% \text{ pruned} \to \text{微调} \to 50\% \text{ pruned} \to \text{微调} \to 70\% \text{ pruned} \to \text{微调} \to \dots$）。

- 与单步激进剪枝（Single-step aggressive pruning）相比，迭代剪枝微调在 **AlexNet** 上将无损参数压缩率从 **5×**（80% 稀疏度）大幅提升至 **9×**（约 89% 稀疏度）。

### 3.3 正则化（Regularization，Slide 54）

在训练网络或微调剪枝/压缩网络时，可在损失函数中加入正则项，以惩罚非零参数、驱使冗余权重向零收缩。剪枝中最常用的两类正则化为：

- **$L_1$ 正则化（$L_1$-Regularization）**：
  $$L' = L(x; W) + \lambda |W|$$
- **$L_2$ 正则化（$L_2$-Regularization）**：
  $$L' = L(x; W) + \lambda \|W\|_2^2$$
  （注：原讲义简记作 $\lambda \|W\|_2$，工程实现中对应标准权重衰减项 $\lambda \|W\|_2^2$。）

**典型应用案例**：
- **基于幅值的细粒度剪枝**（Han et al., NeurIPS 2015）对权重施加 **$L_2$ 正则化**；
- **Network Slimming**（Liu et al., ICCV 2017）对 BatchNorm 层的通道缩放因子（channel scaling factors）施加 **smooth-$L_1$ 正则化**，诱导通道级稀疏。

---

## 四、稀疏性的系统与硬件支持（Section 3: System & Hardware Support for Sparsity，Slides 56–117）

算法层面的高稀疏度并不会自动转化为通用处理器上的实测加速与能效提升。为此，本讲围绕三大代表性系统与硬件支柱展开剖析：

1. **EIE**：同时利用权重稀疏性与激活稀疏性（面向全连接/GEMM）；
2. **NVIDIA Tensor Core**：面向 $M:N$（2:4）细粒度结构化权重稀疏的 GPU 硬件支持；
3. **TorchSparse / TorchSparse++ & PointAcc**：面向 3D 点云激活稀疏性的稀疏卷积软件库与专用硬件加速器。

---

### 4.1 EIE：高效稀疏压缩神经网络推理引擎（Slides 59–81）

传统部署范式直接将云端训练好的密集大模型部署至端侧执行推理，导致速度慢、功耗高。韩松团队提出的新范式在训练（ICLR'17）与推理之间引入**模型压缩**（Deep Compression，NeurIPS'15 & ICLR'16 Best Paper Award），并设计**面向压缩模型的专用加速推理硬件**（EIE，ISCA'16；ESE，FPGA'17 Best Paper Award），实现高速、高能效推理。

![传统“训练-推理”低效高耗范式与韩松团队提出的“训练-模型压缩-压缩域加速推理”全栈范式对比（标注 NeurIPS'15、ICLR'16 最佳论文、ISCA'16 EIE、FPGA'17 ESE 最佳论文）](/assets/images/lec04_s59.png)

**EIE（Efficient Inference Engine，Han et al., ISCA 2016）** 是业界首款直接运行在**稀疏、压缩态**深度神经网络上的专用加速器，综合利用三种压缩与稀疏特性：

- **权重稀疏（Sparse Weight，90% 静态稀疏）**：利用 $0 \times A = 0$，实现 **10× 计算量削减**、**5× 内存占用削减**；
- **激活稀疏（Sparse Activation，ReLU 带来的 70% 动态稀疏）**：利用 $W \times 0 = 0$，额外实现 **3× 计算量削减**；
- **权重共享（Weight Sharing，4-bit 码本权重，如 $2.09, 1.92 \Rightarrow 2$）**：实现 **8× 内存占用削减**。

#### 稀疏并行化与压缩稀疏列（CSC）存储（Slides 61–62）

考虑矩阵-向量乘法与 ReLU 激活 $\vec{b} = \text{ReLU}(W \vec{a})$，其中输入激活向量 $\vec{a} = [0, a_1, 0, a_3]^T$，权重矩阵 $W \in \mathbb{R}^{8 \times 4}$ 按行交错切分（interleaved row partitioning）到 4 个处理单元（PE0–PE3）：

$$
\begin{pmatrix}
w_{0,0} & w_{0,1} & 0 & w_{0,3} \\
0 & 0 & w_{1,2} & 0 \\
0 & w_{2,1} & 0 & w_{2,3} \\
0 & 0 & 0 & 0 \\
0 & 0 & w_{4,2} & w_{4,3} \\
w_{5,0} & 0 & 0 & 0 \\
0 & 0 & 0 & w_{6,3} \\
0 & w_{7,1} & 0 & 0
\end{pmatrix}
\begin{pmatrix} 0 \\ a_1 \\ 0 \\ a_3 \end{pmatrix}
=
\begin{pmatrix} b_0 \\ b_1 \\ -b_2 \\ b_3 \\ -b_4 \\ b_5 \\ b_6 \\ -b_7 \end{pmatrix}
\xrightarrow{\text{ReLU}}
\begin{pmatrix} b_0 \\ b_1 \\ 0 \\ b_3 \\ 0 \\ b_5 \\ b_6 \\ 0 \end{pmatrix}
$$

- **行交错映射**：`PE0` 负责第 $0, 4$ 行，`PE1` 负责第 $1, 5$ 行，`PE2` 负责第 $2, 6$ 行，`PE3` 负责第 $3, 7$ 行；
- **物理存储（改进的 CSC 格式）**：以 `PE0` 为例，其持有的非零权重按列压缩存储为三个数组：
  - **虚拟权重（Virtual Weight，4-bit 码本索引）**：`[W0,0, W0,1, W4,2, W0,3, W4,3]`
  - **相对索引（Relative Index，记录列内相邻非零元之间跳过的零个数）**：`[0, 0, 1, 0, 0]`
  - **列指针（Column Pointer，每列在稀疏矩阵数组中的起止偏移）**：`[0, 1, 2, 3, 5]`

#### EIE 数据流与单 PE 微架构（Slides 63–75）

遵循核心准则 **$0 \times A = 0$ 与 $W \times 0 = 0$**，EIE 的执行数据流与 PE 微架构模块一一对应：

1. **激活稀疏与前导非零检测（Leading NZero Detect, LNZD）**：中央控制单元（Central Control）通过 LNZD 扫描输入激活向量，直接跳过零激活（如 $a_0=0, a_2=0$），仅向所有 PE 广播非零激活值及其索引 `(Act Value, Act Index)`（如 $a_1$ 与 $a_3$）；
2. **负载均衡（Load Balance）**：各 PE 入口处配备 **激活队列（Act Queue FIFO）**。由于同一列中不同 PE 的非零权重个数不同，FIFO 吸收了各 PE 处理速度的瞬时不均衡；
3. **指针读取（Pointer Read）**：每个 PE 使用 **偶/奇双体指针 SRAM（Even/Odd Ptr SRAM Bank）**，在单周期内同时读出当前激活列 $j$ 的起始地址 `ptr[j]` 与结束地址 `ptr[j+1]`；
4. **权重稀疏访存（Sparse Matrix Access）**：依据列起止地址，从 **Sparse Matrix SRAM** 中顺序流式读取该列所有非零的 `Encoded Weight`（4-bit）与 `Relative Index`（4-bit），天然跳过零权重；
5. **权重共享解码与地址累加（Weight Decoder & Address Accum）**：4-bit 编码权重通过查找表解码为 16-bit 真实权重；`Relative Index` 经地址累加器还原为目标激活的绝对行地址（`Absolute Address`）；
6. **算术单元与写回（Arithmetic Unit & Act R/W）**：执行 16-bit 乘加运算，累加至目标激活寄存器/SRAM（`Dest Act Regs / Act SRAM`，支持旁路 `Bypass` 消除写后读冲突）；
7. **ReLU 与非零检测（ReLU & Non-zero Detection）**：所有非零输入激活处理完毕后，对输出激活执行 ReLU 截断与非零检测，作为下一层的稀疏输入继续广播。

#### EIE 基准测试、性能对比与历史影响（Slides 76–81）

对比硬件平台包括：CPU（Intel Core-i7 5930k，22nm）、GPU（NVIDIA Titan X，28nm）、移动 GPU（NVIDIA Jetson Tegra K1，28nm），以及对比文献中的 FPGA（A-Eye，28nm）与 ASIC（DaDianNao 28nm、TrueNorth 28nm），对比对象为 EIE 45nm ASIC（64 PEs）与 EIE 28nm ASIC（256 PEs）。

**EIE 基准测试网络层特征表（Slide 76）**：

| 网络层（Layer） | 权重矩阵尺寸（Size） | 权重密度（Weight Density） | 激活密度（Activation Density） | FLOP 削减倍数 | 任务描述（Description） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **AlexNet-6** | $4096 \times 9216$ | 9% | 35% | 33× | AlexNet 图像分类 |
| **AlexNet-7** | $4096 \times 4096$ | 9% | 35% | 33× | AlexNet 图像分类 |
| **AlexNet-8** | $1000 \times 4096$ | 25% | 38% | 10× | AlexNet 图像分类 |
| **VGG-6** | $4096 \times 25088$ | 4% | 18% | **100×** | VGG-16 图像分类 |
| **VGG-7** | $4096 \times 4096$ | 4% | 37% | 50× | VGG-16 图像分类 |
| **VGG-8** | $1000 \times 4096$ | 23% | 41% | 10× | VGG-16 图像分类 |
| **NeuralTalk-We** | $600 \times 4096$ | 10% | 100% | 10× | 图像描述 RNN/LSTM |
| **NeuralTalk-Wd** | $8791 \times 600$ | 11% | 100% | 10× | 图像描述 RNN/LSTM |
| **NeuralTalk-LSTM** | $2400 \times 1201$ | 10% | 100% | 10× | 图像描述 RNN/LSTM |

在吞吐率（Layers/s，对数坐标，Slide 77）与能效（Layers/J，对数坐标，Slide 78）对比中，EIE 相比通用 CPU、GPU 与移动 GPU 实现了数个数量级的吞吐与能效跃升。凭借这一开创性贡献，EIE 入选 **ISCA 50 年历史最高引用 Top-5 论文（Slide 79）**：

| 排名 | 引用量 | 年份 | 论文标题 | 第一作者 + 名人堂作者 | 类型 / 领域 |
| :---: | :---: | :---: | :--- | :--- | :--- |
| 1 | 5351 | 1995 | The SPLASH-2 programs: Characterization and methodological considerations | Stephen Woo, Anoop Gupta | Tool / Benchmark |
| 2 | 4214 | 2017 | In-datacenter performance analysis of a Tensor Processing Unit | Norm Jouppi, David Patterson | Arch / Machine Learning |
| 3 | 3834 | 2000 | ★ Wattch: A framework for architectural-level power analysis and optimizations | David Brooks, Margaret Martonosi | Tool / Power |
| 4 | 3386 | 1993 | ★ Transactional memory: Architectural support for lock-free data structures | Maurice Herlihy | Micro / Parallelism |
| 5 | 2690 | 2016 | **EIE: Efficient inference engine on compressed deep neural network** | **Song Han, Bill Dally, Mark Horowitz** | Arch / Machine Learning |

> 注：★ 表示获得 ISCA 极具影响力论文奖（ISCA Influential Paper Award）。

#### EIE 优缺点复盘与“高效 AI 计算第一性原理”（Slides 80–81）

- **优点（Pro）**：
  - 证明了专用硬件能够在矩阵密度高达 **50%** 时仍使稀疏计算具备高性价比；
  - 同时挖掘权重稀疏性与激活稀疏性——不仅跳过零计算节省**能耗**，更直接跳过执行周期节省**时间（cycles）**；
  - 支持细粒度非结构化稀疏，使剪枝能够达到极高的压缩比；
  - 采用激进的 **4-bit 权重存储 + 16-bit 解码计算（W4A16）** 在节省内存的同时维持高精度——这一思想如今在 **大语言模型（LLM）推理中强势重生**（如 GPTQ、AWQ、llama.cpp、MLC LLM）。
- **局限与演进方向（Con）**：
  - 难以直接推广至大型向量处理器/SIMD 阵列 $\to$ 改进方案：**结构化稀疏（N:M Sparsity）**；
  - 存在控制流开销与稀疏索引存储开销 $\to$ 改进方案：**粗粒度稀疏（Coarse-grained Sparsity）**；
  - 仅支持全连接层（FC layers） $\to$ 事实上在以矩阵-向量乘为主导的 **LLM 解码阶段再度焕发生机**；
  - 将全部权重驻留在片上 SRAM 中 $\to$ 适用于 TinyML，但不适用于超大规模 LLM。

> **高效 AI 计算的第一性原理（Slide 81）**：**"Be lazy"——避免冗余计算、尽早拒绝无用任务或延迟任务（avoid redundant computation, quickly reject the work, or delay the work）。** 这一原则广泛适用于：生成式 AI 的空间稀疏（SIGE, NeurIPS'22）、Transformer 的 Token 稀疏与渐进量化（SpAtten, HPCA'21）、视频的时间稀疏（TSM, ICCV'19）以及 3D 点云的空间稀疏（TorchSparse, MLSys'22 & PointAcc, MICRO'21）。

---

### 4.2 NVIDIA Tensor Core：$M:N$（2:4）结构化权重稀疏（Slides 82–87）

为解决非结构化稀疏难以映射至大规模并行 GPU 向量阵列的问题，NVIDIA 在 Ampere 及后续架构的 Tensor Core 中引入了 **2:4 细粒度结构化稀疏（2:4 Fine-Grained Structured Sparsity）**（Mishra et al., arXiv 2021 *Accelerating Sparse Deep Neural Networks*）。

#### 2:4 稀疏存储格式（Slides 83–85）

- **结构约束**：在权重矩阵 $W \in \mathbb{R}^{R \times C}$ 的每连续 4 个权重元素中，恰好保留至多 2 个非零元素（即 50% 稀疏度）；
- **压缩排布**：将所有非零元素向左侧紧致压缩存放，同时为每个非零元素配备一个 **2-bit 索引（metadata）** 指示其在 4 元素组内的原始位置（$0, 1, 2, 3$）；
- **总存储开销**：$R \times (C/2)$ 个非零权重值 + $R \times (C/2)$ 个 2-bit 元数据索引，同步节省存储与计算。

#### Sparse Tensor Core 硬件执行机制（Slide 86）

对比传统密集 GEMM（$M \times N \times K$）与 2:4 稀疏 GEMM：

- **密集 GEMM**：矩阵 $A$（$M \times K$）与矩阵 $B$（$K \times N$）完整输入 Tensor Core 乘加累加至 $C$（$M \times N$）；
- **稀疏 GEMM**：稀疏矩阵 $A$ 仅以压缩态存放 $M \times (K/2)$ 非零值与 2-bit 索引；硬件 **选择单元（Select MUX）** 依据 2-bit 索引直接从密集输入矩阵 $B$ 的每 4 个元素中选出匹配的 2 个元素（总体从 $K$ 维选出匹配的 $K/2$ 维）；
- Tensor Core 仅需完成原来一半的乘法（每 4 次只做 2 次），从而在硬件层面获得最高 **2× 理论峰值算力**。

#### A100 实测加速比与 20 种网络精度验证（Slide 87）

在 NVIDIA A100 Tensor Core 上运行 INT8（TN 布局）大规模 GEMM（$M = N = 10240$，$K$ 从 $1280$ 增至 $20480$），**cuSPARSELt 相对 cuBLAS 在大尺寸矩阵下逼近 2.0× 实测加速**。与此同时，2:4 结构化稀疏剪枝后经微调几乎**不引入任何精度损失**（ImageNet Top-1 精度对比如下）：

| 网络架构（Network） | Dense FP16 (%) | 2:4 Sparse FP16 (%) | 2:4 Sparse INT8 (%) |
| :--- | :---: | :---: | :---: |
| ResNet-34 | 73.7 | 73.9 | 73.7 |
| ResNet-50 | 76.1 | 76.2 | 76.2 |
| ResNet-50 (SWSL) | 81.1 | 80.9 | 80.9 |
| ResNet-101 | 77.7 | 78.0 | 77.9 |
| ResNeXt-50-32x4 | 77.6 | 77.7 | 77.7 |
| ResNeXt-101-32x16 | 79.7 | 79.9 | 79.9 |
| ResNeXt-101-32x16 (WSL) | 84.2 | 84.0 | 84.2 |
| DenseNet-121 | 75.5 | 75.3 | 75.3 |
| DenseNet-161 | 78.8 | 78.8 | 78.9 |
| Wide ResNet-50 | 78.5 | 78.6 | 78.5 |
| Wide ResNet-101 | 78.9 | 79.2 | 79.1 |
| Inception v3 | 77.1 | 77.1 | 77.1 |
| Xception | 79.2 | 79.2 | 79.2 |
| VGG-11 | 70.9 | 70.9 | 70.8 |
| VGG-16 | 74.0 | 74.1 | 74.1 |
| VGG-19 | 75.0 | 75.0 | 75.0 |
| SUNet-128 | 75.6 | 76.0 | 75.4 |
| SUNet-7-128 | 76.4 | 76.5 | 76.3 |
| DRN26 | 75.2 | 75.3 | 75.3 |
| DRN-105 | 79.4 | 79.5 | 79.4 |

---

### 4.3 TorchSparse、TorchSparse++ 与 PointAcc：3D 点云激活稀疏性（Slides 88–117）

在自动驾驶、AR/VR（如 iPhone 15、Vision Pro）的 3D 点云感知任务中，输入特征在三维物理空间中呈极度稀疏分布（非零体素密度仅约 **0.01%**）。

#### 子流形稀疏卷积（Submanifold Sparse Convolution，Slide 90）

- **常规卷积（Conventional Convolution）**：输入稀疏性通常来自 ReLU；经过 $3 \times 3$ 卷积核滑动后，非零位置会迅速向周围**膨胀（dilate）**，多层后稀疏性荡然无存；
- **稀疏卷积（Submanifold Sparse Convolution，Graham, BMVC 2015）**：输入稀疏性源自物理空间的真实点云分布（~0.01%），输出仅在活跃输入坐标集合上计算，因此**非零位置不会膨胀（Nonzeros will not dilate）**，始终维持极高空间稀疏度。

![常规卷积与子流形稀疏卷积对比：常规卷积会导致 ReLU 稀疏特征在输出端发生膨胀（dilation），而子流形稀疏卷积将输出坐标约束在输入活跃点集上，保持物理空间约 0.01% 的极高稀疏度不膨胀](/assets/images/lec04_s90.png)

#### 稀疏卷积的映射计算与 GPU 基线瓶颈（Slides 91–104）

稀疏卷积可抽象为“由映射表（Maps）定义的一组稀疏密集矩阵乘加（MMA）”。映射表条目表示为三元组 `(In, Out, Wgt)`，对每条有效映射执行：

$$f_{\text{Out}} = f_{\text{Out}} + f_{\text{In}} \times W_{\text{Wgt}}$$

以单个活跃点 $P_0$ 与 $3 \times 3$ 卷积核的交互为例（Slides 91–99）：
- **常规卷积**：9 个卷积核偏移全部触发计算，需要 **9 次矩阵乘法**；
- **稀疏卷积**：仅中心偏移 `(P0, Q0, W0,0)` 与存在活跃邻居的 `(P0, Q1, W-1,-1)` 有效，其余 7 个偏移均 `No compute`，仅需 **2 次矩阵乘法**。

现有 GPU 稀疏卷积实现采用 **权重驻留（Weight-stationary）** 策略，为每个卷积核偏移单独发起一次矩阵乘法（Gather $\to$ GEMM $\to$ Scatter）。以含 5 个活跃点（$P_0\text{–}P_4$，输出 $Q_0\text{–}Q_4$）的场景为例（Slides 100–104）：
- $W_{-1,-1}$：匹配 2 条映射 `(P0, Q1)`, `(P3, Q4)` $\to$ $(2 \times C_{\text{in}}) \times (C_{\text{in}} \times C_{\text{out}})$；
- $W_{-1,0}$：匹配 1 条映射 `(P1, Q3)` $\to$ $(1 \times C_{\text{in}}) \times (C_{\text{in}} \times C_{\text{out}})$；
- $W_{0,0}$：包含全部 5 个点 `(Pi, Qi)` $\to$ $(5 \times C_{\text{in}}) \times (C_{\text{in}} \times C_{\text{out}})$；
- $W_{1,0}$：匹配 1 条映射 `(P3, Q1)` $\to$ $(1 \times C_{\text{in}}) \times (C_{\text{in}} \times C_{\text{out}})$；
- $W_{1,1}$：匹配 2 条映射 `(P1, Q0)`, `(P4, Q3)` $\to$ $(2 \times C_{\text{in}}) \times (C_{\text{in}} \times C_{\text{out}})$。

这种逐偏移独立计算的方式导致大量极小的核函数调用（kernel calls）、GPU 设备利用率极低，同时随机 Gather/Scatter 带来严重不规则访存开销。

#### TorchSparse：以少量冗余计算换取执行规则性（Slides 105–111）

**TorchSparse（Tang et al., MLSys 2022）** 提出两大核心优化：
1. **局部性感知访存（Locality-Aware Access）**：优化 Gather 与 Scatter-Accumulate 的内存访问局部性；
2. **自适应分组（Adaptive Grouping）——以计算换规则性（Trading computation for regularity）**：
   - **独立计算（Separate Computation，基线）**：零冗余计算，但规则性最差；
   - **全量打包（Dense / 单组 BMM，如 `batch=7`）**：规则性最好，但补零（padding）引入巨大冗余计算；
   - **自适应分组（Adaptive Grouping）**：单独用常规 MM 计算全活跃中心权重 $W_{0,0}$，将其余映射规模相近的偏移按组打包为批量矩阵乘（BMM），例如将 7 个偏移组织为 `MM + BMM(batch=4) + BMM(batch=2)`，仅引入 `2 / 28` 的极小冗余计算即大幅提升 GPU 并行规则性。

针对 $3 \times 3 \times 3$ 卷积核中除中心 $(0,0,0)$ 外的 $3^3 - 1 = 26$ 个偏移，分组数（1 / 3 / 6 / 13 / 26 组）存在显著倒 U 型加速曲线：组数过多则规则性不足，组数过少则 Padding 开销压垮延迟；且 SemanticKITTI 与 nuScenes 两个数据集的映射规模分布迥异，必须针对模型与数据集自适应搜索分组策略。

**TorchSparse 矩阵乘优化实测结果（Slides 110–111）**：

| 数据集 | 优化方案 | 硬件吞吐（TFLOP/s） | 归一化加速比（Normalized Speedup） | 现象解析 |
| :--- | :--- | :---: | :---: | :--- |
| **SemanticKITTI** | Baseline | 8.1 | 1.00× | 独立小矩阵乘，利用率低 |
| **SemanticKITTI** | Fixed Grouping | 8.7 | 0.87× | 吞吐微升，但固定分组补零过多反而变慢 |
| **SemanticKITTI** | **Adaptive Grouping** | **11.9** | **1.39×** | 兼顾高规则性与低冗余，端到端最快 |
| **nuScenes** | Baseline | 10.4 | 1.00× | 基线 |
| **nuScenes** | Fixed Grouping | **21.1** | 1.50× | TFLOP/s 最高，但包含大量冗余 Padding 计算 |
| **nuScenes** | **Adaptive Grouping** | 16.9 | **1.54×** | TFLOP/s 略低但有效计算占比高，**实测延迟最快** |

#### TorchSparse++：访存与计算重叠及隐式 GEMM 优化（Slides 112–113）

**TorchSparse++（Tang & Yang et al., MICRO 2023）** 进一步通过**稀疏内核生成器（Sparse Kernel Generator）**（Dense-to-Sparse 适配 + Static-to-Dynamic 适配）与**稀疏自动调优器（Sparse Autotuner）**（设计空间增强 + 基于分组的配置调优），实现访存与计算深度重叠。

![TorchSparse++ 整体架构（Sparse Kernel Generator 与 Sparse Autotuner）及其在 A100、RTX 3090、Orin、2080 Ti 等 8 个推理/训练平台上的几何平均速度对比](/assets/images/lec04_s112.png)

跨 8 个 GPU 推理与训练平台（A100、3090、Orin、2080 Ti、3090-TF32、1080 Ti-FP32、A100-train、2080 Ti-train）的几何平均相对速度（归一化至 TorchSparse++ = 1.00）：

| 框架 | A100 | 3090 | Orin | 2080 Ti | 3090-TF32 | 1080 Ti-FP32 | A100-train | 2080 Ti-train |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MinkowskiEngine | 0.34 | 0.25 | 0.19 | 0.30 | 0.29 | 0.45 | 0.22 | 0.21 |
| SpConv 1.2.1 (FP16) | 0.30 | 0.29 | 0.29 | 0.30 | 0.29 | 0.42 | — | 0.32 |
| TorchSparse (FP16) | 0.45 | 0.48 | 0.40 | 0.47 | 0.47 | 0.56 | 0.39 | 0.38 |
| SpConv 2.3.5 (FP16) | 0.60 | 0.73 | 0.80 | 0.72 | 0.72 | 0.73 | 0.86 | 0.75 |
| **TorchSparse++ (FP16)** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** |

此外，在隐式稀疏矩阵乘的分块掩码上，TorchSparse++ 引入 **行重排（Row Reordering）** 与 **列切分（Column Splitting）**，将示例中的冗余计算块从 Vanilla 的 **12** 依次降至 **10**（+Row Reordering）和 **8**（+Column Splitting）（Slide 113）。

#### PointAcc：面向 3D 点云稀疏卷积的硬件加速器（Slides 114–117）

**PointAcc（Efficient Point Cloud Accelerator，Lin et al., MICRO 2021）** 解决了稀疏卷积在硬件端构建映射表（Mapping Unit）的核心难题——摒弃硬件开销昂贵的随机哈希查表，创新地使用**归并排序（Merge Sort）求交集**来生成全部稀疏映射对：

- 假设输入点云坐标已排序：$P_0(1,1), P_1(2,2), P_2(2,4), P_3(3,2), P_4(4,3)$；输出点云坐标（stride = 1）同为 $Q_0(1,1), Q_1(2,2), Q_2(2,4), Q_3(3,2), Q_4(4,3)$；
- **针对卷积核权重 $W_{-1,-1}$**：将输入点云坐标整体平移 $+(1,1)$，得到保持有序的新序列：
  $$P_0(2,2), P_1(3,3), P_2(3,5), P_3(4,3), P_4(5,4)$$
  将平移后的输入序列与输出序列执行**归并排序（Merge Sort）**：
  $$(1,1)_{Q_0},\; \mathbf{(2,2)_{Q_1},\; (2,2)_{P_0}},\; (2,4)_{Q_2},\; (3,2)_{Q_3},\; (3,3)_{P_1},\; (3,5)_{P_2},\; \mathbf{(4,3)_{Q_4},\; (4,3)_{P_3}},\; (5,4)_{P_4}$$
  相邻相等坐标直接吐出交集映射：`(P0, Q1, W-1,-1)` 与 `(P3, Q4, W-1,-1)`；
- **针对卷积核权重 $W_{1,1}$**：将输入坐标平移 $+(-1,-1)$ 得 $(0,0), (1,1), (1,3), (2,1), (3,2)$，归并排序后立即得到交集映射 `(P1, Q0, W1,1)` 与 `(P4, Q3, W1,1)`。

在 PointNet、PointNet++ (c)/(ps)/(s)、DGCNN、F-PointNet++、MinkNet(i)/(o) 共 8 个典型 3D 点云基准模型上（Slide 117）：
- **速度提升**：相对 NVIDIA RTX 2080Ti 几何平均加速 **3.7×**（单模型最高达 8.3×），相对 Intel Xeon Skylake + TPU v3 与 Intel Xeon Gold 6130 CPU 取得数十倍至上百倍加速；
- **能效提升**：相对 RTX 2080Ti 实现约 **18×–22×** 的能耗节省，相对 CPU 与 TPU 平台实现超百倍至上千倍能效优势。

---

## 五、本讲总结、下讲预告与参考文献（Slides 118–119）

### 本讲总结与下讲预告

- **本讲核心内容**：
  1. 确定逐层剪枝比例的自动化方法（灵敏度分析、AMC 强化学习、NetAdapt 平台感知渐进剪枝）与剪枝后微调/迭代剪枝/正则化策略；
  2. 面向不同稀疏粒度的系统与硬件支持（EIE 非结构化权重+激活稀疏、NVIDIA Tensor Core 2:4 结构化权重稀疏、TorchSparse/TorchSparse++/PointAcc 3D 点云激活稀疏）。
- **下讲（Lecture 05：量化）预告**：
  - 现代计算机系统中的数值数据类型；
  - 神经网络量化的基本概念；
  - 常见神经网络量化方法。

### 参考文献（Slide 119）

1. *Learning Both Weights and Connections for Efficient Neural Network* [Han et al., NeurIPS 2015]
2. *Exploring the granularity of sparsity in convolutional neural networks* [Mao et al., CVPR-W]
3. *Learning Structured Sparsity in Deep Neural Networks* [Wen et al., NeurIPS 2016]
4. *Learning Efficient Convolutional Networks through Network Slimming* [Liu et al., ICCV 2017]
5. *A Systematic DNN Weight Pruning Framework using Alternating Direction Method of Multipliers* [Zhang et al., ECCV 2018]
6. *AMC: AutoML for Model Compression and Acceleration on Mobile Devices* [He et al., ECCV 2018]
7. *Accelerating Inference with Sparsity Using the NVIDIA Ampere Architecture and NVIDIA TensorRT*
8. *EIE: Efficient Inference Engine on Compressed Deep Neural Network* [Han et al., ISCA 2016]
9. *ESE: Efficient Speech Recognition Engine with Sparse LSTM on FPGA* [Han et al., FPGA 2017]
10. *Block Sparse Format* [NVIDIA, 2021]
11. *Accelerating Sparse Deep Neural Networks* [Mishra et al., arXiv 2021]
