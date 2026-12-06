在 Lecture 03 中，我们已经解决了“剪枝是什么、按什么粒度剪、按什么准则挑权重”三个基础问题。但在真实 AI 系统落地时，工程师很快会撞上三堵硬墙：**各层稀疏度怎么配才能逼近帕累托前沿？高稀疏剪枝后为什么精度会雪崩、怎样通过迭代微调与权重回退找回精度？以及最关键的——纸面上剪掉 80% 的 FLOPs，为什么在 GPU 上反而变慢？**

本精学版深度拆解 Lecture 04 的全部核心机制，在原讲义基础上完整展开：**逐层灵敏度分析的二阶误差与耦合失效推导**、**AMC 强化学习自动剪枝的 MDP 与奖励函数设计**、**迭代剪枝与彩票假说（Lottery Ticket Hypothesis）的理论与工程联系**、**CSR/CSC/EIE 稀疏存储格式的比特级盈亏平衡推导**、**NVIDIA 2:4 Sparse Tensor Core 硬件 4:2 MUX 执行流水线与 Roofline 分析**，以及 **TorchSparse++ / PointAcc 3D 激活稀疏加速原理**。

<div class="callout" markdown="1">
**全栈位置与学习地图**：Lecture 04 是 MIT 6.5940 **剪枝与稀疏化**模块的收官与系统落地章——它把算法层的 $L_0$ 稀疏约束一路贯通到 **片上 SRAM 编码（EIE）**、**GPU Tensor Core 硬件指令（NVIDIA 2:4）** 与 **3D 点云内核编译（TorchSparse++）**。同时，本讲中 EIE 首创的 **W4A16（4-bit 权重存储、16-bit 解码计算）** 思想，直接构成了后续 Lecture 05–06（量化）与 Lecture 13（AWQ/GPTQ 大模型低比特推理）的硬件先声。
</div>

![神经网络剪枝学术研究演进与 NVIDIA A100 2:4 结构化稀疏 Tensor Core 落地示意图：从 1989 年 Optimal Brain Damage 到 2015–2016 年 Deep Compression / EIE，再到工业界 GPU 原生 2× 峰值算力支持](/assets/images/lec04_s03.png)

---

## 一、逐层灵敏度分析：为什么“均匀剪枝”次优，而“孤立灵敏度”仍有盲区？

### 1.1 非均匀剪枝的二阶泰勒数学本质

对已收敛网络的第 $i$ 层权重 $W_i$ 施加剪枝扰动 $\Delta W_i$（被剪权重的 $\Delta w = -w$，其余为 $0$），由于收敛点附近一阶梯度 $\nabla_{W_i} L \approx 0$，损失增量由二阶 Hessian 矩阵主导：

$$\Delta L_i \approx \frac{1}{2} \Delta W_i^\top H_i \Delta W_i \approx \frac{1}{2} \sum_{j \in \mathcal{P}_i} h_{i,jj} w_{i,j}^2$$

其中 $h_{i,jj} = \frac{\partial^2 L}{\partial w_{i,j}^2}$ 反映该层局部损失曲面的曲率（即**灵敏度**），$\mathcal{P}_i$ 为被置零的参数集合。从这个二阶近似可直接看出两类典型高敏感层为何不能用统一比例裁剪：

1. **第一层（Input Conv）与最后一层（Classifier Head）**：通道数少、信息瓶颈窄、直接耦合输入像素分布或最终 Logits，对应 Hessian 特征值 $h_{i,jj}$ 极大，剪去 30% 即可引发精度断崖；
2. **$1 \times 1$ 点卷积（Pointwise Conv）**：相较 $3 \times 3$ 空间卷积没有局部像素平滑冗余，每个权重都直接承担跨通道特征混洗，因此对通道/元素剪枝远比 $3 \times 3$ 卷积敏感。

### 1.2 灵敏度分析流程与复杂度

逐层灵敏度分析（Sensitivity Analysis）固定其余 $L-1$ 层不动，逐层 $L_i$ 扫描稀疏度网格 $r \in \{0.1, 0.2, \dots, 0.9\}$ 并记录验证集精度退化 $\Delta \text{Acc}_i^r$：

- **扫描开销**：若网络有 $L$ 层、每层测试 $K$ 个剪枝率，仅需 $O(L \cdot K)$ 次验证集前向推理（无需训练），速度极快；
- **阈值映射**：给定统一允许退化阈值 $T$，令每层取最大满足 $\Delta \text{Acc}_i^{r_i} \le T$ 的剪枝率 $r_i(T)$，通过二分搜索调节 $T$ 使得整网参数量满足 $\sum_i (1 - r_i(T)) |W_i| \le N$。

### 1.3 致命盲区：忽略层间耦合（Inter-layer Interaction）

灵敏度分析隐含了**可加性独立假设**：$\Delta L_{\text{total}}(r_1, \dots, r_L) \approx \sum_{i=1}^L \Delta L_i(r_i)$。但在深度前馈/残差网络中，前层输出激活误差会沿深度链式传递并放大：

$$\hat{a}_{i} = \sigma\big((W_i + \Delta W_i)(a_{i-1} + \delta a_{i-1})\big)$$

展开后存在显著的**交叉二阶项 $\Delta W_i \cdot \delta a_{i-1}$** 以及多层的乘性协变量偏移 $\prod_{i=1}^L (1 + \epsilon_i)$。当同时对全部层施加灵敏度分析给出的 $(r_1, \dots, r_L)$ 时，实际整网精度退化往往远大于单层退化之和；反之，在残差支路等存在互补冗余的结构中，联合分配往往能压出比孤立阈值高得多的压缩率。

---

## 二、自动剪枝比例搜索：AMC（RL）与 NetAdapt（贪心平台感知）

要打破手工调参与孤立灵敏度分析的局限，必须把**层间耦合**和**真实硬件延迟**引入搜索闭环。Lecture 04 介绍了两种最具代表性的自动化范式：**AMC** 与 **NetAdapt**。

![AMC（AutoML for Model Compression）强化学习框架：DDPG 智能体按层序接收状态嵌入 s_t 并输出连续剪枝比例 a_t，结合 Canziani et al. (2016) 的精度与对数计算量关系构造奖励函数](/assets/images/lec04_s30.png)

### 2.1 AMC 的 MDP 建模与 DDPG 工程细节

AMC（He et al., ECCV 2018）将整网 $L$ 层的稀疏度分配视作一个长度为 $L$ 步的有限时域马尔可夫决策过程（MDP）：

1. **状态空间 $s_t \in \mathbb{R}^{11}$**：包含第 $t$ 层的层号 $t$、输入/输出通道数 $(c_{\text{in}}, c_{\text{out}})$、特征图尺寸 $(H, W)$、卷积核尺寸与步长 $(k, s)$、本层 FLOPs、前 $t-1$ 层已削减 FLOPs（`reduced`）、后续剩余层的总 FLOPs（`rest`）以及上一层采取的动作 $a_{t-1}$。把 `reduced` 与 `rest` 编入状态是关键——它让智能体具备**全局预算感知能力**；
2. **连续动作空间 $a_t \in [0, 1)$ 与 DDPG 智能体**：
   - 若将剪枝率离散化（如按 1% 分桶），搜索空间达 $100^L$，且离散动作会丢失“0.51 比 0.50 更接近”的有序几何信息；
   - 因此 AMC 采用 **DDPG（Deep Deterministic Policy Gradient）**——一种离线策略（off-policy）Actor–Critic 算法：Actor 网络 $\mu(s_t \mid \theta^\mu)$ 直接输出确定性连续动作 $a_t$，Critic 网络 $Q(s_t, a_t \mid \theta^Q)$ 估计最终回报，并通过回放缓冲区（Replay Buffer）极大提升样本效率（每次环境 rollout 只需几百次评估即可收敛）；
3. **为何在精确预算约束下通过“动作截断（Action Bounding）”而非单纯 $-\infty$ 惩罚？**
   - 在硬预算模式（如压缩至 50% FLOPs）下，如果前几层动作过于保守，最后几层即使全部剪光也无法满足预算，直接给 $R = -\infty$ 会导致稀疏奖励难以探索。
   - AMC 工程上对每层动作 $a_t$ 动态施加可行域界限 $[a_{\min,t}, a_{\max,t}]$：确保即使后续所有层均按最大允许比例裁剪，整网也一定满足目标 FLOPs/延迟上限，从而把奖励平滑地集中到 $R = -\text{Error}$ 上；
4. **奖励函数 $R = -\text{Error} \cdot \log(\text{FLOP})$ 的数学动机**：
   - Slide 30 右上角引用了 Canziani et al. (2016) 的经典统计规律：ImageNet 模型的 Top-1 精度大致与计算量的对数呈线性关系，即 $\text{Acc} \propto \log(\text{FLOP})$，等价于 $\text{Error} \propto \text{const} - \alpha \log(\text{FLOP})$；
   - 若直接用 $-\text{Error} \cdot \text{FLOP}$，FLOP 的线性变化幅度远大于 Error，策略会极端追求压低 FLOP 而崩溃精度；取对数 $\log(\text{FLOP})$ 后，计算量翻倍与几个百分点的精度变化处于同一敏感尺度，使 DDPG 能够稳定探索高精度–低延迟的帕累托前沿；
5. **硬件延迟查表（Latency LUT）**：由于移动端 GPU/CPU 的算子耗时受 Cache、内存布局与核函数调度影响，**50% FLOPs 并不等于 50% Latency**（见 MobileNet 表：AMC 50% FLOPs 耗时 64.4 ms，而直接针对实测时间优化的 AMC 50% Time 将延迟压至 59.7 ms，达到真正的 **2.0× 端到端加速**）。预建逐层 `(Cin, Cout, H, W) -> latency_ms` 的 LUT 后，无需每次推理上真机即可秒级估算整网延迟。

### 2.2 三种逐层剪枝率分配方法横向对比

| 维度 | 逐层灵敏度分析 | AMC（He et al., ECCV 2018） | NetAdapt（Yang et al., ECCV 2018） |
| :--- | :--- | :--- | :--- |
| **搜索范式** | 静态启发式扫描 + 统一阈值 $T$ | 强化学习（DDPG 连续动作 Actor–Critic） | 基于规则的渐进贪心搜索（每步降 $\Delta R$） |
| **是否建模层间耦合** | 否（各层孤立评估） | **是**（按序决策，整网终端奖励反馈） | **是**（逐轮累积剪枝 + 短期微调耦合评估） |
| **评估阶段是否微调** | 否 | 否（仅在搜索结束后统一微调，搜索极快） | **是**（每轮每层候选均做 10k 步短期微调） |
| **硬件感知方式** | 通常按参数/FLOPs | 支持 FLOPs 或预建 **Latency LUT** | 支持实测延迟/能耗 **LUT** |
| **产出形态** | 单一目标模型 | 单一目标模型（或按权重多次运行） | 单次运行自然产出**多档位模型族**（`#models = #iters`） |
| **主要开销与局限** | 极快但次优 | 搜索快（数小时），但未含评估期微调，通道剪枝后仍需长微调恢复 | 精度极高且稳定，但每轮需做 $L$ 次短期微调，总算力开销较大 |

---

## 三、迭代剪枝微调、正则化动力学与彩票假说（Lottery Ticket Hypothesis）

### 3.1 为什么“迭代剪枝 + 微调”能将 AlexNet 压缩率从 5× 推高到 9×？

从损失地形（Loss Landscape）角度看，一次性把 89% 的权重直接置零，相当于在参数空间中做一次巨大的正交投影跳跃——模型会被瞬间抛离原始平坦极小值盆地（basin of attraction），即便后续微调也难以跨越高维鞍点重新回到低损失区域。

而**迭代剪枝（Iterative Pruning，Han et al., NeurIPS 2015）**将单次大跳分解为多次小步投影 + 局部松弛（$30\% \to \text{微调} \to 50\% \to \text{微调} \to 70\% \to \dots \to 89\%$）。现代框架常进一步采用 **三次多项式稀疏度调度（Cubic Sparsity Schedule，Zhu & Gupta 2018）**：

$$s_t = s_f + (s_i - s_f)\left(1 - \frac{t - t_0}{n \Delta t}\right)^3, \quad t \in \{t_0, t_0+\Delta t, \dots, t_0+n\Delta t\}$$

前期的稀疏度递增较快（快速剥离明显冗余权重），后期递增极缓（高稀疏阶段给幸存连接留出充分的梯度重分配时间）。同时，微调学习率必须设为原始初始学习率的 **$1/10\text{–}1/100$**，以防大步长破坏已学好的稀疏拓扑表征。

### 3.2 $L_1$ 与 $L_2$ 正则化的梯度动力学对比

在微调或稀疏诱导训练中，$L_1$ 与 $L_2$ 正则项对单个权重 $w$ 施加的梯度更新截然不同：

| 正则化类型 | 惩罚项 | 梯度修正项（乘以学习率 $\eta$） | 权重分布效应 | 剪枝场景最佳实践 |
| :--- | :---: | :---: | :--- | :--- |
| **$L_1$ 正则** | $\lambda |w|$ | $-\eta \lambda \operatorname{sign}(w)$（恒定步长向 0 拉动） | 强迫小权重**精确归零**（软阈值效应），但对大权重亦施加恒定衰减 | **Network Slimming**：施加于 BatchNorm 缩放因子 $\gamma$（smooth-$L_1$）筛选冗余通道 |
| **$L_2$ 正则** | $\frac{\lambda}{2} w^2$ | $-\eta \lambda w$（按比例衰减） | 权重越小衰减越慢、权重越大抑制越强，保持平滑高斯分布 | **细粒度迭代剪枝（Han NeurIPS'15）**：在微调恢复期，**$L_2$ 精度优于 $L_1$**，避免大权重被过度侵蚀 |

> **工程直觉**：在 Han et al. (NeurIPS 2015) 的消融实验中，直接在迭代剪枝前用 $L_1$ 虽能得到更多接近 0 的权重，但**剪枝后的微调阶段使用 $L_2$ 往往取得更高最终精度**——因为被选中的稀疏掩码已经锁定了零元素，幸存的非零权重需要健康的大幅值来补偿被删连接的表达能力，而 $L_1$ 会持续以恒定斜率削弱幸存权重。

### 3.3 深度延伸：彩票假说（The Lottery Ticket Hypothesis）

Han et al. (NeurIPS 2015) 在“训练 $\to$ 剪枝 $\to$ 微调”中发现了一个耐人寻味的现象：**如果把剪枝后的稀疏架构（掩码 $m$）随机重新初始化权重再从头训练，其精度远低于直接微调继承权重的结果。** 这一直觉在 2019 年被 MIT 的 Frankle & Carbin（ICLR 2019 最佳论文）系统提炼为著名的**彩票假说（Lottery Ticket Hypothesis, LTH）**：

> **彩票假说形式化陈述**：一个随机初始化的密集神经网络 $f(x; \theta_0)$ 中，必然包含一个极小的子网络（**中奖彩票 Winning Ticket**）$f(x; m \odot \theta_0)$（其中 $m \in \{0, 1\}^{|\theta|}$ 为二值稀疏掩码，$\|m\|_0 \ll |\theta|$）。当该子网络**保持其原始初始化 $\theta_0$** 独立从头训练至多相同迭代步数时，能够达到与原密集网络相当甚至更高的测试精度。

#### 迭代幅值剪枝与权重回退（IMP with Weight Rewinding）

寻找中奖彩票的标准算法是**带权重回退的迭代幅值剪枝（Iterative Magnitude Pruning, IMP）**：

1. 随机初始化密集网络参数 $\theta_0$，初始化全 1 掩码 $m = \mathbf{1}$；
2. 训练网络 $T$ 步至 $\theta_T$；
3. 按幅值 $|m \odot \theta_T|$ 剪去当前剩余权重中最小的 $p\%$（例如 $p = 20\%$），更新掩码 $m$；
4. **关键区别——权重回退（Rewinding）**：将幸存权重**重置回原始初始化 $\theta_0$**（而非继续从 $\theta_T$ 微调，也不是重新随机采样 $\theta_0'$），回到步骤 2 重复迭代。

#### 规模化修正：晚期回退（Late Rewinding）与线性模式连通性

在 LeNet / CIFAR-10 VGG 等小网络上，回退至第 0 步 $\theta_0$ 即可稳定找到 10%–20% 密度的中奖彩票；但在 **ResNet-50 / ImageNet** 或 Transformer 等大模型上，直接回退至 $\theta_0$ 会因训练初期梯度噪声剧烈而失败。Frankle et al. (ICML 2020) 随后证明，只要将权重回退至**训练极早期（warmup 后第 $k$ 步，约总训练量的 0.5%–5%）的检查点 $\theta_k$**，即可在大模型上稳定恢复中奖彩票。其背后的几何机制是**线性模式连通性（Linear Mode Connectivity, LMC）**：经过极短 warmup 后，SGD 噪声已不再改变模型落入的损失盆地，掩码 $m$ 与该盆地下的参数轨迹 $\theta_k$ 实现了拓扑锁定。

| 训练范式 | 稀疏拓扑（掩码 $m$） | 幸存权重起点 | 精度表现（高稀疏度） | 工程意义 |
| :--- | :--- | :--- | :--- | :--- |
| **随机重初始化重训** | 来自剪枝后网络 | 重新采样 $\theta_0' \neq \theta_0$ | 显著下降 | 说明仅靠稀疏拓扑不足以轻易从头优化 |
| **迭代剪枝 + 微调（Han'15）** | 逐轮递增稀疏掩码 | 继承当前已收敛权重 $\theta_T$ | **极高（工业推理部署首选）** | 无需从头再训，收敛快、成本最低 |
| **彩票假说 IMP（Frankle'19/20）** | 逐轮递增稀疏掩码 | 回退至 $\theta_0$ 或早期 $\theta_k$ | 极高（可从极早期独立训练） | 揭示过参数化的本质是为提供海量“中奖子网组合”，启发了动态稀疏训练（RigL） |

---

## 四、稀疏存储格式的比特级盈亏平衡推导与 EIE 微架构剖析

把权重矩阵中 50% 的元素置零后，若仍按密集矩阵存储，内存占用与访存带宽下降为 **0%**。要真正省下显存和片上 SRAM，必须采用稀疏压缩格式——但**索引元数据本身也要占空间**！下面我们做严格的比特级盈亏平衡（Break-Even）推导。

### 4.1 主流稀疏存储格式与比特开销公式

设权重矩阵 $W \in \mathbb{R}^{M \times N}$，非零元素密度为 $d \in (0, 1]$（即稀疏度 $s = 1 - d$），非零元素总数为 $\text{nnz} = d M N$；每个权重值占 $b_w$ bit，每个绝对索引/指针占 $b_{\text{idx}}$ bit（通常为 16 bit 或 32 bit）：

1. **密集存储（Dense）**：
   $$B_{\text{Dense}} = M N \cdot b_w$$
2. **坐标格式（COO, Coordinate List）**：每个非零元存 `(val, row_idx, col_idx)`：
   $$B_{\text{COO}} = \text{nnz} \cdot (b_w + 2 b_{\text{idx}})$$
3. **压缩稀疏行（CSR）**：存 `values`（$\text{nnz}$ 个）、`col_indices`（$\text{nnz}$ 个）、`row_ptr`（$M + 1$ 个）：
   $$B_{\text{CSR}} = \text{nnz} \cdot (b_w + b_{\text{idx}}) + (M + 1) b_{\text{ptr}}$$
4. **压缩稀疏列（CSC）**：存 `values`（$\text{nnz}$ 个）、`row_indices`（$\text{nnz}$ 个）、`col_ptr`（$N + 1$ 个）：
   $$B_{\text{CSC}} = \text{nnz} \cdot (b_w + b_{\text{idx}}) + (N + 1) b_{\text{ptr}}$$
5. **位掩码格式（Bitmask / Bitmap）**：每个位置 1 bit 指示是否非零，加紧致存放的非零值：
   $$B_{\text{Bitmap}} = M N \cdot 1 + \text{nnz} \cdot b_w$$
6. **EIE 相对索引 CSC 格式（Han et al., ISCA 2016）**：4-bit 码本权重（$b_w = 4$）+ 4-bit 相对零游程索引（$b_{\text{rel}} = 4$，连续超过 15 个零时插入一个值为 0 的填充项，极高稀疏下略微增加有效 $\text{nnz}'$）+ 16-bit 列指针：
   $$B_{\text{EIE-CSC}} = \text{nnz}' \cdot (4 + 4) + (N + 1) \cdot 16$$

### 4.2 精确盈亏平衡密度 $d^*$ 与稀疏度 $s^*$ 推导

忽略大矩阵下的指针边界项（$M, N \ll M N$），当稀疏格式总比特数等于密集格式 $B_{\text{Sparse}} = B_{\text{Dense}}$ 时，解得**盈亏平衡密度上限 $d^*$**（只有当实际密度 $d < d^*$，即稀疏度 $s > s^* = 1 - d^*$ 时，稀疏存储才真正省内存）：

$$d^*_{\text{CSR/CSC}} = \frac{b_w}{b_w + b_{\text{idx}}}, \qquad s^*_{\text{CSR/CSC}} = 1 - d^*_{\text{CSR/CSC}} = \frac{b_{\text{idx}}}{b_w + b_{\text{idx}}}$$

$$d^*_{\text{COO}} = \frac{b_w}{b_w + 2 b_{\text{idx}}}, \qquad d^*_{\text{Bitmap}} = 1 - \frac{1}{b_w} \implies s^*_{\text{Bitmap}} = \frac{1}{b_w}$$

将常见权重精度与索引位宽代入计算，得到极具工程指导意义的**存储盈亏平衡表**：

| 权重精度 $b_w$ | CSR/CSC（16-bit 索引）<br>盈亏平衡稀疏度 $s^*$ | CSR/CSC（32-bit 索引）<br>盈亏平衡稀疏度 $s^*$ | Bitmask（1-bit/元）<br>盈亏平衡稀疏度 $s^*$ | EIE 相对 CSC（4-bit 索引）<br>相对同位宽密集 $s^*$ |
| :--- | :---: | :---: | :---: | :---: |
| **FP32（32 bit）** | $33.3\%$（$d^*=0.667$） | $50.0\%$（$d^*=0.500$） | $3.1\%$ | $11.1\%$ |
| **FP16（16 bit）** | $50.0\%$（$d^*=0.500$） | $66.7\%$（$d^*=0.333$） | $6.25\%$ | $20.0\%$ |
| **INT8（8 bit）** | $66.7\%$（$d^*=0.333$） | $80.0\%$（$d^*=0.200$） | $12.5\%$ | $33.3\%$ |
| **INT4（4 bit）** | **$80.0\%$**（$d^*=0.200$） | **$88.9\%$**（$d^*=0.111$） | **$25.0\%$** | **$50.0\%$**（$d^*=0.500$） |

<div class="callout" markdown="1">
**关键系统洞见**：从上表可见，**权重比特数越低，标准 CSR/CSC 的索引税就越沉重！** 对 INT4 权重，若用 16-bit 绝对索引，模型必须剪掉超过 **80%** 才能刚刚打平密集 INT4 的存储体积；而 EIE 通过 **4-bit 相对索引（Relative Index）** 将盈亏平衡稀疏度硬生生压回 **50%**——这正是 Slide 80 强调“EIE 证明专用硬件在高达 50% 密度时仍能使稀疏计算具备成本效益”的底层数学根源！
</div>

### 4.3 为什么 EIE 选择 CSC 而非 CSR？双稀疏外积数据流图解

![传统“训练-推理”低效路径与韩松团队“训练-模型压缩-压缩域加速推理”全栈范式对比](/assets/images/lec04_s59.png)

在执行全连接层 $\vec{b} = W \vec{a}$ 时，若将 $W$ 按 **CSR（按行）** 存储，计算每个输出 $b_i = \sum_j w_{i,j} a_j$ 需要逐个取非零权重 $w_{i,j}$ 再去随机查 $a_j$——即便 $a_j = 0$，依然需要先读出 $w_{i,j}$ 才能发现乘数为零，**无法跳过激活零导致的权重访存**。

EIE 巧妙地改用 **按行交错切分 + 列优先（CSC）存储**，把矩阵-向量乘改写为**列缩放累加（外积形式）**：

$$\vec{b} = \sum_{j:\; a_j \neq 0} a_j \cdot W_{:, j}$$

只要中央控制器通过前导非零检测（LNZD）跳过所有 $a_j = 0$ 的列，只广播非零激活对 `(a_j, j)`，每个 PE 就直接索引到其本地负责的**第 $j$ 列稀疏权重切片**，彻底实现 **$0 \times A = 0$ 与 $W \times 0 = 0$ 双重跳过（既省能耗又省周期）**！

```text
                       Central Control Unit (CCU)
                     [ LNZD: 跳过 a0=0, a2=0，仅广播 (a1, 1), (a3, 3) ]
                                  │
                 ┌────────────────┼────────────────┬────────────────┐
                 ▼                ▼                ▼                ▼
         ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
         │ PE0 (Row 0,4)│ │ PE1 (Row 1,5)│ │ PE2 (Row 2,6)│ │ PE3 (Row 3,7)│
         └──────┬───────┘ └──────────────┘ └──────────────┘ └──────────────┘
                │
   单 PE 内部流水线（对应 Slides 68–74）：
   (a_j, j) ──▶ [ Act Queue FIFO ]  ◀── 吸收不同 PE 在同一列非零元数量不均造成的负载失衡
                       │
                       ▼
          [ Even / Odd Ptr SRAM Banks ] ──▶ 单周期同时读出 ptr[j] 与 ptr[j+1]（列起止地址）
                       │
                       ▼
          [ Sparse Matrix SRAM (CSC) ]  ──▶ 流式吐出该列非零对 (4-bit CodeIdx, 4-bit RelIdx)
                 │                  │
                 ▼                  ▼
       [ 4b→16b Weight LUT ]  [ Addr Accumulator ] ──▶ 累加 RelIdx 得绝对行号 abs_row
                 │                  │
                 └────────┬─────────┘
                          ▼
               [ 16-bit MAC + Bypass ] ◀──▶ [ Dest Act Regs / Act SRAM ]
                          │
                          ▼ (列遍历结束)
                 [ ReLU + 非零检测 ] ──▶ 写回 Src Act Regs，供下一层 LNZD 广播
```

**历史回响（Slide 80）**：EIE 在 2016 年确立的 **W4A16（4-bit 权重量化存储 $\to$ 片上解码为 16-bit 乘加）** 与 **面向 FC/GEMV 层极致优化访存** 两大设计，在 2023–2026 年的 **LLM 推理（Decode 阶段完全受限于权重访存的 GEMV）** 中以 **GPTQ、AWQ、llama.cpp、MLC LLM** 的形式全面重生；而 EIE 难以扩展到大规模 SIMD 阵列的短板，则直接催生了下一节的 NVIDIA 2:4 结构化稀疏。

---

## 五、NVIDIA 2:4 Sparse Tensor Core 硬件微架构与 Roofline 分析

非结构化细粒度稀疏（如 EIE）在专用单 PE 标量流水线上游刃有余，但映射到 GPU Tensor Core 这类宽 SIMD/脉动矩阵乘单元时，不规则索引会导致严重的线程束分化（Warp Divergence）、共享内存 Bank Conflict 与加载负载失衡。NVIDIA Ampere（A100）及 Hopper/Blackwell 架构通过 **2:4 细粒度结构化稀疏**在算法自由度与硬件规则性之间找到了黄金平衡点。

### 5.1 2:4 组合数学、元数据编码与精确存储节省

在权重矩阵 $W \in \mathbb{R}^{M \times K}$ 沿归约维 $K$ 切分的每组连续 **4 个元素**中，强制要求**至多 2 个非零**（恰好 50% 稀疏度）：

- **组合自由度**：每 4 个元素选 2 个非零，共有 $\binom{4}{2} = 6$ 种合法位置模式：`{0,1}, {0,2}, {0,3}, {1,2}, {1,3}, {2,3}`；
- **2-bit 索引编码**：每个保留下来的非零元素用 **2 bit**（编码 `00/01/10/11`）记录其原始槽位 $0, 1, 2, 3$，每组 2 个非零元素共需 **$2 \times 2 = 4$ bit 元数据**（4 bit 可表达 16 种状态，足以覆盖全部 6 种合法组合，且硬件解码极其简单，无需复杂查表即可直接驱动 4 选 1 多路复用器）；
- **精确内存压缩比公式**：设权重位宽为 $b_w$ bit，每 4 元素组密集占用 $4 b_w$ bit，2:4 压缩后占用 $2 b_w + 4$ bit，则**存储节省比例**与**压缩比**为：

$$\text{Storage Saving} = 1 - \frac{2 b_w + 4}{4 b_w} = \frac{1}{2} - \frac{1}{b_w}, \qquad \text{Compression Ratio} = \frac{4 b_w}{2 b_w + 4}$$

代入主流 Tensor Core 精度：
- **FP16 / BF16（$b_w = 16$）**：每 4 个元素由 64 bit 压至 $32 + 4 = 36$ bit，**节省 43.75% 显存**（压缩比 **$1.78\times$**）；
- **INT8 / FP8（$b_w = 8$）**：每 4 个元素由 32 bit 压至 $16 + 4 = 20$ bit，**节省 37.50% 显存**（压缩比 **$1.60\times$**）。

### 5.2 硬件 4:2 MUX 选择器与 `mma.sp` 执行数据流

```text
  稀疏压缩矩阵 A (M × K/2)                   密集激活矩阵 B (K × N)
  ┌─────────────────────────┐                ┌─────────────────────────┐
  │ 紧致非零值: [w0, w2]    │                │ 连续 4 元素: [b0,b1,b2,b3]│
  │ 2-bit 索引: [00, 10]    │                └────────────┬────────────┘
  └──────┬───────────┬──────┘                             │
         │           │ 2-bit 元数据直接控制选择线         ▼
         │           └────────────────────────▶ ┌─────────────────────┐
         │                                      │ 硬件 4:2 MUX Crossbar│
         │                                      │ (2 组 4-to-1 MUX)   │
         │                                      └─────────┬───────────┘
         │                                                │ 仅选出匹配项 [b0, b2]
         ▼                                                ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │        NVIDIA Sparse Tensor Core (例: mma.sp.sync.m16n8k32)         │
  │   单指令周期吞吐 2× 等效 K 维：原本 K=16 的硬件乘加阵列，             │
  │   现用相同数量 MAC 单元直接完成逻辑 K=32 的稀疏点积累加！              │
  └──────────────────────────────────┬──────────────────────────────────┘
                                     ▼
                         密集累加输出矩阵 C (M × N)
```

**硬件微架构为什么能做到近乎零额外面积开销？**
1. **严格确定性负载均衡**：每 4 个权重里**恰好** 2 个非零，所有 Warp、所有 Tensor Core 通道的归约长度完全一致（均从 $K$ 折半为 $K/2$），彻底消灭控制流分化与 FIFO 缓冲开销；
2. **极简 4:2 选择器**：仅在激活矩阵 $B$ 进入 MAC 阵列的寄存器通道前端插入两组 4 选 1 多路选择器，面积与功耗远小于乘法器本身；
3. **固定节拍寄存器布局**：压缩后 $A$ 的访存与 `ldmatrix` 完全对齐，无需任何间接指针跳转。

### 5.3 Roofline 视角：为什么大 GEMM 逼近 2.0×，而 BERT 实测是 1.5×？

对 $M \times N \times K$ 的 FP16 GEMM（设 $b_w = 2\text{ B}$）：
- **密集计算强度（Arithmetic Intensity）**：
  $$I_{\text{dense}} = \frac{2 M N K}{2(MK + KN + MN)}$$
- **2:4 稀疏计算强度**（矩阵 $A$ 字节数降至原来的 $0.5625\times$，但 $B$ 与 $C$ 仍需完整读写，且等效计算量算作 $2 M N K$ 或实际 MAC 折半为 $M N K$）：
  - **计算受限区（Compute-Bound，大 $M, N, K$，如 Slide 87 中 $M=N=10240$）**：瓶颈在 Tensor Core 乘加吞吐，实际 MAC 减半，因此 cuSPARSELt 实测加速比随 $K$ 增大一路逼近 **$1.9\times\text{–}2.0\times$**；
  - **访存受限区（Memory-Bound，小 Batch 或小 $M$，如 BERT 推理或 LLM Decode）**：当 $N$（Batch × SeqLen）很小时，读取矩阵 $A$ 的权重带宽占主导，此时加速比上限由权重读取压缩比封顶（FP16 最高 $1.78\times$，INT8 最高 $1.60\times$），再叠加 LayerNorm、Softmax、Residual Add 等非 GEMM 算子的阿姆达尔定律拖累，端到端实测加速比落在 **$1.3\times\text{–}1.5\times$**（正是 Slide 3 中 A100 BERT 实测 1.5× 的物理原因）。

**NVIDIA 2:4 ASP（Automatic Sparsity）三步训练法**：
1. 正常训练密集网络至收敛；
2. 按每 4 元素组内幅值保留最大的 2 个权重，生成永久 2:4 二值掩码；
3. 使用与原训练相同的超参数与微调流程重训练幸存权重——如 Slide 87 的 20 个 Vision 网络基准所示，FP16 与 INT8 下均可实现**零精度损失甚至微幅精度上升**（轻微正则化效应）。

---

## 六、3D 点云激活稀疏：TorchSparse / TorchSparse++ 与 PointAcc 系统深度剖析

与图像 2D 密集张量不同，自动驾驶 LiDAR 点云与 AR 空间重建的 3D 体素网格只有约 **0.01%** 的非零占据率（99.99% 是空白物理空间）。

![常规卷积与子流形稀疏卷积对比：常规卷积会让稀疏点云特征在逐层滑动中急剧膨胀，而子流形稀疏卷积将输出点集锁定在输入活跃坐标上，保持 ~0.01% 的极度空间稀疏](/assets/images/lec04_s90.png)

### 6.1 子流形稀疏卷积为何杜绝“稀疏膨胀”？

在三维空间执行标准 $3 \times 3 \times 3$ 卷积时，只要 $3^3 = 27$ 邻域内存在任意 1 个活跃点，输出中心就会变为非零。经过 $L$ 层标准 $3\times 3\times 3$ 卷积，单点的非零支撑集半径按 $L$ 线性扩张，体积按 $(2L + 1)^3$ **立方级膨胀**（3 层后单点膨胀为 $7^3 = 343$ 个体素，稀疏性瞬间瓦解）。

**子流形稀疏卷积（Submanifold Sparse Convolution, Graham BMVC 2015）** 施加几何约束：$\mathcal{C}_{\text{out}} = \mathcal{C}_{\text{in}}$（仅在输入本身活跃的坐标上产生输出），计算严格限定在由映射表 $\mathcal{M}_k = \{(p, q) \mid \mathbf{x}_q = \mathbf{x}_p - \boldsymbol{\delta}_k,\; p \in \mathcal{C}_{\text{in}},\; q \in \mathcal{C}_{\text{out}}\}$ 指定的有效对上：

$$f_{\text{out}}[q] = \sum_{k \in \mathcal{K}} \sum_{(p, q) \in \mathcal{M}_k} f_{\text{in}}[p] \cdot W_k$$

### 6.2 TorchSparse 的“以计算换规则性”量化权衡与 TorchSparse++ 内核演进

在 GPU 上执行稀疏卷积时，传统基线（如早期的 MinkowskiEngine / SpConv）为 27 个卷积核偏移分别发起 27 次 `Gather -> GEMM -> Scatter`。除中心偏移 $W_{0,0,0}$ 包含全部活跃点外，其余 26 个偏移的映射规模 $N_k = |\mathcal{M}_k|$ 差异悬殊且极小，导致两个致命瓶颈：
1. **GPU SM 算力严重空转**（小矩阵乘无法填满 Tensor Core Wave）；
2. **Gather / Scatter 占总耗时 40%–50%**（极不规则的显存随机访问）。

**TorchSparse（MLSys 2022）** 将除中心外的 26 个偏移按映射大小 $N_k$ 聚为 $G$ 组，每组 $g$ 内按组内最大长度 $N_{\max, g} = \max_{k \in g} N_k$ 补零，合并为一次 **Batched Matrix Multiplication（BMM）**。设总有效映射数为 $N_{\text{valid}} = \sum_k N_k$，引入的**相对冗余计算比例**为：

$$\text{Padding Overhead}(G) = \frac{\sum_{g=1}^G \sum_{k \in g} (N_{\max, g} - N_k)}{\sum_k N_k}$$

- 当 $G = 26$（不分组）：$\text{Padding} = 0$，但 GPU 发射开销与小 GEMM 低利用率最差；
- 当 $G = 1$（全量固定分组）：规则性拉满，但在 **nuScenes** 等长尾分布数据集上，$\text{Padding}$ 可超过 100%——这精确解释了 Slide 111 中的反直觉现象：**Fixed Grouping 跑出了高达 21.1 TFLOP/s 的表观峰值吞吐，端到端速度（1.50×）却输给了表观仅 16.9 TFLOP/s 的 Adaptive Grouping（1.54×）！** 因为前者多出来的 TFLOP/s 全花在了无意义的 Padding 补零乘法上。

![TorchSparse++ 整体系统框架（Sparse Kernel Generator + Sparse Autotuner）与 8 个 GPU 推理/训练平台的归一化几何平均速度对比](/assets/images/lec04_s112.png)

**TorchSparse++（MICRO 2023）** 进一步打破显式 `Gather -> GEMM -> Scatter` 的三段式访存壁垒，转向**隐式稀疏 GEMM（Implicit GEMM）** 并融合计算与访存重叠：
- **行重排（Row Reordering）**：将具有相似非零偏移掩码模式（Bitmask）的活跃点聚到同一个 GEMM Tile 行块内；
- **列切分（Column Splitting）**：按偏移维度拆分掩码块，避免整行因单个偏移活跃而被迫对其他空偏移执行无效计算；
- 如 Slide 113 所示，经过行重排与列切分，示例 Tile 内的冗余掩码块从 **12 $\to$ 10 $\to$ 8**，结合自动调优器在 A100、RTX 3090、Orin、2080 Ti 的推理与训练任务上全面超越 MinkowskiEngine 与 SpConv 2.3.5。

### 6.3 PointAcc：用归并排序求交取代硬件不友好的哈希表

在 GPU 软件库中，构建映射表 $\mathcal{M}_k$ 需要将 3D 坐标 $(x, y, z)$ 插入哈希表再逐偏移查询，存在大量哈希冲突与随机访存，在 ASIC 硬件中实现代价极高。

**PointAcc（MICRO 2021）** 的神来之笔在于利用点云坐标天然可按字典序（或 Morton/Z-order 空间曲线）排序的特性：
1. 输入坐标集 $\mathcal{P}$ 与输出坐标集 $\mathcal{Q}$ 均为有序序列；
2. 对偏移 $\boldsymbol{\delta}_k$，给 $\mathcal{P}$ 中每个坐标加上常向量 $-\boldsymbol{\delta}_k$，**平移操作严格保序**，无需重新排序！
3. 硬件仅需一个极简的双路流式比较器阵执行**归并排序求交（Merge-Sort Intersection）**，时间复杂度严格为 **$O(|\mathcal{P}| + |\mathcal{Q}|)$**，顺序访存零冲突，直接在片上生成无冗余的 `(In, Out, Wgt)` 映射流，最终相对 RTX 2080Ti 取得 **3.7×** 几何平均加速与约 **18×–22×** 能效提升。

---

## 七、深度推导与工程自测题

{% details 自测题 1：稀疏存储格式盈亏平衡与 2:4 显存节省定量计算 %}
**题目**：某大语言模型的一层线性投影权重矩阵尺寸为 $4096 \times 4096$。
1. 若采用 **FP16（16 bit）** 权重，并实施非结构化细粒度剪枝：
   - 使用标准 **CSR（16-bit 列索引 + 32-bit 行指针）** 存储时，稀疏度至少要达到多少，总存储字节数才小于密集 FP16？
   - 若压缩到 **90% 稀疏度**（密度 $d = 0.1$），CSR 与密集 FP16 相比实际内存压缩比是多少？
2. 若改为 **NVIDIA 2:4 结构化稀疏**（50% 稀疏度），分别计算 **FP16** 与 **INT8** 权重下的精确存储字节数及相对同精度密集矩阵的压缩比。
3. 若再结合 **EIE 方案**（90% 稀疏度 + 4-bit 权重量化 + 4-bit 相对索引，假设忽略零填充溢出项），相对密集 FP16 的总存储压缩比是多少？

**完整解析**：

首先计算基准密集矩阵大小（$M = N = 4096$，元素总数 $M N = 16{,}777{,}216 = 16\text{ M}$）：
- 密集 FP16：$16\text{ M} \times 2\text{ B} = \mathbf{32.00\text{ MB}}$；
- 密集 INT8：$16\text{ M} \times 1\text{ B} = \mathbf{16.00\text{ MB}}$。

**（1）FP16 下标准 CSR 盈亏平衡与 90% 稀疏压缩比**：
- 每个非零元占 $2\text{ B (value)} + 2\text{ B (col\_idx)} = 4\text{ B}$；行指针占 $(4096 + 1) \times 4\text{ B} \approx 16.4\text{ KB}$（约 $0.016\text{ MB}$）。
- 令 $B_{\text{CSR}} < B_{\text{Dense}}$：
  $$d \cdot 16\text{ M} \cdot 4\text{ B} + 0.016\text{ MB} < 32.00\text{ MB} \implies d < 0.49975 \approx \mathbf{50.0\%}$$
  因此**稀疏度必须超过 50.0%** 才开始省内存。
- 当稀疏度为 **90%**（$d = 0.1$）时：
  $$B_{\text{CSR}} = 0.1 \times 16\text{ M} \times 4\text{ B} + 0.016\text{ MB} \approx \mathbf{6.42\text{ MB}}$$
  相对密集 FP16 的压缩比为 $32.00 / 6.42 \approx \mathbf{4.99\times}$（注意：尽管剪掉了 90% 权重，即 $10\times$ 参数减少，但因 16-bit 索引与 16-bit 权重等长，实际内存压缩比被砍半至约 **5×**——这与 Slide 60 中 EIE 描述“90% 稀疏权重带来 10× 计算减少、5× 内存减少”完全吻合！）。

**（2）NVIDIA 2:4 结构化稀疏存储计算**：
- 每 4 个权重压缩为 2 个非零值 + 4 bit（0.5 B）元数据，共 $4\text{ M}$ 组：
  - **2:4 FP16**：$4\text{ M} \times (2 \times 2\text{ B} + 0.5\text{ B}) = 4\text{ M} \times 4.5\text{ B} = \mathbf{18.00\text{ MB}}$，节省 $43.75\%$，压缩比 **$1.78\times$**；
  - **2:4 INT8**：$4\text{ M} \times (2 \times 1\text{ B} + 0.5\text{ B}) = 4\text{ M} \times 2.5\text{ B} = \mathbf{10.00\text{ MB}}$，节省 $37.50\%$，压缩比 **$1.60\times$**。

**（3）EIE 90% 稀疏 + 4-bit 码本 + 4-bit 相对索引**：
- 每个非零元仅占 $4\text{ bit} + 4\text{ bit} = 1\text{ B}$；列指针占 $4097 \times 2\text{ B} \approx 8.2\text{ KB}$；16 项 FP16 码本仅占 $32\text{ B}$。
- 总存储：$0.1 \times 16\text{ M} \times 1\text{ B} + 0.008\text{ MB} \approx \mathbf{1.61\text{ MB}}$。
- 相对密集 FP16 压缩比达 **$32.00 / 1.61 \approx 19.9\times$**（若相对密集 FP32 的 64 MB 则接近 **$40\times$**），充分展现了“细粒度剪枝 + 低比特权重共享 + 紧致相对索引”协同压缩的威力。
{% enddetails %}

{% details 自测题 2：为什么 MobileNet 上 AMC(50% FLOPs) 与 AMC(50% Time) 表现不同？如何用 Roofline 解释？ %}
**题目**：观察讲义 Slide 34 的 Samsung Galaxy S7 Edge 实测数据：
- `AMC (50% FLOPs)`：285M MACs，70.5% Top-1，64.4 ms（1.8×）
- `AMC (50% Time)`：272M MACs，70.2% Top-1，59.7 ms（2.0×）
- `0.75 MobileNet`：325M MACs，68.4% Top-1，69.5 ms（1.7×）

请从硬件计算架构与算子特征角度分析：
1. 为什么 `AMC (50% FLOPs)` 精确砍掉了 50% 的 MACs（569M $\to$ 285M），实测加速却只有 **1.8×** 而非 2.0×？
2. `AMC (50% Time)` 引入延迟查表（LUT）后，会倾向于优先裁剪 MobileNet 中的哪类层，从而以更少的额外 MAC 缩减（285M $\to$ 272M，仅多减 4.6% MAC）换取 7.3% 的实测延迟下降（64.4 ms $\to$ 59.7 ms）？

**完整解析**：

1. **为什么 50% FLOPs $\neq$ 2.0× 实测加速？**
   - MobileNet-v1 由大量 **Depthwise $3 \times 3$ 卷积**（极低算术强度、严重 Memory-Bound）与 **Pointwise $1 \times 1$ 卷积**（高算术强度、偏 Compute-Bound）交替组成；
   - 在移动端单核 CPU（Batch = 1）上，浅层高分辨率特征图（如 $112\times 112$、$56\times 56$）的激活读写带宽开销极大，而深层小特征图（$7\times 7$）参数量大、计算密集但总激活小；
   - 仅以 FLOPs 为目标时，AMC 会把较多预算花在削减计算密集的 $1 \times 1$ 层，而留下许多 MACs 占比很低、但因访存受限而耗费大量毫秒数的 **浅层高分辨率 Depthwise 卷积与内存搬运开销**，导致总时间缩减滞后于 FLOPs 缩减。

2. **引入 Latency LUT 后 AMC (50% Time) 的策略转变**：
   - LUT 直接暴露了每层每通道的真实“毫秒/精度”边际成本。浅层高分辨率层虽然单通道 MAC 占比不算最高，但其**激活特征图内存读写时间极高**；
   - 借助 LUT，DDPG 智能体会更激进地裁剪这些“**高访存延迟、低算术强度**”的瓶颈层通道（同时在计算效率高、延迟占比低的层多保留通道以保精度），从而仅再减少 13M MACs 便额外省下 4.7 ms，精确达成 2.0× 端到端实时加速，且比均匀缩窄的 `0.75 MobileNet` 同时高出 **+1.8% Top-1 精度**与 **快 14% 延迟**。
{% enddetails %}

{% details 自测题 3：追踪 EIE 单 PE 周期执行流与 TorchSparse 自适应分组的冗余陷阱 %}
**题目**：
1. 在讲义 Slides 61–62 的 $8 \times 4$ 稀疏矩阵与 4 PE 示例中（输入 $\vec{a} = [0, a_1, 0, a_3]^T$），请写出 **PE0**（负责第 0、4 行）与 **PE2**（负责第 2、6 行）完整处理完输入向量 $\vec{a}$ 时各自执行的乘加次数，并说明如果没有 **Act Queue FIFO** 会发生什么性能退化？
2. 在讲义 Slide 111 的 nuScenes 稀疏卷积测试中，**Fixed Grouping** 实现了 **21.1 TFLOP/s** 的硬件吞吐（高于 Adaptive Grouping 的 **16.9 TFLOP/s**），为什么端到端速度反而更慢（1.50× vs 1.54×）？写出有效算力（Effective TFLOP/s）与表观算力（Raw TFLOP/s）的关系式。

**完整解析**：

**（1）EIE 跨 PE 周期追踪与 FIFO 必要性**：
- 中央控制器跳过 $a_0 = 0$ 与 $a_2 = 0$，仅依次广播 `(a1, col=1)` 和 `(a3, col=3)`。
- **PE0（第 0、4 行）**：
  - 收到 `col=1`：查列指针得 `[ptr[1]=1, ptr[2]=2)`，仅 1 个非零权重 $w_{0,1}$，执行 **1 次 MAC**（$b_0 \mathrel{+}= w_{0,1} a_1$）；
  - 收到 `col=3`：查列指针得 `[ptr[3]=3, ptr[4]=5)`，有 2 个非零权重 $w_{0,3}, w_{4,3}$，执行 **2 次 MAC**（$b_0 \mathrel{+}= w_{0,3} a_3$，$b_4 \mathrel{+}= w_{4,3} a_3$）；
  - PE0 合计 **3 次 MAC**。
- **PE2（第 2、6 行）**：
  - 收到 `col=1`：第 2 行有 $w_{2,1}$，第 6 行为 0，执行 **1 次 MAC**；
  - 收到 `col=3`：第 2 行有 $w_{2,3}$，第 6 行有 $w_{6,3}$，执行 **2 次 MAC**；
  - PE2 合计 **3 次 MAC**。
- 再看 **PE1（第 1、5 行）**：`col=1` 为 0 个非零，`col=3` 为 0 个非零（合计 **0 次 MAC**）；**PE3（第 3、7 行）**：`col=1` 有 $w_{7,1}$（1 次 MAC），`col=3` 为 0 个非零（合计 **1 次 MAC**）。
- **没有 Act Queue FIFO 的后果**：若缺乏缓冲队列，中央控制器广播下一个非零激活前必须阻塞等待最慢的 PE（所有 PE 在每一列都按 $\max_p \text{nnz}_{p, j}$ 同步），总耗时变成 $\sum_j \max_p \text{nnz}_{p, j}$；加入 FIFO 后，快 PE 可提前消费队列中的后续列激活，总耗时平滑逼近 $\max_p \sum_j \text{nnz}_{p, j}$——根据 Jensen 不等式，和的最大值显著小于最大值的和，大幅缓解细粒度稀疏的动态负载失衡。

**（2）有效算力与表观算力关系**：
设真实有效计算量为 $F_{\text{valid}}$，分组补零引入的相对冗余比例为 $\rho = \text{Padding Overhead} \ge 0$，则 GPU 实际执行的总浮点运算为 $F_{\text{raw}} = (1 + \rho) F_{\text{valid}}$。实测端到端耗时为：

$$T = \frac{F_{\text{raw}}}{\text{Raw TFLOP/s}} = \frac{(1 + \rho) F_{\text{valid}}}{\text{Raw TFLOP/s}} = \frac{F_{\text{valid}}}{\text{Effective TFLOP/s}}, \qquad \text{Effective TFLOP/s} = \frac{\text{Raw TFLOP/s}}{1 + \rho}$$

Fixed Grouping 虽然将 `Raw TFLOP/s` 推高至 21.1，但因把大小悬殊的映射表强行打包进同一 BMM 导致 $\rho$ 过大，使得有效算力 $\frac{21.1}{1 + \rho_{\text{fixed}}} < \frac{16.9}{1 + \rho_{\text{adaptive}}}$，最终端到端延迟反而落后于 Adaptive Grouping。这一结论是所有稀疏系统工程调优的铁律：**永远优化真实端到端延迟（或有效算力），绝不要被包含 Padding 废计算的表观 TFLOP/s 迷惑。**
{% enddetails %}
