如果说上一讲（Lecture 07）完成了神经架构搜索（NAS）从“手工搭积木”到“自动化搜索”的范式建立，那么本讲（Lecture 08）直面的是决定 NAS 能否走出论文、真正落地工业界与芯片端的 **两座大山**：**搜索期显存与算力爆炸**（DARTS 在 ImageNet 上占用 100 GB 显存、NASNet 耗费 48,000 GPU 小时），以及 **跨平台部署的线性成本灾难**（每换一款芯片或电池功耗模式都要重搜重训）。本精学指南将从显存账本、数学推导、硬件 Roofline 与摊销成本建模四个维度，彻底打通 **ProxylessNAS、Once-for-All（OFA）、HAT、Jet-Nemotron（PostNAS）、Zero-Shot NAS 与 NAAS** 的底层工程逻辑。

## 1. 全栈坐标与学习地图：高效 NAS 解决的三大核心瓶颈

在 MIT 6.5940 高效 AI 计算技术栈中，Lecture 08 处于“算法压缩（剪枝/量化）”与“端侧推理系统（MCUNet/TinyEngine/LLM 推理引擎）”之间的枢纽位置。它系统性地击穿了早期 NAS 的三重壁垒：

```text
第一代 NAS (Zoph'17 / NASNet / MnasNet)
  ├── 痛点 1: 从头训练评估 12,800 个架构 → 22,400–48,000 GPUh，被迫退守 CIFAR-10 代理任务
  ├── 痛点 2: 优化 FLOPs ≠ 优化真机延迟；真机集群测延迟昂贵且不可微
  └── 痛点 3: 每新增 1 个硬件平台/延迟约束，搜索+重训成本线性乘以 M（O(M) 灾难）
          │
          ▼ 逐级工程破局（Lecture 08 核心脉络）
  ├── [破局 1] ProxylessNAS (ICLR'19)
  │     └── 路径级二值化门控: 激活显存 O(N) → O(1)，直搜 ImageNet + 可微延迟查找表
  ├── [破局 2] Once-for-All / OFA (ICLR'20) & HAT (ACL'20)
  │     └── 渐进式收缩超网: 一次训练 10^19 子网，解耦训练与搜索，多端成本 O(M) → O(1)
  ├── [破局 3] PostNAS / Jet-Nemotron (NeurIPS'25) & Flextron (ICML'24)
  │     └── 冻结预训练 LLM 主干，后训练架构搜索混合线性注意力 / 推理期路由动态弹性
  ├── [破局 4] Zero-Shot NAS (ZenNAS / GradSign)
  │     └── 零训练梯度/扰动解析代理，毫秒级完成架构排序
  └── [破局 5] NAAS (DAC'21)
        └── 突破“算法迁就固定芯片”，将神经网络 + 编译器映射 + 加速器微架构纳入同一闭环
```

<div class="callout" markdown="1">
**核心工程洞察**：衡量一切硬件感知 NAS 方法的统一标尺只有两个公式——**单次搜索的显存与算力上界**，以及面对 $M$ 种异构硬件约束时的 **总摊销设计成本 $C_{\text{total}}(M)$**。理解了这两点，就能一眼看透从 ProxylessNAS 到 OFA、HAT 再到 Jet-Nemotron 的演进必然性。
</div>

---

## 2. ProxylessNAS 深度推导：二值化门控如何将显存从 $O(N)$ 压至 $O(1)$

### 2.1 为什么 DARTS 无法直接在 ImageNet 上搜索？

回顾可微搜索 DARTS 的混合算子定义：对于第 $l$ 层的 $N$ 个候选操作 $\{o_1, o_2, \dots, o_N\}$（如 `MBConv3x3-e3`、`MBConv5x5-e6`、`MBConv7x7-e6`、`Zero/Skip` 等），DARTS 通过连续 Softmax 权重 $p_i = \frac{\exp(\alpha_i)}{\sum_j \exp(\alpha_j)}$ 将所有路径的输出线性叠加：

$$m_{\text{DARTS}}(x) = \sum_{i=1}^{N} p_i \, o_i(x)$$

在反向传播计算权重梯度 $\frac{\partial \mathcal{L}}{\partial w_i}$ 与架构梯度 $\frac{\partial \mathcal{L}}{\partial \alpha_i}$ 时，PyTorch/CUDA 自动微分引擎必须在 GPU HBM 中 **同时缓存全部 $N$ 条候选路径的中间激活张量**（尤其是 MobileNet 倒残差块内部经 $6\times$ 通道扩展后的高分辨率 Depthwise Conv 激活图）。

设单条标准路径在 ImageNet（$224\times 224$，Batch Size $B=256$）下的前向激活显存为 $M_{\text{act}} \approx 12\text{ GB}$。若每层有 $N=7$ 条候选路径，DARTS 的峰值激活显存直接膨胀至：

$$M_{\text{DARTS}} = O(N) \cdot M_{\text{act}} \approx 7 \times 12\text{ GB} + M_{\text{params/opt}} \approx 90\text{–}100\text{ GB}$$

这远远超出了当时单卡 GPU（16 GB / 32 GB）的显存容量，迫使 DARTS 只能在小尺寸、浅层的 **CIFAR-10 代理任务** 上搜索，导致严重的 **代理鸿沟（Proxy Gap）**。

### 2.2 路径级二值化门控（Path-Level Binarization）前向与反向数学推导

ProxylessNAS [Cai et al., ICLR 2019] 借鉴了 BinaryConnect 的思想，将连续混合权重 $p_i$ 替换为 **离散二值门控向量 $g \in \{0, 1\}^N$**，其按概率分布 $\{p_1, \dots, p_N\}$ 采样为 one-hot 向量：

$$g = \operatorname{binarize}(p_1, \dots, p_N) = \begin{cases} [1, 0, \dots, 0] & \text{with probability } p_1 \\ \vdots & \vdots \\ [0, 0, \dots, 1] & \text{with probability } p_N \end{cases}$$

由此，前向混合算子退化为 **仅执行被选中的单条路径 $i^*$**：

$$m_{\text{binary}}(x) = \sum_{i=1}^{N} g_i \, o_i(x) = o_{i^*}(x)$$

```text
DARTS 显存占用 O(N):                           ProxylessNAS 显存占用 O(1):
Input x ──┬──► [Op 1: 3×3] ──► Act_1 (驻留HBM)   Input x ──┬──► [Op 1: 3×3] (g1=0, 跳过不执行!)
          ├──► [Op 2: 5×5] ──► Act_2 (驻留HBM)             ├──► [Op 2: 5×5] (g2=1, 仅此路计算+驻留HBM)
          ├──► [Op 3: 7×7] ──► Act_3 (驻留HBM)             ├──► [Op 3: 7×7] (g3=0, 跳过不执行!)
          └──► [Op N: Skip]──► Act_N (驻留HBM)             └──► [Op N: Skip](gN=0, 跳过不执行!)
                 └─► 加权求和 (N 份激活同时占用显存)               └─► 输出 o_2(x) (仅 1 份激活!)
```

**最关键的数学难点**：前向只算 1 条路径，训练网络权重 $w$ 只需 $O(1)$ 显存；但 **如何用 $O(1)$ 显存更新全部 $N$ 个架构参数 $\alpha_1, \dots, \alpha_N$？**

如果直接用直通估计器（STE）近似 $\frac{\partial \mathcal{L}}{\partial p_i} \approx \frac{\partial \mathcal{L}}{\partial g_i}$：

$$\frac{\partial \mathcal{L}}{\partial \alpha_j} = \sum_{i=1}^{N} \frac{\partial \mathcal{L}}{\partial p_i} \frac{\partial p_i}{\partial \alpha_j} \approx \sum_{i=1}^{N} \frac{\partial \mathcal{L}}{\partial g_i} \frac{\partial p_i}{\partial \alpha_j}$$

根据链式法则与 Softmax 雅可比矩阵 $\frac{\partial p_i}{\partial \alpha_j} = p_i (\delta_{ij} - p_j)$，其中：

$$\frac{\partial \mathcal{L}}{\partial g_i} = \left\langle \frac{\partial \mathcal{L}}{\partial m_{\text{binary}}(x)},\; o_i(x) \right\rangle$$

注意！若对 $i = 1, \dots, N$ 全部求内积，依然需要计算并存储所有 $N$ 个 $o_i(x)$，显存又会退回 $O(N)$！ProxylessNAS 用一个极其精妙的 **双路径采样（Two-Path Factorized Update）** 化解了这一矛盾：

1. 在每次更新架构参数 $\alpha$ 时，从 $N$ 条候选路径中按多项式分布 **随机仅采样 2 条路径** $(a, b)$，暂时屏蔽其余 $N-2$ 条路径（令其 $g_k = 0$）；
2. 将当前 $N$ 路选择问题局部化简为 $(a, b)$ 之间的 **二选一子问题**，局部重归一化概率：
   $$\tilde{p}_a = \frac{\exp(\alpha_a)}{\exp(\alpha_a) + \exp(\alpha_b)}, \qquad \tilde{p}_b = 1 - \tilde{p}_a$$
3. 仅对 $(a, b)$ 两条路径计算前向特征 $o_a(x), o_b(x)$（显存严格为 **$2 \times M_{\text{act}} = O(1)$**，与总候选数 $N$ 完全无关！），用梯度公式更新 $\alpha_a, \alpha_b$；
4. 为保持未采样路径的相对概率总和不变，对更新后的 $\alpha'_a, \alpha'_b$ 施加偏移缩放，使 $\exp(\alpha'_a) + \exp(\alpha'_b) = \exp(\alpha_a) + \exp(\alpha_b)$。

### 2.3 可微硬件延迟正则化：让真实延迟梯度直接指导架构演化

有了 $O(1)$ 显存后，ProxylessNAS 进一步将 **延迟查找表（LUT）** 转化为对架构参数 $\alpha$ 完全可微的期望延迟损失。设预先在目标设备（如 Pixel 1 / GPU / Xeon CPU）上测得第 $l$ 层第 $i$ 个候选算子的真实延迟为 $F(\text{op}_i^{(l)})$，则第 $l$ 层的期望延迟为：

$$\mathbb{E}[\text{Lat}_l] = \sum_{i=1}^{N} p_i^{(l)} \cdot F(\text{op}_i^{(l)}), \qquad \mathbb{E}[\text{Lat}_{\text{net}}] = \sum_{l=1}^{L} \mathbb{E}[\text{Lat}_l]$$

整体优化目标为交叉熵损失、权重衰减与硬件延迟惩罚的联合函数：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_1 \|w\|_2^2 + \lambda_2 \, \mathbb{E}[\text{Lat}_{\text{net}}]$$

因为 $F(\text{op}_i^{(l)})$ 是查表常数，期望延迟对架构参数 $\alpha_j^{(l)}$ 的梯度具有闭合解析解：

$$\frac{\partial \mathbb{E}[\text{Lat}_l]}{\partial \alpha_j^{(l)}} = p_j^{(l)} \left( F(\text{op}_j^{(l)}) - \mathbb{E}[\text{Lat}_l] \right)$$

**物理意义极度直观**：如果算子 $j$ 的真机延迟高于当前层平均延迟，梯度为正，梯度下降会自动压低 $\alpha_j^{(l)}$；反之则提升其概率！且整个过程不依赖真机集群在线测量，搜索速度提升数个数量级。

---

## 3. Once-for-All（OFA）渐进式收缩机制全解析

ProxylessNAS 解决了单硬件直搜问题，但如果业务需要同时支持 H100、RTX 4090、Orin、三款 STM32 MCU、多款智能手机以及“满电/低电/省电”三种运行档位（设总场景数为 $M$），每次都重新搜索并从头训练子网仍然代价惊人。**Once-for-All（OFA）** [Cai et al., ICLR 2020] 通过 **彻底解耦超网训练与硬件搜索**，在单个共享权重超网内同时容纳 **$10^{19}$ 个可直接部署的子网络**。

![Lecture 8 Slide 42：OFA 超网“一次训练，多端特化”架构——共享权重的超网可针对 H100、RTX 4090 与 Jetson Orin 等不同算力/显存硬件瞬时切出对应子网，无需二次从头训练。](/assets/images/lec08_s42.png)

### 3.1 $10^{19}$ 子网络空间是怎么算出来的？

以 OFA 基于 MobileNetV3 骨干构建的超网为例：
- 网络包含 **5 个弹性阶段（Units / Stages）**；
- 每个阶段支持弹性深度 $D \in \{2, 3, 4\}$ 层；
- 每一层内部支持弹性卷积核尺寸 $K \in \{3\times 3, 5\times 5, 7\times 7\}$（3 种）与弹性宽度扩展比 $E \in \{3, 4, 6\}$（3 种），故单层配置组合为 $3 \times 3 = 9$ 种；
- 单个阶段的有效结构数为：$9^2 + 9^3 + 9^4 = 81 + 729 + 6{,}561 = 7{,}371$ 种；
- 5 个阶段独立组合：$7{,}371^5 \approx 2.18 \times 10^{19}$ 种架构！再加上弹性输入分辨率（如 $128\times 128$ 到 $224\times 224$ 的多档配置），搜索空间规模稳超 $10^{19}$。

### 3.2 为什么不能直接从零随机采样子网联合训练？

如果从随机初始化开始，每个 Batch 随机抽取深度、宽度、卷积核大小迥异的子网一起训练，精度会严重崩塌，原因有三：
1. **梯度冲突（Gradient Interference）**：浅窄子网需要靠前几层承担全部高层语义提取，而深宽子网依赖层层渐进抽象，两者对共享权重的更新方向截然相反；
2. **权重角色冲突（Role Conflict）**：$7\times 7$ 卷积核的中心 $3\times 3$ 区域在大核中只需配合外圈权重工作，而独立作为 $3\times 3$ 卷积核时需独立完成完整空间滤波；
3. **优化难度失衡**：小容量子网直接从头拟合困难的 ImageNet 标签（Hard Labels）极易欠拟合，反而拖垮共享的底层特征表示。

### 3.3 渐进式收缩（Progressive Shrinking, PS）四阶段数学与工程精解

OFA 采用“**由大到小、逐维解锁、完整网络蒸馏子网**”的渐进式收缩策略，将高维干扰拆解为有序的课程学习：

```text
Stage 0: 训练最大全尺寸网络 (Res=224, K=7, D=4, W=6) 作为教师 & 权重锚点
   │
   ▼ Stage 1: 解锁 Elastic Resolution (每 Batch 随机采样输入分辨率 R ∈ [128, 224])
   │          目标函数加入全网知识蒸馏: L = L_CE(sub) + α·KL(p_full || p_sub)
   ▼ Stage 2: 解锁 Elastic Kernel Size (7×7 → 5×5 → 3×3，引入线性变换矩阵 T)
   │
   ▼ Stage 3: 解锁 Elastic Depth (每阶段先保留 4 层 → 逐步允许跳过后部层至 D ∈ {4,3,2})
   │
   ▼ Stage 4: 解锁 Elastic Width (按通道 L1 范数重要性排序重排权重 → 前缀截断 E ∈ {6,4,3})
```

下面逐一剖析最关键的三个核心工程算子：

#### （1）弹性卷积核与线性变换矩阵（Kernel Transformation Matrix）

为了既共享参数又消除“大核中心”与“独立小核”的角色冲突，OFA 并不直接裸切 $7\times 7$ 的中心权重，而是对每一层的中心子核乘以一个 **层内跨通道共享的可学习变换矩阵**：

$$\operatorname{vec}(W_{5\times 5}) = T_{7\to 5} \cdot \operatorname{vec}\!\left(W_{7\times 7}^{\text{center } 5\times 5}\right), \qquad T_{7\to 5} \in \mathbb{R}^{25 \times 25}$$

$$\operatorname{vec}(W_{3\times 3}) = T_{5\to 3} \cdot \operatorname{vec}\!\left(W_{5\times 5}^{\text{center } 3\times 3}\right), \qquad T_{5\to 3} \in \mathbb{R}^{9 \times 9}$$

- **极低参数开销**：由于 $T_{7\to 5}$ 和 $T_{5\to 3}$ 在同一层的所有深度可分离卷积通道间共享，每层额外增加的参数量仅为 $25^2 + 9^2 = 625 + 81 = 706$ 个标量，相对百万级参数几乎为零；
- **推理零开销**：部署提取出子网后，只需离线做一次矩阵乘法固化出静态的 $W_{5\times 5}$ 或 $W_{3\times 3}$ 权重即可，**推理期完全不产生额外矩阵乘计算**！

#### （2）弹性深度（Prefix-Preserving Depth Shrinking）

对一个最大深度为 $D_{\max}=4$ 的网络单元，若随机跳过任意层，共有 $\binom{4}{2}=6$ 种二层组合，会导致层间特征分布剧烈抖动。OFA 强制执行 **前缀保留策略**：仅允许跳过靠后的层（深度为 $d$ 时严格保留第 $1, 2, \dots, d$ 层，对应讲义 Slides 60–65 中的出口 $O_1, O_2, O_3$）。这不仅把组合干扰降至最低，而且因为浅层已先在完整深度下充分收敛，浅子网直接复用了高质量的早期特征提取器。

#### （3）弹性宽度与通道重要性重排（Channel Sorting & Reorganization）

![Lecture 8 Slide 67：渐进式收缩总览与弹性宽度阶段——先以全宽度训练，再依据通道重要性（如第一轮 0.02/0.15/0.85/0.63）执行排序重组（reorg.），将核心通道置顶，从而在收缩至 O2、O3 等较窄子网时无损保留最具判别力的通道。](/assets/images/lec08_s67.png)

![Lecture 8 Slide 70：OFA 四个弹性维度（分辨率、卷积核、深度、宽度）全部解锁至 Partial 状态，形成最终可任意组合采样的共享超网。](/assets/images/lec08_s70.png)

在进入弹性宽度阶段前，对每一层卷积权重 $W^{(l)} \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k \times k}$ 计算各输出通道的 $L_1$ 范数作为重要性评分：

$$s_c = \left\| W^{(l)}_{c, :, :, :} \right\|_1, \qquad c = 1, \dots, C_{\text{out}}$$

构造降序排列置换 $\pi$（使得 $s_{\pi(1)} \ge s_{\pi(2)} \ge \dots \ge s_{\pi(C_{\text{out}})}$），并对前后耦合张量执行 **同步等价置换（Function-Preserving Permutation）**：
1. 重排当前层输出通道：$W^{(l)}[\text{out}] \leftarrow W^{(l)}[\pi]$；
2. 同步重排当前层后的 BatchNorm 四个向量：$\gamma^{(l)}[\pi],\; \beta^{(l)}[\pi],\; \mu^{(l)}[\pi],\; (\sigma^2)^{(l)}[\pi]$；
3. 同步重排 **下一层** 的输入通道：$W^{(l+1)}[\text{in}] \leftarrow W^{(l+1)}[:, \pi, :, :]$。

经过上述同步重排，完整网络在数学上保持 **100% 比特级功能等价**，而按前缀截取前 $w$ 个通道（`O1 → O2 → O3`）时，自动保留了当前层最重要的前 $w$ 个特征通道！

<div class="callout" markdown="1">
**极易踩坑的部署工程细节：BatchNorm 统计量重校准（BN Recalibration）**  
从 OFA 超网中切出一个特定子网后，其权重无需再做梯度反传微调，但 **必须对 BN 层的 `running_mean` 和 `running_var` 做一次重校准**！原因是不同深/宽子网激活值的均值与方差存在显著偏移，直接沿用超网的全局 BN 统计量会导致 Top-1 精度暴跌数个百分点。工程上只需用几千张无标签训练图像做 1 次纯前向推理（耗时约 1–2 秒，无需反向传播）刷新 BN 统计量，即可立即恢复全部精度。
</div>

---

## 4. 摊销训练成本建模（vs $M$ 个硬件目标）与 Roofline 硬件剖析

### 4.1 面向 $M$ 个硬件目标的成本摊销公式

假设企业或芯片团队需要为 $M$ 个不同的部署目标（例如不同代际手机、MCU、边缘 GPU、云端卡以及多档功耗模式）定制专用模型。对比三大范式的总 GPU 小时开销：

1. **MnasNet（逐目标 RL 搜索 + 逐目标重训）**：
   $$C_{\text{MnasNet}}(M) = M \cdot \left( T_{\text{RL\_search}} + T_{\text{retrain}} \right) \approx 40{,}000 \, M \text{ GPUh}$$
2. **ProxylessNAS（逐目标单次超网直搜 + 逐目标重训）**：
   $$C_{\text{Proxyless}}(M) = M \cdot \left( T_{\text{supernet}} + T_{\text{retrain}} \right) \approx (200 + 75) \, M = 275 \, M \text{ GPUh}$$
3. **Once-for-All（一次性渐进式超网训练 + 逐目标代理进化搜索，零重训）**：
   $$C_{\text{OFA}}(M) = T_{\text{OFA\_PS}} + M \cdot T_{\text{evo\_search}} \approx 1{,}200 + 0.04 \, M \text{ GPUh}$$
   （注：OFA 配合预训练的精度预测器与延迟预测器，单次进化搜索仅需几分钟，即约 $0.04$ GPU 小时，且切出的子网无需从头重训。）

将不同部署规模 $M$ 代入上述公式，摊销效应一目了然：

| 目标部署场景数 $M$ | MnasNet 总成本（GPUh） | ProxylessNAS 总成本（GPUh） | OFA 总成本（GPUh） | OFA 相对 MnasNet 加速 | OFA 相对 ProxylessNAS 加速 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **$M = 1$** | 40,000 | 275 | 1,200.04 | $33.3\times$ | $0.23\times$（单点 Proxyless 更省） |
| **$M = 5$** | 200,000 | 1,375 | 1,200.20 | $166.6\times$ | **$1.15\times$（越过盈亏平衡点）** |
| **$M = 40$** | 1,600,000 | 11,000 | 1,201.60 | **$1{,}332\times$** | **$9.15\times$** |
| **$M = 100$** | 4,000,000 | 27,500 | 1,204.00 | **$3{,}322\times$** | **$22.8\times$** |

**盈亏平衡点推导**：令 $275 M > 1200 + 0.04 M \implies M \ge 5$。只要部署场景超过 **5 个**（现代产品线动辄覆盖数十款机型与多档功耗模式），OFA 的一次性投入便被彻底摊销，实现 **数量级级别的算力与碳排放（$\text{CO}_2$）削减**。

### 4.2 Roofline 视角：为什么 OFA 在 Xilinx ZU3EG FPGA 上不改 RTL 就能从 44 飙到 76 GOPS/s？

回看讲义 Slide 72 的关键实验：**相同硬件（Xilinx ZU3EG FPGA）、相同 RTL 电路**，MobileNet-v2 仅跑出 **44 GOPS/s**，MnasNet 为 **48 GOPS/s**，而 OFA 搜出的专用子网直接跑出 **76 GOPS/s**（硬件利用率提升 **$1.73\times$**）。

用 Roofline 模型定量解释这一现象：
$$\text{Attainable Performance} = \min\!\Big(\text{Peak Compute},\; \text{Peak Memory Bandwidth} \times \text{AI}\Big)$$
其中 **算术强度（Arithmetic Intensity）** 定义为 $\text{AI} = \frac{\text{Total Ops}}{\text{Total Off-Chip Bytes}}$。
- MobileNet-v2 大量使用极窄瓶颈与小尺寸 $3\times 3$ 深度可分离卷积（Depthwise Conv）：每个输出元素仅做 $3\times 3 = 9$ 次乘加，却要读写输入特征图、输出特征图与权重，算术强度极低，深度陷入 Roofline 左侧的 **Memory-Bound（访存受限斜坡）**，导致 FPGA 上大量 DSP 乘法器处于饥饿空转状态；
- OFA 在搜索过程中直接接收 FPGA 的真实延迟反馈，自动倾向于选择 **更大的卷积核（如 $5\times 5$、$7\times 7$ 提升单次载入特征图后的空间计算复用率）** 与更契合 FPGA 片上 BRAM 缓存容量的通道宽度组合——在相同或更低总延迟下显著拉高了模型的算术强度 $\text{AI}$，将执行点沿 Roofline 斜坡大幅右移至更接近算力屋顶的位置！

---

## 5. 面向 Transformer 与大语言模型的硬件感知 NAS：HAT、Jet-Nemotron 与 Flextron

### 5.1 HAT：为什么 Transformer 上 FLOPs $\neq$ 实测延迟？（Slides 21–22, 31–32, 98）

*HAT: Hardware-Aware Transformers for Efficient Natural Language Processing* [Wang et al., ACL 2020] 是将 OFA 范式推广至序列模型（Transformer）的奠基之作。它首先通过对照实验揭示了 **硬件微架构如何颠覆 FLOPs 直觉**：

| 缩放实验（固定 FLOPs 在 120M–360M） | NVIDIA GPU 延迟表现 | 树莓派 ARM CPU 延迟表现 | 硬件底层根因 |
| :--- | :--- | :--- | :--- |
| **Hidden Dim Scaling**（拓宽隐藏维度，固定层数） | **几乎水平（极低敏感度）** | **剧烈上升（900 ms $\to$ 1800 ms）** | GPU 拥有数千 CUDA/Tensor Core，增大 GEMM 矩阵宽度恰好提升 SM 占用率，几乎不增延迟；ARM CPU 的 NEON SIMD 宽度极窄且 L1/L2 Cache 很小，拓宽维度直接线性增加指令周期并触发缓存溢出！ |
| **Layer Number Scaling**（加深层数，固定宽度） | **急剧攀升（最高近 300 ms）** | 随计算量线性上升 | 层与层之间存在严格串行数据依赖，GPU 无法跨层并行；层数越多，Kernel Launch 开销与同步/访存往返次数成倍放大，硬件并行度完全闲置！ |

**HAT 的三大核心工程设计**：
1. **SuperTransformer 弹性搜索空间**：
   - **弹性嵌入维度（Elastic Embedding Dim）** 与 **每层独立的弹性 FFN 隐藏维度、弹性注意力头数**；
   - **弹性编码器/解码器深度**（尤其是发现解码器在自回归生成时每步都要重算，是延迟核心瓶颈，因此 HAT 自动搜出“**深编码器 + 浅解码器**”的非对称结构！）；
   - **任意编码器-解码器注意力（Arbitrary Encoder-Decoder Attention）**：打破标准 Transformer 解码器只能 Attend 到编码器最后一层的桎梏，允许每个解码器层灵活 Attend 到编码器的最后 1、2 或 3 层，在削减解码器层数的同时挽回信息损失。
2. **基于 MLP 的整网延迟预测器（Latency Predictor）**：
   - 相比 CNN 可用逐层 LUT 累加，Transformer 的自回归解码存在跨层算子融合、KV Cache 增长与 CPU 缓存局部性耦合，简单 LUT 误差较大；
   - HAT 将 SubTransformer 的结构特征向量（层数、各层 FFN 宽、头数、嵌入维等）送入一个 3 层 MLP 回归整网延迟，仅需在目标硬件上采样约 2,000 个架构即可将预测误差压低至与真实延迟紧密贴合在 $y = x$ 对角线上（Slide 32）。
3. **跨代碾压战绩（WMT'14 En-Fr，树莓派）**：相比 Google 耗费海量 TPU 算力搜出的 Evolved Transformer，HAT 实现了 **$2.7\times$ 推理加速**（20.9s $\to$ 7.8s）、**$3.7\times$ 体积压缩**（175 MB $\to$ 48 MB）、**$3.2\times$ 更少 FLOPs**、**$10{,}148\times$ 更低搜索成本**，且 BLEU 反超 $+0.1$。

### 5.2 Jet-Nemotron（PostNAS）：后训练 NAS 破解长上下文 LLM 访存墙（Slides 74–77）

![Lecture 8 Slide 75：全注意力与线性注意力的精度-效率剪刀差——64K 上下文下，全注意力模型（Qwen3-1.7B-Base）受困于 7,168 MB KV Cache 访存带宽瓶颈（仅 61 tokens/s），而纯线性注意力（Mamba2-2.7B）虽高达 2,507 tokens/s 但 MMLU-Pro 仅 8.6%。](/assets/images/lec08_s75.png)

**长上下文解码的硬件本质**：在 64K 上下文、Batch Size = 1 生成单个 Token 时，全注意力层每生成一个 Token 都必须把整个 KV Cache 从 GPU HBM 完整读取一遍。以 Qwen3-1.7B-Base 为例，其 64K 上下文 KV Cache 高达 **7,168 MB（7 GB）**。即使在顶级 NVIDIA H100（HBM3 峰值带宽 $3.35\text{ TB/s}$）上，仅读取 KV Cache 的理论时间下限就接近 $\frac{7.168\text{ GB}}{3350\text{ GB/s}} \approx 2.14\text{ ms}$（算上有效带宽折损与权重读取即对应约 61 tokens/s 的吞吐墙）！

**Jet-Nemotron 的 PostNAS 四步解法** [Gu et al., NeurIPS 2025] 极具现代 LLM 工程智慧：
1. **冻结预训练 MLP（Freeze MLPs）**：大语言模型的绝大部分世界知识存储在 MLP 权重中。PostNAS 直接基于开源预训练模型（如 Qwen2.5-1.5B）冻结所有 MLP，仅对注意力层执行架构搜索与蒸馏对齐，彻底规避了数万亿 Token 从头预训练的天文算力；
2. **极简全注意力层定位**：通过超网 + Beam Search 发现，整个模型只需保留 **2–3 层全注意力**（配合少量滑动窗口层）即可承担全局精确检索，其余二十余层均可替换为常数状态大小的线性注意力；
3. **JetBlock 创新**：以精度最强的线性注意力 **Gated DeltaNet** 为底，引入 **输入条件动态卷积（Input-conditioned Dynamic Convolution）**，让短程局部卷积核权重随当前输入动态变化，大幅弥合线性注意力与全注意力的推理能力代沟；
4. **KV Cache 预算驱动的硬件感知搜索**：既然解码吞吐由 KV Cache 总字节数直接决定，PostNAS 将 **KV Cache 大小锁定为硬约束**（最终仅 **154 MB**，较 Qwen3-1.7B-Base 骤减 **$46.5\times$**），在固定总缓存预算下专门搜索最优注意力头维度分布以榨取最高精度——最终在 64K 上下文实现 **$47\times$ 生成加速**（2,885 vs 61 tokens/s），且 MMLU-Pro（39.0 vs 37.8）与 BBH（58.3 vs 54.2）全面反超！

### 5.3 Flextron：从静态多端特化迈向推理期动态弹性 LLM（Slide 104）

![Lecture 8 Slide 104：Flextron 多合一弹性大语言模型——通过重要性排序、分组与延迟目标感知路由，将单一 7B LLM 权重无缝适配移动端、笔记本与云端 GPU 三级算力环境。](/assets/images/lec08_s104.png)

如果说 OFA 实现了“一次训练，离线切分出静态子网部署”，**Flextron** [Cai et al., ICML 2024] 则进一步将弹性推进到了 **在线推理期（Inference-time Adaptivity）**：对已有预训练 7B LLM 执行 **头与通道排序 $\to$ 分组 $\to$ 训练条件路由器（Router）**，使得部署在终端的 **同一份模型权重** 可以根据实时输入复杂度与外部给定的延迟目标（Latency target），逐层动态决定激活多少比例的 Attention Heads 与 MLP Expansion Channels（例如移动端仅激活 10%–50%，笔记本激活 40%–80%，云端 GPU 全开 max），实现真正的“一模多态”。

---

## 6. 零样本 NAS 与神经-硬件联合搜索（NAAS）深度剖析

### 6.1 零样本代理（Zero-Shot Proxies）的数学直觉：ZenNAS vs GradSign

零样本 NAS 试图回答：**在不做任何一步权重更新（0 Epoch）的情况下，什么数学统计量能反映一个随机初始化网络的最终训练潜力？**

1. **ZenNAS（高斯表达力 / 局部雅可比灵敏度，Slide 80）**：
   - 将网络权重与输入均初始化为 $\mathcal{N}(0,1)$，施加微扰 $x' = x + \epsilon$，其第一项 $z_1 = \log \|f(x') - f(x)\|$ 本质上是在估计随机网络在输入点的 **局部雅可比矩阵范数（表征线性区域划分密度与特征表达复杂度）**；
   - **为什么必须加第二项 $z_2 = \sum_i \log \bar{\sigma}_i$？** 若网络带有 BatchNorm，每一层 BN 会强行将特征方差除掉 $\sigma_i$ 缩回单位方差，导致深层网络的原始尺度放大效应在 $f(x') - f(x)$ 中被归一化抹平；反之若去掉 BN，极深网络又会因梯度/前向数值溢出而出现 `NaN`。ZenNAS 保留 BN 维持数值稳定，同时把每层被 BN 除掉的对数尺度因子 $\log \bar{\sigma}_i$ 重新加回总分 $z = z_1 + z_2$，精准还原了深层网络的真实表达增益！
2. **GradSign（样本级梯度符号一致性，Slide 81）**：
   - 设每个单样本损失 $\ell_i(\theta) = \ell(f_\theta(x_i), y_i)$ 在各自局部最优解 $\theta_i^*$ 附近近似局部凸；若不同样本的局部最优解彼此靠得很近（$|\theta_i^* - \theta_j^*|$ 很小），说明网络存在一个能同时拟合所有样本的优质共享谷底 $\theta^*$；
   - 此时，任意随机初始化点 $\theta_0$ 几乎必然落在所有 $\theta_i^*$ 的 **同一侧**，导致各样本在 $\theta_0$ 处的梯度符号 $g[i, k] = \operatorname{sign}([\nabla_\theta \ell_i(\theta_0)]_k)$ 高度一致！因此聚合指标 $\tau_f = \sum_k \left|\sum_{i=1}^n g[i, k]\right|$ 越大，表明优化景观越平滑紧凑，网络越容易训练出低损失与高泛化精度。

### 6.2 NAAS：为什么联合搜索的 $K$-$X'$ 数据流能打败人类芯片专家？（Slides 83–96）

传统的加速器设计往往把“硬件尺寸（缓存大小、PE 数量）”与“固定数据流（如 NVDLA 的 $K$-$C$ 并行或 Eyeriss 的行固定）”分开优化。NAAS [Lin et al., DAC 2021] 揭示了两大核心洞察：

1. **为什么必须用“基于重要性的编码（Importance-based Encoding）”替代索引编码？**
   - 6 个卷积维度 `[K, C, Y', X', R, S]` 共有 $6! = 720$ 种循环排列。若给每种排列编一个整数 ID `0..719`，进化算法的变异操作（如把 ID `12` 变成 `13`）对应的是两个物理访存特性毫无关联的循环次序，搜索地形完全随机破碎；
   - 通过给固定位置的 6 个维度分配连续重要性数值，再按降序排序解码为 **Parallel Dims**（取前 `#Dim` 维）与 **Loop Order**（从最外层到最内层），微小扰动只会平滑交换相邻重要性的两个维度，赋予了离散组合空间良好的 **局部平滑性（Smoothness）**。
2. **为什么 NAAS 发现的 $18\times 10$ 阵列 + $K$-$X'$ 数据流能带来 $4.4\times$ EDP 缩减与 $+2.7\%$ 精度提升？**
   - 传统人类设计的加速器（如 NVDLA）常沿输入通道 $C$ 与输出通道 $K$ 并行（$K$-$C$ 并行）。这在传统标准卷积（如 VGG/ResNet）上利用率很高；
   - 但在现代高效网络（如 MobileNet-V2 / OFA）中，大量算子是 **Depthwise Convolution**——每个输出通道只依赖 1 个输入通道（不存在跨 $C$ 累加）！此时沿 $C$ 维并行的 PE 阵列会出现 **严重的阵列利用率坍塌**；
   - NAAS 在联合搜索中自动演化出 **$K$-$X'$ 数据流**：沿输出通道 $K$（10 路）和输出特征图空间维 $X'$（18 路）做空间展开！无论是 Pointwise $1\times 1$ 卷积还是 Depthwise $3\times 3 / 5\times 5$ 卷积，在 $K$ 与 $X'$ 维度上始终具备充足的并行度，既保持了高 PE 利用率，又通过片上 NoC 广播权重与特征图大幅压缩了 DRAM 访存能耗，使能效-延迟积（EDP）较人类基线暴降 **$4.4\times$**！

---

## 7. 跨领域 OFA / 硬件感知 NAS 应用全景速查

| 代表工作 | 目标领域 | 搜索空间与弹性维度 | 核心硬件/物理约束 | 关键收益亮点 |
| :--- | :--- | :--- | :--- | :--- |
| **OFA** (ICLR'20) | 2D 视觉分类/检测/分割 | 分辨率、卷积核、深度、宽度 | Mobile CPU / GPU / FPGA / MCU | 一次训练 $10^{19}$ 子网，FPGA 76 GOPS/s |
| **HAT** (ACL'20) | NLP 机器翻译（Transformer） | 编码/解码深度、嵌入维、FFN 宽、头数、跨层注意力 | 树莓派 ARM CPU / GPU / Xeon | 比 Evolved Transformer 快 $2.7\times$，搜索省 $10{,}148\times$ |
| **SPVNAS** (ECCV'20) | 自动驾驶 3D 点云分割 | 稀疏点-体素卷积的细粒度通道 + 弹性深度 | 自动驾驶 GPU 实时延迟 | 3.4 FPS (MinkowskiNet) $\to$ **9.1 FPS** |
| **Anycost GAN** (CVPR'21) | 交互式图像生成与修图 | 生成器多分辨率 + 弹性通道子网 | iPad 端侧实时交互延迟 | 小子网实时预览 + 大子网高质量终稿 |
| **LitePose** (CVPR'22) | 2D 实时人体姿态估计 | 轻量级高分辨率骨干与解码头 | 移动端实时帧率 | 端侧高精度多人姿态跟踪 |
| **QuantumNAS** (HPCA'22) | 含噪量子机器学习（NISQ） | 量子超电路门拓扑 + 量子门幅值剪枝 | 真实量子处理器物理噪声（退相干/门误差） | 真机 MNIST-4 准确率 **47% $\to$ 85%** |
| **Flextron** (ICML'24) | 弹性大语言模型（7B） | 排序分组后的注意力头 + MLP 扩展通道 + 路由器 | 推理期动态延迟目标（手机/笔记本/云） | 同一套 7B 权重在线无缝多档自适应 |
| **Jet-Nemotron** (NeurIPS'25) | 长上下文混合 LLM（2B/4B） | 冻结 MLP，搜全注意力位置 + JetBlock + 头维 | 64K/256K 上下文 KV Cache 显存与带宽 | 64K 生成快 **$47\times$**，256K 解码快 **$53.6\times$** |

---

## 8. 深度推导与工程自测题

{% details 自测题 1：ProxylessNAS 双路径更新的显存账本与 Softmax 梯度验证 %}
**题目**：假设某层有 $N = 8$ 条候选算子路径，每条路径在 ImageNet（$B = 256$）下的前向激活显存均值为 $10\text{ GB}$，超网总权重与优化器状态占用 $1.5\text{ GB}$。
1. 请分别估算 DARTS 与 ProxylessNAS 在**权重更新步**和**架构参数更新步**的峰值 GPU 显存占用；
2. 请证明 ProxylessNAS 中期望硬件延迟正则项 $\mathbb{E}[\text{Lat}_l] = \sum_{i=1}^N p_i^{(l)} F_i$ 对架构参数 $\alpha_j^{(l)}$ 的偏导数等于 $p_j^{(l)}(F_j - \mathbb{E}[\text{Lat}_l])$。

**解析**：
1. **峰值 GPU 显存账本**：
   - **DARTS**：每次前向需同时缓存 8 条路径的全部激活，峰值显存 $\approx 1.5 + 8 \times 10 = \mathbf{81.5\text{ GB}}$（远超常规单卡显存）。
   - **ProxylessNAS 权重更新步**：二值门控 $g$ 为 one-hot 向量，仅激活 1 条路径，峰值显存 $\approx 1.5 + 1 \times 10 = \mathbf{11.5\text{ GB}}$。
   - **ProxylessNAS 架构参数更新步**：采用双路径采样（Two-Path Factorized Update），仅激活随机采样的 2 条路径，峰值显存 $\approx 1.5 + 2 \times 10 = \mathbf{21.5\text{ GB}}$。无论候选算子数 $N$ 增加到 8、16 还是 32，峰值显存始终锁定在 $O(1)$ 常数级！
2. **期望延迟梯度推导**：
   由于 $p_i = \frac{e^{\alpha_i}}{\sum_k e^{\alpha_k}}$，Softmax 的偏导满足 $\frac{\partial p_i}{\partial \alpha_j} = p_i(\delta_{ij} - p_j)$（其中 $\delta_{ij}$ 为 Kronecker delta）。代入链式法则：
   $$\frac{\partial \mathbb{E}[\text{Lat}_l]}{\partial \alpha_j} = \sum_{i=1}^{N} F_i \frac{\partial p_i}{\partial \alpha_j} = \sum_{i=1}^{N} F_i \, p_i (\delta_{ij} - p_j) = F_j p_j - p_j \sum_{i=1}^{N} p_i F_i = p_j \left(F_j - \mathbb{E}[\text{Lat}_l]\right)$$
   由此可见，凡是延迟高于期望均值 $F_j > \mathbb{E}[\text{Lat}_l]$ 的算子均获得正梯度，在梯度下降中被自动抑制。
{% enddetails %}

{% details 自测题 2：OFA 渐进式收缩的变换矩阵开销与跨平台成本摊销计算 %}
**题目**：
1. 某 OFA 网络包含 20 个弹性 Depthwise 卷积层，每层支持 $K \in \{7\times 7, 5\times 5, 3\times 3\}$，所有通道共享层内变换矩阵 $T_{7\to 5} \in \mathbb{R}^{25\times 25}$ 与 $T_{5\to 3} \in \mathbb{R}^{9\times 9}$。计算整个超网因引入变换矩阵所增加的**总参数量**（假设 FP32 存储），并说明为什么它不会增加部署后的推理延迟？
2. 某自动驾驶与消费电子企业需要为 $M = 50$ 个硬件与功耗档位定制视觉骨干网。假设 MnasNet 单目标耗时 40,000 GPUh，ProxylessNAS 单目标耗时 275 GPUh，OFA 一次性超网训练耗时 1,200 GPUh、单目标进化搜索耗时 0.04 GPUh（无重训）。若按每 GPU 小时 2 美元计费，比较三者的总算力账单。

**解析**：
1. **变换矩阵总参数量**：
   每层新增参数为 $25^2 + 9^2 = 625 + 81 = 706$ 个标量；20 层总计仅增加：
   $$20 \times 706 = \mathbf{14{,}120\text{ 个参数}} \approx 56.5\text{ KB（FP32）}$$
   相对整个超网数百万参数（十余 MB）占比不足 $0.3\%$！部署时，给定目标子网的卷积核尺寸（如 $3\times 3$），离线计算一次 $\operatorname{vec}(W_{3\times 3}) = T_{5\to 3} \cdot \operatorname{vec}\!\big((T_{7\to 5}\operatorname{vec}(W_{7\times 7}^{\text{center}}))^{\text{center}}\big)$ 并直接导出静态 $3\times 3$ 卷积核权重，推理引擎执行标准 $3\times 3$ 卷积，因此 **推理延迟与访存零额外开销**。
2. **50 平台总算力成本对比**：
   - **MnasNet**：$50 \times 40{,}000 = 2{,}000{,}000\text{ GPUh} \implies \mathbf{4{,}000{,}000\text{ 美元}}$；
   - **ProxylessNAS**：$50 \times 275 = 13{,}750\text{ GPUh} \implies \mathbf{27{,}500\text{ 美元}}$；
   - **OFA**：$1{,}200 + 50 \times 0.04 = 1{,}202\text{ GPUh} \implies \mathbf{2{,}404\text{ 美元}}$（较 MnasNet 节省 $99.94\%$，较 ProxylessNAS 节省 $91.3\%$）。
{% enddetails %}

{% details 自测题 3：长上下文 LLM 解码 Roofline 与 Jet-Nemotron 加速比底层验证 %}
**题目**：对照讲义 Slide 77 的 H100 64K 上下文实测数据：Qwen3-1.7B-Base 的 KV Cache 为 7,168 MB、生成吞吐为 61 tokens/s；Jet-Nemotron-2B 的 KV Cache 为 154 MB、生成吞吐为 2,885 tokens/s（约 $47.3\times$ 加速）。请从 GPU HBM 内存带宽受限（Memory-Bound）的角度分析：
1. 为什么在 64K 上下文下，增大 Jet-Nemotron 的总参数量（从 1.7B 增至 2B）反而获得了 $47\times$ 的生成加速？
2. 当上下文继续拉长至 256K 时，为什么 Jet-Nemotron-2B 的解码加速比会进一步扩大到 $53.6\times$？

**解析**：
1. **权重访存 vs KV Cache 访存的主导地位翻转**：
   - 在 FP16/BF16 下，1.7B 模型的权重体积仅约 **3.4 GB**，而 64K 上下文下的全注意力 KV Cache 高达 **7.17 GB**（若计入多请求批处理，KV Cache 占比更超过 90%）。每解码 1 个 Token，GPU 必须扫描全部权重与全部 KV Cache；
   - Jet-Nemotron-2B 将绝大部分层替换为固定状态大小的线性注意力 JetBlock，使 64K 下的总缓存体积暴降至 **154 MB（压缩 $46.5\times$）**！在大批处理（High-throughput Serving）场景下，各并发请求的权重读取可以共享摊销，而 KV Cache 必须按并发请求独立存储与读取，因此总访存瓶颈由 KV Cache 绝对主导。缓存缩小 $46.5\times$ 直接释放了并发批大小（Batch Size）与 HBM 有效带宽，从而兑现了 **$47\times$ 级别的吞吐飞跃**！
2. **256K 下的渐近优势扩大**：
   - 全注意力模型的 KV Cache 随上下文长度 $L$ 呈 $O(L)$ 线性增长（64K $\to$ 256K 扩大 $4\times$，单请求 KV Cache 飙升至约 28.7 GB），HBM 带宽与容量墙急剧恶化；
   - Jet-Nemotron-2B 仅在极少数层保留全注意力，其余线性注意力层的状态大小为 $O(1)$ 常数、完全不随 $L$ 增长，因此在超长上下文下两者的缓存体积比进一步拉开，推动解码加速比攀升至 **$53.6\times$**，同时预填充（Prefill）因大部分层从 $O(L^2)$ 降为 $O(L)$ 也实现了 **$6.1\times$** 的加速。
{% enddetails %}
