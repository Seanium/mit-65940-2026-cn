如果说前两讲的**剪枝（Pruning）**解决的是“**减少计算次数与权重个数**”，那么本讲开启的**量化（Quantization）**解决的则是“**降低每一次数据搬运和每一次算术运算的位宽代价**”。本精学指南从硅片级能耗与位宽编码出发，深度拆解 **IEEE FP32/FP16/BF16/FP8/INT4/FP4** 底层位格式、**K-Means 码本共享压缩**的梯度聚合与存储账本，以及**线性仿射量化（$r = S(q - Z)$）纯整数 GEMM / Conv** 的完整下标级推导与定点硬件实现，并配备可交互量化实验室与纯整数 NumPy 参考代码。

---

## 一、全栈定位与学习地图：为什么低比特是硬件效率的第一杠杆？

在 AI 系统的全栈优化中，量化处于**算法精度**与**硬件微架构（ALU + SRAM/DRAM 带宽）**的直接交汇点。从 Horowitz（IEEE ISSCC 2014，45 nm / 0.9 V 工艺）的硅片实测能耗出发，我们可以把量化的硬件收益拆成两条并行红利线：

| 收益维度 | 从 FP32 降至 INT8（$4\times$ 位宽缩减） | 底层硬件电路机理 |
| :--- | :--- | :--- |
| **存储容量 & 访存带宽** | 权重体积缩小 $4\times$；访存能耗线性下降约 $4\times$ | 片外 DRAM 访存能耗（数百 pJ/次）远超算术运算，位宽减半即有效带宽翻倍 |
| **算术逻辑单元（ALU）能耗** | 加法器能耗降 **$30\times$**（0.9 pJ → 0.03 pJ）；乘法器能耗降 **$18.5\times$**（3.7 pJ → 0.2 pJ） | 乘法器面积与翻转功耗与尾数/操作数位宽呈 **$O(N^2)$ 二次方**关系，且省去了浮点指数对齐与规格化移位电路 |
| **吞吐量（Throughput）** | GPU Tensor Core / CPU SIMD 吞吐量翻 $2\times\text{–}4\times$ | 同等硅片面积与寄存器位宽下可并行塞入 $4\times$ 数量的 INT8 乘加单元 |

```text
                ┌──────────────────────────────────────────┐
                │          深度学习推理的两大硬件瓶颈          │
                └──────────────┬───────────────┬───────────┘
                               │               │
                 Memory-Bound  │               │  Compute-Bound
              (Decode / 小 Batch)              (Prefill / Conv)
                               ▼               ▼
                ┌──────────────────┐   ┌───────────────────────┐
                │ 仅压缩存储/访存   │   │  同时压缩存储 + 计算    │
                │ K-Means 码本量化  │   │  线性仿射量化 (INT8)    │
                │ (W4A16 仅权重量化)│   │  纯整数 GEMM / Conv     │
                └──────────────────┘   └───────────────────────┘
```

<div class="callout" markdown="1">
**核心系统直觉**：不要把“量化”笼统看成一件事。**K-Means 码本量化**只压缩了左侧的**存储与访存**，运行时解码后仍走浮点 ALU；而**线性仿射量化**通过代数结构把缩放因子提到乘累加外部，才真正解锁了右侧**纯整数 ALU 的 $16\times\text{–}30\times$ 能效红利**。
</div>

---

## 二、底层数值格式深度拆解：从补码、IEEE 754 到 FP8 与 FP4

要设计或调试任何低比特量化内核，必须对计算机硬件中每一比特的权重与边界行为有像素级的掌控。

### 2.1 整数补码与定点数的代数等价性

为什么现代 CPU/GPU/NPU 几乎全部采用**二进制补码（Two's Complement）**而不是原码（Sign-Magnitude）？
1. **消除双零冗余**：$N$-bit 补码将 `100...0` 分配给 $-2^{N-1}$，表示范围 $[-2^{N-1}, 2^{N-1}-1]$ 比原码多表示一个负数，且 $0$ 编码唯一；
2. **加减法电路完全统一**：最高位权重为 $-2^{N-1}$，有符号加法与无符号加法共用同一套硬件全加器链（无需单独比较符号位与绝对值大小）。

进一步看**定点数（Fixed-Point）**（如 Slide 7 中的 8-bit Q3.4 格式 `0011.0001_2`）：
- 直接按位权展开：$0(-2^3)+0(2^2)+1(2^1)+1(2^0)+0(2^{-1})+0(2^{-2})+0(2^{-3})+1(2^{-4}) = 3.0625$；
- 硬件视角等价形式：把二进制位原封不动当作 8-bit 补码整数 $q = 49$，再乘以全局常数 $2^{-4} = 0.0625$，得 $49 \times 2^{-4} = 3.0625$。
- **深刻联系**：定点数本质上就是**缩放因子强制为 $S = 2^{-f}$、零点 $Z = 0$ 的对称线性量化**！而后续的通用线性量化只是把固定 2 的幂次步长推广到了任意实数步长 $S$ 和任意整数零点 $Z$。

### 2.2 IEEE 754 FP32 内部结构与“次规格化数”的几何意义

IEEE 754 FP32 将 32 比特划分为 **1-bit 符号位 $s$ + 8-bit 移码指数 $E$ + 23-bit 尾数 $M$**：

```text
 Bit:  31   30          23  22                                        0
      ┌───┬───────────────┬────────────────────────────────────────────┐
      │ s │  E (8 bits)   │               M (23 bits)                  │
      └───┴───────────────┴────────────────────────────────────────────┘
      Sign   Bias = 127        Fraction = sum_{i=1}^{23} b_{23-i} * 2^{-i}
```

#### 为什么必须引入次规格化数（Subnormal Numbers）？

在规格化数（$1 \le E \le 254$）中，为了省出 1 比特有效精度，IEEE 754 约定尾数隐含前导 `1`：
$$x = (-1)^s \times (1 + F) \times 2^{E - 127}$$
但如果 $E = 0$ 也套用这个公式，最小正数将是 $(1+0)\times 2^{-127}$，**不仅无法表示 $0$**，而且 $0$ 到最小正规格化数 $2^{-126}$ 之间会出现一个巨大的“空洞”（导致两个不等的极小数相减发生突然下溢变成 $0$，破坏 $x - y = 0 \iff x = y$）。

因此 IEEE 754 对 $E = 0$ 做出两条精妙规定：
1. 取消隐含前导 `1`（改为 $0 + F$）；
2. **指数固定为 $1 - \text{Bias} = -126$**（而非 $0 - 127 = -127$！）。

请验证为什么指数必须定为 $1 - 127 = -126$：
- **最大正次规格化数**（`0 | 00000000 | 111...1`）：$(1 - 2^{-23}) \times 2^{-126}$；
- **最小正规格化数**（`0 | 00000001 | 000...0`）：$1.0 \times 2^{-126}$；
- 两者差值恰好等于次规格化区间的均匀步长 $2^{-23} \times 2^{-126} = 2^{-149}$！如果错把次规格化指数定成 $-127$，最大次规格化数会掉到 $(1-2^{-23})\times 2^{-127}$，与 $2^{-126}$ 之间又会裂开一条 $2^{-127}$ 的缝隙。这种无缝衔接被称为**渐进下溢（Gradual Underflow）**。

![Lecture 5 Slide 10：IEEE 754 FP32 规格化数（0.265625 编码）与次规格化数（±0 编码）对照](/assets/images/lec05_s10.png)

#### IEEE 754 的 NaN 编码浪费为何在 FP8 中必须被打破？

当 $E = 255$（全 `1`）时，IEEE 754 规定 $F = 0$ 表示 $\pm\infty$，而所有 $F \neq 0$ 全部表示 `NaN`。在 32-bit 空间中，这消耗了 $2 \times (2^{23} - 1) \approx 1.67 \times 10^7$ 个编码（占总空间 $1/256 \approx 0.39\%$），尚可接受；但在仅剩 256 个编码的 **8-bit 浮点（FP8）**中，沿用该规则会一口气浪费掉多达 $16\text{–}14$ 个宝贵编码（占总空间 **6.25%**）！

![Lecture 5 Slide 15：IEEE 754 FP32 中 ±∞ 与 NaN 的位编码分布及低比特编码浪费提示](/assets/images/lec05_s15.png)

### 2.3 FP32 / FP16 / BF16 / FP8 全维度硬核参数对照表

在深度学习训练与推理中，决定格式选型的铁律是：**Exponent 位宽决定动态范围（防溢出/下溢），Mantissa 位宽决定相对精度（机器精度 $\epsilon_{\text{mach}} = 2^{-M}$）**。

| 格式 | 布局 (S-E-M) | Bias | 最小正次规格化数 | 最小正规格化数 | 最大有限值 | 机器精度 $2^{-M}$ | 工程核心特性 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP32** | 1-8-23 | 127 | $2^{-149} \approx 1.4\times 10^{-45}$ | $2^{-126} \approx 1.18\times 10^{-38}$ | $\approx 3.40\times 10^{38}$ | $1.19\times 10^{-7}$ | 黄金基准，累加与主权重标准 |
| **FP16** | 1-5-10 | 15 | $2^{-24} \approx 5.96\times 10^{-8}$ | $2^{-14} \approx 6.10\times 10^{-5}$ | $65504$ | $9.77\times 10^{-4}$ | 精度高于 BF16，但极易上溢/下溢，训练需 **Loss Scaling** |
| **BF16** | 1-8-7 | 127 | $2^{-133} \approx 9.18\times 10^{-41}$ | $2^{-126} \approx 1.18\times 10^{-38}$ | $\approx 3.39\times 10^{38}$ | $7.81\times 10^{-3}$ | **高 16 位与 FP32 完全一致**！硬件截断即转换，无需 Loss Scaling |
| **FP8 E4M3** | 1-4-3 | 7 | $2^{-9} = 0.001953$ | $2^{-6} = 0.015625$ | **$448$** | $0.125$ | **无 INF**，仅 `S.1111.111` 为 NaN；回收 `E=15` 段使最大值翻倍（240→448），专攻**前向权重/激活** |
| **FP8 E5M2** | 1-5-2 | 15 | $2^{-16} \approx 1.53\times 10^{-5}$ | $2^{-14} \approx 6.10\times 10^{-5}$ | **$57344$** | $0.25$ | 沿用 IEEE 规则（含 INF/NaN），与 FP16 共享 5-bit 指数，专攻**反向梯度** |

<div class="callout" markdown="1">
**为什么大模型混合精度训练首选 BF16 + FP8（前向 E4M3 / 反向 E5M2）？**
1. **BF16 vs FP16**：神经网络对**动态范围**远比对**尾数精度**敏感。BF16 直接截取 FP32 的高 16 位（`1S + 8E + 7M`），指数范围完全对齐 FP32，彻底告别 FP16 训练中梯度下溢成 0 的噩梦；
2. **FP8 E4M3 vs E5M2**：前向传播的权重与激活值分布较集中，需要更精细的 3-bit 尾数分辨力（E4M3，相对误差 $\le 6.25\%$）；而反向传播的梯度跨越多个数量级且尾部极小，必须用 5-bit 指数保住动态范围（E5M2，动态范围扩大超 $100\times$）。
</div>

### 2.4 极低比特：INT4 与 FP4（E1M2 / E2M1 / E3M0）的分布匹配性

当位宽压榨到 4-bit（总共只有 16 个状态）时，不同格式如何分配这 16 个刻度直接决定了量化信噪比（SQNR）：

![Lecture 5 Slide 21：INT4 与 FP4（E1M2、E2M1、E3M0）的位布局与非均匀数轴分布](/assets/images/lec05_s21.png)

观察 Slide 21 的数轴分布，可以发现极富启发性的几何规律：
- **INT4**：刻度间距恒定为 $1$（`0, 1, 2, 3, 4, 5, 6, 7`）。如果权重服从**均匀分布**，INT4 最优；但神经网络权重通常服从**高斯分布或拉普拉斯分布**（大量权重聚集在 0 附近，少数大值分布在尾部）。
- **FP4 (E1M2)**：由于指数仅 1 位（$E \in \{0, 1\}$），次规格化区间 `0, 0.5, 1, 1.5` 与规格化区间 `2, 2.5, 3, 3.5` 步长恰好都是 `0.5`，因此 E1M2 退化为了**带 $\pm 0$ 的均匀量化**（反而比 INT4 浪费了一个编码给 $-0$）。
- **FP4 (E2M1)**（NVIDIA Blackwell / NVFP4 与 OCP MXFP4 的核心格式！）：刻度为 $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$（注：原 Slide 21 中 `0111` 算式末位印成 `=1` 属印刷笔误，正确值为 $(1+0.5)\times 2^{3-1} = 6$）。它在零点附近步长密（$0.5$）、在尾部步长疏（$1 \to 2$），**天然贴合钟形（高斯）权重分布的密度曲线**，极大降低了总体均方量化误差！
- **FP4 (E3M0)**：完全放弃尾数位，退化为纯 2 的幂次对数刻度 $\pm\{0, 0.25, 0.5, 1, 2, 4, 8, 16\}$。动态范围极大（$64\times$），且乘以 $2^k$ 在硬件上可转化为移位操作，但相邻刻度相对误差高达 $50\%$，仅适合极长尾分布。

---

## 三、交互式量化实验室：亲手验证位宽、对称性与误差边界

在进入 K-Means 与线性量化的深度数学推导之前，请使用下方交互实验室，实时调节**位宽（2/4/8-bit）**、**量化模式（非对称 / 对称）**、**数据分布（高斯 / 含离群值）**以及**缩放策略**，直观观察每个量化格点（Grid Level）、零点偏移 $Z$ 与均方量化误差（MSE / SQNR）的变化：

<div data-widget="mit-quant-lab"></div>

> **实验观察指引**：
> 1. 将位宽调至 **2-bit**，对比非对称量化与对称量化在偏斜分布（如 ReLU 后非负激活）上的格点利用率——你会直观看到对称量化为何白白浪费了一半负数编码空间；
> 2. 注入少量大离群值（Outlier），观察 Min-Max 缩放因子 $S$ 如何瞬间膨胀，把绝大多数正常权重全部挤压到寥寥几个整数桶内（这也为第 6 讲的 KL/MSE 校准与第 13 讲的 SmoothQuant/AWQ 埋下伏笔）。

---

## 四、基于 K-Means 的权重量化深度剖析（Deep Compression）

### 4.1 码本压缩率公式与临界参数量分析

假设某一层有 $M$ 个 FP32 权重，使用 $N$-bit 索引指向一个包含 $K = 2^N$ 个 FP32 聚类中心的码本（Codebook）。其精确压缩比为：

$$R(M, N) = \frac{32 M}{N M + 32 \cdot 2^N} = \frac{32}{N + \frac{2^{N+5}}{M}}$$

从分母的额外项 $\frac{2^{N+5}}{M}$ 可以直接算出**码本开销的临界条件**：
- **Slide 28 的 $4\times 4$ 玩具示例**（$M = 16,\ N = 2$）：码本占 $128\text{ bit}$（16 B），反而比索引本身 $32\text{ bit}$（4 B）大 4 倍！因此压缩比只有 $512 / 160 = 3.2\times$，远低于理论极限 $32 / 2 = 16\times$；
- **真实全连接层**（例如 VGG-16 `fc6` 层 $M \approx 1.03\times 10^8$，取 $N = 4$）：码本仅占 $32 \times 16 = 512\text{ bit} = 64\text{ B}$，额外项 $\frac{512}{10^8} \approx 5\times 10^{-6}$ 完全可忽略，压缩比精准收敛到 $\frac{32}{4} = 8\times$；
- **极小深度可分离卷积层**（如 $3\times 3$ depthwise conv 通道数较少时，若 $N=8$）：$2^{8+5} = 8192\text{ bit}$ 的码本可能比该层所有权重本身还要大！因此工程上对小层必须降低 $N$ 或跨层共享码本。

### 4.2 共享码本微调的链式法则严格推导

为什么 Slide 30 可以直接把同一聚类内的所有权重梯度**求和（而非求平均）**去更新聚类中心？这并不是启发式技巧，而是微积分链式法则的**精确数学结论**：

设权重矩阵 $W$ 中的每个元素 $w_{ij}$ 通过聚类映射索引 $I(i,j) \in \{0, 1, \dots, K-1\}$ 共享码本参数向量 $\mathbf{c} = (c_0, c_1, \dots, c_{K-1})$，即：
$$w_{ij} = c_{I(i,j)}$$
将损失函数 $\mathcal{L}(W)$ 视为关于聚类中心 $c_k$ 的复合函数，由多元函数求导的**链式法则**：

$$\frac{\partial \mathcal{L}}{\partial c_k} = \sum_{i,j} \frac{\partial \mathcal{L}}{\partial w_{ij}} \cdot \frac{\partial w_{ij}}{\partial c_k} = \sum_{i,j} \frac{\partial \mathcal{L}}{\partial w_{ij}} \cdot \mathbb{1}\big[I(i,j) = k\big] = \sum_{(i,j) \in C_k} g_{ij}$$

其中 $\mathbb{1}[\cdot]$ 为指示函数。因此，梯度下降更新公式精确为：
$$c_k^{(t+1)} = c_k^{(t)} - \eta \sum_{(i,j) \in C_k} g_{ij}$$

![Lecture 5 Slide 30：K-Means 权重量化微调——反向传播梯度按簇分组（Group By）、求和归约（Reduce）并更新聚类中心](/assets/images/lec05_s30.png)

对照 Slide 30 逐步核对 4 个簇的更新（设学习率 $\eta = 1$）：
- 簇 `3`（蓝，中心 `2.00`）：成员梯度 $(-0.03) + 0.12 + 0.02 + (-0.07) = +0.04 \implies 2.00 - 0.04 = \mathbf{1.96}$；
- 簇 `2`（粉，中心 `1.50`）：成员梯度 $0.03 + 0.01 + (-0.02) = +0.02 \implies 1.50 - 0.02 = \mathbf{1.48}$；
- 簇 `1`（橙，中心 `0.00`）：成员梯度 $0.02 + (-0.01) + 0.01 + 0.04 + (-0.02) = +0.04 \implies 0.00 - 0.04 = \mathbf{-0.04}$；
- 簇 `0`（绿，中心 `-1.00`）：成员梯度 $(-0.01) + (-0.02) + (-0.01) + 0.01 = -0.03 \implies -1.00 - (-0.03) = \mathbf{-0.97}$。

### 4.3 为什么 Deep Compression + SqueezeNet 能达到 $510\times$ 压缩，且硬件瓶颈在哪？

Deep Compression 的惊人压缩率来自**四个正交维度的乘性叠加**：
1. **紧凑架构先验（SqueezeNet Fire Module）**：用 $1\times 1$ 瓶颈层替代大量 $3\times 3$ 卷积，原生缩减参数量 $50\times$（240 MB → 4.8 MB）；
2. **非结构化剪枝（Pruning）**：消除冗余连接，缩减非零权重个数；
3. **非均匀 K-Means 量化（Weight Sharing）**：消除权重数值精度冗余，降低每权重比特数；
4. **霍夫曼编码（Huffman Coding）**：利用聚类索引与稀疏间距的非均匀概率分布逼近香农熵极限，无损再压 $20\%\text{–}30\%$。

然而，审视 Slide 43 的运行时计算管线，就会发现 K-Means 量化的硬件软肋：

```text
  [Flash / DRAM]                       [On-Chip Compute]
  2-bit / 4-bit Index ──┐
                        ├──► LUT Lookup (Decode) ──► FP32 Weight ──┐
  FP32 Codebook ────────┘                                          ├──► FP32 Conv/GEMM ──► FP32 Output
  FP32 Activation Input ───────────────────────────────────────────┘
```

- **算力受限（Compute-Bound）场景下无加速甚至变慢**：通用 CPU/GPU 缺乏单周期非规则查表反量化指令，解码过程消耗额外寄存器与指令周期，而乘累加仍在高能耗的 FP32 ALU 上运行；
- **现代衍生生命力（Memory-Bound 场景重生）**：在大语言模型（LLM）低 Batch 自回归解码（Decode）阶段，瓶颈几乎完全在于**从 HBM 读取权重矩阵的显存带宽**。此时非均匀码本/查表量化（如 NF4 / LUT-GEMM / Vector Quantization）即使解码回 FP16 计算，依然能凭借大幅降低的权重访存字节数换取显著端到端加速！

---

## 五、线性仿射量化与纯整数 GEMM/Conv 完整推导

为了让存储和计算**同时**落入低比特整数域，我们必须放弃任意非均匀的聚类中心，转而采用具有良好代数封闭性的**线性仿射量化（Linear Affine Quantization）**。

### 5.1 仿射映射、量化/反量化互逆算子与零点约束

线性量化的核心映射关系定义为：

$$r = S(q - Z) \quad \text{（反量化 / Dequantize）}$$

对应的正向**量化算子（Quantize）**为：

$$q = \text{clip}\!\left(\text{round}\!\left(\frac{r}{S}\right) + Z,\ q_{\min},\ q_{\max}\right)$$

其中 $q \in [q_{\min}, q_{\max}] \cap \mathbb{Z}$（对于 $N$-bit 补码有符号整数，$q_{\min} = -2^{N-1},\ q_{\max} = 2^{N-1}-1$）。

![Lecture 5 Slide 47：线性仿射量化数值全流程（4×4 权重、2-bit 整数映射、Z=-1、S=1.07 与逐元素量化误差）](/assets/images/lec05_s47.png)

#### 为什么零点 $Z$ 必须是整数？

若将 $Z$ 保留为浮点数，反量化 $S(q - Z)$ 在实数 $r=0$ 处未必对应任何整数 $q$。在神经网络中，**精确表示 $r = 0$ 具有极端重要性**：
1. **卷积零填充（Zero-Padding）**：特征图边界需要填入大量精确的 `0`，若 `0` 存在量化偏移 $\Delta_0 \neq 0$，每过一层卷积边界就会注入人为直流偏置，逐层累积破坏特征；
2. **ReLU 稀疏性**：ReLU 后通常有 $50\%$ 以上的激活值严格为 `0`，整数零点 $Z$ 确保所有零值精确落在整数刻度 $q = Z$ 上，量化误差严格为 $0$。

将两端点 $r_{\min} = S(q_{\min} - Z)$ 与 $r_{\max} = S(q_{\max} - Z)$ 联立，立即解得非对称量化参数：

$$S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}, \qquad Z = \text{clip}\!\left(\text{round}\!\left(q_{\min} - \frac{r_{\min}}{S}\right),\ q_{\min},\ q_{\max}\right)$$

> **工程细节**：当原浮点区间 $[r_{\min}, r_{\max}]$ 不包含 $0$（例如全正区间 $[1.0, 5.0]$）时，必须先扩展范围至 $[\min(r_{\min}, 0),\ \max(r_{\max}, 0)]$，否则计算出的 $Z$ 会落在 $[q_{\min}, q_{\max}]$ 之外，导致 `clip` 之后 $r = 0$ 依然无法精确表示！

### 5.2 矩阵乘法 $Y = WX$ 的精确下标级纯整数推导

讲义中的矩阵简写 $q_W q_X - Z_W q_X - Z_X q_W + Z_W Z_X$ 容易让初学者忽略**内积维 $K$ 的求和维度与广播形状**。下面我们写出矩阵乘法 $Y \in \mathbb{R}^{M\times N} = W \in \mathbb{R}^{M\times K} \cdot X \in \mathbb{R}^{K\times N}$ 在单个输出元素 $(i, j)$ 上的**精确下标级展开**：

$$Y_{ij} = \sum_{k=1}^{K} W_{ik} X_{kj}$$

将 $Y_{ij} = S_Y(q_{Y,ij} - Z_Y)$、$W_{ik} = S_W(q_{W,ik} - Z_W)$、$X_{kj} = S_X(q_{X,kj} - Z_X)$ 代入：

$$S_Y(q_{Y,ij} - Z_Y) = \sum_{k=1}^{K} S_W(q_{W,ik} - Z_W) \cdot S_X(q_{X,kj} - Z_X)$$

因为 $S_W, S_X$ 是整个张量（或逐通道）共享的标量，可以直接提出求和号 $\sum_{k=1}^{K}$ 之外！这是**线性量化能实现纯整数计算的唯一代数奇迹**（K-Means 非线性码本无法提出公共缩放因子，因而无法做到）：

$$q_{Y,ij} = Z_Y + \frac{S_W S_X}{S_Y}\left[ \underbrace{\sum_{k=1}^{K} q_{W,ik} q_{X,kj}}_{\text{(1) 核心 INT-N GEMM}} - \underbrace{Z_W \sum_{k=1}^{K} q_{X,kj}}_{\text{(2) 依赖输入 X，运行时开销大}} - \underbrace{Z_X \sum_{k=1}^{K} q_{W,ik}}_{\text{(3) 仅依赖权重 W，可离线预计算}} + \underbrace{K Z_W Z_X}_{\text{(4) 标量常数，可离线预计算}} \right]$$

看清下标后，各项的计算复杂度一目了然：
- 项 **(1)**：主矩阵乘，复杂度 $O(MNK)$，全部为 $N$-bit 整数乘法，在 **INT32** 累加器中求和；
- 项 **(2)**：对输入矩阵 $q_X$ 的每一列求列和（复杂度 $O(KN)$），**每次推理输入不同都必须实时重算**，且需乘以 $Z_W$；
- 项 **(3)**：对权重矩阵 $q_W$ 的每一行求行和 $w_{\text{row\_sum}}[i] = \sum_{k=1}^K q_{W,ik}$，结果只是一个长度为 $M$ 的 INT32 向量！由于模型部署后 $q_W$ 和 $Z_X$ 固定，可完全**离线预计算**；
- 项 **(4)**：注意它乘了内积维长度 **$K$**（很多推导容易漏掉系数 $K$！）。

### 5.3 为什么权重强制对称量化（$Z_W = 0$）？全范围 vs 受限范围模式

为了彻底干掉运行时动态项 **(2)** $-Z_W \sum_k q_{X,kj}$ 与常数项 **(4)** $K Z_W Z_X$，工业界（TFLite、TensorRT、ONNX Runtime、PyTorch Quantization）几乎一律约定：**权重采用对称线性量化（$Z_W = 0$），激活可保留非对称量化（$Z_X \neq 0$，以适配 ReLU 非负偏斜分布）**。

对称量化中令 $Z = 0$，浮点对称区间取 $[-|r|_{\max}, |r|_{\max}]$，工程上存在两种常见标定模式：

| 对称量化模式 | 整数有效区间 $[q_{\min}, q_{\max}]$ | 缩放因子公式 $S$ | 工程优缺点与代表框架 |
| :--- | :---: | :---: | :--- |
| **全范围模式（Full Range Mode，Slide 59）** | $[-2^{N-1},\ 2^{N-1}-1]$（INT8 为 $[-128, 127]$） | $S = \dfrac{|r|_{\max}}{2^{N-1}}$ | 充分利用全部 $2^N$ 个整数编码（尤其在 2/4-bit 下极为宝贵）；但正端点 $+|r|_{\max}$ 映射到 $2^{N-1}-1$ 处有轻微非对称截断 |
| **受限范围模式（Restricted Range Mode）** | $[-(2^{N-1}-1),\ 2^{N-1}-1]$（INT8 为 $[-127, 127]$） | $S = \dfrac{|r|_{\max}}{2^{N-1}-1}$ | 严格正负对称；同时在部分旧式 ARM/x86 SIMD（如 `VPMADDUBSW`）中避免 $(-128)\times(-128)$ 累加饱和溢出（TFLite 常用） |

### 5.4 偏置融合（Bias Folding）与卷积层推广

加入偏置向量 $b \in \mathbb{R}^{M}$ 后（全连接层 $Y_{ij} = \sum_k W_{ik} X_{kj} + b_i$），令 $Z_W = 0$，并聪明地将偏置量化为 **INT32**，设定 $Z_b = 0,\ S_b = S_W S_X$，即：

$$q_{b,i} = \text{round}\!\left(\frac{b_i}{S_W S_X}\right) \in \text{INT32}$$

此时偏置与零点补偿项完美融合为一个**离线预计算的 INT32 有效偏置向量 $q_{\text{bias}} \in \mathbb{Z}^M$**：

$$q_{\text{bias}, i} = q_{b,i} - Z_X \sum_{k=1}^{K} q_{W,ik}$$

最终全连接层与卷积层的纯整数推理方程极其简洁：

$$q_{Y,ij} = \text{clip}\!\left(\text{round}\!\left(\frac{S_W S_X}{S_Y}\left[\sum_{k=1}^{K} q_{W,ik} q_{X,kj} + q_{\text{bias},i}\right]\right) + Z_Y,\ q_{\min},\ q_{\max}\right)$$

对于卷积层 $Y = \text{Conv}(W, X) + b$，令 $q_{\text{bias}} = q_b - \text{Conv}(q_W, Z_X)$（即对每个输出通道 $c_{\text{out}}$，计算 $q_{b,c_{\text{out}}} - Z_X \sum_{c_{\text{in}}, k_h, k_w} q_{W}[c_{\text{out}}, c_{\text{in}}, k_h, k_w]$），即可得到完全同构的纯整数硬件数据流管线：

```text
  qX (INT8) ──┐
              ├──► INT8×INT8 MAC ──► Acc (INT32) ──► (+) ──► Mul(M0) + Shift(>> n) ──► (+) ──► Clip ──► qY (INT8)
  qW (INT8) ──┘                                       ▲                                 ▲
                                                      │                                 │
                                          q_bias (INT32, 离线预计算)                Z_Y (INT8)
                                         = q_b - Z_X * sum(q_W)
```

### 5.5 消除最后一次浮点运算：定点重缩放（Dyadic Requantization）

上式中唯一残存的浮点数是缩放比 $M = \frac{S_W S_X}{S_Y}$。在实测网络中，由于累加后输出激活方差与输入激活同量级，而 $S_W$ 通常远小于 1，经验上 $M$ 总是严格落在 $(0, 1)$ 区间内。

将其规范化为二进制科学计数法形式（Slide 56）：

$$M = \frac{S_W S_X}{S_Y} = 2^{-n} M_0, \qquad M_0 \in [0.5, 1),\ n \in \mathbb{Z}_{\ge 0}$$

**硬件定点化实现（以 31-bit 定点乘数为例）**：
1. **离线编码**：将浮点 $M_0 \in [0.5, 1)$ 放大 $2^{31}$ 倍并取整，得到一个 32-bit 整数常数：
   $$M_{\text{int}} = \text{round}(M_0 \cdot 2^{31}) \in [2^{30}, 2^{31}]$$
2. **运行时定点乘与移位**：对 32-bit 累加结果 $\text{acc} = \sum_k q_W q_X + q_{\text{bias}}$ 执行 64-bit 整数乘法并四舍五入右移 $(31 + n)$ 位：
   $$\text{scaled} = \left\lfloor \frac{\text{acc} \cdot M_{\text{int}} + 2^{30 + n}}{2^{31 + n}} \right\rfloor = \big(\text{acc} \cdot M_{\text{int}} + (1 \ll (30 + n))\big) \gg (31 + n)$$
   （其中加上 $2^{30+n}$ 等价于给小数部分加 $0.5$ 后向下取整，即硬件级的 **Round-to-Nearest** 舍入！在 ARM NEON 上可直接映射为 `SQRDMULH` + 舍入右移指令，全程零浮点指令！）

### 5.6 完整可运行参考实现：纯整数 INT8 线性层端到端验证

以下 Python / NumPy 代码完整复现了从 FP32 线性层到**零浮点指令纯整数推理**的全部数学步骤（对称权重量化 + 非对称激活量化 + INT32 偏置融合 + 定点重缩放 $2^{-n} M_0$），读者可直接运行核对数值误差：

```python
import math
import numpy as np


def quantize_asymmetric(x: np.ndarray, bits: int = 8):
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    rmin = min(float(x.min()), 0.0)
    rmax = max(float(x.max()), 0.0)
    scale = (rmax - rmin) / (qmax - qmin) if rmax > rmin else 1.0
    zp = int(np.clip(np.round(qmin - rmin / scale), qmin, qmax))
    q = np.clip(np.round(x / scale) + zp, qmin, qmax).astype(np.int8)
    return q, scale, zp


def quantize_symmetric_full_range(w: np.ndarray, bits: int = 8):
    # Slide 59: Full range mode S = |r|_max / 2^{N-1}, Z = 0
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    rmax = float(np.max(np.abs(w)))
    scale = rmax / (1 << (bits - 1)) if rmax > 0 else 1.0
    q = np.clip(np.round(w / scale), qmin, qmax).astype(np.int8)
    return q, scale, 0


def quantize_multiplier(real_multiplier: float):
    # 将 M = S_W * S_X / S_Y 分解为 M0 * 2^{-n}, M0 in [0.5, 1)
    assert 0.0 < real_multiplier < 1.0
    m0, exp = math.frexp(real_multiplier)  # real_multiplier = m0 * 2^exp, m0 in [0.5, 1)
    n = -exp
    m_int = int(round(m0 * (1 << 31)))
    return m_int, n


def integer_only_linear(qW, qX, q_bias, m_int, shift_n, Z_Y, bits=8):
    """纯整数推理内核：零浮点运算！"""
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    # 1. INT8 x INT8 乘累加到 INT32，并加上离线预计算的 INT32 q_bias
    acc = qW.astype(np.int32) @ qX.astype(np.int32) + q_bias[:, None]
    # 2. 定点重缩放：(acc * M_int + rounding_offset) >> (31 + n)
    total_shift = 31 + shift_n
    rounding = np.int64(1) << (total_shift - 1)
    prod = acc.astype(np.int64) * np.int64(m_int)
    scaled = (prod + rounding) >> total_shift
    # 3. 加输出零点并截断回 INT8
    qY = np.clip(scaled + Z_Y, qmin, qmax).astype(np.int8)
    return qY


# === 端到端数值验证 ===
rng = np.random.default_rng(42)
W = rng.normal(0.0, 0.25, size=(64, 128)).astype(np.float32)
X = np.maximum(rng.normal(0.5, 1.0, size=(128, 16)), 0.0).astype(np.float32)  # ReLU 激活
b = rng.normal(0.0, 0.1, size=(64,)).astype(np.float32)

Y_fp32 = W @ X + b[:, None]

# 离线量化权重与校准输入/输出参数
qW, S_W, Z_W = quantize_symmetric_full_range(W, bits=8)  # Z_W = 0
qX, S_X, Z_X = quantize_asymmetric(X, bits=8)
_, S_Y, Z_Y = quantize_asymmetric(Y_fp32, bits=8)

# 离线预计算 INT32 融合偏置：q_bias = q_b - Z_X * sum_k(q_W)
q_b = np.round(b / (S_W * S_X)).astype(np.int32)
q_bias = q_b - np.int32(Z_X) * np.sum(qW.astype(np.int32), axis=1)
m_int, shift_n = quantize_multiplier(S_W * S_X / S_Y)

# 纯整数推理
qY = integer_only_linear(qW, qX, q_bias, m_int, shift_n, Z_Y, bits=8)
Y_dequant = S_Y * (qY.astype(np.float32) - Z_Y)

rel_err = np.linalg.norm(Y_fp32 - Y_dequant) / np.linalg.norm(Y_fp32)
print(f"FP32 vs 纯整数 INT8 相对 L2 误差: {rel_err:.4%}")
```

---

## 六、深度推导与自测思考题

{% details 深度自测 1：FP8 E4M3 放弃 INF 后究竟多出多少个有效有限数？手算编码边界 %}
**问题**：IEEE 754 标准风格的 8-bit 浮点若采用 1S-4E-3M（Bias = 7），按标准规则 `E = 1111_2` 全部留给 $\pm\infty$ 和 `NaN`。NVIDIA FP8 E4M3 取消了 $\pm\infty$ 且仅保留 `S.1111.111` 为 `NaN`。请计算：
1. 按标准 IEEE 规则时，E4M3 的最大有限正数是多少？
2. 采用 NVIDIA FP8 E4M3 规则后，一共多出了多少个有限数编码？最大有限正数提升了多少倍？

**解答**：
1. **标准 IEEE 规则**：最大规格化指数为 $E = \texttt{1110}_2 = 14$，最大尾数为 $M = \texttt{111}_2 = \frac{7}{8} = 0.875$。因此最大有限正数为：
   $$(1 + 0.875) \times 2^{14 - 7} = 1.875 \times 128 = \mathbf{240}$$
2. **NVIDIA FP8 E4M3 规则**：`E = 1111_2 = 15` 这一整段共有 $2 \times 8 = 16$ 个编码（正负各 8 个）。仅保留 `0.1111.111` 和 `1.1111.111` 作为 `NaN`（2 个编码），其余 **$14$ 个编码**全部回收为有限规格化数！
   最大有限正数编码为 `0.1111.110`（$E = 15,\ F = \frac{6}{8} = 0.75$）：
   $$(1 + 0.75) \times 2^{15 - 7} = 1.75 \times 256 = \mathbf{448}$$
   仅改动 `E = 15` 的语义，就让动态范围上界从 $240$ 几乎翻倍到 $448$（提升 $1.87\times$），对前向激活值分布的防截断意义重大！
{% enddetails %}

{% details 深度自测 2：卷积层边界 Zero-Padding 与 q_bias 预计算的隐蔽工程陷阱 %}
**问题**：在 Slide 65 的卷积公式 $q_{\text{bias}} = q_b - \text{Conv}(q_W, Z_X)$ 中，若卷积层带有 `padding = 1`（在特征图四周补实数 $0$），那么在**输出特征图的边缘像素处**，输入窗口会踩到 Padding 区域。此时直接对整个特征图使用同一个常数通道偏置 $q_{\text{bias}}[c_{\text{out}}]$ 会不会出错？应当如何正确实现 Padding？

**解答**：
- **核心洞察**：如果 Padding 填入的是整数 **`0`**，那么反量化后对应的实数将是 $S_X(0 - Z_X) = -S_X Z_X \neq 0$！这相当于在图片四周填了一圈非零常数，会严重污染边缘卷积输出！
- **正确做法（极易踩坑！）**：在纯整数卷积中，Zero-Padding 必须向输入张量 $q_X$ 的边界填入**输入零点 $Z_X$**（而非整数 `0`）！因为 $S_X(Z_X - Z_X) = 0$，填 $Z_X$ 才代表真正的实数零填充。
- 并且，当 Padding 填入 $Z_X$ 后，无论滑动窗口位于特征图中央还是边缘，窗口中每个位置对应的零点常数永远都是 $Z_X$，此时离线预计算的逐通道标量 $q_{\text{bias}}[c_{\text{out}}] = q_{b, c_{\text{out}}} - Z_X \sum_{c_{\text{in}}, k_h, k_w} q_W[c_{\text{out}}, c_{\text{in}}, k_h, k_w]$ 在**中心像素和边缘像素上完全精确一致**！
{% enddetails %}

{% details 深度自测 3：为什么 INT8 × INT8 乘累加必须使用 INT32 累加器？INT16 何时会溢出？ %}
**问题**：假设采用全范围 INT8 量化（$q_W, q_X \in [-128, 127]$），执行内积长度为 $K$ 的点积累加 $\text{acc} = \sum_{k=1}^{K} q_{W,k} q_{X,k}$。
1. 如果使用 **INT16**（范围 $[-32768, 32767]$）作为累加器，最坏情况下内积长度 $K$ 达到多少就可能溢出？
2. 如果使用 **INT32**（范围 $[-2^{31}, 2^{31}-1]$）作为累加器，安全不溢出的最大内积长度 $K$ 是多少？这能否覆盖现代 CNN 与 LLM 的所有线性层？

**解答**：
1. 单次 INT8 乘积的最大绝对值为 $(-128) \times (-128) = 16384 = 2^{14}$。
   对于 **INT16** 累加器，正上界为 $2^{15} - 1 = 32767$。只要 **$K \ge 2$**（两个 $-128 \times -128$ 相加等于 $32768 > 32767$），INT16 在第 2 次乘加就可能发生有符号溢出！因此 INT16 累加器在通用神经网络中极不安全。
2. 对于 **INT32** 累加器，正上界为 $2^{31} - 1$。最坏不溢出条件为：
   $$K \cdot 2^{14} \le 2^{31} - 1 \implies K \le 2^{17} - 1 = \mathbf{131{,}071}$$
   现代 ResNet $3\times 3$ 卷积的最大内积维为 $512 \times 9 = 4608$，Llama-70B FFN 层的隐藏维为 $28672$，均远小于 $131{,}071$。因此 **INT32 累加器既保证了绝大多数网络绝对不会溢出，又恰好匹配主流 CPU/GPU 的原生 32-bit 寄存器位宽**。
{% enddetails %}

---

## 七、本讲核心知识脉络与下讲预告

- **本讲解决了“如何表示”与“如何纯整数计算”**：掌握了 IEEE 浮点/FP8/FP4 位结构、K-Means 码本共享（省存储）以及线性仿射量化 $r = S(q - Z)$（同时省存储与省算力）。
- **留待 Lecture 06（Quantization Part II）解决的核心问题**：
  1. 激活张量的 $[r_{\min}, r_{\max}]$ 在部署前并不知道，如何通过校准集（Min-Max、KL 散度、MSE）做**训练后量化（PTQ）**？
  2. 线性量化的粒度选择（Per-Tensor vs Per-Channel vs Per-Group）以及 **BatchNorm 折叠**；
  3. 如何在训练过程中模拟量化误差，利用**直通估计器（STE）**完成**量化感知训练（QAT）**；
  4. 极致的 1-bit **二值网络（BNN / XNOR-Net）**与 2-bit **三值网络（TWN / TTQ）**如何用 XNOR + Popcount 替代乘法器。
