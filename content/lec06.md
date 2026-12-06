本讲承接 Lecture 05 的数值表示与仿射量化基础，系统展开神经网络量化的完整工程方法论（共 80 页讲义，对应 MIT 6.5940 Fall 2026 `Lec06-Quantization-II.pdf`）。内容涵盖五个核心模块：**线性量化回顾**、**训练后量化（PTQ）的粒度/动态范围裁剪/自适应舍入**、**量化感知训练（QAT）与直通估计器（STE）**、**二值/三值极低比特量化（BinaryConnect、BWN、XNOR-Net、TWN、TTQ）**，以及**硬件感知自动混合精度量化（HAQ）**。

## 1. 课程路线与线性量化回顾（Slides 1–9）

### 1.1 本讲提纲（Slide 2）

本讲围绕以下五个议题展开：
1. 回顾线性量化（Linear Quantization）及其整数算术推理形式；
2. 介绍**训练后量化（Post-Training Quantization, PTQ）**：将已训练好的浮点神经网络直接量化为低比特模型，重点探讨通道量化（Per-Channel）、分组量化（Group Quantization）、动态范围裁剪（Range Clipping）与自适应舍入（Adaptive Rounding）；
3. 介绍**量化感知训练（Quantization-Aware Training, QAT）**：在训练或微调阶段模拟推理时的量化效应，从而恢复低比特精度；
4. 介绍**二值与三值量化（Binary & Ternary Quantization）**：将位宽推向 1–2 bit 并利用位运算加速；
5. 介绍**自动混合精度量化（Automatic Mixed-Precision Quantization）**：在庞大设计空间中面向目标硬件自动分配逐层位宽。

### 1.2 K-Means 码本量化与线性量化对比（Slides 3–5）

神经网络量化按存储格式与计算方式可分为两类经典路线（后续将在第 4 节引入二值/三值路线）：

| 对比维度 | 原始浮点模型 | K-Means 码本量化（Deep Compression） | 线性量化（Linear Quantization） |
| :--- | :--- | :--- | :--- |
| **存储内容** | 浮点权重（32-bit Float） | 整数聚类索引 + 浮点码本（Codebook） | 整数权重 + 少量缩放/零点参数 |
| **计算方式** | 浮点算术（FP Arithmetic） | 浮点算术（查表反量化后计算） | **纯整数算术（Integer Arithmetic）** |

以如下 $4 \times 4$ 浮点权重矩阵 $W$ 为例（贯穿本讲多个数值示例）：

$$
W = \begin{bmatrix}
2.09 & -0.98 & 1.48 & 0.09 \\
0.05 & -0.14 & -1.08 & 2.12 \\
-0.91 & 1.92 & 0 & -1.03 \\
1.87 & 0 & 1.53 & 1.49
\end{bmatrix}
$$

在 **Deep Compression [Han et al., ICLR 2016]** 的 K-Means 权重共享量化中（Slide 4）：
- 原始 32-bit 浮点权重被聚类为 4 个簇，用 2-bit 整数索引矩阵表示：
  $$
  I = \begin{bmatrix}
  3 & 0 & 2 & 1 \\
  1 & 1 & 0 & 3 \\
  0 & 3 & 1 & 0 \\
  3 & 1 & 2 & 2
  \end{bmatrix}
  $$
- 初始聚类质心（Centroids）为：`3: 2.00`、`2: 1.50`、`1: 0.00`、`0: -1.00`；经微调后质心更新为：`3: 1.96`、`2: 1.48`、`1: -0.04`、`0: -0.97`。
- Slide 5 展示了 Deep Compression 在 ImageNet 数据集上针对 AlexNet 的**精度损失 vs. 压缩后模型大小占比**曲线（模型大小占比 2%–20%，精度变化区间 -4.5% 至 +0.5%）：单独剪枝（Pruning Only）与单独量化（Quantization Only）在极端压缩率下均会显著掉点，而**剪枝 + 量化联合压缩（Pruning + Quantization）**可在极低模型体积占比下维持近乎无损的精度。

### 1.3 线性仿射量化及其全连接/卷积层推理公式（Slides 6–9）

线性量化将整数 $q$ 通过仿射变换映射回实数 $r$ [Jacob et al., CVPR 2018]：

$$
r = S(q - Z)
$$

其中：
- $r \in [r_{\min}, r_{\max}]$ 为浮点实数范围；
- $q \in [q_{\min}, q_{\max}]$ 为 $N$-bit 有符号整数范围，满足 $q_{\min} = -2^{N-1}$、$q_{\max} = 2^{N-1} - 1$：

| 位宽 $N$（bits） | $q_{\min}$ | $q_{\max}$ | 2-bit 补码映射示例（Slide 6） |
| :---: | :---: | :---: | :--- |
| 2 | $-2$ | $1$ | `01` $\to 1$，`00` $\to 0$，`11` $\to -1$，`10` $\to -2$ |
| 3 | $-4$ | $3$ | — |
| 4 | $-8$ | $7$ | — |
| $N$ | $-2^{N-1}$ | $2^{N-1}-1$ | 通用 $N$-bit 有符号二进制补码 |

- $S$ 为浮点缩放因子（Scale），$Z$ 为与 $q$ 同位宽的整数零点（Zero Point），确保实数 $0$ 能够精确表示。
- 对前述 $4 \times 4$ 矩阵做 2-bit 非对称线性量化，取 $S = 1.07$、$Z = -1$，所得量化整数矩阵 $q$ 与反量化重建矩阵 $\hat{W} = 1.07(q - (-1))$ 分别为（Slide 6）：

$$
q = \begin{bmatrix}
1 & -2 & 0 & -1 \\
-1 & -1 & -2 & 1 \\
-2 & 1 & -1 & -2 \\
1 & -1 & 0 & 0
\end{bmatrix}, \quad
\hat{W} = \begin{bmatrix}
2.14 & -1.07 & 1.07 & 0 \\
0 & 0 & -1.07 & 2.14 \\
-1.07 & 2.14 & 0 & -1.07 \\
2.14 & 0 & 1.07 & 1.07
\end{bmatrix}
$$

**线性量化全连接层（Slide 8）**：对于 $Y = WX + b$，令权重对称量化 $Z_W = 0$，偏置满足 $Z_b = 0$ 且 $S_b = S_W S_X$，则输出整数 $q_Y$ 的纯整数计算流为：

$$
q_Y = \frac{S_W S_X}{S_Y}\left(q_W q_X + q_{\text{bias}}\right) + Z_Y, \qquad q_{\text{bias}} = q_b - Z_X q_W
$$

其中 $q_b$ 与 $q_{\text{bias}}$ 均为 **32-bit 整数**；硬件执行顺序为：**$N$-bit 整数乘法**（$q_W q_X$） $\to$ **32-bit 整数累加**（$+ q_{\text{bias}}$） $\to$ **重缩放（Rescale）至 $N$-bit 整数**（乘以 $\frac{S_W S_X}{S_Y}$） $\to$ **$N$-bit 整数加法**（$+ Z_Y$）。

**线性量化卷积层（Slide 9）**：对于 $Y = \text{Conv}(W, X) + b$，在同样设定 $Z_W = 0, Z_b = 0, S_b = S_W S_X$ 下：

$$
q_Y = \frac{S_W S_X}{S_Y}\left(\text{Conv}(q_W, q_X) + q_{\text{bias}}\right) + Z_Y, \qquad q_{\text{bias}} = q_b - \text{Conv}(q_W, Z_X)
$$

同样满足 $q_b$ 与 $q_{\text{bias}}$ 为 32-bit 整数，由于 $q_W$ 和 $Z_X$ 在离线阶段已知，$q_{\text{bias}}$ 可预先折叠计算，推理期无需额外开销。

---

## 2. 训练后量化（Post-Training Quantization, PTQ）（Slides 10–45）

PTQ 的核心问题是：**在给定已训练浮点模型的前提下，如何求得最优线性量化参数 $(S, Z)$？** 讲义将其拆解为三大主题：
- **Topic I：量化粒度（Quantization Granularity）**
- **Topic II：动态范围裁剪（Dynamic Range Clipping）**
- **Topic III：舍入策略（Rounding）**

### 2.1 Topic I：量化粒度（Slides 11–28）

讲义系统梳理了从粗到细的五种量化粒度：
1. **逐张量量化（Per-Tensor Quantization）**
2. **逐通道量化（Per-Channel Quantization）**
3. **分组量化（Group Quantization）**
4. **逐向量量化（Per-Vector Quantization, VS-Quant）**
5. **共享微指数字型（Shared Micro-exponent, MX Data Type）**

#### 逐张量 vs. 逐通道对称权重量化（Slides 14–20）

对于权重对称量化（$Z = 0$），单张量模式取全局最大绝对值 $|r|_{\max} = |W|_{\max}$ 并用单一缩放因子 $S$ 表示整个权重张量。该策略在大型模型上表现尚可，但在轻量级模型上会导致严重精度坍塌。

![Slide 14：MobileNetV2 首层深度可分离卷积各输出通道的权重范围分布箱线图，显示不同输出通道间存在超过 100 倍的幅值差异（离群权重），说明逐张量单一缩放因子在轻量级网络上失效并引出逐通道量化](/assets/images/lec06_s14.png)

如 Slide 14 所示（引自 [Markus et al., ICCV 2019] 与 [Jacob et al., CVPR 2018]）：
- 在 MobileNetV2 第一个深度可分离卷积层的 32 个输出通道中，部分通道（如通道 5、15、16、28、29、30）的权重范围高达 $[-60, +100]$，而大量其他通道仅分布在 $[-2, +2]$ 附近——**不同输出通道间的权重动态范围差异超过 $100\times$（离群权重，Outlier Weight）**。
- 若强行使用逐张量单一 $S$，小幅值通道的绝大多数权重将被量化至 $0$，丧失表达能力。
- **解决方案**：采用**逐通道量化（Per-Channel Quantization）**，沿输出通道维 $c_o$ 为每个卷积核切片 $(c_i, k_h, k_w)$ 分配独立的缩放因子 $S_{c_o}$。

**数值算例对比（Slides 16–20）**：对 4 输出通道（`oc`）$\times$ 4 输入通道（`ic`）的 $4 \times 4$ 权重矩阵 $W$ 执行 **2-bit 对称线性量化**（有效量化整数集合取 $\{-1, 0, +1\}$，其中 $q_{\max} = 2^{2-1} - 1 = 1$）：

- **逐张量量化（Per-Tensor）**：
  - 全局 $|r|_{\max} = 2.12$，$S = \frac{|r|_{\max}}{q_{\max}} = \frac{2.12}{1} = 2.12$。
  - 量化矩阵 $q_W$ 与重建矩阵 $S q_W$：
    $$
    q_W = \begin{bmatrix}
    1 & 0 & 1 & 0 \\
    0 & 0 & -1 & 1 \\
    0 & 1 & 0 & 0 \\
    1 & 0 & 1 & 1
    \end{bmatrix}, \quad
    S q_W = \begin{bmatrix}
    2.12 & 0 & 2.12 & 0 \\
    0 & 0 & -2.12 & 2.12 \\
    0 & 2.12 & 0 & 0 \\
    2.12 & 0 & 2.12 & 2.12
    \end{bmatrix}
    $$
  - 重建误差（Frobenius 范数）：$\|W - S q_W\|_F = 2.28$。
- **逐通道量化（Per-Channel）**：
  - 逐行（各输出通道）计算 $|r|_{\max}$ 与独立缩放因子：$S_0 = 2.09$、$S_1 = 2.12$、$S_2 = 1.92$、$S_3 = 1.87$。
  - 注意第 3 行第 4 列元素 $-1.03$：由于该通道 $S_2 = 1.92$，$-1.03 / 1.92 = -0.536$ 四舍五入为 $-1$（重建为 $-1.92$），而逐张量下 $-1.03 / 2.12 = -0.486$ 被舍入为 $0$。
  - 逐通道量化矩阵与重建矩阵：
    $$
    q_W = \begin{bmatrix}
    1 & 0 & 1 & 0 \\
    0 & 0 & -1 & 1 \\
    0 & 1 & 0 & -1 \\
    1 & 0 & 1 & 1
    \end{bmatrix}, \quad
    S \odot q_W = \begin{bmatrix}
    2.09 & 0 & 2.09 & 0 \\
    0 & 0 & -2.12 & 2.12 \\
    0 & 1.92 & 0 & -1.92 \\
    1.87 & 0 & 1.87 & 1.87
    \end{bmatrix}
    $$
  - 重建误差显著降低：$\|W - S \odot q_W\|_F = 2.08 < 2.28$。

#### 分组量化、VS-Quant 与共享微指数 MX 格式（Slides 21–28）

为在**量化精度**与**硬件执行效率**之间取得更优折中，细粒度**分组量化（Group Quantization）**将单通道进一步切分为固定长度的向量组（如 16 个元素一组）：
- **NVIDIA Blackwell 架构（Slide 23）**：原生硬件支持**微张量缩放（Micro-Tensor Scaling）**以保障 FP4 生成式 AI 精度；FP4 Tensor Core 可提供相比 FP8/FP6/INT8 Tensor Core 高达 **$2\times$ 的峰值吞吐**。
- **VS-Quant（Per-Vector Scaled Quantization）[Steve Dai et al.]（Slide 24）**：采用**两级层级缩放（Hierarchical Scaling Factor）**：
  $$
  r = S(q - Z) \longrightarrow r = \gamma \cdot S_q (q - Z)
  $$
  其中 $\gamma$ 为粗粒度（逐张量/逐通道）浮点缩放因子，$S_q$ 为细粒度（逐向量）整数缩放因子。将昂贵的浮点缩放保留在粗粒度，将廉价的整数缩放下沉至细粒度。
  - **存储开销测算**：4-bit 权重量化配合每 16 个元素共享 1 个 4-bit 逐向量缩放因子，等效平均位宽为 $4 + 4/16 = 4.25\text{ bits}$。
- **通用多级缩放框架与 MX 数据类型 [Bita Rouhani et al.]（Slides 25–28）**：
  将缩放推广至多级乘积形式 $r = (q - z) \cdot s_{l0} \cdot s_{l1} \cdots$（$z=0$ 时为对称量化），统一涵盖逐通道量化、VSQ 与微指数格式（MX4/MX6/MX9）：

| 量化方案 | 元素数据类型 | L0 组大小 | L0 缩放类型 | L1 组大小 | L1 缩放类型 | 等效位宽（bits） |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- |
| **Per-Channel Quant** | INT4 | Per Channel | FP16 | — | — | $4$ |
| **VSQ** | INT4 | 16 | UINT4 | Per Channel | FP16 | $4 + 4/16 = 4.25$ |
| **MX4** | S1M2（1 符号 + 2 尾数 = 3 bit） | 2 | E1M0（1 bit） | 16 | E8M0（8 bit） | $3 + 1/2 + 8/16 = 4$ |
| **MX6** | S1M4（5 bit） | 2 | E1M0（1 bit） | 16 | E8M0（8 bit） | $5 + 1/2 + 8/16 = 6$ |
| **MX9** | S1M7（8 bit） | 2 | E1M0（1 bit） | 16 | E8M0（8 bit） | $8 + 1/2 + 8/16 = 9$ |

### 2.2 Topic II：激活值量化与动态范围裁剪（Slides 29–38）

与静态固定的权重不同，**激活值（Activations）的动态范围随输入样本而变化**。部署前必须通过统计校准确定浮点范围 $[r_{\min}, r_{\max}]$：

#### 方式 1：训练期间统计（EMA，Slide 31）
在训练过程中采用**指数移动平均（Exponential Moving Average, EMA）**跨数千个训练步平滑追踪激活极值 [Jacob et al., CVPR 2018]：

$$
\hat{r}^{(t)}_{\max,\min} = \alpha \cdot r^{(t)}_{\max,\min} + (1 - \alpha) \cdot \hat{r}^{(t-1)}_{\max,\min}
$$

#### 方式 2：在已训练 FP32 模型上运行校准批次（Calibration Batches，Slides 32–38）

![Slide 32：校准批次激活量化范围示意图——若把宝贵的量化动态范围浪费在极端离群值（outliers）上，会严重压缩主分布区的分辨率；可通过取各样本最小/最大值的均值或解析裁剪方法确定最优范围](/assets/images/lec06_s32.png)

如图 Slide 32 所示（引自 Neural Network Distiller 与 [Jacob et al., CVPR 2018]），将有限的整数档位浪费在极少数**离群值（Outliers）**上会大幅削弱主分布区域的表达精度。讲义介绍了四种校准裁剪准则：

1. **样本极值平均（Mean of Min/Max，Slide 32）**：对校准批次中每个样本分别计算 min/max，再取均值作为 $[\bar{r}_{\min}, \bar{r}_{\max}]$。
2. **基于分布假设的解析 MSE 最小化（ACIQ）[Banner et al., NeurIPS 2019]（Slide 33）**：
   最小化输入 $X$ 与反量化重建值 $Q(X)$ 之间的均方误差：
   $$
   \min_{|r|_{\max}} \mathbb{E}\left[(X - Q(X))^2\right]
   $$
   假设激活服从高斯分布或拉普拉斯分布 $\text{Laplace}(0, b)$，对拉普拉斯分布可数值求得 2-bit、3-bit、4-bit 下的最优裁剪阈值：
   $$
   |r|_{\max} = 2.83\,b\;\text{(2-bit)}, \quad 3.89\,b\;\text{(3-bit)}, \quad 5.03\,b\;\text{(4-bit)}
   $$
   其中尺度参数 $b$ 可直接从校准集激活分布中估计（$b = \mathbb{E}[|X - \mu|]$）。
3. **最小化 KL 散度（TensorRT 熵校准）[Szymon Migacz, 2017]（Slides 34–36）**：
   由于量化整数张量本质上是对原始浮点张量信息的重新编码，可用 **Kullback-Leibler（KL）散度（相对熵）** 度量两个离散概率分布 $P$（原始 FP32 分布）与 $Q$（量化分布）之间的信息损失：
   $$
   D_{\mathrm{KL}}(P \parallel Q) = \sum_{i=1}^{N} P(x_i) \log \frac{P(x_i)}{Q(x_i)}
   $$
   通过遍历候选裁剪阈值并选取使 $D_{\mathrm{KL}}(P \parallel Q)$ 最小的阈值，自动舍弃低概率长尾离群值。

![Slide 36：TensorRT KL 散度熵校准方法在四个典型卷积层激活分布（AlexNet pool2、GoogleNet inception_5a/5x5、ResNet-152 res4b8_branch2a、GoogleNet inception_3a/pool）上的实测裁剪阈值位置](/assets/images/lec06_s36.png)

   如 Slide 36 所示，对于长尾分布极端的层（如 `ResNet-152: res4b8_branch2a`，极少数激活延伸至 200+，而主体集中在 0–15），KL 熵方法能精准地将裁剪线定位在约 15 处；而对于尾部截断明显的层（如 `AlexNet: pool2` 与 `GoogleNet: inception_3a/pool`），则保留至接近 138 的主体边界。

4. **基于牛顿-拉夫逊法最小化 MSE（OCTAV）[Sakr et al., ICML 2022]（Slides 37–38）**：
   Slide 37 对比了最大极值缩放量化（Max-Scaled Quantization，因低密度长尾导致主体区量化噪声极大）与裁剪量化（Clipped Quantization）的差异。OCTAV 利用 Newton-Raphson 迭代法在线高效求解最小 MSE 裁剪阈值，在 INT4 下取得了优异精度（Slide 38）：

| 网络模型 | FP32 精度（%） | OCTAV INT4 精度（%） |
| :--- | :---: | :---: |
| **ResNet-50** | 76.07 | 75.84 |
| **MobileNet-V2** | 71.71 | 70.88 |
| **BERT-Large** | 91.00 | 87.09 |

### 2.3 Topic III：自适应舍入（AdaRound）（Slides 39–42）

**Up or Down? Adaptive Rounding for Post-Training Quantization [Nagel et al., PMLR 2020]** 揭示了一个关键结论：**逐元素最近邻舍入（Rounding-to-Nearest, RTN）并不是最优的。**
- **核心思想（Slide 40）**：同一层内的权重彼此高度相关，逐权重独立取最近整数并不能使整个张量的输出误差最小。真正最优的舍入应当**最大化重构原始层的输出激活**。例如权重向量 `[0.3, 0.5, 0.7, 0.2]` 经 RTN 变为 `[0, 1, 1, 0]`，而 AdaRound 可能选择 `[0, 0, 1, 0]` 以抵消相关性误差。该方法仅针对权重，借助极少量校准数据进行短时优化，近似于 PTQ。
- **优化公式（Slides 41–42）**：
  放弃固定的最近邻舍入 $\lfloor w \rceil$，转而为每个权重在向下/向上取整集合 $\{\lfloor w \rfloor, \lceil w \rceil\}$ 中学习选择，参数化为 $\tilde{w} = \lfloor \lfloor w \rfloor + \delta \rceil$（$\delta \in [0, 1]$），求解以下连续松弛优化问题：
  $$
  \arg\min_{V} \left\| W x - \tilde{W} x \right\|_F^2 + \lambda f_{\mathrm{reg}}(V), \qquad \tilde{W} = \lfloor \lfloor W \rfloor + h(V) \rceil
  $$
  其中：$x$ 为该层输入激活；$V$ 为与 $W$ 同形状的连续可学习变量；$h(\cdot)$ 为将 $V$ 映射至 $(0, 1)$ 的函数（如 Rectified Sigmoid）；$f_{\mathrm{reg}}(V)$ 为退火正则项，在优化后期驱使 $h(V)$ 收敛到离散二值 $\{0, 1\}$。

### 2.4 PTQ 方法总览与 INT8 基准瓶颈（Slides 43–45）

Slide 43 汇总了线性量化 PTQ 的四大设计维度：**零点**（非对称 / 对称）、**缩放粒度**（逐张量 / 逐通道 / 分组）、**范围裁剪**（EMA / KL 散度 / MSE）、**舍入策略**（RTN / AdaRound）。

Slides 44–45 给出了两套典型 INT8 PTQ 方案在 ImageNet 上的精度变化对比（引自 TensorRT [Migacz, 2017]、[Krishnamoorthi, 2018]、[Markus et al., ICCV 2019]）：

| 网络模型 | 方案 A：激活对称+逐张量+KL；权重对称+逐张量（TensorRT） | 方案 B：激活非对称+逐张量+EMA；权重对称+逐通道 |
| :--- | :---: | :---: |
| **GoogleNet** | $-0.45\%$ | $0\%$ |
| **ResNet-50** | $-0.13\%$ | $-0.6\%$ |
| **ResNet-152** | $-0.08\%$ | $-1.8\%$ |
| **MobileNetV1** | — | **$-11.8\%$** |
| **MobileNetV2** | — | **$-2.1\%$** |

**关键结论（Slide 45）**：冗余度高的大型网络（GoogleNet、ResNet）在 INT8 PTQ 下几乎无损，但**紧凑型小模型（如 MobileNetV1/V2）因自身表征容量有限，对 PTQ 极为敏感**（MobileNetV1 掉点高达 $11.8\%$）。若要进一步在紧凑模型或 4-bit 及更低位宽下保精度，必须引入**量化感知训练（QAT）**。

---

## 3. 量化感知训练（Quantization-Aware Training, QAT）（Slides 46–53）

### 3.1 QAT 动机与 K-Means 质心微调回顾（Slide 47）

在激进的低比特量化（如 4-bit 及以下）或紧凑网络上，仅靠 PTQ 难以保精度，需要在训练/微调过程中让模型感知量化噪声。通常**从预训练浮点模型出发进行量化微调**比从头训练（Training from Scratch）能获得更高精度。

Slide 47 回顾了 Deep Compression 中的质心微调机制：给定 4×4 权重梯度矩阵，按每个权重所属的 2-bit 聚类索引分组（Group by Cluster Index），对同簇梯度求和归约（Reduce），乘以学习率 $\text{lr}$ 后更新 4 个共享质心（如 `2.00 -> 1.96`, `1.50 -> 1.48`, `0.00 -> -0.04`, `-1.00 -> -0.97`）。

### 3.2 模拟量化（Simulated / Fake Quantization）训练图（Slides 48–50）

在线性量化 QAT 中，训练遵循三大原则：
1. **全程维护一份全精度主权重副本 $W$（Full-Precision Copy）**；
2. 反向传播产生的微小梯度直接累积在全精度 $W$ 上，避免在低比特整数网格上因舍入而发生精度丢失（卡死不更新）；
3. **训练完成后，推理阶段仅导出并使用量化后的整数权重与缩放参数**。

前向计算图中（以 `Conv -> BatchNorm -> ReLU` 层为例），在权重进入卷积前和激活离开 ReLU 后插入**伪量化节点（Simulated / Fake Quantization）**：
- 权重伪量化：$W \longrightarrow S_W q_W = Q(W)$
- 激活伪量化：$Y \longrightarrow S_Y(q_Y - Z_Y) = Q(Y)$
- 注意：QAT 期间 `Conv`、`BatchNorm`、`ReLU` 算子本身**仍在全精度（FP32）下执行**，伪量化节点的作用是精确模拟推理时的量化-反量化舍入误差。

### 3.3 直通估计器（Straight-Through Estimator, STE）（Slides 51–52）

由于量化函数 $Q(w) = \text{round}(w)$ 是离散阶梯函数，其数学导数几乎处处为零：

$$
\frac{\partial Q(W)}{\partial W} = 0 \quad (\text{a.e.}) \implies g_W = \frac{\partial L}{\partial W} = \frac{\partial L}{\partial Q(W)} \cdot \frac{\partial Q(W)}{\partial W} = 0
$$

这会导致反向传播梯度彻底归零，网络完全无法学习。**直通估计器（STE）[Hinton et al., 2012; Bengio, arXiv 2013]** 在反向传播时直接将量化节点近似为恒等映射（Identity Function），将上游梯度原封不动地传递过去：

$$
g_W = \frac{\partial L}{\partial W} \leftarrow \frac{\partial L}{\partial Q(W)}, \qquad g_Y = \frac{\partial L}{\partial Y} \leftarrow \frac{\partial L}{\partial Q(Y)}
$$

### 3.4 INT8 PTQ 与 QAT 精度实测对比（Slide 53）

以下数据引自 [Krishnamoorthi, arXiv 2018]，展示了 QAT 对紧凑型移动端网络精度的决定性恢复能力：

| 神经网络（ImageNet Top-1） | FP32 基线 | PTQ 非对称逐张量 | PTQ 对称逐通道 | QAT 非对称逐张量 | QAT 对称逐通道 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV1** | 70.9% | 0.1% | 59.1% | 70.0% | **70.7%** |
| **MobileNetV2** | 71.9% | 0.1% | 69.8% | 70.9% | **71.1%** |
| **NASNet-Mobile** | 74.9% | 72.2% | 72.1% | **73.0%** | **73.0%** |

---

## 4. 二值与三值极低比特量化（Slides 54–70）

将量化位宽进一步推向 1–2 bit，便形成了神经网络量化的第三大范式（Slides 54–55, 70）：

| 对比维度 | 原始浮点 | K-Means 码本量化 | 线性量化 | **二值 / 三值量化** |
| :--- | :--- | :--- | :--- | :--- |
| **存储形式** | 浮点权重 | 整数索引 + 浮点码本 | 整数权重 | **二值（1-bit）/ 三值权重** |
| **核心计算** | 浮点算术 | 浮点算术 | 整数算术 | **位运算（Bit Operations）** |

### 4.1 仅权重量化为 $\{-1, +1\}$：BinaryConnect 与 BWN（Slides 57–60）

考虑标准点积 $y_i = \sum_j W_{ij} x_j$（如 $8\times 5 + (-3)\times 2 + 5\times 0 + (-1)\times 1$）。当权重被二值化为 $\{+1, -1\}$ 而输入保持实数（R/B 模式，**BinaryConnect [Courbariaux et al., NeurIPS 2015]**）时，乘法被彻底消除，仅剩加减法（如 $5 - 2 + 0 - 1$），存储减少约 **$32\times$**，计算量减少约 **$2\times$**。

**两种二值化函数（Slide 59）[Courbariaux et al., 2015/2016]**：
1. **确定性二值化（Deterministic Binarization）**：直接取符号函数
   $$
   q = \operatorname{sign}(r) = \begin{cases} +1, & r \ge 0 \\ -1, & r < 0 \end{cases}
   $$
2. **随机性二值化（Stochastic Binarization）**：依据 Hard-Sigmoid 概率分布随机采样：
   $$
   q = \begin{cases} +1, & \text{概率 } p = \sigma(r) \\ -1, & \text{概率 } 1 - p \end{cases}, \qquad \sigma(r) = \min\!\left(\max\!\left(\frac{r+1}{2}, 0\right), 1\right)
   $$
   由于需要硬件生成随机比特，工程实现成本较高。

**最小化二值化误差——Binary Weight Network (BWN) [Rastegari et al., ECCV 2016]（Slide 60）**：
单纯将 $W$ 近似为 $W_{\mathbb{B}} = \operatorname{sign}(W)$ 会丢失整体幅值尺度。XNOR-Net 论文提出引入最优浮点缩放因子 $\alpha$ 使得 $W \approx \alpha W_{\mathbb{B}}$ 最小化 $\|W - \alpha W_{\mathbb{B}}\|_F^2$，其解析最优解为权重 $L_1$ 范数的均值：

$$
W_{\mathbb{B}} = \operatorname{sign}(W), \qquad \alpha = \frac{1}{n}\|W\|_1
$$

- 在前述 $4\times 4$ 矩阵（$n = 16$）上，$\alpha = \frac{1}{16}\|W\|_1 = 1.05$，平方 Frobenius 误差从 $\|W - W_{\mathbb{B}}\|_F^2 = 9.28$ 降至 $\|W - \alpha W_{\mathbb{B}}\|_F^2 = 9.24$。
- 在基于 AlexNet 的 ImageNet 分类任务上，仅加入这一标量缩放因子，便将 Top-1 精度变化从 BinaryConnect 的 **$-21.2\%$** 逆转至 BWN 的 **$+0.2\%$**。

### 4.2 权重与激活双二值化：XNOR-Net 与位运算推理（Slides 61–67）

若输入激活与权重同时二值化为 $\{+1, -1\}$（B/B 模式，**XNOR-Net [Rastegari et al., ECCV 2016]**），可将 $+1$ 编码为比特 `1`、$-1$ 编码为比特 `0`。观察乘法与同或（XNOR）真值表：

| 实数乘法 $W \times X$ | $W$ | $X$ | $Y = WX$ | 比特编码 $b_W$ | $b_X$ | $\text{XNOR}(b_W, b_X)$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 同正 | $+1$ | $+1$ | $+1$ | `1` | `1` | `1` |
| 异号 | $+1$ | $-1$ | $-1$ | `1` | `0` | `0` |
| 异号 | $-1$ | $+1$ | $-1$ | `0` | `1` | `0` |
| 同负 | $-1$ | $-1$ | $+1$ | `0` | `0` | `1` |

可见比特 `1` 对应乘积 $+1$，比特 `0` 对应乘积 $-1$。假设 $n$ 个元素全为 $-1$（总和为 $-n$），每出现一个 `XNOR == 1` 就把对应的 $-1$ 翻转为 $+1$（净增 $+2$）。因此长度为 $n$ 的二值内积可精确化简为 **按位 XNOR + 置位计数（`popcount`）+ 左移 1 位**（Slides 64–66）：

$$
y_i = -n + 2 \cdot \sum_{j=1}^{n} (b_{W,ij} \;\mathrm{xnor}\; b_{x,j}) = -n + \left(\operatorname{popcount}(b_{W_i} \;\mathrm{xnor}\; b_x) \ll 1\right)
$$

- **算例验证（Slide 66）**：$W_i = [1, -1, 1, -1]$（`1010`），$x = [1, 1, -1, 1]$（`1101`），$n = 4$：
  - 实数点积：$1\times 1 + (-1)\times 1 + 1\times(-1) + (-1)\times 1 = -2$；
  - 位运算：`1010 xnor 1101 = 1000`，`popcount(1000) = 1`，$-4 + (1 \ll 1) = -4 + 2 = -2$，完全一致！
- **三种精度模式的计算与存储开销对比（Slide 66）**：

| 输入精度 | 权重精度 | 核心硬件运算 | 权重存储开销 | 计算开销 |
| :---: | :---: | :--- | :---: | :---: |
| 实数 $R$ | 实数 $R$ | 乘法 + 加法（`+`, `×`） | $1\times$ | $1\times$ |
| 实数 $R$ | 二值 $B$ | 加法 + 减法（`+`, `-`） | 约减少 $32\times$ | 约减少 $2\times$ |
| 二值 $B$ | 二值 $B$ | 按位同或 + 置位计数（`xnor`, `popcount`） | 约减少 $32\times$ | **约减少 $58\times$** |

- **二值化精度退化基准（AlexNet on ImageNet，Slide 67）**：

| 量化方法 | 权重位宽 $W$ | 激活位宽 $A$ | ImageNet Top-1 精度变化 | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| **BWN** | 1 | 32 | $+0.2\%$ | 仅权重二值化且带缩放因子 |
| **BNN** | 1 | 1 | $-28.7\%$ | 权重和激活均无缩放因子 [Courbariaux et al., 2016] |
| **XNOR-Net** | 1 | 1 | $-12.4\%$ | 权重和激活均引入缩放因子 [Rastegari et al., 2016] |

### 4.3 三值量化：TWN 与 TTQ（Slides 68–69）

为了缓解 1-bit 二值化的精度损失，同时引入自然的稀疏性（零值跳过计算），三值量化将权重映射到三个离散值（使用 2-bit 存储）：

1. **三值权重网络（Ternary Weight Networks, TWN）[Li et al., arXiv 2016]（Slide 68）**：
   将权重对称量化为 $\{+r_t, 0, -r_t\}$：
   $$
   q = \begin{cases}
   r_t, & r > \Delta \\
   0, & |r| \le \Delta \\
   -r_t, & r < -\Delta
   \end{cases}, \qquad
   \Delta = 0.7 \times \mathbb{E}(|r|), \qquad
   r_t = \mathbb{E}_{|r| > \Delta}(|r|)
   $$
   - 在 $4\times 4$ 示例矩阵上：$\Delta = 0.7 \times \frac{1}{16}\|W\|_1 = 0.73$，将绝对值不超过 $0.73$ 的 5 个小权重置零，剩余 11 个非零权重映射为 $\pm 1$，缩放因子 $r_t = \frac{1}{11}\|W_{W_{\mathbb{T}} \neq 0}\|_1 = 1.5$。
2. **可训练三值量化（Trained Ternary Quantization, TTQ）[Zhu et al., ICLR 2017]（Slide 69）**：
   摒弃 TWN 中由公式固定的对称缩放 $r_t$，改为引入**两个可学习的非对称缩放参数 $w_p$（正缩放）与 $w_n$（负缩放）**：
   $$
   q = \begin{cases}
   w_p, & r > \Delta \\
   0, & |r| \le \Delta \\
   -w_n, & r < -\Delta
   \end{cases}
   $$

![Slide 69：可训练三值量化（TTQ）流程与 ResNet-18 精度对比——全精度权重经归一化后按阈值 ±t 量化为 {-1, 0, +1}，再乘以端到端联合训练的非对称缩放参数 Wn 和 Wp 得到最终三值权重，在 ResNet-18 上将 Top-1 精度由 TWN 的 65.3% 提升至 66.6%](/assets/images/lec06_s69.png)

- **ResNet-18 ImageNet Top-1 精度对比（Slides 68–69）**：

| 量化方案 | Full Precision（FP32） | 1-bit（BWN） | 2-bit（TWN） | 2-bit（TTQ） |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet-18 Top-1（%）** | 69.6 | 60.8 | 65.3 | **66.6** |

---

## 5. 自动混合精度量化（Mixed-Precision Quantization & HAQ）（Slides 71–78）

### 5.1 从统一位宽到混合精度：设计空间爆炸（Slides 72–74）

神经网络不同层对量化噪声的敏感度以及计算/访存特征差异巨大（例如首层和末层往往更敏感，而中间大通道层冗余更高）：
- **统一量化（Uniform Quantization，Slide 72）**：所有层强制使用相同位宽（如全网 8-bit 权重 / 8-bit 激活），资源分配次优。
- **混合精度量化（Mixed-Precision Quantization，Slide 73）**：为各层独立分配权重与激活位宽（如 Layer 1 为 4b/5b、Layer 2 为 6b/7b、Layer 3 为 5b/4b）。
- **核心挑战（Slide 74）**：若每层权重和激活各有 8 种位宽候选（1–8 bit），单层即有 $8 \times 8 = 64$ 种组合，对于 $n$ 层网络，总设计空间高达 **$64^n$**，人工调参完全不可行。

### 5.2 HAQ：硬件感知自动混合精度量化（Slides 75–78）

**HAQ: Hardware-Aware Automated Quantization with Mixed Precision [Wang et al., CVPR 2019]** 利用**深度强化学习（Actor-Critic 框架）**自动化搜索最优逐层位宽策略：
- **状态（State）**：当前层的结构特征（层索引、维度、输入/输出通道、参数量、是否为 Depthwise 卷积等）；
- **动作（Action）**：Actor 网络输出该层的权重位宽与激活位宽；
- **硬件在环反馈（Hardware-in-the-Loop Direct Feedback，Slide 76）**：将候选混合精度配置直接映射到真实/仿真硬件加速器——如支持可变位宽的 **BitFusion（边缘端）**、**BISMO（云端）**、**BISMO（边缘端）**（采用 bit-serial 位串行 PE 阵列，在 Cycle $0$（MSB）到 Cycle $T$（LSB）逐位执行 `&`、`<<` 与累加）——精确测得**延迟（Latency）、能耗（Energy）与模型大小（Model Size）**，在严格满足硬件资源约束的同时以验证精度作为 **奖励（Reward）** 反馈给 Critic 与 Actor。

![Slide 78：HAQ 在混合精度 MobileNetV1 上支持多目标优化的实验结果——在模型体积受限（Model Size Constrained）、推理延迟受限（Latency Constrained）与能耗受限（Energy Constrained）三种硬件约束下，HAQ 均全面超越统一位宽量化（Uniform）](/assets/images/lec06_s78.png)

如 Slides 77–78 所示，在 MobileNetV1 上：
- 相比 PACT 与统一量化（Uniform），HAQ 在相同硬件预算下取得显著更高的 Top-1 精度；
- 无论以**模型体积（MB）**、**推理延迟（ms）**还是**推理能耗（mJ）**作为约束目标，HAQ 均能针对目标硬件自动发现更优的逐层位宽配比（例如在云端带宽充裕而边缘端访存受限时自动生成截然不同的位宽分布）。

---

## 6. 本讲总结与核心参考文献（Slides 79–80）

### 6.1 核心脉络回顾（Slide 79）
1. **线性量化**：确立了 $r = S(q - Z)$ 及其整数算术全连接/卷积层执行流；
2. **训练后量化（PTQ）**：通过粒度细化（Per-Tensor $\to$ Per-Channel $\to$ Group / VS-Quant / MX）、动态范围裁剪（EMA / MSE-ACIQ / KL-TensorRT / OCTAV）与自适应舍入（AdaRound）优化 $(S, Z)$；
3. **量化感知训练（QAT）**：借助伪量化节点与直通估计器（STE），维护全精度主权重，在 4-bit 及紧凑模型上恢复精度；
4. **二值与三值量化**：BWN、XNOR-Net（`xnor` + `popcount`）、TWN 与 TTQ 将位宽压缩至 1–2 bit；
5. **自动混合精度量化**：HAQ 将强化学习与硬件加速器直接反馈结合，攻克 $64^n$ 设计空间。

### 6.2 课程参考文献列表（Slide 80）
1. **Deep Compression** [Han et al., ICLR 2016]
2. **Neural Network Distiller**: `https://intellabs.github.io/distiller/algo_quantization.html`
3. **Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference** [Jacob et al., CVPR 2018]
4. **Data-Free Quantization Through Weight Equalization and Bias Correction** [Markus et al., ICCV 2019]
5. **Post-Training 4-Bit Quantization of Convolution Networks for Rapid-Deployment** [Banner et al., NeurIPS 2019]
6. **8-bit Inference with TensorRT** [Szymon Migacz, 2017]
7. **Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper** [Raghuraman Krishnamoorthi, arXiv 2018]
8. **Neural Networks for Machine Learning** [Hinton et al., Coursera Video Lecture, 2012]
9. **Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation** [Bengio, arXiv 2013]
10. **Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or −1** [Courbariaux et al., arXiv 2016]
11. **DoReFa-Net: Training Low Bitwidth Convolutional Neural Networks with Low Bitwidth Gradients** [Zhou et al., arXiv 2016]
12. **PACT: Parameterized Clipping Activation for Quantized Neural Networks** [Choi et al., arXiv 2018]
13. **WRPN: Wide Reduced-Precision Networks** [Mishra et al., ICLR 2018]
14. **Towards Accurate Binary Convolutional Neural Network** [Lin et al., NeurIPS 2017]
15. **Incremental Network Quantization: Towards Lossless CNNs with Low-precision Weights** [Zhou et al., ICLR 2017]
16. **HAQ: Hardware-Aware Automated Quantization with Mixed Precision** [Wang et al., CVPR 2019]
