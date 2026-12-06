本讲是 MIT 6.5940（TinyML and Efficient AI Computing）第 5 讲 **Quantization Part I**（主讲：韩松教授，MIT 副教授 / NVIDIA 杰出科学家）的完整中文精译讲义，对应原版讲义全部 70 页内容。本讲从硬件低比特运算的能耗优势出发，系统回顾现代计算系统中的整数、定点数与浮点数值表示（FP32、FP16、BF16、FP8、INT4、FP4），继而深入讲解神经网络量化的核心概念以及两类经典量化范式：**基于 K-Means 的权重量化（Deep Compression）**与**基于仿射映射的线性量化（Linear Quantization）及纯整数推理**。

---

## 一、课程大纲与低比特计算的能耗动机（Slides 1–4）

### 1.1 本讲学习计划（Slide 2）

本讲包含三个核心部分：
1. **回顾数值数据类型（Numeric Data Types）**：包括整数（无符号、原码、补码）、定点数以及各类浮点数（FP32、FP16、BF16、FP8、INT4、FP4 等）；
2. **理解神经网络量化的基本概念**：将连续或大集合的权重与激活值映射到有限的离散集合，并分析由此产生的量化误差（Quantization Error）；
3. **学习三类常见的神经网络量化方法**：
   - 基于 K-Means 的量化（K-Means-based Quantization，本讲详述）；
   - 线性量化（Linear Quantization，本讲详述）；
   - 二值与三值量化（Binary and Ternary Quantization，将在下一讲展开）。

### 1.2 低比特运算能耗显著更低（Slides 3–4）

降低数值位宽不仅能够直接缩减模型存储空间与访存带宽，还能带来数量级的算术运算能耗下降（**Less Bit-Width → Less Energy**）。根据 Mark Horowitz 在 IEEE ISSCC 2014 经典报告 *Computing's Energy Problem (and What We Can Do About it)* 中给出的 **45 nm、0.9 V** 工艺下各类基础运算的粗略能耗数据：

| 运算类型（Operation） | 单次能耗（Energy, pJ） | 与 8-bit 整数同类运算的能耗倍数 |
| :--- | :---: | :---: |
| **8-bit int ADD** | **0.03** | $1\times$（基准） |
| 32-bit int ADD | 0.1 | $3.3\times$ |
| 16-bit float ADD | 0.4 | $13.3\times$ |
| **32-bit float ADD** | **0.9** | **$30\times$** |
| **8-bit int MULT** | **0.2** | $1\times$（基准） |
| 16-bit float MULT | 1.1 | $5.5\times$ |
| **32-bit int MULT** | **3.1** | **$\approx 16\times$**（$15.5\times$） |
| **32-bit float MULT** | **3.7** | **$18.5\times$** |

从能耗对比可以看出：
- 32-bit 浮点加法（0.9 pJ）的能耗是 8-bit 整数加法（0.03 pJ）的 **30 倍**；
- 32-bit 整数乘法（3.1 pJ）的能耗约为 8-bit 整数乘法（0.2 pJ）的 **16 倍**，而 32-bit 浮点乘法（3.7 pJ）更是高达 18.5 倍；
- 此外，片外内存访问能耗相较于片上低比特算术运算高出两个数量级以上（示意比例达 $200:1$ 乃至更高）。

这直接引出了高效深度学习的核心问题：**我们应当如何降低神经网络的表示与计算位宽，以显著提升深度学习的能效？**

---

## 二、现代计算系统中的数值数据类型（Slides 5–21）

### 2.1 整数表示：无符号、原码与补码（Slide 6）

在现代计算系统中，$n$-bit 整数常见有三种表示方式：

1. **无符号整数（Unsigned Integer）**：
   - $n$-bit 表示范围：$[0, 2^n - 1]$。
   - 8-bit 示例：`00110001`
     $$0\times 2^7 + 0\times 2^6 + 1\times 2^5 + 1\times 2^4 + 0\times 2^3 + 0\times 2^2 + 0\times 2^1 + 1\times 2^0 = 32 + 16 + 1 = 49$$

2. **有符号整数——符号-幅值表示 / 原码（Sign-Magnitude Representation）**：
   - 最高位为符号位（`0` 为正，`1` 为负），其余 $n-1$ 位表示绝对值。
   - $n$-bit 表示范围：$[-2^{n-1} + 1,\ 2^{n-1} - 1]$。
   - 存在“双零”冗余：`000...00` 与 `100...00` 均表示 $0$。
   - 8-bit 示例：`10110001` $= -(2^5 + 2^4 + 2^0) = -49$。

3. **有符号整数——二进制补码表示（Two's Complement Representation）**：
   - 最高位位权为 $-2^{n-1}$，其余位位权为正的 $2^k$。
   - $n$-bit 表示范围：$[-2^{n-1},\ 2^{n-1} - 1]$。
   - 消除了双零：`000...00` 表示 $0$，`100...00` 表示 $-2^{n-1}$。
   - 8-bit 示例：`11001111`
     $$1\times(-2^7) + 1\times 2^6 + 0\times 2^5 + 0\times 2^4 + 1\times 2^3 + 1\times 2^2 + 1\times 2^1 + 1\times 2^0 = -128 + 64 + 8 + 4 + 2 + 1 = -49$$

### 2.2 定点数表示（Slide 7）

定点数（Fixed-Point Number）通过在整数位与小数位之间约定一个固定位置的二进制小数点（“Decimal” Point）来表示实数。以采用二进制补码的 8-bit 定点数（4 位整数部分 + 4 位小数部分）为例，二进制序列 `0011.0001` 的数值为：

$$0\times(-2^3) + 0\times 2^2 + 1\times 2^1 + 1\times 2^0 + 0\times 2^{-1} + 0\times 2^{-2} + 0\times 2^{-3} + 1\times 2^{-4} = 2 + 1 + 0.0625 = 3.0625$$

等价地，可以将全部 8 个比特视为一个普通 8-bit 补码整数，再统一乘以固定缩放因子 $2^{-4}$：

$$(0\times(-2^7) + 0\times 2^6 + 1\times 2^5 + 1\times 2^4 + 0\times 2^3 + 0\times 2^2 + 0\times 2^1 + 1\times 2^0) \times 2^{-4} = 49 \times 0.0625 = 3.0625$$

这种“整数 × 缩放因子”的视角正是后文线性量化的重要思想基础。

### 2.3 IEEE 754 浮点数详解：以 FP32 为例（Slides 8–16）

IEEE 754 标准单精度 32-bit 浮点数（FP32）由三部分组成：**1-bit 符号位（Sign）**、**8-bit 指数位（Exponent）**与 **23-bit 尾数/小数位（Fraction，亦称 Significand / Mantissa）**，其指数偏移量（Exponent Bias）为：

$$\text{Exponent Bias} = 2^{8-1} - 1 = 127$$

#### （1）规格化数（Normal Numbers，Slide 8）

当指数位满足 $1 \le \text{Exponent} \le 254$（即非全 0 且非全 1）时，浮点数为规格化数，具有隐含前导 `1`：

$$\text{Value} = (-1)^{\text{sign}} \times (1 + \text{Fraction}) \times 2^{\text{Exponent} - 127}$$

**编码示例**：如何在 FP32 中表示 $0.265625$？
- 写成二进制科学计数法：$0.265625 = 1.0625 \times 2^{-2} = (1 + 0.0625) \times 2^{125 - 127}$；
- 符号位为 `0`（正）；指数位为 $125 = \texttt{01111101}_2$；尾数位 $0.0625 = 2^{-4} = \texttt{00010000000000000000000}_2$；
- 完整 32-bit 编码：`0 | 01111101 | 00010000000000000000000`。

#### （2）零与次规格化数（Subnormal Numbers，Slides 9–14）

如果所有数值都采用隐含前导 `1` 的规格化公式，那么当指数和尾数全为 `0` 时，结果将是 $(1+0)\times 2^{0-127} = 2^{-127} \neq 0$，**无法表示精确的 $0$**。

为此，IEEE 754 规定：当 $\text{Exponent} = 0$ 时，数值解释为**次规格化数（Subnormal Numbers）**，取消隐含前导 `1`，同时将指数固定为 $1 - 127 = -126$：

$$\text{Value} = (-1)^{\text{sign}} \times \text{Fraction} \times 2^{1 - 127} = (-1)^{\text{sign}} \times \text{Fraction} \times 2^{-126}$$

![Lecture 5 Slide 10：IEEE 754 FP32 的 1-8-23 位布局、规格化数 0.265625 编码示例与次规格化数中 ±0 的表示方式](/assets/images/lec05_s10.png)

由此可得次规格化数的关键边界值：
- **零的表示（Slide 10）**：`0 | 00000000 | 000...0`（$+0$）与 `1 | 00000000 | 000...0`（$-0$）均表示 $0 \times 2^{-126} = 0$。
- **最小正次规格化数（Slides 11–12）**：编码为 `0 | 00000000 | 00000000000000000000001`，数值为：
  $$2^{-23} \times 2^{-126} = 2^{-149}$$
  对比最小正规格化数（编码 `0 | 00000001 | 000...0`）：$(1+0)\times 2^{1-127} = 2^{-126}$。
- **最大正次规格化数（Slides 13–14）**：编码为 `0 | 00000000 | 11111111111111111111111`，数值为：
  $$(2^{-1} + 2^{-2} + \dots + 2^{-23}) \times 2^{-126} = (1 - 2^{-23}) \times 2^{-126}$$
  它与最小正规格化数 $2^{-126}$ 之间仅相差一个最小步长 $2^{-149}$，实现了平滑衔接。

#### （3）无穷大、NaN 与完整编码表（Slides 15–16）

当指数位全为 `1`（$\text{Exponent} = 255 = \text{FF}_{16}$）时，用于表示特殊值：
- **正无穷 $+\infty$**：`0 | 11111111 | 00000000000000000000000`
- **负无穷 $-\infty$**：`1 | 11111111 | 00000000000000000000000`
- **非数 NaN（Not a Number）**：符号位任意、指数位全 `1`、尾数位非全 `0`。

讲义特别指出，将整个全 `1` 指数段中除全 `0` 尾数以外的所有位模式都浪费在 NaN 上（在 FP32 中多达 $2^{24}-2$ 种编码），在极低比特浮点格式（如 FP8）中是**极大的编码空间浪费**（*"much waste. revisit in fp8."*）。

![Lecture 5 Slide 15：IEEE 754 FP32 中 ±∞ 与 NaN 的位编码规则，以及全 1 指数段在低比特浮点格式中的编码浪费问题](/assets/images/lec05_s15.png)

IEEE 754 FP32 全部编码类别汇总如下（Slide 16）：

| 指数域（Exponent） | 尾数域 $\text{Fraction} = 0$ | 尾数域 $\text{Fraction} \neq 0$ | 计算公式（Equation） |
| :--- | :---: | :---: | :--- |
| $\texttt{00H} = 0$ | $\pm 0$ | 次规格化数（Subnormal） | $(-1)^{\text{sign}} \times \text{Fraction} \times 2^{1 - 127}$ |
| $\texttt{01H} \dots \texttt{FEH} = 1 \dots 254$ | 规格化数（Normal） | 规格化数（Normal） | $(-1)^{\text{sign}} \times (1 + \text{Fraction}) \times 2^{\text{Exponent} - 127}$ |
| $\texttt{FFH} = 255$ | $\pm \text{INF}$ | $\text{NaN}$ | 特殊值 |

正实数轴上的表示区间依次为：
$$0 \longrightarrow \underbrace{\big[2^{-149},\ (1 - 2^{-23})\times 2^{-126}\big]}_{\text{次规格化数区间}} \longrightarrow \underbrace{\big[2^{-126},\ (2 - 2^{-23})\times 2^{127}\big]}_{\text{规格化数区间}}$$

### 2.4 FP32、FP16、BF16 与 NVIDIA FP8 对比（Slides 17–20）

浮点格式设计遵循一条核心权衡原则：**指数位宽决定动态范围（Exponent Width → Range），尾数位宽决定表示精度（Fraction Width → Precision）**。

| 浮点格式 | 符号位（Sign） | 指数位（Exponent） | 尾数位（Fraction） | 总位宽（Total） | 指数偏移（Bias） | 特殊值与典型用途 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **IEEE FP32** | 1 | 8 | 23 | 32 | 127 | 标准单精度基准 |
| **IEEE FP16** | 1 | 5 | 10 | 16 | 15 | 高尾数精度，动态范围较窄 |
| **Google BF16** | 1 | 8 | 7 | 16 | 127 | 与 FP32 相同动态范围，广泛用于训练 |
| **NVIDIA FP8 (E4M3)** | 1 | 4 | 3 | 8 | 7 | **无 INF**；仅 `S.1111.111` 为 NaN；最大规格化数为 **448**；常用于前向权重与激活 |
| **NVIDIA FP8 (E5M2)** | 1 | 5 | 2 | 8 | 15 | 含 INF（`S.11111.00`）与 NaN（`S.11111.XX`）；最大规格化数为 **57344**；常用于反向梯度 |

> **FP8 极值验证（Slide 20）**：
> - **FP8 E4M3** 放弃了 INF，将指数全 `1` 且尾数非全 `1` 的位模式全部回收为普通规格化数，其最大规格化数编码为 $\texttt{S.1111.110}_2$，对应 $(1 + \frac{6}{8}) \times 2^{15 - 7} = 1.75 \times 256 = 448$。
> - **FP8 E5M2** 与 IEEE FP16 保持相同的 5-bit 指数结构（便于硬件转换及覆盖反向梯度的宽动态范围），最大规格化数编码为 $\texttt{S.11110.11}_2$，对应 $(1 + \frac{3}{4}) \times 2^{30 - 15} = 1.75 \times 32768 = 57344$。

#### 课堂随堂编码练习（Slides 18–19）

1. **练习 1（IEEE FP16 转十进制，Slide 18）**：求 IEEE FP16 二进制数 `1 | 10001 | 1100000000`（Bias = 15）对应的十进制值。
   - Sign：`1` → 负号（$-$）
   - Exponent：$10001_2 - 15_{10} = 17 - 15 = 2$
   - Fraction：$1100000000_2 = 2^{-1} + 2^{-2} = 0.75$
   - 结果：$-(1 + 0.75) \times 2^2 = -1.75 \times 4 = -7.0$

2. **练习 2（十进制转 BF16，Slide 19）**：求十进制数 $2.5$ 的 BF16 编码（Bias = 127）。
   - 规范化表示：$2.5 = 1.25 \times 2^1$
   - Sign：正号（`0`）
   - Exponent：$1 + 127 = 128 = \texttt{10000000}_2$
   - Fraction：$0.25 = 2^{-2} = \texttt{0100000}_2$
   - 结果：`0 | 10000000 | 0100000`

### 2.5 极低比特格式：INT4 与 FP4（Slide 21）

当位宽压缩至 4-bit 时，仅能表示 $2^4 = 16$ 个离散编码。不同指数/尾数分配方式导致截然不同的数轴分布（其中 FP4 格式舍弃 INF 与 NaN 以充分利用全部 16 个编码）：

![Lecture 5 Slide 21：INT4 与三种 FP4 格式（E1M2、E2M1、E3M0）的位布局、全部离散取值与数轴分布对比](/assets/images/lec05_s21.png)

| 格式（4-bit） | 位分配 | Bias | 全部可表示数值集合 | 等价整数倍数形式 | 最小正数编码与值 | 最大正数编码与值 | 数轴分布特征 |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **INT4** | 补码 | — | $\{-8,-7,\dots,-1,0,1,\dots,7\}$ | $\{-8..7\}\times 1$ | `0001` $= 1$ | `0111` $= 7$ | 严格均匀分布 |
| **FP4 (E1M2)** | 1S 1E 2M | 0 | $\pm\{0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5\}$ | $\pm\{0..7\}\times 0.5$ | `0001` $= 0.25\times 2^{1-0}=0.5$ | `0111` $= (1+0.75)\times 2^{1-0}=3.5$ | 均匀分布（含 $\pm 0$） |
| **FP4 (E2M1)** | 1S 2E 1M | 1 | $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$ | $\pm\{0,1,2,3,4,6,8,12\}\times 0.5$ | `0001` $= 0.5\times 2^{1-1}=0.5$ | `0111` $= (1+0.5)\times 2^{3-1}=6$ | 零点附近密集、尾部变疏（无 INF/NaN） |
| **FP4 (E3M0)** | 1S 3E 0M | 3 | $\pm\{0, 0.25, 0.5, 1, 2, 4, 8, 16\}$ | $\pm\{0,1,2,4,8,16,32,64\}\times 0.25$ | `0001` $= (1+0)\times 2^{1-3}=0.25$ | `0111` $= (1+0)\times 2^{7-3}=16$ | 纯 2 的幂次对数分布（无 INF/NaN） |

> **注**：原版 Slide 21 图像中 FP4 (E2M1) 的最大值算式处印刷为 `=(1+0.5)×2^(3-1)=1`，此处系原幻灯片末尾数字笔误，严格计算应为 $1.5 \times 4 = 6$（与同页数轴及取值列表完全一致）。

---

## 三、神经网络量化的基本概念与技术路线（Slides 22–24）

### 3.1 什么是量化？（Slide 22）

根据维基百科定义，**量化（Quantization）是将输入从连续集合或大规模集合约束映射到有限离散集合的过程**。输入原始值与量化后离散值之间的差值称为**量化误差（Quantization Error）**。经典工程案例包括：
- **信号量化**：将连续时间-幅值模拟信号映射为离散台阶信号；
- **图像调色板量化（Palettization）**：将百万级真彩色图像压缩为仅含 16 种代表色的调色板图像。

### 3.2 三类神经网络量化方案全景对比（Slides 23–24, 44, 68）

神经网络量化不仅关注**存储格式（Storage）**，更决定了推理时的**计算方式（Computation）**：

| 维度 | 原始浮点模型 | 基于 K-Means 的量化 | 线性量化（Linear） | 二值 / 三值量化 |
| :--- | :--- | :--- | :--- | :--- |
| **存储方式（Storage）** | 浮点权重（FP32） | 整数聚类索引 + 浮点码本（Codebook） | 整数权重（+ 极少标量 $S, Z$） | 1-bit / 2-bit 权重（下讲展开） |
| **计算方式（Computation）** | 浮点算术（FP Arithmetic） | **仍为浮点算术**（需查表解码） | **整数算术（Integer Arithmetic）** | 位运算 / 加减法（下讲展开） |

---

## 四、基于 K-Means 的权重量化与 Deep Compression（Slides 25–43）

### 4.1 权重聚类与码本压缩（Slides 25–28）

基于 K-Means 的权重量化（即权重共享 / Weight Sharing）出自韩松等人发表于 ICLR 2016 的代表作 **Deep Compression**。其核心思路是对每一层的浮点权重运行 K-Means 聚类，将相近的权重值归入同一个聚类簇并共享同一个聚类中心（Centroid）。

以一个 $4 \times 4$ 的 FP32 权重矩阵（共 16 个权重）为例，采用 $N=2$ bit 量化（$K = 2^2 = 4$ 个聚类中心）：

- **原始权重矩阵（FP32）**：
  $$\begin{bmatrix} 2.09 & -0.98 & 1.48 & 0.09 \\ 0.05 & -0.14 & -1.08 & 2.12 \\ -0.91 & 1.92 & 0.00 & -1.03 \\ 1.87 & 0.00 & 1.53 & 1.49 \end{bmatrix}$$
- **聚类码本（Codebook / Centroids，FP32）**：
  - 索引 `3`：`2.00`（由 `2.09, 2.12, 1.92, 1.87` 聚类得到）
  - 索引 `2`：`1.50`（由 `1.48, 1.53, 1.49` 聚类得到）
  - 索引 `1`：`0.00`（由 `0.09, 0.05, -0.14, 0.00, 0.00` 聚类得到）
  - 索引 `0`：`-1.00`（由 `-0.98, -1.08, -0.91, -1.03` 聚类得到）
- **聚类索引矩阵（2-bit 整数）与重构权重（FP32）**：
  $$\text{Index} = \begin{bmatrix} 3 & 0 & 2 & 1 \\ 1 & 1 & 0 & 3 \\ 0 & 3 & 1 & 0 \\ 3 & 1 & 2 & 2 \end{bmatrix}, \quad \hat{W} = \begin{bmatrix} 2.00 & -1.00 & 1.50 & 0.00 \\ 0.00 & 0.00 & -1.00 & 2.00 \\ -1.00 & 2.00 & 0.00 & -1.00 \\ 2.00 & 0.00 & 1.50 & 1.50 \end{bmatrix}$$
- **量化误差矩阵（$W - \hat{W}$）**：
  $$W - \hat{W} = \begin{bmatrix} 0.09 & 0.02 & -0.02 & 0.09 \\ 0.05 & -0.14 & -0.08 & 0.12 \\ 0.09 & -0.08 & 0.00 & -0.03 \\ -0.13 & 0.00 & 0.03 & -0.01 \end{bmatrix}$$

#### 存储压缩率推导（Slide 28）

- **上述 $4\times 4$ 小矩阵示例**：
  - 原始存储：$32\text{ bit} \times 16 = 512\text{ bit} = 64\text{ B}$；
  - 量化后存储：索引 $2\text{ bit} \times 16 = 32\text{ bit} = 4\text{ B}$，加上码本 $32\text{ bit} \times 4 = 128\text{ bit} = 16\text{ B}$，总计 $20\text{ B}$；
  - 压缩比：$64 / 20 = \mathbf{3.2\times}$。
- **一般神经网络层（假设采用 $N$-bit 量化，参数量 $M \gg 2^N$）**：
  - 原始存储：$32M\text{ bit}$；
  - 量化后存储：索引 $NM\text{ bit}$ + 码本 $32 \times 2^N = 2^{N+5}\text{ bit}$；
  - 当 $M \gg 2^N$ 时，码本所占空间可忽略不计，压缩比趋近于：
    $$\text{Compression Ratio} = \frac{32M}{NM + 2^{N+5}} \approx \mathbf{\frac{32}{N}\times}$$

### 4.2 量化权重的微调：码本梯度归约更新（Slides 29–30）

聚类本身会引入量化误差导致精度下降，Deep Compression 通过**固定聚类分配关系、微调码本中的聚类中心**来恢复甚至提升精度：
1. 前向传播使用重构权重，反向传播照常计算每个权重位置的浮点梯度 $g_{ij}$；
2. 按照每个权重所属的聚类索引对梯度进行**分组（group by）**；
3. 将同一聚类内的所有梯度求和**归约（reduce）**；
4. 用归约梯度乘以学习率 $\text{lr}$，对对应的聚类中心执行梯度下降更新：
   $$c_k^{\text{new}} = c_k - \text{lr} \cdot \sum_{(i,j) \in C_k} g_{ij}$$

![Lecture 5 Slide 30：基于 K-Means 的权重量化微调流程——按聚类索引对权重梯度分组、求和归约并更新浮点聚类中心](/assets/images/lec05_s30.png)

以 Slide 30 给出的梯度矩阵与 $\text{lr} = 1$ 为例：
- **簇 3**（原中心 `2.00`）：梯度 `[-0.03, 0.12, 0.02, -0.07]` → 求和 `0.04` → 更新为 `2.00 - 0.04 = 1.96`；
- **簇 2**（原中心 `1.50`）：梯度 `[0.03, 0.01, -0.02]` → 求和 `0.02` → 更新为 `1.50 - 0.02 = 1.48`；
- **簇 1**（原中心 `0.00`）：梯度 `[0.02, -0.01, 0.01, 0.04, -0.02]` → 求和 `0.04` → 更新为 `0.00 - 0.04 = -0.04`；
- **簇 0**（原中心 `-1.00`）：梯度 `[-0.01, -0.02, -0.01, 0.01]` → 求和 `-0.03` → 更新为 `-1.00 - (-0.03) = -0.97`。

### 4.3 剪枝与量化联合压缩、霍夫曼编码与 SqueezeNet 基准（Slides 31–42）

#### （1）剪枝与量化的互补效应（Slides 31–37）

在 ImageNet 上的 AlexNet 压缩实验中（Slides 31–33）：
- 单独使用量化（Quantization Only）或单独使用剪枝（Pruning Only）在压缩后体积降至原模型约 10% 以下时，精度损失迅速恶化；
- **剪枝 + 量化（Pruning + Quantization）联合使用**可将模型压至原体积的 3%–4% 仍几乎无精度损失。
- 权重分布直方图演化（Slides 34–36）表明：原始剪枝后的连续权重呈正负双峰分布；K-Means 量化后变为一组离散冲激峰；经过码本重训练后，各离散峰值向最优任务损失位置发生轻微漂移。
- 关于位宽选择（Slide 37，*How Many Bits do We Need?*）：卷积层参数量较少但复用率高，通常需要较高位宽（如 5–8 bit）；全连接层参数冗余极大，可压缩至 2–4 bit 而不掉点。

#### （2）霍夫曼编码与 Deep Compression 全流程（Slides 38–40）

经过剪枝和量化后，聚类索引与稀疏位置索引的分布高度不均匀。利用**霍夫曼编码（Huffman Coding）**对高频权重/索引分配短码、对低频权重/索引分配长码，可在**完全无损**的前提下进一步压缩体积。

Deep Compression 三阶段流水线（Slide 39）：
1. **剪枝（Pruning）**：训练连接 → 剪枝 → 重训练权重（减少权重数量）→ 体积缩小 **$9\times\text{–}13\times$**，精度无损；
2. **训练量化（Trained Quantization）**：权重聚类 → 生成码本 → 码本量化 → 重训练码本（减少每权重比特数）→ 累计缩小 **$27\times\text{–}31\times$**，精度无损；
3. **霍夫曼编码（Huffman Encoding）**：对权重码本索引与稀疏偏移索引进行变长熵编码 → 累计缩小 **$35\times\text{–}49\times$**，精度无损。

Deep Compression 在 6 个经典网络上的压缩效果（Slide 40）：

| 网络（Network） | 原始大小 | 压缩后大小 | 压缩比 | 原始精度 | 压缩后精度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LeNet-300** | 1070 KB | 27 KB | $40\times$ | 98.36% | 98.42% |
| **LeNet-5** | 1720 KB | 44 KB | $39\times$ | 99.20% | 99.26% |
| **AlexNet** | 240 MB | 6.9 MB | $35\times$ | 80.27% | 80.30% |
| **VGGNet** | 550 MB | 11.3 MB | $49\times$ | 88.68% | 89.09% |
| **GoogleNet** | 28 MB | 2.8 MB | $10\times$ | 88.90% | 88.92% |
| **ResNet-18** | 44.6 MB | 4.0 MB | $11\times$ | 89.24% | 89.28% |

#### （3）紧凑网络架构设计 + 深度压缩：SqueezeNet（Slides 41–42）

既然压缩冗余模型能取得数十倍缩减，*“我们能否从一开始就设计紧凑模型？”* **SqueezeNet**（Iandola et al., 2016）通过 **Fire Module** 结构（输入 64 通道 → $1\times 1$ Squeeze 卷积降至 16 通道 → 并行 $1\times 1$ Expand 64 通道与 $3\times 3$ Expand 64 通道 → 拼接输出 128 通道）在原生参数量上即实现相对 AlexNet 的 $50\times$ 压缩，再叠加 Deep Compression 可将模型压至不足 **0.5 MB**（$510\times$ 压缩）：

| 网络 | 压缩方法 | 模型体积 | 压缩比 | ImageNet Top-1 | ImageNet Top-5 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| AlexNet | — | 240 MB | $1\times$ | 57.2% | 80.3% |
| AlexNet | SVD | 48 MB | $5\times$ | 56.0% | 79.4% |
| AlexNet | Deep Compression | 6.9 MB | $35\times$ | 57.2% | 80.3% |
| SqueezeNet | — | 4.8 MB | $50\times$ | 57.5% | 80.3% |
| **SqueezeNet** | **Deep Compression** | **0.47 MB** | **$510\times$** | **57.5%** | **80.3%** |

### 4.4 K-Means 权重量化的局限性（Slide 43）

尽管 K-Means 量化压缩率极高，但其在通用硬件推理中存在显著局限：
- 运行时推理必须先通过查找表（Lookup Table / Codebook）将无符号整数索引**解码（decode）**回 32-bit 浮点权重；
- **仅节省模型的静态存储开销**（及部分权重访存带宽）；
- 实际的卷积/矩阵乘、偏置加法、ReLU 激活以及输入输出特征图访存**全部仍然是浮点运算**，无法利用硬件低比特整数算术单元的高能效优势。

---

## 五、线性仿射量化与纯整数推理（Slides 44–67）

为了在存储压缩的同时真正实现**纯整数算术推理（Integer-Arithmetic-Only Inference）**，工业界与学术界最核心的方案是**线性量化（Linear Quantization）**（代表作：Jacob et al., CVPR 2018）。

### 5.1 线性量化的仿射映射定义（Slides 46–49）

线性量化将整数 $q$ 到浮点实数 $r$ 定义为一个**仿射映射（Affine Mapping）**：

$$r = S(q - Z)$$

其中各参数的含义与数据类型为：
- $r$：原始浮点实数（Floating-point）；
- $q$：量化后的 $N$-bit 整数（Integer）；
- $S$：**缩放因子（Scale）**，浮点数量化参数，代表相邻两个整数刻度对应的浮点步长；
- $Z$：**零点（Zero Point）**，与 $q$ 同位宽的整数量化参数，其关键作用是**确保实数 $r = 0$ 能够被整数 $q = Z$ 精确表示**（无任何零点量化误差，对卷积零填充和 ReLU 零激活至关重要）。

![Lecture 5 Slide 47：线性仿射量化示例——将 4×4 浮点权重矩阵映射为 2-bit 有符号整数权重，配合零点 Z=-1 与缩放因子 S=1.07 重构权重并计算量化误差](/assets/images/lec05_s47.png)

对于 $N$-bit 二进制补码有符号整数，量化整数域的上下界 $[q_{\min}, q_{\max}]$ 为（Slide 49）：

| 位宽（Bit Width） | $q_{\min}$ | $q_{\max}$ |
| :---: | :---: | :---: |
| 2 | $-2$ | $1$ |
| 3 | $-4$ | $3$ |
| 4 | $-8$ | $7$ |
| $N$ | $-2^{N-1}$ | $2^{N-1} - 1$ |

### 5.2 缩放因子 $S$ 与零点 $Z$ 的计算（Slides 50–53）

在**非对称线性量化（Asymmetric Linear Quantization）**中，将浮点动态范围 $[r_{\min}, r_{\max}]$ 的两端分别对齐到整数边界 $[q_{\min}, q_{\max}]$：

$$r_{\max} = S(q_{\max} - Z), \qquad r_{\min} = S(q_{\min} - Z)$$

1. **求解缩放因子 $S$**（两式相减消去 $Z$）：
   $$S = \frac{r_{\max} - r_{\min}}{q_{\max} - q_{\min}}$$
   代入前述 $4\times 4$ 权重矩阵（$r_{\max} = 2.12,\ r_{\min} = -1.08$）与 2-bit 有符号整数（$q_{\max} = 1,\ q_{\min} = -2$）：
   $$S = \frac{2.12 - (-1.08)}{1 - (-2)} = \frac{3.20}{3} \approx 1.07$$

2. **求解零点 $Z$**（由 $r_{\min} = S(q_{\min} - Z)$ 移项并四舍五入为整数）：
   $$Z = \text{round}\!\left(q_{\min} - \frac{r_{\min}}{S}\right)$$
   代入同一示例：
   $$Z = \text{round}\!\left(-2 - \frac{-1.08}{1.07}\right) = \text{round}(-0.99) = -1$$

用 $S = 1.07, Z = -1$ 量化后，2-bit 整数值 `1, 0, -1, -2` 分别重构为 `2.14, 1.07, 0, -1.07`，重构权重矩阵与量化误差矩阵见 Slide 47 原图。

### 5.3 线性量化矩阵乘法的纯整数推导（Slides 54–57）

考虑矩阵乘法 $Y = WX$，对权重 $W$、输入 $X$、输出 $Y$ 均应用线性仿射量化：

$$S_Y(q_Y - Z_Y) = S_W(q_W - Z_W) \cdot S_X(q_X - Z_X)$$

两边同除以 $S_Y$ 并展开乘积项：

$$q_Y = \frac{S_W S_X}{S_Y}\Big(\underbrace{q_W q_X}_{\text{N-bit 整数乘法}} - \underbrace{Z_W q_X}_{\text{需运行时动态计算}} - \underbrace{Z_X q_W + Z_W Z_X}_{\text{可离线预计算}}\Big) + \underbrace{Z_Y}_{\text{N-bit 整数加法}}$$

各项的硬件实现细节：
1. **$q_W q_X$**：执行 $N$-bit 整数乘法，并在 **32-bit 整数累加器**中完成加减累加，防止溢出；
2. **$-Z_X q_W + Z_W Z_X$**：权重与量化参数在部署前固定，可离线**预计算（Precompute）**；
3. **$-Z_W q_X$**：由于 $q_X$ 是运行时输入的激活值，若 $Z_W \neq 0$，每次推理都必须额外对输入做规约计算，带来显著开销；
4. **重缩放因子 $\frac{S_W S_X}{S_Y}$ 的定点化（Slide 56）**：经验上该比值始终落在区间 $(0, 1)$ 内，可分解为：
   $$\frac{S_W S_X}{S_Y} = 2^{-n} M_0, \qquad M_0 \in [0.5, 1)$$
   从而将浮点缩放替换为一次**定点整数乘法（乘以 $M_0$ 的定点表示）**与一次**算术右移位（Bit Shift $n$ 位）**，将 32-bit 累加结果重缩放回 $N$-bit 整数，全程不涉及任何浮点指令！

### 5.4 对称线性量化消除 $Z_W$ 运行时开销（Slides 58–60）

既然 $Z_W \neq 0$ 会引入昂贵的运行时项 $-Z_W q_X$，如果强行约束权重的零点 **$Z_W = 0$** 会怎样？

神经网络的权重通常近似关于 $0$ 对称分布，因此非常适合采用**对称线性量化（Symmetric Linear Quantization）**：设定零点 $Z = 0$，并将浮点映射范围取对称区间 $[-|r|_{\max}, |r|_{\max}]$。

在**全范围模式（Full Range Mode，Slide 59）**下，利用下界映射 $r_{\min} = S(q_{\min} - Z)$ 与 $q_{\min} = -2^{N-1}$：

$$S = \frac{r_{\min}}{q_{\min} - Z} = \frac{-|r|_{\max}}{q_{\min}} = \frac{|r|_{\max}}{2^{N-1}}$$

令权重量化采用对称量化（$Z_W = 0$）后，矩阵乘法公式中含 $Z_W$ 的两项彻底消失（Slide 60）：

$$q_Y = \frac{S_W S_X}{S_Y}\big(q_W q_X - Z_X q_W\big) + Z_Y$$

此时除核心整数矩阵乘 $q_W q_X$ 之外，余项 $-Z_X q_W$ 完全与运行时输入无关，可 100% 离线预计算。

### 5.5 带偏置的全连接层与卷积层纯整数推理（Slides 61–66）

#### （1）全连接层 $Y = WX + b$（Slides 61–64）

加入偏置项 $b$ 并代入仿射量化公式（且权重对称量化 $Z_W = 0$）：

$$S_Y(q_Y - Z_Y) = S_W S_X (q_W q_X - Z_X q_W) + S_b(q_b - Z_b)$$

为使偏置能直接与 32-bit 整数乘累加结果对齐相加，**约定偏置采用零点 $Z_b = 0$、缩放因子 $S_b = S_W S_X$ 的 32-bit 整数量化**：

$$S_Y(q_Y - Z_Y) = S_W S_X (q_W q_X - Z_X q_W + q_b)$$

将离线可预计算的偏置与零点补偿项合并为统一有效偏置 $q_{\text{bias}}$（32-bit 整数）：

$$q_Y = \frac{S_W S_X}{S_Y}\big(q_W q_X + q_{\text{bias}}\big) + Z_Y, \qquad q_{\text{bias}} = q_b - Z_X q_W$$

> **注**：$q_b$ 与 $q_{\text{bias}}$ 均为 **32-bit 整数**（偏置参数量极少，INT32 存储开销微乎其微且可避免精度损失）。关于如何标定激活量化参数 $S_X, Z_X$，将在下一讲（Lecture 06）详细讨论。

#### （2）卷积层 $Y = \text{Conv}(W, X) + b$（Slides 65–66）

由于卷积本质上仍是线性算子，全连接层的推导可无缝推广至卷积层（同样令 $Z_W = 0,\ Z_b = 0,\ S_b = S_W S_X$）：

$$q_Y = \frac{S_W S_X}{S_Y}\big(\text{Conv}(q_W, q_X) + q_{\text{bias}}\big) + Z_Y, \qquad q_{\text{bias}} = q_b - \text{Conv}(q_W, Z_X)$$

卷积层的纯整数推理数据流（Slide 66）为：
1. 量化输入 $q_X$（$N$-bit int）与量化权重 $q_W$（$N$-bit int）进入整数卷积核，累加输出 `int32`；
2. 加上预计算的 32-bit 整数偏置 $q_{\text{bias}}$（`int32`）；
3. 乘以定点缩放因子 $S_W S_X / S_Y$（定点乘 + 移位），重缩放回 $N$-bit 整数；
4. 加上输出零点 $Z_Y$（$N$-bit int），得到最终量化输出特征图 $q_Y$（注：原 Slide 66 图中输出框文字偶印为 `qW`，实指量化输出 `qY`）。

### 5.6 INT8 纯整数线性量化实验结果（Slide 67）

Jacob 等人在 CVPR 2018 论文中验证了 INT8 纯整数线性量化的精度与端侧加速效果：

| 神经网络模型 | 浮点模型（FP32）Top-1 精度 | 8-bit 纯整数量化精度 |
| :--- | :---: | :---: |
| **ResNet-50** | 76.4% | 74.9% |
| **Inception-V3** | 78.4% | 75.4% |

在 **Snapdragon 835 大核**上对不同宽度/分辨率的 **MobileNets**（ImageNet）测试延迟-精度帕累托前沿（5 ms–120 ms 区间）：**8-bit 纯整数推理曲线全面主导浮点推理曲线**——在同等延迟下取得显著更高的 Top-1 精度，或在同等精度下实现约 $2\times\text{–}3\times$ 的实测延迟加速。

---

## 六、本讲总结与参考文献（Slides 68–70）

### 6.1 核心总结（Slide 69）

本讲系统学习了以下三大块内容：
1. **现代计算系统中的数值数据类型**：无符号/原码/补码整数、定点数、IEEE 754 浮点数（规格化/次规格化/特殊值）、FP16/BF16/FP8（E4M3 与 E5M2）以及 INT4/FP4；
2. **神经网络量化的基本思想**：将权重与激活从连续浮点值约束映射到有限离散集合；
3. **两类核心量化方法**：
   - **基于 K-Means 的权重量化**：通过码本共享与梯度归约微调（配合剪枝与霍夫曼编码）实现极高存储压缩率（Deep Compression 达 $35\times\text{–}49\times$，叠加 SqueezeNet 达 $510\times$），但计算仍为浮点；
   - **线性仿射量化**：通过 $r = S(q - Z)$、对称权重量化（$Z_W = 0$）、INT32 偏置融合与定点重缩放（$2^{-n} M_0$），实现真正的纯整数矩阵乘与卷积推理。

### 6.2 参考文献（Slide 70）

1. Deng et al., *Model Compression and Hardware Acceleration for Neural Networks: A Comprehensive Survey*, IEEE, 2020.
2. Horowitz, M., *Computing's Energy Problem (and What We Can Do About it)*, IEEE ISSCC, 2014.
3. Han et al., *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding*, ICLR, 2016.
4. Intel Labs, *Neural Network Distiller — Quantization Algorithms*: `https://intellabs.github.io/distiller/algo_quantization.html`
5. Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*, CVPR, 2018.
6. Courbariaux et al., *BinaryConnect: Training Deep Neural Networks with Binary Weights during Propagations*, NeurIPS, 2015.
7. Courbariaux et al., *Binarized Neural Networks: Training Deep Neural Networks with Weights and Activations Constrained to +1 or −1*, arXiv, 2016.
8. Rastegari et al., *XNOR-Net: ImageNet Classification using Binary Convolutional Neural Networks*, ECCV, 2016.
9. Li et al., *Ternary Weight Networks*, arXiv, 2016.
10. Zhu et al., *Trained Ternary Quantization*, ICLR, 2017.
