在 MIT 6.5940 的全栈知识体系中，第 10 讲是从“数据中心 / 手机端高效推理”迈向**“极限嵌入式 AI 系统（TinyML）”**的分水岭。当硬件目标从拥有数 GB LPDDR 的智能手机骤降为仅配备 **256–320 KB SRAM 与 1 MB Flash** 的微控制器（MCU）时，传统的模型压缩手段（仅压参数量或仅压 FLOPs）会全线失效——哪怕模型只有 1 MB 权重，只要任意单层的中间特征图超出 256 KB，程序就会直接触发硬件级内存溢出（OOM）而无法启动。

本精学导读将从系统架构师与编译器的双重视角，系统拆解本讲的四大核心工程支柱：**MCU 极致存储约束建模**、**MCUNet（TinyNAS + TinyEngine）软硬件协同设计**、**MCUNetV2 分块推理的感受野与峰值内存数学推导**，以及课程压轴前瞻的**256 KB 端侧训练（QAS 量化感知缩放与 Sparse Update 稀疏更新）**，并贯通视觉、音频与时序异常检测三大落地场景。

---

## 一、全栈定位：为什么 256 KB SRAM / 1 MB Flash 改写了 AI 系统设计范式？

### 1.1 云端、移动端与微控制器的系统边界

![Lecture 10 Slide 17：移动端 AI 与微型 AI（MCU）的硬件约束对比](/assets/images/lec10_s17.png)
*图 1（Slide 17）：移动端 AI 与 TinyML 的根本区别——除延迟与能耗外，SRAM 容量成为一票否决的硬约束（Hard Constraint）。*

从硬件体系结构看，微控制器（如 ARM Cortex-M4 / M7）与 GPU、手机 SoC 的差异远不止“算力慢一点”，而是**整个存储层次结构的坍塌**：
- **没有片外 DRAM，没有操作系统虚拟内存（MMU / Page Swap）**：MCU 上运行的通常是裸机（Bare-metal）或超轻量 RTOS，所有动态数据必须硬塞进片上几十至几百 KB 的 SRAM 中。
- **片上存储物理隔离（Harvard / 类哈佛访问特性）**：
  - **Flash（通常 1 MB，只读/极慢擦写）**：存放只读的神经网络权重参数、常数表与编译后的二进制机器码。
  - **SRAM（通常 256 KB–320 KB，高速读写）**：存放运行时动态产生的输入激活、输出激活、临时计算缓冲（如 `im2col` 缓冲）、运行时栈（Stack）与框架元数据。

![Lecture 10 Slide 21：CNN 张量在微控制器 SRAM 与 Flash 中的映射关系及典型 MCU 规格](/assets/images/lec10_s21.png)
*图 2（Slide 21）：CNN 张量在 MCU 物理存储器中的映射，以及 Arduino Nano 33 BLE Sense（256 KB SRAM / 1 MB Flash）与 STM32 F746ZG（320 KB SRAM / 1 MB Flash）的基准规格。*

### 1.2 精确的 MCU 资源账本与倒残差块的“激活陷阱”

幻灯片给出的简化估算为 $\text{Flash} = \text{Model Size}$ 与 $\text{Peak SRAM} = \max_l (\text{Act}_{\text{in}, l} + \text{Act}_{\text{out}, l})$。在真实嵌入式工程落地时，必须计入完整账本：

$$\text{Flash}_{\text{total}} = \underbrace{\sum_{l} |\mathbf{W}_l| \cdot \frac{b_w}{8}}_{\text{静态模型权重}} + \underbrace{\text{Code}_{\text{runtime + kernels}}}_{\text{推理引擎与算子二进制}} + \underbrace{\text{Firmware}_{\text{HAL/Sensor}}}_{\text{外设驱动与固件}}$$

$$\text{SRAM}_{\text{total}} = \max_{l} \Bigl( \underbrace{\text{Act}_{\text{in}, l} + \text{Act}_{\text{out}, l}}_{\text{动态输入/输出特征图}} + \underbrace{\text{Buf}_{\text{im2col}, l}}_{\text{卷积展开临时缓冲}} \Bigr) + \underbrace{\text{Meta}_{\text{graph}} + \text{Stack}}_{\text{图元数据与调用栈}}$$

**核心工程问题：为什么 MobileNetV2 参数量比 ResNet-18 缩小了 4.6$\times$，峰值激活反而暴涨了 1.8$\times$（Slide 25）？**

罪魁祸首正是 MobileNetV2 赖以成名的**倒残差结构（Inverted Residual Block, 通道扩展比 $t = 6$）**。在网络前段空间分辨率极高（$112 \times 112$）时，倒残差块执行“**先扩通道 $\to$ 深度卷积 $\to$ 再压通道**”：

```text
Standard Residual (ResNet):       Inverted Residual (MobileNetV2, t=6):
High-C ──► 1x1 压窄 ──► 3x3 ──► High-C    Low-C ──► 1x1 扩宽6x ──► 3x3 DW ──► Low-C
   (高维在两端，低维在中间)                      ▲ 致命的 SRAM 尖峰！
                                          [112 x 112 x 16] -> [112 x 112 x 96]
```

我们做一次精确的 INT8（1 Byte/元素）字节级核算（输入分辨率 $224 \times 224$）：
1. 首层 `Conv3x3 (s=2, C=32)` 输出为 $112 \times 112 \times 32 = 401{,}408\text{ B} \approx 392\text{ KB}$；
2. 紧接着 Block 1 输出 $112 \times 112 \times 16 = 200{,}704\text{ B} \approx 196\text{ KB}$；
3. 进入 Block 2（$t=6, s=2$）的 $1\times 1$ 扩展层后，特征图瞬间膨胀为：
   $$112 \times 112 \times (16 \times 6) = 1{,}204{,}224\text{ B} \approx 1{,}176\text{ KB}$$
4. 随后执行 $3\times 3$ Depthwise Conv（$s=2$），其输入（$1{,}176\text{ KB}$）与输出（$56\times 56\times 96 \approx 294\text{ KB}$）若同时常驻 SRAM，单层就需要 **$1{,}470\text{ KB}$**（若是 $s=1$ 的高分辨率扩展块，输入输出加和更超过 $2.3\text{ MB}$）！

这正是 Slide 24 中 INT8 量化版 MobileNetV2 仍超标 320 KB 约束约 **5$\times$**（实测逐层峰值 1372 KB）的根本物理原因。

<div class="callout" markdown="1">
**核心工程洞察：Flash 约束看总量，SRAM 约束看峰值**
Flash 占用是全网权重的**求和（$\sum_l$）**，可以通过深度可分离卷积和量化线性压低；但 SRAM 占用是逐层激活的**最大值（$\max_l$）**，具有极强的“木桶短板效应”。哪怕网络后 90% 的层都只需 50 KB SRAM，只要前 2 层有一个 $112\times 112\times 96$ 的扩展张量，整个模型就会在 256 KB MCU 上瞬间 OOM。
</div>

---

## 二、MCUNet 深度拆解：TinyNAS + TinyEngine 软硬件协同设计

面对“架构不适配 SRAM”与“通用解释器浪费内存”的双重困境，MCUNet 打破了传统“固定推理库做 NAS（ProxylessNAS/MnasNet）”或“固定网络调编译器（TVM）”的单向优化，构建了 **TinyNAS（算法）+ TinyEngine（系统）** 的双向闭环协同设计。

### 2.1 TinyNAS 两阶段搜索的数学原理解析

![Lecture 10 Slide 37：直接复用移动端搜索空间无法适配微控制器硬件](/assets/images/lec10_s37.png)
*图 3（Slide 37）：搜索空间失配问题。由于目标平台 SRAM 缩小 13,000$\times$，必须先重塑搜索空间本身，再进行子网搜索。*

#### 阶段一：零训练成本的搜索空间优化（Automated Search Space Optimization）

为什么 TinyNAS 在进入超网训练前，要先用 $(W, R)$（宽度乘子、输入分辨率）筛选最优设计空间？我们可以用**缩放律（Scaling Law）**推导出 Slide 46–47 背后的精确数学逻辑。

对于一个 MobileNet 类基准架构，按宽度乘子 $W$ 与输入分辨率 $R$ 全局缩放后，三大核心指标满足如下标度律：
- **静态权重占用（Flash）**：卷积核尺寸 $k^2 C_{\text{in}} C_{\text{out}}$ 与空间分辨率无关，仅与通道宽度呈平方关系：
  $$\text{Flash}(W, R) \propto W^2 \le F_{\max}$$
- **动态激活峰值（SRAM）**：特征图体积 $H \times W_{\text{sp}} \times C$ 与分辨率呈平方关系、与通道宽度呈线性关系：
  $$\text{SRAM}(W, R) \propto W \cdot R^2 \le M_{\max}$$
- **模型计算容量（FLOPs）**：
  $$\text{FLOPs}(W, R) \propto W^2 \cdot R^2 = W \cdot \bigl(W R^2\bigr)$$

将两个硬件硬约束联立，立即得到在资源边界上**最大化模型表达容量（FLOPs）**的解析趋势：
1. **Flash 预算 $F_{\max}$ 增大，SRAM 预算 $M_{\max}$ 不变**：
   宽度上界 $W_{\max} \propto \sqrt{F_{\max}}$ 放宽。为了不突破固定 SRAM 上限 $W R^2 \le M_{\max}$，必须按 $R \propto W^{-1/2}$ **减小分辨率**；此时总计算容量 $\text{FLOPs} \propto W \cdot M_{\max}$ 仍随 $W$ **线性增长**！这严格证明了 Slide 47 的规律：**Flash 增大 $\to$ 选更大通道宽度 $W$、更小分辨率 $R$**。
2. **SRAM 预算 $M_{\max}$ 增大，Flash 预算 $F_{\max}$ 不变**：
   宽度 $W$ 已被 Flash 锁死在 $W_{\max} \propto \sqrt{F_{\max}}$；唯一可利用新增 SRAM 提升容量的方式就是按 $R \propto \sqrt{M_{\max} / W_{\max}}$ **增大分辨率 $R$**！这严格证明了 Slide 47 的第二条规律：**SRAM 增大 $\to$ 选更大分辨率 $R$**。

在实际工程中，因为不同块的步长、扩展比与 TinyEngine 内存复用带来离散非光滑性，TinyNAS 在每个候选 $(W, R)$ 空间内随机采样 $m$ 个子网（无需任何训练！），剔除超限子网后绘制满足约束子网的 **FLOPs 累积分布函数（CDF）**：
- 分布曲线越靠右（例如 `w0.5-r144` 的均值 52.0 M FLOPs、80% 分位数达 50.3 M FLOPs），意味着该设计空间在同等 SRAM/Flash 约束下能容纳更高容量的架构，最终搜索精度达到 **78.7%**；
- 分布靠左的劣质空间（如 `w0.7-r96` 或 `w0.4-r112`，80% 分位数仅 32.3 M FLOPs），最终搜索精度跌至 **74.2%**。

#### 阶段二：权重共享超网与均匀内存分布

确定最优 $(W^*, R^*)$ 空间后，TinyNAS 训练一个权重共享超网（Once-for-All 范式，嵌套不同卷积核大小、扩展比与每阶段层数），并在 TinyEngine 实测内存/延迟反馈下做演化搜索。对比 MobileNetV2，TinyNAS 自动把前两阶段块间的“最大峰值 / 平均峰值”比值从 **2.2$\times$** 压平至 **1.6$\times$**（Slide 49），消除了尖峰浪费，把每一 KB 宝贵的 SRAM 都转化为了有效模型容量。

---

### 2.2 TinyEngine：为什么“AOT 代码生成 + 就地深度卷积”能撬动架构红利？

在传统 TinyML 部署中，TensorFlow Lite Micro（TFLM）或 CMSIS-NN 常采用**解释器（Interpreter）模式**：运行时把模型图（FlatBuffer）加载进内存，通过通用循环逐算子派发。这在 256 KB MCU 上带来三大系统开销：
1. **运行时元数据开销**：图结构、张量描述符、算子注册表消耗几十 KB SRAM 与 Flash；
2. **死代码膨胀**：通用二进制必须链接所有可能算子的多种数据布局实现；
3. **缺乏算子级内存穿透优化**：标准逐层执行必须为每个算子同时分配完整输入缓冲与输出缓冲。

**TinyEngine 采用全编译期（Ahead-of-Time, AOT）代码生成范式**，实现了四项关键底层优化：

| 优化维度 | 传统解释器（如 TFLite Micro） | TinyEngine（编译期代码生成） | 系统收益 |
| :--- | :--- | :--- | :--- |
| **图解析与内存规划** | 运行时动态解析 FlatBuffer 并分配 Arena | **编译期静态生成 C 源码与精确内存偏移** | 消除解释器开销，显著降低 SRAM 碎片与二进制体积 |
| **深度卷积内存调度** | 输入与输出各占一份完整 $C \times H \times W$ 缓冲 | **In-place Depthwise Conv（就地深度卷积）** | 高维扩展层峰值 SRAM **直降近 2$\times$** |
| **算子内核生成** | 通用分支循环（含大量运行时条件判断） | **按层尺寸特化展开 + ARM DSP `SMLAD` SIMD** | 消除分支与循环开销，延迟降低 1.5–3$\times$ |
| **Im2Col 缓冲策略** | 一次性展开整幅特征图（极占 SRAM） | **逐列/逐 2 列微块流式展开（Column-wise Im2Col）** | 临时缓冲区压至仅几 KB |

#### 深入理解 TinyEngine 的杀手锏：In-place Depthwise Convolution

标准 $3\times 3$ 深度卷积（Depthwise Conv, stride=1）在各通道间**完全没有跨通道数据依赖**！传统实现为了防止覆盖未读数据，不得不开辟两块等大的缓冲区（共 $2 C H W$ 字节）。而 TinyEngine 利用通道独立性，在 SRAM 中执行**逐通道就地覆写**：

```text
传统 Depthwise Conv (stride=1): 需要 2 * C * H * W 字节
+---------------------------+   +---------------------------+
| Input Tensor (C x H x W)  |-->| Output Tensor (C x H x W) |  Peak = 2 * C*H*W
+---------------------------+   +---------------------------+

TinyEngine In-place Depthwise Conv: 仅需 (C + 1) * H * W 字节！
+----+----+----+----+-------+   +----------+
| c0 | c1 | c2 | .. | c_{C-1}|   | 1-Ch Tmp | (仅 1 个通道大小 H x W)
+----+----+----+----+-------+   +----------+
  │                              ▲
  └──► 1. 计算通道 c0 存入 Tmp ──┘
  ◄─── 2. 将 Tmp 覆写回原 c0 槽位（c0 输入已不再需要！）
       3. 依次处理 c1, c2, ..., c_{C-1}
```

对于通道数 $C = 96$ 的倒残差扩展层，内存占用从 $2 \times 96 HW = 192 HW$ 骤降至 $(96 + 1) HW = 97 HW$，**直接省下近 50% 的峰值激活内存！**

**这就是“软硬件协同设计”的精髓**：如果没有 TinyEngine 的就地深度卷积，TinyNAS 在搜索时会被迫放弃所有大扩展比模块；而有了 TinyEngine 将扩展层峰值腰斩后，TinyNAS 便能放心地在同等 256 KB SRAM 下搜出更深、更宽的高精度网络，最终在 STM32H743 上以 INT4 量化实现 **70.7% ImageNet Top-1**（较 MobileNetV2+CMSIS-NN 暴涨 **+17%**）。

---

## 三、MCUNetV2 深度推导：Patch-by-Patch 推理与感受野重分布

尽管 MCUNet 已极为高效，但只要沿用**逐层推理（Per-layer Inference）**，CNN 天生的“前肥后瘦”内存分布就永远是悬在头顶的达摩克利斯之剑：在 MobileNetV2 中，前 5 个 Block 峰值高达 **1372 KB**，而后 12 个 Block 全部低于 **256 KB**（相差 **8$\times$**，Slides 51–53）。

MCUNetV2 的破局思路直击要害：**只对前 $L$ 个高内存层改用空间分块推理（Patch-by-Patch Inference），待特征图经过数次下采样变得足够小之后，再无缝切回常规逐层推理。**

### 3.1 感受野、输入 Patch 尺寸与峰值 SRAM 的严密推导

设网络前 $L$ 层构成**分块阶段（Patch-based Stage）**，第 $l \in \{1, \dots, L\}$ 层的卷积核尺寸为 $k_l$、步长为 $s_l$。我们先通过标准递推式求出前 $L$ 层的累计有效步长（Cumulative Stride）$S_L$ 与有效感受野（Receptive Field）$R_L$：

$$S_0 = 1, \quad R_0 = 1$$

$$S_l = S_{l-1} \cdot s_l, \qquad R_l = R_{l-1} + (k_l - 1) S_{l-1} \qquad (l = 1, \dots, L)$$

假设第 $L$ 层输出的完整特征图尺寸为 $H_L \times W_L \times C_L$。我们将其空间平面均匀划分为 **$P \times P$ 个互不重叠的输出块（Output Patches）**，每个输出块的边长为：

$$h_L = \frac{H_L}{P}, \qquad w_L = \frac{W_L}{P}$$

为保证分块拼接后的结果与整图逐层推理**逐比特数学等价**，要完整计算出第 $L$ 层中任意一个 $h_L \times w_L$ 输出块，反推回原始输入层（第 $0$ 层）所需的输入块（Input Patch）边长为：

$$h_0 = (h_L - 1) S_L + R_L, \qquad w_0 = (w_L - 1) S_L + R_L$$

更一般地，对于任意中间第 $l$ 层，令 $S_{l \to L} = S_L / S_l$、$R_{l \to L}$ 为从第 $l$ 层到第 $L$ 层的局部感受野，则单次分块流经第 $l$ 层时只需在 SRAM 中维护如下尺寸的局部激活张量：

$$h_l = (h_L - 1) S_{l \to L} + R_{l \to L}, \qquad w_l = (w_L - 1) S_{l \to L} + R_{l \to L}$$

由此可以精确写出**逐块推理的峰值 SRAM 公式**，与常规逐层推理直接对照：

$$\text{SRAM}_{\text{per-layer}} = \max_{0 \le l < L} \Bigl( H_l W_l C_l + H_{l+1} W_{l+1} C_{l+1} \Bigr)$$

$$\text{SRAM}_{\text{per-patch}} = \underbrace{H_L W_L C_L}_{\text{全量常驻的阶段末输出}} + \max_{0 \le l < L} \Bigl( h_l w_l C_l + h_{l+1} w_{l+1} C_{l+1} \Bigr)$$

```text
Per-layer Inference (需完整缓存高分辨率层):
[ 整幅输入 H0xW0 ] ──conv1──► [ 整幅中间 H1xW1 (巨大!) ] ──conv2(s=2)──► [ 缩小输出 H2xW2 ]

Per-patch Inference (2x2 分块，中间激活按 ~1/P^2 锐减):
+-----+-----+
| P00 |  ·  | ──conv1──► [ 小块中间 h1xw1 ] ──conv2(s=2)──► 写入完整输出 [ H2xW2 ] 的左上象限
|  ·  |  ·  |   (含边界 Halo 重叠区)                        (算完即释放 P00 的中间 SRAM！)
+-----+-----+
依次处理 P00 -> P01 -> P10 -> P11，拼接出完整 H2xW2 后，切回常规逐层推理！
```

### 3.2 Halo 重叠区计算开销推导与“感受野重分布”

为什么不能无限制地增大分块数 $P$ 或把所有层都纳入分块阶段（增大 $L$）？关键在于相邻输出块反推输入区域时产生的**边界重叠区（Halo / Spatial Overlapping，Slides 59–62）**。

考察输入层（或任意中间层）被所有 $P \times P$ 个分块累计计算的像素总面积与整图面积之比，可精确定义**重复计算开销比（Computation Overhead / Overlap Ratio）**：

$$\text{Overhead}_0 = \frac{P^2 \cdot h_0 \cdot w_0}{H_0 \cdot W_0} - 1$$

将 $H_0 \approx P \cdot h_L \cdot S_L$ 代入 $h_0 = (h_L - 1) S_L + R_L = h_L S_L + (R_L - S_L)$，得：

$$\frac{h_0}{H_0 / P} = 1 + \frac{P \cdot (R_L - S_L)}{H_0}$$

（注：考虑到图像最外围边界块只需向内侧扩展 Halo，精确平均重叠宽度受 $P-1$ 条内部切缝控制，更精确的平均面积比近似为 $\left(1 + \frac{(P-1)(R_L - S_L)}{H_0}\right)^2 - 1$。）

这个公式暴露了 MCUNetV2 面临的核心矛盾：
- **感受野 $R_L$ 越大**（例如前段堆叠了多层 $3\times 3$ 或 $5\times 5$ 卷积），光晕宽度 $(R_L - S_L)$ 越宽，每个小块都需要重复读取并卷积大片邻域像素；
- 在标准 MobileNetV2 上直接启用分块推理，虽把峰值 SRAM 从 **1372 KB 暴降 8$\times$ 至 172 KB**，但光晕重叠使总计算量从 **301 M MACs 涨至 330 M MACs（+10% 开销）**（Slide 63）。

**MCUNetV2 的破局之举：感受野重分布（Receptive Field Redistribution） + 联合搜索**

![Lecture 10 Slide 65：MCUNetV2 神经网络架构与推理调度的联合自动搜索框架](/assets/images/lec10_s65.png)
*图 4（Slide 65）：MCUNetV2 联合搜索框架。将网络架构（层数、通道数、卷积核尺寸）与推理调度（分块数 $P\times P$、分块层数 $L$、TinyEngine 编译旋钮）统一优化。*

1. **感受野重分布（Slide 64）**：主动减小前 $L$ 层分块阶段的卷积核尺寸（如全部限制在 $3\times 3$）并削减前段层数以压缩 $R_L$，从而大幅削减 Halo 重叠计算；同时把省出的计算量与参数容量补偿到后段逐层推理阶段（无 Halo 开销）。结果：**总计算量回落至 301 M MACs（额外开销归零），而分类与检测精度分毫不降！**
2. **联合自动搜索解剖出的“黄金架构规律”（Slides 68–72）**：
   - **前段（Per-patch stage）**：小卷积核（$3\times 3$）抑制感受野膨胀，降低 Halo 重算率；
   - **中段（刚切回 Per-layer 的过渡层）**：小通道扩展比（Expansion Ratio），防止切回逐层推理后产生新的次级内存尖峰；
   - **后段（低分辨率深层）**：大通道扩展比与大卷积核，利用极小的空间尺寸以近乎零 SRAM 代价换取极高的语义表达力；
   - **更高输入分辨率**：对目标检测（Pascal VOC mAP 从 51.4% 暴涨 **+16.9%** 至 **68.3%**）和 VWW（峰值内存再降 **4$\times$** 至仅 **30 KB**）等空间分辨率敏感任务带来跨越式收益。

---

## 四、进阶深化：256 KB 内存下的端侧训练（On-Device Training）

课程 Slide 81 预告了 TinyML 最具挑战性的前沿方向——*On-Device Training Under 256KB Memory*（Lin et al., NeurIPS 2022）。在隐私敏感（如个人健康监测、室内摄像头）或非平稳环境（如工厂设备老化漂移）下，设备必须在本地直接用新数据微调模型，绝不能把原始数据上传云端。

### 4.1 为什么 MCU 端侧训练比推理困难一个数量级？

| 瓶颈维度 | 端侧推理（Inference） | 端侧训练（On-Device Training） |
| :--- | :--- | :--- |
| **激活内存生命周期** | 用完即弃（只需相邻 2 层激活） | 反向求权重梯度 $\frac{\partial \mathcal{L}}{\partial \mathbf{W}_l} = \mathbf{X}_l^\top \frac{\partial \mathcal{L}}{\partial \mathbf{Y}_l}$ 必须**缓存全网所有待更新层的前向激活 $\mathbf{X}_l$**，内存暴涨 10–30$\times$ |
| **数值精度与优化器状态** | 纯 INT8 定点推理，BN 已折叠进权重 | 传统训练依赖 FP32 权重副本 + 动量/Adam 状态（内存翻 3–4$\times$），且 MCU 上没有 BN 层可实时更新统计量 |
| **系统运行时** | 前向静态图执行 | PyTorch/TF 自动微分运行时动辄数百 MB，无法装入 256 KB MCU |

MCUNetV3（NeurIPS 2022）通过**算法-系统三位一体设计**将端侧微调彻底压进 256 KB SRAM：**Quantization-Aware Scaling（QAS）** + **Sparse Update（稀疏更新）** + **Tiny Training Engine（TTE）**。

### 4.2 Quantization-Aware Scaling（QAS）：修复纯 INT8 量化图上的梯度畸变

在 MCU 上为了节省 Flash 与 SRAM，微调直接在**纯 INT8 量化模型（无 FP32 Master Weights、无 BN 层）**上进行。实验发现，直接用常规 SGD 在量化图上微调会导致精度暴跌甚至不收敛！

**根本数学原因在于“梯度/权重幅值比（Gradient-to-Weight Ratio）”被量化缩放因子 $s_W$ 严重畸变。** 下面给出严格推导：

设某卷积/线性层的真实浮点权重为 $\mathbf{W}$，按对称线性量化表示为 $\mathbf{W} = s_W \mathbf{W}_q$（其中 $s_W$ 是量化缩放因子，$\mathbf{W}_q$ 是存储的 INT8 整型张量）；输入量化为 $\mathbf{x} = s_x \mathbf{x}_q$，偏置按合并缩放因子量化为 $\mathbf{b} = (s_x s_W) \mathbf{b}_q$。前向计算为：

$$\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b} = s_x s_W \bigl(\mathbf{W}_q \mathbf{x}_q + \mathbf{b}_q\bigr)$$

现在对比**理想浮点空间 SGD** 与 **量化整型空间直接 SGD** 的更新步长：
1. 在理想浮点空间中，单步 SGD 更新为：
   $$\mathbf{W}' = \mathbf{W} - \eta \frac{\partial \mathcal{L}}{\partial \mathbf{W}}$$
   将等式两边同除以 $s_W$，映射到等效的整型权重更新：
   $$\mathbf{W}'_q = \mathbf{W}_q - \eta \cdot \frac{1}{s_W} \frac{\partial \mathcal{L}}{\partial \mathbf{W}}$$
2. 然而，在量化计算图上通过反向传播直接对 $\mathbf{W}_q$ 求导得到的梯度为：
   $$\mathbf{g}_{\mathbf{W}_q} \triangleq \frac{\partial \mathcal{L}}{\partial \mathbf{W}_q} = \frac{\partial \mathcal{L}}{\partial \mathbf{W}} \cdot \frac{\partial \mathbf{W}}{\partial \mathbf{W}_q} = s_W \frac{\partial \mathcal{L}}{\partial \mathbf{W}} \implies \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = s_W^{-1} \mathbf{g}_{\mathbf{W}_q}$$
3. 将其代回上式，立刻得到与理想浮点 SGD **数学完全等价**的整型更新法则——即 **Quantization-Aware Scaling (QAS)**：

$$\tilde{\mathbf{g}}_{\mathbf{W}_q} = s_W^{-2} \cdot \mathbf{g}_{\mathbf{W}_q}, \qquad \mathbf{W}'_q = \mathbf{W}_q - \eta \cdot \tilde{\mathbf{g}}_{\mathbf{W}_q}$$

同理，对偏置项 $\mathbf{b} = (s_x s_W) \mathbf{b}_q$ 求导可得 $\frac{\partial \mathcal{L}}{\partial \mathbf{b}} = (s_x s_W)^{-1} \mathbf{g}_{\mathbf{b}_q}$，其 QAS 校正梯度为：

$$\tilde{\mathbf{g}}_{\mathbf{b}_q} = (s_x s_W)^{-2} \cdot \mathbf{g}_{\mathbf{b}_q}, \qquad \mathbf{b}'_q = \mathbf{b}_q - \eta \cdot \tilde{\mathbf{g}}_{\mathbf{b}_q}$$

<div class="callout" markdown="1">
**为什么 QAS 如此惊艳？**
不同层、不同通道的权重尺度 $s_W$ 往往相差 $10\times$ 以上，平方因子 $s_W^{-2}$ 的差异高达 $100\times$–$10{,}000\times$！未加 QAS 时，权重幅值小的层实际有效学习率严重偏低（几乎冻住），而幅值大的层或偏置项梯度爆炸，彻底破坏收敛。QAS 只需在梯度上乘一个编译期已知的常量 $s_W^{-2}$ / $(s_x s_W)^{-2}$，**零额外参数、零额外内存、无需调参**，即可使纯 INT8 量化训练恢复与 FP32 同等的相对更新比例 $\frac{\|\Delta \mathbf{W}_q\|}{\|\mathbf{W}_q\|} = \frac{\|\Delta \mathbf{W}\|}{\|\mathbf{W}\|}$！
</div>

### 4.3 Sparse Update（稀疏层/通道更新）与 Tiny Training Engine（TTE）

即便解决了量化精度问题，全网反向传播仍需缓存海量前向激活。面对 256 KB 硬红线，单纯微调最后一层分类头（Last-layer Only）虽然省内存，但下游迁移精度远不够看；而全网微调又必然 OOM。**Sparse Update** 找到了完美的帕累托甜蜜点：

1. **核心数学观察——更新 Bias 不需要保存前向激活！**
   对于卷积层 $\mathbf{Y}_l = \mathbf{W}_l * \mathbf{X}_l + \mathbf{b}_l$：
   - 权重梯度 $\frac{\partial \mathcal{L}}{\partial \mathbf{W}_l} = \text{ConvGradW}(\mathbf{X}_l, \frac{\partial \mathcal{L}}{\partial \mathbf{Y}_l})$ **必须保存高维前向激活 $\mathbf{X}_l$**；
   - 偏置梯度 $\frac{\partial \mathcal{L}}{\partial \mathbf{b}_l} = \sum_{h,w} \frac{\partial \mathcal{L}}{\partial \mathbf{Y}_{l, h, w}}$ **只依赖反向传回的输出梯度，完全不需要保存 $\mathbf{X}_l$！**
2. **稀疏层 + 稀疏通道（Sub-tensor）更新**：
   对于某被选中更新权重的卷积层，若仅更新前 $r_l \in \{0, \frac{1}{8}, \frac{1}{4}, \frac{1}{2}, 1\}$ 比例的输入/输出通道，则只需在 SRAM 中缓存被选中那部分通道对应的前向激活子张量（内存按比例 $r_l$ 缩减）。
3. **离线贡献度分析（Contribution Analysis）与预算规划**：
   在部署前（云端离线阶段），逐一测试“单独解冻某层 Bias”或“解冻某层某比例权重通道”带来的下游精度增量 $\Delta \text{Acc}_i$ 与对应的精确 SRAM 增量 $\Delta \text{Mem}_i$，构造近似可加的背包优化问题：
   $$\max_{\{k_b, \, \{r_l\}\}} \sum \Delta \text{Acc}(k_b, r_l) \quad \text{s.t.} \quad \text{PeakSRAM}_{\text{train}}(k_b, \{r_l\}) \le 256\text{ KB}$$
   典型最优稀疏方案通常表现为：**更新最后 $k_b$ 层的全部 Bias（零激活缓存代价），再精选后段空间分辨率小、精度贡献最高的若干层更新部分权重通道（如 $1/4$ 或 $1/2$ 通道）**，完全跳过前段高分辨率激活黑洞！
4. **Tiny Training Engine（TTE）系统配合**：
   - **编译期自动微分与死图剪枝**：静态生成反向传播 C 代码，并将所有无需更新的权重梯度算子彻底剪除；
   - **算子重排（Operator Reordering）**：反向传播一旦算完第 $l$ 层的梯度 $\mathbf{g}_{\mathbf{W}_l}$，**立刻就地执行权重更新并释放该梯度张量的 SRAM 槽位**，而不是像 PyTorch 那样等整个 Backward 结束后才统一 `optimizer.step()`，将梯度缓存从“全网求和”压减为“单层最大”，彻底把训练总内存锁死在 256 KB 以内。

---

## 五、端侧视觉、音频与异常检测的工程落地剖析

### 5.1 视觉唤醒词（VWW）的级联能耗模型

![Lecture 10 Slide 76：视觉唤醒词（VWW）级联激活人脸识别流水线示意图](/assets/images/lec10_s76.png)
*图 5（Slide 76）：VWW 作为常开超低功耗前端触发器，仅在检测到画面中有人时才唤醒重型人脸识别模块。*

从系统功耗角度量化级联架构的价值：设常开 TinyML VWW 模型功耗为 $P_{\text{VWW}}$（如 $5\text{ mW}$），后端高算力人脸识别模型/SoC 功耗为 $P_{\text{Face}}$（如 $1{,}000\text{ mW}$），场景中真正有人的时间占空比为 $p_{\text{person}}$（如家居门铃场景 $p_{\text{person}} = 1\%$），则级联系统的期望平均功耗为：

$$P_{\text{avg}} = P_{\text{VWW}} + p_{\text{person}} \cdot P_{\text{Face}} = 5 + 0.01 \times 1000 = 15\text{ mW}$$

相比让重型模型常开（$1000\text{ mW}$），级联唤醒直接将整机能耗降低 **66.7$\times$**，将电池续航从数小时拉长至数月。这也解释了为何 VWW 的系统 KPI 是在极低误漏报率下死守极低 SRAM（MCUNetV2 仅 **30 KB SRAM @ 90% VWW 准确率**）与低延迟。

### 5.2 微型音频（KWS）与异常检测（Autoencoder）的张量与算力核算

1. **关键词唤醒（Keyword Spotting, KWS，Slides 83–86）**：
   音频前端将长度为 $L$ 的 1D 波形按帧长 $l$、帧移 $s$ 切分为 $T = \frac{L - l}{s} + 1$ 帧，再经 FFT + 梅尔滤波器组 + DCT 转为 $T \times F$ 的二维 MFCC 频谱图。
   - **典型参数核算**：16 kHz 采样率下 1 秒音频（$L = 16{,}000$），取帧长 $30\text{ ms}$（$l = 480$）、帧移 $20\text{ ms}$（$s = 320$），得 $T = (16000 - 480)/320 + 1 = 49$ 帧；每帧提取 $F = 10 \sim 40$ 维 MFCC 系数，送入 CNN 的二维输入张量仅 $49 \times 40 \approx 1.96\text{ KB}$（INT8）。
   - **架构选择**：语音频谱在时间轴（语速快慢）与频率轴（音调高低）上存在局部平移变化与二维局部相关性，CNN（尤其是 DS-CNN 与 MCUNet 搜出的 2D 轻量卷积）在同等乘加数下比全连接 DNN 具有显著更高的识别准确率与更小的权重体积。
2. **时序异常检测（Autoencoder on Cortex-M4，Slides 88–92）**：
   工业风扇异常检测部署在 **Arduino Nano 33 BLE Sense（ARM Cortex-M4 @ 64 MHz, 256 KB SRAM, 1 MB Flash）** 上：
   - 采集加速度计/麦克风振动的频谱或时序窗口 $x \in \mathbb{R}^d$，经对称全连接/1D-CNN 编码器压缩至低维瓶颈 $r \in \mathbb{R}^k$（$k \ll d$）再解码为 $x'$，以均方误差 $e = \frac{1}{d}\|x - x'\|_2^2$ 作为异常打分。
   - 由于**无需异常样本标签（Unsupervised）**且模型仅压缩正常工况的流形分布（**Data-specific**），当轴承磨损或叶片松动引入未知频谱分量时，重构误差迅速突破阈值 $\tau$ 触发实时告警。阈值 $\tau$ 在工程上通常依据正常验证集重构误差分布的均值与标准差（如 $\mu_e + 3\sigma_e$）或 99% 分位数标定。

---

## 六、深度推导与工程自测

{% details 深度推导 1：Patch-by-Patch 推理的峰值 SRAM 与 Halo 重叠率实战计算 %}
**题目**：考虑一个 2 层卷积片段，输入特征图尺寸为 $H_0 = W_0 = 64$，通道数 $C_0 = 16$（INT8，每元素 1 Byte）：
- 第 1 层：`Conv 3×3`, $s_1 = 1$, padding $= 1$, 输出通道 $C_1 = 96$；
- 第 2 层：`Conv 3×3`, $s_2 = 2$, padding $= 1$, 输出通道 $C_2 = 32$。

假设不计 `im2col` 缓冲且未启用 In-place 深度卷积：
1. 计算**常规逐层推理（Per-layer）**的峰值 SRAM 占用。
2. 若对该 2 层片段采用 **$P \times P = 4 \times 4$ 分块推理（Per-patch）**，求总步长 $S_2$、有效感受野 $R_2$、单个输入 Patch 边长 $h_0$、第 1 层中间 Patch 边长 $h_1$，以及**逐块推理的峰值 SRAM 占用**与内存缩减倍数。
3. 估算该 $4 \times 4$ 分块方案在第 0 层输入读取上的**面积重叠开销比（Overlap Ratio）**，并说明为何 MCUNetV2 要限制前段卷积核尺寸。

**完整解答**：
1. **逐层推理峰值 SRAM**：
   - 第 0 层输入：$64 \times 64 \times 16 = 65{,}536\text{ B} = 64\text{ KB}$；
   - 第 1 层输出：$64 \times 64 \times 96 = 393{,}216\text{ B} = 384\text{ KB}$；
   - 第 2 层输出：$32 \times 32 \times 32 = 32{,}768\text{ B} = 32\text{ KB}$。
   - 第 1 层计算时需同时驻留第 0 层输入与第 1 层输出：$64 + 384 = \mathbf{448\text{ KB}}$；
   - 第 2 层计算时需同时驻留第 1 层输出与第 2 层输出：$384 + 32 = 416\text{ KB}$。
   - 故逐层推理峰值 SRAM 为 **$448\text{ KB}$**（超过 256 KB 与 320 KB MCU 限制！）。

2. **分块推理（$4 \times 4$）参数与峰值 SRAM**：
   - 递推总步长与感受野：
     - $S_1 = 1 \times 1 = 1$，$R_1 = 1 + (3 - 1) \times 1 = 3$；
     - $S_2 = S_1 \cdot s_2 = 1 \times 2 = 2$，$R_2 = R_1 + (3 - 1) S_1 = 3 + 2 \times 1 = \mathbf{5}$。
   - 阶段末输出整图尺寸 $H_2 = 32$，划分为 $4 \times 4$ 块，每输出块边长 $h_2 = 32 / 4 = 8$。
   - 反推第 1 层中间 Patch 边长（从第 1 层到第 2 层为单层 `3×3, s=2`，局部步长 $2$、局部感受野 $3$）：
     $$h_1 = (h_2 - 1) \times 2 + 3 = 7 \times 2 + 3 = \mathbf{17}$$
   - 反推第 0 层输入 Patch 边长：
     $$h_0 = (h_2 - 1) S_2 + R_2 = 7 \times 2 + 5 = \mathbf{19}$$
   - 计算逐块流转时的激活大小：
     - 常驻整幅最终输出（第 2 层）：$32 \times 32 \times 32 = 32\text{ KB}$；
     - 单块第 0 层输入：$19 \times 19 \times 16 = 5{,}776\text{ B} \approx 5.64\text{ KB}$；
     - 单块第 1 层中间：$17 \times 17 \times 96 = 27{,}744\text{ B} \approx 27.09\text{ KB}$；
     - 单块第 2 层输出直接写入常驻最终输出的对应象限（无需额外副本）。
   - 逐块推理总峰值 SRAM（发生在计算第 1 层时，常驻最终输出 + 单块输入 + 单块中间）：
     $$\text{SRAM}_{\text{per-patch}} = 32 + 5.64 + 27.09 = \mathbf{64.73\text{ KB}}$$
   - 相比逐层推理的 $448\text{ KB}$，峰值内存骤降 **$448 / 64.73 \approx 6.92\times$**，轻松落入 256 KB 甚至 128 KB 超微型 MCU！

3. **输入层面积重叠开销比**：
   若忽略最外圈零填充裁剪（最坏上界）：
   $$\frac{4^2 \times 19^2}{64^2} - 1 = \frac{16 \times 361}{4096} - 1 = \frac{5776}{4096} - 1 \approx \mathbf{+41.0\%}$$
   （若精确扣除边界 4 条外缘不重叠的 1–2 像素光晕，平均每个切缝重叠 $R_2 - S_2 = 3$ 像素，实际总读取边长和为 $64 + 3 \times 3 = 73$，面积比 $(73/64)^2 - 1 \approx \mathbf{+30.1\%}$。）
   可见重叠宽度正比于 $(R_L - S_L)$；如果前段换用 $5\times 5$ 卷积核，$R_2$ 会从 $5$ 暴增至 $9$，重算开销立刻翻倍以上。这正是 MCUNetV2 在前段坚持采用小卷积核并执行感受野重分布的数学原因。
{% enddetails %}

{% details 深度推导 2：TinyNAS 搜索空间缩放律与硬件约束权衡 %}
**题目**：现有一款现有 MCU-A（256 KB SRAM / 1 MB Flash），通过 TinyNAS 阶段一找到了最优搜索空间 $(W^* = 0.5, \, R^* = 144)$。现在硬件团队升级为两款新芯片：
- **MCU-B**：256 KB SRAM / **2 MB Flash**（Flash 翻倍，SRAM 不变）；
- **MCU-C**：**512 KB SRAM** / 1 MB Flash（SRAM 翻倍，Flash 不变）。

请依据 $\text{Flash} \propto W^2$、$\text{SRAM} \propto W R^2$ 与 $\text{FLOPs} \propto W^2 R^2$ 的标度律，定量推算 MCU-B 与 MCU-C 各自理论上的最优缩放方向 $(W', R')$，并比较两款芯片升级后可容纳的模型容量（FLOPs）提升倍数！

**完整解答**：
1. **MCU-B（Flash $\times 2$，SRAM $\times 1$）**：
   - Flash 翻倍允许宽度乘子最大扩大至：
     $$W'_B = \sqrt{2} \cdot W^* \approx 1.414 \times 0.5 \approx \mathbf{0.71}$$
   - 为维持 SRAM $= W R^2$ 不变，分辨率必须同步缩小：
     $$R'_B = \frac{R^*}{\sqrt[4]{2}} \approx \frac{144}{1.189} \approx \mathbf{121}$$
   - 此时模型计算容量变为：
     $$\frac{\text{FLOPs}_B}{\text{FLOPs}_A} = \left(\frac{W'_B}{W^*}\right)^2 \left(\frac{R'_B}{R^*}\right)^2 = 2 \times \frac{1}{\sqrt{2}} = \mathbf{\sqrt{2} \approx 1.41\times}$$

2. **MCU-C（SRAM $\times 2$，Flash $\times 1$）**：
   - Flash 未变，宽度上限锁定为 $W'_C = W^* = \mathbf{0.5}$；
   - SRAM 翻倍全部用于放大输入分辨率：
     $$R'_C = \sqrt{2} \cdot R^* \approx 1.414 \times 144 \approx \mathbf{204}$$
   - 此时模型计算容量变为：
     $$\frac{\text{FLOPs}_C}{\text{FLOPs}_A} = 1^2 \times (\sqrt{2})^2 = \mathbf{2.0\times}$$

**工程结论**：同等翻倍幅度下，**扩大 SRAM（2.0$\times$ FLOPs 增益）比单纯扩大 Flash（1.41$\times$ FLOPs 增益）带来更高的有效模型容量红利**，且趋势与 Slide 47 实测完全吻合（Flash 增 $\to$ 宽通道、小分辨率；SRAM 增 $\to$ 大分辨率）。
{% enddetails %}

{% details 自测思考题 3：纯 INT8 端侧微调为何不能直接照搬标准 SGD？QAS 与 Sparse Update 分别解决什么问题？ %}
**问题**：某工程师试图在 STM32F746（320 KB SRAM）上用 PyTorch 导出的 INT8 MobileNetV2 做本地人脸适应微调。他遇到了两个报错/故障：
- **现象 A**：尝试反向传播更新全网权重，编译阶段内存规划器直接报 `SRAM Exceeded (4.8 MB > 320 KB)`；
- **现象 B**：将微调范围收缩到最后几个卷积层后不再 OOM，但直接用固定学习率 $\eta = 0.01$ 更新 INT8 整型权重与偏置时，训练 Loss 剧烈震荡且验证准确率不升反降。

请从数学和系统原理上诊断现象 A 与现象 B，并给出完整的端侧训练工程改造方案。

**参考解答**：
1. **诊断与解决现象 A（SRAM 溢出）**：
   - **根因**：更新所有卷积层权重 $\mathbf{W}_l$ 必须全程缓存前向输入激活 $\mathbf{X}_l$（特别是前段高分辨率特征图），加上梯度张量并存，导致训练内存暴涨至 4.8 MB。
   - **改造方案**：采用 **Sparse Update + TTE 编译期算子重排**。
     - 离线执行贡献度分析，仅在后段低分辨率层精选贡献最大的部分权重通道（如 $1/4$ 或 $1/2$ 通道）进行更新，对中前段若干层仅更新 **Bias**（偏置梯度不依赖前向激活 $\mathbf{X}_l$，零激活缓存开销）；
     - 启用 TTE 静态反向图剪枝（剔除冻结分支的梯度计算）与算子重排（算完某层梯度立即就地更新权重并回收梯度 SRAM）。

2. **诊断与解决现象 B（纯 INT8 微调震荡发散）**：
   - **根因**：在无 BN 的纯 INT8 量化图中，真实权重 $\mathbf{W} = s_W \mathbf{W}_q$、偏置 $\mathbf{b} = (s_x s_W) \mathbf{b}_q$。直接对整型变量求导得到的梯度 $\mathbf{g}_{\mathbf{W}_q} = s_W \frac{\partial \mathcal{L}}{\partial \mathbf{W}}$，与映射到整型空间的等效浮点梯度 $\frac{1}{s_W}\frac{\partial \mathcal{L}}{\partial \mathbf{W}}$ 相差了 $s_W^2$ 倍；由于权重与偏置（以及不同通道/层）的缩放因子 $s_W$ 和 $s_x s_W$ 差异悬殊，直接施加同一学习率 $\eta$ 会使偏置与部分层严重梯度爆炸、另一些层几乎无法更新。
   - **改造方案**：引入 **Quantization-Aware Scaling（QAS）**，在编译期为每一层/每通道的权重梯度乘以常量 $s_W^{-2}$，为偏置梯度乘以常量 $(s_x s_W)^{-2}$，无需任何额外浮点状态或内存即可恢复与 FP32 一致的梯度-权重更新比例。
{% enddetails %}
