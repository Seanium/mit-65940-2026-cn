本讲聚焦边缘设备与微控制器（MCU）上的神经网络高效部署，系统涵盖边缘 AI 的硬件资源约束、面向 CPU/GPU 的底层并行计算技术（循环优化、SIMD 向量化、多线程与 CUDA / Tensor Core 编程），以及 TinyEngine 推理引擎的核心算子与内存优化方法（Im2col 卷积、原地深度卷积、数据排布选择与 Winograd 卷积）。

---

## 课程导览与讲义大纲

### Slide 01 · 课程封面：TinyEngine 与并行处理

![Slide 01：TinyEngine 与并行处理封面](/assets/slides/lec11/slide-01.jpg)

- **课程名称**：MIT 6.5940：TinyML 与高效深度学习计算（TinyML and Efficient Deep Learning Computing），课程主页 `https://efficientml.ai`。
- **本讲标题**：EfficientML.ai 第 11 讲 —— **TinyEngine 与并行处理**（TinyEngine and Parallel Processing）。
- **主讲人**：**韩松**（Song Han），MIT 副教授（Associate Professor, MIT）、NVIDIA 杰出科学家（Distinguished Scientist, NVIDIA），Twitter / X 账号 `@SongHan_MIT`。
- **封面插图说明**：左上角为 MIT HAN Lab 标识；右侧为由 SANA 生成的青蓝色数据中心机柜长廊视觉图，呼应本讲从底层并行计算架构到端侧推理引擎的主题。

### Slide 02 · 本讲计划：在边缘设备上部署神经网络

![Slide 02：本讲学习计划](/assets/slides/lec11/slide-02.jpg)

本讲核心目标为**在边缘设备上部署神经网络**（Deploy Neural Networks on Edge Devices），分为三大板块：

1. **边缘 AI 及其重要性**（Edge AI and why they are essential）：
   - 微控制器（Microcontroller, MCU）的关键特征与硬件组成；
   - 为何在微控制器上部署神经网络极具挑战。
2. **并行计算技术**（Parallel computing techniques）：
   - 循环优化（Loop optimization）、多线程（Multithreading）、SIMD 编程（SIMD programming）与 CUDA 编程（CUDA programming）。
3. **推理阶段优化**（Inference optimizations）：
   - Im2col 卷积（Im2col convolution）、原地深度卷积（In-place depth-wise convolution）、内存数据排布（Memory layout）与 Winograd 卷积（Winograd convolution）。

---

## 一、边缘 AI 导论与微控制器资源约束

### Slide 03 · 第一部分：边缘 AI 导论

![Slide 03：第一部分 边缘 AI 导论](/assets/slides/lec11/slide-03.jpg)

章节过渡页：**边缘 AI 导论**（Introduction to Edge AI），引出边缘设备的普及现状、计算与存储资源鸿沟以及现代存储层次结构。

### Slide 04 · 无处不在的边缘设备

![Slide 04：无处不在的边缘设备与典型场景](/assets/slides/lec11/slide-04.jpg)

- **核心观点**：边缘设备无处不在，支撑着日常生活中的广泛应用场景，典型设备包括：
  - 智能手机（Smartphones）
  - 汽车电子（Vehicles）
  - 机器人（Robots）
  - 办公设备（Office machines）
  - 医疗器械（Medical devices）
  - 移动无线电收发器（Mobile radio transceivers）
  - 自动售货机（Vending machines）
  - 家用电器（Home appliances）
- **配图展示**：
  - 上半部分右侧展示智能音箱（Amazon Alexa）、搭载心率波形显示屏幕的嵌入式微控制器开发板，以及用于汽车安全气囊与车身控制的英飞凌（Infineon）车规级微控制器芯片（XC2387 / XC2365）。
  - 下半部分列出四大典型行业落地场景：**智慧零售**（Smart Retail）、**个性化医疗**（Personalized Healthcare）、**精准农业**（Precision Agriculture）与**智能家居**（Smart Home）。
- **参考来源**：Microcontroller、Infineon’s microcontroller、Amazon Alexa、Caliber Interconnect。

### Slide 05 · 核心挑战：边缘设备的极端资源受限

![Slide 05：云端 AI、移动端 AI 与微型 AI 硬件资源对比](/assets/slides/lec11/slide-05.jpg)

从云端 AI（Cloud AI）经由移动端 AI（Mobile AI）演进至微控制器级微型 AI（Tiny AI），设备的内存容量、外存空间与峰值算力均呈现跨越多个数量级的急剧收窄：

| 指标 | 云端 AI：NVIDIA H100 | 移动端 AI（桌面/笔电）：Apple M2 Ultra | 移动端 AI（手机）：Qualcomm S8Gen2 | 微型 AI（微控制器）：STM32F746NG |
| :--- | :--- | :--- | :--- | :--- |
| **内存**（Memory） | 80 GB | 64–192 GB | 8–24 GB | **320 KB** |
| **存储**（Storage） | ~TB / PB | ~GB / TB | ~GB | **1 MB** |
| **算力**（Computing power） | 1,979 TOPS | 31.6 TOPS | 36 TOPS | **462 MOPS** |

- **图示说明**：顶部箭头依次从数据中心 GPU 服务器节点（NVIDIA H100）指向笔记本/平板电脑（Apple M2 Ultra）和智能手机（Qualcomm Snapdragon 8 Gen 2），最终指向指甲盖大小的微控制器芯片（STM32F746NG）。
- **参考标注**：NVIDIA H100 `[1]`、Apple M2 Ultra `[2]`、S8Gen2 `[3]`、STM32F746NG `[4]`。

### Slide 06 · 计算资源逐项对比：STM32F746 MCU vs. Apple MacBook Pro

![Slide 06：STM32F746 MCU 与 Apple MacBook Pro M1 Ultra 参数对比](/assets/slides/lec11/slide-06.jpg)

将基于 Arm Cortex-M7 内核的 **STM32F746 微控制器** 与搭载 **M1 Ultra 的 Apple MacBook Pro** 的完整微架构与存储规格逐项对比如下：

| 硬件参数 | STM32F746 MCU | Apple MacBook Pro（M1 Ultra） | 差距倍数（Difference Ratio） |
| :--- | :--- | :--- | :--- |
| CPU 核心数（# CPU Core） | 1 | 20 | 20× |
| 最大 CPU 主频（Max. CPU Clock Rate） | 216 MHz | 3,200 MHz | 15× |
| GPU 核心数（# GPU Cores） | N/A | 64 | — |
| 神经网络引擎核心数（# Neural Engine Cores） | N/A | 32 | — |
| L1 缓存容量（L1 Cache Size） | 8 KB | 320 KB | 40× |
| L2 缓存容量（L2 Cache Size） | N/A | 48 MB | — |
| L3 缓存容量（L3 Cache Size） | N/A | 96 MB | — |
| 内存容量（Memory Capacity） | **320 KB** | **64 GB** | **210,000×** |
| 存储容量（Storage Capacity） | **1 MB** | **8 TB** | **8,400,000×** |
| 操作系统（Operating System） | N/A（无操作系统/裸机） | macOS | — |

- **核心洞察**：MCU 的计算核心数量、主频与缓存差距在几十倍量级，但**内存与存储容量的差距达到 21 万倍至 840 万倍**，且缺乏独立 GPU、NPU 与操作系统虚拟内存管理，这正是微控制器上部署神经网络的首要瓶颈。
- **参考来源**：STM32 F4 microcontroller、Apple M1、Apple MacBook Pro。

### Slide 07 · 存储层次结构

![Slide 07：现代计算平台存储层次金字塔](/assets/slides/lec11/slide-07.jpg)

以笔记本电脑和个人计算机（Laptops, Personal Computers）为例，现代计算机体系结构采用金字塔形的**存储层次结构**（Memory Hierarchy），自顶向下呈现“**容量更大、速度更慢、单位成本更低**（Larger, Slower, Cheaper）”的规律：

| 存储层级（自顶向下） | 典型容量（Size） | 访问延迟（Latency） | 相对延迟倍数 |
| :--- | :--- | :--- | :--- |
| **CPU** | — | — | — |
| **寄存器**（Registers） | 极小 | 最低（周期级） | — |
| **L1 缓存**（L1 Cache） | 320 KB | 0.5 ns | 1× |
| **L2 缓存**（L2 Cache） | 48 MB | 7 ns | 14× L1 |
| **主存**（Memory, DRAM） | 64 GB | 100 ns | 14× L2，200× L1 |
| **外存**（Storage, SSD or HDD） | 8 TB | 1 ms | 10× DRAM，140× L2，2000× L1 |

- **图示解读**：金字塔顶端为 CPU 与寄存器，向下依次为 L1 Cache、L2 Cache、中间省略号（如 L3 Cache）、主存 DRAM 与底部的 SSD/HDD 外存。左侧向下箭头标注“Larger, Slower, Cheaper”。由于底层访存延迟比顶层高出数个数量级，减少数据搬运、提升缓存命中率是所有底层性能优化的出发点。
- **数据注记**：原幻灯片在 Storage 一行标注访问延迟为 `1ms`，其右侧相对倍数标注为 `10x DRAM, 140x L2, 2000x L1`（按 100 ns 的 10 倍对应 $1\,\mu\text{s}$ 级高速存储/缓存访问，传统 SSD/HDD 随机访问处于亚毫秒至毫秒级）。
- **参考来源**：*Latency Numbers Every Programmer Should Know*。

---

## 二、并行计算技术：循环优化

### Slide 08 · 第二部分：并行计算技术

![Slide 08：第二部分 并行计算技术](/assets/slides/lec11/slide-08.jpg)

章节过渡页：**第二部分：并行计算技术**（Section 2: Parallel Computing Techniques），正式进入面向 CPU 与 GPU 的底层计算加速方法论。

### Slide 09 · 并行计算技术总览：聚焦循环重排

![Slide 09：并行计算技术路线图——循环重排](/assets/slides/lec11/slide-09.jpg)

本页给出并行计算技术的完整清单，并加粗高亮当前进入的第一个子主题 —— **循环重排**：

- **循环优化**（Loop optimization）：优化数据局部性并降低分支控制开销：
  - **循环重排**（Loop reordering，**本节焦点**）：通过调整循环嵌套的迭代顺序优化数据局部性。
  - 循环分块（Loop tiling）：通过划分循环迭代空间减少访存次数。
  - 循环展开（Loop unrolling）：以增大二进制代码体积为代价降低分支控制开销。
- **SIMD 编程**（Single Instruction, Multiple Data）：用单条指令同时对多个数据点执行相同运算。
- **多线程**（Multithreading）：在单个进程内并发执行多个线程。
- **CUDA 编程**（CUDA programming）：利用 GPU 加速并行计算。
- **参考来源**：*Parallel computing tutorial*。

### Slide 10 · 循环重排：提升数据局部性

![Slide 10：循环重排原理与朴素矩阵乘法访存模式](/assets/slides/lec11/slide-10.jpg)

- **优化缓存的数据局部性**（Improve data locality of caches）：
  - 数据搬运（即缓存缺失，cache miss）的代价远高于算术计算本身；
  - 处理器每次以一整块连续内存为单位抓取数据进入缓存，即**缓存行**（cache line）。
- **通过循环重排降低缓存缺失**（Reduce cache miss by loop reordering）：
  - 改变循环迭代变量的嵌套顺序；
  - 例如将 `(i, j, k)` 重排为 `(i, k, j)`。
- **朴素矩阵乘法代码与图示分析**：

```python
for i in range(0, N):
    for j in range(0, N):
        for k in range(0, N):
            C[i][j] += A[i][k] * B[k][j]
```

- **访存轨迹对比**（假设矩阵按**行主序** row-major order 存储）：
  - 矩阵 $A$：内层 `k` 递增时，访问顺序沿行连续推进（$a_{00} \to a_{01} \to a_{02} \to \dots$），红色锯齿箭头呈水平扫描，具有**良好的数据局部性**（Good data locality）。
  - 矩阵 $B$：内层 `k` 递增时，访问顺序沿列跳跃前进（$b_{00} \to b_{10} \to b_{20} \to \dots$），红色锯齿箭头呈垂直扫描，相邻访问在内存中跨步高达一整行，导致**极差的数据局部性**（Poor data locality!）与频繁的缓存行浪费。
- **参考文献**：*MCUNet: Tiny Deep Learning on IoT Devices* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*Loop reordering example code*。

### Slide 11 · 循环重排：从 (i, j, k) 到 (i, k, j)

![Slide 11：将循环顺序从 (i, j, k) 重排为 (i, k, j) 的局部性对比](/assets/slides/lec11/slide-11.jpg)

本页左右对照展示将循环顺序从 `(i, j, k)` 重排为 `(i, k, j)` 后的访存行为变化（假设矩阵按行主序存储）：

- **重排前**（左图，顺序 `i, j, k`）：

```python
for i in range(0, N):
    for j in range(0, N):
        for k in range(0, N):
            C[i][j] += A[i][k] * B[k][j]
```

  矩阵 $A$ 沿行访问（良好局部性），矩阵 $B$ 沿列跳跃访问（极差局部性）。

- **重排后**（右图，顺序 `i, k, j`）：

```python
for i in range(0, N):
    for k in range(0, N):
        for j in range(0, N):
            C[i][j] += A[i][k] * B[k][j]
```

  将 `k` 提到中间层、`j` 置于最内层后：内层 `j` 遍历过程中，`A[i][k]` 保持标量固定不变，而矩阵 $B$ 的 `B[k][j]` 与输出矩阵 $C$ 的 `C[i][j]` 均沿行连续扫描（$b_{00} \to b_{01} \to b_{02} \to \dots$），红色箭头在 $A$ 与 $B$ 上全部呈现水平顺序访问，实现**双端良好的数据局部性**（Good data locality）。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*Loop reordering example code*。

### Slide 12 · 循环重排：矩阵乘法代码与实测加速

![Slide 12：循环重排 C++ 代码实现与 12 倍实测加速](/assets/slides/lec11/slide-12.jpg)

本页在 **Intel Xeon 4114** CPU 上对比了朴素实现与循环重排实现的 C++ 代码及端到端运行耗时：

- **未使用循环重排**（`naive_mat_mul`）：

```cpp
void MatmulOperator::naive_mat_mul(const struct matmul_params *params)
{
    int i, j, k;
    // ... Get A[][], B[][], C[][] from params
    for (i = 0; i < C->row; i++)
        for (j = 0; j < C->column; j++) {
            float acc = 0;
            for (k = 0; k < A->column; k++)
                acc += A[i][k] * B[k][j];
            C[i][j] = acc;
        }
}
```

- **使用循环重排**（`mat_mul_reordering`）：

```cpp
void MatmulOperator::mat_mul_reordering(const struct matmul_params *params)
{
    int i, j, k;
    // ... Get A[][], B[][], C[][] from params
    for (i = 0; i < C->row; i++) {
        for (k = 0; k < A->column; k++) {
            float Aik = A[i][k];
            for (j = 0; j < C->column; j++)
                C[i][j] += Aik * B[k][j];
        }
    }
}
```

- **实测结果**（Intel Xeon 4114 终端输出）：
  - 未使用循环重排：`naive_mat_mul: 24296 ms`
  - 使用循环重排：`mat_mul_reordering: 1979 ms`
  - **加速效果**：仅通过交换两行循环顺序并将 `A[i][k]` 暂存至局部变量，即获得 **12× 加速**。
- **参考来源**：*Loop reordering example code*。

### Slide 13 · 并行计算技术总览：聚焦循环分块

![Slide 13：并行计算技术路线图——循环分块](/assets/slides/lec11/slide-13.jpg)

副标题为“**提升计算速度并降低内存占用**（To enhance computing speed and reduce memory usage）”，本页高亮第二个子主题 —— **循环分块**：

- **循环优化**（Loop optimization）：优化局部性并降低分支开销：
  - 循环重排（Loop reordering）：通过调整循环顺序优化数据局部性。
  - **循环分块**（Loop tiling，**本节焦点**）：通过划分循环迭代空间减少访存次数。
  - 循环展开（Loop unrolling）：以增大二进制体积为代价减少分支开销。
- **SIMD 编程**：单条指令同时处理多个数据点。
- **多线程**：单进程内并发执行多个线程。
- **CUDA 编程**：利用 GPU 加速计算。
- **参考来源**：*Parallel computing tutorial*。

### Slide 14 · 循环分块：当数据规模远超缓存容量

![Slide 14：循环分块的动机——大矩阵引发的缓存逐出](/assets/slides/lec11/slide-14.jpg)

- **当数据规模远大于缓存容量时会发生什么**（What if data is much larger than cache size?）：
  - 缓存中的数据在被下一次复用之前就被新载入的数据逐出（evicted），导致缓存缺失率上升（cache miss $\uparrow$）。
  - 例如在已重排的 `(i, k, j)` 循环中，当矩阵 $B$ 的尺寸远大于缓存容量时，单轮 `i` 循环遍历完整个 $B$（共访问 $N^2$ 个元素）后，最早进入缓存的 $B$ 的行已被替换掉，下一轮 `i+1` 必须重新从主存加载。
- **循环分块如何降低缓存缺失**（How loop tiling reduces cache miss?）：
  - 切分循环迭代空间（Partition loop iteration space）；
  - 使当前内层循环访问的数据工作集能够完整装入缓存容量；
  - 确保数据在被充分复用前始终驻留在缓存中。
- **图示说明**：右侧展示 `(i, k, j)` 代码以及 $N \times N$ 的矩阵 $B$，标注此时单轮复用周期内矩阵 $B$ 的访问元素总量为 $N^2$。

```python
for i in range(0, N):
    for k in range(0, N):
        for j in range(0, N):
            C[i][j] += A[i][k] * B[k][j]
```

- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*Loop tiling example code*。

### Slide 15 · 循环分块步骤 1：对 j 维度分块

![Slide 15：循环分块步骤 1——对 j 循环分块](/assets/slides/lec11/slide-15.jpg)

本页演示循环分块的第一步：**对 `j` 循环进行分块**（Tile the loop of `j`）：

- **分块前**（左图）：

```python
for i in range(0, N):
    for k in range(0, N):
        for j in range(0, N):
            C[i][j] += A[i][k] * B[k][j]
```

  虚线框覆盖整个 $N \times N$ 矩阵 $B$，访问元素数量为 $N^2$。

- **对 `j` 维度按步长 $T_j = \text{TILE\_SIZE}$ 分块后**（右图）：

```python
Tj = TILE_SIZE
for j_t in range(0, N, Tj):
    for i in range(0, N):
        for k in range(0, N):
            for j in range(j_t, j_t + Tj):
                C[i][j] += A[i][k] * B[k][j]
```

  虚线框缩小为矩阵 $B$ 的一条纵带（高 $N$、宽 $\text{TILE\_SIZE}$），在固定 `j_t` 的复用区间内，矩阵 $B$ 被访问的元素量从 $N^2$ 降至 $N \times \text{TILE\_SIZE}$。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*Loop tiling example code*。

### Slide 16 · 循环分块步骤 2：对 k 维度分块

![Slide 16：循环分块步骤 2——对 k 循环分块](/assets/slides/lec11/slide-16.jpg)

在 `j` 分块的基础上继续执行第二步：**对 `k` 循环进行分块**（Tile the loop of `k`）：

- **变化前**（左图）：仅对 `j` 分块，此时矩阵 $B$ 的工作集为 $N \times \text{TILE\_SIZE}$，而矩阵 $A$ 的工作集仍为全部 $N^2$。
- **对 `k` 维度按步长 $T_k = \text{TILE\_SIZE}$ 分块后**（右图）：

```python
Tj = Tk = TILE_SIZE
for k_t in range(0, N, Tk):
    for j_t in range(0, N, Tj):
        for i in range(0, N):
            for k in range(k_t, k_t + Tk):
                for j in range(j_t, j_t + Tj):
                    C[i][j] += A[i][k] * B[k][j]
```

- **工作集缩减效果**（底部矩阵红框对比）：
  - 矩阵 $B$ 访问元素量：$N \times \text{TILE\_SIZE} \to \text{TILE\_SIZE}^2$（从整条纵带收缩为一个 $\text{TILE\_SIZE} \times \text{TILE\_SIZE}$ 的方块）；
  - 矩阵 $A$ 访问元素量：$N^2 \to N \times \text{TILE\_SIZE}$（收缩为高 $N$、宽 $\text{TILE\_SIZE}$ 的纵带）。
- **参考来源**：*Loop tiling example code*。

### Slide 17 · 循环分块步骤 3：对 i 维度分块

![Slide 17：循环分块步骤 3——对 i 循环分块](/assets/slides/lec11/slide-17.jpg)

继续执行第三步：**对 `i` 循环进行分块**（Tile the loop of `i`），使三维循环全部完成分块：

- **对 `i` 维度按步长 $T_i = \text{TILE\_SIZE}$ 分块后**（右图）：

```python
Tj = Tk = Ti = TILE_SIZE
for i_t in range(0, N, Ti):
    for k_t in range(0, N, Tk):
        for j_t in range(0, N, Tj):
            for i in range(i_t, i_t + Ti):
                for k in range(k_t, k_t + Tk):
                    for j in range(j_t, j_t + Tj):
                        C[i][j] += A[i][k] * B[k][j]
```

- **工作集缩减效果**（底部矩阵红框对比）：
  - 矩阵 $A$ 访问元素量由 $N \times \text{TILE\_SIZE} \to \text{TILE\_SIZE}^2$，同样收缩为一个 $\text{TILE\_SIZE} \times \text{TILE\_SIZE}$ 的子块。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*Loop tiling example code*。

### Slide 18 · 循环分块总结：三矩阵工作集同步收缩

![Slide 18：三维循环分块前后工作集对比总结](/assets/slides/lec11/slide-18.jpg)

本页对比了未分块的三重循环与完整三维分块的六重循环：

- **原始循环**（左）：`i -> k -> j` 三重嵌套；
- **三维分块循环**（右）：外层块循环 `i_t -> k_t -> j_t`，内层元素循环 `i -> k -> j`，块大小 $T_i = T_k = T_j = \text{TILE\_SIZE}$。
- **活跃访问元素量对比**：
  - 矩阵 $A$ 访问元素：$N^2 \to \text{TILE\_SIZE}^2$
  - 矩阵 $B$ 访问元素：$N^2 \to \text{TILE\_SIZE}^2$
  - 矩阵 $C$ 访问元素：$N^2 \to \text{TILE\_SIZE}^2$
- **核心结论**：
  - 分块尺寸（tile size）可根据目标处理器的缓存容量精确设定；
  - 将活跃数据装入缓存 $\to$ 在缓存内反复复用 $\to$ 大幅降低缓存缺失率（cache miss $\downarrow$）。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*Loop tiling example code*。

### Slide 19 · 多级循环分块：匹配多级缓存层次

![Slide 19：面向 L1 与 L2 多级缓存的多级循环分块](/assets/slides/lec11/slide-19.jpg)

当矩阵尺寸 $N$ 非常大时，单级分块仍会在外层块切换时引发二级缓存（L2 Cache）缺失，因此需要**多级分块**（Multilevel tiling）来同时匹配多级缓存：

- **左图（单级分块的问题）**：
  - 最内三层循环（红框）访问矩阵 $B$ 的工作集为 $\text{TILE\_SIZE}^2$（适配 L1 Cache）；
  - 但往外一层遍历完整个 `j_t` 循环（蓝框）时，访问的矩阵 $B$ 元素量为 $N \times \text{TILE\_SIZE}$ —— 一旦 $N$ 很大，就会超出 L2 Cache 容量引发缓存缺失！
- **右图（面向多级缓存的二级分块）**：引入二级分块步长 $T_{2j} = \text{TILE2\_SIZE}$，在外层新增 `j_t2` 循环，内层将 `j_t` 限定在 `[j_t2, j_t2 + T2j)` 范围内：

```python
T2j = TILE2_SIZE
Tj = Tk = Ti = TILE_SIZE
for j_t2 in range(0, N, T2j):
    for i_t in range(0, N, Ti):
        for k_t in range(0, N, Tk):
            for j_t1 in range(j_t2, j_t2 + T2j, Tj):
                for i in range(i_t, i_t + Ti):
                    for k in range(k_t, k_t + Tk):
                        for j in range(j_t, j_t + Tj):
                            C[i][j] += A[i][k] * b[k][j]
```

  （注：原幻灯片代码最内层保留了 `j_t` 与小写 `b[k][j]` 的笔误写法，逻辑上对应内层块起点 `j_t1` 与矩阵 `B[k][j]`。）
- **多级缓存映射**：
  - 矩阵 $B$ 内层工作集：$\text{TILE\_SIZE}^2 \to$ **L1 Cache**；
  - 矩阵 $B$ 中层工作集：$\text{TILE2\_SIZE} \times \text{TILE\_SIZE} \to$ **L2 Cache**。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*Loop tiling example code*。

### Slide 20 · 循环分块：矩阵乘法代码与 19 倍实测加速

![Slide 20：循环分块 C++ 代码实现与 19 倍实测加速](/assets/slides/lec11/slide-20.jpg)

本页给出分块大小 `BLK_SIZE = 32` 的矩阵乘法 C++ 实现及在 **Intel Xeon 4114** 上的实测性能：

```cpp
#define BLK_SIZE 32
void MatmulOperator::mat_mul_tiling(const struct matmul_params *params)
{
    int i, j, k;
    // ... Get A[][], B[][], C[][] from params
    for (ti = 0; ti < C->row; ti += BLK_SIZE) { // ... Tile i by BLK_SIZE
        for (tk = 0; tk < A->column; tk += BLK_SIZE) {
            for (tj = 0; tj < C->column; tj += BLK_SIZE) {
                for (i = ti; i < ti + BLK_SIZE; i++) {
                    for (k = tk; k < tk + BLK_SIZE; k++) {
                        Aik = data_A[i * A->column + k];
                        for (j = tj; j < tj + BLK_SIZE; j++) {
                            data_C[i * C->column + j] += Aik * data_B[k * B->column + j];
                        }
                    }
                }
            }
        }
    }
}
```

- **实测结果**（Intel Xeon 4114 终端输出）：
  - 朴素实现：`naive_mat_mul: 24296 ms`
  - 循环分块实现：`mat_mul_tiling: 1269 ms`
  - **加速效果**：达到 **19× 加速**（在循环重排 12× 的基础上进一步提速）。
- **参考来源**：*Loop tiling example code*。

### Slide 21 · 并行计算技术总览：聚焦循环展开

![Slide 21：并行计算技术路线图——循环展开](/assets/slides/lec11/slide-21.jpg)

本页高亮循环优化的第三个子主题 —— **循环展开**：

- **循环优化**（Loop optimization）：优化局部性并降低分支开销：
  - 循环重排（Loop reordering）：通过调整循环顺序优化数据局部性。
  - 循环分块（Loop tiling）：通过划分循环迭代空间减少访存次数。
  - **循环展开**（Loop unrolling，**本节焦点**）：以增大二进制代码体积为代价降低分支控制开销。
- **SIMD 编程**：单条指令同时处理多个数据点。
- **多线程**：单进程内并发执行多个线程。
- **CUDA 编程**：利用 GPU 加速计算。
- **参考来源**：*Parallel computing tutorial*。

### Slide 22 · 循环展开：降低循环控制与分支开销

![Slide 22：循环展开原理——减少循环控制开销](/assets/slides/lec11/slide-22.jpg)

- **循环控制的固有开销**（Overheads of loop control）：
  - 指针与索引的算术递增运算（如 `i`、`j`、`k` 的自增与地址偏移计算）；
  - 循环终止条件检测（如 `k < N` 比较指令）；
  - 分支预测开销（Branch prediction）。
- **通过循环展开削减开销**（Reducing the overheads by loop unrolling）：
  - 在单个迭代中将循环体复制执行多次（Replicate the loop body a number of times）；
  - 本质上是**二进制代码体积增大**与**循环控制开销降低**之间的权衡（Tradeoff between binary size and reduced overheads）。
- **基础示例**：右侧给出朴素矩阵乘法三重循环作为展开基线：

```python
for i in range(0, N):
    for j in range(0, N):
        for k in range(0, N):
            C[i][j] += A[i][k] * B[k][j]
```

- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*Loop unrolling example code*。

### Slide 23 · 循环展开示例：4 倍展开的定量权衡

![Slide 23：对内层 k 循环按 4 倍展开的定量对比](/assets/slides/lec11/slide-23.jpg)

本页对比了未展开循环与将内层 `k` 循环**展开 4 倍**（unroll by 4，步长由 1 变为 4）后的变化：

- **展开前**（左）：

```python
for i in range(0, N):
    for j in range(0, N):
        for k in range(0, N):
            C[i][j] += A[i][k] * B[k][j]
```

- **展开 4 倍后**（右）：

```python
for i in range(0, N):
    for j in range(0, N):
        for k in range(0, N, 4):  # step 1->4
            C[i][j] += A[i][k] * B[k][j]
            C[i][j] += A[i][k+1] * B[k+1][j]
            C[i][j] += A[i][k+2] * B[k+2][j]
            C[i][j] += A[i][k+3] * B[k+3][j]
```

- **开销与体积定量变化**：
  - 指针/索引算术运算次数：$N^3 \to \frac{1}{4}N^3$；
  - 循环结束条件检测次数：$N^3 \to \frac{1}{4}N^3$；
  - 最内层循环体的代码体积：$1 \to 4$（扩大为原来的 4 倍）。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*Loop unrolling example code*。

### Slide 24 · 循环展开：矩阵乘法代码与 2.85 倍实测加速

![Slide 24：循环展开 C++ 代码实现与 2.85 倍实测加速](/assets/slides/lec11/slide-24.jpg)

本页展示同时对 `j` 维度展开 8 倍、对 `k` 维度展开 4 倍的矩阵乘法实现，以及在 **Intel Xeon 4114** 上的实测结果：

```cpp
void MatmulOperator::mat_mul_unrolling(const struct matmul_params *params)
{
    int i, j, k;
    // ... Get A[][], B[][], C[][] from params
    for (i = 0; i < C->row; i++) {
        for (j = 0; j < C->column; j += 8) { // unroll j by 8
            float acc[8] = {0};              // 原图写作 float[8] acc = 0;
            for (k = 0; k < A->column; k += 4) { // unroll k by 4
                acc[0] += A[i][k]   * B[k][j];
                acc[0] += A[i][k+1] * B[k+1][j];
                acc[0] += A[i][k+2] * B[k+2][j];
                acc[0] += A[i][k+3] * B[k+3][j];

                acc[1] += A[i][k]   * B[k][j+1];
                acc[1] += A[i][k+1] * B[k+1][j+1];
                acc[1] += A[i][k+2] * B[k+2][j+1];
                acc[1] += A[i][k+3] * B[k+3][j+1];
                // ...
            }
            C[i][j]   = acc[0];
            C[i][j+1] = acc[1];
            // ...
        }
    }
}
```

- **实测结果**（Intel Xeon 4114 终端输出）：
  - 朴素实现：`naive_mat_mul: 24296 ms`
  - 循环展开实现：`mat_mul_unrolling: 8512 ms`
  - **加速效果**：达到 **2.85× 加速**。
- **参考来源**：Code、*Loop unrolling example code*。

---

## 三、并行计算技术：指令集架构与 SIMD 编程

### Slide 25 · 并行计算技术总览：聚焦 SIMD 编程

![Slide 25：并行计算技术路线图——SIMD 编程](/assets/slides/lec11/slide-25.jpg)

本页高亮第二大并行技术主题 —— **SIMD 编程**：

- **循环优化**：循环重排、循环分块、循环展开。
- **SIMD 编程**（Single Instruction, Multiple Data programming，**本节焦点**）：单条指令同时对多个数据点执行相同的运算。
- **多线程**：单进程内并发执行多个线程。
- **CUDA 编程**：利用 GPU 加速计算。
- **参考来源**：*Parallel computing tutorial*。

### Slide 26 · 指令集架构导论：ISA 的定义与基本指令

![Slide 26：指令集架构（ISA）基础概念与常见指令](/assets/slides/lec11/slide-26.jpg)

在深入 SIMD 之前，本页先介绍**指令集架构**（Instruction Set Architecture, ISA）：

- **ISA 是软件与硬件之间的接口**（interface between the software and the hardware）：
  - 属于计算机抽象模型的核心部分，定义了软件如何控制 CPU；
  - 既规定了处理器“能做什么”，也规定了“如何完成”；
  - 是用户和软件与底层硬件交互的唯一通道。
- **典型指令集操作示例**：
  - `ADD`：将两个数相加；
  - `COMPARE`：比较数值大小；
  - `JUMP`：无条件跳转到指定的 RAM 地址；
  - `JUMP IF`：条件跳转语句，满足条件时跳转到指定 RAM 地址；
  - `LOAD`：将数据从 RAM 加载到 CPU；
  - `STORE`：将数据从 CPU 写回 RAM；
  - `IN/OUT`：外设输入/输出操作（如显示器）。
- **图示**：右下角依次展示四种代表性处理器/架构标识 —— Apple M2（Arm 架构）、Intel Skylake（x86 架构）、AMD Ryzen（x86 架构）与开源 RISC-V。
- **参考来源**：Instruction set、Instruction set architecture、Apple、Intel Skylake、AMD Ryzen、RISC-V。

### Slide 27 · 指令集架构：CISC 与 RISC 对比

![Slide 27：复杂指令集 CISC 与精简指令集 RISC 对比](/assets/slides/lec11/slide-27.jpg)

- **复杂指令集计算机**（Complex Instruction Set Computer, CISC）：
  - 提供大量专用复杂指令，其中部分指令在实际程序中极少使用；
  - 典型代表：Intel x86（右上配图为 Intel Core i7 处理器）。
- **精简指令集计算机**（Reduced Instruction Set Computer, RISC）：
  - 通过只高效实现程序中最常用的基础指令来简化处理器微架构，非常用复杂操作由子程序（subroutines）组合完成；
  - 典型代表：Arm、RISC-V（右上配图为 ARM 芯片）。
- **对比示例：执行加法运算 $C = A + B$**：
  - **CISC** 可能只需 **1 条指令**：`add a, b, c`（直接对内存操作数求和并写回）；
  - **RISC** 遵循 Load-Store 架构，通常需要 **4 条指令**：
    1. `load a, reg1`
    2. `load b, reg2`
    3. `add reg1 + reg2 = reg3`
    4. `store reg3, c`
- **参考来源**：Instruction set architecture、CISC、RISC。

### Slide 28 · SIMD 编程：单指令多数据范式

![Slide 28：SIMD 编程原理与 SISD vs SIMD 对比图示](/assets/slides/lec11/slide-28.jpg)

- **SIMD 定义**（Single Instruction Multiple Data）：
  - 一种将单条指令同时作用于多个数据元素的并行处理范式；
  - 广泛用于现代处理器以充分挖掘**数据级并行**（data-level parallelism）。
- **核心硬件特性**：
  - **向量寄存器**（Vector Registers）：能够同时容纳并处理多个数据元素的专用宽寄存器；
  - **向量运算**（Vector Operations）：直接对整个向量执行算术与逻辑操作的指令。
- **SIMD 编程带来的收益**：
  - 提升计算吞吐量与执行速度（Increase computational throughput and speed）；
  - 提升能效比（Improve energy efficiency）。
- **右下角图示对比**（传统指令与 SIMD 指令的差异）：
  - **SISD**（Single Instruction Single Data）：32-bit 标量寄存器，单次指令仅执行 1 对数据相乘（$a \times b$）；
  - **SIMD**（Single Instruction Multiple Data）：128-bit 向量寄存器，单次指令同时打包执行 4 对 32-bit 浮点乘法（$[a_0, a_1, a_2, a_3] \times [b_0, b_1, b_2, b_3]$）。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*SIMD programming example code*。

### Slide 29 · SIMD 编程：x86 SSE 与 ARM NEON 内联函数示例

![Slide 29：SSE 与 NEON SIMD 内联函数命名规范与代码示例](/assets/slides/lec11/slide-29.jpg)

本页以 128-bit 向量（每次处理 4 个 FP32 元素）为例，解析 x86 SSE 与 ARM NEON 内联函数（intrinsics）的命名规则与点积写法：

- **x86 SSE 内联函数**：`_mm_load_ps` / `_mm_mul_ps` / `_mm_add_ps`
  - `mm`：multimedia（多媒体扩展）；
  - `load` / `mul` / `add`：加载 / 乘法 / 加法；
  - `ps`：packed single-precision（打包单精度浮点数，即 4 个 32-bit `float`）。
- **ARM NEON 内联函数**：`vld1q_f32` / `vmulq_f32` / `vaddq_f32`
  - `v`：vector（向量）；
  - `ld` / `mul` / `add`：加载 / 乘法 / 加法；
  - `1`：向量数量为 1；
  - `q`：quadword（四字，即 128-bit 宽寄存器，`f32` 表示 32-bit 浮点）。
- **伪代码对比**（右侧）：

```cpp
// SISD 标量编程
for k in range(0, N):
    C += A[k] * B[k]

// 使用 x86 SSE（每次步进 4 个元素）
for k in range(0, N/4):
    C += _mm_mul_ps(_mm_load_ps(A[k*4]), _mm_load_ps(B[k*4]))

// 使用 ARM NEON（每次步进 4 个元素）
for k in range(0, N/4):
    C += vmulq_f32(vld1q_f32(A[k*4]), vld1q_f32(B[k*4]))
```

- **底部算术指令数对比**：
  - 标量 SISD（32-bit）：矩阵乘法需要 $N^3$ 次算术操作指令；
  - 128-bit SIMD（每次 4 路并行）：算术操作指令数降至 $N^3 / 4$。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；*SIMD programming example code*。

### Slide 30 · SIMD 编程：在 x86 与 ARM 上加速矩阵乘法

![Slide 30：使用 SSE 与 ARM NEON 加速矩阵乘法的完整 C 代码](/assets/slides/lec11/slide-30.jpg)

为了使 $B$ 的列在内存中连续以便用一条 SIMD 加载指令一次性读取 4 个连续元素，代码先在 `preprocessing()` 中将矩阵 $B$ **转置为** `transpose_tmp`，随后分别采用 SSE 与 NEON 实现内积累加，最后将 4 路累加器横向归约求和：

- **x86 SSE 实现**：

```cpp
preprocessing(); // Initialize A, B, C and transpose B as transpose_tmp
for (i = 0; i < C->row; i++)
    for (j = 0; j < C->column; j++) {
        float accumulators[4] = {0, 0, 0, 0};
        __m128 *acc = (__m128*)accumulators; // initialize four 32-bit accumulators
        for (k = 0; k < A->column; k += 4) {
            // val[0:4] = A[i][k:k+4] * transpose_tmp[j][k:k+4]
            __m128 val = _mm_mul_ps(_mm_load_ps(&A[i][k]),
                                    _mm_load_ps(&transpose_tmp[j][k]));
            // accumulators[0:4] = accumulators[0:4] + val[0:4];
            *acc = _mm_add_ps(*acc, val);
        }
        c[i][j] = accumulators[0] + accumulators[1] + accumulators[2] + accumulators[3];
    }
```

- **ARM NEON 实现**：

```cpp
preprocessing(); // Initialize A, B, C and transpose B as transpose_tmp
for (i = 0; i < C->row; i++)
    for (j = 0; j < C->column; j++) {
        float accumulators[4] = {0, 0, 0, 0};
        float32x4_t *acc = (float32x4_t*)accumulators; // initialize four 32-bit accumulators
        for (k = 0; k < A->column; k += 4) {
            // val[0:4] = A[i][k:k+4] * transpose_tmp[j][k:k+4]
            float32x4_t val = vmulq_f32(vld1q_f32(&A[i][k]),
                                        vld1q_f32(&transpose_tmp[j][k]));
            // accumulators[0:4] = accumulators[0:4] + val[0:4];
            *acc = vaddq_f32(*acc, val);
        }
        c[i][j] = accumulators[0] + accumulators[1] + accumulators[2] + accumulators[3];
    }
```

- **右侧命名速查**：再次对照列出 SSE（`_mm_load_ps` / `_mm_mul_ps` / `_mm_add_ps`）与 NEON（`vld1q_f32` / `vmulq_f32` / `vaddq_f32`）各字段含义。（注：原图代码注释误写为 `A[j][k:k+4]`，实际代码访问的是转置矩阵 `transpose_tmp[j][k]`。）
- **参考来源**：*SIMD programming example code*。

---

## 四、并行计算技术：多线程共享内存编程

### Slide 31 · 并行计算技术总览：聚焦多线程

![Slide 31：并行计算技术路线图——多线程](/assets/slides/lec11/slide-31.jpg)

本页高亮第三大并行技术主题 —— **多线程**：

- **循环优化**：循环重排、循环分块、循环展开。
- **SIMD 编程**：单条指令同时处理多个数据点。
- **多线程**（Multithreading，**本节焦点**）：在单个进程内并发执行多个线程。
- **CUDA 编程**：利用 GPU 加速计算。
- **参考来源**：*Parallel computing tutorial*。

### Slide 32 · 多线程基础：共享内存编程模型

![Slide 32：单线程进程与多线程进程的内存结构对比](/assets/slides/lec11/slide-32.jpg)

- **基本定义**：
  - 多线程（Multithreading）是指在**单个进程内并发执行多个线程**；
  - 线程（Thread）是程序调度的最小执行单元；
  - 同一进程内的多个线程**共享相同的内存地址空间与系统资源**（代码段 Code、数据段 Data、打开文件 Files），但各自拥有独立的**栈**（Stack）、**寄存器上下文**（Registers）与**程序计数器**（Program Counter）；
  - 不同线程可以被调度到不同的 CPU 核心上并行运行，从而提升性能并实现多核并行。
- **底部架构图解读**：左侧“单线程进程（Single-Threaded Process）”仅含 1 组寄存器、1 个栈和 1 条执行流；右侧“多线程进程（Multithreaded Process）”共享顶部的 `Code / Data / Files`，内部划分为 3 条并行执行流，每条线程独占各自的 `Registers` 与 `Stack`。
- **参考来源**：*What Is Multithreading In OS? Understanding The Details*；*Multithreading example code*。

### Slide 33 · 多线程的四大核心优势

![Slide 33：多线程的四大优势与线程时间片调度示意](/assets/slides/lec11/slide-33.jpg)

多线程共享内存编程带来以下四大优势：

1. **性能提升**（Improved Performance）：多个线程可同时执行计算任务，加快程序整体运行速度。
2. **高响应性**（Responsiveness）：程序在执行耗时任务时无需阻塞，能持续响应用户输入与外部请求。
3. **高效资源利用**（Resource Utilization）：线程共享进程级资源，避免了创建和切换多个独立进程的沉重开销。
4. **简化程序结构**（Simplified Program Structure）：可将复杂问题自然拆解为更小、更清晰的子任务并发处理。

- **底部配图解读**：
  - 左图：Web 服务器并发接收并同时服务 Client 1、Client 2、Client 3 三个客户端的请求。
  - 右图：操作系统线程调度时间轴（横轴为 Time，纵轴为 Thread t1/t2/t3），蓝色块表示线程获分配 CPU 执行（Thread allotted CPU），白色块表示线程休眠等待（Thread sleeping），展示多线程在时间维度上的并发切换。
- **参考来源**：*Multithreading Models in Operating System*；*Multithreading example code*。

### Slide 34 · 两种主流多线程编程接口：Pthreads 与 OpenMP

![Slide 34：Pthreads 与 OpenMP 简介](/assets/slides/lec11/slide-34.jpg)

- **Pthreads**（POSIX Threads）：
  - 用于创建、调度和管理 POSIX 标准线程的底层 C 函数库（左配 O'Reilly 经典教材 *Pthreads Programming* 封面）。
- **OpenMP**：
  - 面向 C、C++ 与 Fortran 的共享内存并行编程高级 API，通过编译指示（pragma）快速实现并行化（右配 OpenMP 官方标识）。
- **参考来源**：*PThreads Programming*；*OpenMP*；*Multithreading example code*。

### Slide 35 · 使用 Pthreads 加速矩阵乘法与 4.1 倍实测加速

![Slide 35：Pthreads 多线程矩阵乘法代码、行切分图示与 4.1 倍加速](/assets/slides/lec11/slide-35.jpg)

本页展示如何通过 **Pthreads** 按行切分矩阵 $A$ 和输出矩阵 $C$ 来并行化矩阵乘法：

- **数据切分图示**（左下）：将矩阵 $A$（维度 $i \times k$）和输出矩阵 $C$（维度 $i \times j$）沿行维度均匀划分为 $N$ 条水平条带，分别分配给 `thread 0`、`thread 1`、…、`thread n`，所有线程共享只读矩阵 $B$（维度 $k \times j$），各线程互不干扰地写入各自负责的 $C$ 的行区间。
- **主函数与线程创建/汇合**（左上代码）：

```cpp
int main() {
    // Initiate the threads
    pthread_t threads[NUM_THREADS];
    ThreadData thread_data[NUM_THREADS];

    // Create threads and assign work
    for (int i = 0; i < NUM_THREADS; ++i) {
        thread_data[i].thread_id = i;
        pthread_create(&threads[i], nullptr, mat_mul_multithreading, &thread_data[i]);
    }

    // Join threads to wait for their completion
    for (int i = 0; i < NUM_THREADS; ++i) {
        pthread_join(threads[i], nullptr);
    }

    return 0;
}
```

- **线程工作函数**（右侧代码）：

```cpp
struct ThreadData {
    int thread_id;
};

// Specify the function that each thread needs to do
void* mat_mul_multithreading(void* arg) {
    ThreadData* data = static_cast<ThreadData*>(arg);
    int thread_id = data->thread_id;
    int rows_per_thread = SIZE_MATRIX / NUM_THREADS;

    // Indicate the starting and ending rows of each thread
    int start_row = thread_id * rows_per_thread;
    int end_row = (thread_id + 1) * rows_per_thread;

    // Each thread only conducts a part of the mat_mul
    for (int i = start_row; i < end_row; ++i) {
        for (int j = 0; j < SIZE_MATRIX; ++j) {
            for (int k = 0; k < SIZE_MATRIX; ++k) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    return nullptr;
}
```

- **实测结果**（右上角 Intel Xeon 4114 终端输出）：
  - CPU 朴素单线程实现：`naive_mat_mul: 24296 ms`
  - 4 线程朴素多线程实现：`mat_mul_multithreading: 5864 ms`
  - **加速效果**：达到 **4.1× 加速**（近似线性扩展，甚至因多核私有缓存总量增加略超 4×）。
- **参考来源**：*Multithreading example code*。

### Slide 36 · OpenMP 简介与核心编译指示

![Slide 36：OpenMP 架构特性与常用编译指示](/assets/slides/lec11/slide-36.jpg)

- **OpenMP 全称与核心特性**（Open Multi-Processing）：
  - 面向共享内存架构的并行编程模型；
  - 提供适用于 C、C++ 与 Fortran 的统一 API；
  - 跨平台、跨操作系统高度可移植；
  - 易于与现有串行代码集成；
  - 可随处理器核心数量变化灵活扩展。
- **OpenMP 编译指示**（Compiler Directives）：
  - `#pragma omp parallel`：创建一个并行执行区域；
  - `#pragma omp for`：自动将一个 `for` 循环的迭代空间分发到多线程并行执行；
  - `#pragma omp sections`：定义多个可并行执行的代码段。
- **线程管理与同步原语**：
  - `#pragma omp single`（仅由单个线程执行）、`critical`（临界区互斥）与 `barrier`（线程路障同步）；
  - 运行时库函数：`omp_set_num_threads()`、`omp_get_num_threads()` 等。

### Slide 37 · 使用 OpenMP 加速矩阵乘法

![Slide 37：基于 OpenMP 的简洁多线程矩阵乘法代码](/assets/slides/lec11/slide-37.jpg)

通过 OpenMP，只需添加两行声明即可将串行矩阵乘法并行化，代码较 Pthreads 大幅精简（易于集成到既有工程中）：

```cpp
int main() {
    const int N = 100; // Size of matrix
    // Initialize the matrices with random integers
    std::vector<std::vector<int>> A(N, std::vector<int>(N));
    std::vector<std::vector<int>> B(N, std::vector<int>(N));
    std::vector<std::vector<int>> C(N, std::vector<int>(N, 0));

    // Set the number of threads to use in the parallel region
    omp_set_num_threads(4);

    // Parallelize the loop with OpenMP
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < N; ++k) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    return 0;
}
```

- **标注要点**：
  - `omp_set_num_threads(4)`：指定并行区域的线程数；
  - `#pragma omp parallel for`：通过 `#pragma` 编译指示明确标记需要并行化的循环，由编译器自动完成行切分（如右下角图示所示，与 Pthreads 同样将矩阵 $A$ 与 $C$ 按行分配给 `thread 0..n`）、线程创建与同步汇合。

---

## 五、并行计算技术：CUDA 编程与 Tensor Core

### Slide 38 · 并行计算技术总览：聚焦 CUDA 编程

![Slide 38：并行计算技术路线图——CUDA 编程](/assets/slides/lec11/slide-38.jpg)

本页高亮第四大并行技术主题 —— **CUDA 编程**：

- **循环优化**：循环重排、循环分块、循环展开。
- **SIMD 编程**：单条指令同时处理多个数据点。
- **多线程**：单进程内并发执行多个线程。
- **CUDA 编程**（CUDA programming，**本节焦点**）：利用 GPU 加速大规模并行计算。
- **参考来源**：*Parallel computing tutorial*。

### Slide 39 · CUDA 编程导论

![Slide 39：GPU 与 CUDA 通用并行计算平台简介](/assets/slides/lec11/slide-39.jpg)

- **GPU 的硬件优势**：图形处理器（Graphics Processing Unit, GPU）相比 CPU 提供高得多的指令吞吐量（instruction throughput）与显存带宽（memory bandwidth）。
- **CUDA 平台起源**：CUDA 由 NVIDIA 于 2006 年推出，是面向通用计算的并行计算平台与编程模型，直接释放 NVIDIA GPU 内部的并行计算引擎算力。
- **语言形态**：CUDA 是一种类 C 语言（C-like language），通过计算模式硬件接口编写并运行在 GPU 上的并行程序。
- **配图**：下方展示 NVIDIA GeForce RTX 4090 显卡外观与 NVIDIA CUDA 官方徽标。
- **参考来源**：Graphics cards (`https://www.nvidia.com/en-us/geforce/graphics-cards/`)；*CUDA programming example code*。

### Slide 40 · CUDA 线程层次结构：Grid 与 Block

![Slide 40：CUDA 二维线程网格（Grid）与线程块（Block）层次结构](/assets/slides/lec11/slide-40.jpg)

- **多维线程索引**：
  - CUDA 线程 ID 最高支持 **3 维**（本页给出 2D 示例）；
  - 多维线程 ID 能够非常自然地映射到图像、矩阵等天然高维的计算问题上。
- **主机端（Host，CPU）启动核函数示例**：

```cpp
const int Nx = 12;
const int Ny = 6;

dim3 threadsPerBlock(4, 3);
dim3 numBlocks(Nx / threadsPerBlock.x, Ny / threadsPerBlock.y);

// assume A, B, C are allocated Nx x Ny float arrays
// this call will launch 72 CUDA threads:
// 6 thread blocks of 12 threads each
matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);
```

- **左侧层级图解析**：
  - 绿色外框代表一个 2D **网格**（Grid），包含 $3 \times 2 = 6$ 个黄色**线程块**（Block `(0,0)` 至 Block `(2,1)`）；
  - 放大其中 `Block (1, 1)` 可见其内部包含 $4 \times 3 = 12$ 个橙色**线程**（`Thread (0,0)` 至 `Thread (3,2)`）；
  - 本次 `<<<numBlocks, threadsPerBlock>>>` 调用总计启动 $6 \times 12 = 72$ 个 CUDA 线程，一一对应 $12 \times 6$ 矩阵的每个元素。
- **参考来源**：Graphics cards；*CUDA programming example code*。

### Slide 41 · CUDA 编程模型：Host 串行代码与 Device 并行核函数

![Slide 41：CUDA 编程模型——主机端启动与设备端核函数执行](/assets/slides/lec11/slide-41.jpg)

本页以矩阵加法为例，展示 CUDA 程序中**主机端（Host）串行执行**与**设备端（Device）并行核函数**（Kernel）的分工机制：

- **主机端代码**（运行于 CPU，串行执行）：

```cpp
const int Nx = 12;
const int Ny = 6;

dim3 threadsPerBlock(4, 3);
dim3 numBlocks(Nx / threadsPerBlock.x, Ny / threadsPerBlock.y);

// assume A, B, C are allocated Nx x Ny float arrays
// this call will launch 72 CUDA threads:
// 6 thread blocks of 12 threads each
matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);
```

  `matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C)` 一次性批量启动由多个 CUDA 线程块组成的网格（launch a grid of CUDA thread blocks）。

- **核函数定义**（使用 `__global__` 修饰，运行于 CUDA 设备端，大规模并行执行）：

```cpp
// kernel definition (runs on GPU)
__global__ void matrixAdd(float A[Ny][Nx], float B[Ny][Nx], float C[Ny][Nx])
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    C[j][i] = A[j][i] + B[j][i];
}
```

- **全局线程索引计算**：每个线程根据其所在的块编号（`blockIdx`）、块维度（`blockDim`）以及块内局部位置（`threadIdx`）计算全局网格坐标 `(i, j)`，进而独立完成单个矩阵元素的加法 `C[j][i] = A[j][i] + B[j][i]`。
- **参考来源**：Stanford CS149, *GPU architecture and CUDA Programming*；*CUDA programming example code*。

### Slide 42 · CUDA 内存模型：独立的 Host 与 Device 地址空间

![Slide 42：CUDA 主机端与设备端独立地址空间及数据拷贝](/assets/slides/lec11/slide-42.jpg)

- **核心原则**：
  - 主机端（Host，CPU）与设备端（Device，GPU）拥有**相互独立的内存地址空间**（Distinct host and device address spaces）；
  - 数据需通过显式 API 在两个地址空间之间搬移（右上架构图展示 Host 内存地址空间与 Device 全局内存地址空间通过总线互联）。
- **显存分配与拷贝代码示例**：

```cpp
float* A = new float[N]; // allocate buffer in host memory

// populate host address space pointer A
for (int i = 0; i < N; i++)
    A[i] = (float)i;     // 原图代码写作 (float)I;

int bytes = sizeof(float) * N;

float* deviceA;
cudaMalloc(&deviceA, bytes); // Allocate buffer in device address space

// populate deviceA
cudaMemcpy(deviceA, A, bytes, cudaMemcpyHostToDevice);
```

- **关键注意事项**：从主机端（Host）直接解引用访问 `deviceA[i]` 是**非法的**，因为 `deviceA` 指向的是设备端地址空间而非主机端地址空间。
- **参考来源**：Stanford CS149, *GPU architecture and CUDA Programming*；*CUDA programming example code*。

### Slide 43 · CUDA 内存模型：核函数可见的三级存储空间

![Slide 43：CUDA 核函数可见的私有内存、共享内存与全局内存层次](/assets/slides/lec11/slide-43.jpg)

- **核函数可见的三类地址空间**：
  1. **每线程私有内存**（Per-thread private memory）：仅对单个线程可读/可写（Readable/writable by thread），局部性最佳、访问延迟最低；
  2. **每线程块共享内存**（Per-block shared memory）：对同一线程块内的所有线程可读/可写（Readable/writable by all threads in block），位于片上高速 SRAM，用于块内线程协作与数据复用；
  3. **设备全局内存**（Device global memory）：对网格内所有线程块的所有线程可读/可写（Readable/writable by all threads），容量最大但访问延迟最高。
- **核心权衡**：不同地址空间对应不同的数据局部性，进而决定截然不同的加载/存储访存开销（Different address spaces $\to$ different locality $\to$ different load/store overheads）。
- **图示解读**：中部绿色 `Grid 0` 包含 `Block (0,0)` 至 `Block (2,1)`；左侧连接块级共享内存与线程级私有内存，右侧连接全局显存。
- **参考来源**：Stanford CS149, *GPU architecture and CUDA Programming*；*CUDA programming example code*。

### Slide 44 · CUDA 共享内存分块矩阵乘法与 94 倍实测加速

![Slide 44：基于共享内存分块的 CUDA 矩阵乘法代码与 RTX 2080Ti 实测加速](/assets/slides/lec11/slide-44.jpg)

本页将循环分块思想映射到 CUDA 共享内存（`__shared__`），每个线程块协作将 $A$ 和 $B$ 的 `TILE_SIZE × TILE_SIZE` 子块从全局显存搬入片上共享内存，借助 `__syncthreads()` 同步后完成块内乘加累加：

```cpp
__global__ void matrixMultiplyShared(const float *A, const float *B, float *C,
                                     int A_row, int A_column, int B_column) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ float As[TILE_SIZE][TILE_SIZE]; // per-block allocation for tiling A
    __shared__ float Bs[TILE_SIZE][TILE_SIZE]; // per-block allocation for tiling B

    float value = 0;

    for (int i = 0; i < A_column / TILE_SIZE; i++) {
        As[threadIdx.y][threadIdx.x] =
            A[(blockIdx.y * TILE_SIZE + threadIdx.y) * A_column + TILE_SIZE * i + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] =
            B[(i * TILE_SIZE + threadIdx.y) * B_column + blockIdx.x * TILE_SIZE + threadIdx.x];

        __syncthreads(); // Wait for memory loading

        for (int k = 0; k < TILE_SIZE; k++)
            value += As[threadIdx.y][k] * Bs[k][threadIdx.x];

        __syncthreads(); // Wait for multiplication and accumulation
    }
    C[row * B_column + col] = value;
}
```

- **右下分块图示**：绿色矩阵 $A$ 沿行方向划分为 $i=0, i=1, \dots$ 子块，蓝色矩阵 $B$ 沿列方向划分为 $i=0, i=1, \dots$ 子块，黄色输出矩阵 $C$ 中的 `block(0, 0)`（尺寸 `TILE_SIZE × TILE_SIZE`）由对应分块依次相乘累加得到。
- **实测性能**（右上终端截图，RTX 2080Ti 对比 CPU）：
  - CPU 朴素实现：`naive_mat_mul: 24296 ms`
  - RTX 2080Ti CUDA 实现：纯核函数耗时 `cuda kernel: 6.796 ms`，包含主机-设备内存拷贝的端到端耗时 `mat_mul_cuda: 258 ms`；
  - **加速效果**：达到 **94× 端到端加速**（若仅计核函数本身，计算加速超过 3,500×，亦凸显了主机-设备间数据搬运的占比）。
- **参考来源**：*CUDA programming example code*。

### Slide 45 · Tensor Core 编程动机：更高吞吐量与丰富低精度数据类型

![Slide 45：NVIDIA H100 CUDA Core 与 Tensor Core 吞吐量及数据类型对比](/assets/slides/lec11/slide-45.jpg)

- **CUDA Core 与 Tensor Core 的微架构算力差异**（左图与说明）：
  - 一个 **CUDA Core** 每个时钟周期执行 **1 次 FP32** 或 **2 次 FP16** 乘加运算（MACs）；
  - 相比之下，一个 **Tensor Core** 每个时钟周期即可完成**整块矩阵乘法**的 FP16 计算（Turing 架构为 $4 \times 4 \times 4$；Ampere 架构为 $8 \times 4 \times 8$）。
  - 左上配图直观展示了从 Pascal CUDA Core 到 Turing Tensor Core（FP16、INT8、INT4）每周期吞吐立方体体积的逐级暴涨。
- **NVIDIA H100 峰值算力对比**（右图柱状图，单位 TFLOPS）：

| 计算单元与精度格式 | H100 峰值吞吐量（TFLOPS） | 相对 FP32 CUDA Core 倍数 |
| :--- | :--- | :--- |
| FP32（CUDA Core） | 67 | 1× |
| TF32（Tensor Core） | 989 | ~14.8× |
| FP16（Tensor Core） | 1,979 | ~29.5× |
| INT8 / FP8 / 稀疏 FP16（Tensor Core） | **3,958** | **~60× 更高吞吐量** |

- **数据类型支持要点**：TF32 仅在 Tensor Core 中受支持；FP8、INT8 与 FP16 计算在 Tensor Core 上具备显著的速度优势。

### Slide 46 · Tensor Core 实测加速：RTX A6000 不同矩阵规模吞吐曲线

![Slide 46：RTX A6000 上 CUDA Core 与 Tensor Core 在不同矩阵规模下的 TFLOPS 曲线](/assets/slides/lec11/slide-46.jpg)

本页折线图展示了 **NVIDIA RTX A6000** 在 $N \times N \times N$ 矩阵乘法负载下，CUDA Core（蓝线）与 Tensor Core（青绿线）的实测算力随矩阵规模 $N$（横轴：64、128、256、512、1024、2048、4096、8192、16384）的变化趋势：

- 当 $N \le 256$ 时，计算负载过小、启动与访存开销占主导，两者实测吞吐均接近 0–2 TFLOPS；
- 当 $N = 512$ 时，Tensor Core（约 10 TFLOPS）开始超越 CUDA Core（约 7 TFLOPS）；
- 随着 $N$ 增大至 1024、2048、4096、8192、16384：
  - **CUDA Core** 在 $N \ge 2048$ 后趋于饱和，稳定在约 **20 TFLOPS**；
  - **Tensor Core** 持续攀升至约 34、56、69、74、**75 TFLOPS**；
- **核心结论**：当 $N$ 较大时，对于 $N \times N \times N$ 矩阵乘法负载，Tensor Core 比 CUDA Core 快得多，在 $N = 16384$ 时达到 **3.8× 实测加速**。

### Slide 47 · 矩阵乘法内联指令（MMA）步骤 1：操作数分块拆解

![Slide 47：使用 16x8x16 MMA 指令计算 16x16x32 矩阵乘法——步骤 1 分块](/assets/slides/lec11/slide-47.jpg)

本页（至 Slide 52）逐步演示如何用硬件原生的 **$16 \times 8 \times 16$ MMA（Matrix Multiply-Accumulate）指令**拼接计算更大规模的 **$16 \times 16 \times 32$ 矩阵乘法**（即 $C_{16\times 16} = A_{16\times 32} \times B_{32\times 16}$）：

- **步骤 1**（Step 1）：将输入和输出操作数拆分为 $16 \times 16$ 与 $16 \times 8$ 的子块（tiles）：
  - **操作数 $A$**（左下蓝色，$16 \times 32$）：沿 $K$ 维度拆分为 **2 个 $16 \times 16$ 子块** —— `Tile 0 (16×16)`（左）与 `Tile 1 (16×16)`（右）；
  - **操作数 $B$**（上方黄色，$32 \times 16$）：拆分为 $2 \times 2$ 网格共 **4 个 $16 \times 8$ 子块** —— 上排 `Tile 0 (16×8)`、`Tile 1 (16×8)` 与下排 `Tile 2 (16×8)`、`Tile 3 (16×8)`；
  - **输出操作数 $C$**（右下绿色，$16 \times 16$）：拆分为 **2 个 $16 \times 8$ 子块** —— `Tile 0 (16×8)`（左）与 `Tile 1 (16×8)`（右）。

### Slide 48 · Tensor Core MMA 步骤 2：A Tile 0 × B Tile 0 → C Tile 0

![Slide 48：MMA 演示步骤 2——计算 A Tile 0 与 B Tile 0 并累加到输出 Tile 0](/assets/slides/lec11/slide-48.jpg)

- **步骤 2**（Step 2）：对操作数 $A$ 的 **Tile 0**（$16 \times 16$，蓝色高亮）与操作数 $B$ 的 **Tile 0**（$16 \times 8$，黄色高亮）发射第一条 `mma`（$16 \times 8 \times 16$）指令，将乘积结果累加到输出 $C$ 的 **Tile 0**（$16 \times 8$，绿色高亮）：
  $$C_{\text{Tile 0}} \mathrel{+}= A_{\text{Tile 0}} \times B_{\text{Tile 0}}$$
- 图中其余未参与本步计算的子块均呈淡化半透明状态。

### Slide 49 · Tensor Core MMA 步骤 3：A Tile 1 × B Tile 2 → C Tile 0

![Slide 49：MMA 演示步骤 3——计算 A Tile 1 与 B Tile 2 并累加到输出 Tile 0](/assets/slides/lec11/slide-49.jpg)

- **步骤 3**（Step 3）：对操作数 $A$ 的 **Tile 1**（$16 \times 16$，蓝色高亮）与操作数 $B$ 的 **Tile 2**（$16 \times 8$，黄色高亮）发射第二条 `mma` 指令，继续累加到输出 $C$ 的 **Tile 0**（$16 \times 8$，绿色高亮）：
  $$C_{\text{Tile 0}} \mathrel{+}= A_{\text{Tile 1}} \times B_{\text{Tile 2}}$$
- 至此，输出 $C$ 左半部分 `Tile 0` 沿整个 $K = 32$ 维度的乘加归约全部完成。

### Slide 50 · Tensor Core MMA 步骤 4：A Tile 0 × B Tile 1 → C Tile 1

![Slide 50：MMA 演示步骤 4——计算 A Tile 0 与 B Tile 1 并累加到输出 Tile 1](/assets/slides/lec11/slide-50.jpg)

- **步骤 4**（Step 4）：对操作数 $A$ 的 **Tile 0**（$16 \times 16$，蓝色高亮）与操作数 $B$ 的 **Tile 1**（$16 \times 8$，黄色高亮）执行第三条 `mma` 指令，将结果累加到输出 $C$ 的 **Tile 1**（$16 \times 8$，绿色高亮）：
  $$C_{\text{Tile 1}} \mathrel{+}= A_{\text{Tile 0}} \times B_{\text{Tile 1}}$$

### Slide 51 · Tensor Core MMA 步骤 5：A Tile 1 × B Tile 3 → C Tile 1

![Slide 51：MMA 演示步骤 5——计算 A Tile 1 与 B Tile 3 并累加到输出 Tile 1](/assets/slides/lec11/slide-51.jpg)

- **步骤 5**（Step 5）：对操作数 $A$ 的 **Tile 1**（$16 \times 16$，蓝色高亮）与操作数 $B$ 的 **Tile 3**（$16 \times 8$，黄色高亮）执行第四条 `mma` 指令，将结果累加到输出 $C$ 的 **Tile 1**（$16 \times 8$，绿色高亮）：
  $$C_{\text{Tile 1}} \mathrel{+}= A_{\text{Tile 1}} \times B_{\text{Tile 3}}$$
- 至此，输出 $C$ 右半部分 `Tile 1` 的计算也全部完成，完整得到 $16 \times 16$ 输出矩阵。

### Slide 52 · Tensor Core MMA 总结：四条指令的执行顺序无关性

![Slide 52：MMA 演示总结——四条 MMA 指令的执行顺序可任意调度](/assets/slides/lec11/slide-52.jpg)

- **核心提示**（Note）：上述四条 `mma` 内联指令的执行顺序**无关紧要**（The order of applying these four MMA intrinsics does not matter）。
- **工程意义**：由于加法满足交换律与结合律（且输出 Tile 0 与 Tile 1 相互独立），编译器和底层核函数作者可以自由重排指令顺序以最大化寄存器复用、隐藏访存延迟并提升指令级并行度（ILP）。图中所有子块重新全部点亮，表示整体 $16 \times 16 \times 32$ 矩阵乘加任务完成。

---

## 六、推理优化：Im2col 卷积与原地深度卷积

### Slide 53 · 第三部分：推理优化

![Slide 53：第三部分 推理优化](/assets/slides/lec11/slide-53.jpg)

章节过渡页：**第三部分：推理优化**（Section 3: Inference Optimizations），聚焦深度神经网络（特别是 CNN 与 TinyEngine 端侧推理）的核心算子与内存优化技术。

### Slide 54 · 推理优化总览：聚焦 Im2col 卷积

![Slide 54：推理优化路线图——Im2col 卷积](/assets/slides/lec11/slide-54.jpg)

副标题为“**提升计算速度并降低内存占用**（To enhance computing speed and reduce memory usage）”，本页高亮推理优化的第一个主题 —— **Im2col 卷积**：

- **Image to Column（Im2col）卷积**（**本节焦点**）：重排输入数据，使其能够直接调用高度优化的矩阵乘法内核（GEMM）。
- **原地深度卷积**（In-place depth-wise convolution）：复用输入缓冲区写入输出数据，从而大幅降低峰值 SRAM 内存占用。
- **逐点卷积采用 NHWC、深度卷积采用 NCHW**：针对不同类型的卷积算子选择最优内存数据排布。
- **Winograd 卷积**：通过代数变换减少乘法运算次数，提升卷积计算速度。
- **参考来源**：*Parallel computing tutorial*。

### Slide 55 · Im2col 卷积：标准多通道 2D 卷积示意图

![Slide 55：标准多通道二维卷积操作示意图](/assets/slides/lec11/slide-55.jpg)

- **定义**：Im2col（Image to Column）是一种利用**通用矩阵乘法**（Generalized Matrix Multiplication, GEMM）来实现卷积运算的经典技术。
- **图示拆解**：
  - **左侧输入激活张量**（Input activation）：形状为 $C \times H \times W$（图中示出蓝、绿、橙 3 个通道，空间尺寸 $5 \times 5$，元素标记为 `a` 至 `y`），黑色粗框标出一个 $3 \times 3 \times C$ 的当前感受野滑动窗口（涵盖 `a,b,c, f,g,h, k,l,m` 及对应各通道）；
  - **中部卷积核组**：共 $N$ 个三维卷积核（Kernel 0、Kernel 1、Kernel 2、…、Kernel $N$），每个卷积核空间尺寸为 $K \times K$（图中为 $3 \times 3$，元素编号 `0..8`）、通道数为 $C$；
  - **右侧输出激活张量**（Output activation）：空间尺寸 $H \times W$、输出通道数为 $N$。
- **参考文献**：*Anatomy of a High-Speed Convolution*；*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]。

### Slide 56 · Im2col 卷积：张量展开为矩阵乘法（GEMM）

![Slide 56：将三维卷积通过 Im2col 转化为二维通用矩阵乘法（GEMM）](/assets/slides/lec11/slide-56.jpg)

本页将 Slide 55 的多通道 3D 卷积精确展开为一次标准的 2D 矩阵乘法（右上角保留原 3D 卷积缩略图以便对照）：

- **左矩阵（展开后的输入激活矩阵）**：尺寸为 $(H \cdot W) \times (K^2 C)$。
  - 每一行对应输入特征图上的一个滑动窗口感受野（按通道拼接蓝、绿、橙三个 $3 \times 3$ 窗口，共 $K^2 C$ 个元素），例如第 1 行为 `[a, b, ..., m | ...]`，第 2 行为 `[b, c, ..., n | ...]`，末行为 `[m, n, ..., y | ...]`；总计 $H \cdot W$ 行对应所有输出空间位置。
- **右矩阵（展开后的卷积核权重矩阵）**：尺寸为 $(K^2 C) \times N$。
  - 每一列对应一个完整拉平的卷积核（Kernel 0 至 Kernel $N$，每列纵向拼接各通道的 `0..8` 共 $K^2 C$ 个权重）。
- **输出矩阵**：两者相乘直接得到尺寸为 $(H \cdot W) \times N$ 的输出激活矩阵，每一列即为对应输出通道的特征图。

### Slide 57 · Im2col 卷积的优缺点与隐式 GEMM（Implicit GEMM）

![Slide 57：Im2col 卷积优缺点分析与 Implicit GEMM 解决方案](/assets/slides/lec11/slide-57.jpg)

- **定义**：Im2col 将输入图像/特征图转换为矩阵形式，从而能够直接调用高度优化的通用矩阵乘法（GEMM）完成卷积点积计算。
- **优点**（Pro）：
  - 直接复用成熟的 GEMM 高性能计算库（如 BLAS、cuBLAS、CMSIS-NN）执行卷积，充分享受循环分块、SIMD 与 Tensor Core 优化红利。
- **缺点**（Con）：
  - 需要**额外的内存空间**（Require additional memory space）来存储展开后的冗余输入矩阵（由于相邻滑动窗口高度重叠，展开后内存占用扩大约 $K^2$ 倍，例如 $3 \times 3$ 卷积膨胀近 9 倍，对 SRAM 极度受限的 MCU 尤为致命）。
- **改进方案：隐式 GEMM**（Implicit GEMM）：
  - 能够消除 Im2col 的额外内存开销问题；
  - 它是直接卷积的一种变体，无需在内存中真正物化展开后的大矩阵，而是在计算过程中按索引映射**直接操作原始输入权重与激活张量**（动态按需将小块加载至片上缓存/寄存器完成 GEMM 运算）。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]；Implicit GEMM 参考文档链接。

### Slide 58 · 推理优化总览：聚焦原地深度卷积

![Slide 58：推理优化路线图——原地深度卷积](/assets/slides/lec11/slide-58.jpg)

本页高亮推理优化的第二个主题 —— **原地深度卷积**：

- Im2col 卷积：重排输入数据以直接复用矩阵乘法内核。
- **原地深度卷积**（In-place depth-wise convolution，**本节焦点**）：复用输入缓冲区写回输出数据，以降低峰值 SRAM 内存占用。
- 逐点卷积采用 NHWC、深度卷积采用 NCHW：针对不同卷积类型选用最优数据排布。
- Winograd 卷积：减少乘法次数以加速卷积。
- **参考来源**：*Parallel computing tutorial*。

### Slide 59 · 原地深度卷积动机：倒残差块的峰值内存瓶颈

![Slide 59：MobileNetV2 倒残差块导致 3-6 倍峰值激活内存膨胀](/assets/slides/lec11/slide-59.jpg)

- **核心问题**：许多主流轻量级神经网络（例如 MobileNetV2）广泛采用包含深度卷积（depth-wise convolution）的“**倒残差块**（inverted residual blocks）”。尽管这种结构显著降低了模型参数量与计算量（FLOPs），却会使运行时的**峰值内存（peak memory）激增 3–6 倍**。
- **架构图解析**：
  - **右侧流程框图**：`Input` $\to$ `Conv2d, 1x1`（通道扩展层，如将通道数扩展为 6×）$\to$ `Depthwise Conv2d, 3x3`（红色高亮，在高维扩展通道上执行空间卷积）$\to$ `Conv2d, 1x1`（通道投影压缩回 1×）$\to$ 与跳跃连接输入执行 `Add`。
  - **右上角沙漏/菱形内存轮廓图**：输入与输出通道为 `1x`，中间经扩展层膨胀至 `6x` 通道，导致峰值内存恰好出现在 `Depthwise Conv2d, 3x3` 处 —— 若同时保存 6× 通道的输入激活与 6× 通道的输出激活，SRAM 压力极大。
  - **左侧 3D 特征图演化示意**：窄输入（带斜线）$\to$ $1\times 1$ 扩展成厚特征图 $\to$ `3x3 ReLU6, Dwise` 保持同样厚度的特征图 $\to$ `ReLU6, 1x1` 压缩回窄输出并与输入残差相加。
- **参考文献**：*MobileNetV2: Inverted Residuals and Linear Bottlenecks* [Sandler et al., CVPR 2018]；*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]。

### Slide 60 · 常规深度卷积的峰值内存：2×C×H×W

![Slide 60：常规深度卷积需要同时分配输入与输出激活缓冲区](/assets/slides/lec11/slide-60.jpg)

- **优化思路**：为了降低深度卷积的峰值内存，TinyEngine 采用结合单个**临时缓冲区**（temporary buffer）的“**原地**（in-place）”更新策略。
- **基线：常规深度卷积**（General depth-wise convolution，左图）：
  - 深度卷积的本质特性是**通道间完全独立**（第 1 通道输入仅计算第 1 通道输出，第 2 通道输入仅计算第 2 通道输出，……，第 $N$ 通道输入仅计算第 $N$ 通道输出，虚线箭头一一平行对应）。
  - 常规实现同时为输入激活和输出激活分别开辟完整内存空间，因此**峰值内存高达**：
    $$\text{Peak Memory} = 2 \times C \times H \times W$$
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]。

### Slide 61 · 原地深度卷积步骤 1：处理第 1 通道并原位写回

![Slide 61：原地深度卷积步骤 1——第 1 通道算入临时缓冲区并写回原位](/assets/slides/lec11/slide-61.jpg)

本页起右侧展开**原地深度卷积**（In-place depth-wise convolution）的逐通道动画过程：

- **执行动作（通道 1）**：读取蓝色第 1 通道的输入激活，将其 2D 深度卷积结果暂存至仅有**单通道大小**（$1 \times H \times W$）的灰色**临时缓冲区**（Temp buffer）；计算完毕后，由于第 1 通道原始输入数据再无其他通道依赖，立刻将临时缓冲区结果**写回**（Write back）原第 1 通道位置，覆盖旧输入。
- **峰值内存对比**：
  - 常规深度卷积：$2 \times C \times H \times W$；
  - 原地深度卷积：**$(1 + C) \times H \times W$** —— 当通道数 $C$ 较大时（例如倒残差块扩展后 $C$ 常达数十至数百），峰值内存接近**直接减半（近 2× 节省）**！

### Slide 62 · 原地深度卷积步骤 2：处理第 2 通道并原位写回

![Slide 62：原地深度卷积步骤 2——第 2 通道算入临时缓冲区并写回原位](/assets/slides/lec11/slide-62.jpg)

- **执行动作（通道 2）**：复用同一个 $1 \times H \times W$ 灰色临时缓冲区，读取绿色第 2 通道的输入激活并完成深度卷积，结果写入临时缓冲区后立即**写回**（Write back）覆盖原第 2 通道的内存区域。
- 整个过程无需额外分配新缓冲区，峰值内存严格维持在 $(1 + C) \times H \times W$。

### Slide 63 · 原地深度卷积步骤 N-1：处理第 N-1 通道并原位写回

![Slide 63：原地深度卷积步骤 N-1——第 N-1 通道算入临时缓冲区并写回原位](/assets/slides/lec11/slide-63.jpg)

- **执行动作（通道 $N-1$）**：依次推进至橙色第 $N-1$ 通道，继续复用同一块单通道临时缓冲区完成卷积计算，并将结果**写回**（Write back）原第 $N-1$ 通道槽位。
- 此时前 $N-1$ 个通道均已完成原地更新，内存峰值始终锁定在 $(1 + C) \times H \times W$。

### Slide 64 · 原地深度卷积步骤 N：处理末通道完成全层原地更新

![Slide 64：原地深度卷积步骤 N——第 N 通道完成原地写回](/assets/slides/lec11/slide-64.jpg)

- **执行动作（通道 $N$）**：处理最后一个粉色第 $N$ 通道，经临时缓冲区计算并**写回**（Write back）覆盖原第 $N$ 通道内存空间。
- **最终结果**：原本存放输入激活的 $C \times H \times W$ 内存块此刻完整转变为输出激活，额外开销仅为一个通道大小的临时缓冲区（$H \times W$），将峰值内存从 $2 C H W$ 稳定压缩至 $(1 + C) H W$。

---

## 七、推理优化：数据排布选择与 Winograd 卷积

### Slide 65 · 推理优化总览：聚焦数据排布选择

![Slide 65：推理优化路线图——数据排布选择](/assets/slides/lec11/slide-65.jpg)

本页高亮推理优化的第三个主题 —— **针对算子特性选择数据排布**：

- Im2col 卷积：重排输入数据以直接复用矩阵乘法内核。
- 原地深度卷积：复用输入缓冲区以降低峰值 SRAM 内存。
- **逐点卷积用 NHWC，深度卷积用 NCHW**（NHWC for point-wise convolution, and NCHW for depth-wise convolution，**本节焦点**）：为不同类型卷积发挥最匹配的内存数据排布优势。
- Winograd 卷积：减少乘法次数以加速卷积。
- **参考来源**：*Parallel computing tutorial*。

### Slide 66 · 数据排布选择：逐点卷积采用 NHWC

![Slide 66：逐点（1x1）卷积的计算形态与 NHWC 数据排布选择](/assets/slides/lec11/slide-66.jpg)

- **核心策略**：
  - TinyEngine 对**逐点卷积**（point-wise convolution，即 $1 \times 1$ 卷积）采用 **NHWC** 数据排布；
  - 通常而言，由于访问模式更加顺序连续，NHWC 在逐点卷积上比 NCHW 具备更好的缓存局部性。
- **图示拆解**：
  - **输入激活**（左）：高 $H = 3$、宽 $W = 3$、通道数 $C = 10$，共 90 个元素，按通道切片编号为第 0 通道 `000..008`、第 1 通道 `009..017`、…、第 9 通道 `081..089`；
  - **权重**（中）：单个 $1 \times 1 \times 10$ 的长条形卷积核，计算每个输出像素时需要在固定空间位置 $(h, w)$ 上沿通道维 $C$ 遍历全部 10 个通道做内积；
  - **输出激活**（右）：多通道输出特征图。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]。

### Slide 67 · 逐点卷积访存序列对比：NCHW 跳跃 vs. NHWC 连续

![Slide 67：逐点卷积在 NCHW 与 NHWC 排布下的内存访问轨迹对比](/assets/slides/lec11/slide-67.jpg)

本页放大展示逐点卷积计算过程中，激活数据在 **NCHW** 与 **NHWC** 两种一维线性内存排布下的实际访问轨迹（图中红箭头标注权重乘加对应的数据访问序列）：

- **NCHW 排布**（上条内存序列）：
  - 内存按通道优先存放：`000, 001, 002, ..., 009, 010, 011, ..., 018, 019, 020, ..., 081, 082, ...`；
  - 计算空间位置 `(0, 0)` 的 $1 \times 1$ 卷积时，需要读取跨越 10 个通道的 `000 -> 009 -> 018 -> ... -> 081`，随后折返读取位置 `(0, 1)` 的 `001 -> 010 -> 019 -> ... -> 082`；
  - 红箭头呈大幅度反复跳跃跨步（步长 $H \times W = 9$），空间局部性差、缓存行利用率低。
- **NHWC 排布**（下条内存序列）：
  - 同一空间位置的所有通道在内存中紧邻存放：`000, 009, 018, ..., 001, 010, 019, ..., 007, 016, 025, ..., 008, 017, ...`；
  - 计算逐点卷积时，红箭头沿着线性地址**一步一格严格顺序推进**，完美契合缓存行预取与 SIMD 向量加载。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]。

### Slide 68 · 数据排布选择：深度卷积采用 NCHW

![Slide 68：原地深度卷积的计算形态与 NCHW 数据排布选择](/assets/slides/lec11/slide-68.jpg)

- **核心策略**：
  - TinyEngine 采用**原地深度卷积**（in-place depth-wise convolution）；
  - 也就是说，系统逐通道读取输入激活并按 **NCHW 序列**执行深度卷积（配合单通道 `Temp buffer`）；
  - 对于深度卷积，**NCHW** 比 NHWC 具备更好的数据局部性，因为每个卷积核都在单个通道的 2D 空间平面内连续滑窗扫描。
- **图示拆解**：
  - 左侧输入激活（$H=3, W=3, C=10$，编号 `000..089`）逐通道送入灰色 `Temp buffer`；
  - 中部权重为 $C = 10$ 个相互独立的 2D 空间卷积核（绿、红、灰、蓝等色块分别对应各通道）；
  - 右侧生成对应通道的输出激活。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]。

### Slide 69 · 深度卷积访存序列对比：NHWC 跳跃 vs. NCHW 连续

![Slide 69：深度卷积在 NHWC 与 NCHW 排布下的内存访问轨迹对比](/assets/slides/lec11/slide-69.jpg)

本页对照展示深度卷积在 **NHWC** 与 **NCHW** 排布下的线性内存访问轨迹（色块颜色对应不同通道：绿=通道 0、红=通道 1、灰=通道 8、蓝=通道 9）：

- **NHWC 排布**（上条内存序列）：
  - 不同通道交错存储：`000(绿), 009(红), ..., 072(灰), 081(蓝), ..., 001(绿), 010(红), ..., 073(灰), 082(蓝), ..., 002(绿), 011(红), ...`；
  - 逐通道执行深度卷积时，为了扫描绿通道的 `000 -> 001 -> 002 -> ...`，红箭头必须以步长 $C = 10$ 跨越其他所有通道，算完通道 0 后又折返扫描红通道 `009 -> 010 -> 011 -> ...`，跳跃严重、局部性极差。
- **NCHW 排布**（下条内存序列）：
  - 同一通道的所有空间像素在内存中连续排布：`000, 001, 002, ...`（全绿）紧接 `009, 010, 011, ...`（全红）直至 `087, 088, 089`（全蓝）；
  - 逐通道执行原地深度卷积时，红箭头沿线性内存地址**连续顺滑前移**，既实现了最佳空间局部性，又天然匹配单通道临时缓冲区的原地写回机制。
- **参考文献**：*MCUNet* [Lin et al., NeurIPS 2020]；*On-Device Training Under 256KB Memory* [Lin et al., NeurIPS 2022]。

### Slide 70 · 推理优化总览：聚焦 Winograd 卷积

![Slide 70：推理优化路线图——Winograd 卷积](/assets/slides/lec11/slide-70.jpg)

本页高亮推理优化的第四个主题 —— **Winograd 卷积**：

- Im2col 卷积：重排输入数据以直接复用矩阵乘法内核。
- 原地深度卷积：复用输入缓冲区以降低峰值 SRAM 内存。
- 逐点卷积用 NHWC，深度卷积用 NCHW：针对不同卷积选用合适数据排布。
- **Winograd 卷积**（Winograd convolution，**本节焦点**）：通过减少乘法次数大幅提升卷积计算速度。
- **参考来源**：*Parallel computing tutorial*。

### Slide 71 · Winograd 卷积引入（1/4）：直接卷积计算输出 r₀

![Slide 71：直接 3x3 卷积计算 2x2 输出块——第 1 个输出 r0](/assets/slides/lec11/slide-71.jpg)

本页（至 Slide 74）以 $3 \times 3$ 卷积核在 $4 \times 4$ 输入窗口（$k_0 \sim k_{15}$，跨 $C$ 个输入通道）上生成 $2 \times 2$ 输出块（$r_0, r_1, r_2, r_3$）为例，逐步呈现直接卷积的重叠滑动与乘加量：

- **直接卷积的总计算量**：生成 4 个输出元素共需 **$9 \times C \times 4 = 36C$ 次乘加运算（MACs）**。
- **本页窗口位置（计算 $r_0$）**：红色虚线框框选输入张量左上角 $3 \times 3$ 区域 $\{k_0, k_1, k_2, k_4, k_5, k_6, k_8, k_9, k_{10}\}$，与 $3 \times 3 \times C$ 卷积核 $\{w_0 \sim w_8\}$ 逐元素相乘累加，得到输出张量的 **$r_0$**（需 $9C$ 次 MACs）。
- **参考来源**：*Even Faster CNNs: Exploring the New Class of Winograd Algorithms*, a Presentation from Arm。

### Slide 72 · Winograd 卷积引入（2/4）：直接卷积计算输出 r₁

![Slide 72：直接 3x3 卷积计算 2x2 输出块——第 2 个输出 r1](/assets/slides/lec11/slide-72.jpg)

- **直接卷积需求**：生成 4 个输出共需 $9 \times C \times 4$ 次 MACs。
- **本页窗口位置（计算 $r_1$）**：红色虚线框向右滑动一格，框选右上角 $3 \times 3$ 区域 $\{k_1, k_2, k_3, k_5, k_6, k_7, k_9, k_{10}, k_{11}\}$，与 $3 \times 3 \times C$ 卷积核 $\{w_0 \sim w_8\}$ 卷积得到 **$r_1$**（再耗 $9C$ 次 MACs）。注意其中 $k_1, k_2, k_5, k_6, k_9, k_{10}$ 与计算 $r_0$ 时高度重叠。
- **参考来源**：*Even Faster CNNs: Exploring the New Class of Winograd Algorithms*, a Presentation from Arm。

### Slide 73 · Winograd 卷积引入（3/4）：直接卷积计算输出 r₂

![Slide 73：直接 3x3 卷积计算 2x2 输出块——第 3 个输出 r2](/assets/slides/lec11/slide-73.jpg)

- **直接卷积需求**：生成 4 个输出共需 $9 \times C \times 4$ 次 MACs。
- **本页窗口位置（计算 $r_2$）**：红色虚线框移至左下角 $3 \times 3$ 区域 $\{k_4, k_5, k_6, k_8, k_9, k_{10}, k_{12}, k_{13}, k_{14}\}$，与 $3 \times 3 \times C$ 卷积核卷积得到 **$r_2$**（再耗 $9C$ 次 MACs）。
- **参考来源**：*Even Faster CNNs: Exploring the New Class of Winograd Algorithms*, a Presentation from Arm。

### Slide 74 · Winograd 卷积引入（4/4）：直接卷积计算输出 r₃

![Slide 74：直接 3x3 卷积计算 2x2 输出块——第 4 个输出 r3](/assets/slides/lec11/slide-74.jpg)

- **直接卷积需求**：生成 4 个输出共需 $9 \times C \times 4$ 次 MACs。
- **本页窗口位置（计算 $r_3$）**：红色虚线框移至右下角 $3 \times 3$ 区域 $\{k_5, k_6, k_7, k_9, k_{10}, k_{11}, k_{13}, k_{14}, k_{15}\}$，与 $3 \times 3 \times C$ 卷积核卷积得到 **$r_3$**（再耗 $9C$ 次 MACs）。
- 四步合计消耗 $9 \times C \times 4 = 36C$ 次 MACs，且四个窗口之间存在大量共享输入元素，为 Winograd 代数化简提供了空间。
- **参考来源**：*Even Faster CNNs: Exploring the New Class of Winograd Algorithms*, a Presentation from Arm。

### Slide 75 · Winograd 卷积计算流水线：乘加量降低 2.25 倍

![Slide 75：Winograd 卷积四阶段计算流程与 2.25 倍 MAC 缩减](/assets/slides/lec11/slide-75.jpg)

- **计算量对比**：
  - 直接卷积计算 4 个输出需要 **$9 \times C \times 4 = 36C$ 次 MACs**；
  - Winograd 卷积（$F(2 \times 2, 3 \times 3)$）计算同样的 4 个输出仅需 **$16 \times C$ 次 MACs** $\to$ 乘加次数减少至原来的 $\frac{16}{36}$，即 **2.25× 更少的 MACs**（2.25× fewer MACs）！
- **四阶段流程解析**（流程图自左向右）：
  1. **数据变换**（Data Transform）：将 $4 \times 4 \times C$ 输入激活块（$k_0 \sim k_{15}$）在线变换为 $4 \times 4 \times C$ 的变换域输入（Transformed input）；
  2. **卷积核变换**（Filter Transform, Offline）：将 $3 \times 3 \times C$ 卷积核（$w_0 \sim w_8$）**离线预先变换**为 $4 \times 4 \times C$ 的变换域权重（Transformed filter），推理阶段零开销；
  3. **逐元素相乘并沿通道求和**（Point-wise Multiplication + $\sum \text{over } C$）：在变换域中对两个 $4 \times 4 \times C$ 张量做逐点乘法并在通道维度 $C$ 上累加（共仅需 $16 \times C$ 次 MACs），得到单个 $4 \times 4$ 中间输出（Intermediate output）；
  4. **输出逆变换**（Output transform）：将 $4 \times 4$ 中间输出变换回空间域，直接得到最终的 $2 \times 2$ 输出张量（Output tensor）。
- **参考来源**：*Fast Algorithms for Convolutional Neural Networks*（Lavin & Gray, CVPR 2016）。

### Slide 76 · Winograd 卷积数学公式与 3×3 变换矩阵

![Slide 76：Winograd 3x3 卷积完整矩阵公式与变换常数矩阵](/assets/slides/lec11/slide-76.jpg)

本页给出 $F(2 \times 2, 3 \times 3)$ Winograd 卷积的完整矩阵表达式及所有常系数变换矩阵（右上角附 Slide 75 流水线缩略图对应）：

- **核心计算公式**：

$$Y = A^T \Big[ \big[ G g G^T \big] \odot \big[ B^T d B \big] \Big] A$$

  其中 $\odot$ 表示 Hadamard 逐元素乘积：
  - **卷积核变换**（Filter Transform，离线 Offline）：$G g G^T$，作用于 $3 \times 3$ 卷积核 $g$（$w_0 \sim w_8$），输出 $4 \times 4$ 变换域权重；
  - **数据变换**（Data Transform，在线 Online）：$B^T d B$，作用于 $4 \times 4$ 输入块 $d$（$k_0 \sim k_{15}$），输出 $4 \times 4$ 变换域输入；
  - **输出变换**（Output Transform，在线 Online）：左乘 $A^T$、右乘 $A$，将 $4 \times 4$ 逐点乘积结果映射回 $2 \times 2$ 输出张量 $Y$。

- **各变换矩阵具体数值**（所有系数均为 $0, \pm 1, \pm \frac{1}{2}$，变换阶段仅涉及极简加减法与移位，几乎不增加乘法开销）：

$$A^T = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 0 & 1 & -1 & -1 \end{bmatrix}$$

$$G = \begin{bmatrix} 1 & 0 & 0 \\ 1/2 & 1/2 & 1/2 \\ 1/2 & -1/2 & 1/2 \\ 0 & 0 & 1 \end{bmatrix}, \quad G^T = \begin{bmatrix} 1 & 1/2 & 1/2 & 0 \\ 0 & 1/2 & -1/2 & 0 \\ 0 & 1/2 & 1/2 & 1 \end{bmatrix}$$

$$B^T = \begin{bmatrix} 1 & 0 & -1 & 0 \\ 0 & 1 & 1 & 0 \\ 0 & -1 & 1 & 0 \\ 0 & 1 & 0 & -1 \end{bmatrix}, \quad B = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & -1 & 1 \\ -1 & 1 & 1 & 0 \\ 0 & 0 & 0 & -1 \end{bmatrix}$$

- **参考来源**：*Fast Algorithms for Convolutional Neural Networks*。

---

## 八、开源生态、实验任务与本讲总结

### Slide 77 · 欢迎试用 TinyEngine 与 TinyChatEngine

![Slide 77：MIT HAN Lab 开源仓库 TinyChatEngine 与 TinyEngine 展示](/assets/slides/lec11/slide-77.jpg)

本页展示 MIT HAN Lab 开源的两大端侧高效推理引擎项目主页与实机演示：

- **左图**：`mit-han-lab/TinyChatEngine`（端侧大语言模型推理库，On-Device LLM Inference Library）：
  - 面向笔记本电脑、汽车、机器人等边缘设备提供本地化 Copilot 服务（编程、办公、智能回复），保障低延迟响应与本地数据隐私；
  - 结合大语言模型压缩技术 **SmoothQuant** 与 **AWQ**（Activation-aware Weight Quantization），并与 TinyChatEngine 推理内核协同设计以高效运行低精度量化模型；
  - 底部配图为在 NVIDIA GeForce RTX 4070 笔记本上以 INT4 精度本地运行 `LLaMA_7B_2_chat` 生成 C 语言冒泡排序代码的终端演示。
- **右图**：`mit-han-lab/tinyengine`（微控制器高能效神经网络推理库）：
  - MCUNet 框架的官方推理引擎实现（与 **TinyNAS** 协同设计，涵盖 MCUNetV1、MCUNetV2、MCUNetV3），通过算法-系统协同优化严格适配微控制器极端紧缩的 SRAM/Flash 预算；
  - 底部展示三大 MCU 实机视觉演示：**行人检测**（Person Detection）、**视觉唤醒词**（Visual Wake Words）与**人脸/口罩检测**（Face/Mask Detection）。
- **页面链接**：Link to TinyChatEngine、link to TinyEngine。

### Slide 78 · 课程实验 Lab 4/5：量化与部署大语言模型

![Slide 78：Lab 4/5 实验目标与 TinyChatEngine 本地运行 LLaMA2-7B 终端输出](/assets/slides/lec11/slide-78.jpg)

本页介绍课程实战实验 **Lab 4/5 —— Quantize & Deploy LLM** 的四大任务：

1. 使用 **AWQ** 将大语言模型量化至 **4-bit**；
2. 使用 **TinyLLMEngine** 部署大语言模型，并在个人电脑上运行本地聊天机器人（local chatbot）；
3. 亲手实现本讲涵盖的底层并行优化技术（**循环展开/循环重排、SIMD、多线程**）；
4. 量化评估不同优化技术在端侧推理延迟上带来的实际提升。

- **底部终端实测截图详情**：
  - 引擎与模型：`TinyChatEngine by MIT HAN Lab`（`https://github.com/mit-han-lab/TinyChatEngine`），加载 `LLaMA2_7B_chat`（经 4-bit AWQ 量化，`https://github.com/mit-han-lab/llm-awq`）；
  - 交互示例：用户输入 `tell me 3 attractions in Boston.`，模型流畅生成波士顿三大景点推荐（Freedom Trail、Fenway Park、Museum of Fine Arts）；
  - **实测端侧推理指标**：总耗时 `13.4 s`，平均每 token 延迟 `62.7 ms/token`，生成吞吐 **`15.9 token/s`**（共输出 `213 tokens`）。右侧配笔记本电脑、羊驼（LLaMA）与本地聊天机器人交互图标。

### Slide 79 · 本讲总结

![Slide 79：第 11 讲核心知识点总结](/assets/slides/lec11/slide-79.jpg)

本讲全面回顾了从边缘微控制器约束到软硬件底层优化的完整技术栈：

1. **微控制器的定义与重要性**：了解微控制器的硬件构成及其在无处不在的边缘智能场景中的关键地位。
2. **边缘设备部署神经网络的关键制约因素**：
   - 极端受限的内存与计算资源；
   - 神经网络张量的数据排布与存储格式。
3. **核心系统与算子优化技术**：
   - 并行计算技术：**循环优化**（循环重排、循环分块、循环展开）、**多线程**（Pthreads、OpenMP）、**SIMD 编程**（SSE、NEON）、**CUDA 与 Tensor Core 编程**；
   - 推理算子与内存优化：**Im2col 卷积**（及隐式 GEMM）、**原地深度卷积**、**逐点卷积采用 NHWC 与深度卷积采用 NCHW**，以及 **Winograd 卷积**。
- **右侧配图**：上方展示微控制器板卡与**视觉唤醒词**（Visual wake word：区分 `(a) 'Person'` 与 `(b) 'Not-person'`）端侧视觉应用；下方展示**本地聊天机器人**（Local chatbot）端侧大语言模型应用，呼应 TinyEngine 与 TinyChatEngine 两大落地方向。
