本讲对应 MIT 6.5940（Fall 2026）第 11 讲 **TinyEngine and Parallel Processing**（主讲：韩松教授 / MIT HAN Lab，共 79 页讲义）。课程围绕**边缘与微控制器（MCU）上的神经网络部署**展开，系统串联了三大主题：边缘 AI 与微控制器的硬件约束、面向 CPU/GPU 的底层并行计算优化技术（循环重排、分块、展开、SIMD、多线程与 CUDA/Tensor Core），以及 TinyEngine 推理引擎的核心算子与内存优化方法（Im2col 与隐式 GEMM、原地深度卷积、NHWC/NCHW 数据排布选择与 Winograd 卷积）。

---

## 本讲学习路线图（Slides 1–2）

本讲旨在回答“如何将神经网络高效部署到资源受限的边缘设备（尤其是微控制器）上”，具体涵盖以下三部分内容：

1. **边缘 AI 及其重要性（Introduction to Edge AI）**：
   - 微控制器（Microcontroller, MCU）的关键特征与硬件组成；
   - 在微控制器上部署神经网络的核心挑战。
2. **并行计算技术（Parallel Computing Techniques）**：
   - 循环优化（Loop Reordering、Loop Tiling、Loop Unrolling）、SIMD 向量化编程、多线程（Pthreads / OpenMP）与 CUDA / Tensor Core 编程。
3. **推理阶段算子与内存优化（Inference Optimizations）**：
   - Im2col 卷积、原地深度卷积（In-place Depth-wise Convolution）、针对不同卷积类型的数据排布选择（NHWC / NCHW）以及 Winograd 快速卷积。

---

## 一、边缘 AI 导论与硬件资源约束（Slides 3–7）

### 1.1 无处不在的边缘设备（Slide 4）

边缘计算设备已深度渗透至日常生产与生活的各个角落，涵盖智能手机、汽车电子、机器人、办公设备、医疗器械、移动无线电收发器、自动售货机与各类智能家电，支撑起**智慧零售（Smart Retail）**、**个性化医疗（Personalized Healthcare）**、**精准农业（Precision Agriculture）**与**智能家居（Smart Home）**等核心应用场景。

### 1.2 核心挑战：跨越数个数量级的资源鸿沟（Slides 5–6）

从云端 AI 到移动端 AI，再到微控制器级 Tiny AI，硬件的内存容量、存储空间与算力呈现出剧烈的断崖式下降：

![Slide 5：云端 AI（NVIDIA H100）、移动端 AI（Apple M2 Ultra、Qualcomm Snapdragon 8 Gen 2）与微型 AI（STM32F746NG MCU）在内存、存储与算力上的跨数量级对比](/assets/images/lec11_s05.png)

| 计算层级 | 代表硬件 | 内存（Memory） | 存储（Storage） | 峰值算力（Computing Power） |
| :--- | :--- | :--- | :--- | :--- |
| **Cloud AI** | NVIDIA H100 | 80 GB | ~TB / PB | 1,979 TOPS |
| **Mobile AI（桌面/笔电）** | Apple M2 Ultra | 64–192 GB | ~GB / TB | 31.6 TOPS |
| **Mobile AI（手机）** | Qualcomm Snapdragon 8 Gen 2 | 8–24 GB | ~GB | 36 TOPS |
| **Tiny AI（微控制器）** | STM32F746NG | **320 KB** | **1 MB** | **462 MOPS** |

进一步将基于 Arm Cortex-M7 内核的 **STM32F746 MCU** 与 **Apple MacBook Pro（M1 Ultra）** 的硬件微架构参数逐项对比（Slide 6），可见两者在存储与内存容量上的差距高达 **21 万倍至 840 万倍**，且 MCU 既无独立 GPU/NPU，也没有操作系统（Bare-metal 裸机运行）：

| 硬件指标 | STM32F746 MCU（Arm Cortex-M7） | Apple MacBook Pro（M1 Ultra） | 差距倍数 |
| :--- | :--- | :--- | :--- |
| CPU 核心数 | 1 | 20 | 20× |
| 最大 CPU 主频 | 216 MHz | 3,200 MHz | 15× |
| GPU 核心数 | N/A | 64 | — |
| 神经网络引擎核心数 | N/A | 32 | — |
| L1 缓存容量 | 8 KB | 320 KB | 40× |
| L2 缓存容量 | N/A | 48 MB | — |
| L3 缓存容量 | N/A | 96 MB | — |
| 内存容量（SRAM / DRAM） | **320 KB** | **64 GB** | **210,000×** |
| 存储容量（Flash / SSD） | **1 MB** | **8 TB** | **8,400,000×** |
| 操作系统 | N/A（裸机） | macOS | — |

### 1.3 现代计算平台的存储层次（Slide 7）

以典型笔记本/个人电脑为例，存储器遵循“**容量越大、速度越慢、单位成本越低（Larger, Slower, Cheaper）**”的金字塔层次：

| 存储层级 | 典型容量 | 访问延迟 | 相对延迟倍数 |
| :--- | :--- | :--- | :--- |
| **L1 Cache** | 320 KB | 0.5 ns | 1× |
| **L2 Cache** | 48 MB | 7 ns | 14× L1 |
| **主存（DRAM）** | 64 GB | 100 ns | 14× L2，200× L1 |
| **外存（Storage）** | 8 TB | 1 ms<d-footnote>注：原版 Slide 7 表格中将最底层 Storage 延迟标注为 `1ms`，同时其右侧标注了相对比例 `10x DRAM, 140x L2, 2000x L1`（按数值比例推算对应 $1\,\mu\text{s} = 1000\,\text{ns}$ 级 NVMe/极速缓存访问，而传统闪存/磁盘随机访问在 $0.1\text{--}1\,\text{ms}$ 量级）。此处完整保留讲义原貌并作量级说明。</d-footnote> | 10× DRAM，140× L2，2000× L1 |

正因越低层存储器的访问延迟越高（数据搬运远比算术运算昂贵），**最大化缓存局部性、减少缓存缺失（Cache Miss）**成为高性能计算与端侧推理优化的第一原则。

---

## 二、并行计算技术（Slides 8–52）

为了提升计算速度并降低访存开销，本节依次剖析四大核心并行计算技术（Slides 9, 13, 21, 25, 31, 38）：

- **循环优化（Loop Optimization）**：提升数据局部性并降低循环分支开销，包括循环重排（Reordering）、循环分块（Tiling）与循环展开（Unrolling）；
- **SIMD 编程（Single Instruction, Multiple Data）**：单指令同时对多个数据元素执行相同运算；
- **多线程（Multithreading）**：在单进程内利用多核 CPU 并发执行多个线程；
- **CUDA 编程（CUDA Programming）**：利用 GPU 的高吞吐计算引擎与 Tensor Core 加速矩阵计算。

---

### 2.1 循环重排（Loop Reordering，Slides 10–12）

在现代 CPU 中，内存以**缓存行（Cache Line）**为单位批量载入缓存，一次缓存缺失（Cache Miss）的数据搬运开销远高于浮点乘加。考虑行主序（Row-Major Order）存储的 $N \times N$ 矩阵乘法 $C = A \times B$：

- **朴素循环顺序 $(i, j, k)$**：
  ```python
  for i in range(0, N):
      for j in range(0, N):
          for k in range(0, N):
              C[i][j] += A[i][k] * B[k][j]
  ```
  在最内层循环随 `k` 递增时，`A[i][k]` 沿行连续访问（良好空间局部性），但 `B[k][j]` 沿列跳跃访问（相邻迭代地址跨步为 $N$ 个元素），导致**极差的数据局部性**与频繁的缓存缺失。

- **重排循环顺序 $(i, k, j)$**：
  ```python
  for i in range(0, N):
      for k in range(0, N):
          for j in range(0, N):
              C[i][j] += A[i][k] * B[k][j]
  ```
  将 `k` 移到外层、`j` 置于最内层后：`A[i][k]` 在整个内层 `j` 循环中保持不变（可缓存在寄存器中），而 `B[k][j]` 与 `C[i][j]` 均沿行连续访问，大幅提升了缓存行利用率。

**实测代码与加速效果（Slide 12，Intel Xeon 4114）**：

```cpp
// 未经循环重排的朴素实现 (i, j, k)
void MatmulOperator::naive_mat_mul(const struct matmul_params *params) {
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

// 经循环重排后的实现 (i, k, j) —— 在 Intel Xeon 4114 上获得 12x 加速
void MatmulOperator::mat_mul_reordering(const struct matmul_params *params) {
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

仅通过调换两层循环顺序，就在 Intel Xeon 4114 上实现了 **12× 加速**。

---

### 2.2 循环分块（Loop Tiling，Slides 14–20）

即使采用了 `(i, k, j)` 顺序，当矩阵规模远大于缓存容量时（例如整个 $B$ 矩阵远超 L1/L2 Cache），外层 `i` 进入下一行之前，早前载入缓存的 $B$ 元素已被逐出（Evicted），导致复用失败、缓存缺失飙升。

**循环分块（Tiling / Blocking）**通过切分循环迭代空间，使当前块内访问的工作集完全驻留在缓存中直到复用完毕（Slides 15–18）：

1. **未分块 `(i, k, j)`**：每次复用 $B$ 之前需遍历的 $B$ 元素数量为 $N^2$。
2. **仅对 `j` 维分块（步长 $T_j = \text{TILE\_SIZE}$）**：
   ```python
   Tj = TILE_SIZE
   for j_t in range(0, N, Tj):
       for i in range(0, N):
           for k in range(0, N):
               for j in range(j_t, j_t + Tj):
                   C[i][j] += A[i][k] * B[k][j]
   ```
   $B$ 的工作集元素数从 $N^2$ 降至 $N \times \text{TILE\_SIZE}$。
3. **同时对 `k` 和 `j` 维分块（$T_j = T_k = \text{TILE\_SIZE}$）**：
   ```python
   Tj = Tk = TILE_SIZE
   for k_t in range(0, N, Tk):
       for j_t in range(0, N, Tj):
           for i in range(0, N):
               for k in range(k_t, k_t + Tk):
                   for j in range(j_t, j_t + Tj):
                       C[i][j] += A[i][k] * B[k][j]
   ```
   $B$ 的工作集进一步从 $N \times \text{TILE\_SIZE}$ 降至 $\text{TILE\_SIZE}^2$；$A$ 的工作集从 $N^2$ 降至 $N \times \text{TILE\_SIZE}$。
4. **对 `i, k, j` 三维全分块（$T_i = T_k = T_j = \text{TILE\_SIZE}$）**：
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
   此时在最内三层循环块中，$A$、$B$、$C$ 各自访问的元素数均由 $N^2$ 缩减为 $\text{TILE\_SIZE}^2$。只要根据缓存大小选取合适的 `TILE_SIZE`（使三个子块可共同装入缓存），即可大幅削减缓存缺失。

#### 多级分块（Multilevel Tiling，Slide 19）

当矩阵维数 $N$ 极大时，尽管最内层访问 $B$ 的 $\text{TILE\_SIZE}^2$ 个元素可驻留 L1 Cache，但沿 `j_t` 横向扫过整行子带时，L2 Cache 面临的 $B$ 工作集仍高达 $N \times \text{TILE\_SIZE}$。为此可针对 L1/L2 多级缓存嵌套分块：

```python
T2j = TILE2_SIZE
Tj = Tk = Ti = TILE_SIZE
for j_t2 in range(0, N, T2j):
    for i_t in range(0, N, Ti):
        for k_t in range(0, N, Tk):
            for j_t1 in range(j_t2, j_t2 + T2j, Tj):
                for i in range(i_t, i_t + Ti):
                    for k in range(k_t, k_t + Tk):
                        for j in range(j_t1, j_t1 + Tj):
                            C[i][j] += A[i][k] * B[k][j]
```

由此，每个内层子块（$\text{TILE\_SIZE}^2$）驻留 **L1 Cache**，而外层条带块（$\text{TILE2\_SIZE} \times \text{TILE\_SIZE}$）驻留 **L2 Cache**。

**实测代码与加速效果（Slide 20，Intel Xeon 4114）**：

```cpp
#define BLK_SIZE 32
void MatmulOperator::mat_mul_tiling(const struct matmul_params *params) {
    int i, j, k, ti, tk, tj;
    // ... Get A[][], B[][], C[][] from params
    for (ti = 0; ti < C->row; ti += BLK_SIZE) { // Tile i by BLK_SIZE
        for (tk = 0; tk < A->column; tk += BLK_SIZE) {
            for (tj = 0; tj < C->column; tj += BLK_SIZE) {
                for (i = ti; i < ti + BLK_SIZE; i++) {
                    for (k = tk; k < tk + BLK_SIZE; k++) {
                        float Aik = data_A[i * A->column + k];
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

相比朴素实现，三维循环分块（`BLK_SIZE = 32`）在 Intel Xeon 4114 上实现了 **19× 加速**。

---

### 2.3 循环展开（Loop Unrolling，Slides 22–24）

除了访存开销，循环本身还带来显著的**控制开销（Loop Control Overheads）**：
- 索引变量与指针的算术递增运算（如 `i, j, k`）；
- 循环终止条件比较（如 `k < N`）；
- 条件跳转与分支预测开销。

**循环展开**通过将循环体复制多份并增大迭代步长来分摊上述控制开销（代价是增大生成代码的二进制体积，即在**代码体积与控制开销之间权衡**）。例如将 `k` 维展开 4 倍（Slide 23）：

```python
# 展开前：指针算术 N^3 次，循环判断 N^3 次，最内层代码体积 1x
for i in range(0, N):
    for j in range(0, N):
        for k in range(0, N):
            C[i][j] += A[i][k] * B[k][j]

# k 维 4 倍展开：指针算术降至 1/4 N^3，循环判断降至 1/4 N^3，最内层代码体积增至 4x
for i in range(0, N):
    for j in range(0, N):
        for k in range(0, N, 4): # step 1 -> 4
            C[i][j] += A[i][k]   * B[k][j]
            C[i][j] += A[i][k+1] * B[k+1][j]
            C[i][j] += A[i][k+2] * B[k+2][j]
            C[i][j] += A[i][k+3] * B[k+3][j]
```

**实测代码与加速效果（Slide 24，Intel Xeon 4114）**：

```cpp
void MatmulOperator::mat_mul_unrolling(const struct matmul_params *params) {
    int i, j, k;
    // ... Get A[][], B[][], C[][] from params
    for (i = 0; i < C->row; i++) {
        for (j = 0; j < C->column; j += 8) { // unroll j by 8
            float acc[8] = {0};
            for (k = 0; k < A->column; k += 4) { // unroll k by 4
                acc[0] += A[i][k]   * B[k][j];
                acc[0] += A[i][k+1] * B[k+1][j];
                acc[0] += A[i][k+2] * B[k+2][j];
                acc[0] += A[i][k+3] * B[k+3][j];
                acc[1] += A[i][k]   * B[k][j+1];
                acc[1] += A[i][k+1] * B[k+1][j+1];
                acc[1] += A[i][k+2] * B[k+2][j+1];
                acc[1] += A[i][k+3] * B[k+3][j+1];
                // ... acc[2] .. acc[7]
            }
            C[i][j]   = acc[0];
            C[i][j+1] = acc[1];
            // ...
        }
    }
}
```

仅应用 `j` 维 8× 与 `k` 维 4× 循环展开，在 Intel Xeon 4114 上即比朴素实现获得 **2.85× 加速**。

---

### 2.4 指令集架构与 SIMD 编程（Slides 26–30）

#### 指令集架构（ISA）与 CISC vs RISC（Slides 26–27）

**指令集架构（Instruction Set Architecture, ISA）**是软件与硬件之间的契约接口，属于计算机抽象模型的一部分，定义了软件如何控制 CPU，同时规定了处理器“能做什么”以及“如何完成”，也是用户与底层硬件交互的唯一途径。典型基础指令包括 `ADD`（加法）、`COMPARE`（比较）、`JUMP`（无条件跳转）、`JUMP IF`（条件跳转）、`LOAD`（从 RAM 加载至 CPU）、`STORE`（从 CPU 写回 RAM）及 `IN/OUT`（外设 I/O）。

![Slide 26：指令集架构（ISA）作为软硬件接口的核心定义、典型基础指令示例，以及主流处理器架构代表（Apple M2、Intel Skylake、AMD Ryzen、RISC-V）](/assets/images/lec11_s26.png)

主流 ISA 分为两大阵营（Slide 27）：
- **CISC（复杂指令集，Complex Instruction Set Computer）**：包含大量专用复杂指令（其中部分在常规程序中较少用到），典型代表为 **Intel x86**。执行 `C = A + B` 可能只需 1 条指令：`add a, b, c`。
- **RISC（精简指令集，Reduced Instruction Set Computer）**：只高效实现最常用的基础指令（不常用操作通过子程序组合完成），严格遵循 Load-Store 架构，典型代表为 **Arm** 与 **RISC-V**。执行 `C = A + B` 需 4 条指令：
  `load a, reg1;` → `load b, reg2;` → `add reg1 + reg2 = reg3;` → `store reg3, c;`。

#### SIMD 向量化编程（Slides 28–30）

**SIMD（Single Instruction, Multiple Data，单指令多数据）**利用处理器内部的**向量寄存器（Vector Registers）**与**向量运算单元（Vector Operations）**，一条指令同时对多个数据元素执行相同算术或逻辑操作，充分发掘数据级并行（DLP），显著提升吞吐量并降低每操作能耗。

对比标量（SISD）与 128-bit SIMD：
- **SISD**：单条指令处理 1 对 32-bit 浮点数（`a * b`），矩阵乘法需 $N^3$ 次标量乘加；
- **128-bit SIMD**：单条指令打包处理 4 对 32-bit 浮点数（`[a0, a1, a2, a3] * [b0, b1, b2, b3]`），算术指令数缩减为 $N^3 / 4$。

两大主流平台的 128-bit 浮点 SIMD 内建函数（Intrinsics）命名规则（Slide 29）：
- **x86 SSE**：`_mm_load_ps` / `_mm_mul_ps` / `_mm_add_ps`（`mm` = multimedia，`load/mul/add` = 算子类型，`ps` = packed single-precision 打包单精度浮点）；
- **ARM NEON**：`vld1q_f32` / `vmulq_f32` / `vaddq_f32`（`v` = vector，`ld/mul/add` = 算子类型，`1` = 向量数量，`q` = quadword 128 位四字）。

```python
# SISD 标量点积
for k in range(0, N):
    C += A[k] * B[k]

# x86 SSE (每次处理 4 个 FP32)
for k in range(0, N / 4):
    C += _mm_mul_ps(_mm_load_ps(A[k * 4]), _mm_load_ps(B[k * 4]))

# ARM NEON (每次处理 4 个 FP32)
for k in range(0, N / 4):
    C += vmulq_f32(vld1q_f32(A[k * 4]), vld1q_f32(B[k * 4]))
```

**x86 SSE 与 ARM NEON 矩阵乘法完整实现（Slide 30）**：为使向量加载指令连续读取 `B` 的列元素，先在 `preprocessing()` 中将 $B$ 转置为 `transpose_tmp`：

```cpp
// === x86 SSE Intrinsics ===
preprocessing(); // Initialize A, B, C and transpose B as transpose_tmp
for (i = 0; i < C->row; i++)
    for (j = 0; j < C->column; j++) {
        float accumulators[4] = {0, 0, 0, 0};
        __m128 *acc = (__m128*)accumulators; // initialize four 32-bit accumulators
        for (k = 0; k < A->column; k += 4) {
            // val[0:4] = A[i][k:k+4] * transpose_tmp[j][k:k+4]
            __m128 val = _mm_mul_ps(_mm_load_ps(&A[i][k]), _mm_load_ps(&transpose_tmp[j][k]));
            // accumulators[0:4] = accumulators[0:4] + val[0:4]
            *acc = _mm_add_ps(*acc, val);
        }
        c[i][j] = accumulators[0] + accumulators[1] + accumulators[2] + accumulators[3];
    }

// === ARM NEON Intrinsics ===
preprocessing(); // Initialize A, B, C and transpose B as transpose_tmp
for (i = 0; i < C->row; i++)
    for (j = 0; j < C->column; j++) {
        float accumulators[4] = {0, 0, 0, 0};
        float32x4_t *acc = (float32x4_t*)accumulators; // initialize four 32-bit accumulators
        for (k = 0; k < A->column; k += 4) {
            // val[0:4] = A[i][k:k+4] * transpose_tmp[j][k:k+4]
            float32x4_t val = vmulq_f32(vld1q_f32(&A[i][k]), vld1q_f32(&transpose_tmp[j][k]));
            // accumulators[0:4] = accumulators[0:4] + val[0:4]
            *acc = vaddq_f32(*acc, val);
        }
        c[i][j] = accumulators[0] + accumulators[1] + accumulators[2] + accumulators[3];
    }
```

---

### 2.5 多线程共享内存编程（Multithreading，Slides 32–37）

**多线程（Multithreading）**是指在单个进程内并发执行多个线程。线程是程序执行的最小单元，同一进程内的线程共享地址空间与系统资源，但各自拥有独立的栈（Stack）与程序计数器（Program Counter, PC），可调度到多个 CPU 核心上并行执行（Slide 32）。

多线程编程带来四大核心优势（Slide 33）：
1. **性能提升（Improved Performance）**：多核同时执行任务，缩短整体运行时间；
2. **高响应性（Responsiveness）**：后台计算不阻塞用户输入与交互；
3. **资源高效利用（Resource Utilization）**：共享内存空间，避免创建多进程的昂贵开销；
4. **程序结构简化（Simplified Program Structure）**：将复杂任务自然拆分为更小的独立子任务。

主流共享内存多线程编程接口包括 **Pthreads**（POSIX 线程 C 语言库）与 **OpenMP**（面向 C/C++/Fortran 的编译制导共享内存并行 API）：

![Slide 34：共享内存多线程编程的两大标准接口——Pthreads（POSIX 线程库）与 OpenMP（基于编译制导的共享内存并行 API）](/assets/images/lec11_s34.png)

#### 方式一：Pthreads 显式线程切分（Slide 35）

按行将矩阵 $A$ 与输出矩阵 $C$ 均匀切分给 `NUM_THREADS` 个线程，每个线程仅计算 `[start_row, end_row)` 范围内的输出行：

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

在 Intel Xeon 4114 上，仅启用 4 线程朴素多线程即实现 **4.1× 加速**。

#### 方式二：OpenMP 编译制导并行（Slides 36–37）

**OpenMP（Open Multi-Processing）**具备跨平台可移植性、易于集成至既有串行代码以及随核心数良好扩展的特性。常用编译制导（Compiler Directives）与运行库函数包括：
- 并行区域与任务切分：`#pragma omp parallel`、`#pragma omp for`、`#pragma omp sections`；
- 线程管理与同步：`#pragma omp single`、`#pragma omp critical`、`#pragma omp barrier`，以及 `omp_set_num_threads()`、`omp_get_num_threads()` 等。

使用 OpenMP 实现同等多线程矩阵乘法，只需在最外层循环前加一行 `#pragma omp parallel for`，代码远比 Pthreads 简洁：

```cpp
int main() {
    const int N = 100;  // Size of matrix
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

---

### 2.6 CUDA 编程与 Tensor Core（Slides 39–52）

GPU 提供远超 CPU 的指令吞吐量与显存带宽。**CUDA** 由 NVIDIA 于 2006 年推出，是一种类 C 语言的通用并行计算平台与编程模型，直接面向 GPU 并行计算引擎（Slide 39）。

#### CUDA 线程层次与编程模型（Slides 40–41）

CUDA 将海量线程组织为 **Grid（线程网格） → Thread Block（线程块） → Thread（线程）**，线程 ID 最高支持三维（便于自然映射图像、张量等 $N$ 维数据）。CPU 端（Host）串行执行主控代码，通过 `<<<numBlocks, threadsPerBlock>>>` 语法批量发射（Bulk Launch）GPU 核函数（Kernel，`__global__`）：

```cuda
// === Host code runs on CPU: Serial execution ===
const int Nx = 12;
const int Ny = 6;
dim3 threadsPerBlock(4, 3);
dim3 numBlocks(Nx / threadsPerBlock.x, Ny / threadsPerBlock.y);
// assume A, B, C are allocated Nx x Ny float arrays
// this call will launch 72 CUDA threads: 6 thread blocks of 12 threads each
matrixAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);

// === Kernel code runs on CUDA device: Parallel execution ===
__global__ void matrixAdd(float A[Ny][Nx], float B[Ny][Nx], float C[Ny][Nx]) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    C[j][i] = A[j][i] + B[j][i];
}
```

每个线程依据自身在块内的坐标（`threadIdx`）与块在网格中的坐标（`blockIdx`）计算全局索引。

#### CUDA 内存模型（Slides 42–43）

1. **独立的 Host 与 Device 地址空间（Slide 42）**：CPU 无法直接解引用设备指针 `deviceA[i]`，必须通过 `cudaMalloc` 分配显存并调用 `cudaMemcpy` 在主机与设备间搬运数据：
   ```cuda
   float* A = new float[N]; // allocate buffer in host memory
   for (int i = 0; i < N; i++)
       A[i] = (float)i;
   int bytes = sizeof(float) * N;
   float* deviceA;
   cudaMalloc(&deviceA, bytes); // Allocate buffer in device address space
   cudaMemcpy(deviceA, A, bytes, cudaMemcpyHostToDevice);
   ```
2. **核函数可见的三级地址空间（Slide 43）**：
   - **线程私有内存（Per-thread private memory / Registers）**：仅单线程可读写，延迟最低；
   - **块内共享内存（Per-block shared memory）**：同一 Block 内所有线程可读写，片上高带宽、低延迟；
   - **设备全局内存（Device global memory / HBM）**：所有线程可读写，容量最大但访存延迟与开销最高。

#### 基于共享内存分块的 CUDA 矩阵乘法（Slide 44）

利用 `__shared__` 内存将 $A$、$B$ 的 `TILE_SIZE × TILE_SIZE` 子块协作加载至片上，并通过两次 `__syncthreads()` 同步（加载完成同步、乘加完成同步），大幅减少全局显存访问：

```cuda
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

相比 CPU 朴素实现，上述 CUDA 共享内存分块实现在 RTX 2080 Ti 上获得了 **94× 端到端加速**。

#### Tensor Core 编程与 MMA 内建指令（Slides 45–52）

普通的 **CUDA Core** 每时钟周期仅执行 1 次 FP32 或 2 次 FP16 乘加（MAC）；而专用矩阵引擎 **Tensor Core** 每周期可直接完成一整块矩阵乘加（Turing 架构为 $4\times 4\times 4$ FP16，Ampere 架构提升至 $8\times 4\times 8$ FP16），且原生支持 TF32、FP16、FP8、INT8 与结构化稀疏计算（Slide 45）：

| NVIDIA H100 计算单元与精度 | 峰值算力（TFLOPS / TOPS） | 相对 FP32 CUDA Core 倍率 |
| :--- | :--- | :--- |
| FP32（CUDA Core） | 67 | 1× |
| TF32（Tensor Core） | 989 | 14.8× |
| FP16（Tensor Core） | 1,979 | 29.5× |
| INT8 / FP8 / Sparse FP16（Tensor Core） | **3,958** | **~60×** |

在 RTX A6000 上针对 $N \times N \times N$ 矩阵乘法的实测曲线显示（Slide 46），当 $N$ 较大（如 $1024\text{--}16384$）时，Tensor Core 吞吐量比 CUDA Core **快 3.8×**。

**使用 $16\times 8\times 16$ MMA 指令拼装 $16\times 16\times 32$ 矩阵乘（Slides 47–52）**：

假设需计算 $C_{16\times 16} = A_{16\times 32} \times B_{32\times 16}$，而硬件 MMA 内建指令（Matrix Multiplication Intrinsics）粒度为 $16\times 8\times 16$：
1. **Step 1（操作数切块，Slide 47）**：将 $A$ 切为 2 个 $16\times 16$ 子块（`Tile 0`、`Tile 1`）；将 $B$ 切为 $2\times 2 = 4$ 个 $16\times 8$ 子块（上排 `Tile 0, Tile 1`，下排 `Tile 2, Tile 3`）；将输出 $C$ 切为 2 个 $16\times 8$ 子块（`Tile 0`、`Tile 1`）。
2. **Step 2（Slide 48）**：发射 `mma(A.Tile0, B.Tile0)`，结果累加至 `C.Tile0`。
3. **Step 3（Slide 49）**：发射 `mma(A.Tile1, B.Tile2)`，结果累加至 `C.Tile0`（至此 `C.Tile0` 计算完毕）。
4. **Step 4（Slide 50）**：发射 `mma(A.Tile0, B.Tile1)`，结果累加至 `C.Tile1`。
5. **Step 5（Slide 51）**：发射 `mma(A.Tile1, B.Tile3)`，结果累加至 `C.Tile1`（至此 `C.Tile1` 计算完毕）。
6. **顺序无关性（Slide 52）**：上述 4 条 MMA 指令的执行顺序可以任意重排（互不干扰且累加满足交换律），便于编译器进行指令调度与延迟隐藏。

---

## 三、推理优化核心技术（Slides 53–76）

为了在极度受限的边缘设备与微控制器上进一步提升推理速度并压低峰值 SRAM 占用，TinyEngine 与现代推理引擎综合采用了四大算子级优化技术（Slides 54, 58, 65, 70）：
1. **Im2col 卷积（Image to Column）**：重排输入激活以直接复用高度优化的 GEMM 矩阵乘内核；
2. **原地深度卷积（In-place Depth-wise Convolution）**：复用输入缓冲区写回输出，显著降低峰值 SRAM；
3. **算子感知的数据排布选择**：点卷积（Point-wise Conv）采用 **NHWC**，深度卷积（Depth-wise Conv）采用 **NCHW**；
4. **Winograd 卷积**：通过代数变换大幅减少乘法次数以加速 $3\times 3$ 卷积。

---

### 3.1 Im2col 卷积与隐式 GEMM（Slides 55–57）

**Im2col（Image to Column）**将三维卷积转化为标准**通用矩阵乘法（GEMM）**：
- 将输入特征图（形状 $H \times W \times C$，每个滑窗覆盖 $K\times K\times C$ 个元素）按滑窗位置逐一展开为矩阵的行，得到维度为 $(H_{\text{out}} W_{\text{out}}) \times (K^2 C)$ 的输入展开矩阵；
- 将 $N$ 个大小为 $K \times K \times C$ 的卷积核各自拉平为一列，拼成维度为 $(K^2 C) \times N$ 的权重矩阵；
- 两者执行一次标准 GEMM，直接输出 $(H_{\text{out}} W_{\text{out}}) \times N$ 的输出特征图。

![Slide 56：Im2col 卷积原理图——将三维输入激活展开为 (HW) × (K²C) 矩阵，将 N 个 K×K×C 卷积核重排为 (K²C) × N 矩阵，经由一次 GEMM 计算得到 (HW) × N 输出激活](/assets/images/lec11_s56.png)

- **优点（Pro）**：可直接复用高度优化的 GEMM 内核（充分结合分块、SIMD 与 Tensor Core）。
- **缺点（Con）**：相邻滑动窗口高度重叠，展开后的矩阵会带来**显著的额外内存开销**（例如 $3\times 3$ 卷积、stride=1 时，激活内存膨胀接近 $K^2 = 9\times$）。
- **改进方案——隐式 GEMM（Implicit GEMM，Slide 57）**：作为直接卷积的一种变体，隐式 GEMM 不在内存中显式物化庞大的 Im2col 展开矩阵，而是直接在原始权重和输入激活张量上通过地址索引映射执行分块矩阵乘，兼顾了 GEMM 的高计算效率与零额外展开内存的优势。

---

### 3.2 原地深度卷积（In-place Depth-wise Convolution，Slides 59–64）

现代轻量级网络（如 **MobileNetV2**）广泛采用**倒残差模块（Inverted Residual Block）**：先用 $1\times 1$ 点卷积将通道数扩张 $3\text{--}6\times$，再执行 $3\times 3$ 深度卷积（Depth-wise Conv），最后用 $1\times 1$ 点卷积投影回低通道数并与残差分支相加（Slide 59）。这一设计虽显著降低了参数量与 FLOPs，但中间扩张层的激活张量膨胀了 **3–6×**，导致部署在 MCU 上时出现严重的**峰值 SRAM 内存瓶颈**！

- **常规深度卷积（Slide 60）**：必须同时为输入激活与输出激活分配两块独立的完整缓冲区，峰值内存占用高达：
  $$\text{Peak Memory}_{\text{general}} = 2 \times C \times H \times W$$

- **原地深度卷积（Slides 61–64）**：深度卷积的本质特性是**各通道之间完全独立计算，不存在跨通道耦合**。TinyEngine 利用这一特性，采取“**单通道临时缓冲区 + 原地写回（In-place Updating Policy）**”策略：
  1. 仅额外分配 **1 个单通道大小的临时缓冲区（Temp Buffer）**，容量为 $1 \times H \times W$；
  2. 读取通道 1 的输入激活，完成 $3\times 3$ 卷积并将结果写入 Temp Buffer，随即**写回（Write Back）覆盖**原输入缓冲区中通道 1 的位置（Slide 61）；
  3. 依次对通道 2（Slide 62）、……、通道 $N-1$（Slide 63）、通道 $N$（Slide 64）重复“计算 → 写入 Temp Buffer → 覆写原通道”的流程。

由此，深度卷积层的峰值内存占用从 $2 C H W$ 骤降至：
$$\text{Peak Memory}_{\text{in-place}} = (C + 1) \times H \times W$$
当通道数 $C$ 较大时，激活峰值内存接近**直接减半（约 2× 节省）**，极大缓解了倒残差模块的内存爆炸问题。

---

### 3.3 面向卷积类型的数据排布选择：NHWC vs NCHW（Slides 66–69）

在内存受限且缓存极小的微控制器（如仅有 8 KB L1 Cache 的 STM32F746）上，张量数据排布（Data Layout）直接决定了访存是否连续与缓存命中率。TinyEngine 针对不同算子选用最匹配的排布：

1. **点卷积（Point-wise Convolution, $1\times 1$）采用 NHWC（Slides 66–67）**：
   - 点卷积在每个空间像素位置 $(h, w)$ 上跨越全部 $C$ 个输入通道执行点积。
   - 以 $H=3, W=3, C=10$（共 90 个元素，编号 `000` 至 `089`）为例：若采用 **NCHW** 排布，同一像素的 10 个通道分散在不同通道平面内，访问序列呈大步长跳跃（`000, 009, 018, ...`，步长为 $H\times W = 9$）；而采用 **NHWC** 排布时，同一空间像素的全部通道在内存中紧密连续（`000, 001, 002, ...`），顺序访存带来更优的缓存局部性。

2. **原地深度卷积（In-place Depth-wise Convolution, $3\times 3$）采用 NCHW（Slides 68–69）**：
   - 深度卷积每次仅处理单个通道的 $H \times W$ 空间平面，逐通道独立卷积并结合 Temp Buffer 原地写回。
   - 若采用 **NHWC** 排布，同一通道的相邻空间像素被其余 $C-1$ 个通道隔开，访存呈大跨步跳跃（`000, 009, ..., 072, 081`）；而按 **NCHW** 顺序组织并访问时，单通道内的全部空间像素连续排布（`000, 001, 002, ...`），从而获得显著更高的空间局部性与顺序访存效率。

---

### 3.4 Winograd 快速卷积（Slides 71–76）

对于 CNN 中最常见的 $3\times 3$ 卷积，**Winograd 卷积**（源自 Lavin & Gray, *Fast Algorithms for Convolutional Neural Networks*）通过将输入与滤波器变换到 Winograd 域，将昂贵的滑窗乘加转化为更少次数的逐点乘法（Hadamard 积），从而成倍降低乘法算力需求。

#### 计算量对比（Slides 71–75）

考虑从一块 $4 \times 4$ 的输入特征图区域（$k_0 \dots k_{15}$，跨 $C$ 个输入通道）与 $3\times 3$ 卷积核（$w_0 \dots w_8$）计算 $2 \times 2$ 共 4 个输出像素（$r_0, r_1, r_2, r_3$）：
- **直接卷积（Slides 71–74）**：每个输出像素需 $3 \times 3 \times C = 9C$ 次 MAC，计算 4 个输出共需：
  $$9 \times C \times 4 = 36C \text{ MACs}$$
- **Winograd $F(2\times 2, 3\times 3)$ 卷积（Slide 75）**：
  1. **滤波器变换（Filter Transform，离线 Offline 预计算）**：将 $3\times 3$ 卷积核变换为 $4\times 4$；
  2. **数据变换（Data Transform，在线 Online）**：将 $4\times 4$ 输入瓦片变换为 $4\times 4$；
  3. **逐点乘法与通道累加（Point-wise Multiplication + $\sum_{\text{over } C}$）**：仅需 $4 \times 4 = 16$ 次逐元素乘加（跨 $C$ 通道共 $16C$ MACs）；
  4. **输出逆变换（Output Transform，在线 Online）**：将 $4\times 4$ 中间结果还原为 $2\times 2$ 输出张量。

核心乘加量从 $36C$ 降至 $16C$，实现 **$2.25\times$ 乘法量缩减**！

#### $3\times 3$ Winograd 卷积数学公式与变换矩阵（Slide 76）

二维 Winograd $F(2\times 2, 3\times 3)$ 的完整矩阵表达式为：

$$Y = A^T \Big[ (G g G^T) \odot (B^T d B) \Big] A$$

其中 $g \in \mathbb{R}^{3\times 3}$ 为卷积核，$d \in \mathbb{R}^{4\times 4}$ 为输入特征图块，$Y \in \mathbb{R}^{2\times 2}$ 为输出特征图块，$\odot$ 表示逐元素乘法（Hadamard 积）。各固定变换矩阵如下：

$$B^T = \begin{bmatrix} 1 & 0 & -1 & 0 \\ 0 & 1 & 1 & 0 \\ 0 & -1 & 1 & 0 \\ 0 & 1 & 0 & -1 \end{bmatrix}, \qquad B = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & -1 & 1 \\ -1 & 1 & 1 & 0 \\ 0 & 0 & 0 & -1 \end{bmatrix}$$

$$G = \begin{bmatrix} 1 & 0 & 0 \\ \frac{1}{2} & \frac{1}{2} & \frac{1}{2} \\ \frac{1}{2} & -\frac{1}{2} & \frac{1}{2} \\ 0 & 0 & 1 \end{bmatrix}, \qquad G^T = \begin{bmatrix} 1 & \frac{1}{2} & \frac{1}{2} & 0 \\ 0 & \frac{1}{2} & -\frac{1}{2} & 0 \\ 0 & \frac{1}{2} & \frac{1}{2} & 1 \end{bmatrix}$$

$$A^T = \begin{bmatrix} 1 & 1 & 1 & 0 \\ 0 & 1 & -1 & -1 \end{bmatrix}, \qquad A = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & -1 \\ 0 & -1 \end{bmatrix}$$

滤波器变换 $G g G^T$ 可在模型编译/部署前**离线完成**，运行期仅需执行无乘法（仅含加减法与移位）的数据变换 $B^T d B$、$16C$ 次逐点乘加以及输出变换 $A^T [\cdot] A$。

---

## 四、实践工具、课程实验与本讲总结（Slides 77–79）

### 4.1 开源引擎与 Lab 4/5 实战任务（Slides 77–78）

课程推荐体验 MIT HAN Lab 开源的 **TinyEngine**（面向微控制器的极致推理/训练引擎）与 **TinyChatEngine**（面向端侧大语言模型的高效推理引擎）。

在配套的 **Lab 4/5（Quantize & Deploy LLM）** 中，学生将亲手完成以下端到端优化实战：
1. 使用 **AWQ** 将大语言模型量化至 4-bit；
2. 基于 **TinyLLMEngine** 在个人电脑上部署量化后的大模型并运行本地聊天机器人（Local Chatbot）；
3. 亲手实现本讲教授的底层优化技术（循环展开、循环重排、SIMD 向量化与多线程）；
4. 实测并评估各项优化技术带来的端侧推理延迟加速收益。

### 4.2 本讲总结（Slide 79）

![Slide 79：第 11 讲核心知识回顾——微控制器特性、边缘部署关键制约因素、并行与推理优化技术全景，以及视觉唤醒词（Visual Wake Word）与本地大语言模型聊天机器人两大端侧应用示例](/assets/images/lec11_s79.png)

本讲系统掌握了三大维度的核心知识：
1. **微控制器及其价值**：认识了 MCU 极度紧凑的硬件架构及其在物联网与端侧智能中的不可替代性；
2. **边缘部署的关键制约因素**：受限的内存/计算资源，以及神经网络张量的数据排布格式；
3. **全栈优化技术**：涵盖循环优化（重排/分块/展开）、多线程（Pthreads/OpenMP）、SIMD 向量化（SSE/NEON）、CUDA 与 Tensor Core 编程、Im2col 与隐式 GEMM、原地深度卷积、点卷积用 NHWC / 深度卷积用 NCHW 的排布选择，以及 Winograd 快速卷积——共同支撑从微控制器上的**视觉唤醒词（Visual Wake Word）**到端侧设备上的**本地大语言模型（Local Chatbot）**的高效落地。
