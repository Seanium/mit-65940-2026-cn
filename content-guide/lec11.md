本精学指南针对 MIT 6.5940（Fall 2026）第 11 讲 **TinyEngine and Parallel Processing**，打通“**算法压缩（L03–L10）→ 编译与代码生成（TinyEngine）→ 硬件并行微架构（CPU / MCU / GPU）**”的最后一公里。本讲将逐层拆解 **TinyEngine 编译期内存规划与 TFLite Micro 解释器的架构本质差异**、**原地深度卷积的缓冲区覆写安全数学**、**ARM Cortex-M `__SMLAD` 硬件 SIMD 循环展开与寄存器分配**，以及 **x86 SSE / ARM NEON / CUDA Shared Memory / Tensor Core MMA / Winograd 代数推导**。

---

## 学习地图：为什么仅有算法压缩还远远不够？

在前十讲中，我们通过剪枝、量化与 TinyNAS 将神经网络的理论 MACs 与参数量压缩了数个数量级。但在将模型真正烧录到只有 **320 KB SRAM、1 MB Flash、无操作系统**的微控制器（MCU）上时，通用推理框架（如 TensorFlow Lite Micro）往往会吃掉高达 **50%–70%** 的宝贵内存与算力预算。

![Slide 5：从 Cloud AI（NVIDIA H100）到 Mobile AI（M2 Ultra / S8Gen2）再到 Tiny AI（STM32F746NG）的内存、存储与算力断崖对比](/assets/images/lec11_s05.png)

<div class="callout" markdown="1">
**核心系统洞察（System Bottleneck）**
在 STM32F746 MCU（216 MHz Cortex-M7、8 KB L1 Cache、320 KB SRAM、1 MB Flash）与 MacBook Pro M1 Ultra（64 GB 内存、8 TB 存储）之间，存在 **210,000× 内存差距**与 **8,400,000× 存储差距**。要跨越这一鸿沟，必须同时解决三大底层矛盾：
1. **运行时开销矛盾**：用**编译期静态代码生成（AOT Codegen）**彻底消灭解释器的图解析、算子派发与动态元数据开销；
2. **激活峰值内存矛盾**：用**编译期生命周期调度 + 原地深度卷积（In-place Depthwise Conv）**把倒残差模块的峰值 SRAM 压低近 $2\times$；
3. **计算吞吐与访存局部性矛盾**：通过**循环重排/分块/展开 + 算子定制数据排布（NHWC/NCHW） + 硬件级 SIMD（Cortex-M `__SMLAD` / SSE / NEON / Tensor Core MMA）**逼近硬件 Roofline 上界。
</div>

---

## 一、TinyEngine 编译期内存规划 vs. TFLite Micro 解释器开销

在端侧推理引擎架构设计中，存在**解释执行（Interpreter-based，代表：TFLite Micro / CMSIS-NN）**与**编译代码生成（Compilation-based，代表：TinyEngine）**两条截然不同的路线。

### 1.1 为什么解释器在 320 KB SRAM 上极其昂贵？

TFLite Micro 为了追求“**一份 C++ 固件二进制支持任意动态传入的 `.tflite` FlatBuffer 模型**”，不得不在运行期（Runtime）付出四重沉重代价：

1. **FlatBuffer 模型图与张量元数据常驻开销**：运行时必须维护 `TfLiteTensor`、`TfLiteNode` 结构体数组及图拓扑指针，仅元数据即可占据数十 KB SRAM；
2. **运行期动态算子派发与通用分支判断**：每一层执行时，通用内核必须从结构体读取 `stride_h, stride_w, pad_top, dilation, activation_min/max` 等参数，导致大量不可预测的条件分支与额外的寄存器占用；
3. **算子库全量链接（Dead Code Bloat）**：解释器为了保持通用性，往往将所有可能用到的算子实现打包进固件，浪费大量宝贵的 1 MB Flash 空间；
4. **粗粒度内存分配**：解释器难以跨层执行细粒度算子融合（如将深度卷积的逐通道计算与排布转换融合），只能为每层的完整输入/输出张量分配独立块。

### 1.2 TinyEngine 编译期静态调度与代码生成架构

TinyEngine 的核心哲学是**把一切能在编译期确定的工作全部前移到离线（Offline / Compile-Time）**——针对给定模型，直接生成一份高度特化、零解释器的裸机 C/C++ 代码：

| 对比维度 | TFLite Micro（解释器模式） | TinyEngine（编译期代码生成模式） | 硬件收益 |
| :--- | :--- | :--- | :--- |
| **模型图表示** | FlatBuffer 存于 Flash，运行时解析 | 编译期展开为顺序 C 函数调用流 | **消除图解析与节点结构体 SRAM 开销** |
| **内存分配方式** | 运行时 Arena 指针管理，保留冗余元数据 | **编译期静态生命周期分析 + 固定偏移量** | **SRAM 占用降低 2–3×，零碎片** |
| **算子代码体积** | 链接全套通用算子（含未用算子与分支） | **模型自适应裁剪（Model-Adaptive Binary）** | **Flash 二进制体积缩小 2–4×** |
| **循环边界与超参** | 运行时从结构体加载（占寄存器 + 分支） | **编译期常量折叠为立即数（Immediates）** | 释放通用寄存器，支持极致循环展开 |
| **算子融合与排布** | 固定 NHWC 通用接口 | **点卷积 NHWC + 原地深度卷积 NCHW 融合** | 峰值激活内存近减半，缓存命中率骤升 |

### 1.3 编译期 SRAM 静态生命周期调度（Static Liveness & Offset Packing）

在编译期，TinyEngine 对计算图的全部中间张量执行**生命周期分析（Liveness Analysis）**：每个张量 $T_i$ 仅在 `[birth_layer, last_use_layer]` 区间内存活。编译器在一段固定的全局静态缓冲区 `static signed char buffer[PEAK_SRAM]` 上求解**二维区间装箱（2D Strip Packing）**，为每个张量硬编码编译期常量偏移 `offset_i`：

```text
SRAM 静态 Arena 地址布局（编译期固定偏移，零运行时 malloc/free）：
Offset
  0 KB  ┌─────────────────────────┐                 ┌────────────────────────┐
        │   Residual Skip (X_0)   │                 │  Block Output (X_out)  │
        │   [存活: L1 ~ L4 Add]   │                 │  [L4 Add 写回并释放X_0] │
 24 KB  ├─────────────────────────┴─────────────────┴────────────────────────┤
        │   L1 1x1 Expand 输出 / L2 In-Place DWConv 原地覆写区 (t*C*H*W)       │
        │   [存活: L1 ~ L3 Project，L2 期间就地更新，不翻倍！]                  │
168 KB  ├───────────────────────────────────────────┬────────────────────────┤
        │   L2 单通道 Temp Buffer (1*H*W, 仅 ~4 KB) │  L3 输出 (复用空闲高位) │
172 KB  └───────────────────────────────────────────┴────────────────────────┘
        时间轴 ──►   L1(1x1 Exp)      L2(In-Place DW)      L3(1x1 Proj)  L4(Add)
```

可以看到，若没有原地深度卷积与静态偏移复用，L2 层的输入与输出需要同时占 $2 \times 144\text{ KB} = 288\text{ KB}$，加上残差分支 $24\text{ KB}$ 与系统栈直接击穿 STM32F746 的 320 KB 红线；而 TinyEngine 将总峰值压缩至约 **172 KB**，从“无法运行（OOM）”变为“游刃有余”。

---

## 二、并行计算技术深度剖析：缓存数学、SIMD 与 CUDA

### 2.1 存储层次与循环优化（Reordering / Tiling / Unrolling）

回忆 Slide 7 的存储延迟金字塔（L1 `0.5 ns` → L2 `7 ns` → DRAM `100 ns` → Storage `~1 ms`）。在行主序存储的 $N\times N$ 矩阵乘法 $C = A \times B$ 中，单次缓存行载入通常为 $64\text{ Bytes}$（16 个 FP32）。

#### 1. 循环重排的缓存行利用率推导
- **朴素 `(i, j, k)`**：内层随 `k` 步进时，`B[k][j]` 的字节跨步为 $4N\text{ Bytes}$。当 $4N > 64$（即 $N > 16$）且 $4N^2 > C_{\text{L1}}$ 时，每次读取 `B[k][j]` 仅使用 64 字节缓存行中的 **4 字节**（空间利用率仅 **6.25%**），随即在后续迭代中被逐出，触发近乎 $N^3$ 次 Cache Miss。
- **重排 `(i, k, j)`**：内层随 `j` 步进，`A[i][k]` 提至标量寄存器复用 $N$ 次，`B[k][j]` 与 `C[i][j]` 均为步长 1 连续访存，每个缓存行 16 个元素 100% 用尽，Cache Miss 骤降约 $16\times$——这正是 Slide 12 在 Intel Xeon 4114 上仅调换两行代码即获 **12× 加速**的硬件根源。

#### 2. 循环分块的缓存容量方程与算术强度推导
当单行 $4N$ 远超缓存或整个 $B$ 矩阵 $4N^2 > C_{\text{L1}}$ 时，需对 $(i, k, j)$ 三维实施分块（块尺寸 $T \times T$）：
- **L1 缓存驻留条件**：最内层块需同时驻留 $A$ 块、$B$ 块与 $C$ 块（各 $T^2$ 个 FP32 元素）：
  $$3 \cdot T^2 \cdot 4\text{ Bytes} \le C_{\text{L1}} \implies T \le \sqrt{\frac{C_{\text{L1}}}{12}}$$
  - 对 Intel Xeon（$C_{\text{L1d}} = 32\text{ KB}$）：$T \le \sqrt{32768 / 12} \approx 52$，取 2 的幂次 **`BLK_SIZE = 32`**（与 Slide 20 代码完全吻合！），此时 3 个块共占 $3 \times 32^2 \times 4 = 12\text{ KB}$，为硬件预取与关联冲突留足余量，实现 **19× 加速**。
  - 对 STM32F746（$C_{\text{L1d}} = 8\text{ KB}$，INT8/INT16 运算）：工作集须缩减至 $T \approx 16$ 甚至直接针对寄存器分块。
- **算术强度（Arithmetic Intensity）提升**：每个 $T \times T$ 子块内完成 $2T^3$ 次浮点运算（$T^3$ 次乘加），仅需从下级存储加载 $A, B$ 子块并读写 $C$ 子块（总访存量 $O(T^2)$ 字节），使算术强度与块边长 $T$ 成正比：
  $$\text{AI}_{\text{tiled}} = \frac{2T^3}{4 \cdot (2T^2 + 2T^2)} \propto T \text{ FLOPs/Byte}$$
  配合 **多级分块（Slide 19）** 分别匹配 L1（`TILE_SIZE`）与 L2（`TILE2_SIZE`）容量，可最大化整机内存带宽利用率。

---

### 2.2 ISA、x86 SSE / ARM NEON 与 ARM Cortex-M `__SMLAD` 代码生成深度展开

![Slide 26：指令集架构（ISA）作为软硬件契约接口及主流 CISC/RISC 处理器代表](/assets/images/lec11_s26.png)

#### 1. 桌面/移动端 128-bit SIMD（SSE / NEON）核心要点
在 Slide 30 的 SSE/NEON 矩阵乘法中，有一个极易忽略的关键细节：`preprocessing()` 预先将 $B$ 转置为 `transpose_tmp`。原因在于向量加载指令 `_mm_load_ps` / `vld1q_f32` 要求 4 个 FP32 元素在内存中**地址连续**。未转置时 $B[k\text{:}k+4][j]$ 沿列分布、间隔 $4N$ 字节，无法用单条向量指令载入；转置后变为 `transpose_tmp[j][k:k+4]`，即可单指令载入 4 个元素并完成 4 路并行乘加，最后在循环外执行 1 次水平规约（`acc[0]+acc[1]+acc[2]+acc[3]`），将算术指令数压缩为 $N^3/4$。

#### 2. 深度拓展：ARM Cortex-M4/M7 的 `__SMLAD` 硬件 SIMD 与 TinyEngine 循环展开代码生成

微控制器（如 STM32F746 所用的 **ARM Cortex-M7**）**没有** 128-bit 的 ARM NEON 向量单元！它只有 16 个 32-bit 通用寄存器（`R0–R12` 可用，外加 `SP/LR/PC`）。那么 TinyEngine 是如何在 MCU 上榨干 SIMD 算力的？答案是 **ARMv7E-M DSP 扩展指令集**中的 **`__SMLAD`**（Signed Dual Multiply Accumulate）：

```text
ARM Cortex-M7 单周期双路 16-bit SIMD 乘加指令：acc = __SMLAD(op1, op2, acc)

32-bit 寄存器 op1（打包 2 个 int16 激活）:   [  a1 (16-bit)  |  a0 (16-bit)  ]
                                                   ×                 ×
32-bit 寄存器 op2（打包 2 个 int16 权重）:   [  w1 (16-bit)  |  w0 (16-bit)  ]
                                                   │                 │
                                                   └────► ( + ) ◄────┘
                                                            │
32-bit 累加器 acc（int32）:              acc_new = acc + (a0 * w0) + (a1 * w1)
                                         ⏱ 仅需 1 个时钟周期（2 MACs / cycle）！
```

**为什么 TinyEngine 的代码生成器必须与 `__SMLAD` 和循环展开深度耦合？**

1. **INT8 到 INT16×2 的打包与偏移吸收**：
   量化后的激活与权重以 `int8_t` 存储在 SRAM/Flash 中。ARMv7E-M 提供单周期符号扩展指令 `__SXTB16`，可将 32-bit 字中打包的 4 个 `int8` 高效解包为两对 `int16x2` 寄存器（并在载入 Im2col 缓冲时顺带加上非对称量化的 `input_offset`）。
2. **2×2 寄存器分块微内核（Register-Tiled Microkernel）**：
   在计算 $1\times 1$ 点卷积或 Im2col 后的 GEMM 时，TinyEngine 每次同时计算 **2 个输出通道 × 2 个空间像素**（共 4 个 `int32_t` 累加器 `sum00, sum01, sum10, sum11`）：
   - 每加载 1 个 `int16x2` 激活寄存器 `a_col0`（像素 0 的 2 个通道）和 `a_col1`（像素 1 的 2 个通道），以及 2 个 `int16x2` 权重寄存器 `w_ch0`、`w_ch1`（仅 **4 次 LDR 加载**）；
   - 即可连续发射 **4 条 `__SMLAD` 指令**，完成 $4 \times 2 = 8$ 次 MAC！加载/计算比从朴素的 2:1 暴降至 **1:2**（数据复用率提升 4×）。
3. **编译期完全展开（Full Unrolling）与寄存器溢出红线**：
   - 对于 $3\times 3$ 深度卷积（每个输出像素固定 9 个抽头），TinyEngine 直接由代码生成器将 9 次乘加**完全展开为无循环的直线代码（Straight-line Code）**，将所有索引偏移折叠为编译期立即数，彻底消灭内层 `for (kr=0; kr<3; kr++) for (kc=0; kc<3; kc++)` 的分支跳转与地址乘法开销；
   - **寄存器压力约束（Register Pressure Trap）**：Cortex-M7 仅有 **13 个可用通用寄存器（R0–R12）**。上述 $2\times 2$ 微内核需占用：4 个累加器 + 4 个操作数寄存器 + 4 个基址指针（`pA0, pA1, pW0, pW1`）+ 1 个循环计数器 = **13 个寄存器，恰好打满不溢出（Zero Register Spilling）**！如果盲目按 Slide 24 那样在 MCU 上将 `j` 展开 8 路，累加器就会溢出到 SRAM 栈中，每次迭代多出大量 `LDR/STR`，性能不升反降！

```c
// TinyEngine 生成的 ARM Cortex-M7 特化 2×2 微内核示意（编译期已知 K 为偶数）
static inline void matmul_2x2_smlad_codegen(
    const int16_t *pA0, const int16_t *pA1, // 2 个空间像素的 int16 激活向量
    const int16_t *pW0, const int16_t *pW1, // 2 个输出通道的 int16 权重向量
    int32_t *out00, int32_t *out01, int32_t *out10, int32_t *out11,
    const int K_pairs // 编译期常量：K / 2（若 K 较小则由代码生成器完全展开）
) {
    int32_t sum00 = 0, sum01 = 0, sum10 = 0, sum11 = 0; // 4 个累加寄存器
    for (int k = 0; k < K_pairs; k++) {
        uint32_t a0 = *__SIMD32(pA0)++; // 单周期加载 2 个 int16 激活 (pixel 0)
        uint32_t a1 = *__SIMD32(pA1)++; // 单周期加载 2 个 int16 激活 (pixel 1)
        uint32_t w0 = *__SIMD32(pW0)++; // 单周期加载 2 个 int16 权重 (ch 0)
        uint32_t w1 = *__SIMD32(pW1)++; // 单周期加载 2 个 int16 权重 (ch 1)
        sum00 = __SMLAD(a0, w0, sum00); // 1 cycle -> 2 MACs
        sum01 = __SMLAD(a1, w0, sum01); // 1 cycle -> 2 MACs
        sum10 = __SMLAD(a0, w1, sum10); // 1 cycle -> 2 MACs
        sum11 = __SMLAD(a1, w1, sum11); // 1 cycle -> 2 MACs
    }
    *out00 = sum00; *out01 = sum01; *out10 = sum10; *out11 = sum11;
}
```

---

### 2.3 多线程共享内存（Pthreads / OpenMP）与隐藏性能陷阱

![Slide 34：共享内存多线程编程接口——Pthreads 与 OpenMP](/assets/images/lec11_s34.png)

- **Pthreads vs. OpenMP 工程取舍**：Pthreads 需手工编写 `ThreadData` 参数结构体、行划分边界、`pthread_create` 与 `pthread_join`；OpenMP 仅需一行 `#pragma omp parallel for` 即可由编译器自动生成线程池与调度代码，极易集成进已有推理引擎（如 TinyChatEngine / llama.cpp）。
- **为何 Slide 35 中 4 线程能跑出 4.1× 超线性加速？** 当 4 个物理核心并行计算矩阵的不同行区段时，程序可用的**聚合私有 L1/L2 Cache 总容量扩大为单核的 4×**，降低了容量缺失（Capacity Miss），叠加测量波动可出现略高于 $4.0\times$ 的加速比。
- **工程避坑——伪共享（False Sharing）**：按行划分矩阵 $C$ 时（每线程写连续整行），不同线程写入的地址位于不同的 64-byte 缓存行；若错误地按列细粒度交错分配给相邻线程，多个核反复争抢同一缓存行的 MESI 写权限，会导致缓存一致性风暴、性能雪崩。

---

### 2.4 CUDA 共享内存分块与 Tensor Core MMA 数学拆解

#### 1. Shared Memory Tiling 的全局显存带宽缩减与双屏障必然性
在 Slide 44 的 `matrixMultiplyShared` 核函数中，每个线程块负责计算 $C$ 中一个 $T \times T$ 子块（$T = \text{TILE\_SIZE}$）：
- **全局显存读量对比**：无共享内存时，计算 $N \times N$ 矩阵乘需读取 $2N^3$ 个浮点数；使用 $T \times T$ 共享内存分块后，每个子块由线程块从全局显存**仅加载一次**并在片上复用 $T$ 次，总全局显存读量骤降为 $\frac{2N^3}{T}$（当 $T=32$ 时，HBM 带宽压力直降 **32×**！）。
- **为什么循环内必须有两次 `__syncthreads()`？**
  1. **第一次 `__syncthreads()`（加载后、计算前）**：消除 **RAW（Read-After-Write）数据冒险**——确保块内全部线程都已将 `As` 和 `Bs` 写满后，任何线程才开始读取它们做内积；
  2. **第二次 `__syncthreads()`（计算后、下一轮加载前）**：消除 **WAR（Write-After-Read）数据冒险**——防止跑得快的 Warp 提前进入下一轮 `i+1` 覆写 `As/Bs`，破坏跑得慢的 Warp 仍在读取的当前瓦片数据。

#### 2. Tensor Core $16\times 16\times 32$ MMA 瓦片分块代数（Slides 47–52）
NVIDIA H100 的 Tensor Core 吞吐量可达 FP32 CUDA Core 的 **60×**（3,958 vs. 67 TFLOPS）。在硬件指令级，大矩阵乘通过分块映射到固定尺寸的 MMA 内建指令（如 $16\times 8\times 16$）。将 $A \in \mathbb{R}^{16\times 32}$ 沿 $K$ 维拆成左右两块 $A = [A_0 \;\; A_1]$（各 $16\times 16$），将 $B \in \mathbb{R}^{32\times 16}$ 拆成 $2\times 2$ 四块（各 $16\times 8$），则分块矩阵乘精确等价于 4 条独立的 `mma.m16n8k16` 指令：

$$C_{16\times 16} = \begin{bmatrix} C_0 & C_1 \end{bmatrix} = \begin{bmatrix} A_0 & A_1 \end{bmatrix} \begin{bmatrix} B_0 & B_1 \\ B_2 & B_3 \end{bmatrix} = \Big[\;\underbrace{A_0 B_0}_{\text{Step 2}} + \underbrace{A_1 B_2}_{\text{Step 3}} \;\;\Big|\;\; \underbrace{A_0 B_1}_{\text{Step 4}} + \underbrace{A_1 B_3}_{\text{Step 5}}\;\Big]$$

```text
      A (16×32)               B (32×16)                  C (16×16)
┌─────────┬─────────┐     ┌───────┬───────┐          ┌───────┬───────┐
│  Tile 0 │  Tile 1 │  ×  │ B_T0  │ B_T1  │    =     │ C_T0  │ C_T1  │
│ (16×16) │ (16×16) │     │(16×8) │(16×8) │          │(16×8) │(16×8) │
└─────────┴─────────┘     ├───────┼───────┤          └───────┴───────┘
                          │ B_T2  │ B_T3  │   C_T0 = mma(A_T0, B_T0) + mma(A_T1, B_T2)
                          │(16×8) │(16×8) │   C_T1 = mma(A_T0, B_T1) + mma(A_T1, B_T3)
                          └───────┴───────┘
```

由于 4 条 MMA 指令写入不同输出瓦片或满足加法交换律，编译器与 GPU 调度器可自由重排其发射顺序，充分掩盖指令流水线与共享内存读取延迟。

---

## 三、推理算子与内存优化深度推导（TinyEngine 核心引擎）

### 3.1 Im2col 内存膨胀定量分析与隐式 / 局部 Im2col

![Slide 56：Im2col 卷积将三维滑窗映射为 (HW)×(K²C) 与 (K²C)×N 的标准矩阵乘（GEMM）](/assets/images/lec11_s56.png)

对于输入 $H \times W \times C$、卷积核 $K \times K$、步长 $s=1$（padding 保持空间尺寸不变）的标准卷积：
- 原始输入张量大小：$M_{\text{in}} = H W C$；
- 完整物化的 Im2col 矩阵大小：$M_{\text{im2col}} = (H W) \cdot (K^2 C) = K^2 \cdot M_{\text{in}}$。

当 $K=3$ 时，完整 Im2col 会产生 **9× 的激活内存膨胀**，在 320 KB SRAM 的 MCU 上瞬间 OOM！工程上有两种破局方案：
1. **隐式 GEMM（Implicit GEMM，GPU/CUTLASS 主流）**：不分配任何 Im2col 缓冲区，线程在从全局内存加载分块到 Shared Memory 时实时计算 `(h_in, w_in)` 坐标；
2. **局部 2 列 Im2col 缓冲（Partial Im2col，TinyEngine / CMSIS-NN 主流）**：配合前述的 `2×2` `__SMLAD` 微内核，每次仅展开 **2 个输出像素**所需的输入列（容量仅 $2 \times K^2 C \times 2\text{ Bytes}$，例如 $C=64, K=3$ 时仅占 **2.3 KB**），算完即复用，兼具 GEMM 吞吐与几乎为零的额外 SRAM 开销。

---

### 3.2 深度拓展：原地深度卷积（In-Place Depthwise Conv）缓冲区覆写安全数学

MobileNetV2 倒残差块（Inverted Residual Block）的通道变化轨迹为：$C_{\text{in}} \xrightarrow{1\times 1\text{ Expand}} t C_{\text{in}} \xrightarrow{3\times 3\text{ DWConv}} t C_{\text{in}} \xrightarrow{1\times 1\text{ Project}} C_{\text{out}}$，其中扩张倍率 $t \in [3, 6]$。这导致中间 $3\times 3$ 深度卷积层的激活张量瞬间放大 **6×**。

#### 1. 为什么不能“零缓冲”直接原地逐像素覆写？
考虑在单通道 $H\times W$ 特征图上执行步长 $s=1$、卷积核 $3\times 3$ 的深度卷积：
- 计算输出像素 $Y[h, w]$ 时，需要读取输入邻域 $X[h-1 \text{..} h+1,\; w-1 \text{..} w+1]$；
- 当我们按光栅扫描顺序（先 $h$ 后 $w$）算出 $Y[h, w]$ 并**立即覆盖** $X[h, w]$ 后，紧接着计算同行右侧像素 $Y[h, w+1]$ 以及下一行像素 $Y[h+1, w-1], Y[h+1, w], Y[h+1, w+1]$ 时，它们全部依赖**原始的** $X[h, w]$！直接覆写会立即破坏后续 4 个输出像素的感受野数据，导致计算错误。

更一般地，对于尺寸为 $K \times K$（$K = 2r + 1$，半径 $r = \lfloor K/2 \rfloor$）、步长 $s=1$ 的卷积核，输入像素 $X[h, w]$ 的**最后一次被读取时刻（Last-Use Coordinate）**是计算输出像素 $Y[h + r, w + r]$ 之时。在光栅顺序下，从 $Y[h, w]$ 产生到 $X[h, w]$ 彻底死亡之间，跨过了：
$$\Delta_{\text{safe}} = r \cdot W + r \text{ 个输出像素}$$
因此，**安全覆写不变式（Safe Overwrite Invariant）**要求：任何临时暂存缓冲区必须至少延迟写回 $\Delta_{\text{safe}} + 1$ 个元素（即至少保存 $r + 1$ 行的环形行缓冲，对 $3\times 3$ 卷积至少 $2W$ 或 $W+2$ 个元素）。

#### 2. 峰值 SRAM 公式对比与 TinyEngine 单通道 Temp Buffer 的精妙协同
比较三种深度卷积内存策略（记通道数 $C = t C_{\text{in}}$，单通道平面面积 $P = H \times W$）：

| 深度卷积策略 | 所需额外缓冲区 | 总激活峰值内存 | 相对常规方案的压缩比（$C=96$） | 排布兼容性 |
| :--- | :--- | :--- | :--- | :--- |
| **常规双缓冲（Out-of-place）** | 完整输出 $C \cdot P$ | $2 C H W$ | $100\%$（基线） | 任意 |
| **TinyEngine 原地单通道缓冲** | 单通道缓冲 $1 \cdot P$ | $(C + 1) H W$ | $\frac{C+1}{2C} = \mathbf{50.5\%}$（节省近 2×） | **原生融合 NHWC↔NCHW** |
| **理论最小行环形缓冲（$3\times 3$）** | $r+1=2$ 行缓冲 $2W$ | $C H W + 2W$ | $\approx 50.0\%$（$H$ 较小时差异微弱） | 需处理复杂边界回卷与散射写回 |

**关键工程洞见**：为什么 TinyEngine 选择分配 **$1 \times H \times W$ 的单通道 Temp Buffer**（外加 1 圈 padding 成为 $(H+2)\times(W+2)$），而不是更极端的 $2W$ 行环形缓冲？

观察倒残差块的完整链路：`1×1 Pointwise (NHWC)` → `3×3 Depthwise (NCHW)` → `1×1 Pointwise (NHWC)`：

```text
共享主缓冲区 Main Buffer（始终保持 NHWC 排布，大小 C × H × W）：
  像素(0,0): [ c0, c1, c2, ..., c_{C-1} ]
  像素(0,1): [ c0, c1, c2, ..., c_{C-1} ]
       ...
  步骤 ① Gather (对通道 c)：从 Main Buffer 按步长 C 抽取通道 c，并顺带填零 Padding
          └─► 写入单通道 Temp Buffer（纯 NCHW 连续内存，大小 (H+2)×(W+2)）
  步骤 ② Compute (纯 NCHW 顺序计算)：在 Temp Buffer 上跑完全展开的 3×3 卷积
          └─► 无任何边界 if-else 分支（因为 padding 已预先填好），缓存 100% 顺序命中！
  步骤 ③ Scatter Write-Back：将通道 c 的输出直接覆写回 Main Buffer 对应通道 c 槽位！
          └─► 全部 C 个通道扫完后，Main Buffer 依然是规整的 NHWC，无缝衔接下一层 1×1 点卷积！
```

这一设计的天才之处在于**一石三鸟**：
1. 激活峰值内存从 $2CHW$ 降至 $(C+1)HW$（接近 2× 节省）；
2. **零全局转置开销**：主张量始终保持 NHWC 服务上下游 $1\times 1$ 点卷积，而深度卷积内部借由 $1\times H\times W$ 缓冲区瞬间享受 NCHW 的连续空间局部性；
3. **消除内层 Padding 分支**：在 Gather 阶段一次性填好外圈 `input_offset` 零值，使得 $3\times 3$ 主循环内部无需任何 `if (h < 0 || h >= H)` 判断，可直接完全展开！

---

### 3.3 数据排布选择定量分析：NHWC vs. NCHW（Slides 66–69）

设激活张量形状为 $(H, W, C)$，元素大小 1 Byte（INT8），ARM Cortex-M7 L1 缓存行长度 $L = 32\text{ Bytes}$：

| 卷积类型 | 内层规约/滑动维度 | 选用 **NHWC** 时的内层访存步长 | 选用 **NCHW** 时的内层访存步长 | 最优排布及原因 |
| :--- | :--- | :--- | :--- | :--- |
| **Point-wise ($1\times 1$)** | 沿通道维 $c \in [0, C)$ | **Stride = 1 Byte**（100% 缓存行有效） | Stride = $H \cdot W$ Bytes（严重跳读） | **NHWC**：同一像素的全通道连续，且可直接打包送入 `__SMLAD` |
| **Depth-wise ($3\times 3$)** | 沿空间维 $(h, w)$ | Stride = $C$ Bytes（如 $C=96 > 32$，每读 1 像素触发 1 次 Miss） | **Stride = 1 Byte**（相邻列紧邻） | **NCHW**：单通道 $H\times W$ 连续，且天然支持逐通道原地覆写 |

---

### 3.4 Winograd $F(2\times 2, 3\times 3)$ 完整代数推导与工程边界

#### 1. 先从 1D Winograd $F(2, 3)$ 看清本质
给定 3 抽头滤波器 $g = [g_0, g_1, g_2]^T$ 与 4 元素输入 $d = [d_0, d_1, d_2, d_3]^T$，计算 2 个输出 $y_0, y_1$：
- **直接卷积**（$2 \times 3 = 6$ 次乘法）：
  $$y_0 = d_0 g_0 + d_1 g_1 + d_2 g_2, \qquad y_1 = d_1 g_0 + d_2 g_1 + d_3 g_2$$
- **Winograd $F(2, 3)$**（仅 **4 次乘法** $m_1, m_2, m_3, m_4$）：
  $$m_1 = (d_0 - d_2)\, g_0, \qquad m_2 = (d_1 + d_2)\, \frac{g_0 + g_1 + g_2}{2}$$
  $$m_3 = (d_2 - d_1)\, \frac{g_0 - g_1 + g_2}{2}, \qquad m_4 = (d_1 - d_3)\, g_2$$
  代入验证线性组合：
  $$y_0 = m_1 + m_2 + m_3 = d_0 g_0 - d_2 g_0 + \frac{d_1 + d_2}{2}(g_0+g_1+g_2) + \frac{d_2 - d_1}{2}(g_0-g_1+g_2) = d_0 g_0 + d_1 g_1 + d_2 g_2$$
  $$y_1 = m_2 - m_3 - m_4 = \frac{d_1 + d_2}{2}(g_0+g_1+g_2) - \frac{d_2 - d_1}{2}(g_0-g_1+g_2) - (d_1 - d_3)g_2 = d_1 g_0 + d_2 g_1 + d_3 g_2$$
  完全精确相等！把系数写成矩阵形式，正是 Slide 76 中的 $B^T$、$G$、$A^T$：
  $$y = A^T \big[ (G g) \odot (B^T d) \big]$$
  乘法次数从 $6$ 降至 $4$（缩减 **$1.5\times$**）。

#### 2. 推广至 2D Winograd $F(2\times 2, 3\times 3)$
将 1D 变换分别作用于行与列（二维张量积），即得 Slide 76 公式：
$$Y = A^T \Big[ (G g G^T) \odot (B^T d B) \Big] A$$
- 乘法次数从直接卷积的 $(2\times 2) \times (3\times 3) \times C = 36C$ 降至 $(2+3-1)^2 \times C = 16C$，计算加速理论倍率：
  $$\frac{36C}{16C} = 1.5^2 = \mathbf{2.25\times}$$
- **通道累加融合（关键技巧）**：由于输出逆变换 $A^T[\cdot]A$ 是线性算子，实际执行时**先在 Winograd 域沿全部输入通道 $C$ 求和** $\sum_{c=1}^C (G g_c G^T) \odot (B^T d_c B)$，最后仅对每个输出通道执行 **1 次** $A^T[\cdot]A$！这使得在线数据/输出变换的加法开销在通道数 $C$ 和 $N$ 较大时被完全摊薄。

#### 3. 工程权衡：什么时候不能盲目上更大瓦片的 Winograd？
虽然更大的瓦片（如 $F(4\times 4, 3\times 3)$，$6\times 6$ 变换）能把理论乘法缩减推高到 $\frac{16\times 9}{36} = 4\times$，但存在三大工程代价：
1. **数值稳定性急剧恶化**：变换矩阵的条件数（Condition Number）随瓦片尺寸指数增长，FP16 或 INT8 量化下极易出现严重精度崩塌；
2. **变换后权重内存膨胀**：$3\times 3$ 滤波器离线变换为 $4\times 4$（膨胀 $1.78\times$）或 $6\times 6$（膨胀 $4\times$），在 1 MB Flash 的 MCU 上会消耗过多只读存储；
3. **不适用于深度卷积（Depthwise Conv）**：深度卷积没有跨通道 $C$ 的累加摊薄（每个通道独立变换、仅做 16 次乘法即逆变换），输入/输出变换的大量加减法开销反而会抵消乘法节省！因此 **Winograd 最适合高通道数的标准 $3\times 3$ 稠密卷积**。

---

## 四、本讲实战全景与深度自测（Slides 77–79）

![Slide 79：第 11 讲知识总结——微控制器架构特征、边缘部署瓶颈、全栈优化技术以及 Visual Wake Word 与 Local Chatbot 两大落地场景](/assets/images/lec11_s79.png)

本讲的全部技术直接串联起 MIT 6.5940 的两大系统工程支柱：
- **极小端侧视觉（MCU / Visual Wake Word）**：TinyEngine 编译期内存调度 + 原地深度卷积 + 混合 NHWC/NCHW + ARM Cortex-M `__SMLAD` 代码生成；
- **端侧大语言模型（Laptop / Local Chatbot，Lab 4/5）**：AWQ 4-bit 量化 + TinyChatEngine / TinyLLMEngine 中的循环重排、循环展开、SSE/NEON SIMD 向量化与 OpenMP 多线程并行。

---

{% details 自测题 1：STM32F746 320 KB SRAM 上倒残差块的峰值内存与原地深度卷积定量验算 %}
**题目**：某 MobileNetV2 倒残差块运行在 STM32F746（总 SRAM 320 KB）上，采用 INT8 量化（每元素 1 Byte）。该块输入特征图尺寸为 $H=56, W=56, C_{\text{in}}=24$，倒残差扩张倍率 $t=6$，步长 $s=1$，带一条恒等残差连接（Residual Skip Connection）。
1. 计算采用**常规双缓冲深度卷积**时，执行 $3\times 3$ 深度卷积阶段的激活峰值 SRAM 占用（需计入存活的残差连接张量）。它能否装入 320 KB SRAM？
2. 计算改用 **TinyEngine 原地深度卷积（单通道带 1 圈 padding 的 Temp Buffer）**后的激活峰值 SRAM 占用，以及峰值内存缩减比例。

**解答**：
1. **常规双缓冲深度卷积**：
   - 残差分支（输入张量 $X_{\text{in}}$，必须一直存活到块末尾的 `Add` 算子）：
     $$M_{\text{skip}} = 56 \times 56 \times 24 = 75{,}264\text{ Bytes} \approx 73.5\text{ KB}$$
   - 扩张后通道数 $C_{\text{exp}} = t \cdot C_{\text{in}} = 6 \times 24 = 144$。单份扩张张量大小：
     $$M_{\text{exp}} = 56 \times 56 \times 144 = 451{,}584\text{ Bytes} = 441.0\text{ KB}$$
   - 常规深度卷积同时需要输入和输出两份扩张张量，加上存活的残差张量：
     $$M_{\text{peak, general}} = M_{\text{skip}} + 2 M_{\text{exp}} = 73.5 + 882.0 = \mathbf{955.5\text{ KB}}$$
   - 远超 320 KB SRAM（超出近 3 倍，彻底 OOM）！

2. **TinyEngine 原地深度卷积**：
   - 仅保留 1 份扩张主缓冲区（$441.0\text{ KB}$），额外增加 1 个带 1 圈 padding 的单通道 Temp Buffer：
     $$M_{\text{temp}} = (56 + 2) \times (56 + 2) \times 1 = 3{,}364\text{ Bytes} \approx 3.29\text{ KB}$$
   - 深度卷积阶段激活总峰值：
     $$M_{\text{peak, in-place}} = M_{\text{skip}} + M_{\text{exp}} + M_{\text{temp}} = 73.5 + 441.0 + 3.29 = \mathbf{517.8\text{ KB}}$$
   - **缩减比例**：单看深度卷积自身从 $882.0\text{ KB} \to 444.3\text{ KB}$（**缩减 49.6%，近 2×**）；计入残差连接后从 $955.5\text{ KB} \to 517.8\text{ KB}$（**缩减 45.8%**）。
   - **延伸思考（衔接 Lec 10 MCUNetV2）**：注意即便用了原地深度卷积，517.8 KB 仍超过 320 KB SRAM——这正是我们在 Lecture 10 中引入 **Patch-by-Patch（感受野分块推理）** 与 **TinyNAS 缩小早层分辨率/通道数** 的根本动机！将早期高分辨率层按空间切成 $4\times 4$ 个 Patch 并叠加原地深度卷积，才能最终将峰值压进 256 KB 以内。
{% enddetails %}

{% details 自测题 2：ARM Cortex-M7 `__SMLAD` 寄存器预算与吞吐量分析 %}
**题目**：在 ARM Cortex-M7（13 个可用 32-bit 通用寄存器 `R0–R12`，单周期执行 1 条 `__SMLAD` 完成 2 次 MAC，单周期 1 条 `LDR`）上执行 INT8→INT16 打包的 $1\times 1$ 点卷积（视为 $M \times K$ 与 $K \times N$ 的矩阵乘）。
1. 对比 **1×1 朴素微内核** 与 **2×2 微内核** 的每轮循环（处理 2 个 $K$ 通道）的 `LDR` 加载次数、`__SMLAD` 次数、MAC/Load 算术负载比，以及所需通用寄存器数量。
2. 如果试图将微内核进一步扩大到 **4×4**（同时计算 4 像素 × 4 输出通道），在 Cortex-M7 上会发生什么硬件现象？

**解答**：
1. **1×1 vs. 2×2 微内核定量对比（每处理 $k \to k+2$）**：
   - **1×1 微内核**（1 像素 × 1 输出通道）：
     - 加载 `a0`（1 LDR）+ `w0`（1 LDR）= **2 次 LDR**；
     - 发射 **1 条 `__SMLAD`**（2 MACs）；
     - 算术/加载比：**1 MAC / LDR**；
     - 寄存器需求：1 累加器 + 2 操作数 + 2 指针 + 1 计数器 = **6 个寄存器**。
   - **2×2 微内核**（2 像素 × 2 输出通道）：
     - 加载 `a0, a1`（2 LDR）+ `w0, w1`（2 LDR）= **4 次 LDR**；
     - 发射 **4 条 `__SMLAD`**（8 MACs）；
     - 算术/加载比：**2 MACs / LDR**（访存压力直接减半，且指令级流水线中加载延迟更易被 4 条连续乘加掩盖）；
     - 寄存器需求：4 累加器 + 4 操作数 + 4 指针 + 1 计数器 = **13 个寄存器**（恰好填满 `R0–R12`，零栈溢出）。

2. **扩大到 4×4 微内核的后果（Register Spilling）**：
   - 仅 4×4 的输出累加器就需要 **16 个 32-bit 寄存器**，外加指针与操作数共需约 **28–30 个寄存器**，远超 Cortex-M7 的 13 个通用寄存器上限！
   - 编译器被迫将大量累加器溢出（Spill）到 SRAM 栈内存中，每次内层循环都要额外插入 `LDR` 读回累加器与 `STR` 写回栈内存，导致总访存次数暴增、流水线严重停顿，实测延迟反而显著劣于 2×2 微内核。因此**循环展开与微内核尺寸必须严格受目标 ISA 物理寄存器文件大小约束**。
{% enddetails %}

{% details 自测题 3：CUDA 共享内存同步冒险 & Winograd 何时反而更慢？ %}
**题目**：
1. 在 Slide 44 的 `matrixMultiplyShared` 核函数中，如果程序员删掉内层 `for (int k = 0; k < TILE_SIZE; k++)` 之后的**第二个 `__syncthreads()`**，程序一定会在每次运行都出错吗？其根因是什么数据冒险？
2. 某卷积层输入通道 $C_{\text{in}} = 3$，输出通道 $C_{\text{out}} = 16$，卷积核 $3\times 3$（典型网络的第一层 RGB 输入层）。使用 Winograd $F(2\times 2, 3\times 3)$ 是否一定比 Im2col / 直接卷积更快？请从算术变换开销角度解释。

**解答**：
1. **删掉第二个 `__syncthreads()` 的非确定性竞争（WAR 冒险）**：
   - **不一定每次都出错，但存在致命的非确定性数据竞争（Race Condition）**！
   - 当线程块大小大于 1 个 Warp（例如 `16×16 = 256` 线程 = 8 个 Warp）时，不同 Warp 在 SM 上异步独立调度。若 Warp 0 先完成了第 `i` 轮的 `for (k)` 乘加，没有第二个屏障阻挡，它就会立刻进入第 `i+1` 轮并将新的 `A/B` 瓦片覆盖写入 `As[][]` 与 `Bs[][]`；此时仍在执行第 `i` 轮 `for (k)` 的 Warp 7 读到的就是被污染的第 `i+1` 轮数据——典型的 **WAR（Write-After-Read）冒险**。
   - 若线程块恰好 $\le 32$ 线程（单 Warp 锁步执行，早期架构），或者碰巧所有 Warp 进度一致，Bug 会被暂时掩盖，但在换卡或不同负载下随机输出错误数值。

2. **为何 $C_{\text{in}}=3$ 的网络第一层往往不适合 Winograd？**
   - Winograd $F(2\times 2, 3\times 3)$ 的总算术量由三部分组成：
     - 在线输入数据变换 $B^T d B$：对每个输入通道的每个 $4\times 4$ 瓦片需约 32 次加减法（总计 $32 C_{\text{in}}$）；
     - Winograd 域逐点乘加：每输出通道每瓦片 $16 C_{\text{in}}$ 次乘加（总计 $16 C_{\text{in}} C_{\text{out}}$）；
     - 在线输出逆变换 $A^T [\cdot] A$：对每个输出通道的每个瓦片需约 24 次加减法（总计 $24 C_{\text{out}}$）。
   - 当 $C_{\text{in}}$ 和 $C_{\text{out}}$ 都很大（如 $C_{\text{in}} = C_{\text{out}} = 256$）时，逐点乘加项 $16 C_{\text{in}} C_{\text{out}} \approx 1.05\times 10^6$ 占绝对主导，输入/输出变换的 $O(C_{\text{in}} + C_{\text{out}})$ 开销占比不足 $1.4\%$，因此能兑现接近 $2.25\times$ 的理论加速；
   - 但在第一层（$C_{\text{in}} = 3, C_{\text{out}} = 16$），核心逐点乘加仅 $16 \times 3 \times 16 = 768$ 次，而在线输入+输出变换开销高达 $32 \times 3 + 24 \times 16 = 480$ 次操作（占核心计算的 **62.5%**），叠加变换矩阵读写显存/缓存的额外流量，实测速度往往**反而不如直接卷积或隐式 GEMM**。这也是 cuDNN 等工业级推理库只在通道数足够大的中深层 $3\times 3$ 卷积中才自动调度 Winograd 内核的原因。
{% enddetails %}
