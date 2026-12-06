Lab 1（`lab1_gpu_basics`）是整门 MIT 6.5940 课程从算法直觉切入 **AI 硬件系统工程（ML Systems）** 的基石。本精学指南不依赖浅层生活类比，而是直接从 **NVIDIA GPU 微架构（SM / Register File / Shared Memory SRAM / L2 / HBM / Host-Device Command Stream）** 出发，系统拆解 Lab 1 五大模块背后的物理瓶颈、闭式数学推导、`utils/` 源码工程机制，并在文末提供全部必做题与附加题（Bonus）的完整参考实现与排坑清单。

---

## 一、系统栈定位与 GPU 硬件微架构蓝图

在现代深度学习系统栈中，一个 PyTorch 算子的真实端到端延迟由**三道硬件物理约束**共同决定：
1. **算力上限（Compute Ceiling）**：SM 内 FP32 CUDA Core 与 FP16/BF16 Tensor Core 的峰值吞吐 $P_{\text{peak}}$（TFLOPS）；
2. **访存带宽上限（Memory Bandwidth Ceiling）**：片外高带宽显存（HBM / GDDR）向片上 L2 / SM 传输数据的峰值带宽 $\text{BW}_{\text{HBM}}$（TB/s）；
3. **主机发射与同步开销（Host Dispatch & Launch Overhead）**：CPU 侧 Python 解释器、ATen 调度与 CUDA Driver 向 GPU Command Queue 提交 `cudaLaunchKernel` 指令的固定延迟（通常 $3\text{–}15\;\mu\text{s}/\text{kernel}$）。

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                          Host (CPU + System RAM)                           │
│  Python / PyTorch Dispatcher ──► CUDA Runtime / Driver (cudaLaunchKernel)  │
└───────────────────────────────────────┬────────────────────────────────────┘
                                        │ PCIe / NVLink-C2C (Command Stream)
┌───────────────────────────────────────▼────────────────────────────────────┐
│                       NVIDIA GPU Device (e.g., A100/H100)                  │
│                                                                            │
│  ┌─────────────────────── Global HBM (16 GB ~ 141 GB) ──────────────────┐  │
│  │  带宽: 0.30 TB/s (L4) ~ 2.0 TB/s (A100) ~ 4.8 TB/s (H200)            │  │
│  │  延迟: ~300–600 cycles  |  存放权重、激活、KV Cache、中间张量          │  │
│  └──────────────────────────────────┬───────────────────────────────────┘  │
│                                     ▼                                      │
│  ┌─────────────────── Shared L2 Cache (6 MB ~ 50+ MB) ──────────────────┐  │
│  └───────────────┬───────────────────────────────────┬──────────────────┘  │
│                  ▼                                   ▼                     │
│  ┌──────── SM #0 (Streaming Multiprocessor) ────┐  ┌─ SM #1 ... SM #(N-1) ┐│
│  │ ┌──────────────────────────────────────────┐ │  │  (40 ~ 132 个 SM 并行)││
│  │ │  Warp Schedulers (每 Warp = 32 Threads)   │ │  │                      ││
│  │ ├────────────────────┬─────────────────────┤ │  │                      ││
│  │ │ Register File      │ L1 / Shared Memory  │ │  │                      ││
│  │ │ (~256 KB / SM)     │ (SRAM: 96–256 KB/SM)│ │  │                      ││
│  │ │ 延迟: ~1 cycle     │ 延迟: ~20–30 cycles │ │  │                      ││
│  │ │ 带宽: ~80+ TB/s    │ 带宽: ~19–33 TB/s   │ │  │                      ││
│  │ ├────────────────────┴─────────────────────┤ │  │                      ││
│  │ │ FP32 CUDA Cores  |  FP16/BF16 Tensor Cores│ │  │                      ││
│  │ │ (标量 FMA)        |  (矩阵 MMA/WGMMA 指令) │ │  │                      ││
│  │ └──────────────────────────────────────────┘ │  └──────────────────────┘│
│  └──────────────────────────────────────────────┘                          │
└────────────────────────────────────────────────────────────────────────────┘
```

### Lab 1 五大模块与硬件瓶颈映射

| 实验模块 | 核心对象 | 主导硬件瓶颈 | 对应系统优化手段 |
|---|---|---|---|
| **Part 1** | 朴素 GEMM vs `torch.matmul` | 计时失真 + CPU 标量串行无硬件并行 | `torch.cuda.Event` + Warmup + 分块（Tiling）与 Tensor Core |
| **Part 2** | Roofline（GEMM vs GEMV） | HBM 带宽墙 vs 峰值算力墙 | 提升算术强度 AI 跨过 Ridge Point |
| **Part 3** | Gemma-3 Decoder（Prefill vs Decode） | Prefill 算力主导；Decode 权重与 KV Cache 带宽主导 | KV Cache、GQA、增大 Decode Batch Size（`B`） |
| **Part 4** | GeLU / Gemma3MLP Profiling | 逐元素中间结果反复往返 HBM + CPU Kernel 发射气泡 | Kernel Fusion、Triton/`torch.compile`、CUDA Graphs |
| **Part 5** | SDPA vs FlashAttention | $O(L^2)$ 注意力矩阵 HBM 读写与显存 OOM | SRAM 分块（Tiling）+ Online Softmax 算子融合 |

### `utils/config.py` 全系列 GPU 硬件参数与 Roofline 拐点速查表

在 Roofline 模型中，拐点（Ridge Point）定义为：

$$I_{\text{ridge}} = \frac{P_{\text{peak}}\;(\text{TFLOPS})}{\text{BW}_{\text{HBM}}\;(\text{TB/s})} \quad [\text{FLOPs/Byte}]$$

因为 $1\;\text{TFLOPS} / (1\;\text{TB/s}) = (10^{12}\;\text{FLOPs/s}) / (10^{12}\;\text{Bytes/s}) = 1\;\text{FLOPs/Byte}$，所以 `get_ridge_point()` 直接用 `tflops / bandwidth` 即可得到无量纲换算误差的精确值。下表汇总了 `GPU_SPECS` 中全部 9 款 GPU 的硬件特征与双精度拐点：

| GPU 型号 | SM 数量 | 片上 SRAM/SM | 显存容量 | HBM/GDDR 带宽 | FP32 峰值 | FP16/BF16 峰值 | FP32 Ridge Point | BF16/FP16 Ridge Point |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A6000** | 84 | 128 KB | 48 GB | 0.768 TB/s | 38.7 TFLOPS | 154.8 TFLOPS | **50.4** | **201.6** |
| **A10** | 72 | 128 KB | 24 GB | 0.600 TB/s | 31.2 TFLOPS | 125.0 TFLOPS | **52.0** | **208.3** |
| **A100 (80GB)** | 108 | 192 KB | 80 GB | 2.000 TB/s | 19.5 TFLOPS | 312.0 TFLOPS | **9.8** | **156.0** |
| **A100-40GB** | 108 | 192 KB | 40 GB | 1.555 TB/s | 19.5 TFLOPS | 312.0 TFLOPS | **12.5** | **200.6** |
| **L4** | 58 | 128 KB | 24 GB | 0.300 TB/s | 30.3 TFLOPS | 121.0 TFLOPS | **101.0** | **403.3** |
| **T4** | 40 | 96 KB | 16 GB | 0.320 TB/s | 8.1 TFLOPS | 65.0 (仅 FP16) | **25.3** | **203.1** (FP16) |
| **H100** | 132 | 256 KB | 80 GB | 3.350 TB/s | 67.0 TFLOPS | 989.0 TFLOPS | **20.0** | **295.2** |
| **H200** | 132 | 256 KB | 141 GB | 4.800 TB/s | 67.0 TFLOPS | 989.0 TFLOPS | **14.0** | **206.0** |
| **RTX 4090** | 128 | 128 KB | 24 GB | 1.008 TB/s | 82.6 TFLOPS | 165.0 TFLOPS | **81.9** | **163.7** |

<div class="callout" markdown="1">
**架构洞察：为什么 H200 相比 H100 算力不变，但 LLM 推理吞吐显著提升？**
对比上表可见，H100 与 H200 的 BF16 Tensor Core 峰值均为 **989 TFLOPS**，但 H100 的 BF16 拐点高达 **295.2 FLOPs/Byte**（计算增长远超带宽增长导致算力“喂不饱”）；H200 升级 HBM3e 将显存带宽提升至 **4.8 TB/s**（$+43\%$），把拐点拉回 **206.0 FLOPs/Byte**，使 Memory-Bound 的 Decode 阶段直接获得约 $1.43\times$ 硬件上限加速，同时在更小的 Batch Size 下即可进入 Compute-Bound 区间。
</div>

---

## 二、Part 1 硬件深度解析：CUDA 异步计时、GEMM 复杂度与分块原理

### 2.1 为什么 `time.time()` 不能直接测 GPU 算子？

PyTorch 中的 CUDA 算子执行默认是 **Host-Device 异步（Asynchronous）** 的：当 Python 执行 `y = torch.matmul(A, B)` 时，CPU 仅把内核参数与网格配置压入 CUDA Stream 的命令队列（耗时约 $5\text{–}15\;\mu\text{s}$）就立即返回下一行 Python 代码，GPU 此时可能尚未开始执行该内核。若直接用 `time.time()` 包裹，测得的只是**主机端发射耗时**而非 GPU 实际执行耗时。

`utils/benchmark.py` 采用工业界标准的 **CUDA Event + Stream 同步 + Warmup** 范式：

```text
Host Thread:  start.record() ──► launch fn() ──► end.record() ──► cuda.synchronize() (阻塞等待)
                    │                 │               │                       ▲
CUDA Stream:  ──[ Event_S ]═════[ GPU Kernels ]════[ Event_E ]────────────────┘
                                 |<─── start.elapsed_time(end) (硬件时间戳差, ms) ──>|
```

**为什么 Question 1.2 中无预热的单次计时会出现剧烈波动（特别是第一次极慢）？**
1. **CUDA 上下文与驱动冷启动（Lazy Init）**：首次调用 CUDA API 或 cuBLAS/cuDNN 内核时，驱动需加载 PTX/SASS 二进制并初始化句柄与显存工作区（Workspace）；
2. **PyTorch Caching Allocator 首次向操作系统申请显存**：首轮执行触发 `cudaMalloc`，后续轮次直接复用缓存池；
3. **GPU 动态频率爬坡（Boost Clock Ramp-Up）**：空闲 GPU 处于低功耗 P-State，经过若干 Warmup 迭代后核心频率才会稳定在满频状态；
4. **CPU / L2 Cache 与 Python 字节码预热**：对于 `gemm()` 中的纯 Python 三重循环，CPython 解释器与操作系统调度、CPU 睿频及数据缓存命中率也会引入微秒到毫秒级抖动。

### 2.2 GEMM 理论计算量（MAC/FLOPs）与理想 I/O 推导

给定矩阵 $A \in \mathbb{R}^{N \times K}$ 与 $B \in \mathbb{R}^{K \times M}$，计算 $C = AB \in \mathbb{R}^{N \times M}$：

$$C_{ij} = \sum_{k=0}^{K-1} A_{ik} B_{kj}, \quad 0 \le i < N,\; 0 \le j < M$$

- **MAC 数**：输出矩阵共 $N \times M$ 个元素，每个元素需要 $K$ 次乘累加（Multiply-Accumulate），故：
  $$\text{MAC}(A, B) = N \cdot K \cdot M$$
- **FLOPs 数**：每次 MAC 包含 1 次浮点乘法与 1 次浮点加法（2 FLOPs），故：
  $$\text{FLOPs}(A, B) = 2 \cdot N \cdot K \cdot M$$
- **理想最小 HBM I/O（假设数据复用完全在片上完成，每个元素仅读写一次）**：设每元素占 $b$ 字节（`fp32` 时 $b=4$，`fp16/bf16` 时 $b=2$），需从 HBM 读取 $A$（$NK$ 个元素）和 $B$（$KM$ 个元素），并向 HBM 写回 $C$（$NM$ 个元素）：
  $$\text{I/O}_{\text{ideal}}(A, B) = b \cdot (N K + K M + N M)\;\text{Bytes}$$

### 2.3 为什么朴素三重循环比 `torch.matmul` 慢 $10^4\times\text{–}10^6\times$？

在 Question 1.1 中，纯 Python 三重循环运行在单核 CPU 上且每步触发 CPython 字节码解释与动态类型分派；而在 GPU 上，`torch.matmul` 调用高度调优的 **cuBLAS / CUTLASS** 内核，其核心硬件优化称为 **分层分块（Hierarchical Tiling）**：

```text
Global HBM (慢, 大)                 SM Shared Memory (SRAM, 快)        Thread Register File (最快)
┌──────────────────┐               ┌───────────┐                      ┌─────────┐
│   A (N × K)      │── 合并访存 ──►│ Tile A    │── 广播/向量加载 ────►│ Reg A   │
│                  │   每次读入     │ (BM × BK) │   (无 Bank Conflict) │ (TM×1)  │
│   B (K × M)      │   BM×BK 与    │ Tile B    │                      │ Reg B   │─► Tensor Core
│                  │   BK×BN 块    │ (BK × BN) │                      │ (1×TN)  │   外积累加到 Reg C
└──────────────────┘               └───────────┘                      └────┬────┘   (TM × TN)
         ▲                                                                 │
         └──────────────────── 沿 K 维累加完所有块后，仅写回 HBM 一次 ───────┘
```

- **数据复用倍增**：每个 $B_M \times B_N$ 的输出块（Thread Block）在遍历 $K$ 维时，将 $A$ 的 $B_M \times B_K$ 子块与 $B$ 的 $B_K \times B_N$ 子块加载进片上 SRAM（Shared Memory），随后在寄存器级重复使用 $B_M$ 次和 $B_N$ 次，将全局 HBM 访存量降低约 $\frac{1}{B_M} + \frac{1}{B_N}$ 倍；
- **合并访存（Coalesced Memory Access）**：同一 Warp 内 32 个连续线程访问 HBM 中连续 128 字节缓存行（Cache Line），跑满 HBM 带宽；
- **双缓冲软件流水线（Software Pipelining / `cp.async`）**：在 Tensor Core 计算第 $t$ 块矩阵乘时，DMA 引擎异步预取第 $t+1$ 块数据至 SRAM，完全隐藏数百周期的 HBM 访存延迟。

---

## 三、Part 2 硬件深度推导：Roofline 模型、拐点与 GEMM vs GEMV

### 3.1 Roofline 性能上界方程

任意算子在给定硬件上的理论可达吞吐 $P_{\text{attainable}}$ 受限于显存带宽与计算峰值的较小者：

$$P_{\text{attainable}}(\text{AI}) = \min\!\Big(P_{\text{peak}},\; \text{BW}_{\text{HBM}} \cdot \text{AI}\Big)$$

在对数-对数（log-log）坐标系下：
- 当 $\text{AI} < I_{\text{ridge}}$：算子处于**访存受限区（Memory-Bound）**，曲线呈斜率为 1 的直线，性能与 $\text{AI}$ 成正比；
- 当 $\text{AI} \ge I_{\text{ridge}}$：算子处于**计算受限区（Compute-Bound）**，曲线呈水平平台，性能封顶于 $P_{\text{peak}}$。

### 3.2 Question 2.1.2 严格闭式推导：方阵 GEMM 的计算受限临界维度 $N$

对于方阵乘法 $A, B \in \mathbb{R}^{N \times N}$（精度每元素 $b$ 字节）：

$$\text{FLOPs} = 2 N^3, \qquad \text{I/O} = b \cdot (N^2 + N^2 + N^2) = 3 b N^2$$

因此算术强度与维度 $N$ 成**严格线性关系**：

$$\text{AI}_{\text{GEMM}}(N) = \frac{2 N^3}{3 b N^2} = \frac{2 N}{3 b}$$

代入题目条件（**A6000，`float32`**）：
- $b = 4\;\text{Bytes}$，故 $\text{AI}_{\text{GEMM}}(N) = \frac{N}{6}\;\text{FLOPs/Byte}$；
- A6000 的 FP32 峰值 $P_{\text{peak}} = 38.7\;\text{TFLOPS}$，带宽 $\text{BW} = 0.768\;\text{TB/s}$，拐点为：
  $$I_{\text{ridge}}^{\text{A6000, FP32}} = \frac{38.7}{0.768} = 50.390625\;\text{FLOPs/Byte}$$
- 令 $\text{AI}_{\text{GEMM}}(N) \ge I_{\text{ridge}}$：
  $$\frac{N}{6} \ge 50.390625 \implies N \ge 302.34375 \implies N_{\min} = 303$$

> **拓展对照**：若切换为 A6000 的 **BF16/FP16 Tensor Core**（$b=2,\; P_{\text{peak}}=154.8\;\text{TFLOPS},\; I_{\text{ridge}} = 201.5625$），则 $\text{AI} = \frac{N}{3} \ge 201.5625 \implies N_{\min} = 605$。在 H100 BF16 上（$I_{\text{ridge}} = 295.2$），则需要 $N \ge 886$ 才能跑满 Tensor Core！

### 3.3 Question 2.2 严格证明：为什么 GEMV 永远无法进入计算受限区？

考虑矩阵-向量乘 $y = A v$，其中 $A \in \mathbb{R}^{N \times N}$、$v \in \mathbb{R}^{N \times 1}$、$y \in \mathbb{R}^{N \times 1}$：

$$\text{FLOPs} = 2 N^2, \qquad \text{I/O} = b \cdot (N^2 + N + N) = b (N^2 + 2N)$$

因此 GEMV 的算术强度为：

$$\text{AI}_{\text{GEMV}}(N) = \frac{2 N^2}{b(N^2 + 2N)} = \frac{2}{b \left(1 + \frac{2}{N}\right)} < \frac{2}{b}$$

- 在 `float32`（$b=4$）下：无论 $N$ 增大到 $1024$、$8192$ 还是 $10^6$，$\text{AI}_{\text{GEMV}}(N)$ 始终被锁死在 **$0.5\;\text{FLOPs/Byte}$** 以下（具体地，$N=1024$ 时为 $0.4990$，$N=8192$ 时为 $0.4999$）！
- 在 A6000（FP32 Ridge $= 50.39$）上，GEMV 最高可达性能仅 $0.768 \times 0.5 = 0.384\;\text{TFLOPS}$，算力利用率不足 **$1\%$**；在 H100 BF16（$b=2,\; \text{AI} < 1.0,\; P_{\text{peak}} = 989\;\text{TFLOPS}$）上，GEMV 可达性能仅 $3.35\;\text{TFLOPS}$，算力利用率低至 **$0.34\%$**！
- **物理本质**：GEMV 中权重矩阵 $A$ 的每一个元素从 HBM 读进 SM 后，仅参与 **1 次乘累加（2 FLOPs）** 就被丢弃，**零权重复用（Zero Weight Reuse）**；而 GEMM 中权重矩阵 $A$ 的每个元素会被 $B$ 的 $M$ 列重复使用 $M$ 次，数据复用率提升 $M$ 倍。

---

## 四、Part 3 实战剖析：Gemma-3 解码器层、Prefill vs Decode 与源码细节

### 4.1 `Gemma3DecoderLayer` 架构流与超参数特征

与标准 Llama-2 解码器层相比，Lab 1 解剖的 `Gemma3DecoderLayer` 具有 4 个鲜明的现代大模型工程特征：

```text
hidden_states (B, L, D=640)
    │
    ├──────────────────────────────────────────┐ (Residual 1)
    ▼                                          │
[1] input_layernorm (Gemma3RMSNorm)            │
    ▼                                          │
[2] Gemma3Attention (GQA: n_h=4, n_kv=1, d=256)│
    ├─ q_proj (640 → 1024) → q_norm (d=256)    │
    ├─ k_proj (640 →  256) → k_norm (d=256)    │
    ├─ v_proj (640 →  256)                     │
    ├─ RoPE (full_attn θ=1e6 / sliding θ=1e4)  │
    ├─ KV Cache concat (dim=2) + SDPA          │
    └─ o_proj (1024 → 640)                     │
    ▼                                          │
[3] post_attention_layernorm (RMSNorm)         │
    ▼                                          │
   (+) ◄───────────────────────────────────────┘
    │
    ├──────────────────────────────────────────┐ (Residual 2)
    ▼                                          │
[4] pre_feedforward_layernorm (RMSNorm)        │
    ▼                                          │
[5] Gemma3MLP (GeGLU: D=640, I=2048)           │
    ├─ gate_proj (640 → 2048) ─► GELUTanh ─┐   │
    ├─ up_proj   (640 → 2048) ─────────────┴─(*)─► down_proj (2048 → 640)
    ▼                                          │
[6] post_feedforward_layernorm (RMSNorm)       │
    ▼                                          │
   (+) ◄───────────────────────────────────────┘
    ▼
output hidden_states (B, L, D=640)
```

> **注意两个关键配置细节（`utils/config.py`）**：
> 1. 在 `GEMMA3_270M_CONFIG` 中，`hidden_size=640`，而 `num_attention_heads * head_dim = 4 * 256 = 1024 != 640`！也就是说 $n_h \cdot d$ 并不等于 $H$，因此在编写 **Bonus 3.1 / 3.2** 时**切忌把 `q_proj` / `o_proj` 的维度硬写成 $H \times H$**，必须严格使用 `n_h * d` 与 `n_kv * d`！
> 2. Gemma-3 采用 **MQA/GQA**（270M 配置为 $n_h = 4, n_{kv} = 1$，4 倍 KV 压缩；而 `GEMMA3_PESUDO_CONFIG` 为 $n_h = 8, n_{kv} = 8$ 的标准 MHA）。

### 4.2 MLP 算术强度闭式分析：Prefill vs Decode（Q3.4.1–Q3.4.3 核心揭秘）

根据 Notebook 中 `calc_mlp_flops` 与 `calc_mlp_io`（BF16/FP16，$b=2$）的定义，设总 Token 数为 $T = B \cdot L$：

$$\text{FLOPs}_{\text{MLP}} = 6 T D I + 9 T I = T I (6D + 9)$$

$$\text{I/O}_{\text{MLP}} = 2 \Big(3 T D + 3 D I + 8 T I\Big) = 6 D I + 2 T (3D + 8I)$$

将分子分母同时除以 $T$，得到关于总 Token 数 $T = BL$ 的精确算术强度函数：

$$\text{AI}_{\text{MLP}}(T) = \frac{I(6D + 9)}{\dfrac{6DI}{T} + 2(3D + 8I)}$$

这条公式极其优雅地同时解释了 **Question 3.4.1、3.4.2、3.4.3** 的全部实验现象（代入 Gemma-3-270M：$D=640, I=2048$）：

1. **为什么 Decode 处于访存受限、Prefill 处于计算受限（Q3.4.1）？**
   - 定义特征拐点 Token 数 $T_0 = \frac{6DI}{2(3D + 8I)} = \frac{3DI}{3D + 8I} = \frac{3 \times 640 \times 2048}{3 \times 640 + 8 \times 2048} \approx \mathbf{214.8}\;\text{tokens}$。
   - **Decode 阶段**（如 $B=8, L=1 \implies T = 8 \ll T_0$）：输入形状为 $(B, 1, D)$，线性投影退化为瘦矩阵/近似 **GEMV**。此时分母由权重访存项 $\frac{6DI}{T}$ 绝对主导，$\text{AI}_{\text{MLP}}(T) \approx \frac{6DI}{6DI/T} = T$（$T=8$ 时 $\text{AI} \approx 7.72\;\text{FLOPs/Byte}$），远低于 A6000 BF16 拐点（201.6）与 FP32 拐点（50.4），**严重访存受限**。
   - **Prefill 阶段**（如 $B=8, L=2048 \implies T = 16384 \gg T_0$）：输入形状为 $(B, L, D)$，线性投影是大规模 **GEMM**，权重从 HBM 读取一次后被 $16384$ 个 Token 共同复用，分母权重项 $\frac{6DI}{T}$ 几乎归零，$\text{AI}_{\text{MLP}} \approx 212.5\;\text{FLOPs/Byte}$，越过 A6000 的 BF16 拐点（201.6），进入**计算受限区**。

2. **Decode 扫描 Batch Size $B \in \{1, 4, 16, 64\}$（Q3.4.2）**：
   - 代入公式得：$B=1 \to \text{AI}=1.00$；$B=4 \to \text{AI}=3.94$；$B=16 \to \text{AI}=14.95$；$B=64 \to \text{AI}=49.36\;\text{FLOPs/Byte}$。
   - **核心规律**：在 $B \ll 215$ 区间，增大 Batch Size $B$ 使权重复用倍数线性增加，$\text{AI}$ 几乎与 $B$ 成正比向右推进，单位时间生成的总 Token 吞吐随 $B$ 近似线性放大，而单步延迟几乎不变——这正是大模型推理引擎（vLLM / TensorRT-LLM）采用 **Continuous Batching** 的第一性原理！

3. **Prefill 扫描序列长度 $L_q \in \{64, 256, 1024, 4096\}$（$B=32$，Q3.4.3）**：
   - 此时 $T = 32 L_q \in \{2048, 8192, 32768, 131072\}$，均已远大于 $T_0 \approx 214.8$！
   - 代入精确值：$L_q=64 \to 194.9$；$L_q=256 \to 209.9$；$L_q=1024 \to 213.9$；$L_q=4096 \to 215.0\;\text{FLOPs/Byte}$。
   - **关键发现（很多同学容易答错！）**：虽然 $L_q$ 放大了 $64\times$，但 **MLP 的算术强度几乎不再增长，而是迅速收敛到一个渐近天花板**：
     $$\lim_{T \to \infty} \text{AI}_{\text{MLP}}(T) = \frac{I(6D+9)}{2(3D+8I)} \approx \mathbf{215.3\;\text{FLOPs/Byte}}$$
   - **为什么会饱和？** 因为分母中的激活读写项 $2T(3D + 8I)$ 同样与 $T$ 线性增长！特别是未融合的 `act_fn`（$4TI$）与 `gate_up`（$6TI$）贡献了高达 $10TI$ 的 HBM 字节读写（占极限总 I/O 的 $55\%$）。如果通过 Part 4 的 **算子融合** 把 `act_fn + gate_up` 融合，可消除大量中间激活 HBM 往返，把 MLP 的渐近 AI 天花板抬升至 $300+$ FLOPs/Byte，从而在 H100（Ridge $= 295.2$）上也彻底跨入 Compute-Bound！

### 4.3 交互探索：Decode 阶段 KV Cache 显存与 HBM 带宽地板

在 Attention 路径的 Decode 阶段，除了模型权重，每生成一个新 Token 还必须将历史所有 $L_{kv}$ 个 Token 的 Key/Value Cache 从 HBM 完整读取一遍。调节下方上下文长度、KV 精度与 GQA 头数，直观感受长上下文 Decode 的显存压力与 H100 访存延迟下界：

<div data-widget="mit-kv-budget"></div>

### 4.4 `utils/` 官方源码工程细节剖析

阅读 `utils/config.py` 与 `utils/model.py` 时，有三个值得关注的实战工程设计：
1. **向后兼容垫片（Compatibility Shims，`utils/config.py` L13–L55）**：针对 `transformers==4.57.6` 缺少 `main` 分支新增的 `Gemma3TextConfig.convert_rope_params_to_dict` 与 `transformers.utils.generic.maybe_autocast`，源码通过 `if not hasattr(...)` 做了 Monkey-Patch 回移植，既兼容 4.57.x 又对新版本保持无副作用（no-op）。
2. **`multi_layer_*_forward` 复用单层权重（`utils/model.py` L58–L67）**：为避免在 24–40 GB GPU 上为测试 26 层延迟而分配 26 份权重导致 OOM，函数循环调用同一个 `layer` 对象 26 次（注：实际多卡/真实 26 层模型因 L2 Cache 无法跨层命中权重，真实延迟会略高于复用单层，但趋势完全一致）。
3. **KV Cache 拼接与参数名细节（`utils/model.py` L49–L55 与 Notebook `Gemma3Attention`）**：`decode_forward` 传入了关键字参数 `cache_positions=cache_positions`（复数），而被 `Gemma3Attention.forward` 的 `**kwargs` 吸收；在自定义 `Gemma3Attention` 中，KV 缓存拼接是通过直接读取 `past_key_values.layers[self.layer_idx].keys` 并 `torch.cat` 实现的（而非调用 `StaticCache.update()`）。阅读源码时识别这一差异，有助于避免在魔改 `model.py` 或写 **Bonus 4.2** 时踩坑。

---

## 五、Part 4 硬件级剖析：PyTorch Profiler、算子融合、`torch.compile` 与 CUDA Graphs

### 5.1 从硬件访存本质看算子融合（Kernel Fusion）：以 GeLU 为例

Tanh 近似 GeLU 的数学表达式为：

$$\text{GELU}(x) \approx 0.5 x \left[1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right]$$

假设输入张量 $x \in \mathbb{R}^{10^6}$（FP32，占用 **$4\;\text{MB}$**）。对比两种执行方式在 GPU 存储层次上的数据流：

```text
[A] 未融合 Eager 实现 (gelu_tanh_python): 约 8 个独立 CUDA Kernels
HBM ──(4MB)──► SM [ x^3 ]        ──(4MB)──► HBM   (Kernel 1: pow)
HBM ──(4MB)──► SM [ * 0.044715 ] ──(4MB)──► HBM   (Kernel 2: mul)
HBM ──(8MB)──► SM [ x + ... ]    ──(4MB)──► HBM   (Kernel 3: add)
HBM ──(4MB)──► SM [ * sqrt(2/π) ]──(4MB)──► HBM   (Kernel 4: mul)
HBM ──(4MB)──► SM [ tanh(...) ]  ──(4MB)──► HBM   (Kernel 5: tanh)
HBM ──(4MB)──► SM [ 1 + ... ]    ──(4MB)──► HBM   (Kernel 6: add)
HBM ──(4MB)──► SM [ 0.5 * x ]    ──(4MB)──► HBM   (Kernel 7: mul)
HBM ──(8MB)──► SM [ * ... ]      ──(4MB)──► HBM   (Kernel 8: mul)
总 HBM 流量 ≈ 18 × 4 MB = 72 MB  |  CPU 发射 8 次 cudaLaunchKernel

[B] 融合实现 (F.gelu 或 torch.compile 生成的 Triton Kernel): 仅 1 个 CUDA Kernel
HBM ──(4MB 读一次)──► SM Registers [ 全部 8 步算术与 SFU tanh 在寄存器内连续完成 ] ──(4MB 写一次)──► HBM
总 HBM 流量 = 2 × 4 MB = 8 MB (减少 9×!)  |  CPU 发射 1 次 cudaLaunchKernel (减少 8×!)
```

- **算术强度跃升**：非融合 GeLU 每个 Kernel 的 $\text{AI} \approx \frac{1\;\text{FLOP}}{8\text{–}12\;\text{Bytes}} \approx 0.08\text{–}0.125\;\text{FLOPs/Byte}$；融合后 $\text{AI} = \frac{8\text{–}10\;\text{FLOPs}}{8\;\text{Bytes}} \approx 1.0\text{–}1.25\;\text{FLOPs/Byte}$（虽然仍是 Memory-Bound，但 HBM 流量锐减 $\sim 9\times$，且消除了 7 次发射开销，因此在 GPU 上实测通常可获得 **$4\times\text{–}8\times$** 端到端加速）。

### 5.2 `torch.compile`（TorchInductor + Triton）与 CUDA Graphs 发射流水线对比

观察 Perfetto (`https://ui.perfetto.dev/`) 时间线时，若发现相邻 GPU 内核块之间存在大量空白间隙（GPU Idle Bubbles），通常说明程序处于 **CPU Launch Overhead Bound（发射受限）**，这在中小 Batch 的 Decode 阶段尤为致命。

```text
1. Eager Mode (未编译 MLP): 多小核 + CPU 发射气泡
CPU: [L1][L2][L3][L4][L5][L6][L7][L8][L9][L10]
GPU:   [gate_mm]..[up_mm]..[k1][k2][k3][k4][k5][k6][mul]..[down_mm]
                          ↑ 大量短核与空白间隙 (launch latency > kernel duration)

2. torch.compile(mode="max-autotune-no-cudagraphs"): 算子融合 + GEMM Autotune
CPU: [L1]     [L2]     [L3]          [L4]
GPU:   [gate_mm] [up_mm] [triton_fused_gelu_mul] [down_mm]
       (元素级算子全部融合成 1 个 Triton Kernel; 但 CPU 仍需逐个发射 4 次)

3. torch.compile(mode="max-autotune") + CUDA Graphs: 单次整图回放
CPU: [cudaGraphLaunch] ──────────────────────────► (CPU 几乎零开销，立刻释放)
GPU:   [gate_mm][up_mm][triton_fused_gelu_mul][down_mm]
       (内核紧贴无缝衔接，消除全部 Host-Device 发射间隙!)
```

<div class="callout" markdown="1">
**CUDA Graphs 关键工程机制与约束**：
1. **为什么 Bonus 4.4.2 必须在 `with torch.no_grad():` 下运行？** 在开启梯度跟踪时，TorchInductor 的 CUDAGraph Trees 会保留前向保存的激活缓冲区以等待反向传播（Backward），若循环中只跑前向不跑反向，缓存池与生命周期校验会阻止 CUDA Graph 复用（Fallback 回普通逐核发射）。
2. **CUDA Graphs 的三大静态前提**：捕获期间的输入张量**形状（Shape）与显存地址**必须固定（动态 Shape 需通过多套桶状 Graph 或 Padding 处理），图内**不能有 CPU-GPU 同步**（如 `.item()`、`torch.cuda.synchronize()` 或数据依赖的 Python `if` 分支），且**不能动态调用 `cudaMalloc`**。
</div>

---

## 六、Part 5 硬件级算法突破：FlashAttention（IO-Aware Tiling + Online Softmax）

### 6.1 标准 SDPA 的 $O(L^2)$ 显存墙与 HBM 流量账单

标准缩放点积注意力按三步显式物化（Materialize）中间大矩阵：

$$S = \frac{Q K^T}{\sqrt{d}} \in \mathbb{R}^{B \times H \times L \times L}, \qquad P = \text{softmax}(S) \in \mathbb{R}^{B \times H \times L \times L}, \qquad O = P V \in \mathbb{R}^{B \times H \times L \times d}$$

以 Part 5 基准配置（$B=1,\; H=16,\; d=128,\; \text{FP16 } b=2$）计算不同序列长度下的显存占用：

| 序列长度 $L$ | 单个 $S$ 矩阵理论大小 ($H L^2 \cdot 2\text{ B}$) | $Q, K, V, O$ 合计 ($4 H L d \cdot 2\text{ B}$) | 标准 SDPA 实际峰值估算（含 $S, P$ 及 FP32 Softmax 临时缓冲） | 常见 GPU 状态 |
|---:|---:|---:|---:|---|
| 512 | 8.39 MB | 8.39 MB | ~0.04 GB | 轻松运行 |
| 2,048 | 134.2 MB | 33.6 MB | ~0.55 GB | 正常 |
| 4,096 | 536.9 MB | 67.1 MB | ~2.2 GB | 正常 |
| 8,192 | 2.15 GB | 134.2 MB | ~8.6 GB | 16 GB T4 接近吃紧 |
| 16,384 | **8.59 GB** | 268.4 MB | **~25–34 GB** | **T4 (16GB) / A10 / 4090 (24GB) 直接 OOM** |
| 32,768 | **34.36 GB** | 536.9 MB | **~100+ GB** | **A100-40GB / A6000 (48GB) / A100-80GB 全部 OOM** |

可以看到，即使输入输出张量 $Q, K, V, O$ 在 $L=32768$ 时总共只占 **0.54 GB**，标准 SDPA 却因为必须把 $S$ 和 $P$ 写入 HBM 而消耗超过 **100 GB** 显存，且 HBM 总访存量达到 $\Theta(B H (L d + L^2))$！对于 Softmax 这一步，算术强度极低（每个元素仅几步标量指数/加法却反复读写 HBM），将整个注意力模块拖入深度 Memory-Bound。

### 6.2 FlashAttention 核心数学推导：Online Softmax + SRAM 分块

FlashAttention 的核心思想是**绝不将 $L \times L$ 的 $S$ 与 $P$ 写入片外 HBM**，而是根据 SM 片上 SRAM 容量 $M$（如 A100 192 KB/SM、H100 256 KB/SM），将 $Q$ 按行切分为块大小 $B_r$，将 $K, V$ 按行切分为块大小 $B_c$（均满足 $B_r d, B_c d, B_r B_c \lesssim M$），在单个融合内核中于 SRAM 内完成局部 $S_{ij} = Q_i K_j^T / \sqrt{d}$、Softmax 归约与 $P_{ij} V_j$ 累加。

**难点在于**：Softmax 的分母 $\sum_{k=1}^{L} e^{S_{ik} - m_i}$ 依赖整行的全局最大值 $m_i$ 与全局指数和 $\ell_i$，而分块循环每次只见到一小块 $K_j, V_j$！

**Online Softmax 精确递推推导**：
假设处理完前 $j-1$ 个 $K,V$ 分块后，我们在 SM 寄存器/SRAM 中维护了三个仅占 $O(B_r)$ 空间的统计量：
- 当前行最大值 $m_i^{\text{old}}$；
- 当前指数和 $\ell_i^{\text{old}} = \sum_{t \in \text{prev}} e^{S_{it} - m_i^{\text{old}}}$；
- 当前已归一化的局部输出 $O_i^{\text{old}} = \frac{1}{\ell_i^{\text{old}}} \sum_{t \in \text{prev}} e^{S_{it} - m_i^{\text{old}}} V_t$。

现在加载第 $j$ 块 $K_j, V_j$ 至 SRAM，计算当前块得分 $S_{ij} = \frac{Q_i K_j^T}{\sqrt{d}}$，并求局部最大值 $\tilde{m}_{ij} = \text{rowmax}(S_{ij})$、未归一化权重 $\tilde{P}_{ij} = \exp(S_{ij} - \tilde{m}_{ij})$ 与局部和 $\tilde{\ell}_{ij} = \text{rowsum}(\tilde{P}_{ij})$。

为了在不重读历史 $S$ 的情况下合并新旧两块，更新全局最大值为：

$$m_i^{\text{new}} = \max\!\left(m_i^{\text{old}},\; \tilde{m}_{ij}\right)$$

利用指数恒等式 $e^{x - m^{\text{new}}} = e^{m^{\text{old}} - m^{\text{new}}} \cdot e^{x - m^{\text{old}}}$ 对新旧两项同时做**重缩放（Rescaling）**：

$$\ell_i^{\text{new}} = e^{m_i^{\text{old}} - m_i^{\text{new}}} \ell_i^{\text{old}} + e^{\tilde{m}_{ij} - m_i^{\text{new}}} \tilde{\ell}_{ij}$$

$$O_i^{\text{new}} = \text{diag}(\ell_i^{\text{new}})^{-1} \left( \text{diag}(\ell_i^{\text{old}}) \, e^{m_i^{\text{old}} - m_i^{\text{new}}} \, O_i^{\text{old}} + e^{\tilde{m}_{ij} - m_i^{\text{new}}} \, \tilde{P}_{ij} V_j \right)$$

当遍历完所有 $T_c = \lceil L / B_c \rceil$ 个块后，$O_i$ 与标准全局 Softmax 注意力**在数学上完全精确等价（Zero Approximation）**，最终仅将 $O_i$ 写回 HBM 一次！（FlashAttention-2 进一步把外循环改为遍历 $Q_i$、内循环遍历 $K_j, V_j$，并将最后的 $\text{diag}(\ell_i)^{-1}$ 除法推迟到全部内循环结束后只执行一次，彻底消除 $O_i$ 的反复 HBM 读写并减少非矩阵乘指令。）

### 6.3 复杂度与 Roofline 演进总结

| 维度 | 标准 SDPA | FlashAttention | 物理本质 |
|---|---|---|---|
| **额外显存复杂度** | $O(B H L^2)$ | **$O(B H L)$**（仅保存每行 logsumexp） | 彻底消除 $S, P$ 在 HBM 中的物化 |
| **HBM 访存复杂度** | $\Theta(B H (L d + L^2))$ | **$\Theta\!\left(B H \dfrac{L^2 d^2}{M}\right)$** | 当 $M \gg d^2$ 时（如 A100 $M=192\text{ KB}$, $d=128$），访存量缩减 $5\times\text{–}9\times$ |
| **CUDA Kernel 数量** | 多个分离核（bmm + div + softmax + bmm 等） | **1 个融合内核** | 零中间结果落盘 + 最小化 Launch 开销 |
| **随序列长度 $L$ 的加速比趋势** | $L$ 越大，二次项 $L^2$ HBM 读写占比越接近 $100\%$ | 始终将 $S_{ij}, P_{ij}$ 留在片上 SRAM，计算逼近 Tensor Core 峰值 | 序列越长，SDPA 带宽墙越惨重，FlashAttention **加速比单调扩大**（典型 $2\times\text{–}6\times$） |

---

## 七、完整参考实现、闭式答卷与工程排坑清单

以下折叠块提供 `lab1.ipynb` 全部必做题与 Bonus 题的完整可运行参考代码、严格数值校验及高频排坑指南。建议先独立在 Notebook 中推导实现，再展开核对。

{% details 完整参考实现：Part 1 & Part 2（GEMM、延迟基准、MAC/I/O 与 Roofline） %}

#### Question 1.1：朴素三重循环 GEMM
```python
def gemm(A, B):
    """
    A: (N, K), B: (K, M) -> C: (N, M) on A's device and dtype.
    Plain Python triple loop (no NumPy/SciPy/PyTorch matmul APIs).
    """
    N, K = A.shape
    K2, M = B.shape
    assert K == K2, f"Incompatible shapes: {A.shape} vs {B.shape}"

    a_list = A.detach().cpu().tolist()
    b_list = B.detach().cpu().tolist()
    c_list = [[0.0] * M for _ in range(N)]

    for i in range(N):
        ai = a_list[i]
        ci = c_list[i]
        for k in range(K):
            aik = ai[k]
            bk = b_list[k]
            for j in range(M):
                ci[j] += aik * bk[j]

    return torch.tensor(c_list, device=A.device, dtype=A.dtype)
```
> 注：循环顺序写成 `i-k-j` 相比 `i-j-k` 在 Python 列表索引与 CPU 缓存局部性上更友好，结果完全一致。

#### Question 1.2：连续单次计时波动分析
```python
a = torch.randn(64, 64, dtype=torch.float32, device=device)
b = torch.randn(64, 64, dtype=torch.float32, device=device)

single_shot_ms = []
for run in range(10):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    _ = gemm(a, b)
    end.record()
    torch.cuda.synchronize()
    elapsed = start.elapsed_time(end)
    single_shot_ms.append(elapsed)
    print(f"Run {run:2d}: {elapsed:.3f} ms")
```
**参考分析要点**：
1. 首次运行的耗时往往明显高于后续运行（包含 CUDA Context / Event / 显存分配器初始化与 CPU/GPU 频率冷启动开销）；
2. 即使后续各次运行，单次测量结果仍存在明显方差（受操作系统调度、Python GC、PCIe D2H/H2D 抖动及 GPU 动态调频影响）；
3. 因此严谨的 GPU 基准测试必须先执行 `warmup` + `torch.cuda.synchronize()`，再进行多次 `repeat` 取均值（或中位数/P50）。

#### Question 1.3：`gemm_mac`
```python
def gemm_mac(x, y):
    N, K = x.shape
    K2, M = y.shape
    assert K == K2
    return N * K * M
```
**公开测试核验**：`512 * 512 * 512 = 134,217,728`；`512 * 256 * 512 = 67,108,864`（全部通过）。

#### Question 1.4：`gemm_io`（FP32，每元素 4 字节）
```python
def gemm_io(A, B):
    N, K = A.shape
    K2, M = B.shape
    assert K == K2
    bytes_per_elem = 4  # fp32
    return bytes_per_elem * (N * K + K * M + N * M)
```
**公开测试核验**：
- `(512,512)@(512,512)`: `4 * (262144 + 262144 + 262144) = 3,145,728` ✓
- `(512,256)@(256,512)`: `4 * (131072 + 131072 + 262144) = 2,097,152` ✓
- `(128,256)@(256,512)`: `4 * (32768 + 131072 + 65536) = 917,504` ✓

#### Question 2.1.1：GEMM Roofline 绘图
```python
Ns = [1024, 2048, 4096, 8192]
gpu_name = "A6000"
gpu_spec = GPU_SPECS[gpu_name]
peak_flops = gpu_spec["fp32_tflops"]
peak_bandwidth = gpu_spec["memory_bandwidth_tb_s"]

ai_gemm = {}
for N in Ns:
    flops = 2 * (N ** 3)
    io_bytes = 4 * (3 * (N ** 2))
    ai_gemm[f"GEMM_{N}"] = flops / io_bytes  # = N / 6

plot_roofline(gpu_name, peak_flops, peak_bandwidth, operations=ai_gemm,
              title=f"GEMM Roofline (FP32) - {gpu_name}")
```

#### Question 2.1.2：A6000 FP32 下 GEMM 计算受限阈值
- $\text{AI}(N) = \frac{2N^3}{4 \cdot 3N^2} = \frac{N}{6}\;\text{FLOPs/Byte}$
- $I_{\text{ridge}} = \frac{38.7\;\text{TFLOPS}}{0.768\;\text{TB/s}} = 50.390625\;\text{FLOPs/Byte}$
- 令 $\frac{N}{6} \ge 50.390625 \implies N \ge 302.34 \implies \mathbf{N \ge 303}$。

#### Question 2.2：GEMV Roofline 绘图与分析
```python
ai_gemv = {}
for N in Ns:
    flops = 2 * (N ** 2)
    io_bytes = 4 * (N ** 2 + 2 * N)
    ai_gemv[f"GEMV_{N}"] = flops / io_bytes  # = N / (2 * (N + 2)) < 0.5

plot_roofline(gpu_name, peak_flops, peak_bandwidth, operations=ai_gemv,
              title=f"GEMV Roofline (FP32) - {gpu_name}")
```
**核心发现**：四个尺寸的 GEMV 落点全部高度重叠在 $\text{AI} \approx 0.5\;\text{FLOPs/Byte}$ 处，远在拐点（50.39）左侧，属于极端 Memory-Bound；增大矩阵维度 $N$ 无法改善 GEMV 的算术强度与硬件计算利用率。

{% enddetails %}

{% details 完整参考实现：Part 3（SDPA、Gemma3Attention 全模块 MAC/I/O 与 Prefill/Decode Roofline） %}

#### Question 3.1：`scaled_dot_product_attention` 与 `calc_attn_mac`
```python
import math

def scaled_dot_product_attention(q, k, v, attn_mask=None):
    # q: (B, H, L_q, D_h), k/v: (B, H, L_kv, D_h)
    d_h = q.shape[-1]
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_h)
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask
    attn_weights = torch.softmax(scores, dim=-1)
    return torch.matmul(attn_weights, v)

def calc_attn_mac(B, H, L_q, L_kv, D_h):
    qk = B * H * L_q * L_kv * D_h
    softmax = 0
    attn_v = B * H * L_q * L_kv * D_h
    return qk + softmax + attn_v
```
**公开测试核验**：`1 * 4 * 173 * 256 * 128 * 2 = 45,350,912` ✓。

#### Bonus 3.1：完整 `Gemma3Attention` 模块 MAC（支持 GQA）
```python
def calc_attn_module_mac(batch_size, query_len, kv_len, gemma_config):
    """
    Assumptions:
    - With KV cache (standard prefill S_q=S_kv, or decode S_q=1, S_kv=past+1):
      q_proj, k_proj, v_proj, o_proj all project the `query_len` incoming tokens.
    - Non-MAC elementwise ops (q_norm, k_norm, RoPE, softmax) contribute 0 MACs.
    """
    B = batch_size
    S_q = query_len
    S_kv = kv_len
    H = gemma_config.hidden_size
    n_h = gemma_config.num_attention_heads
    n_kv = gemma_config.num_key_value_heads
    d = gemma_config.head_dim

    q_proj = B * S_q * H * (n_h * d)
    k_proj = B * S_q * H * (n_kv * d)
    v_proj = B * S_q * H * (n_kv * d)
    sdpa = calc_attn_mac(B, n_h, S_q, S_kv, d)  # 2 * B * n_h * S_q * S_kv * d
    o_proj = B * S_q * (n_h * d) * H
    return q_proj + k_proj + v_proj + sdpa + o_proj
```
> 注：若考虑无 KV Cache 的 Decode（即 `use_kv_cache=False`），`k_proj` 与 `v_proj` 需对全部 $S_{kv}$ 个 Token 重算，相应项中的 `S_q` 替换为 `S_kv`，注释中写明假设即可获满分。

#### Question 3.2：标准 SDPA 的 I/O（FP32）
```python
def calc_attn_io(B, H, L_q, L_kv, D_h):
    """
    Assumptions (following notebook hint):
    - All tensors in fp32 (4 bytes/elem).
    - q @ k.T: read Q (B,H,L_q,D_h), read K (B,H,L_kv,D_h), write S (B,H,L_q,L_kv).
    - softmax (incl. scaling): 5 * (B * H * L_q * L_kv) * 4 bytes per hint.
    - attn @ v: read P (B,H,L_q,L_kv), read V (B,H,L_kv,D_h), write O (B,H,L_q,D_h).
    """
    bytes_per_elem = 4
    qk_io = (B * H * L_q * D_h + B * H * L_kv * D_h + B * H * L_q * L_kv) * bytes_per_elem
    softmax_io = 5 * (B * H * L_q * L_kv) * bytes_per_elem
    attn_v_io = (B * H * L_q * L_kv + B * H * L_kv * D_h + B * H * L_q * D_h) * bytes_per_elem
    return qk_io + softmax_io + attn_v_io
```
> 化简公式：$\text{I/O}_{\text{SDPA}} = 4 \cdot B H (2 L_q D_h + 2 L_{kv} D_h + 7 L_q L_{kv})$ 字节（若将 `/ sqrt(d)` 额外计作一次未融合读写，则多 $+2 B H L_q L_{kv} \cdot 4$，注明即可）。

#### Bonus 3.2：完整 `Gemma3Attention` Prefill 阶段 I/O（BF16，忽略权重加载）
```python
def calc_attn_module_io(batch_size, query_len, kv_len, gemma_config):
    """
    Prefill stage (S_q = S_kv), bfloat16 (2 bytes/elem), excluding model weight loads.
    """
    B = batch_size
    S_q = query_len
    S_kv = kv_len
    H = gemma_config.hidden_size
    n_h = gemma_config.num_attention_heads
    n_kv = gemma_config.num_key_value_heads
    d = gemma_config.head_dim
    b = 2  # bf16

    # Linear projections (activation read + output write, weights excluded)
    q_proj_io = (B * S_q * H + B * S_q * n_h * d) * b
    k_proj_io = (B * S_kv * H + B * S_kv * n_kv * d) * b
    v_proj_io = (B * S_kv * H + B * S_kv * n_kv * d) * b
    o_proj_io = (B * S_q * n_h * d + B * S_q * H) * b

    # Q/K RMSNorm (read + write)
    q_norm_io = 2 * (B * S_q * n_h * d) * b
    k_norm_io = 2 * (B * S_kv * n_kv * d) * b

    # RoPE: read Q, K, cos, sin + write rotated Q, K
    rope_io = (2 * B * S_q * n_h * d + 2 * B * S_kv * n_kv * d + 2 * B * S_q * d) * b

    # SDPA in bf16 (standard materialized SDPA, K/V expanded to n_h heads)
    qk_io = (B * n_h * S_q * d + B * n_h * S_kv * d + B * n_h * S_q * S_kv) * b
    softmax_io = 5 * (B * n_h * S_q * S_kv) * b
    attn_v_io = (B * n_h * S_q * S_kv + B * n_h * S_kv * d + B * n_h * S_q * d) * b

    return q_proj_io + k_proj_io + v_proj_io + q_norm_io + k_norm_io + rope_io + qk_io + softmax_io + attn_v_io + o_proj_io
```

#### Question 3.4.2 & 3.4.3：扫 Batch Size $B$ 与扫 Prefill 长度 $L_q$ 代码
```python
# Question 3.4.2: Vary Batch Size B in Decode (L_q = 1)
Bs = [1, 4, 16, 64]
D, I = GEMMA3_270M_CONFIG.hidden_size, GEMMA3_270M_CONFIG.intermediate_size
ai_decode_bs = {
    f"decode_B={B}": calc_mlp_flops(B, 1, D, I) / calc_mlp_io(B, 1, D, I)
    for B in Bs
}
plot_roofline(gpu_name, gpu_spec["bf16_tflops"] or gpu_spec["fp16_tflops"],
              peak_bandwidth, operations=ai_decode_bs,
              title=f"MLP Decode Roofline vs Batch Size - {gpu_name}")

# Question 3.4.3: Vary Prefill Length L_q (B = 32)
B = 32
Ls = [64, 256, 1024, 4096]
ai_prefill_ls = {
    f"prefill_L={L}": calc_mlp_flops(B, L, D, I) / calc_mlp_io(B, L, D, I)
    for L in Ls
}
plot_roofline(gpu_name, gpu_spec["bf16_tflops"] or gpu_spec["fp16_tflops"],
              peak_bandwidth, operations=ai_prefill_ls,
              title=f"MLP Prefill Roofline vs Seq Length - {gpu_name}")
```

{% enddetails %}

{% details 完整参考实现：Part 4 & Part 5（GeLU 融合、Profiler、CUDA Graphs 与 FlashAttention 剖析） %}

#### Question 4.3.1 & 4.3.2：手写 Tanh 近似 GeLU 与延迟基准测试
```python
import math

def gelu_tanh_python(input):
    return 0.5 * input * (
        1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0)))
    )

x = torch.randn(1000000, device="cuda")
python_gelu_latency = benchmark_latency(gelu_tanh_python, x)
pytorch_gelu_latency = benchmark_latency(
    lambda t: torch.nn.functional.gelu(t, approximate="tanh"), x
)
print(f"Python GeLU latency:  {python_gelu_latency:.6f} ms")
print(f"PyTorch GeLU latency: {pytorch_gelu_latency:.6f} ms")
```

#### Question 4.3.3 & 4.3.4：PyTorch Profiler 对比解释
```python
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=default_schedule) as prof_py:
    for _ in range(10):
        _ = gelu_tanh_python(x)
        prof_py.step()
    torch.cuda.synchronize()

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=default_schedule) as prof_pt:
    for _ in range(10):
        _ = torch.nn.functional.gelu(x, approximate="tanh")
        prof_pt.step()
    torch.cuda.synchronize()

print("=== Python Unfused GeLU ===")
print(prof_py.key_averages().table(sort_by="cuda_time_total", row_limit=15))
print("Kernel counts:", count_cuda_kernels(prof_py))

print("=== PyTorch Fused GeLU ===")
print(prof_pt.key_averages().table(sort_by="cuda_time_total", row_limit=15))
print("Kernel counts:", count_cuda_kernels(prof_pt))
```
**核心结论**：
- `gelu_tanh_python` 每次前向发射 ~8 个独立的逐元素 CUDA 内核（`pow`, `mul`, `add`, `mul`, `tanh`, `add`, `mul`, `mul`），每次都将 $10^6 \times 4\;\text{B} = 4\;\text{MB}$ 中间结果写回 HBM 再重新读取，同时累积 8 倍 CPU 内核发射开销；
- `F.gelu(..., approximate="tanh")` 仅发射 **1 个融合 CUDA 内核**（如 `GeluKernelImpl`），每元素仅从 HBM 读 1 次、在 SM 寄存器内完成全部运算并写回 HBM 1 次，延迟通常快 **$4\times\text{–}8\times$**。

#### Question 4.4.1 & Bonus 4.4.2：编译后的 MLP 与 CUDA Graphs 剖析
```python
# Question 4.4.1: max-autotune-no-cudagraphs
batch_size, seq_len = 4, 1024
hidden_size = GEMMA3_270M_CONFIG.hidden_size
x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=half_dtype)

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=default_schedule) as prof_c:
    with torch.no_grad():
        for _ in range(10):
            _ = compiled_mlp(x)
            prof_c.step()
    torch.cuda.synchronize()

print(prof_c.key_averages().table(sort_by="cuda_time_total", row_limit=20))
prof_c.export_chrome_trace("mlp_compiled_no_cg.json")

# Bonus 4.4.2: max-autotune (with CUDA Graphs)
mlp_cg = torch.compile(
    Gemma3MLP(GEMMA3_270M_CONFIG).to(device=device, dtype=half_dtype),
    mode="max-autotune"
)
with torch.no_grad():
    for _ in range(3):
        _ = mlp_cg(x)  # 触发编译与 Graph 捕获
torch.cuda.synchronize()

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=default_schedule) as prof_cg:
    with torch.no_grad():
        for _ in range(10):
            _ = mlp_cg(x)
            prof_cg.step()
    torch.cuda.synchronize()

print(prof_cg.key_averages().table(sort_by="cuda_time_total", row_limit=20))
prof_cg.export_chrome_trace("mlp_compiled_cudagraphs.json")
```
**对比变化要点**：
1. `max-autotune-no-cudagraphs` 将 `GELUTanh` 与门控乘法 `* up_x` 融合成单个 **Triton Pointwise Kernel**（大幅削减内核总数与中间激活 HBM 流量），并在 SM 数充足的 GPU（如 A100/A6000/H100）上对 3 个线性层 GEMM 进行模板自动调优；
2. 进一步开启 CUDA Graphs（`max-autotune`）后，Perfetto 时间线中 CPU 侧的多次 `cudaLaunchKernel` 合并为单个 **`cudaGraphLaunch`**，GPU 侧各核之间几乎零间隙连续执行。

#### Bonus 4.2：完整 `Gemma3DecoderLayer` Decode 阶段剖析
```python
B, L = 8, 1024
cfg = GEMMA3_270M_CONFIG
dec_layer = Gemma3DecoderLayer(cfg, layer_idx=5).to(device="cuda", dtype=half_dtype)
rope = Gemma3RotaryEmbedding(cfg, layer_type="full_attention")

# 先执行一次 Prefill 填充 KV Cache
p_in, p_pos = create_prefill_inputs(B, L, cfg.hidden_size, half_dtype, "cuda")
p_emb = get_position_embeddings(p_in, p_pos, rope, "full_attention")
kv_cache = initialize_kv_cache(cfg, max_cache_len=L + 32)
_ = prefill_forward(dec_layer, p_in, p_pos, p_emb, kv_cache)

# 构造 Decode 单步输入并剖析
d_in, d_pos, d_cpos = create_decode_inputs_with_cache(B, L, cfg.hidden_size, half_dtype, "cuda")
d_emb = get_position_embeddings(d_in, d_pos, rope, "full_attention")

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=default_schedule) as prof_dec:
    for _ in range(10):
        _ = decode_forward(dec_layer, d_in, d_pos, d_emb, True, kv_cache, d_cpos, None)
        prof_dec.step()
    torch.cuda.synchronize()

print(prof_dec.key_averages().table(sort_by="cuda_time_total", row_limit=25))
prof_dec.export_chrome_trace("decoder_decode_trace.json")
```

#### Bonus 5.1 & 5.2：Flash Attention 满分分析要点
- **Bonus 5.1**：
  1. **显存复杂度**：$O(B \cdot H \cdot L^2)$（按序列长度 $L$ 呈二次方增长）；
  2. **OOM 临界长度**：在 $B=1, H=16, D_h=128$, FP16 下，16 GB T4 / 24 GB L4·A10 通常在 $L=16384$ 触发 OOM；40 GB A100 / 48 GB A6000 在 $L=32768$ 触发 OOM（单张 $S$ 矩阵已达 $34.36\;\text{GB}$，加上 $P$ 与 Softmax 临时缓冲远超显存上限）；
  3. **主要显存开销与受限场景**：主要开销来自在 HBM 中显式物化完整 $L \times L$ 注意力分数矩阵 $S$ 与归一化概率矩阵 $P$；在**长上下文 LLM 推理（Long-Context Prefill、百万字文档问答/代码库理解）与长序列预训练**中成为致命显存墙。
- **Bonus 5.2**：
  1. **为何标准 SDPA 访存受限**：尽管两次矩阵乘（$QK^T$ 与 $PV$）计算密度较高，但中间步骤（Scaling、Mask、Softmax）为低算术强度的逐元素/归约操作，且每步都将 $O(L^2)$ 矩阵反复读写 HBM，总访存量 $\Theta(L^2)$ 远超计算隐藏能力；
  2. **FlashAttention 如何转向计算受限**：通过 **Tiling + Online Softmax + Kernel Fusion**，将 $Q, K, V$ 切块驻留于高带宽片上 SRAM，在单核内完成打分、在线 Softmax 重缩放与 $V$ 累加，彻底消除 $S, P$ 的 HBM 读写，HBM 流量降至 $\Theta(L^2 d^2 / M)$，大幅抬升算术强度并减少内核发射次数；
  3. **为何加速比随 $L$ 增大而提高**：标准 SDPA 的 HBM 读写按 $O(L^2)$ 膨胀并迅速主导端到端延迟，且超大规模中间张量完全溢出 L2 Cache；而 FlashAttention 将中间张量永远限制在固定大小的 SRAM 块内，其 Tensor Core 计算效率随 $L$ 增大反而更易跑满，因此两者耗时比值随 $L$ 持续扩大。

{% enddetails %}

{% details 工程排坑清单（Common Lab 1 Bugs & Hardware Traps） %}

1. **漏写 `torch.cuda.synchronize()` 导致假延迟**：只调用 `start.record(); fn(); end.record()` 却不同步，直接调用 `start.elapsed_time(end)` 会抛出 `RuntimeError: Event not recorded/completed`，或用 Python `time.perf_counter()` 测出微秒级虚假延迟。
2. **混淆 MAC 与 FLOPs（差 2 倍）或 FP32 与 BF16 字节数（差 2 倍）**：
   - Part 1/2 和 Q3.2 默认使用 **FP32（4 字节）**，而 Part 3 的 MLP 示例与 Bonus 3.2 使用 **BF16/FP16（2 字节）**；
   - 计算算术强度 $\text{AI}$ 时分子必须是 **FLOPs（$= 2 \times \text{MAC}$）**，而非 MAC！
3. **Bonus 3.1 / 3.2 忽略 GQA 与 `head_dim * n_h != hidden_size`**：`GEMMA3_270M_CONFIG` 中 `H=640`, `n_h=4`, `n_kv=1`, `d=256`，`n_h * d = 1024 != 640`。切勿直接把投影权重维度写成 $H^2$。
4. **CUDA Graphs 剖析漏掉 `with torch.no_grad():`**：默认启用梯度计算时，`torch.compile(..., mode="max-autotune")` 的 CUDA Graph 回放会被挂起的反向传播阻止，导致 Perfetto 时间线里看不到 `cudaGraphLaunch`。
5. **`flash_attn_func` 与 `F.scaled_dot_product_attention` 张量排布相反**：
   - PyTorch SDPA 期望 **`(B, H, L, D)`**；
   - `flash_attn_func` 期望 **`(B, L, H, D)`**，且转置后必须调用 `.contiguous()`！否则触发非法步幅报错或静默算错维度。
6. **Colab T4 硬件代际限制（SM 7.5 Turing）**：
   - T4 **不支持原生 BF16 Tensor Core**（`GPU_SPECS["T4"]["bf16_tflops"] = None`），代码需回退至 `torch.float16`（Notebook 开头的 `half_dtype` 已自动处理）；
   - `flash-attn`（FlashAttention-2）要求 Ampere 及以上架构（Compute Capability $\ge 8.0$，如 A100/A6000/L4/H100），无法在 T4 上运行；
   - T4 仅 40 个 SM，`torch.compile(..., mode="max-autotune")` 会打印 `Not enough SMs to use max_autotune_gemm mode` 并跳过 GEMM 调优，这是正常现象，元素级 Triton 融合仍会生效。
7. **`transformers` 版本不匹配导致导入失败**：务必按 README 固定 `transformers==4.57.6`，避免新版移除了 `utils/config.py` 依赖的内部字段或缓存 API。
8. **Perfetto 剖析 `flash_attn_func` 不稳定**：如 Notebook Cell 101 注释所述，直接用 PyTorch Profiler 包装第三方 C++ 扩展 `flash_attn_func` 可能出现统计异常，统计内核数时应通过 PyTorch 原生集成的 `torch.nn.functional.scaled_dot_product_attention`（在 BF16/FP16 下自动路由至 FlashAttention 后端）进行 Profiler 采集。

{% enddetails %}
