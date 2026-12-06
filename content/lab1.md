本实验为 MIT 6.5940（Fall 2026）官方首个实战实验 **Lab 1: GPU Basics（高效 AI 基础与 GPU 性能剖析实战）**，代码目录为 `lab1_gpu_basics`。实验围绕现代大语言模型（以 Google `gemma-3-270m-it` 解码器层为例）展开，系统训练五大核心工程能力：延迟测量与 MAC/FLOPs/I/O 理论建模、Roofline 瓶颈分析、PyTorch Profiler 内核时间线剖析、算子融合（Kernel Fusion）/`torch.compile`/CUDA Graphs 发射开销消除，以及 FlashAttention 的显存与访存优势分析。

---

## 一、实验说明与环境配置（`lab1_gpu_basics/README.md`）

本实验通过深入剖析 Transformer 解码器层（延迟、MAC/FLOPs、I/O、性能剖析与 Flash Attention），帮助读者掌握高效 AI 系统的核心基础概念。

### 1.1 Notebook 文件说明

- **`lab1(colab).ipynb`**：用于在 Google Colab 上完成实验（图像已内嵌于 Notebook 中）。需将整个 `lab1_gpu_basics` 文件夹上传至 Google Drive，从云端硬盘打开该 Notebook 并首先运行 Setup 单元格。
- **`lab1.ipynb`**：内容相同，用于在本地 NVIDIA GPU 环境运行（图像从 `assets/` 目录加载，因此在 Colab 中不会直接渲染）。
- **提交要求**：仅需提交其中一个 Notebook。

### 1.2 学习目标

完成本实验后，学生将能够：

1. **测量延迟并计算 MAC/FLOPs/I/O**：针对常见线性代数算子（GEMM / GEMV）建立量化指标；
2. **运用 Roofline 模型**：判断算子处于计算受限（Compute-Bound）还是访存受限（Memory-Bound）区间；
3. **剖析 GPU 内核（Kernels）**：使用 PyTorch Profiler 采集并解读 GPU 内核执行时间线；
4. **降低内核发射开销**：通过算子融合（Kernel Fusion）、`torch.compile` 与 CUDA Graphs 消除启动开销与多余访存；
5. **分析 Flash Attention**：从显存复杂度与 HBM 访存角度解释其速度与显存优势。

### 1.3 前置知识与安装步骤

**前置要求**：
- PyTorch 2.0+
- 熟悉神经网络等基础深度学习概念
- 具备 Transformer 与注意力机制的基本理解

**本地环境安装命令**：

```bash
# Install miniconda (only needed when running locally)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# Install cudatoolkit
conda install nvidia::cuda-nvcc==12.4.99

# Install dependencies (these versions are required: newer `transformers`
# releases changed an API that `utils/config.py` relies on)
pip install "transformers==4.57.6" "tokenizers==0.22.2" \
            "huggingface_hub==0.36.2" "accelerate==1.11.0"

# Flash Attention (only needed for Part 5)
pip install --no-build-isolation flash-attn
```

> **Colab 运行说明**：在 Colab 上无需执行上述本地安装步骤，仅需固定版本依赖——Notebook 的 Setup 单元格会自动安装。运行该单元格后按提示重启运行时（Restart Runtime）再继续；Colab 预装的 `transformers` 版本过新，若不降级会在导入时报错。
>
> **Colab 运行 Part 5（Flash Attention）特别提示**：需在菜单 `Runtime → Change runtime type` 中将 **Runtime version** 设为 **2025.10** 并选择 **A100** GPU。此时安装单元格可在 1 分钟内安装预编译的 `flash-attn` wheel；若使用默认运行时，`pip` 将被迫从源码编译，耗时可能长达数小时。

### 1.4 实验结构与评分细则（总计 80 分 + 20 附加分）

实验主体组织在 `lab1.ipynb` 中，共包含 5 个部分（Part 1–5）及附加题（Bonus）。

#### Part 1：核心基础指标（20 分）
- 手写三重循环朴素 GEMM，测量执行延迟
- 计算 GEMM / GEMV 的 MAC/FLOPs 与 I/O 访存量

| 题号 | 内容说明 | 分值 |
|------|----------|------|
| 1.1 | 矩阵乘法（朴素三重循环）实现 | 5 |
| 1.2 | 延迟测量与波动性分析 | 5 |
| 1.3 | GEMM/GEMV 的 MAC/FLOPs 计算 | 5 |
| 1.4 | GEMM/GEMV 的 I/O 访存字节数计算 | 5 |

#### Part 2：Roofline 模型（15 分）
- 绘制不同矩阵尺寸下的算术强度（Arithmetic Intensity）与 Roofline 曲线
- 对比 GEMM 与 GEMV 在 Roofline 上的落点位置

| 题号 | 内容说明 | 分值 |
|------|----------|------|
| 2.1.1 | GEMM Roofline 绘图 | 5 |
| 2.1.2 | 计算受限阈值（矩阵规模 $N$）公式推导 | 5 |
| 2.2 | GEMV Roofline 绘图与分析 | 5 |

#### Part 3：案例剖析——Gemma-3 解码器层（30 分）
- 推导并编码计算 Attention 与 MLP 路径的 MAC/FLOPs 与 I/O
- 对比 Prefill 与 Decode 阶段（有无 KV Cache）的延迟与 Roofline 差异

| 题号 | 内容说明 | 分值 |
|------|----------|------|
| 3.1 | 标准缩放点积注意力（SDPA）实现与 MAC 计算 | 10 |
| 3.2 | 标准注意力的 I/O 计算 | 5 |
| 3.4.1 | Prefill 与 Decode 性能瓶颈差异分析 | 5 |
| 3.4.2 | Decode 阶段 Batch Size 对 Roofline 的影响 | 5 |
| 3.4.3 | Prefill 阶段序列长度 $L_q$ 对 Roofline 的影响 | 5 |

#### Part 4：性能剖析与算子融合（15 分）
- 使用 PyTorch Profiler 并导出 Chrome Trace（Perfetto 时间线）
- 分析算子融合、`torch.compile` 与 CUDA Graphs 对内核发射次数和延迟的影响

| 题号 | 内容说明 | 分值 |
|------|----------|------|
| 4.3.1 | 纯 PyTorch 基础算子实现 Tanh 近似 GeLU | 3 |
| 4.3.2 | 手写 GeLU 与 `F.gelu` 延迟基准测试 | 2 |
| 4.3.3 | GeLU 基准测试结论总结 | 2 |
| 4.3.4 | 使用 PyTorch Profiler 解释 GeLU 延迟差异 | 5 |
| 4.4.1 | `torch.compile` 编译后的 MLP 性能剖析与对比 | 3 |

#### Part 5：Flash Attention（全部调整为附加题，10 附加分）
- 基准测试 SDPA 与 Flash Attention 的延迟与峰值显存
- 分析内核数量减少与 Roofline 演进机制

> 注：因部分标准 Colab T4 GPU 无法直接运行 Flash Attention，课程组将原 Part 5 全部题目移至附加题（`bonus_5.1`、`bonus_5.2`）。

#### 附加题汇总（Bonus Questions，共 20 分）

| 题号 | 内容说明 | 分值 |
|------|----------|------|
| `bonus_3.1` | 完整 `Gemma3Attention` 模块 MAC 计算 | 2.5 |
| `bonus_3.2` | 完整 `Gemma3Attention` 模块 Prefill 阶段 I/O 计算 | 2.5 |
| `bonus_4.2` | 完整解码器层 Decode 阶段性能剖析与时间线可视化 | 2.5 |
| `bonus_4.4.2` | 启用 CUDA Graphs 编译后的 MLP 剖析与时间线可视化 | 2.5 |
| `bonus_5.1` | Flash Attention 与 SDPA 显存复杂度对比分析 | 5 |
| `bonus_5.2` | Flash Attention 计算/访存瓶颈与加速比机制分析 | 5 |

### 1.5 目录结构与致谢

```text
lab1/
├── README.md               # 本说明文档
├── lab1.ipynb              # 主实验 Notebook
├── assets/                 # Notebook 使用的架构与剖析示意图
└── utils/
    ├── __init__.py
    ├── benchmark.py        # 延迟、显存与内核统计基准工具
    ├── config.py           # Gemma-3 模型与多款 GPU 硬件规格配置
    ├── model.py            # Prefill/Decode 推理与 KV Cache 辅助函数
    └── visualization.py    # Roofline、延迟与 FlashAttention 可视化绘图
```

**致谢**：本实验由 Zhijian Liu 的 Z Lab 提供。

---

## 二、实验主线与核心代码结构（`lab1.ipynb` 全任务清单）

为确保读者无需翻阅原始 `.ipynb` 即可完整掌握全部实验任务、公式约定与公开测试用例，本节按五大部分梳理 `lab1.ipynb` 的全部核心逻辑与接口定义。

### 2.1 Part 1：基础指标——延迟、MAC/FLOPs 与 I/O

1. **Question 1.1（朴素三重循环 GEMM）**：不使用 NumPy / SciPy / PyTorch 矩阵乘法 API，用纯 Python 三重循环实现 `gemm(A, B)`（允许用 `.tolist()` 读入并在最后用 `torch.tensor(..., device=A.device, dtype=A.dtype)` 构造返回张量）。
2. **Question 1.2（单次计时波动分析）**：使用 `torch.cuda.Event(enable_timing=True)` + `torch.cuda.synchronize()` 连续多次单次测量 `gemm(a, b)`（$64 \times 64$，`float32`，无预热），观察冷启动与抖动现象，并对比带 `warmup` + 多次 `repeat` 平均的标准计时函数 `latency()`，以及 `gemm` 与 `torch.matmul` 在尺寸 $[64, 128, 256, 512]$ 下的巨大延迟差距。
3. **Question 1.3（MAC 计算）**：
   - 定义：**1 MAC**（乘累加 $a \leftarrow a + b \times c$）等价于 **2 FLOPs**（1 次乘法 + 1 次加法）。
   - 实现 `gemm_mac(x, y)`，通过公开测试：$(512,512)\times(512,512) \to 134{,}217{,}728$；$(512,256)\times(256,512) \to 67{,}108{,}864$。
4. **Question 1.4（I/O 计算）**：
   - 定义：I/O 成本 = 从 HBM **读取**的输入/权重总字节数 + 向 HBM **写回**的输出总字节数（本题假设 `fp32`，即每元素 4 字节）。
   - 实现 `gemm_io(A, B)`，通过公开测试：$(512,512)\times(512,512) \to 3{,}145{,}728\text{ B}$；$(512,256)\times(256,512) \to 2{,}097{,}152\text{ B}$；$(128,256)\times(256,512) \to 917{,}504\text{ B}$。

### 2.2 Part 2：Roofline 模型

- **算术强度（Arithmetic Intensity, AI）**：
  $$\text{AI} = \frac{\text{总浮点运算数（FLOPs）}}{\text{总访存通信字节数（Bytes）}}$$
- **拐点（Ridge Point）**：$\text{Ridge Point} = \frac{\text{Peak FLOPs}}{\text{Peak Memory Bandwidth}}$，左侧为访存受限区（$\text{Performance} = \text{Bandwidth} \times \text{AI}$），右侧为计算受限区（$\text{Performance} = \text{Peak FLOPs}$）。
- **Question 2.1.1**：在选定 GPU（默认 `A6000`，`fp32`）上绘制 $N \in [1024, 2048, 4096, 8192]$ 的方阵 GEMM Roofline 图。
- **Question 2.1.2**：数学推导在 A6000（`float32`）上方阵 GEMM 进入计算受限区所需的最小维度 $N$。
- **Question 2.2**：在相同配置下绘制 $N \in [1024, 2048, 4096, 8192]$ 的 GEMV（$(N,N)\times(N,1)$）Roofline 图并总结现象。

### 2.3 Part 3：Gemma-3 解码器层深度剖析

实验以 `gemma-3-270m-it` 解码器层为解剖对象，前向传播组件顺序如下：
- **Input LayerNorm**（`Gemma3RMSNorm`）
- **Self-Attention Layer**（`Gemma3Attention`：Q/K/V 线性投影 → Q/K Norm → RoPE 旋转位置编码 → KV Cache 拼接与注意力算子 → Output 投影）
- **Post-Attention LayerNorm** + 残差相加
- **Pre-Feedforward LayerNorm**
- **MLP**（`Gemma3MLP`：Gate 投影、Up 投影、`GELUTanh` 激活与逐元素门控相乘、Down 投影）
- **Post-Feedforward LayerNorm** + 残差相加

Notebook 给出的 MLP 示例约定（供 Attention 题对齐口径）：
- 设输入张量形状为 $(B, L, D)$，中间层维度为 $I$，张量精度为 `fp16/bf16`（每元素 2 字节）：
  - `calc_mlp_mac(B, L, D, I)` $= 3 B L D I$（`gate_proj`、`up_proj`、`down_proj` 各贡献 $BLDI$；非线性激活与逐元素乘法 MAC 记为 0）。
  - `calc_mlp_flops(B, L, D, I)` $= 6 B L D I + 9 B L I$（其中非融合 GeLU 计 8 FLOPs/元素，逐元素门控乘法计 1 FLOP/元素）。
  - `calc_mlp_io(B, L, D, I)` $= 2\cdot(B L D + D I + B L I)\times 2 + 2\cdot 2 B L I + 2\cdot 3 B L I + 2\cdot(B L I + D I + B L D) = 2(3 B L D + 3 D I + 8 B L I)$ 字节。

本部分实验题目：
- **Question 3.1**：从零实现 `scaled_dot_product_attention(q, k, v, attn_mask=None)`（需通过 `torch.nn.functional.scaled_dot_product_attention` 精度断言），并完成 `calc_attn_mac(B, H, L_q, L_kv, D_h)`（公开测试：$B=1, H=4, L_q=173, L_{kv}=256, D_h=128 \to 45{,}350{,}912$）。
- **Bonus 3.1**：计算整个 `Gemma3Attention` 模块的 MAC（`calc_attn_module_mac`）。
- **Question 3.2**：计算标准 SDPA 的 `float32` I/O（`calc_attn_io`），Notebook 给出 Softmax I/O 提示：$\text{I/O}(\text{softmax}) = 5 \cdot (B \cdot H \cdot L_q \cdot L_{kv}) \cdot 4$。
- **Bonus 3.2**：计算整个 `Gemma3Attention` 模块在 Prefill 阶段（`bfloat16`，忽略权重加载）的 I/O（`calc_attn_module_io`）。
- **Part 3.3**：在 A100/A6000 上实测 `GEMMA3_PESUDO_CONFIG`（$B=8, L=4096, 26$ 层，`bfloat16`）的 Prefill、无 KV Cache Decode、有 KV Cache Decode 三组端到端延迟。
- **Question 3.4.1–3.4.3**：结合 Roofline（同时叠加 `fp32` CUDA Core 与 `bf16` Tensor Core 两条屋顶线），分析为何 MLP 在 Prefill 处于计算受限、Decode 处于访存受限；分别扫描 Decode 阶段 $B \in [1, 4, 16, 64]$ 与 Prefill 阶段 $L_q \in [64, 256, 1024, 4096]$ 并绘制 Roofline。

### 2.4 Part 4：PyTorch Profiler、算子融合、`torch.compile` 与 CUDA Graphs

- **4.1–4.2**：使用 `torch.profiler.profile(schedule=default_schedule)` 剖析 `torch.matmul` 与 `Gemma3MLP`，打印 `cuda_time_total` 统计表并导出 `trace.json` 至 Perfetto (`https://ui.perfetto.dev/`) 观察内核时间线；**Bonus 4.2** 剖析完整 `Gemma3DecoderLayer` 的 Decode 阶段时间线。
- **4.3（算子融合）**：
  - **Question 4.3.1**：使用 PyTorch 基础数学运算实现 Tanh 近似 GeLU：
    $$\text{GELU}(x) \approx 0.5x\left[1 + \tanh\left(\sqrt{\frac{2}{\pi}}(x + 0.044715x^3)\right)\right]$$
  - **Question 4.3.2–4.3.4**：在 $10^6$ 维 CUDA 张量上基准测试 `gelu_tanh_python` 与 `F.gelu(x, approximate="tanh")` 的延迟，并用 PyTorch Profiler 展示两者内核发射数与执行时间的根本差异。
- **4.4（`torch.compile` 与 CUDA Graphs）**：
  - 编译 `gelu_tanh_python` 观察自动融合为单个 Triton 内核；
  - **Question 4.4.1**：对比未编译 `Gemma3MLP` 与 `torch.compile(mlp, mode="max-autotune-no-cudagraphs")` 的 Profiler 结果；
  - **Bonus 4.4.2**：启用 `torch.compile(mlp, mode="max-autotune")` 并在 `with torch.no_grad():` 下剖析 CUDA Graphs 回放时间线。

### 2.5 Part 5：Flash Attention（附加模块）

- **5.1（SDPA 瓶颈）**：在 `seq_len` $\in [512, 1024, 2048, 4096, 8192, 16384, 32768]$、$B=1, H=16, D_h=128$、`float16` 下实测 `scaled_dot_product_attention` 的峰值显存与 OOM 临界点，完成 **Bonus 5.1**（复杂度、OOM 长度、主要显存开销及受影响场景）。
- **5.2（Flash Attention 对比与剖析）**：
  - 使用 `flash_attn.flash_attn_func`（注意其张量排布为 `(B, L, H, D)`，区别于 SDPA 的 `(B, H, L, D)`）对比两者延迟与峰值显存并绘图；
  - 使用 `count_cuda_kernels` 统计 `scaled_dot_product_attention` 与 PyTorch 内置 FlashAttention 后端（`F.scaled_dot_product_attention`）的 CUDA 内核调用次数差异；
  - 完成 **Bonus 5.2**（为何标准注意力访存受限、Flash Attention 如何转向计算受限、为何加速比随序列长度单调递增）。

---

## 三、辅助工具库 API 文档（`lab1_gpu_basics/utils/README.md`）

所有辅助函数均可通过 `from utils import *` 一键导入。以下为完整接口参考文档。

### 3.1 配置模块（`utils/config.py`）

#### `GEMMA3_270M_CONFIG`
预配置的 `Gemma3TextConfig`，对应 `Gemma-3-270m-it` 模型，关键超参数如下：
- `hidden_size`：640
- `intermediate_size`：2048
- `num_attention_heads`：4
- `num_key_value_heads`：1
- `head_dim`：256
- `num_hidden_layers`：18

#### `GEMMA3_PESUDO_CONFIG`
用于大规模吞吐测试的伪 Gemma-3 模型配置（更大维度）：
- `hidden_size`：1152
- `intermediate_size`：6912
- `num_attention_heads`：8
- `num_key_value_heads`：8
- `num_hidden_layers`：26

#### `GPU_SPECS`
面向 Roofline 分析的 GPU 硬件参数字典。文档列举的主要 GPU 包括 `A6000`、`A10`、`A100`、`H100`、`H200`、`4090`（源码中同时内置了 Colab 常见的 `A100-40GB`、`L4`、`T4`）。每项配置包含：
- `fp16_tflops`、`bf16_tflops`、`fp32_tflops`：各精度峰值算力（TFLOPS）
- `memory_bandwidth_tb_s`：显存带宽（TB/s）
- `memory_gb`：GPU 显存总容量（GB）
- `sram_kb`：每个流式多处理器（SM）的片上 SRAM 容量（KB）
- `num_sms`：流式多处理器（SM）数量

```python
gpu_spec = GPU_SPECS["A100"]
peak_flops = gpu_spec["fp32_tflops"]         # 19.5 TFLOPS
peak_bw = gpu_spec["memory_bandwidth_tb_s"]  # 2.0 TB/s
num_sms = gpu_spec["num_sms"]                # 108
```

#### `get_ridge_point`
计算 Roofline 模型的拐点（单位：FLOPs/Byte），即访存受限过渡到计算受限的算术强度临界值。

---

### 3.2 基准测试模块（`utils/benchmark.py`）

- **`warmup(fn, *args, n_warmup=10, **kwargs)`**：在正式计时前执行预热迭代并调用 `torch.cuda.synchronize()` 以稳定 CUDA 计时。
- **`benchmark_latency(fn, *args, n_warmup=10, n_repeat=100, **kwargs)`**：预热后重复计时 `n_repeat` 次，返回平均延迟（单位：**毫秒 ms**）。
- **`benchmark_memory(fn, *args, n_warmup=10, n_repeat=100, **kwargs)`**：预热并重置峰值显存统计后运行测试，返回 `(peak_memory_gb, allocated_memory_gb)`。
- **`count_cuda_kernels(prof)`**：按算子类别统计 PyTorch Profiler 捕获的 CUDA 内核调用次数，返回包含键 `gemm`、`elementwise`、`softmax`、`layernorm`、`memory`、`other`、`total` 的字典。
- **`default_schedule`**：预配置的 Profiler 调度器：`wait=1, warmup=3, active=6`。

---

### 3.3 可视化模块（`utils/visualization.py`）

- **`set_style()`**：设置统一的 Matplotlib 绘图风格（模块导入时自动调用）。
- **`plot_roofline(gpu_name, peak_flops, peak_bandwidth, operations=None, x_range=None, y_range=None, title=None, ax=None)`**：绘制指定 GPU 的 Roofline 图，并标注 `operations` 字典中各算子的算术强度与可达算力（TFLOPS），返回 Matplotlib `Axes` 对象。

```python
ai_to_plot = {
    'gemm_1024': 341.3,
    'gemv_1024': 1.0,
}
plot_roofline("A100", 19.5, 2.0, operations=ai_to_plot)
```

- **`plot_gemm_gemv_latency(sizes, gemm_latency_ms, gemv_latency_ms, ...)`**：在同一坐标系下绘制 GEMM 与 GEMV 随矩阵尺寸变化的延迟曲线。
- **`plot_gemm_gemv_latency_split(sizes, gemm_latency_ms, gemv_latency_ms, ...)`**：在上下两个子图中分别绘制 GEMM 与 GEMV 的延迟曲线，返回 `(fig, axes)`。
- **`plot_gemm_torch_matmul_latency(sizes, gemm_tiled_latency_ms, torch_matmul_latency_ms, ...)`**：绘制自实现 GEMM 与 `torch.matmul` 的延迟对比曲线。
- **`plot_flash_attn_improvement(df, ...)`**：以分组柱状图并排可视化 FlashAttention 与标准注意力的延迟（ms）与峰值显存（GB），默认读取 DataFrame 列 `seq_len`、`std_ms`、`flash_ms`、`std_mem_gb`、`flash_mem_gb`，支持自动标注加速比与显存压缩倍数，返回 `(fig, axes)`。

---

### 3.4 模型推理辅助模块（`utils/model.py`）

- **`create_prefill_inputs(batch_size, seq_len, hidden_size, dtype, device)`**：构造 Prefill 阶段伪输入，返回 `(hidden_states, position_ids)`。
- **`create_decode_inputs_with_cache(batch_size, current_seq_len, hidden_size, dtype, device)`**：构造使用 KV Cache 的 Decode 阶段单步伪输入，返回 `(hidden_states, position_ids, cache_positions)`。
- **`create_decode_inputs_without_cache(batch_size, current_seq_len, hidden_size, dtype, device)`**：构造不使用 KV Cache 的 Decode 阶段伪输入，返回 `(hidden_states, position_ids, prefill_hidden_states)`。
- **`get_position_embeddings(hidden_states, position_ids, rotary_emb, layer_type)`**：计算旋转位置编码，返回 `(cos, sin)`。
- **`initialize_kv_cache(config, max_cache_len)`**：根据配置初始化静态 KV Cache（`StaticCache`）。
- **`prefill_forward(...)` / `decode_forward(...)`**：在 `@torch.inference_mode()` 下运行单层解码器的 Prefill 或 Decode 前向传播。
- **`multi_layer_prefill_forward(...)` / `multi_layer_decode_forward(...)`**：复用单个解码器层迭代执行 `num_layers` 次，用于高效模拟多层前向传播耗时。

---

## 四、官方完整源码清单（`lab1_gpu_basics/utils/*` 原样保留）

以下完整保留 MIT 6.5940 Fall 2026 官方发布的全部 Python 工具源码，一字未改，供逐行阅读与本地复现对照。

### 4.1 `lab1_gpu_basics/utils/__init__.py`

```python
"""
Utility functions for the Efficient AI Lab.
"""

from .config import GEMMA3_270M_CONFIG, GEMMA3_PESUDO_CONFIG, GPU_SPECS, get_ridge_point
from .benchmark import (
    benchmark_latency,
    benchmark_memory,
    count_cuda_kernels,
    warmup,
    default_schedule,
)
from .visualization import (
    plot_roofline,
    set_style,
    plot_gemm_gemv_latency,
    plot_gemm_gemv_latency_split,
    plot_gemm_torch_matmul_latency,
    plot_flash_attn_improvement,
)
from .model import create_prefill_inputs, create_decode_inputs_without_cache, create_decode_inputs_with_cache, \
    get_position_embeddings, initialize_kv_cache, prefill_forward, decode_forward, multi_layer_prefill_forward, multi_layer_decode_forward

__all__ = [
    # Config
    "GEMMA3_270M_CONFIG",
    "GEMMA3_PESUDO_CONFIG",
    "GPU_SPECS", 
    "get_ridge_point",
    # Benchmark
    "benchmark_latency",
    "benchmark_memory",
    "count_cuda_kernels",
    "warmup",
    "default_schedule",
    # Visualization
    "plot_roofline",
    "set_style",
    "plot_gemm_gemv_latency",
    "plot_gemm_gemv_latency_split",
    "plot_gemm_torch_matmul_latency",
    "plot_flash_attn_improvement",
    # Model
    "create_prefill_inputs",
    "create_decode_inputs_without_cache",
    "create_decode_inputs_with_cache",
    "get_position_embeddings",
    "initialize_kv_cache",
    "prefill_forward",
    "decode_forward",
    "multi_layer_prefill_forward",
    "multi_layer_decode_forward",
]
```

### 4.2 `lab1_gpu_basics/utils/benchmark.py`

```python
"""
Benchmark utilities for the Efficient AI Lab.
"""

import torch
import time
from typing import Callable, Dict, List, Optional, Tuple
import pandas as pd
from contextlib import contextmanager
from torch.profiler import schedule


default_schedule = schedule(
    wait=1,       # Skip the very first step (often has high overhead)
    warmup=3,     # Run 3 steps to warm up the cache and CUDA
    active=6,     # Profile and average these 6 steps
)


def warmup(fn: Callable, *args, n_warmup: int = 10, **kwargs):
    """Warmup function to stabilize CUDA timing."""
    for _ in range(n_warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()


def benchmark_latency(
    fn: Callable,
    *args,
    n_warmup: int = 10,
    n_repeat: int = 100,
    **kwargs
) -> float:
    """
    Benchmark a function and return mean latency in ms.
    
    Returns:
        latency_ms
    """
    warmup(fn, n_warmup=n_warmup, *args, **kwargs)
    
    times = []
    for _ in range(n_repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        start.record()
        fn(*args, **kwargs)
        end.record()
        
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    
    times = torch.tensor(times)
    return times.mean().item()


def benchmark_memory(
    fn: Callable,
    *args,
    n_warmup: int = 10,
    n_repeat: int = 100,
    **kwargs
) -> Tuple[float, float]:
    """
    Benchmark function with memory tracking.
    
    Returns:
        (peak_memory_gb, allocated_memory_gb)
    """
    warmup(fn, n_warmup=n_warmup, *args, **kwargs)
    
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    for _ in range(n_repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        start.record()
        fn(*args, **kwargs)
        end.record()
        
        torch.cuda.synchronize()
    
    peak_memory = torch.cuda.max_memory_allocated() / 1e9
    allocated_memory = torch.cuda.memory_allocated() / 1e9
    
    return peak_memory, allocated_memory


def count_cuda_kernels(prof) -> Dict[str, int]:
    """
    Count CUDA kernels from a profiler result.
    
    Returns:
        dict with kernel category counts
    """
    kernel_counts = {
        "gemm": 0,
        "elementwise": 0,
        "softmax": 0,
        "layernorm": 0,
        "memory": 0,  # memcpy, memset
        "other": 0,
    }
    
    for event in prof.key_averages():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            name = event.key.lower()
            if "gemm" in name or "matmul" in name or "mm_" in name or "cublas" in name:
                kernel_counts["gemm"] += event.count
            elif "softmax" in name:
                kernel_counts["softmax"] += event.count
            elif "layernorm" in name or "layer_norm" in name or "rms_norm" in name:
                kernel_counts["layernorm"] += event.count
            elif "elementwise" in name or "add" in name or "mul" in name or "silu" in name:
                kernel_counts["elementwise"] += event.count
            elif "memcpy" in name or "memset" in name:
                kernel_counts["memory"] += event.count
            else:
                kernel_counts["other"] += event.count
    
    kernel_counts["total"] = sum(v for k, v in kernel_counts.items() if k != "total")
    return kernel_counts
```

### 4.3 `lab1_gpu_basics/utils/config.py`

```python
"""
Model and GPU configurations for the Efficient AI Lab.
"""
from transformers import Gemma3TextConfig

# ---------------------------------------------------------------------------
# Compatibility shim: `convert_rope_params_to_dict` only exists on transformers
# main (>4.57). On stable releases (e.g. 4.57.x) we replicate the upstream
# Gemma3 behavior: build the standardized per-layer-type `rope_parameters`
# dict (full attention uses `rope_theta`, sliding attention uses
# `rope_local_base_freq`). This is a no-op on newer transformers versions.
# ---------------------------------------------------------------------------
if not hasattr(Gemma3TextConfig, "convert_rope_params_to_dict"):
    def _convert_rope_params_to_dict(
        self,
        _kwargs=None,
        rope_theta=1_000_000.0,
        rope_local_base_freq=10_000.0,
        rope_scaling=None,
        **kwargs,
    ):
        rope_parameters = {
            "full_attention": {"rope_type": "default", "rope_theta": rope_theta},
            "sliding_attention": {"rope_type": "default", "rope_theta": rope_local_base_freq},
        }
        if rope_scaling is not None:
            rope_parameters["full_attention"].update(rope_scaling)
        self.rope_parameters = rope_parameters
        return kwargs

    Gemma3TextConfig.convert_rope_params_to_dict = _convert_rope_params_to_dict

# ---------------------------------------------------------------------------
# Compatibility shim: `maybe_autocast` was added to transformers.utils.generic
# after 4.57. Backport it (same behavior as upstream) so notebook code that
# imports it keeps working on stable releases. No-op on newer versions.
# ---------------------------------------------------------------------------
import transformers.utils.generic as _tf_generic

if not hasattr(_tf_generic, "maybe_autocast"):
    from contextlib import nullcontext as _nullcontext

    def _maybe_autocast(device_type, dtype=None, enabled=True, cache_enabled=None):
        """Context manager that only autocasts if autocast is already enabled
        in this context or this call has `enabled=True` (upstream backport)."""
        import torch as _torch

        if device_type == "meta":
            return _nullcontext()
        if _torch.is_autocast_enabled(device_type) or enabled:
            return _torch.autocast(device_type, dtype=dtype, enabled=enabled, cache_enabled=cache_enabled)
        return _nullcontext()

    _tf_generic.maybe_autocast = _maybe_autocast

GEMMA3_270M_CONFIG = Gemma3TextConfig(
    _sliding_window_pattern=6,
    architectures=["Gemma3ForCausalLM"],
    attention_bias=False,
    attention_dropout=0.0,
    attn_logit_softcapping=None,
    bos_token_id=2,
    eos_token_id=1,
    final_logit_softcapping=None,
    head_dim=256,
    hidden_activation="gelu_pytorch_tanh",
    hidden_size=640,
    initializer_range=0.02,
    intermediate_size=2048,
    layer_types=[
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention"
    ],
    max_position_embeddings=32768,
    model_type="gemma3_text",
    num_attention_heads=4,
    num_hidden_layers=18,
    num_key_value_heads=1,
    pad_token_id=0,
    query_pre_attn_scalar=256,
    rms_norm_eps=1e-06,
    sliding_window=512,
    torch_dtype="bfloat16",
    transformers_version="4.55.0.dev0",
    use_bidirectional_attention=False,
    use_cache=True,
    vocab_size=262144
)

rope_parameters = {
    "rope_theta": 1000000.0,
    "rope_local_base_freq": 10000.0,
    "rope_scaling": None,
}
GEMMA3_270M_CONFIG.convert_rope_params_to_dict(None, **rope_parameters)
if GEMMA3_270M_CONFIG._attn_implementation is None:
    GEMMA3_270M_CONFIG._attn_implementation = "sdpa"  # Use scaled_dot_product_attention by default


GEMMA3_PESUDO_CONFIG = Gemma3TextConfig(
    architectures=["Gemma3ForCausalLM"],
    attention_bias=False,
    attention_dropout=0.0,
    attn_logit_softcapping=None,
    bos_token_id=2,
    eos_token_id=1,
    final_logit_softcapping=None,
    head_dim=256,
    hidden_activation="gelu_pytorch_tanh",
    hidden_size=1152,
    initializer_range=0.02,
    intermediate_size=6912,
    max_position_embeddings=32768,
    model_type="gemma3_text",
    num_attention_heads=8,
    num_hidden_layers=26,
    num_key_value_heads=8,
    pad_token_id=0,
    query_pre_attn_scalar=256,
    rms_norm_eps=1e-06,
    rope_local_base_freq=10000,
    rope_scaling=None,
    rope_theta=1000000,
    sliding_window=512,
    sliding_window_pattern=6,
    torch_dtype="bfloat16",
    transformers_version="4.50.0.dev0",
    use_cache=True,
    vocab_size=262144
)
GEMMA3_PESUDO_CONFIG.convert_rope_params_to_dict(None, **rope_parameters)
if GEMMA3_PESUDO_CONFIG._attn_implementation is None:
    GEMMA3_PESUDO_CONFIG._attn_implementation = "sdpa"  # Use scaled_dot_product_attention by default


# GPU Specifications
GPU_SPECS = {
    "A6000": {
        "fp16_tflops": 154.8,  # dense (309.7 with sparsity)
        "bf16_tflops": 154.8,
        "fp32_tflops": 38.7,
        "memory_bandwidth_tb_s": 0.768,
        "memory_gb": 48,
        "sram_kb": 128,  # per SM
        "num_sms": 84,
    },
    "A10": {
        "fp16_tflops": 125.0,
        "bf16_tflops": 125.0,
        "fp32_tflops": 31.2,
        "memory_bandwidth_tb_s": 0.600,
        "memory_gb": 24,
        "sram_kb": 128,  # per SM
        "num_sms": 72,
    },
    "A100": {
        "fp16_tflops": 312,
        "bf16_tflops": 312,
        "fp32_tflops": 19.5,
        "memory_bandwidth_tb_s": 2.0,
        "memory_gb": 80,
        "sram_kb": 192,  # per SM
        "num_sms": 108,
    },
    "A100-40GB": {  # the A100 on Colab (SXM4 40GB)
        "fp16_tflops": 312,
        "bf16_tflops": 312,
        "fp32_tflops": 19.5,
        "memory_bandwidth_tb_s": 1.555,
        "memory_gb": 40,
        "sram_kb": 192,  # per SM
        "num_sms": 108,
    },
    "L4": {
        "fp16_tflops": 121,  # dense (242 with sparsity)
        "bf16_tflops": 121,
        "fp32_tflops": 30.3,
        "memory_bandwidth_tb_s": 0.300,
        "memory_gb": 24,
        "sram_kb": 128,  # per SM
        "num_sms": 58,
    },
    "T4": {
        "fp16_tflops": 65,
        "bf16_tflops": None,  # no bf16 tensor cores
        "fp32_tflops": 8.1,
        "memory_bandwidth_tb_s": 0.320,
        "memory_gb": 16,
        "sram_kb": 96,  # per SM
        "num_sms": 40,
    },
    "H100": {
        "fp16_tflops": 989,  # with sparsity: 1979
        "bf16_tflops": 989,
        "fp32_tflops": 67,
        "memory_bandwidth_tb_s": 3.35,
        "memory_gb": 80,
        "sram_kb": 256,  # per SM
        "num_sms": 132,
    },
    "H200": {
        "fp16_tflops": 989,
        "bf16_tflops": 989,
        "fp32_tflops": 67,
        "memory_bandwidth_tb_s": 4.8,
        "memory_gb": 141,
        "sram_kb": 256,
        "num_sms": 132,
    },
    "4090": {
        "fp16_tflops": 165,  # with sparsity: 330
        "bf16_tflops": 165,
        "fp32_tflops": 82.6,
        "memory_bandwidth_tb_s": 1.008,
        "memory_gb": 24,
        "sram_kb": 128,
        "num_sms": 128,
    },
}

def get_ridge_point(gpu_name: str, dtype: str = "fp16") -> float:
    """
    Calculate the ridge point (FLOPs/Byte) for roofline model.
    Operations below this are memory-bound, above are compute-bound.
    """
    spec = GPU_SPECS[gpu_name]
    tflops = spec[f"{dtype}_tflops"]
    bandwidth = spec["memory_bandwidth_tb_s"]
    # ridge point = peak_flops / peak_bandwidth
    # tflops / (tb/s) = flops/byte
    return tflops / bandwidth
```

### 4.4 `lab1_gpu_basics/utils/model.py`

```python
import torch
from transformers import DynamicCache, StaticCache

def create_prefill_inputs(batch_size, seq_len, hidden_size, dtype, device):
    pseudo_input = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)
    pseudo_position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
    return pseudo_input, pseudo_position_ids


def create_decode_inputs_without_cache(batch_size, current_seq_len, hidden_size, dtype, device):
    pseudo_input = torch.randn(batch_size, 1, hidden_size, dtype=dtype, device=device)
    pseudo_position_ids = torch.arange(current_seq_len, current_seq_len + 1, dtype=torch.long, device=device).unsqueeze(0).expand(batch_size, -1)
    prefill_hidden_states = torch.randn(batch_size, current_seq_len, hidden_size, dtype=dtype, device=device)
    return pseudo_input, pseudo_position_ids, prefill_hidden_states


def create_decode_inputs_with_cache(batch_size, current_seq_len, hidden_size, dtype, device):
    pseudo_input = torch.randn(batch_size, 1, hidden_size, dtype=dtype, device=device)
    pseudo_cache_positions = torch.arange(current_seq_len, current_seq_len + 1, dtype=torch.long, device=device)
    pseudo_position_ids = pseudo_cache_positions.unsqueeze(0)
    return pseudo_input, pseudo_position_ids, pseudo_cache_positions


def get_position_embeddings(hidden_states, position_ids, rotary_emb, layer_type):
    return rotary_emb(hidden_states, position_ids, layer_type=layer_type)


def initialize_kv_cache(config, max_cache_len):
    # return DynamicCache(config=config)
    return StaticCache(config=config, max_cache_len=max_cache_len)

@torch.inference_mode()
def prefill_forward(layer, hidden_states, position_ids, position_embeddings, past_key_values):
    # Create cache_position for prefill stage (0 to seq_len-1)
    cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
    return layer(
        hidden_states=hidden_states, 
        position_embeddings=position_embeddings,
        position_ids=position_ids,
        past_key_values=past_key_values,
        cache_position=cache_position,
        use_kv_cache=True
    )

@torch.inference_mode()
def decode_forward(layer, hidden_states, position_ids, position_embeddings, use_kv_cache, past_key_values, cache_positions, prefill_hidden_states):
    return layer(
        hidden_states=hidden_states, 
        position_embeddings=position_embeddings, 
        position_ids=position_ids,
        past_key_values=past_key_values,
        cache_positions=cache_positions,
        use_kv_cache=use_kv_cache,
        prefill_hidden_states=prefill_hidden_states
    )

@torch.inference_mode()
def multi_layer_prefill_forward(num_layers, layer, hidden_states, position_ids, position_embeddings, past_key_values):
    for _ in range(num_layers):
        hidden_states = prefill_forward(layer, hidden_states, position_ids, position_embeddings, past_key_values)
    return hidden_states

@torch.inference_mode()
def multi_layer_decode_forward(num_layers, layer, hidden_states, position_ids, position_embeddings, use_kv_cache, past_key_values, cache_positions, prefill_hidden_states):
    for _ in range(num_layers):
        hidden_states = decode_forward(layer, hidden_states, position_ids, position_embeddings, use_kv_cache, past_key_values, cache_positions, prefill_hidden_states)
    return hidden_states
```

### 4.5 `lab1_gpu_basics/utils/visualization.py`

```python
"""
Visualization utilities for the Efficient AI Lab.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional, Tuple
import pandas as pd


def set_style():
    """Set consistent plot style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12


def plot_roofline(
    gpu_name: str,
    peak_flops: float,  # TFLOPS
    peak_bandwidth: float,  # TB/s
    operations: Optional[Dict[str, float]] = None,  # name -> arithmetic intensity
    x_range: Optional[Tuple[float, float]] = None,  # (x_min, x_max) in FLOPs/Byte
    y_range: Optional[Tuple[float, float]] = None,  # (y_min, y_max) in TFLOPS
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Plot a roofline model for the given GPU.
    
    Args:
        gpu_name: Name of GPU for title
        peak_flops: Peak FP16 TFLOPS
        peak_bandwidth: Peak memory bandwidth in TB/s
        operations: Dict mapping operation names to their arithmetic intensity (FLOPs/Byte)
        x_range: Optional manual x-axis limits (x_min, x_max) in FLOPs/Byte
        y_range: Optional manual y-axis limits (y_min, y_max) in TFLOPS
        title: Optional custom title
        ax: Optional axes to plot on
        
    Returns:
        matplotlib Axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate ridge point
    ridge_point = peak_flops / peak_bandwidth  # FLOPs/Byte
    
    # Create roofline
    # x-axis: arithmetic intensity (FLOPs/Byte), log scale
    # y-axis: attainable performance (TFLOPS), log scale

    # Pick a neat view window automatically based on passed-in AIs.
    # This keeps very small AIs (e.g., < 1) visible without requiring callers to guess ranges.
    ABS_X_MIN, ABS_X_MAX = 1e-6, 1e8
    ABS_Y_MIN = 1e-6
    PAD_LOW, PAD_HIGH = 0.5, 2.0  # multiplicative padding in log-space

    if x_range is not None:
        x_min, x_max = x_range
    else:
        ai_vals: List[float] = []
        if operations:
            for ai in operations.values():
                if ai is None:
                    continue
                try:
                    ai_f = float(ai)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(ai_f) and ai_f > 0:
                    ai_vals.append(ai_f)

        # Always include ridge point so the knee is visible.
        candidates = ai_vals + [ridge_point] if np.isfinite(ridge_point) and ridge_point > 0 else ai_vals

        if candidates:
            cmin, cmax = float(np.min(candidates)), float(np.max(candidates))
            x_min = max(ABS_X_MIN, cmin * PAD_LOW)
            x_max = min(ABS_X_MAX, cmax * PAD_HIGH)
        else:
            # Backward-compatible defaults when nothing is provided.
            x_min, x_max = 0.1, 5000

        # Avoid degenerate ranges (e.g., single AI value).
        if not (np.isfinite(x_min) and np.isfinite(x_max)) or x_min <= 0 or x_max <= 0 or x_min >= x_max:
            x_min, x_max = 0.1, 5000

    x = np.logspace(np.log10(x_min), np.log10(x_max), 1000)
    
    # Memory-bound region: performance = bandwidth * AI
    # Compute-bound region: performance = peak_flops
    y_memory = peak_bandwidth * x  # TB/s * FLOPs/Byte = TFLOPS
    y_compute = np.full_like(x, peak_flops)
    y = np.minimum(y_memory, y_compute)
    
    # Plot roofline
    ax.loglog(x, y, 'b-', linewidth=2.5, label='Roofline')
    
    # Fill regions
    ax.fill_between(x, 0.01, y, where=(x < ridge_point), alpha=0.2, color='red', 
                    label='Memory-bound region')
    ax.fill_between(x, 0.01, y, where=(x >= ridge_point), alpha=0.2, color='green',
                    label='Compute-bound region')
    
    # Mark ridge point
    ax.axvline(x=ridge_point, color='gray', linestyle='--', linewidth=1.5)
    
    # Plot operations if provided
    if operations:
        colors = plt.cm.tab10(np.linspace(0, 1, len(operations)))
        for (name, ai), color in zip(operations.items(), colors):
            # Attainable performance at this AI
            perf = min(peak_bandwidth * ai, peak_flops)
            ax.scatter([ai], [perf], s=50, c=[color], zorder=5, edgecolor='black', linewidth=1.5, label=name)
    
    # Labels and formatting
    ax.set_xlabel('Arithmetic Intensity', fontsize=12)
    ax.set_ylabel('Attainable Performance (TFLOPS)', fontsize=12)
    ax.set_title(title or f'Roofline Model - {gpu_name}', fontsize=14, fontweight='bold')
    
    ax.set_xlim(x_min, x_max)

    if y_range is not None:
        y_min, y_max = y_range
    else:
        # Ensure both memory-bound and compute-bound portions look good.
        y_min = max(ABS_Y_MIN, min(peak_bandwidth * x_min, peak_flops) * 0.5)
        y_max = peak_flops * 1.5
        if y_min >= y_max:
            y_min = max(ABS_Y_MIN, y_max / 1000.0)
    ax.set_ylim(y_min, y_max)
    
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, which='both', linestyle='-', alpha=0.3)
    
    # Add peak annotations
    ax.annotate(f'Peak: {peak_flops} TFLOPS', 
                xy=(x_min * (x_max / x_min) ** 0.6, peak_flops * 1.02),
                fontsize=12, va='bottom')
    
    plt.tight_layout()
    return ax


def plot_gemm_gemv_latency(
    sizes: List[int],
    gemm_latency_ms: List[float],
    gemv_latency_ms: List[float],
    title: Optional[str] = None,
    xlabel: str = 'Matrix dimension (N)',
    ylabel: str = 'Latency (ms)',
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot latency of GEMM and GEMV across matrix sizes."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(sizes, gemm_latency_ms, 'o-', label='GEMM', linewidth=2, markersize=8)
    ax.plot(sizes, gemv_latency_ms, 's-', label='GEMV', linewidth=2, markersize=8)

    ax.set_xticks(sizes)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return ax

def plot_gemm_torch_matmul_latency(
    sizes: List[int],
    gemm_tiled_latency_ms: List[float],
    torch_matmul_latency_ms: List[float],
    title: Optional[str] = None,
    xlabel: str = 'Matrix dimension (N)',
    ylabel: str = 'Latency (ms)',
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """Plot latency of gemm_tiled and torch.matmul across matrix sizes."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(sizes, gemm_tiled_latency_ms, 'o-', label='gemm_tiled', linewidth=2, markersize=8)
    ax.plot(sizes, torch_matmul_latency_ms, 's-', label='torch.matmul', linewidth=2, markersize=8)

    ax.set_xticks(sizes)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return ax


def plot_gemm_gemv_latency_split(
    sizes: List[int],
    gemm_latency_ms: List[float],
    gemv_latency_ms: List[float],
    title: Optional[str] = 'GEMM vs GEMV Latency',
    xlabel: str = 'Matrix dimension (N)',
    ylabel: str = 'Latency (ms)',
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot GEMM and GEMV latencies on two vertically stacked subplots.
    
    Args:
        sizes: Matrix sizes (N).
        gemm_latency_ms: Latencies for GEMM.
        gemv_latency_ms: Latencies for GEMV.
        title: Optional figure title.
        xlabel: Shared x-axis label.
        ylabel: Y-axis label for both subplots.
        
    Returns:
        Figure and array of Axes objects (GEMM on top, GEMV on bottom).
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)
    ax_gemm, ax_gemv = axes

    ax_gemm.plot(sizes, gemm_latency_ms, 'o-', label='GEMM', linewidth=2, markersize=8)
    ax_gemm.set_ylabel(ylabel, fontsize=12)
    ax_gemm.set_title('GEMM Latency', fontsize=13, fontweight='bold')
    ax_gemm.grid(True, alpha=0.3)

    ax_gemv.plot(sizes, gemv_latency_ms, 's-', label='GEMV', linewidth=2, markersize=8, color='tab:orange')
    ax_gemv.set_xticks(sizes)
    ax_gemv.set_xlabel(xlabel, fontsize=12)
    ax_gemv.set_ylabel(ylabel, fontsize=12)
    ax_gemv.set_title('GEMV Latency', fontsize=13, fontweight='bold')
    ax_gemv.grid(True, alpha=0.3)

    ax_gemm.legend(fontsize=10)
    ax_gemv.legend(fontsize=10)

    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold')

    plt.tight_layout()
    return fig, axes


def plot_flash_attn_improvement(
    df: pd.DataFrame,
    *,
    title: Optional[str] = "FlashAttention vs Standard Attention",
    latency_cols: Tuple[str, str] = ("std_ms", "flash_ms"),
    memory_cols: Tuple[str, str] = ("std_mem_gb", "flash_mem_gb"),
    seq_len_col: str = "seq_len",
    annotate_speedup: bool = True,
    annotate_mem_reduction: bool = True,
    bar_width: float = 0.38,
    ax: Optional[np.ndarray] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Visualize the improvement of FlashAttention over standard attention with two bar-plot subplots:
    latency (ms) and memory (GB).

    Expected columns by default:
      - seq_len, std_ms, flash_ms, std_mem_gb, flash_mem_gb
    (Speedup is optional; if not present it is computed as std_ms / flash_ms for annotations.)

    Args:
        df: DataFrame with benchmark results.
        title: Optional figure title.
        latency_cols: (standard_latency_col, flash_latency_col).
        memory_cols: (standard_memory_col, flash_memory_col).
        seq_len_col: Column name for sequence length.
        annotate_speedup: If True, annotate latency subplot with speedup (std/flash).
        annotate_mem_reduction: If True, annotate memory subplot with reduction ratio (std/flash).
        bar_width: Width of each bar in grouped bar charts.
        ax: Optional array-like of 2 Axes to plot into (latency_ax, memory_ax).

    Returns:
        (fig, axes) where axes is an array: [latency_ax, memory_ax]
    """
    if df is None or len(df) == 0:
        raise ValueError("df must be a non-empty DataFrame.")

    std_lat_col, flash_lat_col = latency_cols
    std_mem_col, flash_mem_col = memory_cols

    required = {seq_len_col, std_lat_col, flash_lat_col, std_mem_col, flash_mem_col}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Present columns: {list(df.columns)}")

    data = df.copy()
    data[seq_len_col] = pd.to_numeric(data[seq_len_col], errors="coerce")
    data[std_lat_col] = pd.to_numeric(data[std_lat_col], errors="coerce")
    data[flash_lat_col] = pd.to_numeric(data[flash_lat_col], errors="coerce")
    data[std_mem_col] = pd.to_numeric(data[std_mem_col], errors="coerce")
    data[flash_mem_col] = pd.to_numeric(data[flash_mem_col], errors="coerce")
    data = data.dropna(subset=[seq_len_col, std_lat_col, flash_lat_col, std_mem_col, flash_mem_col])
    data = data.sort_values(seq_len_col)

    seq_lens = data[seq_len_col].astype(int).to_numpy()
    std_ms = data[std_lat_col].to_numpy()
    flash_ms = data[flash_lat_col].to_numpy()
    std_mem = data[std_mem_col].to_numpy()
    flash_mem = data[flash_mem_col].to_numpy()

    x = np.arange(len(seq_lens))
    offset = bar_width / 2

    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=False)
    else:
        axes = np.asarray(ax)
        if axes.size != 2:
            raise ValueError("ax must be an array-like of exactly 2 matplotlib Axes: [latency_ax, memory_ax].")
        fig = axes.flat[0].figure

    ax_lat, ax_mem = axes.flat[0], axes.flat[1]

    # Latency subplot
    ax_lat.bar(x - offset, std_ms, width=bar_width, label="standard_attn", color="tab:blue", alpha=0.9)
    ax_lat.bar(x + offset, flash_ms, width=bar_width, label="flash_attn", color="tab:orange", alpha=0.9)
    ax_lat.set_title("Latency", fontsize=13, fontweight="bold")
    ax_lat.set_ylabel("Latency (ms)", fontsize=12)
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels([str(s) for s in seq_lens])
    ax_lat.set_xlabel("seq_len", fontsize=12)
    ax_lat.grid(True, axis="y", alpha=0.3)
    ax_lat.legend(fontsize=10)

    # Memory subplot
    ax_mem.bar(x - offset, std_mem, width=bar_width, label="standard_attn", color="tab:blue", alpha=0.9)
    ax_mem.bar(x + offset, flash_mem, width=bar_width, label="flash_attn", color="tab:orange", alpha=0.9)
    ax_mem.set_title("Memory", fontsize=13, fontweight="bold")
    ax_mem.set_ylabel("Peak memory (GB)", fontsize=12)
    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels([str(s) for s in seq_lens])
    ax_mem.set_xlabel("seq_len", fontsize=12)
    ax_mem.grid(True, axis="y", alpha=0.3)
    ax_mem.legend(fontsize=10)

    # Optional annotations (ratio improvement)
    if annotate_speedup:
        speedup = np.divide(std_ms, flash_ms, out=np.full_like(std_ms, np.nan, dtype=float), where=flash_ms != 0)
        y_max = np.nanmax(np.maximum(std_ms, flash_ms))
        for xi, sp in zip(x, speedup):
            if np.isfinite(sp):
                ax_lat.text(xi, y_max * 1.02, f"{sp:.2f}×", ha="center", va="bottom", fontsize=10)
        ax_lat.set_ylim(top=y_max * 1.15)

    if annotate_mem_reduction:
        mem_ratio = np.divide(std_mem, flash_mem, out=np.full_like(std_mem, np.nan, dtype=float), where=flash_mem != 0)
        y_max = np.nanmax(np.maximum(std_mem, flash_mem))
        for xi, mr in zip(x, mem_ratio):
            if np.isfinite(mr):
                ax_mem.text(xi, y_max * 1.02, f"{mr:.2f}×", ha="center", va="bottom", fontsize=10)
        ax_mem.set_ylim(top=y_max * 1.15)

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    fig.tight_layout()
    return fig, axes



# Initialize style when module is imported
set_style()
```
