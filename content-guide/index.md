欢迎来到 **MIT 6.5940（Fall 2026）：TinyML & Efficient AI Computing** 的**交互精学版**总览页。如果你的目标不仅是“读完 20 讲幻灯片”，而是真正建立起贯穿**模型压缩算法、编译器与推理引擎、GPU/MCU 硬件微架构及万卡分布式集群**的第一性原理工程视角，本版本正是为你设计的系统精研指南。

全站覆盖韩松教授（MIT HAN Lab）2026 秋季最新课程的全部 **20 讲（L01–L20，1,752 页原版幻灯片）** 与 **Lab 1 GPU 底层源码实战**；若需逐页对照原版讲义译文，可随时通过右上角或此处的 **[讲义精译版](../index.html)** 切换。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">模块 I · 极限压缩与高效架构</div>
    <p>L01–L09：从 Roofline 性能度量出发，掌握剪枝稀疏化、PTQ/QAT 线性量化、硬件感知 NAS（ProxylessNAS/OFA）与知识蒸馏。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">模块 II · 端侧引擎与 LLM 推理</div>
    <p>L10–L15：横跨 256 KB SRAM 的 MCUNet/TinyEngine 与百亿参数 LLM 系统（SmoothQuant、AWQ、QServe、LoRA、StreamingLLM）。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">模块 III · 视觉、扩散与集群训练</div>
    <p>L16–L20：突破 ViT 二次复杂度与扩散采样瓶颈（EfficientViT、SVDQuant、SANA），推导 ZeRO、TP、1F1B 流水线与 3D 并行账本。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">Lab 1 · GPU 性能工程实战</div>
    <p>手写 GEMM、推导 Gemma-3 解码层 Roofline 拐点，使用 PyTorch Profiler、torch.compile、CUDA Graphs 与 FlashAttention 实测调优。</p>
  </div>
</div>

---

## 一、第一性原理：用一个方程看透高效 AI 全部瓶颈

从仅有 $256\text{ KB}$ SRAM 的 STM32 微控制器，到搭载 $3.35\text{ TB/s}$ HBM3 带宽的 NVIDIA H100，再到万卡互联的 AI 集群，所有模型加速技术本质上都在对抗同一个硬件物理约束——**Roofline（屋顶线）性能上限**：

$$P_{\text{achievable}} = \min\!\left(P_{\text{peak}},\; B_{\text{mem}} \cdot I\right), \qquad I = \frac{\text{FLOPs}}{\text{Bytes}}$$

其中 $P_{\text{peak}}$ 为芯片峰值算力（$\text{FLOP/s}$），$B_{\text{mem}}$ 为存储带宽（$\text{Byte/s}$），$I$ 为算子的**算术强度（Arithmetic Intensity，单位 $\text{FLOPs/Byte}$）**。两段直线的交点即硬件**脊点（Ridge Point）**：

$$I^* = \frac{P_{\text{peak}}}{B_{\text{mem}}}$$

- 当 $I < I^*$ 时，算子处于**访存受限区（Memory-Bound）**：计算单元大量空转等待数据搬运，**减少内存访问字节数（量化权重/KV、算子融合、FlashAttention Tiling）** 才能直接带来线性加速；
- 当 $I \ge I^*$ 时，算子处于**算力受限区（Compute-Bound）**：必须通过**降低有效 MACs（结构化剪枝、2:4 稀疏 Tensor Core、线性注意力、NAS 紧凑算子）** 或使用更高吞吐的低比特 Tensor Core（如 FP8 / INT8 / NVFP4）才能突破上限。

![深度学习三大支柱（硬件、数据、算法）协同演进决定端到端系统效率边界](/assets/images/lec01_s78.png)

<div class="intuition-box" markdown="1">
<div class="box-label">核心工程洞察 · 为什么 2026 年的 AI 竞争是「全栈协同」？</div>
以 NVIDIA H100 SXM5 为例，其 FP16 Tensor Core 峰值算力达 $989\text{ TFLOPS}$，而 HBM3 显存带宽为 $3.35\text{ TB/s}$，硬件脊点高达 $I^* \approx 295\text{ FLOPs/Byte}$。这意味着：**每从 HBM 搬运 1 字节权重或激活，必须完成近 300 次浮点运算才能喂饱算力！** 在单并发 LLM 自回归解码（GEMV）中，$I \approx 1\text{ FLOP/Byte}$，算力利用率不足 $0.4\%$。这就是为什么单纯看 FLOPs 毫无意义，必须联合算法压缩、引擎编译与硬件特性做全栈优化。
</div>

---

## 二、高效 AI 全栈架构图（Algorithm → Compiler/Engine → Hardware/Cluster）

MIT 6.5940 Fall 2026 的 20 讲理论与 Lab 1 实战严格对应三层系统栈的闭环优化路径：

```text
==========================================================================================
  LEVEL 1 · 算法压缩与高效架构（Algorithm Compression）      目标：压缩 FLOPs / 参数 / KV
==========================================================================================
  [剪枝与稀疏化]       非结构化 / 2:4 N:M / 通道剪枝 / AMC / 彩票假说        --> lec03, lec04
  [数值表示与量化]     K-Means / 线性仿射 / PTQ 校准 / QAT (STE) / 分组量化   --> lec05, lec06
  [神经架构搜索]       DARTS / 延迟代理 / ProxylessNAS / Once-for-All 超网   --> lec07, lec08
  [蒸馏与紧凑算子]     Logit & 特征蒸馏 / MobileNet 深度可分离卷积           --> lec09
  [大模型与生成式专用]  SmoothQuant / AWQ / LoRA & QLoRA / StreamingLLM      --> lec13–lec15
                       EfficientViT / 少步扩散 / SVDQuant / SANA 线性 DiT   --> lec16–lec18
                                         ||
                                         ||  产出：低比特权重、稀疏拓扑、紧凑计算图
                                         \/
==========================================================================================
  LEVEL 2 · 编译器、推理引擎与训练系统（Compiler & Engine）  目标：消除 I/O、碎片与发射开销
==========================================================================================
  [端侧静态编译引擎]   TinyNAS 峰值内存约束 + TinyEngine 代码生成 & 算子融合 --> lec10, lec11
  [LLM 推理服务系统]   Prefill/Decode 分离 / QServe (W4A8KV4) / 投机解码     --> lec12, lec13
  [长上下文与后训练]   Attention Sinks / DuoAttention / Quest / Ring Attn    --> lec14, lec15
  [GPU 内核性能工程]   PyTorch Profiler / torch.compile / CUDA Graphs / FA   --> lab1
  [分布式并行引擎]     Ring AllReduce / DGC / ZeRO-1,2,3 / TP / 1F1B PP      --> lec19, lec20
                                         ||
                                         ||  映射：片上 SRAM 分块、合并访存、通信重叠
                                         \/
==========================================================================================
  LEVEL 3 · 硬件微架构与集群互联（Hardware & Cluster）      目标：贴近硅片物理带宽与算力极限
==========================================================================================
  [单机与端侧硬件]     STM32 MCU (256 KB SRAM) / Mobile NPU / 消费级 GPU     --> lec01, lec10
  [加速器专用指令]     CSR/CSC 稀疏引擎 (EIE) / 2:4 Sparse & INT8/FP8 TC     --> lec02, lec04–05
  [存储与互联层级]     Register <-> Shared SRAM <-> HBM3 <-> NVLink <-> IB   --> lab1, lec19–20
==========================================================================================
```

---

## 三、交互实验室：线性仿射量化与 AWQ 通道缩放

在深入 [Lecture 05（量化 I）](lec05/)、[Lecture 06（量化 II）](lec06/) 与 [Lecture 13（AWQ / SmoothQuant）](lec13/) 之前，可以直接通过下方交互实验室直观观察**位宽 $N$、权重动态范围 $[-r_{\max}, +r_{\max}]$ 与 AWQ 显著通道缩放因子 $s$** 如何共同决定量化步长、最大舍入误差与 70B 模型的显存占用：

<div data-widget="mit-quant-lab"></div>

该实验室背后的核心量化方程如下：

1. **对称线性仿射量化步长与最大舍入误差**：对于 $N$-bit 均匀量化，共有 $2^N$ 个离散网格（$2^N - 1$ 个区间），步长 $S$ 与最坏情况舍入误差 $\epsilon_{\max}$ 为：
   $$S = \frac{2\,r_{\max}}{2^N - 1}, \qquad \epsilon_{\max} = \frac{S}{2} = \frac{r_{\max}}{2^N - 1}$$
   试着将位宽从 `8 bit` 拖至 `4 bit`：显存直接压缩至 FP16 的 $4\times$（70B 模型权重从 $140\text{ GB}$ 降至 $35\text{ GB}$，可塞入单卡 $48\text{ GB}$/$80\text{ GB}$ 显存），但步长 $S$ 会暴涨 $\frac{255}{15} = 17\times$！
2. **AWQ（Activation-Aware Weight Quantization）等价缩放原理**：在大语言模型中，约 $1\%$ 对应高幅值激活通道的权重对输出精度至关重要。若直接混合精度存储会破坏硬件对齐；AWQ 利用线性层的数学等价变换，对显著权重通道乘以缩放系数 $s > 1$，同时对输入激活对应通道除以 $s$：
   $$y = \mathbf{w} \cdot \mathbf{x} = (\mathbf{w} \cdot s) \cdot \left(\frac{\mathbf{x}}{s}\right) \implies \text{Err}\!\left(Q(\mathbf{w} \cdot s)\cdot \frac{\mathbf{x}}{s}\right) \approx \frac{S'}{S}\cdot \frac{1}{s} \cdot \text{Err}(Q(\mathbf{w})\cdot \mathbf{x})$$
   当分组内极值未因乘 $s$ 而剧烈增大（$S' \approx S$）时，显著通道的相对量化误差直接缩减为原来的 $1/s$，且推理期 $\frac{1}{s}$ 可直接融合进前一层 LayerNorm/RMSNorm，实现**零运行时开销的 W4A16 高精度加速**。

---

## 四、Fall 2026 完整课程地图与 21 节精学索引表

下表列出 MIT 6.5940 Fall 2026 全部 **20 讲课程与 Lab 1 官方实战**的精准入口，并提炼出每一节需要攻克的**核心系统瓶颈**与**必背公式/工程工具**。点击链接即可进入对应章节的交互精学版页面。

### 模块 I · 神经网络压缩与高效架构设计（L01–L09）

| 讲次 | 精学章节入口 | 攻克的系统瓶颈 | 必掌握的核心方法、公式与硬件概念 |
| :--- | :--- | :--- | :--- |
| **Lec 01** | [L01 导论与高效计算全景](lec01/) | 模型需求与硬件供给剪刀差 | 参数/显存演进曲线、Cloud/Mobile/Tiny 三级内存约束（$80\text{ GB}$ vs $4\text{ GB}$ vs $320\text{ KB}$） |
| **Lec 02** | [L02 神经网络计算基础](lec02/) | 理论 FLOPs 与实测延迟脱节 | Conv/GEMM/Attention 的 MACs 与 I/O 推导、算术强度 $I$、Roofline 模型与脊点 $I^*$ |
| **Lec 03** | [L03 剪枝与稀疏化（上）](lec03/) | 权重冗余与稀疏粒度权衡 | Fine-grained / Pattern / 2:4 N:M / Channel 剪枝、$L_1/L_2$ 幅值与一/二阶泰勒重要性准则 |
| **Lec 04** | [L04 剪枝与稀疏加速（下）](lec04/) | 非结构化稀疏难以兑现硬件加速 | 分层敏感度、AMC 自动剪枝、彩票假说、CSR/CSC 压缩格式、EIE 与 2:4 Sparse Tensor Core |
| **Lec 05** | [L05 模型量化（上）](lec05/) | FP32/FP16 存储与带宽墙 | IEEE 754 / BF16 / FP8 / INT4 位域拆解、K-Means 码本、仿射量化 $q = \text{round}(r/S) + Z$ |
| **Lec 06** | [L06 模型量化（下）](lec06/) | 低比特量化精度崩塌与不可微训练 | MinMax / KL / MSE 校准、BN 折叠公式、QAT 伪量化与 STE（$\partial \text{round}(x)/\partial x \approx 1$）、分组/二值量化 |
| **Lec 07** | [L07 神经架构搜索（上）](lec07/) | 人工调参高成本与搜索评估开销 | 搜索空间设计、RL / 进化 / DARTS 双层优化、Weight Sharing 超网与延迟 LUT 代理模型 |
| **Lec 08** | [L08 神经架构搜索（下）](lec08/) | 多硬件平台重复搜索碳排爆炸 | ProxylessNAS 二值化路径直搜、Once-for-All（OFA）渐进式收缩超网实现 $1\times$ 训练多端部署 |
| **Lec 09** | [L09 知识蒸馏与高效结构](lec09/) | 极小模型容量不足与标准卷积高开销 | 温度缩放软目标 $\text{KL}(p_T \| q_T)$、特征/关系蒸馏、Depthwise Separable Conv 参数与 MAC 压缩比 |

### 模块 II · 端侧编译引擎与大语言模型系统（L10–L15）

| 讲次 | 精学章节入口 | 攻克的系统瓶颈 | 必掌握的核心方法、公式与硬件概念 |
| :--- | :--- | :--- | :--- |
| **Lec 10** | [L10 MCUNet 与微控制器 AI](lec10/) | 256 KB SRAM 峰值激活内存溢出 | TinyNAS 内存瓶颈调度、MCUNetV2 Patch-by-Patch 逐块重计算、TinyTL/稀疏更新端侧训练 |
| **Lec 11** | [L11 TinyEngine 推理引擎](lec11/) | 解释器运行时元数据开销与碎片 | 编译期静态内存规划、In-place Depthwise Conv、SIMD 寄存器重排与循环展开代码生成 |
| **Lec 12** | [L12 Transformer 与 LLM](lec12/) | Decode 带宽受限与激活异常值 | Prefill（GEMM）vs Decode（GEMV）Roofline 分化、KV Cache 显存公式、$100\times$ 通道异常值 |
| **Lec 13** | [L13 LLM 高效推理部署](lec13/) | W8A8/W4A16 精度与解码吞吐瓶颈 | SmoothQuant 迁移因子 $s_j$、AWQ 通道保护、QServe（W4A8KV4）、PagedAttention 与投机解码 |
| **Lec 14** | [L14 LLM 后训练与微调](lec14/) | 全参数微调与 RL 对齐显存爆炸 | LoRA 低秩分解 $\Delta W = BA$、QLoRA NF4 + 双量化显存账本、DPO / GRPO 高效后训练系统 |
| **Lec 15** | [L15 长上下文 LLM 系统](lec15/) | $O(L)$ KV Cache 显存与 $O(L^2)$ 注意力 | Attention Sinks 原理、StreamingLLM 恒定显存、DuoAttention 检索/流式头分离、Quest 与 Ring Attention |

### 模块 III · 视觉/多模态、扩散模型、分布式训练与 GPU 实战（L16–L20 + Lab 1）

| 讲次 | 精学章节入口 | 攻克的系统瓶颈 | 必掌握的核心方法、公式与硬件概念 |
| :--- | :--- | :--- | :--- |
| **Lec 16** | [L16 视觉 Transformer](lec16/) | 高分辨率视觉 Token 二次方爆炸 | Token 剪枝/合并（ToMe）、EfficientViT ReLU 线性注意力 $O(Nd^2)$、VILA 多模态视觉编码压缩 |
| **Lec 17** | [L17 扩散模型加速（上）](lec17/) | 千步迭代去噪与空间计算冗余 | DDIM / DPM-Solver ODE 少步采样、一致性蒸馏、SIGE 空间稀疏增量推理、DiT 算子瓶颈 |
| **Lec 18** | [L18 扩散模型加速（下）](lec18/) | 4-bit 扩散离群值与视频生成算力墙 | SVDQuant（16-bit 低秩分支 + 4-bit 残差，Nunchaku）、SANA 线性 DiT、DistriFusion 图像并行 |
| **Lec 19** | [L19 分布式训练（上）](lec19/) | 梯度同步通信墙与优化器状态冗余 | Ring AllReduce $2\frac{N-1}{N}M$ 通信量推导、DGC 梯度稀疏压缩、ZeRO-1/2/3 将 $16\Psi$ 显存按 $N_d$ 切分 |
| **Lec 20** | [L20 分布式训练（下）](lec20/) | 单卡放不下超大模型与流水线气泡 | Megatron-LM 列/行并行切分、GPipe 与 1F1B 气泡率 $\frac{p-1}{m+p-1}$、3D 并行与计算通信重叠 |
| **Lab 1** | [Lab 1 GPU 基础与源码](lab1/) | 纸上谈兵：如何用 Profiler 抓出真瓶颈 | 完整解析 `lab1_gpu_basics`：GEMM/GEMV Roofline、Gemma-3 剖析、`torch.compile`/CUDA Graphs 与 FlashAttention |

---

## 五、按工程方向定制的三条精学路线

如果你带着明确的工程或科研目标学习本课程，可以按以下三条主线优先切入（每条路线均包含理论推导与底层实测闭环）：

1. **路线 A · LLM 推理引擎与端侧/云端部署工程师**
   [L02 计算基础](lec02/) → [Lab 1 GPU 与 FlashAttention](lab1/) → [L05–L06 量化](lec05/) → [L12 LLM 计算特征](lec12/) → [L13 SmoothQuant/AWQ/QServe](lec13/) → [L15 长上下文与 StreamingLLM](lec15/)
2. **路线 B · 嵌入式 AI / MCU / NPU 端侧架构师**
   [L02 计算基础](lec02/) → [L03–L04 剪枝与稀疏硬件](lec03/) → [L05–L06 整数定量化](lec05/) → [L07–L08 硬件感知 NAS 与 OFA](lec07/) → [L10 MCUNet](lec10/) → [L11 TinyEngine 编译](lec11/)
3. **路线 C · AIGC / 多模态与大规模分布式训练系统工程师**
   [L12 Transformer 剖析](lec12/) → [L14 LLM 后训练与 LoRA](lec14/) → [L16 高效 ViT/VLM](lec16/) → [L17–L18 扩散加速与 SVDQuant/SANA](lec17/) → [L19–L20 ZeRO 与 3D 并行](lec19/) → [Lab 1 性能剖析](lab1/)

<div class="takeaway" markdown="1">
**学习检验标准**：学完每一讲后，尝试不看讲义独立回答三个工程问题——(1) 该技术降低的是 **MACs、HBM 访存字节数、峰值激活 SRAM 还是卡间通信量**？(2) 它引入了哪些额外硬件或精度代价（如稀疏索引、反量化开销、重计算或校准数据依赖）？(3) 在什么 Batch Size 或序列长度下，它的收益会由正转负？
</div>

---

## 六、开篇深度推导与架构自测

在进入正式课程前，用三道贯穿全书核心公式的定量推导热身，检验你对高效 AI 系统第一性原理的掌握程度：

{% details 深度推导 1：为什么 70B LLM 单并发 Decode 吃不满 H100？W4A16 量化能带来多大理论加速？ %}
**问题设定**：考虑一个参数量 $\Psi = 70\times 10^9$ 的稠密 Decoder-only LLM，在 NVIDIA H100 SXM5（FP16 峰值算力 $P_{\text{peak}} = 989\text{ TFLOPS}$，HBM3 带宽 $B_{\text{mem}} = 3.35\text{ TB/s}$）上执行 `batch_size = 1` 的自回归 Decode（每生成 1 个 token，所有线性层执行一次 GEMV）。忽略 KV Cache 占比，分别计算 FP16 与 W4A16（INT4 权重）下的算术强度与单 token 延迟下界。

**逐步推导**：
1. **每生成 1 个 token 的计算量**：每个参数参与 1 次乘加（1 MAC = 2 FLOPs），因此总浮点运算量约为：
   $$\text{FLOPs}_{\text{step}} \approx 2\Psi = 1.4 \times 10^{11}\text{ FLOPs} = 0.14\text{ TFLOPs}$$
2. **FP16（2 Bytes/param）下的访存量与算术强度**：
   $$\text{Bytes}_{\text{FP16}} \approx 2\Psi = 140\text{ GB}, \qquad I_{\text{FP16}} = \frac{2\Psi}{2\Psi} = 1\text{ FLOP/Byte}$$
   对照 H100 脊点 $I^* = 989 / 3.35 \approx 295\text{ FLOPs/Byte}$，由于 $I_{\text{FP16}} = 1 \ll 295$，Decode 处于极端 **Memory-Bound** 状态。延迟完全由读取 140 GB 权重的时间决定：
   $$t_{\text{FP16}} \ge \frac{140\text{ GB}}{3350\text{ GB/s}} \approx 41.8\text{ ms/token}\;(\le 23.9\text{ tok/s})$$
   此时实际算力利用率仅为 $1 / 295 \approx 0.34\%$！
3. **W4A16（0.5 Bytes/param）下的收益**：权重访存量降至 $\text{Bytes}_{\text{INT4}} \approx 0.5\Psi = 35\text{ GB}$，算术强度升至 $I_{\text{INT4}} = \frac{2\Psi}{0.5\Psi} = 4\text{ FLOPs/Byte}$（仍远小于 $295$，故依然访存受限），单 token 延迟下界直接压缩至：
   $$t_{\text{INT4}} \ge \frac{35\text{ GB}}{3350\text{ GB/s}} \approx 10.4\text{ ms/token}\;(\le 95.7\text{ tok/s})$$
   **结论**：在 Memory-Bound 区间，即使计算单元仍然执行 FP16 乘法（W4A16 仅在寄存器内即时反量化），只要将 HBM 访存字节压缩 $4\times$，理论吞吐就能获得接近 **$4\times$** 的实测加速（参见 [Lecture 12](lec12/) 与 [Lecture 13](lec13/) 的 AWQ / TinyChat 引擎）。
{% enddetails %}

{% details 深度推导 2：从 256 KB MCU 到万卡训练集群，显存瓶颈的三种不同形态如何定量刻画？ %}
虽然统称“显存墙（Memory Wall）”，但在本课程跨越的三大尺度上，主导内存占用的张量截然不同：

1. **微控制器端侧推理（[L10 MCUNet](lec10/) / [L11 TinyEngine](lec11/)）——峰值激活内存（Peak Activation SRAM）**：
   MCU 权重存放在只读 Flash（$\sim 1\text{ MB}$），读写激活则被锁死在 $256\text{ KB}$ SRAM 中。MobileNetV2 前几层高分辨率倒残差块（如 $112\times 112\times 96$ INT8）单张激活特征图即达 $1.15\text{ MB}$，远超 SRAM。解决方法不是单纯减参数，而是 **Patch-by-Patch 局部感受野分块执行**（将峰值激活压降 $4\times$–$8\times$）。
2. **长上下文 LLM 推理（[L15 Long Context LLM](lec15/)）——KV Cache 显存**：
   对于层数 $L_{\text{layer}}$、KV 头数 $H_{kv}$、每头维度 $d_h$、精度 $b$ bit 的模型，单个并发长度为 $S$ 的 KV Cache 占用为：
   $$M_{\text{KV}} = 2 \cdot L_{\text{layer}} \cdot H_{kv} \cdot d_h \cdot S \cdot \frac{b}{8}$$
   以 80 层、$H_{kv}=8$（GQA）、$d_h=128$、FP16（$b=16$）的 70B 模型为例，每 token 占 $320\text{ KB}$；当 $S = 128\text{K}$ 时，单并发 KV 即达 **$40\text{ GB}$**，超过 INT4 权重本身！因此必须依赖 KV 量化（QServe）、StreamingLLM 与稀疏注意力（DuoAttention/Quest）。
3. **大规模混合精度训练（[L19 ZeRO](lec19/) / [L20 3D Parallelism](lec20/)）——优化器状态与梯度**：
   采用 FP16/BF16 + AdamW 混合精度训练一个 $\Psi$ 参数模型时，每参数需保存：FP16 权重（$2\Psi$）、FP16 梯度（$2\Psi$）、FP32 主权重副本（$4\Psi$）及 Adam 一阶/二阶动量（$4\Psi + 4\Psi$），静态状态合计 **$16\Psi$ 字节**（70B 模型仅静态状态就需 $1.12\text{ TB}$）。ZeRO-1/2/3 依次将优化器状态（$12\Psi$）、梯度（$2\Psi$）和参数（$2\Psi$）沿 $N_d$ 路数据并行切分，使单卡静态显存降至 $\frac{16\Psi}{N_d}$。
{% enddetails %}

{% details 自测思考题 3：为什么「把模型 FLOPs（MACs）砍半」往往无法在 GPU 上换来 2× 实测加速？ %}
这是 [Lecture 02](lec02/)、[Lecture 04](lec04/)、[Lecture 08](lec08/) 与 [Lab 1](lab1/) 反复强调的核心反直觉现象，主要存在四类硬件根因：

1. **算子处于 Memory-Bound 区间**：例如 Depthwise Convolution（深度可分离卷积）虽然将 MACs 降至标准卷积的 $1/k^2 + 1/C_{\text{out}}$，但其算术强度极低，在 GPU 上完全受显存带宽限制，因此 MACs 降 $5\times$ 时实测延迟可能仅降 $1.3\times$。
2. **非结构化稀疏的索引与控制流开销**：随机剪掉 $50\%$ 权重后，若采用 CSR/CSC 存储，不仅需要额外存储列索引，而且会破坏 GPU Warp 内的合并访存（Coalesced Memory Access）与 Tensor Core 稠密矩阵乘流水线，反而可能比稠密矩阵更慢（故 NVIDIA 引入硬件原生支持的 **2:4 结构化稀疏**，参见 [L04](lec04/)）。
3. **Kernel Launch Overhead（内核发射开销）与碎片算子**：在小 Batch 或逐元素算子链（如手写 GeLU 中的 `pow`、`tanh`、`mul`、`add`）中，CPU 侧向 GPU 派发微小 Kernel 的延迟及中间张量反复写回 HBM 的耗时，远大于实际计算耗时。在 [Lab 1 Part 4](lab1/) 中，你会亲眼看到 `torch.compile` 算子融合与 **CUDA Graphs** 如何在 FLOPs 纹丝不动的前提下实现数倍加速。
4. **并行度不足（Under-utilization of SMs）**：过度缩减通道数或维度会导致 GPU 上百个 SM 无法被充分占满，出现尾效应（Wave Quantization）。这正是 **ProxylessNAS / Once-for-All（[L07](lec07/)–[L08](lec08/)）** 放弃以 FLOPs 为优化目标、直接以目标硬件实测延迟作为约束的根本原因。
{% enddetails %}

<div class="next-section" markdown="1">
开始系统精研：进入 [Lecture 01：导论——从 TinyML 到高效大语言模型计算](lec01/)，或直接跳转 [Lab 1 GPU 性能工程实战](lab1/) 动手跑通 Roofline 与 FlashAttention →
</div>
