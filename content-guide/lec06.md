如果说 Lecture 05 解决了“整数如何映射实数”的编码问题，那么 Lecture 06 则是真正决定低比特模型**能否在真实硬件上不掉点上线**的工程分水岭。面对 MobileNet 等紧凑架构、INT4/FP4 Tensor Core 乃至于 1–1.58 bit 极低比特推理，核心矛盾始终围绕三件事展开：**误差从哪来（离群值、通道方差、舍入相关性）**、**如何把它关进硬件友好的尺度里（分组微缩放、MSE/KL 裁剪、BN 折叠、STE 反向传播）**，以及**当位宽逼近物理极限时如何重构硬件计算原语（XNOR+POPCOUNT、无乘法器三值加法、位串行混合精度加速器）**。

## 1. 全栈视角：量化方法决策地图与交互实验

在真实 AI 系统工程中，并不存在单一的“银弹”量化方案。不同部署场景（云端大吞吐 GPU、移动端 NPU、256 KB SRAM 微控制器）与目标位宽决定了你必须处于以下四条技术路线中的哪一条：

| 技术路线 | 典型目标位宽 | 训练/数据成本 | 精度保持能力 | 典型硬件执行单元 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **线性 PTQ**（Per-Channel / Group + KL/MSE + AdaRound） | INT8 / W4A16 / FP4-MX | 无需重训，仅需 128–1024 条校准样本（分钟级） | 大模型/LLM W8/W4 极佳；紧凑 CNN 在 $\le 4$ bit 明显掉点 | INT8/FP4 Tensor Core、DSP SIMD、MCU CMSIS-NN | 绝大多数工业部署首选、LLM 推理（AWQ/SmoothQuant/MXFP4） |
| **线性 QAT**（FakeQuant + STE + BN Folding） | INT8（紧凑网）/ INT4 / W4A4 | 需完整训练集微调（数个至数十个 Epoch） | 4-bit 及 MobileNet 类小模型几乎无损 | 同线性 PTQ（推理图完全一致） | 边缘端小模型（MobileNet/MCUNet）、4-bit 激活+权重联合量化 |
| **二值 / 三值量化**（BWN / XNOR-Net / TWN / TTQ / BitNet） | 1-bit / 1.58-bit / 2-bit | 必须端到端 QAT 或从头训练 | CNN 1-bit 仍有掉点；LLM 1.58-bit（BitNet）在大规模下逼近 FP16 | `XNOR` + `POPCOUNT` 位逻辑单元、无乘法器加减阵列 | 极低功耗 ASIC/FPGA、超大规模端侧 LLM 带宽破局 |
| **自动混合精度**（HAQ） | 逐层 2–8 bit 动态分配 | RL 搜索 + 短时微调 + 硬件延迟/能耗反馈 | 同延迟/体积下 Pareto 全面优于统一位宽 | BitFusion / BISMO 等位串行/可重构加速器 | 异构云/边加速器严格 SLA 约束部署 |

在深入公式推导前，可以先通过下方交互实验室直观感受**位宽 $N$**、**截断上限 $r_{\max}$** 与**通道缩放因子 $s$** 对量化步长 $S$、最大舍入误差 $S/2$ 以及 70B 模型显存占用的直接影响：

<div data-widget="mit-quant-lab"></div>

<div class="callout" markdown="1">
**核心量化误差直觉（务必刻入肌肉记忆）**

对于均匀量化，在无截断的前提下，任意实数 $r$ 的舍入误差 $e = Q(r) - r$ 近似服从 $[-S/2, +S/2]$ 上的均匀分布，其**量化噪声方差**为：
$$\mathrm{Var}(e) = \int_{-S/2}^{S/2} \frac{e^2}{S}\,de = \frac{S^2}{12}, \qquad S = \frac{r_{\max} - r_{\min}}{2^N - 1}$$
**关键推论**：动态范围 $[r_{\min}, r_{\max}]$ 只要因为**单个离群值**被拉宽 $10\times$，量化噪声功率（MSE）就会暴涨 **$100\times$**！本讲几乎所有 PTQ 技术——逐通道量化、分组量化、KL/MSE 裁剪、VS-Quant/MX——本质上都是在用不同代价消灭这 $100\times$ 的噪声放大效应。
</div>

---

## 2. PTQ 粒度工程：从 Per-Tensor 到 Group-Wise 与 Blackwell MX

### 2.1 为什么 Per-Tensor 在轻量模型上会“暴毙”？

![Slide 14：MobileNetV2 首层深度可分离卷积各输出通道的权重范围分布箱线图，展示超过 100 倍的跨通道幅值鸿沟，是驱动 Per-Channel 量化的核心实证](/assets/images/lec06_s14.png)

观察 Slide 14 中 MobileNetV2 首层 Depthwise 卷积的权重箱线图：第 28、30 号输出通道的权重跨度达 $[-60, +100]$，而第 1、2、6、23 号通道的权重几乎全部落在 $[-2, +2]$。
- 若使用 **Per-Tensor INT8**（对称量化 $q_{\max} = 127$），全局最大绝对值 $|W|_{\max} \approx 100$，导致全局步长 $S = 100 / 127 \approx 0.787$。
- 对于范围仅为 $[-1, +1]$ 的正常通道，所有权重只能挤在 $\{-1, 0, +1\}$ 三个整数点上——**名义上是 8-bit 量化，实质退化成了 1.5-bit 量化**！
- **深度原因（与第 4 节 BN 折叠联动）**：Depthwise 卷积每个通道仅有 $3\times 3 = 9$ 个权重，没有跨通道的特征融合；经过 BatchNorm 折叠后，方差极小的通道权重被 $\gamma / \sqrt{\sigma^2 + \epsilon}$ 剧烈放大，从而制造出超过 $100\times$ 的跨通道量级差。

### 2.2 硬件 GEMM 视角：为什么“沿输出通道”近乎零开销，而“沿归约维分组”必须改变计算流？

设全连接/卷积矩阵乘法为 $Y_{m, n} = \sum_{k=0}^{K-1} X_{m, k} W_{n, k}$（其中 $n \in [0, C_{\text{out}})$ 为输出通道维，$k \in [0, K)$ 为输入归约维）。对比三种粒度的硬件内积公式：

1. **Per-Tensor**（权重共享标量 $S_W$）：
   $$Y_{m,n} \approx \underbrace{S_X S_W}_{\text{归约外标量}} \sum_{k=0}^{K-1} q_{X, m, k} \, q_{W, n, k}$$
2. **Per-Channel（沿输出通道 $n$，每行独立 $S_{W,n}$）**：
   $$Y_{m,n} \approx \underbrace{S_X S_{W, n}}_{\text{仅依赖 } n\text{，依然可提出 }\sum_k\text{ 之外！}} \sum_{k=0}^{K-1} q_{X, m, k} \, q_{W, n, k}$$
   **硬件结论**：Per-Channel 沿输出通道维切分时，整个长度为 $K$ 的内积循环全部在**纯低比特整数 MAC + INT32 累加器**中一气呵成，只在写回内存前的尾声（Epilogue）对每个输出通道乘以对应的 $S_X S_{W,n}$。缩放参数存储仅增加 $C_{\text{out}}$ 个 FP16/FP32 标量，占比 $<0.1\%$，因此在现代推理框架（TensorRT、TFLite、ONNX Runtime）中属于**默认标配**。
3. **Group-Wise / Per-Vector / MX（沿归约维 $K$ 以组长 $G$ 切分，如 $G = 16, 32, 128$）**：
   设 $K$ 被切分为 $K/G$ 组，每组内部共享缩放因子 $S_{W, n, g}$ 与 $S_{X, m, g}$，则内积必须拆成**两级嵌套归约（Tiled Micro-Scaling Reduction）**：
   $$Y_{m,n} \approx \sum_{g=0}^{K/G - 1} \Big( S_{X, m, g} S_{W, n, g} \underbrace{\sum_{j=0}^{G-1} q_{X, m, gG+j} \, q_{W, n, gG+j}}_{\text{组内低比特短点积（如 }G=16\text{）}} \Big)$$

```text
[Per-Channel GEMM: 单级整数长归约]
  INT4/INT8 MAC × K次 ──▶ INT32 累加器 ──▶ Epilogue 乘以 (S_X * S_W[oc]) ──▶ 输出 Y

[Group-Wise / VS-Quant / MX4 Tensor Core: 两级微缩放硬件流水线]
  组 g=0 (G=16): 16×(INT4/FP4 MAC) ──▶ 短累加器 × (s_l0[g] * s_l1) ──┐
  组 g=1 (G=16): 16×(INT4/FP4 MAC) ──▶ 短累加器 × (s_l0[g] * s_l1) ──┼──▶ FP32 全局累加 ──▶ Y
  ...                                                                │
  组 g=K/G-1   : 16×(INT4/FP4 MAC) ──▶ 短累加器 × (s_l0[g] * s_l1) ──┘
```

### 2.3 层级缩放（VS-Quant）与 OCP 共享微指数（MX4 / MX6 / MX9）算账

如果直接给每 16 个 INT4 权重配一个 FP16 缩放因子，平均每个元素会平白多出 $16/16 = 1.0\text{ bit}$ 的元数据开销（有效位宽涨至 5-bit），且每 16 次整数乘加就要做一次昂贵的浮点乘法。**VS-Quant [Dai et al.]** 与 **MX [Rouhani et al.]** 通过**多级缩放 $r = (q - z)\cdot s_{l0} \cdot s_{l1}$** 巧妙解决了这一硬件矛盾：

- **VS-Quant**：
  - 粗粒度（Per-Channel）用 FP16 $\gamma$；细粒度（$G = 16$）用 4-bit 无符号整数 $S_q \in \{0, \dots, 15\}$。
  - 硬件中组内短点积结果只需乘以 4-bit 整数 $S_q$（低面积整数乘法器），整个通道规约完毕后再乘一次 FP16 $\gamma$！
  - 等效位宽：$b_{\text{eff}} = 4 + \frac{4}{16} = 4.25\text{ bits}$。
- **MX4 / MX6 / MX9（Shared Micro-Exponents）**：
  - 核心洞见：**2 的幂次缩放（纯指数 `E1M0` / `E8M0`，无尾数）在硬件上只是移位器（Barrel Shifter）或指数加法，零乘法器开销！**
  - L0 组长 $G_0 = 2$，共享 1-bit 微指数 `E1M0`（表示 $2^0$ 或 $2^1$，每元素分摊 $1/2 = 0.5\text{ bit}$）；
  - L1 组长 $G_1 = 16$，共享 8-bit 公共指数 `E8M0`（类似 IEEE 754 FP32 指数域，每元素分摊 $8/16 = 0.5\text{ bit}$）；
  - 于是每元素仅需存储 `S1M(k)`（1 位符号 + $k$ 位尾数），等效位宽恰好凑整：
    - **MX4**：`S1M2`（3 bit）$+ 0.5 + 0.5 = \mathbf{4.0\text{ bits}}$
    - **MX6**：`S1M4`（5 bit）$+ 0.5 + 0.5 = \mathbf{6.0\text{ bits}}$
    - **MX9**：`S1M7`（8 bit）$+ 0.5 + 0.5 = \mathbf{9.0\text{ bits}}$
- **NVIDIA Blackwell FP4（NVFP4 / MXFP4）**：硬件 Tensor Core 直接内置微张量缩放流水线（每 16 个 FP4 元素共享 E4M3 缩放因子或每 32 个共享 E8M0），使得 FP4 Tensor Core 吞吐量达到 FP8/INT8 的 **$2\times$**，同时将大模型量化精度维持在接近 FP8 的水准。

---

## 3. 动态范围裁剪校准（MSE / KL）与自适应舍入（AdaRound）

激活值分布在推理前不可知，必须用校准数据决定截断边界 $[-\alpha, +\alpha]$（对称情形，非对称同理）。

![Slide 32：校准批次激活范围统计与离群值截断权衡——将量化区间强行拉长到极端离群值会拉大整体步长 S，牺牲主体分布精度](/assets/images/lec06_s32.png)

### 3.1 量化总 MSE 拆解与 ACIQ / OCTAV 数学推导

设激活随机变量 $X$ 具有概率密度函数 $f(x)$（关于 0 对称），采用 $N$-bit 对称均匀量化并将数值截断到 $[-\alpha, \alpha]$，量化步长为 $\Delta = \frac{2\alpha}{2^N - 1}$。总均方误差可严格拆分为**区间内舍入噪声**与**区间外截断噪声**两项之和：

$$
\mathrm{MSE}(\alpha) = \mathbb{E}\left[(X - Q_\alpha(X))^2\right] \approx \underbrace{\frac{\Delta^2}{12} \int_{-\alpha}^{\alpha} f(x)\,dx}_{\text{舍入误差 } E_{\text{round}}(\alpha)} + \underbrace{2 \int_{\alpha}^{\infty} (x - \alpha)^2 f(x)\,dx}_{\text{截断误差 } E_{\text{clip}}(\alpha)}
$$

对 $\alpha$ 求一阶导数并令其等于 0，即可得到最优裁剪阈值 $\alpha^*$ 的驻点方程（注意 $\Delta = \frac{2\alpha}{2^N - 1}$，忽略边界处高阶小项 $\frac{\Delta^2}{12}\cdot 2f(\alpha)$）：

$$
\frac{d\,\mathrm{MSE}(\alpha)}{d\alpha} \approx \frac{2\alpha}{3(2^N - 1)^2} \mathbb{P}(|X| \le \alpha) - 4 \int_{\alpha}^{\infty} (x - \alpha) f(x)\,dx = 0
$$

**1. 解析近似法 ACIQ [Banner et al., NeurIPS 2019]**：
假设 $X \sim \text{Laplace}(0, b)$，即 $f(x) = \frac{1}{2b} e^{-|x|/b}$。利用分部积分可直接算出截断项：

$$
2\int_{\alpha}^{\infty} (x - \alpha)^2 \frac{1}{2b} e^{-x/b}\,dx = 2b^2 e^{-\alpha/b}
$$

而在 $\alpha \gg b$ 时 $\mathbb{P}(|X|\le \alpha) \approx 1$，因此总误差近似为：

$$
\mathrm{MSE}(\alpha) \approx \frac{\alpha^2}{3(2^N - 1)^2} + 2b^2 e^{-\alpha/b}
$$

令 $\frac{d\,\mathrm{MSE}}{d\alpha} = 0$，整理得关于无量纲比值 $u = \alpha / b$ 的超越方程：

$$
\frac{2u}{3(2^N - 1)^2} = 2 e^{-u} \implies u\, e^{u} = 3(2^N - 1)^2
$$

利用 Lambert $W$ 函数求数值解（精确含 $\mathbb{P}(|X|\le \alpha) = 1 - e^{-u}$ 修正项后）：
- $N = 2$（$2^N - 1 = 3$）：$u^* \approx \mathbf{2.83} \implies |r|_{\max} = 2.83\,b$
- $N = 3$（$2^N - 1 = 7$）：$u^* \approx \mathbf{3.89} \implies |r|_{\max} = 3.89\,b$
- $N = 4$（$2^N - 1 = 15$）：$u^* \approx \mathbf{5.03} \implies |r|_{\max} = 5.03\,b$

这正是 Slide 33 给出的三个经典解析常数！校准时只需用 $b = \frac{1}{M}\sum_{i=1}^M |x_i - \bar{x}|$ 一次性估计出 $b$，完全免去网格搜索。

**2. 无分布假设的在线牛顿法 OCTAV [Sakr et al., ICML 2022]**：
现实神经网络（尤其是 Transformer 与 ReLU/GELU 后的不对称/多峰分布）未必服从纯拉普拉斯分布。OCTAV 直接对经验张量样本 $\{x_i\}_{i=1}^M$ 定义经验 MSE 目标函数 $J(\alpha)$，并用 **Newton-Raphson 法**迭代求根：

$$
J'(\alpha) = \frac{2\alpha}{3\cdot 4^N} \cdot \frac{1}{M}\sum_{|x_i| \le \alpha} 1 - \frac{2}{M}\sum_{|x_i| > \alpha} (|x_i| - \alpha) = 0
$$

将 $J'(\alpha) = 0$ 直接重排（等价于对分段二次函数做单步精确 Newton 更新），得到极简的无学习率不动点迭代公式：

$$
\alpha_{t+1} = \frac{\sum_{|x_i| > \alpha_t} |x_i|}{\frac{1}{3\cdot 4^N}\sum_{|x_i| \le \alpha_t} 1 + \sum_{|x_i| > \alpha_t} 1}
$$

通常仅需 **5–10 次迭代**即可快速收敛至全局最优 MSE 截断点，且可在每个训练步极低开销地在线执行。

### 3.2 TensorRT KL 散度（熵校准）完整算法拆解

![Slide 36：TensorRT KL 散度校准在 AlexNet、ResNet-152、GoogleNet 四层激活直方图上的实测裁剪阈值位置，精准避开了 ResNet-152 长尾离群值](/assets/images/lec06_s36.png)

相比于单纯最小化欧氏平方误差（MSE 对极端大幅值样本权重过大），**TensorRT [Migacz, 2017]** 从信息论出发，最小化原始分布 $P$ 与量化重构分布 $Q$ 之间的 **KL 散度** $D_{\mathrm{KL}}(P \parallel Q) = \sum_i P(i)\log\frac{P(i)}{Q(i)}$。其工程实现中有一个极易踩坑的细节：**$P$（比如 2048 个 FP32 精细直方图桶）与 $Q$（128 个 INT8 正半轴桶）的支撑集长度不同，如何对齐计算 KL 散度？**

TensorRT 的标准 4 步校准流程如下（附可直接运行的 NumPy 参考实现）：
1. **采集细粒度直方图**：在校准集上统计激活绝对值（或 ReLU 后非负值）的 $B = 2048$ 桶直方图 `hist`。
2. **枚举候选截断桶 $i \in [128, 2048)$**：
   - 构造参考分布 $P$：取前 $i$ 个桶 `hist[:i]`，并将被截断的尾部总概率质量 $\sum_{j=i}^{2047} \text{hist}[j]$ **全部折叠累加到第 $i-1$ 个边界桶**（真实反映饱和截断 `clamp` 的物理行为！），再归一化。
3. **量化合并与展开重构 $Q$**：
   - 将前 $i$ 个细桶均匀合并为 $M = 128$ 个 INT8 粗桶（每粗桶求和）；
   - 将每个粗桶的总计数**均匀回填到其内部原始非零的细桶位置**（关键：零计数桶保持为 0，否则 $Q$ 会把概率密度错误摊薄到空桶里，造成虚假 KL 激增），最后归一化得到长度同样为 $i$ 的 $Q$。
4. **选取最小 KL 散度对应的 $i^*$**：最优截断阈值 $T^* = (i^* + 0.5)\cdot \text{bin\_width}$。

```python
import numpy as np

def tensorrt_kl_calibrate(activations: np.ndarray, num_bins: int = 2048, num_quant_bins: int = 128) -> float:
    """TensorRT 风格 KL 散度校准参考实现（以非负/绝对值分布为例）"""
    abs_act = np.abs(activations.ravel())
    max_val = float(abs_act.max())
    if max_val == 0.0:
        return 0.0
    hist, bin_edges = np.histogram(abs_act, bins=num_bins, range=(0.0, max_val))
    hist = hist.astype(np.float64)

    best_kl = float("inf")
    best_i = num_quant_bins

    for i in range(num_quant_bins, num_bins + 1):
        # 1. 构造参考分布 P：将尾部离群值折叠进边界桶 i-1
        P = hist[:i].copy()
        P[-1] += hist[i:].sum()
        p_sum = P.sum()
        if p_sum == 0:
            continue
        P /= p_sum

        # 2. 将 i 个细桶合并为 num_quant_bins 个粗桶，再仅回填至非零位置得到 Q
        sliced = hist[:i]
        edges = np.linspace(0, i, num_quant_bins + 1)
        Q = np.zeros(i, dtype=np.float64)
        for b in range(num_quant_bins):
            left, right = int(np.floor(edges[b])), int(np.floor(edges[b + 1]))
            if right <= left:
                continue
            segment = sliced[left:right]
            nz_count = np.count_nonzero(segment)
            if nz_count > 0:
                avg_mass = segment.sum() / nz_count
                Q[left:right] = np.where(segment > 0, avg_mass, 0.0)

        q_sum = Q.sum()
        if q_sum == 0:
            continue
        Q /= q_sum

        # 3. 计算 KL(P || Q)（仅在 P > 0 处求值，加微小 epsilon 防止 log(0)）
        mask = P > 0
        kl = np.sum(P[mask] * np.log(P[mask] / (Q[mask] + 1e-12)))
        if kl < best_kl:
            best_kl = kl
            best_i = i

    return float(bin_edges[best_i])
```

### 3.3 AdaRound 的二阶泰勒本质：为什么最近邻舍入（RTN）次优？

对已收敛模型做权重扰动 $\Delta w = \tilde{w} - w$，将任务损失 $\mathcal{L}(w + \Delta w)$ 做二阶泰勒展开（收敛点一阶梯度 $g \approx 0$）：

$$
\mathbb{E}[\Delta \mathcal{L}] \approx \frac{1}{2} \Delta w^\top H^{(w)} \Delta w = \frac{1}{2} \sum_i H^{(w)}_{ii} \Delta w_i^2 + \frac{1}{2} \sum_{i \neq j} H^{(w)}_{ij} \Delta w_i \Delta w_j
$$

- **最近邻舍入（RTN）**只最小化了每个元素的 $|\Delta w_i|$（即只顾及对角项 $\sum_i \Delta w_i^2$），完全无视了非对角交叉项 $H^{(w)}_{ij} \Delta w_i \Delta w_j$。
- 若 $H^{(w)}_{ij} > 0$，令 $\Delta w_i$ 与 $\Delta w_j$ **符号相反**（一个向上取整、一个向下取整）可以让交叉项取负值，主动抵消对角项误差！
- 直接计算并求逆全局 Hessian $H^{(w)}$ 不可行，但 **Nagel et al. (2020)** 证明，在假设每层输出 Hessian 近似常对角阵的前提下，最小化逐层输出特征重建误差 $\|W x - \tilde{W} x\|_F^2$ 在数学上**精确等价于最小化包含跨权重交互项的局部二次型 $\Delta W (X X^\top) \Delta W^\top$**！
- 为了用梯度下降解离散选择 $\delta \in \{0, 1\}$，AdaRound 采用 **Rectified Sigmoid** $h(V) = \operatorname{clip}(\sigma(V)(\zeta - \gamma) + \gamma, 0, 1)$（常取 $\gamma = -0.1, \zeta = 1.1$，使边界可精确触达 0 和 1），配合退火正则项 $f_{\text{reg}}(V) = \sum_{i,j} \left(1 - |2h(V_{i,j}) - 1|^\beta\right)$（训练中逐步降低 $\beta$，先放开连续探索，后期锁死到 $\{0, 1\}$）。

---

## 4. BatchNorm 折叠（BatchNorm Folding）完整代数推导

在 CNN（ResNet / MobileNet）的推理图与 QAT 训练图中，`Conv -> BatchNorm -> ReLU` 是最核心的计算模块。**在量化之前必须将 BatchNorm 折叠（Fold）进前序 Conv/FC 层**，原因有三：
1. 若不折叠，Conv 的 INT32 累加结果必须反量化回 FP32 才能执行 BN 的浮点减均值/除方差，再重新量化回 INT8 进入下一层，彻底摧毁纯整数推理流并引入双重量化误差；
2. BN 属于极低计算密度的访存受限算子（Memory-Bound），折叠后可完全消除一次特征图读写带宽；
3. 折叠会直接改变等效权重的动态范围（这正是 Slide 14 中 MobileNetV2 跨通道权重相差 $100\times$ 的幕后推手之一）。

### 4.1 推理期静态 BN 折叠公式推导

设卷积层第 $c_o$ 个输出通道的线性输出为 $z_{c_o} = W_{c_o} * X + b_{c_o}$，紧随其后的 BatchNorm 变换为：

$$
y_{c_o} = \gamma_{c_o} \cdot \frac{z_{c_o} - \mu_{c_o}}{\sqrt{\sigma_{c_o}^2 + \epsilon}} + \beta_{c_o}
$$

其中 $\mu_{c_o}, \sigma_{c_o}^2$ 为训练期统计好的 Running Mean / Running Variance，$\gamma_{c_o}, \beta_{c_o}$ 为可学习的仿射缩放与平移参数，$\epsilon$ 为数值稳定常数（如 $10^{-5}$）。将 $z_{c_o}$ 代入并按线性项与常数项合并：

$$
y_{c_o} = \left(\frac{\gamma_{c_o}}{\sqrt{\sigma_{c_o}^2 + \epsilon}} W_{c_o}\right) * X + \left(\beta_{c_o} + \frac{\gamma_{c_o}}{\sqrt{\sigma_{c_o}^2 + \epsilon}}(b_{c_o} - \mu_{c_o})\right) = \tilde{W}_{c_o} * X + \tilde{b}_{c_o}
$$

由此得到推理期精确等价的折叠权重与折叠偏置：

$$
\boxed{
\tilde{W}_{c_o} = \frac{\gamma_{c_o}}{\sqrt{\sigma_{c_o}^2 + \epsilon}}\, W_{c_o}, \qquad
\tilde{b}_{c_o} = \beta_{c_o} + \frac{\gamma_{c_o}}{\sqrt{\sigma_{c_o}^2 + \epsilon}}\,(b_{c_o} - \mu_{c_o})
}
$$

此后只需对 $\tilde{W}_{c_o}$ 执行逐通道对称量化，并将 $\tilde{b}_{c_o}$ 量化为 32-bit 偏置 $q_b$（缩放因子 $S_{W,c_o} S_X$），整条 `Conv + BN + ReLU` 链路即融合为一个纯整数卷积核加 ReLU 截断（`clamp(q_Y, Z_Y, q_max)`）！

### 4.2 QAT 中的动态 BN 折叠陷阱与抖动抑制（Jacob et al., CVPR 2018）

在 QAT 训练期间，直接套用静态折叠会遇到棘手的**训练-推理不一致与批次统计抖动（Batch Statistics Jitter）**问题：
- **为什么不能只用旧的 Running Stats 折叠？** 训练中权重 $W$ 不断更新，特征分布实时漂移，若冻结旧 $(\mu_{\text{EMA}}, \sigma_{\text{EMA}})$ 会导致特征发散；
- **为什么直接用当前 Mini-Batch 统计量 $(\mu_B, \sigma_B)$ 量化 $\tilde{W}$ 也会出问题？** 小 Batch Size 下 $\sigma_B$ 每步剧烈震荡，会导致 $\tilde{W} = \frac{\gamma}{\sqrt{\sigma_B^2+\epsilon}} W$ 跨量化格点高频跳变，破坏 QAT 收敛。

**工业标准解法（两步前向 + EMA 稳定缩放，PyTorch `ConvBn2d` QAT 与 TensorFlow 实现的核心）**：
1. **探针前向（未量化统计）**：先用全精度权重算一次 $z = W * X$，提取当前 Mini-Batch 的 $(\mu_B, \sigma_B^2)$ 并同步更新全局 $(\mu_{\text{EMA}}, \sigma_{\text{EMA}}^2)$；
2. **用稳定的 $\sigma_{\text{EMA}}$ 构造折叠权重并做伪量化**：
   $$
   \tilde{W}_{\text{fold}} = \frac{\gamma}{\sqrt{\sigma_{\text{EMA}}^2 + \epsilon}}\, W \xrightarrow{\;\text{FakeQuant}\;} Q(\tilde{W}_{\text{fold}})
   $$
3. **带方差校正项的量化前向**：用伪量化权重做卷积后，乘以校正比值 $\frac{\sqrt{\sigma_{\text{EMA}}^2+\epsilon}}{\sqrt{\sigma_B^2+\epsilon}}$ 再做当前 Batch 归一化（使训练期输出严格维持零均值单位方差），而在 QAT 最后几个 Epoch 彻底冻结 BN 统计量（`freeze_bn`），消除微小的训练-部署差距：
   $$
   y_{\text{QAT}} = \frac{\sqrt{\sigma_{\text{EMA}}^2 + \epsilon}}{\sqrt{\sigma_B^2 + \epsilon}} \Big( Q(\tilde{W}_{\text{fold}}) * Q(X) - \frac{\gamma}{\sqrt{\sigma_{\text{EMA}}^2+\epsilon}} \mu_B \Big) + \beta
   $$

---

## 5. QAT 与直通估计器（STE）：伪量化前向与反向梯度推导

当模型紧凑（如 MobileNetV1 在 INT8 PTQ 下狂跌 $11.8\%$ 甚至坍塌到 $0.1\%$）或位宽压低至 4-bit 及以下时，模型权重分布本身必须**主动重塑以适应离散网格**——这就是 QAT 的全部意义。

### 5.1 伪量化（FakeQuant）前向与 STE 反向图解

```text
                  [FP32 Master Weight W]  ◀─── 优化器更新: W ← W - lr * g_W
                            │                       (积累微小梯度，绝不丢失)
                            ▼
             ┌─────────────────────────────┐
             │  FakeQuant: Q(W) = S * q_W  │  前向: clip(round(W/S), q_min, q_max) * S
             └─────────────────────────────┘  反向 (STE): ∂Q(W)/∂W ≈ I(q_min ≤ W/S ≤ q_max)
                            │
                            ▼ Q(W) (FP32数值，但仅落在离散量化格点上)
  Q(X) ──────────────▶ [FP32 Conv + Folded BN + ReLU] ──▶ Y (FP32)
                                                           │
                                                           ▼
                                            ┌─────────────────────────────┐
                                            │  FakeQuant: Q(Y)            │  反向 (STE): g_Y ← ∂L/∂Q(Y)
                                            └─────────────────────────────┘
                                                           │
                                                           ▼ Q(Y) 送入下一层
```

### 5.2 为什么必须保留 FP32 主权重（Master Weights）？

设某层 4-bit 权重缩放步长为 $S \approx 0.05$，学习率 $\eta = 10^{-3}$，单步梯度 $|g_W| \approx 0.02$，则单步权重增量仅为：

$$
|\Delta W| = \eta \cdot |g_W| = 2 \times 10^{-5} \ll \frac{S}{2} = 0.025
$$

若直接在量化格点上更新权重，$W_{\text{new}} = Q(W - \Delta W)$ 每次都会被四舍五入回原格点，权重**永久冻结**！唯有在 FP32 主权重上持续累加这 $2\times 10^{-5}$ 的微小推动力，经过约 1250 步累积跨越半个步长 $S/2$ 后，量化值 $q_W$ 才会稳定跃迁到相邻整数档位。

### 5.3 STE 反向传播的精确次梯度（含可学习步长 $S$ 的 LSQ 拓展）

记仿射伪量化函数为（以对称或非对称统一形式）：

$$
\bar{x} = \frac{x}{S} + Z, \qquad q = \operatorname{clip}\!\left(\lfloor \bar{x} \rceil,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = S(q - Z)
$$

应用 STE（令 $\frac{\partial \lfloor u \rceil}{\partial u} = 1$）结合截断函数 $\operatorname{clip}$ 的真实导数，可得关于输入/权重 $x$ 的**带截断门控的 STE 梯度**：

$$
\frac{\partial \hat{x}}{\partial x} =
\begin{cases}
1, & q_{\min} \le \dfrac{x}{S} + Z \le q_{\max} \\[6pt]
0, & \text{其他（已进入饱和截断区）}
\end{cases}
$$

**进阶洞见（可学习步长量化 LSQ / PACT）**：若把缩放因子 $S$ 也设为可训练参数，对 $\hat{x} = S(q - Z)$ 求 $\frac{\partial \hat{x}}{\partial S}$：
- 当处于饱和区（$\bar{x} > q_{\max}$ 或 $\bar{x} < q_{\min}$）时，$q$ 为常数，故 $\frac{\partial \hat{x}}{\partial S} = q_{\max} - Z$ 或 $q_{\min} - Z$；
- 当处于内部未截断区时，由乘法求导与 STE：
  $$
  \frac{\partial \hat{x}}{\partial S} = (q - Z) + S \cdot \frac{\partial (\lfloor x/S + Z \rceil)}{\partial S} \approx (q - Z) - \frac{x}{S} = \lfloor \bar{x} \rceil - \bar{x}
  $$
这清晰揭示了步长 $S$ 的自平衡机制：截断区样本拉大 $S$，内部舍入误差推动 $S$ 微调对准真实分布，从而在 2–4 bit QAT 中大幅优于固定 MinMax/EMA 步长。

```python
import torch

class FakeQuantSTE(torch.autograd.Function):
    """带截断门控的直通估计器（STE）伪量化算子"""
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, qmin: int, qmax: int):
        x_div_s = x / scale + zero_point
        # 记录未截断掩码用于反向传播门控
        in_range = (x_div_s >= qmin) & (x_div_s <= qmax)
        ctx.save_for_backward(in_range)
        q = torch.clamp(torch.round(x_div_s), qmin, qmax)
        return (q - zero_point) * scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (in_range,) = ctx.saved_tensors
        # 区间内直通 (grad * 1)，截断区梯度置零 (grad * 0)
        grad_x = grad_output * in_range.to(grad_output.dtype)
        return grad_x, None, None, None, None
```

---

## 6. 二值与三值极低比特量化：XNOR-Net、TTQ 与现代 BitNet b1.58

### 6.1 BWN 最优缩放因子 $\alpha^* = \frac{1}{n}\|W\|_1$ 闭式证明

目标：用 $\alpha W_{\mathbb{B}}$（其中 $W_{\mathbb{B}} \in \{-1, +1\}^n$，$\alpha > 0$）近似浮点权重向量 $W \in \mathbb{R}^n$，最小化平方误差：

$$
J(W_{\mathbb{B}}, \alpha) = \|W - \alpha W_{\mathbb{B}}\|_2^2 = W^\top W - 2\alpha W^\top W_{\mathbb{B}} + \alpha^2 \underbrace{W_{\mathbb{B}}^\top W_{\mathbb{B}}}_{=\,n}
$$

1. **固定 $\alpha > 0$ 优化 $W_{\mathbb{B}}$**：要最小化 $J$，只需最大化内积 $W^\top W_{\mathbb{B}} = \sum_{i=1}^n W_i W_{\mathbb{B},i}$，显然逐元素取同号最优，即 $W_{\mathbb{B}}^* = \operatorname{sign}(W)$，此时 $W^\top W_{\mathbb{B}}^* = \sum_{i=1}^n |W_i| = \|W\|_1$。
2. **代入 $W_{\mathbb{B}}^*$ 优化 $\alpha$**：令一阶导数为零：
   $$
   \frac{\partial J}{\partial \alpha} = -2\|W\|_1 + 2n\alpha = 0 \implies \boxed{\alpha^* = \frac{1}{n}\|W\|_1}
   $$

在 Slide 60 的 AlexNet 实验上，仅仅补上这一行均值缩放，ImageNet Top-1 精度损失便从 BinaryConnect 的 **$-21.2\%$** 骤降至 BWN 的 **$+0.2\%$**——这证明 1-bit 权重丢失的核心信息并非符号，而是每层/每通道的幅值尺度。

### 6.2 XNOR-Net 硬件位运算原语：为何能实现 $58\times$ 算力加速？

当权重与激活均二值化为 $\{-1, +1\}$ 时，以单比特 `1` 编码 $+1$、`0` 编码 $-1$，记 $b_w, b_x \in \{0, 1\}$。二者的真实乘积满足恒等式：

$$
w_j \cdot x_j = 2 \cdot \big(b_{w,j} \;\mathrm{xnor}\; b_{x,j}\big) - 1
$$

对长度为 $n$ 的向量求和：

$$
y = \sum_{j=1}^{n} w_j x_j = \sum_{j=1}^{n} \Big(2\,(b_{w,j}\;\mathrm{xnor}\;b_{x,j}) - 1\Big) = -n + 2\sum_{j=1}^{n}(b_{w,j}\;\mathrm{xnor}\;b_{x,j}) = -n + \big(\operatorname{popcount}(b_w \;\mathrm{xnor}\; b_x) \ll 1\big)
$$

**硬件吞吐量推导**：
- 在普通 64-bit CPU（如支持 `POPCNT` 指令的 x86-64）上，将 64 个二值权重打包进一个 `uint64_t` 寄存器，64 个二值激活打包进另一个 `uint64_t` 寄存器；
- 执行一次 **64 元素点积** 仅需 1 条 `XNOR` 指令 + 1 条硬件 `POPCNT` 指令 + 1 次整数累加，而 FP32 标量执行 64 次 MAC 需要 64 条浮点乘加指令；
- 考虑少量外层浮点缩放因子 $\alpha_W \cdot \alpha_X$ 的分摊开销，最终在真实 CPU 上可兑现约 **$58\times$ 的卷积计算加速**与 **$32\times$ 的权重存储压缩**！

### 6.3 三值量化（TWN / TTQ）与现代 LLM 延伸：BitNet b1.58

![Slide 69：可训练三值量化（TTQ）完整数据流与 ResNet-18 精度跃升——引入独立可学习的负/正缩放参数 Wn 与 Wp 打破对称限制，将精度从 TWN 的 65.3% 推高至 66.6%](/assets/images/lec06_s69.png)

1. **TWN [Li et al., 2016]**：在 $\{-r_t, 0, +r_t\}$ 下最小化 $\|W - r_t W_{\mathbb{T}}\|_2^2$。给定阈值 $\Delta$，非零集合为 $I_\Delta = \{i : |W_i| > \Delta\}$，最优缩放仍为该集合的 $L_1$ 均值 $r_t^*(\Delta) = \frac{1}{|I_\Delta|}\sum_{i \in I_\Delta}|W_i|$；在近似高斯/均匀先验下，$\Delta^* \approx 0.7\,\mathbb{E}[|W|]$ 是极佳的免搜索闭式近似，同时天然产生约 $30\%$–$50\%$ 的零值稀疏性。
2. **TTQ [Zhu et al., ICLR 2017]**：将缩放拆分为两个可学习的非对称参数 $(w_p, w_n)$，反向传播时梯度分别流向三处：
   - 对正/负缩放参数：$\frac{\partial L}{\partial w_p} = \sum_{i \in I_p} \frac{\partial L}{\partial \tilde{W}_i}$，$\frac{\partial L}{\partial w_n} = -\sum_{i \in I_n} \frac{\partial L}{\partial \tilde{W}_i}$；
   - 对全精度主权重 $W_i$（按所在区间缩放的 STE）：在 $I_p$ 内乘以 $w_p$，在 $I_n$ 内乘以 $w_n$，在零区 $|W_i| \le \Delta$ 内保持 $1$（确保死区权重仍有机会恢复为非零！）。
3. **现代大模型前沿衔接——BitNet b1.58 [Ma et al., 2024]**：
   2024–2026 年间，三值量化在 LLM 领域迎来爆发性复兴。**BitNet b1.58** 将 Transformer 所有线性层权重从头训练（QAT）约束为纯三值集合 $\{-1, 0, +1\}$（每个参数的信息熵上界为 $\log_2 3 \approx 1.585\text{ bits}$），采用极简的 **AbsMean 量化函数**：
   $$
   \tilde{W} = \operatorname{RoundClip}\!\left(\frac{W}{\gamma + \epsilon},\; -1,\; 1\right), \qquad \gamma = \frac{1}{nm}\sum_{i,j}|W_{ij}|
   $$
   配合逐 Token INT8 激活量化，矩阵乘法 $Y = \tilde{W} X$ 中**彻底消除了所有硬件乘法器（Multiplier-Free MatMul）**，仅剩 INT8 加法、减法与跳过（Skip Zero）！在大规模参数（$\ge 3\text{B}$）下，BitNet b1.58 在困惑度（PPL）与下游任务精度上已可匹配同尺寸 FP16 LLaMA，同时大幅削减 HBM 访存带宽与芯片算术能耗（INT8 加法能耗仅为 FP16 乘法的 $\sim 1/30$）。

---

## 7. 自动混合精度量化（HAQ）与位串行硬件协同

![Slide 78：HAQ 在 MobileNetV1 上分别以模型大小、推理延迟、推理能耗为约束的多目标 Pareto 曲线，全面碾压统一位宽量化](/assets/images/lec06_s78.png)

为什么统一位宽（例如全网 4-bit）在物理上注定次优？
1. **层间敏感度不均**：第一层（直接面对 RGB 像素，通道少）与最后一层分类头（直接输出 Logits）信息密度极高，4-bit 会造成不可逆的精度损失；而中间大宽度 $1\times 1$ Pointwise 卷积参数冗余极大，压到 3–4 bit 几乎无损。
2. **算子硬件瓶颈异构**：如 MobileNet 中的 $3\times 3$ Depthwise 卷积参数量极小但激活读写多（访存受限、算术强度低），给权重高比特几乎不增体积与延迟；而 $1\times 1$ Pointwise 卷积参数密集（权重占比 $>90\%$），降权重量化位宽收益最高。
3. **位串行加速器（BitFusion / BISMO）的硬件映射**：
   - 在 Bit-Serial PE 中，权重位宽 $b_W$ 与激活位宽 $b_A$ 直接决定移位-累加的时钟周期数（计算量近似正比于 $b_W \cdot b_A$，而访存量分别正比于 $b_W$ 和 $b_A$）。
   - **HAQ [Wang et al., CVPR 2019]** 将真实硬件模拟器嵌入 DDPG（Actor-Critic）强化学习闭环中：每步决策单层的 $(b_W^{(\ell)}, b_A^{(\ell)})$，当总延迟/总能耗超出目标预算时，强制将超出部分线性缩减至刚好满足硬约束，随后快速微调评估验证精度作为 Reward。
   - **令人惊叹的自动化发现**：在云端硬件（计算资源宽裕、带宽极大）上，HAQ 自动为算力密集层分配低激活位宽；而在边缘端硬件（片上 SRAM 极小、外部 DRAM 昂贵）上，HAQ 自动针对大权重层优先压缩权重位宽、对深度可分离层保留较高精度——这是人工在 $64^n$ 空间中绝对无法手工调出的硬件定制策略。

---

## 8. 深度推导与工程自测

{% details 深度推导 1：分组量化（VSQ / MX4 / NVFP4）的元数据存储开销与有效位宽核算 %}
**问题**：假设一个线性层权重矩阵维度为 $4096 \times 4096$，元素均采用 4-bit 量化。请分别计算以下四种粒度方案的**等效平均位宽 $b_{\text{eff}}$** 以及该层权重张量的**总显存占用（MB）**：
1. Per-Channel（沿输出通道 4096，每通道 1 个 FP16 缩放因子）；
2. 标准 Group-Wise INT4（组大小 $G = 128$，每组 1 个 FP16 缩放因子 + 1 个 FP16 零点）；
3. VS-Quant（L0 组大小 $G_0 = 16$ 配 UINT4 缩放因子；L1 为 Per-Channel 配 FP16 缩放因子）；
4. MX4（每元素 `S1M2` 占 3 bit；L0 组大小 $G_0 = 2$ 配 1-bit `E1M0`；L1 组大小 $G_1 = 16$ 配 8-bit `E8M0`）。

**解答**：
该层总参数量 $N = 4096 \times 4096 = 16{,}777{,}216$（约 $16.78\text{M}$）。

1. **Per-Channel**：
   - 每通道含 4096 个元素，均摊 16-bit 缩放因子：$b_{\text{eff}} = 4 + \frac{16}{4096} = 4.0039\text{ bits}$。
   - 总显存：$\frac{16{,}777{,}216 \times 4.0039}{8 \times 1024^2} \approx \mathbf{8.008\text{ MB}}$。
2. **Group-Wise INT4（$G=128$，非对称）**：
   - 每 128 个元素附加 $16 + 16 = 32\text{ bits}$ 元数据：$b_{\text{eff}} = 4 + \frac{32}{128} = \mathbf{4.25\text{ bits}}$。
   - 总显存：$\frac{16{,}777{,}216 \times 4.25}{8 \times 1024^2} = \mathbf{8.500\text{ MB}}$。（若改为对称或 4-bit 整型零点，元数据可降至 $20/128 \approx 0.156\text{ bit}$）。
3. **VS-Quant**：
   - L0 开销 $\frac{4}{16} = 0.25\text{ bit}$，L1 开销 $\frac{16}{4096} = 0.0039\text{ bit}$：$b_{\text{eff}} = 4 + 0.25 + 0.0039 \approx \mathbf{4.254\text{ bits}}$。
   - 总显存：$\approx \mathbf{8.508\text{ MB}}$——以与 $G=128$ 几乎完全相同的显存开销，实现了细粒度 **$8\times$（$G=16$）** 的动态范围适应能力！
4. **MX4**：
   - $b_{\text{eff}} = 3 + \frac{1}{2} + \frac{8}{16} = \mathbf{4.000\text{ bits}}$。
   - 总显存：精确等于 $\mathbf{8.000\text{ MB}}$，且因为所有缩放因子均为 2 的幂次，硬件端无需浮点/整数缩放乘法器。
{% enddetails %}

{% details 深度推导 2：BatchNorm 折叠引发通道离群值的数值诊断与应对策略 %}
**问题**：某 Depthwise 卷积层的第 1、2 号输出通道原始权重均为 $W_1, W_2 \sim \mathcal{U}[-0.5, 0.5]$，无偏置。后接 BatchNorm 层参数为：
- 通道 1：$\gamma_1 = 1.0,\; \sigma_1^2 = 0.25,\; \epsilon = 10^{-5}$
- 通道 2：$\gamma_2 = 1.0,\; \sigma_2^2 = 0.00009,\; \epsilon = 10^{-5}$（该通道激活接近恒定值，方差极小）

请计算 BN 折叠后两通道的等效权重范围，并计算采用 **Per-Tensor 对称 INT8** 量化时通道 1 的实际有效位宽损失，以及提出至少两种系统级缓解方法。

**解答**：
1. **折叠权重幅值计算**：
   - 通道 1 缩放倍率：$\frac{\gamma_1}{\sqrt{\sigma_1^2 + \epsilon}} \approx \frac{1.0}{0.5} = 2.0 \implies \tilde{W}_1 \in [-1.0,\; +1.0]$。
   - 通道 2 缩放倍率：$\frac{\gamma_2}{\sqrt{\sigma_2^2 + \epsilon}} = \frac{1.0}{\sqrt{10^{-4}}} = 100.0 \implies \tilde{W}_2 \in [-50.0,\; +50.0]$。
   - 两通道动态范围相差 **$50\times$**（在 MobileNetV2 真实权重中常超 $100\times$）。
2. **Per-Tensor INT8 有效分辨率坍塌**：
   - 全局步长 $S = \frac{50.0}{127} \approx 0.3937$。
   - 通道 1 的整个 $[-1.0, +1.0]$ 区间仅能映射到 $\operatorname{round}([-2.54, +2.54]) = \{-3, -2, -1, 0, 1, 2, 3\}$ 共 7 个整数值！
   - 通道 1 的实际有效位宽退化为 $\log_2 7 \approx \mathbf{2.81\text{ bits}}$，丢失了超过 5 bit 的表达精度。
3. **三种工程解法**：
   - **Per-Channel 权重量化**：直接给通道 1 分配 $S_1 = 1/127$、通道 2 分配 $S_2 = 50/127$，彻底解耦（最常用）。
   - **跨层权重均衡（Cross-Layer Equalization, CLE）[Nagel et al., ICCV 2019]**：利用 ReLU 的正齐次性 $\text{ReLU}(s \cdot x) = s \cdot \text{ReLU}(x)$（$s > 0$），将当前层通道 2 的权重除以 $s$，同时把下一层对应输入通道权重乘以 $s$，在不改变网络数学输出的前提下将大方差平摊到相邻两层。
   - **量化感知训练（QAT）**：训练期让网络主动抑制病态小方差通道或吸收截断误差。
{% enddetails %}

{% details 深度推导 3：XNOR-Net 64-bit 位打包吞吐量验证与 BitNet b1.58 算术对比 %}
**问题**：
1. 给定长度 $n = 8$ 的二值权重 $W = [+1, -1, -1, +1, +1, +1, -1, +1]$ 与二值激活 $X = [+1, +1, -1, -1, +1, -1, -1, +1]$。请将其编码为 8-bit 无符号整数，手动演示 `XNOR` + `popcount` + 左移计算全过程，并核对真实点积结果。
2. 相比于 XNOR-Net（W1A1），现代大模型 **BitNet b1.58** 选择了 **W1.58A8（权重三值 $\{-1,0,+1\}$ + 激活 INT8）** 而非 W1A1，请从**信息容量、乘法器硬件消除与精度平衡**三个维度分析原因。

**解答**：
1. **位运算手算核对**：
   - 编码规则：$+1 \to 1$，$-1 \to 0$。
   - $b_W = \texttt{1001\_1101}_2$，$b_X = \texttt{1100\_1001}_2$。
   - 按位同或（相同为 `1`，相异为 `0`）：
     $$\texttt{1001\_1101} \;\mathrm{xnor}\; \texttt{1100\_1001} = \texttt{1010\_1011}_2$$
   - 统计 `1` 的个数：$\operatorname{popcount}(\texttt{1010\_1011}_2) = 5$。
   - 代入公式：$y = -n + (\operatorname{popcount} \ll 1) = -8 + (5 \times 2) = \mathbf{+2}$。
   - 直接实数核对：$(+1) + (-1) + (+1) + (-1) + (+1) + (-1) + (+1) + (+1) = \mathbf{+2}$，完全精确！
2. **BitNet b1.58 选择 W1.58A8 的系统权衡**：
   - **信息容量与自然稀疏性**：权重加入 `0` 后，允许模型显式执行特征过滤（Feature Filtering），相比强行把小权重推向 $\pm 1$ 的二值化，三值表示在同等模型规模下大幅降低了表示误差。
   - **激活保留 INT8 避开精度悬崖**：从 Slide 67 已知，仅量化权重（BWN）几乎无损（$+0.2\%$），但将激活压到 1-bit（XNOR-Net）在 AlexNet 上会暴跌 $-12.4\%$，在存在极端激活离群值的 LLM 上更是灾难性的。保留逐 Token INT8 激活即可保住近乎无损的语言建模精度。
   - **硬件乘法器依然被 100% 消除**：虽然激活是 8-bit 整数，但权重仅取 $\{-1, 0, +1\}$，计算 $y_i = \sum_{W_{ij}=+1} x_j - \sum_{W_{ij}=-1} x_j$ 依然**不需要任何硬件乘法器**，只需 INT8 加减法器（以及对 0 权重的时钟门控跳过），在 LLM Decode 阶段既享受了约 $10\times$ 权重显存带宽压缩，又维持了与 FP16 相当的模型智能。
{% enddetails %}
