扩散模型（Diffusion Models）在图像、视频与物理世界仿真领域实现了生成质量的跃迁，但其底层计算模式却与传统判别模型甚至自回归 LLM 存在本质差异：**同一神经网络必须在几十至上千个去噪时间步上反复执行全分辨率前向推理，且每一步往往因无分类器引导（CFG）而消耗双倍 FLOPs**。本精学指南立足 MIT 6.5940 Lecture 17 全讲内容，沿“**数学基石 $\to$ 少步求解器（ODE/DDIM/DPM-Solver）与蒸馏（PD/CD） $\to$ 潜空间极致压缩（LDM/DC-AE） $\to$ 骨干算力画像（U-Net vs. DiT vs. Linear DiT） $\to$ 空间稀疏编辑（SIGE） $\to$ 长视频流式基础设施（LongLive 1.0/2.0）**”的工程主线，补齐讲义省略的公式推导与硬件级性能剖析。

## 1. 学习地图与系统瓶颈全景

在推理延迟视角下，扩散模型生成一张图像或一段视频的总计算量（Total FLOPs）可分解为四个乘法因子：

$$
\text{Total FLOPs} \;=\; \underbrace{N_{\text{steps}}}_{\text{去噪迭代步数}} \;\times\; \underbrace{c_{\text{CFG}}}_{\text{引导倍率 } (1 \text{ 或 } 2)} \;\times\; \underbrace{\text{FLOPs}_{\text{backbone}}(H/f,\, W/f,\, T_v)}_{\text{单步骨干网计算量（受 } f \text{ 与注意力阶次支配）}} \;+\; \underbrace{\text{FLOPs}_{\text{AE}}}_{\text{单次编码/解码开销}}
$$

本讲与下一讲的所有高效扩散技术，本质上都在对上述乘积中的某一项实施“降维打击”：

```text
总推理成本 =  N_steps   ×   c_CFG   ×   FLOPs_backbone(L_tokens, d)
                │             │                     │
                ▼             ▼                     ├─► 空间压缩 f: LDM(f8) → DC-AE(f32/f64/f128)
        ┌───────────────┐ ┌─────────┐               ├─► 算子复杂度: Softmax O(N²d) → SANA ReLU O(Nd²)
        │ ODE / DDIM /  │ │ CFG 蒸馏 │               ├─► 空间稀疏性: SIGE 局部编辑差分激活 Gather-GEMM-Scatter
        │ DPM-Solver /  │ │ 2x → 1x │               ├─► 时间上下文: LongLive Frame Sink + KV Recache
        │ PD / CD (1~4) │ └─────────┘               └─► 数值与系统: LongLive 2.0 NVFP4 W4A4 + Balanced SP
        └───────────────┘
```

<div class="callout" markdown="1">
<strong>核心系统洞察：为什么扩散模型的瓶颈不同于 LLM Decode？</strong><br/>
LLM Decode 每步只处理 1 个新 Token，算术强度（Arithmetic Intensity）极低，属于典型的<strong>显存带宽受限（Memory-Bound）</strong>；而图像/视频扩散模型的每一步都需要并行去噪成千上万个空间/时空潜变量 Token，其 GEMM 矩阵维度大，通常处于<strong>算力受限（Compute-Bound）</strong>区域（仅在 U-Net 极浅层高分辨率卷积或超大分辨率 Softmax 注意力读写 $N\times N$ 矩阵时退化为带宽受限）。因此，削减有效 FLOPs（降步数 $N_{\text{steps}}$、提压缩率 $f$、换线性注意力、做空间稀疏与 FP4 Tensor Core 计算）能直接转化为近似线性的端到端延迟收益。
</div>

---

## 2. DDPM 数学基石：后验闭式推导与 Score Matching 等价性

讲义 Slides 10–17 给出了前向扩散核 $q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\bar{\alpha}_t}\mathbf{x}_0, (1-\bar{\alpha}_t)\mathbf{I})$ 与反向采样均值公式，却省略了**为何噪声预测网络 $\boldsymbol{\epsilon}_\theta$ 能导出那个精确系数**。下面补齐这段关键推导。

### 2.1 条件真实后验 $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ 的精确解

虽然无条件反向转移 $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ 不可解析计算，但在给定初始干净图像 $\mathbf{x}_0$ 时，利用贝叶斯公式与马尔可夫性质，条件后验是精确的高斯分布：

$$
q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \frac{q(\mathbf{x}_t \mid \mathbf{x}_{t-1}, \mathbf{x}_0)\, q(\mathbf{x}_{t-1} \mid \mathbf{x}_0)}{q(\mathbf{x}_t \mid \mathbf{x}_0)} = \frac{q(\mathbf{x}_t \mid \mathbf{x}_{t-1})\, q(\mathbf{x}_{t-1} \mid \mathbf{x}_0)}{q(\mathbf{x}_t \mid \mathbf{x}_0)}
$$

将三个高斯密度代入指数项并按 $\mathbf{x}_{t-1}$ 配方（二次项系数决定方差倒数，一次项系数决定均值）：

$$
\exp\!\left(-\frac{1}{2}\left[\frac{(\mathbf{x}_t - \sqrt{\alpha_t}\mathbf{x}_{t-1})^2}{\beta_t} + \frac{(\mathbf{x}_{t-1} - \sqrt{\bar{\alpha}_{t-1}}\mathbf{x}_0)^2}{1-\bar{\alpha}_{t-1}} - \frac{(\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\mathbf{x}_0)^2}{1-\bar{\alpha}_t}\right]\right)
$$

整理 $\mathbf{x}_{t-1}^2$ 项系数得到后验方差 $\tilde{\beta}_t$，整理 $\mathbf{x}_{t-1}$ 一次项系数得到后验均值 $\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0)$：

$$
\tilde{\beta}_t = \frac{1 - \bar{\alpha}_{t-1}}{1 - \bar{\alpha}_t}\,\beta_t, \qquad \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0) = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t}{1 - \bar{\alpha}_t}\,\mathbf{x}_0 + \frac{\sqrt{\alpha_t}(1 - \bar{\alpha}_{t-1})}{1 - \bar{\alpha}_t}\,\mathbf{x}_t
$$

### 2.2 从 $\mathbf{x}_0$-预测到 $\boldsymbol{\epsilon}$-预测与 Score Function

由扩散核 $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$，反解出干净图像的估计值：

$$
\hat{\mathbf{x}}_0(\mathbf{x}_t, t) = \frac{1}{\sqrt{\bar{\alpha}_t}}\left(\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right)
$$

将其代入 $\tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0)$ 并利用 $\bar{\alpha}_t = \alpha_t \bar{\alpha}_{t-1}$ 与 $\beta_t = 1 - \alpha_t$ 化简：

$$
\begin{aligned}
\boldsymbol{\mu}_\theta(\mathbf{x}_t, t) &= \frac{\sqrt{\bar{\alpha}_{t-1}}(1-\alpha_t)}{(1-\bar{\alpha}_t)\sqrt{\bar{\alpha}_t}}\left(\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\mathbf{x}_t \\
&= \frac{1}{\sqrt{\alpha_t}}\left[\frac{(1-\alpha_t) + \alpha_t(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}\mathbf{x}_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right] \\
&= \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right)
\end{aligned}
$$

这正是 Slide 17 中 DDPM 采样算法的精确更新式！同时，对 $q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\sqrt{\bar{\alpha}_t}\mathbf{x}_0, (1-\bar{\alpha}_t)\mathbf{I})$ 取对数梯度，可得扩散噪声预测与**得分函数（Score Function）**的严格对应：

$$
\nabla_{\mathbf{x}_t}\log q(\mathbf{x}_t \mid \mathbf{x}_0) = -\frac{\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\mathbf{x}_0}{1-\bar{\alpha}_t} = -\frac{\boldsymbol{\epsilon}}{\sqrt{1-\bar{\alpha}_t}} \;\Longrightarrow\; \nabla_{\mathbf{x}_t}\log p_t(\mathbf{x}_t) \approx -\frac{1}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)
$$

这一恒等式直接解释了 Slides 20–24 的引导机制：对数密度梯度相加（$\nabla \log p_\theta(\mathbf{x}_t \mid c) + \omega \nabla \log p_\phi(c \mid \mathbf{x}_t)$）等价于在预测噪声 $\boldsymbol{\epsilon}_\theta$ 上减去缩放后的引导梯度；而在 CFG 中，将 $\nabla \log \tilde{p}_t(\mathbf{x}_t \mid c) = (\omega + 1)\nabla \log p_t(\mathbf{x}_t \mid c) - \omega \nabla \log p_t(\mathbf{x}_t)$ 乘以 $-\sqrt{1-\bar{\alpha}_t}$，即得 $\tilde{\boldsymbol{\epsilon}} = (\omega + 1)\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c) - \omega\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$。

![Lecture 17 Slide 17：DDPM 采样流程与噪声调度曲线。从左上方三图可见，在 $T=1000$ 步线性 $\beta_t$ 调度下，$\alpha_t$ 仅从 $1.000$ 缓慢降至 $0.980$（确保单步逆向高斯近似成立），$\bar{\alpha}_t$ 在 $t \approx 600$ 后趋近于 0，此时信号彻底淹没在噪声中。](/assets/images/lec17_s17.png)

---

## 3. 少步采样加速：概率流 ODE、DDIM 与 DPM-Solver

原始 DDPM 的致命效率缺陷在于：为保证“真实反向转移 $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ 近似高斯分布”，必须设置极小步长 $\beta_t \ll 1$，被迫串行迭代 **$T = 1000$ 步**。如何将 1000 步压缩至 10–50 步且无需重新训练模型？答案在于将离散马尔可夫链改写为连续微分方程求解。

### 3.1 从反向 SDE 到概率流 ODE（Probability Flow ODE）

[Song et al., ICLR 2021] 证明，前向扩散的连续时间极限是随机微分方程（SDE）：

$$
\mathrm{d}\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\,\mathrm{d}t + g(t)\,\mathrm{d}\mathbf{w}
$$

对于 VP-SDE（对应 DDPM 连续极限），有 $\mathbf{f}(\mathbf{x}, t) = -\frac{1}{2}\beta(t)\mathbf{x}$ 且 $g(t) = \sqrt{\beta(t)}$。该 SDE 存在一条**具有完全相同边缘分布 $p_t(\mathbf{x})$ 的确定性常微分方程——概率流 ODE（PF-ODE）**：

$$
\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t} = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2 \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\left[\mathbf{x} - \frac{1}{\sqrt{1-\bar{\alpha}(t)}}\boldsymbol{\epsilon}_\theta(\mathbf{x}, t)\right]
$$

**工程意义**：一旦移除布朗运动随机项 $\mathrm{d}\mathbf{w}$，反向去噪不再受限于马尔可夫小步长高斯假设，而是转化为标准的数值常微分方程初值问题——只要 ODE 轨迹足够平滑，就可采用大步长跳步及高阶数值积分器（二阶/三阶 Runge-Kutta 或多步线性法），以极低截断误差实现 $20\times \sim 50\times$ 步数缩减。

### 3.2 DDIM：非马尔可夫确定性跳步推导

**DDIM（Denoising Diffusion Implicit Models, [Song et al., ICLR 2021]）** 观察到：DDPM 的训练目标 $\mathcal{L}(\theta)$ **仅依赖于边缘分布 $q(\mathbf{x}_t \mid \mathbf{x}_0)$**，并不依赖于前向过程是否是马尔可夫链！因此，我们可以构造一族保持相同边缘分布 $q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\sqrt{\bar{\alpha}_t}\mathbf{x}_0, (1-\bar{\alpha}_t)\mathbf{I})$ 的非马尔可夫反向过程，由参数 $\sigma_t$ 控制随机性：

$$
\mathbf{x}_{t-1} = \underbrace{\sqrt{\bar{\alpha}_{t-1}}\,\hat{\mathbf{x}}_0(\mathbf{x}_t, t)}_{\text{预测干净图像方向}} + \underbrace{\sqrt{1 - \bar{\alpha}_{t-1} - \sigma_t^2}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}_{\text{指向 }\mathbf{x}_t\text{ 的确定性噪声方向}} + \underbrace{\sigma_t \boldsymbol{\epsilon}_t}_{\text{随机噪声项}}
$$

其中 $\hat{\mathbf{x}}_0(\mathbf{x}_t, t) = \frac{\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}}$，而 $\sigma_t = \eta \sqrt{\frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\left(1 - \frac{\bar{\alpha}_t}{\bar{\alpha}_{t-1}}\right)}$：
- 当 $\eta = 1$ 时，退化为原始随机 **DDPM**；
- 当 **$\eta = 0$** 时，随机项完全消失，成为确定性 **DDIM**：

$$
\mathbf{x}_{\tau_{i-1}} = \sqrt{\bar{\alpha}_{\tau_{i-1}}}\left(\frac{\mathbf{x}_{\tau_i} - \sqrt{1-\bar{\alpha}_{\tau_i}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_{\tau_i}, \tau_i)}{\sqrt{\bar{\alpha}_{\tau_i}}}\right) + \sqrt{1 - \bar{\alpha}_{\tau_{i-1}}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_{\tau_i}, \tau_i)
$$

两边同除以 $\sqrt{\bar{\alpha}_{\tau_{i-1}}}$ 并令 $\bar{\mathbf{x}}_t = \mathbf{x}_t / \sqrt{\bar{\alpha}_t}$、$\tilde{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$，上式可重写为：

$$
\bar{\mathbf{x}}_{\tau_{i-1}} - \bar{\mathbf{x}}_{\tau_i} = \left(\tilde{\sigma}_{\tau_{i-1}} - \tilde{\sigma}_{\tau_i}\right)\boldsymbol{\epsilon}_\theta(\mathbf{x}_{\tau_i}, \tau_i)
$$

由此可见：**DDIM 本质上是概率流 ODE 在信噪比坐标下的显式一阶欧拉离散（Euler Method）**。它支持在任意时间步子序列 $\{\tau_1, \dots, \tau_S\} \subset \{1, \dots, T\}$（例如 $S = 20 \sim 50$）上直接大跨度跳步，将计算量降低 $20\times \sim 50\times$，且因确定性映射天然支持潜变量插值与精确反转（DDIM Inversion）。

### 3.3 DPM-Solver 与 DPM-Solver++：指数积分器高阶求解

一阶欧拉法（DDIM）的局部截断误差为 $\mathcal{O}(h^2)$，步数压到 $10 \sim 15$ 步以下时画质迅速劣化。**DPM-Solver（[Lu et al., NeurIPS 2022]）** 剖析了扩散 PF-ODE 的半线性（Semi-linear）结构：

$$
\frac{\mathrm{d}\mathbf{x}_t}{\mathrm{d}t} = \underbrace{f(t)\mathbf{x}_t}_{\text{线性项（可解析精确积分！）}} + \underbrace{\frac{g^2(t)}{2\sigma_t}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}_{\text{非线性神经网络项}}
$$

传统通用 Runge-Kutta 求解器把线性项和非线性项混在一起做多项式近似，引入了不必要的线性离散误差。DPM-Solver 采用**常数变易法（指数积分器，Exponential Integrator）**并引入**半对数信噪比（Half Log-SNR）**变量 $\lambda_t = \log(\alpha_t / \sigma_t)$（其中 $\alpha_t = \sqrt{\bar{\alpha}_t},\; \sigma_t = \sqrt{1-\bar{\alpha}_t}$），得到从 $s$ 到 $t$ 的精确积分表示：

$$
\mathbf{x}_t = \frac{\alpha_t}{\alpha_s}\mathbf{x}_s - \alpha_t \int_{\lambda_s}^{\lambda_t} e^{-\lambda}\,\hat{\boldsymbol{\epsilon}}_\theta(\hat{\mathbf{x}}_\lambda, \lambda)\,\mathrm{d}\lambda
$$

随后仅对被积函数中的神经网络项 $\hat{\boldsymbol{\epsilon}}_\theta(\hat{\mathbf{x}}_\lambda, \lambda)$ 在 $\lambda_s$ 处做 $k-1$ 阶泰勒展开，而将指数核 $\int e^{-\lambda}(\lambda - \lambda_s)^m \mathrm{d}\lambda$ 精确解析积出：
- **$k=1$（DPM-Solver-1）**：精确等价于 DDIM；
- **$k=2 / 3$（DPM-Solver-2 / 3）**：在中点或三点评估网络，将误差降为 $\mathcal{O}(h^3) / \mathcal{O}(h^4)$，仅需 **10–20 步**即可达到甚至超越 1000 步 DDPM 质量；
- **DPM-Solver++**：在高 CFG 权重（如 $\omega = 7.5$）下，$\boldsymbol{\epsilon}$-预测的动态范围剧烈波动导致高阶外推震荡；DPM-Solver++ 改在**数据预测空间 $\mathbf{x}_\theta(\mathbf{x}_t, t)$** 上做指数积分并配合动态阈值裁剪（Dynamic Thresholding）与多步法（Multistep），使单次函数评估（NFE）即可实现二阶/三阶精度，成为 Stable Diffusion 与 SANA 等现代推理管线的默认高阶求解器。

| 求解器类别 | 数学本质 | 典型步数（NFE） | 是否需要重训 | CFG 稳定性与工程特点 |
| :--- | :--- | :---: | :---: | :--- |
| **DDPM** | 随机马尔可夫反向链（SDE 一阶） | `500–1000` | 否 | 步数极多，单图延迟高 |
| **DDIM** | 确定性非马尔可夫 / PF-ODE 一阶欧拉 | `25–50` | 否 | 支持 DDIM Inversion；$<20$ 步模糊 |
| **DPM-Solver** | 半线性 ODE 指数积分（$\boldsymbol{\epsilon}$ 空间） | `15–20` | 否 | 线性项精确积分；大 CFG 下偶发过冲 |
| **DPM-Solver++ (2M)** | 指数积分多步法（$\mathbf{x}_0$ 数据空间） | `10–20` | 否 | 兼顾速度与大 CFG 稳定性，工程首选 |

---

## 4. 步数极限压缩：渐进蒸馏、一致性蒸馏与 CFG 蒸馏

无需训练的高阶 ODE 求解器在 **8–10 步**左右触及理论天花板——因为轨迹本身的曲率决定了多项式近似的极限。要将采样压至 **1–4 步**（实现交互级或实时视频生成，如 LongLive 2.0 的 `NVFP4 Few-step` 达成 `45.7 FPS`），必须通过**模型蒸馏**把多步轨迹“拉直”或直接折叠进学生网络权重中。

### 4.1 渐进蒸馏（Progressive Distillation, PD）

[Salimans & Ho, ICLR 2022] 提出的**渐进蒸馏**采用分而治之的迭代倍减策略：
1. 固定一个需要 $N$ 步 DDIM 采样的教师网络 $\hat{\mathbf{x}}_\eta$；
2. 用教师参数初始化学生网络 $\hat{\mathbf{x}}_\theta$，训练学生用 **1 步**直接拟合教师连续执行 **2 步** DDIM 后的目标状态 $\mathbf{x}_{t - 2/N}^{\text{teacher}}$；
3. 反推出学生在该步应当输出的“有效干净图像目标” $\tilde{\mathbf{x}}$ 并以加权 MSE 最小化：

$$
\tilde{\mathbf{x}} = \frac{\mathbf{x}_{t - 2/N}^{\text{teacher}} - \frac{\sigma_{t-2/N}}{\sigma_t}\mathbf{x}_t}{\alpha_{t-2/N} - \frac{\sigma_{t-2/N}}{\sigma_t}\alpha_t}, \qquad \mathcal{L}_{\text{PD}}(\theta) = w(\lambda_t)\,\|\tilde{\mathbf{x}} - \hat{\mathbf{x}}_\theta(\mathbf{x}_t, t)\|_2^2
$$

4. 收敛后将学生晋升为新教师，步数减半 $N \leftarrow N/2$，迭代执行 $1024 \to 512 \to \dots \to 8 \to 4 \to 2$ 步。

**关键稳定化技巧（$v$-prediction）**：在步数极少、信噪比趋近 0（$\alpha_t \to 0$）时，$\boldsymbol{\epsilon}$-prediction 与 $\mathbf{x}_0$-prediction 之间的换算会产生 $1/\alpha_t$ 数值爆炸。PD 引入速度参数化 $\mathbf{v}_t = \alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0$，它在整个信噪比区间内范数恒定且梯度的信噪比权重平滑，极大稳定了极低步数蒸馏。

### 4.2 一致性模型与一致性蒸馏（Consistency Distillation, CD / LCM）

渐进蒸馏需要多轮串联重训，误差逐轮累积。[Song et al., ICML 2023] 提出的**一致性模型（Consistency Models）**与 [Luo et al., 2023] 的**潜在一致性模型（LCM）**直接利用 PF-ODE 轨迹的几何不变性，**一阶段完成蒸馏**：

- **自洽性（Self-Consistency）**：同一条 PF-ODE 轨迹上的任意两点 $(\mathbf{x}_t, t)$ 与 $(\mathbf{x}_{t'}, t')$ 映射到轨迹终点 $\mathbf{x}_\epsilon$ 的值必须完全相等：
  $$
  f_\theta(\mathbf{x}_t, t) = f_\theta(\mathbf{x}_{t'}, t') = \mathbf{x}_\epsilon, \qquad \forall t, t' \in [\epsilon, T]
  $$
- **边界条件强制满足**：通过跳跃连接系数构造 $f_\theta(\mathbf{x}, t) = c_{\text{skip}}(t)\mathbf{x} + c_{\text{out}}(t) F_\theta(\mathbf{x}, t)$，令 $c_{\text{skip}}(\epsilon) = 1,\; c_{\text{out}}(\epsilon) = 0$，保证 $f_\theta(\mathbf{x}, \epsilon) \equiv \mathbf{x}$ 严格成立。
- **一致性蒸馏目标**：在训练中任选相邻时间步 $t_{n+1} > t_n$，使用预训练教师模型配合一步高阶 ODE 求解器 $\Phi$（如 DDIM / DPM-Solver）推演出精确的下一步状态 $\hat{\mathbf{x}}_{t_n}^{\phi} = \mathbf{x}_{t_{n+1}} + (t_n - t_{n+1})\Phi(\mathbf{x}_{t_{n+1}}, t_{n+1}; \phi)$，强制在线学生网络与指数移动平均（EMA）目标网络 $\theta^-$ 在这两点输出一致：

$$
\mathcal{L}_{\text{CD}}(\theta, \theta^-; \phi) = \mathbb{E}\!\left[ d\!\left(f_\theta(\mathbf{x}_{t_{n+1}}, t_{n+1}),\; f_{\theta^-}(\hat{\mathbf{x}}_{t_n}^{\phi}, t_n)\right) \right]
$$

**多步采样权衡**：一致性模型天然支持 **1 步生成**（$\mathbf{x}_0 = f_\theta(\mathbf{x}_T, T)$），也可在 **2–4 步**中采用“去噪 $\to$ 重新加噪至更小时间步 $t_k$ $\to$ 再去噪”的交替迭代，以极小计算代价换取显著的细节锐度提升。

### 4.3 消除 CFG 双倍 FLOPs：CFG 引导蒸馏

如 Lecture 17 Slide 24 所强调，CFG 每步必须执行一次条件前向与一次无条件前向，使推理 FLOPs 直接翻倍（$c_{\text{CFG}} = 2$）。**引导蒸馏（Guidance Distillation，[Meng et al., CVPR 2023]）**在蒸馏阶段将引导强度 $\omega$ 作为额外嵌入条件输入学生网络 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c, \omega)$，直接拟合教师组合后的 CFG 噪声目标：

$$
\mathcal{L}_{\text{CFG-distill}}(\theta) = \mathbb{E}_{\omega \sim [\omega_{\min}, \omega_{\max}]}\!\left[\left\| \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c, \omega) - \Big((1+\omega)\boldsymbol{\epsilon}_\phi(\mathbf{x}_t, t, c) - \omega \boldsymbol{\epsilon}_\phi(\mathbf{x}_t, t, \varnothing)\Big) \right\|_2^2\right]
$$

推理时仅需执行**单次前向推理（$c_{\text{CFG}} = 1$）**即可获得任意强度 $\omega$ 的 CFG 效果，直接立省 $50\%$ 计算量，并与 LCM / PD 完美正交叠加（总加速可达 $2 \times (50/4) = 25\times$ 以上）。

---

## 5. 潜空间极致压缩：LDM、DC-AE 与 DC-AE 1.5 架构深度剖析

把扩散过程从像素空间迁入潜空间（LDM，Slide 27–29）是高分辨率生成走向工程落地的第一步，而 **DC-AE（ICLR 2025）** 与 **DC-AE 1.5** 则将这一维度的压缩推向物理极限。

![Lecture 17 Slide 29：潜在扩散模型（LDM）采样架构。$T$ 步去噪全部在压缩潜变量 $\mathbf{z}_t$ 上循环执行，昂贵的像素空间解码器 $D$ 在整个生成周期内只运行 1 次，其开销被 $T$ 步去噪彻底摊薄。](/assets/images/lec17_s29.png)

### 5.1 空间压缩比 $f$ 的二次方与四次方算力杠杆

以 $1024 \times 1024$ 高分辨率图像、Patch Size $p=2$ 的 DiT 骨干为例，量化不同空间压缩倍率 $f$ 对序列长度 $N = (H/(f\cdot p))\times(W/(f\cdot p))$ 与 Softmax 注意力矩阵规模 $N^2$ 的剧烈影响：

| 方案 | 空间压缩率 $f$ | 潜特征图尺寸 | Patchify 后 Token 数 $N$（$p=1$ 或 $p=2$） | Softmax Attention 矩阵元素数 $N^2$ | 相对 $f8$ 的注意力计算削减 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **像素空间扩散** | $f1$ | $1024 \times 1024$ | $262{,}144$（$p=2$） | $6.87 \times 10^{10}$ | OOM（不可行） |
| **SD-VAE（LDM）** | $f8$ | $128 \times 128$ | $4{,}096$（$p=2$） | $1.68 \times 10^{7}$ | $1\times$（基线） |
| **DC-AE ($f32$)** | $f32$ | $32 \times 32$ | $1{,}024$（$p=1$） | $1.05 \times 10^{6}$ | **$16\times$** |
| **DC-AE ($f64$)** | $f64$ | $16 \times 16$ | $256$（$p=1$） | $6.55 \times 10^{4}$ | **$256\times$** |

注意：当 $f$ 从 $8$ 提升到 $64$（$8\times$ 空间压缩），即使取消 Patchify（设 $p=1$），Token 数 $N$ 仍缩小 $16\times$，使 FFN/线性投影算力直降 $16\times$，而二次注意力算力更是暴降 **$256\times$**！

### 5.2 为什么传统 VAE 在 $f64$ 崩塌？DC-AE 的两大破局机制

在 Slide 33 中，SD-VAE 在 $f64$ 下 rFID 飙升至 `28.3`（$f128$ 更是高达 `64.4`）。其底层原因有两个：

1. **优化梯度瓶颈 $\to$ Residual Autoencoding（残差自编码，Slide 34）**：
   传统自编码器在每级下采样仅靠 $3\times 3$ 跨步卷积学习空间-通道变换，当压缩比高达 $64\times$ 时，深层卷积必须从零重建像素块到 32 维紧致通道的复杂映射，极易陷入局部极小值。DC-AE 在每个下采样/上采样块引入**无参数恒等捷径**：
   - **下采样捷径**：先执行 `Space-to-Channel`（例如 $2\times 2$ 空间块重排至 $4\times$ 通道，无信息损失），再按组做 `Channel Averaging` 将通道数对齐目标维度（如 $1024 \to 32$），与 $3\times 3$ 卷积分支相加；
   - **上采样捷径**：先执行 `Channel-to-Space`，再通过 `Channel Duplicating` 补齐通道数（如 $32 \to 1024$），与 $3\times 3$ 卷积分支相加。
   ```text
   Downsample Block (DC-AE):                    Upsample Block (DC-AE):
       Input (2H, 2W, C_in)                         Input (H, W, C_in)
          ├───────────────┐                            ├───────────────┐
          ▼               ▼                            ▼               ▼
      3x3 Conv      Space-to-Channel               3x3 Conv     Channel-to-Space
     (stride=2)      (H, W, 4·C_in)               (upsample)    (2H, 2W, C_in/4)
          │               ▼                            │               ▼
          │        Channel Averaging                   │       Channel Duplicating
          │         (H, W, C_out)                      │        (2H, 2W, C_out)
          └──────► ⊕ ◄────┘                            └──────► ⊕ ◄────┘
                   ▼                                            ▼
            Output (H, W, C_out)                        Output (2H, 2W, C_out)
   ```
   这一设计让卷积分支只需学习**空间重排均值的残差修正量**，瞬间把 $f64$ 的 rFID 从 `28.3` 压到 `0.50`！

2. **跨分辨率泛化塌陷与 GAN 训练震荡 $\to$ Decoupled High-Resolution Adaptation（三阶段解耦训练，Slides 35–38）**：
   - **Phase 1（低分全量重建）**：在 $256\times 256$ 上用纯重建损失低成本训练完整编解码器；
   - **Phase 2（高分潜空间适配）**：直接在 $1024\times 1024$ 评估时，$f64$ 的大感受野特征尺度偏移导致 rFID 从 `0.50` 恶化至 `7.40`。通过仅在 $1024\times 1024$ 上微调潜空间邻接层，rFID 骤降至 **`0.18`**，同时避免高分辨率全量训练的巨额显存；
   - **Phase 3（低分局部 GAN 精炼）**：对抗损失（GAN Loss）用于恢复锐利高频纹理，但若与全网络联合训练，易破坏潜空间分布平滑度（全量联合 FID `0.82`）。DC-AE 冻结编码器及解码器主体，仅解冻解码器顶部输出层执行 `Reconstruction + GAN Loss` 微调，不仅训练稳健，还将 FID 进一步优化至 **`0.69`**。

![Lecture 17 Slide 36：DC-AE 阶段 3 局部精炼（Local Refinement）消融效果。冻结编码器与解码器底层（锁形图标）可严格保护已学得的规整潜空间流形，仅用解码器表层输出头吸收 GAN 判别器梯度来锐化毛发、水面与岩石纹理，以更低算力实现优于全量对抗训练的 FID（0.69 vs. 0.82）。](/assets/images/lec17_s36.png)

3. **DC-AE 1.5 的通道分层先验（Slides 40–41）**：
   压缩率提高后，潜空间通道数变宽（例如 32 或 128 通道），扩散模型在训练初期容易在高频噪声通道上浪费梯度。DC-AE 1.5 通过在训练中对解码器输入施加前缀通道截断掩码（类似 Matryoshka 结构），迫使**前部通道优先承载全局几何与主体结构、后部通道承载高频纹理细节**，使下游扩散模型获得高达 **$6\times$ 的训练收敛加速**。

---

## 6. 扩散骨干计算画像：U-Net vs. DiT vs. Linear DiT（SANA）

理解完潜空间压缩后，我们进入单步骨干网络 $\boldsymbol{\epsilon}_\theta$ 的底层硬件计算画像。过去四年，扩散骨干经历了 **CNN-Attention 混合 U-Net（SD 1.5 / SDXL）$\to$ 纯 Transformer DiT（DiT / SD3 / FLUX）$\to$ 线性注意力 DiT（SANA / SANA-Video）** 的三代演进。

### 6.1 U-Net vs. DiT vs. Linear DiT 硬件计算画像对比

| 维度 | 传统扩散 U-Net（如 SD1.5 / SDXL） | 标准 DiT（如 DiT-XL / SD3 / FLUX） | Linear DiT（SANA, ICLR 2025 Oral） |
| :--- | :--- | :--- | :--- |
| **空间拓扑结构** | 多尺度金字塔（$1\times \to \frac{1}{2} \to \frac{1}{4} \to \frac{1}{8}$ 下采样 + 跳跃连接） | 各向同性等长序列（Patchify 成 $N$ 个 Token，所有层维度一致） | 深度压缩潜空间（DC-AE $f32$）+ 等长序列 Linear Transformer |
| **主导算子类型** | 浅层：$3\times 3$ Conv + GroupNorm + SiLU；深层：Softmax Self/Cross-Attn | 高度规整的 GEMM（QKV/Out 投影、MLP、adaLN-Zero）+ Softmax Attn | 规整 GEMM + **ReLU Linear Attention** + 深度卷积增强 FFN（Mix-FFN） |
| **Tensor Core 利用率** | 中低（浅层 Conv 通道少、GroupNorm/SiLU 访存碎片化严重） | 高（密集大矩阵 GEMM 极易打满 Tensor Core，但受限于高分 $N^2$ Attn） | **极高**（大 GEMM + 消除 $N\times N$ 访存墙，无 Softmax 归约同步） |
| **高分辨率扩展性** | 浅层高分辨率 Conv 激活显存与带宽占比急剧膨胀 | 注意力算力与显存随图像边长 $R$ 按 **$\mathcal{O}(N^2) = \mathcal{O}(R^4)$** 爆炸 | 注意力算力随像素面积按 **$\mathcal{O}(N) = \mathcal{O}(R^2)$** 线性增长 |
| **Roofline 瓶颈定位** | 浅层高分 ResBlock **Memory-Bound**（大量中间激活读写 + Skip Cache） | 中低分 **Compute-Bound**；2K/4K 高分或长视频下 Softmax Attn 转 **Memory/Compute 双重爆炸** | 全分辨率段稳定保持 **Compute-Bound**，A100 上实现 **$106\times$** 端到端加速 |
| **硬件并行友好度** | 跳跃连接跨越编码器/解码器，流水线并行（PP）显存生命周期极长 | 同构 Block 堆叠，天然适配 Tensor/Sequence/Pipeline 并行与 FP8/FP4 量化 | 天然支持长视频恒定状态 KV 递推，H100 60s 视频零 OOM |

### 6.2 SANA ReLU 线性注意力的算术强度与 Crossover 推导

标准 Softmax 注意力（含缩放与归一化）的 FLOPs 与读写字节数为：
- 计算 $S = QK^\top \in \mathbb{R}^{N\times N}$：$2 N^2 d$ FLOPs；
- 计算 $P = \text{Softmax}(S)$：非 GEMM 向量单元执行 `exp`、行求和归约与除法，强依赖 HBM/SRAM 带宽（即便采用 FlashAttention 分块融合，FLOPs 仍是 $\mathcal{O}(N^2 d)$）；
- 计算 $O = PV \in \mathbb{R}^{N\times d}$：$2 N^2 d$ FLOPs；
- 总主计算量：**$4 N^2 d$ FLOPs**。

SANA（Slides 45–47）用 $\phi(x) = \text{ReLU}(x)$ 替代指数核，并利用结合律重排为 $\tilde{Q}(\tilde{K}^\top V)$（带归一化分母 $\tilde{Q}(\tilde{K}^\top \mathbf{1})$）：

$$
\mathbf{M} = \text{ReLU}(K)^\top V \in \mathbb{R}^{d \times d} \quad (2 N d^2 \text{ FLOPs}), \qquad \mathbf{O}_{\text{num}} = \text{ReLU}(Q)\,\mathbf{M} \in \mathbb{R}^{N \times d} \quad (2 N d^2 \text{ FLOPs})
$$

总主计算量降为 **$4 N d^2$ FLOPs**。两者计算量比值为：

$$
\frac{\text{FLOPs}_{\text{Softmax}}}{\text{FLOPs}_{\text{ReLU-Linear}}} = \frac{4 N^2 d}{4 N d^2} = \frac{N}{d}
$$

- **临界点（Crossover）**：当头维度 $d = 32$ 或 $64$ 时，只要 Token 序列长度 $N > d$，ReLU 线性注意力在 FLOPs 上即全面占优。对于 $4096 \times 4096$（4K）图像，即便经过 DC-AE $f32$ 压缩，仍有 $N = (4096/32)^2 = 16{,}384$ 个 Token；若 $d = 32$，单是注意力算子本身的理论算力就缩减了 **$16{,}384 / 32 = 512\times$**！
- **硬件亲和性额外红利**：ReLU 是硬件代价最低的逐元素比较操作（无需昂贵的 SFU `exp2` 指令与 Warp 级 Softmax 归约同步），且循环累加矩阵 $\mathbf{M}_t = \mathbf{M}_{t-1} + \phi(K_t)^\top V_t \in \mathbb{R}^{d \times d}$ 在 **SANA-Video** 中直接化身为**恒定大小 KV Cache（Constant KV Cache，Slide 55）**——无论视频延长到 10 秒还是 60 秒，状态矩阵尺寸恒为 $d \times d$，彻底终结全注意力视频模型的 60 秒 OOM 问题（SANA-WM 结合 **Gated DeltaNet** 引入可控遗忘门更新状态矩阵，在 H100 上取得 $38\times$ 端到端加速与 $2.4\times$ 显存节省，Slide 61–62）。
- **弥补局部建模短板**：线性注意力对局部高频纹理与邻帧微小位移的锐度偏弱，因此 SANA 在 FFN 中嵌入深度卷积（Mix-FFN），SANA-Video 进一步引入**时间卷积（Temporal Convolution，Slide 56）**，以极低 $\mathcal{O}(N)$ 局部卷积成本补齐高频时空表达，取得 **83.71 T2V-VBench / 88.02 I2V-VBench** 与 $16\times$ 提速；而在具身预测系统 **ForeAct（Slide 64）** 中，这套 $f32$ DC-AE + 1.6B Linear DiT + Gemma-2-2B 组合可直接实时预测 $640\times 480$ 未来机械臂观测帧。

---

## 7. 空间稀疏加速：SIGE 局部图像编辑硬件引擎深度剖析

除了从模型架构层面削减全局 FLOPs，在实际交互式图像编辑场景（如用户仅用画笔涂抹修改画面中 $5\% \sim 15\%$ 的区域：换一件衣服、添加一只猫或局部重绘）中，存在巨大的**空间冗余**——未编辑区域的潜特征激活值在原图生成与编辑后生成之间几乎完全一致！

MIT HAN Lab 提出的 **SIGE（Spatially Sparse Inference for Guided Image Editing, [Li et al., NeurIPS 2022]）** 正是针对这一瓶颈，将“理论空间稀疏度”转化为“GPU 真实壁钟加速”的经典系统设计。

### 7.1 为什么朴素稀疏掩码无法在 GPU 上加速？

若仅在原卷积/线性层输出上乘以二值掩码，FLOPs 完全没有减少；而若采用细粒度非结构化像素级跳过，会导致严重的 **Warp 分化（Warp Divergence）**、非合并全局内存访问（Uncoalesced Memory Access）以及无法调用 Tensor Core 的密集矩阵乘指令，实测往往比稠密计算更慢。

### 7.2 SIGE 核心机制：差分激活 + Gather-Dense-Scatter 硬件流水线

对于任意线性或卷积算子 $\mathcal{F}$（满足线性叠加性 $\mathcal{F}(\mathbf{A}_{\text{edited}}) = \mathcal{F}(\mathbf{A}_{\text{orig}}) + \mathcal{F}(\mathbf{A}_{\text{edited}} - \mathbf{A}_{\text{orig}})$），SIGE 在原图前向时预先缓存各层激活 $\mathbf{A}_{\text{orig}}$ 与输出 $\mathbf{O}_{\text{orig}}$。编辑推理时，仅对**差分激活（Difference Activation）** $\Delta \mathbf{A} = \mathbf{A}_{\text{edited}} - \mathbf{A}_{\text{orig}}$ 中的非零空间块执行计算：

```text
原始编辑特征图 A_edited (H × W × C)         预缓存原图特征 A_orig (H × W × C)
             │                                           │
             └──────────────► 差分 ΔA = A_edited - A_orig ◄┘
                                         │
                  [1. Active Block Masking (如 b×b 网格判定)]
                    仅约 5%~15% 的空间 Tile 为活跃块 (Active Blocks)
                                         │
                  [2. Fused Gather Kernel (含 Padding 边界)]
                    将 K 个离散活跃块紧凑打包为稠密小 Batch: (K, C, b+2p, b+2p)
                                         │
                  [3. Standard Dense Conv / GEMM (cuDNN / Tensor Core)]
                    高算术强度满载执行！计算量仅为原图的 K / N_total
                                         │
                  [4. Fused Scatter-Add + Elementwise (GN/SiLU) Kernel]
                    将稀疏增量输出 ΔO 累加回 O_orig 的对应空间坐标，得到 O_edited
```

### 7.3 两大关键硬件工程细节

1. **感受野膨胀与逐层稀疏度衰减（Receptive Field Expansion）**：
   每经过一层 $3\times 3$ 卷积，活跃区域的边缘会向外扩张 1 个像素；若不做剪枝，经过 U-Net 数十层卷积后活跃区域会扩散至全图。SIGE 利用**每层基于差分幅值 $\|\Delta \mathbf{A}\|_{1}$ 的动态重阈值化**，并结合跳过极低分辨率瓶颈层（特征图已缩至 $8\times 8$，Gather/Scatter 启动开销反超计算收益，直接稠密计算更快），将有效加速锁定在占比最大的高分辨率层。
2. **Tile 块尺寸 $b$ 与 Padding 冗余的权衡**：
   对于 $3\times 3$ 卷积（padding $p=1$），打包一个 $b \times b$ 活跃块需要读取 $(b+2)\times(b+2)$ 的输入邻域（Halo 区域），因此存在 $\left(\frac{b+2}{b}\right)^2$ 的重叠计算放大系数：
   - 若 $b$ 过小（如 $b=2$）：重叠放大系数高达 $(4/2)^2 = 4\times$，且矩阵太小无法喂饱 GPU SM；
   - 若 $b$ 过大（如 $b=16$）：编辑边界周围大量本应静默的像素被强制卷入活跃块，导致有效稀疏度急剧下降；
   - **最优工程甜点**：实验表明 $b \in \{4, 6\}$（配合把 `Scatter-Add` 与 `GroupNorm / SiLU / Residual Add` 融合进单个 CUDA Kernel 以消除额外 HBM 读写）能在 MACs 削减（如 $5\times \sim 18\times$）与真实 GPU 延迟加速（在 RTX 3090 / Apple M1 上实测 **$3\times \sim 5\times$** 端到端加速）之间取得最佳平衡。

---

## 8. 长上下文流式视频生成与 Blackwell 基础设施：LongLive 1.0 → 2.0

将视角从单图与短视频拉升至**分钟级、实时可交互的多镜头长视频生成**，系统必须同时解决两大难题：**长程注意力崩塌与漂移**，以及**端到端实时吞吐（$>30\text{ FPS}$）的硬件墙**。Lecture 17 Slides 66–76 展示了 MIT HAN Lab 与 NVIDIA 打造的 **LongLive（ICLR 2026）** 与 **LongLive 2.0** 的完整演进。

### 8.1 LongLive 1.0：三项核心算法破解长视频交互难题

对照 LLM 领域的 StreamingLLM（Lecture 15），LongLive 把 Attention Sink 范式创造性地迁移到时空视频生成，并新增交互感知机制：

1. **Frame-level Attention Sink（帧级注意力汇聚）**：滑动短窗口注意力（Short Window Attention）虽然把显存与算力锁定为常数，但一旦初始帧移出窗口，Softmax 归一化分母失去“锚点”，画面色调、背景与角色身份在数秒内即发生不可逆漂移。将初始帧 Token 永久锁定在注意力矩阵最左侧（Frame Sink），既稳定 Softmax 数值分布，又提供持久的全局视觉身份锚点。
2. **KV Recache for Interaction（面向提示词切换的 KV 重缓存）**：在交互式长视频中，用户会在第 5s、10s、15s 临时下达全新剧情指令（如钢铁侠从行走 $\to$ 遭遇绿光攻击 $\to$ 举掌瞄准 $\to$ 发射红色冲击波）。如果直接沿用旧提示词生成的历史 KV Cache，新帧注意力会被旧语义死死“拉住”，导致指令不生效（Prompt Ignoring）。**KV Recache** 在提示词切换瞬间，将历史视频潜帧与新提示词重新做一次注意力前向交互，刷新生成携带着新语义上下文的 `Recached Tokens`，同时保留连贯的视觉外观与精准的新指令响应。
3. **Streaming Long Tuning（流式长程微调）**：传统视频扩散模型仅在短片段（如 5s）上训练，直接外推至 20s–60s 会产生误差累积。通过端到端流式长序列微调，使模型在训练期就适应自己的滚动生成分布与 KV 窗口结构。

![Lecture 17 Slide 68：LongLive 注意力掩码与 KV Recache 交互机制。纵轴为当前帧 Query、横轴为历史帧 Key；灰色竖条为常驻的 Frame Sink，彩色对角带为局部 Short Window Attention；当 5s/10s/15s 提示词切换时，右侧虚线放大区展示了如何将 Previous Video 与 New Prompt 重新融合为 Recached Tokens，实现平滑且忠于新指令的实时交互切换。](/assets/images/lec17_s68.png)

### 8.2 LongLive 2.0：Blackwell NVFP4 与全栈系统基础设施

有了 LongLive 1.0 的算法底座，**LongLive 2.0** 聚焦于 **From Algorithm to Infrastructure**，在训练与推理两端榨干新一代 Blackwell GPU 硬件极限（Slides 71–76）：

- **训练基础设施 — Balanced Sequence Parallel（均衡序列并行）+ NVFP4**：
  在长视频多卡序列并行（Sequence Parallelism）中，因果掩码与滑动窗口掩码导致不同时间槽（Rank）上的有效计算量严重不均（靠后帧需要attend更多历史或面临跨卡通信热点），造成严重气泡等待。**Balanced SP** 通过对称重排时间块切分，使各 GPU 承担均等的注意力计算与通信载荷；再叠加 **NVFP4（W4A4，4-bit 浮点权重与激活）**，直接将训练单步耗时从 `1372.9 ms` 压缩至 `639.5 ms`（**$2.15\times$ 加速**）。
- **推理基础设施 — 五重系统级融合优化**：
  1. **NVFP4 W4A4 Tensor Core GEMM**：利用 Blackwell 原生 FP4 Tensor Core 吞吐（较 BF16 翻倍以上）；
  2. **NVFP4 KV Cache**：将视频长上下文 KV 显存近半压缩，结合权重 4-bit 化将总显存从 `35.4 GB` 压降至 **`19.4 GB`（$0.53\times$）**，轻松适配单张消费级/工作站级高显存卡；
  3. **Parallel Dequantization（并行反量化）**：在片上寄存器/SRAM 中与矩阵计算流水重叠执行 FP4 缩放因子解包，避免反量化成为额外访存瓶颈；
  4. **Asynchronous Decoding（异步解码）**：将 VAE Decoder 像素解码流水线与 DiT 下一帧潜空间去噪异步并行，彻底隐藏解码器延迟；
  5. **Multi-shot Attention Sink（多镜头注意力汇聚）**：升级帧级 Sink 机制，在镜头切换（Multi-shot Story Generation）时保留跨镜头叙事一致性。

最终，5B 参数量的 **LongLive-2.0-5B** 单帧推理耗时由 `40.3 ms` 骤降至 **`21.9 ms`**（**$1.84\times$ 加速**），达成 **`45.7 FPS`** 的真·实时多镜头流式视频生成（验证：$1000\,\text{ms} / 21.9\,\text{ms} \approx 45.66\,\text{FPS}$），且画质与 BF16 基线肉眼无差。

![Lecture 17 Slide 76：LongLive 2.0 端到端系统收益实测。NVFP4 + Balanced SP + Few-step 组合同时实现了训练 2.15x 加速（1372.9 ms → 639.5 ms）、推理 1.84x 加速（40.3 ms → 21.9 ms，达 45.7 FPS）与显存 0.53x 削减（35.4 GB → 19.4 GB），展示了算法与 Blackwell 底层算子协同设计的威力。](/assets/images/lec17_s76.png)

---

## 9. 工程自测与深度思考题

{% details 思考题 1：DDIM 与 DPM-Solver 少步采样中，为什么 CFG 权重过大时 $\boldsymbol{\epsilon}$-prediction 高阶求解器容易崩溃，而 DPM-Solver++ 如何解决？ %}
**定量与数学分析**：
1. 在高 CFG 强度（例如 $\omega = 7.5$）下，外推噪声为 $\tilde{\boldsymbol{\epsilon}} = (\omega + 1)\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c) - \omega\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, \varnothing)$。它并不对应任何真实的高斯边缘分布得分函数，其在时间步 $t \to 0$（高信噪比、$\sigma_t \to 0$）时动态范围会剧烈放大。
2. 观察 $\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sigma_t \tilde{\boldsymbol{\epsilon}}}{\alpha_t}$：当 $t$ 接近 $T$（$\alpha_t \to 0$）或高阶求解器用多点差分估算 $\frac{\mathrm{d}\tilde{\boldsymbol{\epsilon}}}{\mathrm{d}\lambda}$ 时，高阶导数的微小误差会被大步长系数剧烈放大，导致生成图像像素超出 $[-1, 1]$ 范围，出现严重过饱和色块（Over-saturation / Artifacts）。
3. **DPM-Solver++ 的解法**：
   - 将指数积分的变量由噪声预测 $\tilde{\boldsymbol{\epsilon}}_\theta$ 转换为**数据预测 $\mathbf{x}_\theta(\mathbf{x}_t, t)$**，因为真实图像数据（或潜空间均值）严格有界；
   - 在数据预测空间施加**动态阈值裁剪（Dynamic Thresholding）**，直接扼杀外推过冲；
   - 使用二阶多步法（2M），复用上一步已算好的网络输出估计一阶导数，无需在步内做中点额外评估，在 **10–15 NFE** 下兼具高精度与强鲁棒性。
{% enddetails %}

{% details 思考题 2：计算 4K 图像生成（$4096 \times 4096$）下，SD-VAE($f8$) + 标准 Softmax DiT($p=2$) 与 DC-AE($f32$) + SANA ReLU Linear DiT($p=1$) 单层 Self-Attention 的 FLOPs 对比（设隐藏维 $D = 2048$，单头维 $d = 64$，头数 $H = 32$）。 %}
**完整定量推导**：
1. **方案 A：SD-VAE ($f8$) + Softmax DiT ($p=2$)**
   - 潜特征图空间尺寸：$(4096/8) \times (4096/8) = 512 \times 512$；
   - Patchify ($p=2$) 后序列长度：$N_A = (512/2)^2 = 256^2 = 65{,}536$；
   - 单层多头 Softmax Attention 核心矩阵乘（$QK^\top$ 与 $PV$）FLOPs：
     $$\text{FLOPs}_A = H \times 4 N_A^2 d = 4 N_A^2 D = 4 \times (65{,}536)^2 \times 2048 \approx 3.52 \times 10^{13}\;\text{FLOPs} = 35.2\;\text{TFLOPs}$$
   - （仅单层 Attention 矩阵 $N_A \times N_A$ 在 FP16 下若物化即占 $32 \times 65536^2 \times 2\,\text{B} = 256\,\text{GB}$，必须依赖 FlashAttention，但 35.2 TFLOPs 算力无法被 FlashAttention 消除！）

2. **方案 B：DC-AE ($f32$) + SANA ReLU Linear DiT ($p=1$)**
   - 潜特征图空间尺寸：$(4096/32) \times (4096/32) = 128 \times 128$；
   - 序列长度（$p=1$）：$N_B = 128^2 = 16{,}384$（较方案 A 缩小 $4\times$）；
   - 单层多头 ReLU Linear Attention 核心矩阵乘（$\phi(K)^\top V$ 与 $\phi(Q)M$）FLOPs：
     $$\text{FLOPs}_B = H \times 4 N_B d^2 = 4 N_B D d = 4 \times 16{,}384 \times 2048 \times 64 \approx 8.59 \times 10^{9}\;\text{FLOPs} = 8.59\;\text{GFLOPs}$$

3. **加速比账本**：
   - 仅就单层核心 Attention 算力而言，方案 B 相比方案 A 实现了 **$35{,}200 / 8.59 \approx 4{,}098\times$ 的理论算力削减**（其中 DC-AE 贡献 $4^2 = 16\times$，Linear Attention 贡献 $N_B / d = 16384 / 64 = 256\times$，$16 \times 256 = 4096\times$）；
   - 同时，方案 B 中 QKV/Out 线性投影与 FFN 计算量也因 $N$ 缩小 $4\times$ 而同步直降 $4\times$，使 4K 图像生成真正从“不可行”走向“秒级出图”。
{% enddetails %}

{% details 思考题 3：在 SIGE 空间稀疏图像编辑中，设输入特征图尺寸为 $64 \times 64$，某次编辑导致其中 $10\%$ 的空间区域活跃。若对 $3\times 3$ 卷积（padding=1）分别选择 Tile 块大小 $b=2$ 与 $b=4$，忽略边界不对齐效应，计算两种块大小下因 Halo 邻域重复读取带来的“有效计算膨胀率”及相对稠密卷积的理论 MACs 加速比。 %}
**逐步计算**：
1. **单块计算膨胀系数**：对每个 $b \times b$ 输出活跃块，做 $3\times 3$ 卷积需要 Gather 一个 $(b+2)\times(b+2)$ 的输入 Tile，虽然输出 MACs 与输出像素数 $b^2$ 成正比，但 **Gather 访存量与卷积输入 Tile 面积**按 $(b+2)^2$ 膨胀，且相邻活跃块在独立 `im2col`/批处理卷积中若按独立样本组织，输入 Halo 数据搬运膨胀倍率为：
   $$\rho_{\text{halo}}(b) = \frac{(b+2)^2}{b^2}$$
   - 当 $b = 2$ 时：$\rho_{\text{halo}}(2) = \frac{4^2}{2^2} = 4.0\times$（输入带宽放大 4 倍！且每个样本仅 $2\times 2$ 输出像素，GEMM 的 $M$ 维过小，GPU Tensor Core 利用率暴跌）；
   - 当 $b = 4$ 时：$\rho_{\text{halo}}(4) = \frac{6^2}{4^2} = 2.25\times$（带宽放大几乎减半，且块内 $16$ 个输出像素显著提升 GEMM 维度与共享内存复用率）。
2. **有效稀疏度与理论 MACs 加速比**：
   - 假设编辑区域为连续连通块（面积占 $10\%$，即边长约 $0.316 \times 64 \approx 20.2$ 像素）：
   - 当 $b=2$ 时，覆盖 $20.2 \times 20.2$ 区域需 $\lceil 20.2/2 \rceil^2 = 11^2 = 121$ 个块，总计覆盖 $121 \times 4 = 484$ 像素，占全图 $4096$ 像素的 $11.8\%$，理论 MACs 加速 $\approx 8.5\times$；
   - 当 $b=4$ 时，覆盖同一区域需 $\lceil 20.2/4 \rceil^2 = 6^2 = 36$ 个块，总计覆盖 $36 \times 16 = 576$ 像素，占全图的 $14.1\%$，理论 MACs 加速 $\approx 7.1\times$；
   - **工程结论**：尽管 $b=2$ 的理论 MACs 略低（$8.5\times$ vs. $7.1\times$），但 $b=4$ 将 Halo 访存膨胀从 $4.0\times$ 压至 $2.25\times$，并极大提高 Tensor Core 计算密度，因此在实际 GPU 上 $b=4$ 或 $b=6$ 往往取得远高于 $b=2$ 的真实壁钟加速比。
{% enddetails %}
