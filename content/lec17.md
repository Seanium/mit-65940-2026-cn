本讲为 MIT 6.5940（TinyML and Efficient AI Computing，2026 秋季，韩松教授主讲）第 17 讲《扩散模型（上）》（Diffusion Models Part I），系统讲授扩散生成模型的数学原理、条件引导与潜空间建模，并深入剖析面向高分辨率图像、长视频与世界模型的高效架构设计——包括深度压缩自编码器（DC-AE / DC-AE 1.5）、线性扩散 Transformer（SANA / SANA-Video / SANA-WM / ForeAct）以及实时交互长视频生成系统（LongLive / LongLive 2.0）。（原讲义共 77 页，封面示例图由 SANA 生成。）

## 1. 背景与课程规划（Slides 1–7）

### 1.1 深度生成学习：判别模型与生成模型

在深度学习任务版图中，模型可分为两大范式：

| 模型范式 | 代表算法与模型 | 典型下游任务 |
| :--- | :--- | :--- |
| **判别模型（Discriminative Model）** | 逻辑回归（Logistic Regression）、支持向量机（SVM）等 | 文本分类（Text Classification）、目标检测（Object Detection） |
| **生成模型（Generative Model）** | 生成对抗网络（GANs）、变分自编码器（VAEs）、扩散模型（Diffusion Models） | 图像生成（Image Generation）、图像修复（Inpainting）等 |

生成模型家族（Generative Model Family）涵盖自回归模型、流模型（Normalizing Flows）、VAE、GAN 与扩散模型等分支，已成为多模态内容创作的核心引擎。例如在视频内容生成领域，代表性工作包括 **Imagen Video** 与 **OpenAI Sora**。讲义展示的 Sora 生成示例提示词如下：

> **Prompt:** *"A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage. She wears a black leather jacket, a long red dress, and black boots, and carries a black purse. She wears sunglasses and red lipstick. She walks confidently and casually. The street is damp and reflective, creating a mirror effect of the colorful lights. Many pedestrians walk about."*

### 1.2 扩散模型两讲课程路线图

MIT 6.5940 将高效扩散模型拆分为两讲（本讲 Part I 聚焦基础原理与高效架构；下一讲 Part II 聚焦推理优化），完整脉络如下（配图由 SANA 根据提示词 *"a cyberpunk cat with a neon sign that says 'MIT'"* 生成，体验地址 `https://sana-gen.mit.edu/`）：

1. **扩散模型基础（Diffusion Models）**
   - 扩散建模基础（Basics of diffusion modeling）
   - 去噪扩散概率模型（Denoising diffusion models, DDPM）
   - 条件扩散模型（Conditional diffusion models）
   - 潜在扩散模型（Latent diffusion models, LDM）
2. **高效架构设计（Efficient Architecture）**
   - 深度压缩自编码器（Deep compression autoencoder, DC-AE / DC-AE 1.5）
   - 混合线性注意力（Hybrid linear attention：SANA、SANA-Video、SANA-WM、ForeAct）
   - 长上下文流式生成（Long context：LongLive / LongLive 2.0）
3. **推理优化（Inference Optimization，下讲预告）**
   - 量化（Quantization）
   - 稀疏化（Sparsity）
   - 蒸馏（Distillation）

---

## 2. 去噪扩散概率模型（DDPM）（Slides 8–17）

去噪扩散概率模型（Denoising Diffusion Probabilistic Models, DDPM；[Ho et al., NeurIPS 2020]，理论源头可追溯至非平衡热力学无监督学习 [Sohl-Dickstein et al., ICML 2015]）由两个互逆过程构成：

1. **前向扩散过程（Forward Diffusion Process，固定不可学习）**：向输入数据 $\mathbf{x}_0$ 逐步添加微量高斯噪声，逐渐“破坏”数据结构，使其最终退化为标准高斯分布噪声 $\mathbf{x}_T$。
2. **反向去噪过程（Reverse Denoising Process，可学习的生成过程）**：从平稳先验分布采样的纯噪声编码出发，通过神经网络逐步去噪，从而“创造”出符合真实数据分布的样本 $\mathbf{x}_0$。

### 2.1 前向过程（Forward Process）与扩散核（Diffusion Kernel）

在前向马尔可夫链 $\mathbf{x}_0 \to \mathbf{x}_1 \to \mathbf{x}_2 \to \dots \to \mathbf{x}_T$ 中，每一步加噪定义为高斯转移核：

$$
q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) := \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1},\; \beta_t \mathbf{I}\right)
$$

其中 $\beta_t \in (0, 1)$ 是预先定义好的方差调度（Variance Schedule），随时间步 $t$ 递增以控制扩散速度；均值缩放因子为 $\sqrt{1-\beta_t}$，协方差矩阵为 $\beta_t \mathbf{I}$。

**关键问题**：训练时若要获得任意时刻 $t$ 的带噪样本 $\mathbf{x}_t$，是否必须从 $\mathbf{x}_0$ 递归采样 $t$ 步？能否直接写出 $q(\mathbf{x}_t \mid \mathbf{x}_0)$ 的闭式表达？

令 $\alpha_t = 1 - \beta_t$，并定义累积乘积 $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i$。利用重参数化技巧及独立高斯分布的可加性 $\mathcal{N}(\mathbf{0}, \sigma_1^2 \mathbf{I}) + \mathcal{N}(\mathbf{0}, \sigma_2^2 \mathbf{I}) = \mathcal{N}(\mathbf{0}, (\sigma_1^2 + \sigma_2^2)\mathbf{I})$，可逐层展开：

$$
\begin{aligned}
\mathbf{x}_t &= \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1} + \sqrt{\beta_t}\,\boldsymbol{\epsilon}_{t-1} \qquad (\boldsymbol{\epsilon}_{t-1} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})) \\
&= \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_{t-1} \\
&= \sqrt{\alpha_t \alpha_{t-1}}\,\mathbf{x}_{t-2} + \sqrt{\alpha_t - \alpha_t \alpha_{t-1}}\,\boldsymbol{\epsilon}_{t-2} + \sqrt{1 - \alpha_t}\,\boldsymbol{\epsilon}_{t-1} \qquad (\boldsymbol{\epsilon}_{t-2} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})) \\
&= \sqrt{\alpha_t \alpha_{t-1}}\,\mathbf{x}_{t-2} + \sqrt{1 - \alpha_t \alpha_{t-1}}\,\bar{\boldsymbol{\epsilon}}_{t-2} \\
&= \cdots \\
&= \sqrt{\alpha_t \alpha_{t-1} \cdots \alpha_1}\,\mathbf{x}_0 + \sqrt{1 - \alpha_t \alpha_{t-1} \cdots \alpha_1}\,\boldsymbol{\epsilon} \\
&= \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
\end{aligned}
$$

由此得到**扩散核（Diffusion Kernel）**，支持直接从时刻 $0$ 一步采样到任意时刻 $t$：

$$
q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\; (1 - \bar{\alpha}_t)\mathbf{I}\right)
$$

实际采样公式为 $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$，其中 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$。调度参数 $\beta_t$ 的设计需保证当 $t = T$ 时 $\bar{\alpha}_T \to 0$，从而有 $q(\mathbf{x}_T \mid \mathbf{x}_0) \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$。

### 2.2 反向过程（Reverse Process）

当每一步的噪声方差 $\beta_t$ 足够小时，真实反向转移分布 $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ 也近似服从高斯分布。因此，我们用参数化的神经网络去噪分布来拟合反向过程：

$$
p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I}), \qquad p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}\!\left(\mathbf{x}_{t-1};\; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t),\; \sigma_t^2 \mathbf{I}\right)
$$

其中方差通常可取固定调度（例如 $\sigma_t^2 = \beta_t$），随时间步 $t$ 线性上升，而均值 $\boldsymbol{\mu}_\theta(\mathbf{x}_t, t)$ 由神经网络学习。

### 2.3 DDPM 训练算法

DDPM 不直接回归均值，而是训练一个噪声预测网络 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$，根据带噪图像 $\mathbf{x}_t$ 与时间步 $t$ 预测前向过程中加入的高斯噪声 $\boldsymbol{\epsilon}$。训练损失为均方误差（MSE Loss）：

$$
\mathcal{L} = \mathbb{E}_{t \sim \mathcal{U}(1, T),\; \mathbf{x}_0 \sim q(\mathbf{x}_0),\; \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \left[ \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon},\; t\right) \right\|^2 \right]
$$

**算法 1：DDPM 训练（Training）**

```text
repeat
    x_0 ~ q(x_0)
    t ~ Uniform({1, ..., T})
    epsilon ~ N(0, I)
    x_t <- sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
    Take gradient descent step on grad_theta || epsilon - epsilon_theta(x_t, t) ||^2
until converged
```

数据流执行过程：将干净图像 $\mathbf{x}_0$ 乘以 $\sqrt{\bar{\alpha}_t}$，将标准高斯噪声 $\boldsymbol{\epsilon}$ 乘以 $\sqrt{1-\bar{\alpha}_t}$，两者相加得到 $\mathbf{x}_t$；将 $(\mathbf{x}_t, t)$ 送入网络 $\boldsymbol{\epsilon}_\theta$ 输出预测噪声 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$，再与真实噪声 $\boldsymbol{\epsilon}$ 计算 MSE 损失并反向传播。

### 2.4 DDPM 采样算法

在推理采样阶段，反向高斯转移的均值可由噪声预测网络表示为：

$$
\boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right)
$$

**算法 2：DDPM 采样（Sampling）**

```text
x_T ~ N(0, I)
for all t from T to 1 do
    epsilon ~ N(0, I)     (Note: epsilon = 0 at t = 1)
    mu <- (1 / sqrt(alpha_t)) * (x_t - ((1 - alpha_t) / sqrt(1 - alpha_bar_t)) * epsilon_theta(x_t, t))
    x_{t-1} <- mu + sigma_t * epsilon
end for
return x_0
```

![Lecture 17 Slide 17：DDPM 采样算法流程图与调度曲线。上方三幅曲线展示了 t 从 0 到 1000 时 alpha_t（1.000 线性降至 0.980）、累积乘积 alpha_bar_t（1.0 呈 S 型衰减至 0.0）与方差 sigma_t^2（0.000 线性增至 0.020）的变化规律；下方数据流展示了单步反向去噪如何通过模型 epsilon_theta 预测噪声、经缩放相减得到均值 mu，再叠加随机扰动 sigma_t * epsilon 生成 x_{t-1}。](/assets/images/lec17_s17.png)

---

## 3. 条件图像生成与引导机制（Slides 18–25）

### 3.1 无条件模型与条件模型

无条件扩散模型学习 $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \sigma_t^2 \mathbf{I})$，网络输入仅为 $(\mathbf{x}_t, t)$；条件扩散模型则额外引入条件信号 $c$（如类别标签、文本提示、空间掩码等），建模：

$$
p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t, c) = \mathcal{N}\!\left(\mathbf{x}_{t-1};\; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t, c),\; \sigma_t^2 \mathbf{I}\right)
$$

对应噪声预测网络变为 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c)$。直接将 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c)$ 代入 DDPM 采样循环即为**朴素条件采样（Naive Conditional Sampling）**。

### 3.2 分类器引导（Classifier Guidance）

为了以生成多样性换取更高的图像保真度与条件一致性（Trade Diversity for Quality），[Dhariwal & Nichol, NeurIPS 2021]（*Diffusion Models Beat GANs on Image Synthesis*）提出**分类器引导（Classifier Guidance）**。针对类别条件生成 $p_\theta(\mathbf{x}_t \mid c)$，额外在带噪图像上训练一个时间相关的分类器 $p_\phi(c \mid \mathbf{x}_t)$，并定义经引导强度 $\omega$ 加权后的目标分布：

$$
\tilde{p}_\theta(\mathbf{x}_t \mid c) \propto p_\theta(\mathbf{x}_t \mid c)\, p_\phi(c \mid \mathbf{x}_t)^\omega
$$

在对数概率空间中，上式转化为：

$$
\log \tilde{p}_\theta(\mathbf{x}_t \mid c) = \log p_\theta(\mathbf{x}_t \mid c) + \omega \log p_\phi(c \mid \mathbf{x}_t) + C
$$

采样每一步均在均值更新项中注入分类器对数似然关于 $\mathbf{x}_t$ 的梯度，鼓励生成样本被分类器判别为目标类别 $c$：

**算法 3：分类器引导采样（Classifier-Guided Sampling）**

```text
Given: Classifier p_phi(c | x_t)
Input: class label c, guidance strength omega
x_T ~ N(0, I)
for all t from T to 1 do
    epsilon ~ N(0, I)
    mu <- (1 / sqrt(alpha_t)) * (x_t - ((1 - alpha_t) / sqrt(1 - alpha_bar_t)) * epsilon_theta(x_t, t, c))
          + omega * sigma_t * grad_{x_t} log p_phi(c | x_t)
    x_{t-1} <- mu + sigma_t * epsilon
end for
return x_0
```

**实验结果与局限性**：
- **实验对比**：增大引导权重 $\omega$ 通常会带来更优的生成质量，但降低样本多样性。例如讲义展示的结果中，$\omega = 1$ 时 $\text{FID} = 33.0$，而提升至 $\omega = 10$ 时 $\text{FID}$ 显著改善至 $12.0$。
- **两大局限**：
  1. 仅适用于离散类别条件（class condition），难以直接泛化到自由文本或像素级空间条件；
  2. 必须额外在带噪数据分布上训练一个独立的分类器网络 $p_\phi(c \mid \mathbf{x}_t)$。

### 3.3 无分类器引导（Classifier-Free Guidance, CFG）

为摆脱额外分类器并支持任意形态的条件输入，[Ho & Salimans, 2021]（*Classifier-Free Diffusion Guidance*）提出 **CFG**。利用贝叶斯定理（Bayes' Rule），隐式分类器后验可由条件模型与无条件模型之比表示：

$$
p_\theta(c \mid \mathbf{x}_t) \propto \frac{p_\theta(\mathbf{x}_t \mid c)}{p_\theta(\mathbf{x}_t)}
$$

将其代入分类器引导定义的目标分布：

$$
\tilde{p}_\theta(\mathbf{x}_t \mid c) \propto p_\theta(\mathbf{x}_t \mid c) \left[\frac{p_\theta(\mathbf{x}_t \mid c)}{p_\theta(\mathbf{x}_t)}\right]^\omega = \frac{p_\theta(\mathbf{x}_t \mid c)^{\omega + 1}}{p_\theta(\mathbf{x}_t)^\omega}
$$

在对数空间中取梯度，可得：

$$
\log \tilde{p}_\theta(\mathbf{x}_t \mid c) = (\omega + 1)\log p_\theta(\mathbf{x}_t \mid c) - \omega \log p_\theta(\mathbf{x}_t) + C
$$

因此在噪声预测空间中，只需将条件前向输出与无条件前向输出按线性外推组合即可：

$$
\tilde{\boldsymbol{\epsilon}} = (\omega + 1)\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c) - \omega\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)
$$

**算法 4：无分类器引导采样（Classifier-Free Guidance Sampling）**

```text
Input: condition c, guidance strength omega
x_T ~ N(0, I)
for all t from T to 1 do
    epsilon ~ N(0, I)
    epsilon_tilde <- (omega + 1) * epsilon_theta(x_t, t, c) - omega * epsilon_theta(x_t, t)
    mu <- (1 / sqrt(alpha_t)) * (x_t - ((1 - alpha_t) / sqrt(1 - alpha_bar_t)) * epsilon_tilde)
    x_{t-1} <- mu + sigma_t * epsilon
end for
return x_0
```

- **计算代价警示**：由于每一步去噪都必须同时执行一次条件前向 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t, c)$ 与一次无条件前向 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ 并融合结果，CFG 会直接使推理 **FLOPs 翻倍（double the FLOPs）**。
- **效果与优势**：对比无引导（No Guidance）与 $\omega = 4$ 的生成结果，增大 $\omega$ 同样显著提升画面锐度与语义契合度（以多样性为代价）。CFG 的核心优势在于：（1）可泛化到文本、布局、深度图等**任意条件形式**；（2）**无需训练额外网络**（训练时随机丢弃条件 $c$ 即可让同一网络同时学会条件与无条件预测）。

---

## 4. 潜在扩散模型（Latent Diffusion Models, LDM）（Slides 26–29）

直接在高分辨率像素空间执行扩散计算量极大。[Rombach et al., CVPR 2022]（*High-Resolution Image Synthesis with Latent Diffusion Models*）提出将**预训练变分自编码器（VAE）**与**扩散模型**结合：

1. 先用预训练 VAE 的编码器 $E$ 将高分辨率图像 $\mathbf{x}_0$ 压缩为空间分辨率降至 $\frac{1}{8} \sim \frac{1}{4}$ 的紧凑潜变量 $\mathbf{z}$（VAE 通过重建损失预训练，解码器 $D$ 可将 $\mathbf{z}$ 还原为 $\mathbf{x}_0'$）；
2. 将扩散模型施加在低维潜空间上，大幅降低去噪难度并显著加速高分辨率合成。

**算法 5：潜空间训练（Latent Space Training）**

```text
Given: Pre-trained encoder E
repeat
    x_0 ~ q(x_0)
    z_0 <- E(x_0)
    t ~ Uniform({1, ..., T})
    epsilon ~ N(0, I)
    z_t <- sqrt(alpha_bar_t) * z_0 + sqrt(1 - alpha_bar_t) * epsilon
    Take gradient descent step on grad_theta || epsilon - epsilon_theta(z_t, t) ||^2
until converged
```

**算法 6：潜空间采样（Latent Space Sampling）**

```text
Given: Pre-trained decoder D
z_T ~ N(0, I)
for all t from T to 1 do
    epsilon ~ N(0, I)
    mu <- (1 / sqrt(alpha_t)) * (z_t - ((1 - alpha_t) / sqrt(1 - alpha_bar_t)) * epsilon_theta(z_t, t))
    z_{t-1} <- mu + sigma_t * epsilon
end for
x_0 <- D(z_0)
return x_0
```

![Lecture 17 Slide 29：潜在扩散模型（LDM）采样流程与算法。左侧给出潜空间 T 步迭代去噪并最终调用预训练解码器 D(z_0) 的伪代码；右侧流程图清晰展示所有 T 步耗时的扩散前向均在压缩后的潜空间执行，仅在最后一步通过红色框标出的 Decoder 一次性解码回像素空间图像 x_0。](/assets/images/lec17_s29.png)

---

## 5. 高效架构 I：深度压缩自编码器（DC-AE 与 DC-AE 1.5）（Slides 30–41）

在进入高效架构章节后，讲义首先介绍 MIT HAN Lab 发表于 ICLR 2025 的 **DC-AE**（*Deep Compression Autoencoder for Efficient High-Resolution Diffusion Models*, [Chen et al., ArXiv 2024 / ICLR 2025]）。

### 5.1 从 $8\times$ 到 $64\times$ 空间压缩的瓶颈

传统 Stable Diffusion VAE（SD-VAE）采用 $f8$（$8\times$ 空间下采样），将 $H \times W$ 图像映射到 $(H/8) \times (W/8)$。对于 2K/4K 高分辨率图像，潜空间 Token 数量依然庞大。DC-AE 将空间压缩比推升至 $f32$、$f64$ 乃至 $f128$（在 $f64$ 下图像被压缩至 $W/64 \times H/64$）。

然而，直接增大传统自编码器的下采样倍率会触发严重的重建质量崩溃——**高空间压缩比的自编码器极难优化**：

| 空间压缩倍率 | SD-VAE 重建 rFID（越低越好 $\downarrow$） | DC-AE 重建 rFID（越低越好 $\downarrow$） |
| :---: | :---: | :---: |
| **$f8$** | `0.90` | —（见消融表：`0.49`） |
| **$f32$** | `2.04` | `0.69` |
| **$f64$** | `28.3` | `0.81` |
| **$f128$** | `64.4` | `0.96` |

SD-VAE 在 $f64$ 和 $f128$ 时 rFID 分别飙升至 `28.3` 与 `64.4`，几乎丧失可用性；而 DC-AE 在 $f32 / f64 / f128$ 全档位均将 rFID 压制在 `1.0` 以下，实现**高压缩比且无损画质**。

### 5.2 核心创新一：残差自编码（Residual Autoencoding）

为了解决高压缩比下的优化难题，DC-AE 重新设计了编码器与解码器的上下采样模块（Slide 34）：

- **传统 SD-VAE 架构**：编码器末端依次经过 Group Norm $\to$ SiLU $\to$ $3\times 3$ Conv $\to$ $1\times 1$ Conv 输出潜变量 $(H, W, 32)$；解码器起始再经 $1\times 1$ Conv $\to$ $3\times 3$ Conv 还原。所有空间-通道映射完全依赖可学习卷积从头拟合。
- **DC-AE 残差自编码架构**：
  - **下采样块（Downsample Block）**：在常规 $3\times 3$ 卷积旁路并行增加一条无参数的 **Space-to-Channel（空间转通道）+ Channel Averaging（通道平均）** 残差捷径，将 $(H, W, 1024)$ 直接恒等聚合到 $(H, W, 32)$，使卷积分支只需学习残差。
  - **上采样块（Upsample Block）**：在常规 $3\times 3$ 卷积旁路并行增加 **Channel-to-Space（通道转空间）+ Channel Duplicating（通道复制）** 残差捷径，将 $(H, W, 32)$ 直接映射回 $(H, W, 1024)$。

**残差自编码消融实验（rFID $\downarrow$）**：

| 空间压缩倍率 | 无残差自编码（Without Residual Autoencoding） | 加入残差自编码（With Residual Autoencoding） |
| :---: | :---: | :---: |
| **$f8$** | `0.90` | `0.49` |
| **$f32$** | `2.04` | `0.51` |
| **$f64$** | `28.3` | `0.50` |

引入残差自编码后，$f64$ 的 rFID 直接从 `28.3` 断崖式下降至 `0.50`，与 $f8$ 几乎持平。

### 5.3 核心创新二：解耦高分辨率自适应（Decoupled High-Resolution Adaptation）

第二个挑战是高压缩比自编码器在跨分辨率泛化与对抗损失（GAN Loss）联合训练时的不稳定性。DC-AE 将训练解耦为三个阶段（Slides 35–38）：

1. **阶段 1：低分辨率全量训练（Phase 1: Low-Resolution Full Training）**——在低分辨率图像上仅使用重建损失（Reconstruction Loss）训练完整编码器与解码器。
2. **阶段 2：高分辨率潜空间自适应（Phase 2: High-Resolution Latent Adaptation）**——在高分辨率图像上仅用重建损失进行轻量潜空间适配，消除直接迁移到高分辨率时的泛化塌陷。
3. **阶段 3：低分辨率局部精炼（Phase 3: Low-Resolution Local Refinement）**——**将 GAN Loss 从全模型训练中解耦出来**，冻结编码器与解码器主体，仅在低分辨率图像上利用 `Reconstruction Loss + GAN Loss` 精炼解码器顶部局部输出层。

**阶段 2 高分辨率自适应消融（rFID $\downarrow$，Slide 37）**：

| 评估配置 | $f8$ | $f32$ | $f64$ |
| :--- | :---: | :---: | :---: |
| 无解耦 HR 自适应（$256\times 256$ 测试） | `0.49` | `0.51` | `0.50` |
| 无解耦 HR 自适应（直接 $1024\times 1024$ 测试） | `0.24` | `0.19` | `7.40`（严重退化） |
| **启用解耦 HR 自适应（$1024\times 1024$ 测试）** | **`0.20`** | **`0.17`** | **`0.18`** |

**阶段 3 GAN 局部精炼消融（FID $\downarrow$，Slide 36）**：
- 无 GAN 损失（Without GAN Loss）：`FID = 3.82`（高频纹理略显平滑）；
- 全模型联合 GAN 损失训练（Full Training with GAN Loss）：`FID = 0.82`；
- **解耦局部精炼（Local Refinement）**：`FID = 0.69`（不仅训练更稳、成本更低，重建画质反超全量对抗训练）。

![Lecture 17 Slide 36：DC-AE 解耦高分辨率自适应中的局部精炼（Local Refinement）对比。左侧四组场景对比了无 GAN 损失（FID 3.82）、全量联合 GAN 损失训练（FID 0.82）与局部精炼（FID 0.69）的视觉纹理清晰度；右侧架构图标明在低分辨率局部精炼阶段，编码器与解码器主体均处于锁定冻结状态（锁形图标），仅解冻解码器最顶部的青色输出层以 Reconstruction Loss + GAN Loss 进行微调。](/assets/images/lec17_s36.png)

依托 DC-AE，潜扩散模型在类别条件图像生成等任务上获得了显著的训练与推理加速（Slide 39）。

### 5.4 DC-AE 1.5：结构化潜空间通道（Slides 40–41）

针对高压缩潜空间导致扩散模型前期收敛变慢的问题，**DC-AE 1.5** 进一步为潜空间引入**按通道分层结构（Channel-wise Structure）**：
- **前部潜通道（Front Latent Channels）**负责编码全局物体结构（Object Structure）；
- **后部潜通道（Latter Latent Channels）**负责编码高频图像细节（Image Details）。

这一结构化先验使扩散模型训练获得了更优的缩放曲线（Scaling Curve）与整体效率，**相比原始 DC-AE 实现高达 $6\times$ 的扩散模型训练收敛加速**。

---

## 6. 高效架构 II：SANA、SANA-Video、SANA-WM 与 ForeAct（Slides 42–64）

### 6.1 SANA：线性扩散 Transformer（ICLR 2025 Oral）

**SANA**（*Efficient High-Resolution Image Synthesis with Linear Diffusion Transformer*, [Xie et al., ArXiv 2024 / ICLR 2025 Oral]）结合深度压缩自编码器与线性注意力 DiT，在 A100 GPU 上实现了高达 **$106\times$ 的高分辨率图像生成加速**（Slide 50）。其核心设计包含三大组件：

#### （1）ReLU 线性注意力（ReLU Linear Attention，Slides 45–47）

标准 Softmax 注意力的相似度函数为非线性指数核：

$$
\text{Sim}(Q, K) = \exp\!\left(\frac{Q K^\top}{\sqrt{d}}\right)
$$

由于 $\exp(\cdot)$ 不可线性拆解，必须显式计算 $Q K^\top \in \mathbb{R}^{n \times n}$ 矩阵，时间与显存复杂度均为 $\mathcal{O}(n^2)$（精确算力为 $\mathcal{O}(n^2 d)$）。

SANA 将非线性相似度替换为线性可分解核函数：

$$
\text{Sim}(Q, K) = \text{ReLU}(Q)\,\text{ReLU}(K)^\top
$$

若仍按 $(\text{ReLU}(Q)\text{ReLU}(K)^\top) V$ 顺序相乘，复杂度仍是 $\mathcal{O}(n^2)$；但利用**矩阵乘法结合律 $(ab)c = a(bc)$**，改变乘法顺序，先计算 $\text{ReLU}(K)^\top V \in \mathbb{R}^{d \times d}$，再左乘 $\text{ReLU}(Q) \in \mathbb{R}^{n \times d}$：

$$
\text{ReLU}(Q)\Big(\text{ReLU}(K)^\top V\Big)
$$

即可完全规避 $n \times n$ 中间矩阵，将复杂度从 $\mathcal{O}(n^2 d)$ 降至 **$\mathcal{O}(n d^2)$**（关于序列长度 $n$ 严格线性 $\mathcal{O}(n)$），在 2K/4K 高分辨率图像与长视频场景下带来数量级加速。

#### （2）小尺寸 LLM 文本编码器与复杂人类指令（Slide 48）

SANA 采用仅解码器结构的小尺寸大语言模型（Small LLM，如 Gemma-2-2B）替代传统 CLIP/T5 作为文本编码器，并结合上下文学习示例（In-Context-Learning Examples）系统提示模板，大幅增强对复杂人类指令的理解与遵循能力。

#### （3）多 VLM 重标注与 CLIPScore 加权采样（VLM Recaption，Slide 49）

为解决原始图文数据集描述过短或有偏的问题，SANA 设计了多视觉语言模型重标注流程：
1. 使用多个不同规模/架构的 VLM 对同一图像生成多条细粒度描述；
2. 计算每组图像-文本对的 CLIPScore；
3. 训练期间以 CLIPScore 作为采样权重动态选择描述，使不同 VLM 的描述优势互补。

讲义给出完整实例对比：
- **Caption_original（CLIPScore: `25.67`）**：*"top view the written 'HAPPY VALENTINE' on a tart chocolate cake, black wood background"*
- **Caption_VILA-13B（CLIPScore: `26.33`）**：准确描述了桌面、红心、红色糖霜写就的 *"Happy Valentine's"* 字样、木桌质地、心形彩屑及背景中虚化的红玫瑰花束。
- **Caption_VILA-3B（CLIPScore: `25.46`）**：捕捉到了巧克力甘纳许光泽、巧克力碎屑、蛋糕略微偏离中心的构图及暗色背景对比，但在文本识别处误判为 *"The image does not contain any discernible text"*。

通过按 CLIPScore 加权混采，模型既能学习 VILA-13B 的精准文字与语义，也能吸收不同 VLM 的构图与材质描写。

### 6.2 SANA-Video：高效视频生成（Slides 53–59）

将 SANA 的线性注意力思想扩展至视频生成，**SANA-Video** 提出三大核心贡献：

1. **线性注意力（Linear Attention）**：将时空注意力复杂度从 $\mathcal{O}(N^2 \times d)$ 降至 $\mathcal{O}(N \times d^2)$；
2. **恒定显存 KV Cache（Constant KV Cache）**：利用线性注意力的循环状态表示，实现固定显存占用的分块流式生成（seamless chunk-by-chunk generation）；
3. **加入时间卷积（Adding Temporal Convolution）**：弥补线性注意力在局部细粒度时空关联上的短板，增强局部信息提取能力。

**综合性能（Slide 57）**：与当前 SOTA 视频扩散模型相比，SANA-Video 在保持极具竞争力生成质量的同时实现 **$16\times$ 加速**，评测指标达到 **83.71 T2V-VBench** 与 **88.02 I2V-VBench**。

**应用场景展示（Slides 58–59）**：
- **文生视频（Text-to-Video）**：包括“身着灰色定制西装与棕色毡帽的男子在日出石质屋顶露台与鸵鸟并肩漫步”以及“长着弯曲大角的棕色公牛在晴空尘土飞扬的旷野低角度慢动作飞奔”等 8K 电影级质感示例；
- **物理 AI 仿真（Physical AI Simulation, T2V）**：包括第一人称视角下“双机械臂在卧室床铺上精细折叠浅灰色短裤（逼真织物物理特性）”以及“双机械臂在明亮超市货架精准拣选零食装入纸箱”的具身操作视频生成。

### 6.3 SANA-WM：可控世界模型（Slides 60–63）

**SANA-WM（Controllable World Model）** 将高效视频扩散推进至交互式世界探索：
- **架构设计（Slide 61）**：采用 **Hybrid Linear Attention（混合线性注意力）与 Gated DeltaNet** 的可控世界模型流水线；
- **长视频效率分析（Slide 62）**：在 H100 GPU 上针对 60 秒长视频生成，实现高达 **$38\times$ 端到端加速**、蒸馏后 **$27\times$ DiT 加速**与 **$2.4\times$ 显存降低**；循环线性变体随视频时长增长显存与延迟保持紧凑平稳，而全 Softmax 注意力模型在 60 秒处直接发生 **OOM（显存溢出）**；
- **世界探索示例（Slide 63）**：支持左下角屏幕 WASD 键与虚拟摇杆实时交互控制，展示 4K 开放世界游戏渲染风格的第三人称银色跑车穿梭海滨小镇，以及第一人称日出雪岭群峰漫游。

### 6.4 ForeAct：基于 SANA 的具身未来预测（Slide 64）

**ForeAct** 利用 SANA 根据**当前观测（Current Observation）+ 子任务指令（Subtask Instruction）**直接生成高分辨率（$640 \times 480$）的**未来预测观测（Predicted Observation）**，以捕捉机器人微细操作动作：
- **深度压缩自编码器**：采用 $32\times$ 压缩的 DC-AE；
- **线性 DiT 骨干**：$1.6\text{B}$ 参数量，采用 $\mathcal{O}(n)$ 线性注意力与增强型 FFN 模块；
- **文本编码器**：采用 Gemma-2-2B 作为小语言模型编码子任务指令；
- **条件融合方式**：将噪声 Token 与条件 Token 直接拼接（Concat）作为线性 DiT 输入。

---

## 7. 高效架构 III：长上下文流式视频生成 LongLive 与 LongLive 2.0（Slides 65–76）

### 7.1 LongLive：实时交互长视频生成（ICLR 2026，Slides 66–70）

**LongLive**（*Real-time Interactive Long Video Generation*, ICLR 2026）面向实时、可交互的长时视频流式生成，其核心建立在三项算法思想之上：

1. **帧级注意力汇聚（Frame-level Attention Sink）**：将视频起始帧作为固定的 Frame Sink 长期保留在注意力窗口左侧，同时对后续帧仅应用局部短窗口注意力（Short Window Attention），在保持恒定计算量的同时维持长达数十秒的画面稳定性与主体一致性。
2. **面向交互的 KV 重缓存（KV Recache for Interaction）**：当用户在视频流生成途中（如 0s、5s、10s、15s）切换文本提示词时，系统将历史视频特征与新提示词通过注意力重新交互计算，刷新得到 Recached Tokens，从而在不破坏前后视觉连贯性的前提下精准响应新指令。
3. **流式长程微调（Streaming Long Tuning）**：针对长视频自回归推理的曝光偏差与质量漂移问题进行长时流式微调。

讲义以钢铁侠 20 秒四段交互式提示词切换为例展示了上述机制：
- **Prompt 1 (0s–5s)**：*"Iron Man walks toward through a war-torn, crumbling city at dusk."*
- **Prompt 2 (5s–10s)**：*"The enemy fires emerald-green energy beams at him."*
- **Prompt 3 (10s–15s)**：*"Iron Man fights back: right arm aimed, palm squared."*
- **Prompt 4 (15s–20s)**：*"Tight, pulsed red repulsor blasts shoot from his palm."*

![Lecture 17 Slide 68：LongLive 实时交互长视频生成的三大核心算法示意图。中央矩阵展示了 0s 至 20s 生成过程中纵轴 Query 与横轴 Key 的注意力掩码模式——最左侧一列为跨全程常驻的 Frame Sink（帧级注意力汇聚），对角线为固定宽度的 Short Window Attention（短窗口注意力）；在 5s、10s、15s 处提示词切换（Prompt 1 至 Prompt 4）时，右侧放大的虚线框展示了 KV Re-cache 机制如何将新提示词（New Prompt）与历史视频片段（Previous Video）做注意力交互以刷新缓存 Token，确保跨提示词切换的指令遵循能力。](/assets/images/lec17_s68.png)

### 7.2 LongLive 2.0：从算法到基础设施（Slides 71–76）

**LongLive 2.0** 将 LongLive 1.0 的算法创新全面推进至底层软硬件协同基础设施（From Algorithm to Infrastructure），包含四大核心贡献：

1. **NVFP4（W4A4）**：在训练与推理全链路落地 4-bit 浮点权重与激活量化；
2. **Balanced SP（均衡序列并行）**：针对长视频多卡训练构建负载均衡的序列并行架构（Training Infrastructure: Balanced Sequence Parallel with NVFP4）；
3. **Clean Pipeline（精简流水线）**：系统化清理并精炼训练与部署配方；
4. **Multi-shot Ability（多镜头叙事能力）**：结合 Multi-shot Attention Sink 支持跨镜头故事连续生成。

在**推理基础设施（Slide 73）**层面，LongLive 2.0 集成了五项关键系统优化：**NVFP4 W4A4 计算 + NVFP4 KV Cache + 并行反量化（Parallel Dequantization）+ 异步解码（Asynchronous Decoding）+ 多镜头注意力汇聚（Multi-shot Attention Sink）**。

**Blackwell GPU 端到端实测收益（LongLive-2.0-5B，Slides 74–76）**：

| 评测维度 | BF16 基线（Baseline） | LongLive 2.0 NVFP4 | 提升倍数 / 备注 |
| :--- | :---: | :---: | :--- |
| **训练延迟（Training）** | `1372.9 ms` | `639.5 ms`（NVFP4 SP） | **$2.15\times$ 训练加速** |
| **推理延迟（Inference）** | `40.3 ms` | `21.9 ms`（NVFP4 Few-step） | **$1.84\times$ 推理加速，端到端 `45.7 FPS` 实时生成** |
| **显存占用（Memory）** | `35.4 GB` | `19.4 GB` | **$0.53\times$ 显存占用（近半削减）** |
| **视觉质量（Multi-shot）** | 基准画质 | 同等画质 | 同提示词并排对比视觉质量无损 |

![Lecture 17 Slide 76：LongLive 2.0 多镜头故事生成画质与 NVFP4 系统加速对比。左侧展示了实时流式多镜头生成的夜景街灯场景画面；右侧柱状图定量对比了 BF16 Baseline 与 NVFP4 方案：训练单步耗时由 1372.9 ms 降至 639.5 ms（2.15x 加速），推理耗时由 40.3 ms 降至 21.9 ms（1.84x 加速），显存占用由 35.4 GB 降至 19.4 GB（0.53x 显存），且保持同等视觉生成质量。](/assets/images/lec17_s76.png)

---

## 8. 本讲总结与下讲预告（Slide 77）

本讲系统完成了高效扩散模型上半部分的知识构建：
- **扩散模型基础**：掌握了 DDPM 前向扩散核与反向去噪机制、Classifier Guidance 与 Classifier-Free Guidance 及其计算代价，以及 LDM 潜空间扩散范式；
- **高效架构演进**：深入剖析了突破 $f64/f128$ 瓶颈的深度压缩自编码器（DC-AE / DC-AE 1.5）、将注意力复杂度从 $\mathcal{O}(N^2 d)$ 压至 $\mathcal{O}(N d^2)$ 的 SANA 线性扩散 Transformer 及其在视频（SANA-Video）、世界模型（SANA-WM）与具身智能（ForeAct）上的延伸，以及借助 Frame Sink、KV Recache 与 Blackwell NVFP4 基础设施实现 45.7 FPS 实时多镜头生成的 LongLive / LongLive 2.0。

在下一讲（**Lecture 18: Diffusion Models Part II**）中，课程将聚焦**推理阶段优化（Inference Optimization）**，深入讲解扩散模型的**量化（Quantization）、稀疏化（Sparsity）与蒸馏（Distillation）**技术。
