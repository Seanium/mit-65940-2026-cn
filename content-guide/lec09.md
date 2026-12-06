在 MIT 6.5940 模块 I 的高效模型全栈路线图中，前六讲分别从**去除冗余连接（剪枝 L03–L04）**、**压缩数值精度（量化 L05–L06）**与**自动化拓扑设计（NAS L07–L08）**三条路线压低模型的计算与存储成本。然而，当我们真正把网络压缩到 **MobileNetV2-Tiny（23.5M MACs）** 或面向 **256 KB SRAM 微控制器（MCU）** 的极致体量时，会出现一个棘手的训练瓶颈：**模型结构已经足够小，但它在大规模数据集上严重欠拟合（Underfitting），常规训练与正则化反而越训越差**。

本精学指南围绕第 9 讲的两大工程核心展开深度剖析：（1）**知识蒸馏（Knowledge Distillation）与网络增强（NetAug）**——从 $T^2$ 梯度缩放的严格微积分证明、各类中间层特征/注意力/关系蒸馏的统一数学框架，一直延伸至检测、分割、GAN 与 LLM（Minitron）的大规模系统实践；（2）**紧凑高效网络基本构建模块（MobileNetV1/V2、ShuffleNet、SqueezeNet）**——逐层推导其 MACs、参数量、访存代价（Memory Access Cost）与峰值激活内存（Peak Activation SRAM），为下一讲 **MCUNet（L10）** 的微控制器内存调度打下坚实基础。

<div class="callout" markdown="1">
**本讲在全栈系统中的核心定位**

- **解决什么瓶颈**：大模型（如 ResNet50 4.1G MACs、NVIDIA B300 75 TFLOPS / 288 GB）受限于**过拟合与推理成本**；微小端侧模型（MFLOPs 算力 / 256 KB SRAM）受限于**容量不足导致的欠拟合**与**中间激活峰值内存墙**。
- **两类零推理开销（Zero Inference Overhead）的训练赋能工具**：
  1. **知识蒸馏（KD）**：在训练期引入教师网络的软目标、中间表征、注意力或关系结构作为监督，推理期仅部署学生网络；
  2. **网络增强（NetAug）**：反 Dropout 之道而行之，在训练期将微小模型嵌入动态放大的超网中获取辅助梯度，推理期完全丢弃增强通道。
</div>

---

## 一、知识蒸馏核心数学：温度缩放 KL 梯度与 $T^2$ 补偿严格证明

原版讲义（Slides 6–10）用猫/狗二分类直觉展示了温度参数 $T$ 平滑概率分布的现象，但在真实代码实现中，若不理解温度对反向传播梯度的二阶缩放效应，直接调大 $T$ 会导致蒸馏信号几乎完全消失。下面给出完整的微积分推导。

### 1.1 温度缩放 Softmax 与 KL 蒸馏损失

设类别总数为 $C$，对于单个输入样本，学生网络输出的未归一化 logits 为 $\mathbf{z} = (z_1, \dots, z_C)$，固定教师网络输出的 logits 为 $\mathbf{v} = (v_1, \dots, v_C)$。定义温度为 $T > 0$ 的软概率分布：

$$p_s^{(T)}(i) = \frac{\exp(z_i / T)}{\sum_{j=1}^C \exp(z_j / T)}, \qquad p_t^{(T)}(i) = \frac{\exp(v_i / T)}{\sum_{j=1}^C \exp(v_j / T)}$$

教师分布 $p_t^{(T)}$ 与学生分布 $p_s^{(T)}$ 之间的前向 KL 散度（Forward KL Divergence）定义为：

$$\mathcal{L}_{\mathrm{KL}}^{(T)} = D_{\mathrm{KL}}\!\left(p_t^{(T)} \,\|\, p_s^{(T)}\right) = \sum_{i=1}^C p_t^{(T)}(i) \log p_t^{(T)}(i) - \sum_{i=1}^C p_t^{(T)}(i) \log p_s^{(T)}(i)$$

由于教师网络参数固定，第一项 $-H(p_t^{(T)})$ 对学生参数 $\mathbf{z}$ 的梯度恒为 $0$，因此最小化 KL 散度等价于最小化软交叉熵 $\mathcal{L}_{\mathrm{soft}}^{(T)} = -\sum_{i=1}^C p_t^{(T)}(i) \log p_s^{(T)}(i)$。

### 1.2 逐行求导：$\frac{\partial \mathcal{L}_{\mathrm{KL}}^{(T)}}{\partial z_k}$ 与高温度极限下的 $1/T^2$ 衰减

将 $\log p_s^{(T)}(i) = \frac{z_i}{T} - \log\!\left(\sum_{j=1}^C \exp(z_j / T)\right)$ 代入软交叉熵损失：

$$\mathcal{L}_{\mathrm{soft}}^{(T)} = -\sum_{i=1}^C p_t^{(T)}(i)\frac{z_i}{T} + \underbrace{\left(\sum_{i=1}^C p_t^{(T)}(i)\right)}_{= 1} \log\!\left(\sum_{j=1}^C \exp(z_j / T)\right)$$

对任意第 $k$ 个学生 logit $z_k$ 求偏导：

$$\frac{\partial \mathcal{L}_{\mathrm{KL}}^{(T)}}{\partial z_k} = -\frac{1}{T} p_t^{(T)}(k) + \frac{\frac{1}{T}\exp(z_k / T)}{\sum_{j=1}^C \exp(z_j / T)} = \frac{1}{T}\!\left(p_s^{(T)}(k) - p_t^{(T)}(k)\right)$$

这是任何温度 $T > 0$ 下的**精确梯度公式**。接下来考察**高温极限**（$T \gg \max_i |z_i|, |v_i|$）：对指数函数做一阶泰勒展开 $\exp(x) = 1 + x + \mathcal{O}(x^2)$：

$$p_s^{(T)}(k) = \frac{1 + \frac{z_k}{T} + \mathcal{O}(T^{-2})}{\sum_{j=1}^C \left(1 + \frac{z_j}{T} + \mathcal{O}(T^{-2})\right)} = \frac{1 + \frac{z_k}{T}}{C + \frac{1}{T}\sum_{j=1}^C z_j} + \mathcal{O}(T^{-2})$$

假设教师与学生的 logits 均经过零均值中心化（即 $\sum_{j=1}^C z_j = \sum_{j=1}^C v_j = 0$，由于 Softmax 具有平移不变性 $p(\mathbf{z} + c) = p(\mathbf{z})$，该假设不失一般性），则：

$$p_s^{(T)}(k) \approx \frac{1}{C} + \frac{z_k}{CT}, \qquad p_t^{(T)}(k) \approx \frac{1}{C} + \frac{v_k}{CT}$$

将其代回精确梯度公式：

$$\frac{\partial \mathcal{L}_{\mathrm{KL}}^{(T)}}{\partial z_k} \approx \frac{1}{T}\!\left[\left(\frac{1}{C} + \frac{z_k}{CT}\right) - \left(\frac{1}{C} + \frac{v_k}{CT}\right)\right] = \frac{1}{C T^2}(z_k - v_k)$$

<div class="callout" markdown="1">
**推导揭示的两条核心工程规律**

1. **高温 KL 蒸馏等价于 Logit MSE 回归**：$\frac{\partial}{\partial z_k}\!\left(\frac{1}{2C}\|\mathbf{z}-\mathbf{v}\|_2^2\right) = \frac{1}{C}(z_k - v_k)$。这直接统一了讲义 Slide 13 中 Hinton（软交叉熵/KL）与 Ba & Caruana（Logit $L_2$ 匹配）两种看似不同的方法——**Logit $L_2$ 匹配正是温度 $T \to \infty$ 时的特例**；而中等温度（如 $T \in [2, 6]$）会自然抑制极负 logits 的噪声，只保留有意义的语义暗知识。
2. **为何总损失必须乘以 $T^2$**：真实标签硬交叉熵的梯度量级为 $\frac{\partial \mathcal{L}_{\mathrm{CE}}}{\partial z_k} = p_s^{(1)}(k) - y_k = \mathcal{O}(1)$，而未缩放的软目标梯度随温度按 $\mathcal{O}(1/T^2)$ 衰减！若设定 $T=10$ 却忘记乘以 $T^2$，软目标梯度会凭空缩小 **$100\times$**，被硬标签梯度彻底淹没。因此标准联合损失写作：
   $$\mathcal{L}_{\mathrm{total}} = (1 - \alpha)\,\mathcal{L}_{\mathrm{CE}}\!\left(p_s^{(1)}, y\right) + \alpha T^2\,D_{\mathrm{KL}}\!\left(p_t^{(T)} \,\|\, p_s^{(T)}\right)$$
   使得调节超参数 $T$ 时，硬监督与软监督的梯度量级始终保持解耦与平衡。
</div>

### 1.3 PyTorch 工程实现与经典 Bug 排查

```python
import torch
import torch.nn.functional as F

def kd_loss(student_logits: torch.Tensor,
            teacher_logits: torch.Tensor,
            targets: torch.Tensor,
            T: float = 4.0,
            alpha: float = 0.7) -> torch.Tensor:
    """
    标准温度缩放知识蒸馏损失。
    工程陷阱检查：
      1) F.kl_div 第一参数必须是 log_softmax(student)，第二参数是 softmax(teacher)；
      2) 必须使用 reduction='batchmean'（默认 'mean' 会额外除以类别数 C，在 ImageNet 上缩小 1000x！）；
      3) 必须乘以 (T * T) 补偿 1/T^2 梯度衰减；
      4) teacher_logits 必须 detach() 或包裹在 torch.no_grad() 中避免保存教师计算图浪费显存。
    """
    ce_loss = F.cross_entropy(student_logits, targets)
    log_p_s = F.log_softmax(student_logits / T, dim=-1)
    p_t = F.softmax(teacher_logits.detach() / T, dim=-1)
    kl_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (T * T)
    return (1.0 - alpha) * ce_loss + alpha * kl_loss
```

{% details 自测题 1：基于讲义 Slides 7–9 数值，定量验证 $T=1$ 与 $T=10$ 的梯度衰减与 $T^2$ 补偿 %}
**题目**：沿用讲义 Slides 7–9 的二分类数值示例：教师 logits 为 $\mathbf{v} = (5, 1)$（Cat=5, Dog=1），学生 logits 为 $\mathbf{z} = (3, 2)$（Cat=3, Dog=2）。假设真实标签为 Cat（$y=(1,0)$）。
1. 分别计算 $T=1$ 与 $T=10$ 下，未乘 $T^2$ 时 $\mathcal{L}_{\mathrm{KL}}^{(T)}$ 对学生 Cat logit $z_1$ 的精确梯度 $\frac{\partial \mathcal{L}_{\mathrm{KL}}^{(T)}}{\partial z_1}$；
2. 乘以 $T^2$ 后比较梯度幅值，并与零均值中心化后的高温泰勒近似值 $\frac{1}{C}(z_1' - v_1')$ 对比。

**完整解答**：

1. **计算精确梯度 $\frac{\partial \mathcal{L}_{\mathrm{KL}}^{(T)}}{\partial z_1} = \frac{1}{T}\big(p_s^{(T)}(1) - p_t^{(T)}(1)\big)$**：
   - 当 **$T=1$** 时：
     $$p_t^{(1)}(1) = \frac{e^5}{e^5 + e^1} = \frac{1}{1 + e^{-4}} \approx 0.9820, \qquad p_s^{(1)}(1) = \frac{e^3}{e^3 + e^2} = \frac{1}{1 + e^{-1}} \approx 0.7311$$
     $$\frac{\partial \mathcal{L}_{\mathrm{KL}}^{(1)}}{\partial z_1} = \frac{1}{1}(0.7311 - 0.9820) = -0.2509$$
   - 当 **$T=10$** 时：
     $$p_t^{(10)}(1) = \frac{e^{0.5}}{e^{0.5} + e^{0.1}} = \frac{1}{1 + e^{-0.4}} \approx 0.5987, \qquad p_s^{(10)}(1) = \frac{e^{0.3}}{e^{0.3} + e^{0.2}} = \frac{1}{1 + e^{-0.1}} \approx 0.5250$$
     未补偿前的梯度为：
     $$\frac{\partial \mathcal{L}_{\mathrm{KL}}^{(10)}}{\partial z_1} = \frac{1}{10}(0.5250 - 0.5987) = -0.00737$$
     可见温度升至 $10$ 后，未补偿梯度骤降为原来的约 **$2.9\%$**（几乎被硬标签梯度 $0.7311 - 1 = -0.2689$ 彻底淹没）。

2. **乘以 $T^2 = 100$ 补偿并与高温近似对比**：
   - 补偿后的精确梯度为：
     $$T^2 \frac{\partial \mathcal{L}_{\mathrm{KL}}^{(10)}}{\partial z_1} = 100 \times (-0.00737) = -0.737$$
   - 将教师与学生 logits 做零均值中心化：$\mathbf{v}' = (2, -2)$，$\mathbf{z}' = (0.5, -0.5)$，$C = 2$。高温极限下 $T^2$ 补偿后的理论渐近值为：
     $$\frac{1}{C}(z_1' - v_1') = \frac{1}{2}(0.5 - 2.0) = -0.750$$
   - $-0.737$ 与理论极限 $-0.750$ 误差不足 $1.8\%$！这精确验证了高温极限下 $T^2 D_{\mathrm{KL}}$ 梯度收敛于恒定尺度的 logit 差值，不再随 $T$ 增大而消失。
{% enddetails %}

---

## 二、中间层特征、注意力、激活边界与关系蒸馏的数学统一

仅对齐最终输出层的 $C$ 维 logits 往往不足以指导极深或极窄的小网络（特别是当教师与学生存在显著结构差异时）。讲义第 2 部分系统展开了 6 类蒸馏信号，本节补全每类方法在论文中的核心公式、张量维度约束与工程取舍。

### 2.1 FitNets（中间表征与权重提示）与 NST（MMD 分布对齐）

1. **FitNets [Romero et al., ICLR 2015]（Slide 16）**：
   设教师第 $h$ 层（Hint Layer）输出特征图 $u_h(x; W_{\mathrm{Hint}}) \in \mathbb{R}^{C_T \times H \times W}$，更窄更深的学生第 $g$ 层（Guided Layer）输出特征图 $v_g(x; W_{\mathrm{Guided}}) \in \mathbb{R}^{C_S \times H \times W}$（通常 $C_S < C_T$）。FitNets 引入一个 $1\times 1$ 卷积/线性回归器 $r(\cdot; W_r)$ 将 $C_S$ 升维至 $C_T$，最小化提示损失：
   $$\mathcal{L}_{\mathrm{Hint}}(W_{\mathrm{Guided}}, W_r) = \frac{1}{2}\left\| u_h(x; W_{\mathrm{Hint}}) - r\!\left(v_g(x; W_{\mathrm{Guided}});\, W_r\right) \right\|_2^2$$
   **工程要点**：FitNets 采用**两阶段训练**——阶段一仅用 $\mathcal{L}_{\mathrm{Hint}}$ 预训练学生前 $g$ 层权重至 $W_{\mathrm{Guided}}^*$，阶段二再端到端以标准 Logit KD 微调整个学生网络，避免强约束中间层在后期损害最终分类泛化。

2. **Neuron Selectivity Transfer（NST）[Huang & Wang, 2017]（Slide 18）**：
   直接逐像素做 $L_2$ 匹配（如 FitNets）要求学生通道与教师通道呈显式线性一一对应。NST 改用**最大均值差异（MMD）**将每个通道展平并 $L_2$ 归一化后的空间特征图 $\tilde{f}_{T,i}, \tilde{f}_{S,j} \in \mathbb{R}^{HW}$ 视为分布采样点，通过核函数 $k(\cdot,\cdot)$（如多项式核 $k(\mathbf{a},\mathbf{b}) = (\mathbf{a}^\top \mathbf{b} + c)^d$ 或高斯 RBF 核）对齐两个集合的统计分布：
   $$\mathcal{L}_{\mathrm{MMD}}^2(F_T, F_S) = \frac{1}{C_T^2}\sum_{i=1}^{C_T}\sum_{i'=1}^{C_T} k(\tilde{f}_{T,i}, \tilde{f}_{T,i'}) + \frac{1}{C_S^2}\sum_{j=1}^{C_S}\sum_{j'=1}^{C_S} k(\tilde{f}_{S,j}, \tilde{f}_{S,j'}) - \frac{2}{C_T C_S}\sum_{i=1}^{C_T}\sum_{j=1}^{C_S} k(\tilde{f}_{T,i}, \tilde{f}_{S,j})$$
   **结构优势**：MMD 仅计算通道空间响应之间的核内积，**完全不需要引入额外的 $1\times 1$ 适配器，也不要求 $C_T = C_S$**。

### 2.2 Attention Transfer（梯度注意力与通道归约注意力图）

在 *Paying More Attention to Attention* [Zagoruyko & Komodakis, ICLR 2017]（Slides 20–22）中，作者定义了两类空间注意力映射 $\mathcal{F}: \mathbb{R}^{C \times H \times W} \to \mathbb{R}^{H \times W}$：

- **基于梯度的注意力（Slide 20）**：直接计算损失关于特征图的敏感度 $J = \frac{\partial \mathcal{L}}{\partial A}$，敏感度越高的空间坐标 $(i,j)$ 对决策越关键；
- **基于激活的跨通道归约注意力（Slide 21 底部四种算子）**：对三维特征张量 $A \in \mathbb{R}^{C \times H \times W}$ 沿通道维归约为二维空间热力图：
  $$F_{\mathrm{sum}}(A) = \sum_{c=1}^{C} |A_c|, \qquad F_{\mathrm{sum}}^{p}(A) = \sum_{c=1}^{C} |A_c|^{p}\ (p=2,4), \qquad F_{\max}^{p}(A) = \max_{c \in \{1,\dots,C\}} |A_c|^{p}$$
  提高幂次 $p$（从 $1 \to 2 \to 4$）会更加突出高激活区域，抑制背景噪声。将教师与学生各对应阶段 $j \in \mathcal{I}$ 的空间注意力图展平为向量 $Q_T^j, Q_S^j \in \mathbb{R}^{HW}$ 并做 $L_2$ 归一化后匹配：
  $$\mathcal{L}_{\mathrm{AT}} = \sum_{j \in \mathcal{I}} \left\| \frac{Q_S^j}{\|Q_S^j\|_2} - \frac{Q_T^j}{\|Q_T^j\|_2} \right\|_p$$

![Lecture 9 Slide 21：ImageNet 上不同性能模型（NIN 62%、ResNet34 73%、ResNet101 77%）采用 F_sum、F_sum^2、F_sum^4、F_max^2 跨通道归约得到的空间注意力图对比](/assets/images/lec09_s21.png)

> **工程直觉**：因为 $F_{\mathrm{sum}}^p$ 已经把通道维 $C$ 聚合掉，只保留空间维 $(H, W)$，所以 Attention Transfer 天然兼容任意不同的通道宽度 $C_T \neq C_S$，且计算开销极低（相比梯度注意力只需一次前向即可获得激活注意力，无需二阶反向传播）。

### 2.3 Activation Boundaries（ReLU 稀疏激活模式的可微替代损失）

讲义 Slide 24 展示了 [Heo et al., AAAI 2019] 的激活边界蒸馏：目标是指示函数 $\rho(x) = \mathbb{1}[x > 0]$ 在师生网络中一致。但一个关键工程问题是：**阶跃指示函数 $\mathbb{1}[x > 0]$ 的导数几乎处处为 $0$，无法直接用于梯度下降！**

为此，论文在 **ReLU 之前的预激活值（Pre-activation）** $S_i, T_i$ 上构造了一个带裕度 $\mu > 0$ 的**可微铰链平方替代损失（Differentiable Margin Loss）**：

$$\mathcal{L}_{\mathrm{AB}}(I) = \sum_{i} \Big\| \rho(T_i)\odot \max(0,\, \mu - r(S_i)) + \big(1 - \rho(T_i)\big)\odot \max(0,\, r(S_i) + \mu) \Big\|_2^2$$

当教师神经元激活（$T_i > 0 \Rightarrow \rho(T_i)=1$）时，要求映射后的学生预激活 $r(S_i) \ge \mu > 0$；当教师神经元抑制（$T_i \le 0 \Rightarrow \rho(T_i)=0$）时，要求 $r(S_i) \le -\mu < 0$。这样既无需精确拟合具体数值，又把教师隐藏神经元切割出的高维超平面分类边界精准迁移给了学生。

### 2.4 关系蒸馏：层间 FSP 与样本间 RKD

1. **层间关系 FSP [Yim et al., CVPR 2017]（Slide 26）**：
   对于同一残差阶段入口特征 $F^{\mathrm{in}} \in \mathbb{R}^{C_{\mathrm{in}} \times H \times W}$ 与出口特征 $F^{\mathrm{out}} \in \mathbb{R}^{C_{\mathrm{out}} \times H \times W}$，定义流解过程（Flow of Solution Procedure）矩阵 $G \in \mathbb{R}^{C_{\mathrm{in}} \times C_{\mathrm{out}}}$：
   $$G_{i,j}(x) = \frac{1}{H \cdot W}\sum_{h=1}^{H}\sum_{w=1}^{W} F^{\mathrm{in}}_{i,h,w}(x)\,F^{\mathrm{out}}_{j,h,w}(x)$$
   FSP 刻画的是“输入特征如何经由若干卷积层变换为输出特征”的通道相关性流，因此允许师生在**深度（层数）**上差异巨大，但严格要求对应阶段的通道数 $(C_{\mathrm{in}}, C_{\mathrm{out}})$ 一致。

2. **样本间关系 RKD [Park et al., CVPR 2019]（Slides 27–28）**：
   对一个 mini-batch 内的 $n$ 个样本特征 $\{t_1,\dots,t_n\} \subset \mathbb{R}^{d_T}$ 与 $\{s_1,\dots,s_n\} \subset \mathbb{R}^{d_S}$，RKD 提取两类几何不变量并用 Smooth-$L_1$（Huber）损失对齐：
   - **二阶距离势能（Distance-wise）**：$\psi_D(t_i, t_j) = \frac{1}{\mu}\|t_i - t_j\|_2$（其中 $\mu$ 为批内平均成对距离，消除尺度差异；共 $\frac{n(n-1)}{2}$ 对，对应 Slide 28 公式）；
   - **三阶角度势能（Angle-wise）**：$\psi_A(t_i, t_j, t_k) = \cos\angle t_i t_j t_k = \left\langle \frac{t_i - t_j}{\|t_i - t_j\|_2},\,\frac{t_k - t_j}{\|t_k - t_j\|_2} \right\rangle$。
   由于只对齐样本在表征空间中的相对距离比与夹角，**学生嵌入维度 $d_S$ 与教师维度 $d_T$ 可以完全不同**，极具泛用性。

### 2.5 六大蒸馏匹配维度对比总览

| 匹配类别 | 代表论文 | 核心数学形式 | 是否要求 $C_T = C_S$ | 是否需辅助投影层 $W_r$ | 额外显存/计算开销 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **输出 Logits** | Hinton 2014 / Ba 2014 | $T^2 D_{\mathrm{KL}}(p_t^{(T)} \| p_s^{(T)})$ 或 $\|z-v\|_2^2$ | 否（仅需类别数 $C$ 同） | 否 | 极低 |
| **中间层权重/提示** | FitNets (ICLR 2015) | $\|u_h - r(v_g; W_r)\|_2^2$ | 否 | 是（$1\times 1$ Conv / FC） | 中 |
| **中间特征分布** | NST (2017) | 通道空间响应间的 $\mathrm{MMD}^2(F_T, F_S)$ | 否 | 否 | 中（$O(C^2 HW)$ 核矩阵） |
| **注意力图/梯度** | AT (ICLR 2017) | 归一化空间图 $F_{\mathrm{sum}}^p(A)$ 或 $\partial \mathcal{L}/\partial A$ | 否（通道已归约） | 否（仅需 $(H,W)$ 对齐） | 低（激活）/ 高（梯度） |
| **稀疏激活边界** | AB (AAAI 2019) | 预激活可微 Margin 损失对齐 $\mathbb{1}[x>0]$ | 否 | 是（需投影匹配通道） | 中 |
| **层间 / 样本间关系** | FSP (2017) / RKD (2019) | FSP 矩阵 $G \in \mathbb{R}^{C_{\mathrm{in}}\times C_{\mathrm{out}}}$；批内距离/角度 $\psi$ | FSP 是 / RKD 否 | 否 | 中（RKD $O(B^2 d)$） |

---

## 三、蒸馏训练范式演进与跨任务系统工程

### 3.1 四大蒸馏拓扑架构对比（Offline / Self / Online / Combined）

当没有现成预训练大模型、或师生容量差距过大导致“教师太强反而学生学不动（Capacity Gap）”时，工业界转向自蒸馏与在线蒸馏（Slides 30–39）：

```text
[1] 传统离线蒸馏 (Offline KD)         [2] 自蒸馏 (Born-Again NNs, BAN)
  大教师 T (冻结) ──► 软标签           T(Gen0) ──► S1(Gen1) ──► S2(Gen2) ──► ... ──► Sk
                      │                 架构全同: T = S1 = S2 = ... = Sk
  小模型 S (训练) ◄───┴── KL + CE       精度递增: Acc(T) < Acc(S1) < ... < Acc(Sk)

[3] 在线互学习 (Deep Mutual Learning)  [4] 在线自蒸馏 (Be Your Own Teacher)
  Net Θ1 (从零训练) ◄═══ KL(p1||p2)     Input ─►[Stage1]─►[Stage2]─►[Stage3]─►[Stage4]─►Head4 (Teacher)
         │                  ║                      │         │         │                  │
         ▼                  ▼                      ▼         ▼         ▼                  │
    CE(Θ1, y)          KL(p2||p1)                Head1     Head2     Head3  ◄── 软标签+特征蒸馏
  Net Θ2 (从零训练) ════════╝            推理可选任意 Early-Exit 分支（如 3/4 即可超越 Baseline）
```

- **为何同构自蒸馏（BAN / DML）反而能涨点？** 即使两个模型架构完全相同，由于随机初始化与 SGD 采样轨迹不同，教师在非目标类别上形成的类间软概率仍然充当了**样本自适应标签平滑（Instance-Specific Label Smoothing）**——相比对所有样本一视同仁的均匀 Label Smoothing，教师的软概率精准指出了哪些样本困难、哪些类别外观相近，从而在损失曲面上引导学生收敛至更平坦（Flatter）、泛化更好的极小值。

### 3.2 跨任务蒸馏：视觉密集预测、GAN 与 LLM/VLM

1. **目标检测（Slides 41–48）**：
   - **前背景失衡与教师上界回归 [Chen et al., NeurIPS 2017]**：若直接强制学生回归框逼近教师，当教师自身预测偏离真值 $y^*$ 时会误导学生。教师上界回归损失（Teacher Bounded Loss）写作：
     $$\mathcal{L}_{\mathrm{reg\text{-}bound}}(b_s, b_t, y^*) = \begin{cases} \|b_s - y^*\|_2^2, & \text{若 } \|b_s - y^*\|_2^2 + m > \|b_t - y^*\|_2^2 \\ 0, & \text{否则（学生已显著优于教师，停止惩罚）} \end{cases}$$
   - **定位蒸馏（LD）[Zheng et al., CVPR 2022]**：用 $n$ 个离散 bin（如讲义中的 $6$ 个 bin）将连续边界坐标 $e \in [e_{\min}, e_{\max}]$ 表达为概率分布 $p = \mathrm{Softmax}(\mathbf{z}_e / T)$，最终坐标由期望 $\hat{e} = \sum_{k=1}^n p_k \cdot \mathrm{bin}_k$ 还原。这样一条被遮挡模糊的物体边界会产生双峰/宽分布，KL 散度便能完整传递定位不确定性。

2. **GAN Compression（Slides 51–54）**：

![Lecture 9 Slide 51：GAN Compression 框架——超网学生生成器、中间特征 L2 蒸馏、重建损失与 cGAN 对抗损失联合优化及子网搜索流程](/assets/images/lec09_s51.png)

   **系统性能深度解读（MACs 压缩 $11.8\times$ 为何只换来 $2.5\times$ 实测加速？）**：
   Slide 54 给出一组极为真实的硬件实测数据（NVIDIA Jetson Nano GPU，Horse2zebra）：CycleGAN 的 MACs 从 `56.8G` 压缩到 `4.81G`（**$11.8\times$ 理论计算量缩减**），但实测帧率仅从 `1.6 FPS` 提升至 `3.9 FPS`（**$2.5\times$ 实际端到端加速**）。原因直指 MIT 6.5940 第 2 讲的 Roofline 原理：
   - 通道数被大幅裁剪后，卷积核权重与计算量按 $C^2$ 缩小，但高分辨率输入/输出特征图访存（读写带宽）仅按 $C$ 缩小，导致大量细瘦卷积层从 **Compute-bound 滑落至 Memory-bandwidth-bound**；
   - 此外，GPU Kernel 启动开销、InstanceNorm/ReLU 等逐元素算子以及图像前后处理（CPU-GPU PCIe 拷贝）均无法随卷积 MACs 线性缩减。

3. **LLM / VLM 剪枝与多点蒸馏：Minitron（Slides 57–58）**：

![Lecture 9 Slide 58：Minitron 迭代剪枝与多点知识蒸馏工作流——重要性估计、排序裁剪及 Logits/中间层特征联合蒸馏](/assets/images/lec09_s58.png)

   在现代大模型（如 NVIDIA Minitron 4B/8B、Meta Llama 3.2 1B/3B）生产流水线中，**“先对大模型做结构化宽/深裁剪，再用原大模型做知识蒸馏恢复”** 的训练成本比从零预训练小模型节省超过 $10\times$–$40\times$ 的 Token 预算。Minitron 的关键工程洞见包括：
   - **联合宽度与深度裁剪**：在 Embedding 维、Attention Head、MLP 隐藏通道和 Transformer 层深度四个轴上基于激活幅值估计重要性，迭代“排名 → 裁剪 → 蒸馏恢复”；
   - **Forward KL vs Reverse KL（LLM 蒸馏的关键抉择）**：
     - **Forward KL** $D_{\mathrm{KL}}(p_t \| p_s)$ 具有 **Mode-Covering（覆盖所有模式）** 特性——只要教师给出非零概率的词，学生就必须分配概率，适合通用预训练恢复（Minitron 默认使用）；
     - **Reverse KL** $D_{\mathrm{KL}}(p_s \| p_t)$ 具有 **Mode-Seeking（聚焦主模式）** 特性——防止小容量学生为了强行覆盖教师全部长尾分布而生成胡言乱语的幻觉词，在生成式指令微调（如 MiniLLM）中尤为有效。

---

## 四、网络增强（NetAug）：破解微小模型欠拟合的逆向思维

### 4.1 过拟合区 vs 欠拟合区：为何 Dropout 与数据增强会“杀死”小模型？

![Lecture 9 Slide 66：传统防过拟合正则化对比——数据增强、标准 Dropout、SpatialDropout 与 DropBlock](/assets/images/lec09_s66.png)

![Lecture 9 Slide 70：网络增强（NetAug）直觉与 ImageNet Top-1 准确率对比——ResNet50（4.1G MACs）与 MobileNetV2-Tiny（23.5M MACs）的截然相反曲线](/assets/images/lec09_s70.png)

从统计学习的偏差-方差分解（Bias-Variance Tradeoff）来看，总泛化误差由 $\mathrm{Bias}^2 + \mathrm{Variance} + \sigma^2$ 决定：

| 容量区间 | 典型模型 | 主导误差源 | Mixup / DropBlock / Dropout 的作用 | NetAug 的作用 |
| :--- | :--- | :--- | :--- | :--- |
| **高容量过拟合区** | ResNet50（4.1G MACs） | 高方差（Variance） | 随机削减网络子结构或扰动数据，压低方差 $\Rightarrow$ **验证精度提升 $+0.8\% \sim +1.5\%$** | 增大训练期有效容量，训练集 $+1.6\%$ 但验证集 **$-0.3\%$**（加剧过拟合） |
| **低容量欠拟合区** | MobileNetV2-Tiny（23.5M MACs） | 高偏差（Bias） | 进一步压缩有限容量、加重拟合负担 $\Rightarrow$ **验证精度暴跌 $-0.7\% \sim -3.8\%$** | 训练期动态拓宽网络注入辅助监督，训练集 **$+1.3\%$** 且验证集 **$+1.6\%$** |

### 4.2 NetAug 权重共享梯度分解与训练代码骨架

设目标微小模型的参数为 $W_{\mathrm{base}}$，在每步迭代中从候选扩展配置（例如宽度扩展倍率 $w \in \{1.5\times, 2.0\times, 2.5\times\}$）随机采样一个增强网络，其参数由基础权重与额外扩充权重拼接而成 $[W_{\mathrm{base}}, W_{\mathrm{aug}}]$。联合损失为：

$$\mathcal{L}_{\mathrm{aug}} = \mathcal{L}(W_{\mathrm{base}}) + \alpha\,\mathcal{L}\big([W_{\mathrm{base}}, W_{\mathrm{aug}}]\big)$$

对基础模型权重 $W_{\mathrm{base}}$ 求梯度：

$$\nabla_{W_{\mathrm{base}}} \mathcal{L}_{\mathrm{aug}} = \underbrace{\nabla_{W_{\mathrm{base}}} \mathcal{L}(W_{\mathrm{base}})}_{g_{\mathrm{base}}\text{：独立运行梯度}} + \alpha \underbrace{\nabla_{W_{\mathrm{base}}} \mathcal{L}\big([W_{\mathrm{base}}, W_{\mathrm{aug}}]\big)}_{g_{\mathrm{aug}}\text{：辅助超网协同梯度}}$$

```python
# NetAug 单步训练核心逻辑（训练期零额外推理成本）
optimizer.zero_grad()

# Step A: 基础微小模型前向与反向（独立预测监督）
out_base = supernet.forward_subnetwork(x, width_mult=1.0)
loss_base = F.cross_entropy(out_base, y)
loss_base.backward()  # 累积 g_base 到 W_base.grad

# Step B: 随机采样增强宽度（共享 W_base，启用额外通道 W_aug）
aug_width = random.choice([1.25, 1.5, 2.0, 2.5])
out_aug = supernet.forward_subnetwork(x, width_mult=aug_width)
loss_aug = alpha * F.cross_entropy(out_aug, y)
loss_aug.backward()   # 累积 alpha * g_aug 到 W_base.grad 与 W_aug.grad

optimizer.step()
# 部署阶段：直接切片保留 width_mult=1.0 对应的 W_base，零推理开销！
```

**为何 NetAug 在下游迁移学习上全面击败 KD（Slide 79）？**
知识蒸馏迫使小模型去死记硬背教师在**上游数据集（ImageNet）**类别上的细粒度决策边界，学到的特征高度特化于 ImageNet 1000 类；而 NetAug 让 $W_{\mathrm{base}}$ 在多样化的高容量超网上下文中作为核心特征提取器接受真实任务梯度，学到的是**更通用、判别力更强的中低层视觉表征**，因此在迁移至 Food101、Flowers102、Cars、Pets、Pascal VOC 及 YOLOv3 目标检测（同等精度节省 **38%–41% MACs**）时表现出更强的泛化韧性。并且因为二者机制完全正交，**NetAug + KD 叠加**可在 ImageNet 上取得最高精度（Slide 78）。

---

## 五、高效神经网络核心构建模块：MACs、参数量与峰值激活内存推导

在本讲中，端侧小模型反复以 **MobileNetV2-Tiny（23.5M MACs）**、**MobileNetV3**、**MCUNet** 等轻量级架构为核心载体。要在 256 KB SRAM 的 MCU 或边缘 GPU 上设计并蒸馏高效模型，必须掌握四大经典紧凑构建块（MobileNetV1、MobileNetV2、ShuffleNet、SqueezeNet）的**精确计算量（MACs）、参数量（Params）与内存瓶颈推导**。

统一记号：输入特征图尺寸 $H \times W \times C_{\mathrm{in}}$，输出特征图尺寸 $H \times W \times C_{\mathrm{out}}$（默认 stride $= 1$ 以便公平对比；若 stride $= s$，则空间面积缩减为 $H'W' = HW/s^2$），空间卷积核尺寸 $K \times K$。

### 5.1 基准：标准二维卷积（Standard Conv）

- **参数量**：$\mathrm{Params}_{\mathrm{Std}} = K^2 C_{\mathrm{in}} C_{\mathrm{out}}$
- **计算量**：$\mathrm{MACs}_{\mathrm{Std}} = H W K^2 C_{\mathrm{in}} C_{\mathrm{out}}$

### 5.2 MobileNetV1：深度可分离卷积（Depthwise Separable Convolution）

将标准卷积分解为两步连续算子：**空间滤波**与**通道融合**彻底解耦：

```text
Input (H × W × C_in)
  │
  ▼ [1] Depthwise Conv (K × K, groups = C_in) ──► 中间特征 (H × W × C_in)
  │
  ▼ [2] Pointwise Conv (1 × 1, C_in → C_out)   ──► Output  (H × W × C_out)
```

1. **Depthwise Conv（逐通道空间卷积）**：每个输入通道独立对应一个 $K\times K$ 卷积核（分组数 $g = C_{\mathrm{in}}$）：
   $$\mathrm{Params}_{\mathrm{DW}} = K^2 C_{\mathrm{in}}, \qquad \mathrm{MACs}_{\mathrm{DW}} = H W K^2 C_{\mathrm{in}}$$
2. **Pointwise Conv（$1\times 1$ 逐点卷积）**：在每个空间位置做线性通道组合：
   $$\mathrm{Params}_{\mathrm{PW}} = C_{\mathrm{in}} C_{\mathrm{out}}, \qquad \mathrm{MACs}_{\mathrm{PW}} = H W C_{\mathrm{in}} C_{\mathrm{out}}$$
3. **总压缩比（MACs 与参数量完全同比例缩减）**：
   $$\frac{\mathrm{MACs}_{\mathrm{DSC}}}{\mathrm{MACs}_{\mathrm{Std}}} = \frac{H W K^2 C_{\mathrm{in}} + H W C_{\mathrm{in}} C_{\mathrm{out}}}{H W K^2 C_{\mathrm{in}} C_{\mathrm{out}}} = \frac{1}{C_{\mathrm{out}}} + \frac{1}{K^2}$$
   对于最常见的 $K=3$ 且 $C_{\mathrm{out}} \gg 9$（如 $C_{\mathrm{out}} = 256$），计算量与参数量均下降至标准卷积的 $\frac{1}{9} + \frac{1}{256} \approx 0.115$，即取得 **$8\text{–}9\times$ 压缩**！

<div class="callout" markdown="1">
**硬件 Roofline 警示：DWConv 极易陷入访存受限（Memory-Bound）**

- DWConv 的算术强度（Arithmetic Intensity）极低：读取输入 $HWC_{\mathrm{in}}$ + 写回输出 $HWC_{\mathrm{in}}$ 共约 $2HWC_{\mathrm{in}}$ 个元素（权重仅 $K^2 C_{\mathrm{in}}$ 可忽略），执行 $2 H W K^2 C_{\mathrm{in}}$ FLOPs（$1\text{ MAC}=2\text{ FLOPs}$），以 FP16（2 Bytes）计，其算术强度仅约：
  $$\mathrm{AI}_{\mathrm{DW}} \approx \frac{2 K^2}{2 \times 2\text{ B}} = \frac{K^2}{2} = 4.5\text{ FLOPs/Byte}\quad (K=3)$$
  远低于现代 GPU（数百 FLOPs/Byte）的拐点！相反，$1\times 1$ PWConv 本质是大矩阵乘法（GEMM），占据了 MobileNetV1 **约 95% 的 MACs 与 75% 的参数**，硬件利用率高得多。
</div>

### 5.3 MobileNetV2：倒残差块与线性瓶颈（Inverted Residual & Linear Bottleneck）

ResNet 采用“宽 $\to$ 窄 $\to$ 宽”的瓶颈结构（压缩通道再恢复）；MobileNetV2 反其道而行之，采用**“窄 $\to$ 宽（扩展 $t$ 倍）$\to$ 窄”的倒残差结构（MBConv）**，并在最后一个 $1\times 1$ 降维投影层移除非线性激活函数（Linear Bottleneck）：

```text
Input (H × W × C) ───────────────────────────────────────────────┐ (Skip Add, s=1)
  │                                                              │
  ▼ [1] 1×1 Expansion + BN + ReLU6   ──► 扩展张量 (H × W × tC)    │
  │                                                              │  ◄── 峰值激活 SRAM 暴涨区！
  ▼ [2] 3×3 Depthwise + BN + ReLU6   ──► 扩展张量 (H × W × tC)    │      (常规需同时驻留 2·t·H·W·C)
  │                                                              │
  ▼ [3] 1×1 Projection + BN (Linear) ──► 降维张量 (H × W × C) ───┴──► Output (H × W × C)
```

1. **参数量与 MACs 推导**（设 $s=1, C_{\mathrm{in}} = C_{\mathrm{out}} = C$，扩展倍率 $t$，典型值 $t=6$）：
   - 阶段 [1] $1\times 1$ 扩展层：$\mathrm{Params}_1 = t C^2$，$\mathrm{MACs}_1 = H W t C^2$
   - 阶段 [2] $K\times K$ DWConv：$\mathrm{Params}_2 = K^2 t C$，$\mathrm{MACs}_2 = H W K^2 t C$
   - 阶段 [3] $1\times 1$ 线性投影层：$\mathrm{Params}_3 = t C^2$，$\mathrm{MACs}_3 = H W t C^2$
   - **总计**：
     $$\mathrm{Params}_{\mathrm{MBConv}} = t C (2C + K^2), \qquad \mathrm{MACs}_{\mathrm{MBConv}} = H W t C (2C + K^2)$$

2. **为何末端必须是线性瓶颈（Linear Bottleneck）？**
   若低维流形（Interest Manifold）被压缩至窄通道 $C$ 后再经过 ReLU，所有负半轴信息会被截断清零，在低维空间中造成不可逆的信息坍塌；而将其投影到 $tC$ 的高维空间后再施加 ReLU6，即便部分通道被截断，其余冗余维度仍能无损重构原始流形。

3. **倒残差的隐藏杀手——峰值激活内存暴涨（Peak Activation SRAM Spike）**：
   - 在执行阶段 [2] 的 $3\times 3$ DWConv 时，常规推理框架需要同时在 SRAM 中驻留：**残差跳跃连接输入** $HWC$、**DWConv 输入扩展张量** $t HWC$ 以及 **DWConv 输出扩展张量** $t HWC$，总活跃内存高达：
     $$M_{\mathrm{peak}}^{\mathrm{MBConv}} = (2t + 1) H W C \cdot b\text{ Bytes}$$
     （若输入残差不复用或无跳连时也至少为 $2t HWC \cdot b$）。
   - 当 $t=6$ 时，单层峰值激活内存飙升至输入特征图的 **$12\times\text{–}13\times$**！这正是 MobileNetV2 参数虽小却在 256 KB SRAM 的 MCU 上直接 OOM 的根本原因，也是下一讲 **MCUNet / TinyEngine** 提出 **In-Place Depthwise Conv**（将峰值降至 $(t+1)HWC$）和 **Patch-by-Patch 推理** 的直接动机！

### 5.4 ShuffleNet（V1 / V2）：分组卷积、通道混洗与访存代价 AM-GM 证明

针对 MobileNetV1 中 $1\times 1$ PWConv 占 95% 计算量的瓶颈，ShuffleNetV1 对 $1\times 1$ 卷积进一步施加**分组卷积（Group Convolution，分组数 $g$）**：

$$\mathrm{Params}_{\mathrm{GConv}(1\times 1)} = \frac{C_{\mathrm{in}} C_{\mathrm{out}}}{g}, \qquad \mathrm{MACs}_{\mathrm{GConv}(1\times 1)} = \frac{H W C_{\mathrm{in}} C_{\mathrm{out}}}{g}$$

为防止各分组之间彻底隔离形成“信息孤岛”，在两组卷积之间插入 **Channel Shuffle**（将通道维 reshape 为 $(g, C/g)$ $\to$ 转置为 $(C/g, g)$ $\to$ 展平回 $C$），**零 MACs 增加**即可恢复跨组通道信息交流。

然而在 **ShuffleNetV2** 中，作者揭示了“**相同 FLOPs 下不同架构实测延迟可相差数倍**”的本质，并给出了基于**访存代价（Memory Access Cost, $\mathrm{MAC}_{\mathrm{mem}}$）**的四条经典硬件设计准则：

- **准则 G1（输入输出通道相等最小化访存）**：考虑一个 $1\times 1$ 卷积，固定计算量 $B = H W C_1 C_2$（常量）。其读写特征图与权重的总访存元素数（Memory Access Cost）为：
  $$\mathrm{MAC}_{\mathrm{mem}} = H W (C_1 + C_2) + C_1 C_2$$
  由均值不等式（AM-GM Inequality）：
  $$C_1 + C_2 \ge 2\sqrt{C_1 C_2} = 2\sqrt{\frac{B}{HW}} \implies \mathrm{MAC}_{\mathrm{mem}} \ge 2\sqrt{H W B} + \frac{B}{HW}$$
  **等号成立当且仅当 $C_1 = C_2$**！即同等计算量下，保持输入输出通道等宽可严格最小化内存带宽消耗。
- **准则 G2（过大分组数 $g$ 会恶化访存代价）**：对于分组数为 $g$ 的 $1\times 1$ 分组卷积，固定总计算量 $B = H W C_1 C_2 / g$，则：
  $$\mathrm{MAC}_{\mathrm{mem}} = H W (C_1 + C_2) + \frac{C_1 C_2}{g} = H W C_1 + \frac{B g}{C_1} + \frac{B}{HW}$$
  可见在固定计算预算 $B$ 时，增大分组数 $g$ 反而会**线性推高特征图访存代价**！因此不应盲目堆高 $g$。
- **准则 G3（网络分支碎片化降低 GPU 并行度）**：多分支并行小算子（如复杂 Inception/NAS 单元）会引入同步与 Kernel 启动开销。
- **准则 G4（逐元素算子不可忽略）**：ReLU、Add、Bias、Channel Shuffle 虽然几乎零 FLOPs，但均为纯内存带宽受限操作，在移动端与 GPU 上往往占据 20%–30% 的真实推理时间。

### 5.5 SqueezeNet：Fire Module 与“小权重 vs 大激活”权衡

SqueezeNet 的核心构建块是 **Fire Module**，由一个纯 $1\times 1$ 的 **Squeeze 层**（输出通道 $s_{1\times 1}$）级联一个混合了 $1\times 1$ 与 $3\times 3$ 滤波器的 **Expand 层**（输出通道分别为 $e_{1\times 1}$ 与 $e_{3\times 3}$，拼接后总输出 $C_{\mathrm{out}} = e_{1\times 1} + e_{3\times 3}$，设计约束 $s_{1\times 1} < e_{1\times 1} + e_{3\times 3}$）组成：

$$\mathrm{Params}_{\mathrm{Fire}} = C_{\mathrm{in}} s_{1\times 1} + s_{1\times 1}\big(e_{1\times 1} + 9\,e_{3\times 3}\big), \qquad \mathrm{MACs}_{\mathrm{Fire}} = H W \cdot \mathrm{Params}_{\mathrm{Fire}}$$

- **权重极度紧凑**：凭借大量 $1\times 1$ 卷积替代 $3\times 3$ 卷积并压缩输入通道，SqueezeNet 以比 AlexNet 少 **$50\times$ 的参数量**达到同等精度（配合 Deep Compression 后模型文件仅 $<0.5\text{ MB}$）；
- **激活内存隐患**：为了在极少参数下保住精度，SqueezeNet 刻意**延迟下采样（Late Downsampling）**，使前中期层长期保持较大的 $(H, W)$ 分辨率；结果虽然权重体积微乎其微，但**前中期特征图激活内存与总 MACs 反而显著高于同等精度的 MobileNet**。

### 5.6 五大模块定量横向对比（统一设定 $H=W=56, C_{\mathrm{in}}=C_{\mathrm{out}}=64, K=3$）

| 模块架构 | 关键超参数设定 | 参数量（Params） | 计算量（MACs） | 相对标准 Conv MACs | 单层峰值活跃激活估算（不含权重，以元素数计） | 核心硬件瓶颈 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Standard Conv** | $3\times 3$ | $36{,}864$ | $115.6\text{ M}$ | $1.00\times$ | $2 HWC = 401\text{ K}$ | 参数与计算量双高 |
| **MobileNetV1 (DSC)** | $3\times 3$ DW + $1\times 1$ PW | $4{,}672$ | $14.7\text{ M}$ | **$0.127\times$（$7.9\times$ 缩减）** | $2 HWC = 401\text{ K}$ | DWConv 低 AI 访存受限 |
| **MobileNetV2 (MBConv)** | 扩展比 $t=6$ | $52{,}608$（注：单层升维块） | $165.0\text{ M}$（同宽 $C=64$） | 注：实际用更窄瓶颈 $C=24$ 仅 $24.6\text{ M}$ | $(2t+1)HWC = \mathbf{2.61\text{ M}}$（$C=24$ 时仍达 $979\text{ K}$！） | **倒残差扩展导致 SRAM 峰值飙升** |
| **ShuffleNetV1 块** | $g=4$ 分组 $1\times 1$ + $3\times 3$ DW | $\approx 2{,}624$（两层 GConv + DW） | $\approx 8.2\text{ M}$ | **$0.071\times$** | $\approx 2 HWC$ | 大 $g$ 推高访存代价与 Shuffle 搬运 |
| **SqueezeNet Fire** | $s_{1\times 1}=16,\ e_{1\times 1}=e_{3\times 3}=32$ | $6{,}144$ | $19.3\text{ M}$ | **$0.167\times$** | $(C_{\mathrm{in}}+s+C_{\mathrm{out}})HW \approx 452\text{ K}$（延迟池化导致整体 $HW$ 大） | 权重极小但高分辨率激活占用大 |

---

## 六、深度推导与工程自测

{% details 自测题 2：在 256 KB SRAM 的 MCU 上部署 MobileNetV2 倒残差块——峰值内存账本计算 %}
**题目**：某微控制器仅有 **256 KB 片上 SRAM**，模型全部权重已量化为 INT8 存放在 Flash 中，激活张量也为 **INT8（1 Byte/元素）**。考虑 MobileNetV2 早期的一个倒残差块：输入分辨率 $H=W=56$，输入输出通道 $C_{\mathrm{in}} = C_{\mathrm{out}} = 24$，扩展倍率 $t = 6$，步长 $s = 1$（带跳跃连接）。
1. 计算该倒残差块的精确参数量与 MACs；
2. 若采用常规逐层执行引擎（不进行算子融合或原地计算），计算该块在执行过程中的**峰值激活 SRAM 占用**，判断是否会超出 256 KB 限制；
3. 若采用 **In-Place Depthwise Conv**（原位覆盖单通道缓冲，只需极小行缓存）并释放不再使用的张量，峰值激活内存可降至多少？还需要什么技术才能塞进 256 KB SRAM？

**完整解答**：

1. **参数量与 MACs**：
   - 扩展后通道数：$t C = 6 \times 24 = 144$。
   - 参数量（不含 BN）：
     $$\mathrm{Params} = t C(2C + K^2) = 144 \times (2 \times 24 + 9) = 144 \times 57 = 8{,}208 \approx 8.2\text{ KB (INT8)}$$
   - 计算量：
     $$\mathrm{MACs} = H W \cdot \mathrm{Params} = 56 \times 56 \times 8{,}208 = 3{,}136 \times 8{,}208 \approx 25.74\text{ M MACs}$$

2. **常规逐层执行的峰值激活 SRAM 占用**：
   - 跳跃连接（Skip）输入张量大小：$56 \times 56 \times 24 \times 1\text{ B} = 75{,}264\text{ B} \approx 73.5\text{ KB}$；
   - $1\times 1$ Expansion 输出张量（即 DWConv 输入）：$56 \times 56 \times 144 \times 1\text{ B} = 451{,}584\text{ B} = \mathbf{441.0\text{ KB}}$；
   - 执行 $3\times 3$ DWConv 时，内存中须同时保存 Skip 输入 + DWConv 输入 + DWConv 输出：
     $$M_{\mathrm{peak}}^{\mathrm{naive}} = 73.5 + 441.0 + 441.0 = \mathbf{955.5\text{ KB}} \gg 256\text{ KB}$$
   - 结论：**严重 OOM（超出 256 KB 限制近 $3.7\times$）**！即便把整个模型参数压到不足 1 MB，单这一个早期倒残差块就足以让微控制器彻底崩溃。

3. **In-Place DWConv 与迈向 MCUNet（L10/L11）**：
   - 因为 DWConv 各通道彼此独立，TinyEngine 每次只计算 1 个通道（$56 \times 56 \times 1\text{ B} \approx 3.1\text{ KB}$ 临时缓冲）并原地写回原扩展张量位置，从而把两份 $441\text{ KB}$ 压缩为一份：
     $$M_{\mathrm{peak}}^{\mathrm{in\text{-}place}} \approx 73.5 + 441.0 + 3.1 = \mathbf{517.6\text{ KB}}$$
   - 仍大于 256 KB！因此还必须在**架构侧**（如 MCUNet TinyNAS 缩小早期通道与扩展比 $t$）与**编译调度侧**（**Patch-by-Patch 分块推理**，将 $56\times 56$ 空间切分为小 Patch 跨层流水计算）进行算法-系统协同优化——这正是第 10、11 讲的核心内容。
{% enddetails %}

{% details 自测题 3：为什么在蒸馏极小模型时，更强的教师模型有时反而导致学生精度下降？（Capacity Gap 与 Minitron/NetAug 的应对思路） %}
**题目**：工程实践中经常观察到一个反直觉现象：用 ResNet-152 或巨型 ViT 作为教师去蒸馏一个极小的 MobileNetV2-Tiny（23.5M MACs），效果有时反而**不如**用中等规模的 ResNet-50 甚至 ResNet-34 作为教师。请结合本讲知识从优化与容量视角剖析原因，并给出三种系统化的工程解决策略。

**完整解答**：

1. **核心成因——师生容量鸿沟（Capacity Gap）与分布尖锐度**：
   - 巨型教师模型在高维特征空间中构建了极度复杂、曲率陡峭的决策边界，其输出的软概率往往高度自信（接近 one-hot），即便调高温度 $T$，其类间高阶语义关系也超出了极窄学生网络的表达上限；
   - 学生在优化 $D_{\mathrm{KL}}(p_t^{(T)} \| p_s^{(T)})$ 时被迫耗费有限参数去拟合自身容量无法表达的复杂分布（Forward KL 的 Mode-Covering 惩罚），导致梯度震荡、最终泛化变差。

2. **三种经过验证的工程解决方案**：
   - **方案一：渐进式助教 / 迭代剪枝蒸馏（TAKD / Minitron）**：避免一步跨越过大的容量鸿沟，可引入中等规模的助教模型（Teacher Assistant）接力蒸馏，或在 LLM 上采用 Minitron 的**迭代式剪枝 + 蒸馏**（如 $15\text{B} \to 8\text{B} \to 4\text{B}$），每一步保持适中的容量落差，并辅以中间层特征对齐稳定优化；
   - **方案二：在线互学习（Deep Mutual Learning, DML）**：不锁定固定巨型教师，让小模型与同伴网络从零同步训练、相互学习；同伴模型在训练早期分布平滑、与学生处于相近优化轨迹，天然避免了过早的容量错配；
   - **方案三：结合网络增强（NetAug + KD）**：在训练期直接通过 NetAug 临时扩展学生网络宽度来填补容量欠拟合短板，先让基础子网 $W_{\mathrm{base}}$ 在高容量上下文中获得扎实表征，再叠加适度权重的 KD 损失（Slide 78 证实 NetAug + KD 稳定优于单一 KD）。
{% enddetails %}
