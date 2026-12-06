本讲为 **MIT 6.5940：TinyML and Efficient AI Computing（Fall 2026）** 第九讲《知识蒸馏（Knowledge Distillation）》，由麻省理工学院副教授、NVIDIA 杰出科学家韩松（Song Han，`@SongHan_MIT`）主讲，对应原版讲义 `Lec09-Knowledge-Distillation.pdf`（共 84 页）。本讲系统梳理知识蒸馏的数学原理、六大蒸馏匹配目标、自蒸馏与在线蒸馏范式、面向多模态与生成式任务（目标检测、语义分割、GAN、NLP 与 LLM/VLM）的蒸馏实践，以及专为端侧微小模型设计的训练增强技术——网络增强（Network Augmentation, NetAug）。

本讲核心提纲（Slides 1–2）：

1. **什么是知识蒸馏（What is knowledge distillation）**
2. **匹配什么知识（What to match）**
3. **自蒸馏与在线蒸馏（Self and online distillation）**
4. **面向不同任务的蒸馏（Distillation for different tasks）**
5. **网络增强（Network augmentation）**

---

## 一、什么是知识蒸馏（Slides 3–10）

### 1.1 挑战：极度受限的端侧硬件资源与微小模型欠拟合（Slides 3–5）

现代 AI 系统在云端与微型边缘端之间存在跨越数个数量级的资源鸿沟（引用自 *Network Augmentation for Tiny Deep Learning* [Cai et al., ICLR 2022]）：

| 维度 | 云端 AI（Cloud AI，以 NVIDIA B300 为例） | 微型边缘 AI（Tiny AI） |
| :--- | :--- | :--- |
| **FP32 算力** | 75 TFLOPS | MFLOPs 量级 |
| **内存 / 显存容量** | 288 GB | 256 KB |
| **典型神经网络** | ResNet、ViT-Large 等大模型 | MCUNet、MobileNetV2-Tiny 等微小模型 |

为了让神经网络在资源极度受限的微型边缘设备上高效运行，模型本身必须足够小巧。然而，**微小模型在大型数据集上极难训练——其核心瓶颈是严重欠拟合（Underfitting）**（Slide 5）：

- **ResNet50 训练曲线（Epoch 50–100）**：训练准确率（Train Acc.）在 73%–82% 区间稳步高于验证准确率（Val Acc.，约 70%–77%），模型容量充裕，主要矛盾是防止过拟合。
- **MobileNetV2-Tiny 训练曲线（Epoch 100–150）**：训练准确率与验证准确率双双停滞在 42%–52% 的低位，且两条曲线几乎贴合，说明微小模型连训练集本身都无法充分拟合。

由此引出本讲的出发点：**我们能否借助大型神经网络来辅助微小模型的训练？**

### 1.2 知识蒸馏的核心架构与直觉（Slides 6–8）

知识蒸馏（Knowledge Distillation, KD）由 Hinton 等人在 *Distilling the Knowledge in a Neural Network* [Hinton et al., NeurIPS Workshops 2014] 中提出（Slide 6）：

- 同一份输入（Input）分别送入**教师网络（Teacher Network，大模型）**与**学生网络（Student Network，小模型）**，各自输出未归一化的逻辑值（Logits）。
- 学生网络在训练时同时接受两项监督信号：
  1. **分类损失（Classification Loss）**：学生输出与真实标签（Ground Truth）之间的标准监督损失；
  2. **蒸馏损失（Distillation Loss）**：迫使学生网络的预测概率分布对齐教师网络的预测概率分布。

讲义通过一个经典的“猫 / 狗”二分类数值示例阐明匹配概率分布的直觉（Slides 7–8）：

| 类别 | 教师网络 Logits | 教师网络概率（Softmax，$T=1$） | 学生网络 Logits | 学生网络概率（Softmax，$T=1$） |
| :--- | :---: | :---: | :---: | :---: |
| **Cat（猫）** | $5$ | $\dfrac{\exp(5)}{\exp(5)+\exp(1)} \approx 0.982$ | $3$ | $\dfrac{\exp(3)}{\exp(3)+\exp(2)} \approx 0.731$ |
| **Dog（狗）** | $1$ | $\dfrac{\exp(1)}{\exp(5)+\exp(1)} \approx 0.017$ | $2$ | $\dfrac{\exp(2)}{\exp(3)+\exp(2)} \approx 0.269$ |

> 注：$\frac{\exp(1)}{\exp(5)+\exp(1)} = \frac{1}{e^4 + 1} \approx 0.01799$，原版讲义截断显示为 `0.017`。可以看到，相比教师网络，**学生模型的预测置信度明显偏低**；通过让学生的输出概率分布向教师靠拢，可以将教师学到的精细类间相对关系迁移给学生。

### 1.3 温度（Temperature）与形式化定义（Slides 9–10）

在标准 Softmax（$T=1$）下，高性能教师网络的预测分布通常非常尖锐（如 Cat 占 $0.982$，其余错误类别概率接近于 $0$），从而掩盖了错误类别之间蕴含的语义相似度信息。为此，Hinton 等人引入了**温度参数 $T$（Temperature）**（Slide 9）：

| 类别 | 教师 Logits | 概率（$T=1$） | 概率（$T=10$） |
| :--- | :---: | :---: | :---: |
| **Cat（猫）** | $5$ | $\dfrac{\exp(5/1)}{\exp(5/1)+\exp(1/1)} = 0.982$ | $\dfrac{\exp(5/10)}{\exp(5/10)+\exp(1/10)} = 0.599$ |
| **Dog（狗）** | $1$ | $\dfrac{\exp(1/1)}{\exp(5/1)+\exp(1/1)} = 0.017$ | $\dfrac{\exp(1/10)}{\exp(5/10)+\exp(1/10)} = 0.401$ |

**核心规律**：更大的温度 $T$ 会平滑（smooth）输出概率分布，产生信息更丰富的“软目标（Soft Targets）”。

**形式化定义（Slide 10）**：神经网络通常通过带温度的 Softmax 函数将 logits $z_i$ 映射为类别概率：

$$p(z_i, T) = \frac{\exp(z_i / T)}{\sum_{j=0}^{C-1} \exp(z_j / T)}, \quad i, j = 0, 1, 2, \dots, C-1$$

其中 $C$ 为类别总数，$T$ 为温度参数（常规训练/推理中设为 $1$）。知识蒸馏的目标即是在温度 $T$ 下对齐教师网络与学生网络的类别概率分布。

---

## 二、匹配什么知识？（What to Match，Slides 11–28）

除最终输出层的概率分布外，教师网络内部还包含大量丰富的表征与结构知识。本节依次介绍六类典型匹配对象（Slides 12, 14, 17, 19, 23, 25）：

1. **输出 Logits（Output logits）**
2. **中间层权重（Intermediate weights）**
3. **中间层特征（Intermediate features）**
4. **梯度 / 注意力图（Gradients / Attention maps）**
5. **稀疏模式（Sparsity patterns）**
6. **关系信息（Relational information）**

### 2.1 匹配输出 Logits（Slide 13）

代表工作：*Distilling the Knowledge in a Neural Network* [Hinton et al., NeurIPS Workshops 2014] 与 *Do Deep Nets Really Need to be Deep?* [Ba and Caruana, NeurIPS 2014]。

将教师模型与学生模型第 $N$ 层后的输出 logits（或软概率 $p_t, p_s$）通过蒸馏损失对齐，常用两种度量形式：

- **交叉熵损失（Cross-Entropy Loss）**：
  $$\mathcal{L}_{\mathrm{CE\text{-}KD}} = \mathbb{E}\left(-p_t \log p_s\right)$$
- **$L_2$ 损失（MSE Loss）**：
  $$\mathcal{L}_{L_2} = \mathbb{E}\left(\|p_t - p_s\|_2^2\right)$$

### 2.2 匹配中间层权重（Slides 15–16）

代表工作：*Knowledge Distillation: A Survey* [Gou et al., IJCV 2020]；*FitNets: Hints for Thin Deep Nets* [Romero et al., ICLR 2015]。

除了输出端的交叉熵蒸馏损失之外，FitNets 在教师网络的中间提示层（Hint Layer，权重记为 $W_{\mathrm{Hint}}$，位于教师第 $h$ 层 $W_h^T$）与更窄更深的学生网络（FitNet）的引导层（Guided Layer，权重记为 $W_{\mathrm{Guided}}$，位于学生第 $g$ 层 $W_g^S$）之间引入额外的 $L_2$ 匹配损失：

- 教师网络参数序列为 $W_1^T, W_2^T, \dots, W_h^T, \dots, W_L^T$，记作 $W^T$；
- 学生网络（FitNet）参数序列为 $W_1^S, W_2^S, \dots, W_g^S, \dots, W_M^S$，记作 $W^S$；
- 由于教师与学生中间层宽度/维度通常不一致，在**提示训练（Hints Training）**阶段引入一个线性变换 / 全连接（FC）回归层 $W_r$ 以对齐双方维度，联合优化 $(W_{\mathrm{Guided}}, W_r)$ 得到初始化良好的学生引导参数 $W_{\mathrm{Guided}}^*$。

### 2.3 匹配中间层特征（Slide 18）

代表工作：*Like What You Like: Knowledge Distill via Neuron Selectivity Transfer*（NST）[Huang and Wang, arXiv 2017]。

- **核心直觉**：教师网络与学生网络不仅应当具有相似的最终输出概率分布，还应当在中间层拥有相似的**特征分布（Feature Distributions）**。
- **实现方式**：在对应的中间特征层（如 Layer 1、Layer 2 等）添加 KD Loss，通过最小化教师与学生特征图之间的**最大均值差异（Maximum Mean Discrepancy, MMD）**来对齐神经元的选择性激活分布。

### 2.4 匹配中间层梯度 / 注意力图（Slides 20–22）

代表工作：*Paying More Attention to Attention: Improving the Performance of Convolutional Neural Networks via Attention Transfer* [Zagoruyko and Komodakis, ICLR 2017]。

- **基于梯度的 CNN 注意力定义（Slide 20）**：对于 CNN 中间特征图 $x$，其空间注意力图（Attention Map）可定义为学习目标 $\mathcal{L}$ 关于特征图的梯度：
  $$\frac{\partial \mathcal{L}}{\partial x}$$
  **直觉解释**：若位置 $(i, j)$ 处的梯度幅值 $\left|\frac{\partial \mathcal{L}}{\partial x_{i,j}}\right|$ 较大，意味着在 $(i, j)$ 施加微小扰动就会显著影响网络最终输出；因此，该网络在空间位置 $(i, j)$ 投入了更多“注意力”。
- **高性能模型具有高度一致的注意力图（Slide 21）**：如下页原版讲义图示，在 ImageNet 输入图像（雪地中的狼）上，通过不同的跨通道归约方式（$F_{\mathrm{sum}}, F_{\mathrm{sum}}^2, F_{\mathrm{sum}}^4, F_{\max}^2$）提取空间注意力热力图可见：两个高性能 ResNet 模型（ResNet34 准确率 73%、ResNet101 准确率 77%）的注意力图彼此高度相似且准确聚焦于主体目标，而低性能模型（NIN 准确率 62%）的注意力分布则截然不同、明显发散。

![Lecture 9 Slide 21：ImageNet 上不同性能模型（NIN 62%、ResNet34 73%、ResNet101 77%）采用 F_sum、F_sum^2、F_sum^4、F_max^2 等跨通道归约方式生成的中间层注意力图对比](/assets/images/lec09_s21.png)

- **注意力迁移机制（Slide 22）**：在学生网络与教师网络的对应中间层施加额外的蒸馏损失，直接匹配中间注意力图 $\frac{\partial \mathcal{L}}{\partial x}$（以及基于激活统计的空间注意力图），同时在输出端保留常规分类损失与 Logit 蒸馏损失。

### 2.5 匹配稀疏模式（Slide 24）

代表工作：*Knowledge Transfer via Distillation of Activation Boundaries Formed by Hidden Neurons* [Heo et al., AAAI 2019]。

- **核心直觉**：教师网络与学生网络在经过 ReLU 激活函数后应当形成相似的**稀疏激活模式（Sparsity Patterns / 激活边界）**。一个隐藏神经元在 ReLU 之后是否被激活（即其激活前的值是否大于 $0$），可用指示函数表示为：
  $$\rho(x) = \mathbb{1}[x > 0]$$
- **实现方式**：在教师与学生的对应中间层之间，除最终分类与蒸馏损失外，直接施加匹配中间激活边界模式 $\rho(x) = \mathbb{1}[x > 0]$ 的蒸馏损失。

### 2.6 匹配关系信息（Slides 26–28）

关系知识蒸馏从“单个样本的单层特征”拓展至**跨层关系**与**跨样本结构关系**两个维度：

#### （1）层间关系（Relations between Different Layers，Slide 26）

代表工作：*A Gift from Knowledge Distillation: Fast Optimization, Network Minimization and Transfer Learning* [Yim et al., CVPR 2017]。

- 对教师网络和学生网络中某模块的输入特征与输出特征，在空间维度上执行归约，通过**内积（Inner Product）**提取层间关系矩阵（FSP 矩阵，形状为 $C_{\mathrm{in}} \times C_{\mathrm{out}}$）。
- 随后匹配教师与学生对应的内积关系矩阵（如 $G_1^T$ 与 $G_1^S$）。
- **结构限制**：该方法要求学生与教师网络仅在**层数（深度）**上存在差异，而参与计算 FSP 矩阵的对应层**通道数必须一致**。

#### （2）样本间关系（Relations between Different Samples，Slides 27–28）

代表工作：*Relational Knowledge Distillation*（RKD）[Park et al., CVPR 2019]。

- **传统个体蒸馏（Individual KD）**：针对单个输入样本 $x_i$，逐样本对齐教师表征 $t_i = f_T(x_i)$ 与学生表征 $s_i = f_S(x_i)$，仅捕获单样本内的映射关系。
- **关系知识蒸馏（Relational KD）**：着眼于一批多个输入样本 $x_1, x_2, \dots, x_n$ 之间中间特征的**相互结构关系**。构造样本间的成对距离关系向量：
  $$\psi(s_1, s_2, \dots, s_n) = \left(\|s_1 - s_2\|_2^2,\ \|s_1 - s_3\|_2^2,\ \dots,\ \|s_1 - s_n\|_2^2,\ \dots,\ \|s_{n-1} - s_n\|_2^2\right)$$
  该关系向量长度为 $\dfrac{n(n-1)}{2}$。训练时对齐教师批次的关系向量 $r_t = \psi(t_1, \dots, t_n)$ 与学生批次的关系向量 $r_s = \psi(s_1, \dots, s_n)$。

---

## 三、自蒸馏与在线蒸馏（Self and Online Distillation，Slides 29–39）

传统离线蒸馏（Slide 31，引自 [Gou et al., IJCV 2020]）通常依赖一个**体积更大、预先训练完成且参数冻结（Large, Fixed）的教师模型**来指导小模型。由此引发课堂讨论：**固定大型教师的弊端是什么（如高昂的预训练成本、师生容量鸿沟过大导致蒸馏收益下降、无法实时适配任务）？知识蒸馏是否一定需要一个固定的大模型作为教师？**

本节给出三种突破传统范式的解法：

1. **自蒸馏（Self Distillation）**
2. **在线蒸馏（Online Distillation）**
3. **两者结合（Combined）**

### 3.1 自蒸馏：Born-Again Neural Networks（Slides 32–33）

代表工作：*Born-Again Neural Networks*（BANs）[Furlanello et al., ICML 2018]。

- **核心机制**：采用多阶段迭代训练，每一代新训练的学生网络作为下一代训练的教师，后续各代均同时采用真实标签的分类目标与前一代输出的蒸馏目标。
- **架构完全相同**：
  $$T = S_1 = S_2 = \dots = S_k$$
- **准确率持续超越前代**：
  $$\mathrm{Acc}(T) < \mathrm{Acc}(S_1) < \mathrm{Acc}(S_2) < \dots < \mathrm{Acc}(S_k)$$
- 此外，还可以将历代同构模型 $T, S_1, S_2, \dots, S_k$ 集成（Ensemble）以获得更高的预测精度。

### 3.2 在线蒸馏：深度互学习（Deep Mutual Learning, DML，Slides 35–36）

代表工作：*Deep Mutual Learning* [Zhang et al., CVPR 2018]。

- **核心思想（Slide 35）**：不再区分“预训练固定教师”与“被动学习学生”，而是让多个网络（例如 $\Theta_1, \Theta_2$）从零开始同步训练，并各自加入一个以对方当前输出分布为目标的 KL 散度蒸馏项，实现双向协同进化：
  $$\mathcal{L}(S) = \mathrm{CrossEntropy}(S(I), y) + D_{\mathrm{KL}}\big(S(I) \,\|\, T(I)\big)$$
  $$\mathcal{L}(T) = \mathrm{CrossEntropy}(T(I), y) + D_{\mathrm{KL}}\big(T(I) \,\|\, S(I)\big)$$
  （图中对称写作对两个网络概率预测 $p_1, p_2$ 分别施加 $D_{\mathrm{KL}}(p_1 \| p_2)$ 与 $D_{\mathrm{KL}}(p_2 \| p_1)$）。
- **特点**：无需预先训练教师网络 $T$，且允许两网络采用相同架构（$S = T$）或不同架构（如 WRN-28-10 与 MobileNet 互学）。

**CIFAR-10 与 CIFAR-100 完整实验结果（Slide 36）**：

| Net 1 | Net 2 | CIFAR-10 独立训练（Net 1 / Net 2） | CIFAR-10 DML（Net 1 / Net 2） | CIFAR-10 增益 DML−Ind（Net 1 / Net 2） | CIFAR-100 独立训练（Net 1 / Net 2） | CIFAR-100 DML（Net 1 / Net 2） | CIFAR-100 增益 DML−Ind（Net 1 / Net 2） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-32 | ResNet-32 | 92.47 / 92.47 | 92.68 / 92.80 | +0.21 / +0.33 | 68.99 / 68.99 | 71.19 / 70.75 | +2.20 / +1.76 |
| WRN-28-10 | ResNet-32 | 95.01 / 92.47 | 95.75 / 93.18 | +0.74 / +0.71 | 78.69 / 68.99 | 78.96 / 70.73 | +0.27 / +1.74 |
| MobileNet | ResNet-32 | 93.59 / 92.47 | 94.24 / 93.32 | +0.65 / +0.85 | 73.65 / 68.99 | 76.13 / 71.10 | +2.48 / +2.11 |
| MobileNet | MobileNet | 93.59 / 93.59 | 94.10 / 94.30 | +0.51 / +0.71 | 73.65 / 73.65 | 76.21 / 76.10 | +2.56 / +2.45 |
| WRN-28-10 | MobileNet | 95.01 / 93.59 | 95.73 / 94.37 | +0.72 / +0.78 | 78.69 / 73.65 | 80.28 / 77.39 | +1.59 / +3.74 |
| WRN-28-10 | WRN-28-10 | 95.01 / 95.01 | 95.66 / 95.63 | +0.65 / +0.62 | 78.69 / 78.69 | 80.28 / 80.08 | +1.59 / +1.39 |

**关键结论**：深度互学习不仅能显著提升小模型（学生 Net 2）的精度，还能**同步提升大模型（教师 Net 1）的性能**（例如在 CIFAR-100 上，WRN-28-10 与 MobileNet 互学后，MobileNet 提升 $+3.74\%$，WRN-28-10 自身也提升了 $+1.59\%$）。

### 3.3 结合在线与自蒸馏：Be Your Own Teacher（Slides 38–39）

代表工作：*Be Your Own Teacher: Improve the Performance of Convolutional Neural Networks via Self Distillation* [Zhang et al., ICCV 2019]。

- **核心机制（Slide 38）**：将**深度监督（Deep Supervision）**与**自蒸馏**合二为一——在单个网络的不同深度阶段（1/4、2/4、3/4、4/4）挂载浅层分类器，利用更深层更可靠的预测与特征去在线蒸馏同一网络内的浅层分支。
- **直觉**：网络较后阶段的特征与预测标签更准确、更具判别性，因此可作为内部教师实时监督前面浅层的预测。

**CIFAR-100 全架构实验结果（Slide 39，Top-1 准确率 %）**：

| 神经网络（Neural Networks） | Baseline | Classifier 1/4 | Classifier 2/4 | Classifier 3/4 | Classifier 4/4 | Ensemble |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| VGG19 (BN) | 64.47 | 63.59 | 67.04 | 68.03 | 67.73 | **68.54** |
| ResNet18 | 77.09 | 67.85 | 74.57 | 78.23 | 78.64 | **79.67** |
| ResNet50 | 77.68 | 68.23 | 74.21 | 75.23 | 80.56 | **81.04** |
| ResNet101 | 77.98 | 69.45 | 77.29 | 81.17 | 81.23 | **82.03** |
| ResNet152 | 79.21 | 68.84 | 78.72 | 81.43 | 81.61 | **82.29** |
| ResNeXt29-8 | 81.29 | 71.15 | 79.00 | 81.48 | 81.51 | **81.90** |
| WideResNet20-8 | 79.76 | 68.85 | 78.15 | 80.98 | 80.92 | **81.38** |
| WideResNet44-8 | 79.93 | 72.54 | 81.15 | 81.96 | 82.09 | **82.61** |
| WideResNet28-12 | 80.07 | 71.21 | 80.86 | 81.58 | 81.59 | **82.09** |
| PyramidNet101-240 | 81.12 | 69.23 | 78.15 | 80.98 | 82.30 | **83.51** |

**两点核心发现**：
1. 在所有 10 种主流网络上，最终分类器（4/4）与集成结果均相对 Baseline 获得一致的性能提升；
2. 中间浅层分类器（如 Classifier 3/4，甚至在 VGG19、WideResNet44-8/28-12 上的 Classifier 2/4）即可超越原始 Baseline，这使得部署时可以提前退出（Early Exit），大幅提升推理效率。

---

## 四、面向不同任务的知识蒸馏（Slides 40–58）

知识蒸馏远不止适用于图像分类，本节展示其在目标检测、语义分割、生成对抗网络（GAN）、NLP 以及大语言模型（LLM/VLM）中的系统化扩展。

### 4.1 目标检测中的知识蒸馏（KD for Object Detection，Slides 41–48）

#### （1）特征模仿与教师上界回归（Slides 41–44）

代表工作：*Learning Efficient Object Detection Models with Knowledge Distillation* [Chen et al., NeurIPS 2017]。针对目标检测的三大挑战，论文引入三项关键机制：

1. **特征维度对齐（Slide 42）**：在学生与教师的检测特征图之间添加一层 $1\times 1$ 卷积层，以匹配双方特征通道形状；
2. **前背景重加权（Slide 43）**：目标检测中背景区域（Background）远多于前景目标（Foreground），对前景与背景类别赋予不同权重以克服严重的类别不平衡；
3. **教师上界回归损失（Teacher Bounded Regression，Slide 44）**：将教师的边框回归预测视作学生需要追赶的**上界（Upper Bound）**——一旦学生回归质量超越教师并达到一定裕度（Margin），该项蒸馏损失即置零，避免学生反被教师自身的定位误差拉低。

#### （2）定位蒸馏（Localization Distillation，Slides 45–48）

代表工作：*Localization Distillation for Dense Object Detection*（LD）[Zheng et al., CVPR 2022]。

- **核心转化（Slides 45–47）**：传统目标检测将边界框坐标 $(x_1, y_1, x_2, y_2)$ 视为连续标量回归问题，难以直接使用带温度的概率分布蒸馏。LD 将边界框回归转化为**离散区间分类问题**——例如，将 $y$ 轴离散划分为 $6$ 个 bin（Slide 46），同时将 $x$ 轴离散划分为 $6$ 个 bin（Slide 47），使每条边框位置由一个离散概率分布表征。
- **分布蒸馏（Slide 48）**：直接在教师与学生预测的位置概率分布之间计算 KL 蒸馏损失，从而将教师对物体边缘模糊度与不确定性的定位“暗知识”精准迁移至学生。

### 4.2 语义分割中的知识蒸馏（KD for Semantic Segmentation，Slides 49–50）

代表工作：*Structured Knowledge Distillation for Semantic Segmentation* [Liu et al., CVPR 2019]。

- **特征与像素级模仿（Slide 49）**：与分类和检测任务类似，在特征层与像素预测层进行局部特征模仿与成对相似度对齐；
- **对抗式全局结构蒸馏（Slide 50）**：额外引入一个**判别器网络（Discriminator Network）**提供对抗损失（Adversarial Loss），迫使学生生成的整幅分割预测图在全局空间结构上逼近教师输出，以“欺骗”判别器。

### 4.3 生成对抗网络蒸馏（KD for GAN，Slides 51–54）

代表工作：*GAN Compression: Efficient Architectures for Interactive Conditional GANs* [Li et al., CVPR 2020]。

![Lecture 9 Slide 51：GAN Compression 整体框架——预训练教师生成器 G'、可调通道超网学生生成器 G、中间层 L2 特征蒸馏、配对/非配对重建损失与 cGAN 对抗损失及候选子网搜索微调流程](/assets/images/lec09_s51.png)

如图（Slide 51）所示，GAN Compression 将知识蒸馏与权重共享超网搜索（Once-for-All 思想）结合，包含三大阶段：① 训练包含不同通道配置 $(c_1, c_2, c_3)$ 的**超网学生生成器（Super Student Generator）$G$**；② 从**候选生成器池（Candidate Generator Pool）**中评估并筛选满足算力约束的最优子网；③ 对选中子网进行微调（Fine-tuning）。

训练阶段的三大损失项与联合目标如下（其中 $G'$ 为预训练教师生成器，$G$ 为学生生成器，$D$ 为判别器）：

- **中间特征蒸馏损失（Distillation Loss）**：
  $$\mathcal{L}_{\mathrm{distill}} = \sum_{k=1}^{n} \left\| G_k(x) - f_k\big(G'_k(x)\big) \right\|$$
  其中 $f_k$ 为对齐通道维度的 $1\times 1$ 线性映射。
- **重建损失（Reconstruction Loss）**：
  $$\mathcal{L}_{\mathrm{recon}} = \begin{cases} \|G(x) - y\|, & \text{paired cGANs（配对条件 GAN，直接匹配真值 } y \text{）} \\ \|G(x) - G'(x)\|, & \text{unpaired cGANs（非配对条件 GAN，以教师生成图 } G'(x) \text{ 为伪真值）} \end{cases}$$
- **条件对抗损失（cGAN Loss）**：
  $$\mathcal{L}_{\mathrm{cGAN}} = \mathbb{E}_{x,y}[\log D(x, y)] + \mathbb{E}_{x}[\log(1 - D(x, G(x)))]$$
- **联合训练目标（Training Objective）**：
  $$\mathcal{L}(x) = \mathcal{L}_{\mathrm{cGAN}}(x) + \lambda_{\mathrm{recon}}\mathcal{L}_{\mathrm{recon}}(x) + \lambda_{\mathrm{distill}}\mathcal{L}_{\mathrm{distill}}(x)$$

**Horse2zebra 交互式图像编辑实测表现（Slides 52–54，测试平台：NVIDIA Jetson Nano GPU）**：

| 模型 | 计算量（MACs） | 实测帧率（FPS） | 生成质量（FID，越低越好） |
| :--- | :---: | :---: | :---: |
| **Original CycleGAN** | 56.8 G | 1.6 | 24.2 |
| **GAN Compression** | **4.81 G（压缩 11.8×）** | **3.9（加速 2.5×）** | 26.6 |

### 4.4 自然语言处理中的知识蒸馏（KD for NLP，Slides 55–56）

代表工作：*MobileBERT: a Compact Task-Agnostic BERT for Resource-Limited Devices* [Sun et al., ACL 2020]。

- **注意力迁移（Attention Transfer）**：除了中间特征模仿（Feature Imitation）外，MobileBERT 显式训练窄瓶颈学生模型模仿教师 BERT 每一层的**自注意力矩阵（Attention Maps）**。
- 可视化对比（Slide 56）显示：相比未使用注意力迁移的学生模型（注意力分布杂乱失焦），引入注意力迁移后的学生模型能够高度复现教师模型的自注意力图结构。

### 4.5 大语言模型与视觉语言模型蒸馏（KD for LLM / VLM，Slides 57–58）

在现代大模型时代，**“结构化剪枝 + 知识蒸馏（Pruning and Distillation）”**已成为获取紧凑、高性能小尺寸 LLM 的通用工业实践（Slide 57），典型代表包括：

- NVIDIA **Minitron**：*Compact Language Models via Pruning and Knowledge Distillation* [Muralidharan et al., NeurIPS 2024]；
- Meta **Llama 3.2**：*Revolutionizing edge AI and vision with open, customizable models* [Meta, 2024]。

![Lecture 9 Slide 58：Minitron 剪枝与多点知识蒸馏工作流——迭代执行重要性估计、排序、结构化裁剪及结合输出 Logits 与中间特征损失的蒸馏重训练](/assets/images/lec09_s58.png)

Minitron 的完整迭代流程如下（Slide 58）：

1. **Trained LLM**：从已充分预训练的大型基础语言模型出发（包含 Embedding 与 $L$ 层 Transformer Block，每层含 LayerNorm、Attention、MLP）；
2. **Estimate importance**：基于校准数据评估各结构粒度（Embedding 隐藏维度 `Emb1..4`、Attention 多头 `Head1..4`、MLP 中间通道 `CH1..4` 及整层深度 `Layer 1..L`）的重要性得分；
3. **Rank**：在各维度内按重要性从高到低排序；
4. **Trim**：截断裁剪低重要性通道、注意力头、嵌入维度与层，得到紧凑学生架构；
5. **Distillation（重训练恢复）**：以原始未剪枝模型作为教师、裁剪后模型作为学生，联合匹配**输出 Logits 与多层中间特征**，具体包含五项损失：
   - **Embedding Output Loss**（词嵌入输出对齐）
   - **MLP Input Loss**（MLP 输入特征对齐）
   - **ENC Block Output Loss**（Transformer 块输出对齐）
   - **LM Head Loss**（语言模型头特征对齐）
   - **Logit Loss**（最终词表输出 Logits 分布蒸馏）

---

## 五、网络增强（Network Augmentation, NetAug，Slides 59–80）

### 5.1 传统正则化为何在微小模型上适得其反？（Slides 60–69）

在传统深度学习训练中，为防止模型过拟合，业界广泛采用两类技术：

1. **数据增强（Data Augmentation，Slides 60–63）**：如 Cutout [DeVries et al., arXiv 2017]、Mixup [Zhang et al., ICLR 2018]、AutoAugment [Cubuk et al., CVPR 2019]；
2. **随机失活（Dropout 系列，Slides 64–66）**：如标准神经元 Dropout、通道级 SpatialDropout [Tompson et al., CVPR 2015]、以及针对卷积特征图空间相关性设计的连续区块丢弃 DropBlock [Ghiasi et al., NeurIPS 2018]。

![Lecture 9 Slide 66：传统防过拟合正则化方法对比——数据增强、标准 Dropout、SpatialDropout 与 DropBlock 示意图](/assets/images/lec09_s66.png)

然而，对比大模型（ResNet50，4.1G MACs）与微小模型（MobileNetV2-Tiny，23.5M MACs）在 ImageNet 上的表现可以发现截然相反的现象（Slides 67–69）：

- **在 ResNet50（4.1G MACs）上**：Baseline Top-1 准确率约 $76.8\%$，引入 Mixup（约 $77.9\%$）、AutoAugment（约 $77.6\%$）、DropBlock（约 $78.3\%$）均带来显著提升；
- **在 MobileNetV2-Tiny（23.5M MACs）上**：Baseline Top-1 准确率约 $52.4\%$，引入 Mixup（约 $51.7\%$）、AutoAugment（约 $51.0\%$）、DropBlock（约 $48.6\%$）**全部导致精度大幅下跌**！

**根本原因（Slide 69）**：微小神经网络本就**缺乏模型容量（Lacks Capacity）**、处于严重欠拟合状态。Dropout 会进一步削弱网络有效容量，强数据增强则会让本就容量捉襟见肘的小模型更难以拟合数据分布。

### 5.2 NetAug 核心思想与训练过程（Slides 70–75）

代表工作：*Network Augmentation for Tiny Deep Learning* [Cai et al., ICLR 2022]。

![Lecture 9 Slide 70：网络增强（NetAug）直觉与 ImageNet Top-1 准确率对比——在 ResNet50 与 MobileNetV2-Tiny 上传统正则化与 NetAug 呈现相反趋势](/assets/images/lec09_s70.png)

既然传统正则化（如 Dropout）通过“在训练时随机缩小网络”来对抗大模型的过拟合，**网络增强（NetAug）则反其道而行之：在训练阶段动态地“放大/拓宽”微小网络以注入额外的辅助监督（Extra Supervision）**，缓解欠拟合；而在推理部署阶段完全移除增强部分，**不增加任何推理计算量与显存开销**。

**NetAug 训练流程（Slides 71–75）**：

1. **构建基础与增强超网**：将待训练的微小目标模型权重记为 $W_{\mathrm{base}}$，在其外围扩充额外通道/宽度构建更大的增强模型 $[W_{\mathrm{base}}, W_{\mathrm{aug}}]$（其中目标微小模型作为共享权重的子网嵌入其中）；
2. **联合目标函数**：
   $$\mathcal{L}_{\mathrm{aug}} = \underbrace{\mathcal{L}(W_{\mathrm{base}})}_{\text{base supervision（基础监督）}} + \alpha \underbrace{\mathcal{L}\big([W_{\mathrm{base}}, W_{\mathrm{aug}}]\big)}_{\text{auxiliary supervision（辅助监督）}}$$
3. **迭代更新（Step 1, Step 2, Step 3…）**：在每一个训练步中：
   - 独立运行基础微小模型 $W_{\mathrm{base}}$，反向传播获得基础梯度 $g_{\mathrm{base}}$；
   - 随机采样一种增强配置构建增强模型 $[W_{\mathrm{base}}, W_{\mathrm{aug}}]$，前向与反向传播获得辅助梯度 $g_{\mathrm{aug}}$；
   - 合并两部分梯度更新共享权重 $W_{\mathrm{base}}$（同时更新对应的 $W_{\mathrm{aug}}$）。随着迭代推进，微小模型不断在多样化的更大网络上下文中充当核心子网，从而学到更强泛化与表征能力。

### 5.3 学习曲线与全面实验结果（Slides 76–80）

#### （1）大模型 vs 微小模型的学习曲线对比（Slides 76–77）

| 模型 | 训练集 Top-1 变化（NetAug vs Baseline） | 验证集 Top-1 变化（NetAug vs Baseline） | 现象解读 |
| :--- | :---: | :---: | :--- |
| **MobileNetV2-Tiny（微小模型）** | **$+1.3\%$** | **$+1.6\%$** | 训练与验证精度双双提升，有效缓解欠拟合 |
| **ResNet50（大型模型）** | $+1.6\%$ | **$-0.3\%$** | 大模型容量已足够，NetAug 提升了训练拟合度却加剧了过拟合 |

#### （2）与知识蒸馏的正交性（Slide 78）

在 ImageNet 上对 4 种典型的端侧微小模型（MobileNetV2-Tiny、MobileNetV2 `w0.35, r160`、MobileNetV3 `w0.35, r160`、ProxylessNAS `w0.35, r160`）进行对比测试（准确率分布于 50%–65% 区间）：

- 单独使用 **KD** 或单独使用 **NetAug** 均能稳定超越 Baseline；
- 将两者结合（**NetAug + KD**）在全部四种模型上均取得最高精度，证明 **NetAug 与知识蒸馏是正交（Orthogonal）且互补的**。

#### （3）下游迁移学习性能（Slide 79）

在 ImageNet 上取得相近精度提升的前提下，比较 **KD**、**4× Training Epochs** 与 **NetAug** 迁移至 5 个下游视觉数据集时相对 Baseline 的准确率变化（%）：

| 下游数据集 | NetAug 优势结论（Slide 79 实测柱状图数据点） |
| :--- | :--- |
| **ImageNet（上游预训练）** | KD、4× Training Epochs、NetAug 均提供正向增益，三者上游精度接近 |
| **Food101 / Flowers102 / Cars / Pets / Pascal VOC** | NetAug 在全部下游任务上保持显著正向迁移（最高达 $+2.9\%$，各数据集增益涵盖 $+2.0\%, +1.6\%, +1.5\%, +1.0\%, +0.4\%$ 等）；而 KD 与 4× 训练周期在多个下游任务上表现逊色甚至出现负迁移（最低跌至 $-2.2\%$ 与 $-1.1\%$） |

**核心结论**：尽管 NetAug、KD 与 4× 训练周期在 ImageNet 上的精度相近，但 **NetAug 带来了显著更优的迁移学习性能**。

#### （4）迁移至目标检测（Slide 80）

将 NetAug 预训练的 MobileNetV2 `w0.35` 骨干网络接入 YOLOv3 检测器：

- **Pascal VOC（AP50 区间 54%–64%，MACs 90M–270M）**：在同等 AP50 精度下，NetAug 相比 Baseline 减少 **41% MACs**；
- **COCO（AP50 区间 22%–26%，MACs 150M–400M）**：在同等 AP50 精度下，NetAug 相比 Baseline 减少 **38% MACs**。

---

## 六、本讲小结与参考文献（Slides 81–84）

### 6.1 本讲小结（Slide 81）

本讲系统介绍了五大核心主题：
1. 什么是知识蒸馏（KD）及其温度平滑软目标原理；
2. 蒸馏中可匹配的六类知识（Logits、权重、特征、注意力梯度、稀疏边界、层间/样本间关系）；
3. 自蒸馏（Born-Again NNs）、在线蒸馏（DML）及其结合（Be Your Own Teacher）；
4. 面向目标检测、语义分割、GAN、NLP 与 LLM/VLM（Minitron / Llama 3.2）的任务定制蒸馏；
5. 专为缓解微小模型欠拟合而设计的网络增强（NetAug）。

> **下讲预告**：第 10 讲将介绍 **MCUNet**——面向 256 KB 级微控制器（Microcontroller）的算法-系统协同设计 TinyML 框架。

### 6.2 参考文献（Slides 82–84）

1. *Network Augmentation for Tiny Deep Learning* [Cai et al., ICLR 2022]
2. *Distilling the Knowledge in a Neural Network* [Hinton et al., NeurIPS Workshops 2014]
3. *Knowledge Distillation: A Survey* [Gou et al., IJCV 2020]
4. *Do Deep Nets Really Need to be Deep?* [Ba and Caruana, NeurIPS 2014]
5. *FitNets: Hints for Thin Deep Nets* [Romero et al., ICLR 2015]
6. *Like What You Like: Knowledge Distill via Neuron Selectivity Transfer* [Huang and Wang, arXiv 2017]
7. *Paying More Attention to Attention: Improving the Performance of Convolutional Neural Networks via Attention Transfer* [Zagoruyko and Komodakis, ICLR 2017]
8. *Paraphrasing Complex Network: Network Compression via Factor Transfer* [Kim et al., NeurIPS 2018]
9. *Knowledge Transfer via Distillation of Activation Boundaries Formed by Hidden Neurons* [Heo et al., AAAI 2019]
10. *A Gift from Knowledge Distillation: Fast Optimization, Network Minimization and Transfer Learning* [Yim et al., CVPR 2017]
11. *Relational Knowledge Distillation* [Park et al., CVPR 2019]
12. *Distillation as a Defense to Adversarial Perturbations against Deep Neural Networks* [Papernot et al., SP 2016]
13. *Born-Again Neural Networks* [Furlanello et al., ICML 2018]
14. *Deep Mutual Learning* [Zhang et al., CVPR 2018]
15. *Knowledge Distillation by On-the-Fly Native Ensemble* [Lan et al., NeurIPS 2018]
16. *Be Your Own Teacher: Improve the Performance of Convolutional Neural Networks via Self Distillation* [Zhang et al., ICCV 2019]
17. *Learning Efficient Object Detection Models with Knowledge Distillation* [Chen et al., NeurIPS 2017]
18. *Localization Distillation for Dense Object Detection* [Zheng et al., CVPR 2022]
19. *Improving Object Detection by Label Assignment Distillation* [Nguyen et al., WACV 2022]
20. *Structured Knowledge Distillation for Semantic Segmentation* [Liu et al., CVPR 2019]
21. *MobileBERT: a Compact Task-Agnostic BERT for Resource-Limited Devices* [Sun et al., ACL 2020]
22. *Improved Regularization of Convolutional Neural Networks with Cutout* [DeVries et al., arXiv 2017]
23. *mixup: Beyond Empirical Risk Minimization* [Zhang et al., ICLR 2018]
24. *AutoAugment: Learning Augmentation Policies from Data* [Cubuk et al., CVPR 2019]
25. *Efficient Object Localization Using Convolutional Networks* [Tompson et al., CVPR 2015]
26. *DropBlock: A regularization method for convolutional networks* [Ghiasi et al., NeurIPS 2018]
