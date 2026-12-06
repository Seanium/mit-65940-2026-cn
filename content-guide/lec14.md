预训练只决定了大语言模型（LLM）知识表征与世界模型的**能力上限**，而真正将基座模型转化为可遵循指令、符合安全偏好、具备多步深度推理与多模态感知能力的可用系统，全部发生在**后训练（Post-Training）**阶段。在 MIT 6.5940 的全栈知识版图中，本讲承接前序课程的量化（Lec 05–06）、知识蒸馏（Lec 09）与 LLM 高效推理部署/投机解码（Lec 12–13），将效率优化视角从“单次前向推理”全面推进至**微调显存账本、强化学习采样瓶颈、多租户适配部署、高分辨率多模态编码以及外部知识检索系统**。

---

## 一、全局定位：现代 LLM 后训练全栈与核心系统瓶颈

理解本讲所有技术演进的最佳方式，是先看清每个阶段在 GPU 硬件（显存容量、HBM 带宽、Tensor Core 算力、集群通信）上遭遇的**第一性瓶颈**：

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        现代 LLM 后训练全栈（Post-Training Stack）                         │
├──────────────────┬────────────────────────┬─────────────────────────┬──────────────────┤
│ 阶段              │ 核心算法/方法           │ 主要系统瓶颈              │ 本讲高效解法       │
├──────────────────┼────────────────────────┼─────────────────────────┼──────────────────┤
│ 1. 指令与领域微调  │ Full SFT               │ AdamW 优化器+梯度显存爆炸 │ BitFit / TinyTL  │
│                  │ PEFT / LoRA / QLoRA    │ 激活显存墙 & 多租户存储   │ LoRA / QLoRA     │
│                  │ Multi-tenant Serving   │ 租户权重切换与带宽搬运    │ BitDelta (1-bit) │
├──────────────────┼────────────────────────┼─────────────────────────┼──────────────────┤
│ 2. 人类偏好对齐   │ RLHF (PPO)             │ 4 模型驻留显存+采样不稳   │ DPO (消除 RM/RL) │
├──────────────────┼────────────────────────┼─────────────────────────┼──────────────────┤
│ 3. 深度推理 RL   │ GRPO (DeepSeek-R1)     │ Rollout 占 85% 耗时       │ TLT 自适应投机解码 │
│                  │ Rule-Based Verifier    │ 长尾 CoT 气泡 & 无损约束  │ Reasoning Distill│
├──────────────────┼────────────────────────┼─────────────────────────┼──────────────────┤
│ 4. 能力与模态拓展 │ VILA / InternVL/CogAgent│ 高分视觉 Token 平方复杂度 │ Tiling / X-Attn  │
│                  │ VILA-U                 │ 离散视觉理解/生成割裂     │ Unified RVQ Tower│
│                  │ ICL / CoT / RAG        │ 参数记忆幻觉与更新代价    │ 解耦向量检索流水线 │
└──────────────────┴────────────────────────┴─────────────────────────┴──────────────────┘
```

<div class="callout" markdown="1">
**核心工程视角**：预训练阶段追求的是海量 token 吞吐下的 **MFU（模型算力利用率）**；而后训练阶段的特征截然不同——**PEFT 微调是“显存容量受限（Memory-Capacity Bound）”**，**推理 RL 的 Rollout 是“HBM 带宽受限 + 长尾同步受限（Memory-Bandwidth & Straggler Bound）”**，**多租户服务是“存储与权重加载带宽受限”**。只有对准正确的硬件瓶颈，才能理解每项算法创新为何有效。
</div>

---

## 二、SFT / PEFT / LoRA / QLoRA / BitDelta 显存账本与硬件推导

### 2.1 反向传播计算图真相：为什么“参数少”不等于“激活显存小”？

许多工程师初次接触 PEFT 时会混淆**可训练参数量**与**反向传播激活显存**。让我们从单层线性变换 $Y = XW + b$（其中 $X \in \mathbb{R}^{B \times L \times d_{\text{in}}}$，$W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$，$b \in \mathbb{R}^{d_{\text{out}}}$）的链式法则出发，看清 GPU 显存中究竟必须缓存什么张量：

$$\frac{\partial \mathcal{L}}{\partial W} = X^\top \frac{\partial \mathcal{L}}{\partial Y}, \qquad \frac{\partial \mathcal{L}}{\partial b} = \sum_{B, L} \frac{\partial \mathcal{L}}{\partial Y}, \qquad \frac{\partial \mathcal{L}}{\partial X} = \frac{\partial \mathcal{L}}{\partial Y} W^\top$$

观察这三个偏导公式，立刻得到两条极其深刻的硬件推论：

1. **BitFit 与 TinyTL 为什么能大幅削减端侧激活显存？**
   - 当冻结 $W$ 仅更新偏置 $b$ 时，计算 $\frac{\partial \mathcal{L}}{\partial b}$ **不需要保留输入激活张量 $X$**！在以 ReLU/线性层为主的端侧 CNN（如 MobileNetV2 的 Inverted Bottleneck，中间通道先用 $1\times 1$ 卷积膨胀 $6\times$ 至 $6C$）中，省去对主干 $W$ 求梯度，就省去了缓存庞大的 $6C \times R \times R$ 高维特征图。
   - 但纯 BitFit 自由度太低，因此 **TinyTL** 在冻结主干旁路增加轻量残差模块（`Downsample -> Group Conv -> 1×1 Conv -> Upsample`），刻意把旁路特征图分辨率降为 $0.5R$ 且不膨胀通道（维持 $C$ 而非 $6C$），使得单层需要缓存的激活显存缩减为原来的 $\frac{C \cdot (0.5R)^2}{6C \cdot R^2} = \frac{1}{24}$！
2. **LoRA 为什么能省 95%+ 的优化器显存，却不能直接免除激活显存？**
   - LoRA 在冻结权重 $W$ 旁并联低秩分支 $Y = XW + \frac{\alpha}{r} X A B$（$A \in \mathbb{R}^{d_{\text{in}} \times r}, B \in \mathbb{R}^{r \times d_{\text{out}}}$）。
   - 虽然不需要算 $\frac{\partial \mathcal{L}}{\partial W}$，但为了计算浅层 LoRA 参数的梯度 $\frac{\partial \mathcal{L}}{\partial A_l} = X_l^\top (\frac{\partial \mathcal{L}}{\partial Y_l} B_l^\top)$，反向传播仍必须一路穿过所有 Transformer 层（经过非线性 SwiGLU、LayerNorm、Softmax 与冻结 $W$ 的反向转置乘 $\frac{\partial \mathcal{L}}{\partial Y} W^\top$），因此**每层输入 $X_l$（或经梯度检查点 Activation Checkpointing 逐层重算的边界激活）依然需要占据显存**。

### 2.2 精确显存账本对比：Full SFT vs LoRA vs QLoRA（7B & 70B 实算）

假设使用标准的 **BF16 混合精度 + FP32 主权重 + AdamW 优化器** 训练模型（设模型参数量为 $\Phi$，例如 7B 或 70B）：

- **Full SFT（全量微调）每参数静态显存分解**：
  - BF16 模型权重：$2\Phi$ 字节
  - BF16 梯度：$2\Phi$ 字节
  - FP32 主权重副本（Master Weights，防小更新下溢）：$4\Phi$ 字节
  - AdamW 一阶动量 $m$（FP32）：$4\Phi$ 字节
  - AdamW 二阶动量 $v$（FP32）：$4\Phi$ 字节
  - **静态合计**：$16\Phi$ 字节（7B 模型即需 **112 GB**，70B 模型高达 **1,120 GB**，还不算激活值！）
- **LoRA（BF16 主干，全线性层注入 rank $r=16$，可训练参数占比约 $\rho \approx 0.6\%$）**：
  - 冻结 BF16 基座权重：$2\Phi$ 字节
  - 可训练 LoRA 参数（权重 + 梯度 + FP32 Master + AdamW $m,v$）：$16 \rho \Phi \approx 0.096\Phi$ 字节
  - **静态合计**：约 $2.1\Phi$ 字节（7B 模型仅需 **14.7 GB**，70B 仍需 **147 GB**，单张 80GB H100 仍放不下 70B）
- **QLoRA（NF4 4-bit 主干 + Double Quantization + Paged AdamW）**：
  - 冻结基座权重：仅占 **$4.127\text{ bit/param} \approx 0.516\Phi$ 字节**（下节精确推导）
  - LoRA 适配器 + 优化器状态：$0.096\Phi$ 字节（峰值可自动 Page 到 CPU DRAM）
  - **静态合计**：约 **$0.61\Phi$ 字节**（7B 模型仅 **4.3 GB**，70B 模型仅 **42.8 GB** —— 首次让 70B 级模型能在**单张 48GB RTX A6000/L40S 甚至单张 80GB A100/H100** 上微调！）

| 方法 | 基座权重精度 | 可训练参数占比 | 7B 静态显存 | 70B 静态显存 | 推理部署延迟开销 | 多任务（1000 租户）增量存储 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Full SFT** | BF16 + FP32 Master | 100% | ~112 GB | ~1,120 GB | $0$（原生结构） | ~14 TB（7B FP16） |
| **BitFit** | BF16（冻结） | ~0.09% | ~14.1 GB | ~141 GB | $0$（原位更新 bias） | ~13 GB（7B） |
| **Adapter** | BF16（冻结） | ~0.5%–2% | ~14.5 GB | ~145 GB | **有串行额外延迟** | ~14 GB（7B） |
| **LoRA ($r=16$)** | BF16（冻结） | ~0.6% | ~14.7 GB | ~147 GB | **$0$（$W' = W+AB$ 合并）** | ~84 GB（7B BF16） |
| **QLoRA (NF4)** | 4-bit NF4（冻结） | ~0.6% | **~4.3 GB** | **~42.8 GB** | 推理需反量化或合并至 FP16 | ~84 GB（仅存 LoRA） |
| **BitDelta (部署)** | FP16/INT4 基座共享 | 1-bit $\Delta W$ + per-tensor $\alpha$ | 推理主干 14 GB + **0.88 GB/租户** | 推理主干 140 GB + **8.75 GB/租户** | 极低（Fused Binary GEMM） | ~875 GB（全量 1-bit 表达力） |

> **工程辨析（Adapter vs LoRA vs BitDelta）**：Adapter 因瓶颈模块内部含非线性激活 $\sigma(\cdot)$，无法合并进线性层，导致推理期必须多走两步小矩阵乘法与显存读写，实测显著增加小 batch 推理延迟；LoRA 去掉了非线性激活，使单租户部署时可直接算 $W' = W + \frac{\alpha}{r}AB$ 做到**零延迟开销**；但当服务端需要**同批次混合服务上百个不同微调模型（Multi-tenant Serving）**时，无法将百份 LoRA 全部合并进单一基座，此时 **BitDelta** 通过保留满秩（Full-Rank）但仅占 1-bit 的 $\operatorname{Sign}(\Delta W)$ 与融合二值 GEMM 核，实现了比 LoRA 更强的表达力保真度与极高的多租户并发吞吐。

### 2.3 QLoRA 两大数学基石：NF4 信息论最优量化与 Double Quantization

#### 1. 为什么 NF4（NormalFloat 4-bit）优于均匀 INT4 和标准 FP4？

预训练好的 LLM 权重在每个分组（Block Size $B_1 = 64$）内高度服从零均值正态分布 $w \sim \mathcal{N}(0, \sigma^2)$。均匀量化（INT4）在尾部稀疏区域浪费了大量码字，而标准 FP4 则按 $2^e$ 指数间隔划分，并不匹配高斯分布的概率密度。

QLoRA 利用**分位点量化（Quantile Quantization）**，令每个量化区间包含完全相等的理论概率质量（信息论上最小化期望量化失真）：

$$q_i = \frac{1}{2} \left( \Phi^{-1}\left(\frac{i}{2^k + 1}\right) + \Phi^{-1}\left(\frac{i+1}{2^k + 1}\right) \right)$$

其中 $\Phi^{-1}$ 是标准正态分布的逆累积分布函数（Quantile Function）。为确保数字 `0.0` 能被无误差精确表示（避免零权重或 Padding 引入偏置），NF4 将 16 个离散值设计为非对称分布：
- 负半轴取 $2^{k-1} - 1 = 7$ 个分位点，归一化至 $[-1, 0)$；
- 正半轴取 $2^{k-1} = 8$ 个分位点，归一化至 $(0, 1]$；
- 合并共用的精确零点 `0.0`，去掉重复零点后正好构成讲义 Slide 41 给出的全部 **16 个精确码值**。

#### 2. Double Quantization（双重量化）比特账本精确推导

在逐块量化（Block-wise Quantization，块大小 $B_1 = 64$）中，每 64 个权重需要共享一个 FP32（32-bit）的绝对最大值缩放因子 $c_2^{\text{FP32}}$：
- **单级量化开销**：每个权重额外背负 $\frac{32}{64} = 0.50\text{ bit}$，总均摊位宽为 **$4.50\text{ bit/param}$**。
- **双重量化开销**：将上述 FP32 缩放因子看作新张量，再按块大小 $B_2 = 256$ 执行 **FP8（8-bit）量化**，每 256 个一级缩放因子共享一个 FP32 二级缩放因子。此时每个权重均摊的真实比特数为：
  $$\text{Bits}_{\text{DQ}} = 4 + \frac{8}{64} + \frac{32}{64 \times 256} = 4 + 0.125 + 0.001953 \approx \mathbf{4.127\text{ bits/param}}$$
  仅此一项改动，就将 70B 模型的量化常数显存从 $4.38\text{ GB}$ 压降至 $1.11\text{ GB}$，白白省下 **3.27 GB** 宝贵显存！

### 2.4 BitDelta 融合二值 GEMM 与多租户服务架构

对于基于同一基座 $W_{\text{base}}$ 微调得到的 $M$ 个租户模型 $W_m = W_{\text{base}} + \Delta W_m$，BitDelta 将增量近似为：

$$\Delta W_m \approx \alpha_m \odot \operatorname{Sign}(\Delta W_m), \qquad \operatorname{Sign}(\Delta W_m) \in \{-1, +1\}^{d_{\text{in}} \times d_{\text{out}}}$$

其中 $\alpha_m$ 是每个权重张量仅需一个 FP16 标量的缩放因子（通过极少量校准步在蒸馏损失下微调 $\alpha_m$）。在批处理推理时，输出拆分为共享项与租户项：

$$Y_m = \underbrace{X_m W_{\text{base}}}_{\text{所有租户合并为大 Batch GEMM}} + \underbrace{\alpha_m \cdot \big(X_m \cdot \operatorname{Sign}(\Delta W_m)\big)}_{\text{Fused Binary GEMM Kernel}}$$

在 CUDA Kernel 层面，将 32 个 1-bit 符号位打包进一个 `uint32_t` 寄存器加载，在片上寄存器内通过位掩码/位运算即时展开为 $\pm 1$ 并与 $X_m$ 做乘加累加（FMA），**彻底避免将反量化后的 FP16 $\Delta W_m$ 写回 HBM**，使每个额外租户的显存带宽开销仅为基座权重的 $\frac{1}{16}$！

---

## 三、偏好对齐与推理 RL 的数学推导与系统瓶颈（RLHF / DPO / GRPO / TLT）

### 3.1 从 RLHF 一步步推导出 DPO 损失与梯度机制

很多读者只记住了 DPO 公式，却不明白为什么“语言模型本身秘密地是一个奖励模型”。下面给出完整闭式推导：

**第一步：求解带 KL 约束的 RLHF 闭式最优策略。**
将 RLHF 目标函数改写为最小化反向 KL 散度形式：

$$\max_{\pi} \mathbb{E}_{y \sim \pi(\cdot|x)} \left[ r(x,y) - \beta \log \frac{\pi(y|x)}{\pi_{\text{ref}}(y|x)} \right] = -\beta \, \min_{\pi} \mathbb{E}_{y \sim \pi(\cdot|x)} \left[ \log \frac{\pi(y|x)}{\frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\!\left(\frac{1}{\beta} r(x,y)\right)} - \log Z(x) \right]$$

其中配分函数（归一化常数）$Z(x) = \sum_y \pi_{\text{ref}}(y|x) \exp\!\left(\frac{1}{\beta} r(x,y)\right)$ 与策略 $\pi$ 无关。由于 KL 散度非负且当且仅当两个分布完全相等时取最小值 0，唯一全局最优策略必为：

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x,y)\right)$$

**第二步：反解隐式奖励函数（重参数化技巧）。**
对上式两边取对数并整理，将真实奖励 $r(x,y)$ 表达为最优策略与参考策略的对数概率比：

$$r(x,y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

**第三步：代入 Bradley-Terry 偏好模型，消去难计算的配分函数 $Z(x)$！**
对于同一个提示词 $x$ 下的胜出回复 $y_w$ 与落败回复 $y_l$，二者差值中的 $\beta \log Z(x)$ 项**精确抵消**：

$$r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$$

直接将 $\pi^*$ 替换为参数化策略 $\pi_\theta$，代入最大似然目标即得 DPO 损失函数：

$$\mathcal{L}_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

**第四步：解析 DPO 梯度的工程直觉。**
令隐式奖励 $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}$，对 $\theta$ 求导可得：

$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta \, \mathbb{E}_{(x, y_w, y_l)} \Big[ \underbrace{\sigma\big(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\big)}_{\text{动态错误加权系数 } \in (0, 1)} \Big( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \Big) \Big]$$

- 当模型对偏好排序判断错误（即 $\hat{r}_\theta(x, y_l) > \hat{r}_\theta(x, y_w)$）时，权重系数趋近于 $1$，产生强劲梯度拉高 $y_w$ 概率、压低 $y_l$ 概率；
- 当模型已经拉开了足够大的偏好间隔时，权重系数自动衰减至 $0$，防止过度优化导致语言退化。

### 3.2 PPO vs DPO vs GRPO：算法目标与系统开销全景对比

在 DeepSeekMath / DeepSeek-R1 中，**GRPO（Group Relative Policy Optimization）** 针对数学/代码等可验证推理任务，彻底移除了 PPO 中与策略模型同规模的 Critic（Value）网络，改用对同一题目采样的 $G$ 条回复 $\{o_1, \dots, o_G\}$ 计算组内相对优势 $A_i = \frac{r_i - \operatorname{mean}(r_{1:G})}{\operatorname{std}(r_{1:G}) + \epsilon}$，完整裁剪优化目标为：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q \sim P(Q),\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min \left( \rho_{i,t} A_i,\, \operatorname{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon) A_i \right) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}}) \right) \right]$$

其中 $\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$，KL 散度采用保证非负的无偏 Schulman 估计子 $\mathbb{D}_{\text{KL}} = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1$。

| 维度 | RLHF (PPO) | DPO | GRPO (DeepSeek-R1) |
| :--- | :--- | :--- | :--- |
| **在线驻留大模型数** | **4 个**（Actor + Critic + Ref + RM） | **1–2 个**（Ref 可离线预计算） | **2 个**（Actor + Ref；规则奖励无 RM） |
| **优势函数估计方式** | 独立 Critic 网络 + GAE | 无需优势函数（隐式奖励差） | 同 Prompt 组内 $G$ 条轨迹奖励标准化 |
| **数据分布类型** | On-Policy（在线采样） | Off-Policy（静态偏好数据集） | On-Policy（在线多路 Rollout） |
| **Reward Hacking 风险** | 高（易攻破神经网络 RM） | 中（易在 OOD 区域分布偏移） | **低**（规则/符号/单测确定性验证） |
| **主要系统瓶颈** | 显存爆炸 + 多模型调度复杂 | 静态数据上限（无法自我探索） | **长尾 Rollout 解码占 85% 耗时** |

### 3.3 Reasoning RL 四大系统级瓶颈与 TLT 无损加速剖析

当你真正把 GRPO 跑在 64 卡或千卡集群上训练推理模型时，会立刻遭遇四大系统墙：

#### 瓶颈一：Rollout 长尾分布引发的 GPU 空转气泡（Straggler Problem）

在数学/编程深度推理中，同批 64 道题采样的回复长度服从极端的重尾分布：大部分轨迹在 1K–2K token 就结束，但少数复杂题或触发反复自我反思的轨迹会一路生成到 16K–32K token。由于解码阶段是 **Memory-Bandwidth Bound**，且同步 RL 必须等最慢的 Worker（Straggler）完成整条长尾后才能进入 Inference & Training 阶段，导致 **Rollout 占据高达 85% 的单步墙钟时间**，大量 GPU 处于空转气泡：

```text
【Vanilla 同步 GRPO：长尾序列导致严重空闲气泡】
Worker 1 (16K CoT): ███████████████████████████████████████ | Inf&Train | Next Step...
Worker 2 ( 2K CoT): ██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | Inf&Train | Next Step...
Worker 3 ( 3K CoT): █████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | Inf&Train | Next Step...
Worker 4 ( 1K CoT): ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | Inf&Train | Next Step...
                          └────── 高达 70%–85% GPU Idle ──────┘

【TLT (ASPLOS 2026)：利用空闲窗口在线训练自适应草稿模型 + 投机解码压缩长尾】
Worker 1 (SpecGen): ██████████████████ | Inf&Train | Next Step...   (端到端 1.7×–2.1× 加速)
Worker 2..4       : █████ | Train Drafter (轻量在线对齐) | Inf&Train | Next Step...
```

#### 瓶颈二：为什么 Rollout 必须严格“无损加速”？（TLT 的数学约束）

为什么不能直接用 Lecture 13 的 AWQ W4A16 或激进 KV 裁剪来给 Rollout 提速？

因为 GRPO / PPO 依赖重要性采样比率 $\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid \cdot)}{\pi_{\text{rollout}}(o_{i,t} \mid \cdot)}$。如果在 Rollout 时用了有损量化导致实际采样分布 $q(y|x) \neq \pi_{\theta_{\text{old}}}(y|x)$，即便单 token 概率误差只有 $1\%$，在 $T = 8192$ 步的长思维链上，整条轨迹的累积概率比 $\prod_{t=1}^T \frac{p_t}{q_t}$ 也会剧烈发散，导致策略梯度方差爆炸、重要性裁剪大面积失效，最终训崩模型！

**TLT（Adaptive Speculative Decoding）** 巧妙破局：
1. **数学严格无损**：草稿模型（Drafter）连续提出 $K$ 个草稿 token 后，由目标策略模型 $\pi_\theta$ 一次前向并行校验，按接受概率 $\min\!\left(1, \frac{p(x)}{q(x)}\right)$ 接收，并在拒绝位置从残差分布 $\operatorname{norm}(\max(0, p - q))$ 重采样。如 Lec 13 所证，该过程在数学上保证输出分布与纯目标模型采样**完全同分布（Exact Lossless）**。
2. **自适应在线训练草稿模型**：RL 训练过程中策略 $\pi_\theta$ 持续漂移，静态草稿模型的接受率会随步数下滑；TLT 直接复用 Rollout 产生的最新轨迹与原本空闲的算力窗口，在线微调轻量 Drafter，确保接受率长期维持高位，最终在端到端对比 VeRL 实现 **1.7×–2.1×** 加速。

#### 瓶颈三：Verifier（验证器）延迟与长尾阻塞

规则奖励看似“零 GPU 成本”，但在大规模工程落地中却隐藏着 CPU 侧瓶颈：
- **数学符号验证**：用 `SymPy` 等价性化简高次根式或三角函数表达式时，个别畸形生成字符串可能触发指数级符号化简超时，必须设置严格进程级超时熔断（Timeout Kill）与多进程异步验证池；
- **代码沙箱验证**：算法题需编译并运行数十组单元测试，需隔离容器/沙箱并发调度，否则 CPU 沙箱队列将成为新的同步阻塞点。

#### 瓶颈四：推理引擎与训练引擎的参数重排（Weight Resharding）

现代高效 RL 框架（如 VeRL、OpenRLHF）通常在 Rollout 阶段使用高吞吐推理引擎（vLLM / SGLang，常采用 TP + Continuous Batching + PagedAttention），而在 Training 阶段使用分布式训练引擎（FSDP / Megatron-LM，采用 ZeRO 参数分片 + PP/TP）。每完成一次梯度更新，都必须将 FSDP/Megatron 分片格式的新权重通过 `AllGather` + 重排转换，再经 NVLink/NCCL 广播同步至推理引擎：
- **共置架构（Colocated）**：同一批 GPU 交替跑 Rollout 与 Train，省卡但存在切换时的 KV Cache 清空与权重重载开销；
- **分离架构（Disaggregated / Async RL）**：专卡跑 Rollout、专卡跑 Train，可彻底重叠流水线，但需小心控制“策略滞后（Off-policy Staleness）”的步数上限。

---

## 四、高效对齐与推理蒸馏（Efficient Alignment & Distillation）

将本讲的推理强化学习与 Lecture 09 的**知识蒸馏（Knowledge Distillation）**结合起来，构成了当前中小参数推理模型落地最具性价比的工程范式（DeepSeek-R1 系列的核心实践验证了这一点）：

1. **为什么 1.5B–7B 小模型直接跑纯 GRPO 往往不如做长 CoT 蒸馏？**
   - 纯 RL 的学习信号依赖“在 $G$ 次 Rollout 中至少采样出若干条正确答案”。对于难题（如 AIME），小模型基座自身探索到正确推理链的概率极低，组内 $G$ 条轨迹经常全军覆没（$R = [0, 0, \dots, 0]$），导致组内均值与方差皆为 0，**优势值全为 0、有效梯度彻底消失**。
   - 相反，先用超大教师模型（如 671B R1）经大规模 RL 涌现出包含自我反思、回溯验证的高质量长思维链，再通过验证器过滤出正确轨迹，对 7B/14B/32B 学生模型执行 **SFT 轨迹蒸馏（Off-policy Reasoning Distillation）**，能以不到纯 RL $1\%$ 的算力开销，直接将小模型的数学与代码推理能力拉升至远超纯 RL 的水平。
2. **离线轨迹蒸馏 vs 在线策略蒸馏（On-Policy Distillation）**：
   - **离线轨迹 SFT 蒸馏（Forward KL）**：学生模型拟合教师生成的验证通过轨迹，训练极简稳定，但存在暴露偏差（Exposure Bias）——学生推理时一旦走偏一步，可能落入训练集未覆盖的分布；
   - **在线策略蒸馏（On-Policy KD / Reverse KL）**：让学生自己执行 Rollout 生成轨迹，再由冻结教师模型对学生轨迹逐 token 打分给出软目标 Logits 监督（类似 Lec 09 的温度缩放 KL 蒸馏，但分布采样自学生策略 $\pi_{\text{student}}$），将“高效对齐”与“能力迁移”合二为一，随后再辅以少量轻量级 GRPO 即可激发小模型的进一步上限。

<div class="callout" markdown="1">
**后训练路径选型决策树**：
- 若目标为**风格/格式/领域知识注入**且算力有限 $\rightarrow$ **QLoRA / LoRA + 高质量 SFT**；
- 若目标为**通用人类对话偏好对齐**且已有成对偏好数据 $\rightarrow$ **DPO**（离线预计算 $\pi_{\text{ref}}$ logprobs，单模型训练）；
- 若目标为**构建前沿超大规模推理模型** $\rightarrow$ **GRPO + 规则验证器 + TLT 自适应投机解码**；
- 若目标为**端侧/中低算力部署强推理小模型（$\le 32\text{B}$）** $\rightarrow$ **大模型验证轨迹 SFT 蒸馏 + 轻量 On-Policy 蒸馏 / GRPO 微调**。
</div>

---

## 五、多模态大语言模型（VILA / 高分 ViT / VILA-U）系统剖析

### 5.1 VILA 训练配方为什么能涌现多模态 ICL 与世界知识？

![VILA 视觉语言模型在真实场景中的问答示例：高速公路飞椅异常检测、城市路口红灯与斑马线通行安全判断、汽修车间举升车辆与车下人员计数（Slide 48）](/assets/images/lec14_s48.png)

VILA（CVPR 2024）揭示了一个极易被忽视的架构级规律：许多早期 VLM（如初代 LLaVA）仅在预训练阶段训练投影器而**全程冻结 LLM**，结果虽然零样本图文描述指标尚可，却彻底丧失了多图上下文学习能力。

![VILA 的世界知识视觉上下文学习示例：以 Google、Microsoft、Apple 标志及描述作为上下文，面对 NVIDIA 标志准确预测其以 GPU 闻名（Slide 55）](/assets/images/lec14_s55.png)

从信息流与优化视角看，VILA 四大发现背后的本质原因是：
- **解冻 LLM + 交错图文数据（Interleaved Data）**：单图图文对（Image-Text Pair）只教会模型“看单图说话”；只有将多张图片与段落文字自然交错排列，并**解冻 LLM 的自注意力投影矩阵**，模型内部才会形成跨图像块的 Induction Head（归纳头），从而涌现出“Google $\to$ 搜索引擎、Apple $\to$ iPhone/Mac、NVIDIA $\to$ GPU”的视觉上下文推理与跨图 CoT 能力。
- **SFT 阶段重混纯文本指令数据**：多模态微调数据通常指令形态较单一，容易让 LLM 原有的逻辑推理与长文本遵循能力发生灾难性遗忘；重混纯文本 SFT 相当于对语言主干施加任务正则化，不仅保住纯文本基准，还直接反哺复杂视觉推理。

### 5.2 高分辨率 VLM 的计算账本：Tiling（InternVL）vs Cross-Attention（CogAgent）

为什么高分辨率对 OCR、图表理解与 GUI 操作（定位网页按钮）生死攸关？因为低分辨率（如 $224\times 224$）下小字号文本与按钮像素已被模糊成噪点。但直接把高分图片送进标准 ViT 与 LLM 会触发灾难性的**二次复杂度爆炸**。对比讲义给出的两种主流工程路线：

![CogAgent 基于交叉注意力的双 ViT 高分辨率 VLM 架构：轻量化 1120×1120 高分编码器通过每层隐维 1024 的交叉注意力注入冻结的 4096 维原始 VLM 解码器（Slide 61）](/assets/images/lec14_s61.png)

| 架构方案 | 代表模型 | 视觉 Token 流入 LLM 的方式 | 序列长度与 Prefill 复杂度 | 关键优缺点工程权衡 |
| :--- | :--- | :--- | :--- | :--- |
| **动态分块 + 缩略图**（Tiling + Thumbnail） | **InternVL** | 匹配动态长宽比，切为 $N$ 个 $448\times 448$ 图块 + 1 张缩略图，所有视觉 Token 直接拼入 LLM 主序列 | 若每块经 Pixel Shuffle 压至 256 token，6 块+1 缩略图 $= \mathbf{1,792}$ 视觉 tokens，主干自注意力按 $(N_{\text{img}} + N_{\text{txt}})^2$ 增长 | **优**：原生兼容任意现成 LLM，分辨率与长宽比极度灵活；<br>**缺**：图块切分边界存在割裂效应，块数多时 KV Cache 与 Prefill 耗时飙升 |
| **双 ViT + 交叉注意力**（High-Res Cross-Attn） | **CogAgent** | 低分 $224\times 224$ 拼入主序列；轻量化高分 $1120\times 1120$ 特征仅作为交叉注意力（$d=1024$）的 K/V 注入冻结的 4096 维解码器 | 主序列长度极短（仅低分+文本），交叉注意力计算量随高分特征数呈**线性**增长 $O(N_{\text{txt}} \cdot N_{\text{high}})$，且不污染主自注意力 KV 窗口 | **优**：全局整图编码，**无图块边界割裂效应**，极适合 GUI 坐标定位；<br>**缺**：必须大规模训练跨层交叉注意力模块，且高分 ViT 分辨率固化不够灵活 |

### 5.3 VILA-U：残差量化（RVQ）如何打通“理解”与“生成”的任督二脉？

![VILA-U 统一自回归模型的多样化图像生成实测结果：涵盖写实摄影、油画、超现实材质、自然风光、微距肖像与动漫风格等 10 组文本到图像生成样例（Slide 67）](/assets/images/lec14_s67.png)

在 VILA-U 之前，统一多模态自回归模型长期面临一个两难死结：
- 用 CLIP/SigLIP 提取的**连续视觉特征**做理解极强，但因为不是离散 Token，无法直接套用自回归交叉熵（Next-Token Prediction）来生成图像；
- 用传统 VQ-VAE/VQGAN 提取的**离散视觉 Token** 可以做图像生成，但单层码本（例如 $K=8192$）主要为像素重建服务、缺乏高层文本语义对齐，导致理解精度惨不忍睹。

**VILA-U 的 Unified Vision Tower** 通过两项协同设计打破了这一魔咒：
1. **双目标联合对齐**：冻结预训练文本编码器，同时对离散视觉表示施加**图文对比损失（Contrastive Loss）**与**像素重建损失（Reconstruction Loss）**，强迫同一套离散视觉 Token 既携带高层语义（可理解），又保留底层纹理（可还原）。
2. **残差量化（Residual Quantization, RVQ）**：用 $D$ 层级联码本依次量化前一层剩下的残差向量：
   $$\hat{z} = \sum_{d=1}^{D} e_{c_d}^{(d)}, \qquad r_d = r_{d-1} - e_{c_{d-1}}^{(d-1)}$$
   相比单层码本的 $K$ 种状态，$D$ 层残差量化在保持每个子码本规模可控（不发生码本坍塌）的前提下，将有效表征空间指数级放大至 **$K^D$**！这使得 VILA-U 成为首个用离散视觉 Token 在图像与视频理解基准上追平连续特征 VLM 的统一自回归模型。

---

## 六、提示工程与 RAG 的系统延迟与知识更新成本剖析

![检索增强生成（RAG）的动机与基本范式：左侧展示参数化记忆的论文归属幻觉，右侧展示知识截止导致的过时回答，底部展示“提问→检索器与文档库→相关段落→阅读器生成答案”的经典流程（Slide 85）](/assets/images/lec14_s85.png)

从系统架构视角审视，**Prompt Engineering（ICL / CoT）与 RAG 是“零权重修改（Weight-Free）”的后训练能力补齐方案**，与 SFT/PEFT 形成互补：

- **参数化知识（SFT / 持续预训练）vs 非参数化知识（RAG）**：
  - 将实时变动的新事实（如公司高管变更、私有企业文档、最新法律条文）写入参数需要重新准备语料、微调权重、回归测试安全护栏，更新周期以天/周计，且容易引发灾难性遗忘与长尾事实幻觉（如 Slide 85 将《Attention Is All You Need》误归给 Hinton）；
  - **RAG** 将知识存储在外部向量数据库，知识更新退化为毫秒级的“文档切块 $\to$ Embedding 写入索引”增量操作，彻底解决知识截止（Knowledge Cutoff）与出处可溯源问题。
- **标准 RAG 四级流水线的延迟与算力账本**：
  1. **Query Embedding（双塔 Bi-Encoder）**：单次短文本编码耗时极低（1–5 ms，可跑在轻量 CPU/小卡上）；
  2. **ANN 向量召回（HNSW / IVF-PQ）**：从百万至十亿级文档库中检索 Top-50 候选，耗时约 5–20 ms（内存/IO 主导）；
  3. **Cross-Encoder Reranker（可选精排）**：将 Query 与 Top-50 段落拼接做全交叉注意力精排至 Top-5，显著提升召回精度，耗时约 20–60 ms；
  4. **LLM 生成（Prefill + Decode）**：将 Top-5 段落（通常 1K–4K tokens）拼入 Prompt，成为端到端延迟的主要大头（Prefill 几十至数百 ms + Decode 逐 token 输出）。结合 Lecture 15 即将学习的前缀 KV 缓存复用（Prefix Caching），对高频命中文档甚至可提前缓存其 KV 表示进一步压低 TTFT（首字延迟）。

---

## 七、深度推导与硬核自测题

{% details 自测题 1：单张 48GB GPU 微调 70B 模型的 QLoRA 精确显存账本核算 %}
**题目**：现有一张显存为 **48 GB** 的 GPU（如 RTX A6000 / L40S），计划对一个 **70B 参数**的 Transformer 模型（80 层，隐藏维 $d = 8192$）执行微调。采用 **QLoRA**：主干权重量化为 **NF4**，一级块大小 $B_1 = 64$，二级双重量化（Double Quantization）块大小 $B_2 = 256$ 且一级缩放因子存为 FP8；LoRA 注入所有 7 个线性层（$q,k,v,o,gate,up,down$），取秩 $r = 16$，总计可训练参数量约为 $0.21\text{B}$（占基座约 $0.3\%$），采用 FP32 AdamW（带 Paged Optimizer）维护 LoRA 参数状态。请逐项核算：
1. 冻结主干权重（含双重量化常数）占多少 GB？
2. LoRA 权重、梯度及 FP32 优化器状态共占多少 GB？
3. 剩余多少 GB 显存可供前向激活检查点（Activation Checkpointing）与 CUDA 上下文使用？为什么若不用 Double Quantization 与 Gradient Checkpointing 极易 OOM？

**详细解答**：
1. **冻结 NF4 主干 + 双重量化常量**：
   - 每个参数的有效比特数为：
     $$b_{\text{eff}} = 4 + \frac{8}{64} + \frac{32}{64 \times 256} = 4 + 0.125 + 0.001953125 \approx 4.127\text{ bits/param}$$
   - 70B（$70 \times 10^9$）参数总显存为：
     $$\frac{70 \times 10^9 \times 4.127}{8 \times 1024^3} \approx \mathbf{33.63\text{ GiB}} \quad (\text{约 } 36.11\text{ GB 十进制})$$
   - *对比*：若不做双重量化（每 64 参数存一个 FP32 常数，$b_{\text{eff}} = 4.5\text{ bit}$），则占 $36.67\text{ GiB}$（多消耗约 $3.04\text{ GiB}$）。
2. **LoRA 可训练参数与 AdamW 状态**（$\Phi_{\text{LoRA}} = 0.21\text{B}$）：
   - BF16 LoRA 参数：$0.21 \times 2 = 0.42\text{ GB}$
   - BF16 LoRA 梯度：$0.21 \times 2 = 0.42\text{ GB}$
   - FP32 Master + AdamW 一阶/二阶动量：$0.21 \times 12 = 2.52\text{ GB}$
   - 小计：$\mathbf{3.36\text{ GB}}$（约 $3.13\text{ GiB}$；且优化器状态在峰值时可由 Paged Optimizer 自动换出至 CPU RAM）。
3. **剩余显存与 OOM 风险剖析**：
   - 静态权重与优化器总计约 $33.63 + 3.13 = 36.76\text{ GiB}$，48 GB（约 $44.7\text{ GiB}$ 或标称 $48\text{ GiB}$ ECC 后约 $47.5\text{ GiB}$）显卡仅剩约 **8–10 GiB** 余量用于 PyTorch CUDA Context（约 1–1.5 GiB）、临时反量化缓冲（单层 BF16 权重缓冲 < 0.5 GiB）以及前向激活值。
   - 若关闭梯度检查点，80 层、序列长 $L=2048$、$B=1$ 的中间激活（含 Attention + SwiGLU）轻松突破 **15–20 GiB**，必然触发 OOM；开启 Gradient Checkpointing 后仅保留层边界激活（$80 \times 1 \times 2048 \times 8192 \times 2\text{ B} \approx 2.5\text{ GiB}$），再加上 Double Quantization 省下的 3 GiB 与 Paged Optimizer 兜底，最终稳稳跑在单卡 48GB 内！
{% enddetails %}

{% details 自测题 2：GRPO 组内全零奖励（Zero-Variance Group）坍塌与 DPO 离线数据局限分析 %}
**题目**：
1. 在 GRPO（Slide 17）中，某道高难度 AIME 数学题采样了 $G = 8$ 条推理轨迹，经规则验证器打分后全部错误：$R = [0, 0, 0, 0, 0, 0, 0, 0]$；另一道极简单题全部正确：$R = [1, 1, 1, 1, 1, 1, 1, 1]$。请计算这两组样本对应的相对优势 $A_i$，并分析其对策略梯度更新与集群有效算力利用率的影响，以及工程上常见的缓解方案。
2. 为什么在提升复杂多步数学推理上限时，在线 GRPO 往往比静态离线 DPO 更具潜力？

**详细解答**：
1. **GRPO 零方差组坍塌分析**：
   - 无论全 0 还是全 1，组内均值 $\operatorname{mean}(R)$ 分别等于 $0$ 或 $1$，分子 $r_i - \operatorname{mean}(R) \equiv 0$，标准差 $\operatorname{std}(R) = 0$。加入数值稳定项 $\epsilon$ 后，所有轨迹的相对优势严格为 **$A_i = 0$**。
   - **梯度与算力影响**：代入 GRPO 代理目标后，策略梯度项 $\rho_{i,t} A_i$ 完全归零（仅剩下将策略拉回参考模型的 KL 正则项），意味着这两道题花费的 $G=8$ 次长尾 Rollout 算力**完全没有产生任何探索学习信号**！随着训练推进、模型变强（越来越多简单题全对）或题目过难（大量全错），无效样本比例可能高达 40%–60%。
   - **工程缓解方案**：（a）**Dynamic Sampling（动态过采样过滤，如 DAPO）**：持续采样并丢弃准确率 $=0$ 或 $=1$ 的 Prompt 组，直到凑满一个全含有效方差的训练 Batch；（b）**课程学习（Curriculum Learning）**：随模型能力动态剔除过易题、逐步引入中等偏难题；（c）**引入部分过程/格式奖励或增大组大小 $G$** 提升至少命中 1 条正确解的概率。
2. **GRPO vs 静态 DPO 在深度推理上的本质区别**：
   - DPO 依赖预先采集的静态离线数据集 $(x, y_w, y_l)$，模型只能被动拟合既有示范中的“好答案”，无法通过自身探索发现超越标注者的新推理策略，且随 $\pi_\theta$ 偏离数据采集分布易出现分布外（OOD）概率漂移；
   - GRPO 是在线（On-Policy）试错范式，模型持续从自身最新策略采样长思维链并由无误的规则验证器即时反馈，从而能够自发涌现出“反复验算、自我纠错、延长思考长度（Test-Time Scaling）”等全新推理行为。
{% enddetails %}

{% details 自测题 3：高分辨率 VLM 的 Prefill 计算量估算（InternVL 分块 vs CogAgent 交叉注意力） %}
**题目**：处理一张 $1120 \times 1120$ 的高清桌面 GUI 截图，搭配 $N_{\text{txt}} = 256$ 个文本 token 的指令。假设主干 LLM 隐藏维 $d = 4096$：
1. 采用 **InternVL 动态分块 + 缩略图**方案：将图像重采样/切分为 $2 \times 2 = 4$ 个 $448 \times 448$ 图块外加 $1$ 张全局缩略图（共 5 张图），每张图经 ViT 与空间下采样压缩为 $256$ 个视觉 token。求输入主干 LLM 的总序列长度 $N_{\text{total}}$，以及主干自注意力 $QK^\top$ 交互矩阵的元素规模 $N_{\text{total}}^2$。
2. 采用 **CogAgent 交叉注意力**方案：低分 $224 \times 224$ 图像仅产生 $N_{\text{low}} = 256$ 个 token 与文本拼接送入主干 LLM；高分 $1120 \times 1120$（patch size $=14$）产生 $80 \times 80 = 6400$ 个高分特征作为交叉注意力（$d_{\text{cross}} = 1024$）的 K/V。求主干自注意力交互矩阵规模与单层交叉注意力 $QK^\top$ 交互规模，并对比两者的结构性优劣。

**详细解答**：
1. **InternVL 分块方案**：
   - 视觉 token 总数：$N_{\text{img}} = 5 \times 256 = 1280$。
   - 输入主干 LLM 的总序列长度：$N_{\text{total}} = 1280 + 256 = \mathbf{1536}$。
   - 主干自注意力 $QK^\top$ 交互元素数：$1536^2 \approx \mathbf{2.36 \times 10^6}$（若遇超宽/超高图需切分 12 个图块，总长将达 $13 \times 256 + 256 = 3584$，平方项膨胀至 $1.28 \times 10^7$，且所有 $3584$ 个 token 的 $d=4096$ 维 KV 都必须常驻主干 KV Cache）。
2. **CogAgent 交叉注意力方案**：
   - 主干 LLM 序列长度：$N_{\text{main}} = 256 + 256 = \mathbf{512}$，主干自注意力 $QK^\top$ 交互元素数仅为 $512^2 \approx \mathbf{2.62 \times 10^5}$（不到 InternVL 5 块方案的 $1/9$！）。
   - 交叉注意力 $QK^\top$ 交互元素数：$N_{\text{main}} \times N_{\text{high}} = 512 \times 6400 \approx \mathbf{3.28 \times 10^6}$，且交叉注意力投影维度压缩至 $d_{\text{cross}} = 1024$（仅为主干 $4096$ 的 $1/4$），线性投影 FLOPs 与 K/V 缓存体积按维数缩减 $4\times$。
   - **结论**：当面对原生超高分辨率且需要精确全局空间坐标（不能容忍分块割裂）的 GUI 场景时，交叉注意力方案在注意力计算密度与无边界割裂方面具有优势；但在追求通用多图、任意动态长宽比以及低成本复用现成强 LLM 基座的工程实践中，动态分块（InternVL / Qwen-VL / VILA）因无需重训庞大跨层交叉注意力模块而成为更主流的通用架构。
{% enddetails %}
