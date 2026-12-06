前序课程（剪枝与量化）解决的是**“给定网络拓扑后，如何削减冗余参数与比特精度”**的问题；而第 7 讲的**神经架构搜索（Neural Architecture Search, NAS）**将优化视角前移至设计源头——**直接搜索面向目标硬件约束（延迟、能耗、峰值 SRAM）的最优网络拓扑本身**。本精学指南按系统工程与数学推导双线展开，补齐讲义中高度浓缩的算子峰值内存账本、搜索空间组合计数、RL/进化/DARTS 双层优化完整推导、权重共享超网（Weight-Sharing Supernet）机理，以及硬件延迟查表（LUT）代理模型的工程实现细节。

---

## 1. 全局定位与学习地图：为什么需要硬件感知 NAS

在 AI 系统效率优化全栈中，手工架构设计（如 ResNet、MobileNet、ShuffleNet）面临两个结构性瓶颈：
1. **高维耦合爆炸**：深度、宽度、卷积核尺寸、扩张倍率、输入分辨率与连接拓扑之间存在强非线性交互，人工枚举仅能覆盖设计空间的沧海一粟；
2. **硬件异构鸿沟**：同一网络在云端 GPU（H100/V100，高算力、大显存、高并行度）、移动端 SoC（iPhone/Pixel，受限带宽与功耗）与微控制器 MCU（STM32，256–512 KB SRAM 死线）上的延迟瓶颈截然不同，单一手工骨架无法同时处于多端帕累托最优。

NAS 将架构设计形式化为一个带硬件约束的优化闭环：

```text
+-------------------------------------------------------------------------+
|                        NAS 自动化闭环系统框架                            |
+-------------------------------------------------------------------------+
|                                                                         |
|   [1. 搜索空间 Search Space A]                                           |
|       |-- Cell-level (NASNet / DARTS 微观 DAG)                          |
|       |-- Network-level (OFA / ProxylessNAS 宏观深度/宽度/核/分辨率)     |
|       +-- TinyNAS 约束过滤空间 (SRAM/Flash 合法子网 FLOPs CDF 最大化)    |
|                     |                                                   |
|                     v  采样/松弛候选架构 alpha in A                      |
|   [2. 搜索策略 Search Strategy] <-------- 梯度 / 奖励 / 适应度反馈 ------+
|       |-- Grid / Random (EfficientNet 复合缩放)                          |
|       |-- RL Controller (REINFORCE 策略梯度)                             |
|       |-- Differentiable (DARTS 双层优化 / ProxylessNAS 二值门)          |
|       +-- Evolutionary (变异 + 交叉 + 老化锦标赛选择)                    |
|                     |                                                   |
|                     v  送入快速评估代理                                  |
|   [3. 性能与硬件评估 Performance & Hardware Estimation]                  |
|       |-- 精度评估：独立重训 -> 权重共享超网 (Supernet) -> 精度预测器     |
|       +-- 硬件评估：FLOPs(失真) -> 实测延迟查表 (LUT) / 延迟回归器        |
|                                                                         |
+-------------------------------------------------------------------------+
```

---

## 2. 算子复杂度与内存账本：从原语到 Inverted Bottleneck 的“显存陷阱”

要理解 NAS 为什么在不同硬件上偏爱截然不同的算子组合，必须先从 **MACs（算力）**、**Params（权重存储）**、**Arithmetic Intensity（计算强度，MACs/Byte）** 与 **Peak Activation（峰值激活内存）** 四个维度审视经典算子。

### 2.1 原语算子的计算强度与硬件瓶颈对比

取单样本 $n=1$、空间尺寸 $H \times W$、相同输入输出通道 $c_i = c_o = C$、核尺寸 $k \times k$（假设步长 $s=1$、FP16 每元素 2 Bytes）：

| 算子类型 | MACs | Params | 近似激活访存（读+写，元素数） | 硬件特征与瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **Linear** ($C\to C$) | $C^2$ | $C^2$ | $2C$ | 批尺寸 $n=1$ 时权重主导，**访存受限**；大 batch 时转为算力受限 |
| **2D Conv** ($k\times k$) | $C^2 k^2 HW$ | $C^2 k^2$ | $2C HW$ | 高计算强度 $\propto \min(C, HW)$，GPU Tensor Core 利用率高 |
| **Grouped Conv** ($g$ 组) | $\frac{C^2 k^2 HW}{g}$ | $\frac{C^2 k^2}{g}$ | $2C HW$ | 算力降为 $1/g$，但激活读写量不变，计算强度降至 $1/g$ |
| **Depthwise Conv** ($g=C$) | $C k^2 HW$ | $C k^2$ | $2C HW$ | 计算强度极低（$\approx k^2/4$ MACs/Byte），**严重受限于访存带宽** |
| **$1\times 1$ Pointwise Conv** | $C^2 HW$ | $C^2$ | $2C HW$ | 等价于 $(HW \times C) \cdot (C \times C)$ GEMM，极易铺满矩阵计算单元 |

<div class="callout" markdown="1">
**工程直觉：为什么 Depthwise Conv 的“低 MACs”常常换不来“同比例低延迟”？**  
以 $3\times 3$ 深度卷积为例，每个空间输出像素仅执行 $9$ 次 MAC，却至少需要读取输入特征并写回输出特征（共 2 个元素）。即便权重完全常驻片上寄存器，其理论算术强度上限也仅约 $9\text{ MACs} / (2 \times 2\text{ B}) = 2.25\text{ MACs/Byte}$。在现代 GPU（拐点 $>100\text{ FLOPs/Byte}$）上，深度卷积深陷 Roofline 左侧带宽斜坡，因此 **GPU 架构搜索（如 ProxylessNAS-GPU）会倾向减少细碎的 DW-Conv、改用更大核或更少的层数以降低访存和 kernel launch 开销**。
</div>

### 2.2 Bottleneck vs Inverted Bottleneck：定量推导与峰值激活爆炸

#### （1）ResNet-50 Bottleneck（先压缩 $4\times$，后恢复）

设主干通道 $C_{\text{in}} = C_{\text{out}} = 2048$，中间瓶颈通道 $C_{\text{mid}} = 512$：
- 瓶颈块总 MACs：
  $$\underbrace{2048 \cdot 512 \cdot HW}_{1\times 1\text{ 降维}} + \underbrace{512 \cdot 512 \cdot 9 \cdot HW}_{3\times 3\text{ 卷积}} + \underbrace{512 \cdot 2048 \cdot HW}_{1\times 1\text{ 升维}} = 512^2 \cdot HW \cdot (4 + 9 + 4) = 17 \cdot 512^2 \cdot HW$$
- 直接 $3\times 3$ 卷积（$2048\to 2048$）MACs：
  $$2048^2 \cdot 9 \cdot HW = (4 \cdot 512)^2 \cdot 9 \cdot HW = 144 \cdot 512^2 \cdot HW$$
- **压缩比**：MACs 与 Params 同时缩减 $144 / 17 \approx \mathbf{8.5\times}$，且中间层特征图通道缩小 $4\times$，**对峰值激活极其友好**。

#### （2）MobileNetV2 Inverted Bottleneck（先扩张 $6\times$，后压缩）

设入口通道 $N = 160$，扩张倍率 $t = 6 \implies 6N = 960$：
- 倒瓶颈块总 MACs：
  $$\underbrace{160 \cdot 960 \cdot HW}_{1\times 1\text{ 扩张 }(48.6\%)} + \underbrace{960 \cdot 9 \cdot HW}_{3\times 3\text{ DW }(2.7\%)} + \underbrace{960 \cdot 160 \cdot HW}_{1\times 1\text{ 压缩 }(48.6\%)} = 960 \cdot HW \cdot 329$$
- 注意到两个关键工程事实：
  1. **算力高度集中于 $1\times 1$ 卷积**：两层 $1\times 1$ 卷积占了 $320 / 329 = \mathbf{97.3\%}$ 的 MACs 与参数量，这直接催生了 **ShuffleNet**（将 $1\times 1$ 卷积改为分组卷积 + Channel Shuffle）；
  2. **峰值激活内存爆炸（Memory Bottleneck）**：虽然参数量大幅下降（如 MobileNetV2-1.4× 较 ResNet-50 参数减少 $4.3\times$，MobileNetV2-0.75 较 ResNet-18 参数减少 $4.6\times$），但在推理执行 `3x3 DW-Conv` 这一瞬间，SRAM/DRAM 必须**同时驻留输入激活（$6N\cdot H\cdot W$）、输出激活（$6N\cdot H\cdot W$）以及旁路残差分支（$N\cdot H\cdot W$）**！

```text
MobileNetV2 Inverted Bottleneck 推理时片上内存瞬时占用（假设无算子融合）：

输入张量 (N×H×W) ---------+------------------------------------------+--> (+) 输出 (N×H×W)
                          |  [残差分支需全程保活: N·H·W]              |
                          v
                   [1x1 Expand Conv]  --> 张量 A: 6N·H·W
                          |
                          v
                   [3x3 DW-Conv]      --> 张量 B: 6N·H·W   <== 峰值内存点！
                          |                                    Peak = N + 6N + 6N = 13·N·H·W
                          v                                    (远高于 ResNet Bottleneck!)
                   [1x1 Project Conv] --> 张量 C: N·H·W
```

因此，讲义 Slide 31 揭示了端侧部署中最容易踩坑的悖论：
- **训练态（FP32, BS=16）**：MobileNetV2-1.4× 参数仅 24 MB（vs ResNet-50 102 MB），但激活显存高达 **707 MB**（反超 ResNet-50 的 626 MB，$1.1\times$）；
- **推理态（INT8, BS=1）**：MobileNetV2-0.75 参数仅为 ResNet-18 的 $1/4.6$，但峰值激活内存却是其 **$1.8\times$**！这为后文 TinyML（MCUNet）把“内存约束”纳入搜索空间设计埋下核心伏笔。

### 2.3 Transformer 多头自注意力（MHSA）的计算复杂度

![Lecture 7 Slide 35：Transformer 多头自注意力（MHSA）四步计算流程、单头投影公式与示例句注意力权重热力图](/assets/images/lec07_s35.png)

对于序列长度 $L$、模型隐藏维度 $d$、注意力头数 $h$（每头维度 $d_k = d/h$）：
1. **Q/K/V 线性投影与输出投影 $W^O$**：共 4 次 $(L \times d) \cdot (d \times d)$ 矩阵乘，总计 $4 L d^2$ MACs；
2. **多头缩放点积注意力**：每个头计算 $Q_i K_i^T$（$L \times d_k \times L$）与 $\text{Attn}_i V_i$（$L \times L \times d_k$），汇总 $h$ 个头共计 $2 L^2 d$ MACs，且产生 $h \cdot L^2$ 的注意力分数矩阵峰值内存。

总计算量 $\text{MACs}_{\text{MHSA}} = 4 L d^2 + 2 L^2 d$ 清楚地表明：短序列时由线性投影 $O(Ld^2)$ 主导，长序列（或高分辨率 ViT）时由二次注意力 $O(L^2 d)$ 主导，这也是后续 Transformer NAS（如 HAT、AutoFormer）重点搜索头数 $h$、嵌入维度 $d$ 与 QKV 维度的根本原因。

---

## 3. 搜索空间工程：Cell-Level vs Network-Level 与 TinyML 空间优化

### 3.1 Cell-Level 搜索空间：组合规模推导与硬件碎片化问题

![Lecture 7 Slide 44：NASNet 单元级搜索空间——宏观骨架与搜索得到的 Normal Cell 及 Reduction Cell 内部有向无环图结构](/assets/images/lec07_s44.png)

在 NASNet 中，每个 Cell 由 $B$ 个隐节点块构成，每块选择 2 个输入隐状态、2 个变换算子（共 $M$ 种）和 1 种合并方式（共 $N$ 种）：
- **简化固定输入假设（讲义 Slide 47）**：若每步均固定从 2 个候选输入（$h_{i-1}, h_i$）中可重复选取，则总架构数为：
  $$|\mathcal{A}_{\text{simplified}}| = (2 \times 2 \times M \times M \times N)^B = 4^B M^{2B} N^B$$
  代入 $M=5, N=2, B=5$ 即得 $200^5 = 3.2 \times 10^{11}$。
- **动态增长输入集（完整 NASNet 设定）**：第 $b$ 步（$b = 1, \dots, B$）不仅可以从 $(h_{i-1}, h_i)$ 中选，还可以从前面已生成的 $b-1$ 个隐节点中选，共有 $(b+1)$ 个可选隐状态！此时无序去重前的空间规模暴增至：
  $$|\mathcal{A}_{\text{exact}}| = \prod_{b=1}^{B} \big((b+1)^2 M^2 N\big) = \big((B+1)!\big)^2 M^{2B} N^B$$
  当 $M=5, N=2, B=5$ 时，$(6!)^2 \times 5^{10} \times 2^5 \approx 1.6 \times 10^{14}$（即便对双输入无序性与同构图去重，规模依然远超 $10^{12}$）。

<div class="callout" markdown="1">
**硬件架构视角：为什么工业界后来从 Cell-level 普遍转向 Network-level 搜索空间？**  
观察 Slide 44 右下角的 Normal / Reduction Cell 可见，Cell-level 搜出的网络通常具有**高分支度、极度碎片化的有向无环图（Fragmented Multi-branch DAG）**：
1. **并行度与访存灾难**：多条并行小算子路径无法充分占满 GPU/NPU 宽向量单元，且中间所有分支输出都必须在最终 `concat` 前常驻片上内存，极大推高 MCU 的峰值 SRAM；
2. **跨层同构局限**：强制整网所有阶段复用同一个 Cell 拓扑，无法满足“浅层高分辨率需轻算子保显存、深层低分辨率需大核/宽通道提语义”的异构硬件需求。
</div>

### 3.2 Network-Level 搜索空间：弹性维度解耦

![Lecture 7 Slide 50：Once-for-All 网络级搜索空间的宽度（通道数）维度示意图，展示各 Stage 弹性通道候选与不同宽度子网结构](/assets/images/lec07_s50.png)

Network-level 搜索空间（如 ProxylessNAS、MnasNet、FBNet、OFA、Auto-DeepLab）采用**硬件友好的链式宏观骨架（Chain-structured Backbone）**，在四个正交维度上开放逐层/逐阶段弹性配置：
- **深度（Depth）**：通过跳过 Stage 末端的残差块实现弹性层数（如 OFA ResNet 四个 Stage 分别取 $[1,2,3], [2,3,4], [3,5,7,9], [1,2,3]$，深度组合数 $3\times 3\times 4\times 3 = 108$）；
- **宽度（Width）**：按通道重要性排序后切片截取前 $C_s$ 个通道（Slide 50）；
- **卷积核尺寸（Kernel Size）**：同一层内部通过权重共享中心子核（$7\times 7 \supset 5\times 5 \supset 3\times 3$）实现多尺度感受野切换；
- **输入分辨率（Resolution）**：全卷积特征提取器天然支持多分辨率输入（$128^2 \sim 256^2$），只需调整最终 Global AvgPool；
- **宏观下采样拓扑（Auto-DeepLab）**：面向密集预测（分割/检测），用二维层-步长格点统一建模 DeepLabv3、U-Net 与 Stacked Hourglass。

### 3.3 面向 TinyML 的自动化搜索空间优化（MCUNet / TinyNAS）

![Lecture 7 Slide 55：Mobile AI 与 TinyML 硬件约束对比——微控制器在延迟与能耗之外面临严苛的内存（SRAM/Flash）约束](/assets/images/lec07_s55.png)

对比三级硬件平台的存储鸿沟：
- **云端 GPU（NVIDIA V100）**：16–32 GB HBM2；
- **移动端手机（iPhone 11）**：4 GB LPDDR4X；
- **物联网 MCU（STM32F746）**：仅 **320 KB SRAM（存激活）+ 1 MB Flash（存权重）**——比云端小 **5 个数量级**！

在如此严苛的硬边界下，候选网络 $\alpha$ 必须在整个前向图拓扑中严格满足双内存约束：

$$\text{Flash}(\alpha) = \sum_{l=1}^{L} |W^{(l)}| \cdot b_w \le M_{\text{Flash}}, \qquad \text{PeakSRAM}(\alpha) = \max_{l=1,\dots,L} \Big(\text{Mem}_{\text{live}}^{(l)}(\alpha)\Big) \le M_{\text{SRAM}}$$

其中 $\text{Mem}_{\text{live}}^{(l)}$ 为执行第 $l$ 层时所有存活张量（输入特征、输出特征与活跃残差张量）之和。

**TinyNAS 的搜索空间自动优化机制**：  
搜索空间本身由宏观超参数（例如输入分辨率 $R \in \{48, 64, \dots, 224\}$ 与全局宽度倍率 $W \in \{0.2, 0.3, \dots, 1.0\}$）参数化为 $\mathcal{S}(R, W)$。如果 $R$ 过大，$W$ 就必须压得很小才能塞进 320 KB SRAM；如果 $R$ 过小，虽能塞进大宽度网络，空间细节却严重丢失。

TinyNAS 的零训练成本评估协议如下：
1. 对每个候选空间 $\mathcal{S}_k = \mathcal{S}(R_k, W_k)$，随机采样 $N$（如 1000）个子网；
2. 依据目标 MCU 的 $(M_{\text{SRAM}}, M_{\text{Flash}})$ 过滤掉所有超限的非法子网，保留合法子集 $\mathcal{V}_k$；
3. 计算 $\mathcal{V}_k$ 中所有合法子网的 **FLOPs 经验累积分布函数（CDF）**；
4. **选择准则**：选择令合法子网 FLOPs 分布整体最靠右（高分位数 FLOPs 最大）的搜索空间 $\mathcal{S}^*$。物理直觉在于：**在相同严苛内存天花板下，能塞进更高 FLOPs 的空间拥有更高的函数表达容量，因而更可能产出高精度子网**。

#### 深度对比：RegNet vs MCUNet（TinyNAS）搜索空间设计范式

| 对比维度 | RegNet [Radosavovic et al., CVPR 2020] | MCUNet / TinyNAS [Lin et al., NeurIPS 2020] |
| :--- | :--- | :--- |
| **核心方法** | 迭代缩减设计空间（AnyNetA $\to$ RegNet），每次从当前空间采样 ~500 个模型实际训练并绘制**误差经验分布函数（Error EDF）**，依据统计规律手工提炼量化线性宽度规则 | 固定基础弹性块，枚举 $(R, W)$ 候选空间；用**内存硬约束过滤合法子网**，直接比较合法子网的 **FLOPs 分布**（零训练）选出最优空间后再训超网 |
| **优化成本** | **极高**（需训练数千个低 epoch 代理模型以获得可靠 Error EDF） | **极低**（搜索空间筛选阶段几乎零 GPU 训练耗时，仅需内存与 FLOPs 解析计算） |
| **硬件适配性** | 面向通用 FLOPs 预算设计，未直接针对极小 SRAM 峰值或特定 MCU 定制 | **高度硬件特化**，针对每颗具体 MCU 的 SRAM/Flash 黄金配比自动定制空间 |
| **理论严谨性** | 直接由真实验证集误差（Error）驱动，无代理指标偏差 | 依赖“同等内存下高 FLOPs $\approx$ 高精度”代理假设，在极端分辨率过低或算子失衡时需约束边界 |

---

## 4. 搜索策略核心数学推导：Grid/Random、RL、DARTS 与进化搜索

### 4.1 网格搜索、随机搜索与 EfficientNet 复合缩放数学

#### （1）为什么高维空间中 Random Search 严胜 Grid Search？

假设搜索空间有 $D$ 个超参数维度，但目标精度仅对其中 1 个关键维度敏感，且最优区间占该维度长度的比例为 $p \in (0, 1)$。在总评估预算固定为 $K$ 次的条件下：
- **网格搜索**：每维仅分配 $K^{1/D}$ 个离散刻度，命中关键维度最优区间的概率为：
  $$P_{\text{grid}} = 1 - (1 - p)^{K^{1/D}}$$
- **随机搜索**：$K$ 次独立采样在关键维度上的投影互不重合，命中概率为：
  $$P_{\text{random}} = 1 - (1 - p)^K$$

当 $D=3, K=27, p=0.1$ 时，$P_{\text{grid}} = 1 - 0.9^3 = 27.1\%$，而 $P_{\text{random}} = 1 - 0.9^{27} = \mathbf{94.2\%}$！维度越高，网格搜索浪费在非敏感维度上的重复采样越严重。

#### （2）EfficientNet 复合缩放定律推导

对于标准卷积层，$\text{FLOPs} \propto \text{Depth} \times (\text{Width})^2 \times (\text{Resolution})^2$：
- 深度变为 $d$ 倍 $\implies$ 层数线性乘以 $d$；
- 宽度（输入与输出通道）同时变为 $w$ 倍 $\implies c_i \cdot c_o$ 变为 $w^2$ 倍；
- 输入分辨率高与宽同时变为 $r$ 倍 $\implies h_o \cdot w_o$ 变为 $r^2$ 倍。

令 $d = \alpha^\phi,\; w = \beta^\phi,\; r = \gamma^\phi$，则新网络相对基线网络的 FLOPs 倍率为：

$$\frac{\text{FLOPs}(\phi)}{\text{FLOPs}(0)} \approx d \cdot w^2 \cdot r^2 = \big(\alpha \cdot \beta^2 \cdot \gamma^2\big)^\phi$$

因此，只要在 $\phi=1$ 时通过小规模网格搜索找出最优的 $(\alpha, \beta, \gamma)$ 满足 $\alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$（EfficientNet-B0 搜得 $\alpha=1.2, \beta=1.1, \gamma=1.15$），之后每令 $\phi$ 增加 1，模型计算量便精确翻倍（$\approx 2^\phi$ 倍），同时避免了单一拉深、拉宽或放大分辨率导致的精度早饱和。

---

### 4.2 强化学习搜索（RL-based NAS）：REINFORCE 策略梯度推导

在 Zoph & Le [ICLR 2017] 与 NASNet 中，RNN 控制器参数为 $\theta_c$，通过自回归采样动作序列 $a_{1:T}$ 描述一个候选架构，随后训练该子网得到验证集精度作为奖励 $R(a_{1:T})$。优化目标是最大化期望奖励：

$$J(\theta_c) = \mathbb{E}_{a_{1:T} \sim \pi_{\theta_c}}\big[R(a_{1:T})\big]$$

由于子网构建与验证精度 $R$ 对 $\theta_c$ 不可微，利用对数导数技巧（Log-Derivative Trick / REINFORCE）展开梯度：

$$\nabla_{\theta_c} J(\theta_c) = \sum_{a_{1:T}} \nabla_{\theta_c} P(a_{1:T}; \theta_c)\, R(a_{1:T}) = \mathbb{E}_{a_{1:T}\sim \pi_{\theta_c}}\!\left[ \sum_{t=1}^{T} \nabla_{\theta_c} \log P(a_t \mid a_{1:t-1}; \theta_c)\, R(a_{1:T}) \right]$$

为了降低蒙特卡洛采样估计的高方差（同时保持梯度无偏性），引入先前架构奖励的指数移动平均基线（Baseline）$b$，用 $m$ 个采样架构做小批量估计：

$$\nabla_{\theta_c} J(\theta_c) \approx \frac{1}{m} \sum_{k=1}^{m} \sum_{t=1}^{T} \nabla_{\theta_c} \log P(a_t^{(k)} \mid a_{1:t-1}^{(k)}; \theta_c)\,\big(R_k - b\big)$$

**瓶颈分析**：原始 RL-NAS 每次获取一个 $R_k$ 都要从头训练一个子网，在 CIFAR-10/ImageNet 上往往需要评估上万个架构，消耗 **2,000–20,000+ GPU-Days**，这直接催生了后续的可微搜索（DARTS）与权重共享超网（ENAS / ProxylessNAS / OFA）。

---

### 4.3 可微架构搜索（DARTS）：双层优化（Bi-Level Optimization）完整数学推导

DARTS [Liu et al., ICLR 2019] 将离散拓扑选择松弛为连续架构参数 $\alpha$：

$$\bar{o}^{(i,j)}(x) = \sum_{o \in \mathcal{O}} p_o^{(i,j)} \, o(x), \qquad p_o^{(i,j)} = \frac{\exp(\alpha_o^{(i,j)})}{\sum_{o' \in \mathcal{O}} \exp(\alpha_{o'}^{(i,j)})}$$

其核心本质是一个典型的**双层优化问题（Bi-Level Optimization）**：外层在**验证集**上优化架构参数 $\alpha$（防止架构过拟合训练集），内层在**训练集**上优化该架构对应的最优权重 $w^*(\alpha)$：

$$\min_{\alpha} \; \mathcal{L}_{\text{val}}\!\big(w^*(\alpha),\, \alpha\big) \qquad \text{s.t.} \qquad w^*(\alpha) = \arg\min_{w} \; \mathcal{L}_{\text{train}}(w, \alpha)$$

#### （1）一步展开近似（One-Step Unrolled Approximation）

如果每更新一步 $\alpha$ 都要把内层 $w^*(\alpha)$ 彻底训练收敛，开销依然难以承受。DARTS 用**单步梯度下降**近似 $w^*(\alpha)$：

$$w^*(\alpha) \approx w'(\alpha) = w - \xi \nabla_w \mathcal{L}_{\text{train}}(w, \alpha)$$

其中 $\xi$ 是内层虚拟优化步长。现在对 $\mathcal{L}_{\text{val}}(w'(\alpha), \alpha)$ 关于 $\alpha$ 应用全微分链式法则：

$$\nabla_\alpha \mathcal{L}_{\text{val}}\big(w'(\alpha), \alpha\big) = \underbrace{\nabla_\alpha \mathcal{L}_{\text{val}}(w', \alpha)}_{\text{直接梯度项}} + \underbrace{\frac{\partial w'(\alpha)}{\partial \alpha} \nabla_{w'} \mathcal{L}_{\text{val}}(w', \alpha)}_{\text{隐式二阶耦合项}}$$

将 $\frac{\partial w'(\alpha)}{\partial \alpha} = -\xi \nabla^2_{\alpha, w} \mathcal{L}_{\text{train}}(w, \alpha)$ 代入，即得著名的 **DARTS 二阶近似架构梯度**：

$$\nabla_\alpha \mathcal{L}_{\text{val}}\big(w'(\alpha), \alpha\big) = \nabla_\alpha \mathcal{L}_{\text{val}}(w', \alpha) - \xi \nabla^2_{\alpha, w} \mathcal{L}_{\text{train}}(w, \alpha)\, \nabla_{w'} \mathcal{L}_{\text{val}}(w', \alpha)$$

#### （2）有限差分消除海森矩阵-向量积（HVP）

直接构造混合海森矩阵 $\nabla^2_{\alpha, w} \mathcal{L}_{\text{train}} \in \mathbb{R}^{|\alpha| \times |w|}$ 的显存与算力复杂度高达 $O(|\alpha||w|)$。DARTS 借用数值微分中的**中心有限差分（Finite Difference）**近似海森-向量积：
令向量 $v = \nabla_{w'} \mathcal{L}_{\text{val}}(w', \alpha)$，并定义微小扰动权重：

$$w^+ = w + \epsilon v, \qquad w^- = w - \epsilon v, \qquad \text{其中 } \epsilon = \frac{0.01}{\|v\|_2}$$

则混合海森-向量积近似为：

$$\nabla^2_{\alpha, w} \mathcal{L}_{\text{train}}(w, \alpha) \, v \approx \frac{\nabla_\alpha \mathcal{L}_{\text{train}}(w^+, \alpha) - \nabla_\alpha \mathcal{L}_{\text{train}}(w^-, \alpha)}{2\epsilon}$$

由此将复杂度从 $O(|\alpha||w|)$ 降至 $O(|\alpha| + |w|)$（仅需在 $w^+$ 和 $w^-$ 处多做 2 次前向+反向传播）！
- **一阶近似（DARTS 1st-order）**：直接令 $\xi = 0$，退化为交替在训练集更 $w$、在验证集更 $\alpha$，速度极快但可能略损失搜索精度；
- **二阶近似（DARTS 2nd-order）**：保留上述 HVP 有限差分项，显式考虑“修改 $\alpha$ 如何改变下一步训练权重 $w'$”，能更好刻画架构对优化动态的影响。

<div class="callout" markdown="1">
**DARTS 的经典工程失效模式：性能坍塌（Skip-Connection Collapse）与离散化鸿沟**  
在实践中，连续优化后的 DARTS 常出现**跳跃连接（`skip_connect` / `identity`）权重主导全网**导致测试精度断崖下跌的现象，根源有二：
1. **优化捷径偏差**：在超网训练早期，恒等映射无参数、梯度回传畅通无阻，使得验证损失下降最快，导致 $\alpha_{\text{skip}}$ 滚雪球式胜出，而需要更长训练周期的卷积算子尚未充分收敛就被淘汰；
2. **离散化鸿沟（Discretization Gap）**：搜索结束执行 $\arg\max_o \alpha_o^{(i,j)}$ 剪除其余分支时，原本靠 Softmax 权重平滑融合的特征分布发生剧烈突变，导致“连续超网表现好，离散导出子网性能差”。常见缓解手段包括早停（Early Stopping）、对 `skip_connect` 加 Dropout、采用 ProxylessNAS 的二值门或直接基于单路径采样训练超网。
</div>

---

### 4.4 进化搜索（Evolutionary Search）：正则化进化与 OFA 遗传算子

以 **AmoebaNet（Regularized Evolution）** [Real et al., AAAI 2019] 与 **OFA / PVNAS** 为代表，进化搜索天然擅长处理**不可微的离散约束与多目标帕累托优化**。

1. **多目标适应度函数（Fitness Function）**：
   面向硬件约束，常采用硬约束过滤或软乘性奖励（如 MnasNet / PVNAS）：
   $$F(\alpha) = \text{Acc}(\alpha) \times \left[\frac{\text{Lat}(\alpha)}{T_{\text{target}}}\right]^{w}, \qquad w = \begin{cases} 0 & \text{若 } \text{Lat}(\alpha) \le T_{\text{target}} \\ -0.07 & \text{若 } \text{Lat}(\alpha) > T_{\text{target}} \end{cases}$$
   或者在 OFA 中直接以硬延迟门槛 $T_{\text{target}}$ 过滤不合规子网（如 Slide 68 中 $t=12\text{ ms} > 10\text{ ms}$ 直接淘汰重采样），在合规池内最大化 $\text{Acc}(\alpha)$。
2. **正则化进化（Aging / Tournament Selection）**：每代随机抽取规模为 $S$ 的锦标赛子集选出最高适应度父代进行变异，并**淘汰种群中年龄最老（最早加入）的个体**而非适应度最低的个体，防止早期因噪声评估虚高的个体长期霸占种群引发早熟收敛。
3. **OFA 遗传算子图解（对应 Slide 69–71）**：

```text
[父代 Parent 1]  Stage 1 (d=3): [MB6 3x3 | MB6 3x3 | MB6 3x3]  -> Stage 2 (d=3): [MB6 3x3 | MB6 3x3 | MB6 3x3]
[父代 Parent 2]  Stage 1 (d=3): [MB6 5x5 | MB6 5x5 | MB6 3x3]  -> Stage 2 (d=3): [MB6 3x3 | MB6 7x7 | MB4 5x5]

(1) 深度变异 (Mutation on Depth, 作用于 P1):
                 Stage 1 (d=2): [MB6 3x3 | MB6 3x3 | (skip) ]  -> Stage 2 (d=4): [MB6 3x3 | MB6 3x3 | MB6 3x3 | MB6 3x3]

(2) 逐层均匀交叉 (Uniform Crossover, P1 + P2):
    选源掩码:     [  P2   |   P1   |   P1   ]                      [   P1   |   P2   |   P1   ]
    子代 Child:   [MB6 5x5 | MB6 3x3 | MB6 3x3]                 -> [MB6 3x3 | MB6 7x7 | MB6 3x3]
```

### 4.5 五大搜索策略全方位对比

| 搜索策略 | 搜索成本 | GPU 显存开销 | 离散硬约束支持 | 核心优势 | 核心局限 | 代表工作 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Grid Search** | $O(\prod_d K_d)$ 极高 | 单网显存 | 强（直接过滤） | 实现最简、确定性复现 | 维度灾难，高维不可扩展 | EfficientNet 缩放基数搜索 |
| **Random Search** | $O(K)$ 中高 | 单网显存 | 强（直接过滤） | 高维覆盖率远超网格，强基线 | 无先验利用，探索无方向性 | Li & Talwalkar (UAI 2019) |
| **RL (REINFORCE)** | 极高（独立训练）<br>低（配合权重共享） | 单网显存 | 强（任意奖励项） | 支持变长复杂拓扑与非可微目标 | 梯度方差大、样本效率低 | NASNet, MnasNet, ENAS |
| **Gradient (DARTS / ProxylessNAS)** | 极低（数小时~数天） | DARTS: $O(\|\mathcal{O}\|)$ 高<br>Proxyless: $O(1)$ 低 | 需可微代理（如期望 LUT） | 端到端梯度优化，收敛极快 | DARTS 易发生 skip 坍塌与离散鸿沟 | DARTS, ProxylessNAS, FBNet |
| **Evolutionary Search** | 高（独立训练）<br>极低（OFA 超网内） | 单网显存 | 极强（原生多目标硬约束） | 易并行、支持动态异构硬件多端重搜 | 脱离超网时单次评估成本高 | AmoebaNet, OFA, SPOS, PVNAS |

---

## 5. 超网权重共享（Weight-Sharing Supernets）与硬件延迟查表（LUT）代理模型

### 5.1 权重共享超网（One-Shot NAS）：从 $O(N\cdot E)$ 到 $O(E)$ 的范式革命

传统 NAS 需要评估 $N$ 个候选子网、每个训练 $E$ 个 epoch，总成本 $O(N \cdot E)$。**权重共享超网（Weight-Sharing Supernet）** 将整个搜索空间封装为一个**过参数化有向无环图（Supernet）**，所有子网作为该超网的子图共享同一份权重张量 $W$，从而将训练成本压缩至 $O(E)$（一次超网训练即可评估任意子网）：

1. **DARTS（全路径并行加权）**：前向时激活每条边上的全部 $|\mathcal{O}|$ 个候选算子，激活显存随候选数线性膨胀为 $O(|\mathcal{O}|)$。受限于显存，DARTS 只能在 CIFAR-10 等小代理数据集上搜索再迁移至 ImageNet（存在 Proxy Gap）。
2. **ProxylessNAS（二值门路径采样，Binary Gates）**：将连续概率 $p_i$ 转化为二值门 $g \in \{0, 1\}^{|\mathcal{O}|}$（仅 1 条激活路径），每次前向传播只实例化 1 条活跃路径，反向更新架构参数时最多同时激活 2 条路径，将显存开销压回 **$O(1)$（与单个普通网络同量级）**，首次实现**无需代理数据集、直接在 ImageNet 上端到端搜索**！
3. **SPOS（单路径一阶均匀采样）** [Guo et al., ECCV 2020]：解耦“超网训练”与“架构搜索”两阶段——第一阶段每个 mini-batch 均匀随机采样一条单路径训练权重，彻底消除路径间的耦合偏置；第二阶段冻结超网权重，直接用进化搜索寻找最优子网。
4. **OFA（Once-for-All 渐进式收缩超网）** [Cai et al., ICLR 2020]：通过从最大网络逐步向弹性核、弹性深度、弹性宽度收缩（Progressive Shrinking），使超网内超过 $10^{19}$ 个子网共享权重且**无需从头重训即可直接部署**（第 8 讲详述）。

<div class="callout" markdown="1">
**超网工程痛点：权重协同适应（Co-adaptation）与排序相关性（Kendall's $\tau$）**  
由于所有子网共享同一组卷积核，大子网与小子网的梯度方向往往相互冲突（Gradient Interference），导致超网直接评估出的精度排序与“各子网从头独立训练后的真实精度排序”之间出现偏差（衡量指标为 **Kendall's $\tau$ 秩相关系数**）。核心工程缓解手段包括：
- **BN 统计量重校准（BN Calibration / Recalibration）**：评估任意子网前，用少量训练集（如 2,000 张图）前向刷新其专属的 BatchNorm 均值与方差，避免不同宽度/深度子网混用错误的 BN 统计量；
- **通道/核排序一致性**：OFA 在宽度收缩前按权重 $L_1$ 范数对通道降序重排，确保小子网永远优先继承最重要的通道子集。
</div>

---

### 5.2 硬件延迟查表（LUT）代理模型与可微期望延迟梯度

![Lecture 7 Slide 66：ProxylessNAS 硬件感知梯度搜索——可学习模块多分支路径期望延迟建模与联合损失函数](/assets/images/lec07_s66.png)

#### （1）为什么必须抛弃 FLOPs、构建真实硬件延迟模型？

FLOPs 仅统计乘加次数，完全忽略了硬件微架构中的四类决定性延迟来源：
1. **算术强度与内存带宽受限**（如 $3\times 3$ DW-Conv 在 GPU 上远慢于同 FLOPs 的 $1\times 1$ Conv）；
2. **张量对齐与向量化利用率**（通道数非 8/16/32 倍数时无法满载 Tensor Core 或 ARM NEON/SIMD 流水线）；
3. **片上缓存（L1/L2/SRAM）溢出**（特征图略超缓存容量即触发成倍延迟跳变）；
4. **Kernel Launch 与框架调度开销**（浅层多分支细碎算子受限于同步与启动延迟）。

#### （2）层粒度硬件延迟查表（Layer-wise Latency LUT）构建协议

在链式 Network-level 搜索空间中，整网延迟高度近似于各层实测延迟之和：

$$\widehat{T}(\alpha) = \sum_{l=1}^{L} \text{LUT}\Big(l,\; \text{op}_l,\; C_{\text{in}}^{(l)},\; C_{\text{out}}^{(l)},\; H^{(l)},\; W^{(l)},\; k_l,\; s_l,\; t_l\Big)$$

离线构建 LUT 的标准工程流程：
1. 枚举搜索空间中所有层位 $l$ 的有限候选配置（典型网络仅几百至数千个唯一算子配置，远小于 $10^{19}$ 的整网组合数！）；
2. 将每个单层算子编译到目标推理引擎（如 GPU 上的 TensorRT、手机上的 TFLite/CoreML、MCU 上的 CMSIS-NN/TinyEngine）；
3. 在真机上执行预热（Warmup，消除首次编译/缓存冷启动与频率爬坡），随后重复运行 $N=50\sim 100$ 次并取**中位数延迟（Median Latency）**写入查表字典（注意锁定设备频率以消除热降频抖动）。

#### （3）ProxylessNAS 期望延迟惩罚项的精确梯度推导

观察 Slide 66，设第 $i$ 个可学习块共有 $K$ 个候选算子，对应架构对数参数 $\theta_{i,1}, \dots, \theta_{i,K}$，经 Softmax 得到选择概率：

$$p_{i,j} = \frac{\exp(\theta_{i,j})}{\sum_{m=1}^{K} \exp(\theta_{i,m})}, \qquad j \in \{1, \dots, K\}$$

（Slide 66 中将概率简记为 $\alpha, \beta, \sigma, \dots, \zeta$）。则第 $i$ 块的期望延迟与整网联合损失为：

$$\mathbb{E}[\text{latency}_i] = \sum_{j=1}^{K} p_{i,j}\, F(o_{i,j}), \qquad \mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda_1 \|w\|_2^2 + \lambda_2 \sum_{i=1}^{L} \mathbb{E}[\text{latency}_i]$$

由于查表值 $F(o_{i,j})$ 是与参数无关的常数，利用 Softmax 雅可比矩阵 $\frac{\partial p_{i,j}}{\partial \theta_{i,k}} = p_{i,j}(\delta_{jk} - p_{i,k})$，可直接解析求得延迟惩罚项对任意架构参数 $\theta_{i,k}$ 的精确梯度：

$$\frac{\partial \big(\lambda_2 \mathbb{E}[\text{latency}_i]\big)}{\partial \theta_{i,k}} = \lambda_2 \sum_{j=1}^{K} F(o_{i,j})\, p_{i,j}(\delta_{jk} - p_{i,k}) = \lambda_2\, p_{i,k}\Big(F(o_{i,k}) - \mathbb{E}[\text{latency}_i]\Big)$$

**极度直观的物理含义**：
- 若某候选算子 $o_{i,k}$ 的真实硬件延迟 **高于**当前块的平均期望延迟（$F(o_{i,k}) > \mathbb{E}[\text{latency}_i]$），则梯度为**正**，梯度下降会**压低** $\theta_{i,k}$；
- 若其延迟 **低于**平均期望延迟（$F(o_{i,k}) < \mathbb{E}[\text{latency}_i]$），则梯度为**负**，梯度下降会**抬高** $\theta_{i,k}$！

下面给出一个简洁可运行的 PyTorch 风格参考实现，直观展示如何将硬件 LUT 无缝嵌入可微架构搜索块：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class LUTAwareMixedBlock(nn.Module):
    """ProxylessNAS / FBNet 风格的硬件延迟感知可微混合算子块"""
    def __init__(self, ops: list[nn.Module], lut_latencies_ms: list[float]):
        super().__init__()
        assert len(ops) == len(lut_latencies_ms)
        self.ops = nn.ModuleList(ops)
        # 架构参数 theta（初始化为 0 对应均匀选择概率）
        self.arch_logits = nn.Parameter(torch.zeros(len(ops)))
        # 实测硬件延迟查表常数（不参与权重更新，仅用于反传架构梯度）
        self.register_buffer("lat_table", torch.tensor(lut_latencies_ms, dtype=torch.float32))

    def expected_latency(self) -> torch.Tensor:
        probs = F.softmax(self.arch_logits, dim=0)
        return torch.sum(probs * self.lat_table)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.arch_logits, dim=0)
        # DARTS 全路径混合前向；若需 O(1) 显存可替换为 ProxylessNAS Binary Gates / Gumbel-Softmax 硬采样
        return sum(p * op(x) for p, op in zip(probs, self.ops))

# 总损失示例：Loss = Loss_CE + lambda1 * ||w||_2^2 + lambda2 * sum_i E[latency_i]
# total_expected_lat = sum(block.expected_latency() for block in searchable_blocks)
# loss = F.cross_entropy(logits, targets) + lambda2 * total_expected_lat
```

#### （4）累加型 LUT 的边界与进阶替代方案

尽管层累加 LUT 在移动 CPU、DSP 与单核 MCU（顺序逐层执行）上的预测误差通常可控制在 **$< 3\% \sim 5\%$**，但在以下场景中会产生系统性偏差：
- **跨层算子融合（Operator Fusion）**：编译器常将 `Conv + BN + ReLU` 或相邻 `1x1 Conv + DW-Conv` 融合进单个 Kernel 以省去中间显存写回，单层独立测时相加会高估总延迟；
- **片上缓存热效应与多分支并行**：在 GPU / NPU 上，多分支结构（如 Cell-level DAG）可能并发调度于不同 SM，且前一层输出若保留在 L2 Cache 中会加速后一层读取。

因此，在复杂图拓扑或高度融合的 GPU/NPU 编译器上，工程实践通常将“单层 LUT”升级为**基于架构编码的 MLP / GNN 端到端延迟回归预测器**（只需在目标设备上实测几千个随机采样完整网络的端到端延迟即可训练出 $R^2 > 0.99$ 的代理模型）。

---

## 6. 深度推导与工程自测

{% details 自测推导 1：Inverted Bottleneck 的峰值激活内存与 $1\times 1$ 卷积算力占比 %}
**题目**：设一个 MobileNetV2 倒瓶颈模块的输入与输出张量形状均为 $(C, H, W) = (160, 14, 14)$，扩张倍率 $t = 6$，中间为步长 $s=1$、核尺寸 $3\times 3$ 的深度卷积，采用 INT8 量化部署（每元素 1 Byte）。
1. 计算该模块中 $1\times 1$ 卷积占总 MACs 的精确百分比；
2. 假设推理引擎按逐层顺序执行且无跨层算子融合（保留残差输入分支直至末端相加），计算该模块推理期间的**峰值激活内存（Peak SRAM）**，并与同输入尺寸、缩减倍率 $1/4$ 的 ResNet 标准瓶颈块对比。

**完整解答**：
1. **MACs 占比计算**：
   - 扩张后通道数 $C_{\text{mid}} = 6 \times 160 = 960$；
   - 第一层 $1\times 1$ 扩张卷积：$\text{MACs}_1 = 160 \times 960 \times 14 \times 14 = 30{,}105{,}600$；
   - 中间 $3\times 3$ 深度卷积：$\text{MACs}_2 = 960 \times 9 \times 14 \times 14 = 1{,}693{,}440$；
   - 最后一层 $1\times 1$ 投影卷积：$\text{MACs}_3 = 960 \times 160 \times 14 \times 14 = 30{,}105{,}600$；
   - $1\times 1$ 卷积占比：
     $$\frac{\text{MACs}_1 + \text{MACs}_3}{\text{MACs}_1 + \text{MACs}_2 + \text{MACs}_3} = \frac{160 + 160}{160 + 9 + 160} = \frac{320}{329} \approx \mathbf{97.26\%}$$
2. **峰值激活内存（INT8）对比**：
   - **MobileNetV2 倒瓶颈**：执行 `3x3 DW-Conv` 时，必须同时保存残差输入（$160 \times 14 \times 14$）、DW-Conv 输入（$960 \times 14 \times 14$）与 DW-Conv 输出（$960 \times 14 \times 14$）：
     $$\text{PeakSRAM}_{\text{MBV2}} = (160 + 960 + 960) \times 196 \text{ B} = 2080 \times 196 \text{ B} = \mathbf{407.68\text{ KB}}$$
     单这一层就已超过 STM32F746 的 320 KB 片上 SRAM 上限！
   - **ResNet 标准瓶颈（$160 \to 40 \to 40 \to 160$）**：峰值出现在第一个 $1\times 1$ 降维层（保存残差/输入 $160$ + 输出 $40$）或最后一个 $1\times 1$ 升维层（保存残差 $160$ + 输入 $40$ + 输出 $160$）：
     $$\text{PeakSRAM}_{\text{ResNet}} = (160 + 40 + 160) \times 196 \text{ B} = 360 \times 196 \text{ B} = \mathbf{70.56\text{ KB}}$$
   - **结论**：即便通道基数完全相同，倒瓶颈块的峰值激活内存仍是标准瓶颈块的 $407.68 / 70.56 \approx \mathbf{5.78\times}$。这也是第 10–11 讲 MCUNet / TinyEngine 必须引入 In-place Depthwise Conv 与 Patch-by-Patch 推理的根本原因。
{% enddetails %}

{% details 自测推导 2：DARTS 二阶近似有限差分证明与 ProxylessNAS 期望延迟梯度 %}
**题目**：
1. 证明 DARTS 中为何中心有限差分 $\frac{\nabla_\alpha \mathcal{L}_{\text{train}}(w^+, \alpha) - \nabla_\alpha \mathcal{L}_{\text{train}}(w^-, \alpha)}{2\epsilon}$ 可以精确近似混合海森-向量积 $\nabla^2_{\alpha, w} \mathcal{L}_{\text{train}}(w, \alpha) v$（给出泰勒展开阶数）；
2. 在 ProxylessNAS 某一可学习块中，仅有 2 个候选算子：`MB3_3x3`（查表延迟 $2.0\text{ ms}$）与 `MB6_7x7`（查表延迟 $6.0\text{ ms}$）。若当前架构参数 $\theta = [0, 0]$，超参数 $\lambda_2 = 0.5$，计算延迟惩罚项对 $\theta_1, \theta_2$ 的精确梯度并判断下一步更新方向。

**完整解答**：
1. **有限差分泰勒展开证明**：  
   将向量值函数 $g(w) \triangleq \nabla_\alpha \mathcal{L}_{\text{train}}(w, \alpha)$ 在点 $w$ 处沿方向 $v$ 做泰勒展开（设 $w^\pm = w \pm \epsilon v$）：
   $$g(w + \epsilon v) = g(w) + \epsilon\, \frac{\partial g(w)}{\partial w} v + \frac{\epsilon^2}{2} \nabla^2_w g(w)[v, v] + O(\epsilon^3)$$
   $$g(w - \epsilon v) = g(w) - \epsilon\, \frac{\partial g(w)}{\partial w} v + \frac{\epsilon^2}{2} \nabla^2_w g(w)[v, v] + O(\epsilon^3)$$
   两式相减（偶次项完全抵消！）并除以 $2\epsilon$：
   $$\frac{g(w + \epsilon v) - g(w - \epsilon v)}{2\epsilon} = \frac{\partial g(w)}{\partial w} v + O(\epsilon^2) = \nabla^2_{\alpha, w} \mathcal{L}_{\text{train}}(w, \alpha)\, v + O(\epsilon^2)$$
   其截断误差高达二阶精度 $O(\epsilon^2)$，同时完全避免了显式构造 $|\alpha|\times |w|$ 维混合海森矩阵。
2. **ProxylessNAS 延迟梯度数值计算**：
   - $\theta = [0, 0] \implies p_1 = p_2 = 0.5$；
   - 当前块期望延迟：$\mathbb{E}[\text{lat}] = 0.5 \times 2.0 + 0.5 \times 6.0 = 4.0\text{ ms}$；
   - 由公式 $\frac{\partial (\lambda_2 \mathbb{E}[\text{lat}])}{\partial \theta_k} = \lambda_2 p_k (F_k - \mathbb{E}[\text{lat}])$：
     $$\frac{\partial \mathcal{L}_{\text{lat}}}{\partial \theta_1} = 0.5 \times 0.5 \times (2.0 - 4.0) = \mathbf{-0.5}$$
     $$\frac{\partial \mathcal{L}_{\text{lat}}}{\partial \theta_2} = 0.5 \times 0.5 \times (6.0 - 4.0) = \mathbf{+0.5}$$
   - 执行梯度下降 $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}_{\text{lat}}$ 后，$\theta_1$ 增大（偏向更快的 `MB3_3x3`），$\theta_2$ 减小（抑制更慢的 `MB6_7x7`），且两梯度之和恒为 $0$（源于 Softmax 平移不变性）。
{% enddetails %}

{% details 自测思考 3：面向多端异构部署的 NAS 架构选型实战 %}
**题目**：某团队需要把同一套视觉检测骨干网络分别部署到三种硬件目标：（A）NVIDIA H100 云端推理集群；（B）iPhone 移动 NPU；（C）256 KB SRAM / 1 MB Flash 的 STM32 MCU。请你结合本讲知识，分别说明在**搜索空间、搜索策略与硬件延迟/资源代理模型**上应如何做出差异化工程设计。

**完整解答**：
1. **搜索空间选型**：
   - **三端均优先采用 Network-level 链式搜索空间**而非碎片化的 Cell-level（避免多分支同步与内存碎片）；
   - **目标 A（H100）**：偏向大通道宽度、较浅深度与常规卷积/大核（高算术强度以吃满 Tensor Core），避免低效细碎的 DW-Conv；
   - **目标 B（移动端）**：采用 MobileNetV2/V3 风格倒瓶颈弹性空间，重点搜索每层扩张倍率 $t \in \{3, 6\}$、卷积核 $\{3, 5, 7\}$ 与弹性深度；
   - **目标 C（STM32 MCU）**：必须先运行 **TinyNAS 搜索空间优化**，针对 256 KB SRAM / 1 MB Flash 联合扫描输入分辨率 $R$ 与宽度倍率 $W$，筛选出合法子网 FLOPs CDF 最优的紧凑空间（通常需要较低输入分辨率如 $128\sim 160$ 及早期层小扩张倍率以避开峰值激活陷阱）。
2. **搜索策略与超网复用**：
   - 若面向单一固定硬件，可采用 **ProxylessNAS（二值门可微搜索）** 在目标数据集上直接端到端搜索；
   - 若需同时覆盖 A、B、C 三端及未来多款衍生芯片，最佳方案是训练一个 **Once-for-All（OFA）权重共享超网**，之后在冻结的超网之上针对每端硬件约束分别运行**进化搜索（Evolutionary Search）**，单端特化耗时可降至分钟级且零重训成本。
3. **硬件代理模型选型**：
   - **目标 C（MCU）**：单核顺序执行，**层粒度 LUT + 静态峰值 SRAM/Flash 解析计算器**精准度极高；
   - **目标 B（移动 NPU）**：以算子级 LUT 为主，对融合块（如 `MBConv` 整块作为 LUT 基本项）整体测时以吸收内部 `Conv+BN+ReLU` 融合效应；
   - **目标 A（H100 TensorRT）**：跨层融合、图优化与并发流效应显著，建议采集数千个完整子网在 TensorRT 下的实测延迟，训练 **MLP/GNN 端到端延迟预测器**替代简单累加 LUT。
{% enddetails %}
