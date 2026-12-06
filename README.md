# MIT 6.5940：TinyML & Efficient AI Computing（Fall 2026 中文双版本）

基于 MIT HAN Lab 韩松教授 2026 秋季最新课程 [MIT 6.5940 (Fall 2026)](https://hanlab.mit.edu/courses/2026-fall-65940) 构建的中文双版本学习站。全站严格逐讲展开全部 **20 节最新 Fall 2026 课程讲义（L01–L20）** 与 **Lab 1 GPU 源码实战**（双版本共 44 页），完整保留 100 张原版讲义核心架构与实测图示，并配备量化与长上下文 KV Cache 交互实验室。

## 在线阅读

- 交互精学版：https://seanium.github.io/mit-65940-2026-cn/guide/
- 讲义精译版：https://seanium.github.io/mit-65940-2026-cn/

## 课程结构（22 节 / 双版本共 44 页）

- **模块 I（L01–L09）**：高效计算导论、神经网络计算基础、模型剪枝 I/II、模型量化 I/II（PTQ/QAT）、NAS I/II（ProxylessNAS/OFA）、知识蒸馏与紧凑架构
- **模块 II（L10–L15）**：MCUNet、TinyEngine 编译引擎、Transformer 与 LLM 计算特征、LLM 部署（SmoothQuant/AWQ/QServe）、LLM 后训练、长上下文 LLM（StreamingLLM/稀疏注意力）
- **模块 III（L16–L20 + Lab 1）**：高效 ViT 与多模态、扩散模型加速 I/II（SVDQuant/SANA）、分布式训练 I/II（ZeRO/TP/PP）及 Fall 2026 官方 `lab1_gpu_basics` 源码剖析

## 本地构建

```bash
npm install
npm run build
```
