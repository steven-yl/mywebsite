---
title: "参考资料与延伸阅读"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "docs-flow_matching 参考资料与延伸阅读。"
summary: "docs-flow_matching 参考资料与延伸阅读。"
tags: [flow matching, tutorial]
categories: [docs flow_matching]
series: [flow-matching-docs]
weight: 6
series_weight: 6
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 参考资料与延伸阅读

> [返回文档索引](README.md)

以下链接按“与本项目代码的直接关系”组织。论文优先使用 arXiv、PMLR 或官方项目页；博客用于建立直觉，不能替代论文中的假设和证明。

## 1. 项目与总览

- [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264)：本仓库配套总指南，覆盖连续、离散和一般几何。
- [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching)：本项目开源仓库。
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)：原始 Flow Matching 论文，重点是条件概率路径和 simulation-free 训练。
- [Diffusion Meets Flow Matching](https://diffusionflow.github.io/)：交互式、博客式直觉材料，用统一视角比较 diffusion、flow matching 和不同预测参数化。
- [Flow-based Deep Generative Models](https://lilianweng.github.io/posts/2018-10-13-flow-models/)：Normalizing Flow/CNF 背景教程。

## 2. 连续 Flow Matching、耦合与插值

- [Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow](https://arxiv.org/abs/2209.03003)：直线路径与 reflow。
- [Building Normalizing Flows with Stochastic Interpolants](https://arxiv.org/abs/2209.15571)：随机插值框架，与 FM 的条件路径观点紧密相关。
- [Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/abs/2302.00482)：minibatch OT coupling，解释更直路径和更少 NFE。
- [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)：图像示例的 skewed timestep 与非均匀采样网格来源。

## 3. CNF、ODE 与似然

- [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366)：神经 ODE 和瞬时变量替换公式。
- [FFJORD: Free-form Continuous Dynamics for Scalable Reversible Generative Models](https://arxiv.org/abs/1810.01367)：Hutchinson trace estimator 在 CNF 中的应用。
- [torchdiffeq](https://github.com/rtqichen/torchdiffeq)：`ODESolver` 的直接数值积分依赖，README 列出支持方法和 adjoint API。
- [PyTorch autograd.grad](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html)：项目 `gradient` 辅助函数的底层接口。

## 4. 离散 Flow Matching

- [Discrete Flow Matching](https://arxiv.org/abs/2407.15595)：离散概率路径、概率速度和 CTMC 采样的主要理论来源。
- [Flow Matching with General Discrete Paths: A Kinetic-Optimal Perspective](https://arxiv.org/abs/2412.03487)：一般离散路径与 kinetic optimality。
- [Generator Matching: Generative Modeling with Arbitrary Markov Processes](https://arxiv.org/abs/2410.20587)：把生成器匹配推广到一般 Markov process。
- [Generative Flows on Discrete State-Spaces](https://arxiv.org/abs/2402.04997)：离散生成流及蛋白质多模态应用。
- [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329)：mask 源分布和离散生成模型的关联背景。
- [Score-Entropy-Discrete-Diffusion](https://github.com/louaaron/Score-Entropy-Discrete-Diffusion)：文本模型、数据和评估代码的重要参考项目。

## 5. 流形与几何

- [Flow Matching on General Geometries](https://arxiv.org/abs/2302.03660)：`GeodesicProbPath` 和一般几何 FM 的直接理论来源。
- [Matching Normalizing Flows and Probability Paths on Manifolds](https://proceedings.mlr.press/v162/ben-hamu22a.html)：流形 CNF、概率路径与切空间向量场。
- [Geomstats](https://github.com/geomstats/geomstats)：更完整的黎曼几何与统计学习开源实现；本项目没有依赖它，但适合扩展更多流形。
- [geoopt](https://github.com/geoopt/geoopt)：PyTorch 黎曼优化库，可对照 exp/log/projection API。
- [PyTorch `torch.func.jvp`](https://docs.pytorch.org/docs/stable/generated/torch.func.jvp.html) 与 [`torch.vmap`](https://docs.pytorch.org/docs/stable/generated/torch.vmap.html)：测地线路径批量求时间导数的底层机制。

## 6. 图像网络与评估

- [U-Net](https://arxiv.org/abs/1505.04597)：encoder-decoder 与 skip connection 的原始工作。
- [Guided Diffusion](https://github.com/openai/guided-diffusion)：图像 UNet 和神经网络辅助函数的直接代码来源。
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)：图像示例 CFG 公式背景。
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)：时间条件 UNet 和 diffusion 参数化背景。
- [Fréchet Inception Distance](https://arxiv.org/abs/1706.08500)：FID 指标来源。
- [TorchMetrics FID](https://lightning.ai/docs/torchmetrics/stable/image/frechet_inception_distance.html)：示例中 `FrechetInceptionDistance` 的接口文档。
- [OpenAI CLIP](https://github.com/openai/CLIP)：`AttentionPool2d` 参考实现。
- [Variational Diffusion Models](https://arxiv.org/abs/2107.00630)：`base2_fourier_features` 注释所指的 VDM 背景。

## 7. 文本 Transformer

- [Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748)：AdaLN-zero、门控残差和时间条件设计来源。
- [facebookresearch/DiT](https://github.com/facebookresearch/DiT)：文本 DDiT block 的代码结构参考。
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)：RoPE 原理。
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)：RoPE 辅助实现参考。
- [PyTorch scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)：DDiT attention 的底层 API。
- [GLIDE](https://github.com/openai/glide-text2im)：时间 embedding 和网络工具参考。
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/) 与 [Transformers](https://huggingface.co/docs/transformers/)：文本数据、GPT-2 tokenizer 和 PPL 评估依赖。

## 8. 分布式训练与工程依赖

- [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)：图像与文本 DDP。
- [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)：GradScaler 与 autocast。
- [PyTorch activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)：图像 UNet 的显存/计算权衡。
- [Submitit](https://github.com/facebookincubator/submitit)：图像 Slurm 提交与自动重排。
- [Hydra](https://hydra.cc/docs/intro/) 与 [hydra-submitit-launcher](https://hydra.cc/docs/plugins/submitit_launcher/)：文本配置和 Slurm launcher。
- [TorchData stateful sampler](https://github.com/pytorch/data/tree/main/torchdata/stateful_dataloader)：文本 `StatefulDistributedSampler` 的来源。
- [Weights & Biases](https://docs.wandb.ai/)：文本训练日志。

## 9. 概念到资料的速查

| 想深入的问题 | 首选资料 |
|---|---|
| 为什么 CFM 与 FM 有相同梯度/最优解 | Flow Matching 原论文、Guide and Code |
| 为什么 OT coupling 能减少 NFE | Minibatch OT-CFM、Rectified Flow |
| 如何计算 CNF likelihood | Neural ODE、FFJORD、torchdiffeq |
| 离散概率速度如何变成 CTMC rate | Discrete Flow Matching、Generator Matching |
| generalized KL 为什么有奇异权重 | Discrete Flow Matching、General Discrete Paths |
| 流形上如何定义路径和速度 | Flow Matching on General Geometries、CNFM on Manifolds |
| 为什么 DiT 使用 AdaLN-zero | DiT 论文与官方代码 |
| RoPE 为什么编码相对位置 | RoFormer、FlashAttention 实现 |
| FID 能否代表生成质量 | FID 原论文；同时结合样本、PPL/entropy 等指标 |

## 10. 引用建议

使用核心连续能力时至少引用 Flow Matching 原论文和 Guide；使用离散路径/solver 时增加 Discrete Flow Matching；使用流形路径时增加 Flow Matching on General Geometries。若实验直接采用 EDM 时间网格、guided-diffusion UNet、DiT/RoPE 或 OT coupling，也应分别引用对应来源。
