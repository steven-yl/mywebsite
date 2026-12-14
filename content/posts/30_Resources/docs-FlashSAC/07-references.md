---
title: "7. 参考资料与延伸阅读"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "FlashSAC 参考资料与延伸阅读。"
summary: "FlashSAC 参考资料与延伸阅读。"
tags: [FlashSAC, RL, robots]
categories: [docs FlashSAC]
series: [flashsac-docs]
weight: 7
series_weight: 7
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 7. 参考资料与延伸阅读

[上一章：API](06-api-reference.md) · [返回索引](README.md)

以下优先列论文原文、官方文档和官方开源仓库。链接用于理解概念与追踪上游；项目实际依赖版本仍以 `pyproject.toml`/`uv.lock` 为准。

## 7.1 FlashSAC 与直接理论来源

| 主题 | 论文/资料 | 与本项目关系 |
|---|---|---|
| FlashSAC | [FlashSAC 论文（arXiv:2604.04539）](https://arxiv.org/abs/2604.04539)、[项目页](https://holiday-robot.github.io/FlashSAC/)、[官方代码](https://github.com/Holiday-Robot/FlashSAC) | 总算法、统一熵目标、单位范数、噪声重复、实验 |
| SAC | [Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL](https://arxiv.org/abs/1801.01290) | 最大熵 actor–critic 与 reparameterized policy |
| SAC 自动温度 | [Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905) | constrained entropy 与 temperature tuning |
| clipped double-Q / delay | [Addressing Function Approximation Error in Actor-Critic Methods](https://arxiv.org/abs/1802.09477) | 双 critic 取 min、延迟 policy update、target smoothing 思想 |
| distributional RL | [A Distributional Perspective on Reinforcement Learning](https://proceedings.mlr.press/v70/bellemare17a.html) | 固定 atoms、categorical Bellman projection、交叉熵 |
| BatchNorm in off-policy RL | [CrossQ](https://arxiv.org/abs/1902.05605)、[OpenReview](https://openreview.net/forum?id=Z5rhPej0V7) | current/next 拼 batch 与 BN 稳定化背景 |
| weight normalization scaling | [Scaling Off-Policy RL with Batch and Weight Normalization](https://arxiv.org/abs/2502.07523) | 参数范数、有效学习率、较高 UTD 稳定性 |
| actor BC regularizer | [TD3+BC: A Minimalist Approach to Offline RL](https://arxiv.org/abs/2106.06860)、代码注释链接的 [ReBRAC](https://arxiv.org/abs/2306.02451) | `actor_bc_alpha` 可选项的背景；默认关闭 |
| smooth exploration | [Smooth Exploration for Robotic Reinforcement Learning](https://proceedings.mlr.press/v164/raffin22a.html) | 时间相关噪声为何适合机器人控制 |
| action noise | [Action Noise in Off-Policy Deep RL](https://arxiv.org/abs/2206.03787) | Gaussian/OU 噪声、尺度与 state coverage 的对比背景 |

官方项目页对 FlashSAC 三组设计的概括最适合快速阅读；本系列文档的公式则以当前源码逐表达式复核，而非只复述论文。

## 7.2 网络与优化概念

| 主题 | 资料 | 对应代码 |
|---|---|---|
| BatchNorm | [Batch Normalization](https://proceedings.mlr.press/v37/ioffe15.html) | `UnitBatchNorm`, `EnsembleUnitBatchNorm` |
| RMSNorm | [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) | post-norm layers |
| residual network | [Deep Residual Learning](https://arxiv.org/abs/1512.03385) | `FlashSACBlock` skip connection |
| orthogonal initialization | [Exact solutions to nonlinear dynamics of learning](https://arxiv.org/abs/1312.6120) | 所有 UnitLinear 初始权重 |
| Adam | [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) | actor/critic/temp optimizer |
| warmup/cosine schedule | [SGDR](https://arxiv.org/abs/1608.03983)、[Optax schedules](https://optax.readthedocs.io/en/latest/api/optimizer_schedules.html) | warmup cosine 实现/注释语义 |
| running variance | [Parallel algorithm for variance](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm) | `RunningMeanStd` moments 合并 |

## 7.3 PyTorch 与 Gymnasium 官方文档

- [PyTorch `torch.compile`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)：mode、graph capture、重编译边界。
- [PyTorch Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html) 与 [AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)：`autocast`、`GradScaler` 的正确组合。
- [PyTorch `BatchNorm1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html) 和 [`rms_norm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.rms_norm.html)：本项目自定义层的参照。
- [Gymnasium Vector API](https://gymnasium.farama.org/api/vector/) 与 [Autoreset modes](https://farama.org/Vector-Autoreset-Mode)：SameStep、`final_obs`、`final_info` 的关键语义。
- [Gymnasium handling time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)：terminated 与 truncated 为何不能合成一个 critic mask。
- [Hydra composition](https://hydra.cc/docs/advanced/defaults_list/) 与 [OmegaConf variable interpolation](https://omegaconf.readthedocs.io/en/latest/usage.html#variable-interpolation)：配置 defaults、resolver 与 override。

## 7.4 模拟器与 benchmark 开源项目

| 后端 | 官方资料 | 本仓库 adapter |
|---|---|---|
| IsaacLab | [IsaacLab GitHub](https://github.com/isaac-sim/IsaacLab)、[文档](https://isaac-sim.github.io/IsaacLab/) | `envs/isaaclab.py` |
| MuJoCo Playground | [google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground) | `envs/mujoco_playground.py` |
| ManiSkill | [haosulab/ManiSkill](https://github.com/haosulab/ManiSkill)、[文档](https://maniskill.readthedocs.io/) | `envs/maniskill.py` |
| Genesis | [Genesis-Embodied-AI/Genesis](https://github.com/Genesis-Embodied-AI/Genesis)、[文档](https://genesis-world.readthedocs.io/) | `envs/genesis.py`, `genesis_envs/` |
| HumanoidBench | [HumanoidBench](https://github.com/carlosferrazza/humanoid-bench)、[论文](https://arxiv.org/abs/2403.10506) | `envs/humanoid_bench.py` |
| MyoSuite | [facebookresearch/myosuite](https://github.com/facebookresearch/myosuite)、[论文](https://arxiv.org/abs/2209.14969) | `envs/myosuite.py` |
| MuJoCo | [MuJoCo](https://github.com/google-deepmind/mujoco)、[Gymnasium MuJoCo](https://gymnasium.farama.org/environments/mujoco/) | `envs/mujoco.py` |
| Meta-World | [Farama-Foundation/Metaworld](https://github.com/Farama-Foundation/Metaworld)、[论文](https://arxiv.org/abs/1910.10897) | `envs/metaworld.py` |
| DeepMind Control | [google-deepmind/dm_control](https://github.com/google-deepmind/dm_control)、[Control Suite paper](https://arxiv.org/abs/1801.00690) | `envs/dmc.py` |
| D4RL | [Farama D4RL](https://github.com/Farama-Foundation/D4RL)、[论文](https://arxiv.org/abs/2004.07219) | `envs/d4rl.py`；本仓库依赖 fork |

## 7.5 机器人控制与环境设计

- [legged_gym](https://github.com/leggedrobotics/legged_gym)：GPU 批量四足 locomotion、reward shaping、domain randomization 的经典开源参照。
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl)：Isaac 并行 locomotion 训练和随机 episode 起点背景。
- [Genesis locomotion examples](https://github.com/Genesis-Embodied-AI/Genesis/tree/main/examples/locomotion)：`go2_walk_easy.py` 注明的上游来源。
- [Genesis Backflip](https://github.com/ziyanx02/Genesis-backflip)：`go2_backflip.py` 注明的任务来源。
- [Damped least-squares inverse kinematics](https://www.cs.cmu.edu/~15464-s13/lectures/lecture6/iksurvey.pdf)：Panda `Manipulator._dls_ik` 的数学背景。
- [Domain Randomization for Transferring Deep Neural Networks](https://arxiv.org/abs/1703.06907)：摩擦、质量、COM、motor/gain 随机化的 sim-to-real 原理。

## 7.6 实用教程/博客

- [Google Research：Soft Actor-Critic for Robotics](https://research.google/blog/soft-actor-critic-deep-reinforcement-learning-for-robotics/)：最大熵目标与真实机器人动机的直观说明。
- [Spinning Up SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html)：标量 SAC 公式与伪代码，可用于对照 FlashSAC 增量设计。
- [CleanRL SAC implementation](https://docs.cleanrl.dev/rl-algorithms/sac/)：单文件 PyTorch SAC 基线，便于隔离 categorical/BN/unit-norm 带来的差异。
- [Distributional RL book](https://www.distributional-rl.org/)：从 Bellman distribution 到 categorical/quantile 方法的系统讲解。

## 7.7 表示诊断函数引用

`agents/utils/metric.py` 自带的源链接值得保留，但这些指标默认未接线：

- dormant neurons / ReDo：[ReDo](https://arxiv.org/abs/2302.12902) 与 [参考实现](https://github.com/google/dopamine/tree/master/dopamine/labs/redo)。
- effective rank：[Roy & Vetterli 2007](https://ieeexplore.ieee.org/document/7098875)；PCA approximate rank：[Understanding and Improving Layer Normalization](https://arxiv.org/abs/1911.07013) 所属表示分析脉络；代码 docstring 还链接 Yang、Kumar、Lyle 等定义。
- DR3 feature dot：[DR3: Value-Based Deep RL Requires Explicit Regularization](https://arxiv.org/abs/2112.04716)。

使用这些函数前应先改造其参数字典命名和 actor/critic forward 假设，详见 [第 3.9 节](03-implementation.md#39-通用辅助模块)。
