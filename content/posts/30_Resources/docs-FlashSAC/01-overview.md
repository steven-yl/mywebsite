---
title: "1. 总体架构与知识地图"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "FlashSAC 总体架构与知识地图。"
summary: "FlashSAC 总体架构与知识地图。"
tags: [FlashSAC, RL, robots]
categories: [docs FlashSAC]
series: [flashsac-docs]
weight: 1
series_weight: 1
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 1. 总体架构与知识地图

[返回索引](README.md) · [下一章：算法](02-algorithm.md)

## 1.1 项目解决什么问题

目标是在高自由度、连续动作机器人任务中，同时提高：

1. **样本效率**：off-policy 回放让同一转移可被重复学习；
2. **数值稳定性**：双 Q、目标网络、分布式价值、归一化和固定范数共同限制漂移；
3. **墙钟速度**：大批量并行仿真、融合双 critic、编译关键路径和设备感知 buffer 降低耗时；
4. **环境覆盖**：把 CPU Gym 环境、Torch GPU 环境和 JAX/MJX 环境统一为 Gymnasium vector API。

它适合有连续有界动作、可获得状态向量、交互昂贵或希望复用经验的控制任务。离散动作、端到端像素、严格 on-policy 约束或没有 replay 容量的场景，不是当前代码的直接目标。

## 1.2 目录职责和依赖方向

| 层 | 目录/文件 | 作用 | 依赖关系 |
|---|---|---|---|
| 入口 | `train.py`, `play_isaaclab.py` | 组装配置、环境、agent，驱动生命周期 | 只调用公共工厂和接口 |
| 配置 | `configs/`, `scripts/` | Hydra 默认值、环境覆盖、推荐启动组合 | 注入入口与 agent，不含算法逻辑 |
| agent | `flash_rl/agents/` | 抽象接口、随机基线、FlashSAC 生命周期 | 依赖网络、更新、buffer |
| 算法网络 | `agents/flashSAC/` | 层、actor/critic/温度、损失与更新 | 依赖 PyTorch 与通用 `Network` |
| 通用工具 | `agents/utils/` | checkpoint、EMA、调度器、奖励尺度、诊断指标、pytree | 不依赖具体环境 |
| 数据 | `flash_rl/buffers/` | NumPy/Torch 环形 replay、n-step、segment tree | 依赖 Gym space |
| 环境 | `flash_rl/envs/` | 后端工厂、协议桥接、任务实现 | 可选依赖各模拟器 |
| 输出 | `common/logger.py`, `evaluation.py` | 均值聚合、W&B/TensorBoard、评估、视频 | 依赖统一 agent/env 接口 |

依赖基本单向：入口 → 工厂 → agent/env → 细节实现。环境与算法通过 `(observation, action, reward, terminated, truncated, info)` 解耦。

## 1.3 端到端状态机

```mermaid
sequenceDiagram
  participant Env as VectorEnv
  participant Loop as train.py
  participant Agent as FlashSACAgent
  participant Replay as TorchUniformBuffer
  participant Nets as Actor/Critic/Temp
  Loop->>Env: reset()
  Loop->>Agent: sample_actions(prev.next_observation)
  Agent-->>Loop: tanh(mean + std * repeated_noise)
  Loop->>Env: step(action)
  Env-->>Loop: next_obs, r, terminated, truncated, info
  Loop->>Loop: done 时以 info.final_obs 写入 replay
  Loop->>Agent: process_transition(t)
  Agent->>Replay: n-step 聚合并写环形数组
  Agent->>Agent: 更新 discounted-return 统计
  loop update_counter >= 1
    Loop->>Agent: update()
    Replay-->>Agent: uniform batch
    Agent->>Nets: actor/temp（按周期）→ critic → target EMA
  end
```

关键点是 `SameStep` 自动 reset：环境返回给下一轮控制的 `next_observation` 已是新 episode 首帧，而 replay 需要终止 episode 的真正末帧 `info["final_obs"]`。训练循环保留两份 next observation，分别服务学习与继续交互。

## 1.4 知识结构

```text
强化学习基础
├─ MDP、return、Bellman bootstrap
├─ off-policy + replay
└─ actor–critic / maximum entropy
   ├─ tanh-squashed Gaussian + reparameterization
   ├─ automatic temperature
   └─ clipped double-Q
FlashSAC 稳定化
├─ categorical return distribution + C51 projection
├─ BatchNorm + residual MLP + RMSNorm
├─ unit-norm parameter projection
├─ delayed actor update + target critic EMA
└─ reward scale constrained by return variance/max
FlashSAC 探索
└─ truncated-zeta duration + repeated Gaussian noise
系统工程
├─ vector env / SameStep autoreset / asymmetric observation
├─ CPU vs GPU simulator and replay placement
├─ AMP / fused Adam / TF32 / torch.compile
└─ Hydra / logging / evaluation / checkpoint
机器人任务
├─ locomotion: PD、命令跟踪、domain randomization
└─ manipulation: Cartesian delta action、IK、keypoint reward
```

## 1.5 方案对比与选择

| 维度 | FlashSAC | 标准 SAC | PPO | TD3 | 适用判断 |
|---|---|---|---|---|---|
| 数据复用 | replay，强 | replay，强 | rollout 后有限 epoch | replay，强 | 仿真/真机样本贵时偏 off-policy |
| 探索 | 随机策略 + 时间相关噪声 | 随机策略 | 随机策略 | 外加噪声的确定性策略 | 高频机器人动作受益于平滑噪声 |
| critic | 双 categorical Q | 双标量 Q | value | 双标量 Q | 回报尺度可控且重视稳定性时 categorical 有利 |
| 熵 | 自动温度 | 自动/固定 | entropy bonus | 无最大熵目标 | 多模态/探索需求强时 SAC 系更合适 |
| 并行模式 | CPU/GPU 两套路径 | 实现相关 | 通常大规模 rollout | 实现相关 | FlashSAC 明确优化大批 GPU 模拟器 |
| 复杂度 | 高 | 中 | 中 | 低至中 | 快速原型可先 SAC/TD3；追求项目目标用 FlashSAC |

### 内部实现选择

| 选择 | 优点 | 代价/边界 | 推荐场景 |
|---|---|---|---|
| Torch buffer on GPU | 采样后无需 H2D，大并行吞吐高 | 大显存；小批量 kernel 开销明显 | 1024 个 GPU env、batch 2048 |
| Torch buffer on CPU + pinned memory | 节省显存，non-blocking 传输 | 每批 H2D | 单个 CPU env、batch 512 |
| AMP | 大模型/大批量更快、省带宽 | GradScaler 同步和 FP16 风险 | GPU 模拟器；CPU/小 batch 关闭 |
| asymmetric observation | actor 只见可部署信息，critic 用特权状态 | 必须保证 actor 特征位于拼接前缀 | sim-to-real / teacher-like critic |
| target EMA | 目标平滑 | 产生滞后 | 当前 FlashSAC 默认 `tau=.01` |
| categorical critic | 有界分类损失、表达分布 | 支撑裁剪、bin 数和尺度需匹配 | 归一化回报和统一超参 |

## 1.6 优点、限制和风险

优势：单套网络可跨低/高维状态任务；所有 critic ensemble 运算融合进一个张量；环境层隔离 Torch/JAX/NumPy；归一化、支撑区间和输出分布形成闭环；checkpoint 包含网络、optimizer、scheduler、temperature、reward stats、GradScaler 和 replay。

限制与审计发现：

- `learning_rate_decay_rate` 真正生效；`learning_rate_warmup_rate` 仅决定 warmup 步数；配置名容易被误解为斜率。
- `Network.update_step` 会存档但默认更新逻辑从不递增它；真正恢复训练节拍靠 `FlashSACAgent._update_step`。
- actor 更新中一次前向拼接 current/next observation，但只使用 current 半段的动作和 log-prob；next 半段看似用于稳定 BatchNorm 统计，而非 loss。
- critic 前向同样拼 current/next 输入；target 与 online critic 的 BN 都会据拼接批次更新统计。target 参数 EMA 只覆盖 parameters，不覆盖 BN running buffers；其 running stats 由 target forward 自行演进。
- `temperature_loss = alpha * (H-H_target)` 与常见直接优化 `log(alpha)` 的表达不同，但通过 `alpha=exp(log_temp)` 保证正值；其梯度还会多乘一个 `alpha`。
- `NpyPrioritizedBuffer` 整段被三引号注释，`SegmentTree` 只是保留工具；不能宣称项目启用了 PER。

