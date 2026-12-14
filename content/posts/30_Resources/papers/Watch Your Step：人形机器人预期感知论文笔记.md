---
title: "Watch Your Step：人形机器人预期感知论文笔记"
subtitle: "用预测落脚点选择地形观察区域"
date: 2026-12-06T00:00:00+08:00
draft: true
authors: [Steven]
description: "整理落脚点预测、局部地形采样、运动策略及交替训练机制。"
tags: [robots, RL, papers]
categories: [robots]
series: [papers系列]
weight: 0
series_weight: 0
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
featuredImageCaption: ""
summary: "根据机器人状态预测未来落脚区域，筛选高程图输入，降低运动控制策略的学习负担。"
---

## 论文与资源

- 标题：*Watch Your Step: Anticipated Perception for Humanoid Locomotion*
- 作者：Matthias Heyrman、Chenhao Li、Ioannis Dadiotis、Marco Hutter。
- [论文 PDF](https://arxiv.org/pdf/2610.29612) · [HTML 全文](https://arxiv.org/html/2610.29612v1)
- [官方项目页](https://leggedrobotics.github.io/watch-your-step/)
- [官方代码](https://github.com/leggedrobotics/foothold-prediction-model)

本文依据本次阅读的论文 v1 与官方 README 整理；网络结构属于论文配置，未在本地运行代码。

<!--more-->

## 主要解决什么问题

完整高程图包含大量与近期落脚无关的信息。策略同时学习走路和筛选地形，会增加学习负担。作者用未来落脚位置引导局部采样，让策略重点观察即将使用的地形。[项目介绍](https://leggedrobotics.github.io/watch-your-step/)

理解示例：机器人接近沟边时，先估计下一步附近的位置，再读取该区域的地面信息，控制策略据此调整动作。这个例子用于解释信息流，不代表预测器能保证落脚安全。

## 框架图与信息流

![官方方法框架图](https://leggedrobotics.github.io/watch-your-step/assets/img/fig2_method.jpg)

图片来自[官方项目页](https://leggedrobotics.github.io/watch-your-step/)，采用远程引用，离线时可能无法显示。

```text
自身状态及速度指令 → FPM → 未来两个落脚点
                              ↓
高程图 ───────────────→ 两个局部地形块
                              ↓
自身状态 + 上次动作 ───→ Actor → 关节目标 → PD 控制
```

每个地形块包含 7×7 个高度，加上两个落脚点的四个坐标，共 102 维。FPM 决定观察区域，Actor 根据观察决定动作。[官方方法说明](https://leggedrobotics.github.io/watch-your-step/)

## 网络模型

| 网络 | 隐藏层与激活 | 用途 |
| --- | --- | --- |
| FPM | 128、128；LayerNorm、LeakyReLU | 70 维状态与指令映射到 4 维落脚坐标 |
| Actor | 512、256、128；ELU | 201 维观测映射到 29 维关节位置偏移 |
| Critic | 512、256、128；ELU | 估计价值，额外读取完整地图，仅训练使用 |

Actor 输入由 70 维状态与指令、29 维上一动作和 102 维局部地形信息组成。主方案采用 MLP，CNN 与注意力编码器用于对比或消融。[论文方法与表 I](https://arxiv.org/html/2610.29612v1#S3)

## 交替训练算法

1. 固定观察身体下方，先训练运动策略 500 次迭代。
2. 运行当前策略，用后续实际落脚位置标注历史状态。
3. 使用 Huber 损失训练 FPM。
4. 用更新后的 FPM 选择地形输入，通过 PPO 继续训练策略。
5. 每隔 500 次策略迭代重新训练 FPM。

这种安排让预测器跟随步态变化。部署时保留 FPM 与 Actor。[论文算法 1](https://arxiv.org/html/2610.29612v1#S3)

## 实验结论与边界

达到地形等级 5，FPM 方法使用 7,500 次迭代，完整地图基线使用 26,100 次。该方法已在 G1 上展示零样本迁移；局部观察可能遗漏侧面障碍，远期落脚预测误差也会增加。论文“成功率”衡量实际前进距离相对指令距离，不是通关次数比例。[实验与局限](https://arxiv.org/html/2610.29612v1#S4)

## 补充理解：ELU 是什么

ELU 是指数线性单元，一种给网络引入非线性的激活函数。以下是通用概念解释，不是论文贡献：

$$
\operatorname{ELU}(x)=
\begin{cases}
x, & x>0,\\
\alpha(e^x-1), & x\leq 0.
\end{cases}
$$

当 α=1 时，正数保持不变，负数平滑趋近 −1。例如 ELU(−1)≈−0.63。ReLU 的负区间输出为零，而 ELU 的负区间仍有梯度；但输入非常负时，其梯度也会变小。ELU 是层之间的运算，不是独立网络。

## 代码与模型入口

根据[官方 README](https://github.com/leggedrobotics/foothold-prediction-model#readme)：

```text
fpm/
  foot_pred/    # 预测模型、标签与重训练调度
  mdp/          # 地形采样、奖励等
  env_cfg.py    # 环境配置
  agents/       # PPO 配置
scripts/
  train.py      # 训练入口
  play.py       # 策略运行与导出
demo/           # 演示策略和 FPM
```

README 列出的依赖为 Isaac Sim 5.1、Isaac Lab 2.3.0 和 rsl-rl-lib 3.3.0。`demo/` 的模型仅供演示，作者明确说明它不代表最终充分训练的策略。以上目录与依赖用于定位代码，后续复现应再次核对仓库版本。

## 阅读启发

我的理解：可以先利用动作预测缩小需要处理的环境范围，再让控制策略学习如何使用这些信息。这个思路适合关注近期接触的任务；若要处理全身碰撞、动态障碍或长距离导航，还需要覆盖相应信息的其他模块。

## 相关笔记

- [[OmniXtreme算法原理详细解析]]
- [[机械臂控制方法]]
- [[RL常见问题问答]]
- [[深度强化学习核心算法公式对比]]
