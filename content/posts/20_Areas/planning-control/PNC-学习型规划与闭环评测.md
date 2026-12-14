---
title: PNC-学习型规划与闭环评测
date: 2026-12-12T00:00:00+08:00
draft: false
authors:
  - Steven
description: 学习型决策规划、数据闭环、One-shot/Diffusion/Flow Matching 轨迹生成、后训练与闭环评测。
summary: 由 jl/jl2 面试草稿蒸馏：场景编码、Query-based、多模轨迹、数据闭环、轨迹生成模型、PPO/GRPO 与四级评测指标。
tags:
  - PNC
  - 自动驾驶
  - 学习型规划
  - Diffusion
  - Flow Matching
  - 评测
categories:
  - planning-control
series:
  - PNC系列
weight: 6
series_weight: 6
hiddenFromHomePage: false
seriesNavigation: false
hiddenFromSearch: false
---

> 由 Inbox `jl`/`jl2` 面试知识体系草稿蒸馏。主题：**学习型决策规划、轨迹生成与闭环评测**。相关：[[PNC-决策与交互决策]]、[[PNC-轨迹优化规划]]、[[00-diffusion-flow系列索引]]。

## 一、Learning-based 决策规划

### 输入表征与场景编码

常见输入：自车历史状态、周围车辆历史轨迹、行人/骑行者、车道中心线、道路边界、红绿灯、导航、交通规则、历史规划轨迹、场景标签。

场景编码：
- **Raster**：地图与目标投影为栅格，兼容 CNN、直观；缺点分辨率损失、计算量大、几何精度受限。
- **Vector**：折线/轨迹点/地图元素作向量 token，几何精度高、计算高效、适合 Transformer（VectorNet、Polyline Transformer、GNN、BEV、token 表征）。

### Query-based 架构

可学习 query $Q=\{q_1,\dots,q_N\}$ 经 cross-attention 与场景 token 交互，表示目标实例/轨迹模式/决策意图/时间段/行为候选。需处理：Query collapse、模式重复、模式与概率不一致、长尾缺失、query 数量与计算量平衡。

追问：query 数量设置？collapse 处理？如何保证多样性？Hungarian matching？多模概率标定？如何与规则安全层融合？

### 多模轨迹与损失

输出 $\{(\tau_i,p_i)\}_{i=1}^{K}$，损失 $L=L_{\text{classification}}+\lambda L_{\text{regression}}$。训练：Winner-takes-all、Best-of-K、MDN、Hungarian matching、Variety loss。

### Collision Loss

$$
L_{\text{collision}}=\sum_{t,j}\max(0,d_{\text{safe}}-d_{t,j})^2
$$

工程上考虑几何包络、车身朝向、时变安全距离、预测概率、场景类别、hard negative mining、与回归损失的梯度平衡。权重过大 → 过度保守、降多模性、牺牲效率、轨迹推向边界，需同时监控安全/效率/舒适性/轨迹分布。

## 二、数据闭环

数据来源：实车/仿真日志、人工驾驶、接管/急刹/远程驾驶、模型不确定性、规则触发、线上指标异常。

场景挖掘触发：TTC 低于阈值、急刹、规划碰撞、控制误差过大、置信度低、多模型不一致、人工接管、长时间无进展。

数据清洗：时间戳对齐、坐标转换、传感器异常、ID 跳变、地图匹配错误、静动态过滤、标签冲突、重复场景、数据泄漏。

数据均衡：类别重采样、难例挖掘、地域/时间/场景阶段均衡、Curriculum learning、Loss reweighting。

版本管理：数据集/场景定义/标签/地图/模型/特征/训练/评测配置版本。

评测闭环层级：离线开环 → Log replay → Reactive simulation → 闭环仿真 → Shadow mode → 小流量灰度 → 全量发布。

## 三、轨迹生成模型

### One-shot

$\tau=f_\theta(c)$ 直接输出轨迹。优点：快、结构简单、易部署、适合高频。问题：单峰回归输出平均轨迹、多模交互表达不足、闭环误差累积、难以测试时代价引导。扩展：多 anchor、query 多模、mixture、goal-conditioned、coarse-to-fine。

### Diffusion

前向 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$。预测目标：噪声 $\epsilon_\theta$、原始轨迹 $x_{0,\theta}$、velocity $v=\alpha_t\epsilon-\sigma_tx_0$（不同参数化影响训练稳定性、梯度尺度、推理误差、条件引导）。

DDPM 随机采样，DDIM 确定性路径可减少步数。Classifier-free guidance：$\epsilon_{guided}=\epsilon_{uncond}+w(\epsilon_{cond}-\epsilon_{uncond})$；引导过强 → 多样性下降、轨迹不自然、分布偏移、数值不稳定。

局限：多步采样时延、训练目标与闭环目标不一致、随机采样可能生成低质量轨迹、多样性与稳定性冲突、需安全筛选与候选评分、闭环分布与训练分布不同。代表：DiffusionDrive（多模 anchor + 截断扩散）、Diffusion Planner（预测规划统一）。

### Flow Matching

学习速度场 $\frac{dx_t}{dt}=v_\theta(x_t,t,c)$，线性路径 $x_t=(1-t)x_0+tx_1$，目标速度 $u_t=x_1-x_0$，训练 $L=\mathbb{E}\|v_\theta-u_t\|^2$。推理 ODE 积分（Euler/Midpoint/Heun/RK4/adaptive）。

关键问题：源分布设计、概率路径、OT coupling、轨迹空间归一化、步数与精度、stochasticity、安全 guidance、多 anchor 模式。

### Diffusion vs Flow Matching

| 维度 | Diffusion | Flow Matching |
|------|-----------|---------------|
| 学习目标 | 去噪/score/velocity | 概率流向量场 |
| 推理 | SDE/ODE 逐步 | ODE 积分 |
| 路径 | 高斯扩散路径 | 线性、OT 等可选 |
| 实时性 | 依赖步数 | 路径直时可少步 |
| 多模 | 强 | 强 |
| 部署难点 | 多步时延、随机性 | ODE 离散误差、路径设计 |

> 实际速度取决于概率路径曲率、网络结构、ODE 求解方法与允许误差，不能简单断言「Flow Matching 一定更快」。

### 两段式生成轨迹架构

第一阶段（意图/粗轨迹）：goal point、behavior anchor、多模粗轨迹、车道级意图、速度 profile。第二阶段（条件生成/优化）：以第一阶段输出为 prior $\tau_0\sim p_{\text{anchor}}(\tau|c)$，再用 Diffusion/Flow Matching 精修 $\tau^\star=\text{Generator}(\tau_0,c)$。优势：缩小搜索空间、提升收敛、保留多模意图、降低不合理模式概率、易融合规则/安全约束。追问：第一阶段错误是否限制第二阶段？如何保持 anchor 多样性？如何防 mode collapse？如何最终安全过滤？

## 四、生成式规划后训练

模仿学习只优化与专家数据的相似性，但专家数据可能次优、缺长尾、不覆盖闭环分布、不直接优化碰撞/效率、无法利用仿真 reward → 用 RL 或 preference optimization。

Reward：$R=w_sR_{safety}+w_pR_{progress}+w_cR_{comfort}+w_rR_{rule}+w_iR_{interaction}$。防 reward hacking（停车避碰撞、激进提进度、压线绕障、牺牲后车）。

PPO：$L^{CLIP}=\mathbb{E}[\min(r_tA_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t)]$；需掌握 GAE、value function、entropy、KL、reward/advantage 归一化、on-policy 效率。

GRPO：同场景采样一组轨迹，组内相对优势 $A_i=\frac{R_i-\mu_R}{\sigma_R+\epsilon}$；不需独立 critic、适合相对比较、可用仿真 reward；问题：多样性不足、模式间 reward 不公平、稀疏奖励方差大、模式坍缩、成本高。

Guidance（推理期调整、不改参数）vs 后训练（更新参数、把安全/效率/偏好写入模型分布）。

## 五、闭环评测

### 评测方式

- **开环**：固定历史预测未来，快、可重复、适合迭代，但模型输出不影响环境、无法反映分布漂移、无法评价交互。
- **Log Replay**：真实日志重跑，他车按历史轨迹、自车偏离后环境不再真实，适合回归、不适合完整交互评估。
- **Reactive Simulation**：他车响应自车（IDM、MOBIL、规则、学习型、多智能体）。

### 四级指标

- **模型指标**：ADE/FDE、Precision/Recall、NLL、minADE/minFDE、calibration、mode coverage。
- **轨迹质量**：碰撞率、越界率、jerk、曲率、动力学可行率、安全距离。
- **闭环驾驶**：route completion、intervention、progress、deadlock、急刹、舒适性、通行效率。
- **量产指标**：百公里急刹/接管/异常停车、远程呼叫率、运营完成率、车辆可用率。

> ADE/FDE 只衡量与专家轨迹距离，不反映碰撞、压线、舒适、动力学、死锁、路线完成、闭环分布漂移。

### 横向对比要求

固定场景集、地图版本、车辆模型、感知预测输入、控制器、随机种子、终止条件、安全规则、硬件环境；报告均值、P95/P99、失败场景分类、长尾场景、置信区间。

## 相关笔记

- [[PNC-决策与交互决策]] — 学习型决策与规则决策的分层融合
- [[PNC-轨迹优化规划]] — 传统优化轨迹作为对照/兜底
- [[00-diffusion-flow系列索引]] — 扩散与流匹配的原理层
- [[00-RL系列索引]] — PPO/GAE 等强化学习基础
