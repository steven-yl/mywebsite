---
title: PNC-状态估计与优化求解器
date: 2026-12-12T00:00:00+08:00
draft: false
authors:
  - Steven
description: 状态估计（KF/EKF/UKF/RLS）与数值优化求解器（OSQP/qpOASES/Ipopt/ACADO）。
summary: 由 jl/jl2 面试草稿蒸馏：滤波与参数辨识、转向零偏/载重辨识、求解器选型与失败回退。
tags:
  - PNC
  - 自动驾驶
  - 状态估计
  - 卡尔曼滤波
  - 求解器
  - 参数辨识
categories:
  - planning-control
series:
  - PNC系列
weight: 5
series_weight: 5
hiddenFromHomePage: false
seriesNavigation: false
hiddenFromSearch: false
---

> 由 Inbox `jl`/`jl2` 面试知识体系草稿蒸馏。主题：**状态估计与参数辨识** + **数值优化求解器**。相关：[[PNC-车辆模型与控制]]、[[PNC-轨迹优化规划]]。

## 一、状态估计与参数辨识

### Kalman Filter（线性）

$$
x_k=Ax_{k-1}+Bu_k+w_k,\qquad z_k=Hx_k+v_k
$$

流程：状态预测 → 协方差预测 → 创新计算 → Kalman 增益 → 状态更新 → 协方差更新。

### EKF

对非线性 $x_k=f(x_{k-1},u_k)+w_k,\ z_k=h(x_k)+v_k$ 通过 Jacobian 线性化。

### UKF

用 sigma points 传播均值与协方差，避免显式求 Jacobian。适合非线性较强、维度不高、Jacobian 难推导的场景。

### RLS（在线参数辨识）

$$
\theta_k=\theta_{k-1}+K_k(y_k-\phi_k^\top\theta_{k-1})
$$

遗忘因子适应参数缓慢变化。

### 可观测性与工况门限

参数辨识并非任何工况可做：车辆静止无法辨识转向动态、匀速时质量不易观测、直线行驶时部分横向参数不可观、低激励下 RLS 易漂移。

需设计：工况门限、激励判断、参数上下界、更新速率限制、估计置信度、异常冻结。

### 应用：EKF 转向零偏估计

状态含转向零偏 $b_\delta$，$\delta_{\text{real}}=\delta_{\text{sensor}}-b_\delta$，用横摆角速度/运动学模型/横向误差更新偏置。注意：直线低速可观测性弱、轮胎侧偏会污染零偏估计、需门限与工况筛选、参数更新不能过快、避免估计异常直接影响控制。

### 应用：载重（质量）辨识

纵向动力学 $m\dot v=F_{\text{drive}}-F_{\text{brake}}-F_{\text{roll}}-F_{\text{air}}-F_{\text{slope}}$，估计驱动力/坡度/阻力可反推质量。难点：扭矩误差、制动压力非线性、坡度误差、低加速度不可观、风阻滚阻随环境变化。可用 RLS / EKF / 滑动窗口最小二乘 / 多模型滤波 / 工况触发辨识。

## 二、数值优化求解器

### OSQP（凸 QP）

$$
\min_x \tfrac12x^\top Px+q^\top x,\qquad l\le Ax\le u
$$

基于 operator splitting / ADMM，支持稀疏、warm start、固定结构复用分解，适合线性 MPC 与轨迹 QP。

工程优化：预分配内存、固定稀疏结构、只更新数值、状态/控制量归一化、合理 absolute/relative tolerance、监控 primal/dual residual、设最大迭代、准备回退方案。

### qpOASES（Active-set）

适合中小规模 QP、相邻周期问题变化小、强 warm-start、实时 MPC。

### Ipopt（一般 NLP）

内点线搜索过滤法。适合 NMPC、非线性轨迹优化、参数辨识。需提供目标、梯度、约束 Jacobian、Hessian（或近似）、初值。难点：初值敏感、非凸只保证局部解、自动微分与稀疏结构影响性能、终止条件需匹配实时系统、**不能把平均耗时当实时保证，要看 P99 与最坏时间**。

### ACADO（NMPC 代码生成）

Multiple shooting、Condensing、Real-time iteration、Gauss-Newton Hessian、Code generation。

### 求解器选型

| 问题 | 优先选择 |
|------|---------|
| 凸 QP、固定结构、高频 | OSQP、qpOASES |
| 一般 NLP | Ipopt |
| 小规模高频 MPC | 定制 Riccati / condensing |
| 强 warm-start | active-set 或 OSQP |
| 非线性动力学、一般约束 | SQP / Ipopt |
| 局部轨迹优化 | iLQR / DDP |
| 嵌入式确定时延 | 代码生成或定制求解器 |

> 求解器选择取决于凸性、变量规模、稀疏结构、约束类型、warm-start 效果、数值条件、最坏时延与硬件平台。平均耗时不是唯一指标，还要看收敛率、失败率、P99 时延与故障恢复。

### 失败处理与回退

可能状态：最大迭代、primal/dual infeasible、数值异常、非凸、超时、解不满足安全限制。

回退：用上周期控制量 → 降级 LQR/PID → 减小速度 → 安全停车轨迹 → 重新初始化求解器 → 上报故障。

## 相关笔记

- [[PNC-车辆模型与控制]] — 估计与求解器服务的控制对象
- [[PNC-轨迹优化规划]] — SQP/iLQR 与求解器选型的衔接
- [[00-math系列索引]] — 概率论与矩阵分解基础
