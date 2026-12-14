---
title: PNC-轨迹优化规划
date: 2026-12-12T00:00:00+08:00
draft: false
authors:
  - Steven
description: 自动驾驶轨迹优化：Frenet/Cartesian、DP/QP、SQP、iLQR/DDP 与 CHOMP/STOMP/TrajOpt。
summary: 由 jl/jl2 面试草稿蒸馏：坐标选择、路径速度解耦、DP+QP、非线性轨迹优化与机械臂轨迹优化方法。
tags:
  - PNC
  - 自动驾驶
  - 规划
  - 轨迹优化
  - QP
  - iLQR
  - Frenet
categories:
  - planning-control
series:
  - PNC系列
weight: 3
series_weight: 3
hiddenFromHomePage: false
seriesNavigation: false
hiddenFromSearch: false
---

> 由 Inbox `jl`/`jl2` 面试知识体系草稿蒸馏。主题：自动驾驶**轨迹优化**（搜索/采样的下游）。相关：[[PNC-搜索与采样规划]]、[[PNC-车辆模型与控制]]。

## 一、Frenet 与 Cartesian 坐标

### Frenet

相对参考线描述状态：$s$（纵向距离）、$l$（横向偏移）。优点：道路结构表达自然、易分离横纵向、易构造车道边界约束。缺点：大曲率数值问题、投影可能不唯一、路口/无结构道路表达困难、障碍物投影畸变。

### Cartesian

直接在世界系规划 $x,y,\theta,v$。优势：几何直接、适合路口/停车/开放空间、不依赖参考线质量。不足：道路规则约束复杂、搜索维度高。

### 路径速度解耦

路径 $l=l(s)$ + 速度 $s=s(t)$ 组合成 $x(t),y(t)$。优势：问题规模小、工程稳定、易转 DP+QP。不足：横纵向耦合丢失、动态交互次优、速度变化影响路径可执行性、高动态需联合优化。

## 二、DP/QP 轨迹规划

典型流程：**DP 搜索粗路径/粗速度 → QP 连续优化**。

### 路径 DP / QP

路径 DP 在 $(s,l)$ 空间采样，节点代价含横向偏移、平滑性、障碍物距离、车道偏好、历史一致性；边代价用多项式连接的一/二/三阶导数与碰撞代价。

路径 QP 目标：

$$
J = \sum_i w_l l_i^2 + w_{dl}(l_i')^2 + w_{ddl}(l_i'')^2 + w_{dddl}(l_i''')^2
$$

约束 $l_i^{\min}\le l_i\le l_i^{\max}$，可加初始状态、曲率、横向加速度、终端状态约束。

### 速度 DP / QP

速度 DP 在 $s$-$t$ 图搜索，障碍物预测轨迹投影成 ST 占用区；代价含障碍物风险、速度偏差、加速度、jerk、通行效率、跟车距离。速度 QP 优化 $s,\dot s,\ddot s$，约束单调性、速度/加速度/jerk 边界、障碍物 ST 边界、初始状态。

### 软约束

加松弛变量 $g(x)\le s,\ s\ge0$，目标加 $J_{\text{slack}}=\rho s^2$。用途：避免无解、处理边界冲突、保留最小可行性。但**碰撞等安全硬约束不能完全依赖软约束**。

面试追问清单：DP 节点/边代价如何设计？障碍物边界如何投影到 Frenet？大曲率下 Frenet 有什么问题？QP 无解时如何软化约束？路径速度分开规划损失什么？如何横纵向联合规划？

## 三、非线性优化

### SQP

将非线性问题 $ \min_x f(x),\ g(x)=0,\ h(x)\le0 $ 用 QP 近似：每轮约束一阶线性化、拉格朗日函数二阶近似、解 QP 子问题、line search / trust region 更新、检查 KKT 条件。

优势：处理一般非线性目标与约束、局部收敛好、适合非线性轨迹优化与 NMPC。问题：依赖初值、可能局部最优、非凸障碍约束可能不可行、计算确定性弱于凸 QP。

需掌握：可行初值、Hessian 近似、BFGS、Merit function、Trust region、KKT residual、非凸局部最优。

### iLQR

动力学 $x_{t+1}=f(x_t,u_t)$，目标 $J=\sum_t l(x_t,u_t)+l_f(x_T)$。迭代：前向 rollout → 动力学线性化 → 代价二次展开 → 反向 Riccati 递推 → 得到前馈 $k_t$ 与反馈增益 $K_t$ → line search → 重复。

$$
u_t^{new} = u_t + \alpha k_t + K_t(x_t^{new}-x_t)
$$

优点：对非线性动力学效率高、同时获得反馈增益、适合局部轨迹优化。缺点：对初值敏感、原始形式不方便处理复杂不等式约束（需 barrier/penalty/augmented Lagrangian/constrained iLQR）、易局部最优。

### DDP

相比 iLQR 保留动力学二阶项，理论精度更高，但计算复杂度更大。

## 四、其他轨迹优化（CHOMP / STOMP / TrajOpt）

- **CHOMP**：用代价梯度对轨迹平滑与避障优化。
- **STOMP**：随机扰动估计轨迹更新，不需显式计算代价梯度。
- **TrajOpt**：连续凸化把碰撞与平滑转成一系列凸优化问题。

三者机械臂轨迹优化常见，也可用于移动机器人。

## 相关笔记

- [[PNC-搜索与采样规划]] — 上游的粗路径/基元搜索
- [[PNC-车辆模型与控制]] — 轨迹的可执行性约束来源
- [[00-robots系列索引]] — CHOMP/STOMP/TrajOpt 在机械臂的对应应用
