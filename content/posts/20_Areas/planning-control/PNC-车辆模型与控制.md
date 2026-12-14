---
title: PNC-车辆模型与控制
date: 2026-12-12T00:00:00+08:00
draft: false
authors:
  - Steven
description: 车辆运动学/动力学模型与 PID、Pure Pursuit、Stanley、LQR、MPC/NMPC 控制。
summary: 由 jl/jl2 面试草稿蒸馏：自行车模型、轮胎模型、带挂车辆、经典控制、MPC、预控制一体化与底盘执行器。
tags:
  - PNC
  - 自动驾驶
  - 控制
  - MPC
  - LQR
  - 车辆动力学
categories:
  - planning-control
series:
  - PNC系列
weight: 4
series_weight: 4
hiddenFromHomePage: false
seriesNavigation: false
hiddenFromSearch: false
---

> 由 Inbox `jl`/`jl2` 面试知识体系草稿蒸馏。主题：**车辆模型与控制**（轨迹的下游可执行性）。相关：[[PNC-轨迹优化规划]]、[[PNC-状态估计与优化求解器]]。

## 一、车辆模型

### 运动学自行车模型

$$
\dot x=v\cos\psi,\quad \dot y=v\sin\psi,\quad \dot\psi=\frac{v}{L}\tan\delta
$$

适用：低速、小侧偏角、非极限工况、计算量低。

### 动力学自行车模型

轮胎侧偏角：

$$
\alpha_f\approx\delta-\frac{v_y+l_fr}{v_x},\qquad \alpha_r\approx-\frac{v_y-l_rr}{v_x}
$$

线性轮胎 $F_{yf}=C_f\alpha_f,\ F_{yr}=C_r\alpha_r$；横向动力学 $m(\dot v_y+v_xr)=F_{yf}+F_{yr}$，横摆动力学 $I_z\dot r=l_fF_{yf}-l_rF_{yr}$。常见状态 $x=[e_y,e_\psi,v_y,r]$。

需掌握：侧偏刚度、质心位置、横摆惯量、纵向/横向速度、横摆角速度、轮胎侧偏角。

### 非线性轮胎模型

- **Pacejka 魔术公式**：$F_y=D\sin\left[C\arctan\left(B\alpha-E(B\alpha-\arctan B\alpha)\right)\right]$，描述线性区到饱和区。
- **Fiala**：描述侧偏力随侧偏角变化及饱和，参数物理意义明确。

### 低速/高速融合模型

$$
x_{k+1}=(1-\lambda(v))f_{\text{kin}}+\lambda(v)f_{\text{dyn}},\qquad \lambda(v)=\frac{1}{1+\exp[-a(v-v_0)]}
$$

保证：状态定义一致、切换连续、Jacobian 连续、参数尺度统一、低速避免除以接近零的速度。

### 带挂车辆模型

铰接角 $\phi=\psi_{\text{tractor}}-\psi_{\text{trailer}}$。关键问题：铰接角过大折叠（jackknife）、挂车响应滞后、高速横摆振荡、载重改变惯量/轮胎参数、倒车开环不稳定、扫掠区域不同。

MPC 约束：转角/转角速度、铰接角、横摆角速度、横向加速度、轮胎侧偏角、道路边界、防侧翻。

**防侧翻**用侧向载荷转移率：

$$
LTR=\frac{F_{z,R}-F_{z,L}}{F_{z,R}+F_{z,L}}
$$

接近 $\pm1$ 意味一侧车轮离地；可据横向加速度、车身高度、轮距、载重、道路横坡、横摆速度设计提前限速与转向干预。

专家表述：

> 对带挂重卡，不能把挂车简单当作几何尾部。挂车运动会通过铰接机构反作用于牵引车，必须显式描述牵引车、挂车横摆和铰接角动力学，并对铰接角、横向加速度、横摆角速度和轮胎侧偏设置安全约束。

## 二、经典控制方法

### PID

$$
u(t)=K_pe(t)+K_i\int e(t)dt+K_d\dot e(t)
$$

需掌握：积分饱和、微分噪声、抗饱和、前馈、增益调度、串级控制。

### Pure Pursuit

$$
\kappa=\frac{2\sin\alpha}{L_d},\qquad \delta=\arctan(L\kappa),\qquad L_d=L_0+k_vv
$$

简单、低速稳定；高速和大曲率精度有限，主要参数是前视距离。

### Stanley

$$
\delta=e_\psi+\arctan\left(\frac{ke_y}{v+\epsilon}\right)
$$

注意：低速数值放大、高速横向误差项减弱、转向延迟与曲率前馈。

### LQR

线性系统 $x_{k+1}=Ax_k+Bu_k$，代价 $J=\sum x_k^\top Qx_k+u_k^\top Ru_k$（可加终端 $x_N^\top Px_N$），Riccati 方程得 $u_k=-Kx_k$。优点：形式清晰、计算量小、局部稳定易分析、适合线性化轨迹跟踪。不足：不直接处理约束、依赖线性化模型。

需掌握：Riccati 方程、可控/可观性、Q/R 物理意义、离散化、增益调度、曲率前馈。

## 三、MPC 与 NMPC

### 基本问题

$$
\min \sum_{k=0}^{N-1}\|x_k-x_k^{ref}\|_Q^2+\|u_k-u_k^{ref}\|_R^2+|\Delta u_k|_S^2
$$

约束 $x_{k+1}=Ax_k+Bu_k$、状态/控制/控制增量上下界。只执行第一个控制量，滚动优化。

核心优势不是「预测未来」，而是有限时域内统一处理：多变量耦合、状态/控制约束、前馈与反馈、未来参考轨迹、障碍物与安全边界。

### 关键设计

状态与控制量选取、预测/控制时域、离散步长、权重归一化、终端代价/约束、warm start、求解超时、降级控制器。

### NMPC

直接用 $x_{k+1}=f(x_k,u_k)$，适合强非线性模型、机器人动力学、高动态、非线性障碍约束。代价：求解时间长、初值敏感、实时确定性差、需自动微分与稀疏优化。

### 时延补偿

时延含感知/定位/规划/控制计算/网络/执行器。用车辆模型把当前状态预测到生效时刻 $x(t+\tau)=f_\tau(x(t),u_{history})$，以预测状态作为控制初值。

### 安全边界 MPC

障碍约束 $g(x_k)\ge d_{\text{safe}}$；实时求解困难时用局部线性化、corridor、半空间约束、slack variable、sequential convexification、signed distance approximation。软约束 $g(x_k)+s_k\ge d_{\text{safe}},s_k\ge0$，目标加 $J_{\text{slack}}=\rho\sum_k s_k^2$。

> Slack 不是允许随意违反安全边界，而是防止数值完全无解；真正硬碰撞边界仍由独立安全层兜底。

## 四、预控制与规划控制一体化

规划选出的轨迹可能：控制器跟不上、转角变化过快、横向误差大、执行器延迟超调、高速动力学不可行。

架构：候选轨迹 $\{\tau_i\}$ → Parallel MPC Rollout → 评分 $S_i=w_1E_{tracking}+w_2U_{control}+w_3R_{saturation}+w_4R_{stability}+w_5R_{safety}$ → 候选选择。

价值：把控制可执行性提前注入决策、避免选几何可行但控制不可行的轨迹、使规划与控制指标一致、提升高速/大曲率/极限工况表现。

> 这不是把控制器复制到规划模块，而是用低成本前向闭环预测评估候选轨迹。需解决线程资源、候选数量、模型一致性、初始控制状态同步与超时降级。

## 五、底盘与执行器控制

转向一阶模型 $\tau\dot\delta+\delta=K\delta_{cmd}$（可加纯时延 $\frac{K}{\tau s+1}e^{-T_ds}$）。需考虑：传动比、零偏、方向盘/前轮角转换、死区、回差、转角速率限制、电机饱和、通信延迟、个体差异。

制动：建压/释放延迟、死区、ABS/ESC 介入、坡度/载重影响。驱动：扭矩接口、响应、限幅、低速蠕行、能量回收、驱动制动切换、扭矩斜率限制。换挡：前后挡切换、速度确认、制动保持、挡位反馈超时、失败恢复、坡道溜车保护。

> 很多控制误差不是控制律本身造成，而是执行器动态、传感器时间戳和通信链路没有建模。量产控制优化必须先拆分模型误差、定位误差、底盘误差和控制器误差。

## 相关笔记

- [[PNC-轨迹优化规划]] — 上游轨迹生成
- [[PNC-状态估计与优化求解器]] — 侧偏/零偏/载重辨识与求解器
- [[00-robots系列索引]] — 机械臂侧的运动学/动力学/WBC
