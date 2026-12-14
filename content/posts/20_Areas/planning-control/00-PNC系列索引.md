---
title: PNC系列索引
date: 2026-12-12T00:00:00+08:00
draft: false
authors:
  - Steven
description: 自动驾驶决策规划控制（PNC）系列索引：决策、规划、控制、状态估计与评测。
summary: 本目录全部 PNC 笔记的 wikilink 索引，来源为 Inbox 的 jl/jl2 面试知识体系草稿。
tags:
  - PNC
  - 自动驾驶
  - 决策规划
  - 索引
categories:
  - planning-control
series:
  - PNC系列
weight: 0
series_weight: 0
hiddenFromHomePage: false
seriesNavigation: false
hiddenFromSearch: false
---

> `20_Areas/planning-control`（自动驾驶决策规划控制）系列。由 Inbox 的 `jl`/`jl2` 面试知识体系草稿蒸馏而成。用 `[[笔记名]]` 建双链。

## 全部笔记

| 笔记 | 说明 |
|------|------|
| [[PNC-决策与交互决策]] | Rule-based 决策、有限状态机、风险评估（TTC/THW/需求减速度）、RSS、Cut-in/Oncoming/Lane Change、博弈（Stackelberg/Nash/POMDP） |
| [[PNC-搜索与采样规划]] | Dijkstra、A*、Hybrid A*、D*/D* Lite；State Lattice、RRT/RRT*、PRM |
| [[PNC-轨迹优化规划]] | Frenet/Cartesian 与路径速度解耦、DP/QP 轨迹规划、SQP/iLQR/DDP、CHOMP/STOMP/TrajOpt |
| [[PNC-车辆模型与控制]] | 运动学/动力学自行车模型、轮胎模型、带挂车辆、PID/Pure Pursuit/Stanley/LQR、MPC/NMPC、底盘与执行器 |
| [[PNC-状态估计与优化求解器]] | KF/EKF/UKF/RLS、可观测性、OSQP/qpOASES/Ipopt/ACADO、求解器失败处理 |
| [[PNC-学习型规划与闭环评测]] | Learning-based 决策、数据闭环、One-shot/Diffusion/Flow Matching 轨迹模型、生成式规划后训练、闭环仿真与评测 |

## 相关笔记

- [[00-20_Areas总索引]] — Areas 分区总入口
- [[00-robots系列索引]] — 机器人运动学/IK/阻抗/WBC（机械臂与全身控制在此系列）
- [[00-RL系列索引]] — 强化学习基础
- [[00-diffusion-flow系列索引]] — 扩散与流匹配原理
