---
title: "1. 总览：架构、知识结构与定位"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard 总览：架构、知识结构与定位。"
summary: "bard 总览：架构、知识结构与定位。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 1
series_weight: 1
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 1. 总览：架构、知识结构与定位

---

## 目录

1. [项目要解决什么问题](#1-项目要解决什么问题)
2. [核心思想与设计选择](#2-核心思想与设计选择)
3. [知识结构与模块地图](#3-知识结构与模块地图)
4. [数据流：从 URDF 到算法](#4-数据流从-urdf-到算法)
5. [与同类库对比](#5-与同类库对比)
6. [适用场景与不适用场景](#6-适用场景与不适用场景)
7. [公开 API 一览](#7-公开-api-一览)
8. [延伸阅读](#8-延伸阅读)

---

## 1. 项目要解决什么问题

现代机器人学习（尤其是大规模强化学习）通常在 **GPU 上以大批次并行环境** 训练，后端多为 **PyTorch**（如 Isaac Lab）。训练循环里若需要：

- 几何雅可比 / 质量矩阵嵌入奖励或约束；
- 逆动力学做重力补偿或物理信息损失；
- 可微动力学做系统辨识；

则需要能 **单独调用** 的刚体动力学算子，而不是只能跑完整仿真器。

社区标准库 **Pinocchio** 在单构型 CPU 上极快，但嵌入 PyTorch 训练时会遇到：

1. **串行循环**：对每个环境逐个求动力学，GPU 闲置；
2. **CPU↔GPU 传输**：每次调用都有拷贝开销，随 batch 线性增长。

**bard** 的目标是：在纯 PyTorch 中实现 Featherstone 空间向量代数上的主流算法，面向 **批处理 + GPU + `torch.compile` + autograd**，且保持与 Pinocchio 数值一致。

---

## 2. 核心思想与设计选择

论文（arXiv:2605.31481）归纳了四条系统级技术：

| 技术 | 解决的问题 | 效果 |
|------|------------|------|
| **分层惰性缓存**（tiered lazy evaluation） | 不同算法需要不同运动学量 | 只算 RNEA 时不传播世界位姿；只算 FK 时不构造 $X_{\mathrm{up}}$ |
| **无 matmul 的 Rodrigues 关节变换** | 小 4×4 乘积的 GPU kernel 启动开销 | 运行时仅用 $\sin q,\cos q$ 与预计算常量 |
| **按树深度层级并行** | 树遍历天然串行 | 同深度节点一次批处理，串行长度 ≈ 树深 $d$ |
| **雅可比列直接构造** | 为单自由度关节构建完整 $6\times6$ 伴随浪费 | 用叉积直接写出 $J$ 的列 |

加上 **Model（不可变）+ Data（可变工作区）** 模式（对齐 Pinocchio / MuJoCo）：模型只构建一次，工作区预分配，训练循环中反复复用。

```text
┌─────────────┐     build once      ┌──────────────┐
│ URDF / XML  │ ──────────────────► │    Model     │  拓扑、惯量、Rodrigues 常量
└─────────────┘                     └──────┬───────┘
                                           │ create_data
                                           ▼
                                    ┌──────────────┐
                                    │     Data     │  (B, ·) 预分配缓冲
                                    └──────┬───────┘
                                           │ update_kinematics / FK / J / RNEA / …
                                           ▼
                                    批处理 GPU 算子输出
```

---

## 3. 知识结构与模块地图

按「依赖方向」从底层到顶层：

```text
transforms/          SE(3)/SO(3) 基础（改编自 pytorch3d，左乘约定）
structures/          Frame / Joint / Link / Visual 树节点
parsers/             URDF → Frame 树 → Chain → Model
core/utils.py        空间代数原语（伴随、交叉积、惯量）
core/chain.py        拓扑索引、空间惯量预计算、nq/nv
core/data.py         批处理工作区缓冲
core/triton_kernels  CRBA/ABA 中 Xᵀ M X 融合核
core/model.py        全部算法实现（FK/J/RNEA/CRBA/ABA/…）
api.py               对外自由函数门面
__init__.py          导出公开符号
```

| 包/文件 | 主题 | 读者何时需要 |
|---------|------|----------------|
| `bard/api.py` | 用户入口 | 调用任何算法 |
| `bard/core/model.py` | 算法本体 | 改动力学 / 理解缓存 |
| `bard/core/data.py` | 缓冲布局 | 扩算法、调内存 |
| `bard/core/chain.py` | 树拓扑 | 改坐标布局、惯量 |
| `bard/core/utils.py` | 空间代数 | 改约定或数值细节 |
| `bard/structures/*` | 几何语义对象 | 理解关节/连杆 |
| `bard/transforms/*` | 刚体变换工具 | 姿态插值、扰动 |
| `bard/parsers/*` | URDF 加载 | 扩展关节类型 |

各章文档与模块对应关系：

- **空间代数** → `utils.py` + 动力学公式 → [02](02_spatial_algebra.md)
- **Model/Data/API** → `model.py` / `data.py` / `chain.py` / `api.py` → [03](03_model_data_api.md)
- **运动学** → `update_kinematics` / FK / Jacobian → [04](04_kinematics.md)
- **动力学** → RNEA / CRBA / ABA / 空间加速度 → [05](05_dynamics.md)
- **结构与变换** → `structures` / `transforms` → [06](06_structures_transforms.md) / **[06b](06b_transforms.md)**（transforms 原理专章）
- **URDF** → `parsers` → [07](07_urdf_parsing.md)
- **性能与可微** → Triton / compile / autograd → [08](08_performance_autograd.md)

---

## 4. 数据流：从 URDF 到算法

```text
URDF XML
    │  urdf_parser_py.Robot
    ▼
Frame 树 (Joint / Link / Visual)
    │  Chain._build_tree_structure
    ▼
Chain  (parents, axes, I_spatial, nq/nv, …)
    │  Model.__init__ 预计算 Rodrigues / S_static / 层级
    ▼
Model + Data(max_batch_size)
    │
    ├─ update_kinematics(q[, qd])  → 缓存 T_pc / Xup / v（按需）
    ├─ forward_kinematics          → (B,4,4)
    ├─ jacobian                    → (B,6,nv)
    ├─ rnea(qdd)                   → τ (B,nv)
    ├─ crba()                      → M (B,nv,nv)
    ├─ aba(tau)                    → q̈ (B,nv)
    └─ spatial_acceleration(qdd)   → a (B,6)
```

**约定速查**（全文统一）：

| 量 | 约定 |
|----|------|
| 四元数 | `[qw, qx, qy, qz]`（wxyz） |
| 空间速度 | $\phi=[v_x,v_y,v_z,\omega_x,\omega_y,\omega_z]^\top$（先线后角） |
| SE(3) 复合 | 左乘：`T_child_world = T_parent_world @ T_pc` |
| 浮基 $q$ | `[tx,ty,tz, qw,qx,qy,qz, q_joints…]`，`nq=7+n_joints` |
| 浮基 $v$ | `[vx,vy,vz, wx,wy,wz, q̇_joints…]`，`nv=6+n_joints` |

---

## 5. 与同类库对比

### 5.1 功能对比表

| 能力 | bard | Pinocchio | RBDL | pytorch_kinematics | ADAM |
|------|:----:|:---------:|:----:|:------------------:|:----:|
| PyTorch 原生 | ✅ | ❌ | ❌ | ✅ | ✅（多后端） |
| 批处理 / GPU | ✅ | ❌ | ❌ | ✅ | ✅ |
| Autograd | ✅（部分路径） | 解析导数（非 PyTorch） | ❌ | ✅ | ✅ |
| 浮基 | ✅ | ✅ | ✅ | ❌ | ✅ |
| FK / Jacobian | ✅ | ✅ | ✅ | ✅ | ✅ |
| IK | ❌ | ✅ | ✅ | ✅ | — |
| RNEA / CRBA / ABA | ✅ | ✅ | ✅ | ❌ | ✅ |
| URDF | ✅ | ✅ | ✅ | ✅ | ✅ |

### 5.2 优缺点与权衡

| 库 | 优点 | 缺点 | 典型适用 |
|----|------|------|----------|
| **bard** | PyTorch 无缝；大批次 GPU；惰性缓存 + Rodrigues；可 `torch.compile` 运动学 | 无 IK；无接触/约束求解；ABA/RNEA 对 $q$ 的梯度尚未全通 | RL 内环算子、可微辨识、批仿真侧车动力学 |
| **Pinocchio** | 单构型极致性能；解析导数；生态成熟 | CPU 串行；难嵌入 GPU 训练 | 轨迹优化、MPC、离线分析 |
| **pytorch_kinematics** | 轻量 FK/J；易用 | 无完整动力学 | 仅需运动学的学习任务 |
| **ADAM** | 多后端；模块化动力学 | 大批次吞吐低于 bard（论文对比） | 需要 JAX/多后端统一抽象时 |
| **MuJoCo MJX / Brax** | 端到端 GPU 仿真 | 单体仿真器，难抽出独立 RNEA/CRBA | 完整物理仿真训练 |
| **GRiD** | 高性能 GPU 动力学 + 解析梯度 | 生成式 CUDA，集成成本高 | 固定机器人、极致吞吐 |

**结论**：若你的瓶颈是「在 PyTorch RL/优化循环里对 $B\gg1$ 个构型反复调用 FK/J/RNEA/CRBA/ABA」，优先选 bard；若需要接触动力学或完整仿真，用仿真器 + 需要时旁路调用 bard 算子。

---

## 6. 适用场景与不适用场景

### 适用

- 大批次并行环境中的解析动力学（Isaac Lab 风格）
- $\partial M/\partial q$、$\partial \ddot q/\partial \tau$、$\partial \tau/\partial \ddot q$ 等支持的 autograd 路径（见 [08](08_performance_autograd.md)）
- 浮基四足/人形的 ID / FD / 质量矩阵
- 与 Pinocchio float64 数值对齐的研究复现

### 不适用（当前版本）

- 逆运动学求解
- 接触、摩擦、闭合运动链约束
- 需要 $\partial(\mathrm{ABA})/\partial q$ 或 $\partial(\mathrm{RNEA})/\partial q$ 的完整端到端（尚未支持）
- 把 URDF 的 floating/planar 关节当作一等公民（浮基靠 `floating_base=True` 合成）

---

## 7. 公开 API 一览

```python
import bard

model = bard.build_model_from_urdf("robot.urdf", floating_base=False)  # 文件路径
data  = bard.create_data(model, max_batch_size=4096)

bard.update_kinematics(model, data, q, qd=None)
T   = bard.forward_kinematics(model, data, frame_id, q=None)
J   = bard.jacobian(model, data, frame_id, q=None, reference_frame="world", return_pose=False)
tau = bard.rnea(model, data, qdd, gravity=None)
M   = bard.crba(model, data)
qdd = bard.aba(model, data, tau, gravity=None)
a   = bard.spatial_acceleration(model, data, qdd, frame_id, reference_frame="world")
```

导出类型：`Model`、`Data`。内部 `Chain`、`build_chain_from_urdf` 不在公开 `__all__` 中（v0.3 起以 Model 为主入口）。

---

## 8. 延伸阅读

### 论文与书籍

- Wang et al., *Batched Differentiable Rigid Body Dynamics in PyTorch…*, arXiv:2605.31481, ICANN 2026.  
  https://arxiv.org/abs/2605.31481
- Roy Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008.（空间向量代数与 RNEA/CRBA/ABA 权威参考）
- Carpentier et al., *The Pinocchio C++ library*, 2019. https://github.com/stack-of-tasks/pinocchio

### 开源项目

| 项目 | 链接 |
|------|------|
| bard | https://github.com/YueWang996/bard |
| Pinocchio | https://github.com/stack-of-tasks/pinocchio |
| pytorch_kinematics | https://github.com/UM-ARM-Lab/pytorch_kinematics |
| ADAM | https://github.com/ami-iit/adam |
| pytorch3d（transforms 来源） | https://github.com/facebookresearch/pytorch3d |
| kinpy（URDF parser 来源） | https://github.com/neka-nat/kinpy |

### 博客 / 教程（空间代数与动力学）

- Featherstone 空间向量笔记（社区整理）：搜索 “Featherstone spatial algebra tutorial”
- Pinocchio 文档：https://stack-of-tasks.github.io/pinocchio/
- Modern Robotics（Lynch & Park）第 8 章：开链动力学 — http://hades.mech.northwestern.edu/index.php/Modern_Robotics
