---
title: "4. 运动学：惰性缓存、正运动学与雅可比"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard 运动学：惰性缓存、正运动学与雅可比。"
summary: "bard 运动学：惰性缓存、正运动学与雅可比。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 4
series_weight: 4
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 4. 运动学：惰性缓存、正运动学与雅可比

---

## 目录

1. [章节结构与边界](#1-章节结构与边界)
2. [关键概念](#2-关键概念)
3. [无 MatMul 的 Rodrigues 关节变换](#3-无-matmul-的-rodrigues-关节变换)
4. [update_kinematics](#4-update_kinematics)
5. [Forward Kinematics](#5-forward-kinematics)
6. [几何雅可比](#6-几何雅可比)
7. [层级并行传播](#7-层级并行传播)
8. [使用场景与示例](#8-使用场景与示例)
9. [延伸阅读](#9-延伸阅读)

---

## 1. 章节结构与边界

| 内容 | 所在 | 不包含 |
|------|------|--------|
| 关节局部 $T_{\mathrm{pc}}$、速度缓存 | `Model._update_kinematics_*` | 力/惯量递归（→ [05](05_dynamics.md)） |
| 路径/全树 FK | `_fk_impl` / `_ensure_t_world` | IK |
| 几何雅可比 | `_jacobian_impl` / `_jacobian_standalone_impl` | 解析雅可比对时间的导数（可用 autograd） |

与 [03](03_model_data_api.md) 的关系：本章展开 Model 内运动学算法；与 [02](02_spatial_algebra.md) 的关系：使用 $\mathrm{Ad}$、$S$、四元数基座。

---

## 2. 关键概念

### 正运动学（FK）

**是什么**：由广义坐标 $q$ 求某坐标系相对世界的位姿 ${}^{0}T_{i}$。  
**为什么需要**：末端位姿、碰撞检测输入、雅可比参考点。  
**问题**：树深度串行依赖；大批次时要在 GPU 上摊销。

### 几何雅可比 $J$

**是什么**：$\phi = J(q)\, v$，把广义速度映到某点的空间速度（6 维）。  
**为什么需要**：操作空间控制、约束、可微规划。  
**与解析雅可比**：几何雅可比用空间速度；欧拉角等最小坐标的解析雅可比是另一套映射。

### 惰性分层缓存

| 层 | 量 | 谁需要 |
|----|-----|--------|
| 1 | $T_{\mathrm{pc}}$ | 几乎全部 |
| 2 | $X_{\mathrm{up}},S$ | RNEA/CRBA/ABA/速度 |
| 3 | $T_{\mathrm{world}}$ | 全树 FK / 缓存雅可比 |

### 路径折叠（collapsed path）

连续 **fixed** 关节合并为单个静态 $(R,t)$，路径 FK/J 只遍历有效 DOF，降低深度。

---

## 3. 无 MatMul 的 Rodrigues 关节变换

原始分解：

$$
T_{\mathrm{pc},i}=T_{\mathrm{joint},i}\, R_{\mathrm{axis}}(q_{i})\, T_{\mathrm{link},i}.
$$

每次两次 $4\times4$ 乘在大批次 GPU 上启动开销大。模型构建时对轴 $\hat a$、$K=[\hat a]_{\times}$，由 $R_{\mathrm{pre}},t_{\mathrm{pre}},R_{\mathrm{post}},t_{\mathrm{post}}$ 预计算：

$$
\begin{aligned}
R^{(0)} &= R_{\mathrm{pre}} R_{\mathrm{post}},&
A &= R_{\mathrm{pre}} K R_{\mathrm{post}},&
B &= R_{\mathrm{pre}} K^{2} R_{\mathrm{post}},\\
t^{(0)} &= R_{\mathrm{pre}} t_{\mathrm{post}}+t_{\mathrm{pre}},&
a &= R_{\mathrm{pre}} K t_{\mathrm{post}},&
b &= R_{\mathrm{pre}} K^{2} t_{\mathrm{post}}.
\end{aligned}
$$

运行时（仅 $\sin q,\cos q$）：

$$
\begin{aligned}
R_{\mathrm{pc}} &= R^{(0)} + \sin q\, A + (1-\cos q)\, B,\\
t_{\mathrm{pc}} &= t^{(0)} + \sin q\, a + (1-\cos q)\, b.
\end{aligned}
$$

**棱柱关节**：$R=R_{\mathrm{static}}$，平移

$$
t = R_{\mathrm{pre}}(d\,\hat a + t_{\mathrm{post}}) + t_{\mathrm{pre}}.
$$

**固定关节**：直接用 `T_static_pc`。

实现：`Model._ensure_t_pc`、`_init_vectorized_constants`。

---

## 4. update_kinematics

### 4.1 接口

```python
bard.update_kinematics(model, data, q, qd=None)
```

### 4.2 Eager 路径 `_update_kinematics_impl`

1. 若 `q.requires_grad` 或 `qd.requires_grad` → 转 **functional** 路径（见下）。
2. 拆浮基：`q_base=q[:,:7]`，`q_joints=q[:,7:]`；速度同理前 6 维。
3. 设 `batch_size`、存 `_q`；清 `_t_pc/_xup/_t_world` 有效位。
4. **若给定 `qd`**：
   - `_ensure_xup`（连带 T_pc）；
   - **按树层级**：
     $$
     v_{i}=X_{\mathrm{up},i} v_{\mathrm{parent}}+S_{i}\dot q_{i},\quad
     vJ_{i}=S_{i}\dot q_{i}.
     $$
     根的父速度：浮基为 $v_{\mathrm{base}}$，固定基为 0。
5. 否则将 `v,vJ` 置零；设 `has_velocity`。

> Eager 且无 `qd` 时 **不** 立即填满 `T_pc/T_world/Xup`；下游 `_ensure_*` 再惰性计算。

### 4.3 Functional 路径 `_update_kinematics_functional`

为 autograd：按拓扑逐步构造张量列表，最后 `torch.stack` 写入 `data`，避免原地索引写断梯度。同时物化 `T_pc/Xup/T_world/v`。

### 4.4 复杂度

- 有速度：$O(d)$ 层级批处理，$d=$ 树深；每层处理该层全部节点 × batch $B$。
- 无速度：$O(1)$ 记账 + 下游按需。

---

## 5. Forward Kinematics

### 5.1 路径 FK `_fk_impl(data, q, frame_id)`

1. 初始 $R,t$：浮基由四元数+平移；固定基为单位。
2. 沿折叠路径：
   - fixed：乘合并静态 $R_{\mathrm{pc}},t_{\mathrm{pc}}$；
   - revolute：Rodrigues；
   - prismatic：静态 $R$ + 轴位移。
3. 递推：$t \leftarrow R t_{\mathrm{pc}}+t$，$R \leftarrow R R_{\mathrm{pc}}$。
4. 组装 `(B,4,4)`。

**优点**：复杂度 $O(\mathrm{path\_length})$，与全树 $N$ 无关——适合只查末端。

### 5.2 全树 `_ensure_t_world`

拓扑序：

$$
R_{w}=R_{p}R_{\mathrm{pc}},\quad t_{w}=R_{p}t_{\mathrm{pc}}+t_{p}.
$$

### 5.3 API 三态

见 [03 §5.4](03_model_data_api.md#54-forward_kinematicsmodel-data-frame_id--qnone--b44)。

---

## 6. 几何雅可比

### 6.1 定义

世界系几何雅可比列（对关节 $k$，运动子空间经伴随）：

**转动**（轴世界方向 $R_a$，关节原点世界位置 $p_{wj}$）：

$$
J_{k}^{\mathrm{world}}
=
\begin{bmatrix}
p_{wj}\times R_a \\
R_a
\end{bmatrix}.
$$

**移动**：

$$
J_{k}^{\mathrm{world}}
=
\begin{bmatrix}
R_a \\
0
\end{bmatrix}.
$$

这等价于 $\mathrm{Ad}_{{}^{0}T_{k}} S_{k}$，但避免构造完整 $6\times6$。

### 6.2 缓存实现 `_jacobian_impl`

1. `_ensure_t_world`
2. 清零 `J_local`
3. **浮基**：前 6 列 = $\mathrm{Ad}(T_{w\leftarrow\mathrm{base}})$（world）或 $\mathrm{Ad}(T_{f\leftarrow\mathrm{base}})$（local）
4. 沿根→目标路径上每个驱动关节：用父连杆世界位姿与预计算 `_jac_rotated_axis`、`_jac_p_offset` 写列；`local` 时把 $(p_{wj}-p_f)$ 与 $R_a$ 旋到目标坐标系
5. 可选返回末端位姿

### 6.3 Standalone `_jacobian_standalone_impl`

在折叠路径上 **边 FK 边填列**（world 快路径）。`local` 参考系可能回退缓存实现。

### 6.4 world ↔ local

若 $R_f$ 为末端旋转，通常：

$$
J_{\mathrm{local}}
=
\begin{bmatrix} R_f^\top & 0 \\ 0 & R_f^\top \end{bmatrix}
J_{\mathrm{world}}
$$

（测试中有一致性检查。）

---

## 7. 层级并行传播

构建时 `_compute_tree_levels()` 得到每层：

`(nodes, parents, act_pos, act_jnt, act_vel, is_root_level, contains_fb_root)`

同深度兄弟（如四足四髋）一次 `bmm`/向量化更新。串行步数从 $O(N)$ 降为 $O(d)$。反向力/惯量累积仍按逆拓扑 **逐节点**（多子汇入同一父，不宜无锁并行写），但 **batch 维始终并行**。

示意图：

```text
Depth 0:  [base]
Depth 1:  [hip_FL, hip_FR, hip_RL, hip_RR]   ← 一次批处理
Depth 2:  [thigh ×4]
Depth 3:  [calf ×4]
```

---

## 8. 使用场景与示例

```python
import torch
import bard
from pathlib import Path

# 在仓库根目录运行
model = bard.build_model_from_urdf(Path("examples/simple_arm.urdf")).to(dtype=torch.float64)
data = bard.create_data(model, max_batch_size=128)
ee = model.get_frame_id("end_effector_link")

B = 128
q = (torch.rand(B, model.nq, dtype=torch.float64) - 0.5) * torch.pi

# A) 仅 FK
T = bard.forward_kinematics(model, data, ee, q=q)
assert T.shape == (B, 4, 4)

# B) 缓存：FK + 两种雅可比
bard.update_kinematics(model, data, q)
Jw = bard.jacobian(model, data, ee, reference_frame="world")
Jl = bard.jacobian(model, data, ee, reference_frame="local")
assert Jw.shape == Jl.shape == (B, 6, model.nv)

# C) Standalone 雅可比（不调用 update）
J2, pose = bard.jacobian(model, data, ee, q=q, return_pose=True)
assert pose.shape == (B, 4, 4)
```

**适用条件**：

- 只要末端位姿 → standalone FK；
- 同一步还要 J/RNEA/… → 先 `update_kinematics`；
- 只要位置层（FK/J/CRBA）→ `qd` 可省略。

---

## 9. 延伸阅读

- 论文 §3.1–3.4：惰性缓存、Rodrigues、层级并行、直接雅可比列 — https://arxiv.org/abs/2605.31481
- Featherstone / Modern Robotics：开链 FK 与雅可比
- pytorch_kinematics：https://github.com/UM-ARM-Lab/pytorch_kinematics
- Pinocchio `framesForwardKinematics` / `computeJointJacobians`
