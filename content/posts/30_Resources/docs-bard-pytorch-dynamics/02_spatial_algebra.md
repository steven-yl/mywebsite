---
title: "2. 空间向量代数与刚体动力学基础"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard 空间向量代数与刚体动力学基础。"
summary: "bard 空间向量代数与刚体动力学基础。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 2
series_weight: 2
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 2. 空间向量代数与刚体动力学基础

本章建立 bard 全部算法共用的数学约定，并对应到 `bard/core/utils.py` 中的实现。

---

## 目录

1. [为什么需要空间代数](#1-为什么需要空间代数)
2. [齐次变换 SE(3)](#2-齐次变换-se3)
3. [空间速度与力：$v; ω$ 约定](#3-空间速度与力v-ω-约定)
4. [空间伴随 Ad](#4-空间伴随-ad)
5. [运动/力交叉积](#5-运动力交叉积)
6. [空间惯量](#6-空间惯量)
7. [浮基广义坐标](#7-浮基广义坐标)
8. [utils.py 函数全表](#8-utilspy-函数全表)
9. [延伸阅读](#9-延伸阅读)

---

## 1. 为什么需要空间代数

刚体在 3D 中有 6 个自由度。若分别写线速度/角速度、力/力矩，递归动力学公式会充斥耦合项。Featherstone 将它们统一为 **6 维空间向量**，使：

- 父子坐标系间的变换变成一次 $6\times6$ 矩阵乘法；
- RNEA / CRBA / ABA 可写成紧凑的「正向传播加速度、反向传播力/惯量」。

bard 严格采用该代数，并与 Pinocchio 对齐以便数值校验。

**解决的问题**：在批处理 GPU 上对多机器人构型同时做树形递归动力学，同时保持与标准库一致的符号约定。

---

## 2. 齐次变换 SE(3)

刚体位姿用齐次矩阵：

$$
T = \begin{bmatrix} R & p \\ 0^\top & 1 \end{bmatrix} \in \mathrm{SE}(3),\quad
R\in\mathrm{SO}(3),\; p\in\mathbb{R}^3.
$$

逆变换：

$$
T^{-1} = \begin{bmatrix} R^\top & -R^\top p \\ 0^\top & 1 \end{bmatrix}.
$$

实现：`inv_homogeneous_fast` / `inv_homogeneous_into`。

**左乘约定**（机器人学标准，区别于 pytorch3d 的右乘）：

$$
{}^{0}T_{i} = {}^{0}T_{\mathrm{parent}}\, T_{\mathrm{pc}}.
$$

点变换（列向量）：$p' = R p + t$。`Transform3d.transform_points` 对行向量用 $p\,M^\top$。

四元数 $\leftrightarrow$ 旋转矩阵（归一化后）：

$$
R =
\begin{bmatrix}
1-2(y^2+z^2) & 2(xy-wz) & 2(xz+wy) \\
2(xy+wz) & 1-2(x^2+z^2) & 2(yz-wx) \\
2(xz-wy) & 2(yz+wx) & 1-2(x^2+y^2)
\end{bmatrix},
\quad q=[w,x,y,z].
$$

实现：`quat_to_rotmat_fast`。

---

## 3. 空间速度与力：$v; ω$ 约定

bard / Pinocchio 空间运动向量为 **先线速度后角速度**：

$$
\phi =
\begin{bmatrix} v \\ \omega \end{bmatrix}
=
\begin{bmatrix} v_x & v_y & v_z & \omega_x & \omega_y & \omega_z \end{bmatrix}^\top.
$$

对偶空间力（力 + 力矩）：

$$
f =
\begin{bmatrix} f_{\mathrm{lin}} \\ n \end{bmatrix}.
$$

> **注意**：部分文献（含 Featherstone 原书部分章节）使用 $[\omega; v]$。阅读公式时务必核对顺序。bard 代码注释与 `spatial_adjoint_fast` 明确写的是 `[v; ω]`。

关节运动子空间 $S\in\mathbb{R}^{6}$：

- 转动关节（轴 $a$）：$S = [0;\, a]$（在关节局部，再经连杆偏移伴随变换）；
- 移动关节：$S = [a;\, 0]$。

---

## 4. 空间伴随 Ad

将坐标系 $A$ 的空间速度变换到坐标系 $B$，若 $T_{BA}=\{R,p\}$ 表示从 $A$ 到 $B$ 的位姿（与实现中从齐次矩阵提取的 $R,p$ 一致）：

对 **`[v; ω]`** 约定：

$$
\mathrm{Ad}_{T}
=
\begin{bmatrix}
R & [p]_{\times} R \\
0 & R
\end{bmatrix},
\quad
\phi_{B} = \mathrm{Ad}_{T}\,\phi_{A}.
$$

其中反对称矩阵：

$$
[p]_{\times}
=
\begin{bmatrix}
0 & -p_z & p_y \\
p_z & 0 & -p_x \\
-p_y & p_x & 0
\end{bmatrix}.
$$

**父子空间变换**（子相对父的 $T_{\mathrm{pc}}$）：

$$
X_{\mathrm{up}} = \mathrm{Ad}(T_{\mathrm{pc}}^{-1})
=
\begin{bmatrix}
R^\top & [p_{\mathrm{inv}}]_{\times} R^\top \\
0 & R^\top
\end{bmatrix},
\quad
p_{\mathrm{inv}} = -R^\top p.
$$

物理含义：把父连杆坐标系中的空间速度映到子连杆坐标系：

$$
v_{i} = X_{\mathrm{up},i}\, v_{\mathrm{parent}} + S_{i}\,\dot{q}_{i}.
$$

实现：`spatial_adjoint_fast`、`spatial_adjoint_into`；Model 中 `_ensure_xup` 批量填充 `data.Xup` / `data.Xup_T`。

力的协变变换使用 $X^\top$（实现中预存 `Xup_T` 以避免非连续转置视图）。

---

## 5. 运动/力交叉积

空间运动的李括号（motion cross product）$\mathrm{ad}_{\phi}\psi$：

对 $\phi=[v;\omega]$，$\psi=[v';\omega']$：

$$
\mathrm{ad}_{\phi}\psi
=
\begin{bmatrix}
\omega\times v' + v\times\omega' \\
\omega\times\omega'
\end{bmatrix}.
$$

对应 $6\times6$ 矩阵形式由 `motion_cross_product_fast` 构造。

力交叉积（与 $\mathrm{ad}$ 对偶）：

$$
\mathrm{ad}^{*}_{\phi} f = -\mathrm{ad}_{\phi}^\top f
=
\begin{bmatrix}
\omega\times f_{\mathrm{lin}} \\
v\times f_{\mathrm{lin}} + \omega\times n
\end{bmatrix}.
$$

实现：`force_cross_product_fast`。

在 RNEA 中科氏/离心项出现为：

$$
a_{i}^{\mathrm{cor}} = \mathrm{ad}_{v_{i}}(S_{i}\dot{q}_{i}),\qquad
f_{i}^{\mathrm{bias}} = \mathrm{ad}^{*}_{v_{i}}(I_{i} v_{i}).
$$

热路径上 bard 常 **内联叉积** 而不每次分配完整 $6\times6$（见 changelog v0.4.2）。

---

## 6. 空间惯量

连杆质量 $m$、质心相对连杆坐标系位置 $c$、关于质心的惯量 $I_c$（$3\times3$）。若 URDF 惯量坐标系相对连杆还有旋转 $R$，则先 $I_{\mathrm{rot}}=R I_c R^\top$。

空间惯量 $6\times6$（对应 `[v;ω]` / `[f;n]`）：

$$
I
=
\begin{bmatrix}
m\,I_{3} & -m[c]_{\times} \\
m[c]_{\times} & I_{\mathrm{rot}} - m[c]_{\times}[c]_{\times}
\end{bmatrix}.
$$

**为什么这样**：把牛顿定律 $f=m a_{\mathrm{com}}$ 与欧拉方程写成对任意参考点的统一 $f = I a + \mathrm{ad}^{*}_{v}(I v)$。

预计算：`Chain._precompute_all_spatial_inertias`（**float64 组装再 cast**，对齐 Pinocchio 精度）；运行时也可用 `compute_spatial_inertia`。

---

## 7. 浮基广义坐标

| 量 | 布局 | 维数 |
|----|------|------|
| $q$ | $[t_x,t_y,t_z,\, q_w,q_x,q_y,q_z,\, q_{\mathrm{joints}}]$ | `nq = 7 + n_joints` |
| $v,\dot q,\ddot q,\tau$ | $[v_x,v_y,v_z,\, \omega_x,\omega_y,\omega_z,\, \cdot_{\mathrm{joints}}]$ | `nv = 6 + n_joints` |

- 基座位姿用四元数（**不是**欧拉角），故 $nq \neq nv$。
- 基座空间速度 6 维直接作为广义速度前 6 个分量（与 Pinocchio 浮基一致）。
- 关节列在雅可比/质量矩阵中的速度索引：`vel = 6 + j`（浮基）或 `j`（固定基）。

`Chain.unpack_q` / `pack_q` / `unpack_v` / `pack_v` 负责拆装。

---

## 8. utils.py 函数全表

### 8.1 JIT 空间代数

| 函数 | 输入 → 输出 | 作用 |
|------|-------------|------|
| `quat_to_rotmat_fast(quat)` | `(B,4)` → `(B,3,3)` | wxyz 四元数 → $R$ |
| `spatial_adjoint_fast(T)` | `(B,4,4)` → `(B,6,6)` | $\mathrm{Ad}_T$ |
| `inv_homogeneous_fast(T)` | `(B,4,4)` → `(B,4,4)` | $T^{-1}$ |
| `motion_cross_product_fast(twist)` | `(B,6,1)` → `(B,6,6)` | $\mathrm{ad}_{\phi}$ |
| `force_cross_product_fast(twist)` | `(B,6,1)` → `(B,6,6)` | $\mathrm{ad}^{*}_{\phi}$ |
| `skew_symmetric_fast(v)` | `(B,3)` → `(B,3,3)` | $[v]_{\times}$ |

### 8.2 就地写入（减少分配）

| 函数 | 作用 |
|------|------|
| `spatial_adjoint_into(T, out)` | 写 $\mathrm{Ad}$ 到预分配缓冲 |
| `inv_homogeneous_into(T, out)` | 写 $T^{-1}$ |
| `skew_symmetric` / `spatial_adjoint` / `inv_homogeneous` / `motion_cross_product` / `force_cross_product` | 非 JIT 包装或等价入口 |

### 8.3 其它工具

| 函数 | 作用 |
|------|------|
| `identity_transform(batch, dtype, device)` | 批量 $I_4$ |
| `quaternion_to_rotation_matrix(q, normalize=True)` | 转调 fast 路径 |
| `base_pose_to_transform(q_base)` | `(B,7)` → `(B,4,4)` |
| `compute_spatial_inertia(link, …)` | 由 Link 或 Chain 缓存构建 $I$ |
| `as_batched_transform(T, …)` | 统一成 `(B,4,4)` |
| `to_matrix44(transform)` | `Transform3d`/tensor → 4×4 |
| `normalize_axis(axis, eps)` | 单位轴 |
| `reproject_rotation(R)` | SVD 投影到 SO(3) |
| `build_parent_children(chain)` | 父子列表 |
| `normalize_joint_positions(chain, q)` | 归一到 `(B, n_joints)` |
| `validate_configuration_size(chain, q, …)` | 维数检查 |
| `validate_frame_id(chain, frame_id)` | 名称/整数 → 索引 |

### 可运行片段：伴随与速度变换

```python
import torch
from bard.core.utils import (
    base_pose_to_transform,
    spatial_adjoint_fast,
    inv_homogeneous_fast,
)

B = 2
# 基座：平移 + 单位四元数
q_base = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]).expand(B, -1)
T = base_pose_to_transform(q_base)          # (B,4,4)
Ad = spatial_adjoint_fast(T)                # (B,6,6)
# 基座坐标系中的空间速度 [v; w]
phi_base = torch.zeros(B, 6, 1)
phi_base[:, 2, 0] = 1.0                     # 沿 z 的线速度 1
phi_world = Ad @ phi_base                   # 变换到世界（本例 T 仅平移，线速度不变）
T_inv = inv_homogeneous_fast(T)
print(phi_world.shape, T_inv[0, :3, 3])     # 平移逆应为 -p
```

---

## 9. 延伸阅读

- R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008.
- Pinocchio 空间代数文档：https://stack-of-tasks.github.io/pinocchio/overview.html
- Carpentier & Mansard, *Analytical Derivatives of Rigid Body Dynamics Algorithms*, RSS 2018.（解析导数；bard 用 autograd）
- Modern Robotics Ch.3–4（李群/雅可比）：http://hades.mech.northwestern.edu/index.php/Modern_Robotics
- 开源对照：Pinocchio `spatial` 模块、RBDL、Drake MultibodyPlant
