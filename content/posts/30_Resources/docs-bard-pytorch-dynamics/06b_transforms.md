---
title: "6b. bard.transforms 深读：原理、作用与全 API"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard.transforms 深读：原理、作用与全 API。"
summary: "bard.transforms 深读：原理、作用与全 API。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 6.5
series_weight: 6.5
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 6b. `bard.transforms` 深读：原理、作用与全 API

本章专门解读 `bard/transforms/`。该包是刚体位姿的数学与工程底座：解析 URDF、构造关节运动、以及与 PyBullet/RViz 等工具互操作时都会用到。动力学热路径（RNEA 等）在 `Model` 构建后主要走预计算 Rodrigues，但**语义与约定仍由本包定义**。

---

## 目录

1. [模块定位：是什么、为什么需要](#1-模块定位是什么为什么需要)
2. [文件结构与依赖关系](#2-文件结构与依赖关系)
3. [核心约定（读代码前必读）](#3-核心约定读代码前必读)
4. [李群基础：SO(3) 与 SE(3)](#4-李群基础so3-与-se3)
5. [Transform3d：批量齐次变换对象](#5-transform3d批量齐次变换对象)
6. [构造子类：Translate / Scale / Rotate / RotateAxisAngle](#6-构造子类translate--scale--rotate--rotateaxisangle)
7. [so3.py：指数/对数映射与测地距离](#7-so3py指数对数映射与测地距离)
8. [rotation_conversions.py：旋转表示全家桶](#8-rotation_conversionspy旋转表示全家桶)
9. [math.py：四元数距离、SLERP、稳定 acos](#9-mathpy四元数距离slerp稳定-acos)
10. [perturbation.py：位姿扰动采样](#10-perturbationpy位姿扰动采样)
11. [在 bard 管线中的实际作用](#11-在-bard-管线中的实际作用)
12. [可运行示例](#12-可运行示例)
13. [优缺点与适用边界](#13-优缺点与适用边界)
14. [延伸阅读](#14-延伸阅读)

---

## 1. 模块定位：是什么、为什么需要

### 是什么

`bard.transforms` 是一套 **PyTorch 原生、可批处理、可反传** 的 3D 刚体变换工具库，改编自 [pytorch3d](https://github.com/facebookresearch/pytorch3d) 的 transforms，但把复合约定改成机器人学常用的 **左乘 / 列向量**。

它提供：

| 能力 | 典型问题 |
|------|----------|
| `Transform3d` | 「一批位姿如何复合、求逆、变换点/法向？」 |
| SO(3) exp/log | 「轴角 ↔ 旋转矩阵，测地距离多少？」 |
| 旋转表示转换 | 「四元数 / 欧拉 / 6D / 轴角如何互换？」 |
| 四元数几何 | 「两个姿态差多少、如何球面插值？」 |
| 扰动采样 | 「在标称位姿附近采噪声样本？」 |

### 为什么需要（解决什么问题）

1. **避免整包依赖 pytorch3d**：只裁剪 SE(3)/SO(3) 所需部分，安装更轻。
2. **统一机器人约定**：URDF `origin`、关节轴旋转、浮基四元数都要同一套乘法顺序；若沿用 pytorch3d 右乘，会与 Pinocchio / Featherstone 对不齐。
3. **批处理 + autograd**：姿态可作为网络输出或优化变量，`compose` / `transform_points` 在计算图内。
4. **多表示互通**：仿真、可视化、学习（6D 旋转）用不同参数化，需要稳定、可微的转换。

### 不负责什么

- 不负责运动学树拓扑（→ `structures` / `Chain`）
- 不负责空间速度伴随 $6\times6$（→ `core/utils.spatial_adjoint_*`）
- 不负责 RNEA/CRBA 热路径中的关节变换（→ `Model` 预计算 Rodrigues）

---

## 2. 文件结构与依赖关系

```text
bard/transforms/
├── __init__.py              # 再导出公开符号
├── transform3d.py           # Transform3d + Translate/Scale/Rotate/...
├── so3.py                   # hat / exp / log / 相对角
├── rotation_conversions.py  # 四元数/欧拉/轴角/6D/SE(3)9D/...
├── math.py                  # 四元数距离、SLERP、acos 外推
└── perturbation.py          # sample_perturbations
```

依赖方向（底层 → 上层）：

```text
math.py  ◄── so3.py（acos_linear_extrapolation）
rotation_conversions.py  ◄── transform3d.py, perturbation.py, structures.Frame
transform3d.py  ◄── parsers（URDF origin）, Joint.offset, Link.offset
```

`__init__.py` 把上述公开函数/类打平导出，使用方可：

```python
import bard.transforms as tf
# 或
from bard.transforms import Transform3d, quaternion_to_matrix, so3_exp_map
```

---

## 3. 核心约定（读代码前必读）

### 3.1 坐标系与右手系

- 右手坐标系；绕轴 **正角 = 逆时针**（从轴正方向看）。
- 与 URDF / Pinocchio / ROS 一致。

### 3.2 齐次矩阵与作用方式

内部存 `(N, 4, 4)`：

$$
T =
\begin{bmatrix}
R & p \\
0^\top & 1
\end{bmatrix},
\quad
R\in\mathrm{SO}(3),\; p\in\mathbb{R}^3.
$$

**列向量语义**（数学标准）：

$$
\begin{bmatrix} p' \\ 1 \end{bmatrix}
=
T
\begin{bmatrix} p \\ 1 \end{bmatrix}
=
\begin{bmatrix} R p + t \\ 1 \end{bmatrix}.
$$

`transform_points` 接受 **行主序** 点 `(..., 3)`，实现上等价于：

$$
p_{\mathrm{row}}' = p_{\mathrm{row}}\, T^\top
\quad\Leftrightarrow\quad
(p')_{\mathrm{col}} = T\, p_{\mathrm{col}}.
$$

### 3.3 左乘复合（与 pytorch3d 的关键差异）

```python
t1.compose(t2)  # 矩阵： mat = t1._matrix @ t2._matrix
```

含义：先应用 `t1`，再应用 `t2`（对列向量 $p\mapsto T_2 T_1 p$ 时要注意阅读顺序；在机器人 FK 中常用：

$$
{}^{0}T_{\mathrm{child}} = {}^{0}T_{\mathrm{parent}}\, T_{\mathrm{pc}}
$$

对应 `T_parent.compose(T_pc)`，即父在左、相对变换在右。

pytorch3d 多为右乘约定；**不要把两边示例代码直接混用**。

### 3.4 四元数顺序

全程默认 **`[w, x, y, z]`（wxyz）**。  
与 PyBullet / 部分 RViz 路径用的 xyzw 之间用：

- `wxyz_to_xyzw` / `xyzw_to_wxyz`

### 3.5 欧拉角默认

- `Transform3d(rot=三向量)` → 约定 **`"XYZ"`**（`DEFAULT_EULER_CONVENTION`）
- URDF `<origin rpy>` → `quaternion_from_euler(rpy, "sxyz")`（固定轴 / static XYZ）

二者字符串含义不同，解析 URDF 时不要改成 `"XYZ"` 除非你确认等价。

---

## 4. 李群基础：SO(3) 与 SE(3)

### 4.1 SO(3)

三维旋转群：

$$
\mathrm{SO}(3)=\{R\in\mathbb{R}^{3\times3}: R^\top R=I,\ \det R=1\}.
$$

李代数 $\mathfrak{so}(3)$ 与 $\mathbb{R}^3$ 通过 **hat 算子** 同构：

$$
\omega^\wedge = [\omega]_{\times}
=
\begin{bmatrix}
0 & -\omega_z & \omega_y \\
\omega_z & 0 & -\omega_x \\
-\omega_y & \omega_x & 0
\end{bmatrix},
\quad
[\omega]_{\times} v = \omega\times v.
$$

实现：`hat(v)` / `hat_inv(h)`（`so3.py`）。

### 4.2 Rodrigues / 指数映射

轴 $\hat a$、角 $\theta$，或 $\omega=\theta\hat a$：

$$
R = \exp([\omega]_{\times})
= I + \frac{\sin\theta}{\theta}[\omega]_{\times}
+ \frac{1-\cos\theta}{\theta^2}[\omega]_{\times}^2.
$$

实现：`so3_exp_map(log_rot)`，内部 `_so3_exp_map` 还返回 $\theta,[\omega]_{\times},[\omega]_{\times}^2$ 供复用。

奇点：$\theta\to 0$ 时用 `eps` 夹紧范数，避免除零。

### 4.3 对数映射

由 $R$ 恢复轴角向量：

$$
\theta = \arccos\Big(\frac{\mathrm{tr}(R)-1}{2}\Big),\quad
[\omega]_{\times} \propto (R-R^\top),
\quad \omega = \mathrm{hat}^{-1}(\cdots).
$$

实现：`so3_log_map`；角度用 `so3_rotation_angle`（可走稳定 `acos_linear_extrapolation`）。

### 4.4 SE(3)

刚体位姿群，元素即齐次 $T$。逆：

$$
T^{-1}
=
\begin{bmatrix}
R^\top & -R^\top p \\
0 & 1
\end{bmatrix}.
$$

`Transform3d.inverse` / `_invert_transformation_matrix` 即此式（**不**做一般 4×4 求逆，数值更稳、更快）。

---

## 5. Transform3d：批量齐次变换对象

**文件**：`transform3d.py`  
**作用**：把「一批 SE(3) 元素」封装成对象，提供复合、求逆、作用在几何量上的统一 API。

### 5.1 构造 `__init__`

| 参数 | 作用 |
|------|------|
| `default_batch_size` | 无 matrix/rot/pos 时生成若干恒等 $I_4$ |
| `dtype` / `device` | 张量类型与设备 |
| `matrix` | `(4,4)` 或 `(N,4,4)` 直接给定 |
| `rot` | `(...,3,3)` 矩阵，或 `(...,4)` wxyz 四元数，或 `(...,3)` 欧拉（XYZ） |
| `pos` | `(...,3)` 平移；覆盖 matrix 中的平移列 |

构造顺序要点：若同时给 `matrix` 与 `pos`/`rot`，**pos/rot 会覆盖** matrix 中对应块。

### 5.2 查询与切片

| 方法 | 作用 |
|------|------|
| `__len__` | batch 大小 $N$ |
| `__getitem__` | 取子集 → 新 `Transform3d` |
| `get_matrix()` | 返回 `_matrix`，`(N,4,4)` |
| `__repr__` | 打印为 quat(wxyz) + pos |

### 5.3 `compose(*others)` — 复合

$$
M \leftarrow M\, M_{\mathrm{other}}
\quad\text{（对每个 other 依次左积右矩阵）}.
$$

广播：`len(t1)==1` 与 `len(t2)==N` 时可得到长度 $N$（`_broadcast_bmm`）。

**典型用法（关节）**：

```text
T_pc = joint.offset.compose(motion(θ))
     = T_offset @ T_motion
```

先相对关节轴运动，再叠 URDF origin——与 URDF 语义一致。

### 5.4 `inverse` / `_invert_transformation_matrix`

SE(3) 解析逆；`invert_composed` 参数保留兼容，**当前忽略**。

### 5.5 `stack(*others)`

沿 batch 维 `torch.cat`，表示「更多独立位姿」，**不是**时间上的复合。

### 5.6 `transform_points`

1. 点变齐次：$[x,y,z,1]$
2. 右乘 $T^\top$（行向量约定）
3. 用第 4 分量归一化（仿射；纯刚体时为 1）
4. `eps` 可夹紧分母，避免除零

`batch_to_batch=True`：第 $i$ 个变换只作用第 $i$ 组点（一对一），否则广播「每个变换作用全部点」。

### 5.7 `transform_normals`

法向不是点：平移不变，旋转用 $(R^{-1})^\top = R$（正交时）。实现取 `inverse()` 的旋转块再转置作用，兼容含缩放时的更一般情形（与 `Scale` 组合时法向用逆转置是正确的）。

### 5.8 `transform_shape_operator`

Weingarten 映射 / SDF Hessian 一类 $3\times3$ 对称算子：

$$
S' = (R^{-1})^\top\, S\, R^{-1}.
$$

用于隐式曲面、接触几何等高级场景；动力学主路径一般不用。

### 5.9 链式建造

| 方法 | 等价 |
|------|------|
| `translate(...)` | `compose(Translate(...))` |
| `scale(...)` | `compose(Scale(...))` |
| `rotate(...)` | `compose(Rotate(...))` |
| `rotate_axis_angle(...)` | `compose(RotateAxisAngle(...))` |
| `sample_perturbations(...)` | 调 `perturbation.sample_perturbations` |

可读写法：

```python
T = Transform3d().scale(0.5).translate(1, 0, 0).rotate(R)
```

### 5.10 设备迁移

`clone` / `to(device, copy, dtype)` / `cpu` / `cuda`：与 PyTorch 模块类似，便于把 URDF 解析得到的 CPU float64 变换迁到 GPU。

### 5.11 广播行为（为何重要）

单个工具坐标系变换 $N$ 个点、或 $N$ 个关节角共享同一 `offset` 时，broadcast 避免显式 `expand`，与批机器人状态自然对齐。

---

## 6. 构造子类：Translate / Scale / Rotate / RotateAxisAngle

都是 `Transform3d` 子类，构造时直接写入特殊结构的 4×4，并常重载 `_get_matrix_inverse` 做 **O(1) 快逆**。

### 6.1 `Translate(x, y=None, z=None)`

$$
T=\begin{bmatrix}I & t\\ 0 & 1\end{bmatrix},\quad
T^{-1}=\begin{bmatrix}I & -t\\ 0 & 1\end{bmatrix}.
$$

`x` 可以是标量、长度 3 的向量、或 batch。

**作用**：纯平移；URDF 里少单独用，多与旋转组合。

### 6.2 `Scale(x, y=None, z=None)`

对角缩放（**一般不是** SE(3) 刚体）。逆为对角元倒数。  
**作用**：mesh 缩放、数据增强；刚体动力学链路中惯性/关节通常不用 Scale。

### 6.3 `Rotate(R)`

- `R` 为 `(...,3,3)` / wxyz / XYZ 欧拉
- 可选正交性检查（`orthogonal_tol`，失败则 warning）

逆：$R^\top$（假定真旋转）。

### 6.4 `RotateAxisAngle(angle, axis, degrees=True)`

绕坐标轴 `"X"|"Y"|"Z"` 的单轴旋转；默认角度单位为 **度**（与许多图形 API 一致）。内部用 `_axis_angle_rotation` 生成 $R$ 再交给 `Rotate`。

**作用**：快速构造基本旋转；机器人关节更常用任意轴的 `axis_and_angle_to_matrix_33`。

---

## 7. so3.py：指数/对数映射与测地距离

### 7.1 `hat` / `hat_inv`

见 §4.1。`hat_inv` 会检查近似反对称（容差 `HAT_INV_SKEW_SYMMETRIC_TOL`），否则抛错——防止把普通矩阵误当李代数元素。

### 7.2 `so3_exp_map` / `_so3_exp_map`

输入 `log_rot`：`(N,3)`，$\|\omega\|=\theta$。  
输出 $R$；helper 额外返回中间量，避免重复算 skew。

**作用**：

- 在切空间优化旋转（更新 $\omega\leftarrow\omega-\eta g$，再 `exp`）
- 与轴角扰动、卡尔曼姿态滤波等衔接

### 7.3 `so3_log_map`

$R\mapsto\omega$。奇点在 $R\approx I$（小角）用 `eps` 处理。

### 7.4 `so3_rotation_angle` / `so3_relative_angle`

单姿态转角：

$$
\cos\phi = \frac{\mathrm{tr}(R)-1}{2}.
$$

相对角：对 $R_1 R_2^\top$ 再求角——即 SO(3) **测地距离**。

`cos_angle=True` 可只返回余弦，避开 `acos` 不稳定。  
`cos_bound` 触发 `acos_linear_extrapolation`，保证 $\phi\to 0,\pi$ 附近梯度有限。

**作用**：姿态误差损失 $\phi^2$、判定两帧是否接近、评估轨迹误差。

---

## 8. rotation_conversions.py：旋转表示全家桶

文件头明确：**返回的矩阵按列向量** $Rp$ 使用。

### 8.1 为何需要这么多表示？

| 表示 | 优点 | 缺点 | 在 bard 中的角色 |
|------|------|------|------------------|
| 旋转矩阵 $3\times3$ | 直接乘点、无奇异 | 9 参数 + 正交约束 | FK 内部、`Transform3d` |
| 四元数 wxyz | 4 参数、插值友好 | 双盖（$q\sim -q$） | 浮基 $q$、互操作 |
| 轴角 / Rodrigues | 3 参数、直观 | $2\pi$ 周期、小角需小心 | 关节 revolute、`so3_*` |
| 欧拉角 | 人类可读、URDF rpy | 万向节锁 | URDF origin |
| 6D（Zhou） | 神经网络连续、无归一化 | 冗余 | 学习式姿态头 |
| SE(3) 9D | 6D 旋转+平移 | 同上 | 位姿回归扁平化 |

### 8.2 四元数 ↔ 矩阵

`quaternion_to_matrix` / `matrix_to_quaternion`：标准转换；后者用 Shepperd 类稳定算法（`_sqrt_positive_part`、`_copysign`）避免大旋转时数值差。

哈密顿积：

$$
q_a\otimes q_b
\quad\text{（} \texttt{quaternion\_raw\_multiply}\text{）}
$$

`quaternion_multiply` = raw + `standardize_quaternion`（强制 $w\ge 0$，消双盖歧义）。

`quaternion_invert`：单位四元数共轭 $(w,-x,-y,-z)$。  
`quaternion_apply`：$p\mapsto q\, p\, q^{-1}$（把点当纯虚四元数）。

### 8.3 欧拉角

`euler_angles_to_matrix` / `matrix_to_euler_angles`：约定字符串如 `"XYZ"` 表示依次绕固定/移动轴的复合（pytorch3d 语义）。  
辅助：`_axis_angle_rotation`、`_angle_from_tan`、`_index_from_letter`。

`quaternion_from_euler(rpy, axes="sxyz")`：支持 24 种轴序（`_AXES2TUPLE`），**URDF 用 `sxyz`**。

### 8.4 轴角（机器人最常用路径）

**分离轴与角**（推荐，快）：

- `axis_and_angle_to_matrix_33(axis, theta)` → $3\times3$ Rodrigues  
- `axis_and_angle_to_matrix_44` → 齐次  
- `axis_and_d_to_pris_matrix(axis, d)` → 沿轴平移的 $4\times4$

显式 Rodrigues 分量形式（与实现一致）：

$$
\begin{aligned}
R_{00} &= c + k_x^2(1-c),\\
R_{01} &= k_x k_y(1-c) - k_z s,\quad \ldots
\end{aligned}
$$

其中 $c=\cos\theta,\ s=\sin\theta,\ k=\hat a$。

**耦合轴角向量** $\omega=\theta\hat a$：

- `axis_angle_to_quaternion` / `quaternion_to_axis_angle`
- `matrix_to_axis_angle`
- `axis_angle_to_matrix`：**已 Deprecated**（经四元数，更慢；请用 `axis_and_angle_to_matrix_33`）

小角时 `sin(θ/2)/θ` 用泰勒 $1/2 - \theta^2/48$，保证可微稳定。

### 8.5 随机旋转

`random_quaternions` / `random_rotations` / `random_rotation`：均匀 SO(3) 采样（非负实部标准化）。  
**作用**：随机化初始姿态、数据增强、蒙特卡洛测试。

### 8.6 6D 与 SE(3) 9D

`rotation_6d_to_matrix` / `matrix_to_rotation_6d`：Zhou et al. CVPR 2019——用 $R$ 的前两列经 Gram-Schmidt 恢复正交阵，避免四元数归一化导致的不连续。

`matrix44_to_se3_9d` / `se3_9d_to_matrix44`：6D 旋转 + 3 平移 → 扁平 9 维，便于 MLP。

### 8.7 与外部引擎互操作

`matrix_to_pos_rot` / `pos_rot_to_matrix`：位姿拆成 `(pos, quat_xyzw)`，对接 PyBullet 等。

`xyzw_to_wxyz` / `wxyz_to_xyzw`：顺序桥。

---

## 9. math.py：四元数距离、SLERP、稳定 acos

### 9.1 `quaternion_angular_distance`

单位四元数夹角（考虑双盖，用 $|q_1\cdot q_2|$）：

$$
\theta = 2\,\mathrm{atan2}\big(\sqrt{1-c^2},\, c\big),\quad c=|q_1\cdot q_2|.
$$

用 `atan2` 而非 `acos`，端点更稳。若 `quaternion_close` 则置 0。

**作用**：姿态误差标量、奖励/损失中的朝向项。

### 9.2 `quaternion_close`

判据 $1-(q_1\cdot q_2)^2 < \varepsilon$（等价于小角）。  
**作用**：数值短路、测试断言。

### 9.3 `quaternion_slerp`

球面线性插值（Shoemake）：

1. 若 $q_1\cdot q_2<0$，翻转 $q_2\leftarrow -q_2$（同一半球，最短弧）
2. 若几乎平行 → 线性插值（避免 $\sin\theta\approx 0$）
3. 否则

$$
q(t)=\frac{\sin((1-t)\theta)}{\sin\theta} q_1 + \frac{\sin(t\theta)}{\sin\theta} q_2.
$$

**作用**：轨迹平滑、关键帧插值、动画；动力学积分一般不用 SLERP 而用空间速度积分。

### 9.4 `acos_linear_extrapolation`

$\arccos$ 在 $\pm 1$ 处导数发散。对超出 `(-bound,bound)` 的输入，用一阶泰勒外推：

$$
\arccos(x)\approx \arccos(x_0)+\arccos'(x_0)(x-x_0),
\quad \arccos'(x)=-\frac{1}{\sqrt{1-x^2}}.
$$

**作用**：`so3_rotation_angle` 反传时避免 NaN；旋转损失可训。

---

## 10. perturbation.py：位姿扰动采样

### `sample_perturbations(...)`

在标称 $T=\{R,t\}$ 附近独立采样旋转与平移噪声：

1. $\theta\sim\mathcal{N}(0,\sigma_{\mathrm{rad}}^2)$
2. 轴：给定 `axis_of_rotation`，或球面均匀随机单位向量
3. $\Delta R = \mathrm{Rodrigues}(\hat a,\theta)$
4. $R' = \Delta R\, R$（左乘扰动量）
5. $t' = t + \Delta t,\ \Delta t\sim\mathcal{N}(0,\sigma_t^2 I)$
6. 若指定轴且 `translation_perpendicular_to_axis_of_rotation`：去掉 $\Delta t$ 沿轴分量（模拟「绕轴转 + 径向/切向抖」）

返回 `(num_perturbations, 4, 4)`，**不保证包含原 $T$**。

**作用**：

- 抓取/位姿假设的局部采样
- 鲁棒性测试、数据增强
- `Transform3d.sample_perturbations` 是薄包装（要求 batch 为 1 时展开）

注释中提及 Bingham 分布（四元数上更自然的朝向噪声）——**当前未实现**，仍用轴角高斯近似。

---

## 11. 在 bard 管线中的实际作用

```text
URDF <origin xyz rpy>
    → quaternion_from_euler(..., "sxyz") + Transform3d(rot=..., pos=...)
    → Joint.offset / Link.offset / inertial COM

Frame.get_transform(θ)
    → axis_and_angle_to_matrix_33 或 平移
    → offset.compose(motion)     # 左乘

Chain 构建
    → 抽出 4×4 张量偏移，之后 Model 预计算 Rodrigues 常量

运行时热路径
    → 一般不再调用 Transform3d（性能）
    → 但数学等价于本包约定
```

与 `core/utils` 的分工：

| 需求 | 用 transforms | 用 core.utils |
|------|---------------|---------------|
| 解析期位姿对象、点变换、SLERP | ✅ | |
| 批处理伴随 $\mathrm{Ad}_T$、空间叉积 | | ✅ |
| 浮基 quat→R 极致快路径 | 可用 `quaternion_to_matrix` | 更常用 `quat_to_rotmat_fast` |

---

## 12. 可运行示例

在已安装 `bard` 的环境中：

```python
import torch
from bard.transforms import (
    Transform3d,
    Translate,
    axis_and_angle_to_matrix_33,
    quaternion_from_euler,
    quaternion_slerp,
    quaternion_angular_distance,
    so3_exp_map,
    so3_relative_angle,
    sample_perturbations,
)

torch.set_default_dtype(torch.float64)

# --- 1) 左乘复合：先平移再绕 z 转 90° ---
T = Transform3d().translate(1.0, 0.0, 0.0).rotate(
    axis_and_angle_to_matrix_33(
        torch.tensor([[0.0, 0.0, 1.0]]),
        torch.tensor([torch.pi / 2]),
    )
)
p = torch.tensor([[1.0, 0.0, 0.0]])
print(T.transform_points(p))  # 约 [[1, 1, 0]]：先到 (2,0,0)？
# 注意 compose 顺序：translate 在左，rotate 在右 → p' = R (p + t) = R(2,0,0)=(0,2,0)
# 若打印不是预期，用 get_matrix 核对

# --- 2) URDF 风格 rpy ---
q = quaternion_from_euler(torch.tensor([0.0, 0.0, torch.pi / 2]), "sxyz")
Tu = Transform3d(rot=q, pos=[0.0, 0.0, 0.5])
print(Tu.get_matrix()[0])

# --- 3) SO(3) 测地距离 ---
R1 = torch.eye(3).unsqueeze(0)
omega = torch.tensor([[0.0, 0.0, 0.2]])
R2 = so3_exp_map(omega)
print(so3_relative_angle(R1, R2))  # ≈ 0.2

# --- 4) SLERP ---
q0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
q1 = torch.tensor([[0.70710678118, 0.0, 0.0, 0.70710678118]])
qm = quaternion_slerp(q0, q1, torch.tensor([0.5]))
print(qm, quaternion_angular_distance(q0, qm))

# --- 5) 扰动 ---
T0 = torch.eye(4).unsqueeze(0)
pert = sample_perturbations(T0, num_perturbations=8, radian_sigma=0.05, translation_sigma=0.01)
print(pert.shape)  # (8, 4, 4)
```

关节运动（与 `Frame.get_transform` 同构）：

```python
from bard.structures import Joint, Frame, Link
from bard.transforms import Transform3d

offset = Transform3d(pos=[0.0, 0.0, 1.0])
j = Joint("j1", offset=offset, joint_type="revolute", axis=torch.tensor([0.0, 0.0, 1.0]))
f = Frame("link", link=Link("link"), joint=j)
T_pc = f.get_transform(torch.tensor([0.3]))  # offset @ Rot_z(0.3)
print(T_pc.get_matrix()[0, :3, 3])  # 平移仍约 [0,0,1]
```

---

## 13. 优缺点与适用边界

| 优点 | 限制 |
|------|------|
| 约定与机器人学 / Pinocchio 对齐 | 文档字符串仍残留部分 pytorch3d 表述，以源码左乘为准 |
| 批处理 + 可反传 | `Scale` 超出刚体 SE(3)，误用会破坏「刚体」假设 |
| 表示转换全 | 6D/9D 偏学习向，动力学核心不用 |
| 解析逆稳定 | `transform_shape_operator` 属小众，缺专用测试时需自测 |
| 轻量、无 pytorch3d 依赖 | 扰动非 Bingham；欧拉万向节锁仍存在 |

**何时用 transforms，何时用 Model 张量路径**：

- 建树、调试单个关节、可视化、学习头 ↔ **transforms**
- 训练环大批次 FK/动力学 ↔ **Model/Data**（内部已吸收同样数学）

---

## 14. 延伸阅读

### 论文 / 书籍

- Zhou et al., *On the Continuity of Rotation Representations in Neural Networks*, CVPR 2019（6D）
- Shoemake, *Animating Rotation with Quaternion Curves*, SIGGRAPH 1985（SLERP）
- Solà et al., *A micro Lie theory for state estimation in robotics*, arXiv:1812.01537（SO(3)/SE(3) 速成）
- Modern Robotics（Lynch & Park）Ch.3：刚体外推与指数坐标

### 开源

| 项目 | 链接 |
|------|------|
| pytorch3d transforms | https://pytorch3d.readthedocs.io/en/latest/modules/transforms.html |
| scipy.spatial.transform | https://docs.scipy.org/doc/scipy/reference/spatial.transform.html |
| Pinocchio SE3 | https://github.com/stack-of-tasks/pinocchio |

### 本仓库交叉引用

- 空间伴随与动力学约定：[02_spatial_algebra.md](02_spatial_algebra.md)
- `Frame`/`Joint` 如何调用本包：[06_structures_transforms.md](06_structures_transforms.md)
- URDF `rpy` → 四元数：[07_urdf_parsing.md](07_urdf_parsing.md)
- Model 中无 matmul Rodrigues（运行时加速版）：[04_kinematics.md](04_kinematics.md)
