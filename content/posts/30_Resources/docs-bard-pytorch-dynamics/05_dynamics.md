---
title: "5. 动力学：RNEA、CRBA、ABA 与空间加速度"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard 动力学：RNEA、CRBA、ABA 与空间加速度。"
summary: "bard 动力学：RNEA、CRBA、ABA 与空间加速度。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 5
series_weight: 5
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 5. 动力学：RNEA、CRBA、ABA 与空间加速度

本章对应 Featherstone *Rigid Body Dynamics Algorithms* 中的经典递归算法，以及 bard 的批处理实现。

---

## 目录

1. [结构边界与对照](#1-结构边界与对照)
2. [刚体方程与算法角色](#2-刚体方程与算法角色)
3. [重力如何进入递归](#3-重力如何进入递归)
4. [RNEA：逆动力学](#4-rnea逆动力学)
5. [CRBA：质量矩阵](#5-crba质量矩阵)
6. [ABA：前向动力学](#6-aba前向动力学)
7. [空间加速度](#7-空间加速度)
8. [算法一致性关系](#8-算法一致性关系)
9. [示例](#9-示例)
10. [延伸阅读](#10-延伸阅读)

---

## 1. 结构边界与对照

| 算法 | 输入 | 输出 | 复杂度（树） | 代码 |
|------|------|------|--------------|------|
| RNEA | $q,\dot q,\ddot q$（$q,\dot q$ 经缓存） | $\tau$ | $O(n)$ | `_rnea_impl` |
| CRBA | $q$ | $M(q)$ | $O(n^2)$ | `_crba_impl` |
| ABA | $q,\dot q,\tau$ | $\ddot q$ | $O(n)$ | `_aba_impl` |
| Spatial Accel. | $q,\dot q,\ddot q$ | 某框 $a$ | $O(\mathrm{path})$ | `_spatial_acceleration_impl` |

均依赖 [04](04_kinematics.md) 的 $X_{\mathrm{up}},S$（及速度，除 CRBA）。接触、关节摩擦、电机动力学 **不在** 本库范围。

---

## 2. 刚体方程与算法角色

无约束开链系统：

$$
M(q)\,\ddot q + C(q,\dot q)\,\dot q + g(q) = \tau.
$$

| 算法 | 角色 |
|------|------|
| **RNEA** | 已知 $\ddot q$，求 $\tau$（含科氏、重力） |
| **CRBA** | 显式组装 $M(q)$ |
| **ABA** | 已知 $\tau$，求 $\ddot q$（不显式求 $M^{-1}$，$O(n)$） |

**为什么需要三者**：

- 控制/补偿常用 ID（RNEA）；
- 操作空间惯性、分析特征值需要 $M$（CRBA）；
- 仿真步进或把 FD 放进计算图需要 ABA（或 `solve(M, τ-h)`，但 ABA 通常更快且数值结构不同）。

---

## 3. 重力如何进入递归

世界系重力空间加速度（纯线加速度，无角）：

$$
a_g^{\mathrm{world}} = \begin{bmatrix} -g \\ 0 \end{bmatrix},\quad
g\in\mathbb{R}^3\text{（默认 }[0,0,-9.81]\text{）}.
$$

变换到基座/根：

$$
a_g^{\mathrm{base}} = \mathrm{Ad}\big(T_{\mathrm{world,root}}^{-1}\big)\, a_g^{\mathrm{world}}.
$$

固定基时根姿态为单位，$a_g^{\mathrm{base}}=a_g^{\mathrm{world}}$。  
RNEA/ABA 在根的「父加速度」中加入 $a_g$，等效于重力项 $g(q)$。

**空间加速度 API 不加重力**——它报告的是运动学意义上的刚体加速度。

---

## 4. RNEA：逆动力学

### 4.1 是什么 / 为什么

Recursive Newton–Euler Algorithm：自根向叶传播空间加速度，再自叶向根传播空间力，最后投影到关节得到力矩。

### 4.2 公式（Featherstone 形式，`[v;ω]`）

**正向（加速度）**：

$$
a_{i} = X_{\mathrm{up},i}\, a_{\mathrm{parent}} + S_{i}\ddot q_{i} + \mathrm{ad}_{v_{i}}(vJ_{i}),
$$

其中 $vJ_{i}=S_{i}\dot q_{i}$。根父加速度：浮基为 $a_{\mathrm{base}}+a_g$，固定基为 $a_g$。

**连杆牛顿–欧拉**：

$$
f_{i} = I_{i} a_{i} + \mathrm{ad}^{*}_{v_{i}}(I_{i} v_{i}).
$$

**反向（力）**：

$$
f_{\mathrm{parent}} \mathrel{+}= X_{\mathrm{up},c}^\top f_{c}.
$$

**关节力矩**：

$$
\tau_{j} = S_{j}^\top f_{j}.
$$

浮基：广义力前 6 维取根连杆空间力 $f_{\mathrm{urdf\_root}}$（外力/基座扳手）。

### 4.3 实现要点 `_rnea_impl`

1. 校验 `has_velocity`；解析 `gravity`。
2. 算 $a_g^{\mathrm{base}}$（用根 `T_world`）。
3. **按层级**前向写 `data.a`（批处理同深度）。
4. 向量化初始化所有节点 $f_i$；逆拓扑累加 $X^\top f$。
5. `S^\top f` gather 到 `tau_out` 的速度索引；浮基写前 6 维。
6. 若 `qdd.requires_grad`：对 `a,f` **新分配**（非原地），以保梯度。

**不** `torch.compile`；无 Triton。

### 4.4 适用

- 重力补偿：$\tau_g = \mathrm{RNEA}(q,\dot q=0,\ddot q=0)$
- 计算科氏：$\tau_{C} = \mathrm{RNEA}(q,\dot q,\ddot q=0)-\tau_g$
- 可微：`d(tau)/d(qdd)` 支持（见 [08](08_performance_autograd.md)）

---

## 5. CRBA：质量矩阵

### 5.1 是什么 / 为什么

Composite Rigid Body Algorithm：自叶向根合成复合惯量 $I^{c}$，再组装 $M_{ij}=S_i^\top I^{c}_{\mathrm{lca}} S_j$ 结构等价形式。

### 5.2 复合惯量

$$
I_{i}^{c} \leftarrow I_{i},\qquad
I_{p}^{c} \mathrel{+}= X_{\mathrm{up}}^\top I_{i}^{c} X_{\mathrm{up}}.
$$

热点：$X^\top I X$ 的 $6\times6$ 双乘积 → 可选 Triton `fused_xtmx_add`（CUDA、无 grad）。

### 5.3 组装

1. 浮基：$M[:6,:6] = I^{c}_{\mathrm{root}}$
2. 对每个驱动节点 $i$：$F = I_i^{c} S_i$，对角 $M_{ii}=S_i^\top F$
3. 沿父链：$F \leftarrow X^\top F$；遇祖先关节 $j$ 写 $M_{ij}=S_j^\top F$；到根写基座–关节耦合 $M[:6,j]=F$

$M$ 对称；实现写满后可依赖对称性（测试检查对称与 SPD）。

### 5.4 实现要点

- 仅需位置层 → `update_kinematics(q)` 即可。
- Autograd：`Ic` 用 list 函数式累加，支持 `dM/dq`。
- Eager：原地 `add_` 或 Triton。

---

## 6. ABA：前向动力学

### 6.1 是什么 / 为什么

Articulated Body Algorithm（Featherstone Table 7.1 / 新版 Table 9.5）：用铰接体惯量在 $O(n)$ 内由 $\tau$ 求 $\ddot q$，避免显式 $M^{-1}$。

### 6.2 三遍

**Pass 1（可向量化）**

$$
IA \leftarrow I,\quad
pA = \mathrm{ad}^{*}_{v}(I v),\quad
c = \mathrm{ad}_{v}(vJ)\ \text{（驱动关节）}.
$$

**Pass 2（反向，逐节点）** — 驱动关节：

$$
\begin{aligned}
U &= IA\, S,\quad d = S^\top U,\quad u = \tau_j - S^\top pA,\\
Ia &= IA - U U^\top / d,\\
pa &= pA + Ia\, c + U\,(u/d),\\
IA_p &\mathrel{+}= X^\top Ia\, X,\quad
pA_p &\mathrel{+}= X^\top pa.
\end{aligned}
$$

固定关节：直接传播 $X^\top(\cdot)X$。Triton 可用于 $X^\top Ia X$。

**Pass 3（前向，层级）**

- 浮基根：解 $IA_{\mathrm{root}} a = \tau_{\mathrm{base}}-pA$，映射到节点 0，$\ddot q_{\mathrm{base}} = a_{\mathrm{node0}}-a_g$
- 子节点：$a'=X a_p+c$，$\ddot q=(u-U^\top a')/d$，$a=a'+S\ddot q$

### 6.3 实现要点

- 要求 `has_velocity`
- `tau.requires_grad` 时新分配缓冲
- 不 compile（与 RNEA/CRBA 相同策略：树循环 + 小矩阵）

---

## 7. 空间加速度

路径上递推（**无重力**）：

$$
a_i = X_{\mathrm{up},i} a_{\mathrm{parent}} + S_i\ddot q_i + \mathrm{ad}_{v_i} vJ_i,
$$

根父：$a_{\mathrm{base}}$ 或 0。世界系：$a_w=\mathrm{Ad}(T_{w\leftarrow\mathrm{body}})a_{\mathrm{local}}$。

输出 `(B,6)` 为 `[linear; angular]`。可 `torch.compile`。用于检验、末端加速度控制等。

---

## 8. 算法一致性关系

测试与数值上应满足（无摩擦）：

1. **零速度时**：$\mathrm{RNEA}(q,0,\ddot q) \approx M(q)\ddot q + g(q)$，且 $g=\mathrm{RNEA}(q,0,0)$
2. **ABA–RNEA**：$\mathrm{RNEA}(q,\dot q,\mathrm{ABA}(q,\dot q,\tau)) \approx \tau$
3. **ABA–CRBA**：在合适偏置下与 $M^{-1}(\tau-h)$ 一致（见 `test_autograd` / `test_robot_dynamics`）

ABA 相对 Pinocchio 的绝对误差通常略大于 FK（多遍累积舍入），论文表 1 约 $10^{-12}$–$10^{-10}$（float64）。

---

## 9. 示例

```python
from pathlib import Path
import torch
import bard

model = bard.build_model_from_urdf(Path("examples/simple_arm.urdf")).to(dtype=torch.float64)
data = bard.create_data(model, max_batch_size=8)
B = 8
q = torch.randn(B, model.nq, dtype=torch.float64)
qd = torch.randn(B, model.nv, dtype=torch.float64)
qdd = torch.randn(B, model.nv, dtype=torch.float64)

bard.update_kinematics(model, data, q, qd)
tau = bard.rnea(model, data, qdd)
M = bard.crba(model, data)
qdd2 = bard.aba(model, data, tau)

# 往返：RNEA(ABA(τ)) 应接近原 τ（浮点误差内）
bard.update_kinematics(model, data, q, qd)
tau_check = bard.rnea(model, data, qdd2)
print((tau - tau_check).abs().max().item())

ee = model.get_frame_id("end_effector_link")
a = bard.spatial_acceleration(model, data, qdd, ee, reference_frame="world")
print(a.shape)  # (8, 6)
```

浮基完整示例见仓库 `examples/03_inverse_dynamics_floating_base.py`。

---

## 10. 延伸阅读

### 论文 / 书籍

- Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008.（RNEA Ch.5–6，CRBA Ch.6，ABA Ch.7）
- Wang et al., arXiv:2605.31481，§3 与实验表 1
- Carpentier et al., Pinocchio；解析导数 RSS 2018

### 开源对照实现

| 项目 | 链接 |
|------|------|
| Pinocchio | https://github.com/stack-of-tasks/pinocchio |
| RBDL | https://github.com/rbdl/rbdl |
| Drake | https://github.com/RobotLocomotion/drake |
| Spatial_v2 (MATLAB, Featherstone) | http://royfeatherstone.org/spatial/ |

### 博客 / 笔记

- “The Recursive Newton-Euler Algorithm” 类教程（搜索 Featherstone RNEA tutorial）
- Pinocchio 教程：https://github.com/stack-of-tasks/pinocchio/blob/devel/doc/d-practical-exercises/
