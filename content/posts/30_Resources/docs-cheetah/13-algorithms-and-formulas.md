---
title: "13 核心算法与数学公式"
subtitle: ""
date: 2026-07-07T12:00:00+08:00
draft: false
authors: [Steven]
description: "系统推导 Cheetah-Software 的浮基动力学、腿运动学、状态估计、Convex MPC、Balance QP、WBIC、摆动轨迹与步态算法，并给出源码映射、数值实现和调试方法。"
summary: "从多体动力学和卡尔曼滤波到 MPC、QP 与全身控制，完整梳理 Cheetah-Software 核心算法、数学公式、工程假设及验证方法。"
tags: [cheetah, robots, algorithms, dynamics, MPC, WBC, state-estimation]
categories: [docs cheetah, robots]
series: [cheetah-docs]
weight: 14
series_weight: 14
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---
# 13 — 核心算法与数学公式（完整技术文档）

本章对 Cheetah-Software 中每个核心算法给出三层说明：

1. **通俗理解** — 用日常语言说明「在算什么、为什么需要」  
2. **算法原理** — 核心思路与计算流程  
3. **公式推导** — 从物理/数学出发推到源码中的形式  

各节末尾标注 **源码对应**。符号约定见 §1。

本文不是对各模块 API 的重复罗列，而是回答以下四类问题：

1. 系统的状态、输入、输出和约束分别是什么；
2. 公式从哪条物理定律或优化目标得到；
3. 数学模型经过哪些近似后，才能在实时控制周期内求解；
4. 公式如何映射到源码，以及实现时应检查哪些数值问题。

{{< admonition note "坐标系说明" false >}}
本章默认采用右手坐标系，并以仓库源码中的实际矩阵排列和符号约定为准。阅读空间向量部分前，建议先阅读 [14 空间向量代数](./14-spatial-vector-algebra.md)。不同模块可能分别使用 body、world、yaw-aligned 坐标系，使用公式时必须同时核对向量所在坐标系。
{{< /admonition >}}

---

## 0. 控制栈与数学问题总览

| 层级 | 主要输入 | 主要输出 | 数学问题 | 典型规模 |
|------|----------|----------|----------|----------|
| 状态估计 | IMU、编码器、接触相位 | $p,v,R,\omega$ | 线性 Kalman Filter | 18 维状态、28 维观测 |
| 步态与摆腿 | 速度指令、相位 | 接触表、足端轨迹 | 周期相位机 + Bézier 插值 | 每足独立更新 |
| Convex MPC | 当前状态、参考轨迹、接触表 | 未来 GRF 序列 | 带线性约束的凸 QP | $12N$ 个控制变量 |
| BalanceController | 当前/期望质心状态 | 单步 GRF | 单时刻 wrench 分配 QP | 12 个力变量 |
| KinWBC / WBIC | 任务、接触、期望 GRF | $q_{des},\dot q_{des},\tau$ | 层级运动学 + 动力学 QP | 18 DOF 浮基模型 |
| 动力学仿真 | 状态、力矩、接触力 | $\ddot q$、下一时刻状态 | ABA + 接触冲量 | 树形递推 |

这些算法形成闭环：估计器提供状态，MPC 规划地面反力，WBC 将质心和足端任务转换成关节命令，仿真或真机执行后产生下一周期的传感器数据。

---

## 1. 符号约定

| 符号 | 含义 |
|------|------|
| $\mathbf{q} \in \mathbb{R}^{18}$ | 广义坐标：6 浮基 + 12 关节 |
| $\mathbf{f}_i \in \mathbb{R}^3$ | 第 $i$ 足地面反力（世界系） |
| $\mathbf{r}_i$ | 足端相对质心位置（世界系） |
| $m$ | 机器人总质量 |
| $\mathbf{I}_w$ | 世界系惯性张量 |
| $R_{yaw}$ | 仅绕 $z$ 轴的 yaw 旋转矩阵 |
| $\mu$ | 地面摩擦系数 |
| $[\mathbf{v}]_\times$ | 向量 $\mathbf{v}$ 的反对称矩阵，满足 $[\mathbf{v}]_\times \mathbf{u} = \mathbf{v}\times\mathbf{u}$ |
| $\mathbf{H}(\mathbf{q})$ | 广义质量矩阵，Cheetah 浮基模型中为 $18\times18$ |
| $\mathbf{J}_c$ / $\mathbf{J}_t$ | 接触 Jacobian / 任务 Jacobian |
| $\mathbf{S}$ | 执行器选择矩阵，只选择 12 个关节自由度 |
| $\mathbf{Q},\mathbf{R}$ | Kalman Filter 过程噪声与观测噪声协方差 |
| $\mathbf{H}_{qp},\mathbf{g}_{qp}$ | QP 的 Hessian 与一次项，避免和动力学质量矩阵混淆 |
| $N$ | MPC 预测步数（horizon） |

### 1.1 坐标系与旋转约定

本文使用以下记号区分坐标系：

$$
{}^W\mathbf{p},\quad {}^B\mathbf{p},\quad {}^Y\mathbf{p}
$$

分别表示世界系（World）、机身系（Body）和仅消除 yaw 的对齐系（Yaw-aligned）中的向量。若 $R_{WB}$ 把 body 系向量旋转到 world 系，则：

$$
{}^W\mathbf{v}=R_{WB}{}^B\mathbf{v},\qquad
{}^B\mathbf{v}=R_{WB}^T{}^W\mathbf{v}
$$

源码中常见的 `rBody`、`rBody.transpose()` 必须结合变量定义判断方向，不能只凭变量名推断。尤其是角速度、足端位置与地面反力，在进入叉乘、惯性张量或 Jacobian 前必须处于同一坐标系。

### 1.2 维度检查原则

推导和实现中最有效的自检方法是维度检查。例如：

$$
\underbrace{\mathbf{J}_c}_{3n_c\times18}
\underbrace{\mathbf{H}^{-1}}_{18\times18}
\underbrace{\mathbf{J}_c^T}_{18\times3n_c}
=
\underbrace{\boldsymbol{\Lambda}^{-1}}_{3n_c\times3n_c}
$$

若矩阵可以相乘但物理单位不一致，同样说明公式存在问题。位置权重、速度权重、角度权重和力正则项具有不同量纲，QP 中的权重不能仅按数值大小直接比较。

---

## 2. 浮基动力学

**源码**：`FloatingBaseModel.h/.cpp`，`DynamicsSimulator.h`

---

### 2.1 运动方程（共性基础）

#### 通俗理解

把 Cheetah 看成 **18 个自由度** 的机械系统：机身可以在空中自由飘移/旋转（6 DOF），四条腿各 3 个关节（12 DOF）。动力学回答的问题是：**给定各关节力矩和足端接触力，机身和关节会以多快的加速度运动？** 反过来也可以问：**要达到某种加速度，需要多大扭矩？**

#### 算法原理

经典拉格朗日/牛顿形式的多体方程：

$$
\mathbf{H}(\mathbf{q})\ddot{\mathbf{q}} + \mathbf{C}(\mathbf{q}, \dot{\mathbf{q}})\dot{\mathbf{q}} + \mathbf{G}(\mathbf{q}) = \mathbf{J}_c^T \mathbf{F}_r + \mathbf{S}^T \boldsymbol{\tau}
$$

- $\mathbf{H}$：广义质量矩阵（含耦合）  
- $\mathbf{C}\dot{\mathbf{q}}$：科氏/离心力  
- $\mathbf{G}$：重力  
- $\mathbf{J}_c^T \mathbf{F}_r$：接触力映射到广义力  
- $\mathbf{S}^T \boldsymbol{\tau}$：关节力矩（$\mathbf{S}$ 只选 12 个关节自由度）

**朴素做法**是每步组装 $\mathbf{H}$ 再求逆，复杂度 $O(n^3)$。Featherstone 用 **空间向量** 把树形结构上的递推做到 **$O(n)$**，于是有了下面三个经典算法。

| 算法 | 函数 | 问的问题 |
|------|------|----------|
| CRBA | `massMatrix()` | 只要 $\mathbf{H}(\mathbf{q})$ |
| RNEA | `inverseDynamics()` | 已知 $\ddot{\mathbf{q}}$ → 求 $\boldsymbol{\tau}$ |
| ABA | `runABA()` | 已知 $\boldsymbol{\tau}$ → 求 $\ddot{\mathbf{q}}$ |

仿真 `DynamicsSimulator::step()` 每步调用 **ABA**；WBC 逆动力学路径调用 **RNEA**。

#### 公式推导（从牛顿第二定律到广义形式）

对第 $i$ 个连杆，牛顿-欧拉方程（世界系）：

$$
m_i \ddot{\mathbf{c}}_i = \mathbf{f}_i + \sum \text{子连杆力}, \quad
\mathbf{I}_i \dot{\boldsymbol{\omega}}_i + \boldsymbol{\omega}_i \times (\mathbf{I}_i \boldsymbol{\omega}_i) = \boldsymbol{\tau}_i + \cdots
$$

把所有连杆方程通过 **运动学约束**（关节只允许特定方向转动）组装，消去内部约束力，得到关于 $\mathbf{q}$ 的 **18 维** 方程，即上式。$\mathbf{H}$ 的对称正定来自系统动能 $T = \frac{1}{2}\dot{\mathbf{q}}^T \mathbf{H} \dot{\mathbf{q}}$。

> 对固定基机器人，$\mathbf{H}$ 通常正定；对使用最小浮基坐标并正确处理基座自由度的模型也应可逆。若使用冗余姿态参数或尚未消除的约束坐标，则需要重新检查“正定/可逆”的前提。

### 2.2 RNEA — 递归牛顿-欧拉算法

#### 解决的问题

RNEA（Recursive Newton-Euler Algorithm）求解逆动力学：已知 $\mathbf{q}$、$\dot{\mathbf{q}}$、$\ddot{\mathbf{q}}$ 和外力，计算实现该运动所需的广义力。

$$
\boldsymbol{\tau}_{gen}
=
\mathbf{H}(\mathbf{q})\ddot{\mathbf{q}}
+\mathbf{C}(\mathbf{q},\dot{\mathbf{q}})\dot{\mathbf{q}}
+\mathbf{G}(\mathbf{q})
-\mathbf{J}_c^T\mathbf{F}_r
$$

算法包含两趟递推：

1. 根到叶：计算每个连杆的空间速度、空间加速度与偏置加速度；
2. 叶到根：计算空间惯性力，并将子树作用力投影到关节运动子空间。

对单自由度关节 $i$：

$$
\tau_i=\mathbf{S}_i^T\hat{\mathbf{f}}_i
$$

其中 $\hat{\mathbf{f}}_i$ 是连杆及其全部子树传回该关节的空间力。令 $\ddot{\mathbf{q}}=0$ 可得到偏置项 $\mathbf{C}\dot{\mathbf{q}}+\mathbf{G}$；令 $\dot{\mathbf{q}}=0$ 且关闭重力，则可以分列构造质量矩阵。

### 2.3 CRBA — 复合刚体算法

CRBA（Composite Rigid Body Algorithm）只计算质量矩阵 $\mathbf{H}(\mathbf{q})$。它从叶节点向根节点累积复合惯性：

$$
\mathbf{I}^{C}_{parent}
\mathrel{+}=
\mathbf{X}_{up}^T\mathbf{I}^{C}_{child}\mathbf{X}_{up}
$$

质量矩阵的元素可理解为两个关节运动子空间通过复合惯性产生的耦合：

$$
H_{ij}=\mathbf{S}_i^T\mathbf{I}^{C}\mathbf{S}_j
$$

CRBA 的复杂度通常为 $O(n^2)$，但避免了通过 $n$ 次完整逆动力学“探测”质量矩阵。WBC 需要显式 $\mathbf{H}$ 时使用该路径；纯正向仿真则更适合直接使用 ABA。

---

### 2.4 ABA — 铰接体算法（Articulated Body Algorithm）

#### 通俗理解

**输入**：12 个关节力矩 + 重力 + 足端外力。  
**输出**：机身线/角加速度 + 12 个关节角加速度。

可以把它想象成 **从脚尖往身体「汇总有效质量/惯量」**，再从身体往脚尖 **分配加速度**。之所以快，是因为不需要把 $18\times 18$ 的 $\mathbf{H}$ 整个求逆。

#### 算法原理

ABA 分 **两趟扫描**（见 `FloatingBaseModel::runABA`）：

**第一趟（叶 → 根）**：`updateArticulatedBodies()`  
对每个关节，把子树合并成 **铰接体惯性** $\mathbf{IA}_i$——含义是：「如果在这个关节处剪断，下方整棵子树对外表现的等效 6×6 惯性」。

**第二趟（根 → 叶）**：  
1. 从浮基开始求 $\mathbf{a}_{base}$（含重力 $\mathbf{g}$）  
2. 对每个关节 $i$：已知父连杆加速度 $\mathbf{a}_{parent}$，用 $\tau_i$ 和铰接体参数解出 $\ddot{q}_i$，再向下传递 $\mathbf{a}_i$

中间变量（源码命名）：$\mathbf{IA}$（铰接体惯性）、$\mathbf{U},\ d$（力传播系数）、$\mathbf{pA}$（偏置力）、$\mathbf{u}$（等效关节力）。

#### 公式推导（单自由度关节简化版）

设关节 $i$ 的等效标量惯量 $d_i = \mathbf{S}_i^T \mathbf{IA}_i \mathbf{S}_i$，偏置力项 $p_i$，关节力矩 $\tau_i$，则关节加速度：

$$
\ddot{q}_i = \frac{\tau_i - \mathbf{S}_i^T p_i - \mathbf{U}_i^T \mathbf{a}_{parent}}{d_i}
$$

父连杆感受到的反作用力向上合并到 $\mathbf{pA}_{parent}$。浮基（6 DOF）最终解：

$$
\mathbf{a}_{base} = \mathbf{IA}_5^{-1}\left(\mathbf{u}_{base} - \cdots\right)
$$

源码中 `_invIA5.solve(...)` 即此步。完整 6×6 空间向量形式见 Featherstone, *Rigid Body Dynamics Algorithms*, Algorithm 7.1。

**与 RNEA 的对偶**：RNEA 自叶向根累加 **力**，ABA 自叶向根累加 **惯性**、自根向叶分配 **加速度**；二者共享同一套 $\mathbf{X}_{up}$（空间变换）和 $\mathbf{S}$（运动子空间）。

---

### 2.5 空间惯性矩阵

#### 通俗理解

普通 3×3 惯性张量只描述 **绕质心旋转**。空间 6×6 惯性 **把平移和旋转绑在一起**，这样在连杆坐标系之间变换时，只需一个 6×6 矩阵乘法，不必分开处理质心偏移。

#### 公式推导

设连杆坐标系原点处测得的 6×6 空间惯性为 $\mathcal{I}$，质心偏移 $\mathbf{c}$，质心惯性 $\mathbf{I}_c$，质量 $m$：

$$
\mathcal{I} = \begin{bmatrix}
\mathbf{I}_c + m[\mathbf{c}]_\times[\mathbf{c}]_\times^T & m[\mathbf{c}]_\times \\
m[\mathbf{c}]_\times^T & m\mathbf{I}_3
\end{bmatrix}
$$

其中 $[\mathbf{c}]_\times$ 满足 $[\mathbf{c}]_\times \mathbf{v} = \mathbf{c}\times\mathbf{v}$。  
**源码对应**：`SpatialInertia.h` 构造函数。

---

### 2.6 接触逆惯性（Sequential Impulse）

#### 通俗理解

仿真里足端戳进地面时，不能穿模。需要在 **速度层面** 施加冲量，把法向速度「弹回去」。问题是：推足端 1N，整机加速度多大？取决于 **整机有多「愿意」在这个方向动**——这就是 **逆接触惯性** $\Lambda^{-1}$。

#### 算法原理

接触约束：足端法向速度 $v_n \to 0$（或带恢复系数）。设接触 Jacobian 为 $\mathbf{J}_c$（1×18 或 3×18），单位测试力 $\mathbf{f}$ 产生的广义加速度 $\ddot{\mathbf{q}} = \mathbf{H}^{-1}\mathbf{J}_c^T \mathbf{f}$，则足端沿 $\mathbf{f}$ 方向的 **逆惯性**：

$$
\Lambda^{-1} = \mathbf{J}_c \mathbf{H}^{-1} \mathbf{J}_c^T
$$

冲量更新：$\Delta v = -\Lambda (v_{rel})$。多接触时用 **Projected Gauss-Seidel** 迭代（`ContactImpulse`）。

#### 公式推导

约束 $ \phi = h(\mathbf{q}) \ge 0 $，速度级 $\mathbf{J}_c \dot{\mathbf{q}} \ge 0$。冲量 $\boldsymbol{\lambda}$ 使 $\dot{\mathbf{q}}^+ = \dot{\mathbf{q}}^- + \mathbf{H}^{-1}\mathbf{J}_c^T \boldsymbol{\lambda}$。  
代入约束 $\mathbf{J}_c \dot{\mathbf{q}}^+ = \mathbf{0}$ 得：

$$
\mathbf{J}_c \mathbf{H}^{-1} \mathbf{J}_c^T \boldsymbol{\lambda} = -\mathbf{J}_c \dot{\mathbf{q}}^- \quad \Rightarrow \quad \boldsymbol{\Lambda} = \left(\mathbf{J}_c \mathbf{H}^{-1} \mathbf{J}_c^T\right)^{-1}
$$

**源码对应**：`applyTestForce()` 用 ABA 结构 **$O(n)$** 算 $\Lambda^{-1}$，不显式求 $\mathbf{H}^{-1}$（见 `FloatingBaseModel.cpp` L40–84）。

---

### 2.7 执行器模型

#### 通俗理解

真实电机不是「想要多少扭矩就给多少」：电压有限、反电势随转速升高、减速器存在摩擦。仿真若不建模，会出现 **不符合真实执行器能力的跳跃或超速**。

#### 算法原理

等效 DC 电机电路：$V = iR + V_{bemf}$，扭矩 $\tau_m = K_T i$。关节侧扭矩经减速比 $N$ 放大，并 clamp 到电池电压与最大扭矩。

#### 公式

$$
\begin{aligned}
V_{bemf} &= \dot{q}_j \cdot N \cdot K_T \cdot 2 \\
i &= \tau_m / (K_T \cdot 1.5) \\
V &= \mathrm{clamp}(i R + V_{bemf}, \pm V_{bat}) \\
\tau_j &= N \cdot \mathrm{clamp}\!\left(\frac{K_T \cdot 1.5 (V - V_{bemf})}{R}, \pm \tau_{max}\right) - d \dot{q}_j - f_c \,\mathrm{sgn}(\dot{q}_j)
\end{aligned}
$$

**源码对应**：`ActuatorModel.h`

---

## 3. 单腿运动学

**源码**：`LegController.cpp` → `computeLegJacobianAndPosition`

---

### 3.1 通俗理解

每条腿 3 个关节（外展 abd、髋 hip、膝 knee），像 **肩-肘-腕** 链。控制器/WBC 需要知道：**关节角 → 足端在哪、关节角速度 → 足端多快**，以及反向 **足端力 → 关节力矩**（$\boldsymbol{\tau} = \mathbf{J}^T \mathbf{f}$）。

### 3.2 算法原理

在 **hip 坐标系**（原点在髋 pivot，轴向与机身对齐）下，用 Denavit-Hartenberg 风格的连杆变换连乘，得到足端位置 $\mathbf{p}(\mathbf{q})$，再对 $\mathbf{q}$ 求偏导得 Jacobian $\mathbf{J}$。

参数：$l_1$ 外展偏置、$l_2$ 大腿、$l_3$ 小腿、$l_4$ 膝 y 向偏置、$s=\pm 1$ 左右腿镜像。

### 3.3 公式推导

记 $c_i=\cos q_i$，$s_i=\sin q_i$，$c_{23}=\cos(q_{hip}+q_{knee})$，$s_{23}=\sin(q_{hip}+q_{knee})$。

**Step 1 — 在 sagittal 平面（暂设 abd=0）**，足端相对髋：

$$
p_x^{2D} = l_2 s_2 + l_3 s_{23}, \quad p_z^{2D} = -(l_2 c_2 + l_3 c_{23})
$$

**Step 2 — 外展旋转** 绕 $x$ 轴（abd），并加 $y$ 向髋宽 $(l_1+l_4)s$：

$$
\begin{aligned}
p_x &= l_3 s_{23} + l_2 s_2 \\
p_y &= (l_1 + l_4)\, s \cos q_{abd} + l_3 s_1 c_{23} + l_2 c_2 s_1 \\
p_z &= (l_1 + l_4)\, s \sin q_{abd} - l_3 c_1 c_{23} - l_2 c_1 c_2
\end{aligned}
$$

**Step 3 — Jacobian**：$\mathbf{J}_{ij} = \partial p_i / \partial q_j$，对上面三式直接求导即得源码中的 3×3 矩阵（见 `LegController.cpp` L284–294）。

**Step 4 — 力矩映射**（虚功原理）：

$$
\delta W = \mathbf{f}^T \delta \mathbf{p} = \mathbf{f}^T \mathbf{J} \delta \mathbf{q} = \boldsymbol{\tau}^T \delta \mathbf{q} \quad \Rightarrow \quad \boldsymbol{\tau} = \mathbf{J}^T \mathbf{f}
$$

**LegController 总命令**：

$$
\boldsymbol{\tau} = \boldsymbol{\tau}_{ff} + \mathbf{J}^T \left(\mathbf{f}_{ff} + \mathbf{K}_p(\mathbf{p}_{des}-\mathbf{p}) + \mathbf{K}_d(\mathbf{v}_{des}-\mathbf{v})\right) + \mathbf{K}_q(\mathbf{q}_{des}-\mathbf{q}) + \mathbf{K}_{\dot{q}}(\dot{\mathbf{q}}_{des}-\dot{\mathbf{q}})
$$

### 3.4 速度逆解、奇异位形与阻尼伪逆

若需要根据足端期望速度求关节速度，理想非奇异情况下：

$$
\dot{\mathbf{q}}=\mathbf{J}^{-1}\dot{\mathbf{p}}
$$

但腿接近完全伸直、折叠或某些轴线共线时，$\det(\mathbf{J})\to0$，直接求逆会放大噪声。更稳健的阻尼最小二乘（Damped Least Squares）形式为：

$$
\dot{\mathbf{q}}
=
\mathbf{J}^T
(\mathbf{J}\mathbf{J}^T+\lambda^2\mathbf{I})^{-1}
\dot{\mathbf{p}}
$$

其中 $\lambda>0$ 是阻尼。工程上还应同时限制关节位置、速度和力矩，并通过最小奇异值 $\sigma_{min}(\mathbf{J})$ 或条件数监测奇异性。

### 3.5 足端阻抗与关节阻抗的关系

笛卡尔刚度通过 Jacobian 映射到局部关节刚度，忽略 Jacobian 随姿态变化产生的高阶项时：

$$
\mathbf{K}_q^{equiv}\approx\mathbf{J}^T\mathbf{K}_x\mathbf{J}
$$

因此相同的足端 $K_p$ 在不同腿姿下对应不同关节刚度和稳定裕度。调参时不能只检查单一站姿，还要覆盖落脚、伸腿和收腿等典型构型。

---

## 4. 状态估计 — 线性卡尔曼滤波

**源码**：`PositionVelocityEstimator.cpp`

---

### 4.1 通俗理解

真机 **没有 GPS**。IMU 能测加速度和角速度，但加速度二次积分会 **疯狂漂移**。腿在地上撑住时，足端相对世界 **几乎不动**——这是天然的「零速修正」来源。卡尔曼滤波把 IMU 预测和足端运动学测量 **按可信度加权融合**。

### 4.2 算法原理

维护 18 维状态：机身位置/速度 + 4 个足端世界坐标。  
- **预测**：用 IMU 加速度积分（类似 $p \leftarrow p + v\Delta t$，$v \leftarrow v + a\Delta t$）  
- **更新**：用编码器 FK 算出的「足相对 body 位置/速度」和「足高≈0」修正状态  
- **摆动腿**：足端在动，测量不可信 → 增大噪声（降低 trust）

### 4.3 公式推导

#### 4.3.1 状态与运动模型

连续时间：

$$
\dot{\mathbf{p}}_b = \mathbf{v}_b, \quad \dot{\mathbf{v}}_b = \mathbf{a}_{imu} + \mathbf{g} + \mathbf{w}_v, \quad \dot{\mathbf{p}}_{fi} = \mathbf{w}_{f,i}
$$

足端位置建模为 **随机游走**（实际变化慢，主要靠观测校正）。欧拉离散（步长 $\Delta t$）：

$$
\mathbf{x}_{k+1} = \mathbf{A}\mathbf{x}_k + \mathbf{B}\mathbf{a}_k + \mathbf{w}_k
$$

$$
\mathbf{A} = \begin{bmatrix}
\mathbf{I} & \Delta t \mathbf{I} & \mathbf{0} \\
\mathbf{0} & \mathbf{I} & \mathbf{0} \\
\mathbf{0} & \mathbf{0} & \mathbf{I}_{12}
\end{bmatrix}, \quad
\mathbf{B} = \begin{bmatrix} \mathbf{0} \\ \Delta t \mathbf{I} \\ \mathbf{0} \end{bmatrix}
$$

其中 $\mathbf{a}_k = \mathbf{a}_{world} + \mathbf{g}$（源码 L96：`aWorld + g`）。

#### 4.3.2 观测模型

理想情况下，若 $\mathbf{p}_{fi}$ 为足 $i$ 的世界坐标，$\mathbf{p}_b$ 为 body 世界坐标，则 body 系下足位置：

$$
\mathbf{p}_{rel,i}^{world} = \mathbf{p}_{fi} - \mathbf{p}_b
$$

FK 给出 $\hat{\mathbf{p}}_{rel,i} = R_b^T(\mathbf{p}_{hip,i}+\mathbf{p}_{leg,i})$。定义观测：

$$
\mathbf{y}_{p,i} = \mathbf{p}_b - \mathbf{p}_{fi} \approx -\hat{\mathbf{p}}_{rel,i}^{body}
$$

即 $\mathbf{y}_{p,i} = \mathbf{C}_{p,i}\mathbf{x}$，$\mathbf{C}_{p,i}$ 在 $\mathbf{p}_b$ 块为 $\mathbf{I}$，在 $\mathbf{p}_{fi}$ 块为 $-\mathbf{I}$（源码 `_C.block(0,6,12,12) = -I`）。

同理速度观测（含 $\boldsymbol{\omega}\times\mathbf{r}$ 项）：

$$
\mathbf{y}_{v,i} = \mathbf{v}_b - \dot{\mathbf{p}}_{fi} \approx -R_b^T(\boldsymbol{\omega}_{body}\times\mathbf{p}_{rel,i}+\dot{\mathbf{p}}_{rel,i})
$$

足高观测（触地时 world 系 $z$ 分量之和≈0）：

$$
z_{foot,i} = p_{b,z} + (R_b^T \mathbf{p}_{rel,i})_z \approx 0
$$

对应 `_C(24+i, 8+3i) = 1` 等稀疏结构。

#### 4.3.3 卡尔曼递推

**预测**：

$$
\hat{\mathbf{x}}_{k|k-1} = \mathbf{A}\hat{\mathbf{x}}_{k-1} + \mathbf{B}\mathbf{a}_k, \quad
\mathbf{P}_{m} = \mathbf{A}\mathbf{P}_{k-1}\mathbf{A}^T + \mathbf{Q}
$$

**更新**（标准 KF）：

$$
\mathbf{S} = \mathbf{C}\mathbf{P}_{m}\mathbf{C}^T + \mathbf{R}, \quad
\mathbf{K} = \mathbf{P}_{m}\mathbf{C}^T\mathbf{S}^{-1}
$$

$$
\hat{\mathbf{x}}_{k} = \hat{\mathbf{x}}_{k|k-1} + \mathbf{K}(\mathbf{y}_k - \mathbf{C}\hat{\mathbf{x}}_{k|k-1}), \quad
\mathbf{P}_{k} = (\mathbf{I} - \mathbf{K}\mathbf{C})\mathbf{P}_{m}
$$

**Trust 调制**（摆动相）：$\text{trust}_i \in [0,1]$ 由 Gait 相位在触地/离地窗口线性 ramp；trust 低时 $R_i, Q_{p_{fi}}$ 放大 $(1+(1-\text{trust})M)$ 倍（$M=100$），滤波器 **几乎忽略** 该足测量。

### 4.4 可观性、漂移与接触失配

该滤波器能约束短期速度和高度漂移，但不等价于全局定位系统：

- 在所有足均摆动时，足端静止假设失效，位置和速度主要依赖 IMU 积分；
- 长时间匀速运动时，绝对水平位置仍不可观，会保留全局平移漂移；
- 足端打滑却被标为可信接触时，滤波器会把滑移误认为机身运动；
- 地面并非 $z=0$ 时，固定足高观测会引入系统偏差；
- 姿态误差会把重力投影到水平加速度，形成显著速度漂移。

因此 `contactPhase` 不只是步态信息，也是估计器的观测开关。复杂地形上应将足高约束替换为局部地形高度，或引入视觉、里程计、GPS 等绝对/相对观测。

### 4.5 协方差的数值实现

理论更新 $\mathbf{P}=(\mathbf{I}-\mathbf{K}\mathbf{C})\mathbf{P}_m$ 在有限精度下可能破坏对称性或产生微小负特征值。更稳健的 Joseph 形式为：

$$
\mathbf{P}
=
(\mathbf{I}-\mathbf{K}\mathbf{C})\mathbf{P}_m
(\mathbf{I}-\mathbf{K}\mathbf{C})^T
+\mathbf{K}\mathbf{R}\mathbf{K}^T
$$

若保持源码原实现，至少应定期检查：

$$
\|\mathbf{P}-\mathbf{P}^T\|_F,\qquad
\lambda_{min}(\mathbf{P}),\qquad
\operatorname{cond}(\mathbf{S})
$$

求解创新协方差 $\mathbf{S}$ 时应使用 Cholesky/LDLT 分解或线性方程求解器，而不是显式计算 $\mathbf{S}^{-1}$。

---

## 5. Convex MPC — 质心模型预测控制

**源码**：`SolverMPC.cpp`，`ConvexMPCLocomotion.cpp`

---

### 5.1 通俗理解

四足跑步时，**决定机身运动的是四条腿推地的合力**，不必每步解 18 关节全部细节。MPC 的做法是：

> 在未来 $N$ 个时间步里，假设机器人是 **一个刚体盒子**，优化四条腿的 **地面反力** $\mathbf{f}_i$，让盒子跟踪期望速度/姿态，同时力不能太大、不能违反摩擦锥、摆动腿不能推地。

算出的力交给 WBC 执行。

### 5.2 算法原理

1. 用当前估计填充 13 维质心状态 $\mathbf{x}_0$  
2. `ct_ss_mats` 构建线性化 $\dot{\mathbf{x}}=\mathbf{A}_c\mathbf{x}+\mathbf{B}_c\mathbf{u}$  
3. `c2qp` 矩阵指数离散化，堆叠成 $\mathbf{X}=\mathbf{A}_{qp}\mathbf{x}_0+\mathbf{B}_{qp}\mathbf{U}$  
4. 组装 QP：跟踪 $\mathbf{X}_d$ + 力正则 + 摩擦/接触约束  
5. qpOASES / JCQP 求解，取第一步力作为输出

### 5.3 公式推导

#### 5.3.1 从牛顿-欧拉到质心方程

**平动**（世界系）：

$$
m \dot{\mathbf{v}} = \sum_{i=1}^{4} \mathbf{f}_i + m\mathbf{g}
$$

**转动**（世界系，$\mathbf{r}_i$ 为足端相对质心）：

$$
\mathbf{I}_w \dot{\boldsymbol{\omega}} = \sum_{i=1}^{4} \mathbf{r}_i \times \mathbf{f}_i
$$

（源码忽略 $\boldsymbol{\omega}\times\mathbf{I}\boldsymbol{\omega}$ 或隐含在小角度假设中；高阶项由 WBC 层补偿。）

#### 5.3.2 状态变量与重力 trick

取状态：

$$
\mathbf{x} = [\phi,\ \theta,\ \psi,\ p_x,p_y,p_z,\ \omega_x,\omega_y,\omega_z,\ v_x,v_y,v_z,\ g]^T
$$

其中 $g$ **恒为** $-9.81$。则：

$$
\dot{v}_z = g + \frac{1}{m}\sum f_{i,z}
$$

把常数重力放进 **状态第 13 维**，可以继续使用齐次线性形式 $\dot{\mathbf{x}}=\mathbf{A}_c\mathbf{x}+\mathbf{B}_c\mathbf{u}$，而不必额外维护仿射常数项。关键非零元素为：

$$
A_c(v_z,g)=1,\qquad \dot g=0
$$

初始化时写入 $x_0(12)=-9.81$。换言之，$\mathbf{A}_c$ **包含从重力状态到竖直加速度的映射**，只是重力状态自身的导数行为零。

#### 5.3.3 小角度 + yaw 解耦

RPY 变化率与 body 角速度关系（小角度）：

$$
\begin{bmatrix}\dot{\phi}\\\dot{\theta}\\\dot{\psi}\end{bmatrix} \approx R_{yaw}^T \boldsymbol{\omega}
$$

对应 $\mathbf{A}_c(0:2, 6:8) = R_{yaw}^T$。

位置：$\dot{\mathbf{p}}=\mathbf{v}$ → $\mathbf{A}_c(3:5, 9:11)=\mathbf{I}$。

#### 5.3.4 控制矩阵

每足 $\mathbf{f}_i$ 占 $\mathbf{u}$ 的 3 维块：

$$
\mathbf{B}_c(6:8,\ 3i:3i+2) = \mathbf{I}_w^{-1}[\mathbf{r}_i]_\times, \quad
\mathbf{B}_c(9:11,\ 3i:3i+2) = \frac{1}{m}\mathbf{I}_3
$$

因为 $[\mathbf{r}_i]_\times \mathbf{f}_i = \mathbf{r}_i \times \mathbf{f}_i$。

#### 5.3.5 离散化

零阶保持（ZOH）精确解：

$$
\begin{bmatrix}\mathbf{x}_{k+1}\\\mathbf{u}_k\end{bmatrix} = \exp\!\left(\begin{bmatrix}\mathbf{A}_c & \mathbf{B}_c \\ \mathbf{0} & \mathbf{0}\end{bmatrix}\Delta t\right) \begin{bmatrix}\mathbf{x}_k\\\mathbf{u}_k\end{bmatrix}
$$

提取 $\mathbf{A}_d, \mathbf{B}_d$，再堆叠 horizon（`c2qp` L88–121）。

对预测步数 $N$，堆叠矩阵的显式结构为：

$$
\mathbf{A}_{qp}=
\begin{bmatrix}
\mathbf{A}_d\\
\mathbf{A}_d^2\\
\vdots\\
\mathbf{A}_d^N
\end{bmatrix},\qquad
\mathbf{B}_{qp}=
\begin{bmatrix}
\mathbf{B}_d & 0 & \cdots & 0\\
\mathbf{A}_d\mathbf{B}_d & \mathbf{B}_d & \cdots & 0\\
\vdots & \vdots & \ddots & \vdots\\
\mathbf{A}_d^{N-1}\mathbf{B}_d & \mathbf{A}_d^{N-2}\mathbf{B}_d & \cdots & \mathbf{B}_d
\end{bmatrix}
$$

若每一步的接触几何或离散模型不同，则应使用时变乘积 $\mathbf{A}_{k}\cdots\mathbf{A}_{j}$，这也是 Sparse CMPC 更自然的表达方式。

#### 5.3.6 QP 化为标准形式

代价：

$$
J = (\mathbf{X}-\mathbf{X}_d)^T\mathbf{S}(\mathbf{X}-\mathbf{X}_d) + \alpha\|\mathbf{U}\|^2
$$

代入 $\mathbf{X}=\mathbf{A}_{qp}\mathbf{x}_0+\mathbf{B}_{qp}\mathbf{U}$，令 $\mathbf{e}=\mathbf{A}_{qp}\mathbf{x}_0-\mathbf{X}_d$：

$$
J = \mathbf{U}^T(\mathbf{B}_{qp}^T\mathbf{S}\mathbf{B}_{qp}+\alpha\mathbf{I})\mathbf{U} + 2\mathbf{e}^T\mathbf{S}\mathbf{B}_{qp}\mathbf{U} + \text{const}
$$

qpOASES 标准形式 $\min \frac{1}{2}\mathbf{U}^T\mathbf{H}\mathbf{U}+\mathbf{g}^T\mathbf{U}$，故：

$$
\mathbf{H} = 2(\mathbf{B}_{qp}^T\mathbf{S}\mathbf{B}_{qp}+\alpha\mathbf{I}), \quad
\mathbf{g} = 2\mathbf{B}_{qp}^T\mathbf{S}(\mathbf{A}_{qp}\mathbf{x}_0-\mathbf{X}_d)
$$

#### 5.3.7 摩擦金字塔

库仑摩擦锥 $\sqrt{f_x^2+f_y^2}\le \mu f_z$ 是凸二阶锥，但不是线性约束。为使用标准 QP 求解器，源码用 **4 个半平面 + 法向约束** 构成线性摩擦金字塔（square pyramid）：

$$
\begin{bmatrix}
\mu & 0 & 1 \\
-\mu & 0 & 1 \\
0 & \mu & 1 \\
0 & -\mu & 1 \\
0 & 0 & 1
\end{bmatrix}
\begin{bmatrix}f_x\\f_y\\f_z\end{bmatrix} \ge \mathbf{0}
$$

即 $|f_x|\le \mu f_z$，$|f_y|\le \mu f_z$，$f_z\ge 0$。再加 $f_z \le f_{max}\cdot\text{gait}$；摆动腿 gait=0 → $f_z\le 0$ 结合 $f_z\ge 0$ 得 $\mathbf{f}=\mathbf{0}$。

> 该方形截面是对圆锥的近似。按上述写法，允许的对角切向力可达到 $\sqrt{2}\mu f_z$，属于外近似；若需要保证严格落在圆锥内部，可缩放切向系数，或增加更多棱面形成更精细的内近似。

### 5.4 凸性成立的条件

Convex MPC 获得凸 QP 的前提是：

1. 在当前 yaw、足端力臂和惯性附近冻结/线性化动力学；
2. 把接触序列视为已知参数，不在 QP 内优化离散接触模式；
3. 使用正半定的状态权重和正的控制正则，使 $\mathbf{H}_{qp}\succeq0$；
4. 用线性不等式近似摩擦和法向力边界。

若同时优化落脚点、接触开关或完整旋转动力学，问题通常会变成非线性规划、混合整数规划或非凸优化。

### 5.5 递推时域与闭环执行

QP 虽然求得 $N$ 步力序列，但控制器只执行第一步：

$$
\mathbf{u}_{applied}=\mathbf{u}_{0|k}^*
$$

下一次 MPC 更新时重新读取状态估计、平移预测窗口并再次求解。这种 Receding Horizon 机制能够用闭环反馈修正模型误差。MPC 更新频率通常低于腿控/WBC 频率，因此两次求解之间需要保持或插值最新 GRF 指令。

---

## 6. Sparse CMPC

**源码**：`SparseCMPC.cpp`

---

### 6.1 通俗理解

与 Convex MPC **同一物理模型**，但：

- 状态 12 维（无 $g$ trick）  
- 每步 **接触足集合可变** → $\mathbf{B}$ 矩阵 **稀疏**  
- 每步 $\Delta t$ 可不同  

适合研究 **变步长、变接触序列** 的足步规划，主 FSM 热路径仍用 dense Convex MPC。

### 6.2 算法原理

对每个时间步 $k$ 单独 `buildCT()` → `c2d()`，把动力学等式作为 **稀疏线性约束** 写入 QP，用 OSQP/JCQP 求解。

### 6.3 公式推导

连续动力学（每接触足一块 $\mathbf{B}_i$）：

$$
\dot{\mathbf{x}} = \mathbf{A}_c \mathbf{x} + \sum_{i \in \text{contact}(k)} \mathbf{B}_i \mathbf{f}_{k,i}, \quad
\mathbf{A}_c = \begin{bmatrix} \mathbf{0} & \mathbf{0} & R_{yaw} & \mathbf{0} \\ \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{I} \\ \mathbf{0} & \mathbf{0} & \mathbf{0} & \mathbf{0} \end{bmatrix}
$$

$$
\mathbf{B}_i = \begin{bmatrix} \mathbf{0} \\ \mathbf{0} \\ \mathbf{I}_w^{-1}[\mathbf{r}_i]_\times \\ \frac{1}{m}\mathbf{I}_3 \end{bmatrix}
$$

离散化（与 Convex MPC 相同 ZOH，但 $\mathbf{B}$ 块按足稀疏存储）：

$$
\mathbf{x}_k = \mathbf{A}_d^{(k)} \mathbf{x}_{k-1} + \sum_{i \in \text{contact}(k)} \mathbf{B}_{d,i}^{(k)} \mathbf{f}_{k,i} + \mathbf{g}\Delta t_k
$$

`addDynamicsConstraints()` 把上式写成 $\mathbf{C}_{eq}\mathbf{z}=\mathbf{d}_{eq}$，$\mathbf{z}$ 堆叠所有 $\mathbf{x}_k$ 与 $\mathbf{f}_{k,i}$。

### 6.4 Dense 与 Sparse formulation 对比

| 对比项 | Dense Convex MPC | Sparse CMPC |
|--------|------------------|-------------|
| 决策变量 | 只保留 $\mathbf{U}$ | 同时保留 $\mathbf{X}$ 与有效接触力 |
| 动力学处理 | 消元后进入 Hessian | 作为稀疏等式约束 |
| 接触变化 | 通过约束和列处理 | 可直接改变每步力变量集合 |
| 时间步长 | 通常固定 | 可逐步变化 |
| 矩阵特点 | 规模较小、较稠密 | 规模较大、块稀疏 |
| 适合场景 | 固定短 horizon 的高频 locomotion | 长 horizon、变步长、复杂接触序列 |

两者不是“算法精度高低”的简单关系，而是对状态变量是否消元、矩阵结构和求解器能力的不同取舍。

---

## 7. 平衡控制器 QP

**源码**：`BalanceController.cpp`（Focchi et al., Autonomous Robots 2016）

---

### 7.1 通俗理解

站立时，四条腿推地产生 **合力/合力矩**，把机身 **托住** 并纠正倾斜。BalanceController **不算关节角**，只算 **四足各推多大力**（12 维 GRF），类似 MPC 的「单步、无预测」版本。

### 7.2 算法原理

1. PD 把位置/姿态误差 → 期望线加速度 $\ddot{\mathbf{x}}_{des}$ 和角加速度 $\dot{\boldsymbol{\omega}}_{des}$  
2. 组装 6D wrench 目标 $\mathbf{b}=[m(\ddot{\mathbf{x}}+\mathbf{g});\ \mathbf{I}\dot{\boldsymbol{\omega}}]$  
3. 建立 $\mathbf{A}_{ctrl}\mathbf{f}=\mathbf{b}$  
4. QP：最小化 $\|\mathbf{A}\mathbf{f}-\mathbf{b}\|^2$ + 力平滑 + 摩擦约束

### 7.3 公式推导

#### 7.3.1 期望 wrench

yaw 对齐误差（便于水平面解耦）：

$$
\ddot{\mathbf{x}}_{des} \mathrel{+}= \mathbf{K}_{p,com}(\mathbf{x}_{des}-\mathbf{x}) + \mathbf{K}_{d,com}(\dot{\mathbf{x}}_{des}-\dot{\mathbf{x}})
$$

姿态误差（矩阵对数，小角度 $\approx$ 轴角）：

$$
\boldsymbol{\theta}_{err} = \log\!\left(R_{yaw}^T R_{des} R^T R_{yaw}\right)
$$

$$
\dot{\boldsymbol{\omega}}_{des} = \mathbf{K}_{p,base}\boldsymbol{\theta}_{err} + \mathbf{K}_{d,base}(\boldsymbol{\omega}_{des}-\boldsymbol{\omega})
$$

目标 wrench：

$$
\mathbf{b} = \begin{bmatrix} m(\ddot{\mathbf{x}}_{des}+\mathbf{g}) \\ \mathbf{I}_{yaw}\dot{\boldsymbol{\omega}}_{des} \end{bmatrix}
$$

#### 7.3.2 力到 wrench

第 $i$ 足力 $\mathbf{f}_i$ 对质心的贡献：力 $\mathbf{f}_i$，力矩 $\mathbf{r}_i\times\mathbf{f}_i$。变换到 yaw 系：

$$
\begin{bmatrix} \mathbf{F}_{com} \\ \boldsymbol{\tau}_{base} \end{bmatrix} = \sum_i \begin{bmatrix} R_{yaw}^T \mathbf{f}_i \\ R_{yaw}^T (\mathbf{r}_i \times \mathbf{f}_i) \end{bmatrix} = \mathbf{A}_{ctrl}\mathbf{f}
$$

其中 $\mathbf{A}_{ctrl}(0:2, 3i:3i+2)=R_{yaw}^T$，$\mathbf{A}_{ctrl}(3:5, 3i:3i+2)=R_{yaw}^T[\mathbf{r}_i]_\times$。

#### 7.3.3 QP

$$
\min_{\mathbf{f}} (\mathbf{A}_{ctrl}\mathbf{f}-\mathbf{b})^T\mathbf{S}_{ctrl}(\mathbf{A}_{ctrl}\mathbf{f}-\mathbf{b}) + \alpha\|\mathbf{f}-\mathbf{f}_{prev}\|^2
$$

展开：

$$
J = \mathbf{f}^T\mathbf{A}^T\mathbf{S}\mathbf{A}\mathbf{f} - 2\mathbf{b}^T\mathbf{S}\mathbf{A}\mathbf{f} + \alpha\mathbf{f}^T\mathbf{f} - 2\alpha\mathbf{f}_{prev}^T\mathbf{f} + \text{const}
$$

故：

$$
\mathbf{H} = 2(\mathbf{A}^T\mathbf{S}\mathbf{A} + (\alpha+10^{-3})\mathbf{W}), \quad
\mathbf{g} = -2\mathbf{A}^T\mathbf{S}\mathbf{b} - 2\alpha\mathbf{f}_{prev}
$$

摩擦约束与 MPC 相同金字塔（§5.3.7）。

### 7.4 可行性与退化接触

当接触足数量不足、支撑多边形过小、摩擦系数过低或期望 wrench 过大时，目标 wrench 可能物理上不可实现。由于此处把 wrench 平衡放入软代价，QP 仍可能返回一个“最接近”的解，但跟踪误差会显著增大。

应重点监测：

- $\|\mathbf{A}_{ctrl}\mathbf{f}^*-\mathbf{b}\|$：剩余 wrench 误差；
- 每足 $f_z$ 是否持续贴住上下界；
- 摩擦约束 active set 是否长期激活；
- 求解器状态、迭代次数和计算时间；
- $\mathbf{H}_{qp}$ 的条件数及正则项大小。

发生退化时，安全策略通常是降低期望加速度、增大接触时间、缩小姿态目标，或切换到更保守的站立/恢复状态。

---

## 8. 全身控制 WBIC

**源码**：`WBIC.cpp`，`KinWBC.cpp`，`WBC_Ctrl.cpp`

---

### 8.1 通俗理解

MPC 只给 **质心该咋动 + 每条腿推多大力**。真正电机要转多少度、出多大扭矩，需要 **18 自由度全模型**：

- **KinWBC**：在关节空间里凑一组 $\mathbf{q}_{des}, \dot{\mathbf{q}}_{des}$，尽量满足质心/足端任务，且不破坏「脚不能滑」  
- **WBIC**：在此基础上解 **接触力修正 + 浮基加速度**，满足完整动力学，输出 $\boldsymbol{\tau}$

### 8.2 算法原理

**阶段 1 — 接触投影**（KinWBC / WBIC 共用）：  
支撑足 $\mathbf{J}_c\ddot{\mathbf{q}}=-\dot{\mathbf{J}}_c\dot{\mathbf{q}}$，先求满足接触的最小范数 $\ddot{\mathbf{q}}_{pre}$。

**阶段 2 — 任务 null-space 叠加**：按优先级（质心姿态 > 质心位置 > 摆动足位置）在 null-space 里叠加任务加速度。

**阶段 3 — WBIC QP**：在 $\ddot{\mathbf{q}}_{pre}$ 附近，微调浮基加速度 $\delta\ddot{\mathbf{q}}_{float}$ 和接触力偏差 $\delta\mathbf{F}_r$，满足 **浮基动力学等式** + **摩擦锥**，并尽量贴近 MPC 给的 $\mathbf{F}_{des}$。

**阶段 4 — 力矩**：RNEA 形式 $\boldsymbol{\tau} = \mathbf{S}(\mathbf{H}\ddot{\mathbf{q}}+\mathbf{C}\dot{\mathbf{q}}+\mathbf{G}-\mathbf{J}_c^T\mathbf{F}_r)$。

### 8.3 公式推导

#### 8.3.1 任务空间 PD

$$
\ddot{\mathbf{x}}_{des} = \mathbf{K}_p(\mathbf{x}_{des}-\mathbf{x}) + \mathbf{K}_d(\dot{\mathbf{x}}_{des}-\dot{\mathbf{x}}) + \ddot{\mathbf{x}}_{ff}
$$

任务 Jacobian $\mathbf{J}_t$ 满足 $\dot{\mathbf{x}}=\mathbf{J}_t\dot{\mathbf{q}}$，微分：

$$
\ddot{\mathbf{x}} = \mathbf{J}_t\ddot{\mathbf{q}} + \dot{\mathbf{J}}_t\dot{\mathbf{q}} \quad \Rightarrow \quad \mathbf{J}_t\ddot{\mathbf{q}} = \ddot{\mathbf{x}}_{des} - \dot{\mathbf{J}}_t\dot{\mathbf{q}}
$$

#### 8.3.2 Null-space 投影

设当前 null-space 投影矩阵 $\mathbf{N}$（初始 $\mathbf{I}$ 或接触投影后的 $\mathbf{N}_{pre}$）。任务在 null-space 中的 Jacobian：

$$
\mathbf{J}_{t\#} = \mathbf{J}_t \mathbf{N}
$$

**动力学一致伪逆**（加权 $\mathbf{H}^{-1}$，源码 `WBC::_WeightedInverse`）：

$$
\mathbf{J}_{t\#}^+ = \mathbf{H}^{-1}\mathbf{J}_{t\#}^T(\mathbf{J}_{t\#}\mathbf{H}^{-1}\mathbf{J}_{t\#}^T)^{-1}
$$

叠加：

$$
\ddot{\mathbf{q}}_{pre} \mathrel{+}= \mathbf{J}_{t\#}^+(\ddot{\mathbf{x}}_{des} - \dot{\mathbf{J}}_t\dot{\mathbf{q}} - \mathbf{J}_t\ddot{\mathbf{q}}_{pre}), \quad
\mathbf{N} \leftarrow \mathbf{N}(\mathbf{I}-\mathbf{J}_{t\#}^+\mathbf{J}_{t\#})
$$

#### 8.3.3 WBIC QP

优化变量 $\mathbf{z}=[\delta\ddot{\mathbf{q}}_{float}^T,\ \delta\mathbf{F}_r^T]^T$。

**代价**（尽量不改预解）：

$$
\min \ \|\delta\ddot{\mathbf{q}}_{float}\|_{\mathbf{W}_{float}}^2 + \|\delta\mathbf{F}_r\|_{\mathbf{W}_{rf}}^2
$$

**动力学等式**（只约束浮基 6 方程，$\mathbf{S}_v$ 选取浮基行）：

$$
\mathbf{H}\ddot{\mathbf{q}} + \mathbf{C}\dot{\mathbf{q}} + \mathbf{G} = \mathbf{J}_c^T\mathbf{F}_r
$$

令 $\ddot{\mathbf{q}}=\ddot{\mathbf{q}}_{pre}+\delta\ddot{\mathbf{q}}$，$\mathbf{F}_r=\mathbf{F}_{des}+\delta\mathbf{F}_r$，浮基块：

$$
\mathbf{H}_{float}\delta\ddot{\mathbf{q}}_{float} - \mathbf{J}_{c,float}^T\delta\mathbf{F}_r = -\mathbf{r}_{float}
$$

其中残差 $\mathbf{r}_{float} = \mathbf{H}_{float}\ddot{\mathbf{q}}_{pre}+\mathbf{C}_{float}\dot{\mathbf{q}}+\mathbf{G}_{float}-\mathbf{J}_{c,float}^T\mathbf{F}_{des}$（对应 `_SetEqualityConstraint`）。

**摩擦不等式**：$\mathbf{U}_f\mathbf{F}_r\le\mathbf{u}_{ieq}$，线性化在 $\mathbf{F}_{des}$ 附近。

**力矩**：

$$
\boldsymbol{\tau} = \mathbf{S}\left(\mathbf{H}\ddot{\mathbf{q}}+\mathbf{C}\dot{\mathbf{q}}+\mathbf{G}-\mathbf{J}_c^T\mathbf{F}_r\right)
$$

$\mathbf{S}$ 选取 12 个关节行。

### 8.4 接触一致性与任务优先级

理想刚性接触还应满足加速度约束：

$$
\mathbf{J}_c\ddot{\mathbf{q}}+\dot{\mathbf{J}}_c\dot{\mathbf{q}}=\mathbf{0}
$$

接触切换时，$\mathbf{J}_c$ 的行数会变化，null-space 也随之改变。若在触地瞬间直接加入刚性接触，期望速度不连续会导致冲击力或力矩尖峰。因此工程上需要：

1. 让摆动足落地速度接近零；
2. 对接触信任度、GRF 或任务权重进行平滑切换；
3. 限制 $\delta\mathbf{F}_r$ 和关节力矩变化率；
4. 检查任务是否与接触约束冲突。

严格优先级投影能保证低优先级任务不破坏高优先级任务，但伪逆截断、阻尼和数值误差会使这种保证变成近似。应记录每个任务的残差，而不只观察最终关节命令。

---

## 9. 摆动腿轨迹（Bézier）

**源码**：`FootSwingTrajectory.cpp`，`Interpolation.h`

---

### 9.1 通俗理解

摆动腿 **不推地**，但要 **抬脚、向前伸、轻轻落下**，避免绊倒或砸地。用平滑曲线插值起点/终点，中间加抬脚高度。

### 9.2 算法原理

归一化相位 $\phi\in[0,1]$。水平位置从起点直接 Bézier 插值到终点；竖直方向分成“起点到最高点”和“最高点到终点”两段，使最高点可以独立由 `height` 控制。

### 9.3 公式推导

三次 Bézier（端点一阶导为 0 → 起止速度为零）：

$$
B(\phi) = \phi^3 + 3\phi^2(1-\phi) = 3\phi^2 - 2\phi^3
$$

验证：$B(0)=0$，$B(1)=1$，$B'(0)=B'(1)=0$。

$$
B'(\phi) = 6\phi(1-\phi), \quad B''(\phi) = 6-12\phi
$$

水平轨迹：

$$
\mathbf{p}_{xy}(\phi) = \mathbf{p}_{0,xy} + B(\phi)(\mathbf{p}_{f,xy}-\mathbf{p}_{0,xy})
$$

令 $p_{peak,z}=p_{0,z}+h$，竖直轨迹为分段三次 Bézier：

$$
p_z(\phi)=
\begin{cases}
p_{0,z}+B(2\phi)(p_{peak,z}-p_{0,z}), & 0\le\phi<\frac12\\
p_{peak,z}+B(2\phi-1)(p_{f,z}-p_{peak,z}), & \frac12\le\phi\le1
\end{cases}
$$

对任意分量 $p(\phi)=p_a+B(s)(p_b-p_a)$，若局部相位 $s=a\phi+b$，则：

$$
\dot p=B'(s)(p_b-p_a)\,a\dot\phi
$$

$$
\ddot p=B''(s)(p_b-p_a)(a\dot\phi)^2+B'(s)(p_b-p_a)a\ddot\phi
$$

匀速相位时 $\dot\phi=1/T_{swing}$、$\ddot\phi=0$。竖直分段中 $a=2$，不能遗漏该系数及其平方，否则速度和加速度会分别相差 2 倍和 4 倍。

### 9.4 连续性与落脚冲击

三次 smoothstep Bézier 保证每段端点速度为零，但在 $\phi=0.5$ 的最高点处，左右两段加速度一般不连续。因此它是 $C^1$ 轨迹，而不一定是 $C^2$ 轨迹。若控制器对加速度前馈或 jerk 很敏感，可改用五次多项式：

$$
B_5(\phi)=10\phi^3-15\phi^4+6\phi^5
$$

其端点速度和加速度均为零。无论采用哪种曲线，实际落脚冲击还取决于地形高度误差、接触检测延迟和足端阻抗。

---

## 10. 步态相位

**源码**：`Gait.cpp`，`GaitScheduler.cpp`

---

### 10.1 通俗理解

Trot 是对角腿一起落地；Bound 是前后腿对。步态调度器告诉 MPC/WBC：**哪条腿现在该撑地、哪条该抬起**。

### 10.2 算法原理

`OffsetDurationGait` 把周期切成 $N_{seg}$ 个 MPC 离散步。每腿有 **相位偏移** `offset` 和 **支撑持续步数** `duration`。

### 10.3 公式

离散相位 $t \in \{0,\ldots,N_{seg}-1\}$：

$$
\text{contact}_i(t) = \begin{cases}
1 & ((t - offset_i) \bmod N_{seg}) < duration_i \\
0 & \text{otherwise}
\end{cases}
$$

这里把 `offset_i` 定义为第 $i$ 足支撑相的起始离散步。若某段代码使用“相位提前量”定义 offset，公式会表现为加号；判断标准应是生成出的 `mpcTable`，而不是变量名本身。

**Trot**：FR+RL 同相，FL+RR 同相，两相位差 $N_{seg}/2$，$duration_i \approx N_{seg}/2$。

`GaitScheduler` 在此基础上提供手柄切换、时间域 `phaseVariable`、触地/离地事件等高层逻辑。

---

## 11. 算法总览图

```mermaid
flowchart TB
  subgraph Est["状态估计 §4"]
    IMU[IMU 加速度] --> KF[线性 KF]
    LEG[腿 FK] --> KF
    KF --> SE[StateEstimate p,v,R]
  end

  subgraph MPC["Convex MPC §5"]
    SE --> CM[ct_ss_mats + c2qp]
    GAIT[步态表 §10] --> CM
    CM --> QP1[QP 求 GRF]
  end

  subgraph WBC["WBIC §8"]
    QP1 --> Fr[Fr_des]
    SW[摆腿轨迹 §9] --> Kin[KinWBC null-space]
    Kin --> WBIC[WBIC QP]
    Fr --> WBIC
    DYN[FloatingBaseModel §2] --> WBIC
    WBIC --> TAU[关节力矩 τ]
  end

  subgraph Leg["腿执行 §3"]
    TAU --> LC[LegController J^T f + PD]
    LC --> HW[Spine/TI Board]
  end

  subgraph Sim["仿真 §2"]
    HW --> ABA[runABA]
    ABA --> INT[integrate]
    INT --> IMP[ContactImpulse Λ]
  end
```

---

## 12. 公式—源码对照表

| 章节 | 算法 | 主要源文件 |
|------|------|-----------|
| §2.2 | RNEA | `FloatingBaseModel::inverseDynamics()` |
| §2.3 | CRBA | `FloatingBaseModel::massMatrix()` |
| §2.4 | ABA | `FloatingBaseModel::runABA()`、`updateArticulatedBodies()` |
| §2.6 | 接触 Λ | `FloatingBaseModel::applyTestForce()`、`ContactImpulse` |
| §2.7 | 执行器模型 | `ActuatorModel::getTorque()` |
| §3 | 腿 FK/Jacobian | `computeLegJacobianAndPosition()` |
| §4 | 线性 KF | `PositionVelocityEstimator.cpp` |
| §5 | Convex MPC QP | `ct_ss_mats()`、`c2qp()`、`solve_mpc()` |
| §6 | Sparse CMPC | `SparseCMPC.cpp`, `SparseCMPC_Math.cpp` |
| §7 | Balance QP | `BalanceController::solveQP()` |
| §8 | WBIC | `KinWBC::FindConfiguration()`、`WBIC::MakeTorque()` |
| §9 | Bézier 摆腿 | `FootSwingTrajectory::computeSwingTrajectoryBezier()` |
| §10 | 步态表 | `OffsetDurationGait::getMpcTable()` |

---

## 13. 算法复杂度与实时性

| 算法 | 主要计算量 | 实时性关注点 |
|------|------------|--------------|
| FK / Jacobian | 每腿常数规模 | 三角函数、坐标系一致性 |
| RNEA | $O(n)$ | 外力和重力符号 |
| CRBA | $O(n^2)$ | 质量矩阵对称性与条件数 |
| ABA | $O(n)$ | 铰接惯性求解与接触外力 |
| Linear KF | 由 28 维创新求解决定 | 不显式求逆、协方差正定性 |
| Dense MPC | 构建稠密 $12N$ 变量 QP | horizon、热启动、active set |
| Sparse CMPC | 大规模块稀疏 QP | 稀疏分解、缩放、预条件 |
| Balance QP | 12 变量、20 左右约束 | 退化接触与 force bounds |
| KinWBC / WBIC | 伪逆 + 小型 QP | SVD/LDLT、任务冲突、接触切换 |

大 O 复杂度不能替代实测。实时线程中应记录平均、P95、P99 和最大耗时，并确认最坏情况不超过控制周期。QP 求解器在约束切换或问题病态时，最坏耗时往往比稳态耗时更有意义。

---

## 14. 参数调优顺序

建议按“模型与估计 → 单腿 → 站立 → 行走”的顺序调试，避免多个闭环同时掩盖问题。

### 14.1 模型与状态估计

1. 检查质量、惯性、腿长、髋偏置、关节零位和电机方向；
2. 静止时检查姿态、重力方向、角速度和加速度零偏；
3. 手动移动单腿，验证 FK 方向和 Jacobian 数值差分；
4. 抬起机器人时降低足端 trust，确认估计器不会继续假设四足固定；
5. 记录创新 $\mathbf{y}-\mathbf{C}\hat{\mathbf{x}}$，再调整 $\mathbf{Q}$ 与 $\mathbf{R}$。

### 14.2 足端与关节控制

先使用小增益和严格力矩限制。确认关节 PD 稳定后，再增加笛卡尔足端阻抗。若出现高频振荡，应检查控制延迟、速度滤波、Jacobian 奇异性和实际电机带宽，而不是只降低单个 $K_p$。

### 14.3 Balance QP

先只跟踪高度和 roll/pitch，关闭激进的水平位置与 yaw 指令。确认静态时：

$$
\sum_i f_{i,z}\approx mg,\qquad
\sum_i \mathbf{r}_i\times\mathbf{f}_i\approx\mathbf{0}
$$

然后逐步增加 COM 和姿态权重。若力长期贴边，应优先检查期望 wrench 是否可实现，而不是继续提高跟踪权重。

### 14.4 MPC 与 WBC

- 先使用较短 horizon、保守速度和较长支撑时间；
- 增大状态权重会强化跟踪，但可能产生更激进的 GRF；
- 增大 $\alpha$ 会平滑并减小力，但可能降低跟踪性能；
- $\mu$ 应略低于预期真实摩擦系数，保留模型裕度；
- WBC 的接触力权重过大时会牺牲任务跟踪，过小时会偏离 MPC 力规划；
- 浮基加速度权重过大时，QP 难以修正 KinWBC 预解的不一致。

---

## 15. 数学与实现验证

### 15.1 Jacobian 数值差分

对第 $j$ 个关节施加微小扰动 $\varepsilon$：

$$
\mathbf{J}_{:,j}^{FD}
=
\frac{\mathbf{p}(\mathbf{q}+\varepsilon\mathbf{e}_j)-\mathbf{p}(\mathbf{q}-\varepsilon\mathbf{e}_j)}{2\varepsilon}
$$

检查 $\|\mathbf{J}^{FD}-\mathbf{J}\|$。应覆盖左右腿、随机姿态和接近工作空间边界的姿态。

### 15.2 动力学一致性

随机生成合法状态和加速度，依次执行逆动力学与正向动力学：

$$
\boldsymbol{\tau}=\operatorname{RNEA}(q,\dot q,\ddot q),\qquad
\hat{\ddot q}=\operatorname{ABA}(q,\dot q,\boldsymbol{\tau})
$$

验证 $\|\hat{\ddot q}-\ddot q\|$ 足够小。同时检查：

$$
\|\mathbf{H}-\mathbf{H}^T\|_F\approx0,\qquad
\lambda_{min}(\mathbf{H})>0
$$

### 15.3 MPC 与 QP KKT 条件

对最优解 $\mathbf{z}^*$ 检查原始可行性、对偶可行性、互补条件和 stationarity：

$$
\mathbf{H}_{qp}\mathbf{z}^*+\mathbf{g}_{qp}
+\mathbf{A}_{eq}^T\boldsymbol{\lambda}
+\mathbf{A}_{ineq}^T\boldsymbol{\nu}
\approx\mathbf{0}
$$

仅看到求解器返回“成功”不代表物理结果合理，还应验证力方向、摩擦裕度、总支撑力和预测状态。

### 15.4 能量与功率检查

关节机械功率为：

$$
P_j=\tau_j\dot q_j
$$

记录峰值/持续功率、回生功率和母线电压限制，可以发现执行器模型、力矩符号或速度单位错误。仿真中无外力、无驱动、无阻尼时，总机械能应近似守恒；有阻尼和碰撞时，能量变化应符合模型设定。

---

## 16. 常见故障诊断

| 现象 | 优先检查 | 常见原因 |
|------|----------|----------|
| 机器人静止时速度持续漂移 | 姿态、IMU bias、足端 trust | 重力投影错误、接触误判 |
| 一启用足端力就向反方向运动 | $R$、$J^T f$、GRF 符号 | 坐标系或作用力/反作用力约定错误 |
| MPC 有解但机身跟踪差 | WBC 任务残差、力矩饱和 | 执行层无法实现期望 GRF |
| QP 偶发 infeasible | 接触表、$f_{min}/f_{max}$、$\mu$ | 接触切换瞬间约束冲突 |
| 落脚时力矩尖峰 | 足端落地速度、地形高度 | 轨迹终点不准、接触加入过快 |
| 腿伸直附近抖动 | $\sigma_{min}(J)$、伪逆阻尼 | Jacobian 接近奇异 |
| 仿真能跳得过高而真机不行 | 电压、反电势、热限制 | 执行器模型过于理想 |
| 左右腿表现不对称 | side sign、髋偏置、关节零位 | 镜像符号或标定错误 |

---

## 17. 模型边界与扩展方向

本章算法基于刚体、点接触或刚性接触、已知接触序列和相对平坦地形等假设。以下场景需要扩展模型：

- **软地面与足底面接触**：加入接触顺应性、中心压力（CoP）和接触力矩；
- **强烈旋转与空翻**：使用完整 SO(3) 动力学，避免 RPY 小角度线性化；
- **未知复杂地形**：融合视觉/激光地形估计，并在线调整足高和接触法向；
- **明显足端打滑**：联合估计接触状态、摩擦和滑移速度；
- **高速动态动作**：考虑角动量、执行器带宽、延迟、温升和电池压降；
- **接触序列优化**：采用足步规划、混合整数优化、采样规划或非线性 MPC。

---

## 18. 推荐阅读顺序与参考资料

1. 本章（算法原理 + 推导）  
2. [01 动力学](./01-dynamics-and-kinematics.md) — API  
3. [03 状态估计](./03-state-estimation.md) — KF 调参  
4. [04 Convex MPC](./04-convex-mpc.md) — 集成与参数  
5. [06 WBC](./06-whole-body-control.md) — 分层控制  
6. [07 BalanceController](./07-balance-controller.md) — 单步 GRF QP
7. [14 空间向量代数](./14-spatial-vector-algebra.md) — Featherstone 记号与 API

经典参考：

- Roy Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008；
- Marco Focchi et al., “Optimal Control of Quadruped Robots,” *Autonomous Robots*, 2017；
- Jared Di Carlo et al., “Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control,” IROS 2018；
- Oussama Khatib, “A Unified Approach for Motion and Force Control of Robot Manipulators,” IEEE JRA, 1987；
- Simo Särkkä, *Bayesian Filtering and Smoothing*, Cambridge University Press, 2013。

---

上一章：[12-user-parameters-and-example-controllers.md](./12-user-parameters-and-example-controllers.md)
