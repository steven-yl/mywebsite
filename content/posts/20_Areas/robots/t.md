# 浮动基动力学方程详解

标准形式：

$$
A(q)\,\ddot q + C(q,\dot q) + g(q) = S^\top \tau + J_c^\top F_r
$$

左边是“惯性要的力”，右边是“谁在提供力”。

对 MIT 四足（本仓库）通常：

$$
n = 18 = 6_{\text{浮动基}} + 12_{\text{关节}},\quad
n_a = 12,\quad
n_c=\dim F_r
$$

（接触维随足端约束类型变，例如每足 3 维力则四足站立 $n_c=12$。）

---

## 左侧各项

### 1. 广义坐标与加速度

$$
q =
\begin{bmatrix}
q_b \\ q_j
\end{bmatrix}
\in\mathbb{R}^{n},
\quad
q_b\in\mathbb{R}^{6},\quad
q_j\in\mathbb{R}^{n_a}
$$

- $q_b$：浮动基（姿态角速度相关 3 + 线速度相关 3；具体参数化依实现）
- $q_j$：驱动关节角
- $\dot q,\ddot q\in\mathbb{R}^{n}$：广义速度、加速度

代码里对应 `_full_config`、模型状态的 `q/qd`，WBIC 里的 `qddot`。

---

### 2. $A(q)\,\ddot q$ —— 惯性项

$$
A(q)\in\mathbb{R}^{n\times n},\quad
A=A^\top\succ 0
$$

分块常写成：

$$
A(q)=
\begin{bmatrix}
A_{bb} & A_{bj} \\
A_{jb} & A_{jj}
\end{bmatrix}
\begin{matrix}
\leftarrow 6\\
\leftarrow n_a
\end{matrix}
$$

$$
A\ddot q =
\begin{bmatrix}
A_{bb}\ddot q_b + A_{bj}\ddot q_j \\
A_{jb}\ddot q_b + A_{jj}\ddot q_j
\end{bmatrix}
$$

物理含义：要把系统加速到 $\ddot q$，需要的广义力。

代码：`_A = _model.getMassMatrix()` → `WB::A_`。

---

### 3. $C(q,\dot q)$ —— 科氏 / 离心（偏置）项

文献里两种写法等价：

- 矩阵形式：$C(q,\dot q)\,\dot q$
- **向量形式**（本代码）：直接给向量 $c(q,\dot q)\in\mathbb{R}^{n}$

本仓库用的是向量：

$$
C(q,\dot q)\;\equiv\; c(q,\dot q) = \texttt{coriolis}
$$

含：科氏力、离心力，以及速度相关耦合，**不含重力**。

代码：`_coriolis = _model.getCoriolisForce()` → `WB::cori_`。

---

### 4. $g(q)$ —— 重力项

$$
g(q)\in\mathbb{R}^{n}
$$

由重力在广义坐标下的投影得到。

代码：`_grav = _model.getGravityForce()` → `WB::grav_`。

注意符号约定：方程左边是 $+g$，模型里算的 `_G` 已按该约定放入左边。

---

### 左侧合起来

$$
\underbrace{A\ddot q}_{\text{加速要的力}}
+ \underbrace{c}_{\text{速度耦合}}
+ \underbrace{g}_{\text{重力}}
= \tau_{\text{gen}}
\quad\in\mathbb{R}^{n}
$$

这就是“整机在广义坐标下需要的净广义力”。

---

## 右侧各项

### 5. $S^\top\tau$ —— 关节电机力矩

$$
\tau\in\mathbb{R}^{n_a},\quad
S\in\mathbb{R}^{n_a\times n}
$$

选择矩阵（本代码 `Sa_`）：

$$
S = \big[\,0_{n_a\times 6}\;\big|\; I_{n_a}\,\big]
$$

于是

$$
S^\top\tau =
\begin{bmatrix}
0_{6} \\ \tau
\end{bmatrix}
\in\mathbb{R}^{n}
$$

含义：**电机只能给关节施力，浮动基没有直接驱动。**

因此前 6 行必须由接触力（及惯性耦合）平衡——这正是 WBIC 等式约束的根源。

---

### 6. $J_c^\top F_r$ —— 接触力映射到广义力

接触点速度与广义速度：

$$
v_c = J_c\,\dot q,\quad
J_c\in\mathbb{R}^{n_c\times n}
$$

虚功原理：接触力 $F_r$ 做的功等于广义力做的功

$$
F_r^\top v_c = F_r^\top J_c\dot q = (J_c^\top F_r)^\top \dot q
$$

故广义力贡献为 $J_c^\top F_r\in\mathbb{R}^{n}$。

$$
F_r\in\mathbb{R}^{n_c}
\quad\text{（法向+切向等，视接触模型）}
$$

代码：`_Jc`，`_Fr` / `_Fr_des`；反动力学里

```cpp
tot_tau = A * qddot + cori + grav - Jc.transpose() * Fr;
```

注意这里移项：左边已知运动，求 $\tau_{\text{full}}=A\ddot q+c+g-J_c^\top F_r$，再取关节部分当 `cmd`。  
（因为原方程是 $A\ddot q+c+g = S^\top\tau + J_c^\top F_r$。）

---

## 按浮动基 / 关节拆开写

把方程分成两块：

$$
\begin{bmatrix}
A_{bb} & A_{bj}\\
A_{jb} & A_{jj}
\end{bmatrix}
\begin{bmatrix}
\ddot q_b\\ \ddot q_j
\end{bmatrix}
+
\begin{bmatrix}
c_b\\ c_j
\end{bmatrix}
+
\begin{bmatrix}
g_b\\ g_j
\end{bmatrix}
=
\begin{bmatrix}
0\\ \tau
\end{bmatrix}
+
\begin{bmatrix}
J_{c,b}^\top \\ J_{c,j}^\top
\end{bmatrix}
F_r
$$

### 浮动基行（无驱动，WBIC 等式约束）

$$
A_{bb}\ddot q_b + A_{bj}\ddot q_j + c_b + g_b = J_{c,b}^\top F_r
$$

即

$$
S_v\big(A\ddot q + c + g - J_c^\top F_r\big) = 0
$$

代码里 `Sv_` 取前 6 行。

### 关节行（用来出力矩命令）

$$
\tau =
A_{jb}\ddot q_b + A_{jj}\ddot q_j + c_j + g_j - J_{c,j}^\top F_r
$$

即 `tot_tau.tail(num_act_joint_)`。

---

## 和 WBIC 变量的一一对应

| 公式符号 | 维度 | 代码 |
|---------|------|------|
| $A(q)$ | $n\times n$ | `WB::A_` |
| $A^{-1}$ | $n\times n$ | `WB::Ainv_` |
| $c(q,\dot q)$ | $n$ | `WB::cori_` |
| $g(q)$ | $n$ | `WB::grav_` |
| $\ddot q$ | $n$ | `qddot_pre` / `_data->_qddot` |
| $J_c$ | $n_c\times n$ | `_Jc` |
| $F_r$ | $n_c$ | `_data->_Fr` |
| $F_r^{\mathrm{des}}$ | $n_c$ | `_Fr_des` |
| $\tau$ | $n_a$ | `cmd` |
| $S_v$ | $6\times n$ | `WB::Sv_` |
| $S$（关节） | $n_a\times n$ | `WB::Sa_` |

---

## 一句话直觉

- **左：** 按现在的姿势/速度，要把机体加速成 $\ddot q$，整机需要多少广义力  
- **右：** 这些力只能来自 **关节电机** 和 **地面给脚的力**  
- 浮动基没电机 → 地面力必须把机身那 6 行“扛住”；扛不住就靠 QP 改 $\ddot q_b$ 和 $F_r$

---

# WBC / WBIC 核心公式清单

## 1. 动力学（状态侧）

$$
A(q)\ddot q + c(q,\dot q) + g(q) = S^\top\tau + J_c^\top F_r
$$

分块（浮动基 / 关节）：

$$
\begin{aligned}
A_{b*}\ddot q + c_b + g_b &= J_{c,b}^\top F_r \\
\tau &= A_{j*}\ddot q + c_j + g_j - J_{c,j}^\top F_r
\end{aligned}
$$

浮动基无驱动约束：

$$
S_v\big(A\ddot q + c + g - J_c^\top F_r\big) = 0
$$

---

## 2. 接触运动学

速度 / 加速度层：

$$
J_c\dot q = 0,\quad
J_c\ddot q + \dot J_c\dot q = 0
$$

加权伪逆与零空间：

$$
\bar J_c = A^{-1}J_c^\top\big(J_c A^{-1}J_c^\top\big)^+
$$

$$
\ddot q_{\mathrm{pre}} = \bar J_c(-\dot J_c\dot q),\quad
N = I - \bar J_c J_c
$$

摩擦锥（不等式）：

$$
U_f F_r \ge u_{\mathrm{ieq}}
$$

---

## 3. 任务模型

任务加速度跟踪：

$$
J_i\ddot q + \dot J_i\dot q = \ddot x_i^{\mathrm{cmd}}
$$

常见 PD 命令（示意）：

$$
\ddot x^{\mathrm{cmd}} = \ddot x_{\mathrm{des}} + K_d(\dot x_{\mathrm{des}}-\dot x) + K_p(x_{\mathrm{des}}-x)
$$

---

## 4. KinWBC（运动学优先级）

接触投影：

$$
N_c = I - J_c^+ J_c
$$

第 1 个任务：

$$
\Delta q = (J_1 N_c)^+\, e_1,\quad
\dot q = (J_1 N_c)^+\, \dot x_1^{\mathrm{des}}
$$

后续任务：

$$
\begin{aligned}
\Delta q &\leftarrow \Delta q_{\mathrm{prev}} + (J_i N)^+\big(e_i - J_i\Delta q_{\mathrm{prev}}\big)\\
\dot q &\leftarrow \dot q_{\mathrm{prev}} + (J_i N)^+\big(\dot x_i^{\mathrm{des}} - J_i\dot q_{\mathrm{prev}}\big)\\
N &\leftarrow N\big(I-(J_i N)^+(J_i N)\big)
\end{aligned}
$$

输出关节命令：

$$
q_{\mathrm{des},j} = q_j + \Delta q_j,\quad
\dot q_{\mathrm{des},j} = \dot q_j
$$

---

## 5. 伪逆（截断 SVD）

$$
A = U\Sigma V^\top,\quad
A^+ = V\Sigma^+ U^\top
$$

$$
\Sigma^+_{ii}=
\begin{cases}
1/\sigma_i & \sigma_i>\varepsilon\\
0 & \sigma_i\le\varepsilon
\end{cases}
$$

加权伪逆（WBIC 用）：

$$
\bar J = A^{-1}J^\top\big(J A^{-1}J^\top\big)^+
$$

---

## 6. WBIC 任务层（加速度优先级）

$$
J_{\mathrm{pre}} = J_i N,\quad
\bar J = \overline{J_{\mathrm{pre}}}
$$

$$
\ddot q \mathrel{+}= \bar J\big(\ddot x_i^{\mathrm{cmd}} - \dot J_i\dot q - J_i\ddot q\big)
$$

$$
N \leftarrow N\big(I-\bar J\, J_{\mathrm{pre}}\big)
$$

---

## 7. WBIC 的 QP

决策变量：

$$
z=
\begin{bmatrix}
\delta\ddot q_b\\ \delta F_r
\end{bmatrix},
\quad
\ddot q_b=\ddot q_{b,\mathrm{pre}}+\delta\ddot q_b,
\quad
F_r=F_r^{\mathrm{des}}+\delta F_r
$$

问题：

$$
\begin{aligned}
\min_z\quad
&\|\delta\ddot q_b\|_{W_b}^2 + \|\delta F_r\|_{W_f}^2
\\
\text{s.t.}\quad
&S_v\big(A\ddot q + c + g - J_c^\top F_r\big)=0
\\
&U_f F_r \ge u_{\mathrm{ieq}}
\end{aligned}
$$

标准型（与 QuadProg 一致）：

$$
\min_z\;\tfrac12 z^\top G z + g_0^\top z
\quad
\text{s.t.}\;
CE^\top z+ce0=0,\;
CI^\top z+ci0\ge 0
$$

---

## 8. 出力矩（控制量）

$$
\tau_{\mathrm{full}} = A\ddot q + c + g - J_c^\top F_r
$$

$$
\tau_{ff} = \tau_{\mathrm{full}}\big|_{\text{关节}}
$$

下层关节环（典型）：

$$
\tau_{\mathrm{cmd}} = \tau_{ff} + K_p(q_{\mathrm{des}}-q) + K_d(\dot q_{\mathrm{des}}-\dot q)
$$

---

## 9. 量的角色对照

| 符号 | 角色 |
|------|------|
| $q,\dot q$ | 状态 |
| $x_{\mathrm{des}},\dot x_{\mathrm{des}},\ddot x_{\mathrm{des}},F_r^{\mathrm{des}}$ | 目标 |
| $\Delta q,\dot q_{\mathrm{des}},\ddot q,F_r,z$ | 中间量 |
| $\tau_{ff},q_{\mathrm{des}},\dot q_{\mathrm{des}}$ / $\tau_{\mathrm{cmd}}$ | 控制量 |


## 摩擦力

接触力：

$$
F_r = \begin{bmatrix} F_x \\ F_y \\ F_z \end{bmatrix}
$$

不等式形式（与代码 `Uf · Fr ≥ ieq_vec` 一致）：

$$
U_f F_r \ge b,\quad
\mu = 0.4,\quad
F_z^{\max} = 1500
$$

$$
U_f =
\begin{bmatrix}
0 & 0 & 1 \\
1 & 0 & \mu \\
-1 & 0 & \mu \\
0 & 1 & \mu \\
0 & -1 & \mu \\
0 & 0 & -1
\end{bmatrix},
\quad
b =
\begin{bmatrix}
0 \\ 0 \\ 0 \\ 0 \\ 0 \\ -F_z^{\max}
\end{bmatrix}
$$

展开即：

$$
\begin{aligned}
F_z &\ge 0 \\
|F_x| &\le \mu F_z \\
|F_y| &\le \mu F_z \\
F_z &\le F_z^{\max}
\end{aligned}
$$

雅可比（直接取自模型）：

$$
J_c = {}_cJ_{\text{contact\_pt}},\quad
\dot J_c\,\dot q = {}_c(\dot J\dot q)_{\text{contact\_pt}}
$$