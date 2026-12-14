---
title: "数学基础、概率路径与损失"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "docs-flow_matching 数学基础、概率路径与损失。"
summary: "docs-flow_matching 数学基础、概率路径与损失。"
tags: [flow matching, tutorial]
categories: [docs flow_matching]
series: [flow-matching-docs]
weight: 2
series_weight: 2
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 数学基础、概率路径与损失

> [返回文档索引](README.md)

## 本章索引

1. 连续归一化流与连续性方程
2. Flow Matching 与条件 Flow Matching
3. `ProbPath` 数据契约
4. 仿射概率路径及完整参数化转换
5. 全部调度器
6. 训练后调度变换
7. 离散混合概率路径
8. 后验到概率速度
9. 广义 KL 损失
10. 可运行示例与数值注意事项

## 1. 连续归一化流

令时间相关向量场为 `u_t: R^d -> R^d`，粒子满足 ODE

$$
\dot X_t=u_t(X_t),\qquad X_0\sim p_0.
$$

若 ODE 的流映射存在且可逆，`X_t` 的密度 `p_t` 满足连续性方程

$$
\partial_t p_t(x)+\nabla\cdot(p_t(x)u_t(x))=0.
$$

展开散度并沿粒子轨迹求导：

$$
\begin{aligned}
\partial_t p_t+u_t^\top\nabla p_t+p_t\nabla\cdot u_t&=0,\\
\frac{d}{dt}p_t(X_t)&=-p_t(X_t)\nabla\cdot u_t(X_t),\\
\frac{d}{dt}\log p_t(X_t)&=-\nabla\cdot u_t(X_t).
\end{aligned}
$$

这就是连续归一化流（CNF）的基础。传统最大似然训练需要在每次更新中同时解 ODE 和计算散度；Flow Matching 改为直接监督向量场，避免训练内层 ODE。

## 2. Flow Matching 与条件化

若已知一条边缘概率路径 `p_t` 及其生成速度 `u_t`，最直接的回归目标是

$$
\mathcal L_{FM}(\theta)=\mathbb E_{t\sim U[0,1],X_t\sim p_t}
\|v_\theta(X_t,t)-u_t(X_t)\|^2.
$$

难点在于边缘速度通常不可直接计算。条件 Flow Matching 引入条件变量 `Z`，本项目通常令 `Z=(X_0,X_1)`，构造易采样的条件路径 `p_t(x|Z)` 和条件速度 `u_t(x|Z)`：

$$
\mathcal L_{CFM}(\theta)=
\mathbb E_{t,Z,X_t\sim p_t(\cdot|Z)}
\|v_\theta(X_t,t)-u_t(X_t|Z)\|^2.
$$

条件目标为何能训练边缘速度？对固定 `(x,t)`，平方损失最优解是条件均值：

$$
v^*(x,t)=\mathbb E[u_t(X_t|Z)\mid X_t=x].
$$

而条件路径混合得到

$$
p_t(x)=\int p_t(x|z)q(z)dz.
$$

把每条条件路径的连续性方程乘以 `q(z)` 后积分，可得边缘速度

$$
u_t(x)=\frac{\int p_t(x|z)u_t(x|z)q(z)dz}{p_t(x)}
=\mathbb E[u_t(X_t|Z)\mid X_t=x].
$$

因此 CFM 与不可直接计算的 FM 具有相同的回归最优解，差别只是一项与模型无关的条件方差常数。

耦合 `q(x_0,x_1)` 决定路径几何。独立耦合最简单；最优传输或 minibatch OT 耦合通常让路径更直、降低采样 NFE，但引入配对计算和近似误差。本仓库核心 API 接收已经配好的 `x_0,x_1`，不实现 OT 配对器。

## 3. `ProbPath` 契约

`ProbPath.sample(x_0,x_1,t)` 是所有路径的统一入口：

- `x_0`：源样本，形状 `[B,...]`。
- `x_1`：目标样本，形状 `[B,...]`。
- `t`：每个 batch 元素的时间，严格要求形状 `[B]`。
- 连续路径返回 `PathSample(x_1,x_0,t,x_t,dx_t)`。
- 离散路径返回 `DiscretePathSample(x_1,x_0,t,x_t)`，没有普通导数 `dx_t`，因为离散轨迹以跳跃率描述。

`assert_sample_shape` 只验证时间维和 batch 维。设计上它是轻量契约，不是完整输入验证层。

## 4. 仿射概率路径

`AffineProbPath` 定义

$$
X_t=\sigma_t X_0+\alpha_t X_1,
\qquad
\dot X_t=\dot\sigma_tX_0+\dot\alpha_tX_1.
$$

`sample` 从 scheduler 取得四个标量序列并扩展到 `x_1` 形状。路径本身可以是确定性的；当 `X_0` 是随机噪声时，条件于 `X_1` 的 `X_t` 仍是随机变量。

### 4.1 三种预测参数化

记 `epsilon = X_0`、目标为 `X_1`、速度为 `V_t=dot X_t`：

$$
\begin{bmatrix}X_t\\V_t\end{bmatrix}
=
\begin{bmatrix}
\sigma_t&\alpha_t\\
\dot\sigma_t&\dot\alpha_t
\end{bmatrix}
\begin{bmatrix}\epsilon\\X_1\end{bmatrix}.
$$

定义行列式

$$
D_t=\sigma_t\dot\alpha_t-\alpha_t\dot\sigma_t.
$$

只要相关分母非零，就可以在 `epsilon`、`X_1` 和 `V_t` 间转换。项目实现了六个有向转换，没有遗漏：

| 方法 | 公式 | 必须非零 |
|---|---|---|
| `target_to_velocity` | `V=(dot sigma/sigma)X_t + (dot alpha sigma-dot sigma alpha)/sigma X_1` | `sigma` |
| `epsilon_to_velocity` | `V=(dot alpha/alpha)X_t + (dot sigma alpha-dot alpha sigma)/alpha epsilon` | `alpha` |
| `velocity_to_target` | `X_1=(-dot sigma/D)X_t+(sigma/D)V` | `D` |
| `epsilon_to_target` | `X_1=(X_t-sigma epsilon)/alpha` | `alpha` |
| `velocity_to_epsilon` | `epsilon=(-dot alpha/(alpha dot sigma-sigma dot alpha))X_t + alpha/(alpha dot sigma-sigma dot alpha)V` | `D` |
| `target_to_epsilon` | `epsilon=(X_t-alpha X_1)/sigma` | `sigma` |

以 `target_to_velocity` 为例，从 `X_0=(X_t-alpha X_1)/sigma` 代入速度：

$$
V_t=\dot\sigma_t\frac{X_t-\alpha_tX_1}{\sigma_t}+\dot\alpha_tX_1,
$$

整理即得到代码中的 `a_t*x_t+b_t*x_1`。其他五式都由同一二元线性系统消元得到。

这些参数化对应不同训练目标：速度预测与 ODE 直接一致；`x_1` 预测在高噪声处直观；`epsilon` 预测与扩散模型接口兼容。它们在理论可逆区间内表达能力等价，但损失加权和端点条件数不同，所以实际优化行为并不等价。

### 4.2 `CondOTProbPath`

该类固定使用

$$
\alpha_t=t,\quad\sigma_t=1-t,
$$

所以

$$
X_t=(1-t)X_0+tX_1,\qquad \dot X_t=X_1-X_0.
$$

条件轨迹是直线且条件速度恒定。这不等于边缘速度处处恒定，因为模型学习的是给定 `X_t` 后对不同配对速度的条件平均。

## 5. 调度器完整说明

`SchedulerOutput` 保存 `alpha_t,sigma_t,d_alpha_t,d_sigma_t`。`Scheduler` 还要求 `snr_inverse`，其中

$$
\rho(t)=\frac{\alpha_t}{\sigma_t}.
$$

`ConvexScheduler` 是满足 `sigma=1-alpha` 的子类，令 `kappa=alpha`。此时

$$
\rho=\frac{\kappa}{1-\kappa},\qquad
\kappa=\frac{\rho}{1+\rho},
$$

因此基类 `snr_inverse` 先把 SNR 转成 `kappa`，再调用子类 `kappa_inverse`。

### 5.1 `CondOTScheduler`

$$
\alpha=t,\ \sigma=1-t,\ \dot\alpha=1,\ \dot\sigma=-1,
\qquad \kappa^{-1}(k)=k.
$$

### 5.2 `PolynomialConvexScheduler(n)`

$$
\alpha=t^n,\ \sigma=1-t^n,
\quad\dot\alpha=nt^{n-1},\quad\dot\sigma=-nt^{n-1},
\quad\kappa^{-1}(k)=k^{1/n}.
$$

`n>1` 把更多状态变化推到后期，`0<n<1` 推到前期，但后者在 `t=0` 处导数发散。构造器只检查 `n` 为正数，不禁止该奇异区间。

### 5.3 `VPScheduler(beta_min,beta_max)`

代码用剩余时间 `s=1-t` 定义积分噪声

$$
T(t)=\frac12(1-t)^2(\beta_{max}-\beta_{min})+(1-t)\beta_{min}.
$$

于是

$$
\alpha=e^{-T/2},\qquad \sigma=\sqrt{1-e^{-T}},
$$

并满足 `alpha^2+sigma^2=1`。导数由链式法则得到，代码中的

$$
\dot T=-(1-t)(\beta_{max}-\beta_{min})-\beta_{min}.
$$

注意该日程按本项目的 `t=0` 源、`t=1` 数据方向书写，和许多扩散论文从数据到噪声的时间方向相反。`snr_inverse` 先由

$$
\rho^2=\frac{e^{-T}}{1-e^{-T}}
$$

解出 `T=-log(rho^2/(rho^2+1))`，再解关于 `1-t` 的二次方程。

### 5.4 `LinearVPScheduler`

$$
\alpha=t,\quad\sigma=\sqrt{1-t^2},
\quad\dot\alpha=1,\quad\dot\sigma=-\frac{t}{\sqrt{1-t^2}}.
$$

反函数由 `rho=t/sqrt(1-t^2)` 得

$$
t=\sqrt{\frac{\rho^2}{1+\rho^2}}.
$$

`t=1` 的 `dot sigma` 发散。

### 5.5 `CosineScheduler`

$$
\alpha=\sin\frac{\pi t}{2},\quad
\sigma=\cos\frac{\pi t}{2},
$$

$$
\dot\alpha=\frac\pi2\cos\frac{\pi t}{2},\quad
\dot\sigma=-\frac\pi2\sin\frac{\pi t}{2},
\quad t=\frac2\pi\arctan\rho.
$$

它也是方差保持路径，并可解释为 `(X_0,X_1)` 平面中的四分之一旋转。

## 6. 训练后调度变换

`ScheduleTransformedModel` 在不重新训练的情况下，把原 scheduler 的速度模型改写为新 scheduler 下的速度。设原路径

$$
X_t=\sigma_tX_0+\alpha_tX_1,
$$

新路径

$$
\bar X_r=\bar\sigma_rX_0+\bar\alpha_rX_1.
$$

选择相同 SNR 的时间映射

$$
t_r=\rho^{-1}(\bar\rho(r)),\qquad
s_r=\frac{\bar\sigma_r}{\sigma_{t_r}},
$$

则 `bar X_r=s_r X_{t_r}`。求导：

$$
\bar u_r(x)=\frac{\dot s_r}{s_r}x+s_r\dot t_r
u_{t_r}\left(\frac{x}{s_r}\right).
$$

代码显式计算

$$
\dot t_r=
\frac{\sigma_t^2(\bar\sigma_r\dot{\bar\alpha}_r-
\bar\alpha_r\dot{\bar\sigma}_r)}
{\bar\sigma_r^2(\sigma_t\dot\alpha_t-
\alpha_t\dot\sigma_t)},
$$

再由商法则算 `dot s_r`。该包装器只适用于可通过单调 SNR 对齐的仿射路径；端点处 `sigma=0` 或 SNR 无穷会带来除零，实践中应使用截断时间网格。

## 7. 离散混合概率路径

设单个坐标状态空间为 `[K]`。条件于源 token `x_0` 和目标 token `x_1`，`MixtureDiscreteProbPath` 定义

$$
p_t(x|x_0,x_1)=(1-\kappa_t)\delta_{x_0}(x)+\kappa_t\delta_{x_1}(x),
$$

其中 convex scheduler 给出 `kappa=alpha`、`1-kappa=sigma`。代码对每个坐标独立采样 Bernoulli：

```text
rand < sigma_t  -> 取 x_0
否则            -> 取 x_1
```

因此高维联合条件路径是各坐标混合路径的乘积。它不是整条样本在某时刻一次性从 `x_0` 切到 `x_1`，而是每个 token/像素通道独立翻转。

## 8. 后验到概率速度

模型预测因子化后验 `p_theta(x_1^i|x_t)`。对 forward-only 混合路径，一个坐标从当前状态 `y` 向候选状态 `x` 的边缘概率速度可写成

$$
u_t(x,y)=\frac{\dot\kappa_t}{1-\kappa_t}
\left[p_\theta(x_1=x\mid X_t)-\delta_y(x)\right].
$$

`posterior_to_velocity` 的实现正是：

```python
posterior = softmax(posterior_logits)
x_t_one_hot = one_hot(x_t)
velocity = d_kappa / (1 - kappa) * (posterior - x_t_one_hot)
```

该向量各类别之和为零，符合概率质量守恒。它是“概率单纯形上的速度”，不是用于 `MixtureDiscreteEulerSolver` 的非负跳跃率；求解器会单独构造 off-diagonal rate。

## 9. `MixturePathGeneralizedKL`

对位置 `i`，代码实现

$$
\ell_i=-\frac{\dot\kappa_t}{1-\kappa_t}
\left[
p_\theta(x_t^i|x_t)-\mathbf1[x_t^i=x_1^i]
+(1-\mathbf1[x_t^i=x_1^i])\log p_\theta(x_1^i|x_t)
\right].
$$

计算步骤完整对应如下：

1. `log_softmax(logits)` 得到稳定的 `log p_theta`。
2. `gather(...,x_1)` 取真实终点 token 的 log probability。
3. 指数化后 `gather(...,x_t)` 取当前 token 的 probability。
4. scheduler 计算跳跃系数 `dot kappa/(1-kappa)`，再扩到序列/图像坐标。
5. 根据 `x_t==x_1` 组合留在目标状态与尚未翻转状态的项。
6. 支持 `mean`、`sum`、`none` 三种 reduction；其他值在 `forward` 时抛 `ValueError`。

当 `t->1` 时 `1-kappa->0`，损失可能奇异。文本训练在使用广义 KL 时设 `time_epsilon=1e-3`，只采样到 `1-epsilon`。普通交叉熵没有该显式权重，优化更简单，但不直接对应路径的连续时间生成器目标。

## 10. 可运行示例

以下代码覆盖路径采样、三种参数化互转和离散损失：

```python
import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import AffineProbPath, MixtureDiscreteProbPath
from flow_matching.path.scheduler import CondOTScheduler, PolynomialConvexScheduler

# 连续路径：用 [B,1] 状态使 scheduler 的 [B] 输出可直接广播。
path = AffineProbPath(CondOTScheduler())
x0 = torch.tensor([[0.0], [2.0]])
x1 = torch.tensor([[2.0], [4.0]])
t = torch.tensor([0.25, 0.75])
s = path.sample(x_0=x0, x_1=x1, t=t)
assert torch.allclose(s.dx_t, x1 - x0)

t_col = t[:, None]
v_from_target = path.target_to_velocity(x_1=x1, x_t=s.x_t, t=t_col)
eps_from_target = path.target_to_epsilon(x_1=x1, x_t=s.x_t, t=t_col)
assert torch.allclose(v_from_target, s.dx_t)
assert torch.allclose(eps_from_target, x0)

# 离散路径与广义 KL。
dpath = MixtureDiscreteProbPath(PolynomialConvexScheduler(n=1.0))
dx0 = torch.zeros(2, 3, dtype=torch.long)
dx1 = torch.tensor([[1, 2, 1], [2, 1, 2]])
dt = torch.tensor([0.2, 0.7])
ds = dpath.sample(x_0=dx0, x_1=dx1, t=dt)
logits = torch.randn(2, 3, 3, requires_grad=True)
loss = MixturePathGeneralizedKL(dpath)(logits, dx1, ds.x_t, dt)
loss.backward()
print(float(loss), logits.grad.shape)
```

## 11. 关键数值检查表

| 风险 | 出现场景 | 处理方式 |
|---|---|---|
| `1/(1-kappa)` 发散 | 离散 loss、后验速度、求解器接近 `t=1` | 截断到 `1-epsilon`；最后一步直接采 `x_1` |
| `1/alpha` 或 `1/sigma` | 参数化转换端点 | 避开端点；用路径特例的解析式 |
| `t^(n-1)` 发散 | polynomial 的 `0<n<1,t=0` | 使用 `n>=1` 或截断起点 |
| SNR 为 0/无穷 | scheduler transform 两端 | 使用内部时间区间和有限精度保护 |
| 广播错误 | `[B]` 系数乘 `[B,C,H,W]` | 调用 `expand_tensor_like` 或 reshape 为 `[B,1,1,1]` |
| logits 当概率 | 离散求解器 | 包装模型并在最后一维 `softmax` |

