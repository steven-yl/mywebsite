---
title: "求解器、似然与流形"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "docs-flow_matching 求解器、似然与流形。"
summary: "docs-flow_matching 求解器、似然与流形。"
tags: [flow matching, tutorial]
categories: [docs flow_matching]
series: [flow-matching-docs]
weight: 3
series_weight: 3
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 求解器、似然与流形

> [返回文档索引](README.md)

## 本章索引

1. `Solver` 抽象与模型协议
2. 欧氏 `ODESolver.sample`
3. 数值积分方法与误差
4. `compute_likelihood` 推导
5. 精确散度与 Hutchinson 估计
6. 离散 CTMC Euler 求解器
7. divergence-free 修正
8. 黎曼几何基础
9. 内置流形
10. 测地线路径和黎曼 ODE
11. 可运行示例与实现边界

## 1. 求解器抽象

`Solver` 同时继承 `ABC` 和 `nn.Module`，只声明抽象 `sample`。三个具体求解器的模型输出协议不同：

| Solver | 模型输入 | 模型输出 | 状态类型 |
|---|---|---|---|
| `ODESolver` | `x,t,**extras` | 与 `x` 同形的速度 | 浮点连续状态 |
| `MixtureDiscreteEulerSolver` | token `x,t,**extras` | 最后一维为词表的概率 | 整数离散状态 |
| `RiemannianODESolver` | 流形点 `x,t,**extras` | 环境空间速度，通常再投影到切空间 | 浮点流形状态 |

`ModelWrapper` 用统一的关键字接口隔离用户模型签名。包装器也可实现 CFG、softmax、时间扩展、输出投影或 NFE 计数。

## 2. `ODESolver.sample`

`ODESolver` 把模型包装成 `torchdiffeq.odeint` 所需的 `ode_func(t,x)`：

```python
def ode_func(t, x):
    return velocity_model(x=x, t=t, **model_extras)
```

然后计算

$$
X_{t_{j+1}}=\operatorname{ODESolve}
(v_\theta,X_{t_j},[t_j,t_{j+1}]).
$$

参数语义：

- `time_grid` 是需要返回/跨越的时间点，可升序或降序；移动到 `x_init.device`。
- `step_size` 非 `None` 时传入 `options={"step_size":...}`，适合 Euler、midpoint、RK 等固定步方法。
- `step_size=None` 时不传 options；自适应方法使用 `atol`、`rtol`。
- `return_intermediates=False` 只返回 `sol[-1]`，否则返回形状 `[T,B,...]` 的完整指定网格轨迹。
- `enable_grad=False` 是默认生成模式；打开后保留积分对模型和初值的梯度。

### 固定步与自适应方法

Euler：

$$
x_{n+1}=x_n+h f(t_n,x_n),
$$

全局误差 `O(h)`，每步 1 次函数评估。midpoint 先预测中点再评估，通常全局误差 `O(h^2)`、每步 2 NFE。`dopri5` 是嵌入式 Dormand-Prince 方法，根据局部误差调整步长，适合曲率不均匀的向量场。

选择建议：

| 方法 | 优点 | 缺点 | 场景 |
|---|---|---|---|
| Euler | 可控、便宜、便于对齐离散步 | 精度低 | 调试、小步长基线 |
| midpoint/Heun | 较少 NFE 下明显更准 | 固定步仍需手调 | 常规生成 |
| `dopri5` | 自动误差控制 | NFE 不固定；批间延迟波动 | 高质量或似然 |

## 3. ODE 误差与 Flow Matching

生成误差至少来自三部分：

$$
\text{总误差}\lesssim
\text{路径/耦合误差}+
\text{速度拟合误差}+
\text{数值积分误差}.
$$

更直的概率路径通常允许更少 NFE，但不是“换高阶 solver 就一定更好”：如果模型误差占主导，继续减小积分误差收益有限。`examples/image` 允许通过 `--ode_method` 和 JSON `--ode_options` 控制这部分，并可用 EDM 风格非均匀时间网格重新分配 NFE。

## 4. 瞬时变量替换与似然

由连续性方程可得

$$
\frac{d}{dt}\log p_t(X_t)=-\operatorname{tr}
\left(\frac{\partial u_t}{\partial x}\right).
$$

从源到目标积分：

$$
\log p_1(x_1)=\log p_0(x_0)
-\int_0^1\nabla\cdot u_t(X_t)dt.
$$

`compute_likelihood` 已知 `x_1`，用降序 `time_grid=[1,0]` 同时反向积分状态和散度：

$$
\frac d{dt}
\begin{bmatrix}X_t\\L_t\end{bmatrix}
=
\begin{bmatrix}u_t(X_t)\\\nabla\cdot u_t(X_t)\end{bmatrix},
\qquad (X_1,L_1)=(x_1,0).
$$

因为积分方向是 `1 -> 0`，最终 `L_0=-int_0^1 div u dt`，所以代码返回

$$
\log p_0(X_0)+L_0.
$$

`log_p0` 必须按 batch 返回 `[B]`。例如标准高斯：

```python
import math
def log_p0(x):
    d = x[0].numel()
    return -0.5 * (x.flatten(1).pow(2).sum(1) + d * math.log(2 * math.pi))
```

## 5. 散度计算

### 5.1 精确 trace

若 `u:R^d->R^d`，散度为

$$
\nabla\cdot u=\sum_{j=1}^d\frac{\partial u_j}{\partial x_j}.
$$

代码对每个维度调用一次 `autograd.grad`，计算成本约为 `d` 次反向传播，适合二维玩具问题，不适合高维图像。

当前实现循环上界来自 `ut.flatten(1).shape[1]`，但索引使用 `ut[:,i]` 和梯度的 `[:,i]`。因此 `exact_divergence=True` 实际只对形状 `[B,D]` 的二维 Tensor 正确；对 `[B,C,H,W]` 等高阶状态，扁平维索引没有同步应用。高维应使用完整 flatten 后的对角 Jacobian 或 `torch.func.jacrev/vmap`，但会非常昂贵。

### 5.2 Hutchinson trace estimator

对满足 `E[zz^T]=I` 的随机向量 `z`：

$$
\mathbb E_z[z^T J z]=\operatorname{tr}(J).
$$

证明：

$$
\mathbb E[z^TJz]
=\mathbb E[\operatorname{tr}(zz^TJ)]
=\operatorname{tr}(\mathbb E[zz^T]J)
=\operatorname{tr}(J).
$$

代码使用 Rademacher 噪声 `z in {-1,+1}`，先计算标量 `u dot z`，其对 `x` 的梯度是 `J^Tz`，再与 `z` 点积。整个 ODE 轨迹固定同一个 `z`，避免每次函数评估引入额外随机噪声。

`enable_grad=True` 会让散度估计保留高阶计算图，可用于最大似然训练；内存和时间成本显著上升。Notebook `2d_cnf_maximum_likelihood.ipynb` 展示了这一用法。

## 6. 离散 CTMC 求解器

`MixtureDiscreteEulerSolver` 模拟边缘概率路径对应的连续时间马尔可夫链。每一步从 `t` 到 `t+h`：

1. 模型给出 `p_theta(X_1|X_t,t)`，从中采样一个候选终点 `x_1`。
2. scheduler 给出 `kappa_t,dot kappa_t`。
3. 对每个坐标构造向其他 token 的非负 rate `u(x|x_t,x_1)`。
4. 总强度 `lambda=sum_{x != x_t}u(x)`。
5. 在常 rate 近似下，区间 `h` 内至少一次跳跃的概率是

$$
P(\text{jump})=1-e^{-h\lambda}.
$$

6. 若跳跃，按归一化的 off-diagonal rate 选择新 token；否则保持原状态。
7. 最后一步直接令 `x_t=x_1`，避免 `kappa->1` 的奇异系数并保证落到模型后验样本。

基础 forward rate 是

$$
\hat u_t(x,y|x_1)=
\frac{\dot\kappa_t}{1-\kappa_t}
[\delta_{x_1}(x)-\delta_y(x)].
$$

代码先只创建指向 `x_1` 的正项，再把当前状态对应类别置零；对 `x_1=y` 时，所有 off-diagonal rate 为零。

### 时间离散与中间结果

- `step_size=None`：严格使用传入 `time_grid` 相邻点。
- 给定 `step_size`：用 `ceil((t_final-t_init)/step_size)`，末步自动缩短到 `t_final`。
- `return_intermediates=True` 且固定步时，把请求时间映射到最近离散点，最后恢复原请求顺序。
- `get_nearest_times` 用 `torch.cdist` 计算一维时间距离。
- 方法带 `@torch.no_grad()`，离散采样不支持梯度传播。

`categorical` 将所有前导维 flatten，逐行调用 `torch.multinomial`，再恢复形状。输入必须是非负且每行和大于零；不强制总和恰为 1，因此既可采 probability，也可采未归一化 rate。

## 7. divergence-free 项

同一边缘概率演化可以对应多个概率速度。求解器允许加入不改变边缘连续性方程的对称/散度自由项：

$$
u=\hat u+c_{df}(\hat u-\check u),
$$

其中

$$
\check u_t(x,y|x_1)=
\frac{\dot\kappa_t}{\kappa_t}[\delta_y(x)-p_0(x)].
$$

实现化简为 off-diagonal 正 rate：

$$
u\leftarrow u+c_{df}
\frac{\dot\kappa_t}{\kappa_t(1-\kappa_t)}
[(1-\kappa_t)p_0+\kappa_t\delta_{x_1}].
$$

启用条件：

- `source_distribution_p` 必须是 `[K]`。
- `div_free` 可为常数或时间函数。
- 当前代码只在 `div_free_t>0` 时添加，负系数被忽略，而不是允许负修正。
- `kappa=0` 和 `kappa=1` 都可能奇异；默认 `div_free=0` 不触发该公式。

图像示例的 `--sym_func` 使用 `12*t^2*(1-t)^0.25`，在起点抑制 `1/kappa` 奇异性，在后期逐渐衰减。

## 8. 黎曼几何原语

流形 `M` 是局部类似欧氏空间的约束空间。每个点 `x` 有切空间 `T_xM`。项目的 `Manifold` 要求四个操作：

- `expmap(x,u)`：从 `x` 沿切向量 `u` 走单位参数长度。
- `logmap(x,y)`：返回从 `x` 指向 `y` 的测地线初速度。
- `projx(x)`：把环境空间点投回流形。
- `proju(x,u)`：把环境向量投影到 `T_xM`。

通用测地线工具实现

$$
\gamma(t)=\exp_x(t\log_x(y)).
$$

`geodesic` 返回闭包；内部 `einsum("i,...k->...ik")` 同时评估一维时间向量上的所有点，因此 `t` 应是一维 Tensor。

## 9. 内置流形

### 9.1 `Euclidean`

$$
\exp_x(u)=x+u,\quad\log_x(y)=y-x,
\quad\operatorname{proj}_M(x)=x,\quad\operatorname{proj}_{T_xM}(u)=u.
$$

它提供统一接口，也可用于对比黎曼求解器与普通求解器。

### 9.2 `Sphere`

单位球面 `S^{D-1}`：

$$
\exp_x(u)=x\cos\|u\|+\frac{u}{\|u\|}\sin\|u\|,
$$


$$
\operatorname{proju}_x(u)=u-\langle x,u\rangle x,
\qquad \operatorname{projx}(z)=\frac z{\|z\|},
$$

$$
d(x,y)=\arccos\langle x,y\rangle,
$$

$$
\log_x(y)=d(x,y)
\frac{\operatorname{proju}_x(y-x)}
{\|\operatorname{proju}_x(y-x)\|}.
$$

小向量时 `expmap` 用归一化 retraction `projx(x+u)`，`logmap` 也有 dtype 相关 EPS。当前 EPS 仅定义 float32/float64；其他 dtype 会 KeyError。对跖点 `y=-x`，最短测地线不唯一，log map 本身不可稳定唯一确定。

### 9.3 `FlatTorus`

状态位于 `[0,2pi)^D`，每维周期：

$$
\exp_x(u)=(x+u)\bmod 2\pi,
$$

$$
\log_x(y)=\operatorname{atan2}(\sin(y-x),\cos(y-x)).
$$

后式把差值折叠到最短角位移 `[-pi,pi]`。平坦环面的切空间等同 `R^D`，所以 `proju` 是恒等映射。

## 10. `GeodesicProbPath`

文档字符串以目标点为基点写过一种等价方向，实际代码调用 `geodesic(manifold,x_0,x_1)`，因此实现是

$$
X_t=\exp_{X_0}(\kappa_t\log_{X_0}(X_1)).
$$

`sample` 对 batch 中每对样本使用 `vmap`，再用 `jvp` 对时间做前向模式自动微分：

$$
(X_t,\dot X_t)=\operatorname{jvp}
(t\mapsto\gamma(\kappa(t)),t,1).
$$

这避免手写不同流形的测地线导数。`t` 先扩成与 `x_1[...,0:1]` 匹配的形状，再在 vmap 内作为长度 1 的时间向量使用。

## 11. `RiemannianODESolver`

该求解器提供 Euler、midpoint 和一个 3/8-rule 风格 RK4。通用步骤是：

1. 可选 `proju(x,v)`，确保速度切于流形。
2. 在环境空间做显式 Runge-Kutta 更新。
3. 每个中间状态和最终状态可选 `projx`。

Euler：

$$
x_{n+1}=\operatorname{projx}(x_n+h\operatorname{proju}_{x_n}v_n).
$$

Midpoint：

$$
x_{mid}=\operatorname{projx}(x_n+\tfrac h2v_n),\qquad
x_{n+1}=\operatorname{projx}(x_n+h v(x_{mid},t+h/2)).
$$

RK4 使用系数

$$
k_1=f(x,t),\quad
k_2=f(P(x+hk_1/3),t+h/3),
$$

$$
k_3=f(P(x+h(k_2-k_1/3)),t+2h/3),
$$

$$
k_4=f(P(x+h(k_1-k_2+k_3)),t+h),
$$

$$
x^+=P\left(x+\frac h8[k_1+3k_2+3k_3+k_4]\right).
$$

中间返回点不是线性插值，而是 `xt` 与 `xt_next` 之间的测地线插值。

实现边界：`time_grid` 会排序为升序；固定 `step_size` 构造网格时使用 `step_size*i` 而未加 `t_init`，因此非零起始时间只在 `step_size=None` 时可靠；反向积分也不受支持。

## 12. 可运行示例

```python
import math
import torch
from flow_matching.solver import ODESolver, RiemannianODESolver
from flow_matching.utils import ModelWrapper
from flow_matching.utils.manifolds import Sphere

class ConstantVelocity(ModelWrapper):
    def __init__(self):
        super().__init__(None)
    def forward(self, x, t, **extras):
        return torch.ones_like(x)

# 欧氏 ODE: x(1)=x(0)+1
x = ODESolver(ConstantVelocity()).sample(
    x_init=torch.zeros(2, 3), step_size=0.01, method="euler"
)
assert torch.allclose(x, torch.ones_like(x), atol=1e-4)

# 球面 ODE: 任意环境速度会先投影到切空间，再把状态投回球面。
sphere = Sphere()
x0 = torch.tensor([[1.0, 0.0, 0.0]])
solver = RiemannianODESolver(sphere, ConstantVelocity())
x1 = solver.sample(x_init=x0, step_size=0.01, method="midpoint")
assert torch.allclose(x1.norm(dim=-1), torch.ones(1), atol=1e-5)
print(x1)
```

## 13. 求解器选择速查

| 需求 | 推荐入口 | 关键参数 |
|---|---|---|
| 连续生成、快速基线 | `ODESolver.sample` | midpoint + 固定步 |
| 连续高精度生成 | `ODESolver.sample` | dopri5、调 `atol/rtol` |
| 连续 log-likelihood | `compute_likelihood` | Hutchinson；低维才用 exact |
| 文本/离散像素 | `MixtureDiscreteEulerSolver` | 概率输出、足够步数、float64 可减采样误差 |
| 球面/周期数据 | `RiemannianODESolver` | `projx=True,proju=True` |
| 需要反向流形积分 | 当前实现不直接支持 | 应扩展时间网格逻辑和几何积分器 |

