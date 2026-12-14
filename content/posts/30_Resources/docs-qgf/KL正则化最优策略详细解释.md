---
title: "KL 正则化最优策略详细解释"
subtitle: ""
date: 2026-07-14T18:00:00+08:00
draft: false
authors: [Steven]
description: "从 KL 正则化 RL 推导 QAM 目标策略形式 π* ∝ π_BC · exp(τQ)。"
summary: "KL 正则化最优策略形式的推导说明。"
tags: [diffusion/flow, qgf]
categories: [docs qgf]
series: [qgf-docs]
weight: 13
series_weight: 13
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

## KL 正则化最优策略 详细解释

QAM 的目标策略形式为：

$$
\pi^*(a|s) \propto \pi_{\text{BC}}(a|s) \cdot \exp\big(\tau \cdot Q(s, a)\big)
$$

这不是凭空定义的，它来自 **KL 正则化的 RL 优化**。下面从优化目标出发，逐步推导这个形式。

---

### 一、从标准 RL 到 KL 正则化 RL

#### 1.1 标准最大熵 RL

标准最大熵 RL 的目标是最大化期望回报 + 熵：

$$
\max_\pi \; \mathbb{E}_{a \sim \pi}\big[Q(s, a)\big] + \alpha \cdot \mathcal{H}[\pi(\cdot|s)]
$$

其中 $\mathcal{H}[\pi] = -\mathbb{E}_{a \sim \pi}[\log \pi(a|s)]$ 是策略的熵，$\alpha$ 是温度系数。

#### 1.2 替换熵为 KL 散度

在离线 RL 中，我们不希望策略偏离数据分布太远，否则会查询到 OOD 动作导致 Q 函数崩溃。因此将熵正则替换为 **KL 散度正则**，约束策略不要偏离行为策略 $\pi_{\text{BC}}$（从数据中学到的分布）：

$$
\max_\pi \; \mathbb{E}_{a \sim \pi(\cdot|s)}\big[Q(s, a)\big] - \frac{1}{\tau} \cdot \text{KL}\big[\pi(\cdot|s) \,\|\, \pi_{\text{BC}}(\cdot|s)\big]
$$

其中 $\tau$ 是逆温度，控制 Q 最大化与分布保真之间的权衡：

- $\tau \to 0$：KL 项主导 → $\pi^* \approx \pi_{\text{BC}}$（纯模仿）
- $\tau \to \infty$：Q 最大化主导 → $\pi^* \approx \arg\max_a Q(s, a)$（贪心）
- $\tau$ 取中间值：在两者之间平衡

---

### 二、闭式解的推导

#### 2.1 展开 KL 散度

$$
\text{KL}\big[\pi \,\|\, \pi_{\text{BC}}\big] = \int \pi(a|s) \cdot \log\frac{\pi(a|s)}{\pi_{\text{BC}}(a|s)} \, da
$$

#### 2.2 写出拉格朗日形式

在约束 $\int \pi(a|s) \, da = 1$ 下最大化：

$$
\mathcal{J} = \int \pi(a|s) \cdot Q(s, a) \, da - \frac{1}{\tau} \int \pi(a|s) \cdot \log\frac{\pi(a|s)}{\pi_{\text{BC}}(a|s)} \, da + \lambda \left(1 - \int \pi(a|s) \, da\right)
$$

#### 2.3 对 $\pi(a|s)$ 求变分导数

$$
\frac{\delta \mathcal{J}}{\delta \pi(a|s)} = Q(s, a) - \frac{1}{\tau}\left[\log\frac{\pi(a|s)}{\pi_{\text{BC}}(a|s)} + 1\right] - \lambda = 0
$$

#### 2.4 求解

$$
\log\frac{\pi(a|s)}{\pi_{\text{BC}}(a|s)} + 1 = \tau \cdot Q(s, a) - \tau \lambda
$$

$$
\frac{\pi(a|s)}{\pi_{\text{BC}}(a|s)} = \exp\big(\tau \cdot Q(s, a) - \tau \lambda - 1\big)
$$

$$
\pi(a|s) = \pi_{\text{BC}}(a|s) \cdot \exp\big(\tau \cdot Q(s, a)\big) \cdot \underbrace{\exp(-\tau \lambda - 1)}_{\text{归一化常数}}
$$

#### 2.5 归一化

令 $Z(s) = \int \pi_{\text{BC}}(a|s) \cdot \exp(\tau \cdot Q(s, a)) \, da$，则归一化后：

$$
\boxed{\pi^*(a|s) = \frac{1}{Z(s)} \pi_{\text{BC}}(a|s) \cdot \exp\big(\tau \cdot Q(s, a)\big)}
$$

这就是 QAM 代码注释中提到的目标策略形式。

---

### 三、直观理解

这个公式有三层含义：

#### 3.1 概率重加权视角

$$
\pi^*(a|s) = \pi_{\text{BC}}(a|s) \cdot \frac{\exp(\tau \cdot Q(s, a))}{Z(s)}
$$

可以理解为：
- 先在数据分布中采样候选动作 $a \sim \pi_{\text{BC}}$
- 然后用 **Boltzmann 权重** $\exp(\tau \cdot Q(s, a))$ 对候选动作重加权
- Q 值高的动作权重放大，Q 值低的动作权重缩小

**类比**：$\pi_{\text{BC}}$ 是「海选名单」，Q 是「评委打分」，$\exp(\tau \cdot Q)$ 是「按分数加权后的最终选择概率」。

#### 3.2 能量模型视角

取对数：

$$
\log \pi^*(a|s) = \log \pi_{\text{BC}}(a|s) + \tau \cdot Q(s, a) - \log Z(s)
$$

$\pi_{\text{BC}}$ 提供了「先验能量」（模仿数据），$\tau \cdot Q$ 提供了「任务能量」（追求高回报），两者叠加形成最终的能量景观。

#### 3.3 与温度参数 $\tau$ 的关系

| $\tau$ 值 | 策略行为 |
|-------------|----------|
| $0$ | $\pi^* = \pi_{\text{BC}}$，纯行为克隆 |
| 小值（如 0.1） | 轻微偏向高 Q 动作，保守 |
| 大值（如 10） | 激进追求高 Q，可能 OOD |
| $\infty$ | 退化到 $\arg\max_a Q(s, a)$ |

---

### 四、为什么 QAM 需要这个目标？

#### 4.1 问题：直接最大化 Q 的风险

在离线 RL 中，如果直接做：

$$
\max_\theta \; \mathbb{E}_{a \sim \pi_\theta}\big[Q(s, a)\big]
$$

策略会**利用 Q 函数的估计误差**，生成 OOD 动作并得到虚高的 Q 值，导致性能崩溃。这是离线 RL 的核心挑战。

#### 4.2 KL 正则化的作用

KL 正则 $\text{KL}[\pi \| \pi_{\text{BC}}]$ 强制策略保持在数据分布的支撑集内：

$$
\max_\pi \; \underbrace{\mathbb{E}_\pi[Q]}_{\text{追求高分}} - \underbrace{\frac{1}{\tau} \cdot \text{KL}[\pi \| \pi_{\text{BC}}]}_{\text{不跑太远}}
$$

这是 **行为正则化** 的经典范式，与 AWAC、CRR、IQL 等方法的思路一致。

#### 4.3 QAM 的独特之处

有了闭式解 $\pi^* \propto \pi_{\text{BC}} \cdot \exp(\tau Q)$，QAM 不是直接参数化 $\pi^*$ 然后做 MLE，而是：

1. 用 Flow Matching 学 $\pi_{\text{BC}}$（`actor_slow`）
2. 用伴随匹配将 $\exp(\tau Q)$ 的效应注入速度场（`actor_fast`）
3. 通过匹配损失让 `actor_fast` 的速度场逼近目标分布 $\pi^*$ 的概率流

---

### 五、与 QAM 代码的对应关系

| 数学概念 | 代码实现 |
|----------|----------|
| $\pi_{\text{BC}}$ | `actor_slow` — BC Flow Matching 训练 |
| $\tau$ | `config["inv_temp"]`（逆温度） |
| $\nabla_a Q(s,a)$ | `jax.grad(critic)(obs, xs[-1])` |
| $g_1 = -\tau \nabla Q$ | `adj = -grad_fn(obs, xs[-1]) * inv_temp` |
| 将 $\exp(\tau Q)$ 信息注入 flow | `adj_matching` → `actor_loss` 中的伴随匹配损失 |
| $\pi^*$ 的逼近 | `actor_fast` 训练后的速度场 |

---

### 六、与其他方法的联系

| 方法 | 如何处理 KL 正则化最优策略 |
|------|---------------------------|
| **AWAC** | 直接用 $\exp(\tau(Q-V))$ 做加权 MLE 训练高斯策略 |
| **IQL** | 用 expectile 回归隐式编码 advantage 加权 |
| **QGF** | 推理时用 $\nabla Q$ 引导，不显式训练 $\pi^*$ |
| **QAM** | 用伴随匹配将 $\pi^* \propto \pi_{\text{BC}} \cdot \exp(\tau Q)$ 内化到 flow 训练中 |
| **FQL** | 蒸馏多步流为一步策略，同时 max Q（隐式逼近 $\pi^*$） |

---

### 七、总结

$$
\boxed{
\pi^*(a|s) = \frac{1}{Z(s)} \pi_{\text{BC}}(a|s) \cdot \exp\big(\tau \cdot Q(s, a)\big)
}
$$

这个公式是整个离线 RL 行为正则化范式的核心结果。它告诉我们：**最优策略 = 行为分布 × Boltzmann Q 权重**。QAM 的贡献在于，用伴随匹配（Adjoint Matching）巧妙地将这个加权逻辑注入 Flow 模型的训练，既不依赖 BPTT，也不需要在推理时额外计算 Q 梯度。


---
---

## QAM 算法原理的详细数学推导

### 一、问题设定与目标

QAM 的目标是训练一个 Flow 策略，使其逼近 **KL 正则化的最优策略**：

$$
\pi^*(a|s) \propto \pi_{\text{BC}}(a|s) \cdot \exp\big(\tau \cdot Q(s, a)\big)
$$

其中 $\tau = \text{inv\_temp}$ 是逆温度系数，控制 Q 值对策略的影响强度。**关键难点**：如何在不穿过整个去噪链做 BPTT 的情况下，将 Q 梯度的信息有效注入 Flow 训练。

---

### 二、Flow Matching 基础

#### 2.1 概率流 ODE

Flow Matching 学习一个时间依赖的速度场 $v_\theta(s, a, t)$，使得从噪声到数据的 ODE 成立：

$$
\frac{da}{dt} = v_\theta(s, a, t), \quad t \in [0, 1]
$$

#### 2.2 线性插值路径与 BC 损失

对于每个样本 $(s, a_1)$：
- 采样噪声 $a_0 \sim \mathcal{N}(0, I)$
- 采样时间 $t \in [0, 1]$
- 构造插值 $a_t = (1-t) \cdot a_0 + t \cdot a_1$
- 目标速度 $v^* = a_1 - a_0$

训练目标为均方误差：

$$
\mathcal{L}_{\text{BC}} = \mathbb{E}_{a_0, t} \left[ \| v_\theta(s, a_t, t) - (a_1 - a_0) \|^2 \right]
$$

在 QAM 代码中对应 `actor_slow` 的训练。

---

### 三、问题建模——从 KL 正则化最优策略到速度场修正

#### 3.1 目标策略的 Flow 表示

根据 KL 正则化最优策略：

$$
\pi^*(a|s) = \frac{1}{Z(s)} \pi_{\text{BC}}(a|s) \cdot \exp\big(\tau \cdot Q(s, a)\big)
$$

我们希望找到一个 Flow 模型 $v_{\text{fast}}(s, a, t)$，其生成的分布逼近 $\pi^*$。

#### 3.2 从分布到速度场的修正

给定基座 Flow $v_{\text{slow}}$（学自 BC），修正后的速度场应满足什么条件？考虑 **Fokker-Planck 方程** 或等价地，对概率流 ODE 施加一个漂移项：

$$
\frac{da}{dt} = v_{\text{slow}}(s, a, t) + \delta v(s, a, t)
$$

QAM 的核心思想是：**不直接推导 $\delta v$ 的闭式表达式，而是用伴随状态匹配来隐式地学习它**。

---

### 四、伴随状态（Adjoint State）的推导

#### 4.1 定义伴随状态

将 Q 函数对「干净动作」$a_1$ 的梯度视为**终端伴随状态**，沿 Flow 轨迹反向传播。定义：

$$
g_t = \frac{\partial \big(\tau \cdot Q(s, a_1)\big)}{\partial a_t}
$$

即：$g_t$ 是「最终 Q 值对中间动作 $a_t$ 的敏感度」。

#### 4.2 终端条件的初始化

在终端 $t = 1$（即 $a_1$，近似干净动作），Q 是直接对 $a_1$ 求导的：

$$
g_1 = -\tau \cdot \nabla_{a_1} Q(s, a_1)
$$

代码中对应：

```python
adj = -grad_fn(obs, xs[-1]) * self.config["inv_temp"]
```

其中 $x_s[-1]$ 就是去噪链最后一帧的近似干净动作 $a_1$。

#### 4.3 伴随 ODE 的反向传播

伴随状态 $g_t$ 沿 Flow 轨迹反向传播，满足 **伴随 ODE**：

$$
\frac{dg_t}{dt} = -\left(\frac{\partial f}{\partial a_t}\right)^\top \cdot g_t
$$

其中 $f(a_t) = v_{\text{slow}}(s, a_t, t)$ 是基座速度场。离散化后（Euler 反向步）：

$$
g_{t-h} = g_t - h \cdot \left(\frac{\partial f}{\partial a_t}\right)^\top \cdot g_t
$$

即

$$
g_{t-h} = g_t - h \cdot \text{vjp}\big(f, a_t, g_t\big)
$$

在代码中，QAM 使用了一个更精巧的构造。它不是直接对 $v_{\text{slow}}$ 求 VJP，而是对以下函数求 VJP：

$$
f(x_i) = 2 \cdot v_{\text{slow}}(s, x_i, t+h) - \frac{x_i}{t+h}
$$

对应的伴随传播为：

```python
def fn(xi):
    return 2 * actor_slow(obs, xi, t + h) - xi / (t + h)

vjp = jax.vjp(fn, xs[i])[1](adj)[0]
adj = adj + h * vjp
```

这里 `adj = adj + h * vjp` 等价于 $g_{t} = g_{t+h} + h \cdot \text{vjp}(f, x_i, g_{t+h})$，即 **Euler 前向** 传播伴随状态（注意符号：代码中是从 $t=1$ 反向到 $t=0$，但伴随更新是加法）。

#### 4.4 为什么用 $f(x) = 2v - x/(t+h)$ 而不是直接用 $v$？

这来自 Flow Matching 的 **概率流 ODE 的 score 表示**。对于线性插值路径，概率流 ODE 可以写作：

$$
\frac{da_t}{dt} = v_{\text{slow}}(s, a_t, t) = \frac{a_t}{t} + \frac{\sigma_t^2}{t} \cdot s_\theta(s, a_t, t)
$$

其中 $s_\theta$ 是 score function，$\sigma_t^2 = \frac{2(1-t)}{t}$ 是噪声方差。通过变换，伴随传播的 Jacobian 涉及 $2v - a_t/(t+h)$ 的项，这对应于 score 的变换。

---

### 五、伴随匹配损失（Adjoint Matching Loss）

#### 5.1 核心思路

已知每个时间步 $t$ 的伴随状态 $g_t$ 代表了「Q 值对 $a_t$ 的梯度」，那么我们希望**修正后的速度场 $v_{\text{fast}}$ 沿 $g_t$ 方向移动**。

具体来说，在概率流 ODE 下，如果速度场有一个修正项 $\delta v$，则对应的动作轨迹变化为：

$$
a_{t+h} = a_t + h \cdot (v_{\text{slow}} + \delta v)
$$

而伴随状态 $g_t$ 告诉我们：在 $a_t$ 处，沿着 $g_t$ 方向移动能让 Q 值增大。因此，我们希望 $\delta v$ 与 $g_t$ 对齐。

#### 5.2 匹配损失的非残差形式

当 `residual=False` 时，`actor_fast` 输出的是完整的速度场 $v_{\text{fine}}$，修正项为：

$$
\delta v = v_{\text{fine}} - v_{\text{slow}}
$$

匹配损失（除以噪声尺度 $\sigma$ 以归一化）：

$$
\mathcal{L}_{\text{adj}} = \mathbb{E}_t\left[ \left\| \frac{2 \cdot (v_{\text{fine}} - v_{\text{slow}})}{\sigma_t} + \sigma_t \cdot g_t \right\|^2 \right]
$$

展开：

$$
\mathcal{L}_{\text{adj}} = \mathbb{E}_t\left[ \left\| \frac{2 \cdot \delta v}{\sigma_t} + \sigma_t \cdot g_t \right\|^2 \right]
$$

**最优解**（令梯度为零）：

$$
\frac{2 \cdot \delta v}{\sigma_t} + \sigma_t \cdot g_t = 0 \quad \Rightarrow \quad \delta v = -\frac{\sigma_t^2}{2} \cdot g_t
$$

这意味着：**最优情况下，速度修正方向与伴随状态 $g_t$ 相反（因为 $g_t = -\tau \nabla Q$），且尺度由噪声方差 $\sigma_t^2$ 决定**。

#### 5.3 匹配损失的残差形式

当 `residual=True` 时，`actor_fast` 输出的是残差修正项，速度场为：

$$
v_{\text{fine}} = v_{\text{slow}} + v_{\text{fast}}
$$

此时匹配损失为：

$$
\mathcal{L}_{\text{adj}} = \mathbb{E}_t\left[ \left\| \frac{2 \cdot v_{\text{fine}}}{\sigma_t} + \sigma_t \cdot g_t \right\|^2 \right]
$$

这里 $v_{\text{fine}}$ 就是速度场本身（含基座），$v_{\text{fast}}$ 是残差。两种形式数学等价，只是参数化方式不同。

#### 5.4 噪声尺度 $\sigma_t$ 的推导

$\sigma_t$ 来自 Flow Matching 的线性插值路径。在时间 $t$，噪声 $a_t$ 的方差为：

$$
\text{Var}[a_t] = \text{Var}[(1-t)a_0 + t a_1] = (1-t)^2 \cdot I + t^2 \cdot \text{Var}[a_1]
$$

在数据集方差归一化后，$\sigma_t = \sqrt{\frac{2(1-t+h)}{t+h}}$ 是概率流 ODE 中的噪声尺度参数。代码中：

```python
sigma = jnp.sqrt(2 * (1 - t + h) / (t + h))
sigmas = jnp.sqrt(2 * (1 - ts + h) / (ts + h))
```

---

### 六、前向模拟与去噪链

#### 6.1 前向模拟的 SDE 形式

在 `adj_matching` 中，前向模拟使用了一个带噪声的 Euler 步：

```python
x = x + h * (2 * v - x / (t + h)) + jnp.sqrt(h) * sigma * noise
```

这对应概率流 ODE 的 SDE 变体（Langevin 动力学风格）：

$$
a_{t+h} = a_t + h \cdot \left(2v(a_t) - \frac{a_t}{t+h}\right) + \sqrt{h} \cdot \sigma_t \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
$$

最后一步使用纯 ODE 积分（无噪声）：

```python
x = x + h * actor_slow(obs, x, t)
```

这保证了去噪链的终点是「近似干净」的动作，Q 梯度的计算才有效。

#### 6.2 为什么是这个形式？

$2v - a_t/(t+h)$ 来自 Flow Matching 的 score 表示。对于线性插值路径，概率流 ODE 等价于：

$$
\frac{da_t}{dt} = \frac{a_t}{t} + \frac{\sigma_t^2}{t} \cdot s(a_t, t)
$$

而 Flow Matching 的速度场 $v$ 与 score $s$ 的关系为：

$$
v(a_t, t) = \frac{a_t}{t} + \frac{\sigma_t^2}{t} \cdot s(a_t, t)
$$

因此 $2v - a_t/(t+h) \approx \frac{a_t}{t} + \frac{2\sigma_t^2}{t} \cdot s$，加速了 score 引导的收敛。

---

### 七、完整的训练损失

总损失为：

$$
\mathcal{L}_{\text{QAM}} = \mathcal{L}_{\text{BC}} + \mathcal{L}_{\text{adj}}
$$

其中：

$$
\boxed{
\mathcal{L}_{\text{BC}} = \mathbb{E}_{a_0, t} \left[ \| v_{\text{slow}}(s, a_t, t) - (a_1 - a_0) \|^2 \right]
}
$$

$$
\boxed{
\mathcal{L}_{\text{adj}} = \mathbb{E}_t\left[ \left\| \frac{2 \cdot \delta v_{\text{fast}}}{\sigma_t} + \sigma_t \cdot g_t \right\|^2 \right]
}
$$

$$
\boxed{
g_t = -\tau \cdot \frac{\partial Q(s, a_1)}{\partial a_t}, \quad \text{通过伴随 ODE 反向传播}
}
$$

---

### 八、关键设计选择：为什么用 `actor_slow` 而非 `actor_fast` 做伴随传播？

代码中有一行关键注释：

> The adjoint state g_t is propagated backwards through the **base** BC flow (not the evolving trained policy), avoiding the ill-conditioning that arises from backpropagating through the optimized policy.

伴随传播使用的是 `target_actor_slow`（BC 基座），而非正在训练的 `actor_fast`。原因是：

1. **避免病态梯度**：如果对正在优化的策略求 VJP，梯度会因策略的不断更新而变得不稳定
2. **理论正确性**：伴随状态 $g_t = \partial Q / \partial a_t$ 应该沿「数据分布」的流线传播，而不是沿「训练中策略」的流线
3. **基座流是固定的参考**：`actor_slow` 学的是 BC 分布，它与 Q 的梯度方向共同定义了目标策略的修正方向

---

### 九、推理时的数学过程

推理时，`sample_actions` 使用 `actor_fast`（已学会将 Q 偏好内化）做纯前向去噪：

$$
a_{t+h} = a_t + v_{\text{fast}}(s, a_t, t) \cdot h, \quad t = 0, \frac{1}{N}, \dots, \frac{N-1}{N}
$$

无需额外计算 Q 梯度，因为 Q 的信息已经通过伴随匹配「烤进」了 `actor_fast` 的参数中。

配合 Best-of-N 采样：生成 K 条轨迹，选 Q 值最高的：

$$
a^* = \arg\max_{a^{(k)} \sim \pi_{\text{fast}}} Q(s, a^{(k)})
$$

---

### 十、总结公式卡片

$$
\begin{aligned}
\text{BC 训练} &: \quad \mathcal{L}_{\text{BC}} = \mathbb{E}\left[\|v_{\text{slow}} - (a_1 - a_0)\|^2\right] \\[8pt]
\text{伴随初始化} &: \quad g_1 = -\tau \cdot \nabla_{a_1} Q(s, a_1) \\[8pt]
\text{伴随传播} &: \quad g_t = g_{t+h} + h \cdot \text{vjp}\!\left(2v_{\text{slow}} - \frac{a_t}{t+h},\, g_{t+h}\right) \\[8pt]
\text{匹配损失} &: \quad \mathcal{L}_{\text{adj}} = \mathbb{E}_t\left[\left\|\frac{2 \cdot \delta v_{\text{fast}}}{\sigma_t} + \sigma_t \cdot g_t\right\|^2\right] \\[8pt]
\text{总损失} &: \quad \mathcal{L}_{\text{QAM}} = \mathcal{L}_{\text{BC}} + \mathcal{L}_{\text{adj}}
\end{aligned}
$$

**核心直觉**：伴随状态 $g_t$ 是「Q 值对中间噪声动作的梯度」，匹配损失让 `actor_fast` 的速度修正项与 $g_t$ 对齐，从而在训练中内化 Q 偏好，避免推理时的额外计算开销。