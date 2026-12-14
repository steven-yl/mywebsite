---
title: "2. FlashSAC 算法原理与推导"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "FlashSAC 算法原理与推导。"
summary: "FlashSAC 算法原理与推导。"
tags: [FlashSAC, RL, robots]
categories: [docs FlashSAC]
series: [flashsac-docs]
weight: 2
series_weight: 2
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 2. FlashSAC 算法原理与推导

[上一章：总览](01-overview.md) · [返回索引](README.md) · [下一章：实现](03-implementation.md)

## 2.1 问题定义：连续控制 MDP

把任务写成 MDP $\mathcal M=(\mathcal S,\mathcal A,P,r,\gamma)$。状态/观测为 $s_t$，有界连续动作为 $a_t$，转移来自 $P(s_{t+1}|s_t,a_t)$，折扣回报为

$$
G_t=\sum_{k=0}^{\infty}\gamma^k r_{t+k},\qquad 0\le \gamma<1.
$$

FlashSAC 是 off-policy：环境行为分布产生的数据进入 replay，训练批次不必来自当前策略。因此可以复用昂贵机器人交互，但分布漂移也要求 critic、归一化和目标构造更稳定。

## 2.2 最大熵目标与 soft Bellman 方程

SAC 不只最大化奖励，还鼓励策略熵：

$$
J(\pi)=\mathbb E_{\tau\sim\pi}\left[\sum_t\gamma^t
\left(r_t+\alpha\mathcal H(\pi(\cdot|s_t))\right)\right],
\quad \mathcal H=-\mathbb E_{a\sim\pi}\log\pi(a|s).
$$

$\alpha>0$ 是温度：大时更随机，小时时更趋向贪心。soft state value 和 Q 的关系为

$$
V(s')=\mathbb E_{a'\sim\pi}\left[Q(s',a')-\alpha\log\pi(a'|s')\right],
$$

$$
Q(s,a)=r(s,a)+\gamma\mathbb E_{s'}V(s').
$$

注意代码中的 `next_actor_entropy = alpha * next_actor_log_probs` 数值通常为负；目标写成 `bin_values - actor_entropy`，等价于 $z-\alpha\log\pi$，即给低概率动作正的熵奖励。

## 2.3 tanh-squashed Gaussian 策略

actor 输出未压缩高斯参数

$$
\mu_\theta(s),\quad
\log\sigma_\theta(s)=l_{min}+\frac{l_{max}-l_{min}}2(1+\tanh u_\theta(s)),
$$

默认 $l_{min}=-10,l_{max}=2$。采样采用重参数化：

$$
\epsilon\sim\mathcal N(0,I),\quad x=\mu+\sigma\odot\epsilon,
\quad a=\tanh x.
$$

重参数化使动作对 $\theta$ 可微。变量变换后的 log-density 是

$$
\log\pi(a|s)=\sum_i\left[\log\mathcal N(x_i;\mu_i,\sigma_i)
-\log(1-\tanh^2 x_i)\right].
$$

直接算 $\log(1-\tanh^2x)$ 在饱和区会下溢；代码使用恒等式

$$
\log(1-\tanh^2x)=2\left(\log2-x-\operatorname{softplus}(-2x)\right).
$$

训练更新里的 `NormalTanhPolicy.forward()` 每次独立采样；与环境交互时则调用均值/方差后叠加第 2.9 节的重复噪声。评估令 temperature 参数为 0，使用 $\tanh\mu$。这里 action temperature 只是采样开关/尺度，不等同于可学习 SAC 温度 $\alpha$。

## 2.4 actor 目标与可选行为克隆项

代码最小化

$$
\mathcal L_\pi(\theta)=
\mathbb E_{s\sim\mathcal D,\epsilon}
\left[\alpha\log\pi_\theta(a|s)-\min_{i=1,2}Q_{\phi_i}(s,a)\right].
$$

使用较小 Q 是 clipped double-Q：若单个 estimator 有乐观误差，取最小值可抑制过估计。actor 反向时临时 `critic.network.requires_grad_(False)`：仍需对动作求 $\partial Q/\partial a$，但不累积 critic 参数梯度。

若 `actor_bc_alpha > 0`，再加

$$
\lambda\,\overline{|Q|}\,
\mathbb E\|\pi_\theta(s)-a_\mathcal D\|_2^2,
$$

其中 $\overline{|Q|}$ stop-gradient，用 Q 尺度调节 BC。默认系数 0，所以这不是默认 FlashSAC 的有效组件，更适合离线数据或希望限制策略偏离 replay 行为的设置。

## 2.5 自动温度

配置先从目标高斯标准差推目标熵：动作维数为 $d$ 时，

$$
\mathcal H_{target}=\frac d2\log(2\pi e\sigma_{target}^2).
$$

默认 $\sigma_{target}=0.15$。实现令 $\alpha=\exp(\eta)$ 保证正数，并最小化

$$
\mathcal L_\alpha=\alpha\left(\mathcal H(\pi)-\mathcal H_{target}\right),
\quad \mathcal H(\pi)=-\mathbb E\log\pi.
$$

若当前熵高于目标，梯度下降减小 $\eta$ 与 $\alpha$，从而降低探索奖励；反之增大。因为对 $\eta$ 求导得到 $\alpha(\mathcal H-\mathcal H_t)$，极小的 alpha 会使调节变慢，这是本实现与常见 `log_alpha * (...)` 写法的差别。

## 2.6 categorical distributional critic

### 为什么不是标量 Q

critic 对每个 $(s,a)$ 输出固定 atoms

$$
z_j=V_{min}+j\Delta z,quad
\Delta z=\frac{V_{max}-V_{min}}{K-1},\quad j=0,\dots,K-1
$$

上的概率 $p_{\phi,i}(z_j|s,a)$。期望才是用于选双 Q 与 actor loss 的标量：

$$
Q_{\phi,i}(s,a)=\sum_jp_{\phi,i}(z_j|s,a)z_j.
$$

默认两个 critic、101 bins、支撑 `[-5,5]`。分类交叉熵提供有界、稠密的优化目标，并保留回报分布信息；代价是范围外目标被裁剪到边界，因此奖励归一化必须与支撑配套。

### 双 Q 的分布选择

目标网络先算两个期望 $Q_{\bar\phi,1},Q_{\bar\phi,2}$，逐样本取较小者的索引 $i^*$，随后选择**同一个 critic 的完整 log-prob 分布**：

$$
i^*=\arg\min_i Q_{\bar\phi,i}(s',a'),\qquad
p^-=p_{\bar\phi,i^*}(\cdot|s',a').
$$

不能逐 atom 取 min，那不再是归一化概率分布。

### soft n-step categorical 投影

buffer 已把 reward 聚成

$$
R_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k},
$$

所以每个 next atom 的 Bellman image 为

$$
y_j=R_t^{(n)}+\gamma^n(1-d_t)
\left(z_j-\alpha\log\pi(a'|s')\right).
$$

代码的 $d_t$ 只用 `terminated`；时间限制 `truncated` 仍允许 bootstrap。先裁剪 $\hat y_j=\operatorname{clip}(y_j,V_{min},V_{max})$，再算连续 bin 坐标

$$
b_j=\frac{\hat y_j-V_{min}}{\Delta z},\quad
l_j=\lfloor b_j\rfloor,\quad u_j=\min(l_j+1,K-1).
$$

将源概率线性分摊：

$$
m_{l_j}\mathrel{+}=p^-_j(u_j-b_j),\qquad
m_{u_j}\mathrel{+}=p^-_j(b_j-l_j).
$$

当上下标相同（最高 atom）时 `frac=0`，质量只进入 lower，不会丢失。online 双 critic 都用目标 $m$ 做交叉熵：

$$
\mathcal L_Q=-\frac1{2B}\sum_{i=1}^2\sum_{b=1}^B
\sum_{j=1}^K m_{b,j}\log p_{\phi,i}(z_j|s_b,a_b).
$$

### 可运行的投影示例

在项目环境已装 PyTorch 时，从仓库根目录运行：

```python
import torch
from flash_rl.agents.flashSAC.update import _compute_categorical_td_target

log_p = torch.log(torch.tensor([[0.2, 0.6, 0.2]]))
target = _compute_categorical_td_target(
    target_log_probs=log_p,
    reward=torch.tensor([1.0]),
    done=torch.tensor([0.0]),
    actor_entropy=torch.tensor([-0.1]),  # alpha * log pi
    gamma=0.99,
    num_bins=3,
    min_v=-2.0,
    max_v=2.0,
)
print(target, target.sum(-1))  # 概率质量仍为 1
```

## 2.7 target critic 与延迟策略更新

每次 critic 更新后做 Polyak/EMA：

$$
\bar\phi\leftarrow(1-\tau)\bar\phi+\tau\phi,
$$

默认 $\tau=0.01$。actor 与 temperature 每 `actor_update_period=2` 次 update 才更新，critic 每次更新。这样 critic 有更多机会适应数据，降低策略追逐瞬时估计误差；代价是策略响应稍慢。

更新顺序是 actor → temperature → critic → target。故同一次 critic target 使用刚更新的 actor/temperature（若该步是 actor 步），而 target critic 是更新前的版本。

## 2.8 reward normalization 与固定支撑的闭环

每个并行环境维护在线 discounted trace：

$$
G_t^{run}=r_t+\gamma(1-d_t)G_{t-1}^{run},
$$

这里 $d=terminated\lor truncated$。Welford/parallel-moments 形式在线维护其方差 $\operatorname{Var}(G^{run})$，同时保存历史最大绝对值 $G_{max}^{seen}$。奖励除数为

$$
D=\max\left(\sqrt{\operatorname{Var}(G^{run})+\epsilon},
\frac{G_{max}^{seen}}{G_{bound}}\right),\qquad \tilde r=r/D.
$$

第一项把典型 return 缩至单位尺度；第二项保证见过的最大 return 大致不超过配置 `normalized_G_max=5`。因此 critic 支撑也设成 `[-5,5]`。最大值只增不减，早期极端奖励可能永久增大除数；这换来跨任务的保守稳定性。

统计是在环境原始单步 reward 上在线更新，训练时才将 replay 中的 n-step reward 除以当前 $D$。因此旧数据会随最新全局尺度重新解释，不保存逐样本尺度。

## 2.9 截断 zeta 噪声重复探索

高频机器人每一步独立噪声会形成抖动。FlashSAC 从截断幂律分布采样保持时长 $N$：

$$
P(N=n)=\frac{n^{-\mu}}{\sum_{k=1}^{N_{max}}k^{-\mu}},
\quad n\in\{1,\ldots,N_{max}\}.
$$

默认 $\mu=2,N_{max}=16$。采样一个标准正态噪声 $\epsilon$，连续 $N$ 个控制步复用：

$$
a_t=\tanh(\mu_\theta(s_t)+\sigma_\theta(s_t)\epsilon).
$$

动作仍随状态变化，因为均值和标准差每步重算；只是随机方向在短时间内相关。幂律同时提供大量短扰动和少量长探索段。代码用 CDF inverse sampling；一个标量 $N$ 控制整个 vector-env batch，噪声张量却逐环境/动作维独立。

## 2.10 n-step、终止和截断

replay 的 deque 长度为 n。它从后向前递推 reward；一旦较早 transition done，就保留该步的 next observation 和 done 标志，后续 episode 的 reward 不会串入。写入发生在 deque 首次装满后，此后每个 vector step 写一批。

需要区分：

- `terminated=True`：MDP 内在终止，critic target 不 bootstrap；
- `truncated=True`：TimeLimit 等外因；n-step 序列在此断开，但 critic 用终止末态继续 bootstrap；
- SameStep reset 返回的新初态不能作为末态，故 `train.py` 用 `final_obs` 修正 buffer 数据。

## 2.11 完整伪代码

```text
初始化 actor θ、双 critic φ1/φ2、target φ̄←φ、log temperature η、replay D
初始化 zeta CDF、噪声 ε、reward return statistics
for interaction step t:
    若 D 未到 min_length: 从 action space 随机采样
    否则: 按 zeta duration 复用 ε，a=tanh(μθ(s)+σθ(s)ε)
    环境执行 a，取得 s', r, terminated, truncated, final_obs
    用真正 final_obs 构造 transition，做 n-step 聚合后写 D
    更新 discounted-return 统计
    按 update_counter 支持非整数 UTD:
        从 D 均匀采样 batch，按当前统计缩放 reward
        每 policy_delay 步:
            更新 actor: mean[α logπ - min(Q1,Q2)] (+ optional BC)
            更新 α，使 entropy 接近 target
        用 target 双 Q 较小分布构造 categorical n-step soft target
        以交叉熵更新两个 online critic
        所有 actor/critic 可归一化参数投影回单位/固定范数
        target critic 做 EMA
    定期评估、录像、日志和存档
```

## 2.12 何时调哪些参数

| 症状 | 首查参数/统计 | 原因 |
|---|---|---|
| critic 概率集中在边界 | `normalized_G_max`, reward stats, `critic_min/max_v` | target 被支撑裁剪 |
| 动作过抖 | `actor_noise_zeta_mu/max`、环境控制频率 | 更长重复可提高时间相关性 |
| 探索不足 | `temp_target_sigma`, `temp_initial_value` | 决定目标熵和初始 alpha |
| actor 不稳 | `actor_update_period`, tau, batch size | 减慢 actor、平滑 target |
| 高 UTD 塌陷 | 学习率、单位范数是否执行、BN batch | 表示漂移与有效学习率增大 |
| CPU 训练反而慢 | 关闭 AMP、buffer 放 CPU、batch 512 | 避免小工作负载的 GPU 同步成本 |

