---
title: "3. 网络、更新与工程优化"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "FlashSAC 网络、更新与工程优化。"
summary: "FlashSAC 网络、更新与工程优化。"
tags: [FlashSAC, RL, robots]
categories: [docs FlashSAC]
series: [flashsac-docs]
weight: 3
series_weight: 3
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 3. 网络、更新与工程优化

[上一章：算法](02-algorithm.md) · [返回索引](README.md) · [下一章：训练与数据](04-training-and-data.md)

## 3.1 默认网络和张量形状

令 batch 为 $B$、actor observation 维为 $O_a$、critic observation 为 $O_c$、动作维为 $A$、actor hidden 为 128、critic hidden 为 256、bins 为 101。

```text
Actor [B,Oa]
  UnitBatchNorm(Oa) → UnitLinear(Oa,128)
  → 2 × [Linear 128→512, BN, ReLU, Linear 512→128, BN, ReLU, residual]
  → RMSNorm(128)
  → mean head + std head [B,A]
  → rsample, tanh → action [B,A], log_prob [B]

Double Critic observation [B,Oc] + action [B,A]
  concat → expand [2,B,Oc+A]
  Ensemble BN + Linear → [2,B,256]
  → 2 × ensemble residual block (expansion 4)
  → Ensemble RMSNorm
  → logits/log-probs [2,B,101]
  → expectation Q [2,B]
```

双 critic 并非 `ModuleList` 循环两次，而是 ensemble 参数 `[2,out,in]` 配合 `einsum("nbi,noi->nbo")`，减少 Python/launch 开销。

## 3.2 `layer.py`：每个层的完整行为

### 单网络层

- `UnitLinear.__init__`：无 bias 的 `nn.Linear`，正交初始化；bias 由输出 head 单独持有，普通 residual 层完全无 bias。
- `UnitLinear.forward`：标准线性变换。
- `UnitLinear.normalize_parameters`：把每个输出神经元的输入权重行做 L2 单位化。
- `UnitBatchNorm.__init__`：显式 affine weight/bias 与 running mean/var，默认 momentum 0.01。
- `UnitBatchNorm.forward(x, training)`：不依赖 module `.train()` 状态，而由调用者显式传 `training`。训练使用 batch stats 并更新 running stats；推理使用 running stats。
- `UnitBatchNorm.normalize_parameters`：把拼接 affine 向量 `(scale,bias)` 的总平方和投影到维数 $d$，即范数 $\sqrt d$。
- `UnitRMSNorm.forward`：按最后一维 RMS 归一化但不去均值；`normalize_parameters` 把 scale 范数投影至 $\sqrt d$。
- `FlashSACEmbedder`：先 BN 原始输入，再单位线性投影。BN 对 replay 状态分布的尺度漂移做自适应。
- `FlashSACBlock`：扩张 4 倍的两层 residual MLP；每个线性后 BN+ReLU，第二次 ReLU 在 residual 相加之前。
- `NormalTanhPolicy.get_mean_and_std`：两个独立 head；用有界 tanh 映射产生 log-std，避免直接 clamp 的零梯度边缘。
- `NormalTanhPolicy.forward`：`Normal.rsample()`、tanh、稳定 Jacobian 修正，返回动作和每样本各 action 维求和后的 log-prob。

### ensemble 对应层

- `EnsembleUnitLinear`：为 N 个网络保存 N 组权重，正交初始化、单位行投影。
- `EnsembleUnitBatchNorm`：沿 batch 维 1 分别统计每个 critic；训练方差用 population variance，写 running variance 时乘 $B/(B-1)$ 做无偏修正。`B=1` 会除零，因此训练 batch 不能为 1。
- `EnsembleUnitRMSNorm`：手写最后维 RMS，保持 ensemble 维。
- `EnsembleFlashSACEmbedder/Block`：与单网络结构相同但所有运算保留 `[N,B,D]`。
- `EnsembleCategoricalValue.forward`：head logits → `log_softmax` → 概率与注册 buffer `bin_values` 的期望；info 保留 log-prob 给交叉熵。

### 单位范数为何有用

对 scale-invariant 层，参数范数增长会使同样的原始更新对应更小的方向变化，有效学习率近似

$$
\eta_{eff}\propto\eta\frac{\|g\|}{\|w\|}.
$$

每次 optimizer step 后投影 $w\leftarrow w/\|w\|$ 避免范数无界漂移，使不同深度/UTD 的学习动力学更一致。它不是 PyTorch 的 `weight_norm` 参数化，而是硬投影；因此 optimizer 的 Adam moments 未同步投影，下一步仍携带历史动量。

## 3.3 `network.py`：模型组合

- `FlashSACActor.get_mean_and_std` 用于环境交互，可绕过分布对象和 log-prob 计算；`forward` 用于训练重参数化采样。
- `FlashSACDoubleCritic.forward` 拼接 observation/action、增加并广播 ensemble 维，再执行融合网络。
- `FlashSACTemperature` 只含 `log_temp`，forward 返回指数。初始值必须大于 0。

非对称观测时，环境对外 observation 是 `[actor_obs, critic_only_obs]` 拼接。actor 只切前 `actor_observation_dim` 个特征，critic 看完整输入。这个顺序是环境 wrapper 与 agent 的隐式契约。

## 3.4 `Network` 容器

`agents/utils/network.py::Network` 将 module、optimizer、LR scheduler、编译、单位范数和 EMA 封装在一起：

- 构造时可对 `forward` 调用 `torch.compile`；仍保留原 `network` 引用以枚举模块。
- 预先收集所有带 `normalize_parameters` 的子模块，形成可编译的投影闭包。
- target 构造时固定 source/target parameter list，用 `torch._foreach_lerp_` 融合 EMA。
- `__call__` 转发 forward；`apply(method,...)` 调用包装 module 的命名方法，并检查名字/可调用性。
- `save/load` 覆盖 module、optimizer、scheduler 和容器 `update_step`，支持按 `param_key` 只加载部分参数。

注意 `normalize_parameters()` 在未启用相应能力时 assert；只有 actor/critic/target 会调用。EMA 只迭代 `parameters()`，BatchNorm running buffers 不在 EMA 内。

## 3.5 初始化：`_init_flashsac_networks`

1. 创建共享 warmup-cosine 值函数；actor、critic、temperature 各有独立 `LambdaLR` 状态。
2. CUDA 可用时创建 fused Adam；CPU 使用普通 Adam。
3. actor 和 critic 启用 compile/单位投影；actor 的 `get_mean_and_std` 另行编译，因为编译 forward 不会自动覆盖外部直接调用的方法。
4. target critic 从 online state dict 深拷贝初值，没有 optimizer/scheduler，并连接 EMA source。
5. temperature 不做单位范数。
6. 初始化结束立即投影三个网络参数。

调度为

$$
lr(t)=
\begin{cases}
l_0+(l_p-l_0)t/T_w,&t<T_w\\
l_e+\frac{l_p-l_e}{2}\left(1+\cos\pi\frac{t-T_w}{T_d-T_w}\right),&T_w\le t<T_d\\
l_e,&t\ge T_d.
\end{cases}
$$

默认 warmup rate 为 $10^{-6}$，百万次 update 时只 warmup 1 步，实质接近无 warmup；末端为峰值一半。

## 3.6 `agent.py` 生命周期函数

### 配置与构造

`FlashSACConfig` 完整承载奖励、设备、buffer、LR、actor、critic、temperature、折扣、编译、AMP 与加载选项。构造函数：

- 从 batched Gym space 的最后维得到 observation/action dim；
- 从 `env_info["actor_observation_size"]` 得 actor dim；
- 重算目标熵，覆盖 YAML 的 null；
- 将 `cuda` 规范化为 `cuda:0`，其他未知字符串都回落 CPU；
- 建网络、GradScaler、zeta CDF/状态、reward normalizer、Torch replay。

### 辅助函数

- `_build_truncated_zeta_cdf`：构造归一化 PMF 的累积和。
- `_sample_integer_from_cdf`：标量均匀数与 CDF 比较，首个满足项加一；因最后 CDF 理论为 1，总会命中。
- `_sample_flashsac_actions`：评估直接 `tanh(mean)`；训练到期才更新噪声和持续期，借 `torch.where` 保持张量控制流。
- `_resolve_compile_mode`：显式值原样返回；`auto` 在 torch ≥2.9 用 `max-autotune`，否则 `reduce-overhead`。
- `_update_networks`：按 delay 选择 actor/temp，随后总是 critic 和 EMA，合并 metric 字典。

### 对外方法

- `sample_actions`：读取上一 transition 的 `next_observation`，处理 asymmetric slice，转 float32/device，无梯度采样，再回 CPU NumPy。
- `process_transition`：先入 replay，再以原始单步 reward 更新归一化统计。
- `can_start_training`：replay 达 `buffer_min_length`。
- `update`：采样、异步搬 device、构造 actor observation 字段、缩放 reward、更新网络、递增 agent step，将标量 tensor 转 Python float。嵌套 dict metric 被忽略。
- `save/load`：分别处理四个网络、reward normalizer、agent update step 与 GradScaler；是否恢复 optimizer/reward stats 由配置决定。
- `save_replay_buffer/load_replay_buffer`：固定文件名 `replay_buffer.pt`。
- `get_metrics`：当前为空。

## 3.7 `update.py` 逐函数

- `add_prefix_to_keys`：统一生成 `actor/*`、`critic/*`、`temperature/*` 日志名。
- `_select_min_q_log_probs`：`argmin` 得每样本 critic 索引，再 `gather` 整个 bins 轴。
- `_compute_categorical_td_target`：执行第 2 章的 C51 投影；`scatter_add_` 允许多个源 atom 落到同一目标 bin。
- `update_actor`：current/next actor observation 拼接做一次 forward，只取 current 半段 loss；冻结 critic 参数；可选 BC；AMP/普通 backward；scheduler；最后投影参数。
- `update_critic`：target 区域无梯度；当前和 next 各自拼接成一次 target critic forward，再对 online critic 也拼接一次，loss 只取 current 半段预测；AMP、scheduler、投影。
- `update_target_network`：无梯度 foreach EMA。
- `update_temperature`：基于 actor 汇总 entropy 更新 alpha 并推进独立 scheduler。

拼 batch 的意图也影响 BatchNorm：actor update 的 BN 同时看到 replay 的 current/next 状态；critic BN 同时看到 replay action 与 policy next action，缓和 train/evaluation distribution mismatch。

## 3.8 AMP、compile、TF32 与数据移动

入口在 CUDA 上开启 cuDNN benchmark、TF32 matmul/cuDNN 和 `float32_matmul_precision("high")`。算法 loss 处使用 `autocast(float16)`，同一 GradScaler 依次服务 actor 和 critic；各自 update scaler。temperature 在 autocast 外用 float32。

`torch.compile` 覆盖网络、参数投影、EMA、zeta helper 和 categorical target helper。优势是融合小算子和降低 Python overhead；首轮有编译成本，动态 shape/控制流可能触发重编译。配置根据 torch 版本选择 mode，是仓库针对已观察性能回退的经验性规则。

CPU buffer 在 CUDA 可用时申请 pinned memory；batch `.to(device, non_blocking=True)` 允许异步 H2D。GPU buffer 直接设备内采样。环境动作最终仍 `.cpu().numpy()`，因为统一 vector API 对外采用 NumPy；原生 Torch 环境 wrapper 随后再转回 Torch，这是统一性换来的拷贝成本。

## 3.9 通用辅助模块

### 调度器

- `cyclic_exponential_decay_scheduler`：在 log space 从 initial 到 final，每个 period 重新开始；`reverse` 对补值调度。
- `warmup_cosine_decay_scheduler`：当前主路径使用。
- `linear_decay_scheduler`：线性插值并封顶 step。
- `constant_value_scheduler`：恒定值闭包。

### pytree 与诊断指标

`tree_map/tree_leaves/tree_filter` 是 PyTorch 数据结构版 JAX pytree 辅助。`metric.py` 提供但默认未接线：

- 字典 flatten/prefix/sum；参数范数 `get_pnorm`、梯度范数 `get_gnorm`、二者比值得 effective LR；
- scale 参数均值/方差、kernel+bias 聚合、参数计数；
- dormant/zero activation 比例；
- 五种表示 rank：effective、PCA approximate、srank、feature rank、matrix rank；
- feature norm；DR3 相邻特征点积；末层名字选择。

这些函数明显保留了早期 JAX/Flax 命名假设（如 `kernel`、`scaler`、actor 返回 distribution）；`get_critic_featdot` 与当前 FlashSAC forward 签名并不兼容，不能直接开启。完整函数清单见 [API 参考](06-api-reference.md)。

## 3.10 最小网络运行示例

```python
import torch
from flash_rl.agents.flashSAC.network import FlashSACActor, FlashSACDoubleCritic

B, obs_dim, act_dim = 8, 24, 6
actor = FlashSACActor(2, obs_dim, 128, act_dim)
critic = FlashSACDoubleCritic(2, obs_dim + act_dim, 256, 101, -5.0, 5.0)

obs = torch.randn(B, obs_dim)
action, actor_info = actor(obs, training=True)
q, critic_info = critic(obs, action, training=True)
assert action.shape == (B, act_dim)
assert actor_info["log_prob"].shape == (B,)
assert q.shape == (2, B)
assert critic_info["log_prob"].shape == (2, B, 101)
print(q.mean().item())
```

