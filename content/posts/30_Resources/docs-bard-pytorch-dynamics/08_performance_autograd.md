---
title: "8. 性能优化、Triton 与 Autograd"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard 性能优化、Triton 与 Autograd 支持。"
summary: "bard 性能优化、Triton 与 Autograd 支持。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 8
series_weight: 8
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 8. 性能优化、Triton 与 Autograd

---

## 目录

1. [性能问题从何而来](#1-性能问题从何而来)
2. [四条系统级优化（论文）](#2-四条系统级优化论文)
3. [torch.compile 现状与建议](#3-torchcompile-现状与建议)
4. [Triton：fused_xtmx_add](#4-tritonfused_xtmx_add)
5. [Autograd 支持矩阵](#5-autograd-支持矩阵)
6. [内存布局](#6-内存布局)
7. [基准结论摘要](#7-基准结论摘要)
8. [实践配方](#8-实践配方)
9. [延伸阅读](#9-延伸阅读)

---

## 1. 性能问题从何而来

Featherstone 递归在算法上是 $O(n)$，但在 GPU 上：

1. **深度串行** 限制占用率；
2. **大量小矩阵**（$4\times4$, $6\times6$）导致 kernel 启动开销 ≫ 算术；
3. **重复遍历**：同一步既要 FK 又要 RNEA 时，朴素实现会把树走多遍；
4. **逐环境循环**（Pinocchio-in-PyTorch）引入 CPU 同步与 H2D/D2H。

bard 针对 1–3 做结构优化，针对 4 用 batch-first 张量一次算完 $B$ 个环境。

---

## 2. 四条系统级优化（论文）

| # | 技术 | 主要受益算法 |
|---|------|----------------|
| 1 | 分层惰性缓存 | 任意子集调用 |
| 2 | Rodrigues 无 matmul 关节变换 | 全部依赖 $T_{\mathrm{pc}}$ 的路径 |
| 3 | 树深度层级并行 | 速度/加速度前向 |
| 4 | 雅可比列直接构造 | Jacobian |

细节见 [04](04_kinematics.md)。另：**预分配 Data**、**连续 `Xup_T`**、**内联空间叉积**（v0.4.2）减少分配与带宽浪费。

---

## 3. torch.compile 现状与建议

### 3.1 当前源码行为（以 `Model._setup_callables` 为准）

`enable_compilation(True)` 时 **会 compile**：

- `_update_kinematics_impl`
- `_fk_impl`
- `_jacobian_impl` / `_jacobian_standalone_impl`
- `_spatial_acceleration_impl`

**不会 compile**：

- `_rnea_impl` / `_crba_impl` / `_aba_impl`

（changelog v0.4.3 曾描述对 CRBA/ABA 开启 compile 的实验性收益；若你本地分支与文档不一致，以 `_setup_callables` 为准。）

### 3.2 为何动力学难 compile

树循环 + 极小 $6\times6$ 乘积：Triton 自动融合可能造成 **寄存器溢出**。论文报告在 L4 等带宽较小的 GPU 上，对动力学开 `torch.compile` 甚至可能 **慢于** eager，而 H200 上收益有限。运动学则以 elementwise Rodrigues 为主，compile 融合收益稳定。

### 3.3 建议

| 工作负载 | 建议 |
|----------|------|
| 大量 FK/J | `model.enable_compilation(True)` |
| 大量 RNEA/CRBA/ABA | eager；CUDA 上保留 Triton |
| 混合 | 可 compile；动力学仍走 eager callable |
| 首次调用 | 预热若干 step，摊销编译时间 |

```python
model = bard.build_model_from_urdf("robot.urdf")
model.to(dtype=torch.float32, device="cuda")
model.enable_compilation(True)
data = bard.create_data(model, max_batch_size=4096)
# warmup
for _ in range(3):
    bard.update_kinematics(model, data, q, qd)
```

---

## 4. Triton：fused_xtmx_add

**文件**：`bard/core/triton_kernels.py`

### 4.1 问题

CRBA/ABA 反复执行：

$$
\mathrm{Out} \mathrel{+}= X^\top M X,\quad X,M\in\mathbb{R}^{6\times6}.
$$

两次 `bmm` = 两次启动 + 中间写全局内存。

### 4.2 内核

`_fused_xtmx_add_kernel`：按 batch 分块（`BLOCK_B=128`），对每个 6×6 **行展开** 完成双乘积并累加到 `Out`，中间量留在寄存器。

### 4.3 包装 `fused_xtmx_add(Xt, M, X, out)`

- 无 Triton 或非 CUDA → `out += Xt @ M @ X`
- 有 Triton 且 CUDA → 启动融合核

**仅在无 autograd 的 eager 路径**使用（需要梯度时走可微的 PyTorch 算子）。

`HAS_TRITON`：导入成功标志；Model 侧用其门控。

---

## 5. Autograd 支持矩阵

| 目标梯度 | 路径 | 状态 |
|----------|------|------|
| $\partial M / \partial q$ | `update_kinematics(q)` → `crba()` | ✅ |
| $\partial \ddot q / \partial \tau$ | `aba(tau)` | ✅ |
| $\partial \tau / \partial \ddot q$ | `rnea(qdd)` | ✅ |
| $\partial(\mathrm{ABA})/\partial q$ | — | ❌ 尚未支持 |
| $\partial(\mathrm{RNEA})/\partial q$ | — | ❌ 尚未支持 |

### 机制

- `q`/`qd` 需梯度 → `update_kinematics` **functional**（无原地 scatter）
- `qdd`/`tau` 需梯度 → RNEA/ABA/CRBA 对中间缓冲 **新分配** / list 累加
- 代价：比原地 RL 推理路径慢，但可进入 PyTorch 反传

### 示例：系统辨识式梯度

```python
from pathlib import Path
import torch
import bard

model = bard.build_model_from_urdf(Path("examples/simple_arm.urdf")).to(dtype=torch.float64)
data = bard.create_data(model, max_batch_size=4)

q = torch.randn(2, model.nq, dtype=torch.float64, requires_grad=True)
bard.update_kinematics(model, data, q)
M = bard.crba(model, data)
loss = (M ** 2).sum()
loss.backward()
print(q.grad.shape)  # (2, nq)
```

论文中在 7-DoF 臂上用梯度做质量辨识，5% 力矩噪声下质量平均误差约 1.24%。

---

## 6. 内存布局

- **Batch-first**：`(B, n_nodes, …)`，利于合并访问。
- `Xup` 与 `Xup_T` **各存一份连续张量**，避免 `.transpose` 非连续视图在反向传播/动力学中惩罚缓存。
- `max_batch_size` 在 `create_data` 时固定；RL 中取环境数上界（如 4096）。

---

## 7. 基准结论摘要

（来源：README / arXiv:2605.31481，H200，B=4096，相对 Pinocchio PyTorch 封装串行）

| 算法 | 数量级加速 |
|------|------------|
| FK | 最高约 **64×** |
| Jacobian | 最高约 **63×** |
| RNEA / CRBA / ABA | 约 **3×–10×**（随机型与硬件而变） |

Isaac Lab AMP、11-DoF 脊柱四足、4096 环境：相对 Pinocchio **8.5×**，相对 ADAM **2.0×**（论文 §4.4）。

数值：float64 下 FK/J 近机器精度；RNEA/CRBA $\lesssim 10^{-13}$；ABA 可到 $10^{-10}$ 量级最大绝对误差（五机型表）。

---

## 8. 实践配方

**RL 内环（无梯度）**

```text
float32 + CUDA
create_data(B_env)
可选 compile（若 FK/J 多）
每步: update_kinematics → 需要的算子
```

**可微辨识 / 物理损失**

```text
float64（调试用）或 float32
requires_grad 的张量
接受 functional 路径开销
勿对同一 step 混用会破坏缓冲语义的并发 Data 写入
```

**公平计时**：端到端应包含 `update_kinematics`（changelog：benchmark 已按此对齐 ADAM 自包含调用）。

---

## 9. 延伸阅读

- 论文 §3.5、§4.2、附录 compile 分析 — https://arxiv.org/abs/2605.31481
- PyTorch `torch.compile`：https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html
- Triton：https://triton-lang.org/
- ADAM：https://github.com/ami-iit/adam
- GRiD（解析 GPU 梯度对照）：相关论文/代码可检索 “GRiD GPU rigid body dynamics”
