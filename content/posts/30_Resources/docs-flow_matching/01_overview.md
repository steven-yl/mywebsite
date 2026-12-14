---
title: "总体架构与阅读地图"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "docs-flow_matching 总体架构与阅读地图。"
summary: "docs-flow_matching 总体架构与阅读地图。"
tags: [flow matching, tutorial]
categories: [docs flow_matching]
series: [flow-matching-docs]
weight: 1
series_weight: 1
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 总体架构与阅读地图

> [返回文档索引](README.md)

## 本章索引

1. 项目目标与边界
2. 知识结构
3. 代码结构与依赖方向
4. 连续、离散、流形三条主线
5. 训练、生成、似然调用链
6. 方案优缺点与适用场景
7. 工程约束和已知边界

## 1. 项目目标与边界

`flow_matching` 是基于 PyTorch 的 Flow Matching 教学与研究代码库，同时提供可安装的核心包和图像/文本端到端示例。核心包只依赖 `numpy`、`torch`、`torchdiffeq`，支持 Python 3.9 及以上、PyTorch 2.1 及以上。

项目解决三个层次的问题：

1. **如何定义从源分布到目标分布的路径**：`flow_matching.path` 定义连续仿射路径、离散混合路径和流形测地线路径。
2. **如何学习路径对应的动力学**：连续模型回归速度，离散模型预测终点后验；`flow_matching.loss` 提供离散广义 KL，连续示例直接使用 MSE。
3. **如何生成或评估样本**：`flow_matching.solver` 提供欧氏 ODE、离散 CTMC Euler 模拟和带投影的黎曼 ODE，并可通过连续 ODE 计算对数似然。

它刻意不负责通用数据集注册、模型 zoo、实验追踪和部署。图像、文本目录中的这些能力属于示例工程，不是稳定核心 API。

## 2. 知识结构

```text
概率建模
├── 连续状态空间
│   ├── 连续性方程与 CNF
│   ├── 条件 Flow Matching
│   ├── 仿射概率路径与调度器
│   ├── 速度 / x1 / epsilon 参数化
│   └── ODE 采样与似然
├── 离散状态空间
│   ├── 因子化混合概率路径
│   ├── x1 后验预测
│   ├── 广义 KL / 交叉熵
│   └── 连续时间马尔可夫链采样
└── 非欧几何
    ├── exp/log map 与测地线
    ├── 切空间速度
    └── 投影 Euler / midpoint / RK4

工程实现
├── 核心抽象：ProbPath、Scheduler、Solver、ModelWrapper、Manifold
├── 图像：UNet、EMA、CFG、FID、DDP、Submitit
├── 文本：DDiT、RoPE、Hugging Face 数据、DDP、ELBO/PPL
└── Notebook：二维连续、离散、流形、最大似然和独立实现
```

核心思想是把“路径”和“模型”解耦。路径给出训练时可采样的条件随机变量及监督信号，模型只学习给定 `(x_t,t)` 的条件期望；采样器随后只依赖模型给出的边缘动力学，不再需要成对的 `(x_0,x_1)`。

## 3. 代码结构与依赖方向

| 目录 | 主题 | 主要输入 | 主要输出 | 依赖方向 |
|---|---|---|---|---|
| `flow_matching/path` | 概率路径 | `x_0,x_1,t` | `x_t` 与监督目标 | 依赖 scheduler、manifold、utils |
| `flow_matching/path/scheduler` | 时间参数化 | `t` | `alpha,sigma` 及导数 | 最底层数学组件 |
| `flow_matching/loss` | 离散训练目标 | logits、`x_1,x_t,t` | 标量或逐位置损失 | 依赖离散 path |
| `flow_matching/solver` | 生成和似然 | 初态、模型、时间网格 | 末态/轨迹/似然 | 依赖 path、utils、torchdiffeq |
| `flow_matching/utils` | 广播、自动微分、包装器 | Tensor/Module | 通用辅助结果 | 被所有上层复用 |
| `flow_matching/utils/manifolds` | 几何原语 | 点、切向量 | exp/log/projection | 被 geodesic path 与 solver 复用 |
| `examples/image` | 图像训练系统 | CIFAR-10/ImageNet | 图像模型、FID、快照 | 组合连续或离散核心 API |
| `examples/text` | 文本训练系统 | FineWeb-EDU/WikiText | 文本模型、PPL、ELBO | 组合离散核心 API |

依赖大致单向：

```text
Scheduler ──> Path ──> Loss
     │          │
     └──────────┼────> Solver <── ModelWrapper <── 用户模型
                │
Manifold ───────┴────> GeodesicPath / RiemannianSolver

核心包 <── examples/image
核心包 <── examples/text
```

这种分层的优点是路径、模型和求解器可以独立替换；代价是调用方必须自己保证模型输出语义一致，例如 `ODESolver` 需要速度，`MixtureDiscreteEulerSolver` 需要已经归一化的后验概率，而不是 logits。

## 4. 三条技术主线

### 4.1 连续欧氏 Flow Matching

训练阶段：

```text
x1 ~ data, x0 ~ source, t ~ U(0,1)
              │
              v
AffineProbPath.sample
  xt = sigma(t)x0 + alpha(t)x1
  target = sigma'(t)x0 + alpha'(t)x1
              │
              v
MSE(v_theta(xt,t), target)
```

生成阶段从 `x_0 ~ p_0` 解常微分方程

$$
\frac{dX_t}{dt}=v_\theta(X_t,t), \qquad X_0\sim p_0.
$$

优点是训练不需要在网络内部求解 ODE，目标简单且可扩展；缺点是生成仍需多次网络评估，质量和速度依赖路径曲率与数值求解器。

### 4.2 离散 Flow Matching

每个离散坐标在时间 `t` 以概率 `1-kappa_t` 保持源 token，以概率 `kappa_t` 取目标 token。模型预测

$$
p_\theta(X_1^i\mid X_t,t),
$$

求解器把后验转成连续时间跳跃率并模拟 CTMC。训练可选普通交叉熵或 `MixturePathGeneralizedKL`。

优点是直接工作在 token/像素类别空间，无量化后处理和连续松弛；缺点是采样需要大量小步，概率精度和接近 `t=1` 的奇异跳跃系数需要额外注意。

### 4.3 黎曼 Flow Matching

若数据天然位于球面、周期环面等流形，欧氏直线可能离开合法空间。`GeodesicProbPath` 用 `logmap` 找到起点切向量，再用 `expmap` 沿测地线插值；`RiemannianODESolver` 每步投影点和速度。

优点是尊重几何约束；缺点是需要流形特定的 exp/log/projection，实现目前只覆盖欧氏空间、单位球面和平坦环面，且固定步长积分没有自适应误差控制。

## 5. 端到端调用链

### 5.1 连续训练

```python
import torch
from flow_matching.path import CondOTProbPath

path = CondOTProbPath()
model = torch.nn.Sequential(
    torch.nn.Linear(3, 64), torch.nn.SiLU(), torch.nn.Linear(64, 2)
)

x_1 = torch.randn(32, 2)
x_0 = torch.randn_like(x_1)
t = torch.rand(32)
sample = path.sample(x_0=x_0, x_1=x_1, t=t)
model_input = torch.cat([sample.x_t, t[:, None]], dim=1)
loss = torch.nn.functional.mse_loss(model(model_input), sample.dx_t)
loss.backward()
```

`CondOTProbPath` 只生成数据，不持有模型；因此同一路径可以配 MLP、UNet、Transformer 或其他时变向量场。

### 5.2 连续采样

```python
import torch
from flow_matching.solver import ODESolver
from flow_matching.utils import ModelWrapper

class Velocity(ModelWrapper):
    def __init__(self):
        super().__init__(model=None)

    def forward(self, x, t, **extras):
        return torch.ones_like(x) * (3 * t**2)

result = ODESolver(Velocity()).sample(
    x_init=torch.zeros(4, 2),
    step_size=1e-2,
    method="euler",
    time_grid=torch.tensor([0.0, 1.0]),
)
assert torch.allclose(result, torch.ones_like(result), atol=2e-2)
```

### 5.3 离散训练与采样

```text
source_distribution.sample_like(x1)
        │
MixtureDiscreteProbPath.sample -> xt
        │
Transformer/DiscreteUNet -> logits of p(x1 | xt,t)
        │
CrossEntropy or GeneralizedKL

生成：softmax(logits) -> MixtureDiscreteEulerSolver -> token/image
```

图像示例使用 256 作为 mask token，词表大小为 257；文本示例中 mask token 等于 GPT-2 的原词表大小，只有 mask 源分布才额外增加一个类别。

### 5.4 似然

`ODESolver.compute_likelihood` 从数据端 `t=1` 反向积分至源端 `t=0`，同时积分速度场散度。最后组合源分布对数密度和 log-Jacobian：

$$
\log p_1(x_1)=\log p_0(x_0)+\int_0^1-\nabla\cdot v_t(X_t)\,dt.
$$

代码按反向时间积分 `(v, div v)`，因此返回表达式表现为 `source_log_p + log_det[-1]`；符号由时间网格方向共同决定，详见第 3 章。

## 6. 方案对比

| 方案 | 模型输出 | 典型损失 | 采样器 | 优点 | 局限 | 适用场景 |
|---|---|---|---|---|---|---|
| 连续仿射 FM | 速度 `v` | MSE | `ODESolver` | 简洁、训练稳定、模型通用 | ODE NFE 成本；端点参数转换会奇异 | 图像、连续特征、CNF |
| 离散混合 FM | `p(x_1|x_t)` | CE / 广义 KL | 离散 CTMC Euler | 原生 token 空间；无需连续解码 | 步数高；概率数值精度敏感 | 文本、离散像素、类别结构 |
| 流形 FM | 切空间速度 | MSE | `RiemannianODESolver` | 保持几何约束 | 需定制流形；固定步长 | 方向、角度、球面/周期数据 |
| CNF 最大似然 | 速度 + 散度 | NLL | `compute_likelihood` | 可直接优化精确密度 | 训练需 ODE 与散度，昂贵 | 低维密度估计、似然研究 |

### 调度器对比

| Scheduler | `alpha_t` | `sigma_t` | 特征 | 典型用途 |
|---|---:|---:|---|---|
| `CondOTScheduler` | `t` | `1-t` | 直线、常速度条件路径 | 默认连续 FM；线性离散路径 |
| `PolynomialConvexScheduler(n)` | `t^n` | `1-t^n` | 控制早/晚期翻转密度 | 离散 FM，图像示例用 `n=3` |
| `VPScheduler` | VP 指数形式 | `sqrt(1-alpha^2)` | 对应线性 beta 扩散日程的反向参数化 | 与扩散 VP 路径对接 |
| `LinearVPScheduler` | `t` | `sqrt(1-t^2)` | 简单方差保持 | 教学、消融 |
| `CosineScheduler` | `sin(pi t/2)` | `cos(pi t/2)` | 平滑旋转、方差保持 | 采样调度转换、消融 |

## 7. 工程约束与边界

1. `ProbPath.assert_sample_shape` 只检查 `t` 为一维且 batch 对齐，不检查 `x_0` 与 `x_1` 的其余维度、dtype、device 或 `t∈[0,1]`。
2. 仿射参数化转换方法没有统一扩维；当 `t` 是 `[B]` 而 `x_t` 是 `[B,C,H,W]` 时，调用方通常要先把 scheduler 输出扩成同形或传入可广播的 `t`。`sample` 内部则已使用 `expand_tensor_like`。
3. `target_to_velocity` 在 `sigma_t=0`、`epsilon_to_velocity` 在 `alpha_t=0` 等端点存在除零；训练/推理应避开对应端点或使用数学上可约简的特例。
4. 离散求解器要求模型返回概率。文本和图像示例都用 `ModelWrapper` 显式 `softmax`；直接传 logits 会使 `torch.multinomial` 和跳跃率语义错误。
5. `RiemannianODESolver` 会排序 `time_grid`，所以不支持像欧氏 `ODESolver` 那样用降序网格反向积分。
6. 球面 `dist` 直接 `acos(inner)`，未把内积 clamp 到 `[-1,1]`；浮点误差可能导致 NaN。`projx` 对零向量同样无保护。
7. 图像与文本示例针对 GPU/DDP 编写，包含 CUDA AMP、NCCL、Hugging Face 下载、FID 和 W&B 等额外依赖，不属于 `setup.py` 的核心安装依赖。
8. 仓库许可证为 CC BY-NC；`setup.py` classifier 中仍写有 MIT classifier，与根许可证文字不一致，发布或商用前应以 `LICENSE` 为准并做法律复核。

## 8. 章节关系

- 本章回答“系统由什么组成、如何组合”。
- [第 2 章](02_paths_and_losses.md)回答“训练目标和路径公式为什么成立”。
- [第 3 章](03_solvers_and_manifolds.md)回答“模型学完后如何积分、采样和算似然”。
- [第 4 章](04_examples.md)回答“真实图像/文本工程如何调用核心层”。
- [第 5 章](05_api_reference.md)用于逐项核对所有实现是否被覆盖。

