---
title: "完整代码 API 清单"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "docs-flow_matching 完整代码 API 清单。"
summary: "docs-flow_matching 完整代码 API 清单。"
tags: [flow matching, tutorial]
categories: [docs flow_matching]
series: [flow-matching-docs]
weight: 5
series_weight: 5
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 完整代码 API 清单

> [返回文档索引](README.md)

本章按当前仓库逐文件列出类、函数和有行为的方法。简单 `__init__.py` 的作用是重导出符号；数据类字段也单独说明。数学推导见第 2、3 章，工程调用见第 4 章。

## 1. 核心包导出

### `flow_matching/__init__.py`

- `__version__ = "1.0.10"`：供 `setup.py` 动态读取包版本。

### `flow_matching/path/__init__.py`

导出 `ProbPath`、`AffineProbPath`、`CondOTProbPath`、`MixtureDiscreteProbPath`、`GeodesicProbPath`、`PathSample`、`DiscretePathSample`。

### `flow_matching/path/scheduler/__init__.py`

导出 `SchedulerOutput`、`Scheduler`、`ConvexScheduler`、`CondOTScheduler`、`PolynomialConvexScheduler`、`VPScheduler`、`LinearVPScheduler`、`CosineScheduler`、`ScheduleTransformedModel`。

### `flow_matching/loss/__init__.py`

导出 `MixturePathGeneralizedKL`。

### `flow_matching/solver/__init__.py`

导入并导出 `Solver`、`ODESolver`、`MixtureDiscreteEulerSolver`、`RiemannianODESolver`。`__all__` 还列出 `ModelWrapper`，但本文件没有导入该名字；因此 `from flow_matching.solver import *` 存在导出不一致风险，应从 `flow_matching.utils` 导入 `ModelWrapper`。

### `flow_matching/utils/__init__.py`

导出 `unsqueeze_to_match`、`expand_tensor_like`、`gradient`、`categorical`、`ModelWrapper`。

### `flow_matching/utils/manifolds/__init__.py`

导出 `Manifold`、`Euclidean`、`Sphere`、`FlatTorus`、`geodesic`。

## 2. `flow_matching.path`

### `path.py`

| API | 完整职责 |
|---|---|
| `ProbPath` | 概率路径抽象基类；约定从源分布 `p_0` 到目标分布 `p_1` 的训练数据接口。 |
| `ProbPath.sample(x_0,x_1,t)` | 抽象方法；子类返回连续或离散 path sample。 |
| `ProbPath.assert_sample_shape(x_0,x_1,t)` | 断言 `t.ndim==1` 且三个输入 batch size 相等。 |

### `path_sample.py`

| 数据类 | 字段 |
|---|---|
| `PathSample` | `x_1,x_0,t,x_t,dx_t`；`dx_t` 是条件速度监督。 |
| `DiscretePathSample` | `x_1,x_0,t,x_t`；离散过程用概率速度/跳跃率，不保存普通导数。 |

### `affine.py`

| API | 完整职责 |
|---|---|
| `AffineProbPath.__init__(scheduler)` | 保存任意 `Scheduler`。 |
| `sample` | 计算 `x_t=sigma*x_0+alpha*x_1` 和 `dx_t=d_sigma*x_0+d_alpha*x_1`；内部扩展 scheduler 系数。 |
| `target_to_velocity` | 由 `(x_1,x_t,t)` 求速度。 |
| `epsilon_to_velocity` | 由 `(epsilon,x_t,t)` 求速度。 |
| `velocity_to_target` | 由 `(velocity,x_t,t)` 反解 `x_1`。 |
| `epsilon_to_target` | 由 `(epsilon,x_t,t)` 反解 `x_1`。 |
| `velocity_to_epsilon` | 由 `(velocity,x_t,t)` 反解源噪声。 |
| `target_to_epsilon` | 由 `(x_1,x_t,t)` 反解源噪声。 |
| `CondOTProbPath.__init__` | 固定 `scheduler=CondOTScheduler()`。 |

### `mixture.py`

| API | 完整职责 |
|---|---|
| `MixtureDiscreteProbPath.__init__(scheduler)` | 只接受 `ConvexScheduler`，保存离散混合日程。 |
| `sample` | 每个坐标以 `sigma_t` 选择 `x_0`，否则选择 `x_1`。 |
| `posterior_to_velocity` | softmax 后验并减当前状态 one-hot，乘 `d_kappa/(1-kappa)`，得到和为零的概率速度。 |

### `geodesic.py`

| API | 完整职责 |
|---|---|
| `GeodesicProbPath.__init__(scheduler,manifold)` | 保存 convex scheduler 与流形。 |
| `sample` | 用 `geodesic` 构造每对样本的测地线，`jvp` 求时间导数，`vmap` 批处理。 |

## 3. `flow_matching.path.scheduler`

### `scheduler.py`

| API | 完整职责 |
|---|---|
| `SchedulerOutput` | 数据类：`alpha_t,sigma_t,d_alpha_t,d_sigma_t`。 |
| `Scheduler.__call__` | 抽象计算四个调度量。 |
| `Scheduler.snr_inverse` | 抽象 SNR 到时间反函数。 |
| `ConvexScheduler.__call__` | convex scheduler 的抽象调用。 |
| `ConvexScheduler.kappa_inverse` | 抽象 `kappa` 到时间反函数。 |
| `ConvexScheduler.snr_inverse` | 用 `kappa=snr/(1+snr)` 转调 `kappa_inverse`。 |
| `CondOTScheduler.__call__` | 返回 `alpha=t,sigma=1-t` 及常导数。 |
| `CondOTScheduler.kappa_inverse` | 恒等映射。 |
| `PolynomialConvexScheduler.__init__(n)` | 检查 `n` 是正数并保存。 |
| `PolynomialConvexScheduler.__call__` | 返回 `alpha=t^n,sigma=1-t^n` 及导数。 |
| `PolynomialConvexScheduler.kappa_inverse` | 返回 `kappa^(1/n)`。 |
| `VPScheduler.__init__(beta_min,beta_max)` | 保存线性 beta 日程端点。 |
| `VPScheduler.__call__` | 计算指数 VP 路径及解析导数。 |
| `VPScheduler.snr_inverse` | 从 SNR 解积分噪声 `T`，再解二次方程得到 `t`。 |
| `LinearVPScheduler.__call__` | 返回 `alpha=t,sigma=sqrt(1-t^2)` 及导数。 |
| `LinearVPScheduler.snr_inverse` | 返回 `sqrt(snr^2/(1+snr^2))`。 |
| `CosineScheduler.__call__` | 返回正弦/余弦方差保持日程及导数。 |
| `CosineScheduler.snr_inverse` | 返回 `2*atan(snr)/pi`。 |

### `schedule_transform.py`

| API | 完整职责 |
|---|---|
| `ScheduleTransformedModel.__init__` | 包装速度模型，保存原/新 scheduler，并验证原 scheduler 有可调用 `snr_inverse`。 |
| `forward` | SNR 对齐时间，计算 scale-time 变换的 `dt/dr`、`ds/dr`，在缩放状态上调用原模型并返回新速度。 |

## 4. `flow_matching.loss`

### `generalized_loss.py`

| API | 完整职责 |
|---|---|
| `MixturePathGeneralizedKL.__init__(path,reduction)` | 保存离散混合路径；调用 PyTorch `_Loss` 保存 reduction。 |
| `forward(logits,x_1,x_t,t)` | gather `log p(x_1)` 与 `p(x_t)`，乘路径 jump coefficient，组合 generalized KL；执行 mean/sum/none 或抛错。 |

## 5. `flow_matching.solver`

### `solver.py`

| API | 完整职责 |
|---|---|
| `Solver` | `nn.Module` 形式的抽象求解器。 |
| `Solver.sample` | 抽象采样方法。 |

### `ode_solver.py`

| API | 完整职责 |
|---|---|
| `ODESolver.__init__(velocity_model)` | 保存 `ModelWrapper` 或 callable。 |
| `sample` | 适配模型签名并调用 `torchdiffeq.odeint`；支持固定/自适应步、正反时间、中间轨迹和可选梯度。 |
| `compute_likelihood` | 反向联合积分状态和散度；支持 exact trace 或 Hutchinson；与 `log_p0` 组合返回 log likelihood。 |

### `discrete_solver.py`

| API | 完整职责 |
|---|---|
| `MixtureDiscreteEulerSolver.__init__` | 保存概率模型、path、词表大小和可选源概率；校验源概率形状。 |
| `sample` | 构造时间离散，逐步采终点、跳跃强度和新 token；支持 divergence-free 系数、中间状态、精度与进度条。 |

### `riemannian_ode_solver.py`

| API | 完整职责 |
|---|---|
| `RiemannianODESolver.__init__` | 保存流形和速度模型。 |
| `sample` | 选择 Euler/midpoint/RK4，构造升序时间网格，逐步投影积分并可返回测地线插值轨迹。 |
| `interp` | 在相邻数值状态间做流形测地线插值。 |
| `_euler_step` | 投影速度、环境 Euler 更新、投影状态。 |
| `_midpoint_step` | 投影中点二阶更新。 |
| `_rk4_step` | 投影中间状态的 3/8-rule RK4 更新。 |

### `solver/utils.py`

| API | 完整职责 |
|---|---|
| `get_nearest_times` | 用 pairwise Euclidean distance 将请求时间映射到最近的离散时间。 |

## 6. `flow_matching.utils`

### `utils.py`

| API | 完整职责 |
|---|---|
| `unsqueeze_to_match(source,target,how)` | 在前缀或后缀反复增加单维，直到 rank 与 target 相同；不做 expand。 |
| `expand_tensor_like(input_tensor,expand_to)` | 检查 batch 一维向量，reshape 后 `expand_as` 到目标形状。 |
| `gradient(output,x,grad_outputs,create_graph)` | `torch.autograd.grad` 的薄包装；默认以全 1 向量做 VJP。 |

### `categorical_sampler.py`

| API | 完整职责 |
|---|---|
| `categorical(probs)` | flatten 所有非类别维，逐位置 `torch.multinomial`，恢复前导形状。 |

### `model_wrapper.py`

| API | 完整职责 |
|---|---|
| `ModelWrapper.__init__(model)` | 注册底层模型为子 module。 |
| `forward(x,t,**extras)` | 默认按关键字原样转发；子类可覆盖适配逻辑。 |

## 7. `flow_matching.utils.manifolds`

### `manifold.py`

| API | 完整职责 |
|---|---|
| `Manifold.expmap` | 抽象指数映射。 |
| `Manifold.logmap` | 抽象对数映射。 |
| `Manifold.projx` | 抽象点投影。 |
| `Manifold.proju` | 抽象切向量投影。 |
| `Euclidean.expmap` | `x+u`。 |
| `Euclidean.logmap` | `y-x`。 |
| `Euclidean.projx` | 恒等。 |
| `Euclidean.proju` | 恒等。 |

### `sphere.py`

| API | 完整职责 |
|---|---|
| `Sphere.expmap` | 球面解析 exp map；小向量用归一化 retraction。 |
| `Sphere.logmap` | 切向投影乘球面距离；小距离保护。 |
| `Sphere.projx` | 除以末维 L2 norm。 |
| `Sphere.proju` | 去除向量的径向分量。 |
| `Sphere.dist` | `acos` 内积计算大圆距离。 |

### `torus.py`

| API | 完整职责 |
|---|---|
| `FlatTorus.expmap` | `(x+u) mod 2pi`。 |
| `FlatTorus.logmap` | 用 `atan2(sin delta,cos delta)` 取最短周期位移。 |
| `FlatTorus.projx` | `x mod 2pi`。 |
| `FlatTorus.proju` | 恒等。 |

### `manifolds/utils.py`

| API | 完整职责 |
|---|---|
| `geodesic(manifold,start_point,end_point)` | 预计算 log map 并返回参数化路径闭包。 |
| 内部 `path(t)` | 批量缩放 shooting tangent，经 exp map 返回给定时间点。 |

## 8. 图像示例 API

### 入口与配置

| 文件/API | 完整职责 |
|---|---|
| `train_arg_parser.get_args_parser` | 定义训练、数据、ODE/离散采样、FID、DDP、resume 等全部 CLI 参数。 |
| `train.main` | 初始化分布式、数据、模型、优化器和 epoch loop；触发训练、保存、评估。 |
| `submitit_train.parse_args` | 合并训练 parser 与 Slurm 资源参数。 |
| `get_shared_folder` | 创建 `<shared>/<USER>/experiments`。 |
| `get_init_file` | 生成不存在的唯一分布式 init 文件路径。 |
| `Trainer.__init__` | 保存 args。 |
| `Trainer.__call__` | 写 GPU/rank 参数并调用 `train.main`。 |
| `Trainer.checkpoint` | 超时重排时恢复 checkpoint，返回 Submitit delayed submission。 |
| `Trainer._setup_gpu_args` | 从 `JobEnvironment` 写 output/rank/world size。 |
| `submitit_train.main` | 配置 executor 资源并提交任务。 |

### 模型工具 `models/nn.py`

| API | 完整职责 |
|---|---|
| `SiLU.forward` | `x*sigmoid(x)`。 |
| `GroupNorm32.forward` | float32 归一化后转回原 dtype。 |
| `conv_nd` | 按 dims 创建 Conv1d/2d/3d。 |
| `linear` | 创建 Linear。 |
| `avg_pool_nd` | 按 dims 创建 AvgPool1d/2d/3d。 |
| `update_ema` | 原地更新参数序列 EMA。 |
| `zero_module` | 原地清零 module 参数并返回 module。 |
| `scale_module` | 原地缩放 module 参数。 |
| `mean_flat` | 对非 batch 维求均值。 |
| `normalization` | 创建 32 组 `GroupNorm32`。 |
| `timestep_embedding` | 连续 sinusoidal 时间 embedding。 |
| `checkpoint` | 按 flag 调 PyTorch activation checkpoint 或直接执行。 |
| `CheckpointFunction.forward` | 旧式自定义 checkpoint 前向，不保存激活。 |
| `CheckpointFunction.backward` | 重算前向并求输入/参数梯度；当前 `checkpoint` 未使用该类。 |

### `models/unet.py`

| API | 完整职责 |
|---|---|
| `ConstantEmbedding.__init__/forward` | 学习一个 batch 共享条件向量，供 ignore-time block 使用。 |
| `AttentionPool2d.__init__/forward` | CLIP 风格带位置 embedding 的空间 attention pooling。 |
| `TimestepBlock.forward` | 声明接收 `(x,emb)` 的抽象接口。 |
| `TimestepEmbedSequential.forward` | 对 TimestepBlock 传 emb，其他层只传 x。 |
| `Upsample.__init__/forward` | 最近邻 2x 上采样，可选卷积；3D 不缩放深度维。 |
| `Downsample.__init__/forward` | stride conv 或 average pool 下采样。 |
| `ResBlock.__init__` | 构建输入、条件、输出、skip 和可选 up/down 分支。 |
| `ResBlock.forward` | 通过 checkpoint 调 `_forward`。 |
| `ResBlock._forward` | 执行 residual、时间条件或 scale-shift norm。 |
| `AttentionBlock.__init__` | 构建 norm、QKV、attention、zero projection。 |
| `AttentionBlock.forward/_forward` | checkpoint 包装；展平空间并执行残差 attention。 |
| `count_flops_attn` | 给 THOP 累计 attention matmul FLOPs。 |
| `QKVAttentionLegacy.__init__/forward/count_flops` | legacy 拆头顺序的多头 attention 与 FLOP hook。 |
| `QKVAttention.__init__/forward/count_flops` | 新拆分顺序的多头 attention 与 FLOP hook。 |
| `UNetModel.__post_init__` | 根据 dataclass 配置构造 encoder/middle/decoder、条件层和输出层。 |
| `UNetModel.forward` | 时间/标签/拼接条件，保存 skip，完成 U-Net 前向。 |
| `base2_fourier_features` | 为连续图像生成 base-2 多频正余弦输入特征。 |

### 离散模型、EMA 与配置

| 文件/API | 完整职责 |
|---|---|
| `PixelEmbedding.__init__/forward` | 为每通道离散像素查 embedding 并合并为卷积通道。 |
| `DiscreteUNetModel.__post_init__` | 计算每通道 embedding 维，构造输出 `C*K` 的 ignore-time UNet。 |
| `DiscreteUNetModel.forward` | 输出并重排为 `[B,C,H,W,K]` logits。 |
| `EMA.__init__` | 深拷贝在线模型，冻结 EMA 模型并保存 decay。 |
| `EMA.train` | 在线模型切换 mode，EMA 始终 eval。 |
| `EMA.update_ema` | 更新 state dict 中浮点 Tensor。 |
| `EMA.forward` | 训练走在线模型，评估走 EMA 模型。 |
| `EMA.copy_to_model` | 把 EMA 权重复制到在线模型。 |
| `EMA.backup` | 备份在线模型 state dict。 |
| `EMA.restore_to_model` | 从备份恢复并清空备份。 |
| `instantiate_model` | 根据 dataset/discrete 选择配置和模型，可包 EMA。 |

### 训练与评估

| 文件/API | 完整职责 |
|---|---|
| `data_transform.get_train_transform` | `ToTensor+RandomHorizontalFlip`。 |
| `train_loop.skewed_timestep_sample` | 采 EDM lognormal 映射时间。 |
| `train_loop.train_one_epoch` | 连续 MSE 或离散 CE、梯度累积、AMP、EMA、LR step 和日志。 |
| `CFGScaledModel.__init__` | 保存模型并初始化 NFE。 |
| `CFGScaledModel.forward` | 适配 DDP/EMA、扩时间、连续 CFG、离散 softmax、NFE++。 |
| `reset_nfe_counter/get_nfe` | 清零/读取 NFE。 |
| `eval_loop.eval_model` | 生成图像、快照、可选 FID 样本与分布式 FID。 |
| `get_time_discretization` | 生成 EDM sigma 网格并映射到 FM 时间。 |
| `get_grad_norm_` | 聚合参数梯度 p-norm 或 infinity norm。 |
| `NativeScalerWithGradNormCount.__init__` | 创建 CUDA GradScaler。 |
| `NativeScalerWithGradNormCount.__call__` | scale/backward/unscale/clip/step/update，支持累积。 |
| `state_dict/load_state_dict` | 保存/恢复 scaler。 |
| `save_on_master` | 仅 rank 0 `torch.save`。 |
| `save_model` | 保存 rolling 与 epoch checkpoint。 |
| `load_model` | 从 URL/本地恢复模型、优化器、LR、epoch、scaler。 |
| `is_dist_avail_and_initialized` | 检查 distributed 可用且初始化。 |
| `get_world_size/get_rank/is_main_process` | 安全读取分布式上下文。 |
| `init_distributed_mode` | 解析 ITP/torchrun/SLURM 环境并初始化 NCCL。 |

## 9. 文本示例 API

### Flow 与训练状态

| 文件/API | 完整职责 |
|---|---|
| `SourceDistribution.__init__/sample/sample_like` | 源分布接口占位；基类未使用 `abstractmethod` 强制实现。 |
| `MaskedSourceDistribution.__init__/masked/sample/sample_like` | 保存 mask token，返回全 mask 长整型 Tensor。 |
| `UniformSourceDistribution.__init__/masked/sample/sample_like` | 保存词表大小，均匀采 token。 |
| `get_path` | 由 polynomial/exponent 创建离散 mixture path。 |
| `get_source_distribution` | 创建 mask 或 uniform 源。 |
| `get_loss_function` | 创建 CE 或 generalized KL。 |
| `TrainState.__init__` | 聚合模型、优化器、step、data state。 |
| `step` property getter/setter | 读取/更新全局步。 |
| `optimizer/model/data_state` properties | 只读暴露内部对象。 |
| `compile_model` | `torch.compile` 当前模型。 |
| `restore_checkpoint` | 恢复模型、优化器、step、sampler。 |
| `save_checkpoint` | rank 0 保存完整训练状态。 |
| `eval/train` | 切换模型 mode。 |
| `_get_lr` | linear warmup + cosine decay。 |
| `optimization_step` | AMP backward、unscale、LR、日志、clip、step、zero grad。 |
| `training.step` | 路径采样、模型前向、CE/GKL、可选优化，返回 detached loss。 |

### 数据

| 文件/API | 完整职责 |
|---|---|
| `_get_hf_dataset` | 下载数据、detokenize、GPT-2 tokenize、EOS、拼接分块、torch format。 |
| 内部 `_apply_detokenizer` | 返回批文本原地 detokenize 闭包。 |
| 内部 `preprocess_and_tokenize` | 处理 text 列并追加 EOS。 |
| 内部 `group_texts` | 串接 token，丢余数，切固定块。 |
| `Dataset` | 数据类：Hugging Face dataset + stateful sampler。 |
| `DataState` | 数据类：train/test Dataset。 |
| `_get_dataset` | 校验全局 batch 可整除 GPU，创建 dataset 和 sampler。 |
| `get_data_state` | 按配置创建 train/test。 |
| `get_data_loaders` | 创建每 GPU DataLoader，并包装无限 iterator。 |
| `cycle_loader` | 无限循环 dataloader；可选每轮设置 sampler epoch。 |
| `StatefulDistributedSampler.__init__` | 初始化 yielded/next_yielded。 |
| `__iter__` | 从恢复位置 islice，逐项更新 yielded。 |
| `state_dict/load_state_dict` | 保存/校验/恢复已消费索引数。 |
| `wt_detokenizer` | 按 WikiText 规则修复标点、缩写、数字和空格。 |

### Transformer

| 文件/API | 完整职责 |
|---|---|
| `bias_dropout_add_scale` | dropout 后按 gate scale 并加 residual。 |
| `modulate` | `x*(1+scale)+shift`。 |
| `LayerNorm.__init__/forward` | 仅 weight 的 float32 layer norm。 |
| `TimestepEmbedder.__init__` | 构造时间 MLP。 |
| `TimestepEmbedder.timestep_embedding` | 静态 sinusoidal embedding。 |
| `TimestepEmbedder.forward` | embedding 后过 MLP。 |
| `DDiTBlock.__init__` | 构造 QKV attention、MLP、norm 和六路 AdaLN modulation。 |
| `DDiTBlock.forward` | RoPE q/k、SDPA、门控 attention/MLP 残差。 |
| `DDitFinalLayer.__init__/forward` | 最终 AdaLN 和零初始化词表 projection。 |
| `Transformer.__init__` | token/time/RoPE、N 个 DDiTBlock 和输出层。 |
| `Transformer.forward` | embedding、条件、缓存 RoPE、bfloat16 blocks、输出 logits。 |
| `Rotary.__init__` | 注册 inverse frequencies 和空缓存。 |
| `Rotary.forward` | 按序列长度构造/复用 cos/sin 缓存。 |
| `rotate_half` | 把特征两半执行 90 度旋转。 |
| `apply_rotary_emb_torch` | 广播 cos/sin 并旋转输入前 `ro_dim` 维。 |

### 生成、评估和入口

| 文件/API | 完整职责 |
|---|---|
| `generate.WrappedModel.forward` | 调文本模型并返回 float32 softmax。 |
| `generate_samples` | 构建离散 solver、采源序列、生成、decode、可选写文本。 |
| `evaluate.WrappedModel.forward` | 适配 `(x,t)` 到 `(x_t,time)`，返回 float logits。 |
| `compute_perplexity` | 用 GPT2-large 对完整 batch 样本算生成 PPL。 |
| `_sample_entropy` | 用 Counter 算单序列 token entropy。 |
| `compute_entropy` | batch 平均 entropy。 |
| `estimate_likelihood` | 分层时间 MC 的 generalized-KL ELBO 累积。 |
| `run_train` | 完整文本 DDP worker 训练循环。 |
| `train.setup/cleanup/run_mp_training` | 初始化/销毁 NCCL，并包装 worker 异常清理。 |
| `run_train.main` | Hydra 入口，单机 spawn 或 launcher 调度。 |
| `scripts.eval.run_eval` | 加载配置/模型，执行 PPL/entropy 和/或 ELBO。 |
| `scripts.eval.setup/cleanup/run_mp_eval` | 评估 DDP 生命周期。 |
| `scripts.run_eval.main` | 校验 batch 划分，单 GPU 或 mp.spawn 评估。 |

### Checkpoint 与日志

| 文件/API | 完整职责 |
|---|---|
| `load_cfg_from_path` | 从 run 根目录 `.hydra/config.yaml` 读配置。 |
| `load_model_from_path` | 重建 Transformer/DDP 并加载模型 state。 |
| `WorkDirectory` | 数据类：root/checkpoint/samples 路径。 |
| `get_work_dirs` | rank 0 建目录并返回路径集合。 |
| `get_logger` | rank 0 创建文件+控制台 logger，其他 rank 返回 dummy。 |
| `TrainLogger.__init__` | 初始化文本 logger 和可选 W&B。 |
| `_init_text_logger` | 创建日志路径和 logger。 |
| `_init_wandb` | 生成/恢复 run id 并初始化 W&B。 |
| `log_metric/log_lr/info/warning/finish` | 记录指标、LR、消息，关闭 handler/W&B。 |
| `log_devices` | 输出 CUDA 设备、显存和 CPU 数。 |

## 10. 文档与发布工具

| 文件/API | 完整职责 |
|---|---|
| `docs/server.py` | 创建 FastAPI app，把 `build/html` 挂到根路径用于静态预览。 |
| `docs/deploy.py` | 顶层脚本：复制 HTML、创建临时 git repo、强制推送内部 `gh-pages`；具有外部副作用，不应在普通构建中执行。 |
| `_get_cache_path` | 用 URL key SHA-256 生成 shield 图片 cache 路径。 |
| `_download` | requests 下载并写文件。 |
| `_fetch_image` | 缓存 shields.io SVG 并返回相对路径。 |
| `_get_relpath` | 计算文档目标相对链接。 |
| `BaseShield.run` | 构建 shield URL、图片、alt、CSS class 和 target。 |
| `_parse_devices` | 解析并校验 CPU/CUDA。 |
| `_parse_properties` | 解析并校验 Autograd/TorchScript。 |
| `SupportedDevices.run` | 生成设备支持 badge。 |
| `SupportedProperties.run` | 生成属性支持 badge。 |
| `CustomCardStart.run` | 输出教程卡片列表起始 RST/HTML。 |
| `CustomCardItem.run` | 解析卡片 options，生成单个教程卡片。 |
| `CustomCardEnd.run` | 输出卡片列表结束 RST/HTML。 |
| `docs/source/conf.setup` | 向 Sphinx 注册自定义 directives/CSS/JS。 |
| `setup.py` | 读取版本和 README，声明 core/dev 依赖并调用 `setuptools.setup`。 |

## 11. 测试覆盖地图

| 测试文件 | 覆盖重点 |
|---|---|
| `tests/path/test_path.py` | affine/CondOT 采样、形状断言、六类参数转换、球面/环面 geodesic、离散采样与后验速度。 |
| `tests/path/test_scheduler.py` | 全部 scheduler 输出形状、kappa/SNR 反函数。 |
| `tests/path/test_schedule_transform.py` | 调度变换后路径一致性。 |
| `tests/solver/test_ode_solver.py` | 多 solver、梯度开关、likelihood、exact/Hutchinson。 |
| `tests/solver/test_discrete_solver.py` | 初始化、基础采样、div-free、时间网格和 intermediates。 |
| `tests/solver/test_riemannian_ode_solver.py` | 三种积分器、零速度、intermediates、extras、梯度。 |
| `tests/utils/test_utils.py` | unsqueeze、expand、gradient。 |

当前没有独立的 generalized-KL loss 单元测试；它只通过离散 Notebook/文本链路间接使用。示例工程也没有系统化单元测试，主要通过 `--test_run` 和 Notebook 手工验证；因此修改 loss 或示例代码时残余集成风险高于其余核心模块。
