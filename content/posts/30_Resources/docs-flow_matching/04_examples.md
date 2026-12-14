---
title: "图像、文本与 Notebook 示例工程"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "docs-flow_matching 图像、文本与 Notebook 示例工程。"
summary: "docs-flow_matching 图像、文本与 Notebook 示例工程。"
tags: [flow matching, tutorial]
categories: [docs flow_matching]
series: [flow-matching-docs]
weight: 4
series_weight: 4
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 图像、文本与 Notebook 示例工程

> [返回文档索引](README.md)

## 本章索引

1. 示例层与核心层的边界
2. 图像训练总流程
3. 连续与离散图像目标
4. 图像 UNet、离散 UNet、EMA 与 CFG
5. 图像采样、EDM 网格与 FID
6. 图像分布式和 Submitit
7. 文本训练总流程
8. 文本数据、源分布与损失
9. DDiT Transformer 与 RoPE
10. 文本优化、生成、PPL、熵与 ELBO
11. 检查点和分布式状态
12. 全部 Notebook 导读
13. 典型运行方式与工程风险

## 1. 示例层边界

`examples/image` 和 `examples/text` 是参考应用，不随核心 `setup.py` 依赖完整安装。它们展示模型、数据、分布式训练和评估如何组合核心路径/损失/求解器，也包含从其他项目改编的 UNet、RoPE、数据 sampler 和日志代码。

```text
核心库提供：Path + Loss + Solver + 几何/张量工具
示例工程提供：Dataset + Network + Optimizer + DDP + Checkpoint + Metrics
```

修改核心 API 时，应至少检查两条集成链：图像连续/离散双模式，以及文本离散模式。

## 2. 图像训练总流程

入口 `examples/image/train.py`：

```text
get_args_parser
  -> init_distributed_mode
  -> CIFAR10 或 ImageFolder + transform
  -> DistributedSampler/DataLoader
  -> instantiate_model(UNet 或 DiscreteUNet，可选 EMA)
  -> DDP + AdamW + LR scheduler + AMP scaler
  -> load_model
  -> epoch loop
       -> train_one_epoch
       -> save_model
       -> eval_model / FID / snapshots
```

有效 batch size 为

$$
B_{eff}=B_{gpu}\times N_{accum}\times N_{world}.
$$

每个 rank 使用 `seed + rank`，避免所有 GPU 采到完全相同的随机噪声。`cudnn.benchmark=True` 有利于固定图像尺寸的卷积吞吐，但会牺牲严格确定性。

数据 transform 是 `ToTensor()` 和随机水平翻转。ImageNet 使用 `ImageFolder`，因此目录必须符合类别子目录约定；CIFAR-10 自动下载。

## 3. 图像训练目标

### 3.1 连续模式

输入图像从 `[0,1]` 缩放到 `[-1,1]`，源为同形标准高斯。路径固定 `CondOTProbPath`：

$$
x_t=(1-t)\epsilon+t x_1,
\qquad u_t=x_1-\epsilon.
$$

损失：

$$
\mathcal L=\mathbb E\|v_\theta(x_t,t,y)-u_t\|_2^2.
$$

时间默认均匀采样。`--skewed_timesteps` 采用 EDM 启发式：先令

$$
\log\sigma\sim N(P_{mean}=-1.2,P_{std}^2=1.2^2),
\qquad t=\frac1{1+\sigma},
$$

再 clip 到 `[1e-4,1]`。它改变训练时不同噪声水平的权重，不改变概率路径公式。

### 3.2 离散模式

图像乘 255 后转成长整型，三个颜色通道各自是 0 到 255 的 token；额外 token 256 表示 mask。使用

$$
\kappa_t=t^3,
$$

源图像全为 mask，模型输出每个 `[B,C,H,W]` 位置上 257 类 logits。训练使用普通交叉熵：

$$
\mathcal L=-\sum_i\log p_\theta(x_1^i|x_t,t,y).
$$

当前图像示例没有使用核心包的广义 KL，文本示例可配置两者。

### 3.3 Classifier-free conditioning

训练时以 `class_drop_prob` 丢弃标签。UNet 对缺失标签填充类别表最后一个 padding index，等价于学习无条件分支。连续生成时 `CFGScaledModel` 计算

$$
v_{cfg}=(1+w)v_{cond}-w v_{uncond}.
$$

离散模型输出 logits，但代码明确禁止非零 CFG，因为线性组合 logits 后再作为离散后验与该实现的概率速度协议未做验证。

## 4. 图像模型

### 4.1 `UNetModel`

结构是 guided-diffusion 风格 encoder-middle-decoder：

```text
image -> input projection
      -> [ResBlock (+ Attention) + Downsample] x levels
      -> ResBlock -> Attention -> ResBlock
      -> [concat skip -> ResBlock (+ Attention) + Upsample] x levels
      -> GroupNorm -> SiLU -> zero-initialized conv -> output
```

关键组件：

- `timestep_embedding`：正弦/余弦频率特征，再经两层 MLP 得到时间条件。
- `ResBlock`：归一化、SiLU、卷积、时间/标签条件、dropout、零初始化输出卷积和 skip connection。
- `use_scale_shift_norm=True`：把条件向量拆为 scale/shift，执行 FiLM/AdaGN 式调制 `norm(h)*(1+scale)+shift`。
- `AttentionBlock`：把空间展平成序列，使用多头 QKV attention，再做残差。
- `TimestepEmbedSequential`：只给实现 `TimestepBlock` 的子层传时间 embedding。
- `resblock_updown`：用残差块完成上下采样，而不是独立 conv/pool。
- `with_fourier_features`：给输入拼接 base-2 正余弦特征，默认关闭。
- 输出卷积零初始化，使初始网络接近零速度，有助于残差模型稳定起步。

注意力缩放把 `1/sqrt(d)` 分摊为 q、k 各乘 `1/d^(1/4)`，在 fp16 下比矩阵乘后再缩放更稳定。`QKVAttentionLegacy` 和 `QKVAttention` 只在拆 QKV 与 head 的顺序上不同。

### 4.2 `DiscreteUNetModel`

`PixelEmbedding` 对每个通道 token 查表：

```text
[B,C,H,W] --embedding--> [B,C,H,W,E]
            --permute/reshape--> [B,C*E,H,W]
```

随后复用 `UNetModel`，但 `ignore_time=True`、`input_projection=False`。时间 embedding 被置零；路径时间仍传入接口但模型不显式条件于时间。输出通道为 `C*K`，重排成 `[B,C,H,W,K]`。

时间可被忽略的原因是 mask/目标混合路径下，`x_t` 的 mask 比例本身携带强时间信息，但这不是一般离散路径都成立的性质。改变源分布或路径时应重新评估。

### 4.3 模型配置

`MODEL_CONFIGS` 为 ImageNet、ImageNet-discrete、CIFAR10、CIFAR10-discrete 设置通道数、层数、attention resolution、dropout 和类别数。`instantiate_model` 选择对应模型，并可外包 `EMA`。

### 4.4 EMA

`EMA` 深拷贝模型作为 `ema_model`，冻结其参数，更新公式

$$
\theta_{ema}\leftarrow d\theta_{ema}+(1-d)\theta.
$$

`train(mode)` 会让在线模型进入请求状态，但 EMA 模型保持 eval；`forward` 在训练时走在线模型、评估时走 EMA 模型。`backup/copy_to_model/restore_to_model` 允许临时把 EMA 权重复制回主模型。

## 5. 图像评估与采样

`CFGScaledModel` 完成四件事：

1. 兼容普通模型、DDP、EMA 的嵌套结构。
2. 把标量 solver 时间扩成 batch 时间。
3. 执行连续 CFG 或离散 softmax。
4. 统计网络函数评估次数 NFE。

连续采样使用 `ODESolver`。输出从 `[-1,1]` 映射回 `[0,1]`，乘 255 并 floor。离散采样从全 mask 图像出发，用 `MixtureDiscreteEulerSolver`，可配 `sym`/`sym_func` 和 float32/float64 categorical 精度。

### EDM 非均匀时间网格

`get_time_discretization(nfes,rho=7)` 先构造 EDM sigma 网格

$$
\sigma_i=\left[\sigma_{max}^{1/\rho}+
\frac{i}{N-1}(\sigma_{min}^{1/\rho}-\sigma_{max}^{1/\rho})\right]^\rho,
$$

再用 `t=1-sigma/(1+sigma)` 映射到本项目的 Flow Matching 时间，并追加终点。该网格在 CIFAR-10 上报告有效，但代码注释说明 ImageNet 未见提升。

### FID

`FrechetInceptionDistance(normalize=True)` 分别更新真实和生成图像特征。FID 比较两组 Inception 特征高斯近似：

$$
FID=\|\mu_r-\mu_g\|_2^2+
\operatorname{Tr}(\Sigma_r+\Sigma_g-2(\Sigma_r\Sigma_g)^{1/2}).
$$

多 rank 最后通过 metric 的分布式同步得到结果；可保存首批 snapshot 或全部 FID 样本。

## 6. 图像分布式与调度

`distributed_mode.py` 支持三种环境来源：ITP/OpenMPI 环境变量、torchrun 风格 `RANK/WORLD_SIZE/LOCAL_RANK`、SLURM。初始化 backend 为 NCCL，非分布式时回退 world size 1/rank 0。

`submitit_train.py`：

- 解析训练与 Slurm 资源参数。
- 在共享目录创建唯一 file init URL。
- `AutoExecutor` 申请每 GPU 一个 task。
- `Trainer.checkpoint` 在超时重排时指向 `checkpoint.pth` 并返回 `DelayedSubmission`。
- `_setup_gpu_args` 从 Submitit 环境写入 rank、GPU、world size 和 job-specific output dir。

AMP 由 `NativeScalerWithGradNormCount` 包装：scale loss、backward、unscale、可选 clip、统计 grad norm、step、update。梯度累积期间 `update_grad=False`，只反传不 step。

## 7. 文本训练总流程

入口 `examples/text/run_train.py` 由 Hydra 读取配置，并选择本地 `mp.spawn` 或 Submitit Slurm launcher。每个 worker 执行：

```text
setup NCCL
  -> tokenizer/source distribution
  -> Transformer + DDP
  -> AdamW + GradScaler
  -> Hugging Face dataset + stateful sampler
  -> restore checkpoint
  -> path + loss
  -> training.step loop
       -> logging/checkpoint
       -> evaluation loss
       -> generation -> PPL + entropy
```

默认配置是 8 GPU、长度 1024、batch 512、12 层/12 头/hidden 768、100 万步，训练集 FineWeb-EDU，验证集 WikiText-103。

## 8. 文本数据、源分布与损失

### 8.1 数据处理

`_get_hf_dataset`：

1. 加载指定 Hugging Face dataset split。
2. WikiText 先用 `wt_detokenizer` 修复标点空格等格式。
3. GPT-2 tokenizer 编码，每篇文本尾部追加 EOS。
4. 删除非 `input_ids` 列。
5. 把同批文本串接，再切成固定 `block_size=1024`，不足一块的余数丢弃。
6. 转为 torch format。

`StatefulDistributedSampler` 记录当前已 yield 的索引数，检查点恢复后从对应位置继续。`cycle_loader` 将有限 DataLoader 变为无限生成器。

### 8.2 源分布

- `MaskedSourceDistribution`：所有位置为额外 mask token；`masked=True`，模型词表增加一类。
- `UniformSourceDistribution`：在原 GPT-2 词表均匀采样；`masked=False`。

工厂 `get_source_distribution` 只支持字符串 `mask`、`uniform`。`get_path` 当前只支持 polynomial scheduler；`get_loss_function` 支持 CE 和 generalized KL。

### 8.3 单步训练

`training.step` 从 iterator 取 `x_1`，采 `x_0` 和 `t`，构造 `x_t`，调用模型：

```python
logits = model(x_t=path_sample.x_t, time=path_sample.t)
```

CE 将 `[B,L,K]` flatten 为 `[B*L,K]`；广义 KL 直接保留坐标结构。评估使用 `torch.no_grad()`，训练调用 `optimization_step`。

学习率先线性 warmup，再 cosine decay 到 `eta_min_ratio*lr`：

$$
lr_s=lr\frac{s}{S_w},\quad s<S_w,
$$

$$
lr_s=lr_{min}+\frac12(lr-lr_{min})
\left[1+\cos\frac{\pi(s-S_w)}{S-S_w}\right].
$$

之后执行 AMP unscale、梯度裁剪、optimizer step 和 zero grad。

## 9. DDiT Transformer

文本模型不是自回归 Transformer，而是双向去噪 Transformer：所有位置可相互注意，给定受扰文本 `x_t` 同时预测每个位置的终点 token。

```text
tokens -> vocab embedding -----------------------------┐
time -> sinusoidal embedding -> MLP -> SiLU -> condition c
                                                       │
RoPE cos/sin + [DDiTBlock x N] <-----------------------┘
             -> AdaLN final layer -> logits [B,L,K]
```

### 9.1 `LayerNorm`

无 bias，只学习 weight；归一化在 autocast 关闭的 float32 中执行，再乘权重，提高低精度稳定性。

### 9.2 时间 embedding

`TimestepEmbedder` 使用连续正弦频率：

$$
e_{2j}(t)=\cos(t\omega_j),\quad
e_{2j+1}(t)=\sin(t\omega_j),
\quad\omega_j=\exp(-\log M\,j/(d/2)).
$$

再经 Linear-SiLU-Linear 映射到 `cond_dim`。

### 9.3 `DDiTBlock`

时间条件经零初始化线性层产生六组向量：attention 和 MLP 各自的 shift、scale、gate。调制函数：

$$
\operatorname{modulate}(x,s,b)=x(1+s)+b.
$$

块结构：

$$
x\leftarrow x+g_{attn}\,\operatorname{Dropout}
(\operatorname{Attn}(\operatorname{AdaLN}(x))),
$$

$$
x\leftarrow x+g_{mlp}\,\operatorname{Dropout}
(\operatorname{MLP}(\operatorname{AdaLN}(x))).
$$

零初始化 gate 使每个块初始接近恒等映射。attention 使用 PyTorch `scaled_dot_product_attention`，可自动选择高效 kernel。

### 9.4 RoPE

`Rotary` 缓存当前序列长度的 cos/sin。对每对特征维做二维旋转：

$$
R_m q=[q_1\cos(m\omega)-q_2\sin(m\omega),
q_2\cos(m\omega)+q_1\sin(m\omega)].
$$

相对位置性质来自 `R_m^T R_n=R_{n-m}`。实现只旋转 q、k；缓存中 v 对应 cos=1、sin=0，但当前 `DDiTBlock` 实际只把 q、k 传给 `apply_rotary_emb_torch`。

### 9.5 最终层

`DDitFinalLayer` 用时间条件做一次 AdaLN，再经零初始化 Linear 输出词表 logits。整个模型主体在 bfloat16 autocast 中运行，归一化和 RoPE 局部回到 float32。

## 10. 文本生成与评估

### 10.1 生成

`generate.WrappedModel` 将 logits 转成 float32 softmax，满足离散 solver 的概率协议。初态来自 mask 或 uniform 源分布，默认 1024 步，categorical 默认 float64，以降低大词表小概率采样的数值误差。

### 10.2 Generative perplexity

生成文本送入预训练 `gpt2-large`，按 next-token CE 计算：

$$
PPL=\exp\left(-\frac1L\sum_i\log q_{GPT2}(x_i|x_{<i})\right).
$$

这是外部语言模型对样本自然度的代理，不是 Flow Matching 模型自身的似然。

### 10.3 Token entropy

`compute_entropy` 对每条序列的 token 频数算 Shannon entropy：

$$
H=-\sum_k p_k\log_2 p_k,
$$

再在 batch 平均。它用于发现模式坍缩或重复，但忽略 token 顺序。

### 10.4 ELBO/似然估计

`estimate_likelihood` 用线性路径上的 generalized KL 做时间积分 Monte Carlo，并通过原路径的 `kappa_inverse` 把线性 `k` 映射回训练 scheduler 的 `t`。时间网格使用分层随机偏移以降低方差，累计逐元素损失和元素数；评估脚本最后报告 `exp(elbo/num_elements)`，形式类似 perplexity 上界。

## 11. 状态、检查点与日志

`TrainState` 聚合 model、optimizer、step 和 data sampler 状态，可 `torch.compile`、保存/恢复、切换 train/eval。checkpoint 包含：

- DDP 内部模型 `model.module.state_dict()`。
- optimizer state。
- 当前 step。
- train/test sampler 已消费位置。

`TrainLogger` 在 rank 0 写文件和控制台，并可恢复同一个 W&B run id；其他 rank 使用 dummy logger。

需要注意的当前实现问题：

1. `TrainState.restore_checkpoint` 对 test 数据调用 `self._data_state.test.load_state_dict(...)`，但 `Dataset` dataclass 没有该方法；应与 train 一样调用 `.test.sampler.load_state_dict`。存在检查点时会触发错误。
2. `load_model_from_path` 前面计算了传入文件路径，随后又无条件覆盖为 `root/checkpoints/checkpoint.pth`，所以不能真正加载任意 checkpoint 文件。
3. 训练循环在 `step<=n_iters` 时执行并在末尾加一；循环后 `step==n_iters` 的最终保存条件通常不成立，依赖周期 snapshot 才能保证末端保存。
4. `cycle_loader` 在调用处未传 sampler，因此其中的 `sampler.set_epoch(...)` 分支不会执行；跨 epoch 的 shuffle epoch 不会由该辅助函数更新。

## 12. Notebook 完整导读

| Notebook | 内容 | 使用的核心 API | 重点 |
|---|---|---|---|
| `2d_flow_matching.ipynb` | checkerboard 连续 FM | `AffineProbPath`、`CondOTScheduler`、`ODESolver`、`ModelWrapper` | MLP 速度训练、轨迹、likelihood |
| `2d_cnf_maximum_likelihood.ipynb` | CNF 最大似然 | `ODESolver.compute_likelihood` | exact divergence 与 FFJORD/Hutchinson 对比 |
| `2d_discrete_flow_matching.ipynb` | 离散 checkerboard | mixture path、polynomial scheduler、generalized KL、discrete solver | uniform 源、ELBO、离散采样 |
| `2d_riemannian_flow_matching_sphere.ipynb` | 球面数据 | `Sphere`、`GeodesicProbPath`、`RiemannianODESolver` | 切空间投影、球面轨迹 |
| `2d_riemannian_flow_matching_flat_torus.ipynb` | 周期二维数据 | `FlatTorus`、geodesic path、riemannian solver | Fourier features、周期最短路径 |
| `standalone_flow_matching.ipynb` | 不依赖核心包的连续教学实现 | 本地 `Flow` 类 | 训练、采样、条件 FM 的最小推导 |
| `standalone_discrete_flow_matching.ipynb` | 不依赖核心包的离散教学实现 | 本地 `DiscreteFlow` | 离散路径和采样的最小实现 |
| `image/load_model_checkpoint.ipynb` | 图像 checkpoint 加载 | 图像模型与 eval wrapper | 从 `args.json`/checkpoint 生成快照 |

前 5 个 Notebook 是核心 API 的集成测试式教程；两个 standalone Notebook 用于理解算法，不代表库内抽象；图像 checkpoint Notebook 依赖训练产物。

## 13. 运行方式

核心包开发环境：

```bash
conda env create -f environment.yml
conda activate flow_matching
pip install -e .
```

图像最小 smoke run：

```bash
cd examples/image
pip install -r requirements.txt
python train.py --dataset=cifar10 --test_run --output_dir=./output_dir
```

文本默认训练：

```bash
cd examples/text
conda env create -f environment.yml
conda activate discrete_flow_matching
python run_train.py data.cache_dir=/path/to/cache hydra_dir=/path/to/runs
```

文本评估：

```bash
PYTHONPATH=. python scripts/run_eval.py \
  --work_dir /path/to/run \
  --ngpus 8 \
  --eval_elbo \
  --eval_perplexity
```

## 14. 其他工程风险

1. 图像 `--temp` 参数当前未在采样链路使用。
2. `--ode_method` choices 增加了 `edm_heun`，但 `eval_model` 没有专门分支，直接传给 `torchdiffeq` 时通常不是有效 method。
3. 图像评估读取 `rtol` 时条件误写为检查 `"atol" in ode_opts`；仅提供 `rtol` 而不提供 `atol` 会回退默认值。
4. 离散图像训练把时间传给网络，但 `DiscreteUNetModel` 配置为 `ignore_time=True`。
5. 文本训练默认依赖网络下载 GPT-2 tokenizer、数据集及评估模型；离线环境需预热 cache。
6. PPL 代码只处理 `samples.shape[0] // batch_size` 个完整 batch，余数被忽略；样本数小于 batch size 时还会出现除零。
7. 图像/文本训练都高度依赖 CUDA AMP 和 NCCL，CPU 仅适合阅读或局部单元测试。

