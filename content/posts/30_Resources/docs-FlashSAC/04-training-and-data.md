---
title: "4. 训练、回放、评估与配置"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "FlashSAC 训练、回放、评估与配置。"
summary: "FlashSAC 训练、回放、评估与配置。"
tags: [FlashSAC, RL, robots]
categories: [docs FlashSAC]
series: [flashsac-docs]
weight: 4
series_weight: 4
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 4. 训练、回放、评估与配置

[上一章：实现](03-implementation.md) · [返回索引](README.md) · [下一章：环境](05-environments.md)

## 4.1 `train.py` 生命周期

1. 在导入数值库前限制 OMP/MKL/NumExpr 线程，设置 JAX matmul 精度、关闭 XLA 预分配和 CPU Eigen 多线程。
2. 注册 OmegaConf `eval` resolver；Hydra compose base、agent、env 和 CLI overrides，再 resolve 插值。
3. 同时 seed Python、NumPy、Torch 和所有 CUDA device；开启 CUDA 性能选项。
4. `create_envs` 创建 train/eval/record 三组 vector env；取 train spaces。
5. 首次 reset 取得 `env_info`，工厂把 OmegaConf 变成 dataclass 并创建 agent。
6. 创建 logger；按路径可选加载 agent/replay。
7. step 0 先评估和录像并日志。
8. 交互循环：动作 → step → 修正 final observation → 写 transition → update/eval/metric/video/log/save。
9. 终局再次评估/录像/日志，关闭三个 env。

`env_step = interaction_step * num_train_envs` 用真实环境 transition 数做横轴；`num_interaction_steps = num_env_steps / num_train_envs`。这让不同并行度在相同环境样本数比较。

## 4.2 非整数 UTD

`updates_per_interaction_step` 可以小于 1 或大于 1：

```python
update_counter += updates_per_interaction_step
while update_counter >= 1:
    agent.update()
    update_counter -= 1
```

例如 0.25 表示平均每四个 vector interaction 更新一次；4 表示每次更新四次。若有 $N$ 个并行环境，一次 interaction 收集 $N$ transitions，所以“每 transition 的梯度次数”还需除以 $N$。仓库配置把它称 interaction-level UTD，跨并行度比较时应谨慎。

## 4.3 transition 协议与 final observation

每个 batch transition 有六个键：

| 键 | 典型形状 | 含义 |
|---|---|---|
| `observation` | `[N,O]` | 执行动作前观测 |
| `action` | `[N,A]` | 环境实际接收动作 |
| `reward` | `[N]` | 原始单步奖励 |
| `terminated` | `[N]` | MDP 内终止 |
| `truncated` | `[N]` | 时间限制等外部截断 |
| `next_observation` | `[N,O]` | 学习用真正后继状态 |

SameStep autoreset 的 `env.step()` 在 done 槽返回 reset 后观测，真正末态在 `infos["final_obs"]`。训练先复制并替换 done 槽写 replay，调用 `process_transition` 后又把 transition 的 next observation 改回 reset 首态，供下一次 `sample_actions` 使用。

`episode_info` 若存在会直接交 logger；不同 GPU wrapper 提供 info 的方式并不完全一致，因此训练回报更多依赖定期 `evaluate()`。

## 4.4 回放抽象与两种有效实现

`BaseBuffer` 定义 `len/reset/add/can_sample/sample/save/get_observations`。它本身没有 `load` 抽象方法，尽管 Torch 实现额外提供 load。

### `TorchUniformBuffer`（FlashSAC 主路径）

- `reset` 预分配 observation/action/reward/done 六组 tensor；float64 space 强制 float32；CPU+CUDA 时 pin memory。
- `_to_tensor` 对已有 tensor detach、移动并复制；其他输入用 `torch.tensor`。
- `add` 把整个 vector transition 放入 n-step deque；聚合成熟后批量写环形位置。未跨尾部时用连续 slice，跨尾部才构造模索引。
- `sample` 用设备内 `torch.randint` 均匀有放回抽样，也接受显式 NumPy indices 便于测试。
- `save` 只序列化有效前缀与指针；`load` 写回预分配空间。n-step 飞行队列不存档，恢复最多损失 `n-1` 个未成熟时间片。

一个边界：buffer 满且指针不为 0 时，有效数据的时间顺序不再等于数组前缀顺序，但均匀采样不需要时序顺序。存档后仍以原下标布局和 `current_idx` 恢复，可继续正确覆盖。

### `NpyUniformBuffer`

算法等价但用 NumPy；环回总是构造 modulo indices；save 写 `path/dataset.pickle` 且要求 path 已存在，不保存指针/元数据，也没有 load。它由 `create_buffer(buffer_class_type="numpy", buffer_type="uniform")` 暴露，但 FlashSAC 不使用工厂。

### 非活动的 PER 与 segment tree

`NpyPrioritizedBuffer` 全类在三引号字符串中，当前不能 import。`SegmentTree` 实现数组 sum tree：批量/单点更新向上传播，inverse prefix-sum 查找，维护 total/max；`fast_uniform_sample` 对 `[0,max_size)` 分段后每段取一点。它们是 PER 预留代码，不属于当前算法运行路径。

## 4.5 n-step 可运行示例

```python
import gymnasium as gym
import numpy as np
from flash_rl.buffers.torch_buffer import TorchUniformBuffer

obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)
act_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
buf = TorchUniformBuffer(obs_space, act_space, n_step=2, gamma=0.9,
                         max_length=10, min_length=1,
                         sample_batch_size=1, device_type="cpu")
def transition(t, reward, terminated=False):
    return dict(observation=np.array([[t, 0]], np.float32),
                action=np.array([[0]], np.float32),
                reward=np.array([reward], np.float32),
                terminated=np.array([terminated]), truncated=np.array([False]),
                next_observation=np.array([[t + 1, 0]], np.float32))
buf.add(transition(0, 1.0))
buf.add(transition(1, 2.0))
batch = buf.sample(np.array([0]))
assert abs(batch["reward"].item() - 2.8) < 1e-6  # 1 + .9*2
```

## 4.6 评估与录像

### `evaluate`

- 要求 episode 数能被 env 数整除；每轮每个槽收集一个 episode。
- IsaacLab reset 禁用随机 episode 起点；其他正常 reset。
- actor 评估走确定性均值动作。
- done 后该槽虽随 vector env 继续执行，但 return/length/success 都乘 `(1-dones)` 不再累计。
- `success_once` 是 episode 任意时刻成功；`success_end` 尝试从 final_info 读取末步成功。
- 返回平均 return、length、两类 success，最后 reset 环境。

### `record_video`

每一步先保存上一步拿到的 image，再 step/render；堆成预期 `(B,T,H,W,C)`，裁至 `video_length`，转 `(B,T,C,H,W)`。代码注释对中间 shape 有一处不一致，但最终 logger 按五维数组处理。不同 episode 长度没有 padding，多个轮次 `concatenate` 可能失败；`images` 的具体容器也依赖 wrapper。`num_episodes=0` 是可靠禁用方式。

## 4.7 日志

`create_logger` 按 `logger_type` 选择：

- `WandbTrainerLogger`：数值进入 `AverageMeterDict`；五维 NumPy 转 W&B GIF Video；其他对象作为 media；log 后外部训练循环 reset。
- `TensorboardTrainerLogger`：创建含实验/环境/seed/timestamp 的 run 路径并记录 YAML；数值 scalar；五维视频只取 batch 0，用 Pillow 编 GIF 后直接写 protobuf，绕过 moviepy。
- `AverageMeter` 维护 last/sum/count/avg，支持格式化；`AverageMeterDict.__getitem__` 对不存在键返回一个临时含 0 的 meter，但不会插入字典。

日志频率按 interaction step 判断，实际横轴使用 env step。若一个 logging window 内 actor 因 delay 只更新部分次数，均值只统计出现该 key 的更新。

## 4.8 checkpoint 一致性

agent checkpoint 目录包括：

```text
actor.pt              network + optimizer + scheduler
critic.pt             network + optimizer + scheduler
target_critic.pt      network（无 optimizer/scheduler）
temperature.pt        network + optimizer + scheduler
reward_normalizer.pt  G trace/max/running moments
agent_state.pt        actor-delay update_step + GradScaler state
replay_buffer.pt      可选，独立保存
```

恢复训练需要架构、维度、bins 和配置兼容。`load_optimizer=false` 时不恢复 agent update step/GradScaler，所以 actor delay 会从 0 重新计相位。`load_reward_normalizer=true` 但配置 `normalize_reward=false` 会 assert；路径缺文件也会 assert。

## 4.9 Hydra 配置解析

base defaults 先 `_self_`，再 `agent: flashSAC` 和 `env: mujoco`。常用派生量：

$$
T_{interaction}=N_{envstep}/N_{env},\qquad
T_{update}=T_{interaction}\times updates\_per\_interaction.
$$

配置表：

| 组 | 关键参数 | 默认/含义 |
|---|---|---|
| 实验 | project/entity/group/exp/seed/logger | TensorBoard、seed 0 |
| 规模 | `num_env_steps`, `num_*_envs` | 1M、各 1 |
| 时序 | gamma/n_step/UTD | .99/1/1 |
| replay | max/min/batch/device | 1M/10k/2048/cuda |
| actor | blocks/hidden/BC/noise/delay | 2/128/0/(2,16)/2 |
| critic | blocks/hidden/bins/range/tau | 2/256/101/[-5,5]/.01 |
| entropy | initial alpha/target sigma | .01/.15 |
| 优化 | LR init/peak/end | 3e-4/3e-4/1.5e-4 |
| runtime | compile/mode/AMP | true/auto/true |

`eval` resolver 调用 Python `eval`，只应加载可信配置/override；用户输入可执行表达式，不适合作为不受信任服务接口。

## 4.10 使用方式

基础运行：

```bash
uv run python train.py
```

CPU MuJoCo 推荐覆盖（与仓库性能说明一致）：

```bash
uv run python train.py \
  --overrides env=mujoco \
  --overrides env.env_name=HalfCheetah-v4 \
  --overrides agent.device_type=cuda \
  --overrides agent.buffer_device_type=cpu \
  --overrides agent.sample_batch_size=512 \
  --overrides agent.use_amp=false
```

GPU IsaacLab（必须把未使用 env 数设 null，并开启非对称观测时保持 checkpoint 一致）：

```bash
uv run python train.py \
  --overrides env=isaaclab \
  --overrides num_train_envs=1024 \
  --overrides num_eval_envs=null \
  --overrides num_record_envs=null \
  --overrides num_record_episodes=0 \
  --overrides agent.asymmetric_observation=true
```

断点恢复：

```bash
uv run python train.py \
  --overrides agent_load_path='models/.../step24400' \
  --overrides buffer_load_path='models/.../step24400'
```

IsaacLab 可视化使用 `play_isaaclab.py`：它重新 compose 同一配置、创建非 headless env、加载 agent，逐 episode 打印 return。必须传训练时相同网络参数；播放时 replay 可缩到 1，因为不采样。

## 4.11 scripts 与依赖边界

九个 shell script 为各 backend 提供 task 数组、seed 循环和推荐的并行度/device/batch/AMP overrides，应优先作为复现实验起点。`pyproject.toml` 支持 Python 3.10/3.11 两套 Torch/JAX pins；环境 extras 按需安装。IsaacLab 与 Genesis、HumanoidBench、`all` 明确冲突，需独立虚拟环境；ManiSkill/MetaWorld 固定到具体 git revision，增强复现但会错过上游修复。

开发检查为 `./bin/lint`，项目启用 120 列、Ruff、Black、严格 mypy；Genesis 自定义任务被 mypy override 整体忽略，那里需要更多运行测试补足静态保证。

