---
title: "5. 环境适配与机器人任务"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "FlashSAC 环境适配与机器人任务。"
summary: "FlashSAC 环境适配与机器人任务。"
tags: [FlashSAC, RL, robots]
categories: [docs FlashSAC]
series: [flashsac-docs]
weight: 5
series_weight: 5
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 5. 环境适配与机器人任务

[上一章：训练与数据](04-training-and-data.md) · [返回索引](README.md) · [下一章：API](06-api-reference.md)

## 5.1 统一边界

所有后端最终被适配成 Gymnasium `VectorEnv`：

```python
obs, info = env.reset()
next_obs, reward, terminated, truncated, info = env.step(actions)
```

对外约定是批量 NumPy 数组、连续 Box action、SameStep autoreset 和 `info["final_obs"]`。内部后端可能是 NumPy、Torch 或 JAX；wrapper 负责类型、空间、自动 reset、终止语义、渲染和非对称观测。

`create_envs` 强制 multiprocessing start method 为 `spawn`。CPU 后端各建 train/eval/record；GPU 后端已内部向量化。`extract_max_episode_steps` 通过 Sync/Async 以及 `_max_episode_steps`、`episode_length`、`max_episode_length` 多种属性探测 horizon。

## 5.2 CPU Gym 路径

`create_vec_env` 延迟构造每个子环境，seed 为 `seed+i`；多于一个 env 用 `AsyncVectorEnv`，单个用 `SyncVectorEnv`，均指定 SameStep。可选 `RescaleAction` 将策略 `[-1,1]` 映射到原动作范围。它沿 wrapper 链寻找已有 `TimeLimit`，再以显式或默认 horizon 包一层新 `TimeLimit`。

| 后端 | 构造/适配 | 特有行为 | 场景与边界 |
|---|---|---|---|
| MuJoCo | `gym.make(render_mode="rgb_array")` | 提供 random/TD3 参考分数常量，但训练未使用 | 标准连续控制；最轻量调试入口 |
| DMC | `suite.load` → Shimmy → optional FlattenObservation | 名称按第一个 `-` 拆 domain/task | state DMC；带额外连字符的任务名会拆分失败 |
| HumanoidBench | 注册后包渲染兼容 wrapper | 直接调用底层 mujoco renderer；package 任务禁用 policy path | 高维 humanoid；random/success 分数表仅供分析 |
| MyoSuite | 别名映射到十个 hand task | `solved` 改名 `success`，自定义离屏相机 | 肌骨手控制；构造函数收到 seed 但未显式 reset/seed |
| Meta-World | 旧 Sawyer API → Gymnasium terminated/truncated | dense/sparse、corner2 camera、EGL device env var | manipulation；要求 `MUJOCO_EGL_DEVICE_ID` 存在 |
| D4RL | Gym v0.26 compatibility env | 可提取离线 dataset 和标准化分数 | helper 存在，但在线 train 不自动预载 dataset |

### D4RL 数据提取

逐步将旧 dataset 转成统一 transition：terminal 的 next observation 置零；timeout transition 直接跳过；普通步用下一数组项。这样避免跨 timeout 串 episode，但 terminal 的零 next state 只有在 terminated mask 正确使用时安全。`get_normalized_score` 将 D4RL 分数乘 100。

### `RepeatAction`

独立 wrapper 重复同一动作最多 `action_repeat` 次，累计 reward、以新 info 覆盖/合并旧 info，遇 terminated/truncated 提前停。当前环境工厂没有接入它；若手动使用，相当于改变 control timestep 和有效 gamma，需同步调 horizon/discount。

## 5.3 IsaacLab

`IsaacLabVectorEnv` 启动唯一 `SimulationApp`，解析 task cfg、设置 seed/设备/env 数，再 `gym.make`。action bounds 无法可靠从环境读取，故 12 个已知任务硬编码 1 或 3，未知任务警告后用 1。

### observation

IsaacLab 原始 observation dict 至少有 `policy`，可选 `critic`。有 critic 时对外拼成 `[policy,critic]`，space shape 也为两者相加；info 给出 `actor_observation_size` 与 `asymmetric_obs`。这正好满足 agent 的前缀 slice 契约。

### reset/step

训练 reset 默认把各 env 的 `episode_length_buf` 随机散布到 horizon 内，避免 1024 个环境同时 timeout 形成尖峰；评估显式关闭。step 把 NumPy action 转 CUDA tensor，先 clamp `[-1,1]` 再乘 bounds。wrapper 丢弃上游 info，重建 timeouts/critic info，并把当前 `obs` 当 `final_obs`。源码注释承认 IsaacLab API 无法取得 raw final observation，因此 done 槽可能实际是 reset observation，会给 bootstrap 数据带偏差。

`close` 当前 no-op，`render` 明确抛 `NotImplementedError`；训练/eval/record 又共享同一实例。因此使用默认 `record_video` 不可行，推荐 `num_record_episodes=0`，可视化走 `play_isaaclab.py` 的 SimulationApp viewport。

## 5.4 ManiSkill

`ManiSkillVectorEnv` 包装原生 Torch `BaseEnv`：定义 batch spaces、SameStep metadata、可选 NumPy 转换。step 把标量 bool done 转 tensor；默认 `ignore_terminations=True`，把任务 termination 清零，任务被当作只在 TimeLimit 停止的 infinite-horizon 问题。done 时 clone final obs/info，只 reset 指定 env indices，并产生 Gymnasium 风格 final masks。

工厂使用 `reward_mode="normalized_dense"`、RGB array 和 224×224 human camera。虽然渲染是 RGB，算法 observation 仍由环境的 state space 决定；当前网络不编码图片。`reset` 中构造的局部 `mask` 没再使用，是无效代码。`single_observation_space` 被重复赋值一次，无行为影响。

## 5.5 MuJoCo Playground / MJX

该后端是 JAX 状态函数式环境：

1. registry 取默认 cfg；可关闭 humanoid push；domain randomization 开关当前直接 `NotImplementedError`。
2. wrapper 顺序为 `VmapWrapper → EpisodeWrapper → AutoResetWrapper`。
3. `AutoResetWrapper.reset` 缓存 first data/obs；step 先清旧 done，执行后保存 `final_obs`，done 槽再用 first state/obs替换，实现 SameStep。
4. `MujocoPlaygroundEnv` JIT reset/step，维护 PRNG key 与 states；JAX tree/array 转 NumPy。

若 observation size 是 dict，则策略观测为 `state`，对外训练 observation 却用 `privileged_state`，并通过 info 告诉 agent actor size。`extract_infos` 用 `state.info["truncation"]` 拆 `state.done` 为 termination 与 truncation，合并 state info/metrics。

render 只支持 `num_envs=1`；Joystick 任务使用 track camera。JAX 编译缓存固定放 `/tmp/jax_cache`。

## 5.6 Genesis 总 wrapper

`get_genesis_env` 路由 `go2-walk`、`go2-backflip`、`panda-grasp`、`go2-walk_easy`。`GenesisVectorEnv` 从自定义 env 的 cfg 推 spaces：若有 privileged observation，就拼 actor + privileged 并报告 actor shape；action range 依据是否 rescale 设为 1 或环境 action range。

reset/step 适配 Genesis 自定义的 `(obs, privileged_obs, reward, reset, extras)` 风格，拼观测、区分 `time_outs` 为 truncation，其他 reset 为 termination，整理 `final_obs` 并可转 NumPy。`call` 反射调用底层方法，`render` 转换帧。train/eval/record 共享同一 Genesis env，评估 reset 会改变训练状态；定期 eval 与交互并非真正隔离。

## 5.7 Go2 基类：动力学、观测与随机化

`Go2BaseEnv` 是完整 GPU 批量四足基类：创建 scene/terrain/robot/camera，解析 link/DOF indices，设置 PD，分配状态/历史/接触/episode/reward buffers。

### 控制

高层 policy action 先 clip，再映射目标关节角：

$$
q^{des}=q^{default}+s_a a.
$$

显式 PD torque 为

$$
\tau=k_p(q^{des}-q)-k_d\dot q,
$$

并受 motor strength/offset、随机 kp/kd 和力矩限制影响。`decimation=4` 表示每个 policy step 执行四个 physics/control 子步；可模拟 action latency。

### 状态与观测

每步更新 base pose/velocity、body-frame velocity、projected gravity、DOF 状态、接触力、脚位置与 air time。walk actor observation 默认 45 维：base angular velocity 3、projected gravity 3、commands 3、DOF position error 12、DOF velocity 12、last action 12。privileged observation 默认 60 维，加入线速度和 domain parameters 等，具体拼接以 `compute_observations` 为准。

`_prepare_obs_noise` 按各 component scale 形成向量；非 eval 模式可注入 uniform noise。command 定时重采样线速度和 yaw/heading。termination 检查 base 接触、姿态、高度和 timeout。

### domain randomization

- `_randomize_link_friction`：地面/链路摩擦；
- `_randomize_base_mass`：附加 base mass；
- `_randomize_com_displacement`：质心偏移；
- `_randomize_motor_strength/offset`：执行器比例与零偏；
- `_randomize_kp/kd`：控制增益比例；
- `_randomize_rigids/_randomize_controls`：组合入口。

这些随机量既训练鲁棒性，也可成为 privileged critic 输入，适用于 sim-to-real。代价是学习问题更难；eval 模式应固定或关闭随机化。

### 四元数工具

`wrap_to_pi` 归一化角度；inverse/conjugate、quat↔Euler、angle-axis、multiply、apply、yaw-only apply、transform 实现坐标系转换。代码采用标量在前 `[w,x,y,z]`，与某些库的 `[x,y,z,w]` 不同，移植时必须核对。

## 5.8 Genesis 任务对比

| 任务 | 动作/观测 | horizon/控制 | 主要奖励 | 用途 |
|---|---|---|---|---|
| `go2-walk` | 12 关节；45 actor/60 privileged | 20s, 50Hz, decimation 4 | xy/yaw 跟踪、姿态、高度、力矩、碰撞、air time、动作平滑 | 鲁棒 locomotion / sim-to-real |
| `go2-backflip` | 12；60/64 | 2s | 分阶段 pitch/竖直速度、目标姿态/高度、对称、脚位置 | 有时间相位的动态技能 |
| `go2-walk_easy` | 12；扁平 state，无 privileged | 20ms control | 跟踪、竖速、动作率、默认姿态、高度 | 简化示例/快速验证 |
| `panda-grasp` | 6D Cartesian delta；14 state | 3s, 10ms | gripper/object keypoints 距离、table-contact penalty | 操作与 IK 示例（实际更像 reach/pre-grasp） |

### `Go2WalkEnv` 奖励

- tracking linear/yaw：通常用命令误差平方的指数核 $\exp(-\|e\|^2/\sigma)$；
- vertical linear、xy angular、orientation、torque、DOF velocity/acceleration、action rate、base height：软惩罚；
- collision：指定非足 link 接触；termination：非 timeout 失败；position limits：越界距离；feet air time：首次着地奖励长步幅。

所有 reward scale 在准备阶段乘 `dt`，使总 episode reward 对 control frequency 较不敏感。scale 为 0 的 reward function 会被移除/不贡献，具体由 `_prepare_reward_function` 实现。

### `Go2BackflipEnv`

继承 walk，但 reset 固定较低 base、清更多历史。observation 加当前/上一步动作和多尺度 phase sin/cos。只按 horizon termination，让摔倒仍可学习完整动作序列。奖励按时间窗塑形：0.5–1.0s pitch angular velocity，0.5–0.75s vertical lift；目标 quaternion 从 phase 生成完整 2π pitch；另惩罚 yaw angular velocity、非目标高度、左右动作不对称、gravity-y、脚横向距离和过早抬脚。

### `Go2WalkEasyEnv`

独立于基类，直接创建 plane/Go2、PD 与 buffers。`step` 应用可能延迟的目标关节位置、更新状态、观测、reward、timeout/reset；`reset_idx` 随机命令与 DOF/base；render 用 floating camera。它没有 domain randomization 与 asymmetric critic，是理解最短 Genesis 路径。

### `FrankaPandaGraspEnv` 与 `Manipulator`

动作是 3D 平移 + 3D 旋转增量，经每维 0.05 scale。随机化 box xy/yaw，observation 拼 finger-to-object 位置差、finger quat、object position/quat，共 14 维。七个轴向 keypoints 在 finger 与 object frame 转世界坐标，奖励 $\exp(-\sum_k\|p_k^f-p_k^o\|)$；开指状态偏差作为 table contact proxy。

`Manipulator` 设置 Franka 9 DOF PD/力矩限制，支持：

- Genesis 内建 pose IK：delta Euler → relative quaternion → target pose；
- damped least squares：
  $$
  \Delta q=J^T(JJ^T+\lambda^2I)^{-1}\Delta x,
  $$
  默认 $\lambda=.01$；
- goal pose、开/闭夹爪，以及 base/end-effector/左右/中心 finger pose properties。

当前 task 始终 `open_gripper=True`、box fixed 且 collision false，故不会真正闭合并抬起物体；名称是 grasp，但训练目标更准确说是对齐预抓取位姿。

## 5.9 新增环境的最小契约

```python
import gymnasium as gym
import numpy as np

class MyEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (4,), np.float32)
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(12, np.float32), {}
    def step(self, action):
        obs = np.zeros(12, np.float32)
        return obs, 0.0, False, False, {}
```

然后在 `create_vec_env.make_one_env` 增加 lazy-import 分支，并提供 horizon/渲染。若是 GPU 内部向量环境，则仿照 ManiSkill/Genesis 单独实现 VectorEnv，确保：空间已 batch、done 槽有 final obs、类型最终可被 `np.array`、info 中 asymmetric actor size 正确、train/eval 状态隔离或明确共享限制。

