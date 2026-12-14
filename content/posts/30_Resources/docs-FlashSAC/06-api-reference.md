---
title: "6. 完整模块与 API 清单"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "FlashSAC 完整模块与 API 清单。"
summary: "FlashSAC 完整模块与 API 清单。"
tags: [FlashSAC, RL, robots]
categories: [docs FlashSAC]
series: [flashsac-docs]
weight: 6
series_weight: 6
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 6. 完整模块与 API 清单

[上一章：环境](05-environments.md) · [返回索引](README.md) · [下一章：参考资料](07-references.md)

本章是覆盖核对表。`✓` 表示默认 FlashSAC 主路径可达，`○` 表示按后端/配置可达，`△` 表示辅助、调试或当前未接线，`✗` 表示注释掉/未实现。构造函数、forward 和属性也逐项列出，避免“只解释类名”。

## 6.1 入口、类型、agent 工厂

| 文件 | 符号 | 状态与职责 |
|---|---|---|
| `train.py` | `run` | ✓ 完整训练生命周期；模块 main 解析 config path/name/重复 overrides |
| `play_isaaclab.py` | `play` | ○ 非 headless IsaacLab checkpoint 播放与 episode return |
| `types.py` | `NDArray`, `F32NDArray`, `Tensor` | ✓ NumPy/JAX/Torch 联合类型别名 |
| `agents/__init__.py` | `create_agent` | ✓ OmegaConf 转 dict；路由 random/FlashSAC |
| `base_agent.py` | `BaseAgent.__init__` | ✓ 保存 observation/action space 与 config |
| 同上 | `sample_actions`, `process_transition`, `can_start_training`, `update` | ✓ 交互、数据、ready、训练抽象方法 |
| 同上 | `save`, `save_replay_buffer`, `load`, `load_replay_buffer`, `get_metrics` | ✓ 持久化/诊断抽象方法 |
| 同上 | `observation_space`, `action_space`, `cfg` | ✓ 只读 properties |
| `random_agent.py` | `RandomAgent.__init__` | ○ 无训练随机基线 |
| 同上 | `sample_actions` | ○ 每 env 调 space.sample 后 stack/reshape；多维 action 的 reshape 行为需核对 |
| 同上 | 其余八个接口方法 | △ process/save/load 均 no-op；ready 恒真；update/metrics 空 dict |

## 6.2 FlashSAC agent、更新、网络

| 文件 | 符号 | 状态与职责 |
|---|---|---|
| `flashSAC/agent.py` | `FlashSACConfig` | ✓ 38 项强类型配置 dataclass |
| 同上 | `_init_flashsac_networks` | ✓ 建 actor/双 critic/target/temp、Adam、scheduler、compile/EMA |
| 同上 | `_build_truncated_zeta_cdf` | ✓ 幂律 PMF→CDF |
| 同上 | `_sample_integer_from_cdf` | ✓ inverse-CDF 标量正整数采样 |
| 同上 | `_sample_flashsac_actions` | ✓ 确定性或重复 Gaussian 噪声动作 |
| 同上 | `_update_networks` | ✓ 延迟 actor/temp + critic + target EMA 编排 |
| 同上 | `_resolve_compile_mode` | ✓ 按 Torch 版本解析 auto |
| 同上 | `FlashSACAgent.__init__` | ✓ 维度/目标熵/device/network/scaler/noise/normalizer/replay 初始化 |
| 同上 | `sample_actions`, `process_transition`, `can_start_training`, `update` | ✓ 详见第 3 章 |
| 同上 | `save`, `save_replay_buffer`, `load`, `load_replay_buffer` | ✓ 完整 checkpoint/replay 生命周期 |
| 同上 | `get_metrics` | △ 当前恒空 |
| `flashSAC/update.py` | `add_prefix_to_keys` | ✓ 日志 key namespace |
| 同上 | `_select_min_q_log_probs` | ✓ 按期望 Q 选择整分布 |
| 同上 | `_compute_categorical_td_target` | ✓ soft n-step C51 投影 |
| 同上 | `update_actor` | ✓ SAC+可选 BC、AMP、LR、单位投影 |
| 同上 | `update_critic` | ✓ target 分布、双 CE、AMP、LR、单位投影 |
| 同上 | `update_target_network` | ✓ EMA wrapper |
| 同上 | `update_temperature` | ✓ 目标熵 temperature update |
| `flashSAC/network.py` | `FlashSACActor.__init__` | ✓ embedder、residual encoder、RMS、policy head |
| 同上 | `get_mean_and_std`, `forward` | ✓ 快速交互参数路径；训练采样路径 |
| 同上 | `FlashSACDoubleCritic.__init__`, `forward` | ✓ 融合双 categorical Q |
| 同上 | `FlashSACTemperature.__init__`, `forward` | ✓ log alpha 参数与 exp |

## 6.3 层和通用训练容器

| 类/文件 | 方法 | 职责 |
|---|---|---|
| `UnitLinear` | `__init__`, `forward`, `normalize_parameters` | 正交无 bias 线性；L2 行投影 |
| `UnitBatchNorm` | `__init__`, `forward`, `normalize_parameters` | 显式 training BN；affine 联合范数投影 |
| `UnitRMSNorm` | `__init__`, `forward`, `normalize_parameters` | RMSNorm；scale 投影 |
| `FlashSACEmbedder` | `__init__`, `forward` | input BN→linear |
| `FlashSACBlock` | `__init__`, `forward` | 4× expansion 双层 BN-ReLU residual |
| `NormalTanhPolicy` | `__init__`, `get_mean_and_std`, `forward` | 有界 log-std、rsample、tanh/log-Jacobian |
| `EnsembleUnitLinear` | `__init__`, `forward`, `normalize_parameters` | einsum N 路线性/投影 |
| `EnsembleUnitBatchNorm` | `__init__`, `forward`, `normalize_parameters` | 每 ensemble batch stats/running stats/投影 |
| `EnsembleUnitRMSNorm` | `__init__`, `forward`, `normalize_parameters` | N 路 RMS/投影 |
| `EnsembleFlashSACEmbedder` | `__init__`, `forward` | N 路 embedder |
| `EnsembleFlashSACBlock` | `__init__`, `forward` | N 路 residual block |
| `EnsembleCategoricalValue` | `__init__`, `forward` | bins buffer、log-softmax、期望 value |
| `utils/network.py::Network` | `__init__` | 包装 module/optimizer/scheduler/compile/norm/EMA |
| 同上 | `normalize_parameters`, `ema_update_parameters` | 无梯度执行预构造闭包 |
| 同上 | `__call__`, `apply` | forward 与命名方法反射调用 |
| 同上 | `save`, `load` | network/optimizer/scheduler/update_step；部分参数加载 |
| `utils/distribution.py` | `safe_tanh_log_det_jacobian` | 稳定 tanh 变量变换 |

## 6.4 奖励、调度和 metric

| 文件 | 符号 | 状态与职责 |
|---|---|---|
| `reward_normalization.py` | `_update_reward_stats` | ✓ done-aware discounted trace 与历史 max |
| 同上 | `_scale_reward` | ✓ 方差/max-bound 双除数 |
| 同上 | `_update_mean_var_count_from_moments` | ✓ 并行 moments 合并 |
| 同上 | `RewardNormalizer.__init__`, `update_reward_stats`, `normalize_rewards` | ✓ 状态与在线 API |
| 同上 | `RewardNormalizer.save`, `load` | ✓ 统计 checkpoint |
| 同上 | `RunningMeanStd.__init__`, `update` | ✓ mean/var/count wrapper |
| `scheduler.py` | `cyclic_exponential_decay_scheduler`/内层 `scheduler` | △ 周期 log-space decay |
| 同上 | `warmup_cosine_decay_scheduler`/内层 `scheduler` | ✓ 主 LR schedule |
| 同上 | `linear_decay_scheduler`, `constant_value_scheduler` 及闭包 | △ 可复用 schedule |
| `tree.py` | `tree_map`, `tree_leaves`, `tree_filter` | △ 嵌套 dict/list/tuple 变换、叶子、regex 过滤 |
| `metric.py` | `flatten_dict`, `add_prefix_to_dict`, `sum_all_values_in_pytree` | △ 日志结构辅助 |
| 同上 | `get_pnorm`, `get_gnorm`, `get_effective_lr` | △ 参数/梯度/相对有效步长；当前未接线 |
| 同上 | `get_scaler_statistics`, `add_all_key` | △ scaler 统计、kernel/bias 聚合 |
| 同上 | `get_dormant_ratio` | △ 归一化平均 activation 的 dormant 百分比 |
| 同上 | `get_rank` | △ 五种 SVD rank 指标 |
| 同上 | `get_feature_norm` | △ 每层期望 L2 与总范数 |
| 同上 | `get_critic_featdot` | △ DR3 特征点积；与当前 forward API 不兼容 |
| 同上 | `get_last_layer`/内层 `extract_number` | △ 按数值后缀选最后层 |
| 同上 | `print_num_parameters`, `get_num_parameters_dict` | △ 总参数打印/逐层计数 |

## 6.5 buffer

| 类/文件 | 方法/函数 | 状态与职责 |
|---|---|---|
| `BaseBuffer` | `__init__` | ✓ 保存 spaces、n、gamma、容量与 batch |
| 同上 | `__len__`, `reset`, `add`, `can_sample`, `sample`, `save`, `get_observations` | ✓ 七个抽象方法 |
| `TorchUniformBuffer` | `__init__`, `__len__`, `reset` | ✓ device 规范化与 tensor 预分配 |
| 同上 | `_to_tensor`, `_get_n_step_prev_transition`, `add` | ✓ 转换、n-step、环形批量写 |
| 同上 | `can_sample`, `sample`, `get_observations` | ✓ ready、均匀抽样、有效观测 view |
| 同上 | `save`, `load` | ✓ tensor dataset+pointer 持久化 |
| `torch_buffer.py` | `_numpy_dtype_to_torch` | ✓ dtype 映射，未知回退 float32 |
| `NpyUniformBuffer` | `__init__`, `__len__`, `reset` | △ NumPy 预分配 |
| 同上 | `_get_n_step_prev_transition`, `add`, `can_sample`, `sample` | △ NumPy n-step/环形/均匀采样 |
| 同上 | `save`, `get_observations` | △ pickle 和有效 slice |
| `NpyPrioritizedBuffer` | 全部方法 | ✗ 类在字符串注释中，不是运行代码 |
| `buffers/__init__.py` | `create_buffer` | △ 仅 numpy/uniform 有效；jax/torch 未实现 |
| `buffers/utils.py` | `fast_uniform_sample` | △ 分层近似均匀索引；`max_size<num_samples` 时 interval 0 会报错 |
| `SegmentTree` | `__init__`, `_update_nodes`, `_propagate`, `_propagate_index` | △ sum tree 初始化/向上更新 |
| 同上 | `update`, `_update_index`, `add` | △ 批量/单点/circular leaf 更新 |
| 同上 | `_retrieve`, `find`, `total`, `max` | △ inverse prefix sum 与 properties |

## 6.6 环境工厂、适配器、评估与日志

| 文件/类 | 符号 | 状态与职责 |
|---|---|---|
| `envs/__init__.py` | `extract_max_episode_steps` | △ 多 wrapper horizon 探测 |
| 同上 | `create_envs`, `create_vec_env`/内层 `make_one_env`/`extract_predefined_max_episode_steps` | ✓ 后端总路由、CPU vector factory |
| 同上 | `create_dataset`, `get_normalized_score` | △ 仅 D4RL |
| `dmc.py` | `make_dmc_env` | ○ DMC→Shimmy→flatten |
| `d4rl.py` | `make_d4rl_env`, `make_d4rl_dataset`, `get_d4rl_normalized_score` | ○ 兼容环境、离线转换、百分制 |
| `mujoco.py` | `make_mujoco_env`, 两个 score dict | ○ 标准 env 与参考常量 |
| `humanoid_bench.py` | `HBGymnasiumVersionWrapper.__init__`, `render`; `make_humanoid_env` | ○ 渲染兼容与构造；两个 score dict |
| `myosuite.py` | `MyosuiteGymnasiumVersionWrapper.__init__`, `step`, `render`; `make_myosuite_env` | ○ success/渲染兼容、别名构造 |
| `metaworld.py` | `MetaWorldtoGymnasium.__init__`, `device`, `unwrapped`, `reset`, `step`, `render`, `close` | ○ 完整旧 API bridge |
| 同上 | `make_metaworld_env` | ○ dense/sparse、task lookup、TimeLimit |
| `wrappers/repeat_action.py` | `RepeatAction.__init__`, `step` | △ action repeat/累计 reward |
| `evaluation.py` | `evaluate`, `record_video` | ✓ 指标与 `(B,T,C,H,W)` 视频 |
| `common/__init__.py` | `create_logger` | ✓ wandb/tensorboard 路由 |
| `WandbTrainerLogger` | `__init__`, `update_metric`, `log_metric`, `reset` | ○ 聚合与 W&B media |
| `TensorboardTrainerLogger` | 同四方法 | ✓ scalar 与 GIF protobuf |
| `AverageMeter` | `__init__`, `reset`, `update`, `__format__` | ✓ 数值均值 |
| `AverageMeterDict` | `__init__`, `__getitem__`, `update`, `reset`, `values`, `averages` | ✓ 命名 meter 集合 |

## 6.7 GPU vector wrappers

| 类/文件 | 方法 | 职责 |
|---|---|---|
| `isaaclab.py` | `recursive_to_numpy` | ○ Torch 容器递归转 NumPy |
| `IsaacLabVectorEnv` | `__init__`, `reset`, `step`, `close`, `render` | ○ App/task/spaces、随机 horizon、action scale；close no-op/render 未实现 |
| 同上 | `make_isaaclab_env` | ○ bounds lookup 与 device |
| `maniskill.py` | `recursive_to_numpy` | ○ Torch 容器转换 |
| `ManiSkillVectorEnv` | `__init__`, `device`, `base_env`, `unwrapped` | ○ 包装状态与 properties |
| 同上 | `reset`, `step`, `close`, `call`, `render` | ○ 局部 reset、SameStep final 数据、反射/渲染 |
| 同上 | `make_maniskill_env` | ○ normalized dense + RGB factory |
| `mujoco_playground.py` | `recursive_to_numpy` | ○ JAX 容器转换 |
| `AutoResetWrapper` | `reset`, `step`/内层 `where_done` | ○ 缓存初态、保存末态、SameStep 替换 |
| `MujocoPlaygroundEnv` | `__init__`, `unwrapped`, `reset`, `step`, `extract_infos`, `close`, `render` | ○ JIT state、语义转换、单 env render |
| 同上 | `make_mujoco_playground_env` | ○ cfg/randomization guard/wrapper chain |
| `genesis.py` | `recursive_to_numpy` | ○ Torch 容器转换 |
| `GenesisVectorEnv` | `__init__`, `device`, `base_env`, `unwrapped`, `reset`, `step`, `close`, `call`, `render` | ○ 自定义 Genesis→VectorEnv 完整 bridge |
| 同上 | `make_genesis_env` | ○ task factory + wrapper |

## 6.8 Genesis 任务完整符号表

### `genesis_envs/__init__.py`

`get_genesis_env`：四 task 名路由，未知名 `ValueError`。

### `go2_base.py`

| 组 | 完整符号 | 作用 |
|---|---|---|
| 数学 | `wrap_to_pi`, `gs_rand_float`, `gs_inv_quat`, `gs_transform_by_quat`, `gs_quat2euler`, `gs_euler2quat`, `gs_quat_from_angle_axis`, `normalize`, `gs_quat_mul`, `gs_quat_apply`, `gs_quat_apply_yaw`, `gs_quat_conjugate` | 角度、随机数、四元数/向量坐标变换 |
| 构造 | `Go2BaseEnv.__init__`, `_prepare_reward_function`, `_init_buffers` | scene/robot/terrain/control/reward/index 与全部 batch buffer |
| 状态控制 | `_update_buffers`, `_compute_torques`, `_compute_target_dof_pos` | 物理状态刷新、PD torque、action→target q |
| episode | `check_termination`, `compute_reward`, `get_observations`, `get_privileged_observations`, `post_physics_step`, `compute_observations`, `_prepare_obs_noise`, `_resample_commands`, `reset_idx`, `reset`, `step` | 终止、reward、obs、command、reset 和主 step |
| 随机化 | `_randomize_rigids`, `_randomize_controls`, `_randomize_link_friction`, `_randomize_base_mass`, `_randomize_com_displacement`, `_randomize_motor_strength`, `_randomize_motor_offset`, `_randomize_kp`, `_randomize_kd` | sim-to-real domain/control randomization |
| 可视化 | `_draw_debug_vis`, `_set_camera`, `render` | debug geometry、相机、帧 |

### `go2_walk.py`

`Go2WalkEnv` 定义全部奖励：`_reward_tracking_lin_vel`, `_reward_tracking_ang_vel`, `_reward_lin_vel_z`, `_reward_ang_vel_xy`, `_reward_orientation`, `_reward_torques`, `_reward_dof_vel`, `_reward_dof_acc`, `_reward_action_rate`, `_reward_base_height`, `_reward_collision`, `_reward_termination`, `_reward_dof_pos_limits`, `_reward_feet_air_time`。模块 `get_cfgs` 返回 env/obs/reward/command 四组配置，`get_env` 初始化 Genesis 并构造任务。

### `go2_backflip.py`

数学函数：`gs_inv_quat`, `gs_transform_by_quat`, `gs_quat_from_angle_axis`, `normalize`, `gs_quat_mul`, `gs_quat_apply`, `gs_quat_conjugate`。`Go2BackflipEnv` 覆盖 `reset_idx`, `compute_observations`, `check_termination`，奖励为 `_reward_orientation_control`, `_reward_ang_vel_y`, `_reward_ang_vel_z`, `_reward_lin_vel_z`, `_reward_height_control`, `_reward_actions_symmetry`, `_reward_gravity_y`, `_reward_feet_distance`, `_reward_feet_height_before_backflip`, `_reward_collision`。另有 `get_cfgs`, `get_env`。

### `go2_walk_easy.py`

`gs_rand_float`；`Go2WalkEasyEnv` 的 `__init__`, `_resample_commands`, `step`, `update_states`, `compute_observations`, `get_observations`, `get_privileged_observations`, `reset_idx`, `reset`, `render`；奖励 `_reward_tracking_lin_vel`, `_reward_tracking_ang_vel`, `_reward_lin_vel_z`, `_reward_action_rate`, `_reward_similar_to_default`, `_reward_base_height`；以及 `get_cfgs`, `get_env`。

### `panda_grasp.py`

`FrankaPandaGraspEnv`：`__init__`, `_init_buffers`, `reset_idx`, `reset`, `step`, `get_privileged_observations`, `is_episode_complete`, `get_observations`, `rescale_action`, `_reward_keypoints`, `_reward_table_contact`, `_to_world_frame`, 静态 `get_keypoint_offsets`, `render`。

`Manipulator`：`__init__`, `set_pd_gains`, `_init`, `reset`, `reset_home`, `apply_action`, `_gs_ik`, `_dls_ik`, `go_to_goal`, `open_gripper`, `close_gripper`；properties `base_pos`, `ee_pose`, `left_finger_pose`, `right_finger_pose`, `center_finger_pose`。模块另有 `get_cfgs`, `get_env`。

## 6.9 配置和脚本清单

- `configs/flashSAC_base.yaml`：实验、logger、路径、总 env steps、env 数、评估/录像、gamma/n-step/UTD、所有频率与 defaults。
- `configs/agent/flashSAC.yaml`：`FlashSACConfig` 的全部字段；`random.yaml` 为随机 agent 的宽松配置。
- 十个 env 配置文件：`d4rl`, `dmc`, `genesis`, `humanoid_bench`, `isaaclab`, `maniskill`, `metaworld`, `mujoco`, `mujoco_playground`, `myosuite`；共有名称、seed、env 数、rescale/horizon，MJP 多两个 randomization 开关。
- 九个运行脚本（不含 D4RL）：`run_dmc`, `run_genesis`, `run_humanoid_bench`, `run_isaaclab`, `run_maniskill`, `run_mujoco`, `run_mujoco_playground`, `run_myosuite`；任务/seed 循环和性能 overrides。
- `results/` 五类实验：state CPU/GPU sim、visual RL、architecture/exploration/scaling ablation、sim-to-real。仓库提供 CSV 与主页图，不含在训练代码中自动重绘这些论文图的脚本。
