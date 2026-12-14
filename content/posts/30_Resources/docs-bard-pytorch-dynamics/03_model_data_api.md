---
title: "3. Model / Data / Chain 与公开 API"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard 的 Model / Data / Chain 与公开 API。"
summary: "bard 的 Model / Data / Chain 与公开 API。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 3
series_weight: 3
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 3. Model / Data / Chain 与公开 API

bard v0.3 起采用 **不可变 Model + 可变 Data**，所有计算经模块级自由函数完成。

---

## 目录

1. [设计动机](#1-设计动机)
2. [Chain：拓扑与惯量](#2-chain拓扑与惯量)
3. [Data：预分配工作区](#3-data预分配工作区)
4. [Model：预计算与算法绑定](#4-model预计算与算法绑定)
5. [公开 API 全函数解读](#5-公开-api-全函数解读)
6. [调用关系与典型工作流](#6-调用关系与典型工作流)
7. [边界与约束](#7-边界与约束)
8. [延伸阅读](#8-延伸阅读)

---

## 1. 设计动机

| 概念 | 是什么 | 为什么需要 | 解决什么问题 |
|------|--------|------------|--------------|
| **Model** | 机器人常量：树、惯量、Rodrigues 表、层级索引 | 训练中构型变、模型不变 | 避免每步重建树与常量 |
| **Data** | 容量为 `max_batch_size` 的张量竞技场 | GPU 上反复分配很贵 | 零分配热循环 |
| **惰性标志** | `_t_pc_valid` / `_xup_valid` / `_t_world_valid` | 算法子集不同 | 跳过无用树遍历 |
| **自由函数 API** | `bard.rnea(model, data, …)` | 对齐 Pinocchio 风格、便于 `torch.compile` 绑定 | 统一入口、无算法类状态爆炸 |

v0.3 **破坏性变更**：删除 `RobotDynamics`、`KinematicsState`、`ForwardKinematics` 等类；`build_chain_from_urdf` 不再公开。

---

## 2. Chain：拓扑与惯量

**文件**：`bard/core/chain.py`  
**角色**：在 Frame 树上做 BFS 展平，生成算法可用的索引张量；**不含** FK/动力学算法。

### 2.1 构造

```python
Chain(root_frame, floating_base=False, base_name="base", dtype=…, device=…)
```

- `floating_base=True` → `nq_base=7`, `nv_base=6`，否则均为 0。
- 立即调用 `_build_tree_structure()`。

### 2.2 `_build_tree_structure` 产出

| 字段 | 含义 |
|------|------|
| `frame_to_idx` / `idx_to_frame` | 名称 ↔ 节点下标 |
| `parents_indices` | 根→节点路径 |
| `joint_offsets` / `link_offsets` | 关节/连杆静态齐次偏移 |
| `axes` | `(n_joints, 3)` 关节轴 |
| `joint_indices` / `joint_type_indices` | 节点→关节、类型 |
| `parent_array` / `children_array` / `children_count` | 父子拓扑 |
| `topo_order` | BFS 拓扑序 |
| `spatial_inertias` | `(N,6,6)` |
| `low` / `high` | 关节限位缓存 |

另有 Python 列表副本（`parent_list` 等）供非编译路径使用。

### 2.3 空间惯量预计算 `_precompute_all_spatial_inertias`

对每个有 inertial 的连杆：COM 位姿 $(R,c)$、质量 $m$、$I_{\mathrm{rot}}=R I R^\top$，组装 [02](02_spatial_algebra.md) 中的 $I$。无惯量 → 零矩阵。**在 float64 中计算再转到 `dtype`**。

### 2.4 其它方法（完整）

| 方法 / 属性 | 行为 |
|-------------|------|
| `nq` / `nv` | `nq_base+n_joints` / `nv_base+n_joints` |
| `to(dtype, device)` | 迁移张量并刷新 Python 列表 |
| `get_generalized_coordinate_names(include_base=True)` | 基座 `*_tx…*_qz` + 关节名 |
| `get_generalized_velocity_names(include_base=True)` | 基座 `*_vx…*_wz` + 关节速度名 |
| `unpack_q(q)` / `unpack_v(v)` | 拆基座与关节；1D 会 unsqueeze |
| `pack_q(q_base, q_joints)` / `pack_v(...)` | 拼接 |
| `get_joints(exclude_fixed=True)` | `Joint` 列表 |
| `get_joint_parameter_names(exclude_fixed=True)` | `@lru_cache` 驱动关节名序 |
| `find_frame(name)` | 树搜索 |
| `get_frame_names(exclude_fixed=True)` | 稳定唯一名列表 |
| `get_frame_id(frame_name)` | `@lru_cache` → int |
| `ensure_tensor(value)` | Tensor/ndarray/list/dict → 设备/dtype |
| `clamp(joint_values)` | 夹到 `[low,high]` |
| `get_joint_limits()` / `get_joint_velocity_limits()` / `get_joint_effort_limits()` | 限位元组 |
| `_get_joints` / `_find_frame_recursive` / `_get_frame_names` | 静态递归辅助 |
| `_dict_to_tensor` / `_get_dict_elem_shape` | 按关节名的 dict → 张量 |
| `_get_joint_limits(param_name)` | `"limits"` \| `"velocity_limits"` \| `"effort_limits"` |
| `__str__` | `str(root_frame)` |

---

## 3. Data：预分配工作区

**文件**：`bard/core/data.py`  
**构造**：`Data(n_nodes, nv, max_batch_size=1024, dtype, device)`  
**无其它方法**——纯缓冲容器。

### 3.1 元数据标志

| 字段 | 含义 |
|------|------|
| `max_batch_size` | 缓冲容量上界 |
| `batch_size` | 最近一次实际 $B$ |
| `has_velocity` | 是否已写入 $v,vJ$ |
| `_t_pc_valid` / `_xup_valid` / `_t_world_valid` | 三层惰性缓存有效位 |
| `_q` | 供惰性 FK 使用的构型 |

### 3.2 缓冲一览

| 字段 | Shape | 用途 |
|------|-------|------|
| `T_pc` | `(Bmax,N,4,4)` | 父→子齐次变换 |
| `Xup` | `(Bmax,N,6,6)` | $\mathrm{Ad}(T_{\mathrm{pc}}^{-1})$ |
| `Xup_T` | `(Bmax,N,6,6)` | 连续存储的 $X_{\mathrm{up}}^\top$ |
| `S` | `(Bmax,N,6,1)` | 关节运动子空间 |
| `T_world` | `(Bmax,N,4,4)` | 世界位姿 |
| `v` / `vJ` | `(Bmax,N,6,1)` | 空间速度 / $S\dot q$ |
| `a` / `f` | `(Bmax,N,6,1)` | 加速度 / 力（RNEA；ABA 中 `f` 复用为科氏 $c$） |
| `I_composite` | `(Bmax,N,6,6)` | 复合惯量（CRBA） |
| `M` | `(Bmax,nv,nv)` | 质量矩阵 |
| `J_local` | `(Bmax,6,nv)` | 雅可比工作区 |
| `IA` / `pA` | ABA 铰接惯量与偏置力 |
| `U` / `d` / `u` | ABA 中间量 $U=IAS$，$d=S^\top U$，$u=\tau-S^\top pA$ |
| `qdd_out` / `tau_out` | 输出暂存 |
| `a_gravity_scratch` / `_cross_scratch` | 临时 |
| `_R33_scratch` / `_T_scratch` / `_T_inv_scratch` / `_Ad_scratch` | 变换暂存 |

算法始终切片 `[:batch_size]`。**$B > max_batch_size$ 会在 API 层抛 `ValueError`**。

---

## 4. Model：预计算与算法绑定

**文件**：`bard/core/model.py`（算法实现主体）

### 4.1 构造

```python
Model(chain: Chain, compile_enabled: bool = False, compile_kwargs: Optional[Dict] = None)
```

构建时预计算（摘要）：

1. `axes_norm`、`I_spatial`、默认 `gravity=[0,0,-9.81]`
2. `joint_offset_stack` / `link_offset_stack` → `T_static_pc = J_off @ L_off`
3. **Rodrigues 常量** $R^{(0)},A,B,t^{(0)},a,b$（见 [04](04_kinematics.md)）
4. `S_static`：局部扭转经 $\mathrm{Ad}(T_{\mathrm{link}})$ 映到子连杆
5. 雅可比用 `_jac_rotated_axis`、`_jac_p_offset`
6. `_compute_tree_levels()`：同深度批处理分组
7. `_build_fk_collapsed_paths()`：合并连续 fixed，供路径 FK/J
8. `_setup_callables()`：绑定 `_update_kinematics_fn` 等；若 `compile_enabled`，对运动学路径 `torch.compile`

### 4.2 生命周期与查询

| 方法 | 作用 |
|------|------|
| `create_data(max_batch_size=1024)` | 分配 `Data` |
| `to(dtype, device)` | 迁移并重建向量化常量与 callables |
| `enable_compilation(enabled=True, **kwargs)` | 开关编译（**当前仅运动学相关**） |
| `nq` / `nv` / `n_frames` / `n_joints` / `has_floating_base` | 属性 |
| `get_frame_id` / `get_frame_names` / `get_joint_names` / `get_joint_parameter_names` | 代理 Chain |
| `ensure_tensor` / `unpack_q/v` / `pack_q/v` | 代理 Chain |
| `joint_limits` | 限位 |

### 4.3 私有确保函数（惰性物化）

| 方法 | 物化内容 |
|------|----------|
| `_ensure_t_pc(data)` | 全体节点 $T_{\mathrm{pc}}$（Rodrigues / 棱柱 / 静态） |
| `_ensure_xup(data)` | $X_{\mathrm{up}},X_{\mathrm{up}}^\top,S$（依赖 T_pc） |
| `_ensure_t_world(data)` | 拓扑传播世界位姿 |
| `_get_root_t_world(data)` | 仅根位姿（重力坐标系） |

### 4.4 算法实现入口（由 API 转发）

| callable | 实现 |
|----------|------|
| `_update_kinematics_fn` | `_update_kinematics_impl`（可 compile） |
| `_fk_fn` | `_fk_impl` |
| `_jacobian_fn` / `_jacobian_standalone_fn` | 缓存 / 独立路径 |
| `_rnea_fn` / `_crba_fn` / `_aba_fn` | **不 compile**（当前源码） |
| `_spatial_acceleration_fn` | 可 compile |

细节见 [04](04_kinematics.md)、[05](05_dynamics.md)。

### 4.5 `Model` 方法全索引（含私有）

| 方法 | 类别 |
|------|------|
| `__init__` / `__str__` | 构造 |
| `nq` / `nv` / `joint_limits` | 属性 |
| `get_frame_id` / `get_frame_names` / `get_joint_names` / `get_joint_parameter_names` | 查询 |
| `ensure_tensor` / `unpack_q` / `unpack_v` / `pack_q` / `pack_v` | 坐标工具 |
| `create_data` / `to` / `enable_compilation` / `_setup_callables` | 生命周期 |
| `_init_vectorized_constants` / `_compute_tree_levels` / `_build_fk_collapsed_paths` | 构建期预计算 |
| `_ensure_t_pc` / `_ensure_xup` / `_ensure_t_world` / `_get_root_t_world` | 惰性物化 |
| `_update_kinematics_impl` / `_update_kinematics_functional` | 运动学更新 |
| `_fk_impl` | 路径 FK |
| `_jacobian_impl` / `_jacobian_standalone_impl` | 雅可比 |
| `_rnea_impl` / `_crba_impl` / `_aba_impl` / `_spatial_acceleration_impl` | 动力学 |

---

## 5. 公开 API 全函数解读

**文件**：`bard/api.py` + `bard.parsers.urdf.build_model_from_urdf`

### 5.1 `build_model_from_urdf`

```python
build_model_from_urdf(
    path,  # 文件系统路径（非 XML 字符串）
    *,
    floating_base=False,
    base_frame_name="floating_base",
    dtype=torch.float64,   # 解析默认 float64
    device="cpu",
    compile_enabled=False,
    compile_kwargs=None,
) -> Model
```

内部：`build_chain_from_urdf` → `Model(...)`。详见 [07](07_urdf_parsing.md)。

### 5.2 `create_data(model, max_batch_size=1024) -> Data`

等价于 `model.create_data(...)`。

### 5.3 `update_kinematics(model, data, q, qd=None) -> Data`

- `q`: `(B, nq)`；`qd`: `(B, nv)` 或 `None`
- `qd` 给定 → 算速度层；否则仅位置（够 FK/J/CRBA）
- 检查 `B ≤ max_batch_size`
- 原地修改 `data` 并返回同一对象（便于链式）

### 5.4 `forward_kinematics(model, data, frame_id, *, q=None) -> (B,4,4)`

| 模式 | 条件 | 行为 |
|------|------|------|
| Standalone | 传入 `q` | 路径折叠 FK，不全树缓存 |
| 惰性路径 | 无 `q` 且 `T_world` 无效但有 `_q` | 对 `_q` 做路径 FK |
| 缓存 O(1) | `T_world` 有效 | `data.T_world[:B, frame_id]` |

### 5.5 `jacobian(model, data, frame_id, *, q=None, reference_frame="world", return_pose=False)`

- `reference_frame ∈ {"world","local"}`
- Standalone：`q` 给定时路径上融合 FK+列构造；`local` 可能回退全树
- 返回 `(B,6,nv)`，或 `(J, T)` 若 `return_pose`

### 5.6 `rnea(model, data, qdd, *, gravity=None) -> (B,nv)`

- **要求** `data.has_velocity`（必须 `update_kinematics(..., qd)`）
- 默认重力 `[0,0,-9.81]`

### 5.7 `crba(model, data) -> (B,nv,nv)`

- 需先验 `update_kinematics`（至少位置）；内部 `_ensure_xup`

### 5.8 `aba(model, data, tau, *, gravity=None) -> (B,nv)`

- 要求速度缓存；Featherstone ABA 前向动力学

### 5.9 `spatial_acceleration(model, data, qdd, frame_id, *, reference_frame="world") -> (B,6)`

- 要求速度；**不含重力**（纯运动学加速度）
- 输出 `[linear; angular]`

---

## 6. 调用关系与典型工作流

### 缓存工作流（推荐：多算法同一步）

```python
from pathlib import Path
import torch
import bard

# 仓库根目录下运行
urdf = Path("examples/simple_arm.urdf")
model = bard.build_model_from_urdf(urdf).to(dtype=torch.float64)
data = bard.create_data(model, max_batch_size=64)
B, ee = 64, model.get_frame_id("end_effector_link")

q  = torch.rand(B, model.nq, dtype=torch.float64)
qd = torch.randn(B, model.nv, dtype=torch.float64)
qdd = torch.randn(B, model.nv, dtype=torch.float64)

bard.update_kinematics(model, data, q, qd)
T = bard.forward_kinematics(model, data, ee)       # O(1)
J = bard.jacobian(model, data, ee)
tau = bard.rnea(model, data, qdd)
M = bard.crba(model, data)
assert T.shape == (B, 4, 4) and J.shape == (B, 6, model.nv)
assert tau.shape == (B, model.nv) and M.shape == (B, model.nv, model.nv)
```

### 仅单帧 FK（无需 update）

```python
T = bard.forward_kinematics(model, data, ee, q=q)
```

### 示意图：惰性依赖

```text
update_kinematics(q)
        │
        ├─ 存 _q，清三层 valid
        │
        └─ 若给 qd ──► _ensure_xup ──► 层级传播 v, vJ

forward_kinematics ──► 需要 T_world 或路径 FK
jacobian           ──► _ensure_t_world（缓存模式）
crba / rnea / aba  ──► _ensure_xup
rnea / aba / spat. ──► 还要求 has_velocity
```

---

## 7. 边界与约束

1. **Batch 维必须在前**；标量构型请 `unsqueeze(0)`。
2. **同一 `Data` 不要跨线程无同步并发写**；多线程/多流水线请各建 `Data`。
3. **dtype/device**：先 `model.to(...)` 再 `create_data`，或保证 `q` 与 model 一致。
4. **编译**：`enable_compilation(True)` 当前编译 FK / Jacobian / update_kinematics / spatial_acceleration；RNEA/CRBA/ABA 保持 eager（外加可选 Triton）。
5. **autograd**：见 [08](08_performance_autograd.md)；需要梯度时走 functional 分配路径，更慢。

---

## 8. 延伸阅读

- Pinocchio Model/Data：https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/master/doxygen-html/
- MuJoCo `mjModel` / `mjData`：https://mujoco.readthedocs.io/
- 论文 §3.1 Tiered Lazy Evaluation、§3.5 Memory Layout — arXiv:2605.31481
