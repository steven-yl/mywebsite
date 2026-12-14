---
title: "6. 数据结构与变换库（structures / transforms）"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard 数据结构与变换库（structures / transforms）。"
summary: "bard 数据结构与变换库（structures / transforms）。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 6
series_weight: 6
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 6. 数据结构与变换库（structures / transforms）

> **`bard.transforms` 原理专章**（约定、公式、每个文件/函数的作用与推导）：请读 **[06b_transforms.md](06b_transforms.md)**。  
> 本章保留 structures 全解读，以及对 transforms 的**速查表**；细节以 06b 为准。

---

## 目录

1. [模块边界](#1-模块边界)
2. [structures：Joint / Link / Visual / Frame](#2-structuresjoint--link--visual--frame)
3. [transforms 速查（详见 06b）](#3-transforms-速查详见-06b)
4. [与动力学核心的关系](#4-与动力学核心的关系)
5. [示例](#5-示例)
6. [延伸阅读](#6-延伸阅读)

---

## 1. 模块边界

| 包 | 职责 | 不负责 |
|----|------|--------|
| `bard.structures` | URDF 语义对象、树节点、关节运动生成 | 批处理缓存、RNEA |
| `bard.transforms` | SE(3)/SO(3) 工具（源自 pytorch3d，**左乘**） | 机器人拓扑 |

解析阶段用 structures + transforms 建树；`Chain`/`Model` 把偏移抽成张量后，热路径 **不再** 每步调用 `Frame.get_transform`（改用 Rodrigues 常量）。

---

## 2. structures：Joint / Link / Visual / Frame

导出：`Frame`, `Joint`, `Link`, `Visual`。

### 2.1 `Joint`

**是什么**：连接父、子坐标系的单自由度（或固定）铰。  
**类型**：仅 `"fixed"` | `"revolute"` | `"prismatic"`（`TYPES` 类属性）。

| 属性 | 含义 |
|------|------|
| `name` | 关节名 |
| `offset` | `Transform3d`，URDF `<origin>` |
| `joint_type` | 类型 |
| `axis` | 单位轴 `(3,)`，默认 z |
| `limits` / `velocity_limits` / `effort_limits` | 可选 `(lo, hi)` |

| 方法 | 行为 |
|------|------|
| `__init__(...)` | 校验类型；归一化轴；非法类型 → `RuntimeError` |
| `to(dtype, device)` | 迁移 `axis` 与 `offset` |
| `clamp(joint_position)` | 有限位则夹紧，否则原样返回 |
| `__repr__` | 调试字符串 |

### 2.2 `Link`

**是什么**：刚体连杆，可带惯量与视觉几何。

| 属性 | 含义 |
|------|------|
| `name` | 连杆名 |
| `offset` | 连杆坐标系偏移 |
| `inertial` | `(com_offset: Transform3d, mass: float, inertia: Tensor[3,3])` 或 `None` |
| `visuals` | `List[Visual]` |

| 方法 | 行为 |
|------|------|
| `__init__(...)` | 默认无名、无惯量、空视觉 |
| `to(dtype, device)` | 迁移 offset 与惯量张量 |
| `__repr__` | 调试 |

### 2.3 `Visual`

**是什么**：仅可视化几何（不参与碰撞/动力学）。

`TYPES = ["box", "cylinder", "sphere", "capsule", "mesh"]`

| `geom_type` | `geom_param` |
|-------------|--------------|
| box | `(w,d,h)` |
| cylinder | `(r, L)` |
| sphere | `r` |
| mesh | `(filename, scale)` |
| capsule | （类型允许；URDF 转换器当前不生成） |

方法：`__init__`（校验类型）、`__repr__`。无 `to()`。

### 2.4 `Frame`

**是什么**：运动学树节点 = 一个 `Link` + 一个进入该连杆的 `Joint` + 子 `Frame` 列表。

| 方法 | 行为 |
|------|------|
| `__init__(...)` | 默认固定关节、空连杆 |
| `__str__(prefix, root)` | ASCII 树 |
| `to(dtype, device)` | 递归迁移 |
| `add_child(child)` | 挂子节点 |
| `is_end_effector()` | 无子节点 |
| **`get_transform(theta)`** | 批量关节运动 → `Transform3d`：revolute 用 `axis_and_angle_to_matrix_33`；prismatic 用 $\theta a$；再 **`offset.compose(motion)`**（即 `offset @ motion`） |
| `find_by_name(target_name)` | DFS |
| `get_all_frames()` | DFS 列表（含自身） |
| `count_joints(exclude_fixed=True)` | 子树关节数 |
| `__repr__` | 调试 |

---

## 3. transforms 速查（详见 06b）

完整原理、公式、每个函数的「是什么 / 为什么 / 解决什么问题」见 **[06b_transforms.md](06b_transforms.md)**。

| 文件 | 一句话作用 |
|------|------------|
| `transform3d.py` | 批量 SE(3) 对象：左乘 `compose`、解析逆、变换点/法向 |
| `so3.py` | $\mathfrak{so}(3)$ hat、exp/log、测地角 |
| `rotation_conversions.py` | 四元数/欧拉/轴角/6D/URDF sxyz 互转；关节 Rodrigues |
| `math.py` | 四元数距离、SLERP、可反传 `acos` 外推 |
| `perturbation.py` | 标称位姿附近高斯扰动采样 |

**必须记住的约定**：四元数 **wxyz**；复合 **左乘**（`T_parent @ T_pc`）；URDF rpy 用 **`quaternion_from_euler(..., "sxyz")`**。

---

## 4. 与动力学核心的关系

```text
URDF origin/rpy  ──quaternion_from_euler(sxyz)──► Transform3d
Joint.offset / Link.offset / inertial COM
        │
        ▼
Chain 抽出 4×4 张量偏移 + 轴
        │
        ▼
Model Rodrigues / S_static   ← 运行时不再走 Frame.get_transform
```

热路径数值约定必须与 `Frame.get_transform` 的左乘语义一致，否则与 Pinocchio 对不齐。

---

## 5. 示例

```python
import torch
from bard.structures import Joint, Frame, Link
from bard.transforms import quaternion_slerp

# 关节运动：θ=π/2 绕 z
j = Joint("j1", joint_type="revolute", axis=torch.tensor([0.0, 0.0, 1.0]))
f = Frame("child", link=Link("child"), joint=j)
T = f.get_transform(torch.tensor([torch.pi / 2]))
M = T.get_matrix()[0]
print(M[:3, :3].round(decimals=6))  # 约 [[0,-1,0],[1,0,0],[0,0,1]]

# 四元数 SLERP（更多 transforms 示例见 06b §12）
q0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
q1 = torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]])
print(quaternion_slerp(q0, q1, torch.tensor([0.5])))
```

---

## 6. 延伸阅读

- **transforms 专章**：[06b_transforms.md](06b_transforms.md)
- pytorch3d transforms：https://pytorch3d.readthedocs.io/en/latest/modules/transforms.html
- Zhou et al., CVPR 2019（6D 旋转）；Shoemake SIGGRAPH 1985（SLERP）
