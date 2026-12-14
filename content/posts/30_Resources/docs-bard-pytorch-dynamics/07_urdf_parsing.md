---
title: "7. URDF 解析与模型构建"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard 的 URDF 解析与模型构建。"
summary: "bard 的 URDF 解析与模型构建。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 7
series_weight: 7
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 7. URDF 解析与模型构建

---

## 目录

1. [管线总览](#1-管线总览)
2. [公开入口与内部入口](#2-公开入口与内部入口)
3. [关节与几何转换](#3-关节与几何转换)
4. [递归建树 `_build_chain_recurse`](#4-递归建树-_build_chain_recurse)
5. [浮基合成](#5-浮基合成)
6. [底层 urdf_parser_py](#6-底层-urdf_parser_py)
7. [边界与限制](#7-边界与限制)
8. [示例](#8-示例)
9. [延伸阅读](#9-延伸阅读)

---

## 1. 管线总览

```text
URDF 文件路径
       │  open → bytes
       ▼
urdf_parser_py.URDF (Robot)
       │  link_map, joints, get_root()
       ▼
_convert_* + _build_chain_recurse
       │
       ▼
Frame 树  ──可选──►  外裹 floating_base Frame
       │
       ▼
chain.Chain  →  Model
```

**文件**：

- `bard/parsers/urdf.py` — 高层转换与 `build_model_from_urdf`
- `bard/parsers/urdf_parser_py/` — 自 kinpy 抽出的 XML 反射解析器

---

## 2. 公开入口与内部入口

### 2.1 `build_model_from_urdf`（公开）

```python
build_model_from_urdf(
    path: Union[str, os.PathLike],
    *,
    floating_base: bool = False,
    base_frame_name: str = "floating_base",
    dtype=torch.float64,
    device="cpu",
    compile_enabled: bool = False,
    compile_kwargs=None,
) -> Model
```

- `path`：**文件系统路径**（当前实现用 `open(path)` 读入；**不**直接接受 XML 字符串）。
- 若只有字符串，请先写入临时文件，或调用 `URDF.from_xml_string` 后自行建树（二次开发）。
- 默认 **float64** 解析，利于与 Pinocchio 对齐；之后可 `model.to(float32, "cuda")`。
- Sphinx Quick Start 中的「字符串 URDF」示例与当前源码不一致，以本实现为准。

### 2.2 `build_chain_from_urdf`（内部/包内）

返回 `Chain`，不再出现在 `bard.__all__`（v0.3+）。若二次开发只要拓扑，可 `from bard.parsers.urdf import build_chain_from_urdf`。

---

## 3. 关节与几何转换

### 3.1 `JOINT_TYPE_MAP`

| URDF type | bard type |
|-----------|-----------|
| revolute | revolute |
| continuous | revolute（无角度限位时 limits 可能为 None） |
| prismatic | prismatic |
| fixed | fixed |

URDF 的 `floating` / `planar` / `unknown` **不会**映射进 bard `Joint.TYPES`；浮动基座请用 `floating_base=True`。

### 3.2 `_convert_transform(origin)`

- `None` → 单位 `Transform3d(float64)`
- 否则：`rpy` → `quaternion_from_euler(..., "sxyz")`，`xyz` → 平移

### 3.3 `_convert_inertial(inertial)`

返回 `(Transform3d_COM, mass, inertia_3x3)` 或 `None`。`inertia.to_matrix()` 来自 parser。

### 3.4 `_convert_visual(visual)`

| 几何 | Visual |
|------|--------|
| Mesh | `("mesh", (filename, scale))` |
| Cylinder | `(r, length)` |
| Box | `size` |
| Sphere | `radius` |
| 其它 | 空 Visual |

仅取 `link.visual`（单个）；多 visual 的完整列表在 URDF 对象中存在，转换时当前路径主要跟「主 visual」。

---

## 4. 递归建树 `_build_chain_recurse`

对每个 `j.parent == root_frame.link.name` 的关节：

1. 读 `limit` → `limits` / `velocity_limits` / `effort_limits`（缺省则 `None`）
2. 建子 `Frame(j.child)`，填 `Joint`（含 offset、类型、轴、限位）
3. 从 `lmap[j.child]` 建 `Link`（offset、inertial、visual）
4. 递归挂孙子
5. `root_frame.add_child(child_frame)`

根连杆：由 `robot.get_root()` 找到，先建根 `Frame`/`Link`，再 recurse。

---

## 5. 浮基合成

`floating_base=True` 时：

1. 创建名为 `base_frame_name` 的 Frame（空 Link + **fixed** Joint）
2. 原 URDF 根树成为其唯一子树
3. `Chain(..., floating_base=True)` → `nq=7+n_joints`, `nv=6+n_joints`

**注意**：6-DoF 基座 **不是** URDF 关节，而是广义坐标前缀；虚拟根关节在拓扑上是 fixed，运动由 $q[:7],v[:6]$ 注入（见 Model 中 `urdf_root_idx` 等）。

示意图：

```text
[floating_base]  (fixed joint, empty link)
       │
       ▼
[URDF root link] —— … 原树 …
```

---

## 6. 底层 urdf_parser_py

源自 **kinpy** 的 ROS 风格反射解析。

| 路径 | 作用 |
|------|------|
| `urdf.py` | `Robot`/`URDF`、`Link`、`Joint`、几何与惯性类 |
| `sdf.py` | 并行的 SDF 模型（bard 高层未接） |
| `xml_reflection/` | XML↔对象属性映射、`from_xml_string` |

### 主要 URDF 类（概览）

| 类 | 用途 |
|----|------|
| `Pose` | `<origin xyz rpy>` |
| `Color` / `Material` / … | 外观 |
| `Box` / `Cylinder` / `Capsule` / `Sphere` / `Mesh` | 几何 |
| `Collision` / `Visual` | 聚合 |
| `Inertia` / `Inertial` | 质量属性；`to_matrix()` |
| `Joint*`（Dynamics/Limit/Mimic/…） | 关节扩展 |
| `Joint` | 含 floating/planar 等 URDF 全类型 |
| `Link` | visuals/collisions；`.visual` 为列表首元素 |
| `Transmission` 等 | 传动（bard 未用于动力学） |
| **`Robot` (`URDF`)** | `link_map`/`joint_map`/`parent_map`/`child_map`；`get_root()`；`get_chain`；`from_xml_string` |

bard 只消费：树拓扑、origin、axis、limit、inertial、visual 几何。

---

## 7. 边界与限制

1. **不支持** 把 URDF floating/planar 关节直接当驱动关节。
2. **mimic / calibration / safety** 标签解析存在但不进入动力学。
3. **collision** 几何不进入 `Link` 动力学；仅 visual 部分转换。
4. 多 root 的非树 URDF / 闭合链：依赖 parser 的 `get_root()`；闭合链动力学不支持。
5. mesh 路径不自动下载；仅存文件名供可视化层使用。

---

## 8. 示例

```python
from pathlib import Path
import tempfile
import torch
import bard

# 方式 A：仓库内 URDF 文件
path = Path("examples/simple_arm.urdf")
model = bard.build_model_from_urdf(path).to(dtype=torch.float64)
print(model.n_joints, model.get_joint_parameter_names())

# 方式 B：内存 XML → 临时文件（当前 API 无直接字符串入口）
xml = """<?xml version="1.0"?>
<robot name="demo">
  <link name="base_link"/><link name="ee"/>
  <joint name="slide" type="prismatic">
    <parent link="base_link"/><child link="ee"/>
    <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="0" upper="0.5" velocity="1" effort="10"/>
  </joint>
</robot>
"""
with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
    f.write(xml)
    tmp = f.name
model = bard.build_model_from_urdf(tmp, floating_base=False)
model_fb = bard.build_model_from_urdf(tmp, floating_base=True)
assert model.nq == 1 and model_fb.nq == 8 and model_fb.nv == 7
```

浮基四足：

```python
from pathlib import Path
path = Path("examples/example_robots/go2_description/urdf/go2.urdf")
model = bard.build_model_from_urdf(path, floating_base=True).to(
    dtype=torch.float32, device="cpu"
)
```

---

## 9. 延伸阅读

- URDF 规范：http://wiki.ros.org/urdf/XML
- kinpy：https://github.com/neka-nat/kinpy
- Pinocchio `pinocchio.urdf`：对照浮基与惯性约定
- SDF：http://sdformat.org/（本仓库 parser 含 SDF，bard 未接高层）
