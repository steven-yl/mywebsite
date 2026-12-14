---
title: "9. 示例、测试、安装与引用"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard 示例、测试、安装与引用。"
summary: "bard 示例、测试、安装与引用。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 9
series_weight: 9
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 9. 示例、测试、安装与引用

---

## 目录

1. [安装](#1-安装)
2. [仓库示例脚本](#2-仓库示例脚本)
3. [最小可运行配方](#3-最小可运行配方)
4. [测试矩阵](#4-测试矩阵)
5. [Sphinx 文档构建](#5-sphinx-文档构建)
6. [版本与变更要点](#6-版本与变更要点)
7. [引用](#7-引用)
8. [文档体系索引](#8-文档体系索引)

---

## 1. 安装

### CUDA（推荐）

1. 按 https://pytorch.org/get-started/locally/ 安装匹配的 CUDA 版 PyTorch（项目测试过 PyTorch 2.8 + CUDA 12.6 一类组合）。
2. 仓库根目录：`pip install -e .`

### 仅 CPU

```bash
pip install -e ".[cpu]"
```

### 开发 / 测试

```bash
conda install -c conda-forge pinocchio   # 数值对照
pip install -e ".[dev]"
pytest
```

### 文档依赖

```bash
pip install -e ".[docs]"
```

---

## 2. 仓库示例脚本

| 脚本 | 场景 | 要点 |
|------|------|------|
| `examples/01_forward_kinematics.py` | 固定基简单臂 | standalone FK：`forward_kinematics(..., q=q.unsqueeze(0))` |
| `examples/02_batched_jacobian.py` | xArm7，B=1000 | `update_kinematics` 后 world/local 雅可比 |
| `examples/03_inverse_dynamics_floating_base.py` | Go2 浮基 | `q=cat(q_base(7), q_joints)`，RNEA 分解基座扳手与关节力矩 |

运行（在仓库根目录）：

```bash
python examples/01_forward_kinematics.py
python examples/02_batched_jacobian.py
python examples/03_inverse_dynamics_floating_base.py
```

资源：`examples/simple_arm.urdf`、`examples/example_robots/{go2,xarm}_description/`。

---

## 3. 最小可运行配方

### 3.1 缓存多算法一步

```python
from pathlib import Path
import torch
import bard

model = bard.build_model_from_urdf(Path("examples/simple_arm.urdf")).to(dtype=torch.float64)
data = bard.create_data(model, max_batch_size=32)
ee = model.get_frame_id("end_effector_link")
B = 32
q = torch.rand(B, model.nq, dtype=torch.float64)
qd = torch.randn(B, model.nv, dtype=torch.float64)
qdd = torch.randn(B, model.nv, dtype=torch.float64)

bard.update_kinematics(model, data, q, qd)
T = bard.forward_kinematics(model, data, ee)
J = bard.jacobian(model, data, ee)
tau = bard.rnea(model, data, qdd)
M = bard.crba(model, data)
qdd_fd = bard.aba(model, data, tau)
print(T.shape, J.shape, tau.shape, M.shape, qdd_fd.shape)
```

### 3.2 Autograd（质量矩阵）

见 [08](08_performance_autograd.md) §5 示例。

---

## 4. 测试矩阵

共享：`tests/conftest.py`（Go2 fixture、dtype、device、Pinocchio 辅助）。无 Pinocchio 时多数对照测试 skip。

| 文件 | 验证内容 |
|------|----------|
| `test_forward_kinematics.py` | FK vs Pinocchio：固定/浮基、零/随机/批、compile、batch 界限 |
| `test_jacobian.py` | world/local、批、return pose、compile、world↔local 关系 |
| `test_dynamics.py` | RNEA（含重力/科氏分解）、CRBA、$M\ddot q$ 一致性、对称 SPD |
| `test_acceleration.py` | 空间加速度 vs Pinocchio |
| `test_autograd.py` | $\partial M/\partial q$、$\partial\ddot q/\partial\tau$、gradcheck；注明 ABA/RNEA 对 $q$ 未支持 |
| `test_robot_dynamics.py` | v0.3 API：standalone vs cached；ABA–RNEA–CRBA；浮基；可选 Pinocchio ABA |

资产：`tests/go2_description/`、`tests/spine.urdf`。

**成功标准（开发者）**：在安装 Pinocchio 的环境中 `pytest` 全绿；改空间约定或 Rodrigues 后优先看 FK/J/RNEA 最大绝对误差是否仍在论文量级。

---

## 5. Sphinx 文档构建

```bash
cd docs
sphinx-build -b html source build/html
# 打开 docs/build/html/index.html
```

在线：https://yuewang996.github.io/bard-pytorch-dynamics/

Sphinx 页：`installation` / `quickstart` / `api` / `changelog`。本目录 Markdown 为算法与实现深读。

---

## 6. 版本与变更要点

| 版本 | 要点 |
|------|------|
| 0.1 | FK/J/RNEA/CRBA/空间加速度、URDF、compile、浮基 |
| 0.3 | **Model/Data API**；删除旧算法类 |
| 0.4.2 | 内联空间叉积、减分配 |
| 0.4.3 | Triton 导入与门控、benchmark 对齐、autograd 文档等 |

完整列表：`docs/source/changelog.rst`。

---

## 7. 引用

```bibtex
@inproceedings{wang2026batched,
  title         = {Batched Differentiable Rigid Body Dynamics in PyTorch for GPU-Accelerated Robot Learning},
  author        = {Wang, Yue and Xu, Yanran and Wu, Wenbo and Qiu, Chuanhang and Li, Zhaoxing},
  booktitle     = {International Conference on Artificial Neural Networks (ICANN)},
  year          = {2026},
  publisher     = {Springer},
  eprint        = {2605.31481},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2605.31481}
}
```

致谢组件：pytorch3d（transforms）、kinpy（URDF parser）、pytorch_kinematics（灵感）、Pinocchio（数值真值）。

License：MIT。

---

## 8. 文档体系索引

返回总索引：[README.md](README.md)

| 章 | 文件 |
|----|------|
| 1 | [01_overview.md](01_overview.md) |
| 2 | [02_spatial_algebra.md](02_spatial_algebra.md) |
| 3 | [03_model_data_api.md](03_model_data_api.md) |
| 4 | [04_kinematics.md](04_kinematics.md) |
| 5 | [05_dynamics.md](05_dynamics.md) |
| 6 | [06_structures_transforms.md](06_structures_transforms.md) |
| 7 | [07_urdf_parsing.md](07_urdf_parsing.md) |
| 8 | [08_performance_autograd.md](08_performance_autograd.md) |
| 9 | [09_examples_testing.md](09_examples_testing.md) |
