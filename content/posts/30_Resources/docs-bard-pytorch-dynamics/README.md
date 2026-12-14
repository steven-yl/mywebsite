---
title: "bard 技术文档索引"
subtitle: ""
date: 2026-09-16T00:00:00+08:00
draft: false
authors: [Steven]
description: "bard（PyTorch 刚体动力学库）技术文档索引。"
summary: "bard（PyTorch 刚体动力学库）技术文档索引。"
tags: [bard, PyTorch, robots]
categories: [docs bard]
series: [bard-docs]
weight: 0
series_weight: 0
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# bard 技术文档索引

**bard**（Batched Articulated Robot Dynamics）是面向批处理与自动微分的 PyTorch 原生刚体动力学库。本文档体系从总体架构到局部实现，覆盖算法原理、空间代数、API、URDF 解析、性能优化与验证。

- **论文**：[arXiv:2605.31481](https://arxiv.org/abs/2605.31481) — *Batched Differentiable Rigid Body Dynamics in PyTorch for GPU-Accelerated Robot Learning*（ICANN 2026）
- **代码**：[github.com/YueWang996/bard](https://github.com/YueWang996/bard) / [bard-pytorch-dynamics](https://github.com/YueWang996/bard-pytorch-dynamics)
- **Sphinx API 文档**：[yuewang996.github.io/bard-pytorch-dynamics](https://yuewang996.github.io/bard-pytorch-dynamics/)
- **版本**：包版本见 `pyproject.toml`（当前约 0.4.3）

---

## 文档目录

| # | 文档 | 内容概要 |
|---|------|----------|
| 1 | [01_overview.md](01_overview.md) | 项目定位、知识结构、模块关系、与 Pinocchio/ADAM/pytorch_kinematics 等对比、适用场景 |
| 2 | [02_spatial_algebra.md](02_spatial_algebra.md) | Featherstone 空间向量代数、齐次变换、伴随、`[v;ω]` 约定、惯量、交叉积 |
| 3 | [03_model_data_api.md](03_model_data_api.md) | Model / Data / Chain 设计、公开 API（`create_data`、`update_kinematics` 等）、浮基坐标布局 |
| 4 | [04_kinematics.md](04_kinematics.md) | 分层惰性缓存、Rodrigues 无 matmul 关节变换、正运动学、几何雅可比 |
| 5 | [05_dynamics.md](05_dynamics.md) | RNEA、CRBA、ABA、空间加速度：公式、推导、实现步骤与浮基处理 |
| 6 | [06_structures_transforms.md](06_structures_transforms.md) | `Frame`/`Joint`/`Link`/`Visual`；transforms 速查 |
| 6b | **[06b_transforms.md](06b_transforms.md)** | **transforms 专章**：SE(3)/SO(3) 原理、Transform3d、表示转换、SLERP、扰动 |
| 7 | [07_urdf_parsing.md](07_urdf_parsing.md) | URDF → Chain → Model 管线、关节映射、浮基合成、底层 `urdf_parser_py` |
| 8 | [08_performance_autograd.md](08_performance_autograd.md) | 层级并行、Triton `XᵀMX`、`torch.compile`、autograd 路径、基准与建议 |
| 9 | [09_examples_testing.md](09_examples_testing.md) | 可运行示例、测试矩阵、与 Pinocchio 校验、安装与引用 |

---

## 建议阅读路径

```text
快速上手:  01 → 03 → 09
算法深入:  02 → 04 → 05
实现导读:  06 → 06b → 07 → 08
位姿/变换: 06b（transforms 原理专章）
```

## 与现有 Sphinx 文档的关系

`docs/source/` 下的 Sphinx 文档（`installation` / `quickstart` / `api` / `changelog`）面向用户速查与 API autodoc。本目录 Markdown 技术文档在其之上做**原理补全、公式推导、模块级全量解读**，二者互补：日常查函数签名用 Sphinx；理解「为什么这样实现」用本文档。


---

## Obsidian 双链索引

> 供 Obsidian 图谱与反向链接；上方 Markdown 相对链保留（Hugo/GitHub 可读）。

| 笔记 |
|------|
| [[01_overview]] |
| [[02_spatial_algebra]] |
| [[03_model_data_api]] |
| [[04_kinematics]] |
| [[05_dynamics]] |
| [[06_structures_transforms]] |
| [[06b_transforms]] |
| [[07_urdf_parsing]] |
| [[08_performance_autograd]] |
| [[09_examples_testing]] |
