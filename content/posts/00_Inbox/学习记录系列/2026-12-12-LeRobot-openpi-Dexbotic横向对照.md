---
title: LeRobot / openpi / Dexbotic 横向对照（VLA 框架选型）
date: 2026-12-12T18:30:00+08:00
draft: true
authors:
  - Steven
description: 学习记录：2026-12-12 对 LeRobot / openpi / Dexbotic 三个 VLA
  框架的横向对照（框架选型），含对照表、选型建议、风险与下一步。
summary: 三大 VLA 框架的维度对照与选型建议；效果数字为各仓库自评，待核实。
tags:
  - 学习记录
  - draft
  - VLA
  - lerobot
  - openpi
  - dexbotic
weight: 2
series_weight: 2
hiddenFromHomePage: false
hiddenFromSearch: false
---

> 学习记录条目。沉淀一次「LeRobot / openpi / Dexbotic 横向对照」的检索过程与结论，供后续选型与复看。效果数字为各仓库自评，标「待核实」。

## 查询信息

| 项 | 值 |
|----|----|
| 查询标题 | LeRobot / openpi / Dexbotic 横向对照（VLA 框架选型） |
| 查询时间 | 2026-12-12 18:30 CST（星期六） |
| 提问者 | 主人（Steven） |
| 检索者 | 知识侦察员 |
| 检索手段 | GitHub API 元数据 + 三个仓库 README + 库内 docs-lerobot / docs-openpi 深读文档；未实测跑通 |
| 证据等级 | 一手（官方 README/文档/仓库元数据），效果数字为各仓库自评，标「待核实」 |

## 一、一句话定位

- huggingface/lerobot：HF 官方端到端机器人学习框架，模型 + 数据集格式 + 硬件抽象 + 采集/部署工具全覆盖。
- Physical-Intelligence/openpi：π0 系官方实现与预训练权重，最贴近真·VLA 基座。
- dexmal/dexbotic：一站式 VLA 工具箱，内置主流 VLA 模型配置，训练/推理/评测/真机一条链，中文生态友好。

## 二、对照表（星数 2026-12-12 实测）

| 维度 | LeRobot | openpi | Dexbotic |
|------|---------|--------|----------|
| 维护方 | Hugging Face | Physical Intelligence | Dexmal 团队 |
| 星数 | 29.4k（12-12 仍推） | 14.9k（最近推送 2026-08-24） | 3.2k（2025-10 建，2026-11 仍推） |
| 许可证 | Apache-2.0 | Apache-2.0 | MIT |
| 框架 | PyTorch | JAX 为主，2025-09 起补 PyTorch | PyTorch |
| 模型覆盖 | 16 种策略：ACT/Diffusion/VQ-BeT/多任务 DiT/TDMPC/SAC/π0/π0.5/π0-FAST/SmolVLA | π0、π0.5、π0-FAST（base + DROID/ALOHA/LIBERO expert） | π0、π0.5、CogACT、OFT、MemVLA、GR00T-N1 + 自研 DM0/DM05；导航 NaVILA/Uni-NaVid |
| 数据格式 | LeRobotDataset v3（Parquet+MP4，HF Hub 托管/流式） | 以 LeRobot 格式为主（依赖 lerobot），RLDS 可转 | 自有 Dexdata；提供 LeRobot/RLDS→Dexdata 转换脚本 |
| 硬件 | 硬件无关 Robot 抽象：SO-100/101、Koch、ALOHA、Reachy 2、部分人形 + 遥操作设备 | 示例覆盖 ALOHA、DROID Franka、LIBERO；换平台需自写 config（官方称「为自家机器人开发」） | UR5、Franka、ALOHA、SO-101、XLeRobot、Unitree G1(SONIC)、DOS-W1 |
| 训练门槛 | Accelerate，单卡可跑轻量策略 | 推理 8GB / LoRA 22.5GB / 全参 70GB+；单机多卡 FSDP，不支持多节点 | 推荐 8 卡（4090/A100/H100），支持消费级单卡；云训练（阿里云/火山）、FSDP2 |
| 部署 | lerobot-rollout + gRPC、Sync/RTC 动作块 | WebSocket policy server（msgpack），机器人侧客户端 | 统一 v1 推理 API、Triton 实时后端（宣称 5x） |
| 评测 | 12 种 EnvConfig + HIL-SERL 真机 RL | LIBERO/ALOHA/DROID 官方示例 | LIBERO/CALVIN/SimplerEnv/ManiSkill2/RoboTwin2 自评结果表 |
| 生态 | HF Hub（数据+模型+可视化）、Discord、18 CLI 入口 | GCS 权重 + 论文博客 | 中文 README + dexbotic.com 文档 + 模型 zoo + RL 后端（RLinf、GRPO） |
| 上手 | 最低：pip install lerobot | 中：uv+submodule+云端权重，JAX 门槛 | 中：Docker 一步起，中文文档 |

## 三、选型建议

- 采数据 / 跑 baseline / 低成本臂 → LeRobot
- 复现 π0 全家桶 / 要官方权重 / 论文对齐 → openpi
- 多模型横向对比 / 国产真机 / RL 后训练 / 中文文档 → Dexbotic
- 组合路线（推荐）：LeRobot 采数 → convert_lerobot_to_dexdata → Dexbotic 多模型对比 → 选中后用 openpi 官方权重对齐论文

## 四、风险与待核实

- LeRobot：自带 VLA 偏中小规模，开放世界泛化非主场。
- openpi：官方声明平台适配不保证；只测 Ubuntu 22.04；权重在 gs://openpi-assets，国内网络需自解。
- Dexbotic：星数/社区体量小，模型 zoo 为官方自评，待核实；DM0/DM05 报告为厂商博客/PDF，属一手但有宣传偏差。
- 三者真机可用性均未在主人硬件验证；建议先跑仿真闭环最小验证。

## 五、下一步

- 深入某框架 → 论文助手/理论导师读论文；知识馆员补 docs-dexbotic/
- 验证可行性 → 实验与质疑员设计最小实验（仿真 LIBERO + 单任务真机）

## 相关

- [[00-学习记录索引]]
- [[00-30_Resources总索引]]
