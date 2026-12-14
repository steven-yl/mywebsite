---
title: "ros2_control 技术文档索引"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 技术文档索引：架构、硬件/控制器接口、controller_manager 与工具链。"
summary: "ros2_control 技术文档索引。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 0
series_weight: 0
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# ros2_control 技术文档索引

> 版本基准：本仓库 **6.8.0**（Rolling / Lyrical 主线）  
> 官方在线文档：<https://control.ros.org/>  
> 源码仓库：<https://github.com/ros-controls/ros2_control>

本文档面向需要理解、扩展或二次开发 `ros2_control` 的工程师，按「总体 → 局部」组织：先建立整体架构与知识地图，再按包/机制深入到类、方法、算法与公式。

---

## 文档导航

| # | 文档 | 主题 |
|---|------|------|
| 1 | [架构总览](./01-architecture-overview.md) | 整体架构、包职责、数据流、优缺点与适用场景对比 |
| 2 | [硬件接口 hardware_interface](./02-hardware-interface.md) | ResourceManager、硬件组件生命周期、Handle/Loan、URDF 解析、Mock |
| 3 | [控制器接口 controller_interface](./03-controller-interface.md) | ControllerInterface / Chainable、语义组件、接口声明 |
| 4 | [控制器管理器 controller_manager](./04-controller-manager.md) | RT 循环、加载/切换、链式控制、服务与消息 |
| 5 | [关节限位 joint_limits](./05-joint-limits.md) | 硬限位/软限位/饱和限位算法与公式、参数加载 |
| 6 | [传动 transmission_interface](./06-transmission-interface.md) | Simple / Differential / FourBarLinkage 变换与推导 |
| 7 | [工具：CLI 与 rqt](./07-tools-cli-rqt.md) | `ros2 control` 全部 verb、rqt_controller_manager |
| 8 | [测试资产与 Mock](./08-testing-and-mocks.md) | test_assets、hardware_interface_testing、Mock GenericSystem |
| 9 | [核心概念深化](./09-concepts-rt-chaining-async.md) | 实时性、链式控制、异步更新、时钟、自省 |
| 10 | [参考文献与术语表](./10-references-and-glossary.md) | 论文/博客/开源链接、术语速查 |
| 实践 | [ros2_control 使用教程](./ros2_control使用教程.md) | RRBot 示例到自定义硬件接入（从 Inbox 归入） |

相关笔记：[[DH参数到URDF转换与工具选择]] · [[franka_ros2 Humble Gazebo 与控制器验证指南]]

---

## 包一览（知识结构）

```
ros2_control (元包)
├── hardware_interface          # 硬件抽象、ResourceManager、接口借贷
├── controller_interface        # 控制器插件基类、语义组件
├── controller_manager          # RT 调度、生命周期编排、服务
├── controller_manager_msgs     # IDL：服务与状态消息
├── joint_limits                # 关节限位数据结构与限幅器插件
├── transmission_interface      # 执行器空间 ↔ 关节空间传动
├── ros2controlcli              # ros2 control CLI
├── rqt_controller_manager      # GUI 插件
├── ros2_control_test_assets    # 测试用 URDF/常量
└── hardware_interface_testing  # ResourceManager 白盒测试辅助
```

## 阅读路径建议

1. **入门**：01 → 02（生命周期 + ResourceManager）→ 04（RT 循环）  
2. **写硬件插件**：02 + 08（Mock）+ 官方 [Writing a hardware component](https://control.ros.org/)  
3. **写控制器**：03 → 04（切换与声称）→ 09（链式）  
4. **安全限位 / 传动**：05、06  
5. **运维调试**：07、09（自省与调试）

## 与官方文档的关系

本目录在忠实于官方 Sphinx/RST（`doc/`、各包 `doc/`）与源码实现的基础上：

- **提炼重组**为中文速查结构；
- **补全**算法公式、类方法覆盖与概念解释；
- **对照**当前源码路径，便于代码导航。

权威行为以源码与 [control.ros.org](https://control.ros.org/) 为准；若文档与源码冲突，以源码为准。


---

## Obsidian 双链索引

> 供 Obsidian 图谱与反向链接；上方 Markdown 相对链保留（Hugo/GitHub 可读）。

| 笔记 |
|------|
| [[01-architecture-overview]] |
| [[02-hardware-interface]] |
| [[03-controller-interface]] |
| [[04-controller-manager]] |
| [[05-joint-limits]] |
| [[06-transmission-interface]] |
| [[07-tools-cli-rqt]] |
| [[08-testing-and-mocks]] |
| [[09-concepts-rt-chaining-async]] |
| [[10-references-and-glossary]] |
| [[ros2_control使用教程]] |
