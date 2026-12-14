---
title: "1. ros2_control 架构总览"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 架构总览。"
summary: "ros2_control 架构总览。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 1
series_weight: 1
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 1. ros2_control 架构总览

## 1.1 要解决什么问题

机器人控制栈需要同时满足：

1. **硬件异构**：伺服、步进、液压、仿真器等驱动差异巨大；
2. **控制器可插拔**：位置/速度/力控、差速、PID、轨迹跟踪等需独立开发与热切换；
3. **实时安全**：控制循环周期稳定，命令互斥，限位可强制；
4. **ROS 2 集成**：参数、生命周期、服务与可视化，同时不把非实时逻辑塞进 RT 路径。

`ros2_control` 给出的答案是：**硬件插件 + 控制器插件 + ResourceManager 资源池 + Controller Manager 实时编排**。上层 ROS 消息/服务走非实时侧；`read → update → write` 走实时（或尽力实时）侧。

---

## 1.2 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│  非实时（服务 / CLI / rqt / Launch / 参数服务器）                 │
│  load / configure / switch / set_hardware_component_state ...   │
└───────────────────────────────┬─────────────────────────────────┘
                                │ controller_manager_msgs
┌───────────────────────────────▼─────────────────────────────────┐
│                    Controller Manager                            │
│  · 加载控制器插件  · 声称/释放接口  · 链式拓扑排序               │
│  · 双缓冲 RT 控制器列表  · 硬件生命周期编排                      │
└───────┬───────────────────────────────┬─────────────────────────┘
        │ trigger_update()              │ read() / write()
┌───────▼──────────────┐     ┌──────────▼─────────────────────────┐
│ Controllers (plugins)│     │     ResourceManager                 │
│ ControllerInterface  │◄───►│  · State/Command Interface 地图    │
│ ChainableController  │ loan│  · claim / available / lifecycle   │
└──────────────────────┘     │  · HardwareComponent wrappers      │
                             └──────────┬─────────────────────────┘
                                        │ pluginlib
                             ┌──────────▼─────────────────────────┐
                             │ Hardware Components (plugins)       │
                             │ System / Actuator / Sensor          │
                             │ (+ Transmission, Joint Limiters)    │
                             └──────────┬─────────────────────────┘
                                        │ 驱动 / 总线 / 仿真
                             ┌──────────▼─────────────────────────┐
                             │ 真实机器人 / Gazebo / MockSystem    │
                             └────────────────────────────────────┘
```

### 实时循环（概念）

每个控制周期 $T$（如 $100\,\mathrm{Hz}$）：

$$
\begin{aligned}
&\textbf{read}: && \text{硬件} \rightarrow \text{StateInterface} \\
&\textbf{update}: && \text{State} \rightarrow \text{Controller} \rightarrow \text{CommandInterface} \\
&\textbf{write}: && \text{CommandInterface} \rightarrow \text{硬件} \\
&\textbf{enforce limits}: && \text{对 Command 做关节限位（在 update 之后）}
\end{aligned}
$$

实现入口：`controller_manager/src/ros2_control_node.cpp`。

---

## 1.3 各包作用与关联

| 包 | 作用 | 典型依赖方 |
|----|------|------------|
| **hardware_interface** | 定义硬件插件 API、Handle、Loan、ResourceManager、URDF 解析 | CM、硬件厂商驱动 |
| **controller_interface** | 定义控制器插件 API、链式扩展、语义传感器组件 | 各 `*_controllers` 包 |
| **controller_manager** | 运行时中枢：加载、切换、RT 循环、服务 | 机器人启动文件 |
| **controller_manager_msgs** | 管理面 IDL | CLI、rqt、自定义工具 |
| **joint_limits** | 硬/软限位数据与限幅算法插件 | HW/CM 强制命令限幅 |
| **transmission_interface** | 执行器↔关节空间线性/差动传动 | 硬件组件内部或独立层 |
| **ros2controlcli** | `ros2 control` 子命令 | 运维、调试 |
| **rqt_controller_manager** | 图形化生命周期操作 | 现场调试 |
| **ros2_control_test_assets** | 标准测试 URDF 字符串 | 单元/集成测试 |
| **hardware_interface_testing** | RM 测试夹具与假硬件 | CI |
| **ros2_control** | 元包，聚合 exec 依赖 | 发行版安装 |

**关联要点：**

- 控制器从不直接碰硬件指针，只通过 **Loaned*** 接口读写 `ResourceManager` 中的 Handle。
- 链式控制器把 **reference / exported state** 也注册进 ResourceManager，使「控制器输出」看起来像「虚拟硬件接口」。
- 限位可在 ResourceManager 的 `enforce_command_limits` 中于 RT 路径强制执行。

---

## 1.4 核心概念速览

### 1.4.1 StateInterface vs CommandInterface

| | StateInterface | CommandInterface |
|--|----------------|------------------|
| 读写 | 只读（对控制器） | 读写 |
| 声称 | 可多读者 | **独占** 写 |
| 用途 | 编码器、IMU、力传感器 | 目标位置/速度/力矩 |
| 命名 | `prefix/interface`，如 `joint1/position` | 同左 |

### 1.4.2 硬件组件类型对比

| 类型 | 典型内容 | `write` | 适用场景 |
|------|----------|---------|----------|
| **System** | 多关节机器人整机 | 必须实现 | 工业臂、移动底盘整包驱动 |
| **Actuator** | 单执行器 | 必须实现 | 单电机模块化、可组合 |
| **Sensor** | 纯传感 | 固定返回 OK | IMU、力传感器独立插件 |

**优点对比：**

- System：集成简单、事务一致；缺点是耦合大、难局部替换。
- Actuator/Sensor：组合灵活、可复用；缺点是 ResourceManager 组件数多、配置更碎。

### 1.4.3 控制器类型对比

| 类型 | 能否被前置控制器驱动 | 外部话题参考 | 适用 |
|------|----------------------|--------------|------|
| **ControllerInterface** | 否 | 自行订阅 | 末端轨迹、独立控制器 |
| **ChainableControllerInterface** | 是（export reference） | 非链式模式下订阅 | PID、差速底层、级联 |

### 1.4.4 生命周期对照

硬件与控制器都基于 ROS 2 Lifecycle，但语义略有差异：

| 状态 | 硬件含义 | 控制器含义 |
|------|----------|------------|
| unconfigured | 仅初始化，接口未导入可用表 | 已 load，`on_init` 完成 |
| inactive | 通信已建立，可 read；命令侧策略因实现而异 | 已 configure，接口可被检查 |
| active | 上电/松闸，应执行命令 | 已声称接口，参与 RT update |
| finalized | 可销毁 | unload 前最终态 |

---

## 1.5 优缺点与适用场景

### 框架整体

| 优点 | 缺点 / 代价 |
|------|-------------|
| 硬件与算法解耦，pluginlib 热插拔 | 学习曲线陡（生命周期 × 接口声称 × 链式） |
| 明确 RT / 非 RT 边界 | 错误的阻塞锁会破坏实时性 |
| 统一 URDF `<ros2_control>` 描述 | XML 繁琐，错误提示需经验 |
| 官方控制器生态（ros2_controllers）丰富 | 自定义链式拓扑调试成本高 |
| Mock + test_assets 便于 CI | 真机时序/总线问题仍需硬件侧验证 |

### 何时用 ros2_control

- 需要 **可切换** 多种控制模式（位置↔速度↔力矩）；
- 需要 **仿真与真机同一套控制器**；
- 需要 **级联控制**（外环位置 → 内环速度/力矩）；
- 需要与 MoveIt、Nav2 等通过标准接口集成。

### 何时可能不适合

- 极简演示、单脚本直接写串口且无切换需求；
- 硬实时要求超出 Linux PREEMPT_RT + 当前实现能力时，需额外 RTOS/内核隔离评估。

---

## 1.6 与相邻生态对比

| 方案 | 关系 | 说明 |
|------|------|------|
| **ros_control (ROS 1)** | 前身 | 概念同源（CM、HW iface、transmission），ROS 2 用 Lifecycle + Loaned 接口重写 |
| **ros2_controllers** | 配套 | 官方控制器实现（joint_trajectory_controller 等），依赖本仓库接口 |
| **gazebo_ros2_control / gz_ros2_control** | 仿真桥 | 以 System 插件形式接入仿真物理 |
| **直接 rclcpp 定时器控电机** | 替代 | 快但难复用、难切换、难与 MoveIt 对接 |

---

## 1.7 最小可运行心智模型

1. URDF 中写 `<ros2_control>` → 解析为 `HardwareInfo` → 加载插件 → ResourceManager 导出接口。  
2. Launch 启动 `ros2_control_node`（内含 Controller Manager）。  
3. `spawner` / CLI 加载控制器 → configure → activate（声称接口）。  
4. RT 线程循环 read/update/write。  
5. 上层发 `/cmd_vel` 或 FollowJointTrajectory，控制器写 CommandInterface。

下一章从 **hardware_interface** 开始，把 ResourceManager、组件 API 与每个公开方法说清楚。

---

## 1.8 结构边界（本章与后续关系）

```
01 总览 ──► 02 硬件 ──► 03 控制器接口 ──► 04 CM 运行时
                │                              │
                ├─► 05 限位  ◄─────────────────┤
                ├─► 06 传动                    │
                └─► 08 测试 ◄──────────────────┘
                         07 工具
                         09 概念深化（链式/异步/RT）
                         10 参考文献
```
