---
title: "10. 参考文献、开源生态与术语表"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 参考文献、开源生态与术语表。"
summary: "ros2_control 参考文献、开源生态与术语表。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 10
series_weight: 10
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 10. 参考文献、开源生态与术语表

## 10.1 官方与源码

| 资源 | 链接 |
|------|------|
| 本仓库 | <https://github.com/ros-controls/ros2_control> |
| 在线文档 | <https://control.ros.org/> |
| 设计路线图 | <https://github.com/ros-controls/roadmap> |
| 链式设计稿 | <https://github.com/ros-controls/roadmap/blob/master/design_drafts/controller_chaining.md> |
| 官方控制器 | <https://github.com/ros-controls/ros2_controllers> |
| 示例机器人 | <https://github.com/ros-controls/ros2_control_demos> |
| 消息包（本仓） | `controller_manager_msgs/` |
| ROS 1 前身 | <https://github.com/ros-controls/ros_control> |

---

## 10.2 论文、书籍与博客（扩展阅读）

### 框架与中间件

- **ros_control / ros2_control 介绍**：S. Chitta, E. Marder-Eppstein, W. Meeussen 等，*ros_control: A generic and simple control framework for ROS*（社区白皮书 / ROSCon 材料）。  
- **ROS 2 设计**：Macenski 等，*Robot Operating System 2: Design, architecture, and uses in the wild*，Science Robotics，2022。  
- 官方博客与教程：<https://control.ros.org/>；PickNik、PAL Robotics、iRobot 等厂商技术博文（搜索 “ros2_control”）。

### 控制与机器人学

- Åström, Murray，*Feedback Systems* — PID、级联、采样控制。  
- Siciliano, Sciavicco, Villani, Oriolo，*Robotics: Modelling, Planning and Control* — 关节空间控制、传动。  
- Siciliano, Khatib（编），*Springer Handbook of Robotics* — 综述。  
- Khatib，*Real-Time Obstacle Avoidance for Manipulators and Mobile Robots* — 势场（与软限位「靠近则阻尼增大」可类比）。

### 实时系统

- PREEMPT_RT 文档与 OSADL 材料。  
- Buttazzo，*Hard Real-Time Computing Systems* — 调度与截止时间（概念层）。

### 机构 / 传动

- Ghosal，*Robotics: Fundamental Concepts and Analysis* — 差动与连杆。  
- 本仓 `transmission_interface` 头文件内嵌 LaTeX 公式表（权威实现约定）。

---

## 10.3 相关开源项目

| 项目 | 作用 |
|------|------|
| `gz_ros2_control` / `gazebo_ros2_control` | 仿真 System 插件 |
| `moveit2` | 运动规划，经控制器接口对接轨迹 |
| `nav2` | 导航，常通过 diff_drive 等控制器 |
| `ros2_control_demos` | 端到端最小示例 |
| `realtime_tools` | RT 发布器、AsyncFunctionHandler 等 |
| `pal_statistics` | 自省统计后端 |
| `pluginlib` | 插件加载 |

---

## 10.4 术语表

| 术语 | 含义 |
|------|------|
| **ResourceManager** | 硬件与接口注册表；负责 claim/read/write |
| **StateInterface** | 只读状态句柄 |
| **CommandInterface** | 可写命令句柄（独占声称） |
| **Loan / Loaned*** | 控制器对接口的借用包装 |
| **Hardware Component** | System/Actuator/Sensor 插件实例 |
| **Controller Manager (CM)** | 加载控制器并跑 RT 循环的节点逻辑 |
| **claim** | 独占获取命令接口 |
| **available** | 接口当前可被声称 |
| **chained mode** | 可链式控制器由前置驱动 reference、关闭外部参考订阅 |
| **preceding / following** | 前置声称后置的 reference；后置导出 reference |
| **reference interface** | 链式控制器导出的虚拟命令输入 |
| **exported state interface** | 链式控制器导出的虚拟状态输出 |
| **prepare/perform mode switch** | 硬件命令模式两阶段切换 |
| **spawner** | 加载并激活控制器的 Python 工具 |
| **update_rate / rw_rate** | 控制器更新率 / 硬件读写率 |
| **introspection** | 内部变量对外统计/可视化 |
| **transmission** | 执行器↔关节空间映射 |
| **soft limits** | 增益型渐近限位（非硬切断） |
| **GenericSystem** | Mock 硬件，命令镜像状态 |
| **fallback_controllers** | 控制器出错时尝试激活的备用集 |
| **activate_asap** | 尽快在 RT 路径完成切换 |
| **STRICT / BEST_EFFORT** | 切换失败策略 |

---

## 10.5 文档索引（回链）

1. [架构总览](./01-architecture-overview.md)  
2. [hardware_interface](./02-hardware-interface.md)  
3. [controller_interface](./03-controller-interface.md)  
4. [controller_manager](./04-controller-manager.md)  
5. [joint_limits](./05-joint-limits.md)  
6. [transmission_interface](./06-transmission-interface.md)  
7. [CLI 与 rqt](./07-tools-cli-rqt.md)  
8. [测试与 Mock](./08-testing-and-mocks.md)  
9. [概念深化](./09-concepts-rt-chaining-async.md)  
10. 本文  

返回：[文档首页](./README.md)

---

## 10.6 维护说明

- 本文档基于仓库 **6.8.0** 源码与自带 RST 整理；API 随 Rolling 演进，请以头文件为准。  
- 官方迁移说明见 `doc/migration.rst`、`doc/release_notes.rst`。  
- 发现文档与源码不一致时，优先信任源码，并欢迎对照 PR 更新本目录。
