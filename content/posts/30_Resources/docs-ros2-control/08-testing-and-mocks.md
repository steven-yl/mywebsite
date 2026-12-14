---
title: "8. 测试资产、Mock 与硬件测试包"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 测试资产、Mock 与硬件测试包。"
summary: "ros2_control 测试资产、Mock 与硬件测试包。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 8
series_weight: 8
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 8. 测试资产、Mock 与硬件测试包

## 8.1 章节目标

说明本仓库如何在 **无真机** 条件下测试 ResourceManager、生命周期、声称与错误注入。

---

## 8.2 ros2_control_test_assets

**是什么：** 头文件库，内含大段 URDF/SDF 字符串与测试常量。  
**为什么需要：** 单元测试避免依赖外部文件路径；覆盖合法/非法 `<ros2_control>` 变体。

| 资源 | 内容 |
|------|------|
| `descriptions.hpp` | 最小机器人 URDF；异步/多速率/exclusive/缺键/错误插件等 `hardware_resources*`；DiffBot；夹爪变体 |
| `components_urdfs.hpp` | 单独 `<ros2_control>` 片段：system/actuator/sensor、GPIO、transmission 不匹配、空插件名等 |
| `test_asset_6d_robot_description.hpp` | 六自由度 URDF+SRDF |
| `test_hardware_interface_constants.hpp` | 魔术数触发 mock 失败/停用/抛异常 |
| `urdf/test_hardware_components.urdf` | 文件形式 URDF |

**魔术数示例（概念）：** `READ_FAIL_VALUE`、`WRITE_FAIL_VALUE` 等——测试硬件在 read/write 看到特定命令/状态时返回 ERROR/DEACTIVATE。

---

## 8.3 mock_components::GenericSystem

已在第 2 章详述。测试中的角色：

- 默认：**命令镜像到状态**（理想刚体跟随）；  
- `calculate_dynamics:=true`：简易欧拉积分；  
- mimic 关节、假传感器/GPIO 命令；  
- `disable_commands`：开环只读。

**适用场景对比：**

| 工具 | 保真度 | 用途 |
|------|--------|------|
| GenericSystem | 低（逻辑） | 控制器/CM CI |
| gz_ros2_control | 中高（物理） | 算法与整机仿真 |
| 真机 | 最高 | 现场验收 |

---

## 8.4 hardware_interface_testing

**是什么：** 测试包（非面向应用的稳定公共库），提供：

### Mock 硬件插件（`test_components`）

- `test_actuator` / `test_sensor` / `test_system`  
- `test_uninitializable_*`（初始化失败路径）  
- `test_actuator_exclusive_interfaces`（互斥命令模式）

### 测试夹具

| 工具 | 作用 |
|------|------|
| `ResourceManagerTest` | 带 ROS 节点的 gtest 夹具 |
| `TestableResourceManager` | 友元子类，白盒访问 RM |
| `set_components_state(...)` | 批量设生命周期 |

### 覆盖主题

RM 初始化与校验、接口声称、生命周期、prepare/perform mode switch、exclusive interfaces、异步 R/W、不同 rw_rate、命令限幅、read/write 异常。

---

## 8.5 控制器 / CM 测试惯例

- `controller_interface/test_utils.hpp`：生命周期测试辅助；  
- `controller_manager/test/`：大量 gtest 覆盖 switch、链式、spawner；  
- `ros2controlcli/test/`：CLI 与 launch；  
- `rqt_controller_manager/test/`：插件启动冒烟。

---

## 8.6 本地运行测试（示例）

在 colcon 工作空间中：

```bash
cd ~/ws
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --packages-select hardware_interface hardware_interface_testing
source install/setup.bash
colcon test --packages-select hardware_interface_testing
colcon test-result --verbose
```

（具体包名随发行版略有差异；需已安装依赖。）

---

## 8.7 相关链接

- 包内 README：`hardware_interface_testing/README.md`、`hardware_interface/README.md`  
- Demos：<https://github.com/ros-controls/ros2_control_demos>
