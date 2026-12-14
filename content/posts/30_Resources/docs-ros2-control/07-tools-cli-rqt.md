---
title: "7. 工具：ros2controlcli 与 rqt_controller_manager"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 工具链：ros2controlcli 与 rqt_controller_manager。"
summary: "ros2_control 工具链：ros2controlcli 与 rqt_controller_manager。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 7
series_weight: 7
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 7. 工具：ros2controlcli 与 rqt_controller_manager

## 7.1 章节目标

说明管理面工具如何通过 `controller_manager_msgs` 操作运行中的 Controller Manager，覆盖 **全部 CLI verb** 与 rqt 插件能力。

---

## 7.2 ros2controlcli

**是什么：** `ros2` CLI 扩展，入口为 `ros2 control <verb>`。  
**为什么需要：** 无需写服务客户端即可加载、切换、巡检。  
**包路径：** `ros2controlcli/`

### 公共参数（多数 verb）

| 参数 | 含义 |
|------|------|
| `-c` / `--controller-manager` | CM 节点名，默认 `controller_manager` |
| `--spin-time` | 发现/等待超时相关 |
| `-s` / `--use-sim-time` | 仿真时钟 |
| `--include-hidden-nodes` | 含隐藏节点 |
| `--ros-args` | 透传 |

API 辅助：`ControllerNameCompleter`、`LoadedControllerNameCompleter`、`LoadedHardwareComponentNameCompleter`、`add_controller_mgr_parsers`。

---

## 7.3 全部 Verb 详解

### list_controllers

列出已加载控制器：名称、类型、生命周期状态。  
`-v`：声称/需求接口、链式、导出接口等详情。

### list_controller_types

列出 pluginlib 中可用控制器类型及基类（`ControllerInterface` / `ChainableControllerInterface`）。

### list_hardware_components

硬件组件：名称、类型、插件、生命周期、接口；`-v` 含数据类型等。

### list_hardware_interfaces

全局命令/状态接口及是否 available / claimed。

### load_controller

按名称加载；可跟参数 YAML；`--set-state inactive|active` 加载后迁移状态。

### unload_controller

卸载（须非 active，或先停用——以 CM 规则为准）。

### cleanup_controller

对控制器执行 lifecycle cleanup → unconfigured。

### set_controller_state

目标：`unconfigured` / `inactive` / `active`（内部组合 configure/switch 等）。

### switch_controllers

- `--activate` / `--deactivate` 列表  
- `--strict`  
- `--activate-asap`  
- `--switch-timeout`  

对应服务 `SwitchController`。

### reload_controller_libraries

重新加载控制器共享库；`--force-kill` 强制。

### set_hardware_component_state

硬件生命周期：`unconfigured` / `inactive` / `active`。

### view_controller_chains

生成链式关系 Graphviz，输出 PDF（如 `/tmp/controller_diagram.gv.pdf`）。  
**适用：** 复杂级联调试。

### view_hardware_status

回显硬件状态消息；`-i` 按 hardware-id 过滤，`-d` 按 device-id 过滤。

---

## 7.4 典型用法

```bash
# 巡检
ros2 control list_controllers -v
ros2 control list_hardware_interfaces

# 激活广播器
ros2 control load_controller joint_state_broadcaster --set-state active

# 模式切换
ros2 control switch_controllers \
  --deactivate forward_position_controller \
  --activate joint_trajectory_controller \
  --strict --activate-asap

# 硬件上电
ros2 control set_hardware_component_state RRBotSystem active

# 看链式
ros2 control view_controller_chains
```

**调用关系：** verb → `controller_manager_msgs` 服务代理 → CM 非 RT 回调 → 必要时置旗由 RT `manage_switch` 完成。

---

## 7.5 rqt_controller_manager

**是什么：** rqt 插件（Robot Tools → Controller Manager）。  
**路径：** `rqt_controller_manager/`

### UI 能力

- 约 1 Hz 刷新；  
- 下拉选择已发现的 Controller Manager；  
- 控制器表：名称 + 状态 LED（active / inactive / unconfigured / unloaded）；  
- 硬件组件表：名称 + 生命周期。

### 控制器右键（依状态）

| 当前状态 | 动作 |
|----------|------|
| active | Deactivate；Deactivate and Unload |
| inactive | Activate；Cleanup；Unload |
| unconfigured | Configure；Configure and Activate；Unload |
| unloaded | Load |

### 硬件右键

| 当前状态 | 动作 |
|----------|------|
| active | Deactivate；Deactivate and Cleanup |
| inactive | Activate；Cleanup |
| unconfigured | Configure；Configure and Activate |

### 其它

- 双击：弹窗显示类型、update/rw rate、async、接口树；  
- 持久化上次选择的 CM 名称；  
- 表头可切换自动列宽。

**对比 CLI：** GUI 适合现场点选；CLI 适合脚本/CI。二者打同一套服务，无第二套协议。

---

## 7.6 结构边界

```
用户 ──► ros2controlcli / rqt ──► controller_manager_msgs ──► ControllerManager
                                                                    │
                                                         非 RT 服务回调
                                                                    │
                                                         RT 循环 / manage_switch
```

---

## 7.7 相关链接

- CLI 用户文档：`ros2controlcli/doc/userdoc.rst`  
- 在线：<https://control.ros.org/> → ros2controlcli  
- rqt：ROS 索引包页 `rqt_controller_manager`
