---
title: "4. controller_manager 技术详解"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 的 controller_manager 技术详解。"
summary: "ros2_control 的 controller_manager 技术详解。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 4
series_weight: 4
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 4. controller_manager 技术详解

## 4.1 章节目标与边界

**是什么：** ros2_control 的运行时中枢——拥有 `ResourceManager`、加载控制器插件、执行 `read → update → write`、通过服务管理生命周期。

**为什么需要：** 硬件与控制器都是插件；需要一个进程内权威角色做资源仲裁、实时调度与安全切换。

**源码根目录：** `controller_manager/`  
**消息包：** `controller_manager_msgs/`

---

## 4.2 模块结构

```
controller_manager/
├── include/controller_manager/
│   ├── controller_manager.hpp
│   └── controller_spec.hpp
├── src/
│   ├── controller_manager.cpp   # 核心逻辑（体量大）
│   ├── ros2_control_node.cpp    # 可执行入口与 RT 循环
│   └── sleeping_policies.cpp
├── controller_manager/
│   ├── spawner.py
│   ├── unspawner.py
│   ├── hardware_spawner.py
│   ├── controller_manager_services.py
│   └── launch_utils.py
└── doc/
    ├── userdoc.rst
    ├── controller_chaining.rst
    ├── clocks.rst
    └── async_updates.rst
```

---

## 4.3 关键概念

### RTControllerListWrapper（双缓冲控制器列表）

**是什么：** 两份控制器列表，非 RT 线程改「闲」缓冲，再原子切换指针。  
**为什么需要：** `load`/`unload` 不能在持有长锁时让 RT 线程等待。  
**解决问题：** 动态增删控制器与实时更新并发。

### strictness（切换严格度）

| 值 | 含义 |
|----|------|
| `BEST_EFFORT` (1) | 能切多少切多少 |
| `STRICT` (2) | 任一失败则整体失败 |
| `AUTO` / `FORCE_AUTO` | 预留；当前实现常回落到 BEST_EFFORT |

### activate_asap

为 true 时，切换尽量在 RT 循环的 `manage_switch` 路径完成，缩短「已 deactivate 但尚未 activate」的空窗。

---

## 4.4 实时主循环

文件：`src/ros2_control_node.cpp`

```
while (rclcpp::ok()):
  measured_period = now - previous_time
  cm->read(now, measured_period)
  cm->update(now, measured_period)
  cm->write(now, measured_period)
  sleep_according_to_policy()  # 仿真 / 阻塞硬件 / 周期休眠
```

旁路：`MultiThreadedExecutor` 处理服务与普通订阅（非 RT）。

### read

1. `resource_manager_->read`  
2. 若硬件失败：对缓存的关联控制器执行停用/模式变更  

### update

1. 取 RT 控制器列表（已按链式拓扑排序）  
2. 对每个 **active** 控制器做速率门控（控制器 `update_rate` 可低于 CM）  
3. `trigger_update`；若 `ERROR` → 停用链式组并激活 `fallback_controllers`  
4. `enforce_command_limits(period)`  
5. 若有待处理切换且 `activate_asap` → `manage_switch`  
6. 发布自省数据  

### write

`resource_manager_->write`；错误则停用相关控制器；检测周期超时并告警。

---

## 4.5 控制器生命周期编排

```
load → unconfigured
  configure → inactive   [链式：导出 reference/state 进 RM，先标为 unavailable]
  activate  → claim → assign → active  [导出接口改 available；可能 set_chained_mode]
  deactivate → release → inactive
  cleanup → unconfigured
  unload → shutdown → finalized → destroy
```

**强制规则（节选）：**

- 不能 unload 仍 active 的控制器；
- activate 前接口必须 available（考虑本轮将 deactivate 释放的接口）；
- 链式：须先激活 **following**，再激活 **preceding**；停用相反顺序传播。

---

## 4.6 加载 / 卸载 / 配置

| 操作 | 要点 |
|------|------|
| **Load** | 参数 `{name}.type` → pluginlib（`ControllerInterface` 或 `ChainableControllerInterface`）→ `init` → 加入 executor → 双缓冲交换 |
| **Configure** | `configure()`；链式 import 导出接口；重建拓扑排序 |
| **Unload** | 非 active；cleanup；shutdown；移出 executor 与 RT 列表 |
| **Reload libraries** | `reload_controller_libraries`；可选 `force_kill` |

---

## 4.7 switch_controllers 算法

1. 校验 RM 已初始化；解析 STRICT/BEST_EFFORT。  
2. 解析 activate/deactivate 列表；传播链式模式请求。  
3. 检查前置/后置依赖、fallback、接口可用性。  
4. 需切换 chained mode 的控制器：同周期 deactivate+activate。  
5. 异步控制器：`prepare_for_deactivation`；硬件：`prepare_command_mode_switch`。  
6. 置 `do_switch`；RT 或非 RT 调用 `manage_switch`。  
7. **`manage_switch` 顺序：**  
   `perform_command_mode_switch` → **deactivate** → `switch_chained_mode` → **activate**  
8. 评估声称结果；清理请求。

---

## 4.8 接口声称解析

控制器配置类型 → 名字列表：

| 类型 | CM 行为 |
|------|---------|
| ALL | 当前全部 available |
| INDIVIDUAL | 必须全部可声称 |
| INDIVIDUAL_BEST_EFFORT | 跳过缺失 |
| REGEX | 正则匹配 available |
| NONE | 空 |

Activate 时对每个 command 名：若已 claimed → 失败；否则 `claim_*` → `assign_interfaces` → lifecycle activate。

---

## 4.9 Python 工具

| 脚本 | 作用 |
|------|------|
| `spawner.py` | load →（可选 configure）→ activate；`--load-only`、`--inactive`、`--unload-on-kill` |
| `unspawner.py` | deactivate + unload |
| `hardware_spawner.py` | 硬件组件生命周期 |
| `controller_manager_services.py` | 服务客户端封装 |
| `launch_utils.py` | Launch 辅助 |

典型 Launch 用法：

```python
Node(
  package='controller_manager',
  executable='ros2_control_node',
  parameters=[robot_controllers, {'use_sim_time': use_sim_time}],
  output='screen',
)
# 另用 spawner 节点激活 joint_state_broadcaster、控制器等
```

---

## 4.10 服务与消息（controller_manager_msgs）

### 服务

| 服务 | 类型 | 作用 |
|------|------|------|
| `~/load_controller` | LoadController | 加载 |
| `~/unload_controller` | UnloadController | 卸载 |
| `~/configure_controller` | ConfigureController | 配置 |
| `~/cleanup_controller` | CleanupController | cleanup |
| `~/switch_controller` | SwitchController | 批量激活/停用 |
| `~/list_controllers` | ListControllers | 列表 |
| `~/list_controller_types` | ListControllerTypes | 插件类型 |
| `~/reload_controller_libraries` | ReloadControllerLibraries | 重载 .so |
| `~/list_hardware_components` | ListHardwareComponents | 硬件组件 |
| `~/list_hardware_interfaces` | ListHardwareInterfaces | 全局接口 |
| `~/set_hardware_component_state` | SetHardwareComponentState | 硬件生命周期 |

`SwitchController` 请求字段：`activate_controllers[]`、`deactivate_controllers[]`、`strictness`、`activate_asap`、`timeout`。

### 消息

| 消息 | 主要字段 |
|------|----------|
| `ControllerState` | name, state, type, is_async, update_rate, claimed/required interfaces, chain 信息 |
| `ChainConnection` | name, reference_interfaces |
| `HardwareComponentState` | name, type, plugin, state, interfaces |
| `HardwareInterface` | name, data_type, is_available, is_claimed |
| `ControllerManagerActivity` | 控制器与硬件的 NamedLifecycleState 快照 |
| `NamedLifecycleState` | name + lifecycle State |

话题：`~/activity`（常 transient_local）发布活动快照。

---

## 4.11 Controller Manager 类职责概览

`ControllerManager` 公开/内部能力（按职责分组，完整签名见头文件）：

1. **构造 / 初始化：** 绑定 executor、参数、可选已有 ResourceManager；`init_resource_manager(urdf)`。  
2. **控制器库：** load/unload/configure/cleanup/reload。  
3. **切换：** `switch_controller` / 内部 `manage_switch`。  
4. **RT API：** `read` / `update` / `write`。  
5. **查询：** list controllers/types/hardware。  
6. **硬件：** `set_hardware_component_state`。  
7. **链式：** 拓扑 `ControllerChainSpec`（preceding/following）、`set_chained_mode` 传播。  

`ControllerSpec`：控制器共享指针 + 信息字符串等运行时元数据。

---

## 4.12 时钟与周期

详见官方 `doc/clocks.rst` 与第 9 章。要点：

- CM 使用指定 clock（仿真时 `use_sim_time`）；  
- `period` 传给 `update` 应为测量周期，供积分/微分；  
- 异步控制器在独立线程跑 `update`，但仍由 CM 触发节奏。

---

## 4.13 错误处理策略

| 事件 | 行为 |
|------|------|
| 硬件 read ERROR | 组件 error；关联控制器停用 |
| 硬件 write DEACTIVATE | 组件转 inactive；控制器停用 |
| 控制器 update ERROR | 链式组停用；尝试 fallback_controllers |
| 切换失败 STRICT | 整次 switch 失败 |

---

## 4.14 可运行的运维示例

在已 source 工作空间且 `ros2_control_node` + 机器人描述已启动时：

```bash
# 列出控制器
ros2 control list_controllers

# 加载并激活（也可直接用 spawner）
ros2 control load_controller joint_state_broadcaster
ros2 control set_controller_state joint_state_broadcaster active

# 切换
ros2 control switch_controllers \
  --activate forward_position_controller \
  --deactivate joint_trajectory_controller \
  --strict
```

（完整 CLI 见第 7 章。）

---

## 4.15 相关链接

- 用户文档：<https://control.ros.org/master/doc/ros2_control/controller_manager/doc/userdoc.html>
- 可执行节点与参数说明：同上  
- ros2_control_demos：<https://github.com/ros-controls/ros2_control_demos>

下一章：命令在写出硬件前如何被 **joint_limits** 约束。
