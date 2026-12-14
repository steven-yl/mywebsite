---
title: "2. hardware_interface 技术详解"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 的 hardware_interface 技术详解。"
summary: "ros2_control 的 hardware_interface 技术详解。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 2
series_weight: 2
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 2. hardware_interface 技术详解

## 2.1 章节目标与边界

**是什么：** 硬件抽象层——定义「硬件组件」插件契约、状态/命令句柄、资源管理器，以及从 URDF 解析 `<ros2_control>` 的工具。

**为什么需要：** 把厂商驱动细节关在插件里，让控制器只依赖稳定的接口名字与读写语义。

**解决什么问题：** 多硬件共存时的接口注册、可用性、命令独占声称、生命周期与 read/write 调度。

**源码根目录：** `hardware_interface/`

---

## 2.2 模块划分

```
hardware_interface/
├── include/hardware_interface/
│   ├── resource_manager.hpp          # 资源中枢
│   ├── hardware_component_interface.hpp
│   ├── hardware_component.hpp        # 包装器（非插件）
│   ├── system|actuator|sensor_interface.hpp
│   ├── handle.hpp                    # State/Command
│   ├── loaned_*_interface.hpp
│   ├── component_parser.hpp
│   ├── hardware_info.hpp
│   └── types/ ...
├── include/mock_components/
│   └── generic_system.hpp
└── src/
    ├── resource_manager.cpp
    ├── hardware_component*.cpp
    ├── component_parser.cpp
    └── mock_components/generic_system.cpp
```

---

## 2.3 关键概念

### ResourceManager（资源管理器）

**是什么：** 拥有所有硬件组件与全部 State/Command 接口注册表的对象。  
**为什么需要：** 控制器不能持有裸指针互相踩踏；需要统一的 claim/available/lifecycle。  
**解决问题：** 接口命名空间冲突、命令双写、硬件错误时回收可用性。

### Handle / Loan

- **Handle**：指向一块类型化存储（常见 `double`）的命名对象，带 `shared_mutex`。
- **LoanedStateInterface / LoanedCommandInterface**：控制器侧的「借用」包装；命令借用带 **deleter**，析构时自动 `release`。

### 存在 / 可用 / 已声称

| 概念 | 含义 |
|------|------|
| exists / keys | 已从硬件 export 并登记 |
| available | 组件 configure 后进入可用列表，控制器可声称 |
| claimed（仅命令） | 某控制器独占写权限 |

---

## 2.4 类层次

```
rclcpp_lifecycle::LifecycleNodeInterface
        │
        ▼
HardwareComponentInterface
        ├── SystemInterface      (write = 0)
        ├── ActuatorInterface    (write = 0)
        └── SensorInterface      (write final → OK；无命令)

HardwareComponent  ← 包装 unique_ptr<HardwareComponentInterface>
  using System = Actuator = Sensor = HardwareComponent
```

插件实现 `*Interface`；ResourceManager 持有 `HardwareComponent` 包装器。

---

## 2.5 HardwareComponentInterface — 完整 API 解读

路径：`include/hardware_interface/hardware_component_interface.hpp`

### 2.5.1 初始化与生命周期钩子

| 方法 | 作用 |
|------|------|
| `init(HardwareComponentParams)` | 框架调用：建节点、调 `on_init` |
| `on_init(HardwareComponentInterfaceParams)` | **插件实现**：读参数、分配缓冲 |
| `define_custom_node_options()` | 自定义 Lifecycle 节点选项 |
| `on_configure / on_cleanup / on_activate / on_deactivate / on_shutdown / on_error` | 标准生命周期回调 |

**状态语义：**

- **UNCONFIGURED**（`on_init` / `on_cleanup`）：通信未就绪，接口不在 available。
- **INACTIVE**（`on_configure` / `on_deactivate`）：可建立通信；按文档设计命令本应受限，当前实现中命令接口仍可能可用（见官方 lifecycle RST 与 issue #931）。
- **ACTIVE**（`on_activate`）：上电/松闸，应执行命令。
- **FINALIZED**（`on_shutdown`）：可卸载。

### 2.5.2 导出接口

| 方法 | 作用 |
|------|------|
| `export_state_interfaces()` | **已弃用**，返回 `vector<StateInterface>` |
| `on_export_state_interfaces()` | 推荐：返回 `ConstSharedPtr` 列表 |
| `export_unlisted_state_interface_descriptions()` | 运行时额外状态描述 |
| `export_command_interfaces()` | **已弃用** |
| `on_export_command_interfaces()` | 推荐命令导出 |
| `export_unlisted_command_interface_descriptions()` | 额外命令描述 |

Sensor 重写命令导出为空；`write` 为 `final` 且恒 OK。

### 2.5.3 模式切换与 I/O

| 方法 | 作用 |
|------|------|
| `prepare_command_mode_switch(start, stop)` | **非 RT**：检查能否切换控制模式（如位置↔速度） |
| `perform_command_mode_switch(start, stop)` | **RT**：真正切换 |
| `read(time, period) = 0` | 从硬件读入 state |
| `write(time, period)` | 写出 command（Sensor 默认 OK） |
| `trigger_read` / `trigger_write` | 框架封装：同步或异步执行 + 统计 |

异步组件用独立线程跑 read/write，主循环只触发。详见第 9 章。

### 2.5.4 状态/命令访问（硬件侧）

| 方法 | 作用 |
|------|------|
| `has_state` / `get_state_interface_handle` | 查询状态句柄 |
| `set_state<T>(name, value)` / `get_state<T>(name)` | 便捷读写 |
| `set_state` / `get_state` 带 SharedPtr 与 wait 标志 | 可等待锁（**非 RT** 场景） |
| `has_command` / `get_command_interface_handle` | 命令句柄 |
| `set_command` / `get_command` | 对称 API |

### 2.5.5 其它

| 方法 | 作用 |
|------|------|
| `get_name` / `get_group_name` | 组件名与 URDF group |
| `get_lifecycle_state` / `set_lifecycle_state` / `get_lifecycle_id` | 生命周期 |
| `get_logger` / `get_clock` / `get_node` | ROS 基础设施 |
| `get_hardware_info` | 解析后的 `HardwareInfo` |
| `pause_async_operations` / `stop_async_handler` / `prepare_for_activation` | 异步控制 |
| `enable_introspection` | pal_statistics 自省 |
| `init_hardware_status_message` / `update_hardware_status_message` | 硬件状态消息 |

---

## 2.6 System / Actuator / Sensor

```cpp
// SystemInterface / ActuatorInterface
return_type write(const rclcpp::Time &, const rclcpp::Duration &) override = 0;

// SensorInterface
std::vector<CommandInterface::SharedPtr> on_export_command_interfaces() override { return {}; }
return_type write(...) final { return return_type::OK; }
```

**选用指南：** 整机一个驱动用 System；可热插拔单轴用 Actuator；无执行器用 Sensor。

---

## 2.7 HardwareComponent 包装器

路径：`hardware_component.hpp`

| 方法 | 作用 |
|------|------|
| `initialize(params)` | 调底层 init，返回生命周期 State |
| `configure/cleanup/shutdown/activate/deactivate/error` | 转发生命周期 |
| `export_state_interfaces` / `export_command_interfaces` | 转发导出 |
| `prepare/perform_command_mode_switch` | 转发模式切换 |
| `read` / `write` | 调 `trigger_*`，记录时间与统计 |
| `get_last_read_time` / `get_last_write_time` | 上次成功 I/O 时间 |
| `get_read_statistics` / `get_write_statistics` | 滑动统计 |
| `get_mutex` | 组件级递归锁（RM 调度用） |

别名：`using System = HardwareComponent;` 等同 Actuator、Sensor。

---

## 2.8 Handle、StateInterface、CommandInterface

路径：`handle.hpp`

### Handle

| 方法 | 作用 |
|------|------|
| 多种构造（InterfaceDescription / prefix+name / 弃用裸指针） | 创建 |
| `operator bool` | 是否有效 |
| `get_name` / `get_interface_name` / `get_prefix_name` | 命名 |
| `get_optional<T>()` / 带 shared_lock | 非阻塞读 |
| `get_value` / `set_value`（可 wait_for_lock） | 读写 |
| `get_mutex` | `shared_mutex` |
| `get_data_type` / `is_castable_to_double` / `is_valid` | 类型信息 |

支持的数据类型见 `HandleDataType`：`double`、`float`、`bool`、整数族等。

### StateInterface

在 Handle 之上增加 `registerIntrospection` / `unregisterIntrospection`。

### CommandInterface

| 方法 | 作用 |
|------|------|
| `set_on_set_command_limiter(fn)` | 注册限幅回调 |
| `set_limited_value<T>` | 经限幅再写入 |
| `is_limited` | 本周期是否被限幅 |
| introspection 注册 | 同 State |

---

## 2.9 Loaned 接口

### LoanedStateInterface

| 方法 | 作用 |
|------|------|
| 构造 `(ConstSharedPtr)` / 带 `Deleter` | 借用 |
| `get_optional<T>(max_tries=10)` | try-lock 重试读 |
| `get_name` 等 | 透传 |
| 析构 | 调用 deleter（状态通常无独占释放逻辑） |

### LoanedCommandInterface

同上，并增加：

| 方法 | 作用 |
|------|------|
| `set_value<T>(..., max_tries=10)` | 内部走 `set_limited_value` |
| `get_optional` | 读回当前命令 |

**RT 注意：** 使用 try-lock + 有限重试，避免阻塞整个控制周期。

---

## 2.10 ResourceManager — 完整 API 解读

路径：`resource_manager.hpp` / `resource_manager.cpp`

### 构造与加载

| 方法 | 作用 |
|------|------|
| 多种 ctor（clock+logger / URDF / `ResourceManagerParams`） | 创建 |
| `load_and_initialize_components(params)` | 解析 URDF、pluginlib 加载、init |
| `import_joint_limiters(urdf)` | 导入关节限位 |
| `are_components_initialized` | 是否已加载 |
| `shutdown_components` | 关闭全部组件 |

### 状态接口

| 方法 | 作用 |
|------|------|
| `claim_state_interface(key)` | 借用状态 |
| `state_interface_keys` / `available_state_interfaces` | 列表 |
| `state_interface_is_available` / `state_interface_exists` | 查询 |
| `get_state_interface_data_type` | 数据类型 |

### 命令接口

| 方法 | 作用 |
|------|------|
| `claim_command_interface(key)` | **独占**借用 |
| `command_interface_is_claimed` | 是否已被占 |
| `command_interface_keys` / `available_*` / `exists` / `is_available` | 对称查询 |
| `get_command_interface_data_type` | 类型 |

### 控制器链式接口导入

| 方法 | 作用 |
|------|------|
| `import_controller_exported_state_interfaces` | 注册控制器导出的状态 |
| `make_controller_exported_state_interfaces_available/unavailable` | 激活时可用 |
| `remove_controller_exported_state_interfaces` | 清理 |
| `import_controller_reference_interfaces` | 注册 reference（命令型） |
| `make_controller_reference_interfaces_available/unavailable` | 可用性 |
| `remove_controller_reference_interfaces` | 清理 |
| `get_controller_*_interface_names` | 查询 |
| `cache_controller_to_hardware` / `get_cached_controllers_to_hardware` | 硬件故障时反查控制器 |

### 组件管理与 RT

| 方法 | 作用 |
|------|------|
| `import_component(System/Actuator/Sensor, params)` | 运行时导入 |
| `actuator/sensor/system_components_size` | 计数 |
| `get_components_status` | 运行时信息 map |
| `get_hard_joint_limits` / `get_soft_joint_limits` | 限位表 |
| `set_component_state(name, target)` | 多步生命周期迁移 |
| `prepare/perform_command_mode_switch` | 聚合所有组件 |
| `enforce_command_limits(period)` | RT 限幅 |
| `read(time, period)` / `write(time, period)` | 聚合 I/O，返回 `HardwareReadWriteStatus` |
| `set_on_component_state_switch_callback` | 状态切换回调 |
| `get_robot_description` | URDF 字符串 |

`HardwareReadWriteStatus`：`result` + `failed_hardware_names`。

---

## 2.11 Read / Write 算法

### Read（简化伪代码）

```
try_lock(resources_lock) else return
for each component in actuators, sensors, systems:
  try_lock(component.mutex) else skip
  if should_run_this_cycle(rw_rate, cm_rate, now):  # 相位误差最小调度
    status = component.read(time, period)
    update statistics
    if status != OK:
      component.error(); mark failed; strip available interfaces
      if in group G: propagate error to group peers
```

**速率调度直觉：** 若组件 `rw_rate` 低于 CM 频率，并非简单整除丢拍，而是选择「执行 vs 跳过」中更接近理想相位的一侧，减小抖动。

### Write

对 actuators + systems 同样模式。返回 `DEACTIVATE` 时可将组件降为 INACTIVE。

### 命令声称算法

```
assert available(key)
lock claimed_map
  if already claimed: throw
  mark claimed
return LoanedCommandInterface(handle, deleter=release)
```

---

## 2.12 URDF 解析（component_parser）

### API

| 函数 | 作用 |
|------|------|
| `parse_control_resources_from_urdf(urdf)` | → `vector<HardwareInfo>` |
| `parse_state_interface_descriptions(...)` | ComponentInfo → InterfaceDescription |
| `parse_command_interface_descriptions(...)` | 同上 |

### 典型片段（可放入机器人 URDF）

```xml
<ros2_control name="RRBotSystem" type="system">
  <hardware>
    <plugin>mock_components/GenericSystem</plugin>
    <param name="calculate_dynamics">false</param>
  </hardware>
  <joint name="joint1">
    <command_interface name="position">
      <param name="min">-1</param>
      <param name="max">1</param>
    </command_interface>
    <state_interface name="position"/>
    <state_interface name="velocity"/>
  </joint>
</ros2_control>
```

**关键字段（HardwareInfo）：** `name`、`type`、`group`、`hardware_plugin_name`、`is_async`、`rw_rate`、joints/sensors/gpios/transmissions、mimic、limits。

标准接口名常量（`hardware_interface_type_values.hpp`）：`position`、`velocity`、`acceleration`、`effort`、`torque`、`force`、`current`、`temperature` 等。

---

## 2.13 Mock：GenericSystem

插件名：`mock_components/GenericSystem`  
头文件：`include/mock_components/generic_system.hpp`

| 方法 | 行为 |
|------|------|
| `on_init` / `on_configure` | 读 mock 参数、准备存储 |
| `export_unlisted_command_interface_descriptions` | 可选假 GPIO/传感器命令 |
| `prepare/perform_command_mode_switch` | 支持多模式 mock |
| `read` | 命令镜像到状态；可选欧拉积分动力学；mimic 关节 |
| `write` | OK |

**参数：** `calculate_dynamics`、`disable_commands`、`mock_gpio_commands`、`mock_sensor_commands`、`position_state_following_offset` 等。

**适用：** 无硬件 CI、控制器逻辑联调。非物理精确仿真（精确仿真用 gz_ros2_control）。

---

## 2.14 辅助类型与工具

| 模块 | 内容 |
|------|------|
| `lexical_casts.hpp` | 安全字符串数值解析、`parse_bool`、`parse_array` |
| `helpers.hpp` | 容器查找/添加/唯一性 |
| `lifecycle_helpers.hpp` | `lifecycleStateThatRequiresNoAction` |
| `introspection.hpp` | `REGISTER_ROS2_CONTROL_INTROSPECTION` 宏 |
| `MovingAverageStatistics*` | Welford 在线均值/方差 |
| `return_type` | `OK` / `ERROR` / `DEACTIVATE` |

---

## 2.15 使用方式与调用关系

```
ControllerManager::init_resource_manager(urdf)
  → ResourceManager::load_and_initialize_components
      → parse_control_resources_from_urdf
      → pluginlib::create → HardwareComponentInterface::init
      → export interfaces → internal maps

CM 每个周期:
  rm.read() → controllers update → rm.enforce_command_limits() → rm.write()

控制器激活:
  rm.claim_command_interface / claim_state_interface
  → controller.assign_interfaces(loans)
```

---

## 2.16 示例：最小自定义 System 骨架

```cpp
#include "hardware_interface/system_interface.hpp"
#include "pluginlib/class_list_macros.hpp"

class MyRobot : public hardware_interface::SystemInterface
{
public:
  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareComponentInterfaceParams & params) override
  {
    if (hardware_interface::SystemInterface::on_init(params) !=
        CallbackReturn::SUCCESS)
    {
      return CallbackReturn::ERROR;
    }
    // 按 get_hardware_info().joints 分配缓冲
    return CallbackReturn::SUCCESS;
  }

  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State &) override
  {
    return CallbackReturn::SUCCESS;
  }

  hardware_interface::return_type read(
    const rclcpp::Time &, const rclcpp::Duration &) override
  {
    // 从驱动读编码器 → set_state("joint1/position", q);
    return hardware_interface::return_type::OK;
  }

  hardware_interface::return_type write(
    const rclcpp::Time &, const rclcpp::Duration &) override
  {
    // auto cmd = get_command("joint1/position"); 下发驱动
    return hardware_interface::return_type::OK;
  }
};

PLUGINLIB_EXPORT_CLASS(MyRobot, hardware_interface::SystemInterface)
```

编译为插件库并在 `plugins.xml` 中注册后，URDF 的 `<plugin>` 填入完整类名即可。

---

## 2.17 相关链接

- 用户文档：<https://control.ros.org/master/doc/ros2_control/hardware_interface/doc/hardware_components_userdoc.html>
- 设计与路线图：<https://github.com/ros-controls/roadmap>
- ros_control（ROS 1）论文背景：Chitta, Romano 等，*ros_control: A generic and simple control framework for ROS*（ROSCon / 相关白皮书）
- 博客：<https://control.ros.org/> 教程；PickNik、PAL Robotics 技术博文

下一章：控制器如何声明接口并实现 `update`。
