---
title: "3. controller_interface 技术详解"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 的 controller_interface 技术详解。"
summary: "ros2_control 的 controller_interface 技术详解。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 3
series_weight: 3
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 3. controller_interface 技术详解

## 3.1 章节目标与边界

**是什么：** 控制器插件的 C++ API——生命周期节点、接口配置声明、实时 `update`，以及可级联的 `ChainableControllerInterface` 与语义组件。

**为什么需要：** 统一「控制器要哪些硬件接口、如何更新、如何被其它控制器驱动」的契约，使 `controller_manager` 能自动声称资源与排序。

**源码根目录：** `controller_interface/`

---

## 3.2 类层次

```
LifecycleNodeInterface
    └── ControllerInterfaceBase          # 抽象基类（勿直接当最终控制器基类乱用）
            ├── ControllerInterface      # 不可链式
            └── ChainableControllerInterface  # 可链式
```

---

## 3.3 关键概念

### InterfaceConfiguration

控制器告诉 CM：「我要哪些接口」。

```cpp
enum class interface_configuration_type : std::uint8_t
{
  ALL,                   // 所有当前可用接口
  INDIVIDUAL,            // names 中列出的必须全部存在
  NONE,                  // 不要任何接口
  INDIVIDUAL_BEST_EFFORT,// 存在的子集即可
  REGEX                  // names 为正则，匹配可用接口
};

struct InterfaceConfiguration
{
  interface_configuration_type type;
  std::vector<std::string> names;
};
```

**为什么需要多种类型：** 固定机械臂用 `INDIVIDUAL`；通用适配器用 `ALL`/`REGEX`；可选传感器用 `INDIVIDUAL_BEST_EFFORT`。

### return_type

控制器：`OK` / `ERROR`（与硬件的 `DEACTIVATE` 不同）。`ERROR` 会触发 CM 停用该控制器（及链式相关组）并尝试 fallback。

### 语义组件（Semantic Components）

把「多个原始接口」打包成有意义的设备模型（如 IMU 的 orientation + angular_velocity + linear_acceleration），减少控制器里手写字符串拼接。

---

## 3.4 ControllerInterfaceBase — 完整 API

路径：`controller_interface_base.hpp` / `.cpp`

### 3.4.1 纯虚（必须实现）

| 方法 | 作用 |
|------|------|
| `command_interface_configuration() const` | 声明命令接口需求 |
| `state_interface_configuration() const` | 声明状态接口需求 |
| `on_init()` | 节点建好后初始化（声明参数等） |
| `update(time, period)` | **RT** 控制律 |
| `is_chainable() const` | 是否可链式 |
| `export_reference_interfaces()` | 导出供前置控制器写的 reference |
| `export_state_interfaces()` | 导出供其它控制器读的状态 |
| `set_chained_mode(bool)` | 进入/退出链式模式 |
| `is_in_chained_mode() const` | 查询 |

### 3.4.2 可覆盖

| 方法 | 默认行为 |
|------|----------|
| `assign_interfaces(cmds, states)` | move 进 `command_interfaces_` / `state_interfaces_` |
| `release_interfaces()` | clear 两个 vector |
| `define_custom_node_options()` | 默认节点选项 |

### 3.4.3 非虚公共方法

| 方法 | 作用 |
|------|------|
| `init(ControllerInterfaceParams)` | 创建 LifecycleNode、注册回调、调 `on_init` |
| `init(...)` 弃用重载 | 转调 params 版 |
| `configure()` | 读 `update_rate`/`is_async`/`thread_priority`，可启动异步 handler，再 `node->configure()` |
| `trigger_update(time, period)` | 同步调 `update`，或触发异步 |
| `get_node()` | LifecycleNode |
| `get_lifecycle_state()` / `get_lifecycle_id()` | 状态；**id 缓存适合 RT** |
| `get_update_rate()` / `is_async()` | 更新配置 |
| `get_robot_description()` | URDF |
| `get_hard_joint_limits()` / `get_soft_joint_limits()` | 限位表 |
| `auto_declare<T>(name, default)` | 参数声明辅助 |
| `wait_for_trigger_update_to_finish()` | 异步：等待本周期完成 |
| `prepare_for_deactivation()` | 设 skip 标志并等异步结束 |
| `get_name()` | 控制器名 |
| `enable_introspection(bool)` | 统计注册 |

### 3.4.4 生命周期回调（继承自 Lifecycle，在 init 时挂到内部节点）

| 回调 | 典型用途 |
|------|----------|
| `on_configure` | 分配 RT 缓冲、resize 接口相关内存 |
| `on_activate` | 重置积分器、同步当前状态 |
| `on_deactivate` | 停止对外命令语义 |
| `on_cleanup` | 释放 configure 资源 |
| `on_shutdown` | 最终清理 |
| `on_error` | 错误恢复 |

### 3.4.5 保护成员

- `command_interfaces_`：`vector<LoanedCommandInterface>`
- `state_interfaces_`：`vector<LoanedStateInterface>`
- `stats_registrations_`

---

## 3.5 ControllerInterface（非链式）

路径：`controller_interface.hpp` / `.cpp`

对链式相关方法给出 **final** 桩实现：

| 方法 | 返回 |
|------|------|
| `is_chainable()` | `false` |
| `export_state_interfaces()` | `{}` |
| `export_reference_interfaces()` | `{}` |
| `set_chained_mode` | `false` |
| `is_in_chained_mode` | `false` |

仍须实现：`on_init`、`update`、两个 `*_interface_configuration`。

---

## 3.6 ChainableControllerInterface — 完整 API

路径：`chainable_controller_interface.hpp` / `.cpp`

### 3.6.1 对外 final 行为

| 方法 | 行为 |
|------|------|
| `update(time, period)` | 若 **非** 链式：先 `update_reference_from_subscribers`；然后 **总是** `update_and_write_commands` |
| `is_chainable()` | `true` |
| `export_state_interfaces()` | 调导出钩子，校验名字唯一且带控制器名前缀 |
| `export_reference_interfaces()` | 同上 |
| `set_chained_mode(bool)` | **仅非 ACTIVE** 时可切换；调 `on_set_chained_mode` |
| `is_in_chained_mode()` | 读标志 |

**设计要点：** 链式模式下关闭外部订阅参考，改由前置控制器写 reference 接口。

### 3.6.2 保护虚方法（实现控制律处）

| 方法 | 纯虚？ | 作用 |
|------|--------|------|
| `update_reference_from_subscribers(time, period)` | **是** | 从 topic/service 填内部参考 |
| `update_and_write_commands(time, period)` | **是** | 计算并写 loaned command |
| `on_set_chained_mode(bool)` | 否，默认 true | 订阅者启用/禁用 |
| `on_export_reference_interfaces_list()` | 否，默认 `{}` | **推荐** 导出 reference |
| `on_export_state_interfaces_list()` | 否，默认 `{}` | **推荐** 导出 state |
| `on_export_reference_interfaces()` | 否 | **弃用** 旧导出 |
| `on_export_state_interfaces()` | 否 | **弃用** 旧导出 |

### 3.6.3 链式数据流

```
[前置控制器] --command--> reference interfaces of [后置 PID]
                              │
                              ▼
                    update_and_write_commands()
                              │
                              ▼
                    hardware command interfaces
```

术语（官方）：

- **preceding（前置）**：声称并写入另一方的 reference；
- **following（后置）**：导出 reference，可被前置驱动。

---

## 3.7 ControllerInterfaceParams

| 字段 | 含义 |
|------|------|
| `controller_name` | 名称 |
| `robot_description` | URDF |
| `update_rate` | 控制器目标 Hz（可低于 CM） |
| `controller_manager_update_rate` | CM Hz |
| `node_namespace` / `node_options` | 节点 |
| `hard_joint_limits` / `soft_joint_limits` | 限位 map |

---

## 3.8 辅助函数与语义组件

### helpers.hpp

| 函数 | 作用 |
|------|------|
| `get_ordered_interfaces(...)` | 按名字顺序抽取 loaned 接口 |
| `interface_list_contains_interface_type(...)` | 类型是否在列表中 |

### 语义组件一览（`include/semantic_components/`）

| 类 | 是什么 | 解决什么 |
|----|--------|----------|
| `SemanticComponentInterface` | 状态侧基类：按约定接口名 loan | 统一 `assign_loaned_interfaces` |
| `IMUSensor` | 姿态/角速度/线加速度 | IMU 消息填充 |
| `ForceTorqueSensor` | 六维力/力矩 | F/T 传感器 |
| `PoseSensor` | 位姿 | 定位/跟踪 |
| `GPSSensor` | GPS 字段 | 户外定位 |
| `MagneticFieldSensor` | 磁场 | 磁力计 |
| `RangeSensor` | 距离 | 超声/ToF |
| `SemanticComponentCommandInterface` | 命令侧基类 | 设备命令打包 |
| `LedRgbDevice` | RGB LED 命令 | 灯带/指示灯 |

另有 `tf_prefix.hpp`（TF 前缀工具）、`test_utils.hpp`（测试生命周期辅助）。

---

## 3.9 最小可编译控制器示例

以下为**结构示例**（需链入 `controller_interface`、用 pluginlib 导出，并在已启动的 CM 环境中加载；单独 `g++` 无 CM 无法完整跑通，但展示全部必写方法）：

```cpp
#include "controller_interface/controller_interface.hpp"
#include "pluginlib/class_list_macros.hpp"

class GainController : public controller_interface::ControllerInterface
{
public:
  controller_interface::CallbackReturn on_init() override
  {
    gain_ = auto_declare<double>("gain", 1.0);
    return CallbackReturn::SUCCESS;
  }

  controller_interface::InterfaceConfiguration
  command_interface_configuration() const override
  {
    return {controller_interface::interface_configuration_type::INDIVIDUAL,
            {"joint1/effort"}};
  }

  controller_interface::InterfaceConfiguration
  state_interface_configuration() const override
  {
    return {controller_interface::interface_configuration_type::INDIVIDUAL,
            {"joint1/position"}};
  }

  controller_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State &) override
  {
    return CallbackReturn::SUCCESS;
  }

  controller_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State &) override
  {
    return CallbackReturn::SUCCESS;
  }

  controller_interface::return_type update(
    const rclcpp::Time &, const rclcpp::Duration &) override
  {
    const auto q = state_interfaces_[0].get_optional();
    if (!q) {
      return controller_interface::return_type::ERROR;
    }
    // 示例律：τ = -K q  （简单弹簧）
    if (!command_interfaces_[0].set_value(-gain_ * q.value())) {
      return controller_interface::return_type::ERROR;
    }
    return controller_interface::return_type::OK;
  }

private:
  double gain_{1.0};
};

PLUGINLIB_EXPORT_CLASS(GainController, controller_interface::ControllerInterface)
```

控制律（示例）：

$$
\tau = -K\, q
$$

---

## 3.10 链式控制器示例骨架

```cpp
class PidChainable : public controller_interface::ChainableControllerInterface
{
public:
  // command/state_interface_configuration、on_init 等同前...

  std::vector<hardware_interface::CommandInterface::SharedPtr>
  on_export_reference_interfaces_list() override
  {
    // 返回名为 "pid_left/joint1/velocity" 等形式的 SharedPtr
    return reference_ptrs_;
  }

  bool on_set_chained_mode(bool chained) override
  {
    if (chained) {
      // 关闭 subscriber
    } else {
      // 打开 subscriber
    }
    return true;
  }

  controller_interface::return_type update_reference_from_subscribers(
    const rclcpp::Time &, const rclcpp::Duration &) override
  {
    // 从 topic 写入 reference 内部存储
    return controller_interface::return_type::OK;
  }

  controller_interface::return_type update_and_write_commands(
    const rclcpp::Time &, const rclcpp::Duration &) override
  {
    // PID: u = Kp e + Ki ∫e + Kd ė ，写入 hardware command
    return controller_interface::return_type::OK;
  }
};
```

经典 PID：

$$
u(t) = K_p e(t) + K_i \int_0^t e(\tau)\,d\tau + K_d \dot{e}(t),\quad e = r - y
$$

离散（前向欧拉，周期 $\Delta t$）：

$$
\begin{aligned}
I_k &= I_{k-1} + e_k \Delta t \\
u_k &= K_p e_k + K_i I_k + K_d \frac{e_k - e_{k-1}}{\Delta t}
\end{aligned}
$$

---

## 3.11 使用场景与调用关系

```
pluginlib 加载
  → ControllerInterfaceBase::init(params)
  → CM configure()
      →（链式）export_* → RM.import_*
  → CM switch activate
      → claim interfaces → assign_interfaces → node->activate()
  → 每周期 trigger_update()
  → deactivate → release_interfaces
```

**适用条件：**

- 非链式：单一职责、参考来自 ROS 话题/Action；
- 链式：内环需被外环复用，或要在运行时「只激内环 / 整链激活」灵活调试。

---

## 3.12 相关链接

- 链式设计稿：<https://github.com/ros-controls/roadmap/blob/master/design_drafts/controller_chaining.md>
- 官方控制器实现：<https://github.com/ros-controls/ros2_controllers>
- 文档：<https://control.ros.org/master/doc/ros2_control/controller_manager/doc/controller_chaining.html>

下一章进入 **controller_manager** 运行时：如何把上述契约变成 RT 循环与服务。
