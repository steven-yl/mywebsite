---
title: "5. joint_limits 技术详解"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 的 joint_limits 技术详解。"
summary: "ros2_control 的 joint_limits 技术详解。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 5
series_weight: 5
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 5. joint_limits 技术详解

## 5.1 章节目标与边界

**是什么：** 关节限位的数据结构、从 ROS 参数/URDF 加载的工具，以及可插件化的限幅器（饱和、软限位、轨迹点限幅）。

**为什么需要：** 控制器算得的命令可能超出机械/电气能力；必须在 RT 路径把位置、速度、加速度、力矩等限制在安全包络内。

**解决什么问题：** 硬限位撞机、超速、超力矩；以及 URDF `<safety_controller>` 风格的渐近软限位。

**源码根目录：** `joint_limits/`

---

## 5.2 模块结构

```
joint_limits/
├── include/joint_limits/
│   ├── joint_limits.hpp              # JointLimits / SoftJointLimits
│   ├── data_structures.hpp           # JointControlInterfacesData 等
│   ├── joint_limiter_interface.hpp
│   ├── joint_saturation_limiter.hpp
│   ├── joint_soft_limiter.hpp
│   ├── joint_limits_helpers.hpp      # 边界计算
│   ├── joint_limits_rosparam.hpp
│   └── joint_limits_urdf.hpp
├── src/
│   ├── joint_saturation_limiter.cpp  # JointTrajectoryPoint
│   ├── joint_range_limiter.cpp       # JointControlInterfacesData 饱和
│   ├── joint_soft_limiter.cpp
│   └── joint_limits_helpers.cpp
└── joint_limiters.xml                # pluginlib
```

---

## 5.3 数据结构

### JointLimits（硬限位）

| 字段 | 含义 |
|------|------|
| `min_position` / `max_position` | 位置界 |
| `max_velocity` | 最大速度幅值 |
| `max_acceleration` / `max_deceleration` | 加/减速度幅值 |
| `max_jerk` | 加加速度 |
| `max_effort` | 最大力矩/力幅值 |
| `has_*_limits` | 对应使能标志 |
| `angle_wraparound` | 连续旋转关节 |

方法：`disable_all_limits()`、`to_string()`。

### SoftJointLimits

对应 URDF `<safety_controller>`：

| 字段 | 含义 |
|------|------|
| `min_position` / `max_position` | 软位置界（通常严于硬界） |
| `k_position` | 位置→速度软壁增益 |
| `k_velocity` | 速度→力矩软壁增益 |

### JointControlInterfacesData

可选字段：`position` / `velocity` / `effort` / `acceleration` / `jerk`（`optional`）+ `joint_name`。  
查询：`has_data()`、`has_position()` 等。

### 边界结构

`PositionLimits`、`VelocityLimits`、`EffortLimits`、`AccelerationLimits`：各含 `lower_limit`、`upper_limit`。

---

## 5.4 类层次与插件

```
JointLimiterInterface<T>
 └── JointSaturationLimiter<T>
      ├── T = trajectory_msgs::msg::JointTrajectoryPoint
      ├── T = JointControlInterfacesData   // “range” 饱和
      └── JointSoftLimiter                 // 继承 interfaces 特化
```

**插件名（`joint_limiters.xml`）：**

1. `joint_limits/JointTrajectoryPointSaturationLimiter`  
2. `joint_limits/JointInterfacesSaturationLimiter`  
3. `joint_limits/JointInterfacesSoftLimiter`  

说明：没有单独的 `JointRangeLimiter` 类名；range 即 `JointSaturationLimiter<JointControlInterfacesData>`。

---

## 5.5 JointLimiterInterface\<T\> — 完整方法

| 方法 | 作用 |
|------|------|
| `init(joint_names, param_itf, logging_itf, robot_description_topic)` | 声明/加载参数；动态参数回调；`on_init`。**注：从 topic 读 URDF 仍为 TODO** |
| `init(names, limits, soft_limits, param_itf, logging_itf)` | 直接注入限位向量 |
| `init(names, Node)` / `init(names, LifecycleNode)` | 便捷重载 |
| `configure(current_joint_states)` | → `on_configure` |
| `enforce(current, desired, dt)` | 读 RT 缓冲中的最新限位 → `on_enforce` |
| `reset_internals()` | 纯虚：清内部状态 |
| `on_init` / `on_configure` / `on_enforce` | 纯虚钩子 |
| `has_logging_interface` / `has_parameter_interface` | 空指针安全 |

成员含：`RealtimeBuffer` 包装的限位（支持动态参数更新）。

---

## 5.6 JointSaturationLimiter\<T\> — 方法

| 方法 | 作用 |
|------|------|
| 构造/析构 | 创建 `RCL_ROS_TIME` 时钟 |
| `on_init()` | 默认成功；**interfaces 特化要求恰好 1 个关节** |
| `on_configure(current)` | `prev_command_ = current` |
| `on_enforce(...)` | 见下文算法 |
| `reset_internals()` | 清空 `prev_command_` |

---

## 5.7 JointSoftLimiter — 方法

| 方法 | 作用 |
|------|------|
| `on_init()` | 单关节；清空 prev |
| `on_enforce(actual, desired, dt)` | 软+硬限幅 |
| `has_soft_position_limits(soft)` | min/max 有限且跨度 > 1e-10 |
| `has_soft_limits(soft)` | 软位置界 **且** `k_position` 有限非零 |

---

## 5.8 算法与公式

以下实现于 `joint_limits_helpers.cpp`、`joint_range_limiter.cpp`、`joint_soft_limiter.cpp`、`joint_saturation_limiter.cpp`。

### 5.8.1 位置可达集 `compute_position_limits`

给定实际/参考位置、速度界、加速度界、周期 $\Delta t$：

$$
\Delta v =
\begin{cases}
|v_{\mathrm{act}}| + a_{\max}\Delta t & \text{若有加速度限位} \\
v_{\max} & \text{否则}
\end{cases}
$$

$$
v_{\mathrm{eff}} = \min(v_{\max}, \Delta v),\quad
\Delta x = v_{\mathrm{eff}}\,\Delta t
$$

$$
\begin{aligned}
x_{\mathrm{lo}} &= \max\big(\min(x_{\mathrm{ref}}-\Delta x,\, x_{\max}),\, x_{\min}\big) \\
x_{\mathrm{hi}} &= \min\big(\max(x_{\mathrm{ref}}+\Delta x,\, x_{\min}),\, x_{\max}\big)
\end{aligned}
$$

参考位置优先用 **上一拍命令**（避免状态延迟导致过度保守）。若实际位置超出硬限位超过容差（约 $0.0087\,\mathrm{rad}\approx 0.5^\circ$）则抛异常。

### 5.8.2 速度界 `compute_velocity_limits`

$$
v \in [-v_{\max}, v_{\max}]
$$

考虑位置剩余行程：

$$
v_{\mathrm{lo}} = \max\!\left(\frac{x_{\min}-x}{\Delta t},\, -v_{\max}\right),\quad
v_{\mathrm{hi}} = \min\!\left(\frac{x_{\max}-x}{\Delta t},\, v_{\max}\right)
$$

若有加速度限位，再与 $v_{\mathrm{prev}}\pm a_{\max}\Delta t$ 取交。靠近/越出位置界时速度被压到 0。

### 5.8.3 力矩界 `compute_effort_limits`

$$
\tau \in [-\tau_{\max}, \tau_{\max}]
$$

- 在下界且 $v\le 0$ → $\tau_{\mathrm{lo}}=0$（禁止继续往界外推）  
- 在上界且 $v\ge 0$ → $\tau_{\mathrm{hi}}=0$  
超速时有类似切断逻辑。

### 5.8.4 加速度界 `compute_acceleration_limits`

若正在减速（加速度与速度异号）且存在减速度限位 → 使用 $\pm a_{\mathrm{decel}}$；否则若有加速度限位 → $\pm a_{\mathrm{accel}}$。

### 5.8.5 Jerk

$$
j \leftarrow \mathrm{clamp}(j, -j_{\max}, j_{\max})
$$

### 5.8.6 Interfaces 饱和（range limiter）

对 `desired` 中存在的每个接口：用上述 helper 算界，再 `std::clamp`，写回 `desired`，并更新 `prev_command_`。

### 5.8.7 软限位（URDF safety_controller 风格）

软速度走廊（使用 **上一拍命令位置** $x_{\mathrm{prev}}$）：

$$
\begin{aligned}
v_{\mathrm{soft,min}} &= \mathrm{clamp}\big(-k_p(x_{\mathrm{prev}}-x_{\mathrm{soft,min}}),\, -v_{\max},\, v_{\max}\big) \\
v_{\mathrm{soft,max}} &= \mathrm{clamp}\big(-k_p(x_{\mathrm{prev}}-x_{\mathrm{soft,max}}),\, -v_{\max},\, v_{\max}\big)
\end{aligned}
$$

直觉：靠近软上界时 $x_{\mathrm{prev}}-x_{\mathrm{soft,max}}\to 0^+$，正向速度被压低；越过软界后进一步收紧。

若实际位置超出硬界（容差约 $0.002$）→ 软速度置 0。  
若在软位置带外 → 速度幅值可被强制到很小值（实现中约 $1^\circ/\mathrm{s}$）。

位置命令与 $x_{\mathrm{prev}}+v_{\mathrm{soft}}\Delta t$ 及软/硬位置界取交后 clamp。

软力矩（有 `k_velocity` 时）：

$$
\tau_{\mathrm{soft,min}} = \mathrm{clamp}\big(-k_v(v - v_{\mathrm{soft,min}}),\, -\tau_{\max},\, \tau_{\max}\big)
$$

（上界对称。）再与硬力矩界相交。

这与 PR2 / ROS 1 `joint_limits_interface` 的 soft limit 思想一致：用增益把「靠近边界」映射为「允许速度/力矩收缩」。

### 5.8.8 轨迹点饱和（多关节）

对 `JointTrajectoryPoint` 逐关节：

1. 位置 clamp 到 $[x_{\min},x_{\max}]$  
2. 若缺速度：$v=(x_{\mathrm{des}}-x)/\Delta t$，再限幅并反推位置/加速度  
3. 加速度：$a=(v_{\mathrm{des}}-v)/\Delta t$；区分加速/减速上限；再积分  

$$
v \leftarrow v + a\Delta t,\quad
x \leftarrow x + v\Delta t + \tfrac12 a (\Delta t)^2
$$

4. **制动距离**（接近限位时）：

$$
d_{\mathrm{stop}} = \frac{v^2}{2 a_{\mathrm{stop}}},\quad
t_{\mathrm{stop}} = \frac{|v|}{a_{\mathrm{stop}}}
$$

若剩余行程不足，**所有关节**进入制动：$a \approx -v/\Delta t$ 并受加减速界约束。

---

## 5.9 参数加载

### ROS 参数（`joint_limits_rosparam.hpp`）

命名空间：`joint_limits.<joint_name>.*`

硬限位：`has_position_limits`、`min_position`、`max_position`、`has_velocity_limits`、`max_velocity`、`has_acceleration_limits`、`max_acceleration`、`has_deceleration_limits`、`max_deceleration`、`has_jerk_limits`、`max_jerk`、`has_effort_limits`、`max_effort`、`angle_wraparound`。

软限位：`has_soft_limits`、`k_position`、`k_velocity`、`soft_lower_limit`、`soft_upper_limit`。

API：`declare_parameters`、`get_joint_limits`、`check_for_limits_update`。

### URDF（`joint_limits_urdf.hpp`）

| 函数 | 作用 |
|------|------|
| `getJointLimits(urdf_joint, limits)` | revolute/prismatic → 位置；continuous → wraparound；速度/力矩来自 `<limit>` |
| `getSoftJointLimits(urdf_joint, soft)` | `<safety_controller>` |

**注意：** 这些 URDF 助手尚未完全接入 `JointLimiterInterface::init` 的 topic 路径（TODO）；硬件侧常通过 ResourceManager `import_joint_limiters` 与接口级 `enable_limits` 启用（见 `hardware_interface/doc/joint_limiting.rst`）。

---

## 5.10 与 ResourceManager 的关系

- `CommandInterface::set_on_set_command_limiter` + `set_limited_value`：在 **每次 set** 时限幅。  
- `ResourceManager::enforce_command_limits(period)`：在控制器 update 之后、write 之前统一强制。  

**适用：** 安全关键机器人应启用硬件路径限幅，不信任单一控制器自律。

---

## 5.11 示例：概念验证（纯算法，可单独编译）

```cpp
#include <algorithm>
#include <cmath>
#include <iostream>

// 软速度壁：靠近软上界时压缩正向速度
double soft_max_vel(double x_prev, double soft_max, double kp, double vmax)
{
  return std::clamp(-kp * (x_prev - soft_max), -vmax, vmax);
}

int main()
{
  const double soft_max = 1.0, kp = 2.0, vmax = 1.5;
  for (double x : {0.0, 0.5, 0.9, 1.0, 1.1}) {
    std::cout << "x=" << x << " v_soft_max=" << soft_max_vel(x, soft_max, kp, vmax)
              << "\n";
  }
}
```

$$
v_{\mathrm{soft,max}}(x)= \mathrm{clamp}(-k_p(x-x_{\mathrm{soft,max}}), -v_{\max}, v_{\max})
$$

在 $x\to x_{\mathrm{soft,max}}$ 时 $v_{\mathrm{soft,max}}\to 0$。

---

## 5.12 对比：三种限幅器

| 限幅器 | 输入类型 | 软壁 | 多关节耦合制动 | 典型场景 |
|--------|----------|------|----------------|----------|
| Interfaces Saturation | JointControlInterfacesData | 否 | 否 | RM 单关节命令 |
| Soft Limiter | 同上 | 是 | 否 | 仿 URDF safety |
| Trajectory Saturation | JointTrajectoryPoint | 否 | 是（止距） | 轨迹跟踪前整形 |

---

## 5.13 相关链接

- ROS 1 soft limits 思想：`joint_limits_interface`（ros_control）  
- URDF safety_controller：<http://wiki.ros.org/pr2_controller_manager/safety_limits>  
- 本仓：`hardware_interface/doc/joint_limiting.rst`  
- 控制理论中的「势场/阻尼壁」与软限位类似：Khatib *Real-Time Obstacle Avoidance...*（势场法，概念类比）

下一章：**transmission_interface** 如何在执行器与关节坐标间做功率守恒的线性映射。
