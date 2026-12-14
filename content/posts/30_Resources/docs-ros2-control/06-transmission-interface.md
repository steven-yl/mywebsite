---
title: "6. transmission_interface 技术详解"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 的 transmission_interface 技术详解。"
summary: "ros2_control 的 transmission_interface 技术详解。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 6
series_weight: 6
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 6. transmission_interface 技术详解

## 6.1 章节目标与边界

**是什么：** 在 **执行器空间（actuator）** 与 **关节空间（joint）** 之间变换位置、速度、力矩等接口的插件库。

**为什么需要：** 电机经减速器、差动轮系、连杆机构后，编码器读数 ≠ 关节角；控制器通常在关节空间思考，驱动器在执行器空间工作。

**解决什么问题：** 保持（理想）功率守恒的前提下，提供可配置、可插件化的双向映射。

**源码根目录：** `transmission_interface/`

---

## 6.2 模块结构

```
transmission_interface/
├── include/transmission_interface/
│   ├── transmission.hpp
│   ├── simple_transmission.hpp
│   ├── differential_transmission.hpp
│   ├── four_bar_linkage_transmission.hpp
│   ├── transmission_loader.hpp
│   ├── *_transmission_loader.hpp
│   ├── handle.hpp
│   └── accessor.hpp
├── src/*_loader.cpp
├── images/*.svg
└── ros2_control_plugins.xml
```

---

## 6.3 关键概念

### 传动比 $n$

**是什么：** 关节→执行器的减速比（本库 `SimpleTransmission` 构造参数名为 `joint_to_actuator_reduction`）。  
**为什么需要：** 同一物理量在两边数值不同。  
**约定：**

- $|n|>1$：减速 / 力矩放大；  
- $0<|n|<1$：加速 / 力矩缩小；  
- $n<0$：方向反向（如奇数级齿轮）。  
- **禁止 $n=0$**。

### 功率守恒（理想、无摩擦）

对简单减速器：

$$
\tau_j\,\dot{x}_j = \tau_a\,\dot{x}_a
$$

结合 $\dot{x}_a = n\,\dot{x}_j$ 得 $\tau_j = n\,\tau_a$，与实现一致。

### Handle

`JointHandle` / `ActuatorHandle`：绑定某 prefix + interface 名到 `double*`（或等价存储），提供 `get_value` / `set_value`。

---

## 6.4 Transmission 基类 — 完整方法

| 方法 | 作用 |
|------|------|
| `configure(joint_handles, actuator_handles)` | 纯虚：绑定句柄 |
| `actuator_to_joint()` | 纯虚：执行器→关节 |
| `joint_to_actuator()` | 纯虚：关节→执行器 |
| `num_actuators()` / `num_joints()` | 纯虚 |
| `get_supported_joint_interfaces()` | 默认 position/velocity/effort |
| `get_supported_actuator_interfaces()` | 同上 |
| `get_actuator_position_offset()` / `get_joint_position_offset()` | 默认 0 |

---

## 6.5 SimpleTransmission（1↔1）

### 方法一览

| 方法 | 作用 |
|------|------|
| `SimpleTransmission(n, joint_offset=0)` | 校验 $n\neq 0$ |
| `configure` | 按接口名抽取 joint/actuator 的 pos/vel/effort/torque/force/absolute_position |
| `actuator_to_joint` / `joint_to_actuator` | 对已绑定且有效的句柄做变换 |
| `num_actuators/joints` | 1 |
| `get_actuator_reduction` / `get_joint_offset` | 参数访问 |
| `get_supported_*_interfaces` | 含 torque、force、absolute_position |

### 公式

| | Actuator → Joint | Joint → Actuator |
|--|------------------|------------------|
| Effort/Torque/Force | $\tau_j = n\,\tau_a$ | $\tau_a = \tau_j / n$ |
| Velocity | $\dot x_j = \dot x_a / n$ | $\dot x_a = n\,\dot x_j$ |
| Position / abs | $x_j = x_a/n + x_{\mathrm{off}}$ | $x_a = n(x_j - x_{\mathrm{off}})$ |

**推导（位置）：** 定义执行器转角 $x_a$ 与关节角 $x_j$ 满足 $x_a = n(x_j-x_{\mathrm{off}})$（减速器把关节微动放大到电机侧），求逆即得 $x_j=x_a/n+x_{\mathrm{off}}$。速度为时间导数；力矩由功率守恒得到。

### 示意图（逻辑）

```
  电机轴 x_a  --[减速比 n]--  关节轴 x_j
                 力矩放大
```

---

## 6.6 DifferentialTransmission（2↔2）

差动机构：两执行器共同决定两关节（常见：俯仰+滚转差动）。

### 方法

`configure`、`actuator_to_joint`、`joint_to_actuator`、`num_*=2`、`get_actuator_reduction`、`get_joint_reduction`、`get_joint_offset`、`get_handles_info`，以及支持 torque/force/absolute_position。

### Actuator → Joint

$$
\begin{aligned}
x_{j1} &= \frac{x_{a1}/n_{a1} + x_{a2}/n_{a2}}{2\,n_{j1}} + x_{\mathrm{off}1} \\
x_{j2} &= \frac{x_{a1}/n_{a1} - x_{a2}/n_{a2}}{2\,n_{j2}} + x_{\mathrm{off}2}
\end{aligned}
$$

速度：同构、无 offset。力矩（实现与头文件注释）：

$$
\begin{aligned}
\tau_{j1} &= n_{j1}(n_{a1}\tau_{a1} + n_{a2}\tau_{a2}) \\
\tau_{j2} &= n_{j2}(n_{a1}\tau_{a1} - n_{a2}\tau_{a2})
\end{aligned}
$$

### Joint → Actuator

$$
\begin{aligned}
x_{a1} &= n_{a1}\big[n_{j1}(x_{j1}-x_{\mathrm{off}1}) + n_{j2}(x_{j2}-x_{\mathrm{off}2})\big] \\
x_{a2} &= n_{a2}\big[n_{j1}(x_{j1}-x_{\mathrm{off}1}) - n_{j2}(x_{j2}-x_{\mathrm{off}2})\big]
\end{aligned}
$$

$$
\begin{aligned}
\tau_{a1} &= \frac{\tau_{j1}/n_{j1} + \tau_{j2}/n_{j2}}{2\,n_{a1}} \\
\tau_{a2} &= \frac{\tau_{j1}/n_{j1} - \tau_{j2}/n_{j2}}{2\,n_{a2}}
\end{aligned}
$$

**结构说明：** 和差分/求和分解类似——共模运动进关节 1，差模进关节 2（具体轴方向由 $n$ 符号对齐机械设计）。头文件注明：当前假设一种常见机械布局；其它布局需增强请求。

---

## 6.7 FourBarLinkageTransmission（2↔2）

四连杆式耦合：关节 1 仅依赖执行器 1；关节 2 依赖两者。接口支持 **position、velocity、effort**（无 absolute_position 扩展）。

### Actuator → Joint

$$
\begin{aligned}
x_{j1} &= \frac{x_{a1}}{n_{j1}n_{a1}} + x_{\mathrm{off}1} \\
x_{j2} &= \frac{x_{a2}/n_{a2} - x_{a1}/(n_{j1}n_{a1})}{n_{j2}} + x_{\mathrm{off}2} \\
\tau_{j1} &= n_{j1}n_{a1}\tau_{a1} + n_{a2}\tau_{a2} \\
\tau_{j2} &= n_{j2}n_{a2}\tau_{a2}
\end{aligned}
$$

### Joint → Actuator

$$
\begin{aligned}
x_{a1} &= n_{j1}n_{a1}(x_{j1}-x_{\mathrm{off}1}) \\
x_{a2} &= n_{a2}\big[(x_{j1}-x_{\mathrm{off}1}) + n_{j2}(x_{j2}-x_{\mathrm{off}2})\big] \\
\tau_{a1} &= \frac{\tau_{j1} - \tau_{j2}/n_{j2}}{n_{j1}n_{a1}},\quad
\tau_{a2} = \frac{\tau_{j2}}{n_{j2}n_{a2}}
\end{aligned}
$$

速度映射与位置同构（无 offset）。

---

## 6.8 Loader 与插件

基类：`TransmissionLoader::load(TransmissionInfo) → shared_ptr<Transmission>`。

| 插件字符串 | Loader | URDF 读取 |
|------------|--------|-----------|
| `transmission_interface/SimpleTransmission` | SimpleTransmissionLoader | joint[0] reduction + offset |
| `transmission_interface/DifferentialTransmission` | DifferentialTransmissionLoader | 两执行器/两关节 reduction+offset |
| `transmission_interface/FourBarLinkageTransmission` | FourBarLinkageTransmissionLoader | 同差动侧配置形状 |

`TransmissionInfo` 来自 `hardware_interface` 的 URDF 解析（`<transmission>` 相关）。

---

## 6.9 三种传动对比

| 类型 | 自由度映射 | 耦合 | 适用 |
|------|------------|------|------|
| Simple | 1 电机 ↔ 1 关节 | 无 | 谐波减速、同步带 |
| Differential | 2↔2 | 共模/差模全耦合 | 差动腕、差动驱动关节 |
| FourBarLinkage | 2↔2 | 关节2依赖关节1侧 | 特定四连杆手臂 |

**优点：** 与 ros_control 同源、公式清晰、可单测。  
**局限：** 理想线性模型，不含间隙、摩擦、非线性连杆精确 IK；复杂并联机构需自定义 Transmission。

---

## 6.10 可运行数值示例

```python
#!/usr/bin/env python3
"""SimpleTransmission 数值核对（纯 Python，无 ROS 依赖）"""

def simple_a2j(x_a, n, x_off):
    return x_a / n + x_off

def simple_j2a(x_j, n, x_off):
    return n * (x_j - x_off)

n, x_off = 100.0, 0.1
x_j = 0.5
x_a = simple_j2a(x_j, n, x_off)
assert abs(simple_a2j(x_a, n, x_off) - x_j) < 1e-12

# 功率守恒：tau_j * dx_j = tau_a * dx_a, dx_a = n dx_j → tau_j = n tau_a
tau_a = 0.02
tau_j = n * tau_a
print(f"x_a={x_a}, tau_j={tau_j}")
```

---

## 6.11 使用方式

典型调用顺序（在硬件组件内部或专用层）：

1. 从 URDF/`TransmissionInfo` 经 Loader 创建 `Transmission`；  
2. `configure(joint_handles, actuator_handles)`；  
3. 每周期 read 后：`actuator_to_joint()`（编码器→关节状态）；  
4. 控制器写关节命令后：`joint_to_actuator()`（关节命令→电机命令）再 write。

---

## 6.12 相关链接与文献

- 源码头文件公式表：`simple_transmission.hpp` 等  
- ROS 1：`transmission_interface`（ros_control）  
- 机构学：差动齿轮 / 四连杆 — Ghosal *Robotics: Fundamental Concepts...*；或标准机构学教材中 differential / four-bar 章节  
- 图像：`transmission_interface/images/*.svg`  
- 官方 API：<https://control.ros.org/> → transmission_interface

下一章：日常运维用的 **CLI 与 rqt**。
