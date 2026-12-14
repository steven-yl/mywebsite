---
title: "ros2_control 使用教程"
subtitle: "从官方 RRBot 示例到自定义机器人硬件接入"
date: 2026-09-19T00:00:00+08:00
# lastmod: 2026-09-19T00:00:00+08:00
draft: false
authors: [Steven]
description: "介绍 ros2_control 的架构、安装、RRBot 示例、URDF 与控制器配置、自定义硬件接口、真机安全检查和常见故障排查。"
tags: [ROS2, ros2_control, Robot, Tutorial]
categories: [ROS2]
series: [ROS2教程]
weight: 0
series_weight: 0
hiddenFromHomePage: false
hiddenFromSearch: false
---

## 文档概述

`ros2_control` 是 ROS 2 的机器人控制框架。它把上层控制器与底层硬件驱动隔离开，使同一套控制器可以连接模拟硬件、Gazebo 或真实机器人。

本文采用两阶段学习路线：

1. 先运行官方 RRBot 示例，验证完整控制链路；
2. 再把同一结构迁移到自己的机器人。

本文主要适用于 ROS 2 Humble 和 Jazzy。使用其他发行版时，应选择同名分支和对应版本的官方文档，不能直接混用 `master`。

---

## 1. 核心架构

典型控制链路如下：

```text
控制指令
   ↓
Controller
   ↓ command interface
Controller Manager
   ↓
Resource Manager
   ↓
Hardware Interface::write()
   ↓
电机或仿真机器人
   ↓
Hardware Interface::read()
   ↓ state interface
Controller / joint_state_broadcaster
```

### 1.1 Controller Manager

`controller_manager` 是框架入口，负责：

- 加载、配置、激活和停用控制器；
- 加载并管理硬件组件；
- 分配 state interface 和 command interface；
- 执行实时控制循环。

典型循环为：

```text
read() → controller.update() → write()
```

### 1.2 Resource Manager

Resource Manager 通过 `pluginlib` 动态加载硬件插件，并管理硬件组件及其接口。

### 1.3 Hardware Interface

硬件组件分为三类：

- `System`：多关节机械臂、移动底盘等复杂硬件；
- `Actuator`：电机、阀门等单执行器；
- `Sensor`：力传感器、IMU 等只读设备。

### 1.4 Controller

常用控制器包括：

- `joint_state_broadcaster`：发布 `/joint_states`；
- `joint_trajectory_controller`：执行关节轨迹；
- `forward_command_controller`：直接转发位置、速度或力矩命令；
- `diff_drive_controller`：差速移动底盘；
- `force_torque_sensor_broadcaster`：发布力/力矩传感器数据。

---

## 2. 确认 ROS 2 环境

```bash
source /opt/ros/$ROS_DISTRO/setup.bash

echo "$ROS_DISTRO"
ros2 --version
```

如果 `$ROS_DISTRO` 为空，应根据实际版本执行：

```bash
# Humble
source /opt/ros/humble/setup.bash

# 或 Jazzy
source /opt/ros/jazzy/setup.bash
```

必须保证 ROS 2 发行版、`ros2_control` 分支和 `ros2_control_demos` 分支一致。例如：

```text
ROS 2 Humble → humble 分支
ROS 2 Jazzy  → jazzy 分支
ROS 2 Rolling → master 分支
```

---

## 3. 安装 ros2_control

下面命令会安装系统软件包：

```bash
sudo apt update
sudo apt install \
  ros-$ROS_DISTRO-ros2-control \
  ros-$ROS_DISTRO-ros2-controllers
```

验证安装：

```bash
ros2 pkg prefix controller_manager
ros2 pkg prefix hardware_interface
ros2 pkg prefix joint_state_broadcaster
ros2 pkg prefix joint_trajectory_controller
ros2 control --help
```

以上命令都成功后，说明核心框架和常用控制器已经安装。

---

## 4. 编译官方示例

下面命令会创建 `~/ros2_ws`、下载 demo、安装依赖并编译：

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src

git clone \
  --branch "$ROS_DISTRO" \
  https://github.com/ros-controls/ros2_control_demos.git

cd ~/ros2_ws

rosdep update --rosdistro="$ROS_DISTRO"
rosdep install \
  --from-paths src \
  --ignore-src \
  --rosdistro="$ROS_DISTRO" \
  -r -y

source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --symlink-install

source install/setup.bash
```

验证 demo 是否安装成功：

```bash
ros2 pkg prefix ros2_control_demo_example_1
```

---

## 5. 运行 RRBot 示例

### 5.1 启动系统

终端 1：

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
source ~/ros2_ws/install/setup.bash

ros2 launch ros2_control_demo_example_1 rrbot.launch.py
```

该 launch 文件会启动：

- `robot_state_publisher`；
- `ros2_control_node`；
- RRBot 模拟硬件插件；
- `joint_state_broadcaster`；
- `forward_position_controller`；
- RViz。

### 5.2 检查硬件组件和接口

终端 2：

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
source ~/ros2_ws/install/setup.bash

ros2 control list_hardware_components
ros2 control list_hardware_interfaces
```

正常情况下可以看到：

```text
command interfaces
  joint1/position [available] [claimed]
  joint2/position [available] [claimed]

state interfaces
  joint1/position
  joint2/position
```

接口状态含义：

- `available`：硬件已经导出该接口；
- `claimed`：该接口已被某个 active 控制器占用；
- 没有 `available`：通常是硬件插件或 URDF 配置错误；
- 接口存在但控制器不能激活：通常是接口类型不匹配或资源冲突。

### 5.3 检查控制器

```bash
ros2 control list_controllers
```

预期结果：

```text
joint_state_broadcaster[...] active
forward_position_controller[...] active
```

### 5.4 发送位置命令

```bash
ros2 topic pub --once \
  /forward_position_controller/commands \
  std_msgs/msg/Float64MultiArray \
  "{data: [0.5, 0.5]}"
```

检查关节反馈：

```bash
ros2 topic echo /joint_states
```

`/joint_states` 是状态反馈，不是运动命令话题。

---

## 6. 切换轨迹控制器

加载轨迹控制器，并使其处于 `inactive` 状态：

```bash
ros2 control load_controller \
  joint_trajectory_position_controller \
  --set-state inactive
```

切换控制器：

```bash
ros2 control switch_controllers \
  --deactivate forward_position_controller \
  --activate joint_trajectory_position_controller
```

检查结果：

```bash
ros2 control list_controllers
```

预期状态：

```text
joint_state_broadcaster[...] active
forward_position_controller[...] inactive
joint_trajectory_position_controller[...] active
```

运行官方轨迹发布节点：

```bash
ros2 launch ros2_control_demo_example_1 \
  test_joint_trajectory_controller.launch.py
```

两个控制器通常不能同时占用同一个 command interface，因此切换时必须先停用旧控制器。

---

## 7. 接入自己的机器人

一个典型工程至少包含以下部分：

```text
my_robot_description/      # 示例名称，不是当前已有路径
  urdf/
    my_robot.urdf.xacro

my_robot_bringup/          # 示例名称，不是当前已有路径
  config/
    controllers.yaml
  launch/
    control.launch.py

my_robot_hardware/         # 示例名称，不是当前已有路径
  src/
    my_robot_system.cpp
```

建议先使用 Mock Hardware 跑通 URDF、控制器和 launch，再替换为真实硬件插件。

### 7.1 在 URDF/Xacro 中声明硬件接口

```xml
<ros2_control name="MyRobotSystem" type="system">
  <hardware>
    <plugin>mock_components/GenericSystem</plugin>
  </hardware>

  <joint name="joint1">
    <command_interface name="position">
      <param name="min">-1.57</param>
      <param name="max">1.57</param>
    </command_interface>

    <state_interface name="position"/>
    <state_interface name="velocity"/>
  </joint>

  <joint name="joint2">
    <command_interface name="position">
      <param name="min">-1.57</param>
      <param name="max">1.57</param>
    </command_interface>

    <state_interface name="position"/>
    <state_interface name="velocity"/>
  </joint>
</ros2_control>
```

关键约束：

- `<joint name>` 必须与机器人 URDF 中的关节名完全一致；
- 控制器请求 `position`，硬件就必须导出对应 command interface；
- 控制器配置的 state interface 必须由硬件导出；
- 关节限位必须使用真实机械参数，不能照抄示例。

### 7.2 配置控制器

`controllers.yaml` 示例：

```yaml
controller_manager:
  ros__parameters:
    update_rate: 100

    joint_state_broadcaster:
      type: joint_state_broadcaster/JointStateBroadcaster

    arm_controller:
      type: joint_trajectory_controller/JointTrajectoryController

arm_controller:
  ros__parameters:
    joints:
      - joint1
      - joint2

    command_interfaces:
      - position

    state_interfaces:
      - position
      - velocity

    allow_partial_joints_goal: false
```

`update_rate` 是 Controller Manager 控制循环频率。真机需要结合总线周期、驱动器刷新率和控制器执行时间确定，不能盲目设置为 1000 Hz。

### 7.3 Launch 文件的关键结构

Launch 文件需要完成四件事：

1. 使用 Xacro 生成 `robot_description`；
2. 启动 `robot_state_publisher`；
3. 启动 `controller_manager/ros2_control_node`；
4. 使用 `spawner` 加载控制器。

核心节点结构：

```python
control_node = Node(
    package="controller_manager",
    executable="ros2_control_node",
    parameters=[controllers_yaml],
    remappings=[
        ("~/robot_description", "/robot_description"),
    ],
    output="both",
)

robot_state_publisher = Node(
    package="robot_state_publisher",
    executable="robot_state_publisher",
    parameters=[{"robot_description": robot_description}],
    output="both",
)

joint_state_broadcaster_spawner = Node(
    package="controller_manager",
    executable="spawner",
    arguments=["joint_state_broadcaster"],
)

arm_controller_spawner = Node(
    package="controller_manager",
    executable="spawner",
    arguments=["arm_controller"],
)
```

其中 `controllers_yaml` 和 `robot_description` 是示意变量，必须通过自己的 package share 路径和 Xacro 命令生成，不能原样复制后直接运行。

---

## 8. 实现真实 Hardware Interface

机械臂和移动底盘一般继承：

```cpp
hardware_interface::SystemInterface
```

主要生命周期回调包括：

```cpp
on_init()
on_configure()
on_activate()
read()
write()
on_deactivate()
```

推荐职责划分：

- `on_init()`：解析关节、接口和普通配置；
- `on_configure()`：建立连接，但暂不使能执行器；
- `on_activate()`：执行使能前检查，初始化安全命令；
- `read()`：读取关节位置、速度和力矩等状态；
- `write()`：向驱动器写入控制目标；
- `on_deactivate()`：停止输出并安全下使能。

插件还需要：

1. 使用 `pluginlib` 导出实现类；
2. 在插件 XML 中注册类；
3. 在 `CMakeLists.txt` 中安装共享库和插件描述；
4. 在 URDF `<plugin>` 中填写与插件 XML 一致的名称。

---

## 9. 真机首次运行安全检查

在连接真机前确认：

- 急停按钮可用；
- 软件限位与机械限位正确；
- 速度、加速度和力矩限制设置为较低值；
- 机器人位于无碰撞的安全姿态；
- 控制命令方向和单位经过验证；
- 通信超时后硬件会进入安全状态；
- `on_activate()` 不会产生突然跳变的初始命令。

推荐启用顺序：

1. 只启动硬件组件；
2. 启动 `joint_state_broadcaster`；
3. 确认状态、单位和关节方向正确；
4. 把运动控制器加载为 `inactive`；
5. 使用很小的运动范围和速度限制；
6. 手动激活运动控制器；
7. 发送很小的增量命令；
8. 验证急停和通信中断行为。

---

## 10. 常用诊断命令

```bash
# 控制器
ros2 control list_controllers
ros2 control list_controller_types

# 硬件组件与接口
ros2 control list_hardware_components
ros2 control list_hardware_interfaces

# ROS 节点和话题
ros2 node list
ros2 topic list
ros2 topic echo /joint_states

# Controller Manager 参数
ros2 param list /controller_manager
ros2 param dump /controller_manager

# 轨迹控制 action
ros2 interface show control_msgs/action/FollowJointTrajectory
ros2 action list
ros2 action info /arm_controller/follow_joint_trajectory
```

如果 Controller Manager 位于命名空间中：

```bash
ros2 control list_controllers \
  -c /my_robot/controller_manager
```

---

## 11. 常见故障排查

### 11.1 控制器停在 `unconfigured`

```bash
ros2 control list_controllers
ros2 control list_hardware_interfaces
```

常见原因：

- YAML 没有加载；
- 控制器名字与 YAML 顶层名字不一致；
- `joints` 参数缺失；
- 控制器插件类型拼写错误；
- 参数结构不符合当前 ROS 2 发行版。

### 11.2 控制器无法激活

常见原因：

- 所需 command interface 不存在；
- 接口已被另一个 active 控制器占用；
- 控制器关节名与 URDF 不一致；
- 硬件组件没有进入 active 状态；
- `read()` 或 `write()` 返回错误。

### 11.3 有 `/joint_states`，但机器人不动

`/joint_states` 只是状态输出。继续检查：

```bash
ros2 control list_controllers
ros2 control list_hardware_interfaces
ros2 topic info /forward_position_controller/commands
ros2 action list
```

对于真实硬件，还要确认 `write()` 是否真正向驱动器发送了命令。

### 11.4 `ros2 control` 找不到 Controller Manager

```bash
ros2 node list | grep controller_manager
ros2 service list | grep controller_manager
```

如果使用了命名空间，需要通过 `-c` 指定完整节点名。

### 11.5 接口显示 `available`，但没有 `claimed`

说明硬件已导出接口，但没有 active 控制器占用该接口。检查控制器状态以及控制器请求的接口名称。

---

## 12. 推荐学习顺序

1. 跑通 RRBot Example 1；
2. 理解 `available` 和 `claimed`；
3. 练习加载、配置、激活和切换控制器；
4. 把 RRBot 关节替换为自己的关节；
5. 先使用 `mock_components/GenericSystem`；
6. 再实现真实 Hardware Interface；
7. 最后接入 MoveIt 2 或上层规划器。

---

## 参考资料

- [ros2_control 官方文档](https://control.ros.org/)
- [Jazzy Getting Started](https://control.ros.org/jazzy/doc/getting_started/getting_started.html)
- [Humble Getting Started](https://control.ros.org/humble/doc/getting_started/getting_started.html)
- [ros2_control_demos](https://github.com/ros-controls/ros2_control_demos)
- [RRBot Example 1](https://control.ros.org/humble/doc/ros2_control_demos/example_1/doc/userdoc.html)
- [Controller Manager 文档](https://control.ros.org/jazzy/doc/ros2_control/controller_manager/doc/userdoc.html)

## 相关笔记

- [[DH参数到URDF转换与工具选择]]
- [[franka_ros2 Humble Gazebo 与控制器验证指南]]
- 源码向索引见同目录 `README.md`（01–10）
