---
title: "franka_ros2 Humble Gazebo 与控制器验证指南"
date: 2026-09-19T00:00:00+08:00
draft: false
authors: [Steven]
description: "介绍如何在 franka_ros2 Humble Docker 环境中验证 MoveIt 假硬件、Gazebo 仿真、示例控制器及在线切换。"
summary: "从环境检查、假硬件与 Gazebo 启动，到控制器切换、仓库测试和常见问题排查的完整验收流程。"
tags: [ROS2, franka_ros2, Gazebo, ros2_control, MoveIt2]
categories: [robots]
series: [robots系列]
weight: 0
series_weight: 0
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

## 文档概述

本文适用于 `franka_ros2` 的 `humble` 分支及名为 `franka_ros2` 的 Docker 容器，用于分别验证：

1. ROS 2/MoveIt 假硬件环境。
2. Gazebo 仿真是否启动。
3. 不同控制器能否加载、激活和产生运动。
4. 控制器能否在线切换。

> 本文命令会启动或停止本地仿真进程，并可能编译 ROS 2 工作区。执行前请确认当前目录、容器名称和分支符合实际环境。涉及已有源码目录时，先备份再替换。

## 可选：准备依赖源码

仅在依赖源码缺失或版本不符合要求时执行本节。先进入工作区并检查现有目录：

```bash
cd /home/robot/workspace/mycode/franka_ros2

pwd
git status --short
find . -maxdepth 1 -type d \
  $ -name franka_description -o -name libfranka -o -name olvx_descriptions_module $ \
  -print
```

如果 `franka_description` 已存在且确实需要替换，先将其改名备份；时间戳可以避免覆盖已有备份：

```bash
mv franka_description "franka_description.backup.$(date +%Y%m%d-%H%M%S)"
```

下面以镜像前缀为例克隆指定版本。镜像服务可能变化；如果镜像不可用，请改用能够访问的可信地址或 GitHub 原地址。

```bash
export MIRROR=https://ghfast.top/

git clone --branch 2.8.1 --depth 1 \
  "${MIRROR}https://github.com/frankarobotics/franka_description.git"

git clone --branch 0.20.4 --recurse-submodules --depth 1 \
  "${MIRROR}https://github.com/frankarobotics/libfranka.git"

git clone --branch main --depth 1 \
  "${MIRROR}https://github.com/olive-robotics/olvx_descriptions_module.git"
```

## 一、确认 Docker 环境

在宿主机执行：

```bash
cd /home/robot/workspace/mycode/franka_ros2

docker ps --filter name=franka_ros2
```

如果容器没有运行：

```bash
CONTAINER_NAME=franka_ros2 \
USER_UID="$(id -u)" \
USER_GID="$(id -g)" \
docker compose --env-file /dev/null up -d
```

进入容器：

```bash
docker exec -it franka_ros2 bash
```

每个新终端都要加载环境：

```bash
source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash
```

确认包可发现：

```bash
ros2 pkg prefix franka_ros2
ros2 pkg prefix franka_gazebo_bringup
ros2 pkg prefix franka_example_controllers
```

预期路径都位于：

```text
/ros2_ws/install/...
```

## 二、先验证假硬件环境

这个步骤不启动 Gazebo，只验证 ROS 2、MoveIt、ros2_control 和编译结果。

```bash
ros2 launch franka_fr3_moveit_config moveit.launch.py \
  robot_ip:=dont-care \
  use_fake_hardware:=true \
  use_rviz:=false
```

出现以下类型日志表示启动成功：

```text
Successful initialization of hardware
Configured and activated joint_state_broadcaster
Configured and activated fr3_arm_controller
You can start planning now!
```

另开一个容器终端检查：

```bash
source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash

ros2 control list_controllers
ros2 topic hz /joint_states
```

结束时在启动终端按：

```text
Ctrl+C
```

注意：假硬件不是动力学仿真，验证不同示例控制器应使用下面的 Gazebo 流程。

## 三、启动 Gazebo 关节阻抗控制器

Docker 中建议先使用无界面模式，排除 X11/RViz 干扰：

```bash
ros2 launch franka_gazebo_bringup \
  gazebo_franka_arm_example_controller.launch.py \
  robot_type:=fr3 \
  controller:=joint_impedance_example_controller \
  rviz:=false \
  gz_args:="empty.sdf -r -s --headless-rendering"
```

这个控制器会自己生成周期运动，不需要手动发布目标值。其行为实现在 `franka_example_controllers/src/fr3/joint_impedance_example_controller.cpp` 中。

如果需要显示 Gazebo 和 RViz：

```bash
ros2 launch franka_gazebo_bringup \
  gazebo_franka_arm_example_controller.launch.py \
  robot_type:=fr3 \
  controller:=joint_impedance_example_controller \
  load_gripper:=true \
  rviz:=true \
  gz_args:="empty.sdf -r"
```

如果 GUI 无法打开，先退回无界面模式；这不影响控制器功能验证。

## 四、检查仿真状态

另开一个宿主机终端：

```bash
docker exec -it franka_ros2 bash

source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash
```

### 1. 检查节点

```bash
ros2 node list
```

预期至少包含：

```text
/controller_manager
/robot_state_publisher
```

### 2. 检查控制器

```bash
ros2 control list_controllers --verbose
```

关节阻抗模式应看到：

```text
joint_state_broadcaster                active
joint_impedance_example_controller     active
```

### 3. 检查硬件接口

```bash
ros2 control list_hardware_interfaces
```

确认所需 command interface 已被当前控制器占用。

### 4. 检查仿真时钟

```bash
ros2 topic hz /clock
```

如果 `/clock` 没有数据，说明 Gazebo 没有正常运行或仿真处于暂停状态。

### 5. 检查关节状态

```bash
ros2 topic hz /joint_states
ros2 topic echo /joint_states
```

关节阻抗示例启动后，`position` 数值应随时间变化。

按 `Ctrl+C` 结束持续输出。

## 五、验证关节速度控制器

最可靠的方式是先结束当前 Gazebo：

```text
在启动 Gazebo 的终端按 Ctrl+C
```

确认旧节点已退出：

```bash
ros2 node list
```

然后重新启动：

```bash
ros2 launch franka_gazebo_bringup \
  gazebo_franka_arm_example_controller.launch.py \
  robot_type:=fr3 \
  controller:=joint_velocity_example_controller \
  rviz:=false \
  gz_args:="empty.sdf -r -s --headless-rendering"
```

检查状态：

```bash
ros2 control list_controllers --verbose
```

预期：

```text
joint_state_broadcaster               active
joint_velocity_example_controller     active
```

观察速度和位置：

```bash
ros2 topic echo /joint_states
```

`velocity` 应出现周期性非零值，`position` 也应随之变化。控制器行为见 `franka_example_controllers/src/fr3/joint_velocity_example_controller.cpp`。

## 六、在线切换控制器

先使用关节阻抗控制器启动 Gazebo，然后在第二个终端操作。

### 1. 查看当前状态

```bash
ros2 control list_controllers
```

### 2. 加载速度控制器但暂不激活

```bash
ros2 control load_controller \
  joint_velocity_example_controller \
  --set-state inactive
```

确认：

```bash
ros2 control list_controllers
```

预期：

```text
joint_impedance_example_controller    active
joint_velocity_example_controller     inactive
```

### 3. 原子切换

```bash
ros2 control switch_controllers \
  --deactivate joint_impedance_example_controller \
  --activate joint_velocity_example_controller \
  --strict \
  --switch-timeout 10
```

验证：

```bash
ros2 control list_controllers --verbose
```

### 4. 切回阻抗控制器

```bash
ros2 control switch_controllers \
  --deactivate joint_velocity_example_controller \
  --activate joint_impedance_example_controller \
  --strict \
  --switch-timeout 10
```

不要同时激活两个占用相同关节 command interface 的控制器。

如果切换失败，检查接口冲突：

```bash
ros2 control list_controllers \
  --claimed-interfaces \
  --required-command-interfaces
```

## 七、哪些控制器优先验证

当前仓库的 Gazebo 自动测试明确覆盖：

```text
joint_impedance_example_controller
joint_velocity_example_controller
```

因此建议先用这两个控制器作为环境验收基线。

配置文件还包含：

```text
joint_position_example_controller
gravity_compensation_example_controller
cartesian_impedance_example_controller
model_example_controller
```

但是当前自动测试源码明确排除了 `joint_position_example_controller` 和 `gravity_compensation_example_controller`，因为测试认为 Gazebo 接口尚不能稳定满足其全部要求。文档与测试代码存在一定不一致，因此不要仅因为控制器出现在 YAML 中就认定它可以稳定仿真。

相关文件：

- Gazebo 控制器配置：`franka_gazebo/franka_gazebo_bringup/config/franka_gazebo_controllers.yaml`
- Gazebo 自动测试矩阵：`franka_gazebo/franka_gazebo_bringup/test/test_gazebo_launch.py`
- Gazebo 启动文件：`franka_gazebo/franka_gazebo_bringup/launch/gazebo_franka_arm_example_controller.launch.py`

其他控制器可以用同样方式尝试：

```bash
ros2 launch franka_gazebo_bringup \
  gazebo_franka_arm_example_controller.launch.py \
  robot_type:=fr3 \
  controller:=cartesian_impedance_example_controller \
  rviz:=false \
  gz_args:="empty.sdf -r -s --headless-rendering"
```

验收时必须确认：

```bash
ros2 control list_controllers --verbose
ros2 topic hz /joint_states
```

并检查启动日志中是否出现：

```text
missing state interface
missing command interface
failed to activate controller
```

## 八、运行仓库自带的 Gazebo 测试

先停止手工启动的 Gazebo，避免控制器和仿真进程冲突。

在容器内执行：

```bash
cd /ros2_ws

source /opt/ros/humble/setup.bash
source install/setup.bash

colcon test \
  --packages-select franka_gazebo_bringup \
  --event-handlers console_direct+
```

查看结果：

```bash
colcon test-result --verbose
```

这比“Gazebo 窗口能打开”更严格，因为测试会检查启动过程中是否出现非预期 `ERROR`。

## 九、常见问题

### 找不到包

```text
Package 'franka_gazebo_bringup' not found
```

重新加载环境：

```bash
source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash
```

### 找不到控制器类型

```bash
ros2 control list_controller_types | grep -i franka
```

如果没有输出，重新编译并加载：

```bash
cd /ros2_ws

colcon build \
  --symlink-install \
  --packages-select \
  franka_example_controllers \
  franka_gazebo_hardware \
  franka_gazebo_bringup

source install/setup.bash
```

### 控制器是 inactive

```bash
ros2 control set_controller_state \
  joint_impedance_example_controller active
```

如果失败，使用下面的命令查看缺少或冲突的接口：

```bash
ros2 control list_controllers --verbose
ros2 control list_hardware_interfaces
```

### 控制器 active 但机械臂不动

依次检查：

```bash
ros2 topic hz /clock
ros2 topic hz /joint_states
ros2 control list_controllers --verbose
```

判断顺序：

- `/clock` 无数据：Gazebo 未运行或暂停。
- `/clock` 有数据、`/joint_states` 无数据：状态广播器异常。
- 两者都有但位置不变：检查控制器接口和控制器日志。
- 控制器不是 `active`：优先解决加载/接口冲突。

### 上一次仿真没有退出干净

先在启动终端按 `Ctrl+C`，然后检查：

```bash
ros2 node list
```

不要同时启动多个相同命名空间的 `controller_manager`。

## 相关笔记

- [[ros2_control使用教程]]
- [[DH参数到URDF转换与工具选择]]
