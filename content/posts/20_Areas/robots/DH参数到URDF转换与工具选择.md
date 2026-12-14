---
title: "DH 参数到 URDF：转换思路与工具选择"
date: 2026-09-29T00:00:00+08:00
draft: true
authors: [Steven]
description: "说明 DH 参数如何映射到 URDF 的 link、joint、origin 与 axis，并比较可用于建模和校验的工具。"
summary: "DH 表不能不加处理地逐行转换为 URDF；关键是先统一坐标系约定，再将每节变换拆成固定变换与关节运动。"
tags: [Robot, URDF, DH, ROS2]
categories: [ROS2]
series: [robots系列]
featuredImage: ""
featuredImagePreview: ""
---

## 1. 先说结论

DH 参数描述串联机构相邻坐标系之间的运动学变换；URDF 则用 `link` 和 `joint` 构成树，每个 joint 有固定的 `origin` 和运动 `axis`。URDF 没有标准字段可以直接保存一行 DH 参数，因此通常需要按选定的 DH 约定建立坐标系，再把变换拆分到 URDF 关节与固定关节中。

对简单串联机械臂，逐节手工或脚本生成 URDF 都可行；如果目的是计算 FK/IK，而不是生成可视化、仿真或 ROS 使用的模型，通常直接在支持 DH 的运动学库中建模更省事。

## 2. 参数与 URDF 元素的对应

一行 DH 参数通常包含 $a_i, \alpha_i, d_i, \theta_i$。其中转动关节的 $\theta_i$ 是变量、$d_i$ 固定；移动关节的 $d_i$ 是变量、$\theta_i$ 固定。`a_i`、`\alpha_i` 是连杆几何参数。这个说法必须同时注明使用的是**标准 DH**还是**改进 DH（MDH）**，两者变换次序和坐标系定义不同。

URDF 中常见的对应关系是：

- 每个刚性构件用一个 `link` 表示；
- 相邻构件之间用 `revolute`、`continuous`、`prismatic` 或 `fixed` joint 连接；
- joint 的 `<origin xyz="..." rpy="..."/>` 表示父 link 坐标系到 joint 坐标系的固定变换；
- `<axis xyz="..."/>` 表示关节运动轴，坐标以 joint 坐标系表示；
- `lower`、`upper`、`velocity`、`effort` 等限位需要从机械臂规格单另行填写，DH 表通常不包含这些信息。

URDF 的 link 还可以包含视觉、碰撞、质量和惯量信息，这些都不能仅从 DH 参数推出。

## 3. 转换的可靠做法

建议按以下步骤处理：

1. **确认 DH 约定**：记录标准 DH 或 MDH、索引方式、角度单位，以及每个关节的零位偏置。
2. **明确每个关节轴**：确定真实机械关节轴在所选 joint frame 中的方向。若将 DH 的 $z$ 轴作为关节轴，URDF 中常写为 `axis="0 0 1"`，但前提是 joint frame 确实按此方式定义。
3. **建立 link/joint 坐标系**：选取每个刚性构件的 link frame 和关节 frame，保证 URDF 从父 link 到子 link 的变换与目标 DH 连乘等价。
4. **拆分固定与变量变换**：URDF 的 joint 结构是固定 `origin` 后接绕/沿 `axis` 的关节运动。若选定 DH 公式的变换顺序不能直接写成这种形式，可调整 link frame，或插入 `fixed` joint/中间 link 来表达剩余固定变换。
5. **补全非 DH 信息**：填写 joint 名称、类型、限位、惯量、碰撞/视觉几何、根 link 和末端工具坐标系。
6. **数值对照**：对若干关节角（至少零位、单关节变化和随机姿态），比较 DH 链与 URDF 解析器计算出的末端位姿；同时检查每个关节轴、零位和正方向。

重点是验证完整齐次变换，而不是只把 $a,d,\alpha,\theta$ 的数值填进相似名称的字段。标准 DH 常见写法为

$$
{}^{i-1}T_i = R_z(\theta_i) T_z(d_i) T_x(a_i) R_x(\alpha_i),
$$

而 URDF joint 的运动由其 `origin` 与 joint motion 按 URDF 语义组合。不能默认这两者逐项、同顺序对应；坐标系选取不同会带来固定偏置或额外固定变换。

## 4. 可用工具

### Robotics Toolbox for Python

适合用 DH 参数建立串联机械臂并计算运动学，也支持从 URDF 加载模型。可用它分别建立 DH 模型和 URDF 模型，再对多个姿态比较末端位姿。它是运动学/动力学工具箱，不应误认为所有 DH 表都能一键导出成正确、包含完整物理信息的 URDF。

文档：[Robotics Toolbox for Python](https://petercorke.github.io/robotics-toolbox-python/intro.html)

### Peter Corke Robotics Toolbox for MATLAB

适合 MATLAB 用户以 `SerialLink`/DH 模型进行运动学分析。可作为 DH 参考实现；若需要 ROS 可用的 URDF，通常仍要自行组织连杆、关节、坐标系和几何/惯量数据，并做数值验证。

文档：[Robotics Toolbox for MATLAB](https://petercorke.com/toolboxes/robotics-toolbox/)

### ROS `urdfdom`、`check_urdf` 与 `robot_state_publisher`

这些工具面向 URDF 的解析、结构检查和 TF 发布，不负责把 DH 表转换为 URDF。生成 URDF 后可以用解析器检查语法与树结构，并在 RViz/TF 中查看 link 和 joint 的关系。ROS 2 项目也常用 Xacro 参数化重复结构，但 Xacro 本身是宏处理器，不是 DH 转换算法。

参考：[urdfdom](https://github.com/ros/urdfdom)、[ROS URDF 教程索引](https://index.ros.org/r/urdf_tutorial/)

### Pinocchio

适合加载 URDF 并做刚体运动学与动力学计算。它可以作为 URDF 侧的数值验证器，但不是 DH-to-URDF 生成器。

文档：[Pinocchio model creation](https://olivier-stasse.github.io/pinocchio/doxygen/HEAD/Chapters_CreatingModels.html)

## 5. 怎么选

- **只算 FK/IK、Jacobian**：优先 Robotics Toolbox（Python/MATLAB）直接用 DH 模型。
- **需要 ROS、RViz、Gazebo 或 ros2_control**：生成完整 URDF/Xacro；DH 可用于推导运动学骨架，几何、惯量和限位需要另外提供。
- **已有 URDF，想核对运动学**：用 Robotics Toolbox 或 Pinocchio 读 URDF，与独立的 DH FK 在多个姿态下比较。
- **希望自动生成**：可以自行编写小型生成脚本，但先固定 DH 约定和坐标系映射，再将生成结果送入 URDF 解析和数值对照流程。不要把只有 DH 数值的文件当作完整机器人描述。

## 6. 常见错误

- 混用标准 DH 与 MDH；
- 忘记关节零位偏置、编码器方向或角度单位；
- 假设所有 URDF joint axis 都是父坐标系的 `z` 轴；实际 axis 是在 joint frame 表达；
- 把零位几何姿态正确当成所有姿态都正确；
- 用 DH 参数臆造 STL/碰撞体、质量和惯量；
- 忽略 URDF 是树结构，闭环机构不能直接按普通 URDF 树完整表达。

## 参考资料

- [Robotics Toolbox for Python 文档](https://petercorke.github.io/robotics-toolbox-python/intro.html)
- [Robotics Toolbox for MATLAB](https://petercorke.com/toolboxes/robotics-toolbox/)
- [urdfdom](https://github.com/ros/urdfdom)
- [ROS URDF 教程索引](https://index.ros.org/r/urdf_tutorial/)
- [Pinocchio 创建模型文档](https://olivier-stasse.github.io/pinocchio/doxygen/HEAD/Chapters_CreatingModels.html)

## 相关笔记

- [[ros2_control使用教程]]
- [[franka_ros2 Humble Gazebo 与控制器验证指南]]
- [[机器人动力学参数辨识流程]]
- [[机械臂控制方法]]
