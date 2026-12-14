---
title: "9. 核心概念深化：实时、链式、异步、时钟与自省"
subtitle: ""
date: 2026-12-08T00:00:00+08:00
draft: false
authors: [Steven]
description: "ros2_control 核心概念深化：实时、链式、异步、时钟与自省。"
summary: "ros2_control 核心概念深化：实时、链式、异步、时钟与自省。"
tags: [ros2-control, robots]
categories: [docs ros2-control]
series: [ros2-control-docs]
weight: 9
series_weight: 9
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

# 9. 核心概念深化：实时、链式、异步、时钟与自省

## 9.1 章节关系

本章把散落在硬件/控制器/CM 中的横切概念集中展开，对应官方 `doc/concepts.rst`、`controller_manager/doc/*`、`hardware_interface/doc/*`、`doc/introspection.rst`、`doc/debugging.rst`。

---

## 9.2 实时性（Realtime）

### 是什么

控制循环在截止时间前完成 read/update/write，抖动可控。Linux 上常用 **PREEMPT_RT** + FIFO 调度（`ros2_control_node` 在可用时提升优先级）。

### 为什么需要

关节伺服在 $1\,\mathrm{ms}$–$10\,\mathrm{ms}$ 量级；超时导致跟踪误差、振动甚至保护停机。

### 实践约束

| 允许（RT 路径） | 禁止（RT 路径） |
|-----------------|-----------------|
| 定长数组、栈分配、无锁或 try-lock | 无界 `malloc`/动态扩容 |
| 写 loaned 接口 | 网络/磁盘/服务调用 |
| 有限重试 | 阻塞 `mutex.lock()` 久等 |

Loaned 接口的 `get_optional`/`set_value` 使用 **try_lock + 有限 tries**，避免优先级反转长时间阻塞。

### 双缓冲列表

非 RT 修改控制器列表副本 → 切换指针；RT 只读当前列表。这是经典 **RCU/双缓冲** 思想在 CM 中的应用。

---

## 9.3 控制器链式 / 级联控制

### 是什么

后置控制器导出 **reference（命令型）** 与可选 **exported state**；前置控制器像声称硬件一样声称这些虚拟接口。形成串级：外环写内环参考。

### 为什么需要

- 先单独调 PID 内环，再挂差速/位姿外环；  
- 运行时灵活激活子集；  
- 复用内环控制器插件。

### 模式规则

- 当 **reference 被其它控制器使用** → following 进入 **chained mode** → 关闭外部订阅参考；  
- 仅有 exported **state** 被使用 **不会** 强制 chained mode；  
- 停用前置可传播使后置退出 chained mode。

### 更新顺序

CM 按拓扑排序：保证同一周期内 **前置先于后置** 执行？——实际上顺序保证 **following 的 reference 在 preceding 写入后被读取**；实现上 RT 列表按链式依赖排序（preceding 与 following 的相对顺序以源码拓扑重建为准：configure 时构建 `ControllerChainSpec`）。官方文档强调激活顺序：先 following 后 preceding。

### 示意

```
position_tracking  ──ref──►  diff_drive  ──ref──►  pid_left / pid_right  ──cmd──► HW
                     ▲
              exported odom state
```

设计稿：<https://github.com/ros-controls/roadmap/blob/master/design_drafts/controller_chaining.md>

### 与经典级联控制

内环速度 PID + 外环位置：

$$
\begin{aligned}
v_{\mathrm{ref}} &= K_{p,\mathrm{pos}}(x_{\mathrm{ref}}-x) \\
u &= K_{p,v}(v_{\mathrm{ref}}-v) + \cdots
\end{aligned}
$$

链式机制提供的是 **接口级组装**，控制律仍由各插件实现。

---

## 9.4 异步组件与异步控制器

### 异步硬件（`is_async`）

**是什么：** read/write 在专用线程执行，CM 周期只 `trigger`。  
**为什么需要：** 总线 I/O 耗时可能超过 CM 周期。  
**代价：** 状态延迟、需仔细处理激活/停用时的 `pause_async_operations`。

参数见 `HardwareAsyncParams`：线程优先级、调度策略、CPU 亲和性等。

### 异步控制器（`is_async`）

`configure` 时启动 `AsyncFunctionHandler` 绑定 `update`；`trigger_update` 触发而非阻塞跑完。停用前 `prepare_for_deactivation`。

文档：`hardware_interface/doc/asynchronous_components.rst`、`controller_manager/doc/async_updates.rst`、`running_controllers_asynchronously.rst`。

### 不同更新率

硬件 `rw_rate`、控制器 `update_rate` 可低于 CM 频率；调度选相位误差更小的拍（见第 2 章 read 算法）。文档：`different_update_rates_userdoc.rst`。

---

## 9.5 时钟

- CM/`update` 的 `time`/`period` 来自配置的 ROS 时钟；  
- `use_sim_time:=true` 时与仿真器对齐；  
- 控制器积分应使用传入的 `period`，避免自采 wall time 造成仿真不一致。  

详见 `controller_manager/doc/clocks.rst`。

---

## 9.6 自省（Introspection）与统计

**是什么：** 通过 `pal_statistics` 把内部变量暴露为 ROS 话题，便于 PlotJuggler 等可视化。  
**话题（典型）：** `~/introspection_data/full|names|values`、`~/statistics/*`。  
**注册：** 宏 `REGISTER_ROS2_CONTROL_INTROSPECTION`；Handle 可 `registerIntrospection`；组件/控制器 `enable_introspection`。

文档：`doc/introspection.rst`。

---

## 9.7 调试

- 对 `controller_manager`/`ros2_control_node` 挂 `gdb` / `gdbserver`；  
- 使用 RelWithDebInfo/Debug 构建；  
- 结合 `list_hardware_interfaces` 看 claimed；  
- 硬件 read/write 错误行为：`handling_errors_during_read_write.rst`。

文档：`doc/debugging.rst`。

---

## 9.8 命令模式切换（Command Mode Switch）

**是什么：** 某些驱动同一关节的 position/velocity/effort 接口互斥。  
**流程：** 非 RT `prepare_command_mode_switch(start_interfaces, stop_interfaces)` → RT `perform_command_mode_switch`。  
**谁调用：** 控制器切换声称集合时由 CM 聚合调用各硬件组件。

---

## 9.9 Mimic 关节

URDF mimic：从关节 $q_m = m\, q_s + o$。Mock GenericSystem 与解析器支持 mimic 元数据；真实硬件需在组件内实现跟随。

---

## 9.10 相关论文与资料

| 主题 | 资源 |
|------|------|
| ros_control 框架 | Chitta et al., ros_control（ROSCon / 白皮书）；<https://github.com/ros-controls> |
| 实时 Linux | Documentation of PREEMPT_RT；OSADL |
| 级联 PID | Åström, Murray *Feedback Systems*；或经典过程控制教材 cascade control 章 |
| 机器人控制综述 | Siciliano, Khatib *Springer Handbook of Robotics* |
| 官方概念页 | <https://control.ros.org/> Concepts |
