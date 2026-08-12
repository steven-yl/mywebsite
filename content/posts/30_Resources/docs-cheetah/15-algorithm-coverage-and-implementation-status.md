---
title: "15 算法全景、实现状态与工程审计"
date: 2026-07-29T12:00:00+08:00
draft: false
authors: [Steven]
description: "Cheetah-Software 全部主要算法的调用链、输入输出、实现状态、复杂度、参数与工程注意事项。"
summary: "区分主链路、可选路径、实验实现和未完成模块，并给出源码级算法覆盖矩阵。"
tags: [cheetah, robots, algorithms, audit]
categories: [docs cheetah, robots]
series: [cheetah-docs]
weight: 16
series_weight: 16
---

# 15 — 算法全景、实现状态与工程审计

## 1. 文档目的

前 00–14 章按模块解释原理和 API。本章从工程落地角度回答四个问题：

1. 仓库究竟包含哪些算法；
2. 哪些算法处于主控制链，哪些只是可选、实验或未完成实现；
3. 算法之间如何传递状态、轨迹、接触序列、地面反力和关节命令；
4. 当前源码有哪些需要在复用、移植和调参时特别注意的实现细节。

状态标签：

| 标签 | 含义 |
|---|---|
| **主链路** | 默认 MIT locomotion/真机路径直接调用 |
| **可选** | 参数或模式切换后可用，接口已接通 |
| **实验** | 有实现和局部入口，但不是默认生产路径 |
| **基础设施** | 被上层算法复用的数学、模型或仿真算法 |
| **未完成** | 存在接口或骨架，但核心逻辑为空或未接线 |

## 2. 真实控制周期与数据流

典型 MIT locomotion 控制周期如下：

```text
IMU/编码器/RC
  │
  ├─ StateEstimatorContainer
  │    ├─ VectorNavOrientationEstimator
  │    ├─ LinearKFPositionVelocityEstimator
  │    └─ ContactEstimator（复制控制器提供的接触相位）
  │
  ├─ LegController::updateData
  │    └─ 单腿正运动学、Jacobian、足端速度
  │
  ├─ GaitScheduler + DesiredStateCommand
  │
  └─ ControlFSM
       └─ FSM_State_Locomotion
            └─ ConvexMPCLocomotion
                 ├─ MPC 接触表
                 ├─ Raibert 类落足启发式
                 ├─ Bézier 摆动腿轨迹
                 └─ Dense/Sparse CMPC → 期望 GRF
                      │
                      ├─ use_wbc = 0：笛卡尔阻抗 + Jᵀf
                      └─ use_wbc = 1：KinWBC + WBIC → τff、qdes、qd_des
                           │
                           └─ LegController::updateCommand → SPI/TI Board
```

对应入口：

- [`RobotRunner::run`](../robot/src/RobotRunner.cpp)：估计、反馈更新、用户控制器和命令下发。
- [`MIT_Controller::runController`](../user/MIT_Controller/MIT_Controller.cpp)：步态、期望状态和 FSM。
- [`FSM_State_Locomotion::LocomotionControlStep`](../user/MIT_Controller/FSM_States/FSM_State_Locomotion.cpp)：CMPC 与 WBC 的组合。

注意：当前 `RobotRunner::run()` 在 `setupStep()` 更新本周期编码器数据之前调用状态估计器，因此线性 KF 使用的是 `LegControllerData` 中上一周期的腿部运动学数据。控制周期为 2 ms 时通常可接受，但移植到低频系统时应显式评估这一拍延迟。

## 3. 算法覆盖矩阵

| 层级 | 算法 | 状态 | 核心输入 | 核心输出 | 主要源码 |
|---|---|---|---|---|---|
| 模型 | 浮基树形刚体模型 | 基础设施 | 机器人几何、质量、惯量、转子 | 运动学与动力学量 | [`FloatingBaseModel.cpp`](../common/src/Dynamics/FloatingBaseModel.cpp) |
| 模型 | CRBA 质量矩阵 | 基础设施 | $q$ | $H(q)$ | `massMatrix()` |
| 模型 | RNEA 逆动力学 | 可选/测试 | $q,\dot q,\ddot q$ | 广义力 | `inverseDynamics()` |
| 模型 | ABA 正动力学 | 主仿真链 | $q,\dot q,\tau,f_{ext}$ | $\ddot q$ | `runABA()` |
| 模型 | 转子惯量与减速比耦合 | 基础设施 | 转子惯量、齿比 | 等效动力学 | `updateArticulatedBodies()` |
| 腿部 | 三关节解析正运动学 | 主链路 | $q_{leg}$ | $p_{foot}$ | [`LegController.cpp`](../common/src/Controllers/LegController.cpp) |
| 腿部 | 解析 Jacobian | 主链路 | $q_{leg}$ | $J_{leg}$、$v=J\dot q$ | `computeLegJacobianAndPosition()` |
| 腿部 | 笛卡尔/关节混合阻抗 | 主链路 | $p_d,v_d,q_d,\dot q_d,f_{ff}$ | $\tau$ | `LegController::updateCommand()` |
| 估计 | VectorNav 姿态预处理 | 主链路 | 四元数、陀螺仪、加速度计 | $R,rpy,\omega,a$ | [`OrientationEstimator.cpp`](../common/src/Controllers/OrientationEstimator.cpp) |
| 估计 | 18 状态线性 KF | 主链路 | IMU、腿运动学、接触相位 | 机身位置和速度 | [`PositionVelocityEstimator.cpp`](../common/src/Controllers/PositionVelocityEstimator.cpp) |
| 估计 | Cheater 真值估计 | 可选 | 仿真真值 | 完整状态 | Orientation/PositionVelocity estimator |
| 估计 | 接触估计 | 主链路但非传感估计 | 控制器接触相位 | `contactEstimate` | [`ContactEstimator.h`](../common/include/Controllers/ContactEstimator.h) |
| 指令 | 摇杆低通、死区与限幅映射 | 主链路 | Gamepad/RC | 12 维期望状态 | [`DesiredStateCommand.cpp`](../common/src/Controllers/DesiredStateCommand.cpp) |
| 步态 | 通用相位 GaitScheduler | 主 FSM 链 | gait 类型、周期、占空比 | 接触/摆动相位与事件 | [`GaitScheduler.cpp`](../common/src/Controllers/GaitScheduler.cpp) |
| 步态 | MPC Offset-Duration gait | 主 locomotion 链 | offset、duration、离散段 | MPC 接触表 | [`Gait.cpp`](../user/MIT_Controller/Controllers/convexMPC/Gait.cpp) |
| 步态 | Mixed-Frequency gait | 可选 | 各腿周期、占空比 | 异频接触表 | `MixedFrequncyGait` |
| 轨迹 | 三次 Bézier 摆动轨迹 | 主链路 | 起点、终点、高度、相位 | $p_d,v_d,a_d$ | [`FootSwingTrajectory.cpp`](../common/src/Controllers/FootSwingTrajectory.cpp) |
| 落足 | Raibert 类启发式 | 主链路 | 速度、偏航率、支撑时间 | 摆动足终点 | [`ConvexMPCLocomotion.cpp`](../user/MIT_Controller/Controllers/convexMPC/ConvexMPCLocomotion.cpp) |
| MPC | Dense Convex MPC | 主链路 | 状态、轨迹、接触表、足位 | 第一拍 GRF | [`SolverMPC.cpp`](../user/MIT_Controller/Controllers/convexMPC/SolverMPC.cpp) |
| MPC | Sparse CMPC | 可选 | 同上，显式状态/控制变量 | 第一拍 GRF | [`SparseCMPC.cpp`](../common/src/SparseCMPC/SparseCMPC.cpp) |
| MPC | Vision MPC | 可选/实验 | 高度图、可通行图、状态 | 地形修正落足点与 GRF | [`VisionMPCLocomotion.cpp`](../user/MIT_Controller/Controllers/VisionMPC/VisionMPCLocomotion.cpp) |
| 规划 | FootstepPlanner 输入轨迹积分 | 实验 | 初态、速度、角速度 | 2D 参考轨迹 | [`GraphSearch.cpp`](../common/FootstepPlanner/GraphSearch.cpp) |
| 规划 | 固定偶步态图搜索 | 未完成 | gait、周期 | 计划足步 | `planFixedEvenGait()` 为空 |
| 平衡 | Centroidal wrench QP | 可选 | 期望加速度、姿态误差、足位 | 四足 GRF | [`BalanceController.cpp`](../user/MIT_Controller/Controllers/BalanceController/BalanceController.cpp) |
| 平衡 | Reference GRF QP | 实验 | 足位、质量、接触 | 4 个法向参考力 | [`ReferenceGRF.cpp`](../user/MIT_Controller/Controllers/BalanceController/ReferenceGRF.cpp) |
| 平衡 | VBL/LQR-QP | 实验 | 线性误差、参考 GRF | GRF 修正量 | [`BalanceControllerVBL.cpp`](../user/MIT_Controller/Controllers/BalanceController/BalanceControllerVBL.cpp) |
| WBC | SVD 伪逆 | 主 WBC 链 | Jacobian | $J^+$ | [`pseudoInverse.h`](../common/include/Utilities/pseudoInverse.h) |
| WBC | 接触零空间任务分层 | 主 WBC 链 | Task/Contact Jacobian | $q_d,\dot q_d,\ddot q_{pre}$ | [`KinWBC.cpp`](../user/MIT_Controller/Controllers/WBC/WBIC/KinWBC.cpp) |
| WBC | WBIC QP | 主 WBC 链（参数开启） | $H,C,g,J_c,F_d$ | GRF 修正与关节力矩 | [`WBIC.cpp`](../user/MIT_Controller/Controllers/WBC/WBIC/WBIC.cpp) |
| 特技 | 优化轨迹数据回放 | 可选 | 二进制动作计划 | $q_d,\dot q_d,\tau_{ff}$ | BackFlip/FrontJump controller |
| 恢复 | 姿态判别 + 分段关节插值 | 主安全恢复链 | $R_{body}$、高度、关节状态 | 收腿/翻身/站立命令 | [`FSM_State_RecoveryStand.cpp`](../user/MIT_Controller/FSM_States/FSM_State_RecoveryStand.cpp) |
| 安全 | FSM 姿态、足位、力限幅 | 主链路 | 状态与待下发命令 | ESTOP 或命令裁剪 | [`SafetyChecker.cpp`](../user/MIT_Controller/FSM_States/SafetyChecker.cpp) |
| 仿真 | Sequential Impulse/PGS | 默认仿真接触 | 接触点速度、摩擦、恢复系数 | 速度冲量 | [`ContactImpulse.cpp`](../common/src/Collision/ContactImpulse.cpp) |
| 仿真 | 非线性弹簧阻尼接触 | 可选 | 穿透量和速度 | 外力 | [`ContactSpringDamper.cpp`](../common/src/Collision/ContactSpringDamper.cpp) |
| 信号 | IIR、二阶低通、微分低通、滑动平均 | 基础设施 | 离散信号 | 滤波信号 | [`filters.cpp`](../common/src/Utilities/filters.cpp) |

## 4. 状态、坐标与符号约定

### 4.1 自由度与配置维数

机器人有 18 个广义速度自由度：浮基 6 + 关节 12，故动力学矩阵为 $18\times18$。但源码保存浮基姿态时使用四元数，因此完整配置存储为：

$$
q_{store}=[q_w,q_x,q_y,q_z,p_x,p_y,p_z,q_1,\ldots,q_{12}]\in\mathbb{R}^{19}.
$$

广义速度为：

$$
\nu=[\omega_B,v_B,\dot q_1,\ldots,\dot q_{12}]\in\mathbb{R}^{18}.
$$

因此文档中的“$q\in\mathbb{R}^{18}$”应理解为最小广义坐标或局部增量；与 `FBModelState` 的实际存储格式不能直接等同。

### 4.2 旋转矩阵方向

`StateEstimate::rBody` 满足：

$$
v_B=R_{BW}v_W,
$$

所以世界向量到机身坐标乘 `rBody`，机身向量到世界坐标乘 `rBody.transpose()`。这是阅读 KF、CMPC 足位变换和 LegController 时最重要的统一约定。

### 4.3 腿编号

MPC 与腿控制数组顺序为：FR、FL、HR、HL，即前右、前左、后右、后左。左右符号为 `{-1,+1,-1,+1}`。

## 5. 关键算法的实现级说明

### 5.1 线性 KF

状态为机身位置、世界速度和四个世界系足端位置：

$$
x=[p_B^W,v_B^W,p_{F1}^W,p_{F2}^W,p_{F3}^W,p_{F4}^W]\in\mathbb{R}^{18}.
$$

测量共 28 维：四足相对位置 12 维、由支撑足静止假设形成的机身速度测量 12 维、四足高度 4 维。接触可信度在每个接触相位的前后 20% 线性渐变；低可信度时，将对应足状态过程噪声和速度/高度测量噪声最多放大约 101 倍。

这里的接触量不是由力传感器估计出来的，而是 locomotion 控制器产生的计划接触子相位。因此它更准确地说是“接触调度辅助的运动学 KF”。

### 5.2 Dense Convex MPC

控制量为未来 $N$ 步四足世界系 GRF，状态为 12 个物理状态加常数重力项。线性化质心模型：

$$
\dot\theta\approx R_{yaw}^T\omega,
\quad
\dot\omega=I_W^{-1}\sum_i r_i\times f_i,
\quad
\dot v=\frac{1}{m}\sum_i f_i+g.
$$

通过矩阵指数离散化增广 $[A_c\ B_c]$，再 condense 成：

$$
X=A_{qp}x_0+B_{qp}U.
$$

QP 目标：

$$
\min_U (X-X_d)^TS(X-X_d)+\alpha U^TU.
$$

约束是四棱锥摩擦近似、$0\le f_z\le f_{max}$，并通过 gait 表将摆动足的 $f_{max}$ 设为零。求解前会直接消除这些零接触足对应的 3 个变量与 5 个约束。

### 5.3 落足启发式

名义落足点由髋位置、侧向偏移、剩余摆动时间和偏航修正构成，然后叠加速度反馈：

$$
p_{fx}^{rel}\approx v_x(0.5+k_b)T_{st}
+0.03(v_x-v_x^d)
+\frac{0.5h}{g}v_y\dot\psi,
$$

$$
p_{fy}^{rel}\approx 0.5v_yT_{st}\Delta t_{MPC}
+0.03(v_y-v_y^d)
-\frac{0.5h}{g}v_x\dot\psi.
$$

两方向均裁剪到 $\pm0.3$ m。第二式在当前源码中同时乘了 `stance_time` 和 `dtMPC`；这是实现事实，移植时应确认是否符合预期量纲。

### 5.4 WBIC

KinWBC 先在接触零空间中按任务顺序递推：

$$
\Delta q_i=\Delta q_{i-1}+J_{i|pre}^{+}(e_i-J_i\Delta q_{i-1}).
$$

WBIC 随后把前 6 维浮基加速度修正 $\delta\ddot q_f$ 与接触力修正 $\delta F$ 作为 QP 变量，满足浮基动力学等式和摩擦/法向力不等式。最终力矩直接按：

$$
\tau=(H\ddot q+C+G-J_c^TF)_a
$$

计算。当前 WBC 主路径不会调用 `FloatingBaseModel::inverseDynamics()`；它分别计算 `massMatrix()`、`generalizedCoriolisForce()` 和 `generalizedGravityForce()` 后组装逆动力学方程。

### 5.5 接触仿真

默认 Sequential Impulse 路径逐接触、逐方向做投影 Gauss-Seidel：先法向，再切向 x/y。每次更新：

$$
\Delta\lambda=\Lambda(v_d-J\dot q),
\quad
\lambda\leftarrow\operatorname{clip}(\lambda+\Delta\lambda),
\quad
\dot q\leftarrow\dot q+H^{-1}J^T\Delta\lambda.
$$

法向冲量下界为零，切向冲量限制为 $|\lambda_t|\le\mu\lambda_n$。另一条弹簧阻尼路径使用 $\sqrt{-z}$ 缩放法向和切向刚度，并在库仑圆锥外做滑移投影。

## 6. 参数与调参依赖

| 参数组 | 直接影响 | 典型风险 |
|---|---|---|
| `controller_dt` | KF、步态相位、MPC 更新间隔、轨迹导数 | 改周期后若不重算 `iterationsBetweenMPC`，预测时间轴错误 |
| KF 六类噪声 | 位置/速度漂移与接触切换瞬态 | 足端噪声过小会把滑动误当作机身运动 |
| `cmpc_gait` | 接触序列；值 ≥10 还开启 omniMode | 配置文件中的编号需与代码映射核对 |
| `cmpc_x_drag` | 高速运动中的竖直误差补偿积分 | 速度接近零时虽有门限，仍需检查积分积累 |
| `cmpc_use_sparse` | Dense 与 Sparse CMPC 路径 | 两路径机器人质量、惯量和权重默认值不完全一致 |
| `use_wbc` | 直接腿阻抗或 WBIC | 开启后增益、摩擦约束和 GRF 坐标必须同时核对 |
| `Kp/Kd_body,ori,foot,joint` | WBC 任务和关节闭环 | 任务加速度过大可导致 WBIC 力/力矩饱和 |
| `jcqp_*` | Dense MPC QP 收敛 | 终止阈值和最大迭代过松会产生 GRF 抖动 |

默认参数来源：[`mini-cheetah-defaults.yaml`](../config/mini-cheetah-defaults.yaml) 与 [`mc-mit-ctrl-user-parameters.yaml`](../config/mc-mit-ctrl-user-parameters.yaml)。

## 7. 工程注意事项与已知边界

以下结论均来自当前源码，不代表算法理论本身的限制。

1. **ContactEstimator 不检测真实接触**：它只复制 `contactPhase`。若要处理提前触地或踩空，需要引入力、扭矩、电流、足端速度残差或概率接触滤波。
2. **Vision foothold 搜索无边界保护**：`_IdxMapChecking` 会访问 `x_idx±1/±2`、`y_idx±1/±2`，靠近地图边缘时存在越界风险。
3. **Vision 地图中心假设方阵**：`col_idx_half` 使用 `height_map.rows()/2`，非方阵应改为 `cols()/2`。
4. **Vision 搜索是固定邻域优先级，不是全局规划**：它从目标格开始按硬编码顺序找可通行格，不优化距离、坡度、稳定裕度或跨步连续性。
5. **FootstepPlanner 核心规划为空**：当前仅实现输入轨迹积分和目标距离代价，不能视为可用图搜索规划器。
6. **Sparse CMPC 的 $B_d$ 采用一阶缩放**：`A_d` 来自矩阵指数，但各接触 `B` 块当前以 `B_c\Delta t` 更新，代码中保留了从指数矩阵提取 $B_d$ 的注释实现。
7. **Sparse CMPC OSQP 清理被注释**：`osqp_cleanup(workspace)` 未执行，且 `settings/data` 也未释放；持续在线求解前应处理内存生命周期并复用 workspace。
8. **Dense/Sparse 默认模型不一致**：Dense `RobotState` 与 Sparse `initSparseMPC()` 使用各自硬编码质量、惯量和最大力，切换求解器前必须统一机器人参数。
9. **安全检查存在单边表达式**：locomotion 中 `fabs(p_leg[1] > 0.18)` 实际先计算布尔值，只拦截正向 y 超限；预期的双边检查应是 `fabs(p_leg[1]) > 0.18`。
10. **DesiredStateCommand 死区后未重映射**：死区外直接使用 `command/2*(max-min)`，在非对称上下限情况下不包含中点偏置，也没有消除死区造成的跳变。
11. **动作回放依赖固定列布局和毫秒采样**：BackFlip/FrontJump 的 `_key_pt_step=ceil(dt*1000)` 假设数据文件约为 1 kHz；改变数据采样率需要同步修改读取逻辑。
12. **WBC 膝关节防翻转是经验势垒**：当实测膝角小于 0.3 rad 时施加 $1/(q^2+0.02)$ 前馈力矩，不是严格的约束优化，仍需低层力矩限幅兜底。

## 8. 算法复杂度与实时性

| 算法 | 主要规模 | 复杂度/特点 |
|---|---|---|
| 单腿 FK/Jacobian | 每腿 3 DOF | 常数时间 |
| KF | 18 状态、28 测量 | 当前使用稠密 LU，规模固定 |
| CRBA | 18 DOF | 树形递推，约 $O(n^2)$ |
| ABA/RNEA | 18 DOF | 树形递推，约 $O(n)$ |
| Dense CMPC | $12N$ 控制、$20N$ 约束，默认 $N=10$ | condense 后稠密 QP；零接触变量会消除 |
| Sparse CMPC | $12N+3n_c$ 变量 | 稀疏动力学等式 + 接触不等式，适合长时域/变接触 |
| KinWBC | 多次 SVD | 任务数少时可实时；接近奇异位形受阈值 0.001 影响 |
| WBIC | $6+3n_c$ 变量 | 最大 18 变量的小型 QP |
| ContactImpulse | 接触数 × PGS 迭代 | 多点碰撞时耗时随接触数和收敛迭代增长 |

## 9. 建议的验证顺序

1. 用 Cheater estimator 验证控制器与动力学，不混入估计误差；
2. 单独验证 FK/Jacobian：有限差分检查 $J\dot q$；
3. 站立模式验证 GRF 总和、摩擦约束和坐标符号；
4. 低速 trot 验证接触表、摆动相位、KF trust 窗口；
5. 分别运行 Dense 与 Sparse CMPC，比较第一拍 GRF；
6. 开启 WBC，对比 `Fr_des`、WBIC 实际 `Fr` 和最终关节力矩；
7. 最后加入 Vision 地图与动作回放等实验功能。

## 10. 结论

项目的成熟主线是：空间向量动力学与腿运动学作为模型基础，VectorNav + 接触调度辅助 KF 提供状态，Offset-Duration gait 与 Raibert 类启发式生成接触和落足，Convex MPC 优化地面反力，LegController 或 KinWBC/WBIC 将其落实为关节命令，FSM 和安全裁剪负责模式管理。

Vision MPC、Sparse CMPC、VBL 平衡、ReferenceGRF 和动作回放提供了有价值的实验路径；FootstepPlanner 则仍是接口骨架。工程应用时应优先处理本章列出的坐标一致性、模型参数一致性、地图边界、内存生命周期和安全判断问题。
