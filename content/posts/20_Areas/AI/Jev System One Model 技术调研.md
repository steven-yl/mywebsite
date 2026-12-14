---
title: "Jev System One Model 技术调研"
subtitle: "面向软件自动化的类型化概率决策模型"
date: 2026-09-19T00:00:00+08:00
# lastmod: 2026-09-19T00:00:00+08:00
draft: false
authors: [Steven]
description: "介绍 TypeSafe AI 的 Jev、System One Model、RLCD、概率校准，以及其在 Agent、机器人和自动驾驶中的适用位置。"
tags: [AI, Agent, System One Model, Jev]
categories: [AI]
series: [AI模型]
weight: 0
series_weight: 0
hiddenFromHomePage: false
hiddenFromSearch: false
---

## 文档概述

Jev 是 TypeSafe AI 于 2026 年 9 月 14 日公开的首个 **System One Model**。它不以生成自然语言为主要目标，而是把输入状态转换为可由软件直接消费的、预先定义类型的概率决策。

一句话概括：

> LLM 更接近 intelligence as text；Jev 希望提供 intelligence as typed decisions。

Jev 仍处于 early access。其架构、训练方法和性能结论主要来自 TypeSafe 官方披露，尚缺少公开论文级训练细节和广泛的第三方复现，因此本文会区分“官方声明”“工程推论”和“已经验证的事实”。

## 1. Jev 要解决的问题

许多软件场景并不真正需要一段自然语言，只需要一个可靠判断，例如：

- 用户意图属于哪一类；
- 请求是否存在欺诈风险；
- Agent 下一步调用哪个工具；
- 当前任务是否需要人工介入；
- 事件的紧急程度是多少。

使用 LLM 时，典型链路是：

```text
输入状态
  ↓
LLM 自回归生成
  ↓
JSON / 文本
  ↓
解析、Schema 校验、失败重试
  ↓
程序决策
```

Jev 的目标链路更短：

```text
输入状态
  ↓
Jev
  ↓
类型化概率决策
  ↓
程序逻辑
```

例如，程序可以预先定义三个问题：

```text
intent: Choice[billing, cancellation, technical, other]
need_human: Noul
urgency: Score
```

模型返回的不是任意字符串，而是有限输出空间中的判断及其概率或置信度：

```text
intent:
  billing: 0.93
  cancellation: 0.05
  technical: 0.01
  other: 0.01

need_human:
  true: 0.31
  false: 0.69

urgency: 0.72
```

程序可以据此设置明确的自动化边界：

```python
if urgency > 0.9:
    escalate()
elif need_human_probability > 0.7:
    human_review()
else:
    auto_process()
```

## 2. System One Model 的定位

“System One”借用了 System 1 / System 2 的区分：前者偏快速、反应式判断，后者偏慢速、复杂推理。对应到 AI 系统，可以形成快速路径和慢速路径：

```text
                    ┌─ Jev：快速、有限空间决策
请求 → 状态构建 → 路由 ┤
                    └─ Reasoning LLM：开放式复杂推理
```

这并不意味着 Jev 是更快的聊天模型。它主动放弃开放式字符串生成，换取有限输出空间、较低延迟和更直接的软件接口。

## 3. 三种决策原语

TypeSafe 的公开 workflow eval 使用三种问题类型。

### 3.1 Choice

从有限集合中选择一个选项：

```text
route: Choice[billing, technical, account, sales, other]
```

模型可以给出每个候选项的概率。它适合意图识别、路由、工具选择和行为选择。

### 3.2 Noul

回答 yes/no 问题，可视作通用二分类判断：

```text
Is this request fraudulent?
```

输出对应的真假概率。`Noul` 是 TypeSafe 使用的专有命名，不应直接等同于某个通用行业标准。

### 3.3 Score

在有序尺度上评分，例如风险、严重程度、相关性、质量或优先级：

```text
LOW → MEDIUM → HIGH → CRITICAL
```

## 4. Jev 与 LLM 的核心差异

| 维度 | LLM | Jev |
|---|---|---|
| 主要任务 | 生成、推理、表达 | 判断、分类、评分、路由 |
| 输出 | Token / 字符串 | 预定义类型的决策 |
| 输出空间 | 开放 | 有限、预先定义 |
| 采样方式 | 通常自回归 | 官方称并行输出 |
| Schema | 通常由外部约束 | 接口的核心组成 |
| 概率与置信度 | 通常不是主要接口 | 核心接口 |
| 软件集成 | 文本 → 解析 → 校验 → 逻辑 | 决策 → 逻辑 |
| 适用任务 | 对话、写作、代码、开放推理 | 分类、路由、检测、评分、验证 |

LLM 即使使用 JSON Schema，本质上通常仍在生成 token，只是解码受到 grammar 或 schema 约束。Jev 则把问题本身定义为决策问题：

$$
\text{State} \rightarrow \text{Typed Probability}
$$

因此差别不只是“JSON 与非 JSON”，而是 generation problem 与 decision problem 的差别。

## 5. 并行决策与性能来源

自回归 LLM 的延迟大致受到首 token 时间和输出 token 数影响：

$$
\text{Latency} \approx \text{TTFT} + N_{tokens} \times \text{TokenLatency}
$$

TypeSafe 表示 Jev 使用新的模型架构与 parallel sampler，可以围绕同一状态同时给出多个决策，而不是把它们依次写成一段 JSON：

```text
             ┌─ Intent
             ├─ Risk
状态 → Jev ──┼─ Priority
             ├─ Route
             └─ Fraud
```

官方公布端到端响应约为 70–500 ms，并在自建 workflow eval 的高端案例中给出最高 `193.6×` 更快、`444.6×` 更便宜的数字。需要注意：

- 这些是厂商测试结果，不是独立行业 benchmark；
- 官方明确称这些数字位于实际收益的较高端；
- workflow 由其模型能力团队制作，官方承认可能存在偏差；
- 实际收益取决于输入长度、任务分解、网络位置和对比模型。

所以合理结论是：Jev 的接口和并行采样方式在大量窄决策任务上具有潜在性能优势，但具体收益必须用自己的数据验证。

## 6. 概率校准与 RLCD

模型的准确率高，不代表它知道自己何时会错。自动化系统更关心：模型给出 90% 置信度的一组预测，实际是否大约有 90% 正确。

$$
P(\text{correct} \mid \text{confidence}=0.9) \approx 0.9
$$

这就是概率校准。校准良好的模型允许程序根据风险设置阈值：

```python
if confidence > 0.95:
    auto_execute()
elif confidence > 0.70:
    secondary_check()
else:
    human_review()
```

TypeSafe 将 Jev 的训练方法称为 **RLCD（Reinforcement Learning for Calibrated Decisions）**。其公开目标不仅是提高判断正确率，还要让模型给出的概率更诚实、更可用于决策。

可以用下面的概念式理解，但这不是官方公布的精确损失函数：

$$
R = R_{decision} + \lambda R_{calibration}
$$

截至本文整理时，TypeSafe 尚未公开足以独立复现 RLCD 的完整论文级细节。因此，RLCD 应视为官方披露的训练框架，而不是已被第三方充分验证的通用算法。

## 7. “零幻觉”应如何理解

官方使用了“can't hallucinate”或“zero hallucinations”的产品表述。工程上需要更严格地区分：

```text
Schema validity ≠ Semantic correctness
```

如果输出集合只有 `A/B/C/D`，类型系统可以保证模型不返回未定义的 `E` 或损坏的 JSON；但模型仍可能在正确答案为 `A` 时返回 `B`，甚至对错误判断给出较高置信度。

因此，更准确的表述是：

> Jev 的接口设计可以消除一类格式和类型错误，但不能消除语义判断错误。

## 8. Agent 中的适用位置

Jev 很适合成为 Agent 的决策层，而不是替代整个 Agent：

```text
Agent State
    ↓
   Jev
    ↓
Tool Choice / Risk / Route
    ↓
确定性程序逻辑
```

当置信度不足或问题需要多步推理时，再切换到 reasoning LLM：

```text
高置信度窄任务 → Jev → 自动执行
低置信度或复杂任务 → LLM / 人工 → 深度处理
```

这种架构的核心原则是：让模型负责模糊判断，让代码负责确定性约束、权限检查和不可逆动作。

## 9. 机器人与自动驾驶中的适用位置

Jev 更适合低频语义决策层，不适合直接替代高频闭环控制：

```text
传感器
  ↓
感知 / 状态估计
  ↓
结构化场景状态
  ↓
Jev：风险、意图、行为选择
  ↓
规划器
  ↓
MPC / WBC / PID
  ↓
执行器
```

可能的问题包括：

- 是否需要重新规划；
- 行人是否可能横穿；
- 是否让行；
- 是否切换行为模式；
- 目标是否丢失；
- 当前任务是否需要人工接管。

不应直接交给 Jev 的部分包括：

- 高频稳定控制；
- 连续轨迹生成；
- 碰撞约束和动力学约束的硬保证；
- 安全急停等必须确定执行的反射层。

## 10. 适用与不适用场景

### 适合

- 意图分类与请求路由；
- 风险、质量、优先级评分；
- Agent 工具选择与运行轨迹审查；
- 发票、客服、安全事件等结构化 workflow；
- 大规模数据的并行特征提取；
- 高置信度自动执行、低置信度升级人工的分层系统。

### 不适合

- 写文章或代码；
- 开放式问答；
- 长链数学推导；
- 需要创造性或大输出空间的任务；
- 直接生成机器人连续动作；
- 没有清晰候选集合、评分尺度或决策边界的问题。

## 11. 评估 Jev 的建议

不要只看总体 accuracy。面向生产环境，至少需要评估：

1. **任务质量**：准确率、F1、排序质量或业务损失；
2. **概率校准**：ECE、Brier Score、可靠性曲线；
3. **选择性预测**：不同置信度阈值下的覆盖率与错误率；
4. **延迟和成本**：P50/P95/P99，而不只是平均值；
5. **分布漂移**：新用户、新语言、新设备和异常输入；
6. **错误代价**：误执行、漏检和人工升级分别造成什么影响；
7. **回退策略**：低置信度时是否能安全转给 LLM、规则或人工；
8. **权限边界**：不可逆操作是否仍由确定性代码检查。

一个稳妥的验证流程是：

```text
历史数据离线评测
  ↓
影子模式，不执行动作
  ↓
低风险场景小流量上线
  ↓
按置信度逐步扩大自动化覆盖率
  ↓
持续监控校准漂移与业务损失
```

## 12. 结论

Jev 最值得关注的不是“能否替代 GPT”，而是它是否能成为软件、Agent、机器人和自动驾驶系统中的高速语义决策头：

$$
\text{State}
\xrightarrow{\text{System One}}
\text{Decision}
\xrightarrow{\text{Planner / Code}}
\text{Action}
$$

其价值主张清晰：把 AI 从面向人的文本生成接口，转变为面向程序的类型化概率决策接口。与此同时，它仍处在早期阶段，厂商 benchmark、概率校准和泛化能力都需要使用者在自己的数据与风险边界内验证。

## 参考资料

- [Introducing System One Models and Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
- [TypeSafe AI 官方网站](https://typesafe.ai/)
- [TypeSafe Workflow Evals](https://evals.typesafe.ai/)
- [Customer Service Workflow](https://evals.typesafe.ai/customer_service)
- [Invoice Processing Workflow](https://evals.typesafe.ai/invoice_processing)

## 相关笔记

- [[skills]]
