---
title: "Codex Skills 分类与使用说明"
date: 2026-09-19T00:00:00+08:00
draft: false
authors: [Steven]
description: "整理 Codex Skills 的能力分类、用途及容易混淆的概念，便于按任务选择合适的技能。"
summary: "按文档、网站、代码交付、自动化、技能与插件开发五类，整理当前会话中的 Codex Skills。"
tags: [Codex, Skills, Agent]
categories: [tools]
series: [tools系列]
weight: 0
series_weight: 0
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

## 概述

本文记录整理时当前会话加载的 **41 个技能**。技能（Skills）本质上是可复用的工作流，可包含操作说明、脚本、参考资料和模板；既可由用户显式调用，也可由 Codex 根据任务自动匹配。

> 技能清单会随 Codex 版本、已安装插件和当前会话环境变化。本文中的数量与名称是一份会话快照，不代表所有环境都固定相同。

参考：[OpenAI 官方技能文档](https://developers.openai.com/ko-KR/docs/build-skills)。

## 1. 文档、数据与视觉内容

1. `imagegen`：生成或编辑位图图片、插画、照片、贴图等。
2. `documents`：创建、修改、批注和检查 Word `.docx` 文档。
3. `pdf`：读取、生成、填写、渲染和检查 PDF。
4. `presentations`：创建或编辑 PowerPoint、Google Slides 演示文稿。
5. `spreadsheets`：处理 Excel、CSV、TSV 和 Google Sheets，包括公式、图表、格式。
6. `excel-live-control`：实时操作已经打开并连接的 Microsoft Excel 工作簿。
7. `canvas`：制作可长期查看、交互和迭代的 React 分析画布、仪表盘或工具。
8. `visualize`：在当前对话中生成紧凑的表格、Mermaid 图或 HTML 可视化。
9. `visualize:visualize`：生成交互式图表、模拟器、关系图和对比视图。
10. `template-creator`：把文档、表格、幻灯片或现有成果制作成可复用模板技能。

## 2. 网站建设与托管

11. `sites:sites-building`：构建完整网站，如落地页、作品集、门户和仪表盘。
12. `sites:sites-hosting`：发布、部署和管理通过 Sites 构建的网站。
13. `sites:sites-preview-troubleshooting`：诊断并恢复 Sites 预览失败。

## 3. 代码审查、Git 与交付

14. `review`：根据需要调用 Bugbot 或安全审查代理检查代码变更。
15. `review-bugbot`：重点检查代码缺陷、逻辑错误和回归风险。
16. `review-security`：重点检查安全漏洞和不安全实现。
17. `autopilot`：持续维护 PR，处理评论、冲突和 CI 故障，直到可合并。
18. `split-to-prs`：把较大的变更拆成多个便于审查的小 PR。
19. `new-repo`：为当前项目创建 Codex 托管仓库并推送代码。
20. `origin`：安装、登录或修复 Codex 托管仓库使用的 `origin` CLI。
21. `share`：保存、备份或共享当前项目，必要时自动创建私有版本库。

## 4. 目标、自动化与 Codex 配置

22. `goal`：设置一个持续执行到完成的长期目标。
23. `loop`：按照固定或可变时间间隔重复执行任务。
24. `automate`：创建 Codex 定时任务、提醒或监控自动化。
25. `onboard`：运行 Codex 入门引导，了解偏好并选择第一个目标。
26. `create-hook`：创建 Codex 事件钩子及其脚本、`hooks.json`。
27. `create-rule`：创建持久规则、项目规范、`RULE.md` 或 `AGENTS.md` 指导。
28. `statusline`：配置 Codex CLI 状态栏。
29. `update-cli-config`：修改 CLI 权限、沙箱、Vim 模式等配置。
30. `update-cursor-settings`：修改 Codex/VS Code 的 `settings.json` 设置。
31. `rename-chat`：重命名当前任务，仅在调用 `/rename-chat` 时使用。
32. `shell`：执行 `/shell` 后面的原始命令，仅限用户明确调用。

## 5. 技能、插件与代理开发

33. `skill-creator`：创建或更新标准 Codex 技能。
34. `create-skill`：创建 Agent Skill，重点处理 `SKILL.md` 结构和说明。
35. `skill-installer`：从精选列表或 GitHub 仓库安装技能。
36. `plugin-creator`：创建完整 Codex 插件，包括清单、技能和市场配置。
37. `plugin-management`：发现、检查、连接或卸载插件。
38. `migrate-to-skills`：把 Cursor 规则和命令迁移成 Agent Skills。
39. `create-subagent`：创建代码审查、调试等专用子代理配置。
40. `sdk`：指导使用 TypeScript/Python Codex SDK 构建脚本、CI 或代理服务。
41. `openai-docs`：查询 Codex、OpenAI API、模型、定价和配置的官方文档。

## 6. 容易混淆的技能

- `goal` 负责持续目标，`loop` 负责重复执行，`automate` 负责定时调度。
- `canvas` 适合可保存、可交互的成果；`visualize` 适合直接嵌入对话的轻量图示。
- `skill-creator` 与 `create-skill` 用于创建技能；`plugin-creator` 用于创建可安装、可分发的插件包。
- `review` 自动选择审查方向；`review-bugbot` 和 `review-security` 分别聚焦代码缺陷与安全问题。
- `spreadsheets` 操作独立表格文件；`excel-live-control` 操作正在运行的 Excel 会话。

