---
title: "大模型 API 平台速查"
subtitle: "注册、API Key 页与付款门槛（国内 / 海外）"
date: 2026-12-11T16:20:00+08:00
draft: true
authors: [Steven]
description: "汇总 OpenAI、Anthropic、Google、xAI、DeepSeek、通义百炼、Kimi、智谱八家大模型平台的注册/控制台入口、API Key 页面与常见付款门槛，并附 OpenAI 兼容 base_url 与选择建议，方便快速开户接入。"
tags: [llm, api, tools]
categories: [tools]
series: [tools系列]
weight: 90
series_weight: 90
hiddenFromHomePage: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
summary: "2026-12 整理的大模型 API 开户速查表：八家平台的注册入口、Key 页面、付款门槛，以及接入用的 base_url。"
---

> 2026-12 整理：想接一个模型 API 时，先看**能不能注册、怎么付款**，再看价格。下表按「国内可直连」和「海外」两组排列。门槛与支持区会随平台规则变动，**付款前以控制台实际提示为准**。

<!--more-->

---

## 1 速查表

### 1.1 海外平台

| 厂商 | 模型 | 注册 / 控制台 | API Key 页 | 付款 / 门槛（常见） |
|------|------|---------------|-----------|--------------------|
| OpenAI | GPT | https://platform.openai.com/signup | https://platform.openai.com/api-keys | 境外手机号验证；需绑卡充值；大陆 / 港澳通常不在支持区 |
| Anthropic | Claude | https://console.anthropic.com | https://console.anthropic.com/settings/keys | 需绑国际卡；大陆 / 港澳通常不在支持区 |
| Google | Gemini | https://aistudio.google.com | https://aistudio.google.com/apikey | Google 账号即可；有免费额度；生产可走 Vertex |
| xAI | Grok | https://console.x.ai | 控制台内 API Keys | 需账号 + 付费额度（按控制台当前规则） |

### 1.2 国内平台

| 厂商 | 模型 | 注册 / 控制台 | API Key 页 | 付款 / 门槛（常见） |
|------|------|---------------|-----------|--------------------|
| DeepSeek | DeepSeek | https://platform.deepseek.com/sign_up | https://platform.deepseek.com/api_keys | 国内可用；实名后支付宝 / 微信充值 |
| 阿里通义 / 百炼 | Qwen | https://bailian.console.aliyun.com | 控制台 → API-KEY | 阿里云账号；国内实名；按量计费，部分模型有免费额度 |
| 月之暗面 | Kimi | https://platform.moonshot.cn | https://platform.moonshot.cn/console/api-keys | 国内可用；充值前通常要个人认证 |
| 智谱 | GLM | https://open.bigmodel.cn | https://open.bigmodel.cn/usercenter/apikeys | 国内可用；按平台规则充值 / 开通 |

---

## 2 接入地址（OpenAI 兼容）

多数客户端（Cursor、Obsidian Copilot、各类 OpenAI SDK 封装）只需要三项：**base_url + API Key + 模型名**。下列地址按各家文档整理，接入前再核对一次。

| 平台 | base_url | 备注 |
|------|----------|------|
| OpenAI | `https://api.openai.com/v1` | 原生 |
| xAI | `https://api.x.ai/v1` | 兼容 OpenAI |
| DeepSeek | `https://api.deepseek.com/v1` | 兼容 OpenAI |
| 阿里百炼（DashScope） | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 用「兼容模式」端点 |
| 月之暗面 Kimi | `https://api.moonshot.cn/v1` | 兼容 OpenAI |
| 智谱 GLM | `https://open.bigmodel.cn/api/paas/v4` | 兼容 OpenAI |
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | 官方 OpenAI 兼容层 |
| Anthropic Claude | `https://api.anthropic.com` | 原生 Messages API，非 OpenAI 兼容，需客户端支持 Claude |

---

## 3 选择建议

| 需求 | 建议 |
|------|------|
| 只想快速试、不想绑国际卡 | DeepSeek、百炼、Kimi、GLM —— 国内实名 + 支付宝 / 微信 |
| 想用免费额度做实验 | Gemini（AI Studio Key 即可）、百炼部分模型 |
| 需要最强通用能力、能解决支付 | OpenAI GPT、Anthropic Claude |
| 已有 Obsidian Copilot / Cursor 想接便宜模型 | DeepSeek 的 base_url 直接填进去即可（见第 2 节） |

---

## 4 安全提醒

- **Key 不写进笔记**：任何笔记、仓库、脚本里都不放明文 Key；用环境变量或客户端的密钥管理功能。
- 不要把 `.env`、`mcp.json` 里的密钥提交到 git；换 Key 后立刻在控制台吊销旧的。
- 共享 / 演示截图前检查是否带出了 Key 或余额信息。

---

## 5 相关

- [[Cursor 的使用技巧]] —— MCP 与模型配置
- [[OpenClaw 安装文件与目录结构总览]] —— 已配置模型示例
- [[Obsidian 笔记系统方案]] —— Copilot 自定义模型指向 DeepSeek API
