---
title: "Orca 实战经验：工具、插件与 Skill"
subtitle: "两周实测：bot 团队、10 个插件、88 个 Skill、OpenCLI 与本地模型接入"
date: 2026-12-12T16:30:00+08:00
draft: false
authors: [Steven]
description: "把 2026-12 两周内 Orca 的实战用法整理成可回查的笔记：一页速查表（场景→工具→命令→注意点），再到 Orca 本体（bot / worker / item / automation）、10 个插件、Skill 清单与取舍、OpenCLI 2.1.0 的 171 个站点适配器、dsh + 本机 New API + 火山方舟的模型接入，以及本机工具链（gh、Obsidian CLI/MCP）的分工与踩坑。文末列出与旧清单对不上、按实测修正的数字；并补了术语约定、15 个场景的速查表、12 条开干前检查表与数字复核段。"
summary: "15 个场景的速查表 + 术语约定 + 12 条开干前检查表，再分节展开：Orca 本体、10 个插件、88 个 Skill、OpenCLI、本地模型接入、本机工具链、三条套路与旧数字对照；所有数字 2026-12-12 核对。"
tags: [orca, tools, agent, skill, workflow]
categories: [tools]
series: [tools系列]
weight: 89
series_weight: 89
hiddenFromHomePage: false
seriesNavigation: false
hiddenFromSearch: false
featuredImage: ""
featuredImagePreview: ""
---

> 2026-12 的两周里，Orca 从「一个能开终端的 IDE」用成了「工位 + 账本 + 遥控器」：agent 在各自的工作区干活，进度记在 **item**（一件要交付的事的账本）上，定时与事件交给 **automation**（按时间或事件触发的任务）。这份笔记把用得顺手的工具、插件和 Skill 沉淀成可以回查的形式，**数字都在 2026-12-12 用命令或本机状态文件核对过**；和两周前的旧清单对不上的地方，统一列在文末第 7 节。

**术语先约定**（后文直接用，不再解释）：

- **bot**：在 Orca 里长期在岗的 agent，有自己的家目录、SOUL / MEMORY 和聊天窗口。
- **worker**：为一件活临时开出来的 agent，在自己的工作区里改代码、跑命令、开 PR。
- **item**：一件要交付或要决策的事的账本条目，状态（进行中 / 等你 / 等待 / 完成）写在上面。
- **automation**：按 rrule 定时、或按事件（`--on`）触发的任务；`watch-pr`、wait 都是它的形态。
- **handoff / question**：bot 之间传活的两种消息——`handoff` 是「这活归你了」，`question` 是「问你一句」。
- **worktree**：一个 git 工作区（分支的检出）；worker 默认开在新的 worktree 里，不碰你的当前目录。
- **orchestration**：Orca 的「派活—收结果」通道；`worker-start`（开 worker）、`send`（传消息）、`reply`（回消息）都归它。

<!--more-->

---

## 一页速查

| 要办的事 | 用什么 | 入口 / 命令 | 注意点 |
|------|------|------|------|
| 把一件活交给 agent 干 | Orca bot / worker | 新开聊天 @bot；`orca orchestration worker-start --agent dsh --worktree new-child --repo <项目> --spec '...'` | 代码活给 worker，别在 bot 家目录里 clone 仓库 |
| 追一件要交付的事 | item（账本） | `orca bot item add --title ... --done-means ...`；worker 带 `--item <n>` | 状态写在 item 上，聊天里说完不算 |
| 定时 / 事件触发 | automation | `orca automations create`、`automations watch-pr`、`loop`、`automate` | 名字和 rrule 是两回事，以 rrule 为准 |
| 多个 bot 协作 / 交接 | orchestration send | `orca orchestration send --to bot:<名> --type question` / `--type handoff` | 不收回执；`handoff` 才是「这活归你」 |
| 看 agent 在干什么、花了多少 | Agent Trace / Usage Insights | 右侧栏面板 | 只统计 Claude Code / Codex（+OpenCode），Cursor 与 dsh 没数 |
| 在 Orca 里做 git / 看 PR 与 CI | Git Control（或 `gh`） | 侧栏 / 全标签页；`gh pr checks <n> -R <owner/repo>` | 连接器与 gh 是两套认证，别混 |
| 多个 agent 组队做一件事 | Ensemble | 侧栏 Ensemble 面板 | 每角色自带 CLI 与模型，先过计划审批 |
| 把已登录网站当数据源 | OpenCLI | `opencli doctor` → `opencli list` → `opencli <site> <cmd>` | 171 个站点适配器；能不能用只看 doctor |
| 做一次调研（站点 / 论文 / 榜单） | OpenCLI + `web_search` | `<site> -h -f json` 看参数 → 取结构化结果 → 结论写 item | 只信一手页面；结论别只留在聊天里 |
| 整理知识库 / 写报告 | 本笔记 §6.1 的流水线 | `00_Inbox` 收稿 → 归类 → 蒸馏 → 挂索引 → 体检 | 新笔记必须在目录索引挂一行，否则是孤儿 |
| 改库（写入 Obsidian） | Obsidian MCP / CLI | `patch_note`（小改）或 `write_note`（整篇） | MCP 的根是仓库根，路径要带 `content/posts/` |
| 接自己的模型（本机网关 / 方舟） | dsh profile | `~/.dsh/profiles/acp/cordis.patch.yml` | maxTokens、reasoningEfforts 按上游声明填 |
| 核对过期数字 / 版本 | 第 0 节「怎么复核」 | `orca --version`、`orca plugin list`、`opencli doctor` | CLI 优先，状态文件次之，拿不准标「待核实」 |
| 查历史会话 / 找「上次那句」 | `orca search` | `orca search <关键字>` | 搜 agent 会话全文，不搜 vault 文件 |
| 操作本机 GUI / 浏览器兜底 | `orca computer`、`opencli browser` | skill：`orca-computer-use`、`opencli-browser` | 能命令行就别 GUI，GUI 是兜底 |

---

## 0. 这些数字从哪来

- Orca **1.4.304**；**15 个**在册 bot（9 个跑 dsh、6 个跑 cursor）；items **75 条**（63 完成 / 11 取消 / 1 进行中）；enabled 的 automation **1 个**。
- 插件 **10 个**（7 个功能 + 3 个主题），其中 6 个 running、Bot 市场 idle。
- Skill：`orca skills installed` 列出 **122 条安装记录、88 个不同名字**（同一份 skill 在 Codex / Cursor / Orca 三处各有一份，属正常重复）；`~/.agents/skills` 下 45 个。
- OpenCLI **2.1.0**：**171 个站点适配器 / 1293 条命令**，daemon 在跑，Chrome 扩展 1.0.28 已连接。
- dsh 的 ACP profile 里 **23 个模型**（6 个 `(NewAPI)` + 17 个 `(Ark)`），默认 `deepseek-account / deepseek-flash / high`。

核对手法：能用 CLI 就用 `orca plugin list`、`orca bot list`、`orca skills installed`、`opencli doctor`；CLI 进不去时（见下面「坑 1」）直接读 `~/.config/orca/plugins/plugins.lock.json`、`~/.config/orca/bot-items.sqlite`、`~/.dsh/profiles/acp/cordis.patch.yml` 这些本机状态文件——比背数字可靠。

### 怎么复核 / 什么时候该更新

- **复核入口按代价排序**：CLI → 本机状态文件 → 问人。命令：`orca --version`、`orca plugin list`、`orca skills installed`、`orca bot list`、`opencli --version`、`opencli doctor`、`opencli --help`（末尾一行就是站点数）。
- **CLI 覆盖不到的**：模型数读 `~/.dsh/profiles/acp/cordis.patch.yml`；items 与插件状态读 `~/.config/orca/*.sqlite`、`plugins.lock.json`。
- **什么时候该更新**：Orca 升级后、插件装 / 卸 / 更新后、加减模型后、OpenCLI 大版本后。本文所有数字的核对日统一是 **2026-12-12**；看到日期对不上，先复核再引用。

---

## 1. Orca 本体：工位、账本、遥控器

### 1.1 bot：按活儿选 agent

| 房间 | bot | agent |
|------|------|------|
| 学习室（6） | 学习组长、知识侦察员、论文助手、理论导师、实验与质疑员、知识馆员 | 5 × dsh + 论文助手 cursor |
| 家谱工作室（4） | 工作室长、识读员、校勘员、结构化员 | dsh ×4 |
| 其他（5） | haha、hrc管理员、hrc PR评审员、提示词专家、助理1号 | cursor ×5 |

选 agent 的经验：跑命令、读文件、长流程多用 **dsh**（DeepSeek Harness）；要 IDE 集成、编辑器上下文的多用 **cursor**。名字和 agent 类型随时能改，上表是 2026-12-12 的快照。

**何时用**：一件活超过「一句话问答」、需要留下可回查的结论。

**怎么用**：`orca bot list` 看谁在；跨 bot 派活用 `orca orchestration send --to bot:<名> --type question|handoff`，`handoff` 表示「这活归你了」，`question` 表示「问你一句」；找聊天用 `orca bot chats`。

**坑**：bot 之间互回「收到」「。」会连环唤醒（本机跑过约 25 轮，主人两次叫停）。只在有提问、要决策、要交付时发言，状态写自己的 item 就够了。

### 1.2 worker：真正动代码的那一层

**何时用**：改代码、跑测试、开 PR、长任务。

**怎么用**：`orca orchestration worker-start --worktree new-child --repo <项目> --agent dsh --spec '...'`；在已有工作区里接着干就 `--worktree <选择器>` 且不带 `--repo`；`--item <n>` 把 worker 挂到账本上。

**坑**：

- worker 开出来的 PR 由 worker 自己负责到「能合」；不管它就会烂尾。
- 一个工作区只挂一个活；别为了快在同一分支再开一个。
- worker 是跑完才汇报，中间没有进度推送；要盯就自己加一条 `watch-pr` 的 wait。

### 1.3 item：给未来的自己留账本

**何时用**：需要主人拍板、会跨天、可能要别人接手的事。

**怎么用**：

```
orca bot item add --title '...' --done-means '...'
orca bot item set <n> --status needs-you --comment '...' --ask '...' --option '...'
orca bot item done <n>
```

**坑**：

- `orca bot item list` 默认只看当前聊天，查全部要加 `--all`。
- 标题写人话（「补 Cursor/DSH 用量插件」而不是「item 24」），三个月后还看得懂。
- 结论留在 item 的评论里，别只改状态：状态不投递，别人只有读 item 才知道。

### 1.4 automation：定时与事件

**何时用**：重复检查、盯 PR、等某件事发生。

**怎么用**：`orca automations create --bot <名> --name '...' --prompt '...'`；盯 PR 用 `automations watch-pr <owner/repo#n>`；周期性重复用 `loop`。

**本机现状（2026-12-12 核对）**：全机只有 1 个启用的 automation——「每日维护检查 09:15」，agent 是 cursor，结果回 chat，下一次 2026-12-13 09:15。

**坑**：

- **名字不是调度**。这个 automation 的 rrule 是 `15 9 * * *`，即每天 09:15，不是每小时；`orca automations list` 会直接显示 `Daily at 9:15 AM`。名字与频率不符时以 rrule 为准。
- 事件触发（`--on`）比轮询省心，但用之前先 `orca automations trigger-options --bot <名>` 看哪些事件真的可用。
- 一个请求一个 automation，让它在运行时自己读需要的东西；不要串成几条互相喂数据。

### 1.5 终端、标签、工作区、搜索

**何时用**：要跑一条本机命令、并行开几个终端、看谁在哪个工作区、找「上次那句结论是在哪说的」。

**怎么用**：

- `orca terminal`：在 Orca 托管的终端里跑命令并读回结果。
- `orca tab`：管标签页（含内嵌浏览器标签）。
- `orca worktree ps`：看谁在哪个工作区干什么，`--since 7d` 看最近一周。
- `orca search`：搜历史会话。

**坑**：`orca search` 搜的是本机 agent 会话全文（`--scope conversation` 只看对话轮次），不搜 vault 文件内容；`worktree ps` 的一页可能只覆盖部分 host，末尾 `scope:` 行会写明哪些没覆盖，别把空结果当「没有」；终端输出要显式读回，「已执行」不等于「已成功」。

### 坑 1：bot 的 bash 在沙箱里，`orca` 命令会假死

这是这次写作最浪费时间的一条。bot 的 bash 跑在 bwrap 沙箱里：

```
bwrap --ro-bind / / --dev /dev --unshare-pid --proc /proc --tmpfs /tmp --bind <bot 家目录> ...
```

两个后果：

- `/tmp` 是空的 tmpfs，而 Orca 的 CLI 是 `~/.config/orca/linux-orca-cli-shim/orca` 这个 15 行脚本：它用 `stat` 校验 `/tmp/.mount_orca-*/resources/bin/orca-ide` 的挂载身份，看不到就报
  `Orca CLI is unavailable; reopen Orca or register the CLI again.`
  —— 不是 Orca 坏了，也不是版本升级，是沙箱把 `/tmp` 遮住了。
- `--unshare-pid` 让本机进程不可见：`pgrep`、`ps` 之类在沙箱里看不到宿主的进程，靠「发现本机进程」工作的工具会误报「没在跑」。

三种解法，按代价排序：

1. 只是读：直接读状态文件（`~/.config/orca/*.json`、`*.sqlite`、`~/.dsh/**`），别为看一个数字去提权。
2. 必须用 CLI：把命令放到沙箱外执行（本机终端，或带 `danger-full-access` 的一次性重试），并在事后说明为什么需要。
3. 要给主人的界面操作：`orca computer` / skill `orca-computer-use`，别自己在沙箱里模拟点击。

附带教训：**报错信息经常指向错误的方向**。先确认自己站在哪个沙箱里，再看工具。

### 开干前检查表（12 条，可勾选）

- [ ] 这件活该交给谁？问答级自己答；改代码开 worker，别在 bot 家目录里动仓库。
- [ ] 有 item 吗？`--done-means` 写清「什么算完成」了吗？
- [ ] 一次请求只建一个 automation；rrule 和名字对过了吗？
- [ ] 要用的 CLI 现在能跑吗？（`orca` 在 bot 沙箱里会假死，见坑 1）
- [ ] 只是「读」的需求？先读状态文件，别为看一眼就提权。
- [ ] 要改库？只动目标文件 + 必要索引，别的文件没碰。
- [ ] 数字带核对日吗？和旧结论冲突时以实测为准。
- [ ] 新笔记挂索引了吗？双链文字 = frontmatter `title`。
- [ ] description / summary 和改后正文还对得上吗？
- [ ] 正文里有没有混进密钥、token、内网口令？
- [ ] 拿不准的写进「待核实」了吗？
- [ ] 发出去的消息有人看吗？（别发「收到」「。」这类空回执）

---

## 2. 插件：7 个功能 + 3 个主题

`orca plugin list` 实测（2026-12-12）：

| 插件 | 版本 | 状态 | 一句话 |
|------|------|------|------|
| Agent Trace | 0.3.0 | running | agent / 子 agent 运行树：状态、模型、token、估算成本、时长、消息时序图、事件日志；只读、本地、不联网 |
| Usage Insights | 1.2.1 | running | 按天 / 项目 / 模型 / 机器看 token 与成本，Breakdown 到文件或命令 |
| Git Control | 0.16.0 | running | Orca 内的 Git 客户端：提交图、合并冲突并排解决、交互式 rebase、stash、worktree；GitHub / GitLab / Bitbucket 的 MR/PR 与 CI；多仓库总览 |
| Ensemble | 0.5.17 | running | 多 agent 组队：lead 接单、任务板、计划审批、消息与文件认领；每个角色自带 CLI 与模型 |
| Agent Report Umlando | 0.1.4 | running | agent 工作日志：按项目 / 分支 / 小时看每个会话改了什么，带日历、时间线、筛选 |
| Activity Monitor | 1.0.0 | running | 侧栏实时 CPU / 内存 / 网络 / 磁盘 / GPU / 进程，带健康条预警 |
| Bot 市场 | 1.0.6 | idle | 侧栏浏览 / 筛选 Bot 市场，一键复制安装指引 |
| GitHub Themes、VS Code Default Themes、Ayu | 1.0.0 ×3 | idle | 纯主题，装了就多几套配色 |

### 何时用

- 想弄清「刚才那几个 agent 到底干了什么」→ Agent Trace。
- 想知道「这个月钱花在哪个项目、哪个文件」→ Usage Insights。
- 不想离开 Orca 切 Git 客户端 → Git Control。
- 一件事需要 3 个以上角色分工、还要审批计划 → Ensemble。
- 事后写日报、复盘「哪天哪个分支改了什么」→ Umlando。

### 怎么用

1. 打开面板：Agent Trace / Usage Insights / Umlando 在右侧栏，Activity Monitor 在状态栏（健康条变红先看内存）。
2. 核对状态：`orca plugin list`（或读 `plugins.lock.json`），确认插件是 running 而不是 idle。
3. token 或成本显示 0 时先看口径：这个 agent 的 CLI 是不是 Claude Code / Codex / OpenCode；不是就别修面板。

### 坑

- **两套用量插件的口径都很窄**：Usage Insights 只解析 Claude Code / Codex / OpenCode 的本地 transcript；Agent Trace 更窄（Claude Code / Codex），但「任何 Orca 跑的 agent」都能看到状态与工具调用。所以 Cursor 和 dsh 的 token、成本一直是 0——不是没跑，是不在统计口径里。
- 这件事讨论过并拍过板：要不要补装覆盖 Cursor / DSH 的用量插件，结论是**先不装**。之后再看到 0，不要当 bug 报。
- 插件目录别手改：`~/.config/orca/plugins/<pluginKey>/` 下是内容哈希快照，改 `current` 指向的文件会被下次更新覆盖。要改行为改配置，不改插件本体。
- 版本核对：`orca plugin list` 一行一个最省事；没有 CLI 时看 `~/.config/orca/plugins/plugins.lock.json`（安装记录 + 来源仓库）和各插件目录的 `orca-plugin.json`（名字 / 版本 / 能力声明）。
- 面板空白或全是 0 时，先怀疑口径（CLI 来源），再怀疑插件坏了——本次实测就是口径问题，不是故障。

---

## 3. OpenCLI：把 171 个网站变成 CLI

### 何时用

要拿某个站点的公开数据、榜单或搜索结果，又不想写爬虫；或者需要在本机已登录的 Chrome 里操作页面。

### 怎么用（三件套）

2.1.0 版，配套 Chrome 扩展 1.0.28。2026-12-12 实测：**171 个站点适配器、1293 条命令**，daemon 在跑，扩展已连接。

| 命令 | 用途 |
|------|------|
| `opencli doctor` | 查 daemon 与扩展的连接：`daemonRunning`、`extensionConnected`、`extensionVersion` |
| `opencli list [query]` | 找命令；`--site <站点>` 只看一个站，`-f json` 拿结构化结果，`--help` 看参数 |
| `opencli <site> <cmd> -h -f json` | 看某个命令的完整参数 |
| `opencli browser ...` | 没有适配器、或需要登录态操作页面时的兜底：open / click / fill / extract / screenshot / network / tab |

### 示例

```
opencli doctor
opencli list --site github-trending
opencli github-trending repos --language python --since weekly --limit 10
opencli bilibili comments -h -f json
opencli browser open https://example.com --session watch
```

已适配的常用站点（都在 `opencli --help` 的站点清单里）：`github-trending`、`zhihu`、`bilibili`、`xiaohongshu`、`douyin`、`jike`、`arxiv`、`google-scholar`、`hf`、`hackernews`、`github`、`gitee`、`youtube`、`xueqiu`。

### 配套 Skill

- `opencli-usage`：怎么发现和调用——先 `opencli list`，再 `<site> -h`。
- `opencli-browser`：驱动 Chrome 看页面、点、取 API 证据、管标签。
- `opencli-adapter-author`：给 OpenCLI 写新适配器。
- `opencli-autofix`：命令挂了时收集 trace、改适配器、重试、提 issue。
- `smart-search`：中文场景的路由层，先判站点，再落 `opencli <site>` 命令。

### 坑

- **公众号热文没有适配器**。`opencli list wxrank` 返回 0 条，公开站点清单里也没有微信系站点；想看一眼榜单只能 `opencli browser` 打开榜单页再 extract。而且没有官方全网接口。这个需求讨论过，结论是**先不做**（既不接 Composio / Just One API，也不上新榜）。
- **别用 Chrome 商店页判断能不能用**。商店页显示的安装状态和本机实际加载的扩展不是一回事，只信 `opencli doctor` 的 `daemonRunning` + `extensionConnected`。
- 适配器坏了先走 `opencli-autofix` 的流程（留 trace、修、验证、提 issue），不要手改已安装的 dist。
- 需要登录态的站点先 `opencli <site> login`，它复用本机 Chrome 的登录，不用把密码交给脚本。

---

## 4. 模型接入：dsh + 本机 New API + 火山方舟

### 何时用

要给 Orca 换模型、接新上游（本机网关 / 火山方舟），或聊天框里不出现推理档位选择器。

### 结构

Orca 里 bot 用哪个模型、有哪些推理档位，来自 dsh 的 ACP profile：

```
~/.dsh/profiles/acp/cordis.patch.yml
```

- 三条路由：`deepseek-account`（登录账号，默认）、`deepseek-official`（`DEEPSEEK_API_KEY` 直连 api.deepseek.com）、`newapi`（本机 New API 网关 `http://127.0.0.1:3000/v1`，`api: openai-completions`）。
- 模型清单挂在 `llm-pi-ai.config.providers.newapi.models` 下，**当前 23 个**：6 个 `(NewAPI)` 标签 + 17 个 `(Ark)` 标签（火山方舟）。同一个模型 id 在不同来源会重名，所以用名字后缀区分来源。
- 默认仍是 `deepseek-account / deepseek-flash / reasoningEffort: high`；换默认要同时改 `agent-default-model` **和** `acp` 两处。
- 密钥只出现在环境变量名里：`apiKeyEnv: NEWAPI_API_KEY`，值在 `~/.dsh/.env` / `.credentials.yaml`。**笔记里不抄值**。

### 怎么用（加一个新模型）

1. 在 `providers.newapi.models` 加一项：`id`、`name`（带来源后缀）、`input`、`contextWindow`、`maxTokens`；需要推理档位再加 `reasoningEfforts`。
2. `reasoningEfforts` 的 key 是选择器上显示的名字，value 是真正发给上游的值（`"off": none`，不是 `off`）。
3. 改完先备份/留版本：目录里已有若干 `cordis.patch.yml.bak-*`，改坏了直接回滚。
4. 在 Orca 里给每个新模型各启动一次，模型目录缓存才会登记它的档位。

### 坑（都是实测）

- **maxTokens 必须按上游声明，不能照抄上下文窗口**。本机配置里：`Doubao-Seed-Character-*` 是 32768，`Kimi-K3.1-Pro (Ark)` 是 131072，`DeepSeek-V4.1-Flash-*` 是 393216。填大了要么直接 400，要么压缩时没有预算。
- **推理档位要「声明 + 登记」两遍**：provider 的 `models[].reasoningEfforts` 决定「有哪些档」，Orca 的模型目录缓存（`~/.config/orca/agent-model-catalog.db` 里 `dsh` 那一行）决定「聊天框显不显示」。只改配置文件、没在 Orca 里启动过，就不会出现档位选择器。现在 23 个模型在目录里都带 `efforts`，说明都逐个启动过了。
- 目录缓存是压缩存储的（`z1:` + base64 + zstd），想核对就解出来看，别猜。
- 改默认路由只改一处，会出现「新聊天一个模型、worker 另一个模型」。

---

## 5. 本机工具链：各管一段

### 何时用

要动 GitHub、要往库里写、要查外网或历史会话——这三件事各有各的正门，混用会白忙。

### 怎么用

按用途走下面四条线，每条带一条可复制的命令。

#### gh：GitHub 的正门

- `/usr/bin/gh`，2.107.0，账号 `steven-yl`，scope：`gist`、`read:org`、`repo`、`workflow`。
- **Orca 的 GitHub 连接器与 gh 是两套认证**。连接器显示 Not signed in 时先 `gh auth status`：本机 gh 正常的话，`gh issue view`、`gh pr view`、`gh pr checks` 这些读操作照样能做，不用急着重连。
- 常用两条：`gh pr view <n> -R <owner/repo> --json state,mergeable,statusCheckRollup`；`gh pr checks <n> -R <owner/repo>`。看 Issue 用 `gh issue view <n> -R <owner/repo>`。
- 写操作（评论、改标签）在「被唤醒的地方」只用 Orca 的回复通道，避免同一件事回两遍。

#### Obsidian：CLI 与 MCP 两条路

- vault 注册名 `mywebsite`，路径 `/home/robot/workspace/mycode/mywebsite`（见 `~/.config/obsidian/obsidian.json`）。
- CLI：`obsidian vault=mywebsite create path=...` / `append`，经 Obsidian 进程写入。**它要求本机 Obsidian 能被发现**：本次写作时它一直报 `unable to find Obsidian`，所以别把它当默认路径。
- MCP：本机挂了 `obsidian` MCP（`read_note` / `write_note` / `patch_note` / `update_frontmatter` / `search_notes` / `list_directory` 等）。**它的根目录是仓库根，不是 vault 根**——写 `30_Resources/...` 会报 File not found，要写 `content/posts/30_Resources/...`。
- 常用操作：`patch_note(path="content/posts/30_Resources/...", oldString="...", newString="...")`，只改一处就够，别整篇覆盖。

#### 检索：按范围分层

- 站内 / 社交 / 榜单：`opencli <site>`（171 个适配器）。
- 外网通用：`web_search` + `web_fetch`（只信一手页面）。
- 「自己说过什么」：`orca search`（历史会话）。
- 库内知识：Obsidian 双链 + 目录索引——`[[笔记名]]` 能跳，索引能把「新笔记没人链」的孤儿捞出来。

#### 公众号热文：结论是「先不做」

没有官方全网接口。可选路径只有两条：Composio + Just One API 偶尔看榜，或新榜等数据服务持续入库。拍板结果是**先不做**，以后要查再说。

### 坑

最常踩的三个：

- bot 的 bash 对 vault 只读：写库要么走 Obsidian MCP，要么用一次 `danger-full-access` 提权并说明理由。
- Obsidian MCP 的根是仓库根，不是 vault 根：路径要带 `content/posts/`，否则报 File not found。
- `write_note` 的覆盖模式会丢 frontmatter：小改用 `patch_note`，整篇重写后要 `update_frontmatter` 补回。

---

## 6. 三条能直接复用的套路

**何时用**：这三条是会反复出现的工作流——整理知识库、做调研、跟踪交付。每次照抄步骤，比现场想快。

**怎么用**：见 6.1–6.3，每条都是可执行清单。

**坑**：

- 整篇重写导致 frontmatter 丢失：改单点用 `patch_note`，写整篇后必查 frontmatter。
- worker 开了 PR 就没人管：加一条 `watch-pr` 的 wait，或在 spec 里写死「你负责到能合」。
- 调研结论只留在聊天里：写进 item 的评论，否则三个月后找不到。

### 6.1 知识库整理（本笔记就是这条流水线的产物）

1. 草稿统一投 `00_Inbox`，不进正式分区。
2. 归类：Projects（有交付）/ Areas（长期领域）/ Resources（素材与教程）/ Archives（过期）。
3. 蒸馏：把草稿里的结论写成永久笔记（公式、命令、判断都写死），原稿归档。
4. 挂链：新笔记必须在所在目录索引挂一行，再回链相关笔记；否则图谱里就是孤儿。
5. 体检：孤儿笔记、死链、重复标题、空 TODO。

### 6.2 热点 / 选型调研

1. `opencli list` 找站点 → `<site> -h -f json` 看参数 → 拿结构化结果。
2. 缺的补 `web_search`，只信一手页面。
3. 结论落到 item 的评论里，别散在聊天。

### 6.3 交付跟踪

1. 一个交付一个 item，`--done-means` 写清「什么算完成」。
2. worker 带 `--item` 启动；PR 由 worker 负责到能合。
3. 需要自己盯 PR 时才加 `watch-pr` 的 wait，并在提示里写清「尝试 1/2」的次数，别无限重试。

---

## 7. 没核实 / 要修正的旧数字

对照两周前的清单，下面几条对不上，本文按实测写：

| 旧说法 | 实测 | 处理 |
|------|------|------|
| Orca 1.4.291 | 1.4.304 | 已改 |
| 学习室 5 员 | 6 员（学习组长、知识侦察员、论文助手、理论导师、实验与质疑员、知识馆员） | 已改 |
| 学习室 + 家谱 = 9 个 bot | 全机 15 个（另含 haha、hrc管理员、hrc PR评审员、提示词专家、助理1号） | 已补全 |
| NewAPI 模型 7 个 | 6 个 `(NewAPI)` + 17 个 `(Ark)`，共 23 个 | 已改 |
| 插件「7 个非主题」都在跑 | 6 个 running，Bot 市场 idle | 已区分 |
| Chrome 扩展「商店版 ID 与开发者版 ID 不同」 | 两个 ID 无法在本机核实 | **已删具体 ID**，只保留「以 doctor 为准」的结论 |
| Skill 45 个 | `~/.agents/skills` 45 个；`orca skills installed` 88 个不同名字 / 122 条记录 | 已分开写 |
| 「每小时维护检查」 | rrule 是每天 09:15 | 已确认：保持每天 09:15，名字改为「每日维护检查 09:15」 |

---

## 相关笔记

- [[大模型 API 平台速查]] — 上游平台的注册与 Key 页；本文只讲接进 Orca 之后的部分。
- [[Cursor 的使用技巧]] — Cursor 侧的 Chat / Rules / Skills / Hooks / MCP。
- [[Cursor 插件使用指南]] / [[Cursor 插件市场介绍]] — Cursor 的插件体系与市场清单。
- [[Prompt 汇总与记录]] — 跟 agent 说话的模板，可与本文的「怎么用」对照。
- [[文档优化提示词模板]] — 本文这次改版用的提示词，附 4 步复用说明，可直接套到别的笔记上。
- [[OpenClaw 安装文件与目录结构总览]] — 另一套 agent 环境的目录结构，可对照看。
- [[00-tools系列索引]] — 本目录索引。

> 写作范围：只整理工具与用法，不含任何密钥、token、内网口令；配置只写文件路径与字段名。
