---
cssclass: dashboard
draft: true
hiddenFromHomePage: true
hiddenFromSearch: true
---

> [!note]+ 概览
>
> ```dataview
> TABLE WITHOUT ID
>   分区,
>   length(rows) AS 数量
> FROM ""
> WHERE file.ext = "md"
>   AND (contains(file.folder, "00_Inbox") OR contains(file.folder, "10_Projects") OR contains(file.folder, "20_Areas") OR contains(file.folder, "30_Resources"))
>   AND !contains(file.path, "Excalidraw")
>   AND !contains(file.name, "00-")
>   AND file.name != "HomePage"
>   AND file.name != "模板"
> GROUP BY choice(
>   contains(file.folder, "00_Inbox"), "📥 Inbox",
>   choice(contains(file.folder, "10_Projects"), "🚀 Projects",
>   choice(contains(file.folder, "20_Areas"), "🧩 Areas", "📚 Resources"))
> ) AS 分区
> SORT 分区 ASC
> ```

<div class="dash-columns dash-tri">

> [!todo]+ Inbox
>
> ```dataview
> LIST
> FROM ""
> WHERE file.ext = "md"
>   AND contains(file.folder, "00_Inbox")
>   AND file.name != "HomePage"
> SORT file.mtime DESC
> LIMIT 5
> ```

> [!warning]+ Todo
>
> ```dataview
> LIST
> FROM ""
> WHERE file.ext = "md"
>   AND contains(file.tags, "todo")
>   AND !contains(file.name, "00-")
>   AND file.name != "HomePage"
> SORT file.mtime DESC
> LIMIT 5
> ```

> [!failure]+ Draft
>
> ```dataview
> LIST
> FROM ""
> WHERE file.ext = "md"
>   AND contains(file.tags, "draft")
>   AND file.name != "HomePage"
> SORT file.mtime DESC
> LIMIT 5
> ```

</div>

<div class="dash-columns">

> [!example]+ 最近编辑
>
> ```dataview
> TABLE WITHOUT ID
>   choice(contains(file.folder, "20_Areas"), "🧩", choice(contains(file.folder, "30_Resources"), "📚", choice(contains(file.folder, "00_Inbox"), "📥", "🚀"))) AS " ",
>   link(file.name) AS 笔记,
>   dateformat(file.mtime, "MM-dd") AS 日期
> FROM ""
> WHERE file.ext = "md"
>   AND (contains(file.folder, "00_Inbox") OR contains(file.folder, "10_Projects") OR contains(file.folder, "20_Areas") OR contains(file.folder, "30_Resources"))
>   AND !contains(file.folder, "40_Archives")
>   AND !contains(file.folder, "50_Templates")
>   AND !contains(file.path, "Excalidraw")
>   AND !contains(file.name, "00-")
>   AND file.name != "HomePage"
>   AND file.name != "模板"
>   AND file.name != "Obsidian 笔记系统方案"
> SORT file.mtime DESC
> LIMIT 6
> ```

> [!question]+ 孤立笔记
>
> ```dataview
> LIST
> FROM ""
> WHERE file.ext = "md"
>   AND (contains(file.folder, "00_Inbox") OR contains(file.folder, "10_Projects") OR contains(file.folder, "20_Areas") OR contains(file.folder, "30_Resources"))
>   AND length(file.inlinks) = 0
>   AND length(file.outlinks) = 0
>   AND file.name != "HomePage"
>   AND !contains(file.name, "00-")
>   AND file.name != "模板"
> SORT file.mtime DESC
> LIMIT 6
> ```

</div>

> [!abstract]+ 导航
>
> | 分区 | 入口 |
> |:--|:--|
> | **总览** | [[00-知识库总览\|知识库总览]]（全部系列索引收口） |
> | Inbox | 待跟进默认存放地，一律 draft（现 10 篇）：人性教程、技能栈备忘、待读×2、学习记录×3、调研简报/×3 |
> | 待读 | [[待读链接整理\|待读主清单]] · 原始堆 [[待读链接]]（均在 Inbox，draft） |
> | RL FAQ | [[20_Areas/rl/RL常见问题问答\|RL 常见问题问答]]（原 Inbox question） |
> | Projects | [[10_Projects/how-to-doit/00-DoIt系列索引\|DoIt 博客]] · [[10_Projects/how-to-doit/如何在 DoIt 中编写文章\|写文章]] |
> | Templates | [[50_Templates/模板\|笔记模板]] |
> | Archives | [[40_Archives/others/00-others系列索引\|归档]] |
> | 参考 | [[Obsidian 笔记系统方案\|Obsidian 方案]] |
>
> **Areas** · [[20_Areas/diffusion-flow/00-diffusion-flow系列索引\|diffusion]] · [[20_Areas/pytorch/00-PyTorch实践指南系列索引\|PyTorch]] · [[20_Areas/deep-learning/00-深度学习系列索引\|深度学习]] · [[20_Areas/rl/00-RL系列索引\|RL]] · [[20_Areas/robots/00-robots系列索引\|robots]] · [[20_Areas/math/00-math系列索引\|math]] · [[20_Areas/think/00-思维工具系列索引\|think]]
>
> **Resources** · [[30_Resources/docs-CS492D/00-CS492D系列索引\|CS492D]] · [[30_Resources/ai-tools/00-tools系列索引\|tools]] · [[30_Resources/papers/00-papers系列索引\|papers]] · [[30_Resources/diffusion-flow-tutorial/00-diffusion-flow-tutorial系列索引\|tutorial]] · [[30_Resources/docs-torchcode/00-TorchCode 技术文档索引\|TorchCode]] · [[30_Resources/docs-smalldiffusion/00-smalldiffusion 技术文档索引\|smalldiffusion]] · [[30_Resources/docs-Analytic-Diffusion-Studio/00-Analytic Diffusion Studio — 技术文档索引\|ADS]]

> [!info|no-icon]-
> [diffusion/flow](obsidian://search?q=tag:%23diffusion%2Fflow) · [PyTorch](obsidian://search?q=tag:%23PyTorch) · [tools](obsidian://search?q=tag:%23tools) · [todo](obsidian://search?q=tag:%23todo) · [draft](obsidian://search?q=tag:%23draft)
