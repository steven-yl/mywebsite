# mywebsite

[在线站点](https://steven-yl.github.io/mywebsite/)，基于 Hugo 和 DoIt 主题，默认语言为简体中文。

## 环境要求

- Hugo Extended `0.157.0`（与当前 GitHub Actions 工作流保持一致）。
- Dart Sass；站点构建工作流会安装它。
- DoIt 主题。CI 会递归检出 Git 子模块；若本地主题未检出，请先检查仓库的子模块配置与状态。

## 本地预览

```bash
hugo server
```

默认访问 `http://localhost:1313`。草稿文章也要预览时：

```bash
hugo server --buildDrafts
```

如需检查 production 环境配置：

```bash
hugo server --environment production
```

## 构建

```bash
hugo --environment production --minify
```

默认生成到 `public/`。构建会写入该输出目录；检查并保留其中需要的内容。Hugo 的 `--cleanDestinationDir` 会清理目标目录中不再由站点生成的文件，只有确认这些文件可以清理时才使用。

## 新建文章

```bash
hugo new posts/00_Inbox/文章名.md
```

命令会使用 `archetypes/default.md` 生成文章骨架。新文章默认是草稿；补齐标题、摘要、标签等元数据后再决定是否发布。个人知识库收件箱位于 `content/posts/00_Inbox/`。

## 仓库目录

- `config/_default/`：Hugo 默认配置及中英文站点配置。
- `content/`：站点页面和文章。
- `archetypes/`：新内容模板。
- `assets/`、`static/`：参与处理的资源和直接复制到站点的静态文件。
- `themes/DoIt/`：DoIt 主题（由 Git 子模块提供）。
- `.github/workflows/hugo.yml`：站点构建与 GitHub Pages 部署工作流。

## 发布

当前工作流会在推送到 `master` 分支时构建并部署，也支持在 GitHub Actions 中手动触发。只有在明确准备发布时才触发该流程；本地预览和构建不会发布网站。
