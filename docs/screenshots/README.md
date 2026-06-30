# 截图与可视化（Round 7 收尾占位）

本目录是 Round 7 任务 38 的产物之一：项目发布前的**大屏与审计导出包截图占位**。

| 文件 | 内容 |
|------|------|
| `dashboard.svg` | 翻拍员工作大屏：实时统计（pass/warn/fail/unknown）+ 最近 20 张时间线 + 缺陷分布柱状图 + 最近一次翻拍 5 维评分详情。SVG 矢量、与 web/index.html + static/app.js 渲染口径一致 |
| `audit-package.svg` | 飞检/司法取证导出包结构：Merkle 根 + 规则版本 + 批次统计 + ZIP 文件树 + audit.jsonld 摘录 + audit.pdf 第一页 mock |

## 为何用 SVG 占位而非位图截图

- 纯文本、可在 PR diff 中逐字符审查；与仓库「**完整可用 / 可核对**」原则一致
- 不依赖外网、无二进制 blob 难审；不进入 git history 的不可读体
- 真实部署时替换为实拍截图即可（README.md「30 秒演示故事线」段落已留出图位）

## 触发复现

- 大屏：启动 FastAPI + 大屏后访问 `http://127.0.0.1:7788/`
- 审计包：触发 `POST /api/v1/export` 后落地 `data/exports/<audit_id>.zip`

详见 README.md §9.9 大屏、§9.10 审计包相关章节。