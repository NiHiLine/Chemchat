# Real ChemDraw Sample Fixtures

本目录用于存放从真实桌面版 **ChemDraw（如 23.1.1 64-bit）** 导出的脱敏 `.cdxml` 样本，供后续 DOM 解析、样式规范化、化学自检与 SI 性质标注的离线回归测试使用。

## 放入规范
1. **必须脱敏**：仅放置公开示范结构或已去除项目/课题组敏感信息的通用分子与反应式，严禁提交保密化合物或内部实验数据。
2. **保留原始结构**：尽量保留 ChemDraw 原生导出的 `<?xml ...?>`、`<!DOCTYPE ...>`、`<fonttable>`、`<colortable>`、`<objecttag>` 及属性，不要手工精简根节点。
3. **建议命名**：`<scenario>_chemdraw23.cdxml`（例如 `reaction_multistep_chemdraw23.cdxml`、`superatom_nickname_chemdraw23.cdxml`、`linter_edge_cases_chemdraw23.cdxml`）。
