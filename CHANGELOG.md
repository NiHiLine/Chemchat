# ChemChat 更新日志（Changelog）

## v1.0.0

ChemChat 1.0 首个正式里程碑版本，已完成 **ChemDraw 23.1.1 64-bit**（Windows）实机验证与 **328 项**无头自动化单元测试。

### 核心能力
- **化合物网格绘制与立体化学校验**：支持 DeepSeek / 本地 OpenAI 兼容模型（Ollama / vLLM / LM Studio）规划、PubChem 查询、RDKit 2D 构象排版、手性中心 CIP 回检与实时插入/离线 `.cdxml` 自动降级。
- **规范化单步与多步化学反应式**：支持单步/连续多步串联去重、5 种反应箭头（单向、可逆、共振、虚线、逆合成）、分层试剂/条件/收率标注及超宽自动折行。
- **一键期刊样式规范化**：内置 `ACS 1996`、`RSC`、`Wiley`、`Nature` 预设（支持 `%APPDATA%\ChemChat\styles.json` 扩展），支持选区/全画布原地键长缩放、化学式上下标与行对齐。
- **底物拓展表批量生成**：支持基于 ChemDraw 选区母核或 SMILES 替换 `R`/`R1`/`R2`/`X`/`Ar`/`*` 及卤素端基，内置常见取代基缩写库、自动编号（`3a–3z` / `3aa…`）、收率/ee 标注与 Pages/Poster 双模式扩页。
- **化学合理性自检与安全修复**：支持价键异常、拓扑残留、标签拼写与视觉重叠四大检查规则集（含金属配合物/季铵盐等白名单）及确定性安全项一键修复。
- **SI 理化性质一键标注**：自动计算 Hill 分子式、MW、Exact Mass、HRMS 加合离子（计入电子质量修正）与可选 IUPAC 名称，防重原地更新并导出 Word/LaTeX 兼容 Markdown 汇总表。
- **多源化学格式双向打通**：支持 SMILES / InChI / CSV / TSV 批量导入（逐行报错）、英文 Experimental Section 实验段落抽取为反应式，以及 Canonical Isomeric SMILES / InChI / InChIKey / IUPAC / SVG / PNG / 3D 构象（MOL / SDF / XYZ）导出。
- **催化循环与反应机理模板**：支持 3–8 节点（及 `>8` 自动扩径）顺/逆时针环形布局、节点级自适应 Trim Angle、外切支路箭头与有机金属配合物混排。
- **对话式局部微调与多步历史控制**：支持富选区采集、质心锚定替换片段（非目标零位移）、原地修改文本上下标、多锚点缩放反应箭头、无选区多候选反问确认，以及自然语言/快捷键多步 Undo/Redo（20 步快照栈）与操作历史查看。
- **安全与隔离**：Windows DPAPI 本地加密保存 API Key；支持 `.venv` 隔离运行与操作前自动备份。
