# ChemChat — 产品路线图与技术方案设计（ISSUE-001 ~ ISSUE-008）

> **当前基线**：`main` 分支（已合入 `ISSUE-002` 一键期刊样式规范化 `8a51742` 与 `ISSUE-001` 多步反应式生成 `6d4ca1e`，**236 / 236 项无头单元测试 100% 通过**；已在本机 **ChemDraw 23.1.1 64-bit** 实测验证）。  
> **当前进度**：`ISSUE-001`、`ISSUE-002` 已完成（**`DONE`**）；`ISSUE-003` 为 **`NEXT / TODO`**；`ISSUE-004` ~ `ISSUE-008` 处于 **`TODO (0%)`** 状态。  
> **下一阶段起点**：请**开启全新对话**，从最新 `main` 切出特性分支 `feat/issue-003-substrate-scope`，按 `T3.1 → T3.4` 启动 `ISSUE-003`（禁止在同一对话内继续开发下一个 Issue）。  
> **迭代协作规范（适用于 `ISSUE-001` ~ `ISSUE-008`）**：
> - **一 Issue 一分支一对话**：`ISSUE-001` 到 `ISSUE-008` 严格实行“单个独立对话仅负责 1 个 Issue”。
> - **标准闭环流程**：冷启动核对 `main` 基线 → 切出 `feat/issue-00X-...` 分支 → 输出计划待确认 → 编码与补齐回归测试 → 经用户验收后合入 `main` → **同步更新项目根目录 `README.md`**（补充本 Issue 新增功能、典型对话指令示例、新增配置项及依赖/使用说明；保持面向最终用户简洁清晰，内部架构细节、commit 记录与开发坑点仅写入 `docs/AI_HANDOFF.md` 与 `docs/roadmap_and_plan.md`，不混入 `README.md`）→ 更新 `docs/roadmap_and_plan.md` 与 `docs/AI_HANDOFF.md` 并提交 `docs:` commit → 立即结束当前任务，明确提示用户开启新对话接手下一个 Issue，禁止在同一对话内继续开发下一个 Issue。

---

## 0. 全局工程约束与已确认设计决策（强制执行）

### 0.1 四项全局工程约束
1. **一 Issue 一分支一对话**：`ISSUE-001` 到 `ISSUE-008` 严格实行“单个独立对话仅负责 1 个 Issue”，每个 Issue 独立从最新 `main` 拉取特性分支（如 `feat/issue-003-substrate-scope`），禁止多个大功能混在同一个分支或同一个对话内继续开发下一个 Issue。标准闭环流程：冷启动核对 `main` 基线 → 切出 `feat/issue-00X-...` 分支 → 输出计划待确认 → 编码与补齐回归测试 → 经用户验收后合入 `main` → **同步更新项目根目录 `README.md`**（补充本 Issue 交付的新增功能、典型对话指令示例、新增配置项及依赖/使用说明；保持面向最终用户简洁清晰，内部架构细节、commit 记录与开发坑点仅写入 `docs/AI_HANDOFF.md` 和 `docs/roadmap_and_plan.md`）→ 更新 `docs/roadmap_and_plan.md` 与 `docs/AI_HANDOFF.md` 并提交 `docs:` commit → 立即结束当前任务，明确提示用户开启新对话接手下一个 Issue。
2. **原子化撤销（Undo Atomicity）**：凡涉及画布写入、局部修改、批量排版、自动修复的操作，必须封装为单一事务压入 `PanelController` 的撤销栈（升级为 `UndoEntry(runner, before_snapshot, after_snapshot, description)` + `redo_stack`），确保用户一次 `Undo` 即可完整回滚；失败不入栈，空画布不产生空撤销记录。
3. **中间表示解耦（IR-First）**：新建 `chemchat/ir.py`（纯 dataclass + schema 校验），将自然语言解析（LLM 输出结构化 JSON IR）与 ChemDraw 画布渲染/排版逻辑彻底解耦，确保所有布局、校验与 Patch 算法均可脱离 LLM 与 ChemDraw 独立单测。
4. **回归测试必选**：每个 Issue 完成后必须补充对应的单元测试（`tests/test_issue_00X_*.py`）与稳定性回归测试，并确保既有 210+ 测试全部通过后再提交。

### 0.2 已确认的 3 项关键架构决策
1. **原地局部修改路径 — CDXML DOM 局部修改 + `restore_snapshot` 原子写回**：
   - 新增图形类需求（`ISSUE-001 / 003 / 007`）：继续沿用整块 `full_cdxml` 原子化单次写入，保证对齐与单步撤销。
   - 原地修改/样式规范化/修复/标注/局部微调（`ISSUE-002 / 004 / 005 / 008`）：统一采用「导出全文档 CDXML → XML DOM 按目标对象 ID 精准差量 Patch（非目标节点零改动）→ `restore_snapshot` 原子写回」。
   - **必须遵守的三条补充红线**：
     - **① 完整保留头部声明**：XML 序列化写回时，必须完整保留原 CDXML 的 `<?xml ...?>` 声明与 `<!DOCTYPE CDXML ...>` 头（`xml.etree.ElementTree.tostring()` 默认会剥离 `DOCTYPE`，必须显式提取并还原原头部或补齐标准 CDXML 头）。
     - **② 全局单调递增 ID**：向已有文档插入任何新节点（`<group>` / `<fragment>` / `<n>` / `<b>` / `<t>` / `<arrow>` / `<objecttag>`）时，必须先扫描当前文档全部元素的最大数值 `id`（`max_id`），统一从 `max_id + 1` 递增分配，严禁硬编码起始 ID 造成冲突。
     - **③ 真实 ChemDraw Round-trip 兼容**：除 `tests/fakecom.py` 离线单测外，DOM 解析与序列化必须保留未知属性与子节点结构，确保与真实桌面版 ChemDraw 导出/重导入 round-trip 完全兼容。
2. **样式预设格式（`ISSUE-002`）**：采用 Python 标准库 JSON（`chemchat/presets/styles.json` + 可选 `%APPDATA%\ChemChat\styles.json` 用户覆盖），保持项目零额外重型第三方依赖。
3. **Sprint 推进节奏**：按 `Sprint 1` → `Sprint 2` → `Sprint 3` → `Sprint 4` 顺序推进，先打通核心出图闭环，再扩展批量、查错、数据互通与高阶交互。

---

## 1. Sprint 排期与 Issue 状态总表

| Sprint | Issue | 标题 | 优先级 | 特性分支 | 依赖模块 | 当前状态 |
|---|---|---|---|---|---|---|
| **Sprint 1** | **ISSUE-001** | 自然语言生成规范化多步反应式 | P0 | `feat/issue-001-reaction-scheme` | `runner`, `compounds`, `reactions`, `ir` | **DONE** (`6d4ca1e`) |
| **Sprint 1** | **ISSUE-002** | 一键期刊样式规范化 | P0 | `feat/issue-002-journal-style-presets` | `PanelController`, `styles`, `style_apply` | **DONE** (`8a51742`) |
| **Sprint 2** | **ISSUE-003** | 底物拓展表批量生成 | P0 | `feat/issue-003-substrate-scope` | `PanelController`, `scope`, `placement` | **NEXT / TODO** |
| **Sprint 2** | **ISSUE-008a** | 对话式局部微调（基础局部 Patch） | P2(提前) | `feat/issue-008-conversational-editing` | `PanelController`, `selection`, `patcher` | **TODO (0%)** |
| **Sprint 3** | **ISSUE-004** | 化学合理性自检与一键修复 | P1 | `feat/issue-004-chemistry-linter` | `linter`, `PanelController` | **TODO (0%)** |
| **Sprint 3** | **ISSUE-005** | SI 理化性质一键标注 | P1 | `feat/issue-005-si-annotator` | `properties`, `PanelController` | **TODO (0%)** |
| **Sprint 3** | **ISSUE-006** | 多源化学格式双向打通 | P1 | `feat/issue-006-io-bridge` | `io_bridge`, `selfcheck`, `ISSUE-001` | **TODO (0%)** |
| **Sprint 4** | **ISSUE-007** | 催化循环与反应机理模板 | P2 | `feat/issue-007-catalytic-cycle` | `cycle`, `ir`, `session` | **TODO (0%)** |
| **Sprint 4** | **ISSUE-008b** | 完整自然语言多步历史控制 | P2 | `feat/issue-008-history-control` | `PanelController` (`UndoEntry`/`redo_stack`) | **TODO (0%)** |

---

## 2. P0：核心高频刚需（MVP 优先级）

### [ISSUE-001] 自然语言生成规范化多步反应式（Reaction Scheme Generator）
- **优先级**：P0 ｜ **标签**：`feature, core, runner, layout` ｜ **状态**：**`DONE`**（已合入 `main`，merge commit `6d4ca1e`）
- **分支**：`feat/issue-001-reaction-scheme`
- **依赖模块**：`Runner` 反应流引擎、化学名称/SMILES 解析器、画布排版引擎
- **背景与目标**：支持通过自然语言描述一键生成符合期刊排版习惯的单步/多步反应式，消除重复手动画分子、拖箭头与对齐条件的工作量。
- **输入与输出规范**：
  - 输入示例：`"苯甲醛和丙酮在 NaOH/EtOH 条件下室温反应 2h 生成查尔酮，收率 88%；随后在 Pd/C、H2 条件下还原 4h 得到产物，收率 95%"`
  - 中间表示（IR）：结构化反应数组，每步包含 `reactants[]`、`products[]`、`reagents_above[]`、`conditions_below[]`、`yield`、`arrow_type`（单向、可逆、虚线、共振等）。
  - 画布输出：结构准确、水平对齐、条件分层清晰、无文本/键重叠的完整反应式。
- **功能需求与边界异常处理**：
  1. **多源化学实体识别**：支持中文俗名、英文名、IUPAC 名称及 SMILES 混合输入，统一转换为标准结构对象。
  2. **条件标准分层排版**：箭头上方放试剂/催化剂/配体/添加剂；下方放溶剂/温度/时间/收率（如 `EtOH, rt, 2 h, 88%`）。条件超单行上限时按 `,` / `/` 合理换行并重算箭头垂直间距，防止压线。
  3. **自适应箭头与防重叠布局**：箭头长度随上下最长文本动态伸缩并保留左右 `>= 8pt` 安全边距；同一步内底物、`+`、箭头、产物沿垂直中线（Centerline）对齐；多步超画布最大宽度时自动折行并保持行间距一致。
  4. **多步串联复用**：第 $N$ 步主产物（按 Canonical SMILES/名称归一化匹配）默认作为第 $N+1$ 步主底物，避免重复绘制同一中间体。
  5. **严格错误拦截**：遇到无法识别的化学名称时，禁止静默跳过或画错结构；中断写入（不破坏现有画布），明确列出未解析实体名，允许用户补充 SMILES 或标记 `placeholder=True` 保留文本占位符继续生成。
- **验收标准（Acceptance Criteria）**：
  - [x] 输入单步反应（含中文名 + 英文试剂 + 温度/时间/收率）能一次生成规范反应式，元素无重叠。
  - [x] 输入 2–4 步连续反应能正确复用中间体，超宽时自动折行且对齐工整。
  - [x] 存在非法或未知化合物名时，能返回清晰错误提示且不破坏现有画布状态。
  - [x] 执行一次 `Undo` 可完整撤回本次生成的整套反应式。
  - [x] 新增覆盖 IR 解析、箭头自适应宽度与折行逻辑的回归测试并通过。
- **实际落地摘要**（merge commit `6d4ca1e`）：
  - **关键文件**：新增 `chemchat/ir.py`、`tests/test_issue_001_reaction_scheme.py`；更新 `chemchat/reactions.py`、`chemchat/agent.py`、`chemchat/chem2d.py`、`chemchat/runner.py`、`chemchat/driver/session.py`、`chemchat/filemode.py`、`chemchat/compounds.py`、`chemchat/prepare.py`、`chemchat/data.py`。
  - **核心实现要点**：① 纯 Python IR 数据模型与校验（`SpeciesIR` / `ReactionStepIR` / `ReactionPathwayIR`、`legacy_reaction_to_ir`、`pathway_from_plan`）；② 支持 5 种反应箭头、条件分词与超宽自动换行（保护 `Pd/C` 与 `1,4-dioxane`）、多步串联中间体去重、重复/小分子试剂自动提升至箭头上方、折行前置 `+` 号及超画布等距自动折行；③ `RefPool(min_heavy=6)` 与 `_mcs_coordmap()` 参考坐标缩放修复多步芳环母核 180° 翻转；④ `DrawSession.draw_reaction()` 剥离 COM XML 声明头并禁用 `molfile` 单分子降级，配合 `Runner` 自愈 `insert_format` 与严格未解析拦截，全量 223 项单测通过。
- **技术方案**：
  - 在 `chemchat/ir.py` 定义 `ReactionStepIR`、`ReactionPathwayIR`（支持 `arrow_type`：`single` / `equilibrium` / `resonance` / `dashed` / `retrosynthesis`）及兼容旧单步 `reaction` 字典的转换器。
  - 在 `reactions.py` 实现多步串联中间体去重、多行条件自动折行、5 种箭头 CDXML `<arrow>` 映射与超宽自动折行排版；仍保持整套多步反应作为单个 `full_cdxml` 原子写入 `DrawSession.draw_reaction()`（遵守红线 #4）。
- **子任务拆解**：
  - `T1.1`：新增 `chemchat/ir.py` 定义 `ReactionStepIR` / `ReactionPathwayIR` 及校验/向后兼容单步 `reaction` 转换器。
  - `T1.2`：扩展 `chemchat/agent.py` `TOOLS` 与 `SYSTEM` 提示词支持 `reaction_steps[]`（含 `reagents_above`、`conditions_below`、`yield`、`arrow_type`）。
  - `T1.3`：重构 `chemchat/reactions.py` 支持多步串联中间体去重、多行条件自动折行、5 种箭头 CDXML 生成与超宽自动折行排版。
  - `T1.4`：更新 `chemchat/runner.py`、`chemchat/filemode.py`、`chemchat/driver/session.py` 支持严格未解析报错拦截、整套反应式单次写入、结构自检与离线反应式 `.cdxml` 降级。
  - `T1.5`：编写 `tests/test_issue_001_reaction_scheme.py` 并运行全量回归测试。
- **受影响文件清单**：
  - **新增**：`chemchat/ir.py`、`tests/test_issue_001_reaction_scheme.py`
  - **修改**：`chemchat/agent.py`、`chemchat/reactions.py`、`chemchat/runner.py`、`chemchat/filemode.py`、`chemchat/driver/session.py`

---

### [ISSUE-002] 一键期刊样式规范化（Journal Style Presets）
- **优先级**：P0 ｜ **标签**：`feature, styling, panel-controller` ｜ **状态**：**`DONE`**（已合入 `main`，merge commit `8a51742`）
- **分支**：`feat/issue-002-journal-style-presets`
- **依赖模块**：`PanelController`（选区读写、撤销栈）、画布样式配置层
- **输入与输出规范**：`"按 ACS 1996 规范整理当前画布"` / `"把选中的结构改成 RSC 格式并水平对齐"` → 目标对象统一应用对应期刊的键参数、字体参数和对齐间距。
- **功能需求与边界异常处理**：
  1. **标准库 JSON 样式配置**：`chemchat/presets/styles.json` 内置 `ACS Document 1996`（默认）、`RSC`、`Wiley`、`Nature`，支持 `%APPDATA%\ChemChat\styles.json` 用户扩展；涵盖固定键长、键宽、粗键宽、键间距、原子标签字体/字号、条件字号与化学式上下标规范。
  2. **作用范围判定**：有有效选区时仅规范化选区内对象（DOM ID 精准定位）；无选区时作用于全画布并在回复中提示“已应用于全画布”。
  3. **拓扑与标题保护**：以片段质心为锚点缩放键长，不改变连接关系与楔形/虚线立体键；化学式（如 `CH2Cl2`）自动切分 `face="32"`/`face="64"` 上下标，普通注释/自定义大字号标题默认保留字号（除非显式要求重置全部文本）；自动对齐同行基线与箭头间距。
  4. **异常边界**：空画布返回友好提示且不产生空撤销记录；未知期刊名返回支持列表并询问是否改用 `ACS 1996`。
- **验收标准（Acceptance Criteria）**：
  - [x] 样式预设以 JSON 配置文件管理，新增期刊预设无需修改核心渲染代码。
  - [x] 对选区和全画布两种模式均能准确应用 ACS 1996 / RSC / Wiley 样式，手性键和相对位置不丢失。
  - [x] 化学式文本中的数字与电荷能正确应用上下标。
  - [x] 整次格式化操作支持单步 `Undo` 完全还原。
- **实际落地摘要**（merge commit `8a51742`）：
  - **关键文件**：新增 `chemchat/presets/styles.json`、`chemchat/style_apply.py`、`tests/test_issue_002_journal_styles.py`；更新 `chemchat/styles.py`、`chemchat/ir.py`、`chemchat/agent.py`、`chemchat/driver/com_port.py`、`chemchat/driver/session.py`、`chemchat/runner.py`、`chemchat/compounds.py`、`chemchat/chem2d.py`、`chemchat/prepare.py`、`chemchat/pubchem.py`、`chemchat/cdxml.py`、`pyproject.toml`、`tests/fakecom.py`、`tests/test_agent.py`。
  - **核心实现要点**：① 标准库 JSON 样式配置与 `%APPDATA%\ChemChat\styles.json` 用户覆盖；② `style_apply.py` 实现 XML/DOCTYPE 头保留、`max_id + 1` 全局分配、选区模式 `<CDXML>` 根节点属性隔离、质心锚定键长缩放（同步平移内嵌原子标签 `<t>` 的 `p` 与 `BoundingBox`）、显式 `face="32"`/`face="64"` 上下标（兼容括号示性式如 `(ClCH2CH2COCl)`，排除 `0 °C`/`96% ee`/`5 mol%`/`2.0 equiv`/`Step 1`/`3a`）、大字号标题保护、多步反应 `<group>` 保护及同行/箭头对齐；③ `ComPort.restore_snapshot()` 剥离 COM XML 头并补偿 ChemDraw 自动居中偏移；④ `compounds.resolve()` + `prepare._verify_rendered_cip()` + `is_raw_smiles_label()` 闭环保护手性 CIP 一致性与 SMILES/展示名称分离；全量 236 项单测与 ChemDraw 23.1.1 实测通过。
- **子任务拆解**：
  - `T2.1`：新增 `chemchat/presets/styles.json` 并重构 `chemchat/styles.py` 为配置驱动加载器。
  - `T2.2`：新增 `chemchat/style_apply.py` 实现 CDXML DOM 样式规范化（保留声明/DOCTYPE、选区过滤、质心锚定键长缩放、化学式上下标、基线/箭头间距规整）。
  - `T2.3`：扩展 `chemchat/agent.py`（`format_style` 工具）、`chemchat/ir.py`（`StyleFormatIR`）、`chemchat/runner.py` 与 `chemchat/driver/session.py` 接入原子写回与单步 Undo。
  - `T2.4`：编写 `tests/test_issue_002_journal_styles.py`（含真实 ChemDraw round-trip 格式校验）。
- **受影响文件清单**：
  - **新增**：`chemchat/presets/styles.json`、`chemchat/style_apply.py`、`tests/test_issue_002_journal_styles.py`
  - **修改**：`chemchat/styles.py`、`chemchat/ir.py`、`chemchat/agent.py`、`chemchat/runner.py`、`chemchat/driver/session.py`、`chemchat/driver/com_port.py`、`chemchat/compounds.py`、`chemchat/chem2d.py`、`chemchat/prepare.py`、`chemchat/pubchem.py`、`chemchat/cdxml.py`、`pyproject.toml`

---

### [ISSUE-003] 底物拓展表批量生成（Substrate Scope Grid Generator）
- **优先级**：P0 ｜ **标签**：`feature, batch-generation, layout` ｜ **状态**：`NEXT / TODO`
- **分支**：`feat/issue-003-substrate-scope`
- **依赖模块**：`PanelController`（选区读取）、分子结构编辑引擎、网格排版器
- **输入与输出规范**：`"以当前选中的分子为母核，把 R 分别替换为 H, Me, OMe, Cl, CF3, NO2，每行排 3 个，编号从 3a 开始，下方预留收率占位符"` → $2 \times 3$ 等距网格，居中标注 `3a–3f` 及 `XX%` 占位文本。
- **功能需求与边界异常处理**：
  1. **母核与位点解析**：读取选区或指定的母核，识别替换位点标签（`R`, `R1`, `R2`, `X`, `Ar`, `*`）并映射为 RDKit Dummy 原子。
  2. **批量取代基挂载**：内置常见缩写库（`Me`, `Et`, `t-Bu`, `Ph`, `OMe`, `CF3`, `Boc`, `OTs`, `Bpin` 等）+ 任意 SMILES 挂载；用母核 2D 坐标作为 `coordMap` 约束生成衍生构象（沿用 `_is_distorted` 保护），确保母核朝向统一且大体积取代基无碰撞。
  3. **自适应等距网格与自动编号**：`placement.py` 增加 `uniform_cols` 模式，按全表最大包围盒计算统一单元格宽高；支持 `3a–3z`/`1–20` 编号及 `XX% yield`/`XX% ee` 副标签。
  4. **边界拦截**：无替换位点时中断并引导标注 `R`；多取代位点（`R1`+`R2`）未指定「一一对应」或「笛卡尔积全组合」时先反问确认；部分取代基非法时跳过并列出失败清单（或按配置回滚）。
- **验收标准（Acceptance Criteria）**：
  - [ ] 选中含 R 基团的母核并输入 6 个取代基，能一键生成等距对齐的 $2 \times 3$ 网格与 `3a–3f` 编号。
  - [ ] 包含大体积取代基（如 Ph, Boc）时，网格自动扩展间距，分子间及分子与编号间无重叠。
  - [ ] 未选中母核或母核无替换位点时，给出清晰引导而非报错崩溃。
  - [ ] 批量生成的全部元素作为单一事务支持一次 `Undo` 撤回。
- **子任务拆解**：
  - `T3.1`：增强 `chemchat/selfcheck.py` / `chemchat/cdxml_read.py` 解析含 `R`/`R1`/`R2`/`X`/`Ar`/`*` 的母核 CDXML。
  - `T3.2`：新增 `chemchat/scope.py`（取代基库、位点挂载、母核朝向固定、编号生成、组合模式校验）。
  - `T3.3`：扩展 `chemchat/placement.py`、`chemchat/ir.py`、`chemchat/agent.py`（`generate_scope` 工具）、`chemchat/runner.py` 与 `chemchat/driver/session.py` 实现单事务整表写入与降级。
  - `T3.4`：编写 `tests/test_issue_003_substrate_scope.py`。
- **受影响文件清单**：
  - **新增**：`chemchat/scope.py`、`tests/test_issue_003_substrate_scope.py`
  - **修改**：`chemchat/selfcheck.py`、`chemchat/placement.py`、`chemchat/ir.py`、`chemchat/agent.py`、`chemchat/runner.py`、`chemchat/driver/session.py`

---

## 3. P1：科研查错与数据闭环

### [ISSUE-004] 化学合理性自检与一键修复（Chemistry Linter & Quick Fix）
- **优先级**：P1 ｜ **标签**：`feature, validation, chemistry-engine` ｜ **状态**：`TODO (0%)`
- **分支**：`feat/issue-004-chemistry-linter`
- **功能需求与边界**：
  - 4 大校验规则集：价键异常（五价碳、中性四价氮、二价氢）、拓扑残留（未闭合环、孤立残点、`< 3.5pt` 未连重叠端点）、标签拼写（`COOh`/`cH3`/`MeO` 键连方向）、视觉重叠（非成键交叉与文本压键）。
  - 防误报白名单：过渡金属配合物、高价主族（硫酸酯六价硫、膦配体）、季铵盐（`N+` 4 键）与合法单原子离子不误报 Error。
  - 一键修复仅处理确定性安全项（删孤立残点、改拼写、闭合极近端点），通过 DOM Patch + `restore_snapshot` 写回并支持单步 Undo；五价碳等歧义项仅定位报告，严禁擅自删键。
- **验收标准（Acceptance Criteria）**：
  - [ ] 能准确检出测试用例中的五价碳、孤立原子、拼写错误标签和键重叠问题。
  - [ ] 合法的硫酸酯（六价硫）、膦配体、季铵盐（带正电荷）不触发误报 Error。
  - [ ] 用户触发“一键修复”仅修改可安全自动修复的项，且支持单步 `Undo`。
- **子任务与受影响文件**：
  - `T4.1`~`T4.4`：新增 `chemchat/linter.py`、`tests/test_issue_004_chemistry_linter.py`；修改 `chemchat/ir.py`、`chemchat/agent.py`、`chemchat/runner.py`、`chemchat/ui/controller.py`。

---

### [ISSUE-005] SI（Supporting Information）理化性质一键标注（SI Property Annotator）
- **优先级**：P1 ｜ **标签**：`feature, property-calc, annotation` ｜ **状态**：`TODO (0%)`
- **分支**：`feat/issue-005-si-annotator`
- **功能需求与边界**：
  - 计算字段：Hill System 分子式（`face="96"` 上下标）、MW（2 位小数）、Exact Mass（4 位小数）、HRMS 加合离子（`[M+H]+`、`[M+Na]+`、`[M+K]+`、`[M-H]-` 等，精确扣除/加上电子质量 $m_e = 0.00054858\text{ Da}$，误差 $< 0.0001\text{ Da}$）、可选 IUPAC 名。
  - 同步在对话区输出可粘贴进 Word/LaTeX 的纯文本/Markdown 汇总表。
  - 智能防重复更新：通过 CDXML `<objecttag Name="ChemChatSIProp" Value="frag:<id>"/>` 元数据标识已有标注块，再次执行时原地替换而非叠画双文本框；新节点 ID 严格按 `max_id + 1` 分配。
  - 含 R/Ar/聚合物基团优雅跳过并说明；多组分/盐类明确区分主片段或整体计算。
- **验收标准（Acceptance Criteria）**：
  - [ ] 计算出的分子式、MW、Exact Mass 与 `[M+H]+` 数值与标准化学计算库误差在 $0.0001\text{ Da}$ 以内。
  - [ ] 标注文本居中位于分子正下方，不与结构发生重叠，且支持一次 `Undo`。
  - [ ] 连续两次对同一分子执行标注，结果更新而非出现两个重叠文本框。
- **子任务与受影响文件**：
  - `T5.1`~`T5.4`：新增 `chemchat/properties.py`、`tests/test_issue_005_si_annotator.py`；修改 `chemchat/ir.py`、`chemchat/agent.py`、`chemchat/runner.py`、`chemchat/ui/panel.py`。

---

### [ISSUE-006] 多源化学格式双向打通（Import / Export Bridge）
- **优先级**：P1 ｜ **标签**：`feature, io, interoperability` ｜ **状态**：`TODO (0%)`
- **分支**：`feat/issue-006-io-bridge`
- **功能需求与边界**：
  - 导入：批量 SMILES / InChI / CSV / TSV 一键转 2D 网格（含非法行时逐行报错行号并保留其余合法条目继续渲染）；英文 Experimental Section 段落抽取为 `ReactionPathwayIR` 复用 ISSUE-001 渲染。
  - 导出：提取选区或全画布的 Canonical Isomeric SMILES、InChI、InChIKey、IUPAC Name，以及 SVG/PNG、3D 初始构象文件（MOL/SDF/XYZ，经 `ETKDGv3` + `MMFF`/`UFF` 优化）；全链路严格保留 E/Z 与 R/S 立体化学。
- **验收标准（Acceptance Criteria）**：
  - [ ] 导入 10 条含手性与顺反双键的 SMILES，生成结构经反向导出 Canonical SMILES 后与原分子等价。
  - [ ] 粘贴典型有机合成文献实验段落，能正确提取至少底物、产物、主要试剂/溶剂与收率并生成草图。
  - [ ] 选中画布分子能一键导出正确的 SMILES/InChI 及合法的 3D XYZ/MOL 坐标文件。
- **子任务与受影响文件**：
  - `T6.1`~`T6.4`：新增 `chemchat/io_bridge.py`、`tests/test_issue_006_io_bridge.py`；修改 `chemchat/ir.py`、`chemchat/agent.py`、`chemchat/runner.py`、`chemchat/selfcheck.py`。

---

## 4. P2：高阶科研图形与精准对话交互

### [ISSUE-007] 催化循环与反应机理模板（Catalytic Cycle Builder）
- **优先级**：P2 ｜ **标签**：`feature, mechanism, geometry-layout` ｜ **状态**：`TODO (0%)`
- **分支**：`feat/issue-007-catalytic-cycle`
- **功能需求与边界**：
  - 支持 3–8 节点顺/逆时针环形布局；根据最大节点包围盒动态求解最小安全半径；节点级自适应 Trim Angle 防止弧形主箭头刺入结构；支持主弧外切进入/离开支路箭头与外偏移物种标签；$>8$ 节点自动放大半径并提示。整张循环单事务原子写入，支持一次 Undo。
- **验收标准（Acceptance Criteria）**：
  - [ ] 输入 3 步、4 步、6 步催化循环描述，均能生成对称美观、弧形箭头首尾衔接准确的循环图。
  - [ ] 在主弧线上添加进入和离开物种时，支路弧线方向正确且标签不与主循环碰撞。
  - [ ] 整个催化循环作为一个事务支持一次 `Undo`。
- **子任务与受影响文件**：
  - `T7.1`~`T7.4`：新增 `chemchat/cycle.py`、`tests/test_issue_007_catalytic_cycle.py`；修改 `chemchat/ir.py`、`chemchat/agent.py`、`chemchat/runner.py`、`chemchat/driver/session.py`、`chemchat/filemode.py`。

---

### [ISSUE-008] 基于选区与撤销栈的对话式局部微调（Conversational Iterative Editing）
- **优先级**：P2（基础局部 Patch 可在 Sprint 2 提前接入）｜ **标签**：`feature, ux, panel-controller, iterative-edit` ｜ **状态**：`TODO (0%)`
- **分支**：`feat/issue-008-conversational-editing`
- **功能需求与边界**：
  - 富选区采集（`chemchat/selection.py`）：每次编辑指令前自动采集选中对象 ID、类型、bbox、SMILES/文本；
  - 差量 DOM Patch（`chemchat/patcher.py`）：支持 `replace_fragment`（质心锚定替换，非目标对象位移严格为 `0.0`）、`update_text`（原地修改收率/条件）、`resize_arrow`（中心锚定伸缩箭头）；无选区且匹配多候选目标时禁止盲改，反问确认。
  - 自然语言驱动历史栈（`PanelController`）：升级 `UndoEntry` + `redo_stack`，支持多步 Undo/Redo 与越界步数上限提示。
- **验收标准（Acceptance Criteria）**：
  - [ ] 对选中分子执行局部官能团替换后，该分子的中心坐标及画布上其他未选中对象的位置偏差为 0。
  - [ ] 修改单个反应步的箭头长度或收率文本，不触发无关反应步的重新渲染。
  - [ ] 对话执行“撤销上一步”与直接点击界面 Undo 按钮行为完全一致，且与既有 `PanelController` 稳定性测试兼容。
- **子任务与受影响文件**：
  - `T8.1`~`T8.5`：新增 `chemchat/selection.py`、`chemchat/patcher.py`、`tests/test_issue_008_conversational_editing.py`；修改 `chemchat/ir.py`、`chemchat/agent.py`、`chemchat/runner.py`、`chemchat/ui/controller.py`、`chemchat/ui/panel.py`、`tests/fakecom.py`。
