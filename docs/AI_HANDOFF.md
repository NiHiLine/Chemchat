# ChemChat 1.0 — AI Agent 交接与架构技术文档

> **受众说明**：本文档专为接手本项目的 AI Coding Agent 编写，提供最精确的代码结构、数据流、核心不变量（Invariants）、历史踩坑红线（Regression Traps）与验证命令，以便零成本接手开发、维护或二次扩展。

---

## 1. 项目概览

**ChemChat** 是一个面向 Windows 桌面版 **ChemDraw** 的自然语言 AI 辅助绘图工具。
- **核心形态**：常驻于 ChemDraw 窗口上方的非阻塞 Tkinter 悬浮面板。
- **端到端链路**：
  `用户自然语言 (+ 可选 ChemDraw 当前选区上下文)` $\rightarrow$ `OpenAI 兼容 LLM Tool Calling 规划` $\rightarrow$ `PubChem / 离线词库解析 SMILES` $\rightarrow$ `RDKit 2D 构象与规范化` $\rightarrow$ `几何网格排版 / IUPAC 反应式排版 (CDXML)` $\rightarrow$ `Windows COM 实时写入 ChemDraw (+ 边界校准/扩页/手性回检)` $\rightarrow$ `COM 不可用时自动降级为离线 .cdxml 文件模式`。
- **当前状态**：核心功能、IUPAC/ACS 1996 出版级规范优化、高优先级稳定性修复、工程化重构、**`ISSUE-001`（多步反应式生成）**与 **`ISSUE-002`（一键期刊样式规范化）**全部落地，**236 项自动化单元测试 100% 通过**（无需真实 ChemDraw 或 GUI 即可在无头环境完整运行；真实桌面环境已于 **ChemDraw 23.1.1 64-bit** 实测通过）。
- **版本控制与 CI**：`ChemChat1.0/` 已初始化为 Git 仓库（主分支 `main`，远程 `git@github.com:NiHiLine/Chemchat.git`），已合入 `ISSUE-002`（`8a51742`）、`ISSUE-001`（`6d4ca1e`）、稳定性修复（`23a739b`）与架构重构/CI（`fd4f33b`），并配备 `.github/workflows/ci.yml`（Ubuntu + Windows Python 3.12 自动语法检查与无头单元测试）。
- **下一阶段规划**：`ISSUE-001`、`ISSUE-002` 已完成（**`DONE`**）；`ISSUE-003` 为 **`NEXT / TODO`**；`ISSUE-004` ~ `ISSUE-008` 处于 **`TODO (0%)`** 状态，完整技术方案、Sprint 排期与子任务拆解见 [roadmap_and_plan.md](file:///W:/Desktop/桌面/Chemchat/chemchatv3/ChemChat1.0/docs/roadmap_and_plan.md)。

---

## 2. 环境、配置与验证命令

### 2.1 运行依赖
- **OS**：Windows（实时 COM 驱动依赖 `pywin32` 与本机已安装的 ChemDraw，当前实测基线版本为 **ChemDraw 23.1.1 64-bit**；核心算法、CDXML 生成、文件模式与全部单元测试均支持跨平台/无 ChemDraw 运行）。
- **Python**：3.12+（本机环境位于 `%LocalAppData%\Microsoft\WindowsApps\python.exe`）。
- **依赖包**（`ChemChat1.0/requirements.txt`）：
  - `rdkit`
  - `pywin32`（仅 Windows）
  - 其余全部使用 Python 标准库（`tkinter`、`urllib`、`xml`、`ctypes` 等，无重型第三方框架）。

### 2.2 常用命令（PowerShell / CMD）

**运行全量 236 项单元测试（推荐每次改动后执行）**：
```powershell
$env:PYTHONPATH = "W:\Desktop\桌面\Chemchat\chemchatv3\ChemChat1.0"
$env:CHEMCHAT_DISABLE_FILE_LOG = "1"   # 可选：无头/CI 环境禁用文件日志
& "$env:LOCALAPPDATA\Microsoft\WindowsApps\python.exe" -m unittest discover -s "W:\Desktop\桌面\Chemchat\chemchatv3\ChemChat1.0\tests"
```

**启动应用**：
```cmd
cd /d W:\Desktop\桌面\Chemchat\chemchatv3\ChemChat1.0
run.bat
```

**真实 ChemDraw COM 环境诊断**：
```cmd
cd /d W:\Desktop\桌面\Chemchat\chemchatv3\ChemChat1.0
diagnose.bat
```

### 2.3 用户配置与大模型接入
- 配置文件路径：`%APPDATA%\ChemChat\config.json`（由 `chemchat/config.py` 读写）；在 Windows 上 `save_config()` / `load_config()` 自动使用当前用户 DPAPI 加解密 `api_key`（落盘格式为 `dpapi:...`，向后兼容历史明文配置，且不修改调用方内存字典）。
- 运行诊断日志：`%APPDATA%\ChemChat\chemchat.log`（由 `chemchat/log.py` 提供 `RotatingFileHandler`，支持 `CHEMCHAT_DISABLE_FILE_LOG=1` 关闭）。
- 支持环境变量：`CHEMCHAT_API_BASE`、`OPENAI_BASE_URL`（通过 `config.get_api_base()` 统一读取并已接入 `Runner` 与 `PanelController`）。
- 本地服务判定：统一使用 `config.is_local_url()`（基于 `urllib.parse` + `ipaddress` 精确校验 `localhost`/`.local`/私有 IP，避免子串误判）。
- 默认使用 DeepSeek API（`https://api.deepseek.com/chat/completions`，默认模型 `deepseek-chat`），并通过 `agent.py:resolve_api_url` 与 `probe.py` 完整兼容 SiliconFlow、OpenAI、Ollama、vLLM、LM Studio 等本地/中转 OpenAI 兼容服务（本地地址自动免 API Key）。

---

## 3. 代码目录与模块职责速查

工作区根目录为 `W:\Desktop\桌面\Chemchat\chemchatv3\`，源码位于 `ChemChat1.0/`：

```text
ChemChat1.0/
├── .github/workflows/ci.yml      # GitHub Actions CI（Ubuntu + Windows Python 3.12）
├── .gitignore                    # Git 忽略规则（__pycache__、临时 .cdxml 等）
├── docs/
│   ├── AI_HANDOFF.md             # AI Agent 交接与架构技术文档
│   └── roadmap_and_plan.md       # ISSUE-001 ~ ISSUE-008 PRD、Sprint 排期与技术方案
├── pyproject.toml                # PEP 621 打包配置、chemchat 脚本入口与 ruff 规范
├── app.py                        # 入口：调用 chemchat.ui.panel.main()
├── run.bat / diagnose.bat        # 启动与 COM 诊断脚本
├── requirements.txt              # rdkit, pywin32
├── chemchat/
│   ├── presets/
│   │   └── styles.json           # 内置期刊样式 JSON 配置（ACS 1996 / RSC / Wiley / Nature，支持用户覆盖）
│   ├── agent.py                  # LLM 对话循环、TOOLS/SYSTEM 提示词（含 draw 与 format_style 工具、SMILES 与名称分离）
│   ├── ir.py                     # 纯 Python 中间表示（SpeciesIR / ReactionStepIR / ReactionPathwayIR / StyleFormatIR / IRValidationError）
│   ├── probe.py                  # API 地址预设、模型推荐与 /models 在线探测
│   ├── compounds.py              # 名称解析（内置预设 + 离线词库 + PubChem 并行/反查 + 缩写/标签清洗 + CIP 单中心纠偏 + SMILES 脱敏）
│   ├── data.py                   # 内置预设清单（standard_20 / proteinogenic_22 氨基酸等）与常用反应物/中间体离线字典
│   ├── pubchem.py                # PubChem REST API 客户端（按名称查 SMILES + fetch_name_by_smiles 反查名称）
│   ├── chem2d.py                 # SMILES -> Depiction(mol2d, rdmol)：CoordGen、期刊 bond_length 缩放、RefPool(min_heavy=6)、describe(含 cip)、invert_single_stereocenter
│   ├── tidy.py                   # 2D 几何辅助：旋转取整、多片段/抗衡离子配对排布、文本宽度估算
│   ├── model.py                  # 纯数据结构：Atom2D, Bond2D, Mol2D (含 NaN 过滤 bbox), Rect
│   ├── options.py                # RenderOptions（列数、中英文、分子式、紧凑行距、样式、标题等）
│   ├── styles.py                 # JSON 配置驱动的期刊样式加载器（resolve_style / get_style / reload_styles / supported_style_names）
│   ├── style_apply.py            # CDXML DOM 样式规范化引擎（头声明保留、max_id+1、选区根节点隔离、质心缩放+内嵌标签同步、显式上下标、行/箭头对齐）
│   ├── prepare.py                # Compound -> Unit（串联解析、2D 出图、离子配对、手性信息、渲染后 FindMolChiralCenters CIP 校验）
│   ├── placement.py              # 纯几何网格排版（自动选列、行高对齐、左右留白自适应扩展 gap_x、避让已有内容）
│   ├── layout.py                 # Layout / Cell 数据模型与标签行计算
│   ├── labels.py                 # 原子标签、化学式与上下标格式化辅助
│   ├── cdxml.py                  # Mol2D / Layout -> CDXML 序列化（支持期刊样式与原生标签）
│   ├── cdxml_read.py             # 解析 ChemDraw 导出的 CDXML（页面尺寸、已有内容边界、片段质心、选区 SMILES）
│   ├── reactions.py              # 单步/多步化学反应方程式排版（ReactionScheme / ReactionPathwayScheme, 中间体去重, 试剂提升, 5 种箭头, 超宽折行）
│   ├── selfcheck.py              # 绘制完成后回读 CDXML，与源 SMILES 比对结构及 CIP 手性一致性
│   ├── runner.py                 # 顶层业务编排：选区注入 -> 规划 -> 单步/多步反应分流 / 期刊样式规范化 -> 实时 COM 绘制/写回 -> 端口释放 -> 撤销
│   ├── filemode.py               # COM 不可用时的兜底模式：生成离线网格/多步反应式 .cdxml（含标准 XML/DOCTYPE 头）并调用 ChemDraw 打开
│   ├── config.py                 # %APPDATA%\ChemChat\config.json 读写（Windows DPAPI 加密）、get_api_base()、is_local_url()
│   ├── log.py                    # 标准库滚动诊断日志（%APPDATA%\ChemChat\chemchat.log）
│   ├── diagnose.py               # COM 环境探测与诊断报告生成
│   ├── driver/
│   │   ├── port.py               # ChemDrawPort 抽象接口（含 close/上下文管理器）与 InsertResult/异常定义
│   │   ├── com_port.py           # ChemDrawPort 的真实 pywin32 COM 实现（ensure_page_size, restore_snapshot 含剥头与居中补偿, get_selection_cdxml）
│   │   ├── worker.py             # 独立 STA 后台线程：执行所有 COM 调用，带超时、Esc 键解卡与幂等 close()
│   │   ├── session.py            # DrawSession：备份快照 -> 扩页 -> 插入/原地样式写回 (draw / draw_reaction / apply_style) -> 坐标校准 -> 回检
│   │   ├── payload.py            # CDXML -> Molfile 等回退载荷转换
│   │   └── winutil.py            # Windows ctypes 窗口前置与虚拟按键发送
│   └── ui/
│       ├── controller.py         # 纯 Python UI 控制器（异步选区读取、20 步 undo_stack、输入历史）
│       └── panel.py              # Tkinter 悬浮面板（输入框、··· 菜单含读取选区/撤销、Ctrl+Z、增强设置弹窗）
└── tests/                        # 236 项单元测试
    ├── fakecom.py                # 高仿真 ChemDraw COM Mock（支持故障注入、快照撤销、选区模拟、多对象整页恢复）
    ├── faketk.py                 # 无头 Tkinter/ttk Mock
    ├── helpers.py                # 测试辅助
    ├── test_issue_001_reaction_scheme.py # ISSUE-001 多步反应式、IR、5 种箭头、COM XML 头与母核对齐回归测试
    ├── test_issue_002_journal_styles.py  # ISSUE-002 JSON 样式预设、DOM 局部/全局规范化、上下标、CIP/SMILES 校验与单步 Undo 回归测试
    ├── test_optimizations.py     # 核心优化专项测试（期刊样式、反应式 IUPAC 规范、无机物防 NaN、分子式拦截、撤销、选区、离子配对等）
    ├── test_stability.py         # 高优先级稳定性回归测试（反应式单次解析、端口释放、反应式文件降级、异步选区、多步撤销栈）
    ├── test_refactor.py          # 重构与工程化测试（is_local_url、DPAPI 保护、风格键长联动、日志与 CI 配置校验）
    └── test_*.py                 # 各模块独立与端到端 RDKit 测试
```

---

## 4. 核心数据流与架构边界

### 4.1 化合物网格绘制流（`DrawSession.draw`）
1. `runner.py:Runner.run()` 可选读取 ChemDraw 当前选区 CDXML，提取上下文注入 prompt。
2. `agent.py:plan()` 通过工具循环（`lookup_compound`, `check_smiles`, `draw`）产出结构化 `plan` 字典。
3. `agent.py:options_from_plan(p, base, request=request)` 白名单解析渲染选项（含 `show_formula` 强制拦截）。
4. `prepare.py` 并行解析化合物并调用 `chem2d.depict()` 生成 `Depiction(mol2d, rdmol)`（**注意属性名是 `.mol2d`，不是 `.mol`**）。
5. `placement.py:pack_grid()` 结合当前 ChemDraw 页面尺寸和已有内容边界计算网格坐标，并动态扩展 `gap_x` 消除两侧大留白。
6. `driver/session.py:DrawSession.draw()`：
   - 导出当前文档作为快照（支持 `Ctrl+Z` 一键撤销）；
   - 调用 `port.ensure_page_size()` 按需自动扩展 `NumPagesWide` / `NumPagesHigh`；
   - 逐个插入单化合物 CDXML，读回 COM 真实边界/片段质心，通过 `_move_by()` 校准位置（带坐标系方向自动反转探测 `sx/sy`）；
   - 重叠/出页时最多执行 2 轮基于真实边界的自动重排；
   - 调用 `selfcheck.py` 导出并核对结构与手性。

### 4.2 化学反应方程式绘制流（`DrawSession.draw_reaction`）
1. 当 `plan` 包含 `reaction` 字段（`reactants`, `products`, `reagents`, `conditions`）时，在 `Runner.run()` 入口直接分流进入反应式通道，仅对 `reactants` 与 `products` 各执行一次 `prepare_units()`（严禁先合并解析再重复解析）。
2. `reactions.py:plan_reaction_layout()` 计算整套反应式几何布局，产出 `(steps, full_cdxml, full_rect)`。
3. `session.py:draw_reaction()` **一次性原子化插入 `full_cdxml`**，随后向上层 UI 逐项发射 `drawn` 进度事件、对整体组做一次居中校准，并调用 `self.checker` 执行反应物/产物结构回检；若 `LiveUnavailable` / `NotAvailable`，则通过 `filemode.write_reaction_file_mode()` 降级为反应式 `.cdxml` 文件。

### 4.3 原地期刊样式规范化流（`DrawSession.apply_style`）
1. `agent.py:plan()` 识别 `format_style` 工具调用后，在 `Runner.run()` 入口分流进入 `_run_format_style()`，经 `StyleFormatIR.validate()` 与 `styles.resolve_style()` 严格校验期刊名（未知期刊名拦截并返回支持列表）。
2. `DrawSession.apply_style()` 导出全文档 CDXML 与可选选区 CDXML，调用 `style_apply.apply_style_to_cdxml()` 执行 DOM 局部/全局规范化。
3. 将原始快照存入 `rep.snapshot` / `runner.last_snapshot`（支持 `PanelController` 单步 `Undo`），随后调用 `port.restore_snapshot(styled.cdxml)` 原子写回。

以下是大量真实 ChemDraw 环境调试沉淀下来的铁律，**严禁在重构时破坏**：

1. **COM STA 线程边界（`driver/worker.py`）**
   - `win32com` COM 对象具有严格 STA 线程亲和性，**严禁跨线程直接调用 COM 对象**，所有 COM 访问必须经由 `ComWorker` 专用线程执行。
2. **pywin32 `GetIDsOfNames` 返回值陷阱（`driver/com_port.py:_dispid`）**
   - 真实 pywin32 对单个名称调用 `GetIDsOfNames(name)` 返回的是 `int` 而非 `list/tuple`，切勿直接写 `[0]`。
3. **COM 组索引规则（`driver/com_port.py:insert` & `move_group`）**
   - 插入带标签的 CDXML 会在 ChemDraw 中产生多个 COM 组：`g0 + 1` 是外层父组（包含结构 fragment + 标题文字 caption），`g0 + 2` 仅为内层原子结构。**必须且只能移动 `g0 + 1`**，移动内层组会导致结构与文字分离或二次位移。
4. **反应方程式必须保持原子化单次插入（`driver/session.py:draw_reaction`）**
   - **严禁改回分步循环插入 `steps` 并逐个移动**。真实 ChemDraw COM 在连续插入无原子箭头/文本与产物时，会因选区残留、组索引漂移或 `bounds_of` 异常导致反应条件漂移和产物完全丢失。必须通过 `full_cdxml` 一次性写入。
5. **RDKit `rdCoordGen` 的 `NaN` 静默崩溃（`chem2d.py` & `model.py`）**
   - 对 `[HH]`（氢气）等双原子/无邻接重原子分子，`rdCoordGen.AddCoords` 会静默写入 `NaN` 坐标且不抛异常，进而污染整个网格排版，导致所有化合物坍缩重叠在 `(0, 0)`。务必保留 `math.isnan` 检测、回退至 `rdDepictor.Compute2DCoords` 及 `Mol2D.bbox()` 的 `NaN` 过滤。
6. **`show_formula` 三重防误触约束（`agent.py` & `runner.py`）**
   - LLM 在画简单无机物时极易主动将 `show_formula` 设为 `true`，导致化学式与名称/结构拥挤。`options_from_plan(p, base, request=request)` 强制检查用户原始输入：除非显式包含 `"分子式"` / `"化学式"` / `"formula"`，否则强制 `opts.show_formula = False`。
7. **IUPAC / ACS Document 1996 反应式排版规范（`reactions.py` & `chem2d.py`）**
   - **防穿透留白**：组件步进宽度取 `comp_w = max(struct_w, text_width(name, fs))`，箭头起止两端额外各留至少 `8.0 pt`。
   - **全图基线对齐**：所有反应物与产物名称统一落在 `name_y = yc + max_sh / 2.0 + 14.0 + fs`。
   - **条件分类与清洗**：化学试剂放箭头上方、物理条件放下方；仅有单一物理条件（如 `200 °C`）时自动移至上方、下方留空；自动剔除 `rearrangement`/`hydrolysis` 等机理词及与明确温度重复的 `Δ`/`delta`；数字与单位间强制加半角空格（如 `1 h`），区间用 En dash（`–`）；希腊字母前缀（如 `epsilon-`）转为标准符号（`ε-`）；含数字的化学式试剂/溶剂用 ChemDraw 原生 Formula 风格 `Face="96"` 自动渲染下标。
   - **醛基显式标出 H**：`chem2d.py:depict()` 自动匹配 `[CH1](=O)` 并对醛基碳调用 `Chem.AddHs(..., onlyOnAtoms=...)`，显式画出端基 H（`-CHO`）。
8. **稠环芳烃畸变保护（`chem2d.py:_is_distorted`）**
   - 多环芳烃（蒽、菲等）若因 MCS `coord_map` 约束产生键长比 `> 1.20` 的拉伸畸变，必须放弃约束并回退至纯净 CoordGen 布局。
9. **经典小分子教学范例优先（`agent.py:SYSTEM`）**
   - 宽泛反应指令（如“皂化反应”、“酯化反应”）严禁生成巨型复杂分子（如三油酸甘油酯 Triolein），必须优先采用教科书经典小分子范例（如乙酸乙酯 + NaOH）。
10. **杂点消除（`compounds.py` / `cdxml.py` / `layout.py`）**
    - 当化合物无有效缩写时，禁止格式化出孤立的 `"·"` 或 `"."` 字符作为副标题。
11. **ChemDraw 静默失败校验**
    - ChemDraw COM 遇到不接受的 MIME/数据时常静默返回成功但什么都不画，必须通过 `res.atoms_added > 0 or res.groups_added > 0` 核对（纯箭头/文本虽无原子但会创建 COM 组，`groups_added > 0`）；`atoms_added == 0 and groups_added == 0` 必须判定为静默失败，以便触发格式回退或 `LiveUnavailable` 文件模式降级。
12. **COM Port 生命周期释放与主线程非阻塞**
    - `Runner` 中每次 `_port_factory()` 调用必须用 `try ... finally: self._close_port(port)` 释放 `ComWorker` STA 线程（不要在 `Runner` 内直接用 `with port:`，以免破坏 `MagicMock` 单元测试）；选区读取及所有 COM 调用必须在后台线程执行，严禁在 Tk 主线程同步调 COM。
13. **全局开发工作流约束（ISSUE-001 ~ ISSUE-008）**
    - **一 Issue 一分支一对话**：`ISSUE-001` 到 `ISSUE-008` 严格实行“单个独立对话仅负责 1 个 Issue”。
    - **标准闭环流程**：冷启动核对 `main` 基线 → 切出 `feat/issue-00X-...` 分支 → 输出计划待确认 → 编码与补齐回归测试 → 经用户验收后合入 `main` → **同步更新项目根目录 `README.md`**（补充本 Issue 交付的新增功能、典型对话指令示例、新增配置项及依赖/使用说明；保持面向最终用户简洁清晰，内部架构细节、commit 记录与开发坑点仅写入 `docs/AI_HANDOFF.md` 和 `docs/roadmap_and_plan.md`，不混入 `README.md`）→ 更新 `docs/roadmap_and_plan.md` 与 `docs/AI_HANDOFF.md` 并提交 `docs:` commit → 立即结束当前任务，明确提示用户开启新对话接手下一个 Issue，禁止在同一对话内继续开发下一个 Issue。
    - 严格执行「Undo 单步原子化」（所有画布写入/修改/批量排版/修复均作为单一事务压入 `PanelController` 撤销栈，失败与空画布不入栈）；「IR-First 解耦」（`chemchat/ir.py` 与渲染逻辑分离，支持脱离 LLM 与 ChemDraw 独立单测）；「每个 Issue 必交回归测试且全量测试全绿」。
14. **CDXML DOM 局部修改三原则（`restore_snapshot` 原子写回）**
    - 针对原地修改类需求（`ISSUE-002 / 004 / 005 / 008`）：① XML 序列化必须完整保留原 CDXML 的 `<?xml ...?>` 声明与 `<!DOCTYPE CDXML ...>` 头（`ElementTree.tostring` 默认剥离 DOCTYPE，必须显式还原）；② 新增任何节点时必须先扫描当前文档最大数值 `id`，从 `max_id + 1` 递增分配，严禁硬编码起始 ID；③ 保留未知属性与子节点结构，确保与真实桌面版 ChemDraw round-trip 完全兼容。
15. **样式预设零额外依赖**
    - 期刊样式预设统一使用标准库 JSON（`chemchat/presets/styles.json`），禁止引入 PyYAML 等非必要第三方依赖。
16. **ISSUE-001 沉淀接口约定与 COM 踩坑红线（影响 ISSUE-002 及后续 Issue）**
    - **COM `Objects.Data` 禁带 XML 声明头**：真实 ChemDraw COM 对 `Objects.Data("text/xml")` / `Objects.Data("chemical/x-cdxml")` 若检测到开头含 `<?xml ...?>` 或 `<!DOCTYPE ...>` 会静默丢弃插入；`DrawSession._payload("cdxml", ...)` 已统一调用 `strip_xml_header()`，`reactions.py:_wrap_cdxml()` 直接以 `<CDXML` 开头，而离线文件（`filemode.py`）保留完整 `<?xml` + `<!DOCTYPE` 头。`ISSUE-002` 在实现磁盘 `.cdxml` 序列化与 `restore_snapshot` COM 写回时需注意区分这两条边界。
    - **反应式严禁退化为单分子 Molfile / 污染 `config.json`**：`DrawSession.draw_reaction()` 强制 `cdxml_only=True`，`Runner._preferred_cdxml_format()` 与 `_save_preferred_format()` 仅采信并持久化 `cdxml` 格式，防止历史 `molfile` 缓存导致后续反应式只画第一个分子。
    - **MCS 参考坐标等比例缩放**：`chem2d.py` 中 `RefPool(min_heavy=6)`、`_mcs_coordmap(min_atoms=6)` 按 `1.5 / _mean_bond_len(ref)` 缩放 `rdCoordGen` 坐标，避免与 `rdDepictor.Compute2DCoords` 的 1.5 键长冲突引发 `_is_distorted` 误判与分子 180° 翻转。
    - **IR 扩展约定**：`ISSUE-002` 已在 `chemchat/ir.py` 中扩展 `StyleFormatIR`（沿用纯 dataclass + `IRValidationError` + `from_dict`/`to_dict`/`validate()` 规范）。
17. **ISSUE-002 沉淀可复用接口与 ChemDraw 23.1.1 实测踩坑红线（影响 ISSUE-003 ~ ISSUE-008）**
    - **CDXML DOM 工具库（`chemchat/style_apply.py`）**：`extract_xml_header()`、`serialize_cdxml()`、`max_numeric_id()`、`has_drawable_content()`、`extract_selection_ids()`、`apply_style_to_cdxml()` 可直接被 `ISSUE-003 / 004 / 005 / 008` 复用；原地写回必须遵守选区模式下 `<CDXML>` 根节点属性隔离，以及仅对单分子 `<group>` 在放大时微调下方标题（严禁破坏多步反应 `<group>` 内各行文本坐标）。
    - **`ComPort.restore_snapshot()` 居中补偿**：ChemDraw 23.1.1 整页 `data_put("text/xml", ...)` 时会自动将内容居中到视图中央；`ComPort.restore_snapshot()` 已内置 `strip_xml_header()` + `content_bounds` 回读 + `doc.Objects.Move` 位置补偿（含坐标轴反向自检）。
    - **括号内化学式显式下标**：ChemDraw 23.1.1 对紧跟 `(` 后的片段（如 `(ClCH2CH2COCl)`）使用 `face="96"` 不会自动下标，必须用 `face="32"` 显式切分下标数字、用 `face="64"` 切分电荷上标，并同步排除 `0 °C`/`96% ee`/`5 mol%`/`2.0 equiv`/`Step 1`/`3a` 等非化学式文本。
    - **手性 CIP 闭环与 SMILES/名称分离**：`chem2d.describe()` 返回 `cip`，`compounds.resolve()` 在名称带前导 `(R)-`/`(S)-` 且 SMILES 与 PubChem 分子式/连通性/手性不一致时自动纠偏并采信 PubChem 标准结构；`prepare._verify_rendered_cip()` 在 `depict()` 后直接回检 2D 渲染楔形/虚线键 CIP；`is_raw_smiles_label()` + `pubchem.fetch_name_by_smiles()` 确保画布下方不打印原始 SMILES 串。

---

## 6. 测试策略与扩展指引

### 6.1 无头测试架构
- 所有 COM 交互均可通过 `tests/fakecom.py`（模拟文档、原子/组计数、边界、快照撤销、选区与错误注入）进行高保真测试。
- 所有 UI 逻辑均可通过 `tests/faketk.py` + `chemchat/ui/controller.py` 在无显示器环境中测试。
- 新增功能请优先在 `tests/test_optimizations.py`、`tests/test_stability.py`、`tests/test_refactor.py` 或对应模块测试文件中补充回归用例，确保 210+ 用例全绿。

### 6.2 下一阶段开发起点与任务状态

`ISSUE-001` 与 `ISSUE-002` 已完成并合入 `main`，当前下一阶段为 `ISSUE-003`（**`NEXT / TODO`**），详细设计、子任务与受影响文件见 [roadmap_and_plan.md](file:///W:/Desktop/桌面/Chemchat/chemchatv3/ChemChat1.0/docs/roadmap_and_plan.md)：

| Sprint | Issue | 状态 | 特性分支 |
|---|---|---|---|
| Sprint 1 | `ISSUE-001` 多步反应式生成 | **DONE (`6d4ca1e`)** | `feat/issue-001-reaction-scheme` |
| Sprint 1 | `ISSUE-002` 一键期刊样式规范化 | **DONE (`8a51742`)** | `feat/issue-002-journal-style-presets` |
| Sprint 2 | `ISSUE-003` 底物拓展表批量生成 | **NEXT / TODO** | `feat/issue-003-substrate-scope` |
| Sprint 2 / 4 | `ISSUE-008` 对话式局部微调与历史栈 | **TODO (0%)** | `feat/issue-008-conversational-editing` |
| Sprint 3 | `ISSUE-004` 化学合理性自检与修复 | **TODO (0%)** | `feat/issue-004-chemistry-linter` |
| Sprint 3 | `ISSUE-005` SI 理化性质一键标注 | **TODO (0%)** | `feat/issue-005-si-annotator` |
| Sprint 3 | `ISSUE-006` 多源化学格式双向打通 | **TODO (0%)** | `feat/issue-006-io-bridge` |
| Sprint 4 | `ISSUE-007` 催化循环与机理模板 | **TODO (0%)** | `feat/issue-007-catalytic-cycle` |

**新对话接手启动步骤（`ISSUE-003` 起点）**：
1. **开启全新对话**，确认当前处于 `ChemChat1.0/` 的干净 `main` 分支，并运行全量 236 项测试确认基线全绿；
2. 从 `main` 切出特性分支：`git checkout -b feat/issue-003-substrate-scope`；
3. 按 `docs/roadmap_and_plan.md` 中 `ISSUE-003` 的 `T3.1 → T3.4` 依次实现并补充回归测试。

---

## 7. 参考文件索引
- 产品路线图、技术方案与子任务拆解：[roadmap_and_plan.md](file:///W:/Desktop/桌面/Chemchat/chemchatv3/ChemChat1.0/docs/roadmap_and_plan.md)
- 详细开发历程与阶段总结：[项目进度与优化方向.md](file:///W:/Desktop/桌面/Chemchat/chemchatv3/项目进度与优化方向.md)
- 有机反应式 IUPAC/ACS 诊断标准：[方程式书写问题及建议.md](file:///W:/Desktop/桌面/Chemchat/chemchatv3/运行实例/方程式书写问题及建议.md)
- 项目基础说明：[README.md](file:///W:/Desktop/桌面/Chemchat/chemchatv3/ChemChat1.0/README.md)
