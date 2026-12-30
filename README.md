# ChemChat：一句话，直接在 ChemDraw 里画结构式

在 ChemDraw 上方浮一个小面板，输入一句话（例如"所有天然氨基酸的结构，附带中文名称"），发送。
结构会**直接画进你打开的 ChemDraw 文档**，一个个出现，然后自动整理排版，没有任何确认环节。

## 先看这里：哪些验证过，哪些没有

| 部分 | 状态 |
|---|---|
| 规划（DeepSeek / 本地模型）、化学解析（本地词典 + PubChem 缓存 + RDKit）、排版、版面检查、位置修正、读回核对、面板逻辑 | 配有全量无头自动化单元测试套件 |
| 与 ChemDraw 的对话（`driver/com_port.py`） | 已在 **ChemDraw 23.1.1 64-bit** 真实环境验证通过，带仿真假 COM 回归测试 |

**已知教训**：第一份真实诊断报告显示，导出和所有插入都因为一行 `GetIDsOfNames(name)[0]` 失败——真实 pywin32 对单个名字返回
整数，而假 ChemDraw 当时返回的是列表，把这个错误假设掩盖了。现在假对象已改成与真实 pywin32 一致，并有变异检查确认
回归测试会失败。所以"假 ChemDraw 测试通过"仍然不等于"真实 ChemDraw 上可用"，**以 `diagnose.bat` 的报告为准**。

假 ChemDraw（`tests/fakecom.py`）刻意复现了真实踩过的故障：错误格式的静默成功、刚改完读到旧计数、
`ActiveDocument` 偶尔为 `None`、粘贴后被挪到视图中央、移动方向相反、对象比估计的大、ChemDraw 卡死。
但真实 ChemDraw 是否完全如此，只有真的跑一遍才知道。所以**第一次请先运行 `diagnose.bat`**。

## 快速开始（Windows）

1. 安装 Python 3.10+（勾选 Add to PATH，自带 tkinter），安装 ChemDraw 桌面版。
2. 打开 ChemDraw，**新建一个空白文档**。
3. 双击 `diagnose.bat`。它会往文档里放一个很小的测试结构（乙醇），测试：连得上哪个 ProgID、
   哪种插入格式有效、位置是否被保留、能否读到边界、移动是否生效、方向是否相反。
   结果写成 `%APPDATA%\ChemChat\diagnose_report.json`（不含你的文档内容）。**请把它发给开发者。**
4. 双击 `run.bat`（首次会安装 rdkit 和 pywin32）。面板出现在 ChemDraw 窗口右上角。
5. 点 `···` → 设置，填 DeepSeek API Key。然后输入一句话，回车。

## 它怎么工作

```
一句话 ─▶ DeepSeek：一次给出完整清单（顺序合乎逻辑、名称语言听你的）
        ─▶ PubChem 并行查 SMILES + RDKit 画 2D 坐标（手性有 CIP 校验）
        ─▶ 按页面大小排版（自动选列数；每列按本列最宽取宽度；末行居中；不缩放结构）
        ─▶ 逐个插入 ChemDraw（每个单元 = 结构 + 名称，一次插入 = 一个组，名称跟着结构走）
             · 每次插入后核对原子数；格式不对就换下一种
        ─▶ 读回真实位置 → 修正（按原子坐标精确测量，位置对时零移动；移动方向相反会自动补偿）
        ─▶ 检查重叠/出页 → 有就按真实尺寸重排
        ─▶ 把 ChemDraw 里的文档导出，读回我们画的结构，与 SMILES 比对（含手性）
```

- **不动你已有的内容**：新内容放在已有内容的下方；操作前自动备份到 `<输出目录>\backups`
  （ChemDraw 的撤销对 COM 发起的编辑无效，所以备份是必须的）。
- **一键撤销与多步历史控制（Multi-Step Undo / Redo）**：支持在 `···` 菜单、输入框为空时按 `Ctrl+Z` / `Ctrl+Y`（或 `Ctrl+Shift+Z`）、输入 `/undo [N]` / `/redo [N]`，以及直接用自然语言（如 `撤销两步`、`重做 2 步`、`回到刚才修改之前`）连续撤销或逐级重做最近 20 步画布操作；支持通过 `查看历史`、`/history`、`Ctrl+H` 或 `···` 菜单查看操作历史，失败请求或反问确认不会破坏已有撤销历史。
- **UI Slash 快捷栏与零 LLM 延迟确定性命令（Slash Commands & Autocomplete Bar）**：
  - 在面板输入框键入 `/` 即自动弹出无抢焦点紧凑下拉补全栏（支持一级命令与二级样式名/开关/Profile/加合离子补全，`Up`/`Down` 切候选与既有输入历史零冲突，`Tab`/`Enter` 补全或执行，`Escape` 收起，鼠标单击选中）。
  - 内置 12 条零 LLM 延迟确定性命令：`/style`（一键期刊样式整理）、`/lint`（化学自检与 `--fix` 安全修复）、`/si`（SI 理化性质标注与 `--table-only` 仅出表，小号 75% 附注字体、`1.20×` 舒适行距、斜体 *m/z* 折行与多列防碰撞避让）、`/stoich`（投料当量表快捷生成）、`/audit`（论文/SI 文件夹批量终审，支持含空格引号与 Windows 路径）、`/memory`（会话实体/缩写查看、声明与清空）、`/privacy`（保密离线模式切换）、`/profile`（多配置方案切换）、`/undo`、`/redo`、`/history` 与 `/help`；**无需配置 API Key、无需联网或在保密离线模式下均可秒级直达执行**，完整接入 20 步 Undo/Redo 与 Markdown 汇总表一键复制，未知或非法 Slash 命令给出相似建议且绝不误发大模型。
- **底物拓展表批量生成（Substrate Scope）**：
  - 支持基于 ChemDraw 当前选区母核或指定 SMILES，批量替换 `R`、`R1`、`R2`、`X`、`Ar`、`*` 位点或指定卤素端基（如 `Br`、`Cl`、`I`、`F`）。
  - 内置常见取代基缩写库（`H`、`Me`、`Et`、`t-Bu`、`Ph`、`2-Naph`、`OMe`、`CF3`、`NO2`、`CO2Et`、`NMe2`、`Boc`、`OTs`、`OTBS`、`Bpin` 等）并支持任意 SMILES 挂载；自动固定母核朝向、手性中心构型与末端 `CF₃` 紧凑缩合标签。
  - 采用 `(4, 3)` 列优选等距防重叠网格、**同行共享母核水平对齐**与左边界安全保护，支持自动编号（`3a–3z` 续 `3aa…`、或 `1–20`）、精简取代基与收率/ee 标注（含化学式下标）、可选顶部通式反应 Header、可选克制单色取代基高亮（默认纯黑白）、多位点组合方式确认，以及连续单页画布与离线 `.cdxml` 降级。
- **云端、本地与保密大模型**：支持一键预设 **DeepSeek / Google AI Studio (Gemini)** 云端服务以及本机 **Ollama / vLLM / LM Studio**，提供 `/v1/models` 模型自动探测、`<think>...</think>` 推理块自动剥离与非严格 `tools` 协议 JSON 兜底；支持「云端模型 ↔ 本地模型（保密）」多 Profile 切换与 `confidential_mode` 全局出网硬拦截（详情见下方 [保密科研与离线私有化部署](#保密科研与离线私有化部署)）。
- **期刊排版风格预设与一键样式规范化**：
  - 内置 `ACS 1996`（默认）、`RSC (1 Column)`、`RSC (2 Column)`、`Wiley`、`Nature Research`（含 17 色出版调色板）、`Adv. Synth. Catal.`（Arial 原子标签 + Times New Roman 标题双字体）与 `SYNTHESIS / SYNLETT` 共 7 套与 ChemDraw 23.1.1 原生样式表校准的期刊预设（`chemchat/presets/styles.json` Schema v2.0，向下兼容 `%APPDATA%\ChemChat\styles.json` 自定义扩展）。
  - 支持一句话对当前选区或全画布执行**原地期刊样式规范化**：统一键长、线宽、粗键宽、双键间距、链角、字体与字号（完整保留混合颜色与局部粗体，自动按字符级中英脚本分片避免宋体回退），自动对化学式下标、`S_N1`/`S_N2`/`E1`/`E2` 机理记号、斜体 $h\nu$、真排版减号 `−`、离子电荷上标及 ACS 1996 构型/位次前缀排版；保持可逆双箭 `⇌` 整体重合居中、同行物种底标基线齐平与单页宽度归一，放大字号时自动展开箭头堆叠条件行并避让相邻标题，整次格式化支持单步 `Undo` 完全还原。
- **规范化单步与多步化学反应式**：
  - 支持自然语言生成单步或连续多步反应路线：自动识别中英文化学名/简写分子式/SMILES 并遵循提示词语言（中文指令自动保留清晰非粗体中文标签与斜体定位符如 *N*-甲基）、全路线 MCS 骨架朝向锁定与芳环竖边对齐、非环季碳与多字符可见键保护、串联去重相邻步骤中间体、发射原生 `<scheme><step>`、支持箭上/箭下 2D 试剂结构与 6 种反应箭头（单向 `single`、可逆 `equilibrium`、共振 `resonance`、虚线 `dashed`、逆合成 `retrosynthesis`、失败 `failed`）；3 步 4 分子路线优先单行紧凑排布或严格 2×2 列对齐，实时不可用时自动降级为反应式 `.cdxml` 文件。
- **选区感知与对话式原地局部微调（Conversational Iterative Editing）**：
  - 可通过 `···` 菜单「读取当前选区」或在提示词中提及选区，自动采集选中对象的 ID、类型、边界框、SMILES（含 `R`/`R1`/`X` 位点）、文本与箭头长度。
  - 支持基于选区或条件定位执行**原地差量局部微调**（非目标对象坐标零位移）：**MCS 朝向保真替换分子片段**（基于 RDKit MCS 与杂原子加权 Kabsch 对齐固定母核朝向不旋转、自动匹配原键长并同步更新中英文富文本标题）、**原地修改文本**（支持局部子串或整段替换，自动对化学式、中文混排公式与电荷应用上下标）以及**缩放反应箭头**（支持倍率/目标长度/增量、三种锚点及上下条件同步平移）；无选区且画布命中多个候选对象时，自动列出编号反问确认，确认前绝不改动画布。
- **会话化学记忆与 IR 级多轮增量编辑（Session Chemical Memory）**：
  - 单会话内自动维护化学实体账本（`1a`、`INT-2`、`TS-1` 等编号 ↔ 名称 ↔ SMILES ↔ 画布对象 ID）及口头自定义缩写（如 `Ar 统一指 4-MeOC6H4`），全链路本地离线解析并在后续画图与多步反应中自动展开。
  - 支持多轮对话基于最近生成的反应路线或催化循环执行 IR 级增量微调（如修改单步条件、更换催化金属与顺逆时针方向），自动补全未改动参数并在原位原子替换重排，且与 20 步 Undo/Redo 栈同步回滚/重做。
- **化学合理性自检、IUPAC 出版商体检与一键修复（Chemistry Linter & Quick Fix）**：
  - 在原有价键异常、拓扑残留、标签拼写与视觉重叠 4 大基础规则组之上，扩展 **6 大 IUPAC 2008 与出版商规则组（35 条可执行规则）**，覆盖字号/线宽/栏宽底线、色盲安全色检出、键长/双键间距/可见键/季碳键角、共线碳/中文字体/机理记号下标、五价硝基与有机金属配合物总电荷体检、多电荷加圈/混用电荷风格，以及过渡态括号与弯箭头电子源/碰撞校验。
  - **只读步级守恒、价态安全修复与一键后续芯片**：支持步级质量、同位素与净电荷守恒检查（只报告缺失副产物或电荷差，绝不静默补画）；端点自动合并内置价态与闭环拓扑双端守卫及修复前沙盒预检回滚，绝不误焊满价环碳；检查发现可安全修复项或局部编辑命中多候选歧义时，面板结果区直接展示轻量一键操作芯片（如「一键修复」「确认 1. …」）并支持自适应高度可滚动查看完整多行报告，画布修改支持单步 `Undo` 完整还原。
- **SI 理化性质一键标注（SI Property Annotator）**：
  - 支持对当前选区或全画布自动计算并标注 Hill System 分子式（含规范上下标）、分子量（MW）、精确质量（Exact Mass）、HRMS 加合离子（`[M+H]+`、`[M+Na]+`、`[M+K]+`、`[M+NH4]+`、`[M-H]-`、`[M+Cl]-` 等，严格计入电子质量修正）及可选 IUPAC 名称；重复标注自动原地更新防重复，含 `R`/`Ar` 或聚合物括号结构优雅跳过，同步导出 Word/LaTeX 兼容的 Markdown 汇总表（支持在 `···` 菜单一键复制），画布修改支持单步 `Undo` 还原。
- **投料当量表与实验记录联动（Stoichiometry Table & ELN Linkage）**：
  - 支持选中一步反应式、直接传入物种清单或结合会话记忆，输入主底物规模（`mmol` 或 `mg`/`g`）与各物料当量、`mol%` 催化剂、液体密度（`g/mL`）、纯度（`%`）或溶液摩尔浓度（`M`）及预期收率，按十进制四舍五入与 3 位有效数字精确计算 **MW (`g/mol`) / Equiv / mmol / Mass (`mg`/`g`) / Volume (`µL`/`mL`，`< 1.0 mL` 自动切 `µL`) / 理论产量**；内置离线无机盐/金属配合物/水合物分子量解析，保密离线模式下零公网出流可用。
  - **ELN 与画布双输出**：一键输出可直接复制贴入 ELN / Word / LaTeX 的 Markdown 投料表（支持仅出表不写画布），并可选以出版级纯黑白三线表（双行 `MW / (g/mol)` 表头、自动细分 `Catalyst`/`Base`/`Acid`/`Solvent`、中文物料自动全中文化、物理量 `*d*` 与 `*n*-BuLi` 斜体）原子写入反应式下方；多轮修订当量或催化剂用量时**自动原地替换表格并同步刷新上方反应箭头条件**，兼容 ACS/RSC/Wiley/Nature 期刊样式切换（反应式与表格等宽对齐）、化学自检零误报、20 步 `Undo/Redo` 及离线 `.cdxml` 降级。
- **论文 / SI 文件夹批量终审与化合物总表生成（Manuscript & SI Batch Audit）**：
  - 支持无头批量扫描指定论文或 SI 文件夹下全部 `.cdxml` 文件（顶层或递归，自动跳过 `backups/` 与隐藏目录，单文件损坏容错记录不中断整批），无需启动 ChemDraw 也不影响当前画布与 20 步 Undo/Redo 历史，保密离线模式下全程零公网出流可用。
  - **先备份再修改与三合一批量流水线**：写回前强制将待修改原文件完整备份至 `<目录>/backups/audit_<时间戳>/`（保留原相对目录结构，并支持 `dry_run` 只读预审零写盘）；逐文件依次执行一键期刊样式统一（ACS 1996 / RSC / Wiley / Nature 等，放大字号防跨词折行并支持散落独立多分子画布紧凑网格重排）、化学合理性全面体检（含 Sₙ2 背面进攻方向与过渡态赤道立体氢校验及可选安全项自动修复）与 SI 理化性质汇总。
  - **双产物结构化输出**：自动在目标目录或指定输出目录生成 ① 整篇论文 SI 化合物总表（Markdown `.md` + 可选 `.csv`，含 Hill 分子式、MW、Exact Mass、多加合离子 HRMS 与 Canonical Isomeric SMILES，自动按立体保真 SMILES 跨文件去重并记录出处文件名，R/Ar/聚合物片段优雅跳过，并同步至面板一键复制）与 ② 逐文件终审校对报告（汇总扫描数、备份路径、样式前后变化、Linter 修复前后 Error/Warning 对比、重复化合物清单及异常文件详情）。
- **多源化学格式双向打通与文献实验段批量抽取（Import / Export & Literature Batch Extraction）**：
  - **批量结构导入与文献多步/SI 抽取**：支持粘贴或读取本地文件（`.smi`/`.csv`/`.tsv`/`.txt`/`.md`/`.docx`/`.pdf`；`.docx` 纯标准库零依赖解析段落与表格，`.pdf` 可选轻依赖 `pypdf` 缺失时自动给出安装提示与纯文本粘贴降级）中的批量结构或中英文长篇 Experimental Section 实验段；自动按 `General Procedure` / `Step` / `Compound` / 中文步骤切分并抽取多步反应式（自动共溶剂斜杠归一、中文本地化条件体例与化学条件禁区提示），经由对位/联苯水平拉平、MCS 朝向锁定与多步贪心两行紧凑排版一次性原子写入画布，同时生成带 RDKit 理论 vs 实测 HRMS 偏差核对（`ΔmDa` / `ppm` 与分子式比对）的结构化 ELN / SI Markdown 总表并同步写入会话记忆账本（支持仅抽表不写画布及单步 `Undo`）。
  - **多格式与 3D 构象导出**：支持将当前选区或全画布导出为 Canonical Isomeric SMILES、InChI、InChIKey、IUPAC 名称、SVG / PNG 图像及 3D 初始构象（MOL / SDF / XYZ，`ETKDGv3` + `MMFF94`/`UFF` 力场优化并严格回检保留 R/S 与 E/Z 立体化学），默认保存至 `%USERPROFILE%\Documents\ChemChat\exports\<时间戳>\`。
- **催化循环与反应机理模板（Catalytic Cycle Builder v3）**：
  - 默认纯黑白科研出版风格（按需支持 Okabe–Ito 色盲安全双色），支持单循环紧凑单栏与**双循环协同催化拓扑**（自动均衡双环半径、正交水平 `SET` 弧线耦合桥接、非面向自由基桥自动转配对支路、步骤名默认外置与全局零叠字、化学式防连字符断行、全链路中文底物名称一致防英文覆写、跨环/跨轮卤素一致性防串台，以及切向贴环外支路与预催化剂正交活化箭）。
  - 整组原子写入支持期刊样式等比缩放、化学自检零误报、多轮原地修订、无选区蓝框残留与 20 步 `Undo/Redo`，离线时自动降级为 `.cdxml` 文件。
- **机理出版级原语、电子推动弯箭头、人名反应模板与立体配位/构象模板（Mechanism & Named Reaction Templates）**：
  - 支持默认全图统一裸上标电荷（显式支持圆圈不混用）、物种前置化学计量系数（如 `Br₂ → 2 Br•`）、单源原生自由基点、轻量化弯箭头（含同阶段双弧互斥避让、内部 `[OH+]`/`[NH+]` 竖直堆叠氢电荷避让）与镜面对称鱼钩半箭头、水平虚线部分键三角双锥 Sₙ2 过渡态（自动守恒方括号总电荷与 `δ⁻/δ⁺/δ⁻`、严禁过渡态内画弯箭头）、**Sₙ2 3D 楔/虚楔伞形构型翻转（Walden Inversion）**、正向 `H₃O⁺` 与线性/分支竞争机理排版。
  - **人名反应与经典机理模板一键展开**：内置 `chemchat/presets/mechanisms.json` 首批 8 套经典/人名反应机理模板（**Sₙ2、E2、Aldol、Diels-Alder [4+2]、Friedel-Crafts 酰基化、Fischer 酯化、Claisen 缩合、Suzuki-Miyaura 催化循环**），支持中英文名一键展开或按用户指定底物/取代基/亲核试剂/离去基/配体自动原子级挂载并保真弯箭头与虚键位点，支持通过 `%APPDATA%\ChemChat\mechanisms.json` 自定义扩展与覆盖。
  - **立体配位与构象模板**：原生支持平面四方（区分 *cis*/*trans*，中性 L 型配体画配位箭头 `→`、X 型阴离子配体画共价键）、八面体（含 `ppy`/`bpy`/`en` 真实五元螯合环与带电方括号 `[Ir(ppy)₂Cl₂]⁻`）、四面体、三角双锥、带 `ax`/`eq` 标注的环己烷椅式构象及金属卟啉模板，支持独立无箭头水平并列陈列；操作完成自动清除选中态并同步连续画布防灰色分页虚线。
- **机理自由能剖面图（DFT ΔG 矢量台阶图）**：
  - 支持输入反应坐标各态（`R`、`INT1`、`TS1`、`P` 等）相对自由能（`kcal/mol` 或 `kJ/mol`）及催化/非催化、选择性竞争等多路径对比，一键生成 ChemDraw 原生可编辑矢量台阶图（粗水平能级短线、正体 `Δ` + 斜体 *G*、真排版减号 `−`、立体下标斜体 **P***endo* / **P***exo* 与紧凑纵轴刻度）；单/多路径默认采用 100% 纯黑白/无彩灰阶出版风格（实黑 vs 虚灰图例同源绑定，按需显式启用 Okabe–Ito 彩色）。
  - 自动标注决速步（RDS）与基元能垒 `ΔG‡`（优先上升侧直连前序极小值，拥挤时智能回退下降侧）并执行势能面拓扑守卫与化学自检（防中间体顺序颠倒直连）；支持 ACS `ΔG (kcal/mol)` ↔ Wiley `ΔG [kJ mol⁻¹]` 期刊样式一键互转、多轮会话记忆原地增量修订、20 步 `Undo/Redo` 及离线 `.cdxml` 草稿降级。
- **化学缩写本地词典、离线简写分子式解析与持久化缓存**：
  - 内置常见有机配体、保护基（含 `BocHN`/`CbzHN`/`OCF3`/`B(OH)2` 等反转缩写与 InChI 往返核对）、催化剂、试剂与溶剂词典，并新增纯 Python **离线简写分子式解析器**（无需联网即可直接解析 `PhB(OH)2`、`Et3N`、`Me3SiCl`、`PhCH2Br` 等常见有机试剂），搭配 `%APPDATA%\ChemChat\pubchem_cache.json` 持久化缓存大幅降低断网与弱网依赖。
- **实时走不通会降级**：没有 pywin32、没装 ChemDraw、或 ChemDraw 不接受任何插入格式时，
  退回"生成整页 .cdxml 再用 ChemDraw 打开"，并在面板与结果元数据中明确标明离线草稿状态（未经过 ChemDraw 原生渲染）。
- **桌面连接自愈与只读不抢焦点**：只读检查、导出与选区读取不会强行抢占你当前使用的其他应用窗口；ChemDraw 意外关闭或断开后自动探活重连；卡在文字编辑或对话框时超时自动按 Esc 脱困并支持分层超时与连接重置，不会让面板一直停在 Thinking。

## 保密科研与离线私有化部署

面向企业涉密化合物研发、高保密实验室及断网工作站，ChemChat 提供零公网数据外泄的全链路离线能力：

1. **全局出网硬拦截（`confidential_mode`）**：
   - 在设置窗口勾选「**保密离线模式**」、切换至「**本地模型（保密）**」Profile，或设置环境变量 `CHEMCHAT_CONFIDENTIAL_MODE=1` 后，全局出网网关将硬阻断 **PubChem** 名称/反查请求以及一切公网 LLM 端点（含模型列表探测），仅放行本机或局域网私有服务（`localhost`、`127.0.0.1`、`::1`、`*.local` 与内网私有 IP）。
   - 任何模块尝试触发公网请求时都会立即中止并给出明确中文拦截提示；开启期间所有结构解析仅使用**本地化学缩写/配体词典**、**本地持久化缓存（`pubchem_cache.json`）**、**内置氨基酸/常用库**及 **RDKit** 本地计算。
2. **本地大模型深度适配（Ollama / vLLM / LM Studio）**：
   - 设置弹窗内置 **Ollama**（`http://127.0.0.1:11434/v1`）、**vLLM**（`http://127.0.0.1:8000/v1`）、**LM Studio**（`http://127.0.0.1:1234/v1`）一键预设按钮，本地/局域网请求自动绕过系统代理并优先 IPv4 回环（避免开启代理或禁用 IPv6 时的 `localhost` 冲突）；本地部署无需填写 API Key，点击「刷新模型 ⟳」即可自动探测 `/v1/models`（Ollama 同时兼容 `/api/tags`）。
   - 使用前请先启动本地推理后台服务（例如运行 Ollama 桌面版或 `ollama serve`），无需预先手动进入 `ollama run` 交互对话——ChemChat 发送请求时会自动按需拉起对应模型。
   - **本地模型规格建议**：ChemChat 需要模型理解化学名称/SMILES 并输出结构化工具调用 JSON，最低建议使用 **7B–8B（Q4 量化，约 5–6 GB 显存）** 的现代工具调用/指令微调模型（如 `qwen2.5:7b`、`qwen2.5-coder:7b`、`qwen3:8b`）；8 GB 显存或 16 GB+ 内存推荐 7B–14B，16 GB+ 显存推荐 14B–32B 以获得更稳定的化学反应与复杂命名准确率（过小的 1B–3B 模型容易出现 JSON 格式或化学结构幻觉）。
   - 自动剥离 DeepSeek-R1、QwQ、Qwen3 等本地推理模型输出的 `<think>...</think>` / `<thinking>...</thinking>` 思考块，避免干扰画布输出或面板提示。
   - 对未开启原生 Function Calling 或不支持 `tools` 请求参数的本地模型/服务，自动降级为提示词 JSON 协议，并从 `<tool_call>...</tool_call>`、Markdown 代码块或正文中兜底解析工具调用，完整驱动 14 项核心绘图与编辑能力。
3. **多 Profile 快速切换与配置兼容（`schema_version: 2`）**：
   - `%APPDATA%\ChemChat\config.json` 升级至 `schema_version: 2` 并向下兼容旧版 v1 配置，默认内置「**云端模型**」与「**本地模型（保密）**」两套配置方案；可通过面板 `···` 菜单或设置弹窗一键切换，开启保密模式时标题栏自动显示 `🔒` 状态徽标。
   - 每个 Profile 独立保存模型地址、默认模型、样式及密钥，Windows 下均自动通过当前用户 DPAPI 加密存储。
4. **离线词典与缓存预热建议**：
   - 常见配体（`PPh3`、`XPhos`、`BINAP`）、保护基（`Boc`、`OTf`、`Bpin`、`OTBS`）、试剂与溶剂已内置本地词典，零出网直接解析；对于内部代号或冷门骨架，可直接描述或提供 SMILES 交由本地 RDKit 校验渲染，或在联网环境提前运行一次批量查询将常用分子预热写入 `%APPDATA%\ChemChat\pubchem_cache.json` 后整体拷贝至离线工作站。

## 用法示例

- **化合物网格绘制**：
  - `所有天然氨基酸的结构，附带中文名称`
  - `尿液的主要成分`
  - `布洛芬、萘普生和对乙酰氨基酚，显示分子式`
  - `咖啡因和阿司匹林，每行两个`
- **单步与多步反应方程式**：
  - `苯甲醛和丙酮在 NaOH/EtOH 条件下室温反应 2h 生成查尔酮，收率 88%；随后在 Pd/C、H2 条件下还原 4h 得到产物，收率 95%`
  - `苯酚硝化生成对硝基苯酚，催化氢化得对氨基苯酚，再与乙酸酐反应生成对乙酰氨基酚`
- **一键期刊样式规范化**：
  - `按 ACS 1996 规范整理当前画布，统一化学式上下标并对齐反应行`
  - `把选中的结构改成 RSC 格式并水平对齐`
  - `将当前反应路线转为 Wiley 期刊样式`
- **底物拓展表批量生成**：
  - `以对位取代的苯乙酮（4-R-acetophenone）为母核生成底物拓展表，将 R 分别替换为 H、Me、OMe、Cl、CF3、NO2，每行 3 个，编号 3a–3f，下方预留收率占位符`
  - `以当前选中的分子为母核，将苯环对位的 Br 替换为 t-Bu、Ph、2-naphthyl、CO2Et、NMe2、OTBS，每行 3 个，编号 4a–4f，分别标注收率 88%、91%、76%、84%、95%、82%`
  - `以 (S)-1-苯乙醇为母核，在苯环对位引入 H、F、Me、OMe、CF3、CN，生成 2 行 3 列底物拓展表，编号 5a–5f，预留收率和 ee 占位符`
- **化学合理性自检与一键修复**：
  - `检查一下当前画布的化学结构`
  - `帮我一键修复画布里的拼写和残点问题`
  - `只检查我选中的结构`
- **SI 理化性质一键标注**：
  - `帮我标注当前画布分子的分子式、分子量、精确质量和 HRMS`
  - `把 HRMS 改成同时标注 [M+Na]+ 和 [M+K]+`
  - `只计算当前画布的 SI 理化性质并生成汇总表，不要写入画布`
- **投料当量表与实验记录联动（Stoichiometry）**：
  - `针对当前选中的反应式，以 4-溴苯甲醛 0.5 mmol 为主底物，苯硼酸 1.2 equiv、Pd(OAc)2 5 mol%、K2CO3 2.0 equiv，生成投料当量表并标注理论产量（预期收率 88%），写入画布下方`
  - `把刚才的投料表放大到 2.0 mmol，Pd(OAc)2 改为 2 mol%`（自动原地替换表格并同步刷新上方反应箭头条件）
  - `生成中文投料表（0.5 mmol）：4-甲氧基溴苯（98% 纯度，密度 1.494 g/mL）、4-三氟甲基苯硼酸 1.25 equiv、四(三苯基膦)钯 Pd(PPh3)4 3 mol%、碳酸铯 Cs2CO3 2.0 equiv、产物 4-甲氧基-4'-三氟甲基联苯，预期收率 92%`
  - `只输出 Markdown 投料表不写画布：4-溴联苯 1.0 mmol（95% 纯度）、n-BuLi 1.1 equiv（2.5 M 己烷溶液）、TMEDA 5 mol%（密度 0.775 g/mL）、DMF 1.5 equiv（密度 0.944 g/mL）、THF 5.0 mL`
- **论文 / SI 文件夹批量终审与化合物总表生成**：
  - `只读预审 D:\paper\schemes 下的论文 cdxml 文件（不修改原文件），按 Wiley 样式检查并汇总 SI 化合物总表`
  - `把 D:\paper\schemes 文件夹下所有 cdxml 统一成 Wiley 样式，执行化学自检并自动修复安全项，按 [M+H]+ 和 [M+Na]+ 生成去重后的 SI 化合物总表（含 CSV）和终审报告`
- **多源格式导入、文献批量抽取与导出**：
  - `帮我批量导入这些 SMILES：CCO ethanol / C[C@H](N)C(=O)O L-alanine / InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H`
  - `导入 D:\data\compounds.csv 中的结构`
  - `把这段英文 Experimental Section 画成反应式：To a solution of benzaldehyde in dry THF under N2 was added NaBH4 at 0 °C. The mixture was stirred for 2 h to afford benzyl alcohol in 85% yield.`
  - `读取 D:\papers\supporting_info.docx，批量抽取里面的多步合成路线画到 ChemDraw，并生成带 HRMS 实测与理论偏差核对的 SI Markdown 总表`
  - `只从上面这段中文实验步骤中抽取 SI 表征与 HRMS 偏差核对表（Markdown），不要画到画布上`
  - `把选中的结构导出 SMILES、InChIKey、SDF 和 XYZ`
- **催化循环与反应机理**：
  - `画一个顺时针 4 步 Suzuki-Miyaura 钯催化偶联循环：Pd(0)L2 经溴苯氧化加成生成 Ar-Pd(II)-Br，再与苯硼酸转金属化并放出 B(OH)3 生成 Ar-Pd(II)-Ar'，最后还原消除得到联苯并再生 Pd(0)L2，环中心标注 Suzuki Cycle`
  - `画一个可见光 Photoredox / Ni 协同双催化循环：左环为 [Ir(ppy)2(dtbbpy)]+ 光催化循环（hν 激发、还原猝灭生成 •CH3），右环为 Ni 催化循环（含预催化剂 Ni(II)Br2 还原活化与 Ni(I) 二聚体失活分支），两环通过 SET (e-) 桥接联动`
  - `画一个 Pd/Cu 协同 Sonogashira 双催化循环：左环为 Pd(0)/Pd(II) 循环（含 Pd(0)L4 静息态），右环为 Cu(I) 助催化循环，两环通过金属转移与 I- 返回反向平行双箭头耦合`
  - `用逆时针方向画一个三步烯烃氢化催化循环：Rh(I)L2 与 H2 氧化加成生成 H2Rh(III)L2，乙烯插入生成 H-Rh(III)(Et)L2，还原消除放出 C2H6`
  - `画一个 9 节点的循环反应机理，节点分别为 A1 到 A9，顺时针排列`
  - `画一个经典 SN2 反应机理` / `画一个 CN- 与对甲苯磺酸乙酯（Et-OTs）的 SN2 反应机理`
  - `画一个苯甲酸与苯甲醇的 Fischer 酯化机理` / `画一个氯苯与 4-甲氧基苯硼酸的 Suzuki-Miyaura 催化循环，配体用 PPh3`
  - `绘制溴甲烷与氢氧根发生 SN2 取代的线性反应机理：第一阶段为 OH- + CH3Br（带双电子推动弯箭头），第二阶段为过渡态 [HO···CH3···Br]‡（带虚线部分成键/断键与总电荷 -），第三阶段为 CH3OH + Br-`
  - `画 Br2 在光照 hν 条件下的均裂机理，用单电子鱼钩半箭头表示`
  - `画丙酮烯醇负离子的共振贡献式，并用双电子弯箭头标出电子转移`
  - `画叔丁基溴溶剂解经叔丁基碳正离子分叉生成 SN1 醇产物（上支路）和 E1 烯烃产物（下支路）的分支反应机理` → `把上支路反应条件改为 H2O, 50 °C，并在画布上原地更新`
- **机理自由能剖面图（DFT ΔG 矢量台阶图）**：
  - `画一张 DFT 自由能剖面图（kcal/mol）：R 0.0，INT1 -4.5，TS1 16.8，INT2 -8.2，TS2 11.4，P -22.6，标注能垒`
  - `在此基础上把单位改为 kJ/mol，并增加一条非催化对比路径 Uncatalyzed：R 0.0，TS1' 110.9，P -94.6` → `按 Wiley 期刊样式规范化整理当前画布`
  - `绘制选择性竞争自由能图（kJ/mol）：Major (endo) 为 R 0.0 → TS1 72.5 → P_endo -38.6，Minor (exo) 为 R 0.0 → TS2 89.4 → P_exo -24.1`
- **对话式局部微调与多步历史控制**：
  - `（框选反应物）把选中的结构换成甲苯`
  - `把 20 °C 改成 80 °C，加入 H2SO4`
  - `把箭头拉长 30%`
  - `（取消选区）把结构换成萘`（触发多候选编号确认，回复 `1` 后仅替换第 1 个结构）
  - `查看历史` / `撤销两步` / `重做`
- **会话记忆与多轮增量编辑**：
  - `Ar 统一指 4-MeOC6H4` → `画 Ar-Br 和 Ph-B(OH)2 的 Suzuki 反应，产物标为 3a`
  - `把第 2 步加上加热`（基于最近反应路线自动补全并原地替换）
  - `把循环里的 Pd 换成 Ni 并改逆时针`（基于最近催化循环同步换金属与方向）

列数只有你明确说了才会指定，否则按页面大小自动排。

## 代码结构

```
app.py / run.bat / diagnose.bat
chemchat/
  presets/
    styles.json       内置 7 套 ChemDraw 23.1.1 校准期刊预设（Schema v2.0）与 Okabe–Ito 色板
    mechanisms.json   内置 8 套经典/人名反应机理模板（支持 %APPDATA%\ChemChat\mechanisms.json 扩展）
  mechanism_templates.py 人名反应/经典机理模板加载、取代基自动挂载与展开引擎
  geom/           统一真实字体度量（Windows GDI + 兜底查表）与线段/矩形/圆弧几何原语
  xml_emit/       统一 CDXML 文档头、字体/色表与样式驱动箭头发射器
  agent/          云端/本地 LLM 规划子包（Schema、提示词、参数归一化、工具守卫与客户端）
  config.py       多 Profile 配置（schema_version: 2、DPAPI 加密）与 confidential_mode 出网网关
  probe.py        Ollama / vLLM / LM Studio 本地预设与 /v1/models 模型探测
  ir/             纯 Python 中间表示与参数校验子包（反应式、催化循环、机理与工具 IR）
  memory.py       会话化学实体账本、口头缩写离线解析与 IR 增量回填/原地替换
  compounds.py    名称 → SMILES 解析（本地词典 + 离线简写分子式解析 + PubChem 缓存 + 内置兜底 + 手性校验）
  formula_parser.py 纯 Python 洁净室简写分子式解析器（如 PhB(OH)2、Et3N、Me3SiCl、PhCH2Br）
  coord_templates.py 立体配位与构象模板引擎（平面四方、双齿螯合八面体、四面体、三角双锥、椅式构象、金属卟啉）
  prepare.py      清单 → 待画单元（含 2D 立体构型回检）
  placement.py    页面感知的网格排版（含共享母核水平对齐）、版面检查、位置修正量（纯几何）
  driver/
    port.py       与 ChemDraw 对话的最小接口
    com_port.py   COM 适配器（死代理探活自愈、分层超时、UTF-8 写入、只读不抢焦点与隔离文档导出）
    pngutil.py    零依赖 PNG 编解码、非空像素校验与 300 dpi 多通道导出
    worker.py     COM 专用 STA 线程：分层超时、按 Esc 脱困、操作耗时追踪与卡死恢复
    session.py    统一整块原子事务（含串组自愈与防覆盖备份）与原地样式/修复写回
    payload.py    把单元写成可插入的数据
    winutil.py    按 CSWFrame 匹配窗口、发 Esc、稳定前置与进程探活（ctypes）
  styles.py       JSON 驱动期刊样式加载器（支持 %APPDATA%\ChemChat\styles.json 扩展）
  richtext.py     统一富文本引擎（化学式下标/上标、ACS 1996 构型与位次斜体、机理符号）
  style_apply.py  CDXML DOM 样式规范化引擎（选区/全画布、可逆箭整体对齐、底标基线齐平与单页归一）
  linter.py       化学合理性自检与确定性安全修复（35 条规则 + 端点合并价态/闭环守卫与沙盒预检）
  properties.py   SI 理化性质一键标注（Hill 分子式、MW/Exact Mass/HRMS、防重标注与 Markdown 汇总表）
  manuscript_audit.py  论文 / SI 文件夹无头批量终审引擎（强制先备份、批量统一样式/自检安全修复、立体保真跨文件去重 SI 总表 MD/CSV 与逐文件审校报告）
  stoichiometry.py & stoichiometry_render.py  投料当量表引擎（十进制高精度计算、离线无机/配合物 MW、ELN Markdown、纯黑白三线表与反应箭头双向同步）
  io_bridge.py & lit_extract.py  多源化学格式双向打通与文献实验段批量抽取（SMILES/InChI/CSV/TSV、.txt/.md/.docx 零依赖与 .pdf 懒导入抽取多步反应、RDKit HRMS 偏差核对、SI Markdown 总表及多格式/3D 导出）
  reactions.py    单步与多步化学反应方程式排版
  mechanism/      机理出版级原语子包（过渡态括号/虚键/3D Walden 翻转/弯箭头与分支基元步排版）
  energy_profile.py 机理自由能剖面图引擎（DFT ΔG 矢量台阶图、多路径黑白/Okabe–Ito 对比与能垒避障）
  cycle/          催化循环 v3 子包（单/双循环协同拓扑、正交桥接、全弧线避障与富文本排版）
  scope.py        底物拓展表批量生成（母核位点解析、CF3 缩合、同行母核对齐网格与编号）
  selection.py    ChemDraw 富选区与画布对象采集（ID/类型/bbox/SMILES/文本/箭头）
  patcher.py      CDXML 差量 DOM Patch 引擎（MCS 朝向保真替换、文本上下标、箭头缩放与多候选确认）
  runner/         业务编排子包（核心编排 + 反应/循环/机理/画布工具处理器；降级与多步撤销）
  filemode.py     离线文件模式降级（含结构化 unrendered_draft 草稿标记）
  selfcheck.py    把 CDXML 读回成分子，与 SMILES 比对
  ui/controller.py  面板逻辑（多步 Undo/Redo、自然语言历史控制、记忆同步与后续操作芯片）；ui/panel.py  Tk 视图（可滚动多行结果与一键芯片）；ui/slash.py  Slash 快捷命令解析与自动补全引擎
  diagnose.py     真实 ChemDraw 行为诊断（含 UTF-8 写入、Graphics 清理与只读不抢焦点探测）
scripts/          门禁预检（check_gate.py）、实机 300 dpi 视觉冒烟画廊（smoke_live.py）与打包脚本（package_release.py，生成 dist/ChemChat-v1.1.0-win-portable.zip 与 .sha256）
tests/            无头自动化单元测试套件与 Gate 6 客观黄金几何门禁；fakecom.py 是假 ChemDraw
```

## 测试

```
python -m unittest discover -s tests -v
```
装了 RDKit 的机器会多跑端到端测试：20 种氨基酸经过真实化学解析 → 插入假 ChemDraw →
读回 → 与 SMILES 比对（含手性），以及盐、药物、核苷酸等。

## 隐私与日志

标准模式下仅发送你输入的那句话和（需要时）化合物名称/SMILES 至所选模型与 PubChem；**开启保密离线模式后严禁一切公网出流**，仅与你配置的本机或局域网私有模型通信。
**不会**发送你的 ChemDraw 文档内容。API Key 默认不保存；勾选"记住"时会存到 `%APPDATA%\ChemChat\config.json`（Windows 下自动使用当前用户 DPAPI 加密保护，多 Profile 独立加密）。运行诊断日志位于 `%APPDATA%\ChemChat\chemchat.log`。

## 致谢

与 ChemDraw 的对话方式参考了 [live-chemdraw-mcp](https://github.com/MALeitch/live-chemdraw-mcp) 的 `AGENTS.md`
（作者在 ChemDraw 26 / Windows 11 上逐条验证并记录的 COM 事实：`Objects.Data` 的用法与"静默失败"、
文档级集合、撤销无效、说明文字是游离对象、卡死与恢复等）。本项目只借鉴了这些事实，代码是自己写的。
