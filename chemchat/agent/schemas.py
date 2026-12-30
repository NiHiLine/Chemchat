"""Tool Schema 定义与本地小模型紧凑 Schema 压缩。"""
from __future__ import annotations

from ..data import PRESETS

_ITEM = {"type": "object", "properties": {
    "name": {"type": "string", "description": "化合物的可读英文名称（用于 PubChem 查询及默认英文标题；即使同时提供了 smiles，也必须填写可读化学名称，严禁留空或填入 SMILES 串）"},
    "smiles": {"type": "string", "description": "仅用于内部构象解析的 SMILES（不会作为标题显示；自己写 SMILES 时必须先用 check_smiles 核对分子式与手性构型 (cip)）"},
    "label": {"type": "string", "description": "图上结构正下方展示的可读名称（用户要中文名时写中文，或填化合物编号如 3a；当仅靠 smiles 描述新结构时必须提供可读的 label 或 name，严禁填入 SMILES 串）"},
    "sublabel": {"type": "string", "description": "名称下方额外一行（缩写等），一般不需要"},
    "placeholder": {"type": "boolean", "description": "仅当用户明确要求用文本占位符表示未知/通用物种时设为 true；默认 false"},
    "coeff": {"type": "integer", "description": "计量系数(默认1，如2表示2个相同物种)"},
    "coord_template": {"type": "string", "enum": ["square_planar", "octahedral", "tetrahedral", "trigonal_bipyramid", "chair", "metalloporphyrin"], "description": "立体配位/构象模板（平面四方、八面体、四面体、三角双锥、环己烷椅式、金属卟啉）"},
    "template_params": {"type": "object", "description": "模板参数（如 metal, ligands, dative, isomer, net_charge, bracket_charge, substituents, show_ax_eq）"}}}

_RXN_STEP_ITEM = {
    "type": "object",
    "properties": {
        "reactants": {"type": "array", "items": _ITEM, "description": "本步有机主底物列表（第 2 步起接续上一步主产物时可留空或写相同中间体；无机试剂/酸碱/气体/常见小分子酰化或还原试剂严禁放入 reactants）"},
        "products": {"type": "array", "items": _ITEM, "description": "本步产物列表，主产物放首位"},
        "reagents_above": {"type": "array", "items": {"type": "string"}, "description": "箭头上方条目列表：试剂/催化剂/配体/酸碱/小分子酰化试剂（如 [\"dil. HNO3\", \"H2SO4\"]、[\"H2\", \"10% Pd/C\"]、[\"Ac2O\"]），不要再在 reactants 里重复画结构"},
        "conditions_below": {"type": "array", "items": {"type": "string"}, "description": "箭头下方条目列表：溶剂/温度/时间（如 [\"H2O\", \"20 °C\", \"2 h\"]、[\"H2O/AcOH\", \"60 °C\", \"1 h\"]）"},
        "yield": {"type": "string", "description": "收率（如 \"88%\"），无则留空"},
        "arrow_type": {"type": "string", "enum": ["single", "equilibrium", "resonance", "dashed", "retrosynthesis", "failed"],
                       "description": "箭头类型：single(单向), equilibrium(可逆), resonance(共振), dashed(虚线), retrosynthesis(逆合成), failed(未反应/交叉)"},
        "structures_above": {"type": "array", "items": _ITEM, "description": "箭头上方绘制为 2D 结构的试剂/催化剂"},
        "structures_below": {"type": "array", "items": _ITEM, "description": "箭头下方绘制为 2D 结构的试剂/配体"},
    },
    "required": ["products"],
}

TOOLS = [
    {"name": "lookup_compound",
     "description": "按名称在 PubChem 查询化合物，返回 SMILES、分子式、分子量、立体信息。不确定名称是否有效、结构是否是用户想要的时先用它。",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "check_smiles",
     "description": "校验一个 SMILES 是否合法，返回规范化 SMILES、分子式、分子量、立体信息。凡是你自己写的 SMILES，提交前先用它核对分子式。",
     "input_schema": {"type": "object", "properties": {"smiles": {"type": "string"}}, "required": ["smiles"]}},
    {"name": "draw",
     "description": "提交要画的化合物清单或反应式。清单会被立即画进 ChemDraw，没有确认环节，所以必须完整、顺序合理、一次做对。这是最后一个动作。",
     "input_schema": {"type": "object", "properties": {
         "compounds": {"type": "array", "items": _ITEM},
         "reaction": {
             "type": "object",
             "description": "化学反应方程式描述（当用户要求画化学反应方程式时填写）。注意：对于宽泛的反应类型指令（如'皂化反应'、'酯化反应'等），务必优先选择有机化学教科书中最经典、小巧的标准示范反应（如皂化反应选乙酸乙酯+NaOH，严禁选择三油酸甘油酯等巨大复杂分子）",
             "properties": {
                 "reactants": {"type": "array", "items": _ITEM, "description": "反应物列表"},
                 "products": {"type": "array", "items": _ITEM, "description": "产物列表"},
                 "reagents": {"type": "string", "description": "箭头上方标注：催化剂/试剂（如 NaOH, EtOH）"},
                 "conditions": {"type": "string", "description": "箭头下方标注：温度/溶剂/时间等条件（如 80 °C, 2 h）"}
             }
         },
         "reaction_steps": {
             "type": "array",
             "items": _RXN_STEP_ITEM,
             "description": "单步或多步连续反应方程式数组（优先用于多步反应或带收率/箭头类型的反应式）。每步包含 reactants, products, reagents_above, conditions_below, yield, arrow_type。",
         },
         "preset": {"type": "string", "enum": list(PRESETS),
                    "description": "氨基酸的内置清单（已按教科书顺序，含中文名）：standard_20 = 20 种标准氨基酸；proteinogenic_22 = 再加硒代半胱氨酸、吡咯赖氨酸。用了它，compounds 可为空"},
         "preset_language": {"type": "string", "enum": ["zh", "en"], "description": "预设清单的名称语言；用户要中文名时用 zh"},
         "columns": {"type": "integer", "description": "每行结构数。只有用户明确说了才填；不填则按页面大小自动排版"},
         "show_english": {"type": "boolean", "description": "名称下方显示英文名。用户只要中文名时设 false；默认 true"},
         "show_formula": {"type": "boolean", "description": "名称下方显示分子式。严禁主动设为 true，仅当用户提问中明确出现'分子式'或'化学式'时才设为 true；默认 false"},
         "compact_rows": {"type": "boolean", "description": "紧凑行距；用户说\"紧凑\"时设 true"},
         "style": {"type": "string", "enum": ["acs", "rsc", "wiley", "nature"],
                   "description": "期刊排版风格预设：acs (默认 ACS 1996), rsc, wiley, nature"},
         "title": {"type": "string", "description": "仅当用户明确要求标题时填"},
         "revision_of": {"type": "string", "description": "基于[会话记忆]修改最近反应 IR 快照时填对应 IR ID（如 \"ir-1\"）；全新绘图留空"},
         "notes": {"type": "string", "description": "一句话说明：选了哪些、顺序依据、舍去了什么（显示给用户）"}}}},
    {"name": "format_style",
     "description": "按指定学术期刊样式规范化整理当前 ChemDraw 画布或选中对象（修改键长、线宽、字体、化学式上下标及同行对齐）。当用户要求对画布或选区做期刊格式/样式整理时调用此工具。",
     "input_schema": {"type": "object", "properties": {
         "style": {"type": "string", "description": "用户要求的期刊样式名称（如 ACS 1996, RSC, Wiley, Nature 或用户原话提到的期刊名，原样传递不要擅自替换）"},
         "scope": {"type": "string", "enum": ["auto", "selection", "all"],
                   "description": "作用范围：auto(默认，有选区时仅改选区否则全画布), selection(仅选中对象), all(全画布)"},
         "align": {"type": "boolean", "description": "是否同步规整同行垂直居中与箭头安全间距，默认 true"},
         "format_formulas": {"type": "boolean", "description": "是否自动对化学式与离子电荷应用上下标，默认 true"},
         "reset_all_text": {"type": "boolean", "description": "是否强制重置自定义大字号标题与注释字号，默认 false"},
         "notes": {"type": "string", "description": "简要说明"}
     }, "required": ["style"]}},
    {"name": "generate_scope",
     "description": "基于 ChemDraw 当前选区母核或指定母核 SMILES，批量替换 R/R1/R2/X/Ar/* 位点并生成等距对齐的底物拓展表（Substrate Scope Grid），附带自动编号与收率占位符。",
     "input_schema": {"type": "object", "properties": {
         "core_smiles": {"type": "string", "description": "母核 SMILES（含 [R], [R1], [R2], [X], [Ar] 或 * 位点）；当基于当前 ChemDraw 选区生成时可留空"},
         "use_selection": {"type": "boolean", "description": "是否从当前 ChemDraw 选区读取母核（默认 true）"},
         "substituents": {"description": "待替换取代基：单位点时传字符串数组如 [\"H\", \"Me\", \"OMe\", \"Cl\", \"CF3\", \"NO2\"]；多位点时传位点字典如 {\"R1\": [...], \"R2\": [...]}"},
         "replace_group": {"type": "string", "description": "当母核没有 R/X/* 占位符、而是要替换已有卤素/端基（如 \"Br\", \"Cl\", \"I\", \"F\"）时填写该基团符号"},
         "combination": {"type": "string", "enum": ["zip", "product"], "description": "多位点组合模式：zip=一一对应，product=全组合笛卡尔积。用户未明确说明时必须留空，交由程序向用户反问确认"},
         "columns": {"type": "integer", "description": "每行排列的底物数量（如 3）；用户未指定时留空"},
         "label_start": {"type": "string", "description": "起始编号（默认 \"3a\"，也支持 \"1\" 等数字编号）"},
         "yield_placeholder": {"type": "string", "description": "收率占位文本（默认 \"XX% yield\"；不需要时传 \"\"）"},
         "yields": {"type": "array", "items": {"type": "string"}, "description": "用户明确指定了每个底物的具体收率时填写（如 [\"88%\", \"91%\", \"76%\", \"84%\", \"95%\", \"82%\"]）"},
         "show_substituent": {"type": "boolean", "description": "是否在副标签中附带取代基简称（有 yields 时默认 true，显示如 \"t-Bu, 88%\"）"},
         "show_ee": {"type": "boolean", "description": "是否同时标注对映体过量占位符（XX% ee），默认 false"},
         "on_invalid": {"type": "string", "enum": ["skip", "abort"], "description": "遇到非法取代基时的策略：skip=跳过并提示（默认），abort=整表中止"},
         "style": {"type": "string", "description": "期刊排版样式预设，如 ACS 1996, RSC, Wiley, Nature"},
         "header_reaction": {"type": "object", "description": "可选顶部通用反应式（含 reactants, products, reagents_above, conditions_below, arrow_type）"},
         "highlight_substituents": {"type": "boolean", "description": "是否对可变取代基施加克制单色高亮（<=15% 面积），默认 false"},
         "highlight_color": {"type": "string", "description": "可选单色高亮名称（如 blue, red, teal）"},
         "title": {"type": "string", "description": "仅当用户明确要求表格标题时填写（严禁填 SMILES）"},
         "notes": {"type": "string", "description": "简要说明"}
     }, "required": ["substituents"]}},
    {"name": "lint_chemistry",
     "description": "对 ChemDraw 当前画布或选中结构执行化学合理性自检（价键异常、拓扑残点/悬空键/极近未连端点/未闭合环、标签拼写与方向、视觉重叠），并可选对确定性安全项（残点、悬空键、拼写大小写、极近端点）执行一键修复。当用户要求检查结构、化学自检、检查价键、修复残点或修正拼写时调用此工具。",
     "input_schema": {"type": "object", "properties": {
         "scope": {"type": "string", "enum": ["auto", "selection", "all"],
                   "description": "作用范围：auto(默认，有选区时仅检查选区否则全画布), selection(仅选中对象), all(全画布)"},
         "fix": {"type": "boolean", "description": "是否自动修复确定性安全项（孤立残点、悬空键、拼写大小写、极近端点），默认 false（仅报告）"},
         "rules": {"type": "array", "items": {"type": "string", "enum": [
             "valence", "topology", "label", "overlap",
             "style_pub", "bond_geom", "label_iupac", "valence_iupac",
             "charge_stereo", "mech_cycle", "step_balance", "all",
         ]},
                   "description": "要启用的检查规则子集，默认全部启用"},
         "close_tol": {"type": "number", "description": "未连接极近端点的距离合并阈值（单位 pt），默认 3.5"},
         "notes": {"type": "string", "description": "简要说明"}
     }}},
    {"name": "annotate_properties",
     "description": "为 ChemDraw 当前画布或选中结构一键计算并标注 SI 理化性质（mode='si'），生成反应投料当量表（mode='stoichiometry'），或批量终审论文/SI 文件夹下所有 .cdxml（mode='manuscript_audit'：强制先备份再统一样式、化学自检与可选安全修复，生成去重 SI 化合物总表及逐文件校对报告）。",
     "input_schema": {"type": "object", "properties": {
         "mode": {"type": "string", "enum": ["si", "stoichiometry", "manuscript_audit"],
                  "description": "工作模式：si（默认，SI 理化性质标注）、stoichiometry（投料当量表）或 manuscript_audit（论文/SI 文件夹批量终审）"},
         "scope": {"type": "string", "enum": ["auto", "selection", "all"],
                   "description": "作用范围：auto(默认，有选区时仅标注选区否则全画布), selection(仅选中对象), all(全画布)"},
         "fields": {"type": "array", "items": {"type": "string", "enum": ["formula", "mw", "exact_mass", "hrms", "iupac"]},
                    "description": "SI 模式/批量终审性质字段，默认 [\"formula\", \"mw\", \"exact_mass\", \"hrms\"]"},
         "adducts": {"type": "array", "items": {"type": "string"},
                     "description": "HRMS 加合离子列表，如 [\"[M+H]+\", \"[M+Na]+\", \"[M-H]-\"]，默认 [\"[M+H]+\"]"},
         "ion_source": {"type": "string", "description": "离子源标识，默认 ESI"},
         "folder": {"type": "string", "description": "论文/SI 批量终审目标文件夹路径（mode='manuscript_audit' 时必填）"},
         "out_dir": {"type": "string", "description": "可选终审报告与 SI 总表输出目录（默认写回 folder）"},
         "recursive": {"type": "boolean", "description": "批量终审是否递归扫描子目录（默认 true）"},
         "dry_run": {"type": "boolean", "description": "批量终审是否仅预审不改原文件且不写盘（默认 false）"},
         "fix": {"type": "boolean", "description": "批量终审是否自动修复确定性安全项（默认 false，仅明确要求修复时设 true）"},
         "rules": {"type": "array", "items": {"type": "string"}, "description": "批量终审化学自检规则子集，默认全部启用"},
         "export_csv": {"type": "boolean", "description": "批量终审是否额外导出 CSV 格式 SI 总表（默认 false）"},
         "deduplicate": {"type": "boolean", "description": "批量终审是否按 Canonical Isomeric SMILES 跨文件去重（默认 true）"},
         "scale": {"type": "string",
                   "description": "投料表反应规模（如 \"0.5 mmol\", \"500 µmol\", \"100 mg\", \"1.0 g\"）"},
         "stoich_items": {
             "type": "array",
             "description": "投料表物料列表（每项含 name, role[limiting/reactant/reagent/catalyst/ligand/base/acid/oxidant/reductant/additive/solvent/product], 可选 smiles/mw/equiv/mol_pct/mmol/mass_mg/density/purity/molarity/volume_ml/limiting/notes）",
             "items": {
                 "type": "object",
                 "properties": {
                     "name": {"type": "string"},
                     "label": {"type": "string"},
                     "smiles": {"type": "string"},
                     "formula": {"type": "string"},
                     "mw": {"type": "number"},
                     "role": {"type": "string"},
                     "limiting": {"type": "boolean"},
                     "equiv": {"type": "number"},
                     "mol_pct": {"type": "number"},
                     "mmol": {"type": "number"},
                     "mass_mg": {"type": "number"},
                     "density": {"type": "number"},
                     "purity": {"type": "number"},
                     "molarity": {"type": "number"},
                     "volume_ml": {"type": "number"},
                     "notes": {"type": "string"},
                 },
             },
         },
         "expected_yield_pct": {"type": "number", "description": "可选预期收率百分比（0–100，如 85），用于同时计算预期产物质量"},
         "annotate": {"type": "boolean", "description": "是否写入 ChemDraw 画布（默认 true；仅输出 Markdown 表不写画布时设为 false）"},
         "table_format": {"type": "string", "enum": ["latex", "markdown", "plain"],
                          "description": "Markdown 汇总表格式：latex(默认)、markdown 或 plain"},
         "locale": {"type": "string", "enum": ["auto", "en", "zh"],
                    "description": "投料表语言：auto(默认自动)、en、zh"},
         "title": {"type": "string", "description": "可选表格标题，未要求时留空"},
         "style": {"type": "string", "description": "期刊排版样式预设（如 ACS 1996, RSC, Wiley, Nature）"},
         "revision_of": {"type": "string", "description": "基于[会话记忆]修改最近投料表 IR 快照时填对应 IR ID（如 \"ir-1\"）；新建留空"},
         "notes": {"type": "string", "description": "简要说明"}
     }}},
    {"name": "import_structures",
     "description": "批量导入化学结构（SMILES/InChI/CSV/TSV），或从中英文文献实验段/本地文档（.txt/.md/.docx/.pdf）批量抽取多步反应路线、提取 SI 表征并执行 RDKit HRMS 理论 vs 实测核对。",
     "input_schema": {"type": "object", "properties": {
         "source": {"type": "string", "enum": ["text", "file"],
                    "description": "输入来源：text（对话中直接粘贴的内容，默认）或 file（本地文件路径）"},
         "content": {"type": "string",
                     "description": "原样粘贴的批量结构文本或中英文文献实验段/SI 段落（不要改写或丢弃任何行）"},
         "path": {"type": "string", "description": "本地文件路径（source='file' 时必填，支持 .smi/.csv/.tsv/.txt/.md/.docx/.pdf）"},
         "format": {"type": "string", "enum": ["auto", "smiles", "inchi", "csv", "tsv", "txt", "md", "docx", "pdf"],
                    "description": "格式：auto（默认自动识别）、smiles、inchi、csv、tsv、txt、md、docx、pdf"},
         "kind": {"type": "string", "enum": ["structures", "experimental", "literature"],
                  "description": "导入类型：structures（批量结构网格，默认）、experimental（单段英文实验）、literature（多步中英文文献与 SI/HRMS 批量核对）"},
         "title": {"type": "string", "description": "可选标题"},
         "reaction_steps": {
             "type": "array",
             "items": _RXN_STEP_ITEM,
             "description": "从实验段/文献抽取的单步或多步反应步骤数组（reactants/products 放主底物与产物，reagents_above 放试剂/催化剂，conditions_below 放溶剂/温度/时间/气氛，yield 放收率）。",
         },
         "si_entries": {
             "type": "array",
             "description": "可选 SI 表征条目数组（供 RDKit HRMS 理论 vs 实测核对，每项含 code, name, smiles, appearance, melting_point, yield, reported_formula, ion_source, adduct, reported_hrms_calc, reported_hrms_found）",
             "items": {
                 "type": "object",
                 "properties": {
                     "code": {"type": "string"},
                     "name": {"type": "string"},
                     "smiles": {"type": "string"},
                     "appearance": {"type": "string"},
                     "melting_point": {"type": "string"},
                     "yield": {"type": "string"},
                     "reported_formula": {"type": "string"},
                     "ion_source": {"type": "string"},
                     "adduct": {"type": "string"},
                     "reported_hrms_calc": {"type": "number"},
                     "reported_hrms_found": {"type": "number"},
                 },
             },
         },
         "draw_scheme": {"type": "boolean", "description": "文献模式是否将反应路线绘制进 ChemDraw（默认 true；仅抽表与核对 HRMS 不改画布时设为 false）"},
         "extract_si": {"type": "boolean", "description": "文献模式是否执行 SI 表征提取与 RDKit HRMS 核对（默认 true）"},
         "style": {"type": "string", "description": "期刊排版样式预设（如 ACS 1996, RSC, Wiley, Nature）"},
         "table_format": {"type": "string", "enum": ["markdown", "latex", "plain"], "description": "文献汇总表格式：markdown(默认)、latex 或 plain"},
         "locale": {"type": "string", "enum": ["auto", "zh", "en"], "description": "汇总表语言：auto(默认自动)、zh、en"},
         "notes": {"type": "string", "description": "简要说明"}
     }}},
    {"name": "export_structures",
     "description": "将 ChemDraw 当前画布或选中结构导出为 Canonical Isomeric SMILES、InChI、InChIKey、IUPAC 名称、SVG/PNG 图像或 3D 构象文件（MOL/SDF/XYZ，ETKDGv3 + MMFF/UFF 优化并保留 R/S 与 E/Z 立体化学）。",
     "input_schema": {"type": "object", "properties": {
         "scope": {"type": "string", "enum": ["auto", "selection", "all"],
                   "description": "导出范围：auto（默认，有选区时导出选区否则全画布）、selection（仅选中对象）、all（全画布）"},
         "formats": {"type": "array",
                     "items": {"type": "string", "enum": ["smiles", "inchi", "inchikey", "iupac", "svg", "png", "mol", "sdf", "xyz"]},
                     "description": "要导出的格式列表，默认 [\"smiles\", \"inchi\", \"inchikey\"]"},
         "out_dir": {"type": "string", "description": "可选自定义输出目录，留空则使用默认 Exports 目录"},
         "force_field": {"type": "string", "enum": ["auto", "mmff", "uff"],
                         "description": "3D 优化力场：auto（优先 MMFF94，缺参回退 UFF，默认）、mmff、uff"},
         "include_h": {"type": "boolean", "description": "3D 构象导出时是否保留显式氢原子（默认 true）"},
         "notes": {"type": "string", "description": "简要说明"}
     }}},
    {"name": "draw_catalytic_cycle",
     "description": "绘制单催化循环或双循环协同催化机理（支持 3–8+ 节点单环、左右双循环协同桥接 SET/转金属化/公共中间体、节点挂载环外静息态/失活分支 off_cycle、中心两层标题与沿弧基元步名）。",
     "input_schema": {"type": "object", "properties": {
         "nodes": {
             "type": "array",
             "description": "单循环按顺序排列的节点列表（至少 3 个；有机金属配合物或通式中间体可设 placeholder=true 并填可读化学式如 Pd(0)L2、Ar-Pd(II)-Br）",
             "items": {
                 "type": "object",
                 "properties": {
                     "name": {"type": "string", "description": "物种可读名称或化学式（如 Pd(0)L2、Ar-Pd(II)-Br，严禁只填 I/II/III 或原始 SMILES）"},
                     "smiles": {"type": "string", "description": "可选 2D 结构 SMILES"},
                     "label": {"type": "string", "description": "可选环外编号徽标（如 I、II、1）"},
                     "sublabel": {"type": "string", "description": "环外副标签（如氧化态 Pd(II)）"},
                     "placeholder": {"type": "boolean", "description": "纯化学式/文字节点设为 true；2D 结构设为 false"},
                 },
             },
         },
         "edges": {
             "type": "array",
             "description": "与 nodes 等长的有向弧边列表（第 i 条边连接 node[i] -> node[(i+1)%N]）",
             "items": {
                 "type": "object",
                 "properties": {
                     "label": {"type": "string", "description": "沿弧基元步名称（简短单语种，如 OA / MI / RE / β-HE / SET 或 氧化加成）"},
                     "reagents": {"type": "array", "items": {"type": "string"}, "description": "可选条件或试剂文本（如 hν）"},
                     "arrow_type": {"type": "string", "enum": ["single", "equilibrium", "resonance", "dashed", "retrosynthesis"]},
                     "entering": {
                         "type": "array",
                         "description": "从环外切入本步的底物/试剂支路",
                         "items": {
                             "type": "object",
                             "properties": {
                                 "species": {"type": "array", "items": _ITEM},
                                 "text": {"type": "string", "description": "纯文本试剂标注（如 base, H2O）"},
                             },
                         },
                     },
                     "leaving": {
                         "type": "array",
                         "description": "从本步切出离去的产物/副产物支路",
                         "items": {
                             "type": "object",
                             "properties": {
                                 "species": {"type": "array", "items": _ITEM},
                                 "text": {"type": "string", "description": "纯文本副产物标注（如 HX, CO2）"},
                             },
                         },
                     },
                 },
             },
         },
         "direction": {"type": "string", "enum": ["cw", "ccw"], "description": "循环方向：cw（顺时针，默认）或 ccw（逆时针）"},
         "title": {"type": "string", "description": "仅当用户明确要求图标题时填写，默认留空（不要自行编造顶部标题）"},
         "center_label": {"type": "string", "description": "可选环中心主标（如 Suzuki-Miyaura Cycle）"},
         "center_sublabel": {"type": "string", "description": "可选环中心副标（如 Pd(0)/Pd(II) 或 [Ir(ppy)2(dtbbpy)]+）"},
         "off_cycle": {
             "type": "array",
             "description": "挂载在指定节点上的环外静息态/失活/预催化剂活化分支（含 node_index, kind=resting|deactivation|precatalyst|off_cycle, species, label, reagents, arrow_type, side）",
             "items": {
                 "type": "object",
                 "properties": {
                     "node_index": {"type": "integer"},
                     "kind": {"type": "string", "enum": ["resting", "deactivation", "precatalyst", "off_cycle"]},
                     "species": {"type": "array", "items": _ITEM},
                     "label": {"type": "string"},
                     "sublabel": {"type": "string"},
                     "reagents": {"type": "array", "items": {"type": "string"}},
                     "arrow_type": {"type": "string", "enum": ["single", "equilibrium", "resonance", "dashed", "retrosynthesis"]},
                     "side": {"type": "string", "enum": ["auto", "top", "bottom", "left", "right", "outer"]},
                 },
             },
         },
         "cycles": {
             "type": "array",
             "description": "双催化循环的子环数组（长度 2：左环 index 0、右环 index 1；每环含 id, nodes(>=2), edges, direction, center_label, center_sublabel, off_cycle）",
             "items": {
                 "type": "object",
                 "properties": {
                     "id": {"type": "string"},
                     "nodes": {"type": "array", "items": {"type": "object"}},
                     "edges": {"type": "array", "items": {"type": "object"}},
                     "direction": {"type": "string", "enum": ["cw", "ccw"]},
                     "center_label": {"type": "string"},
                     "center_sublabel": {"type": "string"},
                     "off_cycle": {"type": "array", "items": {"type": "object"}},
                 },
             },
         },
         "bridges": {
             "type": "array",
             "description": "双循环间的协同桥接数组（区分 electron_transfer/SET 电子转移 与 group_exchange/transmetallation 基团交换/金属转移，以及 HAT / EnT / shared_node）",
             "items": {
                 "type": "object",
                 "properties": {
                     "kind": {"type": "string", "enum": ["electron_transfer", "group_exchange", "transfer", "set", "transmetallation", "hat", "ent", "shared_node"]},
                     "from_cycle": {"description": "源子环索引 (0/1) 或子环 id"},
                     "from_node": {"type": "integer"},
                     "from_edge": {"type": "integer"},
                     "to_cycle": {"description": "目标子环索引 (0/1) 或子环 id"},
                     "to_node": {"type": "integer"},
                     "to_edge": {"type": "integer"},
                     "label": {"type": "string"},
                     "reagents": {"type": "array", "items": {"type": "string"}},
                     "arrow_type": {"type": "string", "enum": ["single", "equilibrium", "resonance", "dashed", "retrosynthesis"]},
                     "species": {"type": "array", "items": _ITEM},
                 },
             },
         },
         "style": {"type": "string", "description": "期刊排版样式预设，如 ACS 1996, RSC, Wiley, Nature"},
         "revision_of": {"type": "string", "description": "基于[会话记忆]修改最近催化循环 IR 快照时填对应 IR ID（如 \"ir-1\"）；全新绘图留空"},
         "notes": {"type": "string", "description": "简要说明"}
     }}},
    {"name": "edit_canvas",
     "description": "对 ChemDraw 当前画布或选中对象执行原地差量局部微调（不重排其他对象）：替换选中/指定分子片段（质心锚定）、修改反应条件/标签/标题文本（支持化学式自动上下标）、或按倍率/长度/增量缩放反应箭头。当用户要求把某结构换成另一个结构、修改某段文字/温度/收率/试剂、或拉长/缩短箭头时调用此工具。",
     "input_schema": {"type": "object", "properties": {
         "operations": {
             "type": "array",
             "description": "按顺序执行的局部微调操作列表（至少 1 项）",
             "items": {
                 "type": "object",
                 "properties": {
                     "op": {"type": "string", "enum": ["replace_fragment", "update_text", "resize_arrow"],
                            "description": "操作类型：replace_fragment(替换分子片段)、update_text(修改文本)、resize_arrow(缩放箭头)"},
                     "target_id": {"type": "string", "description": "选区上下文中给出的精确对象 ID（如 '12'）"},
                     "target_index": {"type": "integer", "description": "多候选消歧时用户回复的序号（从 1 开始）"},
                     "target_text": {"type": "string", "description": "update_text 无选区时用于定位目标的原文片段"},
                     "target_name": {"type": "string", "description": "replace_fragment 无选区时用于定位目标的原化合物名或标题"},
                     "target_smiles": {"type": "string", "description": "replace_fragment 无选区时用于定位目标的原 SMILES"},
                     "new_smiles": {"type": "string", "description": "replace_fragment 新结构的规范化 SMILES（自己写时请先 check_smiles）"},
                     "new_name": {"type": "string", "description": "replace_fragment 新结构的英文/中文名称"},
                     "new_label": {"type": "string", "description": "replace_fragment 可选：同步更新单分子组下方的标题文本"},
                     "old_text": {"type": "string", "description": "update_text 仅局部替换文本中的某个子串时填写；全段替换则留空"},
                     "new_text": {"type": "string", "description": "update_text 替换后的完整文本或新子串"},
                     "format_formulas": {"type": "boolean", "description": "update_text 是否自动将化学式与电荷转为上下标，默认 true"},
                     "scale": {"type": "number", "description": "resize_arrow 长度缩放倍率（如 1.3 或 0.8）"},
                     "length_pt": {"type": "number", "description": "resize_arrow 目标绝对长度（单位 pt，如 90）"},
                     "delta_pt": {"type": "number", "description": "resize_arrow 长度增量（单位 pt，可正可负，如 +20 或 -15）"},
                     "anchor": {"type": "string", "enum": ["center", "tail", "head"], "description": "resize_arrow 锚点：center(默认居中缩放)、tail(固定箭尾)、head(固定箭头)"}
                 },
                 "required": ["op"]
             }
         },
         "use_selection": {"type": "boolean", "description": "是否优先作用于当前 ChemDraw 选区（默认 true）"},
         "notes": {"type": "string", "description": "简要说明"}
     }, "required": ["operations"]}},
    {"name": "history_control",
     "description": "控制 ChemChat 的多步撤销/重做历史栈（支持一次撤销或重做 N 步，或列出操作历史）。当用户用自然语言要求撤销、撤回、回退、重做或查看操作历史时调用此工具。",
     "input_schema": {"type": "object", "properties": {
         "action": {"type": "string", "enum": ["undo", "redo", "list"], "description": "undo=撤销、redo=重做、list=查看历史"},
         "steps": {"type": "integer", "description": "撤销或重做的步数（>= 1，默认 1）"},
         "notes": {"type": "string", "description": "简要说明"}
     }, "required": ["action"]}},
    {"name": "draw_mechanism",
     "description": "绘制反应机理基元步与出版级机理原语（过渡态自适应方括号 [ ... ]‡、共振结构 [ A ↔ B ]、虚线部分成键/断键、⊕/⊖ 形式电荷圆圈、δ+/δ- 偶极、• 自由基点，支持线性或分支多步基元机理，以及经典人名反应模板一键展开）。",
     "input_schema": {"type": "object", "properties": {
         "template": {"type": "string", "description": "经典/人名反应机理模板名（sn2, e2, aldol, diels_alder, friedel_crafts_acylation, fischer_esterification, claisen_condensation, suzuki_miyaura）；填 template 时可省略 stages"},
         "substituents": {"type": "object", "description": "模板可变位点取代基映射（如 {\"Nu\": \"CN-\", \"R\": \"Me\", \"LG\": \"OTs\"} 或 {\"Ar1\": \"Ph\", \"Ar2\": \"4-FC6H4\", \"X\": \"Cl\"}）"},
         "stages": {
             "type": "array",
             "description": "机理阶段列表（按基元步顺序排列；每项含 id, kind(species/ts/resonance), species, label, partial_bonds, annotations, bracket_charge）",
             "items": {
                 "type": "object",
                 "properties": {
                     "id": {"type": "string", "description": "阶段唯一标识，如 s1, ts1, int1"},
                     "kind": {"type": "string", "enum": ["species", "ts", "resonance"], "description": "阶段类型：species(普通物种/中间体), ts(过渡态[…]‡), resonance(共振杂化[A↔B])"},
                     "species": {"type": "array", "items": _ITEM, "description": "本阶段包含的物种结构数组（resonance 至少 2 项；过渡态有 partial_bonds 时建议单条目用点号拼接完整多组分映射 SMILES，如 [OH-:1].[CH3:2][Br:3]）"},
                     "label": {"type": "string", "description": "阶段下方标题（如 TS-1, INT-1）"},
                     "sublabel": {"type": "string", "description": "副标签"},
                     "partial_bonds": {
                         "type": "array",
                         "description": "过渡态虚线部分成键/断键（用 SMILES 原子映射号定位，禁止猜原子序号）",
                         "items": {
                             "type": "object",
                             "properties": {
                                 "a_map": {"type": "integer"},
                                 "b_map": {"type": "integer"},
                                 "kind": {"type": "string", "enum": ["forming", "breaking", "partial"]},
                             },
                             "required": ["a_map", "b_map"],
                         },
                     },
                     "annotations": {
                         "type": "array",
                         "description": "额外机理原语符号（δ+/δ-/⊕/⊖/•，按 atom_map 定位；kind=ts 时禁止再填 ts，且 δ± 与 ⊕/⊖ 不混排）",
                         "items": {
                             "type": "object",
                             "properties": {
                                 "symbol": {"type": "string", "enum": ["plus_circle", "minus_circle", "delta_plus", "delta_minus", "radical", "ts"]},
                                 "atom_map": {"type": "integer"},
                                 "position": {"type": "string"},
                             },
                             "required": ["symbol"],
                         },
                     },
                     "bracket_charge": {"type": "string", "description": "方括号外总体电荷角标（如 -, +, 2-）"},
                     "coord_template": {"type": "string", "enum": ["square_planar", "octahedral", "tetrahedral", "trigonal_bipyramid", "chair", "metalloporphyrin"], "description": "立体配位/构象模板（ISSUE-016）"},
                     "template_params": {"type": "object", "description": "模板参数（如 metal, ligands, dative, substituents）"},
                     "curved_arrows": {
                         "type": "array",
                         "description": "电子推动弯箭头（2e全箭头或1e鱼钩半箭头）；端点用 atom_map/bond_maps/smarts/site 确定性定位，严禁猜原子序号",
                         "items": {
                             "type": "object",
                             "properties": {
                                 "from": {"description": "起点：原子 {atom_map:1} 或键中点 {bond_maps:[2,3]} 或语义 {site:\"anion\"|\"pi_bond\"|\"radical\", smarts:\"...\", species_index:0}"},
                                 "to": {"description": "终点：原子 {atom_map:2} 或键中点 {bond_maps:[2,3]} 或语义 {site:\"electrophile\"|\"carbonyl_c\"|\"leaving_group\", smarts:\"...\"}"},
                                 "electrons": {"type": "integer", "enum": [1, 2], "description": "2=双电子全箭头(默认)，1=单电子鱼钩半箭头"},
                                 "arrow_head": {"type": "string", "enum": ["full", "half_left", "half_right", "auto"]},
                                 "side": {"type": "string", "enum": ["auto", "up", "down", "left", "right"]},
                             },
                             "required": ["from", "to"],
                         },
                     },
                 },
                 "required": [],
             },
         },
         "arrows": {
             "type": "array",
             "description": "阶段间基元步箭头列表（线性机理可省略自动串联；分支机理必传 from_stage/to_stage）",
             "items": {
                 "type": "object",
                 "properties": {
                     "from_stage": {"type": "string"},
                     "to_stage": {"type": "string"},
                     "arrow_type": {"type": "string", "enum": ["single", "equilibrium", "resonance", "dashed", "retrosynthesis"]},
                     "reagents_above": {"type": "array", "items": {"type": "string"}},
                     "conditions_below": {"type": "array", "items": {"type": "string"}},
                     "yield": {"type": "string"},
                     "branch": {"type": "string", "enum": ["main", "upper", "lower"]},
                 },
                 "required": ["from_stage", "to_stage"],
             },
         },
         "layout": {"type": "string", "enum": ["linear", "branched", "gallery"], "description": "布局模式：linear(线性串联)、branched(分支分叉) 或 gallery(无箭头并排展示)"},
         "charge_style": {"type": "string", "enum": ["superscript", "circled"], "description": "全局电荷样式：superscript(默认上标+/-)或circled(圆圈⊕/⊖)"},
         "title": {"type": "string", "description": "仅当用户明确要求图标题时填写，默认留空（不要自行编造顶部标题）"},
         "style": {"type": "string", "description": "期刊排版样式预设，如 ACS 1996, RSC, Wiley, Nature"},
         "revision_of": {"type": "string", "description": "基于[会话记忆]修改最近机理 IR 快照时填对应 IR ID（如 \"ir-1\"）；全新绘图留空"},
         "notes": {"type": "string", "description": "简要说明"},
     }}},
    {"name": "draw_energy_profile",
     "description": "绘制机理自由能剖面图（DFT ΔG 矢量台阶图），支持单路径与多路径对比（默认纯黑白灰阶+实虚线区分，仅显式 color_paths=true 启用 Okabe–Ito 配色；共享起终态自动去重）、自动决速步 ΔG‡ 能垒双箭头标注、kcal/mol 与 kJ/mol 单位及期刊样式。",
     "input_schema": {"type": "object", "properties": {
         "states": {
             "type": "array",
             "description": "单路径简写：严格按反应坐标顺序排列的能级态数组（至少 2 个，严禁调换用户态顺序），每项含 label（态名，如 R、INT1、TS1、P）、energy（相对自由能数值，如 0.0、-4.5、18.4）、可选 kind（auto/minimum/ts）与 sublabel",
             "items": {
                 "type": "object",
                 "properties": {
                     "label": {"type": "string"},
                     "energy": {"type": "number"},
                     "kind": {"type": "string", "enum": ["auto", "minimum", "ts"]},
                     "sublabel": {"type": "string"},
                 },
                 "required": ["label", "energy"],
             },
         },
         "paths": {
             "type": "array",
             "description": "多路径对比数组（如 Catalyzed vs Uncatalyzed），每条路径含 name（路径名称）与 states（>=2 个能级态数组，严禁调换顺序）",
             "items": {
                 "type": "object",
                 "properties": {
                     "name": {"type": "string"},
                     "states": {"type": "array", "items": {"type": "object"}},
                 },
                 "required": ["states"],
             },
         },
         "unit": {"type": "string", "enum": ["kcal/mol", "kJ/mol"], "description": "自由能单位：kcal/mol（默认）或 kJ/mol"},
         "show_barriers": {"type": "boolean", "description": "是否自动标注决速步能垒 ΔG‡ 双箭头，默认 true"},
         "color_paths": {"type": "boolean", "description": "是否对路径着色（默认 false，单/多路径均为纯黑白灰阶输出；仅当用户明确要求彩色时才设为 true 启用 Okabe–Ito 色盲安全配色）"},
         "y_label": {"type": "string", "description": "可选自定义纵轴标题（默认按期刊体例自动输出 ΔG (kcal/mol) 或 ΔG [kJ mol⁻¹]）"},
         "x_label": {"type": "string", "description": "可选自定义横轴标题（默认 Reaction Coordinate / 反应坐标）"},
         "title": {"type": "string", "description": "仅当用户明确要求图标题时填写，默认留空"},
         "style": {"type": "string", "description": "期刊排版样式预设，如 ACS 1996, RSC, Wiley, Nature"},
         "revision_of": {"type": "string", "description": "基于[会话记忆]修改最近自由能剖面图 IR 快照时填对应 IR ID（如 \"ir-1\"）；全新绘图留空"},
         "notes": {"type": "string", "description": "简要说明"},
     }}},
]

def _short_desc(text: str, max_len: int = 18) -> str:
    s = (text or "").strip().splitlines()[0].strip()
    for sep in ("。", "；", "（"):
        if sep in s:
            head = s.split(sep, 1)[0].strip()
            if head:
                s = head
    return s[:max_len].rstrip("，,、:：")


_COMPACT_FIELD_HINTS = {
    "preset": "仅氨基酸用，否则不填",
    "reaction_steps": "步骤数组[{...}]",
    "stages": "阶段数组[{id,kind,species,partial_bonds,annotations}]",
    "states": "[{label,energy,kind}]",
    "paths": "[{name,states}]",
    "off_cycle": "[{node_index,kind,species}]",
    "cycles": "[{id,nodes,edges}]",
    "bridges": "[{kind,from_cycle,to_cycle}]",
    "stoich_items": "[{name,role,equiv,mol_pct,density,purity,molarity}]",
    "si_entries": "[{code,name,smiles,adduct,reported_hrms_found}]",
}


def _compact_schema(node: object, _depth: int = 0, _prop_name: str = "") -> object:
    if isinstance(node, list):
        return [_compact_schema(item, _depth + 1) for item in node]
    if not isinstance(node, dict):
        return node
    if _depth >= 3 and node.get("type") == "object" and "properties" in node:
        props = node.get("properties") or {}
        if "smiles" in props:
            return {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "smiles": {"type": "string"},
                    "label": {"type": "string"},
                },
            }
        if "a_map" in props:
            return {
                "type": "object",
                "properties": {
                    "a_map": {"type": "integer"},
                    "b_map": {"type": "integer"},
                    "kind": {"type": "string"},
                },
            }
        if "atom_map" in props and "symbol" in props:
            return {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "atom_map": {"type": "integer"},
                },
            }
        if _depth >= 4:
            return {"type": "object"}
    out: dict = {}
    for k, v in node.items():
        if k == "description":
            if _prop_name in _COMPACT_FIELD_HINTS:
                out[k] = _COMPACT_FIELD_HINTS[_prop_name]
            continue
        if k == "required" and _depth >= 2:
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: _compact_schema(pv, _depth + 1, pk) for pk, pv in v.items()}
        elif k == "items":
            if _prop_name in ("states", "paths", "off_cycle", "cycles", "bridges", "stoich_items", "si_entries"):
                out[k] = {"type": "object"}
            else:
                out[k] = _compact_schema(v, _depth + 1)
        else:
            out[k] = v
    return out

def _tools_openai(tools=None, *, compact: bool = False):
    out = []
    for t in (tools or TOOLS):
        desc = _short_desc(t["description"], 24) if compact else t["description"]
        params = _compact_schema(t["input_schema"]) if compact else t["input_schema"]
        out.append({"type": "function", "function": {"name": t["name"], "description": desc, "parameters": params}})
    return out
