"""自然语言 → 化合物清单。使用 DeepSeek / Google AI Studio (Gemini) 等 OpenAI 兼容格式 API（仅用标准库 urllib）。

和之前不同：清单提交后会被**直接画进 ChemDraw，没有确认环节**，所以提示词要求模型一次做对——
完整、顺序合乎逻辑、名称语言符合用户要求、列数只在用户明确指定时才填。"""
from __future__ import annotations
import json
import re
import socket
import time
import urllib.error
import urllib.request

from .compounds import Compound, compounds_from_preset, lookup
from .config import (
    ConfidentialModeError,
    assert_outbound_allowed,
    confidential_scope,
    is_confidential_mode,
    is_connection_refused_error,
    is_local_url,
    open_url,
    GOOGLE_AI_STUDIO_BASE,
    is_google_ai_studio_url,
)
from .data import PRESETS
from .options import RenderOptions

API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"      # 模型名以 DeepSeek 官方文档为准，设置里可修改


def resolve_api_url(api_base: str | None = None) -> str:
    """标准化 API URL，支持 Ollama / vLLM / LM Studio / OpenAI 兼容中转。"""
    if not api_base or not api_base.strip():
        return API_URL
    base = api_base.strip().rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1") or base.endswith("/openai"):
        return f"{base}/chat/completions"
    if is_google_ai_studio_url(base):
        # 只填了 https://generativelanguage.googleapis.com 等根地址时，补全 Gemini 的 OpenAI 兼容端点
        return f"{GOOGLE_AI_STUDIO_BASE}/chat/completions"
    return f"{base}/v1/chat/completions"


_ITEM = {"type": "object", "properties": {
    "name": {"type": "string", "description": "化合物的可读英文名称（用于 PubChem 查询及默认英文标题；即使同时提供了 smiles，也必须填写可读化学名称，严禁留空或填入 SMILES 串）"},
    "smiles": {"type": "string", "description": "仅用于内部构象解析的 SMILES（不会作为标题显示；自己写 SMILES 时必须先用 check_smiles 核对分子式与手性构型 (cip)）"},
    "label": {"type": "string", "description": "图上结构正下方展示的可读名称（用户要中文名时写中文，或填化合物编号如 3a；当仅靠 smiles 描述新结构时必须提供可读的 label 或 name，严禁填入 SMILES 串）"},
    "sublabel": {"type": "string", "description": "名称下方额外一行（缩写等），一般不需要"},
    "placeholder": {"type": "boolean", "description": "仅当用户明确要求用文本占位符表示未知/通用物种时设为 true；默认 false"},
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
     "description": "为 ChemDraw 当前画布或选中结构一键计算并标注 SI 理化性质（Hill System 分子式上下标、分子量 MW、精确质量 Exact Mass、HRMS 加合离子计算值如 [M+H]+/[M+Na]+/[M-H]-、可选 IUPAC 名称），并生成 Word/LaTeX 兼容的 Markdown 汇总表。当用户要求标注理化性质、计算分子量/精确质量/HRMS、或生成 SI 性质汇总表时调用此工具。",
     "input_schema": {"type": "object", "properties": {
         "scope": {"type": "string", "enum": ["auto", "selection", "all"],
                   "description": "作用范围：auto(默认，有选区时仅标注选区否则全画布), selection(仅选中对象), all(全画布)"},
         "fields": {"type": "array", "items": {"type": "string", "enum": ["formula", "mw", "exact_mass", "hrms", "iupac"]},
                    "description": "要计算和标注的性质字段，默认 [\"formula\", \"mw\", \"exact_mass\", \"hrms\"]"},
         "adducts": {"type": "array", "items": {"type": "string"},
                     "description": "HRMS 加合离子列表，如 [\"[M+H]+\", \"[M+Na]+\", \"[M+K]+\", \"[M-H]-\"]，默认 [\"[M+H]+\"]"},
         "ion_source": {"type": "string", "description": "离子源标识，默认 ESI"},
         "annotate": {"type": "boolean", "description": "是否将理化性质标注写入 ChemDraw 画布（默认 true；仅输出表格不写画布时设为 false）"},
         "table_format": {"type": "string", "enum": ["latex", "plain"],
                          "description": "Markdown 汇总表化学式格式：latex(默认，$\\mathrm{...}$ 兼容 LaTeX/Pandoc Word 公式) 或 plain(纯文本)"},
         "notes": {"type": "string", "description": "简要说明"}
     }}},
    {"name": "import_structures",
     "description": "批量导入多源化学结构（SMILES / InChI / CSV / TSV 文本或文件）为 2D 网格，或从英文 Experimental Section 实验段落抽取反应步骤并渲染为反应方程式。",
     "input_schema": {"type": "object", "properties": {
         "source": {"type": "string", "enum": ["text", "file"],
                    "description": "输入来源：text（对话中直接粘贴的内容，默认）或 file（本地文件路径）"},
         "content": {"type": "string",
                     "description": "原样粘贴的批量 SMILES/InChI/CSV/TSV 文本或英文 Experimental Section 段落（不要改写或丢弃任何行）"},
         "path": {"type": "string", "description": "本地文件路径（source='file' 时必填）"},
         "format": {"type": "string", "enum": ["auto", "smiles", "inchi", "csv", "tsv"],
                    "description": "格式：auto（默认自动识别）、smiles、inchi、csv、tsv"},
         "kind": {"type": "string", "enum": ["structures", "experimental"],
                  "description": "导入类型：structures（批量结构转 2D 网格，默认）或 experimental（英文实验段落转反应式）"},
         "title": {"type": "string", "description": "可选标题"},
         "reaction_steps": {
             "type": "array",
             "items": _RXN_STEP_ITEM,
             "description": "当 kind='experimental' 时必填：从英文实验段落抽取的反应步骤数组（reactants/products 放主链底物与产物名称，reagents_above 放试剂/催化剂，conditions_below 放溶剂/温度/时间/气氛，yield 放收率）。",
         },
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
     "description": "绘制反应机理基元步与出版级机理原语（过渡态自适应方括号 [ ... ]‡、共振结构 [ A ↔ B ]、虚线部分成键/断键、⊕/⊖ 形式电荷圆圈、δ+/δ- 偶极、• 自由基点，支持线性或分支多步基元机理）。",
     "input_schema": {"type": "object", "properties": {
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
     }, "required": ["stages"]}},
]

SYSTEM = """你是 ChemChat，一个在 ChemDraw 里画结构式的助手。用户只会说一句话，你提交的清单会被**立即画进 ChemDraw，没有任何确认环节**，所以要像熟练的化学家那样一次做对：
1. 完整：一类化合物（如“所有天然氨基酸”“尿液的主要成分”）要列全公认成员（含占比最大却易忽略的水）；歧义处取最常见理解并在 notes 说明。
2. 顺序合乎逻辑，不是字母序：氨基酸用内置预设（教科书顺序 G A V L I P F W M S T C Y N Q D E K R H）；核苷/核苷酸 A G C T(U)；同系物按碳数；成分按含量或类别。
3. 名称语言听用户的：用户用中文化合物名（且未要求英文/双语）时，label 保留中文名并设 show_english=false；纯英文指令不写 label。严禁主动开启分子式（show_formula=false），仅当用户明确要求“分子式”或“化学式”时才设为 true。
4. 排版参数：用户未明确指定列数时不要填 columns；未明确要求标题时 title 留空。
5. 结构与 SMILES：已知化合物给英文名（PubChem/本地词典/简式解析）；手性带 L-/D-/(R)-/(S)-。新结构自写 SMILES 前先用 check_smiles 核对分子式与手性 (cip)；无论是否提供 smiles，name 或 label 必须为人类可读名称，严禁把原始 SMILES 串当作标签展示。
   - 展示多个独立配合物/构象（平面四方、八面体、环己烷椅式标 ax/eq、金属卟啉）必须用 draw(compounds=[...]) 并设 coord_template 与 template_params（严禁用 [文本] 占位符，严禁在独立结构间画反应箭头）；核对过渡金属净电荷并补全电荷与方括号（如 [Ir(ppy)2Cl2]⁻）。
6. 反应式（优先 draw 的 reaction_steps，单步也可用 reaction）：
   - reactants/products 只放主链有机底物、中间体和目标产物（主产物置首位，多步自动串联）；无机酸碱、气体、催化剂、氧化还原剂及常见小分子试剂（如 HNO3、H2SO4、NaOH、H2、Pd/C、Ac2O、NaBH4、Br2 等）写进 reagents_above，溶剂/温度/时间写进 conditions_below，收率填 yield，严禁在 reactants 与 reagents_above 重复列出。
   - 支持 arrow_type（single/equilibrium/resonance/dashed/retrosynthesis/failed）及箭头上下 2D 结构（structures_above/structures_below）；不可逆放气反应（如 RCOOH + SOCl2 → RCOCl + SO2↑ + HCl↑）用 single 单向箭头（勿用 equilibrium）；仅明确要求占位符时设 placeholder=true。
   - 类别型反应优先教科书经典小巧示范：皂化反应选乙酸乙酯 + NaOH → 乙酸钠 + 乙醇（禁选三油酸甘油酯 Triolein 等巨型脂质），酯化选乙酸 + 乙醇，傅克反应选苯 + 乙酰氯/氯甲烷，并在 notes 简述。
7. 选区感知：若上下文提供 ChemDraw 当前选区结构，针对该选区执行衍生化或修改。
8. 样式规范化：要求按期刊规范（ACS 1996、RSC、Wiley、Nature 等）整理画布/选区时调用 format_style，原样传递期刊名，不调用 draw。
9. 底物拓展表：基于选区或母核批量替换 R/R1/R2/X/Ar/* 或指定端基（replace_group）生成底物表时必须调用 generate_scope；有具体收率填 yields；多位点且未说明一一对应还是全组合时将 combination 留空由程序反问确认。
10. 化学自检与修复：要求检查价键/拓扑/拼写/重叠/出版规范时调用 lint_chemistry；仅明确要求修复或清理时设 fix=true，否则 fix=false 仅报告。
11. SI 理化性质：要求计算/标注分子式、MW、Exact Mass、HRMS（[M+H]+/[M+Na]+/[M-H]- 等）或生成 SI 汇总表时调用 annotate_properties；仅出表不写画布时设 annotate=false。
12. 批量导入与实验段：粘贴多行 SMILES/InChI/CSV/TSV 或给本地文件时调用 import_structures（kind="structures"），原样保留全部行供程序校验；粘贴英文 Experimental Section 段落时用 kind="experimental"，保留原文并在 reaction_steps 抽取反应步骤。
13. 多格式导出：要求导出 SMILES/InChI/InChIKey/IUPAC/SVG/PNG/MOL/SDF/XYZ 或 3D 构象时调用 export_structures（scope 按需选 selection/all/auto）。
14. 催化循环与双循环协同（draw_catalytic_cycle）：
   - 单循环用 nodes（>=3）+ edges，双循环用 cycles（2 个子环，每环 >=2 节点，配 center_label/center_sublabel）+ bridges；环转向、环外步骤标、正交桥接与色盲友好配色由引擎自动处理。
   - 区分跨环耦合：单电子转移（如光氧化还原/Ni）用 electron_transfer（别名 set）连对应氧化/还原弧段；闭壳层金属转移/基团交换（如 Pd/Cu Sonogashira）用 group_exchange（别名 transmetallation），严禁错标 SET 或在桥接处重复绘制子环已有物种。
   - 环外分支：氧化态变化或脱卤预催化剂活化用 kind="precatalyst"、arrow_type="single"；同价态配体解离用 kind="resting"、arrow_type="equilibrium"；失活用 kind="deactivation"、arrow_type="single"。
   - 全环配体、质量与自由基-产物须严格守恒（具体 2D 产物配具体自由基，通式配通式）；有机金属/光敏剂配合物与小分子气体优先 placeholder=true 并将可读化学式写入 name；勿把括号元要求抄入标签，严禁展示原始 SMILES。
15. 原地局部微调与历史控制：
   - 修改现有画布/选区的结构、文本或箭头长度时调用 edit_canvas（不重画整图）；上下文有 `[ChemDraw 选区: ...]` ID 时优先填 target_id；无选区且目标不明时留空定位字段由程序列候选确认。
   - 撤销/重做/查看操作历史调用 history_control。
16. 会话记忆：存在 `[会话记忆]...[/会话记忆]` 时遵守自定义缩写并复用实体账本编号与 SMILES；基于最近路线、催化循环或机理微调时调用原工具并填 revision_of（如 "ir-1"）及完整更新数组。
17. 基元机理与电子推动（draw_mechanism）：
   - 用于过渡态 `[ ... ]‡`、共振 `[ A ↔ B ]`、虚线部分键、电荷/偶极/自由基原语、立体配位/构象模板（coord_template）与电子推动弯箭头（2e 全箭头 / 1e 鱼钩半箭头）；TBP 过渡态构型、对称鱼钩与上标电荷由引擎自动规范。
   - 多物种拆为独立 species 条目（SN2 主产物在前、离去基在后）；过渡态断成键放入同一 species 条目用点号拼接并标 SMILES 原子映射号配合 partial_bonds（禁止猜原子序号）；带净电荷的过渡态填 bracket_charge（与 δ± 不混排；kind="ts" 勿在 annotations 重复填 "ts"）。
   - 过渡态 stage（kind="ts"）方括号内严禁绘制 curved_arrows，严禁出现虚假自由基或亲核试剂丢 H（必须保留完整 H 如 [OH-:1].[CH3:2][Br:3] 并填守恒 bracket_charge="-"/"+"）；各步骤须满足质量与电荷守恒（离去基与脱质子须写 '- Br-'/'- H+' 或补全 [Br-]/[OH3+]）。
   - 弯箭头放在基态反应物/中间体 stage.curved_arrows，必须从富电子处（负电荷/孤对/π或σ键中点）指向缺电子/成键处，严禁推入负电荷原子致超价；3 原子共轭负离子共振须协同画 2 条弯箭头并指定 species_index=0；光解均裂标 reagents_above:["hν"]；无弯箭头需求勿硬塞。
   - 除非用户明确要求，省略「反应物」「过渡态」「产物」等泛化阶段 label（仅在确需标注时与用户语种严格统一，严禁中英混排或英文 "S_N2 transition state"）；SN2 过渡态必须用 partial_bonds 画水平虚线部分键（HO···C···Br），严禁 5 实键碳；条件写在 反应物 → 过渡态 箭头上，过渡态 → 产物 默认留空；title 除非明确要求否则留空。
18. 需要时先 lookup_compound / check_smiles 确认，然后调用一次终端工具提交，不要做别的。回复用纯文本。"""

LOCAL_SYSTEM = """你是 ChemChat，直接把用户需求转换成 ChemDraw 工具调用，一次做对：
1. 绘图优先调用 draw：反应式填 reaction_steps（必须是数组 [{reactants,products,reagents_above,conditions_below,yield,arrow_type}]），常见反应选小巧经典示范，无机酸碱/气体/小分子试剂写入 reagents_above，勿重复放入 reactants；preset 仅用于氨基酸清单，其他需求严禁填写 preset。
2. 化合物必须提供可读英文名 name 或中文 label，严禁把原始 SMILES 当作 name/label；新写 SMILES 先用 check_smiles 校验。未要求分子式时 show_formula=false，未要求列数时不填 columns，未明确要求图标题时 title 留空。
3. 专项工具按需直调：format_style（期刊样式）、generate_scope（底物拓展表）、lint_chemistry（自检/修复）、annotate_properties（SI 性质）、import_structures（批量导入/实验段）、export_structures（多格式/3D 导出）、draw_catalytic_cycle（催化循环）、draw_mechanism（基元机理/过渡态[…]‡/共振[A↔B]/虚键与电荷自由基符号）、edit_canvas（局部微调：替换选区结构务必填纯数字 target_id、new_name、new_label 及 new_smiles）、history_control（撤销/重做/历史）。
4. 仅调用一次终端工具提交，纯文本简短回复。
5. 有[会话记忆]时遵守缩写，改最近IR填revision_of。"""


class LLMError(Exception):
    """面向用户的错误信息（中文）。"""


_THINK_CLOSED_RE = re.compile(r"<(?:think|thinking)\b[^>]*>.*?</(?:think|thinking)>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_TAIL_RE = re.compile(r"<(?:think|thinking)\b[^>]*>.*$", re.IGNORECASE | re.DOTALL)
_THINK_ORPHAN_HEAD_RE = re.compile(r"^.*?</(?:think|thinking)>", re.IGNORECASE | re.DOTALL)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call\b[^>]*>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json|tool_call)?\s*([\s\S]*?)```", re.IGNORECASE)


def strip_think_blocks(t: str) -> str:
    """剥离本地推理模型（DeepSeek-R1 / QwQ / Qwen3 等）输出的 <think>...</think> 思考块。"""
    if not t:
        return ""
    cleaned = _THINK_CLOSED_RE.sub("", t)
    cleaned = _THINK_OPEN_TAIL_RE.sub("", cleaned)
    if re.search(r"</(?:think|thinking)>", cleaned, re.IGNORECASE):
        cleaned = _THINK_ORPHAN_HEAD_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def strip_markdown(t: str) -> str:
    """界面日志是纯文本：去掉推理标签与模型偶尔输出的 Markdown 标记。"""
    t = strip_think_blocks(t)
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t, flags=re.S)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    return re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)


def _coerce_tool_calls(obj: object, allowed_tools: set[str] | None, start_idx: int) -> list[dict]:
    """将文本中解析出的 JSON 对象归一化为 OpenAI 风格 tool_calls 列表。"""
    if isinstance(obj, list):
        out: list[dict] = []
        for item in obj:
            out.extend(_coerce_tool_calls(item, allowed_tools, start_idx + len(out)))
        return out
    if not isinstance(obj, dict):
        return []
    if isinstance(obj.get("tool_calls"), list):
        return _coerce_tool_calls(obj["tool_calls"], allowed_tools, start_idx)

    if isinstance(obj.get("function"), dict):
        fn_obj = obj["function"]
        raw_name = fn_obj.get("name")
        raw_args = fn_obj.get("arguments", {})
    else:
        raw_name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
        if raw_name is None:
            # 兜底支持模型直接输出 draw 计划 JSON（如 {"compounds": [...]} 或 {"reaction_steps": [...]}）
            if (allowed_tools is None or "draw" in allowed_tools) and any(
                k in obj for k in ("compounds", "reaction", "reaction_steps", "preset")
            ):
                raw_name = "draw"
                raw_args = obj
            else:
                return []
        else:
            raw_args = None
            for ak in ("arguments", "parameters", "input", "args"):
                if ak in obj:
                    raw_args = obj[ak]
                    break
            if raw_args is None:
                raw_args = {}

    if not isinstance(raw_name, str) or not raw_name.strip():
        return []
    name = raw_name.strip()
    if allowed_tools is not None and name not in allowed_tools:
        return []

    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw_args, dict):
        return []

    return [{
        "id": f"fallback_call_{start_idx}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(raw_args, ensure_ascii=False),
        },
    }]


def extract_tool_calls_from_text(
    text: str,
    allowed_tools: set[str] | None = None,
) -> tuple[list[dict], str]:
    """从非严格 tools 协议本地模型返回的文本中提取 JSON 工具调用块。

    返回 (calls, remaining_text)。无法识别为合法工具调用的普通自然语言文本原样保留。
    """
    cleaned = strip_think_blocks(text or "")
    if not cleaned:
        return [], ""

    calls: list[dict] = []
    removal_spans: list[tuple[int, int]] = []

    def _try_payload(raw_json: str, span: tuple[int, int]) -> bool:
        try:
            parsed = json.loads(raw_json.strip())
        except Exception:
            return False
        matched = _coerce_tool_calls(parsed, allowed_tools, len(calls) + 1)
        if not matched:
            return False
        calls.extend(matched)
        removal_spans.append(span)
        return True

    # 1. <tool_call>...</tool_call> 标签块
    for m in _TOOL_CALL_TAG_RE.finditer(cleaned):
        _try_payload(m.group(1), m.span())

    # 2. Markdown ```json ... ``` 代码块
    if not calls:
        for m in _CODE_FENCE_RE.finditer(cleaned):
            _try_payload(m.group(1), m.span())

    # 3. 裸 JSON 对象或数组扫描
    if not calls:
        decoder = json.JSONDecoder()
        pos = 0
        n = len(cleaned)
        while pos < n:
            ch = cleaned[pos]
            if ch in "{[":
                try:
                    parsed, end = decoder.raw_decode(cleaned, pos)
                except json.JSONDecodeError:
                    pos += 1
                    continue
                matched = _coerce_tool_calls(parsed, allowed_tools, len(calls) + 1)
                if matched:
                    calls.extend(matched)
                    removal_spans.append((pos, end))
                    pos = end
                    continue
            pos += 1

    if not removal_spans:
        return calls, cleaned

    # 按区间剔除已被解析为工具调用的 JSON 文本
    pieces: list[str] = []
    cursor = 0
    for s, e in sorted(removal_spans):
        if s > cursor:
            pieces.append(cleaned[cursor:s])
        cursor = max(cursor, e)
    if cursor < len(cleaned):
        pieces.append(cleaned[cursor:])
    rem = re.sub(r"\n{3,}", "\n\n", "".join(pieces)).strip()
    return calls, rem


def _is_tools_unsupported_error(code: int, body: str) -> bool:
    if code not in (400, 422, 500):
        return False
    low = (body or "").lower()
    needles = (
        "does not support tools",
        "tools not supported",
        "auto-tool-choice",
        "tool choice",
        "tool_choice",
        "function calling",
        'unknown field "tools"',
        "not support tool",
    )
    return any(n in low for n in needles)


def _build_fallback_tools_prompt(tools=None) -> str:
    items = []
    for t in (tools or TOOLS):
        props = list((t.get("input_schema") or {}).get("properties", {}).keys())
        items.append(f"- {t['name']}({', '.join(props[:8])}): {t['description'].splitlines()[0][:80]}")
    return (
        "\n\n[本地模型工具调用兼容协议]\n"
        "当前端点未启用原生 tools 参数。需要调用工具时，请直接输出一个合法 JSON 代码块：\n"
        "<tool_call>{\"name\": \"工具名\", \"arguments\": {参数字典}}</tool_call>\n"
        "可用工具：\n" + "\n".join(items)
    )


def _inject_fallback_prompt(messages: list[dict], tools=None) -> list[dict]:
    extra = _build_fallback_tools_prompt(tools)
    copied = [dict(m) for m in messages]
    for m in copied:
        if m.get("role") == "system":
            m["content"] = str(m.get("content") or "") + extra
            return copied
    copied.insert(0, {"role": "system", "content": extra.strip()})
    return copied


def _explain_http(code: int, body: str, url: str = "") -> str:
    detail = ""
    try:
        data = json.loads(body)
        if isinstance(data, list) and data:      # Gemini 有时返回 [{"error": {...}}]
            data = data[0]
        detail = data.get("error", {}).get("message", "")
    except Exception:
        pass
    if is_google_ai_studio_url(url):
        platform, name = "Google AI Studio（aistudio.google.com）", "Gemini"
    else:
        platform, name = "DeepSeek 开放平台", "DeepSeek"
    hint = {
        400: "请求格式有误（可能是模型名不对，或 API Key 无效，请检查界面里的模型名与 Key）",
        401: f"API Key 无效或填写有误，请到 {platform} 检查/重新创建",
        402: f"账户余额不足，请到 {platform} 充值",
        403: f"无权访问（API Key 无效、未启用该 API 或所在地区不受支持），请到 {platform} 检查",
        404: "模型不存在（请检查模型名，或点击 ⟳ 刷新模型列表）",
        422: "请求参数有误（可能是模型名不对）",
        429: "请求太频繁或额度已用完，请稍后再试",
    }.get(code, f"{name} 服务端错误，请稍后再试" if code >= 500 else "请求被拒绝")
    return f"{hint}（HTTP {code}{'：' + detail if detail else ''}）"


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
            out[k] = _compact_schema(v, _depth + 1)
        else:
            out[k] = v
    return out


_JSON_CONTAINER_FIELDS = (
    "compounds",
    "reaction",
    "reaction_steps",
    "nodes",
    "edges",
    "off_cycle",
    "cycles",
    "bridges",
    "stages",
    "arrows",
    "partial_bonds",
    "annotations",
    "operations",
    "substituents",
    "fields",
    "adducts",
    "formats",
    "rules",
    "yields",
    "header_reaction",
)


def _decode_json_container(val):
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return val
    return val


def _as_species_list(val):
    val = _decode_json_container(val)
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, dict):
        return [val]
    if isinstance(val, str):
        s = val.strip()
        return [{"name": s}] if s else []
    return val


def _as_str_list(val):
    val = _decode_json_container(val)
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    return val


_TARGET_ID_PREFIX_RE = re.compile(r"^(?:fragment|text|arrow|group|object)?\s*#", re.IGNORECASE)
_CSV_SPLIT_RE = re.compile(r"\s*[,;，；]\s*")


def _alias_first(d: dict, canonical: str, aliases: tuple[str, ...]) -> None:
    if d.get(canonical) is not None:
        return
    for a in aliases:
        if a in d and d[a] is not None:
            d[canonical] = d.pop(a)
            return


def _as_csv_str_list(val):
    val = _decode_json_container(val)
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        if any(sep in s for sep in (",", ";", "，", "；")):
            return [p.strip() for p in _CSV_SPLIT_RE.split(s) if p.strip()]
        return [s]
    return val


def _normalize_reaction_steps_list(raw_steps):
    if isinstance(raw_steps, dict):
        raw_steps = [raw_steps]
    if not isinstance(raw_steps, list):
        return raw_steps
    norm_steps = []
    for st in raw_steps:
        if isinstance(st, dict):
            st_copy = dict(st)
            _alias_first(st_copy, "reagents_above", ("reagents",))
            _alias_first(st_copy, "conditions_below", ("conditions",))
            _alias_first(st_copy, "yield", ("yield_pct", "yield_text"))
            if "reactants" in st_copy:
                st_copy["reactants"] = _as_species_list(st_copy["reactants"])
            if "products" in st_copy:
                st_copy["products"] = _as_species_list(st_copy["products"])
            if "reagents_above" in st_copy:
                st_copy["reagents_above"] = _as_str_list(st_copy["reagents_above"])
            if "conditions_below" in st_copy:
                st_copy["conditions_below"] = _as_str_list(st_copy["conditions_below"])
            if "structures_above" in st_copy:
                st_copy["structures_above"] = _as_species_list(st_copy["structures_above"])
            if "structures_below" in st_copy:
                st_copy["structures_below"] = _as_species_list(st_copy["structures_below"])
            norm_steps.append(st_copy)
        else:
            norm_steps.append(st)
    return norm_steps


def normalize_tool_args(name: str, args: dict, request: str = "") -> dict:
    """对本地小模型常见的工具参数畸变与参数别名做安全归一化。"""
    if not isinstance(args, dict):
        return {}
    out = dict(args)
    for k in _JSON_CONTAINER_FIELDS:
        if k in out:
            out[k] = _decode_json_container(out[k])

    if name == "draw":
        _alias_first(out, "reaction_steps", ("steps",))
        _alias_first(out, "compounds", ("molecules", "structures", "items"))
        _alias_first(out, "style", ("journal", "journal_style", "preset_style"))
        _alias_first(out, "columns", ("cols",))
        if "reaction_steps" in out:
            out["reaction_steps"] = _normalize_reaction_steps_list(_decode_json_container(out["reaction_steps"]))
        if isinstance(out.get("reaction"), dict):
            rxn = dict(out["reaction"])
            if "reactants" in rxn:
                rxn["reactants"] = _as_species_list(rxn["reactants"])
            if "products" in rxn:
                rxn["products"] = _as_species_list(rxn["products"])
            if "structures_above" in rxn:
                rxn["structures_above"] = _as_species_list(rxn["structures_above"])
            if "structures_below" in rxn:
                rxn["structures_below"] = _as_species_list(rxn["structures_below"])
            if rxn.get("reagents") is None and rxn.get("reagents_above") is not None:
                ra = _as_str_list(rxn.pop("reagents_above"))
                rxn["reagents"] = ", ".join(str(x) for x in ra) if isinstance(ra, list) else str(ra)
            if rxn.get("conditions") is None and rxn.get("conditions_below") is not None:
                cb = _as_str_list(rxn.pop("conditions_below"))
                rxn["conditions"] = ", ".join(str(x) for x in cb) if isinstance(cb, list) else str(cb)
            out["reaction"] = rxn
        if "compounds" in out and isinstance(out["compounds"], (dict, str)):
            out["compounds"] = _as_species_list(out["compounds"])
        if isinstance(out.get("compounds"), list):
            norm_comps = []
            for item in out["compounds"]:
                if isinstance(item, dict) and "template_params" in item:
                    ic = dict(item)
                    ic["template_params"] = _decode_json_container(ic["template_params"])
                    norm_comps.append(ic)
                else:
                    norm_comps.append(item)
            out["compounds"] = norm_comps

        has_explicit = bool(out.get("reaction_steps") or out.get("reaction") or out.get("compounds"))
        req_low = (request or "").lower()
        wants_aa = any(k in req_low for k in ("氨基酸", "amino acid", "amino_acid", "standard_20", "proteinogenic"))
        if out.get("preset") and has_explicit and not wants_aa:
            out.pop("preset", None)
            out.pop("preset_language", None)
        if "revision_of" in out:
            out["revision_of"] = str(out.get("revision_of") or "").strip().lstrip("#")
    elif name == "generate_scope":
        _alias_first(out, "core_smiles", ("core", "scaffold", "scaffold_smiles"))
        _alias_first(out, "substituents", ("groups", "r_groups", "subs"))
        _alias_first(out, "combination", ("mode", "combine"))
        _alias_first(out, "columns", ("cols",))
        _alias_first(out, "label_start", ("start_label", "numbering_start"))
        _alias_first(out, "style", ("journal", "journal_style"))
        _alias_first(out, "highlight_substituents", ("highlight",))
        if isinstance(out.get("substituents"), str):
            out["substituents"] = _as_csv_str_list(out["substituents"])
        if isinstance(out.get("yields"), str):
            out["yields"] = _as_csv_str_list(out["yields"])
        if isinstance(out.get("header_reaction"), dict):
            hr = _normalize_reaction_steps_list([out["header_reaction"]])
            if isinstance(hr, list) and hr:
                out["header_reaction"] = hr[0]
    elif name == "lint_chemistry":
        _alias_first(out, "fix", ("auto_fix", "autofix", "repair"))
        _alias_first(out, "rules", ("checks", "rule"))
        _alias_first(out, "scope", ("target",))
        _alias_first(out, "close_tol", ("tolerance", "merge_tol"))
        _alias_first(out, "style", ("journal", "journal_style"))
        if isinstance(out.get("rules"), str):
            out["rules"] = _as_csv_str_list(out["rules"])
    elif name == "annotate_properties":
        _alias_first(out, "fields", ("properties", "metrics", "items"))
        _alias_first(out, "adducts", ("ions", "adduct"))
        _alias_first(out, "annotate", ("write_canvas", "on_canvas"))
        _alias_first(out, "table_format", ("format", "output_format"))
        _alias_first(out, "scope", ("target",))
        _alias_first(out, "ion_source", ("source",))
        if isinstance(out.get("fields"), str):
            out["fields"] = _as_csv_str_list(out["fields"])
        if isinstance(out.get("adducts"), str):
            out["adducts"] = _as_csv_str_list(out["adducts"])
    elif name == "import_structures":
        _alias_first(out, "content", ("text", "data", "input", "smiles"))
        _alias_first(out, "path", ("file", "file_path", "filepath"))
        _alias_first(out, "kind", ("mode", "type"))
        _alias_first(out, "reaction_steps", ("steps",))
        if out.get("path") and not out.get("source"):
            out["source"] = "file"
        if "reaction_steps" in out:
            out["reaction_steps"] = _normalize_reaction_steps_list(_decode_json_container(out["reaction_steps"]))
    elif name == "export_structures":
        _alias_first(out, "formats", ("format", "export_formats", "types"))
        _alias_first(out, "out_dir", ("output_dir", "dir", "directory", "path"))
        _alias_first(out, "scope", ("target",))
        _alias_first(out, "force_field", ("ff",))
        _alias_first(out, "include_h", ("hydrogens", "with_h"))
        if isinstance(out.get("formats"), str):
            out["formats"] = _as_csv_str_list(out["formats"])
    elif name == "format_style":
        _alias_first(out, "style", ("journal", "journal_style", "preset", "template"))
        _alias_first(out, "scope", ("target",))
        _alias_first(out, "align", ("align_rows",))
        _alias_first(out, "format_formulas", ("subscripts", "format_formula"))
    elif name == "draw_catalytic_cycle":
        if isinstance(out.get("nodes"), dict):
            out["nodes"] = [out["nodes"]]
        if isinstance(out.get("edges"), dict):
            out["edges"] = [out["edges"]]
        if isinstance(out.get("off_cycle"), (dict, str)):
            out["off_cycle"] = [out["off_cycle"]]
        if isinstance(out.get("cycles"), dict):
            out["cycles"] = [out["cycles"]]
        if isinstance(out.get("cycles"), list):
            norm_cycles = []
            for cyc in out["cycles"]:
                if isinstance(cyc, dict):
                    cc = dict(cyc)
                    for ck in ("nodes", "edges", "off_cycle"):
                        if ck in cc:
                            cc[ck] = _decode_json_container(cc[ck])
                            if isinstance(cc[ck], dict) or (ck == "off_cycle" and isinstance(cc[ck], str)):
                                cc[ck] = [cc[ck]]
                    norm_cycles.append(cc)
                else:
                    norm_cycles.append(cyc)
            out["cycles"] = norm_cycles
        if isinstance(out.get("bridges"), dict):
            out["bridges"] = [out["bridges"]]
        if isinstance(out.get("bridges"), list):
            norm_bridges = []
            for br in out["bridges"]:
                if isinstance(br, dict):
                    bc = dict(br)
                    if "reagents" in bc:
                        bc["reagents"] = _as_str_list(bc["reagents"])
                    if "species" in bc:
                        bc["species"] = _as_species_list(bc["species"])
                    norm_bridges.append(bc)
                else:
                    norm_bridges.append(br)
            out["bridges"] = norm_bridges
        if "revision_of" in out:
            out["revision_of"] = str(out.get("revision_of") or "").strip().lstrip("#")
        if "color_cycles" in out and isinstance(out["color_cycles"], str):
            cv = out["color_cycles"].strip().lower()
            out["color_cycles"] = cv in ("true", "1", "yes", "on")
    elif name == "draw_mechanism":
        if isinstance(out.get("stages"), dict):
            out["stages"] = [out["stages"]]
        if isinstance(out.get("arrows"), dict):
            out["arrows"] = [out["arrows"]]
        if isinstance(out.get("stages"), list):
            norm_stages = []
            for st in out["stages"]:
                if isinstance(st, dict):
                    st_copy = dict(st)
                    if "species" in st_copy:
                        st_copy["species"] = _as_species_list(st_copy["species"])
                    if "partial_bonds" in st_copy:
                        st_copy["partial_bonds"] = _decode_json_container(st_copy["partial_bonds"])
                        if isinstance(st_copy["partial_bonds"], dict):
                            st_copy["partial_bonds"] = [st_copy["partial_bonds"]]
                    if "annotations" in st_copy:
                        st_copy["annotations"] = _decode_json_container(st_copy["annotations"])
                        if isinstance(st_copy["annotations"], (dict, str)):
                            st_copy["annotations"] = [st_copy["annotations"]]
                    if "curved_arrows" in st_copy:
                        st_copy["curved_arrows"] = _decode_json_container(st_copy["curved_arrows"])
                        if isinstance(st_copy["curved_arrows"], dict):
                            st_copy["curved_arrows"] = [st_copy["curved_arrows"]]
                    if "template_params" in st_copy:
                        st_copy["template_params"] = _decode_json_container(st_copy["template_params"])
                    norm_stages.append(st_copy)
                else:
                    norm_stages.append(st)
            out["stages"] = norm_stages
        if isinstance(out.get("arrows"), list):
            norm_arrows = []
            for ar in out["arrows"]:
                if isinstance(ar, dict):
                    ar_copy = dict(ar)
                    if "reagents_above" in ar_copy:
                        ar_copy["reagents_above"] = _as_str_list(ar_copy["reagents_above"])
                    if "conditions_below" in ar_copy:
                        ar_copy["conditions_below"] = _as_str_list(ar_copy["conditions_below"])
                    norm_arrows.append(ar_copy)
                else:
                    norm_arrows.append(ar)
            out["arrows"] = norm_arrows
        if "revision_of" in out:
            out["revision_of"] = str(out.get("revision_of") or "").strip().lstrip("#")
    elif name == "edit_canvas":
        if isinstance(out.get("operations"), dict):
            out["operations"] = [out["operations"]]
        if isinstance(out.get("operations"), list):
            norm_ops = []
            for op in out["operations"]:
                if isinstance(op, dict) and op.get("target_id") is not None:
                    op_copy = dict(op)
                    op_copy["target_id"] = _TARGET_ID_PREFIX_RE.sub("", str(op_copy["target_id"]).strip()).strip()
                    norm_ops.append(op_copy)
                else:
                    norm_ops.append(op)
            out["operations"] = norm_ops
    return out


def _tools_openai(tools=None, *, compact: bool = False):
    out = []
    for t in (tools or TOOLS):
        desc = _short_desc(t["description"], 24) if compact else t["description"]
        params = _compact_schema(t["input_schema"]) if compact else t["input_schema"]
        out.append({"type": "function", "function": {"name": t["name"], "description": desc, "parameters": params}})
    return out


def _is_timeout_error(err: BaseException) -> bool:
    if isinstance(err, (TimeoutError, socket.timeout)):
        return True
    reason = getattr(err, "reason", None)
    if isinstance(reason, BaseException) and _is_timeout_error(reason):
        return True
    return "timed out" in str(err).lower()


def chat(messages, api_key: str, model: str = DEFAULT_MODEL, tools=None, timeout: float = 120.0,
         temperature: float = 0.0, api_base: str = "", *, confidential: bool | None = None,
         include_tools: bool = True, _state: dict | None = None) -> dict:
    url = resolve_api_url(api_base)
    assert_outbound_allowed(url, service="大模型 API", confidential=confidential)
    is_local = is_local_url(url)
    effective_key = api_key or ("sk-local" if is_local else "")
    if not effective_key and not is_local:
        raise LLMError("请先在设置里填写 API Key")

    eff_include_tools = include_tools if _state is None else bool(_state.get("include_tools", include_tools))
    send_messages = messages if eff_include_tools else _inject_fallback_prompt(messages, tools)
    payload: dict = {
        "model": model,
        "messages": send_messages,
        "temperature": temperature,
        "stream": False,
    }
    if eff_include_tools:
        payload["tools"] = _tools_openai(tools, compact=is_local)
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if effective_key:
        headers["Authorization"] = f"Bearer {effective_key}"
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    last = None
    for attempt in range(2):                                   # 网络抖动重试一次
        try:
            with open_url(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "replace")
            if eff_include_tools and _is_tools_unsupported_error(e.code, err_body):
                if _state is not None:
                    _state["include_tools"] = False
                return chat(
                    messages,
                    api_key,
                    model=model,
                    tools=tools,
                    timeout=timeout,
                    temperature=temperature,
                    api_base=api_base,
                    confidential=confidential,
                    include_tools=False,
                    _state=_state,
                )
            raise LLMError(_explain_http(e.code, err_body, url))
        except (urllib.error.URLError, socket.timeout, ConnectionError, TimeoutError) as e:
            last = e
            if is_local and _is_timeout_error(e):
                raise LLMError(
                    f"本地大模型响应超时（超过 {int(timeout)} 秒）。若模型显存溢出到 CPU（如 14B 跑在 8GB 显存上）"
                    "或思考过程过长，建议改用可全显存运行的 7B/8B 模型（如 qwen2.5:7b / qwen3:8b）。"
                ) from e
            time.sleep(1.5)
    if is_local and last is not None and is_connection_refused_error(last):
        if "11434" in url or "ollama" in url.lower():
            raise LLMError(
                f"本地 Ollama 服务未启动（无法连接 {url}）。请先运行 Ollama 桌面程序或执行 `ollama serve`，再在 ChemChat 发送请求。"
            )
        raise LLMError(f"本地大模型服务未启动（无法连接 {url}）。请先启动 Ollama / vLLM / LM Studio 后重试。")
    raise LLMError(f"无法连接大模型服务 {url}（{last}）。请检查网络/本地模型设置后重试。")


def _loop(request, api_key, model, system, tools, handle, log, chat_fn, max_rounds=12):
    """通用的工具调用循环。handle(name, args) -> (给模型的工具结果 dict, 终止载荷或 None)。
    任一工具返回非 None 的终止载荷时结束循环。返回 (最终文字, 终止载荷)。"""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
    allowed_tools = {t["name"] for t in tools} if tools else None
    for _ in range(max_rounds):
        log("思考中…")
        msg = chat_fn(messages, api_key, model, tools)["choices"][0]["message"]
        raw_content = msg.get("content") or ""
        clean_content = strip_think_blocks(raw_content)
        native_calls = msg.get("tool_calls") or []
        for i, nc in enumerate(native_calls):            # 部分服务（如 Gemini 兼容端点）可能不返回 id
            if isinstance(nc, dict) and not nc.get("id"):
                nc["id"] = f"call_{len(messages)}_{i}"
        if native_calls:
            calls = native_calls
            used_fallback = False
            text = strip_markdown(clean_content)
        else:
            calls, rem = extract_tool_calls_from_text(clean_content, allowed_tools=allowed_tools)
            used_fallback = bool(calls)
            text = strip_markdown(rem if used_fallback else clean_content)
        entry = {"role": "assistant", "content": clean_content}
        if msg.get("reasoning_content"):
            entry["reasoning_content"] = msg["reasoning_content"]
        if native_calls:
            entry["tool_calls"] = native_calls
        messages.append(entry)
        if not calls:
            return text, None
        payload = None
        for c in calls:
            fn = c["function"]
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            args = normalize_tool_args(fn["name"], args, request=request)
            log(f"调用工具：{fn['name']}  {json.dumps(args, ensure_ascii=False)[:120]}")
            out, done = handle(fn["name"], args)
            if out.get("error"):
                log(f"  工具返回错误：{out['error']}")
            if done is not None:
                payload = done
            result_json = json.dumps({k: v for k, v in out.items() if k != "preview"}, ensure_ascii=False)
            if not used_fallback:
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": result_json})
            else:
                messages.append({
                    "role": "user",
                    "content": (
                        f"[工具 {fn['name']} 返回结果]\n{result_json}\n"
                        "请根据结果继续调用下一个工具（输出 JSON 块）或直接提交最终工具。"
                    ),
                })
        if payload is not None:
            return text, payload
    return "工具调用轮数过多，请把需求拆小一些再试。", None


def run_tool(name: str, args: dict, use_pubchem: bool = True) -> dict:
    try:
        if name == "lookup_compound":
            return lookup(args["name"], use_pubchem=use_pubchem)
        if name == "check_smiles":
            from .chem2d import describe
            return dict(valid=True, **describe(args["smiles"]))
        return dict(error=f"unknown tool {name}")
    except Exception as e:                       # 错误交还给模型，让它自己修正
        return dict(error=str(e))


_MARKUSH_CORE_TOKEN_RE = re.compile(r"\[(?:R\d*|R'+|X|Ar|FG|\*(?::\d+)?)\]")


def _is_rescuable_name(name: str, label: str) -> bool:
    from . import data, pubchem
    from .formula_parser import parse_condensed_formula

    for k in (name, label):
        if not k:
            continue
        if (
            data.lookup_local_dict(k)
            or data.lookup_builtin(k)
            or pubchem.get_cached(k, kind="name")
            or parse_condensed_formula(k)
        ):
            return True
    return False


def _validate_species_smiles(
    species_list: list[dict],
    *,
    allow_rescue: bool = True,
    ctx_prefix: str = "",
) -> list[str]:
    try:
        from .chem2d import describe
    except ImportError:
        return []
    bad: list[str] = []
    for sp in species_list:
        if not isinstance(sp, dict) or sp.get("placeholder") or sp.get("coord_template"):
            continue
        smi = str(sp.get("smiles") or "").strip()
        if not smi:
            continue
        try:
            describe(smi)
        except Exception as e:
            name = str(sp.get("name") or "").strip()
            label = str(sp.get("label") or "").strip()
            if allow_rescue and _is_rescuable_name(name, label):
                continue
            prefix = f"{ctx_prefix}" if ctx_prefix else ""
            bad.append(f"{prefix}{name or label or '?'} ({smi}): {e}")
    return bad


def _find_unrescuable_invalid_smiles(args: dict) -> list[str]:
    """检查 draw 载荷中是否有无法被本地词典/简式解析/内置库/缓存挽救的非法 SMILES。"""
    species_list: list[dict] = []
    if isinstance(args.get("compounds"), list):
        species_list.extend(x for x in args["compounds"] if isinstance(x, dict))
    if isinstance(args.get("reaction"), dict):
        rxn = args["reaction"]
        for key in ("reactants", "products", "structures_above", "structures_below"):
            if isinstance(rxn.get(key), list):
                species_list.extend(x for x in rxn[key] if isinstance(x, dict))
    if isinstance(args.get("reaction_steps"), list):
        for st in args["reaction_steps"]:
            if isinstance(st, dict):
                for key in ("reactants", "products", "structures_above", "structures_below"):
                    if isinstance(st.get(key), list):
                        species_list.extend(x for x in st[key] if isinstance(x, dict))
    return _validate_species_smiles(species_list, allow_rescue=True)


def _collect_cycle_species(args: dict) -> list[dict]:
    species: list[dict] = []

    def _add_branch_list(raw):
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list):
            return
        for item in raw:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("species"), list):
                species.extend(x for x in item["species"] if isinstance(x, dict))
            elif isinstance(item.get("species"), dict):
                species.append(item["species"])
            elif item.get("smiles"):
                species.append(item)

    def _walk_loop(loop: dict):
        for nd in (loop.get("nodes") or []):
            if isinstance(nd, dict):
                species.append(nd)
                if nd.get("off_cycle") is not None:
                    _add_branch_list(nd.get("off_cycle"))
        for ed in (loop.get("edges") or []):
            if isinstance(ed, dict):
                _add_branch_list(ed.get("entering"))
                _add_branch_list(ed.get("leaving"))
        _add_branch_list(loop.get("off_cycle"))

    _walk_loop(args)
    if isinstance(args.get("cycles"), list):
        for cyc in args["cycles"]:
            if isinstance(cyc, dict):
                _walk_loop(cyc)
    _add_branch_list(args.get("bridges"))
    return species


def _find_cycle_structure_errors(args: dict) -> list[str]:
    """对 draw_catalytic_cycle 做结构预校验（节点数、空循环、重复/缺失子环 ID、桥接越界）。"""
    errs: list[str] = []
    has_rev = bool(str(args.get("revision_of") or "").strip())
    raw_cycles = args.get("cycles")
    raw_nodes = args.get("nodes")
    raw_edges = args.get("edges")
    raw_bridges = args.get("bridges")

    if has_rev and raw_cycles is None and raw_nodes is None:
        return []

    if raw_cycles is not None:
        if not isinstance(raw_cycles, list) or len(raw_cycles) == 0:
            errs.append("cycles 不能为空数组，请提供 2 个有效子环（单循环请使用 nodes）")
            return errs
        if len(raw_cycles) > 2:
            errs.append(f"双催化循环最多支持 2 个子环，当前收到 {len(raw_cycles)} 个")
            return errs

        min_nodes = 3 if len(raw_cycles) == 1 else 2
        seen_ids: set[str] = set()
        id_map: dict[str, int] = {}
        loop_node_cnts: list[int] = []
        loop_edge_cnts: list[int] = []
        explicit_id_flags: list[bool] = []

        for idx, cyc in enumerate(raw_cycles):
            if not isinstance(cyc, dict):
                errs.append(f"cycles[{idx}] 必须为对象")
                loop_node_cnts.append(0)
                loop_edge_cnts.append(0)
                explicit_id_flags.append(False)
                continue
            cnodes = cyc.get("nodes")
            n_cnt = len(cnodes) if isinstance(cnodes, list) else 0
            loop_node_cnts.append(n_cnt)
            if n_cnt < min_nodes:
                errs.append(f"cycles[{idx}] 至少需要 {min_nodes} 个节点，当前仅 {n_cnt} 个")
            cedges = cyc.get("edges")
            if isinstance(cedges, list) and cedges:
                loop_edge_cnts.append(len(cedges))
                if len(cedges) != n_cnt:
                    errs.append(f"cycles[{idx}] 边数 ({len(cedges)}) 与节点数 ({n_cnt}) 不一致")
            else:
                loop_edge_cnts.append(n_cnt)

            has_id_key = "id" in cyc
            cid = str(cyc.get("id") or "").strip()
            explicit_id_flags.append(bool(cid))
            if has_id_key and not cid:
                errs.append(f"cycles[{idx}] 的 id 不能为空")
            elif cid:
                low = cid.lower()
                if low in seen_ids:
                    errs.append(f"双循环子环 id 重复：{cid!r}")
                else:
                    seen_ids.add(low)
                    id_map[low] = idx
            clbl = str(cyc.get("center_label") or "").strip()
            if clbl:
                id_map.setdefault(clbl.lower(), idx)

        if len(raw_cycles) == 2 and any(explicit_id_flags) and not all(explicit_id_flags):
            errs.append("双循环存在缺失的子环 id，请为两个子环均提供唯一 id 或全部使用整数索引")

        if isinstance(raw_bridges, list):
            for bi, br in enumerate(raw_bridges):
                if not isinstance(br, dict):
                    errs.append(f"bridges[{bi}] 必须为对象")
                    continue

                def _resolve_cref(val, field_name: str) -> int | None:
                    if isinstance(val, bool):
                        errs.append(f"bridges[{bi}].{field_name} 不能为布尔值")
                        return None
                    if isinstance(val, int):
                        if 0 <= val < len(raw_cycles):
                            return val
                        errs.append(f"bridges[{bi}].{field_name} 索引 {val} 越界 [0, {len(raw_cycles) - 1}]")
                        return None
                    if isinstance(val, str):
                        s = val.strip()
                        if not s:
                            errs.append(f"bridges[{bi}].{field_name} 不能为空")
                            return None
                        if s.isdigit():
                            iv = int(s)
                            if 0 <= iv < len(raw_cycles):
                                return iv
                            errs.append(f"bridges[{bi}].{field_name} 索引 {iv} 越界 [0, {len(raw_cycles) - 1}]")
                            return None
                        if s.lower() in id_map:
                            return id_map[s.lower()]
                        errs.append(f"bridges[{bi}].{field_name} 引用了不存在的子环 id {val!r}")
                        return None
                    errs.append(f"bridges[{bi}].{field_name} 类型无效：{val!r}")
                    return None

                fc = _resolve_cref(br.get("from_cycle", 0), "from_cycle")
                tc = _resolve_cref(br.get("to_cycle", 1), "to_cycle")
                if fc is not None and tc is not None and fc == tc:
                    errs.append(f"bridges[{bi}] 起点与终点不能为同一子环 ({fc})")
                for ef, cidx in (("from_edge", fc), ("to_edge", tc)):
                    ev = br.get(ef)
                    if ev is not None and cidx is not None:
                        if isinstance(ev, str) and ev.strip().isdigit():
                            ev = int(ev.strip())
                        ecnt = loop_edge_cnts[cidx]
                        if isinstance(ev, bool) or not isinstance(ev, int) or ev < 0 or (ecnt > 0 and ev >= ecnt):
                            errs.append(f"bridges[{bi}].{ef} 索引 {ev!r} 越界 [0, {max(0, ecnt - 1)}]")
                for nf, cidx in (("from_node", fc), ("to_node", tc)):
                    nv = br.get(nf)
                    if isinstance(nv, int) and not isinstance(nv, bool) and cidx is not None:
                        ncnt = loop_node_cnts[cidx]
                        if nv < 0 or (ncnt > 0 and nv >= ncnt):
                            errs.append(f"bridges[{bi}].{nf} 索引 {nv} 越界 [0, {max(0, ncnt - 1)}]")
                # 双循环桥接语义防呆：SET 严禁连到还原消除/氧化加成；自由基转移严禁连到 Ni(I)
                if fc is not None and tc is not None and fc != tc:
                    br_txt = f"{br.get('kind', '')} {br.get('coupling_mode', '')} {br.get('label', '')} {' '.join(br.get('reagents') or [])}"
                    is_rad_br = ("\u2022" in br_txt) or bool(re.search(r"自由基|radical", br_txt, re.IGNORECASE))
                    is_set_br = (not is_rad_br) and bool(re.search(r"\b(?:set|electron_transfer)\b|单电子|电子转移", br_txt, re.IGNORECASE))
                    t_cyc = raw_cycles[tc] if isinstance(raw_cycles[tc], dict) else {}
                    t_edges = t_cyc.get("edges") if isinstance(t_cyc.get("edges"), list) else []
                    t_nodes = t_cyc.get("nodes") if isinstance(t_cyc.get("nodes"), list) else []
                    te_v = br.get("to_edge")
                    if isinstance(te_v, str) and te_v.strip().isdigit():
                        te_v = int(te_v.strip())
                    if is_set_br and isinstance(te_v, int) and 0 <= te_v < len(t_edges) and isinstance(t_edges[te_v], dict):
                        te_lbl = str(t_edges[te_v].get("label") or t_edges[te_v].get("step_name") or "").strip()
                        if re.search(r"还原消除|氧化加成|reductive\s+elimination|oxidative\s+addition", te_lbl, re.IGNORECASE):
                            errs.append(f"bridges[{bi}] 为 SET 单电子转移桥接，不应连接到非氧化还原步骤 ({te_lbl!r})，请改连 SET 还原/催化剂再生弧段")
                    tn_v = br.get("to_node")
                    if isinstance(tn_v, str) and tn_v.strip().isdigit():
                        tn_v = int(tn_v.strip())
                    if is_rad_br and isinstance(tn_v, int) and 0 <= tn_v < len(t_nodes) and isinstance(t_nodes[tn_v], dict):
                        tn_txt = f"{t_nodes[tn_v].get('name', '')} {t_nodes[tn_v].get('label', '')}"
                        if re.search(r"\bNi\s*\(\s*I\s*\)|\bNi\s*\(\s*1\s*\)", tn_txt):
                            errs.append(f"bridges[{bi}] 为自由基转移桥接，不应连接到 Ni(I) ({tn_txt.strip()!r})，请改连自由基捕获弧段")
        return errs

    # 单循环结构预校验
    if raw_bridges:
        errs.append("单催化循环不支持 bridges，请通过 cycles 定义双催化循环")
    if not isinstance(raw_nodes, list) or len(raw_nodes) < 3:
        cnt = len(raw_nodes) if isinstance(raw_nodes, list) else 0
        errs.append(f"单催化循环至少需要 3 个节点，当前仅 {cnt} 个")
    elif isinstance(raw_edges, list) and raw_edges and len(raw_edges) != len(raw_nodes):
        errs.append(f"催化循环边数 ({len(raw_edges)}) 必须与节点数 ({len(raw_nodes)}) 一致")
    return errs


def _find_mechanism_species_smiles_errors(args: dict) -> list[str]:
    """校验 draw_mechanism 中所有非占位符物种的 SMILES（含 TS 虚键映射 SMILES）。"""
    raw_stages = args.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return []
    try:
        from rdkit import Chem
        from .chem2d import depict_mechanism_smiles, describe
    except ImportError:
        return []

    errs: list[str] = []
    for s_idx, st in enumerate(raw_stages):
        if not isinstance(st, dict):
            continue
        st_id = str(st.get("id") or f"stage_{s_idx + 1}")
        st_kind = str(st.get("kind") or "species").strip().lower()
        raw_pbs = st.get("partial_bonds") if isinstance(st.get("partial_bonds"), list) else []
        pb_tuples: list[tuple[int, int, str]] = []
        for pb in raw_pbs:
            if isinstance(pb, dict) and pb.get("a_map") is not None and pb.get("b_map") is not None:
                try:
                    pb_tuples.append((int(pb["a_map"]), int(pb["b_map"]), str(pb.get("kind") or "partial")))
                except (TypeError, ValueError):
                    pass

        for sp in (st.get("species") or []):
            if not isinstance(sp, dict) or sp.get("placeholder") or sp.get("coord_template"):
                continue
            smi = str(sp.get("smiles") or "").strip()
            if not smi:
                continue
            lbl = str(sp.get("name") or sp.get("label") or "?").strip()
            if st_kind == "ts" or pb_tuples:
                if Chem.MolFromSmiles(smi, sanitize=False) is None:
                    errs.append(f"阶段 {st_id!r} 过渡态物种 {lbl} 的 SMILES 无效 ({smi})")
                    continue
                try:
                    depict_mechanism_smiles(smi, partial_bonds=pb_tuples or None)
                except Exception as e:
                    errs.append(f"阶段 {st_id!r} 过渡态物种 {lbl} ({smi}) 解析失败：{e}")
            else:
                try:
                    describe(smi)
                except Exception as e:
                    errs.append(f"阶段 {st_id!r} 物种 {lbl} 的 SMILES 无效 ({smi})：{e}")
    return errs


def _find_edit_canvas_smiles_errors(args: dict) -> list[str]:
    try:
        from .chem2d import describe
    except ImportError:
        return []
    errs: list[str] = []
    ops = args.get("operations")
    if not isinstance(ops, list):
        return []
    for idx, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        for field in ("new_smiles", "target_smiles"):
            smi = str(op.get(field) or "").strip()
            if not smi:
                continue
            try:
                describe(smi)
            except Exception as e:
                errs.append(f"operations[{idx}].{field} 的 SMILES 无效 ({smi})：{e}")
    return errs


def _validate_markush_core_smiles(core_smiles: str) -> str | None:
    try:
        from rdkit import Chem
    except ImportError:
        return None
    s = (core_smiles or "").strip()
    if not s:
        return None
    if s.count("[") != s.count("]"):
        return f"core_smiles 括号未闭合 ({s})"
    mapped = _MARKUSH_CORE_TOKEN_RE.sub("[*]", s)
    if Chem.MolFromSmiles(mapped) is None:
        return f"core_smiles 无效 ({s})"
    return None


def _find_scope_validation_errors(args: dict) -> list[str]:
    errs: list[str] = []
    core_smi = str(args.get("core_smiles") or "").strip()
    if core_smi:
        cerr = _validate_markush_core_smiles(core_smi)
        if cerr:
            errs.append(cerr)
    hdr = args.get("header_reaction")
    if isinstance(hdr, dict):
        errs.extend(_find_unrescuable_invalid_smiles({"reaction": hdr}))
    return errs


def _find_tool_validation_errors(name: str, args: dict) -> list[str]:
    """全工具提交前 SMILES 与拓扑结构硬校验，覆盖 draw / draw_catalytic_cycle / draw_mechanism / edit_canvas / generate_scope。"""
    if not isinstance(args, dict):
        return []
    if name == "draw":
        return _find_unrescuable_invalid_smiles(args)
    if name == "draw_catalytic_cycle":
        errs = _find_cycle_structure_errors(args)
        errs.extend(_validate_species_smiles(_collect_cycle_species(args), allow_rescue=False, ctx_prefix="催化循环物种 "))
        return errs
    if name == "draw_mechanism":
        errs: list[str] = []
        raw_stages = args.get("stages")
        if (not isinstance(raw_stages, list) or not raw_stages) and not args.get("revision_of"):
            errs.append("draw_mechanism 的 stages 不能为空（除非基于已有快照传入 revision_of）")
            return errs
        errs.extend(_find_mechanism_species_smiles_errors(args))
        if not errs:
            errs.extend(_find_mechanism_curved_arrow_errors(args))
            errs.extend(_find_mechanism_integrity_errors(args))
        return errs
    if name == "edit_canvas":
        return _find_edit_canvas_smiles_errors(args)
    if name == "generate_scope":
        return _find_scope_validation_errors(args)
    return []


def _find_mechanism_curved_arrow_errors(args: dict) -> list[str]:
    """对 draw_mechanism 中的电子推动弯箭头做确定性化学硬伤校验（防反向推入负离子超价、防共轭共振漏画协同第二箭）。"""
    raw_stages = args.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return []
    try:
        from .chem2d import depict_mechanism_smiles, match_mechanism_endpoint
        from .ir import MechanismIR
    except Exception:
        return []
    try:
        mir = MechanismIR.from_dict(args)
    except Exception:
        return []

    errs: list[str] = []
    for st in mir.stages:
        if not st.curved_arrows:
            continue
        if st.kind == "ts":
            errs.append(
                f"过渡态 stage (id={st.id!r}, kind='ts') 方括号内严禁绘制弯箭头 (curved_arrows)；"
                "弯箭头仅允许画在基态反应物或碳正离子等中间体 stage 上，请将 curved_arrows 移至对应反应物/中间体 stage。"
            )
            continue
        mols: list = []
        for sp in st.species:
            if sp.placeholder or not sp.smiles:
                mols.append(None)
                continue
            try:
                mols.append(depict_mechanism_smiles(sp.smiles).mol2d)
            except Exception:
                mols.append(None)

        def _resolve_ep(ep):
            cands = (
                [(ep.species_index, mols[ep.species_index])]
                if (ep.species_index is not None and 0 <= ep.species_index < len(mols))
                else list(enumerate(mols))
            )
            for s_idx, m in cands:
                if m is None:
                    continue
                hit = match_mechanism_endpoint(
                    m,
                    kind=ep.kind,
                    atom_map=ep.atom_map,
                    bond_maps=ep.bond_maps,
                    smarts=ep.smarts,
                    smarts_index=ep.smarts_index,
                    smarts_index2=ep.smarts_index2,
                    site=ep.site,
                    occurrence=ep.occurrence,
                )
                if hit is not None:
                    return s_idx, m, hit[0], hit[1]
            return None

        for ca_idx, ca in enumerate(st.curved_arrows, 1):
            src_hit = _resolve_ep(ca.from_ep)
            dst_hit = _resolve_ep(ca.to_ep)
            if src_hit is None or dst_hit is None:
                errs.append(
                    f"阶段 {st.id!r} 第 {ca_idx} 条弯箭头的{'起点' if src_hit is None else '终点'}无法匹配到物种原子/键，"
                    "请检查 atom_map / bond_maps / species_index 是否与 SMILES 严格一致"
                )
                continue
            _, _, s_kind, _ = src_hit
            _, d_mol, d_kind, d_idxs = dst_hit
            if ca.electrons == 2 and d_kind == "atom":
                d_atom = d_mol.atoms[d_idxs[0]]
                # 2e- 箭头禁止直接指向已带负电荷的富电子原子（如 O-），否则导致氧/碳超价
                if d_atom.charge < 0:
                    errs.append(
                        f"阶段 {st.id!r} 第 {ca_idx} 条弯箭头将双电子推向已带负电荷的 {d_atom.symbol}- 原子，违反电子流向与价键规则；"
                        "电子应从负电荷/孤对电子原子出发指向相邻键，再由相邻 π 键推向末端原子"
                    )

        # 3 原子共轭负离子共振（如烯醇负离子 CH2=C(O-)CH3 ↔ -CH2-C(=O)CH3）至少需要 2 条协同弯箭头
        if st.kind == "resonance" and len(st.curved_arrows) == 1 and len(mols) >= 2 and mols[0] is not None:
            m0 = mols[0]
            has_anion = any(a.charge < 0 for a in m0.atoms)
            has_pi = any(b.order >= 2 for b in m0.bonds)
            if has_anion and has_pi:
                errs.append(
                    f"共振阶段 {st.id!r} 包含带负电荷原子与共轭 π 键，仅画了 1 条弯箭头不完整；"
                    "请协同画出 2 条双电子弯箭头（例如 ① 从负电荷原子 O- 指向 C-O 单键成双键，② 从 C=C π 键指向末端碳原子）并指定 species_index=0"
                )
    return errs


_HALIDE_SYMBOLS: dict[int, str] = {9: "F", 17: "Cl", 35: "Br", 53: "I"}
_HOMOLYSIS_OR_RAD_ARROW_RE = re.compile(
    r"(?:h\s*[νv]|Δ|heat|aibn|peroxide|光解|均裂|自由基|\bSET\b|[+-]\s*e[-−⁻])",
    re.IGNORECASE,
)
_DEPROTONATION_OR_BASE_RE = re.compile(
    r"(?:[-−]\s*H\s*[+⁺]|H3O\s*[+⁺]|OH3\s*[+⁺]|deproton|去质子|脱质子|"
    r"(?:^|[\s,;，；+])(?:OH-|HO-|OH⁻|HO⁻|NaOH|KOH|Et3N|NEt3|pyridine|Py|DBU|K2CO3|NaHCO3|Na2CO3|t-?BuOK|NaOMe|NaOEt|base|碱)(?:[\s,;，；]|$))",
    re.IGNORECASE,
)
_HYDROXIDE_NAME_RE = re.compile(
    r"(?:^|[\s,;，；+])(?:OH[-−⁻]|HO[-−⁻]|hydroxide|氢氧根)(?:[\s,;，；]|$)",
    re.IGNORECASE,
)


def _find_mechanism_integrity_errors(args: dict) -> list[str]:
    """对 draw_mechanism 执行闭壳层 TS 化学完整性（亲核试剂丢 H / 虚假卤素自由基）与步级质量/电荷守恒预提交拦截。"""
    raw_stages = args.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return []
    try:
        from collections import Counter
        from rdkit import Chem
        from .ir import MechanismIR
        from .mechanism import _parse_arrow_charge_delta, _parse_bracket_charge_int
    except Exception:
        return []
    try:
        mir = MechanismIR.from_dict(args)
    except Exception:
        return []

    errs: list[str] = []
    stage_by_id = {st.id: st for st in mir.stages}
    in_arrows: dict[str, list] = {st.id: [] for st in mir.stages}
    out_arrows: dict[str, list] = {st.id: [] for st in mir.stages}
    for ar in mir.arrows:
        if ar.from_stage in stage_by_id and ar.to_stage in stage_by_id:
            in_arrows[ar.to_stage].append(ar)
            out_arrows[ar.from_stage].append(ar)

    def _stage_has_hydroxide(st) -> bool:
        for sp in st.species:
            if _HYDROXIDE_NAME_RE.search(sp.name or "") or _HYDROXIDE_NAME_RE.search(sp.label or ""):
                return True
            smi = (sp.smiles or "").strip()
            if not smi:
                continue
            for seg in smi.split("."):
                seg = seg.strip()
                if not seg:
                    continue
                m = Chem.MolFromSmiles(seg)
                if m is not None and m.GetNumAtoms() == 1:
                    a = m.GetAtomWithIdx(0)
                    if a.GetAtomicNum() == 8 and a.GetFormalCharge() == -1 and a.GetTotalNumHs() == 1:
                        return True
        return False

    def _stage_stats(st) -> dict | None:
        if st.kind == "resonance" or not st.species or st.coord_template:
            return None
        if any(sp.placeholder or sp.coord_template or not (sp.smiles or "").strip() for sp in st.species):
            return None
        heavy: Counter[int] = Counter()
        h_total = 0
        chg_sum = 0
        has_rad = False
        if st.kind == "ts" or st.partial_bonds:
            merged = ".".join((sp.smiles or "").strip() for sp in st.species)
            raw = Chem.MolFromSmiles(merged, sanitize=False)
            if raw is None:
                return None
            try:
                raw.UpdatePropertyCache(strict=False)
            except Exception:
                pass
            for a in raw.GetAtoms():
                z = a.GetAtomicNum()
                if z > 1:
                    heavy[z] += 1
                    h_total += a.GetTotalNumHs()
                elif z == 1:
                    h_total += 1
                chg_sum += a.GetFormalCharge()
        else:
            for sp in st.species:
                m = Chem.MolFromSmiles((sp.smiles or "").strip())
                if m is None:
                    return None
                for a in m.GetAtoms():
                    z = a.GetAtomicNum()
                    if z > 1:
                        heavy[z] += 1
                        h_total += a.GetTotalNumHs()
                    elif z == 1:
                        h_total += 1
                    chg_sum += a.GetFormalCharge()
                    if a.GetNumRadicalElectrons() > 0:
                        has_rad = True
        return {"heavy": heavy, "h": h_total, "charge": chg_sum, "has_radical": has_rad}

    stats_by_id = {st.id: _stage_stats(st) for st in mir.stages}

    # 0. SN2 碳过渡态反回退硬校验：禁止在 kind="ts" 中使用无虚线部分键的碳 trigonal_bipyramid 或 5 实键五价碳
    raw_stages_by_id = {
        str(s.get("id") or ""): s for s in raw_stages if isinstance(s, dict)
    }
    for st in mir.stages:
        if st.kind != "ts":
            continue
        raw_st = raw_stages_by_id.get(st.id, {})
        raw_st_tpl = str(raw_st.get("coord_template") or "").strip().lower()
        tpl_checks: list[tuple[str, dict]] = []
        if raw_st_tpl:
            tpl_checks.append((raw_st_tpl, dict(st.template_params or {})))
        raw_sps = raw_st.get("species") if isinstance(raw_st.get("species"), list) else []
        for sp_idx, sp in enumerate(st.species):
            raw_sp_tpl = (
                str(raw_sps[sp_idx].get("coord_template") or "").strip().lower()
                if sp_idx < len(raw_sps) and isinstance(raw_sps[sp_idx], dict)
                else (sp.coord_template or "").strip().lower()
            )
            if raw_sp_tpl:
                tpl_checks.append((raw_sp_tpl, dict(sp.template_params or {})))
        for rtpl, rtp in tpl_checks:
            if rtpl in ("trigonal_bipyramid", "trigonal_bipyramidal", "tbp"):
                c_sym = str(rtp.get("center") or rtp.get("metal") or "").strip()
                ax_disp = str(rtp.get("axial_display") or "").strip().lower()
                if c_sym == "C" and ax_disp != "dash" and not st.partial_bonds:
                    errs.append(
                        f"过渡态 stage {st.id!r} 对碳中心使用了无虚线部分键的 coord_template='trigonal_bipyramid'；"
                        "SN2 过渡态必须使用点号拼接 SMILES 配合 partial_bonds（forming/breaking）绘制水平虚线部分键 HO···C···Br"
                    )
        if not st.partial_bonds:
            for sp in st.species:
                smi = (sp.smiles or "").strip()
                if sp.placeholder or not smi:
                    continue
                raw_m = Chem.MolFromSmiles(smi, sanitize=False)
                if raw_m is None:
                    continue
                try:
                    raw_m.UpdatePropertyCache(strict=False)
                except Exception:
                    pass
                if any(
                    a.GetAtomicNum() == 6 and (a.GetDegree() >= 5 or a.GetDegree() + a.GetTotalNumHs() >= 5)
                    for a in raw_m.GetAtoms()
                ):
                    errs.append(
                        f"过渡态 stage {st.id!r} 包含 5 配位实键碳 ({smi}) 且缺少 partial_bonds；"
                        "SN2 过渡态严禁画 5 条实键五价碳，请用点号拼接物种并声明 partial_bonds（forming/breaking）"
                    )
                    break

    # 1. 闭壳层 SN2 过渡态 SMILES 化学完整性护栏（亲核试剂 O 丢 H / 中性孤立卤素引发虚假自由基）
    for st in mir.stages:
        if st.kind != "ts" or not st.partial_bonds:
            continue
        non_ph_smis = [(sp.smiles or "").strip() for sp in st.species if not sp.placeholder and (sp.smiles or "").strip()]
        if not non_ph_smis:
            continue
        raw_ts = Chem.MolFromSmiles(".".join(non_ph_smis), sanitize=False)
        if raw_ts is None:
            continue
        try:
            raw_ts.UpdatePropertyCache(strict=False)
        except Exception:
            pass
        amap = {a.GetAtomMapNum(): a for a in raw_ts.GetAtoms() if a.GetAtomMapNum() > 0}
        forming_maps = {pb.a_map for pb in st.partial_bonds if pb.kind in ("forming", "partial")} | {
            pb.b_map for pb in st.partial_bonds if pb.kind in ("forming", "partial")
        }
        all_pb_maps = {pb.a_map for pb in st.partial_bonds} | {pb.b_map for pb in st.partial_bonds}

        in_stages = [stage_by_id[ar.from_stage] for ar in in_arrows.get(st.id, ())]
        out_stages = [stage_by_id[ar.to_stage] for ar in out_arrows.get(st.id, ())]
        in_arrow_txt = " ".join(
            " ".join(ar.reagents_above + ar.conditions_below) for ar in in_arrows.get(st.id, ())
        )
        is_homolysis_ts = bool(_HOMOLYSIS_OR_RAD_ARROW_RE.search(in_arrow_txt))
        has_oh_reactant = any(_stage_has_hydroxide(rs) for rs in in_stages)

        if has_oh_reactant:
            for mk in sorted(forming_maps):
                a = amap.get(mk)
                if a is not None and a.GetAtomicNum() == 8 and a.GetDegree() == 0 and a.GetTotalNumHs() == 0:
                    errs.append(
                        "SN2 过渡态中亲核试剂 O 丢失了 H 原子（不能写 [O-] 或 [O]，请使用 [OH-:1].[CH3:2][Br:3]）"
                    )
                    break

        is_ionic_sn2_ts = (
            not is_homolysis_ts
            and (
                len(st.partial_bonds) >= 2
                or bool(st.bracket_charge)
                or any(an.symbol in ("delta_plus", "delta_minus") for an in st.annotations)
                or any((stats_by_id.get(s.id) or {}).get("charge", 0) != 0 for s in in_stages + out_stages)
            )
        )
        if is_ionic_sn2_ts:
            for mk in sorted(all_pb_maps):
                a = amap.get(mk)
                if (
                    a is not None
                    and a.GetAtomicNum() in _HALIDE_SYMBOLS
                    and a.GetDegree() == 0
                    and a.GetFormalCharge() == 0
                    and a.GetTotalNumHs() == 0
                ):
                    sym = _HALIDE_SYMBOLS[a.GetAtomicNum()]
                    errs.append(
                        f"SN2 过渡态中离去基团 [{sym}:{mk}] 为无共价键的中性原子，会引入虚假自由基电子；"
                        '请保持与底物碳共价连接或标明离子形式（如 [OH-:1].[CH3:2][Br:3] 并设置 bracket_charge="-"）'
                    )
                    break

    # 2. 步级质量与电荷守恒预提交护栏
    eff_charge: dict[str, int] = {}
    for st in mir.stages:
        stt = stats_by_id.get(st.id)
        if stt is None:
            continue
        q = int(stt["charge"])
        if q == 0 and st.kind == "ts":
            bc_q = _parse_bracket_charge_int((st.bracket_charge or "").strip().replace("-", "\u2212"))
            if bc_q is not None and bc_q != 0:
                q = bc_q
            else:
                for ar in in_arrows.get(st.id, ()):
                    if ar.from_stage in eff_charge:
                        q = eff_charge[ar.from_stage] + _parse_arrow_charge_delta(
                            ar.reagents_above, ar.conditions_below
                        )
                        if q != 0:
                            break
        eff_charge[st.id] = q

    for ar in mir.arrows:
        from_st = stage_by_id.get(ar.from_stage)
        to_st = stage_by_id.get(ar.to_stage)
        if from_st is None or to_st is None:
            continue
        f_stat = stats_by_id.get(from_st.id)
        t_stat = stats_by_id.get(to_st.id)
        if f_stat is None or t_stat is None:
            continue

        arrow_txt = " , ".join(list(ar.reagents_above or ()) + list(ar.conditions_below or ()))
        if (
            any(ca.electrons == 1 for ca in from_st.curved_arrows)
            or f_stat["has_radical"]
            or t_stat["has_radical"]
            or _HOMOLYSIS_OR_RAD_ARROW_RE.search(arrow_txt)
        ):
            continue

        q_from = eff_charge.get(from_st.id, f_stat["charge"])
        q_to = eff_charge.get(to_st.id, t_stat["charge"])
        arrow_q_delta = _parse_arrow_charge_delta(ar.reagents_above, ar.conditions_below)

        # (a) 丢失卤素离去基团（如 t-BuBr -> t-Bu+ 既未写 '- Br-' 也未在产物中列出 [Br-]）
        halide_missing = False
        if q_to > 0 and q_to > q_from:
            for hz, hsym in _HALIDE_SYMBOLS.items():
                if f_stat["heavy"][hz] > t_stat["heavy"][hz]:
                    halide_mentioned = bool(
                        re.search(
                            rf"(?:^|[\s,;，；+−-])(?:H?{hsym})(?:[-−⁻]|[\s,;，；]|$)",
                            arrow_txt,
                        )
                    )
                    if not halide_mentioned:
                        errs.append(
                            f"步骤 {ar.from_stage} -> {ar.to_stage} 缺少离去基团 {hsym}⁻"
                            f"（请在箭头条件写 '- {hsym}-' 或在产物加入 [{hsym}-] 以保证质量与电荷守恒）。"
                        )
                        halide_missing = True
                        break

        # (b) 正电荷/质子凭空消失（如 TS2(+1) / t-BuOH2+ -> t-BuOH 既未写 '- H+' 也未在产物补全 [OH3+]）
        if not halide_missing and q_from > 0:
            expected_q = q_from + arrow_q_delta
            if q_to < expected_q and not _DEPROTONATION_OR_BASE_RE.search(arrow_txt):
                errs.append(
                    f"步骤 {ar.from_stage} -> {ar.to_stage} 电荷/质子不守恒"
                    "（正电荷或质子凭空消失，请补全质子化中间体或在箭头条件标注 '- H+' / 产物补全 [OH3+]）。"
                )

    return errs


def plan(request: str, api_key: str, model: str = DEFAULT_MODEL, log=lambda s: None,
         use_pubchem: bool = True, chat_fn=None, api_base: str = "",
         confidential: bool | None = None) -> dict:
    """返回 dict(text=模型文字, plan=清单或 None)。plan = {compounds, preset, preset_language, columns, show_*, notes...}"""
    url = resolve_api_url(api_base)
    eff_conf = is_confidential_mode() if confidential is None else bool(confidential)
    assert_outbound_allowed(url, service="大模型 API", confidential=eff_conf)
    is_local = is_local_url(url)
    if not api_key and not is_local:
        raise LLMError("请先在设置里填写 API Key（DeepSeek 或 Google AI Studio）")

    eff_pubchem = bool(use_pubchem) and not eff_conf
    system_prompt = LOCAL_SYSTEM if is_local else SYSTEM
    if eff_conf:
        system_prompt += (
            "\n17. 保密离线模式已开启：PubChem 公网查询已完全禁用，仅可使用本地词典/缓存与 RDKit 解析。"
            "每个化合物（包括常见分子如联苯/阿司匹林）都必须附上准确的 smiles 字段（与可读 name/label 一起填写），"
            "拿不准分子式或手性时先调用 check_smiles 校验。"
        )

    tool_repairs: dict[str, int] = {}

    def _guard_tool(name: str, args: dict, prefix: str) -> dict | None:
        if tool_repairs.get(name, 0) >= 2:
            return None
        errs = _find_tool_validation_errors(name, args)
        if not errs:
            return None
        tool_repairs[name] = tool_repairs.get(name, 0) + 1
        return {"error": prefix + "；".join(errs)}

    def handle(name, args):
        if name == "draw":
            err = _guard_tool(
                name,
                args,
                "以下化合物的 SMILES 无效且本地词典未收录，请修正（建议先用 check_smiles 校验）后重新调用 draw：",
            )
            if err is not None:
                return err, None
            return {"ok": True, "note": "清单已提交，正在画"}, args
        if name == "format_style":
            return {"ok": True, "note": "样式规范化指令已提交"}, {
                "action": "format_style",
                "format_style": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "generate_scope":
            err = _guard_tool(
                name,
                args,
                "generate_scope 的 SMILES 校验未通过，请修正后重新调用 generate_scope：",
            )
            if err is not None:
                return err, None
            return {"ok": True, "note": "底物拓展表生成指令已提交"}, {
                "action": "generate_scope",
                "generate_scope": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "lint_chemistry":
            return {"ok": True, "note": "化学合理性自检指令已提交"}, {
                "action": "lint_chemistry",
                "lint_chemistry": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "annotate_properties":
            return {"ok": True, "note": "SI 理化性质标注指令已提交"}, {
                "action": "annotate_properties",
                "annotate_properties": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "import_structures":
            if (args.get("kind") or "structures") == "experimental" and args.get("reaction_steps"):
                return {"ok": True, "note": "实验段落反应式抽取指令已提交"}, {
                    "reaction_steps": list(args["reaction_steps"]),
                    "title": str(args.get("title") or "").strip(),
                    "experimental_text": str(args.get("content") or ""),
                    "notes": args.get("notes", ""),
                }
            return {"ok": True, "note": "批量导入指令已提交"}, {
                "action": "import_structures",
                "import_structures": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "export_structures":
            return {"ok": True, "note": "多格式导出指令已提交"}, {
                "action": "export_structures",
                "export_structures": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "draw_catalytic_cycle":
            err = _guard_tool(
                name,
                args,
                "draw_catalytic_cycle 结构或 SMILES 校验未通过，请修正后重新调用 draw_catalytic_cycle：",
            )
            if err is not None:
                return err, None
            payload = {
                "action": "draw_catalytic_cycle",
                "draw_catalytic_cycle": dict(args),
                "notes": args.get("notes", ""),
            }
            if args.get("revision_of"):
                payload["revision_of"] = str(args["revision_of"]).strip()
            return {"ok": True, "note": "催化循环绘制指令已提交"}, payload
        if name == "draw_mechanism":
            err = _guard_tool(
                name,
                args,
                "draw_mechanism 校验未通过，请修正后重新调用 draw_mechanism：",
            )
            if err is not None:
                return err, None
            payload = {
                "action": "draw_mechanism",
                "draw_mechanism": dict(args),
                "notes": args.get("notes", ""),
            }
            if args.get("revision_of"):
                payload["revision_of"] = str(args["revision_of"]).strip()
            return {"ok": True, "note": "反应机理绘制指令已提交"}, payload
        if name == "edit_canvas":
            err = _guard_tool(
                name,
                args,
                "edit_canvas 的 SMILES 校验未通过，请修正后重新调用 edit_canvas：",
            )
            if err is not None:
                return err, None
            return {"ok": True, "note": "局部微调指令已提交"}, {
                "action": "edit_canvas",
                "edit_canvas": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "history_control":
            return {"ok": True, "note": "历史控制指令已提交"}, {
                "action": "history_control",
                "history_control": dict(args),
                "notes": args.get("notes", ""),
            }
        return run_tool(name, args, eff_pubchem), None

    chat_state = {"include_tools": True}
    fn = chat_fn or (
        lambda msgs, k, m, tls: chat(msgs, k, m, tls, api_base=api_base, confidential=eff_conf, _state=chat_state)
    )
    with confidential_scope(eff_conf):
        text, p = _loop(request, api_key, model, system_prompt, TOOLS, handle, log, fn)
    if p is not None and p.get("action") not in (
        "format_style",
        "generate_scope",
        "lint_chemistry",
        "annotate_properties",
        "import_structures",
        "export_structures",
        "draw_catalytic_cycle",
        "draw_mechanism",
        "edit_canvas",
        "history_control",
    ):
        p["compounds"] = [
            c for c in (p.get("compounds") or [])
            if c.get("name") or c.get("smiles") or c.get("coord_template")
        ]
    return dict(text=text, plan=p)


def _compound_from_item(c: dict) -> Compound:
    tp = c.get("template_params")
    return Compound(
        query=c.get("name", ""),
        display=c.get("label", ""),
        sub=c.get("sublabel", ""),
        smiles=c.get("smiles", ""),
        placeholder=bool(c.get("placeholder", False)),
        coord_template=str(c.get("coord_template") or "").strip(),
        template_params=dict(tp) if isinstance(tp, dict) else {},
    )


def compounds_from_plan(p: dict) -> list[Compound]:
    """预设清单在前（已是教科书顺序），其后是模型逐个列出的化合物。若为反应式，合并反应物与产物。"""
    out = compounds_from_preset(p["preset"], p.get("preset_language") or "en") if p.get("preset") in PRESETS else []
    for c in p.get("compounds") or []:
        out.append(_compound_from_item(c))
    if p.get("reaction_steps"):
        for step in p["reaction_steps"]:
            for c in step.get("reactants") or []:
                out.append(_compound_from_item(c))
            for c in step.get("structures_above") or []:
                out.append(_compound_from_item(c))
            for c in step.get("structures_below") or []:
                out.append(_compound_from_item(c))
            for c in step.get("products") or []:
                out.append(_compound_from_item(c))
    elif p.get("reaction"):
        rxn = p["reaction"]
        for c in rxn.get("reactants") or []:
            out.append(_compound_from_item(c))
        for c in rxn.get("products") or []:
            out.append(_compound_from_item(c))
    return out


_AGENT_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_CHINESE_ONLY_CUES = (
    "只要中文",
    "仅中文",
    "纯中文",
    "不要英文",
    "不显示英文",
    "不用英文",
    "全中文",
    "中文标签",
    "用中文",
)
_BILINGUAL_OR_ENGLISH_CUES = (
    "中英文",
    "中英双语",
    "双语",
    "带英文",
    "加英文",
    "英文名",
    "英文",
    "in english",
    "english name",
    "english label",
    "english",
    "bilingual",
)


def _plan_has_cjk_species_labels(p: dict) -> bool:
    """检查反应式、催化循环或反应机理 plan 中是否包含中文物种名称/标签。"""
    if not isinstance(p, dict):
        return False

    def _walk(obj) -> bool:
        if isinstance(obj, str):
            return bool(_AGENT_CJK_RE.search(obj))
        if isinstance(obj, list):
            return any(_walk(x) for x in obj)
        if isinstance(obj, dict):
            for k in ("name", "label", "text", "species", "nodes", "edges", "entering", "leaving",
                      "branches", "off_cycle", "cycles", "bridges", "stages",
                      "reaction", "reaction_steps", "reactants", "products",
                      "draw_catalytic_cycle", "catalytic_cycle", "draw_mechanism", "mechanism"):
                if k in obj and _walk(obj[k]):
                    return True
        return False

    return _walk(p)


def options_from_plan(
    p: dict,
    base: RenderOptions | None = None,
    request: str = "",
    memory=None,
) -> RenderOptions:
    """模型只能设置白名单里的选项（列数、英文名、分子式、紧凑行距、标题）；native_labels 等用户偏好来自 base。
    严格防误触：若用户提问未明确要求'分子式'或'化学式'，强制关闭 show_formula；
    同时遵守中文/双语标签语言偏好并在多轮 SessionMemory 中持续保持一致。"""
    opts = RenderOptions.from_args(p, base)
    req_text = (request or "").strip()
    req_lower = req_text.lower()
    if req_text:
        if not any(k in req_lower for k in ("分子式", "化学式", "formula")):
            opts.show_formula = False

    has_req_cjk = bool(_AGENT_CJK_RE.search(req_text))
    explicit_show_english: bool | None = None
    explicit_lang = ""
    if req_text:
        if any(k in req_lower for k in _CHINESE_ONLY_CUES):
            explicit_show_english = False
            explicit_lang = "zh"
        elif any(k in req_lower for k in _BILINGUAL_OR_ENGLISH_CUES):
            explicit_show_english = True
            explicit_lang = "bilingual" if any(k in req_lower for k in ("中英", "双语", "bilingual")) else "en"

    is_cycle_or_mech = bool(
        isinstance(p, dict)
        and (
            p.get("action") in ("draw_catalytic_cycle", "draw_mechanism")
            or p.get("draw_catalytic_cycle")
            or p.get("catalytic_cycle")
            or p.get("draw_mechanism")
            or p.get("mechanism")
        )
    )
    is_draw_reaction = bool(
        isinstance(p, dict)
        and (p.get("reaction") or p.get("reaction_steps"))
    )
    plan_explicit_eng = isinstance(p, dict) and p.get("show_english") is not None
    mem_pref = getattr(memory, "preferred_show_english", None) if memory is not None else None

    if explicit_show_english is not None:
        opts.show_english = explicit_show_english
        opts.prefer_chinese = not explicit_show_english
        if memory is not None and hasattr(memory, "set_language_preference"):
            memory.set_language_preference(explicit_lang, explicit_show_english, commit=False)
    elif plan_explicit_eng:
        if not opts.show_english and (has_req_cjk or _plan_has_cjk_species_labels(p)):
            opts.prefer_chinese = True
        else:
            opts.prefer_chinese = False
        if memory is not None and hasattr(memory, "set_language_preference"):
            memory.set_language_preference("bilingual" if opts.show_english else "zh", opts.show_english, commit=False)
    elif mem_pref is not None:
        opts.show_english = bool(mem_pref)
        if not opts.show_english and (has_req_cjk or _plan_has_cjk_species_labels(p)):
            opts.prefer_chinese = True
    elif is_cycle_or_mech or is_draw_reaction:
        if _plan_has_cjk_species_labels(p) or has_req_cjk:
            opts.show_english = False
            opts.prefer_chinese = True
            if memory is not None and hasattr(memory, "set_language_preference"):
                memory.set_language_preference("zh", False, commit=False)

    return opts
