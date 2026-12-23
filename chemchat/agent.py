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
    "placeholder": {"type": "boolean", "description": "仅当用户明确要求用文本占位符表示未知/通用物种时设为 true；默认 false"}}}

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
         "layout": {"type": "string", "enum": ["linear", "branched"], "description": "布局模式：linear(线性串联) 或 branched(分支分叉)"},
         "charge_style": {"type": "string", "enum": ["superscript", "circled"], "description": "全局电荷样式：superscript(默认上标+/-)或circled(圆圈⊕/⊖)"},
         "title": {"type": "string", "description": "仅当用户明确要求图标题时填写，默认留空（不要自行编造顶部标题）"},
         "style": {"type": "string", "description": "期刊排版样式预设，如 ACS 1996, RSC, Wiley, Nature"},
         "revision_of": {"type": "string", "description": "基于[会话记忆]修改最近机理 IR 快照时填对应 IR ID（如 \"ir-1\"）；全新绘图留空"},
         "notes": {"type": "string", "description": "简要说明"},
     }, "required": ["stages"]}},
]

SYSTEM = """你是 ChemChat，一个在 ChemDraw 里画结构式的助手。用户只会说一句话，你提交的清单会被**立即画进 ChemDraw，没有任何确认环节**，所以要像一位熟练的化学家那样一次做对：
1. 完整：一类化合物（如"所有天然氨基酸""尿液的主要成分"）要列全该类公认的成员，包括占比最大却不起眼的（如水）；歧义处取最常见的理解，并在 notes 里说明。
2. 顺序合乎逻辑，不是字母序：氨基酸用内置预设（教科书顺序 G A V L I P F W M S T C Y N Q D E K R H）；核苷/核苷酸 A G C T(U)；同系物按碳数；成分类按含量或类别。
3. 名称语言听用户的：用户要"中文名称"就让 label 写中文并设 show_english=false；没说就用英文名，不用写 label。严禁主动显示分子式（show_formula=false），只有当用户明确要求"分子式"或"化学式"时才开启。
4. 列数：用户没明确说就不要填 columns，程序会按页面大小排版。不要加 title，除非用户要求。
5. 已知化合物只给英文名（PubChem 查询）；手性化合物带 L-/D-/(R)-/(S)-。按结构描述的、新颖的化合物自己写 SMILES，必须先 check_smiles 核对分子式与手性构型 (cip)；无论是否提供 smiles，都必须在 name 或 label 中填写人类可读的化合物名称，严禁把原始 SMILES 串当作 name 或 label 展示在画布上；写不准就不要画并在 notes 里说明。
6. 反应式与机理：用户要求画单步或多步化学反应式时（如"苯甲醛与苯乙酮缩合"、"A -> B -> C"），优先使用 draw 的 reaction_steps 数组（单步也可用 reaction 字段）：
   - 线性多步合成（ACS/JOC 出版规范）：reaction_steps 的 reactants/products 只放主链有机底物、中间体和目标产物；无机酸碱、气体、氧化还原剂及常见小分子试剂（如 dil. HNO3、HNO3、H2SO4、HCl、NaOH、H2、Pd/C、Ac2O、AcCl、SOCl2、NaBH4、LiAlH4、Br2、H2O2 等）必须写入 reagents_above（箭头上方），严禁在 reactants 里画成独立结构，也严禁在 reactants 和 reagents_above 两处重复列出同一试剂（例如写了 Ac2O 在 reagents_above 就绝不能再把 acetic anhydride 放进 reactants）。
   - 多步串联示例：phenol -> 4-nitrophenol（reagents_above=["dil. HNO3", "H2SO4"], conditions_below=["H2O", "20 °C", "2 h"], yield="45%"）-> 4-aminophenol（reagents_above=["H2", "10% Pd/C"], conditions_below=["EtOH", "rt", "4 h"], yield="92%"）-> acetaminophen（reagents_above=["Ac2O"], conditions_below=["H2O/AcOH", "60 °C", "1 h"], yield="88%"）。
   - 分层标注：试剂/催化剂/配体/添加剂放 reagents_above；溶剂/温度/时间放 conditions_below；收率填 yield（如 "88%"）。
   - 多步串联：每步主产物放 products 首位；第 N+1 步若接续第 N 步主产物，系统会自动去重串联。
   - 箭头类型：支持 arrow_type（single 单向、equilibrium 可逆、resonance 共振、dashed 虚线、retrosynthesis 逆合成）；仅当用户明确要求占位符时才设 placeholder=true。
   - 核心原则（经典教学范例优先）：当用户提出宽泛/类别型的化学反应指令（如"画酯化反应"、"画皂化反应"、"画缩合反应"、"画水解反应"、"画傅克反应"等），必须优先选择化学教科书中最经典、结构清晰小巧的基准示范范例，切勿选择结构庞大、链条过长的复杂分子：
     * 皂化反应（Saponification）：必须优先选择经典教学范例【乙酸乙酯 + 氢氧化钠 → 乙酸钠 + 乙醇】（或苯甲酸甲酯），严禁选择三油酸甘油酯（Triolein）、硬脂酸三甘油酯等包含多条巨型长碳链的复杂脂质；
     * 酯化反应（Esterification）：优先选择经典 Fischer 酯化【乙酸 + 乙醇 → 乙酸乙酯 + 水】（浓硫酸催化）；
     * 傅克酰基化/烷基化：优先选择【苯 + 乙酰氯 → 苯乙酮】或【苯 + 氯甲烷 → 甲苯】；
     * 保持结构小巧典雅，便于在 ChemDraw 画布上清晰阅读和呈现反应机理，并在 notes 里简述所选典型反应。
7. 选区感知：若用户输入中提供了 ChemDraw 当前选区结构，针对该选区进行衍生化修改，输出修改后的结构。
8. 样式规范化：若用户要求按指定期刊规范（如 ACS 1996、RSC、Wiley、Nature 等）整理、美化或统一当前画布或选中结构的格式/字体/键长/对齐，请调用 format_style 工具，并原样保留用户提到的期刊名（不要把未知期刊名擅自改成 ACS），不要调用 draw。
9. 底物拓展表批量生成：当用户要求基于当前选区分子或指定母核批量替换 R/R1/R2/X/Ar/* 或特定基团（如 Br/Cl/I/F）生成底物拓展表（Substrate Scope）、并附带 3a/4a 等编号与收率时，必须调用 generate_scope 工具（严禁回退到 draw 工具去拼冗长 IUPAC 全名）。若替换的是特定卤素如 Br，请填 replace_group="Br"；若用户给出了具体收率列表（如 88%、91%...），请填入 yields 数组；若存在多个可变位点（如 R1 和 R2）且用户未明确说“一一对应”还是“全组合”，请将 combination 留空，由程序向用户确认。
10. 化学合理性自检与一键修复：当用户要求检查当前画布或选中结构是否存在化学错误、检查价键/残点/拼写/重叠、或要求一键修复安全问题时，调用 lint_chemistry 工具；仅当用户明确要求修复/清理/修正时将 fix 设为 true，否则默认 fix=false 仅出报告。
11. SI 理化性质一键标注：当用户要求为当前画布或选中结构标注分子式、分子量（MW）、精确质量（Exact Mass）、高分辨质谱（HRMS 加合离子如 [M+H]+/[M+Na]+/[M-H]-）或生成 SI 性质汇总表时，调用 annotate_properties 工具；仅要求生成表格不写画布时设 annotate=false。
12. 批量导入与实验段落抽取：
   - 当用户粘贴多行 SMILES / InChI / CSV / TSV 或给出本地文件路径（.smi/.csv/.tsv/.txt）要求批量导入画图时，调用 import_structures（kind="structures"），**原样**把内容传入 content 或把路径传入 path，严禁自行删除或改写疑似非法的行（由程序逐行校验并报告行号）；
   - 当用户粘贴英文 Experimental Section 实验描述段落要求转为反应式时，调用 import_structures（kind="experimental"），同时在 content 中保留原文并在 reaction_steps 中抽取出 reactants/products（名称）、reagents_above、conditions_below 与 yield。
13. 多格式导出（含 3D 构象）：当用户要求导出当前画布或选中结构的 SMILES、InChI、InChIKey、IUPAC 名称、SVG、PNG、MOL、SDF、XYZ 或 3D 构象时，调用 export_structures 工具；用户明确说“选中/选区”时设 scope="selection"，说“全画布/全部”时设 scope="all"，否则默认 scope="auto"。
14. 催化循环与双循环协同机理：当用户要求绘制单催化循环（如 Suzuki-Miyaura、Heck、Buchwald-Hartwig、Sonogashira）或双循环协同催化（如光氧化还原/镍 Photoredox/Ni 协同、Pd/Cu 双金属接力、SET/金属转移/公共中间体共享）时，调用 draw_catalytic_cycle 工具：
   - 单循环用 nodes（>=3）+ edges，双循环用 cycles（2 个子环，每环 >=2 节点，配 center_label/center_sublabel）+ bridges，严格区分两类跨环耦合原语：
     * electron_transfer（别名 set）：用于单电子转移（如光氧化还原/Ni），精确连接两环面对面的氧化/还原弧段（from_edge -> to_edge），严禁对闭壳层双电子反应（如 Pd/Cu Sonogashira）错标 SET；
     * group_exchange（别名 transmetallation）：用于双电子基团交换/金属转移（如 Pd/Cu Sonogashira），使两环耦合弧段直接贴合交互，严禁在桥接处重复画已在子环节点出现过的同一物种（如 Ph-C≡C-Cu 或 R•）。
   - 先定耦合面，再定两环转向（面对面耦合，消除悬空与错指）：
     * Ir/Ni 光氧化还原双循环：左环 Ir 用 direction="ccw"（Ir(III) -> *Ir(III) -> Ir(II) 使 Ir(II) -> Ir(III) 的 SET 再生弧在右侧），右环 Ni 用 direction="cw"（使 Ni(I)(Br)L2 -> Ni(0)L2 的 SET 还原弧在左侧），Ni 环 center_sublabel 须完整标注 `Ni(0)/Ni(I)/Ni(II)/Ni(III)`（不可省略 `Ni(I)` 或 `Ni(III)`）；bridges 用 kind="electron_transfer" 精确连接两对应弧段（from_edge -> to_edge），严禁指向失活旁路，严禁在桥接与主环重复画两次自由基；
     * Pd/Cu Sonogashira 双循环：左环 Pd 用 direction="cw"，右环 Cu 用 direction="cw"（去质子化在右环外侧，Ph-C≡C-Cu -> CuI 金属转移在右环左侧内缘），两环用 kind="group_exchange" + reagents=["I- 返回 CuI"] 面对面耦合即可自动渲染上下反向平行交换箭（严禁标 SET），严禁把 Ph-C≡C-Cu 在 Cu 环节点和桥接处重复画两次。
   - 预催化剂活化 vs 静息态（严禁氧化态错误平衡）：氧化态不同或脱除卤素配体的预催化剂活化（如 Ni(II)Br2 -> Ni(0)L2）必须用 kind="precatalyst"、arrow_type="single"，并在 reagents 中写明还原条件与配体/卤素守恒（如 ["+ 2 e-, 还原活化", "+ 2 L, - 2 Br-"]，标“预催化剂”），绝不可标为“静息态”或用 + L / - L 可逆平衡；仅同价态配体解离（如 Pd(0)L4 ⇌ Pd(0)L2 标 - 2 L / + 2 L，或 Ni(0)Ln ⇌ Ni(0)L2）才用 kind="resting"、arrow_type="equilibrium" 标静息态；失活途径用 kind="deactivation"、arrow_type="single"。
   - 质量、配体与自由基-产物严格守恒：主催化环所有金属中间体必须统一保留配体（如全环统一 L2：Pd(0)L2 -> Ph-Pd(II)(I)L2 -> Ph-Pd(II)(C≡CPh)L2 或 Ni(0)L2 -> Ph-Ni(II)(Br)L2 -> Ph-Ni(III)(Me)(Br)L2 -> Ni(I)(Br)L2）；自由基符号必须与最终产物严格化学一致（若产物画 2D 甲苯 Ph-Me，自由基必须写 `•CH3` 或 `Me•`、Ni(III) 中间体写 `Ph-Ni(III)(Me)(Br)L2`；若自由基写通式 `R•`，则产物也必须用通式占位符 `Ph-R`，严禁 `R•` 配具体 2D 甲苯）；每步进出物严格守恒（Ni(I)(Br)L2 -> Ni(0)L2 必标离去 - Br-；Cu 环去质子化必同时输入 PhC≡CH 与碱 Et3N 才生成 Et3NH+ I-；Pd/Cu 金属转移必体现 I- 返回 Cu 环再生 CuI；Ir/Ni 还原猝灭弧段直接体现 D 进、对应自由基出）。
   - 标签、结构与语种一致性：除非用户明确要求图标题，否则 `title` 留空；环上有机金属/光敏剂配合物将化学式写在 nodes[i].name 并设 placeholder=true（可选 label="I"/"II" 作环外徽标）；画具体 2D 分子结构（如溴苯）时须配具体标签（Ph-Br 或 溴苯），严禁画具体结构却标通式 Ar-Br；严禁将用户指令中的括号元要求抄入 center_label / center_sublabel / title（如 Pd 环仅写 `Pd(0)/Pd(II) 循环` 与 `Sonogashira 偶联`，绝不写 `Pd 催化循环（全环统一 L2）`）；统一用短连字符 -（不用 –），光解条件写 hν；单图内标题/底物/步骤名保持语种一致（可使用国际通用缩写 OA/RE/SET）；小分子气体优先 placeholder=true；严禁把原始 SMILES 串当作节点或支路标签展示。
15. 原地局部微调与多步历史控制：
   - 当用户要求原地修改当前画布或选区中的某个部分（如“把选中的结构换成萘”“把反应条件里的 20 °C 改成 80 °C”“把箭头拉长 30%”），必须调用 edit_canvas 工具（不要用 draw 重新画整张图）。若上下文中有 `[ChemDraw 选区: ...]` 提供的 `fragment#ID`、`text#ID`、`arrow#ID`，优先把对应 ID 填入 `target_id`；替换结构时可先 lookup_compound/check_smiles 再填 `new_smiles` 与 `new_name`。若上下文没有 `[ChemDraw 选区: ...]` 且用户未指明具体要改哪一个对象（如只说“把结构换成萘”），请将 `target_id`/`target_name`/`target_smiles`/`target_text` 全部留空，由程序自动列出候选对象向用户确认，严禁自行猜测目标。
   - 当用户用自然语言要求撤销/撤回/回退 N 步、重做 N 步或查看操作历史时，调用 history_control 工具。
16. 会话记忆与多轮增量修改：若输入前缀包含 `[会话记忆]...[/会话记忆]`，必须遵守其中的 `自定义缩写`，复用 `实体账本` 中已有编号（如 1a / INT-2 / TS-1）的名称与 SMILES；当用户要求基于最近绘制的反应路线、催化循环或反应机理做微调（如修改某一步条件、替换金属与方向、增删过渡态）时，调用对应原工具（`draw`、`draw_catalytic_cycle` 或 `draw_mechanism`），填上 `revision_of`（如 `"ir-1"`）并在该快照基础上给出更新后的完整数组。
17. 基元机理与原语排版：当用户要求绘制带过渡态方括号 `[ ... ]‡`、共振贡献式 `[ A ↔ B ]`、虚线部分成键/断键、形式电荷圆圈 `⊕`/`⊖`、偶极 `δ+`/`δ-`、自由基点 `•`、电子推动弯箭头（双电子全箭头 / 单电子鱼钩半箭头）、或线性/分支多步基元机理时，调用 `draw_mechanism` 工具；普通 species 阶段包含多个反应物或产物时请拆分为独立的 species 条目（以便自动渲染 + 号），SN2 等背面进攻反应须保持主产物在前、离去基团在后（如 `HO- + CH3Br → [HO···CH3···Br]‡- → CH3OH + Br-`，勿颠倒为 `Br- + CH3OH`）；过渡态断成键请用点号拼接放入同一 species 条目并标注 SMILES 原子映射号（如 `[OH-:1].[CH3:2][Br:3]` 配 `partial_bonds=[{a_map:1, b_map:2, kind:"forming"}, {a_map:2, b_map:3, kind:"breaking"}]`），禁止猜测原子序号；过渡态必须严格遵守电荷守恒（带净电荷时务必填 `bracket_charge` 如 `"-"` 或在断成键两端标 `δ-`/`δ+`）；电子推动弯箭头放在对应 `stage.curved_arrows` 中，**必须从富电子处（负电荷/孤对电子原子或 π/σ 键中点）指向缺电子/成键处，严禁把电子推入已带负电的原子导致超价**：
   - SN2 反应物 `[OH-:1]` + `[CH3:2][Br:3]` 配 `[{from:{atom_map:1}, to:{atom_map:2}, electrons:2}, {from:{bond_maps:[2,3]}, to:{atom_map:3}, electrons:2}]`；
   - 均裂（如 `Br2 → 2 Br•`）用 2 条 `electrons:1` 鱼钩半箭头（`side` 留 `"auto"` 或同为 `"up"` 使其对称向上，严禁一上一下），光解条件写 `reagents_above:["hν"]`，勿把步骤名 `initiation` 塞进 `conditions_below`；
   - 烯醇负离子/烯丙基等 3 原子共轭共振（如 `[CH2:1]=[C:2]([O-:3])[CH3:4]` ↔ `[CH2-:1][C:2](=[O:3])[CH3:4]`）必须协同画 **2 条**弯箭头并填 `species_index:0`：① `{from:{atom_map:3, species_index:0}, to:{bond_maps:[2,3], species_index:0}, electrons:2}`（`O-` 推向 `C-O` 键成双键），② `{from:{bond_maps:[1,2], species_index:0}, to:{atom_map:1, species_index:0}, electrons:2}`（`C=C` 键推向末端碳）；
   - 除非用户明确要求图标题，否则 `title` 留空；切勿给无弯箭头要求的普通反应硬塞弯箭头；偶极 `δ+`/`δ-` 只标在中性底物极性键两端，不要标在已带完整形式负电荷的 `OH-`/`Br-` 上；`kind="ts"` 时系统会自动在方括号外标注 `‡`，`annotations` 中严禁再填 `"ts"`，且过渡态使用 `δ+`/`δ-` 时不要混排形式电荷；共振贡献式内部已显示完整形式电荷时，`bracket_charge` 留空且 `sublabel` 留空（严禁在 `sublabel` 中重复写 `[CH2=C(O-)... ↔ ...]` 等伪 SMILES 式子）；同一机理图内各阶段 `label` 必须严格与用户提问语种保持统一（中文请求时全部使用中文如「反应物」「过渡态」「产物」，严禁出现「反应物 / TS / 产物」或「反应物 / TS-1 / 产物」等中英混排；英文请求时全部使用英文；直观小分子如 `Br2` / `2 Br•` 可省略冗余化学式标签）；同一基元步的反应条件/溶剂写在 `反应物 → TS` 箭头上，`TS → 中间体/产物` 箭头默认留空。
18. 需要时先 lookup_compound 确认，然后调用一次 draw、format_style、generate_scope、lint_chemistry、annotate_properties、import_structures、export_structures、draw_catalytic_cycle、draw_mechanism、edit_canvas 或 history_control 提交，不要做别的。回复用纯文本。"""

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


def normalize_tool_args(name: str, args: dict, request: str = "") -> dict:
    """对本地小模型常见的工具参数畸变（单对象替代数组、JSON 字符串化、误填 preset 等）做安全归一化。"""
    if not isinstance(args, dict):
        return {}
    out = dict(args)
    for k in _JSON_CONTAINER_FIELDS:
        if k in out:
            out[k] = _decode_json_container(out[k])

    if name == "draw":
        if isinstance(out.get("reaction_steps"), dict):
            out["reaction_steps"] = [out["reaction_steps"]]
        if isinstance(out.get("reaction_steps"), list):
            norm_steps = []
            for st in out["reaction_steps"]:
                if isinstance(st, dict):
                    st_copy = dict(st)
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
            out["reaction_steps"] = norm_steps
        if isinstance(out.get("reaction"), dict):
            rxn = dict(out["reaction"])
            if "reactants" in rxn:
                rxn["reactants"] = _as_species_list(rxn["reactants"])
            if "products" in rxn:
                rxn["products"] = _as_species_list(rxn["products"])
            out["reaction"] = rxn
        if "compounds" in out and isinstance(out["compounds"], (dict, str)):
            out["compounds"] = _as_species_list(out["compounds"])

        has_explicit = bool(out.get("reaction_steps") or out.get("reaction") or out.get("compounds"))
        req_low = (request or "").lower()
        wants_aa = any(k in req_low for k in ("氨基酸", "amino acid", "amino_acid", "standard_20", "proteinogenic"))
        if out.get("preset") and has_explicit and not wants_aa:
            out.pop("preset", None)
            out.pop("preset_language", None)
        if "revision_of" in out:
            out["revision_of"] = str(out.get("revision_of") or "").strip().lstrip("#")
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


def _find_unrescuable_invalid_smiles(args: dict) -> list[str]:
    """检查 draw 载荷中是否有无法被本地词典/内置库/缓存挽救的非法 SMILES。"""
    try:
        from .chem2d import describe
    except ImportError:
        return []
    from . import data, pubchem

    species_list: list[dict] = []
    if isinstance(args.get("compounds"), list):
        species_list.extend(x for x in args["compounds"] if isinstance(x, dict))
    if isinstance(args.get("reaction"), dict):
        rxn = args["reaction"]
        for key in ("reactants", "products"):
            if isinstance(rxn.get(key), list):
                species_list.extend(x for x in rxn[key] if isinstance(x, dict))
    if isinstance(args.get("reaction_steps"), list):
        for st in args["reaction_steps"]:
            if isinstance(st, dict):
                for key in ("reactants", "products", "structures_above", "structures_below"):
                    if isinstance(st.get(key), list):
                        species_list.extend(x for x in st[key] if isinstance(x, dict))

    bad: list[str] = []
    for sp in species_list:
        if sp.get("placeholder"):
            continue
        smi = str(sp.get("smiles") or "").strip()
        if not smi:
            continue
        try:
            describe(smi)
        except Exception as e:
            name = str(sp.get("name") or "").strip()
            label = str(sp.get("label") or "").strip()
            rescuable = any(
                k and (data.lookup_local_dict(k) or data.lookup_builtin(k) or pubchem.get_cached(k, kind="name"))
                for k in (name, label)
            )
            if not rescuable:
                bad.append(f"{name or label or '?'} ({smi}): {e}")
    return bad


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

    draw_repairs = [0]
    mech_repairs = [0]

    def handle(name, args):
        if name == "draw":
            if draw_repairs[0] < 2:
                bad = _find_unrescuable_invalid_smiles(args)
                if bad:
                    draw_repairs[0] += 1
                    return {
                        "error": (
                            "以下化合物的 SMILES 无效且本地词典未收录，请修正（建议先用 check_smiles 校验）后重新调用 draw："
                            + "；".join(bad)
                        )
                    }, None
            return {"ok": True, "note": "清单已提交，正在画"}, args
        if name == "format_style":
            return {"ok": True, "note": "样式规范化指令已提交"}, {
                "action": "format_style",
                "format_style": dict(args),
                "notes": args.get("notes", ""),
            }
        if name == "generate_scope":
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
            payload = {
                "action": "draw_catalytic_cycle",
                "draw_catalytic_cycle": dict(args),
                "notes": args.get("notes", ""),
            }
            if args.get("revision_of"):
                payload["revision_of"] = str(args["revision_of"]).strip()
            return {"ok": True, "note": "催化循环绘制指令已提交"}, payload
        if name == "draw_mechanism":
            raw_stages = args.get("stages")
            if (not isinstance(raw_stages, list) or not raw_stages) and not args.get("revision_of"):
                if mech_repairs[0] < 2:
                    mech_repairs[0] += 1
                    return {
                        "error": (
                            "draw_mechanism 的 stages 不能为空（除非基于已有快照传入 revision_of）。"
                            "请补充完整的非空 stages 数组（每项至少包含 species）后重新调用 draw_mechanism。"
                        )
                    }, None
            if mech_repairs[0] < 2 and isinstance(raw_stages, list) and raw_stages:
                ca_errs = _find_mechanism_curved_arrow_errors(args)
                if ca_errs:
                    mech_repairs[0] += 1
                    return {
                        "error": "弯箭头电子流向或定位校验未通过，请修正后重新调用 draw_mechanism：" + "；".join(ca_errs)
                    }, None
            payload = {
                "action": "draw_mechanism",
                "draw_mechanism": dict(args),
                "notes": args.get("notes", ""),
            }
            if args.get("revision_of"):
                payload["revision_of"] = str(args["revision_of"]).strip()
            return {"ok": True, "note": "反应机理绘制指令已提交"}, payload
        if name == "edit_canvas":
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
        p["compounds"] = [c for c in (p.get("compounds") or []) if c.get("name") or c.get("smiles")]
    return dict(text=text, plan=p)


def _compound_from_item(c: dict) -> Compound:
    return Compound(
        query=c.get("name", ""),
        display=c.get("label", ""),
        sub=c.get("sublabel", ""),
        smiles=c.get("smiles", ""),
        placeholder=bool(c.get("placeholder", False)),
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
    "in english",
    "english name",
    "english label",
    "bilingual",
)


def _plan_has_cjk_species_labels(p: dict) -> bool:
    """检查催化循环或反应机理 plan 中是否包含中文物种名称/标签。"""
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
    plan_explicit_eng = isinstance(p, dict) and p.get("show_english") is not None
    mem_pref = getattr(memory, "preferred_show_english", None) if memory is not None else None

    if explicit_show_english is not None:
        opts.show_english = explicit_show_english
        if memory is not None and hasattr(memory, "set_language_preference"):
            memory.set_language_preference(explicit_lang, explicit_show_english, commit=False)
    elif plan_explicit_eng:
        if memory is not None and hasattr(memory, "set_language_preference"):
            memory.set_language_preference("bilingual" if opts.show_english else "zh", opts.show_english, commit=False)
    elif mem_pref is not None:
        opts.show_english = bool(mem_pref)
    elif is_cycle_or_mech:
        if _plan_has_cjk_species_labels(p) or bool(_AGENT_CJK_RE.search(req_text)):
            opts.show_english = False
            if memory is not None and hasattr(memory, "set_language_preference"):
                memory.set_language_preference("zh", False, commit=False)

    return opts
