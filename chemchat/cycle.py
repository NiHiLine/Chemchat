"""催化循环与环形反应机理排版引擎（Catalytic Cycle Builder v2）。

核心特性：
  - 单催化循环（3–8+ 节点）与双循环协同拓扑（左/右双子环，子环支持 2–8+ 节点）
  - 节点级自适应 Trim Angle（逐节点计算入射/出射裁剪角），防止弧形箭头刺入结构
  - 环中心两层标题（center_label + center_sublabel）与沿弧线外侧基元步名防碰撞排版
  - 边中点外切支路箭头（entering / leaving / both）与径向外偏移物种标签
  - 环外静息态/失活副平衡分支（off_cycle）：自动避障方向搜索与安全裁剪直箭头
  - 跨环协同桥接（transfer：SET/Transmetallation/HAT/EnT，shared_node：公共中间体）与多桥分离
  - 集成统一富文本引擎 richtext.py（化学式下标、电荷/激发态上标、自由基点、hν 衬线斜体）
  - 单顶层 <group>（含 ChemChat_Mech=cycle_block 保护标签）原子化输出与左边界 >= 36 pt 保护
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import re
import xml.etree.ElementTree as ET

from .cdxml import CJK_FONT_ID, FONT_ID, GREEK_FONT_ID, _fmt, _fragment, _wrap_width
from .ir import (
    clean_cycle_meta_label,
    normalize_arrow_type,
    normalize_bridge_coupling_mode,
    normalize_cycle_direction,
)
from .model import Rect
from .prepare import Unit
from .reactions import _format_chem_label, _wrap_cdxml
from .richtext import (
    FACE_BOLD,
    FACE_FORMULA,
    FACE_ITALIC,
    FACE_PLAIN,
    FACE_SUPERSCRIPT,
    Run,
    rich_runs_detailed,
    runs_to_cdxml,
)
from .styles import StylePreset, get_style
from .tidy import text_width

MARGIN = 36.0
MECH_TAG_NAME = "ChemChat_Mech"

_CHEM_SUBSCRIPT_HINT_RE = re.compile(r"(?:[A-Z][a-z]?|\)|\]|L)\d")
_NON_FORMULA_UNIT_RE = re.compile(
    r"^(?:"
    r"-?\d+(?:\.\d+)?\s*(?:°C|℃|K|h|hr|hrs|min|s|ms|d|%|mol%|wt%|equiv|eq|atm|bar|M|mM|mg|g|mL|L|mmol|mol|nm)\b"
    r"|\d+(?:\.\d+)?%"
    r"|\d+[A-Za-z]{1,2}"
    r"|(?:Step|Scheme|Cycle|Fig\.?|Entry|Eq\.?)\s*\d+[A-Za-z]?"
    r")$",
    re.IGNORECASE,
)
_SPECIAL_CYCLE_TOKEN_RE = re.compile(r"[^\s,;，；]+")
_TRAILING_CHARGE_BODY_RE = re.compile(
    r"^(?P<body>.+?)(?:\^(?P<c1>[+-]?\d*[+-])|(?P<c2>\d*[+-]))$"
)
_COMPLEX_OR_SPECIES_BODY_RE = re.compile(
    r"^(?:\[.*\]|.*\(.*\)|PC|Ar|R|Ph|Me|Et|Bu|Ac|OAc|OTf|OMe|OH|NH\d*|CN|CF\d*|"
    r"Pd|Ni|Ir|Ru|Rh|Cu|Fe|Co|Pt|Au|Ag|Mn|Cr|Mo|W|Ti|Zr|Zn|Br|Cl|I|F|O|N|S|P|B|H|C|X|L\d*)$"
)
_ELECTRON_TOKEN_RE = re.compile(r"^e[\-\u2212]$")
_CHEM_ENDASH_RE = re.compile(
    r"(?<=[A-Za-z)\]\u2022])\u2013(?=[A-Za-z0-9(\[*])|(?<=[0-9])\u2013(?=[A-Za-z(\[*])"
)
_CYCLE_UNICODE_NORM_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁺⁻", "0123456789+-")
_SPECIES_KEY_DASH_RE = re.compile(r"[\u2013\u2014\u2212]")
_METAL_SYMBOL_PATTERN = (
    r"(?:Sc|Ti|V|Cr|Mn|Fe|Co|Ni|Cu|Zn|Y|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|"
    r"La|Hf|Ta|W|Re|Os|Ir|Pt|Au|Hg|Al|Mg|Li|Sn|Bi|M)"
)
_METAL_IN_TOKEN_RE = re.compile(rf"(?<![A-Za-z]){_METAL_SYMBOL_PATTERN}(?![a-z])")
_METAL_DIRECT_R_LIGAND_RE = re.compile(
    rf"(?<![A-Za-z]){_METAL_SYMBOL_PATTERN}"
    rf"(?:\((?:0|I|II|III|IV|V|VI|VII|VIII)\))?"
    rf"(?:\([^()]*\)\d*)*"
    rf"(?:\]\d*)?"
    rf"\((?P<r>R)\)"
)
_CHIRAL_ORGANIC_FOLLOW_RE = re.compile(r"^-(?:[A-Za-z]{3,}|\d+-[A-Za-z])")


@dataclass
class CycleNodeSpec:
    """催化循环环上节点规格。"""

    unit: Unit
    outer_label: str = ""
    outer_sublabel: str = ""


@dataclass
class CycleBranchSpec:
    """催化循环边上的外切支路规格。"""

    direction: str = "in"  # "in" | "out"
    units: list[Unit] = field(default_factory=list)
    text: str = ""


@dataclass
class CycleEdgeSpec:
    """催化循环相邻节点间的有向弧边规格。"""

    label: str = ""
    reagents: list[str] = field(default_factory=list)
    arrow_type: str = "single"
    entering: list[CycleBranchSpec] = field(default_factory=list)
    leaving: list[CycleBranchSpec] = field(default_factory=list)


@dataclass
class OffCycleBranchSpec:
    """催化循环节点挂载的环外静息态/失活副平衡分支规格。"""

    node_index: int = 0
    units: list[Unit] = field(default_factory=list)
    label: str = ""
    sublabel: str = ""
    arrow_type: str = "equilibrium"
    reagents: list[str] = field(default_factory=list)
    kind: str = "resting"  # "resting" | "deactivation" | "off_cycle"
    side: str = "auto"     # "auto" | "top" | "bottom" | "left" | "right" | "outer"


@dataclass
class CycleSubLoopSpec:
    """双催化循环中的单个子循环规格。"""

    id: str = ""
    nodes: list[CycleNodeSpec] = field(default_factory=list)
    edges: list[CycleEdgeSpec] = field(default_factory=list)
    direction: str = "cw"
    center_label: str = ""
    center_sublabel: str = ""
    off_cycle: list[OffCycleBranchSpec] = field(default_factory=list)
    start_angle_deg: float | None = None


@dataclass
class CycleBridgeSpec:
    """双催化循环间的协同桥接规格（SET / 转金属化 / 基团交换 / 公共中间体等）。"""

    kind: str = "transfer"  # "transfer" | "shared_node"
    from_cycle: int = 0
    from_node: int | None = None
    from_edge: int | None = None
    to_cycle: int = 1
    to_node: int | None = None
    to_edge: int | None = None
    label: str = ""
    reagents: list[str] = field(default_factory=list)
    arrow_type: str = "single"
    units: list[Unit] = field(default_factory=list)
    coupling_mode: str = "auto"  # "auto" | "electron_transfer" | "group_exchange"


@dataclass
class CatalyticCycleScheme:
    """催化循环完整排版输入（兼容单循环与双循环协同拓扑）。"""

    nodes: list[CycleNodeSpec] = field(default_factory=list)
    edges: list[CycleEdgeSpec] = field(default_factory=list)
    direction: str = "cw"
    title: str = ""
    center_label: str = ""
    center_sublabel: str = ""
    off_cycle: list[OffCycleBranchSpec] = field(default_factory=list)
    cycles: list[CycleSubLoopSpec] = field(default_factory=list)
    bridges: list[CycleBridgeSpec] = field(default_factory=list)

    @property
    def is_dual(self) -> bool:
        return len(self.cycles) >= 2

    @property
    def all_nodes(self) -> list[CycleNodeSpec]:
        if self.cycles:
            return [nd for sub in self.cycles for nd in sub.nodes]
        return list(self.nodes)


@dataclass
class CycleLayoutResult:
    """催化循环排版输出与几何元数据（供绘图与测试断言使用）。"""

    cdxml: str
    rect: Rect
    center: tuple[float, float]
    radius: float
    node_angles: list[float]
    node_boxes: list[Rect]
    arc_spans: list[tuple[float, float]]
    drawn_units: list[Unit]
    warnings: list[str] = field(default_factory=list)
    cycle_centers: list[tuple[float, float]] = field(default_factory=list)
    cycle_radii: list[float] = field(default_factory=list)
    cycle_bounds: list[Rect] = field(default_factory=list)
    bridge_boxes: list[Rect] = field(default_factory=list)
    off_cycle_boxes: list[Rect] = field(default_factory=list)
    fit_scale: float = 1.0


def _iter_scheme_loops(scheme: CatalyticCycleScheme) -> list[CycleSubLoopSpec]:
    if scheme.cycles:
        return list(scheme.cycles)
    return [
        CycleSubLoopSpec(
            id="cycle_1",
            nodes=list(scheme.nodes),
            edges=list(scheme.edges),
            direction=scheme.direction,
            center_label=scheme.center_label,
            center_sublabel=scheme.center_sublabel,
            off_cycle=list(scheme.off_cycle),
        )
    ]


def cycle_drawn_units(scheme: CatalyticCycleScheme) -> list[Unit]:
    """按 XML 发射顺序返回催化循环中所有非占位符 Unit（供 default_checker 1:1 核对）。"""
    units: list[Unit] = []
    for loop in _iter_scheme_loops(scheme):
        for node in loop.nodes:
            if not node.unit.is_placeholder:
                units.append(node.unit)
        for edge in loop.edges:
            for br in list(edge.entering) + list(edge.leaving):
                for u in br.units:
                    if not u.is_placeholder:
                        units.append(u)
        for oc in loop.off_cycle:
            for u in oc.units:
                if not u.is_placeholder:
                    units.append(u)
    if scheme.is_dual:
        for bridge in scheme.bridges:
            for u in bridge.units:
                if not u.is_placeholder:
                    units.append(u)
    return units


# ------------------------------------------------------------ 统一富文本渲染（richtext.py）

def _normalize_cycle_text(text: str) -> str:
    """规范化催化循环文本：统一希腊前缀、化学结构 en-dash 为短连字符 '-'、Unicode 上下标为标准可排版字符。"""
    if not text:
        return ""
    s = _format_chem_label(text)
    if "\u2013" in s:
        s = _CHEM_ENDASH_RE.sub("-", s)
    s = s.translate(_CYCLE_UNICODE_NORM_TRANS)
    return s


def _clean_cycle_meta_label(text: str) -> str:
    """剥离环中心标题/副标题/总标题中误抄入的括号提示词元注释，保留合法化学式括号。"""
    return clean_cycle_meta_label(text)


def _canonical_coupling_label(text: str) -> str:
    """将双循环耦合步骤的中英同义名称归一为统一语义键，用于消除两环内侧与中央桥接的重复步名。"""
    s = _normalize_cycle_text(text or "").strip().lower()
    if not s:
        return ""
    compact = re.sub(r"[\s_\-()（）]+", "", s)
    if compact in ("转金属", "金属转移", "转金属化", "金属交换", "transmetallation", "transmetalation", "tm"):
        return "transmetallation"
    if any(tok in compact for tok in ("转金属", "金属转移", "transmetal")):
        return "transmetallation"
    if compact in ("set", "电子转移", "单电子转移", "sete", "sete-", "set(e-)"):
        return "set"
    if re.fullmatch(r"set(?:\(?e-?\)?)?", compact) or "单电子转移" in compact or compact == "电子转移":
        return "set"
    return _norm_species_key(text)


def _norm_species_key(text: str) -> str:
    s = _normalize_cycle_text(text or "")
    s = _SPECIES_KEY_DASH_RE.sub("-", s)
    s = re.sub(r"\s+", "", s).strip("[]()")
    return s.lower()


def _merge_runs(runs: list[Run]) -> list[Run]:
    merged: list[Run] = []
    for txt, face in runs:
        if not txt:
            continue
        if merged and merged[-1][1] == face:
            merged[-1] = (merged[-1][0] + txt, face)
        else:
            merged.append((txt, face))
    return merged


def _split_cycle_special_token(tok: str, base_face: int) -> list[Run] | None:
    """补充解析催化循环专有符号：配合物配体下标、激发态 *、自由基点 •、电子 e-、络合离子电荷。"""
    if not tok or _NON_FORMULA_UNIT_RE.match(tok):
        return None

    # 剥离外层成对圆括号（如 "(e-)"、"(Br-)"）及紧贴的前置化学计量 +/-（如 "-Br-"、"-I-"）
    lead_wrap = ""
    trail_wrap = ""
    inner_tok = tok
    while len(inner_tok) >= 3 and inner_tok[0] == "(" and inner_tok[-1] == ")":
        depth = 0
        wraps_all = True
        for idx_p, ch_p in enumerate(inner_tok):
            if ch_p == "(":
                depth += 1
            elif ch_p == ")":
                depth -= 1
                if depth == 0 and idx_p < len(inner_tok) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            lead_wrap += "("
            trail_wrap = ")" + trail_wrap
            inner_tok = inner_tok[1:-1]
        else:
            break
    if len(inner_tok) >= 2 and inner_tok[0] in "+-" and (inner_tok[1].isupper() or inner_tok[1] in "[(\u2022"):
        lead_wrap += inner_tok[0]
        inner_tok = inner_tok[1:]

    def _rewrap(rlist: list[Run]) -> list[Run]:
        out_r: list[Run] = []
        if lead_wrap:
            out_r.append((lead_wrap, base_face))
        out_r.extend(rlist)
        if trail_wrap:
            out_r.append((trail_wrap, base_face))
        return out_r

    if _ELECTRON_TOKEN_RE.match(inner_tok):
        return _rewrap([("e", base_face), ("-", base_face | FACE_SUPERSCRIPT)])

    lead_star = False
    trail_star = False
    core = inner_tok

    # 剥离首尾激发态星号（如 *PC, *Ir(III), *[Ir(ppy)2(dtbbpy)]+, Ir(III)*, [Ru(bpy)3]2+*）
    if len(core) >= 2 and core.startswith("*") and (core[1].isupper() or core[1] in "[("):
        lead_star = True
        core = core[1:]
    if len(core) >= 2 and core.endswith("*") and (core[-2].isalnum() or core[-2] in "])+-"):
        trail_star = True
        core = core[:-1]

    # 若包含自由基点 •（支持后缀 R•, Ar•, Br•, CF3•, PC•-, PC•+ 与前缀 •CH3, •Me, •R, •CF3）
    if "\u2022" in core:
        idx_dot = core.index("\u2022")
        before = core[:idx_dot]
        after = core[idx_dot + 1 :]
        if before or after:
            runs: list[Run] = []
            if lead_star:
                runs.append(("*", base_face | FACE_SUPERSCRIPT))
            if before:
                sub_res = rich_runs_detailed(before, base_face=base_face, formulas=True, italics=False, formula_mode="formula")
                if sub_res.has_formula:
                    runs.extend(sub_res.runs)
                elif _CHEM_SUBSCRIPT_HINT_RE.search(before):
                    runs.append((before, base_face | FACE_FORMULA))
                else:
                    runs.append((before, base_face))
            runs.append(("\u2022", base_face | FACE_BOLD))
            if after:
                norm_after = after.replace("\u2212", "-")
                if re.fullmatch(r"\d*[+-]", norm_after):
                    runs.append((norm_after, base_face | FACE_SUPERSCRIPT))
                else:
                    sub_after = rich_runs_detailed(after, base_face=base_face, formulas=True, italics=False, formula_mode="formula")
                    if sub_after.has_formula:
                        runs.extend(sub_after.runs)
                    elif _CHEM_SUBSCRIPT_HINT_RE.search(after):
                        runs.append((after, base_face | FACE_FORMULA))
                    else:
                        runs.append((after, base_face))
            if trail_star:
                runs.append(("*", base_face | FACE_SUPERSCRIPT))
            return _rewrap(runs)

    # 检查尾部离子电荷（如 [Ir(ppy)2(dtbbpy)]+, [Ir(III)]+, [Ru(bpy)3]2+, PC+, Br-, I-）
    charge = ""
    body = core
    norm_core = core.replace("\u2212", "-")
    m_chg = _TRAILING_CHARGE_BODY_RE.match(norm_core)
    if m_chg:
        cand_body = m_chg.group("body")
        cand_chg = m_chg.group("c1") or m_chg.group("c2") or ""
        if cand_body and cand_chg and (
            cand_body.endswith("]")
            or cand_body.endswith(")")
            or _COMPLEX_OR_SPECIES_BODY_RE.match(cand_body)
        ):
            # 防止把 "Ar-" 或 "p-" 这类连字符前缀误当负离子
            if not (cand_chg == "-" and not (cand_body.endswith("]") or cand_body.endswith(")") or cand_body in ("PC", "e", "H", "OH", "CN", "Cl", "Br", "I", "F", "OAc", "OTf", "OMe"))):
                body = cand_body
                charge = cand_chg

    has_sub_formula = bool(_CHEM_SUBSCRIPT_HINT_RE.search(body)) and not _NON_FORMULA_UNIT_RE.match(body)
    if not (lead_star or trail_star or charge or has_sub_formula):
        return None

    runs = []
    if lead_star:
        runs.append(("*", base_face | FACE_SUPERSCRIPT))
    if body:
        runs.append((body, (base_face | FACE_FORMULA) if has_sub_formula else base_face))
    if charge:
        runs.append((charge, base_face | FACE_SUPERSCRIPT))
    if trail_star:
        runs.append(("*", base_face | FACE_SUPERSCRIPT))
    return _rewrap(runs)


def _metal_ligand_r_indices(text: str) -> set[int]:
    """识别金属配合物中的烷基配体 (R) 字符索引（如 Ar-Ni(III)(R)-Br、Pd(II)(R)、M(R)），避免误按 CIP 构型斜体化。"""
    if "(R)" not in text:
        return set()
    indices: set[int] = set()
    for m in _METAL_DIRECT_R_LIGAND_RE.finditer(text):
        indices.add(m.start("r"))
    for m_tok in _SPECIAL_CYCLE_TOKEN_RE.finditer(text):
        tok = m_tok.group(0)
        if "(R)" not in tok or not _METAL_IN_TOKEN_RE.search(tok):
            continue
        for m_r in re.finditer(r"\((R)\)", tok):
            if m_r.start() == 0:
                continue
            prev_ch = tok[m_r.start() - 1]
            if prev_ch in "[{(":
                continue
            after = tok[m_r.end() :]
            if _CHIRAL_ORGANIC_FOLLOW_RE.match(after):
                continue
            indices.add(m_tok.start() + m_r.start(1))
    return indices


def _cycle_rich_runs(text: str, *, bold: bool = False) -> list[Run]:
    """基于 richtext.py 构建催化循环富文本 runs，兼顾配合物、自由基、激发态与 hν。"""
    base_face = FACE_BOLD if bold else FACE_PLAIN
    text = _normalize_cycle_text(text)
    if not text:
        return [("", base_face)]

    res = rich_runs_detailed(
        text,
        base_face=base_face,
        formulas=True,
        italics=True,
        formula_mode="formula",
    )
    raw_runs = res.runs
    upright_r = _metal_ligand_r_indices(text)
    if upright_r and sum(len(s) for s, _ in raw_runs) == len(text):
        fixed_runs: list[Run] = []
        cursor = 0
        for seg_txt, seg_face in raw_runs:
            seg_end = cursor + len(seg_txt)
            if (seg_face & FACE_ITALIC) and any(cursor <= idx < seg_end for idx in upright_r):
                for offset, ch in enumerate(seg_txt):
                    ch_face = (seg_face & ~FACE_ITALIC) if (cursor + offset) in upright_r else seg_face
                    fixed_runs.append((ch, ch_face))
            else:
                fixed_runs.append((seg_txt, seg_face))
            cursor = seg_end
        raw_runs = _merge_runs(fixed_runs)

    expanded: list[Run] = []
    for seg_txt, seg_face in raw_runs:
        if not seg_txt:
            continue
        if seg_face != base_face or "\u03bd" in seg_txt:
            expanded.append((seg_txt, seg_face))
            continue
        pos = 0
        for m in _SPECIAL_CYCLE_TOKEN_RE.finditer(seg_txt):
            s, e = m.span()
            if s > pos:
                expanded.append((seg_txt[pos:s], base_face))
            tok = m.group(0)
            parsed = _split_cycle_special_token(tok, base_face)
            if parsed is not None:
                expanded.extend(parsed)
            else:
                expanded.append((tok, base_face))
            pos = e
        if pos < len(seg_txt):
            expanded.append((seg_txt[pos:], base_face))

    merged = _merge_runs(expanded)
    if not merged:
        return [(text, base_face)]

    # 兼容既有单 run 化学式标签（如 "苯硼酸 PhB(OH)2, 碱"）：当仅含纯文本+face=96化学式且纯文本段不含数字/电荷/特殊符号时，合并为单 face=96 run
    formula_face = base_face | FACE_FORMULA
    if (
        len(merged) > 1
        and all(f in (base_face, formula_face) for _, f in merged)
        and any(f == formula_face for _, f in merged)
        and all(
            not any(ch.isdigit() or ch in "+-*\u2022\u03bd\u2212" for ch in seg)
            for seg, f in merged
            if f == base_face
        )
    ):
        return [(text, formula_face)]

    return merged


def _cycle_text_el(
    tid: int,
    x: float,
    y: float,
    text: str,
    fs: float,
    ids,
    *,
    just: str = "Center",
    bold: bool = False,
    mech_tag: str | None = "cycle_label",
) -> str:
    """生成带精确 BoundingBox、统一富文本 <s> runs（含 Times New Roman 斜体 ν 与 Microsoft YaHei 中文）的 <t>。"""
    norm_text = _normalize_cycle_text(text)
    runs = _cycle_rich_runs(norm_text, bold=bold)
    inner = runs_to_cdxml(
        runs,
        FONT_ID,
        fs,
        greek_font_id=GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
    )
    bbox = _text_rect(x, y, norm_text, fs, just)
    tag_xml = ""
    if mech_tag:
        tag_xml = (
            f'<objecttag id="{next(ids)}" TagType="Unknown" '
            f'Name="{MECH_TAG_NAME}" Value="{mech_tag}"/>'
        )
    return (
        f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" '
        f'BoundingBox="{_fmt(bbox.left)} {_fmt(bbox.top)} {_fmt(bbox.right)} {_fmt(bbox.bottom)}" '
        f'Justification="{just}" WordWrapWidth="{_wrap_width(norm_text, fs)}" '
        f'InterpretChemically="no">{inner}{tag_xml}</t>'
    )


def _formula_text_el(
    tid: int,
    x: float,
    y: float,
    text: str,
    fs: float,
    *,
    just: str = "Center",
    bold: bool = False,
    ids=None,
    mech_tag: str | None = "cycle_label",
) -> str:
    """兼容旧签名的富文本发射接口。"""
    if ids is None:
        ids = itertools.count(tid + 100000)
        mech_tag = None
    return _cycle_text_el(tid, x, y, text, fs, ids, just=just, bold=bold, mech_tag=mech_tag)


# ------------------------------------------------------------ 文本折行与几何辅助

def _wrap_cycle_text(text: str, fs: float, max_w: float) -> list[str]:
    """将较长的步骤机理或中心标签按中英分界、单词边界与斜杠边界智能折行。"""
    s = (text or "").strip()
    if not s:
        return []
    if text_width(s, fs) <= max_w:
        return [s]

    parts = re.split(r"(?<=[\u4e00-\u9fff])\s+(?=[A-Za-z])|(?<=[A-Za-z])\s+(?=[\u4e00-\u9fff])", s)
    lines: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if text_width(part, fs) <= max_w:
            lines.append(part)
            continue
        words = part.split()
        if len(words) <= 1:
            # 对含 '/' 的长氧化态序列（如 Ni(0)/Ni(I)/Ni(II)/Ni(III)）在靠近中点的 '/' 处折为两行
            if "/" in part and part.count("/") >= 2:
                slash_idxs = [i for i, ch in enumerate(part) if ch == "/" and 2 <= i <= len(part) - 3]
                if slash_idxs:
                    best_i = min(
                        slash_idxs,
                        key=lambda idx: max(text_width(part[: idx + 1], fs), text_width(part[idx + 1 :], fs)),
                    )
                    if max(text_width(part[: best_i + 1], fs), text_width(part[best_i + 1 :], fs)) < 0.80 * text_width(part, fs):
                        lines.append(part[: best_i + 1])
                        lines.append(part[best_i + 1 :])
                        continue
            lines.append(part)
            continue
        cur = words[0]
        for w in words[1:]:
            cand = f"{cur} {w}"
            if text_width(cand, fs) <= max_w:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    return lines


def _wrap_complex_node_text(text: str, fs: float, max_w: float) -> list[str]:
    """双循环紧凑模式下，对超长配合物占位符节点按化学配体边界智能折为两行（绝不拆断短节点或金属-(R) 配体）。"""
    s = (text or "").strip()
    if not s:
        return []
    has_ligand_sub = bool(re.search(r"L\d+$", s))
    if len(s) < 17 and not (len(s) >= 15 and has_ligand_sub):
        return [s]
    orig_w = text_width(s, fs)
    eff_max_w = min(max_w, 64.0) if has_ligand_sub else max_w
    if orig_w <= eff_max_w:
        return [s]

    candidates: list[int] = []
    for idx in range(4, len(s) - 3):
        ch = s[idx]
        prev = s[idx - 1]
        # 优先在配体括号边界 ')(' 或数字后 '(' 处断行，避免把 '(R)' 与前面金属分离
        if ch == "(" and prev in ")0123456789":
            if s[idx : idx + 3] == "(R)":
                continue
            candidates.append(idx)
        elif prev == "-" and ch.isupper():
            candidates.append(idx)

    if not candidates:
        return [s]

    best_idx = min(
        candidates,
        key=lambda idx: max(text_width(s[:idx], fs), text_width(s[idx:], fs)),
    )
    l1, l2 = s[:best_idx], s[best_idx:]
    if max(text_width(l1, fs), text_width(l2, fs)) < 0.80 * orig_w:
        return [l1, l2]
    return [s]


def _node_display_and_outer(node: CycleNodeSpec) -> tuple[str, str, str]:
    """返回 (占位符主显示文本, 环外主标签, 环外副标签)。"""
    u = node.unit
    if u.is_placeholder:
        if u.query and u.name and u.name != u.query and not node.outer_label:
            main_disp = _normalize_cycle_text(u.query)
            outer_badge = _normalize_cycle_text(u.name)
        else:
            main_disp = _normalize_cycle_text(u.name or u.query or "Species")
            outer_badge = _normalize_cycle_text(node.outer_label)
        sub = _normalize_cycle_text(node.outer_sublabel)
        if outer_badge == main_disp:
            outer_badge = ""
        return main_disp, outer_badge, sub
    outer_badge = _normalize_cycle_text(node.outer_label or u.name)
    sub = _normalize_cycle_text(node.outer_sublabel or u.mol.sub)
    return "", outer_badge, sub


def _node_core_size(
    node: CycleNodeSpec,
    fs: float,
    *,
    compact: bool = False,
    main_lines: list[str] | None = None,
) -> tuple[float, float]:
    """估算环上节点核心结构或占位符文本的包围盒尺寸 (w, h)。"""
    main_disp, _, _ = _node_display_and_outer(node)
    u = node.unit
    if u.is_placeholder:
        lines = main_lines if main_lines else [main_disp]
        pad_w = 6.0 if compact else 16.0
        pad_h = 6.0 if compact else 14.0
        min_w = 30.0 if compact else 42.0
        max_lw = max((text_width(ln, fs) for ln in lines), default=0.0)
        if len(lines) > 1:
            h = len(lines) * _line_height(fs) + (4.0 if compact else 8.0)
        else:
            h = fs + pad_h
        return max(min_w, max_lw + pad_w), h
    bx0, by0, bx1, by1 = u.mol.bbox()
    return max(16.0, bx1 - bx0), max(16.0, by1 - by0)


def _point_in_rect(x: float, y: float, r: Rect) -> bool:
    return r.left <= x <= r.right and r.top <= y <= r.bottom


def _ray_box_half_dist(w: float, h: float, dx: float, dy: float) -> float:
    """从中心沿单位方向 (dx, dy) 穿出宽 w 高 h 矩形的距离。"""
    tx = (0.5 * w) / abs(dx) if abs(dx) > 1e-6 else float("inf")
    ty = (0.5 * h) / abs(dy) if abs(dy) > 1e-6 else float("inf")
    return min(tx, ty)


def _ray_rect_exit_dist(r: Rect, dx: float, dy: float) -> float:
    return _ray_box_half_dist(r.width, r.height, dx, dy)


def _compute_trim_angle(
    cx: float,
    cy: float,
    radius: float,
    theta: float,
    dir_sign: float,
    padded_box: Rect,
    max_delta: float,
) -> float:
    """计算单个节点沿 dir_sign (+1/-1) 方向的最小安全裁剪角（弧度）。"""
    step = 0.005
    prev_d = 0.0
    d = 0.0
    found_exit = False
    while d <= max_delta:
        ang = theta + dir_sign * d
        px = cx + radius * math.cos(ang)
        py = cy + radius * math.sin(ang)
        if not _point_in_rect(px, py, padded_box):
            found_exit = True
            break
        prev_d = d
        d += step

    if not found_exit:
        return min(max_delta, 0.45 * max_delta)

    lo, hi = prev_d, d
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        ang = theta + dir_sign * mid
        px = cx + radius * math.cos(ang)
        py = cy + radius * math.sin(ang)
        if _point_in_rect(px, py, padded_box):
            lo = mid
        else:
            hi = mid
    return min(max_delta * 0.9, hi + 0.015)


def _arc_bbox(cx: float, cy: float, radius: float, start_rad: float, sweep_rad: float, pad: float) -> Rect:
    """采样圆弧并外扩 pad，得到精确 CDXML BoundingBox。"""
    n_samples = 18
    xs: list[float] = []
    ys: list[float] = []
    for k in range(n_samples + 1):
        ang = start_rad + sweep_rad * (k / n_samples)
        xs.append(cx + radius * math.cos(ang))
        ys.append(cy + radius * math.sin(ang))
    return Rect(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def _arrow_head_attr(arrow_type: str) -> tuple[str, float]:
    if arrow_type == "resonance":
        return (
            'ArrowheadType="Solid" ArrowheadHead="Full" ArrowheadTail="Full" HeadSize="1000" ArrowheadWidth="250"',
            4.0,
        )
    if arrow_type == "dashed":
        return (
            'LineType="Dashed" ArrowheadType="Solid" ArrowheadHead="Full" HeadSize="1000" ArrowheadWidth="250"',
            4.0,
        )
    if arrow_type == "retrosynthesis":
        return (
            'ArrowheadType="Hollow" ArrowheadHead="Full" ArrowShaftSpacing="300" HeadSize="1200" ArrowheadWidth="350"',
            5.0,
        )
    return (
        'ArrowheadType="Solid" ArrowheadHead="Full" HeadSize="1000" ArrowheadWidth="250"',
        4.0,
    )


def _curved_arrow_el(
    cx: float,
    cy: float,
    radius: float,
    start_rad: float,
    sweep_rad: float,
    arrow_type: str,
    ids,
) -> list[str]:
    """生成带 AngularSize（单位：度，正=CCW 负=CW）/ Center3D / MajorAxisEnd3D / MinorAxisEnd3D 的弧形 <arrow>。"""
    if arrow_type == "equilibrium":
        return (
            _single_curved_arrow(
                cx, cy, radius + 2.2, start_rad, sweep_rad,
                head_attr='ArrowheadType="Solid" ArrowheadHead="HalfLeft" HeadSize="1000" ArrowheadWidth="250"',
                pad=5.0, ids=ids,
            )
            + _single_curved_arrow(
                cx, cy, radius - 2.2, start_rad + sweep_rad, -sweep_rad,
                head_attr='ArrowheadType="Solid" ArrowheadHead="HalfLeft" HeadSize="1000" ArrowheadWidth="250"',
                pad=5.0, ids=ids,
            )
        )
    head_attr, pad = _arrow_head_attr(arrow_type)
    return _single_curved_arrow(cx, cy, radius, start_rad, sweep_rad, head_attr=head_attr, pad=pad, ids=ids)


def _single_curved_arrow(
    cx: float,
    cy: float,
    radius: float,
    start_rad: float,
    sweep_rad: float,
    *,
    head_attr: str,
    pad: float,
    ids,
) -> list[str]:
    tx = cx + radius * math.cos(start_rad)
    ty = cy + radius * math.sin(start_rad)
    hx = cx + radius * math.cos(start_rad + sweep_rad)
    hy = cy + radius * math.sin(start_rad + sweep_rad)
    mx, my = cx + radius, cy
    nx, ny = cx, cy + radius
    angular_deg = -math.degrees(sweep_rad)
    bb = _arc_bbox(cx, cy, radius, start_rad, sweep_rad, pad)
    return [
        (
            f'<arrow id="{next(ids)}" '
            f'BoundingBox="{_fmt(bb.left)} {_fmt(bb.top)} {_fmt(bb.right)} {_fmt(bb.bottom)}" '
            f'FillType="None" {head_attr} '
            f'AngularSize="{angular_deg:.1f}" '
            f'Head3D="{_fmt(hx)} {_fmt(hy)} 0.0" Tail3D="{_fmt(tx)} {_fmt(ty)} 0.0" '
            f'Center3D="{_fmt(cx)} {_fmt(cy)} 0.0" '
            f'MajorAxisEnd3D="{_fmt(mx)} {_fmt(my)} 0.0" '
            f'MinorAxisEnd3D="{_fmt(nx)} {_fmt(ny)} 0.0"/>'
        )
    ]


def _straight_arrow_el(
    tx: float,
    ty: float,
    hx: float,
    hy: float,
    arrow_type: str,
    ids,
) -> list[str]:
    """生成任意角度直箭头（支持 single / equilibrium 平行双半箭头 / resonance / dashed / retrosynthesis）。"""
    dx, dy = hx - tx, hy - ty
    dist = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / dist, dx / dist

    if arrow_type == "equilibrium":
        off = 2.2
        parts: list[str] = []
        for sign, (sx, sy, ex, ey) in (
            (1.0, (tx + nx * off, ty + ny * off, hx + nx * off, hy + ny * off)),
            (-1.0, (hx - nx * off, hy - ny * off, tx - nx * off, ty - ny * off)),
        ):
            bb = Rect(min(sx, ex) - 4.0, min(sy, ey) - 4.0, max(sx, ex) + 4.0, max(sy, ey) + 4.0)
            parts.append(
                f'<arrow id="{next(ids)}" '
                f'BoundingBox="{_fmt(bb.left)} {_fmt(bb.top)} {_fmt(bb.right)} {_fmt(bb.bottom)}" '
                f'FillType="None" ArrowheadType="Solid" ArrowheadHead="HalfLeft" '
                f'HeadSize="1000" ArrowheadWidth="250" '
                f'Head3D="{_fmt(ex)} {_fmt(ey)} 0.0" Tail3D="{_fmt(sx)} {_fmt(sy)} 0.0"/>'
            )
        return parts

    head_attr, pad = _arrow_head_attr(arrow_type)
    bb = Rect(min(tx, hx) - pad, min(ty, hy) - pad, max(tx, hx) + pad, max(ty, hy) + pad)
    return [
        (
            f'<arrow id="{next(ids)}" '
            f'BoundingBox="{_fmt(bb.left)} {_fmt(bb.top)} {_fmt(bb.right)} {_fmt(bb.bottom)}" '
            f'FillType="None" {head_attr} '
            f'Head3D="{_fmt(hx)} {_fmt(hy)} 0.0" Tail3D="{_fmt(tx)} {_fmt(ty)} 0.0"/>'
        )
    ]


def _bowed_bridge_arrow_el(
    tx: float,
    ty: float,
    hx: float,
    hy: float,
    bow_offset: float,
    arrow_type: str,
    ids,
) -> tuple[list[str], tuple[float, float], Rect]:
    """生成微弯或直桥接箭头，返回 (xml_parts, 弧中点坐标, 包围盒)。"""
    dx, dy = hx - tx, hy - ty
    chord = math.hypot(dx, dy)
    if abs(bow_offset) < 2.0 or chord < 10.0:
        mx, my = 0.5 * (tx + hx), 0.5 * (ty + hy)
        bb = Rect(min(tx, hx) - 4.0, min(ty, hy) - 4.0, max(tx, hx) + 4.0, max(ty, hy) + 4.0)
        return _straight_arrow_el(tx, ty, hx, hy, arrow_type, ids), (mx, my), bb

    # 垂直于弦的单位向量（指向 y 轴向下为正）
    ux, uy = dx / chord, dy / chord
    px, py = -uy, ux
    if py < 0:
        px, py = -px, -py
    # 弦中点偏移 bow_offset（负=上弯，正=下弯）
    h = abs(bow_offset)
    sign_y = 1.0 if bow_offset > 0 else -1.0
    mid_x = 0.5 * (tx + hx) + sign_y * px * h
    mid_y = 0.5 * (ty + hy) + sign_y * py * h

    # 圆心在弦中垂线上，半径 R = (c^2 / (8h)) + h/2
    r = (chord * chord) / (8.0 * h) + 0.5 * h
    dist_c = r - h
    cx = 0.5 * (tx + hx) - sign_y * px * dist_c
    cy = 0.5 * (ty + hy) - sign_y * py * dist_c

    a_start = math.atan2(ty - cy, tx - cx)
    a_end = math.atan2(hy - cy, hx - cx)
    sweep = a_end - a_start
    while sweep > math.pi:
        sweep -= 2.0 * math.pi
    while sweep < -math.pi:
        sweep += 2.0 * math.pi

    xmls = _curved_arrow_el(cx, cy, r, a_start, sweep, arrow_type, ids)
    bb = _arc_bbox(cx, cy, r, a_start, sweep, 4.5)
    return xmls, (mid_x, mid_y), bb


def _bowed_bridge_sample_points(
    tx: float,
    ty: float,
    hx: float,
    hy: float,
    bow_offset: float,
    steps: int = 24,
) -> list[tuple[float, float]]:
    """采样微弯或直桥接箭头曲线上的点列，用于精确碰撞检测与文本框定位。"""
    dx, dy = hx - tx, hy - ty
    chord = math.hypot(dx, dy)
    if abs(bow_offset) < 2.0 or chord < 10.0:
        return _seg_sample_points(tx, ty, hx, hy, steps=steps)

    ux, uy = dx / chord, dy / chord
    px, py = -uy, ux
    if py < 0:
        px, py = -px, -py
    h = abs(bow_offset)
    sign_y = 1.0 if bow_offset > 0 else -1.0
    r = (chord * chord) / (8.0 * h) + 0.5 * h
    dist_c = r - h
    cx = 0.5 * (tx + hx) - sign_y * px * dist_c
    cy = 0.5 * (ty + hy) - sign_y * py * dist_c

    a_start = math.atan2(ty - cy, tx - cx)
    a_end = math.atan2(hy - cy, hx - cx)
    sweep = a_end - a_start
    while sweep > math.pi:
        sweep -= 2.0 * math.pi
    while sweep < -math.pi:
        sweep += 2.0 * math.pi
    return _arc_sample_points(cx, cy, r, a_start, sweep, steps=steps)


def _line_height(fs: float) -> float:
    """多行文本基线步距：相对 _text_rect 高度 (fs + 2.5) 保证 >= 2.3 pt 静态正间隙（温和缩放后仍 >= 1.0 pt）。"""
    return fs + 4.8


def _text_rect(x: float, y: float, text: str, fs: float, just: str) -> Rect:
    w = max(8.0, text_width(text, fs))
    h = fs + 2.5
    if just == "Left":
        return Rect(x, y - h + 2.0, x + w, y + 2.0)
    if just == "Right":
        return Rect(x - w, y - h + 2.0, x, y + 2.0)
    return Rect(x - w / 2.0, y - h + 2.0, x + w / 2.0, y + 2.0)


def _multiline_rect(x: float, cy: float, lines: list[str], fs: float, just: str) -> Rect:
    w = max((text_width(ln, fs) for ln in lines), default=8.0)
    h = len(lines) * _line_height(fs)
    if just == "Left":
        return Rect(x, cy - h / 2.0, x + w, cy + h / 2.0)
    if just == "Right":
        return Rect(x - w, cy - h / 2.0, x, cy + h / 2.0)
    return Rect(x - w / 2.0, cy - h / 2.0, x + w / 2.0, cy + h / 2.0)


def _node_outer_label_layout(
    core_box: Rect,
    theta: float,
    lbl: str,
    sub: str,
    fs: float,
    cfs: float,
    gap: float = 10.0,
    *,
    prefer_vertical: bool = False,
) -> list[tuple[float, float, str, str, float, bool, Rect]]:
    """统一计算节点径向外偏移主标签与副标签的位置、对齐方式与精确包围盒。"""
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    items: list[tuple[float, float, str, str, float, bool, Rect]] = []

    if abs(cos_t) < 0.35 or prefer_vertical:
        if prefer_vertical and cos_t <= -0.35:
            just = "Left"
            x = core_box.left
        elif prefer_vertical and cos_t >= 0.35:
            just = "Right"
            x = core_box.right
        else:
            just = "Center"
            x = core_box.cx
        v_gap = min(gap, 6.0) if prefer_vertical else gap
        if sin_t < 0:
            if lbl and sub:
                sub_y = core_box.top - v_gap
                lbl_y = sub_y - _line_height(cfs)
                items.append((x, lbl_y, just, lbl, fs, True, _text_rect(x, lbl_y, lbl, fs, just)))
                items.append((x, sub_y, just, sub, cfs, False, _text_rect(x, sub_y, sub, cfs, just)))
            elif lbl:
                y = core_box.top - v_gap
                items.append((x, y, just, lbl, fs, True, _text_rect(x, y, lbl, fs, just)))
            elif sub:
                y = core_box.top - v_gap
                items.append((x, y, just, sub, cfs, False, _text_rect(x, y, sub, cfs, just)))
        else:
            if lbl and sub:
                lbl_y = core_box.bottom + v_gap + fs
                sub_y = lbl_y + _line_height(cfs)
                items.append((x, lbl_y, just, lbl, fs, True, _text_rect(x, lbl_y, lbl, fs, just)))
                items.append((x, sub_y, just, sub, cfs, False, _text_rect(x, sub_y, sub, cfs, just)))
            elif lbl:
                y = core_box.bottom + v_gap + fs
                items.append((x, y, just, lbl, fs, True, _text_rect(x, y, lbl, fs, just)))
            elif sub:
                y = core_box.bottom + v_gap + cfs
                items.append((x, y, just, sub, cfs, False, _text_rect(x, y, sub, cfs, just)))
    else:
        just = "Left" if cos_t >= 0.35 else "Right"
        x = (core_box.right + gap) if cos_t >= 0.35 else (core_box.left - gap)
        if lbl and sub:
            lbl_y = core_box.cy - 2.0
            sub_y = core_box.cy + cfs + 2.0
            items.append((x, lbl_y, just, lbl, fs, True, _text_rect(x, lbl_y, lbl, fs, just)))
            items.append((x, sub_y, just, sub, cfs, False, _text_rect(x, sub_y, sub, cfs, just)))
        elif lbl:
            y = core_box.cy + fs * 0.35
            items.append((x, y, just, lbl, fs, True, _text_rect(x, y, lbl, fs, just)))
        elif sub:
            y = core_box.cy + cfs * 0.35
            items.append((x, y, just, sub, cfs, False, _text_rect(x, y, sub, cfs, just)))

    return items


def _arc_sample_points(
    cx: float, cy: float, radius: float, start_rad: float, sweep_rad: float, steps: int = 16
) -> list[tuple[float, float]]:
    return [
        (
            cx + radius * math.cos(start_rad + sweep_rad * (k / steps)),
            cy + radius * math.sin(start_rad + sweep_rad * (k / steps)),
        )
        for k in range(steps + 1)
    ]


def _seg_sample_points(
    x0: float, y0: float, x1: float, y1: float, steps: int = 12
) -> list[tuple[float, float]]:
    return [
        (x0 + (x1 - x0) * (k / steps), y0 + (y1 - y0) * (k / steps))
        for k in range(steps + 1)
    ]


def _dist_point_to_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _segments_intersect(
    p0: tuple[float, float],
    p1: tuple[float, float],
    q0: tuple[float, float],
    q1: tuple[float, float],
) -> bool:
    def _orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _on_seg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        return (
            min(a[0], b[0]) - 1e-9 <= c[0] <= max(a[0], b[0]) + 1e-9
            and min(a[1], b[1]) - 1e-9 <= c[1] <= max(a[1], b[1]) + 1e-9
        )

    o1 = _orient(p0, p1, q0)
    o2 = _orient(p0, p1, q1)
    o3 = _orient(q0, q1, p0)
    o4 = _orient(q0, q1, p1)

    if ((o1 > 1e-9 and o2 < -1e-9) or (o1 < -1e-9 and o2 > 1e-9)) and (
        (o3 > 1e-9 and o4 < -1e-9) or (o3 < -1e-9 and o4 > 1e-9)
    ):
        return True
    if abs(o1) <= 1e-9 and _on_seg(p0, p1, q0):
        return True
    if abs(o2) <= 1e-9 and _on_seg(p0, p1, q1):
        return True
    if abs(o3) <= 1e-9 and _on_seg(q0, q1, p0):
        return True
    if abs(o4) <= 1e-9 and _on_seg(q0, q1, p1):
        return True
    return False


def _segment_to_segment_dist(
    p0: tuple[float, float],
    p1: tuple[float, float],
    q0: tuple[float, float],
    q1: tuple[float, float],
) -> float:
    if _segments_intersect(p0, p1, q0, q1):
        return 0.0
    return min(
        _dist_point_to_segment(p0[0], p0[1], q0[0], q0[1], q1[0], q1[1]),
        _dist_point_to_segment(p1[0], p1[1], q0[0], q0[1], q1[0], q1[1]),
        _dist_point_to_segment(q0[0], q0[1], p0[0], p0[1], p1[0], p1[1]),
        _dist_point_to_segment(q1[0], q1[1], p0[0], p0[1], p1[0], p1[1]),
    )


def _segment_clears_polylines(
    p0: tuple[float, float],
    p1: tuple[float, float],
    polylines: list[list[tuple[float, float]]],
    min_dist: float = 9.0,
) -> bool:
    """精确判定 2D 线段 (p0, p1) 是否与全部折线零相交且保持 >= min_dist 净空。"""
    for poly in polylines:
        if not poly:
            continue
        if len(poly) == 1:
            if _dist_point_to_segment(poly[0][0], poly[0][1], p0[0], p0[1], p1[0], p1[1]) < min_dist:
                return False
            continue
        for k in range(len(poly) - 1):
            if _segment_to_segment_dist(p0, p1, poly[k], poly[k + 1]) < min_dist:
                return False
    return True


def _polylines_clear_each_other(
    polys_a: list[list[tuple[float, float]]],
    polys_b: list[list[tuple[float, float]]],
    min_dist: float = 10.0,
) -> bool:
    for pa in polys_a:
        if len(pa) < 2:
            continue
        for k in range(len(pa) - 1):
            if not _segment_clears_polylines(pa[k], pa[k + 1], polys_b, min_dist=min_dist):
                return False
    return True


def _segment_intersects_rect(
    p0: tuple[float, float],
    p1: tuple[float, float],
    r: Rect,
    pad: float = 0.0,
) -> bool:
    """精确判定 2D 线段 (p0, p1) 是否与外扩 pad 后的矩形 r 相交或落入其中。"""
    x0, y0, x1, y1 = r.left - pad, r.top - pad, r.right + pad, r.bottom + pad
    if (x0 <= p0[0] <= x1 and y0 <= p0[1] <= y1) or (x0 <= p1[0] <= x1 and y0 <= p1[1] <= y1):
        return True
    if max(p0[0], p1[0]) < x0 or min(p0[0], p1[0]) > x1 or max(p0[1], p1[1]) < y0 or min(p0[1], p1[1]) > y1:
        return False
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for idx in range(4):
        if _segments_intersect(p0, p1, corners[idx], corners[(idx + 1) % 4]):
            return True
    return False


def _rect_clears_polylines(
    box: Rect,
    polylines: list[list[tuple[float, float]]],
    pad: float = 6.0,
) -> bool:
    for poly in polylines:
        if not poly:
            continue
        if len(poly) == 1:
            px, py = poly[0]
            if (box.left - pad) <= px <= (box.right + pad) and (box.top - pad) <= py <= (box.bottom + pad):
                return False
            continue
        for k in range(len(poly) - 1):
            if _segment_intersects_rect(poly[k], poly[k + 1], box, pad=pad):
                return False
    return True


def _rect_clears_points(box: Rect, pts: list[tuple[float, float]], pad: float = 6.0) -> bool:
    for px, py in pts:
        if (box.left - pad) <= px <= (box.right + pad) and (box.top - pad) <= py <= (box.bottom + pad):
            return False
    return True


def _rects_overlap(a: Rect, b: Rect, pad: float = 0.0) -> bool:
    return not (
        a.right + pad <= b.left
        or b.right + pad <= a.left
        or a.bottom + pad <= b.top
        or b.bottom + pad <= a.top
    )


def _point_to_rect_dist(px: float, py: float, r: Rect) -> float:
    """计算二维点 (px, py) 到矩形 r 边缘的最短欧氏距离（点在矩形内返回 0.0）。"""
    dx = max(r.left - px, 0.0, px - r.right)
    dy = max(r.top - py, 0.0, py - r.bottom)
    return math.hypot(dx, dy)


def _rect_outside_circle(r: Rect, min_radius: float) -> bool:
    for px in (r.left, r.right):
        for py in (r.top, r.bottom):
            if math.hypot(px, py) < min_radius:
                return False
    return True


def _units_row_size(units: list[Unit], fs: float, cfs: float) -> tuple[float, float, list[tuple[float, float]]]:
    """估算水平排列的一组物种 Unit（含下方名称与 '+' 间隔）总尺寸 (w, h, [(uw, uh), ...])。"""
    total_w = 0.0
    max_h = 0.0
    sizes: list[tuple[float, float]] = []
    for idx, u in enumerate(units):
        if u.is_placeholder:
            disp = _format_chem_label(u.name or u.query or "Species")
            uw = max(28.0, text_width(disp, fs) + 8.0)
            uh = fs + 8.0
        else:
            bx0, by0, bx1, by1 = u.mol.bbox()
            uw = max(14.0, bx1 - bx0)
            uh = max(14.0, by1 - by0)
            if u.name:
                uw = max(uw, text_width(_format_chem_label(u.name), cfs))
                uh += cfs + 8.0
        sizes.append((uw, uh))
        total_w += uw + (14.0 if idx < len(units) - 1 else 0.0)
        max_h = max(max_h, uh)
    return max(26.0, total_w), max(18.0, max_h), sizes


def _emit_units_row(
    units: list[Unit],
    cx: float,
    cy: float,
    fs: float,
    cfs: float,
    ids,
    native_labels: bool,
    parts: list[str],
    drawn_units: list[Unit],
) -> None:
    """将一组物种 Unit 水平居中渲染在 (cx, cy)，同步记录非占位符 drawn_units。"""
    total_bw = 0.0
    sizes: list[tuple[float, float]] = []
    for u in units:
        if u.is_placeholder:
            disp = _format_chem_label(u.name or u.query or "Species")
            uw = max(28.0, text_width(disp, fs) + 8.0)
            uh = fs + 8.0
        else:
            bx0, by0, bx1, by1 = u.mol.bbox()
            uw = max(14.0, bx1 - bx0)
            uh = max(14.0, by1 - by0)
        sizes.append((uw, uh))
        total_bw += uw
    total_bw += 14.0 * max(0, len(units) - 1)
    cur_x = cx - total_bw / 2.0
    for idx, (u, (uw, uh)) in enumerate(zip(units, sizes)):
        ucx = cur_x + uw / 2.0
        if u.is_placeholder:
            disp = _format_chem_label(u.name or u.query or "Species")
            parts.append(_cycle_text_el(next(ids), ucx, cy + fs * 0.35, disp, fs, ids, bold=False))
        else:
            struct_cy = cy - (cfs + 4.0) / 2.0 if u.name else cy
            bx0, by0, bx1, by1 = u.mol.bbox()
            parts.append(
                _fragment(
                    u.mol,
                    ucx - (bx0 + bx1) / 2.0,
                    struct_cy - (by0 + by1) / 2.0,
                    ids,
                    fs,
                    native_labels,
                )
            )
            drawn_units.append(u)
            if u.name:
                parts.append(
                    _cycle_text_el(
                        next(ids),
                        ucx,
                        struct_cy + uh / 2.0 + cfs + 4.0,
                        _format_chem_label(u.name),
                        cfs,
                        ids,
                        bold=True,
                    )
                )
        cur_x += uw
        if idx < len(units) - 1:
            parts.append(_cycle_text_el(next(ids), cur_x + 7.0, cy + 3.0, "+", fs, ids, bold=True))
            cur_x += 14.0


def _branch_species_size(br: CycleBranchSpec, fs: float, cfs: float) -> tuple[float, float]:
    """估算单个支路（可能含多个物种+下方名称或纯文本）的总包围盒尺寸 (w, h)。"""
    if br.units:
        w, h, _ = _units_row_size(br.units, fs, cfs)
        return w, h
    txt = _format_chem_label(br.text)
    return max(26.0, text_width(txt, cfs) + 8.0), cfs + 8.0


def _off_cycle_block_size(
    oc: OffCycleBranchSpec,
    fs: float,
    cfs: float,
    *,
    max_wrap_w: float = 112.0,
) -> tuple[float, float, float, list[str], list[str]]:
    """估算环外静息态/失活分支末端物种与标注总尺寸，返回 (w, h, species_h, label_lines, sublabel_lines)。"""
    lbl_lines = _wrap_cycle_text(_format_chem_label(oc.label), cfs if oc.units else fs, max_wrap_w) if oc.label else []
    sub_lines = _wrap_cycle_text(_format_chem_label(oc.sublabel), cfs, max_wrap_w) if oc.sublabel else []
    if oc.units:
        sp_w, sp_h, _ = _units_row_size(oc.units, fs, cfs)
        lbl_w = max((text_width(ln, cfs) for ln in lbl_lines), default=0.0)
        sub_w = max((text_width(ln, cfs) for ln in sub_lines), default=0.0)
        lbl_h = len(lbl_lines) * _line_height(cfs) + (4.0 if lbl_lines else 0.0)
        sub_h = len(sub_lines) * _line_height(cfs) + (2.0 if sub_lines else 0.0)
        return max(32.0, sp_w, lbl_w, sub_w), sp_h + lbl_h + sub_h, sp_h, lbl_lines, sub_lines

    lbl_w = max((text_width(ln, fs) for ln in lbl_lines), default=28.0)
    sub_w = max((text_width(ln, cfs) for ln in sub_lines), default=0.0)
    lbl_h = len(lbl_lines) * _line_height(fs)
    sub_h = len(sub_lines) * _line_height(cfs) + (3.0 if (lbl_lines and sub_lines) else 0.0)
    return max(36.0, lbl_w + 10.0, sub_w + 8.0), max(fs + 10.0, lbl_h + sub_h + 6.0), 0.0, lbl_lines, sub_lines


def _compute_edge_label_layout(
    ux: float,
    uy: float,
    radius: float,
    has_branches: bool,
    elines: list[str],
    cfs: float,
    *,
    compact: bool = False,
    two_node_outer_mouth: bool = False,
) -> tuple[float, float, str, Rect]:
    """计算边机理/条件标签的位置、对齐方式及包围盒。"""
    lh = len(elines) * _line_height(cfs)
    if two_node_outer_mouth and has_branches and abs(uy) < 0.35:
        # 2 节点子环的水平支路边（如 Cu 环右侧去质子化）：将步名放在 U 形支路弧开口内侧，避免撞击环心标题导致 2 节点环膨胀
        lr_dist = radius + 10.0
        lx, ly = lr_dist * ux, lr_dist * uy
        just = "Left" if ux > 0 else "Right"
        return lx, ly, just, _multiline_rect(lx, ly, elines, cfs, just)
    if has_branches:
        lr_dist = max(18.0 if compact else 24.0, radius - (10.0 if compact else 16.0))
        if ux > 0.35:
            just = "Right"
            lx, ly = lr_dist * ux, lr_dist * uy
        elif ux < -0.35:
            just = "Left"
            lx, ly = lr_dist * ux, lr_dist * uy
        else:
            just = "Center"
            lx = lr_dist * ux
            ly = lr_dist * uy - math.copysign(0.5 * lh + (5.0 if compact else 8.0), uy if abs(uy) > 0.1 else 1.0)
    else:
        lr_dist = radius + (7.5 if compact else 18.0)
        lx, ly = lr_dist * ux, lr_dist * uy
        if abs(ux) < 0.35:
            just = "Center"
        elif ux > 0:
            just = "Left"
        else:
            just = "Right"
    return lx, ly, just, _multiline_rect(lx, ly, elines, cfs, just)


@dataclass
class _SolvedLoop:
    """局部坐标系 (中心 0, 0) 下已完成防碰撞求解的单个催化循环。"""

    spec: CycleSubLoopSpec
    direction: str
    edges: list[CycleEdgeSpec]
    radius: float
    angles: list[float]
    core_boxes: list[Rect]
    arc_spans: list[tuple[float, float]]
    node_displays: list[tuple[str, str, str]]
    node_main_lines: list[list[str]]
    node_outer_rects: list[Rect]
    node_outer_by_node: list[list[Rect]]
    node_outer_items: list[list[tuple[float, float, str, str, float, bool, Rect]]]
    center_lines: list[str]
    center_sub_lines: list[str]
    center_rect: Rect | None
    edge_lines_list: list[list[str]]
    branch_meta: list[dict]
    r_b: float
    off_cycle_meta: list[dict]
    off_cycle_boxes: list[Rect]
    all_rects: list[Rect]
    local_bounds: Rect
    warnings: list[str]
    main_arc_pts_list: list[list[tuple[float, float]]] = field(default_factory=list)


def _choose_dual_loop_start_angle(
    loop: CycleSubLoopSpec,
    loop_idx: int,
    bridges: list[CycleBridgeSpec],
) -> float:
    """双循环先定耦合面再定相位：保证被 bridges 引用的耦合弧段/节点天然面向中央通道。"""
    if loop.start_angle_deg is not None:
        return math.radians(loop.start_angle_deg)
    default_theta0 = -math.pi / 2.0
    n = len(loop.nodes)
    if n < 2 or not bridges:
        return default_theta0

    direction = normalize_cycle_direction(loop.direction)
    s_dir = 1.0 if direction == "cw" else -1.0
    step_angle = 2.0 * math.pi / n
    facing_x = 1.0 if loop_idx == 0 else -1.0

    anchors: list[tuple[bool, float]] = []
    for br in bridges:
        if br.from_cycle == loop_idx:
            if br.from_edge is not None:
                anchors.append((True, float(br.from_edge) + 0.5))
            elif br.from_node is not None:
                anchors.append((False, float(br.from_node)))
        if br.to_cycle == loop_idx:
            if br.to_edge is not None:
                anchors.append((True, float(br.to_edge) + 0.5))
            elif br.to_node is not None:
                anchors.append((False, float(br.to_node)))
    if not anchors:
        return default_theta0

    def _score(t0: float) -> float:
        return sum(math.cos(t0 + s_dir * step_angle * off) * facing_x for _, off in anchors) / len(anchors)

    default_score = _score(default_theta0)
    has_edge_anchor = any(is_e for is_e, _ in anchors)
    if (has_edge_anchor and default_score >= 0.35) or (not has_edge_anchor and default_score >= -0.15):
        return default_theta0

    best_t0 = default_theta0
    best_obj = default_score
    oc_nodes = {oc.node_index for oc in loop.off_cycle}
    for deg in (0, -30, 30, -60, 60, -90, 90, -120, 120, -150, 150, 180):
        cand_t0 = default_theta0 + math.radians(deg)
        # 优先让耦合面直接面向中央通道，同时尽量避免把挂有 off_cycle 的节点转到纯水平外侧拉宽画布
        oc_vert_bonus = (
            0.35 * sum(abs(math.sin(cand_t0 + s_dir * step_angle * ni)) for ni in oc_nodes) / len(oc_nodes)
            if oc_nodes
            else 0.0
        )
        obj = _score(cand_t0) + oc_vert_bonus - 0.0005 * abs(deg)
        if obj > best_obj:
            best_obj = obj
            best_t0 = cand_t0
    return best_t0


def _solve_single_loop(
    loop: CycleSubLoopSpec,
    *,
    min_nodes: int,
    fs: float,
    cfs: float,
    forbidden_x_dir: float = 0.0,
    forbidden_bridge_y_signs: set[int] | None = None,
    compact_dual: bool = False,
    tight_dual: bool = False,
    squeeze_branches: bool = False,
    start_angle_rad: float | None = None,
    r_floor_override: float | None = None,
    coupled_edges: set[int] | None = None,
    redundant_edge_labels: dict[int, set[str]] | None = None,
) -> _SolvedLoop:
    """在局部原点 (0, 0) 求解单个催化循环的全部几何（主环、中心双层标、沿弧步名、外切支路、环外失活/静息态）。"""
    n = len(loop.nodes)
    if n < min_nodes:
        raise ValueError(f"催化循环至少需要 {min_nodes} 个节点，当前仅 {n} 个")

    direction = normalize_cycle_direction(loop.direction)
    edges = list(loop.edges) if loop.edges else [CycleEdgeSpec() for _ in range(n)]
    if len(edges) != n:
        raise ValueError(f"催化循环边数 ({len(edges)}) 必须与节点数 ({n}) 一致")

    warnings: list[str] = []
    s_dir = 1.0 if direction == "cw" else -1.0
    if start_angle_rad is not None:
        theta_0 = start_angle_rad
    elif loop.start_angle_deg is not None:
        theta_0 = math.radians(loop.start_angle_deg)
    else:
        theta_0 = -math.pi / 2.0
    step_angle = 2.0 * math.pi / n
    angles = [theta_0 + s_dir * step_angle * i for i in range(n)]

    node_displays = [_node_display_and_outer(nd) for nd in loop.nodes]
    node_main_lines: list[list[str]] = []
    for nd, (main_disp, _, _) in zip(loop.nodes, node_displays):
        if nd.unit.is_placeholder and tight_dual:
            node_main_lines.append(_wrap_complex_node_text(main_disp, fs, 70.0))
        else:
            node_main_lines.append([main_disp] if main_disp else [])
    core_sizes = [
        _node_core_size(nd, fs, compact=compact_dual, main_lines=mlines)
        for nd, mlines in zip(loop.nodes, node_main_lines)
    ]
    half_diags = [0.5 * math.hypot(w, h) for w, h in core_sizes]

    center_wrap_w = (68.0 if tight_dual else 84.0) if compact_dual else 118.0
    edge_wrap_w = (58.0 if tight_dual else 72.0) if compact_dual else 96.0
    clean_center_lbl = _clean_cycle_meta_label(loop.center_label)
    clean_center_sub = _clean_cycle_meta_label(loop.center_sublabel)
    center_lines = _wrap_cycle_text(_normalize_cycle_text(clean_center_lbl), fs, center_wrap_w) if clean_center_lbl else []
    center_sub_lines = _wrap_cycle_text(_normalize_cycle_text(clean_center_sub), cfs, center_wrap_w) if clean_center_sub else []
    center_rect: Rect | None = None
    if center_lines or center_sub_lines:
        cw = max(
            [text_width(ln, fs) for ln in center_lines] + [text_width(ln, cfs) for ln in center_sub_lines],
            default=12.0,
        )
        ch = (
            len(center_lines) * _line_height(fs)
            + len(center_sub_lines) * _line_height(cfs)
            + (3.0 if (center_lines and center_sub_lines) else 0.0)
        )
        center_rect = Rect(-cw / 2.0, -ch / 2.0, cw / 2.0, ch / 2.0)

    edge_lines_list: list[list[str]] = []
    for e_idx, edge in enumerate(edges):
        elines: list[str] = []
        skip_lbls = (redundant_edge_labels or {}).get(e_idx, set())
        if edge.label:
            norm_elbl = _normalize_cycle_text(edge.label)
            if not (
                skip_lbls
                and (
                    _norm_species_key(norm_elbl) in skip_lbls
                    or _canonical_coupling_label(norm_elbl) in skip_lbls
                )
            ):
                elines.extend(_wrap_cycle_text(norm_elbl, cfs, edge_wrap_w))
        for r in edge.reagents:
            if r:
                elines.extend(_wrap_cycle_text(_normalize_cycle_text(r), cfs, edge_wrap_w))
        edge_lines_list.append(elines)

    has_edge_extras = any(e.label or e.reagents or e.entering or e.leaving for e in edges)
    if compact_dual:
        if tight_dual:
            g_arc = 14.0
            r_floor = 38.0 if n == 2 else (48.0 if n == 3 else (54.0 if n == 4 else 62.0))
            if center_rect is not None:
                r_floor = max(
                    r_floor,
                    0.5 * center_rect.width + 13.0,
                    0.5 * math.hypot(center_rect.width, center_rect.height) + 12.0,
                )
            min_arc_len = 16.0
        else:
            g_arc = 18.0
            if n == 2:
                r_floor = 46.0
            elif n == 3:
                r_floor = 58.0
            elif n == 4:
                r_floor = 64.0
            else:
                r_floor = 72.0
            if center_rect is not None:
                r_floor = max(
                    r_floor,
                    0.5 * center_rect.width + 20.0,
                    0.5 * math.hypot(center_rect.width, center_rect.height) + 18.0,
                )
            min_arc_len = 20.0
    else:
        g_arc = 44.0
        r_floor = 115.0 if (has_edge_extras or center_rect is not None) else 90.0
        if n == 2:
            r_floor = max(r_floor, 92.0)
        if center_rect is not None:
            r_floor = max(
                r_floor,
                0.5 * center_rect.width + 52.0,
                0.5 * math.hypot(center_rect.width, center_rect.height) + 42.0,
            )
        min_arc_len = 32.0

    if r_floor_override is not None:
        r_floor = max(r_floor, r_floor_override)
    if n > 8:
        warnings.append(
            f"催化循环包含 {n} 个节点（超过推荐的 3–8 节点上限），已自动放大循环半径与弧段留白；"
            f"若图面仍偏拥挤，建议拆分为多阶段循环或精简中间体。"
        )
        extra = n - 8
        g_arc *= 1.0 + 0.08 * extra
        r_floor = max(r_floor, 120.0 + 18.0 * extra)
        min_arc_len *= 1.0 + 0.05 * extra

    radius = r_floor
    sin_half = max(0.05, math.sin(math.pi / n))
    diag_weight = 0.42 if tight_dual else (0.80 if compact_dual else 1.0)
    for i in range(n):
        j = (i + 1) % n
        need_r = (diag_weight * (half_diags[i] + half_diags[j]) + g_arc) / (2.0 * sin_half)
        radius = max(radius, need_r)

    trim_pad = (6.0 if tight_dual else 7.0) if compact_dual else 10.0
    pair_pad = (7.0 if tight_dual else 8.0) if compact_dual else 12.0
    delta_out = [0.0] * n
    delta_in = [0.0] * n
    core_boxes: list[Rect] = []
    edge_label_layouts: list[tuple[float, float, str, Rect] | None] = []
    max_trim = step_angle * (0.42 if n == 2 else 0.85)

    max_iters = 56 if tight_dual else (36 if compact_dual else 26)
    growth_factor = 1.03 if tight_dual else (1.06 if compact_dual else 1.12)
    for _ in range(max_iters):
        core_boxes = []
        for i in range(n):
            nx = radius * math.cos(angles[i])
            ny = radius * math.sin(angles[i])
            w, h = core_sizes[i]
            core_boxes.append(Rect(nx - w / 2.0, ny - h / 2.0, nx + w / 2.0, ny + h / 2.0))

        collision = False
        center_node_pad = 5.5 if compact_dual else 10.0
        for i in range(n):
            if center_rect is not None and _rects_overlap(core_boxes[i], center_rect, pad=center_node_pad):
                collision = True
                break
            for j in range(i + 1, n):
                if _rects_overlap(core_boxes[i], core_boxes[j], pad=pair_pad):
                    collision = True
                    break
            if collision:
                break

        for i in range(n):
            pbox = Rect(
                core_boxes[i].left - trim_pad,
                core_boxes[i].top - trim_pad,
                core_boxes[i].right + trim_pad,
                core_boxes[i].bottom + trim_pad,
            )
            delta_out[i] = _compute_trim_angle(0.0, 0.0, radius, angles[i], s_dir, pbox, max_trim)
            delta_in[i] = _compute_trim_angle(0.0, 0.0, radius, angles[i], -s_dir, pbox, max_trim)

        min_sweep = 0.12 if n > 8 else 0.20
        for i in range(n):
            j = (i + 1) % n
            sweep = step_angle - delta_out[i] - delta_in[j]
            if sweep < min_sweep or radius * sweep < min_arc_len:
                collision = True
                break

        edge_label_layouts = []
        edge_label_rects: list[Rect] = []
        for i, edge in enumerate(edges):
            elines = edge_lines_list[i]
            if not elines:
                edge_label_layouts.append(None)
                continue
            theta_m = angles[i] + s_dir * (0.5 * step_angle)
            ux, uy = math.cos(theta_m), math.sin(theta_m)
            has_br = bool(edge.entering or edge.leaving) or (coupled_edges is not None and i in coupled_edges)
            two_mouth = bool(compact_dual and n == 2 and (edge.entering or edge.leaving))
            el_layout = _compute_edge_label_layout(
                ux, uy, radius, has_br, elines, cfs, compact=compact_dual, two_node_outer_mouth=two_mouth
            )
            edge_label_layouts.append(el_layout)
            edge_label_rects.append(el_layout[3])

        if not collision:
            el_center_pad = 4.5 if compact_dual else 8.0
            el_core_pad = 4.0 if compact_dual else 6.0
            el_pair_pad = 6.0 if compact_dual else 10.0
            for a_idx in range(len(edge_label_rects)):
                ra = edge_label_rects[a_idx]
                if center_rect is not None and _rects_overlap(ra, center_rect, pad=el_center_pad):
                    collision = True
                    break
                if any(_rects_overlap(ra, cb, pad=el_core_pad) for cb in core_boxes):
                    collision = True
                    break
                for b_idx in range(a_idx + 1, len(edge_label_rects)):
                    if _rects_overlap(ra, edge_label_rects[b_idx], pad=el_pair_pad):
                        collision = True
                        break
                if collision:
                    break

        if not collision:
            break
        radius *= growth_factor

    arc_spans: list[tuple[float, float]] = []
    main_arc_pts: list[tuple[float, float]] = []
    main_arc_pts_list: list[list[tuple[float, float]]] = []
    for i in range(n):
        j = (i + 1) % n
        a_start = angles[i] + s_dir * delta_out[i]
        sweep = s_dir * (step_angle - delta_out[i] - delta_in[j])
        arc_spans.append((a_start, sweep))
        m_pts = _arc_sample_points(0.0, 0.0, radius, a_start, sweep, steps=24)
        main_arc_pts_list.append(m_pts)
        main_arc_pts.extend(m_pts)

    all_rects: list[Rect] = list(core_boxes)
    if center_rect is not None:
        all_rects.append(center_rect)

    node_outer_rects: list[Rect] = []
    node_outer_by_node: list[list[Rect]] = []
    node_outer_items: list[list[tuple[float, float, str, str, float, bool, Rect]]] = []
    for i, cbox in enumerate(core_boxes):
        _, lbl, sub = node_displays[i]
        prefer_vert = bool(compact_dual and loop.nodes[i].unit.is_placeholder and (cbox.width >= 50.0 or len(node_main_lines[i]) > 1))
        items = _node_outer_label_layout(
            cbox, angles[i], lbl, sub, fs, cfs, prefer_vertical=prefer_vert
        )
        if prefer_vert and items:
            def _outer_items_ok(cand_items: list[tuple[float, float, str, str, float, bool, Rect]]) -> bool:
                for _, _, _, _, _, _, r_it in cand_items:
                    if not _rect_clears_polylines(r_it, main_arc_pts_list, pad=4.0):
                        return False
                    if any(_rects_overlap(r_it, ob, pad=4.0) for idx_o, ob in enumerate(core_boxes) if idx_o != i):
                        return False
                    if center_rect is not None and _rects_overlap(r_it, center_rect, pad=4.0):
                        return False
                    if any(_rects_overlap(r_it, nr, pad=4.0) for nr in node_outer_rects):
                        return False
                return True

            if not _outer_items_ok(items):
                # 尝试翻转上下侧或向垂直方向微推，若仍碰撞则回退默认径向布局
                resolved = None
                for flip_ang in (angles[i], -angles[i] if abs(math.sin(angles[i])) > 0.1 else (math.pi / 2.0)):
                    for extra_gap in (6.0, 10.0, 14.0):
                        cand_it = _node_outer_label_layout(
                            cbox, flip_ang, lbl, sub, fs, cfs, gap=extra_gap, prefer_vertical=True
                        )
                        if _outer_items_ok(cand_it):
                            resolved = cand_it
                            break
                    if resolved is not None:
                        break
                items = (
                    resolved
                    if resolved is not None
                    else _node_outer_label_layout(cbox, angles[i], lbl, sub, fs, cfs, prefer_vertical=False)
                )

        this_rects: list[Rect] = []
        for _, _, _, _, _, _, r in items:
            node_outer_rects.append(r)
            this_rects.append(r)
            all_rects.append(r)
        node_outer_by_node.append(this_rects)
        node_outer_items.append(items)

    for a_start, sweep in arc_spans:
        all_rects.append(_arc_bbox(0.0, 0.0, radius, a_start, sweep, 5.0))

    # 预计算每条边的外切支路几何与防侵入物种位置
    if tight_dual:
        r_b = max(13.0, min(17.0, 0.25 * radius))
    elif compact_dual:
        r_b = max(18.0, min(22.0, 0.28 * radius))
    else:
        r_b = max(36.0, min(48.0, 0.30 * radius))
    branch_meta: list[dict] = []
    placed_branch_boxes: list[Rect] = []
    placed_edge_label_rects: list[Rect] = []
    known_edge_label_rects: list[Rect] = [el[3] for el in edge_label_layouts if el is not None]
    branch_arc_pts_list: list[list[tuple[float, float]]] = []

    def _rotate_dir(dx_v: float, dy_v: float, deg: float) -> tuple[float, float]:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        return dx_v * ca - dy_v * sa, dx_v * sa + dy_v * ca

    def _branch_box_valid(
        cand_box: Rect,
        arc_pts: list[tuple[float, float]],
        *,
        is_text: bool,
    ) -> bool:
        if compact_dual:
            center_min_r = radius + (5.0 if is_text else 6.0)
            if math.hypot(cand_box.cx, cand_box.cy) <= center_min_r:
                return False
        else:
            if not _rect_outside_circle(cand_box, radius + 6.0):
                return False

        main_pad = 4.5 if is_text else 5.5
        arc_pad = 3.5 if is_text else 4.5
        core_pad = 5.0 if is_text else 6.0
        outer_pad = 4.5 if is_text else 5.0
        br_pad = 4.5 if is_text else 5.5
        el_pad = 4.5 if is_text else 5.0

        if not _rect_clears_polylines(cand_box, main_arc_pts_list, pad=main_pad):
            return False
        if arc_pts and not _rect_clears_polylines(cand_box, [arc_pts], pad=arc_pad):
            return False
        if center_rect is not None and _rects_overlap(cand_box, center_rect, pad=5.0):
            return False
        if any(_rects_overlap(cand_box, cb, pad=core_pad) for cb in core_boxes):
            return False
        if any(_rects_overlap(cand_box, nr, pad=outer_pad) for nr in node_outer_rects):
            return False
        if any(_rects_overlap(cand_box, pb, pad=br_pad) for pb in placed_branch_boxes):
            return False
        if any(_rects_overlap(cand_box, er, pad=el_pad) for er in known_edge_label_rects):
            return False
        if any(_rects_overlap(cand_box, er, pad=el_pad) for er in placed_edge_label_rects):
            return False
        return True

    def _place_branch_species(
        br: CycleBranchSpec,
        end_ang: float,
        cbx: float,
        cby: float,
        ux: float,
        uy: float,
        arc_pts: list[tuple[float, float]],
        *,
        is_entering: bool,
        anchor_box: Rect | None = None,
    ) -> tuple[float, float, str, Rect]:
        tx_dir, ty_dir = math.cos(end_ang), math.sin(end_ang)
        fwd_x = s_dir * ty_dir
        fwd_y = -s_dir * tx_dir
        tan_x, tan_y = (-fwd_x, -fwd_y) if is_entering else (fwd_x, fwd_y)
        ex, ey = 0.72 * tan_x + 0.28 * ux, 0.72 * tan_y + 0.28 * uy
        elen = math.hypot(ex, ey) or 1.0
        ex, ey = ex / elen, ey / elen

        base_x = cbx + r_b * tx_dir
        base_y = cby + r_b * ty_dir
        is_text_only = (not br.units) and bool(br.text)

        # 同一边存在多个 entering（或 leaving）支路时，紧贴首个支路盒上下/旁侧搜索距离弧端点最近的合法无碰撞位置
        if anchor_box is not None:
            stack_gap = 5.0
            if is_text_only:
                disp_text = _normalize_cycle_text(br.text)
                tw = max(8.0, text_width(disp_text, cfs))
                th = cfs + 2.5
            else:
                bw_s, bh_s = _branch_species_size(br, fs, cfs)
                tw, th = bw_s, bh_s

            best_stack: tuple[float, float, str, Rect] | None = None
            best_stack_score = float("inf")
            for step_k in range(6):
                extra = step_k * 3.5
                stack_cands: list[tuple[float, float, str, Rect]] = []
                # 上方与下方（居中 + 靠弧端侧对齐）
                x_anchors = [anchor_box.cx]
                if anchor_box.width > tw + 6.0:
                    x_anchors.extend([anchor_box.left + 0.5 * tw, anchor_box.right - 0.5 * tw])
                for cand_ax in x_anchors:
                    for dir_y in (-1.0, 1.0):
                        if is_text_only:
                            cand_ay = (
                                (anchor_box.top - stack_gap - extra - 2.0)
                                if dir_y < 0.0
                                else (anchor_box.bottom + stack_gap + extra + th - 2.0)
                            )
                            cand_box = _text_rect(cand_ax, cand_ay, disp_text, cfs, "Center")
                        else:
                            cand_ay = (
                                (anchor_box.top - stack_gap - extra - 0.5 * bh_s)
                                if dir_y < 0.0
                                else (anchor_box.bottom + stack_gap + extra + 0.5 * bh_s)
                            )
                            cand_box = Rect(
                                cand_ax - bw_s / 2.0,
                                cand_ay - bh_s / 2.0,
                                cand_ax + bw_s / 2.0,
                                cand_ay + bh_s / 2.0,
                            )
                        stack_cands.append((cand_ax, cand_ay, "Center", cand_box))
                # 紧贴左右旁侧（特别适合在 2D 支路分子旁紧贴弧端放置短文本如 Et3N）
                y_anchors = [anchor_box.cy]
                if anchor_box.height > th + 6.0:
                    y_anchors.extend([anchor_box.top + 0.5 * th, anchor_box.bottom - 0.5 * th])
                for cand_cy in y_anchors:
                    for dir_x in (-1.0, 1.0):
                        if is_text_only:
                            cand_just = "Right" if dir_x < 0.0 else "Left"
                            cand_ax = (
                                (anchor_box.left - stack_gap - extra)
                                if dir_x < 0.0
                                else (anchor_box.right + stack_gap + extra)
                            )
                            cand_ay = cand_cy + 0.5 * th - 2.0
                            cand_box = _text_rect(cand_ax, cand_ay, disp_text, cfs, cand_just)
                        else:
                            cand_just = "Center"
                            cand_ax = (
                                (anchor_box.left - stack_gap - extra - 0.5 * bw_s)
                                if dir_x < 0.0
                                else (anchor_box.right + stack_gap + extra + 0.5 * bw_s)
                            )
                            cand_ay = cand_cy
                            cand_box = Rect(
                                cand_ax - bw_s / 2.0,
                                cand_ay - bh_s / 2.0,
                                cand_ax + bw_s / 2.0,
                                cand_ay + bh_s / 2.0,
                            )
                        stack_cands.append((cand_ax, cand_ay, cand_just, cand_box))

                for c_ax, c_ay, c_just, c_box in stack_cands:
                    if not _branch_box_valid(c_box, arc_pts, is_text=is_text_only):
                        continue
                    end_gap = _point_to_rect_dist(base_x, base_y, c_box)
                    corr_pen = 0.0
                    if compact_dual and forbidden_x_dir != 0.0:
                        inward = (c_box.right if forbidden_x_dir > 0 else -c_box.left) - radius
                        if inward > 0.0:
                            corr_pen = 0.45 * inward
                    width_pen = (
                        0.08 * max(0.0, max(abs(c_box.left), abs(c_box.right)) - (radius + 68.0))
                        if compact_dual
                        else 0.0
                    )
                    sc = end_gap + corr_pen + width_pen + 0.1 * extra
                    if sc < best_stack_score:
                        best_stack_score = sc
                        best_stack = (c_ax, c_ay, c_just, c_box)
                if best_stack is not None and best_stack_score <= 14.0:
                    break

            if best_stack is not None and _point_to_rect_dist(base_x, base_y, best_stack[3]) <= 18.0:
                c_ax, c_ay, c_just, c_box = best_stack
                placed_branch_boxes.append(c_box)
                all_rects.append(c_box)
                return c_ax, c_ay, c_just, c_box
            # 若堆叠位置离弧端仍 > 18 pt，继续搜索弧端邻域候选并择优（保留 best_stack 作备选）
        else:
            best_stack = None

        if is_text_only:
            disp_text = _normalize_cycle_text(br.text)
            tw = max(8.0, text_width(disp_text, cfs))
            th = cfs + 2.5
            init_gap = 4.5 if tight_dual else (5.0 if compact_dual else 5.5)
            step_d = 3.5
            cand_dirs: list[tuple[float, float]] = [
                (ex, ey),
                (tan_x, tan_y),
                (ux, uy),
                _rotate_dir(ex, ey, 20.0),
                _rotate_dir(ex, ey, -20.0),
                _rotate_dir(ex, ey, 40.0),
                _rotate_dir(ex, ey, -40.0),
            ]
            best_txt: tuple[float, float, str, Rect] | None = None
            best_txt_score = float("inf")
            for dx_c, dy_c in cand_dirs:
                dlen = math.hypot(dx_c, dy_c)
                if dlen < 1e-6:
                    continue
                dx_c, dy_c = dx_c / dlen, dy_c / dlen
                if dx_c > 0.25:
                    c_just = "Left"
                elif dx_c < -0.25:
                    c_just = "Right"
                else:
                    c_just = "Center"
                y_off = cfs * 0.35 if c_just != "Center" else (0.0 if dy_c < 0 else cfs)
                for step_k in range(16):
                    dist_k = init_gap + step_k * step_d
                    cx_c = base_x + dx_c * dist_k
                    cy_c = base_y + dy_c * dist_k + y_off
                    b_c = _text_rect(cx_c, cy_c, disp_text, cfs, c_just)
                    if _branch_box_valid(b_c, arc_pts, is_text=True):
                        end_gap = _point_to_rect_dist(base_x, base_y, b_c)
                        dir_pen = 0.6 * (1.0 - (dx_c * ex + dy_c * ey))
                        corr_pen = 0.0
                        if compact_dual and forbidden_x_dir != 0.0:
                            inward = (b_c.right if forbidden_x_dir > 0 else -b_c.left) - radius
                            if inward > 0.0:
                                corr_pen = 0.40 * inward
                        sc = end_gap + dir_pen + corr_pen
                        if sc < best_txt_score:
                            best_txt_score = sc
                            best_txt = (cx_c, cy_c, c_just, b_c)
                        break

            if best_txt is None:
                if best_stack is not None:
                    ax, ay, just, box = best_stack
                else:
                    # 极端拥挤兜底：沿主方向逐步外推直至安全无碰撞
                    c_just = "Left" if ex > 0.25 else ("Right" if ex < -0.25 else "Center")
                    y_off = cfs * 0.35 if c_just != "Center" else (0.0 if ey < 0 else cfs)
                    ax = base_x + ex * init_gap
                    ay = base_y + ey * init_gap + y_off
                    box = _text_rect(ax, ay, disp_text, cfs, c_just)
                    for _ in range(28):
                        if _branch_box_valid(box, arc_pts, is_text=True):
                            break
                        ax += (ux if any(_rects_overlap(box, nr, pad=4.5) for nr in node_outer_rects) else ex) * step_d
                        ay += (uy if any(_rects_overlap(box, nr, pad=4.5) for nr in node_outer_rects) else ey) * step_d
                        box = _text_rect(ax, ay, disp_text, cfs, c_just)
                    just = c_just
            else:
                if best_stack is not None and _point_to_rect_dist(base_x, base_y, best_stack[3]) < _point_to_rect_dist(base_x, base_y, best_txt[3]):
                    ax, ay, just, box = best_stack
                else:
                    ax, ay, just, box = best_txt
        else:
            just = "Center"
            bw, bh = _branch_species_size(br, fs, cfs)
            init_gap = 5.5 if tight_dual else 7.0
            step_d = 3.5

            cand_dirs_2d: list[tuple[float, float]] = [
                (ex, ey),
                (tan_x, tan_y),
                (ux, uy),
                _rotate_dir(ex, ey, 25.0),
                _rotate_dir(ex, ey, -25.0),
                _rotate_dir(ex, ey, 45.0),
                _rotate_dir(ex, ey, -45.0),
            ]
            if compact_dual:
                y_pref = math.copysign(1.0, ey if abs(ey) > 0.12 else (uy if abs(uy) > 0.12 else 1.0))
                x_pref = math.copysign(1.0, ex if abs(ex) > 0.12 else (ux if abs(ux) > 0.12 else 1.0))
                extra_vecs = [(0.0, y_pref), (0.35 * x_pref, y_pref), (0.65 * x_pref, 0.75 * y_pref)]
                if tight_dual:
                    extra_vecs.extend([(-0.25 * x_pref, y_pref), (-0.50 * x_pref, y_pref)])
                for vx, vy in extra_vecs:
                    vlen = math.hypot(vx, vy)
                    if vlen > 1e-6:
                        cand_dirs_2d.append((vx / vlen, vy / vlen))

            best_2d: tuple[float, float, Rect] | None = None
            best_2d_score = float("inf")

            def _eval_2d_cand(cx_c: float, cy_c: float, dx_ref: float, dy_ref: float) -> bool:
                nonlocal best_2d, best_2d_score
                b_c = Rect(cx_c - bw / 2.0, cy_c - bh / 2.0, cx_c + bw / 2.0, cy_c + bh / 2.0)
                if not _branch_box_valid(b_c, arc_pts, is_text=False):
                    return False
                end_gap = _point_to_rect_dist(base_x, base_y, b_c)
                corr_pen = 0.0
                if compact_dual and forbidden_x_dir != 0.0:
                    inward = (b_c.right if forbidden_x_dir > 0 else -b_c.left) - radius
                    if inward > 0.0:
                        corr_pen = (2.10 if squeeze_branches else (1.85 if tight_dual else 0.55)) * inward
                width_pen = (
                    (2.00 if squeeze_branches else 1.60) * max(0.0, max(abs(b_c.left), abs(b_c.right)) - (radius + (12.0 if squeeze_branches else 24.0)))
                    if tight_dual
                    else (
                        0.12 * max(0.0, max(abs(b_c.left), abs(b_c.right)) - (radius + 72.0))
                        if compact_dual
                        else 0.0
                    )
                )
                far_pen = 0.0 if squeeze_branches else (3.5 * max(0.0, end_gap - 18.0) if tight_dual else 0.0)
                dir_pen = 0.4 * (1.0 - (dx_ref * ex + dy_ref * ey))
                sc = end_gap + far_pen + corr_pen + width_pen + dir_pen
                if sc < best_2d_score:
                    best_2d_score = sc
                    best_2d = (cx_c, cy_c, b_c)
                return True

            for max_steps in (11, 24):
                for dx_c, dy_c in cand_dirs_2d:
                    dlen = math.hypot(dx_c, dy_c)
                    if dlen < 1e-6:
                        continue
                    dx_c, dy_c = dx_c / dlen, dy_c / dlen
                    d_min = _ray_box_half_dist(bw, bh, dx_c, dy_c) + init_gap
                    for step_k in range(max_steps):
                        dist_k = d_min + step_k * step_d
                        if _eval_2d_cand(base_x + dx_c * dist_k, base_y + dy_c * dist_k, dx_c, dy_c):
                            break
                if best_2d is not None:
                    break

            # 紧凑单页模式下补充“沿弧端上下紧贴 + 向环心微缩”候选，避免宽 2D 分子过度横向外探同时紧贴弧端
            if tight_dual:
                y_pref_t = math.copysign(1.0, ey if abs(ey) > 0.12 else (uy if abs(uy) > 0.12 else 1.0))
                outward_sign = 1.0 if base_x > 0 else (-1.0 if base_x < 0 else (1.0 if ex >= 0 else -1.0))
                vy_steps = (0.0, 5.0, 10.0, 15.0, 22.0, 30.0, 38.0, 48.0) if squeeze_branches else (0.0, 5.0, 10.0, 15.0, 22.0)
                frac_steps = (0.55, 0.42, 0.30, 0.18, 0.06, -0.06, -0.18, -0.32, -0.45) if squeeze_branches else (0.55, 0.42, 0.30, 0.18, 0.06, -0.06, -0.18)
                for vy_extra in vy_steps:
                    cy_t = base_y + y_pref_t * (0.5 * bh + init_gap + vy_extra)
                    for frac in frac_steps:
                        cx_t = base_x + outward_sign * frac * bw
                        vx_t, vy_t = cx_t - base_x, cy_t - base_y
                        vl_t = math.hypot(vx_t, vy_t) or 1.0
                        _eval_2d_cand(cx_t, cy_t, vx_t / vl_t, vy_t / vl_t)

            if best_2d is None:
                d_min = _ray_box_half_dist(bw, bh, ex, ey) + init_gap + 24.0
                ax = base_x + ex * d_min
                ay = base_y + ey * d_min
                box = Rect(ax - bw / 2.0, ay - bh / 2.0, ax + bw / 2.0, ay + bh / 2.0)
            else:
                ax, ay, box = best_2d

        placed_branch_boxes.append(box)
        all_rects.append(box)
        return ax, ay, just, box

    for i, edge in enumerate(edges):
        theta_m = angles[i] + s_dir * (0.5 * step_angle)
        ux, uy = math.cos(theta_m), math.sin(theta_m)
        cbx = (radius + r_b + 3.0) * ux
        cby = (radius + r_b + 3.0) * uy
        phi_0 = theta_m + math.pi

        has_in = bool(edge.entering)
        has_out = bool(edge.leaving)
        b_start = b_sweep = 0.0
        if has_in and has_out:
            alpha = math.radians(48.0)
            b_start = phi_0 + s_dir * alpha
            b_sweep = -s_dir * 2.0 * alpha
        elif has_in:
            alpha = math.radians(55.0)
            b_start = phi_0 + s_dir * alpha
            b_sweep = -s_dir * alpha
        elif has_out:
            alpha = math.radians(55.0)
            b_start = phi_0
            b_sweep = -s_dir * alpha

        arc_pts: list[tuple[float, float]] = []
        if has_in or has_out:
            all_rects.append(_arc_bbox(cbx, cby, r_b, b_start, b_sweep, 4.0))
            arc_pts = _arc_sample_points(cbx, cby, r_b, b_start, b_sweep, steps=24)
            branch_arc_pts_list.append(arc_pts)

        in_positions: list[tuple[CycleBranchSpec, float, float, str]] = []
        out_positions: list[tuple[CycleBranchSpec, float, float, str]] = []
        if has_in:
            prev_in_box: Rect | None = None
            for br in edge.entering:
                bx, by, bjust, bbox = _place_branch_species(
                    br, b_start, cbx, cby, ux, uy, arc_pts, is_entering=True, anchor_box=prev_in_box
                )
                prev_in_box = bbox
                in_positions.append((br, bx, by, bjust))

        if has_out:
            prev_out_box: Rect | None = None
            for br in edge.leaving:
                bx, by, bjust, bbox = _place_branch_species(
                    br, b_start + b_sweep, cbx, cby, ux, uy, arc_pts, is_entering=False, anchor_box=prev_out_box
                )
                prev_out_box = bbox
                out_positions.append((br, bx, by, bjust))

        el_layout = edge_label_layouts[i]
        edge_label_pos = None
        if el_layout is not None:
            lx, ly, just, el_rect = el_layout
            # 对无支路且非耦合面的外侧步名额外做与外标签/支路盒防碰撞微推
            if not (has_in or has_out) and not (coupled_edges is not None and i in coupled_edges):
                for _ in range(10):
                    hit = (
                        any(_rects_overlap(el_rect, nr, pad=6.0) for nr in node_outer_rects)
                        or any(_rects_overlap(el_rect, pb, pad=6.0) for pb in placed_branch_boxes)
                        or any(_rects_overlap(el_rect, er, pad=6.0) for er in placed_edge_label_rects)
                    )
                    if not hit:
                        break
                    lx += ux * 8.0
                    ly += uy * 8.0
                    el_rect = _multiline_rect(lx, ly, edge_lines_list[i], cfs, just)
            placed_edge_label_rects.append(el_rect)
            all_rects.append(el_rect)
            edge_label_pos = (lx, ly, just, edge_lines_list[i])

        branch_meta.append(
            {
                "cbx": cbx,
                "cby": cby,
                "b_start": b_start,
                "b_sweep": b_sweep,
                "has_arc": has_in or has_out,
                "in_positions": in_positions,
                "out_positions": out_positions,
                "edge_label_pos": edge_label_pos,
            }
        )

    # 环外静息态/失活副平衡分支（off_cycle）避障布局
    off_cycle_meta: list[dict] = []
    off_cycle_boxes: list[Rect] = []
    placed_off_cycle_segs: list[list[tuple[float, float]]] = []
    bridge_y_hint = 0.0
    if coupled_edges:
        ce_ys = [
            math.sin(angles[e_i] + s_dir * 0.5 * step_angle)
            for e_i in coupled_edges
            if 0 <= e_i < n
        ]
        if ce_ys:
            bridge_y_hint = sum(ce_ys) / len(ce_ys)

    for oc in loop.off_cycle:
        ni = oc.node_index
        if not (0 <= ni < n):
            raise ValueError(f"off_cycle.node_index {ni} 超出节点范围 [0, {n - 1}]")
        nbox = core_boxes[ni]
        theta_n = angles[ni]
        rad_x, rad_y = math.cos(theta_n), math.sin(theta_n)
        oc_wrap_w = 56.0 if tight_dual else 112.0
        ow, oh, sp_h, lbl_lines, sub_lines = _off_cycle_block_size(oc, fs, cfs, max_wrap_w=oc_wrap_w)
        reagent_lines = [_normalize_cycle_text(r) for r in oc.reagents if r]
        max_reag_w = max((text_width(r, cfs) for r in reagent_lines), default=0.0)
        if tight_dual:
            base_arrow_len = max(20.0, min(max_reag_w + 8.0, 34.0))
        elif compact_dual:
            base_arrow_len = max(28.0, min(max_reag_w + 10.0, 38.0))
        else:
            base_arrow_len = max(46.0, max_reag_w + 18.0)

        side_map = {
            "top": -math.pi / 2.0,
            "bottom": math.pi / 2.0,
            "left": math.pi,
            "right": 0.0,
        }
        explicit_side = oc.side in side_map
        # 严禁向圆内发射：仅在外半球 [-88°, +88°] 内做细粒度方向采样
        outward_offsets_deg = [
            0.0, 15.0, -15.0, 24.0, -24.0, 32.0, -32.0, 40.0, -40.0,
            48.0, -48.0, 56.0, -56.0, 64.0, -64.0, 72.0, -72.0, 80.0, -80.0, 88.0, -88.0,
        ]
        if explicit_side:
            base_ang = side_map[oc.side]
            raw_angles = [base_ang + math.radians(deg) for deg in outward_offsets_deg]
            cand_angles = [
                a for a in raw_angles
                if math.cos(a) * rad_x + math.sin(a) * rad_y >= -0.05
            ]
            if not cand_angles:
                cand_angles = [theta_n + math.radians(deg) for deg in outward_offsets_deg]
        else:
            raw_angles = [theta_n + math.radians(deg) for deg in outward_offsets_deg]
            if compact_dual and abs(math.sin(theta_n)) >= 0.40:
                vert_ang = -math.pi / 2.0 if math.sin(theta_n) < 0 else math.pi / 2.0
                if math.cos(vert_ang) * rad_x + math.sin(vert_ang) * rad_y >= -0.05:
                    raw_angles = [vert_ang] + raw_angles
            cand_angles = [
                a for a in raw_angles
                if math.cos(a) * rad_x + math.sin(a) * rad_y >= -0.05
            ]
            if forbidden_x_dir != 0.0:
                def _is_corridor(a: float) -> bool:
                    return (math.cos(a) * forbidden_x_dir > 0.65) and (abs(math.sin(a)) < 0.60)
                safe_angs = [a for a in cand_angles if not _is_corridor(a)]
                corridor_angs = [a for a in cand_angles if _is_corridor(a)]
                cand_angles = safe_angs + corridor_angs

        obstacles = (
            list(core_boxes)
            + list(node_outer_rects)
            + list(placed_branch_boxes)
            + list(placed_edge_label_rects)
            + list(off_cycle_boxes)
            + ([center_rect] if center_rect is not None else [])
        )
        other_core_boxes = [cb for idx_cb, cb in enumerate(core_boxes) if idx_cb != ni]
        best_choice: dict | None = None
        best_penalty = float("inf")

        for extra_len in (0.0, 6.0, 12.0, 20.0, 32.0, 48.0, 72.0):
            arrow_len = base_arrow_len + extra_len
            for cand_ang in cand_angles:
                dux, duy = math.cos(cand_ang), math.sin(cand_ang)
                # 若节点同侧有外标签，箭头起点需绕过外标签外缘（否则直接从核心框外缘 +9 pt 出发）
                exit_d = _ray_rect_exit_dist(nbox, dux, duy) + 9.0
                for nr in node_outer_by_node[ni]:
                    vx, vy = nr.cx - nbox.cx, nr.cy - nbox.cy
                    if vx * dux + vy * duy > 0:
                        proj = abs(vx * (-duy) + vy * dux)
                        if proj < 0.5 * max(nr.width, nr.height) + 6.0:
                            exit_d = max(exit_d, (vx * dux + vy * duy) + _ray_rect_exit_dist(nr, dux, duy) + 8.0)

                tx = nbox.cx + dux * exit_d
                ty = nbox.cy + duy * exit_d
                hx = tx + dux * arrow_len
                hy = ty + duy * arrow_len
                s_pt = (tx, ty)
                e_pt = (hx, hy)

                oc_half = _ray_box_half_dist(ow, oh, dux, duy)
                oc_cx = hx + dux * (oc_half + 9.0)
                oc_cy = hy + duy * (oc_half + 9.0)
                oc_box = Rect(oc_cx - ow / 2.0, oc_cy - oh / 2.0, oc_cx + ow / 2.0, oc_cy + oh / 2.0)

                arr_box = Rect(min(tx, hx) - 4.0, min(ty, hy) - 4.0, max(tx, hx) + 4.0, max(ty, hy) + 4.0)

                # 计算箭头旁侧试剂文本位置（选无碰撞且更远离圆心的一侧，并校验不压支路/主环弧线）
                reag_pos = None
                reag_box: Rect | None = None
                reag_hit = False
                if reagent_lines:
                    amx, amy = 0.5 * (tx + hx), 0.5 * (ty + hy)
                    p1x, p1y = -duy, dux
                    p2x, p2y = duy, -dux
                    side_order = (
                        [(p1x, p1y), (p2x, p2y)]
                        if math.hypot(amx + p1x * 14.0, amy + p1y * 14.0) >= math.hypot(amx + p2x * 14.0, amy + p2y * 14.0)
                        else [(p2x, p2y), (p1x, p1y)]
                    )
                    rh = len(reagent_lines) * _line_height(cfs)
                    chosen_r = None
                    for npx, npy in side_order:
                        r_just = "Left" if npx > 0.35 else ("Right" if npx < -0.35 else "Center")
                        r_off = 12.0 + (0.5 * rh if r_just == "Center" else 0.0)
                        rx = amx + npx * r_off
                        ry = amy + npy * r_off
                        rbox = _multiline_rect(rx, ry, reagent_lines, cfs, r_just)
                        r_bad = (
                            any(_rects_overlap(rbox, ob, pad=5.0) for ob in obstacles)
                            or _rects_overlap(rbox, oc_box, pad=4.0)
                            or not _rect_outside_circle(rbox, radius + 6.0)
                            or not _rect_clears_polylines(rbox, branch_arc_pts_list, pad=6.0)
                            or not _rect_clears_polylines(rbox, main_arc_pts_list, pad=6.0)
                            or not _rect_clears_polylines(rbox, placed_off_cycle_segs, pad=6.0)
                        )
                        if chosen_r is None:
                            chosen_r = (rx, ry, r_just, rbox, r_bad)
                        if not r_bad:
                            chosen_r = (rx, ry, r_just, rbox, False)
                            break
                    if chosen_r is not None:
                        reag_pos = (chosen_r[0], chosen_r[1], chosen_r[2], reagent_lines)
                        reag_box = chosen_r[3]
                        reag_hit = chosen_r[4]

                penalty = 0.0
                # 1. 最高优先级硬物理法则（+200000）：严禁向圆内发射、箭杆与末端四角严禁落入环内、严禁碰撞任意节点/弧线/支路/外标签
                if dux * rad_x + duy * rad_y < -0.05:
                    penalty += 200000.0
                if any(
                    math.hypot(tx + (hx - tx) * frac, ty + (hy - ty) * frac) < radius + 4.0
                    for frac in (0.25, 0.50, 0.75, 1.0)
                ):
                    penalty += 200000.0
                if not _rect_outside_circle(oc_box, radius + 4.0):
                    penalty += 200000.0
                elif not _rect_outside_circle(oc_box, radius + 12.0):
                    penalty += 4000.0
                if any(_rects_overlap(oc_box, cb, pad=4.0) for cb in core_boxes):
                    penalty += 200000.0

                arc_clear_d = 10.5 if compact_dual else 10.0
                if not _segment_clears_polylines(s_pt, e_pt, branch_arc_pts_list, min_dist=arc_clear_d):
                    penalty += 200000.0
                if not _segment_clears_polylines(s_pt, e_pt, main_arc_pts_list, min_dist=arc_clear_d):
                    penalty += 200000.0
                if not _segment_clears_polylines(s_pt, e_pt, placed_off_cycle_segs, min_dist=9.0):
                    penalty += 200000.0
                if any(_segment_intersects_rect(s_pt, e_pt, cb, pad=8.0) for cb in other_core_boxes):
                    penalty += 200000.0
                if any(_segment_intersects_rect(s_pt, e_pt, pb, pad=6.0 if compact_dual else 8.0) for pb in placed_branch_boxes):
                    penalty += 200000.0
                if any(_segment_intersects_rect(s_pt, e_pt, ob, pad=6.0) for ob in off_cycle_boxes):
                    penalty += 200000.0
                if center_rect is not None and _segment_intersects_rect(s_pt, e_pt, center_rect, pad=8.0):
                    penalty += 200000.0
                if any(_segment_intersects_rect(s_pt, e_pt, nr, pad=4.0) for nr in node_outer_rects):
                    penalty += 200000.0
                if any(_segment_intersects_rect(s_pt, e_pt, er, pad=5.0) for er in placed_edge_label_rects):
                    penalty += 100000.0

                # 2. 末端物种盒与弧线及全部静态障碍零重叠
                oc_arc_pad = 6.5 if compact_dual else 8.0
                oc_obs_pad = 5.5 if compact_dual else 8.0
                if not _rect_clears_polylines(oc_box, main_arc_pts_list, pad=oc_arc_pad):
                    penalty += 200000.0
                if not _rect_clears_polylines(oc_box, branch_arc_pts_list, pad=oc_arc_pad):
                    penalty += 200000.0
                if not _rect_clears_polylines(oc_box, placed_off_cycle_segs, pad=6.0):
                    penalty += 200000.0
                if any(_rects_overlap(oc_box, pb, pad=oc_obs_pad) for pb in placed_branch_boxes):
                    penalty += 200000.0
                if any(_rects_overlap(oc_box, nr, pad=oc_obs_pad) for nr in node_outer_rects):
                    penalty += 200000.0
                if any(_rects_overlap(oc_box, ob, pad=oc_obs_pad) for ob in off_cycle_boxes):
                    penalty += 200000.0
                if center_rect is not None and _rects_overlap(oc_box, center_rect, pad=8.0):
                    penalty += 200000.0
                if any(_rects_overlap(oc_box, er, pad=6.0) for er in placed_edge_label_rects):
                    penalty += 100000.0
                for ob in obstacles:
                    if _rects_overlap(oc_box, ob, pad=oc_obs_pad):
                        penalty += 2000.0

                # 3. 精细化双循环中央桥接走廊禁区（封禁正对另一环水平核心带及跨环桥接占用象限，允许通道侧安全开阔象限斜向外展）
                if reag_hit:
                    penalty += 500.0
                if forbidden_x_dir != 0.0 and not explicit_side:
                    inward_cos = dux * forbidden_x_dir
                    if forbidden_bridge_y_signs:
                        toward_corridor = (inward_cos > 0.10) or (oc_box.cx * forbidden_x_dir > -0.1 * radius)
                        if toward_corridor:
                            if -1 in forbidden_bridge_y_signs and (duy < -0.05 or oc_box.cy < 0.0):
                                penalty += 120000.0
                            if 1 in forbidden_bridge_y_signs and (duy > 0.05 or oc_box.cy > 0.0):
                                penalty += 120000.0
                    node_inward_x = max(0.25 * radius, nbox.cx * forbidden_x_dir + 6.0)
                    if inward_cos > 0.65 and abs(duy) < 0.60:
                        penalty += 80000.0
                    elif inward_cos > 0.55 and abs(duy) < 0.55:
                        penalty += 60000.0
                    if abs(hy) < 0.55 * radius and (hx * forbidden_x_dir) > node_inward_x:
                        penalty += 60000.0
                    if abs(oc_box.cy) < 0.55 * radius and (oc_box.cx * forbidden_x_dir) > node_inward_x:
                        penalty += 60000.0
                    if inward_cos > 0.15 and abs(duy) >= 0.50:
                        penalty += 120.0 + 180.0 * inward_cos
                        if abs(bridge_y_hint) > 0.15 and duy * bridge_y_hint > 0.15:
                            penalty += 400.0
                        elif abs(bridge_y_hint) <= 0.15 and math.sin(theta_n) >= -0.25 and duy < -0.15:
                            penalty += 40.0
                    elif (oc_box.cx * forbidden_x_dir) > 0.25 * radius:
                        penalty += 40.0
                    if compact_dual:
                        # 同样零碰撞时，温和偏好不横向过度拉宽画布的位置（兼顾通道侧与外侧）
                        corridor_reach = max(0.0, oc_box.right if forbidden_x_dir > 0 else -oc_box.left)
                        outer_reach = max(abs(oc_box.left), abs(oc_box.right))
                        penalty += 1.2 * corridor_reach + (2.4 * outer_reach if tight_dual else 0.0)

                penalty += extra_len * 1.2

                cand_data = {
                    "spec": oc,
                    "tx": tx,
                    "ty": ty,
                    "hx": hx,
                    "hy": hy,
                    "oc_cx": oc_cx,
                    "oc_cy": oc_cy,
                    "oc_box": oc_box,
                    "arr_box": arr_box,
                    "sp_h": sp_h,
                    "lbl_lines": lbl_lines,
                    "sub_lines": sub_lines,
                    "reag_pos": reag_pos,
                    "reag_box": reag_box,
                }
                if penalty < best_penalty:
                    best_penalty = penalty
                    best_choice = cand_data
                if penalty == 0.0:
                    break
            if best_penalty == 0.0:
                break

        assert best_choice is not None
        off_cycle_meta.append(best_choice)
        off_cycle_boxes.append(best_choice["oc_box"])
        placed_off_cycle_segs.append([(best_choice["tx"], best_choice["ty"]), (best_choice["hx"], best_choice["hy"])])
        all_rects.append(best_choice["oc_box"])
        all_rects.append(best_choice["arr_box"])
        if best_choice["reag_box"] is not None:
            all_rects.append(best_choice["reag_box"])

    local_bounds = Rect(
        min(r.left for r in all_rects),
        min(r.top for r in all_rects),
        max(r.right for r in all_rects),
        max(r.bottom for r in all_rects),
    )

    return _SolvedLoop(
        spec=loop,
        direction=direction,
        edges=edges,
        radius=radius,
        angles=angles,
        core_boxes=core_boxes,
        arc_spans=arc_spans,
        node_displays=node_displays,
        node_main_lines=node_main_lines,
        node_outer_rects=node_outer_rects,
        node_outer_by_node=node_outer_by_node,
        node_outer_items=node_outer_items,
        center_lines=center_lines,
        center_sub_lines=center_sub_lines,
        center_rect=center_rect,
        edge_lines_list=edge_lines_list,
        branch_meta=branch_meta,
        r_b=r_b,
        off_cycle_meta=off_cycle_meta,
        off_cycle_boxes=off_cycle_boxes,
        all_rects=all_rects,
        local_bounds=local_bounds,
        warnings=warnings,
        main_arc_pts_list=main_arc_pts_list,
    )


def _emit_solved_loop(
    solved: _SolvedLoop,
    ox: float,
    oy: float,
    fs: float,
    cfs: float,
    ids,
    native_labels: bool,
    parts: list[str],
    drawn_units: list[Unit],
) -> tuple[list[Rect], list[Rect]]:
    """将单个已求解循环按固定顺序发射为 CDXML 元素，返回 (shifted_node_boxes, shifted_off_cycle_boxes)。"""
    shifted_node_boxes: list[Rect] = []

    # 1. 环上节点（严格按顺序发射，同步记录 drawn_units）
    for i, node in enumerate(solved.spec.nodes):
        u = node.unit
        cbox = solved.core_boxes[i].moved(ox, oy)
        shifted_node_boxes.append(cbox)
        main_disp, lbl, sub = solved.node_displays[i]
        mlines = solved.node_main_lines[i] if i < len(solved.node_main_lines) else ([main_disp] if main_disp else [])
        if u.is_placeholder:
            if len(mlines) > 1:
                line_h = _line_height(fs)
                start_ny = cbox.cy - 0.5 * (len(mlines) - 1) * line_h + fs * 0.35
                for li, ln in enumerate(mlines):
                    parts.append(_cycle_text_el(next(ids), cbox.cx, start_ny + li * line_h, ln, fs, ids, bold=False))
            else:
                parts.append(_cycle_text_el(next(ids), cbox.cx, cbox.cy + fs * 0.35, main_disp, fs, ids, bold=False))
        else:
            bx0, by0, bx1, by1 = u.mol.bbox()
            fx = cbox.cx - (bx0 + bx1) / 2.0
            fy = cbox.cy - (by0 + by1) / 2.0
            parts.append(_fragment(u.mol, fx, fy, ids, fs, native_labels))
            drawn_units.append(u)

        for lx, ly, just, text, size, bold, _ in solved.node_outer_items[i]:
            parts.append(_cycle_text_el(next(ids), lx + ox, ly + oy, text, size, ids, just=just, bold=bold))

    # 2. 中心两层标题（center_label + center_sublabel）
    if solved.center_lines or solved.center_sub_lines:
        h_main = len(solved.center_lines) * _line_height(fs)
        h_sub = len(solved.center_sub_lines) * _line_height(cfs)
        gap_mid = 3.0 if (solved.center_lines and solved.center_sub_lines) else 0.0
        total_h = h_main + gap_mid + h_sub
        cur_top = oy - 0.5 * total_h
        main_bold = bool(solved.center_sub_lines)
        for li, ln in enumerate(solved.center_lines):
            y_line = cur_top + (li + 0.5) * _line_height(fs) + fs * 0.35
            parts.append(_cycle_text_el(next(ids), ox, y_line, ln, fs, ids, bold=main_bold))
        cur_top += h_main + gap_mid
        for li, ln in enumerate(solved.center_sub_lines):
            y_line = cur_top + (li + 0.5) * _line_height(cfs) + cfs * 0.35
            parts.append(_cycle_text_el(next(ids), ox, y_line, ln, cfs, ids, bold=False))

    # 3. 环上主弧形箭头（已按节点级 Trim Angle 裁剪）
    for i, edge in enumerate(solved.edges):
        a_start, sweep = solved.arc_spans[i]
        parts.extend(_curved_arrow_el(ox, oy, solved.radius, a_start, sweep, edge.arrow_type, ids))

    # 4. 边外切支路箭头、支路物种与沿弧步骤机理标注
    for meta in solved.branch_meta:
        if meta["has_arc"]:
            parts.extend(
                _curved_arrow_el(
                    meta["cbx"] + ox,
                    meta["cby"] + oy,
                    solved.r_b,
                    meta["b_start"],
                    meta["b_sweep"],
                    "single",
                    ids,
                )
            )
        for br, bx, by, bjust in meta["in_positions"] + meta["out_positions"]:
            abx, aby = bx + ox, by + oy
            if br.units:
                _emit_units_row(br.units, abx, aby, fs, cfs, ids, native_labels, parts, drawn_units)
            elif br.text:
                parts.append(
                    _cycle_text_el(next(ids), abx, aby, _format_chem_label(br.text), cfs, ids, just=bjust)
                )

        if meta["edge_label_pos"] is not None:
            lx, ly, just, elines = meta["edge_label_pos"]
            line_h = _line_height(cfs)
            start_ly = (ly + oy) - 0.5 * (len(elines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(elines):
                parts.append(_cycle_text_el(next(ids), lx + ox, start_ly + li * line_h, ln, cfs, ids, just=just))

    # 5. 环外静息态/失活/预催化剂活化分支（箭头、旁侧试剂、末端物种与标注）
    shifted_off_cycle_boxes: list[Rect] = []
    for ocm in solved.off_cycle_meta:
        oc: OffCycleBranchSpec = ocm["spec"]
        oc_arrow_t = normalize_arrow_type(oc.arrow_type)
        # 预催化剂单向活化：箭头由环外预催化剂指向环上活性催化剂节点
        if oc.kind == "precatalyst" and oc_arrow_t == "single":
            ax0, ay0 = ocm["hx"] + ox, ocm["hy"] + oy
            ax1, ay1 = ocm["tx"] + ox, ocm["ty"] + oy
        else:
            ax0, ay0 = ocm["tx"] + ox, ocm["ty"] + oy
            ax1, ay1 = ocm["hx"] + ox, ocm["hy"] + oy
        parts.extend(_straight_arrow_el(ax0, ay0, ax1, ay1, oc_arrow_t, ids))
        if ocm["reag_pos"] is not None:
            rx, ry, rjust, rlines = ocm["reag_pos"]
            line_h = _line_height(cfs)
            start_ry = (ry + oy) - 0.5 * (len(rlines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(rlines):
                parts.append(_cycle_text_el(next(ids), rx + ox, start_ry + li * line_h, ln, cfs, ids, just=rjust))

        oc_box = ocm["oc_box"].moved(ox, oy)
        shifted_off_cycle_boxes.append(oc_box)
        lbl_lines: list[str] = ocm["lbl_lines"]
        sub_lines: list[str] = ocm["sub_lines"]

        if oc.units:
            sp_h: float = ocm["sp_h"]
            sp_cy = oc_box.top + 0.5 * sp_h
            _emit_units_row(oc.units, oc_box.cx, sp_cy, fs, cfs, ids, native_labels, parts, drawn_units)
            cur_y = oc_box.top + sp_h + 4.0
            for ln in lbl_lines:
                parts.append(
                    _cycle_text_el(next(ids), oc_box.cx, cur_y + cfs * 0.85, ln, cfs, ids, bold=(oc.kind == "deactivation"))
                )
                cur_y += _line_height(cfs)
            if sub_lines:
                cur_y += 2.0
                for ln in sub_lines:
                    parts.append(_cycle_text_el(next(ids), oc_box.cx, cur_y + cfs * 0.85, ln, cfs, ids, bold=False))
                    cur_y += _line_height(cfs)
        else:
            lbl_h = len(lbl_lines) * _line_height(fs)
            sub_h = len(sub_lines) * _line_height(cfs)
            gap_mid = 3.0 if (lbl_lines and sub_lines) else 0.0
            cur_y = oc_box.cy - 0.5 * (lbl_h + gap_mid + sub_h)
            for li, ln in enumerate(lbl_lines):
                parts.append(
                    _cycle_text_el(
                        next(ids),
                        oc_box.cx,
                        cur_y + (li + 0.5) * _line_height(fs) + fs * 0.35,
                        ln,
                        fs,
                        ids,
                        bold=False,
                    )
                )
            cur_y += lbl_h + gap_mid
            for li, ln in enumerate(sub_lines):
                parts.append(
                    _cycle_text_el(
                        next(ids),
                        oc_box.cx,
                        cur_y + (li + 0.5) * _line_height(cfs) + cfs * 0.35,
                        ln,
                        cfs,
                        ids,
                        bold=False,
                    )
                )

    return shifted_node_boxes, shifted_off_cycle_boxes


# ------------------------------------------------------------ 双循环桥接规划与发射

def _bridge_effective_spec(
    br: CycleBridgeSpec,
    loop_node_keys: set[str],
) -> tuple[list[Unit], bool, str, str]:
    """解析桥接实际物种、是否渲染中央物种盒、有效标签与耦合模式（去重已在子环节点出现的同名占位物种）。"""
    cmode = normalize_bridge_coupling_mode(br.coupling_mode, raw_kind=br.kind, label=br.label)
    eff_units: list[Unit] = []
    dropped_dup = False
    for u in br.units:
        if u.is_placeholder:
            uk = _norm_species_key(u.name or u.query)
            if uk and uk in loop_node_keys:
                dropped_dup = True
                continue
        eff_units.append(u)

    eff_label = _normalize_cycle_text(br.label)
    has_center_box = bool(eff_units)
    if br.kind == "shared_node" and not eff_units:
        lk = _norm_species_key(eff_label)
        if lk and lk in loop_node_keys:
            dropped_dup = True
            has_center_box = False
            eff_label = "Transmetallation" if cmode == "group_exchange" else ""
        else:
            has_center_box = True

    if dropped_dup and not eff_units:
        lk = _norm_species_key(eff_label)
        if not eff_label or (lk and lk in loop_node_keys):
            eff_label = "Transmetallation" if cmode == "group_exchange" else eff_label
    return eff_units, has_center_box, eff_label, cmode


def _push_past_band_obstacles(
    ax: float,
    ay: float,
    facing_x: float,
    loop: _SolvedLoop,
    ox: float,
    oy: float,
    *,
    cfs: float = 8.5,
    skip_node_idx: int | None = None,
    skip_edge_idx: int | None = None,
    band_y_min: float | None = None,
    band_y_max: float | None = None,
) -> float:
    """仅当源/目标环内在桥接纵向带内确有阻挡盒时，将锚点推出该阻挡外缘 7~9.5 pt（绝不被无关纵向区域的 local_bounds 推停在半空）。"""
    y_lo = (ay - 5.0) if band_y_min is None else band_y_min
    y_hi = (ay + 5.0) if band_y_max is None else band_y_max
    obs_rects: list[Rect] = []
    for idx_n, cb in enumerate(loop.core_boxes):
        if idx_n != skip_node_idx:
            obs_rects.append(cb.moved(ox, oy))
    for idx_n, nrs in enumerate(loop.node_outer_by_node):
        if idx_n != skip_node_idx:
            for nr in nrs:
                obs_rects.append(nr.moved(ox, oy))
    for oc in loop.off_cycle_boxes:
        obs_rects.append(oc.moved(ox, oy))
    for idx_e, meta in enumerate(loop.branch_meta):
        if idx_e == skip_edge_idx:
            continue
        if meta["edge_label_pos"] is not None:
            lx, ly, just, elines = meta["edge_label_pos"]
            obs_rects.append(_multiline_rect(lx + ox, ly + oy, elines, cfs, just))
    for r in obs_rects:
        if r.bottom >= y_lo and r.top <= y_hi:
            if facing_x > 0 and r.right + 7.5 > ax and r.left > ox - 10.0:
                ax = max(ax, r.right + 7.5)
            elif facing_x < 0 and r.left - 7.5 < ax and r.right < ox + 10.0:
                ax = min(ax, r.left - 7.5)
    for oc in loop.off_cycle_boxes:
        r = oc.moved(ox, oy)
        if r.bottom >= y_lo - 3.0 and r.top <= y_hi + 3.0:
            if facing_x > 0 and r.right + 9.5 > ax and r.left > ox - 10.0:
                ax = max(ax, r.right + 9.5)
            elif facing_x < 0 and r.left - 9.5 < ax and r.right < ox + 10.0:
                ax = min(ax, r.left - 9.5)
    return ax


def _bridge_anchor_point(
    loop: _SolvedLoop,
    ox: float,
    oy: float,
    *,
    facing_x: float,
    node_idx: int | None,
    edge_idx: int | None,
    cfs: float = 8.5,
) -> tuple[float, float, bool]:
    """计算桥接在某子环上的紧贴安全起/止锚点，返回 (ax, ay, is_facing_flank)。"""
    bounds = loop.local_bounds.moved(ox, oy)

    if node_idx is not None and 0 <= node_idx < len(loop.core_boxes):
        clearance = 9.0
        nb = loop.core_boxes[node_idx].moved(ox, oy)
        anchor_box = nb
        for nr in loop.node_outer_by_node[node_idx]:
            snr = nr.moved(ox, oy)
            if (facing_x > 0 and snr.right > nb.right) or (facing_x < 0 and snr.left < nb.left):
                anchor_box = anchor_box.union(snr)
        ax = (anchor_box.right + clearance) if facing_x > 0 else (anchor_box.left - clearance)
        ay = nb.cy
        cos_face = math.cos(loop.angles[node_idx]) * facing_x
        if cos_face < -0.45:
            ax = (bounds.right + 9.0) if facing_x > 0 else (bounds.left - 9.0)
            return ax, ay, False
        if cos_face < 0.25:
            return ax, ay, False
        ax = _push_past_band_obstacles(ax, ay, facing_x, loop, ox, oy, cfs=cfs, skip_node_idx=node_idx)
        return ax, ay, True

    if edge_idx is not None and 0 <= edge_idx < len(loop.arc_spans):
        clearance = 8.0
        a_start, sweep = loop.arc_spans[edge_idx]
        mid_ang = a_start + 0.5 * sweep
        mx = ox + loop.radius * math.cos(mid_ang)
        my = oy + loop.radius * math.sin(mid_ang)
        ax = mx + facing_x * clearance
        cos_face = math.cos(mid_ang) * facing_x
        if cos_face < 0.15:
            ax = (bounds.right + 8.0) if facing_x > 0 else (bounds.left - 8.0)
            return ax, my, False
        edge_meta = loop.branch_meta[edge_idx]
        if edge_meta["edge_label_pos"] is not None:
            lx, ly, just, elines = edge_meta["edge_label_pos"]
            er = _multiline_rect(lx + ox, ly + oy, elines, cfs, just)
            # 若步名在弧段外侧且与中点同高，优先沿弧切线微偏以紧贴弧线，避免被推出太远
            if er.top - 5.0 <= my <= er.bottom + 5.0 and (
                (facing_x > 0 and er.right > mx) or (facing_x < 0 and er.left < mx)
            ):
                shifted_ok = False
                for delta_f in (0.18, -0.18, 0.28, -0.28):
                    cand_ang = a_start + (0.5 + delta_f) * sweep
                    if math.cos(cand_ang) * facing_x < 0.20:
                        continue
                    cmx = ox + loop.radius * math.cos(cand_ang)
                    cmy = oy + loop.radius * math.sin(cand_ang)
                    if not (er.top - 5.0 <= cmy <= er.bottom + 5.0):
                        ax = cmx + facing_x * clearance
                        my = cmy
                        shifted_ok = True
                        break
                if not shifted_ok:
                    ax = max(ax, er.right + 7.0) if facing_x > 0 else min(ax, er.left - 7.0)
        ax = _push_past_band_obstacles(ax, my, facing_x, loop, ox, oy, cfs=cfs, skip_edge_idx=edge_idx)
        return ax, my, True

    # 自动选择最面向桥接通道的边
    best_edge = max(
        range(len(loop.arc_spans)),
        key=lambda idx: math.cos(loop.arc_spans[idx][0] + 0.5 * loop.arc_spans[idx][1]) * facing_x,
    )
    a_start, sweep = loop.arc_spans[best_edge]
    mid_ang = a_start + 0.5 * sweep
    mx = ox + loop.radius * math.cos(mid_ang)
    my = oy + loop.radius * math.sin(mid_ang)
    ax = mx + facing_x * 8.0
    ax = _push_past_band_obstacles(ax, my, facing_x, loop, ox, oy, cfs=cfs, skip_edge_idx=best_edge)
    return ax, my, True


def _plan_dual_bridges(
    bridges: list[CycleBridgeSpec],
    solved_loops: list[_SolvedLoop],
    offsets: list[tuple[float, float]],
    channel_left: float,
    channel_right: float,
    fs: float,
    cfs: float,
    loop_node_keys: set[str] | None = None,
) -> list[dict]:
    """规划双循环间的全部桥接几何：区分电子转移与基团交换耦合、多桥外侧分置 + 精确包围盒/箭杆迭代避碰。"""
    if not bridges:
        return []

    node_keys = loop_node_keys or set()
    channel_cx = 0.5 * (channel_left + channel_right)
    left_arc_r = offsets[0][0] + solved_loops[0].radius
    right_arc_l = offsets[1][0] - solved_loops[1].radius
    arc_corridor_cx = 0.5 * (left_arc_r + right_arc_l)
    loop_obstacles: list[Rect] = []
    loop_main_arcs: list[list[tuple[float, float]]] = []
    for sl, (lox, loy) in zip(solved_loops, offsets):
        for cb in sl.core_boxes:
            loop_obstacles.append(cb.moved(lox, loy))
        for nr in sl.node_outer_rects:
            loop_obstacles.append(nr.moved(lox, loy))
        for oc in sl.off_cycle_boxes:
            loop_obstacles.append(oc.moved(lox, loy))
        for mpts in sl.main_arc_pts_list:
            loop_main_arcs.append([(px + lox, py + loy) for px, py in mpts])

    plans: list[dict] = []

    for br in bridges:
        fc = br.from_cycle
        tc = br.to_cycle
        eff_units, has_center_box, eff_label, cmode = _bridge_effective_spec(br, node_keys)
        sx, sy, s_flank = _bridge_anchor_point(
            solved_loops[fc],
            offsets[fc][0],
            offsets[fc][1],
            facing_x=(1.0 if fc == 0 else -1.0),
            node_idx=br.from_node,
            edge_idx=br.from_edge,
            cfs=cfs,
        )
        ex, ey, e_flank = _bridge_anchor_point(
            solved_loops[tc],
            offsets[tc][0],
            offsets[tc][1],
            facing_x=(1.0 if tc == 0 else -1.0),
            node_idx=br.to_node,
            edge_idx=br.to_edge,
            cfs=cfs,
        )
        # 面向通道的弧段/节点锚点紧贴其外缘 8~10 pt，仅避开该桥接所在纵向带 [min(sy, ey)-18, max(sy, ey)+18] 内的实际障碍物；
        # 仅当锚点背向通道（flank=False）或桥接含中央物种盒时才使用全局通道边界，彻底消除箭尖被无关区域的 local_bounds 推停在半空。
        band_y_lo = min(sy, ey) - 18.0
        band_y_hi = max(sy, ey) + 18.0
        if s_flank and not has_center_box:
            sx = _push_past_band_obstacles(
                sx,
                sy,
                (1.0 if fc == 0 else -1.0),
                solved_loops[fc],
                offsets[fc][0],
                offsets[fc][1],
                cfs=cfs,
                skip_node_idx=br.from_node,
                skip_edge_idx=br.from_edge,
                band_y_min=band_y_lo,
                band_y_max=band_y_hi,
            )
        if e_flank and not has_center_box:
            ex = _push_past_band_obstacles(
                ex,
                ey,
                (1.0 if tc == 0 else -1.0),
                solved_loops[tc],
                offsets[tc][0],
                offsets[tc][1],
                cfs=cfs,
                skip_node_idx=br.to_node,
                skip_edge_idx=br.to_edge,
                band_y_min=band_y_lo,
                band_y_max=band_y_hi,
            )
        if fc == 0 and tc == 1:
            if not s_flank or has_center_box:
                sx = max(sx, channel_left - 4.0) if s_flank else max(sx, channel_left + 3.5)
            if not e_flank or has_center_box:
                ex = min(ex, channel_right + 4.0) if e_flank else min(ex, channel_right - 3.5)
            if ex - sx < 24.0:
                mid_x = 0.5 * (sx + ex)
                sx, ex = max(channel_left - 4.0, mid_x - 14.0), min(channel_right + 4.0, mid_x + 14.0)
        elif fc == 1 and tc == 0:
            if not s_flank or has_center_box:
                sx = min(sx, channel_right + 4.0) if s_flank else min(sx, channel_right - 3.5)
            if not e_flank or has_center_box:
                ex = max(ex, channel_left - 4.0) if e_flank else max(ex, channel_left + 3.5)
            if sx - ex < 24.0:
                mid_x = 0.5 * (sx + ex)
                sx, ex = min(channel_right + 4.0, mid_x + 14.0), max(channel_left - 4.0, mid_x - 14.0)

        bridge_wrap_max = (
            max(48.0, min(72.0, (right_arc_l - left_arc_r) - 18.0))
            if cmode == "group_exchange"
            else max(78.0, channel_right - channel_left - 8.0)
        )
        lbl_lines = _wrap_cycle_text(_clean_cycle_meta_label(eff_label), cfs, bridge_wrap_max) if eff_label else []
        reag_lines = [_normalize_cycle_text(r) for r in br.reagents if r]
        is_antiparallel = (not has_center_box) and (cmode == "group_exchange") and bool(reag_lines)
        sp_w = sp_h = 0.0
        if eff_units:
            sp_w, sp_h, _ = _units_row_size(eff_units, fs, cfs)
        elif has_center_box and eff_label:
            sp_w = max(40.0, max((text_width(ln, fs) for ln in lbl_lines), default=36.0) + 12.0)
            sp_h = max(fs + 10.0, len(lbl_lines) * _line_height(fs) + 6.0)

        plans.append(
            {
                "spec": br,
                "eff_units": eff_units,
                "has_center_box": has_center_box,
                "is_antiparallel": is_antiparallel,
                "coupling_mode": cmode,
                "sx": sx,
                "sy": sy,
                "ex": ex,
                "ey": ey,
                "mid_y": 0.5 * (sy + ey),
                "channel_cx": channel_cx,
                "bow": 0.0,
                "lbl_lines": lbl_lines,
                "reag_lines": reag_lines,
                "sp_w": sp_w,
                "sp_h": sp_h,
                "text_side": "split",
            }
        )

    order = sorted(range(len(plans)), key=lambda i: (plans[i]["mid_y"], plans[i]["spec"].from_cycle))

    # 1. 多桥初始分离（按中点 y 从上到下排序；同高纯箭头双桥上下分弯）
    if len(plans) >= 2:
        min_sep = 34.0
        for pi in order:
            if plans[pi]["sp_h"] > 0:
                min_sep = max(min_sep, plans[pi]["sp_h"] + 26.0)
        has_conflict = any(
            abs(plans[order[k + 1]]["mid_y"] - plans[order[k]]["mid_y"]) < min_sep
            for k in range(len(order) - 1)
        )
        if has_conflict:
            avg_y = sum(plans[i]["mid_y"] for i in order) / len(order)
            m = len(order)
            for rank, pi in enumerate(order):
                p = plans[pi]
                offset_y = (rank - 0.5 * (m - 1)) * min_sep
                target_y = avg_y + offset_y
                dy_shift = target_y - p["mid_y"]
                if abs(p["sy"] - p["ey"]) < 8.0 and not p["has_center_box"]:
                    p["sy"] += 0.35 * dy_shift
                    p["ey"] += 0.35 * dy_shift
                    p["bow"] = -14.0 if offset_y < 0 else 14.0
                    p["mid_y"] = 0.5 * (p["sy"] + p["ey"]) + p["bow"]
                else:
                    p["sy"] += dy_shift
                    p["ey"] += dy_shift
                    p["mid_y"] = target_y

        # 出版级外侧分置策略：最上方纯文本桥将 label+reagents 全放上方外侧，最下方纯文本桥全放下方外侧
        for rank, pi in enumerate(order):
            if plans[pi]["has_center_box"]:
                plans[pi]["text_side"] = "split"
            elif rank == 0:
                plans[pi]["text_side"] = "above"
            elif rank == len(order) - 1:
                plans[pi]["text_side"] = "below"
            else:
                plans[pi]["text_side"] = "split"

    def _compute_plan_geometry(p: dict) -> None:
        br: CycleBridgeSpec = p["spec"]
        boxes: list[Rect] = []
        sx, sy, ex, ey = p["sx"], p["sy"], p["ex"], p["ey"]
        cx = p["channel_cx"]
        sp_w, sp_h = p["sp_w"], p["sp_h"]
        lbl_lines = p["lbl_lines"]
        reag_lines = p["reag_lines"]
        line_h = _line_height(cfs)

        p["above_pos"] = None
        p["below_pos"] = None
        p["above_rect"] = None
        p["below_rect"] = None
        p["species_box"] = None
        arrow_polylines: list[list[tuple[float, float]]] = []

        if p["has_center_box"]:
            my = 0.5 * (sy + ey)
            p["mid_y"] = my
            sp_box = Rect(cx - sp_w / 2.0, my - sp_h / 2.0, cx + sp_w / 2.0, my + sp_h / 2.0)
            p["species_box"] = sp_box
            boxes.append(sp_box)
            left_x = min(sx, ex)
            right_x = max(sx, ex)
            left_y = sy if sx <= ex else ey
            right_y = ey if sx <= ex else sy
            seg1_end_x = max(left_x + 10.0, sp_box.left - 7.5)
            seg2_start_x = min(right_x - 10.0, sp_box.right + 7.5)
            if br.from_cycle == 0:
                p["segments"] = [
                    (left_x, left_y, seg1_end_x, my),
                    (seg2_start_x, my, right_x, right_y),
                ]
            else:
                p["segments"] = [
                    (right_x, right_y, seg2_start_x, my),
                    (seg1_end_x, my, left_x, left_y),
                ]
            for x0, y0, x1, y1 in p["segments"]:
                boxes.append(Rect(min(x0, x1) - 4.0, min(y0, y1) - 4.0, max(x0, x1) + 4.0, max(y0, y1) + 4.0))
                arrow_polylines.append(_seg_sample_points(x0, y0, x1, y1, steps=24))

            above_lines = lbl_lines if (p["eff_units"] or br.kind != "shared_node") else []
            below_lines = reag_lines
            if above_lines:
                ah = len(above_lines) * line_h
                ay = sp_box.top - 8.5 - 0.5 * ah
                arect = _multiline_rect(cx, ay, above_lines, cfs, "Center")
                for _ in range(8):
                    if _rect_clears_polylines(arect, arrow_polylines, pad=6.0) and not any(
                        _rects_overlap(arect, ob, pad=4.0) for ob in loop_obstacles
                    ):
                        break
                    ay -= 5.0
                    arect = _multiline_rect(cx, ay, above_lines, cfs, "Center")
                p["above_pos"] = (cx, ay, above_lines)
                p["above_rect"] = arect
                boxes.append(arect)
            if below_lines:
                bh = len(below_lines) * line_h
                by = sp_box.bottom + 8.5 + 0.5 * bh
                brect = _multiline_rect(cx, by, below_lines, cfs, "Center")
                for _ in range(8):
                    if _rect_clears_polylines(brect, arrow_polylines, pad=6.0) and not any(
                        _rects_overlap(brect, ob, pad=4.0) for ob in loop_obstacles
                    ):
                        break
                    by += 5.0
                    brect = _multiline_rect(cx, by, below_lines, cfs, "Center")
                p["below_pos"] = (cx, by, below_lines)
                p["below_rect"] = brect
                boxes.append(brect)
        elif p.get("is_antiparallel"):
            # 双电子基团交换/金属转移双向返回物种：生成上下反向平行箭头（上箭 from_cycle -> to_cycle，下箭 to_cycle -> from_cycle）
            oy0 = offsets[0][1]
            oy1 = offsets[1][1]
            r0 = solved_loops[0].radius
            r1 = solved_loops[1].radius
            ox0 = offsets[0][0]
            ox1 = offsets[1][0]
            y_lim = 0.55 * min(r0, r1)
            mid_y = max(oy0 - y_lim, min(oy0 + y_lim, 0.5 * (sy + ey)))
            y_top = mid_y - 7.0
            y_bot = mid_y + 7.0
            p["mid_y"] = mid_y

            def _flank_x_pair(yk: float) -> tuple[float, float]:
                l_arc = ox0 + math.sqrt(max(0.0, r0 * r0 - (yk - oy0) ** 2))
                r_arc = ox1 - math.sqrt(max(0.0, r1 * r1 - (yk - oy1) ** 2))
                lx_k = _push_past_band_obstacles(
                    l_arc + 9.0,
                    yk,
                    1.0,
                    solved_loops[0],
                    ox0,
                    oy0,
                    cfs=cfs,
                    skip_edge_idx=(br.from_edge if br.from_cycle == 0 else br.to_edge),
                    band_y_min=yk - 5.0,
                    band_y_max=yk + 5.0,
                )
                rx_k = _push_past_band_obstacles(
                    r_arc - 9.0,
                    yk,
                    -1.0,
                    solved_loops[1],
                    ox1,
                    oy1,
                    cfs=cfs,
                    skip_edge_idx=(br.from_edge if br.from_cycle == 1 else br.to_edge),
                    band_y_min=yk - 5.0,
                    band_y_max=yk + 5.0,
                )
                return lx_k, rx_k

            lx_top, rx_top = _flank_x_pair(y_top)
            lx_bot, rx_bot = _flank_x_pair(y_bot)
            lx = max(lx_top, lx_bot)
            rx = min(rx_top, rx_bot)
            if rx - lx < 28.0:
                mid_x = arc_corridor_cx
                half_s = max(14.0, 0.5 * (right_arc_l - left_arc_r) - 9.0)
                lx = mid_x - half_s
                rx = mid_x + half_s

            if br.from_cycle == 1:
                # Cu(右) -> Pd(左) 在上（←）；Pd(左) -> Cu(右) 在下（→）
                p["segments"] = [
                    (rx, y_top, lx, y_top),
                    (lx, y_bot, rx, y_bot),
                ]
            else:
                # 左 -> 右 在上（→）；右 -> 左 在下（←）
                p["segments"] = [
                    (lx, y_top, rx, y_top),
                    (rx, y_bot, lx, y_bot),
                ]

            for x0, y0, x1, y1 in p["segments"]:
                boxes.append(Rect(min(x0, x1) - 4.0, min(y0, y1) - 4.0, max(x0, x1) + 4.0, max(y0, y1) + 4.0))
                arrow_polylines.append(_seg_sample_points(x0, y0, x1, y1, steps=24))

            max_tw = max((text_width(ln, cfs) for ln in lbl_lines + reag_lines), default=0.0)
            tx_cx = 0.5 * (lx + rx)
            if right_arc_l - left_arc_r >= max_tw + 16.0:
                tx_cx = max(left_arc_r + 0.5 * max_tw + 8.0, min(right_arc_l - 0.5 * max_tw - 8.0, tx_cx))
            else:
                tx_cx = arc_corridor_cx

            lh = len(lbl_lines) * line_h
            rh = len(reag_lines) * line_h
            if lbl_lines:
                ly = y_top - 8.5 - 0.5 * lh
                lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                for _ in range(10):
                    if (
                        _rect_clears_polylines(lrect, arrow_polylines, pad=6.0)
                        and _rect_clears_polylines(lrect, loop_main_arcs, pad=8.0)
                        and not any(_rects_overlap(lrect, ob, pad=4.0) for ob in loop_obstacles)
                    ):
                        break
                    ly -= 4.0
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                p["above_pos"] = (tx_cx, ly, lbl_lines)
                p["above_rect"] = lrect
                boxes.append(lrect)
            if reag_lines:
                ry = y_bot + 8.5 + 0.5 * rh
                rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                for _ in range(10):
                    if (
                        _rect_clears_polylines(rrect, arrow_polylines, pad=6.0)
                        and _rect_clears_polylines(rrect, loop_main_arcs, pad=8.0)
                        and not any(_rects_overlap(rrect, ob, pad=4.0) for ob in loop_obstacles)
                    ):
                        break
                    ry += 4.0
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                p["below_pos"] = (tx_cx, ry, reag_lines)
                p["below_rect"] = rrect
                boxes.append(rrect)
        else:
            p["segments"] = [(sx, sy, ex, ey)]
            bow = p["bow"]
            arc_pts = _bowed_bridge_sample_points(sx, sy, ex, ey, bow, steps=24)
            arrow_polylines.append(arc_pts)
            xs_a = [pt[0] for pt in arc_pts]
            ys_a = [pt[1] for pt in arc_pts]
            boxes.append(Rect(min(xs_a) - 4.0, min(ys_a) - 4.5, max(xs_a) + 4.0, max(ys_a) + 4.5))

            mx = 0.5 * (sx + ex)
            arc_my = 0.5 * (sy + ey) + bow
            p["mid_y"] = arc_my

            max_tw = max((text_width(ln, cfs) for ln in lbl_lines + reag_lines), default=0.0)
            # 优先将纯箭头桥接文本居中于真实箭杆中点 mx，同时保证距左右两环主弧留出清晰净空
            span_l = min(sx, ex)
            span_r = max(sx, ex)
            if span_r - span_l > max_tw + 14.0:
                tx_cx = max(span_l + 0.5 * max_tw + 7.0, min(span_r - 0.5 * max_tw - 7.0, mx))
            elif channel_right - channel_left > max_tw + 12.0:
                tx_cx = max(channel_left + 0.5 * max_tw + 6.0, min(channel_right - 0.5 * max_tw - 6.0, mx))
            else:
                tx_cx = arc_corridor_cx
            if right_arc_l - left_arc_r >= max_tw + 16.0:
                tx_cx = max(left_arc_r + 0.5 * max_tw + 8.0, min(right_arc_l - 0.5 * max_tw - 8.0, tx_cx))

            band_ys = [pt[1] for pt in arc_pts if abs(pt[0] - tx_cx) <= 0.5 * max_tw + 8.0]
            base_top = min(band_ys) if band_ys else arc_my
            base_bot = max(band_ys) if band_ys else arc_my

            lh = len(lbl_lines) * line_h
            rh = len(reag_lines) * line_h
            text_side = p["text_side"]
            stack_gap = 3.0
            arc_clear_pad = 8.0 if p["coupling_mode"] == "group_exchange" else 6.0

            if text_side == "above":
                ly = ry = 0.0
                if lbl_lines and reag_lines:
                    ry = base_top - 8.5 - 0.5 * rh
                    ly = ry - 0.5 * rh - stack_gap - 0.5 * lh
                elif lbl_lines:
                    ly = base_top - 8.5 - 0.5 * lh
                elif reag_lines:
                    ry = base_top - 8.5 - 0.5 * rh

                for _ in range(10):
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center") if lbl_lines else None
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center") if reag_lines else None
                    bad = False
                    for tr in (lrect, rrect):
                        if tr is not None and (
                            not _rect_clears_polylines(tr, arrow_polylines, pad=6.5)
                            or not _rect_clears_polylines(tr, loop_main_arcs, pad=arc_clear_pad)
                            or any(_rects_overlap(tr, ob, pad=4.0) for ob in loop_obstacles)
                        ):
                            bad = True
                            break
                    if not bad:
                        break
                    ly -= 4.5
                    ry -= 4.5

                if lbl_lines:
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                    p["above_pos"] = (tx_cx, ly, lbl_lines)
                    p["above_rect"] = lrect
                    boxes.append(lrect)
                if reag_lines:
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                    p["below_pos"] = (tx_cx, ry, reag_lines)
                    p["below_rect"] = rrect
                    boxes.append(rrect)

            elif text_side == "below":
                ly = ry = 0.0
                if lbl_lines and reag_lines:
                    ly = base_bot + 8.5 + 0.5 * lh
                    ry = ly + 0.5 * lh + stack_gap + 0.5 * rh
                elif lbl_lines:
                    ly = base_bot + 8.5 + 0.5 * lh
                elif reag_lines:
                    ry = base_bot + 8.5 + 0.5 * rh

                for _ in range(10):
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center") if lbl_lines else None
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center") if reag_lines else None
                    bad = False
                    for tr in (lrect, rrect):
                        if tr is not None and (
                            not _rect_clears_polylines(tr, arrow_polylines, pad=6.5)
                            or not _rect_clears_polylines(tr, loop_main_arcs, pad=arc_clear_pad)
                            or any(_rects_overlap(tr, ob, pad=4.0) for ob in loop_obstacles)
                        ):
                            bad = True
                            break
                    if not bad:
                        break
                    ly += 4.5
                    ry += 4.5

                if lbl_lines:
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                    p["above_pos"] = (tx_cx, ly, lbl_lines)
                    p["above_rect"] = lrect
                    boxes.append(lrect)
                if reag_lines:
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                    p["below_pos"] = (tx_cx, ry, reag_lines)
                    p["below_rect"] = rrect
                    boxes.append(rrect)

            else:
                if lbl_lines:
                    ly = base_top - 8.5 - 0.5 * lh
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                    for _ in range(8):
                        if (
                            _rect_clears_polylines(lrect, arrow_polylines, pad=6.5)
                            and _rect_clears_polylines(lrect, loop_main_arcs, pad=arc_clear_pad)
                            and not any(_rects_overlap(lrect, ob, pad=4.0) for ob in loop_obstacles)
                        ):
                            break
                        ly -= 4.5
                        lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                    p["above_pos"] = (tx_cx, ly, lbl_lines)
                    p["above_rect"] = lrect
                    boxes.append(lrect)
                if reag_lines:
                    ry = base_bot + 8.5 + 0.5 * rh
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                    for _ in range(8):
                        if (
                            _rect_clears_polylines(rrect, arrow_polylines, pad=6.5)
                            and _rect_clears_polylines(rrect, loop_main_arcs, pad=arc_clear_pad)
                            and not any(_rects_overlap(rrect, ob, pad=4.0) for ob in loop_obstacles)
                        ):
                            break
                        ry += 4.5
                        rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                    p["below_pos"] = (tx_cx, ry, reag_lines)
                    p["below_rect"] = rrect
                    boxes.append(rrect)

        p["arrow_polylines"] = arrow_polylines
        p["item_rects"] = [r for r in (p["above_rect"], p["below_rect"], p["species_box"]) if r is not None]
        union_box = boxes[0]
        for b in boxes[1:]:
            union_box = union_box.union(b)
        p["boxes"] = boxes
        p["union_box"] = union_box

    for p in plans:
        _compute_plan_geometry(p)

    # 2. 精确包围盒与箭杆采样点迭代防碰撞（文本/物种/箭杆两两间距 >= 8.0 pt，union_box 零重叠）
    if len(plans) >= 2:
        for _ in range(28):
            pushed = False
            for r_a in range(len(order)):
                for r_b in range(r_a + 1, len(order)):
                    pa = plans[order[r_a]]
                    pb = plans[order[r_b]]
                    conflict = False
                    if _rects_overlap(pa["union_box"], pb["union_box"], pad=2.0):
                        conflict = True
                    if not conflict:
                        for ra in pa["item_rects"]:
                            if any(_rects_overlap(ra, rb, pad=8.0) for rb in pb["item_rects"]):
                                conflict = True
                                break
                            if not _rect_clears_polylines(ra, pb["arrow_polylines"], pad=8.0):
                                conflict = True
                                break
                    if not conflict:
                        for rb in pb["item_rects"]:
                            if not _rect_clears_polylines(rb, pa["arrow_polylines"], pad=8.0):
                                conflict = True
                                break
                    if not conflict and not _polylines_clear_each_other(
                        pa["arrow_polylines"], pb["arrow_polylines"], min_dist=10.0
                    ):
                        conflict = True

                    if conflict:
                        if abs(pa["bow"]) >= 2.0 and abs(pb["bow"]) >= 2.0 and abs(pa["bow"]) < 24.0:
                            pa["bow"] -= 2.5
                            pb["bow"] += 2.5
                            pa["sy"] -= 3.5
                            pa["ey"] -= 3.5
                            pb["sy"] += 3.5
                            pb["ey"] += 3.5
                        else:
                            pa["sy"] -= 6.0
                            pa["ey"] -= 6.0
                            pb["sy"] += 6.0
                            pb["ey"] += 6.0
                        _compute_plan_geometry(pa)
                        _compute_plan_geometry(pb)
                        pushed = True
            if not pushed:
                break

    return plans


def _emit_dual_bridges(
    bridge_plans: list[dict],
    dx: float,
    dy: float,
    fs: float,
    cfs: float,
    ids,
    native_labels: bool,
    parts: list[str],
    drawn_units: list[Unit],
) -> list[Rect]:
    """发射双循环间的桥接箭头、公共中间体/传递物种及标注，返回 shifted bridge_boxes。"""
    shifted_boxes: list[Rect] = []
    for p in bridge_plans:
        br: CycleBridgeSpec = p["spec"]
        arrow_t = normalize_arrow_type(br.arrow_type)
        shifted_boxes.append(p["union_box"].moved(dx, dy))

        if p["has_center_box"]:
            for x0, y0, x1, y1 in p["segments"]:
                parts.extend(_straight_arrow_el(x0 + dx, y0 + dy, x1 + dx, y1 + dy, arrow_t, ids))
            sp_box: Rect = p["species_box"].moved(dx, dy)
            if p["eff_units"]:
                _emit_units_row(p["eff_units"], sp_box.cx, sp_box.cy, fs, cfs, ids, native_labels, parts, drawn_units)
            elif p["lbl_lines"]:
                line_h = _line_height(fs)
                start_y = sp_box.cy - 0.5 * (len(p["lbl_lines"]) - 1) * line_h + fs * 0.35
                for li, ln in enumerate(p["lbl_lines"]):
                    parts.append(_cycle_text_el(next(ids), sp_box.cx, start_y + li * line_h, ln, fs, ids, bold=False))
        elif p.get("is_antiparallel"):
            for x0, y0, x1, y1 in p["segments"]:
                parts.extend(_straight_arrow_el(x0 + dx, y0 + dy, x1 + dx, y1 + dy, "single", ids))
        else:
            x0, y0, x1, y1 = p["segments"][0]
            arr_xml, _, _ = _bowed_bridge_arrow_el(x0 + dx, y0 + dy, x1 + dx, y1 + dy, p["bow"], arrow_t, ids)
            parts.extend(arr_xml)

        if p["above_pos"] is not None:
            ax, ay, lines = p["above_pos"]
            line_h = _line_height(cfs)
            start_y = (ay + dy) - 0.5 * (len(lines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(lines):
                parts.append(_cycle_text_el(next(ids), ax + dx, start_y + li * line_h, ln, cfs, ids, bold=True))

        if p["below_pos"] is not None:
            bx, by, lines = p["below_pos"]
            line_h = _line_height(cfs)
            start_y = (by + dy) - 0.5 * (len(lines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(lines):
                parts.append(_cycle_text_el(next(ids), bx + dx, start_y + li * line_h, ln, cfs, ids, bold=False))

    return shifted_boxes


def _scale_cycle_group_xml(
    group_xml: str,
    ax0: float,
    ay0: float,
    scale: float,
    *,
    shift_x: float = 0.0,
    min_font_size: float = 6.5,
) -> tuple[str, Rect | None]:
    """以 (ax0, ay0) 为锚点对 cycle_block 顶层 <group> 执行温和等比缩放，同步缩放 fragment/arrow/t 坐标与字号。"""
    grp = ET.fromstring(group_xml)

    def _sx(x: float) -> float:
        return ax0 + (x - ax0) * scale + shift_x

    def _sy(y: float) -> float:
        return ay0 + (y - ay0) * scale

    def _parse_f(raw: str | None, need: int) -> list[float] | None:
        if not raw:
            return None
        try:
            vals = [float(v) for v in raw.split()]
            return vals if len(vals) >= need else None
        except ValueError:
            return None

    def _scale_bb_attr(el: ET.Element) -> Rect | None:
        bb = _parse_f(el.get("BoundingBox"), 4)
        if not bb:
            return None
        nx0, ny0, nx1, ny1 = _sx(bb[0]), _sy(bb[1]), _sx(bb[2]), _sy(bb[3])
        r = Rect(min(nx0, nx1), min(ny0, ny1), max(nx0, nx1), max(ny0, ny1))
        el.set("BoundingBox", f"{_fmt(r.left)} {_fmt(r.top)} {_fmt(r.right)} {_fmt(r.bottom)}")
        return r

    def _scale_frag(frag: ET.Element) -> Rect | None:
        for n in frag.findall("n"):
            p = _parse_f(n.get("p"), 2)
            if p:
                nx, ny = _sx(p[0]), _sy(p[1])
                dx_a, dy_a = nx - p[0], ny - p[1]
                n.set("p", f"{_fmt(nx)} {_fmt(ny)}")
                for t in n.findall("t"):
                    tp = _parse_f(t.get("p"), 2)
                    if tp:
                        t.set("p", f"{_fmt(tp[0] + dx_a)} {_fmt(tp[1] + dy_a)}")
                    tbb = _parse_f(t.get("BoundingBox"), 4)
                    if tbb:
                        t.set(
                            "BoundingBox",
                            f"{_fmt(tbb[0] + dx_a)} {_fmt(tbb[1] + dy_a)} "
                            f"{_fmt(tbb[2] + dx_a)} {_fmt(tbb[3] + dy_a)}",
                        )
                    for s_el in t.findall("s"):
                        sz_vals = _parse_f(s_el.get("size"), 1)
                        if sz_vals:
                            nsz = max(min_font_size, round(sz_vals[0] * scale, 2))
                            s_el.set("size", f"{nsz:g}")
            for sub_frag in n.findall("fragment"):
                _scale_frag(sub_frag)
        return _scale_bb_attr(frag)

    def _scale_container(container: ET.Element) -> Rect | None:
        union_bb: Rect | None = None
        for child in container:
            cbb: Rect | None = None
            if child.tag == "fragment":
                cbb = _scale_frag(child)
            elif child.tag == "arrow":
                for attr in ("Head3D", "Tail3D", "Center3D", "MajorAxisEnd3D", "MinorAxisEnd3D"):
                    raw_attr = child.get(attr)
                    coords = _parse_f(raw_attr, 2)
                    if coords and raw_attr is not None:
                        rest = raw_attr.split()[2:]
                        tail = (" " + " ".join(rest)) if rest else ""
                        child.set(attr, f"{_fmt(_sx(coords[0]))} {_fmt(_sy(coords[1]))}{tail}")
                cbb = _scale_bb_attr(child)
            elif child.tag == "t":
                tp = _parse_f(child.get("p"), 2)
                new_px = new_py = 0.0
                if tp:
                    new_px, new_py = _sx(tp[0]), _sy(tp[1])
                    child.set("p", f"{_fmt(new_px)} {_fmt(new_py)}")
                max_new_sz = min_font_size
                clamped = False
                for s_el in child.findall("s"):
                    sz_vals = _parse_f(s_el.get("size"), 1)
                    if sz_vals:
                        raw_sz = sz_vals[0] * scale
                        nsz = max(min_font_size, round(raw_sz, 2))
                        if raw_sz < min_font_size - 0.05:
                            clamped = True
                        max_new_sz = max(max_new_sz, nsz)
                        s_el.set("size", f"{nsz:g}")
                txt = "".join(child.itertext())
                if child.get("WordWrapWidth") is not None:
                    child.set("WordWrapWidth", str(_wrap_width(txt, max_new_sz)))
                if clamped and tp:
                    just = child.get("Justification") or "Center"
                    w = max(8.0, text_width(txt, max_new_sz))
                    h = max_new_sz + 2.5 * scale
                    base_pad = 2.0 * scale
                    if just == "Left":
                        cbb = Rect(new_px, new_py - h + base_pad, new_px + w, new_py + base_pad)
                    elif just == "Right":
                        cbb = Rect(new_px - w, new_py - h + base_pad, new_px, new_py + base_pad)
                    else:
                        cbb = Rect(new_px - w / 2.0, new_py - h + base_pad, new_px + w / 2.0, new_py + base_pad)
                    child.set("BoundingBox", f"{_fmt(cbb.left)} {_fmt(cbb.top)} {_fmt(cbb.right)} {_fmt(cbb.bottom)}")
                else:
                    cbb = _scale_bb_attr(child)
            elif child.tag == "curve":
                cpts = _parse_f(child.get("CurvePoints"), 4)
                if cpts and len(cpts) % 2 == 0:
                    scaled_pts: list[str] = []
                    for k in range(0, len(cpts), 2):
                        scaled_pts.append(_fmt(_sx(cpts[k])))
                        scaled_pts.append(_fmt(_sy(cpts[k + 1])))
                    child.set("CurvePoints", " ".join(scaled_pts))
                cbb = _scale_bb_attr(child)
            elif child.tag == "graphic":
                cbb = _scale_bb_attr(child)
            elif child.tag == "group":
                cbb = _scale_container(child)
            if cbb is not None:
                union_bb = cbb if union_bb is None else union_bb.union(cbb)

        scaled_self = _scale_bb_attr(container)
        if scaled_self is not None:
            union_bb = scaled_self if union_bb is None else union_bb.union(scaled_self)
        if union_bb is not None:
            container.set(
                "BoundingBox",
                f"{_fmt(union_bb.left)} {_fmt(union_bb.top)} {_fmt(union_bb.right)} {_fmt(union_bb.bottom)}",
            )
        return union_bb

    final_bb = _scale_container(grp)
    return ET.tostring(grp, encoding="unicode"), final_bb


# ------------------------------------------------------------ 公开主入口

def plan_catalytic_cycle(
    scheme: CatalyticCycleScheme,
    *,
    page_w: float = 540.0,
    page_h: float = 720.0,
    origin_y: float = MARGIN,
    style: str | StylePreset | None = None,
    font_size: float = 10.0,
    native_labels: bool = True,
) -> CycleLayoutResult:
    """规划单/双催化循环几何排版并生成单顶层 <group>（含 ChemChat_Mech=cycle_block）的完整 CDXML。"""
    preset = style if isinstance(style, StylePreset) else get_style(style)
    fs = min(font_size, 9.0) if (scheme.is_dual and font_size >= 10.0) else font_size
    cfs = max(6.0, fs - 1.0)
    warnings: list[str] = []

    if scheme.is_dual:
        if len(scheme.cycles) != 2:
            raise ValueError(f"双催化循环仅支持 2 个子环，当前收到 {len(scheme.cycles)} 个")
        start_angs = [
            _choose_dual_loop_start_angle(scheme.cycles[0], 0, scheme.bridges),
            _choose_dual_loop_start_angle(scheme.cycles[1], 1, scheme.bridges),
        ]
        coupled_edges_by_loop: list[set[int]] = [set(), set()]
        redundant_labels_by_loop: list[dict[int, set[str]]] = [{}, {}]
        forbidden_bridge_y_signs_by_loop: list[set[int]] = [set(), set()]
        loop_node_keys: set[str] = set()
        for cyc in scheme.cycles:
            for nd in cyc.nodes:
                for raw_n in (nd.unit.name, nd.unit.query, nd.outer_label):
                    k = _norm_species_key(raw_n)
                    if k:
                        loop_node_keys.add(k)
        for br in scheme.bridges:
            _, _, eff_lbl, cmode = _bridge_effective_spec(br, loop_node_keys)
            bk = _norm_species_key(eff_lbl)
            ck = _canonical_coupling_label(eff_lbl)
            for cyc_idx, edge_idx, node_idx in (
                (br.from_cycle, br.from_edge, br.from_node),
                (br.to_cycle, br.to_edge, br.to_node),
            ):
                if not (0 <= cyc_idx < 2):
                    continue
                cyc_spec = scheme.cycles[cyc_idx]
                n_l = len(cyc_spec.nodes)
                s_dir_l = 1.0 if normalize_cycle_direction(cyc_spec.direction) == "cw" else -1.0
                step_l = (2.0 * math.pi / n_l) if n_l > 0 else 0.0
                if edge_idx is not None and 0 <= edge_idx < n_l:
                    coupled_edges_by_loop[cyc_idx].add(edge_idx)
                    if bk:
                        redundant_labels_by_loop[cyc_idx].setdefault(edge_idx, set()).add(bk)
                    if ck:
                        redundant_labels_by_loop[cyc_idx].setdefault(edge_idx, set()).add(ck)
                    if cmode == "group_exchange":
                        redundant_labels_by_loop[cyc_idx].setdefault(edge_idx, set()).add("transmetallation")
                    mid_ang = start_angs[cyc_idx] + s_dir_l * step_l * (edge_idx + 0.5)
                    sy_val = math.sin(mid_ang)
                    if sy_val < -0.15:
                        forbidden_bridge_y_signs_by_loop[cyc_idx].add(-1)
                    elif sy_val > 0.15:
                        forbidden_bridge_y_signs_by_loop[cyc_idx].add(1)
                elif node_idx is not None and 0 <= node_idx < n_l:
                    node_ang = start_angs[cyc_idx] + s_dir_l * step_l * node_idx
                    sy_val = math.sin(node_ang)
                    if sy_val < -0.15:
                        forbidden_bridge_y_signs_by_loop[cyc_idx].add(-1)
                    elif sy_val > 0.15:
                        forbidden_bridge_y_signs_by_loop[cyc_idx].add(1)
                # 金属转移/基团交换桥接：无论是否显式填 edge_idx，两环面向中央通道的内侧耦合边同义步名（转金属/金属转移/Transmetallation）一律自动去重隐藏
                if cmode == "group_exchange" and n_l > 0:
                    facing_l = 1.0 if cyc_idx == 0 else -1.0
                    for e_i in range(n_l):
                        m_ang = start_angs[cyc_idx] + s_dir_l * step_l * (e_i + 0.5)
                        if math.cos(m_ang) * facing_l > 0.20:
                            redundant_labels_by_loop[cyc_idx].setdefault(e_i, set()).add("transmetallation")
                            if ck:
                                redundant_labels_by_loop[cyc_idx].setdefault(e_i, set()).add(ck)

        def _solve_dual_pass(fs_try: float, cfs_try: float, *, tight: bool, squeeze: bool = False):
            sls = [
                _solve_single_loop(
                    scheme.cycles[0],
                    min_nodes=2,
                    fs=fs_try,
                    cfs=cfs_try,
                    forbidden_x_dir=1.0,
                    forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[0],
                    compact_dual=True,
                    tight_dual=tight,
                    squeeze_branches=squeeze,
                    start_angle_rad=start_angs[0],
                    coupled_edges=coupled_edges_by_loop[0],
                    redundant_edge_labels=redundant_labels_by_loop[0],
                ),
                _solve_single_loop(
                    scheme.cycles[1],
                    min_nodes=2,
                    fs=fs_try,
                    cfs=cfs_try,
                    forbidden_x_dir=-1.0,
                    forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[1],
                    compact_dual=True,
                    tight_dual=tight,
                    squeeze_branches=squeeze,
                    start_angle_rad=start_angs[1],
                    coupled_edges=coupled_edges_by_loop[1],
                    redundant_edge_labels=redundant_labels_by_loop[1],
                ),
            ]

            # 平衡两环视觉比例：保证 2 节点子环不大于 3+ 节点子环，且节点数相近的 3+/3+ 环比例协调
            n0, n1 = len(scheme.cycles[0].nodes), len(scheme.cycles[1].nodes)
            r0, r1 = sls[0].radius, sls[1].radius
            if n0 == 2 and n1 >= 3 and r0 > r1:
                sls[1] = _solve_single_loop(
                    scheme.cycles[1],
                    min_nodes=2,
                    fs=fs_try,
                    cfs=cfs_try,
                    forbidden_x_dir=-1.0,
                    forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[1],
                    compact_dual=True,
                    tight_dual=tight,
                    squeeze_branches=squeeze,
                    start_angle_rad=start_angs[1],
                    r_floor_override=r0,
                    coupled_edges=coupled_edges_by_loop[1],
                    redundant_edge_labels=redundant_labels_by_loop[1],
                )
            elif n1 == 2 and n0 >= 3 and r1 > r0:
                sls[0] = _solve_single_loop(
                    scheme.cycles[0],
                    min_nodes=2,
                    fs=fs_try,
                    cfs=cfs_try,
                    forbidden_x_dir=1.0,
                    forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[0],
                    compact_dual=True,
                    tight_dual=tight,
                    squeeze_branches=squeeze,
                    start_angle_rad=start_angs[0],
                    r_floor_override=r1,
                    coupled_edges=coupled_edges_by_loop[0],
                    redundant_edge_labels=redundant_labels_by_loop[0],
                )
            elif not tight and n0 >= 3 and n1 >= 3 and abs(n0 - n1) <= 1:
                if r0 < 0.85 * r1:
                    sls[0] = _solve_single_loop(
                        scheme.cycles[0],
                        min_nodes=2,
                        fs=fs_try,
                        cfs=cfs_try,
                        forbidden_x_dir=1.0,
                        forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[0],
                        compact_dual=True,
                        tight_dual=tight,
                        squeeze_branches=squeeze,
                        start_angle_rad=start_angs[0],
                        r_floor_override=0.88 * r1,
                        coupled_edges=coupled_edges_by_loop[0],
                        redundant_edge_labels=redundant_labels_by_loop[0],
                    )
                elif r1 < 0.85 * r0:
                    sls[1] = _solve_single_loop(
                        scheme.cycles[1],
                        min_nodes=2,
                        fs=fs_try,
                        cfs=cfs_try,
                        forbidden_x_dir=-1.0,
                        forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[1],
                        compact_dual=True,
                        tight_dual=tight,
                        squeeze_branches=squeeze,
                        start_angle_rad=start_angs[1],
                        r_floor_override=0.88 * r0,
                        coupled_edges=coupled_edges_by_loop[1],
                        redundant_edge_labels=redundant_labels_by_loop[1],
                    )

            # 按耦合原语区分通道宽度：基团交换/金属转移保证两环弧间净空 >= max(bridge_text_w + 32, 68) 且不因外探节点过度拉宽单页
            bridge_channel = 36.0 if tight else 46.0
            arc_gap_floor = 0.0
            has_ge_only = bool(scheme.bridges)
            for br in scheme.bridges:
                eff_units, has_center_box, eff_label, cmode = _bridge_effective_spec(br, loop_node_keys)
                txt_w = text_width(eff_label, cfs_try) if eff_label else 0.0
                reag_w = max((text_width(_normalize_cycle_text(r), cfs_try) for r in br.reagents if r), default=0.0)
                max_txt = max(txt_w, reag_w)
                sp_w = 0.0
                if eff_units:
                    sp_w, _, _ = _units_row_size(eff_units, fs_try, cfs_try)
                elif has_center_box and eff_label:
                    sp_w = max(38.0, text_width(eff_label, fs_try) + 10.0)

                if has_center_box:
                    has_ge_only = False
                    need = sp_w + 2.0 * max(26.0, 0.5 * max_txt + 12.0) + 16.0
                    bridge_channel = max(bridge_channel, need)
                elif cmode == "group_exchange":
                    clean_el = _clean_cycle_meta_label(eff_label) if eff_label else ""
                    wrapped_el = _wrap_cycle_text(clean_el, cfs_try, 60.0) if clean_el else []
                    el_w = max((text_width(ln, cfs_try) for ln in wrapped_el), default=0.0)
                    bridge_text_w = max(el_w, reag_w)
                    arc_gap_floor = max(arc_gap_floor, max(68.0, bridge_text_w + 32.0))
                    if not tight:
                        bridge_channel = max(bridge_channel, max(54.0, bridge_text_w + 24.0))
                    else:
                        bridge_channel = min(bridge_channel, 24.0)
                else:
                    has_ge_only = False
                    need = max(36.0 if tight else 48.0, max_txt + (14.0 if tight else 20.0))
                    bridge_channel = max(bridge_channel, need)

            if len(scheme.bridges) >= 2:
                bridge_channel += 4.0 if tight else 8.0

            sep_bounds = sls[0].local_bounds.right - sls[1].local_bounds.left + (
                24.0 if (tight and has_ge_only) else bridge_channel
            )
            sep_arcs = (sls[0].radius + sls[1].radius + arc_gap_floor) if arc_gap_floor > 0.0 else 0.0
            sep = max(sep_bounds, sep_arcs)
            offs = [(0.0, 0.0), (sep, 0.0)]
            ch_l = sls[0].local_bounds.right
            ch_r = sls[1].local_bounds.left + sep

            bps = _plan_dual_bridges(
                scheme.bridges,
                sls,
                offs,
                ch_l,
                ch_r,
                fs_try,
                cfs_try,
                loop_node_keys=loop_node_keys,
            )

            rects: list[Rect] = []
            for sl, (lox, loy) in zip(sls, offs):
                rects.extend(r.moved(lox, loy) for r in sl.all_rects)
            for bp in bps:
                rects.extend(bp["boxes"])
            return sls, offs, bps, rects

        solved_loops, offsets, bridge_plans, all_rects = _solve_dual_pass(fs, cfs, tight=False)
        pass_w = max(r.right for r in all_rects) - min(r.left for r in all_rects)
        pass_h = max(r.bottom for r in all_rects) - min(r.top for r in all_rects)
        usable_w = max(120.0, page_w - 2.0 * MARGIN)
        usable_h = max(120.0, page_h - 2.0 * MARGIN)
        title_h_0 = (fs + 18.0) if scheme.title else 0.0
        if pass_w > usable_w or (pass_h + title_h_0) > usable_h:
            # 纯原生 BondLength=14.40 pt（绝不缩放 2D <fragment> 键长）逐档收紧纯文本字号与紧凑几何常数，避免 ChemDraw 23.1.1 回弹
            tight_candidates: list[tuple[float, float, float, float, list[_SolvedLoop], list[tuple[float, float]], list[dict], list[Rect]]] = []
            for fs_try, cfs_try, sq_try in (
                (fs, cfs, False),
                (min(fs, 8.0), min(cfs, 7.0), False),
                (min(fs, 7.5), min(cfs, 6.5), False),
                (min(fs, 7.5), min(cfs, 6.5), True),
            ):
                t_sls, t_offs, t_bps, t_rects = _solve_dual_pass(fs_try, cfs_try, tight=True, squeeze=sq_try)
                t_w = max(r.right for r in t_rects) - min(r.left for r in t_rects)
                t_h = max(r.bottom for r in t_rects) - min(r.top for r in t_rects)
                t_title_h = (fs_try + 18.0) if scheme.title else 0.0
                tight_candidates.append((fs_try, cfs_try, t_w, t_h + t_title_h, t_sls, t_offs, t_bps, t_rects))
                if t_w <= usable_w and (t_h + t_title_h) <= usable_h:
                    fs, cfs = fs_try, cfs_try
                    solved_loops, offsets, bridge_plans, all_rects = t_sls, t_offs, t_bps, t_rects
                    pass_w, pass_h = t_w, t_h
                    break
            else:
                # 若所有紧凑档位仍超极窄页宽（如 page_w=320），取最窄紧凑方案并保持原生 14.40 pt 键长，由 _wrap_cdxml 自动扩页
                best_cand = min(tight_candidates, key=lambda c: (c[2], c[3]))
                fs, cfs = best_cand[0], best_cand[1]
                solved_loops, offsets, bridge_plans, all_rects = best_cand[4], best_cand[5], best_cand[6], best_cand[7]
                pass_w, pass_h = best_cand[2], best_cand[3]

        for sl in solved_loops:
            warnings.extend(sl.warnings)
    else:
        loops = _iter_scheme_loops(scheme)
        solved_loops = [_solve_single_loop(loops[0], min_nodes=3, fs=fs, cfs=cfs, forbidden_x_dir=0.0)]
        warnings.extend(solved_loops[0].warnings)
        offsets = [(0.0, 0.0)]
        bridge_plans = []
        all_rects = list(solved_loops[0].all_rects)

    clean_title = _clean_cycle_meta_label(scheme.title) if scheme.title else ""
    title_offset = (fs + 18.0) if clean_title else 0.0
    min_x = min(r.left for r in all_rects)
    max_x = max(r.right for r in all_rects)
    min_y = min(r.top for r in all_rects)
    max_y = max(r.bottom for r in all_rects)

    total_w = max_x - min_x
    if total_w <= page_w - 2.0 * MARGIN:
        target_left = max(MARGIN, (page_w - total_w) / 2.0)
    else:
        target_left = MARGIN
    dx = target_left - min_x
    dy = (origin_y + title_offset) - min_y

    full_rect = Rect(min_x + dx, origin_y, max_x + dx, max_y + dy)
    ids = itertools.count(400)
    top_group_id = next(ids)
    parts: list[str] = [
        f'<group id="{top_group_id}" '
        f'BoundingBox="{_fmt(full_rect.left)} {_fmt(full_rect.top)} {_fmt(full_rect.right)} {_fmt(full_rect.bottom)}">',
        f'<objecttag id="{next(ids)}" TagType="Unknown" Name="{MECH_TAG_NAME}" Value="cycle_block"/>',
    ]
    drawn_units: list[Unit] = []

    if clean_title:
        title_cx = (min_x + max_x) / 2.0 + dx
        title_y = origin_y + fs + 4.0
        parts.append(
            _cycle_text_el(
                next(ids),
                title_cx,
                title_y,
                _normalize_cycle_text(clean_title),
                fs + 3.0,
                ids,
                bold=True,
            )
        )

    all_node_angles: list[float] = []
    all_node_boxes: list[Rect] = []
    all_arc_spans: list[tuple[float, float]] = []
    cycle_centers: list[tuple[float, float]] = []
    cycle_radii: list[float] = []
    cycle_bounds: list[Rect] = []
    all_off_cycle_boxes: list[Rect] = []

    for sl, (lox, loy) in zip(solved_loops, offsets):
        cx, cy = lox + dx, loy + dy
        nboxes, oc_boxes = _emit_solved_loop(
            sl, cx, cy, fs, cfs, ids, native_labels, parts, drawn_units
        )
        all_node_angles.extend(sl.angles)
        all_node_boxes.extend(nboxes)
        all_arc_spans.extend(sl.arc_spans)
        cycle_centers.append((cx, cy))
        cycle_radii.append(sl.radius)
        cycle_bounds.append(sl.local_bounds.moved(cx, cy))
        all_off_cycle_boxes.extend(oc_boxes)

    bridge_boxes = _emit_dual_bridges(
        bridge_plans, dx, dy, fs, cfs, ids, native_labels, parts, drawn_units
    )

    parts.append("</group>")
    group_xml = "".join(parts)
    # 始终保持原生 BondLength=14.40 pt（fit_scale=1.0），严禁后置缩放 <fragment> 键长以防 ChemDraw 23.1.1 回弹放大
    applied_fit_scale = 1.0

    full_cdxml = _wrap_cdxml(
        group_xml,
        preset,
        full_rect.right,
        full_rect.bottom,
        ids,
        page_w=page_w,
        page_h=page_h,
        pad=MARGIN,
    )

    if len(cycle_centers) == 1:
        main_center = cycle_centers[0]
        main_radius = cycle_radii[0]
    else:
        main_center = (
            0.5 * (cycle_centers[0][0] + cycle_centers[1][0]),
            0.5 * (cycle_centers[0][1] + cycle_centers[1][1]),
        )
        main_radius = max(cycle_radii)

    return CycleLayoutResult(
        cdxml=full_cdxml,
        rect=full_rect,
        center=main_center,
        radius=main_radius,
        node_angles=all_node_angles,
        node_boxes=all_node_boxes,
        arc_spans=all_arc_spans,
        drawn_units=drawn_units,
        warnings=warnings,
        cycle_centers=cycle_centers,
        cycle_radii=cycle_radii,
        cycle_bounds=cycle_bounds,
        bridge_boxes=bridge_boxes,
        off_cycle_boxes=all_off_cycle_boxes,
        fit_scale=applied_fit_scale,
    )
