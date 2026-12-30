"""化学合理性、IUPAC 2008 与出版级规范自检及确定性一键修复引擎（纯 Python 标准库，零 RDKit/COM 依赖）。

十大规则组（经典 4 组 + 出版级 6 组 + 步级守恒检查）：
  经典 4 组：
    1. valence       — 价键异常（五价碳、中性四价氮、二价氢等）+ 金属/高价主族/季铵盐/单原子离子白名单
    2. topology      — 拓扑残留（孤立残点、悬空键、< close_tol 未连接端点、未闭合环）
    3. label         — 标签拼写与键连方向（COOh/cH3 自动修正，Co/CO 歧义与 OMe/MeO 方向报告）
    4. overlap       — 视觉重叠（非共端点键交叉、非原子标签文本压键、文本重叠）
  出版级 6 组（26+ 条 IUPAC 2008 + 出版商可执行规则）：
    5. style_pub     — PUB-01~06（终稿字号/线宽底线、栏宽、混排字体、红绿色盲冲突、根样式属性缺失）
    6. bond_geom     — GR1-01~08（键长一致、线宽字高比、过短端键、双键间距、部分键长、芳环双键朝内、可见键长保护、季碳锐角）
    7. label_iupac   — GR2-01~07（共线未标碳、末端裸C、CH3/Me混用、末端多行、标签吞键、CJK字体声明、SN1/2倒置下标）
    8. valence_iupac — GR8-01~03（五价硝基/叠氮、未标记金属虚线/配位键、单核有机金属配合物净电荷守恒）
    9. charge_stereo — GR5-01~03, GR11-01~02, STEP-01~02（多电荷禁圈、偏电荷配对、共振电荷混用、编号距底缘、孤立*号、步级质量/同位素/电荷守恒、电荷风格统一）
   10. mech_cycle    — MECH-01~06（弯箭头碰撞、TS括号裁剪/箭距对称、SN2部分键共线、循环/文本重叠、弯箭头电子源合法性、TS方括号内禁画弯箭头）

DOM 局部修改严格遵循三红线：
  ① 完整保留 <?xml ...?> 与 <!DOCTYPE CDXML ...> 头；
  ② 不新增任何可绘制节点 ID；
  ③ 保留未知属性与 <objecttag>，选区模式严禁触碰 <CDXML> 根节点及非目标对象。
"""
from __future__ import annotations

from collections import Counter, deque
import copy
from dataclasses import dataclass, field
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET

from .geom.metrics import (
    FACE_FORMULA,
    FACE_ITALIC,
    FACE_SUBSCRIPT,
    FACE_SUPERSCRIPT,
    measure_run_width,
    measure_runs,
    measure_text_block,
    text_bbox_from_baseline,
)
from .geom.primitives import (
    BBox,
    arc_points as _geom_arc_points,
    point_to_segment_dist as _geom_point_to_segment_dist,
    segment_intersects_rect as _geom_segment_intersects_rect,
)
from .model import Rect
from .richtext import (
    FACE_PLAIN,
    _expand_greek_nu_runs,
    rich_runs_detailed,
)
from .selfcheck import _SYMBOLS, _detect_site_label, _node_text, top_fragments
from .style_apply import (
    element_bbox,
    extract_xml_header,
    has_drawable_content,
    parse_floats,
    resolve_target_elements,
    serialize_cdxml,
)
from .styles import DEFAULT_STYLE, STYLE_PRESETS, StylePreset, get_style, resolve_style

# 金属元素原子序数集合：d-block, f-block, 碱金属/碱土金属/主族金属
_ALL_METALS: frozenset[int] = frozenset(
    list(range(21, 31))
    + list(range(39, 49))
    + list(range(72, 81))
    + list(range(104, 113))
    + list(range(57, 72))
    + list(range(89, 104))
    + [3, 4, 11, 12, 13, 19, 20, 31, 37, 38, 49, 50, 55, 56, 81, 82, 83, 87, 88]
)

_SYMBOL_SET: frozenset[str] = frozenset(_SYMBOLS)

# (Z, charge) -> 最大允许共价价态（不含连向金属的配位键）
_MAX_VALENCE: dict[tuple[int, int], float] = {
    (1, 0): 1.0,
    (1, 1): 0.0,
    (1, -1): 0.0,
    (5, 0): 3.0,
    (5, -1): 4.0,
    (6, 0): 4.0,
    (6, 1): 3.0,
    (6, -1): 3.0,
    (7, 0): 3.0,
    (7, 1): 4.0,
    (7, -1): 2.0,
    (8, 0): 2.0,
    (8, 1): 3.0,
    (8, -1): 1.0,
    (9, 0): 1.0,
    (14, 0): 4.0,
    (14, -1): 5.0,
    (14, -2): 6.0,
    (15, 0): 5.0,
    (15, 1): 4.0,
    (15, -1): 6.0,
    (16, 0): 6.0,
    (16, 1): 3.0,
    (16, -1): 5.0,
    (17, 0): 7.0,
    (17, 1): 2.0,
    (33, 0): 5.0,
    (33, 1): 4.0,
    (33, -1): 6.0,
    (34, 0): 6.0,
    (34, 1): 3.0,
    (34, -1): 5.0,
    (35, 0): 7.0,
    (35, 1): 2.0,
    (52, 0): 6.0,
    (52, 1): 3.0,
    (52, -1): 5.0,
    (53, 0): 7.0,
    (53, 1): 2.0,
    (54, 0): 8.0,
}

_ZERO_ORDER_BONDS = frozenset({"dative", "ionic", "hydrogen", "zero", "0"})
_ZERO_ORDER_DISPLAYS = frozenset({"Dative", "Ionic", "Hydrogen"})

# 常见基团与元素标准写法词典（用于大小写拼写纠错）
_GROUP_LABELS: tuple[str, ...] = (
    "COOH", "HOOC", "CH4", "CH3", "H3C", "CH2", "H2C", "CH", "HC",
    "OMe", "MeO", "OEt", "EtO", "OPr", "PrO", "OBu", "BuO",
    "OiPr", "iPrO", "OtBu", "tBuO", "OPh", "PhO", "OBn", "BnO",
    "OH", "HO", "NH2", "H2N", "NH", "NH3", "NH4",
    "NHAc", "AcHN", "NMe2", "Me2N", "NEt2", "Et2N", "NHBoc", "BocHN",
    "NO2", "O2N", "NO", "CN", "NC", "CF3", "F3C", "CHF2", "CH2F",
    "CCl3", "Cl3C", "OAc", "AcO", "OTf", "TfO", "OTs", "TsO", "OMs", "MsO",
    "Ph", "PH", "PH2", "PH3", "CO", "CS", "SH", "HS", "SO3H", "SO2Me", "SO2Ph",
    "CONH2", "H2NOC", "CHO", "OHC", "COOMe", "MeOOC", "COOEt", "EtOOC",
    "Bn", "Bz", "Ac", "Ts", "Ms", "Tf", "Piv", "Boc", "Fmoc", "Cbz", "Alloc",
    "TMS", "TBS", "TBDMS", "TIPS", "MOM", "THP", "PMB",
    "Me", "Et", "Pr", "Bu", "iPr", "nPr", "nBu", "sBu", "tBu",
    "PPh3", "BF4", "PF6", "ClO4", "H2O", "OH2", "H3O", "HCl", "HBr", "HI", "HF", "H2S", "H2Se", "O2", "N2",
)

_CANONICAL_LABELS: frozenset[str] = _SYMBOL_SET | frozenset(_GROUP_LABELS)

def _build_lower_label_map() -> dict[str, list[str]]:
    mp: dict[str, list[str]] = {}
    for lbl in sorted(_CANONICAL_LABELS):
        mp.setdefault(lbl.lower(), []).append(lbl)
    return mp


_LOWER_LABEL_MAP: dict[str, list[str]] = _build_lower_label_map()

# 方向性基团：(左端连接写法 / 键从左侧来时应朝右写, 右端连接写法 / 键从右侧来时应朝左写)
# 在 ChemDraw 中，水平键从左侧连向右侧端点时，标准写法为 OH/OMe/COOH/NH2/NO2/CN/CF3/CH3/OAc/OTf；
# 若键从右侧连向左侧端点，则标准写法为 HO/MeO/HOOC/H2N/O2N/NC/F3C/H3C/AcO/TfO。
_RIGHT_FACING_TO_LEFT: dict[str, str] = {
    "OMe": "MeO",
    "OEt": "EtO",
    "OPr": "PrO",
    "OBu": "BuO",
    "OiPr": "iPrO",
    "OtBu": "tBuO",
    "OPh": "PhO",
    "OBn": "BnO",
    "OH": "HO",
    "NH2": "H2N",
    "NO2": "O2N",
    "CN": "NC",
    "COOH": "HOOC",
    "COOMe": "MeOOC",
    "COOEt": "EtOOC",
    "CHO": "OHC",
    "CF3": "F3C",
    "CCl3": "Cl3C",
    "CH3": "H3C",
    "OAc": "AcO",
    "OTf": "TfO",
    "OTs": "TsO",
    "OMs": "MsO",
    "SH": "HS",
    "NHAc": "AcHN",
    "NHBoc": "BocHN",
    "NMe2": "Me2N",
    "NEt2": "Et2N",
    "CONH2": "H2NOC",
    "OH2": "H2O",
}
_LEFT_FACING_TO_RIGHT: dict[str, str] = {v: k for k, v in _RIGHT_FACING_TO_LEFT.items()}

_CHARGE_SUFFIX_RE = re.compile(r"^(?P<core>.+?)(?P<charge>(?:\^?[+\-\u2212]?\d*[+\-\u2212])|(?:\d*[+\-\u2212]))$")
MECH_TAG_NAME = "ChemChat_Mech"
COORD_TAG_NAME = "ChemChat_Coord"
ENERGY_TAG_NAME = "ChemChat_Energy"
ENERGY_META_TAG_NAME = "ChemChat_Energy_Meta"
STOICH_TAG_NAME = "ChemChat_Stoich"


def _has_stoich_tag(el: ET.Element) -> bool:
    return any(ot.get("Name") == STOICH_TAG_NAME for ot in el.findall("objecttag"))


def _in_stoich_scope(el: ET.Element, parent_map: dict[ET.Element, ET.Element] | None) -> bool:
    if _has_stoich_tag(el):
        return True
    if parent_map is None:
        return False
    cur = parent_map.get(el)
    while cur is not None:
        if _has_stoich_tag(cur):
            return True
        cur = parent_map.get(cur)
    return False


def _has_energy_tag(el: ET.Element) -> bool:
    return any(ot.get("Name") == ENERGY_TAG_NAME for ot in el.findall("objecttag"))


def _in_energy_scope(el: ET.Element, parent_map: dict[ET.Element, ET.Element] | None) -> bool:
    if _has_energy_tag(el):
        return True
    if parent_map is None:
        return False
    cur = parent_map.get(el)
    while cur is not None:
        if _has_energy_tag(cur):
            return True
        cur = parent_map.get(cur)
    return False


def _coord_tags(el: ET.Element) -> list[str]:
    return [
        (ot.get("Value") or "").strip()
        for ot in el.findall("objecttag")
        if ot.get("Name") == COORD_TAG_NAME
    ]


def _has_coord_tag(el: ET.Element) -> bool:
    return any(ot.get("Name") == COORD_TAG_NAME for ot in el.findall("objecttag"))


def _in_coord_scope(el: ET.Element, parent_map: dict[ET.Element, ET.Element] | None) -> bool:
    if _has_coord_tag(el):
        return True
    if parent_map is None:
        return False
    cur = parent_map.get(el)
    while cur is not None:
        if _has_coord_tag(cur):
            return True
        cur = parent_map.get(cur)
    return False


def _mech_tags(el: ET.Element) -> list[str]:
    return [
        (ot.get("Value") or "").strip()
        for ot in el.findall("objecttag")
        if ot.get("Name") == MECH_TAG_NAME
    ]


def _has_mech_tag(el: ET.Element, prefixes: tuple[str, ...] | None = None) -> bool:
    vals = _mech_tags(el)
    if not vals:
        return False
    if not prefixes:
        return True
    return any(any(v == p or v.startswith(f"{p}:") for p in prefixes) for v in vals)


def _is_mech_partial_bond(b: ET.Element) -> bool:
    if _has_mech_tag(b, ("partial_bond",)):
        return True
    vals = _mech_tags(b)
    return bool(vals) and all(not v for v in vals) and (b.get("Display") or "").strip() == "Dash"


def _in_mech_ts_scope(el: ET.Element, parent_map: dict[ET.Element, ET.Element] | None) -> bool:
    if _has_mech_tag(el, ("ts_fragment", "ts_group", "ts_bracket", "radical_fragment")):
        return True
    if el.tag == "fragment" and _has_mech_tag(el) and all(not v for v in _mech_tags(el)):
        if (
            any((b.get("Display") or "").strip() == "Dash" for b in el.findall("b"))
            or any(
                (g.get("GraphicType") or "").strip() == "Line" and (g.get("LineType") or "").strip() == "Dashed"
                for g in el.findall("graphic")
            )
            or any((n.get("IgnoreWarnings") or "").strip() == "yes" for n in el.findall("n"))
            or len(el.findall("n")) == 1
        ):
            return True
    if parent_map is None:
        return False
    cur = parent_map.get(el)
    while cur is not None:
        if _has_mech_tag(cur, ("ts_group", "ts_fragment")):
            return True
        cur = parent_map.get(cur)
    return False


@dataclass
class LintIssue:
    rule: str
    code: str
    severity: str                        # "error" | "warning"
    message: str
    element_ids: list[str] = field(default_factory=list)
    pos: tuple[float, float] | None = None
    fixable: bool = False
    fix_data: dict = field(default_factory=dict, repr=False)
    rule_id: str = ""

    @property
    def category(self) -> str:
        return self.rule

    def to_dict(self) -> dict:
        out = {
            "rule": self.rule,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "element_ids": list(self.element_ids),
            "pos": list(self.pos) if self.pos is not None else None,
            "fixable": self.fixable,
        }
        if self.rule_id:
            out["rule_id"] = self.rule_id
        return out


@dataclass
class StepBalanceResult:
    """单步反应的原子、同位素与净电荷守恒检查结果（只读报告，绝不静默修改 CDXML）。"""

    step_index: int
    step_id: str
    balanced: bool
    reactant_formula: dict[str, int] = field(default_factory=dict)
    product_formula: dict[str, int] = field(default_factory=dict)
    missing_products: dict[str, int] = field(default_factory=dict)
    missing_reactants: dict[str, int] = field(default_factory=dict)
    reactant_isotopes: dict[str, int] = field(default_factory=dict)
    product_isotopes: dict[str, int] = field(default_factory=dict)
    isotope_delta: dict[str, int] = field(default_factory=dict)
    reactant_charge: int = 0
    product_charge: int = 0
    charge_delta: int = 0
    has_unparsed_species: bool = False
    has_arrow_conditions: bool = False
    notes: list[str] = field(default_factory=list)
    pos: tuple[float, float] | None = None
    element_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "step_index": self.step_index,
            "step_id": self.step_id,
            "balanced": self.balanced,
            "reactant_formula": dict(self.reactant_formula),
            "product_formula": dict(self.product_formula),
            "missing_products": dict(self.missing_products),
            "missing_reactants": dict(self.missing_reactants),
            "reactant_isotopes": dict(self.reactant_isotopes),
            "product_isotopes": dict(self.product_isotopes),
            "isotope_delta": dict(self.isotope_delta),
            "reactant_charge": self.reactant_charge,
            "product_charge": self.product_charge,
            "charge_delta": self.charge_delta,
            "has_unparsed_species": self.has_unparsed_species,
            "has_arrow_conditions": self.has_arrow_conditions,
            "notes": list(self.notes),
        }


@dataclass
class LintReport:
    cdxml: str
    issues: list[LintIssue] = field(default_factory=list)
    fixed: int = 0
    fixed_details: list[str] = field(default_factory=list)
    scope_applied: str = "all"           # "selection" | "all"
    warnings: list[str] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    @property
    def fixable_count(self) -> int:
        return sum(1 for i in self.issues if i.fixable)


def _node_pos(n: ET.Element) -> tuple[float, float] | None:
    p = parse_floats(n.get("p"), 2)
    return (p[0], p[1]) if p else None


def _mid_pos(p1: tuple[float, float] | None, p2: tuple[float, float] | None) -> tuple[float, float] | None:
    if p1 and p2:
        return (round((p1[0] + p2[0]) / 2.0, 2), round((p1[1] + p2[1]) / 2.0, 2))
    return p1 or p2


def _parse_bond_order(b: ET.Element) -> float:
    disp = (b.get("Display") or "").strip()
    if disp in _ZERO_ORDER_DISPLAYS:
        return 0.0
    raw = (b.get("Order") or "1").strip().lower()
    if raw in _ZERO_ORDER_BONDS:
        return 0.0
    if raw == "aromatic":
        return 1.5
    try:
        return float(raw)
    except ValueError:
        return 1.0


def _split_charge_suffix(raw: str) -> tuple[str, str]:
    s = raw.strip()
    if not s:
        return "", ""
    if s.endswith("+") or s.endswith("-") or s.endswith("\u2212"):
        m = _CHARGE_SUFFIX_RE.match(s)
        if m and m.group("core"):
            return m.group("core"), m.group("charge")
    return s, ""


def _is_standard_element_node(n: ET.Element) -> bool:
    if n.find("fragment") is not None:
        return False
    nt = (n.get("NodeType") or "").strip()
    if nt not in ("", "Element"):
        return False
    if _detect_site_label(n) is not None:
        return False
    return True


def _is_unlabeled_neutral_carbon(n: ET.Element) -> bool:
    if not _is_standard_element_node(n):
        return False
    elem = (n.get("Element") or "6").strip()
    if elem != "6":
        return False
    if int(n.get("Charge") or 0) != 0:
        return False
    if _node_text(n):
        return False
    return True


def _elem_symbol_from_z(z: int) -> str:
    if 1 <= z <= len(_SYMBOLS):
        return _SYMBOLS[z - 1]
    return f"Z{z}"


def _is_pentavalent_nitro_or_azide(
    nid: str,
    z_by_id: dict[str, int],
    node_by_id: dict[str, ET.Element],
    frag: ET.Element,
) -> bool:
    """判定节点是否为中性五价硝基（-N(=O)=O）或五价叠氮（=N≡N）。"""
    if z_by_id.get(nid) != 7:
        return False
    n = node_by_id.get(nid)
    if n is None:
        return False
    try:
        charge = int(n.get("Charge") or "0")
    except ValueError:
        charge = 0
    if charge != 0:
        return False
    o_double = 0
    single_cnt = 0
    n_double = 0
    n_triple = 0
    for b in frag.findall("b"):
        if _is_mech_partial_bond(b):
            continue
        ba = b.get("B") or ""
        be = b.get("E") or ""
        if ba != nid and be != nid:
            continue
        other = be if ba == nid else ba
        if other not in z_by_id:
            continue
        oz = z_by_id[other]
        order = _parse_bond_order(b)
        if abs(order - 2.0) < 0.1:
            if oz == 8:
                o_double += 1
            elif oz == 7:
                n_double += 1
        elif abs(order - 1.0) < 0.1:
            single_cnt += 1
        elif abs(order - 3.0) < 0.1:
            if oz == 7:
                n_triple += 1
    if o_double >= 2 and single_cnt >= 1:
        return True
    if n_double >= 1 and n_triple >= 1:
        return True
    return False


# ------------------------------------------------------------ 规则 1：价键检查
def _check_valence(
    frags: list[ET.Element],
    targets: set[ET.Element],
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element] | None = None,
    *,
    skip_pentavalent_nitro_azide: bool = False,
) -> None:
    for frag in frags:
        if frag not in targets or _in_mech_ts_scope(frag, parent_map) or _in_coord_scope(frag, parent_map):
            continue
        nodes = frag.findall("n")
        node_by_id: dict[str, ET.Element] = {}
        z_by_id: dict[str, int] = {}
        for n in nodes:
            nid = n.get("id")
            if not nid:
                continue
            node_by_id[nid] = n
            try:
                z_by_id[nid] = int(n.get("Element") or "6")
            except ValueError:
                z_by_id[nid] = 6

        covalent_sum: dict[str, float] = {nid: 0.0 for nid in node_by_id}
        degree: dict[str, int] = {nid: 0 for nid in node_by_id}
        partial_bond_nodes: set[str] = set()
        for b in frag.findall("b"):
            bid_a = b.get("B") or ""
            bid_b = b.get("E") or ""
            if bid_a not in node_by_id or bid_b not in node_by_id:
                continue
            degree[bid_a] += 1
            degree[bid_b] += 1
            if _is_mech_partial_bond(b):
                partial_bond_nodes.add(bid_a)
                partial_bond_nodes.add(bid_b)
                continue
            za = z_by_id[bid_a]
            zb = z_by_id[bid_b]
            # 连向金属原子的配位键不计入配体共价价态
            if za in _ALL_METALS or zb in _ALL_METALS:
                continue
            order = _parse_bond_order(b)
            covalent_sum[bid_a] += order
            covalent_sum[bid_b] += order

        for nid, n in node_by_id.items():
            if n not in targets or not _is_standard_element_node(n):
                continue
            if _has_mech_tag(n) or nid in partial_bond_nodes:
                continue
            z = z_by_id[nid]
            # 过渡金属 / 镧系 / 锕系 / 金属白名单不查价态
            if z in _ALL_METALS:
                continue
            try:
                charge = int(n.get("Charge") or "0")
            except ValueError:
                charge = 0
            deg = degree[nid]
            # 合法单原子离子白名单（无键且带电荷，如 Na+ / Cl- / Br-）
            if deg == 0 and charge != 0:
                continue

            # 若节点带多原子缩写标签（非纯元素符号），跳过以避免误报缩写基团
            txt = _node_text(n)
            if txt:
                core, _ = _split_charge_suffix(txt)
                sym = _elem_symbol_from_z(z)
                if core != sym and core in _CANONICAL_LABELS:
                    continue

            try:
                num_h = int(n.get("NumHydrogens") or "0")
            except ValueError:
                num_h = 0

            max_val = _MAX_VALENCE.get((z, charge))
            if max_val is None:
                continue

            total_val = covalent_sum[nid] + num_h
            eps = 1e-6
            if total_val > max_val + eps:
                if skip_pentavalent_nitro_azide and _is_pentavalent_nitro_or_azide(nid, z_by_id, node_by_id, frag):
                    continue
                pos = _node_pos(n)
                sym = _elem_symbol_from_z(z)
                val_str = f"{total_val:g}"
                if z == 6 and charge == 0:
                    if abs(total_val - 5.0) < 0.2:
                        code = "pentavalent_carbon"
                        msg = f"碳原子 #{nid} 为五价碳（总价态 {val_str} > 4），请人工核查"
                    else:
                        code = "valence_exceeded"
                        msg = f"碳原子 #{nid} 价键超限（总价态 {val_str} > 4）"
                elif z == 7 and charge == 0 and abs(total_val - 4.0) < 0.2:
                    code = "neutral_tetravalent_nitrogen"
                    msg = f"中性氮原子 #{nid} 成 4 键（缺少正电荷 +1 或多连了一根键）"
                elif z == 1 and charge == 0:
                    code = "divalent_hydrogen"
                    msg = f"氢原子 #{nid} 成键数异常（总价态 {val_str} > 1）"
                else:
                    code = "valence_exceeded"
                    chg_txt = f"{charge:+d}" if charge else "中性"
                    msg = f"{sym}({chg_txt}) 原子 #{nid} 价键超限（总价态 {val_str} > {max_val:g}）"

                issues.append(
                    LintIssue(
                        rule="valence",
                        code=code,
                        severity="error",
                        message=msg,
                        element_ids=[nid],
                        pos=pos,
                        fixable=False,
                    )
                )


# ------------------------------------------------------------ 规则 2：拓扑残留
def _bfs_shortest_path(adj: dict[str, list[str]], start: str, goal: str, max_depth: int = 8) -> int | None:
    if start == goal:
        return 0
    q: deque[tuple[str, int]] = deque([(start, 0)])
    visited = {start}
    while q:
        cur, dist = q.popleft()
        if dist >= max_depth:
            continue
        for nxt in adj.get(cur, ()):
            if nxt == goal:
                return dist + 1
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, dist + 1))
    return None


@dataclass
class _FragTopoInfo:
    node_by_id: dict[str, ET.Element]
    z_by_id: dict[str, int]
    adj: dict[str, set[str]]
    cov_bonds: dict[str, dict[str, float]]
    partial_nodes: set[str]
    ring_nodes: set[str]


def _build_frag_topo_info(frag: ET.Element) -> _FragTopoInfo:
    node_by_id: dict[str, ET.Element] = {}
    z_by_id: dict[str, int] = {}
    for n in frag.findall("n"):
        nid = n.get("id")
        if not nid:
            continue
        node_by_id[nid] = n
        try:
            z_by_id[nid] = int(n.get("Element") or "6")
        except ValueError:
            z_by_id[nid] = 6

    adj: dict[str, set[str]] = {nid: set() for nid in node_by_id}
    cov_bonds: dict[str, dict[str, float]] = {nid: {} for nid in node_by_id}
    partial_nodes: set[str] = set()
    for b in frag.findall("b"):
        a_id = b.get("B") or ""
        b_id = b.get("E") or ""
        if a_id not in node_by_id or b_id not in node_by_id or a_id == b_id:
            continue
        adj[a_id].add(b_id)
        adj[b_id].add(a_id)
        if _is_mech_partial_bond(b):
            partial_nodes.add(a_id)
            partial_nodes.add(b_id)
            continue
        if z_by_id[a_id] in _ALL_METALS or z_by_id[b_id] in _ALL_METALS:
            continue
        order = _parse_bond_order(b)
        if order > 0.0:
            cov_bonds[a_id][b_id] = cov_bonds[a_id].get(b_id, 0.0) + order
            cov_bonds[b_id][a_id] = cov_bonds[b_id].get(a_id, 0.0) + order

    ring_nodes: set[str] = set()
    seen_undirected: set[frozenset[str]] = set()
    for u, nbrs in adj.items():
        if len(nbrs) < 2:
            continue
        for v in nbrs:
            if len(adj.get(v, ())) < 2:
                continue
            ek = frozenset((u, v))
            if ek in seen_undirected:
                continue
            seen_undirected.add(ek)
            if _edge_in_cycle(adj, u, v):
                ring_nodes.add(u)
                ring_nodes.add(v)

    return _FragTopoInfo(
        node_by_id=node_by_id,
        z_by_id=z_by_id,
        adj=adj,
        cov_bonds=cov_bonds,
        partial_nodes=partial_nodes,
        ring_nodes=ring_nodes,
    )


def _evaluate_endpoint_merge_safety(
    frag_a: ET.Element,
    na: ET.Element,
    frag_b: ET.Element,
    nb: ET.Element,
    *,
    parent_map: dict[ET.Element, ET.Element] | None = None,
    topo_cache: dict[int, _FragTopoInfo] | None = None,
) -> tuple[bool, str]:
    """评估两个极近节点是否可安全合并：联合校验元素价态上限、显式氢、闭环拓扑与端点配位。"""
    id_a = na.get("id") or ""
    id_b = nb.get("id") or ""
    if not id_a or not id_b or id_a == id_b:
        return False, "节点标识无效"
    if frag_a.tag != "fragment" or frag_b.tag != "fragment":
        return False, "非结构片段节点"
    if (
        _in_mech_ts_scope(frag_a, parent_map)
        or _in_coord_scope(frag_a, parent_map)
        or _in_mech_ts_scope(frag_b, parent_map)
        or _in_coord_scope(frag_b, parent_map)
    ):
        return False, "处于机理或配位保护作用域"
    if _has_mech_tag(na) or _has_mech_tag(nb):
        return False, "带有机理保护标签"
    if not _is_standard_element_node(na) or not _is_standard_element_node(nb):
        return False, "非标准原子节点"
    if na.get("Radical") or nb.get("Radical"):
        return False, "自由基节点不可自动合并"

    try:
        z_a = int(na.get("Element") or "6")
        charge_a = int(na.get("Charge") or "0")
        nh_a = max(0, int(na.get("NumHydrogens") or "0"))
        z_b = int(nb.get("Element") or "6")
        charge_b = int(nb.get("Charge") or "0")
        nh_b = max(0, int(nb.get("NumHydrogens") or "0"))
    except ValueError:
        return False, "原子价态属性非法"

    if z_a != z_b or charge_a != charge_b:
        return False, "元素类型或形式电荷不一致"
    if z_a in _ALL_METALS:
        return False, "金属原子禁止自动合并"
    max_val = _MAX_VALENCE.get((z_a, charge_a))
    if max_val is None:
        return False, "未知最大常规价态"

    def _get_info(f: ET.Element) -> _FragTopoInfo:
        if topo_cache is None:
            return _build_frag_topo_info(f)
        key = id(f)
        cached = topo_cache.get(key)
        if cached is None:
            cached = _build_frag_topo_info(f)
            topo_cache[key] = cached
        return cached

    info_a = _get_info(frag_a)
    info_b = _get_info(frag_b)
    if id_a in info_a.partial_nodes or id_b in info_b.partial_nodes:
        return False, "连接机理部分键"

    same_frag = frag_a is frag_b
    if same_frag and id_b in info_a.adj.get(id_a, ()):
        return False, "两原子已直接成键"

    deg_a = len(info_a.adj.get(id_a, ()))
    deg_b = len(info_b.adj.get(id_b, ()))
    cov_a = info_a.cov_bonds.get(id_a, {})
    cov_b = info_b.cov_bonds.get(id_b, {})

    all_nbrs = (set(cov_a) | set(cov_b)) - {id_a, id_b}
    merged_bo = 0.0
    for nbr in all_nbrs:
        if nbr in cov_a and nbr in cov_b:
            merged_bo += max(cov_a[nbr], cov_b[nbr])
        else:
            merged_bo += cov_a.get(nbr, cov_b.get(nbr, 0.0))
    merged_nh = nh_a + nh_b
    if merged_bo + merged_nh > max_val + 1e-6:
        return False, f"合并后价态超限（{merged_bo + merged_nh:g} > {max_val:g}）"

    in_ring_a = id_a in info_a.ring_nodes
    in_ring_b = id_b in info_b.ring_nodes
    if in_ring_a and in_ring_b:
        return False, "两端均处于闭环内"

    if deg_a >= 2 and deg_b >= 2:
        if not same_frag:
            return False, "跨片段双非末端原子"
        if in_ring_a or in_ring_b:
            return False, "含闭环高配位原子"
        adj_lists = {k: list(v) for k, v in info_a.adj.items()}
        path_len = _bfs_shortest_path(adj_lists, id_a, id_b, max_depth=8)
        if path_len is None or path_len < 3:
            return False, "非同片段有效环缺口"

    return True, ""


def _check_topology(
    frags: list[ET.Element],
    targets: set[ET.Element],
    close_tol: float,
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element] | None = None,
) -> None:
    unlabeled_c_endpoints: list[tuple[ET.Element, str, ET.Element, tuple[float, float], int]] = []
    bonded_pairs: set[frozenset[str]] = set()
    close_pair_ids: set[frozenset[str]] = set()
    exempt_topo_nodes: set[str] = set()
    frag_topo_cache: dict[int, _FragTopoInfo] = {}

    for frag in frags:
        if frag not in targets or _in_mech_ts_scope(frag, parent_map) or _in_coord_scope(frag, parent_map):
            continue
        nodes = frag.findall("n")
        node_by_id = {n.get("id"): n for n in nodes if n.get("id")}
        for nid, n in node_by_id.items():
            if _has_mech_tag(n):
                exempt_topo_nodes.add(nid)
        adj: dict[str, list[str]] = {nid: [] for nid in node_by_id}
        bond_lengths: list[float] = []

        for b in frag.findall("b"):
            if b not in targets:
                continue
            bid = b.get("id") or ""
            a_id = b.get("B") or ""
            b_id = b.get("E") or ""
            if a_id not in node_by_id or b_id not in node_by_id:
                pa = _node_pos(node_by_id[a_id]) if a_id in node_by_id else None
                pb = _node_pos(node_by_id[b_id]) if b_id in node_by_id else None
                issues.append(
                    LintIssue(
                        rule="topology",
                        code="dangling_bond",
                        severity="warning",
                        message=f"悬空键 #{bid or '?'} 指向不存在的原子端点（B={a_id}, E={b_id}）",
                        element_ids=[bid] if bid else [],
                        pos=pa or pb,
                        fixable=True,
                        fix_data={"bond_id": bid},
                    )
                )
                continue
            if _is_mech_partial_bond(b):
                exempt_topo_nodes.add(a_id)
                exempt_topo_nodes.add(b_id)
            adj[a_id].append(b_id)
            adj[b_id].append(a_id)
            bonded_pairs.add(frozenset((a_id, b_id)))
            pa = _node_pos(node_by_id[a_id])
            pb = _node_pos(node_by_id[b_id])
            if pa and pb:
                d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                if d > 0.1:
                    bond_lengths.append(d)

        for nid, n in node_by_id.items():
            if n not in targets:
                continue
            deg = len(adj[nid])
            pos = _node_pos(n)
            try:
                nh_val = int(n.get("NumHydrogens") or "0")
            except ValueError:
                nh_val = 0
            if (
                deg == 0
                and _is_unlabeled_neutral_carbon(n)
                and nid not in exempt_topo_nodes
                and not n.get("Radical")
                and nh_val == 0
            ):
                issues.append(
                    LintIssue(
                        rule="topology",
                        code="isolated_dot",
                        severity="warning",
                        message=f"孤立残点 #{nid}（未成键的空碳节点）",
                        element_ids=[nid],
                        pos=pos,
                        fixable=True,
                        fix_data={"node_id": nid},
                    )
                )
            elif deg >= 1 and pos is not None and _is_unlabeled_neutral_carbon(n) and nid not in exempt_topo_nodes:
                unlabeled_c_endpoints.append((frag, nid, n, pos, deg))

        # 同片段内未闭合环检测（两端点 degree == 1，距离在 0.8~1.2 倍中位键长，图上路径 4~6）
        med_len = statistics.median(bond_lengths) if bond_lengths else 14.4
        deg1_ids = [
            nid
            for nid, nbrs in adj.items()
            if len(nbrs) == 1 and nid in node_by_id and nid not in exempt_topo_nodes
        ]
        for i in range(len(deg1_ids)):
            id_a = deg1_ids[i]
            pa = _node_pos(node_by_id[id_a])
            if pa is None:
                continue
            for j in range(i + 1, len(deg1_ids)):
                id_b = deg1_ids[j]
                if frozenset((id_a, id_b)) in bonded_pairs:
                    continue
                pb = _node_pos(node_by_id[id_b])
                if pb is None:
                    continue
                dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                if dist < close_tol:
                    continue
                if 0.8 * med_len <= dist <= 1.2 * med_len:
                    path_len = _bfs_shortest_path(adj, id_a, id_b, max_depth=7)
                    if path_len is not None and 4 <= path_len <= 6:
                        issues.append(
                            LintIssue(
                                rule="topology",
                                code="unclosed_ring",
                                severity="warning",
                                message=f"疑似未闭合环：端点 #{id_a} 与 #{id_b} 相距 {dist:.1f} pt（路径长度 {path_len}）",
                                element_ids=[id_a, id_b],
                                pos=_mid_pos(pa, pb),
                                fixable=False,
                            )
                        )

    # 极近未连接端点检测（支持同 fragment 与跨 fragment 的未标注中性碳端点，安全可合并配对优先）
    safe_candidates: list[tuple[float, str, str, tuple[float, float], tuple[float, float]]] = []
    unsafe_candidates: list[tuple[float, str, str, tuple[float, float], tuple[float, float], str]] = []
    for i in range(len(unlabeled_c_endpoints)):
        frag_a, id_a, na, pa, _ = unlabeled_c_endpoints[i]
        for j in range(i + 1, len(unlabeled_c_endpoints)):
            frag_b, id_b, nb, pb, _ = unlabeled_c_endpoints[j]
            if frozenset((id_a, id_b)) in bonded_pairs:
                continue
            dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if dist >= close_tol:
                continue
            ok_merge, reason = _evaluate_endpoint_merge_safety(
                frag_a,
                na,
                frag_b,
                nb,
                parent_map=parent_map,
                topo_cache=frag_topo_cache,
            )
            if ok_merge:
                safe_candidates.append((dist, id_a, id_b, pa, pb))
            else:
                unsafe_candidates.append((dist, id_a, id_b, pa, pb, reason))

    safe_candidates.sort(key=lambda item: item[0])
    used_ids: set[str] = set()
    for dist, id_a, id_b, pa, pb in safe_candidates:
        if id_a in used_ids or id_b in used_ids:
            continue
        used_ids.add(id_a)
        used_ids.add(id_b)
        close_pair_ids.add(frozenset((id_a, id_b)))
        issues.append(
            LintIssue(
                rule="topology",
                code="close_endpoints",
                severity="warning",
                message=f"未连接极近端点 #{id_a} 与 #{id_b}（距离 {dist:.2f} pt < {close_tol:g} pt），可合并闭合",
                element_ids=[id_a, id_b],
                pos=_mid_pos(pa, pb),
                fixable=True,
                fix_data={"keep_id": id_a, "drop_id": id_b},
            )
        )

    unsafe_candidates.sort(key=lambda item: item[0])
    for dist, id_a, id_b, pa, pb, reason in unsafe_candidates:
        if id_a in used_ids or id_b in used_ids:
            continue
        used_ids.add(id_a)
        used_ids.add(id_b)
        close_pair_ids.add(frozenset((id_a, id_b)))
        issues.append(
            LintIssue(
                rule="topology",
                code="close_endpoints",
                severity="warning",
                message=f"极近未连接原子 #{id_a} 与 #{id_b}（距离 {dist:.2f} pt < {close_tol:g} pt）疑似重叠，因{reason}不可自动合并",
                element_ids=[id_a, id_b],
                pos=_mid_pos(pa, pb),
                fixable=False,
            )
        )


# ------------------------------------------------------------ 规则 3：标签拼写与方向
def _check_labels(
    frags: list[ET.Element],
    targets: set[ET.Element],
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element] | None = None,
) -> None:
    for frag in frags:
        if frag not in targets or _in_mech_ts_scope(frag, parent_map) or _in_coord_scope(frag, parent_map):
            continue
        nodes = frag.findall("n")
        node_by_id = {n.get("id"): n for n in nodes if n.get("id")}
        neighbors: dict[str, list[str]] = {nid: [] for nid in node_by_id}
        for b in frag.findall("b"):
            a_id = b.get("B") or ""
            b_id = b.get("E") or ""
            if a_id in node_by_id and b_id in node_by_id:
                neighbors[a_id].append(b_id)
                neighbors[b_id].append(a_id)

        for nid, n in node_by_id.items():
            if n not in targets or _has_mech_tag(n):
                continue
            if _detect_site_label(n) is not None:
                continue
            raw = _node_text(n)
            if not raw:
                continue
            pos = _node_pos(n)
            core, charge = _split_charge_suffix(raw)
            if not core:
                continue

            if core not in _CANONICAL_LABELS:
                matches = _LOWER_LABEL_MAP.get(core.lower(), [])
                if len(matches) == 1:
                    corrected = matches[0] + charge
                    issues.append(
                        LintIssue(
                            rule="label",
                            code="label_typo",
                            severity="warning",
                            message=f"原子标签拼写大小写异常 #{nid}：「{raw}」→ 建议修正为「{corrected}」",
                            element_ids=[nid],
                            pos=pos,
                            fixable=True,
                            fix_data={"node_id": nid, "corrected": corrected},
                        )
                    )
                elif len(matches) > 1:
                    opts_txt = " / ".join(m + charge for m in matches)
                    issues.append(
                        LintIssue(
                            rule="label",
                            code="label_ambiguous",
                            severity="warning",
                            message=f"原子标签「{raw}」(#{nid}) 存在大小写歧义（可能为 {opts_txt}），请人工确认",
                            element_ids=[nid],
                            pos=pos,
                            fixable=False,
                        )
                    )
                continue

            # 键连方向一致性检查（仅针对单一连接的末端基团）
            nbrs = neighbors.get(nid, [])
            if len(nbrs) == 1 and pos is not None:
                nb_pos = _node_pos(node_by_id[nbrs[0]])
                if nb_pos is not None:
                    dx = pos[0] - nb_pos[0]
                    dy = pos[1] - nb_pos[1]
                    dist = math.hypot(dx, dy)
                    if dist > 1e-3 and abs(dx) > 3.0 and abs(dx) >= 0.4 * dist:
                        t_el = n.find("t")
                        lbl_align = (t_el.get("LabelAlignment") or "").strip() if t_el is not None else ""
                        if nb_pos[0] > pos[0] and core in _RIGHT_FACING_TO_LEFT:
                            # ChemDraw CDXML 中 LabelAlignment="Right" 会自动将正向化学式（CH3/OH/OMe/PPh3）反序渲染为 H3C/HO/MeO/Ph3P
                            if lbl_align != "Right":
                                suggested = _RIGHT_FACING_TO_LEFT[core] + charge
                                issues.append(
                                    LintIssue(
                                        rule="label",
                                        code="label_direction",
                                        severity="warning",
                                        message=f"基团「{raw}」(#{nid}) 键连方向疑反（键从右侧连入，通常应写作「{suggested}」）",
                                        element_ids=[nid],
                                        pos=pos,
                                        fixable=False,
                                    )
                                )
                        elif nb_pos[0] < pos[0] and core in _LEFT_FACING_TO_RIGHT:
                            suggested = _LEFT_FACING_TO_RIGHT[core] + charge
                            issues.append(
                                LintIssue(
                                    rule="label",
                                    code="label_direction",
                                    severity="warning",
                                    message=f"基团「{raw}」(#{nid}) 键连方向疑反（键从左侧连入，通常应写作「{suggested}」）",
                                    element_ids=[nid],
                                    pos=pos,
                                    fixable=False,
                                )
                            )


# ------------------------------------------------------------ 规则 4：视觉重叠
def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> tuple[bool, tuple[float, float] | None]:
    dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
    dx2, dy2 = q2[0] - q1[0], q2[1] - q1[1]
    denom = dx1 * dy2 - dy1 * dx2
    if abs(denom) < 1e-6:
        return False, None
    rx, ry = q1[0] - p1[0], q1[1] - p1[1]
    t = (rx * dy2 - ry * dx2) / denom
    u = (rx * dy1 - ry * dx1) / denom
    if 0.05 < t < 0.95 and 0.05 < u < 0.95:
        return True, (round(p1[0] + t * dx1, 2), round(p1[1] + t * dy1, 2))
    return False, None


def _segment_intersects_rect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    rect: Rect,
) -> bool:
    return _geom_segment_intersects_rect(p1, p2, rect)


_MECH_OVERLAY_TEXT_TAGS: tuple[str, ...] = (
    "delta",
    "charge",
    "radical",
    "annot",
    "ts_mark",
    "bracket_charge",
    "curved_arrow_label",
)


def _is_embedded_text(t: ET.Element, parent_map: dict[ET.Element, ET.Element]) -> bool:
    """Return True if <t> is embedded inside an atom <n> or hidden <objecttag>."""
    cur = parent_map.get(t)
    while cur is not None:
        if cur.tag in ("n", "objecttag"):
            return True
        cur = parent_map.get(cur)
    return False


def _estimate_text_bbox(
    t: ET.Element,
    font_map: dict[str, str] | None = None,
    default_font: str = "Arial",
    default_size: float = 10.0,
    *,
    shrink_bbox: float = 1.0,
    prefer_measured: bool = False,
) -> Rect | None:
    if not prefer_measured:
        bb = element_bbox(t)
        if bb is not None and (bb.width > 1.0 or bb.height > 1.0):
            if shrink_bbox > 0.0 and bb.width > 4.0 and bb.height > 4.0:
                return Rect(
                    bb.left + shrink_bbox,
                    bb.top + shrink_bbox,
                    bb.right - shrink_bbox,
                    bb.bottom - shrink_bbox,
                )
            return bb
    tp = parse_floats(t.get("p"), 2)
    if tp is None:
        if prefer_measured:
            bb = element_bbox(t)
            if bb is not None and (bb.width > 1.0 or bb.height > 1.0):
                return bb
        return None
    raw_txt = "".join(t.itertext())
    if not raw_txt.strip():
        return None

    fmap = font_map or {}
    s_els = t.findall("s")
    max_fs = 0.0
    if s_els:
        run_specs: list[tuple] = []
        for s in s_els:
            stxt = s.text or ""
            if not stxt:
                continue
            try:
                sz = float(s.get("size") or default_size)
            except ValueError:
                sz = default_size
            try:
                face = int(s.get("face") or "0")
            except ValueError:
                face = 0
            max_fs = max(max_fs, sz)
            fid = s.get("font")
            fname = fmap.get(fid) if fid else None
            if fname:
                run_specs.append((stxt, face, fname, sz))
            else:
                run_specs.append((stxt, face, None, sz))
        font_sz = max_fs if max_fs > 0.0 else default_size
        w, _ = measure_runs(run_specs, default_font=default_font, font_size=font_sz)
    else:
        font_sz = default_size
        w, _ = measure_text_block(raw_txt, font_size=font_sz, font_name=default_font)

    w = max(2.0, w)
    n_lines = max(1, raw_txt.count("\n") + 1)
    just = (t.get("Justification") or "Left").strip()
    l, top, r, bot = text_bbox_from_baseline(
        tp[0], tp[1], w, font_sz, justification=just, n_lines=n_lines
    )
    return Rect(l, top, r, bot)


def _check_overlaps(
    root: ET.Element,
    frags: list[ET.Element],
    targets: set[ET.Element],
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element] | None = None,
    *,
    skip_text_text_overlap: bool = False,
) -> None:
    bonds_info: list[tuple[str, str, str, tuple[float, float], tuple[float, float]]] = []
    for frag in frags:
        if frag not in targets:
            continue
        pos_map: dict[str, tuple[float, float]] = {}
        for n in frag.findall("n"):
            nid = n.get("id")
            p = _node_pos(n)
            if nid and p:
                pos_map[nid] = p
        for b in frag.findall("b"):
            if b not in targets or _is_mech_partial_bond(b):
                continue
            bid = b.get("id") or ""
            a_id = b.get("B") or ""
            b_id = b.get("E") or ""
            pa = pos_map.get(a_id)
            pb = pos_map.get(b_id)
            if pa and pb:
                bonds_info.append((bid, a_id, b_id, pa, pb))

    # 1. 非共端点键段交叉
    for i in range(len(bonds_info)):
        bid1, a1, b1, p1, p2 = bonds_info[i]
        for j in range(i + 1, len(bonds_info)):
            bid2, a2, b2, q1, q2 = bonds_info[j]
            if a1 in (a2, b2) or b1 in (a2, b2):
                continue
            hit, cross_pt = _segments_intersect(p1, p2, q1, q2)
            if hit:
                ids = [x for x in (bid1, bid2) if x]
                issues.append(
                    LintIssue(
                        rule="overlap",
                        code="bond_crossing",
                        severity="warning",
                        message=f"化学键交叉：#{bid1 or '?'} 与 #{bid2 or '?'} 存在非成键交叉",
                        element_ids=ids,
                        pos=cross_pt,
                        fixable=False,
                    )
                )

    # 2. 非原子标签文本压键
    font_map = {
        str(f.get("id")): str(f.get("name") or "Arial")
        for f in root.findall("./fonttable/font")
        if f.get("id")
    }
    default_font = font_map.get(str(root.get("CaptionFont") or "3"), "Arial")
    try:
        default_size = float(root.get("CaptionSize") or 10.0)
    except ValueError:
        default_size = 10.0
    pmap = parent_map if parent_map is not None else {child: parent for parent in root.iter() for child in parent}
    standalone_texts: list[tuple[ET.Element, Rect, str]] = []
    for t in root.iter("t"):
        if t not in targets or _is_embedded_text(t, pmap):
            continue
        raw_txt = "".join(t.itertext()).strip()
        if not raw_txt:
            continue
        tbox_exact = _estimate_text_bbox(
            t,
            font_map=font_map,
            default_font=default_font,
            default_size=default_size,
            shrink_bbox=0.0,
        )
        if tbox_exact is not None:
            standalone_texts.append((t, tbox_exact, raw_txt))

        if _has_mech_tag(t, _MECH_OVERLAY_TEXT_TAGS):
            continue
        tbox = _estimate_text_bbox(
            t,
            font_map=font_map,
            default_font=default_font,
            default_size=default_size,
            shrink_bbox=1.0,
        )
        if tbox is None:
            continue
        hit_bids: list[str] = []
        for bid, _, _, p1, p2 in bonds_info:
            if _segment_intersects_rect(p1, p2, tbox):
                hit_bids.append(bid or "?")
        if hit_bids:
            tid = t.get("id") or ""
            preview = raw_txt[:16] + ("…" if len(raw_txt) > 16 else "")
            issues.append(
                LintIssue(
                    rule="overlap",
                    code="text_bond_overlap",
                    severity="warning",
                    message=f"文本「{preview}」(#{tid or '?'}) 与化学键 #{', #'.join(hit_bids)} 发生视觉重叠",
                    element_ids=([tid] if tid else []) + [b for b in hit_bids if b != "?"],
                    pos=(round(tbox.cx, 2), round(tbox.cy, 2)),
                    fixable=False,
                )
            )

    # 3. 独立文本两两视觉重叠（当 mech_cycle 启用时由 MECH-04 统一报告以避免重复）
    if skip_text_text_overlap:
        return
    for i in range(len(standalone_texts)):
        t1, b1, txt1 = standalone_texts[i]
        for j in range(i + 1, len(standalone_texts)):
            t2, b2, txt2 = standalone_texts[j]
            ox = min(b1.right, b2.right) - max(b1.left, b2.left)
            oy = min(b1.bottom, b2.bottom) - max(b1.top, b2.top)
            if ox > 0.8 and oy > 2.0 and (ox * oy) > 1.0:
                area = ox * oy
                id1 = t1.get("id") or ""
                id2 = t2.get("id") or ""
                p1 = txt1[:16] + ("…" if len(txt1) > 16 else "")
                p2 = txt2[:16] + ("…" if len(txt2) > 16 else "")
                cx = 0.5 * (max(b1.left, b2.left) + min(b1.right, b2.right))
                cy = 0.5 * (max(b1.top, b2.top) + min(b1.bottom, b2.bottom))
                issues.append(
                    LintIssue(
                        rule="overlap",
                        code="text_text_overlap",
                        severity="warning",
                        message=f"文本「{p1}」(#{id1 or '?'}) 与「{p2}」(#{id2 or '?'}) 发生重叠（约 {area:.1f} pt²）",
                        element_ids=[x for x in (id1, id2) if x],
                        pos=(round(cx, 2), round(cy, 2)),
                        fixable=False,
                    )
                )


# ============================================================ W2.4 出版级与 IUPAC 2008 规则引擎

_CLASSIC_LINT_RULES: tuple[str, ...] = ("valence", "topology", "label", "overlap")
_PUB_LINT_RULES: tuple[str, ...] = (
    "style_pub",
    "bond_geom",
    "label_iupac",
    "valence_iupac",
    "charge_stereo",
    "mech_cycle",
)
_DEFAULT_LINT_RULES: tuple[str, ...] = _CLASSIC_LINT_RULES + _PUB_LINT_RULES

_CORE_ROOT_STYLE_ATTRS: tuple[str, ...] = (
    "BondLength",
    "LineWidth",
    "BoldWidth",
    "BondSpacing",
    "HashSpacing",
    "MarginWidth",
    "ChainAngle",
)

_CJK_CHAR_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_LATIN_OR_DIGIT_RE = re.compile(r"[A-Za-z0-9]")
_GREEK_OR_HV_ONLY_RE = re.compile(r"^(?:h\u03bd|[\u0370-\u03ff\s\u00b0\u2022\u2212+\-0-9.,/()]+)$")
_DELTA_PLUS_RE = re.compile(r"\u03b4\s*\+")
_DELTA_MINUS_RE = re.compile(r"\u03b4\s*[-\u2212]")
_SHORT_DELTA_TOKEN_RE = re.compile(r"^\u03b4\s*[+\-\u2212]$")
_MULTICHARGE_CIRCLE_RE = re.compile(
    r"(?:(?P<n1>[2-9])\s*(?P<s1>[\u2295\u2296])"
    r"|(?P<s2>[\u2295\u2296])\s*(?P<n2>[2-9])"
    r"|(?P<pp>\u2295\s*\u2295)"
    r"|(?P<mm>\u2296\s*\u2296))"
)

_CJK_SANS_FONTS = frozenset({
    "microsoft yahei",
    "arial unicode ms",
    "simhei",
    "pingfang sc",
    "noto sans cjk sc",
    "noto sans sc",
    "source han sans",
    "source han sans cn",
    "source han sans sc",
    "heiti sc",
})
_SERIF_FONT_TOKENS = ("times", "georgia", "garamond", "cambria", "serif", "palatino", "symbol")

# 常见缩写基团原子组成（供无内嵌子 fragment 的缩写节点做质量守恒展开）
_ABBREV_FORMULAS: dict[str, dict[str, int]] = {
    "Me": {"C": 1, "H": 3},
    "Et": {"C": 2, "H": 5},
    "Pr": {"C": 3, "H": 7},
    "nPr": {"C": 3, "H": 7},
    "iPr": {"C": 3, "H": 7},
    "Bu": {"C": 4, "H": 9},
    "nBu": {"C": 4, "H": 9},
    "sBu": {"C": 4, "H": 9},
    "tBu": {"C": 4, "H": 9},
    "Ph": {"C": 6, "H": 5},
    "Bn": {"C": 7, "H": 7},
    "Bz": {"C": 7, "H": 5, "O": 1},
    "Ac": {"C": 2, "H": 3, "O": 1},
    "OMe": {"C": 1, "H": 3, "O": 1},
    "MeO": {"C": 1, "H": 3, "O": 1},
    "OEt": {"C": 2, "H": 5, "O": 1},
    "EtO": {"C": 2, "H": 5, "O": 1},
    "OAc": {"C": 2, "H": 3, "O": 2},
    "AcO": {"C": 2, "H": 3, "O": 2},
    "OH": {"O": 1, "H": 1},
    "HO": {"O": 1, "H": 1},
    "SH": {"S": 1, "H": 1},
    "HS": {"S": 1, "H": 1},
    "NH2": {"N": 1, "H": 2},
    "H2N": {"N": 1, "H": 2},
    "NH": {"N": 1, "H": 1},
    "CH3": {"C": 1, "H": 3},
    "H3C": {"C": 1, "H": 3},
    "CH2": {"C": 1, "H": 2},
    "H2C": {"C": 1, "H": 2},
    "CH": {"C": 1, "H": 1},
    "HC": {"C": 1, "H": 1},
    "CH4": {"C": 1, "H": 4},
    "CHO": {"C": 1, "H": 1, "O": 1},
    "OHC": {"C": 1, "H": 1, "O": 1},
    "COOH": {"C": 1, "H": 1, "O": 2},
    "HOOC": {"C": 1, "H": 1, "O": 2},
    "COOMe": {"C": 2, "H": 3, "O": 2},
    "MeOOC": {"C": 2, "H": 3, "O": 2},
    "COOEt": {"C": 3, "H": 5, "O": 2},
    "EtOOC": {"C": 3, "H": 5, "O": 2},
    "CN": {"C": 1, "N": 1},
    "NC": {"C": 1, "N": 1},
    "NO2": {"N": 1, "O": 2},
    "O2N": {"N": 1, "O": 2},
    "CF3": {"C": 1, "F": 3},
    "F3C": {"C": 1, "F": 3},
    "CCl3": {"C": 1, "Cl": 3},
    "Cl3C": {"C": 1, "Cl": 3},
    "OTs": {"C": 7, "H": 7, "O": 3, "S": 1},
    "TsO": {"C": 7, "H": 7, "O": 3, "S": 1},
    "Ts": {"C": 7, "H": 7, "O": 2, "S": 1},
    "OTf": {"C": 1, "F": 3, "O": 3, "S": 1},
    "TfO": {"C": 1, "F": 3, "O": 3, "S": 1},
    "OMs": {"C": 1, "H": 3, "O": 3, "S": 1},
    "MsO": {"C": 1, "H": 3, "O": 3, "S": 1},
    "TMS": {"C": 3, "H": 9, "Si": 1},
    "Boc": {"C": 5, "H": 9, "O": 2},
    "H2O": {"H": 2, "O": 1},
    "OH2": {"H": 2, "O": 1},
    "NH3": {"N": 1, "H": 3},
    "NH4": {"N": 1, "H": 4},
}

_MAIN_GROUP_VALENCE_E: dict[int, int] = {
    1: 1, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7,
    14: 4, 15: 5, 16: 6, 17: 7,
    33: 5, 34: 6, 35: 7, 52: 6, 53: 7,
}


def _ceil_half(v: float) -> float:
    return math.ceil(v * 2.0 - 1e-9) / 2.0


def _fmt_num_clean(v: float) -> str:
    return f"{float(v):g}"


def _font_map(root: ET.Element) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in root.findall("./fonttable/font"):
        fid = f.get("id")
        if fid:
            out[str(fid)] = str(f.get("name") or "").strip()
    return out


def _is_cjk_font_name(name: str) -> bool:
    low = (name or "").strip().lower()
    return low in _CJK_SANS_FONTS or any(
        tok in low for tok in ("yahei", "simhei", "arial unicode", "pingfang", "noto sans cjk", "source han")
    )


def _is_serif_font_name(name: str) -> bool:
    low = (name or "").strip().lower()
    return any(tok in low for tok in _SERIF_FONT_TOKENS)


def _infer_style_preset(root: ET.Element, style: str | StylePreset | None = None) -> StylePreset:
    if isinstance(style, StylePreset):
        return style
    if isinstance(style, str) and style.strip():
        return resolve_style(style) or get_style(style)

    fmap = _font_map(root)

    def _fattr(name: str) -> float | None:
        raw = root.get(name)
        if raw is None:
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    bl = _fattr("BondLength")
    lw = _fattr("LineWidth")
    lsz = _fattr("LabelSize")
    csz = _fattr("CaptionSize")
    bs = _fattr("BondSpacing")
    lfont = fmap.get(str(root.get("LabelFont") or ""), "").strip().lower()
    cfont = fmap.get(str(root.get("CaptionFont") or ""), "").strip().lower()
    if bl is None and lsz is None and csz is None and lw is None:
        return DEFAULT_STYLE

    page = root.find("page")
    dspace = ((page.get("DrawingSpace") if page is not None else "") or "").strip().lower()

    best_preset = DEFAULT_STYLE
    best_score = float("inf")
    for p in STYLE_PRESETS.values():
        score = 0.0
        if bl is not None:
            score += abs(bl - p.bond_length) * 3.0
        if lsz is not None:
            score += abs(lsz - p.label_size) * 2.5
        if csz is not None:
            score += abs(csz - p.caption_size) * 2.0
        if lw is not None:
            score += abs(lw - p.line_width) * 10.0
        if bs is not None:
            score += abs(bs - p.bond_spacing) * 0.5
        if lfont:
            score += 0.0 if lfont == p.label_font.strip().lower() else 4.0
        if cfont:
            score += 0.0 if cfont == p.caption_font.strip().lower() else 4.0
        if p.id in ("rsc", "rsc_2col") and dspace:
            want = str(p.cdxml_attrs.get("drawing_space") or "").lower()
            if want and want != dspace:
                score += 0.5
        if score < best_score:
            best_score = score
            best_preset = p
    return best_preset


def _doc_bond_length(root: ET.Element, frags: list[ET.Element], preset: StylePreset) -> float:
    raw = root.get("BondLength")
    if raw is not None:
        try:
            val = float(raw)
            if val > 1.0:
                return val
        except ValueError:
            pass
    lens: list[float] = []
    for frag in frags:
        pos = {n.get("id"): _node_pos(n) for n in frag.findall("n") if n.get("id")}
        for b in frag.findall("b"):
            if _is_mech_partial_bond(b) or (b.get("Display") or "").strip() == "Dash":
                continue
            pa = pos.get(b.get("B") or "")
            pb = pos.get(b.get("E") or "")
            if pa and pb:
                d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                if d > 1.0:
                    lens.append(d)
    return statistics.median(lens) if lens else preset.bond_length


def _has_ancestor_tag(el: ET.Element, parent_map: dict[ET.Element, ET.Element], tags: tuple[str, ...]) -> bool:
    cur = parent_map.get(el)
    while cur is not None:
        if cur.tag in tags:
            return True
        cur = parent_map.get(cur)
    return False


def _in_cycle_block(el: ET.Element, parent_map: dict[ET.Element, ET.Element]) -> bool:
    if _has_mech_tag(el, ("cycle_block",)):
        return True
    cur = parent_map.get(el)
    while cur is not None:
        if _has_mech_tag(cur, ("cycle_block",)):
            return True
        cur = parent_map.get(cur)
    return False


def _node_label_metrics(
    n: ET.Element,
    fmap: dict[str, str],
    label_font: str,
    label_size: float,
) -> tuple[str, float, float] | None:
    """若原子 `<n>` 渲染可见标签（显式 `<t>` 或原生杂原子/单碳），返回 `(text, width_pt, height_pt)`，否则返回 None。"""
    t = n.find("t")
    if t is not None:
        raw = "".join(t.itertext()).strip()
        if raw:
            s_els = t.findall("s")
            if s_els:
                run_specs: list[tuple] = []
                max_sz = 0.0
                for s in s_els:
                    stxt = s.text or ""
                    if not stxt:
                        continue
                    try:
                        sz = float(s.get("size") or label_size)
                    except ValueError:
                        sz = label_size
                    try:
                        face = int(s.get("face") or "96")
                    except ValueError:
                        face = FACE_FORMULA
                    max_sz = max(max_sz, sz)
                    fname = fmap.get(str(s.get("font") or ""))
                    run_specs.append((stxt, face, fname or None, sz))
                eff_sz = max_sz if max_sz > 0.0 else label_size
                w, h = measure_runs(run_specs, default_font=label_font, font_size=eff_sz)
            else:
                w, h = measure_text_block(raw, font_size=label_size, font_name=label_font, face=FACE_FORMULA)
            return raw, w, h

    try:
        z = int(n.get("Element") or "6")
    except ValueError:
        z = 6
    num_h_raw = n.get("NumHydrogens")
    if z == 6 and num_h_raw is None:
        return None
    sym = _elem_symbol_from_z(z)
    h_cnt = 0
    if num_h_raw is not None:
        try:
            h_cnt = max(0, int(num_h_raw))
        except ValueError:
            h_cnt = 0
    if z == 6 and h_cnt == 0:
        return None
    if h_cnt == 0:
        txt = sym
    elif h_cnt == 1:
        txt = f"{sym}H"
    else:
        txt = f"{sym}H{h_cnt}"
    w = measure_run_width(txt, font_name=label_font, font_size=label_size, face=FACE_FORMULA)
    h = 1.05 * label_size
    return txt, w, h


def _half_extent_along_bond(w: float, h: float, ux: float, uy: float) -> float:
    ax = abs(ux)
    ay = abs(uy)
    cands: list[float] = []
    if ax > 1e-6:
        cands.append((0.5 * w) / ax)
    if ay > 1e-6:
        cands.append((0.5 * h) / ay)
    return min(cands) if cands else 0.5 * w


def _node_visual_bbox(
    n: ET.Element,
    fmap: dict[str, str],
    label_font: str,
    label_size: float,
) -> BBox | None:
    p = _node_pos(n)
    if p is None:
        return None
    t = n.find("t")
    if t is not None and "".join(t.itertext()).strip():
        tb = _estimate_text_bbox(t, font_map=fmap, default_font=label_font, default_size=label_size, shrink_bbox=0.0)
        if tb is not None:
            raw_t = "".join(t.itertext()).strip()
            # 原子标签多为大写元素符号（如 O−、HO、Br），去除无下伸字母时的字体基线下伸余量，避免虚增括号底部裁剪误报
            has_desc = any(ch in "gjpqy0123456789" for ch in raw_t)
            eff_bot = tb.bottom if has_desc else min(tb.bottom, p[1] + 0.45 * label_size)
            eff_top = min(tb.top, p[1] - 0.40 * label_size)
            return BBox(tb.left, eff_top, tb.right, max(eff_top + 1.0, eff_bot))
    info = _node_label_metrics(n, fmap, label_font, label_size)
    if info is not None:
        _, w, h = info
        return BBox(p[0] - 0.5 * w, p[1] - 0.5 * h, p[0] + 0.5 * w, p[1] + 0.5 * h)
    return BBox(p[0], p[1], p[0], p[1])


def _fragment_visual_bbox(
    frag: ET.Element,
    fmap: dict[str, str],
    label_font: str,
    label_size: float,
) -> BBox | None:
    box: BBox | None = None
    for n in frag.findall("n"):
        nb = _node_visual_bbox(n, fmap, label_font, label_size)
        if nb is not None:
            box = nb if box is None else box.union(nb)
    return box


def _point_to_bbox_dist(pt: tuple[float, float], box: BBox) -> float:
    dx = max(0.0, box.left - pt[0], pt[0] - box.right)
    dy = max(0.0, box.top - pt[1], pt[1] - box.bottom)
    return math.hypot(dx, dy)


def _segment_clip_rect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    rect: Rect | BBox,
) -> tuple[float, float] | None:
    """Liang-Barsky 线段裁剪，返回落在矩形内的参数区间 (t0, t1) ∈ [0,1]，不相交返回 None。"""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, p1[0] - rect.left),
        (dx, rect.right - p1[0]),
        (-dy, p1[1] - rect.top),
        (dy, rect.bottom - p1[1]),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (t0, t1) if t0 <= t1 else None


def _edge_in_cycle(adj: dict[str, set[str]], u: str, v: str) -> bool:
    seen = {u}
    stack = [u]
    while stack:
        cur = stack.pop()
        for nb in adj.get(cur, ()):
            if (cur == u and nb == v) or (cur == v and nb == u):
                continue
            if nb == v:
                return True
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return False


def _smallest_rings_for_edge(adj: dict[str, set[str]], u: str, v: str, max_ring: int = 8) -> list[list[str]]:
    """返回包含边 (u, v) 的全部最短简单环（长度 <= max_ring），支持稠环双侧判定。"""
    # BFS 求去掉 (u, v) 后的最短路径集合
    dist: dict[str, int] = {u: 0}
    parents: dict[str, list[str]] = {u: []}
    q: deque[str] = deque([u])
    found_len: int | None = None
    while q:
        cur = q.popleft()
        d = dist[cur]
        if found_len is not None and d >= found_len:
            continue
        if d >= max_ring - 1:
            continue
        for nb in adj.get(cur, ()):
            if (cur == u and nb == v) or (cur == v and nb == u):
                continue
            nd = d + 1
            if nb == v:
                if found_len is None or nd <= found_len:
                    found_len = nd
                    parents.setdefault(v, []).append(cur)
                continue
            if nb not in dist:
                dist[nb] = nd
                parents[nb] = [cur]
                q.append(nb)
            elif dist[nb] == nd:
                parents[nb].append(cur)
    if found_len is None:
        return []
    rings: list[list[str]] = []

    def _backtrack(node: str, path: list[str]) -> None:
        if node == u:
            rings.append(list(reversed(path)))
            return
        for p in parents.get(node, ()):
            if p not in path:
                _backtrack(p, path + [p])

    _backtrack(v, [v])
    return rings


def _is_bridged_or_cage(adj: dict[str, set[str]]) -> bool:
    """判断分子图是否含桥环/笼状多环结构（存在两非直连桥头原子且有 >= 3 条独立路径）。"""
    ring_deg: dict[str, int] = {nid: 0 for nid in adj}
    for u, nbrs in adj.items():
        for v in nbrs:
            if u < v and _edge_in_cycle(adj, u, v):
                ring_deg[u] += 1
                ring_deg[v] += 1
    bridgeheads = [nid for nid, rd in ring_deg.items() if rd >= 3]
    if len(bridgeheads) < 2:
        return False
    # 若存在一对不直接相邻的桥头原子，或任意单边属于 >= 3 个最短环，则视为桥环/笼状结构
    for i in range(len(bridgeheads)):
        a = bridgeheads[i]
        for j in range(i + 1, len(bridgeheads)):
            b = bridgeheads[j]
            if b not in adj.get(a, ()):
                # 检查 a、b 是否在 4 步内连通（如降冰片烷/金刚烷/双环[2.2.2]辛烷）
                d = _bfs_shortest_path({k: list(v) for k, v in adj.items()}, a, b, max_depth=4)
                if d is not None and d <= 3:
                    return True
    return False


def _is_straight_reaction_arrow(ar: ET.Element) -> bool:
    if ar.get("AngularSize") is not None or ar.get("Center3D") is not None:
        return False
    if (ar.get("LineType") or "").strip() == "Dashed" and not ar.get("ArrowheadHead") and not ar.get("ArrowheadTail"):
        return False
    return bool(ar.get("ArrowheadHead") or ar.get("ArrowheadTail") or ar.get("ArrowheadType"))


def _is_curved_mech_arrow(ar: ET.Element) -> bool:
    return ar.get("AngularSize") is not None and _has_mech_tag(ar, ("curved_arrow",))


def _arc_sample_points(ar: ET.Element, steps: int = 15) -> list[tuple[float, float]] | None:
    tail = parse_floats(ar.get("Tail3D"), 2)
    ctr = parse_floats(ar.get("Center3D"), 2)
    ang_raw = ar.get("AngularSize")
    if tail is None or ctr is None or ang_raw is None:
        return None
    try:
        ang_deg = float(ang_raw)
    except ValueError:
        return None
    radius = math.hypot(tail[0] - ctr[0], tail[1] - ctr[1])
    if radius < 1e-4:
        return None
    start_ang = math.atan2(tail[1] - ctr[1], tail[0] - ctr[0])
    sweep_rad = -math.radians(ang_deg)
    return [(p.x, p.y) for p in _geom_arc_points((ctr[0], ctr[1]), radius, start_ang, sweep_rad, steps=steps)]


# ------------------------------------------------------------ 规则组 5：style_pub (PUB-01 ~ PUB-06)
def _resolve_colortable_used_entries(
    root: ET.Element,
    targets: set[ET.Element],
) -> tuple[list[tuple[int, float, float, float]], set[int]]:
    """解析 `<colortable>` RGB 项及文档实际引用的色表下标（兼容 CDXML 2-based 与 0-based 索引）。"""
    ct = root.find("colortable")
    if ct is None:
        return [], set()
    colors: list[tuple[int, float, float, float]] = []
    for idx, c in enumerate(ct.findall("color")):
        try:
            r = float(c.get("r") or "0")
            g = float(c.get("g") or "0")
            b = float(c.get("b") or "0")
            colors.append((idx, r, g, b))
        except ValueError:
            continue
    if not colors:
        return [], set()

    raw_refs: set[int] = set()
    for el in root.iter():
        if el not in targets:
            continue
        raw = el.get("color")
        if raw is not None and raw.strip().isdigit():
            raw_refs.add(int(raw.strip()))
    if not raw_refs:
        return colors, set()

    def _is_achromatic(rgb: tuple[int, float, float, float]) -> bool:
        _, r, g, b = rgb
        return (r > 0.96 and g > 0.96 and b > 0.96) or (r < 0.04 and g < 0.04 and b < 0.04)

    # 判断索引模式：标准 CDXML 索引 0=bg, 1=fg, 2=colors[0]；若所有 >=2 引用都在 len(colors) 内且
    # 存在某 c>=2 在 2-based 下落到纯白/纯黑而在 0-based 下落到彩色项，则按 0-based 解析
    use_zero_based = False
    ge2 = [c for c in raw_refs if c >= 2]
    if ge2 and all(c < len(colors) for c in ge2):
        for c in ge2:
            if _is_achromatic(colors[c - 2]) and not _is_achromatic(colors[c]):
                use_zero_based = True
                break

    used_indices: set[int] = set()
    for c in ge2:
        idx = c if use_zero_based else (c - 2)
        if 0 <= idx < len(colors):
            used_indices.add(idx)
    return colors, used_indices


def _check_style_pub(
    root: ET.Element,
    targets: set[ET.Element],
    preset: StylePreset,
    scope_applied: str,
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element],
    *,
    explicit_style_pub: bool = False,
) -> None:
    fmap = _font_map(root)
    s_pub = float(preset.publisher_constraints.get("nominal_scale", 1.0))
    pub_font_floor = max(5.0, float(preset.publisher_constraints.get("min_final_font_pt", 5.0)))
    raw_line_floor = float(preset.publisher_constraints.get("min_final_line_pt", 0.5))
    eff_line_floor = min(raw_line_floor, preset.line_width * s_pub)
    double_col_pt = float(preset.publisher_constraints.get("double_col_pt", 504.0))

    try:
        root_label_sz = float(root.get("LabelSize") or preset.label_size)
    except ValueError:
        root_label_sz = preset.label_size
    try:
        root_caption_sz = float(root.get("CaptionSize") or preset.caption_size)
    except ValueError:
        root_caption_sz = preset.caption_size
    default_font = fmap.get(str(root.get("CaptionFont") or "3"), preset.caption_font) or preset.caption_font

    # PUB-01: font_below_floor
    latin_fonts: dict[str, str] = {}
    t_all = list(root.iter("t"))
    for t_idx, t in enumerate(t_all):
        if t not in targets or _has_ancestor_tag(t, parent_map, ("objecttag",)) or _in_stoich_scope(t, parent_map):
            continue
        in_node = parent_map.get(t) is not None and parent_map[t].tag == "n"
        def_sz = root_label_sz if in_node else root_caption_sz
        def_fid = str(root.get("LabelFont" if in_node else "CaptionFont") or "3")
        tid = t.get("id") or ""
        min_bad: tuple[float, float, float] | None = None  # (sz, final_sz, target_sz)

        for s in t.findall("s"):
            stxt = s.text or ""
            if not stxt.strip():
                continue
            try:
                sz = float(s.get("size") or def_sz)
            except ValueError:
                sz = def_sz
            try:
                face = int(s.get("face") or "0")
            except ValueError:
                face = 0
            fac = 0.75 if (face & FACE_FORMULA) in (FACE_SUBSCRIPT, FACE_SUPERSCRIPT) else 1.0
            min_eff = pub_font_floor * fac
            final_sz = sz * s_pub
            if final_sz < min_eff - 0.05:
                tgt_sz = _ceil_half(min_eff / s_pub)
                if min_bad is None or final_sz < min_bad[1]:
                    min_bad = (sz, final_sz, tgt_sz)

            # Collect Latin font families for PUB-04
            fid = str(s.get("font") or def_fid)
            fname = fmap.get(fid, "").strip()
            if fname and not _is_cjk_font_name(fname) and not _CJK_CHAR_RE.search(stxt):
                stripped = stxt.strip()
                if _LATIN_OR_DIGIT_RE.search(stripped) and not _GREEK_OR_HV_ONLY_RE.match(stripped):
                    latin_fonts[fname.lower()] = fname

        if min_bad is not None:
            sz, final_sz, tgt_sz = min_bad
            tp = parse_floats(t.get("p"), 2)
            issues.append(
                LintIssue(
                    rule="style_pub",
                    rule_id="PUB-01",
                    code="font_below_floor",
                    severity="error",
                    message=(
                        f"文本 #{tid or t_idx} 字号 {sz:g} pt 缩印后为 {final_sz:.2f} pt，"
                        f"低于 {preset.name} 底线 {pub_font_floor:g} pt（建议提升至 {tgt_sz:g} pt）"
                    ),
                    element_ids=[tid] if tid else [],
                    pos=(round(tp[0], 2), round(tp[1], 2)) if tp else None,
                    fixable=True,
                    fix_data={
                        "text_id": tid,
                        "t_order": t_idx,
                        "s_pub": s_pub,
                        "pub_font_floor": pub_font_floor,
                        "default_size": def_sz,
                    },
                )
            )

    # PUB-02: line_below_floor
    if scope_applied == "all" and root.get("LineWidth") is not None:
        try:
            rlw = float(root.get("LineWidth") or preset.line_width)
        except ValueError:
            rlw = preset.line_width
        if rlw * s_pub < eff_line_floor - 0.02:
            issues.append(
                LintIssue(
                    rule="style_pub",
                    rule_id="PUB-02",
                    code="line_below_floor",
                    severity="error",
                    message=(
                        f"根节点 LineWidth={rlw:g} pt 缩印后为 {rlw * s_pub:.3f} pt，"
                        f"低于 {preset.name} 线宽底线 {eff_line_floor:g} pt（建议重置为 {preset.line_width:g} pt）"
                    ),
                    element_ids=[],
                    pos=None,
                    fixable=True,
                    fix_data={"target": "root", "target_lw": preset.line_width},
                )
            )

    for tag_name in ("b", "arrow", "graphic"):
        for idx_el, el in enumerate(root.iter(tag_name)):
            if el not in targets or el.get("LineWidth") is None:
                continue
            if (el.get("SupersededBy") or "").strip():
                # ChemDraw 导出的旧版兼容影子元素（如 <graphic SupersededBy="<arrow_id>">），已被新元素取代并由同一循环审计
                continue
            try:
                lw = float(el.get("LineWidth") or preset.line_width)
            except ValueError:
                continue
            eid = el.get("id") or ""
            is_curved = tag_name == "arrow" and _is_curved_mech_arrow(el)
            if is_curved:
                # W2.2 弯箭头合法降重 0.70*LW（豁免 >= max(0.25, 0.60*LW)），仅拦极细发丝线
                if lw >= 0.60 * preset.line_width - 1e-4 and lw >= 0.25 - 1e-4:
                    continue
                target_lw = round(max(0.25, 0.70 * preset.line_width), 3)
            else:
                if lw * s_pub >= eff_line_floor - 0.02:
                    continue
                target_lw = preset.line_width
            bb = element_bbox(el)
            issues.append(
                LintIssue(
                    rule="style_pub",
                    rule_id="PUB-02",
                    code="line_below_floor",
                    severity="error",
                    message=(
                        f"<{tag_name}> #{eid or idx_el} 线宽 {lw:g} pt 低于出版底线"
                        f"（建议重置为 {target_lw:g} pt）"
                    ),
                    element_ids=[eid] if eid else [],
                    pos=(round(bb.cx, 2), round(bb.cy, 2)) if bb else None,
                    fixable=True,
                    fix_data={"target": tag_name, "element_id": eid, "el_order": idx_el, "target_lw": target_lw},
                )
            )

    # PUB-03: exceeds_column_width
    if scope_applied == "all":
        boxes: list[BBox] = []
        for n in root.iter("n"):
            if _is_embedded_text(n, parent_map):
                continue
            p = _node_pos(n)
            if p:
                boxes.append(BBox(p[0], p[1], p[0], p[1]))
        for ar in root.iter("arrow"):
            bb = parse_floats(ar.get("BoundingBox"), 4)
            if bb:
                boxes.append(BBox.from_coords(*bb))
            else:
                pts = [p for a in ("Head3D", "Tail3D") if (p := parse_floats(ar.get(a), 2)) is not None]
                if pts:
                    boxes.append(BBox.from_points([(p[0], p[1]) for p in pts]))
        for gr in root.iter("graphic"):
            bb = parse_floats(gr.get("BoundingBox"), 4)
            if bb:
                boxes.append(BBox.from_coords(*bb))
        for t in t_all:
            if _is_embedded_text(t, parent_map):
                continue
            tb = _estimate_text_bbox(
                t, font_map=fmap, default_font=default_font, default_size=root_caption_sz, shrink_bbox=0.0
            )
            if tb is not None:
                boxes.append(BBox(tb.left, tb.top, tb.right, tb.bottom))
        if boxes:
            union = boxes[0]
            for bx in boxes[1:]:
                union = union.union(bx)
            if union.width > double_col_pt + 1.0:
                excess = union.width - double_col_pt
                scale_pct = int(round((double_col_pt / union.width) * 100.0))
                issues.append(
                    LintIssue(
                        rule="style_pub",
                        rule_id="PUB-03",
                        code="exceeds_column_width",
                        severity="warning",
                        message=(
                            f"整页内容宽度 {union.width:.1f} pt 超出 {preset.name} 双栏上限 {double_col_pt:.1f} pt"
                            f"（超出 {excess:.1f} pt），建议折行或缩放至 {scale_pct}%"
                        ),
                        element_ids=[],
                        pos=(round(union.cx, 2), round(union.cy, 2)),
                        fixable=False,
                    )
                )

    # PUB-04: mixed_font_families
    if preset.label_font.strip().lower() == preset.caption_font.strip().lower() and len(latin_fonts) > 1:
        names_sorted = sorted(latin_fonts.values())
        issues.append(
            LintIssue(
                rule="style_pub",
                rule_id="PUB-04",
                code="mixed_font_families",
                severity="warning",
                message=f"单图混用多种西文字体（{', '.join(names_sorted)}），建议统一为 {preset.caption_font}",
                element_ids=[],
                pos=None,
                fixable=True,
                fix_data={"target_font": preset.caption_font},
            )
        )

    # PUB-05: red_green_colorblind_clash
    colors, used_indices = _resolve_colortable_used_entries(root, targets)
    red_idxs = [
        idx for idx, r, g, b in colors
        if idx in used_indices and r > 0.65 and g < 0.35 and b < 0.35
    ]
    green_idxs = [
        idx for idx, r, g, b in colors
        if idx in used_indices and g > 0.50 and r < 0.35 and b < 0.45
    ]
    if red_idxs and green_idxs:
        issues.append(
            LintIssue(
                rule="style_pub",
                rule_id="PUB-05",
                code="red_green_colorblind_clash",
                severity="warning",
                message="检测到红/绿纯色直接配对（对红绿色盲不友好），建议重映射至 Okabe–Ito 色盲安全调色板",
                element_ids=[],
                pos=None,
                fixable=True,
                fix_data={"red_indices": red_idxs, "green_indices": green_idxs},
            )
        )

    # PUB-06: root_missing_style_attrs（选区模式严禁触碰根节点）
    if scope_applied == "all":
        has_doc_style_meta = (
            explicit_style_pub
            or root.find("fonttable") is not None
            or any(
                root.get(a) is not None
                for a in (
                    "CreationProgram", "LineWidth", "BoldWidth", "BondSpacing",
                    "HashSpacing", "MarginWidth", "ChainAngle", "LabelSize", "CaptionSize",
                )
            )
        )
        if has_doc_style_meta:
            missing = [a for a in _CORE_ROOT_STYLE_ATTRS if root.get(a) is None]
            if missing:
                issues.append(
                    LintIssue(
                        rule="style_pub",
                        rule_id="PUB-06",
                        code="root_missing_style_attrs",
                        severity="warning",
                        message=f"<CDXML> 根节点缺少核心样式属性：{', '.join(missing)}",
                        element_ids=[],
                        pos=None,
                        fixable=True,
                        fix_data={"missing_attrs": missing, "preset_id": preset.id},
                    )
                )


# ------------------------------------------------------------ 规则组 6：bond_geom (GR1-01 ~ GR1-08)
def _check_bond_geom(
    root: ET.Element,
    frags: list[ET.Element],
    targets: set[ET.Element],
    preset: StylePreset,
    bl: float,
    scope_applied: str,
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element],
    *,
    explicit_bond_geom: bool = False,
) -> None:
    fmap = _font_map(root)
    label_font = fmap.get(str(root.get("LabelFont") or "3"), preset.label_font) or preset.label_font
    try:
        label_size = float(root.get("LabelSize") or preset.label_size)
    except ValueError:
        label_size = preset.label_size
    try:
        margin_w = float(root.get("MarginWidth") or preset.margin_width)
    except ValueError:
        margin_w = preset.margin_width
    try:
        hash_sp = float(root.get("HashSpacing") or preset.hash_spacing)
    except ValueError:
        hash_sp = preset.hash_spacing

    # GR1-02: bond_width_font_mismatch
    if scope_applied == "all" and (root.get("LineWidth") is not None or explicit_bond_geom):
        try:
            lw = float(root.get("LineWidth") or preset.line_width)
        except ValueError:
            lw = preset.line_width
        s_h = 0.085 * label_size
        if lw > 4.0 * s_h + 1e-4 or lw < 0.25 * s_h - 1e-4:
            issues.append(
                LintIssue(
                    rule="bond_geom",
                    rule_id="GR1-02",
                    code="bond_width_font_mismatch",
                    severity="warning",
                    message=(
                        f"键宽 LineWidth={lw:g} pt 与字号 {label_size:g} pt 笔画宽（约 {s_h:.2f} pt）失配"
                        f"（应位于 [{0.25 * s_h:.2f}, {4.0 * s_h:.2f}] pt）"
                    ),
                    element_ids=[],
                    pos=None,
                    fixable=True,
                    fix_data={"target": "root", "target_lw": preset.line_width},
                )
            )

    # GR1-04: double_bond_spacing_wide (root)
    if scope_applied == "all" and root.get("BondSpacing") is not None:
        try:
            root_bs = float(root.get("BondSpacing") or preset.bond_spacing)
        except ValueError:
            root_bs = preset.bond_spacing
        if root_bs > 33.0 + 1e-4 or root_bs < 8.0 - 1e-4:
            issues.append(
                LintIssue(
                    rule="bond_geom",
                    rule_id="GR1-04",
                    code="double_bond_spacing_wide",
                    severity="error",
                    message=(
                        f"根节点双键间距 BondSpacing={root_bs:g}% 超出 IUPAC GR-1.6 允许范围 [8%, 33%]"
                        f"（建议重置为 {preset.bond_spacing:g}%）"
                    ),
                    element_ids=[],
                    pos=None,
                    fixable=True,
                    fix_data={"target": "root", "target_bs": preset.bond_spacing},
                )
            )

    min_partial_vis = max(0.70 * bl, 3.0 * hash_sp)
    vis_bond_threshold = max(0.70 * bl, 10.0 * (bl / 14.4))

    for frag in frags:
        if frag not in targets:
            continue
        in_coord = _in_coord_scope(frag, parent_map)
        in_ts = _in_mech_ts_scope(frag, parent_map)

        node_by_id: dict[str, ET.Element] = {}
        pos_by_id: dict[str, tuple[float, float]] = {}
        z_by_id: dict[str, int] = {}
        lbl_by_id: dict[str, tuple[str, float, float]] = {}
        for n in frag.findall("n"):
            nid = n.get("id")
            if not nid:
                continue
            node_by_id[nid] = n
            p = _node_pos(n)
            if p is not None:
                pos_by_id[nid] = p
            try:
                z_by_id[nid] = int(n.get("Element") or "6")
            except ValueError:
                z_by_id[nid] = 6
            info = _node_label_metrics(n, fmap, label_font, label_size)
            if info is not None:
                lbl_by_id[nid] = info

        cov_adj: dict[str, set[str]] = {nid: set() for nid in node_by_id}
        cov_bonds: list[tuple[ET.Element, str, str, float, float]] = []

        for b in frag.findall("b"):
            if b not in targets:
                continue
            bid = b.get("id") or ""
            a_id = b.get("B") or ""
            b_id = b.get("E") or ""
            if a_id not in pos_by_id or b_id not in pos_by_id:
                continue
            pa, pb = pos_by_id[a_id], pos_by_id[b_id]
            d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            order = _parse_bond_order(b)
            disp = (b.get("Display") or "").strip()

            # GR1-04: per-bond BondSpacing on double bonds
            if abs(order - 2.0) < 0.1 and b.get("BondSpacing") is not None:
                try:
                    bbs = float(b.get("BondSpacing") or preset.bond_spacing)
                except ValueError:
                    bbs = preset.bond_spacing
                if bbs > 33.0 + 1e-4 or bbs < 8.0 - 1e-4:
                    issues.append(
                        LintIssue(
                            rule="bond_geom",
                            rule_id="GR1-04",
                            code="double_bond_spacing_wide",
                            severity="error",
                            message=f"双键 #{bid or '?'} BondSpacing={bbs:g}% 超出 [8%, 33%]",
                            element_ids=[bid] if bid else [],
                            pos=_mid_pos(pa, pb),
                            fixable=True,
                            fix_data={"target": "bond", "bond_id": bid, "target_bs": preset.bond_spacing},
                        )
                    )

            # GR1-05: partial_bond_too_short on <b Display="Dash">
            is_partial = _is_mech_partial_bond(b) or disp == "Dash"
            if is_partial:
                if not in_coord and d > 1e-6:
                    ux, uy = (pb[0] - pa[0]) / d, (pb[1] - pa[1]) / d
                    ha = _half_extent_along_bond(lbl_by_id[a_id][1], lbl_by_id[a_id][2], ux, uy) + margin_w if a_id in lbl_by_id else 0.0
                    hb = _half_extent_along_bond(lbl_by_id[b_id][1], lbl_by_id[b_id][2], ux, uy) + margin_w if b_id in lbl_by_id else 0.0
                    l_vis = d - ha - hb
                    if l_vis < min_partial_vis - 0.1:
                        issues.append(
                            LintIssue(
                                rule="bond_geom",
                                rule_id="GR1-05",
                                code="partial_bond_too_short",
                                severity="warning",
                                message=(
                                    f"部分键 #{bid or '?'} 可见虚线长 {l_vis:.1f} pt < {min_partial_vis:.1f} pt"
                                    "（IUPAC GR-1.8 要求清晰可辨且 >= 3 虚点）"
                                ),
                                element_ids=[bid] if bid else [a_id, b_id],
                                pos=_mid_pos(pa, pb),
                                fixable=False,
                            )
                        )
                continue

            cov_adj[a_id].add(b_id)
            cov_adj[b_id].add(a_id)
            cov_bonds.append((b, a_id, b_id, d, order))

        # GR1-07: visible_bond_starved（仅检查非环有机共价键，豁免环键与金属配位键）
        if not in_coord:
            for b, a_id, b_id, d, _ in cov_bonds:
                if a_id not in lbl_by_id or b_id not in lbl_by_id or d <= 1e-6:
                    continue
                if z_by_id.get(a_id, 6) in _ALL_METALS or z_by_id.get(b_id, 6) in _ALL_METALS:
                    continue
                if _edge_in_cycle(cov_adj, a_id, b_id):
                    continue
                pa, pb = pos_by_id[a_id], pos_by_id[b_id]
                ux, uy = (pb[0] - pa[0]) / d, (pb[1] - pa[1]) / d
                la, wa, ha = lbl_by_id[a_id]
                lb, wb, hb = lbl_by_id[b_id]
                vis = d - _half_extent_along_bond(wa, ha, ux, uy) - _half_extent_along_bond(wb, hb, ux, uy) - 2.0 * margin_w
                if vis < vis_bond_threshold - 0.20:
                    bid = b.get("id") or ""
                    issues.append(
                        LintIssue(
                            rule="bond_geom",
                            rule_id="GR1-07",
                            code="visible_bond_starved",
                            severity="error",
                            message=(
                                f"带标签键 {la}—{lb} (#{bid or '?'}) 可见键长仅 {vis:.2f} pt < {vis_bond_threshold:.2f} pt"
                                "，建议局部拉长该键"
                            ),
                            element_ids=[bid] if bid else [a_id, b_id],
                            pos=_mid_pos(pa, pb),
                            fixable=False,
                        )
                    )

        # GR1-01: bond_length_inconsistent
        if not in_coord and not in_ts and not _is_bridged_or_cage(cov_adj):
            non_metal_bonds = [
                (b, a_id, b_id, d)
                for b, a_id, b_id, d, _ in cov_bonds
                if d > 0.1 and z_by_id.get(a_id, 6) not in _ALL_METALS and z_by_id.get(b_id, 6) not in _ALL_METALS
            ]
            if len(non_metal_bonds) >= 3:
                l_med = statistics.median(d for _, _, _, d in non_metal_bonds)
                if l_med > 1.0:
                    for b, a_id, b_id, d in non_metal_bonds:
                        both_labeled = a_id in lbl_by_id and b_id in lbl_by_id
                        if both_labeled and d > l_med:
                            continue  # 豁免 W2.1 双标签可见键长保护性拉长
                        if d < 0.65 * l_med or d > 1.45 * l_med:
                            bid = b.get("id") or ""
                            issues.append(
                                LintIssue(
                                    rule="bond_geom",
                                    rule_id="GR1-01",
                                    code="bond_length_inconsistent",
                                    severity="warning",
                                    message=(
                                        f"化学键 #{bid or '?'} 长度 {d:.1f} pt 明显偏离片段中位键长 {l_med:.1f} pt"
                                        "（超出 [0.65×, 1.45×]）"
                                    ),
                                    element_ids=[bid] if bid else [a_id, b_id],
                                    pos=_mid_pos(pos_by_id[a_id], pos_by_id[b_id]),
                                    fixable=False,
                                )
                            )

        # GR1-03: short_terminal_bond
        if not in_coord:
            for b, a_id, b_id, d, order in cov_bonds:
                if abs(order - 1.0) > 0.1 or d >= 0.55 * bl:
                    continue
                term_hit = False
                for eid in (a_id, b_id):
                    n_el = node_by_id[eid]
                    if (
                        len(cov_adj[eid]) == 1
                        and _is_unlabeled_neutral_carbon(n_el)
                        and not n_el.get("Radical")
                        and not n_el.get("NumHydrogens")
                    ):
                        term_hit = True
                        break
                if term_hit:
                    bid = b.get("id") or ""
                    issues.append(
                        LintIssue(
                            rule="bond_geom",
                            rule_id="GR1-03",
                            code="short_terminal_bond",
                            severity="warning",
                            message=f"末端单键 #{bid or '?'} 长度仅 {d:.1f} pt < {0.55 * bl:.1f} pt，易误判为负号或残线",
                            element_ids=[bid] if bid else [a_id, b_id],
                            pos=_mid_pos(pos_by_id[a_id], pos_by_id[b_id]),
                            fixable=False,
                        )
                    )

        # GR1-06: ring_double_bond_outside
        for b, a_id, b_id, d, order in cov_bonds:
            if abs(order - 2.0) > 0.1:
                continue
            dpos = (b.get("DoublePosition") or "").strip()
            if dpos not in ("Left", "Right"):
                continue
            rings = _smallest_rings_for_edge(cov_adj, a_id, b_id, max_ring=8)
            if not rings:
                continue
            pa, pb = pos_by_id[a_id], pos_by_id[b_id]
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            mx, my = 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])
            # 屏幕 Y 向下坐标系下，面向 B->E 的左侧法向为 (dy, -dx)
            points_inside_any = False
            for ring in rings:
                pts = [pos_by_id[rid] for rid in ring if rid in pos_by_id]
                if len(pts) < 3:
                    continue
                cx = sum(p[0] for p in pts) / len(pts)
                cy = sum(p[1] for p in pts) / len(pts)
                dot_left = (cx - mx) * dy + (cy - my) * (-dx)
                if (dpos == "Left" and dot_left > 1e-3) or (dpos == "Right" and dot_left < -1e-3):
                    points_inside_any = True
                    break
            if not points_inside_any:
                bid = b.get("id") or ""
                flipped = "Right" if dpos == "Left" else "Left"
                issues.append(
                    LintIssue(
                        rule="bond_geom",
                        rule_id="GR1-06",
                        code="ring_double_bond_outside",
                        severity="warning",
                        message=f"环内双键 #{bid or '?'} DoublePosition=\"{dpos}\" 偏置指向环外，建议翻转为 \"{flipped}\"",
                        element_ids=[bid] if bid else [a_id, b_id],
                        pos=(round(mx, 2), round(my, 2)),
                        fixable=True,
                        fix_data={"bond_id": bid, "new_double_position": flipped},
                    )
                )

        # GR1-08: quat_carbon_acute_angle（排除含显式 H 的 3D 楔形/虚楔四面体甲基，仅检验真实四重原子/非 3D 伞形季碳）
        if not in_coord:
            for nid, nbrs in cov_adj.items():
                if z_by_id.get(nid, 6) != 6 or len(nbrs) != 4:
                    continue
                if sum(1 for nb in nbrs if z_by_id.get(nb, 6) > 1) < 3:
                    continue
                if any(_edge_in_cycle(cov_adj, nid, nb) for nb in nbrs):
                    continue
                x0, y0 = pos_by_id[nid]
                angs = sorted(
                    math.atan2(pos_by_id[nb][1] - y0, pos_by_id[nb][0] - x0) % (2.0 * math.pi)
                    for nb in nbrs
                )
                gaps = [
                    math.degrees((angs[(k + 1) % 4] - angs[k]) % (2.0 * math.pi))
                    for k in range(4)
                ]
                min_ang = min(gaps)
                if min_ang < 85.0:
                    issues.append(
                        LintIssue(
                            rule="bond_geom",
                            rule_id="GR1-08",
                            code="quat_carbon_acute_angle",
                            severity="error",
                            message=f"非环四配位季碳 #{nid} 最小键角仅 {min_ang:.1f}° < 85.0°（应采用正交十字或四面体构型）",
                            element_ids=[nid],
                            pos=(round(x0, 2), round(y0, 2)),
                            fixable=False,
                        )
                    )

    # GR1-05: partial_bond_too_short on standalone dashed <graphic>/<arrow>
    for el in list(root.iter("graphic")) + list(root.iter("arrow")):
        if el not in targets or not _has_mech_tag(el, ("partial_bond",)):
            continue
        if el.tag == "graphic":
            bb = parse_floats(el.get("BoundingBox"), 4)
            if not bb:
                continue
            l_vis = math.hypot(bb[2] - bb[0], bb[3] - bb[1])
            mid = (round(0.5 * (bb[0] + bb[2]), 2), round(0.5 * (bb[1] + bb[3]), 2))
        else:
            p0 = parse_floats(el.get("Tail3D"), 2)
            p1 = parse_floats(el.get("Head3D"), 2)
            if not p0 or not p1:
                continue
            l_vis = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            mid = _mid_pos((p0[0], p0[1]), (p1[0], p1[1]))
        if l_vis < min_partial_vis - 0.1:
            eid = el.get("id") or ""
            issues.append(
                LintIssue(
                    rule="bond_geom",
                    rule_id="GR1-05",
                    code="partial_bond_too_short",
                    severity="warning",
                    message=f"虚线部分键 #{eid or '?'} 长度 {l_vis:.1f} pt < {min_partial_vis:.1f} pt",
                    element_ids=[eid] if eid else [],
                    pos=mid,
                    fixable=False,
                )
            )


# ------------------------------------------------------------ 规则组 7：label_iupac (GR2-01 ~ GR2-07)
def _check_label_iupac(
    root: ET.Element,
    frags: list[ET.Element],
    targets: set[ET.Element],
    preset: StylePreset,
    bl: float,
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element],
) -> None:
    fmap = _font_map(root)
    label_font = fmap.get(str(root.get("LabelFont") or "3"), preset.label_font) or preset.label_font
    try:
        label_size = float(root.get("LabelSize") or preset.label_size)
    except ValueError:
        label_size = preset.label_size

    ch3_ids: list[str] = []
    me_ids: list[str] = []

    for frag in frags:
        if frag not in targets:
            continue
        in_coord = _in_coord_scope(frag, parent_map)
        in_ts = _in_mech_ts_scope(frag, parent_map)

        node_by_id: dict[str, ET.Element] = {}
        pos_by_id: dict[str, tuple[float, float]] = {}
        z_by_id: dict[str, int] = {}
        for n in frag.findall("n"):
            nid = n.get("id")
            if not nid:
                continue
            node_by_id[nid] = n
            p = _node_pos(n)
            if p is not None:
                pos_by_id[nid] = p
            try:
                z_by_id[nid] = int(n.get("Element") or "6")
            except ValueError:
                z_by_id[nid] = 6

        cov_edges: dict[str, list[tuple[str, float, ET.Element]]] = {nid: [] for nid in node_by_id}
        all_deg: dict[str, int] = {nid: 0 for nid in node_by_id}
        for b in frag.findall("b"):
            a_id = b.get("B") or ""
            b_id = b.get("E") or ""
            if a_id not in node_by_id or b_id not in node_by_id:
                continue
            all_deg[a_id] += 1
            all_deg[b_id] += 1
            if _is_mech_partial_bond(b) or (b.get("Display") or "").strip() == "Dash":
                continue
            order = _parse_bond_order(b)
            cov_edges[a_id].append((b_id, order, b))
            cov_edges[b_id].append((a_id, order, b))

        for nid, n in node_by_id.items():
            if n not in targets:
                continue
            pos = pos_by_id.get(nid)
            edges = cov_edges[nid]
            deg = len(edges)

            # GR2-01: collinear_unlabeled_carbon
            if (
                not in_coord
                and not in_ts
                and deg == 2
                and pos is not None
                and _is_unlabeled_neutral_carbon(n)
                and not n.get("Radical")
                and (n.get("NumHydrogens") or "").strip() in ("", "0")
            ):
                (nb1, o1, _), (nb2, o2, _) = edges
                if abs(o1 - o2) < 0.1 and o1 in (1.0, 2.0) and nb1 in pos_by_id and nb2 in pos_by_id:
                    p1, p2 = pos_by_id[nb1], pos_by_id[nb2]
                    v1 = (p1[0] - pos[0], p1[1] - pos[1])
                    v2 = (p2[0] - pos[0], p2[1] - pos[1])
                    l1 = math.hypot(*v1)
                    l2 = math.hypot(*v2)
                    if l1 > 1e-4 and l2 > 1e-4:
                        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
                        ang = math.degrees(math.acos(cos_a))
                        if ang >= 170.0:
                            issues.append(
                                LintIssue(
                                    rule="label_iupac",
                                    rule_id="GR2-01",
                                    code="collinear_unlabeled_carbon",
                                    severity="error",
                                    message=(
                                        f"共线双同阶键（夹角 {ang:.1f}°）中间碳 #{nid} 未显式标注 C"
                                        "（IUPAC GR-2.1.2 要求显式标出如 C=C=C）"
                                    ),
                                    element_ids=[nid],
                                    pos=pos,
                                    fixable=True,
                                    fix_data={"node_id": nid, "label_size": label_size},
                                )
                            )

            t_el = n.find("t")
            raw_full = "".join(t_el.itertext()) if t_el is not None else ""
            raw_stripped = raw_full.strip()

            # GR2-04: multiline_terminal_label
            if t_el is not None and "\n" in raw_full and all_deg[nid] < 2:
                issues.append(
                    LintIssue(
                        rule="label_iupac",
                        rule_id="GR2-04",
                        code="multiline_terminal_label",
                        severity="warning",
                        message=f"末端原子 #{nid}（度={all_deg[nid]}）禁止使用多行标签（IUPAC GR-2.1.7）",
                        element_ids=[nid],
                        pos=pos,
                        fixable=True,
                        fix_data={"node_id": nid},
                    )
                )

            if not raw_stripped:
                continue

            core, _ = _split_charge_suffix(raw_stripped)

            # GR2-02: terminal_bare_C_label
            if (
                not in_coord
                and z_by_id.get(nid, 6) == 6
                and deg == 1
                and core == "C"
                and (n.get("NumHydrogens") or "").strip() in ("", "0")
                and not n.get("Radical")
            ):
                issues.append(
                    LintIssue(
                        rule="label_iupac",
                        rule_id="GR2-02",
                        code="terminal_bare_C_label",
                        severity="error",
                        message=f"末端碳原子 #{nid} 标注了裸 \"C\"（IUPAC GR-2.1.2 禁止末端甲基写作裸 C，应省略或写 CH3/Me）",
                        element_ids=[nid],
                        pos=pos,
                        fixable=False,
                    )
                )

            # Collect for GR2-03
            if deg == 1 and _detect_site_label(n) is None:
                if core in ("CH3", "H3C"):
                    ch3_ids.append(nid)
                elif core == "Me":
                    me_ids.append(nid)

            # GR2-05: label_obscures_bond
            if not in_coord and not in_ts and t_el is not None and pos is not None and edges:
                tbox = _estimate_text_bbox(
                    t_el, font_map=fmap, default_font=label_font, default_size=label_size, shrink_bbox=0.0
                )
                if tbox is not None:
                    tb = BBox(tbox.left, tbox.top, tbox.right, tbox.bottom)
                    for nb_id, _, b_el in edges:
                        nb_pos = pos_by_id.get(nb_id)
                        if nb_pos is None:
                            continue
                        seg_len = math.hypot(nb_pos[0] - pos[0], nb_pos[1] - pos[1])
                        if seg_len < 1e-4:
                            continue
                        clip = _segment_clip_rect(pos, nb_pos, tb)
                        inside_len = seg_len * max(0.0, clip[1] - clip[0]) if clip is not None else 0.0
                        vis_outside = seg_len - inside_len
                        if tb.contains_point(nb_pos) or vis_outside < 0.25 * bl:
                            bid = b_el.get("id") or ""
                            issues.append(
                                LintIssue(
                                    rule="label_iupac",
                                    rule_id="GR2-05",
                                    code="label_obscures_bond",
                                    severity="error",
                                    message=(
                                        f"原子标签「{raw_stripped}」(#{nid}) 遮挡了相连化学键 #{bid or '?'}"
                                        f"（键外可见长度仅 {vis_outside:.1f} pt）"
                                    ),
                                    element_ids=[x for x in (nid, bid) if x],
                                    pos=_mid_pos(pos, nb_pos),
                                    fixable=False,
                                )
                            )

    # GR2-03: mixed_CH3_and_Me
    if ch3_ids and me_ids:
        issues.append(
            LintIssue(
                rule="label_iupac",
                rule_id="GR2-03",
                code="mixed_CH3_and_Me",
                severity="warning",
                message="同一图内混用了末端 CH3/H3C 与 Me 标签（IUPAC GR-2.1.2 建议全文风格统一）",
                element_ids=(ch3_ids[:2] + me_ids[:2]),
                pos=None,
                fixable=False,
            )
        )

    # GR2-06: cjk_missing_font_decl & GR2-07: bad_mech_subscript
    cjk_font_ids = {fid for fid, fname in fmap.items() if _is_cjk_font_name(fname)}
    default_fid = str(root.get("CaptionFont") or "3")
    cjk_bad_t_orders: list[int] = []
    cjk_bad_ids: list[str] = []
    doc_has_cjk = False
    cjk_reasons: list[str] = []

    for t_idx, t in enumerate(root.iter("t")):
        if t not in targets or _has_ancestor_tag(t, parent_map, ("objecttag",)):
            continue
        tid = t.get("id") or ""
        s_els = t.findall("s")
        full_txt = "".join(t.itertext())

        # GR2-06 check
        if _CJK_CHAR_RE.search(full_txt):
            doc_has_cjk = True
        t_cjk_bad = False
        if not s_els:
            if _CJK_CHAR_RE.search(full_txt):
                t_cjk_bad = True
                cjk_reasons.append(f"#{tid or t_idx} 裸中文缺 <s> 字体声明")
        else:
            for s in s_els:
                stxt = s.text or ""
                if not stxt:
                    continue
                has_cjk_s = bool(_CJK_CHAR_RE.search(stxt))
                has_lat_s = bool(_LATIN_OR_DIGIT_RE.search(stxt))
                fid = str(s.get("font") or "")
                if has_cjk_s and has_lat_s:
                    t_cjk_bad = True
                    cjk_reasons.append(f"#{tid or t_idx} 中英混于同一 <s>")
                elif has_cjk_s and fid not in cjk_font_ids:
                    t_cjk_bad = True
                    cjk_reasons.append(f"#{tid or t_idx} 中文使用非中文字体 font={fid!r}")
                elif has_lat_s and fid in cjk_font_ids:
                    t_cjk_bad = True
                    cjk_reasons.append(f"#{tid or t_idx} 拉丁/数字误绑定中文字体 font={fid!r}")
        if t_cjk_bad:
            cjk_bad_t_orders.append(t_idx)
            if tid:
                cjk_bad_ids.append(tid)

        # GR2-07: bad_mech_subscript (SN₁ / SN₂ or SN + subscript 1/2)
        bad_sn = False
        if "SN\u2081" in full_txt or "SN\u2082" in full_txt:
            bad_sn = True
        elif s_els:
            runs_info: list[tuple[str, int]] = []
            for s in s_els:
                stxt = s.text or ""
                if not stxt:
                    continue
                try:
                    face = int(s.get("face") or "0")
                except ValueError:
                    face = 0
                runs_info.append((stxt, face))
            for idx_r, (rtxt, rface) in enumerate(runs_info):
                if (rface & FACE_FORMULA) == FACE_SUBSCRIPT and re.match(r"^[12]'?$", rtxt.strip()):
                    if idx_r > 0:
                        ptxt, pface = runs_info[idx_r - 1]
                        if (pface & FACE_FORMULA) == 0 and re.search(r"(?<![A-Za-z])SN$", ptxt):
                            bad_sn = True
                            break
        if bad_sn:
            tp = parse_floats(t.get("p"), 2)
            issues.append(
                LintIssue(
                    rule="label_iupac",
                    rule_id="GR2-07",
                    code="bad_mech_subscript",
                    severity="error",
                    message=(
                        f"文本 #{tid or t_idx} 存在机理倒置下标 SN₁/SN₂（应写为 S + 下标 N + 基线 1/2）"
                    ),
                    element_ids=[tid] if tid else [],
                    pos=(round(tp[0], 2), round(tp[1], 2)) if tp else None,
                    fixable=True,
                    fix_data={"text_id": tid, "t_order": t_idx, "default_font_id": default_fid},
                )
            )

    if doc_has_cjk and (not cjk_font_ids or cjk_bad_t_orders):
        reason_str = "；".join(cjk_reasons[:3]) if cjk_reasons else "文档含中文字符但 <fonttable> 缺少无衬线中文字体"
        issues.append(
            LintIssue(
                rule="label_iupac",
                rule_id="GR2-06",
                code="cjk_missing_font_decl",
                severity="error",
                message=f"中文字体声明或脚本分片不合规：{reason_str}",
                element_ids=cjk_bad_ids[:6],
                pos=None,
                fixable=True,
                fix_data={"bad_t_orders": cjk_bad_t_orders, "bad_t_ids": cjk_bad_ids},
            )
        )


# ------------------------------------------------------------ 规则组 8：valence_iupac (GR8-01 ~ GR8-03)
def _is_coord_bracket_charge_text(t: ET.Element) -> bool:
    if _has_mech_tag(t, ("bracket_charge",)):
        return True
    return any(
        ot.get("Name") == COORD_TAG_NAME and (ot.get("Value") or "").strip() == "bracket_charge"
        for ot in t.findall("objecttag")
    )


def _check_valence_iupac(
    frags: list[ET.Element],
    targets: set[ET.Element],
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element],
    root: ET.Element | None = None,
) -> None:
    from .coord_templates import check_coordination_charge

    checked_caption_ids: set[int] = set()
    for frag in frags:
        if frag not in targets:
            continue
        in_coord = _in_coord_scope(frag, parent_map)
        in_ts = _in_mech_ts_scope(frag, parent_map)

        node_by_id: dict[str, ET.Element] = {}
        z_by_id: dict[str, int] = {}
        for n in frag.findall("n"):
            nid = n.get("id")
            if not nid:
                continue
            node_by_id[nid] = n
            try:
                z_by_id[nid] = int(n.get("Element") or "6")
            except ValueError:
                z_by_id[nid] = 6

        # GR8-01: pentavalent_nitro_or_azide
        if not in_coord and not in_ts:
            for nid, n in node_by_id.items():
                if n not in targets:
                    continue
                if _is_pentavalent_nitro_or_azide(nid, z_by_id, node_by_id, frag):
                    issues.append(
                        LintIssue(
                            rule="valence_iupac",
                            rule_id="GR8-01",
                            code="pentavalent_nitro_or_azide",
                            severity="error",
                            message=(
                                f"氮原子 #{nid} 为五价双键硝基或叠氮画法（IUPAC GR-8.1 禁止五价 N），"
                                "请改用电荷分离式 -[N+](=O)[O-] 或 -[N-]=[N+]=[N-]"
                            ),
                            element_ids=[nid],
                            pos=_node_pos(n),
                            fixable=False,
                        )
                    )

        # GR8-02: dative_coordination_bond（豁免 ChemChat_Coord 配位模板；兼容 Order="dative" 与旧式 Display="Dative"/"Dash"）
        if not in_coord:
            for b in frag.findall("b"):
                if b not in targets or _has_coord_tag(b):
                    continue
                disp = (b.get("Display") or "").strip()
                ord_low = (b.get("Order") or "1").strip().lower()
                is_dative_order = ord_low == "dative"
                if disp not in ("Dash", "Dative") and not is_dative_order:
                    continue
                a_id = b.get("B") or ""
                b_id = b.get("E") or ""
                if a_id not in z_by_id or b_id not in z_by_id:
                    continue
                if z_by_id[a_id] in _ALL_METALS or z_by_id[b_id] in _ALL_METALS:
                    bid = b.get("id") or ""
                    style_desc = 'Order="dative"' if is_dative_order else f'Display="{disp}"'
                    issues.append(
                        LintIssue(
                            rule="valence_iupac",
                            rule_id="GR8-02",
                            code="dative_coordination_bond",
                            severity="warning",
                            message=(
                                f"金属配位键 #{bid or '?'} 使用了 {style_desc}"
                                "（IUPAC GR-1.7.1 Software Caution：建议优先使用普通单键，或为配位模板打标 ChemChat_Coord）"
                            ),
                            element_ids=[bid] if bid else [a_id, b_id],
                            pos=_mid_pos(_node_pos(node_by_id[a_id]), _node_pos(node_by_id[b_id])),
                            fixable=False,
                        )
                    )

        # GR8-03: coord_charge_mismatch（检查 ChemChat_Coord 配位模板组的标题与结构/方括号净电荷守恒）
        if in_coord:
            grp = parent_map.get(frag)
            if grp is not None and grp.tag == "group":
                grp_frags = grp.findall("fragment")
                f_pts = [p for n in frag.findall("n") if (p := parse_floats(n.get("p"), 2)) is not None]
                f_cx = (sum(p[0] for p in f_pts) / len(f_pts)) if f_pts else 0.0
                f_min_y = min((p[1] for p in f_pts), default=0.0)
                f_max_x = max((p[0] for p in f_pts), default=0.0)
                f_span_x = max(48.0, (f_max_x - min((p[0] for p in f_pts), default=0.0)) + 24.0)

                drawn_q = sum(int(n.get("Charge") or "0") for n in frag.findall("n") if (n.get("Charge") or "").lstrip("+-").isdigit())
                for sib_t in grp.findall("t"):
                    if not _is_coord_bracket_charge_text(sib_t):
                        continue
                    if len(grp_frags) > 1:
                        tp = parse_floats(sib_t.get("p"), 2)
                        if tp is None or abs(tp[0] - (f_max_x + 12.0)) > f_span_x * 0.9:
                            continue
                    drawn_q += _parse_charge_text("".join(sib_t.itertext()))

                for sib_t in grp.findall("t"):
                    if sib_t not in targets or id(sib_t) in checked_caption_ids:
                        continue
                    if _has_coord_tag(sib_t) or _has_mech_tag(sib_t):
                        continue
                    if len(grp_frags) > 1:
                        tp = parse_floats(sib_t.get("p"), 2)
                        if tp is None or abs(tp[0] - f_cx) > f_span_x * 0.85 or tp[1] < f_min_y:
                            continue
                    checked_caption_ids.add(id(sib_t))
                    raw_cap = "".join(sib_t.itertext()).strip()
                    warn_msg = check_coordination_charge(raw_cap, net_charge=(drawn_q if drawn_q != 0 else None))
                    if warn_msg:
                        tid = sib_t.get("id") or ""
                        tp = parse_floats(sib_t.get("p"), 2)
                        issues.append(
                            LintIssue(
                                rule="valence_iupac",
                                rule_id="GR8-03",
                                code="coord_charge_mismatch",
                                severity="warning",
                                message=warn_msg,
                                element_ids=[tid] if tid else [],
                                pos=(round(tp[0], 2), round(tp[1], 2)) if tp else None,
                                fixable=False,
                            )
                        )

    # GR8-03: 独立有机金属配合物文本标注校验（非内嵌原子标签、非已检组标题）
    if root is not None:
        for t in root.iter("t"):
            if t not in targets or id(t) in checked_caption_ids:
                continue
            if _is_embedded_text(t, parent_map) or _has_coord_tag(t) or _has_mech_tag(t) or _in_energy_scope(t, parent_map) or _in_stoich_scope(t, parent_map):
                continue
            raw_txt = "".join(t.itertext()).strip()
            if not raw_txt:
                continue
            warn_msg = check_coordination_charge(raw_txt, net_charge=None)
            if warn_msg:
                tid = t.get("id") or ""
                tp = parse_floats(t.get("p"), 2)
                issues.append(
                    LintIssue(
                        rule="valence_iupac",
                        rule_id="GR8-03",
                        code="coord_charge_mismatch",
                        severity="warning",
                        message=warn_msg,
                        element_ids=[tid] if tid else [],
                        pos=(round(tp[0], 2), round(tp[1], 2)) if tp else None,
                        fixable=False,
                    )
                )


# ------------------------------------------------------------ 步级质量 / 同位素 / 电荷守恒（STEP-01）
def _default_implicit_valence(z: int, charge: int, bos: float) -> float:
    if z == 6:
        return 4.0 if charge == 0 else 3.0
    if z == 7:
        return {0: 3.0, 1: 4.0, -1: 2.0}.get(charge, 3.0)
    if z == 8:
        return {0: 2.0, 1: 3.0, -1: 1.0}.get(charge, 2.0)
    if z == 5:
        return 4.0 if charge == -1 else 3.0
    if z == 14:
        return 4.0
    if z == 15:
        if charge == 1:
            return 4.0
        return 5.0 if bos > 3.0 + 1e-6 else 3.0
    if z == 16:
        if charge == -1:
            return 1.0
        if charge == 1:
            return 3.0
        if bos > 4.0 + 1e-6:
            return 6.0
        return 4.0 if bos > 2.0 + 1e-6 else 2.0
    if z in (9, 17, 35, 53):
        return 0.0 if charge == -1 else 1.0
    if z == 1:
        return 1.0 if charge == 0 else 0.0
    return bos


def _parse_charge_text(raw: str) -> int:
    s = (raw or "").strip().replace("\u2212", "-")
    if not s:
        return 0
    if s in ("+", "\u2295"):
        return 1
    if s in ("-", "\u2296"):
        return -1
    m = re.fullmatch(r"(\d*)([+-])", s)
    if m:
        mag = int(m.group(1)) if m.group(1) else 1
        return mag if m.group(2) == "+" else -mag
    m2 = re.fullmatch(r"([+-])(\d+)", s)
    if m2:
        mag = int(m2.group(2))
        return mag if m2.group(1) == "+" else -mag
    return 0


def _count_fragment_composition(
    frag: ET.Element,
) -> tuple[Counter[str], Counter[str], int, bool]:
    """统计单个 `<fragment>` 的 (元素计数, 同位素计数, 净形式电荷, 是否含未解析通配位点)。"""
    counts: Counter[str] = Counter()
    isotopes: Counter[str] = Counter()
    total_charge = 0
    unparsed = False

    nodes = frag.findall("n")
    node_by_id = {n.get("id"): n for n in nodes if n.get("id")}
    bos: dict[str, float] = {nid: 0.0 for nid in node_by_id}
    for b in frag.findall("b"):
        if _is_mech_partial_bond(b) or (b.get("Display") or "").strip() == "Dash":
            continue
        a_id = b.get("B") or ""
        b_id = b.get("E") or ""
        if a_id in bos and b_id in bos:
            order = _parse_bond_order(b)
            bos[a_id] += order
            bos[b_id] += order

    for n in nodes:
        nid = n.get("id") or ""
        nt = (n.get("NodeType") or "").strip()
        if nt in ("GenericNickname", "ExternalConnectionPoint", "Unspecified"):
            unparsed = True
            continue
        sub_frag = n.find("fragment")
        if sub_frag is not None:
            sc, si, schg, su = _count_fragment_composition(sub_frag)
            counts.update(sc)
            isotopes.update(si)
            total_charge += schg
            unparsed = unparsed or su
            continue

        if _detect_site_label(n) is not None:
            unparsed = True
            continue

        raw_txt = _node_text(n)
        core, chg_suf = _split_charge_suffix(raw_txt) if raw_txt else ("", "")

        try:
            z = int(n.get("Element") or "6")
        except ValueError:
            z = 6
        if n.get("Charge") is not None:
            try:
                chg = int(n.get("Charge") or "0")
            except ValueError:
                chg = 0
        else:
            chg = _parse_charge_text(chg_suf)
        total_charge += chg

        try:
            iso = int(n.get("Isotope") or "0")
        except ValueError:
            iso = 0
        if iso == 0 and core == "D":
            z = 1
            iso = 2
        elif iso == 0 and core == "T":
            z = 1
            iso = 3

        sym = _elem_symbol_from_z(z)

        # 若节点带缩写基团标签且未声明 NumHydrogens，按缩写分子式展开
        if core and core != sym and n.get("NumHydrogens") is None and core in _ABBREV_FORMULAS:
            for elem, cnt in _ABBREV_FORMULAS[core].items():
                counts[elem] += cnt
            continue

        counts[sym] += 1
        if iso > 0:
            isotopes[f"{iso}{sym}"] += 1

        if n.get("NumHydrogens") is not None:
            try:
                nh = max(0, int(n.get("NumHydrogens") or "0"))
            except ValueError:
                nh = 0
        else:
            rad_raw = (n.get("Radical") or "").strip()
            rad_e = 1 if rad_raw == "Doublet" else (2 if rad_raw in ("Triplet", "Biradical") else 0)
            target_v = _default_implicit_valence(z, chg, bos.get(nid, 0.0))
            nh = max(0, int(round(target_v - bos.get(nid, 0.0) - rad_e)))
        if nh > 0:
            counts["H"] += nh

    return counts, isotopes, total_charge, unparsed


def _collect_fragments_for_ref(
    el: ET.Element,
) -> tuple[list[ET.Element], int]:
    """收集对象引用（<fragment> 或 <group>）内全部片段，并读取外挂 bracket_charge（若内电荷被抑制）。"""
    if el.tag == "fragment":
        return [el], 0
    frags = list(el.iter("fragment"))
    # 过滤嵌套在 <n> 内的 superatom fragment，只保留顶层 fragment
    sub_frags = {sf for f in frags for n in f.findall("n") for sf in n.findall("fragment")}
    top = [f for f in frags if f not in sub_frags]
    bracket_chg = 0
    for t in el.iter("t"):
        if _has_mech_tag(t, ("bracket_charge",)):
            bracket_chg += _parse_charge_text("".join(t.itertext()))
    return top, bracket_chg


def _tally_side(
    items: list[tuple[list[ET.Element], int]],
) -> tuple[dict[str, int], dict[str, int], int, bool]:
    counts: Counter[str] = Counter()
    isotopes: Counter[str] = Counter()
    total_chg = 0
    unparsed = False
    for frags, bracket_chg in items:
        group_chg = 0
        for f in frags:
            fc, fi, fchg, fu = _count_fragment_composition(f)
            counts.update(fc)
            isotopes.update(fi)
            group_chg += fchg
            unparsed = unparsed or fu
        total_chg += (bracket_chg if (bracket_chg != 0 and group_chg == 0) else group_chg)
    return (
        {k: v for k, v in sorted(counts.items()) if v > 0},
        {k: v for k, v in sorted(isotopes.items()) if v > 0},
        total_chg,
        unparsed,
    )


def _build_balance_result(
    step_index: int,
    step_id: str,
    r_items: list[tuple[list[ET.Element], int]],
    p_items: list[tuple[list[ET.Element], int]],
    *,
    has_arrow_conditions: bool = False,
    pos: tuple[float, float] | None = None,
    element_ids: list[str] | None = None,
) -> StepBalanceResult:
    r_form, r_iso, r_chg, r_unp = _tally_side(r_items)
    p_form, p_iso, p_chg, p_unp = _tally_side(p_items)

    all_elems = sorted(set(r_form) | set(p_form))
    missing_products: dict[str, int] = {}
    missing_reactants: dict[str, int] = {}
    for elem in all_elems:
        diff = r_form.get(elem, 0) - p_form.get(elem, 0)
        if diff > 0:
            missing_products[elem] = diff
        elif diff < 0:
            missing_reactants[elem] = -diff

    all_isos = sorted(set(r_iso) | set(p_iso))
    iso_delta: dict[str, int] = {}
    for ik in all_isos:
        d = p_iso.get(ik, 0) - r_iso.get(ik, 0)
        if d != 0:
            iso_delta[ik] = d

    chg_delta = p_chg - r_chg
    unparsed = r_unp or p_unp
    balanced = (
        not unparsed
        and not missing_products
        and not missing_reactants
        and not iso_delta
        and chg_delta == 0
    )

    notes: list[str] = []
    if unparsed:
        notes.append("含通配基团/未解析位点（如 R/Ar），无法精确校验守恒")
    if missing_products:
        notes.append("产物侧缺失原子: " + ", ".join(f"{k}{v if v > 1 else ''}" for k, v in missing_products.items()))
    if missing_reactants:
        notes.append("反应物侧缺失原子: " + ", ".join(f"{k}{v if v > 1 else ''}" for k, v in missing_reactants.items()))
    if iso_delta:
        notes.append("同位素不守恒: " + ", ".join(f"{k}({d:+d})" for k, d in iso_delta.items()))
    if chg_delta != 0:
        notes.append(f"净电荷不守恒（反应物 {r_chg:+d} → 产物 {p_chg:+d}，Δq={chg_delta:+d}）")

    return StepBalanceResult(
        step_index=step_index,
        step_id=step_id,
        balanced=balanced,
        reactant_formula=r_form,
        product_formula=p_form,
        missing_products=missing_products,
        missing_reactants=missing_reactants,
        reactant_isotopes=r_iso,
        product_isotopes=p_iso,
        isotope_delta=iso_delta,
        reactant_charge=r_chg,
        product_charge=p_chg,
        charge_delta=chg_delta,
        has_unparsed_species=unparsed,
        has_arrow_conditions=has_arrow_conditions,
        notes=notes,
        pos=pos,
        element_ids=list(element_ids or []),
    )


def _check_step_balance_root(root: ET.Element) -> list[StepBalanceResult]:
    parent_map = {child: parent for parent in root.iter() for child in parent}
    by_id: dict[str, ET.Element] = {el.get("id"): el for el in root.iter() if el.get("id")}
    results: list[StepBalanceResult] = []

    # Tier 1: 原生 <scheme><step>
    steps = list(root.findall(".//scheme/step"))
    if steps:
        for idx, st in enumerate(steps):
            r_ids = (st.get("ReactionStepReactants") or "").split()
            p_ids = (st.get("ReactionStepProducts") or "").split()
            a_ids = (st.get("ReactionStepArrows") or "").split()
            above_ids = (st.get("ReactionStepObjectsAboveArrow") or "").split()
            below_ids = (st.get("ReactionStepObjectsBelowArrow") or "").split()

            r_items: list[tuple[list[ET.Element], int]] = []
            for rid in r_ids:
                el = by_id.get(rid)
                if el is not None:
                    frags, bchg = _collect_fragments_for_ref(el)
                    if frags:
                        r_items.append((frags, bchg))
            p_items: list[tuple[list[ET.Element], int]] = []
            for pid in p_ids:
                el = by_id.get(pid)
                if el is not None:
                    frags, bchg = _collect_fragments_for_ref(el)
                    if frags:
                        p_items.append((frags, bchg))
            if not r_items or not p_items:
                continue

            pos: tuple[float, float] | None = None
            for aid in a_ids:
                ar = by_id.get(aid)
                if ar is not None:
                    bb = element_bbox(ar)
                    if bb is not None:
                        pos = (round(bb.cx, 2), round(bb.cy, 2))
                        break
            results.append(
                _build_balance_result(
                    step_index=idx,
                    step_id=st.get("id") or f"step-{idx + 1}",
                    r_items=r_items,
                    p_items=p_items,
                    has_arrow_conditions=bool(above_ids or below_ids),
                    pos=pos,
                    element_ids=list(a_ids or ([st.get("id")] if st.get("id") else [])),
                )
            )
        return results

    # Tier 2: 空间箭头回退（无 <scheme><step> 时，按同行直反应箭头左右分区）
    rxn_arrows: list[tuple[ET.Element, float, float, float]] = []
    for ar in root.iter("arrow"):
        if not _is_straight_reaction_arrow(ar) or _in_cycle_block(ar, parent_map) or _in_energy_scope(ar, parent_map) or _in_stoich_scope(ar, parent_map):
            continue
        tail = parse_floats(ar.get("Tail3D"), 2)
        head = parse_floats(ar.get("Head3D"), 2)
        if not tail or not head:
            continue
        dx = head[0] - tail[0]
        dy = head[1] - tail[1]
        if dx <= 4.0 or abs(dy) > 0.4 * dx:
            continue
        rxn_arrows.append((ar, tail[0], head[0], 0.5 * (tail[1] + head[1])))

    if not rxn_arrows:
        return []

    # 收集每个顶层 fragment 及其包围框与所属括号电荷
    frag_entries: list[tuple[ET.Element, Rect, int]] = []
    for f in top_fragments(root):
        if _in_cycle_block(f, parent_map) or _in_stoich_scope(f, parent_map):
            continue
        fb = element_bbox(f)
        if fb is None:
            continue
        bchg = 0
        par = parent_map.get(f)
        if par is not None and par.tag == "group":
            for t in par.findall("t"):
                if _has_mech_tag(t, ("bracket_charge",)):
                    bchg += _parse_charge_text("".join(t.itertext()))
        frag_entries.append((f, fb, bchg))

    # 按行（y 相近）对箭头排序并切分左右区间
    rxn_arrows.sort(key=lambda item: (round(item[3] / 35.0), item[1]))
    for idx, (ar, ax0, ax1, ay) in enumerate(rxn_arrows):
        # 找同行前后箭头边界
        left_bound = -float("inf")
        right_bound = float("inf")
        for j, (_, ox0, ox1, oy) in enumerate(rxn_arrows):
            if j == idx or abs(oy - ay) > 40.0:
                continue
            if ox1 <= ax0 and ox1 > left_bound:
                left_bound = ox1
            if ox0 >= ax1 and ox0 < right_bound:
                right_bound = ox0
        r_items = []
        p_items = []
        for f, fb, bchg in frag_entries:
            if abs(fb.cy - ay) > max(45.0, fb.height * 0.9 + 20.0):
                continue
            if left_bound <= fb.cx < ax0:
                r_items.append(([f], bchg))
            elif ax1 < fb.cx <= right_bound:
                p_items.append(([f], bchg))
        if not r_items or not p_items:
            continue
        # 检查箭头上下方是否有条件文本
        has_cond = False
        for t in root.iter("t"):
            if _is_embedded_text(t, parent_map):
                continue
            tb = element_bbox(t)
            if tb and (ax0 - 15.0) <= tb.cx <= (ax1 + 15.0) and abs(tb.cy - ay) <= 35.0:
                has_cond = True
                break
        aid = ar.get("id") or f"arrow-{idx + 1}"
        results.append(
            _build_balance_result(
                step_index=idx,
                step_id=aid,
                r_items=r_items,
                p_items=p_items,
                has_arrow_conditions=has_cond,
                pos=(round(0.5 * (ax0 + ax1), 2), round(ay, 2)),
                element_ids=[ar.get("id")] if ar.get("id") else [],
            )
        )
    return results


def check_step_balance(cdxml: str) -> list[StepBalanceResult]:
    """只读检查 CDXML 各反应步骤的元素、同位素与净电荷守恒，返回 StepBalanceResult 列表（绝不修改 CDXML）。"""
    if not has_drawable_content(cdxml):
        return []
    _, body = extract_xml_header(cdxml)
    root = ET.fromstring(body)
    return _check_step_balance_root(root)


# ------------------------------------------------------------ 规则组 9：charge_stereo (GR5, GR11, STEP-01/02)
def _check_charge_stereo(
    root: ET.Element,
    frags: list[ET.Element],
    targets: set[ET.Element],
    preset: StylePreset,
    bl: float,
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element],
    *,
    run_step_balance: bool = False,
) -> None:
    fmap = _font_map(root)
    label_font = fmap.get(str(root.get("LabelFont") or "3"), preset.label_font) or preset.label_font
    caption_font = fmap.get(str(root.get("CaptionFont") or "3"), preset.caption_font) or preset.caption_font
    try:
        label_size = float(root.get("LabelSize") or preset.label_size)
    except ValueError:
        label_size = preset.label_size
    try:
        caption_size = float(root.get("CaptionSize") or preset.caption_size)
    except ValueError:
        caption_size = preset.caption_size

    # 收集全图原子坐标与电荷，便于 Symbol graphic 与电荷风格关联
    all_nodes: list[tuple[ET.Element, tuple[float, float], int]] = []
    for frag in frags:
        for n in frag.findall("n"):
            p = _node_pos(n)
            if p is None:
                continue
            try:
                chg = int(n.get("Charge") or "0")
            except ValueError:
                chg = 0
            all_nodes.append((n, p, chg))

    # GR5-01: circled_multicharge (graphics & text)
    circle_graphics: list[tuple[ET.Element, tuple[float, float], str]] = []
    bare_symbol_graphics: list[ET.Element] = []
    circle_count_by_node: dict[int, list[ET.Element]] = {}

    for g in root.iter("graphic"):
        if g not in targets or (g.get("GraphicType") or "").strip() != "Symbol":
            continue
        stype = (g.get("SymbolType") or "").strip()
        bb = parse_floats(g.get("BoundingBox"), 4)
        gpos = (0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])) if bb else None
        if stype in ("CirclePlus", "CircleMinus"):
            if gpos is not None:
                circle_graphics.append((g, gpos, stype))
            # 找关联原子：优先 Represents，否则最近节点 <= 1.2*BL
            rep_id = (g.get("Represents") or "").strip()
            matched_n: tuple[ET.Element, tuple[float, float], int] | None = None
            if rep_id:
                matched_n = next((item for item in all_nodes if item[0].get("id") == rep_id), None)
            if matched_n is None and gpos is not None:
                best_d = 1.2 * bl
                for item in all_nodes:
                    d = math.hypot(gpos[0] - item[1][0], gpos[1] - item[1][1])
                    if d <= best_d:
                        best_d = d
                        matched_n = item
            if matched_n is not None:
                n_el, np_pos, n_chg = matched_n
                circle_count_by_node.setdefault(id(n_el), []).append(g)
                if abs(n_chg) >= 2:
                    gid = g.get("id") or ""
                    nid = n_el.get("id") or ""
                    issues.append(
                        LintIssue(
                            rule="charge_stereo",
                            rule_id="GR5-01",
                            code="circled_multicharge",
                            severity="error",
                            message=f"多电荷原子 #{nid}（Charge={n_chg:+d}）严禁使用加圈电荷符号 {stype}（IUPAC GR-5.1）",
                            element_ids=[x for x in (gid, nid) if x],
                            pos=(round(gpos[0], 2), round(gpos[1], 2)) if gpos else np_pos,
                            fixable=True,
                            fix_data={"kind": "graphic", "graphic_id": gid, "node_id": nid},
                        )
                    )
        elif stype in ("Plus", "Minus"):
            bare_symbol_graphics.append(g)

    # 同一原子附着 2 个及以上 CirclePlus / CircleMinus
    for n_id_obj, g_list in circle_count_by_node.items():
        if len(g_list) >= 2:
            gids = [g.get("id") or "" for g in g_list]
            issues.append(
                LintIssue(
                    rule="charge_stereo",
                    rule_id="GR5-01",
                    code="circled_multicharge",
                    severity="error",
                    message="同一原子附着多个加圈电荷符号（IUPAC GR-5.1 规定多电荷严禁加圈，请改用裸上标 2+/2−）",
                    element_ids=[x for x in gids if x],
                    pos=None,
                    fixable=True,
                    fix_data={"kind": "multi_graphics", "graphic_ids": [x for x in gids if x]},
                )
            )

    t_all = list(root.iter("t"))
    circled_style_ids: list[str] = [g.get("id") or "CircleGraphic" for g, _, _ in circle_graphics]
    bare_style_ids: list[str] = [g.get("id") or "BareGraphic" for g in bare_symbol_graphics]

    # 收集被箭头引用的条件文本 ID（避免把反应条件如 "- Br-" 误判为图内裸电荷风格）
    arrow_cond_ids: set[str] = set()
    for st in root.findall(".//scheme/step"):
        for attr in ("ReactionStepObjectsAboveArrow", "ReactionStepObjectsBelowArrow"):
            arrow_cond_ids.update((st.get(attr) or "").split())

    for t_idx, t in enumerate(t_all):
        if t not in targets or _has_ancestor_tag(t, parent_map, ("objecttag",)) or _in_stoich_scope(t, parent_map):
            continue
        raw = "".join(t.itertext()).strip()
        if not raw:
            continue
        tid = t.get("id") or ""
        if _MULTICHARGE_CIRCLE_RE.search(raw):
            tp = parse_floats(t.get("p"), 2)
            issues.append(
                LintIssue(
                    rule="charge_stereo",
                    rule_id="GR5-01",
                    code="circled_multicharge",
                    severity="error",
                    message=f"文本「{raw}」(#{tid or t_idx}) 使用了加圈多电荷（IUPAC GR-5.1 规定多电荷必须用裸上标如 2+/2−）",
                    element_ids=[tid] if tid else [],
                    pos=(round(tp[0], 2), round(tp[1], 2)) if tp else None,
                    fixable=True,
                    fix_data={"kind": "text", "text_id": tid, "t_order": t_idx},
                )
            )

        # STEP-02 收集：排除 cycle_block、反应条件文本与偏电荷
        if _in_cycle_block(t, parent_map) or (tid and tid in arrow_cond_ids):
            continue
        if _DELTA_PLUS_RE.search(raw) or _DELTA_MINUS_RE.search(raw):
            continue
        in_node = parent_map.get(t) is not None and parent_map[t].tag == "n"
        if "\u2295" in raw or "\u2296" in raw:
            if not _MULTICHARGE_CIRCLE_RE.search(raw):
                circled_style_ids.append(tid or f"t:{t_idx}")
        elif _has_mech_tag(t, ("bracket_charge", "charge")):
            if raw in ("+", "-", "\u2212"):
                bare_style_ids.append(tid or f"t:{t_idx}")
        elif in_node:
            s_els = t.findall("s")
            if s_els:
                last_s = s_els[-1]
                ltxt = (last_s.text or "").strip()
                try:
                    lface = int(last_s.get("face") or "0")
                except ValueError:
                    lface = 0
                if (lface & FACE_SUPERSCRIPT) and ltxt in ("+", "-", "\u2212"):
                    bare_style_ids.append(tid or f"t:{t_idx}")

    # 原生单元电荷 <n Charge="1|-1"> 若未关联 CirclePlus/CircleMinus 图形，也归属裸电荷风格
    for n_el, np_pos, n_chg in all_nodes:
        if n_el not in targets or abs(n_chg) != 1 or _in_cycle_block(n_el, parent_map):
            continue
        has_circle = id(n_el) in circle_count_by_node
        if not has_circle:
            has_circle = any(math.hypot(np_pos[0] - gp[0], np_pos[1] - gp[1]) <= 1.5 * bl for _, gp, _ in circle_graphics)
        if not has_circle:
            bare_style_ids.append(n_el.get("id") or "n_chg")

    # STEP-02: mixed_charge_style
    if circled_style_ids and bare_style_ids:
        issues.append(
            LintIssue(
                rule="charge_stereo",
                rule_id="STEP-02",
                code="mixed_charge_style",
                severity="error",
                message="同一文档内混用了加圈单元电荷（⊕/⊖）与裸上标单元电荷（+/−），请统一全图电荷风格",
                element_ids=[x for x in (circled_style_ids[:2] + bare_style_ids[:2]) if x.isdigit()],
                pos=None,
                fixable=False,
            )
        )

    # GR5-02: unbalanced_partial_charge（中性结构/组内 δ+ 与 δ− 必须成对出现）
    checked_delta_ts: set[int] = set()

    def _delta_kind(t_el: ET.Element) -> str | None:
        if _has_ancestor_tag(t_el, parent_map, ("objecttag",)) or _in_stoich_scope(t_el, parent_map):
            return None
        tid_l = t_el.get("id") or ""
        if tid_l and tid_l in arrow_cond_ids:
            return None
        txt_l = "".join(t_el.itertext()).strip()
        if not txt_l:
            return None
        if _has_mech_tag(t_el, ("delta",)) or _SHORT_DELTA_TOKEN_RE.match(txt_l):
            if _DELTA_PLUS_RE.search(txt_l):
                return "+"
            if _DELTA_MINUS_RE.search(txt_l):
                return "-"
        return None

    # 优先按 <group> 检查
    for grp in root.iter("group"):
        if grp not in targets or _in_cycle_block(grp, parent_map) or _in_stoich_scope(grp, parent_map):
            continue
        # 仅检查不含子 <group> 的原子阶段组（避免外层总 <group> 跨步混合）
        if grp.findall("group"):
            continue
        d_plus: list[ET.Element] = []
        d_minus: list[ET.Element] = []
        for t in grp.iter("t"):
            dk = _delta_kind(t)
            if dk == "+":
                d_plus.append(t)
            elif dk == "-":
                d_minus.append(t)
        if not d_plus and not d_minus:
            continue
        for t in d_plus + d_minus:
            checked_delta_ts.add(id(t))

        # 跳过带净形式电荷或 TS 括号的组
        has_ts_brk = any(
            g.get("GraphicType") == "Bracket" and _has_mech_tag(g, ("ts_bracket",))
            for g in grp.iter("graphic")
        )
        has_bchg = any(_has_mech_tag(t, ("bracket_charge",)) for t in grp.iter("t"))
        net_chg = 0
        for n in grp.iter("n"):
            try:
                net_chg += int(n.get("Charge") or "0")
            except ValueError:
                pass
        if has_ts_brk or has_bchg or net_chg != 0:
            continue
        if (len(d_plus) > 0) ^ (len(d_minus) > 0):
            ref_t = (d_plus or d_minus)[0]
            tp = parse_floats(ref_t.get("p"), 2)
            issues.append(
                LintIssue(
                    rule="charge_stereo",
                    rule_id="GR5-02",
                    code="unbalanced_partial_charge",
                    severity="warning",
                    message=(
                        f"中性结构组 #{grp.get('id') or '?'} 偏电荷不成对"
                        f"（δ+ 数量={len(d_plus)}，δ− 数量={len(d_minus)}；IUPAC GR-5.6 要求至少成对出现）"
                    ),
                    element_ids=[t.get("id") for t in (d_plus + d_minus) if t.get("id")],
                    pos=(round(tp[0], 2), round(tp[1], 2)) if tp else None,
                    fixable=False,
                )
            )

    # 顶层未归组的偏电荷
    loose_dp = [t for t in t_all if t in targets and id(t) not in checked_delta_ts and _delta_kind(t) == "+"]
    loose_dm = [t for t in t_all if t in targets and id(t) not in checked_delta_ts and _delta_kind(t) == "-"]
    if (len(loose_dp) > 0) ^ (len(loose_dm) > 0):
        # 检查整页未归组原子是否净中性
        page_chg = sum(
            c for n_el, _, c in all_nodes
            if not _has_ancestor_tag(n_el, parent_map, ("group",))
        )
        if page_chg == 0:
            ref_t = (loose_dp or loose_dm)[0]
            tp = parse_floats(ref_t.get("p"), 2)
            issues.append(
                LintIssue(
                    rule="charge_stereo",
                    rule_id="GR5-02",
                    code="unbalanced_partial_charge",
                    severity="warning",
                    message=(
                        f"中性分子偏电荷不成对（δ+ 数量={len(loose_dp)}，δ− 数量={len(loose_dm)}；"
                        "IUPAC GR-5.6 要求至少同时标出 δ+ 与 δ−）"
                    ),
                    element_ids=[t.get("id") for t in (loose_dp + loose_dm) if t.get("id")],
                    pos=(round(tp[0], 2), round(tp[1], 2)) if tp else None,
                    fixable=False,
                )
            )

    # GR5-03: mixed_formal_and_partial_charge（同一共振组内混用 δ± 与形式电荷）
    for grp in root.iter("group"):
        if grp not in targets:
            continue
        all_brks = [g for g in grp.findall("graphic") if g.get("GraphicType") == "Bracket"]
        if not all_brks:
            continue
        res_brks = [g for g in all_brks if _has_mech_tag(g, ("resonance_bracket",))]
        res_arrows = [
            a for a in grp.findall("arrow")
            if a.get("ArrowheadHead") == "Full" and a.get("ArrowheadTail") == "Full"
        ]
        if not res_brks and res_arrows:
            for brk in all_brks:
                bbb = element_bbox(brk)
                if bbb is None:
                    continue
                if any(
                    (abb := element_bbox(ar)) is not None
                    and abb.cx >= bbb.left - 2.0
                    and abb.cx <= bbb.right + 2.0
                    and abb.cy >= bbb.top - 2.0
                    and abb.cy <= bbb.bottom + 2.0
                    for ar in res_arrows
                ):
                    res_brks.append(brk)
            if not res_brks and len(all_brks) == 1:
                res_brks = list(all_brks)
        if not res_brks:
            continue

        has_rxn_arrow = any(
            a.get("ArrowheadHead") == "Full" and not a.get("ArrowheadTail")
            for a in grp.findall("arrow")
        )
        single_stage_res = (len(all_brks) == 1 and not has_rxn_arrow)

        def _in_brk(el: ET.Element, bbb, pad_r: float = 4.0, pad_t: float = 4.0) -> bool:
            ebb = element_bbox(el)
            if ebb is None:
                return False
            return (
                ebb.cx >= bbb.left - 4.0
                and ebb.cx <= bbb.right + pad_r
                and ebb.cy >= bbb.top - pad_t
                and ebb.cy <= bbb.bottom + 4.0
            )

        for rbrk in res_brks:
            rbb = element_bbox(rbrk)
            if single_stage_res or rbb is None:
                has_partial = any(_delta_kind(t) is not None for t in grp.iter("t"))
                has_formal = (
                    any((n.get("Charge") or "0").strip() not in ("", "0") for n in grp.iter("n"))
                    or any(
                        g.get("GraphicType") == "Symbol"
                        and g.get("SymbolType") in ("Plus", "Minus", "CirclePlus", "CircleMinus")
                        for g in grp.iter("graphic")
                    )
                    or any(_has_mech_tag(t, ("bracket_charge",)) for t in grp.iter("t"))
                )
            else:
                has_partial = any(_delta_kind(t) is not None and _in_brk(t, rbb) for t in grp.iter("t"))
                has_formal = (
                    any((n.get("Charge") or "0").strip() not in ("", "0") and _in_brk(n, rbb) for n in grp.iter("n"))
                    or any(
                        g.get("GraphicType") == "Symbol"
                        and g.get("SymbolType") in ("Plus", "Minus", "CirclePlus", "CircleMinus")
                        and _in_brk(g, rbb)
                        for g in grp.iter("graphic")
                    )
                    or any(_has_mech_tag(t, ("bracket_charge",)) and _in_brk(t, rbb, pad_r=20.0, pad_t=12.0) for t in grp.iter("t"))
                )
            if has_partial and has_formal:
                gbb = rbb if (not single_stage_res and rbb is not None) else element_bbox(grp)
                issues.append(
                    LintIssue(
                        rule="charge_stereo",
                        rule_id="GR5-03",
                        code="mixed_formal_and_partial_charge",
                        severity="warning",
                        message=(
                            f"共振组 #{grp.get('id') or '?'} 内同时混用了形式电荷与偏电荷 δ±"
                            "（IUPAC GR-5.6 建议统一使用形式电荷或离域括号电荷）"
                        ),
                        element_ids=[grp.get("id")] if grp.get("id") else [],
                        pos=(round(gbb.cx, 2), round(gbb.cy, 2)) if gbb else None,
                        fixable=False,
                    )
                )
                break

    # GR11-01: struct_annotation_distance（单分子结构下方主编号/标注距结构底缘 ∈ [0.35·BL, 2.2·BL]）
    for grp in root.iter("group"):
        if grp not in targets or _in_cycle_block(grp, parent_map) or _in_mech_ts_scope(grp, parent_map):
            continue
        if grp.findall("group") or grp.findall("arrow"):
            continue
        if any(g.get("GraphicType") == "Bracket" for g in grp.findall("graphic")):
            continue
        g_frags = grp.findall("fragment")
        if len(g_frags) != 1:
            continue
        frag = g_frags[0]
        if _in_coord_scope(frag, parent_map):
            continue
        fbox = _fragment_visual_bbox(frag, fmap, label_font, label_size)
        if fbox is None:
            continue
        below_ts: list[tuple[float, ET.Element, Rect, str]] = []
        for t in grp.findall("t"):
            if t not in targets or _has_mech_tag(t, _MECH_OVERLAY_TEXT_TAGS):
                continue
            txt = "".join(t.itertext()).strip()
            if not txt or txt == "+":
                continue
            tb = _estimate_text_bbox(
                t, font_map=fmap, default_font=caption_font, default_size=caption_size, shrink_bbox=0.0
            )
            if tb is None:
                continue
            if tb.top >= fbox.cy and tb.right >= fbox.left - bl and tb.left <= fbox.right + bl:
                below_ts.append((tb.top - fbox.bottom, t, tb, txt))
        if not below_ts:
            continue
        below_ts.sort(key=lambda item: item[0])
        gap, primary_t, ptb, ptxt = below_ts[0]
        if gap < 0.35 * bl - 0.05 or gap > 2.2 * bl + 0.05:
            tid = primary_t.get("id") or ""
            target_top = fbox.bottom + 0.75 * bl
            dy_fix = target_top - ptb.top
            issues.append(
                LintIssue(
                    rule="charge_stereo",
                    rule_id="GR11-01",
                    code="struct_annotation_distance",
                    severity="warning",
                    message=(
                        f"结构下方标注「{ptxt[:14]}」(#{tid or '?'}) 距结构底缘 {gap:.1f} pt"
                        f"（超出 [0.35·BL={0.35 * bl:.1f}, 2.2·BL={2.2 * bl:.1f}] pt，IUPAC GR-11.3）"
                    ),
                    element_ids=[tid] if tid else [],
                    pos=(round(ptb.cx, 2), round(ptb.cy, 2)),
                    fixable=True,
                    fix_data={"text_id": tid, "dy": round(dy_fix, 2), "group_id": grp.get("id") or ""},
                )
            )

    # GR11-02: unexplained_asterisk
    all_standalone_texts = [
        (t, "".join(t.itertext()).strip())
        for t in t_all
        if not _is_embedded_text(t, parent_map)
        and not _in_stoich_scope(t, parent_map)
        and "".join(t.itertext()).strip()
    ]
    has_asterisk_legend = any(
        "*" in txt and txt != "*" and len(txt) >= 4
        for _, txt in all_standalone_texts
    )
    if not has_asterisk_legend:
        frag_boxes = [
            fb for f in frags
            if (fb := _fragment_visual_bbox(f, fmap, label_font, label_size)) is not None
        ]
        for t, txt in all_standalone_texts:
            if t not in targets or txt != "*":
                continue
            tb = _estimate_text_bbox(
                t, font_map=fmap, default_font=caption_font, default_size=caption_size, shrink_bbox=0.0
            )
            if tb is None:
                continue
            pt = (tb.cx, tb.cy)
            if any(_point_to_bbox_dist(pt, fb) <= 2.5 * bl for fb in frag_boxes):
                tid = t.get("id") or ""
                issues.append(
                    LintIssue(
                        rule="charge_stereo",
                        rule_id="GR11-02",
                        code="unexplained_asterisk",
                        severity="warning",
                        message=(
                            f"孤立星号标注「*」(#{tid or '?'}) 缺少图例说明"
                            "（IUPAC GR-11.1.1 建议改用楔虚键或 (R)/(S) 构型标记）"
                        ),
                        element_ids=[tid] if tid else [],
                        pos=(round(tb.cx, 2), round(tb.cy, 2)),
                        fixable=False,
                    )
                )

    # STEP-01: step_mass_charge_imbalance（仅报告，绝不静默修改 CDXML）
    if run_step_balance:
        for sb in _check_step_balance_root(root):
            if sb.balanced or sb.has_unparsed_species:
                continue
            detail = "；".join(sb.notes)
            issues.append(
                LintIssue(
                    rule="charge_stereo",
                    rule_id="STEP-01",
                    code="step_mass_charge_imbalance",
                    severity="warning",
                    message=f"步骤 #{sb.step_index + 1} ({sb.step_id}) 质量/同位素/电荷不守恒：{detail}",
                    element_ids=list(sb.element_ids),
                    pos=sb.pos,
                    fixable=False,
                )
            )


# ------------------------------------------------------------ 规则组 10：mech_cycle (MECH-01 ~ MECH-06)
def _check_mech_cycle(
    root: ET.Element,
    frags: list[ET.Element],
    targets: set[ET.Element],
    preset: StylePreset,
    bl: float,
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element],
) -> None:
    fmap = _font_map(root)
    label_font = fmap.get(str(root.get("LabelFont") or "3"), preset.label_font) or preset.label_font
    caption_font = fmap.get(str(root.get("CaptionFont") or "3"), preset.caption_font) or preset.caption_font
    try:
        label_size = float(root.get("LabelSize") or preset.label_size)
    except ValueError:
        label_size = preset.label_size
    try:
        caption_size = float(root.get("CaptionSize") or preset.caption_size)
    except ValueError:
        caption_size = preset.caption_size

    # 预收集全部节点、标签盒、共价键与符号图形（供 MECH-01 / MECH-05 / MECH-07 / MECH-08 复用）
    node_records: list[tuple[ET.Element, str, tuple[float, float], BBox, int, int, float, int, int]] = []
    # (n_el, nid, pos, vis_bbox, z, charge, bos, num_h, rad_e)
    bond_records: list[tuple[ET.Element, str, str, str, tuple[float, float], tuple[float, float], float]] = []
    # (b_el, bid, a_id, b_id, pa, pb, order)
    node_pos_all: dict[str, tuple[float, float]] = {}
    node_z_all: dict[str, int] = {}
    node_frag_all: dict[str, ET.Element] = {}
    node_max_cov_order: dict[str, float] = {}
    node_cov_nbrs_all: dict[str, set[str]] = {}
    sn2_ts_blocks: set[ET.Element] = set()

    def _enclosing_mech_block(el: ET.Element) -> ET.Element | None:
        cur: ET.Element | None = el
        while cur is not None:
            if cur.tag == "group" and _has_mech_tag(cur, ("block",)):
                return cur
            cur = parent_map.get(cur)
        return None

    for frag in frags:
        pos_map: dict[str, tuple[float, float]] = {}
        node_map: dict[str, ET.Element] = {}
        bos_map: dict[str, float] = {}
        pb_adj: dict[str, list[str]] = {}
        pb_bonds_by_node: dict[str, list[ET.Element]] = {}
        cov_adj_f: dict[str, set[str]] = {}
        cov_bonds_by_node: dict[str, list[ET.Element]] = {}

        for n in frag.findall("n"):
            nid = n.get("id")
            p = _node_pos(n)
            if not nid or p is None:
                continue
            pos_map[nid] = p
            node_map[nid] = n
            bos_map[nid] = 0.0
            pb_adj[nid] = []
            pb_bonds_by_node[nid] = []
            cov_adj_f[nid] = set()
            cov_bonds_by_node[nid] = []
            node_pos_all[nid] = p
            node_frag_all[nid] = frag
            node_max_cov_order[nid] = 0.0
            node_cov_nbrs_all[nid] = set()

        for b in frag.findall("b"):
            a_id = b.get("B") or ""
            b_id = b.get("E") or ""
            if a_id not in pos_map or b_id not in pos_map:
                continue
            is_pb = _is_mech_partial_bond(b) or (b.get("Display") or "").strip() == "Dash"
            if is_pb:
                pb_adj[a_id].append(b_id)
                pb_adj[b_id].append(a_id)
                pb_bonds_by_node[a_id].append(b)
                pb_bonds_by_node[b_id].append(b)
                continue
            order = _parse_bond_order(b)
            bos_map[a_id] += order
            bos_map[b_id] += order
            cov_adj_f[a_id].add(b_id)
            cov_adj_f[b_id].add(a_id)
            cov_bonds_by_node[a_id].append(b)
            cov_bonds_by_node[b_id].append(b)
            node_max_cov_order[a_id] = max(node_max_cov_order[a_id], order)
            node_max_cov_order[b_id] = max(node_max_cov_order[b_id], order)
            node_cov_nbrs_all[a_id].add(b_id)
            node_cov_nbrs_all[b_id].add(a_id)
            bond_records.append((b, b.get("id") or "", a_id, b_id, pos_map[a_id], pos_map[b_id], order))

        node_z_f: dict[str, int] = {}
        for nid, n in node_map.items():
            p = pos_map[nid]
            vbox = _node_visual_bbox(n, fmap, label_font, label_size) or BBox(p[0], p[1], p[0], p[1])
            try:
                z = int(n.get("Element") or "6")
            except ValueError:
                z = 6
            node_z_f[nid] = z
            node_z_all[nid] = z
            try:
                chg = int(n.get("Charge") or "0")
            except ValueError:
                chg = 0
            rad_raw = (n.get("Radical") or "").strip()
            rad_e = 1 if rad_raw == "Doublet" else (2 if rad_raw in ("Triplet", "Biradical") else 0)
            if n.get("NumHydrogens") is not None:
                try:
                    nh = max(0, int(n.get("NumHydrogens") or "0"))
                except ValueError:
                    nh = 0
            else:
                tv = _default_implicit_valence(z, chg, bos_map[nid])
                nh = max(0, int(round(tv - bos_map[nid] - rad_e)))
            node_records.append((n, nid, p, vbox, z, chg, bos_map[nid], nh, rad_e))

        # MECH-03 (partial_bond_noncollinear_sn2) & MECH-08 (sn2_ts_missing_equatorial_h)
        frag_mech_block = _enclosing_mech_block(frag)
        frag_in_mech = (
            frag_mech_block is not None
            or _has_mech_tag(frag, ("ts_fragment",))
        )
        if frag in targets and not _in_coord_scope(frag, parent_map):
            for cid, pnbrs in pb_adj.items():
                if len(pnbrs) != 2:
                    continue
                u_id, v_id = pnbrs[0], pnbrs[1]
                # 豁免周环 TS（两端通过共价路径相连）
                cov_without_c = {k: list(v - {cid}) for k, v in cov_adj_f.items() if k != cid}
                if _bfs_shortest_path(cov_without_c, u_id, v_id, max_depth=8) is not None:
                    continue
                pc, pu, pv = pos_map[cid], pos_map[u_id], pos_map[v_id]
                v1 = (pu[0] - pc[0], pu[1] - pc[1])
                v2 = (pv[0] - pc[0], pv[1] - pc[1])
                l1, l2 = math.hypot(*v1), math.hypot(*v2)
                ang = 0.0
                if l1 > 1e-4 and l2 > 1e-4:
                    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
                    ang = math.degrees(math.acos(cos_a))
                    if ang < 165.0:
                        issues.append(
                            LintIssue(
                                rule="mech_cycle",
                                rule_id="MECH-03",
                                code="partial_bond_noncollinear_sn2",
                                severity="warning",
                                message=(
                                    f"SN2 过渡态中心原子 #{cid} 两根部分键夹角仅 {ang:.1f}° < 165.0°"
                                    "（线性背面进攻过渡态应接近 180°）"
                                ),
                                element_ids=[cid, u_id, v_id],
                                pos=pc,
                                fixable=False,
                            )
                        )

                # MECH-08: 检查共线 SN2 碳过渡态中心是否完整展开赤道氢与实/虚楔立体键
                if node_z_f.get(cid, 6) == 6 and ang >= 135.0:
                    pb_els = pb_bonds_by_node.get(cid, [])
                    is_mech_ts = frag_in_mech or any(_is_mech_partial_bond(pb) for pb in pb_els)
                    both_forming = (
                        len(pb_els) == 2
                        and all(_has_mech_tag(pb, ("partial_bond:forming",)) for pb in pb_els)
                    )
                    eq_cov_bonds = cov_bonds_by_node.get(cid, [])
                    has_mult_eq = any(_parse_bond_order(eb) >= 1.5 for eb in eq_cov_bonds)
                    if is_mech_ts and not both_forming and not has_mult_eq:
                        if frag_mech_block is not None:
                            sn2_ts_blocks.add(frag_mech_block)
                        c_el = node_map[cid]
                        explicit_nh = 0
                        if c_el.get("NumHydrogens") is not None:
                            try:
                                explicit_nh = max(0, int(c_el.get("NumHydrogens") or "0"))
                            except ValueError:
                                explicit_nh = 0
                        eq_cov_deg = len(eq_cov_bonds)
                        has_eq_h = any(node_z_f.get(nb_id, 6) == 1 for nb_id in cov_adj_f.get(cid, ()))
                        has_stereo_eq = any(
                            (eb.get("Display") or "").strip()
                            in ("WedgeBegin", "WedgedHashBegin", "WedgeEnd", "WedgedHashEnd")
                            for eb in eq_cov_bonds
                        )
                        if explicit_nh > 0 or eq_cov_deg < 3 or (has_eq_h and not has_stereo_eq):
                            reasons_08: list[str] = []
                            if explicit_nh > 0:
                                reasons_08.append(f"中心碳携带 {explicit_nh} 个隐式氢")
                            if eq_cov_deg < 3:
                                reasons_08.append(f"赤道面仅 {eq_cov_deg} 根显式共价键（应展开为 3 根 TBP 键）")
                            if has_eq_h and not has_stereo_eq:
                                reasons_08.append("显式赤道氢缺少楔/虚楔立体键")
                            issues.append(
                                LintIssue(
                                    rule="mech_cycle",
                                    rule_id="MECH-08",
                                    code="sn2_ts_missing_equatorial_h",
                                    severity="warning",
                                    message=(
                                        f"SN2 三角双锥过渡态中心碳 #{cid} 缺少完整赤道立体表示："
                                        + "；".join(reasons_08)
                                    ),
                                    element_ids=[cid],
                                    pos=pc,
                                    fixable=False,
                                )
                            )

    # 电子源符号图形与文本（供 MECH-05）
    e_source_pts: list[tuple[float, float]] = []
    for g in root.iter("graphic"):
        if (g.get("GraphicType") or "").strip() == "Symbol" and (g.get("SymbolType") or "").strip() in (
            "LonePair", "Electron", "Minus", "CircleMinus"
        ):
            bb = parse_floats(g.get("BoundingBox"), 4)
            if bb:
                e_source_pts.append((0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])))

    # 全部 <t> 实测包围框（供 MECH-01 端点碰撞检验）
    t_boxes_all: list[tuple[ET.Element, BBox]] = []
    for t in root.iter("t"):
        if _has_ancestor_tag(t, parent_map, ("objecttag",)):
            continue
        if _has_mech_tag(t, ("curved_arrow_label", "ts_mark", "bracket_charge")):
            continue
        raw_t = "".join(t.itertext()).strip()
        if not raw_t:
            continue
        in_n = parent_map.get(t) is not None and parent_map[t].tag == "n"
        tb = _estimate_text_bbox(
            t,
            font_map=fmap,
            default_font=label_font if in_n else caption_font,
            default_size=label_size if in_n else caption_size,
            shrink_bbox=0.5,
        )
        if tb is not None:
            t_boxes_all.append((t, BBox(tb.left, tb.top, tb.right, tb.bottom)))
        if not in_n and raw_t in ("\u2296", "\u2212", "-", "\u2022"):
            tp = parse_floats(t.get("p"), 2)
            if tp:
                e_source_pts.append((tp[0], tp[1]))

    # MECH-01 & MECH-05: curved_arrow 检查
    for ar in root.iter("arrow"):
        if ar not in targets or not _is_curved_mech_arrow(ar):
            continue
        aid = ar.get("id") or ""
        tail = parse_floats(ar.get("Tail3D"), 2)
        head = parse_floats(ar.get("Head3D"), 2)
        if tail is None or head is None:
            continue
        tail_pt = (tail[0], tail[1])
        head_pt = (head[0], head[1])

        # 确定起止关联原子与化学键
        endpoint_nids: set[str] = set()
        endpoint_bids: set[str] = set()
        for ep in (tail_pt, head_pt):
            best_n = (float("inf"), "")
            for _, nid, _, vbox, *_ in node_records:
                d = _point_to_bbox_dist(ep, vbox)
                if d < best_n[0]:
                    best_n = (d, nid)
            if best_n[0] <= 1.2 * bl and best_n[1]:
                endpoint_nids.add(best_n[1])
            best_b = (float("inf"), "", "", "")
            for _, bid, a_id, b_id, pa, pb, _ in bond_records:
                d = _geom_point_to_segment_dist(ep, pa, pb)
                if d < best_b[0]:
                    best_b = (d, bid, a_id, b_id)
            if best_b[0] <= 0.85 * bl and best_b[1]:
                endpoint_bids.add(best_b[1])

        # MECH-01: 端点落入非端点 <t> 框 或 弧线 15 点采样穿非端点共价键
        coll_reason = ""
        coll_pos: tuple[float, float] = tail_pt
        for t_el, tbox in t_boxes_all:
            if tbox.contains_point(tail_pt):
                coll_reason = f"箭尾落入文本「{''.join(t_el.itertext()).strip()[:10]}」内"
                coll_pos = tail_pt
                break
            if tbox.contains_point(head_pt):
                coll_reason = f"箭头落入文本「{''.join(t_el.itertext()).strip()[:10]}」内"
                coll_pos = head_pt
                break
        if not coll_reason:
            arc_pts = _arc_sample_points(ar, steps=15)
            if arc_pts and len(arc_pts) >= 5:
                for pt in arc_pts[2:-2]:
                    for _, bid, a_id, b_id, pa, pb, _ in bond_records:
                        if bid in endpoint_bids or a_id in endpoint_nids or b_id in endpoint_nids:
                            continue
                        if _geom_point_to_segment_dist(pt, pa, pb) < 0.12 * bl:
                            coll_reason = f"弯弧穿越非端点化学键 #{bid or '?'}"
                            coll_pos = (round(pt[0], 2), round(pt[1], 2))
                            break
                    if coll_reason:
                        break
        if coll_reason:
            issues.append(
                LintIssue(
                    rule="mech_cycle",
                    rule_id="MECH-01",
                    code="curved_arrow_endpoint_or_arc_collision",
                    severity="error",
                    message=f"机理弯箭头 #{aid or '?'} 碰撞：{coll_reason}",
                    element_ids=[aid] if aid else [],
                    pos=(round(coll_pos[0], 2), round(coll_pos[1], 2)),
                    fixable=False,
                )
            )

        # MECH-05: curved_arrow_no_electron_source
        # 1) 附近是否存在孤对电子/自由基/负电荷符号
        has_sym_src = any(math.hypot(tail_pt[0] - sx, tail_pt[1] - sy) <= 0.85 * bl for sx, sy in e_source_pts)
        # 2) 最近原子节点（按真实标签盒外缘距离）
        best_atom: tuple[float, tuple | None] = (float("inf"), None)
        for rec in node_records:
            d = _point_to_bbox_dist(tail_pt, rec[3])
            if d < best_atom[0]:
                best_atom = (d, rec)
        # 3) 最近共价键（σ单键要求投影在键中腹 t ∈ [0.28, 0.72] 且显著近于键而非端点原子；π多重键允许 t ∈ [0.15, 0.85]）
        best_bond_mid: tuple[float, float] = (float("inf"), 0.0)
        for _, bid, a_id, b_id, pa, pb, order in bond_records:
            if order < 0.99:
                continue
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            l2 = dx * dx + dy * dy
            if l2 < 1e-6:
                continue
            tproj = ((tail_pt[0] - pa[0]) * dx + (tail_pt[1] - pa[1]) * dy) / l2
            t_lo, t_hi = (0.15, 0.85) if order >= 1.5 else (0.28, 0.72)
            if t_lo <= tproj <= t_hi:
                d = _geom_point_to_segment_dist(tail_pt, pa, pb)
                if d < best_bond_mid[0]:
                    best_bond_mid = (d, order)

        valid_source = has_sym_src
        fail_detail = ""
        if not valid_source:
            bond_beats_atom = (
                best_bond_mid[0] <= 0.75 * bl
                and (
                    (best_bond_mid[1] >= 1.5 and best_bond_mid[0] <= best_atom[0])
                    or (best_bond_mid[1] < 1.5 and best_bond_mid[0] <= 0.70 * best_atom[0])
                )
            )
            if bond_beats_atom:
                valid_source = True
            elif best_atom[0] <= 1.25 * bl and best_atom[1] is not None:
                _, nid, _, _, z, chg, bos_val, nh, rad_e = best_atom[1]
                if z in _ALL_METALS or chg < 0 or rad_e >= 1:
                    valid_source = True
                else:
                    ve = _MAIN_GROUP_VALENCE_E.get(z)
                    if ve is not None:
                        free_e = ve - chg - int(round(bos_val + nh)) - rad_e
                        if free_e >= 2:
                            valid_source = True
                        else:
                            sym = _elem_symbol_from_z(z)
                            chg_s = f"{chg:+d}" if chg else ""
                            fail_detail = f"起点原子 {sym}{chg_s}(#{nid}) 无孤对电子、负电荷或自由基"
                    else:
                        valid_source = True
            else:
                fail_detail = "箭尾悬空于空白区域（> 1.5·BL 内无键或富电子原子）"

        if not valid_source:
            issues.append(
                LintIssue(
                    rule="mech_cycle",
                    rule_id="MECH-05",
                    code="curved_arrow_no_electron_source",
                    severity="error",
                    message=f"机理弯箭头 #{aid or '?'} 起点缺少合法电子源：{fail_detail}",
                    element_ids=[aid] if aid else [],
                    pos=(round(tail_pt[0], 2), round(tail_pt[1], 2)),
                    fixable=False,
                )
            )

    # MECH-02: ts_bracket_clipping_or_asym + 收集 TS 方括号包围框供 MECH-06 使用
    ts_bracket_boxes: list[tuple[str, BBox]] = []
    ts_mark_pts: list[tuple[float, float]] = []
    for t_el in root.iter("t"):
        if _has_ancestor_tag(t_el, parent_map, ("objecttag",)):
            continue
        txt_t = "".join(t_el.itertext()).strip()
        if "\u2021" in txt_t or _has_mech_tag(t_el, ("ts_mark",)):
            tp = parse_floats(t_el.get("p"), 2)
            if tp:
                ts_mark_pts.append((tp[0], tp[1]))

    h_arrows: list[tuple[str, float, float, float]] = []
    for ar in root.iter("arrow"):
        if not _is_straight_reaction_arrow(ar) or _in_cycle_block(ar, parent_map) or _in_energy_scope(ar, parent_map) or _in_stoich_scope(ar, parent_map):
            continue
        t3 = parse_floats(ar.get("Tail3D"), 2)
        h3 = parse_floats(ar.get("Head3D"), 2)
        if not t3 or not h3:
            continue
        if abs(h3[1] - t3[1]) <= max(8.0, 0.25 * abs(h3[0] - t3[0])):
            h_arrows.append((ar.get("id") or "?", min(t3[0], h3[0]), max(t3[0], h3[0]), 0.5 * (t3[1] + h3[1])))

    for g in root.iter("graphic"):
        if (g.get("GraphicType") or "").strip() != "Bracket":
            continue
        bb_raw = parse_floats(g.get("BoundingBox"), 4)
        if not bb_raw:
            continue
        b_box = BBox.from_coords(*bb_raw)
        bid = g.get("id") or ""
        is_res_brk = _has_mech_tag(g, ("resonance_bracket",))
        is_ts_brk = _has_mech_tag(g, ("ts_bracket",))
        if not is_ts_brk and not is_res_brk and ts_mark_pts:
            if any(
                abs(mx - b_box.right) <= 1.8 * bl and abs(my - b_box.top) <= 1.8 * bl
                for mx, my in ts_mark_pts
            ):
                is_ts_brk = True
        if is_ts_brk and not is_res_brk:
            ts_bracket_boxes.append((bid, b_box))
        if g not in targets:
            continue
        grp = parent_map.get(g)

        # Sub-check 1: inner content clipping（仅统计中心落在本括号范围内的子元素，排除同外层 <group> 的其他阶段）
        inner_box: BBox | None = None
        if grp is not None and grp.tag == "group":
            b_search = b_box.expand(0.5 * bl)
            for f in grp.findall("fragment"):
                fb = _fragment_visual_bbox(f, fmap, label_font, label_size)
                if fb is not None and b_search.contains_point((fb.cx, fb.cy)):
                    inner_box = fb if inner_box is None else inner_box.union(fb)
            for sg in grp.findall("graphic"):
                if sg is g or sg.get("GraphicType") == "Bracket":
                    continue
                sbb = parse_floats(sg.get("BoundingBox"), 4)
                if sbb:
                    sb = BBox.from_coords(*sbb)
                    if b_search.contains_point((sb.cx, sb.cy)):
                        inner_box = sb if inner_box is None else inner_box.union(sb)
            for sa in grp.findall("arrow"):
                if _is_curved_mech_arrow(sa):
                    sbb = parse_floats(sa.get("BoundingBox"), 4)
                    if sbb:
                        sb = BBox.from_coords(*sbb)
                        if b_search.contains_point((sb.cx, sb.cy)):
                            inner_box = sb if inner_box is None else inner_box.union(sb)

        clipped = False
        if inner_box is not None:
            if (
                inner_box.left < b_box.left + 0.15 * bl - 0.05
                or inner_box.right > b_box.right - 0.15 * bl + 0.05
                or inner_box.top < b_box.top + 0.10 * bl - 0.05
                or inner_box.bottom > b_box.bottom - 0.10 * bl + 0.05
            ):
                clipped = True

        # Sub-check 2: flanking horizontal arrow symmetry ratio > 1.35
        asym = False
        asym_ratio = 1.0
        asym_dx = 0.0
        y_tol = max(35.0, b_box.height * 0.75)
        left_cands = [(b_box.left - ax1, ax1) for _, ax0, ax1, ay in h_arrows if abs(ay - b_box.cy) <= y_tol and ax1 <= b_box.cx]
        right_cands = [(ax0 - b_box.right, ax0) for _, ax0, ax1, ay in h_arrows if abs(ay - b_box.cy) <= y_tol and ax0 >= b_box.cx]
        if left_cands and right_cands:
            gap_l, left_x1 = min(left_cands, key=lambda item: abs(item[0]))
            gap_r, right_x0 = min(right_cands, key=lambda item: abs(item[0]))
            if gap_l <= 0.0 or gap_r <= 0.0:
                asym = True
                asym_ratio = float("inf")
            else:
                asym_ratio = max(gap_l, gap_r) / min(gap_l, gap_r)
                if asym_ratio > 1.35:
                    asym = True
            target_cx = 0.5 * (left_x1 + right_x0)
            asym_dx = target_cx - b_box.cx

        if clipped or asym:
            reasons: list[str] = []
            if clipped:
                reasons.append("括号内边距不足导致内容被裁剪")
            if asym:
                r_txt = f"{asym_ratio:.2f}×" if math.isfinite(asym_ratio) else "∞"
                reasons.append(f"左右反应箭头净空严重不对称（{r_txt} > 1.35×）")
            pad_x = (
                preset.ratio("ts_bracket_pad_x_bl", 0.56) * bl
                if is_ts_brk
                else preset.ratio("res_bracket_pad_x_bl", 0.49) * bl
            )
            pad_y = (
                preset.ratio("ts_bracket_pad_y_bl", 0.38) * bl
                if is_ts_brk
                else preset.ratio("res_bracket_pad_y_bl", 0.25) * bl
            )
            issues.append(
                LintIssue(
                    rule="mech_cycle",
                    rule_id="MECH-02",
                    code="ts_bracket_clipping_or_asym",
                    severity="error",
                    message=f"方括号 #{bid or '?'} 异常：{'；'.join(reasons)}",
                    element_ids=[bid] if bid else [],
                    pos=(round(b_box.cx, 2), round(b_box.cy, 2)),
                    fixable=True,
                    fix_data={
                        "bracket_id": bid,
                        "group_id": grp.get("id") if (grp is not None and grp.tag == "group") else "",
                        "clipped": clipped,
                        "asym": asym,
                        "inner_box": [inner_box.left, inner_box.top, inner_box.right, inner_box.bottom] if inner_box else None,
                        "pad_x": pad_x,
                        "pad_y": pad_y,
                        "is_ts": is_ts_brk,
                        "bl": bl,
                        "fs": caption_size,
                        "asym_dx": round(asym_dx, 2),
                    },
                )
            )

    # MECH-06: curved_arrow_in_ts_bracket（过渡态方括号 ts_bracket 内严禁绘制弯箭头；resonance_bracket 合法豁免）
    if ts_bracket_boxes:
        for ar in root.iter("arrow"):
            if ar not in targets:
                continue
            if not (
                _is_curved_mech_arrow(ar)
                or (ar.get("AngularSize") is not None and not _in_cycle_block(ar, parent_map))
            ):
                continue
            tail = parse_floats(ar.get("Tail3D"), 2)
            head = parse_floats(ar.get("Head3D"), 2)
            if tail is None or head is None:
                continue
            tail_pt = (tail[0], tail[1])
            head_pt = (head[0], head[1])
            arc_pts = _arc_sample_points(ar, steps=15)
            mid_pt = (
                arc_pts[len(arc_pts) // 2]
                if arc_pts
                else (0.5 * (tail_pt[0] + head_pt[0]), 0.5 * (tail_pt[1] + head_pt[1]))
            )
            aid = ar.get("id") or ""
            for ts_bid, ts_box in ts_bracket_boxes:
                hit_pt = next((pt for pt in (tail_pt, head_pt, mid_pt) if ts_box.contains_point(pt)), None)
                if hit_pt is not None:
                    issues.append(
                        LintIssue(
                            rule="mech_cycle",
                            rule_id="MECH-06",
                            code="curved_arrow_in_ts_bracket",
                            severity="error",
                            message=(
                                f"过渡态方括号 #{ts_bid or '?'} 内严禁绘制电子推动弯箭头 #{aid or '?'}"
                                "（弯箭头仅允许画在反应物或中间体上）"
                            ),
                            element_ids=[x for x in (aid, ts_bid) if x],
                            pos=(round(hit_pt[0], 2), round(hit_pt[1], 2)),
                            fixable=False,
                        )
                    )
                    break

    # MECH-04: cycle_or_text_pairwise_overlap（全图独立 <t> > 0.5 pt²；cycle_block 内 > 0.0 pt²）
    reported_pairs: set[frozenset[int]] = set()
    standalone_items: list[tuple[ET.Element, BBox, str, bool]] = []
    for t in root.iter("t"):
        if t not in targets or _is_embedded_text(t, parent_map):
            continue
        raw_t = "".join(t.itertext()).strip()
        if not raw_t:
            continue
        tb = _estimate_text_bbox(
            t,
            font_map=fmap,
            default_font=caption_font,
            default_size=caption_size,
            shrink_bbox=0.0,
            prefer_measured=True,
        )
        if tb is not None:
            standalone_items.append((t, BBox(tb.left, tb.top, tb.right, tb.bottom), raw_t, _in_cycle_block(t, parent_map)))

    # 1) 独立文本两两重叠
    for i in range(len(standalone_items)):
        t1, b1, txt1, in_c1 = standalone_items[i]
        for j in range(i + 1, len(standalone_items)):
            t2, b2, txt2, in_c2 = standalone_items[j]
            area = b1.overlap_area(b2)
            thresh = 1e-4 if (in_c1 and in_c2) else 0.5
            if area > thresh:
                pair_key = frozenset((id(t1), id(t2)))
                if pair_key in reported_pairs:
                    continue
                reported_pairs.add(pair_key)
                id1 = t1.get("id") or ""
                id2 = t2.get("id") or ""
                p1 = txt1[:16] + ("…" if len(txt1) > 16 else "")
                p2 = txt2[:16] + ("…" if len(txt2) > 16 else "")
                cx = 0.5 * (max(b1.left, b2.left) + min(b1.right, b2.right))
                cy = 0.5 * (max(b1.top, b2.top) + min(b1.bottom, b2.bottom))
                issues.append(
                    LintIssue(
                        rule="mech_cycle",
                        rule_id="MECH-04",
                        code="cycle_or_text_pairwise_overlap",
                        severity="error",
                        message=f"文本「{p1}」(#{id1 or '?'}) 与「{p2}」(#{id2 or '?'}) 发生视觉重叠（{area:.2f} pt²）",
                        element_ids=[x for x in (id1, id2) if x],
                        pos=(round(cx, 2), round(cy, 2)),
                        fixable=False,
                    )
                )

    # 2) cycle_block 内 fragment 与文本 / fragment 两两重叠
    for grp in root.iter("group"):
        if grp not in targets or not _has_mech_tag(grp, ("cycle_block",)):
            continue
        cyc_frags: list[tuple[ET.Element, BBox]] = []
        for f in grp.iter("fragment"):
            if f not in targets or _has_ancestor_tag(f, parent_map, ("n",)):
                continue
            fb = _fragment_visual_bbox(f, fmap, label_font, label_size)
            if fb is not None:
                cyc_frags.append((f, fb))
        cyc_texts = [
            (t, bb, txt)
            for t, bb, txt, in_c in standalone_items
            if in_c and (t in set(grp.iter("t")))
        ]
        for i in range(len(cyc_frags)):
            f1, fb1 = cyc_frags[i]
            for j in range(i + 1, len(cyc_frags)):
                f2, fb2 = cyc_frags[j]
                area = fb1.overlap_area(fb2)
                if area > 1e-4:
                    id1, id2 = f1.get("id") or "", f2.get("id") or ""
                    issues.append(
                        LintIssue(
                            rule="mech_cycle",
                            rule_id="MECH-04",
                            code="cycle_or_text_pairwise_overlap",
                            severity="error",
                            message=f"催化循环内结构片段 #{id1 or '?'} 与 #{id2 or '?'} 发生重叠（{area:.2f} pt²）",
                            element_ids=[x for x in (id1, id2) if x],
                            pos=(round(0.5 * (fb1.cx + fb2.cx), 2), round(0.5 * (fb1.cy + fb2.cy), 2)),
                            fixable=False,
                        )
                    )
        for f, fb in cyc_frags:
            fid = f.get("id") or ""
            for t, tb, txt in cyc_texts:
                area = fb.overlap_area(tb)
                if area > 1e-4:
                    tid = t.get("id") or ""
                    issues.append(
                        LintIssue(
                            rule="mech_cycle",
                            rule_id="MECH-04",
                            code="cycle_or_text_pairwise_overlap",
                            severity="error",
                            message=f"催化循环内文本「{txt[:16]}」(#{tid or '?'}) 与结构片段 #{fid or '?'} 重叠（{area:.2f} pt²）",
                            element_ids=[x for x in (tid, fid) if x],
                            pos=(round(tb.cx, 2), round(tb.cy, 2)),
                            fixable=False,
                        )
                    )


    # MECH-07: sn2_frontside_attack（反应物阶段亲核试剂与离去基位于中心碳同侧 -> 正面进攻错误）
    _SN2_LG_ELEMENTS = {7, 8, 9, 15, 16, 17, 35, 53}
    _SN2_HALOGENS = {9, 17, 35, 53}
    curved_by_block: dict[ET.Element | None, list[tuple[str, str, tuple[str, str, float] | None, str]]] = {}
    for ar in root.iter("arrow"):
        if ar not in targets or not _is_curved_mech_arrow(ar):
            continue
        tail = parse_floats(ar.get("Tail3D"), 2)
        head = parse_floats(ar.get("Head3D"), 2)
        if tail is None or head is None:
            continue
        tail_pt = (tail[0], tail[1])
        head_pt = (head[0], head[1])
        aid = ar.get("id") or ""

        best_tn = (float("inf"), "")
        best_hn = (float("inf"), "")
        for _, nid, _, vbox, *_ in node_records:
            dt = _point_to_bbox_dist(tail_pt, vbox)
            if dt < best_tn[0]:
                best_tn = (dt, nid)
            dh = _point_to_bbox_dist(head_pt, vbox)
            if dh < best_hn[0]:
                best_hn = (dh, nid)
        t_nid = best_tn[1] if best_tn[0] <= 1.25 * bl else ""
        h_nid = best_hn[1] if best_hn[0] <= 1.25 * bl else ""

        best_tb: tuple[float, tuple[str, str, float] | None] = (float("inf"), None)
        for _, _, a_id, b_id, pa, pb, order in bond_records:
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            l2 = dx * dx + dy * dy
            if l2 < 1e-6:
                continue
            tproj = ((tail_pt[0] - pa[0]) * dx + (tail_pt[1] - pa[1]) * dy) / l2
            if 0.15 <= tproj <= 0.85:
                db = _geom_point_to_segment_dist(tail_pt, pa, pb)
                if db < best_tb[0]:
                    best_tb = (db, (a_id, b_id, order))
        t_bond = best_tb[1] if best_tb[0] <= 0.75 * bl else None
        blk = _enclosing_mech_block(ar)
        curved_by_block.setdefault(blk, []).append((aid, t_nid, t_bond, h_nid))

    reported_frontside: set[tuple[str, str]] = set()
    for blk, ca_list in curved_by_block.items():
        # 1) 识别同块内从 C-LG 单键中腹指向离去杂原子的断键弯箭头
        cleavages_by_c: dict[str, list[tuple[str, str]]] = {}
        for aid, _, t_bond, h_nid in ca_list:
            if t_bond is None or not h_nid:
                continue
            a_id, b_id, order = t_bond
            if order >= 1.5 or h_nid not in (a_id, b_id):
                continue
            c_nid = b_id if h_nid == a_id else a_id
            lg_nid = h_nid
            if (
                node_z_all.get(c_nid, 0) == 6
                and node_max_cov_order.get(c_nid, 0.0) < 1.5
                and node_z_all.get(lg_nid, 0) in _SN2_LG_ELEMENTS
            ):
                cleavages_by_c.setdefault(c_nid, []).append((lg_nid, aid))

        # 2) 识别跨片段指向同一饱和中心碳的亲核进攻弯箭头，检查 Nu 与 LG 是否位于中心碳同一水平侧
        for aid, t_nid, _, h_nid in ca_list:
            if not t_nid or not h_nid or t_nid == h_nid:
                continue
            if node_z_all.get(h_nid, 0) != 6 or node_max_cov_order.get(h_nid, 0.0) >= 1.5:
                continue
            f_nu = node_frag_all.get(t_nid)
            f_c = node_frag_all.get(h_nid)
            if f_nu is None or f_c is None or f_nu is f_c:
                continue
            lgs = list(cleavages_by_c.get(h_nid, ()))
            if not lgs and blk is not None and blk in sn2_ts_blocks:
                hal_nbrs = [nb for nb in node_cov_nbrs_all.get(h_nid, ()) if node_z_all.get(nb, 0) in _SN2_HALOGENS]
                if len(hal_nbrs) == 1:
                    lgs.append((hal_nbrs[0], ""))
            if not lgs:
                continue
            nu_pos = node_pos_all.get(t_nid)
            c_pos = node_pos_all.get(h_nid)
            if nu_pos is None or c_pos is None:
                continue
            dx_nu = nu_pos[0] - c_pos[0]
            if abs(dx_nu) < 3.0:
                continue
            for lg_nid, cl_aid in lgs:
                lg_pos = node_pos_all.get(lg_nid)
                if lg_pos is None:
                    continue
                dx_lg = lg_pos[0] - c_pos[0]
                if abs(dx_lg) < 3.0:
                    continue
                if dx_nu * dx_lg > 0.0:
                    fkey = (h_nid, lg_nid)
                    if fkey in reported_frontside:
                        continue
                    reported_frontside.add(fkey)
                    el_ids = [x for x in (t_nid, h_nid, lg_nid, aid, cl_aid) if x]
                    issues.append(
                        LintIssue(
                            rule="mech_cycle",
                            rule_id="MECH-07",
                            code="sn2_frontside_attack",
                            severity="error",
                            message=(
                                f"SN2 反应物中心碳 #{h_nid} 为正面进攻错误："
                                f"亲核试剂 #{t_nid} 与离去基 #{lg_nid} 位于中心碳同侧"
                                "（应水平翻转底物使离去基背向亲核试剂）"
                            ),
                            element_ids=el_ids,
                            pos=(round(c_pos[0], 2), round(c_pos[1], 2)),
                            fixable=False,
                        )
                    )


def _seg_to_bbox_dist_ep(p0: tuple[float, float], p1: tuple[float, float], box: BBox) -> float:
    if _geom_segment_intersects_rect(p0, p1, box, pad=0.0):
        return 0.0
    dx0, dy0 = max(box.left - p0[0], 0.0, p0[0] - box.right), max(box.top - p0[1], 0.0, p0[1] - box.bottom)
    dx1, dy1 = max(box.left - p1[0], 0.0, p1[0] - box.right), max(box.top - p1[1], 0.0, p1[1] - box.bottom)
    corners = ((box.left, box.top), (box.right, box.top), (box.right, box.bottom), (box.left, box.bottom))
    return min(math.hypot(dx0, dy0), math.hypot(dx1, dy1), min(_geom_point_to_segment_dist(c, p0, p1) for c in corners))


def _check_energy_profile(
    root: ET.Element,
    targets: set[ET.Element],
    preset: StylePreset,
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element],
) -> None:
    """对 ChemChat_Energy 自由能剖面图执行真实势能面拓扑与排版碰撞自检（PES-01..PES-05）。"""
    fmap = _font_map(root)
    caption_font = fmap.get(str(root.get("CaptionFont") or "3"), preset.caption_font) or preset.caption_font
    try:
        caption_size = float(root.get("CaptionSize") or preset.caption_size)
    except ValueError:
        caption_size = preset.caption_size

    for grp in root.iter("group"):
        if grp not in targets or not _has_energy_tag(grp):
            continue
        gid = grp.get("id") or ""
        gbb = element_bbox(grp)
        gpos = (round(gbb.cx, 2), round(gbb.cy, 2)) if gbb is not None else None

        # 1. 读取 ChemChat_Energy_Meta 执行 PES-01/02/03/04
        meta_raw = next(
            (
                ot.get("Value") or ""
                for ot in grp.findall("objecttag")
                if ot.get("Name") == ENERGY_META_TAG_NAME
            ),
            "",
        )
        if meta_raw:
            try:
                meta = json.loads(meta_raw)
            except (ValueError, TypeError):
                meta = None
            if isinstance(meta, dict):
                paths = meta.get("paths") or []
                multi = len(paths) > 1
                drawn_barriers = meta.get("drawn_barriers") or []
                show_barriers = bool(meta.get("show_barriers", True))
                double_arrows = [
                    ar for ar in grp.iter("arrow")
                    if (ar.get("ArrowheadTail") or "").strip() not in ("", "None")
                ]

                for pi, p in enumerate(paths):
                    if not isinstance(p, dict):
                        continue
                    states = [st for st in (p.get("states") or []) if isinstance(st, dict)]
                    n = len(states)
                    pname = str(p.get("name") or "").strip()
                    p_tag = f"路径「{pname}」" if pname else (f"路径 #{pi + 1}" if multi else "路径")

                    for i in range(n - 1):
                        a, b = states[i], states[i + 1]
                        ka, kb = str(a.get("kind") or "minimum"), str(b.get("kind") or "minimum")
                        la, lb = str(a.get("label") or "?"), str(b.get("label") or "?")
                        if ka == "minimum" and kb == "minimum" and i > 0 and (i + 1) < (n - 1):
                            issues.append(
                                LintIssue(
                                    rule="mech_cycle",
                                    rule_id="PES-01",
                                    code="pes_adjacent_minima",
                                    severity="error",
                                    message=f"势能面 {p_tag} 存在内部极小值直连：{la} → {lb} 之间缺少过渡态 TS（疑为 TS/INT 顺序颠倒）",
                                    element_ids=[gid] if gid else [],
                                    pos=gpos,
                                    fixable=False,
                                )
                            )
                        elif ka == "ts" and kb == "ts":
                            issues.append(
                                LintIssue(
                                    rule="mech_cycle",
                                    rule_id="PES-02",
                                    code="pes_adjacent_ts",
                                    severity="error",
                                    message=f"势能面 {p_tag} 存在相邻过渡态直连：{la} → {lb}，两者间必须存在中间体极小值",
                                    element_ids=[gid] if gid else [],
                                    pos=gpos,
                                    fixable=False,
                                )
                            )
                    for i in range(1, n - 1):
                        st = states[i]
                        if str(st.get("kind") or "") == "ts":
                            try:
                                e_cur = float(st.get("energy"))
                                e_prev = float(states[i - 1].get("energy"))
                                e_next = float(states[i + 1].get("energy"))
                            except (TypeError, ValueError):
                                continue
                            if not (e_cur > e_prev and e_cur > e_next):
                                issues.append(
                                    LintIssue(
                                        rule="mech_cycle",
                                        rule_id="PES-03",
                                        code="pes_ts_not_local_max",
                                        severity="error",
                                        message=(
                                            f"势能面 {p_tag} 过渡态 {st.get('label', '?')} ({e_cur:g}) 不是局部能量极大值"
                                            f"（邻态 {e_prev:g}, {e_next:g}）"
                                        ),
                                        element_ids=[gid] if gid else [],
                                        pos=gpos,
                                        fixable=False,
                                    )
                                )

                    if show_barriers:
                        best_rds: tuple[float, str, str] | None = None
                        for j, st in enumerate(states):
                            if str(st.get("kind") or "") != "ts" or j == 0:
                                continue
                            prev_mins = [k for k in range(j - 1, -1, -1) if str(states[k].get("kind") or "") != "ts"]
                            ri = prev_mins[0] if prev_mins else 0
                            try:
                                dg = float(st.get("energy")) - float(states[ri].get("energy"))
                            except (TypeError, ValueError):
                                continue
                            if dg > 0.5 and (best_rds is None or dg > best_rds[0]):
                                best_rds = (dg, str(states[ri].get("label") or "?"), str(st.get("label") or "?"))
                        if best_rds is not None:
                            rds_dg, rds_from, rds_to = best_rds
                            has_rds_drawn = bool(double_arrows) and any(
                                isinstance(db, dict)
                                and int(db.get("path_index", -1)) == pi
                                and (
                                    str(db.get("to") or "").strip().lower() == rds_to.strip().lower()
                                    or abs(float(db.get("dg") or -1e9) - rds_dg) < 0.2
                                )
                                for db in drawn_barriers
                            )
                            if not has_rds_drawn:
                                issues.append(
                                    LintIssue(
                                        rule="mech_cycle",
                                        rule_id="PES-04",
                                        code="pes_missing_rds_barrier",
                                        severity="warning",
                                        message=f"势能面 {p_tag} 启用能垒标注但漏标决速步 RDS（{rds_from} → {rds_to}, ΔG‡ = {rds_dg:.1f}）",
                                        element_ids=[gid] if gid else [],
                                        pos=gpos,
                                        fixable=False,
                                    )
                                )

        # 2. PES-05：自由能块内文本与线段/箭头实测碰撞与文本重叠检查
        ep_texts: list[tuple[str, str, BBox]] = []
        ep_lines: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
        ep_arrows: list[tuple[str, tuple[float, float], tuple[float, float]]] = []

        for gr in grp.iter("graphic"):
            if (gr.get("GraphicType") or "").strip() != "Line":
                continue
            bb = parse_floats(gr.get("BoundingBox"), 4)
            if bb is not None:
                ep_lines.append((gr.get("id") or "?", (bb[0], bb[1]), (bb[2], bb[3])))
        for ar in grp.iter("arrow"):
            t3 = parse_floats(ar.get("Tail3D"), 2)
            h3 = parse_floats(ar.get("Head3D"), 2)
            if t3 is None or h3 is None:
                continue
            has_head = (
                (ar.get("ArrowheadHead") or "").strip() not in ("", "None")
                or (ar.get("ArrowheadTail") or "").strip() not in ("", "None")
            )
            if not has_head:
                ep_lines.append((ar.get("id") or "?", (t3[0], t3[1]), (h3[0], h3[1])))
            else:
                ep_arrows.append((ar.get("id") or "?", (t3[0], t3[1]), (h3[0], h3[1])))
        for t in grp.iter("t"):
            if _has_ancestor_tag(t, parent_map, ("objecttag",)):
                continue
            raw_t = "".join(t.itertext()).strip()
            if not raw_t:
                continue
            tb = _estimate_text_bbox(
                t, font_map=fmap, default_font=caption_font, default_size=caption_size,
                shrink_bbox=0.0, prefer_measured=True,
            )
            if tb is not None:
                ep_texts.append((t.get("id") or "?", raw_t, BBox(tb.left, tb.top, tb.right, tb.bottom)))

        for i in range(len(ep_texts)):
            id1, txt1, b1 = ep_texts[i]
            for j in range(i + 1, len(ep_texts)):
                id2, txt2, b2 = ep_texts[j]
                area = b1.overlap_area(b2)
                if area > 0.05:
                    issues.append(
                        LintIssue(
                            rule="mech_cycle",
                            rule_id="PES-05",
                            code="pes_label_collision",
                            severity="error",
                            message=f"自由能图文本「{txt1[:16]}」(#{id1}) 与「{txt2[:16]}」(#{id2}) 重叠（{area:.2f} pt²）",
                            element_ids=[x for x in (id1, id2) if x != "?"],
                            pos=(round(0.5 * (b1.cx + b2.cx), 2), round(0.5 * (b1.cy + b2.cy), 2)),
                            fixable=False,
                        )
                    )
        for tid, txt, bb in ep_texts:
            for aid, p0, p1 in ep_arrows:
                d = _seg_to_bbox_dist_ep(p0, p1, bb)
                if d < 1.5:
                    issues.append(
                        LintIssue(
                            rule="mech_cycle",
                            rule_id="PES-05",
                            code="pes_label_collision",
                            severity="error" if d < 0.05 else "warning",
                            message=f"自由能图文本「{txt[:16]}」(#{tid}) 与箭头 #{aid} 碰撞/过近（{d:.2f} pt < 1.5 pt）",
                            element_ids=[x for x in (tid, aid) if x != "?"],
                            pos=(round(bb.cx, 2), round(bb.cy, 2)),
                            fixable=False,
                        )
                    )
            for lid, p0, p1 in ep_lines:
                d = _seg_to_bbox_dist_ep(p0, p1, bb)
                if d < 0.8:
                    issues.append(
                        LintIssue(
                            rule="mech_cycle",
                            rule_id="PES-05",
                            code="pes_label_collision",
                            severity="error" if d < 0.05 else "warning",
                            message=f"自由能图文本「{txt[:16]}」(#{tid}) 与能级/连接线 #{lid} 碰撞/压线（{d:.2f} pt < 0.8 pt）",
                            element_ids=[x for x in (tid, lid) if x != "?"],
                            pos=(round(bb.cx, 2), round(bb.cy, 2)),
                            fixable=False,
                        )
                    )


# ------------------------------------------------------------ 公开检查入口
def _expand_active_rules(
    rules: list[str] | tuple[str, ...] | None,
    *,
    check_balance: bool = False,
) -> tuple[set[str], bool, bool]:
    """返回 (active_rules, run_step_balance, explicit_rules_passed)。"""
    if rules is None:
        return set(_DEFAULT_LINT_RULES), bool(check_balance), False
    norm = {str(r).strip().lower() for r in rules if str(r).strip()}
    run_bal = bool(check_balance)
    if "all" in norm:
        norm.discard("all")
        norm.update(_DEFAULT_LINT_RULES)
        run_bal = True
    if "step_balance" in norm or "balance" in norm:
        norm.discard("step_balance")
        norm.discard("balance")
        norm.add("charge_stereo")
        run_bal = True
    is_targeted = norm != set(_DEFAULT_LINT_RULES)
    return norm, run_bal, is_targeted


def lint_cdxml(
    cdxml: str,
    *,
    selection_cdxml: str | None = None,
    scope: str = "auto",
    rules: list[str] | tuple[str, ...] | None = None,
    close_tol: float = 3.5,
    style: str | StylePreset | None = None,
    check_balance: bool = False,
) -> LintReport:
    """只读检查 CDXML 化学合理性、IUPAC 2008 与出版级规范，返回 LintReport（绝不修改传入 CDXML）。"""
    if not has_drawable_content(cdxml):
        return LintReport(cdxml=cdxml, scope_applied="all", warnings=["当前画布为空，没有可检查的结构。"])

    _, body = extract_xml_header(cdxml)
    root = ET.fromstring(body)
    scope_applied, targets = resolve_target_elements(root, selection_cdxml, scope)
    if scope_applied == "selection" and not targets:
        return LintReport(
            cdxml=cdxml,
            scope_applied="selection",
            warnings=["未在当前文档中匹配到选中对象。"],
        )

    active_rules, run_step_balance, explicit_rules = _expand_active_rules(rules, check_balance=check_balance)
    frags = top_fragments(root)
    parent_map = {child: parent for parent in root.iter() for child in parent}
    preset = _infer_style_preset(root, style)
    bl = _doc_bond_length(root, frags, preset)
    issues: list[LintIssue] = []

    if "valence" in active_rules:
        _check_valence(
            frags,
            targets,
            issues,
            parent_map=parent_map,
            skip_pentavalent_nitro_azide=("valence_iupac" in active_rules),
        )
    if "topology" in active_rules:
        _check_topology(frags, targets, close_tol, issues, parent_map=parent_map)
    if "label" in active_rules:
        _check_labels(frags, targets, issues, parent_map=parent_map)
    if "overlap" in active_rules:
        _check_overlaps(
            root,
            frags,
            targets,
            issues,
            parent_map=parent_map,
            skip_text_text_overlap=("mech_cycle" in active_rules),
        )
    if "style_pub" in active_rules:
        _check_style_pub(
            root,
            targets,
            preset,
            scope_applied,
            issues,
            parent_map,
            explicit_style_pub=explicit_rules,
        )
    if "bond_geom" in active_rules:
        _check_bond_geom(
            root,
            frags,
            targets,
            preset,
            bl,
            scope_applied,
            issues,
            parent_map,
            explicit_bond_geom=explicit_rules,
        )
    if "label_iupac" in active_rules:
        _check_label_iupac(root, frags, targets, preset, bl, issues, parent_map)
    if "valence_iupac" in active_rules:
        _check_valence_iupac(frags, targets, issues, parent_map, root=root)
    if "charge_stereo" in active_rules:
        _check_charge_stereo(
            root,
            frags,
            targets,
            preset,
            bl,
            issues,
            parent_map,
            run_step_balance=run_step_balance,
        )
    if "mech_cycle" in active_rules:
        _check_mech_cycle(root, frags, targets, preset, bl, issues, parent_map)
        _check_energy_profile(root, targets, preset, issues, parent_map)

    return LintReport(cdxml=cdxml, issues=issues, scope_applied=scope_applied)


# ------------------------------------------------------------ 确定性安全修复
def _apply_label_text_fix(n: ET.Element, corrected: str) -> bool:
    t = n.find("t")
    if t is None:
        return False
    runs = t.findall("s")
    if not runs:
        raw = t.text or ""
        stripped = raw.strip()
        if not stripped or len(stripped) != len(corrected):
            t.text = corrected
        else:
            lead = raw[: len(raw) - len(raw.lstrip())]
            trail = raw[len(raw.rstrip()) :]
            t.text = f"{lead}{corrected}{trail}"
        return True

    full_raw = "".join(s.text or "" for s in runs)
    lead_len = len(full_raw) - len(full_raw.lstrip())
    core_len = len(full_raw.strip())
    if core_len == len(corrected):
        pos = 0
        for s in runs:
            txt = s.text or ""
            new_chars: list[str] = []
            for ch in txt:
                idx_in_core = pos - lead_len
                if 0 <= idx_in_core < core_len:
                    new_chars.append(corrected[idx_in_core])
                else:
                    new_chars.append(ch)
                pos += 1
            s.text = "".join(new_chars)
        return True

    runs[0].text = corrected
    for extra in runs[1:]:
        extra.text = ""
    return True


def _refresh_frag_bbox_if_present(frag: ET.Element) -> None:
    if frag.get("BoundingBox") is None:
        return
    pts: list[tuple[float, float]] = []
    for n in frag.findall("n"):
        p = _node_pos(n)
        if p:
            pts.append(p)
    if pts:
        xs = [x for x, _ in pts]
        ys = [y for _, y in pts]
        frag.set("BoundingBox", f"{min(xs):.2f} {min(ys):.2f} {max(xs):.2f} {max(ys):.2f}")


def _merge_close_endpoints(root: ET.Element, keep_id: str, drop_id: str) -> bool:
    parent_map = {child: parent for parent in root.iter() for child in parent}
    keep_n: ET.Element | None = None
    drop_n: ET.Element | None = None
    for frag in top_fragments(root):
        for n in frag.findall("n"):
            nid = n.get("id")
            if nid == keep_id:
                keep_n = n
            elif nid == drop_id:
                drop_n = n
    if keep_n is None or drop_n is None:
        return False

    frag_keep = parent_map.get(keep_n)
    frag_drop = parent_map.get(drop_n)
    if frag_keep is None or frag_drop is None or frag_keep.tag != "fragment" or frag_drop.tag != "fragment":
        return False

    ok_merge, _ = _evaluate_endpoint_merge_safety(
        frag_keep, keep_n, frag_drop, drop_n, parent_map=parent_map
    )
    if not ok_merge:
        return False

    pk = _node_pos(keep_n)
    pd = _node_pos(drop_n)
    if pk and pd:
        mx = (pk[0] + pd[0]) / 2.0
        my = (pk[1] + pd[1]) / 2.0
        keep_n.set("p", f"{mx:.2f} {my:.2f}")

    # 先迁移跨 fragment 子元素
    if frag_drop is not frag_keep:
        frag_drop.remove(drop_n)
        for child in list(frag_drop):
            frag_drop.remove(child)
            frag_keep.append(child)
        drop_parent = parent_map.get(frag_drop)
        if drop_parent is not None and len(list(frag_drop)) == 0:
            drop_parent.remove(frag_drop)
    else:
        frag_drop.remove(drop_n)

    # 重定向键端点并移除自环/重复键
    seen_edges: set[frozenset[str]] = set()
    for b in list(frag_keep.findall("b")):
        ba = b.get("B") or ""
        be = b.get("E") or ""
        if ba == drop_id:
            ba = keep_id
            b.set("B", keep_id)
        if be == drop_id:
            be = keep_id
            b.set("E", keep_id)
        if ba == be:
            frag_keep.remove(b)
            continue
        edge = frozenset((ba, be))
        if edge in seen_edges:
            frag_keep.remove(b)
            continue
        seen_edges.add(edge)

    _refresh_frag_bbox_if_present(frag_keep)
    return True


def _ensure_font_entry(
    root: ET.Element,
    font_name: str,
    *,
    charset: str = "iso-8859-1",
    preferred_id: str | None = None,
) -> str:
    """在 `<fonttable>` 中查找或新增字体声明并返回其 id（复用已有条目以最小化改动）。"""
    ft = root.find("fonttable")
    if ft is None:
        ft = ET.Element("fonttable")
        root.insert(0, ft)
    target_low = font_name.strip().lower()
    used_ids: set[str] = set()
    for f in ft.findall("font"):
        fid = f.get("id")
        if fid:
            used_ids.add(fid)
        if (f.get("name") or "").strip().lower() == target_low and fid:
            return fid
    if preferred_id and preferred_id not in used_ids:
        new_id = preferred_id
    else:
        cand = 3
        while str(cand) in used_ids:
            cand += 1
        new_id = str(cand)
    ET.SubElement(ft, "font", {"id": new_id, "charset": charset, "name": font_name})
    return new_id


def _shift_element_xy(el: ET.Element, dx: float, dy: float) -> None:
    """将 CDXML 元素及其全部子孙的几何坐标平移 (dx, dy)。"""
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return
    for sub in el.iter():
        p = parse_floats(sub.get("p"), 2)
        if p is not None:
            sub.set("p", f"{p[0] + dx:.2f} {p[1] + dy:.2f}")
        bb = parse_floats(sub.get("BoundingBox"), 4)
        if bb is not None:
            sub.set(
                "BoundingBox",
                f"{bb[0] + dx:.2f} {bb[1] + dy:.2f} {bb[2] + dx:.2f} {bb[3] + dy:.2f}",
            )
        for attr3 in ("Head3D", "Tail3D", "Center3D", "MajorAxisEnd3D", "MinorAxisEnd3D"):
            v3 = parse_floats(sub.get(attr3), 3)
            if v3 is not None:
                sub.set(attr3, f"{v3[0] + dx:.2f} {v3[1] + dy:.2f} {v3[2]:g}")


def _find_text_element(root: ET.Element, text_id: str | None, t_order: int | None) -> ET.Element | None:
    if text_id:
        for t in root.iter("t"):
            if t.get("id") == text_id:
                return t
    if t_order is not None:
        all_t = list(root.iter("t"))
        if 0 <= t_order < len(all_t):
            return all_t[t_order]
    return None


def _rebuild_text_runs_cjk_split(
    t: ET.Element,
    *,
    latin_fid: str,
    greek_fid: str | None,
    cjk_fid: str,
    default_size: float,
) -> bool:
    """保留颜色/字号/字形与 `<objecttag>`，按字符脚本边界重建 `<t>` 内 `<s>` runs。"""
    s_els = t.findall("s")
    other_children = [ch for ch in list(t) if ch.tag != "s"]

    raw_specs: list[tuple[str, int, str, str | None]] = []
    if s_els:
        for s in s_els:
            stxt = s.text or ""
            if not stxt:
                continue
            try:
                face = int(s.get("face") or "0")
            except ValueError:
                face = 0
            sz_str = s.get("size") or _fmt_num_clean(default_size)
            col = s.get("color")
            raw_specs.append((stxt, face, sz_str, col))
    else:
        bare = t.text or ""
        if not bare:
            return False
        raw_specs.append((bare, 0, _fmt_num_clean(default_size), None))

    for ch in list(t):
        t.remove(ch)
    t.text = None

    for stxt, face, sz_str, col in raw_specs:
        for rtxt, rface, rfid in _expand_greek_nu_runs([(stxt, face)], latin_fid, greek_fid, cjk_font_id=cjk_fid):
            attrs = {"font": str(rfid), "size": sz_str, "face": str(rface)}
            if col is not None:
                attrs["color"] = col
            se = ET.SubElement(t, "s", attrs)
            se.text = rtxt

    for ch in other_children:
        t.append(ch)
    return True


def _fix_bad_mech_subscript_text(
    root: ET.Element,
    t: ET.Element,
    *,
    preset: StylePreset,
    default_fid: str,
    default_size: float,
) -> bool:
    """将 `<t>` 中的 SN₁/SN₂（或 SN + 下标 1/2）修正为 S + 下标 N + 基线 1/2。"""
    s_els = t.findall("s")
    other_children = [ch for ch in list(t) if ch.tag != "s"]
    full_txt = "".join(s.text or "" for s in s_els) if s_els else (t.text or "")
    if not full_txt:
        return False

    norm_txt = full_txt.replace("SN\u2081", "SN1").replace("SN\u2082", "SN2")
    # 沿用原主字号、颜色与粗体基线
    first_s = s_els[0] if s_els else None
    sz_str = (first_s.get("size") if first_s is not None else None) or _fmt_num_clean(default_size)
    col = first_s.get("color") if first_s is not None else None
    try:
        base_face = int((first_s.get("face") if first_s is not None else "0") or "0") & ~(FACE_SUBSCRIPT | FACE_SUPERSCRIPT)
    except ValueError:
        base_face = FACE_PLAIN

    res = rich_runs_detailed(norm_txt, base_face=base_face, formulas=True, italics=True, formula_mode="explicit")
    if not res.runs:
        return False

    fmap = _font_map(root)
    cjk_fid: str | None = None
    if _CJK_CHAR_RE.search(norm_txt):
        cjk_fid = next((fid for fid, fn in fmap.items() if _is_cjk_font_name(fn)), None)
        if cjk_fid is None:
            cjk_fid = _ensure_font_entry(root, "Microsoft YaHei", charset="gb2312", preferred_id="5")
    greek_fid = next((fid for fid, fn in fmap.items() if _is_serif_font_name(fn)), None)

    latin_fid = default_fid
    if latin_fid in fmap and _is_cjk_font_name(fmap[latin_fid]):
        latin_fid = _ensure_font_entry(root, preset.caption_font or "Arial", preferred_id="3")

    for ch in list(t):
        t.remove(ch)
    t.text = None

    for rtxt, rface, rfid in _expand_greek_nu_runs(res.runs, latin_fid, greek_fid, cjk_font_id=cjk_fid):
        attrs = {"font": str(rfid), "size": sz_str, "face": str(rface)}
        if col is not None:
            attrs["color"] = col
        se = ET.SubElement(t, "s", attrs)
        se.text = rtxt

    for ch in other_children:
        t.append(ch)
    return True


def _fix_circled_multicharge_text(t: ET.Element, default_fid: str, default_size: float) -> bool:
    """将 `<t>` 内的 2⊕/2⊖/⊕⊕/⊖⊖ 替换为纯上标 2+/2−（face=64）。"""
    s_els = t.findall("s")
    other_children = [ch for ch in list(t) if ch.tag != "s"]
    full_txt = "".join(s.text or "" for s in s_els) if s_els else (t.text or "")
    if not _MULTICHARGE_CIRCLE_RE.search(full_txt):
        return False

    first_s = s_els[0] if s_els else None
    fid = (first_s.get("font") if first_s is not None else None) or default_fid
    sz_str = (first_s.get("size") if first_s is not None else None) or _fmt_num_clean(default_size)
    col = first_s.get("color") if first_s is not None else None

    new_runs: list[tuple[str, int]] = []
    pos = 0
    for m in _MULTICHARGE_CIRCLE_RE.finditer(full_txt):
        s_i, e_i = m.span()
        if s_i > pos:
            new_runs.append((full_txt[pos:s_i], 0))
        if m.group("pp"):
            rep = "2+"
        elif m.group("mm"):
            rep = "2\u2212"
        else:
            num = m.group("n1") or m.group("n2") or "2"
            sym = m.group("s1") or m.group("s2") or "\u2295"
            rep = f"{num}+" if sym == "\u2295" else f"{num}\u2212"
        new_runs.append((rep, FACE_SUPERSCRIPT))
        pos = e_i
    if pos < len(full_txt):
        new_runs.append((full_txt[pos:], 0))

    for ch in list(t):
        t.remove(ch)
    t.text = None
    for rtxt, rface in new_runs:
        if not rtxt:
            continue
        attrs = {"font": fid, "size": sz_str, "face": str(rface)}
        if col is not None:
            attrs["color"] = col
        se = ET.SubElement(t, "s", attrs)
        se.text = rtxt
    for ch in other_children:
        t.append(ch)
    return True


def _count_valence_errors(root: ET.Element) -> int:
    frags = top_fragments(root)
    all_targets = set(root.iter())
    pmap = {child: parent for parent in root.iter() for child in parent}
    val_issues: list[LintIssue] = []
    _check_valence(frags, all_targets, val_issues, parent_map=pmap)
    return sum(1 for i in val_issues if i.severity == "error")


def apply_safe_fixes(
    cdxml: str,
    report: LintReport | None = None,
    *,
    selection_cdxml: str | None = None,
    scope: str = "auto",
    rules: list[str] | tuple[str, ...] | None = None,
    close_tol: float = 3.5,
    style: str | StylePreset | None = None,
    check_balance: bool = False,
    ensure_header: bool = True,
) -> LintReport:
    """对确定性安全项执行原子化 DOM Patch（不修改五价碳或步级守恒等歧义项），并复检返回新 LintReport。"""
    base_report = report or lint_cdxml(
        cdxml,
        selection_cdxml=selection_cdxml,
        scope=scope,
        rules=rules,
        close_tol=close_tol,
        style=style,
        check_balance=check_balance,
    )
    fixables = [i for i in base_report.issues if i.fixable]
    if not fixables:
        return LintReport(
            cdxml=cdxml,
            issues=list(base_report.issues),
            fixed=0,
            fixed_details=[],
            scope_applied=base_report.scope_applied,
            warnings=list(base_report.warnings),
        )

    header, body = extract_xml_header(cdxml)
    root = ET.fromstring(body)
    parent_map = {child: parent for parent in root.iter() for child in parent}
    preset = _infer_style_preset(root, style)
    _, targets = resolve_target_elements(root, selection_cdxml, scope)

    fixed_count = 0
    fixed_details: list[str] = []

    # 1. 拼写大小写修正（经典）
    for iss in fixables:
        if iss.code != "label_typo":
            continue
        nid = iss.fix_data.get("node_id")
        corrected = iss.fix_data.get("corrected")
        if not nid or not corrected:
            continue
        for frag in top_fragments(root):
            target_n = next((n for n in frag.findall("n") if n.get("id") == nid), None)
            if target_n is not None and _apply_label_text_fix(target_n, corrected):
                fixed_count += 1
                fixed_details.append(f"已修正标签 #{nid} → {corrected}")
                break

    # 2. 合并极近端点（经典，合并前沙盒预检回滚，严禁引入新价态 Error）
    close_fixables = [iss for iss in fixables if iss.code == "close_endpoints"]
    if close_fixables:
        before_val_errs = _count_valence_errors(root)
        for iss in close_fixables:
            keep_id = iss.fix_data.get("keep_id")
            drop_id = iss.fix_data.get("drop_id")
            if not keep_id or not drop_id:
                continue
            trial_root = copy.deepcopy(root)
            if not _merge_close_endpoints(trial_root, keep_id, drop_id):
                continue
            after_val_errs = _count_valence_errors(trial_root)
            if after_val_errs > before_val_errs:
                continue
            if _merge_close_endpoints(root, keep_id, drop_id):
                before_val_errs = after_val_errs
                fixed_count += 1
                fixed_details.append(f"已合并极近端点 #{keep_id} 与 #{drop_id}")

    # 3. 删除悬空键（经典）
    dangling_ids = {iss.fix_data.get("bond_id") for iss in fixables if iss.code == "dangling_bond"}
    dangling_ids.discard(None)
    if dangling_ids:
        for frag in top_fragments(root):
            valid_nids = {n.get("id") for n in frag.findall("n") if n.get("id")}
            for b in list(frag.findall("b")):
                bid = b.get("id") or ""
                if bid in dangling_ids and (b.get("B") not in valid_nids or b.get("E") not in valid_nids):
                    frag.remove(b)
                    fixed_count += 1
                    fixed_details.append(f"已删除悬空键 #{bid}")

    # 4. 删除孤立残点，并清理空 fragment（经典）
    dot_ids = {iss.fix_data.get("node_id") for iss in fixables if iss.code == "isolated_dot"}
    dot_ids.discard(None)
    if dot_ids:
        parent_map = {child: parent for parent in root.iter() for child in parent}
        for frag in list(top_fragments(root)):
            removed_here = False
            for n in list(frag.findall("n")):
                if n.get("id") in dot_ids:
                    frag.remove(n)
                    fixed_count += 1
                    fixed_details.append(f"已删除孤立残点 #{n.get('id')}")
                    removed_here = True
            if removed_here:
                has_content = any(ch.tag in ("n", "t", "objecttag") for ch in frag)
                if not has_content:
                    p = parent_map.get(frag)
                    if p is not None:
                        p.remove(frag)

    # 5. PUB-06: 补齐 <CDXML> 缺失根样式属性
    for iss in fixables:
        if iss.code != "root_missing_style_attrs" or base_report.scope_applied != "all":
            continue
        missing = iss.fix_data.get("missing_attrs") or []
        p_attr_map = {
            "BondLength": _fmt_num_clean(preset.bond_length),
            "LineWidth": _fmt_num_clean(preset.line_width),
            "BoldWidth": _fmt_num_clean(preset.bold_width),
            "BondSpacing": _fmt_num_clean(preset.bond_spacing),
            "HashSpacing": _fmt_num_clean(preset.hash_spacing),
            "MarginWidth": _fmt_num_clean(preset.margin_width),
            "ChainAngle": _fmt_num_clean(preset.chain_angle),
        }
        added: list[str] = []
        for attr in missing:
            if root.get(attr) is None and attr in p_attr_map:
                root.set(attr, p_attr_map[attr])
                added.append(attr)
        if added:
            fixed_count += 1
            fixed_details.append(f"[PUB-06] 已按 {preset.name} 补齐根样式属性：{', '.join(added)}")

    # 6. PUB-01: 提升低于出版底线的字号
    for iss in fixables:
        if iss.code != "font_below_floor":
            continue
        t_el = _find_text_element(root, iss.fix_data.get("text_id"), iss.fix_data.get("t_order"))
        if t_el is None:
            continue
        s_pub = float(iss.fix_data.get("s_pub", 1.0))
        pub_floor = float(iss.fix_data.get("pub_font_floor", 5.0))
        def_sz = float(iss.fix_data.get("default_size", preset.caption_size))
        raised_any = False
        for s in t_el.findall("s"):
            if not (s.text or "").strip():
                continue
            try:
                sz = float(s.get("size") or def_sz)
                face = int(s.get("face") or "0")
            except ValueError:
                continue
            fac = 0.75 if (face & FACE_FORMULA) in (FACE_SUBSCRIPT, FACE_SUPERSCRIPT) else 1.0
            min_eff = pub_floor * fac
            if sz * s_pub < min_eff - 0.05:
                s.set("size", _fmt_num_clean(_ceil_half(min_eff / s_pub)))
                raised_any = True
        if raised_any:
            fixed_count += 1
            fixed_details.append(f"[PUB-01] 已提升文本 #{t_el.get('id') or '?'} 字号至出版底线")

    # 7. PUB-02 & GR1-02: 线宽底线与线宽字高比修复
    for iss in fixables:
        if iss.code not in ("line_below_floor", "bond_width_font_mismatch"):
            continue
        tgt = iss.fix_data.get("target")
        tgt_lw = iss.fix_data.get("target_lw")
        if tgt_lw is None:
            continue
        lw_str = _fmt_num_clean(float(tgt_lw))
        if tgt == "root" and base_report.scope_applied == "all":
            root.set("LineWidth", lw_str)
            fixed_count += 1
            fixed_details.append(f"[{iss.rule_id}] 已重置根节点 LineWidth={lw_str} pt")
        elif tgt in ("b", "arrow", "graphic"):
            eid = iss.fix_data.get("element_id")
            el_order = iss.fix_data.get("el_order")
            el_match = None
            if eid:
                el_match = next((e for e in root.iter(tgt) if e.get("id") == eid), None)
            if el_match is None and el_order is not None:
                all_els = list(root.iter(tgt))
                if 0 <= el_order < len(all_els):
                    el_match = all_els[el_order]
            if el_match is not None:
                el_match.set("LineWidth", lw_str)
                fixed_count += 1
                fixed_details.append(f"[{iss.rule_id}] 已重置 <{tgt}> #{eid or '?'} LineWidth={lw_str} pt")

    # 8. PUB-04: 统一混排西文字体
    for iss in fixables:
        if iss.code != "mixed_font_families":
            continue
        target_font = iss.fix_data.get("target_font") or preset.caption_font or "Arial"
        tgt_fid = _ensure_font_entry(root, target_font, preferred_id="3")
        fmap_now = _font_map(root)
        pmap_now = {child: parent for parent in root.iter() for child in parent}
        changed = False
        for t in root.iter("t"):
            if t not in targets or _has_ancestor_tag(t, pmap_now, ("objecttag",)):
                continue
            for s in t.findall("s"):
                stxt = (s.text or "").strip()
                if not stxt or _CJK_CHAR_RE.search(stxt):
                    continue
                if _GREEK_OR_HV_ONLY_RE.match(stxt):
                    continue
                cur_fid = s.get("font") or ""
                if cur_fid and _is_cjk_font_name(fmap_now.get(cur_fid, "")):
                    continue
                if cur_fid != tgt_fid:
                    s.set("font", tgt_fid)
                    changed = True
        if changed:
            fixed_count += 1
            fixed_details.append(f"[PUB-04] 已统一西文字体为 {target_font} (font={tgt_fid})")

    # 9. PUB-05: 红绿色盲冲突重映射至 Okabe–Ito
    for iss in fixables:
        if iss.code != "red_green_colorblind_clash":
            continue
        ct = root.find("colortable")
        if ct is None:
            continue
        c_els = ct.findall("color")
        remapped = False
        for r_idx in iss.fix_data.get("red_indices") or []:
            if 0 <= r_idx < len(c_els):
                c_els[r_idx].set("r", "0.8353")
                c_els[r_idx].set("g", "0.3686")
                c_els[r_idx].set("b", "0")
                remapped = True
        for g_idx in iss.fix_data.get("green_indices") or []:
            if 0 <= g_idx < len(c_els):
                c_els[g_idx].set("r", "0")
                c_els[g_idx].set("g", "0.4471")
                c_els[g_idx].set("b", "0.698")
                remapped = True
        if remapped:
            fixed_count += 1
            fixed_details.append("[PUB-05] 已将红/绿冲突色重映射至 Okabe–Ito (#D55E00 / #0072B2)")

    # 10. GR1-04: 双键间距修复
    for iss in fixables:
        if iss.code != "double_bond_spacing_wide":
            continue
        tgt_bs = _fmt_num_clean(float(iss.fix_data.get("target_bs", preset.bond_spacing)))
        if iss.fix_data.get("target") == "root" and base_report.scope_applied == "all":
            root.set("BondSpacing", tgt_bs)
            fixed_count += 1
            fixed_details.append(f"[GR1-04] 已重置根节点 BondSpacing={tgt_bs}%")
        elif iss.fix_data.get("target") == "bond":
            bid = iss.fix_data.get("bond_id")
            b_el = next((b for b in root.iter("b") if b.get("id") == bid), None) if bid else None
            if b_el is not None:
                b_el.set("BondSpacing", tgt_bs)
                fixed_count += 1
                fixed_details.append(f"[GR1-04] 已重置双键 #{bid} BondSpacing={tgt_bs}%")

    # 11. GR1-06: 环内双键偏置翻转至环内侧
    for iss in fixables:
        if iss.code != "ring_double_bond_outside":
            continue
        bid = iss.fix_data.get("bond_id")
        new_dp = iss.fix_data.get("new_double_position")
        if bid and new_dp:
            b_el = next((b for b in root.iter("b") if b.get("id") == bid), None)
            if b_el is not None:
                b_el.set("DoublePosition", str(new_dp))
                fixed_count += 1
                fixed_details.append(f"[GR1-06] 已将环内双键 #{bid} DoublePosition 翻转为 {new_dp}")

    # 12. GR2-01: 共线未标注中间碳自动插入显式 C 标签
    for iss in fixables:
        if iss.code != "collinear_unlabeled_carbon":
            continue
        nid = iss.fix_data.get("node_id")
        lsz = float(iss.fix_data.get("label_size", preset.label_size))
        if not nid:
            continue
        target_n = next((n for n in root.iter("n") if n.get("id") == nid), None)
        if target_n is not None and target_n.find("t") is None:
            np = _node_pos(target_n)
            if np is not None:
                label_fid = str(root.get("LabelFont") or "3")
                t_new = ET.SubElement(
                    target_n,
                    "t",
                    {
                        "p": f"{np[0]:.2f} {np[1] + 0.36 * lsz:.2f}",
                        "Justification": "Center",
                        "LabelJustification": "Center",
                    },
                )
                s_new = ET.SubElement(
                    t_new,
                    "s",
                    {"font": label_fid, "size": _fmt_num_clean(lsz), "face": str(FACE_FORMULA)},
                )
                s_new.text = "C"
                fixed_count += 1
                fixed_details.append(f"[GR2-01] 已为共线碳原子 #{nid} 补标显式标签 C")

    # 13. GR2-04: 折叠末端多行原子标签为单行
    for iss in fixables:
        if iss.code != "multiline_terminal_label":
            continue
        nid = iss.fix_data.get("node_id")
        if not nid:
            continue
        target_n = next((n for n in root.iter("n") if n.get("id") == nid), None)
        t_el = target_n.find("t") if target_n is not None else None
        if t_el is not None:
            runs = t_el.findall("s")
            changed = False
            if runs:
                for s in runs:
                    if s.text and ("\n" in s.text or "\r" in s.text):
                        s.text = re.sub(r"\s*[\r\n]+\s*", "", s.text)
                        changed = True
            elif t_el.text and ("\n" in t_el.text or "\r" in t_el.text):
                t_el.text = re.sub(r"\s*[\r\n]+\s*", "", t_el.text)
                changed = True
            if changed:
                fixed_count += 1
                fixed_details.append(f"[GR2-04] 已将末端原子 #{nid} 多行标签折叠为单行")

    # 14. GR2-06: 声明无衬线中文字体并按字符脚本分片
    for iss in fixables:
        if iss.code != "cjk_missing_font_decl":
            continue
        fmap_now = _font_map(root)
        cjk_fid = next((fid for fid, fn in fmap_now.items() if _is_cjk_font_name(fn)), None)
        if cjk_fid is None:
            cjk_fid = _ensure_font_entry(root, "Microsoft YaHei", charset="gb2312", preferred_id="5")
            fmap_now = _font_map(root)
        latin_fid = str(root.get("CaptionFont") or "3")
        if latin_fid not in fmap_now or _is_cjk_font_name(fmap_now.get(latin_fid, "")):
            latin_fid = _ensure_font_entry(root, preset.caption_font or "Arial", preferred_id="3")
            fmap_now = _font_map(root)
        greek_fid = next((fid for fid, fn in fmap_now.items() if _is_serif_font_name(fn)), None)
        try:
            def_csz = float(root.get("CaptionSize") or preset.caption_size)
        except ValueError:
            def_csz = preset.caption_size

        bad_orders = set(iss.fix_data.get("bad_t_orders") or [])
        bad_ids = set(iss.fix_data.get("bad_t_ids") or [])
        rebuilt = 0
        for t_idx, t in enumerate(list(root.iter("t"))):
            tid = t.get("id") or ""
            if (tid and tid in bad_ids) or (t_idx in bad_orders):
                if _rebuild_text_runs_cjk_split(
                    t, latin_fid=latin_fid, greek_fid=greek_fid, cjk_fid=cjk_fid, default_size=def_csz
                ):
                    rebuilt += 1
        fixed_count += 1
        fixed_details.append(f"[GR2-06] 已声明中文字体 Microsoft YaHei (font={cjk_fid}) 并分片修复 {rebuilt} 处文本")

    # 15. GR2-07: 修复机理倒置下标 SN₁/SN₂ → S + 下标 N + 基线 1/2
    for iss in fixables:
        if iss.code != "bad_mech_subscript":
            continue
        t_el = _find_text_element(root, iss.fix_data.get("text_id"), iss.fix_data.get("t_order"))
        if t_el is None:
            continue
        try:
            def_csz = float(root.get("CaptionSize") or preset.caption_size)
        except ValueError:
            def_csz = preset.caption_size
        def_fid = str(iss.fix_data.get("default_font_id") or root.get("CaptionFont") or "3")
        if _fix_bad_mech_subscript_text(root, t_el, preset=preset, default_fid=def_fid, default_size=def_csz):
            fixed_count += 1
            fixed_details.append(f"[GR2-07] 已将文本 #{t_el.get('id') or '?'} 倒置下标修正为标准 S_N1/S_N2")

    # 16. GR5-01: 移除多电荷加圈符号或改写为纯上标 2+/2−
    parent_map = {child: parent for parent in root.iter() for child in parent}
    removed_gids: set[str] = set()
    for iss in fixables:
        if iss.code != "circled_multicharge":
            continue
        kind = iss.fix_data.get("kind")
        if kind == "graphic":
            gid = iss.fix_data.get("graphic_id")
            if gid and gid not in removed_gids:
                g_el = next((g for g in root.iter("graphic") if g.get("id") == gid), None)
                if g_el is not None and parent_map.get(g_el) is not None:
                    parent_map[g_el].remove(g_el)
                    removed_gids.add(gid)
                    fixed_count += 1
                    fixed_details.append(f"[GR5-01] 已移除多电荷加圈图形 #{gid}")
        elif kind == "multi_graphics":
            removed_any = False
            for gid in iss.fix_data.get("graphic_ids") or []:
                if gid in removed_gids:
                    continue
                g_el = next((g for g in root.iter("graphic") if g.get("id") == gid), None)
                if g_el is not None and parent_map.get(g_el) is not None:
                    parent_map[g_el].remove(g_el)
                    removed_gids.add(gid)
                    removed_any = True
            if removed_any:
                fixed_count += 1
                fixed_details.append("[GR5-01] 已移除重复加圈多电荷图形")
        elif kind == "text":
            t_el = _find_text_element(root, iss.fix_data.get("text_id"), iss.fix_data.get("t_order"))
            if t_el is not None:
                def_fid = str(root.get("CaptionFont") or "3")
                try:
                    def_csz = float(root.get("CaptionSize") or preset.caption_size)
                except ValueError:
                    def_csz = preset.caption_size
                if _fix_circled_multicharge_text(t_el, def_fid, def_csz):
                    fixed_count += 1
                    fixed_details.append(f"[GR5-01] 已将文本 #{t_el.get('id') or '?'} 加圈多电荷改写为裸上标")

    # 17. GR11-01: 平移结构下方主标注至 0.75·BL
    for iss in fixables:
        if iss.code != "struct_annotation_distance":
            continue
        tid = iss.fix_data.get("text_id")
        dy_fix = float(iss.fix_data.get("dy", 0.0))
        gid = iss.fix_data.get("group_id") or ""
        if not tid or abs(dy_fix) < 1e-4:
            continue
        t_el = next((t for t in root.iter("t") if t.get("id") == tid), None)
        if t_el is not None:
            t_p = parse_floats(t_el.get("p"), 2)
            base_y = t_p[1] if t_p else None
            _shift_element_xy(t_el, 0.0, dy_fix)
            # 若同组下方还有副标签（如收率/分子式），保持相对行距同步平移
            if gid and base_y is not None:
                grp = next((g for g in root.iter("group") if g.get("id") == gid), None)
                if grp is not None:
                    for sib_t in grp.findall("t"):
                        if sib_t is t_el:
                            continue
                        sp = parse_floats(sib_t.get("p"), 2)
                        if sp is not None and sp[1] > base_y + 1.0:
                            _shift_element_xy(sib_t, 0.0, dy_fix)
            fixed_count += 1
            fixed_details.append(f"[GR11-01] 已平移结构标注 #{tid}（Δy={dy_fix:+.1f} pt）至标准距离 0.75·BL")

    # 18. MECH-02: TS/共振方括号外扩与左右箭距居中修复
    for iss in fixables:
        if iss.code != "ts_bracket_clipping_or_asym":
            continue
        bid = iss.fix_data.get("bracket_id")
        gid = iss.fix_data.get("group_id") or ""
        g_el = next((g for g in root.iter("graphic") if g.get("id") == bid), None) if bid else None
        if g_el is None:
            continue
        grp = next((gr for gr in root.iter("group") if gr.get("id") == gid), None) if gid else None
        did_b = False
        if iss.fix_data.get("clipped") and iss.fix_data.get("inner_box"):
            cur_bb = parse_floats(g_el.get("BoundingBox"), 4)
            ib = iss.fix_data["inner_box"]
            pad_x = float(iss.fix_data.get("pad_x", 0.56 * preset.bond_length))
            pad_y = float(iss.fix_data.get("pad_y", 0.38 * preset.bond_length))
            if cur_bb:
                bx0 = min(min(cur_bb[0], cur_bb[2]), ib[0] - pad_x)
                by0 = min(min(cur_bb[1], cur_bb[3]), ib[1] - pad_y)
                bx1 = max(max(cur_bb[0], cur_bb[2]), ib[2] + pad_x)
                by1 = max(max(cur_bb[1], cur_bb[3]), ib[3] + pad_y)
                g_el.set("BoundingBox", f"{bx0:.2f} {by0:.2f} {bx1:.2f} {by1:.2f}")
                did_b = True
                if grp is not None:
                    bl_v = float(iss.fix_data.get("bl", preset.bond_length))
                    fs_v = float(iss.fix_data.get("fs", preset.caption_size))
                    is_ts = bool(iss.fix_data.get("is_ts", False))
                    mark_dx = preset.ratio("bracket_mark_dx_bl", 0.20) * bl_v
                    bchg_dx = max(mark_dx + max(4.6, 0.46 * fs_v), preset.ratio("bracket_charge_dx_after_ts_bl", 0.48) * bl_v) if is_ts else (mark_dx + 0.03 * bl_v)
                    for sib_t in grp.findall("t"):
                        if _has_mech_tag(sib_t, ("ts_mark",)):
                            old_p = parse_floats(sib_t.get("p"), 2)
                            nx, ny = bx1 + mark_dx, by0 + 0.65 * fs_v
                            if old_p:
                                _shift_element_xy(sib_t, nx - old_p[0], ny - old_p[1])
                            else:
                                sib_t.set("p", f"{nx:.2f} {ny:.2f}")
                        elif _has_mech_tag(sib_t, ("bracket_charge",)):
                            old_p = parse_floats(sib_t.get("p"), 2)
                            nx, ny = bx1 + bchg_dx, by0 + 0.65 * fs_v
                            if old_p:
                                _shift_element_xy(sib_t, nx - old_p[0], ny - old_p[1])
                            else:
                                sib_t.set("p", f"{nx:.2f} {ny:.2f}")
        if iss.fix_data.get("asym"):
            adx = float(iss.fix_data.get("asym_dx", 0.0))
            if abs(adx) > 0.1:
                # 仅平移属于本方括号的局部元素（避免拖动外层多步 <group> 的反应箭头或其他阶段）
                cur_bb = parse_floats(g_el.get("BoundingBox"), 4)
                if grp is not None and not grp.findall("arrow"):
                    _shift_element_xy(grp, adx, 0.0)
                    did_b = True
                elif cur_bb is not None:
                    b_zone = BBox.from_coords(*cur_bb).expand(float(iss.fix_data.get("bl", preset.bond_length)))
                    _shift_element_xy(g_el, adx, 0.0)
                    if grp is not None:
                        for ch in list(grp):
                            if ch is g_el or (ch.tag == "arrow" and _is_straight_reaction_arrow(ch)):
                                continue
                            cb = element_bbox(ch)
                            if cb is not None and b_zone.contains_point((cb.cx, cb.cy)):
                                _shift_element_xy(ch, adx, 0.0)
                    did_b = True
        if did_b:
            fixed_count += 1
            fixed_details.append(f"[MECH-02] 已修复方括号 #{bid or '?'} 内边距/左右箭距对称性")

    if fixed_count == 0:
        out_xml = cdxml
    else:
        out_xml = serialize_cdxml(root, header=header, ensure_header=ensure_header)
    recheck = lint_cdxml(
        out_xml,
        selection_cdxml=selection_cdxml,
        scope=scope,
        rules=rules,
        close_tol=close_tol,
        style=style,
        check_balance=check_balance,
    )
    return LintReport(
        cdxml=out_xml,
        issues=recheck.issues,
        fixed=fixed_count,
        fixed_details=fixed_details,
        scope_applied=recheck.scope_applied,
        warnings=recheck.warnings,
    )


def format_lint_report(report: LintReport, *, fixed_requested: bool = False) -> str:
    """将 LintReport 格式化为按 Error/Warning 分组、附带 [RULE_ID] 与坐标定位的中文报告。"""
    scope_txt = "选中对象" if report.scope_applied == "selection" else "全画布"
    lines: list[str] = []
    if report.fixed > 0:
        lines.append(f"已自动修复 {report.fixed} 项安全问题（{scope_txt}）：")
        for d in report.fixed_details:
            lines.append(f"  ✓ {d}")
    elif fixed_requested:
        lines.append(f"未执行自动修改（{scope_txt}无可安全自动修复项）。")

    errors = [i for i in report.issues if i.severity == "error"]
    warnings = [i for i in report.issues if i.severity == "warning"]

    if not errors and not warnings:
        if report.fixed > 0:
            lines.append("复检通过，未发现剩余结构或排版异常。")
        else:
            lines.append(f"化学合理性自检通过（{scope_txt}），未发现异常。")
        return "\n".join(lines)

    def _fmt_item(idx: int, iss: LintIssue) -> str:
        rid_txt = f"[{iss.rule_id}] " if iss.rule_id else ""
        pos_txt = f" @ ({iss.pos[0]:.1f}, {iss.pos[1]:.1f})" if iss.pos else ""
        fix_txt = " [可自动修复]" if iss.fixable else " [需人工确认]"
        return f"  {idx}. {rid_txt}{iss.message}{pos_txt}{fix_txt}"

    if errors:
        lines.append(f"Error（{len(errors)} 项）：")
        for idx, iss in enumerate(errors, 1):
            lines.append(_fmt_item(idx, iss))
    if warnings:
        lines.append(f"Warning（{len(warnings)} 项）：")
        for idx, iss in enumerate(warnings, 1):
            lines.append(_fmt_item(idx, iss))

    return "\n".join(lines)
