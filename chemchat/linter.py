"""化学合理性自检与确定性一键修复引擎（纯 Python 标准库，零 RDKit/COM 依赖）。

四大规则集：
  1. valence  — 价键异常（五价碳、中性四价氮、二价氢等）+ 过渡金属/高价主族/季铵盐/单原子离子防误报白名单
  2. topology — 拓扑残留（孤立残点、悬空键、< close_tol 未连接端点、未闭合环）
  3. label    — 标签拼写与键连方向（COOh/cH3 自动修正，Co/CO 等歧义与 OMe/MeO 方向仅报告）
  4. overlap  — 视觉重叠（非共端点键交叉、非原子标签文本压键）

DOM 局部修改严格遵循三红线：
  ① 完整保留 <?xml ...?> 与 <!DOCTYPE CDXML ...> 头；
  ② 不新增任何节点 ID；
  ③ 保留未知属性与 <objecttag>，选区模式严禁触碰 <CDXML> 根节点及非目标对象。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import re
import statistics
import xml.etree.ElementTree as ET

from .geom.metrics import measure_runs, measure_text_block, text_bbox_from_baseline
from .geom.primitives import segment_intersects_rect as _geom_segment_intersects_rect
from .model import Rect
from .selfcheck import _SYMBOLS, _detect_site_label, _node_text, top_fragments
from .style_apply import (
    element_bbox,
    extract_xml_header,
    has_drawable_content,
    parse_floats,
    resolve_target_elements,
    serialize_cdxml,
)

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
    "PPh3", "BF4", "PF6", "ClO4", "H2O", "OH2", "O2", "N2",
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

    def to_dict(self) -> dict:
        return {
            "rule": self.rule,
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "element_ids": list(self.element_ids),
            "pos": list(self.pos) if self.pos is not None else None,
            "fixable": self.fixable,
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


# ------------------------------------------------------------ 规则 1：价键检查
def _check_valence(
    frags: list[ET.Element],
    targets: set[ET.Element],
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element] | None = None,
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


def _check_topology(
    frags: list[ET.Element],
    targets: set[ET.Element],
    close_tol: float,
    issues: list[LintIssue],
    parent_map: dict[ET.Element, ET.Element] | None = None,
) -> None:
    unlabeled_c_endpoints: list[tuple[str, str, ET.Element, tuple[float, float], int]] = []
    bonded_pairs: set[frozenset[str]] = set()
    close_pair_ids: set[frozenset[str]] = set()
    exempt_topo_nodes: set[str] = set()

    for frag in frags:
        if frag not in targets or _in_mech_ts_scope(frag, parent_map) or _in_coord_scope(frag, parent_map):
            continue
        frag_id = frag.get("id") or ""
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
                unlabeled_c_endpoints.append((frag_id, nid, n, pos, deg))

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

    # 极近未连接端点检测（支持同 fragment 与跨 fragment 的未标注中性碳端点，贪心最近配对）
    candidates: list[tuple[float, str, str, tuple[float, float], tuple[float, float]]] = []
    for i in range(len(unlabeled_c_endpoints)):
        _, id_a, _, pa, deg_a = unlabeled_c_endpoints[i]
        for j in range(i + 1, len(unlabeled_c_endpoints)):
            _, id_b, _, pb, deg_b = unlabeled_c_endpoints[j]
            if frozenset((id_a, id_b)) in bonded_pairs:
                continue
            if deg_a + deg_b > 4:
                continue
            dist = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if dist < close_tol:
                candidates.append((dist, id_a, id_b, pa, pb))

    candidates.sort(key=lambda item: item[0])
    used_ids: set[str] = set()
    for dist, id_a, id_b, pa, pb in candidates:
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
                        if nb_pos[0] > pos[0] and core in _RIGHT_FACING_TO_LEFT:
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
) -> Rect | None:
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

    # 3. 独立文本两两视觉重叠（含 ChemChat_Mech 标注，不盲目跳过）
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


# ------------------------------------------------------------ 公开检查入口
def lint_cdxml(
    cdxml: str,
    *,
    selection_cdxml: str | None = None,
    scope: str = "auto",
    rules: list[str] | tuple[str, ...] | None = None,
    close_tol: float = 3.5,
) -> LintReport:
    """只读检查 CDXML 化学结构合理性，返回 LintReport（不修改传入 CDXML）。"""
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

    active_rules = set(rules or ("valence", "topology", "label", "overlap"))
    frags = top_fragments(root)
    parent_map = {child: parent for parent in root.iter() for child in parent}
    issues: list[LintIssue] = []

    if "valence" in active_rules:
        _check_valence(frags, targets, issues, parent_map=parent_map)
    if "topology" in active_rules:
        _check_topology(frags, targets, close_tol, issues, parent_map=parent_map)
    if "label" in active_rules:
        _check_labels(frags, targets, issues, parent_map=parent_map)
    if "overlap" in active_rules:
        _check_overlaps(root, frags, targets, issues, parent_map=parent_map)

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


def apply_safe_fixes(
    cdxml: str,
    report: LintReport | None = None,
    *,
    selection_cdxml: str | None = None,
    scope: str = "auto",
    rules: list[str] | tuple[str, ...] | None = None,
    close_tol: float = 3.5,
    ensure_header: bool = True,
) -> LintReport:
    """对确定性安全项执行原子化 DOM Patch（不修改五价碳等歧义项），并复检返回新 LintReport。"""
    base_report = report or lint_cdxml(
        cdxml,
        selection_cdxml=selection_cdxml,
        scope=scope,
        rules=rules,
        close_tol=close_tol,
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

    fixed_count = 0
    fixed_details: list[str] = []

    # 1. 拼写大小写修正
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

    # 2. 合并极近端点
    for iss in fixables:
        if iss.code != "close_endpoints":
            continue
        keep_id = iss.fix_data.get("keep_id")
        drop_id = iss.fix_data.get("drop_id")
        if keep_id and drop_id and _merge_close_endpoints(root, keep_id, drop_id):
            fixed_count += 1
            fixed_details.append(f"已合并极近端点 #{keep_id} 与 #{drop_id}")

    # 3. 删除悬空键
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

    # 4. 删除孤立残点，并清理空 fragment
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

    out_xml = serialize_cdxml(root, header=header, ensure_header=ensure_header)
    recheck = lint_cdxml(
        out_xml,
        selection_cdxml=selection_cdxml,
        scope=scope,
        rules=rules,
        close_tol=close_tol,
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
    """将 LintReport 格式化为按 Error/Warning 分组、附带坐标定位的中文报告。"""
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
        pos_txt = f" @ ({iss.pos[0]:.1f}, {iss.pos[1]:.1f})" if iss.pos else ""
        fix_txt = " [可自动修复]" if iss.fixable else " [需人工确认]"
        return f"  {idx}. {iss.message}{pos_txt}{fix_txt}"

    if errors:
        lines.append(f"Error（{len(errors)} 项）：")
        for idx, iss in enumerate(errors, 1):
            lines.append(_fmt_item(idx, iss))
    if warnings:
        lines.append(f"Warning（{len(warnings)} 项）：")
        for idx, iss in enumerate(warnings, 1):
            lines.append(_fmt_item(idx, iss))

    return "\n".join(lines)
