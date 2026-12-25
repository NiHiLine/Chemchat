"""催化循环数据模型、正则常量与绘制单元提取（chemchat.cycle.model）。"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from ..model import Rect
from ..prepare import Unit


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
_CJK_CHAR_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_ET_BRIDGE_TEXT_RE = re.compile(r"(?:\b(?:SET|EnT|HAT)\b|e[-\u2212]|单电子|电子转移|电子|redox)", re.IGNORECASE)
_REDOX_EDGE_HINT_RE = re.compile(
    r"(?:\b(?:SET|redox)\b|单电子|电子转移|电子|猝灭|quench|再生|还原(?!消除)|氧化(?!加成)|reduction(?!\s+elimination)|oxidation(?!\s+addition))",
    re.IGNORECASE,
)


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
    color_cycles: bool = False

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


def _is_visible_unit(u: Unit | None) -> bool:
    """过滤无原子且无名称的空白 Unit，杜绝空单元留下孤立 '+' 号。"""
    if u is None:
        return False
    return bool(u.mol.atoms) or bool((u.mol.name or "").strip())


def _visible_units(units: list[Unit]) -> list[Unit]:
    return [u for u in units if _is_visible_unit(u)]


def cycle_drawn_units(scheme: CatalyticCycleScheme) -> list[Unit]:
    """按 XML 发射顺序返回催化循环中所有非占位符 Unit（供 default_checker 1:1 核对）。"""
    units: list[Unit] = []
    for loop in _iter_scheme_loops(scheme):
        for node in loop.nodes:
            if not node.unit.is_placeholder and _is_visible_unit(node.unit):
                units.append(node.unit)
        for edge in loop.edges:
            for br in list(edge.entering) + list(edge.leaving):
                for u in _visible_units(br.units):
                    if not u.is_placeholder:
                        units.append(u)
        for oc in loop.off_cycle:
            for u in _visible_units(oc.units):
                if not u.is_placeholder:
                    units.append(u)
    if scheme.is_dual:
        for bridge in scheme.bridges:
            for u in _visible_units(bridge.units):
                if not u.is_placeholder:
                    units.append(u)
    return units
