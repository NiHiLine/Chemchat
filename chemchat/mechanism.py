"""机理出版级原语与基元步排版引擎（ISSUE-013）。

提供：
  - 过渡态自适应方括号 `[ ... ]‡`（CDXML `<graphic GraphicType="Bracket" BracketType="SquarePair">`）
  - 共振结构 `[ A ↔ B ]`（多贡献式 + 共振双箭头 + 自适应方括号）
  - 虚线部分成键 / 断键（`<graphic GraphicType="Line" LineType="Dashed">` + `ChemChat_Mech` 标签）
  - 形式电荷圆圈 `⊕`/`⊖`、偶极 `δ+`/`δ-`、自由基点 `•`、过渡态角标 `‡`（统一复用 `chemchat.richtext` 原语）
  - 线性自动折行与分支多步基元机理拓扑排版（单顶层 `<group>` 原子化 `full_cdxml` 输出）
  - 全原语统一挂载 `<objecttag Name="ChemChat_Mech" Value="..."/>`，供 `linter.py` 与 `style_apply.py` 精准豁免
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import itertools
import math
from xml.sax.saxutils import escape

from .cdxml import FONT_ID, _fmt, _rich_text_el, _text_el, _wrap_width
from .chem2d import match_mechanism_endpoint
from .ir import (
    normalize_arrow_type,
    normalize_curved_arrow_head,
    normalize_curved_arrow_side,
    normalize_mech_layout,
    normalize_mech_stage_kind,
)
from .labels import compute_labels, needs_label
from .model import Atom2D, Bond2D, Mol2D, Rect
from .prepare import Unit
from .reactions import (
    _ArrowSpec,
    _build_arrow_xml,
    _condition_text_el,
    _format_chem_label,
    _prepare_arrow_conditions,
    _wrap_cdxml,
)
from .richtext import FACE_PLAIN, mech_symbol_runs, runs_to_cdxml
from .selfcheck import _SYMBOLS
from .styles import StylePreset, get_style
from .tidy import text_width

MECH_TAG_NAME = "ChemChat_Mech"
MARGIN = 36.0


@dataclass
class MechAnnotationSpec:
    """已绑定的单个原语标注规格。"""

    symbol: str
    atom_map: int = 0
    species_index: int = 0
    position: str = "auto"


@dataclass
class MechCurvedArrowEndpoint:
    """电子推动弯箭头的起止端点规格（确定性定位到已落位原子/键中点）。"""

    kind: str = "atom"
    atom_map: int = 0
    bond_maps: tuple[int, int] | None = None
    smarts: str = ""
    smarts_index: int = 0
    smarts_index2: int | None = None
    site: str = ""
    species_index: int | None = None
    occurrence: int = 0


@dataclass
class MechCurvedArrowSpec:
    """机理阶段内的电子推动弯箭头规格（双电子全箭头 / 单电子鱼钩半箭头）。"""

    from_ep: MechCurvedArrowEndpoint
    to_ep: MechCurvedArrowEndpoint
    electrons: int = 2
    arrow_head: str = "full"
    side: str = "auto"
    curvature: float | None = None
    label: str = ""


@dataclass
class MechStageSpec:
    """机理排版中的单个阶段（已解析为 Unit 列表）。"""

    id: str
    kind: str = "species"
    units: list[Unit] = field(default_factory=list)
    label: str = ""
    sublabel: str = ""
    annotations: list[MechAnnotationSpec] = field(default_factory=list)
    curved_arrows: list[MechCurvedArrowSpec] = field(default_factory=list)
    bracket_charge: str = ""
    show_formal_charges: bool = True
    show_radicals: bool = True


@dataclass
class MechArrowSpec:
    """机理排版中的阶段间箭头规格。"""

    from_stage: str
    to_stage: str
    arrow_type: str = "single"
    reagents_above: list[str] = field(default_factory=list)
    conditions_below: list[str] = field(default_factory=list)
    yield_text: str = ""
    branch: str = ""


@dataclass
class MechanismScheme:
    """反应机理完整排版输入。"""

    stages: list[MechStageSpec]
    arrows: list[MechArrowSpec] = field(default_factory=list)
    layout: str = "linear"
    title: str = ""
    arrow_len: float = 50.0
    gap: float = 12.0
    plus_gap: float = 12.0


@dataclass
class MechanismLayoutResult:
    """机理排版输出与几何元数据（供绘图、SessionMemory 与测试断言使用）。"""

    cdxml: str
    rect: Rect
    stage_boxes: dict[str, Rect]
    atom_coords: dict[str, dict[int, tuple[float, float]]]
    drawn_units: list[Unit]
    layout_mode: str
    warnings: list[str] = field(default_factory=list)


def _mech_tag(tid: int, value: str) -> str:
    return (
        f'<objecttag id="{tid}" TagType="String" Visible="no" Persistent="yes" '
        f'Name="{MECH_TAG_NAME}" Value="{escape(value)}"/>'
    )


def _mech_symbol_el(
    tid: int,
    x: float,
    y: float,
    symbol_kind: str,
    fs: float,
    ids,
    *,
    tag_value: str,
    just: str = "Center",
    base_face: int = FACE_PLAIN,
) -> str:
    """严格复用 richtext.mech_symbol_runs 生成机理符号 <t>，并附带 ChemChat_Mech 标签。"""
    runs = mech_symbol_runs(symbol_kind, base_face=base_face)
    inner = runs_to_cdxml(runs, FONT_ID, fs)
    plain = "".join(t for t, _ in runs)
    tag = _mech_tag(next(ids), tag_value)
    return (
        f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" Justification="{just}" '
        f'WordWrapWidth="{_wrap_width(plain, fs)}" InterpretChemically="no">'
        f"{inner}{tag}</t>"
    )


def _symbol_graphic_el(
    gid: int,
    cx: float,
    cy: float,
    symbol_type: str,
    radius: float,
    attr: str,
    target_atom_id: int,
    ids,
    *,
    tag_value: str,
) -> str:
    """生成 ChemDraw 原生 <graphic GraphicType="Symbol"> + <represent>（用于电荷圆圈与自由基电子点）。"""
    tag = _mech_tag(next(ids), tag_value)
    return (
        f'<graphic id="{gid}" BoundingBox="{_fmt(cx)} {_fmt(cy)} {_fmt(cx - radius)} {_fmt(cy)}" '
        f'IgnoreWarnings="yes" GraphicType="Symbol" SymbolType="{symbol_type}">'
        f'<represent attribute="{attr}" object="{target_atom_id}"/>'
        f"{tag}</graphic>"
    )


def _label_char_width(ch: str, fs: float) -> float:
    """估算原子标签单个字符的排版宽度（pt），区分窄字母与下标数字。"""
    if ch.isdigit():
        return fs * 0.44
    if ch in "ilI":
        return fs * 0.24
    if ch in "jtf":
        return fs * 0.28
    if ch == "r":
        return fs * 0.34
    if ch in "WMmw":
        return fs * 0.85
    if ch.islower():
        return fs * 0.54
    if ch in "OHN":
        return fs * 0.76
    if ch == "C":
        return fs * 0.73
    return fs * 0.68


def _label_text_width(text: str, fs: float) -> float:
    return sum(_label_char_width(ch, fs) for ch in text)


def _dist_to_rect(x: float, y: float, r: Rect) -> float:
    dx = max(r.left - x, 0.0, x - r.right)
    dy = max(r.top - y, 0.0, y - r.bottom)
    return math.hypot(dx, dy)


def _atom_label_box(
    ax: float,
    ay: float,
    a: Atom2D,
    has_nbr: bool,
    label_info: tuple[str, str, float] | None,
    fs: float,
    *,
    native_labels: bool = True,
    force_label: bool = False,
    has_cov_nbr: bool | None = None,
) -> Rect | None:
    if has_cov_nbr is None:
        has_cov_nbr = has_nbr
    if not force_label:
        if not needs_label(a, has_nbr):
            return None
        if a.z == 6 and has_nbr and a.charge != 0:
            # 已成键带电荷裸碳（如 t-Bu+、Et+）不渲染文字标签，返回 None 避免将 ⊕/⊖ 外推过远触发 ChemDraw 断联警告
            return None
    sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
    h = fs * 0.95
    half = fs * 0.36
    pad_r = fs * 0.06
    if native_labels and not has_nbr and not force_label:
        # ChemDraw 原生标签对孤立多字符原子（如 OH-、NH2-、Br-、CH3•）按左对齐横向展开
        txt = f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym)
        w = max(fs * 0.65, _label_text_width(txt, fs))
        sub_drop = fs * 0.16 if any(ch.isdigit() for ch in txt) else 0.0
        return Rect(ax - half, ay - h * 0.55, ax - half + w + pad_r, ay + h * 0.45 + sub_drop)

    if label_info is not None:
        text, just, _ = label_info
    else:
        text = f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym)
        just = "Left"

    # ChemDraw 23.1.1 实测渲染律 A：无共价 <b> 键的原子强制按 Left 对齐渲染
    if not has_cov_nbr:
        just = "Left"

    w = max(fs * 0.65, _label_text_width(text, fs))
    sub_drop = fs * 0.16 if any(ch.isdigit() for ch in text) else 0.0
    if just == "Right":
        return Rect(ax + half - w - pad_r, ay - h * 0.55, ax + half, ay + h * 0.45 + sub_drop)
    if just == "Center":
        return Rect(ax - w / 2.0, ay - h * 0.55, ax + w / 2.0, ay + h * 0.45 + sub_drop)
    return Rect(ax - half, ay - h * 0.55, ax - half + w + pad_r, ay + h * 0.45 + sub_drop)


def _explicit_carbon_labels(mol: Mol2D, fs: float) -> dict[int, tuple[str, str, float]]:
    """对单碳分子（CH3Br/CH3OH 等）或无共价键相连的碳原子（如 SN2 中心 CH3）强制输出显式标签。"""
    n = len(mol.atoms)
    carbon_count = sum(1 for a in mol.atoms if a.z == 6)
    cov_deg = [0] * n
    all_nbrs: list[list[int]] = [[] for _ in range(n)]
    for b in mol.bonds:
        all_nbrs[b.a].append(b.b)
        all_nbrs[b.b].append(b.a)
        if not b.partial:
            cov_deg[b.a] += 1
            cov_deg[b.b] += 1

    out: dict[int, tuple[str, str, float]] = {}
    half = fs * 0.36
    for i, a in enumerate(mol.atoms):
        if a.z != 6 or a.h <= 0:
            continue
        if carbon_count != 1 and cov_deg[i] != 0:
            continue
        sym = a.symbol or "C"
        hs = "H" if a.h == 1 else f"H{a.h}"
        nbrs = all_nbrs[i]
        if not nbrs:
            text = f"{sym}{hs}"
            just = "Left"
        else:
            dxs = [mol.atoms[j].x - a.x for j in nbrs]
            mean_dx = sum(dxs) / len(dxs)
            if all(dx > 0.5 for dx in dxs) or (min(dxs) >= -0.5 and mean_dx > 0.5):
                text = f"{hs}{sym}"
                just = "Right"
            elif all(dx < -0.5 for dx in dxs) or (max(dxs) <= 0.5 and mean_dx < -0.5):
                text = f"{sym}{hs}"
                just = "Left"
            else:
                text = f"{sym}{hs}"
                just = "Center"
        w = _label_text_width(text, fs)
        if just == "Right":
            pdx = half - w
        elif just == "Center":
            pdx = -w / 2.0
        else:
            pdx = -half
        out[i] = (text, just, pdx)
    return out


def _box_exit_dist(
    px: float,
    py: float,
    ux: float,
    uy: float,
    box: Rect,
    pad: float,
) -> float:
    """计算从点 (px, py) 沿单位方向 (ux, uy) 穿出外扩 pad 后的矩形 box 所需的距离。"""
    left, top, right, bottom = box.left - pad, box.top - pad, box.right + pad, box.bottom + pad
    if px < left or px > right or py < top or py > bottom:
        return 0.0
    ts: list[float] = []
    if ux > 1e-6:
        ts.append((right - px) / ux)
    elif ux < -1e-6:
        ts.append((left - px) / ux)
    if uy > 1e-6:
        ts.append((bottom - py) / uy)
    elif uy < -1e-6:
        ts.append((top - py) / uy)
    pos_ts = [t for t in ts if t >= 0.0]
    return min(pos_ts) if pos_ts else 0.0


def _clip_partial_segment(
    p1: tuple[float, float],
    p2: tuple[float, float],
    box1: Rect | None,
    box2: Rect | None,
    *,
    pad: float = 3.0,
    bare_inset: float = 1.2,
    min_pad: float = 2.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """按两端原子标签外框裁切虚线部分键的起止端点，严禁将端点倒缩进标签外框内部。"""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return p1, p2
    ux, uy = dx / dist, dy / dist
    t1 = _box_exit_dist(p1[0], p1[1], ux, uy, box1, pad) if box1 is not None else bare_inset
    t2 = _box_exit_dist(p2[0], p2[1], -ux, -uy, box2, pad) if box2 is not None else bare_inset
    eff_min_pad = min(pad, min_pad)
    t1_floor = _box_exit_dist(p1[0], p1[1], ux, uy, box1, eff_min_pad) if box1 is not None else bare_inset
    t2_floor = _box_exit_dist(p2[0], p2[1], -ux, -uy, box2, eff_min_pad) if box2 is not None else bare_inset
    min_seg = min(dist, max(3.0, dist * 0.28))
    if t1 + t2 > dist - min_seg:
        # 优先缩减 min_seg，不压缩已满足 pad 的端点净空
        if dist - (t1 + t2) < 2.0:
            target_seg = max(2.0, dist - (t1_floor + t2_floor))
            slack1 = max(0.0, t1 - t1_floor)
            slack2 = max(0.0, t2 - t2_floor)
            need_trim = (t1 + t2) - (dist - target_seg)
            if need_trim > 0.0 and (slack1 + slack2) > 1e-6:
                ratio = min(1.0, need_trim / (slack1 + slack2))
                t1 -= slack1 * ratio
                t2 -= slack2 * ratio
            t1 = max(t1, t1_floor)
            t2 = max(t2, t2_floor)
            if t1 + t2 > dist:
                mid = max(0.0, min(dist, 0.5 * (t1 + (dist - t2))))
                return (p1[0] + ux * mid, p1[1] + uy * mid), (p1[0] + ux * mid, p1[1] + uy * mid)
    return (p1[0] + ux * t1, p1[1] + uy * t1), (p2[0] - ux * t2, p2[1] - uy * t2)


def _expand_partial_bond_spans(
    work_mol: Mol2D,
    dx: float,
    dy: float,
    atom_label_boxes: dict[int, Rect | None],
    *,
    inv_scale: float = 1.0,
) -> None:
    """对跨不同共价连通分量的部分键自适应拉宽跨度，保证真实标签外框净空与对称虚线长度。"""
    n = len(work_mol.atoms)
    partial_bonds = [b for b in work_mol.bonds if b.partial]
    if not partial_bonds or n < 2:
        return

    cov_adj: list[list[int]] = [[] for _ in range(n)]
    for b in work_mol.bonds:
        if not b.partial:
            cov_adj[b.a].append(b.b)
            cov_adj[b.b].append(b.a)

    comp_id = [-1] * n
    comps: list[list[int]] = []
    for i in range(n):
        if comp_id[i] != -1:
            continue
        cid = len(comps)
        members: list[int] = []
        stack = [i]
        comp_id[i] = cid
        while stack:
            cur = stack.pop()
            members.append(cur)
            for nb in cov_adj[cur]:
                if comp_id[nb] == -1:
                    comp_id[nb] = cid
                    stack.append(nb)
        comps.append(members)

    comp_pb_deg = [0] * len(comps)
    for b in partial_bonds:
        ca, cb = comp_id[b.a], comp_id[b.b]
        if ca != cb:
            comp_pb_deg[ca] += 1
            comp_pb_deg[cb] += 1

    pad_cdxml = 3.0 * inv_scale
    min_dash_cdxml = 11.0 * inv_scale
    bare_exit = 1.2 * inv_scale

    def _shift_comp(cid: int, sx: float, sy: float) -> None:
        if abs(sx) < 1e-6 and abs(sy) < 1e-6:
            return
        for idx in comps[cid]:
            work_mol.atoms[idx].x += sx
            work_mol.atoms[idx].y += sy
            lb = atom_label_boxes.get(idx)
            if lb is not None:
                atom_label_boxes[idx] = lb.moved(sx, sy)

    for b in partial_bonds:
        ca, cb = comp_id[b.a], comp_id[b.b]
        if ca == cb:
            continue
        pa_x, pa_y = work_mol.atoms[b.a].x + dx, work_mol.atoms[b.a].y + dy
        pb_x, pb_y = work_mol.atoms[b.b].x + dx, work_mol.atoms[b.b].y + dy
        vx, vy = pb_x - pa_x, pb_y - pa_y
        dist = math.hypot(vx, vy)
        if dist < 1e-4:
            continue
        ux, uy = vx / dist, vy / dist
        box_a = atom_label_boxes.get(b.a)
        box_b = atom_label_boxes.get(b.b)
        e_a = _box_exit_dist(pa_x, pa_y, ux, uy, box_a, 0.0) if box_a is not None else bare_exit
        e_b = _box_exit_dist(pb_x, pb_y, -ux, -uy, box_b, 0.0) if box_b is not None else bare_exit
        req_dist = e_a + e_b + 2.0 * pad_cdxml + min_dash_cdxml
        if dist >= req_dist - 1e-4:
            continue
        delta = req_dist - dist
        deg_a, deg_b = comp_pb_deg[ca], comp_pb_deg[cb]
        if deg_a >= 2 and deg_b == 1:
            _shift_comp(cb, ux * delta, uy * delta)
        elif deg_b >= 2 and deg_a == 1:
            _shift_comp(ca, -ux * delta, -uy * delta)
        else:
            _shift_comp(ca, -ux * delta * 0.5, -uy * delta * 0.5)
            _shift_comp(cb, ux * delta * 0.5, uy * delta * 0.5)


def _boxes_overlap(a: Rect, b: Rect, pad: float = 2.2) -> bool:
    return not (
        a.right <= b.left - pad
        or b.right + pad <= a.left
        or a.bottom <= b.top - pad
        or b.bottom + pad <= a.top
    )


def _symbol_box(x: float, y: float, symbol_kind: str, fs: float, just: str = "Center") -> Rect:
    runs = mech_symbol_runs(symbol_kind)
    txt = "".join(t for t, _ in runs)
    w = max(7.0, text_width(txt, fs) + 2.0)
    h = max(8.0, fs * 1.1)
    if symbol_kind in ("delta_plus", "delta_minus"):
        if just == "Left":
            return Rect(x, y - h * 0.82, x + w, y + h * 0.08)
        if just == "Right":
            return Rect(x - w, y - h * 0.82, x, y + h * 0.08)
        return Rect(x - w / 2.0, y - h * 0.82, x + w / 2.0, y + h * 0.08)
    if just == "Left":
        return Rect(x, y - h * 0.75, x + w, y + h * 0.25)
    if just == "Right":
        return Rect(x - w, y - h * 0.75, x, y + h * 0.25)
    return Rect(x - w / 2.0, y - h * 0.65, x + w / 2.0, y + h * 0.35)


def _unit_struct_rect(u: Unit) -> Rect:
    if u.is_placeholder or not u.mol.atoms:
        disp = f"[{_format_chem_label(u.name) or 'Species'}]"
        w = max(36.0, text_width(disp, 10.0) + 10.0)
        return Rect(-w / 2.0, -9.0, w / 2.0, 9.0)
    x0, y0, x1, y1 = u.mol.bbox()
    return Rect(x0, y0, x1, y1)


def _order_stages_and_mode(scheme: MechanismScheme) -> tuple[list[MechStageSpec], str]:
    """确定机理阶段的排版模式（linear/branched）与发射顺序。"""
    if not scheme.stages:
        return [], "linear"
    stage_map = {st.id: st for st in scheme.stages}
    out_edges: dict[str, list[MechArrowSpec]] = {st.id: [] for st in scheme.stages}
    in_deg: dict[str, int] = {st.id: 0 for st in scheme.stages}
    for ar in scheme.arrows:
        if ar.from_stage in stage_map and ar.to_stage in stage_map:
            out_edges[ar.from_stage].append(ar)
            in_deg[ar.to_stage] += 1

    mode = normalize_mech_layout(scheme.layout)
    if any(len(v) >= 2 for v in out_edges.values()) or any(v >= 2 for v in in_deg.values()):
        mode = "branched"

    if mode == "branched":
        # 拓扑列序优先，保证 XML 与 drawn_units 顺序确定且一致
        col = _assign_columns(scheme.stages, scheme.arrows)
        ordered = sorted(
            scheme.stages,
            key=lambda st: (col.get(st.id, 0), scheme.stages.index(st)),
        )
        return ordered, "branched"

    # 线性模式：沿链序（若无完整链则保持原始顺序）
    if not scheme.arrows:
        return list(scheme.stages), "linear"
    roots = [st.id for st in scheme.stages if in_deg[st.id] == 0]
    start_id = roots[0] if roots else scheme.stages[0].id
    ordered_ids: list[str] = []
    seen: set[str] = set()
    cur: str | None = start_id
    while cur is not None and cur not in seen:
        seen.add(cur)
        ordered_ids.append(cur)
        nxts = out_edges.get(cur) or []
        cur = nxts[0].to_stage if nxts else None
    for st in scheme.stages:
        if st.id not in seen:
            ordered_ids.append(st.id)
    return [stage_map[sid] for sid in ordered_ids], "linear"


def mechanism_drawn_units(scheme: MechanismScheme) -> list[Unit]:
    """按 XML 发射顺序返回机理图中所有非占位符 Unit（供 default_checker 1:1 核对）。"""
    ordered, _ = _order_stages_and_mode(scheme)
    out: list[Unit] = []
    for st in ordered:
        for u in st.units:
            if not u.is_placeholder and u.mol.atoms:
                out.append(u)
    return out


def _open_direction(mol: Mol2D, atom_idx: int, pos_hint: str = "auto") -> tuple[float, float]:
    """计算第 atom_idx 个原子避开已成键邻居的外推单位方向向量。"""
    hint_map = {
        "top": (0.0, -1.0),
        "up": (0.0, -1.0),
        "bottom": (0.0, 1.0),
        "down": (0.0, 1.0),
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
        "top_right": (0.707, -0.707),
        "top_left": (-0.707, -0.707),
        "bottom_right": (0.707, 0.707),
        "bottom_left": (-0.707, 0.707),
    }
    if pos_hint in hint_map:
        return hint_map[pos_hint]

    a = mol.atoms[atom_idx]
    nbrs = []
    for b in mol.bonds:
        if b.a == atom_idx:
            nbrs.append(mol.atoms[b.b])
        elif b.b == atom_idx:
            nbrs.append(mol.atoms[b.a])
    if not nbrs:
        return (0.78, -0.62)
    vx = sum(a.x - nb.x for nb in nbrs)
    vy = sum(a.y - nb.y for nb in nbrs)
    norm = math.hypot(vx, vy)
    if norm < 1e-4:
        nbr_dirs = []
        for nb in nbrs:
            dx_nb, dy_nb = nb.x - a.x, nb.y - a.y
            d_nb = math.hypot(dx_nb, dy_nb)
            if d_nb > 1e-4:
                nbr_dirs.append((dx_nb / d_nb, dy_nb / d_nb))
        gaps = _angular_gap_bisectors(nbr_dirs)
        return (gaps[0][1], gaps[0][2]) if gaps else (0.0, -1.0)
    ux, uy = vx / norm, vy / norm
    # 若仅有一个水平向左/右邻居，微向上抬 22° 使电荷/自由基更符合教科书视觉重心
    if len(nbrs) == 1 and abs(uy) < 0.25:
        uy = -0.38
        n2 = math.hypot(ux, uy)
        ux, uy = ux / n2, uy / n2
    return (ux, uy)


def _rotate_vec(ux: float, uy: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return (ux * c - uy * s, ux * s + uy * c)


def _angular_gap_bisectors(nbr_dirs: list[tuple[float, float]]) -> list[tuple[float, float, float]]:
    """扫描原子所有邻居键方向之间的角度空隙，按角跨度从大到小返回 (span, ux, uy)。"""
    if not nbr_dirs:
        return []
    angles = sorted(math.atan2(ny, nx) for nx, ny in nbr_dirs)
    gaps: list[tuple[float, float, float]] = []
    n = len(angles)
    for i in range(n):
        a0 = angles[i]
        a1 = angles[i + 1] if i + 1 < n else (angles[0] + 2.0 * math.pi)
        span = a1 - a0
        if span < 1e-4:
            continue
        mid = a0 + span / 2.0
        gaps.append((span, math.cos(mid), math.sin(mid)))
    gaps.sort(key=lambda g: (-round(g[0], 3), 0 if g[2] <= 0.15 else 1, -g[1]))
    return gaps


def _pick_gap_dirs(
    nbr_dirs: list[tuple[float, float]],
    count: int,
    used_dirs: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
) -> list[tuple[float, float]]:
    """从邻居键角空隙中选取 count 个互不挤压且避开已有方向的单位外推方向。"""
    gaps = _angular_gap_bisectors(nbr_dirs)
    if not gaps:
        return [(0.78, -0.62)] * count
    picked: list[tuple[float, float]] = []
    taken = list(used_dirs)
    for _, gx, gy in gaps:
        if all(gx * tx + gy * ty < 0.72 for tx, ty in taken):
            picked.append((gx, gy))
            taken.append((gx, gy))
            if len(picked) >= count:
                return picked
    widest_span, _, _ = gaps[0]
    widest_mid = math.atan2(gaps[0][2], gaps[0][1])
    sub_k = 1
    while len(picked) < count and sub_k <= 6:
        step = widest_span / (2.0 * (sub_k + 1))
        for sign in (1.0, -1.0):
            ang = widest_mid + sign * sub_k * step
            cand = (math.cos(ang), math.sin(ang))
            if all(cand[0] * tx + cand[1] * ty < 0.85 for tx, ty in taken):
                picked.append(cand)
                taken.append(cand)
                if len(picked) >= count:
                    return picked
        sub_k += 1
    idx = 0
    while len(picked) < count:
        _, gx, gy = gaps[idx % len(gaps)]
        picked.append((gx, gy))
        idx += 1
    return picked


def _overlay_directions(
    mol: Mol2D,
    idx: int,
    ovs: list[tuple[str, str]],
    has_nbr: bool,
    lbl_box: Rect | None,
    fs: float,
) -> list[tuple[float, float]]:
    """为同一原子的叠加原语分配外推方向，防止 δ± 与 ⊕/⊖/• 旋转后压低进入水平标签带、邻键或非成键原子。"""
    ux, uy = _open_direction(mol, idx, ovs[0][1])
    a = mol.atoms[idx]
    nbr_dirs: list[tuple[float, float]] = []
    bonded_set: set[int] = set()
    for b in mol.bonds:
        if b.a == idx or b.b == idx:
            nb_idx = b.b if b.a == idx else b.a
            bonded_set.add(nb_idx)
            nb = mol.atoms[nb_idx]
            dx_nb, dy_nb = nb.x - a.x, nb.y - a.y
            d_nb = math.hypot(dx_nb, dy_nb)
            if d_nb > 1e-4:
                nbr_dirs.append((dx_nb / d_nb, dy_nb / d_nb))

    non_bonded_pts = [
        (other.x, other.y)
        for j, other in enumerate(mol.atoms)
        if j != idx and j not in bonded_set
    ]
    bonded_pts = [(mol.atoms[j].x, mol.atoms[j].y) for j in bonded_set]

    def _dir_clear(vx: float, vy: float) -> bool:
        return all(vx * nx + vy * ny < 0.45 for nx, ny in nbr_dirs)

    def _non_host_penalty(vx: float, vy: float, probe_dist: float = 13.5) -> float:
        px = a.x + vx * probe_dist
        py = a.y + vy * probe_dist
        pen = 0.0
        for ox_a, oy_a in non_bonded_pts:
            d_other = math.hypot(px - ox_a, py - oy_a)
            if d_other <= probe_dist + 1.0:
                pen += 1000.0 + (probe_dist + 1.5 - d_other) ** 2
            elif d_other < probe_dist + 4.5:
                pen += (probe_dist + 4.5 - d_other) ** 2
        for bx_a, by_a in bonded_pts:
            d_b = math.hypot(px - bx_a, py - by_a)
            if d_b < 10.5:
                pen += 500.0 + (10.5 - d_b) ** 2
        return pen

    def _avoid_non_host_clash(vx_init: float, vy_init: float) -> tuple[float, float]:
        if _non_host_penalty(vx_init, vy_init) <= 0.0 and _dir_clear(vx_init, vy_init):
            return (vx_init, vy_init)
        cands: list[tuple[float, float]] = [(vx_init, vy_init)]
        for deg in (-30.0, 30.0, -60.0, 60.0, -90.0, 90.0, -120.0, 120.0, -150.0, 150.0, 180.0):
            cands.append(_rotate_vec(vx_init, vy_init, deg))
        for _, gx, gy in _angular_gap_bisectors(nbr_dirs):
            cands.append((gx, gy))
        return min(
            cands,
            key=lambda c: (
                0 if _dir_clear(c[0], c[1]) else 1,
                round(_non_host_penalty(c[0], c[1]), 1),
                0 if c[1] <= 0.15 else 1,
                -(c[0] * vx_init + c[1] * vy_init),
            ),
        )

    def _lift_from_horiz(vx: float, vy: float, min_abs_y: float = 0.62) -> tuple[float, float]:
        if abs(vy) >= min_abs_y:
            return (vx, vy)
        ny = -min_abs_y if vy <= 0.15 else min_abs_y
        nx = (1.0 if vx >= 0 else -1.0) * math.sqrt(max(0.01, 1.0 - ny * ny))
        return (nx, ny)

    charge_syms = {"plus_circle", "minus_circle", "radical"}
    delta_syms = {"delta_plus", "delta_minus"}
    if len(ovs) == 2 and all(ph == "auto" for _, ph in ovs):
        s0, s1 = ovs[0][0], ovs[1][0]
        if (s0 in charge_syms and s1 in delta_syms) or (s1 in charge_syms and s0 in delta_syms):
            c_idx = 0 if s0 in charge_syms else 1
            d_idx = 1 - c_idx
            dirs: list[tuple[float, float]] = [(0.0, 0.0), (0.0, 0.0)]
            if not has_nbr:
                wide_iso = (
                    ovs[c_idx][0] in ("plus_circle", "minus_circle", "radical")
                    and lbl_box is not None
                    and lbl_box.width > fs * 1.3
                )
                if wide_iso and ovs[c_idx][0] == "radical":
                    dirs[c_idx] = (0.88, -0.475)
                elif wide_iso:
                    dirs[c_idx] = (0.82, -0.57)
                else:
                    dirs[c_idx] = (0.78, -0.62)
                dirs[d_idx] = (0.0, -1.0)
                return dirs
            if len(nbr_dirs) >= 3:
                gap_dirs = _pick_gap_dirs(nbr_dirs, 2)
                dirs[d_idx] = gap_dirs[0]
                dirs[c_idx] = gap_dirs[1]
                return dirs
            pref_c = (0.78, -0.62) if ux >= -0.2 else (-0.78, -0.62)
            c_dir = (
                pref_c
                if (_dir_clear(*pref_c) and _non_host_penalty(*pref_c) <= 0.0)
                else _avoid_non_host_clash(*_lift_from_horiz(ux, uy, 0.62))
            )
            if uy > 0.15:
                cands = [
                    (0.45 if ux >= 0 else -0.45, 0.89),
                    (0.0, 1.0),
                    (0.0, -1.0),
                    (0.55 if ux >= 0 else -0.55, -0.835),
                    (-0.55 if ux >= 0 else 0.55, -0.835),
                ]
            else:
                cands = [
                    (0.0, -1.0),
                    (0.55 if ux >= 0 else -0.55, -0.835),
                    (-0.55 if ux >= 0 else 0.55, -0.835),
                    (0.0, 1.0),
                    (0.45 if ux >= 0 else -0.45, 0.89),
                ]
            d_dir = None
            best_d_score = None
            for cand in cands:
                if _dir_clear(*cand) and (cand[0] * c_dir[0] + cand[1] * c_dir[1]) < 0.55:
                    score = (_non_host_penalty(*cand), cands.index(cand))
                    if best_d_score is None or score < best_d_score:
                        best_d_score = score
                        d_dir = cand
            if d_dir is None:
                g_fb = _pick_gap_dirs(nbr_dirs, 1, used_dirs=[c_dir])
                d_dir = g_fb[0] if g_fb else _rotate_vec(c_dir[0], c_dir[1], -50.0 if ux >= 0 else 50.0)
                d_dir = _avoid_non_host_clash(*d_dir)
            dirs[c_idx] = c_dir
            dirs[d_idx] = d_dir
            return dirs

    auto_dir_map: dict[int, tuple[float, float]] = {}
    if len(nbr_dirs) >= 3:
        explicit_dirs = [_open_direction(mol, idx, ph) for _, ph in ovs if ph != "auto"]
        auto_indices = [k for k, (_, ph) in enumerate(ovs) if ph == "auto"]
        if auto_indices:
            auto_order = sorted(auto_indices, key=lambda k: (0 if ovs[k][0] in delta_syms else 1, k))
            gap_dirs = _pick_gap_dirs(nbr_dirs, len(auto_order), used_dirs=explicit_dirs)
            auto_dir_map = {k: d for k, d in zip(auto_order, gap_dirs)}

    out: list[tuple[float, float]] = []
    m = len(ovs)
    for k, (sym, pos_hint) in enumerate(ovs):
        if pos_hint != "auto":
            dux, duy = _open_direction(mol, idx, pos_hint)
        elif k in auto_dir_map:
            dux, duy = auto_dir_map[k]
        elif m > 1:
            spread = (k - (m - 1) / 2.0) * 38.0
            dux, duy = _rotate_vec(ux, uy, spread)
        elif (
            not has_nbr
            and sym == "radical"
            and lbl_box is not None
            and lbl_box.width > fs * 1.3
        ):
            dux, duy = (0.88, -0.475)
        elif (
            not has_nbr
            and sym in ("plus_circle", "minus_circle")
            and lbl_box is not None
            and lbl_box.width > fs * 1.3
        ):
            dux, duy = (0.82, -0.57)
        else:
            dux, duy = ux, uy
        if pos_hint == "auto" and has_nbr:
            dux, duy = _avoid_non_host_clash(dux, duy)
        if pos_hint == "auto" and has_nbr and sym in (charge_syms | delta_syms) and lbl_box is not None:
            lifted = None
            if sym in delta_syms and lbl_box.width > fs * 1.4 and abs(duy) < 0.92:
                lifted = _lift_from_horiz(dux, duy, 0.92)
            elif lbl_box.width > fs * 1.1 and abs(duy) < 0.72:
                lifted = _lift_from_horiz(dux, duy, 0.72)
            elif lbl_box.width > fs * 0.9 and abs(duy) < 0.55:
                lifted = _lift_from_horiz(dux, duy, 0.62)
            if (
                lifted is not None
                and (len(nbr_dirs) <= 2 or _dir_clear(*lifted))
                and _non_host_penalty(*lifted) <= _non_host_penalty(dux, duy)
            ):
                dux, duy = lifted
        out.append((dux, duy))
    return out


def _collect_atom_overlays(
    mol: Mol2D,
    *,
    species_index: int,
    is_ts: bool = False,
    has_bracket_charge: bool = False,
    show_formal_charges: bool,
    show_radicals: bool,
    extra_annotations: list[MechAnnotationSpec],
) -> tuple[dict[int, list[tuple[str, str]]], list[MechAnnotationSpec], set[int]]:
    """汇总某物种每个原子上的原语标注 [(symbol_kind, pos_hint), ...]，返回 (per_atom, unmapped, suppressed_charge_atoms)。"""
    map_to_idx: dict[int, int] = {}
    for idx, a in enumerate(mol.atoms):
        if a.atom_map > 0 and a.atom_map not in map_to_idx:
            map_to_idx[a.atom_map] = idx

    per_atom: dict[int, list[tuple[str, str]]] = {}
    unmapped: list[MechAnnotationSpec] = []

    for an in extra_annotations:
        if an.species_index != species_index:
            continue
        if an.atom_map > 0 and an.atom_map in map_to_idx:
            aidx = map_to_idx[an.atom_map]
            per_atom.setdefault(aidx, []).append((an.symbol, an.position))
        else:
            unmapped.append(an)

    partial_atom_idxs = {idx for b in mol.bonds if b.partial for idx in (b.a, b.b)}
    suppressed_charge_atoms: set[int] = set()
    if is_ts:
        for idx in range(len(mol.atoms)):
            has_delta = any(sym in ("delta_plus", "delta_minus") for sym, _ in per_atom.get(idx, ()))
            if idx in partial_atom_idxs or has_bracket_charge or has_delta:
                suppressed_charge_atoms.add(idx)
                if idx in per_atom:
                    filtered = [(sym, pos) for sym, pos in per_atom[idx] if sym not in ("plus_circle", "minus_circle")]
                    if filtered:
                        per_atom[idx] = filtered
                    else:
                        per_atom.pop(idx, None)

    for idx, a in enumerate(mol.atoms):
        existing = {sym for sym, _ in per_atom.get(idx, ())}
        if show_formal_charges and a.charge != 0 and idx not in suppressed_charge_atoms:
            csym = "plus_circle" if a.charge > 0 else "minus_circle"
            if csym not in existing:
                per_atom.setdefault(idx, []).append((csym, "auto"))
        if show_radicals and a.radical > 0:
            if "radical" not in existing:
                per_atom.setdefault(idx, []).append(("radical", "auto"))

    return per_atom, unmapped, suppressed_charge_atoms


@dataclass
class _PlacedUnitGeom:
    """已落位物种的页面坐标几何元数据（供弯箭头端点定位与碰撞避障使用）。"""

    species_index: int
    mol: Mol2D
    atom_label_boxes: dict[int, Rect | None]
    overlay_boxes: list[Rect]
    bbox: Rect
    is_placeholder: bool = False
    overlay_owners: list[tuple[Rect, tuple[int, int] | None]] = field(default_factory=list)
    ho_left_atoms: set[int] = field(default_factory=set)
    charge_sym_centers: dict[int, tuple[float, float]] = field(default_factory=dict)


def _mech_fragment(
    mol: Mol2D,
    dx: float,
    dy: float,
    ids,
    fs: float,
    native_labels: bool,
    *,
    species_index: int = 0,
    is_ts: bool = False,
    has_bracket_charge: bool = False,
    show_formal_charges: bool = True,
    show_radicals: bool = True,
    extra_annotations: list[MechAnnotationSpec] | None = None,
    inv_scale: float = 1.0,
    prefer_ho_left: bool = False,
) -> tuple[str, list[str], Rect, dict[int, tuple[float, float]]]:
    frag_xml, overlay_xmls, combined_rect, amap_xy, _ = _mech_fragment_ex(
        mol,
        dx,
        dy,
        ids,
        fs,
        native_labels,
        species_index=species_index,
        is_ts=is_ts,
        has_bracket_charge=has_bracket_charge,
        show_formal_charges=show_formal_charges,
        show_radicals=show_radicals,
        extra_annotations=extra_annotations,
        inv_scale=inv_scale,
        prefer_ho_left=prefer_ho_left,
    )
    return frag_xml, overlay_xmls, combined_rect, amap_xy


def _mech_fragment_ex(
    mol: Mol2D,
    dx: float,
    dy: float,
    ids,
    fs: float,
    native_labels: bool,
    *,
    species_index: int = 0,
    is_ts: bool = False,
    has_bracket_charge: bool = False,
    show_formal_charges: bool = True,
    show_radicals: bool = True,
    extra_annotations: list[MechAnnotationSpec] | None = None,
    inv_scale: float = 1.0,
    prefer_ho_left: bool = False,
) -> tuple[str, list[str], Rect, dict[int, tuple[float, float]], _PlacedUnitGeom]:
    """生成带 ChemChat_Mech 标签的 <fragment>、虚线部分键与原语符号列表，并返回落位几何信息。"""
    n = len(mol.atoms)
    label_fs = fs * inv_scale
    work_atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=a.x,
            y=a.y,
            h=a.h,
            charge=a.charge,
            radical=a.radical,
            atom_map=a.atom_map,
        )
        for a in mol.atoms
    ]
    work_mol = Mol2D(work_atoms, list(mol.bonds), name=mol.name, sub=mol.sub, formula=mol.formula)

    has_nbrs = [False] * n
    has_cov_nbrs = [False] * n
    for b in work_mol.bonds:
        has_nbrs[b.a] = has_nbrs[b.b] = True
        if not b.partial:
            has_cov_nbrs[b.a] = has_cov_nbrs[b.b] = True

    per_atom, unmapped, suppressed_charge_atoms = _collect_atom_overlays(
        work_mol,
        species_index=species_index,
        is_ts=is_ts,
        has_bracket_charge=has_bracket_charge,
        show_formal_charges=show_formal_charges,
        show_radicals=show_radicals,
        extra_annotations=list(extra_annotations or ()),
    )

    labels = compute_labels(work_mol, label_fs)
    explicit_c_labels = _explicit_carbon_labels(work_mol, label_fs)
    atom_label_boxes: dict[int, Rect | None] = {}
    for i, a in enumerate(work_mol.atoms):
        ax, ay = a.x + dx, a.y + dy
        if i in explicit_c_labels:
            lb = _atom_label_box(
                ax,
                ay,
                a,
                has_nbrs[i],
                explicit_c_labels[i],
                label_fs,
                native_labels=native_labels,
                force_label=True,
                has_cov_nbr=has_cov_nbrs[i],
            )
        else:
            lb = _atom_label_box(
                ax,
                ay,
                a,
                has_nbrs[i],
                labels.get(i),
                label_fs,
                native_labels=native_labels,
                has_cov_nbr=has_cov_nbrs[i],
            )
        atom_label_boxes[i] = lb

    # 对跨不同共价连通分量的部分键自适应拉宽跨度（基于真实左对齐标签外框与跨 BondLength 有效字号）
    _expand_partial_bond_spans(work_mol, dx, dy, atom_label_boxes, inv_scale=inv_scale)

    # 改由真实渲染几何构建 frag_bbox，彻底消除 mol.bbox() 对孤立原子（如 Br-、OH-）的虚胖左缘
    frag_bbox: Rect | None = None
    for i, a in enumerate(work_mol.atoms):
        ax, ay = a.x + dx, a.y + dy
        lb = atom_label_boxes[i]
        atom_rect = lb if lb is not None else Rect(ax - 1.5, ay - 1.5, ax + 1.5, ay + 1.5)
        frag_bbox = atom_rect if frag_bbox is None else frag_bbox.union(atom_rect)
    if frag_bbox is None:
        frag_bbox = Rect(dx - 1.5, dy - 1.5, dx + 1.5, dy + 1.5)
    has_partial = any(b.partial for b in work_mol.bonds)

    frag_tag = ""
    if is_ts or has_partial:
        frag_tag = _mech_tag(next(ids), "ts_fragment")
    elif any(a.radical > 0 for a in work_mol.atoms) and n == 1:
        frag_tag = _mech_tag(next(ids), "radical_fragment")

    atom_id: dict[int, int] = {}
    atom_map_coords: dict[int, tuple[float, float]] = {}
    ho_left_atoms: set[int] = set()
    parts = [
        f'<fragment id="{next(ids)}" BoundingBox="{_fmt(frag_bbox.left)} {_fmt(frag_bbox.top)} '
        f'{_fmt(frag_bbox.right)} {_fmt(frag_bbox.bottom)}">'
    ]

    for i, a in enumerate(work_mol.atoms):
        atom_id[i] = next(ids)
        ax, ay = a.x + dx, a.y + dy
        if a.atom_map > 0:
            atom_map_coords[a.atom_map] = (ax, ay)

        overlays_i = per_atom.get(i, ())
        eff_charge = 0 if i in suppressed_charge_atoms else a.charge
        has_circled_charge = any(sym in ("plus_circle", "minus_circle") for sym, _ in overlays_i)
        has_radical_ov = any(sym == "radical" for sym, _ in overlays_i)
        use_native_charge_sym = (abs(eff_charge) == 1) and (
            (eff_charge > 0 and any(sym == "plus_circle" for sym, _ in overlays_i))
            or (eff_charge < 0 and any(sym == "minus_circle" for sym, _ in overlays_i))
        )

        is_isolated_carbon = (a.z == 6 and not has_nbrs[i])
        is_ho_left_nuc = bool(prefer_ho_left and a.z == 8 and a.h == 1 and a.charge == -1 and not has_nbrs[i])
        if is_ho_left_nuc:
            ho_left_atoms.add(i)
        is_ts_hetero_with_h = ((is_ts or has_partial) and a.z != 6 and a.h > 0)
        is_explicit_carbon = (i in explicit_c_labels)

        attrs = f'id="{atom_id[i]}" p="{_fmt(ax)} {_fmt(ay)}"'
        if a.z != 6 or is_isolated_carbon or is_explicit_carbon:
            attrs += f' Element="{a.z}"'

        node_tags: list[str] = []
        bare_carbon_charged = (a.z == 6 and has_nbrs[i] and eff_charge != 0 and not is_explicit_carbon)
        if eff_charge and not (bare_carbon_charged and has_circled_charge and not use_native_charge_sym):
            attrs += f' Charge="{eff_charge}"'
        if a.radical > 0:
            rad_name = "Triplet" if a.radical >= 2 else "Doublet"
            attrs += f' Radical="{rad_name}"'
        if (
            is_ts
            or has_partial
            or has_radical_ov
            or bare_carbon_charged
            or is_explicit_carbon
            or (eff_charge != 0 and has_circled_charge)
        ):
            attrs += ' IgnoreWarnings="yes"'
        if bare_carbon_charged and has_circled_charge:
            node_tags.append(_mech_tag(next(ids), f"charge_host:{eff_charge:+d}"))
        if has_radical_ov:
            node_tags.append(_mech_tag(next(ids), f"radical_atom:{max(1, a.radical)}"))

        def _emit_explicit_label_node(text: str, just: str) -> str:
            eff_just = "Left" if not has_cov_nbrs[i] else just
            t_attrs = attrs + f' NumHydrogens="{a.h}"'
            runs_xml = f'<s font="{FONT_ID}" size="{fs}" face="96">{escape(text)}</s>'
            if eff_charge and not (has_circled_charge and use_native_charge_sym):
                sign = (str(abs(eff_charge)) if abs(eff_charge) > 1 else "") + ("+" if eff_charge > 0 else "-")
                runs_xml += f'<s font="{FONT_ID}" size="{fs}" face="64">{sign}</s>'
            half = fs * 0.36
            t_pdx = half if eff_just == "Right" else (0.0 if eff_just == "Center" else -half)
            just_extra = f' Justification="{eff_just}"' if eff_just != "Left" else ""
            return (
                f'<n {t_attrs}><t id="{next(ids)}" p="{_fmt(ax + t_pdx)} {_fmt(ay + fs * 0.36)}" '
                f'LabelJustification="{eff_just}"{just_extra} LabelAlignment="{eff_just}">{runs_xml}</t>{"".join(node_tags)}</n>'
            )

        if native_labels:
            if is_explicit_carbon:
                text, just, _ = explicit_c_labels[i]
                parts.append(_emit_explicit_label_node(text, just))
                continue
            if is_ho_left_nuc:
                parts.append(_emit_explicit_label_node("HO", "Left"))
                continue
            if is_isolated_carbon or is_ts_hetero_with_h:
                if is_isolated_carbon:
                    sym = a.symbol or "C"
                    text = f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym)
                    just = "Left"
                elif i in labels:
                    text, just, _ = labels[i]
                else:
                    sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
                    text = f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym)
                    just = "Left"
                parts.append(_emit_explicit_label_node(text, just))
                continue
            if needs_label(a, has_nbrs[i]):
                attrs += f' NumHydrogens="{a.h}"'
            if node_tags:
                parts.append(f'<n {attrs}>{"".join(node_tags)}</n>')
            else:
                parts.append(f"<n {attrs}/>")
            continue

        if is_explicit_carbon:
            text, just, _ = explicit_c_labels[i]
            parts.append(_emit_explicit_label_node(text, just))
            continue

        if i not in labels or bare_carbon_charged:
            if node_tags:
                parts.append(f'<n {attrs}>{"".join(node_tags)}</n>')
            else:
                parts.append(f"<n {attrs}/>")
            continue

        text, just, _ = labels[i]
        parts.append(_emit_explicit_label_node(text, just))

    frag_graphics: list[str] = []
    overlay_xmls: list[str] = []
    combined_rect = frag_bbox

    for b in work_mol.bonds:
        if b.partial:
            pa = work_mol.atoms[b.a]
            pb = work_mol.atoms[b.b]
            q1, q2 = _clip_partial_segment(
                (pa.x + dx, pa.y + dy),
                (pb.x + dx, pb.y + dy),
                atom_label_boxes.get(b.a),
                atom_label_boxes.get(b.b),
                pad=3.0 * inv_scale,
                bare_inset=1.2 * inv_scale,
                min_pad=2.0 * inv_scale,
            )
            pb_tag = _mech_tag(next(ids), f"partial_bond:{b.partial}")
            overlay_xmls.append(
                f'<graphic id="{next(ids)}" BoundingBox="{_fmt(q1[0])} {_fmt(q1[1])} {_fmt(q2[0])} {_fmt(q2[1])}" '
                f'GraphicType="Line" LineType="Dashed">{pb_tag}</graphic>'
            )
            combined_rect = combined_rect.union(
                Rect(min(q1[0], q2[0]), min(q1[1], q2[1]), max(q1[0], q2[0]), max(q1[1], q2[1]))
            )
        else:
            disp = {"wedge": ' Display="WedgeBegin"', "hash": ' Display="WedgedHashBegin"'}.get(b.stereo, "")
            parts.append(f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{b.order}"{disp}/>')

    # 发射原子级原语叠加符号（⊕/⊖ 优先采用 ChemDraw 原生 <graphic GraphicType="Symbol">，自由基圆点用加粗放大 •，δ± 与非绑定符号使用 <t>）
    placed_frag_boxes: list[Rect] = []
    placed_frag_owners: list[tuple[Rect, tuple[int, int] | None]] = []
    charge_sym_centers: dict[int, tuple[float, float]] = {}
    for idx, ovs in per_atom.items():
        a = work_mol.atoms[idx]
        ax, ay = a.x + dx, a.y + dy
        eff_charge = 0 if idx in suppressed_charge_atoms else a.charge
        lbl_box = atom_label_boxes[idx]
        ov_dirs = _overlay_directions(work_mol, idx, ovs, has_nbrs[idx], lbl_box, label_fs)
        placed_atom_boxes: list[Rect] = []
        scale = fs / 10.0
        geom_scale = label_fs / 10.0

        all_nbr_dirs: list[tuple[float, float]] = []
        for b in work_mol.bonds:
            if b.a == idx or b.b == idx:
                nb = work_mol.atoms[b.b if b.a == idx else b.a]
                dx_nb, dy_nb = nb.x - a.x, nb.y - a.y
                d_nb = math.hypot(dx_nb, dy_nb)
                if d_nb > 1e-4:
                    all_nbr_dirs.append((dx_nb / d_nb, dy_nb / d_nb))

        for (sym, pos_hint), (dux, duy) in zip(ovs, ov_dirs):
            native_spec: tuple[str, float, str, str] | None = None
            if sym == "plus_circle" and eff_charge == 1:
                native_spec = ("CirclePlus", 5.8 * scale, "Charge", "charge:plus_circle")
            elif sym == "minus_circle" and eff_charge == -1:
                native_spec = ("CircleMinus", 5.8 * scale, "Charge", "charge:minus_circle")

            if native_spec is not None:
                stype, sym_r, rep_attr, tag_val = native_spec
                is_single_char_lbl = lbl_box is not None and lbl_box.width <= label_fs * 0.92
                if lbl_box is None:
                    dist = 6.2 * geom_scale
                elif is_single_char_lbl:
                    dist = 6.0 * geom_scale
                else:
                    dist = max(9.5 * geom_scale, label_fs * 0.95)
                sym_half = 3.4 * geom_scale
                step = 0.5 * geom_scale
                anchor_x = (lbl_box.right - 3.6 * geom_scale) if (idx in ho_left_atoms and lbl_box is not None) else ax
                ox = anchor_x + dux * dist
                oy = ay + duy * dist
                for _ in range(40):
                    sbox = Rect(ox - sym_half, oy - sym_half, ox + sym_half, oy + sym_half)
                    if lbl_box is None:
                        hit_lbl = False
                    elif is_single_char_lbl:
                        hit_lbl = _dist_to_rect(ox, oy, lbl_box) < 2.6 * geom_scale
                    else:
                        hit_lbl = _dist_to_rect(ox, oy, lbl_box) < 5.5 * geom_scale
                    hit_prev = any(_boxes_overlap(sbox, pb, pad=1.5 * inv_scale) for pb in placed_atom_boxes)
                    if not hit_lbl and not hit_prev:
                        break
                    ox += dux * step
                    oy += duy * step
                frag_graphics.append(
                    _symbol_graphic_el(
                        next(ids),
                        ox,
                        oy,
                        stype,
                        sym_r,
                        rep_attr,
                        atom_id[idx],
                        ids,
                        tag_value=tag_val,
                    )
                )
                charge_sym_centers[idx] = (ox, oy)
                placed_r = 4.2 * geom_scale
                placed_box = Rect(ox - placed_r, oy - placed_r, ox + placed_r, oy + placed_r)
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            if sym == "radical":
                is_wide_iso_rad = (not has_nbrs[idx] and lbl_box is not None and lbl_box.width > label_fs * 1.3)
                rad_fs = round(fs + 4.0, 1) if is_wide_iso_rad else round(fs + 1.5, 1)
                dot_half = (2.2 if is_wide_iso_rad else 1.7) * geom_scale
                if is_wide_iso_rad:
                    cx_dot = lbl_box.right + 1.2 * geom_scale
                    cy_dot = lbl_box.top - 0.5 * geom_scale
                    for _ in range(12):
                        dbox = Rect(cx_dot - dot_half, cy_dot - dot_half, cx_dot + dot_half, cy_dot + dot_half)
                        if not any(_boxes_overlap(dbox, pb, pad=1.5 * inv_scale) for pb in placed_atom_boxes):
                            break
                        cx_dot += dux * 1.5 * geom_scale
                        cy_dot += duy * 1.5 * geom_scale
                elif not has_nbrs[idx] and lbl_box is not None:
                    cx_dot = lbl_box.right + 1.4 * geom_scale
                    cy_dot = lbl_box.top + 0.3 * geom_scale
                    for _ in range(12):
                        dbox = Rect(cx_dot - dot_half, cy_dot - dot_half, cx_dot + dot_half, cy_dot + dot_half)
                        if not any(_boxes_overlap(dbox, pb, pad=1.2 * inv_scale) for pb in placed_atom_boxes):
                            break
                        cx_dot += dux * 1.2 * geom_scale
                        cy_dot += duy * 1.2 * geom_scale
                else:
                    dist = (6.4 if lbl_box is None else max(7.2, fs * 0.72)) * geom_scale
                    cx_dot = ax + dux * dist
                    cy_dot = ay + duy * dist
                    for _ in range(16):
                        dbox = Rect(cx_dot - dot_half, cy_dot - dot_half, cx_dot + dot_half, cy_dot + dot_half)
                        hit_lbl = lbl_box is not None and _boxes_overlap(dbox, lbl_box, pad=0.9 * inv_scale)
                        hit_prev = any(_boxes_overlap(dbox, pb, pad=1.2 * inv_scale) for pb in placed_atom_boxes)
                        if not hit_lbl and not hit_prev:
                            break
                        cx_dot += dux * 1.2 * geom_scale
                        cy_dot += duy * 1.2 * geom_scale
                ox = cx_dot
                oy = cy_dot + 0.34 * rad_fs * inv_scale
                if a.radical > 0:
                    frag_graphics.append(
                        _symbol_graphic_el(
                            next(ids),
                            cx_dot,
                            cy_dot,
                            "Electron",
                            2.0 * scale,
                            "Radical",
                            atom_id[idx],
                            ids,
                            tag_value="radical_rep",
                        )
                    )
                overlay_xmls.append(
                    _mech_symbol_el(
                        next(ids),
                        ox,
                        oy,
                        "radical",
                        rad_fs,
                        ids,
                        tag_value="radical",
                        just="Center",
                    )
                )
                placed_r = 3.0 * geom_scale
                placed_box = Rect(cx_dot - placed_r, cy_dot - placed_r, cx_dot + placed_r, cy_dot + placed_r)
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            if sym in ("delta_plus", "delta_minus"):
                tag_val = f"delta:{sym}"
                ov_fs = max(7.5, fs - 1.0)
                ov_geom_fs = ov_fs * inv_scale
                push_x, push_y = dux, duy
                top_clear = all((-ny) < 0.55 for _, ny in all_nbr_dirs)
                bot_clear = all(ny < 0.55 for _, ny in all_nbr_dirs)
                if pos_hint == "auto" and len(ovs) == 1 and top_clear:
                    ox = lbl_box.cx if lbl_box is not None else ax
                    top_anchor = lbl_box.top if lbl_box is not None else (ay - label_fs * 0.48)
                    oy = top_anchor - 4.5 * inv_scale
                    push_x, push_y = 0.0, -1.0
                elif pos_hint == "auto" and len(ovs) == 1 and bot_clear:
                    ox = lbl_box.cx if lbl_box is not None else ax
                    bot_anchor = lbl_box.bottom if lbl_box is not None else (ay + label_fs * 0.48)
                    oy = bot_anchor + (ov_fs + 3.5) * inv_scale
                    push_x, push_y = 0.0, 1.0
                else:
                    dist = max(13.5, fs * 1.35) * inv_scale
                    ox = ax + dux * dist
                    oy = ay + duy * dist + label_fs * 0.32
                for _ in range(12):
                    sbox = _symbol_box(ox, oy, sym, ov_geom_fs, just="Center")
                    hit_lbl = lbl_box is not None and _boxes_overlap(sbox, lbl_box, pad=2.0 * inv_scale)
                    hit_prev = any(_boxes_overlap(sbox, pb, pad=2.0 * inv_scale) for pb in placed_frag_boxes)
                    if not hit_lbl and not hit_prev:
                        break
                    ox += push_x * 2.5 * inv_scale
                    oy += push_y * 2.5 * inv_scale
                overlay_xmls.append(
                    _mech_symbol_el(
                        next(ids),
                        ox,
                        oy,
                        sym,
                        ov_fs,
                        ids,
                        tag_value=tag_val,
                        just="Center",
                    )
                )
                placed_box = _symbol_box(ox, oy, sym, ov_geom_fs, just="Center")
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            if sym in ("plus_circle", "minus_circle"):
                dist = max(11.5, fs * 1.15) * inv_scale
                tag_val = f"charge:{sym}"
            else:
                dist = max(11.5, fs * 1.15) * inv_scale
                tag_val = f"annot:{sym}"

            ox = ax + dux * dist
            oy = ay + duy * dist + label_fs * 0.32
            ov_fs = fs
            ov_geom_fs = ov_fs * inv_scale
            for _ in range(12):
                sbox = _symbol_box(ox, oy, sym, ov_geom_fs, just="Center")
                hit_lbl = lbl_box is not None and _boxes_overlap(sbox, lbl_box, pad=2.2 * inv_scale)
                hit_prev = any(_boxes_overlap(sbox, pb, pad=1.5 * inv_scale) for pb in placed_frag_boxes)
                if not hit_lbl and not hit_prev:
                    break
                ox += dux * 2.5 * inv_scale
                oy += duy * 2.5 * inv_scale
            overlay_xmls.append(
                _mech_symbol_el(
                    next(ids),
                    ox,
                    oy,
                    sym,
                    ov_fs,
                    ids,
                    tag_value=tag_val,
                    just="Center",
                )
            )
            placed_box = _symbol_box(ox, oy, sym, ov_geom_fs, just="Center")
            placed_atom_boxes.append(placed_box)
            placed_frag_boxes.append(placed_box)
            placed_frag_owners.append((placed_box, (species_index, idx)))
            combined_rect = combined_rect.union(placed_box)

    parts.extend(frag_graphics)
    if frag_tag:
        parts.append(frag_tag)
    parts.append("</fragment>")

    # 未绑定 atom_map 的阶段级原语符号放置在分子右上角
    for k, an in enumerate(unmapped):
        ox = frag_bbox.right + (7.0 + k * 11.0) * inv_scale
        oy = frag_bbox.top + label_fs * 0.45
        tag_val = (
            f"charge:{an.symbol}"
            if an.symbol in ("plus_circle", "minus_circle")
            else (f"delta:{an.symbol}" if an.symbol in ("delta_plus", "delta_minus") else an.symbol)
        )
        overlay_xmls.append(
            _mech_symbol_el(
                next(ids),
                ox,
                oy,
                an.symbol,
                fs,
                ids,
                tag_value=tag_val,
                just="Center",
            )
        )
        combined_rect = combined_rect.union(_symbol_box(ox, oy, an.symbol, label_fs, just="Center"))

    placed_atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=a.x + dx,
            y=a.y + dy,
            h=a.h,
            charge=a.charge,
            radical=a.radical,
            atom_map=a.atom_map,
        )
        for a in work_mol.atoms
    ]
    placed_mol = Mol2D(placed_atoms, list(work_mol.bonds), name=work_mol.name, sub=work_mol.sub, formula=work_mol.formula)
    placed_geom = _PlacedUnitGeom(
        species_index=species_index,
        mol=placed_mol,
        atom_label_boxes=dict(atom_label_boxes),
        overlay_boxes=list(placed_frag_boxes),
        bbox=combined_rect,
        is_placeholder=False,
        overlay_owners=list(placed_frag_owners),
        ho_left_atoms=set(ho_left_atoms),
        charge_sym_centers=dict(charge_sym_centers),
    )
    return "".join(parts), overlay_xmls, combined_rect, atom_map_coords, placed_geom


# ------------------------------------------------------------ 电子推动弯箭头引擎（ISSUE-014）

@dataclass
class _ResolvedCurvedEndpoint:
    kind: str  # "atom" | "bond"
    pt: tuple[float, float]
    label_box: Rect | None
    incident_atoms: set[tuple[int, int]]  # {(species_index, atom_idx), ...}
    bond_normal_hint: tuple[float, float] | None = None
    charge_center: tuple[float, float] | None = None


@dataclass
class _PlacedArcInfo:
    src_pt: tuple[float, float]
    dst_pt: tuple[float, float]
    normal: tuple[float, float]
    electrons: int
    samples: list[tuple[float, float]]


@dataclass
class _ArcCandidate:
    cx: float
    cy: float
    radius: float
    start_rad: float
    sweep_rad: float
    tail: tuple[float, float]
    head: tuple[float, float]
    mid: tuple[float, float]
    normal: tuple[float, float]
    bbox: Rect
    samples: list[tuple[float, float]]
    score: tuple[float, float]


def _seg_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    def _orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _on_seg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> bool:
        return (
            min(a[0], c[0]) - 1e-6 <= b[0] <= max(a[0], c[0]) + 1e-6
            and min(a[1], c[1]) - 1e-6 <= b[1] <= max(a[1], c[1]) + 1e-6
        )

    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)
    if (o1 > 1e-6 and o2 < -1e-6 or o1 < -1e-6 and o2 > 1e-6) and (
        o3 > 1e-6 and o4 < -1e-6 or o3 < -1e-6 and o4 > 1e-6
    ):
        return True
    if abs(o1) <= 1e-6 and _on_seg(p1, q1, p2):
        return True
    if abs(o2) <= 1e-6 and _on_seg(p1, q2, p2):
        return True
    if abs(o3) <= 1e-6 and _on_seg(q1, p1, q2):
        return True
    if abs(o4) <= 1e-6 and _on_seg(q1, p2, q2):
        return True
    return False


def _point_to_seg_dist(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    if l2 < 1e-8:
        return math.hypot(p[0] - a[0], p[1] - a[1])
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / l2))
    proj_x = a[0] + t * vx
    proj_y = a[1] + t * vy
    return math.hypot(p[0] - proj_x, p[1] - proj_y)


def _arc_bbox(cx: float, cy: float, radius: float, start_rad: float, sweep_rad: float, pad: float) -> Rect:
    pts = [
        (cx + radius * math.cos(start_rad), cy + radius * math.sin(start_rad)),
        (cx + radius * math.cos(start_rad + sweep_rad), cy + radius * math.sin(start_rad + sweep_rad)),
    ]
    a_min = start_rad if sweep_rad >= 0 else (start_rad + sweep_rad)
    abs_sweep = abs(sweep_rad)
    two_pi = 2.0 * math.pi
    for k in (0.0, math.pi * 0.5, math.pi, math.pi * 1.5):
        diff = (k - a_min) % two_pi
        if diff <= abs_sweep + 1e-6:
            pts.append((cx + radius * math.cos(k), cy + radius * math.sin(k)))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return Rect(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def _build_circular_arc(
    p_tail: tuple[float, float],
    p_head: tuple[float, float],
    normal: tuple[float, float],
    sagitta: float,
    pad: float,
    *,
    n_samples: int = 15,
) -> tuple[float, float, float, float, float, tuple[float, float], Rect, list[tuple[float, float]]] | None:
    tx, ty = p_tail
    hx, hy = p_head
    dx, dy = hx - tx, hy - ty
    chord = math.hypot(dx, dy)
    if chord < 2.0:
        return None
    h = max(1.2, sagitta)
    # 以退让后的实际弦向量重算正交单位法线（保留原方向侧），确保 Head3D/Tail3D 严格共圆
    ux, uy = dx / chord, dy / chord
    nx, ny = -uy, ux
    if nx * normal[0] + ny * normal[1] < 0.0:
        nx, ny = -nx, -ny
    mx_ch, my_ch = (tx + hx) * 0.5, (ty + hy) * 0.5
    mid = (mx_ch + nx * h, my_ch + ny * h)

    radius = (chord * chord * 0.25 + h * h) / (2.0 * h)
    d_center = h - radius
    cx = mx_ch + nx * d_center
    cy = my_ch + ny * d_center

    a_t = math.atan2(ty - cy, tx - cx)
    a_m = math.atan2(mid[1] - cy, mid[0] - cx)
    a_h = math.atan2(hy - cy, hx - cx)
    two_pi = 2.0 * math.pi
    ccw_to_m = (a_m - a_t) % two_pi
    ccw_to_h = (a_h - a_t) % two_pi
    if ccw_to_m < ccw_to_h:
        sweep_rad = ccw_to_h
    else:
        sweep_rad = -(two_pi - ccw_to_h)
    if abs(sweep_rad) < 0.05:
        return None

    samples = [
        (
            cx + radius * math.cos(a_t + sweep_rad * (i / (n_samples + 1))),
            cy + radius * math.sin(a_t + sweep_rad * (i / (n_samples + 1))),
        )
        for i in range(1, n_samples + 1)
    ]
    bbox = _arc_bbox(cx, cy, radius, a_t, sweep_rad, pad)
    return (cx, cy, radius, a_t, sweep_rad, mid, bbox, samples)


def _resolve_stage_endpoint(
    ep: MechCurvedArrowEndpoint,
    placed_units: list[_PlacedUnitGeom],
) -> _ResolvedCurvedEndpoint | None:
    """在当前阶段已落位单元集合中确定性解析弯箭头起止端点。"""
    cands = [pu for pu in placed_units if not pu.is_placeholder and pu.mol.atoms]
    if ep.species_index is not None:
        cands = [pu for pu in cands if pu.species_index == ep.species_index]
    if not cands:
        return None

    # 1. 同分子内的键/原子/SMARTS/语义位点匹配
    for pu in cands:
        hit = match_mechanism_endpoint(
            pu.mol,
            kind=ep.kind,
            atom_map=ep.atom_map,
            bond_maps=ep.bond_maps,
            smarts=ep.smarts,
            smarts_index=ep.smarts_index,
            smarts_index2=ep.smarts_index2,
            site=ep.site,
            occurrence=ep.occurrence,
        )
        if hit is None:
            continue
        rkind, idxs = hit
        if rkind == "atom":
            ai = idxs[0]
            a = pu.mol.atoms[ai]
            lbl_b = pu.atom_label_boxes.get(ai)
            pt_x, pt_y = a.x, a.y
            if ai in pu.ho_left_atoms and lbl_b is not None:
                # 左侧 HO- 亲核试剂：O 在右侧，弯箭头直接锚定到 O 字母（不跨 H）
                pt_x = lbl_b.right - 3.6
            elif a.z == 6 and a.h > 0 and lbl_b is not None and lbl_b.width > 12.0:
                # ChemDraw 渲染显式 CH3 为 C 在左、H3 在右：弯箭头精准锚定到碳字母 C 而非 H3
                pt_x = lbl_b.left + 3.8
            return _ResolvedCurvedEndpoint(
                kind="atom",
                pt=(pt_x, pt_y),
                label_box=lbl_b,
                incident_atoms={(pu.species_index, ai)},
                charge_center=pu.charge_sym_centers.get(ai),
            )
        i1, i2 = idxs[0], idxs[1]
        a1, a2 = pu.mol.atoms[i1], pu.mol.atoms[i2]
        mid_pt = ((a1.x + a2.x) * 0.5, (a1.y + a2.y) * 0.5)
        bx, by = a2.x - a1.x, a2.y - a1.y
        bl = math.hypot(bx, by)
        bnorm = (by / bl, -bx / bl) if bl > 1e-4 else None
        return _ResolvedCurvedEndpoint(
            kind="bond",
            pt=mid_pt,
            label_box=None,
            incident_atoms={(pu.species_index, i1), (pu.species_index, i2)},
            bond_normal_hint=bnorm,
        )

    # 2. 跨片段 bond_maps（例如两个独立物种间的成键位点）
    if ep.bond_maps is not None and ep.species_index is None:
        m1, m2 = ep.bond_maps
        found: dict[int, tuple[_PlacedUnitGeom, int]] = {}
        for pu in cands:
            for ai, a in enumerate(pu.mol.atoms):
                if a.atom_map in (m1, m2) and a.atom_map not in found:
                    found[a.atom_map] = (pu, ai)
        if m1 in found and m2 in found:
            pu1, i1 = found[m1]
            pu2, i2 = found[m2]
            a1, a2 = pu1.mol.atoms[i1], pu2.mol.atoms[i2]
            mid_pt = ((a1.x + a2.x) * 0.5, (a1.y + a2.y) * 0.5)
            bx, by = a2.x - a1.x, a2.y - a1.y
            bl = math.hypot(bx, by)
            bnorm = (by / bl, -bx / bl) if bl > 1e-4 else None
            return _ResolvedCurvedEndpoint(
                kind="bond",
                pt=mid_pt,
                label_box=None,
                incident_atoms={(pu1.species_index, i1), (pu2.species_index, i2)},
                bond_normal_hint=bnorm,
            )

    return None


def _pick_curved_arrow_arc(
    src: _ResolvedCurvedEndpoint,
    dst: _ResolvedCurvedEndpoint,
    *,
    electrons: int = 2,
    side_hint: str,
    curvature_hint: float | None,
    placed_units: list[_PlacedUnitGeom],
    extra_obstacle_boxes: list[Rect],
    existing_arcs: list[_PlacedArcInfo],
    inv_scale: float,
) -> _ArcCandidate | None:
    is_charge_atom_to_bond = (
        src.kind == "atom"
        and dst.kind == "bond"
        and src.charge_center is not None
        and math.hypot(dst.pt[0] - src.pt[0], dst.pt[1] - src.pt[1]) < 15.0 * inv_scale
    )
    eff_src_pt = src.charge_center if is_charge_atom_to_bond else src.pt
    vx = dst.pt[0] - eff_src_pt[0]
    vy = dst.pt[1] - eff_src_pt[1]
    chord_raw = math.hypot(vx, vy)
    if chord_raw < 2.0:
        return None
    ux, uy = vx / chord_raw, vy / chord_raw
    n_left = (uy, -ux)   # 沿 Tail→Head 左侧（从左向右时朝上）
    n_right = (-uy, ux)  # 沿 Tail→Head 右侧（从左向右时朝下）

    # 收集碰撞体：标签框、带归属的叠加符号框、非端点共价键段
    label_boxes: list[tuple[Rect, tuple[int, int] | None]] = []
    overlay_boxes: list[tuple[Rect, tuple[int, int] | None]] = [(ob, None) for ob in extra_obstacle_boxes]
    bond_segs: list[tuple[tuple[float, float], tuple[float, float], tuple[int, int], tuple[int, int]]] = []
    all_pts: list[tuple[float, float]] = []
    for pu in placed_units:
        if pu.is_placeholder:
            continue
        for ai, a in enumerate(pu.mol.atoms):
            all_pts.append((a.x, a.y))
            lb = pu.atom_label_boxes.get(ai)
            if lb is not None:
                label_boxes.append((lb, (pu.species_index, ai)))
        if pu.overlay_owners:
            overlay_boxes.extend(pu.overlay_owners)
        else:
            overlay_boxes.extend((ob, None) for ob in pu.overlay_boxes)
        for b in pu.mol.bonds:
            if b.partial:
                continue
            pa = pu.mol.atoms[b.a]
            pb = pu.mol.atoms[b.b]
            bond_segs.append(
                ((pa.x, pa.y), (pb.x, pb.y), (pu.species_index, b.a), (pu.species_index, b.b))
            )

    cx_mol = (sum(p[0] for p in all_pts) / len(all_pts)) if all_pts else ((eff_src_pt[0] + dst.pt[0]) * 0.5)
    cy_mol = (sum(p[1] for p in all_pts) / len(all_pts)) if all_pts else ((eff_src_pt[1] + dst.pt[1]) * 0.5)
    mid_raw = ((eff_src_pt[0] + dst.pt[0]) * 0.5, (eff_src_pt[1] + dst.pt[1]) * 0.5)

    norm_side = normalize_curved_arrow_side(side_hint)
    side_vec_map = {
        "up": (0.0, -1.0),
        "above": (0.0, -1.0),
        "down": (0.0, 1.0),
        "below": (0.0, 1.0),
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
    }
    pref_vec = side_vec_map.get(norm_side)
    pref_normal: tuple[float, float] | None = None
    if pref_vec is not None:
        dl = n_left[0] * pref_vec[0] + n_left[1] * pref_vec[1]
        dr = n_right[0] * pref_vec[0] + n_right[1] * pref_vec[1]
        pref_normal = n_left if dl >= dr else n_right

    if curvature_hint is not None:
        ratios = [
            float(curvature_hint),
            min(0.62, float(curvature_hint) + 0.12),
            min(0.75, float(curvature_hint) + 0.24),
        ]
        k_cands: list[float] = []
        for r in ratios:
            if all(abs(r - prev) > 1e-3 for prev in k_cands):
                k_cands.append(r)
    elif is_charge_atom_to_bond:
        k_cands = [0.34, 0.40]
    elif src.kind == "bond" and dst.kind == "atom" and chord_raw < 11.5 * inv_scale:
        k_cands = [0.38, 0.42] if electrons == 2 else [0.34, 0.40]
    else:
        k_cands = [0.24, 0.30, 0.36, 0.42]

    pad_tail_lbl = 2.6 * inv_scale
    pad_head_lbl = 3.2 * inv_scale
    bare_tail = 2.4 * inv_scale
    bare_head = 2.8 * inv_scale
    bond_off = 2.8 * inv_scale
    lbl_clr = 2.2 * inv_scale
    ov_clr = 2.0 * inv_scale
    bond_clr = 2.5 * inv_scale
    arc_clr = 4.5 * inv_scale
    bb_pad = 3.2 * inv_scale

    shared_src_arcs = [
        pa for pa in existing_arcs
        if math.hypot(pa.src_pt[0] - src.pt[0], pa.src_pt[1] - src.pt[1]) < 3.0 * inv_scale
    ]
    is_short_bond_to_atom = (src.kind == "bond" and dst.kind == "atom" and chord_raw < 11.5 * inv_scale)
    is_horiz_intermol = (chord_raw >= 20.0 * inv_scale and abs(uy) < 0.35)

    incident_union = src.incident_atoms | dst.incident_atoms

    def _retract(
        ep: _ResolvedCurvedEndpoint,
        dep_dir: tuple[float, float],
        normal: tuple[float, float],
        *,
        is_tail: bool,
    ) -> tuple[float, float]:
        if is_tail and is_charge_atom_to_bond and ep.charge_center is not None:
            r_chg = 3.5 * inv_scale
            return (ep.charge_center[0] + dep_dir[0] * r_chg, ep.charge_center[1] + dep_dir[1] * r_chg)
        if ep.kind == "bond":
            off = bond_off if is_tail else (bond_off * 0.72)
            if is_tail and shared_src_arcs and electrons == 1:
                along = 0.75 * inv_scale
            elif is_tail and is_short_bond_to_atom and electrons == 2:
                along = -1.2 * inv_scale
            else:
                along = 0.0
            return (ep.pt[0] + normal[0] * off + ux * along, ep.pt[1] + normal[1] * off + uy * along)
        if not is_tail and is_short_bond_to_atom:
            outer_dx = normal[0] * 0.94 + ux * (0.24 if electrons == 2 else 0.15)
            outer_dy = normal[1] * 0.94 + uy * (0.24 if electrons == 2 else 0.15)
            onorm = math.hypot(outer_dx, outer_dy) or 1.0
            odx, ody = outer_dx / onorm, outer_dy / onorm
            if ep.label_box is not None:
                d_exit = _box_exit_dist(ep.pt[0], ep.pt[1], odx, ody, ep.label_box, 1.4 * inv_scale)
                return (ep.pt[0] + odx * d_exit, ep.pt[1] + ody * d_exit)
            head_r = (2.1 * inv_scale) if electrons == 2 else bare_head
            return (ep.pt[0] + odx * head_r, ep.pt[1] + ody * head_r)
        if ep.label_box is not None:
            pad = pad_tail_lbl if is_tail else pad_head_lbl
            d_exit = _box_exit_dist(ep.pt[0], ep.pt[1], dep_dir[0], dep_dir[1], ep.label_box, pad)
            max_exit = max(2.0, chord_raw * 0.36)
            d_exit = min(d_exit, max_exit)
            return (ep.pt[0] + dep_dir[0] * d_exit, ep.pt[1] + dep_dir[1] * d_exit)
        bare = bare_tail if is_tail else bare_head
        bare = min(bare, chord_raw * 0.25)
        return (ep.pt[0] + dep_dir[0] * bare, ep.pt[1] + dep_dir[1] * bare)

    best: _ArcCandidate | None = None
    for normal in (n_left, n_right):
        is_wrong_locked_side = pref_normal is not None and (normal != pref_normal)
        outward_dot = (mid_raw[0] - cx_mol) * normal[0] + (mid_raw[1] - cy_mol) * normal[1]
        for k_idx, k in enumerate(k_cands):
            phi = 2.0 * math.atan(2.0 * k)
            cp, sp = math.cos(phi), math.sin(phi)
            t_tail = (cp * ux + sp * normal[0], cp * uy + sp * normal[1])
            t_head = (-cp * ux + sp * normal[0], -cp * uy + sp * normal[1])
            pt_t = _retract(src, t_tail, normal, is_tail=True)
            pt_h = _retract(dst, t_head, normal, is_tail=False)
            eff_chord = math.hypot(pt_h[0] - pt_t[0], pt_h[1] - pt_t[1])
            if eff_chord < 3.5:
                pt_t = (src.pt[0] + normal[0] * 1.6 * inv_scale, src.pt[1] + normal[1] * 1.6 * inv_scale)
                pt_h = (dst.pt[0] + normal[0] * 1.6 * inv_scale, dst.pt[1] + normal[1] * 1.6 * inv_scale)
                eff_chord = math.hypot(pt_h[0] - pt_t[0], pt_h[1] - pt_t[1])
                if eff_chord < 2.0:
                    continue
            min_sag = (
                3.2 * inv_scale
                if (is_charge_atom_to_bond or (is_short_bond_to_atom and electrons == 2))
                else 1.8 * inv_scale
            )
            sagitta = min(eff_chord * 0.42, max(min_sag, k * eff_chord))
            arc = _build_circular_arc(pt_t, pt_h, normal, sagitta, bb_pad, n_samples=15)
            if arc is None:
                continue
            cx, cy, radius, start_rad, sweep_rad, mid_pt, bbox, samples = arc

            hard_pen = 0.0
            soft_pen = 0.0
            if is_wrong_locked_side:
                hard_pen += 5000.0

            # 1. 检测穿透原子标签框
            for lb, owner in label_boxes:
                if owner is not None and owner in incident_union:
                    if is_short_bond_to_atom:
                        continue
                    if is_charge_atom_to_bond:
                        for s_pt in samples[1:-1]:
                            d_own = _dist_to_rect(s_pt[0], s_pt[1], lb)
                            if d_own < 1.3 * inv_scale:
                                hard_pen += 320.0 + (1.3 * inv_scale - d_own) * 60.0
                        continue
                    inner_samples = samples[2:-3] if dst.kind == "atom" else samples[2:-2]
                    for s_pt in inner_samples:
                        if _dist_to_rect(s_pt[0], s_pt[1], lb) < 0.8 * inv_scale:
                            hard_pen += 120.0
                    continue
                for s_pt in samples:
                    d_lbl = _dist_to_rect(s_pt[0], s_pt[1], lb)
                    if d_lbl < lbl_clr:
                        hard_pen += 900.0 + (lbl_clr - d_lbl) * 60.0

            # 2. 检测压到电荷/偶极/自由基/加号等叠加框（起点原子自身电荷圆圈 ⊖ 允许弧线从其旁/上方光滑越过）
            for ob, ob_owner in overlay_boxes:
                is_src_own_ov = ob_owner is not None and ob_owner in src.incident_atoms
                chk_samples = samples[3:] if (is_src_own_ov and is_charge_atom_to_bond) else (samples[2:] if is_src_own_ov else samples)
                for s_pt in chk_samples:
                    d_ov = _dist_to_rect(s_pt[0], s_pt[1], ob)
                    if d_ov < ov_clr:
                        if is_src_own_ov:
                            soft_pen += 60.0 + (ov_clr - d_ov) * 20.0
                        else:
                            hard_pen += 520.0 + (ov_clr - d_ov) * 50.0

            # 3. 检测穿共价键（排除端点自身相连键）
            poly = [pt_t] + samples + [pt_h]
            for bp1, bp2, b_o1, b_o2 in bond_segs:
                is_src_bond = (src.kind == "bond" and {b_o1, b_o2} == src.incident_atoms)
                is_dst_bond = (dst.kind == "bond" and {b_o1, b_o2} == dst.incident_atoms)
                if is_src_bond or is_dst_bond:
                    continue
                is_inc = (b_o1 in incident_union) or (b_o2 in incident_union)
                if not is_inc:
                    for si in range(len(poly) - 1):
                        if _seg_intersect(poly[si], poly[si + 1], bp1, bp2):
                            hard_pen += 280.0
                            break
                check_pts = samples[3:-3] if is_inc else samples
                for s_pt in check_pts:
                    d_b = _point_to_seg_dist(s_pt, bp1, bp2)
                    if d_b < bond_clr:
                        soft_pen += (25.0 if is_inc else 75.0) + (bond_clr - d_b) * 15.0

            # 4. 检测与已放置的其他弯箭头重叠（同源反向均裂双鱼钩天然分向两侧，跳过重叠惩罚并鼓励同侧对称拱起）
            for prev_arc in existing_arcs:
                same_origin = math.hypot(prev_arc.src_pt[0] - src.pt[0], prev_arc.src_pt[1] - src.pt[1]) < 3.0 * inv_scale
                pvx = prev_arc.dst_pt[0] - prev_arc.src_pt[0]
                pvy = prev_arc.dst_pt[1] - prev_arc.src_pt[1]
                diverging_pair = same_origin and ((pvx * vx + pvy * vy) < 0.0)
                if not diverging_pair:
                    cur_chk = samples[4:-1] if same_origin else samples[1:-1]
                    prev_chk = prev_arc.samples[4:-1] if same_origin else prev_arc.samples[1:-1]
                    for s_pt in cur_chk:
                        for p_pt in prev_chk:
                            d_a = math.hypot(s_pt[0] - p_pt[0], s_pt[1] - p_pt[1])
                            if d_a < arc_clr:
                                soft_pen += 110.0 + (arc_clr - d_a) * 18.0
                if diverging_pair and electrons == 1 and prev_arc.electrons == 1 and pref_normal is None:
                    if (normal[0] * prev_arc.normal[0] + normal[1] * prev_arc.normal[1]) > 0.5:
                        soft_pen -= 60.0

            # 5. 外法线与教科书曲率偏好（水平分子间进攻与自由基均裂优先拱向上方，避免压向下方标题）
            if outward_dot < -1.0:
                soft_pen += 18.0
            elif outward_dot > 1.0:
                soft_pen -= 10.0
            if pref_normal is None:
                if is_horiz_intermol or (is_short_bond_to_atom and abs(uy) < 0.35):
                    if normal[1] < -0.5:
                        soft_pen -= 45.0
                    elif normal[1] > 0.5:
                        soft_pen += 45.0
                elif normal[1] < -0.25:
                    soft_pen -= 12.0
            soft_pen += k_idx * 10.0

            score = (round(hard_pen, 2), round(soft_pen, 2))
            cand = _ArcCandidate(
                cx=cx,
                cy=cy,
                radius=radius,
                start_rad=start_rad,
                sweep_rad=sweep_rad,
                tail=pt_t,
                head=pt_h,
                mid=mid_pt,
                normal=normal,
                bbox=bbox,
                samples=samples,
                score=score,
            )
            if best is None or cand.score < best.score:
                best = cand
    return best


def _emit_stage_curved_arrows(
    curved_arrows: list[MechCurvedArrowSpec],
    placed_units: list[_PlacedUnitGeom],
    extra_obstacle_boxes: list[Rect],
    ids,
    fs: float,
    *,
    inv_scale: float = 1.0,
) -> tuple[list[str], Rect | None, list[str]]:
    """为阶段内全部电子推动弯箭头执行确定性定位、避障计算与 CDXML <arrow> 发射。"""
    if not curved_arrows:
        return [], None, []

    xmls: list[str] = []
    combined: Rect | None = None
    warnings: list[str] = []
    existing_arcs: list[_PlacedArcInfo] = []
    head_size = 750
    head_width = 200

    # 预解析全部弯箭头，自动识别同源反向均裂双鱼钩（如 Br-Br 键中点分指两侧 Br），避免一上一下不对称
    resolved_items: list[tuple[MechCurvedArrowSpec, _ResolvedCurvedEndpoint | None, _ResolvedCurvedEndpoint | None]] = []
    for ca in curved_arrows:
        src = _resolve_stage_endpoint(ca.from_ep, placed_units)
        dst = _resolve_stage_endpoint(ca.to_ep, placed_units)
        resolved_items.append((ca, src, dst))

    bond_fishhook_groups: dict[frozenset[tuple[int, int]], list[int]] = {}
    for idx_ca, (ca, src, dst) in enumerate(resolved_items):
        if ca.electrons == 1 and src is not None and dst is not None and src.kind == "bond" and dst.kind == "atom":
            if dst.incident_atoms.issubset(src.incident_atoms):
                bond_fishhook_groups.setdefault(frozenset(src.incident_atoms), []).append(idx_ca)

    override_sides: dict[int, str] = {}
    for idxs in bond_fishhook_groups.values():
        if len(idxs) == 2:
            i0, i1 = idxs
            s0 = normalize_curved_arrow_side(resolved_items[i0][0].side)
            s1 = normalize_curved_arrow_side(resolved_items[i1][0].side)
            if (s0 in ("up", "above") and s1 in ("down", "below")) or (
                s0 in ("down", "below") and s1 in ("up", "above")
            ):
                override_sides[i0] = "up"
                override_sides[i1] = "up"

    for idx_ca, (ca, src, dst) in enumerate(resolved_items):
        if src is None or dst is None:
            missing = "起点" if src is None else "终点"
            warnings.append(f"弯箭头{missing}未能匹配到已落位原子或键，已跳过。")
            continue
        e_count = 1 if ca.electrons == 1 else 2
        eff_side = override_sides.get(idx_ca, ca.side)
        arc = _pick_curved_arrow_arc(
            src,
            dst,
            electrons=e_count,
            side_hint=eff_side,
            curvature_hint=ca.curvature,
            placed_units=placed_units,
            extra_obstacle_boxes=extra_obstacle_boxes,
            existing_arcs=existing_arcs,
            inv_scale=inv_scale,
        )
        if arc is None:
            warnings.append("弯箭头起止坐标过近，无法构造有效圆弧，已跳过。")
            continue

        existing_arcs.append(
            _PlacedArcInfo(
                src_pt=src.pt,
                dst_pt=dst.pt,
                normal=arc.normal,
                electrons=e_count,
                samples=arc.samples,
            )
        )
        norm_head = normalize_curved_arrow_head(ca.arrow_head, electrons=e_count)
        if e_count == 2 and norm_head == "full":
            cd_head = "Full"
        elif norm_head == "half_left":
            cd_head = "HalfLeft"
        elif norm_head == "half_right":
            cd_head = "HalfRight"
        else:
            # 单电子鱼钩半箭头自动外侧朝向：y 向下坐标系中 sweep_rad>0 (CW) 左侧为弧外，sweep_rad<0 (CCW) 右侧为弧外
            cd_head = "HalfLeft" if arc.sweep_rad >= 0.0 else "HalfRight"

        # ChemDraw CDXML <arrow> AngularSize 单位为度，y 轴向下坐标系负值为顺时针、正值为逆时针
        angular_deg = -math.degrees(arc.sweep_rad)
        mx = arc.cx + arc.radius
        my = arc.cy
        nx = arc.cx
        ny = arc.cy + arc.radius
        bb = arc.bbox
        tag = _mech_tag(next(ids), f"curved_arrow:{e_count}e:{cd_head}")
        xmls.append(
            f'<arrow id="{next(ids)}" '
            f'BoundingBox="{_fmt(bb.left)} {_fmt(bb.top)} {_fmt(bb.right)} {_fmt(bb.bottom)}" '
            f'FillType="None" ArrowheadType="Solid" ArrowheadHead="{cd_head}" '
            f'HeadSize="{head_size}" ArrowheadWidth="{head_width}" '
            f'AngularSize="{angular_deg:.1f}" '
            f'Head3D="{_fmt(arc.head[0])} {_fmt(arc.head[1])} 0.0" '
            f'Tail3D="{_fmt(arc.tail[0])} {_fmt(arc.tail[1])} 0.0" '
            f'Center3D="{_fmt(arc.cx)} {_fmt(arc.cy)} 0.0" '
            f'MajorAxisEnd3D="{_fmt(mx)} {_fmt(my)} 0.0" '
            f'MinorAxisEnd3D="{_fmt(nx)} {_fmt(ny)} 0.0">'
            f"{tag}</arrow>"
        )
        combined = bb if combined is None else combined.union(bb)

        if ca.label:
            lx_off = arc.mid[0] - arc.cx
            ly_off = arc.mid[1] - arc.cy
            lnorm = math.hypot(lx_off, ly_off)
            if lnorm > 1e-4:
                lx = arc.mid[0] + (lx_off / lnorm) * 5.0 * inv_scale
                ly = arc.mid[1] + (ly_off / lnorm) * 5.0 * inv_scale
            else:
                lx, ly = arc.mid[0], arc.mid[1] - 5.0 * inv_scale
            lbl_fs = max(6.5, fs - 2.0)
            lbl_tag = _mech_tag(next(ids), "curved_arrow_label")
            xmls.append(
                f'<t id="{next(ids)}" p="{_fmt(lx)} {_fmt(ly)}" Justification="Center" '
                f'WordWrapWidth="{_wrap_width(ca.label, lbl_fs)}" InterpretChemically="no">'
                f'<s font="{FONT_ID}" size="{lbl_fs}" face="0">{escape(ca.label)}</s>'
                f"{lbl_tag}</t>"
            )
            lw = max(8.0, text_width(ca.label, lbl_fs * inv_scale))
            lbox = Rect(lx - lw * 0.5, ly - lbl_fs * inv_scale, lx + lw * 0.5, ly + 2.0 * inv_scale)
            combined = combined.union(lbox)

    return xmls, combined, warnings


@dataclass
class _StageMetrics:
    stage: MechStageSpec
    width: float
    top_span: float
    bot_span: float
    bot_base: float
    name_lines: list[str]
    caption_lines: list[tuple[str, bool]]
    has_bracket: bool
    has_ts_mark: bool
    eff_bracket_charge: str
    routed_annots: dict[int, list[MechAnnotationSpec]]
    unit_rects: list[Rect]
    unit_boxes: list[Rect]
    inner_w: float
    right_mark_pad: float


def _normalize_bracket_charge(raw: str) -> str:
    return (raw or "").strip().replace("-", "\u2212")


def _parse_bracket_charge_int(bc: str) -> int | None:
    if bc in ("\u2212", "-", "1\u2212", "\u22121", "\u2296"):
        return -1
    if bc in ("+", "1+", "+1", "\u2295"):
        return 1
    import re as _re

    m1 = _re.fullmatch(r"(\d+)([+\u2212-])", bc)
    if m1:
        val = int(m1.group(1))
        return val if m1.group(2) == "+" else -val
    m2 = _re.fullmatch(r"([+\u2212-])(\d+)", bc)
    if m2:
        val = int(m2.group(2))
        return val if m2.group(1) == "+" else -val
    return None


def _effective_bracket_charge(stage: MechStageSpec) -> str:
    kind = normalize_mech_stage_kind(stage.kind)
    bc = _normalize_bracket_charge(stage.bracket_charge)
    if not bc:
        if kind == "ts":
            has_delta = any(an.symbol in ("delta_plus", "delta_minus") for an in stage.annotations)
            if not has_delta:
                net_chg = sum(
                    a.charge
                    for u in stage.units
                    if not u.is_placeholder and u.mol.atoms
                    for a in u.mol.atoms
                )
                if net_chg == -1:
                    return "\u2212"
                if net_chg == 1:
                    return "+"
                if net_chg < -1:
                    return f"{abs(net_chg)}\u2212"
                if net_chg > 1:
                    return f"{net_chg}+"
        return ""
    if kind == "resonance" and stage.show_formal_charges:
        target_chg = _parse_bracket_charge_int(bc)
        non_ph = [u for u in stage.units if not u.is_placeholder and u.mol.atoms]
        if target_chg is not None and non_ph and all(
            any(a.charge != 0 for a in u.mol.atoms) and sum(a.charge for a in u.mol.atoms) == target_chg
            for u in non_ph
        ):
            return ""
    return bc


def _route_stage_annotations(stage: MechStageSpec, *, is_ts: bool) -> dict[int, list[MechAnnotationSpec]]:
    """按阶段内 atom_map 归属精确路由 annotations，禁止 TS 内外重复 ‡ 并去重冗余未映射符号。"""
    stage_map_owner: dict[int, int] = {}
    stage_has_pos_charge = False
    stage_has_neg_charge = False
    stage_has_radical = False
    for sp_idx, u in enumerate(stage.units):
        if u.is_placeholder or not u.mol.atoms:
            continue
        for a in u.mol.atoms:
            if a.atom_map > 0 and a.atom_map not in stage_map_owner:
                stage_map_owner[a.atom_map] = sp_idx
            if a.charge > 0:
                stage_has_pos_charge = True
            elif a.charge < 0:
                stage_has_neg_charge = True
            if a.radical > 0:
                stage_has_radical = True

    routed_annots: dict[int, list[MechAnnotationSpec]] = {}
    n_units = len(stage.units)
    for an in stage.annotations:
        if is_ts and an.symbol == "ts":
            continue
        if an.atom_map > 0 and an.atom_map in stage_map_owner:
            target_sp = stage_map_owner[an.atom_map]
        elif an.atom_map == 0:
            if an.symbol == "plus_circle" and stage.show_formal_charges and stage_has_pos_charge:
                continue
            if an.symbol == "minus_circle" and stage.show_formal_charges and stage_has_neg_charge:
                continue
            if an.symbol == "radical" and stage.show_radicals and stage_has_radical:
                continue
            target_sp = min(max(0, an.species_index), max(0, n_units - 1))
        else:
            target_sp = min(max(0, an.species_index), max(0, n_units - 1))
        routed_annots.setdefault(target_sp, []).append(
            MechAnnotationSpec(
                symbol=an.symbol,
                atom_map=an.atom_map,
                species_index=target_sp,
                position=an.position,
            )
        )
    return routed_annots


def _wrap_single_caption(text: str, fs: float, max_line_w: float, *, depth: int = 0) -> list[str]:
    if not text:
        return []
    full_w = text_width(text, fs)
    if full_w <= max_line_w or depth >= 2:
        return [text]

    candidates: list[tuple[float, str, str]] = []
    for idx, ch in enumerate(text):
        if ch == " ":
            left = text[:idx].rstrip()
            right = text[idx + 1 :].lstrip()
            if len(left) >= 4 and len(right) >= 4:
                candidates.append((max(text_width(left, fs), text_width(right, fs)), left, right))
        elif ch in ("—", "–", "-"):
            if ch in ("—", "–") or (idx >= 3 and text[idx - 1].isalpha()):
                left = text[: idx + 1].rstrip()
                right = text[idx + 1 :].lstrip()
                if len(left) >= 4 and len(right) >= 4:
                    candidates.append((max(text_width(left, fs), text_width(right, fs)), left, right))

    if not candidates:
        return [text]
    best_w, best_left, best_right = min(candidates, key=lambda c: c[0])
    if best_w > full_w - 10.0:
        return [text]
    lines = _wrap_single_caption(best_left, fs, max_line_w, depth=depth + 1) + _wrap_single_caption(
        best_right, fs, max_line_w, depth=depth + 1
    )
    return lines[:4]


def _wrap_stage_caption_lines(
    label: str,
    sublabel: str,
    fs: float,
    max_line_w: float,
) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    lbl = _format_chem_label(label)
    if lbl:
        for ln in _wrap_single_caption(lbl, fs, max_line_w):
            out.append((ln, True))
    sub = (sublabel or "").strip()
    if sub:
        sub_fs = max(7.0, fs - 1.0)
        for ln in _wrap_single_caption(sub, sub_fs, max_line_w):
            out.append((ln, False))
    return out


def _measure_stage_units(
    stage: MechStageSpec,
    *,
    is_ts: bool,
    has_bracket_charge: bool,
    routed_annots: dict[int, list[MechAnnotationSpec]],
    fs: float,
    native_labels: bool,
    inv_scale: float = 1.0,
) -> tuple[list[Rect], list[Rect]]:
    unit_rects = [_unit_struct_rect(u) for u in stage.units]
    unit_boxes: list[Rect] = []
    kind = normalize_mech_stage_kind(stage.kind)
    for sp_idx, (u, ur) in enumerate(zip(stage.units, unit_rects)):
        if u.is_placeholder or not u.mol.atoms:
            unit_boxes.append(ur)
        else:
            _, _, lbox, _ = _mech_fragment(
                u.mol,
                0.0,
                0.0,
                itertools.count(1),
                fs,
                native_labels,
                species_index=sp_idx,
                is_ts=is_ts,
                has_bracket_charge=has_bracket_charge,
                show_formal_charges=stage.show_formal_charges,
                show_radicals=stage.show_radicals,
                extra_annotations=routed_annots.get(sp_idx, []),
                inv_scale=inv_scale,
                prefer_ho_left=(kind == "species" and sp_idx == 0 and len(stage.units) >= 2),
            )
            unit_boxes.append(lbox)
    return unit_rects, unit_boxes


def _measure_stage(
    stage: MechStageSpec,
    fs: float,
    native_labels: bool = True,
    *,
    inv_scale: float = 1.0,
) -> _StageMetrics:
    """预计算单个机理阶段的净外框尺寸（基于真实局部包围盒，消除冗余膨胀与长标题撑宽）。"""
    kind = normalize_mech_stage_kind(stage.kind)
    has_bracket = kind in ("ts", "resonance")
    has_ts_mark = kind == "ts"
    eff_bchg = _effective_bracket_charge(stage)
    routed_annots = _route_stage_annotations(stage, is_ts=has_ts_mark)
    unit_rects, unit_boxes = _measure_stage_units(
        stage,
        is_ts=has_ts_mark,
        has_bracket_charge=bool(eff_bchg),
        routed_annots=routed_annots,
        fs=fs,
        native_labels=native_labels,
        inv_scale=inv_scale,
    )

    has_overlays = bool(
        routed_annots
        or any((not u.is_placeholder) and any(a.charge or a.radical for a in u.mol.atoms) for u in stage.units)
    )
    res_arrow_len = 36.0
    res_gap = 12.0 if has_overlays else 10.0
    sep_pad = 8.0 * inv_scale
    plus_w = 7.0 * inv_scale
    plus_slot = 2.0 * sep_pad + plus_w
    item_gap = 12.0

    if kind == "resonance" and len(stage.units) >= 2:
        inner_w = sum(b.width for b in unit_boxes) + (len(unit_boxes) - 1) * (res_arrow_len + 2 * res_gap)
    elif kind == "species" and len(stage.units) >= 2:
        inner_w = sum(b.width for b in unit_boxes) + (len(unit_boxes) - 1) * plus_slot
    else:
        inner_w = sum(b.width for b in unit_boxes) + max(0, len(unit_boxes) - 1) * item_gap

    inner_top = min((b.top - ur.cy for b, ur in zip(unit_boxes, unit_rects)), default=-10.0)
    inner_bot = max((b.bottom - ur.cy for b, ur in zip(unit_boxes, unit_rects)), default=10.0)

    if stage.curved_arrows and stage.units:
        sim_ids = itertools.count(1)
        sim_cur_x = -inner_w / 2.0
        sim_placed: list[_PlacedUnitGeom] = []
        sim_obstacles: list[Rect] = []
        for sp_idx, (u, ur, ub) in enumerate(zip(stage.units, unit_rects, unit_boxes)):
            if u.is_placeholder or not u.mol.atoms:
                u_cx = sim_cur_x + ur.width / 2.0
                ubox = Rect(u_cx - ur.width / 2.0, -9.0, u_cx + ur.width / 2.0, 9.0)
                sim_obstacles.append(ubox)
                sim_placed.append(
                    _PlacedUnitGeom(
                        species_index=sp_idx,
                        mol=Mol2D([], []),
                        atom_label_boxes={},
                        overlay_boxes=[],
                        bbox=ubox,
                        is_placeholder=True,
                    )
                )
                sim_cur_x += ur.width
            else:
                dx_s = sim_cur_x - ub.left
                dy_s = -ur.cy
                _, _, cbox_s, _, pgeom = _mech_fragment_ex(
                    u.mol,
                    dx_s,
                    dy_s,
                    sim_ids,
                    fs,
                    native_labels,
                    species_index=sp_idx,
                    is_ts=has_ts_mark,
                    has_bracket_charge=bool(eff_bchg),
                    show_formal_charges=stage.show_formal_charges,
                    show_radicals=stage.show_radicals,
                    extra_annotations=routed_annots.get(sp_idx, []),
                    inv_scale=inv_scale,
                    prefer_ho_left=(kind == "species" and sp_idx == 0 and len(stage.units) >= 2),
                )
                sim_placed.append(pgeom)
                sim_cur_x = max(sim_cur_x + ub.width, cbox_s.right)
            if sp_idx < len(stage.units) - 1:
                if kind == "resonance":
                    ax0 = sim_cur_x + res_gap
                    ax1 = ax0 + res_arrow_len
                    sim_obstacles.append(Rect(ax0, -4.0, ax1, 4.0))
                    sim_cur_x = ax1 + res_gap
                elif kind == "species":
                    plus_cx = sim_cur_x + sep_pad + plus_w / 2.0
                    sim_obstacles.append(
                        Rect(
                            plus_cx - plus_w / 2.0,
                            -5.0 * inv_scale,
                            plus_cx + plus_w / 2.0,
                            5.0 * inv_scale,
                        )
                    )
                    sim_cur_x += plus_slot
                else:
                    sim_cur_x += item_gap
        _, ca_box, _ = _emit_stage_curved_arrows(
            stage.curved_arrows,
            sim_placed,
            sim_obstacles,
            sim_ids,
            fs,
            inv_scale=inv_scale,
        )
        if ca_box is not None:
            inner_top = min(inner_top, ca_box.top)
            inner_bot = max(inner_bot, ca_box.bottom)
            inner_w = max(inner_w, ca_box.right - (-inner_w / 2.0), (inner_w / 2.0) - ca_box.left)

    if has_bracket:
        pad_x = 7.0 if kind == "resonance" else 8.0
        pad_y = 3.6 if kind == "resonance" else 5.5
        box_w = max(38.0, inner_w + 2.0 * pad_x)
        by0_rel = inner_top - pad_y
        by1_rel = inner_bot + pad_y
        if by1_rel - by0_rel < 26.0:
            mid = (by0_rel + by1_rel) / 2.0
            by0_rel, by1_rel = mid - 13.0, mid + 13.0
        if has_ts_mark and eff_bchg:
            right_mark_pad = 16.2 * inv_scale
        elif has_ts_mark or eff_bchg:
            right_mark_pad = 9.5 * inv_scale
        else:
            right_mark_pad = 0.0
        top_span = max(14.0, -by0_rel) + 4.0
        bot_base = max(13.0, by1_rel)
    else:
        box_w = max(24.0, inner_w)
        right_mark_pad = 0.0
        top_span = max(10.0, -inner_top + 4.0)
        bot_base = max(10.0, inner_bot + 2.0)

    max_caption_w = max(150.0, box_w + right_mark_pad + 36.0)
    eff_sublabel = stage.sublabel
    if kind == "resonance" and eff_sublabel and ("↔" in eff_sublabel or "<->" in eff_sublabel) and any(
        ch in eff_sublabel for ch in ("=", "(", "[")
    ):
        eff_sublabel = ""
    caption_lines = _wrap_stage_caption_lines(stage.label, eff_sublabel, fs, max_caption_w)
    name_lines = [ln for ln, _ in caption_lines]
    lbl_w = max(
        (text_width(ln, fs if is_prim else max(7.0, fs - 1.0)) for ln, is_prim in caption_lines),
        default=0.0,
    )

    total_w = max(box_w + right_mark_pad, lbl_w)
    if caption_lines:
        bot_span = bot_base + 10.0 + fs + (len(caption_lines) - 1) * (fs + 2.5) + 4.0
    else:
        bot_span = bot_base + 4.0

    return _StageMetrics(
        stage=stage,
        width=total_w,
        top_span=top_span,
        bot_span=bot_span,
        bot_base=bot_base,
        name_lines=name_lines,
        caption_lines=caption_lines,
        has_bracket=has_bracket,
        has_ts_mark=has_ts_mark,
        eff_bracket_charge=eff_bchg,
        routed_annots=routed_annots,
        unit_rects=unit_rects,
        unit_boxes=unit_boxes,
        inner_w=inner_w,
        right_mark_pad=right_mark_pad,
    )


def _emit_stage(
    metrics: _StageMetrics,
    cx: float,
    yc: float,
    ids,
    fs: float,
    native_labels: bool,
    *,
    inv_scale: float = 1.0,
) -> tuple[str, Rect, dict[int, tuple[float, float]]]:
    xml, bbox, amap, _ = _emit_stage_ex(
        metrics,
        cx,
        yc,
        ids,
        fs,
        native_labels,
        inv_scale=inv_scale,
    )
    return xml, bbox, amap


def _emit_stage_ex(
    metrics: _StageMetrics,
    cx: float,
    yc: float,
    ids,
    fs: float,
    native_labels: bool,
    *,
    inv_scale: float = 1.0,
    forced_caption_y: float | None = None,
) -> tuple[str, Rect, dict[int, tuple[float, float]], list[str]]:
    """在页面坐标中心 (cx, yc) 渲染单个机理阶段，返回 (XML, 外框 Rect, atom_map 坐标, warnings)。"""
    stage = metrics.stage
    kind = normalize_mech_stage_kind(stage.kind)
    is_ts = kind == "ts"
    has_bracket = metrics.has_bracket
    eff_bchg = metrics.eff_bracket_charge
    routed_annots = metrics.routed_annots
    unit_rects = metrics.unit_rects
    unit_boxes = metrics.unit_boxes
    label_fs = fs * inv_scale

    # 内容区域水平居中（若右侧有 ‡/电荷角标，稍微左偏以使整体视觉居中）
    content_cx = cx - metrics.right_mark_pad / 2.0

    has_overlays = bool(
        routed_annots
        or any((not u.is_placeholder) and any(a.charge or a.radical for a in u.mol.atoms) for u in stage.units)
    )
    res_arrow_len = 36.0
    res_gap = 12.0 if has_overlays else 10.0
    sep_pad = 8.0 * inv_scale
    plus_w = 7.0 * inv_scale
    plus_slot = 2.0 * sep_pad + plus_w
    item_gap = 12.0

    cur_x = content_cx - metrics.inner_w / 2.0
    inner_parts: list[str] = []
    inner_bbox: Rect | None = None
    atom_coords: dict[int, tuple[float, float]] = {}
    placed_geoms: list[_PlacedUnitGeom] = []
    extra_ca_obstacles: list[Rect] = []
    stage_warnings: list[str] = []

    for sp_idx, (u, ur, ub) in enumerate(zip(stage.units, unit_rects, unit_boxes)):
        if u.is_placeholder or not u.mol.atoms:
            u_cx = cur_x + ur.width / 2.0
            disp = f"[{_format_chem_label(u.name) or 'Species'}]"
            t_xml = _rich_text_el(
                next(ids),
                u_cx,
                yc + 3.0,
                disp,
                fs,
                base_face=1,
                formulas=True,
                italics=True,
                formula_mode="explicit",
            )
            inner_parts.append(t_xml)
            ubox = Rect(u_cx - ur.width / 2.0, yc - 9.0, u_cx + ur.width / 2.0, yc + 9.0)
            inner_bbox = ubox if inner_bbox is None else inner_bbox.union(ubox)
            extra_ca_obstacles.append(ubox)
            placed_geoms.append(
                _PlacedUnitGeom(
                    species_index=sp_idx,
                    mol=Mol2D([], []),
                    atom_label_boxes={},
                    overlay_boxes=[],
                    bbox=ubox,
                    is_placeholder=True,
                )
            )
            cur_x += ur.width
        else:
            dx = cur_x - ub.left
            dy = yc - ur.cy
            frag_xml, ov_xmls, cbox, amap_xy, pgeom = _mech_fragment_ex(
                u.mol,
                dx,
                dy,
                ids,
                fs,
                native_labels,
                species_index=sp_idx,
                is_ts=is_ts,
                has_bracket_charge=bool(eff_bchg),
                show_formal_charges=stage.show_formal_charges,
                show_radicals=stage.show_radicals,
                extra_annotations=routed_annots.get(sp_idx, []),
                inv_scale=inv_scale,
                prefer_ho_left=(kind == "species" and sp_idx == 0 and len(stage.units) >= 2),
            )
            inner_parts.append(frag_xml)
            inner_parts.extend(ov_xmls)
            inner_bbox = cbox if inner_bbox is None else inner_bbox.union(cbox)
            placed_geoms.append(pgeom)
            for mk, xy in amap_xy.items():
                atom_coords[mk] = xy
            cur_x = max(cur_x + ub.width, cbox.right)

        if sp_idx < len(stage.units) - 1:
            if kind == "resonance":
                ax0 = cur_x + res_gap
                ax1 = ax0 + res_arrow_len
                raw_res_arrow = _build_arrow_xml(ax0, ax1, yc, "resonance", ids)[0]
                res_tag = _mech_tag(next(ids), "resonance_arrow")
                raw_res_arrow = raw_res_arrow.replace("/>", f">{res_tag}</arrow>", 1)
                inner_parts.append(raw_res_arrow)
                abox = Rect(ax0, yc - 4.0, ax1, yc + 4.0)
                inner_bbox = abox if inner_bbox is None else inner_bbox.union(abox)
                extra_ca_obstacles.append(abox)
                cur_x = ax1 + res_gap
            elif kind == "species":
                plus_cx = cur_x + sep_pad + plus_w / 2.0
                inner_parts.append(_text_el(next(ids), plus_cx, yc + 3.0 * inv_scale, "+", fs + 0.5, face=0))
                pbox = Rect(
                    plus_cx - plus_w / 2.0,
                    yc - 5.0 * inv_scale,
                    plus_cx + plus_w / 2.0,
                    yc + 5.0 * inv_scale,
                )
                inner_bbox = pbox if inner_bbox is None else inner_bbox.union(pbox)
                extra_ca_obstacles.append(pbox)
                cur_x += plus_slot
            else:
                cur_x += item_gap

    if stage.curved_arrows:
        ca_xmls, ca_bbox, ca_warns = _emit_stage_curved_arrows(
            stage.curved_arrows,
            placed_geoms,
            extra_ca_obstacles,
            ids,
            fs,
            inv_scale=inv_scale,
        )
        inner_parts.extend(ca_xmls)
        stage_warnings.extend(ca_warns)
        if ca_bbox is not None:
            inner_bbox = ca_bbox if inner_bbox is None else inner_bbox.union(ca_bbox)

    if inner_bbox is None:
        inner_bbox = Rect(content_cx - 16.0, yc - 12.0, content_cx + 16.0, yc + 12.0)

    stage_bbox = inner_bbox
    if has_bracket:
        pad_x = 7.0 if kind == "resonance" else 8.0
        pad_y = 3.6 if kind == "resonance" else 5.5
        bx0 = inner_bbox.left - pad_x
        by0 = inner_bbox.top - pad_y
        bx1 = inner_bbox.right + pad_x
        by1 = inner_bbox.bottom + pad_y
        if by1 - by0 < 26.0:
            mid_y = (by0 + by1) / 2.0
            by0, by1 = mid_y - 13.0, mid_y + 13.0
        if bx1 - bx0 < 38.0:
            mid_x = (bx0 + bx1) / 2.0
            bx0, bx1 = mid_x - 19.0, mid_x + 19.0
        b_tag_val = "ts_bracket" if is_ts else "resonance_bracket"
        b_tag = _mech_tag(next(ids), b_tag_val)
        bracket_xml = (
            f'<graphic id="{next(ids)}" BoundingBox="{_fmt(bx0)} {_fmt(by0)} {_fmt(bx1)} {_fmt(by1)}" '
            f'GraphicType="Bracket" BracketType="SquarePair">'
            f"{b_tag}</graphic>"
        )
        inner_parts.append(bracket_xml)
        stage_bbox = stage_bbox.union(Rect(bx0, by0, bx1, by1))

        if is_ts:
            ts_x = bx1 + 2.8 * inv_scale
            ts_y = by0 + fs * 0.65 * inv_scale
            inner_parts.append(
                _mech_symbol_el(
                    next(ids),
                    ts_x,
                    ts_y,
                    "ts",
                    fs,
                    ids,
                    tag_value="ts_mark",
                    just="Left",
                )
            )
            stage_bbox = stage_bbox.union(_symbol_box(ts_x, ts_y, "ts", label_fs, just="Left"))

        if eff_bchg:
            bc_x = bx1 + (9.4 * inv_scale if is_ts else 3.2 * inv_scale)
            bc_y = by0 + fs * 0.65 * inv_scale
            bc_fs = round(fs + 1.0, 1) if eff_bchg in ("\u2212", "+") else fs
            bc_face = 65 if eff_bchg in ("\u2212", "+") else 64
            bc_tag = _mech_tag(next(ids), "bracket_charge")
            bc_xml = (
                f'<t id="{next(ids)}" p="{_fmt(bc_x)} {_fmt(bc_y)}" Justification="Left" '
                f'WordWrapWidth="{_wrap_width(eff_bchg, bc_fs)}" InterpretChemically="no">'
                f'<s font="{FONT_ID}" size="{bc_fs}" face="{bc_face}">{escape(eff_bchg)}</s>'
                f"{bc_tag}</t>"
            )
            inner_parts.append(bc_xml)
            bc_w = max(8.0 * inv_scale, text_width(eff_bchg, bc_fs * inv_scale) + 2.0 * inv_scale)
            stage_bbox = stage_bbox.union(Rect(bc_x, bc_y - bc_fs * inv_scale, bc_x + bc_w, bc_y + 2.0 * inv_scale))

    # 阶段下方标题/副标题（同行统一水平基线，不打 ChemChat_Mech 豁免标签，交由 linter 核验无重叠）
    if metrics.caption_lines:
        base_lbl_y = stage_bbox.bottom + 8.5 + fs
        lbl_y = max(base_lbl_y, forced_caption_y) if forced_caption_y is not None else base_lbl_y
        for li, (line_txt, is_primary) in enumerate(metrics.caption_lines):
            ly = lbl_y + li * (fs + 2.5)
            l_fs = fs if is_primary else max(7.0, fs - 1.0)
            l_face = 1 if is_primary else 0
            inner_parts.append(
                _rich_text_el(
                    next(ids),
                    content_cx,
                    ly,
                    line_txt,
                    l_fs,
                    base_face=l_face,
                    formulas=True,
                    italics=True,
                    formula_mode="explicit",
                )
            )
            lw = max(10.0, text_width(line_txt, l_fs))
            stage_bbox = stage_bbox.union(Rect(content_cx - lw / 2.0, ly - l_fs, content_cx + lw / 2.0, ly + 3.0))

    return "".join(inner_parts), stage_bbox, atom_coords, stage_warnings


def _build_angled_arrow_xml(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    arrow_type: str,
    ids,
) -> list[str]:
    """构造任意角度起点 (x0,y0) -> 终点 (x1,y1) 的 CDXML <arrow>（支持 5 种箭头）。"""
    if abs(y1 - y0) <= 2.0:
        return _build_arrow_xml(x0, x1, (y0 + y1) / 2.0, arrow_type, ids)

    dx, dy = x1 - x0, y1 - y0
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = dy / length, -dx / length
    bb_pad = 4.5

    def _bb(ax0: float, ay0: float, ax1: float, ay1: float) -> str:
        return (
            f"{_fmt(min(ax0, ax1) - bb_pad)} {_fmt(min(ay0, ay1) - bb_pad)} "
            f"{_fmt(max(ax0, ax1) + bb_pad)} {_fmt(max(ay0, ay1) + bb_pad)}"
        )

    if arrow_type == "equilibrium":
        off = 2.2
        ax0, ay0, ax1, ay1 = x0 + nx * off, y0 + ny * off, x1 + nx * off, y1 + ny * off
        bx0, by0, bx1, by1 = x0 - nx * off, y0 - ny * off, x1 - nx * off, y1 - ny * off
        return [
            (
                f'<arrow id="{next(ids)}" BoundingBox="{_bb(ax0, ay0, ax1, ay1)}" '
                f'ArrowheadType="Solid" ArrowheadHead="HalfLeft" HeadSize="1000" ArrowheadWidth="250" '
                f'Head3D="{_fmt(ax1)} {_fmt(ay1)} 0.0" Tail3D="{_fmt(ax0)} {_fmt(ay0)} 0.0"/>'
            ),
            (
                f'<arrow id="{next(ids)}" BoundingBox="{_bb(bx0, by0, bx1, by1)}" '
                f'ArrowheadType="Solid" ArrowheadHead="HalfLeft" HeadSize="1000" ArrowheadWidth="250" '
                f'Head3D="{_fmt(bx0)} {_fmt(by0)} 0.0" Tail3D="{_fmt(bx1)} {_fmt(by1)} 0.0"/>'
            ),
        ]
    if arrow_type == "resonance":
        return [
            (
                f'<arrow id="{next(ids)}" BoundingBox="{_bb(x0, y0, x1, y1)}" '
                f'ArrowheadType="Solid" ArrowheadHead="Full" ArrowheadTail="Full" '
                f'HeadSize="1000" ArrowheadWidth="250" '
                f'Head3D="{_fmt(x1)} {_fmt(y1)} 0.0" Tail3D="{_fmt(x0)} {_fmt(y0)} 0.0"/>'
            )
        ]
    if arrow_type == "dashed":
        return [
            (
                f'<arrow id="{next(ids)}" LineType="Dashed" BoundingBox="{_bb(x0, y0, x1, y1)}" '
                f'ArrowheadType="Solid" ArrowheadHead="Full" HeadSize="1000" ArrowheadWidth="250" '
                f'Head3D="{_fmt(x1)} {_fmt(y1)} 0.0" Tail3D="{_fmt(x0)} {_fmt(y0)} 0.0"/>'
            )
        ]
    if arrow_type == "retrosynthesis":
        return [
            (
                f'<arrow id="{next(ids)}" BoundingBox="{_bb(x0, y0, x1, y1)}" '
                f'ArrowheadType="Hollow" ArrowheadHead="Full" ArrowShaftSpacing="300" '
                f'HeadSize="1200" ArrowheadWidth="350" '
                f'Head3D="{_fmt(x1)} {_fmt(y1)} 0.0" Tail3D="{_fmt(x0)} {_fmt(y0)} 0.0"/>'
            )
        ]
    return [
        (
            f'<arrow id="{next(ids)}" BoundingBox="{_bb(x0, y0, x1, y1)}" '
            f'ArrowheadType="Solid" ArrowheadHead="Full" HeadSize="1000" ArrowheadWidth="250" '
            f'Head3D="{_fmt(x1)} {_fmt(y1)} 0.0" Tail3D="{_fmt(x0)} {_fmt(y0)} 0.0"/>'
        )
    ]


def _emit_arrow_with_conditions(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    aspec: _ArrowSpec,
    ids,
    cfs: float,
) -> tuple[list[str], Rect]:
    parts = _build_angled_arrow_xml(x0, y0, x1, y1, aspec.arrow_type, ids)
    rect = Rect(min(x0, x1), min(y0, y1) - 4.0, max(x0, x1), max(y0, y1) + 4.0)
    mx = (x0 + x1) / 2.0
    my = (y0 + y1) / 2.0

    if abs(y1 - y0) <= 2.0:
        if aspec.above_lines:
            base_ab = my - (aspec.shaft_pad + 5.5)
            n_ab = len(aspec.above_lines)
            for li, line_txt in enumerate(aspec.above_lines):
                ly = base_ab - (n_ab - 1 - li) * aspec.line_h
                parts.append(_condition_text_el(next(ids), mx, ly, line_txt, cfs))
                lw = text_width(line_txt, cfs)
                rect = rect.union(Rect(mx - lw / 2.0, ly - cfs, mx + lw / 2.0, ly + 2.0))
        if aspec.below_lines:
            base_bl = my + (aspec.shaft_pad + 11.5)
            for li, line_txt in enumerate(aspec.below_lines):
                ly = base_bl + li * aspec.line_h
                parts.append(_condition_text_el(next(ids), mx, ly, line_txt, cfs))
                lw = text_width(line_txt, cfs)
                rect = rect.union(Rect(mx - lw / 2.0, ly - cfs, mx + lw / 2.0, ly + 2.0))
        return parts, rect

    # 斜向分支箭头：根据法向水平分量选用外侧对齐，确保宽文本向箭身外侧延伸且零交叉
    dx, dy = x1 - x0, y1 - y0
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = dy / length, -dx / length
    if ny > 0:
        nx, ny = -nx, -ny
    gap_perp = aspec.shaft_pad + 6.0

    def _place_diag_line(line_txt: str, sx: float, sy: float, is_above: bool, stack_idx: int) -> None:
        nonlocal rect
        lw = max(8.0, text_width(line_txt, cfs))
        if sx < -0.15:
            just = "Right"
        elif sx > 0.15:
            just = "Left"
        else:
            just = "Center"
        eff_gap = (gap_perp + (lw / 2.0) * abs(sx)) if just == "Center" else gap_perp
        lx = mx + sx * eff_gap
        ay_n = my + sy * eff_gap
        if is_above:
            ly = ay_n - 2.0 - stack_idx * aspec.line_h
        else:
            ly = ay_n + cfs + stack_idx * aspec.line_h
        parts.append(_condition_text_el(next(ids), lx, ly, line_txt, cfs, just=just))
        if just == "Right":
            tbox = Rect(lx - lw, ly - cfs, lx, ly + 2.0)
        elif just == "Left":
            tbox = Rect(lx, ly - cfs, lx + lw, ly + 2.0)
        else:
            tbox = Rect(lx - lw / 2.0, ly - cfs, lx + lw / 2.0, ly + 2.0)
        rect = rect.union(tbox)

    if aspec.above_lines:
        n_ab = len(aspec.above_lines)
        for li, line_txt in enumerate(aspec.above_lines):
            _place_diag_line(line_txt, nx, ny, True, n_ab - 1 - li)
    if aspec.below_lines:
        for li, line_txt in enumerate(aspec.below_lines):
            _place_diag_line(line_txt, -nx, -ny, False, li)
    return parts, rect


def _assign_columns(stages: list[MechStageSpec], arrows: list[MechArrowSpec]) -> dict[str, int]:
    ids = [st.id for st in stages]
    id_set = set(ids)
    out_adj: dict[str, list[str]] = {sid: [] for sid in ids}
    in_deg: dict[str, int] = {sid: 0 for sid in ids}
    for ar in arrows:
        if ar.from_stage in id_set and ar.to_stage in id_set:
            out_adj[ar.from_stage].append(ar.to_stage)
            in_deg[ar.to_stage] += 1

    col: dict[str, int] = {sid: 0 for sid in ids}
    q: deque[str] = deque(sid for sid in ids if in_deg[sid] == 0)
    if not q and ids:
        q.append(ids[0])
    visits: dict[str, int] = {sid: 0 for sid in ids}
    max_visits = max(4, len(ids) * 2)
    while q:
        u = q.popleft()
        for v in out_adj[u]:
            if col[v] < col[u] + 1 and visits[v] < max_visits:
                col[v] = col[u] + 1
                visits[v] += 1
                q.append(v)
    return col


def _assign_lanes(
    stages: list[MechStageSpec],
    arrows: list[MechArrowSpec],
    col: dict[str, int],
) -> dict[str, float]:
    ids = [st.id for st in stages]
    id_set = set(ids)
    out_edges: dict[str, list[MechArrowSpec]] = {sid: [] for sid in ids}
    in_edges: dict[str, list[MechArrowSpec]] = {sid: [] for sid in ids}
    for ar in arrows:
        if ar.from_stage in id_set and ar.to_stage in id_set:
            out_edges[ar.from_stage].append(ar)
            in_edges[ar.to_stage].append(ar)

    lane: dict[str, float] = {}
    roots = [sid for sid in ids if not in_edges[sid]]
    if not roots and ids:
        roots = [ids[0]]
    for idx, r in enumerate(roots):
        lane[r] = float(idx)

    # 按拓扑列序分配分支纵向泳道
    for sid in sorted(ids, key=lambda s: (col.get(s, 0), ids.index(s))):
        base_lane = lane.get(sid, 0.0)
        outs = out_edges[sid]
        if len(outs) == 1:
            tgt = outs[0].to_stage
            if tgt not in lane:
                br = outs[0].branch
                if br in ("upper", "top", "up") and base_lane == 0.0:
                    lane[tgt] = base_lane - 1.0
                elif br in ("lower", "bottom", "down") and base_lane == 0.0:
                    lane[tgt] = base_lane + 1.0
                else:
                    lane[tgt] = base_lane
        elif len(outs) >= 2:
            n_out = len(outs)
            default_offsets = (
                [-1.0, 1.0]
                if n_out == 2
                else [float(i) - (n_out - 1) / 2.0 for i in range(n_out)]
            )
            used_offsets: set[float] = set()
            pending: list[tuple[int, str]] = []
            for idx_e, ar in enumerate(outs):
                tgt = ar.to_stage
                if ar.branch in ("upper", "top", "up"):
                    off = -1.0
                elif ar.branch in ("lower", "bottom", "down"):
                    off = 1.0
                elif ar.branch in ("main", "center", "middle"):
                    off = 0.0
                else:
                    pending.append((idx_e, tgt))
                    continue
                while off in used_offsets:
                    off += 1.0
                used_offsets.add(off)
                if tgt not in lane:
                    lane[tgt] = base_lane + off
            avail = [o for o in default_offsets if o not in used_offsets]
            for _, tgt in pending:
                off = avail.pop(0) if avail else (max(used_offsets, default=0.0) + 1.0)
                used_offsets.add(off)
                if tgt not in lane:
                    lane[tgt] = base_lane + off

    for sid in ids:
        lane.setdefault(sid, 0.0)

    # 解决同列同泳道碰撞
    occupied: set[tuple[int, float]] = set()
    for sid in sorted(ids, key=lambda s: (col.get(s, 0), lane[s], ids.index(s))):
        c = col.get(sid, 0)
        ln = lane[sid]
        while (c, ln) in occupied:
            ln += 1.0
        lane[sid] = ln
        occupied.add((c, ln))
    return lane


def _heavy_graph(
    mol: Mol2D,
) -> tuple[
    list[int],
    dict[int, set[int]],
    dict[int, list[int]],
    dict[int, int],
    dict[tuple[int, int], int],
]:
    """提取重原子拓扑图：重原子索引、重原子邻接表、显式氢列表、总氢数及重原子键级。"""
    heavy = [i for i, a in enumerate(mol.atoms) if a.z > 1]
    heavy_set = set(heavy)
    adj: dict[int, set[int]] = {i: set() for i in heavy}
    exp_h: dict[int, list[int]] = {i: [] for i in heavy}
    bond_order: dict[tuple[int, int], int] = {}
    for b in mol.bonds:
        if b.a in heavy_set and b.b in heavy_set:
            adj[b.a].add(b.b)
            adj[b.b].add(b.a)
            bond_order[(min(b.a, b.b), max(b.a, b.b))] = b.order
        elif b.a in heavy_set and mol.atoms[b.b].z == 1:
            exp_h[b.a].append(b.b)
        elif b.b in heavy_set and mol.atoms[b.a].z == 1:
            exp_h[b.b].append(b.a)
    total_h = {i: mol.atoms[i].h + len(exp_h[i]) for i in heavy}
    return heavy, adj, exp_h, total_h, bond_order


def _active_electronic_sig(
    mol: Mol2D,
    heavy_map: dict[int, int],
    bond_order: dict[tuple[int, int], int],
) -> tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int], ...]]:
    """计算重原子对齐后的离域电子签名（电荷/自由基原子位置 + 多重键位置）。"""
    charged_rad = tuple(
        sorted(
            (heavy_map[idx], mol.atoms[idx].charge, mol.atoms[idx].radical)
            for idx in heavy_map
            if mol.atoms[idx].charge != 0 or mol.atoms[idx].radical != 0
        )
    )
    multi_bonds = tuple(
        sorted(
            (min(heavy_map[u], heavy_map[v]), max(heavy_map[u], heavy_map[v]), order)
            for (u, v), order in bond_order.items()
            if order != 1
        )
    )
    return (charged_rad, multi_bonds)


def _find_skeleton_map(
    ref_mol: Mol2D,
    tgt_mol: Mol2D,
    used_sigs: set,
    *,
    require_h: bool = True,
) -> dict[int, int] | None:
    """寻找把 tgt_mol 重原子映射到 ref_mol 重原子的同构映射，优先给出尚未使用过的电子态落点。"""
    r_heavy, r_adj, _, r_th, _ = _heavy_graph(ref_mol)
    t_heavy, t_adj, _, t_th, t_bo = _heavy_graph(tgt_mol)
    if len(r_heavy) != len(t_heavy) or not r_heavy:
        return None
    if len(t_bo) != sum(len(v) for v in r_adj.values()) // 2:
        return None

    def sig_key(mol: Mol2D, idx: int, adj: dict[int, set[int]], th: dict[int, int]) -> tuple[int, int, int]:
        return (mol.atoms[idx].z, len(adj[idx]), th[idx] if require_h else -1)

    if sorted(sig_key(ref_mol, i, r_adj, r_th) for i in r_heavy) != sorted(
        sig_key(tgt_mol, i, t_adj, t_th) for i in t_heavy
    ):
        return None

    cands: dict[int, list[int]] = {}
    for ti in t_heavy:
        tk = sig_key(tgt_mol, ti, t_adj, t_th)
        cands[ti] = [ri for ri in r_heavy if sig_key(ref_mol, ri, r_adj, r_th) == tk]
        if not cands[ti]:
            return None

    active = {
        ti for ti in t_heavy
        if tgt_mol.atoms[ti].charge != 0 or tgt_mol.atoms[ti].radical != 0
    }
    for (u, v), order in t_bo.items():
        if order != 1:
            active.add(u)
            active.add(v)

    order: list[int] = []
    remaining = set(t_heavy)
    placed_set: set[int] = set()
    while remaining:
        nxt = min(
            remaining,
            key=lambda ti: (
                0 if ti in active else 1,
                -sum(1 for nb in t_adj[ti] if nb in placed_set) if placed_set else 0,
                len(cands[ti]),
                -len(t_adj[ti]),
                ti,
            ),
        )
        order.append(nxt)
        remaining.remove(nxt)
        placed_set.add(nxt)

    for ti in t_heavy:
        ta = tgt_mol.atoms[ti]
        cands[ti].sort(
            key=lambda ri: (
                0 if (ta.atom_map > 0 and ref_mol.atoms[ri].atom_map == ta.atom_map) else 1,
                0 if math.hypot(ref_mol.atoms[ri].x - ta.x, ref_mol.atoms[ri].y - ta.y) < 0.5 else 1,
                0 if ri == ti else 1,
                ri,
            )
        )

    n = len(order)
    mapping: dict[int, int] = {}
    used_r: set[int] = set()
    first_valid: dict[int, int] | None = None
    best_unused: dict[int, int] | None = None
    best_unused_score: tuple[int, int, int] | None = None
    visited = [0]
    max_visits = 4000
    active_last_idx = max((idx for idx, ti in enumerate(order) if ti in active), default=-1)
    seen_active: set[tuple[tuple[int, int], ...]] = set()
    has_maps = any(tgt_mol.atoms[x].atom_map > 0 for x in t_heavy)

    def backtrack(idx: int) -> None:
        nonlocal first_valid, best_unused, best_unused_score
        if visited[0] >= max_visits:
            return
        visited[0] += 1
        if idx == n:
            sig = _active_electronic_sig(tgt_mol, mapping, t_bo)
            if first_valid is None:
                first_valid = dict(mapping)
            if sig not in used_sigs:
                am_matches = sum(
                    1
                    for ti, ri in mapping.items()
                    if tgt_mol.atoms[ti].atom_map > 0 and ref_mol.atoms[ri].atom_map == tgt_mol.atoms[ti].atom_map
                )
                pos_matches = sum(
                    1
                    for ti, ri in mapping.items()
                    if math.hypot(ref_mol.atoms[ri].x - tgt_mol.atoms[ti].x, ref_mol.atoms[ri].y - tgt_mol.atoms[ti].y)
                    < 0.5
                )
                idx_matches = sum(1 for ti, ri in mapping.items() if ti == ri)
                score = (am_matches, pos_matches, idx_matches)
                if best_unused is None or score > best_unused_score:
                    best_unused = dict(mapping)
                    best_unused_score = score
            return

        if best_unused is not None and idx > active_last_idx:
            return

        ti = order[idx]
        for ri in cands[ti]:
            if ri in used_r:
                continue
            if any(nb in mapping and mapping[nb] not in r_adj[ri] for nb in t_adj[ti]):
                continue
            mapping[ti] = ri
            used_r.add(ri)
            if idx == active_last_idx and active:
                partial_sig = _active_electronic_sig(tgt_mol, mapping, t_bo)
                if first_valid is not None and partial_sig in used_sigs:
                    mapping.pop(ti)
                    used_r.remove(ri)
                    continue
                akey = tuple((a, mapping[a]) for a in sorted(active))
                if akey in seen_active:
                    mapping.pop(ti)
                    used_r.remove(ri)
                    continue
                seen_active.add(akey)
            backtrack(idx + 1)
            mapping.pop(ti)
            used_r.remove(ri)
            if best_unused is not None and not has_maps and idx <= active_last_idx:
                return

    backtrack(0)
    return best_unused if best_unused is not None else first_valid


def _stereo_orientation_flipped(
    old_atoms: list[Atom2D],
    new_atoms: list[Atom2D],
    bonds: list[Bond2D],
    center_idx: int,
) -> bool:
    """判定手性中心周围 2D 邻居排列的手性绕向是否因对称映射而翻转。"""
    nbrs = [b.b if b.a == center_idx else b.a for b in bonds if b.a == center_idx or b.b == center_idx]
    if len(nbrs) < 2:
        return False
    oc = old_atoms[center_idx]
    nc = new_atoms[center_idx]
    for i in range(len(nbrs)):
        for j in range(i + 1, len(nbrs)):
            u, v = nbrs[i], nbrs[j]
            old_cross = (old_atoms[u].x - oc.x) * (old_atoms[v].y - oc.y) - (
                old_atoms[u].y - oc.y
            ) * (old_atoms[v].x - oc.x)
            new_cross = (new_atoms[u].x - nc.x) * (new_atoms[v].y - nc.y) - (
                new_atoms[u].y - nc.y
            ) * (new_atoms[v].x - nc.x)
            if abs(old_cross) > 1.0 and abs(new_cross) > 1.0:
                return (old_cross * new_cross) < -1e-6
    return False


def _apply_skeleton_map(ref_mol: Mol2D, tgt_mol: Mol2D, heavy_map: dict[int, int]) -> Mol2D:
    """将 tgt_mol 的重原子 2D 坐标对齐到 ref_mol，保留 tgt_mol 的键级/电荷/自由基及立体语义。"""
    _, _, r_exp_h, _, _ = _heavy_graph(ref_mol)
    r_lens = [
        math.hypot(ref_mol.atoms[b.a].x - ref_mol.atoms[b.b].x, ref_mol.atoms[b.a].y - ref_mol.atoms[b.b].y)
        for b in ref_mol.bonds
    ]
    mean_bl = (sum(r_lens) / len(r_lens)) if r_lens else 14.4

    new_atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=a.x,
            y=a.y,
            h=a.h,
            charge=a.charge,
            radical=a.radical,
            atom_map=a.atom_map,
        )
        for a in tgt_mol.atoms
    ]
    for ti, ri in heavy_map.items():
        new_atoms[ti].x = ref_mol.atoms[ri].x
        new_atoms[ti].y = ref_mol.atoms[ri].y

    # 显式氢（如有）尽量复用 ref_mol 对应重原子上的显式氢坐标，否则沿空旷方向外推
    used_ref_h: set[int] = set()
    temp_mol = Mol2D(new_atoms, list(tgt_mol.bonds))
    for b in tgt_mol.bonds:
        h_idx, heavy_idx = (
            (b.a, b.b)
            if tgt_mol.atoms[b.a].z == 1 and b.b in heavy_map
            else ((b.b, b.a) if tgt_mol.atoms[b.b].z == 1 and b.a in heavy_map else (None, None))
        )
        if h_idx is None or heavy_idx is None:
            continue
        ri = heavy_map[heavy_idx]
        cand_rhs = [rh for rh in r_exp_h.get(ri, ()) if rh not in used_ref_h]
        if cand_rhs:
            rh = cand_rhs[0]
            used_ref_h.add(rh)
            new_atoms[h_idx].x = ref_mol.atoms[rh].x
            new_atoms[h_idx].y = ref_mol.atoms[rh].y
        else:
            ux, uy = _open_direction(temp_mol, heavy_idx)
            new_atoms[h_idx].x = new_atoms[heavy_idx].x + ux * mean_bl
            new_atoms[h_idx].y = new_atoms[heavy_idx].y + uy * mean_bl

    flip_cache: dict[int, bool] = {}
    new_bonds: list[Bond2D] = []
    for b in tgt_mol.bonds:
        stereo = b.stereo
        if stereo in ("wedge", "hash"):
            flipped = flip_cache.get(b.a)
            if flipped is None:
                flipped = _stereo_orientation_flipped(tgt_mol.atoms, new_atoms, tgt_mol.bonds, b.a)
                flip_cache[b.a] = flipped
            if flipped:
                stereo = "hash" if stereo == "wedge" else "wedge"
        new_bonds.append(Bond2D(a=b.a, b=b.b, order=b.order, stereo=stereo, partial=b.partial))

    return Mol2D(
        atoms=new_atoms,
        bonds=new_bonds,
        name=tgt_mol.name,
        sub=tgt_mol.sub,
        formula=tgt_mol.formula,
    )


def align_resonance_units(units: list[Unit]) -> list[Unit]:
    """将同骨架共振贡献式对齐到首贡献式的重原子 2D 骨架，并自动对对称离域端基做落点差分。"""
    if len(units) < 2:
        return list(units)

    ref_idx: int | None = None
    for idx, u in enumerate(units):
        if not u.is_placeholder and u.mol.atoms and any(a.z > 1 for a in u.mol.atoms):
            ref_idx = idx
            break
    if ref_idx is None:
        return list(units)

    ref_mol = units[ref_idx].mol
    r_heavy, _, _, _, r_bo = _heavy_graph(ref_mol)
    used_sigs = {_active_electronic_sig(ref_mol, {i: i for i in r_heavy}, r_bo)}

    out: list[Unit] = []
    for idx, u in enumerate(units):
        if idx == ref_idx or u.is_placeholder or not u.mol.atoms:
            out.append(u)
            continue
        hmap = _find_skeleton_map(ref_mol, u.mol, used_sigs, require_h=True)
        if hmap is None:
            hmap = _find_skeleton_map(ref_mol, u.mol, used_sigs, require_h=False)
        if hmap is None:
            out.append(u)
            continue
        _, _, _, _, t_bo = _heavy_graph(u.mol)
        used_sigs.add(_active_electronic_sig(u.mol, hmap, t_bo))
        aligned_mol = _apply_skeleton_map(ref_mol, u.mol, hmap)
        out.append(
            Unit(
                mol=aligned_mol,
                smiles=u.smiles,
                source=u.source,
                formula=u.formula,
                mw=u.mw,
                warnings=list(u.warnings),
                is_placeholder=u.is_placeholder,
                query=u.query,
            )
        )
    return out


def snap_origin_y_away_from_page_break(
    origin_y: float,
    block_h: float,
    page_h: float,
    margin: float = MARGIN,
) -> float:
    """若整体高度可放入单页却骑跨分页虚线 k * page_h，则顺延至下一页顶部安全区。"""
    if page_h <= 2.0 * margin or block_h <= 0.0 or block_h > page_h - 2.0 * margin:
        return origin_y
    page_idx = max(0, int(math.floor(origin_y / page_h)))
    y = max(origin_y, page_idx * page_h + margin)
    boundary_y = (page_idx + 1) * page_h
    if y + block_h > boundary_y - margin:
        return boundary_y + margin
    return y


def plan_mechanism_layout(
    scheme: MechanismScheme,
    *,
    page_w: float = 540.0,
    page_h: float = 720.0,
    origin_y: float = 36.0,
    style: str | StylePreset | None = None,
    font_size: float = 10.0,
    native_labels: bool = True,
    doc_bond_length: float | None = None,
    snap_page_break: bool = True,
    start_id: int = 400,
) -> MechanismLayoutResult:
    """规划线性或分支多步基元机理排版并生成单顶层 <group> full_cdxml。"""
    if not scheme.stages:
        raise ValueError("机理图至少需要包含 1 个阶段")

    preset = style if isinstance(style, StylePreset) else get_style(style)
    fs = font_size
    cfs = max(6.0, fs - 1.0)
    ids = itertools.count(max(400, int(start_id)))
    warnings: list[str] = []

    raw_ordered, mode = _order_stages_and_mode(scheme)
    ordered_stages: list[MechStageSpec] = []
    for st in raw_ordered:
        if normalize_mech_stage_kind(st.kind) == "resonance" and len(st.units) >= 2:
            ordered_stages.append(
                MechStageSpec(
                    id=st.id,
                    kind=st.kind,
                    units=align_resonance_units(st.units),
                    label=st.label,
                    sublabel=st.sublabel,
                    annotations=st.annotations,
                    curved_arrows=st.curved_arrows,
                    bracket_charge=st.bracket_charge,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                )
            )
        else:
            ordered_stages.append(st)
    bl_ratio = 1.0
    if doc_bond_length is not None and doc_bond_length > 0.1 and preset.bond_length > 0.1:
        bl_ratio = max(0.5, min(2.0, preset.bond_length / doc_bond_length))
    inv_scale = bl_ratio

    metrics_map: dict[str, _StageMetrics] = {
        st.id: _measure_stage(st, fs, native_labels=native_labels, inv_scale=inv_scale) for st in ordered_stages
    }

    arrow_specs_map: dict[tuple[str, str], tuple[MechArrowSpec, _ArrowSpec]] = {}
    base_ar_len = min(scheme.arrow_len, 50.0) if mode == "branched" else scheme.arrow_len
    ar_margin = 16.0 if mode == "branched" else 20.0
    min_ar_len = 46.0
    for ar in scheme.arrows:
        aspec = _prepare_arrow_conditions(
            ar.reagents_above,
            ar.conditions_below,
            ar.yield_text,
            normalize_arrow_type(ar.arrow_type),
            fs,
            base_ar_len,
            max_cond_width=110.0,
            arrow_margin=ar_margin,
            min_arrow_len=min_ar_len,
        )
        arrow_specs_map[(ar.from_stage, ar.to_stage)] = (ar, aspec)

    stage_centers: dict[str, tuple[float, float]] = {}
    arrow_pad = 8.0
    gap = max(8.0, scheme.gap)
    usable_w = max(240.0, (page_w - 2.0 * MARGIN) * bl_ratio)

    if mode == "linear":
        # 将 stages 与相邻箭头切分为自动折行（折行行首保留入箭头）
        rows: list[list[str]] = []
        row_lead_arrow: list[_ArrowSpec | None] = []
        cur_row: list[str] = []
        cur_w = 0.0
        for idx, st in enumerate(ordered_stages):
            sm = metrics_map[st.id]
            in_ar = arrow_specs_map.get((ordered_stages[idx - 1].id, st.id)) if idx > 0 else None
            in_aspec = in_ar[1] if in_ar is not None else None
            ar_w = (in_aspec.eff_arrow_len + 2.0 * arrow_pad) if in_aspec is not None else (
                (scheme.arrow_len + 2.0 * arrow_pad) if idx > 0 else 0.0
            )
            add_w = sm.width if not cur_row else (ar_w + sm.width)
            if cur_row and (cur_w + add_w > usable_w):
                rows.append(cur_row)
                cur_row = [st.id]
                lead_aspec = in_aspec
                row_lead_arrow.append(lead_aspec)
                cur_w = (lead_aspec.eff_arrow_len + arrow_pad if lead_aspec is not None else 0.0) + sm.width
            else:
                if not cur_row:
                    row_lead_arrow.append(None)
                cur_row.append(st.id)
                cur_w += add_w
        if cur_row:
            rows.append(cur_row)

        row_widths: list[float] = []
        row_tops: list[float] = []
        row_bots: list[float] = []
        for r_idx, row in enumerate(rows):
            rw = 0.0
            rt = 0.0
            rb = 0.0
            lead_aspec = row_lead_arrow[r_idx] if r_idx < len(row_lead_arrow) else None
            if lead_aspec is not None:
                rw += lead_aspec.eff_arrow_len + arrow_pad
                rt = max(rt, lead_aspec.top_req)
                rb = max(rb, lead_aspec.bottom_req)
            for pos, sid in enumerate(row):
                sm = metrics_map[sid]
                rw += sm.width
                rt = max(rt, sm.top_span)
                rb = max(rb, sm.bot_span)
                if pos < len(row) - 1:
                    nxt = row[pos + 1]
                    ar_pair = arrow_specs_map.get((sid, nxt))
                    aspec = ar_pair[1] if ar_pair else _prepare_arrow_conditions(
                        [], [], "", "single", fs, scheme.arrow_len
                    )
                    rw += aspec.eff_arrow_len + 2.0 * arrow_pad
                    rt = max(rt, aspec.top_req)
                    rb = max(rb, aspec.bottom_req)
            row_widths.append(rw)
            row_tops.append(rt)
            row_bots.append(rb)

        title_h = (fs + 16.0) if scheme.title else 0.0
        max_rw = max(row_widths)
        block_x = max(MARGIN, (page_w - max_rw) / 2.0)
        cur_y = origin_y + title_h

        for r_idx, row in enumerate(rows):
            yc = cur_y + row_tops[r_idx]
            lead_aspec = row_lead_arrow[r_idx] if r_idx < len(row_lead_arrow) else None
            cur_x = block_x + (lead_aspec.eff_arrow_len + arrow_pad if lead_aspec is not None else 0.0)
            for pos, sid in enumerate(row):
                sm = metrics_map[sid]
                stage_centers[sid] = (cur_x + sm.width / 2.0, yc)
                cur_x += sm.width
                if pos < len(row) - 1:
                    nxt = row[pos + 1]
                    ar_pair = arrow_specs_map.get((sid, nxt))
                    alen = ar_pair[1].eff_arrow_len if ar_pair else scheme.arrow_len
                    cur_x += alen + 2.0 * arrow_pad
            cur_y = yc + row_bots[r_idx] + 24.0
    else:
        col_map = _assign_columns(ordered_stages, scheme.arrows)
        lane_map = _assign_lanes(ordered_stages, scheme.arrows, col_map)
        max_col = max(col_map.values(), default=0)

        col_widths: dict[int, float] = {}
        for c in range(max_col + 1):
            c_stages = [st.id for st in ordered_stages if col_map[st.id] == c]
            col_widths[c] = max((metrics_map[sid].width for sid in c_stages), default=44.0)

        inter_gaps: dict[int, float] = {}
        for c in range(max_col):
            max_ar = min(scheme.arrow_len, 54.0)
            for ar, aspec in arrow_specs_map.values():
                if col_map.get(ar.from_stage, 0) <= c < col_map.get(ar.to_stage, 0):
                    max_ar = max(max_ar, aspec.eff_arrow_len)
            inter_gaps[c] = max_ar + 2.0 * arrow_pad

        total_w = sum(col_widths.values()) + sum(inter_gaps.values())
        start_x = max(MARGIN, (page_w - total_w) / 2.0)
        col_x: dict[int, float] = {}
        cx_acc = start_x
        for c in range(max_col + 1):
            col_x[c] = cx_acc
            cx_acc += col_widths[c] + inter_gaps.get(c, 0.0)

        distinct_lanes = sorted(set(lane_map.values()))
        lane_top: dict[float, float] = {}
        lane_bot: dict[float, float] = {}
        for ln in distinct_lanes:
            ln_stages = [st.id for st in ordered_stages if lane_map[st.id] == ln]
            lane_top[ln] = max((metrics_map[sid].top_span for sid in ln_stages), default=28.0)
            lane_bot[ln] = max((metrics_map[sid].bot_span for sid in ln_stages), default=28.0)

        title_h = (fs + 16.0) if scheme.title else 0.0
        lane_gap = 20.0
        lane_yc: dict[float, float] = {}
        for i, ln in enumerate(distinct_lanes):
            if i == 0:
                lane_yc[ln] = origin_y + title_h + lane_top[ln]
            else:
                prev_ln = distinct_lanes[i - 1]
                lane_yc[ln] = lane_yc[prev_ln] + lane_bot[prev_ln] + lane_gap + lane_top[ln]

        for st in ordered_stages:
            c = col_map[st.id]
            ln = lane_map[st.id]
            stage_centers[st.id] = (col_x[c] + col_widths[c] / 2.0, lane_yc[ln])

    # 渲染阶段、箭头与标题
    body_parts: list[str] = []
    stage_boxes: dict[str, Rect] = {}
    atom_coords: dict[str, dict[int, tuple[float, float]]] = {}
    drawn_units: list[Unit] = []
    overall_rect: Rect | None = None

    # 同一水平行所有阶段共用统一的底部标题基线，防止反应物/TS/产物或 Br2/2Br• 标注上下错位
    row_struct_bottom: dict[float, float] = {}
    for st in ordered_stages:
        _, syc = stage_centers[st.id]
        rk = round(syc, 1)
        st_bot = syc + metrics_map[st.id].bot_base
        if rk not in row_struct_bottom or st_bot > row_struct_bottom[rk]:
            row_struct_bottom[rk] = st_bot

    for st in ordered_stages:
        for u in st.units:
            if not u.is_placeholder and u.mol.atoms:
                drawn_units.append(u)
        scx, syc = stage_centers[st.id]
        rk = round(syc, 1)
        row_cap_y = row_struct_bottom[rk] + 8.5 + fs
        st_xml, st_rect, st_amap, st_warns = _emit_stage_ex(
            metrics_map[st.id],
            scx,
            syc,
            ids,
            fs,
            native_labels,
            inv_scale=inv_scale,
            forced_caption_y=row_cap_y,
        )
        body_parts.append(st_xml)
        warnings.extend(st_warns)
        stage_boxes[st.id] = st_rect
        atom_coords[st.id] = st_amap
        overall_rect = st_rect if overall_rect is None else overall_rect.union(st_rect)

    # 渲染箭头（跳过线性折行跨行的不可达直接连线时仍给出清晰折行指示或仅连同行/相邻步）
    for ar in scheme.arrows:
        if ar.from_stage not in stage_boxes or ar.to_stage not in stage_boxes:
            continue
        b_from = stage_boxes[ar.from_stage]
        b_to = stage_boxes[ar.to_stage]
        _, sy_from = stage_centers[ar.from_stage]
        _, sy_to = stage_centers[ar.to_stage]
        _, aspec = arrow_specs_map[(ar.from_stage, ar.to_stage)]

        if mode == "linear" and (sy_to > sy_from + 4.0 or b_to.left < b_from.right):
            # 折行换行处：将入箭头放在新行左侧并指向下一阶段，保持画布宽度不外溢
            ax1 = b_to.left - arrow_pad
            ax0 = ax1 - aspec.eff_arrow_len
            ay0 = ay1 = sy_to
        else:
            ax0 = b_from.right + arrow_pad
            ax1 = max(ax0 + 28.0, b_to.left - arrow_pad)
            ay0 = sy_from
            ay1 = sy_to

        ar_xmls, ar_rect = _emit_arrow_with_conditions(ax0, ay0, ax1, ay1, aspec, ids, cfs)
        body_parts.extend(ar_xmls)
        overall_rect = ar_rect if overall_rect is None else overall_rect.union(ar_rect)

    assert overall_rect is not None
    if scheme.title:
        title_cx = overall_rect.cx
        title_y = origin_y + fs + 2.0
        title_xml = _rich_text_el(
            next(ids),
            title_cx,
            title_y,
            scheme.title,
            fs + 2.0,
            base_face=1,
            formulas=True,
            italics=True,
            formula_mode="explicit",
        )
        body_parts.insert(0, title_xml)
        tw = max(40.0, text_width(scheme.title, fs + 2.0))
        overall_rect = overall_rect.union(
            Rect(title_cx - tw / 2.0, title_y - (fs + 2.0), title_cx + tw / 2.0, title_y + 3.0)
        )

    # 强制左边界 >= MARGIN，且整块不骑跨分页虚线
    shift_dx = (MARGIN - overall_rect.left) if overall_rect.left < MARGIN else 0.0
    shift_dy = 0.0
    if snap_page_break:
        snapped_top = snap_origin_y_away_from_page_break(overall_rect.top, overall_rect.height, page_h, MARGIN)
        if snapped_top > overall_rect.top + 0.5:
            shift_dy = snapped_top - overall_rect.top
    if abs(shift_dx) > 1e-6 or abs(shift_dy) > 1e-6:
        import xml.etree.ElementTree as ET
        from .style_apply import _shift_element

        wrapper = ET.fromstring(f'<root>{"".join(body_parts)}</root>')
        for ch in wrapper:
            _shift_element(ch, shift_dx, shift_dy)
        body_parts = [ET.tostring(ch, encoding="unicode") for ch in wrapper]
        overall_rect = overall_rect.moved(shift_dx, shift_dy)
        stage_boxes = {k: v.moved(shift_dx, shift_dy) for k, v in stage_boxes.items()}
        atom_coords = {
            k: {mk: (xy[0] + shift_dx, xy[1] + shift_dy) for mk, xy in mp.items()}
            for k, mp in atom_coords.items()
        }

    block_xml = (
        f'<group id="{next(ids)}" BoundingBox="{_fmt(overall_rect.left)} {_fmt(overall_rect.top)} '
        f'{_fmt(overall_rect.right)} {_fmt(overall_rect.bottom)}">'
        f'{"".join(body_parts)}'
        f'{_mech_tag(next(ids), "block")}'
        f"</group>"
    )
    wrap_w = overall_rect.right + MARGIN
    if bl_ratio > 1.0:
        # 跨 BondLength 粘贴到更紧凑目标文档时（如 RSC 18.0 -> ACS 14.4），粘贴后会按 1/bl_ratio 等比缩小
        wrap_w = max(overall_rect.right, (overall_rect.left + overall_rect.width / bl_ratio) + MARGIN)
    full_cdxml = _wrap_cdxml(
        block_xml,
        preset,
        wrap_w,
        overall_rect.bottom + MARGIN,
        ids,
        page_w=page_w,
        page_h=page_h,
        pad=0.0,
    )
    return MechanismLayoutResult(
        cdxml=full_cdxml,
        rect=overall_rect,
        stage_boxes=stage_boxes,
        atom_coords=atom_coords,
        drawn_units=drawn_units,
        layout_mode=mode,
        warnings=warnings,
    )
