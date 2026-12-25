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
import re
from typing import Any
from xml.sax.saxutils import escape

from .cdxml import (
    _cdxml_atom_label_text,
    _custom_label_just,
    _fmt,
    _needs_nickname_wrapper,
    _nickname_inner_fragment_xml,
    _rich_text_el,
    _text_el,
    _wrap_width,
)
from .chem2d import expand_starved_labeled_bonds, match_mechanism_endpoint
from .coord_templates import COORD_TAG_NAME
from .geom.metrics import FACE_FORMULA, measure_run_width, measure_runs, text_bbox_from_baseline
from .geom.primitives import (
    arc_bbox as _prim_arc_bbox,
    point_to_segment_dist as _prim_point_to_seg_dist,
    segments_intersect as _prim_segments_intersect,
)
from .ir import (
    normalize_arrow_type,
    normalize_charge_style,
    normalize_curved_arrow_head,
    normalize_curved_arrow_side,
    normalize_mech_layout,
    normalize_mech_stage_kind,
)
from .labels import H_FIRST_WHEN_ISOLATED, compute_labels, isolated_atom_formula, needs_label
from .model import Atom2D, Bond2D, Mol2D, Rect, bond_display_attr, bond_xml_order_display
from .prepare import Unit
from .reactions import (
    _ArrowSpec,
    _condition_text_el,
    _format_chem_label,
    _prepare_arrow_conditions,
)
from .richtext import FACE_PLAIN, mech_symbol_runs, rich_runs, rich_runs_detailed, runs_to_cdxml
from .selfcheck import _SYMBOLS
from .styles import AESTHETIC_DEFAULTS, StylePreset, get_style
from .tidy import text_width
from .xml_emit.arrows import build_curved_arrow_xml, build_straight_arrow_xml
from .xml_emit.doc import CJK_FONT_ID, FONT_ID, GREEK_FONT_ID, wrap_cdxml_document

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
    coord_template: str = ""
    template_params: dict[str, Any] = field(default_factory=dict)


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
    charge_style: str = ""
    expand_walden_3d: bool = False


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


def _coord_tag(tid: int, value: str) -> str:
    return (
        f'<objecttag id="{tid}" TagType="String" Visible="no" Persistent="yes" '
        f'Name="{COORD_TAG_NAME}" Value="{escape(value)}"/>'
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
    inner = runs_to_cdxml(
        runs,
        FONT_ID,
        fs,
        greek_font_id=GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
    )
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


def _formula_text_width(text: str, fs: float) -> float:
    """基于 chemchat.geom.metrics 计算原子公式标签的精确排版宽度（pt，支持 CJK/下标/窄字母）。"""
    if not text:
        return 0.0
    return measure_run_width(text, font_name="Arial", font_size=fs, face=FACE_FORMULA)


def _dist_to_rect(x: float, y: float, r: Rect) -> float:
    dx = max(r.left - x, 0.0, x - r.right)
    dy = max(r.top - y, 0.0, y - r.bottom)
    return math.hypot(dx, dy)


def _charge_sign_str(charge: int) -> str:
    if not charge:
        return ""
    mag = str(abs(charge)) if abs(charge) > 1 else ""
    return mag + ("+" if charge > 0 else "\u2212")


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
    charge_style: str = "superscript",
    eff_charge: int | None = None,
) -> Rect | None:
    if has_cov_nbr is None:
        has_cov_nbr = has_nbr
    q = a.charge if eff_charge is None else eff_charge
    custom_lbl = (getattr(a, "label", "") or "").strip()
    if custom_lbl:
        just = label_info[1] if label_info is not None else "Center"
        h = fs * 0.95
        half = fs * 0.36
        pad_r = fs * 0.06
        chg_w = (fs * 0.42 * len(_charge_sign_str(q))) if (abs(q) >= 2) else 0.0
        w = max(fs * 0.65, _formula_text_width(custom_lbl, fs)) + chg_w
        sub_drop = fs * 0.16 if any(ch.isdigit() for ch in custom_lbl) else 0.0
        if just == "Right":
            return Rect(ax + half - w - pad_r, ay - h * 0.55, ax + half, ay + h * 0.45 + sub_drop)
        if just == "Center":
            return Rect(ax - w / 2.0, ay - h * 0.55, ax + w / 2.0, ay + h * 0.45 + sub_drop)
        return Rect(ax - half, ay - h * 0.55, ax - half + w + pad_r, ay + h * 0.45 + sub_drop)
    if not force_label:
        if not needs_label(a, has_nbr):
            return None
        if a.z == 6 and has_nbr and a.charge != 0:
            # 已成键带电荷裸碳（如 t-Bu+、Et+）不渲染文字标签，返回 None 避免电荷外推过远
            return None
    sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
    h = fs * 0.95
    half = fs * 0.36
    pad_r = fs * 0.06
    add_sup = bool(abs(q) >= 2)
    chg_w = (fs * 0.42 * len(_charge_sign_str(q))) if add_sup else 0.0
    if native_labels and not has_nbr and not force_label:
        # 孤立多字符原子（如 H3O+、H2O、HO-、NH2-、Br-、CH3•）按左对齐横向展开，O/S/卤素恒为 H 在前
        txt = isolated_atom_formula(a.z, sym, a.h)
        w = max(fs * 0.65, _formula_text_width(txt, fs)) + chg_w
        sub_drop = fs * 0.16 if any(ch.isdigit() for ch in txt) else 0.0
        return Rect(ax - half, ay - h * 0.55, ax - half + w + pad_r, ay + h * 0.45 + sub_drop)

    if label_info is not None:
        text, just, _ = label_info
    else:
        text = isolated_atom_formula(a.z, sym, a.h) if not has_nbr else (f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym))
        just = "Left"

    # 无任何 XML <b> 键的孤立原子按 Left 对齐渲染
    if not has_nbr:
        just = "Left"

    w = max(fs * 0.65, _formula_text_width(text, fs)) + chg_w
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
        w = _formula_text_width(text, fs)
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
    pad: float = 3.0,
    min_dash: float = 11.0,
    bare_exit: float = 1.2,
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
        req_dist = e_a + e_b + 2.0 * pad + min_dash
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
    """确定机理阶段的排版模式（linear/branched/gallery）与发射顺序。"""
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
    if mode == "gallery":
        return list(scheme.stages), "gallery"
    all_coord_stages = len(scheme.stages) >= 2 and all(
        bool(st.coord_template)
        or any(bool(getattr(u.mol, "coord_tag", "")) for u in st.units)
        for st in scheme.stages
    )
    if not scheme.arrows and all_coord_stages:
        return list(scheme.stages), "gallery"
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
    *,
    occupied_dirs: list[tuple[float, float]] | tuple[tuple[float, float], ...] = (),
) -> list[tuple[float, float]]:
    """为同一原子的叠加原语分配外推方向（联合避开已占用的弯箭头象限、邻键与非成键原子）。"""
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
        for oux, ouy in occupied_dirs:
            dot = vx * oux + vy * ouy
            if dot > 0.72:
                pen += 280.0 + (dot - 0.72) * 300.0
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

    charge_syms = {"plus_circle", "minus_circle", "plus_bare", "minus_bare", "multi_charge", "radical"}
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
        explicit_dirs = [_open_direction(mol, idx, ph) for _, ph in ovs if ph != "auto"] + list(occupied_dirs)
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
    is_closed_shell_ts: bool = False,
    has_bracket_charge: bool = False,
    show_formal_charges: bool,
    show_radicals: bool,
    extra_annotations: list[MechAnnotationSpec],
    charge_style: str = "superscript",
) -> tuple[dict[int, list[tuple[str, str]]], list[MechAnnotationSpec], set[int], set[int]]:
    """汇总某物种每个原子上的原语标注 [(symbol_kind, pos_hint), ...]，严格遵守全局电荷样式与 IUPAC GR5-01。"""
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
    suppressed_radical_atoms: set[int] = set()
    if is_ts:
        ts_has_delta = any(
            sym in ("delta_plus", "delta_minus")
            for ovs in per_atom.values()
            for sym, _ in ovs
        )
        ts_has_ionic = has_bracket_charge or any(a.charge != 0 for a in mol.atoms)
        if is_closed_shell_ts or ts_has_delta or ts_has_ionic:
            # 闭壳层/离子型过渡态部分键端点严禁自动发射虚假自由基电子点（<graphic SymbolType="Electron"> / Radical）
            suppressed_radical_atoms.update(partial_atom_idxs)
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

    has_nbrs = [False] * len(mol.atoms)
    has_cov_nbrs = [False] * len(mol.atoms)
    for b in mol.bonds:
        has_nbrs[b.a] = has_nbrs[b.b] = True
        if not b.partial:
            has_cov_nbrs[b.a] = has_cov_nbrs[b.b] = True

    # 非过渡态孤立正式离子（如 HO-、Br-，|q|>=1 且无共价键）严禁附加冗余 δ-/δ+ 局部偶极标注
    if not is_ts:
        for idx, a in enumerate(mol.atoms):
            if abs(a.charge) >= 1 and not has_cov_nbrs[idx] and idx in per_atom:
                filtered_d = [
                    (sym, pos) for sym, pos in per_atom[idx] if sym not in ("delta_minus", "delta_plus")
                ]
                if filtered_d:
                    per_atom[idx] = filtered_d
                else:
                    per_atom.pop(idx, None)
        if len(mol.atoms) == 1 and abs(mol.atoms[0].charge) >= 1 and not has_cov_nbrs[0]:
            unmapped = [an for an in unmapped if an.symbol not in ("delta_minus", "delta_plus")]

    eff_cs = normalize_charge_style(charge_style) or "superscript"
    for idx, a in enumerate(mol.atoms):
        # 严格禁止同一文档混排 ⊕/⊖ 与裸上标电荷，同时落实 IUPAC GR5-01（|q|>=2 永不画圆圈）
        if idx in per_atom and (eff_cs == "superscript" or abs(a.charge) >= 2):
            filtered = [
                (sym, pos)
                for sym, pos in per_atom[idx]
                if not (sym in ("plus_circle", "minus_circle") and (eff_cs == "superscript" or abs(a.charge) >= 2))
            ]
            if filtered:
                per_atom[idx] = filtered
            else:
                per_atom.pop(idx, None)

        existing = {sym for sym, _ in per_atom.get(idx, ())}
        if show_formal_charges and a.charge != 0 and idx not in suppressed_charge_atoms:
            if eff_cs == "circled" and abs(a.charge) == 1:
                csym = "plus_circle" if a.charge > 0 else "minus_circle"
                if csym not in existing:
                    per_atom.setdefault(idx, []).append((csym, "auto"))
            elif abs(a.charge) == 1:
                # 统一使用 ChemDraw 原生无圈 <graphic SymbolType="Plus"/"Minus"><represent attribute="Charge"/></graphic>：
                # 零 "ChemDraw can't interpret this label." 警告、真减号字形、零圆圈混排、同行电荷高度差 <= 0.5pt
                csym = "plus_bare" if a.charge > 0 else "minus_bare"
                if csym not in existing:
                    per_atom.setdefault(idx, []).append((csym, "auto"))
            elif a.z == 6 and has_nbrs[idx] and not (getattr(a, "label", "") or "").strip():
                # 多电荷裸碳离子（|q|>=2）：裸上标文本（GR5-01 严禁圆圈）
                if "multi_charge" not in existing:
                    per_atom.setdefault(idx, []).append(("multi_charge", "auto"))
        if show_radicals and a.radical > 0 and idx not in suppressed_radical_atoms:
            if "radical" not in existing:
                per_atom.setdefault(idx, []).append(("radical", "auto"))

    return per_atom, unmapped, suppressed_charge_atoms, suppressed_radical_atoms


def _scale_pt(pt: tuple[float, float], ox: float, oy: float, scale: float) -> tuple[float, float]:
    return (ox + (pt[0] - ox) * scale, oy + (pt[1] - oy) * scale)


def _scale_rect(r: Rect, ox: float, oy: float, scale: float) -> Rect:
    return Rect(
        ox + (r.left - ox) * scale,
        oy + (r.top - oy) * scale,
        ox + (r.right - ox) * scale,
        oy + (r.bottom - oy) * scale,
    )


def _clone_scaled_mol(mol: Mol2D, scale: float) -> Mol2D:
    """Return a non-mutating coordinate-scaled copy of `mol` for boundary bond-length normalization."""
    if abs(scale - 1.0) <= 1e-4 or not mol.atoms:
        return mol
    cx = sum(a.x for a in mol.atoms) / len(mol.atoms)
    cy = sum(a.y for a in mol.atoms) / len(mol.atoms)
    atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=cx + (a.x - cx) * scale,
            y=cy + (a.y - cy) * scale,
            h=a.h,
            charge=a.charge,
            radical=a.radical,
            atom_map=a.atom_map,
            isotope=getattr(a, "isotope", 0),
            color=getattr(a, "color", None),
            label=getattr(a, "label", ""),
            ignore_warnings=getattr(a, "ignore_warnings", False),
        )
        for a in mol.atoms
    ]
    extra_lbls = [
        (cx + (lx - cx) * scale, cy + (ly - cy) * scale, lt, lf, lr)
        for lx, ly, lt, lf, lr in (getattr(mol, "extra_labels", []) or [])
    ]
    return Mol2D(
        atoms,
        list(mol.bonds),
        name=mol.name,
        sub=mol.sub,
        formula=mol.formula,
        coord_tag=getattr(mol, "coord_tag", ""),
        extra_labels=extra_lbls,
        bracket_charge=getattr(mol, "bracket_charge", ""),
    )


def _clone_scaled_unit(u: Unit, scale: float) -> Unit:
    if abs(scale - 1.0) <= 1e-4 or u.is_placeholder or not u.mol.atoms:
        return u
    return Unit(
        mol=_clone_scaled_mol(u.mol, scale),
        smiles=u.smiles,
        source=u.source,
        formula=u.formula,
        mw=u.mw,
        warnings=list(u.warnings),
        is_placeholder=u.is_placeholder,
        query=u.query,
    )


@dataclass
class _PlacedUnitGeom:
    """已落位物种的几何元数据（供弯箭头端点定位与碰撞避障使用，支持纯几何平移）。"""

    species_index: int
    mol: Mol2D
    atom_label_boxes: dict[int, Rect | None]
    overlay_boxes: list[Rect]
    bbox: Rect
    is_placeholder: bool = False
    overlay_owners: list[tuple[Rect, tuple[int, int] | None]] = field(default_factory=list)
    ho_left_atoms: set[int] = field(default_factory=set)
    charge_sym_centers: dict[int, tuple[float, float]] = field(default_factory=dict)

    def shift(self, dx: float, dy: float) -> None:
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return
        for a in self.mol.atoms:
            a.x += dx
            a.y += dy
        self.atom_label_boxes = {
            k: (v.moved(dx, dy) if v is not None else None) for k, v in self.atom_label_boxes.items()
        }
        self.overlay_boxes = [r.moved(dx, dy) for r in self.overlay_boxes]
        self.overlay_owners = [(r.moved(dx, dy), own) for r, own in self.overlay_owners]
        self.bbox = self.bbox.moved(dx, dy)
        self.charge_sym_centers = {
            k: (xy[0] + dx, xy[1] + dy) for k, xy in self.charge_sym_centers.items()
        }


# ------------------------------------------------------------ 纯几何 SceneGraph 原语节点（两阶段解耦）

@dataclass
class _AtomNodeScene:
    atom_idx: int
    x: float
    y: float
    z: int
    h: int
    radical: int
    atom_map: int
    eff_charge: int
    include_element: bool
    include_charge: bool
    ignore_warnings: bool
    include_num_hydrogens: bool
    node_tag_values: list[str]
    explicit_label_text: str | None
    explicit_label_just: str
    explicit_label_show_charge: bool
    fs: float
    isotope: int = 0
    use_nickname_wrapper: bool = False
    nick_nbr_xy: tuple[float, float] | None = None

    def shift(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy
        if self.nick_nbr_xy is not None:
            self.nick_nbr_xy = (self.nick_nbr_xy[0] + dx, self.nick_nbr_xy[1] + dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.x, self.y = _scale_pt((self.x, self.y), ox, oy, scale)
        if self.nick_nbr_xy is not None:
            self.nick_nbr_xy = _scale_pt(self.nick_nbr_xy, ox, oy, scale)

    def emit_xml(self, ids, atom_id: int) -> str:
        attrs = f'id="{atom_id}" p="{_fmt(self.x)} {_fmt(self.y)}"'
        if self.use_nickname_wrapper:
            attrs += ' NodeType="Nickname"'
        elif self.include_element:
            attrs += f' Element="{self.z}"'
        if self.include_charge:
            attrs += f' Charge="{self.eff_charge}"'
        if self.isotope > 0:
            attrs += f' Isotope="{self.isotope}"'
        if self.radical > 0:
            rad_name = "Triplet" if self.radical >= 2 else "Doublet"
            attrs += f' Radical="{rad_name}"'
        if self.ignore_warnings:
            attrs += ' IgnoreWarnings="yes"'

        node_tags = "".join(_mech_tag(next(ids), tv) for tv in self.node_tag_values)
        if self.explicit_label_text is not None:
            eff_just = self.explicit_label_just
            emit_text = _cdxml_atom_label_text(self.explicit_label_text, eff_just)
            t_attrs = attrs if self.use_nickname_wrapper else (attrs + f' NumHydrogens="{self.h}"')
            runs_xml = f'<s font="{FONT_ID}" size="{self.fs}" face="96">{escape(emit_text)}</s>'
            if self.explicit_label_show_charge and self.eff_charge:
                sign = _charge_sign_str(self.eff_charge)
                runs_xml += f'<s font="{FONT_ID}" size="{self.fs}" face="64">{sign}</s>'
            half = self.fs * 0.36
            t_pdx = half if eff_just == "Right" else (0.0 if eff_just == "Center" else -half)
            nick_frag = ""
            if self.use_nickname_wrapper:
                nb_x, nb_y = self.nick_nbr_xy if self.nick_nbr_xy is not None else (self.x + 14.4, self.y)
                nick_frag = _nickname_inner_fragment_xml(ids, self.x, self.y, nb_x, nb_y)
            return (
                f'<n {t_attrs}>{nick_frag}<t id="{next(ids)}" p="{_fmt(self.x + t_pdx)} {_fmt(self.y + self.fs * 0.36)}" '
                f'Justification="{eff_just}" LabelJustification="{eff_just}" LabelAlignment="{eff_just}">{runs_xml}</t>{node_tags}</n>'
            )

        if self.include_num_hydrogens:
            attrs += f' NumHydrogens="{self.h}"'
        if node_tags:
            return f"<n {attrs}>{node_tags}</n>"
        return f"<n {attrs}/>"


@dataclass
class _SymbolGraphicScene:
    cx: float
    cy: float
    symbol_type: str
    radius: float
    attr: str
    target_atom_idx: int
    tag_value: str

    def shift(self, dx: float, dy: float) -> None:
        self.cx += dx
        self.cy += dy

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.cx, self.cy = _scale_pt((self.cx, self.cy), ox, oy, scale)

    def emit_xml(self, ids, atom_id_map: dict[int, int]) -> str:
        return _symbol_graphic_el(
            next(ids),
            self.cx,
            self.cy,
            self.symbol_type,
            self.radius,
            self.attr,
            atom_id_map[self.target_atom_idx],
            ids,
            tag_value=self.tag_value,
        )


@dataclass
class _FragmentSceneItem:
    atoms: list[_AtomNodeScene]
    covalent_bonds: list[Bond2D]
    frag_graphics: list[_SymbolGraphicScene]
    frag_bbox: Rect
    frag_tag_value: str | None
    atom_map_coords: dict[int, tuple[float, float]]
    partial_bonds: list[Bond2D] = field(default_factory=list)
    coord_tag: str = ""

    def shift(self, dx: float, dy: float) -> None:
        for a in self.atoms:
            a.shift(dx, dy)
        for fg in self.frag_graphics:
            fg.shift(dx, dy)
        self.frag_bbox = self.frag_bbox.moved(dx, dy)
        self.atom_map_coords = {
            mk: (xy[0] + dx, xy[1] + dy) for mk, xy in self.atom_map_coords.items()
        }

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        for a in self.atoms:
            a.scale_around(ox, oy, scale)
        for fg in self.frag_graphics:
            fg.scale_around(ox, oy, scale)
        self.frag_bbox = _scale_rect(self.frag_bbox, ox, oy, scale)
        self.atom_map_coords = {
            mk: _scale_pt(xy, ox, oy, scale) for mk, xy in self.atom_map_coords.items()
        }

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        frag_tag = _mech_tag(next(ids), self.frag_tag_value) if self.frag_tag_value else ""
        ctag_xml = _coord_tag(next(ids), self.coord_tag) if self.coord_tag else ""
        parts = [
            f'<fragment id="{next(ids)}" BoundingBox="{_fmt(self.frag_bbox.left)} {_fmt(self.frag_bbox.top)} '
            f'{_fmt(self.frag_bbox.right)} {_fmt(self.frag_bbox.bottom)}">'
        ]
        atom_id: dict[int, int] = {}
        for a in self.atoms:
            aid = next(ids)
            atom_id[a.atom_idx] = aid
            parts.append(a.emit_xml(ids, aid))
        for b in self.covalent_bonds:
            ord_val, disp_val = bond_xml_order_display(b)
            disp = f' Display="{disp_val}"' if disp_val else ""
            if self.coord_tag and (ord_val == "dative" or disp_val in ("Dash", "Bold", "Wavy", "WedgeBegin", "WedgedHashBegin")):
                parts.append(
                    f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{ord_val}"{disp}>'
                    f'{_coord_tag(next(ids), self.coord_tag)}</b>'
                )
            else:
                parts.append(f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{ord_val}"{disp}/>')
        for pb in self.partial_bonds:
            pkind = str(pb.partial or "partial")
            pb_tag = _mech_tag(next(ids), f"partial_bond:{pkind}")
            parts.append(
                f'<b id="{next(ids)}" B="{atom_id[pb.a]}" E="{atom_id[pb.b]}" Order="1" Display="Dash">'
                f"{pb_tag}</b>"
            )
        for fg in self.frag_graphics:
            parts.append(fg.emit_xml(ids, atom_id))
        if frag_tag:
            parts.append(frag_tag)
        if ctag_xml:
            parts.append(ctag_xml)
        parts.append("</fragment>")
        return ["".join(parts)]


@dataclass
class _PartialBondSceneItem:
    p1: tuple[float, float]
    p2: tuple[float, float]
    partial_kind: str

    def shift(self, dx: float, dy: float) -> None:
        self.p1 = (self.p1[0] + dx, self.p1[1] + dy)
        self.p2 = (self.p2[0] + dx, self.p2[1] + dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.p1 = _scale_pt(self.p1, ox, oy, scale)
        self.p2 = _scale_pt(self.p2, ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        pb_tag = _mech_tag(next(ids), f"partial_bond:{self.partial_kind}")
        return [
            f'<graphic id="{next(ids)}" BoundingBox="{_fmt(self.p1[0])} {_fmt(self.p1[1])} '
            f'{_fmt(self.p2[0])} {_fmt(self.p2[1])}" '
            f'GraphicType="Line" LineType="Dashed">{pb_tag}</graphic>'
        ]


@dataclass
class _MechSymbolSceneItem:
    x: float
    y: float
    symbol_kind: str
    fs: float
    tag_value: str
    just: str = "Center"
    base_face: int = FACE_PLAIN

    def shift(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.x, self.y = _scale_pt((self.x, self.y), ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        return [
            _mech_symbol_el(
                next(ids),
                self.x,
                self.y,
                self.symbol_kind,
                self.fs,
                ids,
                tag_value=self.tag_value,
                just=self.just,
                base_face=self.base_face,
            )
        ]


@dataclass
class _BracketSceneItem:
    rect: Rect
    tag_value: str
    coord_tag: str = ""

    def shift(self, dx: float, dy: float) -> None:
        self.rect = self.rect.moved(dx, dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.rect = _scale_rect(self.rect, ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        b_tag = _mech_tag(next(ids), self.tag_value)
        c_tag = _coord_tag(next(ids), self.coord_tag) if self.coord_tag else ""
        return [
            f'<graphic id="{next(ids)}" BoundingBox="{_fmt(self.rect.left)} {_fmt(self.rect.top)} '
            f'{_fmt(self.rect.right)} {_fmt(self.rect.bottom)}" '
            f'GraphicType="Bracket" BracketType="SquarePair">'
            f"{b_tag}{c_tag}</graphic>"
        ]


@dataclass
class _BracketChargeSceneItem:
    x: float
    y: float
    text: str
    fs: float
    face: int
    coord_tag: str = ""

    def shift(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.x, self.y = _scale_pt((self.x, self.y), ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        bc_tag = _mech_tag(next(ids), "bracket_charge")
        c_tag = _coord_tag(next(ids), self.coord_tag) if self.coord_tag else ""
        runs = [(self.text, self.face)]
        inner = runs_to_cdxml(
            runs,
            FONT_ID,
            self.fs,
            greek_font_id=GREEK_FONT_ID,
            cjk_font_id=CJK_FONT_ID,
        )
        return [
            f'<t id="{next(ids)}" p="{_fmt(self.x)} {_fmt(self.y)}" Justification="Left" '
            f'WordWrapWidth="{_wrap_width(self.text, self.fs)}" InterpretChemically="no">'
            f"{inner}{bc_tag}{c_tag}</t>"
        ]


@dataclass
class _RichTextSceneItem:
    kind: str  # "rich" | "plain" | "condition" | "curved_label"
    x: float
    y: float
    text: str
    fs: float
    just: str = "Center"
    base_face: int = 0
    tag_value: str | None = None

    def shift(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.x, self.y = _scale_pt((self.x, self.y), ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        if self.kind == "plain":
            if self.tag_value:
                inner = runs_to_cdxml(
                    [(self.text, self.base_face)],
                    FONT_ID,
                    self.fs,
                    greek_font_id=GREEK_FONT_ID,
                    cjk_font_id=CJK_FONT_ID,
                )
                tag = _mech_tag(next(ids), self.tag_value)
                return [
                    f'<t id="{next(ids)}" p="{_fmt(self.x)} {_fmt(self.y)}" Justification="{self.just}" '
                    f'WordWrapWidth="{_wrap_width(self.text, self.fs)}" InterpretChemically="no">'
                    f"{inner}{tag}</t>"
                ]
            return [_text_el(next(ids), self.x, self.y, self.text, self.fs, face=self.base_face, just=self.just)]
        if self.kind == "condition":
            return [_condition_text_el(next(ids), self.x, self.y, self.text, self.fs, just=self.just)]
        if self.kind == "curved_label":
            runs = rich_runs(
                self.text,
                base_face=self.base_face,
                formulas=True,
                italics=True,
                formula_mode="explicit",
            )
            inner = runs_to_cdxml(
                runs,
                FONT_ID,
                self.fs,
                greek_font_id=GREEK_FONT_ID,
                cjk_font_id=CJK_FONT_ID,
            )
            tag = _mech_tag(next(ids), self.tag_value or "curved_arrow_label")
            return [
                f'<t id="{next(ids)}" p="{_fmt(self.x)} {_fmt(self.y)}" Justification="{self.just}" '
                f'WordWrapWidth="{_wrap_width(self.text, self.fs)}" InterpretChemically="no">'
                f"{inner}{tag}</t>"
            ]
        return [
            _rich_text_el(
                next(ids),
                self.x,
                self.y,
                self.text,
                self.fs,
                base_face=self.base_face,
                just=self.just,
                formulas=True,
                italics=True,
                formula_mode="explicit",
            )
        ]


@dataclass
class _StraightArrowSceneItem:
    p0: tuple[float, float]
    p1: tuple[float, float]
    arrow_type: str
    tag_value: str | None = None

    def shift(self, dx: float, dy: float) -> None:
        self.p0 = (self.p0[0] + dx, self.p0[1] + dy)
        self.p1 = (self.p1[0] + dx, self.p1[1] + dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.p0 = _scale_pt(self.p0, ox, oy, scale)
        self.p1 = _scale_pt(self.p1, ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        p0 = self.p0
        p1 = self.p1
        if abs(p1[1] - p0[1]) <= 2.0:
            my = (p0[1] + p1[1]) / 2.0
            p0 = (p0[0], my)
            p1 = (p1[0], my)
        inner_xml = _mech_tag(next(ids), self.tag_value) if self.tag_value else ""
        return build_straight_arrow_xml(
            ids,
            p0,
            p1,
            arrow_type=self.arrow_type,
            preset=preset,
            inner_xml=inner_xml,
        )


@dataclass
class _CurvedArrowSceneItem:
    tail: tuple[float, float]
    head: tuple[float, float]
    center: tuple[float, float]
    radius: float
    start_rad: float
    sweep_rad: float
    bbox: Rect
    electrons: int
    cd_head: str
    tag_value: str

    def shift(self, dx: float, dy: float) -> None:
        self.tail = (self.tail[0] + dx, self.tail[1] + dy)
        self.head = (self.head[0] + dx, self.head[1] + dy)
        self.center = (self.center[0] + dx, self.center[1] + dy)
        self.bbox = self.bbox.moved(dx, dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.tail = _scale_pt(self.tail, ox, oy, scale)
        self.head = _scale_pt(self.head, ox, oy, scale)
        self.center = _scale_pt(self.center, ox, oy, scale)
        self.radius *= scale
        self.bbox = _scale_rect(self.bbox, ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        angular_deg = -math.degrees(self.sweep_rad)
        tag = _mech_tag(next(ids), self.tag_value)
        curved_lw = round(0.70 * preset.line_width, 3)
        return [
            build_curved_arrow_xml(
                next(ids),
                self.tail,
                self.head,
                self.center,
                angular_deg,
                preset=preset,
                electrons=self.electrons,
                arrowhead_head=self.cd_head,
                line_width=curved_lw,
                extra_attrs='FillType="None"',
                inner_xml=tag,
            )
        ]


def _build_fragment_scene(
    mol: Mol2D,
    dx: float,
    dy: float,
    fs: float,
    native_labels: bool,
    preset: StylePreset,
    eff_bl: float,
    *,
    species_index: int = 0,
    is_ts: bool = False,
    is_closed_shell_ts: bool = False,
    has_bracket_charge: bool = False,
    show_formal_charges: bool = True,
    show_radicals: bool = True,
    extra_annotations: list[MechAnnotationSpec] | None = None,
    prefer_ho_left: bool = False,
    charge_style: str = "superscript",
    arrow_occupied_dirs: dict[int, list[tuple[float, float]]] | None = None,
) -> tuple[_FragmentSceneItem, list, Rect, _PlacedUnitGeom]:
    """在纯几何坐标系中构建单个分子的 SceneGraph 节点（无 XML 拼接、无 dummy ID）。"""
    eff_cs = normalize_charge_style(charge_style) or "superscript"
    n = len(mol.atoms)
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
            isotope=getattr(a, "isotope", 0),
            color=getattr(a, "color", None),
            label=getattr(a, "label", ""),
            ignore_warnings=getattr(a, "ignore_warnings", False),
        )
        for a in mol.atoms
    ]
    coord_tag = (getattr(mol, "coord_tag", "") or "").strip()
    extra_mol_labels = list(getattr(mol, "extra_labels", []) or [])
    mol_bchg = (getattr(mol, "bracket_charge", "") or "").strip().replace("-", "\u2212")
    work_mol = Mol2D(
        work_atoms,
        list(mol.bonds),
        name=mol.name,
        sub=mol.sub,
        formula=mol.formula,
        coord_tag=coord_tag,
        extra_labels=extra_mol_labels,
        bracket_charge=mol_bchg,
    )

    has_nbrs = [False] * n
    has_cov_nbrs = [False] * n
    for b in work_mol.bonds:
        has_nbrs[b.a] = has_nbrs[b.b] = True
        if not b.partial:
            has_cov_nbrs[b.a] = has_cov_nbrs[b.b] = True

    per_atom, unmapped, suppressed_charge_atoms, suppressed_radical_atoms = _collect_atom_overlays(
        work_mol,
        species_index=species_index,
        is_ts=is_ts,
        is_closed_shell_ts=is_closed_shell_ts,
        has_bracket_charge=has_bracket_charge,
        show_formal_charges=show_formal_charges,
        show_radicals=show_radicals,
        extra_annotations=list(extra_annotations or ()),
        charge_style=eff_cs,
    )

    if not getattr(work_mol, "coord_tag", "") and not any(b.partial for b in work_mol.bonds):
        expand_starved_labeled_bonds(
            work_mol,
            bond_length=eff_bl,
            label_size=fs,
            label_font=preset.label_font,
            margin_width=1.6 * (eff_bl / 14.4),
        )

    labels = compute_labels(work_mol, fs)
    explicit_c_labels = _explicit_carbon_labels(work_mol, fs)
    atom_label_boxes: dict[int, Rect | None] = {}
    for i, a in enumerate(work_mol.atoms):
        ax, ay = a.x + dx, a.y + dy
        eff_q = 0 if i in suppressed_charge_atoms else a.charge
        custom_lbl = (getattr(a, "label", "") or "").strip()
        if custom_lbl:
            c_just = _custom_label_just(work_mol, i)
            lb = _atom_label_box(
                ax,
                ay,
                a,
                has_nbrs[i],
                (custom_lbl, c_just, 0.0),
                fs,
                native_labels=native_labels,
                force_label=True,
                has_cov_nbr=has_nbrs[i],
                charge_style=eff_cs,
                eff_charge=eff_q,
            )
        elif i in explicit_c_labels:
            lb = _atom_label_box(
                ax,
                ay,
                a,
                has_nbrs[i],
                explicit_c_labels[i],
                fs,
                native_labels=native_labels,
                force_label=True,
                has_cov_nbr=has_nbrs[i],
                charge_style=eff_cs,
                eff_charge=eff_q,
            )
        else:
            lbl_info = labels.get(i)
            # 当单原子非氢带电杂原子在 superscript 模式以 Left 输出（如 O−）时，框对齐与输出保持一致
            if lbl_info is not None and eff_q and eff_cs == "superscript" and a.h == 0 and lbl_info[1] == "Right":
                lbl_info = (lbl_info[0], "Left", lbl_info[2])
            lb = _atom_label_box(
                ax,
                ay,
                a,
                has_nbrs[i],
                lbl_info,
                fs,
                native_labels=native_labels,
                has_cov_nbr=has_nbrs[i],
                charge_style=eff_cs,
                eff_charge=eff_q,
            )
        atom_label_boxes[i] = lb

    pb_pad = max(3.0, preset.ratio("partial_bond_label_pad_bl", 0.21) * eff_bl)
    pb_min_dash = max(10.8, preset.ratio("partial_bond_min_visible_bl", 0.76) * eff_bl, 3.5 * preset.hash_spacing)
    _expand_partial_bond_spans(
        work_mol,
        dx,
        dy,
        atom_label_boxes,
        pad=pb_pad,
        min_dash=pb_min_dash,
        bare_exit=1.2,
    )

    frag_bbox: Rect | None = None
    for i, a in enumerate(work_mol.atoms):
        ax, ay = a.x + dx, a.y + dy
        lb = atom_label_boxes[i]
        atom_rect = lb if lb is not None else Rect(ax - 1.5, ay - 1.5, ax + 1.5, ay + 1.5)
        frag_bbox = atom_rect if frag_bbox is None else frag_bbox.union(atom_rect)
    if frag_bbox is None:
        frag_bbox = Rect(dx - 1.5, dy - 1.5, dx + 1.5, dy + 1.5)
    has_partial = any(b.partial for b in work_mol.bonds)

    frag_tag_value: str | None = None
    if is_ts or has_partial:
        frag_tag_value = "ts_fragment"
    elif any((a.radical > 0 and idx_r not in suppressed_radical_atoms) for idx_r, a in enumerate(work_mol.atoms)) and n == 1:
        frag_tag_value = "radical_fragment"

    atom_nodes: list[_AtomNodeScene] = []
    atom_map_coords: dict[int, tuple[float, float]] = {}
    ho_left_atoms: set[int] = set()
    charge_sym_centers: dict[int, tuple[float, float]] = {}
    dative_atoms = {
        idx for b in work_mol.bonds
        if not b.partial and bond_xml_order_display(b)[0] == "dative"
        for idx in (b.a, b.b)
    }
    first_nbr: dict[int, int] = {}
    for b in work_mol.bonds:
        first_nbr.setdefault(b.a, b.b)
        first_nbr.setdefault(b.b, b.a)

    for i, a in enumerate(work_mol.atoms):
        ax, ay = a.x + dx, a.y + dy
        if a.atom_map > 0:
            atom_map_coords[a.atom_map] = (ax, ay)

        overlays_i = per_atom.get(i, ())
        eff_charge = 0 if i in suppressed_charge_atoms else a.charge
        eff_radical = 0 if i in suppressed_radical_atoms else a.radical
        custom_lbl = (getattr(a, "label", "") or "").strip()
        has_circled_charge = any(sym in ("plus_circle", "minus_circle") for sym, _ in overlays_i)
        has_bare_charge_ov = any(sym in ("plus_bare", "minus_bare", "multi_charge") for sym, _ in overlays_i)
        has_radical_ov = any(sym == "radical" for sym, _ in overlays_i)
        use_native_charge_sym = (abs(eff_charge) == 1) and (
            (eff_charge > 0 and any(sym in ("plus_circle", "plus_bare") for sym, _ in overlays_i))
            or (eff_charge < 0 and any(sym in ("minus_circle", "minus_bare") for sym, _ in overlays_i))
        )

        is_isolated_carbon = (a.z == 6 and not has_nbrs[i])
        is_isolated_h_first = (not has_nbrs[i] and a.h >= 1 and a.z in H_FIRST_WHEN_ISOLATED)
        is_ho_left_nuc = bool(prefer_ho_left and a.z == 8 and a.h == 1 and a.charge == -1 and not has_nbrs[i])
        if is_ho_left_nuc:
            ho_left_atoms.add(i)
        is_ts_hetero_with_h = ((is_ts or has_partial) and a.z != 6 and a.h > 0)
        is_walden_left_nu = bool(
            a.z != 6
            and a.h > 0
            and has_nbrs[i]
            and i in labels
            and labels[i][1] == "Right"
            and any(
                work_mol.atoms[b.b if b.a == i else b.a].z == 6
                and any(
                    work_mol.atoms[b2.b if b2.a == (b.b if b.a == i else b.a) else b2.a].z == 1
                    for b2 in work_mol.bonds
                    if not b2.partial and (b2.a == (b.b if b.a == i else b.a) or b2.b == (b.b if b.a == i else b.a))
                )
                for b in work_mol.bonds
                if not b.partial and (b.a == i or b.b == i)
            )
        )
        is_explicit_carbon = (i in explicit_c_labels)

        include_element = (a.z != 6 or is_isolated_carbon or is_explicit_carbon)
        bare_carbon_charged = (
            a.z == 6 and has_nbrs[i] and eff_charge != 0 and not is_explicit_carbon and not custom_lbl
        )
        include_charge = bool(
            eff_charge and not (bare_carbon_charged and (has_circled_charge or has_bare_charge_ov) and not use_native_charge_sym)
        )
        ignore_warnings = bool(
            getattr(a, "ignore_warnings", False)
            or is_ts
            or has_partial
            or has_radical_ov
            or bare_carbon_charged
            or is_explicit_carbon
            or bool(custom_lbl)
            or (is_isolated_h_first and eff_charge != 0)
            or (eff_charge != 0 and (has_circled_charge or has_bare_charge_ov))
        )
        node_tag_values: list[str] = []
        if bare_carbon_charged and (has_circled_charge or has_bare_charge_ov):
            node_tag_values.append(f"charge_host:{eff_charge:+d}")
        if has_radical_ov:
            node_tag_values.append(f"radical_atom:{max(1, eff_radical)}")

        exp_text: str | None = None
        exp_just = "Left"
        include_nh = False
        need_superscript_label = bool(
            show_formal_charges
            and eff_charge != 0
            and not bare_carbon_charged
            and not use_native_charge_sym
        )
        show_exp_chg = need_superscript_label

        if custom_lbl:
            exp_text = custom_lbl
            exp_just = _custom_label_just(work_mol, i)
        elif native_labels:
            if is_explicit_carbon:
                exp_text, exp_just, _ = explicit_c_labels[i]
            elif is_ho_left_nuc:
                exp_text, exp_just = "HO", "Left"
            elif is_isolated_h_first:
                sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
                exp_text = isolated_atom_formula(a.z, sym, a.h)
                exp_just = "Left"
            elif need_superscript_label:
                if i in labels and has_nbrs[i]:
                    exp_text, exp_just, _ = labels[i]
                    if a.h == 0 and exp_just == "Right":
                        exp_just = "Left"
                else:
                    sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
                    exp_text = isolated_atom_formula(a.z, sym, a.h) if not has_nbrs[i] else (f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym))
                    exp_just = "Left"
            elif is_isolated_carbon or is_ts_hetero_with_h or is_walden_left_nu:
                if is_isolated_carbon:
                    sym = a.symbol or "C"
                    exp_text = isolated_atom_formula(a.z, sym, a.h)
                    exp_just = "Left"
                elif i in labels:
                    exp_text, exp_just, _ = labels[i]
                else:
                    sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
                    exp_text = f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym)
                    exp_just = "Left"
            elif needs_label(a, has_nbrs[i]):
                include_nh = True
        else:
            if is_explicit_carbon:
                exp_text, exp_just, _ = explicit_c_labels[i]
            elif i in labels and not bare_carbon_charged:
                exp_text, exp_just, _ = labels[i]
                if need_superscript_label and a.h == 0 and exp_just == "Right":
                    exp_just = "Left"

        if exp_text is not None and not has_nbrs[i]:
            exp_just = "Left"

        if show_exp_chg and exp_text is not None:
            lb_i = atom_label_boxes.get(i)
            if lb_i is not None:
                charge_sym_centers[i] = (lb_i.right - fs * 0.22, lb_i.top + fs * 0.16)

        use_nick = bool(custom_lbl) and _needs_nickname_wrapper(
            _cdxml_atom_label_text(custom_lbl, exp_just),
            has_dative_bond=(i in dative_atoms),
        )
        nb_i = first_nbr.get(i)
        nick_nbr = ((work_mol.atoms[nb_i].x + dx, work_mol.atoms[nb_i].y + dy) if nb_i is not None else None)

        atom_nodes.append(
            _AtomNodeScene(
                atom_idx=i,
                x=ax,
                y=ay,
                z=a.z,
                h=a.h,
                radical=eff_radical,
                atom_map=a.atom_map,
                eff_charge=eff_charge,
                include_element=include_element,
                include_charge=include_charge,
                ignore_warnings=ignore_warnings,
                include_num_hydrogens=include_nh,
                node_tag_values=node_tag_values,
                explicit_label_text=exp_text,
                explicit_label_just=exp_just,
                explicit_label_show_charge=show_exp_chg,
                fs=fs,
                isotope=int(getattr(a, "isotope", 0) or 0),
                use_nickname_wrapper=use_nick,
                nick_nbr_xy=nick_nbr,
            )
        )

    covalent_bonds: list[Bond2D] = []
    partial_bonds_list: list[Bond2D] = []
    frag_graphics: list[_SymbolGraphicScene] = []
    overlay_items: list = []
    combined_rect = frag_bbox

    for b in work_mol.bonds:
        if b.partial:
            partial_bonds_list.append(b)
            pa = work_mol.atoms[b.a]
            pb = work_mol.atoms[b.b]
            combined_rect = combined_rect.union(
                Rect(
                    min(pa.x + dx, pb.x + dx),
                    min(pa.y + dy, pb.y + dy),
                    max(pa.x + dx, pb.x + dx),
                    max(pa.y + dy, pb.y + dy),
                )
            )
        else:
            covalent_bonds.append(b)

    placed_frag_boxes: list[Rect] = []
    placed_frag_owners: list[tuple[Rect, tuple[int, int] | None]] = []
    scale = fs / 10.0

    for idx, ovs in per_atom.items():
        a = work_mol.atoms[idx]
        ax, ay = a.x + dx, a.y + dy
        eff_charge = 0 if idx in suppressed_charge_atoms else a.charge
        lbl_box = atom_label_boxes[idx]
        occ_i = (arrow_occupied_dirs or {}).get(idx, ())
        ov_dirs = _overlay_directions(work_mol, idx, ovs, has_nbrs[idx], lbl_box, fs, occupied_dirs=occ_i)
        placed_atom_boxes: list[Rect] = []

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
            elif sym == "plus_bare" and eff_charge == 1:
                native_spec = ("Plus", 4.5 * scale, "Charge", "charge:plus_bare")
            elif sym == "minus_bare" and eff_charge == -1:
                native_spec = ("Minus", 4.5 * scale, "Charge", "charge:minus_bare")

            if native_spec is not None:
                stype, sym_r, rep_attr, tag_val = native_spec
                is_single_char_lbl = lbl_box is not None and lbl_box.width <= fs * 0.92
                sym_half = 3.4 * scale
                step = 0.5 * scale
                if not has_nbrs[idx] and lbl_box is not None and stype in ("CirclePlus", "CircleMinus"):
                    # 孤立离子统一相对标签顶缘高度，保证同行离子（OH-/Br-）电荷高度差 <= 0.5pt 且与标签外框净空充足
                    ox = lbl_box.right + 5.0 * scale
                    oy = lbl_box.top - 2.6 * scale
                    for _ in range(24):
                        sbox = Rect(ox - sym_half, oy - sym_half, ox + sym_half, oy + sym_half)
                        hit_prev = any(_boxes_overlap(sbox, pb, pad=1.5) for pb in placed_atom_boxes)
                        if not hit_prev:
                            break
                        ox += 1.2 * scale
                elif lbl_box is not None and stype in ("Plus", "Minus"):
                    # 无圈原生 Plus/Minus 上标：紧贴标签右上角（同行孤立离子 HO−/Br− 共享精确 top+1.4*scale 高度，零警告）
                    ur_clear = all(nx * 0.78 + ny * (-0.62) < 0.55 for nx, ny in all_nbr_dirs)
                    ul_clear = all(nx * (-0.78) + ny * (-0.62) < 0.55 for nx, ny in all_nbr_dirs)
                    if not has_nbrs[idx] or ur_clear:
                        ox = lbl_box.right + (2.0 if not has_nbrs[idx] else 1.8) * scale
                        oy = lbl_box.top + 1.4 * scale
                        step_x, step_y = 0.9 * scale, 0.0
                    elif ul_clear:
                        ox = lbl_box.left - 1.8 * scale
                        oy = lbl_box.top + 1.4 * scale
                        step_x, step_y = -0.9 * scale, 0.0
                    else:
                        dist = (5.6 if is_single_char_lbl else max(8.2 * scale, fs * 0.82))
                        ox = ax + dux * dist
                        oy = ay + duy * dist
                        step_x, step_y = dux * step, duy * step
                    for _ in range(24):
                        sbox = Rect(ox - 2.2 * scale, oy - 2.2 * scale, ox + 2.2 * scale, oy + 2.2 * scale)
                        hit_prev = any(_boxes_overlap(sbox, pb, pad=1.2) for pb in placed_atom_boxes)
                        if not hit_prev:
                            break
                        ox += step_x
                        oy += step_y
                else:
                    if lbl_box is None:
                        dist = (5.8 if stype in ("Plus", "Minus") else 6.2) * scale
                    elif is_single_char_lbl:
                        dist = 6.0 * scale
                    else:
                        dist = max(9.5 * scale, fs * 0.95)
                    anchor_x = (lbl_box.right - 3.6 * scale) if (idx in ho_left_atoms and lbl_box is not None) else ax
                    ox = anchor_x + dux * dist
                    oy = ay + duy * dist
                    for _ in range(40):
                        sbox = Rect(ox - sym_half, oy - sym_half, ox + sym_half, oy + sym_half)
                        if lbl_box is None:
                            hit_lbl = False
                        elif is_single_char_lbl:
                            hit_lbl = _dist_to_rect(ox, oy, lbl_box) < 2.6 * scale
                        else:
                            hit_lbl = _dist_to_rect(ox, oy, lbl_box) < 5.5 * scale
                        hit_prev = any(_boxes_overlap(sbox, pb, pad=1.5) for pb in placed_atom_boxes)
                        if not hit_lbl and not hit_prev:
                            break
                        ox += dux * step
                        oy += duy * step
                frag_graphics.append(
                    _SymbolGraphicScene(
                        cx=ox,
                        cy=oy,
                        symbol_type=stype,
                        radius=sym_r,
                        attr=rep_attr,
                        target_atom_idx=idx,
                        tag_value=tag_val,
                    )
                )
                charge_sym_centers[idx] = (ox, oy)
                placed_r = (2.4 if stype in ("Plus", "Minus") else 4.2) * scale
                placed_box = Rect(ox - placed_r, oy - placed_r, ox + placed_r, oy + placed_r)
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            if sym == "multi_charge" and abs(eff_charge) >= 2:
                sign_txt = _charge_sign_str(eff_charge)
                dist = 7.5 * scale
                ox = ax + dux * dist
                oy = ay + duy * dist + fs * 0.25
                overlay_items.append(
                    _RichTextSceneItem(
                        kind="plain",
                        x=ox,
                        y=oy,
                        text=sign_txt,
                        fs=fs,
                        just="Center",
                        base_face=64,
                        tag_value=f"charge:{eff_charge:+d}",
                    )
                )
                charge_sym_centers[idx] = (ox, oy - fs * 0.35)
                mc_w = max(8.0, text_width(sign_txt, fs) + 2.0)
                placed_box = Rect(ox - mc_w * 0.5, oy - fs, ox + mc_w * 0.5, oy + 2.0)
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            if sym == "radical":
                is_iso_rad = (not has_nbrs[idx] and lbl_box is not None)
                is_wide_iso_rad = (is_iso_rad and lbl_box.width > fs * 1.3)
                rad_fs = round(fs + 4.0, 1) if is_wide_iso_rad else round(fs + 1.5, 1)
                dot_half = (2.4 if is_iso_rad else 1.7) * scale
                if is_iso_rad:
                    cx_dot = lbl_box.right + 2.4 * scale
                    cy_dot = lbl_box.top + 0.4 * scale
                    for _ in range(12):
                        dbox = Rect(cx_dot - dot_half, cy_dot - dot_half, cx_dot + dot_half, cy_dot + dot_half)
                        if not any(_boxes_overlap(dbox, pb, pad=1.2) for pb in placed_atom_boxes):
                            break
                        cx_dot += dux * 1.2 * scale
                        cy_dot += duy * 1.2 * scale
                else:
                    dist = (6.4 if lbl_box is None else max(7.2, fs * 0.72)) * scale
                    cx_dot = ax + dux * dist
                    cy_dot = ay + duy * dist
                    for _ in range(16):
                        dbox = Rect(cx_dot - dot_half, cy_dot - dot_half, cx_dot + dot_half, cy_dot + dot_half)
                        hit_lbl = lbl_box is not None and _boxes_overlap(dbox, lbl_box, pad=0.9)
                        hit_prev = any(_boxes_overlap(dbox, pb, pad=1.2) for pb in placed_atom_boxes)
                        if not hit_lbl and not hit_prev:
                            break
                        cx_dot += dux * 1.2 * scale
                        cy_dot += duy * 1.2 * scale
                # 单一真源自由基电子点（GF-04）：a.radical > 0 仅发射原生 Electron 符号，严禁重复发射独立 <t>•</t>
                # 孤立自由基（Br•、Cl•、CH3•）使用 9.5*scale 清晰紧凑实心点（紧贴字母右肩且零重叠）
                if a.radical > 0:
                    frag_graphics.append(
                        _SymbolGraphicScene(
                            cx=cx_dot,
                            cy=cy_dot,
                            symbol_type="Electron",
                            radius=(9.5 if not has_nbrs[idx] else 7.0) * scale,
                            attr="Radical",
                            target_atom_idx=idx,
                            tag_value="radical_rep",
                        )
                    )
                else:
                    ox = cx_dot
                    oy = cy_dot + 0.34 * rad_fs
                    overlay_items.append(
                        _MechSymbolSceneItem(
                            x=ox,
                            y=oy,
                            symbol_kind="radical",
                            fs=rad_fs,
                            tag_value="radical",
                            just="Center",
                        )
                    )
                placed_r = (3.6 if is_iso_rad else 3.0) * scale
                placed_box = Rect(cx_dot - placed_r, cy_dot - placed_r, cx_dot + placed_r, cy_dot + placed_r)
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            if sym in ("delta_plus", "delta_minus"):
                tag_val = f"delta:{sym}"
                ov_fs = max(7.5, fs - 1.0)
                push_x, push_y = dux, duy
                top_clear = all((-ny) < 0.55 for _, ny in all_nbr_dirs)
                bot_clear = all(ny < 0.55 for _, ny in all_nbr_dirs)
                # SN2 三角双锥中心碳：上方有垂直实键 (-90°)、下方为宽 V 形实/虚楔（|nx|>=0.55），δ+ 精准正下方锚定 ax
                bot_v_open = (
                    all(not (ny > 0.80 and abs(nx) < 0.35) for nx, ny in all_nbr_dirs)
                    and all(abs(nx) >= 0.50 for nx, ny in all_nbr_dirs if ny > 0.35)
                )
                all_other_lbls = [
                    ob for oi, ob in atom_label_boxes.items() if oi != idx and ob is not None
                ]
                if pos_hint == "auto" and len(ovs) == 1 and top_clear:
                    ox = ax
                    top_anchor = lbl_box.top if lbl_box is not None else (ay - fs * 0.48)
                    oy = top_anchor - 4.5
                    push_x, push_y = 0.0, -1.0
                elif pos_hint == "auto" and len(ovs) == 1 and bot_clear:
                    ox = ax
                    bot_anchor = lbl_box.bottom if lbl_box is not None else (ay + fs * 0.48)
                    oy = bot_anchor + (ov_fs + 3.5)
                    push_x, push_y = 0.0, 1.0
                elif pos_hint == "auto" and len(ovs) == 1 and bot_v_open:
                    ox = ax
                    oy = ay + max(19.5 * scale, eff_bl * 1.35)
                    push_x, push_y = 0.0, 1.0
                else:
                    dist = max(13.5, fs * 1.35)
                    ox = ax + dux * dist
                    oy = ay + duy * dist + fs * 0.32
                for _ in range(12):
                    sbox = _symbol_box(ox, oy, sym, ov_fs, just="Center")
                    hit_lbl = lbl_box is not None and _boxes_overlap(sbox, lbl_box, pad=2.0)
                    hit_other = any(_boxes_overlap(sbox, olb, pad=1.2) for olb in all_other_lbls)
                    hit_prev = any(_boxes_overlap(sbox, pb, pad=2.0) for pb in placed_frag_boxes)
                    if not hit_lbl and not hit_other and not hit_prev:
                        break
                    ox += push_x * 2.5
                    oy += push_y * 2.5
                overlay_items.append(
                    _MechSymbolSceneItem(
                        x=ox,
                        y=oy,
                        symbol_kind=sym,
                        fs=ov_fs,
                        tag_value=tag_val,
                        just="Center",
                    )
                )
                placed_box = _symbol_box(ox, oy, sym, ov_fs, just="Center")
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            dist = max(11.5, fs * 1.15)
            tag_val = f"charge:{sym}" if sym in ("plus_circle", "minus_circle") else f"annot:{sym}"
            ox = ax + dux * dist
            oy = ay + duy * dist + fs * 0.32
            ov_fs = fs
            for _ in range(12):
                sbox = _symbol_box(ox, oy, sym, ov_fs, just="Center")
                hit_lbl = lbl_box is not None and _boxes_overlap(sbox, lbl_box, pad=2.2)
                hit_prev = any(_boxes_overlap(sbox, pb, pad=1.5) for pb in placed_frag_boxes)
                if not hit_lbl and not hit_prev:
                    break
                ox += dux * 2.5
                oy += duy * 2.5
            overlay_items.append(
                _MechSymbolSceneItem(
                    x=ox,
                    y=oy,
                    symbol_kind=sym,
                    fs=ov_fs,
                    tag_value=tag_val,
                    just="Center",
                )
            )
            placed_box = _symbol_box(ox, oy, sym, ov_fs, just="Center")
            placed_atom_boxes.append(placed_box)
            placed_frag_boxes.append(placed_box)
            placed_frag_owners.append((placed_box, (species_index, idx)))
            combined_rect = combined_rect.union(placed_box)

    for lx, ly, ltext, lface, lratio in extra_mol_labels:
        lfs = max(6.5, round(fs * lratio, 1))
        px_l, py_l = dx + lx, dy + ly + lfs * 0.32
        overlay_items.append(
            _RichTextSceneItem(
                kind="plain",
                x=px_l,
                y=py_l,
                text=ltext,
                fs=lfs,
                just="Center",
                base_face=lface,
                tag_value=f"coord_label:{coord_tag}" if coord_tag else None,
            )
        )
        lw = max(8.0, text_width(ltext, lfs))
        lbox = Rect(px_l - lw * 0.5, py_l - lfs, px_l + lw * 0.5, py_l + 2.0)
        combined_rect = combined_rect.union(lbox)

    for k, an in enumerate(unmapped):
        ox = frag_bbox.right + (7.0 + k * 11.0)
        oy = frag_bbox.top + fs * 0.45
        tag_val = (
            f"charge:{an.symbol}"
            if an.symbol in ("plus_circle", "minus_circle")
            else (f"delta:{an.symbol}" if an.symbol in ("delta_plus", "delta_minus") else an.symbol)
        )
        overlay_items.append(
            _MechSymbolSceneItem(
                x=ox,
                y=oy,
                symbol_kind=an.symbol,
                fs=fs,
                tag_value=tag_val,
                just="Center",
            )
        )
        combined_rect = combined_rect.union(_symbol_box(ox, oy, an.symbol, fs, just="Center"))

    if mol_bchg and not is_ts and not has_bracket_charge:
        bx0, by0, bx1, by1 = work_mol.coord_bracket_box(font_size=fs, bond_length=eff_bl)
        pad_x = max(10.0, 0.70 * eff_bl)
        pad_y = max(7.0, 0.48 * eff_bl)
        bx0 = min(bx0 + dx, combined_rect.left - pad_x)
        by0 = min(by0 + dy, combined_rect.top - pad_y)
        bx1 = max(bx1 + dx, combined_rect.right + pad_x)
        by1 = max(by1 + dy, combined_rect.bottom + pad_y)
        b_rect = Rect(bx0, by0, bx1, by1)
        overlay_items.append(
            _BracketSceneItem(
                rect=b_rect,
                tag_value="coord_bracket",
                coord_tag=coord_tag or "coord_bracket",
            )
        )
        mark_dx = max(2.8, preset.ratio("bracket_mark_dx_bl", 0.20) * eff_bl)
        bc_x = bx1 + mark_dx + 0.4
        bc_y = by0 + fs * 0.65
        bc_fs = fs
        bc_face = 64
        overlay_items.append(
            _BracketChargeSceneItem(
                x=bc_x,
                y=bc_y,
                text=mol_bchg,
                fs=bc_fs,
                face=bc_face,
                coord_tag="bracket_charge",
            )
        )
        bc_w = max(8.0, text_width(mol_bchg, bc_fs) + 2.0)
        combined_rect = combined_rect.union(b_rect).union(
            Rect(bc_x, bc_y - bc_fs, bc_x + bc_w, bc_y + 2.0)
        )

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
            isotope=getattr(a, "isotope", 0),
            color=getattr(a, "color", None),
            label=getattr(a, "label", ""),
            ignore_warnings=getattr(a, "ignore_warnings", False),
        )
        for a in work_mol.atoms
    ]
    placed_mol = Mol2D(
        placed_atoms,
        list(work_mol.bonds),
        name=work_mol.name,
        sub=work_mol.sub,
        formula=work_mol.formula,
        coord_tag=coord_tag,
        extra_labels=extra_mol_labels,
        bracket_charge=mol_bchg,
    )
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
    frag_item = _FragmentSceneItem(
        atoms=atom_nodes,
        covalent_bonds=covalent_bonds,
        frag_graphics=frag_graphics,
        frag_bbox=frag_bbox,
        frag_tag_value=frag_tag_value,
        atom_map_coords=atom_map_coords,
        partial_bonds=partial_bonds_list,
        coord_tag=coord_tag,
    )
    return frag_item, overlay_items, combined_rect, placed_geom


# ------------------------------------------------------------ 电子推动弯箭头引擎（ISSUE-014）

@dataclass
class _ResolvedCurvedEndpoint:
    kind: str  # "atom" | "bond"
    pt: tuple[float, float]
    label_box: Rect | None
    incident_atoms: set[tuple[int, int]]  # {(species_index, atom_idx), ...}
    bond_normal_hint: tuple[float, float] | None = None
    charge_center: tuple[float, float] | None = None
    bond_endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None
    bond_vis_endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None
    atom_meta: tuple[int, int] | None = None  # (z, h) when kind == "atom"
    is_ho_left: bool = False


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
    return _prim_segments_intersect(p1, p2, q1, q2)


def _point_to_seg_dist(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    return _prim_point_to_seg_dist(p, a, b)


def _arc_bbox(cx: float, cy: float, radius: float, start_rad: float, sweep_rad: float, pad: float) -> Rect:
    bb = _prim_arc_bbox((cx, cy), radius, start_rad, sweep_rad).expand(pad)
    return Rect(bb.left, bb.top, bb.right, bb.bottom)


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


def _visible_bond_trim(
    a: Atom2D,
    p: tuple[float, float],
    ux: float,
    uy: float,
    lbl_box: Rect | None,
    margin_w: float,
) -> float:
    """估算沿键方向 (ux, uy) 从原子中心裁切到可见键端点的距离（单元素原子对称裁切，多字符组按标签外框裁切）。"""
    if lbl_box is None:
        return 0.0
    custom_lbl = (getattr(a, "label", "") or "").strip()
    if a.h == 0 and not custom_lbl and not a.charge:
        ax_u = abs(ux)
        ay_u = abs(uy)
        cands: list[float] = []
        if ax_u > 1e-6:
            cands.append((0.5 * lbl_box.width) / ax_u)
        if ay_u > 1e-6:
            cands.append((0.5 * lbl_box.height) / ay_u)
        return (min(cands) if cands else 0.5 * lbl_box.width) + margin_w
    return _box_exit_dist(p[0], p[1], ux, uy, lbl_box, margin_w)


def _resolve_stage_endpoint(
    ep: MechCurvedArrowEndpoint,
    placed_units: list[_PlacedUnitGeom],
    *,
    margin_w: float = 1.6,
    fs: float = 10.0,
) -> _ResolvedCurvedEndpoint | None:
    """在当前阶段已落位单元集合中确定性解析弯箭头起止端点（键端点锚定可见键中点）。"""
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
            is_ho_left = bool(ai in pu.ho_left_atoms and lbl_b is not None)
            if is_ho_left and lbl_b is not None:
                # 左侧 HO- 亲核试剂：O 在 H 右侧，弯箭头直接锚定到 O 中心（紧贴 O / −，绝不飘移到 '+' 上方）
                pt_x = lbl_b.left + _formula_text_width("H", fs) + 0.5 * _formula_text_width("O", fs)
            elif a.z == 6 and a.h > 0 and lbl_b is not None and lbl_b.width > 12.0:
                # 仅当显式标签为左对齐 CH3（C 在左、H3 在右）时锚定到左端 C；右对齐 H3C 的 C 已在 a.x 处
                if (a.x - lbl_b.left) <= (lbl_b.right - a.x):
                    pt_x = lbl_b.left + 3.8
            return _ResolvedCurvedEndpoint(
                kind="atom",
                pt=(pt_x, pt_y),
                label_box=lbl_b,
                incident_atoms={(pu.species_index, ai)},
                charge_center=pu.charge_sym_centers.get(ai),
                atom_meta=(a.z, a.h),
                is_ho_left=is_ho_left,
            )
        i1, i2 = idxs[0], idxs[1]
        a1, a2 = pu.mol.atoms[i1], pu.mol.atoms[i2]
        p1 = (a1.x, a1.y)
        p2 = (a2.x, a2.y)
        bx, by = p2[0] - p1[0], p2[1] - p1[1]
        bl = math.hypot(bx, by)
        if bl > 1e-4:
            ux, uy = bx / bl, by / bl
            t1 = _visible_bond_trim(a1, p1, ux, uy, pu.atom_label_boxes.get(i1), margin_w)
            t2 = _visible_bond_trim(a2, p2, -ux, -uy, pu.atom_label_boxes.get(i2), margin_w)
            if t1 + t2 > bl * 0.90 and (t1 + t2) > 1e-6:
                sc = (bl * 0.90) / (t1 + t2)
                t1 *= sc
                t2 *= sc
            p1_vis = (p1[0] + ux * t1, p1[1] + uy * t1)
            p2_vis = (p2[0] - ux * t2, p2[1] - uy * t2)
            mid_pt = (0.5 * (p1_vis[0] + p2_vis[0]), 0.5 * (p1_vis[1] + p2_vis[1]))
            bnorm = (by / bl, -bx / bl)
        else:
            p1_vis, p2_vis = p1, p2
            mid_pt = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
            bnorm = None
        return _ResolvedCurvedEndpoint(
            kind="bond",
            pt=mid_pt,
            label_box=None,
            incident_atoms={(pu.species_index, i1), (pu.species_index, i2)},
            bond_normal_hint=bnorm,
            bond_endpoints=(p1, p2),
            bond_vis_endpoints=(p1_vis, p2_vis),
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
            p1, p2 = (a1.x, a1.y), (a2.x, a2.y)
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
                bond_endpoints=(p1, p2),
                bond_vis_endpoints=(p1, p2),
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
    eff_bl: float = 14.4,
    preset: StylePreset | None = None,
) -> _ArcCandidate | None:
    is_charge_atom_to_bond = (
        src.kind == "atom"
        and dst.kind == "bond"
        and src.charge_center is not None
        and math.hypot(dst.pt[0] - src.pt[0], dst.pt[1] - src.pt[1]) < 15.0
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
            min(0.55, float(curvature_hint) + 0.10),
            min(0.55, float(curvature_hint) + 0.20),
        ]
        k_cands: list[float] = []
        for r in ratios:
            if all(abs(r - prev) > 1e-3 for prev in k_cands):
                k_cands.append(r)
    elif is_charge_atom_to_bond:
        k_cands = [0.35, 0.40, 0.48]
    elif chord_raw < 0.80 * eff_bl:
        k_cands = [0.36, 0.41, 0.48] if electrons == 2 else [0.34, 0.40, 0.48]
    else:
        k_cands = [0.24, 0.29, 0.34, 0.40, 0.46, 0.52]

    pad_tail_lbl = (preset.ratio("curved_arrow_tail_pad_bl", 0.14) if preset is not None else 0.14) * eff_bl
    pad_head_lbl = (preset.ratio("curved_arrow_head_pad_bl", 0.17) if preset is not None else 0.17) * eff_bl
    bare_tail = 2.4
    bare_head = 2.8
    bond_off = max(2.4, 0.19 * eff_bl)
    lbl_clr = max(2.16, 0.15 * eff_bl)
    ov_clr = max(2.0, 0.14 * eff_bl)
    bond_clr = max(2.45, 0.17 * eff_bl)
    arc_clr = max(4.46, 0.31 * eff_bl)
    bb_pad = 2.0

    shared_src_arcs = [
        pa for pa in existing_arcs
        if math.hypot(pa.src_pt[0] - src.pt[0], pa.src_pt[1] - src.pt[1]) < 3.0
    ]
    is_short_bond_to_atom = (src.kind == "bond" and dst.kind == "atom" and chord_raw < 11.5)
    is_horiz_intermol = (chord_raw >= 20.0 and abs(uy) < 0.35)

    incident_union = src.incident_atoms | dst.incident_atoms

    def _retract(
        ep: _ResolvedCurvedEndpoint,
        dep_dir: tuple[float, float],
        normal: tuple[float, float],
        *,
        is_tail: bool,
    ) -> tuple[float, float]:
        if is_tail and is_charge_atom_to_bond and ep.charge_center is not None:
            r_chg = 3.5
            return (ep.charge_center[0] + dep_dir[0] * r_chg, ep.charge_center[1] + dep_dir[1] * r_chg)
        if ep.kind == "bond":
            off = bond_off if is_tail else (bond_off * 0.72)
            if is_tail and shared_src_arcs and electrons == 1:
                along = 0.75
            elif is_tail and is_short_bond_to_atom and electrons == 2:
                # 若源键一端为裸碳、另一端为带标签离去基（如 3D 伞形 C—Br），可见中点偏近裸碳，
                # 保持在键中腹（t >= 0.34）确保清晰从 σ 键起笔且不靠到裸碳顶点
                if ep.bond_endpoints is not None:
                    p1_e, p2_e = ep.bond_endpoints
                    bdx_e, bdy_e = p2_e[0] - p1_e[0], p2_e[1] - p1_e[1]
                    bl_e = math.hypot(bdx_e, bdy_e)
                    if bl_e > 1e-4:
                        t_cur = ((ep.pt[0] - p1_e[0]) * bdx_e + (ep.pt[1] - p1_e[1]) * bdy_e) / (bl_e * bl_e)
                        if t_cur < 0.34:
                            along = (0.36 - t_cur) * bl_e * (1.0 if (bdx_e * ux + bdy_e * uy) >= 0.0 else -1.0)
                        elif t_cur > 0.66:
                            along = (t_cur - 0.64) * bl_e * (-1.0 if (bdx_e * ux + bdy_e * uy) >= 0.0 else 1.0)
                        else:
                            along = -1.2
                    else:
                        along = -1.2
                else:
                    along = -1.2
            else:
                along = 0.0
            return (ep.pt[0] + normal[0] * off + ux * along, ep.pt[1] + normal[1] * off + uy * along)
        if not is_tail and is_short_bond_to_atom:
            outer_dx = normal[0] * 0.94 + ux * (0.24 if electrons == 2 else 0.15)
            outer_dy = normal[1] * 0.94 + uy * (0.24 if electrons == 2 else 0.15)
            onorm = math.hypot(outer_dx, outer_dy) or 1.0
            odx, ody = outer_dx / onorm, outer_dy / onorm
            if ep.label_box is not None:
                d_exit = _box_exit_dist(ep.pt[0], ep.pt[1], odx, ody, ep.label_box, 1.4)
                return (ep.pt[0] + odx * d_exit, ep.pt[1] + ody * d_exit)
            head_r = 2.1 if electrons == 2 else bare_head
            return (ep.pt[0] + odx * head_r, ep.pt[1] + ody * head_r)
        if ep.label_box is not None:
            pad = pad_tail_lbl if is_tail else pad_head_lbl
            if is_tail and ep.is_ho_left and abs(normal[1]) > 0.45:
                # HO- 亲核进攻弯箭头起笔紧贴 O 中心正上方/下方（绝不因斜向退让滑到 '+' 上方）
                ho_pad = min(pad, 0.13 * eff_bl)
                anchor_x = min(ep.label_box.right - 0.4, ep.pt[0] + 0.30 * max(0.0, ep.label_box.right - ep.pt[0]))
                anchor_y = (ep.label_box.top - ho_pad) if normal[1] < 0.0 else (ep.label_box.bottom + ho_pad)
                return (anchor_x, anchor_y)
            d_exit = _box_exit_dist(ep.pt[0], ep.pt[1], dep_dir[0], dep_dir[1], ep.label_box, pad)
            max_exit = max(2.0, chord_raw * 0.36)
            d_exit = min(d_exit, max_exit)
            return (ep.pt[0] + dep_dir[0] * d_exit, ep.pt[1] + dep_dir[1] * d_exit)
        bare = bare_tail if is_tail else bare_head
        bare = min(bare, chord_raw * 0.25)
        cand_pt = (ep.pt[0] + dep_dir[0] * bare, ep.pt[1] + dep_dir[1] * bare)
        # 裸目标原子（如 3D 伞形 H3C—Br 中心碳）落点避让入射侧相连共价键（确保落点本身距所有 C–H 键 >= 2.1 pt）
        if not is_tail and ep.kind == "atom" and ep.incident_atoms:
            inc_segs = [
                (bp1, bp2)
                for bp1, bp2, b_o1, b_o2 in bond_segs
                if (b_o1 in ep.incident_atoms or b_o2 in ep.incident_atoms)
            ]
            if inc_segs:
                min_d0 = min(_point_to_seg_dist(cand_pt, s1, s2) for s1, s2 in inc_segs)
                if min_d0 < 2.15:
                    base_ang = math.atan2(dep_dir[1], dep_dir[0])
                    best_head = (min_d0, cand_pt)
                    for r_try in (bare, min(3.4, chord_raw * 0.25)):
                        for deg_shift in (10.0, -10.0, 20.0, -20.0, 30.0, -30.0, 40.0, -40.0, 50.0, -50.0):
                            a_try = base_ang + math.radians(deg_shift)
                            dx_t, dy_t = math.cos(a_try), math.sin(a_try)
                            # 保持在法线同一半球，不翻转到异侧
                            if dx_t * normal[0] + dy_t * normal[1] < 0.25:
                                continue
                            pt_try = (ep.pt[0] + dx_t * r_try, ep.pt[1] + dy_t * r_try)
                            md_try = min(_point_to_seg_dist(pt_try, s1, s2) for s1, s2 in inc_segs)
                            if md_try > best_head[0] + 0.05:
                                best_head = (md_try, pt_try)
                            if best_head[0] >= 2.35:
                                break
                        if best_head[0] >= 2.35:
                            break
                    cand_pt = best_head[1]
        return cand_pt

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
                pt_t = (src.pt[0] + normal[0] * 1.6, src.pt[1] + normal[1] * 1.6)
                pt_h = (dst.pt[0] + normal[0] * 1.6, dst.pt[1] + normal[1] * 1.6)
                eff_chord = math.hypot(pt_h[0] - pt_t[0], pt_h[1] - pt_t[1])
                if eff_chord < 2.0:
                    continue
            min_sag = 3.2 if (is_charge_atom_to_bond or (is_short_bond_to_atom and electrons == 2)) else 1.8
            sagitta = min(eff_chord * 0.55, max(min_sag, k * eff_chord))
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
                            if d_own < 1.3:
                                hard_pen += 320.0 + (1.3 - d_own) * 60.0
                        continue
                    inner_samples = samples[2:-3] if dst.kind == "atom" else samples[2:-2]
                    for s_pt in inner_samples:
                        if _dist_to_rect(s_pt[0], s_pt[1], lb) < 0.8:
                            hard_pen += 120.0
                    continue
                for s_pt in samples:
                    d_lbl = _dist_to_rect(s_pt[0], s_pt[1], lb)
                    if d_lbl < lbl_clr:
                        hard_pen += 900.0 + (lbl_clr - d_lbl) * 60.0

            # 2. 检测压到电荷/偶极/自由基/加号等叠加框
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

            # 3. 检测穿共价键（覆盖全部共价键，含目标原子相连键如 3D 伞形 C–H 键的内部段 0.12<t<0.88 交叉与紧邻避让）
            poly = [pt_t] + samples + [pt_h]
            inc_clr = max(2.05, 0.14 * eff_bl)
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
                    for s_pt in samples:
                        d_b = _point_to_seg_dist(s_pt, bp1, bp2)
                        if d_b < bond_clr:
                            soft_pen += 75.0 + (bond_clr - d_b) * 15.0
                else:
                    bp1_in = (bp1[0] + 0.12 * (bp2[0] - bp1[0]), bp1[1] + 0.12 * (bp2[1] - bp1[1]))
                    bp2_in = (bp1[0] + 0.88 * (bp2[0] - bp1[0]), bp1[1] + 0.88 * (bp2[1] - bp1[1]))
                    for si in range(len(poly) - 1):
                        if _seg_intersect(poly[si], poly[si + 1], bp1_in, bp2_in):
                            hard_pen += 420.0
                            break
                    # 对入射键与完整弧采样点均检查 >= max(2.05, 0.14*bl) 安全间距，彻底杜绝箭弧掠过/切断 C–H 键
                    min_inc_d = min(_point_to_seg_dist(s_pt, bp1, bp2) for s_pt in poly)
                    if min_inc_d < inc_clr:
                        hard_pen += 220.0 + (inc_clr - min_inc_d) * 80.0
                    for s_pt in samples:
                        d_in = _point_to_seg_dist(s_pt, bp1_in, bp2_in)
                        if d_in < inc_clr:
                            hard_pen += 140.0 + (inc_clr - d_in) * 50.0

            # 4. 检测与已放置的其他弯箭头重叠
            for prev_arc in existing_arcs:
                same_origin = math.hypot(prev_arc.src_pt[0] - src.pt[0], prev_arc.src_pt[1] - src.pt[1]) < 3.0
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

            # 5. 外法线与教科书曲率偏好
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


def _solve_symmetric_homolysis_pair(
    ca0: MechCurvedArrowSpec,
    src0: _ResolvedCurvedEndpoint,
    dst0: _ResolvedCurvedEndpoint,
    ca1: MechCurvedArrowSpec,
    src1: _ResolvedCurvedEndpoint,
    dst1: _ResolvedCurvedEndpoint,
    *,
    fs: float,
) -> tuple[_ArcCandidate, _ArcCandidate] | None:
    """联合求解均裂双单电子鱼钩弯箭头，严格保证镜像对称（ΔR <= 0.1pt, Δchord <= 0.1pt, 尾中点对齐可见键中点）。"""
    scale = max(0.6, fs / 10.0)
    p0 = dst0.pt
    p1 = dst1.pt
    bx, by = p1[0] - p0[0], p1[1] - p0[1]
    bl = math.hypot(bx, by)
    if bl < 3.0:
        return None

    # 统一主方向 u 从 (左/上) 指向 (右/下)，确定对称法向 n（默认朝上 n.y < 0）
    u = (bx / bl, by / bl)
    n_a = (u[1], -u[0])
    n_b = (-u[1], u[0])
    n_up = n_a if (n_a[1] < n_b[1] - 1e-6 or (abs(n_a[1] - n_b[1]) <= 1e-6 and n_a[0] <= n_b[0])) else n_b
    n_dn = (-n_up[0], -n_up[1])

    s0 = normalize_curved_arrow_side(ca0.side)
    s1 = normalize_curved_arrow_side(ca1.side)
    if s0 in ("down", "below") and s1 in ("down", "below"):
        n = n_dn
    else:
        n = n_up

    # 可见键中点作为对称尾锚点
    mid = src0.pt
    # delta_along = 0.65 * scale -> 尾间距 = 1.30pt ∈ [0.6, 1.5]，垂直偏移 tail_gap = 1.00pt ∈ [0.8, 1.2]
    delta_along = min(0.95 * scale, max(0.60 * scale, 0.65 * scale))
    tail_gap = min(1.18 * scale, max(0.82 * scale, 1.00 * scale))

    # 确定两条箭头各沿 +u 还是 -u 方向发散
    dir0 = -1.0 if ((p0[0] - mid[0]) * u[0] + (p0[1] - mid[1]) * u[1]) < 0.0 else 1.0
    dir1 = -dir0
    tail0 = (mid[0] + dir0 * delta_along * u[0] + tail_gap * n[0], mid[1] + dir0 * delta_along * u[1] + tail_gap * n[1])
    tail1 = (mid[0] + dir1 * delta_along * u[0] + tail_gap * n[0], mid[1] + dir1 * delta_along * u[1] + tail_gap * n[1])

    def _head_clearance(dst: _ResolvedCurvedEndpoint) -> float:
        if dst.label_box is not None:
            # 沿纯法向 n 离出标签外框并留出清晰净空
            ax_n = abs(n[0])
            ay_n = abs(n[1])
            cands: list[float] = []
            if ax_n > 1e-6:
                cands.append((0.5 * dst.label_box.width) / ax_n)
            if ay_n > 1e-6:
                cands.append((0.5 * dst.label_box.height) / ay_n)
            return (min(cands) if cands else 0.5 * dst.label_box.height) + 1.6 * scale
        return 2.6 * scale

    r_h0 = _head_clearance(dst0)
    r_h1 = _head_clearance(dst1)
    # 若两端原子化学等价（如 Br-Br、Cl-Cl、O-O），强制完全一致的终点抬高保证严格镜像对称
    if dst0.atom_meta is not None and dst0.atom_meta == dst1.atom_meta:
        r_sym = max(r_h0, r_h1)
        r_h0 = r_h1 = r_sym

    head0 = (p0[0] + r_h0 * n[0], p0[1] + r_h0 * n[1])
    head1 = (p1[0] + r_h1 * n[0], p1[1] + r_h1 * n[1])

    chord0 = math.hypot(head0[0] - tail0[0], head0[1] - tail0[1])
    chord1 = math.hypot(head1[0] - tail1[0], head1[1] - tail1[1])
    if chord0 < 2.5 or chord1 < 2.5:
        return None

    k_raw = ca0.curvature if ca0.curvature is not None else (ca1.curvature if ca1.curvature is not None else 0.28)
    k = min(0.32, max(0.24, float(k_raw)))
    bb_pad = 3.2
    arc0 = _build_circular_arc(tail0, head0, n, k * chord0, bb_pad, n_samples=15)
    arc1 = _build_circular_arc(tail1, head1, n, k * chord1, bb_pad, n_samples=15)
    if arc0 is None or arc1 is None:
        return None

    c0 = _ArcCandidate(
        cx=arc0[0], cy=arc0[1], radius=arc0[2], start_rad=arc0[3], sweep_rad=arc0[4],
        tail=tail0, head=head0, mid=arc0[5], normal=n, bbox=arc0[6], samples=arc0[7], score=(0.0, 0.0),
    )
    c1 = _ArcCandidate(
        cx=arc1[0], cy=arc1[1], radius=arc1[2], start_rad=arc1[3], sweep_rad=arc1[4],
        tail=tail1, head=head1, mid=arc1[5], normal=n, bbox=arc1[6], samples=arc1[7], score=(0.0, 0.0),
    )
    return (c0, c1)


def _build_stage_curved_arrows(
    curved_arrows: list[MechCurvedArrowSpec],
    placed_units: list[_PlacedUnitGeom],
    extra_obstacle_boxes: list[Rect],
    fs: float,
    *,
    preset: StylePreset | None = None,
    eff_bl: float = 14.4,
) -> tuple[list, Rect | None, list[str]]:
    """在纯几何空间求解阶段内全部电子推动弯箭头，返回 SceneGraph 节点、联合包围盒与告警。"""
    if not curved_arrows:
        return [], None, []

    margin_w = preset.margin_width if preset is not None else 1.6
    items: list = []
    combined: Rect | None = None
    warnings: list[str] = []
    existing_arcs: list[_PlacedArcInfo] = []

    resolved_items: list[tuple[MechCurvedArrowSpec, _ResolvedCurvedEndpoint | None, _ResolvedCurvedEndpoint | None]] = []
    for ca in curved_arrows:
        src = _resolve_stage_endpoint(ca.from_ep, placed_units, margin_w=margin_w, fs=fs)
        dst = _resolve_stage_endpoint(ca.to_ep, placed_units, margin_w=margin_w, fs=fs)
        resolved_items.append((ca, src, dst))

    bond_fishhook_groups: dict[frozenset[tuple[int, int]], list[int]] = {}
    for idx_ca, (ca, src, dst) in enumerate(resolved_items):
        if ca.electrons == 1 and src is not None and dst is not None and src.kind == "bond" and dst.kind == "atom":
            if dst.incident_atoms.issubset(src.incident_atoms):
                bond_fishhook_groups.setdefault(frozenset(src.incident_atoms), []).append(idx_ca)

    presolved_arcs: dict[int, _ArcCandidate] = {}
    for bkey, idxs in bond_fishhook_groups.items():
        if len(idxs) == 2:
            i0, i1 = idxs
            ca0, src0, dst0 = resolved_items[i0]
            ca1, src1, dst1 = resolved_items[i1]
            if (
                src0 is not None
                and dst0 is not None
                and src1 is not None
                and dst1 is not None
                and (dst0.incident_atoms | dst1.incident_atoms) == bkey
                and dst0.incident_atoms != dst1.incident_atoms
            ):
                pair = _solve_symmetric_homolysis_pair(ca0, src0, dst0, ca1, src1, dst1, fs=fs)
                if pair is not None:
                    presolved_arcs[i0] = pair[0]
                    presolved_arcs[i1] = pair[1]

    for idx_ca, (ca, src, dst) in enumerate(resolved_items):
        if src is None or dst is None:
            missing = "起点" if src is None else "终点"
            warnings.append(f"弯箭头{missing}未能匹配到已落位原子或键，已跳过。")
            continue
        e_count = 1 if ca.electrons == 1 else 2
        if idx_ca in presolved_arcs:
            arc = presolved_arcs[idx_ca]
        else:
            arc = _pick_curved_arrow_arc(
                src,
                dst,
                electrons=e_count,
                side_hint=ca.side,
                curvature_hint=ca.curvature,
                placed_units=placed_units,
                extra_obstacle_boxes=extra_obstacle_boxes,
                existing_arcs=existing_arcs,
                eff_bl=eff_bl,
                preset=preset,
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
            cd_head = "HalfLeft" if arc.sweep_rad >= 0.0 else "HalfRight"

        bb = arc.bbox
        items.append(
            _CurvedArrowSceneItem(
                tail=arc.tail,
                head=arc.head,
                center=(arc.cx, arc.cy),
                radius=arc.radius,
                start_rad=arc.start_rad,
                sweep_rad=arc.sweep_rad,
                bbox=bb,
                electrons=e_count,
                cd_head=cd_head,
                tag_value=f"curved_arrow:{e_count}e:{cd_head}",
            )
        )
        combined = bb if combined is None else combined.union(bb)

        if ca.label:
            lx_off = arc.mid[0] - arc.cx
            ly_off = arc.mid[1] - arc.cy
            lnorm = math.hypot(lx_off, ly_off)
            if lnorm > 1e-4:
                lx = arc.mid[0] + (lx_off / lnorm) * 5.0
                ly = arc.mid[1] + (ly_off / lnorm) * 5.0
            else:
                lx, ly = arc.mid[0], arc.mid[1] - 5.0
            lbl_fs = max(6.5, fs - 2.0)
            items.append(
                _RichTextSceneItem(
                    kind="curved_label",
                    x=lx,
                    y=ly,
                    text=ca.label,
                    fs=lbl_fs,
                    just="Center",
                    base_face=0,
                    tag_value="curved_arrow_label",
                )
            )
            lw = max(8.0, text_width(ca.label, lbl_fs))
            lbox = Rect(lx - lw * 0.5, ly - lbl_fs, lx + lw * 0.5, ly + 2.0)
            combined = combined.union(lbox)

    return items, combined, warnings


@dataclass
class _StageScene:
    """纯几何机理阶段 SceneGraph（单次构图、无 dummy XML、支持纯坐标平移与边界缩放）。"""

    stage: MechStageSpec
    items: list
    struct_bbox: Rect
    bbox: Rect
    content_cx: float
    width: float
    top_span: float
    bot_base: float
    bot_span: float
    caption_lines: list[tuple[str, bool]]
    fs: float
    warnings: list[str] = field(default_factory=list)
    bracket_rect: Rect | None = None
    _captions_attached: bool = False

    def shift(self, dx: float, dy: float) -> None:
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return
        for it in self.items:
            it.shift(dx, dy)
        self.struct_bbox = self.struct_bbox.moved(dx, dy)
        self.bbox = self.bbox.moved(dx, dy)
        if self.bracket_rect is not None:
            self.bracket_rect = self.bracket_rect.moved(dx, dy)
        self.content_cx += dx

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        if abs(scale - 1.0) <= 1e-4:
            return
        for it in self.items:
            it.scale_around(ox, oy, scale)
        self.struct_bbox = _scale_rect(self.struct_bbox, ox, oy, scale)
        self.bbox = _scale_rect(self.bbox, ox, oy, scale)
        if self.bracket_rect is not None:
            self.bracket_rect = _scale_rect(self.bracket_rect, ox, oy, scale)
        self.content_cx = ox + (self.content_cx - ox) * scale

    def attach_captions(self, forced_caption_y: float | None = None) -> None:
        if self._captions_attached or not self.caption_lines:
            self._captions_attached = True
            return
        self._captions_attached = True
        base_lbl_y = self.struct_bbox.bottom + 8.5 + self.fs
        lbl_y = max(base_lbl_y, forced_caption_y) if forced_caption_y is not None else base_lbl_y
        for li, (line_txt, is_primary) in enumerate(self.caption_lines):
            ly = lbl_y + li * (self.fs + 2.5)
            l_fs = self.fs if is_primary else max(7.0, self.fs - 1.0)
            l_face = 1 if is_primary else 0
            self.items.append(
                _RichTextSceneItem(
                    kind="rich",
                    x=self.content_cx,
                    y=ly,
                    text=line_txt,
                    fs=l_fs,
                    just="Center",
                    base_face=l_face,
                )
            )
            lw = max(10.0, text_width(line_txt, l_fs))
            self.bbox = self.bbox.union(
                Rect(self.content_cx - lw / 2.0, ly - l_fs, self.content_cx + lw / 2.0, ly + 3.0)
            )

    def collect_atom_map_coords(self) -> dict[int, tuple[float, float]]:
        out: dict[int, tuple[float, float]] = {}
        for it in self.items:
            if isinstance(it, _FragmentSceneItem):
                for mk, xy in it.atom_map_coords.items():
                    out[mk] = xy
        return out

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        out: list[str] = []
        for it in self.items:
            out.extend(it.emit_xml(ids, preset))
        return out


@dataclass
class _MechDocumentScene:
    """整张机理图的顶层纯几何 SceneGraph：统一执行坐标平移/边界缩放，最后单次序列化为 CDXML。"""

    stage_order: list[str]
    stages: dict[str, _StageScene]
    inter_stage_items: list
    title_item: _RichTextSceneItem | None
    overall_rect: Rect

    def shift(self, dx: float, dy: float) -> None:
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return
        for st in self.stages.values():
            st.shift(dx, dy)
        for it in self.inter_stage_items:
            it.shift(dx, dy)
        if self.title_item is not None:
            self.title_item.shift(dx, dy)
        self.overall_rect = self.overall_rect.moved(dx, dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        if abs(scale - 1.0) <= 1e-4:
            return
        for st in self.stages.values():
            st.scale_around(ox, oy, scale)
        for it in self.inter_stage_items:
            it.scale_around(ox, oy, scale)
        if self.title_item is not None:
            self.title_item.scale_around(ox, oy, scale)
        self.overall_rect = _scale_rect(self.overall_rect, ox, oy, scale)

    def stage_boxes(self) -> dict[str, Rect]:
        return {sid: self.stages[sid].bbox for sid in self.stage_order}

    def atom_coords(self) -> dict[str, dict[int, tuple[float, float]]]:
        return {sid: self.stages[sid].collect_atom_map_coords() for sid in self.stage_order}

    def emit_group_xml(self, ids, preset: StylePreset) -> str:
        body_parts: list[str] = []
        if self.title_item is not None:
            body_parts.extend(self.title_item.emit_xml(ids, preset))
        coord_tags_seen: list[str] = []
        for sid in self.stage_order:
            st_sc = self.stages[sid]
            for it in st_sc.items:
                if isinstance(it, _FragmentSceneItem) and it.coord_tag and it.coord_tag not in coord_tags_seen:
                    coord_tags_seen.append(it.coord_tag)
            body_parts.extend(st_sc.emit_xml(ids, preset))
        for it in self.inter_stage_items:
            body_parts.extend(it.emit_xml(ids, preset))
        r = self.overall_rect
        coord_grp_tags = "".join(_coord_tag(next(ids), ct) for ct in coord_tags_seen)
        return (
            f'<group id="{next(ids)}" BoundingBox="{_fmt(r.left)} {_fmt(r.top)} '
            f'{_fmt(r.right)} {_fmt(r.bottom)}">'
            f'{"".join(body_parts)}'
            f'{_mech_tag(next(ids), "block")}'
            f"{coord_grp_tags}"
            f"</group>"
        )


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


def _format_bracket_charge(net_chg: int) -> str:
    if net_chg == 0:
        return ""
    if net_chg == -1:
        return "\u2212"
    if net_chg == 1:
        return "+"
    if net_chg < -1:
        return f"{abs(net_chg)}\u2212"
    return f"{net_chg}+"


_ARROW_ION_TOKEN_RE = re.compile(
    r"^(?P<op>[+-])?\s*(?P<ion>(?:H3O|OH2|OH|HO|NH4|NH2|CH3O|MeO|EtO|t-?BuO|CN|OAc|AcO|OTf|OTs|OMs|"
    r"BF4|PF6|NO3|HSO4|HCO3|CO3|SO4|PO4|ClO4|RCOO|ArO|PhO|RS|HS|SH|H|F|Cl|Br|I|e|"
    r"Na|K|Li|Mg|Ca|Zn|Fe|Cu|Ag|Pd|Ni|Ir|Ru|Pt|Au))(?P<mag>\d*)(?P<sgn>[+-])$"
)
_ARROW_SUP_SUB_TRANS = str.maketrans({
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u207a": "+",
    "\u207b": "-",
    "\u2070": "0",
    "\u00b9": "1",
    "\u00b2": "2",
    "\u00b3": "3",
    "\u2074": "4",
    "\u2075": "5",
    "\u2076": "6",
    "\u2077": "7",
    "\u2078": "8",
    "\u2079": "9",
    "\u2080": "0",
    "\u2081": "1",
    "\u2082": "2",
    "\u2083": "3",
    "\u2084": "4",
    "\u2085": "5",
    "\u2086": "6",
    "\u2087": "7",
    "\u2088": "8",
    "\u2089": "9",
})


def _parse_arrow_charge_delta(reagents: list[str], conditions: list[str]) -> int:
    """解析反应箭头条件中显式增减的离子电荷净变化（如 '- Br-' -> +1、'- H+' -> -1、'+ OH-' -> -1、'+ H+' -> +1）。"""
    delta = 0
    for raw in list(reagents or ()) + list(conditions or ()):
        norm = str(raw or "").translate(_ARROW_SUP_SUB_TRANS).strip()
        if not norm:
            continue
        for seg in re.split(r"[,;，；]", norm):
            tok = seg.strip()
            if not tok:
                continue
            m = _ARROW_ION_TOKEN_RE.fullmatch(tok)
            if not m:
                continue
            mag = int(m.group("mag")) if m.group("mag") else 1
            q = mag if m.group("sgn") == "+" else -mag
            if m.group("op") == "-":
                delta -= q
            else:
                delta += q
    return delta


def _effective_bracket_charge(stage: MechStageSpec) -> str:
    kind = normalize_mech_stage_kind(stage.kind)
    bc = _normalize_bracket_charge(stage.bracket_charge)
    if not bc:
        if kind == "ts":
            net_chg = sum(
                a.charge
                for u in stage.units
                if not u.is_placeholder and u.mol.atoms
                for a in u.mol.atoms
            )
            return _format_bracket_charge(net_chg)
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


def _stage_net_charge(stage: MechStageSpec) -> int | None:
    """计算阶段已知净电荷（无非占位符原子时返回 None；优先原子形式电荷和，若为 0 且有 bracket_charge 则取括号电荷）。"""
    non_ph = [u for u in stage.units if not u.is_placeholder and u.mol.atoms]
    if not non_ph:
        bc = _normalize_bracket_charge(stage.bracket_charge)
        return _parse_bracket_charge_int(bc) if bc else None
    if normalize_mech_stage_kind(stage.kind) == "resonance":
        non_ph = [non_ph[0]]
    atom_sum = sum(a.charge for u in non_ph for a in u.mol.atoms)
    if atom_sum != 0:
        return atom_sum
    bc = _normalize_bracket_charge(stage.bracket_charge)
    if bc:
        parsed = _parse_bracket_charge_int(bc)
        if parsed is not None:
            return parsed
    return 0


def _infer_ts_conserved_charges(
    ordered_stages: list[MechStageSpec],
    arrows: list[MechArrowSpec],
) -> list[MechStageSpec]:
    """为缺失显式 bracket_charge 的过渡态 stage 自动推算守恒净电荷（先取自身形式电荷和，为 0 时按前后步骤箭头电荷守恒反推并交叉校验）。"""
    by_id = {st.id: st for st in ordered_stages}
    in_arrows: dict[str, list[MechArrowSpec]] = {st.id: [] for st in ordered_stages}
    out_arrows: dict[str, list[MechArrowSpec]] = {st.id: [] for st in ordered_stages}
    for ar in arrows:
        if ar.from_stage in by_id and ar.to_stage in by_id:
            in_arrows[ar.to_stage].append(ar)
            out_arrows[ar.from_stage].append(ar)

    out: list[MechStageSpec] = []
    for st in ordered_stages:
        if normalize_mech_stage_kind(st.kind) != "ts" or _normalize_bracket_charge(st.bracket_charge):
            out.append(st)
            continue
        atom_sum = sum(
            a.charge
            for u in st.units
            if not u.is_placeholder and u.mol.atoms
            for a in u.mol.atoms
        )
        inferred_q = atom_sum
        if inferred_q == 0:
            q_from_cands: list[int] = []
            for ar in in_arrows.get(st.id, ()):
                src_q = _stage_net_charge(by_id[ar.from_stage])
                if src_q is not None:
                    q_from_cands.append(src_q + _parse_arrow_charge_delta(ar.reagents_above, ar.conditions_below))
            q_to_cands: list[int] = []
            for ar in out_arrows.get(st.id, ()):
                dst_q = _stage_net_charge(by_id[ar.to_stage])
                if dst_q is not None:
                    q_to_cands.append(dst_q - _parse_arrow_charge_delta(ar.reagents_above, ar.conditions_below))

            q_from = q_from_cands[0] if q_from_cands else None
            q_to = q_to_cands[0] if q_to_cands else None
            if q_from is not None:
                inferred_q = q_from
            elif q_to is not None:
                inferred_q = q_to

        bc_str = _format_bracket_charge(inferred_q)
        if bc_str:
            out.append(
                MechStageSpec(
                    id=st.id,
                    kind=st.kind,
                    units=st.units,
                    label=st.label,
                    sublabel=st.sublabel,
                    annotations=st.annotations,
                    curved_arrows=st.curved_arrows,
                    bracket_charge=bc_str,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                    coord_template=st.coord_template,
                    template_params=st.template_params,
                )
            )
        else:
            out.append(st)
    return out


def _auto_populate_sn2_ts_deltas(
    ordered_stages: list[MechStageSpec],
) -> list[MechStageSpec]:
    """对共线 SN2 碳过渡态 stage（中心 C 连接 2 条共线 partial 键），若未提供或未能匹配 δ± 标注，
    自动在方括号内为亲核体（δ−）、中心碳（δ+）与离去基（δ−）补齐精确偶极标注。"""
    out: list[MechStageSpec] = []
    for st in ordered_stages:
        if normalize_mech_stage_kind(st.kind) != "ts":
            out.append(st)
            continue
        new_units = list(st.units)
        new_annots = list(st.annotations)
        changed = False
        for sp_idx, u in enumerate(st.units):
            if u.is_placeholder or len(u.mol.atoms) < 3:
                continue
            atoms = u.mol.atoms
            pb_adj: dict[int, list[tuple[int, str]]] = {}
            for b in u.mol.bonds:
                if b.partial:
                    pb_adj.setdefault(b.a, []).append((b.b, b.partial))
                    pb_adj.setdefault(b.b, []).append((b.a, b.partial))
            target_triple: tuple[int, int, int] | None = None
            for c_idx, pn in pb_adj.items():
                if len(pn) != 2 or atoms[c_idx].z != 6:
                    continue
                (i1, k1), (i2, k2) = pn[0], pn[1]
                v1x, v1y = atoms[i1].x - atoms[c_idx].x, atoms[i1].y - atoms[c_idx].y
                v2x, v2y = atoms[i2].x - atoms[c_idx].x, atoms[i2].y - atoms[c_idx].y
                d1, d2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if d1 < 1e-4 or d2 < 1e-4:
                    continue
                cos_ang = (v1x * v2x + v1y * v2y) / (d1 * d2)
                if cos_ang > -0.75:
                    continue
                if k1 == "forming" and k2 == "breaking":
                    nuc_idx, lg_idx = i1, i2
                elif k2 == "forming" and k1 == "breaking":
                    nuc_idx, lg_idx = i2, i1
                else:
                    nuc_idx, lg_idx = (i1, i2) if atoms[i1].x <= atoms[i2].x else (i2, i1)
                target_triple = (nuc_idx, c_idx, lg_idx)
                break
            if target_triple is None:
                continue
            nuc_idx, c_idx, lg_idx = target_triple
            amap_set = {a.atom_map for a in atoms if a.atom_map > 0}
            has_matched_delta = any(
                an.species_index == sp_idx
                and an.symbol in ("delta_plus", "delta_minus")
                and an.atom_map > 0
                and an.atom_map in amap_set
                for an in new_annots
            )
            if has_matched_delta:
                continue
            # 确保 nuc / c / lg 拥有非零唯一 atom_map（非破坏式克隆）
            used_maps = set(amap_set)
            next_m = 1

            def _alloc_map() -> int:
                nonlocal next_m
                while next_m in used_maps:
                    next_m += 1
                used_maps.add(next_m)
                return next_m

            nuc_m = atoms[nuc_idx].atom_map or _alloc_map()
            c_m = atoms[c_idx].atom_map or _alloc_map()
            lg_m = atoms[lg_idx].atom_map or _alloc_map()
            if len({nuc_m, c_m, lg_m}) < 3:
                nuc_m, c_m, lg_m = _alloc_map(), _alloc_map(), _alloc_map()
            if (
                atoms[nuc_idx].atom_map != nuc_m
                or atoms[c_idx].atom_map != c_m
                or atoms[lg_idx].atom_map != lg_m
            ):
                cloned_atoms = [
                    Atom2D(
                        z=a.z,
                        symbol=a.symbol,
                        x=a.x,
                        y=a.y,
                        h=a.h,
                        charge=a.charge,
                        radical=a.radical,
                        atom_map=(
                            nuc_m if ai == nuc_idx else (c_m if ai == c_idx else (lg_m if ai == lg_idx else a.atom_map))
                        ),
                        isotope=getattr(a, "isotope", 0),
                        color=getattr(a, "color", None),
                        label=getattr(a, "label", ""),
                        ignore_warnings=getattr(a, "ignore_warnings", False),
                    )
                    for ai, a in enumerate(atoms)
                ]
                cloned_mol = Mol2D(
                    cloned_atoms,
                    list(u.mol.bonds),
                    name=u.mol.name,
                    sub=u.mol.sub,
                    formula=u.mol.formula,
                    coord_tag=getattr(u.mol, "coord_tag", ""),
                    extra_labels=list(getattr(u.mol, "extra_labels", []) or []),
                    bracket_charge=getattr(u.mol, "bracket_charge", ""),
                )
                new_units[sp_idx] = Unit(
                    mol=cloned_mol,
                    smiles=u.smiles,
                    source=u.source,
                    formula=u.formula,
                    mw=u.mw,
                    warnings=list(u.warnings),
                    is_placeholder=u.is_placeholder,
                    query=u.query,
                )
            # 清理当前物种未匹配上的失效 δ± 标注，再挂载标准 SN2 三点 δ− / δ+ / δ−
            new_annots = [
                an for an in new_annots
                if not (an.species_index == sp_idx and an.symbol in ("delta_plus", "delta_minus"))
            ]
            new_annots.extend([
                MechAnnotationSpec("delta_minus", nuc_m, species_index=sp_idx, position="auto"),
                MechAnnotationSpec("delta_plus", c_m, species_index=sp_idx, position="auto"),
                MechAnnotationSpec("delta_minus", lg_m, species_index=sp_idx, position="auto"),
            ])
            changed = True
        if changed:
            out.append(
                MechStageSpec(
                    id=st.id,
                    kind=st.kind,
                    units=new_units,
                    label=st.label,
                    sublabel=st.sublabel,
                    annotations=new_annots,
                    curved_arrows=st.curved_arrows,
                    bracket_charge=st.bracket_charge,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                    coord_template=st.coord_template,
                    template_params=st.template_params,
                )
            )
        else:
            out.append(st)
    return out


def _detect_closed_shell_ts_ids(
    ordered_stages: list[MechStageSpec],
    arrows: list[MechArrowSpec],
) -> set[str]:
    """识别闭壳层/离子型过渡态 stage（含 δ±、括号电荷、形式电荷，或相连的反应物/产物阶段无自由基）。"""
    by_id = {st.id: st for st in ordered_stages}
    nbr_ids: dict[str, set[str]] = {st.id: set() for st in ordered_stages}
    for ar in arrows:
        if ar.from_stage in by_id and ar.to_stage in by_id:
            nbr_ids[ar.from_stage].add(ar.to_stage)
            nbr_ids[ar.to_stage].add(ar.from_stage)

    def _stage_has_radical(s: MechStageSpec) -> bool:
        return any(
            (not u.is_placeholder) and any(a.radical > 0 for a in u.mol.atoms)
            for u in s.units
        )

    closed: set[str] = set()
    for st in ordered_stages:
        if normalize_mech_stage_kind(st.kind) != "ts":
            continue
        has_delta = any(an.symbol in ("delta_plus", "delta_minus") for an in st.annotations)
        has_bchg = bool(_effective_bracket_charge(st))
        has_formal = any(
            (not u.is_placeholder) and any(a.charge != 0 for a in u.mol.atoms)
            for u in st.units
        )
        connected = [
            by_id[nid] for nid in nbr_ids.get(st.id, ())
            if any(not u.is_placeholder and u.mol.atoms for u in by_id[nid].units)
        ]
        connected_non_radical = bool(connected) and all(not _stage_has_radical(nb) for nb in connected)
        if has_delta or has_bchg or has_formal or connected_non_radical:
            closed.add(st.id)
    return closed


def _mirror_unit_horizontal(u: Unit) -> Unit:
    """无副作用地沿质心水平镜像单个 Unit 的 2D 坐标（用于 SN2 背面进攻 Walden 构型翻转产物 HO—CH3）。"""
    if u.is_placeholder or not u.mol.atoms:
        return u
    xs = [a.x for a in u.mol.atoms]
    cx = 0.5 * (min(xs) + max(xs))
    new_atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=2.0 * cx - a.x,
            y=a.y,
            h=a.h,
            charge=a.charge,
            radical=a.radical,
            atom_map=a.atom_map,
            isotope=getattr(a, "isotope", 0),
            color=getattr(a, "color", None),
            label=getattr(a, "label", ""),
            ignore_warnings=getattr(a, "ignore_warnings", False),
        )
        for a in u.mol.atoms
    ]
    new_bonds = [
        Bond2D(
            a=b.a,
            b=b.b,
            order=b.order,
            stereo=b.stereo,
            partial=b.partial,
            display=getattr(b, "display", ""),
            color=getattr(b, "color", None),
        )
        for b in u.mol.bonds
    ]
    new_extra = [
        (2.0 * cx - lx, ly, lt, lf, lr)
        for lx, ly, lt, lf, lr in (getattr(u.mol, "extra_labels", []) or [])
    ]
    new_mol = Mol2D(
        new_atoms,
        new_bonds,
        name=u.mol.name,
        sub=u.mol.sub,
        formula=u.mol.formula,
        coord_tag=getattr(u.mol, "coord_tag", ""),
        extra_labels=new_extra,
        bracket_charge=getattr(u.mol, "bracket_charge", ""),
    )
    return Unit(
        mol=new_mol,
        smiles=u.smiles,
        source=u.source,
        formula=u.formula,
        mw=u.mw,
        warnings=list(u.warnings),
        is_placeholder=u.is_placeholder,
        query=u.query,
    )


def _build_walden_3d_methyl_unit(
    u: Unit,
    c_idx: int,
    x_idx: int,
    *,
    x_on_right: bool,
    bond_length: float = 14.4,
) -> Unit:
    """将 2 重原子甲基物种（CH3—X 或 Nu—CH3）展开为 3D 楔形/虚楔伞形四面体构型（Walden 翻转对比）。

    - x_on_right=True（反应物 H3C—X）：X 水平向右 (+BL, 0)，3 个显式 H 向左呈伞形（-112° 平面内, +128° 实楔, -158° 虚楔）
    - x_on_right=False（产物 Nu—CH3）：Nu 水平向左 (-BL, 0)，3 个显式 H 向右呈严格镜像伞形（-68° 平面内, +52° 实楔, -22° 虚楔）
    """
    bl = float(bond_length) if bond_length and bond_length > 0 else 14.4
    c_a = u.mol.atoms[c_idx]
    x_a = u.mol.atoms[x_idx]
    atoms: list[Atom2D] = [
        Atom2D(
            z=6,
            symbol="C",
            x=0.0,
            y=0.0,
            h=0,
            charge=c_a.charge,
            radical=0,
            atom_map=c_a.atom_map,
            isotope=getattr(c_a, "isotope", 0),
            color=getattr(c_a, "color", None),
        ),
        Atom2D(
            z=x_a.z,
            symbol=x_a.symbol,
            x=(bl if x_on_right else -bl),
            y=0.0,
            h=x_a.h,
            charge=x_a.charge,
            radical=x_a.radical,
            atom_map=x_a.atom_map,
            isotope=getattr(x_a, "isotope", 0),
            color=getattr(x_a, "color", None),
            label=getattr(x_a, "label", ""),
            ignore_warnings=getattr(x_a, "ignore_warnings", False),
        ),
    ]
    bonds: list[Bond2D] = [Bond2D(a=0, b=1, order=1)]
    if x_on_right:
        h_specs = [
            (-122.0, None, ""),
            (118.0, "wedge", "WedgeBegin"),
            (166.0, "hash", "WedgedHashBegin"),
        ]
    else:
        h_specs = [
            (-58.0, None, ""),
            (62.0, "wedge", "WedgeBegin"),
            (14.0, "hash", "WedgedHashBegin"),
        ]
    for deg, st, disp in h_specs:
        rad = math.radians(deg)
        h_idx = len(atoms)
        atoms.append(
            Atom2D(
                z=1,
                symbol="H",
                x=bl * math.cos(rad),
                y=bl * math.sin(rad),
                h=0,
                charge=0,
                radical=0,
            )
        )
        bonds.append(Bond2D(a=0, b=h_idx, order=1, stereo=st, display=disp))

    new_mol = Mol2D(
        atoms,
        bonds,
        name=u.mol.name,
        sub=u.mol.sub,
        formula=u.mol.formula,
        coord_tag=getattr(u.mol, "coord_tag", ""),
        extra_labels=list(getattr(u.mol, "extra_labels", []) or []),
        bracket_charge=getattr(u.mol, "bracket_charge", ""),
    )
    return Unit(
        mol=new_mol,
        smiles=u.smiles,
        source=u.source,
        formula=u.formula,
        mw=u.mw,
        warnings=list(u.warnings),
        is_placeholder=u.is_placeholder,
        query=u.query,
    )


def _apply_sn2_walden_inversion(
    ordered_stages: list[MechStageSpec],
    arrows: list[MechArrowSpec],
    *,
    expand_walden_3d: bool = False,
    bond_length: float = 14.4,
) -> list[MechStageSpec]:
    """检测从左侧背面进攻甲基底物（CH3—X）的 SN2 路径：
    - 默认模式（expand_walden_3d=False）：将下游 2 重原子取代产物水平镜像为 Nu—CH3（如 HO—CH3）；
    - 3D 伞形模式（expand_walden_3d=True）：将反应物 CH3—X 展开为朝左 3D 伞形四面体，产物 Nu—CH3 展开为朝右镜像 3D 伞形四面体。
    """
    if len(ordered_stages) < 2:
        return ordered_stages

    by_id = {st.id: st for st in ordered_stages}
    out_adj: dict[str, list[str]] = {st.id: [] for st in ordered_stages}
    in_adj: dict[str, list[str]] = {st.id: [] for st in ordered_stages}
    for ar in arrows:
        if ar.from_stage in by_id and ar.to_stage in by_id:
            out_adj[ar.from_stage].append(ar.to_stage)
            in_adj[ar.to_stage].append(ar.from_stage)

    # 收集左侧亲核进攻特征：(src_stage_id, src_kind, nuc_map, nuc_z, c_map, lg_z)
    left_attacks: list[tuple[str, str, int, int, int, int]] = []
    for st in ordered_stages:
        kind = normalize_mech_stage_kind(st.kind)
        if kind == "ts":
            for u in st.units:
                if u.is_placeholder or len(u.mol.atoms) < 3:
                    continue
                atoms = u.mol.atoms
                pb_nbrs: dict[int, list[int]] = {}
                cov_nbrs: dict[int, list[int]] = {}
                for b in u.mol.bonds:
                    if b.partial:
                        pb_nbrs.setdefault(b.a, []).append(b.b)
                        pb_nbrs.setdefault(b.b, []).append(b.a)
                    else:
                        cov_nbrs.setdefault(b.a, []).append(b.b)
                        cov_nbrs.setdefault(b.b, []).append(b.a)
                for c_idx, pn in pb_nbrs.items():
                    if len(pn) != 2 or atoms[c_idx].z != 6:
                        continue
                    c_cov = cov_nbrs.get(c_idx, [])
                    heavy_cov = [j for j in c_cov if atoms[j].z > 1]
                    h_total = atoms[c_idx].h + sum(1 for j in c_cov if atoms[j].z == 1)
                    if heavy_cov or h_total != 3:
                        continue
                    i1, i2 = pn[0], pn[1]
                    left_i, right_i = (i1, i2) if atoms[i1].x <= atoms[i2].x else (i2, i1)
                    if atoms[left_i].x < atoms[c_idx].x - 1.0 and atoms[right_i].x > atoms[c_idx].x + 1.0:
                        left_attacks.append(
                            (st.id, "ts", atoms[left_i].atom_map, atoms[left_i].z, atoms[c_idx].atom_map, atoms[right_i].z)
                        )
        elif kind == "species" and len(st.units) >= 2:
            u0, u1 = st.units[0], st.units[1]
            if u0.is_placeholder or u1.is_placeholder or not u0.mol.atoms or not u1.mol.atoms:
                continue
            h0 = [i for i, a in enumerate(u0.mol.atoms) if a.z > 1]
            h1 = [i for i, a in enumerate(u1.mol.atoms) if a.z > 1]
            if len(h0) == 1 and len(h1) == 2:
                nuc_a = u0.mol.atoms[h0[0]]
                a1_0, a1_1 = u1.mol.atoms[h1[0]], u1.mol.atoms[h1[1]]
                if a1_0.z == 6 and a1_0.h == 3 and a1_1.z != 6:
                    c_a, lg_a = a1_0, a1_1
                elif a1_1.z == 6 and a1_1.h == 3 and a1_0.z != 6:
                    c_a, lg_a = a1_1, a1_0
                else:
                    continue
                if nuc_a.z != 6 or nuc_a.charge < 0:
                    left_attacks.append((st.id, "species", nuc_a.atom_map, nuc_a.z, c_a.atom_map, lg_a.z))

    if not left_attacks:
        return ordered_stages

    # 找每个攻击源下游可达的产物阶段，以及上游反应物阶段（供 expand_walden_3d 展开反应物 3D 伞形）
    stage_idx = {st.id: idx for idx, st in enumerate(ordered_stages)}
    target_attacks: dict[str, list[tuple[int, int, int, int]]] = {}
    reactant_attacks: dict[str, list[tuple[int, int, int, int]]] = {}
    for src_id, src_kind, nuc_map, nuc_z, c_map, lg_z in left_attacks:
        reachable: set[str] = set()
        if any(out_adj.values()):
            q: deque[str] = deque(out_adj.get(src_id, ()))
            while q:
                cur = q.popleft()
                if cur in reachable:
                    continue
                reachable.add(cur)
                for nxt in out_adj.get(cur, ()):
                    if nxt not in reachable:
                        q.append(nxt)
        else:
            s_pos = stage_idx[src_id]
            for st in ordered_stages[s_pos + 1 :]:
                reachable.add(st.id)
        for rid in reachable:
            target_attacks.setdefault(rid, []).append((nuc_map, nuc_z, c_map, lg_z))

        if expand_walden_3d:
            if src_kind == "species":
                reactant_attacks.setdefault(src_id, []).append((nuc_map, nuc_z, c_map, lg_z))
            else:
                upstream: set[str] = set()
                if any(in_adj.values()):
                    qb: deque[str] = deque(in_adj.get(src_id, ()))
                    while qb:
                        cur = qb.popleft()
                        if cur in upstream:
                            continue
                        upstream.add(cur)
                        for prv in in_adj.get(cur, ()):
                            if prv not in upstream:
                                qb.append(prv)
                else:
                    s_pos = stage_idx[src_id]
                    for st in ordered_stages[:s_pos]:
                        upstream.add(st.id)
                for uid in upstream:
                    reactant_attacks.setdefault(uid, []).append((nuc_map, nuc_z, c_map, lg_z))

    out: list[MechStageSpec] = []
    for st in ordered_stages:
        if normalize_mech_stage_kind(st.kind) != "species":
            out.append(st)
            continue
        prod_attacks = target_attacks.get(st.id)
        reac_attacks = reactant_attacks.get(st.id) if expand_walden_3d else None
        if not prod_attacks and not reac_attacks:
            out.append(st)
            continue

        new_units: list[Unit] = []
        changed = False
        for u in st.units:
            if u.is_placeholder or not u.mol.atoms:
                new_units.append(u)
                continue
            heavy = [i for i, a in enumerate(u.mol.atoms) if a.z > 1]
            if len(heavy) != 2 or not any(not b.partial for b in u.mol.bonds):
                new_units.append(u)
                continue
            i0, i1 = heavy[0], heavy[1]
            a0, a1 = u.mol.atoms[i0], u.mol.atoms[i1]
            if a0.z == 6 and a0.h == 3 and a1.z != 6:
                c_i, x_i, c_a, x_a = i0, i1, a0, a1
            elif a1.z == 6 and a1.h == 3 and a0.z != 6:
                c_i, x_i, c_a, x_a = i1, i0, a1, a0
            else:
                new_units.append(u)
                continue

            did_unit = False
            if prod_attacks:
                matched_prod = False
                for nuc_map, nuc_z, c_map, lg_z in prod_attacks:
                    if x_a.z != nuc_z:
                        continue
                    if nuc_map > 0 and x_a.atom_map > 0 and x_a.atom_map != nuc_map:
                        continue
                    if c_map > 0 and c_a.atom_map > 0 and c_a.atom_map != c_map:
                        continue
                    if x_a.z == lg_z and not (nuc_map > 0 and x_a.atom_map == nuc_map):
                        continue
                    matched_prod = True
                    break
                if matched_prod:
                    if expand_walden_3d:
                        new_units.append(
                            _build_walden_3d_methyl_unit(u, c_i, x_i, x_on_right=False, bond_length=bond_length)
                        )
                        changed = True
                        did_unit = True
                    elif c_a.x < x_a.x - 0.5:
                        new_units.append(_mirror_unit_horizontal(u))
                        changed = True
                        did_unit = True

            if not did_unit and reac_attacks:
                matched_reac = False
                for _, _, c_map, lg_z in reac_attacks:
                    if x_a.z != lg_z:
                        continue
                    if c_map > 0 and c_a.atom_map > 0 and c_a.atom_map != c_map:
                        continue
                    matched_reac = True
                    break
                if matched_reac:
                    new_units.append(
                        _build_walden_3d_methyl_unit(u, c_i, x_i, x_on_right=True, bond_length=bond_length)
                    )
                    changed = True
                    did_unit = True

            if not did_unit:
                new_units.append(u)

        if changed:
            out.append(
                MechStageSpec(
                    id=st.id,
                    kind=st.kind,
                    units=new_units,
                    label=st.label,
                    sublabel=st.sublabel,
                    annotations=st.annotations,
                    curved_arrows=st.curved_arrows,
                    bracket_charge=st.bracket_charge,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                    coord_template=st.coord_template,
                    template_params=st.template_params,
                )
            )
        else:
            out.append(st)
    return out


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


def _extract_stage_arrow_occupied_dirs(
    stage: MechStageSpec,
) -> dict[int, dict[int, list[tuple[float, float]]]]:
    """根据阶段内弯箭头端点与走向提示，预先生成每个原子被弯箭头占用的发射/落点象限向量（供叠加原语联合避让）。"""
    out: dict[int, dict[int, list[tuple[float, float]]]] = {}
    if not stage.curved_arrows or normalize_mech_stage_kind(stage.kind) == "ts":
        return out
    side_vec_map = {
        "up": (0.0, -1.0),
        "above": (0.0, -1.0),
        "down": (0.0, 1.0),
        "below": (0.0, 1.0),
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
    }

    def _match_atoms(ep: MechCurvedArrowEndpoint) -> list[tuple[int, int]]:
        hits: list[tuple[int, int]] = []
        for sp_idx, u in enumerate(stage.units):
            if u.is_placeholder or not u.mol.atoms:
                continue
            if ep.species_index is not None and ep.species_index != sp_idx:
                continue
            m = match_mechanism_endpoint(
                u.mol,
                kind=ep.kind,
                atom_map=ep.atom_map,
                bond_maps=ep.bond_maps,
                smarts=ep.smarts,
                smarts_index=ep.smarts_index,
                smarts_index2=ep.smarts_index2,
                site=ep.site,
                occurrence=ep.occurrence,
            )
            if m is not None:
                _, idxs = m
                for ai in idxs:
                    hits.append((sp_idx, ai))
                break
        return hits

    for ca in stage.curved_arrows:
        nside = normalize_curved_arrow_side(ca.side)
        hint_v = side_vec_map.get(nside, (0.0, -1.0))
        for sp_idx, ai in _match_atoms(ca.from_ep) + _match_atoms(ca.to_ep):
            out.setdefault(sp_idx, {}).setdefault(ai, []).append(hint_v)
    return out


def _build_stage_scene(
    stage: MechStageSpec,
    fs: float,
    native_labels: bool,
    preset: StylePreset,
    eff_bl: float,
    *,
    sep_pad: float = 8.0,
    res_arrow_len: float = 36.0,
    res_gap_override: float | None = None,
    charge_style: str = "superscript",
    is_closed_shell_ts: bool = False,
) -> _StageScene:
    """单阶段纯几何 SceneGraph 构建器（一次建图完成测量、弯箭头避障与方括号包裹，零 dummy XML）。"""
    eff_cs = normalize_charge_style(charge_style) or "superscript"
    kind = normalize_mech_stage_kind(stage.kind)
    has_bracket = kind in ("ts", "resonance")
    is_ts = kind == "ts"
    eff_bchg = _effective_bracket_charge(stage)
    routed_annots = _route_stage_annotations(stage, is_ts=is_ts)
    arrow_occ_by_sp = _extract_stage_arrow_occupied_dirs(stage)

    has_overlays = bool(
        routed_annots
        or any((not u.is_placeholder) and any(a.charge or a.radical for a in u.mol.atoms) for u in stage.units)
    )
    res_gap = res_gap_override if res_gap_override is not None else (12.0 if has_overlays else 10.0)
    plus_w = 7.0
    plus_slot = 2.0 * sep_pad + plus_w
    item_gap = 12.0

    # 1. 为每个物种单次构建纯几何片段（局部坐标原点），零重复建图
    unit_rects = [_unit_struct_rect(u) for u in stage.units]
    built_units: list[tuple[Unit, Rect, _FragmentSceneItem | None, list, Rect, _PlacedUnitGeom | None]] = []
    for sp_idx, (u, ur) in enumerate(zip(stage.units, unit_rects)):
        if u.is_placeholder or not u.mol.atoms:
            built_units.append((u, ur, None, [], ur, None))
        else:
            frag_item, ov_items, cbox, pgeom = _build_fragment_scene(
                u.mol,
                0.0,
                0.0,
                fs,
                native_labels,
                preset,
                eff_bl,
                species_index=sp_idx,
                is_ts=is_ts,
                is_closed_shell_ts=is_closed_shell_ts,
                has_bracket_charge=bool(eff_bchg),
                show_formal_charges=stage.show_formal_charges,
                show_radicals=stage.show_radicals,
                extra_annotations=routed_annots.get(sp_idx, []),
                prefer_ho_left=(kind == "species" and sp_idx == 0 and len(stage.units) >= 2),
                charge_style=eff_cs,
                arrow_occupied_dirs=arrow_occ_by_sp.get(sp_idx),
            )
            built_units.append((u, ur, frag_item, ov_items, cbox, pgeom))

    unit_boxes = [entry[4] for entry in built_units]
    if kind == "resonance" and len(stage.units) >= 2:
        inner_w = sum(b.width for b in unit_boxes) + (len(unit_boxes) - 1) * (res_arrow_len + 2.0 * res_gap)
    elif kind == "species" and len(stage.units) >= 2:
        inner_w = sum(b.width for b in unit_boxes) + (len(unit_boxes) - 1) * plus_slot
    else:
        inner_w = sum(b.width for b in unit_boxes) + max(0, len(unit_boxes) - 1) * item_gap

    mark_dx = preset.ratio("bracket_mark_dx_bl", 0.20) * eff_bl
    bchg_after_ts_dx = max(mark_dx + max(4.6, 0.46 * fs), preset.ratio("bracket_charge_dx_after_ts_bl", 0.48) * eff_bl)
    if has_bracket:
        if is_ts and eff_bchg:
            right_mark_pad = bchg_after_ts_dx + 6.8
        elif is_ts or eff_bchg:
            right_mark_pad = mark_dx + 6.7
        else:
            right_mark_pad = 0.0
    else:
        right_mark_pad = 0.0

    content_cx = -right_mark_pad / 2.0
    cur_x = content_cx - inner_w / 2.0

    items: list = []
    inner_bbox: Rect | None = None
    placed_geoms: list[_PlacedUnitGeom] = []
    extra_ca_obstacles: list[Rect] = []
    stage_warnings: list[str] = []

    for sp_idx, (u, ur, frag_item, ov_items, ub, pgeom) in enumerate(built_units):
        if frag_item is None or pgeom is None:
            u_cx = cur_x + ur.width / 2.0
            disp = f"[{_format_chem_label(u.name) or 'Species'}]"
            items.append(
                _RichTextSceneItem(
                    kind="rich",
                    x=u_cx,
                    y=3.0,
                    text=disp,
                    fs=fs,
                    just="Center",
                    base_face=1,
                )
            )
            ubox = Rect(u_cx - ur.width / 2.0, -9.0, u_cx + ur.width / 2.0, 9.0)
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
            dy = -ur.cy
            frag_item.shift(dx, dy)
            for ov in ov_items:
                ov.shift(dx, dy)
            pgeom.shift(dx, dy)
            cbox = ub.moved(dx, dy)
            items.append(frag_item)
            items.extend(ov_items)
            inner_bbox = cbox if inner_bbox is None else inner_bbox.union(cbox)
            placed_geoms.append(pgeom)
            cur_x = max(cur_x + ub.width, cbox.right)

        if sp_idx < len(stage.units) - 1:
            if kind == "resonance":
                ax0 = cur_x + res_gap
                ax1 = ax0 + res_arrow_len
                items.append(
                    _StraightArrowSceneItem(
                        p0=(ax0, 0.0),
                        p1=(ax1, 0.0),
                        arrow_type="resonance",
                        tag_value="resonance_arrow",
                    )
                )
                abox = Rect(ax0, -4.0, ax1, 4.0)
                inner_bbox = abox if inner_bbox is None else inner_bbox.union(abox)
                extra_ca_obstacles.append(abox)
                cur_x = ax1 + res_gap
            elif kind == "species":
                plus_cx = cur_x + sep_pad + plus_w / 2.0
                items.append(
                    _RichTextSceneItem(
                        kind="plain",
                        x=plus_cx,
                        y=3.0,
                        text="+",
                        fs=fs + 0.5,
                        just="Center",
                        base_face=0,
                    )
                )
                pbox = Rect(plus_cx - plus_w / 2.0, -5.0, plus_cx + plus_w / 2.0, 5.0)
                inner_bbox = pbox if inner_bbox is None else inner_bbox.union(pbox)
                extra_ca_obstacles.append(pbox)
                cur_x += plus_slot
            else:
                cur_x += item_gap

    if stage.curved_arrows and not is_ts:
        ca_items, ca_bbox, ca_warns = _build_stage_curved_arrows(
            stage.curved_arrows,
            placed_geoms,
            extra_ca_obstacles,
            fs,
            preset=preset,
            eff_bl=eff_bl,
        )
        items.extend(ca_items)
        stage_warnings.extend(ca_warns)
        if ca_bbox is not None:
            inner_bbox = ca_bbox if inner_bbox is None else inner_bbox.union(ca_bbox)

    if inner_bbox is None:
        inner_bbox = Rect(content_cx - 16.0, -12.0, content_cx + 16.0, 12.0)

    struct_bbox = inner_bbox
    bracket_rect: Rect | None = None
    if has_bracket:
        pad_x = (
            preset.ratio("res_bracket_pad_x_bl", 0.49) * eff_bl
            if kind == "resonance"
            else preset.ratio("ts_bracket_pad_x_bl", 0.56) * eff_bl
        )
        pad_y = (
            preset.ratio("res_bracket_pad_y_bl", 0.25) * eff_bl
            if kind == "resonance"
            else preset.ratio("ts_bracket_pad_y_bl", 0.38) * eff_bl
        )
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
        b_rect = Rect(bx0, by0, bx1, by1)
        bracket_rect = b_rect
        items.append(_BracketSceneItem(rect=b_rect, tag_value="ts_bracket" if is_ts else "resonance_bracket"))
        struct_bbox = struct_bbox.union(b_rect)
        content_cx = b_rect.cx

        if is_ts:
            ts_x = bx1 + mark_dx
            ts_y = by0 + fs * 0.65
            items.append(
                _MechSymbolSceneItem(
                    x=ts_x,
                    y=ts_y,
                    symbol_kind="ts",
                    fs=fs,
                    tag_value="ts_mark",
                    just="Left",
                )
            )
            struct_bbox = struct_bbox.union(_symbol_box(ts_x, ts_y, "ts", fs, just="Left"))

        if eff_bchg:
            bc_x = bx1 + (bchg_after_ts_dx if is_ts else (mark_dx + 0.4))
            bc_y = by0 + fs * 0.65
            # 统一括号电荷样式：circled 模式单电荷用 ⊕/⊖，superscript 与多电荷(GR5-01)用裸上标
            bchg_int = _parse_bracket_charge_int(eff_bchg)
            if eff_cs == "circled" and bchg_int in (1, -1):
                bc_disp = "\u2295" if bchg_int == 1 else "\u2296"
                bc_fs = fs
                bc_face = 0
            else:
                bc_disp = eff_bchg
                bc_fs = fs
                bc_face = 64
            items.append(
                _BracketChargeSceneItem(
                    x=bc_x,
                    y=bc_y,
                    text=bc_disp,
                    fs=bc_fs,
                    face=bc_face,
                )
            )
            bc_w = max(8.0, text_width(bc_disp, bc_fs) + 2.0)
            struct_bbox = struct_bbox.union(Rect(bc_x, bc_y - bc_fs, bc_x + bc_w, bc_y + 2.0))
    else:
        content_cx = inner_bbox.cx

    # 居中到局部 x=0 轴，确保后续布局列宽与真实左右边界完全一致、零右溢
    center_dx = -struct_bbox.cx
    if abs(center_dx) > 1e-6:
        for it in items:
            it.shift(center_dx, 0.0)
        struct_bbox = struct_bbox.moved(center_dx, 0.0)
        if bracket_rect is not None:
            bracket_rect = bracket_rect.moved(center_dx, 0.0)
        content_cx += center_dx

    max_caption_w = max(150.0, struct_bbox.width + 36.0)
    eff_sublabel = stage.sublabel
    if kind == "resonance" and eff_sublabel and ("↔" in eff_sublabel or "<->" in eff_sublabel) and any(
        ch in eff_sublabel for ch in ("=", "(", "[")
    ):
        eff_sublabel = ""
    caption_lines = _wrap_stage_caption_lines(stage.label, eff_sublabel, fs, max_caption_w)
    lbl_w = max(
        (text_width(ln, fs if is_prim else max(7.0, fs - 1.0)) for ln, is_prim in caption_lines),
        default=0.0,
    )

    total_w = max(24.0, struct_bbox.width, lbl_w)
    if has_bracket:
        top_span = max(14.0, -struct_bbox.top) + 4.0
        bot_base = max(13.0, struct_bbox.bottom)
    else:
        top_span = max(10.0, -struct_bbox.top + 4.0)
        bot_base = max(10.0, struct_bbox.bottom + 2.0)

    if caption_lines:
        bot_span = bot_base + 10.0 + fs + (len(caption_lines) - 1) * (fs + 2.5) + 4.0
    else:
        bot_span = bot_base + 4.0

    return _StageScene(
        stage=stage,
        items=items,
        struct_bbox=struct_bbox,
        bbox=struct_bbox,
        content_cx=content_cx,
        width=total_w,
        top_span=top_span,
        bot_base=bot_base,
        bot_span=bot_span,
        caption_lines=caption_lines,
        fs=fs,
        warnings=stage_warnings,
        bracket_rect=bracket_rect,
    )


def _build_arrow_with_conditions_scene(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    aspec: _ArrowSpec,
    cfs: float,
    *,
    obstacle_rects: list[Rect] | None = None,
) -> tuple[list, Rect]:
    """在纯几何空间构建阶段间反应箭头与上下条件文本 SceneGraph 节点（斜箭头自动避开相邻阶段标题框）。"""
    items: list = [_StraightArrowSceneItem(p0=(x0, y0), p1=(x1, y1), arrow_type=aspec.arrow_type)]
    rect = Rect(min(x0, x1), min(y0, y1) - 4.0, max(x0, x1), max(y0, y1) + 4.0)
    mx = (x0 + x1) / 2.0
    my = (y0 + y1) / 2.0

    if abs(y1 - y0) <= 2.0:
        if aspec.above_lines:
            base_ab = my - (aspec.shaft_pad + 5.5)
            n_ab = len(aspec.above_lines)
            for li, line_txt in enumerate(aspec.above_lines):
                ly = base_ab - (n_ab - 1 - li) * aspec.line_h
                items.append(_RichTextSceneItem(kind="condition", x=mx, y=ly, text=line_txt, fs=cfs, just="Center"))
                lw = text_width(line_txt, cfs)
                rect = rect.union(Rect(mx - lw / 2.0, ly - cfs, mx + lw / 2.0, ly + 2.0))
        if aspec.below_lines:
            base_bl = my + (aspec.shaft_pad + 11.5)
            for li, line_txt in enumerate(aspec.below_lines):
                ly = base_bl + li * aspec.line_h
                items.append(_RichTextSceneItem(kind="condition", x=mx, y=ly, text=line_txt, fs=cfs, just="Center"))
                lw = text_width(line_txt, cfs)
                rect = rect.union(Rect(mx - lw / 2.0, ly - cfs, mx + lw / 2.0, ly + 2.0))
        return items, rect

    dx, dy = x1 - x0, y1 - y0
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = dy / length, -dx / length
    if ny > 0:
        nx, ny = -nx, -ny
    gap_perp = aspec.shaft_pad + 6.0
    obs_list = list(obstacle_rects or ())
    placed_boxes: list[Rect] = []

    def _box_hits_shaft(tb: Rect, pad: float = 1.6) -> bool:
        ex = Rect(tb.left - pad, tb.top - pad, tb.right + pad, tb.bottom + pad)
        # 采样检查箭杆与外扩文本框是否相交或过近
        for k in range(11):
            t_s = k / 10.0
            sx_p = x0 + t_s * dx
            sy_p = y0 + t_s * dy
            if ex.left <= sx_p <= ex.right and ex.top <= sy_p <= ex.bottom:
                return True
        return False

    def _place_diag_line(line_txt: str, sx: float, sy: float, is_above: bool, stack_idx: int) -> None:
        nonlocal rect
        lw = max(8.0, text_width(line_txt, cfs))
        if sx < -0.15:
            pref_just = "Right"
        elif sx > 0.15:
            pref_just = "Left"
        else:
            pref_just = "Center"

        def _make_cand(t_frac: float, extra_p: float, just_c: str) -> tuple[float, float, Rect]:
            ax_t = x0 + t_frac * dx
            ay_t = y0 + t_frac * dy
            base_g = gap_perp + extra_p
            eff_gap = (base_g + (lw / 2.0) * abs(sx)) if just_c == "Center" else base_g
            lx = ax_t + sx * eff_gap
            ay_n = ay_t + sy * eff_gap
            if is_above:
                ly = ay_n - 2.0 - stack_idx * aspec.line_h
            else:
                ly = ay_n + cfs + stack_idx * aspec.line_h
            if just_c == "Right":
                tb = Rect(lx - lw, ly - cfs, lx, ly + 2.0)
            elif just_c == "Left":
                tb = Rect(lx, ly - cfs, lx + lw, ly + 2.0)
            else:
                tb = Rect(lx - lw / 2.0, ly - cfs, lx + lw / 2.0, ly + 2.0)
            return lx, ly, tb

        def _cand_cost(t_frac: float, extra_p: float, just_c: str, tb: Rect) -> tuple[int, int, float, float, float]:
            hit_shaft = 1 if _box_hits_shaft(tb, pad=1.5) else 0
            ov_area = 0.0
            soft_ov = 0.0
            for ob in obs_list:
                pad_ob = Rect(ob.left - 2.0, ob.top - 2.0, ob.right + 2.0, ob.bottom + 2.0)
                ov_area += tb.overlap_area(pad_ob)
                if not is_above and dy > 0.0:
                    soft_ob = Rect(ob.left - 12.0, ob.top - 4.0, ob.right + 12.0, ob.bottom + 4.0)
                    soft_ov += tb.overlap_area(soft_ob)
            for pb in placed_boxes:
                pad_pb = Rect(pb.left - 1.5, pb.top - 1.5, pb.right + 1.5, pb.bottom + 1.5)
                ov_area += tb.overlap_area(pad_pb)
            hard_ov = 1 if ov_area > 0.0 else 0
            dist_pen = abs(t_frac - 0.5) * 40.0 + extra_p * 1.5 + (0.0 if just_c == pref_just else 6.0)
            return (hit_shaft, hard_ov, round(ov_area, 2), round(soft_ov, 2), round(dist_pen, 2))

        best_choice: tuple[tuple[int, int, float, float, float], float, float, str, Rect] | None = None
        lx0, ly0, tb0 = _make_cand(0.5, 0.0, pref_just)
        c0 = _cand_cost(0.5, 0.0, pref_just, tb0)
        best_choice = (c0, lx0, ly0, pref_just, tb0)
        if c0[0] > 0 or c0[1] > 0 or c0[3] > 0.0:
            just_pool = (
                [pref_just]
                if (c0[0] == 0 and c0[1] == 0)
                else [pref_just] + [j for j in ("Center", "Left", "Right") if j != pref_just]
            )
            for t_f in (0.50, 0.40, 0.60, 0.30, 0.70, 0.22, 0.78):
                for ep in (0.0, 4.0, 8.0, 12.0, 16.0, 22.0):
                    for jc in just_pool:
                        lx, ly, tb = _make_cand(t_f, ep, jc)
                        sc = _cand_cost(t_f, ep, jc, tb)
                        if sc < best_choice[0]:
                            best_choice = (sc, lx, ly, jc, tb)
        _, fx, fy, fjust, ftb = best_choice
        items.append(_RichTextSceneItem(kind="condition", x=fx, y=fy, text=line_txt, fs=cfs, just=fjust))
        placed_boxes.append(ftb)
        rect = rect.union(ftb)

    if aspec.above_lines:
        n_ab = len(aspec.above_lines)
        for li, line_txt in enumerate(aspec.above_lines):
            _place_diag_line(line_txt, nx, ny, True, n_ab - 1 - li)
    if aspec.below_lines:
        for li, line_txt in enumerate(aspec.below_lines):
            _place_diag_line(line_txt, -nx, -ny, False, li)
    return items, rect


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


def _scene_has_text_overlap(doc_scene: _MechDocumentScene, preset: StylePreset) -> bool:
    """在纯几何 SceneGraph 上零开销检测任意两个文本元素是否存在面积 > 0.0 pt² 的重叠。"""
    cap_font = preset.caption_font or preset.font_name or "Arial"
    lbl_font = preset.label_font or preset.font_name or "Arial"
    boxes: list[tuple[float, float, float, float]] = []

    def _add_item(it) -> None:
        if isinstance(it, _RichTextSceneItem):
            txt = (it.text or "").strip()
            if not txt:
                return
            if it.kind == "plain":
                w = measure_run_width(txt, cap_font, it.fs, face=it.base_face)
            else:
                fmode = "formula" if it.kind == "condition" else "explicit"
                rr = rich_runs_detailed(
                    txt,
                    base_face=it.base_face,
                    formulas=True,
                    italics=True,
                    formula_mode=fmode,
                )
                w, _ = measure_runs(rr.runs, default_font=cap_font, font_size=it.fs)
            boxes.append(text_bbox_from_baseline(it.x, it.y, w, it.fs, justification=it.just))
        elif isinstance(it, _BracketChargeSceneItem):
            txt = (it.text or "").strip()
            if not txt:
                return
            w = measure_run_width(txt, lbl_font, it.fs, face=it.face)
            boxes.append(text_bbox_from_baseline(it.x, it.y, w, it.fs, justification="Left"))
        elif isinstance(it, _MechSymbolSceneItem):
            runs = mech_symbol_runs(it.symbol_kind, base_face=it.base_face)
            w, _ = measure_runs(runs, default_font=lbl_font, font_size=it.fs)
            boxes.append(text_bbox_from_baseline(it.x, it.y, w, it.fs, justification=it.just))

    if doc_scene.title_item is not None:
        _add_item(doc_scene.title_item)
    for sid in doc_scene.stage_order:
        for it in doc_scene.stages[sid].items:
            _add_item(it)
    for it in doc_scene.inter_stage_items:
        _add_item(it)

    n = len(boxes)
    for i in range(n):
        l1, t1, r1, b1 = boxes[i]
        for j in range(i + 1, n):
            l2, t2, r2, b2 = boxes[j]
            ow = min(r1, r2) - max(l1, l2)
            if ow <= 0.0:
                continue
            oh = min(b1, b2) - max(t1, t2)
            if oh > 0.0:
                return True
    return False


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
    charge_style: str | None = None,
    expand_walden_3d: bool | None = None,
) -> MechanismLayoutResult:
    """两阶段 SceneGraph 机理排版引擎：纯几何求解布局，边界单次缩放/平移，末尾单次序列化 CDXML。"""
    if not scheme.stages:
        raise ValueError("机理图至少需要包含 1 个阶段")

    preset = style if isinstance(style, StylePreset) else get_style(style)
    raw_cs = (
        charge_style
        if (charge_style is not None and str(charge_style).strip())
        else getattr(scheme, "charge_style", "")
    )
    eff_charge_style = (
        normalize_charge_style(raw_cs)
        or normalize_charge_style(preset.aesthetic_default("charge_style", "superscript"))
        or "superscript"
    )
    fs = font_size
    cfs = max(6.0, fs - 1.0)
    ids = itertools.count(max(400, int(start_id)))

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

    eff_expand_walden_3d = (
        bool(getattr(scheme, "expand_walden_3d", False))
        if expand_walden_3d is None
        else bool(expand_walden_3d)
    )
    ordered_stages = _infer_ts_conserved_charges(ordered_stages, scheme.arrows)
    ordered_stages = _apply_sn2_walden_inversion(
        ordered_stages,
        scheme.arrows,
        expand_walden_3d=eff_expand_walden_3d,
        bond_length=preset.bond_length,
    )
    ordered_stages = _auto_populate_sn2_ts_deltas(ordered_stages)
    closed_shell_ts_ids = _detect_closed_shell_ts_ids(ordered_stages, scheme.arrows)

    drawn_units: list[Unit] = [
        u for st in ordered_stages for u in st.units if not u.is_placeholder and u.mol.atoms
    ]

    # 跨 BondLength 边界归一化：仅在显式传入与 preset 不同的 doc_bond_length 时在输入/输出边界做单次统一变换
    bl_ratio = 1.0
    eff_bl = preset.bond_length
    if doc_bond_length is not None and doc_bond_length > 0.1 and preset.bond_length > 0.1:
        raw_ratio = preset.bond_length / doc_bond_length
        if abs(raw_ratio - 1.0) > 1e-3:
            bl_ratio = max(0.5, min(2.0, raw_ratio))
            eff_bl = preset.bond_length / bl_ratio
    input_coord_scale = 1.0 / bl_ratio

    if abs(input_coord_scale - 1.0) > 1e-3:
        work_stages = [
            MechStageSpec(
                id=st.id,
                kind=st.kind,
                units=[_clone_scaled_unit(u, input_coord_scale) for u in st.units],
                label=st.label,
                sublabel=st.sublabel,
                annotations=st.annotations,
                curved_arrows=st.curved_arrows,
                bracket_charge=st.bracket_charge,
                show_formal_charges=st.show_formal_charges,
                show_radicals=st.show_radicals,
            )
            for st in ordered_stages
        ]
    else:
        work_stages = ordered_stages

    usable_w = max(240.0, page_w - 2.0 * MARGIN)

    def _solve_document_scene(
        *,
        sep_pad: float,
        arrow_pad: float,
        min_ar_len: float,
        base_ar_len: float,
        ar_margin: float,
        res_arrow_len: float = 36.0,
        res_gap_override: float | None = None,
        fork_dx_min: float = 62.0,
        fork_half_angle_deg: float = 31.0,
        max_cond_width: float = 110.0,
    ) -> tuple[_MechDocumentScene, list[str]]:
        stage_scenes: dict[str, _StageScene] = {}
        local_warnings: list[str] = []
        for st in work_stages:
            sc = _build_stage_scene(
                st,
                fs,
                native_labels,
                preset,
                eff_bl,
                sep_pad=sep_pad,
                res_arrow_len=res_arrow_len,
                res_gap_override=res_gap_override,
                charge_style=eff_charge_style,
                is_closed_shell_ts=(st.id in closed_shell_ts_ids),
            )
            stage_scenes[st.id] = sc
            local_warnings.extend(sc.warnings)

        arrow_specs_map: dict[tuple[str, str], tuple[MechArrowSpec, _ArrowSpec]] = {}
        in_arrow_count: dict[str, int] = {st.id: 0 for st in work_stages}
        out_arrow_count: dict[str, int] = {st.id: 0 for st in work_stages}
        for ar in scheme.arrows:
            if ar.from_stage in stage_scenes and ar.to_stage in stage_scenes:
                in_arrow_count[ar.to_stage] = in_arrow_count.get(ar.to_stage, 0) + 1
                out_arrow_count[ar.from_stage] = out_arrow_count.get(ar.from_stage, 0) + 1
            aspec = _prepare_arrow_conditions(
                ar.reagents_above,
                ar.conditions_below,
                ar.yield_text,
                normalize_arrow_type(ar.arrow_type),
                fs,
                base_ar_len,
                max_cond_width=max_cond_width,
                arrow_margin=ar_margin,
                min_arrow_len=min_ar_len,
            )
            arrow_specs_map[(ar.from_stage, ar.to_stage)] = (ar, aspec)

        # 括号阶段左右箭头对称净空（GF-05：消除右侧 ‡+电荷悬伸导致的 3.2x 非对称，确保 ratio <= 1.25 <= 1.35）
        def _stage_right_pad(sid: str) -> float:
            sc = stage_scenes[sid]
            if sc.bracket_rect is not None:
                overhang_r = max(0.0, sc.struct_bbox.right - sc.bracket_rect.right)
                if overhang_r > 2.0:
                    return max(4.0, arrow_pad * 0.50)
            return arrow_pad

        def _stage_left_pad(sid: str) -> float:
            sc = stage_scenes[sid]
            if sc.bracket_rect is not None and in_arrow_count.get(sid, 0) > 0 and out_arrow_count.get(sid, 0) > 0:
                overhang_r = max(0.0, sc.struct_bbox.right - sc.bracket_rect.right)
                if overhang_r > 2.0:
                    gap_r = overhang_r + _stage_right_pad(sid)
                    return max(arrow_pad, gap_r / 1.15)
            return arrow_pad

        stage_centers: dict[str, tuple[float, float]] = {}
        fork_target_cols: set[int] = set()
        if mode == "gallery":
            min_gap = max(2.2 * eff_bl, 32.0)
            n_st = len(work_stages)

            def _gallery_rows_for_cols(cols_try: int) -> list[list[str]]:
                return [
                    [st.id for st in work_stages[start : start + cols_try]]
                    for start in range(0, n_st, cols_try)
                ]

            def _row_min_w(row_ids: list[str]) -> float:
                return sum(stage_scenes[sid].width for sid in row_ids) + max(0, len(row_ids) - 1) * min_gap

            best_rows: list[list[str]] | None = None
            all_ids = [st.id for st in work_stages]
            if n_st <= 1 or _row_min_w(all_ids) <= usable_w + 0.5:
                best_rows = [all_ids]
            else:
                best_key = None
                for c_try in range(n_st - 1, 0, -1):
                    cand_rows = _gallery_rows_for_cols(c_try)
                    max_w_c = max(_row_min_w(r) for r in cand_rows)
                    fits = max_w_c <= usable_w + 0.5
                    last_fill = len(cand_rows[-1]) / float(c_try)
                    key = (
                        0 if fits else 1,
                        round(max(0.0, max_w_c - usable_w), 1),
                        len(cand_rows),
                        round(1.0 - last_fill, 3),
                        -c_try,
                    )
                    if best_key is None or key < best_key:
                        best_key = key
                        best_rows = cand_rows
            assert best_rows is not None

            title_h = (fs + 16.0) if scheme.title else 0.0
            row_vgap = max(24.0, 1.8 * eff_bl)
            cur_y = origin_y + title_h
            for row in best_rows:
                k = len(row)
                row_top = max(stage_scenes[sid].top_span for sid in row)
                row_bot = max(stage_scenes[sid].bot_span for sid in row)
                raw_sum = sum(stage_scenes[sid].width for sid in row)
                if k > 1:
                    spare = max(0.0, usable_w - (raw_sum + (k - 1) * min_gap))
                    eff_gap = min(3.0 * eff_bl, min_gap + spare / (k - 1))
                else:
                    eff_gap = 0.0
                row_w = raw_sum + max(0, k - 1) * eff_gap
                yc = cur_y + row_top
                cur_x = max(MARGIN, (page_w - row_w) / 2.0)
                for sid in row:
                    sm = stage_scenes[sid]
                    stage_centers[sid] = (cur_x + sm.width / 2.0, yc)
                    cur_x += sm.width + eff_gap
                cur_y = yc + row_bot + row_vgap
        elif mode == "linear":
            rows: list[list[str]] = []
            row_lead_arrow: list[_ArrowSpec | None] = []
            cur_row: list[str] = []
            cur_w = 0.0
            for idx, st in enumerate(work_stages):
                sm = stage_scenes[st.id]
                prev_sid = work_stages[idx - 1].id if idx > 0 else None
                in_ar = arrow_specs_map.get((prev_sid, st.id)) if prev_sid else None
                in_aspec = in_ar[1] if in_ar is not None else None
                rpad_prev = _stage_right_pad(prev_sid) if prev_sid else arrow_pad
                lpad_cur = _stage_left_pad(st.id)
                ar_w = (in_aspec.eff_arrow_len + rpad_prev + lpad_cur) if in_aspec is not None else (
                    (base_ar_len + rpad_prev + lpad_cur) if idx > 0 else 0.0
                )
                add_w = sm.width if not cur_row else (ar_w + sm.width)
                if cur_row and (cur_w + add_w > usable_w):
                    rows.append(cur_row)
                    cur_row = [st.id]
                    lead_aspec = in_aspec
                    row_lead_arrow.append(lead_aspec)
                    cur_w = (lead_aspec.eff_arrow_len + lpad_cur if lead_aspec is not None else 0.0) + sm.width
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
                    rw += lead_aspec.eff_arrow_len + _stage_left_pad(row[0])
                    rt = max(rt, lead_aspec.top_req)
                    rb = max(rb, lead_aspec.bottom_req)
                for pos, sid in enumerate(row):
                    sm = stage_scenes[sid]
                    rw += sm.width
                    rt = max(rt, sm.top_span)
                    rb = max(rb, sm.bot_span)
                    if pos < len(row) - 1:
                        nxt = row[pos + 1]
                        ar_pair = arrow_specs_map.get((sid, nxt))
                        aspec = ar_pair[1] if ar_pair else _prepare_arrow_conditions(
                            [], [], "", "single", fs, base_ar_len, min_arrow_len=min_ar_len
                        )
                        rw += aspec.eff_arrow_len + _stage_right_pad(sid) + _stage_left_pad(nxt)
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
                cur_x = block_x + (lead_aspec.eff_arrow_len + _stage_left_pad(row[0]) if lead_aspec is not None else 0.0)
                for pos, sid in enumerate(row):
                    sm = stage_scenes[sid]
                    stage_centers[sid] = (cur_x + sm.width / 2.0, yc)
                    cur_x += sm.width
                    if pos < len(row) - 1:
                        nxt = row[pos + 1]
                        ar_pair = arrow_specs_map.get((sid, nxt))
                        alen = ar_pair[1].eff_arrow_len if ar_pair else base_ar_len
                        cur_x += alen + _stage_right_pad(sid) + _stage_left_pad(nxt)
                cur_y = yc + row_bots[r_idx] + 24.0
        else:
            col_map = _assign_columns(work_stages, scheme.arrows)
            lane_map = _assign_lanes(work_stages, scheme.arrows, col_map)
            max_col = max(col_map.values(), default=0)

            col_widths: dict[int, float] = {}
            for c in range(max_col + 1):
                c_stages = [st.id for st in work_stages if col_map[st.id] == c]
                col_widths[c] = max((stage_scenes[sid].width for sid in c_stages), default=44.0)

            distinct_lanes = sorted(set(lane_map.values()))
            lane_top: dict[float, float] = {}
            lane_bot: dict[float, float] = {}
            for ln in distinct_lanes:
                ln_stages = [st.id for st in work_stages if lane_map[st.id] == ln]
                lane_top[ln] = max((stage_scenes[sid].top_span for sid in ln_stages), default=28.0)
                lane_bot[ln] = max((stage_scenes[sid].bot_span for sid in ln_stages), default=28.0)

            title_h = (fs + 16.0) if scheme.title else 0.0
            lane_gap = 20.0
            lane_yc: dict[float, float] = {}

            # 分支无共享中心泳道时（如 GF-03：col 0/1 在 lane 0，col 2 仅在 lane -1/+1），去除空 lane 0 垂直占高并居中对齐
            col_lanes: dict[int, set[float]] = {}
            for st in work_stages:
                col_lanes.setdefault(col_map[st.id], set()).add(lane_map[st.id])
            can_compact_2way_fork = (
                distinct_lanes == [-1.0, 0.0, 1.0]
                and all(not (0.0 in ls and (-1.0 in ls or 1.0 in ls)) for ls in col_lanes.values())
            )
            if can_compact_2way_fork:
                fork_vgap = max(16.0, 68.0 - (lane_bot[-1.0] + lane_top[1.0]))
                y_up = origin_y + title_h + lane_top[-1.0]
                y_dn = y_up + lane_bot[-1.0] + fork_vgap + lane_top[1.0]
                y_mid = 0.5 * (y_up + y_dn)
                min_top_y = origin_y + title_h
                if y_mid - lane_top[0.0] < min_top_y:
                    dy_push = min_top_y - (y_mid - lane_top[0.0])
                    y_up += dy_push
                    y_mid += dy_push
                    y_dn += dy_push
                lane_yc[-1.0] = y_up
                lane_yc[0.0] = y_mid
                lane_yc[1.0] = y_dn
            else:
                for i, ln in enumerate(distinct_lanes):
                    if i == 0:
                        lane_yc[ln] = origin_y + title_h + lane_top[ln]
                    else:
                        prev_ln = distinct_lanes[i - 1]
                        lane_yc[ln] = lane_yc[prev_ln] + lane_bot[prev_ln] + lane_gap + lane_top[ln]

            # 识别分叉列并按目标半角 ∈ [27°, 36°]（总张角 54°–72° ⊂ [50°, 80°]）调优列间距
            fork_out_by_parent: dict[str, list[MechArrowSpec]] = {}
            for ar in scheme.arrows:
                if ar.from_stage in stage_scenes and ar.to_stage in stage_scenes:
                    fork_out_by_parent.setdefault(ar.from_stage, []).append(ar)

            inter_gaps: dict[int, float] = {}
            for c in range(max_col):
                max_ar = min(base_ar_len, 54.0)
                for ar, aspec in arrow_specs_map.values():
                    if col_map.get(ar.from_stage, 0) <= c < col_map.get(ar.to_stage, 0):
                        max_ar = max(max_ar, aspec.eff_arrow_len)
                inter_gaps[c] = max_ar + 2.0 * arrow_pad

            tail_sep_half = 1.6
            for parent_id, outs in fork_out_by_parent.items():
                if len(outs) < 2:
                    continue
                pc = col_map.get(parent_id, 0)
                next_col_targets = [ar.to_stage for ar in outs if col_map.get(ar.to_stage, 0) == pc + 1]
                if len(next_col_targets) >= 2:
                    fork_target_cols.add(pc + 1)
                    py = lane_yc[lane_map[parent_id]]
                    max_dy = max(
                        max(1.0, abs(lane_yc[lane_map[tid]] - py) - tail_sep_half)
                        for tid in next_col_targets
                    )
                    # 半角 ~31°（压缩时可放宽至 38°–39°）-> 总张角严格落于 [50°, 80°]
                    dx_min = max_dy / math.tan(math.radians(min(40.0, fork_half_angle_deg + 5.0)))
                    dx_target = max(fork_dx_min, max_dy / math.tan(math.radians(fork_half_angle_deg)))
                    cur_dx = inter_gaps[pc] - 2.0 * arrow_pad
                    desired_dx = max(cur_dx, dx_target) if cur_dx < dx_target else max(cur_dx, dx_min)
                    inter_gaps[pc] = desired_dx + 2.0 * arrow_pad

            total_w = sum(col_widths.values()) + sum(inter_gaps.values())
            start_x = max(MARGIN, (page_w - total_w) / 2.0)
            col_x: dict[int, float] = {}
            cx_acc = start_x
            for c in range(max_col + 1):
                col_x[c] = cx_acc
                cx_acc += col_widths[c] + inter_gaps.get(c, 0.0)

            for st in work_stages:
                c = col_map[st.id]
                ln = lane_map[st.id]
                sc = stage_scenes[st.id]
                if c in fork_target_cols:
                    # 分叉目标列统一左缘对齐到 col_x[c]，保证两条分叉箭头臂长严格等长（<= 0.5pt）
                    stage_centers[st.id] = (col_x[c] + sc.width / 2.0, lane_yc[ln])
                else:
                    stage_centers[st.id] = (col_x[c] + col_widths[c] / 2.0, lane_yc[ln])

        # 纯几何平移各阶段至目标中心，并统一同行底部标题基线
        row_struct_bottom: dict[float, float] = {}
        for st in work_stages:
            scx, syc = stage_centers[st.id]
            sc = stage_scenes[st.id]
            sc.shift(scx, syc)
            rk = round(syc, 1)
            st_bot = syc + sc.bot_base
            if rk not in row_struct_bottom or st_bot > row_struct_bottom[rk]:
                row_struct_bottom[rk] = st_bot

        overall_rect: Rect | None = None
        for st in work_stages:
            _, syc = stage_centers[st.id]
            rk = round(syc, 1)
            sc = stage_scenes[st.id]
            sc.attach_captions(forced_caption_y=row_struct_bottom[rk] + 8.5 + fs)
            overall_rect = sc.bbox if overall_rect is None else overall_rect.union(sc.bbox)

        # 统计同源分叉箭头的纵坐标偏移（确保分叉尾间距 >= 2.0pt，避免零间距锐角 '<'）
        outgoing_by_src: dict[str, list[MechArrowSpec]] = {}
        for ar in scheme.arrows:
            if ar.from_stage in stage_scenes and ar.to_stage in stage_scenes:
                outgoing_by_src.setdefault(ar.from_stage, []).append(ar)

        stage_obs_rects = [sc.bbox for sc in stage_scenes.values()]
        inter_stage_items: list = []
        for ar in ([] if mode == "gallery" else scheme.arrows):
            if ar.from_stage not in stage_scenes or ar.to_stage not in stage_scenes:
                continue
            sc_from = stage_scenes[ar.from_stage]
            sc_to = stage_scenes[ar.to_stage]
            b_from = sc_from.bbox
            b_to = sc_to.bbox
            _, sy_from = stage_centers[ar.from_stage]
            _, sy_to = stage_centers[ar.to_stage]
            _, aspec = arrow_specs_map[(ar.from_stage, ar.to_stage)]
            r_pad = _stage_right_pad(ar.from_stage)
            l_pad = _stage_left_pad(ar.to_stage)

            if mode == "linear" and (sy_to > sy_from + 4.0 or b_to.left < b_from.right):
                to_left_edge = sc_to.bracket_rect.left if sc_to.bracket_rect is not None else b_to.left
                ax1 = to_left_edge - l_pad
                ax0 = ax1 - aspec.eff_arrow_len
                ay0 = ay1 = sy_to
            else:
                from_right_edge = sc_from.struct_bbox.right if sc_from.bracket_rect is not None else b_from.right
                to_left_edge = sc_to.bracket_rect.left if sc_to.bracket_rect is not None else b_to.left
                ax0 = from_right_edge + r_pad
                ax1 = max(ax0 + 28.0, to_left_edge - l_pad)
                ay0 = sy_from
                ay1 = sy_to
                sib_outs = outgoing_by_src.get(ar.from_stage, ())
                if len(sib_outs) >= 2 and abs(sy_to - sy_from) > 4.0:
                    # 上支上移 -1.6pt、下支下移 +1.6pt -> 尾间距 3.2pt >= 2.0pt
                    ay0 = sy_from + (-1.6 if sy_to < sy_from else 1.6)

            ar_items, ar_rect = _build_arrow_with_conditions_scene(
                ax0, ay0, ax1, ay1, aspec, cfs, obstacle_rects=stage_obs_rects
            )
            inter_stage_items.extend(ar_items)
            stage_obs_rects.append(ar_rect)
            overall_rect = ar_rect if overall_rect is None else overall_rect.union(ar_rect)

        assert overall_rect is not None
        title_item: _RichTextSceneItem | None = None
        if scheme.title:
            title_cx = overall_rect.cx
            title_y = origin_y + fs + 2.0
            title_item = _RichTextSceneItem(
                kind="rich",
                x=title_cx,
                y=title_y,
                text=scheme.title,
                fs=fs + 2.0,
                just="Center",
                base_face=1,
            )
            tw = max(40.0, text_width(scheme.title, fs + 2.0))
            overall_rect = overall_rect.union(
                Rect(title_cx - tw / 2.0, title_y - (fs + 2.0), title_cx + tw / 2.0, title_y + 3.0)
            )

        return (
            _MechDocumentScene(
                stage_order=[st.id for st in work_stages],
                stages=stage_scenes,
                inter_stage_items=inter_stage_items,
                title_item=title_item,
                overall_rect=overall_rect,
            ),
            local_warnings,
        )

    base_ar_len = min(scheme.arrow_len, 50.0) if mode == "branched" else scheme.arrow_len
    ar_margin = 16.0 if mode == "branched" else 20.0
    doc_scene, warnings = _solve_document_scene(
        sep_pad=8.0,
        arrow_pad=8.0,
        min_ar_len=46.0,
        base_ar_len=base_ar_len,
        ar_margin=ar_margin,
    )

    # 单栏紧凑优先策略（Q2）、3 阶段单行防折行、以及跨 BondLength 单行溢出保护：
    # 1) 单步线性机理（<= 2 阶段无分支）若默认间距略超单栏目标宽，尝试紧凑间距；
    # 2) 短线性机理（<= 3 阶段，如 SM -> [TS] -> Product）若因几 pt 溢出被迫折为多行，尝试紧凑间距使其保单行；
    # 3) 跨 BondLength 预补偿（bl_ratio > 1）若单行总宽缩放后超过版宽，尝试紧凑间距以保持单页单行。
    def _scene_row_count(scn: _MechDocumentScene) -> int:
        cys = sorted(round(sc.bbox.cy, 1) for sc in scn.stages.values())
        if not cys:
            return 1
        rows_c = 1
        prev_y = cys[0]
        for y in cys[1:]:
            if abs(y - prev_y) > 20.0:
                rows_c += 1
                prev_y = y
        return rows_c

    orig_rows = _scene_row_count(doc_scene)
    _need_compact_try = False
    _single_col_target_w = usable_w
    _post_scale_overflow = False
    _wrapped_short_linear = False
    if mode == "linear":
        if len(work_stages) <= 2 and AESTHETIC_DEFAULTS.get("prefer_single_col_for_compact", True):
            pc = preset.publisher_constraints or {}
            sc_pt = float(pc.get("single_col_pt", 240.0))
            nom_scale = max(0.3, float(pc.get("nominal_scale", 0.75)))
            _single_col_target_w = max(sc_pt / nom_scale, 340.0 * (eff_bl / 14.4))
            if doc_scene.overall_rect.width > _single_col_target_w:
                _need_compact_try = True
        if len(work_stages) <= 3 and orig_rows > 1:
            _need_compact_try = True
            _wrapped_short_linear = True
        if bl_ratio > 1.0 + 1e-3 and (MARGIN + doc_scene.overall_rect.width * bl_ratio) > page_w - 0.5:
            _need_compact_try = True
            _post_scale_overflow = True

    if _need_compact_try:
        compact_scene, compact_warns = _solve_document_scene(
            sep_pad=6.0,
            arrow_pad=6.0,
            min_ar_len=34.0,
            base_ar_len=min(base_ar_len, 38.0),
            ar_margin=10.0,
            res_arrow_len=30.0,
            res_gap_override=8.0,
        )
        compact_rows = _scene_row_count(compact_scene)
        if (
            (_wrapped_short_linear and compact_rows < orig_rows and compact_scene.overall_rect.width <= usable_w + 0.5)
            or (
                compact_rows <= orig_rows
                and compact_scene.overall_rect.width < doc_scene.overall_rect.width
                and (
                    compact_scene.overall_rect.width <= _single_col_target_w
                    or _post_scale_overflow
                    or doc_scene.overall_rect.width > usable_w
                )
            )
        ):
            doc_scene, warnings = compact_scene, compact_warns

    # 4–5 列宽分支或线性机理渐进水平压缩（优先收入 <= 504pt 单页，同时保证 0.0 pt² 文本重叠）
    single_page_max_w = min(504.0, page_w - 36.0) if page_w >= 300.0 else max(200.0, page_w - 36.0)
    single_page_ideal_w = min(486.0, page_w - 54.0) if page_w >= 300.0 else single_page_max_w
    if mode in ("linear", "branched") and (
        doc_scene.overall_rect.width > single_page_max_w + 0.5
        or (len(work_stages) >= 4 and doc_scene.overall_rect.width > single_page_ideal_w + 0.5)
    ):
        min_ar_floor = max(36.0, 2.5 * eff_bl)
        cur_rows_ref = _scene_row_count(doc_scene)
        for t_sep, t_apad, t_min_ar, t_amarg, t_fdx, t_fdeg, t_condw in (
            (6.5, 6.5, max(42.0, min_ar_floor), 12.0, 52.0, 34.0, 96.0),
            (5.5, 5.5, max(38.0, min_ar_floor), 10.0, 46.0, 36.0, 84.0),
            (4.5, 5.0, min_ar_floor, 8.0, 40.0, 38.0, 74.0),
            (4.0, 5.0, min_ar_floor, 6.0, 36.0, 39.0, 66.0),
        ):
            cand_scene, cand_warns = _solve_document_scene(
                sep_pad=t_sep,
                arrow_pad=t_apad,
                min_ar_len=t_min_ar,
                base_ar_len=min(base_ar_len, t_min_ar),
                ar_margin=t_amarg,
                res_arrow_len=30.0,
                res_gap_override=8.0,
                fork_dx_min=t_fdx,
                fork_half_angle_deg=t_fdeg,
                max_cond_width=t_condw,
            )
            if mode == "linear" and _scene_row_count(cand_scene) > cur_rows_ref:
                continue
            if cand_scene.overall_rect.width >= doc_scene.overall_rect.width - 0.5:
                continue
            if _scene_has_text_overlap(cand_scene, preset):
                continue
            doc_scene, warnings = cand_scene, cand_warns
            if doc_scene.overall_rect.width <= single_page_ideal_w + 0.5:
                break

    # 输出边界单次统一坐标预补偿（仅在跨 BondLength 粘贴到异构既有文档时触发）
    if abs(bl_ratio - 1.0) > 1e-3:
        doc_scene.scale_around(MARGIN, origin_y, bl_ratio)

    # 纯几何水平居中/边界夹紧 + 防骑跨分页线（纯坐标平移，无事后 XML 重解析补丁）
    r = doc_scene.overall_rect
    shift_dx = 0.0
    if r.width <= page_w - 2.0 * MARGIN + 0.5:
        target_left = max(MARGIN, (page_w - r.width) / 2.0)
        shift_dx = target_left - r.left
    elif r.width <= page_w - 54.0 + 0.5:
        target_left = max(MARGIN, min((page_w - r.width) / 2.0, page_w - 18.0 - r.width))
        shift_dx = target_left - r.left
    elif r.width <= single_page_max_w + 0.5:
        shift_dx = MARGIN - r.left
    elif r.left < MARGIN:
        shift_dx = MARGIN - r.left
    elif r.right > page_w - MARGIN and r.left > MARGIN:
        shift_dx = -min(r.left - MARGIN, r.right - (page_w - MARGIN))

    shift_dy = 0.0
    if snap_page_break:
        snapped_top = snap_origin_y_away_from_page_break(r.top, r.height, page_h, MARGIN)
        if snapped_top > r.top + 0.5:
            shift_dy = snapped_top - r.top
    if abs(shift_dx) > 1e-6 or abs(shift_dy) > 1e-6:
        doc_scene.shift(shift_dx, shift_dy)

    overall_rect = doc_scene.overall_rect
    stage_boxes = doc_scene.stage_boxes()
    atom_coords = doc_scene.atom_coords()

    # 单次序列化为 CDXML，并使用统一 wrap_cdxml_document + 零分页虚线 WidthPages="1"
    block_xml = doc_scene.emit_group_xml(ids, preset)

    eff_w = (overall_rect.width / bl_ratio) if bl_ratio > 1.0 else overall_rect.width
    eff_right = min(overall_rect.right, overall_rect.left + eff_w) if bl_ratio > 1.0 else overall_rect.right
    mech_print_margins: str | None = None
    if eff_w <= single_page_max_w + 0.5 and eff_right <= page_w + 0.5:
        width_pages = 1
        doc_page_w = page_w
        if eff_right > 514.0:
            mech_print_margins = "18 36 18 36"
    else:
        # 压缩后仍超过 504 pt 的超宽 5+ 列分支机理：保持 WidthPages="1" 与连续海报宽度，彻底杜绝灰色竖直分页虚线穿切内容
        width_pages = 1
        doc_page_w = float(max(page_w, math.ceil(eff_right + MARGIN)))

    need_h = max(overall_rect.bottom + MARGIN, page_h)
    height_pages = max(1, math.ceil((need_h - 0.5) / max(1.0, page_h)))
    doc_page_h = height_pages * page_h

    full_cdxml = wrap_cdxml_document(
        block_xml,
        preset,
        doc_page_w,
        doc_page_h,
        width_pages=width_pages,
        height_pages=height_pages,
        drawing_space="poster",
        print_margins=mech_print_margins,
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
