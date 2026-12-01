"""催化循环与环形反应机理排版引擎（Catalytic Cycle Builder）。

核心特性：
  - 3–8 节点顺/逆时针（cw / ccw）环形布局，12 点钟起始
  - 基于节点最大包围盒、外偏移标签与边机理标注联合求解最小安全半径，杜绝重叠
  - 节点级自适应 Trim Angle（逐节点计算入射/出射裁剪角），防止弧形箭头刺入结构
  - 边中点外切支路箭头（entering / leaving / both）与径向外偏移物种标签
  - >8 节点自动放大安全半径并附带清晰提示
  - 单顶层 <group> full_cdxml 原子化输出与左边界 >= 36 pt 保护
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import re

from .cdxml import _fmt, _fragment, _text_el
from .ir import normalize_arrow_type, normalize_cycle_direction
from .model import Rect
from .prepare import Unit
from .reactions import _format_chem_label, _wrap_cdxml
from .styles import StylePreset, get_style
from .tidy import text_width

MARGIN = 36.0
_FORMULA_RE = re.compile(r"(?:[A-Z][a-z]?|\))\d")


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
class CatalyticCycleScheme:
    """催化循环完整排版输入。"""

    nodes: list[CycleNodeSpec]
    edges: list[CycleEdgeSpec] = field(default_factory=list)
    direction: str = "cw"
    title: str = ""
    center_label: str = ""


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


def cycle_drawn_units(scheme: CatalyticCycleScheme) -> list[Unit]:
    """按 XML 发射顺序返回催化循环中所有非占位符 Unit（供 default_checker 1:1 核对）。"""
    units: list[Unit] = []
    for node in scheme.nodes:
        if not node.unit.is_placeholder:
            units.append(node.unit)
    for edge in scheme.edges:
        for br in list(edge.entering) + list(edge.leaving):
            for u in br.units:
                if not u.is_placeholder:
                    units.append(u)
    return units


def _formula_text_el(
    tid: int,
    x: float,
    y: float,
    text: str,
    fs: float,
    *,
    just: str = "Center",
    bold: bool = False,
) -> str:
    """生成带化学式下标识别的文本 XML（支持 B(OH)3 / Pd(0)L2 / H2 等）。"""
    has_formula = bool(_FORMULA_RE.search(text))
    if has_formula:
        face = 97 if bold else 96
    else:
        face = 1 if bold else 0
    return _text_el(tid, x, y, text, fs, face=face, just=just)


def _wrap_cycle_text(text: str, fs: float, max_w: float) -> list[str]:
    """将较长的步骤机理或中心标签按中英分界与单词边界智能折行。"""
    s = (text or "").strip()
    if not s:
        return []
    if text_width(s, fs) <= max_w:
        return [s]

    # 若同时包含中文与英文单词，先按中英边界拆行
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


def _node_display_and_outer(node: CycleNodeSpec) -> tuple[str, str, str]:
    """返回 (占位符主显示文本, 环外主标签, 环外副标签)。"""
    u = node.unit
    if u.is_placeholder:
        if u.query and u.name and u.name != u.query and not node.outer_label:
            main_disp = _format_chem_label(u.query)
            outer_badge = _format_chem_label(u.name)
        else:
            main_disp = _format_chem_label(u.name or u.query or "Species")
            outer_badge = _format_chem_label(node.outer_label)
        sub = _format_chem_label(node.outer_sublabel)
        if outer_badge == main_disp:
            outer_badge = ""
        return main_disp, outer_badge, sub
    outer_badge = _format_chem_label(node.outer_label or u.name)
    sub = _format_chem_label(node.outer_sublabel or u.mol.sub)
    return "", outer_badge, sub


def _node_core_size(node: CycleNodeSpec, fs: float) -> tuple[float, float]:
    """估算环上节点核心结构或占位符文本的包围盒尺寸 (w, h)。"""
    main_disp, _, _ = _node_display_and_outer(node)
    u = node.unit
    if u.is_placeholder:
        return max(42.0, text_width(main_disp, fs) + 16.0), fs + 14.0
    bx0, by0, bx1, by1 = u.mol.bbox()
    return max(16.0, bx1 - bx0), max(16.0, by1 - by0)


def _point_in_rect(x: float, y: float, r: Rect) -> bool:
    return r.left <= x <= r.right and r.top <= y <= r.bottom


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
    if arrow_type == "resonance":
        return _single_curved_arrow(
            cx, cy, radius, start_rad, sweep_rad,
            head_attr='ArrowheadType="Solid" ArrowheadHead="Full" ArrowheadTail="Full" HeadSize="1000" ArrowheadWidth="250"',
            pad=4.0, ids=ids,
        )
    if arrow_type == "dashed":
        return _single_curved_arrow(
            cx, cy, radius, start_rad, sweep_rad,
            head_attr='LineType="Dashed" ArrowheadType="Solid" ArrowheadHead="Full" HeadSize="1000" ArrowheadWidth="250"',
            pad=4.0, ids=ids,
        )
    if arrow_type == "retrosynthesis":
        return _single_curved_arrow(
            cx, cy, radius, start_rad, sweep_rad,
            head_attr='ArrowheadType="Hollow" ArrowheadHead="Full" ArrowShaftSpacing="300" HeadSize="1200" ArrowheadWidth="350"',
            pad=5.0, ids=ids,
        )
    return _single_curved_arrow(
        cx, cy, radius, start_rad, sweep_rad,
        head_attr='ArrowheadType="Solid" ArrowheadHead="Full" HeadSize="1000" ArrowheadWidth="250"',
        pad=4.0, ids=ids,
    )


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
    # ChemDraw CDXML <arrow> AngularSize 单位为度（非 0.1 度），且在 y 轴向下坐标系中负值为顺时针、正值为逆时针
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


def _text_rect(x: float, y: float, text: str, fs: float, just: str) -> Rect:
    w = max(8.0, text_width(text, fs))
    h = fs + 4.0
    if just == "Left":
        return Rect(x, y - h + 2.0, x + w, y + 2.0)
    if just == "Right":
        return Rect(x - w, y - h + 2.0, x, y + 2.0)
    return Rect(x - w / 2.0, y - h + 2.0, x + w / 2.0, y + 2.0)


def _multiline_rect(x: float, cy: float, lines: list[str], fs: float, just: str) -> Rect:
    w = max((text_width(ln, fs) for ln in lines), default=8.0)
    h = len(lines) * (fs + 3.0)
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
) -> list[tuple[float, float, str, str, float, bool, Rect]]:
    """统一计算节点径向外偏移主标签与副标签的位置、对齐方式与精确包围盒。

    返回列表每项为 (x, y, just, text, size, bold, rect)。
    """
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    items: list[tuple[float, float, str, str, float, bool, Rect]] = []

    if abs(cos_t) < 0.35:
        just = "Center"
        x = core_box.cx
        if sin_t < 0:
            # 顶部节点：两行整体向上堆叠在 core_box.top - gap 之上，绝不掉进节点内部
            if lbl and sub:
                sub_y = core_box.top - gap
                lbl_y = sub_y - (cfs + 3.0)
                items.append((x, lbl_y, just, lbl, fs, True, _text_rect(x, lbl_y, lbl, fs, just)))
                items.append((x, sub_y, just, sub, cfs, False, _text_rect(x, sub_y, sub, cfs, just)))
            elif lbl:
                y = core_box.top - gap
                items.append((x, y, just, lbl, fs, True, _text_rect(x, y, lbl, fs, just)))
            elif sub:
                y = core_box.top - gap
                items.append((x, y, just, sub, cfs, False, _text_rect(x, y, sub, cfs, just)))
        else:
            # 底部节点：向下堆叠在 core_box.bottom + gap 之下
            if lbl and sub:
                lbl_y = core_box.bottom + gap + fs
                sub_y = lbl_y + (cfs + 3.0)
                items.append((x, lbl_y, just, lbl, fs, True, _text_rect(x, lbl_y, lbl, fs, just)))
                items.append((x, sub_y, just, sub, cfs, False, _text_rect(x, sub_y, sub, cfs, just)))
            elif lbl:
                y = core_box.bottom + gap + fs
                items.append((x, y, just, lbl, fs, True, _text_rect(x, y, lbl, fs, just)))
            elif sub:
                y = core_box.bottom + gap + cfs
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


def _rect_outside_circle(r: Rect, min_radius: float) -> bool:
    for px in (r.left, r.right):
        for py in (r.top, r.bottom):
            if math.hypot(px, py) < min_radius:
                return False
    return True


def _branch_species_size(br: CycleBranchSpec, fs: float, cfs: float) -> tuple[float, float]:
    """估算单个支路（可能含多个物种+下方名称或纯文本）的总包围盒尺寸 (w, h)。"""
    if br.units:
        total_w = 0.0
        max_h = 0.0
        for idx, u in enumerate(br.units):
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
            total_w += uw + (14.0 if idx < len(br.units) - 1 else 0.0)
            max_h = max(max_h, uh)
        return max(26.0, total_w), max(18.0, max_h)
    txt = _format_chem_label(br.text)
    return max(26.0, text_width(txt, cfs) + 8.0), cfs + 8.0


def _compute_edge_label_layout(
    ux: float,
    uy: float,
    radius: float,
    has_branches: bool,
    elines: list[str],
    cfs: float,
) -> tuple[float, float, str, Rect]:
    """计算边机理/条件标签的位置、对齐方式及包围盒。"""
    lh = len(elines) * (cfs + 3.0)
    if has_branches:
        lr_dist = max(24.0, radius - 16.0)
        if ux > 0.35:
            just = "Right"
            lx, ly = lr_dist * ux, lr_dist * uy
        elif ux < -0.35:
            just = "Left"
            lx, ly = lr_dist * ux, lr_dist * uy
        else:
            just = "Center"
            lx = lr_dist * ux
            ly = lr_dist * uy - math.copysign(0.5 * lh + 8.0, uy if abs(uy) > 0.1 else 1.0)
    else:
        lr_dist = radius + 18.0
        lx, ly = lr_dist * ux, lr_dist * uy
        if abs(ux) < 0.35:
            just = "Center"
        elif ux > 0:
            just = "Left"
        else:
            just = "Right"
    return lx, ly, just, _multiline_rect(lx, ly, elines, cfs, just)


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
    """规划催化循环几何排版并生成单顶层 <group> 的完整 CDXML。"""
    n = len(scheme.nodes)
    if n < 3:
        raise ValueError(f"催化循环至少需要 3 个节点，当前仅 {n} 个")

    direction = normalize_cycle_direction(scheme.direction)
    edges = list(scheme.edges) if scheme.edges else [CycleEdgeSpec() for _ in range(n)]
    if len(edges) != n:
        raise ValueError(f"催化循环边数 ({len(edges)}) 必须与节点数 ({n}) 一致")

    preset = style if isinstance(style, StylePreset) else get_style(style)
    fs = font_size
    cfs = max(6.0, fs - 1.0)
    warnings: list[str] = []

    s_dir = 1.0 if direction == "cw" else -1.0
    theta_0 = -math.pi / 2.0
    step_angle = 2.0 * math.pi / n
    angles = [theta_0 + s_dir * step_angle * i for i in range(n)]

    node_displays = [_node_display_and_outer(nd) for nd in scheme.nodes]
    core_sizes = [_node_core_size(nd, fs) for nd in scheme.nodes]
    half_diags = [0.5 * math.hypot(w, h) for w, h in core_sizes]

    center_lines = _wrap_cycle_text(scheme.center_label, fs, 115.0) if scheme.center_label else []
    center_rect = _multiline_rect(0.0, 0.0, center_lines, fs, "Center") if center_lines else None

    edge_lines_list: list[list[str]] = []
    for edge in edges:
        elines: list[str] = []
        if edge.label:
            elines.extend(_wrap_cycle_text(_format_chem_label(edge.label), cfs, 96.0))
        for r in edge.reagents:
            if r:
                elines.extend(_wrap_cycle_text(_format_chem_label(r), cfs, 96.0))
        edge_lines_list.append(elines)

    has_edge_extras = any(e.label or e.reagents or e.entering or e.leaving for e in edges)
    g_arc = 44.0
    r_floor = 115.0 if (has_edge_extras or center_lines) else 90.0
    if center_rect is not None:
        r_floor = max(r_floor, 0.5 * center_rect.width + 52.0)

    min_arc_len = 32.0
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
    for i in range(n):
        j = (i + 1) % n
        need_r = (half_diags[i] + half_diags[j] + g_arc) / (2.0 * math.sin(math.pi / n))
        radius = max(radius, need_r)

    trim_pad = 10.0
    pair_pad = 12.0
    delta_out = [0.0] * n
    delta_in = [0.0] * n
    core_boxes: list[Rect] = []
    edge_label_layouts: list[tuple[float, float, str, Rect] | None] = []

    for _ in range(24):
        core_boxes = []
        for i in range(n):
            nx = radius * math.cos(angles[i])
            ny = radius * math.sin(angles[i])
            w, h = core_sizes[i]
            core_boxes.append(Rect(nx - w / 2.0, ny - h / 2.0, nx + w / 2.0, ny + h / 2.0))

        collision = False
        for i in range(n):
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
            delta_out[i] = _compute_trim_angle(0.0, 0.0, radius, angles[i], s_dir, pbox, step_angle * 0.85)
            delta_in[i] = _compute_trim_angle(0.0, 0.0, radius, angles[i], -s_dir, pbox, step_angle * 0.85)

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
            has_br = bool(edge.entering or edge.leaving)
            el_layout = _compute_edge_label_layout(ux, uy, radius, has_br, elines, cfs)
            edge_label_layouts.append(el_layout)
            edge_label_rects.append(el_layout[3])

        if not collision:
            for a_idx in range(len(edge_label_rects)):
                ra = edge_label_rects[a_idx]
                if center_rect is not None and _rects_overlap(ra, center_rect, pad=8.0):
                    collision = True
                    break
                if any(_rects_overlap(ra, cb, pad=6.0) for cb in core_boxes):
                    collision = True
                    break
                for b_idx in range(a_idx + 1, len(edge_label_rects)):
                    if _rects_overlap(ra, edge_label_rects[b_idx], pad=10.0):
                        collision = True
                        break
                if collision:
                    break

        if not collision:
            break
        radius *= 1.12

    arc_spans: list[tuple[float, float]] = []
    for i in range(n):
        j = (i + 1) % n
        a_start = angles[i] + s_dir * delta_out[i]
        sweep = s_dir * (step_angle - delta_out[i] - delta_in[j])
        arc_spans.append((a_start, sweep))

    all_rects: list[Rect] = list(core_boxes)
    if center_rect is not None:
        all_rects.append(center_rect)

    node_outer_rects: list[Rect] = []
    for i, cbox in enumerate(core_boxes):
        _, lbl, sub = node_displays[i]
        for _, _, _, _, _, _, r in _node_outer_label_layout(cbox, angles[i], lbl, sub, fs, cfs):
            node_outer_rects.append(r)
            all_rects.append(r)

    for a_start, sweep in arc_spans:
        all_rects.append(_arc_bbox(0.0, 0.0, radius, a_start, sweep, 5.0))

    # 预计算每条边的外切支路几何与防侵入物种位置
    r_b = max(36.0, min(48.0, 0.30 * radius))
    branch_meta: list[dict] = []
    placed_branch_boxes: list[Rect] = []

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
    ) -> tuple[float, float, str, Rect]:
        tx_dir, ty_dir = math.cos(end_ang), math.sin(end_ang)
        # 支路弧以 d(phi)/dt = -s_dir 扫过，前向切线为 (s_dir*sin(phi), -s_dir*cos(phi))
        fwd_x = s_dir * ty_dir
        fwd_y = -s_dir * tx_dir
        tan_x, tan_y = (-fwd_x, -fwd_y) if is_entering else (fwd_x, fwd_y)
        ex, ey = 0.72 * tan_x + 0.28 * ux, 0.72 * tan_y + 0.28 * uy
        elen = math.hypot(ex, ey) or 1.0
        ex, ey = ex / elen, ey / elen

        base_x = cbx + r_b * tx_dir
        base_y = cby + r_b * ty_dir
        is_text_only = (not br.units) and bool(br.text)

        if is_text_only:
            disp_text = _format_chem_label(br.text)
            if ex > 0.25:
                just = "Left"
            elif ex < -0.25:
                just = "Right"
            else:
                just = "Center"
            dist = 10.0
            y_off = cfs * 0.35 if just != "Center" else (0.0 if ey < 0 else cfs)
            ax = base_x + ex * dist
            ay = base_y + ey * dist + y_off
            box = _text_rect(ax, ay, disp_text, cfs, just)
        else:
            just = "Center"
            bw, bh = _branch_species_size(br, fs, cfs)
            dist = 0.5 * (abs(ex) * bw + abs(ey) * bh) + 10.0
            ax = base_x + ex * dist
            ay = base_y + ey * dist
            box = Rect(ax - bw / 2.0, ay - bh / 2.0, ax + bw / 2.0, ay + bh / 2.0)

        for _ in range(24):
            outside_ring = _rect_outside_circle(box, radius + 12.0)
            clears_arc = _rect_clears_points(box, arc_pts, pad=6.0)
            hits_node = any(_rects_overlap(box, cb, pad=8.0) for cb in core_boxes)
            hits_outer = any(_rects_overlap(box, nr, pad=8.0) for nr in node_outer_rects)
            hits_other = any(_rects_overlap(box, pb, pad=8.0) for pb in placed_branch_boxes)
            if outside_ring and clears_arc and not hits_node and not hits_outer and not hits_other:
                break
            if hits_outer:
                ax += ux * 8.0
                ay += uy * 8.0
            else:
                ax += ex * 6.0
                ay += ey * 6.0
            if is_text_only:
                box = _text_rect(ax, ay, disp_text, cfs, just)
            else:
                box = Rect(ax - bw / 2.0, ay - bh / 2.0, ax + bw / 2.0, ay + bh / 2.0)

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
            arc_pts = _arc_sample_points(cbx, cby, r_b, b_start, b_sweep)

        in_positions: list[tuple[CycleBranchSpec, float, float, str]] = []
        out_positions: list[tuple[CycleBranchSpec, float, float, str]] = []
        if has_in:
            for br in edge.entering:
                bx, by, bjust, _ = _place_branch_species(
                    br, b_start, cbx, cby, ux, uy, arc_pts, is_entering=True
                )
                in_positions.append((br, bx, by, bjust))

        if has_out:
            for br in edge.leaving:
                bx, by, bjust, _ = _place_branch_species(
                    br, b_start + b_sweep, cbx, cby, ux, uy, arc_pts, is_entering=False
                )
                out_positions.append((br, bx, by, bjust))

        el_layout = edge_label_layouts[i]
        edge_label_pos = None
        if el_layout is not None:
            lx, ly, just, el_rect = el_layout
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

    title_offset = (fs + 18.0) if scheme.title else 0.0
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

    # 生成最终 CDXML（单一顶层 <group> 包裹）
    ids = itertools.count(400)
    parts: list[str] = [f'<group id="{next(ids)}">']
    drawn_units: list[Unit] = []
    shifted_node_boxes: list[Rect] = []

    if scheme.title:
        title_cx = (min_x + max_x) / 2.0 + dx
        title_y = origin_y + fs + 4.0
        parts.append(_text_el(next(ids), title_cx, title_y, _format_chem_label(scheme.title), fs + 3.0, face=1))

    # 1. 环上节点（严格按顺序发射，同步记录 drawn_units）
    for i, node in enumerate(scheme.nodes):
        u = node.unit
        cbox = core_boxes[i].moved(dx, dy)
        shifted_node_boxes.append(cbox)
        main_disp, lbl, sub = node_displays[i]
        if u.is_placeholder:
            parts.append(_formula_text_el(next(ids), cbox.cx, cbox.cy + fs * 0.35, main_disp, fs, bold=False))
        else:
            bx0, by0, bx1, by1 = u.mol.bbox()
            fx = cbox.cx - (bx0 + bx1) / 2.0
            fy = cbox.cy - (by0 + by1) / 2.0
            parts.append(_fragment(u.mol, fx, fy, ids, fs, native_labels))
            drawn_units.append(u)

        for lx, ly, just, text, size, bold, _ in _node_outer_label_layout(cbox, angles[i], lbl, sub, fs, cfs):
            parts.append(_formula_text_el(next(ids), lx, ly, text, size, just=just, bold=bold))

    # 2. 中心标签
    if center_lines:
        line_h = fs + 3.0
        start_cy = dy - 0.5 * (len(center_lines) - 1) * line_h + fs * 0.35
        for li, ln in enumerate(center_lines):
            parts.append(_formula_text_el(next(ids), dx, start_cy + li * line_h, ln, fs))

    # 3. 环上主弧形箭头（已按节点级 Trim Angle 裁剪）
    for i, edge in enumerate(edges):
        a_start, sweep = arc_spans[i]
        parts.extend(_curved_arrow_el(dx, dy, radius, a_start, sweep, edge.arrow_type, ids))

    # 4. 边外切支路箭头、支路物种与步骤机理标注
    for i, meta in enumerate(branch_meta):
        if meta["has_arc"]:
            parts.extend(
                _curved_arrow_el(
                    meta["cbx"] + dx,
                    meta["cby"] + dy,
                    r_b,
                    meta["b_start"],
                    meta["b_sweep"],
                    "single",
                    ids,
                )
            )
        for br, bx, by, bjust in meta["in_positions"] + meta["out_positions"]:
            abx, aby = bx + dx, by + dy
            if br.units:
                total_bw = 0.0
                sizes: list[tuple[float, float]] = []
                for u in br.units:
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
                total_bw += 14.0 * max(0, len(br.units) - 1)
                cur_x = abx - total_bw / 2.0
                for idx, (u, (uw, uh)) in enumerate(zip(br.units, sizes)):
                    ucx = cur_x + uw / 2.0
                    if u.is_placeholder:
                        disp = _format_chem_label(u.name or u.query or "Species")
                        parts.append(_formula_text_el(next(ids), ucx, aby + fs * 0.35, disp, fs))
                    else:
                        struct_cy = aby - (cfs + 4.0) / 2.0 if u.name else aby
                        bx0, by0, bx1, by1 = u.mol.bbox()
                        parts.append(_fragment(u.mol, ucx - (bx0 + bx1) / 2.0, struct_cy - (by0 + by1) / 2.0, ids, fs, native_labels))
                        drawn_units.append(u)
                        if u.name:
                            parts.append(_text_el(next(ids), ucx, struct_cy + uh / 2.0 + cfs + 4.0, _format_chem_label(u.name), cfs, face=1))
                    cur_x += uw
                    if idx < len(br.units) - 1:
                        parts.append(_text_el(next(ids), cur_x + 7.0, aby + 3.0, "+", fs, face=1))
                        cur_x += 14.0
            elif br.text:
                parts.append(_formula_text_el(next(ids), abx, aby, _format_chem_label(br.text), cfs, just=bjust))

        if meta["edge_label_pos"] is not None:
            lx, ly, just, elines = meta["edge_label_pos"]
            line_h = cfs + 3.0
            start_ly = (ly + dy) - 0.5 * (len(elines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(elines):
                parts.append(_formula_text_el(next(ids), lx + dx, start_ly + li * line_h, ln, cfs, just=just))

    parts.append("</group>")
    full_rect = Rect(min_x + dx, origin_y, max_x + dx, max_y + dy)
    full_cdxml = _wrap_cdxml(
        "".join(parts),
        preset,
        full_rect.right + 20.0,
        full_rect.bottom + 20.0,
        ids,
        page_w=page_w,
        page_h=page_h,
    )
    return CycleLayoutResult(
        cdxml=full_cdxml,
        rect=full_rect,
        center=(dx, dy),
        radius=radius,
        node_angles=angles,
        node_boxes=shifted_node_boxes,
        arc_spans=arc_spans,
        drawn_units=drawn_units,
        warnings=warnings,
    )
