"""催化循环与环形反应机理排版引擎（Catalytic Cycle Builder）。

核心特性：
  - 3–8 节点顺/逆时针（cw / ccw）环形布局，12 点钟起始
  - 基于节点最大包围盒与外偏移标签求解最小安全半径，杜绝结构重叠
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
from .reactions import _condition_text_el, _format_chem_label, _wrap_cdxml
from .styles import StylePreset, get_style
from .tidy import text_width

MARGIN = 36.0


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


def _node_core_size(node: CycleNodeSpec, fs: float) -> tuple[float, float]:
    """估算环上节点核心结构或占位符文本的包围盒尺寸 (w, h)。"""
    u = node.unit
    if u.is_placeholder:
        disp = _format_chem_label(u.name or u.query or "Species")
        return max(38.0, text_width(disp, fs) + 12.0), fs + 12.0
    bx0, by0, bx1, by1 = u.mol.bbox()
    return max(16.0, bx1 - bx0), max(16.0, by1 - by0)


def _node_outer_texts(node: CycleNodeSpec) -> tuple[str, str]:
    """返回环上节点的外偏移主标签与副标签。"""
    u = node.unit
    if node.outer_label:
        lbl = _format_chem_label(node.outer_label)
    elif not u.is_placeholder and u.name:
        lbl = _format_chem_label(u.name)
    else:
        lbl = ""
    sub = _format_chem_label(node.outer_sublabel or (u.mol.sub if not u.is_placeholder else ""))
    if u.is_placeholder and lbl and lbl == _format_chem_label(u.name or u.query):
        lbl = ""
    return lbl, sub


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
    """计算单个节点沿 dir_sign (+1/-1) 方向的最小安全裁剪角（弧度）。

    保证从 theta + dir_sign * delta 出发的圆弧端点与整段圆弧均严格位于 padded_box 之外。
    """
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
    """生成带 AngularSize / Center3D / MajorAxisEnd3D / MinorAxisEnd3D 的弧形 <arrow>。"""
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
    angular_size = int(round(math.degrees(sweep_rad) * 10.0))
    bb = _arc_bbox(cx, cy, radius, start_rad, sweep_rad, pad)
    return [
        (
            f'<arrow id="{next(ids)}" '
            f'BoundingBox="{_fmt(bb.left)} {_fmt(bb.top)} {_fmt(bb.right)} {_fmt(bb.bottom)}" '
            f'FillType="None" {head_attr} '
            f'AngularSize="{angular_size}" '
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


def _outer_label_placement(
    core_box: Rect,
    theta: float,
    text: str,
    fs: float,
    gap: float = 8.0,
) -> tuple[float, float, str, Rect]:
    """根据节点方位角计算径向外偏移标签坐标与对齐方式。"""
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    if abs(cos_t) < 0.35:
        just = "Center"
        x = core_box.cx
        if sin_t < 0:
            y = core_box.top - gap
        else:
            y = core_box.bottom + gap + fs
    elif cos_t >= 0.35:
        just = "Left"
        x = core_box.right + gap
        y = core_box.cy + fs * 0.35 + sin_t * 4.0
    else:
        just = "Right"
        x = core_box.left - gap
        y = core_box.cy + fs * 0.35 + sin_t * 4.0
    return x, y, just, _text_rect(x, y, text, fs, just)


def _rects_overlap(a: Rect, b: Rect, pad: float = 0.0) -> bool:
    return not (
        a.right + pad <= b.left
        or b.right + pad <= a.left
        or a.bottom + pad <= b.top
        or b.bottom + pad <= a.top
    )


def _place_unit_at(
    u: Unit,
    cx: float,
    cy: float,
    fs: float,
) -> tuple[Rect, str]:
    """在绝对中心 (cx, cy) 构造节点或支路物种的矩形框与描述（占位符用文本，否则返回尺寸）。"""
    if u.is_placeholder:
        disp = _format_chem_label(u.name or u.query or "Species")
        w = max(28.0, text_width(disp, fs) + 8.0)
        h = fs + 8.0
        return Rect(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0), disp
    bx0, by0, bx1, by1 = u.mol.bbox()
    w = max(12.0, bx1 - bx0)
    h = max(12.0, by1 - by0)
    return Rect(cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0), ""


def _branch_species_size(br: CycleBranchSpec, fs: float) -> tuple[float, float]:
    """估算单个支路（可能含多个物种或纯文本）的总包围盒尺寸 (w, h)。"""
    if br.units:
        total_w = 0.0
        max_h = 0.0
        for idx, u in enumerate(br.units):
            r, _ = _place_unit_at(u, 0.0, 0.0, fs)
            total_w += r.width + (14.0 if idx < len(br.units) - 1 else 0.0)
            max_h = max(max_h, r.height)
            if not u.is_placeholder and u.name:
                total_w = max(total_w, text_width(_format_chem_label(u.name), fs))
                max_h += fs + 6.0
        return max(24.0, total_w), max(16.0, max_h)
    txt = _format_chem_label(br.text)
    return max(24.0, text_width(txt, fs) + 6.0), fs + 6.0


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

    core_sizes = [_node_core_size(nd, fs) for nd in scheme.nodes]
    outer_texts = [_node_outer_texts(nd) for nd in scheme.nodes]
    half_diags = [0.5 * math.hypot(w, h) for w, h in core_sizes]

    g_arc = 44.0
    r_floor = 85.0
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
    pair_pad = 10.0
    delta_out = [0.0] * n
    delta_in = [0.0] * n
    core_boxes: list[Rect] = []

    for _ in range(18):
        core_boxes = []
        label_boxes: list[Rect] = []
        for i in range(n):
            nx = radius * math.cos(angles[i])
            ny = radius * math.sin(angles[i])
            w, h = core_sizes[i]
            cbox = Rect(nx - w / 2.0, ny - h / 2.0, nx + w / 2.0, ny + h / 2.0)
            core_boxes.append(cbox)
            lbl, sub = outer_texts[i]
            if lbl:
                _, _, _, lrect = _outer_label_placement(cbox, angles[i], lbl, fs)
                label_boxes.append(lrect)
            if sub:
                _, _, _, srect = _outer_label_placement(cbox, angles[i], sub, cfs)
                label_boxes.append(srect)

        overlap = False
        for i in range(n):
            for j in range(i + 1, n):
                if _rects_overlap(core_boxes[i], core_boxes[j], pad=pair_pad):
                    overlap = True
                    break
            if overlap:
                break

        arc_too_short = False
        for i in range(n):
            pbox = Rect(
                core_boxes[i].left - trim_pad,
                core_boxes[i].top - trim_pad,
                core_boxes[i].right + trim_pad,
                core_boxes[i].bottom + trim_pad,
            )
            delta_out[i] = _compute_trim_angle(0.0, 0.0, radius, angles[i], s_dir, pbox, step_angle * 0.85)
            delta_in[i] = _compute_trim_angle(0.0, 0.0, radius, angles[i], -s_dir, pbox, step_angle * 0.85)

        for i in range(n):
            j = (i + 1) % n
            sweep = step_angle - delta_out[i] - delta_in[j]
            if sweep <= 0.08 or radius * sweep < min_arc_len:
                arc_too_short = True
                break

        if not overlap and not arc_too_short:
            break
        radius *= 1.14

    # 计算最终节点中心、Trim Angle 弧段及所有待渲染元素（先在 (0,0) 局部坐标系收集）
    arc_spans: list[tuple[float, float]] = []
    for i in range(n):
        j = (i + 1) % n
        a_start = angles[i] + s_dir * delta_out[i]
        sweep = s_dir * (step_angle - delta_out[i] - delta_in[j])
        arc_spans.append((a_start, sweep))

    # 收集所有元素的局部包围盒，用于统一平移并满足左边界 >= 36 pt
    all_rects: list[Rect] = list(core_boxes)
    if scheme.center_label:
        cw = text_width(scheme.center_label, fs)
        all_rects.append(Rect(-cw / 2.0, -fs, cw / 2.0, fs))

    for i, cbox in enumerate(core_boxes):
        lbl, sub = outer_texts[i]
        if lbl:
            _, _, _, lr = _outer_label_placement(cbox, angles[i], lbl, fs)
            all_rects.append(lr)
            if sub:
                all_rects.append(Rect(lr.left, lr.bottom + 2.0, lr.right, lr.bottom + cfs + 6.0))
        elif sub:
            _, _, _, sr = _outer_label_placement(cbox, angles[i], sub, cfs)
            all_rects.append(sr)

    for a_start, sweep in arc_spans:
        all_rects.append(_arc_bbox(0.0, 0.0, radius, a_start, sweep, 5.0))

    # 预计算每条边的外切支路几何与标签位置
    r_b = max(34.0, min(48.0, 0.32 * radius))
    branch_meta: list[dict] = []
    for i, edge in enumerate(edges):
        theta_m = angles[i] + s_dir * (0.5 * step_angle)
        ux, uy = math.cos(theta_m), math.sin(theta_m)
        cbx = (radius + r_b) * ux
        cby = (radius + r_b) * uy
        phi_0 = theta_m + math.pi

        has_in = bool(edge.entering)
        has_out = bool(edge.leaving)
        b_start = b_sweep = 0.0
        if has_in and has_out:
            alpha = math.radians(58.0)
            b_start = phi_0 + s_dir * alpha
            b_sweep = -s_dir * 2.0 * alpha
        elif has_in:
            alpha = math.radians(65.0)
            b_start = phi_0 + s_dir * alpha
            b_sweep = -s_dir * alpha
        elif has_out:
            alpha = math.radians(65.0)
            b_start = phi_0
            b_sweep = -s_dir * alpha

        if has_in or has_out:
            all_rects.append(_arc_bbox(cbx, cby, r_b, b_start, b_sweep, 4.0))

        # 支路物种坐标估算
        in_positions: list[tuple[CycleBranchSpec, float, float]] = []
        out_positions: list[tuple[CycleBranchSpec, float, float]] = []
        if has_in:
            tail_ang = b_start
            tx_dir, ty_dir = math.cos(tail_ang), math.sin(tail_ang)
            off = 16.0
            for br in edge.entering:
                bw, bh = _branch_species_size(br, fs)
                dist = off + 0.5 * math.hypot(bw, bh) * 0.65
                bx = cbx + r_b * tx_dir + dist * (0.6 * tx_dir + 0.4 * ux)
                by = cby + r_b * ty_dir + dist * (0.6 * ty_dir + 0.4 * uy)
                in_positions.append((br, bx, by))
                all_rects.append(Rect(bx - bw / 2.0, by - bh / 2.0, bx + bw / 2.0, by + bh / 2.0))
                off += max(bw, bh) + 10.0

        if has_out:
            head_ang = b_start + b_sweep
            hx_dir, hy_dir = math.cos(head_ang), math.sin(head_ang)
            off = 16.0
            for br in edge.leaving:
                bw, bh = _branch_species_size(br, fs)
                dist = off + 0.5 * math.hypot(bw, bh) * 0.65
                bx = cbx + r_b * hx_dir + dist * (0.6 * hx_dir + 0.4 * ux)
                by = cby + r_b * hy_dir + dist * (0.6 * hy_dir + 0.4 * uy)
                out_positions.append((br, bx, by))
                all_rects.append(Rect(bx - bw / 2.0, by - bh / 2.0, bx + bw / 2.0, by + bh / 2.0))
                off += max(bw, bh) + 10.0

        # 边机理/条件标签位置：有支路放内侧，无支路放外侧
        edge_lines: list[str] = []
        if edge.label:
            edge_lines.append(_format_chem_label(edge.label))
        edge_lines.extend(_format_chem_label(r) for r in edge.reagents if r)
        edge_label_pos = None
        if edge_lines:
            if has_in or has_out:
                lr_dist = max(24.0, radius - 22.0)
            else:
                lr_dist = radius + 18.0
            lx = lr_dist * ux
            ly = lr_dist * uy
            if has_in or has_out:
                just = "Center"
            elif abs(ux) < 0.35:
                just = "Center"
            elif ux > 0:
                just = "Left"
            else:
                just = "Right"
            max_lw = max(text_width(ln, cfs) for ln in edge_lines)
            lh = len(edge_lines) * (cfs + 3.0)
            if just == "Left":
                all_rects.append(Rect(lx, ly - lh / 2.0, lx + max_lw, ly + lh / 2.0))
            elif just == "Right":
                all_rects.append(Rect(lx - max_lw, ly - lh / 2.0, lx, ly + lh / 2.0))
            else:
                all_rects.append(Rect(lx - max_lw / 2.0, ly - lh / 2.0, lx + max_lw / 2.0, ly + lh / 2.0))
            edge_label_pos = (lx, ly, just, edge_lines)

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
        if u.is_placeholder:
            disp = _format_chem_label(u.name or u.query or "Species")
            parts.append(_condition_text_el(next(ids), cbox.cx, cbox.cy + fs * 0.35, disp, fs))
        else:
            bx0, by0, bx1, by1 = u.mol.bbox()
            fx = cbox.cx - (bx0 + bx1) / 2.0
            fy = cbox.cy - (by0 + by1) / 2.0
            parts.append(_fragment(u.mol, fx, fy, ids, fs, native_labels))
            drawn_units.append(u)

        lbl, sub = outer_texts[i]
        if lbl:
            lx, ly, just, lr = _outer_label_placement(cbox, angles[i], lbl, fs)
            parts.append(_text_el(next(ids), lx, ly, lbl, fs, face=1, just=just))
            if sub:
                parts.append(_condition_text_el(next(ids), lx, ly + cfs + 3.0, sub, cfs))
        elif sub:
            sx, sy, just, _ = _outer_label_placement(cbox, angles[i], sub, cfs)
            parts.append(_text_el(next(ids), sx, sy, sub, cfs, face=0, just=just))

    # 2. 中心标签
    if scheme.center_label:
        clines = [ln.strip() for ln in scheme.center_label.splitlines() if ln.strip()]
        line_h = fs + 3.0
        start_cy = dy - 0.5 * (len(clines) - 1) * line_h + fs * 0.35
        for li, ln in enumerate(clines):
            parts.append(_condition_text_el(next(ids), dx, start_cy + li * line_h, ln, fs))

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
        for br, bx, by in meta["in_positions"] + meta["out_positions"]:
            abx, aby = bx + dx, by + dy
            if br.units:
                total_w = 0.0
                sizes: list[tuple[float, float]] = []
                for u in br.units:
                    ur, _ = _place_unit_at(u, 0.0, 0.0, fs)
                    sizes.append((ur.width, ur.height))
                    total_w += ur.width
                total_w += 14.0 * max(0, len(br.units) - 1)
                cur_x = abx - total_w / 2.0
                for idx, (u, (uw, uh)) in enumerate(zip(br.units, sizes)):
                    ucx = cur_x + uw / 2.0
                    if u.is_placeholder:
                        disp = _format_chem_label(u.name or u.query or "Species")
                        parts.append(_condition_text_el(next(ids), ucx, aby + fs * 0.35, disp, fs))
                    else:
                        bx0, by0, bx1, by1 = u.mol.bbox()
                        parts.append(_fragment(u.mol, ucx - (bx0 + bx1) / 2.0, aby - (by0 + by1) / 2.0, ids, fs, native_labels))
                        drawn_units.append(u)
                        if u.name:
                            parts.append(_text_el(next(ids), ucx, aby + uh / 2.0 + fs + 4.0, _format_chem_label(u.name), cfs, face=1))
                    cur_x += uw
                    if idx < len(br.units) - 1:
                        parts.append(_text_el(next(ids), cur_x + 7.0, aby + 3.0, "+", fs, face=1))
                        cur_x += 14.0
            elif br.text:
                parts.append(_condition_text_el(next(ids), abx, aby + cfs * 0.35, _format_chem_label(br.text), cfs))

        if meta["edge_label_pos"] is not None:
            lx, ly, just, elines = meta["edge_label_pos"]
            line_h = cfs + 3.0
            start_ly = (ly + dy) - 0.5 * (len(elines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(elines):
                has_formula = bool(re.search(r"[A-Z][a-z]?\d", ln))
                parts.append(_text_el(next(ids), lx + dx, start_ly + li * line_h, ln, cfs, face=96 if has_formula else 0, just=just))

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
