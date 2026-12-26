"""催化循环弧/箭几何、多段线避障与物种行布局辅助（chemchat.cycle.geom_helpers）。"""
from __future__ import annotations

import math

from ..cdxml import _fmt, _fragment
from ..geom.primitives import (
    BBox,
    arc_bbox as _prim_arc_bbox,
    arc_points as _prim_arc_points,
    point_to_segment_dist as _prim_point_to_segment_dist,
    segment_intersects_rect as _prim_segment_intersects_rect,
    segments_intersect as _prim_segments_intersect,
)
from ..model import Rect
from ..prepare import Unit
from ..reactions import _format_chem_label
from .model import (
    CycleBranchSpec,
    OffCycleBranchSpec,
    _CJK_CHAR_RE,
    _visible_units,
)
from .richtext_ext import (
    _cycle_text_el,
    _line_height,
    _multiline_rect,
    _text_rect,
    _wrap_cycle_text,
    text_width,
)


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
    """计算圆弧精确包围盒并外扩 pad（统一复用 chemchat.geom.primitives.arc_bbox）。"""
    bb = _prim_arc_bbox((cx, cy), radius, start_rad, sweep_rad).expand(pad)
    return Rect(bb.left, bb.top, bb.right, bb.bottom)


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
    *,
    color: str | None = None,
) -> list[str]:
    """生成带 AngularSize（单位：度，正=CCW 负=CW）/ Center3D / MajorAxisEnd3D / MinorAxisEnd3D 的弧形 <arrow>。"""
    if arrow_type == "equilibrium":
        return (
            _single_curved_arrow(
                cx, cy, radius + 2.2, start_rad, sweep_rad,
                head_attr='ArrowheadType="Solid" ArrowheadHead="HalfLeft" HeadSize="1000" ArrowheadWidth="250"',
                pad=5.0, ids=ids, color=color,
            )
            + _single_curved_arrow(
                cx, cy, radius - 2.2, start_rad + sweep_rad, -sweep_rad,
                head_attr='ArrowheadType="Solid" ArrowheadHead="HalfLeft" HeadSize="1000" ArrowheadWidth="250"',
                pad=5.0, ids=ids, color=color,
            )
        )
    head_attr, pad = _arrow_head_attr(arrow_type)
    return _single_curved_arrow(cx, cy, radius, start_rad, sweep_rad, head_attr=head_attr, pad=pad, ids=ids, color=color)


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
    color: str | None = None,
) -> list[str]:
    tx = cx + radius * math.cos(start_rad)
    ty = cy + radius * math.sin(start_rad)
    hx = cx + radius * math.cos(start_rad + sweep_rad)
    hy = cy + radius * math.sin(start_rad + sweep_rad)
    mx, my = cx + radius, cy
    nx, ny = cx, cy + radius
    angular_deg = -math.degrees(sweep_rad)
    bb = _arc_bbox(cx, cy, radius, start_rad, sweep_rad, pad)
    col_attr = f' color="{color}"' if color is not None else ""
    return [
        (
            f'<arrow id="{next(ids)}"{col_attr} '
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
    """统一计算节点径向外偏移主标签与副标签的位置、对齐方式与精确包围盒（中文外标不加粗）。"""
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    items: list[tuple[float, float, str, str, float, bool, Rect]] = []
    lbl_bold = bool(lbl) and not bool(_CJK_CHAR_RE.search(lbl))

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
                items.append((x, lbl_y, just, lbl, fs, lbl_bold, _text_rect(x, lbl_y, lbl, fs, just, bold=lbl_bold)))
                items.append((x, sub_y, just, sub, cfs, False, _text_rect(x, sub_y, sub, cfs, just)))
            elif lbl:
                y = core_box.top - v_gap
                items.append((x, y, just, lbl, fs, lbl_bold, _text_rect(x, y, lbl, fs, just, bold=lbl_bold)))
            elif sub:
                y = core_box.top - v_gap
                items.append((x, y, just, sub, cfs, False, _text_rect(x, y, sub, cfs, just)))
        else:
            if lbl and sub:
                lbl_y = core_box.bottom + v_gap + fs
                sub_y = lbl_y + _line_height(cfs)
                items.append((x, lbl_y, just, lbl, fs, lbl_bold, _text_rect(x, lbl_y, lbl, fs, just, bold=lbl_bold)))
                items.append((x, sub_y, just, sub, cfs, False, _text_rect(x, sub_y, sub, cfs, just)))
            elif lbl:
                y = core_box.bottom + v_gap + fs
                items.append((x, y, just, lbl, fs, lbl_bold, _text_rect(x, y, lbl, fs, just, bold=lbl_bold)))
            elif sub:
                y = core_box.bottom + v_gap + cfs
                items.append((x, y, just, sub, cfs, False, _text_rect(x, y, sub, cfs, just)))
    else:
        just = "Left" if cos_t >= 0.35 else "Right"
        x = (core_box.right + gap) if cos_t >= 0.35 else (core_box.left - gap)
        if lbl and sub:
            lbl_y = core_box.cy - 2.0
            sub_y = core_box.cy + cfs + 2.0
            items.append((x, lbl_y, just, lbl, fs, lbl_bold, _text_rect(x, lbl_y, lbl, fs, just, bold=lbl_bold)))
            items.append((x, sub_y, just, sub, cfs, False, _text_rect(x, sub_y, sub, cfs, just)))
        elif lbl:
            y = core_box.cy + fs * 0.35
            items.append((x, y, just, lbl, fs, lbl_bold, _text_rect(x, y, lbl, fs, just, bold=lbl_bold)))
        elif sub:
            y = core_box.cy + cfs * 0.35
            items.append((x, y, just, sub, cfs, False, _text_rect(x, y, sub, cfs, just)))

    return items


def _arc_sample_points(
    cx: float, cy: float, radius: float, start_rad: float, sweep_rad: float, steps: int = 16
) -> list[tuple[float, float]]:
    return [
        (p.x, p.y)
        for p in _prim_arc_points((cx, cy), radius, start_rad, sweep_rad, steps=steps)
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
    return _prim_point_to_segment_dist((px, py), (ax, ay), (bx, by))


def _segments_intersect(
    p0: tuple[float, float],
    p1: tuple[float, float],
    q0: tuple[float, float],
    q1: tuple[float, float],
) -> bool:
    return _prim_segments_intersect(p0, p1, q0, q1)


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
    return _prim_segment_intersects_rect(p0, p1, BBox(r.left, r.top, r.right, r.bottom), pad=pad)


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
    return BBox(r.left, r.top, r.right, r.bottom).distance_to_rect(BBox(px, py, px, py))


def _rect_outside_circle(r: Rect, min_radius: float) -> bool:
    for px in (r.left, r.right):
        for py in (r.top, r.bottom):
            if math.hypot(px, py) < min_radius:
                return False
    return True


def _units_row_layout(
    units: list[Unit],
    fs: float,
    cfs: float,
) -> tuple[list[Unit], float, float, list[tuple[float, float, float]]]:
    """统一计算过滤空单元后的水平物种行几何：(visible_units, total_w, max_h, [(uw, uh, struct_h), ...])。"""
    vis = _visible_units(units)
    total_w = 0.0
    max_h = 0.0
    metrics: list[tuple[float, float, float]] = []
    for idx, u in enumerate(vis):
        if u.is_placeholder:
            disp = _format_chem_label(u.name or u.query or "Species")
            uw = max(28.0, text_width(disp, fs) + 8.0)
            struct_h = fs + 8.0
            uh = struct_h
        else:
            bx0, by0, bx1, by1 = u.mol.bbox()
            struct_w = max(14.0, bx1 - bx0)
            struct_h = max(14.0, by1 - by0)
            cap_w = text_width(_format_chem_label(u.name), cfs) if u.name else 0.0
            uw = max(struct_w, cap_w)
            uh = struct_h + (cfs + 8.0 if u.name else 0.0)
        metrics.append((uw, uh, struct_h))
        total_w += uw + (14.0 if idx < len(vis) - 1 else 0.0)
        max_h = max(max_h, uh)
    return vis, total_w, max_h, metrics


def _units_row_size(units: list[Unit], fs: float, cfs: float) -> tuple[float, float, list[tuple[float, float]]]:
    """估算水平排列的一组物种 Unit（含下方名称与 '+' 间隔）总尺寸 (w, h, [(uw, uh), ...])。"""
    vis, total_w, max_h, metrics = _units_row_layout(units, fs, cfs)
    sizes = [(uw, uh) for uw, uh, _ in metrics]
    if not vis:
        return 0.0, 0.0, []
    return max(26.0, total_w), max(18.0, max_h), sizes


def _units_row_plus_rects(units: list[Unit], cx: float, cy: float, fs: float, cfs: float) -> list[Rect]:
    """返回水平物种行中所有 '+' 符号的精确包围盒列表，供求解器注册障碍物避免推挤碰撞。"""
    vis, total_w, _, metrics = _units_row_layout(units, fs, cfs)
    if len(vis) <= 1:
        return []
    plus_rects: list[Rect] = []
    cur_x = cx - total_w / 2.0
    plus_y = cy + 0.36 * fs
    for idx, (uw, _, _) in enumerate(metrics):
        cur_x += uw
        if idx < len(vis) - 1:
            plus_rects.append(_text_rect(cur_x + 7.0, plus_y, "+", fs, "Center", bold=False))
            cur_x += 14.0
    return plus_rects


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
) -> list[Rect]:
    """将一组可见物种 Unit 水平居中渲染在 (cx, cy)，同步记录非占位符 drawn_units 并返回发射的 '+' 包围盒列表。"""
    vis, total_bw, _, metrics = _units_row_layout(units, fs, cfs)
    if not vis:
        return []
    plus_rects: list[Rect] = []
    cur_x = cx - total_bw / 2.0
    plus_y = cy + 0.36 * fs
    for idx, (u, (uw, _, struct_h)) in enumerate(zip(vis, metrics)):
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
                cap_lbl = _format_chem_label(u.name)
                cap_bold = not bool(_CJK_CHAR_RE.search(cap_lbl))
                parts.append(
                    _cycle_text_el(
                        next(ids),
                        ucx,
                        struct_cy + struct_h / 2.0 + cfs + 4.0,
                        cap_lbl,
                        cfs,
                        ids,
                        bold=cap_bold,
                    )
                )
        cur_x += uw
        if idx < len(vis) - 1:
            plus_x = cur_x + 7.0
            parts.append(_cycle_text_el(next(ids), plus_x, plus_y, "+", fs, ids, bold=False))
            plus_rects.append(_text_rect(plus_x, plus_y, "+", fs, "Center", bold=False))
            cur_x += 14.0
    return plus_rects


def _branch_species_size(br: CycleBranchSpec, fs: float, cfs: float) -> tuple[float, float]:
    """估算单个支路（可能含多个物种+下方名称或纯文本）的总包围盒尺寸 (w, h)。"""
    if _visible_units(br.units):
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
    has_vis_units = bool(_visible_units(oc.units))
    lbl_lines = _wrap_cycle_text(_format_chem_label(oc.label), cfs if has_vis_units else fs, max_wrap_w) if oc.label else []
    sub_lines = _wrap_cycle_text(_format_chem_label(oc.sublabel), cfs, max_wrap_w) if oc.sublabel else []
    if has_vis_units:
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
