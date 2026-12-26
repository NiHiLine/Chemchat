"""单环外切支路物种与弧外侧边标签防碰撞求解（chemchat.cycle.loop_branches）。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..model import Rect
from .geom_helpers import (
    _branch_species_size,
    _point_to_rect_dist,
    _ray_box_half_dist,
    _rect_clears_polylines,
    _rect_outside_circle,
    _rects_overlap,
    _units_row_plus_rects,
)
from .model import CycleBranchSpec, _visible_units
from .richtext_ext import (
    _line_height,
    _multiline_rect,
    _normalize_cycle_text,
    _text_rect,
    text_width,
)


@dataclass
class _LoopBranchCtx:
    """单环支路与边标签求解共享上下文（持有与 _solve_single_loop 相同的可变列表引用）。"""

    radius: float
    s_dir: float
    step_angle: float
    angles: list[float]
    fs: float
    cfs: float
    bond_length: float
    r_b: float
    min_branch_center_r: float
    max_leaving_tip_gap: float
    compact_dual: bool
    tight_dual: bool
    compact_single: bool
    squeeze_branches: bool
    forbidden_x_dir: float
    coupled_edges: set[int] | None
    center_rect: Rect | None
    core_boxes: list[Rect]
    node_outer_rects: list[Rect]
    edge_lines_list: list[list[str]]
    main_arc_pts_list: list[list[tuple[float, float]]]
    off_cycle_axis_zones: list[Rect]
    known_edge_label_rects: list[Rect]
    placed_branch_boxes: list[Rect]
    placed_edge_label_rects: list[Rect]
    branch_arc_pts_list: list[list[tuple[float, float]]]
    all_rects: list[Rect]


def _rotate_dir(dx_v: float, dy_v: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return dx_v * ca - dy_v * sa, dx_v * sa + dy_v * ca


def _branch_box_valid(
    ctx: _LoopBranchCtx,
    cand_box: Rect,
    arc_pts: list[tuple[float, float]],
    *,
    is_text: bool,
    arc_pad_override: float | None = None,
) -> bool:
    min_branch_center_r = ctx.min_branch_center_r
    compact_dual = ctx.compact_dual
    compact_single = ctx.compact_single
    radius = ctx.radius
    main_arc_pts_list = ctx.main_arc_pts_list
    center_rect = ctx.center_rect
    core_boxes = ctx.core_boxes
    node_outer_rects = ctx.node_outer_rects
    placed_branch_boxes = ctx.placed_branch_boxes
    known_edge_label_rects = ctx.known_edge_label_rects
    placed_edge_label_rects = ctx.placed_edge_label_rects
    if math.hypot(cand_box.cx, cand_box.cy) < min_branch_center_r:
        return False
    if not compact_dual and not compact_single:
        if not _rect_outside_circle(cand_box, radius + 6.0):
            return False

    main_pad = 4.0 if is_text else 5.0
    arc_pad = arc_pad_override if arc_pad_override is not None else (3.2 if is_text else 4.0)
    core_pad = 4.5 if is_text else 5.5
    outer_pad = 4.2 if is_text else 5.0
    br_pad = 4.2 if is_text else 5.0
    el_pad = 4.2 if is_text else 4.8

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


def _try_leaving_2d_forward(
    ctx: _LoopBranchCtx,
    bw: float,
    bh: float,
    base_x: float,
    base_y: float,
    fwd_x: float,
    fwd_y: float,
    arc_pts: list[tuple[float, float]],
    *,
    max_gap: float = 10.0,
) -> tuple[float, float, Rect] | None:
    """Leaving 2D 支路结构严格前向搜索：优先锁定前向切线 ±18° 且距箭尖 <= 8.0 pt（防垂直下坠），拥挤时再放宽至 ±24° / <= max_gap。"""
    off_cycle_axis_zones = ctx.off_cycle_axis_zones
    compact_dual = ctx.compact_dual
    forbidden_x_dir = ctx.forbidden_x_dir
    radius = ctx.radius
    squeeze_branches = ctx.squeeze_branches
    def _search_cone(
        deg_list: tuple[float, ...],
        gap_list: tuple[float, ...],
        max_ang: float,
        gap_cap: float,
        ang_weight: float,
        width_weight: float,
    ) -> tuple[float, float, Rect] | None:
        best_c: tuple[float, float, Rect] | None = None
        best_s = float("inf")
        for deg_off in deg_list:
            dx_c, dy_c = _rotate_dir(fwd_x, fwd_y, deg_off)
            dlen = math.hypot(dx_c, dy_c) or 1.0
            dx_c, dy_c = dx_c / dlen, dy_c / dlen
            half_ext = _ray_box_half_dist(bw, bh, dx_c, dy_c)
            for gap_k in gap_list:
                if gap_k > gap_cap:
                    continue
                cx_c = base_x + dx_c * (half_ext + gap_k)
                cy_c = base_y + dy_c * (half_ext + gap_k)
                b_c = Rect(cx_c - bw / 2.0, cy_c - bh / 2.0, cx_c + bw / 2.0, cy_c + bh / 2.0)
                if not _branch_box_valid(ctx, b_c, arc_pts, is_text=False, arc_pad_override=2.8):
                    continue
                end_gap = _point_to_rect_dist(base_x, base_y, b_c)
                if end_gap > gap_cap - 0.02:
                    continue
                vx_b, vy_b = b_c.cx - base_x, b_c.cy - base_y
                vlen_b = math.hypot(vx_b, vy_b) or 1.0
                cos_a = max(-1.0, min(1.0, (vx_b * fwd_x + vy_b * fwd_y) / vlen_b))
                ang_dev = math.degrees(math.acos(cos_a))
                if ang_dev > max_ang:
                    continue
                oc_zone_pen = 60.0 if any(_rects_overlap(b_c, oz, pad=2.0) for oz in off_cycle_axis_zones) else 0.0
                corr_tie = 0.0
                if compact_dual and forbidden_x_dir != 0.0:
                    inward_p1 = (b_c.right if forbidden_x_dir > 0 else -b_c.left) - radius
                    if inward_p1 > 0.0:
                        corr_tie = (1.80 if squeeze_branches else 0.45) * inward_p1
                width_tie = width_weight * max(0.0, max(abs(b_c.left), abs(b_c.right)) - (radius + 60.0)) if compact_dual else 0.0
                sc = end_gap + ang_weight * ang_dev + corr_tie + width_tie + oc_zone_pen
                if sc < best_s:
                    best_s = sc
                    best_c = (cx_c, cy_c, b_c)
                break
        return best_c

    tight_hit = _search_cone(
        (0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0, 12.0, -12.0, 15.0, -15.0, 17.5, -17.5),
        (2.2, 3.0, 3.8, 4.6, 5.4, 6.2, 7.0, 7.8),
        max_ang=18.0,
        gap_cap=min(8.0, max_gap),
        ang_weight=0.38,
        width_weight=0.08,
    )
    if tight_hit is not None:
        return tight_hit
    return _search_cone(
        (0.0, 4.0, -4.0, 8.0, -8.0, 12.0, -12.0, 16.0, -16.0, 20.0, -20.0, 24.0, -24.0),
        (2.2, 3.0, 3.8, 4.6, 5.4, 6.2, 7.0, 7.8, 8.6, 9.4, 9.9),
        max_ang=24.8,
        gap_cap=max_gap,
        ang_weight=0.16,
        width_weight=(0.35 if squeeze_branches else 0.06),
    )


def _place_branch_species(
    ctx: _LoopBranchCtx,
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
    r_b_cur: float | None = None,
) -> tuple[float, float, str, Rect]:
    r_b = ctx.r_b
    s_dir = ctx.s_dir
    cfs = ctx.cfs
    fs = ctx.fs
    compact_dual = ctx.compact_dual
    tight_dual = ctx.tight_dual
    forbidden_x_dir = ctx.forbidden_x_dir
    radius = ctx.radius
    max_leaving_tip_gap = ctx.max_leaving_tip_gap
    node_outer_rects = ctx.node_outer_rects
    squeeze_branches = ctx.squeeze_branches
    off_cycle_axis_zones = ctx.off_cycle_axis_zones
    placed_branch_boxes = ctx.placed_branch_boxes
    all_rects = ctx.all_rects
    r_use = r_b if r_b_cur is None else r_b_cur
    tx_dir, ty_dir = math.cos(end_ang), math.sin(end_ang)
    fwd_x = s_dir * ty_dir
    fwd_y = -s_dir * tx_dir
    tan_x, tan_y = (-fwd_x, -fwd_y) if is_entering else (fwd_x, fwd_y)
    ex, ey = 0.72 * tan_x + 0.28 * ux, 0.72 * tan_y + 0.28 * uy
    elen = math.hypot(ex, ey) or 1.0
    ex, ey = ex / elen, ey / elen

    base_x = cbx + r_use * tx_dir
    base_y = cby + r_use * ty_dir
    vis_br_units = _visible_units(br.units)
    is_text_only = (not vis_br_units) and bool(br.text)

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
                if not _branch_box_valid(ctx, c_box, arc_pts, is_text=is_text_only):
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
        th = 1.05 * cfs
        init_gap = 4.5 if tight_dual else (5.0 if compact_dual else 5.5)
        step_d = 3.5

        best_txt: tuple[float, float, str, Rect] | None = None
        best_txt_score = float("inf")

        # Leaving 支路 Phase 1：严格沿出射箭尖前向切线 ±23° 与 <= max_leaving_tip_gap 紧贴放置（视觉中心对准前向射线）
        if not is_entering:
            for deg_off in (0.0, 6.0, -6.0, 12.0, -12.0, 18.0, -18.0, 23.0, -23.0):
                dx_c, dy_c = _rotate_dir(fwd_x, fwd_y, deg_off)
                dlen = math.hypot(dx_c, dy_c) or 1.0
                dx_c, dy_c = dx_c / dlen, dy_c / dlen
                half_ext = _ray_box_half_dist(tw, th, dx_c, dy_c)
                for gap_k in (4.5, 6.0, 7.5, 9.0, 10.5, 11.4):
                    if gap_k > max_leaving_tip_gap:
                        continue
                    ccx = base_x + dx_c * (half_ext + gap_k)
                    ccy = base_y + dy_c * (half_ext + gap_k)
                    # text_bbox_from_baseline 1 行文本中心 cy = py - 0.275 * fs => py = ccy + 0.275 * fs
                    ay_c = ccy + 0.275 * cfs
                    b_c = _text_rect(ccx, ay_c, disp_text, cfs, "Center")
                    if not _branch_box_valid(ctx, b_c, arc_pts, is_text=True):
                        continue
                    end_gap = _point_to_rect_dist(base_x, base_y, b_c)
                    if end_gap > max_leaving_tip_gap + 0.05:
                        continue
                    vx_b, vy_b = b_c.cx - base_x, b_c.cy - base_y
                    vlen_b = math.hypot(vx_b, vy_b) or 1.0
                    cos_a = max(-1.0, min(1.0, (vx_b * fwd_x + vy_b * fwd_y) / vlen_b))
                    ang_dev = math.degrees(math.acos(cos_a))
                    if ang_dev > 24.5:
                        continue
                    sc = end_gap + 0.15 * ang_dev
                    if sc < best_txt_score:
                        best_txt_score = sc
                        best_txt = (ccx, ay_c, "Center", b_c)
                    break

        if best_txt is None:
            cand_dirs: list[tuple[float, float]] = [
                (tan_x, tan_y),
                (ex, ey),
                (ux, uy),
                _rotate_dir(ex, ey, 20.0),
                _rotate_dir(ex, ey, -20.0),
                _rotate_dir(ex, ey, 40.0),
                _rotate_dir(ex, ey, -40.0),
                _rotate_dir(ex, ey, 60.0),
                _rotate_dir(ex, ey, -60.0),
            ]
            if compact_dual:
                cand_dirs.extend([
                    _rotate_dir(ex, ey, 75.0),
                    _rotate_dir(ex, ey, -75.0),
                    _rotate_dir(ex, ey, 95.0),
                    _rotate_dir(ex, ey, -95.0),
                    _rotate_dir(ex, ey, 115.0),
                    _rotate_dir(ex, ey, -115.0),
                    _rotate_dir(ex, ey, 135.0),
                    _rotate_dir(ex, ey, -135.0),
                    (-tan_x, -tan_y),
                ])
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
                y_off = cfs * 0.275 if c_just != "Center" else (0.0 if dy_c < 0 else cfs * 0.80)
                for step_k in range(16):
                    dist_k = init_gap + step_k * step_d
                    cx_c = base_x + dx_c * dist_k
                    cy_c = base_y + dy_c * dist_k + y_off
                    b_c = _text_rect(cx_c, cy_c, disp_text, cfs, c_just)
                    if _branch_box_valid(ctx, b_c, arc_pts, is_text=True):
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
                y_off = cfs * 0.275 if c_just != "Center" else (0.0 if ey < 0 else cfs * 0.80)
                ax = base_x + ex * init_gap
                ay = base_y + ey * init_gap + y_off
                box = _text_rect(ax, ay, disp_text, cfs, c_just)
                for _ in range(28):
                    if _branch_box_valid(ctx, box, arc_pts, is_text=True):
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

        best_2d: tuple[float, float, Rect] | None = None
        best_2d_score = float("inf")

        # Leaving 2D 支路结构 Phase 1：严格锁定前向切线 ±25° 且箭尖到外框 <= 10.0 pt，严禁退化到 90° 正下方
        if not is_entering:
            max_leaving_2d_gap = min(10.0, max_leaving_tip_gap)
            best_2d = _try_leaving_2d_forward(ctx, 
                bw, bh, base_x, base_y, fwd_x, fwd_y, arc_pts, max_gap=max_leaving_2d_gap
            )
            # 仅在双循环紧凑单页模式 (tight_dual) 且超宽结构 (> 65 pt，如二苯乙炔/长链底物) 越出紧凑横宽预算时，
            # 交由后续 Phase 2 做收拢；所有常规有机小分子（如甲苯 <= 55 pt）严守 ±25° 前向落位
            allow_wide_leaving_p2 = bool(tight_dual and bw > 65.0)
            if best_2d is not None and allow_wide_leaving_p2:
                b2_box = best_2d[2]
                inward_chk = (b2_box.right if forbidden_x_dir > 0 else -b2_box.left) - radius if forbidden_x_dir != 0.0 else 0.0
                if inward_chk > 12.0 or max(abs(b2_box.left), abs(b2_box.right)) > radius + 54.0:
                    best_2d = None
            if best_2d is None and not allow_wide_leaving_p2:
                # 仅在极度拥挤时沿 ±24° 前向扇区小步外延，绝不偏转 ~90° 甩到箭杆下方
                for deg_off in (0.0, 6.0, -6.0, 12.0, -12.0, 18.0, -18.0, 24.0, -24.0):
                    dx_c, dy_c = _rotate_dir(fwd_x, fwd_y, deg_off)
                    dlen = math.hypot(dx_c, dy_c) or 1.0
                    dx_c, dy_c = dx_c / dlen, dy_c / dlen
                    half_ext = _ray_box_half_dist(bw, bh, dx_c, dy_c)
                    for gap_k in (10.5, 12.0, 14.0, 16.5, 19.5, 23.0):
                        cx_c = base_x + dx_c * (half_ext + gap_k)
                        cy_c = base_y + dy_c * (half_ext + gap_k)
                        b_c = Rect(cx_c - bw / 2.0, cy_c - bh / 2.0, cx_c + bw / 2.0, cy_c + bh / 2.0)
                        if not _branch_box_valid(ctx, b_c, arc_pts, is_text=False, arc_pad_override=2.8):
                            continue
                        end_gap = _point_to_rect_dist(base_x, base_y, b_c)
                        sc = end_gap + 0.16 * abs(deg_off)
                        if sc < best_2d_score:
                            best_2d_score = sc
                            best_2d = (cx_c, cy_c, b_c)
                        break
            if best_2d is None and not allow_wide_leaving_p2:
                half_ext = _ray_box_half_dist(bw, bh, fwd_x, fwd_y)
                cx_f = base_x + fwd_x * (half_ext + 7.5)
                cy_f = base_y + fwd_y * (half_ext + 7.5)
                best_2d = (cx_f, cy_f, Rect(cx_f - bw / 2.0, cy_f - bh / 2.0, cx_f + bw / 2.0, cy_f + bh / 2.0))
        elif not squeeze_branches and (not tight_dual or bw <= 58.0):
            # Entering 2D 支路结构（如碘苯）：优先紧贴进料箭尾 <= 10.0 pt
            enter_dirs: list[tuple[float, float]] = [
                (tan_x, tan_y),
                (ex, ey),
                (ux, uy),
                _rotate_dir(tan_x, tan_y, 18.0),
                _rotate_dir(tan_x, tan_y, -18.0),
                _rotate_dir(ex, ey, 25.0),
                _rotate_dir(ex, ey, -25.0),
            ]
            for dx_c, dy_c in enter_dirs:
                dlen = math.hypot(dx_c, dy_c) or 1.0
                dx_c, dy_c = dx_c / dlen, dy_c / dlen
                half_ext = _ray_box_half_dist(bw, bh, dx_c, dy_c)
                for gap_k in (2.6, 3.6, 4.6, 5.6, 6.6, 7.6, 8.6, 9.6):
                    cx_c = base_x + dx_c * (half_ext + gap_k)
                    cy_c = base_y + dy_c * (half_ext + gap_k)
                    b_c = Rect(cx_c - bw / 2.0, cy_c - bh / 2.0, cx_c + bw / 2.0, cy_c + bh / 2.0)
                    if not _branch_box_valid(ctx, b_c, arc_pts, is_text=False, arc_pad_override=3.0):
                        continue
                    end_gap = _point_to_rect_dist(base_x, base_y, b_c)
                    if end_gap > 10.0:
                        continue
                    corr_pen = 0.0
                    if compact_dual and forbidden_x_dir != 0.0:
                        inward = (b_c.right if forbidden_x_dir > 0 else -b_c.left) - radius
                        if inward > 0.0:
                            corr_pen = (1.60 if tight_dual else 0.55) * inward
                    width_pen = (
                        0.18 * max(0.0, max(abs(b_c.left), abs(b_c.right)) - (radius + 64.0))
                        if compact_dual
                        else 0.0
                    )
                    oc_zone_pen = 75.0 if any(_rects_overlap(b_c, oz, pad=2.5) for oz in off_cycle_axis_zones) else 0.0
                    dir_pen = 0.35 * (1.0 - (dx_c * ex + dy_c * ey))
                    sc = end_gap + corr_pen + width_pen + dir_pen + oc_zone_pen
                    if sc < best_2d_score:
                        best_2d_score = sc
                        best_2d = (cx_c, cy_c, b_c)
                    break

        if best_2d is None:
            cand_dirs_2d: list[tuple[float, float]] = [
                (tan_x, tan_y),
                (ex, ey),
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

            def _eval_2d_cand(cx_c: float, cy_c: float, dx_ref: float, dy_ref: float) -> bool:
                nonlocal best_2d, best_2d_score
                b_c = Rect(cx_c - bw / 2.0, cy_c - bh / 2.0, cx_c + bw / 2.0, cy_c + bh / 2.0)
                if not _branch_box_valid(ctx, b_c, arc_pts, is_text=False):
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
                far_pen = (
                    ((8.5 if bw <= 80.0 else 5.5) * max(0.0, end_gap - (16.0 if bw <= 80.0 else 18.0)))
                    if squeeze_branches
                    else (3.5 * max(0.0, end_gap - 18.0) if tight_dual else 0.0)
                )
                dir_pen = 0.4 * (1.0 - (dx_ref * ex + dy_ref * ey))
                oc_zone_pen = (95.0 if squeeze_branches else 140.0) if any(_rects_overlap(b_c, oz, pad=3.0) for oz in off_cycle_axis_zones) else 0.0
                sc = end_gap + far_pen + corr_pen + width_pen + dir_pen + oc_zone_pen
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
    if not is_text_only and len(vis_br_units) > 1:
        for pr in _units_row_plus_rects(vis_br_units, ax, ay, fs, cfs):
            all_rects.append(pr)
    return ax, ay, just, box


def _edge_label_clear(
    ctx: _LoopBranchCtx,
    r_cand: Rect,
    *,
    pad: float = 4.0,
    arc_pad: float | None = None,
) -> bool:
    center_rect = ctx.center_rect
    core_boxes = ctx.core_boxes
    node_outer_rects = ctx.node_outer_rects
    placed_branch_boxes = ctx.placed_branch_boxes
    placed_edge_label_rects = ctx.placed_edge_label_rects
    main_arc_pts_list = ctx.main_arc_pts_list
    branch_arc_pts_list = ctx.branch_arc_pts_list
    eff_arc_pad = max(3.5, pad - 0.5) if arc_pad is None else max(2.5, arc_pad)
    if center_rect is not None and _rects_overlap(r_cand, center_rect, pad=pad):
        return False
    if any(_rects_overlap(r_cand, cb, pad=pad) for cb in core_boxes):
        return False
    if any(_rects_overlap(r_cand, nr, pad=pad) for nr in node_outer_rects):
        return False
    if any(_rects_overlap(r_cand, pb, pad=pad) for pb in placed_branch_boxes):
        return False
    if any(_rects_overlap(r_cand, er, pad=pad) for er in placed_edge_label_rects):
        return False
    if not _rect_clears_polylines(r_cand, main_arc_pts_list, pad=eff_arc_pad):
        return False
    if branch_arc_pts_list and not _rect_clears_polylines(r_cand, branch_arc_pts_list, pad=eff_arc_pad):
        return False
    return True


def _edge_label_arrows_clear(ctx: _LoopBranchCtx, r_cand: Rect, *, arc_pad: float = 2.5) -> bool:
    """硬门槛校验：边标签文本框（带 >= 2.5 pt 缓冲）与任意主环弧线和支路弧线严格零相交。"""
    if not _rect_clears_polylines(r_cand, ctx.main_arc_pts_list, pad=arc_pad):
        return False
    if ctx.branch_arc_pts_list and not _rect_clears_polylines(r_cand, ctx.branch_arc_pts_list, pad=arc_pad):
        return False
    return True


def _place_edge_label_exterior_first(
    ctx: _LoopBranchCtx,
    edge_idx: int,
    elines: list[str],
    theta_m: float,
    a_start: float,
    sweep: float,
    has_in: bool,
    has_out: bool,
) -> tuple[float, float, str, Rect]:
    """默认将基元步骤名称排在主弧外侧；硬要求文本框（含 >=2.5 pt 缓冲）与主/支路弧线零相交。
    外侧被支路弧或支路物种占据时，自动选择清晰的弧内侧或远离支路弧的切向安全位。"""
    coupled_edges = ctx.coupled_edges
    cfs = ctx.cfs
    s_dir = ctx.s_dir
    radius = ctx.radius
    forbidden_x_dir = ctx.forbidden_x_dir
    compact_dual = ctx.compact_dual
    compact_single = ctx.compact_single
    tight_dual = ctx.tight_dual
    squeeze_branches = ctx.squeeze_branches
    edge_lines_list = ctx.edge_lines_list
    angles = ctx.angles
    step_angle = ctx.step_angle
    bond_length = ctx.bond_length
    ux, uy = math.cos(theta_m), math.sin(theta_m)
    is_coupled = bool(coupled_edges is not None and edge_idx in coupled_edges)
    max_lw = max((text_width(ln, cfs) for ln in elines), default=12.0)
    lh = len(elines) * _line_height(cfs)

    # 优先沿开放弧外侧采样角度（有单侧支路时优先偏移至远离支路弧的开放半弧）
    abs_sw = abs(sweep)
    if has_in and not has_out:
        ang_fracs = (0.28, 0.36, 0.18, 0.0, -0.22, -0.34, 0.44)
    elif has_out and not has_in:
        ang_fracs = (-0.28, -0.36, -0.18, 0.0, 0.22, 0.34, -0.44)
    elif has_in and has_out:
        ang_fracs = (0.0, 0.30, -0.30, 0.42, -0.42)
    else:
        ang_fracs = (0.0, 0.16, -0.16, 0.28, -0.28)

    # 耦合桥接边（如 SET 对应的单电子氧化/SET 还原）：优先置于本环内侧，严禁外溢到中央桥接通道或 SET 箭杆下方
    if is_coupled:
        best_coupled_in: tuple[float, float, str, Rect] | None = None
        best_coupled_sc = float("inf")
        for pad_try in (3.5, 2.5):
            for af in (0.0, 0.14, -0.14, 0.24, -0.24, 0.34, -0.34):
                cand_ang = theta_m + s_dir * af * abs_sw
                cux, cuy = math.cos(cand_ang), math.sin(cand_ang)
                if cux > 0.28:
                    in_just = "Right"
                elif cux < -0.28:
                    in_just = "Left"
                else:
                    in_just = "Center"
                for r_off in (8.5, 11.5, 15.0, 19.0, 23.0):
                    in_lr = max(14.0, radius - r_off)
                    in_lx = in_lr * cux
                    in_ly = in_lr * cuy
                    if in_just == "Center":
                        in_ly -= math.copysign(0.5 * lh + 3.0, cuy if abs(cuy) > 0.1 else 1.0)
                    r_cand = _multiline_rect(in_lx, in_ly, elines, cfs, in_just)
                    if forbidden_x_dir > 0.0 and r_cand.right > radius - 2.5:
                        continue
                    if forbidden_x_dir < 0.0 and r_cand.left < -radius + 2.5:
                        continue
                    if not _edge_label_clear(ctx, r_cand, pad=pad_try):
                        continue
                    sc = r_off + 18.0 * abs(af)
                    if sc < best_coupled_sc:
                        best_coupled_sc = sc
                        best_coupled_in = (in_lx, in_ly, in_just, r_cand)
                    break
            if best_coupled_in is not None:
                return best_coupled_in

    best_ext: tuple[float, float, str, Rect] | None = None
    best_ext_score = float("inf")
    rad_offsets = (7.5, 11.0, 15.0, 20.0, 26.0, 34.0) if (compact_dual or compact_single) else (10.0, 15.0, 21.0, 28.0, 36.0)
    for af in ang_fracs:
        cand_ang = theta_m + s_dir * af * abs_sw
        cux, cuy = math.cos(cand_ang), math.sin(cand_ang)
        if abs(cux) < 0.32:
            c_just = "Center"
        elif cux > 0:
            c_just = "Left"
        else:
            c_just = "Right"
        for r_off in rad_offsets:
            extra_y = (0.5 * lh + 2.0) if (c_just == "Center" and abs(cuy) > 0.3) else 0.0
            lr = radius + r_off + extra_y
            lx, ly = lr * cux, lr * cuy
            r_cand = _multiline_rect(lx, ly, elines, cfs, c_just)
            if math.hypot(r_cand.cx, r_cand.cy) <= radius + 2.0:
                continue
            if not _edge_label_clear(ctx, r_cand, pad=4.0):
                continue
            corr_pen = 0.0
            if compact_dual and forbidden_x_dir != 0.0:
                inward = (r_cand.right if forbidden_x_dir > 0 else -r_cand.left) - radius
                if is_coupled and inward > 0.0:
                    # 耦合边严禁外侧探入中央桥接通道
                    continue
                if inward > 0.0:
                    corr_pen = 1.2 * inward
            width_pen = (
                0.35 * max(0.0, max(abs(r_cand.left), abs(r_cand.right)) - (radius + 54.0))
                if (compact_dual or compact_single)
                else 0.0
            )
            sc = r_off + 16.0 * abs(af) + corr_pen + width_pen
            if sc < best_ext_score:
                best_ext_score = sc
                best_ext = (lx, ly, c_just, r_cand)
            break

    # 极限单页紧缩模式（仅在 tight=True 且 squeeze=True 仍溢页时启用）：对两侧外探步名优先检查干净的环内安全位以收敛整图宽度
    if tight_dual and squeeze_branches and abs(ux) > 0.45:
        in_lr_sq = max(18.0, radius - 9.0)
        in_just_sq = "Right" if ux > 0.35 else "Left"
        in_lx_sq, in_ly_sq = in_lr_sq * ux, in_lr_sq * uy
        in_rect_sq = _multiline_rect(in_lx_sq, in_ly_sq, elines, cfs, in_just_sq)
        if _edge_label_clear(ctx, in_rect_sq, pad=3.5):
            return in_lx_sq, in_ly_sq, in_just_sq, in_rect_sq

    if best_ext is not None:
        return best_ext

    # 备选 1：搜索弧内侧（与 center_rect / 节点 / 已放标签 / 主弧 / 支路弧均严格零碰撞且 >=2.5 pt 弧线净空）
    opp_inside_w = 0.0
    for oi, o_lines in enumerate(edge_lines_list):
        if oi != edge_idx and o_lines:
            o_ang = angles[oi] + s_dir * (0.5 * step_angle)
            if math.cos(o_ang) * ux < -0.25 and math.sin(o_ang) * uy >= -0.25:
                # 若对侧边已定位且位于环外，则无需按双侧同驻环内预留弦宽
                opp_is_outside = oi < len(ctx.placed_edge_label_rects) and (
                    math.hypot(ctx.placed_edge_label_rects[oi].cx, ctx.placed_edge_label_rects[oi].cy) > radius
                )
                if not opp_is_outside:
                    opp_inside_w = max((text_width(ln, cfs) for ln in o_lines), default=max_lw)
                break
    min_req_chord = 1.25 * (max_lw + opp_inside_w + 0.8 * bond_length)

    def _search_interior(*, check_chord: bool) -> tuple[float, float, str, Rect] | None:
        best_in: tuple[float, float, str, Rect] | None = None
        best_in_sc = float("inf")
        for pad_try, arc_pad_try in ((4.0, 3.5), (3.0, 2.8), (2.5, 2.5)):
            for af in (0.0, -0.14, 0.14, -0.24, 0.24, -0.34, 0.34):
                cand_ang = theta_m + s_dir * af * abs_sw
                cux, cuy = math.cos(cand_ang), math.sin(cand_ang)
                if cux > 0.35:
                    in_just = "Right"
                elif cux < -0.35:
                    in_just = "Left"
                else:
                    in_just = "Center"
                for r_off in (8.5, 10.5, 13.5, 17.0, 21.0):
                    in_lr = max(14.0 if compact_dual else 20.0, radius - r_off)
                    in_lx = in_lr * cux
                    in_ly = in_lr * cuy
                    if in_just == "Center":
                        in_ly -= math.copysign(0.5 * lh + 4.0, cuy if abs(cuy) > 0.1 else 1.0)
                    r_cand = _multiline_rect(in_lx, in_ly, elines, cfs, in_just)
                    if check_chord:
                        chord_at_y = 2.0 * math.sqrt(max(0.0, radius * radius - r_cand.cy * r_cand.cy))
                        if chord_at_y < min_req_chord:
                            continue
                    if not _edge_label_clear(ctx, r_cand, pad=pad_try, arc_pad=arc_pad_try):
                        continue
                    sc = r_off + 18.0 * abs(af)
                    if sc < best_in_sc:
                        best_in_sc = sc
                        best_in = (in_lx, in_ly, in_just, r_cand)
                    break
            if best_in is not None:
                return best_in
        return None

    in_hit = _search_interior(check_chord=True)
    if in_hit is not None:
        return in_hit

    # 备选 2：近弧外侧切向/径向安全外推（限制 r_off <= 34 pt 以防标签飘离弧段，且严格满足弧线 >= 2.5 pt 硬净空）
    c_just = "Center" if abs(ux) < 0.32 else ("Left" if ux > 0 else "Right")
    for pad_try, arc_pad_try in ((3.5, 3.0), (2.5, 2.5)):
        for deg_off in (0.0, -14.0, 14.0, -26.0, 26.0, -38.0, 38.0):
            cand_ang = theta_m + math.radians(deg_off)
            cux, cuy = math.cos(cand_ang), math.sin(cand_ang)
            cand_just = "Center" if abs(cux) < 0.32 else ("Left" if cux > 0 else "Right")
            for r_off in (12.0, 18.0, 25.0, 34.0):
                lx = (radius + r_off) * cux
                ly = (radius + r_off) * cuy
                r_cand = _multiline_rect(lx, ly, elines, cfs, cand_just)
                if _edge_label_clear(ctx, r_cand, pad=pad_try, arc_pad=arc_pad_try):
                    return lx, ly, cand_just, r_cand

    # 备选 3：近弧外侧彻底被支路占满时，优先采纳零重叠且严格远离所有弧线的干净环内位置
    in_relaxed = _search_interior(check_chord=False)
    if in_relaxed is not None:
        return in_relaxed

    # 备选 4：远外侧安全外推（仅当近弧外侧与环内均无空位时启用）
    for pad_try, arc_pad_try in ((3.5, 3.0), (2.5, 2.5)):
        for deg_off in (0.0, -14.0, 14.0, -26.0, 26.0, -38.0, 38.0):
            cand_ang = theta_m + math.radians(deg_off)
            cux, cuy = math.cos(cand_ang), math.sin(cand_ang)
            cand_just = "Center" if abs(cux) < 0.32 else ("Left" if cux > 0 else "Right")
            for r_off in (44.0, 56.0, 70.0):
                lx = (radius + r_off) * cux
                ly = (radius + r_off) * cuy
                r_cand = _multiline_rect(lx, ly, elines, cfs, cand_just)
                if _edge_label_clear(ctx, r_cand, pad=pad_try, arc_pad=arc_pad_try):
                    return lx, ly, cand_just, r_cand

    # 最终兜底：即使在极端拥挤下也绝不允许压线，搜索满足 _edge_label_arrows_clear(..., arc_pad=2.5) 的最近安全位
    best_safe: tuple[float, float, str, Rect] | None = None
    best_safe_key: tuple[int, float] = (999, float("inf"))
    all_obstacles = (
        ([ctx.center_rect] if ctx.center_rect is not None else [])
        + list(ctx.core_boxes)
        + list(ctx.node_outer_rects)
        + list(ctx.placed_branch_boxes)
        + list(ctx.placed_edge_label_rects)
    )
    for deg_off in (0.0, -18.0, 18.0, -36.0, 36.0, -54.0, 54.0):
        cand_ang = theta_m + math.radians(deg_off)
        cux, cuy = math.cos(cand_ang), math.sin(cand_ang)
        for side_in, r_offs in ((True, (9.0, 13.0, 18.0, 24.0)), (False, (14.0, 22.0, 32.0, 44.0, 58.0, 74.0))):
            for r_off in r_offs:
                lr = max(12.0, radius - r_off) if side_in else (radius + r_off)
                cand_just = (
                    ("Right" if cux > 0.35 else ("Left" if cux < -0.35 else "Center"))
                    if side_in
                    else ("Center" if abs(cux) < 0.32 else ("Left" if cux > 0 else "Right"))
                )
                lx, ly = lr * cux, lr * cuy
                r_cand = _multiline_rect(lx, ly, elines, cfs, cand_just)
                if not _edge_label_arrows_clear(ctx, r_cand, arc_pad=2.5):
                    continue
                hits = sum(1 for ob in all_obstacles if _rects_overlap(r_cand, ob, pad=1.0))
                key = (hits, r_off + 0.5 * abs(deg_off))
                if key < best_safe_key:
                    best_safe_key = key
                    best_safe = (lx, ly, cand_just, r_cand)
    if best_safe is not None:
        return best_safe

    lx = (radius + 22.0) * ux
    ly = (radius + 22.0) * uy
    return lx, ly, c_just, _multiline_rect(lx, ly, elines, cfs, c_just)
