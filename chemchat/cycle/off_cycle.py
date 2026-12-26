"""环外静息态/失活/预催化剂活化分支正交避障求解（chemchat.cycle.off_cycle）。"""
from __future__ import annotations

import math

from ..model import Rect
from .geom_helpers import (
    _off_cycle_block_size,
    _ray_box_half_dist,
    _ray_rect_exit_dist,
    _rect_clears_polylines,
    _rect_outside_circle,
    _rects_overlap,
    _segment_clears_polylines,
    _segment_intersects_rect,
    _units_row_plus_rects,
)
from .model import CycleSubLoopSpec, _visible_units
from .richtext_ext import (
    _line_height,
    _multiline_rect,
    _normalize_cycle_text,
    text_width,
)


def _compute_off_cycle_axis_zones(
    loop: CycleSubLoopSpec,
    core_boxes: list[Rect],
    angles: list[float],
    *,
    n: int,
    tight_dual: bool,
    squeeze_branches: bool,
    forbidden_x_dir: float,
) -> list[Rect]:
    """预留环外预催化剂及顶部/上部支路首选正交轴向外延伸带，避免 2D 进料支路滑移占据其垂直走廊。"""
    off_cycle_axis_zones: list[Rect] = []
    _oc_side_axes = {
        "top": (0.0, -1.0),
        "bottom": (0.0, 1.0),
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
    }
    for oc_spec in loop.off_cycle:
        ni_oc = oc_spec.node_index
        if not (0 <= ni_oc < n):
            continue
        nb_oc = core_boxes[ni_oc]
        rx_oc, ry_oc = math.cos(angles[ni_oc]), math.sin(angles[ni_oc])
        if squeeze_branches and oc_spec.kind != "precatalyst" and ry_oc > -0.35:
            continue
        if oc_spec.side in _oc_side_axes:
            ax_oc, ay_oc = _oc_side_axes[oc_spec.side]
        elif ry_oc <= -0.45:
            ax_oc, ay_oc = 0.0, -1.0
        elif ry_oc >= 0.45 and not squeeze_branches:
            ax_oc, ay_oc = 0.0, 1.0
        elif rx_oc >= 0.0 and forbidden_x_dir <= 0.0 and not squeeze_branches:
            ax_oc, ay_oc = 1.0, 0.0
        elif rx_oc < 0.0 and forbidden_x_dir >= 0.0 and not squeeze_branches:
            ax_oc, ay_oc = -1.0, 0.0
        else:
            continue
        hw_oc = 18.0 if tight_dual else 22.0
        if ay_oc < -0.5:
            off_cycle_axis_zones.append(Rect(nb_oc.cx - hw_oc, nb_oc.top - 78.0, nb_oc.cx + hw_oc, nb_oc.top - 4.0))
        elif ay_oc > 0.5:
            off_cycle_axis_zones.append(Rect(nb_oc.cx - hw_oc, nb_oc.bottom + 4.0, nb_oc.cx + hw_oc, nb_oc.bottom + 78.0))
        elif ax_oc > 0.5:
            off_cycle_axis_zones.append(Rect(nb_oc.right + 4.0, nb_oc.cy - hw_oc, nb_oc.right + 72.0, nb_oc.cy + hw_oc))
        elif ax_oc < -0.5:
            off_cycle_axis_zones.append(Rect(nb_oc.left - 72.0, nb_oc.cy - hw_oc, nb_oc.left - 4.0, nb_oc.cy + hw_oc))
    return off_cycle_axis_zones


def _place_off_cycle_branches(
    loop: CycleSubLoopSpec,
    *,
    n: int,
    angles: list[float],
    s_dir: float,
    step_angle: float,
    radius: float,
    fs: float,
    cfs: float,
    compact_dual: bool,
    tight_dual: bool,
    forbidden_x_dir: float,
    forbidden_bridge_y_signs: set[int] | None,
    coupled_edges: set[int] | None,
    core_boxes: list[Rect],
    node_outer_rects: list[Rect],
    node_outer_by_node: list[list[Rect]],
    center_rect: Rect | None,
    placed_branch_boxes: list[Rect],
    placed_edge_label_rects: list[Rect],
    main_arc_pts_list: list[list[tuple[float, float]]],
    branch_arc_pts_list: list[list[tuple[float, float]]],
    all_rects: list[Rect],
) -> tuple[list[dict], list[Rect], list[Rect]]:
    """环外静息态/失活/预催化剂活化分支（off_cycle）正交优先避障布局（原地追加 all_rects）。"""
    off_cycle_meta: list[dict] = []
    off_cycle_boxes: list[Rect] = []
    off_cycle_reag_boxes: list[Rect] = []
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
            "top": (-math.pi / 2.0, 0.0, -1.0),
            "bottom": (math.pi / 2.0, 0.0, 1.0),
            "left": (math.pi, -1.0, 0.0),
            "right": (0.0, 1.0, 0.0),
        }
        explicit_side = oc.side in side_map

        # Phase 1：精确轴对齐候选方向（-π/2, +π/2, 0, π），保证箭头与节点中心 x/y 严格对齐（|tilt| == 0.000°）
        all_axis_specs: list[tuple[float, float, float]] = [
            (-math.pi / 2.0, 0.0, -1.0),
            (math.pi / 2.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
            (math.pi, -1.0, 0.0),
        ]
        axis_cands: list[tuple[float, float, float]] = [
            spec for spec in all_axis_specs
            if spec[1] * rad_x + spec[2] * rad_y >= -0.05
        ]
        if explicit_side:
            req_spec = side_map[oc.side]
            axis_cands = [req_spec] + [s for s in axis_cands if s[0] != req_spec[0]]
        else:
            def _axis_priority(spec: tuple[float, float, float]) -> tuple[int, int, float]:
                _, ax_x, ax_y = spec
                is_corr = int(forbidden_x_dir != 0.0 and ax_x * forbidden_x_dir > 0.5)
                dot = ax_x * rad_x + ax_y * rad_y
                prefer_vert_ax = int(not (tight_dual and abs(ax_y) > 0.5 and dot >= 0.45))
                return (is_corr, prefer_vert_ax, -dot)
            axis_cands.sort(key=_axis_priority)

        # Phase 2：仅当全部精确轴对齐候选均发生硬物理碰撞时，回退至外半球斜角采样
        outward_offsets_deg = [
            0.0, 15.0, -15.0, 24.0, -24.0, 32.0, -32.0, 40.0, -40.0,
            48.0, -48.0, 56.0, -56.0, 64.0, -64.0, 72.0, -72.0, 80.0, -80.0, 88.0, -88.0,
        ]
        if explicit_side:
            base_ang = side_map[oc.side][0]
            raw_angles = [base_ang + math.radians(deg) for deg in outward_offsets_deg]
            oblique_angles = [
                a for a in raw_angles
                if math.cos(a) * rad_x + math.sin(a) * rad_y >= -0.05
            ]
            if not oblique_angles:
                oblique_angles = [theta_n + math.radians(deg) for deg in outward_offsets_deg]
        else:
            raw_angles = [theta_n + math.radians(deg) for deg in outward_offsets_deg]
            oblique_angles = [
                a for a in raw_angles
                if math.cos(a) * rad_x + math.sin(a) * rad_y >= -0.05
            ]
            if forbidden_x_dir != 0.0:
                def _is_corridor(a: float) -> bool:
                    return (math.cos(a) * forbidden_x_dir > 0.65) and (abs(math.sin(a)) < 0.60)
                safe_angs = [a for a in oblique_angles if not _is_corridor(a)]
                corridor_angs = [a for a in oblique_angles if _is_corridor(a)]
                oblique_angles = safe_angs + corridor_angs
        oblique_cands = [(a, math.cos(a), math.sin(a)) for a in oblique_angles]

        obstacles = (
            list(core_boxes)
            + list(node_outer_rects)
            + list(placed_branch_boxes)
            + list(placed_edge_label_rects)
            + list(off_cycle_boxes)
            + list(off_cycle_reag_boxes)
            + ([center_rect] if center_rect is not None else [])
        )
        other_core_boxes = [cb for idx_cb, cb in enumerate(core_boxes) if idx_cb != ni]

        def _eval_off_cycle_candidates(
            dir_specs: list[tuple[float, float, float]],
            extra_lens: tuple[float, ...],
        ) -> tuple[dict | None, float]:
            local_best: dict | None = None
            local_pen = float("inf")
            for extra_len in extra_lens:
                arrow_len = base_arrow_len + extra_len
                for _, dux, duy in dir_specs:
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
                        found_clean_r = False
                        for t_frac, extra_off in (
                            (0.5, 0.0),
                            (0.75, 0.0),
                            (0.25, 0.0),
                            (0.85, 0.0),
                            (0.15, 0.0),
                            (0.5, 12.0),
                            (0.5, 24.0),
                            (0.5, 38.0),
                            (0.5, 52.0),
                            (0.85, 16.0),
                            (0.15, 16.0),
                        ):
                            ax_f = tx + (hx - tx) * t_frac
                            ay_f = ty + (hy - ty) * t_frac
                            for npx, npy in side_order:
                                r_just = "Left" if npx > 0.35 else ("Right" if npx < -0.35 else "Center")
                                r_off = 12.0 + extra_off + (0.5 * rh if r_just == "Center" else 0.0)
                                rx = ax_f + npx * r_off
                                ry = ay_f + npy * r_off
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
                                    found_clean_r = True
                                    break
                            if found_clean_r:
                                break
                        if chosen_r is not None:
                            reag_pos = (chosen_r[0], chosen_r[1], chosen_r[2], reagent_lines)
                            reag_box = chosen_r[3]
                            reag_hit = chosen_r[4]

                    penalty = 0.0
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

                    if reag_hit:
                        penalty += 500.0
                    if forbidden_x_dir != 0.0 and not explicit_side:
                        inward_cos = dux * forbidden_x_dir
                        if forbidden_bridge_y_signs:
                            toward_corridor = (inward_cos > 0.10) or (
                                (nbox.cx * forbidden_x_dir > 0.25 * radius)
                                and (oc_box.cx * forbidden_x_dir > 0.10 * radius)
                            )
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
                    if penalty < local_pen:
                        local_pen = penalty
                        local_best = cand_data
                    if penalty == 0.0:
                        return local_best, 0.0
            return local_best, local_pen

        # 先在精确轴对齐方向上遍历全部长度与试剂偏移；无硬碰撞即采用正交箭头，否则再回退至斜角搜索
        best_choice, best_penalty = _eval_off_cycle_candidates(
            axis_cands, (0.0, 6.0, 12.0, 20.0, 32.0, 48.0, 72.0, 96.0)
        )
        if best_choice is None or best_penalty >= 50000.0:
            ob_choice, ob_pen = _eval_off_cycle_candidates(
                oblique_cands, (0.0, 6.0, 12.0, 20.0, 32.0, 48.0, 72.0)
            )
            if ob_choice is not None and ob_pen < best_penalty:
                best_choice = ob_choice
                best_penalty = ob_pen

        assert best_choice is not None
        off_cycle_meta.append(best_choice)
        off_cycle_boxes.append(best_choice["oc_box"])
        placed_off_cycle_segs.append([(best_choice["tx"], best_choice["ty"]), (best_choice["hx"], best_choice["hy"])])
        all_rects.append(best_choice["oc_box"])
        all_rects.append(best_choice["arr_box"])
        if len(_visible_units(oc.units)) > 1:
            sp_cy_oc = best_choice["oc_box"].top + 0.5 * best_choice["sp_h"]
            for pr in _units_row_plus_rects(oc.units, best_choice["oc_box"].cx, sp_cy_oc, fs, cfs):
                all_rects.append(pr)
        if best_choice["reag_box"] is not None:
            off_cycle_reag_boxes.append(best_choice["reag_box"])
            all_rects.append(best_choice["reag_box"])
    return off_cycle_meta, off_cycle_boxes, off_cycle_reag_boxes
