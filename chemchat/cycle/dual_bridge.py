"""双循环协同桥接几何规划与防碰撞分离（chemchat.cycle.dual_bridge）。"""
from __future__ import annotations

import math

from ..ir import dedupe_cycle_reagents, normalize_bridge_coupling_mode
from ..model import Rect
from ..prepare import Unit
from .bridge_norm import _SolvedLoop
from .geom_helpers import (
    _bowed_bridge_sample_points,
    _point_to_rect_dist,
    _polylines_clear_each_other,
    _rect_clears_polylines,
    _rects_overlap,
    _seg_sample_points,
    _segment_intersects_rect,
    _units_row_plus_rects,
    _units_row_size,
)
from .model import CycleBridgeSpec, _visible_units
from .richtext_ext import (
    _clean_cycle_meta_label,
    _line_height,
    _multiline_rect,
    _norm_species_key,
    _normalize_cycle_text,
    _wrap_cycle_text,
    text_width,
)


# ------------------------------------------------------------ 双循环桥接规划与发射

def _bridge_effective_spec(
    br: CycleBridgeSpec,
    loop_node_keys: set[str],
) -> tuple[list[Unit], bool, str, str]:
    """解析桥接实际物种、是否渲染中央物种盒、有效标签与耦合模式（去重已在子环节点出现的同名占位物种）。"""
    cmode = normalize_bridge_coupling_mode(br.coupling_mode, raw_kind=br.kind, label=br.label)
    eff_units: list[Unit] = []
    dropped_dup = False
    for u in _visible_units(br.units):
        if u.is_placeholder:
            uk = _norm_species_key(u.name or u.query)
            if uk and uk in loop_node_keys:
                dropped_dup = True
                continue
        eff_units.append(u)

    eff_label = _normalize_cycle_text(br.label)
    has_center_box = bool(eff_units)
    if br.kind == "shared_node" and not eff_units:
        lk = _norm_species_key(eff_label)
        if lk and lk in loop_node_keys:
            dropped_dup = True
            has_center_box = False
            eff_label = "Transmetallation" if cmode == "group_exchange" else ""
        else:
            has_center_box = True

    if dropped_dup and not eff_units:
        lk = _norm_species_key(eff_label)
        if not eff_label or (lk and lk in loop_node_keys):
            eff_label = "Transmetallation" if cmode == "group_exchange" else eff_label
    return eff_units, has_center_box, eff_label, cmode


def _push_past_band_obstacles(
    ax: float,
    ay: float,
    facing_x: float,
    loop: _SolvedLoop,
    ox: float,
    oy: float,
    *,
    cfs: float = 8.5,
    skip_node_idx: int | None = None,
    skip_edge_idx: int | None = None,
    band_y_min: float | None = None,
    band_y_max: float | None = None,
    off_cycle_band_y: tuple[float, float] | None = None,
) -> float:
    """仅当源/目标环内在桥接纵向带内确有阻挡盒时，将锚点推出该阻挡外缘 7~9.5 pt（绝不被无关纵向区域的 local_bounds 推停在半空）。"""
    y_lo = (ay - 5.0) if band_y_min is None else band_y_min
    y_hi = (ay + 5.0) if band_y_max is None else band_y_max
    oc_y_lo, oc_y_hi = off_cycle_band_y if off_cycle_band_y is not None else (y_lo, y_hi)
    obs_rects: list[Rect] = []
    for idx_n, cb in enumerate(loop.core_boxes):
        if idx_n != skip_node_idx:
            obs_rects.append(cb.moved(ox, oy))
    for idx_n, nrs in enumerate(loop.node_outer_by_node):
        if idx_n != skip_node_idx:
            for nr in nrs:
                obs_rects.append(nr.moved(ox, oy))
    for idx_e, meta in enumerate(loop.branch_meta):
        if idx_e == skip_edge_idx:
            continue
        if meta["edge_label_pos"] is not None:
            lx, ly, just, elines = meta["edge_label_pos"]
            obs_rects.append(_multiline_rect(lx + ox, ly + oy, elines, cfs, just))
    for pb in loop.placed_branch_boxes:
        obs_rects.append(pb.moved(ox, oy))
    for rb in loop.off_cycle_reag_boxes:
        obs_rects.append(rb.moved(ox, oy))
    for r in obs_rects:
        if r.bottom >= y_lo and r.top <= y_hi:
            if facing_x > 0 and r.right + 7.5 > ax and r.left > ox - 10.0:
                ax = max(ax, r.right + 7.5)
            elif facing_x < 0 and r.left - 7.5 < ax and r.right < ox + 10.0:
                ax = min(ax, r.left - 7.5)
    for oc in loop.off_cycle_boxes:
        r = oc.moved(ox, oy)
        if r.bottom >= oc_y_lo - 3.0 and r.top <= oc_y_hi + 3.0:
            if facing_x > 0 and r.right + 9.5 > ax and r.left > ox - 10.0:
                ax = max(ax, r.right + 9.5)
            elif facing_x < 0 and r.left - 9.5 < ax and r.right < ox + 10.0:
                ax = min(ax, r.left - 9.5)
    return ax


def _bridge_anchor_point(
    loop: _SolvedLoop,
    ox: float,
    oy: float,
    *,
    facing_x: float,
    node_idx: int | None,
    edge_idx: int | None,
    cfs: float = 8.5,
) -> tuple[float, float, bool]:
    """计算桥接在某子环上的紧贴安全起/止锚点，返回 (ax, ay, is_facing_flank)。"""
    bounds = loop.local_bounds.moved(ox, oy)

    if node_idx is not None and 0 <= node_idx < len(loop.core_boxes):
        clearance = 9.0
        nb = loop.core_boxes[node_idx].moved(ox, oy)
        anchor_box = nb
        for nr in loop.node_outer_by_node[node_idx]:
            snr = nr.moved(ox, oy)
            if (facing_x > 0 and snr.right > nb.right) or (facing_x < 0 and snr.left < nb.left):
                anchor_box = anchor_box.union(snr)
        ax = (anchor_box.right + clearance) if facing_x > 0 else (anchor_box.left - clearance)
        ay = nb.cy
        cos_face = math.cos(loop.angles[node_idx]) * facing_x
        if cos_face < -0.45:
            ax = (bounds.right + 9.0) if facing_x > 0 else (bounds.left - 9.0)
            return ax, ay, False
        if cos_face < 0.25:
            return ax, ay, False
        ax = _push_past_band_obstacles(ax, ay, facing_x, loop, ox, oy, cfs=cfs, skip_node_idx=node_idx)
        return ax, ay, True

    if edge_idx is not None and 0 <= edge_idx < len(loop.arc_spans):
        clearance = 8.0
        a_start, sweep = loop.arc_spans[edge_idx]
        mid_ang = a_start + 0.5 * sweep
        mx = ox + loop.radius * math.cos(mid_ang)
        my = oy + loop.radius * math.sin(mid_ang)
        ax = mx + facing_x * clearance
        cos_face = math.cos(mid_ang) * facing_x
        if cos_face < 0.15:
            ax = (bounds.right + 8.0) if facing_x > 0 else (bounds.left - 8.0)
            return ax, my, False
        edge_meta = loop.branch_meta[edge_idx]
        if edge_meta["edge_label_pos"] is not None:
            lx, ly, just, elines = edge_meta["edge_label_pos"]
            er = _multiline_rect(lx + ox, ly + oy, elines, cfs, just)
            # 若步名在弧段外侧且与中点同高，优先沿弧切线微偏以紧贴弧线，避免被推出太远
            if er.top - 5.0 <= my <= er.bottom + 5.0 and (
                (facing_x > 0 and er.right > mx) or (facing_x < 0 and er.left < mx)
            ):
                shifted_ok = False
                for delta_f in (0.18, -0.18, 0.28, -0.28):
                    cand_ang = a_start + (0.5 + delta_f) * sweep
                    if math.cos(cand_ang) * facing_x < 0.20:
                        continue
                    cmx = ox + loop.radius * math.cos(cand_ang)
                    cmy = oy + loop.radius * math.sin(cand_ang)
                    if not (er.top - 5.0 <= cmy <= er.bottom + 5.0):
                        ax = cmx + facing_x * clearance
                        my = cmy
                        shifted_ok = True
                        break
                if not shifted_ok:
                    ax = max(ax, er.right + 7.0) if facing_x > 0 else min(ax, er.left - 7.0)
        ax = _push_past_band_obstacles(ax, my, facing_x, loop, ox, oy, cfs=cfs, skip_edge_idx=edge_idx)
        return ax, my, True

    # 自动选择最面向桥接通道的边
    best_edge = max(
        range(len(loop.arc_spans)),
        key=lambda idx: math.cos(loop.arc_spans[idx][0] + 0.5 * loop.arc_spans[idx][1]) * facing_x,
    )
    a_start, sweep = loop.arc_spans[best_edge]
    mid_ang = a_start + 0.5 * sweep
    mx = ox + loop.radius * math.cos(mid_ang)
    my = oy + loop.radius * math.sin(mid_ang)
    ax = mx + facing_x * 8.0
    ax = _push_past_band_obstacles(ax, my, facing_x, loop, ox, oy, cfs=cfs, skip_edge_idx=best_edge)
    return ax, my, True


def _plan_dual_bridges(
    bridges: list[CycleBridgeSpec],
    solved_loops: list[_SolvedLoop],
    offsets: list[tuple[float, float]],
    channel_left: float,
    channel_right: float,
    fs: float,
    cfs: float,
    loop_node_keys: set[str] | None = None,
) -> list[dict]:
    """规划双循环间的全部桥接几何：区分电子转移与基团交换耦合、多桥外侧分置 + 精确包围盒/箭杆迭代避碰。"""
    if not bridges:
        return []

    node_keys = loop_node_keys or set()
    channel_cx = 0.5 * (channel_left + channel_right)
    left_arc_r = offsets[0][0] + solved_loops[0].radius
    right_arc_l = offsets[1][0] - solved_loops[1].radius
    arc_corridor_cx = 0.5 * (left_arc_r + right_arc_l)
    loop_obstacles: list[Rect] = []
    loop_core_boxes: list[Rect] = []
    loop_off_cycle_boxes: list[Rect] = []
    loop_main_arcs: list[list[tuple[float, float]]] = []
    for sl, (lox, loy) in zip(solved_loops, offsets):
        for cb in sl.core_boxes:
            mcb = cb.moved(lox, loy)
            loop_obstacles.append(mcb)
            loop_core_boxes.append(mcb)
        for nr in sl.node_outer_rects:
            loop_obstacles.append(nr.moved(lox, loy))
        for pb in sl.placed_branch_boxes:
            loop_obstacles.append(pb.moved(lox, loy))
        for er in sl.placed_edge_label_rects:
            loop_obstacles.append(er.moved(lox, loy))
        for oc in sl.off_cycle_boxes:
            moc = oc.moved(lox, loy)
            loop_obstacles.append(moc)
            loop_off_cycle_boxes.append(moc)
        for rb in sl.off_cycle_reag_boxes:
            loop_obstacles.append(rb.moved(lox, loy))
        if sl.center_rect is not None:
            loop_obstacles.append(sl.center_rect.moved(lox, loy))
        for mpts in sl.main_arc_pts_list:
            loop_main_arcs.append([(px + lox, py + loy) for px, py in mpts])

    def _facing_y_band(
        loop: _SolvedLoop,
        ox: float,
        oy: float,
        facing_x: float,
        node_idx: int | None,
        edge_idx: int | None,
        fallback_y: float,
    ) -> tuple[float, float]:
        if edge_idx is not None and 0 <= edge_idx < len(loop.arc_spans):
            a_st, sw = loop.arc_spans[edge_idx]
            ys = [
                oy + loop.radius * math.sin(a_st + sw * (k / 24.0))
                for k in range(25)
                if math.cos(a_st + sw * (k / 24.0)) * facing_x > 0.15
            ]
            if len(ys) >= 2:
                lo, hi = min(ys), max(ys)
                trim = min(5.0, 0.18 * (hi - lo))
                return lo + trim, hi - trim
        if node_idx is not None and 0 <= node_idx < len(loop.core_boxes):
            nb = loop.core_boxes[node_idx].moved(ox, oy)
            return nb.cy - 10.0, nb.cy + 10.0
        best_e = max(
            range(len(loop.arc_spans)),
            key=lambda idx: math.cos(loop.arc_spans[idx][0] + 0.5 * loop.arc_spans[idx][1]) * facing_x,
        )
        a_st, sw = loop.arc_spans[best_e]
        ys = [
            oy + loop.radius * math.sin(a_st + sw * (k / 24.0))
            for k in range(25)
            if math.cos(a_st + sw * (k / 24.0)) * facing_x > 0.15
        ]
        if len(ys) >= 2:
            lo, hi = min(ys), max(ys)
            trim = min(5.0, 0.18 * (hi - lo))
            return lo + trim, hi - trim
        return fallback_y - 10.0, fallback_y + 10.0

    def _project_loop_x_at_y(
        loop: _SolvedLoop,
        ox: float,
        oy: float,
        facing_x: float,
        yk: float,
        node_idx: int | None,
        edge_idx: int | None,
        flank: bool,
    ) -> float:
        if flank and edge_idx is not None:
            dy_c = yk - oy
            if abs(dy_c) < loop.radius:
                x_arc = ox + facing_x * math.sqrt(max(0.0, loop.radius * loop.radius - dy_c * dy_c))
                ax = x_arc + facing_x * 8.0
            else:
                ax = ox + facing_x * (loop.radius + 8.0)
            return _push_past_band_obstacles(
                ax, yk, facing_x, loop, ox, oy, cfs=cfs, skip_edge_idx=edge_idx,
                band_y_min=yk - 7.5, band_y_max=yk + 7.5,
            )
        if flank and node_idx is not None and 0 <= node_idx < len(loop.core_boxes):
            nb = loop.core_boxes[node_idx].moved(ox, oy)
            if nb.top - 5.0 <= yk <= nb.bottom + 5.0:
                anchor_box = nb
                for nr in loop.node_outer_by_node[node_idx]:
                    snr = nr.moved(ox, oy)
                    if (facing_x > 0 and snr.right > nb.right) or (facing_x < 0 and snr.left < nb.left):
                        anchor_box = anchor_box.union(snr)
                ax = (anchor_box.right + 9.0) if facing_x > 0 else (anchor_box.left - 9.0)
            else:
                dy_c = yk - oy
                if abs(dy_c) < loop.radius:
                    ax = ox + facing_x * (math.sqrt(max(0.0, loop.radius * loop.radius - dy_c * dy_c)) + 8.5)
                else:
                    ax = (nb.right + 9.0) if facing_x > 0 else (nb.left - 9.0)
            return _push_past_band_obstacles(
                ax, yk, facing_x, loop, ox, oy, cfs=cfs, skip_node_idx=node_idx,
                band_y_min=yk - 7.5, band_y_max=yk + 7.5,
            )
        bounds = loop.local_bounds.moved(ox, oy)
        ax = (bounds.right + 3.5) if facing_x > 0 else (bounds.left - 3.5)
        dy_c = yk - oy
        if abs(dy_c) < loop.radius:
            x_arc = ox + facing_x * (math.sqrt(max(0.0, loop.radius * loop.radius - dy_c * dy_c)) + 8.0)
            ax = max(ax, x_arc) if facing_x > 0 else min(ax, x_arc)
        return ax

    def _level_straight_bridge(
        fc: int,
        tc: int,
        br: CycleBridgeSpec,
        sx0: float,
        sy0: float,
        ex0: float,
        ey0: float,
        s_flank: bool,
        e_flank: bool,
        has_center_box: bool,
    ) -> tuple[float, float, float, float]:
        """将跨环直桥接箭头严格水平拉平（sy == ey == level_y，|tilt| == 0.000°），并保持与面对面节点盒 >= 10 pt 垂直净空。"""
        s_lo, s_hi = _facing_y_band(solved_loops[fc], offsets[fc][0], offsets[fc][1], (1.0 if fc == 0 else -1.0), br.from_node, br.from_edge, sy0)
        e_lo, e_hi = _facing_y_band(solved_loops[tc], offsets[tc][0], offsets[tc][1], (1.0 if tc == 0 else -1.0), br.to_node, br.to_edge, ey0)
        y_mid = 0.5 * (sy0 + ey0)
        ov_lo, ov_hi = max(s_lo, e_lo), min(s_hi, e_hi)

        # 收集被边锚定桥接两端的面对面与上下近通道节点盒（如 Ir(II)/Ir(III)/Ni(I)/Ni(0)），确保水平桥箭与节点垂直净空 >= 14.0 pt
        facing_node_boxes: list[Rect] = []
        for c_idx, e_idx in ((fc, br.from_edge), (tc, br.to_edge)):
            if e_idx is None:
                continue
            sl_c = solved_loops[c_idx]
            ox_c, oy_c = offsets[c_idx]
            facing_c = 1.0 if c_idx == 0 else -1.0
            n_c = len(sl_c.core_boxes)
            end_nodes = {e_idx % n_c, (e_idx + 1) % n_c} if n_c > 0 else set()
            for ni_c in range(n_c):
                if ni_c in end_nodes or (math.cos(sl_c.angles[ni_c]) * facing_c > -0.15):
                    nb_s = sl_c.core_boxes[ni_c].moved(ox_c, oy_c)
                    for nr_s in sl_c.node_outer_by_node[ni_c]:
                        nb_s = nb_s.union(nr_s.moved(ox_c, oy_c))
                    facing_node_boxes.append(nb_s)

        if ov_lo <= ov_hi:
            y_pref = 0.5 * (ov_lo + ov_hi)
            y_cands = [y_pref] + [ov_lo + (ov_hi - ov_lo) * (k / 32.0) for k in range(33)]
            u_lo, u_hi = min(s_lo, e_lo), max(s_hi, e_hi)
            if u_hi - u_lo > (ov_hi - ov_lo) + 2.0:
                y_cands.extend(u_lo + (u_hi - u_lo) * (k / 16.0) for k in range(17))
        else:
            y_min_c = max(offsets[0][1] - 0.88 * solved_loops[0].radius, offsets[1][1] - 0.88 * solved_loops[1].radius)
            y_max_c = min(offsets[0][1] + 0.88 * solved_loops[0].radius, offsets[1][1] + 0.88 * solved_loops[1].radius)
            y_lo = max(y_min_c, min(sy0, ey0))
            y_hi = min(y_max_c, max(sy0, ey0))
            y_pref = max(y_min_c, min(y_max_c, y_mid))
            y_cands = [y_pref] + [y_lo + (y_hi - y_lo) * (k / 20.0) for k in range(21)]

        best_quad: tuple[float, float, float, float] | None = None
        best_cost = float("inf")
        for yk in y_cands:
            sx_k = _project_loop_x_at_y(
                solved_loops[fc], offsets[fc][0], offsets[fc][1], (1.0 if fc == 0 else -1.0), yk, br.from_node, br.from_edge, s_flank
            )
            ex_k = _project_loop_x_at_y(
                solved_loops[tc], offsets[tc][0], offsets[tc][1], (1.0 if tc == 0 else -1.0), yk, br.to_node, br.to_edge, e_flank
            )
            if fc == 0 and tc == 1:
                if not s_flank or has_center_box:
                    sx_k = max(sx_k, channel_left - 4.0) if s_flank else max(sx_k, channel_left + 3.5)
                if not e_flank or has_center_box:
                    ex_k = min(ex_k, channel_right + 4.0) if e_flank else min(ex_k, channel_right - 3.5)
                if ex_k - sx_k < 24.0:
                    mx_c = 0.5 * (sx_k + ex_k)
                    sx_k, ex_k = max(channel_left - 4.0, mx_c - 14.0), min(channel_right + 4.0, mx_c + 14.0)
            elif fc == 1 and tc == 0:
                if not s_flank or has_center_box:
                    sx_k = min(sx_k, channel_right + 4.0) if s_flank else min(sx_k, channel_right - 3.5)
                if not e_flank or has_center_box:
                    ex_k = max(ex_k, channel_left - 4.0) if e_flank else max(ex_k, channel_left + 3.5)
                if sx_k - ex_k < 24.0:
                    mx_c = 0.5 * (sx_k + ex_k)
                    sx_k, ex_k = min(channel_right + 4.0, mx_c + 14.0), max(channel_left - 4.0, mx_c - 14.0)

            cost = abs(yk - y_pref)
            if ov_lo <= ov_hi and not (ov_lo <= yk <= ov_hi):
                cost += 2.5 * min(abs(yk - ov_lo), abs(yk - ov_hi))
            p_s = (sx_k, yk)
            p_e = (ex_k, yk)
            # 边锚定桥接：严格保持与面对面节点盒的垂直净空 >= 14.0 pt，杜绝水平箭指向 Ni(I)/Ni(0)/Ir(II)/Ir(III) 节点盒
            for fnb in facing_node_boxes:
                v_clear = max(fnb.top - yk, yk - fnb.bottom, 0.0)
                if v_clear < 14.0:
                    cost += 20000.0 + 500.0 * (14.0 - v_clear)
            # 端点与两环核心节点盒保持 >= 7.5 pt 净空
            for cb in loop_core_boxes:
                if _point_to_rect_dist(sx_k, yk, cb) < 7.5 or _point_to_rect_dist(ex_k, yk, cb) < 7.5:
                    cost += 50000.0
                if _segment_intersects_rect(p_s, p_e, cb, pad=5.5):
                    cost += 50000.0
            for ob in loop_obstacles:
                if _segment_intersects_rect(p_s, p_e, ob, pad=4.0):
                    cost += 8000.0
            for sl_c, (ox_c, oy_c) in zip(solved_loops, offsets):
                ds = math.hypot(sx_k - ox_c, yk - oy_c) - sl_c.radius
                de = math.hypot(ex_k - ox_c, yk - oy_c) - sl_c.radius
                if ds < 5.0 or de < 5.0:
                    cost += 50000.0
            # 边锚定桥接：偏好箭尾/箭尖紧贴源/目标圆弧外缘（[6, 20] pt）
            if br.from_edge is not None:
                gap_s = math.hypot(sx_k - offsets[fc][0], yk - offsets[fc][1]) - solved_loops[fc].radius
                if gap_s > 20.0:
                    cost += 40.0 * (gap_s - 20.0)
                cost += 0.35 * max(0.0, gap_s - 8.0)
            if br.to_edge is not None:
                gap_e = math.hypot(ex_k - offsets[tc][0], yk - offsets[tc][1]) - solved_loops[tc].radius
                if gap_e > 20.0:
                    cost += 40.0 * (gap_e - 20.0)
                cost += 0.35 * max(0.0, gap_e - 8.0)

            if cost < best_cost:
                best_cost = cost
                best_quad = (sx_k, yk, ex_k, yk)

        if best_quad is not None:
            return best_quad
        return sx0, y_mid, ex0, y_mid

    plans: list[dict] = []

    for br in bridges:
        fc = br.from_cycle
        tc = br.to_cycle
        eff_units, has_center_box, eff_label, cmode = _bridge_effective_spec(br, node_keys)
        sx, sy, s_flank = _bridge_anchor_point(
            solved_loops[fc],
            offsets[fc][0],
            offsets[fc][1],
            facing_x=(1.0 if fc == 0 else -1.0),
            node_idx=br.from_node,
            edge_idx=br.from_edge,
            cfs=cfs,
        )
        ex, ey, e_flank = _bridge_anchor_point(
            solved_loops[tc],
            offsets[tc][0],
            offsets[tc][1],
            facing_x=(1.0 if tc == 0 else -1.0),
            node_idx=br.to_node,
            edge_idx=br.to_edge,
            cfs=cfs,
        )
        # 严格水平拉平所有跨环直桥接箭头（sy == ey == level_y，彻底消除 GF-07 的斜箭倾斜）
        sx, sy, ex, ey = _level_straight_bridge(fc, tc, br, sx, sy, ex, ey, s_flank, e_flank, has_center_box)

        bridge_wrap_max = (
            max(48.0, min(72.0, (right_arc_l - left_arc_r) - 18.0))
            if cmode == "group_exchange"
            else max(78.0, channel_right - channel_left - 8.0)
        )
        lbl_lines = _wrap_cycle_text(_clean_cycle_meta_label(eff_label), cfs, bridge_wrap_max) if eff_label else []
        reag_lines = [_normalize_cycle_text(r) for r in dedupe_cycle_reagents(eff_label, br.reagents) if r]
        is_antiparallel = (not has_center_box) and (cmode == "group_exchange") and bool(reag_lines)
        sp_w = sp_h = 0.0
        if eff_units:
            sp_w, sp_h, _ = _units_row_size(eff_units, fs, cfs)
        elif has_center_box and eff_label:
            sp_w = max(40.0, max((text_width(ln, fs) for ln in lbl_lines), default=36.0) + 12.0)
            sp_h = max(fs + 10.0, len(lbl_lines) * _line_height(fs) + 6.0)

        plans.append(
            {
                "spec": br,
                "eff_units": eff_units,
                "has_center_box": has_center_box,
                "is_antiparallel": is_antiparallel,
                "coupling_mode": cmode,
                "sx": sx,
                "sy": sy,
                "ex": ex,
                "ey": ey,
                "mid_y": 0.5 * (sy + ey),
                "channel_cx": channel_cx,
                "bow": 0.0,
                "lbl_lines": lbl_lines,
                "reag_lines": reag_lines,
                "sp_w": sp_w,
                "sp_h": sp_h,
                "text_side": "split",
            }
        )

    order = sorted(range(len(plans)), key=lambda i: (plans[i]["mid_y"], plans[i]["spec"].from_cycle))

    # 1. 多桥初始分离（按中点 y 从上到下排序；同高纯箭头双桥上下分弯）
    if len(plans) >= 2:
        min_sep = 34.0
        for pi in order:
            if plans[pi]["sp_h"] > 0:
                min_sep = max(min_sep, plans[pi]["sp_h"] + 26.0)
        has_conflict = any(
            abs(plans[order[k + 1]]["mid_y"] - plans[order[k]]["mid_y"]) < min_sep
            for k in range(len(order) - 1)
        )
        if has_conflict:
            avg_y = sum(plans[i]["mid_y"] for i in order) / len(order)
            m = len(order)
            for rank, pi in enumerate(order):
                p = plans[pi]
                offset_y = (rank - 0.5 * (m - 1)) * min_sep
                target_y = avg_y + offset_y
                dy_shift = target_y - p["mid_y"]
                if abs(p["sy"] - p["ey"]) < 8.0 and not p["has_center_box"]:
                    p["sy"] += 0.35 * dy_shift
                    p["ey"] += 0.35 * dy_shift
                    p["bow"] = -14.0 if offset_y < 0 else 14.0
                    p["mid_y"] = 0.5 * (p["sy"] + p["ey"]) + p["bow"]
                else:
                    p["sy"] += dy_shift
                    p["ey"] += dy_shift
                    p["mid_y"] = target_y

        # 出版级外侧分置策略：最上方纯文本桥将 label+reagents 全放上方外侧，最下方纯文本桥全放下方外侧
        for rank, pi in enumerate(order):
            if plans[pi]["has_center_box"]:
                plans[pi]["text_side"] = "split"
            elif rank == 0:
                plans[pi]["text_side"] = "above"
            elif rank == len(order) - 1:
                plans[pi]["text_side"] = "below"
            else:
                plans[pi]["text_side"] = "split"

    def _compute_plan_geometry(p: dict) -> None:
        br: CycleBridgeSpec = p["spec"]
        boxes: list[Rect] = []
        sx, sy, ex, ey = p["sx"], p["sy"], p["ex"], p["ey"]
        cx = p["channel_cx"]
        sp_w, sp_h = p["sp_w"], p["sp_h"]
        lbl_lines = p["lbl_lines"]
        reag_lines = p["reag_lines"]
        line_h = _line_height(cfs)

        p["above_pos"] = None
        p["below_pos"] = None
        p["above_rect"] = None
        p["below_rect"] = None
        p["species_box"] = None
        arrow_polylines: list[list[tuple[float, float]]] = []

        if p["has_center_box"]:
            my = 0.5 * (sy + ey)
            p["mid_y"] = my
            sp_box = Rect(cx - sp_w / 2.0, my - sp_h / 2.0, cx + sp_w / 2.0, my + sp_h / 2.0)
            p["species_box"] = sp_box
            boxes.append(sp_box)
            if len(_visible_units(p["eff_units"])) > 1:
                boxes.extend(_units_row_plus_rects(p["eff_units"], cx, my, fs, cfs))
            left_x = min(sx, ex)
            right_x = max(sx, ex)
            left_y = sy if sx <= ex else ey
            right_y = ey if sx <= ex else sy
            seg1_end_x = max(left_x + 10.0, sp_box.left - 7.5)
            seg2_start_x = min(right_x - 10.0, sp_box.right + 7.5)
            if br.from_cycle == 0:
                p["segments"] = [
                    (left_x, left_y, seg1_end_x, my),
                    (seg2_start_x, my, right_x, right_y),
                ]
            else:
                p["segments"] = [
                    (right_x, right_y, seg2_start_x, my),
                    (seg1_end_x, my, left_x, left_y),
                ]
            for x0, y0, x1, y1 in p["segments"]:
                boxes.append(Rect(min(x0, x1) - 4.0, min(y0, y1) - 4.0, max(x0, x1) + 4.0, max(y0, y1) + 4.0))
                arrow_polylines.append(_seg_sample_points(x0, y0, x1, y1, steps=24))

            above_lines = lbl_lines if (p["eff_units"] or br.kind != "shared_node") else []
            below_lines = reag_lines
            if above_lines:
                ah = len(above_lines) * line_h
                ay = sp_box.top - 8.5 - 0.5 * ah
                arect = _multiline_rect(cx, ay, above_lines, cfs, "Center")
                for _ in range(8):
                    if _rect_clears_polylines(arect, arrow_polylines, pad=6.0) and not any(
                        _rects_overlap(arect, ob, pad=4.0) for ob in loop_obstacles
                    ):
                        break
                    ay -= 5.0
                    arect = _multiline_rect(cx, ay, above_lines, cfs, "Center")
                p["above_pos"] = (cx, ay, above_lines)
                p["above_rect"] = arect
                boxes.append(arect)
            if below_lines:
                bh = len(below_lines) * line_h
                by = sp_box.bottom + 8.5 + 0.5 * bh
                brect = _multiline_rect(cx, by, below_lines, cfs, "Center")
                for _ in range(8):
                    if _rect_clears_polylines(brect, arrow_polylines, pad=6.0) and not any(
                        _rects_overlap(brect, ob, pad=4.0) for ob in loop_obstacles
                    ):
                        break
                    by += 5.0
                    brect = _multiline_rect(cx, by, below_lines, cfs, "Center")
                p["below_pos"] = (cx, by, below_lines)
                p["below_rect"] = brect
                boxes.append(brect)
        elif p.get("is_antiparallel"):
            # 双电子基团交换/金属转移双向返回物种：生成上下反向平行箭头（上箭 from_cycle -> to_cycle，下箭 to_cycle -> from_cycle）
            oy0 = offsets[0][1]
            oy1 = offsets[1][1]
            r0 = solved_loops[0].radius
            r1 = solved_loops[1].radius
            ox0 = offsets[0][0]
            ox1 = offsets[1][0]
            y_lim = 0.55 * min(r0, r1)
            mid_y = max(oy0 - y_lim, min(oy0 + y_lim, 0.5 * (sy + ey)))
            y_top = mid_y - 7.0
            y_bot = mid_y + 7.0
            p["mid_y"] = mid_y

            def _flank_x_pair(yk: float) -> tuple[float, float]:
                l_arc = ox0 + math.sqrt(max(0.0, r0 * r0 - (yk - oy0) ** 2))
                r_arc = ox1 - math.sqrt(max(0.0, r1 * r1 - (yk - oy1) ** 2))
                lx_k = _push_past_band_obstacles(
                    l_arc + 9.0,
                    yk,
                    1.0,
                    solved_loops[0],
                    ox0,
                    oy0,
                    cfs=cfs,
                    skip_edge_idx=(br.from_edge if br.from_cycle == 0 else br.to_edge),
                    band_y_min=yk - 5.0,
                    band_y_max=yk + 5.0,
                )
                rx_k = _push_past_band_obstacles(
                    r_arc - 9.0,
                    yk,
                    -1.0,
                    solved_loops[1],
                    ox1,
                    oy1,
                    cfs=cfs,
                    skip_edge_idx=(br.from_edge if br.from_cycle == 1 else br.to_edge),
                    band_y_min=yk - 5.0,
                    band_y_max=yk + 5.0,
                )
                return lx_k, rx_k

            lx_top, rx_top = _flank_x_pair(y_top)
            lx_bot, rx_bot = _flank_x_pair(y_bot)
            lx = max(lx_top, lx_bot)
            rx = min(rx_top, rx_bot)
            if rx - lx < 28.0:
                mid_x = arc_corridor_cx
                half_s = max(14.0, 0.5 * (right_arc_l - left_arc_r) - 9.0)
                lx = mid_x - half_s
                rx = mid_x + half_s

            if br.from_cycle == 1:
                # Cu(右) -> Pd(左) 在上（←）；Pd(左) -> Cu(右) 在下（→）
                p["segments"] = [
                    (rx, y_top, lx, y_top),
                    (lx, y_bot, rx, y_bot),
                ]
            else:
                # 左 -> 右 在上（→）；右 -> 左 在下（←）
                p["segments"] = [
                    (lx, y_top, rx, y_top),
                    (rx, y_bot, lx, y_bot),
                ]

            for x0, y0, x1, y1 in p["segments"]:
                boxes.append(Rect(min(x0, x1) - 4.0, min(y0, y1) - 4.0, max(x0, x1) + 4.0, max(y0, y1) + 4.0))
                arrow_polylines.append(_seg_sample_points(x0, y0, x1, y1, steps=24))

            max_tw = max((text_width(ln, cfs) for ln in lbl_lines + reag_lines), default=0.0)
            tx_cx = 0.5 * (lx + rx)
            if right_arc_l - left_arc_r >= max_tw + 16.0:
                tx_cx = max(left_arc_r + 0.5 * max_tw + 8.0, min(right_arc_l - 0.5 * max_tw - 8.0, tx_cx))
            else:
                tx_cx = arc_corridor_cx

            lh = len(lbl_lines) * line_h
            rh = len(reag_lines) * line_h
            if lbl_lines:
                ly = y_top - 8.5 - 0.5 * lh
                lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                for _ in range(10):
                    if (
                        _rect_clears_polylines(lrect, arrow_polylines, pad=6.0)
                        and _rect_clears_polylines(lrect, loop_main_arcs, pad=8.0)
                        and not any(_rects_overlap(lrect, ob, pad=4.0) for ob in loop_obstacles)
                    ):
                        break
                    ly -= 4.0
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                p["above_pos"] = (tx_cx, ly, lbl_lines)
                p["above_rect"] = lrect
                boxes.append(lrect)
            if reag_lines:
                ry = y_bot + 8.5 + 0.5 * rh
                rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                for _ in range(10):
                    if (
                        _rect_clears_polylines(rrect, arrow_polylines, pad=6.0)
                        and _rect_clears_polylines(rrect, loop_main_arcs, pad=8.0)
                        and not any(_rects_overlap(rrect, ob, pad=4.0) for ob in loop_obstacles)
                    ):
                        break
                    ry += 4.0
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                p["below_pos"] = (tx_cx, ry, reag_lines)
                p["below_rect"] = rrect
                boxes.append(rrect)
        else:
            p["segments"] = [(sx, sy, ex, ey)]
            bow = p["bow"]
            arc_pts = _bowed_bridge_sample_points(sx, sy, ex, ey, bow, steps=24)
            arrow_polylines.append(arc_pts)
            xs_a = [pt[0] for pt in arc_pts]
            ys_a = [pt[1] for pt in arc_pts]
            boxes.append(Rect(min(xs_a) - 4.0, min(ys_a) - 4.5, max(xs_a) + 4.0, max(ys_a) + 4.5))

            mx = 0.5 * (sx + ex)
            arc_my = 0.5 * (sy + ey) + bow
            p["mid_y"] = arc_my

            max_tw = max((text_width(ln, cfs) for ln in lbl_lines + reag_lines), default=0.0)
            # 优先将纯箭头桥接文本居中于真实箭杆中点 mx，同时保证距左右两环主弧留出清晰净空
            span_l = min(sx, ex)
            span_r = max(sx, ex)
            if span_r - span_l > max_tw + 14.0:
                tx_cx = max(span_l + 0.5 * max_tw + 7.0, min(span_r - 0.5 * max_tw - 7.0, mx))
            elif channel_right - channel_left > max_tw + 12.0:
                tx_cx = max(channel_left + 0.5 * max_tw + 6.0, min(channel_right - 0.5 * max_tw - 6.0, mx))
            else:
                tx_cx = arc_corridor_cx
            if right_arc_l - left_arc_r >= max_tw + 16.0:
                tx_cx = max(left_arc_r + 0.5 * max_tw + 8.0, min(right_arc_l - 0.5 * max_tw - 8.0, tx_cx))

            band_ys = [pt[1] for pt in arc_pts if abs(pt[0] - tx_cx) <= 0.5 * max_tw + 8.0]
            base_top = min(band_ys) if band_ys else arc_my
            base_bot = max(band_ys) if band_ys else arc_my

            lh = len(lbl_lines) * line_h
            rh = len(reag_lines) * line_h
            text_side = p["text_side"]
            stack_gap = 3.0
            arc_clear_pad = 8.0 if p["coupling_mode"] == "group_exchange" else 6.0

            if text_side == "above":
                ly = ry = 0.0
                if lbl_lines and reag_lines:
                    ry = base_top - 8.5 - 0.5 * rh
                    ly = ry - 0.5 * rh - stack_gap - 0.5 * lh
                elif lbl_lines:
                    ly = base_top - 8.5 - 0.5 * lh
                elif reag_lines:
                    ry = base_top - 8.5 - 0.5 * rh

                for _ in range(10):
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center") if lbl_lines else None
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center") if reag_lines else None
                    bad = False
                    for tr in (lrect, rrect):
                        if tr is not None and (
                            not _rect_clears_polylines(tr, arrow_polylines, pad=6.5)
                            or not _rect_clears_polylines(tr, loop_main_arcs, pad=arc_clear_pad)
                            or any(_rects_overlap(tr, ob, pad=4.0) for ob in loop_obstacles)
                        ):
                            bad = True
                            break
                    if not bad:
                        break
                    ly -= 4.5
                    ry -= 4.5

                if lbl_lines:
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                    p["above_pos"] = (tx_cx, ly, lbl_lines)
                    p["above_rect"] = lrect
                    boxes.append(lrect)
                if reag_lines:
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                    p["below_pos"] = (tx_cx, ry, reag_lines)
                    p["below_rect"] = rrect
                    boxes.append(rrect)

            elif text_side == "below":
                ly = ry = 0.0
                if lbl_lines and reag_lines:
                    ly = base_bot + 8.5 + 0.5 * lh
                    ry = ly + 0.5 * lh + stack_gap + 0.5 * rh
                elif lbl_lines:
                    ly = base_bot + 8.5 + 0.5 * lh
                elif reag_lines:
                    ry = base_bot + 8.5 + 0.5 * rh

                for _ in range(10):
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center") if lbl_lines else None
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center") if reag_lines else None
                    bad = False
                    for tr in (lrect, rrect):
                        if tr is not None and (
                            not _rect_clears_polylines(tr, arrow_polylines, pad=6.5)
                            or not _rect_clears_polylines(tr, loop_main_arcs, pad=arc_clear_pad)
                            or any(_rects_overlap(tr, ob, pad=4.0) for ob in loop_obstacles)
                        ):
                            bad = True
                            break
                    if not bad:
                        break
                    ly += 4.5
                    ry += 4.5

                if lbl_lines:
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                    p["above_pos"] = (tx_cx, ly, lbl_lines)
                    p["above_rect"] = lrect
                    boxes.append(lrect)
                if reag_lines:
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                    p["below_pos"] = (tx_cx, ry, reag_lines)
                    p["below_rect"] = rrect
                    boxes.append(rrect)

            else:
                if lbl_lines:
                    ly = base_top - 8.5 - 0.5 * lh
                    lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                    for _ in range(8):
                        if (
                            _rect_clears_polylines(lrect, arrow_polylines, pad=6.5)
                            and _rect_clears_polylines(lrect, loop_main_arcs, pad=arc_clear_pad)
                            and not any(_rects_overlap(lrect, ob, pad=4.0) for ob in loop_obstacles)
                        ):
                            break
                        ly -= 4.5
                        lrect = _multiline_rect(tx_cx, ly, lbl_lines, cfs, "Center")
                    p["above_pos"] = (tx_cx, ly, lbl_lines)
                    p["above_rect"] = lrect
                    boxes.append(lrect)
                if reag_lines:
                    ry = base_bot + 8.5 + 0.5 * rh
                    rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                    for _ in range(8):
                        if (
                            _rect_clears_polylines(rrect, arrow_polylines, pad=6.5)
                            and _rect_clears_polylines(rrect, loop_main_arcs, pad=arc_clear_pad)
                            and not any(_rects_overlap(rrect, ob, pad=4.0) for ob in loop_obstacles)
                        ):
                            break
                        ry += 4.5
                        rrect = _multiline_rect(tx_cx, ry, reag_lines, cfs, "Center")
                    p["below_pos"] = (tx_cx, ry, reag_lines)
                    p["below_rect"] = rrect
                    boxes.append(rrect)

        p["arrow_polylines"] = arrow_polylines
        p["item_rects"] = [r for r in (p["above_rect"], p["below_rect"], p["species_box"]) if r is not None]
        union_box = boxes[0]
        for b in boxes[1:]:
            union_box = union_box.union(b)
        p["boxes"] = boxes
        p["union_box"] = union_box

    for p in plans:
        _compute_plan_geometry(p)

    # 2. 精确包围盒与箭杆采样点迭代防碰撞（文本/物种/箭杆两两间距 >= 8.0 pt，union_box 零重叠）
    if len(plans) >= 2:
        for _ in range(28):
            pushed = False
            for r_a in range(len(order)):
                for r_b in range(r_a + 1, len(order)):
                    pa = plans[order[r_a]]
                    pb = plans[order[r_b]]
                    conflict = False
                    if _rects_overlap(pa["union_box"], pb["union_box"], pad=2.0):
                        conflict = True
                    if not conflict:
                        for ra in pa["item_rects"]:
                            if any(_rects_overlap(ra, rb, pad=8.0) for rb in pb["item_rects"]):
                                conflict = True
                                break
                            if not _rect_clears_polylines(ra, pb["arrow_polylines"], pad=8.0):
                                conflict = True
                                break
                    if not conflict:
                        for rb in pb["item_rects"]:
                            if not _rect_clears_polylines(rb, pa["arrow_polylines"], pad=8.0):
                                conflict = True
                                break
                    if not conflict and not _polylines_clear_each_other(
                        pa["arrow_polylines"], pb["arrow_polylines"], min_dist=10.0
                    ):
                        conflict = True

                    if conflict:
                        if abs(pa["bow"]) >= 2.0 and abs(pb["bow"]) >= 2.0 and abs(pa["bow"]) < 24.0:
                            pa["bow"] -= 2.5
                            pb["bow"] += 2.5
                            pa["sy"] -= 3.5
                            pa["ey"] -= 3.5
                            pb["sy"] += 3.5
                            pb["ey"] += 3.5
                        else:
                            pa["sy"] -= 6.0
                            pa["ey"] -= 6.0
                            pb["sy"] += 6.0
                            pb["ey"] += 6.0
                        _compute_plan_geometry(pa)
                        _compute_plan_geometry(pb)
                        pushed = True
            if not pushed:
                break

    # 3. 保护桥接整体包围盒 union_box 不与任意子环 off_cycle_boxes 擦碰（平移保持 sy == ey 零倾斜）
    if loop_off_cycle_boxes:
        for pi in order:
            p = plans[pi]
            for _ in range(10):
                hit_oc = next(
                    (oc for oc in loop_off_cycle_boxes if _rects_overlap(p["union_box"], oc, pad=3.5)),
                    None,
                )
                if hit_oc is None:
                    break
                step_y = -6.0 if p["union_box"].cy <= hit_oc.cy else 6.0
                old_sy, old_ey = p["sy"], p["ey"]
                p["sy"] += step_y
                p["ey"] += step_y
                _compute_plan_geometry(p)
                if any(
                    oi != pi and _rects_overlap(p["union_box"], plans[oi]["union_box"], pad=2.0)
                    for oi in order
                ):
                    p["sy"], p["ey"] = old_sy, old_ey
                    _compute_plan_geometry(p)
                    break

    return plans
