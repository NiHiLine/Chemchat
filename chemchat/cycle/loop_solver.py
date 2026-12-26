"""单催化循环几何求解主干（chemchat.cycle.loop_solver）。"""
from __future__ import annotations

import math

from ..ir import dedupe_cycle_reagents, normalize_cycle_direction
from ..model import Rect
from .bridge_norm import _SolvedLoop
from .geom_helpers import (
    _arc_bbox,
    _arc_sample_points,
    _branch_species_size,
    _compute_edge_label_layout,
    _compute_trim_angle,
    _node_outer_label_layout,
    _rect_clears_polylines,
    _rects_overlap,
)
from .loop_branches import (
    _LoopBranchCtx,
    _place_branch_species,
    _place_edge_label_exterior_first,
    _try_leaving_2d_forward,
)
from .model import (
    CycleBranchSpec,
    CycleEdgeSpec,
    CycleSubLoopSpec,
    _visible_units,
)
from .off_cycle import (
    _compute_off_cycle_axis_zones,
    _place_off_cycle_branches,
)
from .richtext_ext import (
    _canonical_coupling_label,
    _clean_cycle_meta_label,
    _is_oxidation_slash_chain,
    _line_height,
    _node_core_size,
    _node_display_and_outer,
    _norm_species_key,
    _normalize_cycle_text,
    _wrap_complex_node_text,
    _wrap_cycle_text,
    text_width,
)


def _solve_single_loop(
    loop: CycleSubLoopSpec,
    *,
    min_nodes: int,
    fs: float,
    cfs: float,
    bond_length: float = 14.4,
    forbidden_x_dir: float = 0.0,
    forbidden_bridge_y_signs: set[int] | None = None,
    compact_dual: bool = False,
    tight_dual: bool = False,
    compact_single: bool = False,
    squeeze_branches: bool = False,
    start_angle_rad: float | None = None,
    r_floor_override: float | None = None,
    coupled_edges: set[int] | None = None,
    redundant_edge_labels: dict[int, set[str]] | None = None,
) -> _SolvedLoop:
    """在局部原点 (0, 0) 求解单个催化循环的全部几何（主环、中心双层标、沿弧步名、外切支路、环外失活/静息态）。"""
    n = len(loop.nodes)
    if n < min_nodes:
        raise ValueError(f"催化循环至少需要 {min_nodes} 个节点，当前仅 {n} 个")

    direction = normalize_cycle_direction(loop.direction)
    edges = list(loop.edges) if loop.edges else [CycleEdgeSpec() for _ in range(n)]
    if len(edges) != n:
        raise ValueError(f"催化循环边数 ({len(edges)}) 必须与节点数 ({n}) 一致")

    warnings: list[str] = []
    s_dir = 1.0 if direction == "cw" else -1.0
    if start_angle_rad is not None:
        theta_0 = start_angle_rad
    elif loop.start_angle_deg is not None:
        theta_0 = math.radians(loop.start_angle_deg)
    else:
        theta_0 = -math.pi / 2.0
    step_angle = 2.0 * math.pi / n
    angles = [theta_0 + s_dir * step_angle * i for i in range(n)]

    node_displays = [_node_display_and_outer(nd) for nd in loop.nodes]
    node_main_lines: list[list[str]] = []
    node_wrap_w = 70.0 if tight_dual else (84.0 if compact_dual else (92.0 if compact_single else 110.0))
    for nd, (main_disp, _, _) in zip(loop.nodes, node_displays):
        if nd.unit.is_placeholder and main_disp:
            node_main_lines.append(_wrap_complex_node_text(main_disp, fs, node_wrap_w))
        else:
            node_main_lines.append([main_disp] if main_disp else [])
    core_sizes = [
        _node_core_size(nd, fs, compact=(compact_dual or compact_single), main_lines=mlines)
        for nd, mlines in zip(loop.nodes, node_main_lines)
    ]
    half_diags = [0.5 * math.hypot(w, h) for w, h in core_sizes]

    center_wrap_w = (68.0 if tight_dual else 84.0) if compact_dual else (88.0 if compact_single else 118.0)
    edge_wrap_w = (58.0 if tight_dual else 72.0) if compact_dual else (76.0 if compact_single else 96.0)
    clean_center_lbl = _clean_cycle_meta_label(loop.center_label)
    clean_center_sub = _clean_cycle_meta_label(loop.center_sublabel)
    norm_center_sub = _normalize_cycle_text(clean_center_sub) if clean_center_sub else ""
    center_sub_wrap_w = (
        max(center_wrap_w, 84.0)
        if (compact_dual and not squeeze_branches and _is_oxidation_slash_chain(norm_center_sub))
        else center_wrap_w
    )
    center_lines = _wrap_cycle_text(_normalize_cycle_text(clean_center_lbl), fs, center_wrap_w) if clean_center_lbl else []
    center_sub_lines = _wrap_cycle_text(norm_center_sub, cfs, center_sub_wrap_w) if norm_center_sub else []
    center_rect: Rect | None = None
    if center_lines or center_sub_lines:
        cw = max(
            [text_width(ln, fs) for ln in center_lines] + [text_width(ln, cfs) for ln in center_sub_lines],
            default=12.0,
        )
        ch = (
            len(center_lines) * _line_height(fs)
            + len(center_sub_lines) * _line_height(cfs)
            + (3.0 if (center_lines and center_sub_lines) else 0.0)
        )
        center_rect = Rect(-cw / 2.0, -ch / 2.0, cw / 2.0, ch / 2.0)

    edge_lines_list: list[list[str]] = []
    for e_idx, edge in enumerate(edges):
        elines: list[str] = []
        skip_lbls = (redundant_edge_labels or {}).get(e_idx, set())
        if edge.label:
            norm_elbl = _normalize_cycle_text(edge.label)
            if not (
                skip_lbls
                and (
                    _norm_species_key(norm_elbl) in skip_lbls
                    or _canonical_coupling_label(norm_elbl) in skip_lbls
                )
            ):
                elines.extend(_wrap_cycle_text(norm_elbl, cfs, edge_wrap_w))
        for r in dedupe_cycle_reagents(edge.label, edge.reagents):
            if r:
                norm_r = _normalize_cycle_text(r)
                if skip_lbls and (
                    _norm_species_key(norm_r) in skip_lbls
                    or _canonical_coupling_label(norm_r) in skip_lbls
                ):
                    continue
                elines.extend(_wrap_cycle_text(norm_r, cfs, edge_wrap_w))
        edge_lines_list.append(elines)

    has_edge_extras = any(e.label or e.reagents or e.entering or e.leaving for e in edges)
    if compact_dual:
        if tight_dual:
            g_arc = 14.0
            r_floor = 44.0 if n == 2 else (48.0 if n == 3 else (54.0 if n == 4 else 62.0))
            if center_rect is not None:
                r_floor = max(
                    r_floor,
                    0.5 * center_rect.width + 13.0,
                    0.5 * math.hypot(center_rect.width, center_rect.height) + 12.0,
                )
            min_arc_len = 16.0
        else:
            g_arc = 18.0
            if n == 2:
                r_floor = 46.0
            elif n == 3:
                r_floor = 58.0
            elif n == 4:
                r_floor = 64.0
            else:
                r_floor = 72.0
            if center_rect is not None:
                r_floor = max(
                    r_floor,
                    0.5 * center_rect.width + 20.0,
                    0.5 * math.hypot(center_rect.width, center_rect.height) + 18.0,
                )
            min_arc_len = 20.0
    elif compact_single:
        g_arc = max(20.0, 1.55 * bond_length)
        r_floor = max(62.0, 4.5 * bond_length) if n <= 4 else max(74.0, 5.2 * bond_length)
        if center_rect is not None:
            r_floor = max(
                r_floor,
                0.5 * center_rect.width + 20.0,
                0.5 * math.hypot(center_rect.width, center_rect.height) + 18.0,
            )
        min_arc_len = max(24.0, 2.22 * bond_length)
    else:
        g_arc = max(44.0, 3.05 * bond_length)
        r_floor = max(115.0, 8.0 * bond_length) if (has_edge_extras or center_rect is not None) else max(90.0, 6.25 * bond_length)
        if n == 2:
            r_floor = max(r_floor, 92.0)
        if center_rect is not None:
            r_floor = max(
                r_floor,
                0.5 * center_rect.width + 52.0,
                0.5 * math.hypot(center_rect.width, center_rect.height) + 42.0,
            )
        min_arc_len = max(32.0, 2.22 * bond_length)

    if r_floor_override is not None:
        r_floor = max(r_floor, r_floor_override)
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
    sin_half = max(0.05, math.sin(math.pi / n))
    diag_weight = 0.42 if tight_dual else (0.80 if compact_dual else (0.72 if compact_single else 1.0))
    for i in range(n):
        j = (i + 1) % n
        need_r = (diag_weight * (half_diags[i] + half_diags[j]) + g_arc) / (2.0 * sin_half)
        radius = max(radius, need_r)

    trim_pad = (6.0 if tight_dual else 7.0) if compact_dual else (7.0 if compact_single else 10.0)
    pair_pad = (7.0 if tight_dual else 8.0) if compact_dual else (8.0 if compact_single else 12.0)
    delta_out = [0.0] * n
    delta_in = [0.0] * n
    core_boxes: list[Rect] = []
    edge_label_layouts: list[tuple[float, float, str, Rect] | None] = []
    max_trim = step_angle * (0.42 if n == 2 else 0.85)

    max_iters = 56 if tight_dual else (36 if (compact_dual or compact_single) else 26)
    growth_factor = 1.03 if tight_dual else (1.06 if (compact_dual or compact_single) else 1.12)
    for _ in range(max_iters):
        core_boxes = []
        for i in range(n):
            nx = radius * math.cos(angles[i])
            ny = radius * math.sin(angles[i])
            w, h = core_sizes[i]
            core_boxes.append(Rect(nx - w / 2.0, ny - h / 2.0, nx + w / 2.0, ny + h / 2.0))

        collision = False
        center_node_pad = 5.5 if compact_dual else 10.0
        for i in range(n):
            if center_rect is not None and _rects_overlap(core_boxes[i], center_rect, pad=center_node_pad):
                collision = True
                break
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
            delta_out[i] = _compute_trim_angle(0.0, 0.0, radius, angles[i], s_dir, pbox, max_trim)
            delta_in[i] = _compute_trim_angle(0.0, 0.0, radius, angles[i], -s_dir, pbox, max_trim)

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
            has_br = bool(edge.entering or edge.leaving) or (coupled_edges is not None and i in coupled_edges)
            # 默认步名放在弧外侧；半径求解阶段仅对无支路外侧标签检测与节点/相邻步名碰撞，避免把有支路步名挤入环内
            if not has_br:
                el_layout = _compute_edge_label_layout(
                    ux, uy, radius, False, elines, cfs, compact=(compact_dual or compact_single), two_node_outer_mouth=False
                )
                edge_label_layouts.append(el_layout)
                edge_label_rects.append(el_layout[3])
            else:
                edge_label_layouts.append(None)

        if not collision:
            el_center_pad = 4.5 if compact_dual else 8.0
            el_core_pad = 4.0 if compact_dual else 6.0
            el_pair_pad = 6.0 if compact_dual else 10.0
            for a_idx in range(len(edge_label_rects)):
                ra = edge_label_rects[a_idx]
                if center_rect is not None and _rects_overlap(ra, center_rect, pad=el_center_pad):
                    collision = True
                    break
                if any(_rects_overlap(ra, cb, pad=el_core_pad) for cb in core_boxes):
                    collision = True
                    break
                for b_idx in range(a_idx + 1, len(edge_label_rects)):
                    if _rects_overlap(ra, edge_label_rects[b_idx], pad=el_pair_pad):
                        collision = True
                        break
                if collision:
                    break

        if not collision:
            break
        radius *= growth_factor

    arc_spans: list[tuple[float, float]] = []
    main_arc_pts: list[tuple[float, float]] = []
    main_arc_pts_list: list[list[tuple[float, float]]] = []
    # 单环主弧缓曲率约束（sagitta/chord <= 0.13 => |sweep| <= 58.2°），同时保证可见弧长 >= 2.22 * BL
    max_single_gentle_sweep = math.radians(56.5)
    min_gentle_arclen = max(min_arc_len, 2.22 * bond_length)
    for i in range(n):
        j = (i + 1) % n
        a_start = angles[i] + s_dir * delta_out[i]
        raw_sweep_mag = step_angle - delta_out[i] - delta_in[j]
        if (
            not compact_dual
            and n >= 3
            and raw_sweep_mag > max_single_gentle_sweep
            and radius * max_single_gentle_sweep >= min_gentle_arclen
        ):
            extra_trim = 0.5 * (raw_sweep_mag - max_single_gentle_sweep)
            a_start = a_start + s_dir * extra_trim
            raw_sweep_mag = max_single_gentle_sweep
        sweep = s_dir * raw_sweep_mag
        arc_spans.append((a_start, sweep))
        m_pts = _arc_sample_points(0.0, 0.0, radius, a_start, sweep, steps=24)
        main_arc_pts_list.append(m_pts)
        main_arc_pts.extend(m_pts)

    all_rects: list[Rect] = list(core_boxes)
    if center_rect is not None:
        all_rects.append(center_rect)

    node_outer_rects: list[Rect] = []
    node_outer_by_node: list[list[Rect]] = []
    node_outer_items: list[list[tuple[float, float, str, str, float, bool, Rect]]] = []
    for i, cbox in enumerate(core_boxes):
        _, lbl, sub = node_displays[i]
        prefer_vert = bool(
            compact_dual
            and loop.nodes[i].unit.is_placeholder
            and (cbox.width >= (40.0 if tight_dual else 50.0) or len(node_main_lines[i]) > 1)
        )
        items = _node_outer_label_layout(
            cbox, angles[i], lbl, sub, fs, cfs, prefer_vertical=prefer_vert
        )
        if prefer_vert and items:
            def _outer_items_ok(cand_items: list[tuple[float, float, str, str, float, bool, Rect]]) -> bool:
                for _, _, _, _, _, _, r_it in cand_items:
                    if not _rect_clears_polylines(r_it, main_arc_pts_list, pad=4.0):
                        return False
                    if any(_rects_overlap(r_it, ob, pad=4.0) for idx_o, ob in enumerate(core_boxes) if idx_o != i):
                        return False
                    if center_rect is not None and _rects_overlap(r_it, center_rect, pad=4.0):
                        return False
                    if any(_rects_overlap(r_it, nr, pad=4.0) for nr in node_outer_rects):
                        return False
                return True

            if not _outer_items_ok(items):
                # 尝试翻转上下侧或向垂直方向微推，若仍碰撞则回退默认径向布局
                resolved = None
                for flip_ang in (angles[i], -angles[i] if abs(math.sin(angles[i])) > 0.1 else (math.pi / 2.0)):
                    for extra_gap in (6.0, 10.0, 14.0):
                        cand_it = _node_outer_label_layout(
                            cbox, flip_ang, lbl, sub, fs, cfs, gap=extra_gap, prefer_vertical=True
                        )
                        if _outer_items_ok(cand_it):
                            resolved = cand_it
                            break
                    if resolved is not None:
                        break
                items = (
                    resolved
                    if resolved is not None
                    else _node_outer_label_layout(cbox, angles[i], lbl, sub, fs, cfs, prefer_vertical=False)
                )

        this_rects: list[Rect] = []
        for _, _, _, _, _, _, r in items:
            node_outer_rects.append(r)
            this_rects.append(r)
            all_rects.append(r)
        node_outer_by_node.append(this_rects)
        node_outer_items.append(items)

    for a_start, sweep in arc_spans:
        all_rects.append(_arc_bbox(0.0, 0.0, radius, a_start, sweep, 5.0))

    # 预计算每条边的外切支路几何与防侵入物种位置
    # 支路弧弦长 >= max(22.0, 1.55 * BL)，矢高/弦长 ∈ [0.14, 0.22]（单向扫角 84° -> 0.192；双向 U 弧 84° -> 0.192）
    chord_min = max(22.0, 1.55 * bond_length)
    single_br_alpha = math.radians(84.0)
    dual_br_half_alpha = math.radians(42.0)
    r_b_floor = (chord_min + 0.2) / (2.0 * math.sin(0.5 * single_br_alpha))
    if tight_dual:
        r_b = max(r_b_floor, min(16.2, 0.25 * radius))
    elif compact_dual:
        r_b = max(r_b_floor, min(20.5, 0.29 * radius))
    elif compact_single:
        r_b = max(r_b_floor, min(24.0, 0.30 * radius))
    else:
        r_b = max(r_b_floor, min(36.0, 0.30 * radius))
    r_b = min(r_b, 0.62 * radius)
    branch_tangent_gap = 1.5  # 严格落在 r = R ± 2.0 pt 切触带内

    # 预留环外预催化剂及顶部/上部支路（precatalyst / 上方 resting）首选正交轴向外延伸带，
    # 避免 2D 进料支路滑移占据其垂直走廊；紧缩模式下不封锁 6 点钟底部走廊以留出宽底物折收空间
    off_cycle_axis_zones = _compute_off_cycle_axis_zones(
        loop,
        core_boxes,
        angles,
        n=n,
        tight_dual=tight_dual,
        squeeze_branches=squeeze_branches,
        forbidden_x_dir=forbidden_x_dir,
    )

    branch_meta: list[dict] = []
    placed_branch_boxes: list[Rect] = []
    placed_edge_label_rects: list[Rect] = []
    known_edge_label_rects: list[Rect] = [el[3] for el in edge_label_layouts if el is not None]
    branch_arc_pts_list: list[list[tuple[float, float]]] = []
    min_branch_center_r = radius + 0.42 * bond_length
    max_leaving_tip_gap = min(12.0, 0.85 * bond_length)

    branch_ctx = _LoopBranchCtx(
        radius=radius,
        s_dir=s_dir,
        step_angle=step_angle,
        angles=angles,
        fs=fs,
        cfs=cfs,
        bond_length=bond_length,
        r_b=r_b,
        min_branch_center_r=min_branch_center_r,
        max_leaving_tip_gap=max_leaving_tip_gap,
        compact_dual=compact_dual,
        tight_dual=tight_dual,
        compact_single=compact_single,
        squeeze_branches=squeeze_branches,
        forbidden_x_dir=forbidden_x_dir,
        coupled_edges=coupled_edges,
        center_rect=center_rect,
        core_boxes=core_boxes,
        node_outer_rects=node_outer_rects,
        edge_lines_list=edge_lines_list,
        main_arc_pts_list=main_arc_pts_list,
        off_cycle_axis_zones=off_cycle_axis_zones,
        known_edge_label_rects=known_edge_label_rects,
        placed_branch_boxes=placed_branch_boxes,
        placed_edge_label_rects=placed_edge_label_rects,
        branch_arc_pts_list=branch_arc_pts_list,
        all_rects=all_rects,
    )

    # 第一遍：先放置全部边外切支路弧与支路物种，随后再将步名排在开放弧外侧
    edge_branch_records: list[dict] = []
    for i, edge in enumerate(edges):
        theta_m = angles[i] + s_dir * (0.5 * step_angle)
        ux, uy = math.cos(theta_m), math.sin(theta_m)
        cbx = (radius + r_b + branch_tangent_gap) * ux
        cby = (radius + r_b + branch_tangent_gap) * uy
        phi_0 = theta_m + math.pi

        has_in = bool(edge.entering)
        has_out = bool(edge.leaving)
        r_b_edge = r_b
        b_start = b_sweep = 0.0
        if has_in and has_out:
            alpha = dual_br_half_alpha
            b_start = phi_0 + s_dir * alpha
            b_sweep = -s_dir * 2.0 * alpha
        elif has_in:
            alpha = single_br_alpha
            b_start = phi_0 + s_dir * alpha
            b_sweep = -s_dir * alpha
        elif has_out:
            alpha = single_br_alpha
            b_start = phi_0
            b_sweep = -s_dir * alpha

        arc_pts: list[tuple[float, float]] = []
        if has_in or has_out:
            arc_pts = _arc_sample_points(cbx, cby, r_b_edge, b_start, b_sweep, steps=24)

        # 若为单出射 2D 支路结构（如甲苯），先校验默认扫角下能否在 ±25° / <=10 pt 内无碰撞落位；
        # 若不能，在 [64°, 94°]（保持 sagitta/chord ∈ [0.14, 0.22] 与 chord >= 22 pt）内微调出射支路弧端角 ±10°–20°
        if has_out and not has_in and edge.leaving:
            br0 = edge.leaving[0]
            if _visible_units(br0.units):
                bw0, bh0 = _branch_species_size(br0, fs, cfs)
                end_ang0 = b_start + b_sweep
                tx0, ty0 = math.cos(end_ang0), math.sin(end_ang0)
                fx0, fy0 = s_dir * ty0, -s_dir * tx0
                bx0_t, by0_t = cbx + r_b_edge * tx0, cby + r_b_edge * ty0
                if _try_leaving_2d_forward(branch_ctx, bw0, bh0, bx0_t, by0_t, fx0, fy0, arc_pts, max_gap=min(10.0, max_leaving_tip_gap)) is None:
                    for deg_try in (74.0, 92.0, 68.0, 94.0, 64.0):
                        a_try = math.radians(deg_try)
                        rb_try = max(r_b, (chord_min + 0.2) / (2.0 * math.sin(0.5 * a_try)))
                        cbx_try = (radius + rb_try + branch_tangent_gap) * ux
                        cby_try = (radius + rb_try + branch_tangent_gap) * uy
                        sw_try = -s_dir * a_try
                        pts_try = _arc_sample_points(cbx_try, cby_try, rb_try, b_start, sw_try, steps=24)
                        ea_try = b_start + sw_try
                        txt, tyt = math.cos(ea_try), math.sin(ea_try)
                        fxt, fyt = s_dir * tyt, -s_dir * txt
                        bxt, byt = cbx_try + rb_try * txt, cby_try + rb_try * tyt
                        if _try_leaving_2d_forward(branch_ctx, bw0, bh0, bxt, byt, fxt, fyt, pts_try, max_gap=min(10.0, max_leaving_tip_gap)) is not None:
                            r_b_edge = rb_try
                            cbx, cby = cbx_try, cby_try
                            b_sweep = sw_try
                            arc_pts = pts_try
                            break

        if has_in or has_out:
            all_rects.append(_arc_bbox(cbx, cby, r_b_edge, b_start, b_sweep, 4.0))
            branch_arc_pts_list.append(arc_pts)

        in_positions: list[tuple[CycleBranchSpec, float, float, str]] = []
        out_positions: list[tuple[CycleBranchSpec, float, float, str]] = []
        if has_in:
            prev_in_box: Rect | None = None
            for br in edge.entering:
                bx, by, bjust, bbox = _place_branch_species(branch_ctx, 
                    br, b_start, cbx, cby, ux, uy, arc_pts, is_entering=True, anchor_box=prev_in_box, r_b_cur=r_b_edge
                )
                prev_in_box = bbox
                in_positions.append((br, bx, by, bjust))

        if has_out:
            prev_out_box: Rect | None = None
            for br in edge.leaving:
                bx, by, bjust, bbox = _place_branch_species(branch_ctx, 
                    br, b_start + b_sweep, cbx, cby, ux, uy, arc_pts, is_entering=False, anchor_box=prev_out_box, r_b_cur=r_b_edge
                )
                prev_out_box = bbox
                out_positions.append((br, bx, by, bjust))

        edge_branch_records.append(
            {
                "theta_m": theta_m,
                "ux": ux,
                "uy": uy,
                "cbx": cbx,
                "cby": cby,
                "r_b": r_b_edge,
                "b_start": b_start,
                "b_sweep": b_sweep,
                "has_in": has_in,
                "has_out": has_out,
                "in_positions": in_positions,
                "out_positions": out_positions,
            }
        )

    # 第二遍：在全部支路弧与支路物种定位完成后，以弧外侧优先排版每条边的基元步名
    for i, rec in enumerate(edge_branch_records):
        elines = edge_lines_list[i]
        edge_label_pos = None
        if elines:
            a_start_i, sweep_i = arc_spans[i]
            lx, ly, just, el_rect = _place_edge_label_exterior_first(branch_ctx, 
                i, elines, rec["theta_m"], a_start_i, sweep_i, rec["has_in"], rec["has_out"]
            )
            placed_edge_label_rects.append(el_rect)
            all_rects.append(el_rect)
            edge_label_pos = (lx, ly, just, elines)

        branch_meta.append(
            {
                "cbx": rec["cbx"],
                "cby": rec["cby"],
                "r_b": rec.get("r_b", r_b),
                "b_start": rec["b_start"],
                "b_sweep": rec["b_sweep"],
                "has_arc": rec["has_in"] or rec["has_out"],
                "in_positions": rec["in_positions"],
                "out_positions": rec["out_positions"],
                "edge_label_pos": edge_label_pos,
            }
        )

    # 环外静息态/失活/预催化剂活化分支（off_cycle）正交优先避障布局
    off_cycle_meta, off_cycle_boxes, off_cycle_reag_boxes = _place_off_cycle_branches(
        loop,
        n=n,
        angles=angles,
        s_dir=s_dir,
        step_angle=step_angle,
        radius=radius,
        fs=fs,
        cfs=cfs,
        compact_dual=compact_dual,
        tight_dual=tight_dual,
        forbidden_x_dir=forbidden_x_dir,
        forbidden_bridge_y_signs=forbidden_bridge_y_signs,
        coupled_edges=coupled_edges,
        core_boxes=core_boxes,
        node_outer_rects=node_outer_rects,
        node_outer_by_node=node_outer_by_node,
        center_rect=center_rect,
        placed_branch_boxes=placed_branch_boxes,
        placed_edge_label_rects=placed_edge_label_rects,
        main_arc_pts_list=main_arc_pts_list,
        branch_arc_pts_list=branch_arc_pts_list,
        all_rects=all_rects,
    )

    local_bounds = Rect(
        min(r.left for r in all_rects),
        min(r.top for r in all_rects),
        max(r.right for r in all_rects),
        max(r.bottom for r in all_rects),
    )

    return _SolvedLoop(
        spec=loop,
        direction=direction,
        edges=edges,
        radius=radius,
        angles=angles,
        core_boxes=core_boxes,
        arc_spans=arc_spans,
        node_displays=node_displays,
        node_main_lines=node_main_lines,
        node_outer_rects=node_outer_rects,
        node_outer_by_node=node_outer_by_node,
        node_outer_items=node_outer_items,
        center_lines=center_lines,
        center_sub_lines=center_sub_lines,
        center_rect=center_rect,
        edge_lines_list=edge_lines_list,
        branch_meta=branch_meta,
        r_b=r_b,
        off_cycle_meta=off_cycle_meta,
        off_cycle_boxes=off_cycle_boxes,
        all_rects=all_rects,
        local_bounds=local_bounds,
        warnings=warnings,
        main_arc_pts_list=main_arc_pts_list,
        placed_branch_boxes=placed_branch_boxes,
        placed_edge_label_rects=placed_edge_label_rects,
        off_cycle_reag_boxes=off_cycle_reag_boxes,
        branch_arc_pts_list=branch_arc_pts_list,
    )
