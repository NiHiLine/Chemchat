"""机理多步布局规划入口（线性自动折行 / 分支泳道 / 渐进压缩与整图发射）。"""
from __future__ import annotations

import itertools
import math

from ..ir import normalize_arrow_type, normalize_charge_style, normalize_mech_stage_kind
from ..model import Rect
from ..prepare import Unit
from ..reactions import _ArrowSpec, _prepare_arrow_conditions
from ..styles import AESTHETIC_DEFAULTS, StylePreset, get_style
from ..tidy import text_width
from ..xml_emit.doc import wrap_cdxml_document
from .charges_ts import (
    _apply_sn2_walden_inversion,
    _auto_populate_sn2_ts_deltas,
    _detect_closed_shell_ts_ids,
    _infer_ts_conserved_charges,
)
from .emit import _MechDocumentScene, _StageScene, _scene_has_text_overlap
from .model import (
    MARGIN,
    MechArrowSpec,
    MechStageSpec,
    MechanismLayoutResult,
    MechanismScheme,
    _assign_columns,
    _order_stages_and_mode,
)
from .overlays import _clone_scaled_unit
from .resonance_align import align_resonance_units
from .scene_items import _RichTextSceneItem
from .stage_scene import _build_arrow_with_conditions_scene, _build_stage_scene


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
                    unit_coeffs=list(st.unit_coeffs),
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
                unit_coeffs=list(st.unit_coeffs),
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

        # 括号阶段左右箭头对称净空（GF-05：消除右侧 ‡+电荷悬伸导致的非对称，同时保留清晰净空，确保 ratio <= 1.25 <= 1.35）
        def _stage_right_pad(sid: str) -> float:
            sc = stage_scenes[sid]
            if sc.bracket_rect is not None:
                overhang_r = max(0.0, sc.struct_bbox.right - sc.bracket_rect.right)
                if overhang_r > 2.0:
                    return max(7.5, arrow_pad * 0.85)
            return arrow_pad

        def _stage_left_pad(sid: str) -> float:
            sc = stage_scenes[sid]
            if sc.bracket_rect is not None and in_arrow_count.get(sid, 0) > 0 and out_arrow_count.get(sid, 0) > 0:
                overhang_r = max(0.0, sc.struct_bbox.right - sc.bracket_rect.right)
                if overhang_r > 2.0:
                    gap_r = overhang_r + _stage_right_pad(sid)
                    return max(arrow_pad, gap_r / 1.25)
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

            # 识别分叉列并统计分支斜箭标签实际宽度，兼顾目标半角 ∈ [27°, 36°]（总张角 54°–72° ⊂ [50°, 80°]）与 >= 12pt 右侧净空
            fork_out_by_parent: dict[str, list[MechArrowSpec]] = {}
            for ar in scheme.arrows:
                if ar.from_stage in stage_scenes and ar.to_stage in stage_scenes:
                    fork_out_by_parent.setdefault(ar.from_stage, []).append(ar)

            tail_sep_half = 1.6
            fork_lbl_dx_by_col: dict[int, float] = {}
            lbl_scale = min(1.0, fork_dx_min / 62.0)
            for parent_id, outs in fork_out_by_parent.items():
                if len(outs) < 2:
                    continue
                pc = col_map.get(parent_id, 0)
                next_col_outs = [ar for ar in outs if col_map.get(ar.to_stage, 0) == pc + 1]
                if len(next_col_outs) >= 2:
                    max_lw = 0.0
                    for ar in next_col_outs:
                        aspec = arrow_specs_map[(ar.from_stage, ar.to_stage)][1]
                        for ln_txt in list(aspec.above_lines) + list(aspec.below_lines):
                            max_lw = max(max_lw, text_width(ln_txt, cfs))
                    if max_lw > 0.0:
                        req_dx = max(fork_dx_min, (max_lw * 1.45 + 22.0) * lbl_scale)
                        fork_lbl_dx_by_col[pc] = max(fork_lbl_dx_by_col.get(pc, 0.0), req_dx)

            # 分支无共享中心泳道时（如 GF-03：col 0/1 在 lane 0，col 2 仅在 lane -1/+1），去除空 lane 0 垂直占高并居中对齐
            col_lanes: dict[int, set[float]] = {}
            for st in work_stages:
                col_lanes.setdefault(col_map[st.id], set()).add(lane_map[st.id])
            can_compact_2way_fork = (
                distinct_lanes == [-1.0, 0.0, 1.0]
                and all(not (0.0 in ls and (-1.0 in ls or 1.0 in ls)) for ls in col_lanes.values())
            )
            if can_compact_2way_fork:
                max_fork_lbl_dx = max(fork_lbl_dx_by_col.values(), default=fork_dx_min)
                min_span_for_angle = 2.0 * (
                    max_fork_lbl_dx * math.tan(math.radians(min(29.5, fork_half_angle_deg))) + tail_sep_half
                )
                fork_vgap = max(16.0, max(68.0, min_span_for_angle) - (lane_bot[-1.0] + lane_top[1.0]))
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

            inter_gaps: dict[int, float] = {}
            for c in range(max_col):
                max_ar = min(base_ar_len, 54.0)
                for ar, aspec in arrow_specs_map.values():
                    if col_map.get(ar.from_stage, 0) <= c < col_map.get(ar.to_stage, 0):
                        max_ar = max(max_ar, aspec.eff_arrow_len)
                inter_gaps[c] = max_ar + 2.0 * arrow_pad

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
                    # 半角 ~30°（压缩时可放宽至 38°–39°）-> 总张角严格落于 [50°, 80°]
                    dx_min = max_dy / math.tan(math.radians(min(40.0, fork_half_angle_deg + 5.0)))
                    dx_angle_max = max_dy / math.tan(math.radians(26.0))
                    dx_lbl = min(fork_lbl_dx_by_col.get(pc, fork_dx_min), dx_angle_max)
                    dx_target = max(fork_dx_min, dx_lbl, max_dy / math.tan(math.radians(fork_half_angle_deg)))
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

        stage_only_rects = [sc.bbox for sc in stage_scenes.values()]
        stage_obs_rects = list(stage_only_rects)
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
            fork_mid_y: float | None = None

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
                    # 上支上移 -1.6pt、下支下移 +1.6pt -> 尾间距 3.2pt >= 2.0pt，并记录分支中线隔离标签归属
                    ay0 = sy_from + (-1.6 if sy_to < sy_from else 1.6)
                    fork_mid_y = sy_from

            ar_items, ar_rect, ar_lbl_boxes = _build_arrow_with_conditions_scene(
                ax0,
                ay0,
                ax1,
                ay1,
                aspec,
                cfs,
                obstacle_rects=stage_obs_rects,
                stage_rects=stage_only_rects,
                fork_mid_y=fork_mid_y,
            )
            inter_stage_items.extend(ar_items)
            stage_obs_rects.extend(ar_lbl_boxes)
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

    base_ar_len = (
        min(scheme.arrow_len, 42.0)
        if (mode == "linear" and len(work_stages) >= 3)
        else (min(scheme.arrow_len, 50.0) if mode == "branched" else scheme.arrow_len)
    )
    ar_margin = 16.0 if mode == "branched" else 20.0
    raw_pg = float(getattr(scheme, "plus_gap", 0.0) or 0.0)
    base_sep_pad = raw_pg if raw_pg > 0.0 else (preset.ratio("plus_gap_bl", 0.97) * eff_bl)
    sep_pad_floor = max(8.0, 0.55 * eff_bl)
    doc_scene, warnings = _solve_document_scene(
        sep_pad=base_sep_pad,
        arrow_pad=7.5 if (mode == "linear" and len(work_stages) >= 3) else 8.0,
        min_ar_len=38.0 if (mode == "linear" and len(work_stages) >= 3) else 46.0,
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
        compact_profiles = (
            (max(sep_pad_floor, 9.5), 7.5, 40.0, min(base_ar_len, 42.0), 14.0, 34.0, None),
            (sep_pad_floor, 6.0, 30.0, min(base_ar_len, 34.0), 10.0, 30.0, 8.0),
        )
        for c_sep, c_apad, c_min_ar, c_base_ar, c_amarg, c_res_ar, c_res_gap in compact_profiles:
            compact_scene, compact_warns = _solve_document_scene(
                sep_pad=c_sep,
                arrow_pad=c_apad,
                min_ar_len=c_min_ar,
                base_ar_len=c_base_ar,
                ar_margin=c_amarg,
                res_arrow_len=c_res_ar,
                res_gap_override=c_res_gap,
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
                break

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
            (max(sep_pad_floor, 9.0), 6.5, max(42.0, min_ar_floor), 12.0, 52.0, 34.0, 96.0),
            (sep_pad_floor, 5.5, max(38.0, min_ar_floor), 10.0, 46.0, 36.0, 84.0),
            (sep_pad_floor, 5.0, min_ar_floor, 8.0, 40.0, 38.0, 74.0),
            (sep_pad_floor, 5.0, min_ar_floor, 6.0, 36.0, 39.0, 66.0),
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
