"""单循环与双循环桥接 CDXML 片段发射（chemchat.cycle.emit）。"""
from __future__ import annotations

from ..cdxml import _fragment
from ..ir import normalize_arrow_type
from ..model import Rect
from ..prepare import Unit
from ..reactions import _format_chem_label
from .bridge_norm import _SolvedLoop
from .geom_helpers import (
    _bowed_bridge_arrow_el,
    _curved_arrow_el,
    _emit_units_row,
    _straight_arrow_el,
)
from .model import CycleBridgeSpec, OffCycleBranchSpec, _visible_units
from .richtext_ext import _cycle_text_el, _line_height


def _emit_solved_loop(
    solved: _SolvedLoop,
    ox: float,
    oy: float,
    fs: float,
    cfs: float,
    ids,
    native_labels: bool,
    parts: list[str],
    drawn_units: list[Unit],
    *,
    accent_color: str | None = None,
) -> tuple[list[Rect], list[Rect]]:
    """将单个已求解循环按固定顺序发射为 CDXML 元素，返回 (shifted_node_boxes, shifted_off_cycle_boxes)。"""
    shifted_node_boxes: list[Rect] = []

    # 1. 环上节点（严格按顺序发射，同步记录 drawn_units）
    for i, node in enumerate(solved.spec.nodes):
        u = node.unit
        cbox = solved.core_boxes[i].moved(ox, oy)
        shifted_node_boxes.append(cbox)
        main_disp, lbl, sub = solved.node_displays[i]
        mlines = solved.node_main_lines[i] if i < len(solved.node_main_lines) else ([main_disp] if main_disp else [])
        if u.is_placeholder:
            if len(mlines) > 1:
                line_h = _line_height(fs)
                start_ny = cbox.cy - 0.5 * (len(mlines) - 1) * line_h + fs * 0.35
                for li, ln in enumerate(mlines):
                    parts.append(_cycle_text_el(next(ids), cbox.cx, start_ny + li * line_h, ln, fs, ids, bold=False))
            else:
                parts.append(_cycle_text_el(next(ids), cbox.cx, cbox.cy + fs * 0.35, main_disp, fs, ids, bold=False))
        else:
            bx0, by0, bx1, by1 = u.mol.bbox()
            fx = cbox.cx - (bx0 + bx1) / 2.0
            fy = cbox.cy - (by0 + by1) / 2.0
            parts.append(_fragment(u.mol, fx, fy, ids, fs, native_labels))
            drawn_units.append(u)

        for lx, ly, just, text, size, bold, _ in solved.node_outer_items[i]:
            parts.append(_cycle_text_el(next(ids), lx + ox, ly + oy, text, size, ids, just=just, bold=bold))

    # 2. 中心两层标题（center_label + center_sublabel；双循环时与本环主弧同用 Okabe–Ito 强调色）
    if solved.center_lines or solved.center_sub_lines:
        h_main = len(solved.center_lines) * _line_height(fs)
        h_sub = len(solved.center_sub_lines) * _line_height(cfs)
        gap_mid = 3.0 if (solved.center_lines and solved.center_sub_lines) else 0.0
        total_h = h_main + gap_mid + h_sub
        cur_top = oy - 0.5 * total_h
        main_bold = bool(solved.center_sub_lines)
        for li, ln in enumerate(solved.center_lines):
            y_line = cur_top + (li + 0.5) * _line_height(fs) + fs * 0.35
            parts.append(_cycle_text_el(next(ids), ox, y_line, ln, fs, ids, bold=main_bold, color=accent_color))
        cur_top += h_main + gap_mid
        for li, ln in enumerate(solved.center_sub_lines):
            y_line = cur_top + (li + 0.5) * _line_height(cfs) + cfs * 0.35
            parts.append(_cycle_text_el(next(ids), ox, y_line, ln, cfs, ids, bold=False, color=accent_color))

    # 3. 环上主弧形箭头（已按节点级 Trim Angle 裁剪；双循环时着色区分两子环）
    for i, edge in enumerate(solved.edges):
        a_start, sweep = solved.arc_spans[i]
        parts.extend(_curved_arrow_el(ox, oy, solved.radius, a_start, sweep, edge.arrow_type, ids, color=accent_color))

    # 4. 边外切支路箭头、支路物种与沿弧步骤机理标注
    for meta in solved.branch_meta:
        if meta["has_arc"]:
            parts.extend(
                _curved_arrow_el(
                    meta["cbx"] + ox,
                    meta["cby"] + oy,
                    meta.get("r_b", solved.r_b),
                    meta["b_start"],
                    meta["b_sweep"],
                    "single",
                    ids,
                )
            )
        for br, bx, by, bjust in meta["in_positions"] + meta["out_positions"]:
            abx, aby = bx + ox, by + oy
            if _visible_units(br.units):
                _emit_units_row(br.units, abx, aby, fs, cfs, ids, native_labels, parts, drawn_units)
            elif br.text:
                parts.append(
                    _cycle_text_el(next(ids), abx, aby, _format_chem_label(br.text), cfs, ids, just=bjust)
                )

        if meta["edge_label_pos"] is not None:
            lx, ly, just, elines = meta["edge_label_pos"]
            line_h = _line_height(cfs)
            start_ly = (ly + oy) - 0.5 * (len(elines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(elines):
                parts.append(_cycle_text_el(next(ids), lx + ox, start_ly + li * line_h, ln, cfs, ids, just=just))

    # 5. 环外静息态/失活/预催化剂活化分支（箭头、旁侧试剂、末端物种与标注）
    shifted_off_cycle_boxes: list[Rect] = []
    for ocm in solved.off_cycle_meta:
        oc: OffCycleBranchSpec = ocm["spec"]
        oc_arrow_t = normalize_arrow_type(oc.arrow_type)
        # 预催化剂单向活化：箭头由环外预催化剂指向环上活性催化剂节点
        if oc.kind == "precatalyst" and oc_arrow_t == "single":
            ax0, ay0 = ocm["hx"] + ox, ocm["hy"] + oy
            ax1, ay1 = ocm["tx"] + ox, ocm["ty"] + oy
        else:
            ax0, ay0 = ocm["tx"] + ox, ocm["ty"] + oy
            ax1, ay1 = ocm["hx"] + ox, ocm["hy"] + oy
        parts.extend(_straight_arrow_el(ax0, ay0, ax1, ay1, oc_arrow_t, ids))
        if ocm["reag_pos"] is not None:
            rx, ry, rjust, rlines = ocm["reag_pos"]
            line_h = _line_height(cfs)
            start_ry = (ry + oy) - 0.5 * (len(rlines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(rlines):
                parts.append(_cycle_text_el(next(ids), rx + ox, start_ry + li * line_h, ln, cfs, ids, just=rjust))

        oc_box = ocm["oc_box"].moved(ox, oy)
        shifted_off_cycle_boxes.append(oc_box)
        lbl_lines: list[str] = ocm["lbl_lines"]
        sub_lines: list[str] = ocm["sub_lines"]

        if _visible_units(oc.units):
            sp_h: float = ocm["sp_h"]
            sp_cy = oc_box.top + 0.5 * sp_h
            _emit_units_row(oc.units, oc_box.cx, sp_cy, fs, cfs, ids, native_labels, parts, drawn_units)
            cur_y = oc_box.top + sp_h + 4.0
            for ln in lbl_lines:
                parts.append(
                    _cycle_text_el(next(ids), oc_box.cx, cur_y + cfs * 0.85, ln, cfs, ids, bold=(oc.kind == "deactivation"))
                )
                cur_y += _line_height(cfs)
            if sub_lines:
                cur_y += 2.0
                for ln in sub_lines:
                    parts.append(_cycle_text_el(next(ids), oc_box.cx, cur_y + cfs * 0.85, ln, cfs, ids, bold=False))
                    cur_y += _line_height(cfs)
        else:
            lbl_h = len(lbl_lines) * _line_height(fs)
            sub_h = len(sub_lines) * _line_height(cfs)
            gap_mid = 3.0 if (lbl_lines and sub_lines) else 0.0
            cur_y = oc_box.cy - 0.5 * (lbl_h + gap_mid + sub_h)
            for li, ln in enumerate(lbl_lines):
                parts.append(
                    _cycle_text_el(
                        next(ids),
                        oc_box.cx,
                        cur_y + (li + 0.5) * _line_height(fs) + fs * 0.35,
                        ln,
                        fs,
                        ids,
                        bold=False,
                    )
                )
            cur_y += lbl_h + gap_mid
            for li, ln in enumerate(sub_lines):
                parts.append(
                    _cycle_text_el(
                        next(ids),
                        oc_box.cx,
                        cur_y + (li + 0.5) * _line_height(cfs) + cfs * 0.35,
                        ln,
                        cfs,
                        ids,
                        bold=False,
                    )
                )

    return shifted_node_boxes, shifted_off_cycle_boxes


def _emit_dual_bridges(
    bridge_plans: list[dict],
    dx: float,
    dy: float,
    fs: float,
    cfs: float,
    ids,
    native_labels: bool,
    parts: list[str],
    drawn_units: list[Unit],
) -> list[Rect]:
    """发射双循环间的桥接箭头、公共中间体/传递物种及标注，返回 shifted bridge_boxes。"""
    shifted_boxes: list[Rect] = []
    for p in bridge_plans:
        br: CycleBridgeSpec = p["spec"]
        arrow_t = normalize_arrow_type(br.arrow_type)
        shifted_boxes.append(p["union_box"].moved(dx, dy))

        if p["has_center_box"]:
            for x0, y0, x1, y1 in p["segments"]:
                parts.extend(_straight_arrow_el(x0 + dx, y0 + dy, x1 + dx, y1 + dy, arrow_t, ids))
            sp_box: Rect = p["species_box"].moved(dx, dy)
            if p["eff_units"]:
                _emit_units_row(p["eff_units"], sp_box.cx, sp_box.cy, fs, cfs, ids, native_labels, parts, drawn_units)
            elif p["lbl_lines"]:
                line_h = _line_height(fs)
                start_y = sp_box.cy - 0.5 * (len(p["lbl_lines"]) - 1) * line_h + fs * 0.35
                for li, ln in enumerate(p["lbl_lines"]):
                    parts.append(_cycle_text_el(next(ids), sp_box.cx, start_y + li * line_h, ln, fs, ids, bold=False))
        elif p.get("is_antiparallel"):
            for x0, y0, x1, y1 in p["segments"]:
                parts.extend(_straight_arrow_el(x0 + dx, y0 + dy, x1 + dx, y1 + dy, "single", ids))
        else:
            x0, y0, x1, y1 = p["segments"][0]
            arr_xml, _, _ = _bowed_bridge_arrow_el(x0 + dx, y0 + dy, x1 + dx, y1 + dy, p["bow"], arrow_t, ids)
            parts.extend(arr_xml)

        if p["above_pos"] is not None:
            ax, ay, lines = p["above_pos"]
            line_h = _line_height(cfs)
            start_y = (ay + dy) - 0.5 * (len(lines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(lines):
                parts.append(_cycle_text_el(next(ids), ax + dx, start_y + li * line_h, ln, cfs, ids, bold=True))

        if p["below_pos"] is not None:
            bx, by, lines = p["below_pos"]
            line_h = _line_height(cfs)
            start_y = (by + dy) - 0.5 * (len(lines) - 1) * line_h + cfs * 0.35
            for li, ln in enumerate(lines):
                parts.append(_cycle_text_el(next(ids), bx + dx, start_y + li * line_h, ln, cfs, ids, bold=False))

    return shifted_boxes
