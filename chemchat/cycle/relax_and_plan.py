"""全局成对文本防碰撞松弛、孤立 '+' 清洗与催化循环公开入口（chemchat.cycle.relax_and_plan）。"""
from __future__ import annotations

import itertools
import math
import xml.etree.ElementTree as ET

from ..cdxml import _fmt
from ..geom.metrics import measure_runs, text_bbox_from_baseline
from ..ir import dedupe_cycle_reagents, normalize_cycle_direction
from ..model import Rect
from ..prepare import Unit
from ..styles import AESTHETIC_DEFAULTS, StylePreset, get_style
from ..xml_emit.doc import (
    CJK_FONT_ID,
    CJK_FONT_NAME,
    FONT_ID,
    GREEK_FONT_ID,
    GREEK_FONT_NAME,
    wrap_cdxml_document,
)
from .bridge_norm import (
    _SolvedLoop,
    _choose_dual_loop_start_angle,
    _normalize_dual_bridges_for_layout,
)
from .dual_bridge import _bridge_effective_spec, _plan_dual_bridges
from .emit import _emit_dual_bridges, _emit_solved_loop
from .geom_helpers import (
    _arc_sample_points,
    _rect_clears_polylines,
    _rects_overlap,
    _units_row_size,
)
from .loop_solver import _solve_single_loop
from .model import (
    CatalyticCycleScheme,
    CycleLayoutResult,
    MARGIN,
    MECH_TAG_NAME,
    _iter_scheme_loops,
)
from .richtext_ext import (
    _canonical_coupling_label,
    _clean_cycle_meta_label,
    _cycle_text_el,
    _norm_species_key,
    _normalize_cycle_text,
    _wrap_cycle_text,
    text_width,
)


# ------------------------------------------------------------ 全局成对 AABB 文本防碰撞松弛器

def _relax_cycle_text_overlaps(
    group_xml: str,
    preset: StylePreset,
    cycle_centers: list[tuple[float, float]],
    cycle_radii: list[float],
    *,
    origin_y: float = MARGIN,
    min_gap: float = 1.2,
    max_iters: int = 36,
) -> tuple[str, Rect]:
    """对已发射顶层 <group> 执行真实字体级全局成对 AABB 碰撞松弛，确保任意 <t>/<t> 与 <t>/<fragment> 零重叠（0.0 pt²）。"""
    root = ET.fromstring(group_xml)
    parent_map = {ch: par for par in root.iter() for ch in par}
    default_font = preset.caption_font or preset.font_name or "Arial"
    font_map = {
        str(FONT_ID): default_font,
        str(GREEK_FONT_ID): GREEK_FONT_NAME,
        str(CJK_FONT_ID): CJK_FONT_NAME,
    }

    def _parse_f(raw: str | None, cnt: int) -> list[float] | None:
        if not raw:
            return None
        parts_s = raw.split()
        if len(parts_s) < cnt:
            return None
        try:
            return [float(parts_s[k]) for k in range(cnt)]
        except ValueError:
            return None

    def _measure_t_bbox(t_el: ET.Element) -> Rect | None:
        raw_txt = "".join(t_el.itertext())
        if not raw_txt.strip():
            return None
        tp = _parse_f(t_el.get("p"), 2)
        if tp is None:
            return None
        s_els = t_el.findall("s")
        max_fs = 0.0
        run_specs: list[tuple] = []
        for s in s_els:
            stxt = s.text or ""
            if not stxt:
                continue
            try:
                sz = float(s.get("size") or 10.0)
            except ValueError:
                sz = 10.0
            try:
                face = int(s.get("face") or "0")
            except ValueError:
                face = 0
            max_fs = max(max_fs, sz)
            fname = font_map.get(str(s.get("font") or ""), default_font)
            run_specs.append((stxt, face, fname, sz))
        eff_fs = max_fs if max_fs > 0.0 else 10.0
        w, _ = measure_runs(run_specs, default_font=default_font, font_size=eff_fs) if run_specs else (8.0, eff_fs)
        w = max(2.0, w)
        n_lines = max(1, raw_txt.count("\n") + 1)
        just = (t_el.get("Justification") or "Center").strip()
        l, t_y, r, b_y = text_bbox_from_baseline(tp[0], tp[1], w, eff_fs, justification=just, n_lines=n_lines)
        return Rect(l, t_y, r, b_y)

    def _shift_t(t_el: ET.Element, ddx: float, ddy: float) -> None:
        tp = _parse_f(t_el.get("p"), 2)
        if tp is not None:
            t_el.set("p", f"{_fmt(tp[0] + ddx)} {_fmt(tp[1] + ddy)}")
        bb = _parse_f(t_el.get("BoundingBox"), 4)
        if bb is not None:
            t_el.set(
                "BoundingBox",
                f"{_fmt(bb[0] + ddx)} {_fmt(bb[1] + ddy)} {_fmt(bb[2] + ddx)} {_fmt(bb[3] + ddy)}",
            )

    def _is_inside_node(el: ET.Element) -> bool:
        cur = parent_map.get(el)
        while cur is not None:
            if cur.tag in ("n", "objecttag"):
                return True
            cur = parent_map.get(cur)
        return False

    frag_boxes: list[Rect] = []
    for frag in root.iter("fragment"):
        pts = [p for n in frag.findall("n") if (p := _parse_f(n.get("p"), 2)) is not None]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            frag_boxes.append(Rect(min(xs) - 2.0, min(ys) - 2.0, max(xs) + 2.0, max(ys) + 2.0))
        else:
            fbb = _parse_f(frag.get("BoundingBox"), 4)
            if fbb is not None:
                frag_boxes.append(Rect(min(fbb[0], fbb[2]), min(fbb[1], fbb[3]), max(fbb[0], fbb[2]), max(fbb[1], fbb[3])))

    arrow_polylines: list[list[tuple[float, float]]] = []
    for ar_el in root.iter("arrow"):
        tail_pt = _parse_f(ar_el.get("Tail3D"), 2)
        head_pt = _parse_f(ar_el.get("Head3D"), 2)
        if tail_pt is None or head_pt is None:
            continue
        raw_ang = ar_el.get("AngularSize")
        sampled: list[tuple[float, float]] = []
        if raw_ang is not None:
            try:
                ang_deg = float(raw_ang)
            except ValueError:
                ang_deg = 0.0
            if abs(ang_deg) > 1e-3:
                cen_pt = _parse_f(ar_el.get("Center3D"), 2)
                if cen_pt is not None:
                    rad_ar = math.hypot(tail_pt[0] - cen_pt[0], tail_pt[1] - cen_pt[1])
                    if rad_ar > 1e-4:
                        a0 = math.atan2(tail_pt[1] - cen_pt[1], tail_pt[0] - cen_pt[0])
                        mag = math.radians(abs(ang_deg))
                        p_pos = (cen_pt[0] + rad_ar * math.cos(a0 + mag), cen_pt[1] + rad_ar * math.sin(a0 + mag))
                        p_neg = (cen_pt[0] + rad_ar * math.cos(a0 - mag), cen_pt[1] + rad_ar * math.sin(a0 - mag))
                        d_pos = math.hypot(p_pos[0] - head_pt[0], p_pos[1] - head_pt[1])
                        d_neg = math.hypot(p_neg[0] - head_pt[0], p_neg[1] - head_pt[1])
                        sweep = (mag if d_pos < d_neg else -mag) if abs(d_pos - d_neg) > 1e-3 else -math.radians(ang_deg)
                        steps = max(24, int(math.ceil(abs(ang_deg) / 3.0)))
                        sampled = _arc_sample_points(cen_pt[0], cen_pt[1], rad_ar, a0, sweep, steps=steps)
        if not sampled and math.hypot(head_pt[0] - tail_pt[0], head_pt[1] - tail_pt[1]) >= 1e-4:
            sampled = [(tail_pt[0], tail_pt[1]), (head_pt[0], head_pt[1])]
        if sampled:
            arrow_polylines.append(sampled)

    def _clears_arrows(bb: Rect, pad: float = 2.2) -> bool:
        return (not arrow_polylines) or _rect_clears_polylines(bb, arrow_polylines, pad=pad)

    def _clears_other_boxes(bb: Rect, ignore_idx: int, pad: float = 0.6) -> bool:
        if any(_rects_overlap(bb, fb, pad=pad) for fb in frag_boxes):
            return False
        for k, other in enumerate(t_nodes):
            if k != ignore_idx and _rects_overlap(bb, other["bb"], pad=pad):
                return False
        return True

    def _pick_arrow_safe_shift(
        idx: int,
        base_bb: Rect,
        cands: list[tuple[float, float]],
        *,
        arrow_pad: float = 2.2,
    ) -> tuple[float, float]:
        best_c: tuple[float, float] | None = None
        best_rank: tuple[int, int, float] = (9, 9, float("inf"))
        for ddx, ddy in cands:
            nb = base_bb.moved(ddx, ddy)
            arr_bad = 0 if _clears_arrows(nb, pad=arrow_pad) else 1
            box_bad = 0 if _clears_other_boxes(nb, idx, pad=0.2) else 1
            rank = (arr_bad, box_bad, math.hypot(ddx, ddy))
            if rank < best_rank:
                best_rank = rank
                best_c = (ddx, ddy)
        return best_c if best_c is not None else cands[0]

    t_nodes: list[dict] = []
    for t_el in root.iter("t"):
        if _is_inside_node(t_el):
            continue
        bb = _measure_t_bbox(t_el)
        if bb is None:
            continue
        # 区分高优先级锚定文本（环心标题、环上节点核心、2D 片段下方紧邻标题）与可微推次级标注
        is_center = any(math.hypot(bb.cx - ccx, bb.cy - ccy) < 0.45 * ccr for (ccx, ccy), ccr in zip(cycle_centers, cycle_radii))
        is_ring_node = any(abs(math.hypot(bb.cx - ccx, bb.cy - ccy) - ccr) < 12.0 for (ccx, ccy), ccr in zip(cycle_centers, cycle_radii))
        prio = 2 if is_center else (1 if is_ring_node else 0)
        t_nodes.append({"el": t_el, "bb": bb, "prio": prio})

    moved_any = False
    for _ in range(max_iters):
        step_moved = False
        # 1. <t> vs <t> 成对零重叠松弛（推动方向同步校验不压主弧/支路弧线）
        for i in range(len(t_nodes)):
            for j in range(i + 1, len(t_nodes)):
                a = t_nodes[i]
                b = t_nodes[j]
                ba: Rect = a["bb"]
                bb: Rect = b["bb"]
                ox = min(ba.right, bb.right) - max(ba.left, bb.left)
                oy = min(ba.bottom, bb.bottom) - max(ba.top, bb.top)
                if ox > 0.0 and oy > 0.0:
                    need_x = ox + min_gap
                    need_y = oy + min_gap
                    sgn_y = -1.0 if ba.cy <= bb.cy else 1.0
                    sgn_x = -1.0 if ba.cx <= bb.cx else 1.0
                    if need_y <= need_x * 1.15:
                        dx_v, dy_v = 0.0, sgn_y * need_y
                        alt_a = [(0.0, sgn_y * need_y), (sgn_x * need_x, 0.0), (0.0, -sgn_y * (ba.height + bb.height - oy + min_gap)), (-sgn_x * (ba.width + bb.width - ox + min_gap), 0.0)]
                        alt_b = [(0.0, -sgn_y * need_y), (-sgn_x * need_x, 0.0), (0.0, sgn_y * (ba.height + bb.height - oy + min_gap)), (sgn_x * (ba.width + bb.width - ox + min_gap), 0.0)]
                    else:
                        dx_v, dy_v = sgn_x * need_x, 0.0
                        alt_a = [(sgn_x * need_x, 0.0), (0.0, sgn_y * need_y), (-sgn_x * (ba.width + bb.width - ox + min_gap), 0.0), (0.0, -sgn_y * (ba.height + bb.height - oy + min_gap))]
                        alt_b = [(-sgn_x * need_x, 0.0), (0.0, -sgn_y * need_y), (sgn_x * (ba.width + bb.width - ox + min_gap), 0.0), (0.0, sgn_y * (ba.height + bb.height - oy + min_gap))]
                    if a["prio"] > b["prio"]:
                        sdx, sdy = _pick_arrow_safe_shift(j, bb, alt_b)
                        _shift_t(b["el"], sdx, sdy)
                        b["bb"] = bb.moved(sdx, sdy)
                    elif b["prio"] > a["prio"]:
                        sdx, sdy = _pick_arrow_safe_shift(i, ba, alt_a)
                        _shift_t(a["el"], sdx, sdy)
                        a["bb"] = ba.moved(sdx, sdy)
                    else:
                        na_half = ba.moved(0.5 * dx_v, 0.5 * dy_v)
                        nb_half = bb.moved(-0.5 * dx_v, -0.5 * dy_v)
                        if _clears_arrows(na_half) and _clears_arrows(nb_half):
                            _shift_t(a["el"], 0.5 * dx_v, 0.5 * dy_v)
                            _shift_t(b["el"], -0.5 * dx_v, -0.5 * dy_v)
                            a["bb"] = na_half
                            b["bb"] = nb_half
                        elif _clears_arrows(bb.moved(-dx_v, -dy_v)):
                            _shift_t(b["el"], -dx_v, -dy_v)
                            b["bb"] = bb.moved(-dx_v, -dy_v)
                        elif _clears_arrows(ba.moved(dx_v, dy_v)):
                            _shift_t(a["el"], dx_v, dy_v)
                            a["bb"] = ba.moved(dx_v, dy_v)
                        else:
                            sdx, sdy = _pick_arrow_safe_shift(j, bb, alt_b)
                            _shift_t(b["el"], sdx, sdy)
                            b["bb"] = bb.moved(sdx, sdy)
                    step_moved = True
                    moved_any = True

        # 2. <t> vs <fragment> 防碰撞推离（严禁把标签推到主弧或支路弧线上）
        for idx_a, a in enumerate(t_nodes):
            ba = a["bb"]
            for fb in frag_boxes:
                ox = min(ba.right, fb.right) - max(ba.left, fb.left)
                oy = min(ba.bottom, fb.bottom) - max(ba.top, fb.top)
                if ox > 0.0 and oy > 0.0:
                    need_x = ox + min_gap
                    need_y = oy + min_gap
                    sgn_y = -1.0 if ba.cy <= fb.cy else 1.0
                    sgn_x = -1.0 if ba.cx <= fb.cx else 1.0
                    opp_y = -sgn_y * (ba.height + fb.height - oy + min_gap)
                    opp_x = -sgn_x * (ba.width + fb.width - ox + min_gap)
                    cands_f = (
                        [(0.0, sgn_y * need_y), (sgn_x * need_x, 0.0), (0.0, opp_y), (opp_x, 0.0)]
                        if need_y <= need_x
                        else [(sgn_x * need_x, 0.0), (0.0, sgn_y * need_y), (opp_x, 0.0), (0.0, opp_y)]
                    )
                    sdx, sdy = _pick_arrow_safe_shift(idx_a, ba, cands_f)
                    _shift_t(a["el"], sdx, sdy)
                    ba = ba.moved(sdx, sdy)
                    a["bb"] = ba
                    step_moved = True
                    moved_any = True

        # 3. 弧线压线自救：若任意可移动次级标注仍压在主弧/支路弧/桥接箭头上，沿多方向寻优脱线
        if arrow_polylines:
            for idx_a, a in enumerate(t_nodes):
                if a["prio"] > 0:
                    continue
                ba = a["bb"]
                if _clears_arrows(ba, pad=1.8):
                    continue
                best_escape: tuple[float, float] | None = None
                for req_arr_pad, req_box_pad in ((2.5, min_gap), (1.8, 0.4)):
                    best_d = float("inf")
                    for step_r in (2.5, 5.0, 8.0, 12.0, 16.0, 22.0, 28.0, 36.0):
                        for k_dir in range(16):
                            ang_d = k_dir * (2.0 * math.pi / 16.0)
                            ddx = step_r * math.cos(ang_d)
                            ddy = step_r * math.sin(ang_d)
                            cand_bb = ba.moved(ddx, ddy)
                            if _clears_arrows(cand_bb, pad=req_arr_pad) and _clears_other_boxes(cand_bb, idx_a, pad=req_box_pad):
                                if step_r < best_d:
                                    best_d = step_r
                                    best_escape = (ddx, ddy)
                        if best_escape is not None:
                            break
                    if best_escape is not None:
                        break
                if best_escape is not None:
                    _shift_t(a["el"], best_escape[0], best_escape[1])
                    a["bb"] = ba.moved(best_escape[0], best_escape[1])
                    step_moved = True
                    moved_any = True

        if not step_moved:
            break

    # 汇总全组精确外框并在必要时保护左/上边界 >= MARGIN / origin_y
    all_boxes: list[Rect] = [item["bb"] for item in t_nodes] + list(frag_boxes)
    for ar in root.iter("arrow"):
        abb = _parse_f(ar.get("BoundingBox"), 4)
        if abb is not None:
            all_boxes.append(Rect(min(abb[0], abb[2]), min(abb[1], abb[3]), max(abb[0], abb[2]), max(abb[1], abb[3])))

    if not all_boxes:
        gbb = _parse_f(root.get("BoundingBox"), 4) or [MARGIN, origin_y, MARGIN + 100.0, origin_y + 100.0]
        return group_xml, Rect(gbb[0], gbb[1], gbb[2], gbb[3])

    union_r = all_boxes[0]
    for b in all_boxes[1:]:
        union_r = union_r.union(b)

    shift_x = max(0.0, MARGIN - union_r.left)
    shift_y = max(0.0, origin_y - union_r.top)
    if shift_x > 1e-3 or shift_y > 1e-3:
        for el in root.iter():
            for attr in ("p", "Head3D", "Tail3D", "Center3D", "MajorAxisEnd3D", "MinorAxisEnd3D"):
                v = _parse_f(el.get(attr), 2)
                if v is not None:
                    rest = (el.get(attr) or "").split()[2:]
                    tail = (" " + " ".join(rest)) if rest else ""
                    el.set(attr, f"{_fmt(v[0] + shift_x)} {_fmt(v[1] + shift_y)}{tail}")
            bb_v = _parse_f(el.get("BoundingBox"), 4)
            if bb_v is not None:
                el.set(
                    "BoundingBox",
                    f"{_fmt(bb_v[0] + shift_x)} {_fmt(bb_v[1] + shift_y)} {_fmt(bb_v[2] + shift_x)} {_fmt(bb_v[3] + shift_y)}",
                )
        union_r = union_r.moved(shift_x, shift_y)
        moved_any = True

    if moved_any:
        root.set(
            "BoundingBox",
            f"{_fmt(union_r.left)} {_fmt(union_r.top)} {_fmt(union_r.right)} {_fmt(union_r.bottom)}",
        )
        return ET.tostring(root, encoding="unicode"), union_r

    gbb = _parse_f(root.get("BoundingBox"), 4)
    if gbb is not None:
        final_r = Rect(
            min(gbb[0], union_r.left),
            min(gbb[1], union_r.top),
            max(gbb[2], union_r.right),
            max(gbb[3], union_r.bottom),
        )
        return group_xml, final_r
    return group_xml, union_r


def _sanitize_orphan_plus(
    group_xml: str,
    preset: StylePreset,
    fallback_rect: Rect,
) -> tuple[str, Rect]:
    """最终孤立 '+' 净化器：任何严格等于 '+' 的独立 <t> 若左右两侧 [1, 45] pt、同水平带 |dy| <= 18 pt 内
    不同时存在可见 <fragment>/<t>，或与其他 <t> 发生重叠且无法安全居中重锚，则立即剥离。"""
    root = ET.fromstring(group_xml)
    parent_map = {ch: par for par in root.iter() for ch in par}
    default_font = preset.caption_font or preset.font_name or "Arial"
    font_map = {
        str(FONT_ID): default_font,
        str(GREEK_FONT_ID): GREEK_FONT_NAME,
        str(CJK_FONT_ID): CJK_FONT_NAME,
    }

    def _parse_f(raw: str | None, cnt: int) -> list[float] | None:
        if not raw:
            return None
        parts_s = raw.split()
        if len(parts_s) < cnt:
            return None
        try:
            return [float(parts_s[k]) for k in range(cnt)]
        except ValueError:
            return None

    def _is_inside_node(el: ET.Element) -> bool:
        cur = parent_map.get(el)
        while cur is not None:
            if cur.tag in ("n", "objecttag"):
                return True
            cur = parent_map.get(cur)
        return False

    def _measure_t_bbox(t_el: ET.Element) -> Rect | None:
        raw_txt = "".join(t_el.itertext())
        if not raw_txt.strip():
            return None
        tp = _parse_f(t_el.get("p"), 2)
        if tp is None:
            return None
        s_els = t_el.findall("s")
        max_fs = 0.0
        run_specs: list[tuple] = []
        for s in s_els:
            stxt = s.text or ""
            if not stxt:
                continue
            try:
                sz = float(s.get("size") or 10.0)
            except ValueError:
                sz = 10.0
            try:
                face = int(s.get("face") or "0")
            except ValueError:
                face = 0
            max_fs = max(max_fs, sz)
            fname = font_map.get(str(s.get("font") or ""), default_font)
            run_specs.append((stxt, face, fname, sz))
        eff_fs = max_fs if max_fs > 0.0 else 10.0
        w, _ = measure_runs(run_specs, default_font=default_font, font_size=eff_fs) if run_specs else (8.0, eff_fs)
        w = max(2.0, w)
        n_lines = max(1, raw_txt.count("\n") + 1)
        just = (t_el.get("Justification") or "Center").strip()
        l, t_y, r, b_y = text_bbox_from_baseline(tp[0], tp[1], w, eff_fs, justification=just, n_lines=n_lines)
        return Rect(l, t_y, r, b_y)

    frag_boxes: list[Rect] = []
    for frag in root.iter("fragment"):
        pts = [p for n in frag.findall("n") if (p := _parse_f(n.get("p"), 2)) is not None]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            frag_boxes.append(Rect(min(xs) - 2.0, min(ys) - 2.0, max(xs) + 2.0, max(ys) + 2.0))
        else:
            fbb = _parse_f(frag.get("BoundingBox"), 4)
            if fbb is not None:
                frag_boxes.append(Rect(min(fbb[0], fbb[2]), min(fbb[1], fbb[3]), max(fbb[0], fbb[2]), max(fbb[1], fbb[3])))

    t_items: list[tuple[ET.Element, str, Rect]] = []
    for t_el in root.iter("t"):
        if _is_inside_node(t_el):
            continue
        bb = _measure_t_bbox(t_el)
        if bb is None:
            continue
        t_items.append((t_el, "".join(t_el.itertext()).strip(), bb))

    plus_items = [(el, bb) for el, txt, bb in t_items if txt == "+"]
    if not plus_items:
        return group_xml, fallback_rect

    other_t_boxes = [bb for _, txt, bb in t_items if txt != "+"]
    visible_boxes = other_t_boxes + frag_boxes

    def _strict_overlap(a: Rect, b: Rect) -> bool:
        return (min(a.right, b.right) - max(a.left, b.left) > 0.0) and (
            min(a.bottom, b.bottom) - max(a.top, b.top) > 0.0
        )

    modified = False
    for p_el, pb in plus_items:
        band_boxes = [b for b in visible_boxes if abs(b.cy - pb.cy) <= 18.0]
        overlaps_t = any(_strict_overlap(pb, ob) for ob in other_t_boxes)
        left_ok = [b for b in band_boxes if 1.0 <= (pb.left - b.right) <= 45.0]
        right_ok = [b for b in band_boxes if 1.0 <= (b.left - pb.right) <= 45.0]

        if not overlaps_t and left_ok and right_ok:
            continue

        # 尝试在左右近邻之间居中重锚；若无法同时满足 [1, 45] pt 间隔与零重叠，则判定为孤立 '+' 并剥离
        reanchored = False
        cand_left = [b for b in band_boxes if 0.0 <= (pb.cx - b.right) <= 45.0]
        cand_right = [b for b in band_boxes if 0.0 <= (b.left - pb.cx) <= 45.0]
        if cand_left and cand_right:
            nearest_l = min(cand_left, key=lambda b: pb.cx - b.right)
            nearest_r = min(cand_right, key=lambda b: b.left - pb.cx)
            mid_x = 0.5 * (nearest_l.right + nearest_r.left)
            ddx = mid_x - pb.cx
            cand_pb = pb.moved(ddx, 0.0)
            if (
                1.0 <= (cand_pb.left - nearest_l.right) <= 45.0
                and 1.0 <= (nearest_r.left - cand_pb.right) <= 45.0
                and not any(_strict_overlap(cand_pb, ob) for ob in other_t_boxes)
                and not any(_strict_overlap(cand_pb, fb) for fb in frag_boxes)
            ):
                tp = _parse_f(p_el.get("p"), 2)
                if tp is not None:
                    p_el.set("p", f"{_fmt(tp[0] + ddx)} {_fmt(tp[1])}")
                pbb = _parse_f(p_el.get("BoundingBox"), 4)
                if pbb is not None:
                    p_el.set(
                        "BoundingBox",
                        f"{_fmt(pbb[0] + ddx)} {_fmt(pbb[1])} {_fmt(pbb[2] + ddx)} {_fmt(pbb[3])}",
                    )
                reanchored = True
                modified = True

        if not reanchored:
            par = parent_map.get(p_el)
            if par is not None:
                par.remove(p_el)
                modified = True

    if not modified:
        return group_xml, fallback_rect

    all_boxes: list[Rect] = list(frag_boxes)
    for t_el in root.iter("t"):
        if not _is_inside_node(t_el):
            bb = _measure_t_bbox(t_el)
            if bb is not None:
                all_boxes.append(bb)
    for ar in root.iter("arrow"):
        abb = _parse_f(ar.get("BoundingBox"), 4)
        if abb is not None:
            all_boxes.append(Rect(min(abb[0], abb[2]), min(abb[1], abb[3]), max(abb[0], abb[2]), max(abb[1], abb[3])))
    if all_boxes:
        union_r = all_boxes[0]
        for b in all_boxes[1:]:
            union_r = union_r.union(b)
        root.set(
            "BoundingBox",
            f"{_fmt(union_r.left)} {_fmt(union_r.top)} {_fmt(union_r.right)} {_fmt(union_r.bottom)}",
        )
        return ET.tostring(root, encoding="unicode"), union_r
    return ET.tostring(root, encoding="unicode"), fallback_rect


# ------------------------------------------------------------ 公开主入口

def plan_catalytic_cycle(
    scheme: CatalyticCycleScheme,
    *,
    page_w: float = 540.0,
    page_h: float = 720.0,
    origin_y: float = MARGIN,
    style: str | StylePreset | None = None,
    font_size: float = 10.0,
    native_labels: bool = True,
    color_cycles: bool | None = None,
) -> CycleLayoutResult:
    """规划单/双催化循环几何排版并生成单顶层 <group>（含 ChemChat_Mech=cycle_block）的完整 CDXML。"""
    preset = style if isinstance(style, StylePreset) else get_style(style)
    use_color_cycles = bool(scheme.color_cycles if color_cycles is None else color_cycles)
    bl = float(preset.bond_length or 14.4)
    # 硬字号底线：当 preset.label_size >= 9.0（ACS 10pt / Wiley 12pt / ASC 10pt）时，
    # 物种标签严格 >= 9.0 pt、次级步骤标签严格 >= 8.0 pt（绝不在双循环溢出中跌至 6.5/7.0 pt）
    if preset.label_size >= 9.0:
        species_font_floor = 9.0
        secondary_font_floor = 8.0
    else:
        species_font_floor = max(6.0, preset.label_size)
        secondary_font_floor = max(6.0, preset.label_size)

    fs = min(font_size, 9.0) if (scheme.is_dual and font_size >= 10.0) else font_size
    if preset.label_size >= 9.0:
        fs = max(species_font_floor, fs)
    cfs = max(secondary_font_floor, fs - 1.0)
    warnings: list[str] = []

    pc = preset.publisher_constraints or {}
    nom_scale = max(0.3, float(pc.get("nominal_scale", 0.75)))
    sc_pt = float(pc.get("single_col_pt", 240.0))
    single_col_target_w = max(sc_pt / nom_scale, 340.0 * (bl / 14.4))

    if scheme.is_dual:
        if len(scheme.cycles) != 2:
            raise ValueError(f"双催化循环仅支持 2 个子环，当前收到 {len(scheme.cycles)} 个")
        work_bridges = _normalize_dual_bridges_for_layout(scheme.cycles, scheme.bridges)
        t0_left = _choose_dual_loop_start_angle(scheme.cycles[0], 0, work_bridges)
        # 计算左环桥接锚点的垂直方位 sin，供右环在需要旋转时对齐同一垂直半球
        left_target_y_sin: float | None = None
        if work_bridges:
            n_l0 = len(scheme.cycles[0].nodes)
            s_dir_0 = 1.0 if normalize_cycle_direction(scheme.cycles[0].direction) == "cw" else -1.0
            step_0 = (2.0 * math.pi / n_l0) if n_l0 > 0 else 0.0
            l0_sins: list[float] = []
            for br_i in work_bridges:
                if br_i.from_cycle == 0:
                    if br_i.from_edge is not None:
                        l0_sins.append(math.sin(t0_left + s_dir_0 * step_0 * (br_i.from_edge + 0.5)))
                    elif br_i.from_node is not None:
                        l0_sins.append(math.sin(t0_left + s_dir_0 * step_0 * br_i.from_node))
                if br_i.to_cycle == 0:
                    if br_i.to_edge is not None:
                        l0_sins.append(math.sin(t0_left + s_dir_0 * step_0 * (br_i.to_edge + 0.5)))
                    elif br_i.to_node is not None:
                        l0_sins.append(math.sin(t0_left + s_dir_0 * step_0 * br_i.to_node))
            if l0_sins:
                left_target_y_sin = sum(l0_sins) / len(l0_sins)
        t0_right = _choose_dual_loop_start_angle(
            scheme.cycles[1], 1, work_bridges, target_y_sin=left_target_y_sin
        )
        start_angs = [t0_left, t0_right]
        coupled_edges_by_loop: list[set[int]] = [set(), set()]
        redundant_labels_by_loop: list[dict[int, set[str]]] = [{}, {}]
        forbidden_bridge_y_signs_by_loop: list[set[int]] = [set(), set()]
        loop_node_keys: set[str] = set()
        for cyc in scheme.cycles:
            for nd in cyc.nodes:
                for raw_n in (nd.unit.name, nd.unit.query, nd.outer_label):
                    k = _norm_species_key(raw_n)
                    if k:
                        loop_node_keys.add(k)
        for br in work_bridges:
            _, _, eff_lbl, cmode = _bridge_effective_spec(br, loop_node_keys)
            bk = _norm_species_key(eff_lbl)
            ck = _canonical_coupling_label(eff_lbl)
            for cyc_idx, edge_idx, node_idx in (
                (br.from_cycle, br.from_edge, br.from_node),
                (br.to_cycle, br.to_edge, br.to_node),
            ):
                if not (0 <= cyc_idx < 2):
                    continue
                cyc_spec = scheme.cycles[cyc_idx]
                n_l = len(cyc_spec.nodes)
                s_dir_l = 1.0 if normalize_cycle_direction(cyc_spec.direction) == "cw" else -1.0
                step_l = (2.0 * math.pi / n_l) if n_l > 0 else 0.0
                if edge_idx is not None and 0 <= edge_idx < n_l:
                    coupled_edges_by_loop[cyc_idx].add(edge_idx)
                    if bk:
                        redundant_labels_by_loop[cyc_idx].setdefault(edge_idx, set()).add(bk)
                    if ck:
                        redundant_labels_by_loop[cyc_idx].setdefault(edge_idx, set()).add(ck)
                    if cmode == "group_exchange":
                        redundant_labels_by_loop[cyc_idx].setdefault(edge_idx, set()).add("transmetallation")
                    mid_ang = start_angs[cyc_idx] + s_dir_l * step_l * (edge_idx + 0.5)
                    sy_val = math.sin(mid_ang)
                    if sy_val < -0.15:
                        forbidden_bridge_y_signs_by_loop[cyc_idx].add(-1)
                    elif sy_val > 0.15:
                        forbidden_bridge_y_signs_by_loop[cyc_idx].add(1)
                elif node_idx is not None and 0 <= node_idx < n_l:
                    node_ang = start_angs[cyc_idx] + s_dir_l * step_l * node_idx
                    sy_val = math.sin(node_ang)
                    if sy_val < -0.15:
                        forbidden_bridge_y_signs_by_loop[cyc_idx].add(-1)
                    elif sy_val > 0.15:
                        forbidden_bridge_y_signs_by_loop[cyc_idx].add(1)
                if cmode == "group_exchange" and n_l > 0:
                    facing_l = 1.0 if cyc_idx == 0 else -1.0
                    for e_i in range(n_l):
                        m_ang = start_angs[cyc_idx] + s_dir_l * step_l * (e_i + 0.5)
                        if math.cos(m_ang) * facing_l > 0.20:
                            redundant_labels_by_loop[cyc_idx].setdefault(e_i, set()).add("transmetallation")
                            if ck:
                                redundant_labels_by_loop[cyc_idx].setdefault(e_i, set()).add(ck)

        def _solve_dual_pass(fs_try: float, cfs_try: float, *, tight: bool, squeeze: bool = False):
            sls = [
                _solve_single_loop(
                    scheme.cycles[0],
                    min_nodes=2,
                    fs=fs_try,
                    cfs=cfs_try,
                    bond_length=bl,
                    forbidden_x_dir=1.0,
                    forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[0],
                    compact_dual=True,
                    tight_dual=tight,
                    squeeze_branches=squeeze,
                    start_angle_rad=start_angs[0],
                    coupled_edges=coupled_edges_by_loop[0],
                    redundant_edge_labels=redundant_labels_by_loop[0],
                ),
                _solve_single_loop(
                    scheme.cycles[1],
                    min_nodes=2,
                    fs=fs_try,
                    cfs=cfs_try,
                    bond_length=bl,
                    forbidden_x_dir=-1.0,
                    forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[1],
                    compact_dual=True,
                    tight_dual=tight,
                    squeeze_branches=squeeze,
                    start_angle_rad=start_angs[1],
                    coupled_edges=coupled_edges_by_loop[1],
                    redundant_edge_labels=redundant_labels_by_loop[1],
                ),
            ]

            n0, n1 = len(scheme.cycles[0].nodes), len(scheme.cycles[1].nodes)
            r0, r1 = sls[0].radius, sls[1].radius
            if n0 == 2 and n1 >= 3 and r0 > r1:
                sls[1] = _solve_single_loop(
                    scheme.cycles[1],
                    min_nodes=2,
                    fs=fs_try,
                    cfs=cfs_try,
                    bond_length=bl,
                    forbidden_x_dir=-1.0,
                    forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[1],
                    compact_dual=True,
                    tight_dual=tight,
                    squeeze_branches=squeeze,
                    start_angle_rad=start_angs[1],
                    r_floor_override=r0,
                    coupled_edges=coupled_edges_by_loop[1],
                    redundant_edge_labels=redundant_labels_by_loop[1],
                )
            elif n1 == 2 and n0 >= 3 and r1 > r0:
                sls[0] = _solve_single_loop(
                    scheme.cycles[0],
                    min_nodes=2,
                    fs=fs_try,
                    cfs=cfs_try,
                    bond_length=bl,
                    forbidden_x_dir=1.0,
                    forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[0],
                    compact_dual=True,
                    tight_dual=tight,
                    squeeze_branches=squeeze,
                    start_angle_rad=start_angs[0],
                    r_floor_override=r1,
                    coupled_edges=coupled_edges_by_loop[0],
                    redundant_edge_labels=redundant_labels_by_loop[0],
                )
            elif n0 >= 3 and n1 >= 3:
                # 严格双环半径对称均衡（含 tight=True 模式与任意节点数差，保证 0.90 <= R0/R1 <= 1.08）
                eq_ratio = 0.93 if not tight else 0.926
                for _ in range(2):
                    cur_r0, cur_r1 = sls[0].radius, sls[1].radius
                    r_target_min = eq_ratio * max(cur_r0, cur_r1)
                    if cur_r0 < r_target_min - 1e-3:
                        sls[0] = _solve_single_loop(
                            scheme.cycles[0],
                            min_nodes=2,
                            fs=fs_try,
                            cfs=cfs_try,
                            bond_length=bl,
                            forbidden_x_dir=1.0,
                            forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[0],
                            compact_dual=True,
                            tight_dual=tight,
                            squeeze_branches=squeeze,
                            start_angle_rad=start_angs[0],
                            r_floor_override=r_target_min,
                            coupled_edges=coupled_edges_by_loop[0],
                            redundant_edge_labels=redundant_labels_by_loop[0],
                        )
                    elif cur_r1 < r_target_min - 1e-3:
                        sls[1] = _solve_single_loop(
                            scheme.cycles[1],
                            min_nodes=2,
                            fs=fs_try,
                            cfs=cfs_try,
                            bond_length=bl,
                            forbidden_x_dir=-1.0,
                            forbidden_bridge_y_signs=forbidden_bridge_y_signs_by_loop[1],
                            compact_dual=True,
                            tight_dual=tight,
                            squeeze_branches=squeeze,
                            start_angle_rad=start_angs[1],
                            r_floor_override=r_target_min,
                            coupled_edges=coupled_edges_by_loop[1],
                            redundant_edge_labels=redundant_labels_by_loop[1],
                        )
                    else:
                        break

            bridge_channel = max(36.0 if tight else 46.0, 0.35 * bl)
            arc_gap_floor = 0.0
            has_ge_only = bool(work_bridges)
            any_center_box = False
            for br in work_bridges:
                eff_units, has_center_box, eff_label, cmode = _bridge_effective_spec(br, loop_node_keys)
                txt_w = text_width(eff_label, cfs_try) if eff_label else 0.0
                dedup_br_reags = dedupe_cycle_reagents(eff_label, br.reagents)
                reag_w = max((text_width(_normalize_cycle_text(r), cfs_try) for r in dedup_br_reags if r), default=0.0)
                max_txt = max(txt_w, reag_w)
                sp_w = 0.0
                if eff_units:
                    sp_w, _, _ = _units_row_size(eff_units, fs_try, cfs_try)
                elif has_center_box and eff_label:
                    sp_w = max(38.0, text_width(eff_label, fs_try) + 10.0)

                if has_center_box:
                    any_center_box = True
                    has_ge_only = False
                    need = sp_w + 2.0 * max(26.0, 0.5 * max_txt + 12.0) + 16.0
                    bridge_channel = max(bridge_channel, need)
                elif cmode == "group_exchange":
                    clean_el = _clean_cycle_meta_label(eff_label) if eff_label else ""
                    wrapped_el = _wrap_cycle_text(clean_el, cfs_try, 60.0) if clean_el else []
                    el_w = max((text_width(ln, cfs_try) for ln in wrapped_el), default=0.0)
                    bridge_text_w = max(el_w, reag_w)
                    arc_gap_floor = max(arc_gap_floor, max(68.0, bridge_text_w + 32.0))
                    if not tight:
                        bridge_channel = max(bridge_channel, max(54.0, bridge_text_w + 24.0))
                    else:
                        bridge_channel = min(bridge_channel, 24.0)
                else:
                    has_ge_only = False
                    need = max(36.0 if tight else 48.0, max_txt + (14.0 if tight else 20.0))
                    bridge_channel = max(bridge_channel, need)
                    if tight:
                        arc_gap_floor = max(arc_gap_floor, need + 16.0)

            if len(work_bridges) >= 2:
                bridge_channel += 4.0 if tight else 8.0

            min_cross_clear = max(0.35 * bl, 14.0)
            if tight and not any_center_box and len(work_bridges) <= 1:
                if has_ge_only or squeeze:
                    bounds_gap = min_cross_clear
                else:
                    # sep_arcs 已为中央单桥预留 arc_gap_floor；bounds_gap 仅保障两环外延支路间留白，避免非同高支路过度推宽整图
                    bounds_gap = max(min_cross_clear, min(bridge_channel, 24.0))
            else:
                bounds_gap = max(min_cross_clear, bridge_channel)
            sep_bounds = sls[0].local_bounds.right - sls[1].local_bounds.left + bounds_gap
            sep_arcs = (sls[0].radius + sls[1].radius + arc_gap_floor) if arc_gap_floor > 0.0 else 0.0
            sep = max(sep_bounds, sep_arcs)
            offs = [(0.0, 0.0), (sep, 0.0)]
            ch_l = sls[0].local_bounds.right
            ch_r = sls[1].local_bounds.left + sep

            bps = _plan_dual_bridges(
                work_bridges,
                sls,
                offs,
                ch_l,
                ch_r,
                fs_try,
                cfs_try,
                loop_node_keys=loop_node_keys,
            )

            rects: list[Rect] = []
            for sl, (lox, loy) in zip(sls, offs):
                rects.extend(r.moved(lox, loy) for r in sl.all_rects)
            for bp in bps:
                rects.extend(bp["boxes"])
            return sls, offs, bps, rects

        solved_loops, offsets, bridge_plans, all_rects = _solve_dual_pass(fs, cfs, tight=False)
        pass_w = max(r.right for r in all_rects) - min(r.left for r in all_rects)
        pass_h = max(r.bottom for r in all_rects) - min(r.top for r in all_rects)
        usable_w = max(120.0, page_w - 2.0 * MARGIN)
        usable_h = max(120.0, page_h - 2.0 * MARGIN)
        title_h_0 = (fs + 18.0) if scheme.title else 0.0
        if pass_w > usable_w or (pass_h + title_h_0) > usable_h:
            # 严格执行出版字号硬底线（物种 >= species_font_floor，次级 >= secondary_font_floor），绝不跌至 6.5/7.0 pt
            raw_tiers = [
                (fs, cfs, False),
                (max(species_font_floor, min(fs, 9.0)), max(secondary_font_floor, min(cfs, 8.0)), False),
                (fs, cfs, True),
                (max(species_font_floor, min(fs, 9.0)), max(secondary_font_floor, min(cfs, 8.0)), True),
            ]
            tiers: list[tuple[float, float, bool]] = []
            for t in raw_tiers:
                key = (round(t[0], 2), round(t[1], 2), t[2])
                if all((round(x[0], 2), round(x[1], 2), x[2]) != key for x in tiers):
                    tiers.append(t)

            tight_candidates: list[tuple[float, float, float, float, list[_SolvedLoop], list[tuple[float, float]], list[dict], list[Rect]]] = []
            for fs_try, cfs_try, sq_try in tiers:
                t_sls, t_offs, t_bps, t_rects = _solve_dual_pass(fs_try, cfs_try, tight=True, squeeze=sq_try)
                t_w = max(r.right for r in t_rects) - min(r.left for r in t_rects)
                t_h = max(r.bottom for r in t_rects) - min(r.top for r in t_rects)
                t_title_h = (fs_try + 18.0) if scheme.title else 0.0
                tight_candidates.append((fs_try, cfs_try, t_w, t_h + t_title_h, t_sls, t_offs, t_bps, t_rects))
                if t_w <= usable_w and (t_h + t_title_h) <= usable_h:
                    fs, cfs = fs_try, cfs_try
                    solved_loops, offsets, bridge_plans, all_rects = t_sls, t_offs, t_bps, t_rects
                    pass_w, pass_h = t_w, t_h
                    break
            else:
                best_cand = min(tight_candidates, key=lambda c: (c[2], c[3]))
                fs, cfs = best_cand[0], best_cand[1]
                solved_loops, offsets, bridge_plans, all_rects = best_cand[4], best_cand[5], best_cand[6], best_cand[7]
                pass_w, pass_h = best_cand[2], best_cand[3]

        for sl in solved_loops:
            warnings.extend(sl.warnings)
    else:
        loops = _iter_scheme_loops(scheme)
        use_compact_single = bool(
            len(loops[0].nodes) <= 5
            and AESTHETIC_DEFAULTS.get("prefer_single_col_for_compact", True)
        )
        sl_main = _solve_single_loop(
            loops[0],
            min_nodes=3,
            fs=fs,
            cfs=cfs,
            bond_length=bl,
            forbidden_x_dir=0.0,
            compact_single=use_compact_single,
        )
        solved_loops = [sl_main]
        warnings.extend(sl_main.warnings)
        offsets = [(0.0, 0.0)]
        bridge_plans = []
        all_rects = list(sl_main.all_rects)

    clean_title = _clean_cycle_meta_label(scheme.title) if scheme.title else ""
    title_offset = (fs + 18.0) if clean_title else 0.0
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

    full_rect = Rect(min_x + dx, origin_y, max_x + dx, max_y + dy)
    ids = itertools.count(400)
    top_group_id = next(ids)
    parts: list[str] = [
        f'<group id="{top_group_id}" '
        f'BoundingBox="{_fmt(full_rect.left)} {_fmt(full_rect.top)} {_fmt(full_rect.right)} {_fmt(full_rect.bottom)}">',
        f'<objecttag id="{next(ids)}" TagType="String" Visible="no" Persistent="yes" Name="{MECH_TAG_NAME}" Value="cycle_block"/>',
    ]
    drawn_units: list[Unit] = []

    if clean_title:
        title_cx = (min_x + max_x) / 2.0 + dx
        title_y = origin_y + fs + 4.0
        parts.append(
            _cycle_text_el(
                next(ids),
                title_cx,
                title_y,
                _normalize_cycle_text(clean_title),
                fs + 3.0,
                ids,
                bold=True,
            )
        )

    all_node_angles: list[float] = []
    all_node_boxes: list[Rect] = []
    all_arc_spans: list[tuple[float, float]] = []
    cycle_centers: list[tuple[float, float]] = []
    cycle_radii: list[float] = []
    cycle_bounds: list[Rect] = []
    all_off_cycle_boxes: list[Rect] = []

    # 默认严格黑白单色出版（standard_8、零彩色属性）；仅当显式启用 color_cycles=True 且为双循环时，
    # 才启用 Okabe–Ito 色盲安全调色板（Cycle 0 = Blue #0072B2 color="5", Cycle 1 = Vermilion #D55E00 color="4"）。
    dual_accent_colors = ("5", "4") if (scheme.is_dual and use_color_cycles) else ()

    for loop_idx, (sl, (lox, loy)) in enumerate(zip(solved_loops, offsets)):
        cx, cy = lox + dx, loy + dy
        loop_col = dual_accent_colors[loop_idx] if loop_idx < len(dual_accent_colors) else None
        nboxes, oc_boxes = _emit_solved_loop(
            sl, cx, cy, fs, cfs, ids, native_labels, parts, drawn_units, accent_color=loop_col
        )
        all_node_angles.extend(sl.angles)
        all_node_boxes.extend(nboxes)
        all_arc_spans.extend(sl.arc_spans)
        cycle_centers.append((cx, cy))
        cycle_radii.append(sl.radius)
        cycle_bounds.append(sl.local_bounds.moved(cx, cy))
        all_off_cycle_boxes.extend(oc_boxes)

    bridge_boxes = _emit_dual_bridges(
        bridge_plans, dx, dy, fs, cfs, ids, native_labels, parts, drawn_units
    )

    parts.append("</group>")
    group_xml = "".join(parts)

    # 全局成对 AABB 真实字体防碰撞松弛（保证 0.0 pt² 文本重叠）
    group_xml, full_rect = _relax_cycle_text_overlaps(
        group_xml, preset, cycle_centers, cycle_radii, origin_y=origin_y
    )

    # 最终孤立 '+' 净化器（剥离任何非双侧物种居中的幽灵 '+'）
    group_xml, full_rect = _sanitize_orphan_plus(group_xml, preset, full_rect)

    # 始终保持原生 BondLength（fit_scale=1.0），严禁后置缩放 <fragment> 键长以防 ChemDraw 23.1.1 回弹放大
    applied_fit_scale = 1.0

    if full_rect.width <= page_w - 2.0 * MARGIN + 0.5 and full_rect.right <= page_w - MARGIN + 0.5:
        width_pages = 1
    else:
        need_w = max(full_rect.right + MARGIN, page_w)
        width_pages = max(1, math.ceil((need_w - 0.5) / max(1.0, page_w)))
    doc_page_w = width_pages * page_w

    need_h = max(full_rect.bottom + MARGIN, page_h)
    height_pages = max(1, math.ceil((need_h - 0.5) / max(1.0, page_h)))
    doc_page_h = height_pages * page_h

    full_cdxml = wrap_cdxml_document(
        group_xml,
        preset,
        doc_page_w,
        doc_page_h,
        width_pages=width_pages,
        height_pages=height_pages,
        drawing_space="poster",
        palette_id=("okabe_ito_8" if (scheme.is_dual and use_color_cycles) else None),
    )

    if len(cycle_centers) == 1:
        main_center = cycle_centers[0]
        main_radius = cycle_radii[0]
    else:
        main_center = (
            0.5 * (cycle_centers[0][0] + cycle_centers[1][0]),
            0.5 * (cycle_centers[0][1] + cycle_centers[1][1]),
        )
        main_radius = max(cycle_radii)

    return CycleLayoutResult(
        cdxml=full_cdxml,
        rect=full_rect,
        center=main_center,
        radius=main_radius,
        node_angles=all_node_angles,
        node_boxes=all_node_boxes,
        arc_spans=all_arc_spans,
        drawn_units=drawn_units,
        warnings=warnings,
        cycle_centers=cycle_centers,
        cycle_radii=cycle_radii,
        cycle_bounds=cycle_bounds,
        bridge_boxes=bridge_boxes,
        off_cycle_boxes=all_off_cycle_boxes,
        fit_scale=applied_fit_scale,
    )
