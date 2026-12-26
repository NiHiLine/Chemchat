"""电子推动弯箭头端点解析、圆弧避障求解与对称均裂双鱼钩引擎（ISSUE-014）。"""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..chem2d import match_mechanism_endpoint
from ..geom.primitives import (
    arc_bbox as _prim_arc_bbox,
    point_to_segment_dist as _prim_point_to_seg_dist,
    segments_intersect as _prim_segments_intersect,
)
from ..ir import normalize_curved_arrow_head, normalize_curved_arrow_side
from ..model import Atom2D, Rect
from ..styles import StylePreset
from ..tidy import text_width
from .model import MechCurvedArrowEndpoint, MechCurvedArrowSpec
from .overlays import _box_exit_dist, _dist_to_rect, _formula_text_width
from .scene_items import _CurvedArrowSceneItem, _PlacedUnitGeom, _RichTextSceneItem


@dataclass
class _ResolvedCurvedEndpoint:
    kind: str  # "atom" | "bond"
    pt: tuple[float, float]
    label_box: Rect | None
    incident_atoms: set[tuple[int, int]]  # {(species_index, atom_idx), ...}
    bond_normal_hint: tuple[float, float] | None = None
    charge_center: tuple[float, float] | None = None
    bond_endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None
    bond_vis_endpoints: tuple[tuple[float, float], tuple[float, float]] | None = None
    atom_meta: tuple[int, int] | None = None  # (z, h) when kind == "atom"
    is_ho_left: bool = False


@dataclass
class _PlacedArcInfo:
    src_pt: tuple[float, float]
    dst_pt: tuple[float, float]
    normal: tuple[float, float]
    electrons: int
    samples: list[tuple[float, float]]


@dataclass
class _ArcCandidate:
    cx: float
    cy: float
    radius: float
    start_rad: float
    sweep_rad: float
    tail: tuple[float, float]
    head: tuple[float, float]
    mid: tuple[float, float]
    normal: tuple[float, float]
    bbox: Rect
    samples: list[tuple[float, float]]
    score: tuple[float, float]


def _seg_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    return _prim_segments_intersect(p1, p2, q1, q2)


def _point_to_seg_dist(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    return _prim_point_to_seg_dist(p, a, b)


def _arc_bbox(cx: float, cy: float, radius: float, start_rad: float, sweep_rad: float, pad: float) -> Rect:
    bb = _prim_arc_bbox((cx, cy), radius, start_rad, sweep_rad).expand(pad)
    return Rect(bb.left, bb.top, bb.right, bb.bottom)


def _build_circular_arc(
    p_tail: tuple[float, float],
    p_head: tuple[float, float],
    normal: tuple[float, float],
    sagitta: float,
    pad: float,
    *,
    n_samples: int = 15,
) -> tuple[float, float, float, float, float, tuple[float, float], Rect, list[tuple[float, float]]] | None:
    tx, ty = p_tail
    hx, hy = p_head
    dx, dy = hx - tx, hy - ty
    chord = math.hypot(dx, dy)
    if chord < 2.0:
        return None
    h = max(1.2, sagitta)
    # 以退让后的实际弦向量重算正交单位法线（保留原方向侧），确保 Head3D/Tail3D 严格共圆
    ux, uy = dx / chord, dy / chord
    nx, ny = -uy, ux
    if nx * normal[0] + ny * normal[1] < 0.0:
        nx, ny = -nx, -ny
    mx_ch, my_ch = (tx + hx) * 0.5, (ty + hy) * 0.5
    mid = (mx_ch + nx * h, my_ch + ny * h)

    radius = (chord * chord * 0.25 + h * h) / (2.0 * h)
    d_center = h - radius
    cx = mx_ch + nx * d_center
    cy = my_ch + ny * d_center

    a_t = math.atan2(ty - cy, tx - cx)
    a_m = math.atan2(mid[1] - cy, mid[0] - cx)
    a_h = math.atan2(hy - cy, hx - cx)
    two_pi = 2.0 * math.pi
    ccw_to_m = (a_m - a_t) % two_pi
    ccw_to_h = (a_h - a_t) % two_pi
    if ccw_to_m < ccw_to_h:
        sweep_rad = ccw_to_h
    else:
        sweep_rad = -(two_pi - ccw_to_h)
    if abs(sweep_rad) < 0.05:
        return None

    samples = [
        (
            cx + radius * math.cos(a_t + sweep_rad * (i / (n_samples + 1))),
            cy + radius * math.sin(a_t + sweep_rad * (i / (n_samples + 1))),
        )
        for i in range(1, n_samples + 1)
    ]
    bbox = _arc_bbox(cx, cy, radius, a_t, sweep_rad, pad)
    return (cx, cy, radius, a_t, sweep_rad, mid, bbox, samples)


def _visible_bond_trim(
    a: Atom2D,
    p: tuple[float, float],
    ux: float,
    uy: float,
    lbl_box: Rect | None,
    margin_w: float,
) -> float:
    """估算沿键方向 (ux, uy) 从原子中心裁切到可见键端点的距离（单元素原子对称裁切，多字符组按标签外框裁切）。"""
    if lbl_box is None:
        return 0.0
    custom_lbl = (getattr(a, "label", "") or "").strip()
    if a.h == 0 and not custom_lbl and not a.charge:
        ax_u = abs(ux)
        ay_u = abs(uy)
        cands: list[float] = []
        if ax_u > 1e-6:
            cands.append((0.5 * lbl_box.width) / ax_u)
        if ay_u > 1e-6:
            cands.append((0.5 * lbl_box.height) / ay_u)
        return (min(cands) if cands else 0.5 * lbl_box.width) + margin_w
    return _box_exit_dist(p[0], p[1], ux, uy, lbl_box, margin_w)


def _resolve_stage_endpoint(
    ep: MechCurvedArrowEndpoint,
    placed_units: list[_PlacedUnitGeom],
    *,
    margin_w: float = 1.6,
    fs: float = 10.0,
) -> _ResolvedCurvedEndpoint | None:
    """在当前阶段已落位单元集合中确定性解析弯箭头起止端点（键端点锚定可见键中点）。"""
    cands = [pu for pu in placed_units if not pu.is_placeholder and pu.mol.atoms]
    if ep.species_index is not None:
        cands = [pu for pu in cands if pu.species_index == ep.species_index]
    if not cands:
        return None

    # 1. 同分子内的键/原子/SMARTS/语义位点匹配
    for pu in cands:
        hit = match_mechanism_endpoint(
            pu.mol,
            kind=ep.kind,
            atom_map=ep.atom_map,
            bond_maps=ep.bond_maps,
            smarts=ep.smarts,
            smarts_index=ep.smarts_index,
            smarts_index2=ep.smarts_index2,
            site=ep.site,
            occurrence=ep.occurrence,
        )
        if hit is None:
            continue
        rkind, idxs = hit
        if rkind == "atom":
            ai = idxs[0]
            a = pu.mol.atoms[ai]
            lbl_b = pu.atom_label_boxes.get(ai)
            pt_x, pt_y = a.x, a.y
            is_ho_left = bool(ai in pu.ho_left_atoms and lbl_b is not None)
            if is_ho_left and lbl_b is not None:
                # 左侧 HO- 亲核试剂：O 在 H 右侧，弯箭头直接锚定到 O 中心（紧贴 O / −，绝不飘移到 '+' 上方）
                pt_x = lbl_b.left + _formula_text_width("H", fs) + 0.5 * _formula_text_width("O", fs)
            elif a.z == 6 and a.h > 0 and lbl_b is not None and lbl_b.width > 12.0:
                # 仅当显式标签为左对齐 CH3（C 在左、H3 在右）时锚定到左端 C；右对齐 H3C 的 C 已在 a.x 处
                if (a.x - lbl_b.left) <= (lbl_b.right - a.x):
                    pt_x = lbl_b.left + 3.8
            return _ResolvedCurvedEndpoint(
                kind="atom",
                pt=(pt_x, pt_y),
                label_box=lbl_b,
                incident_atoms={(pu.species_index, ai)},
                charge_center=pu.charge_sym_centers.get(ai),
                atom_meta=(a.z, a.h),
                is_ho_left=is_ho_left,
            )
        i1, i2 = idxs[0], idxs[1]
        a1, a2 = pu.mol.atoms[i1], pu.mol.atoms[i2]
        p1 = (a1.x, a1.y)
        p2 = (a2.x, a2.y)
        bx, by = p2[0] - p1[0], p2[1] - p1[1]
        bl = math.hypot(bx, by)
        if bl > 1e-4:
            ux, uy = bx / bl, by / bl
            t1 = _visible_bond_trim(a1, p1, ux, uy, pu.atom_label_boxes.get(i1), margin_w)
            t2 = _visible_bond_trim(a2, p2, -ux, -uy, pu.atom_label_boxes.get(i2), margin_w)
            if t1 + t2 > bl * 0.90 and (t1 + t2) > 1e-6:
                sc = (bl * 0.90) / (t1 + t2)
                t1 *= sc
                t2 *= sc
            p1_vis = (p1[0] + ux * t1, p1[1] + uy * t1)
            p2_vis = (p2[0] - ux * t2, p2[1] - uy * t2)
            mid_pt = (0.5 * (p1_vis[0] + p2_vis[0]), 0.5 * (p1_vis[1] + p2_vis[1]))
            bnorm = (by / bl, -bx / bl)
        else:
            p1_vis, p2_vis = p1, p2
            mid_pt = (0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1]))
            bnorm = None
        return _ResolvedCurvedEndpoint(
            kind="bond",
            pt=mid_pt,
            label_box=None,
            incident_atoms={(pu.species_index, i1), (pu.species_index, i2)},
            bond_normal_hint=bnorm,
            bond_endpoints=(p1, p2),
            bond_vis_endpoints=(p1_vis, p2_vis),
        )

    # 2. 跨片段 bond_maps（例如两个独立物种间的成键位点）
    if ep.bond_maps is not None and ep.species_index is None:
        m1, m2 = ep.bond_maps
        found: dict[int, tuple[_PlacedUnitGeom, int]] = {}
        for pu in cands:
            for ai, a in enumerate(pu.mol.atoms):
                if a.atom_map in (m1, m2) and a.atom_map not in found:
                    found[a.atom_map] = (pu, ai)
        if m1 in found and m2 in found:
            pu1, i1 = found[m1]
            pu2, i2 = found[m2]
            a1, a2 = pu1.mol.atoms[i1], pu2.mol.atoms[i2]
            p1, p2 = (a1.x, a1.y), (a2.x, a2.y)
            mid_pt = ((a1.x + a2.x) * 0.5, (a1.y + a2.y) * 0.5)
            bx, by = a2.x - a1.x, a2.y - a1.y
            bl = math.hypot(bx, by)
            bnorm = (by / bl, -bx / bl) if bl > 1e-4 else None
            return _ResolvedCurvedEndpoint(
                kind="bond",
                pt=mid_pt,
                label_box=None,
                incident_atoms={(pu1.species_index, i1), (pu2.species_index, i2)},
                bond_normal_hint=bnorm,
                bond_endpoints=(p1, p2),
                bond_vis_endpoints=(p1, p2),
            )

    return None


def _pick_curved_arrow_arc(
    src: _ResolvedCurvedEndpoint,
    dst: _ResolvedCurvedEndpoint,
    *,
    electrons: int = 2,
    side_hint: str,
    curvature_hint: float | None,
    placed_units: list[_PlacedUnitGeom],
    extra_obstacle_boxes: list[Rect],
    existing_arcs: list[_PlacedArcInfo],
    eff_bl: float = 14.4,
    preset: StylePreset | None = None,
) -> _ArcCandidate | None:
    is_charge_atom_to_bond = (
        src.kind == "atom"
        and dst.kind == "bond"
        and src.charge_center is not None
        and math.hypot(dst.pt[0] - src.pt[0], dst.pt[1] - src.pt[1]) < 15.0
    )
    eff_src_pt = src.charge_center if is_charge_atom_to_bond else src.pt
    vx = dst.pt[0] - eff_src_pt[0]
    vy = dst.pt[1] - eff_src_pt[1]
    chord_raw = math.hypot(vx, vy)
    if chord_raw < 2.0:
        return None
    ux, uy = vx / chord_raw, vy / chord_raw
    n_left = (uy, -ux)   # 沿 Tail→Head 左侧（从左向右时朝上）
    n_right = (-uy, ux)  # 沿 Tail→Head 右侧（从左向右时朝下）

    label_boxes: list[tuple[Rect, tuple[int, int] | None]] = []
    overlay_boxes: list[tuple[Rect, tuple[int, int] | None]] = [(ob, None) for ob in extra_obstacle_boxes]
    bond_segs: list[tuple[tuple[float, float], tuple[float, float], tuple[int, int], tuple[int, int]]] = []
    all_pts: list[tuple[float, float]] = []
    for pu in placed_units:
        if pu.is_placeholder:
            continue
        for ai, a in enumerate(pu.mol.atoms):
            all_pts.append((a.x, a.y))
            lb = pu.atom_label_boxes.get(ai)
            if lb is not None:
                label_boxes.append((lb, (pu.species_index, ai)))
        if pu.overlay_owners:
            overlay_boxes.extend(pu.overlay_owners)
        else:
            overlay_boxes.extend((ob, None) for ob in pu.overlay_boxes)
        for b in pu.mol.bonds:
            if b.partial:
                continue
            pa = pu.mol.atoms[b.a]
            pb = pu.mol.atoms[b.b]
            bond_segs.append(
                ((pa.x, pa.y), (pb.x, pb.y), (pu.species_index, b.a), (pu.species_index, b.b))
            )

    cx_mol = (sum(p[0] for p in all_pts) / len(all_pts)) if all_pts else ((eff_src_pt[0] + dst.pt[0]) * 0.5)
    cy_mol = (sum(p[1] for p in all_pts) / len(all_pts)) if all_pts else ((eff_src_pt[1] + dst.pt[1]) * 0.5)
    mid_raw = ((eff_src_pt[0] + dst.pt[0]) * 0.5, (eff_src_pt[1] + dst.pt[1]) * 0.5)

    norm_side = normalize_curved_arrow_side(side_hint)
    side_vec_map = {
        "up": (0.0, -1.0),
        "above": (0.0, -1.0),
        "down": (0.0, 1.0),
        "below": (0.0, 1.0),
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
    }
    pref_vec = side_vec_map.get(norm_side)
    pref_normal: tuple[float, float] | None = None
    if pref_vec is not None:
        dl = n_left[0] * pref_vec[0] + n_left[1] * pref_vec[1]
        dr = n_right[0] * pref_vec[0] + n_right[1] * pref_vec[1]
        pref_normal = n_left if dl >= dr else n_right

    if curvature_hint is not None:
        ratios = [
            float(curvature_hint),
            min(0.55, float(curvature_hint) + 0.10),
            min(0.55, float(curvature_hint) + 0.20),
        ]
        k_cands: list[float] = []
        for r in ratios:
            if all(abs(r - prev) > 1e-3 for prev in k_cands):
                k_cands.append(r)
    elif is_charge_atom_to_bond:
        k_cands = [0.35, 0.40, 0.48]
    elif chord_raw < 0.80 * eff_bl:
        k_cands = [0.36, 0.41, 0.48] if electrons == 2 else [0.34, 0.40, 0.48]
    else:
        k_cands = [0.24, 0.29, 0.34, 0.40, 0.46, 0.52]

    pad_tail_lbl = (preset.ratio("curved_arrow_tail_pad_bl", 0.14) if preset is not None else 0.14) * eff_bl
    pad_head_lbl = (preset.ratio("curved_arrow_head_pad_bl", 0.17) if preset is not None else 0.17) * eff_bl
    bare_tail = 2.4
    bare_head = 2.8
    bond_off = max(2.4, 0.19 * eff_bl)
    lbl_clr = max(2.16, 0.15 * eff_bl)
    ov_clr = max(2.0, 0.14 * eff_bl)
    bond_clr = max(2.45, 0.17 * eff_bl)
    arc_clr = max(4.46, 0.31 * eff_bl)
    bb_pad = 2.0

    shared_src_arcs = [
        pa for pa in existing_arcs
        if math.hypot(pa.src_pt[0] - src.pt[0], pa.src_pt[1] - src.pt[1]) < 3.0
    ]
    is_short_bond_to_atom = (src.kind == "bond" and dst.kind == "atom" and chord_raw < 11.5)
    is_horiz_intermol = (chord_raw >= 20.0 and abs(uy) < 0.35)

    incident_union = src.incident_atoms | dst.incident_atoms

    def _retract(
        ep: _ResolvedCurvedEndpoint,
        dep_dir: tuple[float, float],
        normal: tuple[float, float],
        *,
        is_tail: bool,
    ) -> tuple[float, float]:
        if is_tail and is_charge_atom_to_bond and ep.charge_center is not None:
            r_chg = 2.1 * (eff_bl / 14.4)
            # 沿面向目标键的弧切线自然方向从负电荷紧邻外缘起笔，严禁向远离键的空白侧退开
            lx_d = 0.55 * dep_dir[0] + 0.45 * ux
            ly_d = 0.55 * dep_dir[1] + 0.45 * uy
            ln = math.hypot(lx_d, ly_d)
            if ln > 1e-4:
                lx_d, ly_d = lx_d / ln, ly_d / ln
            else:
                lx_d, ly_d = ux, uy
            return (ep.charge_center[0] + lx_d * r_chg, ep.charge_center[1] + ly_d * r_chg)
        if ep.kind == "bond":
            off = bond_off if is_tail else (bond_off * 0.72)
            if is_tail and shared_src_arcs and electrons == 1:
                along = 0.75
            elif is_tail and is_short_bond_to_atom and electrons == 2:
                # 若源键一端为裸碳、另一端为带标签离去基（如 3D 伞形 C—Br），可见中点偏近裸碳，
                # 保持在键中腹（t >= 0.34）确保清晰从 σ 键起笔且不靠到裸碳顶点
                if ep.bond_endpoints is not None:
                    p1_e, p2_e = ep.bond_endpoints
                    bdx_e, bdy_e = p2_e[0] - p1_e[0], p2_e[1] - p1_e[1]
                    bl_e = math.hypot(bdx_e, bdy_e)
                    if bl_e > 1e-4:
                        t_cur = ((ep.pt[0] - p1_e[0]) * bdx_e + (ep.pt[1] - p1_e[1]) * bdy_e) / (bl_e * bl_e)
                        if t_cur < 0.34:
                            along = (0.36 - t_cur) * bl_e * (1.0 if (bdx_e * ux + bdy_e * uy) >= 0.0 else -1.0)
                        elif t_cur > 0.66:
                            along = (t_cur - 0.64) * bl_e * (-1.0 if (bdx_e * ux + bdy_e * uy) >= 0.0 else 1.0)
                        else:
                            along = -1.2
                    else:
                        along = -1.2
                else:
                    along = -1.2
            else:
                along = 0.0
            return (ep.pt[0] + normal[0] * off + ux * along, ep.pt[1] + normal[1] * off + uy * along)
        if not is_tail and is_short_bond_to_atom:
            outer_dx = normal[0] * 0.94 + ux * (0.24 if electrons == 2 else 0.15)
            outer_dy = normal[1] * 0.94 + uy * (0.24 if electrons == 2 else 0.15)
            onorm = math.hypot(outer_dx, outer_dy) or 1.0
            odx, ody = outer_dx / onorm, outer_dy / onorm
            if ep.label_box is not None:
                d_exit = _box_exit_dist(ep.pt[0], ep.pt[1], odx, ody, ep.label_box, 1.4)
                return (ep.pt[0] + odx * d_exit, ep.pt[1] + ody * d_exit)
            head_r = 2.1 if electrons == 2 else bare_head
            return (ep.pt[0] + odx * head_r, ep.pt[1] + ody * head_r)
        if ep.label_box is not None:
            pad = pad_tail_lbl if is_tail else pad_head_lbl
            if is_tail and ep.is_ho_left and abs(normal[1]) > 0.45:
                # HO- 亲核进攻弯箭头起笔紧贴 O 中心正上方/下方（绝不因斜向退让滑到 '+' 上方）
                ho_pad = min(pad, 0.13 * eff_bl)
                anchor_x = min(ep.label_box.right - 0.4, ep.pt[0] + 0.30 * max(0.0, ep.label_box.right - ep.pt[0]))
                anchor_y = (ep.label_box.top - ho_pad) if normal[1] < 0.0 else (ep.label_box.bottom + ho_pad)
                return (anchor_x, anchor_y)
            d_exit = _box_exit_dist(ep.pt[0], ep.pt[1], dep_dir[0], dep_dir[1], ep.label_box, pad)
            max_exit = max(2.0, chord_raw * 0.36)
            d_exit = min(d_exit, max_exit)
            return (ep.pt[0] + dep_dir[0] * d_exit, ep.pt[1] + dep_dir[1] * d_exit)
        bare = bare_tail if is_tail else bare_head
        bare = min(bare, chord_raw * 0.25)
        cand_pt = (ep.pt[0] + dep_dir[0] * bare, ep.pt[1] + dep_dir[1] * bare)
        # 裸目标原子（如 3D 伞形 H3C—Br 中心碳）落点避让入射侧相连共价键（确保落点本身距所有 C–H 键 >= 2.1 pt）
        if not is_tail and ep.kind == "atom" and ep.incident_atoms:
            inc_segs = [
                (bp1, bp2)
                for bp1, bp2, b_o1, b_o2 in bond_segs
                if (b_o1 in ep.incident_atoms or b_o2 in ep.incident_atoms)
            ]
            if inc_segs:
                min_d0 = min(_point_to_seg_dist(cand_pt, s1, s2) for s1, s2 in inc_segs)
                if min_d0 < 2.15:
                    base_ang = math.atan2(dep_dir[1], dep_dir[0])
                    best_head = (min_d0, cand_pt)
                    for r_try in (bare, min(3.4, chord_raw * 0.25)):
                        for deg_shift in (10.0, -10.0, 20.0, -20.0, 30.0, -30.0, 40.0, -40.0, 50.0, -50.0):
                            a_try = base_ang + math.radians(deg_shift)
                            dx_t, dy_t = math.cos(a_try), math.sin(a_try)
                            # 保持在法线同一半球，不翻转到异侧
                            if dx_t * normal[0] + dy_t * normal[1] < 0.25:
                                continue
                            pt_try = (ep.pt[0] + dx_t * r_try, ep.pt[1] + dy_t * r_try)
                            md_try = min(_point_to_seg_dist(pt_try, s1, s2) for s1, s2 in inc_segs)
                            if md_try > best_head[0] + 0.05:
                                best_head = (md_try, pt_try)
                            if best_head[0] >= 2.35:
                                break
                        if best_head[0] >= 2.35:
                            break
                    cand_pt = best_head[1]
        return cand_pt

    # 若从电荷符号指向相邻键（如烯醇负离子 C⁻ → C=C），圆弧必须留在电荷所在的同一键侧，严禁跨键/切过碳顶点
    charge_bond_side_n: tuple[float, float] | None = None
    if is_charge_atom_to_bond and src.charge_center is not None and dst.bond_endpoints is not None:
        bp1, bp2 = dst.bond_endpoints
        bdx_c, bdy_c = bp2[0] - bp1[0], bp2[1] - bp1[1]
        bl_c = math.hypot(bdx_c, bdy_c)
        if bl_c > 1e-4:
            bn1 = (-bdy_c / bl_c, bdx_c / bl_c)
            sd = (src.charge_center[0] - bp1[0]) * bn1[0] + (src.charge_center[1] - bp1[1]) * bn1[1]
            if abs(sd) > 1.0:
                charge_bond_side_n = bn1 if sd > 0.0 else (-bn1[0], -bn1[1])

    best: _ArcCandidate | None = None
    for normal in (n_left, n_right):
        is_wrong_locked_side = pref_normal is not None and (normal != pref_normal)
        outward_dot = (mid_raw[0] - cx_mol) * normal[0] + (mid_raw[1] - cy_mol) * normal[1]
        for k_idx, k in enumerate(k_cands):
            phi = 2.0 * math.atan(2.0 * k)
            cp, sp = math.cos(phi), math.sin(phi)
            t_tail = (cp * ux + sp * normal[0], cp * uy + sp * normal[1])
            t_head = (-cp * ux + sp * normal[0], -cp * uy + sp * normal[1])
            pt_t = _retract(src, t_tail, normal, is_tail=True)
            pt_h = _retract(dst, t_head, normal, is_tail=False)
            eff_chord = math.hypot(pt_h[0] - pt_t[0], pt_h[1] - pt_t[1])
            if eff_chord < 3.5:
                pt_t = (src.pt[0] + normal[0] * 1.6, src.pt[1] + normal[1] * 1.6)
                pt_h = (dst.pt[0] + normal[0] * 1.6, dst.pt[1] + normal[1] * 1.6)
                eff_chord = math.hypot(pt_h[0] - pt_t[0], pt_h[1] - pt_t[1])
                if eff_chord < 2.0:
                    continue
            min_sag = 3.2 if (is_charge_atom_to_bond or (is_short_bond_to_atom and electrons == 2)) else 1.8
            sagitta = min(eff_chord * 0.55, max(min_sag, k * eff_chord))
            arc = _build_circular_arc(pt_t, pt_h, normal, sagitta, bb_pad, n_samples=15)
            if arc is None:
                continue
            cx, cy, radius, start_rad, sweep_rad, mid_pt, bbox, samples = arc

            hard_pen = 0.0
            soft_pen = 0.0
            if is_wrong_locked_side:
                hard_pen += 5000.0
            if charge_bond_side_n is not None and (
                normal[0] * charge_bond_side_n[0] + normal[1] * charge_bond_side_n[1] < 0.0
            ):
                hard_pen += 600.0

            # 1. 检测穿透原子标签框
            for lb, owner in label_boxes:
                if owner is not None and owner in incident_union:
                    if is_short_bond_to_atom:
                        continue
                    if is_charge_atom_to_bond:
                        for s_pt in samples[1:-1]:
                            d_own = _dist_to_rect(s_pt[0], s_pt[1], lb)
                            if d_own < 1.3:
                                hard_pen += 320.0 + (1.3 - d_own) * 60.0
                        continue
                    inner_samples = samples[2:-3] if dst.kind == "atom" else samples[2:-2]
                    for s_pt in inner_samples:
                        if _dist_to_rect(s_pt[0], s_pt[1], lb) < 0.8:
                            hard_pen += 120.0
                    continue
                for s_pt in samples:
                    d_lbl = _dist_to_rect(s_pt[0], s_pt[1], lb)
                    if d_lbl < lbl_clr:
                        hard_pen += 900.0 + (lbl_clr - d_lbl) * 60.0

            # 2. 检测压到电荷/偶极/自由基/加号等叠加框
            for ob, ob_owner in overlay_boxes:
                is_src_own_ov = ob_owner is not None and ob_owner in src.incident_atoms
                chk_samples = samples[3:] if (is_src_own_ov and is_charge_atom_to_bond) else (samples[2:] if is_src_own_ov else samples)
                for s_pt in chk_samples:
                    d_ov = _dist_to_rect(s_pt[0], s_pt[1], ob)
                    if d_ov < ov_clr:
                        if is_src_own_ov:
                            soft_pen += 60.0 + (ov_clr - d_ov) * 20.0
                        else:
                            hard_pen += 520.0 + (ov_clr - d_ov) * 50.0

            # 3. 检测穿共价键（覆盖全部共价键，含目标原子相连键如 3D 伞形 C–H 键的内部段 0.12<t<0.88 交叉与紧邻避让）
            poly = [pt_t] + samples + [pt_h]
            inc_clr = max(2.05, 0.14 * eff_bl)
            for bp1, bp2, b_o1, b_o2 in bond_segs:
                is_src_bond = (src.kind == "bond" and {b_o1, b_o2} == src.incident_atoms)
                is_dst_bond = (dst.kind == "bond" and {b_o1, b_o2} == dst.incident_atoms)
                if is_src_bond or is_dst_bond:
                    continue
                is_inc = (b_o1 in incident_union) or (b_o2 in incident_union)
                if not is_inc:
                    for si in range(len(poly) - 1):
                        if _seg_intersect(poly[si], poly[si + 1], bp1, bp2):
                            hard_pen += 280.0
                            break
                    for s_pt in samples:
                        d_b = _point_to_seg_dist(s_pt, bp1, bp2)
                        if d_b < bond_clr:
                            soft_pen += 75.0 + (bond_clr - d_b) * 15.0
                else:
                    bp1_in = (bp1[0] + 0.12 * (bp2[0] - bp1[0]), bp1[1] + 0.12 * (bp2[1] - bp1[1]))
                    bp2_in = (bp1[0] + 0.88 * (bp2[0] - bp1[0]), bp1[1] + 0.88 * (bp2[1] - bp1[1]))
                    for si in range(len(poly) - 1):
                        if _seg_intersect(poly[si], poly[si + 1], bp1_in, bp2_in):
                            hard_pen += 420.0
                            break
                    # 对入射键与完整弧采样点均检查 >= max(2.05, 0.14*bl) 安全间距，彻底杜绝箭弧掠过/切断 C–H 键
                    min_inc_d = min(_point_to_seg_dist(s_pt, bp1, bp2) for s_pt in poly)
                    if min_inc_d < inc_clr:
                        hard_pen += 220.0 + (inc_clr - min_inc_d) * 80.0
                    for s_pt in samples:
                        d_in = _point_to_seg_dist(s_pt, bp1_in, bp2_in)
                        if d_in < inc_clr:
                            hard_pen += 140.0 + (inc_clr - d_in) * 50.0

            # 4. 检测与已放置的其他弯箭头重叠
            for prev_arc in existing_arcs:
                same_origin = math.hypot(prev_arc.src_pt[0] - src.pt[0], prev_arc.src_pt[1] - src.pt[1]) < 3.0
                pvx = prev_arc.dst_pt[0] - prev_arc.src_pt[0]
                pvy = prev_arc.dst_pt[1] - prev_arc.src_pt[1]
                diverging_pair = same_origin and ((pvx * vx + pvy * vy) < 0.0)
                if not diverging_pair:
                    cur_chk = samples[4:-1] if same_origin else samples[1:-1]
                    prev_chk = prev_arc.samples[4:-1] if same_origin else prev_arc.samples[1:-1]
                    for s_pt in cur_chk:
                        for p_pt in prev_chk:
                            d_a = math.hypot(s_pt[0] - p_pt[0], s_pt[1] - p_pt[1])
                            if d_a < arc_clr:
                                soft_pen += 110.0 + (arc_clr - d_a) * 18.0
                if diverging_pair and electrons == 1 and prev_arc.electrons == 1 and pref_normal is None:
                    if (normal[0] * prev_arc.normal[0] + normal[1] * prev_arc.normal[1]) > 0.5:
                        soft_pen -= 60.0

            # 5. 外法线与教科书曲率偏好
            if outward_dot < -1.0:
                soft_pen += 18.0
            elif outward_dot > 1.0:
                soft_pen -= 10.0
            if pref_normal is None:
                if is_horiz_intermol or (is_short_bond_to_atom and abs(uy) < 0.35):
                    if normal[1] < -0.5:
                        soft_pen -= 45.0
                    elif normal[1] > 0.5:
                        soft_pen += 45.0
                elif normal[1] < -0.25:
                    soft_pen -= 12.0
            soft_pen += k_idx * 10.0

            score = (round(hard_pen, 2), round(soft_pen, 2))
            cand = _ArcCandidate(
                cx=cx,
                cy=cy,
                radius=radius,
                start_rad=start_rad,
                sweep_rad=sweep_rad,
                tail=pt_t,
                head=pt_h,
                mid=mid_pt,
                normal=normal,
                bbox=bbox,
                samples=samples,
                score=score,
            )
            if best is None or cand.score < best.score:
                best = cand
    return best


def _solve_symmetric_homolysis_pair(
    ca0: MechCurvedArrowSpec,
    src0: _ResolvedCurvedEndpoint,
    dst0: _ResolvedCurvedEndpoint,
    ca1: MechCurvedArrowSpec,
    src1: _ResolvedCurvedEndpoint,
    dst1: _ResolvedCurvedEndpoint,
    *,
    fs: float,
) -> tuple[_ArcCandidate, _ArcCandidate] | None:
    """联合求解均裂双单电子鱼钩弯箭头，严格保证镜像对称（ΔR <= 0.1pt, Δchord <= 0.1pt, 尾中点对齐可见键中点）。"""
    scale = max(0.6, fs / 10.0)
    p0 = dst0.pt
    p1 = dst1.pt
    bx, by = p1[0] - p0[0], p1[1] - p0[1]
    bl = math.hypot(bx, by)
    if bl < 3.0:
        return None

    # 统一主方向 u 从 (左/上) 指向 (右/下)，确定对称法向 n（默认朝上 n.y < 0）
    u = (bx / bl, by / bl)
    n_a = (u[1], -u[0])
    n_b = (-u[1], u[0])
    n_up = n_a if (n_a[1] < n_b[1] - 1e-6 or (abs(n_a[1] - n_b[1]) <= 1e-6 and n_a[0] <= n_b[0])) else n_b
    n_dn = (-n_up[0], -n_up[1])

    s0 = normalize_curved_arrow_side(ca0.side)
    s1 = normalize_curved_arrow_side(ca1.side)
    if s0 in ("down", "below") and s1 in ("down", "below"):
        n = n_dn
    else:
        n = n_up

    # 可见键中点作为对称尾锚点
    mid = src0.pt
    # delta_along = 0.65 * scale -> 尾间距 = 1.30pt ∈ [0.6, 1.5]，垂直偏移 tail_gap = 1.00pt ∈ [0.8, 1.2]
    delta_along = min(0.95 * scale, max(0.60 * scale, 0.65 * scale))
    tail_gap = min(1.18 * scale, max(0.82 * scale, 1.00 * scale))

    # 确定两条箭头各沿 +u 还是 -u 方向发散
    dir0 = -1.0 if ((p0[0] - mid[0]) * u[0] + (p0[1] - mid[1]) * u[1]) < 0.0 else 1.0
    dir1 = -dir0
    tail0 = (mid[0] + dir0 * delta_along * u[0] + tail_gap * n[0], mid[1] + dir0 * delta_along * u[1] + tail_gap * n[1])
    tail1 = (mid[0] + dir1 * delta_along * u[0] + tail_gap * n[0], mid[1] + dir1 * delta_along * u[1] + tail_gap * n[1])

    def _head_clearance(dst: _ResolvedCurvedEndpoint) -> float:
        if dst.label_box is not None:
            # 沿纯法向 n 离出标签外框并留出清晰净空
            ax_n = abs(n[0])
            ay_n = abs(n[1])
            cands: list[float] = []
            if ax_n > 1e-6:
                cands.append((0.5 * dst.label_box.width) / ax_n)
            if ay_n > 1e-6:
                cands.append((0.5 * dst.label_box.height) / ay_n)
            return (min(cands) if cands else 0.5 * dst.label_box.height) + 1.6 * scale
        return 2.6 * scale

    r_h0 = _head_clearance(dst0)
    r_h1 = _head_clearance(dst1)
    # 若两端原子化学等价（如 Br-Br、Cl-Cl、O-O），强制完全一致的终点抬高保证严格镜像对称
    if dst0.atom_meta is not None and dst0.atom_meta == dst1.atom_meta:
        r_sym = max(r_h0, r_h1)
        r_h0 = r_h1 = r_sym

    head0 = (p0[0] + r_h0 * n[0], p0[1] + r_h0 * n[1])
    head1 = (p1[0] + r_h1 * n[0], p1[1] + r_h1 * n[1])

    chord0 = math.hypot(head0[0] - tail0[0], head0[1] - tail0[1])
    chord1 = math.hypot(head1[0] - tail1[0], head1[1] - tail1[1])
    if chord0 < 2.5 or chord1 < 2.5:
        return None

    k_raw = ca0.curvature if ca0.curvature is not None else (ca1.curvature if ca1.curvature is not None else 0.28)
    k = min(0.32, max(0.24, float(k_raw)))
    bb_pad = 3.2
    arc0 = _build_circular_arc(tail0, head0, n, k * chord0, bb_pad, n_samples=15)
    arc1 = _build_circular_arc(tail1, head1, n, k * chord1, bb_pad, n_samples=15)
    if arc0 is None or arc1 is None:
        return None

    c0 = _ArcCandidate(
        cx=arc0[0], cy=arc0[1], radius=arc0[2], start_rad=arc0[3], sweep_rad=arc0[4],
        tail=tail0, head=head0, mid=arc0[5], normal=n, bbox=arc0[6], samples=arc0[7], score=(0.0, 0.0),
    )
    c1 = _ArcCandidate(
        cx=arc1[0], cy=arc1[1], radius=arc1[2], start_rad=arc1[3], sweep_rad=arc1[4],
        tail=tail1, head=head1, mid=arc1[5], normal=n, bbox=arc1[6], samples=arc1[7], score=(0.0, 0.0),
    )
    return (c0, c1)


def _build_stage_curved_arrows(
    curved_arrows: list[MechCurvedArrowSpec],
    placed_units: list[_PlacedUnitGeom],
    extra_obstacle_boxes: list[Rect],
    fs: float,
    *,
    preset: StylePreset | None = None,
    eff_bl: float = 14.4,
) -> tuple[list, Rect | None, list[str]]:
    """在纯几何空间求解阶段内全部电子推动弯箭头，返回 SceneGraph 节点、联合包围盒与告警。"""
    if not curved_arrows:
        return [], None, []

    margin_w = preset.margin_width if preset is not None else 1.6
    items: list = []
    combined: Rect | None = None
    warnings: list[str] = []
    existing_arcs: list[_PlacedArcInfo] = []

    resolved_items: list[tuple[MechCurvedArrowSpec, _ResolvedCurvedEndpoint | None, _ResolvedCurvedEndpoint | None]] = []
    for ca in curved_arrows:
        src = _resolve_stage_endpoint(ca.from_ep, placed_units, margin_w=margin_w, fs=fs)
        dst = _resolve_stage_endpoint(ca.to_ep, placed_units, margin_w=margin_w, fs=fs)
        resolved_items.append((ca, src, dst))

    bond_fishhook_groups: dict[frozenset[tuple[int, int]], list[int]] = {}
    for idx_ca, (ca, src, dst) in enumerate(resolved_items):
        if ca.electrons == 1 and src is not None and dst is not None and src.kind == "bond" and dst.kind == "atom":
            if dst.incident_atoms.issubset(src.incident_atoms):
                bond_fishhook_groups.setdefault(frozenset(src.incident_atoms), []).append(idx_ca)

    presolved_arcs: dict[int, _ArcCandidate] = {}
    for bkey, idxs in bond_fishhook_groups.items():
        if len(idxs) == 2:
            i0, i1 = idxs
            ca0, src0, dst0 = resolved_items[i0]
            ca1, src1, dst1 = resolved_items[i1]
            if (
                src0 is not None
                and dst0 is not None
                and src1 is not None
                and dst1 is not None
                and (dst0.incident_atoms | dst1.incident_atoms) == bkey
                and dst0.incident_atoms != dst1.incident_atoms
            ):
                pair = _solve_symmetric_homolysis_pair(ca0, src0, dst0, ca1, src1, dst1, fs=fs)
                if pair is not None:
                    presolved_arcs[i0] = pair[0]
                    presolved_arcs[i1] = pair[1]

    for idx_ca, (ca, src, dst) in enumerate(resolved_items):
        if src is None or dst is None:
            missing = "起点" if src is None else "终点"
            warnings.append(f"弯箭头{missing}未能匹配到已落位原子或键，已跳过。")
            continue
        e_count = 1 if ca.electrons == 1 else 2
        if idx_ca in presolved_arcs:
            arc = presolved_arcs[idx_ca]
        else:
            arc = _pick_curved_arrow_arc(
                src,
                dst,
                electrons=e_count,
                side_hint=ca.side,
                curvature_hint=ca.curvature,
                placed_units=placed_units,
                extra_obstacle_boxes=extra_obstacle_boxes,
                existing_arcs=existing_arcs,
                eff_bl=eff_bl,
                preset=preset,
            )
        if arc is None:
            warnings.append("弯箭头起止坐标过近，无法构造有效圆弧，已跳过。")
            continue

        existing_arcs.append(
            _PlacedArcInfo(
                src_pt=src.pt,
                dst_pt=dst.pt,
                normal=arc.normal,
                electrons=e_count,
                samples=arc.samples,
            )
        )
        norm_head = normalize_curved_arrow_head(ca.arrow_head, electrons=e_count)
        if e_count == 2 and norm_head == "full":
            cd_head = "Full"
        elif norm_head == "half_left":
            cd_head = "HalfLeft"
        elif norm_head == "half_right":
            cd_head = "HalfRight"
        else:
            cd_head = "HalfLeft" if arc.sweep_rad >= 0.0 else "HalfRight"

        bb = arc.bbox
        items.append(
            _CurvedArrowSceneItem(
                tail=arc.tail,
                head=arc.head,
                center=(arc.cx, arc.cy),
                radius=arc.radius,
                start_rad=arc.start_rad,
                sweep_rad=arc.sweep_rad,
                bbox=bb,
                electrons=e_count,
                cd_head=cd_head,
                tag_value=f"curved_arrow:{e_count}e:{cd_head}",
            )
        )
        combined = bb if combined is None else combined.union(bb)

        if ca.label:
            lx_off = arc.mid[0] - arc.cx
            ly_off = arc.mid[1] - arc.cy
            lnorm = math.hypot(lx_off, ly_off)
            if lnorm > 1e-4:
                lx = arc.mid[0] + (lx_off / lnorm) * 5.0
                ly = arc.mid[1] + (ly_off / lnorm) * 5.0
            else:
                lx, ly = arc.mid[0], arc.mid[1] - 5.0
            lbl_fs = max(6.5, fs - 2.0)
            items.append(
                _RichTextSceneItem(
                    kind="curved_label",
                    x=lx,
                    y=ly,
                    text=ca.label,
                    fs=lbl_fs,
                    just="Center",
                    base_face=0,
                    tag_value="curved_arrow_label",
                )
            )
            lw = max(8.0, text_width(ca.label, lbl_fs))
            lbox = Rect(lx - lw * 0.5, ly - lbl_fs, lx + lw * 0.5, ly + 2.0)
            combined = combined.union(lbox)

    return items, combined, warnings
