"""单阶段（species / ts / resonance）SceneGraph 组装与步间箭头条件排版。"""
from __future__ import annotations

import math

from ..chem2d import match_mechanism_endpoint
from ..ir import normalize_charge_style, normalize_curved_arrow_side, normalize_mech_stage_kind
from ..model import Atom2D, Mol2D, Rect
from ..prepare import Unit
from ..reactions import _ArrowSpec, _format_chem_label
from ..styles import StylePreset
from ..tidy import text_width
from .charges_ts import _effective_bracket_charge, _parse_bracket_charge_int
from .curved_arrow import _build_stage_curved_arrows
from .emit import _StageScene
from .fragment_scene import _build_fragment_scene
from .model import MechAnnotationSpec, MechCurvedArrowEndpoint, MechStageSpec
from .overlays import _symbol_box, _unit_struct_rect
from .scene_items import (
    _BracketChargeSceneItem,
    _BracketSceneItem,
    _FragmentSceneItem,
    _MechSymbolSceneItem,
    _PlacedUnitGeom,
    _RichTextSceneItem,
    _StraightArrowSceneItem,
)


def _route_stage_annotations(stage: MechStageSpec, *, is_ts: bool) -> dict[int, list[MechAnnotationSpec]]:
    """按阶段内 atom_map 归属精确路由 annotations，禁止 TS 内外重复 ‡ 并去重冗余未映射符号。"""
    stage_map_owner: dict[int, int] = {}
    stage_has_pos_charge = False
    stage_has_neg_charge = False
    stage_has_radical = False
    for sp_idx, u in enumerate(stage.units):
        if u.is_placeholder or not u.mol.atoms:
            continue
        for a in u.mol.atoms:
            if a.atom_map > 0 and a.atom_map not in stage_map_owner:
                stage_map_owner[a.atom_map] = sp_idx
            if a.charge > 0:
                stage_has_pos_charge = True
            elif a.charge < 0:
                stage_has_neg_charge = True
            if a.radical > 0:
                stage_has_radical = True

    routed_annots: dict[int, list[MechAnnotationSpec]] = {}
    n_units = len(stage.units)
    for an in stage.annotations:
        if is_ts and an.symbol == "ts":
            continue
        if an.atom_map > 0 and an.atom_map in stage_map_owner:
            target_sp = stage_map_owner[an.atom_map]
        elif an.atom_map == 0:
            if an.symbol == "plus_circle" and stage.show_formal_charges and stage_has_pos_charge:
                continue
            if an.symbol == "minus_circle" and stage.show_formal_charges and stage_has_neg_charge:
                continue
            if an.symbol == "radical" and stage.show_radicals and stage_has_radical:
                continue
            target_sp = min(max(0, an.species_index), max(0, n_units - 1))
        else:
            target_sp = min(max(0, an.species_index), max(0, n_units - 1))
        routed_annots.setdefault(target_sp, []).append(
            MechAnnotationSpec(
                symbol=an.symbol,
                atom_map=an.atom_map,
                species_index=target_sp,
                position=an.position,
            )
        )
    return routed_annots


def _wrap_single_caption(text: str, fs: float, max_line_w: float, *, depth: int = 0) -> list[str]:
    if not text:
        return []
    full_w = text_width(text, fs)
    if full_w <= max_line_w or depth >= 2:
        return [text]

    candidates: list[tuple[float, str, str]] = []
    for idx, ch in enumerate(text):
        if ch == " ":
            left = text[:idx].rstrip()
            right = text[idx + 1 :].lstrip()
            if len(left) >= 4 and len(right) >= 4:
                candidates.append((max(text_width(left, fs), text_width(right, fs)), left, right))
        elif ch in ("—", "–", "-"):
            if ch in ("—", "–") or (idx >= 3 and text[idx - 1].isalpha()):
                left = text[: idx + 1].rstrip()
                right = text[idx + 1 :].lstrip()
                if len(left) >= 4 and len(right) >= 4:
                    candidates.append((max(text_width(left, fs), text_width(right, fs)), left, right))

    if not candidates:
        return [text]
    best_w, best_left, best_right = min(candidates, key=lambda c: c[0])
    if best_w > full_w - 10.0:
        return [text]
    lines = _wrap_single_caption(best_left, fs, max_line_w, depth=depth + 1) + _wrap_single_caption(
        best_right, fs, max_line_w, depth=depth + 1
    )
    return lines[:4]


def _wrap_stage_caption_lines(
    label: str,
    sublabel: str,
    fs: float,
    max_line_w: float,
) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    lbl = _format_chem_label(label)
    if lbl:
        for ln in _wrap_single_caption(lbl, fs, max_line_w):
            out.append((ln, True))
    sub = (sublabel or "").strip()
    if sub:
        sub_fs = max(7.0, fs - 1.0)
        for ln in _wrap_single_caption(sub, sub_fs, max_line_w):
            out.append((ln, False))
    return out


def _extract_stage_arrow_occupied_dirs(
    stage: MechStageSpec,
) -> dict[int, dict[int, list[tuple[float, float]]]]:
    """根据阶段内弯箭头端点与走向提示，预先生成每个原子被弯箭头占用的发射/落点象限向量（供叠加原语联合避让）。"""
    out: dict[int, dict[int, list[tuple[float, float]]]] = {}
    if not stage.curved_arrows or normalize_mech_stage_kind(stage.kind) == "ts":
        return out
    side_vec_map = {
        "up": (0.0, -1.0),
        "above": (0.0, -1.0),
        "down": (0.0, 1.0),
        "below": (0.0, 1.0),
        "left": (-1.0, 0.0),
        "right": (1.0, 0.0),
    }

    def _match_atoms(ep: MechCurvedArrowEndpoint) -> list[tuple[int, int]]:
        hits: list[tuple[int, int]] = []
        for sp_idx, u in enumerate(stage.units):
            if u.is_placeholder or not u.mol.atoms:
                continue
            if ep.species_index is not None and ep.species_index != sp_idx:
                continue
            m = match_mechanism_endpoint(
                u.mol,
                kind=ep.kind,
                atom_map=ep.atom_map,
                bond_maps=ep.bond_maps,
                smarts=ep.smarts,
                smarts_index=ep.smarts_index,
                smarts_index2=ep.smarts_index2,
                site=ep.site,
                occurrence=ep.occurrence,
            )
            if m is not None:
                _, idxs = m
                for ai in idxs:
                    hits.append((sp_idx, ai))
                break
        return hits

    for ca in stage.curved_arrows:
        nside = normalize_curved_arrow_side(ca.side)
        hint_v = side_vec_map.get(nside, (0.0, -1.0))
        for sp_idx, ai in _match_atoms(ca.from_ep) + _match_atoms(ca.to_ep):
            out.setdefault(sp_idx, {}).setdefault(ai, []).append(hint_v)
    return out


def _align_exocyclic_curved_arrow_bonds(stage: MechStageSpec, eff_bl: float) -> list[Unit]:
    """当弯箭头从非手性 4 度环碳的外环键 (a,b) 指向同顶点环键 (a,c) 且被另一外环支链 (a,d) 阻隔时，
    沿两环键的内角平分线无畸变镜像反射外环支链，使源键与目标环键直接相邻（杜绝拓扑穿越 MECH-01）。"""
    units = list(stage.units)
    if not stage.curved_arrows or normalize_mech_stage_kind(stage.kind) == "ts":
        return units

    for sp_idx, u in enumerate(units):
        if u.is_placeholder or len(u.mol.atoms) < 5 or not u.mol.bonds:
            continue
        pairs: list[tuple[int, int, int]] = []
        for ca in stage.curved_arrows:
            if ca.from_ep.species_index is not None and ca.from_ep.species_index != sp_idx:
                continue
            if ca.to_ep.species_index is not None and ca.to_ep.species_index != sp_idx:
                continue
            m_from = match_mechanism_endpoint(
                u.mol,
                kind=ca.from_ep.kind,
                atom_map=ca.from_ep.atom_map,
                bond_maps=ca.from_ep.bond_maps,
                smarts=ca.from_ep.smarts,
                smarts_index=ca.from_ep.smarts_index,
                smarts_index2=ca.from_ep.smarts_index2,
                site=ca.from_ep.site,
                occurrence=ca.from_ep.occurrence,
            )
            m_to = match_mechanism_endpoint(
                u.mol,
                kind=ca.to_ep.kind,
                atom_map=ca.to_ep.atom_map,
                bond_maps=ca.to_ep.bond_maps,
                smarts=ca.to_ep.smarts,
                smarts_index=ca.to_ep.smarts_index,
                smarts_index2=ca.to_ep.smarts_index2,
                site=ca.to_ep.site,
                occurrence=ca.to_ep.occurrence,
            )
            if not m_from or not m_to or m_from[0] != "bond" or m_to[0] != "bond":
                continue
            s_from = set(m_from[1])
            s_to = set(m_to[1])
            shared = s_from & s_to
            if len(shared) != 1:
                continue
            a_i = next(iter(shared))
            b_i = next(iter(s_from - shared))
            c_i = next(iter(s_to - shared))
            pairs.append((a_i, b_i, c_i))
        if not pairs:
            continue

        mol = u.mol
        n_at = len(mol.atoms)
        adj: list[list[int]] = [[] for _ in range(n_at)]
        has_stereo_edge: set[tuple[int, int]] = set()
        for b in mol.bonds:
            if b.partial:
                continue
            adj[b.a].append(b.b)
            adj[b.b].append(b.a)
            if b.stereo or (getattr(b, "display", "") or "") in ("WedgeBegin", "WedgedHashBegin", "WedgeEnd", "WedgedHashEnd"):
                has_stereo_edge.add((min(b.a, b.b), max(b.a, b.b)))

        def _reach(start: int, blocked: int) -> set[int]:
            seen = {start}
            stk = [start]
            while stk:
                cur = stk.pop()
                for nb in adj[cur]:
                    if nb != blocked and nb not in seen:
                        seen.add(nb)
                        stk.append(nb)
            return seen

        coords = [(a.x, a.y) for a in mol.atoms]
        changed = False
        for a_i, b_i, c_i in pairs:
            nbrs = adj[a_i]
            if len(nbrs) != 4 or mol.atoms[a_i].z != 6:
                continue
            if b_i not in nbrs or c_i not in nbrs:
                continue
            sub_c = _reach(c_i, a_i)
            ring_nbrs = [nb for nb in nbrs if nb in sub_c]
            exo_nbrs = [nb for nb in nbrs if nb not in sub_c]
            if len(ring_nbrs) != 2 or len(exo_nbrs) != 2 or b_i not in exo_nbrs:
                continue
            e_i = ring_nbrs[1] if ring_nbrs[0] == c_i else ring_nbrs[0]
            d_i = exo_nbrs[1] if exo_nbrs[0] == b_i else exo_nbrs[0]
            sub_b = _reach(b_i, a_i)
            sub_d = _reach(d_i, a_i)
            if (sub_b & sub_c) or (sub_d & sub_c) or (sub_b & sub_d):
                continue
            exo_all = sub_b | sub_d
            if any(
                (min(x, y), max(x, y)) in has_stereo_edge
                for x in (exo_all | {a_i})
                for y in adj[x]
                if x in exo_all or y in exo_all
            ):
                continue

            ax, ay = coords[a_i]
            ang_order = sorted(
                nbrs,
                key=lambda nb: math.atan2(coords[nb][1] - ay, coords[nb][0] - ax) % (2.0 * math.pi),
            )
            ib = ang_order.index(b_i)
            ic = ang_order.index(c_i)
            if abs(ib - ic) in (1, 3):
                continue

            v1x, v1y = coords[c_i][0] - ax, coords[c_i][1] - ay
            v2x, v2y = coords[e_i][0] - ax, coords[e_i][1] - ay
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 < 1e-4 or l2 < 1e-4:
                continue
            bx_u, by_u = v1x / l1 + v2x / l2, v1y / l1 + v2y / l2
            bl_u = math.hypot(bx_u, by_u)
            if bl_u < 1e-4:
                continue
            ux, uy = bx_u / bl_u, by_u / bl_u

            new_coords = list(coords)
            for idx_e in exo_all:
                vx, vy = coords[idx_e][0] - ax, coords[idx_e][1] - ay
                dot = vx * ux + vy * uy
                new_coords[idx_e] = (ax + 2.0 * dot * ux - vx, ay + 2.0 * dot * uy - vy)

            new_order = sorted(
                nbrs,
                key=lambda nb: math.atan2(new_coords[nb][1] - ay, new_coords[nb][0] - ax) % (2.0 * math.pi),
            )
            if abs(new_order.index(b_i) - new_order.index(c_i)) not in (1, 3):
                continue
            clash_lim = max(5.5, 0.42 * eff_bl)
            has_clash = any(
                math.hypot(new_coords[i1][0] - new_coords[i2][0], new_coords[i1][1] - new_coords[i2][1]) < clash_lim
                for i1 in exo_all
                for i2 in sub_c
                if i2 != a_i
            )
            if has_clash:
                continue
            coords = new_coords
            changed = True

        if changed:
            new_atoms = [
                Atom2D(
                    z=a.z,
                    symbol=a.symbol,
                    x=coords[idx_a][0],
                    y=coords[idx_a][1],
                    h=a.h,
                    charge=a.charge,
                    radical=a.radical,
                    atom_map=a.atom_map,
                    isotope=getattr(a, "isotope", 0),
                    color=getattr(a, "color", None),
                    label=getattr(a, "label", ""),
                    ignore_warnings=getattr(a, "ignore_warnings", False),
                )
                for idx_a, a in enumerate(mol.atoms)
            ]
            new_mol = Mol2D(
                new_atoms,
                list(mol.bonds),
                name=mol.name,
                sub=mol.sub,
                formula=mol.formula,
                coord_tag=getattr(mol, "coord_tag", ""),
                extra_labels=list(getattr(mol, "extra_labels", []) or []),
                bracket_charge=getattr(mol, "bracket_charge", ""),
            )
            units[sp_idx] = Unit(
                mol=new_mol,
                smiles=u.smiles,
                source=u.source,
                formula=u.formula,
                mw=u.mw,
                warnings=list(u.warnings),
                is_placeholder=u.is_placeholder,
                query=u.query,
            )
    return units


def _unit_visual_x_span(
    frag_item: _FragmentSceneItem | None,
    pgeom: _PlacedUnitGeom | None,
    fallback: Rect,
    *,
    scale: float = 1.0,
) -> tuple[float, float]:
    """返回片段的真实可见水平范围 (vis_left, vis_right)，用于 `+` 号视觉严格居中（不含裸碳虚设填充）。"""
    if frag_item is None or pgeom is None or not pgeom.mol.atoms:
        return (fallback.left, fallback.right)
    xs_l: list[float] = []
    xs_r: list[float] = []
    for i, a in enumerate(pgeom.mol.atoms):
        xs_l.append(a.x)
        xs_r.append(a.x)
        lb = pgeom.atom_label_boxes.get(i)
        if lb is not None:
            xs_l.append(lb.left)
            xs_r.append(lb.right)
    for g in frag_item.frag_graphics:
        if g.symbol_type in ("Plus", "Minus"):
            half_w = 2.8 * scale
        elif g.symbol_type in ("CirclePlus", "CircleMinus"):
            half_w = 4.5 * scale
        else:
            half_w = 2.0 * scale
        xs_l.append(g.cx - half_w)
        xs_r.append(g.cx + half_w)
    if not xs_l:
        return (fallback.left, fallback.right)
    return (min(xs_l), max(xs_r))


def _build_stage_scene(
    stage: MechStageSpec,
    fs: float,
    native_labels: bool,
    preset: StylePreset,
    eff_bl: float,
    *,
    sep_pad: float = 10.0,
    res_arrow_len: float = 36.0,
    res_gap_override: float | None = None,
    charge_style: str = "superscript",
    is_closed_shell_ts: bool = False,
) -> _StageScene:
    """单阶段纯几何 SceneGraph 构建器（一次建图完成测量、弯箭头避障与方括号包裹，零 dummy XML）。"""
    eff_cs = normalize_charge_style(charge_style) or "superscript"
    kind = normalize_mech_stage_kind(stage.kind)
    has_bracket = kind in ("ts", "resonance")
    is_ts = kind == "ts"
    eff_bchg = _effective_bracket_charge(stage, charge_style=eff_cs)
    routed_annots = _route_stage_annotations(stage, is_ts=is_ts)
    arrow_occ_by_sp = _extract_stage_arrow_occupied_dirs(stage)

    has_overlays = bool(
        routed_annots
        or any((not u.is_placeholder) and any(a.charge or a.radical for a in u.mol.atoms) for u in stage.units)
    )
    res_gap = res_gap_override if res_gap_override is not None else (12.0 if has_overlays else 10.0)
    plus_w = max(7.0, text_width("+", fs + 0.5))
    plus_slot = 2.0 * sep_pad + plus_w
    plus_y = preset.ratio("plus_baseline_factor_fs", 0.36) * fs
    item_gap = 12.0

    # 1. 为每个物种单次构建纯几何片段（局部坐标原点），零重复建图
    aligned_units = _align_exocyclic_curved_arrow_bonds(stage, eff_bl)
    unit_rects = [_unit_struct_rect(u) for u in aligned_units]
    built_units: list[tuple[Unit, Rect, _FragmentSceneItem | None, list, Rect, _PlacedUnitGeom | None]] = []
    for sp_idx, (u, ur) in enumerate(zip(aligned_units, unit_rects)):
        if u.is_placeholder or not u.mol.atoms:
            built_units.append((u, ur, None, [], ur, None))
        else:
            frag_item, ov_items, cbox, pgeom = _build_fragment_scene(
                u.mol,
                0.0,
                0.0,
                fs,
                native_labels,
                preset,
                eff_bl,
                species_index=sp_idx,
                is_ts=is_ts,
                is_closed_shell_ts=is_closed_shell_ts,
                has_bracket_charge=bool(eff_bchg),
                show_formal_charges=stage.show_formal_charges,
                show_radicals=stage.show_radicals,
                extra_annotations=routed_annots.get(sp_idx, []),
                prefer_ho_left=(kind == "species" and sp_idx == 0 and len(stage.units) >= 2),
                charge_style=eff_cs,
                arrow_occupied_dirs=arrow_occ_by_sp.get(sp_idx),
            )
            built_units.append((u, ur, frag_item, ov_items, cbox, pgeom))

    raw_coeffs = list(getattr(stage, "unit_coeffs", None) or [])
    unit_coeffs = [
        max(1, int(raw_coeffs[i])) if i < len(raw_coeffs) and raw_coeffs[i] is not None else 1
        for i in range(len(built_units))
    ]
    coeff_gap = max(3.0, 0.24 * eff_bl)
    coeff_y = preset.ratio("plus_baseline_factor_fs", 0.36) * fs
    coeff_infos: list[tuple[str, float, float]] = []
    for c in unit_coeffs:
        if c > 1:
            ct = str(c)
            cw = text_width(ct, fs)
            coeff_infos.append((ct, cw, cw + coeff_gap))
        else:
            coeff_infos.append(("", 0.0, 0.0))

    unit_boxes = [entry[4] for entry in built_units]
    total_unit_w = sum(b.width + coeff_infos[i][2] for i, b in enumerate(unit_boxes))
    if kind == "resonance" and len(stage.units) >= 2:
        inner_w = total_unit_w + (len(unit_boxes) - 1) * (res_arrow_len + 2.0 * res_gap)
    elif kind == "species" and len(stage.units) >= 2:
        inner_w = total_unit_w + (len(unit_boxes) - 1) * plus_slot
    else:
        inner_w = total_unit_w + max(0, len(unit_boxes) - 1) * item_gap

    mark_dx = preset.ratio("bracket_mark_dx_bl", 0.20) * eff_bl
    bchg_after_ts_dx = max(mark_dx + max(6.2, 0.62 * fs), preset.ratio("bracket_charge_dx_after_ts_bl", 0.56) * eff_bl)
    if has_bracket:
        if is_ts and eff_bchg:
            right_mark_pad = bchg_after_ts_dx + 6.8
        elif is_ts or eff_bchg:
            right_mark_pad = mark_dx + 6.7
        else:
            right_mark_pad = 0.0
    else:
        right_mark_pad = 0.0

    content_cx = -right_mark_pad / 2.0
    cur_x = content_cx - inner_w / 2.0

    items: list = []
    inner_bbox: Rect | None = None
    placed_geoms: list[_PlacedUnitGeom] = []
    extra_ca_obstacles: list[Rect] = []
    stage_warnings: list[str] = []

    bl_scale = eff_bl / 14.4 if eff_bl > 0.1 else 1.0
    local_vis_spans = [
        (
            _unit_visual_x_span(entry[2], entry[5], entry[4], scale=bl_scale)[0] - coeff_infos[i][2],
            _unit_visual_x_span(entry[2], entry[5], entry[4], scale=bl_scale)[1],
        )
        for i, entry in enumerate(built_units)
    ]

    for sp_idx, (u, ur, frag_item, ov_items, ub, pgeom) in enumerate(built_units):
        coeff_txt, coeff_w, prefix_w = coeff_infos[sp_idx]
        cur_dx = 0.0
        if frag_item is None or pgeom is None:
            body_x = cur_x + prefix_w
            u_cx = body_x + ur.width / 2.0
            disp = f"[{_format_chem_label(u.name) or 'Species'}]"
            items.append(
                _RichTextSceneItem(
                    kind="rich",
                    x=u_cx,
                    y=3.0,
                    text=disp,
                    fs=fs,
                    just="Center",
                    base_face=1,
                )
            )
            ubox = Rect(u_cx - ur.width / 2.0, -9.0, u_cx + ur.width / 2.0, 9.0)
            if coeff_txt:
                cx_r = ubox.left - coeff_gap
                items.append(
                    _RichTextSceneItem(
                        kind="plain",
                        x=cx_r,
                        y=coeff_y,
                        text=coeff_txt,
                        fs=fs,
                        just="Right",
                        base_face=0,
                        tag_value="stoich_coeff",
                    )
                )
                coeff_box = Rect(cx_r - coeff_w, coeff_y - fs * 0.80, cx_r, coeff_y + fs * 0.25)
                inner_bbox = coeff_box if inner_bbox is None else inner_bbox.union(coeff_box)
                extra_ca_obstacles.append(coeff_box)
            inner_bbox = ubox if inner_bbox is None else inner_bbox.union(ubox)
            extra_ca_obstacles.append(ubox)
            placed_geoms.append(
                _PlacedUnitGeom(
                    species_index=sp_idx,
                    mol=Mol2D([], []),
                    atom_label_boxes={},
                    overlay_boxes=[],
                    bbox=ubox,
                    is_placeholder=True,
                )
            )
            cur_dx = u_cx - ur.cx
            cur_x = body_x + ur.width
        else:
            dx = (cur_x + prefix_w) - ub.left
            cur_dx = dx
            dy = -ur.cy
            frag_item.shift(dx, dy)
            for ov in ov_items:
                ov.shift(dx, dy)
            pgeom.shift(dx, dy)
            cbox = ub.moved(dx, dy)
            if coeff_txt:
                cx_r = cbox.left - coeff_gap
                items.append(
                    _RichTextSceneItem(
                        kind="plain",
                        x=cx_r,
                        y=coeff_y,
                        text=coeff_txt,
                        fs=fs,
                        just="Right",
                        base_face=0,
                        tag_value="stoich_coeff",
                    )
                )
                coeff_box = Rect(cx_r - coeff_w, coeff_y - fs * 0.80, cx_r, coeff_y + fs * 0.25)
                inner_bbox = coeff_box if inner_bbox is None else inner_bbox.union(coeff_box)
                extra_ca_obstacles.append(coeff_box)
            items.append(frag_item)
            items.extend(ov_items)
            inner_bbox = cbox if inner_bbox is None else inner_bbox.union(cbox)
            placed_geoms.append(pgeom)
            cur_x = max(cur_x + prefix_w + ub.width, cbox.right)

        if sp_idx < len(built_units) - 1:
            if kind == "resonance":
                ax0 = cur_x + res_gap
                ax1 = ax0 + res_arrow_len
                items.append(
                    _StraightArrowSceneItem(
                        p0=(ax0, 0.0),
                        p1=(ax1, 0.0),
                        arrow_type="resonance",
                        tag_value="resonance_arrow",
                    )
                )
                abox = Rect(ax0, -4.0, ax1, 4.0)
                inner_bbox = abox if inner_bbox is None else inner_bbox.union(abox)
                extra_ca_obstacles.append(abox)
                cur_x = ax1 + res_gap
            elif kind == "species":
                left_vis_right = local_vis_spans[sp_idx][1] + cur_dx
                next_ub = built_units[sp_idx + 1][4]
                next_prefix_w = coeff_infos[sp_idx + 1][2]
                next_vis_offset = (
                    0.0
                    if next_prefix_w > 0.0
                    else (local_vis_spans[sp_idx + 1][0] - next_ub.left)
                )
                next_cbox_left = max(cur_x + plus_slot, left_vis_right + plus_slot - next_vis_offset)
                right_vis_left = next_cbox_left + next_vis_offset
                plus_cx = 0.5 * (left_vis_right + right_vis_left)
                items.append(
                    _RichTextSceneItem(
                        kind="plain",
                        x=plus_cx,
                        y=plus_y,
                        text="+",
                        fs=fs + 0.5,
                        just="Center",
                        base_face=0,
                    )
                )
                pbox = Rect(
                    plus_cx - plus_w / 2.0,
                    plus_y - (fs + 0.5) * 0.80,
                    plus_cx + plus_w / 2.0,
                    plus_y + (fs + 0.5) * 0.25,
                )
                inner_bbox = pbox if inner_bbox is None else inner_bbox.union(pbox)
                extra_ca_obstacles.append(pbox)
                cur_x = next_cbox_left
            else:
                cur_x += item_gap

    if stage.curved_arrows and not is_ts:
        ca_items, ca_bbox, ca_warns = _build_stage_curved_arrows(
            stage.curved_arrows,
            placed_geoms,
            extra_ca_obstacles,
            fs,
            preset=preset,
            eff_bl=eff_bl,
        )
        items.extend(ca_items)
        stage_warnings.extend(ca_warns)
        if ca_bbox is not None:
            inner_bbox = ca_bbox if inner_bbox is None else inner_bbox.union(ca_bbox)

    if inner_bbox is None:
        inner_bbox = Rect(content_cx - 16.0, -12.0, content_cx + 16.0, 12.0)

    struct_bbox = inner_bbox
    bracket_rect: Rect | None = None
    if has_bracket:
        pad_x = (
            preset.ratio("res_bracket_pad_x_bl", 0.49) * eff_bl
            if kind == "resonance"
            else preset.ratio("ts_bracket_pad_x_bl", 0.56) * eff_bl
        )
        pad_y = (
            max(preset.ratio("res_bracket_pad_y_bl", 0.25), 0.38) * eff_bl
            if kind == "resonance"
            else preset.ratio("ts_bracket_pad_y_bl", 0.38) * eff_bl
        )
        bx0 = inner_bbox.left - pad_x
        by0 = inner_bbox.top - pad_y
        bx1 = inner_bbox.right + pad_x
        by1 = inner_bbox.bottom + pad_y
        if by1 - by0 < 26.0:
            mid_y = (by0 + by1) / 2.0
            by0, by1 = mid_y - 13.0, mid_y + 13.0
        if bx1 - bx0 < 38.0:
            mid_x = (bx0 + bx1) / 2.0
            bx0, bx1 = mid_x - 19.0, mid_x + 19.0
        b_rect = Rect(bx0, by0, bx1, by1)
        bracket_rect = b_rect
        items.append(_BracketSceneItem(rect=b_rect, tag_value="ts_bracket" if is_ts else "resonance_bracket"))
        struct_bbox = struct_bbox.union(b_rect)
        content_cx = b_rect.cx

        if is_ts:
            ts_x = bx1 + mark_dx
            ts_y = by0 + fs * 0.65
            items.append(
                _MechSymbolSceneItem(
                    x=ts_x,
                    y=ts_y,
                    symbol_kind="ts",
                    fs=fs,
                    tag_value="ts_mark",
                    just="Left",
                )
            )
            struct_bbox = struct_bbox.union(_symbol_box(ts_x, ts_y, "ts", fs, just="Left"))

        if eff_bchg:
            bc_x = bx1 + (bchg_after_ts_dx if is_ts else (mark_dx + 0.4))
            bc_y = by0 + fs * 0.65
            # 统一括号电荷样式：circled 模式单电荷用 ⊕/⊖，superscript 与多电荷(GR5-01)用裸上标
            bchg_int = _parse_bracket_charge_int(eff_bchg)
            if eff_cs == "circled" and bchg_int in (1, -1):
                bc_disp = "\u2295" if bchg_int == 1 else "\u2296"
                bc_fs = fs
                bc_face = 0
            else:
                bc_disp = eff_bchg
                bc_fs = fs
                bc_face = 64
            items.append(
                _BracketChargeSceneItem(
                    x=bc_x,
                    y=bc_y,
                    text=bc_disp,
                    fs=bc_fs,
                    face=bc_face,
                )
            )
            bc_w = max(8.0, text_width(bc_disp, bc_fs) + 2.0)
            struct_bbox = struct_bbox.union(Rect(bc_x, bc_y - bc_fs, bc_x + bc_w, bc_y + 2.0))
    else:
        content_cx = inner_bbox.cx

    # 居中到局部 x=0 轴，确保后续布局列宽与真实左右边界完全一致、零右溢
    center_dx = -struct_bbox.cx
    if abs(center_dx) > 1e-6:
        for it in items:
            it.shift(center_dx, 0.0)
        struct_bbox = struct_bbox.moved(center_dx, 0.0)
        if bracket_rect is not None:
            bracket_rect = bracket_rect.moved(center_dx, 0.0)
        content_cx += center_dx

    max_caption_w = max(150.0, struct_bbox.width + 36.0)
    eff_sublabel = stage.sublabel
    if kind == "resonance" and eff_sublabel and ("↔" in eff_sublabel or "<->" in eff_sublabel) and any(
        ch in eff_sublabel for ch in ("=", "(", "[")
    ):
        eff_sublabel = ""
    caption_lines = _wrap_stage_caption_lines(stage.label, eff_sublabel, fs, max_caption_w)
    lbl_w = max(
        (text_width(ln, fs if is_prim else max(7.0, fs - 1.0)) for ln, is_prim in caption_lines),
        default=0.0,
    )

    total_w = max(24.0, struct_bbox.width, lbl_w)
    if has_bracket:
        top_span = max(14.0, -struct_bbox.top) + 4.0
        bot_base = max(13.0, struct_bbox.bottom)
    else:
        top_span = max(10.0, -struct_bbox.top + 4.0)
        bot_base = max(10.0, struct_bbox.bottom + 2.0)

    if caption_lines:
        bot_span = bot_base + 10.0 + fs + (len(caption_lines) - 1) * (fs + 2.5) + 4.0
    else:
        bot_span = bot_base + 4.0

    return _StageScene(
        stage=stage,
        items=items,
        struct_bbox=struct_bbox,
        bbox=struct_bbox,
        content_cx=content_cx,
        width=total_w,
        top_span=top_span,
        bot_base=bot_base,
        bot_span=bot_span,
        caption_lines=caption_lines,
        fs=fs,
        warnings=stage_warnings,
        bracket_rect=bracket_rect,
    )


def _build_arrow_with_conditions_scene(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    aspec: _ArrowSpec,
    cfs: float,
    *,
    obstacle_rects: list[Rect] | None = None,
    stage_rects: list[Rect] | None = None,
    fork_mid_y: float | None = None,
) -> tuple[list, Rect, list[Rect]]:
    """在纯几何空间构建阶段间反应箭头与上下条件文本 SceneGraph 节点（斜箭头自动避开相邻阶段标题框并保持分支归属隔离）。"""
    items: list = [_StraightArrowSceneItem(p0=(x0, y0), p1=(x1, y1), arrow_type=aspec.arrow_type)]
    rect = Rect(min(x0, x1), min(y0, y1) - 4.0, max(x0, x1), max(y0, y1) + 4.0)
    mx = (x0 + x1) / 2.0
    my = (y0 + y1) / 2.0
    label_boxes_out: list[Rect] = []

    if abs(y1 - y0) <= 2.0:
        if aspec.above_lines:
            base_ab = my - (aspec.shaft_pad + 5.5)
            n_ab = len(aspec.above_lines)
            for li, line_txt in enumerate(aspec.above_lines):
                ly = base_ab - (n_ab - 1 - li) * aspec.line_h
                items.append(_RichTextSceneItem(kind="condition", x=mx, y=ly, text=line_txt, fs=cfs, just="Center"))
                lw = text_width(line_txt, cfs)
                tb = Rect(mx - lw / 2.0, ly - cfs, mx + lw / 2.0, ly + 2.0)
                label_boxes_out.append(tb)
                rect = rect.union(tb)
        if aspec.below_lines:
            base_bl = my + (aspec.shaft_pad + 11.5)
            for li, line_txt in enumerate(aspec.below_lines):
                ly = base_bl + li * aspec.line_h
                items.append(_RichTextSceneItem(kind="condition", x=mx, y=ly, text=line_txt, fs=cfs, just="Center"))
                lw = text_width(line_txt, cfs)
                tb = Rect(mx - lw / 2.0, ly - cfs, mx + lw / 2.0, ly + 2.0)
                label_boxes_out.append(tb)
                rect = rect.union(tb)
        return items, rect, label_boxes_out

    dx, dy = x1 - x0, y1 - y0
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = dy / length, -dx / length
    if ny > 0:
        nx, ny = -nx, -ny
    obs_list = list(obstacle_rects or ())
    st_list = list(stage_rects) if stage_rects is not None else obs_list
    placed_boxes: list[Rect] = []

    def _box_hits_shaft(tb: Rect, pad: float = 1.6) -> bool:
        ex = Rect(tb.left - pad, tb.top - pad, tb.right + pad, tb.bottom + pad)
        for k in range(15):
            t_s = k / 14.0
            sx_p = x0 + t_s * dx
            sy_p = y0 + t_s * dy
            if ex.left <= sx_p <= ex.right and ex.top <= sy_p <= ex.bottom:
                return True
        return False

    def _place_diag_line(line_txt: str, sx: float, sy: float, is_above: bool, stack_idx: int) -> None:
        nonlocal rect
        lw = max(8.0, text_width(line_txt, cfs))
        is_inner = (dy < 0.0 and not is_above) or (dy > 0.0 and is_above)
        base_gap = (aspec.shaft_pad + 2.8) if is_inner else (aspec.shaft_pad + 6.0)
        t_pref = 0.44 if is_inner else 0.50
        if sx < -0.15:
            pref_just = "Right"
        elif sx > 0.15:
            pref_just = "Left"
        else:
            pref_just = "Center"

        def _make_cand(t_frac: float, extra_p: float, just_c: str) -> tuple[float, float, Rect]:
            ax_t = x0 + t_frac * dx
            ay_t = y0 + t_frac * dy
            base_g = base_gap + extra_p
            eff_gap = (base_g + (lw / 2.0) * abs(sx)) if just_c == "Center" else base_g
            lx = ax_t + sx * eff_gap
            ay_n = ay_t + sy * eff_gap
            if is_above:
                ly = ay_n - (1.5 if is_inner else 2.0) - stack_idx * aspec.line_h
            else:
                ly = ay_n + cfs + stack_idx * aspec.line_h
            if just_c == "Right":
                tb = Rect(lx - lw, ly - cfs, lx, ly + 2.0)
            elif just_c == "Left":
                tb = Rect(lx, ly - cfs, lx + lw, ly + 2.0)
            else:
                tb = Rect(lx - lw / 2.0, ly - cfs, lx + lw / 2.0, ly + 2.0)
            return lx, ly, tb

        def _cand_cost(
            t_frac: float, extra_p: float, just_c: str, tb: Rect
        ) -> tuple[int, int, float, float, float, float]:
            hit_shaft = 1 if _box_hits_shaft(tb, pad=1.8) else 0
            ov_area = 0.0
            stage_clr_pen = 0.0
            for ob in obs_list:
                pad_ob = Rect(ob.left - 2.0, ob.top - 2.0, ob.right + 2.0, ob.bottom + 2.0)
                ov_area += tb.overlap_area(pad_ob)
            for sr in st_list:
                # 若与上游/下游阶段框在纵向上临近，强制要求水平净空 >= 12.0 pt，杜绝分支标签贴字
                if tb.bottom > sr.top - 6.0 and tb.top < sr.bottom + 6.0:
                    h_gap = max(sr.left - tb.right, tb.left - sr.right)
                    if h_gap < 12.0:
                        stage_clr_pen += (12.0 - max(0.0, h_gap)) * 20.0
            for pb in placed_boxes:
                pad_pb = Rect(pb.left - 1.5, pb.top - 1.5, pb.right + 1.5, pb.bottom + 1.5)
                ov_area += tb.overlap_area(pad_pb)
            mid_viol = 0.0
            if fork_mid_y is not None and is_inner:
                if dy < 0.0:
                    mid_viol = max(0.0, tb.bottom - (fork_mid_y - 1.5))
                else:
                    mid_viol = max(0.0, (fork_mid_y + 1.5) - tb.top)
            hard_ov = 1 if ov_area > 0.0 else 0
            dist_pen = abs(t_frac - t_pref) * 32.0 + extra_p * 1.5 + (0.0 if just_c == pref_just else 6.0)
            return (
                hit_shaft,
                hard_ov,
                round(ov_area, 2),
                round(mid_viol, 2),
                round(stage_clr_pen, 2),
                round(dist_pen, 2),
            )

        lx0, ly0, tb0 = _make_cand(t_pref, 0.0, pref_just)
        c0 = _cand_cost(t_pref, 0.0, pref_just, tb0)
        best_choice = (c0, lx0, ly0, pref_just, tb0)
        if c0[0] > 0 or c0[1] > 0 or c0[3] > 0.0 or c0[4] > 0.0:
            just_pool = (
                [pref_just]
                if (c0[0] == 0 and c0[1] == 0 and c0[3] == 0.0 and c0[4] == 0.0)
                else [pref_just] + [j for j in ("Center", "Left", "Right") if j != pref_just]
            )
            for t_f in (0.48, 0.44, 0.40, 0.36, 0.32, 0.52, 0.56, 0.62, 0.26, 0.68, 0.22, 0.74):
                for ep in (0.0, 2.0, 4.5, 8.0, 12.0, 16.0, 22.0):
                    for jc in just_pool:
                        lx, ly, tb = _make_cand(t_f, ep, jc)
                        sc = _cand_cost(t_f, ep, jc, tb)
                        if sc < best_choice[0]:
                            best_choice = (sc, lx, ly, jc, tb)
        _, fx, fy, fjust, ftb = best_choice
        items.append(_RichTextSceneItem(kind="condition", x=fx, y=fy, text=line_txt, fs=cfs, just=fjust))
        placed_boxes.append(ftb)
        label_boxes_out.append(ftb)
        rect = rect.union(ftb)

    if aspec.above_lines:
        n_ab = len(aspec.above_lines)
        for li, line_txt in enumerate(aspec.above_lines):
            _place_diag_line(line_txt, nx, ny, True, n_ab - 1 - li)
    if aspec.below_lines:
        for li, line_txt in enumerate(aspec.below_lines):
            _place_diag_line(line_txt, -nx, -ny, False, li)
    return items, rect, label_boxes_out
