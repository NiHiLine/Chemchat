"""单物种分子片段 SceneGraph 构图引擎（含原子叠符、部分键与配位标签）。"""
from __future__ import annotations

import math

from ..cdxml import _cdxml_atom_label_text, _custom_label_just, _needs_nickname_wrapper
from ..chem2d import expand_starved_labeled_bonds
from ..ir import normalize_charge_style
from ..labels import H_FIRST_WHEN_ISOLATED, compute_labels, isolated_atom_formula, needs_label
from ..model import (
    Atom2D,
    Bond2D,
    Mol2D,
    Rect,
    bond_xml_order_display,
)
from ..selfcheck import _SYMBOLS
from ..styles import StylePreset
from ..tidy import text_width
from .model import MechAnnotationSpec
from .overlays import (
    _atom_label_box,
    _boxes_overlap,
    _charge_sign_str,
    _collect_atom_overlays,
    _dist_to_rect,
    _expand_partial_bond_spans,
    _explicit_carbon_labels,
    _overlay_directions,
    _symbol_box,
)
from .scene_items import (
    _AtomNodeScene,
    _BracketChargeSceneItem,
    _BracketSceneItem,
    _FragmentSceneItem,
    _MechSymbolSceneItem,
    _PlacedUnitGeom,
    _RichTextSceneItem,
    _SymbolGraphicScene,
)


def _build_fragment_scene(
    mol: Mol2D,
    dx: float,
    dy: float,
    fs: float,
    native_labels: bool,
    preset: StylePreset,
    eff_bl: float,
    *,
    species_index: int = 0,
    is_ts: bool = False,
    is_closed_shell_ts: bool = False,
    has_bracket_charge: bool = False,
    show_formal_charges: bool = True,
    show_radicals: bool = True,
    extra_annotations: list[MechAnnotationSpec] | None = None,
    prefer_ho_left: bool = False,
    charge_style: str = "superscript",
    arrow_occupied_dirs: dict[int, list[tuple[float, float]]] | None = None,
) -> tuple[_FragmentSceneItem, list, Rect, _PlacedUnitGeom]:
    """在纯几何坐标系中构建单个分子的 SceneGraph 节点（无 XML 拼接、无 dummy ID）。"""
    eff_cs = normalize_charge_style(charge_style) or "superscript"
    n = len(mol.atoms)
    work_atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=a.x,
            y=a.y,
            h=a.h,
            charge=a.charge,
            radical=a.radical,
            atom_map=a.atom_map,
            isotope=getattr(a, "isotope", 0),
            color=getattr(a, "color", None),
            label=getattr(a, "label", ""),
            ignore_warnings=getattr(a, "ignore_warnings", False),
        )
        for a in mol.atoms
    ]
    coord_tag = (getattr(mol, "coord_tag", "") or "").strip()
    extra_mol_labels = list(getattr(mol, "extra_labels", []) or [])
    mol_bchg = (getattr(mol, "bracket_charge", "") or "").strip().replace("-", "\u2212")
    work_mol = Mol2D(
        work_atoms,
        list(mol.bonds),
        name=mol.name,
        sub=mol.sub,
        formula=mol.formula,
        coord_tag=coord_tag,
        extra_labels=extra_mol_labels,
        bracket_charge=mol_bchg,
    )

    has_nbrs = [False] * n
    has_cov_nbrs = [False] * n
    for b in work_mol.bonds:
        has_nbrs[b.a] = has_nbrs[b.b] = True
        if not b.partial:
            has_cov_nbrs[b.a] = has_cov_nbrs[b.b] = True

    per_atom, unmapped, suppressed_charge_atoms, suppressed_radical_atoms = _collect_atom_overlays(
        work_mol,
        species_index=species_index,
        is_ts=is_ts,
        is_closed_shell_ts=is_closed_shell_ts,
        has_bracket_charge=has_bracket_charge,
        show_formal_charges=show_formal_charges,
        show_radicals=show_radicals,
        extra_annotations=list(extra_annotations or ()),
        charge_style=eff_cs,
    )

    if not getattr(work_mol, "coord_tag", "") and not any(b.partial for b in work_mol.bonds):
        expand_starved_labeled_bonds(
            work_mol,
            bond_length=eff_bl,
            label_size=fs,
            label_font=preset.label_font,
            margin_width=1.6 * (eff_bl / 14.4),
        )

    labels = compute_labels(work_mol, fs)
    explicit_c_labels = _explicit_carbon_labels(work_mol, fs)
    atom_label_boxes: dict[int, Rect | None] = {}
    for i, a in enumerate(work_mol.atoms):
        ax, ay = a.x + dx, a.y + dy
        eff_q = 0 if i in suppressed_charge_atoms else a.charge
        custom_lbl = (getattr(a, "label", "") or "").strip()
        if custom_lbl:
            c_just = _custom_label_just(work_mol, i)
            lb = _atom_label_box(
                ax,
                ay,
                a,
                has_nbrs[i],
                (custom_lbl, c_just, 0.0),
                fs,
                native_labels=native_labels,
                force_label=True,
                has_cov_nbr=has_nbrs[i],
                charge_style=eff_cs,
                eff_charge=eff_q,
            )
        elif i in explicit_c_labels:
            lb = _atom_label_box(
                ax,
                ay,
                a,
                has_nbrs[i],
                explicit_c_labels[i],
                fs,
                native_labels=native_labels,
                force_label=True,
                has_cov_nbr=has_nbrs[i],
                charge_style=eff_cs,
                eff_charge=eff_q,
            )
        else:
            lbl_info = labels.get(i)
            # 当单原子非氢带电杂原子在 superscript 模式以 Left 输出（如 O−）时，框对齐与输出保持一致
            if lbl_info is not None and eff_q and eff_cs == "superscript" and a.h == 0 and lbl_info[1] == "Right":
                lbl_info = (lbl_info[0], "Left", lbl_info[2])
            lb = _atom_label_box(
                ax,
                ay,
                a,
                has_nbrs[i],
                lbl_info,
                fs,
                native_labels=native_labels,
                has_cov_nbr=has_nbrs[i],
                charge_style=eff_cs,
                eff_charge=eff_q,
            )
        atom_label_boxes[i] = lb

    pb_pad = max(3.0, preset.ratio("partial_bond_label_pad_bl", 0.21) * eff_bl)
    pb_min_dash = max(10.8, preset.ratio("partial_bond_min_visible_bl", 0.76) * eff_bl, 3.5 * preset.hash_spacing)
    _expand_partial_bond_spans(
        work_mol,
        dx,
        dy,
        atom_label_boxes,
        pad=pb_pad,
        min_dash=pb_min_dash,
        bare_exit=1.2,
    )

    frag_bbox: Rect | None = None
    for i, a in enumerate(work_mol.atoms):
        ax, ay = a.x + dx, a.y + dy
        lb = atom_label_boxes[i]
        atom_rect = lb if lb is not None else Rect(ax - 1.5, ay - 1.5, ax + 1.5, ay + 1.5)
        frag_bbox = atom_rect if frag_bbox is None else frag_bbox.union(atom_rect)
    if frag_bbox is None:
        frag_bbox = Rect(dx - 1.5, dy - 1.5, dx + 1.5, dy + 1.5)
    has_partial = any(b.partial for b in work_mol.bonds)

    frag_tag_value: str | None = None
    if is_ts or has_partial:
        frag_tag_value = "ts_fragment"
    elif any((a.radical > 0 and idx_r not in suppressed_radical_atoms) for idx_r, a in enumerate(work_mol.atoms)) and n == 1:
        frag_tag_value = "radical_fragment"

    atom_nodes: list[_AtomNodeScene] = []
    atom_map_coords: dict[int, tuple[float, float]] = {}
    ho_left_atoms: set[int] = set()
    charge_sym_centers: dict[int, tuple[float, float]] = {}
    dative_atoms = {
        idx for b in work_mol.bonds
        if not b.partial and bond_xml_order_display(b)[0] == "dative"
        for idx in (b.a, b.b)
    }
    first_nbr: dict[int, int] = {}
    for b in work_mol.bonds:
        first_nbr.setdefault(b.a, b.b)
        first_nbr.setdefault(b.b, b.a)

    for i, a in enumerate(work_mol.atoms):
        ax, ay = a.x + dx, a.y + dy
        if a.atom_map > 0:
            atom_map_coords[a.atom_map] = (ax, ay)

        overlays_i = per_atom.get(i, ())
        eff_charge = 0 if i in suppressed_charge_atoms else a.charge
        eff_radical = 0 if i in suppressed_radical_atoms else a.radical
        custom_lbl = (getattr(a, "label", "") or "").strip()
        has_circled_charge = any(sym in ("plus_circle", "minus_circle") for sym, _ in overlays_i)
        has_bare_charge_ov = any(sym in ("plus_bare", "minus_bare", "multi_charge") for sym, _ in overlays_i)
        has_radical_ov = any(sym == "radical" for sym, _ in overlays_i)
        use_native_charge_sym = (abs(eff_charge) == 1) and (
            (eff_charge > 0 and any(sym in ("plus_circle", "plus_bare") for sym, _ in overlays_i))
            or (eff_charge < 0 and any(sym in ("minus_circle", "minus_bare") for sym, _ in overlays_i))
        )

        is_isolated_carbon = (a.z == 6 and not has_nbrs[i])
        is_isolated_h_first = (not has_nbrs[i] and a.h >= 1 and a.z in H_FIRST_WHEN_ISOLATED)
        is_ho_left_nuc = bool(prefer_ho_left and a.z == 8 and a.h == 1 and a.charge == -1 and not has_nbrs[i])
        if is_ho_left_nuc:
            ho_left_atoms.add(i)
        is_ts_hetero_with_h = ((is_ts or has_partial) and a.z != 6 and a.h > 0)
        is_walden_left_nu = bool(
            a.z != 6
            and a.h > 0
            and has_nbrs[i]
            and i in labels
            and labels[i][1] == "Right"
            and any(
                work_mol.atoms[b.b if b.a == i else b.a].z == 6
                and any(
                    work_mol.atoms[b2.b if b2.a == (b.b if b.a == i else b.a) else b2.a].z == 1
                    for b2 in work_mol.bonds
                    if not b2.partial and (b2.a == (b.b if b.a == i else b.a) or b2.b == (b.b if b.a == i else b.a))
                )
                for b in work_mol.bonds
                if not b.partial and (b.a == i or b.b == i)
            )
        )
        is_explicit_carbon = (i in explicit_c_labels)

        include_element = (a.z != 6 or is_isolated_carbon or is_explicit_carbon)
        bare_carbon_charged = (
            a.z == 6 and has_nbrs[i] and eff_charge != 0 and not is_explicit_carbon and not custom_lbl
        )
        include_charge = bool(
            eff_charge and not (bare_carbon_charged and (has_circled_charge or has_bare_charge_ov) and not use_native_charge_sym)
        )
        ignore_warnings = bool(
            getattr(a, "ignore_warnings", False)
            or is_ts
            or has_partial
            or has_radical_ov
            or bare_carbon_charged
            or is_explicit_carbon
            or bool(custom_lbl)
            or (is_isolated_h_first and eff_charge != 0)
            or (eff_charge != 0 and (has_circled_charge or has_bare_charge_ov))
        )
        node_tag_values: list[str] = []
        if bare_carbon_charged and (has_circled_charge or has_bare_charge_ov):
            node_tag_values.append(f"charge_host:{eff_charge:+d}")
        if has_radical_ov:
            node_tag_values.append(f"radical_atom:{max(1, eff_radical)}")

        exp_text: str | None = None
        exp_just = "Left"
        include_nh = False
        need_superscript_label = bool(
            show_formal_charges
            and eff_charge != 0
            and not bare_carbon_charged
            and not use_native_charge_sym
        )
        show_exp_chg = need_superscript_label

        if custom_lbl:
            exp_text = custom_lbl
            exp_just = _custom_label_just(work_mol, i)
        elif native_labels:
            if is_explicit_carbon:
                exp_text, exp_just, _ = explicit_c_labels[i]
            elif is_ho_left_nuc:
                exp_text, exp_just = "HO", "Left"
            elif is_isolated_h_first:
                sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
                exp_text = isolated_atom_formula(a.z, sym, a.h)
                exp_just = "Left"
            elif need_superscript_label:
                if i in labels and has_nbrs[i]:
                    exp_text, exp_just, _ = labels[i]
                    if a.h == 0 and exp_just == "Right":
                        exp_just = "Left"
                else:
                    sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
                    exp_text = isolated_atom_formula(a.z, sym, a.h) if not has_nbrs[i] else (f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym))
                    exp_just = "Left"
            elif is_isolated_carbon or is_ts_hetero_with_h or is_walden_left_nu:
                if is_isolated_carbon:
                    sym = a.symbol or "C"
                    exp_text = isolated_atom_formula(a.z, sym, a.h)
                    exp_just = "Left"
                elif i in labels:
                    exp_text, exp_just, _ = labels[i]
                else:
                    sym = a.symbol or (_SYMBOLS[a.z - 1] if 1 <= a.z <= len(_SYMBOLS) else "X")
                    exp_text = f"{sym}H{a.h}" if a.h > 1 else (f"{sym}H" if a.h == 1 else sym)
                    exp_just = "Left"
            elif needs_label(a, has_nbrs[i]):
                include_nh = True
        else:
            if is_explicit_carbon:
                exp_text, exp_just, _ = explicit_c_labels[i]
            elif i in labels and not bare_carbon_charged:
                exp_text, exp_just, _ = labels[i]
                if need_superscript_label and a.h == 0 and exp_just == "Right":
                    exp_just = "Left"

        if exp_text is not None and not has_nbrs[i]:
            exp_just = "Left"

        if show_exp_chg and exp_text is not None:
            lb_i = atom_label_boxes.get(i)
            if lb_i is not None:
                charge_sym_centers[i] = (lb_i.right - fs * 0.22, lb_i.top + fs * 0.16)

        use_nick = bool(custom_lbl) and _needs_nickname_wrapper(
            _cdxml_atom_label_text(custom_lbl, exp_just),
            has_dative_bond=(i in dative_atoms),
        )
        nb_i = first_nbr.get(i)
        nick_nbr = ((work_mol.atoms[nb_i].x + dx, work_mol.atoms[nb_i].y + dy) if nb_i is not None else None)

        atom_nodes.append(
            _AtomNodeScene(
                atom_idx=i,
                x=ax,
                y=ay,
                z=a.z,
                h=a.h,
                radical=eff_radical,
                atom_map=a.atom_map,
                eff_charge=eff_charge,
                include_element=include_element,
                include_charge=include_charge,
                ignore_warnings=ignore_warnings,
                include_num_hydrogens=include_nh,
                node_tag_values=node_tag_values,
                explicit_label_text=exp_text,
                explicit_label_just=exp_just,
                explicit_label_show_charge=show_exp_chg,
                fs=fs,
                isotope=int(getattr(a, "isotope", 0) or 0),
                use_nickname_wrapper=use_nick,
                nick_nbr_xy=nick_nbr,
            )
        )

    covalent_bonds: list[Bond2D] = []
    partial_bonds_list: list[Bond2D] = []
    frag_graphics: list[_SymbolGraphicScene] = []
    overlay_items: list = []
    combined_rect = frag_bbox

    for b in work_mol.bonds:
        if b.partial:
            partial_bonds_list.append(b)
            pa = work_mol.atoms[b.a]
            pb = work_mol.atoms[b.b]
            combined_rect = combined_rect.union(
                Rect(
                    min(pa.x + dx, pb.x + dx),
                    min(pa.y + dy, pb.y + dy),
                    max(pa.x + dx, pb.x + dx),
                    max(pa.y + dy, pb.y + dy),
                )
            )
        else:
            covalent_bonds.append(b)

    placed_frag_boxes: list[Rect] = []
    placed_frag_owners: list[tuple[Rect, tuple[int, int] | None]] = []
    scale = fs / 10.0

    for idx, ovs in per_atom.items():
        a = work_mol.atoms[idx]
        ax, ay = a.x + dx, a.y + dy
        eff_charge = 0 if idx in suppressed_charge_atoms else a.charge
        lbl_box = atom_label_boxes[idx]
        occ_i = (arrow_occupied_dirs or {}).get(idx, ())
        ov_dirs = _overlay_directions(work_mol, idx, ovs, has_nbrs[idx], lbl_box, fs, occupied_dirs=occ_i)
        placed_atom_boxes: list[Rect] = []

        all_nbr_dirs: list[tuple[float, float]] = []
        for b in work_mol.bonds:
            if b.a == idx or b.b == idx:
                nb = work_mol.atoms[b.b if b.a == idx else b.a]
                dx_nb, dy_nb = nb.x - a.x, nb.y - a.y
                d_nb = math.hypot(dx_nb, dy_nb)
                if d_nb > 1e-4:
                    all_nbr_dirs.append((dx_nb / d_nb, dy_nb / d_nb))

        for (sym, pos_hint), (dux, duy) in zip(ovs, ov_dirs):
            native_spec: tuple[str, float, str, str] | None = None
            if sym == "plus_circle" and eff_charge == 1:
                native_spec = ("CirclePlus", 5.8 * scale, "Charge", "charge:plus_circle")
            elif sym == "minus_circle" and eff_charge == -1:
                native_spec = ("CircleMinus", 5.8 * scale, "Charge", "charge:minus_circle")
            elif sym == "plus_bare" and eff_charge == 1:
                native_spec = ("Plus", 4.5 * scale, "Charge", "charge:plus_bare")
            elif sym == "minus_bare" and eff_charge == -1:
                native_spec = ("Minus", 4.5 * scale, "Charge", "charge:minus_bare")

            if native_spec is not None:
                stype, sym_r, rep_attr, tag_val = native_spec
                is_single_char_lbl = lbl_box is not None and lbl_box.width <= fs * 0.92
                sym_half = 3.4 * scale
                step = 0.5 * scale
                if not has_nbrs[idx] and lbl_box is not None and stype in ("CirclePlus", "CircleMinus"):
                    # 孤立离子统一相对标签顶缘高度，保证同行离子（OH-/Br-）电荷高度差 <= 0.5pt 且与标签外框净空充足
                    ox = lbl_box.right + 5.0 * scale
                    oy = lbl_box.top - 2.6 * scale
                    for _ in range(24):
                        sbox = Rect(ox - sym_half, oy - sym_half, ox + sym_half, oy + sym_half)
                        hit_prev = any(_boxes_overlap(sbox, pb, pad=1.5) for pb in placed_atom_boxes)
                        if not hit_prev:
                            break
                        ox += 1.2 * scale
                elif lbl_box is not None and stype in ("Plus", "Minus"):
                    # 无圈原生 Plus/Minus 上标：紧贴标签右上角（同行孤立离子 HO−/Br− 共享精确 top+1.4*scale 高度，零警告）
                    ur_clear = all(nx * 0.78 + ny * (-0.62) < 0.55 for nx, ny in all_nbr_dirs)
                    ul_clear = all(nx * (-0.78) + ny * (-0.62) < 0.55 for nx, ny in all_nbr_dirs)
                    if not has_nbrs[idx] or ur_clear:
                        ox = lbl_box.right + (2.2 if not has_nbrs[idx] else 1.8) * scale
                        oy = lbl_box.top + 1.4 * scale
                        step_x, step_y = 0.9 * scale, 0.0
                    elif ul_clear:
                        ox = lbl_box.left - 1.8 * scale
                        oy = lbl_box.top + 1.4 * scale
                        step_x, step_y = -0.9 * scale, 0.0
                    else:
                        dist = (5.6 if is_single_char_lbl else max(8.2 * scale, fs * 0.82))
                        ox = ax + dux * dist
                        oy = ay + duy * dist
                        step_x, step_y = dux * step, duy * step
                    for _ in range(24):
                        sbox = Rect(ox - 2.2 * scale, oy - 2.2 * scale, ox + 2.2 * scale, oy + 2.2 * scale)
                        hit_prev = any(_boxes_overlap(sbox, pb, pad=1.2) for pb in placed_atom_boxes)
                        if not hit_prev:
                            break
                        ox += step_x
                        oy += step_y
                else:
                    if lbl_box is None:
                        if stype == "Minus" and a.z == 6 and eff_charge < 0 and len(all_nbr_dirs) == 1:
                            dist = 4.5 * scale
                        else:
                            dist = (5.8 if stype in ("Plus", "Minus") else 6.2) * scale
                    elif is_single_char_lbl:
                        dist = 6.0 * scale
                    else:
                        dist = max(9.5 * scale, fs * 0.95)
                    anchor_x = (lbl_box.right - 3.6 * scale) if (idx in ho_left_atoms and lbl_box is not None) else ax
                    ox = anchor_x + dux * dist
                    oy = ay + duy * dist
                    for _ in range(40):
                        sbox = Rect(ox - sym_half, oy - sym_half, ox + sym_half, oy + sym_half)
                        if lbl_box is None:
                            hit_lbl = False
                        elif is_single_char_lbl:
                            hit_lbl = _dist_to_rect(ox, oy, lbl_box) < 2.6 * scale
                        else:
                            hit_lbl = _dist_to_rect(ox, oy, lbl_box) < 5.5 * scale
                        hit_prev = any(_boxes_overlap(sbox, pb, pad=1.5) for pb in placed_atom_boxes)
                        if not hit_lbl and not hit_prev:
                            break
                        ox += dux * step
                        oy += duy * step
                frag_graphics.append(
                    _SymbolGraphicScene(
                        cx=ox,
                        cy=oy,
                        symbol_type=stype,
                        radius=sym_r,
                        attr=rep_attr,
                        target_atom_idx=idx,
                        tag_value=tag_val,
                    )
                )
                charge_sym_centers[idx] = (ox, oy)
                placed_r = (1.6 if stype in ("Plus", "Minus") else 4.2) * scale
                placed_box = Rect(ox - placed_r, oy - placed_r, ox + placed_r, oy + placed_r)
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            if sym == "multi_charge" and abs(eff_charge) >= 2:
                sign_txt = _charge_sign_str(eff_charge)
                dist = 7.5 * scale
                ox = ax + dux * dist
                oy = ay + duy * dist + fs * 0.25
                overlay_items.append(
                    _RichTextSceneItem(
                        kind="plain",
                        x=ox,
                        y=oy,
                        text=sign_txt,
                        fs=fs,
                        just="Center",
                        base_face=64,
                        tag_value=f"charge:{eff_charge:+d}",
                    )
                )
                charge_sym_centers[idx] = (ox, oy - fs * 0.35)
                mc_w = max(8.0, text_width(sign_txt, fs) + 2.0)
                placed_box = Rect(ox - mc_w * 0.5, oy - fs, ox + mc_w * 0.5, oy + 2.0)
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            if sym == "radical":
                is_iso_rad = (not has_nbrs[idx] and lbl_box is not None)
                is_wide_iso_rad = (is_iso_rad and lbl_box.width > fs * 1.3)
                rad_fs = round(fs + 4.0, 1) if is_wide_iso_rad else round(fs + 1.5, 1)
                dot_half = (2.4 if is_iso_rad else 1.7) * scale
                if is_iso_rad:
                    if is_wide_iso_rad:
                        cx_dot = lbl_box.right + 2.2 * scale
                        cy_dot = lbl_box.top + 0.4 * scale
                    else:
                        cx_dot = lbl_box.right + 1.0 * scale
                        cy_dot = lbl_box.top + 0.8 * scale
                    for _ in range(12):
                        dbox = Rect(cx_dot - dot_half, cy_dot - dot_half, cx_dot + dot_half, cy_dot + dot_half)
                        if not any(_boxes_overlap(dbox, pb, pad=1.2) for pb in placed_atom_boxes):
                            break
                        cx_dot += dux * 1.2 * scale
                        cy_dot += duy * 1.2 * scale
                else:
                    dist = (6.4 if lbl_box is None else max(7.2, fs * 0.72)) * scale
                    cx_dot = ax + dux * dist
                    cy_dot = ay + duy * dist
                    for _ in range(16):
                        dbox = Rect(cx_dot - dot_half, cy_dot - dot_half, cx_dot + dot_half, cy_dot + dot_half)
                        hit_lbl = lbl_box is not None and _boxes_overlap(dbox, lbl_box, pad=0.9)
                        hit_prev = any(_boxes_overlap(dbox, pb, pad=1.2) for pb in placed_atom_boxes)
                        if not hit_lbl and not hit_prev:
                            break
                        cx_dot += dux * 1.2 * scale
                        cy_dot += duy * 1.2 * scale
                # 单一真源自由基电子点（GF-04）：a.radical > 0 仅发射原生 Electron 符号，严禁重复发射独立 <t>•</t>
                # 孤立自由基（Br•、Cl•、CH3•）使用 9.5*scale 清晰紧凑实心点（紧贴字母右肩且零重叠）
                if a.radical > 0:
                    frag_graphics.append(
                        _SymbolGraphicScene(
                            cx=cx_dot,
                            cy=cy_dot,
                            symbol_type="Electron",
                            radius=(9.5 if not has_nbrs[idx] else 7.0) * scale,
                            attr="Radical",
                            target_atom_idx=idx,
                            tag_value="radical_rep",
                        )
                    )
                else:
                    ox = cx_dot
                    oy = cy_dot + 0.34 * rad_fs
                    overlay_items.append(
                        _MechSymbolSceneItem(
                            x=ox,
                            y=oy,
                            symbol_kind="radical",
                            fs=rad_fs,
                            tag_value="radical",
                            just="Center",
                        )
                    )
                placed_r = (3.6 if is_iso_rad else 3.0) * scale
                placed_box = Rect(cx_dot - placed_r, cy_dot - placed_r, cx_dot + placed_r, cy_dot + placed_r)
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            if sym in ("delta_plus", "delta_minus"):
                tag_val = f"delta:{sym}"
                ov_fs = max(7.5, fs - 1.0)
                push_x, push_y = dux, duy
                top_clear = all((-ny) < 0.55 for _, ny in all_nbr_dirs)
                bot_clear = all(ny < 0.55 for _, ny in all_nbr_dirs)
                # SN2 三角双锥中心碳：上方有垂直实键 (-90°)、下方为宽 V 形实/虚楔（|nx|>=0.55），δ+ 精准正下方锚定 ax
                bot_v_open = (
                    all(not (ny > 0.80 and abs(nx) < 0.35) for nx, ny in all_nbr_dirs)
                    and all(abs(nx) >= 0.50 for nx, ny in all_nbr_dirs if ny > 0.35)
                )
                all_other_lbls = [
                    ob for oi, ob in atom_label_boxes.items() if oi != idx and ob is not None
                ]
                if pos_hint == "auto" and len(ovs) == 1 and top_clear:
                    ox = ax
                    top_anchor = lbl_box.top if lbl_box is not None else (ay - fs * 0.48)
                    oy = top_anchor - 4.5
                    push_x, push_y = 0.0, -1.0
                elif pos_hint == "auto" and len(ovs) == 1 and bot_clear:
                    ox = ax
                    bot_anchor = lbl_box.bottom if lbl_box is not None else (ay + fs * 0.48)
                    oy = bot_anchor + (ov_fs + 3.5)
                    push_x, push_y = 0.0, 1.0
                elif pos_hint == "auto" and len(ovs) == 1 and bot_v_open:
                    ox = ax
                    bot_h_bots = [
                        max(
                            atom_label_boxes[oi].bottom if atom_label_boxes.get(oi) is not None else (work_mol.atoms[oi].y + dy + 0.45 * fs),
                            work_mol.atoms[oi].y + dy + 0.475 * fs,
                        )
                        for oi, oa in enumerate(work_mol.atoms)
                        if oi != idx and oa.z == 1 and (oa.y - a.y) > 2.0
                    ]
                    oy = ay + max(19.5 * scale, eff_bl * 1.35)
                    if bot_h_bots:
                        oy = max(oy, max(bot_h_bots) + 4.4 * scale + 0.80 * ov_fs)
                    push_x, push_y = 0.0, 1.0
                else:
                    dist = max(13.5, fs * 1.35)
                    ox = ax + dux * dist
                    oy = ay + duy * dist + fs * 0.32
                for _ in range(12):
                    sbox = _symbol_box(ox, oy, sym, ov_fs, just="Center")
                    hit_lbl = lbl_box is not None and _boxes_overlap(sbox, lbl_box, pad=2.0)
                    hit_other = any(_boxes_overlap(sbox, olb, pad=1.2) for olb in all_other_lbls)
                    hit_prev = any(_boxes_overlap(sbox, pb, pad=2.0) for pb in placed_frag_boxes)
                    if not hit_lbl and not hit_other and not hit_prev:
                        break
                    ox += push_x * 2.5
                    oy += push_y * 2.5
                overlay_items.append(
                    _MechSymbolSceneItem(
                        x=ox,
                        y=oy,
                        symbol_kind=sym,
                        fs=ov_fs,
                        tag_value=tag_val,
                        just="Center",
                    )
                )
                placed_box = _symbol_box(ox, oy, sym, ov_fs, just="Center")
                placed_atom_boxes.append(placed_box)
                placed_frag_boxes.append(placed_box)
                placed_frag_owners.append((placed_box, (species_index, idx)))
                combined_rect = combined_rect.union(placed_box)
                continue

            dist = max(11.5, fs * 1.15)
            tag_val = f"charge:{sym}" if sym in ("plus_circle", "minus_circle") else f"annot:{sym}"
            ox = ax + dux * dist
            oy = ay + duy * dist + fs * 0.32
            ov_fs = fs
            for _ in range(12):
                sbox = _symbol_box(ox, oy, sym, ov_fs, just="Center")
                hit_lbl = lbl_box is not None and _boxes_overlap(sbox, lbl_box, pad=2.2)
                hit_prev = any(_boxes_overlap(sbox, pb, pad=1.5) for pb in placed_frag_boxes)
                if not hit_lbl and not hit_prev:
                    break
                ox += dux * 2.5
                oy += duy * 2.5
            overlay_items.append(
                _MechSymbolSceneItem(
                    x=ox,
                    y=oy,
                    symbol_kind=sym,
                    fs=ov_fs,
                    tag_value=tag_val,
                    just="Center",
                )
            )
            placed_box = _symbol_box(ox, oy, sym, ov_fs, just="Center")
            placed_atom_boxes.append(placed_box)
            placed_frag_boxes.append(placed_box)
            placed_frag_owners.append((placed_box, (species_index, idx)))
            combined_rect = combined_rect.union(placed_box)

    for lx, ly, ltext, lface, lratio in extra_mol_labels:
        lfs = max(6.5, round(fs * lratio, 1))
        px_l, py_l = dx + lx, dy + ly + lfs * 0.32
        overlay_items.append(
            _RichTextSceneItem(
                kind="plain",
                x=px_l,
                y=py_l,
                text=ltext,
                fs=lfs,
                just="Center",
                base_face=lface,
                tag_value=f"coord_label:{coord_tag}" if coord_tag else None,
            )
        )
        lw = max(8.0, text_width(ltext, lfs))
        lbox = Rect(px_l - lw * 0.5, py_l - lfs, px_l + lw * 0.5, py_l + 2.0)
        combined_rect = combined_rect.union(lbox)

    for k, an in enumerate(unmapped):
        ox = frag_bbox.right + (7.0 + k * 11.0)
        oy = frag_bbox.top + fs * 0.45
        tag_val = (
            f"charge:{an.symbol}"
            if an.symbol in ("plus_circle", "minus_circle")
            else (f"delta:{an.symbol}" if an.symbol in ("delta_plus", "delta_minus") else an.symbol)
        )
        overlay_items.append(
            _MechSymbolSceneItem(
                x=ox,
                y=oy,
                symbol_kind=an.symbol,
                fs=fs,
                tag_value=tag_val,
                just="Center",
            )
        )
        combined_rect = combined_rect.union(_symbol_box(ox, oy, an.symbol, fs, just="Center"))

    if mol_bchg and not is_ts and not has_bracket_charge:
        bx0, by0, bx1, by1 = work_mol.coord_bracket_box(font_size=fs, bond_length=eff_bl)
        pad_x = max(10.0, 0.70 * eff_bl)
        pad_y = max(7.0, 0.48 * eff_bl)
        bx0 = min(bx0 + dx, combined_rect.left - pad_x)
        by0 = min(by0 + dy, combined_rect.top - pad_y)
        bx1 = max(bx1 + dx, combined_rect.right + pad_x)
        by1 = max(by1 + dy, combined_rect.bottom + pad_y)
        b_rect = Rect(bx0, by0, bx1, by1)
        overlay_items.append(
            _BracketSceneItem(
                rect=b_rect,
                tag_value="coord_bracket",
                coord_tag=coord_tag or "coord_bracket",
            )
        )
        mark_dx = max(2.8, preset.ratio("bracket_mark_dx_bl", 0.20) * eff_bl)
        bc_x = bx1 + mark_dx + 0.4
        bc_y = by0 + fs * 0.65
        bc_fs = fs
        bc_face = 64
        overlay_items.append(
            _BracketChargeSceneItem(
                x=bc_x,
                y=bc_y,
                text=mol_bchg,
                fs=bc_fs,
                face=bc_face,
                coord_tag="bracket_charge",
            )
        )
        bc_w = max(8.0, text_width(mol_bchg, bc_fs) + 2.0)
        combined_rect = combined_rect.union(b_rect).union(
            Rect(bc_x, bc_y - bc_fs, bc_x + bc_w, bc_y + 2.0)
        )

    placed_atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=a.x + dx,
            y=a.y + dy,
            h=a.h,
            charge=a.charge,
            radical=a.radical,
            atom_map=a.atom_map,
            isotope=getattr(a, "isotope", 0),
            color=getattr(a, "color", None),
            label=getattr(a, "label", ""),
            ignore_warnings=getattr(a, "ignore_warnings", False),
        )
        for a in work_mol.atoms
    ]
    placed_mol = Mol2D(
        placed_atoms,
        list(work_mol.bonds),
        name=work_mol.name,
        sub=work_mol.sub,
        formula=work_mol.formula,
        coord_tag=coord_tag,
        extra_labels=extra_mol_labels,
        bracket_charge=mol_bchg,
    )
    placed_geom = _PlacedUnitGeom(
        species_index=species_index,
        mol=placed_mol,
        atom_label_boxes=dict(atom_label_boxes),
        overlay_boxes=list(placed_frag_boxes),
        bbox=combined_rect,
        is_placeholder=False,
        overlay_owners=list(placed_frag_owners),
        ho_left_atoms=set(ho_left_atoms),
        charge_sym_centers=dict(charge_sym_centers),
    )
    frag_item = _FragmentSceneItem(
        atoms=atom_nodes,
        covalent_bonds=covalent_bonds,
        frag_graphics=frag_graphics,
        frag_bbox=frag_bbox,
        frag_tag_value=frag_tag_value,
        atom_map_coords=atom_map_coords,
        partial_bonds=partial_bonds_list,
        coord_tag=coord_tag,
    )
    return frag_item, overlay_items, combined_rect, placed_geom
