"""反应机理阶段预处理辅助：多组分点号拆分、TS 合并、五价碳 TS 补救与配位模板/共振对齐构建。"""
from __future__ import annotations

import re

from ...compounds import is_raw_smiles_label
from ...ir import (
    CurvedArrowEndpointIR,
    CurvedArrowIR,
    MechAnnotationIR,
    MechStageIR,
    PartialBondIR,
    SpeciesIR,
)
from ...prepare import Unit


class MechanismPrepError(Exception):
    """机理阶段物种解析或模板构建失败时抛出的面向用户的错误。"""


_METAL_CATION_Z = frozenset({
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 55, 56, 72,
    73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
})


def resolve_stage_coord_template(st: MechStageIR, sp: SpeciesIR, raw_request: str = "") -> tuple[str, dict, str]:
    from ...coord_templates import resolve_coord_template_spec

    explicit_tpl = (sp.coord_template or st.coord_template or "").strip()
    explicit_params = dict(st.template_params or {})
    explicit_params.update(dict(sp.template_params or {}))
    if explicit_tpl:
        return resolve_coord_template_spec(
            explicit_tpl,
            explicit_params,
            name=sp.name or st.label,
            label=sp.label or st.label,
            smiles=sp.smiles,
            request=raw_request,
        )
    if st.kind == "species" and not st.partial_bonds and not st.curved_arrows:
        return resolve_coord_template_spec(
            "",
            {},
            name=sp.name or st.label,
            label=sp.label or st.label,
            smiles=sp.smiles,
            request=raw_request,
        )
    return "", {}, ""


def is_placeholder_species(sp: SpeciesIR, st: MechStageIR | None = None, raw_request: str = "") -> bool:
    if st is not None and resolve_stage_coord_template(st, sp, raw_request)[0]:
        return False
    return bool(sp.placeholder and not sp.smiles and not sp.coord_template)


def should_merge_ts_stage(st: MechStageIR, raw_request: str = "") -> bool:
    if st.kind != "ts" or not st.partial_bonds:
        return False
    return sum(1 for sp in st.species if not is_placeholder_species(sp, st, raw_request)) >= 2


def is_metal_salt_ion_pair(parts: list[str]) -> bool:
    try:
        from rdkit import Chem

        mols = [Chem.MolFromSmiles(seg) for seg in parts]
        if any(m is None for m in mols):
            return False
        charges = [sum(a.GetFormalCharge() for a in m.GetAtoms()) for m in mols]
        if sum(charges) != 0 or any(q == 0 for q in charges):
            return False
        return any(
            m.GetNumAtoms() == 1
            and m.GetAtomWithIdx(0).GetAtomicNum() in _METAL_CATION_Z
            and m.GetAtomWithIdx(0).GetFormalCharge() > 0
            for m in mols
        )
    except ImportError:
        return bool(re.search(r"\[(?:Na|K|Li|Cs|Mg|Ca|Ba|Zn|Cu|Ag|Fe|Al)\+\d*\]", ".".join(parts)))


def split_dot_species_parts(st: MechStageIR, sp: SpeciesIR, raw_request: str = "") -> list[str] | None:
    if st.kind != "species" or st.partial_bonds or is_placeholder_species(sp, st, raw_request):
        return None
    raw_smi = (sp.smiles or "").strip()
    if "." not in raw_smi:
        return None
    parts = [seg.strip() for seg in raw_smi.split(".") if seg.strip()]
    if len(parts) < 2:
        return None
    try:
        from rdkit import Chem

        if any(Chem.MolFromSmiles(seg) is None for seg in parts):
            return None
    except ImportError:
        pass
    has_atom_map = bool(re.search(r":\d+\]", raw_smi))
    lbl_candidates = (sp.name or "", sp.label or "", st.label or "", st.sublabel or "")
    has_plus_sep = any(re.search(r"\s\+\s", txt) for txt in lbl_candidates if txt)
    if not has_atom_map and not has_plus_sep and is_metal_salt_ion_pair(parts):
        return None
    return parts


def expand_dot_species_stages(stages: list[MechStageIR], raw_request: str = "") -> list[MechStageIR]:
    effective_stages: list[MechStageIR] = []
    for st in stages:
        if st.kind != "species" or st.partial_bonds:
            effective_stages.append(st)
            continue
        expanded_species: list[SpeciesIR] = []
        old_to_new_indices: dict[int, list[int]] = {}
        did_split = False
        for sp_idx, sp in enumerate(st.species):
            parts = split_dot_species_parts(st, sp, raw_request)
            if not parts:
                old_to_new_indices[sp_idx] = [len(expanded_species)]
                expanded_species.append(sp)
                continue
            did_split = True
            raw_names: list[str] = []
            for cand_txt in (sp.name, sp.label):
                cand_parts = [x.strip() for x in re.split(r"\s+\+\s+", (cand_txt or "").strip()) if x.strip()]
                if len(cand_parts) == len(parts):
                    raw_names = cand_parts
                    break
            new_idxs: list[int] = []
            for j, part_smi in enumerate(parts):
                part_name = raw_names[j] if raw_names else (f"{sp.name} ({j + 1})" if sp.name else "")
                new_idxs.append(len(expanded_species))
                expanded_species.append(
                    SpeciesIR(
                        name=part_name,
                        smiles=part_smi,
                        label="",
                        sublabel="",
                        placeholder=False,
                    )
                )
            old_to_new_indices[sp_idx] = new_idxs
        if not did_split:
            effective_stages.append(st)
            continue
        new_annotations: list[MechAnnotationIR] = []
        for an in st.annotations:
            target_idx: int | None = None
            if an.atom_map > 0:
                am_pat = re.compile(rf":{an.atom_map}\]")
                for e_idx, esp in enumerate(expanded_species):
                    if am_pat.search(esp.smiles or ""):
                        target_idx = e_idx
                        break
            if target_idx is None:
                mapped = old_to_new_indices.get(an.species_index)
                target_idx = mapped[0] if mapped else 0
            new_annotations.append(
                MechAnnotationIR(
                    symbol=an.symbol,
                    atom_map=an.atom_map,
                    species_index=target_idx,
                    position=an.position,
                )
            )

        def _remap_split_ep(ep: CurvedArrowEndpointIR) -> CurvedArrowEndpointIR:
            new_sp = ep.species_index
            if new_sp is not None:
                mapped = old_to_new_indices.get(new_sp)
                if not mapped:
                    new_sp = None
                elif len(mapped) == 1:
                    new_sp = mapped[0]
                else:
                    found_idx: int | None = None
                    if ep.atom_map > 0:
                        pat = re.compile(rf":{ep.atom_map}\]")
                        for e_idx in mapped:
                            if pat.search(expanded_species[e_idx].smiles or ""):
                                found_idx = e_idx
                                break
                    elif ep.bond_maps is not None:
                        p1 = re.compile(rf":{ep.bond_maps[0]}\]")
                        p2 = re.compile(rf":{ep.bond_maps[1]}\]")
                        for e_idx in mapped:
                            smi_e = expanded_species[e_idx].smiles or ""
                            if p1.search(smi_e) and p2.search(smi_e):
                                found_idx = e_idx
                                break
                    new_sp = found_idx
            return CurvedArrowEndpointIR(
                kind=ep.kind,
                atom_map=ep.atom_map,
                bond_maps=ep.bond_maps,
                smarts=ep.smarts,
                smarts_index=ep.smarts_index,
                smarts_index2=ep.smarts_index2,
                site=ep.site,
                species_index=new_sp,
                occurrence=ep.occurrence,
            )

        new_curved_arrows = [
            CurvedArrowIR(
                from_ep=_remap_split_ep(ca.from_ep),
                to_ep=_remap_split_ep(ca.to_ep),
                electrons=ca.electrons,
                arrow_head=ca.arrow_head,
                side=ca.side,
                curvature=ca.curvature,
                label=ca.label,
            )
            for ca in st.curved_arrows
        ]
        effective_stages.append(
            MechStageIR(
                id=st.id,
                kind=st.kind,
                species=expanded_species,
                label=st.label,
                sublabel=st.sublabel,
                partial_bonds=list(st.partial_bonds),
                annotations=new_annotations,
                curved_arrows=new_curved_arrows,
                bracket_charge=st.bracket_charge,
                show_formal_charges=st.show_formal_charges,
                show_radicals=st.show_radicals,
                coord_template=st.coord_template,
                template_params=dict(st.template_params),
            )
        )
    return effective_stages


def collect_standard_mechanism_species(
    effective_stages: list[MechStageIR],
    raw_request: str,
    species_key_fn,
) -> list[tuple[SpeciesIR, tuple[str, str, bool, str, str]]]:
    """收集机理图中需要走常规 prepare_units 通道解析的物种列表。"""
    standard_items: list[tuple[SpeciesIR, tuple[str, str, bool, str, str]]] = []
    seen_std: set[tuple[str, str, bool, str, str]] = set()
    for st in effective_stages:
        merge_ts = should_merge_ts_stage(st, raw_request)
        is_res_stage = (st.kind == "resonance")
        for sp_idx, sp in enumerate(st.species):
            tpl_name, _, _ = resolve_stage_coord_template(st, sp, raw_request)
            if tpl_name:
                continue
            if is_placeholder_species(sp, st, raw_request):
                continue
            has_pbs = merge_ts or any(pb.species_index == sp_idx for pb in st.partial_bonds)
            is_res_with_smiles = bool(is_res_stage and sp.smiles)
            needs_ts_depict = bool(sp.smiles and (has_pbs or ":" in sp.smiles or is_res_with_smiles))
            if not needs_ts_depict and sp.smiles and not sp.placeholder:
                try:
                    from rdkit import Chem

                    if Chem.MolFromSmiles(sp.smiles) is None:
                        needs_ts_depict = True
                except ImportError:
                    pass
            if not needs_ts_depict:
                k = species_key_fn(sp)
                if k not in seen_std:
                    seen_std.add(k)
                    standard_items.append((sp, k))
    return standard_items


def rescue_pentavalent_carbon_ts(raw_smi: str) -> tuple[str, list[tuple[int, int, str]]] | None:
    """拦截五配位实键碳 SN2 过渡态（如 [OH:1][CH3:2][Br:3] 或 OC(H)(H)(H)Br），
    自动识别亲核体与离去基并转为水平虚线 partial_bonds（forming/breaking）。"""
    try:
        from rdkit import Chem
    except ImportError:
        return None
    raw_m = Chem.MolFromSmiles(raw_smi, sanitize=False)
    if raw_m is None:
        return None
    try:
        raw_m.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    rw_m = Chem.RWMol(raw_m)
    target_c = None
    for a in rw_m.GetAtoms():
        if a.GetAtomicNum() != 6:
            continue
        deg = a.GetDegree()
        tot_coord = deg + a.GetTotalNumHs()
        if deg >= 5 or tot_coord >= 5:
            target_c = a
            break
    if target_c is None:
        return None
    heavy_nbrs = [nb for nb in target_c.GetNeighbors() if nb.GetAtomicNum() > 1]
    if len(heavy_nbrs) < 2:
        return None

    def _axial_score(at) -> tuple[int, int]:
        z = at.GetAtomicNum()
        # 优先将卤素/氧/氮/硫/磷/氰基选为轴向亲核/离去基
        is_het = 1 if z in (7, 8, 9, 15, 16, 17, 35, 53) else 0
        if not is_het and z == 6:
            if any(
                b.GetBondTypeAsDouble() >= 3.0 and b.GetOtherAtom(at).GetAtomicNum() == 7
                for b in at.GetBonds()
            ):
                is_het = 1
        lg_rank = {53: 90, 35: 80, 17: 70, 9: 60, 8: 40, 16: 35, 7: 30, 6: 25}.get(z, 10)
        if z == 8 and any(n2.GetAtomicNum() == 16 for n2 in at.GetNeighbors()):
            lg_rank = 75
        return (is_het, lg_rank)

    cands = sorted(heavy_nbrs, key=lambda at: (_axial_score(at)[0], _axial_score(at)[1]), reverse=True)[:2]
    a_hi, a_lo = cands[0], cands[1]
    if _axial_score(a_hi)[1] > _axial_score(a_lo)[1]:
        lg_at, nuc_at = a_hi, a_lo
    elif _axial_score(a_lo)[1] > _axial_score(a_hi)[1]:
        lg_at, nuc_at = a_lo, a_hi
    else:
        nuc_at, lg_at = (a_lo, a_hi) if a_lo.GetIdx() < a_hi.GetIdx() else (a_hi, a_lo)

    used_maps = {a.GetAtomMapNum() for a in rw_m.GetAtoms() if a.GetAtomMapNum() > 0}
    next_m = 1

    def _ensure_map(at) -> int:
        nonlocal next_m
        cur = at.GetAtomMapNum()
        if cur > 0:
            return cur
        while next_m in used_maps:
            next_m += 1
        used_maps.add(next_m)
        at.SetAtomMapNum(next_m)
        return next_m

    nuc_map = _ensure_map(nuc_at)
    c_map = _ensure_map(target_c)
    lg_map = _ensure_map(lg_at)
    return (
        Chem.MolToSmiles(rw_m),
        [(nuc_map, c_map, "forming"), (c_map, lg_map, "breaking")],
    )


def build_merged_ts_stage(
    st: MechStageIR,
    resolved_std: dict[tuple[str, str, bool, str, str], Unit],
    preset,
    species_key_fn,
    errors: list[dict],
    unit_to_sp: dict[int, tuple[SpeciesIR, str]],
) -> tuple[list[Unit], list[SpeciesIR], list[MechAnnotationIR], list[PartialBondIR], list[CurvedArrowIR]]:
    from ...chem2d import depict_mechanism_smiles
    from ...model import Mol2D

    st_units: list[Unit] = []
    st_resolved_sps: list[SpeciesIR] = []
    merged_smiles_parts: list[str] = []
    merged_name_parts: list[str] = []
    merged_sub = st.sublabel or ""
    placeholder_items: list[tuple[int, SpeciesIR]] = []
    old_to_new_idx: dict[int, int] = {}

    for sp_idx, sp in enumerate(st.species):
        if is_placeholder_species(sp):
            placeholder_items.append((sp_idx, sp))
            continue
        sp_smiles = sp.smiles.strip()
        if not sp_smiles:
            u_std = resolved_std.get(species_key_fn(sp))
            if u_std is None or u_std.is_placeholder or not u_std.smiles:
                raise MechanismPrepError(
                    f"机理物种“{sp.name or sp.label or '?'}”解析失败，请提供准确名称或 SMILES。"
                )
            sp_smiles = u_std.smiles.strip()
        merged_smiles_parts.append(sp_smiles)
        old_to_new_idx[sp_idx] = 0
        part_lbl = (sp.label or sp.name or "").strip()
        if part_lbl and not is_raw_smiles_label(part_lbl):
            merged_name_parts.append(part_lbl)
        if not merged_sub and sp.sublabel:
            merged_sub = sp.sublabel

    merged_smiles = ".".join(merged_smiles_parts)
    all_pbs = [(pb.a_map, pb.b_map, pb.kind) for pb in st.partial_bonds]
    merged_name = st.label or " + ".join(merged_name_parts) or "TS"
    disp_name = merged_name if merged_name and not is_raw_smiles_label(merged_name) else ""
    try:
        dep = depict_mechanism_smiles(
            merged_smiles,
            partial_bonds=all_pbs,
            name=disp_name,
            sub=merged_sub,
            bond_length=preset.bond_length,
        )
    except Exception as e:
        errors.append({"name": merged_name or merged_smiles, "error": str(e)})
        raise MechanismPrepError(f"机理物种“{merged_name or '?'}”解析失败：{e}") from e

    merged_sp = SpeciesIR(
        name=merged_name,
        smiles=merged_smiles,
        label=st.label or "",
        sublabel=merged_sub,
        placeholder=False,
    )
    u_ts = Unit(
        dep.mol2d,
        merged_smiles,
        "mechanism",
        "",
        None,
        [],
        is_placeholder=False,
        query=merged_name,
    )
    st_units.append(u_ts)
    st_resolved_sps.append(merged_sp)
    unit_to_sp[id(u_ts)] = (merged_sp, st.label)

    for ph_old_idx, ph_sp in placeholder_items:
        lbl = ph_sp.label or ph_sp.name or "Species"
        u_ph = Unit(Mol2D([], [], name=lbl), "", "placeholder", "", None, [], is_placeholder=True, query=ph_sp.name)
        old_to_new_idx[ph_old_idx] = len(st_units)
        st_units.append(u_ph)
        st_resolved_sps.append(ph_sp)
        unit_to_sp[id(u_ph)] = (ph_sp, st.label)

    st_ann_ir = [
        MechAnnotationIR(
            symbol=an.symbol,
            atom_map=an.atom_map,
            species_index=0 if len(st_units) == 1 else old_to_new_idx.get(an.species_index, 0),
            position=an.position,
        )
        for an in st.annotations
    ]
    st_pb_ir = [
        PartialBondIR(
            a_map=pb.a_map,
            b_map=pb.b_map,
            kind=pb.kind,
            species_index=0,
        )
        for pb in st.partial_bonds
    ]

    def _remap_ep(ep: CurvedArrowEndpointIR) -> CurvedArrowEndpointIR:
        new_sp = None
        if ep.species_index is not None:
            new_sp = 0 if len(st_units) == 1 else old_to_new_idx.get(ep.species_index, 0)
        return CurvedArrowEndpointIR(
            kind=ep.kind,
            atom_map=ep.atom_map,
            bond_maps=ep.bond_maps,
            smarts=ep.smarts,
            smarts_index=ep.smarts_index,
            smarts_index2=ep.smarts_index2,
            site=ep.site,
            species_index=new_sp,
            occurrence=ep.occurrence,
        )

    st_ca_ir = [
        CurvedArrowIR(
            from_ep=_remap_ep(ca.from_ep),
            to_ep=_remap_ep(ca.to_ep),
            electrons=ca.electrons,
            arrow_head=ca.arrow_head,
            side=ca.side,
            curvature=ca.curvature,
            label=ca.label,
        )
        for ca in st.curved_arrows
    ]
    return st_units, st_resolved_sps, st_ann_ir, st_pb_ir, st_ca_ir


def build_standard_stage(
    st: MechStageIR,
    resolved_std: dict[tuple[str, str, bool, str, str], Unit],
    preset,
    raw_request: str,
    species_key_fn,
    resolved_species_fn,
    errors: list[dict],
    unit_to_sp: dict[int, tuple[SpeciesIR, str]],
) -> tuple[list[Unit], list[SpeciesIR], list[MechAnnotationIR], list[PartialBondIR], list[CurvedArrowIR]]:
    from ...chem2d import depict_mechanism_smiles
    from ...coord_templates import build_coord_template
    from ...mechanism import align_resonance_units
    from ...model import Mol2D

    st_units: list[Unit] = []
    st_resolved_sps: list[SpeciesIR] = []

    for sp_idx, sp in enumerate(st.species):
        pbs_for_sp = [
            (pb.a_map, pb.b_map, pb.kind)
            for pb in st.partial_bonds
            if pb.species_index == sp_idx
        ]
        has_map_smiles = bool(sp.smiles and ":" in sp.smiles)
        is_res_with_smiles = bool(st.kind == "resonance" and sp.smiles)
        use_mech_depict = bool(pbs_for_sp or has_map_smiles or is_res_with_smiles)
        if not use_mech_depict and sp.smiles and not sp.placeholder:
            try:
                from rdkit import Chem

                if Chem.MolFromSmiles(sp.smiles) is None:
                    use_mech_depict = True
            except ImportError:
                pass

        sp_smiles_eff = sp.smiles
        if st.kind == "ts" and not pbs_for_sp and sp_smiles_eff and not sp.placeholder:
            rescued = rescue_pentavalent_carbon_ts(sp_smiles_eff)
            if rescued is not None:
                sp_smiles_eff, pbs_for_sp = rescued
                use_mech_depict = True

        tpl_name, tpl_params, clean_cap = resolve_stage_coord_template(st, sp, raw_request)
        if st.kind == "ts" and tpl_name == "trigonal_bipyramid":
            c_sym = str(tpl_params.get("center") or tpl_params.get("metal") or "C").strip()
            if c_sym == "C":
                if sp_smiles_eff and not sp.placeholder:
                    if not pbs_for_sp:
                        rescued = rescue_pentavalent_carbon_ts(sp_smiles_eff)
                        if rescued is not None:
                            sp_smiles_eff, pbs_for_sp = rescued
                    if pbs_for_sp:
                        use_mech_depict = True
                        tpl_name = ""
                if tpl_name:
                    tpl_params = {
                        **tpl_params,
                        "center": "C",
                        "axial": "horizontal",
                        "axial_display": "Dash",
                    }
        if tpl_name:
            try:
                disp_name = clean_cap or sp.label or sp.name or st.label
                build_tpl_key = (
                    "sn2_tbp"
                    if (st.kind == "ts" and tpl_name == "trigonal_bipyramid" and str(tpl_params.get("center") or "C").strip() == "C")
                    else tpl_name
                )
                mol_tpl = build_coord_template(
                    build_tpl_key,
                    tpl_params,
                    bond_length=preset.bond_length,
                    name=disp_name if disp_name and not is_raw_smiles_label(disp_name) else "",
                    sub=sp.sublabel or st.sublabel,
                )
                u = Unit(
                    mol_tpl,
                    "",
                    f"coord:{tpl_name}",
                    "",
                    None,
                    [],
                    is_placeholder=False,
                    query=sp.name or disp_name or tpl_name,
                )
                st_units.append(u)
                st_resolved_sps.append(
                    SpeciesIR(
                        name=sp.name or disp_name,
                        smiles="",
                        label=disp_name if (sp.label or clean_cap) else sp.label,
                        sublabel=sp.sublabel,
                        placeholder=False,
                        coord_template=tpl_name,
                        template_params=dict(tpl_params),
                        coeff=sp.coeff,
                    )
                )
                unit_to_sp[id(u)] = (st_resolved_sps[-1], clean_cap or st.label)
                continue
            except Exception as e:
                errors.append({"name": sp.name or tpl_name, "error": str(e)})
                raise MechanismPrepError(f"配位/构象模板“{tpl_name}”构建失败：{e}") from e

        if sp.placeholder and not sp_smiles_eff and not sp.coord_template:
            lbl = sp.label or sp.name or "Species"
            u = Unit(Mol2D([], [], name=lbl), "", "placeholder", "", None, [], is_placeholder=True, query=sp.name)
            st_units.append(u)
            st_resolved_sps.append(sp)
            unit_to_sp[id(u)] = (sp, st.label)
            continue

        if use_mech_depict and sp_smiles_eff:
            try:
                disp_name = sp.label or sp.name
                dep = depict_mechanism_smiles(
                    sp_smiles_eff,
                    partial_bonds=pbs_for_sp,
                    name=disp_name if disp_name and not is_raw_smiles_label(disp_name) else "",
                    sub=sp.sublabel,
                    bond_length=preset.bond_length,
                )
                u = Unit(
                    dep.mol2d,
                    sp_smiles_eff,
                    "mechanism",
                    "",
                    None,
                    [],
                    is_placeholder=False,
                    query=sp.name or disp_name,
                )
                st_units.append(u)
                st_resolved_sps.append(sp)
                unit_to_sp[id(u)] = (sp, st.label)
                continue
            except Exception as e:
                errors.append({"name": sp.name or sp.label or sp.smiles, "error": str(e)})
                raise MechanismPrepError(f"机理物种“{sp.name or sp.label or '?'}”解析失败：{e}") from e

        k = species_key_fn(sp)
        u = resolved_std.get(k)
        if u is None:
            raise MechanismPrepError(f"机理物种“{sp.name or sp.label or '?'}”解析失败，请提供准确名称或 SMILES。")
        st_units.append(u)
        st_resolved_sps.append(resolved_species_fn(sp, u))
        unit_to_sp[id(u)] = (st_resolved_sps[-1], st.label)

    if st.kind == "resonance" and len(st_units) >= 2:
        aligned_units = align_resonance_units(st_units)
        for old_u, new_u in zip(st_units, aligned_units):
            if id(new_u) != id(old_u) and id(old_u) in unit_to_sp:
                unit_to_sp[id(new_u)] = unit_to_sp[id(old_u)]
        st_units = aligned_units

    return st_units, st_resolved_sps, list(st.annotations), list(st.partial_bonds), list(st.curved_arrows)


def build_stage_spec_and_ir(
    st: MechStageIR,
    st_units: list[Unit],
    st_resolved_sps: list[SpeciesIR],
    st_ann_ir: list[MechAnnotationIR],
    st_pb_ir: list[PartialBondIR],
    st_ca_ir: list[CurvedArrowIR],
):
    from ...mechanism import (
        MechAnnotationSpec,
        MechCurvedArrowEndpoint,
        MechCurvedArrowSpec,
        MechStageSpec,
    )

    ann_specs = [
        MechAnnotationSpec(
            symbol=an.symbol,
            atom_map=an.atom_map,
            species_index=an.species_index,
            position=an.position,
        )
        for an in st_ann_ir
    ]

    def _ep_to_spec(ep: CurvedArrowEndpointIR) -> MechCurvedArrowEndpoint:
        return MechCurvedArrowEndpoint(
            kind=ep.kind,
            atom_map=ep.atom_map,
            bond_maps=ep.bond_maps,
            smarts=ep.smarts,
            smarts_index=ep.smarts_index,
            smarts_index2=ep.smarts_index2,
            site=ep.site,
            species_index=ep.species_index,
            occurrence=ep.occurrence,
        )

    ca_specs = [
        MechCurvedArrowSpec(
            from_ep=_ep_to_spec(ca.from_ep),
            to_ep=_ep_to_spec(ca.to_ep),
            electrons=ca.electrons,
            arrow_head=ca.arrow_head,
            side=ca.side,
            curvature=ca.curvature,
            label=ca.label,
        )
        for ca in st_ca_ir
    ]
    stage_label = st.label
    if (
        len(st_units) == 1
        and getattr(st_units[0].mol, "coord_tag", "")
        and st_units[0].mol.name
        and (
            not stage_label
            or (stage_label.startswith("[") and stage_label.endswith("]"))
            or "（标" in stage_label
            or "(标" in stage_label
            or "ax/eq" in stage_label.lower()
        )
    ):
        stage_label = st_units[0].mol.name
    eff_stage_tpl = st.coord_template or (
        st_resolved_sps[0].coord_template if len(st_resolved_sps) == 1 else ""
    )
    eff_stage_tp = dict(st.template_params or {}) or (
        dict(st_resolved_sps[0].template_params or {}) if len(st_resolved_sps) == 1 else {}
    )
    unit_coeffs = [
        max(1, int(getattr(sp, "coeff", 1) or 1))
        for sp in st_resolved_sps
    ]
    stage_spec = MechStageSpec(
        id=st.id,
        kind=st.kind,
        units=st_units,
        unit_coeffs=unit_coeffs,
        label=stage_label,
        sublabel=st.sublabel,
        annotations=ann_specs,
        curved_arrows=ca_specs,
        bracket_charge=st.bracket_charge,
        show_formal_charges=st.show_formal_charges,
        show_radicals=st.show_radicals,
        coord_template=eff_stage_tpl,
        template_params=eff_stage_tp,
    )
    resolved_stage = MechStageIR(
        id=st.id,
        kind=st.kind,
        species=st_resolved_sps,
        label=stage_label,
        sublabel=st.sublabel,
        partial_bonds=st_pb_ir,
        annotations=st_ann_ir,
        curved_arrows=st_ca_ir,
        bracket_charge=st.bracket_charge,
        show_formal_charges=st.show_formal_charges,
        show_radicals=st.show_radicals,
        coord_template=eff_stage_tpl,
        template_params=eff_stage_tp,
    )
    return stage_spec, resolved_stage
