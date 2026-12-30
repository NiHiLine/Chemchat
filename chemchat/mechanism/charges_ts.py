"""过渡态括号电荷解析与守恒推断、SN2 偶极自动补全及 Walden 构型翻转辅助。"""
from __future__ import annotations

from collections import deque
import math
import re

from ..ir import normalize_mech_stage_kind
from ..model import Atom2D, Bond2D, Mol2D
from ..prepare import Unit
from .model import MechAnnotationSpec, MechArrowSpec, MechStageSpec


def _normalize_bracket_charge(raw: str) -> str:
    return (raw or "").strip().replace("-", "\u2212")


def _parse_bracket_charge_int(bc: str) -> int | None:
    if bc in ("\u2212", "-", "1\u2212", "\u22121", "\u2296"):
        return -1
    if bc in ("+", "1+", "+1", "\u2295"):
        return 1
    import re as _re

    m1 = _re.fullmatch(r"(\d+)([+\u2212-])", bc)
    if m1:
        val = int(m1.group(1))
        return val if m1.group(2) == "+" else -val
    m2 = _re.fullmatch(r"([+\u2212-])(\d+)", bc)
    if m2:
        val = int(m2.group(2))
        return val if m2.group(1) == "+" else -val
    return None


def _format_bracket_charge(net_chg: int) -> str:
    if net_chg == 0:
        return ""
    if net_chg == -1:
        return "\u2212"
    if net_chg == 1:
        return "+"
    if net_chg < -1:
        return f"{abs(net_chg)}\u2212"
    return f"{net_chg}+"


_ARROW_ION_TOKEN_RE = re.compile(
    r"^(?P<op>[+-])?\s*(?P<ion>(?:H3O|OH2|OH|HO|NH4|NH2|CH3O|MeO|EtO|t-?BuO|CN|OAc|AcO|OTf|OTs|OMs|"
    r"BF4|PF6|NO3|HSO4|HCO3|CO3|SO4|PO4|ClO4|RCOO|ArO|PhO|RS|HS|SH|H|F|Cl|Br|I|e|"
    r"Na|K|Li|Mg|Ca|Zn|Fe|Cu|Ag|Pd|Ni|Ir|Ru|Pt|Au))(?P<mag>\d*)(?P<sgn>[+-])$"
)
_ARROW_SUP_SUB_TRANS = str.maketrans({
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u207a": "+",
    "\u207b": "-",
    "\u2070": "0",
    "\u00b9": "1",
    "\u00b2": "2",
    "\u00b3": "3",
    "\u2074": "4",
    "\u2075": "5",
    "\u2076": "6",
    "\u2077": "7",
    "\u2078": "8",
    "\u2079": "9",
    "\u2080": "0",
    "\u2081": "1",
    "\u2082": "2",
    "\u2083": "3",
    "\u2084": "4",
    "\u2085": "5",
    "\u2086": "6",
    "\u2087": "7",
    "\u2088": "8",
    "\u2089": "9",
})


def _parse_arrow_charge_delta(reagents: list[str], conditions: list[str]) -> int:
    """解析反应箭头条件中显式增减的离子电荷净变化（如 '- Br-' -> +1、'- H+' -> -1、'+ OH-' -> -1、'+ H+' -> +1）。"""
    delta = 0
    for raw in list(reagents or ()) + list(conditions or ()):
        norm = str(raw or "").translate(_ARROW_SUP_SUB_TRANS).strip()
        if not norm:
            continue
        for seg in re.split(r"[,;，；]", norm):
            tok = seg.strip()
            if not tok:
                continue
            m = _ARROW_ION_TOKEN_RE.fullmatch(tok)
            if not m:
                continue
            mag = int(m.group("mag")) if m.group("mag") else 1
            q = mag if m.group("sgn") == "+" else -mag
            if m.group("op") == "-":
                delta -= q
            else:
                delta += q
    return delta


def _effective_bracket_charge(stage: MechStageSpec, *, charge_style: str = "") -> str:
    kind = normalize_mech_stage_kind(stage.kind)
    bc = _normalize_bracket_charge(stage.bracket_charge)
    if (charge_style or "").strip().lower() == "superscript":
        if bc == "\u2296":
            bc = "\u2212"
        elif bc == "\u2295":
            bc = "+"
    if not bc:
        if kind == "ts":
            net_chg = sum(
                a.charge
                for u in stage.units
                if not u.is_placeholder and u.mol.atoms
                for a in u.mol.atoms
            )
            return _format_bracket_charge(net_chg)
        return ""
    if kind == "resonance" and stage.show_formal_charges:
        target_chg = _parse_bracket_charge_int(bc)
        non_ph = [u for u in stage.units if not u.is_placeholder and u.mol.atoms]
        if target_chg is not None and non_ph and all(
            any(a.charge != 0 for a in u.mol.atoms) and sum(a.charge for a in u.mol.atoms) == target_chg
            for u in non_ph
        ):
            return ""
    return bc


def _stage_net_charge(stage: MechStageSpec) -> int | None:
    """计算阶段已知净电荷（无非占位符原子时返回 None；优先原子形式电荷和，若为 0 且有 bracket_charge 则取括号电荷）。"""
    non_ph = [u for u in stage.units if not u.is_placeholder and u.mol.atoms]
    if not non_ph:
        bc = _normalize_bracket_charge(stage.bracket_charge)
        return _parse_bracket_charge_int(bc) if bc else None
    if normalize_mech_stage_kind(stage.kind) == "resonance":
        non_ph = [non_ph[0]]
    atom_sum = sum(a.charge for u in non_ph for a in u.mol.atoms)
    if atom_sum != 0:
        return atom_sum
    bc = _normalize_bracket_charge(stage.bracket_charge)
    if bc:
        parsed = _parse_bracket_charge_int(bc)
        if parsed is not None:
            return parsed
    return 0


def _infer_ts_conserved_charges(
    ordered_stages: list[MechStageSpec],
    arrows: list[MechArrowSpec],
) -> list[MechStageSpec]:
    """为缺失显式 bracket_charge 的过渡态 stage 自动推算守恒净电荷（先取自身形式电荷和，为 0 时按前后步骤箭头电荷守恒反推并交叉校验）。"""
    by_id = {st.id: st for st in ordered_stages}
    in_arrows: dict[str, list[MechArrowSpec]] = {st.id: [] for st in ordered_stages}
    out_arrows: dict[str, list[MechArrowSpec]] = {st.id: [] for st in ordered_stages}
    for ar in arrows:
        if ar.from_stage in by_id and ar.to_stage in by_id:
            in_arrows[ar.to_stage].append(ar)
            out_arrows[ar.from_stage].append(ar)

    out: list[MechStageSpec] = []
    for st in ordered_stages:
        if normalize_mech_stage_kind(st.kind) != "ts" or _normalize_bracket_charge(st.bracket_charge):
            out.append(st)
            continue
        atom_sum = sum(
            a.charge
            for u in st.units
            if not u.is_placeholder and u.mol.atoms
            for a in u.mol.atoms
        )
        inferred_q = atom_sum
        if inferred_q == 0:
            q_from_cands: list[int] = []
            for ar in in_arrows.get(st.id, ()):
                src_q = _stage_net_charge(by_id[ar.from_stage])
                if src_q is not None:
                    q_from_cands.append(src_q + _parse_arrow_charge_delta(ar.reagents_above, ar.conditions_below))
            q_to_cands: list[int] = []
            for ar in out_arrows.get(st.id, ()):
                dst_q = _stage_net_charge(by_id[ar.to_stage])
                if dst_q is not None:
                    q_to_cands.append(dst_q - _parse_arrow_charge_delta(ar.reagents_above, ar.conditions_below))

            q_from = q_from_cands[0] if q_from_cands else None
            q_to = q_to_cands[0] if q_to_cands else None
            if q_from is not None:
                inferred_q = q_from
            elif q_to is not None:
                inferred_q = q_to

        bc_str = _format_bracket_charge(inferred_q)
        if bc_str:
            out.append(
                MechStageSpec(
                    id=st.id,
                    kind=st.kind,
                    units=st.units,
                    unit_coeffs=list(st.unit_coeffs),
                    label=st.label,
                    sublabel=st.sublabel,
                    annotations=st.annotations,
                    curved_arrows=st.curved_arrows,
                    bracket_charge=bc_str,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                    coord_template=st.coord_template,
                    template_params=st.template_params,
                )
            )
        else:
            out.append(st)
    return out


def _auto_populate_sn2_ts_deltas(
    ordered_stages: list[MechStageSpec],
) -> list[MechStageSpec]:
    """对共线 SN2 碳过渡态 stage（中心 C 连接 2 条共线 partial 键），若未提供或未能匹配 δ± 标注，
    自动在方括号内为亲核体（δ−）、中心碳（δ+）与离去基（δ−）补齐精确偶极标注。"""
    out: list[MechStageSpec] = []
    for st in ordered_stages:
        if normalize_mech_stage_kind(st.kind) != "ts":
            out.append(st)
            continue
        new_units = list(st.units)
        new_annots = list(st.annotations)
        changed = False
        for sp_idx, u in enumerate(st.units):
            if u.is_placeholder or len(u.mol.atoms) < 3:
                continue
            atoms = u.mol.atoms
            pb_adj: dict[int, list[tuple[int, str]]] = {}
            for b in u.mol.bonds:
                if b.partial:
                    pb_adj.setdefault(b.a, []).append((b.b, b.partial))
                    pb_adj.setdefault(b.b, []).append((b.a, b.partial))
            target_triple: tuple[int, int, int] | None = None
            for c_idx, pn in pb_adj.items():
                if len(pn) != 2 or atoms[c_idx].z != 6:
                    continue
                (i1, k1), (i2, k2) = pn[0], pn[1]
                v1x, v1y = atoms[i1].x - atoms[c_idx].x, atoms[i1].y - atoms[c_idx].y
                v2x, v2y = atoms[i2].x - atoms[c_idx].x, atoms[i2].y - atoms[c_idx].y
                d1, d2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if d1 < 1e-4 or d2 < 1e-4:
                    continue
                cos_ang = (v1x * v2x + v1y * v2y) / (d1 * d2)
                if cos_ang > -0.75:
                    continue
                if k1 == "forming" and k2 == "breaking":
                    nuc_idx, lg_idx = i1, i2
                elif k2 == "forming" and k1 == "breaking":
                    nuc_idx, lg_idx = i2, i1
                else:
                    nuc_idx, lg_idx = (i1, i2) if atoms[i1].x <= atoms[i2].x else (i2, i1)
                target_triple = (nuc_idx, c_idx, lg_idx)
                break
            if target_triple is None:
                continue
            nuc_idx, c_idx, lg_idx = target_triple
            amap_set = {a.atom_map for a in atoms if a.atom_map > 0}
            has_matched_delta = any(
                an.species_index == sp_idx
                and an.symbol in ("delta_plus", "delta_minus")
                and an.atom_map > 0
                and an.atom_map in amap_set
                for an in new_annots
            )
            if has_matched_delta:
                continue
            # 确保 nuc / c / lg 拥有非零唯一 atom_map（非破坏式克隆）
            used_maps = set(amap_set)
            next_m = 1

            def _alloc_map() -> int:
                nonlocal next_m
                while next_m in used_maps:
                    next_m += 1
                used_maps.add(next_m)
                return next_m

            nuc_m = atoms[nuc_idx].atom_map or _alloc_map()
            c_m = atoms[c_idx].atom_map or _alloc_map()
            lg_m = atoms[lg_idx].atom_map or _alloc_map()
            if len({nuc_m, c_m, lg_m}) < 3:
                nuc_m, c_m, lg_m = _alloc_map(), _alloc_map(), _alloc_map()
            if (
                atoms[nuc_idx].atom_map != nuc_m
                or atoms[c_idx].atom_map != c_m
                or atoms[lg_idx].atom_map != lg_m
            ):
                cloned_atoms = [
                    Atom2D(
                        z=a.z,
                        symbol=a.symbol,
                        x=a.x,
                        y=a.y,
                        h=a.h,
                        charge=a.charge,
                        radical=a.radical,
                        atom_map=(
                            nuc_m if ai == nuc_idx else (c_m if ai == c_idx else (lg_m if ai == lg_idx else a.atom_map))
                        ),
                        isotope=getattr(a, "isotope", 0),
                        color=getattr(a, "color", None),
                        label=getattr(a, "label", ""),
                        ignore_warnings=getattr(a, "ignore_warnings", False),
                    )
                    for ai, a in enumerate(atoms)
                ]
                cloned_mol = Mol2D(
                    cloned_atoms,
                    list(u.mol.bonds),
                    name=u.mol.name,
                    sub=u.mol.sub,
                    formula=u.mol.formula,
                    coord_tag=getattr(u.mol, "coord_tag", ""),
                    extra_labels=list(getattr(u.mol, "extra_labels", []) or []),
                    bracket_charge=getattr(u.mol, "bracket_charge", ""),
                )
                new_units[sp_idx] = Unit(
                    mol=cloned_mol,
                    smiles=u.smiles,
                    source=u.source,
                    formula=u.formula,
                    mw=u.mw,
                    warnings=list(u.warnings),
                    is_placeholder=u.is_placeholder,
                    query=u.query,
                )
            # 清理当前物种未匹配上的失效 δ± 标注，再挂载标准 SN2 三点 δ− / δ+ / δ−
            new_annots = [
                an for an in new_annots
                if not (an.species_index == sp_idx and an.symbol in ("delta_plus", "delta_minus"))
            ]
            new_annots.extend([
                MechAnnotationSpec("delta_minus", nuc_m, species_index=sp_idx, position="auto"),
                MechAnnotationSpec("delta_plus", c_m, species_index=sp_idx, position="auto"),
                MechAnnotationSpec("delta_minus", lg_m, species_index=sp_idx, position="auto"),
            ])
            changed = True
        if changed:
            out.append(
                MechStageSpec(
                    id=st.id,
                    kind=st.kind,
                    units=new_units,
                    unit_coeffs=list(st.unit_coeffs),
                    label=st.label,
                    sublabel=st.sublabel,
                    annotations=new_annots,
                    curved_arrows=st.curved_arrows,
                    bracket_charge=st.bracket_charge,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                    coord_template=st.coord_template,
                    template_params=st.template_params,
                )
            )
        else:
            out.append(st)
    return out


def _detect_closed_shell_ts_ids(
    ordered_stages: list[MechStageSpec],
    arrows: list[MechArrowSpec],
) -> set[str]:
    """识别闭壳层/离子型过渡态 stage（含 δ±、括号电荷、形式电荷，或相连的反应物/产物阶段无自由基）。"""
    by_id = {st.id: st for st in ordered_stages}
    nbr_ids: dict[str, set[str]] = {st.id: set() for st in ordered_stages}
    for ar in arrows:
        if ar.from_stage in by_id and ar.to_stage in by_id:
            nbr_ids[ar.from_stage].add(ar.to_stage)
            nbr_ids[ar.to_stage].add(ar.from_stage)

    def _stage_has_radical(s: MechStageSpec) -> bool:
        return any(
            (not u.is_placeholder) and any(a.radical > 0 for a in u.mol.atoms)
            for u in s.units
        )

    closed: set[str] = set()
    for st in ordered_stages:
        if normalize_mech_stage_kind(st.kind) != "ts":
            continue
        has_delta = any(an.symbol in ("delta_plus", "delta_minus") for an in st.annotations)
        has_bchg = bool(_effective_bracket_charge(st))
        has_formal = any(
            (not u.is_placeholder) and any(a.charge != 0 for a in u.mol.atoms)
            for u in st.units
        )
        connected = [
            by_id[nid] for nid in nbr_ids.get(st.id, ())
            if any(not u.is_placeholder and u.mol.atoms for u in by_id[nid].units)
        ]
        connected_non_radical = bool(connected) and all(not _stage_has_radical(nb) for nb in connected)
        if has_delta or has_bchg or has_formal or connected_non_radical:
            closed.add(st.id)
    return closed


def _mirror_unit_horizontal(u: Unit, *, preserve_chirality: bool = True) -> Unit:
    """无副作用地沿质心水平镜像单个 Unit 的 2D 坐标（preserve_chirality=True 时同步翻转实楔/虚楔以等价于绕 Y 轴 180° 刚体旋转）。"""
    if u.is_placeholder or not u.mol.atoms:
        return u
    xs = [a.x for a in u.mol.atoms]
    cx = 0.5 * (min(xs) + max(xs))
    _stereo_flip = {"wedge": "hash", "hash": "wedge"}
    _disp_flip = {
        "WedgeBegin": "WedgedHashBegin",
        "WedgedHashBegin": "WedgeBegin",
        "WedgeEnd": "WedgedHashEnd",
        "WedgedHashEnd": "WedgeEnd",
    }
    new_atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=2.0 * cx - a.x,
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
        for a in u.mol.atoms
    ]
    new_bonds = [
        Bond2D(
            a=b.a,
            b=b.b,
            order=b.order,
            stereo=(_stereo_flip.get(b.stereo, b.stereo) if (preserve_chirality and b.stereo) else b.stereo),
            partial=b.partial,
            display=(
                _disp_flip.get(getattr(b, "display", ""), getattr(b, "display", ""))
                if preserve_chirality
                else getattr(b, "display", "")
            ),
            color=getattr(b, "color", None),
        )
        for b in u.mol.bonds
    ]
    new_extra = [
        (2.0 * cx - lx, ly, lt, lf, lr)
        for lx, ly, lt, lf, lr in (getattr(u.mol, "extra_labels", []) or [])
    ]
    new_mol = Mol2D(
        new_atoms,
        new_bonds,
        name=u.mol.name,
        sub=u.mol.sub,
        formula=u.mol.formula,
        coord_tag=getattr(u.mol, "coord_tag", ""),
        extra_labels=new_extra,
        bracket_charge=getattr(u.mol, "bracket_charge", ""),
    )
    return Unit(
        mol=new_mol,
        smiles=u.smiles,
        source=u.source,
        formula=u.formula,
        mw=u.mw,
        warnings=list(u.warnings),
        is_placeholder=u.is_placeholder,
        query=u.query,
    )


def _build_walden_3d_methyl_unit(
    u: Unit,
    c_idx: int,
    x_idx: int,
    *,
    x_on_right: bool,
    bond_length: float = 14.4,
) -> Unit:
    """将 2 重原子甲基物种（CH3—X 或 Nu—CH3）展开为 3D 楔形/虚楔伞形四面体构型（Walden 翻转对比）。

    - x_on_right=True（反应物 H3C—X）：X 水平向右 (+BL, 0)，3 个显式 H 向左呈伞形（-112° 平面内, +128° 实楔, -158° 虚楔）
    - x_on_right=False（产物 Nu—CH3）：Nu 水平向左 (-BL, 0)，3 个显式 H 向右呈严格镜像伞形（-68° 平面内, +52° 实楔, -22° 虚楔）
    """
    bl = float(bond_length) if bond_length and bond_length > 0 else 14.4
    c_a = u.mol.atoms[c_idx]
    x_a = u.mol.atoms[x_idx]
    atoms: list[Atom2D] = [
        Atom2D(
            z=6,
            symbol="C",
            x=0.0,
            y=0.0,
            h=0,
            charge=c_a.charge,
            radical=0,
            atom_map=c_a.atom_map,
            isotope=getattr(c_a, "isotope", 0),
            color=getattr(c_a, "color", None),
        ),
        Atom2D(
            z=x_a.z,
            symbol=x_a.symbol,
            x=(bl if x_on_right else -bl),
            y=0.0,
            h=x_a.h,
            charge=x_a.charge,
            radical=x_a.radical,
            atom_map=x_a.atom_map,
            isotope=getattr(x_a, "isotope", 0),
            color=getattr(x_a, "color", None),
            label=getattr(x_a, "label", ""),
            ignore_warnings=getattr(x_a, "ignore_warnings", False),
        ),
    ]
    bonds: list[Bond2D] = [Bond2D(a=0, b=1, order=1)]
    if x_on_right:
        h_specs = [
            (-122.0, None, ""),
            (118.0, "wedge", "WedgeBegin"),
            (166.0, "hash", "WedgedHashBegin"),
        ]
    else:
        h_specs = [
            (-58.0, None, ""),
            (62.0, "wedge", "WedgeBegin"),
            (14.0, "hash", "WedgedHashBegin"),
        ]
    for deg, st, disp in h_specs:
        rad = math.radians(deg)
        h_idx = len(atoms)
        atoms.append(
            Atom2D(
                z=1,
                symbol="H",
                x=bl * math.cos(rad),
                y=bl * math.sin(rad),
                h=0,
                charge=0,
                radical=0,
            )
        )
        bonds.append(Bond2D(a=0, b=h_idx, order=1, stereo=st, display=disp))

    new_mol = Mol2D(
        atoms,
        bonds,
        name=u.mol.name,
        sub=u.mol.sub,
        formula=u.mol.formula,
        coord_tag=getattr(u.mol, "coord_tag", ""),
        extra_labels=list(getattr(u.mol, "extra_labels", []) or []),
        bracket_charge=getattr(u.mol, "bracket_charge", ""),
    )
    return Unit(
        mol=new_mol,
        smiles=u.smiles,
        source=u.source,
        formula=u.formula,
        mw=u.mw,
        warnings=list(u.warnings),
        is_placeholder=u.is_placeholder,
        query=u.query,
    )


def _apply_sn2_walden_inversion(
    ordered_stages: list[MechStageSpec],
    arrows: list[MechArrowSpec],
    *,
    expand_walden_3d: bool = False,
    bond_length: float = 14.4,
) -> list[MechStageSpec]:
    """检测从左侧背面进攻的 SN2 路径（覆盖甲基 CH3—X 及通用一级/二级 R-CH2-LG / R1R2CH-LG 底物）：
    - 甲基（expand_walden_3d=True）：反应物 CH3—X 展开为朝左 3D 伞形四面体，产物 Nu—CH3 展开为朝右镜像 3D 伞形四面体；
    - 甲基（expand_walden_3d=False）：下游产物水平镜像为 Nu—CH3；
    - 通用取代底物（如 EtBr）：若反应物离去基朝左面向亲核试剂（LG.x < C.x），水平翻转使 LG 朝右（背面进攻）；
      若产物新接亲核基朝右（Nu.x > C.x），水平翻转使 Nu 朝左（与背面进攻方向一致），并保持手性楔/虚楔语义。
    """
    if len(ordered_stages) < 2:
        return ordered_stages

    by_id = {st.id: st for st in ordered_stages}
    out_adj: dict[str, list[str]] = {st.id: [] for st in ordered_stages}
    in_adj: dict[str, list[str]] = {st.id: [] for st in ordered_stages}
    for ar in arrows:
        if ar.from_stage in by_id and ar.to_stage in by_id:
            out_adj[ar.from_stage].append(ar.to_stage)
            in_adj[ar.to_stage].append(ar.from_stage)

    def _cov_component(cov_nbrs: dict[int, list[int]], start: int) -> set[int]:
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nb in cov_nbrs.get(cur, ()):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return seen

    # 收集左侧亲核进攻特征：(src_stage_id, src_kind, nuc_map, nuc_z, c_map, lg_map, lg_z, is_methyl)
    left_attacks: list[tuple[str, str, int, int, int, int, int, bool]] = []
    for st in ordered_stages:
        kind = normalize_mech_stage_kind(st.kind)
        if kind == "ts":
            for u in st.units:
                if u.is_placeholder or len(u.mol.atoms) < 3:
                    continue
                atoms = u.mol.atoms
                pb_nbrs: dict[int, list[tuple[int, str]]] = {}
                cov_nbrs: dict[int, list[int]] = {}
                for b in u.mol.bonds:
                    if b.partial:
                        pb_nbrs.setdefault(b.a, []).append((b.b, b.partial))
                        pb_nbrs.setdefault(b.b, []).append((b.a, b.partial))
                    else:
                        cov_nbrs.setdefault(b.a, []).append(b.b)
                        cov_nbrs.setdefault(b.b, []).append(b.a)
                for c_idx, pn in pb_nbrs.items():
                    if len(pn) != 2 or atoms[c_idx].z != 6:
                        continue
                    (i1, k1), (i2, k2) = pn[0], pn[1]
                    if k1 == k2 and k1 in ("forming", "breaking"):
                        continue
                    comp_c = _cov_component(cov_nbrs, c_idx)
                    comp_1 = _cov_component(cov_nbrs, i1)
                    comp_2 = _cov_component(cov_nbrs, i2)
                    if (comp_c & comp_1) or (comp_c & comp_2) or (comp_1 & comp_2):
                        continue
                    left_i, right_i = (i1, i2) if atoms[i1].x <= atoms[i2].x else (i2, i1)
                    if not (atoms[left_i].x < atoms[c_idx].x - 1.0 and atoms[right_i].x > atoms[c_idx].x + 1.0):
                        continue
                    c_cov = cov_nbrs.get(c_idx, [])
                    heavy_cov = [j for j in c_cov if atoms[j].z > 1]
                    h_total = atoms[c_idx].h + sum(1 for j in c_cov if atoms[j].z == 1)
                    is_methyl = (not heavy_cov and h_total == 3)
                    left_attacks.append(
                        (
                            st.id,
                            "ts",
                            atoms[left_i].atom_map,
                            atoms[left_i].z,
                            atoms[c_idx].atom_map,
                            atoms[right_i].atom_map,
                            atoms[right_i].z,
                            is_methyl,
                        )
                    )
        elif kind == "species" and len(st.units) >= 2:
            # 1) 优先通过弯箭头原子映射精准识别通用 SN2（Nu 进攻中心 C + C-LG 断键）
            detected_from_arrows = False
            if st.curved_arrows:
                map_loc: dict[int, tuple[int, int]] = {}
                for ui, u_item in enumerate(st.units):
                    if u_item.is_placeholder or not u_item.mol.atoms:
                        continue
                    for ai, at in enumerate(u_item.mol.atoms):
                        if at.atom_map > 0 and at.atom_map not in map_loc:
                            map_loc[at.atom_map] = (ui, ai)
                # 收集同分子内键断裂弯箭头：(c_map, lg_map) -> lg_map
                cleavages: list[tuple[int, int, int]] = []
                for ca in st.curved_arrows:
                    bm = ca.from_ep.bond_maps
                    dst_m = ca.to_ep.atom_map
                    if bm and dst_m > 0 and dst_m in bm:
                        other_m = bm[0] if bm[1] == dst_m else bm[1]
                        if other_m in map_loc and dst_m in map_loc and map_loc[other_m][0] == map_loc[dst_m][0]:
                            cleavages.append((map_loc[other_m][0], other_m, dst_m))
                for ca in st.curved_arrows:
                    src_m = ca.from_ep.atom_map
                    dst_m = ca.to_ep.atom_map
                    if src_m <= 0 or dst_m <= 0 or src_m not in map_loc or dst_m not in map_loc:
                        continue
                    nu_ui, nu_ai = map_loc[src_m]
                    sub_ui, c_ai = map_loc[dst_m]
                    if nu_ui >= sub_ui:
                        continue
                    c_atom = st.units[sub_ui].mol.atoms[c_ai]
                    if c_atom.z != 6:
                        continue
                    for cl_ui, cl_c_m, cl_lg_m in cleavages:
                        if cl_ui != sub_ui or cl_c_m != dst_m:
                            continue
                        lg_ai = map_loc[cl_lg_m][1]
                        nu_atom = st.units[nu_ui].mol.atoms[nu_ai]
                        lg_atom = st.units[sub_ui].mol.atoms[lg_ai]
                        heavy_sub = [i for i, a in enumerate(st.units[sub_ui].mol.atoms) if a.z > 1]
                        is_methyl = (len(heavy_sub) == 2 and c_atom.h == 3)
                        left_attacks.append(
                            (st.id, "species", src_m, nu_atom.z, dst_m, cl_lg_m, lg_atom.z, is_methyl)
                        )
                        detected_from_arrows = True
            if detected_from_arrows:
                continue
            u0, u1 = st.units[0], st.units[1]
            if u0.is_placeholder or u1.is_placeholder or not u0.mol.atoms or not u1.mol.atoms:
                continue
            h0 = [i for i, a in enumerate(u0.mol.atoms) if a.z > 1]
            h1 = [i for i, a in enumerate(u1.mol.atoms) if a.z > 1]
            if len(h0) == 1 and len(h1) == 2:
                nuc_a = u0.mol.atoms[h0[0]]
                a1_0, a1_1 = u1.mol.atoms[h1[0]], u1.mol.atoms[h1[1]]
                if a1_0.z == 6 and a1_0.h == 3 and a1_1.z != 6:
                    c_a, lg_a = a1_0, a1_1
                elif a1_1.z == 6 and a1_1.h == 3 and a1_0.z != 6:
                    c_a, lg_a = a1_1, a1_0
                else:
                    continue
                if nuc_a.z != 6 or nuc_a.charge < 0:
                    left_attacks.append((st.id, "species", nuc_a.atom_map, nuc_a.z, c_a.atom_map, lg_a.atom_map, lg_a.z, True))

    if not left_attacks:
        return ordered_stages

    # 找每个攻击源下游可达的产物阶段，以及上游反应物阶段（覆盖通用背面进攻与 3D 伞形展开）
    stage_idx = {st.id: idx for idx, st in enumerate(ordered_stages)}
    target_attacks: dict[str, list[tuple[int, int, int, int, int, bool]]] = {}
    reactant_attacks: dict[str, list[tuple[int, int, int, int, int, bool]]] = {}
    for src_id, src_kind, nuc_map, nuc_z, c_map, lg_map, lg_z, is_methyl in left_attacks:
        atk_tuple = (nuc_map, nuc_z, c_map, lg_map, lg_z, is_methyl)
        reachable: set[str] = set()
        if any(out_adj.values()):
            q: deque[str] = deque(out_adj.get(src_id, ()))
            while q:
                cur = q.popleft()
                if cur in reachable:
                    continue
                reachable.add(cur)
                for nxt in out_adj.get(cur, ()):
                    if nxt not in reachable:
                        q.append(nxt)
        else:
            s_pos = stage_idx[src_id]
            for st in ordered_stages[s_pos + 1 :]:
                reachable.add(st.id)
        for rid in reachable:
            target_attacks.setdefault(rid, []).append(atk_tuple)

        if src_kind == "species":
            reactant_attacks.setdefault(src_id, []).append(atk_tuple)
        else:
            upstream: set[str] = set()
            if any(in_adj.values()):
                qb: deque[str] = deque(in_adj.get(src_id, ()))
                while qb:
                    cur = qb.popleft()
                    if cur in upstream:
                        continue
                    upstream.add(cur)
                    for prv in in_adj.get(cur, ()):
                        if prv not in upstream:
                            qb.append(prv)
            else:
                s_pos = stage_idx[src_id]
                for st in ordered_stages[:s_pos]:
                    upstream.add(st.id)
            for uid in upstream:
                reactant_attacks.setdefault(uid, []).append(atk_tuple)

    def _find_bonded_pair(
        mol: Mol2D,
        c_map: int,
        x_map: int,
        x_z: int,
        *,
        forbid_same_z_without_map: int | None = None,
    ) -> tuple[int, int] | None:
        """在通用分子中定位中心碳 c_i 及其直接共价相连的目标基团原子 x_i。"""
        cov_pairs: list[tuple[int, int]] = [
            (b.a, b.b) for b in mol.bonds if not b.partial
        ]
        if not cov_pairs:
            return None
        # 1) 精准原子映射匹配
        if c_map > 0 and x_map > 0:
            for a_i, b_i in cov_pairs:
                aa, ab = mol.atoms[a_i], mol.atoms[b_i]
                if aa.atom_map == c_map and ab.atom_map == x_map and aa.z == 6:
                    return (a_i, b_i)
                if ab.atom_map == c_map and aa.atom_map == x_map and ab.z == 6:
                    return (b_i, a_i)
        # 2) c_map + x_z 匹配
        if c_map > 0:
            hits: list[tuple[int, int]] = []
            for a_i, b_i in cov_pairs:
                aa, ab = mol.atoms[a_i], mol.atoms[b_i]
                if aa.atom_map == c_map and aa.z == 6 and ab.z == x_z:
                    if x_map > 0 and ab.atom_map > 0 and ab.atom_map != x_map:
                        continue
                    hits.append((a_i, b_i))
                elif ab.atom_map == c_map and ab.z == 6 and aa.z == x_z:
                    if x_map > 0 and aa.atom_map > 0 and aa.atom_map != x_map:
                        continue
                    hits.append((b_i, a_i))
            if len(hits) == 1:
                if forbid_same_z_without_map is not None and x_z == forbid_same_z_without_map:
                    if not (x_map > 0 and mol.atoms[hits[0][1]].atom_map == x_map):
                        return None
                return hits[0]
        return None

    out: list[MechStageSpec] = []
    for st in ordered_stages:
        if normalize_mech_stage_kind(st.kind) != "species":
            out.append(st)
            continue
        prod_attacks = target_attacks.get(st.id)
        reac_attacks = reactant_attacks.get(st.id)
        if not prod_attacks and not reac_attacks:
            out.append(st)
            continue

        new_units: list[Unit] = []
        changed = False
        for u in st.units:
            if u.is_placeholder or not u.mol.atoms or not any(not b.partial for b in u.mol.bonds):
                new_units.append(u)
                continue
            heavy = [i for i, a in enumerate(u.mol.atoms) if a.z > 1]
            is_two_heavy_methyl = False
            c_i_me, x_i_me = -1, -1
            if len(heavy) == 2:
                i0, i1 = heavy[0], heavy[1]
                a0, a1 = u.mol.atoms[i0], u.mol.atoms[i1]
                if a0.z == 6 and a0.h == 3 and a1.z != 6:
                    is_two_heavy_methyl = True
                    c_i_me, x_i_me = i0, i1
                elif a1.z == 6 and a1.h == 3 and a0.z != 6:
                    is_two_heavy_methyl = True
                    c_i_me, x_i_me = i1, i0

            did_unit = False
            if prod_attacks:
                if is_two_heavy_methyl:
                    c_a, x_a = u.mol.atoms[c_i_me], u.mol.atoms[x_i_me]
                    matched_prod = False
                    for nuc_map, nuc_z, c_map, _, lg_z, _ in prod_attacks:
                        if x_a.z != nuc_z:
                            continue
                        if nuc_map > 0 and x_a.atom_map > 0 and x_a.atom_map != nuc_map:
                            continue
                        if c_map > 0 and c_a.atom_map > 0 and c_a.atom_map != c_map:
                            continue
                        if x_a.z == lg_z and not (nuc_map > 0 and x_a.atom_map == nuc_map):
                            continue
                        matched_prod = True
                        break
                    if matched_prod:
                        if expand_walden_3d:
                            new_units.append(
                                _build_walden_3d_methyl_unit(u, c_i_me, x_i_me, x_on_right=False, bond_length=bond_length)
                            )
                            changed = True
                            did_unit = True
                        elif c_a.x < x_a.x - 0.5:
                            new_units.append(_mirror_unit_horizontal(u))
                            changed = True
                            did_unit = True
                else:
                    # 通用 SN2 产物：确保新接入的亲核基位于中心碳左侧（Nu.x < C.x）
                    for nuc_map, nuc_z, c_map, _, lg_z, _ in prod_attacks:
                        pair = _find_bonded_pair(
                            u.mol, c_map, nuc_map, nuc_z, forbid_same_z_without_map=lg_z
                        )
                        if pair is None:
                            continue
                        ci, nui = pair
                        if u.mol.atoms[nui].x > u.mol.atoms[ci].x + 0.5:
                            new_units.append(_mirror_unit_horizontal(u, preserve_chirality=True))
                            changed = True
                            did_unit = True
                        break

            if not did_unit and reac_attacks:
                if is_two_heavy_methyl:
                    c_a, x_a = u.mol.atoms[c_i_me], u.mol.atoms[x_i_me]
                    matched_reac = False
                    for _, _, c_map, lg_map, lg_z, _ in reac_attacks:
                        if x_a.z != lg_z:
                            continue
                        if c_map > 0 and c_a.atom_map > 0 and c_a.atom_map != c_map:
                            continue
                        if lg_map > 0 and x_a.atom_map > 0 and x_a.atom_map != lg_map:
                            continue
                        matched_reac = True
                        break
                    if matched_reac:
                        if expand_walden_3d:
                            new_units.append(
                                _build_walden_3d_methyl_unit(u, c_i_me, x_i_me, x_on_right=True, bond_length=bond_length)
                            )
                            changed = True
                            did_unit = True
                        elif x_a.x < c_a.x - 0.5:
                            new_units.append(_mirror_unit_horizontal(u))
                            changed = True
                            did_unit = True
                else:
                    # 通用 SN2 底物（如 EtBr / R-CH2-LG / R1R2CH-LG）：若离去基朝左面向亲核试剂（LG.x < C.x），水平翻转使其背向亲核试剂
                    for _, _, c_map, lg_map, lg_z, _ in reac_attacks:
                        pair = _find_bonded_pair(u.mol, c_map, lg_map, lg_z)
                        if pair is None:
                            continue
                        ci, lgi = pair
                        if u.mol.atoms[lgi].x < u.mol.atoms[ci].x - 0.5:
                            new_units.append(_mirror_unit_horizontal(u, preserve_chirality=True))
                            changed = True
                            did_unit = True
                        break

            if not did_unit:
                new_units.append(u)

        if changed:
            out.append(
                MechStageSpec(
                    id=st.id,
                    kind=st.kind,
                    units=new_units,
                    unit_coeffs=list(st.unit_coeffs),
                    label=st.label,
                    sublabel=st.sublabel,
                    annotations=st.annotations,
                    curved_arrows=st.curved_arrows,
                    bracket_charge=st.bracket_charge,
                    show_formal_charges=st.show_formal_charges,
                    show_radicals=st.show_radicals,
                    coord_template=st.coord_template,
                    template_params=st.template_params,
                )
            )
        else:
            out.append(st)
    return out
