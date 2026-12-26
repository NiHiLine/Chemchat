"""共振贡献式重原子骨架对齐与立体取向保持辅助。"""
from __future__ import annotations

import math

from ..model import Atom2D, Bond2D, Mol2D
from ..prepare import Unit
from .overlays import _open_direction


def _heavy_graph(
    mol: Mol2D,
) -> tuple[
    list[int],
    dict[int, set[int]],
    dict[int, list[int]],
    dict[int, int],
    dict[tuple[int, int], int],
]:
    """提取重原子拓扑图：重原子索引、重原子邻接表、显式氢列表、总氢数及重原子键级。"""
    heavy = [i for i, a in enumerate(mol.atoms) if a.z > 1]
    heavy_set = set(heavy)
    adj: dict[int, set[int]] = {i: set() for i in heavy}
    exp_h: dict[int, list[int]] = {i: [] for i in heavy}
    bond_order: dict[tuple[int, int], int] = {}
    for b in mol.bonds:
        if b.a in heavy_set and b.b in heavy_set:
            adj[b.a].add(b.b)
            adj[b.b].add(b.a)
            bond_order[(min(b.a, b.b), max(b.a, b.b))] = b.order
        elif b.a in heavy_set and mol.atoms[b.b].z == 1:
            exp_h[b.a].append(b.b)
        elif b.b in heavy_set and mol.atoms[b.a].z == 1:
            exp_h[b.b].append(b.a)
    total_h = {i: mol.atoms[i].h + len(exp_h[i]) for i in heavy}
    return heavy, adj, exp_h, total_h, bond_order


def _active_electronic_sig(
    mol: Mol2D,
    heavy_map: dict[int, int],
    bond_order: dict[tuple[int, int], int],
) -> tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int], ...]]:
    """计算重原子对齐后的离域电子签名（电荷/自由基原子位置 + 多重键位置）。"""
    charged_rad = tuple(
        sorted(
            (heavy_map[idx], mol.atoms[idx].charge, mol.atoms[idx].radical)
            for idx in heavy_map
            if mol.atoms[idx].charge != 0 or mol.atoms[idx].radical != 0
        )
    )
    multi_bonds = tuple(
        sorted(
            (min(heavy_map[u], heavy_map[v]), max(heavy_map[u], heavy_map[v]), order)
            for (u, v), order in bond_order.items()
            if order != 1
        )
    )
    return (charged_rad, multi_bonds)


def _find_skeleton_map(
    ref_mol: Mol2D,
    tgt_mol: Mol2D,
    used_sigs: set,
    *,
    require_h: bool = True,
) -> dict[int, int] | None:
    """寻找把 tgt_mol 重原子映射到 ref_mol 重原子的同构映射，优先给出尚未使用过的电子态落点。"""
    r_heavy, r_adj, _, r_th, _ = _heavy_graph(ref_mol)
    t_heavy, t_adj, _, t_th, t_bo = _heavy_graph(tgt_mol)
    if len(r_heavy) != len(t_heavy) or not r_heavy:
        return None
    if len(t_bo) != sum(len(v) for v in r_adj.values()) // 2:
        return None

    def sig_key(mol: Mol2D, idx: int, adj: dict[int, set[int]], th: dict[int, int]) -> tuple[int, int, int]:
        return (mol.atoms[idx].z, len(adj[idx]), th[idx] if require_h else -1)

    if sorted(sig_key(ref_mol, i, r_adj, r_th) for i in r_heavy) != sorted(
        sig_key(tgt_mol, i, t_adj, t_th) for i in t_heavy
    ):
        return None

    cands: dict[int, list[int]] = {}
    for ti in t_heavy:
        tk = sig_key(tgt_mol, ti, t_adj, t_th)
        cands[ti] = [ri for ri in r_heavy if sig_key(ref_mol, ri, r_adj, r_th) == tk]
        if not cands[ti]:
            return None

    active = {
        ti for ti in t_heavy
        if tgt_mol.atoms[ti].charge != 0 or tgt_mol.atoms[ti].radical != 0
    }
    for (u, v), order in t_bo.items():
        if order != 1:
            active.add(u)
            active.add(v)

    order: list[int] = []
    remaining = set(t_heavy)
    placed_set: set[int] = set()
    while remaining:
        nxt = min(
            remaining,
            key=lambda ti: (
                0 if ti in active else 1,
                -sum(1 for nb in t_adj[ti] if nb in placed_set) if placed_set else 0,
                len(cands[ti]),
                -len(t_adj[ti]),
                ti,
            ),
        )
        order.append(nxt)
        remaining.remove(nxt)
        placed_set.add(nxt)

    for ti in t_heavy:
        ta = tgt_mol.atoms[ti]
        cands[ti].sort(
            key=lambda ri: (
                0 if (ta.atom_map > 0 and ref_mol.atoms[ri].atom_map == ta.atom_map) else 1,
                0 if math.hypot(ref_mol.atoms[ri].x - ta.x, ref_mol.atoms[ri].y - ta.y) < 0.5 else 1,
                0 if ri == ti else 1,
                ri,
            )
        )

    n = len(order)
    mapping: dict[int, int] = {}
    used_r: set[int] = set()
    first_valid: dict[int, int] | None = None
    best_unused: dict[int, int] | None = None
    best_unused_score: tuple[int, int, int] | None = None
    visited = [0]
    max_visits = 4000
    active_last_idx = max((idx for idx, ti in enumerate(order) if ti in active), default=-1)
    seen_active: set[tuple[tuple[int, int], ...]] = set()
    has_maps = any(tgt_mol.atoms[x].atom_map > 0 for x in t_heavy)

    def backtrack(idx: int) -> None:
        nonlocal first_valid, best_unused, best_unused_score
        if visited[0] >= max_visits:
            return
        visited[0] += 1
        if idx == n:
            sig = _active_electronic_sig(tgt_mol, mapping, t_bo)
            if first_valid is None:
                first_valid = dict(mapping)
            if sig not in used_sigs:
                am_matches = sum(
                    1
                    for ti, ri in mapping.items()
                    if tgt_mol.atoms[ti].atom_map > 0 and ref_mol.atoms[ri].atom_map == tgt_mol.atoms[ti].atom_map
                )
                pos_matches = sum(
                    1
                    for ti, ri in mapping.items()
                    if math.hypot(ref_mol.atoms[ri].x - tgt_mol.atoms[ti].x, ref_mol.atoms[ri].y - tgt_mol.atoms[ti].y)
                    < 0.5
                )
                idx_matches = sum(1 for ti, ri in mapping.items() if ti == ri)
                score = (am_matches, pos_matches, idx_matches)
                if best_unused is None or score > best_unused_score:
                    best_unused = dict(mapping)
                    best_unused_score = score
            return

        if best_unused is not None and idx > active_last_idx:
            return

        ti = order[idx]
        for ri in cands[ti]:
            if ri in used_r:
                continue
            if any(nb in mapping and mapping[nb] not in r_adj[ri] for nb in t_adj[ti]):
                continue
            mapping[ti] = ri
            used_r.add(ri)
            if idx == active_last_idx and active:
                partial_sig = _active_electronic_sig(tgt_mol, mapping, t_bo)
                if first_valid is not None and partial_sig in used_sigs:
                    mapping.pop(ti)
                    used_r.remove(ri)
                    continue
                akey = tuple((a, mapping[a]) for a in sorted(active))
                if akey in seen_active:
                    mapping.pop(ti)
                    used_r.remove(ri)
                    continue
                seen_active.add(akey)
            backtrack(idx + 1)
            mapping.pop(ti)
            used_r.remove(ri)
            if best_unused is not None and not has_maps and idx <= active_last_idx:
                return

    backtrack(0)
    return best_unused if best_unused is not None else first_valid


def _stereo_orientation_flipped(
    old_atoms: list[Atom2D],
    new_atoms: list[Atom2D],
    bonds: list[Bond2D],
    center_idx: int,
) -> bool:
    """判定手性中心周围 2D 邻居排列的手性绕向是否因对称映射而翻转。"""
    nbrs = [b.b if b.a == center_idx else b.a for b in bonds if b.a == center_idx or b.b == center_idx]
    if len(nbrs) < 2:
        return False
    oc = old_atoms[center_idx]
    nc = new_atoms[center_idx]
    for i in range(len(nbrs)):
        for j in range(i + 1, len(nbrs)):
            u, v = nbrs[i], nbrs[j]
            old_cross = (old_atoms[u].x - oc.x) * (old_atoms[v].y - oc.y) - (
                old_atoms[u].y - oc.y
            ) * (old_atoms[v].x - oc.x)
            new_cross = (new_atoms[u].x - nc.x) * (new_atoms[v].y - nc.y) - (
                new_atoms[u].y - nc.y
            ) * (new_atoms[v].x - nc.x)
            if abs(old_cross) > 1.0 and abs(new_cross) > 1.0:
                return (old_cross * new_cross) < -1e-6
    return False


def _apply_skeleton_map(ref_mol: Mol2D, tgt_mol: Mol2D, heavy_map: dict[int, int]) -> Mol2D:
    """将 tgt_mol 的重原子 2D 坐标对齐到 ref_mol，保留 tgt_mol 的键级/电荷/自由基及立体语义。"""
    _, _, r_exp_h, _, _ = _heavy_graph(ref_mol)
    r_lens = [
        math.hypot(ref_mol.atoms[b.a].x - ref_mol.atoms[b.b].x, ref_mol.atoms[b.a].y - ref_mol.atoms[b.b].y)
        for b in ref_mol.bonds
    ]
    mean_bl = (sum(r_lens) / len(r_lens)) if r_lens else 14.4

    new_atoms = [
        Atom2D(
            z=a.z,
            symbol=a.symbol,
            x=a.x,
            y=a.y,
            h=a.h,
            charge=a.charge,
            radical=a.radical,
            atom_map=a.atom_map,
        )
        for a in tgt_mol.atoms
    ]
    for ti, ri in heavy_map.items():
        new_atoms[ti].x = ref_mol.atoms[ri].x
        new_atoms[ti].y = ref_mol.atoms[ri].y

    # 显式氢（如有）尽量复用 ref_mol 对应重原子上的显式氢坐标，否则沿空旷方向外推
    used_ref_h: set[int] = set()
    temp_mol = Mol2D(new_atoms, list(tgt_mol.bonds))
    for b in tgt_mol.bonds:
        h_idx, heavy_idx = (
            (b.a, b.b)
            if tgt_mol.atoms[b.a].z == 1 and b.b in heavy_map
            else ((b.b, b.a) if tgt_mol.atoms[b.b].z == 1 and b.a in heavy_map else (None, None))
        )
        if h_idx is None or heavy_idx is None:
            continue
        ri = heavy_map[heavy_idx]
        cand_rhs = [rh for rh in r_exp_h.get(ri, ()) if rh not in used_ref_h]
        if cand_rhs:
            rh = cand_rhs[0]
            used_ref_h.add(rh)
            new_atoms[h_idx].x = ref_mol.atoms[rh].x
            new_atoms[h_idx].y = ref_mol.atoms[rh].y
        else:
            ux, uy = _open_direction(temp_mol, heavy_idx)
            new_atoms[h_idx].x = new_atoms[heavy_idx].x + ux * mean_bl
            new_atoms[h_idx].y = new_atoms[heavy_idx].y + uy * mean_bl

    flip_cache: dict[int, bool] = {}
    new_bonds: list[Bond2D] = []
    for b in tgt_mol.bonds:
        stereo = b.stereo
        if stereo in ("wedge", "hash"):
            flipped = flip_cache.get(b.a)
            if flipped is None:
                flipped = _stereo_orientation_flipped(tgt_mol.atoms, new_atoms, tgt_mol.bonds, b.a)
                flip_cache[b.a] = flipped
            if flipped:
                stereo = "hash" if stereo == "wedge" else "wedge"
        new_bonds.append(Bond2D(a=b.a, b=b.b, order=b.order, stereo=stereo, partial=b.partial))

    return Mol2D(
        atoms=new_atoms,
        bonds=new_bonds,
        name=tgt_mol.name,
        sub=tgt_mol.sub,
        formula=tgt_mol.formula,
    )


def align_resonance_units(units: list[Unit]) -> list[Unit]:
    """将同骨架共振贡献式对齐到首贡献式的重原子 2D 骨架，并自动对对称离域端基做落点差分。"""
    if len(units) < 2:
        return list(units)

    ref_idx: int | None = None
    for idx, u in enumerate(units):
        if not u.is_placeholder and u.mol.atoms and any(a.z > 1 for a in u.mol.atoms):
            ref_idx = idx
            break
    if ref_idx is None:
        return list(units)

    ref_mol = units[ref_idx].mol
    r_heavy, _, _, _, r_bo = _heavy_graph(ref_mol)
    used_sigs = {_active_electronic_sig(ref_mol, {i: i for i in r_heavy}, r_bo)}

    out: list[Unit] = []
    for idx, u in enumerate(units):
        if idx == ref_idx or u.is_placeholder or not u.mol.atoms:
            out.append(u)
            continue
        hmap = _find_skeleton_map(ref_mol, u.mol, used_sigs, require_h=True)
        if hmap is None:
            hmap = _find_skeleton_map(ref_mol, u.mol, used_sigs, require_h=False)
        if hmap is None:
            out.append(u)
            continue
        _, _, _, _, t_bo = _heavy_graph(u.mol)
        used_sigs.add(_active_electronic_sig(u.mol, hmap, t_bo))
        aligned_mol = _apply_skeleton_map(ref_mol, u.mol, hmap)
        out.append(
            Unit(
                mol=aligned_mol,
                smiles=u.smiles,
                source=u.source,
                formula=u.formula,
                mw=u.mw,
                warnings=list(u.warnings),
                is_placeholder=u.is_placeholder,
                query=u.query,
            )
        )
    return out
