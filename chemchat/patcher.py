"""CDXML 差量 DOM Patch 引擎（ISSUE-008）。

严格遵守 CDXML DOM 局部修改三红线：
  1. 完整保留原 CDXML 的 <?xml ...?> 声明与 <!DOCTYPE CDXML ...> 头；
  2. 新增节点 ID 从全文档 max_numeric_id(root) + 1 递增分配；
  3. 保留未知属性与 <objecttag> 子节点；严禁修改 <CDXML> 根节点属性，非目标对象零位移。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math
import re
import statistics
import xml.etree.ElementTree as ET

from .cdxml import CJK_FONT_NAME, FONT_ID, GREEK_FONT_NAME, _fragment as _render_fragment_xml, _wrap_width
from .geom.metrics import measure_runs, text_bbox_from_baseline
from .model import BOND_LEN, Mol2D, Rect
from .richtext import FACE_PLAIN, rich_runs_detailed, runs_to_elements
from .selection import _extract_fragment_semantics, _fragment_caption_text, find_fragment_caption
from .style_apply import (
    _ensure_font_in_table,
    _fmt,
    _fmt_num,
    _fragment_centroid,
    _shift_element,
    _tokenize_with_formulas,
    element_bbox,
    extract_xml_header,
    max_numeric_id,
    normalize_bloated_page_width_pages,
    parse_floats,
    resolve_target_elements,
    serialize_cdxml,
)

_PATCH_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_PATCH_HV_NU_RE = re.compile(r"\u03bd|(?<![A-Za-z0-9])h[v\u03bd](?![A-Za-z0-9])")


def _has_cjk(text: str) -> bool:
    return bool(text and _PATCH_CJK_RE.search(text))


@dataclass
class PatchCandidate:
    """多候选消歧时的单个候选对象描述。"""

    id: str
    kind: str
    summary: str
    bbox: Rect | None = None
    centroid: tuple[float, float] | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "summary": self.summary,
            "bbox": (
                [round(self.bbox.left, 2), round(self.bbox.top, 2), round(self.bbox.right, 2), round(self.bbox.bottom, 2)]
                if self.bbox is not None
                else None
            ),
            "centroid": (
                [round(self.centroid[0], 2), round(self.centroid[1], 2)]
                if self.centroid is not None
                else None
            ),
        }


@dataclass
class PatchReport:
    """差量 DOM Patch 执行结果。"""

    cdxml: str
    applied: int = 0
    operations_applied: list[str] = field(default_factory=list)
    changed_ids: list[str] = field(default_factory=list)
    needs_confirmation: bool = False
    confirmation_prompt: str = ""
    candidates: list[PatchCandidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _canonical_smiles(smiles: str) -> str:
    s = (smiles or "").strip()
    if not s:
        return ""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        pass
    return s


def _resolve_target_smiles_and_name(smiles: str, name: str) -> tuple[str, str]:
    """将目标 SMILES 或化合物名称解析为 (resolved_smiles, display_name)（完整保留中文显示名称）。"""
    from .compounds import Compound, resolve

    smi = (smiles or "").strip()
    nm = (name or "").strip()
    if smi and nm:
        comp = Compound(query=nm, display=nm, smiles=smi)
        resolve(comp, use_pubchem=False)
        return comp.smiles, (nm if _has_cjk(nm) else (comp.display or nm))
    if smi:
        return smi, ""
    if nm:
        comp = Compound(query=nm, display=(nm if _has_cjk(nm) else ""))
        resolve(comp)
        if not comp.smiles:
            raise ValueError(f"无法解析化合物：{nm}")
        return comp.smiles, (nm if _has_cjk(nm) else (comp.display or nm))
    raise ValueError("replace_fragment 缺少 new_smiles 或 new_name")


def _default_resolve_mol(smiles: str, name: str) -> Mol2D:
    """将目标 SMILES 或化合物名称解析为带 2D 坐标的 Mol2D（完整保留中文显示名称）。"""
    from .chem2d import depict

    resolved_smi, disp = _resolve_target_smiles_and_name(smiles, name)
    return depict(resolved_smi, disp).mol2d


def _fragment_to_rdmol_and_coords(frag: ET.Element):
    """从 CDXML <fragment> 提取 RDKit Mol 及对应节点 2D 坐标（pt，Y 向下）。"""
    from rdkit import Chem

    rw = Chem.RWMol()
    id_to_idx: dict[str, int] = {}
    coords: list[tuple[float, float]] = []

    for n in frag.findall("n"):
        nid = n.get("id")
        p = parse_floats(n.get("p"), 2)
        if not nid or not p:
            continue
        ntype = (n.get("NodeType") or "").strip()
        if ntype in ("GenericNickname", "ExternalConnectionPoint", "Unspecified"):
            z = 0
        else:
            try:
                z = int(n.get("Element") or "6")
            except ValueError:
                z = 6
        atom = Chem.Atom(max(0, z))
        if n.get("Charge"):
            try:
                atom.SetFormalCharge(int(n.get("Charge") or "0"))
            except ValueError:
                pass
        idx = rw.AddAtom(atom)
        id_to_idx[nid] = idx
        coords.append((p[0], p[1]))

    btype_map = {
        "1": Chem.BondType.SINGLE,
        "2": Chem.BondType.DOUBLE,
        "3": Chem.BondType.TRIPLE,
        "1.5": Chem.BondType.AROMATIC,
    }
    for b in frag.findall("b"):
        if (b.get("Display") or "").strip() == "Dash":
            continue
        ia = id_to_idx.get(b.get("B") or "")
        ib = id_to_idx.get(b.get("E") or "")
        if ia is None or ib is None or ia == ib:
            continue
        if rw.GetBondBetweenAtoms(ia, ib) is None:
            bt = btype_map.get((b.get("Order") or "1").strip(), Chem.BondType.SINGLE)
            rw.AddBond(ia, ib, bt)

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        try:
            Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            pass
    return mol, coords


def _exo_mismatch_score(old_rdmol, old_match: tuple[int, ...], new_rdmol, new_match: tuple[int, ...]) -> tuple[int, int]:
    """衡量两组 MCS 映射在环外/非 MCS 取代连接位点上的一致性（越小越匹配）。"""
    old_set = set(old_match)
    new_set = set(new_match)
    site_diff = 0
    deg_diff = 0
    for oi, ni in zip(old_match, new_match):
        o_exo = sum(1 for nb in old_rdmol.GetAtomWithIdx(oi).GetNeighbors() if nb.GetIdx() not in old_set)
        n_exo = sum(1 for nb in new_rdmol.GetAtomWithIdx(ni).GetNeighbors() if nb.GetIdx() not in new_set)
        if (o_exo > 0) != (n_exo > 0):
            site_diff += 1
        deg_diff += abs(o_exo - n_exo)
    return site_diff, deg_diff


def _weighted_kabsch_2d(
    old_rdmol,
    old_coords: list[tuple[float, float]],
    old_match: tuple[int, ...],
    new_rdmol,
    new_coords: list[tuple[float, float]],
    new_matches: tuple[tuple[int, ...], ...],
    *,
    hetero_weight: float = 3.0,
) -> tuple[float, float, tuple[int, ...]] | None:
    """计算 3× 杂原子加权 2D Kabsch 刚体旋转（det=+1），返回 (weighted_rmsd, theta_rad, best_match)。"""
    weights = [
        hetero_weight if old_rdmol.GetAtomWithIdx(oi).GetAtomicNum() != 6 else 1.0
        for oi in old_match
    ]
    w_sum = sum(weights)
    if w_sum <= 1e-9:
        return None

    o_pts = [old_coords[oi] for oi in old_match]
    cox = sum(w * p[0] for w, p in zip(weights, o_pts)) / w_sum
    coy = sum(w * p[1] for w, p in zip(weights, o_pts)) / w_sum
    vo = [(p[0] - cox, p[1] - coy) for p in o_pts]

    best_key: tuple[float, int, int, float] | None = None
    best_out: tuple[float, float, tuple[int, ...]] | None = None

    for nm in new_matches:
        n_pts = [new_coords[ni] for ni in nm]
        cnx = sum(w * p[0] for w, p in zip(weights, n_pts)) / w_sum
        cny = sum(w * p[1] for w, p in zip(weights, n_pts)) / w_sum
        vn = [(p[0] - cnx, p[1] - cny) for p in n_pts]

        # 求解旋转角 theta 将 vn 旋至 vo：R(theta) @ vn ≈ vo
        num = sum(w * (nx * oy - ny * ox) for w, (nx, ny), (ox, oy) in zip(weights, vn, vo))
        den = sum(w * (nx * ox + ny * oy) for w, (nx, ny), (ox, oy) in zip(weights, vn, vo))
        theta = math.atan2(num, den)
        ca, sa = math.cos(theta), math.sin(theta)

        w_sq = 0.0
        for w, (nx, ny), (ox, oy) in zip(weights, vn, vo):
            rx = nx * ca - ny * sa
            ry = nx * sa + ny * ca
            w_sq += w * ((rx - ox) ** 2 + (ry - oy) ** 2)
        w_rmsd = math.sqrt(w_sq / w_sum)
        site_diff, deg_diff = _exo_mismatch_score(old_rdmol, old_match, new_rdmol, nm)
        key = (round(w_rmsd, 2), site_diff, deg_diff, abs(math.degrees(theta)))
        if best_key is None or key < best_key:
            best_key = key
            best_out = (w_rmsd, theta, nm)
    return best_out


def _rotate_mol2d_in_place(mol: Mol2D, theta_rad: float) -> None:
    if abs(theta_rad) <= 1e-7 or not mol.atoms:
        return
    ca, sa = math.cos(theta_rad), math.sin(theta_rad)
    for a in mol.atoms:
        nx = a.x * ca - a.y * sa
        ny = a.x * sa + a.y * ca
        a.x, a.y = nx, ny


def _build_mcs_aligned_replacement(
    old_frag: ET.Element,
    op,
    target_bl: float,
    resolver,
) -> tuple[Mol2D, tuple[float, float] | None, tuple[float, float] | None]:
    """构建替换后的 Mol2D，当与旧片段共享 >= 3 原子 MCS 时，通过 coord_map + 3× 杂原子加权
    Kabsch 刚体旋转锁定母核朝向（Δθ_MCS <= 2.0°）并返回 (mol, old_mcs_centroid, new_mcs_centroid)。"""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS
    from rdkit.Geometry import Point2D

    from . import chem2d

    if resolver is not None:
        mol = resolver(op.new_smiles, op.new_name)
        mol = _scale_mol_bond_length(mol, target_bl)
        return mol, None, None

    old_rdmol, old_coords = _fragment_to_rdmol_and_coords(old_frag)
    has_old = old_rdmol is not None and old_rdmol.GetNumAtoms() >= 3 and len(old_coords) == old_rdmol.GetNumAtoms()

    resolved_smi, disp = _resolve_target_smiles_and_name(op.new_smiles, op.new_name)
    new_rdmol = Chem.MolFromSmiles(resolved_smi)
    if new_rdmol is None:
        raise ValueError(f"invalid SMILES: {resolved_smi}")
    mol = None
    depicted_with_cmap = False

    query = None
    old_match: tuple[int, ...] = ()
    if has_old and new_rdmol is not None and new_rdmol.GetNumAtoms() >= 3:
        try:
            mcs_res = rdFMCS.FindMCS(
                [old_rdmol, new_rdmol],
                timeout=2,
                ringMatchesRingOnly=True,
                completeRingsOnly=True,
                atomCompare=rdFMCS.AtomCompare.CompareElements,
                bondCompare=rdFMCS.BondCompare.CompareOrder,
            )
            if mcs_res.numAtoms >= 3 and mcs_res.smartsString:
                query = Chem.MolFromSmarts(mcs_res.smartsString)
                if query is not None:
                    old_match = old_rdmol.GetSubstructMatch(query)
        except Exception:
            query = None
            old_match = ()

    if mol is None:
        assert new_rdmol is not None
        coord_map: dict[int, Point2D] | None = None
        if query is not None and old_match:
            new_matches = new_rdmol.GetSubstructMatches(query, uniquify=False)
            if new_matches:
                best_init = min(
                    new_matches,
                    key=lambda nm: _exo_mismatch_score(old_rdmol, old_match, new_rdmol, nm),
                )
                pt_to_ang = 1.5 / target_bl if target_bl > 0.1 else (1.5 / BOND_LEN)
                coord_map = {
                    int(ni): Point2D(old_coords[oi][0] * pt_to_ang, -old_coords[oi][1] * pt_to_ang)
                    for oi, ni in zip(old_match, best_init)
                }
        if coord_map:
            dep = chem2d.depict_mol(
                new_rdmol,
                name=disp,
                align_backbone=False,
                bond_length=target_bl,
                coord_map=coord_map,
                check_clash=True,
                fallback_on_distort=True,
            )
            depicted_with_cmap = True
        else:
            dep = chem2d.depict_mol(
                new_rdmol,
                name=disp,
                align_backbone=True,
                bond_length=target_bl,
            )
        mol = _scale_mol_bond_length(dep.mol2d, target_bl)

    if query is None or not old_match:
        return mol, None, None

    # 第二阶段：3× 杂原子加权 2D Kabsch 刚体旋转精修（保证 Δθ_MCS <= 2.0°）
    cand_rdmol = chem2d._mol2d_to_sanitized_rdmol(mol)
    cand_matches = cand_rdmol.GetSubstructMatches(query, uniquify=False)
    if not cand_matches:
        return mol, None, None

    cand_coords = [(a.x, a.y) for a in mol.atoms]
    kabsch = _weighted_kabsch_2d(
        old_rdmol,
        old_coords,
        old_match,
        cand_rdmol,
        cand_coords,
        cand_matches,
        hetero_weight=3.0,
    )
    if kabsch is None:
        return mol, None, None

    _, best_theta, best_cm = kabsch
    # 若 coord_map 回退或出现任何可见角度漂移，直接施加最优 2D 刚体旋转锁定朝向
    if (not depicted_with_cmap) or abs(math.degrees(best_theta)) > 0.05:
        _rotate_mol2d_in_place(mol, best_theta)

    old_mcs_cent = (
        sum(old_coords[oi][0] for oi in old_match) / len(old_match),
        sum(old_coords[oi][1] for oi in old_match) / len(old_match),
    )
    new_mcs_cent = (
        sum(mol.atoms[ni].x for ni in best_cm) / len(best_cm),
        sum(mol.atoms[ni].y for ni in best_cm) / len(best_cm),
    )
    return mol, old_mcs_cent, new_mcs_cent


def _scale_mol_bond_length(mol: Mol2D, target_bond_len: float) -> Mol2D:
    """将 Mol2D 的中位键长等比例缩放到目标键长。"""
    if not mol.atoms or not mol.bonds or target_bond_len <= 0.1:
        return mol
    lengths: list[float] = []
    for b in mol.bonds:
        a1, a2 = mol.atoms[b.a], mol.atoms[b.b]
        d = math.hypot(a2.x - a1.x, a2.y - a1.y)
        if d > 0.1:
            lengths.append(d)
    if not lengths:
        return mol
    cur = statistics.median(lengths)
    if cur <= 0.1 or abs(cur - target_bond_len) < 1e-3:
        return mol
    scale = target_bond_len / cur
    cx = sum(a.x for a in mol.atoms) / len(mol.atoms)
    cy = sum(a.y for a in mol.atoms) / len(mol.atoms)
    for a in mol.atoms:
        a.x = cx + (a.x - cx) * scale
        a.y = cy + (a.y - cy) * scale
    return mol


def _fragment_median_bond_length(frag: ET.Element) -> float:
    pos: dict[str, tuple[float, float]] = {}
    for n in frag.findall("n"):
        nid = n.get("id")
        p = parse_floats(n.get("p"), 2)
        if nid and p:
            pos[nid] = (p[0], p[1])
    lengths: list[float] = []
    for b in frag.findall("b"):
        pa = pos.get(b.get("B") or "")
        pb = pos.get(b.get("E") or "")
        if pa and pb:
            d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if d > 0.1:
                lengths.append(d)
    return statistics.median(lengths) if lengths else BOND_LEN


def _valid_elements_for_op(
    root: ET.Element,
    parent_map: dict[ET.Element, ET.Element],
    op_kind: str,
) -> list[ET.Element]:
    """按操作类型收集文档中所有合法的可编辑目标节点（有序）。"""
    out: list[ET.Element] = []
    for el in root.iter():
        p = parent_map.get(el)
        if op_kind == "replace_fragment":
            if el.tag == "fragment" and (p is None or p.tag != "n"):
                out.append(el)
        elif op_kind == "update_text":
            if el.tag == "t" and (p is None or p.tag != "n"):
                out.append(el)
        elif op_kind == "resize_arrow":
            if el.tag == "arrow":
                out.append(el)
    return out


def _describe_element(el: ET.Element, parent_map: dict[ET.Element, ET.Element]) -> PatchCandidate:
    eid = str(el.get("id") or "")
    bb = element_bbox(el)
    if el.tag == "fragment":
        cent = _fragment_centroid(el) or (bb.cx, bb.cy if bb is not None else 0.0)
        smi, _ = _extract_fragment_semantics(el)
        cap = _fragment_caption_text(el, parent_map.get(el))
        parts = []
        if cap:
            parts.append(cap)
        if smi:
            parts.append(f"SMILES: {smi}")
        if not parts:
            parts.append(f"{len(el.findall('n'))} atoms")
        return PatchCandidate(
            id=eid,
            kind="fragment",
            summary=f"结构 #{eid}（{' / '.join(parts)}）",
            bbox=bb,
            centroid=cent if isinstance(cent, tuple) else None,
        )
    if el.tag == "t":
        txt = "".join(el.itertext()).strip()
        tp = parse_floats(el.get("p"), 2)
        cent = (bb.cx, bb.cy) if bb is not None else ((tp[0], tp[1]) if tp else None)
        return PatchCandidate(
            id=eid,
            kind="text",
            summary=f'文本 #{eid}「{txt}」',
            bbox=bb,
            centroid=cent,
        )
    if el.tag == "arrow":
        h = parse_floats(el.get("Head3D"), 2)
        t = parse_floats(el.get("Tail3D"), 2)
        cent = ((h[0] + t[0]) / 2.0, (h[1] + t[1]) / 2.0) if (h and t) else ((bb.cx, bb.cy) if bb is not None else None)
        length = math.hypot(h[0] - t[0], h[1] - t[1]) if (h and t) else None
        len_s = f"{length:.1f} pt" if length is not None else "未知长度"
        return PatchCandidate(
            id=eid,
            kind="arrow",
            summary=f"箭头 #{eid}（长度 {len_s}）",
            bbox=bb,
            centroid=cent,
        )
    return PatchCandidate(id=eid, kind=el.tag, summary=f"{el.tag} #{eid}", bbox=bb)


def _filter_candidates(
    pool: list[ET.Element],
    op,
    parent_map: dict[ET.Element, ET.Element],
) -> list[ET.Element]:
    """按 target_text / target_smiles / target_name / target_index 过滤候选节点。"""
    filtered = list(pool)

    target_text = (getattr(op, "target_text", "") or "").strip()
    if target_text:
        tl = target_text.lower()
        if getattr(op, "op", "") == "replace_fragment":
            exact = [el for el in filtered if _fragment_caption_text(el, parent_map.get(el)).strip().lower() == tl]
            filtered = exact or [
                el for el in filtered if tl in _fragment_caption_text(el, parent_map.get(el)).strip().lower()
            ]
        else:
            exact = [el for el in filtered if "".join(el.itertext()).strip().lower() == tl]
            if exact:
                filtered = exact
            else:
                filtered = [el for el in filtered if tl in "".join(el.itertext()).strip().lower()]

    target_smiles = (getattr(op, "target_smiles", "") or "").strip()
    if target_smiles and getattr(op, "op", "") == "replace_fragment":
        want = _canonical_smiles(target_smiles)
        matched_smi: list[ET.Element] = []
        for el in filtered:
            smi, _ = _extract_fragment_semantics(el)
            if smi and _canonical_smiles(smi) == want:
                matched_smi.append(el)
        filtered = matched_smi

    target_name = (getattr(op, "target_name", "") or "").strip()
    if target_name and getattr(op, "op", "") == "replace_fragment":
        nl = target_name.lower()
        by_cap = [
            el for el in filtered
            if nl in _fragment_caption_text(el, parent_map.get(el)).lower()
        ]
        if by_cap:
            filtered = by_cap
        else:
            # 尝试按名称解析 SMILES 匹配
            try:
                from .compounds import Compound, resolve

                comp = Compound(query=target_name)
                resolve(comp)
                want_smi = _canonical_smiles(comp.smiles)
                if want_smi:
                    filtered = [
                        el for el in filtered
                        if _canonical_smiles(_extract_fragment_semantics(el)[0]) == want_smi
                    ]
            except Exception:
                pass

    target_index = getattr(op, "target_index", None)
    if target_index is not None:
        idx = int(target_index) - 1
        if 0 <= idx < len(filtered):
            filtered = [filtered[idx]]
        else:
            filtered = []

    return filtered


def _resolve_op_target(
    root: ET.Element,
    parent_map: dict[ET.Element, ET.Element],
    op,
    selection_cdxml: str | None,
    use_selection: bool,
) -> tuple[ET.Element | None, list[PatchCandidate], str]:
    """解析单个 Patch 操作的目标节点。

    返回 (命中节点或 None, 候选列表, 错误/警告信息)。
    当 len(候选列表) >= 2 时表示需要向用户反问确认。
    """
    valid_pool = _valid_elements_for_op(root, parent_map, op.op)
    valid_set = set(valid_pool)

    # 1. 显式 target_id 优先
    tid = str(getattr(op, "target_id", "") or "").strip()
    if tid:
        for el in root.iter():
            if el.get("id") == tid:
                if el in valid_set:
                    return el, [], ""
                if el.tag == "group" and op.op == "replace_fragment":
                    frags = [f for f in el.findall("fragment") if f in valid_set]
                    if len(frags) == 1:
                        return frags[0], [], ""
        return None, [], f"未在当前画布中找到 id={tid} 的目标对象。"

    # 2. 活跃选区优先
    pool: list[ET.Element] = []
    if use_selection and selection_cdxml:
        scope_kind, targets = resolve_target_elements(root, selection_cdxml, "selection")
        if scope_kind == "selection" and targets:
            pool = [el for el in valid_pool if el in targets]
            if not pool and op.op == "replace_fragment":
                # 若选区命中了 group，展开其中的 fragment
                for el in valid_pool:
                    p = parent_map.get(el)
                    if p is not None and p in targets:
                        pool.append(el)

    from_selection = bool(pool)

    # 3. 无选区时全画布按条件检索
    if not pool:
        pool = valid_pool

    if not pool:
        kind_zh = {"replace_fragment": "结构片段", "update_text": "文本标注", "resize_arrow": "反应箭头"}.get(op.op, "对象")
        return None, [], f"当前画布中没有可编辑的{kind_zh}。"

    matches = _filter_candidates(pool, op, parent_map)
    if not matches and from_selection and len(pool) == 1 and getattr(op, "target_index", None) is None:
        return pool[0], [], ""
    if not matches:
        return None, [], "未匹配到符合条件的目标对象，请先在 ChemDraw 中选中目标或更具体地描述它。"
    if len(matches) == 1:
        return matches[0], [], ""

    cands = [_describe_element(el, parent_map) for el in matches]
    return None, cands, ""


def _refresh_parent_group_bbox(parent: ET.Element | None) -> None:
    if parent is None or parent.tag != "group":
        return
    if parent.get("BoundingBox") is not None:
        gb = element_bbox(parent)
        if gb is not None:
            parent.set("BoundingBox", f"{_fmt(gb.left)} {_fmt(gb.top)} {_fmt(gb.right)} {_fmt(gb.bottom)}")


def _update_text_element_in_place(
    t_el: ET.Element,
    new_text: str,
    *,
    format_formulas: bool,
    default_font_size: float,
    root: ET.Element | None = None,
    id_iter: itertools.count | None = None,
) -> None:
    """原地更新 <t> 节点文本，保留 p、id、未知属性、<objecttag> 及原有字体/字号/颜色，并严格执行 CJK/拉丁字符级分片。"""
    runs = t_el.findall("s")
    other_children = [ch for ch in list(t_el) if ch.tag != "s"]
    first_s = runs[0] if runs else None
    font_id = (first_s.get("font") if first_s is not None else None) or str(FONT_ID)
    size_str = (first_s.get("size") if first_s is not None else None) or _fmt_num(default_font_size)
    color = first_s.get("color") if first_s is not None else None
    orig_face_str = (first_s.get("face") if first_s is not None else None) or "0"
    try:
        orig_face = int(orig_face_str)
    except ValueError:
        orig_face = FACE_PLAIN
    try:
        fs_val = float(size_str)
    except ValueError:
        fs_val = default_font_size

    cjk_font_id: str | None = None
    greek_font_id: str | None = None
    if root is not None:
        # 若原字体本身为 CJK 字体，优先找文档非 CJK 主字体作为拉丁 run 字体
        fmap = {str(f.get("id")): str(f.get("name") or "") for f in root.findall("./fonttable/font") if f.get("id")}
        cur_fname = fmap.get(font_id, "").lower()
        if any(tok in cur_fname for tok in ("yahei", "simhei", "pingfang", "noto sans cjk", "source han")):
            font_id = str(root.get("CaptionFont") or root.get("LabelFont") or FONT_ID)
        if _has_cjk(new_text):
            nxt_box = [next(id_iter) if id_iter is not None else (max_numeric_id(root) + 1)]
            before = nxt_box[0]
            cjk_font_id = _ensure_font_in_table(root, CJK_FONT_NAME, nxt_box, charset="gb2312")
            # 若已有 CJK 字体且消耗了 id_iter，无需回退（递增 ID 仍严格单调 > max_id）
            _ = before
        if _PATCH_HV_NU_RE.search(new_text or ""):
            nxt_box_g = [next(id_iter) if id_iter is not None else (max_numeric_id(root) + 1)]
            greek_font_id = _ensure_font_in_table(root, GREEK_FONT_NAME, nxt_box_g)

    for s in list(runs):
        t_el.remove(s)
    for ch in other_children:
        t_el.remove(ch)
    t_el.text = None

    if format_formulas and new_text:
        res = rich_runs_detailed(
            new_text,
            base_face=orig_face,
            formulas=True,
            italics=True,
            formula_mode="explicit",
        )
        run_list = res.runs or [(new_text, orig_face)]
    else:
        run_list = [(new_text, orig_face)]

    created = runs_to_elements(
        t_el,
        run_list,
        font_id,
        size_str,
        color=color,
        greek_font_id=greek_font_id,
        cjk_font_id=cjk_font_id,
    )
    for ch in other_children:
        t_el.append(ch)

    if t_el.get("WordWrapWidth") is not None:
        t_el.set("WordWrapWidth", str(_wrap_width(new_text, fs_val)))

    # 若原有 BoundingBox，则以真实字体度量同步刷新
    old_bb = parse_floats(t_el.get("BoundingBox"), 4)
    tp = parse_floats(t_el.get("p"), 2)
    if old_bb is not None and tp is not None:
        fmap_live = (
            {str(f.get("id")): str(f.get("name") or "") for f in root.findall("./fonttable/font") if f.get("id")}
            if root is not None
            else {}
        )
        run_specs = [
            (
                el.text or "",
                int(el.get("face") or "0"),
                fmap_live.get(str(el.get("font") or "")) or None,
                fs_val,
            )
            for el in created
            if el.text
        ]
        if run_specs:
            w, _ = measure_runs(run_specs, default_font=fmap_live.get(font_id, "Arial") or "Arial", font_size=fs_val)
        else:
            w = 8.0
        w = max(8.0, w)
        n_lines = max(1, (new_text or "").count("\n") + 1)
        just = (t_el.get("Justification") or "Center").strip()
        left, top, right, bottom = text_bbox_from_baseline(tp[0], tp[1], w, fs_val, justification=just, n_lines=n_lines)
        t_el.set("BoundingBox", f"{_fmt(left)} {_fmt(top)} {_fmt(right)} {_fmt(bottom)}")


def _patch_replace_fragment(
    old_frag: ET.Element,
    parent_map: dict[ET.Element, ET.Element],
    op,
    id_iter: itertools.count,
    *,
    native_labels: bool,
    font_size: float,
    resolver,
    root: ET.Element | None = None,
) -> str:
    target_bl = _fragment_median_bond_length(old_frag)
    mol, old_mcs_cent, new_mcs_cent = _build_mcs_aligned_replacement(old_frag, op, target_bl, resolver)

    frag_xml = _render_fragment_xml(mol, 0.0, 0.0, id_iter, font_size, native_labels)
    new_frag = ET.fromstring(frag_xml)

    if old_mcs_cent is not None and new_mcs_cent is not None:
        shift_x = old_mcs_cent[0] - new_mcs_cent[0]
        shift_y = old_mcs_cent[1] - new_mcs_cent[1]
    else:
        old_cent = _fragment_centroid(old_frag)
        if old_cent is None:
            obb = element_bbox(old_frag)
            old_cent = (obb.cx, obb.cy) if obb is not None else (0.0, 0.0)
        new_cent = _fragment_centroid(new_frag)
        if new_cent is None:
            nbb = element_bbox(new_frag)
            new_cent = (nbb.cx, nbb.cy) if nbb is not None else (0.0, 0.0)
        shift_x = old_cent[0] - new_cent[0]
        shift_y = old_cent[1] - new_cent[1]

    _shift_element(new_frag, shift_x, shift_y)

    # 保留原片段上的 <objecttag> 等自定义元数据子节点
    for tag_child in old_frag.findall("objecttag"):
        new_frag.append(tag_child)

    parent = parent_map.get(old_frag)
    if parent is None:
        raise ValueError("无法定位待替换片段的父节点")
    cap_t = find_fragment_caption(old_frag, parent)
    siblings = list(parent)
    idx = siblings.index(old_frag)
    parent.remove(old_frag)
    parent.insert(idx, new_frag)

    # 若指定了新标签（或 new_name 非空）且定位到所属标题文本，原地更新标题（绝不残留旧英文标题）
    new_lbl = (getattr(op, "new_label", "") or "").strip()
    if not new_lbl:
        new_lbl = (getattr(op, "new_name", "") or "").strip()
    if new_lbl and cap_t is not None:
        _update_text_element_in_place(
            cap_t,
            new_lbl,
            format_formulas=False,
            default_font_size=font_size,
            root=root,
            id_iter=id_iter,
        )

    _refresh_parent_group_bbox(parent)
    return str(new_frag.get("id") or "")


def _patch_update_text(
    t_el: ET.Element,
    parent_map: dict[ET.Element, ET.Element],
    op,
    *,
    font_size: float,
    root: ET.Element | None = None,
    id_iter: itertools.count | None = None,
) -> str:
    raw = "".join(t_el.itertext())
    old_sub = getattr(op, "old_text", "") or ""
    new_sub = getattr(op, "new_text", "") or ""
    if old_sub:
        if old_sub in raw:
            updated = raw.replace(old_sub, new_sub)
        else:
            pat = re.compile(re.escape(old_sub), re.IGNORECASE)
            if not pat.search(raw):
                raise ValueError(f"文本中未找到「{old_sub}」")
            updated = pat.sub(new_sub, raw)
    else:
        updated = new_sub

    _update_text_element_in_place(
        t_el,
        updated,
        format_formulas=bool(getattr(op, "format_formulas", True)),
        default_font_size=font_size,
        root=root,
        id_iter=id_iter,
    )
    _refresh_parent_group_bbox(parent_map.get(t_el))
    return str(t_el.get("id") or "")


def _format_3d_point(x: float, y: float, orig_attr: str) -> str:
    parts = (orig_attr or "").split()
    tail = (" " + " ".join(parts[2:])) if len(parts) > 2 else ""
    return f"{_fmt(x)} {_fmt(y)}{tail}"


def _collect_arrow_condition_elements(
    arrow_el: ET.Element,
    parent: ET.Element | None,
    root: ET.Element | None,
    old_t: list[float],
    old_h: list[float],
    cur_len: float,
) -> list[ET.Element]:
    """定位绑定在反应箭头上方/下方的条件标注（优先 <scheme><step>，其次同容器空间几何回退）。"""
    aid = (arrow_el.get("id") or "").strip()
    found: list[ET.Element] = []
    seen: set[int] = set()

    # 1. 语义 <scheme><step ReactionStepArrows="..."/> 绑定
    matched_scheme = False
    if root is not None and aid:
        id_map = {str(el.get("id")): el for el in root.iter() if el.get("id")}
        cond_ids: list[str] = []
        for step in root.iter("step"):
            step_arrows = (step.get("ReactionStepArrows") or "").split()
            if aid in step_arrows:
                matched_scheme = True
                for attr in ("ReactionStepObjectsAboveArrow", "ReactionStepObjectsBelowArrow"):
                    for oid in (step.get(attr) or "").split():
                        if oid and oid != aid and oid not in cond_ids:
                            cond_ids.append(oid)
        raw_els = [
            id_map[oid]
            for oid in cond_ids
            if oid in id_map and id_map[oid].tag not in ("arrow", "step", "scheme", "page")
        ]
        # 若祖先节点已在列表中，跳过其后代以免双重位移
        raw_set = {id(el) for el in raw_els}
        for el in raw_els:
            is_desc = False
            for anc in raw_els:
                if anc is el:
                    continue
                if any(sub is el for sub in anc.iter()):
                    is_desc = True
                    break
            if not is_desc and id(el) not in seen:
                seen.add(id(el))
                found.append(el)

    # 2. 空间几何回退：无 <scheme><step> 绑定时，收集同容器内居中于旧箭头正上方/正下方的独立条件 <t>
    if not matched_scheme and parent is not None:
        caption_ids: set[int] = set()
        for frag in parent.findall("fragment"):
            cap = find_fragment_caption(frag, parent)
            if cap is not None:
                caption_ids.add(id(cap))

        old_cx = (old_t[0] + old_h[0]) / 2.0
        old_cy = (old_t[1] + old_h[1]) / 2.0
        min_x, max_x = min(old_t[0], old_h[0]), max(old_t[0], old_h[0])
        min_y, max_y = min(old_t[1], old_h[1]), max(old_t[1], old_h[1])
        is_horizontal = abs(old_h[0] - old_t[0]) >= abs(old_h[1] - old_t[1])

        for sib in parent:
            if sib.tag != "t" or id(sib) in seen or id(sib) in caption_ids:
                continue
            txt = "".join(sib.itertext()).strip()
            if not txt or txt == "+":
                continue
            t_bb = element_bbox(sib)
            tp = parse_floats(sib.get("p"), 2)
            if t_bb is not None:
                tx, ty = t_bb.cx, t_bb.cy
            elif tp is not None:
                tx, ty = tp[0], tp[1]
            else:
                continue
            if is_horizontal:
                x_tol = max(18.0, 0.45 * cur_len)
                if (
                    abs(tx - old_cx) <= x_tol
                    and (min_x - 10.0) <= tx <= (max_x + 10.0)
                    and 3.0 <= abs(ty - old_cy) <= 60.0
                ):
                    seen.add(id(sib))
                    found.append(sib)
            else:
                y_tol = max(18.0, 0.45 * cur_len)
                if (
                    abs(ty - old_cy) <= y_tol
                    and (min_y - 10.0) <= ty <= (max_y + 10.0)
                    and 3.0 <= abs(tx - old_cx) <= 80.0
                ):
                    seen.add(id(sib))
                    found.append(sib)

    return found


def _patch_resize_arrow(
    arrow_el: ET.Element,
    parent_map: dict[ET.Element, ET.Element],
    op,
    *,
    root: ET.Element | None = None,
) -> str:
    h_str = arrow_el.get("Head3D") or ""
    t_str = arrow_el.get("Tail3D") or ""
    h = parse_floats(h_str, 2)
    t = parse_floats(t_str, 2)
    if not h or not t:
        raise ValueError("箭头缺少 Head3D / Tail3D 坐标，无法缩放")

    vx = h[0] - t[0]
    vy = h[1] - t[1]
    cur_len = math.hypot(vx, vy)
    if cur_len < 1e-6:
        raise ValueError("箭头长度为 0，无法确定方向")

    if getattr(op, "scale", None) is not None:
        new_len = cur_len * float(op.scale)
    elif getattr(op, "length_pt", None) is not None:
        new_len = float(op.length_pt)
    elif getattr(op, "delta_pt", None) is not None:
        new_len = cur_len + float(op.delta_pt)
    else:
        raise ValueError("resize_arrow 必须指定 scale、length_pt 或 delta_pt")

    new_len = max(12.0, new_len)
    ux, uy = vx / cur_len, vy / cur_len
    anchor = (getattr(op, "anchor", "center") or "center").strip().lower()

    old_cx, old_cy = (t[0] + h[0]) / 2.0, (t[1] + h[1]) / 2.0
    if anchor == "tail":
        ntx, nty = t[0], t[1]
        nhx, nhy = t[0] + ux * new_len, t[1] + uy * new_len
    elif anchor == "head":
        nhx, nhy = h[0], h[1]
        ntx, nty = h[0] - ux * new_len, h[1] - uy * new_len
    else:
        half = new_len / 2.0
        ntx, nty = old_cx - ux * half, old_cy - uy * half
        nhx, nhy = old_cx + ux * half, old_cy + uy * half

    new_cx, new_cy = (ntx + nhx) / 2.0, (nty + nhy) / 2.0
    shift_x, shift_y = new_cx - old_cx, new_cy - old_cy

    # 先基于旧箭头坐标定位绑定的上下方条件文本/结构，再同步平移以保持居中
    parent = parent_map.get(arrow_el)
    cond_els = (
        _collect_arrow_condition_elements(arrow_el, parent, root, t, h, cur_len)
        if (abs(shift_x) > 1e-6 or abs(shift_y) > 1e-6)
        else []
    )

    arrow_el.set("Tail3D", _format_3d_point(ntx, nty, t_str))
    arrow_el.set("Head3D", _format_3d_point(nhx, nhy, h_str))

    new_bb = Rect(min(ntx, nhx), min(nty, nhy) - 4.0, max(ntx, nhx), max(nty, nhy) + 4.0)
    if arrow_el.get("BoundingBox") is not None:
        arrow_el.set("BoundingBox", f"{_fmt(new_bb.left)} {_fmt(new_bb.top)} {_fmt(new_bb.right)} {_fmt(new_bb.bottom)}")

    # 同步更新绑定到同一箭头的 SupersededBy <graphic> 外框
    aid = arrow_el.get("id")
    if aid and parent is not None:
        for sib in parent:
            if sib.tag == "graphic" and sib.get("SupersededBy") == aid and sib.get("BoundingBox") is not None:
                sib.set("BoundingBox", f"{_fmt(new_bb.left)} {_fmt(new_bb.top)} {_fmt(new_bb.right)} {_fmt(new_bb.bottom)}")

    for cel in cond_els:
        _shift_element(cel, shift_x, shift_y)

    _refresh_parent_group_bbox(parent)
    return str(aid or "")


def _build_confirmation_prompt(op_kind: str, cands: list[PatchCandidate]) -> str:
    kind_zh = {"replace_fragment": "结构", "update_text": "文本", "resize_arrow": "箭头"}.get(op_kind, "对象")
    lines = [f"当前画布中有 {len(cands)} 个匹配的{kind_zh}，请回复编号（如“1”）或在 ChemDraw 中选中目标后再执行："]
    for i, c in enumerate(cands, 1):
        lines.append(f"  {i}. {c.summary}")
    return "\n".join(lines)


def apply_patch_to_cdxml(
    cdxml: str,
    edit_ir,
    *,
    selection_cdxml: str | None = None,
    native_labels: bool = True,
    font_size: float = 10.0,
    resolver=None,
) -> PatchReport:
    """对 CDXML 执行原子化差量局部修改（支持多候选反问确认与非目标零位移）。"""
    header, body = extract_xml_header(cdxml or "")
    if not body.strip():
        return PatchReport(cdxml=cdxml, warnings=["当前画布为空，无法执行局部修改。"])
    try:
        root = ET.fromstring(body)
    except ET.ParseError as e:
        return PatchReport(cdxml=cdxml, warnings=[f"CDXML 解析失败：{e}"])

    operations = list(getattr(edit_ir, "operations", []) or [])
    if not operations:
        return PatchReport(cdxml=cdxml, warnings=["未指定任何局部修改操作。"])

    use_selection = bool(getattr(edit_ir, "use_selection", True))
    parent_map = {child: parent for parent in root.iter() for child in parent}

    # 第一阶段：全量目标预解析（保证多操作事务原子性，绝不半途改写 DOM）
    resolved_targets: list[tuple[object, ET.Element]] = []
    for op in operations:
        target_el, cands, err = _resolve_op_target(root, parent_map, op, selection_cdxml, use_selection)
        if cands:
            prompt = _build_confirmation_prompt(op.op, cands)
            return PatchReport(
                cdxml=cdxml,
                applied=0,
                needs_confirmation=True,
                confirmation_prompt=prompt,
                candidates=cands,
                warnings=[prompt],
            )
        if target_el is None:
            return PatchReport(cdxml=cdxml, applied=0, warnings=[err or "未匹配到目标对象。"])
        resolved_targets.append((op, target_el))

    # 第二阶段：执行差量 DOM Patch
    id_iter = itertools.count(max_numeric_id(root) + 1)
    changed_ids: list[str] = []
    ops_done: list[str] = []

    for op, target_el in resolved_targets:
        parent_map = {child: parent for parent in root.iter() for child in parent}
        try:
            if op.op == "replace_fragment":
                cid = _patch_replace_fragment(
                    target_el,
                    parent_map,
                    op,
                    id_iter,
                    native_labels=native_labels,
                    font_size=font_size,
                    resolver=resolver,
                    root=root,
                )
            elif op.op == "update_text":
                cid = _patch_update_text(
                    target_el,
                    parent_map,
                    op,
                    font_size=font_size,
                    root=root,
                    id_iter=id_iter,
                )
            elif op.op == "resize_arrow":
                cid = _patch_resize_arrow(target_el, parent_map, op, root=root)
            else:
                return PatchReport(cdxml=cdxml, applied=0, warnings=[f"不支持的局部操作类型：{op.op}"])
        except Exception as e:
            return PatchReport(cdxml=cdxml, applied=0, warnings=[f"局部修改失败：{e}"])

        if cid:
            changed_ids.append(cid)
        ops_done.append(op.op)

    normalize_bloated_page_width_pages(root)
    patched_xml = serialize_cdxml(root, header, ensure_header=True)
    return PatchReport(
        cdxml=patched_xml,
        applied=len(ops_done),
        operations_applied=ops_done,
        changed_ids=changed_ids,
    )
