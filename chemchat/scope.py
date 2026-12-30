"""底物拓展表（Substrate Scope）核心引擎：母核解析、取代基挂载、母核朝向固定、组合展开、编号与整表 CDXML 生成。"""
from __future__ import annotations

import copy
import itertools
import math
import re
import statistics
from dataclasses import dataclass, field
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Geometry import Point2D

from .cdxml import CJK_FONT_ID, FONT_ID, GREEK_FONT_ID, _fmt, _fragment, _text_el, _wrap_width
from .chem2d import (
    _align_aromatic_six_rings_pointy_top,
    _depict,
    _mean_bond_len,
    _mol2d_to_sanitized_rdmol,
    _orient,
    _pick_axis_horizontal_rotation_deg,
    _rotate_conformer,
    align_mol2d_to_reference,
    depict_mol,
)
from .compounds import is_raw_smiles_label
from .ir import IRValidationError
from .model import Bond2D, Mol2D
from .options import RenderOptions
from .placement import Plan, choose_cols, pack_grid, plan_grid
from .prepare import Unit, _verify_rendered_cip
from .richtext import runs_to_cdxml
from .selfcheck import cdxml_to_core
from .styles import StylePreset, get_style
from .xml_emit.doc import caption_font_id_for_preset, wrap_cdxml_document

MARGIN = 36.0

# ---------------------------------------------------------------- 异常定义


class ScopeError(ValueError):
    """底物拓展表生成过程中的可预期业务异常。"""


class ScopeCoreError(ScopeError):
    """母核解析失败或非法。"""


class ScopeNeedsSite(ScopeError):
    """母核不含任何替换位点，引导用户标注 R / R1 / X / *。"""

    def __init__(self, msg: str = "选中的母核未检测到替换位点（R / R1 / R2 / X / Ar / *）。请在 ChemDraw 中将待替换基团标为 R（或 R1、X、*）后再试。"):
        super().__init__(msg)


class ScopeNeedsCombination(ScopeError):
    """多位点且未指定组合模式（一一对应 vs 全组合）时抛出，用于向用户反问确认。"""

    def __init__(self, sites: list[str], zip_count: int, product_count: int, equal_len: bool):
        self.sites = list(sites)
        self.zip_count = zip_count
        self.product_count = product_count
        self.equal_len = equal_len
        site_txt = "、".join(sites)
        if equal_len:
            msg = (
                f"检测到多个可变替换位点（{site_txt}），请确认组合方式："
                f"是一一对应（共 {zip_count} 个产物，combination='zip'），"
                f"还是全组合笛卡尔积（共 {product_count} 个产物，combination='product'）？"
            )
        else:
            msg = (
                f"检测到多个可变替换位点（{site_txt}），且各组取代基数量不同。"
                f"是否按全组合笛卡尔积生成（共 {product_count} 个产物）？若需一一对应请将各组数量调整一致。"
            )
        super().__init__(msg)


# ---------------------------------------------------------------- 数据结构


@dataclass
class ParsedCore:
    rdmol: Chem.Mol
    site_order: list[str]
    rgp_to_site: dict[int, str]
    core_coords: dict[int, tuple[float, float]]
    dummy_coords: dict[int, tuple[float, float]]
    warnings: list[str] = field(default_factory=list)


@dataclass
class ScopeBuildResult:
    units: list[Unit]
    warnings: list[str] = field(default_factory=list)
    invalid_substituents: list[dict] = field(default_factory=list)
    sites: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- 常见取代基库

SUBSTITUENTS: dict[str, str] = {
    "H": "[*:1][H]",
    "Me": "[*:1]C",
    "Et": "[*:1]CC",
    "n-Pr": "[*:1]CCC",
    "i-Pr": "[*:1]C(C)C",
    "n-Bu": "[*:1]CCCC",
    "i-Bu": "[*:1]CC(C)C",
    "s-Bu": "[*:1]C(C)CC",
    "t-Bu": "[*:1]C(C)(C)C",
    "c-Pr": "[*:1]C1CC1",
    "Cy": "[*:1]C1CCCCC1",
    "Ph": "[*:1]c1ccccc1",
    "Bn": "[*:1]Cc1ccccc1",
    "p-Tol": "[*:1]c1ccc(C)cc1",
    "4-MeOC6H4": "[*:1]c1ccc(OC)cc1",
    "4-FC6H4": "[*:1]c1ccc(F)cc1",
    "4-ClC6H4": "[*:1]c1ccc(Cl)cc1",
    "4-CF3C6H4": "[*:1]c1ccc(C(F)(F)F)cc1",
    "2-Py": "[*:1]c1ccccn1",
    "1-Naph": "[*:1]c1cccc2ccccc12",
    "2-Naph": "[*:1]c1ccc2ccccc2c1",
    "OMe": "[*:1]OC",
    "OEt": "[*:1]OCC",
    "OBn": "[*:1]OCc1ccccc1",
    "OPh": "[*:1]Oc1ccccc1",
    "OH": "[*:1]O",
    "OAc": "[*:1]OC(C)=O",
    "OTs": "[*:1]OS(=O)(=O)c1ccc(C)cc1",
    "OTf": "[*:1]OS(=O)(=O)C(F)(F)F",
    "OTBS": "[*:1]O[Si](C)(C)C(C)(C)C",
    "NH2": "[*:1]N",
    "NHMe": "[*:1]NC",
    "NMe2": "[*:1]N(C)C",
    "NHAc": "[*:1]NC(C)=O",
    "NHBoc": "[*:1]NC(=O)OC(C)(C)C",
    "N3": "[*:1][N-]=[N+]=[N-]",
    "F": "[*:1]F",
    "Cl": "[*:1]Cl",
    "Br": "[*:1]Br",
    "I": "[*:1]I",
    "CF3": "[*:1]C(F)(F)F",
    "OCF3": "[*:1]OC(F)(F)F",
    "CHF2": "[*:1]C(F)F",
    "CN": "[*:1]C#N",
    "NO2": "[*:1][N+](=O)[O-]",
    "CHO": "[*:1]C=O",
    "Ac": "[*:1]C(C)=O",
    "Bz": "[*:1]C(=O)c1ccccc1",
    "CO2H": "[*:1]C(=O)O",
    "CO2Me": "[*:1]C(=O)OC",
    "CO2Et": "[*:1]C(=O)OCC",
    "CONH2": "[*:1]C(=O)N",
    "Boc": "[*:1]C(=O)OC(C)(C)C",
    "Cbz": "[*:1]C(=O)OCc1ccccc1",
    "Ts": "[*:1]S(=O)(=O)c1ccc(C)cc1",
    "Ms": "[*:1]S(=O)(=O)C",
    "SMe": "[*:1]SC",
    "SPh": "[*:1]Sc1ccccc1",
    "SO2Me": "[*:1]S(=O)(=O)C",
    "Bpin": "[*:1]B1OC(C)(C)C(C)(C)O1",
    "TMS": "[*:1][Si](C)(C)C",
    "Vinyl": "[*:1]C=C",
    "Allyl": "[*:1]CC=C",
    "Ethynyl": "[*:1]C#C",
}

_ALIASES: dict[str, str] = {
    "ch3": "Me",
    "c2h5": "Et",
    "c6h5": "Ph",
    "ch2ph": "Bn",
    "och3": "OMe",
    "oc2h5": "OEt",
    "cooh": "CO2H",
    "coome": "CO2Me",
    "cooet": "CO2Et",
    "n(me)2": "NMe2",
    "nme2": "NMe2",
    "tbu": "t-Bu",
    "tert-bu": "t-Bu",
    "tertbu": "t-Bu",
    "ipr": "i-Pr",
    "iso-pr": "i-Pr",
    "npr": "n-Pr",
    "nbu": "n-Bu",
    "ibu": "i-Bu",
    "sbu": "s-Bu",
    "cpr": "c-Pr",
    "ptol": "p-Tol",
    "4-tol": "p-Tol",
    "4-mephenyl": "p-Tol",
    "2-naphthyl": "2-Naph",
    "1-naphthyl": "1-Naph",
    "naphthalen-2-yl": "2-Naph",
    "naphthalen-1-yl": "1-Naph",
    "2-naph": "2-Naph",
    "1-naph": "1-Naph",
    "ome": "OMe",
    "cf3": "CF3",
    "no2": "NO2",
    "cn": "CN",
    "boc": "Boc",
    "ots": "OTs",
    "otf": "OTf",
    "bpin": "Bpin",
    "tms": "TMS",
    "cbz": "Cbz",
    "nhboc": "NHBoc",
}

_LOWER_SUBS: dict[str, str] = {k.lower(): k for k in SUBSTITUENTS}

_UNICODE_TRANS = str.maketrans({
    "ᵗ": "t",
    "ⁱ": "i",
    "ⁿ": "n",
    "ˢ": "s",
    "ᶜ": "c",
    "ᵖ": "p",
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
    "₆": "6",
    "₇": "7",
    "₈": "8",
    "₉": "9",
})


def _normalize_sub_token(token: str) -> str:
    return token.strip().translate(_UNICODE_TRANS)


def resolve_substituent(token: str) -> tuple[str, str]:
    """解析取代基缩写或任意 SMILES，返回 (安全显示名, 带 [*:1] 的挂载 SMILES)。"""
    if not isinstance(token, str) or not token.strip():
        raise ValueError("取代基不能为空")
    raw = _normalize_sub_token(token)
    if raw in SUBSTITUENTS:
        return raw, SUBSTITUENTS[raw]
    low = raw.lower()
    if low in _LOWER_SUBS:
        canon = _LOWER_SUBS[low]
        return canon, SUBSTITUENTS[canon]
    if low in _ALIASES:
        canon = _ALIASES[low]
        return canon, SUBSTITUENTS[canon]

    # 作为任意 SMILES 解析
    mol = Chem.MolFromSmiles(raw)
    if mol is None:
        raise ValueError(f"无法解析取代基 '{token}'")
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) > 1:
        raise ValueError(f"取代基 '{token}' 包含多个连接位点（*），无法自动挂载")
    if len(dummies) == 1:
        d = dummies[0]
        if d.GetDegree() != 1:
            raise ValueError(f"取代基 '{token}' 的连接位点（*）必须为单键端基")
        rw = Chem.RWMol(mol)
        da = rw.GetAtomWithIdx(d.GetIdx())
        da.SetAtomMapNum(1)
        da.SetIsotope(0)
        att_smiles = Chem.MolToSmiles(rw.GetMol(), isomericSmiles=True)
    else:
        if mol.GetNumAtoms() == 0:
            raise ValueError(f"取代基 '{token}' 为空")
        rw = Chem.RWMol(mol)
        d_idx = rw.AddAtom(Chem.Atom(0))
        rw.GetAtomWithIdx(d_idx).SetAtomMapNum(1)
        rw.AddBond(0, d_idx, Chem.BondType.SINGLE)
        m_check = rw.GetMol()
        try:
            Chem.SanitizeMol(m_check)
        except Exception as e:
            raise ValueError(f"取代基 '{token}' 第 0 号原子无法再成单键（{e}）") from e
        att_smiles = Chem.MolToSmiles(m_check, isomericSmiles=True)

    safe_name = "" if is_raw_smiles_label(raw) else raw
    return safe_name, att_smiles


# ---------------------------------------------------------------- 母核解析

_SMILES_SITE_RE = re.compile(r"^(?:R\d*|R'+|X|Ar|\*(?::(\d+))?)$")


def _normalize_core_smiles(smiles: str) -> tuple[str, dict[int, str], list[str]]:
    """把含 [R]/[R1]/[R2]/[X]/[Ar]/[*]/* 的母核 SMILES 规范为 [*:1], [*:2]..."""
    out: list[str] = []
    rgp_to_site: dict[int, str] = {}
    site_order: list[str] = []
    i = 0
    n = len(smiles)
    next_rgp = 1

    def _add_site(label: str) -> str:
        nonlocal next_rgp
        rgp_id = next_rgp
        next_rgp += 1
        rgp_to_site[rgp_id] = label
        if label not in site_order:
            site_order.append(label)
        return f"[*:{rgp_id}]"

    while i < n:
        ch = smiles[i]
        if ch == "[":
            end = smiles.find("]", i + 1)
            if end == -1:
                raise ScopeCoreError(f"母核 SMILES 括号未闭合：{smiles}")
            inner = smiles[i + 1:end].strip()
            m = _SMILES_SITE_RE.match(inner)
            if m:
                label = "*" if inner.startswith("*") else inner
                out.append(_add_site(label))
            else:
                out.append(smiles[i:end + 1])
            i = end + 1
        elif ch == "*":
            out.append(_add_site("*"))
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out), rgp_to_site, site_order


def _dummy_rgp_id(atom: Chem.Atom) -> int:
    if atom.HasProp("_MolFileRLabel"):
        try:
            return int(atom.GetProp("_MolFileRLabel"))
        except Exception:
            pass
    if atom.GetIsotope() > 0:
        return int(atom.GetIsotope())
    if atom.GetAtomMapNum() > 0:
        return int(atom.GetAtomMapNum())
    return 0


_REPLACE_ATOM_NUMS: dict[str, int] = {
    "f": 9,
    "cl": 17,
    "br": 35,
    "i": 53,
    "fluoro": 9,
    "chloro": 17,
    "bromo": 35,
    "iodo": 53,
}


def _apply_replace_group(mol: Chem.Mol, replace_group: str) -> tuple[Chem.Mol, dict[int, str], list[str]]:
    """当母核无 R/X/* 占位符但用户指定了待替换基团（如 Br/Cl/I/F）时，将匹配端基原子转为 Dummy [*:1]。"""
    grp = (replace_group or "").strip()
    if not grp:
        raise ScopeNeedsSite()
    target_z = _REPLACE_ATOM_NUMS.get(grp.lower())
    if target_z is None:
        raise ScopeNeedsSite(
            f"母核未检测到 R/R1/X/* 替换位点，且暂不支持直接按原子替换「{grp}」。请在 ChemDraw 中将待替换基团标为 R 后重试。"
        )
    candidates = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == target_z and a.GetDegree() == 1
    ]
    if not candidates:
        raise ScopeNeedsSite(f"选中的母核中未找到可替换的端基「{grp}」，请在 ChemDraw 中标注 R 位点后重试。")
    rw = Chem.RWMol(mol)
    da = rw.GetAtomWithIdx(candidates[0])
    da.SetAtomicNum(0)
    da.SetAtomMapNum(1)
    da.SetIsotope(0)
    da.SetNoImplicit(True)
    da.SetNumExplicitHs(0)
    out_mol = rw.GetMol()
    label = grp if len(grp) <= 2 else Chem.Atom(target_z).GetSymbol()
    return out_mol, {1: label}, [label]


def _align_para_core_horizontal(mol: Chem.Mol) -> None:
    """将单非稠合 1,4-对位二取代 6 元芳香环母核（含 [*:n] 假原子或 -CHO/-COOR/-CN/-X 等端基）的 1,4-主轴拉平至精确 0° 水平。"""
    if mol.GetNumConformers() == 0 or mol.GetNumAtoms() < 6:
        return
    rinfo = mol.GetRingInfo()
    atom_rings = rinfo.AtomRings()
    if not atom_rings:
        try:
            Chem.FastFindRings(mol)
            atom_rings = mol.GetRingInfo().AtomRings()
        except Exception:
            return
    aro6 = [
        tuple(ring)
        for ring in atom_rings
        if len(ring) == 6 and all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring)
    ]
    if len(aro6) != 1:
        return
    atom_ring_cnt: dict[int, int] = {}
    for ring in atom_rings:
        for idx in ring:
            atom_ring_cnt[idx] = atom_ring_cnt.get(idx, 0) + 1
    ring = aro6[0]
    if any(atom_ring_cnt.get(idx, 0) != 1 for idx in ring):
        return

    ring_set = set(ring)
    sub_pos: list[int] = []
    for pos, a_idx in enumerate(ring):
        atom = mol.GetAtomWithIdx(a_idx)
        if any(
            nb.GetIdx() not in ring_set and (nb.GetAtomicNum() == 0 or nb.GetAtomicNum() > 1)
            for nb in atom.GetNeighbors()
        ):
            sub_pos.append(pos)
    if len(sub_pos) != 2 or (sub_pos[1] - sub_pos[0]) % 6 != 3:
        return

    a_idx, b_idx = ring[sub_pos[0]], ring[sub_pos[1]]

    def _has_dummy_branch(ring_c_idx: int) -> tuple[bool, int]:
        best_rgp = 999
        found = False
        for nb in mol.GetAtomWithIdx(ring_c_idx).GetNeighbors():
            if nb.GetIdx() in ring_set:
                continue
            if nb.GetAtomicNum() == 0:
                found = True
                rid = _dummy_rgp_id(nb)
                best_rgp = min(best_rgp, rid if rid > 0 else 99)
        return found, best_rgp

    a_has_d, a_rgp = _has_dummy_branch(a_idx)
    b_has_d, b_rgp = _has_dummy_branch(b_idx)
    if not (a_has_d or b_has_d):
        # 允许假原子位于对位取代基链末端（如 O=Cc1ccc(O[*:1])cc1）
        if not any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
            return

    conf = mol.GetConformer()
    pts = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(mol.GetNumAtoms())]
    delta_deg = _pick_axis_horizontal_rotation_deg(pts, a_idx, b_idx)

    # 若原 1,4-主轴近似竖直（±90° 旋转角打平），确定性将 [*:1] 位点侧旋至右侧（+x）以利横向展开
    if abs(abs(delta_deg) - 90.0) <= 1.0 and (a_has_d != b_has_d or (a_has_d and b_has_d and a_rgp != b_rgp)):
        site_c = a_idx if (a_has_d and (not b_has_d or a_rgp < b_rgp)) else b_idx
        other_c = b_idx if site_c == a_idx else a_idx
        dx = pts[site_c][0] - pts[other_c][0]
        dy = pts[site_c][1] - pts[other_c][1]
        if math.hypot(dx, dy) > 1e-6:
            delta_deg = -math.degrees(math.atan2(dy, dx))
            delta_deg = (delta_deg + 180.0) % 360.0 - 180.0

    if abs(delta_deg) > 1e-4:
        _rotate_conformer(mol, math.radians(delta_deg))


def parse_core(core_smiles: str = "", selection_cdxml: str = "", replace_group: str = "") -> ParsedCore:
    """解析母核（优先使用 core_smiles；否则从 selection_cdxml 解析，支持 replace_group 指定端基替换）。"""
    warnings: list[str] = []
    if core_smiles and core_smiles.strip():
        norm_smi, rgp_to_site, site_order = _normalize_core_smiles(core_smiles.strip())
        mol = Chem.MolFromSmiles(norm_smi)
        if mol is None:
            raise ScopeCoreError(f"无法解析母核 SMILES：{core_smiles}")
        try:
            _depict(mol, {})
        except Exception:
            mol.RemoveAllConformers()
            rdDepictor.Compute2DCoords(mol)
        try:
            rdDepictor.StraightenDepiction(mol)
        except Exception:
            pass
        try:
            _orient(mol)
        except Exception:
            pass
        try:
            _align_aromatic_six_rings_pointy_top(mol)
        except Exception:
            pass
        if not rgp_to_site:
            mol, rgp_to_site, site_order = _apply_replace_group(mol, replace_group)
        try:
            _align_para_core_horizontal(mol)
        except Exception:
            pass
        bl = _mean_bond_len(mol)
        scale = (1.5 / bl) if bl > 1e-4 else 1.0
    elif selection_cdxml and selection_cdxml.strip():
        try:
            cp = cdxml_to_core(selection_cdxml)
        except ValueError as e:
            raise ScopeCoreError(str(e)) from e
        warnings.extend(cp.warnings)
        mol = Chem.MolFromMolBlock(cp.molblock, sanitize=True, removeHs=True)
        if mol is None:
            raise ScopeCoreError("无法解析选中母核的化学结构，请检查价态或连键。")
        rgp_to_site = dict(cp.sites)
        site_order = list(cp.site_order)
        if not rgp_to_site:
            mol, rgp_to_site, site_order = _apply_replace_group(mol, replace_group)
        bl = _mean_bond_len(mol)
        scale = (1.5 / bl) if bl > 1e-4 else 1.0
    else:
        raise ScopeNeedsSite("未提供母核 SMILES，也未检测到 ChemDraw 选区结构。")

    conf = mol.GetConformer()
    core_coords: dict[int, tuple[float, float]] = {}
    dummy_coords: dict[int, tuple[float, float]] = {}
    for a in mol.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        xy = (p.x * scale, p.y * scale)
        if a.GetAtomicNum() == 0:
            rid = _dummy_rgp_id(a)
            if rid <= 0:
                rid = len(dummy_coords) + 1
            a.SetAtomMapNum(rid)
            dummy_coords[rid] = xy
        else:
            a.SetIntProp("_core_idx", a.GetIdx())
            core_coords[a.GetIdx()] = xy

    return ParsedCore(
        rdmol=mol,
        site_order=site_order,
        rgp_to_site=rgp_to_site,
        core_coords=core_coords,
        dummy_coords=dummy_coords,
        warnings=warnings,
    )


# ---------------------------------------------------------------- 组合模式展开


def expand_combinations(
    site_order: list[str],
    substituents: list[str] | dict[str, list[str]],
    combination: str | None = None,
) -> list[dict[str, str]]:
    """展开各位点的取代基组合。多位点未指定模式时抛出 ScopeNeedsCombination。"""
    if not site_order:
        raise ScopeNeedsSite()

    site_map: dict[str, list[str]] = {}
    if isinstance(substituents, list):
        if len(site_order) > 1:
            raise ScopeError(
                f"母核包含多个替换位点（{'、'.join(site_order)}），请按位点分别指定取代基字典（如 {{\"R1\": [...], \"R2\": [...]}}）。"
            )
        site_map[site_order[0]] = list(substituents)
    elif isinstance(substituents, dict):
        lower_to_canon = {s.lower(): s for s in site_order}
        for k, v in substituents.items():
            ck = lower_to_canon.get(k.strip().lower())
            if ck is None:
                raise ScopeError(f"取代基位点 '{k}' 在母核中不存在（母核位点：{'、'.join(site_order)}）")
            site_map[ck] = list(v)
        missing = [s for s in site_order if s not in site_map]
        if missing:
            raise ScopeError(f"母核位点 {'、'.join(missing)} 缺少取代基列表")
    else:
        raise IRValidationError("substituents 必须为列表或字典")

    for s, vals in site_map.items():
        if not vals:
            raise IRValidationError(f"位点 '{s}' 的取代基列表不能为空")

    multi_sites = [s for s in site_order if len(site_map[s]) > 1]
    if len(multi_sites) >= 2 and combination is None:
        lens = [len(site_map[s]) for s in multi_sites]
        equal_len = len(set(lens)) == 1
        zip_count = lens[0] if equal_len else min(lens)
        prod_count = 1
        for ln in lens:
            prod_count *= ln
        raise ScopeNeedsCombination(multi_sites, zip_count, prod_count, equal_len)

    if combination == "zip" and len(multi_sites) >= 2:
        lens = {len(site_map[s]) for s in multi_sites}
        if len(lens) != 1:
            raise IRValidationError("一一对应 (zip) 模式下，多位点的取代基数量必须一致")
        n_items = next(iter(lens))
        out: list[dict[str, str]] = []
        for idx in range(n_items):
            out.append({
                s: site_map[s][0] if len(site_map[s]) == 1 else site_map[s][idx]
                for s in site_order
            })
        return out

    # 默认 / product / 单可变位点：笛卡尔积
    lists = [site_map[s] for s in site_order]
    return [dict(zip(site_order, combo)) for combo in itertools.product(*lists)]


# ---------------------------------------------------------------- 自动编号与副标签

_ALPHA_LABEL_RE = re.compile(r"^(.*?)([A-Za-z]+)$")
_NUM_LABEL_RE = re.compile(r"^(.*?)(\d+)$")


def _alpha_to_int(s: str) -> int:
    val = 0
    for ch in s.lower():
        val = val * 26 + (ord(ch) - ord("a") + 1)
    return val


def _int_to_alpha(n: int, upper: bool = False) -> str:
    chars: list[str] = []
    base = ord("A") if upper else ord("a")
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(base + rem))
    return "".join(reversed(chars))


def make_labels(start: str, count: int) -> list[str]:
    """生成连续编号。字母后缀支持 3z -> 3aa, 3ab...；数字后缀支持 1 -> 2, 3..."""
    if count <= 0:
        return []
    st = (start or "").strip()
    if not st:
        raise IRValidationError("编号起始值不能为空")
    m_alpha = _ALPHA_LABEL_RE.match(st)
    if m_alpha:
        prefix, letters = m_alpha.group(1), m_alpha.group(2)
        upper = letters.isupper()
        start_num = _alpha_to_int(letters)
        return [f"{prefix}{_int_to_alpha(start_num + i, upper=upper)}" for i in range(count)]
    m_num = _NUM_LABEL_RE.match(st)
    if m_num:
        prefix, digits = m_num.group(1), m_num.group(2)
        start_num = int(digits)
        return [f"{prefix}{start_num + i}" for i in range(count)]
    raise IRValidationError(f"不支持的编号起始格式：{start!r}（示例：3a, 1, S1）")


def build_sublabel(yield_placeholder: str = "XX% yield", show_ee: bool = False) -> str:
    yp = (yield_placeholder or "").strip()
    if show_ee and "ee" not in yp.lower():
        sub = f"{yp}, XX% ee" if yp else "XX% ee"
    else:
        sub = yp
    if sub and is_raw_smiles_label(sub):
        return ""
    return sub


# ---------------------------------------------------------------- 产物挂载与出图


def _attach_substituents(core: ParsedCore, assignment: dict[str, str]) -> Chem.Mol:
    mol = Chem.Mol(core.rdmol)
    has_explicit_h = False
    # 先处理 H 替换（仅改原子序数为 1，稍后 RemoveHs 保手性）
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 0:
            continue
        rid = _dummy_rgp_id(a)
        site_label = core.rgp_to_site.get(rid, "*")
        sub_tok = assignment[site_label]
        _, att_smiles = resolve_substituent(sub_tok)
        if att_smiles == "[*:1][H]":
            has_explicit_h = True

    rw = Chem.RWMol(mol)
    to_zip: list[tuple[int, str]] = []
    for a in rw.GetAtoms():
        if a.GetAtomicNum() != 0:
            continue
        rid = _dummy_rgp_id(a)
        site_label = core.rgp_to_site.get(rid, "*")
        sub_tok = assignment[site_label]
        _, att_smiles = resolve_substituent(sub_tok)
        if att_smiles == "[*:1][H]":
            a.SetAtomicNum(1)
            a.SetAtomMapNum(0)
            a.SetIsotope(0)
            if a.HasProp("_MolFileRLabel"):
                a.ClearProp("_MolFileRLabel")
        else:
            a.SetAtomMapNum(rid)
            to_zip.append((rid, att_smiles))

    cur_mol = rw.GetMol()
    for rid, att_smiles in to_zip:
        sub_mol = Chem.MolFromSmiles(att_smiles)
        if sub_mol is None:
            raise ValueError(f"无法解析取代基：{att_smiles}")
        for sa in sub_mol.GetAtoms():
            if sa.GetAtomicNum() == 0:
                sa.SetAtomMapNum(rid)
                for nbr in sa.GetNeighbors():
                    nbr.SetIntProp("_site_rgp", rid)
        comb = Chem.CombineMols(cur_mol, sub_mol)
        cur_mol = Chem.molzip(comb)

    Chem.SanitizeMol(cur_mol)
    if has_explicit_h:
        cur_mol = Chem.RemoveHs(cur_mol)
    return cur_mol


def _condense_terminal_cf3(
    m2d,
    sub_atoms: tuple[int, ...],
    first_sub_atoms: tuple[int, ...],
    core_indices: list[int],
) -> tuple[tuple[int, ...], tuple[int, ...], list[int]]:
    """将挂载的末端单价 C(F)(F)F 取代基缩合为紧凑标签 `CF3`，同步重映射键与索引。"""
    if not first_sub_atoms or not m2d.atoms:
        return sub_atoms, first_sub_atoms, core_indices
    adj: dict[int, list[tuple[int, Bond2D]]] = {}
    for b in m2d.bonds:
        adj.setdefault(b.a, []).append((b.b, b))
        adj.setdefault(b.b, []).append((b.a, b))

    sub_set = set(sub_atoms)
    cf3_roots: list[int] = []
    drop_atoms: set[int] = set()
    for c_idx in first_sub_atoms:
        if not (0 <= c_idx < len(m2d.atoms)):
            continue
        ca = m2d.atoms[c_idx]
        if ca.z != 6 or ca.charge != 0 or ca.radical != 0 or ca.isotope != 0 or (ca.label or "").strip():
            continue
        nbrs = adj.get(c_idx, [])
        if len(nbrs) != 4:
            continue
        if any(b.order != 1 or b.stereo or b.partial for _, b in nbrs):
            continue
        core_nbrs = [nb for nb, _ in nbrs if nb not in sub_set]
        sub_nbrs = [nb for nb, _ in nbrs if nb in sub_set]
        if len(core_nbrs) != 1 or len(sub_nbrs) != 3:
            continue
        if all(
            0 <= fi < len(m2d.atoms)
            and m2d.atoms[fi].z == 9
            and m2d.atoms[fi].charge == 0
            and m2d.atoms[fi].radical == 0
            and m2d.atoms[fi].isotope == 0
            and len(adj.get(fi, [])) == 1
            for fi in sub_nbrs
        ):
            cf3_roots.append(c_idx)
            drop_atoms.update(sub_nbrs)

    if not cf3_roots:
        return sub_atoms, first_sub_atoms, core_indices

    for c_idx in cf3_roots:
        ca = m2d.atoms[c_idx]
        ca.label = "CF3"
        ca.h = 0
        ca.charge = 0

    old_to_new: dict[int, int] = {}
    new_atoms = []
    for old_i, atom in enumerate(m2d.atoms):
        if old_i in drop_atoms:
            continue
        old_to_new[old_i] = len(new_atoms)
        new_atoms.append(atom)

    new_bonds = [
        Bond2D(
            old_to_new[b.a],
            old_to_new[b.b],
            order=b.order,
            stereo=b.stereo,
            partial=b.partial,
            color=b.color,
            display=b.display,
        )
        for b in m2d.bonds
        if b.a in old_to_new and b.b in old_to_new
    ]
    m2d.atoms = new_atoms
    m2d.bonds = new_bonds
    new_sub = tuple(old_to_new[i] for i in sub_atoms if i in old_to_new)
    new_first = tuple(old_to_new[i] for i in first_sub_atoms if i in old_to_new)
    new_core = [old_to_new[i] for i in core_indices if i in old_to_new]
    return new_sub, new_first, new_core


def _build_core_reference_mol2d(core: ParsedCore, bond_length: float) -> Mol2D | None:
    """以 H 封闭替换位点生成保留母核构象（含显式醛基 H）的参考 Mol2D，供 cmap=None 回退对齐复用。"""
    if not core.site_order:
        return None
    try:
        h_assign = {site: "H" for site in core.site_order}
        ref_rd = _attach_substituents(core, h_assign)
        cmap = {
            a.GetIdx(): Point2D(*core.core_coords[a.GetIntProp("_core_idx")])
            for a in ref_rd.GetAtoms()
            if a.HasProp("_core_idx") and a.GetIntProp("_core_idx") in core.core_coords
        }
        dep = depict_mol(
            ref_rd,
            align_backbone=False,
            bond_length=bond_length,
            coord_map=cmap if cmap else None,
            check_clash=False,
            fallback_on_distort=True,
        )
        return dep.mol2d
    except Exception:
        return None


def _pick_core_ring_anchor_indices(rd_mol: Chem.Mol, core_indices: list[int], n_atoms: int) -> list[int]:
    """优先从母核映射原子中提取核心 6 元芳环原子索引，其次提取母核环原子，排除外部取代基干扰。"""
    valid_core = [i for i in core_indices if 0 <= i < n_atoms]
    if not valid_core:
        return []
    core_set = set(valid_core)
    rinfo = rd_mol.GetRingInfo()
    atom_rings = rinfo.AtomRings()
    if not atom_rings:
        try:
            Chem.FastFindRings(rd_mol)
            atom_rings = rd_mol.GetRingInfo().AtomRings()
        except Exception:
            atom_rings = ()
    core_aro6 = [
        tuple(sorted(r))
        for r in atom_rings
        if len(r) == 6
        and all(i in core_set for i in r)
        and all(rd_mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)
    ]
    if core_aro6:
        core_aro6.sort()
        return list(core_aro6[0])
    core_ring_atoms = [i for i in valid_core if i < rd_mol.GetNumAtoms() and rd_mol.GetAtomWithIdx(i).IsInRing()]
    if core_ring_atoms:
        return core_ring_atoms
    return valid_core


def _compute_scope_core_anchor_y(
    prod_mol: Chem.Mol,
    m2d: Mol2D,
    core_indices: list[int],
    *,
    used_fallback: bool,
    core_ref_mol: Mol2D | None = None,
) -> float | None:
    """计算共享母核纵轴对齐锚点 y（优先核心苯环原子中值，回退产物按参考母核子结构定位核心环）。"""
    n_atoms = len(m2d.atoms)
    if n_atoms == 0:
        return None

    anchor_indices: list[int] = []
    if used_fallback and core_ref_mol is not None:
        try:
            rd_m2d = _mol2d_to_sanitized_rdmol(m2d)
            rd_ref = _mol2d_to_sanitized_rdmol(core_ref_mol)
            ref_heavy = Chem.RemoveHs(rd_ref)
            if ref_heavy is not None and ref_heavy.GetNumAtoms() >= 3:
                matches = rd_m2d.GetSubstructMatches(ref_heavy, uniquify=False)
                if matches:
                    # 匹配重原子在 core_ref_mol 中的坐标，选质心偏差最小的子结构映射
                    heavy_ref_pts = [(a.x, a.y) for a in core_ref_mol.atoms if a.z > 1]
                    if len(heavy_ref_pts) == ref_heavy.GetNumAtoms():
                        def _match_err(mm: tuple[int, ...]) -> float:
                            rcx = sum(p[0] for p in heavy_ref_pts) / len(heavy_ref_pts)
                            rcy = sum(p[1] for p in heavy_ref_pts) / len(heavy_ref_pts)
                            mcx = sum(m2d.atoms[i].x for i in mm) / len(mm)
                            mcy = sum(m2d.atoms[i].y for i in mm) / len(mm)
                            return sum(
                                math.hypot((m2d.atoms[i].x - mcx) - (rp[0] - rcx), (m2d.atoms[i].y - mcy) - (rp[1] - rcy))
                                for i, rp in zip(mm, heavy_ref_pts)
                            )
                        best_mm = min(matches, key=_match_err)
                    else:
                        best_mm = matches[0]
                    anchor_indices = _pick_core_ring_anchor_indices(rd_m2d, list(best_mm), n_atoms)
        except Exception:
            anchor_indices = []

    if not anchor_indices:
        rd_target = prod_mol if not used_fallback else _mol2d_to_sanitized_rdmol(m2d)
        anchor_indices = _pick_core_ring_anchor_indices(rd_target, core_indices, n_atoms)

    if not anchor_indices:
        return None
    return float(statistics.median(m2d.atoms[i].y for i in anchor_indices))


def build_product(
    core: ParsedCore,
    assignment: dict[str, str],
    *,
    label: str,
    sublabel: str,
    bond_length: float,
    core_ref_mol: Mol2D | None = None,
) -> Unit:
    prod_mol = _attach_substituents(core, assignment)
    canon_smiles = Chem.MolToSmiles(prod_mol, isomericSmiles=True)

    core_map: dict[int, Point2D] = {}
    full_map: dict[int, Point2D] = {}
    for a in prod_mol.GetAtoms():
        if a.HasProp("_core_idx"):
            cidx = a.GetIntProp("_core_idx")
            if cidx in core.core_coords:
                pt = Point2D(*core.core_coords[cidx])
                core_map[a.GetIdx()] = pt
                full_map[a.GetIdx()] = pt
        if a.HasProp("_site_rgp"):
            rid = a.GetIntProp("_site_rgp")
            if rid in core.dummy_coords:
                full_map[a.GetIdx()] = Point2D(*core.dummy_coords[rid])

    warns: list[str] = []
    dep = None
    used_fallback = False
    for cmap, allow_fb in ((full_map, False), (core_map, False), (None, True)):
        if cmap is not None and not cmap:
            continue
        try:
            dep = depict_mol(
                prod_mol,
                name=label,
                sub=sublabel,
                align_backbone=False,
                bond_length=bond_length,
                coord_map=cmap,
                check_clash=not allow_fb,
                fallback_on_distort=allow_fb,
            )
            if cmap is None:
                used_fallback = True
                warns.append("部分大取代基构象已自动放松对齐约束以避免原子碰撞")
            break
        except ValueError:
            continue

    if dep is None:
        used_fallback = True
        dep = depict_mol(
            prod_mol,
            name=label,
            sub=sublabel,
            align_backbone=False,
            bond_length=bond_length,
        )

    m2d = dep.mol2d
    if used_fallback:
        ref = core_ref_mol if core_ref_mol is not None else _build_core_reference_mol2d(core, bond_length)
        if ref is not None:
            core_ref_mol = ref
            min_core_heavy = sum(1 for a in ref.atoms if a.z > 1)
            m2d = align_mol2d_to_reference(
                m2d,
                ref,
                smiles=canon_smiles,
                bond_length=bond_length,
                min_atoms=max(3, min(5, min_core_heavy)),
            )

    cip_warn = _verify_rendered_cip(m2d, canon_smiles, label, label)
    if cip_warn:
        warns.append(cip_warn)

    sub_atoms = tuple(a.GetIdx() for a in prod_mol.GetAtoms() if not a.HasProp("_core_idx"))
    first_sub_atoms = tuple(a.GetIdx() for a in prod_mol.GetAtoms() if a.HasProp("_site_rgp"))
    core_indices = [a.GetIdx() for a in prod_mol.GetAtoms() if a.HasProp("_core_idx")]
    if not core_indices:
        sub_set = set(sub_atoms)
        core_indices = [i for i in range(len(m2d.atoms)) if i not in sub_set]

    sub_atoms, first_sub_atoms, core_indices = _condense_terminal_cf3(
        m2d, sub_atoms, first_sub_atoms, core_indices
    )
    core_anchor_y = _compute_scope_core_anchor_y(
        prod_mol,
        m2d,
        core_indices,
        used_fallback=used_fallback,
        core_ref_mol=core_ref_mol,
    )
    if core_anchor_y is not None:
        setattr(m2d, "_scope_core_anchor_y", float(core_anchor_y))

    unit = Unit(
        mol=m2d,
        smiles=canon_smiles,
        source="scope",
        warnings=warns,
        is_placeholder=False,
        query=label,
    )
    setattr(unit, "_scope_sub_atoms", sub_atoms)
    setattr(unit, "_scope_first_sub_atoms", first_sub_atoms)
    return unit


_HIGHLIGHT_TARGET_RGB: dict[str, tuple[float, float, float]] = {
    "blue": (0.0, 0.30, 0.85),
    "red": (0.85, 0.10, 0.10),
    "green": (0.0, 0.60, 0.25),
    "teal": (0.0, 0.55, 0.55),
    "orange": (0.90, 0.50, 0.0),
    "purple": (0.65, 0.10, 0.75),
    "magenta": (0.85, 0.05, 0.85),
}


def _resolve_highlight_color_index(preset: StylePreset, color_name: str = "") -> int:
    """从当前样式预设的 <colortable> 调色板中选择单一强调色索引（CDXML 索引从 2 起，0=背景，1=前景）。"""
    palette = preset.get_color_palette()
    raw = (color_name or "").strip().lower()
    if raw.isdigit():
        idx = int(raw)
        if 2 <= idx < len(palette) + 2:
            return idx
    target = _HIGHLIGHT_TARGET_RGB.get(raw, _HIGHLIGHT_TARGET_RGB["blue"])
    best_k: int | None = None
    best_dist = float("inf")
    for k, entry in enumerate(palette):
        if k < 2:
            continue
        r, g, b = float(entry["r"]), float(entry["g"]), float(entry["b"])
        chroma = max(r, g, b) - min(r, g, b)
        if chroma < 0.15:
            continue
        dist = (r - target[0]) ** 2 + (g - target[1]) ** 2 + (b - target[2]) ** 2
        if dist < best_dist:
            best_dist = dist
            best_k = k
    if best_k is not None:
        return best_k + 2
    return min(8, len(palette) + 1)


def _apply_scope_monochrome_highlight(
    mols: list,
    units: list[Unit],
    preset: StylePreset,
    highlight_color: str = "",
    max_ratio: float = 0.15,
) -> None:
    """对底物拓展表中的可变取代基施加克制单色语义高亮，严格保证高亮元素占比 <= 15%。"""
    if not mols:
        return
    color_idx = _resolve_highlight_color_index(preset, highlight_color)

    # 先清除已有颜色以保证幂等
    for m in mols:
        for a in m.atoms:
            a.color = None
        for b in m.bonds:
            b.color = None

    total_elems = sum(len(m.atoms) + len(m.bonds) for m in mols)
    budget = int(math.floor(max_ratio * total_elems + 1e-9))
    if budget <= 0:
        return

    tier1: list[tuple[int, str, int]] = []  # 全取代基原子 + 取代基内键 + 连接键
    tier2: list[tuple[int, str, int]] = []  # 仅连接键 + 首个取代基原子
    tier3: list[tuple[int, str, int]] = []  # 仅连接键

    for mi, (m, u) in enumerate(zip(mols, units)):
        sub_atoms = set(getattr(u, "_scope_sub_atoms", ()) or ())
        first_atoms = set(getattr(u, "_scope_first_sub_atoms", ()) or ())
        if not sub_atoms:
            continue
        attach_bonds: list[int] = []
        sub_bonds: list[int] = []
        for bi, b in enumerate(m.bonds):
            a_in = b.a in sub_atoms
            b_in = b.b in sub_atoms
            if a_in and b_in:
                sub_bonds.append(bi)
            elif a_in or b_in:
                attach_bonds.append(bi)
                if not first_atoms:
                    first_atoms.add(b.a if a_in else b.b)
        for ai in sorted(sub_atoms):
            if 0 <= ai < len(m.atoms):
                tier1.append((mi, "a", ai))
        for bi in attach_bonds:
            tier1.append((mi, "b", bi))
            tier2.append((mi, "b", bi))
            tier3.append((mi, "b", bi))
        for bi in sub_bonds:
            tier1.append((mi, "b", bi))
        for ai in sorted(first_atoms):
            if 0 <= ai < len(m.atoms):
                tier2.append((mi, "a", ai))

    if len(tier1) <= budget:
        chosen = tier1
    elif len(tier2) <= budget:
        chosen = tier2
    elif len(tier3) <= budget:
        chosen = tier3
    else:
        chosen = tier3[:budget]

    for mi, kind, idx in chosen:
        if kind == "a":
            mols[mi].atoms[idx].color = color_idx
        else:
            mols[mi].bonds[idx].color = color_idx


def generate_scope_units(
    *,
    core_smiles: str = "",
    selection_cdxml: str = "",
    substituents: list[str] | dict[str, list[str]],
    replace_group: str = "",
    combination: str | None = None,
    label_start: str = "3a",
    yield_placeholder: str = "XX% yield",
    yields: list[str] | None = None,
    show_substituent: bool | None = None,
    show_ee: bool = False,
    on_invalid: str = "skip",
    opts: RenderOptions | None = None,
    highlight_substituents: bool = False,
    highlight_color: str = "",
) -> ScopeBuildResult:
    """从母核与取代基清单生成对齐且带编号的底物拓展表 Unit 列表。"""
    opts = opts or RenderOptions()
    preset = get_style(getattr(opts, "style", None))
    core = parse_core(core_smiles=core_smiles, selection_cdxml=selection_cdxml, replace_group=replace_group)
    combos = expand_combinations(core.site_order, substituents, combination)
    default_sub = build_sublabel(yield_placeholder, show_ee)
    yield_list = [str(y).strip() for y in (yields or []) if str(y).strip()]

    valid_items: list[tuple[dict[str, str], Chem.Mol]] = []
    invalid: list[dict] = []
    warnings: list[str] = list(core.warnings)

    for combo in combos:
        try:
            # 预校验取代基解析与挂载化合价
            for _, tok in combo.items():
                resolve_substituent(tok)
            prod_mol = _attach_substituents(core, combo)
            valid_items.append((combo, prod_mol))
        except Exception as e:
            if on_invalid == "abort":
                raise ScopeError(f"取代基挂载失败（{combo}）：{e}") from e
            invalid.append({"assignment": combo, "error": str(e)})
            warnings.append(f"已跳过非法取代基组合 {combo}：{e}")

    if not valid_items:
        detail = "；".join(f"{it['assignment']}：{it['error']}" for it in invalid[:3])
        raise ScopeError(f"所有取代基均挂载失败，未生成任何底物：{detail}")

    labels = make_labels(label_start, len(valid_items))
    core_ref_mol = _build_core_reference_mol2d(core, preset.bond_length)
    units: list[Unit] = []
    for idx, ((combo, _), lbl) in enumerate(zip(valid_items, labels)):
        sub_names = [resolve_substituent(combo[s])[0] for s in core.site_order if s in combo]
        sub_short = ", ".join(n for n in sub_names if n)
        if sub_short and is_raw_smiles_label(sub_short):
            sub_short = ""

        if idx < len(yield_list):
            y_txt = yield_list[idx]
            if show_substituent is not False and sub_short:
                item_sub = f"{sub_short}, {y_txt}"
            else:
                item_sub = y_txt
        elif show_substituent is True and sub_short:
            item_sub = f"{sub_short}, {default_sub}" if default_sub else sub_short
        else:
            item_sub = default_sub

        u = build_product(
            core,
            combo,
            label=lbl,
            sublabel=item_sub,
            bond_length=preset.bond_length,
            core_ref_mol=core_ref_mol,
        )
        units.append(u)
        for w in u.warnings:
            warnings.append(f"“{lbl}”：{w}")

    if highlight_substituents and units:
        _apply_scope_monochrome_highlight(
            [u.mol for u in units],
            units,
            preset,
            highlight_color=highlight_color,
        )

    return ScopeBuildResult(
        units=units,
        warnings=warnings,
        invalid_substituents=invalid,
        sites=list(core.site_order),
    )


# ---------------------------------------------------------------- 副标签化学式下标与整表原子 CDXML 构建

_CHEM_SUB_TOKEN_RE = re.compile(r"[^\s,;，；/·]+")


def _format_sublabel_runs(text: str) -> list[tuple[str, int]]:
    """将副标签中的化学式数字（如 CO2Et, NMe2, CF3）拆分为 face=32 下标 run，保留编号/百分比/ee/位号为普通文本。"""
    if not text:
        return []
    runs: list[tuple[str, int]] = []
    pos = 0
    for m in _CHEM_SUB_TOKEN_RE.finditer(text):
        s, e = m.span()
        if s > pos:
            runs.append((text[pos:s], 0))
        tok = m.group(0)
        # 跳过纯数字、百分比（88%、XX%）、ee/yield 等非化学式词
        if tok.endswith("%") or tok.lower() in ("yield", "ee", "xx%", "r", "r1", "r2"):
            runs.append((tok, 0))
        elif any(ch.isalpha() for ch in tok) and any(ch.isdigit() for ch in tok):
            # 保留起始位号前缀如 "2-"、"4-"、"1-"
            prefix_m = re.match(r"^(\d+-)(.*)$", tok)
            if prefix_m:
                runs.append((prefix_m.group(1), 0))
                body = prefix_m.group(2)
            else:
                body = tok
            bpos = 0
            for dm in re.finditer(r"(?<=[A-Za-z\)])(\d+)", body):
                ds, de = dm.span()
                if ds > bpos:
                    runs.append((body[bpos:ds], 0))
                runs.append((dm.group(1), 32))
                bpos = de
            if bpos < len(body):
                runs.append((body[bpos:], 0))
        else:
            runs.append((tok, 0))
        pos = e
    if pos < len(text):
        runs.append((text[pos:], 0))

    # 合并相邻相同 face 的 run
    merged: list[tuple[str, int]] = []
    for seg, face in runs:
        if not seg:
            continue
        if merged and merged[-1][1] == face:
            merged[-1] = (merged[-1][0] + seg, face)
        else:
            merged.append((seg, face))
    return merged


def _scope_sublabel_el(tid: int, x: float, y: float, text: str, size: float, *, font_id: int = FONT_ID) -> str:
    runs = _format_sublabel_runs(text)
    s_xml = runs_to_cdxml(
        runs,
        font_id,
        size,
        greek_font_id=GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
    )
    return (
        f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" Justification="Center" '
        f'WordWrapWidth="{_wrap_width(text, size)}" InterpretChemically="no">{s_xml}</t>'
    )


def _choose_scope_cols(
    mols: list,
    *,
    page_w: float,
    page_h: float,
    margin: float,
    origin_y: float,
    font_size: float,
    gap_x: float,
    gap_y: float,
    anchor_ys: list[float | None] | None = None,
) -> int:
    """底物拓展表列数优选：默认优先 (4, 3) 列（n=6 优先 3 列、n=8 优先 4 列、n<=3 用 n），均超宽时回退 choose_cols。"""
    n = len(mols)
    max_fit_w = min(504.0, page_w - 2.0 * margin) if page_w >= 540.0 else (page_w - 2.0 * margin)

    def _pack(c: int) -> Plan:
        return pack_grid(
            mols,
            c,
            page_w=page_w,
            page_h=page_h,
            margin=margin,
            origin_y=origin_y,
            font_size=font_size,
            gap_x=gap_x,
            gap_y=gap_y,
            uniform_rows=True,
            uniform_cols=True,
            anchor_ys=anchor_ys,
        )

    if n <= 3:
        if _pack(n).content.width <= max_fit_w + 1e-6:
            return n
    else:
        preferred = (3, 4) if n in (6, 9) else (4, 3)
        for c in preferred:
            if c <= n and _pack(c).content.width <= max_fit_w + 1e-6:
                return c
    return choose_cols(n, _pack, page_w, page_h, margin)


_STEP_REF_ATTRS = (
    "ReactionStepReactants",
    "ReactionStepProducts",
    "ReactionStepArrows",
    "ReactionStepObjectsAboveArrow",
    "ReactionStepObjectsBelowArrow",
)


def _extract_and_remap_reaction_header(
    hdr_cdxml: str,
    ids,
) -> tuple[list[str], list[str]]:
    """从 header reaction CDXML 中提取顶层绘制节点与平级 <scheme>，并将所有 ID 重映射到 ids 序列。"""
    from .style_apply import extract_xml_header

    _, body = extract_xml_header(hdr_cdxml)
    root = ET.fromstring(body)
    page = root.find("page")
    if page is None:
        return [], []

    draw_els = [copy.deepcopy(c) for c in page if c.tag in ("group", "fragment", "t", "arrow", "graphic", "curve")]
    scheme_els = [copy.deepcopy(c) for c in page if c.tag == "scheme"]

    id_map: dict[str, str] = {}
    for el_root in draw_els + scheme_els:
        for el in el_root.iter():
            old_id = el.get("id")
            if old_id:
                new_id = str(next(ids))
                id_map[old_id] = new_id
                el.set("id", new_id)

    for el_root in draw_els:
        for el in el_root.iter():
            if el.tag == "b":
                for ep in ("B", "E"):
                    v = el.get(ep)
                    if v in id_map:
                        el.set(ep, id_map[v])
            elif el.tag == "graphic":
                sup = el.get("SupersededBy")
                if sup in id_map:
                    el.set("SupersededBy", id_map[sup])
            elif el.tag == "represent":
                obj = el.get("object")
                if obj in id_map:
                    el.set("object", id_map[obj])

    for sc in scheme_els:
        for st in sc.findall("step"):
            for attr in _STEP_REF_ATTRS:
                raw = (st.get(attr) or "").strip()
                if raw:
                    st.set(attr, " ".join(id_map.get(tok, tok) for tok in raw.split()))

    return (
        [ET.tostring(el, encoding="unicode") for el in draw_els],
        [ET.tostring(sc, encoding="unicode") for sc in scheme_els],
    )


def build_scope_cdxml(
    units: list[Unit],
    *,
    page_w: float = 540.0,
    page_h: float = 720.0,
    cols: int | None = None,
    origin_y: float = MARGIN,
    font_size: float = 10.0,
    native_labels: bool = True,
    style: str | StylePreset | None = None,
    title: str = "",
    header_reaction=None,
    highlight_substituents: bool = False,
    highlight_color: str = "",
) -> tuple[str, Plan]:
    """将底物拓展表排版并组装为单一外层 <group> 的整块 CDXML（可选顶部通用反应式与 <=15% 克制单色高亮）。"""
    if not units:
        raise ValueError("没有可排版的底物单元")
    preset = style if isinstance(style, StylePreset) else get_style(style)
    bl = preset.bond_length
    cap_fid = caption_font_id_for_preset(preset)
    title_clean = (title or "").strip()
    if title_clean and is_raw_smiles_label(title_clean):
        title_clean = ""

    mols = [copy.deepcopy(u.mol) for u in units]
    if highlight_substituents:
        _apply_scope_monochrome_highlight(mols, units, preset, highlight_color=highlight_color)

    gap_x = max(1.5 * bl, preset.ratio("scope_gap_x_bl", 2.10) * bl)
    gap_y = max(1.4 * bl, preset.ratio("scope_gap_y_bl", 1.80) * bl)

    cur_top_y = origin_y + (font_size + 18.0 if title_clean else 0.0)
    hdr_xml_raw: str | None = None
    hdr_rect = None
    if header_reaction is not None:
        from .reactions import ReactionPathwayScheme, ReactionStepSpec, plan_reaction_layout

        hdr_scheme = (
            ReactionPathwayScheme(steps=[header_reaction])
            if isinstance(header_reaction, ReactionStepSpec)
            else header_reaction
        )
        _, hdr_xml_raw, hdr_rect = plan_reaction_layout(
            hdr_scheme,
            page_w=page_w,
            page_h=page_h,
            origin_y=cur_top_y,
            style=preset,
            font_size=font_size,
            native_labels=native_labels,
        )
        grid_origin_y = hdr_rect.bottom + max(18.0, 1.4 * bl)
    else:
        grid_origin_y = cur_top_y

    raw_anchors = [getattr(m, "_scope_core_anchor_y", None) for m in mols]
    anchor_ys = raw_anchors if sum(1 for a in raw_anchors if a is not None) > len(mols) // 2 else None

    eff_cols = (
        cols
        if cols is not None
        else _choose_scope_cols(
            mols,
            page_w=page_w,
            page_h=page_h,
            margin=MARGIN,
            origin_y=grid_origin_y,
            font_size=font_size,
            gap_x=gap_x,
            gap_y=gap_y,
            anchor_ys=anchor_ys,
        )
    )
    plan = plan_grid(
        mols,
        page_w=page_w,
        page_h=page_h,
        cols=eff_cols,
        margin=MARGIN,
        origin_y=grid_origin_y,
        font_size=font_size,
        gap_x=gap_x,
        gap_y=gap_y,
        uniform_rows=True,
        uniform_cols=True,
        anchor_ys=anchor_ys,
    )
    if hdr_rect is not None:
        plan.content = plan.content.union(hdr_rect)

    ids = itertools.count(100)
    outer_parts = [f'<group id="{next(ids)}">']
    sibling_schemes: list[str] = []
    if title_clean:
        title_cx = plan.content.cx
        title_y = origin_y + font_size + 4.0
        outer_parts.append(
            _text_el(next(ids), title_cx, title_y, title_clean, font_size + 2, face=1, font_id=cap_fid)
        )
    if hdr_xml_raw is not None:
        hdr_draws, hdr_schemes = _extract_and_remap_reaction_header(hdr_xml_raw, ids)
        outer_parts.extend(hdr_draws)
        sibling_schemes.extend(hdr_schemes)

    for pl in plan.placed:
        c = pl.cell
        m = c.mol
        grp = [f'<group id="{next(ids)}">', _fragment(m, c.dx, c.dy, ids, font_size, native_labels)]
        if m.name and m.name.strip():
            grp.append(_text_el(next(ids), c.cx, c.name_y, m.name.strip(), font_size, face=1, font_id=cap_fid))
        if m.sub and m.sub.strip() not in ("·", ".", "-", "_"):
            grp.append(_scope_sublabel_el(next(ids), c.cx, c.sub_y, m.sub.strip(), font_size - 1, font_id=cap_fid))
        grp.append("</group>")
        outer_parts.append("".join(grp))
    outer_parts.append("</group>")
    outer_parts.extend(sibling_schemes)

    wp = max(1, math.ceil((plan.content.right + MARGIN) / page_w))
    hp = max(1, math.ceil((plan.content.bottom + MARGIN) / page_h))
    full_cdxml = wrap_cdxml_document(
        "".join(outer_parts),
        preset,
        wp * page_w,
        hp * page_h,
        width_pages=wp,
        height_pages=hp,
        drawing_space="poster",
        include_cjk=None,
        include_xml_header=True,
        page_id=next(ids),
        creation_program="chemdraw_agent",
    )
    return full_cdxml, plan
