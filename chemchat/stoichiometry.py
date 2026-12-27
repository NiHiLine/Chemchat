"""投料当量表与实验记录联动（Stoichiometry）纯 Python 计算与出版级三线表 CDXML 引擎。

零新第三方硬依赖（仅 rdkit + stdlib）；100% 支持 confidential_mode 离线 MW 解析；
输出双通道：ELN/Word/LaTeX Markdown 投料表 + 100% 纯黑白出版级三线表 CDXML。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import json
import math
import re
from typing import Any
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

from .cdxml import _fmt, _wrap_width
from .geom.metrics import measure_runs, text_bbox_from_baseline
from .geom.primitives import BBox
from .ir.common import IRValidationError
from .ir.stoichiometry import StoichItemIR, StoichiometryIR
from .model import Rect
from .properties import _AVG_MASS, compute_masses_from_mol, fragment_to_mol, hill_formula_parts
from .richtext import FACE_BOLD, FACE_PLAIN, Run, _expand_greek_nu_runs, rich_runs_detailed, runs_to_cdxml
from .selfcheck import top_fragments
from .style_apply import element_bbox, extract_xml_header, parse_floats, resolve_target_elements
from .styles import DEFAULT_STYLE, StylePreset, get_style
from .xml_emit.doc import (
    CAPTION_FONT_ID, CJK_FONT_ID, CJK_FONT_NAME, FONT_ID, GREEK_FONT_ID, GREEK_FONT_NAME,
    caption_font_id_for_preset, wrap_cdxml_document,
)

STOICH_TAG_NAME = "ChemChat_Stoich"
STOICH_META_TAG_NAME = "ChemChat_Stoich_Meta"
_EXCLUDED_BLOCK_TAGS = frozenset({STOICH_TAG_NAME, "ChemChat_Energy"})
_ROLE_DISPLAY: dict[str, str] = {
    "limiting": "Limiting", "reactant": "Reactant", "reagent": "Reagent",
    "catalyst": "Catalyst", "ligand": "Ligand", "base": "Base", "acid": "Acid",
    "oxidant": "Oxidant", "reductant": "Reductant", "additive": "Additive",
    "solvent": "Solvent", "product": "Product",
}
_UNICODE_SUB_TRANS = str.maketrans({
    "\u2080": "0", "\u2081": "1", "\u2082": "2", "\u2083": "3", "\u2084": "4",
    "\u2085": "5", "\u2086": "6", "\u2087": "7", "\u2088": "8", "\u2089": "9",
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
})

# 常见试剂/碱/配体/溶剂/催化前体离线化学式映射（零公网出流）
_COMMON_REAGENT_FORMULAS: dict[str, str] = {
    "t-buok": "C4H9KO", "tbuok": "C4H9KO", "kotbu": "C4H9KO", "ko-t-bu": "C4H9KO", "potassium tert-butoxide": "C4H9KO",
    "t-buona": "C4H9NaO", "tbuona": "C4H9NaO", "naotbu": "C4H9NaO", "sodium tert-butoxide": "C4H9NaO",
    "naome": "CH3NaO", "naoet": "C2H5NaO", "et3n": "C6H15N", "net3": "C6H15N", "tea": "C6H15N", "triethylamine": "C6H15N",
    "dipea": "C8H19N", "diea": "C8H19N", "hunig's base": "C8H19N", "i-pr2net": "C8H19N",
    "dmap": "C7H10N2", "dbu": "C9H16N2", "dabco": "C6H12N2", "pyridine": "C5H5N", "py": "C5H5N",
    "2,6-lutidine": "C7H9N", "imidazole": "C3H4N2", "thf": "C4H8O", "dmf": "C3H7NO", "dmso": "C2H6OS",
    "dcm": "CH2Cl2", "mecn": "C2H3N", "acn": "C2H3N", "acetonitrile": "C2H3N", "etoac": "C4H8O2", "ea": "C4H8O2",
    "meoh": "CH4O", "etoh": "C2H6O", "iproh": "C3H8O", "i-proh": "C3H8O", "tbuoh": "C4H10O", "t-buoh": "C4H10O",
    "toluene": "C7H8", "phme": "C7H8", "benzene": "C6H6", "hexane": "C6H14", "dioxane": "C4H8O2", "1,4-dioxane": "C4H8O2",
    "dme": "C4H10O2", "dce": "C2H4Cl2", "nmp": "C5H9NO", "dma": "C4H9NO", "dmac": "C4H9NO", "mtbe": "C5H12O", "et2o": "C4H10O",
    "chcl3": "CHCl3", "chloroform": "CHCl3", "water": "H2O", "h2o": "H2O",
    "tfa": "C2HF3O2", "acoh": "C2H4O2", "hoac": "C2H4O2", "acetic acid": "C2H4O2", "formic acid": "CH2O2", "hcooh": "CH2O2",
    "p-tsoh": "C7H8O3S", "tsoh": "C7H8O3S", "tsoh\u00b7h2o": "C7H8O3S.H2O", "ptsa": "C7H8O3S",
    "lah": "LiAlH4", "dibal-h": "C8H19Al", "dibal": "C8H19Al", "nabh4": "NaBH4", "nabh(oac)3": "C6H10BNaO6",
    "nabh3cn": "CH3BNNa", "bh3\u00b7thf": "C4H11BO", "n-buli": "C4H9Li", "nbuli": "C4H9Li", "buli": "C4H9Li",
    "t-buli": "C4H9Li", "s-buli": "C4H9Li", "meli": "CH3Li", "phli": "C6H5Li", "lda": "C6H14LiN",
    "lihmds": "C6H18LiNSi2", "nahmds": "C6H18NNaSi2", "khmds": "C6H18KNSi2", "memgbr": "CH3BrMg", "phmgbr": "C6H5BrMg",
    "b2pin2": "C12H24B2O4", "hbpin": "C6H13BO2", "pph3": "C18H15P", "ph3p": "C18H15P", "pcy3": "C18H33P", "ptbu3": "C12H27P",
    "dppf": "C34H28FeP2", "dppe": "C26H24P2", "dppp": "C27H26P2", "binap": "C44H32P2",
    "xphos": "C33H49P", "sphos": "C26H35O2P", "ruphos": "C30H43O2P", "davephos": "C26H36NP",
    "brettphos": "C35H53O2P", "xantphos": "C39H32OP2", "johnphos": "C20H27P",
    "bpy": "C10H8N2", "dtbbpy": "C18H24N2", "phen": "C12H8N2",
    "pd(oac)2": "C4H6O4Pd", "pd(pph3)4": "C72H60P4Pd", "pd2(dba)3": "C51H42O3Pd2",
    "pdcl2(pph3)2": "C36H30Cl2P2Pd", "pd(pph3)2cl2": "C36H30Cl2P2Pd",
    "pdcl2(dppf)": "C34H28Cl2FeP2Pd", "pd(dppf)cl2": "C34H28Cl2FeP2Pd",
    "pdcl2(dppf)\u00b7ch2cl2": "C35H30Cl4FeP2Pd", "pd(dppf)cl2\u00b7ch2cl2": "C35H30Cl4FeP2Pd",
    "pdcl2(dppf)\u00b7dcm": "C35H30Cl4FeP2Pd", "pd(dppf)cl2\u00b7dcm": "C35H30Cl4FeP2Pd",
    "pdcl2": "PdCl2", "nicl2(dme)": "C4H10Cl2NiO2", "ni(cod)2": "C16H24Ni",
    "cui": "CuI", "cubr": "CuBr", "cucl": "CuCl", "cu(oac)2": "C4H6CuO4", "cuso4": "CuSO4", "cuso4\u00b75h2o": "CuSO4.5H2O",
    "fecl3": "FeCl3", "alcl3": "AlCl3", "zncl2": "ZnCl2", "bf3\u00b7oet2": "C4H10BF3O", "bf3\u00b7et2o": "C4H10BF3O",
    "k2co3": "K2CO3", "cs2co3": "Cs2CO3", "na2co3": "Na2CO3", "nahco3": "NaHCO3",
    "k3po4": "K3PO4", "k3po4\u00b7h2o": "K3PO4.H2O", "naoh": "NaOH", "koh": "KOH", "lioh": "LiOH", "lioh\u00b7h2o": "LiOH.H2O",
    "nah": "NaH", "kf": "KF", "csf": "CsF", "tbaf": "C16H36FN", "nh4cl": "NH4Cl", "nacl": "NaCl",
    "na2so4": "Na2SO4", "mgso4": "MgSO4", "h2o2": "H2O2", "mcpba": "C7H5ClO3", "m-cpba": "C7H5ClO3",
    "nbs": "C4H4BrNO2", "ncs": "C4H4ClNO2", "nis": "C4H4INO2", "ibx": "C7H5IO4", "dmp": "C13H13IO8", "tempo": "C9H18NO",
    "ac2o": "C4H6O3", "boc2o": "C10H18O5", "tscl": "C7H7ClO2S", "mscl": "CH3ClO2S", "tf2o": "C2F6O5S2",
    "tmscl": "C3H9ClSi", "tbscl": "C6H15ClSi", "tbdmscl": "C6H15ClSi",
    "edci": "C8H17N3.HCl", "edc\u00b7hcl": "C8H17N3.HCl", "edc": "C8H17N3",
    "hobt": "C6H5N3O", "hatu": "C10H15F6N6OP", "hbtu": "C11H16F6N5OP", "dead": "C6H10N2O4", "diad": "C8H14N2O4",
    "socl2": "SOCl2", "(cocl)2": "C2Cl2O2", "pbr3": "PBr3", "pocl3": "POCl3",
    "pcc": "C5H6ClCrNO3", "pdc": "C10H12Cr2N2O7", "ddq": "C8Cl2N2O2", "aibn": "C8H12N4",
}

_GROUP_ATOM_COUNTS: dict[str, dict[str, int]] = {
    "dtbbpy": {"C": 18, "H": 24, "N": 2}, "TBDMS": {"C": 6, "H": 15, "Si": 1}, "Fmoc": {"C": 15, "H": 11, "O": 2},
    "Bpin": {"C": 6, "H": 12, "B": 1, "O": 2}, "dppf": {"C": 34, "H": 28, "Fe": 1, "P": 2},
    "dppe": {"C": 26, "H": 24, "P": 2}, "dppp": {"C": 27, "H": 26, "P": 2}, "phen": {"C": 12, "H": 8, "N": 2},
    "acac": {"C": 5, "H": 7, "O": 2}, "t-Bu": {"C": 4, "H": 9}, "n-Bu": {"C": 4, "H": 9},
    "i-Bu": {"C": 4, "H": 9}, "s-Bu": {"C": 4, "H": 9}, "i-Pr": {"C": 3, "H": 7}, "n-Pr": {"C": 3, "H": 7},
    "OAc": {"C": 2, "H": 3, "O": 2}, "OTs": {"C": 7, "H": 7, "O": 3, "S": 1}, "OMs": {"C": 1, "H": 3, "O": 3, "S": 1},
    "OTf": {"C": 1, "F": 3, "O": 3, "S": 1}, "OMe": {"C": 1, "H": 3, "O": 1}, "OEt": {"C": 2, "H": 5, "O": 1},
    "Boc": {"C": 5, "H": 9, "O": 2}, "Cbz": {"C": 8, "H": 7, "O": 2}, "Piv": {"C": 5, "H": 9, "O": 1},
    "TMS": {"C": 3, "H": 9, "Si": 1}, "TBS": {"C": 6, "H": 15, "Si": 1}, "dba": {"C": 17, "H": 14, "O": 1},
    "cod": {"C": 8, "H": 12}, "dme": {"C": 4, "H": 10, "O": 2}, "bpy": {"C": 10, "H": 8, "N": 2},
    "ppy": {"C": 11, "H": 8, "N": 1}, "pin": {"C": 6, "H": 12, "O": 2}, "tBu": {"C": 4, "H": 9},
    "nBu": {"C": 4, "H": 9}, "iBu": {"C": 4, "H": 9}, "sBu": {"C": 4, "H": 9}, "iPr": {"C": 3, "H": 7},
    "nPr": {"C": 3, "H": 7}, "TFA": {"C": 2, "H": 1, "F": 3, "O": 2}, "Cp*": {"C": 10, "H": 15}, "Cp": {"C": 5, "H": 5},
    "Ph": {"C": 6, "H": 5}, "Bn": {"C": 7, "H": 7}, "Bz": {"C": 7, "H": 5, "O": 1}, "Ac": {"C": 2, "H": 3, "O": 1},
    "Me": {"C": 1, "H": 3}, "Et": {"C": 2, "H": 5}, "Pr": {"C": 3, "H": 7}, "Bu": {"C": 4, "H": 9},
    "Cy": {"C": 6, "H": 11}, "Ts": {"C": 7, "H": 7, "O": 2, "S": 1}, "Ms": {"C": 1, "H": 3, "O": 2, "S": 1},
    "Tf": {"C": 1, "F": 3, "O": 2, "S": 1},
}

_SORTED_GROUP_KEYS: tuple[str, ...] = tuple(sorted(_GROUP_ATOM_COUNTS.keys(), key=len, reverse=True))
_SORTED_ELEMENT_KEYS: tuple[str, ...] = tuple(sorted(_AVG_MASS.keys(), key=len, reverse=True))
_HYDRATE_SPLIT_RE = re.compile(r"[\u00b7\u2022\u22c5*\.]+")
_TRAILING_CHARGE_RE = re.compile(r"(?:\^?[0-9]*[+\-])$")
_LEADING_COEFF_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*")


# ------------------------------------------------------------------ 数据模型

@dataclass
class StoichRow:
    name: str; label: str; display_name: str; role: str; role_display: str
    limiting: bool = False; smiles: str = ""; formula: str = ""
    mw: float | None = None; mw_source: str = ""
    equiv: float | None = None; mol_pct: float | None = None; mmol: float | None = None
    mass_mg: float | None = None; pure_mass_mg: float | None = None
    volume_ml: float | None = None; density: float | None = None
    purity: float = 100.0; molarity: float | None = None; is_product: bool = False
    expected_mmol: float | None = None; expected_mass_mg: float | None = None; notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = {
            k: getattr(self, k)
            for k in ("name", "label", "display_name", "role", "role_display", "limiting", "smiles", "formula", "mw_source", "density", "purity", "molarity", "is_product", "notes")
        }
        for k, nd in (("mw", 2), ("equiv", 4), ("mol_pct", 4), ("mmol", 4), ("mass_mg", 3), ("pure_mass_mg", 3), ("volume_ml", 4), ("expected_mmol", 4), ("expected_mass_mg", 3)):
            v = getattr(self, k)
            d[k] = round(v, nd) if v is not None else None
        return d


@dataclass
class StoichiometryReport:
    limiting_name: str; scale_mmol: float; scale_display: str
    rows: list[StoichRow] = field(default_factory=list); product_rows: list[StoichRow] = field(default_factory=list)
    expected_yield_pct: float | None = None; markdown_table: str = ""; warnings: list[str] = field(default_factory=list)
    title: str = ""; style: str = ""; scope_applied: str = "manual"

    def to_dict(self) -> dict[str, Any]:
        return {
            "limiting_name": self.limiting_name, "scale_mmol": round(self.scale_mmol, 4),
            "scale_display": self.scale_display, "expected_yield_pct": self.expected_yield_pct,
            "rows": [r.to_dict() for r in self.rows], "product_rows": [r.to_dict() for r in self.product_rows],
            "warnings": list(self.warnings), "title": self.title, "style": self.style,
            "scope_applied": self.scope_applied, "markdown_table": self.markdown_table,
        }


@dataclass
class StoichiometryLayout:
    full_cdxml: str; rect: Rect; row_count: int
    warnings: list[str] = field(default_factory=list); meta: dict[str, Any] = field(default_factory=dict)
    @property
    def cdxml(self) -> str: return self.full_cdxml


# ------------------------------------------------------------------ 离线化学式 / MW 解析器

def _merge_counts(dst: dict[str, float], src: dict[str, float], mult: float = 1.0) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0.0) + v * mult


def _parse_formula_segment(seg: str) -> dict[str, float] | None:
    """递归解析单个无点号化学式段（支持 ()/[]、缩写基团与标准元素），完全消费失败返回 None。"""
    s = _TRAILING_CHARGE_RE.sub("", seg.strip()).strip()
    if not s:
        return None
    lead_mult = 1.0
    m_lead = _LEADING_COEFF_RE.match(s)
    if m_lead:
        lead_mult = float(m_lead.group(1))
        s = s[m_lead.end():]
        if not s:
            return None
    n = len(s)

    def _read_mult(pos: int) -> tuple[float, int]:
        start, has_dot = pos, False
        while pos < n and (s[pos].isdigit() or (s[pos] == "." and not has_dot)):
            has_dot = has_dot or (s[pos] == ".")
            pos += 1
        return (float(s[start:pos]), pos) if pos > start else (1.0, pos)

    def _parse_block(pos: int, close_ch: str | None) -> tuple[dict[str, float] | None, int]:
        counts: dict[str, float] = {}
        while pos < n:
            ch = s[pos]
            if close_ch is not None and ch == close_ch:
                return counts, pos + 1
            if ch in ("(", "["):
                sub, next_pos = _parse_block(pos + 1, ")" if ch == "(" else "]")
                if not sub:
                    return None, pos
                mult, next_pos = _read_mult(next_pos)
                _merge_counts(counts, sub, mult)
                pos = next_pos
                continue
            if ch in (")", "]"):
                return None, pos
            if ch == "-":
                pos += 1
                continue
            matched = False
            for gk in _SORTED_GROUP_KEYS:
                if s.startswith(gk, pos):
                    end_p = pos + len(gk)
                    if end_p < n and s[end_p].islower():
                        continue
                    mult, next_pos = _read_mult(end_p)
                    _merge_counts(counts, {k: float(v) for k, v in _GROUP_ATOM_COUNTS[gk].items()}, mult)
                    pos, matched = next_pos, True
                    break
            if matched:
                continue
            for ek in _SORTED_ELEMENT_KEYS:
                if s.startswith(ek, pos):
                    end_p = pos + len(ek)
                    if len(ek) == 1 and end_p < n and s[end_p].islower():
                        continue
                    mult, next_pos = _read_mult(end_p)
                    counts[ek] = counts.get(ek, 0.0) + mult
                    pos, matched = next_pos, True
                    break
            if not matched:
                return None, pos
        return (None, pos) if close_ch is not None else (counts, pos)

    parsed, end_idx = _parse_block(0, None)
    if not parsed or end_idx != n:
        return None
    return {k: v * lead_mult for k, v in parsed.items()} if lead_mult != 1.0 else parsed


def parse_chemical_formula_mw(text: str) -> tuple[float, str] | None:
    """纯 Python 离线化学式/无机盐/配合物/水合物分子量解析器，返回 (mw, hill_formula) 或 None。"""
    raw = (text or "").strip()
    if not raw:
        return None
    norm = raw.translate(_UNICODE_SUB_TRANS).strip()
    low_key = norm.lower().replace("\u2022", "\u00b7")
    mapped = _COMMON_REAGENT_FORMULAS.get(low_key) or _COMMON_REAGENT_FORMULAS.get(low_key.replace(" ", ""))
    if mapped:
        norm = mapped
    if any(ch in norm for ch in (",", ";", ":", "?", "!", "/", "\\", "{", "}", "@", "#")):
        return None
    if " " in norm:
        compact_sp = re.sub(r"\s*([\u00b7\u2022\u22c5*\.])\s*", ".", norm)
        compact_sp = re.sub(r"(\.)(\d+)\s+([A-Z])", r"\1\2\3", compact_sp)
        if " " in compact_sp:
            return None
        norm = compact_sp

    total_counts: dict[str, float] = {}
    for part in (p for p in _HYDRATE_SPLIT_RE.split(norm) if p):
        seg_counts = _parse_formula_segment(part)
        if seg_counts is None:
            return None
        _merge_counts(total_counts, seg_counts, 1.0)
    if not total_counts:
        return None

    mw, int_counts = 0.0, {}
    for sym, cnt in total_counts.items():
        if sym not in _AVG_MASS:
            return None
        mw += _AVG_MASS[sym] * cnt
        if abs(cnt - round(cnt)) < 1e-6:
            int_counts[sym] = int(round(cnt))
    if mw <= 0.0:
        return None
    hill_plain = hill_formula_parts(int_counts, 0)[0] if len(int_counts) == len(total_counts) else norm
    return (mw, hill_plain)


def _mw_from_smiles(smiles: str) -> tuple[float, str, str] | None:
    s = (smiles or "").strip()
    if not s:
        return None
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None
        counts, mw, _, _, chg = compute_masses_from_mol(mol)
        return (mw, hill_formula_parts(counts, chg)[0], Chem.MolToSmiles(mol, isomericSmiles=True))
    except Exception:
        return None


def resolve_species_mw(item: StoichItemIR) -> tuple[float | None, str, str, str]:
    """严格离线解析物料分子量、Hill 分子式与规范化 SMILES，返回 (mw, formula, smiles, source)。"""
    smiles, formula = (item.smiles or "").strip(), (item.formula or "").strip()
    if item.mw is not None:
        if smiles and not formula:
            info = _mw_from_smiles(smiles)
            if info:
                formula, smiles = info[1], info[2]
        return (item.mw, formula, smiles, "explicit")
    if smiles:
        info = _mw_from_smiles(smiles)
        if info:
            return (info[0], formula or info[1], info[2], "smiles")

    from . import data, pubchem
    from .formula_parser import parse_condensed_formula

    for cand in (item.formula, item.name, item.label):
        q = (cand or "").strip()
        if not q:
            continue
        for src_name, fn in (
            ("local_dict", data.lookup_local_dict),
            ("builtin", data.lookup_builtin),
            ("cache", lambda k: pubchem.get_cached(k, kind="name")),
        ):
            try:
                hit = fn(q)
            except Exception:
                hit = None
            if hit and hit.get("smiles"):
                info = _mw_from_smiles(str(hit["smiles"]))
                if info:
                    return (info[0], formula or info[1], info[2], src_name)
        try:
            parsed_smi = parse_condensed_formula(q)
        except Exception:
            parsed_smi = None
        if parsed_smi:
            info = _mw_from_smiles(parsed_smi)
            if info:
                return (info[0], formula or info[1], info[2], "condensed_formula")

    for cand in (item.formula, item.name, item.label):
        if cand:
            hit_f = parse_chemical_formula_mw(cand)
            if hit_f:
                return (hit_f[0], formula or hit_f[1], smiles, "formula_parser")
    return (None, formula, smiles, "unresolved")


# ------------------------------------------------------------------ 选区/画布反应式提取与记忆合并

def _in_excluded_block(el: ET.Element, parent_map: dict[ET.Element, ET.Element]) -> bool:
    cur: ET.Element | None = el
    while cur is not None:
        if any(ot.get("Name") in _EXCLUDED_BLOCK_TAGS for ot in cur.findall("objecttag")):
            return True
        cur = parent_map.get(cur)
    return False


def _is_straight_rxn_arrow(ar: ET.Element) -> bool:
    if ar.get("AngularSize") is not None:
        return False
    t3, h3 = parse_floats(ar.get("Tail3D"), 2), parse_floats(ar.get("Head3D"), 2)
    if not t3 or not h3:
        return False
    dx, dy = h3[0] - t3[0], h3[1] - t3[1]
    return dx > 6.0 and abs(dy) <= max(10.0, 0.4 * dx)


def extract_reaction_species_from_cdxml(
    cdxml: str, selection_cdxml: str | None = None, scope: str = "auto"
) -> tuple[list[StoichItemIR], str]:
    """从 CDXML（或选区）提取反应物与产物物种列表，返回 (items, scope_applied)。"""
    if not cdxml or not cdxml.strip():
        return [], "manual"
    _, body = extract_xml_header(cdxml)
    if not body.strip():
        return [], "manual"
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return [], "manual"

    scope_applied, targets = resolve_target_elements(root, selection_cdxml, scope=scope)
    if not targets:
        return [], scope_applied
    parent_map = {ch: par for par in root.iter() for ch in par}
    frags = [
        (f, fb) for f in top_fragments(root)
        if f in targets and not _in_excluded_block(f, parent_map) and (fb := element_bbox(f)) is not None
    ]
    if not frags:
        return [], scope_applied

    arrows: list[tuple[float, float, float]] = []
    for ar in root.iter("arrow"):
        if ar in targets and not _in_excluded_block(ar, parent_map) and _is_straight_rxn_arrow(ar):
            t3, h3 = parse_floats(ar.get("Tail3D"), 2), parse_floats(ar.get("Head3D"), 2)
            if t3 and h3:
                arrows.append((min(t3[0], h3[0]), max(t3[0], h3[0]), 0.5 * (t3[1] + h3[1])))

    from rdkit import Chem
    from .selection import find_fragment_caption

    def _frag_to_item(frag: ET.Element, role: str, limiting: bool, idx: int) -> StoichItemIR | None:
        mol, _ = fragment_to_mol(frag, keep_stereo=True)
        if mol is None:
            return None
        counts, mw, _, _, chg = compute_masses_from_mol(mol)
        formula_plain = hill_formula_parts(counts, chg)[0]
        smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        cap_el = find_fragment_caption(frag, parent_map.get(frag))
        cap_txt = "".join(cap_el.itertext()).strip() if cap_el is not None else ""
        return StoichItemIR(
            name=cap_txt or formula_plain or f"Compound {idx + 1}",
            label=cap_txt, smiles=smi, formula=formula_plain, mw=round(mw, 4), role=role, limiting=limiting,
        )

    out_items: list[StoichItemIR] = []
    if arrows:
        first_l, last_r = min(a[0] for a in arrows), max(a[1] for a in arrows)
        reactants = sorted([(f, fb) for f, fb in frags if fb.cx < first_l + 4.0], key=lambda p: (round(p[1].cy / 35.0), p[1].cx))
        products = sorted([(f, fb) for f, fb in frags if fb.cx > last_r - 4.0], key=lambda p: (round(p[1].cy / 35.0), p[1].cx))
        reagents = sorted([(f, fb) for f, fb in frags if first_l + 4.0 <= fb.cx <= last_r - 4.0], key=lambda p: (round(p[1].cy / 35.0), p[1].cx))
        for i, (f, _) in enumerate(reactants):
            if (it := _frag_to_item(f, "limiting" if i == 0 else "reactant", i == 0, len(out_items))) is not None:
                out_items.append(it)
        for f, _ in reagents:
            if (it := _frag_to_item(f, "reagent", False, len(out_items))) is not None:
                out_items.append(it)
        for f, _ in products:
            if (it := _frag_to_item(f, "product", False, len(out_items))) is not None:
                out_items.append(it)
    else:
        for i, (f, _) in enumerate(sorted(frags, key=lambda p: (round(p[1].cy / 40.0), p[1].cx))):
            if (it := _frag_to_item(f, "limiting" if i == 0 else "reactant", i == 0, i)) is not None:
                out_items.append(it)
    return out_items, scope_applied


def _canon_smi_key(smi: str) -> str:
    s = (smi or "").strip()
    if not s:
        return ""
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m, isomericSmiles=True) if m is not None else s
    except Exception:
        return s


def _item_match_keys(it: StoichItemIR) -> set[str]:
    return {s.strip().lower() for s in (it.name, it.label, it.formula) if s and s.strip()}


def _merge_item_fields(user_it: StoichItemIR, src_it: StoichItemIR) -> None:
    for k in ("smiles", "formula", "name", "label"):
        if not getattr(user_it, k) and getattr(src_it, k):
            setattr(user_it, k, getattr(src_it, k))
    if user_it.mw is None and src_it.mw is not None:
        user_it.mw = src_it.mw


def enrich_stoichiometry_items(
    ir: StoichiometryIR, *, doc_cdxml: str = "", selection_cdxml: str | None = None, memory=None
) -> tuple[list[StoichItemIR], str]:
    """合并用户条目、选区/画布反应式与会话记忆（实体账本、自定义缩写、最近反应快照），避免重复行。"""
    items = [StoichItemIR(**it.__dict__) for it in ir.items]
    scope_applied = "manual"

    if ir.use_memory and memory is not None:
        from .memory import expand_formula_with_alias
        for it in items:
            if not it.smiles:
                for q in (it.label, it.name):
                    ent = memory.lookup_entity(q) if q else None
                    if ent is not None:
                        it.smiles = ent.smiles or it.smiles
                        it.name = it.name or ent.name
                        it.label = it.label or ent.label
                        break
            if not it.smiles:
                for q in (it.name, it.label):
                    if not q:
                        continue
                    for alias in getattr(memory, "aliases", {}).values():
                        if (smi := expand_formula_with_alias(q, alias)):
                            it.smiles = smi
                            break
                    if it.smiles:
                        break

    bg_items: list[StoichItemIR] = []
    if ir.use_selection and (doc_cdxml or selection_cdxml):
        bg_items, sc = extract_reaction_species_from_cdxml(doc_cdxml or selection_cdxml or "", selection_cdxml=selection_cdxml, scope=ir.scope)
        if bg_items:
            scope_applied = sc

    if not bg_items and ir.use_memory and memory is not None:
        rxn_snap = memory.get_latest_snapshot("reaction")
        steps = rxn_snap.ir_dict.get("steps") if (rxn_snap and isinstance(rxn_snap.ir_dict, dict)) else None
        if steps:
            for i, sp in enumerate(steps[0].get("reactants") or []):
                if isinstance(sp, dict) and not sp.get("placeholder"):
                    nm, smi = str(sp.get("name") or sp.get("label") or "").strip(), str(sp.get("smiles") or "").strip()
                    if nm or smi:
                        bg_items.append(StoichItemIR(name=nm or f"Reactant {i + 1}", label=str(sp.get("label") or "").strip(), smiles=smi, role="limiting" if i == 0 else "reactant", limiting=(i == 0)))
            for sp in steps[-1].get("products") or []:
                if isinstance(sp, dict) and not sp.get("placeholder"):
                    nm, smi = str(sp.get("name") or sp.get("label") or "").strip(), str(sp.get("smiles") or "").strip()
                    if nm or smi:
                        bg_items.append(StoichItemIR(name=nm or "Product", label=str(sp.get("label") or "").strip(), smiles=smi, role="product"))
            if bg_items:
                scope_applied = "memory"

    if not items and bg_items:
        return bg_items, scope_applied

    if items and bg_items:
        matched_bg: set[int] = set()
        for it in items:
            it_keys, it_csmi = _item_match_keys(it), _canon_smi_key(it.smiles)
            for bi, bg in enumerate(bg_items):
                if bi in matched_bg:
                    continue
                if (it_keys & _item_match_keys(bg)) or (it_csmi and it_csmi == _canon_smi_key(bg.smiles)):
                    _merge_item_fields(it, bg)
                    matched_bg.add(bi)
                    break

        if doc_cdxml or selection_cdxml:
            user_lims = [it for it in items if it.limiting or it.role == "limiting"]
            bg_lims = [(bi, bg) for bi, bg in enumerate(bg_items) if bi not in matched_bg and (bg.limiting or bg.role == "limiting")]
            if len(user_lims) == 1 and not user_lims[0].smiles and user_lims[0].mw is None and len(bg_lims) == 1:
                _merge_item_fields(user_lims[0], bg_lims[0][1])
                matched_bg.add(bg_lims[0][0])
            if not any(it.limiting or it.role in ("limiting", "reactant") for it in items):
                prep = [bg for bi, bg in enumerate(bg_items) if bi not in matched_bg and bg.role != "product"]
                items = prep + items
                matched_bg.update(bi for bi, bg in enumerate(bg_items) if bg.role != "product")
            if not any(it.role == "product" for it in items):
                for bi, bg in enumerate(bg_items):
                    if bi not in matched_bg and bg.role == "product":
                        items.append(bg)
                        matched_bg.add(bi)
    return items, scope_applied


# ------------------------------------------------------------------ 核心化学计量计算

def _fmt_mass(mg: float | None) -> str:
    if mg is None:
        return "\u2014"
    if mg >= 1000.0:
        g = mg / 1000.0
        return f"{g:.2f} g" if g < 100.0 else f"{g:.1f} g"
    return f"{mg:.2f} mg" if mg < 10.0 else f"{mg:.1f} mg"


def _fmt_volume(ml: float | None) -> str:
    if ml is None:
        return "\u2014"
    if ml < 0.1:
        ul = ml * 1000.0
        return f"{ul:.2f} \u00b5L" if ul < 10.0 else f"{ul:.1f} \u00b5L"
    return f"{ml:.2f} mL" if ml < 10.0 else f"{ml:.1f} mL"


def _fmt_mmol(val: float | None) -> str:
    if val is None:
        return "\u2014"
    if val < 0.01:
        return f"{val:.4f}"
    if val < 0.1:
        return f"{val:.3f}"
    return f"{val:.2f}" if val < 10.0 else f"{val:.1f}"


def _fmt_equiv(equiv: float | None, mol_pct: float | None = None) -> str:
    if equiv is None:
        return "\u2014"
    if mol_pct is not None and equiv < 0.5:
        s = f"{equiv:.4f}".rstrip("0").rstrip(".")
        return s if "." in s else f"{equiv:.2f}"
    return f"{equiv:.3f}".rstrip("0").rstrip(".") if equiv < 0.1 else f"{equiv:.2f}"


def _build_row_notes(
    item: StoichItemIR, *, is_product: bool = False, expected_yield_pct: float | None = None, expected_mass_mg: float | None = None
) -> str:
    parts: list[str] = []
    raw_notes = (item.notes or "").strip()
    notes_low = raw_notes.lower()
    if item.mol_pct is not None and "mol%" not in notes_low:
        parts.append(f"{item.mol_pct:g} mol%")
    if abs(item.purity - 100.0) > 1e-6 and f"{item.purity:g}%" not in notes_low:
        parts.append(f"{item.purity:g}% purity")
    if item.molarity is not None:
        m_pat = rf"(?<![0-9.]){re.escape(f'{item.molarity:g}')}\s*m\b"
        if not re.search(m_pat, notes_low):
            parts.append(f"{item.molarity:g} M")
    if item.density is not None and "g/ml" not in notes_low:
        parts.append(f"d = {item.density:g} g/mL")
    if is_product and expected_yield_pct is not None and expected_mass_mg is not None:
        parts.append(f"exp. ({expected_yield_pct:g}%): {_fmt_mass(expected_mass_mg)}")
    if raw_notes:
        parts.append(raw_notes)
    return "; ".join(parts)


def compute_stoichiometry(
    ir: StoichiometryIR, *, doc_cdxml: str = "", selection_cdxml: str | None = None, memory=None
) -> StoichiometryReport:
    """执行完整、高精度纯 Python 投料当量表计算并生成 Markdown 表。"""
    items, scope_applied = enrich_stoichiometry_items(ir, doc_cdxml=doc_cdxml, selection_cdxml=selection_cdxml, memory=memory)
    if not items:
        raise IRValidationError("未找到可用于计算投料表的物料，请提供 stoich_items 或先在 ChemDraw 中选中反应式。")

    warnings: list[str] = []
    lim_cands = [i for i, it in enumerate(items) if it.limiting or it.role == "limiting"]
    if len(lim_cands) > 1:
        warnings.append("检测到多个限制性反应物标记，已默认以首个为主底物。")
        lim_idx = lim_cands[0]
    elif len(lim_cands) == 1:
        lim_idx = lim_cands[0]
    else:
        non_aux = [i for i, it in enumerate(items) if it.role not in ("product", "solvent", "catalyst", "ligand", "additive")]
        non_prod = non_aux or [i for i, it in enumerate(items) if it.role not in ("product", "solvent")]
        if not non_prod:
            raise IRValidationError("未能确定限制性反应物（主底物）：物料列表中全为产物或溶剂。")
        lim_idx = non_prod[0]

    resolved = [resolve_species_mw(it) for it in items]
    lim_item = items[lim_idx]
    lim_mw, lim_formula, _, _ = resolved[lim_idx]
    lim_pfrac = lim_item.purity / 100.0
    lim_disp = lim_item.label or lim_item.name or lim_formula or "Limiting"

    n_lim: float | None = None
    lim_actual_mg: float | None = None
    lim_vol_ml: float | None = lim_item.volume_ml
    if lim_item.mmol is not None:
        n_lim = lim_item.mmol
    elif ir.scale_mmol is not None:
        n_lim = ir.scale_mmol
    elif lim_item.mass_mg is not None or ir.scale_mg is not None:
        lim_actual_mg = lim_item.mass_mg if lim_item.mass_mg is not None else ir.scale_mg
        if lim_mw is None:
            raise IRValidationError(f"限制性反应物「{lim_disp}」按质量定标，但离线无法解析其分子量，请补充 smiles 或 mw。")
        n_lim = (lim_actual_mg * lim_pfrac) / lim_mw
    elif lim_item.volume_ml is not None and lim_item.molarity is not None:
        n_lim = lim_item.volume_ml * lim_item.molarity
    elif lim_item.volume_ml is not None and lim_item.density is not None and lim_mw is not None:
        lim_actual_mg = lim_item.volume_ml * lim_item.density * 1000.0
        n_lim = (lim_actual_mg * lim_pfrac) / lim_mw
    else:
        raise IRValidationError(f"无法确定限制性反应物「{lim_disp}」的反应规模：请提供 scale（如 '0.5 mmol' 或 '100 mg'）。")

    if lim_actual_mg is None and lim_mw is not None:
        lim_actual_mg = (n_lim * lim_mw) / lim_pfrac
    elif lim_mw is None:
        warnings.append(f"限制性反应物「{lim_disp}」缺失分子量，无法计算称量质量。")
    if lim_vol_ml is None:
        if lim_item.molarity is not None:
            lim_vol_ml = n_lim / lim_item.molarity
        elif lim_item.density is not None and lim_actual_mg is not None:
            lim_vol_ml = lim_actual_mg / (1000.0 * lim_item.density)

    rows: list[StoichRow] = []
    product_rows: list[StoichRow] = []
    for idx, it in enumerate(items):
        mw, formula, smi, src = resolved[idx]
        disp = it.name or it.label or formula or f"Item {idx + 1}"
        if it.label and it.name and it.label.lower() != it.name.lower():
            disp = f"{it.name} ({it.label})" if len(it.label) <= 8 else it.label

        if idx == lim_idx:
            rows.append(StoichRow(
                name=it.name or disp, label=it.label, display_name=disp, role="limiting",
                role_display=_ROLE_DISPLAY["limiting"], limiting=True, smiles=smi, formula=formula,
                mw=mw, mw_source=src, equiv=1.0, mol_pct=it.mol_pct, mmol=n_lim,
                mass_mg=lim_actual_mg, pure_mass_mg=(n_lim * mw) if mw is not None else None,
                volume_ml=lim_vol_ml, density=it.density, purity=it.purity, molarity=it.molarity,
                notes=_build_row_notes(it),
            ))
            continue

        if it.role == "product":
            prod_eq = it.equiv if it.equiv is not None else 1.0
            theo_mmol = n_lim * prod_eq
            theo_mg = (theo_mmol * mw) if mw is not None else None
            if mw is None:
                warnings.append(f"产物「{disp}」缺失分子量，无法计算理论产量质量。")
            exp_mmol = theo_mmol * (ir.expected_yield_pct / 100.0) if ir.expected_yield_pct is not None else None
            exp_mg = (theo_mg * (ir.expected_yield_pct / 100.0)) if (ir.expected_yield_pct is not None and theo_mg is not None) else None
            product_rows.append(StoichRow(
                name=it.name or disp, label=it.label, display_name=disp, role="product",
                role_display=_ROLE_DISPLAY["product"], smiles=smi, formula=formula, mw=mw, mw_source=src,
                equiv=prod_eq, mmol=theo_mmol, mass_mg=theo_mg, pure_mass_mg=theo_mg,
                density=it.density, is_product=True, expected_mmol=exp_mmol, expected_mass_mg=exp_mg,
                notes=_build_row_notes(it, is_product=True, expected_yield_pct=ir.expected_yield_pct, expected_mass_mg=exp_mg),
            ))
            continue

        if it.role == "solvent" and it.equiv is None and it.mol_pct is None and it.mmol is None and it.mass_mg is None:
            rows.append(StoichRow(
                name=it.name or disp, label=it.label, display_name=disp, role="solvent",
                role_display=_ROLE_DISPLAY["solvent"], smiles=smi, formula=formula, mw=mw, mw_source=src,
                volume_ml=it.volume_ml, density=it.density, purity=it.purity, molarity=it.molarity,
                notes=_build_row_notes(it),
            ))
            continue

        pfrac = it.purity / 100.0
        eq_val: float | None = None
        n_i: float | None = None
        m_actual_mg: float | None = it.mass_mg
        vol_ml: float | None = it.volume_ml
        if it.mol_pct is not None:
            eq_val, n_i = it.mol_pct / 100.0, n_lim * (it.mol_pct / 100.0)
        elif it.equiv is not None:
            eq_val, n_i = it.equiv, n_lim * it.equiv
        elif it.mmol is not None:
            n_i, eq_val = it.mmol, it.mmol / n_lim
        elif it.mass_mg is not None and mw is not None:
            n_i = (it.mass_mg * pfrac) / mw
            eq_val = n_i / n_lim
        elif it.volume_ml is not None and it.molarity is not None:
            n_i = it.volume_ml * it.molarity
            eq_val = n_i / n_lim
        elif it.volume_ml is not None and it.density is not None and mw is not None:
            m_actual_mg = it.volume_ml * it.density * 1000.0
            n_i = (m_actual_mg * pfrac) / mw
            eq_val = n_i / n_lim
        else:
            eq_val, n_i = 1.0, n_lim
            warnings.append(f"物料「{disp}」未指定当量或用量，已默认按 1.0 equiv 计算。")

        pure_mg = (n_i * mw) if (n_i is not None and mw is not None) else None
        if m_actual_mg is None and pure_mg is not None:
            m_actual_mg = pure_mg / pfrac
        elif n_i is not None and mw is None and it.molarity is None:
            warnings.append(f"物料「{disp}」缺失分子量，无法计算称量质量。")
        if vol_ml is None and n_i is not None:
            if it.molarity is not None:
                vol_ml = n_i / it.molarity
            elif it.density is not None and m_actual_mg is not None:
                vol_ml = m_actual_mg / (1000.0 * it.density)

        rows.append(StoichRow(
            name=it.name or disp, label=it.label, display_name=disp, role=it.role,
            role_display=_ROLE_DISPLAY.get(it.role, it.role.capitalize()), smiles=smi, formula=formula,
            mw=mw, mw_source=src, equiv=eq_val, mol_pct=it.mol_pct, mmol=n_i,
            mass_mg=m_actual_mg, pure_mass_mg=pure_mg, volume_ml=vol_ml,
            density=it.density, purity=it.purity, molarity=it.molarity, notes=_build_row_notes(it),
        ))

    scale_disp = f"{_fmt_mmol(n_lim)} mmol" + (f" ({_fmt_mass(lim_actual_mg)})" if lim_actual_mg is not None else "")
    report = StoichiometryReport(
        limiting_name=lim_disp, scale_mmol=n_lim, scale_display=scale_disp,
        rows=rows + product_rows, product_rows=product_rows,
        expected_yield_pct=ir.expected_yield_pct, warnings=warnings,
        title=ir.title, style=ir.style, scope_applied=scope_applied,
    )
    report.markdown_table = format_stoichiometry_markdown(report, table_format=ir.table_format)
    return report


# ------------------------------------------------------------------ 输出 1：Markdown ELN 投料表

def _md_escape(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def format_stoichiometry_markdown(report: StoichiometryReport, table_format: str = "latex") -> str:
    """生成 ELN / Word / LaTeX 兼容的 Markdown 投料当量表。"""
    _ = table_format
    summary_parts = [f"Limiting Reagent: **{report.limiting_name}**", f"Scale: **{report.scale_display}**"]
    if report.product_rows:
        p0 = report.product_rows[0]
        theo = f"{_fmt_mass(p0.mass_mg)} ({_fmt_mmol(p0.mmol)} mmol)" if p0.mass_mg is not None else f"{_fmt_mmol(p0.mmol)} mmol"
        summary_parts.append(f"Theoretical Yield (100%): **{theo}**")
        if report.expected_yield_pct is not None and p0.expected_mmol is not None:
            exp = f"{_fmt_mass(p0.expected_mass_mg)} ({_fmt_mmol(p0.expected_mmol)} mmol)" if p0.expected_mass_mg is not None else f"{_fmt_mmol(p0.expected_mmol)} mmol"
            summary_parts.append(f"Expected Yield ({report.expected_yield_pct:g}%): **{exp}**")

    lines = [
        "**Stoichiometry Summary** \u2014 " + " | ".join(summary_parts),
        "",
        "| Compound | Role | MW (g/mol) | Equiv | mmol | Mass | Volume | Notes |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in report.rows:
        comp = f"{r.display_name}*" if r.limiting else r.display_name
        mw_txt = f"{r.mw:.2f}" if r.mw is not None else "\u2014"
        lines.append(
            f"| {_md_escape(comp)} | {_md_escape(r.role_display)} | {mw_txt} | "
            f"{_fmt_equiv(r.equiv, r.mol_pct)} | {_fmt_mmol(r.mmol)} | {_fmt_mass(r.mass_mg)} | "
            f"{_fmt_volume(r.volume_ml)} | {_md_escape(r.notes or chr(0x2014))} |"
        )

    foot = ["*Limiting reagent."]
    if report.product_rows:
        p0 = report.product_rows[0]
        if report.expected_yield_pct is not None and p0.expected_mass_mg is not None:
            foot.append(f"Product row shows theoretical yield (100%); expected ({report.expected_yield_pct:g}%): {_fmt_mass(p0.expected_mass_mg)} ({_fmt_mmol(p0.expected_mmol)} mmol).")
        else:
            foot.append("Product row shows theoretical yield (100%).")
    lines.extend(["", "*" + " ".join(foot) + "*"])
    return "\n".join(lines)


# ------------------------------------------------------------------ 输出 2：出版级纯黑白三线表 CDXML

_ID_PROTECT_RE = re.compile(r"^(?:\d+[A-Za-z']?|(?:INT|TS|SM|Cat|Prod|Sub)[-_\s]*\d+[A-Za-z']?)$")
_ASCII_NEG_RE = re.compile(r"(?:(?<=^)|(?<=[\s=(\[,;]))-(\d+(?:\.\d+)?)")


def _resolve_preset(style: str | StylePreset | None) -> StylePreset:
    if isinstance(style, StylePreset):
        return style
    return DEFAULT_STYLE if (style is None or not str(style).strip()) else get_style(style)


def _fmt_num(v: float) -> str:
    return f"{float(v):g}"


def _cell_runs(text: str, *, base_face: int = FACE_PLAIN, allow_formulas: bool = False) -> list[Run]:
    if not text:
        return []
    norm = _ASCII_NEG_RE.sub("\u2212\\1", text)
    if not allow_formulas:
        return [(norm, base_face)]
    out: list[Run] = []
    pos = 0
    for m in re.finditer(r"[^\s,;，；/]+", norm):
        s, e = m.span()
        if s > pos:
            out.append((norm[pos:s], base_face))
        tok = m.group(0)
        core, star = (tok[:-1], "*") if tok.endswith("*") else (tok, "")
        if not core or _ID_PROTECT_RE.fullmatch(core):
            out.append((tok, base_face))
        else:
            rr = rich_runs_detailed(core, base_face=base_face, formulas=True, italics=True, formula_mode="explicit", debold_cjk=True)
            out.extend(rr.runs or [(core, base_face)])
            if star:
                out.append((star, base_face))
        pos = e
    if pos < len(norm):
        out.append((norm[pos:], base_face))
    return out


def _measure_runs_pt(runs: list[Run], font_size: float, *, cap_font_id: int, cap_font_name: str) -> tuple[float, float]:
    if not runs:
        return (0.0, font_size)
    expanded = _expand_greek_nu_runs(runs, cap_font_id, GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID, debold_cjk=True)
    fnames = {FONT_ID: cap_font_name, CAPTION_FONT_ID: cap_font_name, GREEK_FONT_ID: GREEK_FONT_NAME, CJK_FONT_ID: CJK_FONT_NAME}
    specs = [(txt, face, fnames.get(fid, cap_font_name), font_size) for txt, face, fid in expanded]
    w, h = measure_runs(specs, default_font=cap_font_name, font_size=font_size)
    return max(2.0, w), max(font_size, h)


def _wrap_text_lines(
    text: str, max_w: float, font_size: float, *, cap_font_id: int, cap_font_name: str, allow_formulas: bool = False, max_lines: int = 2
) -> list[str]:
    """按真实渲染宽度将单元格文本安全折行为 <= max_lines 行，绝不溢出列宽。"""
    s = (text or "").strip()
    if not s:
        return [""]
    eff_limit = max(18.0, max_w / 1.10)
    def _w(cand: str) -> float:
        return _measure_runs_pt(_cell_runs(cand, allow_formulas=allow_formulas), font_size, cap_font_id=cap_font_id, cap_font_name=cap_font_name)[0]
    if _w(s) <= eff_limit:
        return [s]
    lines, rem = [], s
    for line_idx in range(max_lines):
        if _w(rem) <= eff_limit:
            lines.append(rem); break
        if line_idx == max_lines - 1:
            ell, lo, hi, best = "\u2026", 1, len(rem), 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if _w(rem[:mid].rstrip(" ,;-") + ell) <= eff_limit: best, lo = mid, mid + 1
                else: hi = mid - 1
            lines.append(rem[:best].rstrip(" ,;-") + ell); break
        lo, hi, fit = 1, len(rem), 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if _w(rem[:mid]) <= eff_limit: fit, lo = mid, mid + 1
            else: hi = mid - 1
        split_at = fit
        for sep in ("; ", ", ", " ", "-"):
            min_pos = 4 if sep == "-" else 1
            idx = rem.rfind(sep, min_pos, min(len(rem), fit + 1))
            if idx >= min_pos:
                split_at = idx + len(sep) if sep == "-" else idx; break
        if split_at == fit and len(rem) - split_at == 1 and split_at >= 4:
            split_at -= 1
        head = rem[:split_at].strip() or rem[:fit]
        rem = (rem[split_at:] if rem[:split_at].strip() else rem[fit:]).strip().lstrip(",;").strip()
        lines.append(head)
        if not rem: break
    return lines or [s]


def _pub_font_floor(preset: StylePreset) -> float:
    s_pub = float(preset.publisher_constraints.get("nominal_scale", 1.0))
    pub_min = float(preset.publisher_constraints.get("min_final_font_pt", 5.0))
    return max(7.0, math.ceil((pub_min / max(0.25, s_pub)) * 2.0 - 1e-9) / 2.0)


def _compute_widths_helper(
    col_defs, raw_rows, fs: float, eff_max_w: float, col_gap: float, side_pad: float, width_safety: float, cap_font_id: int, cap_font_name: str
) -> tuple[list[float], list[list[list[str]]], float]:
    nat_w: list[float] = []
    for ci, (_, hdr, _, allow_f, _, min_w) in enumerate(col_defs):
        w = max(min_w, _measure_runs_pt(_cell_runs(hdr, base_face=FACE_BOLD), fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)[0] * width_safety)
        for _, rvals in raw_rows:
            w = max(w, _measure_runs_pt(_cell_runs(rvals[ci], allow_formulas=allow_f), fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)[0] * width_safety)
        nat_w.append(w)
    avail = eff_max_w - 2.0 * side_pad - col_gap * max(0, len(col_defs) - 1)
    col_w = list(nat_w)
    if sum(col_w) > avail:
        w_idxs = [i for i, c in enumerate(col_defs) if c[4]]
        rem = avail - sum(col_w[i] for i, c in enumerate(col_defs) if not c[4])
        if rem >= sum(col_defs[i][5] for i in w_idxs) and w_idxs:
            cur_w = max(1.0, sum(col_w[i] for i in w_idxs))
            for i in w_idxs:
                col_w[i] = max(col_defs[i][5], min(col_w[i], rem * (col_w[i] / cur_w)))
            overflow = sum(col_w) - avail
            if overflow > 0.0:
                for i in sorted(w_idxs, key=lambda k: col_w[k] - col_defs[k][5], reverse=True):
                    take = min(max(0.0, col_w[i] - col_defs[i][5]), overflow)
                    col_w[i] -= take; overflow -= take
        else:
            for i in w_idxs: col_w[i] = col_defs[i][5]
    wrapped = [
        [_wrap_text_lines(rvals[ci], col_w[ci], fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name, allow_formulas=c[3], max_lines=2) if c[4] else [rvals[ci]] for ci, c in enumerate(col_defs)]
        for _, rvals in raw_rows
    ]
    return col_w, wrapped, 2.0 * side_pad + sum(col_w) + col_gap * max(0, len(col_defs) - 1)


def plan_stoichiometry_layout(
    report: StoichiometryReport, *, style: str | StylePreset | None = None,
    page_w: float = 540.0, page_h: float = 720.0, origin_x: float = 36.0, origin_y: float = 36.0,
    max_width: float = 468.0, start_id: int = 100, wrap_document: bool = True,
) -> StoichiometryLayout:
    """规划并渲染出版级 100% 纯黑白三线表 CDXML，返回 StoichiometryLayout(full_cdxml, rect, ...)。"""
    preset = _resolve_preset(style or report.style or None)
    cap_font_id, cap_font_name = caption_font_id_for_preset(preset), (preset.caption_font or preset.font_name or "Arial")
    font_floor = _pub_font_floor(preset)
    base_fs, min_fs = max(9.0, font_floor), max(7.0, font_floor)
    has_vol, has_notes = any(r.volume_ml is not None for r in report.rows), any(bool(r.notes) for r in report.rows)
    col_defs: list[tuple[str, str, str, bool, bool, float]] = [
        ("compound", "Compound", "Left", True, True, 84.0), ("role", "Role", "Left", False, False, 38.0),
        ("mw", "MW", "Right", False, False, 34.0), ("equiv", "Equiv", "Right", False, False, 30.0),
        ("mmol", "mmol", "Right", False, False, 32.0), ("mass", "Mass", "Right", False, False, 44.0),
    ]
    if has_vol: col_defs.append(("volume", "Volume", "Right", False, False, 40.0))
    if has_notes: col_defs.append(("notes", "Notes", "Left", False, True, 46.0))

    raw_rows: list[tuple[StoichRow, list[str]]] = []
    for r in report.rows:
        vals = [f"{r.display_name}*" if r.limiting else r.display_name, r.role_display, f"{r.mw:.2f}" if r.mw is not None else "\u2014", _fmt_equiv(r.equiv, r.mol_pct), _fmt_mmol(r.mmol), _fmt_mass(r.mass_mg)]
        if has_vol: vals.append(_fmt_volume(r.volume_ml))
        if has_notes: vals.append(r.notes or "\u2014")
        raw_rows.append((r, vals))

    eff_max_w = min(float(max_width), max(240.0, float(page_w) - 2.0 * float(origin_x)))
    col_gap, side_pad, width_safety = 9.0, 4.0, 1.12
    table_fs = base_fs
    col_widths, wrapped_rows, total_w = _compute_widths_helper(col_defs, raw_rows, table_fs, eff_max_w, col_gap, side_pad, width_safety, cap_font_id, cap_font_name)
    if total_w > eff_max_w + 0.5 and table_fs > min_fs:
        for cand_fs in (8.5, 8.0, 7.5, min_fs):
            if cand_fs < min_fs - 1e-4: continue
            table_fs, col_widths, wrapped_rows, total_w = (cand_fs, *_compute_widths_helper(col_defs, raw_rows, cand_fs, eff_max_w, col_gap, side_pad, width_safety, cap_font_id, cap_font_name))
            if total_w <= eff_max_w + 0.5: break
    if total_w > eff_max_w + 0.5 and len(col_defs) > 1:
        actual_cut = min(total_w - eff_max_w, max(0.0, (col_gap - 8.5) * (len(col_defs) - 1)))
        col_gap -= actual_cut / (len(col_defs) - 1); total_w -= actual_cut

    table_w = max(total_w, min(eff_max_w, max(total_w, 260.0)))
    left_x = max(float(origin_x), 0.5 * (float(page_w) - table_w))
    if left_x + table_w > page_w - float(origin_x) + 0.5: left_x = float(origin_x)
    right_x = left_x + table_w
    if table_w > total_w + 0.5: col_widths[0] += table_w - total_w
    col_edges: list[tuple[float, float]] = []
    cx = left_x + side_pad
    for w in col_widths:
        col_edges.append((cx, cx + w)); cx += w + col_gap

    thick_lw, thin_lw = round(max(1.2, preset.line_width * 1.8), 2), round(max(0.6, preset.line_width), 2)
    title_fs, footer_fs = max(table_fs + 1.0, min(10.5, font_floor + 1.5)), max(min_fs, min(8.5, table_fs - 0.5))
    line_step, single_row_h, header_h, rule_pad_v = round(table_fs * 1.32, 2), max(19.0, round(table_fs * 2.15, 2)), max(21.0, round(table_fs * 2.35, 2)), 5.0
    ids, body_parts = itertools.count(max(100, int(start_id))), []

    def _tag_xml(val: str) -> str:
        return f'<objecttag id="{next(ids)}" TagType="Unknown" Name="{STOICH_TAG_NAME}" Value="{escape(val)}"/>'

    def _add_line(y: float, lw: float, role_val: str, *, bold: bool = False, dashed: bool = False) -> None:
        lt = ' LineType="Dashed"' if dashed else (' LineType="Bold"' if bold else "")
        bw = f' BoldWidth="{_fmt_num(lw)}"' if bold else ""
        body_parts.append(
            f'<graphic id="{next(ids)}" BoundingBox="{_fmt(left_x)} {_fmt(y)} {_fmt(right_x)} {_fmt(y)}" '
            f'GraphicType="Line"{lt}{bw} LineWidth="{_fmt_num(lw)}">{_tag_xml(role_val)}</graphic>'
        )

    def _add_text(px: float, py: float, runs: list[Run], fs: float, just: str, role_val: str, plain: str) -> BBox:
        w, _ = _measure_runs_pt(runs, fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)
        l, ty, r, by = text_bbox_from_baseline(px, py, w, fs, justification=just, n_lines=1)
        inner = runs_to_cdxml(runs, cap_font_id, _fmt_num(fs), greek_font_id=GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID, debold_cjk=True)
        body_parts.append(
            f'<t id="{next(ids)}" p="{_fmt(px)} {_fmt(py)}" BoundingBox="{_fmt(l)} {_fmt(ty)} {_fmt(r)} {_fmt(by)}" '
            f'Justification="{just}" WordWrapWidth="{_wrap_width(plain, fs)}" InterpretChemically="no">{inner}{_tag_xml(role_val)}</t>'
        )
        return BBox(l, ty, r, by)

    meta_json = json.dumps(
        {"limiting": report.limiting_name, "scale_mmol": round(report.scale_mmol, 4), "row_count": len(report.rows), "expected_yield_pct": report.expected_yield_pct},
        ensure_ascii=False, separators=(",", ":"),
    )
    body_parts.append(f'<objecttag id="{next(ids)}" TagType="Unknown" Name="{STOICH_TAG_NAME}" Value="stoich_table"/>')
    body_parts.append(f'<objecttag id="{next(ids)}" TagType="Unknown" Name="{STOICH_META_TAG_NAME}" Value="{escape(meta_json, {chr(34): "&quot;"})}"/>')

    all_boxes: list[BBox] = []
    title_scale = report.scale_display.replace(" (", ", ").rstrip(")") if " (" in report.scale_display else report.scale_display
    title_txt = report.title or f"Stoichiometry Table ({title_scale})"
    t_box = _add_text(left_x, float(origin_y) + 0.80 * title_fs, _cell_runs(title_txt, base_face=FACE_BOLD), title_fs, "Left", "title", title_txt)
    all_boxes.append(t_box)

    top_rule_y = t_box.bottom + rule_pad_v + 1.5
    _add_line(top_rule_y, thick_lw, "rule_top", bold=True)
    all_boxes.append(BBox(left_x, top_rule_y, right_x, top_rule_y))

    hdr_py = top_rule_y + rule_pad_v + 0.80 * table_fs + 1.0
    hdr_bottom = hdr_py + 0.25 * table_fs
    for ci, (_, hdr_txt, just, _, _, _) in enumerate(col_defs):
        px = col_edges[ci][1] if just == "Right" else col_edges[ci][0]
        hb = _add_text(px, hdr_py, _cell_runs(hdr_txt, base_face=FACE_BOLD), table_fs, just, "header", hdr_txt)
        all_boxes.append(hb)
        hdr_bottom = max(hdr_bottom, hb.bottom)

    mid_rule_y = max(top_rule_y + header_h, hdr_bottom + rule_pad_v + 0.5)
    _add_line(mid_rule_y, thin_lw, "rule_mid")
    all_boxes.append(BBox(left_x, mid_rule_y, right_x, mid_rule_y))
    cur_y = mid_rule_y

    drew_prod_sep = False
    for r_idx, (row_obj, _) in enumerate(raw_rows):
        if row_obj.is_product and not drew_prod_sep and r_idx > 0:
            _add_line(cur_y, thin_lw, "rule_sep", dashed=True)
            all_boxes.append(BBox(left_x, cur_y, right_x, cur_y))
            drew_prod_sep = True
        row_lns = wrapped_rows[r_idx]
        max_lns = max(len(lns) for lns in row_lns)
        first_py = cur_y + rule_pad_v + 0.80 * table_fs
        row_bottom = first_py + (max_lns - 1) * line_step + 0.25 * table_fs
        for ci, (_, _, just, allow_f, _, _) in enumerate(col_defs):
            px = col_edges[ci][1] if just == "Right" else col_edges[ci][0]
            for li, ln_txt in enumerate(row_lns[ci]):
                if not ln_txt:
                    continue
                cb = _add_text(px, first_py + li * line_step, _cell_runs(ln_txt, allow_formulas=allow_f), table_fs, just, "cell", ln_txt)
                all_boxes.append(cb)
                row_bottom = max(row_bottom, cb.bottom)
        cur_y += max(single_row_h + (max_lns - 1) * line_step, (row_bottom - cur_y) + rule_pad_v)

    bot_rule_y = cur_y
    _add_line(bot_rule_y, thick_lw, "rule_bot", bold=True)
    all_boxes.append(BBox(left_x, bot_rule_y, right_x, bot_rule_y))

    foot_parts = ["*Limiting reagent."]
    if report.product_rows:
        p0 = report.product_rows[0]
        if p0.mass_mg is not None:
            foot_parts.append(f"Theo. yield (100%): {_fmt_mass(p0.mass_mg)} ({_fmt_mmol(p0.mmol)} mmol).")
        if report.expected_yield_pct is not None and p0.expected_mass_mg is not None:
            foot_parts.append(f"Exp. ({report.expected_yield_pct:g}%): {_fmt_mass(p0.expected_mass_mg)}.")
    foot_lines = _wrap_text_lines(" ".join(foot_parts), table_w, footer_fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name, max_lines=2)
    foot_py0, foot_step = bot_rule_y + rule_pad_v + 0.80 * footer_fs + 1.0, round(footer_fs * 1.32, 2)
    for fi, fln in enumerate(foot_lines):
        all_boxes.append(_add_text(left_x, foot_py0 + fi * foot_step, _cell_runs(fln), footer_fs, "Left", "footer", fln))

    overall = all_boxes[0]
    for bx in all_boxes[1:]:
        overall = overall.union(bx)

    grp_xml = (
        f'<group id="{next(ids)}" BoundingBox="{_fmt(overall.left)} {_fmt(overall.top)} {_fmt(overall.right)} {_fmt(overall.bottom)}">'
        + "".join(body_parts)
        + "</group>"
    )
    if not wrap_document:
        return StoichiometryLayout(grp_xml, Rect(overall.left, overall.top, overall.right, overall.bottom), len(report.rows), list(report.warnings), {"table_width": round(table_w, 2), "font_size": table_fs})

    hp = max(1, math.ceil((overall.bottom + float(origin_x)) / max(100.0, float(page_h))))
    full_cdxml = wrap_cdxml_document(grp_xml, preset, page_w=page_w, page_h=max(page_h, hp * page_h), width_pages=1, height_pages=hp, drawing_space="poster")
    return StoichiometryLayout(
        full_cdxml=full_cdxml, rect=Rect(overall.left, overall.top, overall.right, overall.bottom),
        row_count=len(report.rows), warnings=list(report.warnings),
        meta={"table_width": round(table_w, 2), "font_size": table_fs, "limiting_name": report.limiting_name, "scale_mmol": round(report.scale_mmol, 4)},
    )


def build_stoichiometry_cdxml(
    report: StoichiometryReport, *, style: str | StylePreset | None = None, page_w: float = 540.0,
    origin_x: float = 36.0, origin_y: float = 36.0, max_width: float = 468.0, start_id: int = 100, wrap_document: bool = True,
) -> str:
    """快捷入口：直接构建出版级纯黑白三线表完整 CDXML 字符串。"""
    return plan_stoichiometry_layout(
        report, style=style, page_w=page_w, origin_x=origin_x, origin_y=origin_y,
        max_width=max_width, start_id=start_id, wrap_document=wrap_document,
    ).full_cdxml
