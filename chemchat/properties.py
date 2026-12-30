"""SI 理化性质一键标注引擎（Hill 分子式、MW、Exact Mass、HRMS、DOM 防重标注、汇总表）。

遵循全局架构约束：
  1. 完整保留原 CDXML 的 <?xml ...?> 声明与 <!DOCTYPE CDXML ...> 头；
  2. 新增节点（<t>、<objecttag>）严格扫描全文档最大数值 id，从 max_id + 1 递增分配；
  3. 严禁修改 <CDXML> 根节点属性，保留未知属性与非 ChemChatSIProp <objecttag>；
  4. 通过 <objecttag TagType="Unknown" Name="ChemChatSIProp" Value="frag:<id>"/> 防重原地替换，
     并支持 ChemDraw 重编号后的几何回退匹配；
  5. 含 R/Ar/通用基团或 <bracketedgroup>/<crossingbond> 聚合物优雅跳过，不崩溃。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import xml.etree.ElementTree as ET

from .ir import DEFAULT_PROPERTY_FIELDS, PropertiesIR
from .model import Rect
from .selfcheck import (
    _SCALE,
    _SITE_NODE_TYPES,
    _SYMBOLS,
    _WEDGE,
    _detect_site_label,
    _node_text,
    top_fragments,
)
from .style_apply import (
    element_bbox,
    extract_xml_header,
    max_numeric_id,
    parse_floats,
    resolve_target_elements,
    serialize_cdxml,
)
from .tidy import text_width

ELECTRON_MASS = 0.000548579909
SI_TAG_NAME = "ChemChatSIProp"
SI_TAG_PREFIX = "frag:"
MARGIN = 36.0

# NIST 高精度单同位素质量（Da）
_MONO_MASS: dict[str, float] = {
    "H": 1.0078250322,
    "D": 2.0141017781,
    "T": 3.0160492813,
    "He": 4.0026032541,
    "Li": 7.0160034366,
    "Be": 9.012183065,
    "B": 11.00930536,
    "C": 12.0,
    "N": 14.0030740044,
    "O": 15.9949146196,
    "F": 18.9984031627,
    "Ne": 19.9924401762,
    "Na": 22.9897692820,
    "Mg": 23.985041697,
    "Al": 26.98153853,
    "Si": 27.976926535,
    "P": 30.9737619984,
    "S": 31.9720711744,
    "Cl": 34.968852682,
    "Ar": 39.9623831237,
    "K": 38.9637064864,
    "Ca": 39.962590863,
    "Sc": 44.95590828,
    "Ti": 47.94794198,
    "V": 50.94395704,
    "Cr": 51.94050623,
    "Mn": 54.93804391,
    "Fe": 55.93493633,
    "Co": 58.93319429,
    "Ni": 57.93534241,
    "Cu": 62.92959772,
    "Zn": 63.92914201,
    "Ga": 68.9255735,
    "Ge": 73.92117776,
    "As": 74.92159457,
    "Se": 79.9165218,
    "Br": 78.9183376,
    "Kr": 83.91149773,
    "Rb": 84.91178974,
    "Sr": 87.9056125,
    "Y": 88.9058403,
    "Zr": 89.9046977,
    "Nb": 92.906373,
    "Mo": 97.90540482,
    "Ru": 101.9043441,
    "Rh": 102.905498,
    "Pd": 105.9034804,
    "Ag": 106.9050916,
    "Cd": 113.90336509,
    "In": 114.90387877,
    "Sn": 119.90220163,
    "Sb": 120.903812,
    "Te": 129.90622275,
    "I": 126.904473,
    "Xe": 131.90415509,
    "Cs": 132.90545196,
    "Ba": 137.905247,
    "La": 138.9063563,
    "Ce": 139.905443,
    "Pt": 194.9647917,
    "Au": 196.96656879,
    "Hg": 201.9706434,
    "Pb": 207.9766525,
    "Bi": 208.9803991,
}

# IUPAC 标准平均原子量（Da）
_AVG_MASS: dict[str, float] = {
    "H": 1.008,
    "D": 2.0141017781,
    "T": 3.0160492813,
    "He": 4.002602,
    "Li": 6.94,
    "Be": 9.0121831,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998403163,
    "Ne": 20.1797,
    "Na": 22.98976928,
    "Mg": 24.305,
    "Al": 26.9815385,
    "Si": 28.085,
    "P": 30.973761998,
    "S": 32.06,
    "Cl": 35.45,
    "Ar": 39.948,
    "K": 39.0983,
    "Ca": 40.078,
    "Sc": 44.955908,
    "Ti": 47.867,
    "V": 50.9415,
    "Cr": 51.9961,
    "Mn": 54.938044,
    "Fe": 55.845,
    "Co": 58.933194,
    "Ni": 58.6934,
    "Cu": 63.546,
    "Zn": 65.38,
    "Ga": 69.723,
    "Ge": 72.630,
    "As": 74.921595,
    "Se": 78.971,
    "Br": 79.904,
    "Kr": 83.798,
    "Rb": 85.4678,
    "Sr": 87.62,
    "Y": 88.90584,
    "Zr": 91.224,
    "Nb": 92.90637,
    "Mo": 95.95,
    "Ru": 101.07,
    "Rh": 102.90550,
    "Pd": 106.42,
    "Ag": 107.8682,
    "Cd": 112.414,
    "In": 114.818,
    "Sn": 118.710,
    "Sb": 121.760,
    "Te": 127.60,
    "I": 126.90447,
    "Xe": 131.293,
    "Cs": 132.90545196,
    "Ba": 137.327,
    "Pt": 195.084,
    "Au": 196.966569,
    "Hg": 200.592,
    "Pb": 207.2,
    "Bi": 208.98040,
}

# 加合离子规格：(mult_M, delta_atoms, charge)
_ADDUCT_SPECS: dict[str, tuple[int, dict[str, int], int]] = {
    "[M+H]+": (1, {"H": 1}, 1),
    "[M+Na]+": (1, {"Na": 1}, 1),
    "[M+K]+": (1, {"K": 1}, 1),
    "[M+NH4]+": (1, {"N": 1, "H": 4}, 1),
    "[M-H]-": (1, {"H": -1}, -1),
    "[M+Cl]-": (1, {"Cl": 1}, -1),
    "[M+HCOO]-": (1, {"C": 1, "H": 1, "O": 2}, -1),
    "[M+OAc]-": (1, {"C": 2, "H": 3, "O": 2}, -1),
    "[M+2H]2+": (1, {"H": 2}, 2),
    "[2M+H]+": (2, {"H": 1}, 1),
    "[2M+Na]+": (2, {"Na": 1}, 1),
    "[M]+": (1, {}, 1),
    "[M]-": (1, {}, -1),
}

_SKIP_NODE_TYPES = _SITE_NODE_TYPES | frozenset({
    "AnonymousAlternativeGroup",
    "NamedAlternativeGroup",
    "ElementList",
    "ElementListNickname",
    "PolymerBead",
    "MultiAttachment",
})

_VAR_LABEL_RE = re.compile(r"^(?:R\d*|R'+|X|Ar|\*|Het|PG|LG|EWG|EDG)$")

_NICKNAME_TRANS = str.maketrans({
    "\u2080": "0", "\u2081": "1", "\u2082": "2", "\u2083": "3", "\u2084": "4",
    "\u2085": "5", "\u2086": "6", "\u2087": "7", "\u2088": "8", "\u2089": "9",
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
})


def _normalize_nickname_label(label: str) -> str:
    return (label or "").strip().translate(_NICKNAME_TRANS)


_SINGLE_ATOM_LABELS = frozenset({"Me", "OH", "HO", "SH", "HS", "NH2", "H2N"})

# 常见无内嵌 <fragment> 的缩写基团（用 [*] 表示连接位点，含常见反向/保护基写法）
_NICKNAME_SMILES: dict[str, str] = {
    "Me": "[*]C",
    "Et": "[*]CC",
    "nPr": "[*]CCC",
    "n-Pr": "[*]CCC",
    "Pr": "[*]CCC",
    "iPr": "[*]C(C)C",
    "i-Pr": "[*]C(C)C",
    "nBu": "[*]CCCC",
    "n-Bu": "[*]CCCC",
    "Bu": "[*]CCCC",
    "iBu": "[*]CC(C)C",
    "i-Bu": "[*]CC(C)C",
    "sBu": "[*]C(C)CC",
    "s-Bu": "[*]C(C)CC",
    "tBu": "[*]C(C)(C)C",
    "t-Bu": "[*]C(C)(C)C",
    "Cy": "[*]C1CCCCC1",
    "OMe": "[*]OC",
    "MeO": "[*]OC",
    "OEt": "[*]OCC",
    "EtO": "[*]OCC",
    "OH": "[*]O",
    "HO": "[*]O",
    "SH": "[*]S",
    "HS": "[*]S",
    "SMe": "[*]SC",
    "MeS": "[*]SC",
    "NH2": "[*]N",
    "H2N": "[*]N",
    "NMe2": "[*]N(C)C",
    "Me2N": "[*]N(C)C",
    "NEt2": "[*]N(CC)CC",
    "Et2N": "[*]N(CC)CC",
    "Ph": "[*]c1ccccc1",
    "OPh": "[*]Oc1ccccc1",
    "PhO": "[*]Oc1ccccc1",
    "Bn": "[*]Cc1ccccc1",
    "OBn": "[*]OCc1ccccc1",
    "BnO": "[*]OCc1ccccc1",
    "NHBn": "[*]NCc1ccccc1",
    "BnHN": "[*]NCc1ccccc1",
    "Ac": "[*]C(=O)C",
    "OAc": "[*]OC(=O)C",
    "AcO": "[*]OC(=O)C",
    "NHAc": "[*]NC(=O)C",
    "AcHN": "[*]NC(=O)C",
    "Bz": "[*]C(=O)c1ccccc1",
    "OBz": "[*]OC(=O)c1ccccc1",
    "BzO": "[*]OC(=O)c1ccccc1",
    "Piv": "[*]C(=O)C(C)(C)C",
    "OPiv": "[*]OC(=O)C(C)(C)C",
    "PivO": "[*]OC(=O)C(C)(C)C",
    "Tfa": "[*]C(=O)C(F)(F)F",
    "NHTfa": "[*]NC(=O)C(F)(F)F",
    "TfaHN": "[*]NC(=O)C(F)(F)F",
    "Boc": "[*]C(=O)OC(C)(C)C",
    "NHBoc": "[*]NC(=O)OC(C)(C)C",
    "BocHN": "[*]NC(=O)OC(C)(C)C",
    "Cbz": "[*]C(=O)OCc1ccccc1",
    "NHCbz": "[*]NC(=O)OCc1ccccc1",
    "CbzHN": "[*]NC(=O)OCc1ccccc1",
    "BnO2CHN": "[*]NC(=O)OCc1ccccc1",
    "Fmoc": "[*]C(=O)OCC1c2ccccc2-c2ccccc12",
    "NHFmoc": "[*]NC(=O)OCC1c2ccccc2-c2ccccc12",
    "FmocHN": "[*]NC(=O)OCC1c2ccccc2-c2ccccc12",
    "CF3": "[*]C(F)(F)F",
    "F3C": "[*]C(F)(F)F",
    "OCF3": "[*]OC(F)(F)F",
    "F3CO": "[*]OC(F)(F)F",
    "CN": "[*]C#N",
    "NC": "[*]C#N",
    "NO2": "[*][N+](=O)[O-]",
    "O2N": "[*][N+](=O)[O-]",
    "CHO": "[*]C=O",
    "OHC": "[*]C=O",
    "COOH": "[*]C(=O)O",
    "HOOC": "[*]C(=O)O",
    "CO2H": "[*]C(=O)O",
    "HO2C": "[*]C(=O)O",
    "COOMe": "[*]C(=O)OC",
    "MeOOC": "[*]C(=O)OC",
    "CO2Me": "[*]C(=O)OC",
    "MeO2C": "[*]C(=O)OC",
    "COOEt": "[*]C(=O)OCC",
    "EtOOC": "[*]C(=O)OCC",
    "CO2Et": "[*]C(=O)OCC",
    "EtO2C": "[*]C(=O)OCC",
    "CO2tBu": "[*]C(=O)OC(C)(C)C",
    "CO2t-Bu": "[*]C(=O)OC(C)(C)C",
    "COOtBu": "[*]C(=O)OC(C)(C)C",
    "tBuO2C": "[*]C(=O)OC(C)(C)C",
    "t-BuO2C": "[*]C(=O)OC(C)(C)C",
    "CONH2": "[*]C(=O)N",
    "H2NOC": "[*]C(=O)N",
    "CONMe2": "[*]C(=O)N(C)C",
    "Me2NOC": "[*]C(=O)N(C)C",
    "B(OH)2": "[*]B(O)O",
    "(HO)2B": "[*]B(O)O",
    "Bpin": "[*]B1OC(C)(C)C(C)(C)O1",
    "SO3H": "[*]S(=O)(=O)O",
    "HO3S": "[*]S(=O)(=O)O",
    "SO2NH2": "[*]S(=O)(=O)N",
    "H2NO2S": "[*]S(=O)(=O)N",
    "Ms": "[*]S(=O)(=O)C",
    "OMs": "[*]OS(=O)(=O)C",
    "MsO": "[*]OS(=O)(=O)C",
    "NHMs": "[*]NS(=O)(=O)C",
    "MsHN": "[*]NS(=O)(=O)C",
    "SO2Me": "[*]S(=O)(=O)C",
    "Ts": "[*]S(=O)(=O)c1ccc(C)cc1",
    "OTs": "[*]OS(=O)(=O)c1ccc(C)cc1",
    "TsO": "[*]OS(=O)(=O)c1ccc(C)cc1",
    "NHTs": "[*]NS(=O)(=O)c1ccc(C)cc1",
    "TsHN": "[*]NS(=O)(=O)c1ccc(C)cc1",
    "Tf": "[*]S(=O)(=O)C(F)(F)F",
    "OTf": "[*]OS(=O)(=O)C(F)(F)F",
    "TfO": "[*]OS(=O)(=O)C(F)(F)F",
    "TMS": "[*][Si](C)(C)C",
    "OTMS": "[*]O[Si](C)(C)C",
    "TMSO": "[*]O[Si](C)(C)C",
    "TBS": "[*][Si](C)(C)C(C)(C)C",
    "TBDMS": "[*][Si](C)(C)C(C)(C)C",
    "OTBS": "[*]O[Si](C)(C)C(C)(C)C",
    "TBSO": "[*]O[Si](C)(C)C(C)(C)C",
    "OTBDMS": "[*]O[Si](C)(C)C(C)(C)C",
    "TBDMSO": "[*]O[Si](C)(C)C(C)(C)C",
}


@dataclass
class HRMSResult:
    adduct: str
    ion_formula_plain: str
    ion_formula_runs: list[tuple[str, int]]
    ion_formula_latex: str
    mz: float
    charge: int


@dataclass
class FragmentPropertyResult:
    frag_id: str
    name: str
    smiles: str
    formula_plain: str
    formula_runs: list[tuple[str, int]]
    formula_latex: str
    charge: int
    mw: float
    exact_mass: float
    hrms: list[HRMSResult] = field(default_factory=list)
    iupac: str = ""
    annotation_id: str = ""
    action: str = "computed"             # "annotated" | "replaced" | "computed"

    def to_dict(self) -> dict:
        return {
            "frag_id": self.frag_id,
            "name": self.name,
            "smiles": self.smiles,
            "formula": self.formula_plain,
            "formula_latex": self.formula_latex,
            "charge": self.charge,
            "mw": round(self.mw, 2),
            "exact_mass": round(self.exact_mass, 4),
            "hrms": [
                {
                    "adduct": h.adduct,
                    "ion_formula": h.ion_formula_plain,
                    "ion_formula_latex": h.ion_formula_latex,
                    "mz": round(h.mz, 4),
                    "charge": h.charge,
                }
                for h in self.hrms
            ],
            "iupac": self.iupac,
            "annotation_id": self.annotation_id,
            "action": self.action,
        }


@dataclass
class SkippedFragment:
    frag_id: str
    reason: str

    def to_dict(self) -> dict:
        return {"frag_id": self.frag_id, "reason": self.reason}


@dataclass
class PropertiesReport:
    cdxml: str
    scope_applied: str
    results: list[FragmentPropertyResult] = field(default_factory=list)
    skipped: list[SkippedFragment] = field(default_factory=list)
    annotated: int = 0
    replaced: int = 0
    markdown_table: str = ""
    warnings: list[str] = field(default_factory=list)


def _fmt(v: float) -> str:
    return f"{v:.2f}"


def _fmt_num(v: float) -> str:
    return f"{v:g}"


def _mono_mass(sym: str) -> float:
    if sym in _MONO_MASS:
        return _MONO_MASS[sym]
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    if sym == "D":
        return float(pt.GetMassForIsotope(1, 2))
    if sym == "T":
        return float(pt.GetMassForIsotope(1, 3))
    z = pt.GetAtomicNumber(sym)
    return float(pt.GetMostCommonIsotopeMass(z))


def _avg_mass(sym: str) -> float:
    if sym in _AVG_MASS:
        return _AVG_MASS[sym]
    from rdkit import Chem
    pt = Chem.GetPeriodicTable()
    if sym == "D":
        return float(pt.GetMassForIsotope(1, 2))
    if sym == "T":
        return float(pt.GetMassForIsotope(1, 3))
    return float(pt.GetAtomicWeight(sym))


def _charge_suffix(charge: int) -> str:
    if charge == 0:
        return ""
    mag = str(abs(charge)) if abs(charge) > 1 else ""
    sign = "+" if charge > 0 else "-"
    return mag + sign


def hill_formula_parts(counts: dict[str, int], charge: int = 0) -> tuple[str, list[tuple[str, int]], str]:
    """按 Hill System 生成分子式，返回 (纯文本, CDXML runs[(text, face)], LaTeX \\mathrm{...})。"""
    pos = {k: v for k, v in counts.items() if v > 0}
    if not pos:
        return "", [], ""

    if "C" in pos:
        order: list[str] = ["C"]
        if "H" in pos:
            order.append("H")
        rest = sorted(k for k in pos if k not in ("C", "H"))
        order.extend(rest)
    else:
        order = sorted(pos.keys())

    plain_parts: list[str] = []
    runs: list[tuple[str, int]] = []
    latex_parts: list[str] = []

    for sym in order:
        cnt = pos[sym]
        plain_parts.append(sym)
        runs.append((sym, 0))
        latex_parts.append(sym)
        if cnt > 1:
            cnt_s = str(cnt)
            plain_parts.append(cnt_s)
            runs.append((cnt_s, 32))
            latex_parts.append(f"_{{{cnt_s}}}")

    chg_s = _charge_suffix(charge)
    if chg_s:
        plain_parts.append(chg_s)
        runs.append((chg_s, 64))
        latex_parts.append(f"^{{{chg_s}}}")

    plain = "".join(plain_parts)
    latex = r"\mathrm{" + "".join(latex_parts) + "}"
    return plain, runs, latex


def compute_masses_from_mol(mol) -> tuple[dict[str, int], float, float, float, int]:
    """基于 RDKit Mol 计算元素计数、MW、中性原子单同位素总质量、分子精确质量及净电荷。"""
    from rdkit import Chem

    mol_h = Chem.AddHs(mol)
    pt = Chem.GetPeriodicTable()
    counts: dict[str, int] = {}
    mw = 0.0
    atoms_mono = 0.0
    mol_charge = 0

    for atom in mol_h.GetAtoms():
        z = atom.GetAtomicNum()
        iso = atom.GetIsotope()
        mol_charge += atom.GetFormalCharge()
        if z == 1 and iso == 2:
            sym = "D"
        elif z == 1 and iso == 3:
            sym = "T"
        else:
            sym = atom.GetSymbol()

        counts[sym] = counts.get(sym, 0) + 1
        if iso and z > 0 and sym not in ("D", "T"):
            m_iso = float(pt.GetMassForIsotope(z, iso))
            mw += m_iso
            atoms_mono += m_iso
        else:
            mw += _avg_mass(sym)
            atoms_mono += _mono_mass(sym)

    exact_mass = atoms_mono - mol_charge * ELECTRON_MASS
    return counts, mw, atoms_mono, exact_mass, mol_charge


def compute_hrms(
    counts: dict[str, int],
    atoms_mono_mass: float,
    mol_charge: int,
    adducts: list[str],
) -> list[HRMSResult]:
    """计算指定加合离子的 HRMS m/z（严格扣除/加上电子质量 m_e = 0.00054858 Da）。"""
    out: list[HRMSResult] = []
    if mol_charge != 0:
        sign = "+" if mol_charge > 0 else "-"
        mag = str(abs(mol_charge)) if abs(mol_charge) > 1 else ""
        label = f"[M]{mag}{sign}"
        mz = (atoms_mono_mass - mol_charge * ELECTRON_MASS) / abs(mol_charge)
        plain, runs, latex = hill_formula_parts(counts, mol_charge)
        out.append(HRMSResult(label, plain, runs, latex, mz, mol_charge))
        return out

    for add in adducts:
        spec = _ADDUCT_SPECS.get(add)
        if spec is None:
            continue
        mult_m, delta, z = spec
        ion_counts: dict[str, int] = {}
        for k, v in counts.items():
            ion_counts[k] = v * mult_m
        valid = True
        delta_mass = 0.0
        for sym, dv in delta.items():
            ion_counts[sym] = ion_counts.get(sym, 0) + dv
            if ion_counts[sym] < 0:
                valid = False
                break
            delta_mass += dv * _mono_mass(sym)
        if not valid:
            continue

        mz = (mult_m * atoms_mono_mass + delta_mass - z * ELECTRON_MASS) / abs(z)
        plain, runs, latex = hill_formula_parts(ion_counts, z)
        out.append(HRMSResult(add, plain, runs, latex, mz, z))
    return out


def _collect_polymer_ids(root: ET.Element) -> set[str]:
    """收集文档中属于聚合物括号/交叉键的所有对象 ID。"""
    ids: set[str] = set()
    for bg in root.iter("bracketedgroup"):
        for bid in (bg.get("BracketedObjectIDs") or "").split():
            ids.add(bid)
        if bg.get("id"):
            ids.add(str(bg.get("id")))
        for cb in bg.iter("crossingbond"):
            if cb.get("BondID"):
                ids.add(str(cb.get("BondID")))
            if cb.get("InnerAtomID"):
                ids.add(str(cb.get("InnerAtomID")))
    for cb in root.iter("crossingbond"):
        if cb.get("BondID"):
            ids.add(str(cb.get("BondID")))
    return ids


def _bond_order_enum(order_str: str):
    from rdkit import Chem
    if order_str == "1.5":
        return Chem.BondType.AROMATIC
    try:
        o = int(float(order_str))
    except ValueError:
        o = 1
    return {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
    }.get(o, Chem.BondType.SINGLE)


def _graft_nickname(rw, attach_idx: int, label: str) -> bool:
    """将常见有机缩写（如 OMe、tBu、CO2Me、BocHN、OCF3、B(OH)2）通过 RDKit 接枝到 attach_idx。"""
    from rdkit import Chem

    smi = _NICKNAME_SMILES.get(_normalize_nickname_label(label))
    if not smi:
        return False
    sub = Chem.MolFromSmiles(smi)
    if sub is None:
        return False

    dummy_idx = None
    real_nbr = None
    bond_order = Chem.BondType.SINGLE
    for atom in sub.GetAtoms():
        if atom.GetAtomicNum() == 0:
            nbrs = atom.GetNeighbors()
            if len(nbrs) != 1:
                return False
            dummy_idx = atom.GetIdx()
            real_nbr = nbrs[0].GetIdx()
            bond_order = sub.GetBondBetweenAtoms(dummy_idx, real_nbr).GetBondType()
            break
    if dummy_idx is None or real_nbr is None:
        return False

    idx_map: dict[int, int] = {}
    for atom in sub.GetAtoms():
        i = atom.GetIdx()
        if i == dummy_idx:
            continue
        na = Chem.Atom(atom.GetAtomicNum())
        na.SetFormalCharge(atom.GetFormalCharge())
        na.SetIsotope(atom.GetIsotope())
        na.SetNumRadicalElectrons(atom.GetNumRadicalElectrons())
        idx_map[i] = rw.AddAtom(na)

    for b in sub.GetBonds():
        a1, a2 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if a1 == dummy_idx or a2 == dummy_idx:
            continue
        rw.AddBond(idx_map[a1], idx_map[a2], b.GetBondType())

    rw.AddBond(attach_idx, idx_map[real_nbr], bond_order)
    return True


def _expand_nested_fragment(
    sub_frag: ET.Element,
    rw,
    ext_neighbors: list[tuple[int, object]],
) -> bool:
    """展平内嵌在 Nickname <n> 下的子 <fragment>，并接回外部键。"""
    from rdkit import Chem

    sub_idx: dict[str, int] = {}
    ext_point_id: str | None = None
    sub_nodes = sub_frag.findall("n")
    for sn in sub_nodes:
        sid = sn.get("id") or ""
        nt = (sn.get("NodeType") or "").strip()
        z_raw = sn.get("Element", "6")
        if nt == "ExternalConnectionPoint" or z_raw == "0":
            ext_point_id = sid
            continue
        if sn.find("fragment") is not None:
            return False
        try:
            z = int(z_raw)
        except ValueError:
            return False
        if z < 1 or z > len(_SYMBOLS):
            return False
        atom = Chem.Atom(z)
        atom.SetFormalCharge(int(sn.get("Charge", "0") or 0))
        iso = int(sn.get("Isotope", "0") or 0)
        if iso > 0:
            atom.SetIsotope(iso)
        sub_idx[sid] = rw.AddAtom(atom)

    attach_target: int | None = None
    attach_order = Chem.BondType.SINGLE
    for sb in sub_frag.findall("b"):
        a_id, b_id = sb.get("B") or "", sb.get("E") or ""
        bo = _bond_order_enum(sb.get("Order", "1"))
        if ext_point_id and a_id == ext_point_id and b_id in sub_idx:
            attach_target = sub_idx[b_id]
            attach_order = bo
        elif ext_point_id and b_id == ext_point_id and a_id in sub_idx:
            attach_target = sub_idx[a_id]
            attach_order = bo
        elif a_id in sub_idx and b_id in sub_idx:
            rw.AddBond(sub_idx[a_id], sub_idx[b_id], bo)

    if attach_target is None:
        if sub_nodes and (sub_nodes[0].get("id") or "") in sub_idx:
            attach_target = sub_idx[sub_nodes[0].get("id") or ""]
        else:
            return False

    for ext_atom_idx, ext_order in ext_neighbors:
        final_order = ext_order if ext_order != Chem.BondType.SINGLE else attach_order
        rw.AddBond(ext_atom_idx, attach_target, final_order)
    return True


def _apply_2d_stereo(
    mol,
    coords: dict[int, tuple[float, float]],
    wedge_bonds: list[tuple[int, int, int]],
):
    """将 2D 坐标与楔形/虚线键写入分子并感知 R/S 与 E/Z 立体化学。"""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(False)
    for idx in range(mol.GetNumAtoms()):
        x, y = coords.get(idx, (0.0, 0.0))
        conf.SetAtomPosition(idx, Point3D(x, y, 0.0))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)

    for begin_idx, end_idx, flag in wedge_bonds:
        b = mol.GetBondBetweenAtoms(begin_idx, end_idx)
        if b is None:
            continue
        # RDKit 约定：BondDir 总是从 BeginAtom 指向 EndAtom
        if b.GetBeginAtomIdx() != begin_idx:
            # 键在 RWMol 中的方向与楔形窄端相反时，无法用单一 BondDir 表示，
            # 通过写 MolBlock（可直接指定窄端在前）读回即可准确感知。
            pass
        if flag == 1:
            b.SetBondDir(Chem.BondDir.BEGINWEDGE)
        elif flag == 6:
            b.SetBondDir(Chem.BondDir.BEGINDASH)

    # 优先走 MolBlock 往返路径：直接按窄端在前的顺序写入 V2000 键表，
    # 与 selfcheck.py 已验证的立体感知路径完全一致。
    if wedge_bonds:
        try:
            mb = Chem.MolToMolBlock(mol, kekulize=False)
            lines = mb.splitlines()
            if len(lines) > 4:
                counts = lines[3]
                n_atoms = int(counts[:3])
                n_bonds = int(counts[3:6])
                bond_start = 4 + n_atoms
                wedge_map = {(a, b): fl for a, b, fl in wedge_bonds}
                wedge_rev = {(b, a): fl for a, b, fl in wedge_bonds}
                for bi in range(n_bonds):
                    ln = lines[bond_start + bi]
                    a1 = int(ln[:3]) - 1
                    a2 = int(ln[3:6]) - 1
                    bo_str = ln[6:9]
                    rest = ln[12:]
                    if (a1, a2) in wedge_map:
                        fl = wedge_map[(a1, a2)]
                        lines[bond_start + bi] = f"{a1 + 1:3d}{a2 + 1:3d}{bo_str}{fl:3d}{rest}"
                    elif (a1, a2) in wedge_rev:
                        fl = wedge_rev[(a1, a2)]
                        lines[bond_start + bi] = f"{a2 + 1:3d}{a1 + 1:3d}{bo_str}{fl:3d}{rest}"
                mol_from_mb = Chem.MolFromMolBlock("\n".join(lines) + "\n", sanitize=True, removeHs=False)
                if mol_from_mb is not None:
                    return mol_from_mb
        except Exception:                                           # noqa: BLE001
            pass

    Chem.AssignChiralTypesFromBondDirs(mol)
    Chem.DetectBondStereochemistry(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


def fragment_to_mol(
    frag: ET.Element,
    *,
    polymer_ids: set[str] | None = None,
    keep_stereo: bool = False,
):
    """将 CDXML <fragment> 转为 RDKit Mol；含 R/Ar/聚合物或无效结构时返回 (None, reason)。"""
    from rdkit import Chem

    fid = frag.get("id") or ""
    if polymer_ids:
        if fid in polymer_ids:
            return None, "含聚合物/重复单元括号，已跳过"
        for sub in frag.iter():
            if (sub.get("id") or "") in polymer_ids:
                return None, "含聚合物/重复单元括号，已跳过"

    nodes = frag.findall("n")
    if not nodes:
        return None, "空结构片段，已跳过"

    # 第一遍：检查 R/Ar/聚合物占位符及识别 Nickname
    nicknames: dict[str, ET.Element] = {}
    node_coords: dict[str, tuple[float, float]] = {}
    for n in nodes:
        if keep_stereo:
            p_raw = n.get("p") or ""
            parts = p_raw.split()
            if len(parts) >= 2:
                try:
                    node_coords[n.get("id") or ""] = (float(parts[0]) / _SCALE, -float(parts[1]) / _SCALE)
                except ValueError:
                    pass
        nt = (n.get("NodeType") or "").strip()
        if nt in ("ExternalConnectionPoint", "PolymerBead", "MultiAttachment"):
            return None, f"含连接点或聚合物节点 ({nt})，已跳过"
        if nt in _SKIP_NODE_TYPES:
            lbl = _detect_site_label(n) or nt
            return None, f"含可变取代基/通用基团 ({lbl})，已跳过"

        has_sub_frag = n.find("fragment") is not None
        txt = _node_text(n)
        norm_txt = _normalize_nickname_label(txt)
        z_attr = n.get("Element")
        is_argon = z_attr == "18" and nt not in _SKIP_NODE_TYPES and not n.get("GenericNickname")
        if not has_sub_frag and not is_argon:
            site = _detect_site_label(n)
            if site is not None or (txt and _VAR_LABEL_RE.match(txt) and nt != "Nickname"):
                return None, f"含可变取代基 ({site or txt})，已跳过"

        is_text_abbrev = (
            z_attr is None
            and norm_txt in _NICKNAME_SMILES
            and norm_txt not in _SINGLE_ATOM_LABELS
        )
        if has_sub_frag or nt == "Nickname" or is_text_abbrev:
            nid = n.get("id") or ""
            nicknames[nid] = n

    # 建图：先添加非 Nickname 真实原子
    rw = Chem.RWMol()
    atom_map: dict[str, int] = {}
    coords: dict[int, tuple[float, float]] = {}
    for n in nodes:
        nid = n.get("id") or ""
        if nid in nicknames:
            continue
        txt = _node_text(n)
        z_raw = n.get("Element", "6")
        try:
            z = int(z_raw)
        except ValueError:
            return None, f"不支持的元素编号 {z_raw!r}，已跳过"
        iso = int(n.get("Isotope", "0") or 0)
        if z == 1 and iso == 0:
            if txt == "D":
                iso = 2
            elif txt == "T":
                iso = 3
        if z < 1 or z > len(_SYMBOLS):
            return None, f"不支持的元素编号 {z}，已跳过"

        atom = Chem.Atom(z)
        atom.SetFormalCharge(int(n.get("Charge", "0") or 0))
        if iso > 0:
            atom.SetIsotope(iso)
        rad = (n.get("Radical") or "").strip()
        if rad == "Doublet":
            atom.SetNumRadicalElectrons(1)
        elif rad in ("Singlet", "Triplet"):
            atom.SetNumRadicalElectrons(2)
        idx = rw.AddAtom(atom)
        atom_map[nid] = idx
        if keep_stereo and nid in node_coords:
            coords[idx] = node_coords[nid]

    # 收集连接键（普通键直接添加，连向 Nickname 的键延后展开）
    nick_links: dict[str, list[tuple[int, object]]] = {nid: [] for nid in nicknames}
    nick_wedges: dict[str, list[tuple[int, int, bool]]] = {nid: [] for nid in nicknames}
    wedge_bonds: list[tuple[int, int, int]] = []
    for b in frag.findall("b"):
        a_id, b_id = b.get("B") or "", b.get("E") or ""
        bo = _bond_order_enum(b.get("Order", "1"))
        flag, swap = _WEDGE.get(b.get("Display", ""), (0, False)) if keep_stereo else (0, False)
        if a_id in atom_map and b_id in atom_map:
            ai, bi = atom_map[a_id], atom_map[b_id]
            if swap:
                rw.AddBond(bi, ai, bo)
                if flag:
                    wedge_bonds.append((bi, ai, flag))
            else:
                rw.AddBond(ai, bi, bo)
                if flag:
                    wedge_bonds.append((ai, bi, flag))
        elif a_id in nicknames and b_id in atom_map:
            nick_links[a_id].append((atom_map[b_id], bo))
            if flag:
                # 窄端在 a_id（nickname）当 swap=False，否则窄端在 b_id（真实原子）
                nick_wedges[a_id].append((atom_map[b_id], flag, swap))
        elif b_id in nicknames and a_id in atom_map:
            nick_links[b_id].append((atom_map[a_id], bo))
            if flag:
                # 原始 B=a_id(真实), E=b_id(nick): swap=False 时窄端在真实原子
                nick_wedges[b_id].append((atom_map[a_id], flag, not swap))
        elif a_id in nicknames and b_id in nicknames:
            return None, "含两个缩写基团直接相连，已跳过"

    # 展开 Nickname
    for nid, n_el in nicknames.items():
        links = nick_links.get(nid, [])
        before_n = rw.GetNumAtoms()
        before_bonds = rw.GetNumBonds()
        sub_frag = n_el.find("fragment")
        if sub_frag is not None:
            if not _expand_nested_fragment(sub_frag, rw, links):
                lbl = _node_text(n_el) or "Nickname"
                return None, f"缩写基团 {lbl} 展开失败，已跳过"
        else:
            lbl = _node_text(n_el)
            if len(links) != 1 or not _graft_nickname(rw, links[0][0], lbl):
                return None, f"未展开的缩写基团 ({lbl or 'Nickname'})，已跳过"
        if keep_stereo:
            nx, ny = node_coords.get(nid, (0.0, 0.0))
            after_n = rw.GetNumAtoms()
            for k, new_idx in enumerate(range(before_n, after_n)):
                if k == 0:
                    coords[new_idx] = (nx, ny)
                else:
                    coords[new_idx] = (nx + 0.35 * math.cos(k * 0.9), ny + 0.35 * math.sin(k * 0.9))
            for ext_idx, flag, narrow_on_ext in nick_wedges.get(nid, []):
                # 找到刚添加的连接 ext_idx 与新原子的键
                for bi in range(before_bonds, rw.GetNumBonds()):
                    bond = rw.GetBondWithIdx(bi)
                    u_i, v_i = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    other = v_i if u_i == ext_idx else (u_i if v_i == ext_idx else None)
                    if other is not None and other >= before_n:
                        if narrow_on_ext:
                            wedge_bonds.append((ext_idx, other, flag))
                        else:
                            wedge_bonds.append((other, ext_idx, flag))
                        break

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:                                           # noqa: BLE001
        return None, f"结构化合价异常（{e}），请先运行化学合理性自检"
    if keep_stereo:
        mol = _apply_2d_stereo(mol, coords, wedge_bonds)
    return mol, None


_NON_CAPTION_TAG_NAMES = frozenset({
    SI_TAG_NAME,
    "ChemChat_Mech",
    "ChemChat_Energy",
    "ChemChat_Stoich",
    "ChemChat_Coord",
})
_OPERATOR_OR_CHARGE_CAPTION_RE = re.compile(
    r"^[\s+\-\u2212\u03b4\u207a\u207b\u2295\u2296\u2022\u00b7\u2021\u2194\u2192\u21cc\u21cb\u2190]+$"
)


def _is_si_annotation(t_el: ET.Element) -> bool:
    for ot in t_el.findall("objecttag"):
        if ot.get("Name") == SI_TAG_NAME:
            return True
    return False


def _is_non_caption_element(t_el: ET.Element) -> bool:
    for ot in t_el.findall("objecttag"):
        if ot.get("Name") in _NON_CAPTION_TAG_NAMES:
            return True
    return False


def _si_tag_elem(t_el: ET.Element) -> ET.Element | None:
    for ot in t_el.findall("objecttag"):
        if ot.get("Name") == SI_TAG_NAME:
            return ot
    return None


def _find_fragment_caption_with_el(
    container: ET.Element, frag: ET.Element, frag_bbox: Rect
) -> tuple[str, Rect | None, ET.Element | None]:
    """查找片段正下方的普通名称标题及其 XML 元素（排除内部标注块与运算符/电荷符号）。"""
    best_name = ""
    best_rect: Rect | None = None
    best_el: ET.Element | None = None
    best_y = float("inf")
    for child in container:
        if child.tag != "t" or _is_non_caption_element(child):
            continue
        tp = parse_floats(child.get("p"), 2)
        if not tp:
            continue
        if (frag_bbox.left - 24.0) <= tp[0] <= (frag_bbox.right + 24.0) and (frag_bbox.bottom - 2.0) <= tp[1] <= (frag_bbox.bottom + 55.0):
            txt = "".join(child.itertext()).strip()
            if not txt or _OPERATOR_OR_CHARGE_CAPTION_RE.fullmatch(txt):
                continue
            if tp[1] < best_y:
                best_y = tp[1]
                best_name = " ".join(txt.splitlines())
                best_rect = element_bbox(child) or Rect(tp[0] - 20.0, tp[1] - 8.0, tp[0] + 20.0, tp[1] + 4.0)
                best_el = child
    return best_name, best_rect, best_el


def _find_fragment_caption(container: ET.Element, frag: ET.Element, frag_bbox: Rect) -> tuple[str, Rect | None]:
    """查找片段正下方的普通名称标题（排除内部标注块与反应/机理运算符或电荷符号）。"""
    name, rect, _ = _find_fragment_caption_with_el(container, frag, frag_bbox)
    return name, rect


def _find_existing_annotation(
    container: ET.Element,
    root: ET.Element,
    frag_id: str,
    frag_bbox: Rect,
    live_frag_ids: set[str],
) -> ET.Element | None:
    """精确按 Value="frag:<id>" 匹配已有标注，失配时按几何位置回退匹配并修复 Value。"""
    target_val = f"{SI_TAG_PREFIX}{frag_id}"
    for t in root.iter("t"):
        ot = _si_tag_elem(t)
        if ot is not None and ot.get("Value") == target_val:
            return t

    # 几何回退（应对 ChemDraw 写回后对 fragment 重新分配 id）
    for t in container.iter("t"):
        ot = _si_tag_elem(t)
        if ot is None:
            continue
        val = ot.get("Value") or ""
        old_fid = val[len(SI_TAG_PREFIX):] if val.startswith(SI_TAG_PREFIX) else ""
        if old_fid and old_fid in live_frag_ids:
            continue
        tp = parse_floats(t.get("p"), 2)
        if not tp:
            continue
        if (frag_bbox.left - 30.0) <= tp[0] <= (frag_bbox.right + 30.0) and (frag_bbox.bottom - 4.0) <= tp[1] <= (frag_bbox.bottom + 140.0):
            ot.set("Value", target_val)
            return t
    return None


def _build_annotation_lines(
    res: FragmentPropertyResult,
    ir: PropertiesIR,
    *,
    font_size: float = 8.5,
    max_line_w: float = 105.0,
) -> list[list[tuple[str, int]]]:
    """构建画布标注块各行的 [(text, face), ...] 列表（超宽 HRMS 行自动折行并采用 SI 学术体例）。"""
    lines: list[list[tuple[str, int]]] = []
    if "formula" in ir.fields and res.formula_runs:
        lines.append(list(res.formula_runs))
    if "mw" in ir.fields:
        lines.append([(f"MW: {res.mw:.2f}", 0)])
    if "exact_mass" in ir.fields:
        lines.append([(f"Exact Mass: {res.exact_mass:.4f}", 0)])
    if "hrms" in ir.fields:
        for h in res.hrms:
            rbr = h.adduct.rfind("]")
            single_plain = f"HRMS ({ir.ion_source}) {h.adduct}: calcd m/z {h.mz:.4f}"
            if text_width(single_plain, font_size) <= max_line_w:
                if rbr != -1 and rbr + 1 < len(h.adduct):
                    lines.append([
                        (f"HRMS ({ir.ion_source}) {h.adduct[:rbr + 1]}", 0),
                        (h.adduct[rbr + 1:], 64),
                        (": calcd ", 0),
                        ("m/z", 2),
                        (f" {h.mz:.4f}", 0),
                    ])
                else:
                    lines.append([
                        (f"HRMS ({ir.ion_source}) {h.adduct}: calcd ", 0),
                        ("m/z", 2),
                        (f" {h.mz:.4f}", 0),
                    ])
            else:
                if rbr != -1 and rbr + 1 < len(h.adduct):
                    lines.append([
                        (f"HRMS ({ir.ion_source}) {h.adduct[:rbr + 1]}", 0),
                        (h.adduct[rbr + 1:], 64),
                        (":", 0),
                    ])
                else:
                    lines.append([(f"HRMS ({ir.ion_source}) {h.adduct}:", 0)])
                lines.append([
                    ("calcd ", 0),
                    ("m/z", 2),
                    (f" {h.mz:.4f}", 0),
                ])
    if "iupac" in ir.fields and res.iupac:
        lines.append([(res.iupac, 0)])
    return lines


def _shift_element_x(el: ET.Element, dx: float) -> None:
    """递归水平平移 CDXML 子树中的 p / BoundingBox / Head3D / Tail3D / ControlPoint 属性。"""
    if abs(dx) < 1e-6:
        return
    for node in el.iter():
        p_vals = parse_floats(node.get("p"), 2)
        if p_vals:
            rest = f" {_fmt(p_vals[2])}" if len(p_vals) >= 3 else ""
            node.set("p", f"{_fmt(p_vals[0] + dx)} {_fmt(p_vals[1])}{rest}")
        bb = parse_floats(node.get("BoundingBox"), 4)
        if bb:
            node.set("BoundingBox", f"{_fmt(bb[0] + dx)} {_fmt(bb[1])} {_fmt(bb[2] + dx)} {_fmt(bb[3])}")


def _resolve_si_row_collisions(
    root: ET.Element,
    placed_items: list[tuple[ET.Element, ET.Element | None, ET.Element, ET.Element]],
    *,
    min_gap: float = 20.0,
) -> None:
    """对非反应式多分子画布执行 SI 标注后同排联合外接框水平防碰撞推开。"""
    if len(placed_items) < 2:
        return
    # 反应式或含箭头文档不擅自平移分子，避免拉断箭头对齐
    if root.find(".//arrow") is not None or root.find(".//scheme") is not None:
        return

    # 统计每个 <group> 内含多少个顶层 fragment，仅独立 group 整体平移
    group_frag_counts: dict[ET.Element, int] = {}
    for frag, _cap, _t_el, container in placed_items:
        if container.tag == "group":
            group_frag_counts[container] = group_frag_counts.get(container, 0) + 1

    def _cluster_bbox(frag: ET.Element, cap_el: ET.Element | None, t_el: ET.Element) -> Rect | None:
        rects = [r for r in (element_bbox(frag), element_bbox(cap_el) if cap_el is not None else None, element_bbox(t_el)) if r is not None]
        if not rects:
            return None
        return Rect(
            min(r.left for r in rects),
            min(r.top for r in rects),
            max(r.right for r in rects),
            max(r.bottom for r in rects),
        )

    entries: list[dict] = []
    for frag, cap_el, t_el, container in placed_items:
        fb = element_bbox(frag)
        cb = _cluster_bbox(frag, cap_el, t_el)
        if fb is None or cb is None:
            continue
        entries.append({
            "frag": frag,
            "cap_el": cap_el,
            "t_el": t_el,
            "container": container,
            "fb": fb,
            "cb": cb,
        })
    if len(entries) < 2:
        return

    # 按垂直位置聚类为水平排（fragment 垂直投影重叠即同排）
    entries.sort(key=lambda e: e["fb"].cy)
    rows: list[list[dict]] = []
    for ent in entries:
        placed = False
        for row in rows:
            ref_top = min(r["fb"].top for r in row)
            ref_bot = max(r["fb"].bottom for r in row)
            if ent["fb"].top <= ref_bot + 16.0 and ent["fb"].bottom >= ref_top - 16.0:
                row.append(ent)
                placed = True
                break
        if not placed:
            rows.append([ent])

    max_right = 0.0
    for row in rows:
        if len(row) < 2:
            continue
        row.sort(key=lambda e: e["fb"].cx)
        prev_right = row[0]["cb"].right
        max_right = max(max_right, prev_right)
        for ent in row[1:]:
            cur_left = ent["cb"].left
            if cur_left - prev_right < min_gap:
                dx = (prev_right + min_gap) - cur_left
                container = ent["container"]
                if container.tag == "group" and group_frag_counts.get(container, 0) == 1:
                    _shift_element_x(container, dx)
                else:
                    _shift_element_x(ent["frag"], dx)
                    if ent["cap_el"] is not None:
                        _shift_element_x(ent["cap_el"], dx)
                    _shift_element_x(ent["t_el"], dx)
                prev_right = ent["cb"].right + dx
            else:
                prev_right = ent["cb"].right
            max_right = max(max_right, prev_right)

    # 若右移后超出当前 <page> 宽度，适当扩展 <page BoundingBox> 防止截断
    page = root.find("page")
    if page is not None and max_right > 0.0:
        pbb = parse_floats(page.get("BoundingBox"), 4)
        if pbb and max_right + MARGIN > pbb[2]:
            page.set("BoundingBox", f"{_fmt(pbb[0])} {_fmt(pbb[1])} {_fmt(max_right + MARGIN)} {_fmt(pbb[3])}")


def _write_annotation_runs(
    t_el: ET.Element,
    lines: list[list[tuple[str, int]]],
    *,
    font_id: str,
    font_size: float,
) -> tuple[float, int]:
    """重写 <t> 内的 <s> runs 与防折行属性，返回 (估算最长行宽, 行数)。"""
    for s in list(t_el.findall("s")):
        t_el.remove(s)
    t_el.text = None

    max_line_w = 0.0
    for idx, line_runs in enumerate(lines):
        line_str = "".join(txt for txt, _ in line_runs)
        max_line_w = max(max_line_w, text_width(line_str, font_size))
        for r_idx, (txt, face) in enumerate(line_runs):
            out_txt = txt
            if idx < len(lines) - 1 and r_idx == len(line_runs) - 1:
                out_txt = txt + "\n"
            el = ET.SubElement(t_el, "s", {
                "font": font_id,
                "size": _fmt_num(font_size),
                "face": str(face),
            })
            el.text = out_txt

    wrap_w = int(max(80.0, 1.6 * max_line_w + 24.0) + 0.999)
    t_el.set("Justification", "Center")
    t_el.set("LineHeight", _fmt_num(round(font_size * 1.2, 2)))
    t_el.set("WordWrapWidth", str(wrap_w))
    t_el.set("InterpretChemically", "no")
    return max_line_w, max(1, len(lines))


def _update_text_bbox(t_el: ET.Element, tx: float, ty: float, width_est: float, n_lines: int, font_size: float) -> None:
    line_h = font_size * 1.25
    half_w = max(12.0, width_est * 0.5)
    top = ty - font_size * 0.8
    bottom = ty + (n_lines - 1) * line_h + font_size * 0.25
    t_el.set("BoundingBox", f"{_fmt(tx - half_w)} {_fmt(top)} {_fmt(tx + half_w)} {_fmt(bottom)}")


def format_properties_table(
    results: list[FragmentPropertyResult],
    fields: list[str],
    adducts: list[str],
    *,
    ion_source: str = "ESI",
    table_format: str = "latex",
) -> str:
    """生成 Word/LaTeX 兼容的 Markdown 汇总表。"""
    if not results:
        return ""
    use_latex = table_format == "latex"

    # 若包含带电固有离子，汇总它们出现过的 adduct 列
    adduct_cols: list[str] = []
    if "hrms" in fields:
        seen_a: set[str] = set()
        for a in adducts:
            if any(h.adduct == a for r in results for h in r.hrms):
                seen_a.add(a)
                adduct_cols.append(a)
        for r in results:
            for h in r.hrms:
                if h.adduct not in seen_a:
                    seen_a.add(h.adduct)
                    adduct_cols.append(h.adduct)

    headers: list[str] = ["Compound"]
    if "formula" in fields:
        headers.append("Formula")
    if "mw" in fields:
        headers.append("MW (g/mol)")
    if "exact_mass" in fields:
        headers.append("Exact Mass")
    for a in adduct_cols:
        headers.append(f"HRMS ({ion_source}) {a}")
    if "iupac" in fields:
        headers.append("IUPAC Name")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in results:
        row: list[str] = [r.name or f"Fragment {r.frag_id}"]
        if "formula" in fields:
            row.append(f"${r.formula_latex}$" if use_latex else r.formula_plain)
        if "mw" in fields:
            row.append(f"{r.mw:.2f}")
        if "exact_mass" in fields:
            row.append(f"{r.exact_mass:.4f}")
        hmap = {h.adduct: h for h in r.hrms}
        for a in adduct_cols:
            h = hmap.get(a)
            if h is None:
                row.append("—")
            else:
                f_str = f"${h.ion_formula_latex}$" if use_latex else h.ion_formula_plain
                row.append(f"calcd for {f_str}: {h.mz:.4f}")
        if "iupac" in fields:
            row.append(r.iupac or "—")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def annotate_cdxml(
    cdxml: str,
    ir: PropertiesIR | None = None,
    *,
    selection_cdxml: str | None = None,
    iupac_resolver=None,
    ensure_header: bool = True,
) -> PropertiesReport:
    """对 CDXML 文档中的目标分子计算理化性质并可选原地写入带防重标签的标注块。"""
    from rdkit import Chem

    cfg = ir or PropertiesIR()
    header, body = extract_xml_header(cdxml)
    root = ET.fromstring(body)

    scope_applied, targets = resolve_target_elements(root, selection_cdxml, cfg.scope)
    if scope_applied == "selection" and not targets:
        return PropertiesReport(
            cdxml=cdxml,
            scope_applied="selection",
            warnings=["未在当前文档中匹配到选中对象。"],
        )

    all_top_frags = top_fragments(root)
    live_frag_ids = {f.get("id") for f in all_top_frags if f.get("id")}
    polymer_ids = _collect_polymer_ids(root)
    parent_map = {child: parent for parent in root.iter() for child in parent}

    target_frags = [
        f for f in all_top_frags
        if f in targets or any(sub in targets for sub in f.iter())
    ]

    font_id = root.get("CaptionFont") or "3"
    try:
        base_font_size = float(root.get("CaptionSize") or 10.0)
    except ValueError:
        base_font_size = 10.0
    # SI 附注采用标题字号的 ~75%–80%（8.0–9.5 pt 常规体），拉开视觉主次并缩减横向占位
    font_size = round(max(8.0, min(9.5, base_font_size * 0.75)), 1)

    next_id_box = [max_numeric_id(root) + 1]
    results: list[FragmentPropertyResult] = []
    skipped: list[SkippedFragment] = []
    warnings: list[str] = []
    annotated = 0
    replaced = 0
    placed_items: list[tuple[ET.Element, ET.Element | None, ET.Element, ET.Element]] = []

    for frag in target_frags:
        fid = frag.get("id") or ""
        mol, skip_reason = fragment_to_mol(frag, polymer_ids=polymer_ids)
        if mol is None:
            skipped.append(SkippedFragment(frag_id=fid, reason=skip_reason or "无法解析结构，已跳过"))
            continue

        smiles = Chem.MolToSmiles(mol)
        counts, mw, atoms_mono, exact_mass, mol_charge = compute_masses_from_mol(mol)
        f_plain, f_runs, f_latex = hill_formula_parts(counts, mol_charge)
        hrms_list = (
            compute_hrms(counts, atoms_mono, mol_charge, cfg.adducts)
            if "hrms" in cfg.fields else []
        )

        container = parent_map.get(frag)
        if container is None:
            container = next(root.iter("page"), root)
        frag_bbox = element_bbox(frag) or Rect(100.0, 100.0, 140.0, 140.0)
        cap_name, cap_rect, cap_el = _find_fragment_caption_with_el(container, frag, frag_bbox)

        iupac_name = ""
        if "iupac" in cfg.fields:
            resolver = iupac_resolver
            if resolver is None:
                from .pubchem import fetch_name_by_smiles
                resolver = fetch_name_by_smiles
            try:
                iupac_name = resolver(smiles) or ""
            except Exception as e:                                   # noqa: BLE001
                warnings.append(f"Fragment {fid} IUPAC 名称查询失败：{e}")

        res = FragmentPropertyResult(
            frag_id=fid,
            name=cap_name or f"Fragment {fid}",
            smiles=smiles,
            formula_plain=f_plain,
            formula_runs=f_runs,
            formula_latex=f_latex,
            charge=mol_charge,
            mw=mw,
            exact_mass=exact_mass,
            hrms=hrms_list,
            iupac=iupac_name,
        )

        if cfg.annotate:
            lines = _build_annotation_lines(res, cfg, font_size=font_size)
            existing_t = _find_existing_annotation(container, root, fid, frag_bbox, live_frag_ids)
            if existing_t is not None:
                width_est, n_lines = _write_annotation_runs(existing_t, lines, font_id=font_id, font_size=font_size)
                tp = parse_floats(existing_t.get("p"), 2)
                if tp:
                    _update_text_bbox(existing_t, tp[0], tp[1], width_est, n_lines, font_size)
                res.annotation_id = existing_t.get("id") or ""
                res.action = "replaced"
                replaced += 1
                placed_items.append((frag, cap_el, existing_t, container))
            else:
                tid = str(next_id_box[0])
                next_id_box[0] += 1
                tag_id = str(next_id_box[0])
                next_id_box[0] += 1

                t_el = ET.Element("t", {"id": tid})
                width_est, n_lines = _write_annotation_runs(t_el, lines, font_id=font_id, font_size=font_size)
                anchor_y = (cap_rect.bottom if cap_rect is not None else frag_bbox.bottom) + 12.0
                tx = max(frag_bbox.cx, MARGIN + width_est * 0.5)
                ty = anchor_y + font_size * 0.8
                t_el.set("p", f"{_fmt(tx)} {_fmt(ty)}")
                _update_text_bbox(t_el, tx, ty, width_est, n_lines, font_size)
                ET.SubElement(t_el, "objecttag", {
                    "id": tag_id,
                    "TagType": "Unknown",
                    "Name": SI_TAG_NAME,
                    "Value": f"{SI_TAG_PREFIX}{fid}",
                })
                container.append(t_el)
                if container.tag == "group" and container.get("BoundingBox") is not None:
                    gb = element_bbox(container)
                    if gb is not None:
                        container.set("BoundingBox", f"{_fmt(gb.left)} {_fmt(gb.top)} {_fmt(gb.right)} {_fmt(gb.bottom)}")
                res.annotation_id = tid
                res.action = "annotated"
                annotated += 1
                placed_items.append((frag, cap_el, t_el, container))

        results.append(res)

    if cfg.annotate and placed_items:
        _resolve_si_row_collisions(root, placed_items)

    # 检测孤立的旧 SI 标注（对应分子已被删除）
    for t in root.iter("t"):
        ot = _si_tag_elem(t)
        if ot is not None:
            val = ot.get("Value") or ""
            ref_id = val[len(SI_TAG_PREFIX):] if val.startswith(SI_TAG_PREFIX) else ""
            if ref_id and ref_id not in live_frag_ids:
                warnings.append(f"发现对应已删除分子 (id={ref_id}) 的旧 SI 标注块，已保留未删除。")

    md_table = format_properties_table(
        results,
        cfg.fields,
        cfg.adducts,
        ion_source=cfg.ion_source,
        table_format=cfg.table_format,
    )

    if cfg.annotate and (annotated > 0 or replaced > 0):
        out_xml = serialize_cdxml(root, header=header, ensure_header=ensure_header)
    else:
        out_xml = cdxml

    return PropertiesReport(
        cdxml=out_xml,
        scope_applied=scope_applied,
        results=results,
        skipped=skipped,
        annotated=annotated,
        replaced=replaced,
        markdown_table=md_table,
        warnings=warnings,
    )
