"""经典/人名反应与催化循环机理模板加载、取代基挂载与 IR 展开引擎（ISSUE-017）。

内置净室模板库位于 `chemchat/presets/mechanisms.json`，并支持通过
`%APPDATA%\\ChemChat\\mechanisms.json`（或环境变量 `CHEMCHAT_MECHANISMS_PATH`）扩展或覆盖。
完全离线运行（仅依赖 RDKit + Python 标准库），严禁使用粗糙字符串拼接造成环编号碰撞或丢失原子映射号。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import os
import pathlib
import re
from typing import Any

from rdkit import Chem

from .config import config_path
from .ir.common import IRValidationError
from .log import get_logger
from .scope import resolve_substituent

_LOG = get_logger(__name__)

VALID_TEMPLATE_KINDS: tuple[str, ...] = ("mechanism", "cycle")
VALID_SITE_ROLES: tuple[str, ...] = (
    "substituent",
    "nucleophile",
    "base",
    "leaving_group",
    "aryl",
    "halide",
    "ligand",
    "text",
)

_DUMMY_ISOTOPE_BASE = 901


class MechanismTemplateError(IRValidationError):
    """机理模板查找、取代基校验或结构挂载失败时抛出的业务异常。"""


@dataclass(frozen=True)
class TemplateSiteSpec:
    """模板可变取代基位点规格。"""

    name: str
    role: str = "substituent"
    default: str = "H"
    description: str = ""
    examples: tuple[str, ...] = ()


@dataclass(frozen=True)
class MechanismTemplate:
    """经典/人名反应机理或催化循环模板定义。"""

    id: str
    name: str
    zh_name: str = ""
    kind: str = "mechanism"
    category: str = ""
    description: str = ""
    aliases: tuple[str, ...] = ()
    sites: tuple[TemplateSiteSpec, ...] = ()
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExpandedMechanismTemplate:
    """模板展开后的结构化载荷（可直接交由 MechanismIR 或 CatalyticCycleIR 校验与渲染）。"""

    template: MechanismTemplate
    kind: str
    payload: dict[str, Any]
    applied_substituents: dict[str, str]
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ 预设加载（复用 styles.py 范式）


def builtin_mechanisms_path() -> pathlib.Path:
    """内置机理模板 JSON 配置文件路径。"""
    return pathlib.Path(__file__).resolve().parent / "presets" / "mechanisms.json"


def user_mechanisms_path() -> pathlib.Path:
    """用户自定义扩展机理模板 JSON 路径。"""
    env = os.environ.get("CHEMCHAT_MECHANISMS_PATH", "").strip()
    if env:
        return pathlib.Path(env)
    return config_path().parent / "mechanisms.json"


def _parse_site_spec(raw: Any) -> TemplateSiteSpec | None:
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    if not name:
        return None
    role = str(raw.get("role") or "substituent").strip().lower()
    if role not in VALID_SITE_ROLES:
        role = "substituent"
    default = str(raw.get("default") if raw.get("default") is not None else "H").strip()
    desc = str(raw.get("description") or "").strip()
    ex_raw = raw.get("examples") or ()
    examples = tuple(str(x).strip() for x in ex_raw if str(x).strip()) if isinstance(ex_raw, (list, tuple)) else ()
    return TemplateSiteSpec(
        name=name,
        role=role,
        default=default,
        description=desc,
        examples=examples,
    )


def _template_from_dict(raw: Any, key_hint: str = "") -> MechanismTemplate | None:
    if not isinstance(raw, dict):
        return None
    tid = str(raw.get("id") or key_hint or "").strip().lower()
    name = str(raw.get("name") or tid).strip()
    payload = raw.get("payload")
    if not tid or not name or not isinstance(payload, dict):
        return None
    kind = str(raw.get("kind") or "mechanism").strip().lower()
    if kind not in VALID_TEMPLATE_KINDS:
        return None
    zh_name = str(raw.get("zh_name") or "").strip()
    category = str(raw.get("category") or "").strip()
    description = str(raw.get("description") or "").strip()
    aliases_raw = raw.get("aliases") or ()
    aliases = tuple(
        str(a).strip().lower()
        for a in aliases_raw
        if str(a).strip()
    ) if isinstance(aliases_raw, (list, tuple)) else ()
    sites_raw = raw.get("sites") or ()
    sites: list[TemplateSiteSpec] = []
    if isinstance(sites_raw, list):
        for s_item in sites_raw:
            spec = _parse_site_spec(s_item)
            if spec is not None:
                sites.append(spec)
    elif isinstance(sites_raw, dict):
        for sk, sv in sites_raw.items():
            if isinstance(sv, dict):
                merged = dict(sv)
                merged.setdefault("name", str(sk))
                spec = _parse_site_spec(merged)
            else:
                spec = TemplateSiteSpec(name=str(sk).strip(), default=str(sv).strip())
            if spec is not None and spec.name:
                sites.append(spec)
    return MechanismTemplate(
        id=tid,
        name=name,
        zh_name=zh_name,
        kind=kind,
        category=category,
        description=description,
        aliases=aliases,
        sites=tuple(sites),
        payload=copy.deepcopy(payload),
    )


def _read_templates_file(
    path: pathlib.Path,
    *,
    required: bool = False,
) -> dict[str, MechanismTemplate]:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"缺少内置机理模板配置文件：{path}")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        if required:
            raise ValueError(f"内置机理模板配置解析失败：{e}") from e
        _LOG.debug("跳过无效的用户机理模板文件 %s: %s", path, e)
        return {}

    out: dict[str, MechanismTemplate] = {}
    if isinstance(data, list):
        for item in data:
            tpl = _template_from_dict(item)
            if tpl is not None:
                out[tpl.id] = tpl
        return out

    if not isinstance(data, dict):
        return {}

    raw_templates = data.get("templates")
    if isinstance(raw_templates, list):
        for item in raw_templates:
            tpl = _template_from_dict(item)
            if tpl is not None:
                out[tpl.id] = tpl
    elif isinstance(raw_templates, dict):
        for k, item in raw_templates.items():
            tpl = _template_from_dict(item, key_hint=str(k))
            if tpl is not None:
                out[tpl.id] = tpl
    else:
        for k, item in data.items():
            if k == "schema_version":
                continue
            tpl = _template_from_dict(item, key_hint=str(k))
            if tpl is not None:
                out[tpl.id] = tpl
    return out


def load_mechanism_templates(
    *,
    extra_paths: list[pathlib.Path] | None = None,
    include_user: bool = True,
) -> dict[str, MechanismTemplate]:
    """从内置 JSON 与可选用户扩展 JSON 加载机理模板字典。"""
    merged = _read_templates_file(builtin_mechanisms_path(), required=True)
    paths: list[pathlib.Path] = []
    if include_user:
        paths.append(user_mechanisms_path())
    if extra_paths:
        paths.extend(extra_paths)
    for p in paths:
        merged.update(_read_templates_file(pathlib.Path(p), required=False))
    return merged


MECHANISM_TEMPLATES: dict[str, MechanismTemplate] = {}


def reload_mechanism_templates(
    *,
    extra_paths: list[pathlib.Path] | None = None,
    include_user: bool = True,
) -> dict[str, MechanismTemplate]:
    """重新加载机理模板库并原地更新模块级 MECHANISM_TEMPLATES。"""
    merged = load_mechanism_templates(extra_paths=extra_paths, include_user=include_user)
    MECHANISM_TEMPLATES.clear()
    MECHANISM_TEMPLATES.update(merged)
    return MECHANISM_TEMPLATES


reload_mechanism_templates()


def list_mechanism_templates(
    *,
    templates: dict[str, MechanismTemplate] | None = None,
) -> list[MechanismTemplate]:
    """返回当前已加载的全部机理模板对象列表。"""
    pool = templates if templates is not None else MECHANISM_TEMPLATES
    return list(pool.values())


def supported_template_names(
    *,
    templates: dict[str, MechanismTemplate] | None = None,
) -> list[str]:
    """返回当前支持的机理模板 ID 列表。"""
    pool = templates if templates is not None else MECHANISM_TEMPLATES
    return list(pool.keys())


# ------------------------------------------------------------------ 模板名归一化解析

_TEMPLATE_UNICODE_TRANS = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "ₙ": "n", "ⁿ": "n", "²": "2", "¹": "1",
    "−": "-", "–": "-", "—": "-", "‐": "-",
    "（": "(", "）": ")",
})
_TEMPLATE_STRIP_RE = re.compile(r"[\s_\-./,:;()\[\]{}·•'\"`]+")
_TEMPLATE_SUFFIX_RE = re.compile(
    r"(?:catalyticcycle|mechanism|cycloaddition|condensation|substitution|elimination|"
    r"coupling|reaction|template|cycle|催化循环|反应机理|缩合反应|偶联反应|机理模板|机理|反应|模板)+$",
    re.IGNORECASE,
)


def _norm_template_key(text: str) -> str:
    s = str(text or "").strip().translate(_TEMPLATE_UNICODE_TRANS).lower()
    return _TEMPLATE_STRIP_RE.sub("", s)


def _template_norm_keys(tpl: MechanismTemplate) -> set[str]:
    keys = {_norm_template_key(tpl.id), _norm_template_key(tpl.name)}
    if tpl.zh_name:
        keys.add(_norm_template_key(tpl.zh_name))
    for a in tpl.aliases:
        nk = _norm_template_key(a)
        if nk:
            keys.add(nk)
    keys.discard("")
    return keys


def resolve_mechanism_template(
    name_or_id: str | None,
    *,
    templates: dict[str, MechanismTemplate] | None = None,
) -> MechanismTemplate | None:
    """按 ID / 归一化名 / 别名 / 唯一前缀或关键词解析机理模板；未命中或歧义返回 None。"""
    if not name_or_id or not str(name_or_id).strip():
        return None
    pool = templates if templates is not None else MECHANISM_TEMPLATES
    raw = str(name_or_id).strip()
    low = raw.lower()

    # 1. 精确 ID 匹配
    if low in pool:
        return pool[low]

    # 2. 精确 name / zh_name / alias 匹配
    for tpl in pool.values():
        if low == tpl.name.lower() or (tpl.zh_name and low == tpl.zh_name.lower()) or low in tpl.aliases:
            return tpl

    # 3. 归一化键（忽略空格/下划线/连字符/下标）匹配
    norm_q = _norm_template_key(raw)
    if not norm_q:
        return None
    for tpl in pool.values():
        if norm_q in _template_norm_keys(tpl):
            return tpl

    # 3b. 剥离泛化尾缀（如 "SN2 机理"、"Diels-Alder reaction"、"Suzuki 催化循环"）后再精确匹配
    stripped_q = _TEMPLATE_SUFFIX_RE.sub("", norm_q)
    if stripped_q and stripped_q != norm_q:
        for tpl in pool.values():
            if stripped_q in _template_norm_keys(tpl):
                return tpl

    # 4. 唯一前缀匹配（仅允许查询作为已知模板键/别名的前缀，防止 sn2_bad 等错误拼写误命中）
    q_eff = stripped_q or norm_q
    if len(q_eff) >= 3:
        prefix_hits = [
            tpl for tpl in pool.values()
            if any(k.startswith(q_eff) for k in _template_norm_keys(tpl))
        ]
        if len(prefix_hits) == 1:
            return prefix_hits[0]

    # 5. 唯一关键词子串匹配（仅允许明确查询为已知模板键/别名的子串，如 "miyaura"/"acylation"）
    if len(q_eff) >= 4:
        sub_hits = [
            tpl for tpl in pool.values()
            if any(q_eff in k for k in _template_norm_keys(tpl))
        ]
        if len(sub_hits) == 1:
            return sub_hits[0]

    return None


# ------------------------------------------------------------------ 取代基与反应位点角色解析

_ION_UNICODE_TRANS = str.maketrans({
    "−": "-", "–": "-", "—": "-", "⁻": "-", "⁺": "+",
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "ᵗ": "t", "ⁱ": "i", "ⁿ": "n", "ˢ": "s", "ᶜ": "c", "ᵖ": "p",
})

# 常见亲核试剂 / 强碱 / 离去基标准表：(规范阴离子显示名, 规范中性显示名, 阴离子 SMILES)
_REACTIVE_ION_TABLE: dict[str, tuple[str, str, str]] = {
    "oh": ("OH-", "OH", "[OH-]"),
    "ho": ("OH-", "OH", "[OH-]"),
    "hydroxide": ("OH-", "OH", "[OH-]"),
    "ome": ("OMe-", "OMe", "C[O-]"),
    "meo": ("OMe-", "OMe", "C[O-]"),
    "ch3o": ("OMe-", "OMe", "C[O-]"),
    "och3": ("OMe-", "OMe", "C[O-]"),
    "methoxide": ("OMe-", "OMe", "C[O-]"),
    "oet": ("OEt-", "OEt", "CC[O-]"),
    "eto": ("OEt-", "OEt", "CC[O-]"),
    "c2h5o": ("OEt-", "OEt", "CC[O-]"),
    "oc2h5": ("OEt-", "OEt", "CC[O-]"),
    "ethoxide": ("OEt-", "OEt", "CC[O-]"),
    "oipr": ("i-PrO-", "i-PrO", "CC(C)[O-]"),
    "ipro": ("i-PrO-", "i-PrO", "CC(C)[O-]"),
    "i-pro": ("i-PrO-", "i-PrO", "CC(C)[O-]"),
    "tbuo": ("t-BuO-", "t-BuO", "CC(C)(C)[O-]"),
    "t-buo": ("t-BuO-", "t-BuO", "CC(C)(C)[O-]"),
    "otbu": ("t-BuO-", "t-BuO", "CC(C)(C)[O-]"),
    "o-tbu": ("t-BuO-", "t-BuO", "CC(C)(C)[O-]"),
    "tert-buo": ("t-BuO-", "t-BuO", "CC(C)(C)[O-]"),
    "oph": ("OPh-", "OPh", "[O-]c1ccccc1"),
    "pho": ("OPh-", "OPh", "[O-]c1ccccc1"),
    "obn": ("OBn-", "OBn", "[O-]Cc1ccccc1"),
    "bno": ("OBn-", "OBn", "[O-]Cc1ccccc1"),
    "cn": ("CN-", "CN", "[C-]#N"),
    "nc": ("CN-", "CN", "[C-]#N"),
    "cyanide": ("CN-", "CN", "[C-]#N"),
    "sh": ("SH-", "SH", "[SH-]"),
    "hs": ("SH-", "SH", "[SH-]"),
    "sme": ("SMe-", "SMe", "C[S-]"),
    "mes": ("SMe-", "SMe", "C[S-]"),
    "set": ("SEt-", "SEt", "CC[S-]"),
    "sph": ("SPh-", "SPh", "[S-]c1ccccc1"),
    "phs": ("SPh-", "SPh", "[S-]c1ccccc1"),
    "n3": ("N3-", "N3", "[N-]=[N+]=[N-]"),
    "azide": ("N3-", "N3", "[N-]=[N+]=[N-]"),
    "nh2": ("NH2-", "NH2", "[NH2-]"),
    "h2n": ("NH2-", "NH2", "[NH2-]"),
    "f": ("F-", "F", "[F-]"),
    "cl": ("Cl-", "Cl", "[Cl-]"),
    "br": ("Br-", "Br", "[Br-]"),
    "i": ("I-", "I", "[I-]"),
    "oac": ("OAc-", "OAc", "CC(=O)[O-]"),
    "aco": ("OAc-", "OAc", "CC(=O)[O-]"),
    "acetate": ("OAc-", "OAc", "CC(=O)[O-]"),
    "ots": ("OTs-", "OTs", "[O-]S(=O)(=O)c1ccc(C)cc1"),
    "tso": ("OTs-", "OTs", "[O-]S(=O)(=O)c1ccc(C)cc1"),
    "tosylate": ("OTs-", "OTs", "[O-]S(=O)(=O)c1ccc(C)cc1"),
    "otf": ("OTf-", "OTf", "[O-]S(=O)(=O)C(F)(F)F"),
    "tfo": ("OTf-", "OTf", "[O-]S(=O)(=O)C(F)(F)F"),
    "triflate": ("OTf-", "OTf", "[O-]S(=O)(=O)C(F)(F)F"),
    "oms": ("OMs-", "OMs", "[O-]S(=O)(=O)C"),
    "mso": ("OMs-", "OMs", "[O-]S(=O)(=O)C"),
    "mesylate": ("OMs-", "OMs", "[O-]S(=O)(=O)C"),
    "ethynyl": ("HC≡C-", "Ethynyl", "[C-]#C"),
    "cch": ("HC≡C-", "Ethynyl", "[C-]#C"),
}

_EXTRA_SUB_ALIASES: dict[str, str] = {
    "甲基": "Me",
    "乙基": "Et",
    "丙基": "n-Pr",
    "异丙基": "i-Pr",
    "丁基": "n-Bu",
    "叔丁基": "t-Bu",
    "苯基": "Ph",
    "苄基": "Bn",
    "甲氧基": "OMe",
    "乙氧基": "OEt",
    "氰基": "CN",
    "硝基": "NO2",
    "三氟甲基": "CF3",
    "醛基": "CHO",
    "乙酰基": "Ac",
    "氢": "H",
    "氯": "Cl",
    "溴": "Br",
    "碘": "I",
    "氟": "F",
    "4-mec6h4": "p-Tol",
    "4-brc6h4": "[*:1]c1ccc(Br)cc1",
    "4-no2c6h4": "[*:1]c1ccc([N+](=O)[O-])cc1",
    "4-cnc6h4": "[*:1]c1ccc(C#N)cc1",
}

_GENERIC_ARYL_TOKENS: dict[str, str] = {
    "ar": "Ar",
    "ar'": "Ar'",
    "ar1": "Ar1",
    "ar2": "Ar2",
    "r": "R",
    "r'": "R'",
    "r1": "R1",
    "r2": "R2",
    "het": "Het",
    "hetar": "HetAr",
    "aryl": "Ar",
    "vinyl": "Vinyl",
    "alk": "Alk",
    "alkenyl": "Alkenyl",
    "alkynyl": "Alkynyl",
    "ph": "Ph",
    "p-tol": "p-Tol",
    "o-tol": "o-Tol",
    "m-tol": "m-Tol",
    "mes": "Mes",
    "bn": "Bn",
    "1-naph": "1-Naph",
    "2-naph": "2-Naph",
    "2-py": "2-Py",
    "3-py": "3-Py",
    "4-py": "4-Py",
    "4-meoc6h4": "4-MeOC6H4",
    "4-fc6h4": "4-FC6H4",
    "4-clc6h4": "4-ClC6H4",
    "4-brc6h4": "4-BrC6H4",
    "4-cf3c6h4": "4-CF3C6H4",
    "4-no2c6h4": "4-NO2C6H4",
    "4-cnc6h4": "4-CNC6H4",
    "4-mec6h4": "4-MeC6H4",
    "3-meoc6h4": "3-MeOC6H4",
    "2-meoc6h4": "2-MeOC6H4",
    "2-thienyl": "2-Thienyl",
    "2-furyl": "2-Furyl",
}

_KNOWN_LIGAND_TOKENS: dict[str, str] = {
    "l": "L",
    "l'": "L'",
    "pr3": "PR3",
    "par3": "PAr3",
    "nhc": "NHC",
    "pph3": "PPh3",
    "pcy3": "PCy3",
    "pme3": "PMe3",
    "pet3": "PEt3",
    "ptbu3": "P(t-Bu)3",
    "p(t-bu)3": "P(t-Bu)3",
    "p(tbu)3": "P(t-Bu)3",
    "p(o-tol)3": "P(o-Tol)3",
    "sphos": "SPhos",
    "xphos": "XPhos",
    "ruphos": "RuPhos",
    "brettphos": "BrettPhos",
    "davephos": "DavePhos",
    "johnphos": "JohnPhos",
    "cphos": "CPhos",
    "dppf": "dppf",
    "dppe": "dppe",
    "dppp": "dppp",
    "dppb": "dppb",
    "binap": "BINAP",
    "xantphos": "Xantphos",
    "ipr": "IPr",
    "imes": "IMes",
    "sipr": "SIPr",
    "simes": "SIMes",
    "bpy": "bpy",
    "dtbbpy": "dtbbpy",
    "phen": "phen",
}

_PARA_ARYL_RE = re.compile(r"^([234])-([A-Za-z0-9()]+)C6H4$", re.IGNORECASE)
_CLEAN_LIGAND_RE = re.compile(r"^[A-Za-z][A-Za-z0-9()\-']{0,17}$")


@dataclass(frozen=True)
class _ResolvedSiteValue:
    display: str
    is_hydrogen: bool = False
    covalent_smiles: str = ""   # 带 [*:1] 连接点，挂载点原子未设 map
    anion_smiles: str = ""      # 独立阴离子 SMILES，带原子映射号 :999 标识反应原子
    acid_smiles: str = ""       # 独立共轭酸 SMILES


def _find_anionic_atom_idx(mol: Chem.Mol) -> int | None:
    neg = [a for a in mol.GetAtoms() if a.GetFormalCharge() < 0]
    if not neg:
        return None
    # 优先选端基负电荷原子（如叠氮 [N-]=[N+]=[N-] 或烷氧 [O-]R）
    terminal = [a for a in neg if a.GetDegree() <= 1]
    return (terminal[0] if terminal else neg[0]).GetIdx()


def _derive_from_anion_smiles(
    anion_smi: str,
    *,
    display: str,
    raw_token: str,
) -> _ResolvedSiteValue:
    mol = Chem.MolFromSmiles(anion_smi)
    if mol is None or mol.GetNumAtoms() == 0:
        raise MechanismTemplateError(f"无法解析阴离子取代基 {raw_token!r}（{anion_smi}）")
    neg_idx = _find_anionic_atom_idx(mol)
    if neg_idx is None:
        raise MechanismTemplateError(f"亲核试剂/碱/离去基 {raw_token!r} 缺少负电荷位点")

    # 1. 阴离子形式（用临时映射号 999 标记反应原子）
    m_anion = Chem.RWMol(mol)
    for a in m_anion.GetAtoms():
        a.SetAtomMapNum(0)
    m_anion.GetAtomWithIdx(neg_idx).SetAtomMapNum(999)
    anion_out = Chem.MolToSmiles(m_anion.GetMol(), isomericSmiles=True)

    # 2. 共价挂载形式（[*:1]-Nu / [*:1]-LG）
    m_cov = Chem.RWMol(mol)
    for a in m_cov.GetAtoms():
        a.SetAtomMapNum(0)
    a_cov = m_cov.GetAtomWithIdx(neg_idx)
    a_cov.SetFormalCharge(a_cov.GetFormalCharge() + 1)
    d_idx = m_cov.AddAtom(Chem.Atom(0))
    m_cov.GetAtomWithIdx(d_idx).SetAtomMapNum(1)
    m_cov.AddBond(neg_idx, d_idx, Chem.BondType.SINGLE)
    cov_mol = m_cov.GetMol()
    try:
        Chem.SanitizeMol(cov_mol)
    except Exception as e:
        raise MechanismTemplateError(f"取代基 {raw_token!r} 无法构成合法共价键：{e}") from e
    cov_out = Chem.MolToSmiles(cov_mol, isomericSmiles=True)

    # 3. 共轭酸形式（Base-H）
    m_acid = Chem.RWMol(mol)
    for a in m_acid.GetAtoms():
        a.SetAtomMapNum(0)
    a_ac = m_acid.GetAtomWithIdx(neg_idx)
    a_ac.SetFormalCharge(a_ac.GetFormalCharge() + 1)
    if a_ac.GetNoImplicit():
        a_ac.SetNumExplicitHs(a_ac.GetNumExplicitHs() + 1)
    acid_mol = m_acid.GetMol()
    try:
        Chem.SanitizeMol(acid_mol)
        acid_out = Chem.MolToSmiles(acid_mol, isomericSmiles=True)
    except Exception:
        acid_out = ""

    return _ResolvedSiteValue(
        display=display,
        is_hydrogen=False,
        covalent_smiles=cov_out,
        anion_smiles=anion_out,
        acid_smiles=acid_out,
    )


def _derive_from_covalent_smiles(
    att_smi: str,
    *,
    display: str,
    raw_token: str,
) -> _ResolvedSiteValue:
    mol = Chem.MolFromSmiles(att_smi)
    if mol is None:
        raise MechanismTemplateError(f"无法解析取代基 {raw_token!r}")
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1 or dummies[0].GetDegree() != 1:
        raise MechanismTemplateError(f"取代基 {raw_token!r} 必须恰好含 1 个单键连接点")
    d = dummies[0]
    nbr = d.GetNeighbors()[0]
    # 尝试派生对应阴离子与共轭酸（移除 dummy 并将连接原子电荷 -1）
    rw = Chem.RWMol(mol)
    nbr_a = rw.GetAtomWithIdx(nbr.GetIdx())
    nbr_a.SetFormalCharge(nbr_a.GetFormalCharge() - 1)
    nbr_a.SetAtomMapNum(999)
    rw.RemoveAtom(d.GetIdx())
    anion_mol = rw.GetMol()
    try:
        Chem.SanitizeMol(anion_mol)
        anion_smi = Chem.MolToSmiles(anion_mol, isomericSmiles=True)
        # 复原干净阴离子再派生三元组以保证一致性
        clean_anion = Chem.Mol(anion_mol)
        for a in clean_anion.GetAtoms():
            a.SetAtomMapNum(0)
        return _derive_from_anion_smiles(
            Chem.MolToSmiles(clean_anion, isomericSmiles=True),
            display=display,
            raw_token=raw_token,
        )
    except Exception as e:
        raise MechanismTemplateError(f"取代基 {raw_token!r} 无法转为有效阴离子形式：{e}") from e


def _resolve_site_value(site: TemplateSiteSpec, raw_token: str) -> _ResolvedSiteValue:
    tok = str(raw_token or "").strip()
    if not tok:
        raise MechanismTemplateError(f"位点 {site.name!r} 的取代基不能为空")
    if any(ch in tok for ch in ("\n", "\r", "\t")) or len(tok) > 80:
        raise MechanismTemplateError(f"位点 {site.name!r} 的取代基格式无效：{raw_token!r}")

    norm_tok = tok.translate(_ION_UNICODE_TRANS).strip()
    low = norm_tok.lower()
    role = site.role

    # 1. 催化循环芳基位点（如 Ar, Ar', Ph, 4-MeOC6H4, p-Tol, 2-Py, Vinyl）
    if role == "aryl":
        if low in _GENERIC_ARYL_TOKENS:
            return _ResolvedSiteValue(display=_GENERIC_ARYL_TOKENS[low])
        if _PARA_ARYL_RE.match(norm_tok):
            return _ResolvedSiteValue(display=norm_tok)
        if low in _EXTRA_SUB_ALIASES:
            alias_v = _EXTRA_SUB_ALIASES[low]
            if not alias_v.startswith("[*:1]"):
                return _ResolvedSiteValue(display=alias_v)
        try:
            disp, _ = resolve_substituent(norm_tok)
            return _ResolvedSiteValue(display=disp or norm_tok)
        except ValueError as e:
            raise MechanismTemplateError(f"位点 {site.name!r} 无法识别芳基/取代基 {raw_token!r}：{e}") from e

    # 2. 催化循环配体位点（如 L, PPh3, SPhos, PCy3）
    if role == "ligand":
        if low in _KNOWN_LIGAND_TOKENS:
            return _ResolvedSiteValue(display=_KNOWN_LIGAND_TOKENS[low])
        if _CLEAN_LIGAND_RE.fullmatch(norm_tok) and not low.startswith("invalid"):
            return _ResolvedSiteValue(display=norm_tok)
        raise MechanismTemplateError(f"位点 {site.name!r} 无法识别配体 {raw_token!r}")

    # 3. 纯文本位点
    if role == "text":
        return _ResolvedSiteValue(display=norm_tok)

    # 4. 亲核试剂 / 强碱 / 离去基 / 卤素
    if role in ("nucleophile", "base", "leaving_group", "halide"):
        base_key = low.rstrip("-").strip()
        if base_key in _REACTIVE_ION_TABLE:
            anion_disp, neut_disp, anion_smi = _REACTIVE_ION_TABLE[base_key]
            disp = anion_disp if role in ("nucleophile", "base") else neut_disp
            return _derive_from_anion_smiles(anion_smi, display=disp, raw_token=raw_token)
        # 尝试直接作为阴离子 SMILES 解析（如 CC[S-], c1ccccc1[O-], [C-]#CC）
        m_try = Chem.MolFromSmiles(norm_tok)
        if m_try is not None and _find_anionic_atom_idx(m_try) is not None:
            disp = norm_tok if role in ("nucleophile", "base") else norm_tok.rstrip("-")
            return _derive_from_anion_smiles(norm_tok, display=disp, raw_token=raw_token)
        # 尝试先剥离尾随 '-' 后走 scope.resolve_substituent
        sub_cand = norm_tok.rstrip("-").strip()
        if sub_cand and sub_cand.lower() != "h":
            try:
                disp_s, att_smi = resolve_substituent(sub_cand)
                if att_smi != "[*:1][H]":
                    disp = (
                        f"{disp_s or sub_cand}-"
                        if role in ("nucleophile", "base")
                        else (disp_s or sub_cand)
                    )
                    return _derive_from_covalent_smiles(att_smi, display=disp, raw_token=raw_token)
            except ValueError:
                pass
        raise MechanismTemplateError(
            f"位点 {site.name!r} ({role}) 无法解析取代基 {raw_token!r}"
        )

    # 5. 通用共价取代基位点（复用 scope.resolve_substituent）
    mapped_tok = _EXTRA_SUB_ALIASES.get(low, norm_tok)
    if mapped_tok.startswith("[*:1]"):
        return _ResolvedSiteValue(display=norm_tok, is_hydrogen=False, covalent_smiles=mapped_tok)
    try:
        disp, att_smi = resolve_substituent(mapped_tok)
    except ValueError as e:
        raise MechanismTemplateError(f"位点 {site.name!r} 无法解析取代基 {raw_token!r}：{e}") from e
    if att_smi == "[*:1][H]":
        return _ResolvedSiteValue(display="H", is_hydrogen=True, covalent_smiles="[*:1][H]")
    return _ResolvedSiteValue(display=disp or norm_tok, is_hydrogen=False, covalent_smiles=att_smi)


# ------------------------------------------------------------------ RDKit RWMol 取代基挂载引擎

_SMILES_SLOT_RE = re.compile(r"\{([A-Za-z][A-Za-z0-9_]*)(?::([a-z]+))?(?:@(\d+))?\}")
_TEXT_SLOT_RE = re.compile(r"\{\{([A-Za-z][A-Za-z0-9_]*)(?::([A-Za-z0-9_]+))?\}\}")
_MAPPED_EXPLICIT_H_RE = re.compile(r"\[(?:\d+)?H:\d+\]")


def _mol_from_smiles_keep_mapped_h(smi: str, *, sanitize: bool = True) -> Chem.Mol | None:
    if _MAPPED_EXPLICIT_H_RE.search(smi):
        ps = Chem.SmilesParserParams()
        ps.removeHs = False
        ps.sanitize = sanitize
        return Chem.MolFromSmiles(smi, ps)
    return Chem.MolFromSmiles(smi, sanitize=sanitize)


def _remap_standalone_smiles(smi: str, map_num: int) -> str:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise MechanismTemplateError(f"内部物种 SMILES 解析失败：{smi}")
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        if a.GetAtomMapNum() == 999:
            a.SetAtomMapNum(map_num)
        elif a.GetAtomMapNum() > 0:
            a.SetAtomMapNum(0)
    return Chem.MolToSmiles(rw.GetMol(), isomericSmiles=True)


def _attach_sub_mol_to_dummy(
    rw: Chem.RWMol,
    dummy_idx: int,
    att_smiles: str,
    map_num: int,
) -> None:
    """将带单个 [*:1] 的取代基分子直接挂载到 rw 的 dummy_idx 上，严格保留既有原子映射号与手性。"""
    sub_mol = Chem.MolFromSmiles(att_smiles)
    if sub_mol is None:
        raise MechanismTemplateError(f"取代基 SMILES 无效：{att_smiles}")
    sub_copy = Chem.Mol(sub_mol)
    try:
        Chem.Kekulize(sub_copy, clearAromaticFlags=True)
    except Exception:
        pass

    dummies = [a.GetIdx() for a in sub_copy.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        raise MechanismTemplateError(f"取代基 {att_smiles} 必须恰好包含 1 个连接点")
    sd_idx = dummies[0]
    sd_nbrs = sub_copy.GetAtomWithIdx(sd_idx).GetNeighbors()
    if len(sd_nbrs) != 1:
        raise MechanismTemplateError(f"取代基 {att_smiles} 连接点必须为单键端基")
    sa_old_idx = sd_nbrs[0].GetIdx()

    d_atom = rw.GetAtomWithIdx(dummy_idx)
    d_nbrs = d_atom.GetNeighbors()
    if len(d_nbrs) != 1:
        raise MechanismTemplateError("模板位点假原子必须为单键端基")
    core_nbr_idx = d_nbrs[0].GetIdx()
    conn_bond = rw.GetBondBetweenAtoms(dummy_idx, core_nbr_idx)
    conn_btype = conn_bond.GetBondType() if conn_bond is not None else Chem.BondType.SINGLE

    idx_map: dict[int, int] = {}
    for a in sub_copy.GetAtoms():
        old_i = a.GetIdx()
        if old_i == sd_idx:
            continue
        na = Chem.Atom(a.GetAtomicNum())
        na.SetFormalCharge(a.GetFormalCharge())
        na.SetIsotope(a.GetIsotope())
        na.SetNumRadicalElectrons(a.GetNumRadicalElectrons())
        na.SetNoImplicit(a.GetNoImplicit())
        na.SetNumExplicitHs(a.GetNumExplicitHs())
        na.SetChiralTag(a.GetChiralTag())
        na.SetIsAromatic(a.GetIsAromatic())
        if old_i == sa_old_idx and map_num > 0:
            na.SetAtomMapNum(map_num)
        idx_map[old_i] = rw.AddAtom(na)

    for b in sub_copy.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u == sd_idx or v == sd_idx:
            continue
        nu, nv = idx_map[u], idx_map[v]
        rw.AddBond(nu, nv, b.GetBondType())
        nb = rw.GetBondBetweenAtoms(nu, nv)
        if nb is not None:
            nb.SetIsAromatic(b.GetIsAromatic())
            nb.SetStereo(b.GetStereo())

    rw.AddBond(core_nbr_idx, idx_map[sa_old_idx], conn_btype)
    rw.RemoveAtom(dummy_idx)


def _expand_smiles_segment(
    segment: str,
    resolved_sites: dict[str, _ResolvedSiteValue],
    *,
    allow_unsanitized: bool = False,
) -> str:
    seg = segment.strip()
    if not seg or "{" not in seg:
        return seg

    # 1. 整段本身就是单个独立物种槽位（如 {Nu:anion@1}, {LG:anion@3}, {Base:acid}）
    m_full = _SMILES_SLOT_RE.fullmatch(seg)
    if m_full:
        site_name = m_full.group(1)
        form = (m_full.group(2) or "cov").lower()
        map_num = int(m_full.group(3) or "0")
        val = resolved_sites.get(site_name)
        if val is None:
            raise MechanismTemplateError(f"模板引用了未定义位点 {site_name!r}")
        if form == "anion":
            if not val.anion_smiles:
                raise MechanismTemplateError(f"位点 {site_name!r} 的值 {val.display!r} 不支持阴离子形式")
            return _remap_standalone_smiles(val.anion_smiles, map_num)
        if form == "acid":
            if not val.acid_smiles:
                raise MechanismTemplateError(f"位点 {site_name!r} 的值 {val.display!r} 不支持共轭酸形式")
            return _remap_standalone_smiles(val.acid_smiles, map_num)
        raise MechanismTemplateError(f"独立物种槽位 {seg!r} 不支持形式 {form!r}")

    # 2. 分子内部共价位点：用高同位素假原子 [901*], [902*]... 经 RDKit RWMol 挂载
    slot_map: dict[int, tuple[str, str, int]] = {}
    next_iso = _DUMMY_ISOTOPE_BASE

    def _sub_dummy(m: re.Match) -> str:
        nonlocal next_iso
        iso = next_iso
        next_iso += 1
        slot_map[iso] = (m.group(1), (m.group(2) or "cov").lower(), int(m.group(3) or "0"))
        return f"[{iso}*]"

    marked = _SMILES_SLOT_RE.sub(_sub_dummy, seg)
    mol = _mol_from_smiles_keep_mapped_h(marked, sanitize=True)
    if mol is None and allow_unsanitized:
        mol = _mol_from_smiles_keep_mapped_h(marked, sanitize=False)
        if mol is not None:
            try:
                mol.UpdatePropertyCache(strict=False)
            except Exception:
                pass
    if mol is None:
        raise MechanismTemplateError(f"模板核心 SMILES 解析失败：{seg}")

    rw = Chem.RWMol(mol)
    for iso, (site_name, form, map_num) in slot_map.items():
        val = resolved_sites.get(site_name)
        if val is None:
            raise MechanismTemplateError(f"模板引用了未定义位点 {site_name!r}")
        if form not in ("cov", "covalent"):
            raise MechanismTemplateError(f"分子内挂载槽位仅支持共价形式，收到 {site_name}:{form}")
        d_idx = next(
            (a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0 and a.GetIsotope() == iso),
            None,
        )
        if d_idx is None:
            raise MechanismTemplateError(f"模板核心中未找到位点假原子 {site_name} (iso={iso})")

        if val.is_hydrogen:
            d_atom = rw.GetAtomWithIdx(d_idx)
            if map_num > 0:
                d_atom.SetAtomicNum(1)
                d_atom.SetIsotope(0)
                d_atom.SetFormalCharge(0)
                d_atom.SetNoImplicit(True)
                d_atom.SetNumExplicitHs(0)
                d_atom.SetAtomMapNum(map_num)
            else:
                nbrs = d_atom.GetNeighbors()
                if len(nbrs) != 1:
                    raise MechanismTemplateError(f"位点 {site_name!r} 的假原子必须为单键端基")
                nbr = nbrs[0]
                if nbr.GetNoImplicit():
                    nbr.SetNumExplicitHs(nbr.GetNumExplicitHs() + 1)
                rw.RemoveAtom(d_idx)
        else:
            if not val.covalent_smiles:
                raise MechanismTemplateError(f"位点 {site_name!r} 的值 {val.display!r} 缺少共价挂载结构")
            _attach_sub_mol_to_dummy(rw, d_idx, val.covalent_smiles, map_num)

    out_mol = rw.GetMol()
    try:
        Chem.SanitizeMol(out_mol)
    except Exception as e:
        if not allow_unsanitized:
            raise MechanismTemplateError(f"取代基挂载后分子校验失败（{seg}）：{e}") from e
        try:
            out_mol.UpdatePropertyCache(strict=False)
        except Exception:
            pass
    return Chem.MolToSmiles(out_mol, isomericSmiles=True)


def _expand_smiles_template(
    smiles_tpl: str,
    resolved_sites: dict[str, _ResolvedSiteValue],
    *,
    allow_unsanitized: bool = False,
) -> str:
    if not smiles_tpl or "{" not in smiles_tpl:
        return smiles_tpl
    parts = [
        _expand_smiles_segment(seg, resolved_sites, allow_unsanitized=allow_unsanitized)
        for seg in smiles_tpl.split(".")
    ]
    return ".".join(parts)


def _format_ligand_stoich(val_str: str, count_tok: str) -> str:
    s = val_str.strip()
    if len(s) == 1 and s.isalpha():
        return f"{s}{count_tok}"
    if s.startswith("(") and s.endswith(")"):
        return f"{s}{count_tok}"
    return f"({s}){count_tok}"


def _render_text_placeholders(
    text: str,
    resolved_sites: dict[str, _ResolvedSiteValue],
) -> str:
    if not text or "{{" not in text:
        return text

    def _repl(m: re.Match) -> str:
        site_name = m.group(1)
        fmt = m.group(2) or ""
        val = resolved_sites.get(site_name)
        if val is None:
            return m.group(0)
        if fmt.isdigit():
            return _format_ligand_stoich(val.display, fmt)
        return val.display

    return _TEXT_SLOT_RE.sub(_repl, text)


def _render_payload_recursive(
    node: Any,
    resolved_sites: dict[str, _ResolvedSiteValue],
    *,
    is_ts_context: bool = False,
    parent_key: str = "",
) -> Any:
    if isinstance(node, list):
        return [
            _render_payload_recursive(
                item,
                resolved_sites,
                is_ts_context=is_ts_context,
                parent_key=parent_key,
            )
            for item in node
        ]
    if isinstance(node, dict):
        stage_ts = is_ts_context or (str(node.get("kind") or "").strip().lower() == "ts")
        out: dict[str, Any] = {}
        for k, v in node.items():
            out[k] = _render_payload_recursive(
                v,
                resolved_sites,
                is_ts_context=stage_ts,
                parent_key=k,
            )
        return out
    if isinstance(node, str):
        if parent_key == "smiles":
            return _expand_smiles_template(node, resolved_sites, allow_unsanitized=is_ts_context)
        return _render_text_placeholders(node, resolved_sites)
    return node


# ------------------------------------------------------------------ 公开展开入口


def expand_mechanism_template(
    template_name: str,
    substituents: dict[str, str] | None = None,
    *,
    title: str = "",
    style: str = "",
    charge_style: str = "",
    expand_walden_3d: bool | None = None,
    templates: dict[str, MechanismTemplate] | None = None,
) -> ExpandedMechanismTemplate:
    """解析并展开指定机理/催化循环模板，应用自定义取代基与可选排版覆写。"""
    tpl = resolve_mechanism_template(template_name, templates=templates)
    if tpl is None:
        avail = ", ".join(supported_template_names(templates=templates))
        raise MechanismTemplateError(
            f"未知机理模板 {template_name!r}，当前内置支持：{avail}"
        )

    site_by_lower = {s.name.lower(): s for s in tpl.sites}
    site_by_name = {s.name: s for s in tpl.sites}
    provided: dict[str, str] = {}
    warnings: list[str] = []

    if substituents is not None:
        if not isinstance(substituents, dict):
            raise MechanismTemplateError(
                f"substituents 必须为位点映射字典（如 {{\"Nu\": \"CN-\"}}），收到 {type(substituents).__name__}"
            )
        for raw_k, raw_v in substituents.items():
            k_clean = str(raw_k or "").strip()
            if not k_clean:
                continue
            spec = site_by_name.get(k_clean) or site_by_lower.get(k_clean.lower())
            if spec is None:
                valid_sites = ", ".join(s.name for s in tpl.sites) or "无"
                raise MechanismTemplateError(
                    f"模板 {tpl.id!r} 不含可变位点 {k_clean!r}（支持位点：{valid_sites}）"
                )
            if raw_v is None or not str(raw_v).strip():
                continue
            provided[spec.name] = str(raw_v).strip()

    resolved_sites: dict[str, _ResolvedSiteValue] = {}
    applied_display: dict[str, str] = {}
    for spec in tpl.sites:
        val_tok = provided.get(spec.name, spec.default)
        resolved = _resolve_site_value(spec, val_tok)
        resolved_sites[spec.name] = resolved
        applied_display[spec.name] = resolved.display

    payload = _render_payload_recursive(copy.deepcopy(tpl.payload), resolved_sites)

    # 合并可选显式覆写字段
    if title and str(title).strip():
        payload["title"] = str(title).strip()
    if style and str(style).strip():
        payload["style"] = str(style).strip()
    if tpl.kind == "mechanism":
        if charge_style and str(charge_style).strip():
            payload["charge_style"] = str(charge_style).strip()
        if expand_walden_3d is not None:
            payload["expand_walden_3d"] = bool(expand_walden_3d)

    return ExpandedMechanismTemplate(
        template=tpl,
        kind=tpl.kind,
        payload=payload,
        applied_substituents=applied_display,
        warnings=warnings,
    )
