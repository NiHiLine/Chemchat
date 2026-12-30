"""会话化学记忆与 IR 级多轮增量编辑支持（ISSUE-012）。

纯内存会话状态管理（不写盘、零公网请求，完全兼容 confidential_mode 与本地大模型紧凑协议）：
  1. 化学实体账本（EntityRecord）：编号（1a / INT-2 / TS-1）↔ 名称/标签 ↔ SMILES ↔ 画布对象 ID；
  2. 用户口头自定义缩写（AliasRecord）：如“Ar 统一指 4-MeOC6H4”，支持离线本地词典/缓存/RDKit 拼接解析；
  3. 结构化 IR 快照（IRSnapshot）：记录最近生成的反应路线（ReactionPathwayIR）与催化循环（CatalyticCycleIR），
     支持多轮对话参数回填与画布图块原子化原地替换；
  4. 轻量版本化快照（version -> state），供 PanelController 20 步 Undo/Redo 栈同步回滚/重做。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import itertools
import json
import re
import time
import xml.etree.ElementTree as ET

from .ir import (
    CatalyticCycleIR,
    CycleBranchIR,
    CycleBridgeIR,
    CycleEdgeIR,
    CycleNodeIR,
    CycleSubLoopIR,
    EnergyPathIR,
    EnergyProfileIR,
    EnergyStateIR,
    MechArrowIR,
    MechanismIR,
    MechStageIR,
    OffCycleBranchIR,
    ReactionPathwayIR,
    ReactionStepIR,
    SpeciesIR,
    pathway_from_plan,
)
from .model import Rect
from .selfcheck import top_fragments
from .style_apply import (
    _ensure_font_in_table,
    _fmt,
    _shift_element,
    element_bbox,
    extract_xml_header,
    max_numeric_id,
    parse_floats,
    serialize_cdxml,
)

ENTITY_TAG_NAME = "ChemChat_Entity"

MAX_ENTITIES = 64
MAX_ALIASES = 32
MAX_SNAPSHOTS = 12
MAX_VERSIONS = 64

DEFAULT_CONTEXT_BUDGET_CLOUD = 2600
DEFAULT_CONTEXT_BUDGET_LOCAL = 1150

MEMORY_BLOCK_START = "[会话记忆]"
MEMORY_BLOCK_END = "[/会话记忆]"

_MEMORY_BLOCK_RE = re.compile(r"\[会话记忆\][\s\S]*?\[/会话记忆\]\s*", re.DOTALL)
_IR_UID_RE = re.compile(r"\bir-(\d+)\b", re.IGNORECASE)

# 离线常见中文/芳基/官能团取代基（带 [*:1] 连接点，与 scope.SUBSTITUENTS 兼容）
_ZH_AND_ARYL_SUBSTITUENTS: dict[str, str] = {
    "4-meoc6h4": "[*:1]c1ccc(OC)cc1",
    "p-meoc6h4": "[*:1]c1ccc(OC)cc1",
    "4-methoxyphenyl": "[*:1]c1ccc(OC)cc1",
    "p-methoxyphenyl": "[*:1]c1ccc(OC)cc1",
    "对甲氧基苯基": "[*:1]c1ccc(OC)cc1",
    "对甲氧苯基": "[*:1]c1ccc(OC)cc1",
    "4-mec6h4": "[*:1]c1ccc(C)cc1",
    "p-mec6h4": "[*:1]c1ccc(C)cc1",
    "p-tolyl": "[*:1]c1ccc(C)cc1",
    "4-methylphenyl": "[*:1]c1ccc(C)cc1",
    "对甲基苯基": "[*:1]c1ccc(C)cc1",
    "对甲苯基": "[*:1]c1ccc(C)cc1",
    "4-fc6h4": "[*:1]c1ccc(F)cc1",
    "p-fc6h4": "[*:1]c1ccc(F)cc1",
    "4-fluorophenyl": "[*:1]c1ccc(F)cc1",
    "对氟苯基": "[*:1]c1ccc(F)cc1",
    "4-clc6h4": "[*:1]c1ccc(Cl)cc1",
    "p-clc6h4": "[*:1]c1ccc(Cl)cc1",
    "4-chlorophenyl": "[*:1]c1ccc(Cl)cc1",
    "对氯苯基": "[*:1]c1ccc(Cl)cc1",
    "4-brc6h4": "[*:1]c1ccc(Br)cc1",
    "p-brc6h4": "[*:1]c1ccc(Br)cc1",
    "4-bromophenyl": "[*:1]c1ccc(Br)cc1",
    "对溴苯基": "[*:1]c1ccc(Br)cc1",
    "4-cf3c6h4": "[*:1]c1ccc(C(F)(F)F)cc1",
    "p-cf3c6h4": "[*:1]c1ccc(C(F)(F)F)cc1",
    "4-(trifluoromethyl)phenyl": "[*:1]c1ccc(C(F)(F)F)cc1",
    "对三氟甲基苯基": "[*:1]c1ccc(C(F)(F)F)cc1",
    "4-no2c6h4": "[*:1]c1ccc([N+](=O)[O-])cc1",
    "p-no2c6h4": "[*:1]c1ccc([N+](=O)[O-])cc1",
    "4-nitrophenyl": "[*:1]c1ccc([N+](=O)[O-])cc1",
    "对硝基苯基": "[*:1]c1ccc([N+](=O)[O-])cc1",
    "3-meoc6h4": "[*:1]c1cccc(OC)c1",
    "2-meoc6h4": "[*:1]c1ccccc1OC",
    "c6h5": "[*:1]c1ccccc1",
    "phenyl": "[*:1]c1ccccc1",
    "苯基": "[*:1]c1ccccc1",
    "benzyl": "[*:1]Cc1ccccc1",
    "苄基": "[*:1]Cc1ccccc1",
    "methyl": "[*:1]C",
    "甲基": "[*:1]C",
    "ethyl": "[*:1]CC",
    "乙基": "[*:1]CC",
    "isopropyl": "[*:1]C(C)C",
    "异丙基": "[*:1]C(C)C",
    "n-propyl": "[*:1]CCC",
    "正丙基": "[*:1]CCC",
    "n-butyl": "[*:1]CCCC",
    "正丁基": "[*:1]CCCC",
    "tert-butyl": "[*:1]C(C)(C)C",
    "叔丁基": "[*:1]C(C)(C)C",
    "cyclohexyl": "[*:1]C1CCCCC1",
    "环己基": "[*:1]C1CCCCC1",
    "methoxy": "[*:1]OC",
    "甲氧基": "[*:1]OC",
    "ethoxy": "[*:1]OCC",
    "乙氧基": "[*:1]OCC",
    "trifluoromethyl": "[*:1]C(F)(F)F",
    "三氟甲基": "[*:1]C(F)(F)F",
    "nitro": "[*:1][N+](=O)[O-]",
    "硝基": "[*:1][N+](=O)[O-]",
    "cyano": "[*:1]C#N",
    "氰基": "[*:1]C#N",
    "hydroxy": "[*:1]O",
    "羟基": "[*:1]O",
    "amino": "[*:1]N",
    "氨基": "[*:1]N",
    "acetyl": "[*:1]C(C)=O",
    "乙酰基": "[*:1]C(C)=O",
    "benzoyl": "[*:1]C(=O)c1ccccc1",
    "苯甲酰基": "[*:1]C(=O)c1ccccc1",
    "vinyl": "[*:1]C=C",
    "乙烯基": "[*:1]C=C",
    "allyl": "[*:1]CC=C",
    "烯丙基": "[*:1]CC=C",
    "2-naphthyl": "[*:1]c1ccc2ccccc2c1",
    "2-萘基": "[*:1]c1ccc2ccccc2c1",
    "1-naphthyl": "[*:1]c1cccc2ccccc12",
    "1-萘基": "[*:1]c1cccc2ccccc12",
    "2-pyridyl": "[*:1]c1ccccn1",
    "2-吡啶基": "[*:1]c1ccccn1",
}

_FUNCTIONAL_GROUP_TAILS: dict[str, str] = {
    "h": "[*:1][H]",
    "f": "[*:1]F",
    "cl": "[*:1]Cl",
    "br": "[*:1]Br",
    "i": "[*:1]I",
    "oh": "[*:1]O",
    "ho": "[*:1]O",
    "ome": "[*:1]OC",
    "meo": "[*:1]OC",
    "oet": "[*:1]OCC",
    "eto": "[*:1]OCC",
    "nh2": "[*:1]N",
    "h2n": "[*:1]N",
    "nme2": "[*:1]N(C)C",
    "me2n": "[*:1]N(C)C",
    "cho": "[*:1]C=O",
    "ohc": "[*:1]C=O",
    "cn": "[*:1]C#N",
    "nc": "[*:1]C#N",
    "no2": "[*:1][N+](=O)[O-]",
    "o2n": "[*:1][N+](=O)[O-]",
    "co2h": "[*:1]C(=O)O",
    "cooh": "[*:1]C(=O)O",
    "hooc": "[*:1]C(=O)O",
    "co2me": "[*:1]C(=O)OC",
    "coome": "[*:1]C(=O)OC",
    "co2et": "[*:1]C(=O)OCC",
    "cooet": "[*:1]C(=O)OCC",
    "me": "[*:1]C",
    "et": "[*:1]CC",
    "cf3": "[*:1]C(F)(F)F",
    "b(oh)2": "[*:1]B(O)O",
    "bpin": "[*:1]B1OC(C)(C)C(C)(C)O1",
    "otf": "[*:1]OS(=O)(=O)C(F)(F)F",
    "ots": "[*:1]OS(=O)(=O)c1ccc(C)cc1",
    "oac": "[*:1]OC(C)=O",
    "sh": "[*:1]S",
    "sme": "[*:1]SC",
    "ac": "[*:1]C(C)=O",
    "ph": "[*:1]c1ccccc1",
    "vinyl": "[*:1]C=C",
}

_RESERVED_ALIAS_SYMBOLS = frozenset({
    "draw", "undo", "redo", "fix", "all", "use", "let", "set", "the", "and",
    "for", "with", "from", "into", "to", "as", "is", "of", "in", "on", "by",
})


@dataclass
class EntityRecord:
    """会话中记住的单个化学实体（编号 ↔ 名称 ↔ SMILES ↔ 画布 ID）。"""

    code: str
    name: str = ""
    label: str = ""
    sublabel: str = ""
    smiles: str = ""
    canvas_ids: list[str] = field(default_factory=list)
    ir_uid: str = ""
    kind: str = "species"
    placeholder: bool = False

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "label": self.label,
            "sublabel": self.sublabel,
            "smiles": self.smiles,
            "canvas_ids": list(self.canvas_ids),
            "ir_uid": self.ir_uid,
            "kind": self.kind,
            "placeholder": bool(self.placeholder),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EntityRecord":
        return cls(
            code=str(d.get("code") or "").strip(),
            name=str(d.get("name") or "").strip(),
            label=str(d.get("label") or "").strip(),
            sublabel=str(d.get("sublabel") or "").strip(),
            smiles=str(d.get("smiles") or "").strip(),
            canvas_ids=[str(x).strip() for x in (d.get("canvas_ids") or []) if str(x).strip()],
            ir_uid=str(d.get("ir_uid") or "").strip(),
            kind=str(d.get("kind") or "species").strip(),
            placeholder=bool(d.get("placeholder", False)),
        )


@dataclass
class AliasRecord:
    """用户口头自定义的会话缩写（如 Ar -> 4-MeOC6H4）。"""

    symbol: str
    target: str
    smiles: str = ""
    is_substituent: bool = False

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "target": self.target,
            "smiles": self.smiles,
            "is_substituent": bool(self.is_substituent),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AliasRecord":
        return cls(
            symbol=str(d.get("symbol") or "").strip(),
            target=str(d.get("target") or "").strip(),
            smiles=str(d.get("smiles") or "").strip(),
            is_substituent=bool(d.get("is_substituent", False)),
        )


@dataclass
class IRSnapshot:
    """最近生成的结构化 IR 快照（供多轮增量编辑回填与画布原地替换）。"""

    uid: str
    kind: str  # "reaction" | "cycle"
    ir_dict: dict
    canvas_group_ids: list[str] = field(default_factory=list)
    canvas_fragment_ids: list[str] = field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None
    summary: str = ""
    request: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "uid": self.uid,
            "kind": self.kind,
            "ir_dict": copy.deepcopy(self.ir_dict),
            "canvas_group_ids": list(self.canvas_group_ids),
            "canvas_fragment_ids": list(self.canvas_fragment_ids),
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "summary": self.summary,
            "request": self.request,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IRSnapshot":
        raw_bb = d.get("bbox")
        bb = tuple(float(v) for v in raw_bb[:4]) if isinstance(raw_bb, (list, tuple)) and len(raw_bb) >= 4 else None
        return cls(
            uid=str(d.get("uid") or "").strip(),
            kind=str(d.get("kind") or "").strip(),
            ir_dict=copy.deepcopy(d.get("ir_dict") or {}),
            canvas_group_ids=[str(x).strip() for x in (d.get("canvas_group_ids") or []) if str(x).strip()],
            canvas_fragment_ids=[str(x).strip() for x in (d.get("canvas_fragment_ids") or []) if str(x).strip()],
            bbox=bb,  # type: ignore[arg-type]
            summary=str(d.get("summary") or "").strip(),
            request=str(d.get("request") or "").strip(),
            timestamp=float(d.get("timestamp") or time.time()),
        )


@dataclass
class IRReplaceResult:
    """CDXML 文档内 IR 图块原子替换的结果。"""

    replaced: bool
    cdxml: str
    matched_by: str = "none"  # "tag" | "group_id" | "bbox" | "none"
    new_group_ids: list[str] = field(default_factory=list)
    new_fragment_ids: list[str] = field(default_factory=list)
    new_bbox: tuple[float, float, float, float] | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class IRAppendResult:
    """CDXML 文档内原子化追加独立 IR 图块的结果。"""

    appended: bool
    cdxml: str
    new_group_ids: list[str] = field(default_factory=list)
    new_fragment_ids: list[str] = field(default_factory=list)
    new_bbox: tuple[float, float, float, float] | None = None
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------ 本地离线缩写解析与 SMILES 拼接

def _looks_like_smiles(text: str) -> bool:
    s = (text or "").strip()
    if not s or " " in s:
        return False
    if any(ch in s for ch in ("[", "]", "=", "#", "(", ")", "*", "@", "\\", "/")):
        return True
    if re.search(r"[a-z]\d", s):
        return True
    return False


def resolve_alias_locally(target: str) -> tuple[str, bool]:
    """纯本地离线解析缩写目标，返回 (smiles, is_substituent)。绝不发起任何公网请求。"""
    raw = (target or "").strip()
    if not raw:
        return "", False

    norm = re.sub(r"\s+", "", raw).lower()
    if norm in _ZH_AND_ARYL_SUBSTITUENTS:
        return _ZH_AND_ARYL_SUBSTITUENTS[norm], True

    try:
        from . import scope

        sub_lower = {k.lower(): k for k in scope.SUBSTITUENTS}
        if norm in sub_lower:
            return scope.SUBSTITUENTS[sub_lower[norm]], True
        if norm in scope._ALIASES:
            canon = scope._ALIASES[norm]
            if canon in scope.SUBSTITUENTS:
                return scope.SUBSTITUENTS[canon], True
        low_space = raw.strip().lower()
        if low_space in sub_lower:
            return scope.SUBSTITUENTS[sub_lower[low_space]], True
        if low_space in scope._ALIASES:
            canon = scope._ALIASES[low_space]
            if canon in scope.SUBSTITUENTS:
                return scope.SUBSTITUENTS[canon], True
    except Exception:
        pass

    try:
        from . import data, pubchem

        ld = data.lookup_local_dict(raw)
        if ld and ld.get("smiles"):
            return str(ld["smiles"]).strip(), False
        bi = data.lookup_builtin(raw)
        if bi and bi.get("smiles"):
            return str(bi["smiles"]).strip(), False
        cached = pubchem.get_cached(raw, kind="name")
        if cached and cached.get("smiles"):
            return str(cached["smiles"]).strip(), False
    except Exception:
        pass

    if _looks_like_smiles(raw):
        try:
            from rdkit import Chem

            mol = Chem.MolFromSmiles(raw)
            if mol is not None:
                if "*" in raw:
                    return raw, True
                return Chem.MolToSmiles(mol, isomericSmiles=True), False
        except Exception:
            pass

    return "", False


def _join_substituent_smiles(lhs_smi: str, rhs_smi: str) -> str:
    """将两个带 [*:1] 虚原子的取代基 SMILES 离线拼接为规范化分子 SMILES。"""
    if not lhs_smi or not rhs_smi:
        return ""
    try:
        from rdkit import Chem

        if lhs_smi.strip() in ("[*:1][H]", "*[H]") or rhs_smi.strip() in ("[*:1][H]", "*[H]"):
            other_smi = rhs_smi if lhs_smi.strip() in ("[*:1][H]", "*[H]") else lhs_smi
            mol_other = Chem.MolFromSmiles(other_smi)
            if mol_other is None:
                return ""
            rw = Chem.RWMol(mol_other)
            for a in rw.GetAtoms():
                if a.GetAtomicNum() == 0:
                    a.SetAtomicNum(1)
                    a.SetAtomMapNum(0)
            mol = rw.GetMol()
            Chem.SanitizeMol(mol)
            mol = Chem.RemoveHs(mol)
            return Chem.MolToSmiles(mol, isomericSmiles=True)

        m1 = Chem.MolFromSmiles(lhs_smi)
        m2 = Chem.MolFromSmiles(rhs_smi)
        if m1 is None or m2 is None:
            return ""
        combo = Chem.CombineMols(m1, m2)
        rw = Chem.RWMol(combo)
        dummies = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 2:
            return ""
        n1_list = [n.GetIdx() for n in rw.GetAtomWithIdx(dummies[0]).GetNeighbors()]
        n2_list = [n.GetIdx() for n in rw.GetAtomWithIdx(dummies[1]).GetNeighbors()]
        if len(n1_list) != 1 or len(n2_list) != 1:
            return ""
        a1, a2 = n1_list[0], n2_list[0]
        rw.AddBond(a1, a2, Chem.BondType.SINGLE)
        for idx in sorted(dummies, reverse=True):
            rw.RemoveAtom(idx)
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        return ""


def expand_formula_with_alias(text: str, alias: AliasRecord) -> str:
    """用已记忆的缩写展开简写化学式（如 Ar-Br / MeO-Ar / Ar-B(OH)2），返回 SMILES 或空串。"""
    s = (text or "").strip()
    if not s or not alias.symbol or not alias.smiles:
        return ""

    sym = alias.symbol.strip()
    if not alias.is_substituent or "*" not in alias.smiles:
        if s.lower() == sym.lower():
            return alias.smiles
        return ""

    esc = re.escape(sym)
    # 1. Ar-Ar 同源偶联二聚体
    if re.fullmatch(rf"{esc}-{esc}", s):
        return _join_substituent_smiles(alias.smiles, alias.smiles)

    # 2. 前缀形：Ar-Br, ArBr, Ar-B(OH)2, Ar-CO2Me
    m_head = re.fullmatch(rf"{esc}(?:-)?([A-Za-z0-9()]+)", s)
    if m_head:
        tail_key = m_head.group(1).lower()
        tail_smi = _FUNCTIONAL_GROUP_TAILS.get(tail_key)
        if tail_smi:
            return _join_substituent_smiles(alias.smiles, tail_smi)

    # 3. 后缀形：HO-Ar, Br-Ar, O2N-Ar, B(OH)2-Ar
    m_tail = re.fullmatch(rf"([A-Za-z0-9()]+)(?:-)?{esc}", s)
    if m_tail:
        head_key = m_tail.group(1).lower()
        head_smi = _FUNCTIONAL_GROUP_TAILS.get(head_key)
        if head_smi:
            return _join_substituent_smiles(head_smi, alias.smiles)

    return ""


# ------------------------------------------------------------ 口头缩写声明解析

_SCOPE_GUARD_RE = re.compile(r"(?:底物拓展|拓展表|substrate\s+scope|分别替换)", re.IGNORECASE)
_EDIT_GUARD_RE = re.compile(r"(?:换成|改为|改成|替换成|替换为|撤销|重做)")

_ZH_ALIAS_DECL_RE = re.compile(
    r"^(?:请|帮我)?(?:这里|本轮|本次|以下|以后|后续|默认|先)?\s*"
    r"(?:把\s*)?([A-Za-z][A-Za-z0-9'\-]{0,7})\s*"
    r"(?:统一\s*(?:指代?|代表|表示|定义为|设为|视为)|指代|代表|表示|定义为|设为|视为|指)\s*"
    r"(.+?)$"
)
_EN_ALIAS_DECL_RE = re.compile(
    r"^(?:(?:let|define|set)\s+)?([A-Za-z][A-Za-z0-9'\-]{0,7})\s*"
    r"(?:stands?\s+for|represents?|means?|=|\bas\b)\s*"
    r"(.+?)$",
    re.IGNORECASE,
)
_EQ_ALIAS_DECL_RE = re.compile(r"^([A-Za-z][A-Za-z0-9'\-]{0,7})\s*=\s*(.+?)$")
_LEADING_SPLIT_RE = re.compile(r"\s*[，,]\s*")
_ACTION_FOLLOWUP_RE = re.compile(
    r"^(?:请|帮我|然后|再|画|绘制|生成|把|将|给|为|对|draw|make|generate|create|plot|sketch|edit)\b",
    re.IGNORECASE,
)


def _valid_alias_symbol(sym: str) -> bool:
    s = (sym or "").strip()
    if not s or len(s) > 8:
        return False
    if s.lower() in _RESERVED_ALIAS_SYMBOLS:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9'\-]{0,7}", s))


def _clean_alias_target(tgt: str) -> str:
    t = (tgt or "").strip().strip("`'\"“”‘’")
    t = re.sub(r"(?:吧|啊|呀|即可|就行了|就好)$", "", t).strip()
    return t


def _match_alias_clause(clause: str) -> tuple[str, str] | None:
    c = (clause or "").strip()
    if not c or _EDIT_GUARD_RE.search(c):
        return None
    m = _ZH_ALIAS_DECL_RE.match(c) or _EN_ALIAS_DECL_RE.match(c) or _EQ_ALIAS_DECL_RE.match(c)
    if not m:
        return None
    sym = m.group(1).strip()
    tgt = _clean_alias_target(m.group(2))
    if not _valid_alias_symbol(sym) or not tgt:
        return None
    # 多值列表（如 R = Me, Et, Ph）属于底物拓展或列举，不当作单一缩写
    if re.search(r"[,，、]", tgt):
        return None
    if any(w in tgt for w in ("画", "绘制", "生成", "draw ", "reaction", "cycle")):
        return None
    return sym, tgt


def extract_alias_declarations(text: str) -> tuple[list[tuple[str, str]], str]:
    """从用户输入中抽取口头自定义缩写声明，返回 ([(symbol, target), ...], 剩余请求文本)。"""
    raw = (text or "").strip()
    if not raw or _SCOPE_GUARD_RE.search(raw):
        return [], raw

    clauses = [c.strip() for c in re.split(r"[;；。\n]+", raw) if c and c.strip()]
    decls: list[tuple[str, str]] = []
    rem_clauses: list[str] = []

    for clause in clauses:
        matched = _match_alias_clause(clause)
        if matched is not None:
            decls.append(matched)
            continue
        # 支持单句“Ar 统一指 4-MeOC6H4，画 Ar-Br 反应”前缀声明 + 逗号后紧跟绘图指令
        parts = _LEADING_SPLIT_RE.split(clause, maxsplit=1)
        if len(parts) == 2:
            head_match = _match_alias_clause(parts[0])
            tail = parts[1].strip()
            if head_match is not None and tail and _ACTION_FOLLOWUP_RE.match(tail):
                decls.append(head_match)
                rem_clauses.append(tail)
                continue
        rem_clauses.append(clause)

    remainder = "；".join(rem_clauses).strip()
    return decls, remainder


# ------------------------------------------------------------ 上下文剥离与修订意图判定

_NEW_DRAW_OVERRIDE_RE = re.compile(
    r"(?:新画一个|另画一个|再画一个全新的|重新画一个全新的|draw\s+a\s+new|new\s+reaction|new\s+cycle)",
    re.IGNORECASE,
)
_FRESH_DRAW_START_RE = re.compile(
    r"^\s*(?:请|帮我|麻烦)?\s*(?:画一个|绘制一个|做一个|画一张|绘制一张|画一套|绘制一套|画个|绘制个|"
    r"draw\s+an?\b|plot\s+an?\b|sketch\s+an?\b|create\s+an?\b|generate\s+an?\b)",
    re.IGNORECASE,
)
_ANAPHORIC_CUE_RE = re.compile(
    r"(?:刚才|刚刚|上一步|上一张|上一个|上面那个|原来|那张|这张|那个反应|这个反应|该反应|那个循环|这个循环|该循环|"
    r"\bprevious\b|\blast\s+(?:reaction|cycle|scheme|mechanism|one|diagram|figure|plot|drawing)\b)",
    re.IGNORECASE,
)
_STEP_CUE_RE = re.compile(r"(?:第\s*[一二三四五六七八九十\d]+\s*步|\bstep\s*\d+\b)", re.IGNORECASE)
_CYCLE_EDIT_CUE_RE = re.compile(
    r"(?:改[成为]?逆时针|改[成为]?顺时针|换[成为]?逆时针|换[成为]?顺时针|"
    r"逆时针|顺时针|counterclockwise|clockwise|\bccw\b|\bcw\b|"
    r"循环里|循环中|这个循环|那个循环|双循环|左环|右环|子环|桥接|失活|静息态|副平衡|"
    r"off[-_\s]?cycle|dual[-_\s]?cycle|bridge|photoredox)",
    re.IGNORECASE,
)
_MECH_EDIT_CUE_RE = re.compile(
    r"(?:机理|过渡态|共振|基元步|方括号|虚键|transition\s*state|resonance|mechanism)",
    re.IGNORECASE,
)
_ENERGY_EDIT_CUE_RE = re.compile(
    r"(?:自由能|剖面图|能级|能垒|势能面|能量图|energy[\s_-]*profile|kcal/mol|kJ/mol|\u0394G|delta\s*G|\bdG\b)",
    re.IGNORECASE,
)
_STOICH_EDIT_CUE_RE = re.compile(
    r"(?:投料表?|当量表?|投料|当量|反应规模|规模|放大到|扩大到|缩小到|预期收率|理论产量|纯度|密度|浓度|mmol|mol%|equiv|stoich)",
    re.IGNORECASE,
)
_EDIT_VERB_RE = re.compile(
    r"(?:加上|增加|补充|加个|加一个|改[成为]|换[成为]|替换为|去掉|删除|微调|调整|改成|换成)"
)
_ENTITY_REF_CUE_RE = re.compile(r"\b(?:INT-\d+|TS-\d+|\d+[a-z])\b")


def strip_injected_context(text: str) -> str:
    """剥离前置注入的 [会话记忆] 与 [ChemDraw 选区] 包装，恢复用户的原始意图文本。"""
    s = (text or "").strip()
    if not s:
        return ""
    s = _MEMORY_BLOCK_RE.sub("", s).strip()
    marker = "用户要求："
    if marker in s and s.lstrip().startswith("["):
        s = s.split(marker, 1)[1].strip()
    else:
        s = re.sub(r"^\[(?:ChemDraw\s*选区|选中的结构)[^\]]*\]\s*", "", s).strip()
    return s


def detect_revision_intent(raw_text: str, memory: "SessionMemory | None" = None) -> bool:
    """判断用户本轮请求是否在针对既有 IR 快照做增量微调。"""
    s = strip_injected_context(raw_text)
    if not s:
        return False
    if _IR_UID_RE.search(s):
        return True
    if (_NEW_DRAW_OVERRIDE_RE.search(s) or _FRESH_DRAW_START_RE.search(s)) and not _ANAPHORIC_CUE_RE.search(s):
        return False
    if _STEP_CUE_RE.search(s) or _ANAPHORIC_CUE_RE.search(s):
        return True
    if memory is not None and memory.get_active_snapshot() is not None:
        if _CYCLE_EDIT_CUE_RE.search(s) and _EDIT_VERB_RE.search(s):
            return True
        if _MECH_EDIT_CUE_RE.search(s) and _EDIT_VERB_RE.search(s):
            return True
        if _ENERGY_EDIT_CUE_RE.search(s) and _EDIT_VERB_RE.search(s):
            return True
        if _STOICH_EDIT_CUE_RE.search(s) and _EDIT_VERB_RE.search(s):
            return True
        if _EDIT_VERB_RE.search(s) and (
            _ENTITY_REF_CUE_RE.search(s)
            or any(k in s for k in ("催化循环", "循环", "机理", "过渡态", "共振", "反应式", "反应", "步骤", "条件", "温度", "收率", "溶剂", "试剂", "自由能", "剖面图", "能级", "能垒", "单位", "路径", "标题", "样式", "投料表", "当量表", "投料", "当量", "规模", "纯度"))
        ):
            return True
    return False


# ------------------------------------------------------------ 会话记忆核心账本

class SessionMemory:
    """单会话内存化学记忆（实体账本 + 口头缩写 + IR 快照 + 版本化回滚）。"""

    def __init__(self) -> None:
        self.entities: dict[str, EntityRecord] = {}
        self.aliases: dict[str, AliasRecord] = {}
        self.snapshots: list[IRSnapshot] = []
        self.active_ir_uid: str | None = None
        self.label_language: str = ""
        self.preferred_show_english: bool | None = None
        self._next_uid_seq: int = 1
        self._version_seq: int = 0
        self._current_version: int = 0
        self._versions: dict[int, dict] = {0: self._export_state()}

    @property
    def is_empty(self) -> bool:
        return not (
            self.entities
            or self.aliases
            or self.snapshots
            or self.label_language
            or self.preferred_show_english is not None
        )

    @property
    def current_version(self) -> int:
        return self._current_version

    def peek_next_uid(self) -> str:
        return f"ir-{self._next_uid_seq}"

    def clone(self) -> "SessionMemory":
        return copy.deepcopy(self)

    def _export_state(self) -> dict:
        return {
            "entities": copy.deepcopy(self.entities),
            "aliases": copy.deepcopy(self.aliases),
            "snapshots": copy.deepcopy(self.snapshots),
            "active_ir_uid": self.active_ir_uid,
            "label_language": self.label_language,
            "preferred_show_english": self.preferred_show_english,
            "next_uid_seq": self._next_uid_seq,
        }

    def _commit_version(self) -> int:
        self._version_seq += 1
        vid = self._version_seq
        self._versions[vid] = self._export_state()
        self._current_version = vid
        if len(self._versions) > MAX_VERSIONS:
            for old_vid in sorted(k for k in self._versions if k != 0 and k != self._current_version):
                if len(self._versions) <= MAX_VERSIONS:
                    break
                self._versions.pop(old_vid, None)
        return vid

    def restore_version(self, version: int | None) -> bool:
        if version is None or version not in self._versions:
            return False
        st = self._versions[version]
        self.entities = copy.deepcopy(st["entities"])
        self.aliases = copy.deepcopy(st["aliases"])
        self.snapshots = copy.deepcopy(st["snapshots"])
        self.active_ir_uid = st["active_ir_uid"]
        self.label_language = str(st.get("label_language") or "")
        self.preferred_show_english = st.get("preferred_show_english")
        self._next_uid_seq = int(st["next_uid_seq"])
        self._current_version = version
        return True

    def clear(self) -> int:
        """清空当前会话的实体账本、自定义缩写、IR 快照与语言偏好，并提交新版本。"""
        self.entities.clear()
        self.aliases.clear()
        self.snapshots.clear()
        self.active_ir_uid = None
        self.label_language = ""
        self.preferred_show_english = None
        return self._commit_version()

    def set_language_preference(
        self,
        label_language: str = "",
        show_english: bool | None = None,
        *,
        commit: bool = False,
    ) -> None:
        if label_language:
            self.label_language = str(label_language).strip().lower()
        if show_english is not None:
            self.preferred_show_english = bool(show_english)
            if not self.label_language:
                self.label_language = "bilingual" if self.preferred_show_english else "zh"
        if commit:
            self._commit_version()

    # ---- 缩写管理 ----
    def set_alias(self, symbol: str, target: str) -> AliasRecord:
        sym = (symbol or "").strip()
        tgt = (target or "").strip()
        smi, is_sub = resolve_alias_locally(tgt)
        rec = AliasRecord(symbol=sym, target=tgt, smiles=smi, is_substituent=is_sub)
        key = sym.lower()
        if key in self.aliases:
            del self.aliases[key]
        self.aliases[key] = rec
        while len(self.aliases) > MAX_ALIASES:
            oldest = next(iter(self.aliases))
            del self.aliases[oldest]
        self._commit_version()
        return rec

    def get_alias(self, symbol: str) -> AliasRecord | None:
        return self.aliases.get((symbol or "").strip().lower())

    # ---- 实体账本 ----
    def upsert_entity(self, rec: EntityRecord, *, commit: bool = False) -> EntityRecord:
        code = (rec.code or rec.label or rec.name or "").strip()
        if not code:
            return rec
        norm_rec = EntityRecord(
            code=code,
            name=(rec.name or "").strip(),
            label=(rec.label or "").strip(),
            sublabel=(rec.sublabel or "").strip(),
            smiles=(rec.smiles or "").strip(),
            canvas_ids=[str(x).strip() for x in rec.canvas_ids if str(x).strip()],
            ir_uid=(rec.ir_uid or "").strip(),
            kind=(rec.kind or "species").strip(),
            placeholder=bool(rec.placeholder),
        )
        key = code.lower()
        if key in self.entities:
            del self.entities[key]
        self.entities[key] = norm_rec
        while len(self.entities) > MAX_ENTITIES:
            oldest = next(iter(self.entities))
            del self.entities[oldest]
        if commit:
            self._commit_version()
        return norm_rec

    def lookup_entity(self, query: str) -> EntityRecord | None:
        q = (query or "").strip().lower()
        if not q:
            return None
        if q in self.entities:
            return self.entities[q]
        for rec in reversed(list(self.entities.values())):
            if rec.label.strip().lower() == q or rec.name.strip().lower() == q:
                return rec
        return None

    # ---- IR 快照 ----
    def record_snapshot(
        self,
        snap: IRSnapshot,
        *,
        replaced_uid: str | None = None,
        commit: bool = False,
    ) -> IRSnapshot:
        m = _IR_UID_RE.search(snap.uid)
        if m:
            self._next_uid_seq = max(self._next_uid_seq, int(m.group(1)) + 1)
        elif not snap.uid:
            snap.uid = self.peek_next_uid()
            self._next_uid_seq += 1

        target_uid = (replaced_uid or snap.uid).strip()
        idx = next((i for i, s in enumerate(self.snapshots) if s.uid == snap.uid), None)
        if idx is not None:
            self.snapshots[idx] = snap
        else:
            if replaced_uid and target_uid != snap.uid:
                old_idx = next((i for i, s in enumerate(self.snapshots) if s.uid == target_uid), None)
                if old_idx is not None:
                    self.snapshots[old_idx] = snap
                else:
                    self.snapshots.append(snap)
            else:
                self.snapshots.append(snap)

        while len(self.snapshots) > MAX_SNAPSHOTS:
            self.snapshots.pop(0)
        self.active_ir_uid = snap.uid
        if commit:
            self._commit_version()
        return snap

    def get_snapshot(self, uid: str) -> IRSnapshot | None:
        raw = (uid or "").strip().lstrip("#").lower()
        if not raw:
            return None
        if raw.isdigit():
            raw = f"ir-{raw}"
        for s in reversed(self.snapshots):
            if s.uid.lower() == raw:
                return s
        return None

    def get_latest_snapshot(self, kind: str | None = None) -> IRSnapshot | None:
        if kind is None and self.active_ir_uid:
            act = self.get_snapshot(self.active_ir_uid)
            if act is not None:
                return act
        for s in reversed(self.snapshots):
            if kind is None or s.kind == kind:
                return s
        return None

    def get_active_snapshot(self, kind: str | None = None) -> IRSnapshot | None:
        if self.active_ir_uid:
            act = self.get_snapshot(self.active_ir_uid)
            if act is not None and (kind is None or act.kind == kind):
                return act
        return self.get_latest_snapshot(kind=kind)

    # ---- 事务级记忆更新 ----
    def apply_update(self, update: dict | None) -> int:
        if not isinstance(update, dict) or not update:
            return self._current_version

        if update.get("label_language") or update.get("preferred_show_english") is not None:
            self.set_language_preference(
                str(update.get("label_language") or ""),
                update.get("preferred_show_english"),
                commit=False,
            )

        for extra_sn in update.get("extra_snapshots") or []:
            if isinstance(extra_sn, IRSnapshot):
                prev_act = self.active_ir_uid
                self.record_snapshot(copy.deepcopy(extra_sn), replaced_uid=extra_sn.uid, commit=False)
                if prev_act:
                    self.active_ir_uid = prev_act
            elif isinstance(extra_sn, dict):
                sn_obj = IRSnapshot.from_dict(extra_sn)
                prev_act = self.active_ir_uid
                self.record_snapshot(sn_obj, replaced_uid=sn_obj.uid, commit=False)
                if prev_act:
                    self.active_ir_uid = prev_act

        snap_raw = update.get("ir_snapshot")
        replaced_uid = str(update.get("replaced_uid") or "").strip() or None
        if isinstance(snap_raw, IRSnapshot):
            self.record_snapshot(copy.deepcopy(snap_raw), replaced_uid=replaced_uid, commit=False)
        elif isinstance(snap_raw, dict):
            self.record_snapshot(IRSnapshot.from_dict(snap_raw), replaced_uid=replaced_uid, commit=False)

        for item in update.get("entities") or []:
            rec = item if isinstance(item, EntityRecord) else EntityRecord.from_dict(item)
            self.upsert_entity(rec, commit=False)

        edited_frags = [ef for ef in (update.get("edited_fragments") or []) if isinstance(ef, dict)]
        edited_texts = [et for et in (update.get("edited_texts") or []) if isinstance(et, dict)]
        frag_hints: list[tuple[dict, tuple[str, str, str, str]]] = []

        for ef in edited_frags:
            old_id = str(ef.get("old_id") or "").strip()
            new_id = str(ef.get("new_id") or "").strip()
            target_name = str(ef.get("target_name") or "").strip().lower()
            target_smiles = str(ef.get("target_smiles") or "").strip()
            new_smi = str(ef.get("new_smiles") or "").strip()
            new_name = str(ef.get("new_name") or "").strip()
            new_label = str(ef.get("new_label") or "").strip()
            eff_label = new_label or (new_name if _has_cjk(new_name) else "")
            matched_rec: EntityRecord | None = None
            for rec in self.entities.values():
                if old_id and old_id in rec.canvas_ids:
                    matched_rec = rec
                    break
            if matched_rec is None and target_name:
                matched_rec = self.lookup_entity(target_name)
            if matched_rec is None and target_smiles:
                want_csmi = _canon_smiles(target_smiles)
                for rec in reversed(list(self.entities.values())):
                    if rec.smiles and _canon_smiles(rec.smiles) == want_csmi:
                        matched_rec = rec
                        break
            old_hint = (
                matched_rec.name if matched_rec is not None else str(ef.get("target_name") or ""),
                matched_rec.label if matched_rec is not None else "",
                matched_rec.code if matched_rec is not None else "",
                matched_rec.smiles if matched_rec is not None else target_smiles,
            )
            frag_hints.append((ef, old_hint))
            if matched_rec is not None:
                if old_id and old_id in matched_rec.canvas_ids and new_id:
                    matched_rec.canvas_ids = [new_id if cid == old_id else cid for cid in matched_rec.canvas_ids]
                elif new_id:
                    matched_rec.canvas_ids = [new_id]
                if new_smi:
                    matched_rec.smiles = new_smi
                if new_name:
                    matched_rec.name = new_name
                if eff_label:
                    matched_rec.label = eff_label
            elif new_name or new_label:
                self.upsert_entity(
                    EntityRecord(
                        code=eff_label or new_name,
                        name=new_name or eff_label,
                        label=eff_label,
                        smiles=new_smi,
                        canvas_ids=[new_id] if new_id else [],
                    ),
                    commit=False,
                )

        if frag_hints or edited_texts:
            act_snap = self.get_active_snapshot()
            if act_snap is not None:
                _sync_snapshot_with_canvas_edits(act_snap, frag_hints, edited_texts)

        return self._commit_version()

    # ---- 上下文注入格式化 ----
    def _pick_snapshot_for_context(self, raw_text: str) -> IRSnapshot | None:
        m = _IR_UID_RE.search(raw_text or "")
        if m:
            explicit = self.get_snapshot(f"ir-{m.group(1)}")
            if explicit is not None:
                return explicit
        s = raw_text or ""
        if _STOICH_EDIT_CUE_RE.search(s):
            st_snap = self.get_active_snapshot("stoichiometry") or self.get_latest_snapshot("stoichiometry")
            if st_snap is not None:
                return st_snap
        if _ENERGY_EDIT_CUE_RE.search(s):
            ep = self.get_active_snapshot("energy_profile") or self.get_latest_snapshot("energy_profile")
            if ep is not None:
                return ep
        if _CYCLE_EDIT_CUE_RE.search(s) or "催化循环" in s:
            cyc = self.get_active_snapshot("cycle") or self.get_latest_snapshot("cycle")
            if cyc is not None:
                return cyc
        if _MECH_EDIT_CUE_RE.search(s):
            mech = self.get_active_snapshot("mechanism") or self.get_latest_snapshot("mechanism")
            if mech is not None:
                return mech
        if _STEP_CUE_RE.search(s) or any(k in s for k in ("反应", "条件", "温度", "收率", "溶剂", "试剂")):
            rxn = self.get_active_snapshot("reaction") or self.get_latest_snapshot("reaction")
            if rxn is not None:
                return rxn
        return self.get_active_snapshot()

    def format_context(
        self,
        raw_text: str = "",
        *,
        compact: bool = False,
        max_chars: int | None = None,
    ) -> str:
        """格式化为紧凑的 [会话记忆]...[/会话记忆] 上下文块；严禁出现触发分子式开关的敏感词。"""
        if self.is_empty:
            return ""
        budget = max_chars if max_chars is not None else (
            DEFAULT_CONTEXT_BUDGET_LOCAL if compact else DEFAULT_CONTEXT_BUDGET_CLOUD
        )
        clean_req = strip_injected_context(raw_text)
        lines: list[str] = []

        if self.preferred_show_english is not None or self.label_language:
            if self.preferred_show_english is False or self.label_language == "zh":
                lines.append("标签语言偏好: 仅中文 (show_english=false)")
            elif self.label_language == "bilingual":
                lines.append("标签语言偏好: 中英双语 (show_english=true)")
            elif self.label_language == "en" or self.preferred_show_english is True:
                lines.append("标签语言偏好: 英文/双语 (show_english=true)")

        if self.aliases:
            alias_parts = []
            for a in self.aliases.values():
                if a.smiles and not compact:
                    alias_parts.append(f"{a.symbol}={a.target}({a.smiles})")
                else:
                    alias_parts.append(f"{a.symbol}={a.target}")
            lines.append("自定义缩写: " + "; ".join(alias_parts))

        if self.entities:
            req_low = clean_req.lower()
            active = self.get_active_snapshot()
            act_uid = active.uid if active is not None else ""
            ordered = list(self.entities.values())
            prioritized: list[EntityRecord] = []
            others: list[EntityRecord] = []
            for rec in reversed(ordered):
                mentioned = bool(
                    (rec.code and rec.code.lower() in req_low)
                    or (rec.label and rec.label.lower() in req_low)
                    or (rec.name and rec.name.lower() in req_low)
                )
                if mentioned or (act_uid and rec.ir_uid == act_uid):
                    prioritized.append(rec)
                else:
                    others.append(rec)
            ent_limit = 6 if compact else 14
            picked = (prioritized + others)[:ent_limit]
            ent_parts: list[str] = []
            for rec in picked:
                id_tag = f",#{rec.canvas_ids[0]}" if rec.canvas_ids else ""
                name_tag = rec.name if (rec.name and rec.name.lower() != rec.code.lower()) else ""
                meta = f"({name_tag}{id_tag})".replace("(,", "(") if (name_tag or id_tag) else ""
                if rec.smiles and len(rec.smiles) <= (44 if compact else 80):
                    ent_parts.append(f"{rec.code}{meta}={rec.smiles}")
                else:
                    ent_parts.append(f"{rec.code}{meta}")
            lines.append("实体账本: " + "; ".join(ent_parts))

        if detect_revision_intent(clean_req, self):
            snap = self._pick_snapshot_for_context(clean_req)
            if snap is not None:
                ir_json = json.dumps(snap.ir_dict, ensure_ascii=False, separators=(",", ":"))
                overhead = len(MEMORY_BLOCK_START) + len(MEMORY_BLOCK_END) + sum(len(x) + 1 for x in lines) + 90
                avail_ir = max(120, budget - overhead)
                if len(ir_json) > avail_ir:
                    ir_json = _compact_ir_json_for_budget(snap, avail_ir)
                tool_hint = (
                    "draw"
                    if snap.kind == "reaction"
                    else (
                        "draw_mechanism"
                        if snap.kind == "mechanism"
                        else (
                            "draw_energy_profile"
                            if snap.kind == "energy_profile"
                            else ("annotate_properties" if snap.kind == "stoichiometry" else "draw_catalytic_cycle")
                        )
                    )
                )
                lines.append(f"最近IR[{snap.uid}|{snap.kind}]: {ir_json}")
                lines.append(f'增量修改要求: 调{tool_hint}并填revision_of="{snap.uid}"，在上面IR基础上改动并提交完整数组。')

        if not lines:
            return ""
        inner = "\n".join(lines)
        block = f"{MEMORY_BLOCK_START}\n{inner}\n{MEMORY_BLOCK_END}"
        if len(block) > budget:
            keep = max(40, budget - len(MEMORY_BLOCK_START) - len(MEMORY_BLOCK_END) - 5)
            block = f"{MEMORY_BLOCK_START}\n{inner[:keep]}…\n{MEMORY_BLOCK_END}"
        return block


def _compact_ir_json_for_budget(snap: IRSnapshot, avail: int) -> str:
    """在本地模型紧凑上下文预算内尽量保留 IR 骨架（保留步骤/节点与关键字段）。"""
    d = copy.deepcopy(snap.ir_dict)
    if snap.kind == "reaction" and isinstance(d.get("steps"), list):
        for st in d["steps"]:
            for key in ("reactants", "products"):
                for sp in st.get(key) or []:
                    if isinstance(sp, dict) and len(str(sp.get("smiles") or "")) > 24:
                        sp.pop("smiles", None)
    elif snap.kind == "cycle":
        def _trim_cycle_nodes(node_list: list | None) -> None:
            for nd in node_list or []:
                if isinstance(nd, dict):
                    sp = nd.get("species")
                    if isinstance(sp, dict) and len(str(sp.get("smiles") or "")) > 24:
                        sp.pop("smiles", None)

        def _trim_off_cycle(oc_list: list | None) -> None:
            for oc in oc_list or []:
                if isinstance(oc, dict):
                    for sp in oc.get("species") or []:
                        if isinstance(sp, dict) and len(str(sp.get("smiles") or "")) > 24:
                            sp.pop("smiles", None)

        if isinstance(d.get("nodes"), list):
            _trim_cycle_nodes(d["nodes"])
        if isinstance(d.get("off_cycle"), list):
            _trim_off_cycle(d["off_cycle"])
        if isinstance(d.get("cycles"), list):
            for sub in d["cycles"]:
                if isinstance(sub, dict):
                    _trim_cycle_nodes(sub.get("nodes"))
                    _trim_off_cycle(sub.get("off_cycle"))
        if isinstance(d.get("bridges"), list):
            for br in d["bridges"]:
                if isinstance(br, dict):
                    for sp in br.get("species") or []:
                        if isinstance(sp, dict) and len(str(sp.get("smiles") or "")) > 24:
                            sp.pop("smiles", None)
    elif snap.kind == "mechanism" and isinstance(d.get("stages"), list):
        for st in d["stages"]:
            for sp in st.get("species") or []:
                if isinstance(sp, dict) and len(str(sp.get("smiles") or "")) > 28:
                    sp.pop("smiles", None)
    elif snap.kind == "energy_profile":
        d.pop("notes", None)
        if isinstance(d.get("paths"), list):
            for p_item in d["paths"]:
                if isinstance(p_item, dict):
                    for st in p_item.get("states") or []:
                        if isinstance(st, dict) and not st.get("sublabel"):
                            st.pop("sublabel", None)
    elif snap.kind == "stoichiometry":
        if isinstance(d.get("items"), list):
            for it in d["items"]:
                if isinstance(it, dict):
                    if len(str(it.get("smiles") or "")) > 24:
                        it.pop("smiles", None)
                    if not it.get("notes"):
                        it.pop("notes", None)
    s = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    if len(s) <= avail:
        return s
    return s[: max(32, avail - 1)] + "…"


# ------------------------------------------------------------ IR 回填与缩写展开

_ADDITIVE_CUE_RE = re.compile(r"(?:加上|增加|补充|加个|加一个|额外加|\badd\b)", re.IGNORECASE)
_REPLACE_COND_CUE_RE = re.compile(r"(?:条件[改为换成]+|温度[改为换成]+|溶剂[改为换成]+|把.+?[改为换成])")
_CLEAR_COND_CUE_RE = re.compile(r"(?:去掉条件|删除条件|清空条件)")
_CLEAR_YIELD_CUE_RE = re.compile(r"(?:去掉收率|删除收率|不写收率)")
_ARROW_CUE_RE = re.compile(r"(?:箭头|可逆|单向|逆合成|共振|虚线)")
_TEMP_TOKEN_RE = re.compile(r"(?:^\s*(?:rt|r\.t\.|room\s*temp(?:erature)?|常温|室温|加热|回流|reflux|heat(?:ing)?|[Δ△])\s*$|\d+\s*°\s*C)", re.IGNORECASE)
_HEAT_TOKEN_RE = re.compile(r"(?:加热|回流|reflux|heat(?:ing)?|[Δ△]|°\s*C)", re.IGNORECASE)
_AMBIENT_TEMP_RE = re.compile(r"^(?:rt|r\.t\.|room\s*temp(?:erature)?|常温|室温)$", re.IGNORECASE)
_METALS_IN_NAME_RE = re.compile(r"\b(?:Pd|Ni|Cu|Rh|Ru|Ir|Pt|Au|Fe|Co|Mn|Ti|Zr|Cr|Mo|W|Zn)\b")
_CYCLE_CORE_METALS_RE = re.compile(
    r"(?<![A-Za-z])(Sc|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|La|Hf|Ta|Re|Os|Ir|Pt|Au|Hg)(?![a-z])"
)
_GROUP_EXCHANGE_CUE_RE = re.compile(
    r"(?:transmetal|sonogashira|suzuki|stille|negishi|hama|金属转移|基团交换|group[\s_-]?exchange)",
    re.IGNORECASE,
)
_METAL_SWAP_CUE_RE = re.compile(
    r"(?:换成|替换[成为]?|\b(?:replace|swap|switch)\b)",
    re.IGNORECASE,
)


def _extract_cycle_metals(ir: CatalyticCycleIR) -> set[str]:
    """提取催化循环（节点与中心标签）中的核心过渡金属集合，用于防跨体系记忆串台。"""
    texts: list[str] = [ir.title, ir.center_label, ir.center_sublabel]
    if ir.is_dual:
        for sub in ir.cycles:
            texts.extend([sub.center_label, sub.center_sublabel])
            for nd in sub.nodes:
                texts.extend([nd.species.name, nd.label, nd.sublabel])
    else:
        for nd in ir.nodes:
            texts.extend([nd.species.name, nd.label, nd.sublabel])
    metals: set[str] = set()
    for t in texts:
        if t:
            metals.update(_CYCLE_CORE_METALS_RE.findall(t))
    return metals


def _is_set_bridge(br: CycleBridgeIR) -> bool:
    if br.coupling_mode == "electron_transfer":
        return True
    return bool(re.search(r"\bSET\b|单电子|电子转移|e-", br.label or "", re.IGNORECASE))


def _is_group_exchange_cycle(ir: CatalyticCycleIR, raw_request: str = "") -> bool:
    if raw_request and _GROUP_EXCHANGE_CUE_RE.search(raw_request):
        return True
    texts = [ir.title, ir.center_label, ir.center_sublabel]
    for sub in ir.cycles:
        texts.extend([sub.center_label, sub.center_sublabel])
        texts.extend(ed.label for ed in sub.edges)
    return any(_GROUP_EXCHANGE_CUE_RE.search(t) for t in texts if t)


_MEM_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def _has_cjk(text: str) -> bool:
    return bool(text and _MEM_CJK_RE.search(text))


def _canon_smiles(smiles: str) -> str:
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


def _is_stale_english_label(base_label: str, new_text: str) -> bool:
    """判定 base_label 是否为可能覆盖新中文物种名的旧英文化合物名（排除 I/II/1a/INT-1 等编号）。"""
    bl = (base_label or "").strip()
    if not bl or not _has_cjk(new_text) or _has_cjk(bl):
        return False
    if len(bl) >= 4 and any("a" <= ch <= "z" for ch in bl):
        return True
    return False


def _iter_snapshot_species_dicts(ir_dict: dict):
    """遍历 IRSnapshot.ir_dict 中所有 SpeciesIR 字典（支持 compounds / reaction / cycle / mechanism）。"""
    if not isinstance(ir_dict, dict):
        return
    for sp in ir_dict.get("compounds") or []:
        if isinstance(sp, dict):
            yield sp
    for st in ir_dict.get("steps") or []:
        if not isinstance(st, dict):
            continue
        for k in ("reactants", "products", "structures_above", "structures_below"):
            for sp in st.get(k) or []:
                if isinstance(sp, dict):
                    yield sp

    def _walk_cycle_container(c_dict: dict):
        for nd in c_dict.get("nodes") or []:
            if isinstance(nd, dict) and isinstance(nd.get("species"), dict):
                yield nd["species"]
        for ed in c_dict.get("edges") or []:
            if not isinstance(ed, dict):
                continue
            for bk in ("entering", "leaving"):
                for br in ed.get(bk) or []:
                    if isinstance(br, dict):
                        for sp in br.get("species") or []:
                            if isinstance(sp, dict):
                                yield sp
        for oc in c_dict.get("off_cycle") or []:
            if isinstance(oc, dict):
                for sp in oc.get("species") or []:
                    if isinstance(sp, dict):
                        yield sp

    yield from _walk_cycle_container(ir_dict)
    for sub in ir_dict.get("cycles") or []:
        if isinstance(sub, dict):
            yield from _walk_cycle_container(sub)
    for br in ir_dict.get("bridges") or []:
        if isinstance(br, dict):
            for sp in br.get("species") or []:
                if isinstance(sp, dict):
                    yield sp
    for st in ir_dict.get("stages") or []:
        if isinstance(st, dict):
            for sp in st.get("species") or []:
                if isinstance(sp, dict):
                    yield sp


def _sync_snapshot_with_canvas_edits(
    snap: IRSnapshot,
    frag_hints: list[tuple[dict, tuple[str, str, str, str]]],
    edited_texts: list[dict],
) -> None:
    """将 edit_canvas 的 replace_fragment / update_text 变更同步回当前活跃 IRSnapshot，避免后续多轮修订回退旧英文标签。"""
    for ef, (old_name, old_label, old_code, old_smi) in frag_hints:
        old_id = str(ef.get("old_id") or "").strip()
        new_id = str(ef.get("new_id") or "").strip()
        target_name = str(ef.get("target_name") or "").strip().lower()
        target_smi = str(ef.get("target_smiles") or old_smi or "").strip()
        want_csmi = _canon_smiles(target_smi) if target_smi else ""
        new_name = str(ef.get("new_name") or "").strip()
        new_label = str(ef.get("new_label") or "").strip()
        new_smi = str(ef.get("new_smiles") or "").strip()
        eff_label = new_label or (new_name if _has_cjk(new_name) else "")

        match_keys = {
            k.strip().lower()
            for k in (target_name, old_name, old_label, old_code)
            if k and k.strip()
        }
        frag_idx_match: int | None = None
        if old_id and old_id in snap.canvas_fragment_ids:
            frag_idx_match = snap.canvas_fragment_ids.index(old_id)
            if new_id:
                snap.canvas_fragment_ids[frag_idx_match] = new_id

        updated = False
        non_ph_idx = 0
        for sp_dict in _iter_snapshot_species_dicts(snap.ir_dict):
            is_ph = bool(sp_dict.get("placeholder")) and not str(sp_dict.get("smiles") or "").strip()
            sp_keys = {
                str(sp_dict.get(k) or "").strip().lower()
                for k in ("name", "label")
                if str(sp_dict.get(k) or "").strip()
            }
            sp_smi = str(sp_dict.get("smiles") or "").strip()
            hit = bool(match_keys and (sp_keys & match_keys))
            if not hit and want_csmi and sp_smi and _canon_smiles(sp_smi) == want_csmi:
                hit = True
            if not hit and not is_ph and frag_idx_match is not None and non_ph_idx == frag_idx_match:
                hit = True
            if not is_ph:
                non_ph_idx += 1
            if hit:
                if new_name:
                    sp_dict["name"] = new_name
                if eff_label:
                    sp_dict["label"] = eff_label
                elif new_name and _is_stale_english_label(str(sp_dict.get("label") or ""), new_name):
                    sp_dict["label"] = new_name
                if new_smi:
                    sp_dict["smiles"] = new_smi
                updated = True
                break
        _ = updated

    for et in edited_texts:
        old_t = str(et.get("old_text") or et.get("target_text") or "").strip()
        new_t = str(et.get("new_text") or "").strip()
        if not new_t or not old_t:
            continue
        ol = old_t.lower()
        for sp_dict in _iter_snapshot_species_dicts(snap.ir_dict):
            for k in ("label", "name"):
                val = str(sp_dict.get(k) or "").strip()
                if val and val.lower() == ol:
                    sp_dict[k] = new_t
                    if k == "name" and _has_cjk(new_t) and _is_stale_english_label(str(sp_dict.get("label") or ""), new_t):
                        sp_dict["label"] = new_t


def _species_match_keys(sp: SpeciesIR) -> list[str]:
    keys: list[str] = []
    for raw in (sp.label, sp.name):
        s = (raw or "").strip().lower()
        if s and s not in keys:
            keys.append(s)
    return keys


def _register_species_in_map(sp: SpeciesIR, name_map: dict[str, SpeciesIR], smi_map: dict[str, SpeciesIR]) -> None:
    for k in _species_match_keys(sp):
        name_map.setdefault(k, sp)
    if sp.smiles:
        csmi = _canon_smiles(sp.smiles)
        if csmi:
            smi_map.setdefault(csmi, sp)


def _species_halogen_conflict(cand: SpeciesIR | None, base: SpeciesIR | None) -> bool:
    if cand is None or base is None:
        return False
    from .agent.guards import _species_halogens

    ch = _species_halogens(cand, include_node_ligands=True)
    bh = _species_halogens(base, include_node_ligands=True)
    return bool(ch and bh and ch != bh)


def _extract_loop_ir_halogens(
    nodes: list[CycleNodeIR],
    edges: list[CycleEdgeIR],
    off_cycle: list[OffCycleBranchIR],
) -> set[str]:
    from .agent.guards import _species_halogens, _text_halogens

    hals: set[str] = set()
    for nd in nodes:
        hals.update(_species_halogens(nd.species, include_node_ligands=True))
        for txt in (nd.label, nd.sublabel):
            if txt:
                hals.update(_text_halogens(txt, include_node_ligands=True))
    for ed in edges:
        for br in ed.entering + ed.leaving:
            for sp in br.species:
                hals.update(_species_halogens(sp))
            if br.text:
                hals.update(_text_halogens(br.text))
        for r in ed.reagents:
            hals.update(_text_halogens(r))
    for oc in off_cycle:
        if (oc.kind or "").strip().lower() == "precatalyst":
            continue
        for sp in oc.species:
            hals.update(_species_halogens(sp, include_node_ligands=True))
        if oc.label:
            hals.update(_text_halogens(oc.label, include_node_ligands=True))
    return hals


def _extract_cycle_halogens(cyc: CatalyticCycleIR) -> set[str]:
    from .agent.guards import _species_halogens, _text_halogens

    hals: set[str] = set()
    if cyc.is_dual:
        for sub in cyc.cycles:
            hals.update(_extract_loop_ir_halogens(sub.nodes, sub.edges, sub.off_cycle))
        for br in cyc.bridges:
            for sp in br.species:
                hals.update(_species_halogens(sp, include_node_ligands=True))
            if br.label:
                hals.update(_text_halogens(br.label, include_node_ligands=True))
            for r in br.reagents:
                hals.update(_text_halogens(r, include_node_ligands=True))
    else:
        hals.update(_extract_loop_ir_halogens(cyc.nodes, cyc.edges, cyc.off_cycle))
    return hals


def _find_matching_base_species(
    cand: SpeciesIR,
    name_map: dict[str, SpeciesIR],
    smi_map: dict[str, SpeciesIR],
    fallback_sp: SpeciesIR | None = None,
) -> SpeciesIR | None:
    for k in _species_match_keys(cand):
        hit = name_map.get(k)
        if hit is not None and not _species_halogen_conflict(cand, hit):
            return hit
    if cand.smiles:
        csmi = _canon_smiles(cand.smiles)
        hit = smi_map.get(csmi) if csmi else None
        if hit is not None and not _species_halogen_conflict(cand, hit):
            return hit
    if fallback_sp is not None and not _species_halogen_conflict(cand, fallback_sp):
        if any(k in _species_match_keys(fallback_sp) for k in _species_match_keys(cand)):
            return fallback_sp
        if cand.smiles and fallback_sp.smiles and _canon_smiles(cand.smiles) == _canon_smiles(fallback_sp.smiles):
            return fallback_sp
    return None


def _merge_species_from_base(cand: SpeciesIR, matched_base: SpeciesIR | None, memory: SessionMemory | None) -> SpeciesIR:
    out = SpeciesIR(
        name=cand.name,
        smiles=cand.smiles,
        label=cand.label,
        sublabel=cand.sublabel,
        placeholder=cand.placeholder,
        coord_template=cand.coord_template,
        template_params=dict(cand.template_params or {}),
        coeff=cand.coeff,
    )
    if matched_base is not None and not _species_halogen_conflict(cand, matched_base):
        if not out.smiles and matched_base.smiles and not out.placeholder:
            out.smiles = matched_base.smiles
        if not out.label and matched_base.label:
            if not _is_stale_english_label(matched_base.label, out.name):
                out.label = matched_base.label
        if not out.sublabel and matched_base.sublabel:
            out.sublabel = matched_base.sublabel
    return expand_species_with_aliases(out, memory)


def expand_species_with_aliases(sp: SpeciesIR, memory: SessionMemory | None) -> SpeciesIR:
    """用会话实体账本和自定义缩写离线补全单个 SpeciesIR 的 SMILES/名称（严禁以英文覆写中文名称/标签）。"""
    if memory is None:
        return sp
    out = SpeciesIR(
        name=sp.name,
        smiles=sp.smiles,
        label=sp.label,
        sublabel=sp.sublabel,
        placeholder=sp.placeholder,
        coord_template=sp.coord_template,
        template_params=dict(sp.template_params or {}),
    )
    if out.coord_template:
        return out
    if not out.placeholder:
        for cand in (out.label, out.name):
            if not cand:
                continue
            ent = memory.lookup_entity(cand)
            if ent is None:
                continue
            if not out.smiles and ent.smiles:
                out.smiles = ent.smiles
            if ent.label and not out.label:
                if not _is_stale_english_label(ent.label, out.name):
                    out.label = ent.label
            elif not out.label and _has_cjk(out.name):
                out.label = out.name
            if ent.name and (not out.name or out.name.lower() == ent.code.lower()):
                if _has_cjk(out.name) and not _has_cjk(ent.name):
                    # 严禁将中文物种名（如“碘苯”）覆写为英文名（如“iodobenzene”）
                    if not out.label:
                        out.label = out.name
                else:
                    if not out.label and ent.code.lower() != ent.name.lower():
                        out.label = ent.code
                    out.name = ent.name
            if out.smiles:
                break

    if not out.smiles and not out.placeholder:
        for query in (out.name, out.label):
            if not query:
                continue
            for alias in memory.aliases.values():
                smi = expand_formula_with_alias(query, alias)
                if smi:
                    out.smiles = smi
                    if not out.name:
                        out.name = query
                    break
            if out.smiles:
                break
    return out


def _conflicts_with_new_cond(old_item: str, new_items: list[str]) -> bool:
    ol = old_item.strip().lower()
    if any(ol == n.strip().lower() for n in new_items):
        return True
    has_new_temp = any(_TEMP_TOKEN_RE.search(n) or _HEAT_TOKEN_RE.search(n) for n in new_items)
    if has_new_temp and (_AMBIENT_TEMP_RE.match(old_item.strip()) or _TEMP_TOKEN_RE.search(old_item)):
        return True
    return False


def _merge_conditions(prev_conds: list[str], new_conds: list[str], raw_request: str) -> list[str]:
    if not new_conds:
        return [] if _CLEAR_COND_CUE_RE.search(raw_request or "") else list(prev_conds)
    if not prev_conds:
        return list(new_conds)
    if _ADDITIVE_CUE_RE.search(raw_request or "") and not _REPLACE_COND_CUE_RE.search(raw_request or ""):
        kept_prev = [c for c in prev_conds if not _conflicts_with_new_cond(c, new_conds)]
        merged = list(kept_prev)
        seen = {c.strip().lower() for c in merged}
        for c in new_conds:
            if c.strip().lower() not in seen:
                merged.append(c)
                seen.add(c.strip().lower())
        return merged
    return list(new_conds)


def _infer_target_snapshot(
    memory: SessionMemory | None,
    explicit_uid: str,
    kind: str,
    raw_request: str,
) -> IRSnapshot | None:
    if memory is None:
        return None
    if explicit_uid:
        snap = memory.get_snapshot(explicit_uid)
        if snap is not None and snap.kind == kind:
            return snap
        return None
    if not detect_revision_intent(raw_request, memory):
        return None
    return memory.get_active_snapshot(kind) or memory.get_latest_snapshot(kind)


def backfill_reaction_plan(
    plan: dict,
    memory: SessionMemory | None,
    raw_request: str = "",
) -> tuple[dict, IRSnapshot | None]:
    """基于最近反应 IR 快照与会话缩写，补全增量编辑返回的 reaction_steps（返回新 plan, 目标快照）。"""
    if not isinstance(plan, dict):
        return plan, None
    out = dict(plan)
    new_ir = pathway_from_plan(out)
    if new_ir is None:
        return out, None

    explicit_uid = str(out.get("revision_of") or "").strip()
    target_snap = _infer_target_snapshot(memory, explicit_uid, "reaction", raw_request)

    if target_snap is not None:
        base_ir = ReactionPathwayIR.from_dict(target_snap.ir_dict)
        if not new_ir.title and base_ir.title:
            new_ir.title = base_ir.title

        base_species_map: dict[str, SpeciesIR] = {}
        base_smiles_map: dict[str, SpeciesIR] = {}
        for bst in base_ir.steps:
            for bsp in bst.reactants + bst.products + bst.structures_above + bst.structures_below:
                _register_species_in_map(bsp, base_species_map, base_smiles_map)

        req = raw_request or ""
        for idx, st in enumerate(new_ir.steps):
            prev_st = base_ir.steps[idx] if idx < len(base_ir.steps) else None
            for role_attr in ("reactants", "products", "structures_above", "structures_below"):
                sp_list = getattr(st, role_attr)
                prev_list = getattr(prev_st, role_attr) if prev_st is not None else []
                updated_list: list[SpeciesIR] = []
                for s_idx, sp in enumerate(sp_list):
                    p_sp = prev_list[s_idx] if s_idx < len(prev_list) else None
                    matched_base = _find_matching_base_species(sp, base_species_map, base_smiles_map, fallback_sp=p_sp)
                    updated_list.append(_merge_species_from_base(sp, matched_base, memory))
                setattr(st, role_attr, updated_list)

            if prev_st is not None:
                if not st.reagents_above and prev_st.reagents_above and not _CLEAR_COND_CUE_RE.search(req):
                    st.reagents_above = list(prev_st.reagents_above)
                st.conditions_below = _merge_conditions(prev_st.conditions_below, st.conditions_below, req)
                if not st.yield_text and prev_st.yield_text and not _CLEAR_YIELD_CUE_RE.search(req):
                    st.yield_text = prev_st.yield_text
                if st.arrow_type == "single" and prev_st.arrow_type != "single" and not _ARROW_CUE_RE.search(req):
                    st.arrow_type = prev_st.arrow_type

        out["revision_of"] = target_snap.uid
        out["reaction_steps"] = [s.to_dict() for s in new_ir.steps]
        out.pop("reaction", None)
        if new_ir.title:
            out["title"] = new_ir.title
        return out, target_snap

    # 非修订模式：仍展开别名/实体 SMILES
    for st in new_ir.steps:
        st.reactants = [expand_species_with_aliases(sp, memory) for sp in st.reactants]
        st.products = [expand_species_with_aliases(sp, memory) for sp in st.products]
    if out.get("reaction_steps"):
        out["reaction_steps"] = [s.to_dict() for s in new_ir.steps]
    elif out.get("reaction"):
        out["reaction_steps"] = [s.to_dict() for s in new_ir.steps]
        out.pop("reaction", None)
    return out, None


def _expand_branch_species(br: CycleBranchIR, memory: SessionMemory | None) -> CycleBranchIR:
    return CycleBranchIR(
        direction=br.direction,
        species=[expand_species_with_aliases(sp, memory) for sp in br.species],
        text=br.text,
    )


def _expand_off_cycle_branch(oc: OffCycleBranchIR, memory: SessionMemory | None) -> OffCycleBranchIR:
    return OffCycleBranchIR(
        node_index=oc.node_index,
        species=[expand_species_with_aliases(sp, memory) for sp in oc.species],
        label=oc.label,
        sublabel=oc.sublabel,
        arrow_type=oc.arrow_type,
        reagents=list(oc.reagents),
        kind=oc.kind,
        side=oc.side,
    )


def _expand_bridge_species(br: CycleBridgeIR, memory: SessionMemory | None) -> CycleBridgeIR:
    return CycleBridgeIR(
        kind=br.kind,
        from_cycle=br.from_cycle,
        from_node=br.from_node,
        from_edge=br.from_edge,
        to_cycle=br.to_cycle,
        to_node=br.to_node,
        to_edge=br.to_edge,
        label=br.label,
        reagents=list(br.reagents),
        arrow_type=br.arrow_type,
        species=[expand_species_with_aliases(sp, memory) for sp in br.species],
        coupling_mode=br.coupling_mode,
    )


def _backfill_branch_list(
    new_branches: list[CycleBranchIR],
    base_branches: list[CycleBranchIR] | None,
    name_map: dict[str, SpeciesIR],
    smi_map: dict[str, SpeciesIR],
    memory: SessionMemory | None,
    *,
    halogen_changed: bool = False,
) -> list[CycleBranchIR]:
    from .agent.guards import _species_halogens, _text_halogens

    if not new_branches:
        if halogen_changed:
            kept: list[CycleBranchIR] = []
            for b in (base_branches or []):
                has_hal = bool(_text_halogens(b.text)) or any(_species_halogens(sp) for sp in b.species)
                if not has_hal:
                    kept.append(_expand_branch_species(copy.deepcopy(b), memory))
            return kept
        return [_expand_branch_species(copy.deepcopy(b), memory) for b in (base_branches or [])]
    out_brs: list[CycleBranchIR] = []
    for b_idx, br in enumerate(new_branches):
        b_base = base_branches[b_idx] if (base_branches and b_idx < len(base_branches)) else None
        base_sps = b_base.species if b_base is not None else []
        merged_sps: list[SpeciesIR] = []
        for s_idx, sp in enumerate(br.species):
            fb = base_sps[s_idx] if s_idx < len(base_sps) else None
            matched = _find_matching_base_species(sp, name_map, smi_map, fallback_sp=fb)
            merged_sps.append(_merge_species_from_base(sp, matched, memory))
        base_txt = b_base.text if (b_base is not None and not merged_sps) else ""
        if base_txt and halogen_changed and _text_halogens(base_txt):
            base_txt = ""
        out_brs.append(
            CycleBranchIR(
                direction=br.direction,
                species=merged_sps,
                text=br.text or base_txt,
            )
        )
    return out_brs


def _backfill_off_cycle_list(
    new_off: list[OffCycleBranchIR],
    base_off: list[OffCycleBranchIR] | None,
    name_map: dict[str, SpeciesIR],
    smi_map: dict[str, SpeciesIR],
    memory: SessionMemory | None,
) -> list[OffCycleBranchIR]:
    out_ocs: list[OffCycleBranchIR] = []
    base_by_node = {oc.node_index: oc for oc in (base_off or [])}
    for idx, oc in enumerate(new_off):
        boc = base_by_node.get(oc.node_index) or (
            base_off[idx] if (base_off and idx < len(base_off)) else None
        )
        base_sps = boc.species if boc is not None else []
        merged_sps: list[SpeciesIR] = []
        for s_idx, sp in enumerate(oc.species):
            fb = base_sps[s_idx] if s_idx < len(base_sps) else None
            matched = _find_matching_base_species(sp, name_map, smi_map, fallback_sp=fb)
            merged_sps.append(_merge_species_from_base(sp, matched, memory))
        out_ocs.append(
            OffCycleBranchIR(
                node_index=oc.node_index,
                species=merged_sps,
                label=oc.label or (boc.label if (boc is not None and not _is_stale_english_label(boc.label, oc.label)) else ""),
                sublabel=oc.sublabel or (boc.sublabel if boc is not None else ""),
                arrow_type=oc.arrow_type,
                reagents=list(oc.reagents),
                kind=oc.kind,
                side=oc.side,
            )
        )
    return out_ocs


def _backfill_cycle_loop_parts(
    new_nodes: list[CycleNodeIR],
    new_edges: list[CycleEdgeIR],
    new_off_cycle: list[OffCycleBranchIR],
    base_nodes: list[CycleNodeIR] | None,
    base_edges: list[CycleEdgeIR] | None,
    base_off_cycle: list[OffCycleBranchIR] | None,
    memory: SessionMemory | None,
    raw_request: str,
    *,
    extra_base_name_map: dict[str, SpeciesIR] | None = None,
    extra_base_smi_map: dict[str, SpeciesIR] | None = None,
) -> tuple[list[CycleNodeIR], list[CycleEdgeIR], list[OffCycleBranchIR]]:
    req = raw_request or ""
    base_name_map: dict[str, SpeciesIR] = dict(extra_base_name_map or {})
    base_smi_map: dict[str, SpeciesIR] = dict(extra_base_smi_map or {})
    for bnd in base_nodes or []:
        _register_species_in_map(bnd.species, base_name_map, base_smi_map)
    for bed in base_edges or []:
        for br in bed.entering + bed.leaving:
            for bsp in br.species:
                _register_species_in_map(bsp, base_name_map, base_smi_map)
    for boc in base_off_cycle or []:
        for bsp in boc.species:
            _register_species_in_map(bsp, base_name_map, base_smi_map)

    new_loop_hals = _extract_loop_ir_halogens(new_nodes, new_edges, new_off_cycle)
    base_loop_hals = (
        _extract_loop_ir_halogens(base_nodes or [], base_edges or [], base_off_cycle or [])
        if (base_nodes or base_edges)
        else set()
    )
    loop_hal_changed = bool(new_loop_hals and base_loop_hals and new_loop_hals != base_loop_hals)

    if base_nodes is not None and len(new_nodes) == len(base_nodes):
        out_nodes: list[CycleNodeIR] = []
        for nd, bnd in zip(new_nodes, base_nodes):
            old_metals = set(_METALS_IN_NAME_RE.findall(bnd.species.name))
            new_metals = set(_METALS_IN_NAME_RE.findall(nd.species.name))
            metal_changed = bool(old_metals and new_metals and old_metals != new_metals)
            hal_changed = _species_halogen_conflict(nd.species, bnd.species)
            matched_sp = None if (metal_changed or hal_changed) else _find_matching_base_species(
                nd.species, base_name_map, base_smi_map, fallback_sp=bnd.species
            )
            sp = _merge_species_from_base(nd.species, matched_sp, memory)
            outer_lbl = nd.label
            if not outer_lbl and bnd.label and not hal_changed and not _is_stale_english_label(bnd.label, sp.name):
                outer_lbl = bnd.label
            outer_sub = nd.sublabel
            if not outer_sub and bnd.sublabel and not metal_changed and not hal_changed:
                outer_sub = bnd.sublabel
            out_nodes.append(CycleNodeIR(species=sp, label=outer_lbl, sublabel=outer_sub))
    else:
        out_nodes = [
            CycleNodeIR(
                species=_merge_species_from_base(
                    nd.species,
                    _find_matching_base_species(nd.species, base_name_map, base_smi_map),
                    memory,
                ),
                label=nd.label,
                sublabel=nd.sublabel,
            )
            for nd in new_nodes
        ]

    if base_edges is not None and len(new_edges) == len(base_edges):
        out_edges: list[CycleEdgeIR] = []
        for ed, bed in zip(new_edges, base_edges):
            entering = _backfill_branch_list(
                ed.entering, bed.entering, base_name_map, base_smi_map, memory, halogen_changed=loop_hal_changed
            )
            leaving = _backfill_branch_list(
                ed.leaving, bed.leaving, base_name_map, base_smi_map, memory, halogen_changed=loop_hal_changed
            )
            arrow_t = (
                bed.arrow_type
                if (ed.arrow_type == "single" and bed.arrow_type != "single" and not _ARROW_CUE_RE.search(req))
                else ed.arrow_type
            )
            out_edges.append(
                CycleEdgeIR(
                    label=ed.label or bed.label,
                    reagents=list(ed.reagents) if ed.reagents else list(bed.reagents),
                    arrow_type=arrow_t,
                    entering=entering,
                    leaving=leaving,
                )
            )
    else:
        out_edges = [
            CycleEdgeIR(
                label=ed.label,
                reagents=list(ed.reagents),
                arrow_type=ed.arrow_type,
                entering=_backfill_branch_list(ed.entering, None, base_name_map, base_smi_map, memory),
                leaving=_backfill_branch_list(ed.leaving, None, base_name_map, base_smi_map, memory),
            )
            for ed in new_edges
        ]

    drop_off = bool(re.search(r"(?:去掉|删除|移除).*(?:失活|静息态|副平衡|off[-_\s]?cycle)", req, re.IGNORECASE))
    if new_off_cycle:
        out_off = _backfill_off_cycle_list(new_off_cycle, base_off_cycle, base_name_map, base_smi_map, memory)
    elif base_off_cycle and not drop_off and len(out_nodes) == len(base_nodes or []):
        out_off = [_expand_off_cycle_branch(copy.deepcopy(oc), memory) for oc in base_off_cycle]
    else:
        out_off = []

    return out_nodes, out_edges, out_off


def backfill_cycle_plan(
    plan: dict,
    memory: SessionMemory | None,
    raw_request: str = "",
) -> tuple[dict, IRSnapshot | None]:
    """基于最近催化循环 IR 快照与会话缩写，补全增量编辑返回的单/双催化循环参数。"""
    if not isinstance(plan, dict):
        return plan, None
    out = copy.deepcopy(plan)
    if isinstance(out.get("draw_catalytic_cycle"), dict):
        key = "draw_catalytic_cycle"
        raw_cyc = out[key]
    elif isinstance(out.get("catalytic_cycle"), dict):
        key = "catalytic_cycle"
        raw_cyc = out[key]
    else:
        key = ""
        raw_cyc = out

    try:
        new_ir = CatalyticCycleIR.from_dict(raw_cyc)
    except Exception:
        return out, None

    explicit_uid = str(raw_cyc.get("revision_of") or out.get("revision_of") or "").strip()
    target_snap = _infer_target_snapshot(memory, explicit_uid, "cycle", raw_request)

    if target_snap is not None:
        base_ir = CatalyticCycleIR.from_dict(target_snap.ir_dict)
        if not explicit_uid:
            new_metals = _extract_cycle_metals(new_ir)
            base_metals = _extract_cycle_metals(base_ir)
            if new_metals and base_metals and new_metals.isdisjoint(base_metals):
                # 仅当用户明确要求将原金属替换/切换为新金属（且提及原金属或处于单环替换语境）时允许回填；
                # 跨体系双循环（如 Ir/Ni -> Pd/Cu）或非替换语句直接放弃回填，严防记忆串台。
                req_text = raw_request or ""
                is_explicit_metal_swap = bool(
                    _METAL_SWAP_CUE_RE.search(req_text)
                    and any(m in req_text for m in base_metals)
                )
                if not is_explicit_metal_swap:
                    target_snap = None
            if target_snap is not None:
                new_hals = _extract_cycle_halogens(new_ir)
                base_hals = _extract_cycle_halogens(base_ir)
                if new_hals and base_hals and new_hals.isdisjoint(base_hals):
                    target_snap = None

    if target_snap is not None:
        base_ir = CatalyticCycleIR.from_dict(target_snap.ir_dict)
        if not new_ir.title and base_ir.title:
            new_ir.title = base_ir.title
        if not new_ir.center_label and base_ir.center_label:
            new_ir.center_label = base_ir.center_label
        if not new_ir.center_sublabel and base_ir.center_sublabel:
            new_ir.center_sublabel = base_ir.center_sublabel
        if not new_ir.style and base_ir.style:
            new_ir.style = base_ir.style

        if new_ir.is_dual:
            base_loops = base_ir.cycles if base_ir.is_dual else []
            dual_name_map: dict[str, SpeciesIR] = {}
            dual_smi_map: dict[str, SpeciesIR] = {}
            for bsub in base_loops:
                for bnd in bsub.nodes:
                    _register_species_in_map(bnd.species, dual_name_map, dual_smi_map)
                for bed in bsub.edges:
                    for bbr in bed.entering + bed.leaving:
                        for bsp in bbr.species:
                            _register_species_in_map(bsp, dual_name_map, dual_smi_map)
                for boc in bsub.off_cycle:
                    for bsp in boc.species:
                        _register_species_in_map(bsp, dual_name_map, dual_smi_map)
            for bbr in base_ir.bridges:
                for bsp in bbr.species:
                    _register_species_in_map(bsp, dual_name_map, dual_smi_map)

            new_cycles: list[CycleSubLoopIR] = []
            for idx, sub in enumerate(new_ir.cycles):
                bsub = base_loops[idx] if idx < len(base_loops) else None
                nn, ne, noc = _backfill_cycle_loop_parts(
                    sub.nodes,
                    sub.edges,
                    sub.off_cycle,
                    bsub.nodes if bsub is not None else None,
                    bsub.edges if bsub is not None else None,
                    bsub.off_cycle if bsub is not None else None,
                    memory,
                    raw_request,
                    extra_base_name_map=dual_name_map,
                    extra_base_smi_map=dual_smi_map,
                )
                new_cycles.append(
                    CycleSubLoopIR(
                        id=sub.id or (bsub.id if bsub is not None else f"cycle_{idx + 1}"),
                        nodes=nn,
                        edges=ne,
                        direction=sub.direction,
                        center_label=sub.center_label or (bsub.center_label if bsub is not None else ""),
                        center_sublabel=sub.center_sublabel or (bsub.center_sublabel if bsub is not None else ""),
                        off_cycle=noc,
                        start_angle_deg=(
                            sub.start_angle_deg
                            if sub.start_angle_deg is not None
                            else (bsub.start_angle_deg if bsub is not None else None)
                        ),
                    )
                )
            new_ir.cycles = new_cycles
            drop_bridge = bool(re.search(r"(?:去掉|删除|移除).*(?:桥接|bridge)", raw_request or "", re.IGNORECASE))
            if new_ir.bridges:
                filled_bridges: list[CycleBridgeIR] = []
                for b_idx, br in enumerate(new_ir.bridges):
                    b_base = base_ir.bridges[b_idx] if (base_ir.is_dual and b_idx < len(base_ir.bridges)) else None
                    base_sps = b_base.species if b_base is not None else []
                    br_sps = [
                        _merge_species_from_base(
                            sp,
                            _find_matching_base_species(
                                sp,
                                dual_name_map,
                                dual_smi_map,
                                fallback_sp=(base_sps[s_i] if s_i < len(base_sps) else None),
                            ),
                            memory,
                        )
                        for s_i, sp in enumerate(br.species)
                    ]
                    filled_bridges.append(
                        CycleBridgeIR(
                            kind=br.kind,
                            from_cycle=br.from_cycle,
                            from_node=br.from_node,
                            from_edge=br.from_edge,
                            to_cycle=br.to_cycle,
                            to_node=br.to_node,
                            to_edge=br.to_edge,
                            label=br.label,
                            reagents=list(br.reagents),
                            arrow_type=br.arrow_type,
                            species=br_sps,
                            coupling_mode=br.coupling_mode,
                        )
                    )
                new_ir.bridges = filled_bridges
            elif base_ir.is_dual and base_ir.bridges and not drop_bridge:
                is_ge_target = _is_group_exchange_cycle(new_ir, raw_request)
                inherited = [
                    _expand_bridge_species(copy.deepcopy(br), memory)
                    for br in base_ir.bridges
                    if not (is_ge_target and _is_set_bridge(br))
                ]
                new_ir.bridges = inherited
        else:
            b_nodes = base_ir.nodes if not base_ir.is_dual else None
            b_edges = base_ir.edges if not base_ir.is_dual else None
            b_off = base_ir.off_cycle if not base_ir.is_dual else None
            nn, ne, noc = _backfill_cycle_loop_parts(
                new_ir.nodes,
                new_ir.edges,
                new_ir.off_cycle,
                b_nodes,
                b_edges,
                b_off,
                memory,
                raw_request,
            )
            new_ir.nodes = nn
            new_ir.edges = ne
            new_ir.off_cycle = noc

        new_ir.revision_of = target_snap.uid
        ir_dict = new_ir.to_dict()
        if key:
            out[key] = ir_dict
            out["revision_of"] = target_snap.uid
        else:
            out.update(ir_dict)
        return out, target_snap

    if new_ir.is_dual:
        for sub in new_ir.cycles:
            for nd in sub.nodes:
                nd.species = expand_species_with_aliases(nd.species, memory)
            for ed in sub.edges:
                ed.entering = [_expand_branch_species(b, memory) for b in ed.entering]
                ed.leaving = [_expand_branch_species(b, memory) for b in ed.leaving]
            sub.off_cycle = [_expand_off_cycle_branch(oc, memory) for oc in sub.off_cycle]
        new_ir.bridges = [_expand_bridge_species(br, memory) for br in new_ir.bridges]
    else:
        for nd in new_ir.nodes:
            nd.species = expand_species_with_aliases(nd.species, memory)
        for ed in new_ir.edges:
            ed.entering = [_expand_branch_species(b, memory) for b in ed.entering]
            ed.leaving = [_expand_branch_species(b, memory) for b in ed.leaving]
        new_ir.off_cycle = [_expand_off_cycle_branch(oc, memory) for oc in new_ir.off_cycle]

    ir_dict = new_ir.to_dict()
    if key:
        out[key] = ir_dict
    else:
        out.update(ir_dict)
    return out, None


def backfill_mechanism_plan(
    plan: dict,
    memory: SessionMemory | None,
    raw_request: str = "",
) -> tuple[dict, IRSnapshot | None]:
    """基于最近机理 IR 快照与会话缩写，补全增量编辑返回的 draw_mechanism 参数。"""
    if not isinstance(plan, dict):
        return plan, None
    out = copy.deepcopy(plan)
    if isinstance(out.get("draw_mechanism"), dict):
        key = "draw_mechanism"
        raw_mech = out[key]
    elif isinstance(out.get("mechanism"), dict):
        key = "mechanism"
        raw_mech = out[key]
    else:
        key = ""
        raw_mech = out

    explicit_uid = str(raw_mech.get("revision_of") or out.get("revision_of") or "").strip()
    target_snap = _infer_target_snapshot(memory, explicit_uid, "mechanism", raw_request)

    merged_raw = copy.deepcopy(raw_mech)
    base_ir: MechanismIR | None = None
    if target_snap is not None:
        try:
            base_ir = MechanismIR.from_dict(target_snap.ir_dict)
        except Exception:
            base_ir = None

    if target_snap is not None and base_ir is not None:
        stage_alias_to_id: dict[str, str] = {}
        for st in base_ir.stages:
            stage_alias_to_id[st.id.lower()] = st.id
            lbl_key = (st.label or "").strip().lower()
            if lbl_key and lbl_key not in stage_alias_to_id:
                stage_alias_to_id[lbl_key] = st.id

        if not merged_raw.get("stages"):
            merged_raw["stages"] = copy.deepcopy(target_snap.ir_dict.get("stages") or [])
            for top_k in ("layout", "title", "style", "charge_style"):
                if not merged_raw.get(top_k) and target_snap.ir_dict.get(top_k):
                    merged_raw[top_k] = target_snap.ir_dict[top_k]

        raw_arrows = merged_raw.get("arrows")
        if isinstance(raw_arrows, list):
            norm_arrows = []
            for a_item in raw_arrows:
                if isinstance(a_item, dict):
                    ac = copy.deepcopy(a_item)
                    for fk in ("from_stage", "to_stage"):
                        fv = str(ac.get(fk) or "").strip()
                        if fv and fv.lower() in stage_alias_to_id:
                            ac[fk] = stage_alias_to_id[fv.lower()]
                    norm_arrows.append(ac)
                else:
                    norm_arrows.append(a_item)
            if norm_arrows and len(norm_arrows) < len(base_ir.arrows):
                base_arrows_list = copy.deepcopy(target_snap.ir_dict.get("arrows") or [])
                idx_by_pair = {
                    (str(a.get("from_stage") or ""), str(a.get("to_stage") or "")): i
                    for i, a in enumerate(base_arrows_list)
                    if isinstance(a, dict)
                }
                for patch_a in norm_arrows:
                    if not isinstance(patch_a, dict):
                        continue
                    pair = (str(patch_a.get("from_stage") or ""), str(patch_a.get("to_stage") or ""))
                    if pair in idx_by_pair:
                        dst = base_arrows_list[idx_by_pair[pair]]
                        for k_fld in ("reagents_above", "conditions_below", "yield", "yield_text", "arrow_type", "branch"):
                            if k_fld in patch_a and patch_a[k_fld] not in (None, "", []):
                                dst[k_fld] = copy.deepcopy(patch_a[k_fld])
                    else:
                        base_arrows_list.append(patch_a)
                merged_raw["arrows"] = base_arrows_list
            elif norm_arrows:
                merged_raw["arrows"] = norm_arrows
            elif base_ir.arrows:
                merged_raw["arrows"] = copy.deepcopy(target_snap.ir_dict.get("arrows") or [])
        elif not raw_arrows and base_ir.arrows:
            merged_raw["arrows"] = copy.deepcopy(target_snap.ir_dict.get("arrows") or [])

    try:
        new_ir = MechanismIR.from_dict(merged_raw)
    except Exception:
        return out, None

    if target_snap is not None and base_ir is not None:
        if not new_ir.title and base_ir.title:
            new_ir.title = base_ir.title
        if not new_ir.style and base_ir.style:
            new_ir.style = base_ir.style
        if not new_ir.charge_style and base_ir.charge_style:
            new_ir.charge_style = base_ir.charge_style

        base_by_id = {st.id: st for st in base_ir.stages}
        mech_name_map: dict[str, SpeciesIR] = {}
        mech_smi_map: dict[str, SpeciesIR] = {}
        for bst_all in base_ir.stages:
            for bsp_all in bst_all.species:
                _register_species_in_map(bsp_all, mech_name_map, mech_smi_map)

        for idx, st in enumerate(new_ir.stages):
            bst = base_by_id.get(st.id) or (base_ir.stages[idx] if idx < len(base_ir.stages) else None)
            if bst is not None:
                if not st.label and bst.label:
                    st.label = bst.label
                if not st.sublabel and bst.sublabel:
                    st.sublabel = bst.sublabel
                if not st.bracket_charge and bst.bracket_charge:
                    st.bracket_charge = bst.bracket_charge
                if not st.partial_bonds and bst.partial_bonds and st.kind == bst.kind == "ts":
                    st.partial_bonds = copy.deepcopy(bst.partial_bonds)
                if not st.annotations and bst.annotations and len(st.species) == len(bst.species):
                    st.annotations = copy.deepcopy(bst.annotations)
                if not st.curved_arrows and bst.curved_arrows and len(st.species) == len(bst.species):
                    st.curved_arrows = copy.deepcopy(bst.curved_arrows)
                if not st.coord_template and bst.coord_template:
                    st.coord_template = bst.coord_template
                    if not st.template_params and bst.template_params:
                        st.template_params = copy.deepcopy(bst.template_params)
            merged_stage_sps: list[SpeciesIR] = []
            for sp_i, sp in enumerate(st.species):
                bsp = (bst.species[sp_i] if (bst is not None and sp_i < len(bst.species)) else None)
                matched = _find_matching_base_species(sp, mech_name_map, mech_smi_map, fallback_sp=bsp)
                merged_stage_sps.append(_merge_species_from_base(sp, matched, memory))
            st.species = merged_stage_sps

        base_arrows = {(a.from_stage, a.to_stage): a for a in base_ir.arrows}
        req = raw_request or ""
        for idx, ar in enumerate(new_ir.arrows):
            bar = base_arrows.get((ar.from_stage, ar.to_stage)) or (
                base_ir.arrows[idx] if idx < len(base_ir.arrows) else None
            )
            if bar is not None:
                if not ar.reagents_above and bar.reagents_above and not _CLEAR_COND_CUE_RE.search(req):
                    ar.reagents_above = list(bar.reagents_above)
                ar.conditions_below = _merge_conditions(bar.conditions_below, ar.conditions_below, req)
                if not ar.yield_text and bar.yield_text and not _CLEAR_YIELD_CUE_RE.search(req):
                    ar.yield_text = bar.yield_text
                if ar.arrow_type == "single" and bar.arrow_type != "single" and not _ARROW_CUE_RE.search(req):
                    ar.arrow_type = bar.arrow_type

        new_ir.revision_of = target_snap.uid
        ir_dict = new_ir.to_dict()
        if key:
            out[key] = ir_dict
            out["revision_of"] = target_snap.uid
        else:
            out.update(ir_dict)
        return out, target_snap

    for st in new_ir.stages:
        st.species = [expand_species_with_aliases(sp, memory) for sp in st.species]
    ir_dict = new_ir.to_dict()
    if key:
        out[key] = ir_dict
    else:
        out.update(ir_dict)
    return out, None


def backfill_energy_profile_plan(
    plan: dict,
    memory: SessionMemory | None,
    raw_request: str = "",
) -> tuple[dict, IRSnapshot | None]:
    """基于最近自由能剖面图 IR 快照补全增量修改（改单位、改标题/样式、开关能垒、改某态能量、增删路径）。"""
    if not isinstance(plan, dict):
        return plan, None
    out = copy.deepcopy(plan)
    if isinstance(out.get("draw_energy_profile"), dict):
        key = "draw_energy_profile"
        raw_ep = out[key]
    elif isinstance(out.get("energy_profile"), dict):
        key = "energy_profile"
        raw_ep = out[key]
    else:
        key = ""
        raw_ep = out

    explicit_uid = str(raw_ep.get("revision_of") or out.get("revision_of") or "").strip()
    target_snap = _infer_target_snapshot(memory, explicit_uid, "energy_profile", raw_request)
    merged_raw = copy.deepcopy(raw_ep)

    base_ir: EnergyProfileIR | None = None
    if target_snap is not None:
        try:
            base_ir = EnergyProfileIR.from_dict(target_snap.ir_dict)
        except Exception:
            base_ir = None

    if target_snap is not None and base_ir is not None:
        base_dict = base_ir.to_dict()
        has_in_paths = bool(merged_raw.get("paths") or merged_raw.get("pathways") or merged_raw.get("curves") or merged_raw.get("series"))
        has_in_states = bool(merged_raw.get("states") or merged_raw.get("levels") or merged_raw.get("steps") or merged_raw.get("points"))

        if not has_in_paths and not has_in_states:
            merged_raw["paths"] = copy.deepcopy(base_dict["paths"])
        elif has_in_states and not has_in_paths:
            in_states = merged_raw.get("states") or merged_raw.get("levels") or merged_raw.get("steps") or merged_raw.get("points")
            # 单态局部修改（如仅传 [{"label": "TS1", "energy": 20.5}]）时原地更新对应态能量
            if isinstance(in_states, list) and len(in_states) == 1 and isinstance(in_states[0], dict):
                patched_paths = copy.deepcopy(base_dict["paths"])
                upd = in_states[0]
                upd_lbl = str(upd.get("label") or upd.get("name") or "").strip().lower()
                matched_any = False
                for p_d in patched_paths:
                    for st_d in p_d.get("states") or []:
                        if str(st_d.get("label") or "").strip().lower() == upd_lbl:
                            for fk in ("energy", "dg", "dG", "delta_g", "value"):
                                if fk in upd and upd[fk] is not None:
                                    st_d["energy"] = upd[fk]
                                    matched_any = True
                                    break
                            if upd.get("sublabel"):
                                st_d["sublabel"] = upd["sublabel"]
                            if upd.get("kind"):
                                st_d["kind"] = upd["kind"]
                if matched_any:
                    merged_raw.pop("states", None)
                    merged_raw["paths"] = patched_paths
        elif has_in_paths and isinstance(merged_raw.get("paths"), list) and len(merged_raw["paths"]) == 1:
            req = raw_request or ""
            p_new = merged_raw["paths"][0]
            if isinstance(p_new, dict) and _ADDITIVE_CUE_RE.search(req):
                new_name = str(p_new.get("name") or "").strip().lower()
                existing_names = {p.name.strip().lower() for p in base_ir.paths if p.name}
                if new_name and new_name not in existing_names:
                    merged_raw["paths"] = copy.deepcopy(base_dict["paths"]) + [copy.deepcopy(p_new)]

        for top_k in ("unit", "show_barriers", "color_paths", "y_label", "x_label", "title", "style", "barriers"):
            if merged_raw.get(top_k) is None and base_dict.get(top_k) is not None:
                if top_k in ("y_label", "x_label", "title", "style") and top_k in merged_raw and merged_raw[top_k] == "":
                    continue
                merged_raw[top_k] = copy.deepcopy(base_dict[top_k])

        try:
            new_ir = EnergyProfileIR.from_dict(merged_raw)
        except Exception:
            return out, None

        # 防止多轮修订（如单位换算或增删对比路径）意外颠倒原路径态序（如把 INT1/TS1 互换导致 PES-01 违规）
        if not re.search(r"(?:调换|交换|重排|互换|对调|换一下顺序|调整顺序|reorder|swap)", raw_request or "", re.IGNORECASE):
            from .ir import validate_energy_profile_topology

            if validate_energy_profile_topology(new_ir):
                cand_ir = copy.deepcopy(new_ir)
                reordered_any = False
                for pi in range(min(len(cand_ir.paths), len(base_ir.paths))):
                    b_keys = [st.label.strip().lower() for st in base_ir.paths[pi].states]
                    n_keys = [st.label.strip().lower() for st in cand_ir.paths[pi].states]
                    if (
                        len(b_keys) == len(n_keys) == len(set(b_keys))
                        and set(b_keys) == set(n_keys)
                        and b_keys != n_keys
                    ):
                        by_k = {st.label.strip().lower(): st for st in cand_ir.paths[pi].states}
                        cand_ir.paths[pi].states = [by_k[k] for k in b_keys]
                        reordered_any = True
                if reordered_any and not validate_energy_profile_topology(cand_ir):
                    new_ir = cand_ir

        new_ir.revision_of = target_snap.uid
        ir_dict = new_ir.to_dict()
        if key:
            out[key] = ir_dict
            out["revision_of"] = target_snap.uid
        else:
            out.update(ir_dict)
        return out, target_snap

    try:
        new_ir = EnergyProfileIR.from_dict(merged_raw)
    except Exception:
        return out, None
    ir_dict = new_ir.to_dict()
    if key:
        out[key] = ir_dict
    else:
        out.update(ir_dict)
    return out, None


def backfill_stoichiometry_plan(
    plan: dict,
    memory: SessionMemory | None,
    raw_request: str = "",
) -> tuple[dict, IRSnapshot | None]:
    """基于最近投料当量表 IR 快照补全增量修改（改规模、改某物料当量/纯度/密度、改预期收率或改样式）。"""
    if not isinstance(plan, dict):
        return plan, None
    out = copy.deepcopy(plan)
    if isinstance(out.get("annotate_properties"), dict):
        key = "annotate_properties"
        raw_p = out[key]
    else:
        key = ""
        raw_p = out

    raw_mode = str(raw_p.get("mode") or out.get("mode") or "").strip().lower()
    explicit_uid = str(raw_p.get("revision_of") or out.get("revision_of") or "").strip()
    has_stoich_keys = any(
        raw_p.get(k) is not None
        for k in ("stoich_items", "scale", "scale_mmol", "scale_mg", "expected_yield_pct", "stoichiometry")
    )
    is_stoich = raw_mode in ("stoich", "stoichiometry", "stoichiometry_table", "投料表", "当量表") or has_stoich_keys

    if not is_stoich and explicit_uid and memory is not None:
        sn = memory.get_snapshot(explicit_uid)
        if sn is not None and sn.kind == "stoichiometry":
            is_stoich = True
    if not is_stoich:
        return out, None

    target_snap = _infer_target_snapshot(memory, explicit_uid, "stoichiometry", raw_request)
    if target_snap is None:
        return out, None

    from .ir.stoichiometry import StoichItemIR, StoichiometryIR

    try:
        base_ir = StoichiometryIR.from_dict(target_snap.ir_dict)
    except Exception:
        return out, None

    base_dict = base_ir.to_dict()
    merged = copy.deepcopy(raw_p.get("stoichiometry") if isinstance(raw_p.get("stoichiometry"), dict) else raw_p)
    merged["mode"] = "stoichiometry"

    has_new_scale = any(
        merged.get(k) is not None and str(merged.get(k)).strip() != ""
        for k in ("scale", "scale_mmol", "scale_mg", "scale_g")
    )
    base_items = copy.deepcopy(base_dict.get("items") or [])
    if has_new_scale:
        # 切换规模时清除限制性反应物上写死的旧 mmol/mass_mg，避免覆盖新 scale
        for bit in base_items:
            if isinstance(bit, dict) and (bit.get("limiting") or bit.get("role") == "limiting"):
                bit.pop("mmol", None)
                bit.pop("mass_mg", None)
    else:
        for sk in ("scale_mmol", "scale_mg", "scale_text"):
            if base_dict.get(sk) is not None:
                merged[sk] = base_dict[sk]

    raw_new_items = merged.get("stoich_items")
    if raw_new_items is None and isinstance(merged.get("items"), list) and all(isinstance(x, dict) for x in merged["items"]):
        raw_new_items = merged.get("items")

    if not raw_new_items:
        merged["stoich_items"] = base_items
    elif isinstance(raw_new_items, list):
        # 判断是局部增量修改（如仅更新某 1–2 个物料参数）还是全量重传
        new_has_lim = any(
            isinstance(x, dict) and (x.get("limiting") or str(x.get("role") or "").strip().lower() in ("limiting", "substrate", "主底物"))
            for x in raw_new_items
        )
        if len(raw_new_items) < len(base_items) and not new_has_lim:
            patched_items = copy.deepcopy(base_items)
            for upd in raw_new_items:
                if not isinstance(upd, dict):
                    continue
                ukeys = {
                    str(upd.get(k) or "").strip().lower()
                    for k in ("name", "label", "formula")
                    if str(upd.get(k) or "").strip()
                }
                hit_idx = None
                for bi, bit in enumerate(patched_items):
                    bkeys = {
                        str(bit.get(k) or "").strip().lower()
                        for k in ("name", "label", "formula")
                        if str(bit.get(k) or "").strip()
                    }
                    if ukeys and bkeys and (ukeys & bkeys):
                        hit_idx = bi
                        break
                if hit_idx is not None:
                    for fk, fv in upd.items():
                        if fv is not None and str(fv).strip() != "":
                            patched_items[hit_idx][fk] = fv
                else:
                    patched_items.append(copy.deepcopy(upd))
            merged["stoich_items"] = patched_items
        else:
            # 完整列表也尝试从旧快照补齐缺失的 smiles / mw / density / purity
            enriched_new = copy.deepcopy(raw_new_items)
            for nit in enriched_new:
                if not isinstance(nit, dict):
                    continue
                nkeys = {
                    str(nit.get(k) or "").strip().lower()
                    for k in ("name", "label", "formula")
                    if str(nit.get(k) or "").strip()
                }
                for bit in base_items:
                    bkeys = {
                        str(bit.get(k) or "").strip().lower()
                        for k in ("name", "label", "formula")
                        if str(bit.get(k) or "").strip()
                    }
                    if nkeys and bkeys and (nkeys & bkeys):
                        for inherit_k in ("smiles", "mw", "formula", "density"):
                            if nit.get(inherit_k) is None and bit.get(inherit_k) is not None:
                                nit[inherit_k] = bit[inherit_k]
                        break
            merged["stoich_items"] = enriched_new

    for top_k in ("expected_yield_pct", "title", "style", "table_format", "locale", "use_selection", "use_memory", "scope", "annotate"):
        if merged.get(top_k) is None and base_dict.get(top_k) is not None:
            if top_k in ("title", "style") and top_k in merged and merged[top_k] == "":
                continue
            merged[top_k] = copy.deepcopy(base_dict[top_k])

    merged["revision_of"] = target_snap.uid
    merged.pop("items", None)
    try:
        new_ir = StoichiometryIR.from_dict(merged)
    except Exception:
        return out, None

    ir_dict = new_ir.to_dict()
    rebuilt_payload = {
        "mode": "stoichiometry",
        "scope": new_ir.scope,
        "annotate": new_ir.annotate,
        "table_format": new_ir.table_format,
        "revision_of": target_snap.uid,
        "stoichiometry": ir_dict,
    }
    if new_ir.title:
        rebuilt_payload["title"] = new_ir.title
    if new_ir.style:
        rebuilt_payload["style"] = new_ir.style
    if key:
        out[key] = rebuilt_payload
        out["revision_of"] = target_snap.uid
    else:
        out.update(rebuilt_payload)
    return out, target_snap


def backfill_compounds_plan(plan: dict, memory: SessionMemory | None) -> dict:
    """为普通化合物列表画图展开自定义缩写与实体账本中已知的 SMILES。"""
    if not isinstance(plan, dict) or memory is None or memory.is_empty:
        return plan
    comps = plan.get("compounds")
    if not isinstance(comps, list):
        return plan
    out = dict(plan)
    new_comps: list[dict] = []
    for item in comps:
        if not isinstance(item, dict):
            new_comps.append(item)
            continue
        sp = SpeciesIR.from_dict(item)
        sp2 = expand_species_with_aliases(sp, memory)
        d = dict(item)
        if sp2.smiles and not d.get("smiles"):
            d["smiles"] = sp2.smiles
        if sp2.name and not d.get("name"):
            d["name"] = sp2.name
        if sp2.label and not d.get("label"):
            if not _is_stale_english_label(sp2.label, str(d.get("name") or "")):
                d["label"] = sp2.label
        new_comps.append(d)
    out["compounds"] = new_comps
    return out


# ------------------------------------------------------------ CDXML <objecttag> 标记与图块原子替换

def _parse_entity_tag_value(val: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in (val or "").split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _remove_entity_tags(el: ET.Element) -> None:
    for ot in list(el.findall("objecttag")):
        if ot.get("Name") == ENTITY_TAG_NAME:
            el.remove(ot)


def tag_cdxml_entities(
    cdxml: str,
    *,
    ir_uid: str,
    kind: str,
    entity_codes: list[str] | None = None,
) -> str:
    """为反应式/催化循环 CDXML 的顶层 <group> 与 <fragment> 写入 ChemChat_Entity <objecttag>。"""
    if not cdxml or not ir_uid:
        return cdxml
    header, body = extract_xml_header(cdxml)
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return cdxml
    page = root.find("page")
    if page is None:
        return cdxml

    next_id = itertools.count(max_numeric_id(root) + 1)
    top_groups = [c for c in page if c.tag == "group"]
    for grp in top_groups:
        _remove_entity_tags(grp)
        ET.SubElement(
            grp,
            "objecttag",
            {
                "id": str(next(next_id)),
                "TagType": "Unknown",
                "Name": ENTITY_TAG_NAME,
                "Value": f"ir:{ir_uid};kind:{kind}",
            },
        )

    if entity_codes:
        frags = top_fragments(page)
        for frag, code in zip(frags, entity_codes):
            c = (code or "").strip()
            if not c:
                continue
            _remove_entity_tags(frag)
            ET.SubElement(
                frag,
                "objecttag",
                {
                    "id": str(next(next_id)),
                    "TagType": "Unknown",
                    "Name": ENTITY_TAG_NAME,
                    "Value": f"ir:{ir_uid};entity:{c}",
                },
            )

    return serialize_cdxml(root, header=header, ensure_header=bool(header))


def extract_canvas_ids(
    cdxml: str,
    *,
    ir_uid: str = "",
) -> tuple[list[str], list[str], tuple[float, float, float, float] | None]:
    """从 CDXML 中提取顶层 group ID、fragment ID 与联合包围盒。"""
    if not cdxml or not cdxml.strip():
        return [], [], None
    _, body = extract_xml_header(cdxml)
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return [], [], None
    page = root.find("page")
    if page is None:
        return [], [], None

    target_uid = (ir_uid or "").strip().lower()
    grp_ids: list[str] = []
    frag_ids: list[str] = []
    bbox: Rect | None = None

    for ch in page:
        if ch.tag not in ("group", "fragment", "t", "arrow"):
            continue
        if target_uid:
            has_match = any(
                ot.get("Name") == ENTITY_TAG_NAME
                and _parse_entity_tag_value(ot.get("Value")).get("ir", "").lower() == target_uid
                for ot in ch.iter("objecttag")
            )
            if not has_match:
                continue
        if ch.tag == "group" and ch.get("id"):
            grp_ids.append(str(ch.get("id")))
        bb = element_bbox(ch)
        if bb is not None:
            bbox = bb if bbox is None else bbox.union(bb)
        for frag in top_fragments(ch) if ch.tag != "fragment" else [ch]:
            if frag.get("id"):
                frag_ids.append(str(frag.get("id")))

    bb_tuple = (round(bbox.left, 2), round(bbox.top, 2), round(bbox.right, 2), round(bbox.bottom, 2)) if bbox else None
    return grp_ids, frag_ids, bb_tuple


def extract_ir_subdocument(
    cdxml: str,
    *,
    ir_uid: str = "",
    group_ids: list[str] | None = None,
) -> str | None:
    """从整文档 CDXML 中切出目标 IR 图块子文档，供 default_checker 以 offset=0 单独核对。"""
    if not cdxml or not cdxml.strip():
        return None
    _, body = extract_xml_header(cdxml)
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return None
    page = root.find("page")
    if page is None:
        return None

    target_uid = (ir_uid or "").strip().lower()
    gid_set = {str(g) for g in (group_ids or []) if str(g).strip()}
    picked: list[ET.Element] = []

    if target_uid:
        for ch in page:
            if any(
                ot.get("Name") == ENTITY_TAG_NAME
                and _parse_entity_tag_value(ot.get("Value")).get("ir", "").lower() == target_uid
                for ot in ch.iter("objecttag")
            ):
                picked.append(copy.deepcopy(ch))
    if not picked and gid_set:
        for ch in page:
            if ch.get("id") in gid_set:
                picked.append(copy.deepcopy(ch))

    if not picked:
        return None

    sub_root = ET.Element("CDXML", dict(root.attrib))
    ft = root.find("fonttable")
    if ft is not None:
        sub_root.append(copy.deepcopy(ft))
    sub_page = ET.SubElement(sub_root, "page", dict(page.attrib))
    for el in picked:
        sub_page.append(el)
    return ET.tostring(sub_root, encoding="unicode")


def _bbox_close(a: Rect | None, b_tuple: tuple[float, float, float, float]) -> bool:
    if a is None:
        return False
    b = Rect(b_tuple[0], b_tuple[1], b_tuple[2], b_tuple[3])
    if (
        abs(a.left - b.left) <= 8.0
        and abs(a.top - b.top) <= 8.0
        and abs(a.right - b.right) <= 8.0
        and abs(a.bottom - b.bottom) <= 8.0
    ):
        return True
    dist = ((a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2) ** 0.5
    if dist <= 10.0 and b.width > 1.0 and b.height > 1.0:
        wr = a.width / b.width
        hr = a.height / b.height
        return 0.8 <= wr <= 1.25 and 0.8 <= hr <= 1.25
    return False


def _parse_pos_float(val: str | None) -> float | None:
    if not val:
        return None
    try:
        f = float(val.strip())
        return f if f > 0.1 else None
    except ValueError:
        return None


def _scale_element(el: ET.Element, cx: float, cy: float, scale: float) -> None:
    """以 (cx, cy) 为中心按 scale 等比缩放元素内所有坐标，同时保持字号与符号半径不变。"""
    if abs(scale - 1.0) < 1e-4:
        return
    parent_map = {child: parent for parent in el.iter() for child in parent}
    node_deltas: dict[ET.Element, tuple[float, float]] = {}
    for sub in el.iter():
        if sub.tag == "n":
            p = parse_floats(sub.get("p"), 2)
            if p:
                nx = cx + (p[0] - cx) * scale
                ny = cy + (p[1] - cy) * scale
                sub.set("p", f"{_fmt(nx)} {_fmt(ny)}")
                node_deltas[sub] = (nx - p[0], ny - p[1])
            continue
        parent = parent_map.get(sub)
        if sub.tag == "t" and parent is not None and parent.tag == "n" and parent in node_deltas:
            dx_a, dy_a = node_deltas[parent]
            p = parse_floats(sub.get("p"), 2)
            if p:
                sub.set("p", f"{_fmt(p[0] + dx_a)} {_fmt(p[1] + dy_a)}")
            bb = parse_floats(sub.get("BoundingBox"), 4)
            if bb:
                sub.set(
                    "BoundingBox",
                    f"{_fmt(bb[0] + dx_a)} {_fmt(bb[1] + dy_a)} {_fmt(bb[2] + dx_a)} {_fmt(bb[3] + dy_a)}",
                )
            continue
        if sub.tag == "graphic" and (sub.get("GraphicType") or "").strip() == "Symbol":
            gbb = parse_floats(sub.get("BoundingBox"), 4)
            if gbb:
                new_gx = cx + (gbb[0] - cx) * scale
                new_gy = cy + (gbb[1] - cy) * scale
                vx, vy = gbb[2] - gbb[0], gbb[3] - gbb[1]
                sub.set(
                    "BoundingBox",
                    f"{_fmt(new_gx)} {_fmt(new_gy)} {_fmt(new_gx + vx)} {_fmt(new_gy + vy)}",
                )
            continue
        p = parse_floats(sub.get("p"), 2)
        if p:
            nx = cx + (p[0] - cx) * scale
            ny = cy + (p[1] - cy) * scale
            sub.set("p", f"{_fmt(nx)} {_fmt(ny)}")
            if sub.tag == "t":
                dx_t, dy_t = nx - p[0], ny - p[1]
                bb = parse_floats(sub.get("BoundingBox"), 4)
                if bb:
                    sub.set(
                        "BoundingBox",
                        f"{_fmt(bb[0] + dx_t)} {_fmt(bb[1] + dy_t)} {_fmt(bb[2] + dx_t)} {_fmt(bb[3] + dy_t)}",
                    )
                continue
        bb = parse_floats(sub.get("BoundingBox"), 4)
        if bb and sub.tag != "page":
            sub.set(
                "BoundingBox",
                f"{_fmt(cx + (bb[0] - cx) * scale)} {_fmt(cy + (bb[1] - cy) * scale)} "
                f"{_fmt(cx + (bb[2] - cx) * scale)} {_fmt(cy + (bb[3] - cy) * scale)}",
            )
        if sub.tag == "arrow":
            for attr in ("Head3D", "Tail3D", "Center3D", "MajorAxisEnd3D", "MinorAxisEnd3D"):
                coords = parse_floats(sub.get(attr), 2)
                if coords:
                    rest = (sub.get(attr) or "").split()[2:]
                    tail = (" " + " ".join(rest)) if rest else ""
                    nx = cx + (coords[0] - cx) * scale
                    ny = cy + (coords[1] - cy) * scale
                    sub.set(attr, f"{_fmt(nx)} {_fmt(ny)}{tail}")
        elif sub.tag == "curve":
            cpts = parse_floats(sub.get("CurvePoints"), 4)
            if cpts and len(cpts) % 2 == 0:
                scaled_pts: list[str] = []
                for k in range(0, len(cpts), 2):
                    scaled_pts.append(_fmt(cx + (cpts[k] - cx) * scale))
                    scaled_pts.append(_fmt(cy + (cpts[k + 1] - cy) * scale))
                sub.set("CurvePoints", " ".join(scaled_pts))


def _sync_block_colors_to_doc(
    doc_root: ET.Element,
    new_root: ET.Element,
    new_children: list[ET.Element],
) -> None:
    """将新图块引用的 <colortable> RGB 条目按值去重同步到目标文档并重映射 color 索引，零破坏既有元素颜色。"""
    used = {el.get("color") for ch in new_children for el in ch.iter() if el.get("color")}
    if not used:
        return
    new_ct = new_root.find("colortable")
    if new_ct is None:
        return
    new_colors = new_ct.findall("color")
    doc_ct = doc_root.find("colortable")
    if doc_ct is None:
        doc_ct = ET.Element("colortable")
        for cel in new_colors:
            ET.SubElement(doc_ct, "color", dict(cel.attrib))
        doc_root.insert(0, doc_ct)
        return
    if not doc_ct.findall("color"):
        for cel in new_colors:
            ET.SubElement(doc_ct, "color", dict(cel.attrib))
        return
    doc_rgb: list[tuple[float, float, float]] = []
    for cel in doc_ct.findall("color"):
        try:
            doc_rgb.append((float(cel.get("r") or 0.0), float(cel.get("g") or 0.0), float(cel.get("b") or 0.0)))
        except ValueError:
            doc_rgb.append((0.0, 0.0, 0.0))

    color_map: dict[str, str] = {}
    for raw_idx in used:
        if not str(raw_idx).isdigit():
            continue
        pal_i = int(raw_idx) - 2
        if not (0 <= pal_i < len(new_colors)):
            continue
        cel = new_colors[pal_i]
        try:
            rgb = (float(cel.get("r") or 0.0), float(cel.get("g") or 0.0), float(cel.get("b") or 0.0))
        except ValueError:
            continue
        hit_idx = None
        for di, drgb in enumerate(doc_rgb):
            if abs(rgb[0] - drgb[0]) < 1e-3 and abs(rgb[1] - drgb[1]) < 1e-3 and abs(rgb[2] - drgb[2]) < 1e-3:
                hit_idx = di
                break
        if hit_idx is None:
            ET.SubElement(doc_ct, "color", dict(cel.attrib))
            hit_idx = len(doc_rgb)
            doc_rgb.append(rgb)
        color_map[str(raw_idx)] = str(hit_idx + 2)

    if color_map:
        for ch in new_children:
            for el in ch.iter():
                oc = el.get("color")
                if oc in color_map:
                    el.set("color", color_map[oc])


def replace_ir_block_in_cdxml(
    doc_cdxml: str,
    new_block_cdxml: str,
    *,
    target_ir_uid: str,
    fallback_group_ids: list[str] | None = None,
    fallback_bbox: tuple[float, float, float, float] | None = None,
    margin: float = 36.0,
) -> IRReplaceResult:
    """在完整文档 CDXML 中原子替换指定 IR 对应的画布图块（3 层定位回退、零破坏非目标对象）。"""
    header, doc_body = extract_xml_header(doc_cdxml or "")
    _, new_body = extract_xml_header(new_block_cdxml or "")
    if not doc_body.strip() or not new_body.strip():
        return IRReplaceResult(replaced=False, cdxml=doc_cdxml, warnings=["空文档无法原地替换。"])
    try:
        doc_root = ET.fromstring(doc_body)
        new_root = ET.fromstring(new_body)
    except ET.ParseError as e:
        return IRReplaceResult(replaced=False, cdxml=doc_cdxml, warnings=[f"CDXML 解析失败：{e}"])

    doc_page = doc_root.find("page")
    new_page = new_root.find("page")
    if doc_page is None or new_page is None:
        return IRReplaceResult(replaced=False, cdxml=doc_cdxml, warnings=["缺少 <page> 节点。"])

    drawable_tags = ("group", "fragment", "t", "arrow", "graphic", "curve")
    doc_children = [c for c in doc_page if c.tag in drawable_tags]
    new_children = [copy.deepcopy(c) for c in new_page if c.tag in drawable_tags]
    new_schemes = [copy.deepcopy(c) for c in new_page if c.tag == "scheme"]
    if not new_children:
        return IRReplaceResult(replaced=False, cdxml=doc_cdxml, warnings=["新 IR 未生成可替换图块。"])

    target_uid = (target_ir_uid or "").strip().lower()
    matched_old: list[ET.Element] = []
    matched_by = "none"

    # Tier 1: ChemChat_Entity <objecttag>
    if target_uid:
        for ch in doc_children:
            if any(
                ot.get("Name") == ENTITY_TAG_NAME
                and _parse_entity_tag_value(ot.get("Value")).get("ir", "").lower() == target_uid
                for ot in ch.iter("objecttag")
            ):
                matched_old.append(ch)
        if matched_old:
            matched_by = "tag"

    # Tier 2: fallback_group_ids
    gid_set = {str(g).strip() for g in (fallback_group_ids or []) if str(g).strip()}
    if not matched_old and gid_set:
        for ch in doc_children:
            if ch.get("id") in gid_set or any(sub.get("id") in gid_set for sub in ch.iter()):
                matched_old.append(ch)
        if matched_old:
            matched_by = "group_id"

    # Tier 3: fallback_bbox
    if not matched_old and fallback_bbox is not None:
        for ch in doc_children:
            if ch.tag == "group" and _bbox_close(element_bbox(ch), fallback_bbox):
                matched_old.append(ch)
                break
        if matched_old:
            matched_by = "bbox"

    if not matched_old:
        return IRReplaceResult(replaced=False, cdxml=doc_cdxml, matched_by="none")

    old_bbox: Rect | None = None
    for ch in matched_old:
        bb = element_bbox(ch)
        if bb is not None:
            old_bbox = bb if old_bbox is None else old_bbox.union(bb)

    new_bbox: Rect | None = None
    for ch in new_children:
        bb = element_bbox(ch)
        if bb is not None:
            new_bbox = bb if new_bbox is None else new_bbox.union(bb)

    doc_bl = _parse_pos_float(doc_root.get("BondLength"))
    new_bl = _parse_pos_float(new_root.get("BondLength"))
    if (
        doc_bl is not None
        and new_bl is not None
        and new_bbox is not None
        and abs(doc_bl / new_bl - 1.0) > 1e-3
    ):
        scale = doc_bl / new_bl
        if 0.25 <= scale <= 4.0:
            scx, scy = new_bbox.cx, new_bbox.cy
            for ch in new_children:
                _scale_element(ch, scx, scy, scale)
            new_bbox = None
            for ch in new_children:
                bb = element_bbox(ch)
                if bb is not None:
                    new_bbox = bb if new_bbox is None else new_bbox.union(bb)

    if old_bbox is not None and new_bbox is not None:
        dx = old_bbox.cx - new_bbox.cx
        dy = old_bbox.top - new_bbox.top
        if new_bbox.left + dx < margin:
            dx = margin - new_bbox.left
        for ch in new_children:
            _shift_element(ch, dx, dy)
        new_bbox = new_bbox.moved(dx, dy)

    # 字体映射（保留原有字体并确保新字体 ID 合法）
    next_id_box = [max_numeric_id(doc_root) + 1]
    font_map: dict[str, str] = {}
    new_ft = new_root.find("fonttable")
    if new_ft is not None:
        for f in new_ft.findall("font"):
            old_fid = f.get("id")
            fname = f.get("name") or "Arial"
            if old_fid:
                font_map[old_fid] = _ensure_font_in_table(doc_root, fname, next_id_box)
    if font_map:
        for ch in new_children:
            for s in ch.iter("s"):
                of = s.get("font")
                if of in font_map:
                    s.set("font", font_map[of])

    # 颜色映射（若新图块使用自定义色板如 Okabe–Ito，向文档 <colortable> 增量去重追加并重映射 color 索引）
    _sync_block_colors_to_doc(doc_root, new_root, new_children)

    # ID 重映射（严格从文档 max_id + 1 递增）
    id_map: dict[str, str] = {}
    for ch in new_children:
        for el in ch.iter():
            old_eid = el.get("id")
            if old_eid:
                new_eid = str(next_id_box[0])
                next_id_box[0] += 1
                id_map[old_eid] = new_eid
                el.set("id", new_eid)

    for ch in new_children:
        for el in ch.iter():
            if el.tag == "b":
                for ep in ("B", "E"):
                    ev = el.get(ep)
                    if ev in id_map:
                        el.set(ep, id_map[ev])
            elif el.tag == "graphic":
                sup = el.get("SupersededBy")
                if sup in id_map:
                    el.set("SupersededBy", id_map[sup])
            elif el.tag == "represent":
                obj = el.get("object")
                if obj in id_map:
                    el.set("object", id_map[obj])

    _step_ref_attrs = (
        "ReactionStepReactants",
        "ReactionStepProducts",
        "ReactionStepArrows",
        "ReactionStepObjectsAboveArrow",
        "ReactionStepObjectsBelowArrow",
    )
    for sc in new_schemes:
        for el in sc.iter():
            old_eid = el.get("id")
            if old_eid:
                new_eid = str(next_id_box[0])
                next_id_box[0] += 1
                el.set("id", new_eid)
            if el.tag == "step":
                for attr in _step_ref_attrs:
                    raw = (el.get(attr) or "").strip()
                    if raw:
                        el.set(attr, " ".join(id_map.get(tok, tok) for tok in raw.split()))

    # 清理指向被替换旧节点的陈旧 <scheme>
    old_id_set = {el.get("id") for old_el in matched_old for el in old_el.iter() if el.get("id")}
    if old_id_set:
        for sc in list(doc_page.findall("scheme")):
            refs = {
                tok
                for st in sc.findall("step")
                for attr in _step_ref_attrs
                for tok in (st.get(attr) or "").split()
            }
            if refs & old_id_set:
                doc_page.remove(sc)

    # 在原位置原子替换旧节点
    page_list = list(doc_page)
    insert_idx = page_list.index(matched_old[0])
    for old_el in matched_old:
        doc_page.remove(old_el)
    for offset, new_el in enumerate(new_children):
        doc_page.insert(insert_idx + offset, new_el)
    for sc in new_schemes:
        doc_page.append(sc)

    new_group_ids = [str(el.get("id")) for el in new_children if el.tag == "group" and el.get("id")]
    new_frag_ids: list[str] = []
    for el in new_children:
        for frag in top_fragments(el) if el.tag != "fragment" else [el]:
            if frag.get("id"):
                new_frag_ids.append(str(frag.get("id")))

    bb_tuple = (
        (round(new_bbox.left, 2), round(new_bbox.top, 2), round(new_bbox.right, 2), round(new_bbox.bottom, 2))
        if new_bbox is not None
        else None
    )
    out_cdxml = serialize_cdxml(doc_root, header=header, ensure_header=True)
    return IRReplaceResult(
        replaced=True,
        cdxml=out_cdxml,
        matched_by=matched_by,
        new_group_ids=new_group_ids,
        new_fragment_ids=new_frag_ids,
        new_bbox=bb_tuple,
    )


def append_ir_block_to_cdxml(
    doc_cdxml: str,
    new_block_cdxml: str,
    *,
    target_top: float,
    target_cx: float,
    margin: float = 36.0,
    page_w: float = 540.0,
    page_h: float = 719.75,
) -> IRAppendResult:
    """将新 IR 图块原子化追加为现有 CDXML `<page>` 的独立顶层 `<group>`（零修改已有面板）。"""
    import math

    header, doc_body = extract_xml_header(doc_cdxml or "")
    _, new_body = extract_xml_header(new_block_cdxml or "")
    if not doc_body.strip() or not new_body.strip():
        return IRAppendResult(appended=False, cdxml=doc_cdxml, warnings=["空文档无法追加图块。"])
    try:
        doc_root = ET.fromstring(doc_body)
        new_root = ET.fromstring(new_body)
    except ET.ParseError as e:
        return IRAppendResult(appended=False, cdxml=doc_cdxml, warnings=[f"CDXML 解析失败：{e}"])

    doc_page = doc_root.find("page")
    new_page = new_root.find("page")
    if doc_page is None or new_page is None:
        return IRAppendResult(appended=False, cdxml=doc_cdxml, warnings=["缺少 <page> 节点。"])

    drawable_tags = ("group", "fragment", "t", "arrow", "graphic", "curve")
    new_children = [copy.deepcopy(c) for c in new_page if c.tag in drawable_tags]
    if not new_children:
        return IRAppendResult(appended=False, cdxml=doc_cdxml, warnings=["新 IR 未生成可追加图块。"])

    new_bbox: Rect | None = None
    for ch in new_children:
        bb = element_bbox(ch)
        if bb is not None:
            new_bbox = bb if new_bbox is None else new_bbox.union(bb)

    doc_bl = _parse_pos_float(doc_root.get("BondLength"))
    new_bl = _parse_pos_float(new_root.get("BondLength"))
    if (
        doc_bl is not None
        and new_bl is not None
        and new_bbox is not None
        and abs(doc_bl / new_bl - 1.0) > 1e-3
    ):
        scale = doc_bl / new_bl
        if 0.25 <= scale <= 4.0:
            scx, scy = new_bbox.cx, new_bbox.cy
            for ch in new_children:
                _scale_element(ch, scx, scy, scale)
            new_bbox = None
            for ch in new_children:
                bb = element_bbox(ch)
                if bb is not None:
                    new_bbox = bb if new_bbox is None else new_bbox.union(bb)

    if new_bbox is not None:
        from .mechanism import snap_origin_y_away_from_page_break

        eff_cx = float(target_cx)
        if new_bbox.width <= page_w - 2.0 * margin and eff_cx + new_bbox.width / 2.0 > page_w - margin:
            eff_cx = page_w / 2.0
        dx = eff_cx - new_bbox.cx
        if new_bbox.left + dx < margin:
            dx = margin - new_bbox.left
        eff_top = snap_origin_y_away_from_page_break(float(target_top), new_bbox.height, page_h, margin)
        dy = eff_top - new_bbox.top
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            for ch in new_children:
                _shift_element(ch, dx, dy)
            new_bbox = new_bbox.moved(dx, dy)

    next_id_box = [max_numeric_id(doc_root) + 1]
    font_map: dict[str, str] = {}
    new_ft = new_root.find("fonttable")
    if new_ft is not None:
        for f in new_ft.findall("font"):
            old_fid = f.get("id")
            fname = f.get("name") or "Arial"
            if old_fid:
                font_map[old_fid] = _ensure_font_in_table(doc_root, fname, next_id_box)
    if font_map:
        for ch in new_children:
            for s in ch.iter("s"):
                of = s.get("font")
                if of in font_map:
                    s.set("font", font_map[of])

    _sync_block_colors_to_doc(doc_root, new_root, new_children)

    id_map: dict[str, str] = {}
    for ch in new_children:
        for el in ch.iter():
            old_eid = el.get("id")
            if old_eid:
                new_eid = str(next_id_box[0])
                next_id_box[0] += 1
                id_map[old_eid] = new_eid
                el.set("id", new_eid)

    for ch in new_children:
        for el in ch.iter():
            if el.tag == "b":
                for ep in ("B", "E"):
                    ev = el.get(ep)
                    if ev in id_map:
                        el.set(ep, id_map[ev])
            elif el.tag == "graphic":
                sup = el.get("SupersededBy")
                if sup in id_map:
                    el.set("SupersededBy", id_map[sup])
            elif el.tag == "represent":
                obj = el.get("object")
                if obj in id_map:
                    el.set("object", id_map[obj])

    for new_el in new_children:
        doc_page.append(new_el)

    if new_bbox is not None and page_w > 1.0 and page_h > 1.0:
        pbb = parse_floats(doc_page.get("BoundingBox"), 4)
        cur_pw = pbb[2] if pbb else page_w
        cur_ph = pbb[3] if pbb else page_h
        eff_w = new_bbox.right if new_bbox.right <= page_w + 0.5 else (new_bbox.right + margin)
        need_w = max(cur_pw, eff_w)
        need_h = max(cur_ph, new_bbox.bottom + margin)
        wp = max(int(doc_page.get("WidthPages") or "1"), int(math.ceil(need_w / page_w)))
        hp = max(int(doc_page.get("HeightPages") or "1"), int(math.ceil(need_h / page_h)))
        doc_page.set("WidthPages", str(wp))
        doc_page.set("HeightPages", str(hp))
        doc_page.set("BoundingBox", f"0 0 {_fmt(wp * page_w)} {_fmt(hp * page_h)}")

    new_group_ids = [str(el.get("id")) for el in new_children if el.tag == "group" and el.get("id")]
    new_frag_ids: list[str] = []
    for el in new_children:
        for frag in top_fragments(el) if el.tag != "fragment" else [el]:
            if frag.get("id"):
                new_frag_ids.append(str(frag.get("id")))

    bb_tuple = (
        (round(new_bbox.left, 2), round(new_bbox.top, 2), round(new_bbox.right, 2), round(new_bbox.bottom, 2))
        if new_bbox is not None
        else None
    )
    out_cdxml = serialize_cdxml(doc_root, header=header, ensure_header=True)
    return IRAppendResult(
        appended=True,
        cdxml=out_cdxml,
        new_group_ids=new_group_ids,
        new_fragment_ids=new_frag_ids,
        new_bbox=bb_tuple,
    )
