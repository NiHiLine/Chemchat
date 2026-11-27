"""名称 / SMILES → 解析（PubChem 并行 + 内置兜底）→ 校验 → 命名。不涉及任何输出。

SMILES 来源优先级：
  1. 调用方显式给出的 SMILES（用户或 LLM 描述的结构；若同时有名称且 PubChem 能查到，会比对分子式，不一致则警告）
  2. PubChem 按名称查询（若是内置氨基酸，还会校验 CIP 手性，不符则回退内置）
  3. 内置库
"""
from __future__ import annotations
from dataclasses import dataclass, field

from . import data, pubchem


@dataclass
class Compound:
    query: str = ""             # 名称（用于 PubChem 查询）
    display: str = ""           # 图上显示的名称；缺省用 query
    sub: str = ""               # 名称下方第二行
    smiles: str = ""            # 显式给定的 SMILES
    source: str = ""
    info: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    placeholder: bool = False   # 允许在无结构时保留文本占位符


def compounds_from_preset(preset: str, lang: str = "en") -> list[Compound]:
    """内置清单（教科书顺序）。lang="zh"：名称用中文，不带缩写（英文名是否显示由 name_lines 决定）；
    lang="en"：英文名，带三字母/单字母缩写。"""
    out = []
    for e in data.PRESETS[preset]:
        if lang == "zh":
            out.append(Compound(e["query"], e["zh"], ""))
        else:
            out.append(Compound(e["query"], e["display"], f'{e["abbr3"]} · {e["abbr1"]}'))
    return out


def lookup(name: str) -> dict:
    """给 LLM 的查询工具：名称 → SMILES + 分子式 + 分子量 + 立体信息。"""
    from .chem2d import describe
    smi, cid = pubchem.fetch_smiles(name)
    return dict(name=name, cid=cid, smiles=smi, **describe(smi))


def _fetch(name: str, prefetched: dict | None):
    """优先用并行预取的结果；没有再单独查询。"""
    key = name.strip().lower()
    if prefetched and key in prefetched:
        v = prefetched[key]
        if isinstance(v, Exception):
            raise v
        return v
    return pubchem.fetch_smiles(name)


def resolve(c: Compound, use_pubchem: bool = True, prefetched: dict | None = None) -> Compound:
    from .chem2d import cip_labels, describe
    builtin = data.lookup_builtin(c.query) if c.query else None
    if builtin and not c.display:
        c.display = builtin["display"]
        if builtin.get("abbr3") or builtin.get("abbr1"):
            c.sub = c.sub or " · ".join(filter(None, [builtin.get("abbr3"), builtin.get("abbr1")]))
    c.display = c.display or c.query or c.smiles

    if c.smiles:                                            # 1. 显式给定
        c.info = describe(c.smiles)
        c.source = "provided"
        if c.query and use_pubchem:
            try:
                psmi, cid = _fetch(c.query, prefetched)
                pinfo = describe(psmi)
                if pinfo["formula"] != c.info["formula"]:
                    c.warnings.append(f'名称 {c.query!r} 在 PubChem(CID {cid}) 的分子式 {pinfo["formula"]} '
                                      f'与给定 SMILES 的 {c.info["formula"]} 不一致，请核对')
                else:
                    c.source = f"provided (formula matches PubChem CID {cid})"
            except Exception:
                c.warnings.append("无法在 PubChem 交叉验证给定的 SMILES")
    else:
        got = None
        if use_pubchem and c.query:                         # 2. PubChem
            try:
                smi, cid = _fetch(c.query, prefetched)
                if builtin and cip_labels(smi) != builtin["cip"]:
                    c.warnings.append(f"PubChem CID {cid} 手性与期望不符，已改用内置 SMILES")
                else:
                    c.smiles, c.source = smi, f"PubChem CID {cid}"
                    got = True
            except Exception as e:
                c.warnings.append(f"PubChem 查询失败: {e}")
        if not got and builtin:                             # 3. 内置
            c.smiles, c.source = builtin["smiles"], "built-in"
            if cip_labels(c.smiles) != builtin["cip"]:
                c.warnings.append("内置 SMILES 手性与期望不符，请人工核对")
        if not c.smiles:
            raise LookupError(f"无法解析 {c.query!r}：PubChem 查不到、内置库没有，也未提供 SMILES")
        c.info = describe(c.smiles)
        if c.info["undefined_stereocenters"] and not builtin:
            c.warnings.append(f'有 {c.info["undefined_stereocenters"]} 个手性中心未指定构型'
                              f'（若需特定构型，请在名称里写 L-/D-/(R)-/(S)- 或直接给出带手性的 SMILES）')
    if c.info.get("undefined_stereocenters") and c.source == "provided":
        c.warnings.append(f'给定 SMILES 有 {c.info["undefined_stereocenters"]} 个手性中心未指定构型')
    return c


def _pretty(name: str) -> str:
    """英文名首字母大写（water → Water；L-alanine 保持不变）。"""
    name = name.strip()
    return name[:1].upper() + name[1:]


def name_lines(c: Compound, show_english: bool = True) -> tuple[str, str]:
    """决定名称区前两行：(第一行名称, 第二行)。
    第二行 = 英文名（show_english 且与第一行不重复）+ 备注（如氨基酸缩写 "Ala · A"）。
    show_english=False 时，凡是与英文名相同的备注也一并去掉，使开关说了算。"""
    eng = _pretty(c.query) if c.query else ""
    name = c.display or eng or c.smiles
    parts = []
    if show_english and eng and eng.lower() != name.lower():
        parts.append(eng)
    sub = (c.sub or "").strip()
    if sub and sub not in ("·", ".", "-", "_") and sub.lower() != eng.lower() and sub.lower() not in [p.lower() for p in parts]:
        parts.append(sub)
    clean_parts = [p.strip() for p in parts if p.strip() and p.strip() not in ("·", ".", "-")]
    return name, " · ".join(clean_parts)
