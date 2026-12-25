"""名称 / SMILES → 解析（本地词典优先 + 离线简式解析器 + PubChem 缓存/并行 + 内置兜底）→ 校验 → 命名。不涉及任何输出。

SMILES 来源优先级：
  1. 调用方显式给出的 SMILES（用户或 LLM 描述的结构；若同时有名称且未命中本地缩写词典、PubChem 能查到，会比对分子式，不一致则警告）
  2. 本地扩展化学词典（常见配体、保护基、催化剂、试剂、溶剂，零出网即时命中）
  3. Clean-room 离线结构简式解析器（如 Me3SiCN、PhCH2Br、i-Pr2NEt、MeO2CCH2CH2CO2Me，零出网即时解析）
  4. PubChem 按名称查询（带本地持久化缓存；若是内置氨基酸，还会校验 CIP 手性，不符则回退内置）
  5. 内置库兜底
"""
from __future__ import annotations
from dataclasses import dataclass, field
import re

from . import data, pubchem
from .config import ConfidentialModeError, is_confidential_mode
from .formula_parser import parse_condensed_formula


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
    coord_template: str = ""    # 可选配位/构象模板名（square_planar/octahedral/chair/...）
    template_params: dict = field(default_factory=dict)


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


def lookup(name: str, use_pubchem: bool = True) -> dict:
    """给 LLM 的查询工具：名称 → SMILES + 分子式 + 分子量 + 立体信息（优先命中本地扩展词典）。"""
    from .chem2d import describe
    local = data.lookup_local_dict(name)
    if local and local.get("prefer_local", True):
        out = dict(
            name=name,
            cid=None,
            smiles=local["smiles"],
            source=f"local-dict ({local['category']})",
            category=local["category"],
            display=local["display"],
            **describe(local["smiles"]),
        )
        if local.get("group_smiles"):
            out["group_smiles"] = local["group_smiles"]
        return out
    parsed_smi = parse_condensed_formula(name)
    if parsed_smi:
        return dict(
            name=name,
            cid=None,
            smiles=parsed_smi,
            source="formula-parser",
            display=name.strip(),
            **describe(parsed_smi),
        )
    if use_pubchem:
        try:
            smi, cid = pubchem.fetch_smiles(name)
            return dict(name=name, cid=cid, smiles=smi, **describe(smi))
        except ConfidentialModeError:
            builtin = data.lookup_builtin(name)
            if builtin:
                return dict(
                    name=name,
                    cid=None,
                    smiles=builtin["smiles"],
                    source="built-in",
                    display=builtin["display"],
                    **describe(builtin["smiles"]),
                )
            raise
        except Exception:
            builtin = data.lookup_builtin(name)
            if builtin:
                return dict(
                    name=name,
                    cid=None,
                    smiles=builtin["smiles"],
                    source="built-in",
                    display=builtin["display"],
                    **describe(builtin["smiles"]),
                )
            raise
    builtin = data.lookup_builtin(name)
    if builtin:
        return dict(
            name=name,
            cid=None,
            smiles=builtin["smiles"],
            source="built-in",
            display=builtin["display"],
            **describe(builtin["smiles"]),
        )
    raise LookupError(f"无法解析 {name!r}：本地词典与内置库均未收录")


def _fetch(name: str, prefetched: dict | None):
    """优先用并行预取的结果；没有再单独查询。"""
    key = name.strip().lower()
    if prefetched and key in prefetched:
        v = prefetched[key]
        if isinstance(v, Exception):
            raise v
        return v
    return pubchem.fetch_smiles(name)


_SINGLE_CIP_RE = re.compile(r"^\s*\(([RS])\)\s*-", re.IGNORECASE)
_ANY_CIP_RE = re.compile(r"\((?:\d*[RS])(?:\s*,\s*\d*[RS])*\)")
_RAW_SMILES_SYNTAX_RE = re.compile(
    r"(?:\[C@+@?H?\]|\[[A-Z][a-z]?\d*[+-]\]|c1c|c2c|n1c|\(=O\)|\[O-\]|\[N\+\]|C\(F\)\(F\)F)"
)
_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def _has_cjk(text: str) -> bool:
    return bool(text and _CJK_RE.search(text))


def is_raw_smiles_label(text: str, smiles: str = "") -> bool:
    """判断给定显示文本是否实际上是未脱敏的原始 SMILES 字符串。"""
    t = (text or "").strip()
    if not t or " " in t:
        return False
    if _RAW_SMILES_SYNTAX_RE.search(t):
        return True
    s = (smiles or "").strip()
    if s and t == s and (len(t) >= 3 or any(ch in t for ch in "@=#\\/[]().+-")):
        return True
    return False


def _expected_single_cip(name: str) -> str | None:
    """从化合物名称前导 (R)- / (S)- 标记提取期望的单手性中心构型。"""
    if not name:
        return None
    m = _SINGLE_CIP_RE.match(name)
    if not m:
        return None
    all_tags = _ANY_CIP_RE.findall(name)
    if len(all_tags) > 1:
        return None
    return m.group(1).upper()


def _same_connectivity(smi_a: str, smi_b: str) -> bool:
    try:
        from rdkit import Chem
        ma = Chem.MolFromSmiles(smi_a)
        mb = Chem.MolFromSmiles(smi_b)
        if ma is None or mb is None:
            return False
        return Chem.MolToSmiles(ma, isomericSmiles=False) == Chem.MolToSmiles(mb, isomericSmiles=False)
    except Exception:
        return False


def _cross_check_builtin(c: Compound, builtin: dict, describe_fn) -> None:
    """用内置标准库核对给定 SMILES；不一致时自动纠正。"""
    binfo = describe_fn(builtin["smiles"])
    if binfo["formula"] == c.info["formula"] and _same_connectivity(c.smiles, builtin["smiles"]):
        c.source = "provided (matches built-in)"
        return
    label_ref = c.query or c.display
    c.warnings.append(
        f'给定 SMILES（{c.info["formula"]}）与 {label_ref!r} 内置标准结构（{binfo["formula"]}）不一致，'
        f'已自动改用内置标准结构'
    )
    c.smiles = builtin["smiles"]
    c.info = binfo
    c.source = "built-in (replaced mismatched SMILES)"


def resolve(
    c: Compound,
    use_pubchem: bool = True,
    prefetched: dict | None = None,
    *,
    prefer_chinese: bool = False,
) -> Compound:
    from .chem2d import cip_labels, describe, invert_single_stereocenter
    local = (data.lookup_local_dict(c.query) if c.query else None) or (
        data.lookup_local_dict(c.display) if c.display else None
    )
    parsed_formula_smi: str | None = None
    if not (local and local.get("prefer_local", True)):
        parsed_formula_smi = (
            (parse_condensed_formula(c.query) if c.query else None)
            or (parse_condensed_formula(c.display) if c.display else None)
        )
    builtin = (data.lookup_builtin(c.query) if c.query else None) or (
        data.lookup_builtin(c.display) if c.display else None
    )
    meta = local or builtin
    if meta and not c.display:
        if _has_cjk(c.query):
            c.display = c.query
        elif prefer_chinese and meta.get("zh") and _has_cjk(meta.get("zh", "")):
            c.display = meta["zh"]
        else:
            c.display = meta["display"]
            if meta.get("abbr3") or meta.get("abbr1"):
                c.sub = c.sub or " · ".join(filter(None, [meta.get("abbr3"), meta.get("abbr1")]))
    if c.smiles:
        if is_raw_smiles_label(c.display, c.smiles):
            c.display = ""
        if is_raw_smiles_label(c.query, c.smiles):
            c.query = ""
    c.display = c.display or c.query
    expected_cip = _expected_single_cip(c.query) or _expected_single_cip(c.display)

    invalid_smiles_err: Exception | None = None
    if c.smiles:                                            # 1. 显式给定（先校验合法性，失败则按名称兜底）
        try:
            c.info = describe(c.smiles)
        except Exception as e:
            if not (c.query or c.display):
                raise
            invalid_smiles_err = e
            c.warnings.append(f"给定 SMILES ({c.smiles}) 无效，已自动按名称回退解析")
            c.smiles = ""

    if c.smiles:
        c.source = "provided"
        if (c.query or c.display) and local and local.get("prefer_local", True):
            if local.get("category") != "protecting_group":
                linfo = describe(local["smiles"])
                if linfo["formula"] == c.info["formula"] and _same_connectivity(c.smiles, local["smiles"]):
                    c.source = "provided (matches local-dict)"
                else:
                    label_ref = c.query or c.display
                    c.warnings.append(
                        f'给定 SMILES（{c.info["formula"]}）与 {label_ref!r} 在本地词典（{linfo["formula"]}）不一致，'
                        f'已自动改用本地词典标准结构'
                    )
                    c.smiles = local["smiles"]
                    c.info = linfo
                    c.source = f"local-dict ({local['category']}, replaced mismatched SMILES)"
        elif (c.query or c.display) and parsed_formula_smi:
            finfo = describe(parsed_formula_smi)
            if finfo["formula"] == c.info["formula"] and _same_connectivity(c.smiles, parsed_formula_smi):
                c.source = "provided (matches formula-parser)"
            else:
                label_ref = c.query or c.display
                c.warnings.append(
                    f'给定 SMILES（{c.info["formula"]}）与 {label_ref!r} 简式解析结果（{finfo["formula"]}）不一致，'
                    f'已自动改用离线简式解析标准结构'
                )
                c.smiles = parsed_formula_smi
                c.info = finfo
                c.source = "formula-parser (replaced mismatched SMILES)"
        elif (c.query or c.display) and builtin and (not use_pubchem or is_confidential_mode()):
            _cross_check_builtin(c, builtin, describe)
        elif c.query and use_pubchem:
            try:
                psmi, cid = _fetch(c.query, prefetched)
                pinfo = describe(psmi)
                if pinfo["formula"] != c.info["formula"] or not _same_connectivity(c.smiles, psmi):
                    c.warnings.append(
                        f'给定 SMILES（{c.info["formula"]}）与 {c.query!r} 在 PubChem(CID {cid}, {pinfo["formula"]}) 不一致，'
                        f'已自动改用 PubChem 标准结构'
                    )
                    c.smiles = psmi
                    c.info = pinfo
                    c.source = f"PubChem CID {cid} (replaced mismatched SMILES)"
                elif (
                    (c.info.get("undefined_stereocenters", 0) > 0 and pinfo.get("undefined_stereocenters", 0) == 0)
                    or (
                        expected_cip
                        and c.info.get("stereocenters") == 1
                        and c.info.get("cip") != expected_cip
                        and pinfo.get("cip") == expected_cip
                    )
                ):
                    c.smiles = psmi
                    c.info = pinfo
                    c.source = f"PubChem CID {cid} (corrected CIP to ({expected_cip or pinfo.get('cip')}))"
                    c.warnings.append(
                        f'给定 SMILES 手性构型与 {c.query!r} 不符，已自动采用 PubChem CID {cid} 的标准立体构型'
                    )
                else:
                    c.source = f"provided (formula matches PubChem CID {cid})"
            except ConfidentialModeError:
                if builtin:
                    _cross_check_builtin(c, builtin, describe)
                else:
                    c.warnings.append("保密离线模式已拦截 PubChem 交叉验证，已保留给定 SMILES 的本地 RDKit 解析结果")
            except Exception:
                c.warnings.append("无法在 PubChem 交叉验证给定的 SMILES")
        if (
            expected_cip
            and c.info.get("stereocenters") == 1
            and c.info.get("cip") in ("R", "S")
            and c.info.get("cip") != expected_cip
        ):
            fixed = invert_single_stereocenter(c.smiles)
            if fixed and cip_labels(fixed) == expected_cip:
                c.smiles = fixed
                c.info = describe(fixed)
                c.warnings.append(f"给定 SMILES 手性构型为对映异构体，已按名称 ({expected_cip}) 自动纠正")
    if not c.smiles:
        got = None
        blocked_err: ConfidentialModeError | None = None
        if local and local.get("prefer_local", True):       # 2. 本地扩展词典优先（零出网）
            c.smiles = local["smiles"]
            c.source = f"local-dict ({local['category']})"
            got = True
        if not got and parsed_formula_smi:                  # 3. 离线结构简式解析器（零出网）
            c.smiles = parsed_formula_smi
            c.source = "formula-parser"
            got = True
        if not got and use_pubchem and c.query:             # 4. PubChem（带持久化缓存）
            try:
                smi, cid = _fetch(c.query, prefetched)
                if builtin and cip_labels(smi) != builtin["cip"]:
                    c.warnings.append(f"PubChem CID {cid} 手性与期望不符，已改用内置 SMILES")
                else:
                    c.smiles, c.source = smi, f"PubChem CID {cid}"
                    got = True
            except ConfidentialModeError as e:
                blocked_err = e
                c.warnings.append(str(e))
            except Exception as e:
                c.warnings.append(f"PubChem 查询失败: {e}")
        if not got and builtin:                             # 4. 内置兜底
            c.smiles, c.source = builtin["smiles"], "built-in"
            if cip_labels(c.smiles) != builtin["cip"]:
                c.warnings.append("内置 SMILES 手性与期望不符，请人工核对")
        if not c.smiles:
            suffix = f"（给定 SMILES 无效：{invalid_smiles_err}）" if invalid_smiles_err is not None else ""
            if blocked_err is not None:
                raise LookupError(f"无法解析 {c.query!r}：{blocked_err}（本地词典与缓存均未命中，请直接提供 SMILES）{suffix}")
            raise LookupError(f"无法解析 {c.query!r}：PubChem 查不到、内置库没有，也未提供 SMILES{suffix}")
        c.info = describe(c.smiles)
        if (
            expected_cip
            and not builtin
            and not local
            and c.info.get("stereocenters") == 1
            and c.info.get("cip") in ("R", "S")
            and c.info.get("cip") != expected_cip
        ):
            fixed = invert_single_stereocenter(c.smiles)
            if fixed and cip_labels(fixed) == expected_cip:
                c.smiles = fixed
                c.info = describe(fixed)
                c.warnings.append(f"解析所得 SMILES 手性构型与名称 ({expected_cip}) 不符，已自动纠正")
        if c.info["undefined_stereocenters"] and not builtin and not local:
            c.warnings.append(f'有 {c.info["undefined_stereocenters"]} 个手性中心未指定构型'
                              f'（若需特定构型，请在名称里写 L-/D-/(R)-/(S)- 或直接给出带手性的 SMILES）')
    if not c.display and c.smiles and use_pubchem:
        try:
            rev = pubchem.fetch_name_by_smiles(c.smiles)
            if rev and not is_raw_smiles_label(rev, c.smiles):
                c.display = rev
        except Exception:
            pass
    if c.info.get("undefined_stereocenters") and c.source == "provided":
        c.warnings.append(f'给定 SMILES 有 {c.info["undefined_stereocenters"]} 个手性中心未指定构型')
    return c


_LOWER_IUPAC_PREFIX_RE = re.compile(
    r"^(o-|m-|p-|cis-|trans-|tert-|sec-|n-|i-)(.*)$",
    re.IGNORECASE,
)


def _pretty(name: str) -> str:
    """英文名首字母大写；保留 o-/m-/p-/cis-/trans-/tert-/sec-/n-/i- 小写前缀并大写其后主干首字母。"""
    name = name.strip()
    m = _LOWER_IUPAC_PREFIX_RE.match(name)
    if m:
        prefix = m.group(1).lower()
        rest = m.group(2)
        for i, ch in enumerate(rest):
            if ch.isalpha():
                rest = rest[:i] + ch.upper() + rest[i + 1 :]
                break
        return prefix + rest
    return name[:1].upper() + name[1:]


def name_lines(
    c: Compound,
    show_english: bool = True,
    *,
    prefer_chinese: bool = False,
) -> tuple[str, str]:
    """决定名称区前两行：(第一行名称, 第二行)。
    严禁将原始 SMILES 字符串回退为画布展示名称，亦严禁在中文查询/标签下被英文名覆写。"""
    eng_raw = "" if is_raw_smiles_label(c.query, c.smiles) else (c.query or "").strip()
    disp_raw = "" if is_raw_smiles_label(c.display, c.smiles) else (c.display or "").strip()
    if not show_english and _has_cjk(eng_raw) and not _has_cjk(disp_raw):
        return eng_raw, ""
    if prefer_chinese and not show_english and not _has_cjk(disp_raw):
        lookup_key = eng_raw or disp_raw
        if lookup_key:
            meta = data.lookup_local_dict(lookup_key) or data.lookup_builtin(lookup_key)
            if meta and meta.get("zh") and _has_cjk(meta.get("zh", "")):
                return meta["zh"], ""
    eng = _pretty(eng_raw) if eng_raw else ""
    if _has_cjk(disp_raw):
        name = disp_raw
    elif _has_cjk(eng_raw) and not disp_raw:
        name = eng_raw
    else:
        name = disp_raw or eng
    parts = []
    if show_english and eng and eng.lower() != name.lower():
        parts.append(eng)
    sub = (c.sub or "").strip()
    if sub and sub not in ("·", ".", "-", "_") and sub.lower() != eng.lower() and sub.lower() not in [p.lower() for p in parts]:
        parts.append(sub)
    clean_parts = [p.strip() for p in parts if p.strip() and p.strip() not in ("·", ".", "-")]
    return name, " · ".join(clean_parts)
