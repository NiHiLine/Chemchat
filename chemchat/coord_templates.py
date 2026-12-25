"""ISSUE-016 立体配位与构象模板构造器（纯净室确定性几何，无第三方依赖）。

支持 6 类出版级化学模板，所有产物均标记 `<objecttag Name="ChemChat_Coord" Value="{kind}"/>`：
1. `square_planar`      — 平面四方金属配合物（2 前楔 + 2 后虚楔，支持可选 Dative 配位键）
2. `octahedral`         — 八面体金属配合物（2 轴向实键 + 2 前楔 + 2 后虚楔，支持可选 Dative）
3. `tetrahedral`        — 四面体中心（2 平面实键 + 1 前楔 + 1 后虚楔）
4. `trigonal_bipyramid` — 三角双锥（别名 `sn2_tbp`：轴向水平/竖直共线 180° + 1 平面 + 1 楔 + 1 虚楔）
5. `chair`              — 环己烷椅式构象（严格平行对边、前景粗键 `Bold`、±90° 交替直立键与平伏键及可选 `ax`/`eq` 标注）
6. `metalloporphyrin`   — 金属卟啉大环（别名 `tetrapyrrole`：C4 对称四吡咯大环 + 4 条 `N -> M` `Dative` 配位键）
"""
from __future__ import annotations

import math
import re
from typing import Any

from .geom.metrics import FACE_FORMULA, FACE_ITALIC, measure_run_width
from .model import BOND_LEN, Atom2D, Bond2D, Mol2D

COORD_TAG_NAME = "ChemChat_Coord"

VALID_COORD_TEMPLATES: tuple[str, ...] = (
    "square_planar",
    "octahedral",
    "tetrahedral",
    "trigonal_bipyramid",
    "chair",
    "metalloporphyrin",
)

_TEMPLATE_ALIASES: dict[str, str] = {
    "square_planar": "square_planar",
    "square-planar": "square_planar",
    "sq_planar": "square_planar",
    "octahedral": "octahedral",
    "oct": "octahedral",
    "tetrahedral": "tetrahedral",
    "tet": "tetrahedral",
    "trigonal_bipyramid": "trigonal_bipyramid",
    "trigonal_bipyramidal": "trigonal_bipyramid",
    "tbp": "trigonal_bipyramid",
    "sn2_tbp": "trigonal_bipyramid",
    "chair": "chair",
    "cyclohexane_chair": "chair",
    "metalloporphyrin": "metalloporphyrin",
    "porphyrin": "metalloporphyrin",
    "tetrapyrrole": "metalloporphyrin",
}

_ELEMENT_Z: dict[str, int] = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17,
    "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
    "Br": 35, "Zr": 40, "Mo": 42, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47,
    "Sn": 50, "I": 53, "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79,
}

_LEFT_FLIP_LABELS: dict[str, str] = {
    "OH": "HO",
    "NH2": "H2N",
    "NH3": "H3N",
    "PPh3": "Ph3P",
    "PR3": "R3P",
    "PMe3": "Me3P",
    "PEt3": "Et3P",
    "PCy3": "Cy3P",
    "CO": "OC",
    "CN": "NC",
    "CH3": "H3C",
    "CF3": "F3C",
    "NO2": "O2N",
    "SH": "HS",
    "OR": "RO",
    "OMe": "MeO",
    "OEt": "EtO",
    "OAc": "AcO",
}

_RIGHT_FLIP_LABELS: dict[str, str] = {v: k for k, v in _LEFT_FLIP_LABELS.items()}

_NEUTRAL_DONOR_LIGANDS = {
    "pph3", "ph3p", "pr3", "r3p", "pme3", "pet3", "pcy3",
    "nh3", "h3n", "co", "oc", "py", "h2o", "oh2", "thf", "mecn", "ncme", "l",
    "bpy", "bipy", "phen", "dtbbpy", "en",
}

_TRANSITION_METALS: tuple[str, ...] = (
    "Pd", "Pt", "Ir", "Ru", "Rh", "Os", "Fe", "Co", "Ni", "Cu", "Zn",
    "Cr", "Mn", "Mo", "Re", "Ti", "Zr", "Ag", "Au", "Mg", "V", "W",
)

_BIDENTATE_LIGANDS: frozenset[str] = frozenset({
    "ppy", "dfppy", "bpy", "bipy", "dtbbpy", "phen", "en", "acac", "dppe", "dppf", "dppp", "dppm", "ox", "cod", "binap",
})

_UNICODE_FORMULA_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁺⁻\u2212", "0123456789+--")

_CHAIR_SUB_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"叔丁基|tert-?butyl|\bt-?bu\b", "t-Bu"),
    (r"异丙基|isopropyl|\bi-?pr\b", "i-Pr"),
    (r"仲丁基|sec-?butyl|\bs-?bu\b", "s-Bu"),
    (r"甲氧基|methoxy|\bome\b", "OMe"),
    (r"乙氧基|ethoxy|\boet\b", "OEt"),
    (r"三氟甲基|trifluoromethyl|\bcf3\b", "CF3"),
    (r"羟基|环己醇|hydroxy|cyclohexanol", "OH"),
    (r"氨基|环己胺|amino|cyclohexylamine", "NH2"),
    (r"氰基|cyano", "CN"),
    (r"硝基|nitro", "NO2"),
    (r"苯基|phenyl|\bph\b", "Ph"),
    (r"甲基|methyl", "Me"),
    (r"乙基|ethyl", "Et"),
    (r"丙基|propyl", "Pr"),
    (r"丁基|butyl", "Bu"),
    (r"氯|chloro", "Cl"),
    (r"溴|bromo", "Br"),
    (r"氟|fluoro", "F"),
    (r"碘|iodo", "I"),
)

_CYCLOHEXANE_SMILES_SUBS: dict[str, str] = {
    "C1CCCCC1": "H",
    "CC1CCCCC1": "Me",
    "CCC1CCCCC1": "Et",
    "CCCC1CCCCC1": "Pr",
    "CC(C)C1CCCCC1": "i-Pr",
    "CC(C)(C)C1CCCCC1": "t-Bu",
    "OC1CCCCC1": "OH",
    "COC1CCCCC1": "OMe",
    "CCOC1CCCCC1": "OEt",
    "NC1CCCCC1": "NH2",
    "FC1CCCCC1": "F",
    "ClC1CCCCC1": "Cl",
    "BrC1CCCCC1": "Br",
    "IC1CCCCC1": "I",
    "N#CC1CCCCC1": "CN",
    "c1ccccc1C1CCCCC1": "Ph",
}


def format_net_charge(q: int) -> str:
    """将整数净电荷格式化为出版级 Unicode 电荷串（负号统一 U+2212）。"""
    if not q:
        return ""
    if q == 1:
        return "+"
    if q == -1:
        return "\u2212"
    return f"{q}+" if q > 0 else f"{abs(q)}\u2212"


def parse_explicit_net_charge(text: str) -> int | None:
    """从配合物名称/化学式末尾解析显式净电荷（如 [Ir(ppy)2Cl2]-, [Ir(ppy)2Cl2]⁻, [Ru(bpy)3]2+）。"""
    s = (text or "").strip().translate(_UNICODE_FORMULA_TRANS)
    if not s:
        return None
    # 排除仅含中性连字符后缀或括号外非电荷的短语，优先匹配 ] 后跟电荷
    m = re.search(r"\]\s*\^?\s*(?:(\d+)([+-])|([+-])(\d+)?)(?:\s|$|[,;，；）)])", s)
    if m:
        if m.group(2):
            mag = int(m.group(1))
            return mag if m.group(2) == "+" else -mag
        mag = int(m.group(4)) if m.group(4) else 1
        return mag if m.group(3) == "+" else -mag
    m2 = re.search(r"[A-Za-z0-9)]\s*\^?\s*(\d+)?([+-])$", s)
    if m2:
        # 避免把 "Fe-" 误解析为负电荷
        if s.endswith("-") and len(s) >= 2 and s[-2].isalpha() and not re.search(r"(?:Cl2|Br2|I2|F2|CN|ppy|bpy)\s*-$", s):
            return None
        mag = int(m2.group(1)) if m2.group(1) else 1
        return mag if m2.group(2) == "+" else -mag
    return None


def _strip_outer_prose_brackets(text: str) -> str:
    """去除 LLM 误加在中文/英文几何描述外层的占位方括号（保留真实配合物离子方括号如 [Ir(ppy)2Cl2]-）。"""
    s = (text or "").strip()
    if len(s) >= 2 and s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if any(
            kw in inner.lower()
            for kw in ("平面四方", "八面体", "椅式", "四面体", "三角双锥", "卟啉", "square", "octahedral", "chair", "tetrahedral", "porphyrin", "构象")
        ):
            return inner
    return s


def _strip_meta_parens(text: str) -> str:
    """剔除诸如（标 ax/eq）、(label ax/eq) 等绘图元指令括号。"""
    s = re.sub(r"[（(]\s*(?:标(?:注|记)?|带|含|show|with|label)?\s*(?:ax\s*/\s*eq|eq\s*/\s*ax|ax|eq|直立[键/与和]*平伏键?)\s*[）)]", "", text or "", flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", s).strip()


def check_coordination_charge(formula_or_label: str, net_charge: int | None = None) -> str | None:
    """校验常见单核有机金属配合物的氧化态与配体净电荷守恒；异常返回清晰中文警告，正常返回 None。"""
    raw = (formula_or_label or "").strip()
    if not raw:
        return None
    norm = raw.translate(_UNICODE_FORMULA_TRANS)
    # 豁免氯桥/多核双聚体（如 [(ppy)2Ir(μ-Cl)]2、[Ir(ppy)2(μ-Cl)]2、Ir2(ppy)4Cl2）
    if re.search(r"(?:μ|mu|µ)\s*-?\s*(?:Cl|Br|I|OH|OAc)", norm, re.IGNORECASE):
        return None
    if re.search(r"\]\s*2(?:\b|$)", norm) or re.search(r"\bIr2\b", norm):
        return None

    explicit_q = parse_explicit_net_charge(raw)
    eff_q = net_charge if net_charge is not None else (explicit_q if explicit_q is not None else 0)

    # 1. 单核八面体 Ir(ppy)2X2（X = Cl/Br/I/F/CN）：Ir(III) + 2 ppy⁻ + 2 X⁻ = 净电荷 -1
    m_ir = re.search(
        r"\bIr\s*\(\s*(dfppy|ppy)\s*\)\s*2\s*(?:\(\s*)?(Cl|Br|I|F|CN)(?:\s*\))?\s*2\b"
        r"|\bIr\s*(Cl|Br|I|F)\s*2\s*\(\s*(dfppy|ppy)\s*\)\s*2\b",
        norm,
    )
    if m_ir:
        lig = m_ir.group(1) or m_ir.group(4) or "ppy"
        hal = m_ir.group(2) or m_ir.group(3) or "Cl"
        if eff_q == 0:
            return (
                f"单核八面体配合物 Ir({lig})2{hal}2 中 Ir(III) + 2 个阴离子配体 {lig}\u207b + 2 个 {hal}\u207b "
                f"的净电荷应为 -1，建议写作 [Ir({lig})2{hal}2]\u207b（若指中性氯桥二聚体，请写作 [({lig})2Ir(\u03bc-{hal})]2）"
            )
        return None

    # 2. 单核 Ru(bpy)3 / Ru(phen)3 无抗衡阴离子且未标 +2 电荷（排除 Ru(bpy)3Cl2 等完整盐）
    m_ru = re.search(r"\bRu\s*\(\s*(bpy|bipy|phen)\s*\)\s*3\b", norm)
    if m_ru:
        tail = norm[m_ru.end():].strip()
        has_counterion = bool(re.match(r"^(?:\]?)\s*(?:Cl2|Br2|\(PF6\)2|\(BF4\)2|\(ClO4\)2|SO4|PF6|BF4)", tail))
        if not has_counterion and eff_q == 0:
            lig = m_ru.group(1)
            return (
                f"单核八面体配合物 Ru({lig})3 中 Ru(II) + 3 个中性配体 {lig} 的净电荷应为 +2，"
                f"建议写作 [Ru({lig})3]2+ 或补全抗衡阴离子（如 Ru({lig})3Cl2）"
            )
        return None

    # 3. 显式方括号六氰合铁 [Fe(CN)6] 缺少电荷（Fe(II)/Fe(III) + 6 CN- = 4- 或 3-，绝非中性）
    if re.search(r"\[\s*Fe\s*\(\s*CN\s*\)\s*6\s*\]", norm) and eff_q == 0:
        return "六氰合铁配离子 [Fe(CN)6] 缺少净电荷标注，请明确写为 [Fe(CN)6]4- 或 [Fe(CN)6]3-"

    return None


def _extract_chair_sub_from_smiles(smiles: str) -> str | None:
    s = (smiles or "").strip()
    if not s:
        return None
    if s in _CYCLOHEXANE_SMILES_SUBS:
        return _CYCLOHEXANE_SMILES_SUBS[s]
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None
        canon = Chem.MolToSmiles(mol, isomericSmiles=False)
        if canon in _CYCLOHEXANE_SMILES_SUBS:
            return _CYCLOHEXANE_SMILES_SUBS[canon]
        # 检查是否含饱和六元全碳环且只有一个单取代分支
        ri = mol.GetRingInfo()
        c6_rings = [
            set(r)
            for r in ri.AtomRings()
            if len(r) == 6
            and all(
                mol.GetAtomWithIdx(i).GetAtomicNum() == 6
                and not mol.GetAtomWithIdx(i).GetIsAromatic()
                for i in r
            )
        ]
        if len(c6_rings) != 1:
            return None
        ring = c6_rings[0]
        if mol.GetNumAtoms() == 6:
            return "H"
        attachments = []
        for idx in ring:
            a = mol.GetAtomWithIdx(idx)
            ext = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetIdx() not in ring]
            if ext:
                attachments.append((idx, ext))
        if len(attachments) == 1 and len(attachments[0][1]) == 1:
            root_ext = attachments[0][1][0]
            ext_count = mol.GetNumAtoms() - 6
            ext_z = mol.GetAtomWithIdx(root_ext).GetAtomicNum()
            if ext_count == 1:
                return {6: "Me", 8: "OH", 7: "NH2", 9: "F", 17: "Cl", 35: "Br", 53: "I"}.get(ext_z)
            if ext_count == 2 and ext_z == 6:
                return "Et"
            if ext_count == 3 and ext_z == 6:
                return "i-Pr" if mol.GetAtomWithIdx(root_ext).GetDegree() == 3 else "Pr"
            if ext_count == 4 and ext_z == 6 and mol.GetAtomWithIdx(root_ext).GetDegree() == 4:
                return "t-Bu"
            if ext_count == 6 and ext_z == 6 and mol.GetAtomWithIdx(root_ext).GetIsAromatic():
                return "Ph"
    except Exception:
        pass
    return None


def _extract_chair_substituents(name: str, label: str, smiles: str, request: str = "") -> dict[str, dict[str, str]]:
    item_text = f"{label} {name}".strip()
    sub = ""
    for pat, sym in _CHAIR_SUB_PATTERNS:
        if re.search(pat, item_text, re.IGNORECASE):
            sub = sym
            break
    if not sub:
        sub = _extract_chair_sub_from_smiles(smiles) or ""
    if not sub and request:
        # 仅在 request 靠近环己烷/chair 的局部片段检索取代基，避免串台
        m_clause = re.search(r"[^、,，;；\n]{0,18}(?:环己烷|环己醇|环己胺|cyclohexan\w*|chair)[^、,，;；\n]{0,18}", request, re.IGNORECASE)
        if m_clause:
            clause = m_clause.group(0)
            for pat, sym in _CHAIR_SUB_PATTERNS:
                if re.search(pat, clause, re.IGNORECASE):
                    sub = sym
                    break
    if not sub:
        # 若显式只是未取代“环己烷”，C1 两端均为 H；否则默认 H
        sub = "H"
    prefer_axial = bool(re.search(r"(?:直立取代|直立位|轴向取代|\baxial\s+(?:methyl|ethyl|chloro|bromo|hydroxy|t-?bu|me)\b|\bax-[A-Za-z])", item_text, re.IGNORECASE))
    if sub == "H":
        return {"C1": {"ax": "H", "eq": "H"}, "C4": {"ax": "H", "eq": "H"}}
    if prefer_axial:
        return {"C1": {"ax": sub, "eq": "H"}, "C4": {"ax": "H", "eq": "H"}}
    return {"C1": {"ax": "H", "eq": sub}, "C4": {"ax": "H", "eq": "H"}}


def _extract_metal_symbol(text: str, default: str = "Pd") -> str:
    norm = (text or "").translate(_UNICODE_FORMULA_TRANS)
    for m in _TRANSITION_METALS:
        if re.search(rf"(?<![A-Za-z]){m}(?![a-z])", norm):
            return m
    # 中文金属名兜底
    zh_map = {
        "钯": "Pd", "铂": "Pt", "铱": "Ir", "钌": "Ru", "铑": "Rh",
        "铁": "Fe", "钴": "Co", "镍": "Ni", "铜": "Cu", "锌": "Zn",
        "镁": "Mg", "锰": "Mn", "铬": "Cr", "金": "Au", "银": "Ag",
    }
    for zh, sym in zh_map.items():
        if zh in text:
            return sym
    return default


def _parse_complex_ligands(text: str, metal: str) -> list[tuple[str, int]]:
    """从配合物化学式提取 (配体名, 个数) 列表，保持原化学式常见缩写。"""
    norm = (text or "").translate(_UNICODE_FORMULA_TRANS)
    # 尝试定位包含金属中心的紧致化学式片段
    m_form = re.search(
        rf"\[?[^\s,，、;；]*?(?<![A-Za-z]){re.escape(metal)}(?![a-z])[^\s,，、;；]*?\]?",
        norm,
    )
    seg = m_form.group(0) if m_form else norm
    # 剥离外层电荷、方括号、cis-/trans-/fac-/mer- 前缀与金属符号本身
    seg = re.sub(r"^(?:cis|trans|fac|mer)-", "", seg, flags=re.IGNORECASE)
    seg = re.sub(r"\^?\d*[+-]$", "", seg)
    seg = seg.strip("[]")
    # 去掉中心金属及可能的价态如 (II)
    seg = re.sub(rf"(?<![A-Za-z]){re.escape(metal)}(?:\([IV]+\))?", "", seg, count=1)

    tokens: list[tuple[str, int]] = []
    pos = 0
    n = len(seg)
    while pos < n:
        ch = seg[pos]
        if ch == "(":
            depth = 1
            j = pos + 1
            while j < n and depth > 0:
                if seg[j] == "(":
                    depth += 1
                elif seg[j] == ")":
                    depth -= 1
                j += 1
            lig = seg[pos + 1 : j - 1].strip()
            m_num = re.match(r"(\d+)", seg[j:])
            cnt = int(m_num.group(1)) if m_num else 1
            if lig:
                tokens.append((lig, cnt))
            pos = j + (len(m_num.group(1)) if m_num else 0)
            continue
        m_hal = re.match(r"(Cl|Br|CN|CO|NO|OH|Me|Et|Ph|Py|py|F|I|H)(\d*)", seg[pos:])
        if m_hal:
            lig = m_hal.group(1)
            cnt = int(m_hal.group(2)) if m_hal.group(2) else 1
            tokens.append((lig, cnt))
            pos += len(m_hal.group(0))
            continue
        pos += 1
    return tokens


def _infer_square_planar_params(item_text: str, request: str = "") -> dict[str, Any]:
    norm = item_text.translate(_UNICODE_FORMULA_TRANS)
    low_all = f"{item_text} {request}".lower()
    is_cis = bool(re.search(r"(?:^|[\s\-(\[（])(?:cis|顺式|顺铂|cisplatin)(?:\b|[\-\s）)\]])", item_text, re.IGNORECASE))
    is_trans = bool(re.search(r"(?:^|[\s\-(\[（])(?:trans|反式|反铂|transplatin)(?:\b|[\-\s）)\]])", item_text, re.IGNORECASE))
    if not is_cis and not is_trans and request:
        # 仅在 request 邻近对应金属/平面四方时检查 cis/trans
        m_cl = re.search(r"[^、,，;；\n]{0,20}(?:平面四方|square[\s_-]planar|PdCl2|PtCl2|cisplatin|顺铂)[^、,，;；\n]{0,20}", request, re.IGNORECASE)
        if m_cl:
            cl_s = m_cl.group(0)
            is_cis = bool(re.search(r"(?:cis|顺式|顺铂|cisplatin)", cl_s, re.IGNORECASE))
            is_trans = bool(re.search(r"(?:trans|反式|反铂|transplatin)", cl_s, re.IGNORECASE))

    # 知名经典配合物快速精准映射
    if re.search(r"(?:顺铂|cisplatin|PtCl2\(NH3\)2|Pt\(NH3\)2Cl2)", norm, re.IGNORECASE):
        ligs = ["NH3", "Cl", "Cl", "NH3"] if is_trans else ["NH3", "NH3", "Cl", "Cl"]
        return {"metal": "Pt", "ligands": ligs, "dative": "auto", "isomer": "trans" if is_trans else "cis"}

    if re.search(r"(?:PdCl2\(PPh3\)2|Pd\(PPh3\)2Cl2)", norm, re.IGNORECASE):
        ligs = ["PPh3", "PPh3", "Cl", "Cl"] if is_cis else ["PPh3", "Cl", "Cl", "PPh3"]
        return {"metal": "Pd", "ligands": ligs, "dative": "auto", "isomer": "cis" if is_cis else "trans"}

    metal = _extract_metal_symbol(item_text, default="Pd")
    parsed = _parse_complex_ligands(item_text, metal)
    expanded: list[str] = []
    for lig, cnt in parsed:
        mult = 2 if lig.lower() in _BIDENTATE_LIGANDS else 1
        expanded.extend([lig] * (cnt * mult))

    if len(parsed) == 2 and parsed[0][1] == 2 and parsed[1][1] == 2 and len(expanded) == 4:
        # MA2B2 构型：按中性给体优先排 A，trans=[A, B, B, A]，cis=[A, A, B, B]
        l0, l1 = parsed[0][0], parsed[1][0]
        if l1.lower() in _NEUTRAL_DONOR_LIGANDS and l0.lower() not in _NEUTRAL_DONOR_LIGANDS:
            l0, l1 = l1, l0
        ligs = [l0, l0, l1, l1] if is_cis else [l0, l1, l1, l0]
    elif len(expanded) >= 4:
        ligs = expanded[:4]
    elif expanded:
        ligs = (expanded + ["L"] * 4)[:4]
    else:
        ligs = ["PPh3", "Cl", "Cl", "PPh3"]

    params: dict[str, Any] = {"metal": metal, "ligands": ligs, "dative": "auto"}
    if is_cis:
        params["isomer"] = "cis"
    elif is_trans:
        params["isomer"] = "trans"
    exp_q = parse_explicit_net_charge(item_text)
    if exp_q is not None and exp_q != 0:
        params["net_charge"] = exp_q
        params["bracket_charge"] = format_net_charge(exp_q)
    _ = low_all
    return params


def _infer_octahedral_params(item_text: str, request: str = "") -> dict[str, Any]:
    norm = item_text.translate(_UNICODE_FORMULA_TRANS)
    exp_q = parse_explicit_net_charge(item_text)

    # 1. Ir(ppy)2Cl2 / Ir(dfppy)2Cl2 / Ir(ppy)2Br2：Ir(III) + 2 ppy⁻ + 2 X⁻ -> net_charge = -1
    m_ir = re.search(
        r"\bIr\s*\(\s*(dfppy|ppy)\s*\)\s*2\s*(?:\(\s*)?(Cl|Br|I|F)(?:\s*\))?\s*2\b"
        r"|\bIr\s*(Cl|Br|I|F)\s*2\s*\(\s*(dfppy|ppy)\s*\)\s*2\b",
        norm,
    )
    if m_ir:
        lig = m_ir.group(1) or m_ir.group(4) or "ppy"
        hal = m_ir.group(2) or m_ir.group(3) or "Cl"
        net_q = exp_q if exp_q is not None else -1
        params: dict[str, Any] = {
            "metal": "Ir",
            "ligands": [lig, hal, lig, hal, lig, lig],
            "dative": [0, 2, 4, 5],
            "net_charge": net_q,
        }
        if net_q != 0:
            params["bracket_charge"] = format_net_charge(net_q)
        return params

    # 2. Ir(ppy)3：中性
    if re.search(r"\bIr\s*\(\s*(dfppy|ppy)\s*\)\s*3\b", norm):
        m3 = re.search(r"\bIr\s*\(\s*(dfppy|ppy)\s*\)\s*3\b", norm)
        lig = m3.group(1) if m3 else "ppy"
        return {"metal": "Ir", "ligands": [lig] * 6, "dative": [0, 2, 4], "net_charge": exp_q or 0}

    # 3. Ru(bpy)3 / Ru(phen)3：Ru(II) + 3 bpy -> net_charge = +2
    m_ru = re.search(r"\bRu\s*\(\s*(bpy|bipy|phen)\s*\)\s*3\b", norm)
    if m_ru:
        lig = m_ru.group(1)
        net_q = exp_q if exp_q is not None else 2
        params = {
            "metal": "Ru",
            "ligands": [lig] * 6,
            "dative": [0, 1],
            "net_charge": net_q,
        }
        if net_q != 0:
            params["bracket_charge"] = format_net_charge(net_q)
        return params

    metal = _extract_metal_symbol(item_text, default="Ru")
    parsed = _parse_complex_ligands(item_text, metal)
    expanded: list[str] = []
    for lig, cnt in parsed:
        mult = 2 if lig.lower() in _BIDENTATE_LIGANDS else 1
        expanded.extend([lig] * (cnt * mult))
    if len(expanded) >= 6:
        ligs = expanded[:6]
    elif expanded:
        ligs = (expanded + ["L"] * 6)[:6]
    else:
        ligs = ["CO", "Cl", "PPh3", "NH3", "NH3", "PPh3"]

    params = {"metal": metal, "ligands": ligs, "dative": "auto"}
    if exp_q is not None and exp_q != 0:
        params["net_charge"] = exp_q
        params["bracket_charge"] = format_net_charge(exp_q)
    _ = request
    return params


def infer_coord_template(
    name: str,
    label: str = "",
    smiles: str = "",
    request: str = "",
) -> tuple[str, dict[str, Any]] | None:
    """确定性从中文/英文物种名、标签、SMILES 与请求上下文推断立体配位/构象模板。

    严格避免误触发普通有机反应/机理分子（如 Salicylic acid、t-BuBr、Br2、SN2 或催化循环通式节点）。
    """
    raw_name = (name or "").strip()
    raw_label = (label or "").strip()
    raw_smi = (smiles or "").strip()
    raw_req = (request or "").strip()

    item_text = f"{_strip_outer_prose_brackets(raw_label)} {_strip_outer_prose_brackets(raw_name)}".strip()
    norm_item = item_text.translate(_UNICODE_FORMULA_TRANS)
    low_item = norm_item.lower()
    low_req = raw_req.lower()

    if not item_text and not raw_smi:
        return None

    # 1. 金属卟啉大环
    if re.search(r"卟啉|四吡咯|porphyrin|tetrapyrrole|metalloporphyrin", low_item):
        metal = _extract_metal_symbol(item_text, default="Fe")
        params: dict[str, Any] = {"metal": metal}
        if re.search(r"\btpp\b|四苯基|tetraphenyl", f"{low_item} {low_req}"):
            params["meso_substituent"] = "Ph"
        return ("metalloporphyrin", params)

    # 2. 环己烷椅式构象（含显式 椅式/chair，或 环己烷+ax/eq/直立/平伏，或平环 SMILES + 请求椅式）
    has_chair_word_item = bool(re.search(r"椅式|\bchair\b", low_item))
    has_cyclohex_item = bool(re.search(r"环己烷|环己醇|环己胺|cyclohexan|cyclohexanol|cyclohexyl", low_item))
    has_cyclohex_smi = _extract_chair_sub_from_smiles(raw_smi) is not None
    has_ax_eq_item = bool(re.search(r"\bax\b|\beq\b|ax/eq|直立|平伏|构象|conformation", low_item))
    has_chair_or_ax_req = bool(re.search(r"椅式|\bchair\b|ax\s*/\s*eq|\bax\b.*\beq\b|直立.*平伏", low_req))

    if has_chair_word_item or (has_cyclohex_item and (has_ax_eq_item or has_chair_or_ax_req)) or (
        has_cyclohex_smi and has_chair_or_ax_req and not re.search(r"苯|benzene|Pd|Pt|Ir|Ru", item_text)
    ):
        subs = _extract_chair_substituents(raw_name, raw_label, raw_smi, raw_req)
        return ("chair", {"substituents": subs, "show_ax_eq": True})

    # 3. 平面四方配合物（显式关键词 / 经典配合物 / 请求语境联动）
    has_sq_item = bool(re.search(r"平面四方|square[\s_-]?planar", low_item))
    is_iconic_sq = bool(
        re.search(
            r"(?:PdCl2\(PPh3\)2|Pd\(PPh3\)2Cl2|PtCl2\(NH3\)2|Pt\(NH3\)2Cl2|PtCl2\(PPh3\)2|"
            r"cisplatin|transplatin|顺铂|反铂|\[PtCl4\]2-|\[PdCl4\]2-|\[Ni\(CN\)4\]2-|"
            r"RhCl\(PPh3\)3|IrCl\(CO\)\(PPh3\)2)",
            norm_item,
            re.IGNORECASE,
        )
    )
    has_sq_req = bool(re.search(r"平面四方|square[\s_-]?planar", low_req))
    has_d8_metal_item = bool(re.search(r"(?<![A-Za-z])(?:Pd|Pt|Ni|Rh|Au)(?![a-z])", norm_item)) and bool(
        re.search(r"(?:Cl|Br|I|PPh3|NH3|CN|CO|py)", norm_item)
    )
    if has_sq_item or is_iconic_sq or (has_d8_metal_item and has_sq_req and not re.search(r"八面体|octahedral", low_item)):
        return ("square_planar", _infer_square_planar_params(item_text, raw_req))

    # 4. 八面体配合物（显式关键词 / 经典配合物 / 请求语境联动；排除光催化循环节点 dtbbpy）
    has_oct_item = bool(re.search(r"八面体|octahedral", low_item))
    is_dimer = bool(re.search(r"(?:μ|mu|µ)\s*-?\s*Cl|\]\s*2(?:\b|$)|\bIr2\b", norm_item, re.IGNORECASE))
    is_iconic_oct = (not is_dimer) and bool(
        re.search(
            r"(?:\bIr\s*\(\s*(?:dfppy|ppy)\s*\)\s*2\s*(?:Cl|Br|I|F)2\b|"
            r"\bIr\s*(?:Cl|Br|I|F)2\s*\(\s*(?:dfppy|ppy)\s*\)\s*2\b|"
            r"\bRu\s*\(\s*(?:bpy|bipy|phen)\s*\)\s*3\b|"
            r"\[\s*Fe\s*\(\s*CN\s*\)\s*6\s*\]|"
            r"\[\s*Co\s*\(\s*NH3\s*\)\s*6\s*\])",
            norm_item,
        )
    )
    has_oct_req = bool(re.search(r"八面体|octahedral", low_req))
    has_oct_metal_item = bool(
        re.search(r"(?<![A-Za-z])(?:Ir|Ru|Fe|Co|Os|Cr|Mn|Re|Mo|W|Rh)(?![a-z])", norm_item)
    ) and bool(re.search(r"(?:ppy|bpy|bipy|phen|Cl|Br|CN|CO|NH3|PPh3|H2O)", norm_item))
    if has_oct_item or is_iconic_oct or (has_oct_metal_item and has_oct_req and not has_sq_item):
        return ("octahedral", _infer_octahedral_params(item_text, raw_req))

    # 5. 三角双锥（仅显式请求）
    if re.search(r"三角双锥|trigonal[\s_-]?bipyramid", low_item):
        center = _extract_metal_symbol(item_text, default="P")
        if re.search(r"(?<![A-Za-z])P(?![a-z])", norm_item) and "PPh3" not in norm_item:
            center = "P"
        parsed = _parse_complex_ligands(item_text, center)
        ligs = [lig for lig, cnt in parsed for _ in range(cnt)]
        params = {"center": center, "ligands": (ligs + ["Cl"] * 5)[:5] if ligs else ["Cl"] * 5}
        return ("trigonal_bipyramid", params)

    # 6. 四面体（严格仅当条目自身显式要求四面体几何模板，绝不误伤普通有机分子）
    if re.search(r"四面体|tetrahedral", low_item):
        center = _extract_metal_symbol(item_text, default="C")
        if center == "C" and re.search(r"(?<![A-Za-z])Si(?![a-z])", norm_item):
            center = "Si"
        parsed = _parse_complex_ligands(item_text, center)
        ligs = [lig for lig, cnt in parsed for _ in range(cnt)]
        params = {"center": center, "ligands": (ligs + ["H"] * 4)[:4] if ligs else ["Me", "H", "Cl", "Br"]}
        return ("tetrahedral", params)

    return None


def clean_coord_caption(name: str, label: str, template: str, params: dict[str, Any]) -> str:
    """规范化配位/构象模板标题：去除冗余 [平面四方 ...] 占位括号，并按净电荷统一 [Ir(ppy)2Cl2]⁻ 等写法。"""
    raw = _strip_meta_parens(_strip_outer_prose_brackets(label or name or ""))
    canon = normalize_coord_template(template)

    if canon == "square_planar":
        cleaned = re.sub(r"^(?:平面四方(?:配合物)?|square[\s_-]?planar(?:\s+complex)?)\s*[:：\-]?\s*", "", raw, flags=re.IGNORECASE).strip()
        if not cleaned:
            cleaned = raw
        norm_c = cleaned.translate(_UNICODE_FORMULA_TRANS)
        if re.fullmatch(r"(?:PdCl2\(PPh3\)2|Pd\(PPh3\)2Cl2)", norm_c):
            iso = str(params.get("isomer") or "trans").strip().lower()
            return f"{iso}-PdCl2(PPh3)2"
        if re.fullmatch(r"(?:PtCl2\(NH3\)2|Pt\(NH3\)2Cl2|cisplatin|顺铂)", norm_c, re.IGNORECASE):
            iso = str(params.get("isomer") or "cis").strip().lower()
            return f"{iso}-PtCl2(NH3)2"
        return cleaned or f"{params.get('metal', 'Pd')} complex"

    if canon == "octahedral":
        cleaned = re.sub(r"^(?:八面体(?:配合物)?|octahedral(?:\s+complex)?)\s*[:：\-]?\s*", "", raw, flags=re.IGNORECASE).strip()
        if not cleaned:
            cleaned = raw
        norm_c = cleaned.translate(_UNICODE_FORMULA_TRANS)
        net_q = params.get("net_charge")
        if net_q is None and params.get("bracket_charge"):
            bc = str(params["bracket_charge"]).strip().translate(_UNICODE_FORMULA_TRANS)
            net_q = -1 if bc == "-" else (1 if bc == "+" else None)
        if re.fullmatch(r"\[?\s*Ir\s*\(\s*(dfppy|ppy)\s*\)\s*2\s*(Cl|Br|I|F)2\s*\]?\s*[-]?", norm_c):
            m = re.fullmatch(r"\[?\s*Ir\s*\(\s*(dfppy|ppy)\s*\)\s*2\s*(Cl|Br|I|F)2\s*\]?\s*[-]?", norm_c)
            lig, hal = m.group(1), m.group(2)
            if net_q == -1:
                return f"[Ir({lig})2{hal}2]\u207b"
        if re.fullmatch(r"\[?\s*Ru\s*\(\s*(bpy|bipy|phen)\s*\)\s*3\s*\]?\s*(?:2\+)?", norm_c):
            m = re.fullmatch(r"\[?\s*Ru\s*\(\s*(bpy|bipy|phen)\s*\)\s*3\s*\]?\s*(?:2\+)?", norm_c)
            if net_q == 2:
                return f"[Ru({m.group(1)})3]2+"
        return cleaned or f"{params.get('metal', 'Ru')} complex"

    if canon == "chair":
        return raw or "环己烷椅式构象"

    if canon == "metalloporphyrin":
        return raw or f"{params.get('metal', 'Fe')}-porphyrin"

    return raw or canon


def resolve_coord_template_spec(
    template: str = "",
    params: dict[str, Any] | None = None,
    *,
    name: str = "",
    label: str = "",
    smiles: str = "",
    request: str = "",
) -> tuple[str, dict[str, Any], str]:
    """统一解析配位/构象模板（显式优先 + 自动推断补全参数 + 标题规范化）。"""
    explicit = normalize_coord_template(template)
    user_p = dict(params) if isinstance(params, dict) else {}

    if explicit:
        inferred = infer_coord_template(name, label, smiles, request=request)
        merged: dict[str, Any] = {}
        if inferred is not None and inferred[0] == explicit:
            merged.update(inferred[1])
        elif explicit == "chair" and not user_p.get("substituents") and "c1_eq" not in user_p and "c1_ax" not in user_p:
            merged["substituents"] = _extract_chair_substituents(name, label, smiles, request)
            merged["show_ax_eq"] = True
        elif explicit == "square_planar" and not user_p.get("ligands"):
            merged.update(_infer_square_planar_params(f"{label} {name}", request))
        elif explicit == "octahedral" and not user_p.get("ligands"):
            merged.update(_infer_octahedral_params(f"{label} {name}", request))
        elif explicit == "metalloporphyrin" and not user_p.get("metal"):
            merged["metal"] = _extract_metal_symbol(f"{label} {name}", default="Fe")
        merged.update(user_p)
        # 若显式给了配体但未填 net_charge/bracket_charge，且名称是单核带电配合物（如 Ir(ppy)2Cl2 / Ru(bpy)3），自动补全电荷
        if "bracket_charge" not in merged and "net_charge" not in merged:
            hint_text = f"{label} {name}"
            hint_q = parse_explicit_net_charge(hint_text)
            if hint_q is not None and hint_q != 0:
                merged["net_charge"] = hint_q
                merged["bracket_charge"] = format_net_charge(hint_q)
            elif explicit == "octahedral" and check_coordination_charge(hint_text) is not None:
                norm_hint = hint_text.translate(_UNICODE_FORMULA_TRANS)
                if re.search(r"\bRu\s*\(\s*(?:bpy|bipy|phen)\s*\)\s*3\b", norm_hint):
                    merged["net_charge"] = 2
                    merged["bracket_charge"] = "2+"
                else:
                    merged["net_charge"] = -1
                    merged["bracket_charge"] = "\u2212"
        caption = clean_coord_caption(name, label, explicit, merged)
        return explicit, merged, caption

    inferred = infer_coord_template(name, label, smiles, request=request)
    if inferred is None:
        return "", {}, ""
    tpl, inf_p = inferred
    merged = dict(inf_p)
    merged.update(user_p)
    caption = clean_coord_caption(name, label, tpl, merged)
    return tpl, merged, caption


def normalize_coord_template(raw: str | None) -> str:
    """规范化模板名称；未知名称返回空字符串。"""
    key = (raw or "").strip().lower().replace(" ", "_").replace("-", "_")
    if not key:
        return ""
    return _TEMPLATE_ALIASES.get(key, "")


def _infer_element(text: str) -> tuple[int, str, bool]:
    """从配体或中心原子文本推断 (原子序数, 主元素符号, 是否需要显式多字符标签)。"""
    s = (text or "").strip()
    if not s:
        return (6, "C", False)
    if s in _ELEMENT_Z:
        return (_ELEMENT_Z[s], s, False)
    # 先匹配双字母元素（如 Cl, Br, Pd, Pt, Fe, Ru, Ir, Rh, Mg, Zn, Co, Ni, Cu, Mn）
    if len(s) >= 2 and s[:2] in _ELEMENT_Z and (len(s) == 2 or not s[1].isupper()):
        el = s[:2]
        return (_ELEMENT_Z[el], el, len(s) > 2)
    # 常见左侧反转配体（如 Ph3P, H3N, HO, OC, H3C）
    upper_key = s
    if upper_key in _RIGHT_FLIP_LABELS:
        canon = _RIGHT_FLIP_LABELS[upper_key]
        z, el, _ = _infer_element(canon)
        return (z, el, True)
    if s[0] in _ELEMENT_Z:
        return (_ELEMENT_Z[s[0]], s[0], len(s) > 1)
    # 常见有机基团或占位符（Me, Et, Ph, R, L, py, X, Nu, LG）
    low = s.lower()
    if low in ("py", "bipy", "en"):
        return (7, "N", True)
    if low in ("thf", "oac", "ome", "oet", "or"):
        return (8, "O", True)
    return (6, "C", True)


def _orient_ligand_text(raw: str, on_left: bool) -> str:
    """规范化配体缩写为 ChemDraw 原生正向化学式写法（例如 Ph3P → PPh3、HO → OH、H3C → CH3）。

    在 ChemDraw 23.1.1 CDXML 中，当原子位于键左侧且标注 `LabelAlignment="Right"` 时，
    ChemDraw 会自动将正向化学式反转渲染为给体朝向中心的形式（`PPh3` → `Ph₃P`、`OH` → `HO`、`CH3` → `H₃C`）；
    若预先手工反转再附 `LabelAlignment="Right"`，会被 ChemDraw 二次反转回错方向并触发价态警告。
    """
    s = (raw or "").strip()
    if not s:
        return "L"
    _ = on_left
    return _RIGHT_FLIP_LABELS.get(s, s)


def _make_ligand_atom(
    text: str,
    x: float,
    y: float,
    *,
    on_left: bool,
    charge: int = 0,
) -> Atom2D:
    oriented = _orient_ligand_text(text, on_left=on_left)
    z, sym, need_custom = _infer_element(oriented)
    # 若仅是单元素卤素/氢/碳等纯元素符号，直接使用原生元素显示；多字符缩写或 L/R/X/Me 使用显式 label
    if oriented in _ELEMENT_Z:
        return Atom2D(
            z=z,
            symbol=sym,
            x=x,
            y=y,
            h=0,
            charge=charge,
            ignore_warnings=True,
            label="",
        )
    return Atom2D(
        z=z,
        symbol=sym,
        x=x,
        y=y,
        h=0,
        charge=charge,
        ignore_warnings=True,
        label=oriented,
    )


def _make_center_atom(text: str, x: float = 0.0, y: float = 0.0, *, charge: int = 0, bare_carbon: bool = False) -> Atom2D:
    s = (text or "Pd").strip()
    if bare_carbon and s == "C":
        return Atom2D(z=6, symbol="C", x=x, y=y, h=0, charge=charge, ignore_warnings=True, label="")
    z, sym, need_custom = _infer_element(s)
    return Atom2D(
        z=z,
        symbol=sym,
        x=x,
        y=y,
        h=0,
        charge=charge,
        ignore_warnings=True,
        label=s if need_custom else "",
    )


def _resolve_display(
    idx: int,
    ligand_text: str,
    default_display: str,
    params: dict[str, Any],
) -> tuple[str, bool]:
    """解析单条配位键显示类型，返回 (display_str, donor_to_center)。"""
    bond_displays = params.get("bond_displays")
    if isinstance(bond_displays, (list, tuple)) and idx < len(bond_displays):
        raw_d = str(bond_displays[idx] or "").strip()
        if raw_d:
            is_dative = raw_d.lower() == "dative"
            return (raw_d, is_dative)
    dative_cfg = params.get("dative")
    if dative_cfg is True:
        return ("Dative", True)
    if isinstance(dative_cfg, (list, tuple, set)):
        if idx in dative_cfg:
            return ("Dative", True)
    elif dative_cfg == "auto":
        if (ligand_text or "").strip().lower() in _NEUTRAL_DONOR_LIGANDS:
            return ("Dative", True)
    return (default_display, default_display.lower() == "dative")


def _build_square_planar(params: dict[str, Any], bl: float) -> Mol2D:
    metal = str(params.get("metal") or params.get("center") or "Pd").strip() or "Pd"
    raw_ligs = params.get("ligands")
    if isinstance(raw_ligs, (list, tuple)) and len(raw_ligs) >= 4:
        ligs = [str(x) for x in raw_ligs[:4]]
    else:
        ligs = ["PPh3", "Cl", "Cl", "PPh3"]
    charge = int(params.get("center_charge", 0) or 0)
    r = 1.55 * bl

    atoms = [_make_center_atom(metal, 0.0, 0.0, charge=charge)]
    bonds: list[Bond2D] = []
    # (angle_deg, default_display, on_left)
    slots = [
        (-150.0, "WedgedHashBegin", True),
        (-30.0, "WedgedHashBegin", False),
        (150.0, "WedgeBegin", True),
        (30.0, "WedgeBegin", False),
    ]
    for idx, (ang_deg, def_disp, on_left) in enumerate(slots):
        rad = math.radians(ang_deg)
        lx, ly = r * math.cos(rad), r * math.sin(rad)
        atoms.append(_make_ligand_atom(ligs[idx], lx, ly, on_left=on_left))
        disp, donor_to_center = _resolve_display(idx, ligs[idx], def_disp, params)
        st = "wedge" if disp.lower().startswith("wedge") and "hash" not in disp.lower() else (
            "hash" if "hash" in disp.lower() else None
        )
        if donor_to_center:
            bonds.append(Bond2D(a=idx + 1, b=0, order=1, display=disp))
        else:
            bonds.append(Bond2D(a=0, b=idx + 1, order=1, stereo=st, display=disp))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="square_planar")


def _build_octahedral(params: dict[str, Any], bl: float) -> Mol2D:
    metal = str(params.get("metal") or params.get("center") or "Ru").strip() or "Ru"
    raw_ligs = params.get("ligands")
    if isinstance(raw_ligs, (list, tuple)) and len(raw_ligs) >= 6:
        ligs = [str(x) for x in raw_ligs[:6]]
    else:
        ligs = ["CO", "Cl", "PPh3", "NH3", "NH3", "PPh3"]
    charge = int(params.get("center_charge", 0) or 0)
    r_ax = 1.50 * bl
    r_eq = 1.65 * bl

    atoms = [_make_center_atom(metal, 0.0, 0.0, charge=charge)]
    bonds: list[Bond2D] = []
    slots = [
        (-90.0, r_ax, "", False),
        (90.0, r_ax, "", False),
        (-150.0, r_eq, "WedgedHashBegin", True),
        (-30.0, r_eq, "WedgedHashBegin", False),
        (150.0, r_eq, "WedgeBegin", True),
        (30.0, r_eq, "WedgeBegin", False),
    ]
    for idx, (ang_deg, rad_len, def_disp, on_left) in enumerate(slots):
        rad = math.radians(ang_deg)
        lx, ly = rad_len * math.cos(rad), rad_len * math.sin(rad)
        atoms.append(_make_ligand_atom(ligs[idx], lx, ly, on_left=on_left))
        disp, donor_to_center = _resolve_display(idx, ligs[idx], def_disp, params)
        # 八面体赤道面 4 条立体键（idx 2,3 后虚楔 WedgedHashBegin；idx 4,5 前实楔 WedgeBegin）
        # 默认保留三维楔/虚楔透视，不被 `dative` 覆盖掉立体感（除非显式通过 bond_displays 指定）。
        explicit_bds = params.get("bond_displays")
        has_explicit_bd = isinstance(explicit_bds, (list, tuple)) and idx < len(explicit_bds) and bool(str(explicit_bds[idx] or "").strip())
        if idx >= 2 and donor_to_center and not has_explicit_bd:
            disp = def_disp
            donor_to_center = False
        st = "wedge" if disp.lower().startswith("wedge") and "hash" not in disp.lower() else (
            "hash" if "hash" in disp.lower() else None
        )
        if donor_to_center:
            bonds.append(Bond2D(a=idx + 1, b=0, order=1, display=disp))
        else:
            bonds.append(Bond2D(a=0, b=idx + 1, order=1, stereo=st, display=disp))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="octahedral")


def _build_tetrahedral(params: dict[str, Any], bl: float) -> Mol2D:
    center = str(params.get("center") or params.get("metal") or "C").strip() or "C"
    raw_ligs = params.get("ligands")
    if isinstance(raw_ligs, (list, tuple)) and len(raw_ligs) >= 4:
        ligs = [str(x) for x in raw_ligs[:4]]
    else:
        ligs = ["Me", "H", "Cl", "Br"]
    charge = int(params.get("center_charge", 0) or 0)
    bare_c = bool(params.get("bare_carbon", center == "C"))
    r = 1.45 * bl

    atoms = [_make_center_atom(center, 0.0, 0.0, charge=charge, bare_carbon=bare_c)]
    bonds: list[Bond2D] = []
    # 2 平面键（上 -90°、左下 +150°）+ 1 前楔（右下 +60°）+ 1 后虚楔（右偏下 +10°）
    slots = [
        (-90.0, "", False),
        (150.0, "", True),
        (60.0, "WedgeBegin", False),
        (10.0, "WedgedHashBegin", False),
    ]
    for idx, (ang_deg, def_disp, on_left) in enumerate(slots):
        rad = math.radians(ang_deg)
        lx, ly = r * math.cos(rad), r * math.sin(rad)
        atoms.append(_make_ligand_atom(ligs[idx], lx, ly, on_left=on_left))
        disp, donor_to_center = _resolve_display(idx, ligs[idx], def_disp, params)
        st = "wedge" if disp.lower().startswith("wedge") and "hash" not in disp.lower() else (
            "hash" if "hash" in disp.lower() else None
        )
        if donor_to_center:
            bonds.append(Bond2D(a=idx + 1, b=0, order=1, display=disp))
        else:
            bonds.append(Bond2D(a=0, b=idx + 1, order=1, stereo=st, display=disp))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="tetrahedral")


def _build_trigonal_bipyramid(params: dict[str, Any], bl: float, *, raw_alias: str = "") -> Mol2D:
    is_sn2 = (raw_alias.strip().lower() == "sn2_tbp") or (str(params.get("axial", "")).strip().lower() == "horizontal")
    center = str(params.get("center") or params.get("metal") or ("C" if is_sn2 else "P")).strip()
    raw_ligs = params.get("ligands")
    if isinstance(raw_ligs, (list, tuple)) and len(raw_ligs) >= 5:
        ligs = [str(x) for x in raw_ligs[:5]]
    elif is_sn2:
        ligs = ["HO", "Br", "H", "H", "H"]
    else:
        ligs = ["Cl", "Cl", "Cl", "Cl", "Cl"]
    charge = int(params.get("center_charge", 0) or 0)
    bare_c = bool(params.get("bare_carbon", center == "C"))
    axial_disp = str(params.get("axial_display", "Dash" if is_sn2 else "") or "").strip()

    atoms = [_make_center_atom(center, 0.0, 0.0, charge=charge, bare_carbon=bare_c)]
    bonds: list[Bond2D] = []

    if is_sn2:
        r_ax = max(1.60 * bl, 23.0)
        r_eq = 1.15 * bl if all(len(x) <= 1 for x in ligs[2:5]) else 1.40 * bl
        slots = [
            (180.0, r_ax, axial_disp, True, "forming" if axial_disp.lower() == "dash" else ""),
            (0.0, r_ax, axial_disp, False, "breaking" if axial_disp.lower() == "dash" else ""),
            (-90.0, r_eq, "", False, ""),
            (130.0, r_eq, "WedgeBegin", True, ""),
            (50.0, r_eq, "WedgedHashBegin", False, ""),
        ]
    else:
        r_ax = 1.50 * bl
        r_eq = 1.50 * bl
        slots = [
            (-90.0, r_ax, axial_disp, False, ""),
            (90.0, r_ax, axial_disp, False, ""),
            (180.0, r_eq, "", True, ""),
            (30.0, r_eq, "WedgeBegin", False, ""),
            (-30.0, r_eq, "WedgedHashBegin", False, ""),
        ]

    for idx, (ang_deg, rad_len, def_disp, on_left, pkind) in enumerate(slots):
        rad = math.radians(ang_deg)
        lx, ly = rad_len * math.cos(rad), rad_len * math.sin(rad)
        atoms.append(_make_ligand_atom(ligs[idx], lx, ly, on_left=on_left))
        disp, donor_to_center = _resolve_display(idx, ligs[idx], def_disp, params)
        st = "wedge" if disp.lower().startswith("wedge") and "hash" not in disp.lower() else (
            "hash" if "hash" in disp.lower() else None
        )
        if donor_to_center:
            bonds.append(Bond2D(a=idx + 1, b=0, order=1, partial=pkind, display=disp))
        else:
            bonds.append(Bond2D(a=0, b=idx + 1, order=1, stereo=st, partial=pkind, display=disp))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="trigonal_bipyramid")


def _build_chair(params: dict[str, Any], bl: float) -> Mol2D:
    """标准环己烷椅式构象（对边严格平行，键长 = 1.0*BL，前景 C2-C3 粗键 Bold，交替 ±90° 直立键与平行平伏键）。"""
    # 规范 6 环顶点（y 轴向下，中心对称于 (0, 0)，对边严格平行）
    # C1(右顶UP), C2(前右DOWN), C3(前左UP), C4(左底DOWN), C5(后左UP), C6(后右DOWN)
    ring_unit = [
        (1.235, -0.433),   # C1 (idx 0, UP)
        (0.735, 0.433),    # C2 (idx 1, DOWN)
        (-0.250, 0.259),   # C3 (idx 2, UP)
        (-1.235, 0.433),   # C4 (idx 3, DOWN)
        (-0.735, -0.433),  # C5 (idx 4, UP)
        (0.250, -0.259),   # C6 (idx 5, DOWN)
    ]
    atoms = [
        Atom2D(z=6, symbol="C", x=ux * bl, y=uy * bl, h=0, ignore_warnings=True)
        for ux, uy in ring_unit
    ]
    bonds: list[Bond2D] = [
        Bond2D(0, 1, order=1),
        Bond2D(1, 2, order=1, display="Bold"),  # 前景加粗键
        Bond2D(2, 3, order=1),
        Bond2D(3, 4, order=1),
        Bond2D(4, 5, order=1),
        Bond2D(5, 0, order=1),
    ]

    # 严格交替直立（±90°）与平行平伏键单位方向
    ax_dir = [
        (0.0, -1.0),   # C1 UP
        (0.0, 1.0),    # C2 DOWN
        (0.0, -1.0),   # C3 UP
        (0.0, 1.0),    # C4 DOWN
        (0.0, -1.0),   # C5 UP
        (0.0, 1.0),    # C6 DOWN
    ]
    eq_dir = [
        (0.985, 0.174),    # C1 平行于 C5-C6
        (0.985, -0.174),   # C2 平行于 C6-C1
        (-0.500, 0.866),   # C3 平行于 C1-C2
        (-0.985, -0.174),  # C4 平行于 C2-C3
        (-0.985, 0.174),   # C5 平行于 C3-C4
        (0.500, -0.866),   # C6 平行于 C4-C5
    ]

    # 解析取代基配置；默认在 C1 与 C4 上显式展示直立/平伏键（无环边交叉）
    raw_subs = params.get("substituents")
    sub_map: dict[int, dict[str, str]] = {}
    if isinstance(raw_subs, dict) and raw_subs:
        for k, v in raw_subs.items():
            try:
                ci = int(str(k).lstrip("Cc")) - 1
            except ValueError:
                continue
            if 0 <= ci < 6 and isinstance(v, dict):
                sub_map[ci] = {str(sk).lower(): str(sv) for sk, sv in v.items() if sv is not None}
    else:
        sub_map = {
            0: {"ax": str(params.get("c1_ax", "H")), "eq": str(params.get("c1_eq", "Me"))},
            3: {"ax": str(params.get("c4_ax", "H")), "eq": str(params.get("c4_eq", "H"))},
        }

    show_ax_eq = bool(params.get("show_ax_eq", True))
    extra_labels: list[tuple[float, float, str, int, float]] = []
    sub_len = 0.96 * bl
    nom_fs = 10.0 * (bl / BOND_LEN)
    ann_ratio = 0.72
    ann_fs = max(6.0, nom_fs * ann_ratio)
    ann_gap = max(4.0, 0.28 * bl)

    for ci in sorted(sub_map.keys()):
        cx, cy = atoms[ci].x, atoms[ci].y
        spec = sub_map[ci]
        for kind, dirs in (("ax", ax_dir), ("eq", eq_dir)):
            if kind not in spec:
                continue
            dx, dy = dirs[ci]
            sx, sy = cx + dx * sub_len, cy + dy * sub_len
            lbl_text = str(spec[kind] or "H").strip()
            s_idx = len(atoms)
            atoms.append(_make_ligand_atom(lbl_text, sx, sy, on_left=(dx < -0.2)))
            bonds.append(Bond2D(ci, s_idx, order=1))
            if show_ax_eq:
                # 精确度量取代基实际标签宽与斜体 ax/eq 宽度，严格将角标置于取代基标签外框之外，零碰撞
                sub_w = max(
                    nom_fs * 0.65,
                    measure_run_width(lbl_text, font_name="Arial", font_size=nom_fs, face=FACE_FORMULA),
                )
                ann_w = max(
                    6.0,
                    measure_run_width(kind, font_name="Arial", font_size=ann_fs, face=FACE_ITALIC),
                )
                half_c = nom_fs * 0.36
                if dx > 0.2:
                    sub_l, sub_r = sx - half_c, sx - half_c + sub_w
                elif dx < -0.2:
                    sub_r, sub_l = sx + half_c, sx + half_c - sub_w
                else:
                    sub_l, sub_r = sx - 0.5 * sub_w, sx + 0.5 * sub_w
                sub_t = sy - nom_fs * 0.55
                sub_b = sy + nom_fs * 0.50

                if abs(dx) < 0.2:
                    # 直立键 ax：严格置于取代基外框上方或下方并轻微向环外侧偏移
                    side_sign = 1.0 if cx >= 0.0 else -1.0
                    lx = sx + side_sign * max(0.45 * bl, 0.5 * sub_w + 0.5 * ann_w + 1.5)
                    ly = (sub_t - 2.0) if dy < 0.0 else (sub_b + ann_fs + 1.5)
                elif dx > 0.0:
                    # 右侧平伏键 eq：严格置于取代基右边界外侧 + ann_gap
                    lx = sub_r + ann_gap + 0.5 * ann_w
                    ly = sy + nom_fs * 0.22
                else:
                    # 左侧平伏键 eq：严格置于取代基左边界外侧 - ann_gap
                    lx = sub_l - ann_gap - 0.5 * ann_w
                    ly = sy + nom_fs * 0.22
                extra_labels.append((lx, ly, kind, 2, ann_ratio))

    # 未挂显式取代基的环碳补足隐式氢数（不产生额外标签，保持经典骨骼式）
    deg = [0] * len(atoms)
    for b in bonds:
        deg[b.a] += 1
        deg[b.b] += 1
    for ci in range(6):
        atoms[ci].h = max(0, 4 - deg[ci])

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="chair", extra_labels=extra_labels)


def _build_metalloporphyrin(params: dict[str, Any], bl: float) -> Mol2D:
    """C4 对称金属卟啉大环（25 原子 C20H12N4M + 4 条 N -> M Dative 配位键 + 11 条共轭双键）。"""
    metal = str(params.get("metal") or params.get("center") or "Fe").strip() or "Fe"
    charge = int(params.get("center_charge", 0) or 0)
    r_n = 1.45 * bl
    m_coord = 1.774 * bl

    atoms: list[Atom2D] = [_make_center_atom(metal, 0.0, 0.0, charge=charge)]
    bonds: list[Bond2D] = []

    # 单个东向吡咯单元相对坐标（单位 bl，五元环每条边严格 1.000 * bl）
    c54, s54 = math.cos(math.radians(54.0)), math.sin(math.radians(54.0))
    c18 = math.cos(math.radians(18.0))
    pyr_local = [
        (r_n, 0.0),                                   # N
        (r_n + c54 * bl, -s54 * bl),                  # Ca1
        (r_n + (c54 + c18) * bl, -0.5 * bl),          # Cb1
        (r_n + (c54 + c18) * bl, 0.5 * bl),           # Cb2
        (r_n + c54 * bl, s54 * bl),                   # Ca2
    ]

    pyr_ids: list[list[int]] = []
    for k in range(4):
        ang = math.radians(90.0 * k)
        ca, sa = math.cos(ang), math.sin(ang)
        ids_k: list[int] = []
        for j, (lx, ly) in enumerate(pyr_local):
            rx = lx * ca - ly * sa
            ry = lx * sa + ly * ca
            idx = len(atoms)
            if j == 0:
                atoms.append(Atom2D(z=7, symbol="N", x=rx, y=ry, h=0, ignore_warnings=True))
            elif j in (2, 3):
                atoms.append(Atom2D(z=6, symbol="C", x=rx, y=ry, h=1, ignore_warnings=True))
            else:
                atoms.append(Atom2D(z=6, symbol="C", x=rx, y=ry, h=0, ignore_warnings=True))
            ids_k.append(idx)
        pyr_ids.append(ids_k)

    # 4 个 meso-CH 桥连碳（分别位于 SE, SW, NW, NE）
    meso_signs = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
    meso_ids: list[int] = []
    for sx, sy in meso_signs:
        mid = len(atoms)
        atoms.append(Atom2D(z=6, symbol="C", x=sx * m_coord, y=sy * m_coord, h=1, ignore_warnings=True))
        meso_ids.append(mid)

    # 4 条 N - M 配位键：2 个亚胺氮（k=0, 2，环内含 C=N 双键）为中性配位键 N -> M (Order="dative")，
    # 2 个去质子化吡咯氮（k=1, 3，环内两条单键）为共价单键 N - M (Order="1")，
    # 严格符合二价卟啉配体化学价态，确保 ChemDraw 23.1.1 对全部 4 个氮原子零价态警告。
    for k in range(4):
        if k in (0, 2):
            bonds.append(Bond2D(a=pyr_ids[k][0], b=0, order=1, display="Dative"))
        else:
            bonds.append(Bond2D(a=pyr_ids[k][0], b=0, order=1))

    # 11 条化学等价 Kekule 共轭双键 + 单键闭合 4 个吡咯与 4 个 meso 桥
    # k=0: N0=Ca1_0, Cb1_0=Cb2_0, Ca2_0=meso0
    # k=1: Ca1_1=Cb1_1, Cb2_1=Ca2_1
    # k=2: meso1=Ca1_2, Cb1_2=Cb2_2, Ca2_2=N2
    # k=3: meso2=Ca1_3, Cb1_3=Cb2_3, Ca2_3=meso3
    for k in range(4):
        n_id, ca1, cb1, cb2, ca2 = pyr_ids[k]
        m_id = meso_ids[k]
        next_ca1 = pyr_ids[(k + 1) % 4][1]

        if k == 0:
            bonds.extend([
                Bond2D(n_id, ca1, order=2),
                Bond2D(ca1, cb1, order=1),
                Bond2D(cb1, cb2, order=2),
                Bond2D(cb2, ca2, order=1),
                Bond2D(ca2, n_id, order=1),
                Bond2D(ca2, m_id, order=2),
                Bond2D(m_id, next_ca1, order=1),
            ])
        elif k == 1:
            bonds.extend([
                Bond2D(n_id, ca1, order=1),
                Bond2D(ca1, cb1, order=2),
                Bond2D(cb1, cb2, order=1),
                Bond2D(cb2, ca2, order=2),
                Bond2D(ca2, n_id, order=1),
                Bond2D(ca2, m_id, order=1),
                Bond2D(m_id, next_ca1, order=2),
            ])
        elif k == 2:
            bonds.extend([
                Bond2D(n_id, ca1, order=1),
                Bond2D(ca1, cb1, order=1),
                Bond2D(cb1, cb2, order=2),
                Bond2D(cb2, ca2, order=1),
                Bond2D(ca2, n_id, order=2),
                Bond2D(ca2, m_id, order=1),
                Bond2D(m_id, next_ca1, order=2),
            ])
        else:
            bonds.extend([
                Bond2D(n_id, ca1, order=1),
                Bond2D(ca1, cb1, order=1),
                Bond2D(cb1, cb2, order=2),
                Bond2D(cb2, ca2, order=1),
                Bond2D(ca2, n_id, order=1),
                Bond2D(ca2, m_id, order=2),
                Bond2D(m_id, next_ca1, order=1),
            ])

    # 可选 meso 位取代基（如 Ph -> TPP）
    meso_sub = str(params.get("meso_substituent") or "").strip()
    if meso_sub:
        sub_dist = 1.15 * bl
        inv_s2 = 1.0 / math.sqrt(2.0)
        for idx_m, (sx, sy) in zip(meso_ids, meso_signs):
            atoms[idx_m].h = 0
            mx, my = atoms[idx_m].x, atoms[idx_m].y
            sid = len(atoms)
            atoms.append(
                _make_ligand_atom(
                    meso_sub,
                    mx + sx * inv_s2 * sub_dist,
                    my + sy * inv_s2 * sub_dist,
                    on_left=(sx < 0),
                )
            )
            bonds.append(Bond2D(idx_m, sid, order=1))

    return Mol2D(atoms=atoms, bonds=bonds, coord_tag="metalloporphyrin")


def build_coord_template(
    template: str,
    params: dict[str, Any] | None = None,
    *,
    bond_length: float = BOND_LEN,
    name: str = "",
    sub: str = "",
) -> Mol2D:
    """按模板名构建确定性立体配位/构象 Mol2D（自动附带 `coord_tag`）。"""
    canon = normalize_coord_template(template)
    if not canon:
        raise ValueError(
            f"未知配位/构象模板 '{template}'，支持: {', '.join(VALID_COORD_TEMPLATES)}"
        )
    p = dict(params) if isinstance(params, dict) else {}
    bl = float(bond_length) if bond_length and bond_length > 0 else BOND_LEN
    if canon == "square_planar":
        mol = _build_square_planar(p, bl)
    elif canon == "octahedral":
        mol = _build_octahedral(p, bl)
    elif canon == "tetrahedral":
        mol = _build_tetrahedral(p, bl)
    elif canon == "trigonal_bipyramid":
        mol = _build_trigonal_bipyramid(p, bl, raw_alias=template)
    elif canon == "chair":
        mol = _build_chair(p, bl)
    elif canon == "metalloporphyrin":
        mol = _build_metalloporphyrin(p, bl)
    else:  # pragma: no cover
        raise ValueError(f"unsupported template: {canon}")
    raw_bchg = str(p.get("bracket_charge") or "").strip()
    if not raw_bchg and p.get("net_charge") not in (None, 0, ""):
        try:
            raw_bchg = format_net_charge(int(p["net_charge"]))
        except (TypeError, ValueError):
            raw_bchg = ""
    if raw_bchg:
        mol.bracket_charge = raw_bchg.replace("-", "\u2212")
    if name:
        mol.name = name
    if sub:
        mol.sub = sub
    return mol
