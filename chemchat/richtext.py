"""统一富文本引擎（ChemDraw CDXML <s> runs：化学式下标、电荷上标、机理/核素/配位记号、ACS 1996 斜体、字符级 CJK 分片）。

纯 Python 标准库实现，零项目内模块导入，供 cdxml.py、reactions.py、scope.py、
cycle.py、mechanism.py 与 style_apply.py 统一复用。
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

FACE_PLAIN = 0
FACE_BOLD = 1
FACE_ITALIC = 2
FACE_UNDERLINE = 4
FACE_SUBSCRIPT = 32
FACE_SUPERSCRIPT = 64
FACE_FORMULA = 96

Run = tuple[str, int]


@dataclass(frozen=True)
class RichTextResult:
    runs: list[Run]
    has_formula: bool = False
    has_italic: bool = False


MECH_SYMBOLS: dict[str, str] = {
    "plus_circle": "\u2295",
    "minus_circle": "\u2296",
    "delta_plus": "\u03b4+",
    "delta_minus": "\u03b4\u2212",
    "radical": "\u2022",
    "ts": "\u2021",
}


def mech_symbol_runs(kind: str, *, base_face: int = FACE_PLAIN) -> list[Run]:
    """返回预留机理符号对应的 CDXML (text, face) runs（仅文本 run，不绘制方括号或虚线键）。"""
    k = (kind or "").strip().lower()
    if k in ("plus_circle", "\u2295", "cation"):
        return [("\u2295", base_face)]
    if k in ("minus_circle", "\u2296", "anion"):
        return [("\u2296", base_face)]
    if k in ("delta_plus", "\u03b4+"):
        return [("\u03b4", base_face), ("+", base_face | FACE_SUPERSCRIPT)]
    if k in ("delta_minus", "\u03b4-", "\u03b4\u2212"):
        return [("\u03b4", base_face), ("\u2212", base_face | FACE_SUPERSCRIPT)]
    if k in ("radical", "\u2022"):
        return [("\u2022", base_face | FACE_BOLD)]
    if k in ("ts", "ddagger", "\u2021"):
        return [("\u2021", base_face | FACE_SUPERSCRIPT)]
    raise ValueError(f"Unknown mechanism symbol kind: {kind!r}")


# 常见非化学式标签前缀（如 Step 1, Scheme 2, Entry 3, Fig. 1）
_LABEL_PHRASE_RE = re.compile(
    r"\b(?:Step|Scheme|Entry|Table|Fig\.?|Figure|Compound|Eq\.?|Reaction)\s+\d+[A-Za-z]?\b",
    re.IGNORECASE,
)

# 机理代号与物理化学记号例外（禁止盲目数字下标，修复 SN₁ 等错误）
_SN_MECH_RE = re.compile(r"^S(?:_?N|\u2099)(?P<suf>1'?|2'?|i|Ar)$")
_SE_MECH_RE = re.compile(r"^S_?E(?P<suf>Ar|1|2)$")
_ELIM_MECH_RE = re.compile(r"^(?:E1(?:cb|cB|')?|E2'?)$")
_PK_PARAM_RE = re.compile(r"^pK(?P<sub>[abw])(?P<num>\d*)$")

# 常见核素白名单（用于 13C / 15N / 2H / 31P / 1H / 18O 上标质量数，避免误伤 3a 等编号）
_KNOWN_ISOTOPES: frozenset[tuple[str, str]] = frozenset({
    ("1", "H"), ("2", "H"), ("3", "H"),
    ("6", "Li"), ("7", "Li"),
    ("10", "B"), ("11", "B"),
    ("13", "C"), ("14", "C"),
    ("15", "N"),
    ("17", "O"), ("18", "O"),
    ("19", "F"),
    ("23", "Na"),
    ("29", "Si"),
    ("31", "P"),
    ("33", "S"),
    ("35", "Cl"), ("37", "Cl"),
    ("77", "Se"),
    ("79", "Br"), ("81", "Br"),
    ("119", "Sn"),
    ("125", "Te"),
    ("195", "Pt"),
})
_ISOTOPE_TOKEN_RE = re.compile(
    r"^(?P<mass>\d{1,3})(?P<elem>[A-Z][a-z]?)(?P<tail>-(?:labeled|labelled|enriched))?$"
)
_HAPTICITY_TOKEN_RE = re.compile(
    r"^(?P<sym>[\u03b7\u03bc\u03ba])(?P<num>\d+)(?P<rest>-[A-Za-z0-9()\[\],]+)?$"
)

# 数量/单位/编号类反例（严禁被误判为化学式）
_NON_FORMULA_TOKEN_RE = re.compile(
    r"^(?:"
    r"[-\u2212]?\d+(?:\.\d+)?\s*(?:°C|℃|°F|K|h|hr|hrs|min|s|ms|d|days?|weeks?|%|mol%|wt%|v/v|w/w|equiv|eq|atm|bar|psi|M|mM|µM|uM|nM|mg|g|kg|µg|ug|mL|L|µL|uL|mmol|mol|nm|ppm|ppb|Hz|MHz)\b"
    r"|\d+(?:\.\d+)?%"
    r"|\d+[A-Za-z]{1,2}"
    r"|\d+(?:[,–-]\d+)*-[A-Za-z].*"
    r"|(?:rt|r\.t\.|reflux|heat|hv|hν|Δ|delta|cat\.|conc\.|dil\.|aq\.|sat\.|anhyd\.|brsm|ee|dr|de|pH)"
    r")$",
    re.IGNORECASE,
)

_UNIT_PHRASE_RE = re.compile(
    r"[-\u2212]?\d+(?:\.\d+)?\s*(?:"
    r"(?:°C|℃|°F|(?i:mol%|wt%)|%)(?![A-Za-z0-9])"
    r"|(?:h|hr|hrs|min|s|mg|g|mL|L|mmol|mol|mM|M|(?i:equiv|eq|atm|bar))\b"
    r")"
)

# 化学式 Token：支持中性分子（含元素/常见有机缩写 + 数字下标，如 CH2Cl2, H2SO4, Et2O, Pd(PPh3)4）
# 以及带电荷离子（如 Fe3+, Cu2+, SO4^2-, NH4+, OH-, BF4-）
_CHEM_ELEMENTS_OR_ABBR = (
    r"(?:He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Sc|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|"
    r"Rb|Sr|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|In|Sn|Sb|Te|Xe|Cs|Ba|La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|Tb|Dy|"
    r"Ho|Er|Tm|Yb|Lu|Hf|Ta|Re|Os|Ir|Pt|Au|Hg|Tl|Pb|Bi|Po|At|Rn|Fr|Ra|Ac|Th|Pa|Np|Pu|"
    r"i-Pr|n-Pr|n-Bu|s-Bu|t-Bu|iPr|nPr|nBu|sBu|tBu|MeCN|Me|Et|Pr|Bu|Ph|Ac|Bn|Ts|Tf|Ms|Piv|Ns|Tr|"
    r"Boc|Fmoc|Cbz|Alloc|TMS|TBS|TBDMS|TIPS|MOM|THP|PMB|Cp|Cy|Mes|IMes|IPr|NHC|TPP|OEP|"
    r"Xantphos|BrettPhos|RuPhos|XPhos|SPhos|BINAP|binap|dtbbpy|terpy|salen|"
    r"acac|bipy|bpy|cod|dba|dppb|dppe|dppf|dppm|dppp|phen|ppy|tpy|dmso|DMSO|dmf|DMF|thf|THF|Ar|"
    r"[BCNOFPSIWKUVYH])"
)
# 支持金属配合物括号内小写配体缩写（如 Ir(ppy)2Cl2, Ru(bpy)3Cl2, [Ir(dfppy)2(dtbbpy)]+）
_PAREN_LOWER_LIGAND = r"\([a-z][a-z0-9]{1,10}\)(?=\d|\)|\]|[A-Z])"
_FORMULA_BODY_RE = re.compile(
    rf"^(?:{_CHEM_ELEMENTS_OR_ABBR}|\(|\)|\[|\])(?:{_PAREN_LOWER_LIGAND}|{_CHEM_ELEMENTS_OR_ABBR}|\d|\(|\)|\[|\]|=)*$"
)
_ION_CHARGE_RE = re.compile(
    r"^(?P<body>.+?)(?:\^(?P<c1>[+-]?\d*[+-])|(?P<c2>\d*[+-]))$"
)
_SINGLE_ELEMENT_RE = re.compile(
    r"^(?:He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Sc|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|"
    r"Rb|Sr|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|In|Sn|Sb|Te|Xe|Cs|Ba|La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|Tb|Dy|"
    r"Ho|Er|Tm|Yb|Lu|Hf|Ta|Re|Os|Ir|Pt|Au|Hg|Tl|Pb|Bi|Po|At|Rn|Fr|Ra|Ac|Th|Pa|Np|Pu|"
    r"[BCNOFPSIWKUVYH])$"
)
_UNICODE_SUB_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁺⁻\u2212", "0123456789+--")
_CJK_RUN_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]+")
_HAS_CJK_IDEOGRAPH_RE = re.compile(r"[\u4e00-\u9fff]")
_FULLWIDTH_PAREN_RE = re.compile(r"[\uff08\uff09]")
_PAREN_INNER_LEAD_SPACE_RE = re.compile(r"\(\s+")
_PAREN_INNER_TRAIL_SPACE_RE = re.compile(r"\s+\)")
_CHEM_CJK_PREFIX_CHARS = "一二三四五六七八九十双单多聚对邻间正异叔仲顺反"
_CJK_BEFORE_OPEN_PAREN_RE = re.compile(rf"([\u4e00-\u9fff])(?<![{_CHEM_CJK_PREFIX_CHARS}])\(")
_CJK_NUM_BEFORE_OPEN_PAREN_RE = re.compile(r"([\u4e00-\u9fff]\s*\d+)\(")
_SUBSCRIPT_DIGIT_RE = re.compile(r"(?<=[A-Za-z)\]])(\d+)")

_CATALYST_SLASH_RE = re.compile(
    r"(?i)\b(?:Pd|Pt|Rh|Ru|Ni|Cu|Au|Ag|Fe|Co|Ir)/(?:C|SiO2|Al2O3|BaSO4|CaCO3|TiO2)\b"
)

# 排版真减号规范化正则（温度 -78 °C、独立计量减号 - Br- / - H+ / -H+）
_NEG_TEMP_RE = re.compile(r"(?<![A-Za-z0-9])-(\d+(?:\.\d+)?\s*(?:°C|℃|°F))")
_STOICH_MINUS_SPACE_RE = re.compile(
    r"(^|[\s,;(])-(?=\s+(?:\d+\s+)?[A-Za-z\u0370-\u03ff])"
)
_STOICH_MINUS_ION_RE = re.compile(
    r"(^|[\s,;(])-(?=(?:[A-Z][a-z]?\d*[+-])(?![A-Za-z0-9]))"
)

# ACS 1996 斜体构型、立体前缀、词组与杂原子位次正则
_CIP_PAREN_RE = re.compile(
    r"(?<![A-Za-z0-9])\((?P<inner>(?:\d*[RSEZ])(?:,\s*\d*[RSEZ])*)\)(?=(?:-|\s|$|[,;.)\]\"'\u201d\u2019]))"
)
_STEREO_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?P<prefix>cis|trans|sec|tert|meso|rac|syn|anti|exo|endo|erythro|threo|fac|mer)(?=-(?:[A-Za-z0-9(\[\u4e00-\u9fff]))",
    re.IGNORECASE,
)
_OMP_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?P<prefix>[omp])(?=-(?:[A-Za-z0-9(\[\u4e00-\u9fff]))"
)
_ALKYL_ISOMER_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?P<prefix>[nsti])(?=-(?:Bu|Pr|Pen|Hex|Hept|Oct|Non|Dec|"
    r"butyl|propyl|pentyl|hexyl|heptyl|octyl|hexane|heptane|octane|pentane|butane|propanol|butanol|amyl))"
)
_HV_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(?P<stoich>\d+)?h[v\u03bd](?![A-Za-z0-9])", re.IGNORECASE)
_HV_OR_NU_RE = re.compile(r"(?<![A-Za-z0-9])h\u03bd(?![A-Za-z0-9])|\u03bd")
_IN_SITU_RE = re.compile(r"(?<![A-Za-z])in\s+situ(?![A-Za-z])", re.IGNORECASE)
_VIA_WORD_RE = re.compile(r"(?<![A-Za-z])via(?![A-Za-z])")
_EE_DR_WORD_RE = re.compile(r"(?<![A-Za-z0-9])(?:ee|dr)(?![A-Za-z0-9])")
# 杂原子位次：N-/O- 沿用原有宽松规则并支持中文取代基；S-/P-/C- 要求连字符后为完整取代基词、中文或配位/多原子化学式（排除 C-H / C-Br / C-Cl / C-Me 等键记号）
_HETERO_NO_LOCANT_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?P<loc>[NO](?:['\u2019])?(?:,[NO](?:['\u2019])?)*)(?=-(?:[A-Za-z]{2,}|\d|[(\[\u4e00-\u9fff]))"
    r"|(?<=-)(?P<loc2>[NO](?:['\u2019])?(?:,[NO](?:['\u2019])?)*)(?=-(?:[a-z]{2,}|\d|[(\[\u4e00-\u9fff]))"
)
_HETERO_SPC_LOCANT_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?P<loc>[SPC](?:['\u2019])?(?:,[SPC](?:['\u2019])?)*)(?=-(?:[a-z]{2,}|[A-Z][a-z]{2,}|[A-Z][a-z]?(?:[A-Z][a-z]?|\(|\)|\[|\])*\d|\d|[(\[\u4e00-\u9fff]))"
    r"|(?<=-)(?P<loc2>[SPC](?:['\u2019])?(?:,[SPC](?:['\u2019])?)*)(?=-(?:[a-z]{2,}|\d|[(\[\u4e00-\u9fff]))"
)
_INDICATED_H_LOCANT_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?P<hloc>H)(?=-(?:[a-z]{2,}|[A-Z][a-z]{2,}|[\u4e00-\u9fff]))"
)
_FORMULA_STEREO_LOCANT_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?P<stereo>(?i:cis|trans|fac|mer|sec|tert|meso|rac|syn|anti|exo|endo|erythro|threo))"
    r"|(?P<omp>[omp])"
    r"|(?P<no>[NO](?:['\u2019])?(?:,[NO](?:['\u2019])?)*)"
    r"|(?P<sp>[SP](?:['\u2019])?(?:,[SP](?:['\u2019])?)*)"
    r"|(?P<cm>C)(?=(?:-(?:Pd|Pt|Rh|Ru|Ir|Os|Ni|Cu|Fe|Co|Au|Ag|Cr|Mo|W|Mn|Re|Ti|Zr|Hf|V|Zn)))"
    r")-(?P<rest>.+)$"
)


_OPEN_PAREN_BEFORE_CJK_RE = re.compile(
    rf"(?<=[^\s(\[{_CHEM_CJK_PREFIX_CHARS}])\((?=[\u4e00-\u9fff])"
)
_OPEN_PAREN_BEFORE_PROSE_RE = re.compile(r"(?<=[A-Za-z0-9\]\u207b\u207a\u2212-])\((?=[A-Za-z]{2,}\s+[A-Za-z])")
_MIXED_CJK_SUBTOKEN_RE = re.compile(
    r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]+-?|[^\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]+"
)


def normalize_parentheses(text: str) -> str:
    """将全角圆括号 （ / ） 规范化为紧凑半角 ( / )，清理括号内多余空格，并在紧邻 CJK/说明括号前补单个空格（不破坏化学式内括号）。"""
    if not text:
        return text
    has_fw = bool(_FULLWIDTH_PAREN_RE.search(text))
    needs_cjk_paren_sep = bool(_OPEN_PAREN_BEFORE_CJK_RE.search(text) or _OPEN_PAREN_BEFORE_PROSE_RE.search(text))
    if not has_fw and not needs_cjk_paren_sep and "( " not in text and " )" not in text:
        return text
    out = text.replace("\uff08", "(").replace("\uff09", ")")
    out = _PAREN_INNER_LEAD_SPACE_RE.sub("(", out)
    out = _PAREN_INNER_TRAIL_SPACE_RE.sub(")", out)
    if has_fw:
        out = _CJK_BEFORE_OPEN_PAREN_RE.sub(r"\1 (", out)
        out = _CJK_NUM_BEFORE_OPEN_PAREN_RE.sub(r"\1 (", out)
    out = _OPEN_PAREN_BEFORE_CJK_RE.sub(" (", out)
    out = _OPEN_PAREN_BEFORE_PROSE_RE.sub(" (", out)
    out = re.sub(r" {2,}\(", " (", out)
    return out


def normalize_typographic_minus(text: str) -> str:
    """将温度负号（-78 °C）与独立计量减号（- Br- / - H+ / -H+）安全规范为排版真减号 − (U+2212)。

    严格保护连字符化学名（如 2-bromobutane, tert-Bu, N-methyl, Ar-Br）。
    """
    if not text or "-" not in text:
        return text
    out = _NEG_TEMP_RE.sub("\u2212\\1", text)
    out = _STOICH_MINUS_SPACE_RE.sub("\\1\u2212", out)
    out = _STOICH_MINUS_ION_RE.sub("\\1\u2212", out)
    return out


def _is_wrapped_in_matching_parens(s: str) -> bool:
    """仅当首尾括号成对包裹整个字符串时返回 True（如 '(ClCH2CH2COCl)' 返回 True，'(CH3)3COK' 返回 False）。"""
    if len(s) < 2 or s[0] != "(" or s[-1] != ")":
        return False
    depth = 0
    for idx, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and idx < len(s) - 1:
                return False
            if depth < 0:
                return False
    return depth == 0


def formula_body_to_runs(body: str, *, base_face: int = FACE_PLAIN) -> list[Run]:
    """将合法化学式拆分为显式下标 run（下标数字使用 base_face | FACE_SUBSCRIPT）。"""
    runs: list[Run] = []
    pos = 0
    for m in _SUBSCRIPT_DIGIT_RE.finditer(body):
        s, e = m.span()
        if s > pos:
            runs.append((body[pos:s], base_face))
        runs.append((m.group(1), base_face | FACE_SUBSCRIPT))
        pos = e
    if pos < len(body):
        runs.append((body[pos:], base_face))
    return runs or [(body, base_face)]


def _parse_special_chem_token(
    token: str,
    *,
    base_face: int = FACE_PLAIN,
    italics: bool = True,
) -> tuple[list[Run], bool] | None:
    """解析机理代号、核素同位素、配位哈普托数/桥联记号与 pKa，返回 (runs, used_italic) 或 None。"""
    if not token:
        return None
    norm = token.translate(_UNICODE_SUB_TRANS)

    # 1. 消除机理 E1 / E2 / E1cb：严禁下标
    if _ELIM_MECH_RE.fullmatch(norm):
        return None

    # 2. 亲核取代 SN1 / SN2 / S_N1 / S_N2 / Sₙ1 / SNAr / SNi
    m_sn = _SN_MECH_RE.fullmatch(norm)
    if m_sn:
        return (
            [("S", base_face), ("N", base_face | FACE_SUBSCRIPT), (m_sn.group("suf"), base_face)],
            False,
        )

    # 3. 亲电取代 SEAr / S_EAr / SE1 / SE2
    m_se = _SE_MECH_RE.fullmatch(norm)
    if m_se:
        return (
            [("S", base_face), ("E", base_face | FACE_SUBSCRIPT), (m_se.group("suf"), base_face)],
            False,
        )

    # 4. pKa / pKb / pKw
    m_pk = _PK_PARAM_RE.fullmatch(norm)
    if m_pk:
        sub_txt = m_pk.group("sub") + m_pk.group("num")
        if italics:
            return (
                [("p", base_face), ("K", base_face | FACE_ITALIC), (sub_txt, base_face | FACE_SUBSCRIPT)],
                True,
            )
        return ([("pK", base_face), (sub_txt, base_face | FACE_SUBSCRIPT)], False)

    # 5. 核素同位素（13C, 15N, 2H, 31P, 1H, 18O 等；排除 1H-indole 等指示氢）
    m_iso = _ISOTOPE_TOKEN_RE.fullmatch(token)
    if m_iso:
        mass = m_iso.group("mass")
        elem = m_iso.group("elem")
        tail = m_iso.group("tail") or ""
        if (mass, elem) in _KNOWN_ISOTOPES:
            out: list[Run] = [(mass, base_face | FACE_SUPERSCRIPT), (elem, base_face)]
            if tail:
                out.append((tail, base_face))
            return out, False

    # 6. 哈普托数/齿合度/桥联记号（η5 / η5-Cp / μ2 / μ2-O / κ2）
    m_hap = _HAPTICITY_TOKEN_RE.fullmatch(norm)
    if m_hap:
        sym = m_hap.group("sym")
        num = m_hap.group("num")
        rest = m_hap.group("rest") or ""
        num_face = base_face | (FACE_SUBSCRIPT if sym == "\u03bc" else FACE_SUPERSCRIPT)
        out_h: list[Run] = [(sym, base_face), (num, num_face)]
        if rest:
            lig = rest[1:]
            if lig and any(ch.isdigit() for ch in lig) and _FORMULA_BODY_RE.match(lig):
                out_h.append(("-", base_face))
                out_h.extend(formula_body_to_runs(lig, base_face=base_face))
            else:
                out_h.append((rest, base_face))
        return out_h, False

    return None


def _split_prefixed_formula_token(
    token: str,
    *,
    base_face: int = FACE_PLAIN,
    formula_mode: str = "explicit",
    italics: bool = True,
) -> list[Run] | None:
    """解析带立体/位次前缀的化学式或配合物（如 trans-PdCl2(PPh3)2、cis-PtCl2(NH3)2、N-CH3）。"""
    m = _FORMULA_STEREO_LOCANT_PREFIX_RE.match(token)
    if not m:
        return None
    rest = m.group("rest")
    rest_runs = split_formula_token(
        rest,
        base_face=base_face,
        formula_mode=formula_mode,
        italics=italics,
    )
    if rest_runs is None:
        return None
    it_face = (base_face | FACE_ITALIC) if italics else base_face
    prefix_runs: list[Run] = []
    if m.group("stereo") is not None or m.group("omp") is not None or m.group("cm") is not None:
        pref = m.group("stereo") or m.group("omp") or m.group("cm") or ""
        prefix_runs.append((pref, it_face))
    else:
        loc = m.group("no") or m.group("sp") or ""
        pos = 0
        for lm in re.finditer(r"[NOSP]", loc):
            s, e = lm.span()
            if s > pos:
                prefix_runs.append((loc[pos:s], base_face))
            prefix_runs.append((lm.group(0), it_face))
            pos = e
        if pos < len(loc):
            prefix_runs.append((loc[pos:], base_face))
    prefix_runs.append(("-", base_face))
    prefix_runs.extend(rest_runs)
    return prefix_runs


def split_formula_token(
    token: str,
    *,
    base_face: int = FACE_PLAIN,
    formula_mode: str = "explicit",
    italics: bool = True,
) -> list[Run] | None:
    """若 token 为合法化学式、离子、机理代号（SN1/SN2/SEAr）或核素/配位记号，返回 [(text, face), ...]；否则返回 None。

    formula_mode:
      - "explicit": 显式下标（face=32）与上标（face=64），供 style_apply.py 使用；
      - "formula": 化学式整体使用 face=96（FACE_FORMULA），电荷仍用 face=64，供 reactions.py 条件文本使用。
    """
    if not token:
        return None
    norm_tok = token.translate(_UNICODE_SUB_TRANS)
    if _ELIM_MECH_RE.fullmatch(norm_tok):
        return None
    special = _parse_special_chem_token(token, base_face=base_face, italics=italics)
    if special is not None:
        return special[0]
    if _NON_FORMULA_TOKEN_RE.match(token):
        return None
    if norm_tok == "e-":
        return [("e", base_face), ("\u2212", base_face | FACE_SUPERSCRIPT)]
    if not any(ch.isalpha() for ch in norm_tok):
        return None
    if norm_tok.count("(") != norm_tok.count(")") or norm_tok.count("[") != norm_tok.count("]"):
        return None
    if "\u2022" in norm_tok and norm_tok.count("\u2022") == 1:
        rad_before, rad_after = norm_tok.split("\u2022", 1)
        if not rad_before and rad_after:
            if any(ch.isdigit() for ch in rad_after) and _FORMULA_BODY_RE.match(rad_after):
                body_r = (
                    [(rad_after, base_face | FACE_FORMULA)]
                    if formula_mode == "formula"
                    else formula_body_to_runs(rad_after, base_face=base_face)
                )
                return [("\u2022", base_face | FACE_BOLD)] + body_r
        elif rad_before and any(ch.isalpha() for ch in rad_before) and _FORMULA_BODY_RE.match(rad_before):
            has_rad_chg = bool(rad_after and re.fullmatch(r"\d*[+-]", rad_after))
            if any(ch.isdigit() for ch in rad_before) and (not rad_after or has_rad_chg):
                body_r = (
                    [(rad_before, base_face | FACE_FORMULA)]
                    if formula_mode == "formula"
                    else formula_body_to_runs(rad_before, base_face=base_face)
                )
                out_r = body_r + [("\u2022", base_face | FACE_BOLD)]
                if has_rad_chg:
                    out_r.append((rad_after.replace("-", "\u2212"), base_face | FACE_SUPERSCRIPT))
                return out_r
    if not any(ch.isdigit() for ch in norm_tok) and not (norm_tok.endswith("+") or norm_tok.endswith("-")):
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", norm_tok):
        return None

    m_ion = _ION_CHARGE_RE.match(norm_tok)
    if m_ion:
        body = m_ion.group("body")
        c1 = m_ion.group("c1")
        c2 = m_ion.group("c2")
        charge = c1 or c2 or ""
        # 多原子无 ^ 离子（如 NH4+, BF4-, PF6-, NO3-）：末尾数字是原子下标，仅 +/- 为电荷上标；
        # 单元素阳/阴离子（Fe3+, Cu2+, O2-）或配位括号尾（[Ru(bpy)3]2+）保留数字电荷。
        if c2 and len(c2) > 1 and not (
            _SINGLE_ELEMENT_RE.fullmatch(body) or body.endswith("]") or body.endswith(")")
        ):
            body = body + c2[:-1]
            charge = c2[-1]
        if body and charge and _FORMULA_BODY_RE.match(body):
            if any(ch.isalpha() for ch in body):
                typ_charge = charge.replace("-", "\u2212")
                if formula_mode == "formula":
                    return [(body, base_face | FACE_FORMULA), (typ_charge, base_face | FACE_SUPERSCRIPT)]
                return formula_body_to_runs(body, base_face=base_face) + [
                    (typ_charge, base_face | FACE_SUPERSCRIPT)
                ]
        return _split_prefixed_formula_token(
            token, base_face=base_face, formula_mode=formula_mode, italics=italics
        )

    if any(ch.isdigit() for ch in norm_tok) and _FORMULA_BODY_RE.match(norm_tok):
        if formula_mode == "formula":
            return [(norm_tok, base_face | FACE_FORMULA)]
        return formula_body_to_runs(norm_tok, base_face=base_face)
    return _split_prefixed_formula_token(
        token, base_face=base_face, formula_mode=formula_mode, italics=italics
    )


def _strip_token_punct(tok: str, s: int, e: int) -> tuple[str, str, str, int, int]:
    lead_punct = ""
    trail_punct = ""
    core = tok
    core_s, core_e = s, e
    while core and core[0] in "\"'\u201c\u2018":
        lead_punct += core[0]
        core = core[1:]
        core_s += 1
    # 剥离前置排版减号（如 −H+, −Br-, −H2O）以便内部离子/化学式正常识别
    if len(core) > 1 and core[0] == "\u2212" and core[1].isupper():
        lead_punct += core[0]
        core = core[1:]
        core_s += 1
    while core and core[-1] in ".,;:!?\"'\u201d\u2019":
        trail_punct = core[-1] + trail_punct
        core = core[:-1]
        core_e -= 1
    while core and core[0] in "([" and core.count(core[0]) > core.count(")" if core[0] == "(" else "]"):
        lead_punct += core[0]
        core = core[1:]
        core_s += 1
    while core and core[-1] in ")]" and core.count(core[-1]) > core.count("(" if core[-1] == ")" else "["):
        trail_punct = core[-1] + trail_punct
        core = core[:-1]
        core_e -= 1
    if _is_wrapped_in_matching_parens(core):
        lead_punct += "("
        trail_punct = ")" + trail_punct
        core = core[1:-1]
        core_s += 1
        core_e -= 1
    return lead_punct, core, trail_punct, core_s, core_e


def _is_mixed_formula_slash_token(core: str) -> bool:
    """在 formula_mode='formula' 下判断 'H2O/AcOH' 这类混合溶剂是否可整体作为单个 face=96 化学式 run。"""
    if "/" not in core or _CATALYST_SLASH_RE.search(core) or re.search(r"\d/\d", core):
        return False
    parts = core.split("/")
    if len(parts) < 2 or any(not p for p in parts):
        return False
    has_num_formula = False
    for p in parts:
        if _NON_FORMULA_TOKEN_RE.match(p) or _ION_CHARGE_RE.match(p) or _SN_MECH_RE.fullmatch(p) or _ELIM_MECH_RE.fullmatch(p):
            return False
        if p.count("(") != p.count(")") or p.count("[") != p.count("]"):
            return False
        if not _FORMULA_BODY_RE.match(p):
            return False
        if any(ch.isdigit() for ch in p):
            has_num_formula = True
    return has_num_formula


def _tokenize_formula_tagged(
    text: str,
    *,
    base_face: int = FACE_PLAIN,
    formula_mode: str = "explicit",
    italics: bool = True,
) -> tuple[list[tuple[str, int, bool]], bool]:
    """将文本按化学式/普通文本切分为 [(segment, face, is_formula_run), ...]，返回 (runs, has_formula)。"""
    if not text:
        return [], False

    protected_spans = [m.span() for m in _LABEL_PHRASE_RE.finditer(text)]
    unit_spans = [m.span() for m in _UNIT_PHRASE_RE.finditer(text)]

    def _in_protected(start: int, end: int) -> bool:
        return any(start < pe and end > ps for ps, pe in protected_spans)

    def _in_unit(start: int, end: int) -> bool:
        return any(start < ue and end > us for us, ue in unit_spans)

    sub_token_re = re.compile(r"[^\s,;，；/·]+")
    outer_re = re.compile(r"[^\s,;，；·]+") if formula_mode == "formula" else sub_token_re

    segments: list[tuple[str, int, bool]] = []
    pos = 0
    has_formula = False

    def _emit_atomic_token(tok: str, tok_s: int, tok_e: int) -> None:
        nonlocal has_formula
        if _CJK_RUN_RE.search(tok) and re.search(r"[A-Za-z0-9]", tok):
            for cm in _MIXED_CJK_SUBTOKEN_RE.finditer(tok):
                part = cm.group(0)
                ps, pe = tok_s + cm.start(), tok_s + cm.end()
                if _CJK_RUN_RE.search(part):
                    segments.append((part, base_face, False))
                    continue
                # 若非 CJK 子段紧邻后续中文且以连字符结尾（如 N-甲基、O-甲基、1H-吲哚、2H-吡喃、N,N-二甲基、cis-二氯），
                # 属于位次/立体化学前缀而非独立化学式/核素/阴离子（含括号的配合物如 [Ir(ppy)2Cl2]- 除外）
                if pe < tok_e and part.endswith("-") and not any(ch in part for ch in "()[]"):
                    segments.append((part, base_face, False))
                    continue
                lp, cr, tp, cs, ce = _strip_token_punct(part, ps, pe)
                parsed_p = None
                if cr and not _in_protected(cs, ce) and not _in_unit(cs, ce):
                    parsed_p = split_formula_token(
                        cr, base_face=base_face, formula_mode=formula_mode, italics=italics
                    )
                if parsed_p is not None:
                    has_formula = True
                    if lp:
                        segments.append((lp, base_face, False))
                    for p_txt, p_face in parsed_p:
                        segments.append((p_txt, p_face, True))
                    if tp:
                        segments.append((tp, base_face, False))
                else:
                    segments.append((part, base_face, False))
            return
        lead_punct, core, trail_punct, core_s, core_e = _strip_token_punct(tok, tok_s, tok_e)
        parsed = None
        if core and not _in_protected(core_s, core_e) and not _in_unit(core_s, core_e):
            parsed = split_formula_token(
                core, base_face=base_face, formula_mode=formula_mode, italics=italics
            )
        if parsed is not None:
            has_formula = True
            if lead_punct:
                segments.append((lead_punct, base_face, False))
            for p_txt, p_face in parsed:
                segments.append((p_txt, p_face, True))
            if trail_punct:
                segments.append((trail_punct, base_face, False))
        else:
            segments.append((tok, base_face, False))

    def _process_subspan(sub_text: str, offset: int) -> None:
        sub_pos = 0
        for sm in sub_token_re.finditer(sub_text):
            ss, se = sm.span()
            if ss > sub_pos:
                segments.append((sub_text[sub_pos:ss], base_face, False))
            _emit_atomic_token(sm.group(0), offset + ss, offset + se)
            sub_pos = se
        if sub_pos < len(sub_text):
            segments.append((sub_text[sub_pos:], base_face, False))

    for m in outer_re.finditer(text):
        s, e = m.span()
        if s > pos:
            segments.append((text[pos:s], base_face, False))
        tok = m.group(0)
        if formula_mode == "formula" and "/" in tok:
            lead_punct, core, trail_punct, core_s, core_e = _strip_token_punct(tok, s, e)
            if (
                core
                and not _in_protected(core_s, core_e)
                and not _in_unit(core_s, core_e)
                and _is_mixed_formula_slash_token(core)
            ):
                has_formula = True
                if lead_punct:
                    segments.append((lead_punct, base_face, False))
                segments.append((core, base_face | FACE_FORMULA, True))
                if trail_punct:
                    segments.append((trail_punct, base_face, False))
            else:
                _process_subspan(tok, s)
        else:
            _emit_atomic_token(tok, s, e)
        pos = e

    if pos < len(text):
        segments.append((text[pos:], base_face, False))

    return segments, has_formula


def tokenize_formula(
    text: str,
    *,
    base_face: int = FACE_PLAIN,
    formula_mode: str = "explicit",
) -> list[Run] | None:
    """将文本按化学式/普通文本切分为 [(segment, face), ...]。无化学式命中返回 None。"""
    if not text:
        return None
    segments, has_formula = _tokenize_formula_tagged(
        text, base_face=base_face, formula_mode=formula_mode
    )
    if not has_formula:
        return None

    merged: list[Run] = []
    for seg_txt, face, _ in segments:
        if not seg_txt:
            continue
        if merged and merged[-1][1] == face and face == base_face:
            merged[-1] = (merged[-1][0] + seg_txt, base_face)
        else:
            merged.append((seg_txt, face))
    return merged


def _collect_italic_spans(text: str) -> list[tuple[int, int]]:
    """收集非重叠的 ACS 1996 构型、立体前缀、词组与杂原子位次斜体区间。"""
    protected = [m.span() for m in _LABEL_PHRASE_RE.finditer(text)]

    def _is_protected(s: int, e: int) -> bool:
        return any(s < pe and e > ps for ps, pe in protected)

    raw_spans: list[tuple[int, int]] = []

    for m in _CIP_PAREN_RE.finditer(text):
        if _is_protected(*m.span()):
            continue
        inner_s = m.start("inner")
        inner = m.group("inner")
        for lm in re.finditer(r"[RSEZ]", inner):
            raw_spans.append((inner_s + lm.start(), inner_s + lm.end()))

    for m in _STEREO_PREFIX_RE.finditer(text):
        s, e = m.span("prefix")
        if not _is_protected(s, e):
            raw_spans.append((s, e))

    for m in _OMP_PREFIX_RE.finditer(text):
        s, e = m.span("prefix")
        if not _is_protected(s, e):
            raw_spans.append((s, e))

    for m in _ALKYL_ISOMER_PREFIX_RE.finditer(text):
        s, e = m.span("prefix")
        if not _is_protected(s, e):
            raw_spans.append((s, e))

    for m in _IN_SITU_RE.finditer(text):
        s, e = m.span()
        if not _is_protected(s, e):
            raw_spans.append((s, e))

    for m in _VIA_WORD_RE.finditer(text):
        s, e = m.span()
        if not _is_protected(s, e):
            raw_spans.append((s, e))

    for m in _EE_DR_WORD_RE.finditer(text):
        s, e = m.span()
        if not _is_protected(s, e):
            raw_spans.append((s, e))

    for m in _HETERO_NO_LOCANT_RE.finditer(text):
        if _is_protected(*m.span()):
            continue
        grp = "loc" if m.group("loc") is not None else "loc2"
        loc_s = m.start(grp)
        loc = m.group(grp)
        for lm in re.finditer(r"[NO]", loc):
            raw_spans.append((loc_s + lm.start(), loc_s + lm.end()))

    for m in _HETERO_SPC_LOCANT_RE.finditer(text):
        if _is_protected(*m.span()):
            continue
        grp = "loc" if m.group("loc") is not None else "loc2"
        loc_s = m.start(grp)
        loc = m.group(grp)
        for lm in re.finditer(r"[SPC]", loc):
            raw_spans.append((loc_s + lm.start(), loc_s + lm.end()))

    for m in _INDICATED_H_LOCANT_RE.finditer(text):
        s, e = m.span("hloc")
        if not _is_protected(s, e):
            raw_spans.append((s, e))

    if not raw_spans:
        return []

    raw_spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in raw_spans:
        if s >= e:
            continue
        if not merged or s >= merged[-1][1]:
            merged.append((s, e))
        # 若有重叠则跳过后者，保持严格不重叠
    return merged


def italicize_descriptors(text: str, *, base_face: int = FACE_PLAIN) -> list[Run] | None:
    """将 ACS 1996 构型与位次前缀转为斜体（base_face | FACE_ITALIC）；无命中返回 None。"""
    if not text:
        return None
    spans = _collect_italic_spans(text)
    if not spans:
        return None

    italic_face = base_face | FACE_ITALIC
    runs: list[Run] = []
    pos = 0
    for s, e in spans:
        if s > pos:
            runs.append((text[pos:s], base_face))
        runs.append((text[s:e], italic_face))
        pos = e
    if pos < len(text):
        runs.append((text[pos:], base_face))
    return runs


def _format_hv_runs(text: str, base_face: int) -> tuple[list[Run], bool]:
    """将独立光解条件 hv / Hv / HV / hν（含可选前置化学计量数字如 2hv）规范化为统一斜体 hν（序列化时整体绑定 Times New Roman 斜体）。"""
    if not text or not _HV_TOKEN_RE.search(text):
        return [(text, base_face)], False
    out: list[Run] = []
    pos = 0
    italic_face = base_face | FACE_ITALIC
    for m in _HV_TOKEN_RE.finditer(text):
        s, e = m.span()
        if s > pos:
            out.append((text[pos:s], base_face))
        stoich = m.group("stoich") or ""
        if stoich:
            out.append((stoich, base_face))
        out.append(("h\u03bd", italic_face))
        pos = e
    if pos < len(text):
        out.append((text[pos:], base_face))
    return out, True


def _merge_adjacent_runs(runs: list[Run]) -> list[Run]:
    merged: list[Run] = []
    for txt, face in runs:
        if not txt:
            continue
        if merged and merged[-1][1] == face:
            merged[-1] = (merged[-1][0] + txt, face)
        else:
            merged.append((txt, face))
    return merged


def rich_runs_detailed(
    text: str,
    base_face: int = FACE_PLAIN,
    *,
    formulas: bool = True,
    italics: bool = True,
    formula_mode: str = "explicit",
    debold_cjk: bool = True,
) -> RichTextResult:
    """统一富文本拆分入口，返回 RichTextResult(runs, has_formula, has_italic)。"""
    if not text:
        return RichTextResult(runs=[], has_formula=False, has_italic=False)

    work_text = normalize_typographic_minus(normalize_parentheses(text))
    eff_base_face = (
        (base_face & ~FACE_BOLD)
        if (debold_cjk and (base_face & FACE_BOLD) and _HAS_CJK_IDEOGRAPH_RE.search(work_text))
        else base_face
    )
    has_formula = False
    has_italic = False

    if formulas:
        raw_tagged, has_formula = _tokenize_formula_tagged(
            work_text,
            base_face=eff_base_face,
            formula_mode=formula_mode,
            italics=italics,
        )
        if not has_formula:
            tagged = [(work_text, eff_base_face, False)]
        else:
            tagged: list[tuple[str, int, bool]] = []
            for seg_txt, seg_face, is_f in raw_tagged:
                if not seg_txt:
                    continue
                if is_f and (seg_face & FACE_ITALIC) and not (eff_base_face & FACE_ITALIC):
                    has_italic = True
                if (
                    tagged
                    and not is_f
                    and not tagged[-1][2]
                    and seg_face == eff_base_face
                    and tagged[-1][1] == eff_base_face
                ):
                    tagged[-1] = (tagged[-1][0] + seg_txt, eff_base_face, False)
                else:
                    tagged.append((seg_txt, seg_face, is_f))
    else:
        tagged = [(work_text, eff_base_face, False)]

    final_runs: list[Run] = []
    for seg_txt, seg_face, is_formula_run in tagged:
        if not seg_txt:
            continue
        if not is_formula_run and seg_face == eff_base_face:
            if italics:
                it_runs = italicize_descriptors(seg_txt, base_face=eff_base_face)
                if it_runs is not None:
                    has_italic = True
                    for rt, rf in it_runs:
                        if rf == eff_base_face:
                            hv_runs, did_hv = _format_hv_runs(rt, rf)
                            if did_hv:
                                has_italic = True
                            final_runs.extend(hv_runs)
                        else:
                            final_runs.append((rt, rf))
                    continue
            hv_runs, did_hv = _format_hv_runs(seg_txt, seg_face)
            if did_hv:
                has_italic = True
                final_runs.extend(hv_runs)
                continue
        final_runs.append((seg_txt, seg_face))

    merged = _merge_adjacent_runs(final_runs)
    return RichTextResult(runs=merged, has_formula=has_formula, has_italic=has_italic)


def rich_runs(
    text: str,
    base_face: int = FACE_PLAIN,
    *,
    formulas: bool = True,
    italics: bool = True,
    formula_mode: str = "explicit",
    debold_cjk: bool = True,
) -> list[Run] | None:
    """若文本包含化学式上下标、ACS 斜体构型、括号/减号规范化或 CJK 清晰去粗，返回 merged runs；否则返回 None。"""
    res = rich_runs_detailed(
        text,
        base_face=base_face,
        formulas=formulas,
        italics=italics,
        formula_mode=formula_mode,
        debold_cjk=debold_cjk,
    )
    if not (res.has_formula or res.has_italic):
        if res.runs and (
            "".join(t for t, _ in res.runs) != text
            or any(f != base_face for _, f in res.runs)
        ):
            return res.runs
        return None
    return res.runs


def _coalesce_adjacent_hv(runs: list[Run]) -> list[Run]:
    """将跨 run 相邻的 ('...h', f1) + ('ν...', f2) 合并，确保旧文档 h + ν 也能统一为 Times New Roman 斜体。"""
    out: list[Run] = []
    i = 0
    n = len(runs)
    while i < n:
        txt, face = runs[i]
        if not txt:
            i += 1
            continue
        if (
            i + 1 < n
            and txt.endswith("h")
            and (len(txt) == 1 or not txt[-2].isalnum())
            and runs[i + 1][0].startswith("\u03bd")
            and (len(runs[i + 1][0]) == 1 or not runs[i + 1][0][1].isalnum())
            and (face & ~FACE_ITALIC) == (runs[i + 1][1] & ~FACE_ITALIC)
        ):
            prefix = txt[:-1]
            suffix = runs[i + 1][0][1:]
            if prefix:
                out.append((prefix, face))
            out.append(("h\u03bd", face | runs[i + 1][1] | FACE_ITALIC))
            if suffix:
                out.append((suffix, runs[i + 1][1]))
            i += 2
            continue
        out.append((txt, face))
        i += 1
    return out


def _expand_greek_nu_runs(
    runs: list[Run],
    font_id: int | str,
    greek_font_id: int | str | None,
    cjk_font_id: int | str | None = None,
    *,
    debold_cjk: bool = True,
) -> list[tuple[str, int, int | str]]:
    """脚本级字体分片：
      1. `hν` 词元（含相邻 run 拼接）整体切至 `greek_font_id`（Times New Roman）斜体；独立 `ν` 同样切至 `greek_font_id` 斜体；
      2. 含中英混排的 run 按字符脚本边界精确切分：仅 CJK 字符及中文标点使用 `cjk_font_id`，拉丁字母、数字、符号与下标严格保留 `font_id`；
      3. `debold_cjk=True` 时，含中文汉字的标题/标注统一去除 `FACE_BOLD`（保留斜体、上下标与自由基点粗体），保证微软雅黑字形清晰不糊笔。
    """
    norm_runs = _coalesce_adjacent_hv(runs) if greek_font_id is not None else runs
    caption_has_cjk = bool(
        debold_cjk
        and cjk_font_id is not None
        and any(_HAS_CJK_IDEOGRAPH_RE.search(t) for t, _ in norm_runs)
    )

    greek_expanded: list[tuple[str, int, int | str]] = []
    for txt, face in norm_runs:
        if not txt:
            continue
        if caption_has_cjk and (face & FACE_BOLD) and txt != "\u2022":
            face = face & ~FACE_BOLD
        if greek_font_id is None or "\u03bd" not in txt:
            greek_expanded.append((txt, face, font_id))
            continue
        pos = 0
        for m in _HV_OR_NU_RE.finditer(txt):
            s, e = m.span()
            if s > pos:
                greek_expanded.append((txt[pos:s], face, font_id))
            greek_expanded.append((m.group(0), face | FACE_ITALIC, greek_font_id))
            pos = e
        if pos < len(txt):
            greek_expanded.append((txt[pos:], face, font_id))

    if cjk_font_id is None:
        return greek_expanded

    out: list[tuple[str, int, int | str]] = []
    for txt, face, eff_font in greek_expanded:
        if eff_font == font_id and _CJK_RUN_RE.search(txt):
            pos = 0
            for m in _CJK_RUN_RE.finditer(txt):
                s, e = m.span()
                if s > pos:
                    out.append((txt[pos:s], face, font_id))
                cjk_face = (face & ~FACE_BOLD) if debold_cjk else face
                out.append((m.group(0), cjk_face, cjk_font_id))
                pos = e
            if pos < len(txt):
                out.append((txt[pos:], face, font_id))
        else:
            out.append((txt, face, eff_font))

    merged: list[tuple[str, int, int | str]] = []
    for txt, face, eff_font in out:
        if not txt:
            continue
        if merged and merged[-1][1] == face and merged[-1][2] == eff_font:
            merged[-1] = (merged[-1][0] + txt, face, eff_font)
        else:
            merged.append((txt, face, eff_font))
    return merged


def runs_to_cdxml(
    runs: list[Run],
    font_id: int | str,
    size: float | str,
    *,
    color: str | None = None,
    greek_font_id: int | str | None = None,
    cjk_font_id: int | str | None = None,
    debold_cjk: bool = True,
) -> str:
    """将 [(text, face), ...] 序列化为 CDXML <s> 标签序列。"""
    color_attr = f' color="{escape(str(color))}"' if color is not None else ""
    parts: list[str] = []
    for txt, face, eff_font in _expand_greek_nu_runs(
        runs, font_id, greek_font_id, cjk_font_id=cjk_font_id, debold_cjk=debold_cjk
    ):
        parts.append(
            f'<s font="{eff_font}" size="{size}" face="{face}"{color_attr}>{escape(txt)}</s>'
        )
    return "".join(parts)


def runs_to_elements(
    parent: ET.Element,
    runs: list[Run],
    font_id: int | str,
    size: float | str,
    *,
    color: str | None = None,
    greek_font_id: int | str | None = None,
    cjk_font_id: int | str | None = None,
    debold_cjk: bool = True,
) -> list[ET.Element]:
    """将 [(text, face), ...] 作为 <s> 子节点写入 ET.Element 父节点。"""
    created: list[ET.Element] = []
    for txt, face, eff_font in _expand_greek_nu_runs(
        runs, font_id, greek_font_id, cjk_font_id=cjk_font_id, debold_cjk=debold_cjk
    ):
        attrs = {
            "font": str(eff_font),
            "size": str(size),
            "face": str(face),
        }
        if color is not None:
            attrs["color"] = str(color)
        el = ET.SubElement(parent, "s", attrs)
        el.text = txt
        created.append(el)
    return created
