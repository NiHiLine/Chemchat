"""统一富文本引擎（ChemDraw CDXML <s> runs：化学式下标、电荷上标、ACS 1996 斜体构型与机理符号）。

纯 Python 标准库实现，零项目内模块导入，供 reactions.py、style_apply.py 与后续机理/标注模块统一复用。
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
    "delta_minus": "\u03b4-",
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
    if k in ("delta_minus", "\u03b4-"):
        return [("\u03b4", base_face), ("-", base_face | FACE_SUPERSCRIPT)]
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

# 数量/单位/编号类反例（严禁被误判为化学式）
_NON_FORMULA_TOKEN_RE = re.compile(
    r"^(?:"
    r"-?\d+(?:\.\d+)?\s*(?:°C|℃|K|h|hr|hrs|min|s|ms|d|days?|weeks?|%|mol%|wt%|v/v|w/w|equiv|eq|atm|bar|psi|M|mM|µM|uM|nM|mg|g|kg|µg|ug|mL|L|µL|uL|mmol|mol|nm|ppm|ppb|Hz|MHz)\b"
    r"|\d+(?:\.\d+)?%"
    r"|\d+[A-Za-z]{1,2}"
    r"|\d+(?:[,–-]\d+)*-[A-Za-z].*"
    r"|(?:rt|r\.t\.|reflux|heat|hv|hν|Δ|delta|cat\.|conc\.|dil\.|aq\.|sat\.|anhyd\.|brsm|ee|dr|de)"
    r")$",
    re.IGNORECASE,
)

_UNIT_PHRASE_RE = re.compile(
    r"-?\d+(?:\.\d+)?\s*(?:(?:°C|℃|mol%|wt%|%)(?![A-Za-z0-9])|(?:h|hr|hrs|min|s|equiv|eq|atm|bar|M|mM|mg|g|mL|L|mmol|mol)\b)",
    re.IGNORECASE,
)

# 化学式 Token：支持中性分子（含元素/常见有机缩写 + 数字下标，如 CH2Cl2, H2SO4, Et2O, Pd(PPh3)4）
# 以及带电荷离子（如 Fe3+, Cu2+, SO4^2-, NH4+, OH-, BF4-）
_CHEM_ELEMENTS_OR_ABBR = (
    r"(?:He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Sc|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Ga|Ge|As|Se|Br|Kr|"
    r"Rb|Sr|Zr|Nb|Mo|Tc|Ru|Rh|Pd|Ag|Cd|In|Sn|Sb|Te|Xe|Cs|Ba|La|Ce|Pr|Nd|Pm|Sm|Eu|Gd|Tb|Dy|"
    r"Ho|Er|Tm|Yb|Lu|Hf|Ta|Re|Os|Ir|Pt|Au|Hg|Tl|Pb|Bi|Po|At|Rn|Fr|Ra|Ac|Th|Pa|Np|Pu|"
    r"i-Pr|n-Pr|n-Bu|s-Bu|t-Bu|iPr|nPr|nBu|sBu|tBu|Me|Et|Pr|Bu|Ph|Ac|Bn|Ts|Tf|Ms|Piv|Ns|Tr|"
    r"Boc|Fmoc|Cbz|Alloc|TMS|TBS|TBDMS|TIPS|MOM|THP|PMB|Cp|Cy|Mes|acac|cod|dba|dppf|bpy|phen|Ar|"
    r"[BCNOFPSIWKUVYH])"
)
_FORMULA_BODY_RE = re.compile(
    rf"^(?:{_CHEM_ELEMENTS_OR_ABBR}|\(|\)|\[|\])(?:{_CHEM_ELEMENTS_OR_ABBR}|\d|\(|\)|\[|\]|=)*$"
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
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+")
_SUBSCRIPT_DIGIT_RE = re.compile(r"(?<=[A-Za-z)\]])(\d+)")

_CATALYST_SLASH_RE = re.compile(
    r"(?i)\b(?:Pd|Pt|Rh|Ru|Ni|Cu|Au|Ag|Fe|Co|Ir)/(?:C|SiO2|Al2O3|BaSO4|CaCO3|TiO2)\b"
)

# ACS 1996 斜体构型与位次正则
_CIP_PAREN_RE = re.compile(
    r"(?<![A-Za-z0-9])\((?P<inner>(?:\d*[RSEZ])(?:,\s*\d*[RSEZ])*)\)(?=(?:-|\s|$|[,;.)\]\"'\u201d\u2019]))"
)
_CIS_TRANS_RE = re.compile(
    r"(?<![A-Za-z])(?P<prefix>cis|trans)(?=-(?:[A-Za-z0-9(]))",
    re.IGNORECASE,
)
_OMP_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?P<prefix>[omp])(?=-(?:[A-Za-z0-9(]))"
)
_HV_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])h[v\u03bd](?![A-Za-z0-9])")
_HETERO_LOCANT_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?P<loc>[NO](?:['\u2019])?(?:,[NO](?:['\u2019])?)*)(?=-(?:[A-Za-z]{2,}|\d|[(\[]))"
    r"|(?<=-)(?P<loc2>[NO](?:['\u2019])?(?:,[NO](?:['\u2019])?)*)(?=-(?:[a-z]{2,}|\d|[(\[]))"
)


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


def split_formula_token(
    token: str,
    *,
    base_face: int = FACE_PLAIN,
    formula_mode: str = "explicit",
) -> list[Run] | None:
    """若 token 为合法化学式或离子，返回 [(text, face), ...]；否则返回 None。

    formula_mode:
      - "explicit": 显式下标（face=32）与上标（face=64），供 style_apply.py 使用；
      - "formula": 化学式整体使用 face=96（FACE_FORMULA），电荷仍用 face=64，供 reactions.py 条件文本使用。
    """
    if not token or _NON_FORMULA_TOKEN_RE.match(token):
        return None
    norm_tok = token.translate(_UNICODE_SUB_TRANS)
    if norm_tok == "e-":
        return [("e", base_face), ("-", base_face | FACE_SUPERSCRIPT)]
    if not any(ch.isalpha() for ch in norm_tok):
        return None
    if norm_tok.count("(") != norm_tok.count(")") or norm_tok.count("[") != norm_tok.count("]"):
        return None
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
                if formula_mode == "formula":
                    return [(body, base_face | FACE_FORMULA), (charge, base_face | FACE_SUPERSCRIPT)]
                return formula_body_to_runs(body, base_face=base_face) + [
                    (charge, base_face | FACE_SUPERSCRIPT)
                ]
        return None

    if any(ch.isdigit() for ch in norm_tok) and _FORMULA_BODY_RE.match(norm_tok):
        if formula_mode == "formula":
            return [(norm_tok, base_face | FACE_FORMULA)]
        return formula_body_to_runs(norm_tok, base_face=base_face)
    return None


def _strip_token_punct(tok: str, s: int, e: int) -> tuple[str, str, str, int, int]:
    lead_punct = ""
    trail_punct = ""
    core = tok
    core_s, core_e = s, e
    while core and core[0] in "\"'\u201c\u2018":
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
        if _NON_FORMULA_TOKEN_RE.match(p) or _ION_CHARGE_RE.match(p):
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

    def _process_subspan(sub_text: str, offset: int) -> None:
        nonlocal has_formula
        sub_pos = 0
        for sm in sub_token_re.finditer(sub_text):
            ss, se = sm.span()
            if ss > sub_pos:
                segments.append((sub_text[sub_pos:ss], base_face, False))
            tok = sm.group(0)
            lead_punct, core, trail_punct, core_s, core_e = _strip_token_punct(
                tok, offset + ss, offset + se
            )
            parsed = None
            if core and not _in_protected(core_s, core_e) and not _in_unit(core_s, core_e):
                parsed = split_formula_token(core, base_face=base_face, formula_mode=formula_mode)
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
            lead_punct, core, trail_punct, core_s, core_e = _strip_token_punct(tok, s, e)
            parsed = None
            if core and not _in_protected(core_s, core_e) and not _in_unit(core_s, core_e):
                parsed = split_formula_token(core, base_face=base_face, formula_mode=formula_mode)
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
    """收集非重叠的 ACS 1996 构型与位次斜体区间。"""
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

    for m in _CIS_TRANS_RE.finditer(text):
        s, e = m.span("prefix")
        if not _is_protected(s, e):
            raw_spans.append((s, e))

    for m in _OMP_PREFIX_RE.finditer(text):
        s, e = m.span("prefix")
        if not _is_protected(s, e):
            raw_spans.append((s, e))

    for m in _HETERO_LOCANT_RE.finditer(text):
        if _is_protected(*m.span()):
            continue
        grp = "loc" if m.group("loc") is not None else "loc2"
        loc_s = m.start(grp)
        loc = m.group(grp)
        for lm in re.finditer(r"[NO]", loc):
            raw_spans.append((loc_s + lm.start(), loc_s + lm.end()))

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
    """将独立光解条件 hv / hν 规范化为斜体 h + 希腊字母 ν。"""
    if not text or not _HV_TOKEN_RE.search(text):
        return [(text, base_face)], False
    out: list[Run] = []
    pos = 0
    italic_face = base_face | FACE_ITALIC
    for m in _HV_TOKEN_RE.finditer(text):
        s, e = m.span()
        if s > pos:
            out.append((text[pos:s], base_face))
        out.append(("h", italic_face))
        out.append(("\u03bd", base_face))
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
) -> RichTextResult:
    """统一富文本拆分入口，返回 RichTextResult(runs, has_formula, has_italic)。"""
    if not text:
        return RichTextResult(runs=[], has_formula=False, has_italic=False)

    has_formula = False
    has_italic = False

    if formulas:
        raw_tagged, has_formula = _tokenize_formula_tagged(
            text, base_face=base_face, formula_mode=formula_mode
        )
        if not has_formula:
            tagged = [(text, base_face, False)]
        else:
            tagged: list[tuple[str, int, bool]] = []
            for seg_txt, seg_face, is_f in raw_tagged:
                if not seg_txt:
                    continue
                if (
                    tagged
                    and not is_f
                    and not tagged[-1][2]
                    and seg_face == base_face
                    and tagged[-1][1] == base_face
                ):
                    tagged[-1] = (tagged[-1][0] + seg_txt, base_face, False)
                else:
                    tagged.append((seg_txt, seg_face, is_f))
    else:
        tagged = [(text, base_face, False)]

    final_runs: list[Run] = []
    for seg_txt, seg_face, is_formula_run in tagged:
        if not seg_txt:
            continue
        if italics and not is_formula_run and seg_face == base_face:
            it_runs = italicize_descriptors(seg_txt, base_face=base_face)
            if it_runs is not None:
                has_italic = True
                for rt, rf in it_runs:
                    if rf == base_face:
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
) -> list[Run] | None:
    """若文本包含化学式上下标或 ACS 斜体构型，返回 merged runs；否则返回 None。"""
    res = rich_runs_detailed(
        text,
        base_face=base_face,
        formulas=formulas,
        italics=italics,
        formula_mode=formula_mode,
    )
    if not (res.has_formula or res.has_italic):
        return None
    return res.runs


def _expand_greek_nu_runs(
    runs: list[Run],
    font_id: int | str,
    greek_font_id: int | str | None,
    cjk_font_id: int | str | None = None,
) -> list[tuple[str, int, int | str]]:
    """按需将希腊字母 ν 切至衬线斜体，并将中文字符切至无衬线中文字体（避免伪粗体粘连糊字）。"""
    greek_expanded: list[tuple[str, int, int | str]] = []
    for txt, face in runs:
        if not txt:
            continue
        if greek_font_id is None or "\u03bd" not in txt:
            greek_expanded.append((txt, face, font_id))
            continue
        pos = 0
        for idx, ch in enumerate(txt):
            if ch == "\u03bd":
                if idx > pos:
                    greek_expanded.append((txt[pos:idx], face, font_id))
                greek_expanded.append(("\u03bd", face | FACE_ITALIC, greek_font_id))
                pos = idx + 1
        if pos < len(txt):
            greek_expanded.append((txt[pos:], face, font_id))

    if cjk_font_id is None:
        return greek_expanded

    out: list[tuple[str, int, int | str]] = []
    for txt, face, eff_font in greek_expanded:
        if eff_font == font_id and _CJK_RUN_RE.search(txt):
            # 含中文的整个 run 统一绑定无衬线中文字体（Microsoft YaHei 完整兼容拉丁/数字基线，同时避免不必要切分破坏单 run 文本完整度）
            out.append((txt, face, cjk_font_id))
        else:
            out.append((txt, face, eff_font))
    return out


def runs_to_cdxml(
    runs: list[Run],
    font_id: int | str,
    size: float | str,
    *,
    color: str | None = None,
    greek_font_id: int | str | None = None,
    cjk_font_id: int | str | None = None,
) -> str:
    """将 [(text, face), ...] 序列化为 CDXML <s> 标签序列。"""
    color_attr = f' color="{escape(str(color))}"' if color is not None else ""
    parts: list[str] = []
    for txt, face, eff_font in _expand_greek_nu_runs(
        runs, font_id, greek_font_id, cjk_font_id=cjk_font_id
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
) -> list[ET.Element]:
    """将 [(text, face), ...] 作为 <s> 子节点写入 ET.Element 父节点。"""
    created: list[ET.Element] = []
    for txt, face, eff_font in _expand_greek_nu_runs(
        runs, font_id, greek_font_id, cjk_font_id=cjk_font_id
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
