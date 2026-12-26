"""催化循环专用富文本规范化、真实字体度量与节点换行尺寸（chemchat.cycle.richtext_ext）。"""
from __future__ import annotations

from functools import lru_cache
import itertools
import re

from ..cdxml import _fmt, _wrap_width
from ..geom.metrics import measure_runs, text_bbox_from_baseline
from ..ir import (
    clean_bare_oxidation_brackets,
    clean_cycle_meta_label,
    is_redundant_cycle_outer_label,
    outer_label_contains_main,
)
from ..model import Rect
from ..reactions import _format_chem_label
from ..richtext import (
    FACE_BOLD,
    FACE_FORMULA,
    FACE_ITALIC,
    FACE_PLAIN,
    FACE_SUPERSCRIPT,
    Run,
    _HV_TOKEN_RE,
    _expand_greek_nu_runs,
    rich_runs_detailed,
    runs_to_cdxml,
)
from ..xml_emit.doc import (
    CJK_FONT_ID,
    CJK_FONT_NAME,
    FONT_ID,
    GREEK_FONT_ID,
    GREEK_FONT_NAME,
)
from .model import (
    CycleNodeSpec,
    MECH_TAG_NAME,
    _CHEM_ENDASH_RE,
    _CHEM_SUBSCRIPT_HINT_RE,
    _CHIRAL_ORGANIC_FOLLOW_RE,
    _CJK_CHAR_RE,
    _COMPLEX_OR_SPECIES_BODY_RE,
    _CYCLE_UNICODE_NORM_TRANS,
    _ELECTRON_TOKEN_RE,
    _METAL_DIRECT_R_LIGAND_RE,
    _METAL_IN_TOKEN_RE,
    _NON_FORMULA_UNIT_RE,
    _SPECIAL_CYCLE_TOKEN_RE,
    _SPECIES_KEY_DASH_RE,
    _TRAILING_CHARGE_BODY_RE,
)


# ------------------------------------------------------------ 统一富文本渲染（richtext.py）

def _normalize_cycle_text(text: str) -> str:
    """规范化催化循环文本：统一希腊前缀、化学结构 en-dash 为短连字符 '-'、hv 为真希腊 hν、Unicode 上下标为标准可排版字符。"""
    if not text:
        return ""
    s = _format_chem_label(text)
    if "\u2013" in s:
        s = _CHEM_ENDASH_RE.sub("-", s)
    s = s.translate(_CYCLE_UNICODE_NORM_TRANS)
    if _HV_TOKEN_RE.search(s):
        s = _HV_TOKEN_RE.sub(lambda m: f"{m.group('stoich') or ''}h\u03bd", s)
    return s


def _clean_cycle_meta_label(text: str) -> str:
    """剥离环中心标题/副标题/总标题中误抄入的括号提示词元注释，保留合法化学式括号。"""
    return clean_cycle_meta_label(text)


def _canonical_coupling_label(text: str) -> str:
    """将双循环耦合步骤的中英同义名称归一为统一语义键，用于消除两环内侧与中央桥接的重复步名。"""
    s = _normalize_cycle_text(text or "").strip().lower()
    if not s:
        return ""
    compact = re.sub(r"[\s_\-()（）]+", "", s)
    if compact in ("转金属", "金属转移", "转金属化", "金属交换", "transmetallation", "transmetalation", "tm"):
        return "transmetallation"
    if any(tok in compact for tok in ("转金属", "金属转移", "transmetal")):
        return "transmetallation"
    if compact in ("set", "电子转移", "单电子转移", "sete", "sete-", "set(e-)"):
        return "set"
    if re.fullmatch(r"set(?:\(?e-?\)?)?", compact) or "单电子转移" in compact or compact == "电子转移":
        return "set"
    return _norm_species_key(text)


def _norm_species_key(text: str) -> str:
    s = _normalize_cycle_text(text or "")
    s = _SPECIES_KEY_DASH_RE.sub("-", s)
    s = re.sub(r"\s+", "", s).strip("[]()")
    return s.lower()


def _merge_runs(runs: list[Run]) -> list[Run]:
    merged: list[Run] = []
    for txt, face in runs:
        if not txt:
            continue
        if merged and merged[-1][1] == face:
            merged[-1] = (merged[-1][0] + txt, face)
        else:
            merged.append((txt, face))
    return merged


def _split_cycle_special_token(tok: str, base_face: int) -> list[Run] | None:
    """补充解析催化循环专有符号：配合物配体下标、激发态 *、自由基点 •、电子 e-、络合离子电荷。"""
    if not tok or _NON_FORMULA_UNIT_RE.match(tok):
        return None

    # 剥离外层成对圆括号（如 "(e-)"、"(Br-)"）及紧贴的前置化学计量 +/-（如 "-Br-"、"-I-"）
    lead_wrap = ""
    trail_wrap = ""
    inner_tok = tok
    while len(inner_tok) >= 3 and inner_tok[0] == "(" and inner_tok[-1] == ")":
        depth = 0
        wraps_all = True
        for idx_p, ch_p in enumerate(inner_tok):
            if ch_p == "(":
                depth += 1
            elif ch_p == ")":
                depth -= 1
                if depth == 0 and idx_p < len(inner_tok) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            lead_wrap += "("
            trail_wrap = ")" + trail_wrap
            inner_tok = inner_tok[1:-1]
        else:
            break
    if len(inner_tok) >= 2 and inner_tok[0] in "+-" and (inner_tok[1].isupper() or inner_tok[1] in "[(\u2022"):
        lead_wrap += inner_tok[0]
        inner_tok = inner_tok[1:]

    def _rewrap(rlist: list[Run]) -> list[Run]:
        out_r: list[Run] = []
        if lead_wrap:
            out_r.append((lead_wrap, base_face))
        out_r.extend(rlist)
        if trail_wrap:
            out_r.append((trail_wrap, base_face))
        return out_r

    if _ELECTRON_TOKEN_RE.match(inner_tok):
        return _rewrap([("e", base_face), ("-", base_face | FACE_SUPERSCRIPT)])

    lead_star = False
    trail_star = False
    core = inner_tok

    # 剥离首尾激发态星号（如 *PC, *Ir(III), *[Ir(ppy)2(dtbbpy)]+, Ir(III)*, [Ru(bpy)3]2+*）
    if len(core) >= 2 and core.startswith("*") and (core[1].isupper() or core[1] in "[("):
        lead_star = True
        core = core[1:]
    if len(core) >= 2 and core.endswith("*") and (core[-2].isalnum() or core[-2] in "])+-"):
        trail_star = True
        core = core[:-1]

    # 若包含自由基点 •（支持后缀 R•, Ar•, Br•, CF3•, PC•-, PC•+ 与前缀 •CH3, •Me, •R, •CF3）
    if "\u2022" in core:
        idx_dot = core.index("\u2022")
        before = core[:idx_dot]
        after = core[idx_dot + 1 :]
        if before or after:
            runs: list[Run] = []
            if lead_star:
                runs.append(("*", base_face | FACE_SUPERSCRIPT))
            if before:
                sub_res = rich_runs_detailed(before, base_face=base_face, formulas=True, italics=False, formula_mode="formula")
                if sub_res.has_formula:
                    runs.extend(sub_res.runs)
                elif _CHEM_SUBSCRIPT_HINT_RE.search(before):
                    runs.append((before, base_face | FACE_FORMULA))
                else:
                    runs.append((before, base_face))
            runs.append(("\u2022", base_face | FACE_BOLD))
            if after:
                norm_after = after.replace("\u2212", "-")
                if re.fullmatch(r"\d*[+-]", norm_after):
                    runs.append((norm_after, base_face | FACE_SUPERSCRIPT))
                else:
                    sub_after = rich_runs_detailed(after, base_face=base_face, formulas=True, italics=False, formula_mode="formula")
                    if sub_after.has_formula:
                        runs.extend(sub_after.runs)
                    elif _CHEM_SUBSCRIPT_HINT_RE.search(after):
                        runs.append((after, base_face | FACE_FORMULA))
                    else:
                        runs.append((after, base_face))
            if trail_star:
                runs.append(("*", base_face | FACE_SUPERSCRIPT))
            return _rewrap(runs)

    # 检查尾部离子电荷（如 [Ir(ppy)2(dtbbpy)]+, [Ir(III)]+, [Ru(bpy)3]2+, PC+, Br-, I-）
    charge = ""
    body = core
    norm_core = core.replace("\u2212", "-")
    m_chg = _TRAILING_CHARGE_BODY_RE.match(norm_core)
    if m_chg:
        cand_body = m_chg.group("body")
        cand_chg = m_chg.group("c1") or m_chg.group("c2") or ""
        if cand_body and cand_chg and (
            cand_body.endswith("]")
            or cand_body.endswith(")")
            or _COMPLEX_OR_SPECIES_BODY_RE.match(cand_body)
        ):
            # 防止把 "Ar-" 或 "p-" 这类连字符前缀误当负离子
            if not (cand_chg == "-" and not (cand_body.endswith("]") or cand_body.endswith(")") or cand_body in ("PC", "e", "H", "OH", "CN", "Cl", "Br", "I", "F", "OAc", "OTf", "OMe"))):
                body = cand_body
                charge = cand_chg

    has_sub_formula = bool(_CHEM_SUBSCRIPT_HINT_RE.search(body)) and not _NON_FORMULA_UNIT_RE.match(body)
    if not (lead_star or trail_star or charge or has_sub_formula):
        return None

    runs = []
    if lead_star:
        runs.append(("*", base_face | FACE_SUPERSCRIPT))
    if body:
        runs.append((body, (base_face | FACE_FORMULA) if has_sub_formula else base_face))
    if charge:
        runs.append((charge, base_face | FACE_SUPERSCRIPT))
    if trail_star:
        runs.append(("*", base_face | FACE_SUPERSCRIPT))
    return _rewrap(runs)


def _metal_ligand_r_indices(text: str) -> set[int]:
    """识别金属配合物中的烷基配体 (R) 字符索引（如 Ar-Ni(III)(R)-Br、Pd(II)(R)、M(R)），避免误按 CIP 构型斜体化。"""
    if "(R)" not in text:
        return set()
    indices: set[int] = set()
    for m in _METAL_DIRECT_R_LIGAND_RE.finditer(text):
        indices.add(m.start("r"))
    for m_tok in _SPECIAL_CYCLE_TOKEN_RE.finditer(text):
        tok = m_tok.group(0)
        if "(R)" not in tok or not _METAL_IN_TOKEN_RE.search(tok):
            continue
        for m_r in re.finditer(r"\((R)\)", tok):
            if m_r.start() == 0:
                continue
            prev_ch = tok[m_r.start() - 1]
            if prev_ch in "[{(":
                continue
            after = tok[m_r.end() :]
            if _CHIRAL_ORGANIC_FOLLOW_RE.match(after):
                continue
            indices.add(m_tok.start() + m_r.start(1))
    return indices


def _cycle_rich_runs(text: str, *, bold: bool = False) -> list[Run]:
    """基于 richtext.py 构建催化循环富文本 runs，兼顾配合物、自由基、激发态与 hν。"""
    base_face = FACE_BOLD if bold else FACE_PLAIN
    text = _normalize_cycle_text(text)
    if not text:
        return [("", base_face)]

    res = rich_runs_detailed(
        text,
        base_face=base_face,
        formulas=True,
        italics=True,
        formula_mode="formula",
    )
    raw_runs = res.runs
    upright_r = _metal_ligand_r_indices(text)
    if upright_r and sum(len(s) for s, _ in raw_runs) == len(text):
        fixed_runs: list[Run] = []
        cursor = 0
        for seg_txt, seg_face in raw_runs:
            seg_end = cursor + len(seg_txt)
            if (seg_face & FACE_ITALIC) and any(cursor <= idx < seg_end for idx in upright_r):
                for offset, ch in enumerate(seg_txt):
                    ch_face = (seg_face & ~FACE_ITALIC) if (cursor + offset) in upright_r else seg_face
                    fixed_runs.append((ch, ch_face))
            else:
                fixed_runs.append((seg_txt, seg_face))
            cursor = seg_end
        raw_runs = _merge_runs(fixed_runs)

    eff_base_face = (base_face & ~FACE_BOLD) if (bold and _CJK_CHAR_RE.search(text)) else base_face
    expanded: list[Run] = []
    for seg_txt, seg_face in raw_runs:
        if not seg_txt:
            continue
        if seg_face not in (base_face, eff_base_face) or "\u03bd" in seg_txt:
            expanded.append((seg_txt, seg_face))
            continue
        pos = 0
        for m in _SPECIAL_CYCLE_TOKEN_RE.finditer(seg_txt):
            s, e = m.span()
            if s > pos:
                expanded.append((seg_txt[pos:s], seg_face))
            tok = m.group(0)
            parsed = _split_cycle_special_token(tok, seg_face)
            if parsed is not None:
                expanded.extend(parsed)
            else:
                expanded.append((tok, seg_face))
            pos = e
        if pos < len(seg_txt):
            expanded.append((seg_txt[pos:], seg_face))

    merged = _merge_runs(expanded)
    if not merged:
        return [(text, base_face)]

    # 兼容既有单 run 化学式标签（如 "苯硼酸 PhB(OH)2, 碱"）：当仅含纯文本+face=96化学式且纯文本段不含数字/电荷/特殊符号时，合并为单 face=96 run
    formula_face = base_face | FACE_FORMULA
    if (
        len(merged) > 1
        and all(f in (base_face, formula_face) for _, f in merged)
        and any(f == formula_face for _, f in merged)
        and all(
            not any(ch.isdigit() or ch in "+-*\u2022\u03bd\u2212" for ch in seg)
            for seg, f in merged
            if f == base_face
        )
    ):
        return [(text, formula_face)]

    return merged


def _line_height(fs: float) -> float:
    """多行文本基线步距：相对 _text_rect 高度 (fs + 2.5) 保证 >= 2.3 pt 静态正间隙（温和缩放后仍 >= 1.0 pt）。"""
    return fs + 4.8


_CYCLE_FONT_NAMES: dict[int | str, str] = {
    FONT_ID: "Arial",
    str(FONT_ID): "Arial",
    GREEK_FONT_ID: GREEK_FONT_NAME,
    str(GREEK_FONT_ID): GREEK_FONT_NAME,
    CJK_FONT_ID: CJK_FONT_NAME,
    str(CJK_FONT_ID): CJK_FONT_NAME,
}


@lru_cache(maxsize=4096)
def _cached_cycle_text_width(norm: str, fs: float, bold: bool) -> float:
    if not norm:
        return 0.0
    runs = _cycle_rich_runs(norm, bold=bold)
    expanded = _expand_greek_nu_runs(runs, FONT_ID, GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID)
    run_specs = [
        (seg_txt, seg_face, _CYCLE_FONT_NAMES.get(eff_font, "Arial"), fs)
        for seg_txt, seg_face, eff_font in expanded
        if seg_txt
    ]
    if not run_specs:
        return 0.0
    raw_w, _ = measure_runs(run_specs, default_font="Arial", font_size=fs)
    return max(2.0, raw_w)


def _real_text_width(text: str, fs: float, *, bold: bool = False) -> float:
    """基于 chemchat.geom.metrics 精确脚本字体度量（取代估算型 tidy.text_width）。"""
    norm = _normalize_cycle_text(text)
    if not norm:
        return 0.0
    return _cached_cycle_text_width(norm, round(float(fs), 3), bool(bold))


# 模块内全部测量统一走真实字体度量
text_width = _real_text_width


def _text_rect(x: float, y: float, text: str, fs: float, just: str, *, bold: bool = False) -> Rect:
    """基于 chemchat.geom.metrics 计算精确文本包围盒（与 golden_auditor 逐像素一致）。"""
    norm = _normalize_cycle_text(text)
    w = max(2.0, _cached_cycle_text_width(norm, round(float(fs), 3), bool(bold)))
    n_lines = max(1, norm.count("\n") + 1)
    l, t, r, b = text_bbox_from_baseline(x, y, w, fs, justification=just, n_lines=n_lines)
    return Rect(l, t, r, b)


def _multiline_rect(x: float, cy: float, lines: list[str], fs: float, just: str, *, bold: bool = False) -> Rect:
    """基于每行真实发射基线与真实字体度量计算多行文本块的精确联合包围盒。"""
    if not lines:
        return Rect(x - 4.0, cy - 0.5 * fs, x + 4.0, cy + 0.5 * fs)
    line_h = _line_height(fs)
    start_y = cy - 0.5 * (len(lines) - 1) * line_h + fs * 0.35
    box: Rect | None = None
    for li, ln in enumerate(lines):
        r = _text_rect(x, start_y + li * line_h, ln, fs, just, bold=bold)
        box = r if box is None else box.union(r)
    assert box is not None
    return box


def _cycle_text_el(
    tid: int,
    x: float,
    y: float,
    text: str,
    fs: float,
    ids,
    *,
    just: str = "Center",
    bold: bool = False,
    color: str | None = None,
    mech_tag: str | None = "cycle_label",
) -> str:
    """生成带精确 BoundingBox、统一富文本 <s> runs（含 Times New Roman 斜体 ν 与 Microsoft YaHei 中文）的 <t>。"""
    norm_text = _normalize_cycle_text(text)
    runs = _cycle_rich_runs(norm_text, bold=bold)
    inner = runs_to_cdxml(
        runs,
        FONT_ID,
        fs,
        color=color,
        greek_font_id=GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
    )
    bbox = _text_rect(x, y, norm_text, fs, just, bold=bold)
    tag_xml = ""
    if mech_tag:
        tag_xml = (
            f'<objecttag id="{next(ids)}" TagType="String" Visible="no" Persistent="yes" '
            f'Name="{MECH_TAG_NAME}" Value="{mech_tag}"/>'
        )
    return (
        f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" '
        f'BoundingBox="{_fmt(bbox.left)} {_fmt(bbox.top)} {_fmt(bbox.right)} {_fmt(bbox.bottom)}" '
        f'Justification="{just}" WordWrapWidth="{_wrap_width(norm_text, fs)}" '
        f'InterpretChemically="no">{inner}{tag_xml}</t>'
    )


def _formula_text_el(
    tid: int,
    x: float,
    y: float,
    text: str,
    fs: float,
    *,
    just: str = "Center",
    bold: bool = False,
    ids=None,
    mech_tag: str | None = "cycle_label",
) -> str:
    """兼容旧签名的富文本发射接口。"""
    if ids is None:
        ids = itertools.count(tid + 100000)
        mech_tag = None
    return _cycle_text_el(tid, x, y, text, fs, ids, just=just, bold=bold, mech_tag=mech_tag)


# ------------------------------------------------------------ 文本折行与几何辅助

_OXIDATION_SLASH_CHAIN_RE = re.compile(
    r"^[A-Za-z0-9()\[\]+\-\u2212\u2022]+(?:/[A-Za-z0-9()\[\]+\-\u2212\u2022]+){2,}$"
)


def _is_oxidation_slash_chain(text: str) -> bool:
    """判断是否为紧凑的斜杠串联氧化态副标题（如 Ni(0)/Ni(I)/Ni(II)/Ni(III)）。"""
    return bool(_OXIDATION_SLASH_CHAIN_RE.match((text or "").strip()))


def _wrap_cycle_text(text: str, fs: float, max_w: float) -> list[str]:
    """将较长的步骤机理或中心标签按中英分界、单词边界与斜杠边界智能折行。"""
    s = (text or "").strip()
    if not s:
        return []
    if text_width(s, fs) <= max_w:
        return [s]

    parts = re.split(r"(?<=[\u4e00-\u9fff])\s+(?=[A-Za-z])|(?<=[A-Za-z])\s+(?=[\u4e00-\u9fff])", s)
    lines: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if text_width(part, fs) <= max_w:
            lines.append(part)
            continue
        words = part.split()
        if len(words) <= 1:
            # 对含 '/' 的长氧化态序列（如 Ni(0)/Ni(I)/Ni(II)/Ni(III)）在靠近中点的 '/' 处折为两行
            if "/" in part and part.count("/") >= 2:
                slash_idxs = [i for i, ch in enumerate(part) if ch == "/" and 2 <= i <= len(part) - 3]
                if slash_idxs:
                    best_i = min(
                        slash_idxs,
                        key=lambda idx: max(text_width(part[: idx + 1], fs), text_width(part[idx + 1 :], fs)),
                    )
                    if max(text_width(part[: best_i + 1], fs), text_width(part[best_i + 1 :], fs)) < 0.80 * text_width(part, fs):
                        lines.append(part[: best_i + 1])
                        lines.append(part[best_i + 1 :])
                        continue
            lines.append(part)
            continue
        cur = words[0]
        for w in words[1:]:
            cand = f"{cur} {w}"
            if cur in ("+", "-", "\u2212") or text_width(cand, fs) <= max_w:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            if cur in ("+", "-", "\u2212") and lines:
                lines[-1] = f"{lines[-1]} {cur}"
            else:
                lines.append(cur)
    return lines


def _wrap_complex_node_text(text: str, fs: float, max_w: float) -> list[str]:
    """化学式 nowrap 智能折行：绝不在化学式连字符 '-' 后或配体括号内断行。

    断行优先级：
      1. 顶层空白（分离化学式与中/英文说明，如 'Ph-Ni(II)-I 氧化加成中间体' -> ['Ph-Ni(II)-I', '氧化加成中间体']）；
      2. 无空格时的 CJK <-> ASCII 边界（如 'Ph-Ni(II)-I氧化加成' -> ['Ph-Ni(II)-I', '氧化加成']）；
      3. 括号外斜杠/逗号/分号边界（如 'Ni(0) / Ni(II) / Ni(III) / Ni(I)'）；
      4. 仅当纯化学式超长（> 28 字符）且无任何上述断点时，允许在顶层 ')' 后且非 '(' 处断行，严禁行尾残留 '-'。
    """
    s = (text or "").strip()
    if not s:
        return []
    orig_w = text_width(s, fs)
    has_mixed_formula_cjk = bool(_CJK_CHAR_RE.search(s)) and bool(re.search(r"[A-Za-z]", s))
    eff_max_w = min(max_w, 54.0) if (has_mixed_formula_cjk and max_w <= 86.0) else max_w
    if orig_w <= eff_max_w:
        return [s]

    # 计算每个字符位置之前的括号/方括号嵌套深度，确保绝不在配体括号内断行
    depths: list[int] = [0] * (len(s) + 1)
    d = 0
    for i, ch in enumerate(s):
        if ch in "([":
            d += 1
        elif ch in ")]" and d > 0:
            d -= 1
        depths[i + 1] = d

    # Priority 1: 顶层空白分隔化学式与说明文字
    ws_cands: list[tuple[int, float, str, str]] = []
    for m in re.finditer(r"\s+", s):
        ws_s, ws_e = m.span()
        if ws_s <= 0 or ws_e >= len(s) or depths[ws_s] != 0:
            continue
        l1 = s[:ws_s].strip()
        l2 = s[ws_e:].strip()
        if not l1 or not l2:
            continue
        if l1.endswith("-") or l2[0] in "/,;，；)]":
            continue
        # 优先在化学式与中文描述之间断开
        l1_cjk = bool(_CJK_CHAR_RE.search(l1))
        l2_cjk = bool(_CJK_CHAR_RE.search(l2))
        is_formula_desc = int(not (not l1_cjk and l2_cjk))
        score = max(text_width(l1, fs), text_width(l2, fs))
        ws_cands.append((is_formula_desc, score, l1, l2))
    if ws_cands:
        ws_cands.sort(key=lambda item: (item[0], item[1]))
        return [ws_cands[0][2], ws_cands[0][3]]

    # Priority 2: 无空格时的顶层 CJK <-> ASCII 边界
    cjk_cands: list[tuple[float, str, str]] = []
    for idx in range(1, len(s)):
        if depths[idx] != 0:
            continue
        prev_cjk = bool(_CJK_CHAR_RE.match(s[idx - 1]))
        cur_cjk = bool(_CJK_CHAR_RE.match(s[idx]))
        if prev_cjk == cur_cjk:
            continue
        l1 = s[:idx].strip()
        l2 = s[idx:].strip()
        if not l1 or not l2 or l1.endswith("-"):
            continue
        cjk_cands.append((max(text_width(l1, fs), text_width(l2, fs)), l1, l2))
    if cjk_cands:
        cjk_cands.sort(key=lambda item: item[0])
        return [cjk_cands[0][1], cjk_cands[0][2]]

    # Priority 3: 括号外斜杠 / 逗号 / 分号边界
    delim_cands: list[tuple[float, str, str]] = []
    for idx in range(1, len(s) - 1):
        if depths[idx] != 0:
            continue
        if s[idx - 1] in "/,;，；":
            l1 = s[:idx].strip()
            l2 = s[idx:].strip()
            if not l1 or not l2 or l1.endswith("-"):
                continue
            delim_cands.append((max(text_width(l1, fs), text_width(l2, fs)), l1, l2))
    if delim_cands:
        delim_cands.sort(key=lambda item: item[0])
        if delim_cands[0][0] < 0.88 * orig_w:
            return [delim_cands[0][1], delim_cands[0][2]]

    # Priority 4: 仅当单个纯化学式超过 28 字符时，允许在顶层 ')' 后且非 '(' 处断行，严禁行尾残留 '-'
    if len(s) > 28 and not _CJK_CHAR_RE.search(s):
        extreme_cands: list[tuple[float, str, str]] = []
        for idx in range(4, len(s) - 3):
            if depths[idx] != 0:
                continue
            if s[idx - 1] == ")" and s[idx] not in "( )]0123456789+-*\u2022\u2212":
                l1 = s[:idx]
                l2 = s[idx:]
                if l1.endswith("-"):
                    continue
                extreme_cands.append((max(text_width(l1, fs), text_width(l2, fs)), l1, l2))
        if extreme_cands:
            extreme_cands.sort(key=lambda item: item[0])
            if extreme_cands[0][0] < 0.85 * orig_w:
                return [extreme_cands[0][1], extreme_cands[0][2]]

    return [s]


def _node_display_and_outer(node: CycleNodeSpec) -> tuple[str, str, str]:
    """返回 (占位符主显示文本, 环外主标签, 环外副标签)，自动清洗裸氧化态方括号并抑制冗余外标。"""
    u = node.unit
    if u.is_placeholder:
        if u.query and u.name and u.name != u.query and not node.outer_label:
            main_disp = _normalize_cycle_text(clean_bare_oxidation_brackets(u.query))
            outer_badge = _normalize_cycle_text(u.name)
        else:
            main_disp = _normalize_cycle_text(clean_bare_oxidation_brackets(u.name or u.query or "Species"))
            outer_badge = _normalize_cycle_text(node.outer_label)
        sub = _normalize_cycle_text(node.outer_sublabel)
        if outer_badge:
            if outer_label_contains_main(outer_badge, main_disp):
                main_disp = _normalize_cycle_text(clean_bare_oxidation_brackets(outer_badge))
                outer_badge = ""
            elif outer_badge == main_disp or is_redundant_cycle_outer_label(outer_badge, main_disp):
                outer_badge = ""
        return main_disp, outer_badge, sub
    outer_badge = _normalize_cycle_text(node.outer_label or u.name)
    sub = _normalize_cycle_text(node.outer_sublabel or u.mol.sub)
    return "", outer_badge, sub


def _node_core_size(
    node: CycleNodeSpec,
    fs: float,
    *,
    compact: bool = False,
    main_lines: list[str] | None = None,
) -> tuple[float, float]:
    """估算环上节点核心结构或占位符文本的包围盒尺寸 (w, h)。"""
    main_disp, _, _ = _node_display_and_outer(node)
    u = node.unit
    if u.is_placeholder:
        lines = main_lines if main_lines else [main_disp]
        pad_w = 6.0 if compact else 16.0
        pad_h = 6.0 if compact else 14.0
        min_w = 30.0 if compact else 42.0
        max_lw = max((text_width(ln, fs) for ln in lines), default=0.0)
        if len(lines) > 1:
            h = len(lines) * _line_height(fs) + (4.0 if compact else 8.0)
        else:
            h = fs + pad_h
        return max(min_w, max_lw + pad_w), h
    bx0, by0, bx1, by1 = u.mol.bbox()
    return max(16.0, bx1 - bx0), max(16.0, by1 - by0)
