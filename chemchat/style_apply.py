"""CDXML DOM 期刊样式规范化引擎（纯 Python 标准库实现）。

遵循全局架构约束：
  1. 完整保留原 CDXML 的 <?xml ...?> 声明与 <!DOCTYPE CDXML ...> 头；
  2. 新增节点（如 <font>）严格扫描全文档最大数值 id，从 max_id + 1 递增分配；
  3. 选区模式仅修改目标对象属性，严禁修改 <CDXML> 根节点属性，非目标对象零改动；
     全画布模式同步更新 <CDXML> 根节点样式属性；
  4. 质心锚定缩放 <n> 坐标时，同步平移内嵌原子标签 <t> 的 p 与 BoundingBox；
  5. 化学式上下标（face="96" / 电荷 face="64"）严格排除温度、时间、收率、当量、编号等非化学式文本。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import statistics
import xml.etree.ElementTree as ET

from .model import Rect
from .styles import StylePreset, get_style

STANDARD_CDXML_HEADER = (
    '<?xml version="1.0" encoding="UTF-8" ?>\n'
    '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
)

_XML_HEADER_RE = re.compile(
    r"^\s*(?:<\?xml[^>]*\?>\s*)?(?:<!DOCTYPE[^>]*>\s*)?",
    re.IGNORECASE,
)

_DRAWABLE_TAGS = frozenset({"group", "fragment", "n", "b", "t", "arrow", "graphic", "curve"})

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


@dataclass
class StyleApplyReport:
    cdxml: str
    preset: StylePreset
    scope_applied: str                   # "selection" | "all"
    fragments_styled: int = 0
    texts_styled: int = 0
    formulas_formatted: int = 0
    titles_preserved: int = 0
    arrows_adjusted: int = 0
    rows_aligned: int = 0
    warnings: list[str] = field(default_factory=list)


def extract_xml_header(cdxml: str) -> tuple[str, str]:
    """拆分 CDXML 的前置声明头（<?xml ...?> / <!DOCTYPE ...>）与正文。"""
    m = _XML_HEADER_RE.match(cdxml or "")
    if not m:
        return "", (cdxml or "")
    idx = m.end()
    return cdxml[:idx], cdxml[idx:]


def serialize_cdxml(root: ET.Element, header: str = "", *, ensure_header: bool = True) -> str:
    """序列化 CDXML DOM，完整保留原声明头或按需补齐标准头。"""
    body = ET.tostring(root, encoding="unicode")
    if header:
        if not header.endswith("\n"):
            header = header + "\n"
        return header + body
    if ensure_header:
        return STANDARD_CDXML_HEADER + body
    return body


def has_drawable_content(cdxml: str) -> bool:
    """判断 CDXML 文档中是否包含任何可绘制对象。"""
    if not cdxml or not cdxml.strip():
        return False
    _, body = extract_xml_header(cdxml)
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return False
    for el in root.iter():
        if el.tag in ("fragment", "n", "t", "arrow", "graphic", "curve"):
            return True
    return False


def max_numeric_id(root: ET.Element) -> int:
    """扫描当前文档所有元素，返回最大数值 id。"""
    max_id = 0
    for el in root.iter():
        raw = el.get("id")
        if raw and raw.isdigit():
            val = int(raw)
            if val > max_id:
                max_id = val
    return max_id


def extract_selection_ids(selection_cdxml: str | None) -> set[str]:
    """从 ChemDraw 选区 CDXML 中提取选中对象的 id 集合。"""
    if not selection_cdxml or not selection_cdxml.strip():
        return set()
    _, body = extract_xml_header(selection_cdxml)
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return set()
    ids: set[str] = set()
    for el in root.iter():
        if el.tag in _DRAWABLE_TAGS and el.get("id"):
            ids.add(str(el.get("id")))
    return ids


def parse_floats(s: str | None, n: int) -> list[float] | None:
    """解析空格分隔的浮点数属性（如 p、BoundingBox、Head3D），不足 n 个返回 None。"""
    if not s:
        return None
    try:
        vals = [float(x) for x in s.split()]
        return vals if len(vals) >= n else None
    except ValueError:
        return None


_floats = parse_floats


def _fmt(v: float) -> str:
    return f"{v:.2f}"


def _fmt_num(v: float) -> str:
    return f"{v:g}"


def _ensure_font_in_table(root: ET.Element, font_name: str, next_id_box: list[int]) -> str:
    """在 <fonttable> 中查找或新增目标字体，新增时严格使用全局递增 id。"""
    ft = root.find("fonttable")
    if ft is None:
        ft = ET.Element("fonttable")
        root.insert(0, ft)
    target_lower = font_name.strip().lower()
    for f in ft.findall("font"):
        if (f.get("name") or "").strip().lower() == target_lower and f.get("id"):
            return str(f.get("id"))
    new_id = str(next_id_box[0])
    next_id_box[0] += 1
    ET.SubElement(ft, "font", {"id": new_id, "charset": "iso-8859-1", "name": font_name})
    return new_id


def _fragment_centroid(frag: ET.Element) -> tuple[float, float] | None:
    pts: list[tuple[float, float]] = []
    for n in frag.findall("n"):
        p = _floats(n.get("p"), 2)
        if p:
            pts.append((p[0], p[1]))
    if not pts:
        return None
    return (sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts))


def element_bbox(el: ET.Element) -> Rect | None:
    """计算 CDXML 元素的外接矩形（优先读取 BoundingBox，否则回退子元素坐标汇总）。"""
    bb = _floats(el.get("BoundingBox"), 4)
    if bb:
        return Rect(min(bb[0], bb[2]), min(bb[1], bb[3]), max(bb[0], bb[2]), max(bb[1], bb[3]))
    if el.tag == "arrow":
        h = _floats(el.get("Head3D"), 2)
        t = _floats(el.get("Tail3D"), 2)
        if h and t:
            return Rect(min(h[0], t[0]), min(h[1], t[1]) - 4.0, max(h[0], t[0]), max(h[1], t[1]) + 4.0)
    pts: list[Rect] = []
    for sub in el.iter():
        sbb = _floats(sub.get("BoundingBox"), 4)
        if sbb:
            pts.append(Rect(min(sbb[0], sbb[2]), min(sbb[1], sbb[3]), max(sbb[0], sbb[2]), max(sbb[1], sbb[3])))
            continue
        if sub.tag in ("n", "t"):
            p = _floats(sub.get("p"), 2)
            if p:
                pts.append(Rect(p[0], p[1], p[0], p[1]))
    if not pts:
        return None
    r = pts[0]
    for q in pts[1:]:
        r = r.union(q)
    return r


_element_bbox = element_bbox


def _collect_targets_by_geometry(root: ET.Element, selection_cdxml: str) -> set[ET.Element]:
    """当选区 CDXML 被 ChemDraw 重新编号时，按几何坐标回退匹配原文档节点。"""
    _, sel_body = extract_xml_header(selection_cdxml)
    try:
        sel_root = ET.fromstring(sel_body)
    except ET.ParseError:
        return set()

    sel_cents = [c for f in sel_root.iter("fragment") if (c := _fragment_centroid(f)) is not None]
    sel_texts = [
        ("".join(t.itertext()).strip(), _floats(t.get("p"), 2))
        for t in sel_root.iter("t")
    ]
    sel_arrows = [
        (_floats(a.get("Head3D"), 2), _floats(a.get("Tail3D"), 2))
        for a in sel_root.iter("arrow")
    ]

    matched: set[ET.Element] = set()
    for f in root.iter("fragment"):
        fc = _fragment_centroid(f)
        if fc and any(math.hypot(fc[0] - sc[0], fc[1] - sc[1]) <= 2.0 for sc in sel_cents):
            matched.add(f)
    for t in root.iter("t"):
        txt = "".join(t.itertext()).strip()
        tp = _floats(t.get("p"), 2)
        if tp and any(
            st == txt and sp and math.hypot(tp[0] - sp[0], tp[1] - sp[1]) <= 2.0
            for st, sp in sel_texts
        ):
            matched.add(t)
    for a in root.iter("arrow"):
        ah, at = _floats(a.get("Head3D"), 2), _floats(a.get("Tail3D"), 2)
        if ah and at and any(
            sh and st and math.hypot(ah[0] - sh[0], ah[1] - sh[1]) <= 2.0
            and math.hypot(at[0] - st[0], at[1] - st[1]) <= 2.0
            for sh, st in sel_arrows
        ):
            matched.add(a)
    return matched


def resolve_target_elements(
    root: ET.Element,
    selection_cdxml: str | None,
    scope: str,
) -> tuple[str, set[ET.Element]]:
    """判定作用范围并返回目标元素集合。"""
    if scope == "all":
        return "all", set(root.iter())

    if selection_cdxml:
        sel_ids = extract_selection_ids(selection_cdxml)
        parent_map = {child: parent for parent in root.iter() for child in parent}
        direct_hits: set[ET.Element] = set()
        if sel_ids:
            for el in root.iter():
                if el.tag in _DRAWABLE_TAGS and el.get("id") in sel_ids:
                    direct_hits.add(el)
        if not direct_hits:
            direct_hits = _collect_targets_by_geometry(root, selection_cdxml)

        if direct_hits:
            targets: set[ET.Element] = set()
            for el in direct_hits:
                targets.add(el)
                for sub in el.iter():
                    targets.add(sub)
                # 若选中的是原子或键，将其所属的直属 fragment 纳入目标以保持键长缩放一致
                if el.tag in ("n", "b"):
                    p = parent_map.get(el)
                    if p is not None and p.tag == "fragment":
                        targets.add(p)
                        for sub in p.iter():
                            targets.add(sub)
            return "selection", targets

    if scope == "selection":
        return "selection", set()
    return "all", set(root.iter())


_resolve_target_elements = resolve_target_elements


def _scale_fragment_tree(
    frag: ET.Element,
    cx: float,
    cy: float,
    scale: float,
) -> Rect | None:
    """以 (cx, cy) 为锚点缩放 fragment 内所有 <n> 坐标，并同步平移内嵌原子标签 <t> 的 p 与 BoundingBox。"""
    pts: list[tuple[float, float]] = []
    extra_rects: list[Rect] = []

    for n in frag.findall("n"):
        p = _floats(n.get("p"), 2)
        if p:
            old_x, old_y = p[0], p[1]
            new_x = cx + (old_x - cx) * scale
            new_y = cy + (old_y - cy) * scale
            dx_a = new_x - old_x
            dy_a = new_y - old_y
            n.set("p", f"{_fmt(new_x)} {_fmt(new_y)}")
            pts.append((new_x, new_y))

            # 细节防坑 #3：同步更新内嵌原子标签 <t> 的 p 坐标与 BoundingBox
            for t in n.findall("t"):
                tp = _floats(t.get("p"), 2)
                if tp:
                    t.set("p", f"{_fmt(tp[0] + dx_a)} {_fmt(tp[1] + dy_a)}")
                tbb = _floats(t.get("BoundingBox"), 4)
                if tbb:
                    nb = [tbb[0] + dx_a, tbb[1] + dy_a, tbb[2] + dx_a, tbb[3] + dy_a]
                    t.set("BoundingBox", f"{_fmt(nb[0])} {_fmt(nb[1])} {_fmt(nb[2])} {_fmt(nb[3])}")
                    extra_rects.append(Rect(min(nb[0], nb[2]), min(nb[1], nb[3]), max(nb[0], nb[2]), max(nb[1], nb[3])))

        # 若原子节点内嵌缩写子结构 <fragment>（superatom），同步以同一锚点缩放
        for sub_frag in n.findall("fragment"):
            sub_rect = _scale_fragment_tree(sub_frag, cx, cy, scale)
            if sub_rect is not None:
                extra_rects.append(sub_rect)

    bbox: Rect | None = None
    if pts:
        xs = [x for x, _ in pts]
        ys = [y for _, y in pts]
        bbox = Rect(min(xs), min(ys), max(xs), max(ys))
    for er in extra_rects:
        bbox = er if bbox is None else bbox.union(er)

    if bbox is not None and frag.get("BoundingBox") is not None:
        frag.set("BoundingBox", f"{_fmt(bbox.left)} {_fmt(bbox.top)} {_fmt(bbox.right)} {_fmt(bbox.bottom)}")
    return bbox


def _style_fragment(
    frag: ET.Element,
    preset: StylePreset,
    *,
    is_selection_mode: bool,
) -> tuple[bool, Rect | None, Rect | None]:
    """对单个 <fragment> 应用质心锚定键长缩放与键参数，返回 (是否有效, 缩放前外框, 缩放后外框)。"""
    nodes = frag.findall("n")
    pos: dict[str, tuple[float, float]] = {}
    for n in nodes:
        nid = n.get("id")
        p = _floats(n.get("p"), 2)
        if nid and p:
            pos[nid] = (p[0], p[1])

    old_bbox = _element_bbox(frag) if nodes else None
    new_bbox = old_bbox
    lengths: list[float] = []
    bonds = frag.findall("b")
    for b in bonds:
        pa = pos.get(b.get("B") or "")
        pb = pos.get(b.get("E") or "")
        if pa and pb:
            d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if d > 0.1:
                lengths.append(d)

    if lengths and pos:
        cur_len = statistics.median(lengths)
        scale = preset.bond_length / cur_len
        if abs(scale - 1.0) > 1e-4:
            cx = sum(x for x, _ in pos.values()) / len(pos)
            cy = sum(y for _, y in pos.values()) / len(pos)
            scaled = _scale_fragment_tree(frag, cx, cy, scale)
            if scaled is not None:
                new_bbox = scaled

    for b in bonds:
        if is_selection_mode:
            b.set("LineWidth", _fmt_num(preset.line_width))
            b.set("BoldWidth", _fmt_num(preset.bold_width))
            b.set("BondSpacing", _fmt_num(preset.bond_spacing))
            b.set("HashSpacing", _fmt_num(preset.hash_spacing))
            b.set("MarginWidth", _fmt_num(preset.margin_width))
        else:
            if b.get("LineWidth") is not None:
                b.set("LineWidth", _fmt_num(preset.line_width))
            if b.get("BoldWidth") is not None:
                b.set("BoldWidth", _fmt_num(preset.bold_width))
            if b.get("BondSpacing") is not None:
                b.set("BondSpacing", _fmt_num(preset.bond_spacing))
            if b.get("HashSpacing") is not None:
                b.set("HashSpacing", _fmt_num(preset.hash_spacing))
            if b.get("MarginWidth") is not None:
                b.set("MarginWidth", _fmt_num(preset.margin_width))

    return bool(nodes), old_bbox, new_bbox


_SUBSCRIPT_DIGIT_RE = re.compile(r"(?<=[A-Za-z)\]])(\d+)")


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


def _formula_body_to_runs(body: str) -> list[tuple[str, int]]:
    """将合法化学式拆分为显式下标 run（下标数字使用 face=32，确保括号内示性式在 ChemDraw 中稳定渲染下标）。"""
    runs: list[tuple[str, int]] = []
    pos = 0
    for m in _SUBSCRIPT_DIGIT_RE.finditer(body):
        s, e = m.span()
        if s > pos:
            runs.append((body[pos:s], 0))
        runs.append((m.group(1), 32))
        pos = e
    if pos < len(body):
        runs.append((body[pos:], 0))
    return runs or [(body, 0)]


def _split_formula_token(token: str) -> list[tuple[str, int]] | None:
    """若 token 为合法化学式或离子，返回 [(text, face), ...]；否则返回 None。

    细节防坑 #2：严格排除温度、时间、收率、当量、编号等非化学式文本。
    """
    if not token or _NON_FORMULA_TOKEN_RE.match(token):
        return None
    if not any(ch.isalpha() for ch in token):
        return None
    if token.count("(") != token.count(")") or token.count("[") != token.count("]"):
        return None
    # 纯字母或纯数字不按化学式上下标处理
    if not any(ch.isdigit() for ch in token) and not (token.endswith("+") or token.endswith("-")):
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return None

    m_ion = _ION_CHARGE_RE.match(token)
    if m_ion:
        body = m_ion.group("body")
        charge = m_ion.group("c1") or m_ion.group("c2") or ""
        if body and charge and _FORMULA_BODY_RE.match(body):
            # 排除类似 "1+" / "2-" 这类纯数字+符号
            if any(ch.isalpha() for ch in body):
                return _formula_body_to_runs(body) + [(charge, 64)]
        return None

    if any(ch.isdigit() for ch in token) and _FORMULA_BODY_RE.match(token):
        return _formula_body_to_runs(token)
    return None


def _tokenize_with_formulas(text: str) -> list[tuple[str, int]] | None:
    """将文本按化学式/普通文本切分为 [(segment, face), ...]。无化学式命中返回 None。"""
    if not text:
        return None

    # 先保护 "Step 1" / "Scheme 1" / "Entry 2" 等短语不被拆分误伤
    protected_spans: list[tuple[int, int]] = [m.span() for m in _LABEL_PHRASE_RE.finditer(text)]

    def _in_protected(start: int, end: int) -> bool:
        return any(start < pe and end > ps for ps, pe in protected_spans)

    # 匹配带单位组合如 "20 °C"、"2 h"、"1.5 equiv"、"5 mol%" 先整段跳过
    unit_phrase_re = re.compile(
        r"-?\d+(?:\.\d+)?\s*(?:(?:°C|℃|mol%|wt%|%)(?![A-Za-z0-9])|(?:h|hr|hrs|min|s|equiv|eq|atm|bar|M|mM|mg|g|mL|L|mmol|mol)\b)",
        re.IGNORECASE,
    )
    unit_spans = [m.span() for m in unit_phrase_re.finditer(text)]

    def _in_unit(start: int, end: int) -> bool:
        return any(start < ue and end > us for us, ue in unit_spans)

    token_re = re.compile(r"[^\s,;，；/·]+")
    segments: list[tuple[str, int]] = []
    pos = 0
    has_formula = False

    for m in token_re.finditer(text):
        s, e = m.span()
        if s > pos:
            segments.append((text[pos:s], 0))
        tok = m.group(0)
        lead_punct = ""
        trail_punct = ""
        core = tok
        core_s, core_e = s, e
        while core and core[0] in "\"'“‘":
            lead_punct += core[0]
            core = core[1:]
            core_s += 1
        while core and core[-1] in ".,;:!?\"'”’":
            trail_punct = core[-1] + trail_punct
            core = core[:-1]
            core_e -= 1
        # 剥离不成对的前后括号，或成对外层括号（如 "(ClCH2CH2COCl)"）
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

        parsed = None
        if core and not _in_protected(core_s, core_e) and not _in_unit(core_s, core_e):
            parsed = _split_formula_token(core)

        if parsed is not None:
            has_formula = True
            if lead_punct:
                segments.append((lead_punct, 0))
            segments.extend(parsed)
            if trail_punct:
                segments.append((trail_punct, 0))
        else:
            segments.append((tok, 0))
        pos = e

    if pos < len(text):
        segments.append((text[pos:], 0))

    if not has_formula:
        return None

    # 合并相邻同 face 的普通片段
    merged: list[tuple[str, int]] = []
    for seg_txt, face in segments:
        if not seg_txt:
            continue
        if merged and merged[-1][1] == face and face == 0:
            merged[-1] = (merged[-1][0] + seg_txt, 0)
        else:
            merged.append((seg_txt, face))
    return merged


def _style_text_element(
    t: ET.Element,
    font_id: str,
    target_size: float,
    base_caption_size: float,
    *,
    is_atom_label: bool,
    format_formulas: bool,
    reset_all_text: bool,
) -> tuple[bool, bool]:
    """格式化单个 <t> 元素，返回 (是否保留大字号标题, 是否格式化了化学式)。"""
    runs = t.findall("s")
    if is_atom_label:
        for s in runs:
            s.set("font", font_id)
            s.set("size", _fmt_num(target_size))
        return False, False

    max_run_size = 0.0
    for s in runs:
        try:
            max_run_size = max(max_run_size, float(s.get("size") or 0.0))
        except ValueError:
            pass

    if not reset_all_text and max_run_size >= max(base_caption_size + 1.5, 13.0):
        # 保护自定义大字号标题（保留字号与内容，仅同步字体名称）
        for s in runs:
            s.set("font", font_id)
        return True, False

    raw_text = "".join(s.text or "" for s in runs) if runs else (t.text or "")
    orig_color = next((s.get("color") for s in runs if s.get("color") is not None), None)
    if format_formulas and raw_text:
        tokenized = _tokenize_with_formulas(raw_text)
        if tokenized is not None:
            for s in list(runs):
                t.remove(s)
            t.text = None
            for seg_txt, face in tokenized:
                attrs = {
                    "font": font_id,
                    "size": _fmt_num(target_size),
                    "face": str(face),
                }
                if orig_color is not None:
                    attrs["color"] = orig_color
                el = ET.SubElement(t, "s", attrs)
                el.text = seg_txt
            return False, True

    if runs:
        for s in runs:
            s.set("font", font_id)
            s.set("size", _fmt_num(target_size))
    elif raw_text:
        t.text = None
        el = ET.SubElement(t, "s", {
            "font": font_id,
            "size": _fmt_num(target_size),
            "face": "0",
        })
        el.text = raw_text
    return False, False


def _shift_element(el: ET.Element, dx: float, dy: float) -> None:
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return
    for sub in el.iter():
        p = _floats(sub.get("p"), 2)
        if p:
            sub.set("p", f"{_fmt(p[0] + dx)} {_fmt(p[1] + dy)}")
        bb = _floats(sub.get("BoundingBox"), 4)
        if bb and sub.tag != "page":
            sub.set("BoundingBox", f"{_fmt(bb[0] + dx)} {_fmt(bb[1] + dy)} {_fmt(bb[2] + dx)} {_fmt(bb[3] + dy)}")
        if sub.tag == "arrow":
            for attr in ("Head3D", "Tail3D", "Center3D", "MajorAxisEnd3D", "MinorAxisEnd3D"):
                coords = _floats(sub.get(attr), 2)
                if coords:
                    rest = sub.get(attr, "").split()[2:]
                    tail = (" " + " ".join(rest)) if rest else ""
                    sub.set(attr, f"{_fmt(coords[0] + dx)} {_fmt(coords[1] + dy)}{tail}")


def _refresh_group_bounds_and_caption(
    grp: ET.Element,
    preset: StylePreset,
    *,
    scaled_frags: dict[ET.Element, tuple[Rect, Rect]] | None = None,
) -> None:
    """缩放组内片段后刷新 <group> BoundingBox；仅对单分子组且片段确实向下放大时微调组标题，严禁破坏多步反应组内文本位置。"""
    frags = grp.findall("fragment")
    is_single_mol_group = len(frags) == 1 and not grp.findall("arrow") and not grp.findall("graphic")
    if is_single_mol_group:
        frag = frags[0]
        old_bb, new_bb = (scaled_frags or {}).get(frag, (None, None))
        if old_bb is not None and new_bb is not None and new_bb.bottom > old_bb.bottom + 0.5:
            for t in grp.findall("t"):
                tp = _floats(t.get("p"), 2)
                if tp and tp[1] >= old_bb.bottom - 2.0 and tp[1] < new_bb.bottom + 8.0:
                    dy = (new_bb.bottom + 10.0) - tp[1]
                    if dy > 0:
                        _shift_element(t, 0.0, dy)

    if grp.get("BoundingBox") is not None:
        gb = _element_bbox(grp)
        if gb is not None:
            grp.set("BoundingBox", f"{_fmt(gb.left)} {_fmt(gb.top)} {_fmt(gb.right)} {_fmt(gb.bottom)}")


def _arrow_attached_texts(container: ET.Element, arrow: ET.Element, targets: set[ET.Element]) -> list[ET.Element]:
    ab = _element_bbox(arrow)
    if ab is None:
        return []
    frag_boxes = [b for f in container.findall("fragment") if (b := _element_bbox(f)) is not None]
    attached: list[ET.Element] = []
    for child in container:
        if child.tag == "t" and child in targets:
            tp = _floats(child.get("p"), 2)
            if not tp:
                continue
            if not ((ab.left - 24.0) <= tp[0] <= (ab.right + 24.0) and abs(tp[1] - ab.cy) <= 55.0):
                continue
            # 排除紧贴在同容器某分子正下方的化合物名称标题
            under_frag = any(
                (fb.left - 20.0) <= tp[0] <= (fb.right + 20.0) and fb.bottom - 2.0 <= tp[1] <= fb.bottom + 40.0
                for fb in frag_boxes
            )
            if not under_frag:
                attached.append(child)
    return attached


def _fragment_caption_texts(
    container: ET.Element,
    frag: ET.Element,
    targets: set[ET.Element],
    arrow_texts: set[ET.Element],
) -> list[ET.Element]:
    fb = _element_bbox(frag)
    if fb is None:
        return []
    captions: list[ET.Element] = []
    for child in container:
        if child.tag == "t" and child in targets and child not in arrow_texts:
            tp = _floats(child.get("p"), 2)
            if tp and (fb.left - 24.0) <= tp[0] <= (fb.right + 24.0) and (fb.bottom - 2.0) <= tp[1] <= (fb.bottom + 45.0):
                captions.append(child)
    return captions


def _align_rows_and_arrows(
    container: ET.Element,
    targets: set[ET.Element],
    preset: StylePreset,
) -> tuple[int, int]:
    """对齐容器（<page> 或多步反应 <group>）内同行结构垂直中心线，并确保箭头左右 >= 8.0 pt 安全间距。"""
    items: list[dict] = []
    arrow_text_set: set[ET.Element] = set()
    arrow_map: dict[str, ET.Element] = {}
    superseded_graphics: dict[str, list[ET.Element]] = {}

    for child in container:
        if child.tag == "arrow" and child in targets:
            aid = child.get("id")
            if aid:
                arrow_map[aid] = child
            arrow_text_set.update(_arrow_attached_texts(container, child, targets))

    for child in container:
        if child.tag == "graphic" and child.get("SupersededBy"):
            sup_id = child.get("SupersededBy")
            if sup_id in arrow_map:
                superseded_graphics.setdefault(sup_id, []).append(child)

    for child in container:
        if child.tag not in ("group", "fragment", "arrow"):
            continue
        if child not in targets:
            continue
        if child.tag == "group":
            frags = child.findall("fragment")
            # 多步反应大组本身由外层统一或内部对齐处理，不作为单一小盒强行与单行对齐
            if len(frags) > 1 or child.findall("arrow"):
                continue
            if frags:
                rects = [r for f in frags if (r := _element_bbox(f)) is not None]
                box = rects[0]
                for r in rects[1:]:
                    box = box.union(r)
            else:
                box = _element_bbox(child)
            full_box = _element_bbox(child) or box
            extras: list[ET.Element] = []
        elif child.tag == "fragment":
            box = _element_bbox(child)
            full_box = box
            extras = _fragment_caption_texts(container, child, targets, arrow_text_set)
        else:
            box = _element_bbox(child)
            full_box = box
            extras = _arrow_attached_texts(container, child, targets)
            aid = child.get("id")
            if aid and aid in superseded_graphics:
                extras.extend(superseded_graphics[aid])
        if box is None or full_box is None:
            continue
        items.append({
            "el": child,
            "extras": extras,
            "struct_cy": box.cy,
            "box": full_box,
            "is_arrow": child.tag == "arrow",
        })

    if len(items) < 2:
        return 0, 0

    tol_y = max(25.0, preset.bond_length * 2.0)
    items.sort(key=lambda it: it["struct_cy"])
    rows: list[list[dict]] = []
    for it in items:
        if not rows or abs(it["struct_cy"] - rows[-1][0]["struct_cy"]) > tol_y:
            rows.append([it])
        else:
            rows[-1].append(it)

    rows_aligned = 0
    arrows_adjusted = 0
    min_gap = 8.0

    for row in rows:
        if len(row) < 2:
            continue
        arrows = [it for it in row if it["is_arrow"]]
        ref_cy = (
            sum(it["struct_cy"] for it in arrows) / len(arrows)
            if arrows
            else sum(it["struct_cy"] for it in row) / len(row)
        )
        moved_row = False
        for it in row:
            dy = ref_cy - it["struct_cy"]
            if abs(dy) > 0.5:
                _shift_element(it["el"], 0.0, dy)
                for ex in it["extras"]:
                    _shift_element(ex, 0.0, dy)
                it["box"] = it["box"].moved(0.0, dy)
                moved_row = True
        if moved_row:
            rows_aligned += 1

        row.sort(key=lambda it: it["box"].left)
        for idx in range(len(row) - 1):
            cur = row[idx]
            nxt = row[idx + 1]
            if cur["is_arrow"] or nxt["is_arrow"]:
                gap = nxt["box"].left - cur["box"].right
                if gap < min_gap:
                    dx = min_gap - gap
                    for k in range(idx + 1, len(row)):
                        _shift_element(row[k]["el"], dx, 0.0)
                        for ex in row[k]["extras"]:
                            _shift_element(ex, dx, 0.0)
                        row[k]["box"] = row[k]["box"].moved(dx, 0.0)
                    arrows_adjusted += 1

    if container.tag == "group" and container.get("BoundingBox") is not None:
        gb = _element_bbox(container)
        if gb is not None:
            container.set("BoundingBox", f"{_fmt(gb.left)} {_fmt(gb.top)} {_fmt(gb.right)} {_fmt(gb.bottom)}")

    return rows_aligned, arrows_adjusted


def apply_style_to_cdxml(
    cdxml: str,
    style: str | StylePreset,
    *,
    selection_cdxml: str | None = None,
    scope: str = "auto",
    align: bool = True,
    format_formulas: bool = True,
    reset_all_text: bool = False,
    ensure_header: bool = True,
) -> StyleApplyReport:
    """对 CDXML 文档应用指定期刊样式规范，返回 StyleApplyReport。"""
    preset = style if isinstance(style, StylePreset) else get_style(style)
    header, body = extract_xml_header(cdxml)
    root = ET.fromstring(body)

    scope_applied, targets = _resolve_target_elements(root, selection_cdxml, scope)
    is_selection_mode = scope_applied == "selection"

    if is_selection_mode and not targets:
        return StyleApplyReport(
            cdxml=cdxml,
            preset=preset,
            scope_applied="selection",
            warnings=["未在当前文档中匹配到选中对象。"],
        )

    next_id_box = [max_numeric_id(root) + 1]
    font_id = _ensure_font_in_table(root, preset.font_name, next_id_box)

    try:
        base_caption_size = float(root.get("CaptionSize") or 10.0)
    except ValueError:
        base_caption_size = 10.0

    # 细节防坑 #1：仅全画布模式同步更新 <CDXML> 根节点样式属性；选区模式严禁触碰根节点属性
    if not is_selection_mode:
        root.set("BondLength", _fmt_num(preset.bond_length))
        root.set("LineWidth", _fmt_num(preset.line_width))
        root.set("BoldWidth", _fmt_num(preset.bold_width))
        root.set("BondSpacing", _fmt_num(preset.bond_spacing))
        root.set("HashSpacing", _fmt_num(preset.hash_spacing))
        root.set("MarginWidth", _fmt_num(preset.margin_width))
        root.set("LabelFont", font_id)
        root.set("LabelSize", _fmt_num(preset.label_size))
        root.set("CaptionFont", font_id)
        root.set("CaptionSize", _fmt_num(preset.caption_size))

    parent_map = {child: parent for parent in root.iter() for child in parent}

    # 1. 缩放片段并更新键样式（仅处理顶层 fragment，避免 nested superatom 重复缩放）
    fragments_styled = 0
    scaled_frags: dict[ET.Element, tuple[Rect, Rect]] = {}
    for frag in root.iter("fragment"):
        if frag not in targets:
            continue
        p = parent_map.get(frag)
        if p is not None and p.tag == "n":
            continue
        ok, old_bb, new_bb = _style_fragment(frag, preset, is_selection_mode=is_selection_mode)
        if ok:
            fragments_styled += 1
            if old_bb is not None and new_bb is not None:
                scaled_frags[frag] = (old_bb, new_bb)

    # 2. 刷新受影响 <group> 的外框（仅对单分子组且向下放大时保护标题）
    for grp in root.iter("group"):
        if grp in targets:
            _refresh_group_bounds_and_caption(grp, preset, scaled_frags=scaled_frags)

    # 3. 更新所有目标箭头样式，并收集箭头附近条件文本（含多步反应 <group> 内箭头）
    cond_texts: set[ET.Element] = set()
    for arrow in root.iter("arrow"):
        if arrow in targets:
            arrow.set("LineWidth", _fmt_num(preset.line_width))
            arrow.set("BoldWidth", _fmt_num(preset.bold_width))
            container = parent_map.get(arrow)
            if container is not None:
                for ct in _arrow_attached_texts(container, arrow, targets):
                    cond_texts.add(ct)

    # 4. 格式化文本（原子标签 / 条件文本 / 标题保护 / 化学式上下标）
    texts_styled = 0
    formulas_formatted = 0
    titles_preserved = 0
    for t in root.iter("t"):
        if t not in targets:
            continue
        parent = parent_map.get(t)
        is_atom_label = parent is not None and parent.tag == "n"
        if is_atom_label:
            target_sz = preset.label_size
        elif t in cond_texts:
            target_sz = preset.condition_size
        else:
            target_sz = preset.caption_size
        kept_title, did_formula = _style_text_element(
            t,
            font_id,
            target_sz,
            base_caption_size,
            is_atom_label=is_atom_label,
            format_formulas=format_formulas,
            reset_all_text=reset_all_text,
        )
        texts_styled += 1
        if kept_title:
            titles_preserved += 1
        if did_formula:
            formulas_formatted += 1

    # 5. 同行基线对齐与箭头安全留白（覆盖 <page> 与反应式 <group> 容器）
    rows_aligned = 0
    arrows_adjusted = 0
    if align:
        for page in root.iter("page"):
            ra, aa = _align_rows_and_arrows(page, targets, preset)
            rows_aligned += ra
            arrows_adjusted += aa
        for grp in root.iter("group"):
            if grp in targets and (grp.findall("arrow") or len(grp.findall("fragment")) > 1):
                ra, aa = _align_rows_and_arrows(grp, targets, preset)
                rows_aligned += ra
                arrows_adjusted += aa

    out_xml = serialize_cdxml(root, header=header, ensure_header=ensure_header)
    return StyleApplyReport(
        cdxml=out_xml,
        preset=preset,
        scope_applied=scope_applied,
        fragments_styled=fragments_styled,
        texts_styled=texts_styled,
        formulas_formatted=formulas_formatted,
        titles_preserved=titles_preserved,
        arrows_adjusted=arrows_adjusted,
        rows_aligned=rows_aligned,
    )
