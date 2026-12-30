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

from .cdxml import CJK_FONT_NAME, GREEK_FONT_NAME
from .geom.metrics import measure_runs, text_bbox_from_baseline
from .model import Rect
from .placement import choose_cols, fatal as fatal_layout_violations, find_violations, pack_rects
from .richtext import (
    FACE_BOLD,
    FACE_ITALIC,
    FACE_PLAIN,
    FACE_SUPERSCRIPT,
    FACE_UNDERLINE,
    _CJK_RUN_RE,
    _expand_greek_nu_runs,
    formula_body_to_runs,
    rich_runs_detailed,
    runs_to_elements,
    split_formula_token,
    tokenize_formula,
)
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
MECH_TAG_NAME = "ChemChat_Mech"
COORD_TAG_NAME = "ChemChat_Coord"
ENERGY_TAG_NAME = "ChemChat_Energy"
STOICH_TAG_NAME = "ChemChat_Stoich"
_ENERGY_Y_AXIS_RE = re.compile(
    r"^\u0394G\s*(?:\(\s*(kcal|kJ)\s*/\s*mol\s*\)|\[\s*(kcal|kJ)\s*(?:mol(?:\u207b\u00b9|[\u2212-]1)|/mol)\s*\])$"
)


def _has_energy_tag(el: ET.Element) -> bool:
    return any(ot.get("Name") == ENERGY_TAG_NAME for ot in el.findall("objecttag"))


def _reformat_energy_y_axis_label(
    t: ET.Element,
    preset: StylePreset,
    caption_font_id: str,
) -> bool:
    """在 ACS 与 Wiley/RSC/Nature 等期刊样式间自动转换自由能图纵轴标题格式（保持正体 Δ + 斜体 G 与真减号上标 −1）。"""
    raw = "".join(t.itertext()).strip()
    m = _ENERGY_Y_AXIS_RE.match(raw)
    if not m:
        return False
    unit_num = m.group(1) or m.group(2)
    s_els = t.findall("s")
    first_s = s_els[0] if s_els else None
    sz_str = (first_s.get("size") if first_s is not None else None) or "10"
    col = first_s.get("color") if first_s is not None else None
    try:
        base_face = FACE_BOLD if (int((first_s.get("face") if first_s is not None else "1") or "1") & FACE_BOLD) else FACE_PLAIN
    except ValueError:
        base_face = FACE_BOLD

    if (preset.id or "").strip().lower() == "acs":
        new_runs = [
            ("\u0394", base_face),
            ("G", base_face | FACE_ITALIC),
            (f" ({unit_num}/mol)", base_face),
        ]
    else:
        new_runs = [
            ("\u0394", base_face),
            ("G", base_face | FACE_ITALIC),
            (f" [{unit_num} mol", base_face),
            ("\u22121", base_face | FACE_SUPERSCRIPT),
            ("]", base_face),
        ]

    other_children = [ch for ch in list(t) if ch.tag != "s"]
    for ch in list(t):
        t.remove(ch)
    t.text = None
    for rtxt, rface in new_runs:
        attrs = {"font": caption_font_id, "size": sz_str, "face": str(rface)}
        if col is not None:
            attrs["color"] = col
        se = ET.SubElement(t, "s", attrs)
        se.text = rtxt
    for ch in other_children:
        t.append(ch)
    if t.get("WordWrapWidth") is not None:
        try:
            fs_val = float(sz_str)
        except ValueError:
            fs_val = 10.0
        plain_new = "".join(r[0] for r in new_runs)
        t.set("WordWrapWidth", _fmt(max(40.0, len(plain_new) * fs_val * 0.72 + 12.0)))
    return True


def _in_energy_block(el: ET.Element, parent_map: dict[ET.Element, ET.Element]) -> bool:
    cur: ET.Element | None = el
    while cur is not None:
        if _has_energy_tag(cur):
            return True
        cur = parent_map.get(cur)
    return False


def _has_stoich_tag(el: ET.Element) -> bool:
    return any(ot.get("Name") == STOICH_TAG_NAME for ot in el.findall("objecttag"))


def _in_stoich_block(el: ET.Element, parent_map: dict[ET.Element, ET.Element]) -> bool:
    cur: ET.Element | None = el
    while cur is not None:
        if _has_stoich_tag(cur):
            return True
        cur = parent_map.get(cur)
    return False


def _has_coord_tag(el: ET.Element) -> bool:
    return any(ot.get("Name") == COORD_TAG_NAME for ot in el.findall("objecttag"))


def _is_coord_bracket(el: ET.Element) -> bool:
    return (
        el.tag == "graphic"
        and _has_coord_tag(el)
        and (el.get("GraphicType") or "").strip() == "Bracket"
    )


def _is_coord_bracket_charge(el: ET.Element) -> bool:
    if el.tag != "t":
        return False
    return any(
        ot.get("Name") == COORD_TAG_NAME and (ot.get("Value") or "").strip() == "bracket_charge"
        for ot in el.findall("objecttag")
    )


def _mech_tag_values(el: ET.Element) -> list[str]:
    return [
        (ot.get("Value") or "").strip()
        for ot in el.findall("objecttag")
        if ot.get("Name") == MECH_TAG_NAME
    ]


def _has_mech_tag(el: ET.Element, prefixes: tuple[str, ...] | None = None) -> bool:
    vals = _mech_tag_values(el)
    if not vals:
        return False
    if not prefixes:
        return True
    return any(any(v == p or v.startswith(f"{p}:") for p in prefixes) for v in vals)


def _is_mech_partial_bond(b: ET.Element) -> bool:
    if _has_mech_tag(b, ("partial_bond",)):
        return True
    vals = _mech_tag_values(b)
    return bool(vals) and all(not v for v in vals) and (b.get("Display") or "").strip() == "Dash"


def _is_mech_partial_graphic(el: ET.Element) -> bool:
    if el.tag != "graphic":
        return False
    if _has_mech_tag(el, ("partial_bond",)):
        return True
    vals = _mech_tag_values(el)
    return (
        bool(vals)
        and all(not v for v in vals)
        and (el.get("GraphicType") or "").strip() == "Line"
        and (el.get("LineType") or "").strip() == "Dashed"
    )


def _is_mech_bracket_mark(el: ET.Element) -> bool:
    if el.tag != "t":
        return False
    if _has_mech_tag(el, ("ts_mark", "bracket_charge")):
        return True
    vals = _mech_tag_values(el)
    if vals and all(not v for v in vals):
        txt = "".join(el.itertext()).strip()
        return txt in ("‡", "+", "-", "\u2212", "2+", "2-", "2\u2212", "\u2295", "\u2296") and (el.get("Justification") or "").strip() == "Left"
    return False


def _is_mech_bracket(el: ET.Element) -> bool:
    if el.tag != "graphic":
        return False
    if _has_mech_tag(el, ("ts_bracket", "resonance_bracket")):
        return True
    return _has_mech_tag(el) and (el.get("GraphicType") or "").strip() == "Bracket"


def _is_mech_overlay_text(el: ET.Element) -> bool:
    return el.tag == "t" and _has_mech_tag(el) and not _is_mech_bracket_mark(el)


def _in_mech_block(el: ET.Element, parent_map: dict[ET.Element, ET.Element]) -> bool:
    cur = el
    while cur is not None:
        if _has_mech_tag(cur):
            return True
        cur = parent_map.get(cur)
    return False

# 向后兼容别名（供 patcher.py 等外部调用方复用统一富文本引擎）
_formula_body_to_runs = formula_body_to_runs
_split_formula_token = split_formula_token
_tokenize_with_formulas = tokenize_formula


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
    descriptors_italicized: int = 0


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


def _ensure_font_in_table(
    root: ET.Element,
    font_name: str,
    next_id_box: list[int],
    *,
    charset: str = "iso-8859-1",
) -> str:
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
    ET.SubElement(ft, "font", {"id": new_id, "charset": charset, "name": font_name})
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


def _children_bbox(container: ET.Element) -> Rect | None:
    """汇总容器直接子可绘制元素的外接矩形，不受容器自身旧 BoundingBox 缓存干扰。"""
    box: Rect | None = None
    for ch in container:
        if ch.tag in _DRAWABLE_TAGS:
            cb = _element_bbox(ch)
            if cb is not None:
                box = cb if box is None else box.union(cb)
    return box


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
    atom_deltas: dict[str, tuple[float, float]] = {}

    for n in frag.findall("n"):
        p = _floats(n.get("p"), 2)
        if p:
            old_x, old_y = p[0], p[1]
            new_x = cx + (old_x - cx) * scale
            new_y = cy + (old_y - cy) * scale
            dx_a = new_x - old_x
            dy_a = new_y - old_y
            nid = n.get("id")
            if nid:
                atom_deltas[nid] = (dx_a, dy_a)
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

    # 机理片段内嵌的原生电荷/自由基 <graphic GraphicType="Symbol"> 或其他内嵌 <graphic> 同步跟随宿主原子平移或缩放
    for gr in frag.findall("graphic"):
        gbb = _floats(gr.get("BoundingBox"), 4)
        if gbb:
            if (gr.get("GraphicType") or "").strip() == "Symbol":
                old_gx, old_gy = gbb[0], gbb[1]
                rep = gr.find("represent")
                host_delta = atom_deltas.get(rep.get("object") or "") if rep is not None else None
                if host_delta is not None:
                    new_gx = old_gx + host_delta[0]
                    new_gy = old_gy + host_delta[1]
                else:
                    new_gx = cx + (old_gx - cx) * scale
                    new_gy = cy + (old_gy - cy) * scale
                vx, vy = gbb[2] - gbb[0], gbb[3] - gbb[1]
                gr.set("BoundingBox", f"{_fmt(new_gx)} {_fmt(new_gy)} {_fmt(new_gx + vx)} {_fmt(new_gy + vy)}")
                pad_s = 2.4 if (gr.get("SymbolType") or "").strip() in ("Plus", "Minus", "Electron") else 4.5
                extra_rects.append(Rect(new_gx - pad_s, new_gy - pad_s, new_gx + pad_s, new_gy + pad_s))
            else:
                nx0 = cx + (gbb[0] - cx) * scale
                ny0 = cy + (gbb[1] - cy) * scale
                nx1 = cx + (gbb[2] - cx) * scale
                ny1 = cy + (gbb[3] - cy) * scale
                gr.set("BoundingBox", f"{_fmt(nx0)} {_fmt(ny0)} {_fmt(nx1)} {_fmt(ny1)}")
                extra_rects.append(Rect(min(nx0, nx1), min(ny0, ny1), max(nx0, nx1), max(ny0, ny1)))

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


def _update_bond_styles(frag: ET.Element, preset: StylePreset, *, is_selection_mode: bool) -> None:
    for b in frag.findall("b"):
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


def _is_labeled_cdxml_node(n: ET.Element | None) -> bool:
    if n is None:
        return False
    if n.find("t") is not None:
        return True
    elem = (n.get("Element") or "6").strip()
    if elem and elem != "6":
        return True
    if n.get("NumHydrogens") is not None or n.get("Charge") or n.get("Radical") or n.get("Isotope"):
        return True
    return False


def _group_covalent_bond_lengths(
    grp: ET.Element,
    *,
    fallback_doc_bl: float | None = None,
) -> list[float]:
    """收集机理组内所有非部分键共价 <b> 的键长列表（过滤已为多字符标签拓宽的双标签键，防误缩放）。"""
    regular_lens: list[float] = []
    all_lens: list[float] = []
    for frag in grp.iter("fragment"):
        if _has_coord_tag(frag) and fallback_doc_bl is not None and fallback_doc_bl > 0.1:
            continue
        pos: dict[str, tuple[float, float]] = {}
        nodes_by_id: dict[str, ET.Element] = {}
        for n in frag.findall("n"):
            nid = n.get("id")
            p = _floats(n.get("p"), 2)
            if nid and p:
                pos[nid] = (p[0], p[1])
                nodes_by_id[nid] = n
        for b in frag.findall("b"):
            if _is_mech_partial_bond(b):
                continue
            bid_a = b.get("B") or ""
            bid_b = b.get("E") or ""
            pa = pos.get(bid_a)
            pb = pos.get(bid_b)
            if pa and pb:
                d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                if d > 0.1:
                    all_lens.append(d)
                    is_expanded_labeled = (
                        fallback_doc_bl is not None
                        and d > 1.30 * fallback_doc_bl
                        and _is_labeled_cdxml_node(nodes_by_id.get(bid_a))
                        and _is_labeled_cdxml_node(nodes_by_id.get(bid_b))
                    )
                    if not is_expanded_labeled:
                        regular_lens.append(d)
    if regular_lens:
        return regular_lens
    if fallback_doc_bl is not None and fallback_doc_bl > 0.1 and all_lens:
        return []
    return all_lens


def _scale_mechanism_group(
    grp: ET.Element,
    ax0: float,
    ay0: float,
    scale: float,
    preset: StylePreset,
    *,
    is_selection_mode: bool = False,
    handled_frags: set[ET.Element] | None = None,
) -> int:
    """以 (ax0, ay0) 为锚点对机理组内全部子元素执行一致等比缩放，同时保持字框宽度与符号半径不变。"""
    do_scale = abs(scale - 1.0) > 1.5e-3
    orig_grp_bb = _element_bbox(grp) if grp.get("BoundingBox") is not None else None
    fragments_styled = 0

    for child in grp:
        if child.tag == "fragment":
            if do_scale:
                _scale_fragment_tree(child, ax0, ay0, scale)
            for sub_frag in child.iter("fragment"):
                _update_bond_styles(sub_frag, preset, is_selection_mode=is_selection_mode)
                if handled_frags is not None:
                    handled_frags.add(sub_frag)
            if child.findall("n"):
                fragments_styled += 1
        elif child.tag == "t":
            if do_scale:
                tp = _floats(child.get("p"), 2)
                tbb = _floats(child.get("BoundingBox"), 4)
                if tp:
                    new_px = ax0 + (tp[0] - ax0) * scale
                    new_py = ay0 + (tp[1] - ay0) * scale
                    dx_t = new_px - tp[0]
                    dy_t = new_py - tp[1]
                    child.set("p", f"{_fmt(new_px)} {_fmt(new_py)}")
                    if tbb:
                        child.set(
                            "BoundingBox",
                            f"{_fmt(tbb[0] + dx_t)} {_fmt(tbb[1] + dy_t)} {_fmt(tbb[2] + dx_t)} {_fmt(tbb[3] + dy_t)}",
                        )
                elif tbb:
                    tcx = (tbb[0] + tbb[2]) / 2.0
                    tcy = (tbb[1] + tbb[3]) / 2.0
                    dx_t = (ax0 + (tcx - ax0) * scale) - tcx
                    dy_t = (ay0 + (tcy - ay0) * scale) - tcy
                    child.set(
                        "BoundingBox",
                        f"{_fmt(tbb[0] + dx_t)} {_fmt(tbb[1] + dy_t)} {_fmt(tbb[2] + dx_t)} {_fmt(tbb[3] + dy_t)}",
                    )
        elif child.tag == "graphic":
            if do_scale:
                gbb = _floats(child.get("BoundingBox"), 4)
                if gbb:
                    if (child.get("GraphicType") or "").strip() == "Symbol":
                        new_gx = ax0 + (gbb[0] - ax0) * scale
                        new_gy = ay0 + (gbb[1] - ay0) * scale
                        vx, vy = gbb[2] - gbb[0], gbb[3] - gbb[1]
                        child.set(
                            "BoundingBox",
                            f"{_fmt(new_gx)} {_fmt(new_gy)} {_fmt(new_gx + vx)} {_fmt(new_gy + vy)}",
                        )
                    else:
                        nx0 = ax0 + (gbb[0] - ax0) * scale
                        ny0 = ay0 + (gbb[1] - ay0) * scale
                        nx1 = ax0 + (gbb[2] - ax0) * scale
                        ny1 = ay0 + (gbb[3] - ay0) * scale
                        child.set("BoundingBox", f"{_fmt(nx0)} {_fmt(ny0)} {_fmt(nx1)} {_fmt(ny1)}")
        elif child.tag == "arrow":
            if do_scale:
                for attr in ("Head3D", "Tail3D", "Center3D", "MajorAxisEnd3D", "MinorAxisEnd3D"):
                    coords = _floats(child.get(attr), 2)
                    if coords:
                        rest = (child.get(attr) or "").split()[2:]
                        tail = (" " + " ".join(rest)) if rest else ""
                        nx = ax0 + (coords[0] - ax0) * scale
                        ny = ay0 + (coords[1] - ay0) * scale
                        child.set(attr, f"{_fmt(nx)} {_fmt(ny)}{tail}")
                abb = _floats(child.get("BoundingBox"), 4)
                if abb:
                    nx0 = ax0 + (abb[0] - ax0) * scale
                    ny0 = ay0 + (abb[1] - ay0) * scale
                    nx1 = ax0 + (abb[2] - ax0) * scale
                    ny1 = ay0 + (abb[3] - ay0) * scale
                    child.set("BoundingBox", f"{_fmt(nx0)} {_fmt(ny0)} {_fmt(nx1)} {_fmt(ny1)}")
        elif child.tag == "curve":
            if do_scale:
                cpts = _floats(child.get("CurvePoints"), 4)
                if cpts and len(cpts) % 2 == 0:
                    scaled_pts: list[str] = []
                    for k in range(0, len(cpts), 2):
                        scaled_pts.append(_fmt(ax0 + (cpts[k] - ax0) * scale))
                        scaled_pts.append(_fmt(ay0 + (cpts[k + 1] - ay0) * scale))
                    child.set("CurvePoints", " ".join(scaled_pts))
                cbb = _floats(child.get("BoundingBox"), 4)
                if cbb:
                    nx0 = ax0 + (cbb[0] - ax0) * scale
                    ny0 = ay0 + (cbb[1] - ay0) * scale
                    nx1 = ax0 + (cbb[2] - ax0) * scale
                    ny1 = ay0 + (cbb[3] - ay0) * scale
                    child.set("BoundingBox", f"{_fmt(nx0)} {_fmt(ny0)} {_fmt(nx1)} {_fmt(ny1)}")
        elif child.tag == "group":
            fragments_styled += _scale_mechanism_group(
                child,
                ax0,
                ay0,
                scale,
                preset,
                is_selection_mode=is_selection_mode,
                handled_frags=handled_frags,
            )

    if do_scale:
        is_cycle_block = _has_mech_tag(grp, ("cycle_block",))
        # 缩放后字宽保持固定，对夹在两同行物种片段之间的 '+' 号按真实视觉外框重新居中（cycle_block 跳过以防误移支路 '+'）
        if not is_cycle_block:
            _recenter_group_plus_signs(grp, preset.label_size, scale)
        child_bb = _children_bbox(grp)
        final_bb = child_bb
        if orig_grp_bb is not None:
            scaled_orig = Rect(
                ax0 + (orig_grp_bb.left - ax0) * scale,
                ay0 + (orig_grp_bb.top - ay0) * scale,
                ax0 + (orig_grp_bb.right - ax0) * scale,
                ay0 + (orig_grp_bb.bottom - ay0) * scale,
            )
            final_bb = scaled_orig if final_bb is None else final_bb.union(scaled_orig)
        if final_bb is not None and (grp.get("BoundingBox") is not None or child_bb is not None):
            grp.set(
                "BoundingBox",
                f"{_fmt(final_bb.left)} {_fmt(final_bb.top)} {_fmt(final_bb.right)} {_fmt(final_bb.bottom)}",
            )
        if is_cycle_block and final_bb is not None and final_bb.left < 36.0 - 0.1:
            _shift_element(grp, 36.0 - final_bb.left, 0.0)

    return fragments_styled


def _frag_visual_x_span(frag: ET.Element, default_fs: float = 10.0) -> tuple[float, float, float] | None:
    """估算片段缩放后的真实视觉水平跨度 (left, right, cy)，兼顾 ChemDraw 导出 BoundingBox 与显式/原生原子标签。"""
    from .tidy import text_width

    xs_l: list[float] = []
    xs_r: list[float] = []
    ys: list[float] = []
    deg: dict[str, int] = {}
    for b in frag.findall("b"):
        for ep in ("B", "E"):
            eid = b.get(ep)
            if eid:
                deg[eid] = deg.get(eid, 0) + 1

    half_d = default_fs * 0.36
    pad_r = default_fs * 0.06
    for n in frag.findall("n"):
        p = _floats(n.get("p"), 2)
        if not p:
            continue
        nx, ny = p[0], p[1]
        xs_l.append(nx - 1.5)
        xs_r.append(nx + 1.5)
        ys.append(ny)
        t = n.find("t")
        if t is not None:
            tbb = _floats(t.get("BoundingBox"), 4)
            if tbb:
                xs_l.append(min(tbb[0], tbb[2]))
                xs_r.append(max(tbb[0], tbb[2]))
            else:
                txt = "".join(t.itertext()).strip()
                if txt:
                    fs = default_fs
                    s0 = t.find("s")
                    if s0 is not None and s0.get("size"):
                        try:
                            fs = float(s0.get("size"))
                        except ValueError:
                            pass
                    w = max(fs * 0.65, text_width(txt, fs))
                    h_f = fs * 0.36
                    p_r = fs * 0.06
                    just = (t.get("LabelJustification") or t.get("LabelAlignment") or "Left").strip()
                    if just == "Right":
                        xs_l.append(nx + h_f - w - p_r)
                        xs_r.append(nx + h_f)
                    elif just == "Center":
                        xs_l.append(nx - w / 2.0)
                        xs_r.append(nx + w / 2.0)
                    else:
                        xs_l.append(nx - h_f)
                        xs_r.append(nx - h_f + w + p_r)
        else:
            elem = (n.get("Element") or "").strip()
            if elem and elem != "6":
                nh = int(n.get("NumHydrogens") or "0") if (n.get("NumHydrogens") or "").isdigit() else 0
                is_iso = deg.get(n.get("id") or "", 0) == 0
                fs_sc = default_fs / 10.0
                if elem == "8" and nh > 0:
                    xs_l.append(nx - 3.9 * fs_sc)
                    xs_r.append(nx + 11.4 * fs_sc)
                elif elem == "35":
                    xs_l.append(nx - 3.4 * fs_sc)
                    xs_r.append(nx + 6.7 * fs_sc)
                else:
                    w = max(default_fs * 0.65, (1 + (1 if nh > 0 else 0) + (1 if nh > 1 else 0)) * default_fs * 0.55)
                    if is_iso:
                        xs_l.append(nx - half_d)
                        xs_r.append(nx - half_d + w + pad_r)
                    else:
                        xs_l.append(nx - w / 2.0)
                        xs_r.append(nx + w / 2.0)
    for gr in frag.findall("graphic"):
        gbb = _floats(gr.get("BoundingBox"), 4)
        if gbb:
            if (gr.get("GraphicType") or "").strip() == "Symbol":
                sym_h = 3.0 * (default_fs / 10.0)
                xs_l.append(gbb[0] - sym_h)
                xs_r.append(gbb[0] + sym_h)
            else:
                xs_l.append(min(gbb[0], gbb[2]))
                xs_r.append(max(gbb[0], gbb[2]))
    if not xs_l or not ys:
        return None
    return min(xs_l), max(xs_r), (min(ys) + max(ys)) / 2.0


def _recenter_group_plus_signs(grp: ET.Element, default_fs: float, scale: float) -> None:
    """将机理组内夹在左右同行片段之间的 '+' 号重新居中于真实视觉空隙中心。"""
    frag_spans: list[tuple[float, float, float]] = []
    for f in grp.findall("fragment"):
        sp = _frag_visual_x_span(f, default_fs=default_fs)
        if sp is not None:
            frag_spans.append(sp)
    if len(frag_spans) < 2:
        return
    arrow_xs: list[tuple[float, float, float]] = []
    for ar in grp.findall("arrow"):
        if (ar.get("LineType") or "").strip() == "Dashed" and not ar.get("ArrowheadHead"):
            continue
        ab = _element_bbox(ar)
        if ab is not None:
            arrow_xs.append((ab.left, ab.right, ab.cy))

    row_tol = max(24.0, 24.0 * scale)
    max_gap = max(80.0, 64.0 * scale)
    for t in grp.findall("t"):
        if _has_mech_tag(t) or "".join(t.itertext()).strip() != "+":
            continue
        tp = _floats(t.get("p"), 2)
        if not tp:
            continue
        px, py = tp[0], tp[1]
        left_cands = [sp for sp in frag_spans if abs(sp[2] - py) <= row_tol and sp[1] <= px + 2.0]
        right_cands = [sp for sp in frag_spans if abs(sp[2] - py) <= row_tol and sp[0] >= px - 2.0]
        if not left_cands or not right_cands:
            continue
        fl = max(left_cands, key=lambda sp: sp[1])
        fr = min(right_cands, key=lambda sp: sp[0])
        if fr[0] <= fl[1] or (fr[0] - fl[1]) > max_gap:
            continue
        has_arrow_between = any(
            abs(acy - py) <= row_tol and fl[1] - 2.0 <= al and ar_r <= fr[0] + 2.0
            for al, ar_r, acy in arrow_xs
        )
        if has_arrow_between:
            continue
        new_px = (fl[1] + fr[0]) / 2.0
        dx = new_px - px
        if abs(dx) > 0.05:
            t.set("p", f"{_fmt(new_px)} {_fmt(py)}")
            tbb = _floats(t.get("BoundingBox"), 4)
            if tbb:
                t.set("BoundingBox", f"{_fmt(tbb[0] + dx)} {_fmt(tbb[1])} {_fmt(tbb[2] + dx)} {_fmt(tbb[3])}")


def _style_fragment(
    frag: ET.Element,
    preset: StylePreset,
    *,
    is_selection_mode: bool,
    fallback_doc_bl: float | None = None,
) -> tuple[bool, Rect | None, Rect | None, float]:
    """对单个 <fragment> 应用质心锚定键长缩放与键参数，返回 (是否有效, 缩放前外框, 缩放后外框, 应用的缩放倍率)。"""
    nodes = frag.findall("n")
    pos: dict[str, tuple[float, float]] = {}
    nodes_by_id: dict[str, ET.Element] = {}
    for n in nodes:
        nid = n.get("id")
        p = _floats(n.get("p"), 2)
        if nid and p:
            pos[nid] = (p[0], p[1])
            nodes_by_id[nid] = n

    old_bbox = _element_bbox(frag) if nodes else None
    new_bbox = old_bbox
    non_partial_lengths: list[float] = []
    regular_lengths: list[float] = []
    bonds = frag.findall("b")
    for b in bonds:
        bid_a = b.get("B") or ""
        bid_b = b.get("E") or ""
        pa = pos.get(bid_a)
        pb = pos.get(bid_b)
        if pa and pb:
            d = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            if d > 0.1 and not _is_mech_partial_bond(b):
                non_partial_lengths.append(d)
                is_expanded_labeled = (
                    fallback_doc_bl is not None
                    and d > 1.30 * fallback_doc_bl
                    and _is_labeled_cdxml_node(nodes_by_id.get(bid_a))
                    and _is_labeled_cdxml_node(nodes_by_id.get(bid_b))
                )
                if not is_expanded_labeled:
                    regular_lengths.append(d)

    scale = 1.0
    if _has_coord_tag(frag) and fallback_doc_bl is not None and fallback_doc_bl > 0.1 and pos:
        scale = preset.bond_length / fallback_doc_bl
    elif regular_lengths and pos:
        scale = preset.bond_length / statistics.median(regular_lengths)
    elif non_partial_lengths and fallback_doc_bl is not None and fallback_doc_bl > 0.1 and pos:
        scale = preset.bond_length / fallback_doc_bl
    elif non_partial_lengths and pos:
        scale = preset.bond_length / statistics.median(non_partial_lengths)
    elif not is_selection_mode and fallback_doc_bl is not None and fallback_doc_bl > 0.1 and len(pos) >= 2:
        scale = preset.bond_length / fallback_doc_bl

    applied_scale = 1.0
    if abs(scale - 1.0) > 1e-4 and pos:
        cx = sum(x for x, _ in pos.values()) / len(pos)
        cy = sum(y for _, y in pos.values()) / len(pos)
        scaled = _scale_fragment_tree(frag, cx, cy, scale)
        if scaled is not None:
            new_bbox = scaled
        applied_scale = scale

    _update_bond_styles(frag, preset, is_selection_mode=is_selection_mode)

    return bool(nodes), old_bbox, new_bbox, applied_scale


def _fmt_rgb_attr(v: float) -> str:
    s = f"{float(v):.4f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _sync_colortable_for_preset(root: ET.Element, preset: StylePreset) -> None:
    """全画布模式下同步自定义色板（如 nature_research_17），同时严禁破坏文档既有元素的显式 color 索引。"""
    if (preset.color_palette_id or "standard_8") == "standard_8":
        return
    palette = preset.get_color_palette()
    if not palette:
        return

    used_colors = {el.get("color") for el in root.iter() if el.get("color") is not None}
    ct = root.find("colortable")
    if ct is None:
        ct = ET.Element("colortable")
        root.insert(0, ct)

    if not used_colors:
        for ch in list(ct):
            ct.remove(ch)
        for c in palette:
            ET.SubElement(
                ct,
                "color",
                {"r": _fmt_rgb_attr(c["r"]), "g": _fmt_rgb_attr(c["g"]), "b": _fmt_rgb_attr(c["b"])},
            )
        return

    existing_rgb: list[tuple[float, float, float]] = []
    for cel in ct.findall("color"):
        try:
            existing_rgb.append(
                (float(cel.get("r") or 0.0), float(cel.get("g") or 0.0), float(cel.get("b") or 0.0))
            )
        except ValueError:
            pass
    for c in palette:
        rgb = (float(c["r"]), float(c["g"]), float(c["b"]))
        already = any(
            abs(rgb[0] - e[0]) < 1e-3 and abs(rgb[1] - e[1]) < 1e-3 and abs(rgb[2] - e[2]) < 1e-3
            for e in existing_rgb
        )
        if not already:
            ET.SubElement(
                ct,
                "color",
                {"r": _fmt_rgb_attr(rgb[0]), "g": _fmt_rgb_attr(rgb[1]), "b": _fmt_rgb_attr(rgb[2])},
            )
            existing_rgb.append(rgb)


def _measured_text_rect(
    t: ET.Element,
    font_map: dict[str, str],
    default_font: str,
    default_size: float,
) -> Rect | None:
    """基于 <t> 的 <s> runs 与字体度量计算真实文本外接矩形（不依赖旧 BoundingBox 缓存）。"""
    tp = _floats(t.get("p"), 2)
    if tp is None:
        return None
    s_els = t.findall("s")
    if not s_els:
        raw_txt = t.text or ""
        if not raw_txt.strip():
            return None
        w, _ = measure_runs([(raw_txt, 0, default_font, default_size)], default_font=default_font, font_size=default_size)
        n_lines = max(1, raw_txt.count("\n") + 1)
        just = (t.get("Justification") or "Left").strip()
        l, top, r, bot = text_bbox_from_baseline(
            tp[0], tp[1], max(4.0, w), default_size, justification=just, n_lines=n_lines
        )
        return Rect(l, top, r, bot)

    raw_txt = "".join(s.text or "" for s in s_els)
    if not raw_txt.strip():
        return None

    run_specs: list[tuple] = []
    max_fs = 0.0
    for s in s_els:
        stxt = s.text or ""
        if not stxt:
            continue
        try:
            sz = float(s.get("size") or default_size)
        except ValueError:
            sz = default_size
        try:
            face = int(s.get("face") or "0")
        except ValueError:
            face = 0
        max_fs = max(max_fs, sz)
        fid = s.get("font")
        fname = font_map.get(fid) if fid else None
        run_specs.append((stxt, face, fname or default_font, sz))

    if not run_specs:
        return None
    eff_fs = max_fs if max_fs > 0.0 else default_size
    w, _ = measure_runs(run_specs, default_font=default_font, font_size=eff_fs)
    n_lines = max(1, raw_txt.count("\n") + 1)
    just = (t.get("Justification") or "Left").strip()
    l, top, r, bot = text_bbox_from_baseline(
        tp[0], tp[1], max(4.0, w), eff_fs, justification=just, n_lines=n_lines
    )
    return Rect(l, top, r, bot)


def _clamp_text_word_wrap_widths(
    root: ET.Element,
    font_map: dict[str, str],
    preset: StylePreset,
) -> None:
    """裁剪超出单页安全右缘的冗余 WordWrapWidth，避免 ChemDraw 裁切折行（同时保留 >= rect.width + 18 pt）。"""
    parent_map = {ch: p for p in root.iter() for ch in p}
    for page in root.iter("page"):
        pbb = _floats(page.get("BoundingBox"), 4)
        cur_pw = (max(pbb[0], pbb[2]) - min(pbb[0], pbb[2])) if pbb else 540.0
        if cur_pw < 100.0:
            cur_pw = 540.0
        safe_right = min(cur_pw, 523.2)
        for t in page.iter("t"):
            raw_ww = t.get("WordWrapWidth")
            if raw_ww is None:
                continue
            parent = parent_map.get(t)
            if parent is not None and parent.tag == "n":
                continue
            if (
                _in_mech_block(t, parent_map)
                or _in_energy_block(t, parent_map)
                or _in_stoich_block(t, parent_map)
                or _has_coord_tag(t)
            ):
                continue
            tp = _floats(t.get("p"), 2)
            if tp is None:
                continue
            try:
                old_ww = float(raw_ww)
            except ValueError:
                continue
            rect = _measured_text_rect(t, font_map, preset.caption_font, preset.caption_size)
            if rect is None:
                continue
            min_ww = rect.width + 18.0
            just = (t.get("Justification") or "Left").strip().lower()
            if just == "center":
                avail_ww = 2.0 * max(0.0, safe_right - tp[0])
                overflows = (tp[0] + 0.5 * old_ww) > safe_right
            elif just == "right":
                avail_ww = max(0.0, tp[0])
                overflows = (tp[0] - old_ww) < 0.0
            else:
                avail_ww = max(0.0, safe_right - tp[0])
                overflows = (tp[0] + old_ww) > safe_right
            if overflows and old_ww > min_ww + 0.5:
                new_ww = max(min_ww, min(old_ww, avail_ww))
                if new_ww < old_ww - 0.05:
                    t.set("WordWrapWidth", _fmt(new_ww))


def _refresh_text_bbox(
    t: ET.Element,
    font_map: dict[str, str],
    default_font: str,
    default_size: float,
) -> None:
    """根据更新后的 <s> runs 与字体度量重算独立 <t BoundingBox> 与 WordWrapWidth（保留原基线 p）。"""
    rect = _measured_text_rect(t, font_map, default_font, default_size)
    if rect is None:
        return
    if t.get("BoundingBox") is not None:
        t.set("BoundingBox", f"{_fmt(rect.left)} {_fmt(rect.top)} {_fmt(rect.right)} {_fmt(rect.bottom)}")
    if t.get("WordWrapWidth") is not None:
        try:
            old_ww = float(t.get("WordWrapWidth") or "0")
        except ValueError:
            old_ww = 0.0
        new_ww = max(old_ww, rect.width + 18.0)
        if new_ww > old_ww + 0.05:
            t.set("WordWrapWidth", _fmt(new_ww))


def _apply_font_to_runs(
    t: ET.Element,
    font_id: str,
    *,
    target_size: float | None = None,
    greek_font_id: str | None = None,
    cjk_font_id: str | None = None,
) -> None:
    """原地更新 <t> 内所有 <s> 的字体（字符级 CJK 分片 + 统一 Times New Roman 斜体 hν，完整保留每段 color 与字号）。"""
    runs = t.findall("s")
    if not runs:
        return

    def _run_needs_split(txt: str) -> bool:
        if greek_font_id is not None and "\u03bd" in txt and txt not in ("\u03bd", "h\u03bd"):
            return True
        if cjk_font_id is not None and _CJK_RUN_RE.search(txt) and not _CJK_RUN_RE.fullmatch(txt):
            return True
        return False

    has_adj_hv = False
    if greek_font_id is not None and len(runs) >= 2:
        for idx in range(len(runs) - 1):
            t1 = runs[idx].text or ""
            t2 = runs[idx + 1].text or ""
            if t1.endswith("h") and t2.startswith("\u03bd"):
                has_adj_hv = True
                break

    needs_split = has_adj_hv or any(_run_needs_split(s.text or "") for s in runs)
    if not needs_split:
        for s in runs:
            txt = s.text or ""
            if greek_font_id is not None and txt in ("\u03bd", "h\u03bd"):
                s.set("font", greek_font_id)
                try:
                    cur_f = int(s.get("face") or "0")
                except ValueError:
                    cur_f = 0
                s.set("face", str(cur_f | FACE_ITALIC))
            elif cjk_font_id is not None and _CJK_RUN_RE.fullmatch(txt):
                s.set("font", cjk_font_id)
            else:
                s.set("font", font_id)
            if target_size is not None:
                s.set("size", _fmt_num(target_size))
        return

    # 保留非 <s> 子元素（如 <objecttag>）在末尾，将混合文本 <s> 按脚本边界拆分为独立字体 run
    other_children = [ch for ch in list(t) if ch.tag != "s"]
    orig_specs: list[tuple[str, int, str, str | None]] = []
    for s in runs:
        txt = s.text or ""
        try:
            f_val = int(s.get("face") or "0")
        except ValueError:
            f_val = 0
        sz = _fmt_num(target_size) if target_size is not None else (s.get("size") or "10")
        orig_specs.append((txt, f_val, sz, s.get("color")))
        t.remove(s)
    for ch in other_children:
        t.remove(ch)

    # 先按同 (sz, col) 合并相邻 runs 以便跨 run 的 h + ν 也能正确合并为 Times New Roman 斜体
    grouped_specs: list[tuple[list[tuple[str, int]], str, str | None]] = []
    for txt, f_val, sz, col in orig_specs:
        if grouped_specs and grouped_specs[-1][1] == sz and grouped_specs[-1][2] == col:
            grouped_specs[-1][0].append((txt, f_val))
        else:
            grouped_specs.append(([(txt, f_val)], sz, col))

    for run_list, sz, col in grouped_specs:
        for seg_txt, seg_face, eff_font in _expand_greek_nu_runs(
            run_list, font_id, greek_font_id, cjk_font_id=cjk_font_id, debold_cjk=False
        ):
            attrs = {"font": str(eff_font), "size": sz, "face": str(seg_face)}
            if col is not None:
                attrs["color"] = col
            el = ET.SubElement(t, "s", attrs)
            el.text = seg_txt
    for ch in other_children:
        t.append(ch)


def _style_text_element(
    t: ET.Element,
    font_id: str,
    target_size: float,
    base_caption_size: float,
    *,
    is_atom_label: bool,
    format_formulas: bool,
    format_italics: bool,
    reset_all_text: bool,
    greek_font_id: str | None = None,
    cjk_font_id: str | None = None,
) -> tuple[bool, bool, bool]:
    """格式化单个 <t> 元素，返回 (是否保留大字号标题, 是否格式化了化学式, 是否斜体化了构型前缀)。

    完整保留多段混合颜色与局部粗体（如 `<s color="2" face="1">Cat: </s><s color="4">Pd(PPh3)4</s>`），
    并按字符脚本边界拆分 CJK 与拉丁字符。
    """
    runs = t.findall("s")
    if is_atom_label:
        for s in runs:
            s.set("font", font_id)
            s.set("size", _fmt_num(target_size))
        return False, False, False

    max_run_size = 0.0
    for s in runs:
        try:
            max_run_size = max(max_run_size, float(s.get("size") or 0.0))
        except ValueError:
            pass

    if not reset_all_text and max_run_size >= max(base_caption_size + 1.5, 13.0):
        # 保护自定义大字号标题（保留字号与内容，仅同步字体名称与脚本分片）
        _apply_font_to_runs(
            t,
            font_id,
            target_size=None,
            greek_font_id=greek_font_id,
            cjk_font_id=cjk_font_id,
        )
        return True, False, False

    raw_text = "".join(s.text or "" for s in runs) if runs else (t.text or "")

    if (format_formulas or format_italics) and raw_text:
        if runs:
            # 按 (color, is_bold, is_underline) 分组连续 runs，既兼容已拆分的上下标/斜体幂等性，又完整保留混合颜色与局部粗体
            groups: list[tuple[str | None, int, list[tuple[str, int]]]] = []
            for s in runs:
                stxt = s.text or ""
                col = s.get("color")
                try:
                    f_val = int(s.get("face") or "0")
                except ValueError:
                    f_val = 0
                base_mask = (FACE_BOLD if (f_val & FACE_BOLD) else 0) | (
                    FACE_UNDERLINE if (f_val & FACE_UNDERLINE) else 0
                )
                if groups and groups[-1][0] == col and groups[-1][1] == base_mask:
                    groups[-1][2].append((stxt, f_val))
                else:
                    groups.append((col, base_mask, [(stxt, f_val)]))
        else:
            groups = [(None, FACE_PLAIN, [(raw_text, FACE_PLAIN)])]

        any_formula = False
        any_italic = False
        any_changed_text = False
        rebuilt_groups: list[tuple[str | None, list[tuple[str, int]]]] = []
        for grp_col, grp_base_face, grp_orig_runs in groups:
            grp_text = "".join(txt for txt, _ in grp_orig_runs)
            if not grp_text:
                continue
            res = rich_runs_detailed(
                grp_text,
                base_face=grp_base_face,
                formulas=format_formulas,
                italics=format_italics,
                formula_mode="explicit",
                debold_cjk=False,
            )
            res_joined = "".join(txt for txt, _ in res.runs)
            if res.has_formula or res.has_italic or res_joined != grp_text:
                any_formula = any_formula or res.has_formula
                any_italic = any_italic or res.has_italic
                any_changed_text = any_changed_text or (res_joined != grp_text)
                rebuilt_groups.append((grp_col, res.runs))
            else:
                rebuilt_groups.append((grp_col, grp_orig_runs))

        if any_formula or any_italic or any_changed_text:
            other_children = [ch for ch in list(t) if ch.tag != "s"]
            for s in list(runs):
                t.remove(s)
            for ch in other_children:
                t.remove(ch)
            t.text = None
            sz_str = _fmt_num(target_size)
            for grp_col, grp_runs in rebuilt_groups:
                runs_to_elements(
                    t,
                    grp_runs,
                    font_id,
                    sz_str,
                    color=grp_col,
                    greek_font_id=greek_font_id,
                    cjk_font_id=cjk_font_id,
                    debold_cjk=False,
                )
            for ch in other_children:
                t.append(ch)
            return False, any_formula, any_italic

    if runs:
        _apply_font_to_runs(
            t,
            font_id,
            target_size=target_size,
            greek_font_id=greek_font_id,
            cjk_font_id=cjk_font_id,
        )
    elif raw_text:
        t.text = None
        runs_to_elements(
            t,
            [(raw_text, FACE_PLAIN)],
            font_id,
            _fmt_num(target_size),
            greek_font_id=greek_font_id,
            cjk_font_id=cjk_font_id,
        )
    return False, False, False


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
        elif sub.tag == "curve":
            cpts = _floats(sub.get("CurvePoints"), 4)
            if cpts and len(cpts) % 2 == 0:
                shifted_pts: list[str] = []
                for k in range(0, len(cpts), 2):
                    shifted_pts.append(_fmt(cpts[k] + dx))
                    shifted_pts.append(_fmt(cpts[k + 1] + dy))
                sub.set("CurvePoints", " ".join(shifted_pts))


def _update_page_bounds_if_needed(
    page: ET.Element,
    margin: float = 36.0,
    *,
    font_map: dict[str, str] | None = None,
    preset: StylePreset | None = None,
    root: ET.Element | None = None,
) -> None:
    """当内容超出当前页面外框时，优先水平居中左移收进单页（严守左缘 >= margin），必要时再扩展 <page> 边界。"""
    content = (
        _live_container_bbox(page, font_map or {}, preset)
        if preset is not None
        else _children_bbox(page)
    ) or _children_bbox(page)
    if content is None:
        return
    pbb = _floats(page.get("BoundingBox"), 4)
    if not pbb:
        return
    cur_pw = max(pbb[0], pbb[2]) - min(pbb[0], pbb[2])
    cur_ph = max(pbb[1], pbb[3]) - min(pbb[1], pbb[3])
    if cur_pw <= 1.0 or cur_ph <= 1.0:
        return
    # 若内容宽度可放入单页（<= cur_pw - margin）但右侧溢出且左侧有余量，先左移居中收进单页（严守 left >= margin）
    right_pad = min(margin, 18.0)
    if content.right > cur_pw - right_pad and content.left > margin + 0.5 and content.width <= cur_pw - margin + 0.5:
        target_left = max(margin, (cur_pw - content.width) / 2.0)
        if target_left + content.width > cur_pw - right_pad:
            target_left = max(margin, cur_pw - right_pad - content.width)
        dx_shift = target_left - content.left
        if dx_shift < -0.5:
            for ch in page:
                if ch.tag in _DRAWABLE_TAGS:
                    _shift_element(ch, dx_shift, 0.0)
            content = content.moved(dx_shift, 0.0)

    # 当全画布放大后右缘落在 [514, 552] pt（接近 A4 36pt 打印边距 523.2pt）时，
    # 同步收窄水平打印边距 PrintMargins="18 36 18 36"（A4 可印宽 559.2pt），防止 ChemDraw 将最右端原子标签折行或拆分 WidthPages="2"
    if root is not None and 514.0 < content.right <= 552.0:
        root.set("PrintMargins", "18 36 18 36")

    # 只要右缘仍在当前页面宽 cur_pw 内（不强行多加 36pt 导致海报宽越界拆分为 WidthPages="2"），保持单页
    need_w = content.right if content.right <= cur_pw + 0.5 else (content.right + margin)
    need_h = content.bottom + margin
    if need_w <= cur_pw + 0.5 and need_h <= cur_ph + 0.5:
        return
    if (page.get("DrawingSpace") or "").strip().lower() == "poster":
        new_w = max(cur_pw, float(math.ceil(need_w)))
        new_h = max(cur_ph, float(math.ceil(need_h)))
        page.set("Width", _fmt_num(new_w))
        page.set("Height", _fmt_num(new_h))
        page.set("BoundingBox", f"0 0 {_fmt(new_w)} {_fmt(new_h)}")
        return
    try:
        cur_wp = max(1, int(page.get("WidthPages") or "1"))
    except ValueError:
        cur_wp = 1
    try:
        cur_hp = max(1, int(page.get("HeightPages") or "1"))
    except ValueError:
        cur_hp = 1
    single_w = cur_pw / cur_wp
    single_h = cur_ph / cur_hp
    new_wp = max(cur_wp, int(math.ceil(need_w / single_w))) if single_w > 1.0 else cur_wp
    new_hp = max(cur_hp, int(math.ceil(need_h / single_h))) if single_h > 1.0 else cur_hp
    if new_wp > cur_wp or new_hp > cur_hp:
        if page.get("WidthPages") is not None or new_wp > 1:
            page.set("WidthPages", str(new_wp))
        if page.get("HeightPages") is not None or new_hp > 1:
            page.set("HeightPages", str(new_hp))
        page.set("BoundingBox", f"0 0 {_fmt(new_wp * single_w)} {_fmt(new_hp * single_h)}")


def _is_vertically_stacked(pre_above: Rect, pre_below: Rect) -> bool:
    """判定两顶层 <group> 在缩放前是否属于上下堆叠面板（而非同行左右并排结构）。"""
    if pre_below.top >= pre_above.bottom - 6.0:
        return True
    horiz_overlap = min(pre_below.right, pre_above.right) > max(pre_below.left, pre_above.left)
    return horiz_overlap and pre_below.top > pre_above.top + 10.0


def _live_container_bbox_with_defaults(
    container: ET.Element,
    font_map: dict[str, str],
    default_font: str,
    default_size: float,
) -> Rect | None:
    """按最新子节点与真实文本度量汇总容器外框（忽略陈旧 <group BoundingBox> 缓存）。"""
    box: Rect | None = None
    for ch in container:
        if ch.tag not in _DRAWABLE_TAGS:
            continue
        if ch.tag == "t":
            cb = _measured_text_rect(ch, font_map, default_font, default_size) or _element_bbox(ch)
        elif ch.tag == "group":
            cb = _live_container_bbox_with_defaults(ch, font_map, default_font, default_size) or _element_bbox(ch)
        else:
            cb = _element_bbox(ch)
        if cb is not None:
            box = cb if box is None else box.union(cb)
    return box


def _live_container_bbox(
    container: ET.Element,
    font_map: dict[str, str],
    preset: StylePreset,
) -> Rect | None:
    """按最新子节点与真实文本度量汇总容器外框（忽略陈旧 <group BoundingBox> 缓存）。"""
    return _live_container_bbox_with_defaults(container, font_map, preset.caption_font, preset.caption_size)


def normalize_bloated_page_width_pages(
    root: ET.Element,
    *,
    font_map: dict[str, str] | None = None,
    preset: StylePreset | None = None,
) -> None:
    """将全文档 <page> 上虚胖的 WidthPages>1 归一化为 WidthPages='1'，避免继承历史误扩页属性。"""
    fmap = font_map
    if fmap is None:
        fmap = {
            str(f.get("id")): str(f.get("name") or "Arial")
            for f in root.findall("./fonttable/font")
            if f.get("id")
        }
    default_font = (
        preset.caption_font
        if preset is not None
        else (fmap.get(str(root.get("CaptionFont") or "3"), "Arial") or "Arial")
    )
    if preset is not None:
        default_size = preset.caption_size
    else:
        try:
            default_size = float(root.get("CaptionSize") or 10.0)
        except ValueError:
            default_size = 10.0

    for page in root.iter("page"):
        raw_wp = page.get("WidthPages")
        if raw_wp is None:
            continue
        try:
            cur_wp = int(raw_wp)
        except ValueError:
            continue
        if cur_wp <= 1:
            continue

        content = _live_container_bbox_with_defaults(page, fmap, default_font, default_size) or _children_bbox(page)
        if content is None:
            continue

        pbb = _floats(page.get("BoundingBox"), 4)
        cur_pw = (max(pbb[0], pbb[2]) - min(pbb[0], pbb[2])) if pbb else 0.0
        cur_ph = (max(pbb[1], pbb[3]) - min(pbb[1], pbb[3])) if pbb else 0.0
        if cur_pw <= 1.0:
            try:
                cur_pw = float(page.get("Width") or 0.0)
            except ValueError:
                cur_pw = 0.0
        if cur_ph <= 1.0:
            try:
                cur_ph = float(page.get("Height") or 0.0)
            except ValueError:
                cur_ph = 0.0
        if cur_pw <= 1.0:
            continue

        ds = (page.get("DrawingSpace") or "").strip().lower()
        if ds == "poster":
            if content.width <= 504.0 + 0.5 and content.right <= max(cur_pw, 540.0) + 0.5:
                page.set("WidthPages", "1")
                single_guess = 523.2 if abs(cur_ph - 769.8) <= 5.0 else 540.0
                if content.right <= single_guess + 0.5 and cur_pw > single_guess + 0.5:
                    if page.get("Width") is not None:
                        page.set("Width", _fmt_num(single_guess))
                    if pbb and cur_ph > 1.0:
                        page.set("BoundingBox", f"0 0 {_fmt(single_guess)} {_fmt(cur_ph)}")
        else:
            single_w = cur_pw / cur_wp
            if single_w > 1.0 and content.right <= single_w + 0.5:
                page.set("WidthPages", "1")
                if page.get("Width") is not None:
                    page.set("Width", _fmt_num(single_w))
                if pbb and cur_ph > 1.0:
                    page.set("BoundingBox", f"0 0 {_fmt(single_w)} {_fmt(cur_ph)}")


def _expand_stoich_group_width(
    stoich_grp: ET.Element,
    target_w: float,
    font_map: dict[str, str],
    preset: StylePreset,
) -> Rect | None:
    """将 ChemChat_Stoich 三线表横向平滑延展至 target_w，同步展宽 <graphic> 与 ChemDraw SupersededBy 关联 <arrow>，并几何展开列锚点。"""
    h_graphics: list[tuple[ET.Element, list[float]]] = []
    h_arrows: list[tuple[ET.Element, float, float, float]] = []
    for gr in stoich_grp.findall("graphic"):
        if (gr.get("GraphicType") or "").strip() != "Line":
            continue
        bb = _floats(gr.get("BoundingBox"), 4)
        if bb and abs(bb[3] - bb[1]) <= 0.5:
            h_graphics.append((gr, bb))
    for ar in stoich_grp.findall("arrow"):
        h3 = _floats(ar.get("Head3D"), 2)
        t3 = _floats(ar.get("Tail3D"), 2)
        if h3 and t3 and abs(h3[1] - t3[1]) <= 0.5:
            h_arrows.append((ar, min(h3[0], t3[0]), max(h3[0], t3[0]), 0.5 * (h3[1] + t3[1])))
        else:
            abb = _floats(ar.get("BoundingBox"), 4)
            if abb and abs(abb[3] - abb[1]) <= 0.5:
                h_arrows.append((ar, min(abb[0], abb[2]), max(abb[0], abb[2]), 0.5 * (abb[1] + abb[3])))

    if not h_graphics and not h_arrows:
        return _live_container_bbox(stoich_grp, font_map, preset) or _element_bbox(stoich_grp)

    xs_left = [min(bb[0], bb[2]) for _, bb in h_graphics] + [x0 for _, x0, _, _ in h_arrows]
    xs_right = [max(bb[0], bb[2]) for _, bb in h_graphics] + [x1 for _, _, x1, _ in h_arrows]
    ys_all = [0.5 * (bb[1] + bb[3]) for _, bb in h_graphics] + [y for _, _, _, y in h_arrows]
    old_left, old_right = min(xs_left), max(xs_right)
    top_rule_y, bot_rule_y = min(ys_all), max(ys_all)
    old_w = old_right - old_left
    delta_w = target_w - old_w
    if delta_w <= 0.5:
        return _live_container_bbox(stoich_grp, font_map, preset) or _element_bbox(stoich_grp)

    for gr, bb in h_graphics:
        x0, x1 = (bb[0], bb[2]) if bb[0] <= bb[2] else (bb[2], bb[0])
        gr.set("BoundingBox", f"{_fmt(x0)} {_fmt(bb[1])} {_fmt(x1 + delta_w)} {_fmt(bb[3])}")

    for ar, x0, x1, _ in h_arrows:
        h3 = _floats(ar.get("Head3D"), 2)
        t3 = _floats(ar.get("Tail3D"), 2)
        if h3 and t3:
            if h3[0] >= t3[0]:
                rest = (ar.get("Head3D") or "").split()[2:]
                tail_s = (" " + " ".join(rest)) if rest else ""
                ar.set("Head3D", f"{_fmt(h3[0] + delta_w)} {_fmt(h3[1])}{tail_s}")
            else:
                rest = (ar.get("Tail3D") or "").split()[2:]
                tail_s = (" " + " ".join(rest)) if rest else ""
                ar.set("Tail3D", f"{_fmt(t3[0] + delta_w)} {_fmt(t3[1])}{tail_s}")
        abb = _floats(ar.get("BoundingBox"), 4)
        if abb:
            ax0, ax1 = (abb[0], abb[2]) if abb[0] <= abb[2] else (abb[2], abb[0])
            ar.set("BoundingBox", f"{_fmt(ax0)} {_fmt(abb[1])} {_fmt(ax1 + delta_w)} {_fmt(abb[3])}")

    # 几何识别表内表头与数据单元格（不依赖可能被 ChemDraw 剥离的 objecttag Value 属性）
    col_buckets: dict[float, list[ET.Element]] = {}
    for t in stoich_grp.findall("t"):
        tp = _floats(t.get("p"), 2)
        if tp is None:
            continue
        if not (top_rule_y + 1.0 < tp[1] < bot_rule_y - 1.0):
            continue
        x_key = round(tp[0], 1)
        matched_key = next((k for k in col_buckets if abs(k - x_key) <= 2.0), None)
        if matched_key is None:
            col_buckets[x_key] = [t]
        else:
            col_buckets[matched_key].append(t)

    sorted_keys = sorted(col_buckets.keys())
    n_cols = len(sorted_keys)
    if n_cols >= 2:
        for ci, xk in enumerate(sorted_keys):
            shift_x = delta_w * (ci / float(n_cols - 1))
            if shift_x > 0.05:
                for t in col_buckets[xk]:
                    _shift_element(t, shift_x, 0.0)

    new_bb = _live_container_bbox(stoich_grp, font_map, preset) or _element_bbox(stoich_grp)
    if new_bb is not None and stoich_grp.get("BoundingBox") is not None:
        stoich_grp.set(
            "BoundingBox",
            f"{_fmt(new_bb.left)} {_fmt(new_bb.top)} {_fmt(new_bb.right)} {_fmt(new_bb.bottom)}",
        )
    return new_bb


def _tighten_scheme_group_width(
    scheme_grp: ET.Element,
    excess: float,
    font_map: dict[str, str],
    preset: StylePreset,
) -> Rect | None:
    """当放大至 Wiley 等宽样式后反应式略超 A4 单页宽时，温和回收箭头两侧与反应物间的富余横向留白（严守 >= 6 pt 净空）。"""
    if excess <= 0.5:
        return _live_container_bbox(scheme_grp, font_map, preset) or _element_bbox(scheme_grp)
    arrows = [
        ar for ar in scheme_grp.findall("arrow")
        if not _has_mech_tag(ar) and not _has_energy_tag(ar) and not _has_stoich_tag(ar)
    ]
    if len(arrows) != 1:
        return _live_container_bbox(scheme_grp, font_map, preset) or _element_bbox(scheme_grp)
    ar = arrows[0]
    ab = _element_bbox(ar)
    if ab is None:
        return _live_container_bbox(scheme_grp, font_map, preset) or _element_bbox(scheme_grp)

    # 收集箭头附着条件文本以算有效箭头左右边界
    all_frags = scheme_grp.findall("fragment")
    frag_boxes = [b for f in all_frags if (b := _element_bbox(f)) is not None]
    cond_ts = _arrow_attached_texts_for_bbox(scheme_grp, ab, set(scheme_grp), frag_boxes=frag_boxes)
    ar_eff_l, ar_eff_r = ab.left, ab.right
    for ct in cond_ts:
        cr = _measured_text_rect(ct, font_map, preset.caption_font, preset.condition_size) or _element_bbox(ct)
        if cr is not None:
            ar_eff_l = min(ar_eff_l, cr.left)
            ar_eff_r = max(ar_eff_r, cr.right)

    left_els: list[ET.Element] = []
    right_els: list[ET.Element] = []
    left_max_r = -1e9
    right_min_l = 1e9
    cond_set = set(cond_ts)
    for ch in scheme_grp:
        if ch is ar or ch in cond_set or ch.tag == "objecttag":
            continue
        if ch.tag == "graphic" and ch.get("SupersededBy") == ar.get("id"):
            continue
        cb = (
            _measured_text_rect(ch, font_map, preset.caption_font, preset.caption_size)
            if ch.tag == "t" else _element_bbox(ch)
        )
        if cb is None:
            continue
        if cb.cx < ab.cx:
            left_els.append(ch)
            left_max_r = max(left_max_r, cb.right)
        else:
            right_els.append(ch)
            right_min_l = min(right_min_l, cb.left)

    if not left_els or not right_els:
        return _live_container_bbox(scheme_grp, font_map, preset) or _element_bbox(scheme_grp)

    safe_gap = 6.5
    slack_l = max(0.0, (ar_eff_l - left_max_r) - safe_gap)
    slack_r = max(0.0, (right_min_l - ar_eff_r) - safe_gap)
    cut_l = min(slack_l, excess * 0.5)
    cut_r = min(slack_r, excess - cut_l)
    if cut_l + cut_r < excess and slack_l > cut_l:
        cut_l = min(slack_l, excess - cut_r)

    # 若外部留白仍不足，温和回收箭头自身相对条件文本的富余长度（严守条件文本两侧 >= 4.0 pt 净空，箭头 >= 48 pt）
    rem_excess = excess - (cut_l + cut_r)
    trim_ar = 0.0
    if rem_excess > 0.25:
        cond_rects = [
            cr
            for ct in cond_ts
            if (cr := (_measured_text_rect(ct, font_map, preset.caption_font, preset.condition_size) or _element_bbox(ct))) is not None
        ]
        cur_ar_w = ab.right - ab.left
        if cond_rects:
            cond_span = max(r.right for r in cond_rects) - min(r.left for r in cond_rects)
            need_ar_w = max(48.0, cond_span + 8.0)
        else:
            need_ar_w = 48.0
        trim_ar = min(max(0.0, cur_ar_w - need_ar_w), rem_excess)

    if cut_l > 0.25:
        _shift_element(ar, -cut_l, 0.0)
        for ct in cond_ts:
            _shift_element(ct, -cut_l, 0.0)
        for ch in scheme_grp:
            if ch.tag == "graphic" and ch.get("SupersededBy") == ar.get("id"):
                _shift_element(ch, -cut_l, 0.0)
    if trim_ar > 0.25:
        h3 = _floats(ar.get("Head3D"), 2)
        t3 = _floats(ar.get("Tail3D"), 2)
        if h3 and t3:
            if h3[0] >= t3[0]:
                rest = (ar.get("Head3D") or "").split()[2:]
                tail = (" " + " ".join(rest)) if rest else ""
                ar.set("Head3D", f"{_fmt(h3[0] - trim_ar)} {_fmt(h3[1])}{tail}")
            else:
                rest = (ar.get("Tail3D") or "").split()[2:]
                tail = (" " + " ".join(rest)) if rest else ""
                ar.set("Tail3D", f"{_fmt(t3[0] - trim_ar)} {_fmt(t3[1])}{tail}")
        abb = _floats(ar.get("BoundingBox"), 4)
        if abb:
            ax0, ax1 = (abb[0], abb[2]) if abb[0] <= abb[2] else (abb[2], abb[0])
            ar.set("BoundingBox", f"{_fmt(ax0)} {_fmt(abb[1])} {_fmt(ax1 - trim_ar)} {_fmt(abb[3])}")
        for ch in scheme_grp:
            if ch.tag == "graphic" and ch.get("SupersededBy") == ar.get("id"):
                gbb = _floats(ch.get("BoundingBox"), 4)
                if gbb:
                    gx0, gx1 = (gbb[0], gbb[2]) if gbb[0] <= gbb[2] else (gbb[2], gbb[0])
                    ch.set("BoundingBox", f"{_fmt(gx0)} {_fmt(gbb[1])} {_fmt(gx1 - trim_ar)} {_fmt(gbb[3])}")
        for ct in cond_ts:
            _shift_element(ct, -0.5 * trim_ar, 0.0)
    total_r_shift = cut_l + cut_r + trim_ar
    if total_r_shift > 0.25:
        for rel in right_els:
            _shift_element(rel, -total_r_shift, 0.0)

    new_bb = _live_container_bbox(scheme_grp, font_map, preset) or _element_bbox(scheme_grp)
    if new_bb is not None and scheme_grp.get("BoundingBox") is not None:
        scheme_grp.set(
            "BoundingBox",
            f"{_fmt(new_bb.left)} {_fmt(new_bb.top)} {_fmt(new_bb.right)} {_fmt(new_bb.bottom)}",
        )
    return new_bb


def _standalone_frag_visual_bbox(frag: ET.Element, preset: StylePreset) -> Rect | None:
    """估算独立 <fragment> 的完整视觉外框（包含原节点外框与外显原子标签水平/垂直余量）。"""
    bb = _element_bbox(frag)
    if bb is None:
        return None
    left, top, right, bottom = bb.left, bb.top, bb.right, bb.bottom
    span = _frag_visual_x_span(frag, default_fs=preset.label_size)
    if span is not None:
        left = min(left, span[0])
        right = max(right, span[1])
    v_pad = max(4.5, 0.55 * preset.label_size)
    for n in frag.findall("n"):
        p = _floats(n.get("p"), 2)
        if not p:
            continue
        has_lbl = (n.find("t") is not None) or ((n.get("Element") or "6").strip() != "6")
        if has_lbl:
            top = min(top, p[1] - v_pad)
            bottom = max(bottom, p[1] + v_pad)
    return Rect(left, top, right, bottom)


def _reflow_scattered_standalone_fragments(
    root: ET.Element,
    targets: set[ET.Element],
    preset: StylePreset,
    font_map: dict[str, str],
) -> int:
    """对无反应箭头/无结构化图件标签且存在大片死空白的散落独立多分子画布执行紧凑网格重排。

    严格白名单守卫：
      1. <page> 内无 <arrow>、<scheme>、<curve>、<graphic>，且无 ChemChat_Mech/Coord/Energy/Stoich 标签；
      2. 顶层可独立排版单元（<fragment>+附属下方标题 <t>，或仅含单个 <fragment>+标题的 <group>）数量在 [2, 24]；
      3. 必须满足低填充率（fill_ratio < 0.22）+ 明显散落空隙特征，且显式排除已规整的对齐网格（如底物拓展表）。
    返回被重排的单元数量。
    """
    forbidden_tags = frozenset({MECH_TAG_NAME, COORD_TAG_NAME, ENERGY_TAG_NAME, STOICH_TAG_NAME})
    total_reflowed = 0

    for page in root.iter("page"):
        # 1. 白名单硬守卫：排除一切反应式、机理、配位、自由能、投料表及带图形/曲线的结构化画布
        if (
            page.find(".//arrow") is not None
            or page.find(".//scheme") is not None
            or page.find(".//curve") is not None
            or page.find(".//graphic") is not None
        ):
            continue
        if any(ot.get("Name") in forbidden_tags for ot in page.iter("objecttag")):
            continue

        direct_drawables = [ch for ch in page if ch.tag in _DRAWABLE_TAGS]
        if not direct_drawables or any(ch not in targets for ch in direct_drawables):
            continue

        # 2. 收集顶层独立分子单元（直接 <fragment> 或仅含单 <fragment>+标题 <t> 的 <group>）与直接 <t>
        raw_units: list[dict] = []
        direct_texts: list[tuple[ET.Element, Rect]] = []
        unsupported = False
        for ch in direct_drawables:
            if ch.tag == "fragment":
                fbb = _standalone_frag_visual_bbox(ch, preset)
                if fbb is None:
                    unsupported = True
                    break
                raw_units.append({"kind": "frag", "host": ch, "elements": [ch], "frag_bbox": fbb, "bbox": fbb})
            elif ch.tag == "group":
                # 仅接受“单个顶层 fragment + 可选标题 <t>”的简单分子组；排除嵌套多分子/外层容器组（如底物表）
                sub_groups = ch.findall("group")
                sub_frags = ch.findall("fragment")
                other_draw = [
                    sub for sub in ch
                    if sub.tag in _DRAWABLE_TAGS and sub.tag not in ("fragment", "t")
                ]
                if sub_groups or len(sub_frags) != 1 or other_draw:
                    unsupported = True
                    break
                fbb = _standalone_frag_visual_bbox(sub_frags[0], preset)
                gbb = _live_container_bbox(ch, font_map, preset) or _element_bbox(ch)
                if fbb is None or gbb is None:
                    unsupported = True
                    break
                ubb = fbb.union(gbb)
                raw_units.append({"kind": "group", "host": ch, "elements": [ch], "frag_bbox": fbb, "bbox": ubb})
            elif ch.tag == "t":
                raw_txt = "".join(ch.itertext()).strip()
                if not raw_txt:
                    continue
                if raw_txt in ("+", "=", "->", "→", "⇌"):
                    unsupported = True
                    break
                tbb = _measured_text_rect(ch, font_map, preset.caption_font, preset.caption_size) or _element_bbox(ch)
                if tbb is None:
                    unsupported = True
                    break
                direct_texts.append((ch, tbb))
            else:
                unsupported = True
                break

        if unsupported or not (2 <= len(raw_units) <= 24):
            continue

        # 绑定直接 <t> 标题至其正上方的直接 <fragment>（若存在无法明确归属的游离文本则跳过，避免破坏页面说明文字）
        frag_unit_indices = [idx for idx, u in enumerate(raw_units) if u["kind"] == "frag"]
        if direct_texts:
            if not frag_unit_indices:
                continue
            max_cap_vgap = max(48.0, 3.2 * preset.bond_length)
            unmatched_text = False
            # 按 y 从上到下顺序绑定，支持双行标题链式紧随
            for t_el, tbb in sorted(direct_texts, key=lambda pair: pair[1].top):
                best_idx: int | None = None
                best_score = float("inf")
                for uidx in frag_unit_indices:
                    u = raw_units[uidx]
                    cur_bb: Rect = u["bbox"]
                    fbb: Rect = u["frag_bbox"]
                    if tbb.top < fbb.top - 4.0:
                        continue
                    vgap = tbb.top - cur_bb.bottom
                    if vgap > max_cap_vgap:
                        continue
                    h_tol = max(36.0, 0.75 * max(fbb.width, tbb.width))
                    hdist = abs(tbb.cx - fbb.cx)
                    if hdist > h_tol:
                        continue
                    score = max(0.0, vgap) + 0.35 * hdist
                    if score < best_score:
                        best_score = score
                        best_idx = uidx
                if best_idx is None:
                    unmatched_text = True
                    break
                raw_units[best_idx]["elements"].append(t_el)
                raw_units[best_idx]["bbox"] = raw_units[best_idx]["bbox"].union(tbb)
            if unmatched_text:
                continue

        # 3. 判定是否确实为“散落大片死空白画布”，并显式排除已规整的对齐网格
        overall: Rect | None = None
        sum_area = 0.0
        for u in raw_units:
            bb: Rect = u["bbox"]
            overall = bb if overall is None else overall.union(bb)
            sum_area += max(1.0, bb.width) * max(1.0, bb.height)
        if overall is None:
            continue

        overall_area = max(1.0, overall.width) * max(1.0, overall.height)
        fill_ratio = sum_area / overall_area
        if fill_ratio >= 0.22:
            continue

        median_h = statistics.median(u["bbox"].height for u in raw_units)
        median_w = statistics.median(u["bbox"].width for u in raw_units)
        row_tol = max(28.0, 0.55 * median_h)

        # 按 y 聚类视觉行
        ordered_by_y = sorted(raw_units, key=lambda u: (u["bbox"].cy, u["bbox"].left))
        rows: list[list[dict]] = []
        for u in ordered_by_y:
            bb = u["bbox"]
            placed_in_row = False
            for row in rows:
                r_top = min(x["bbox"].top for x in row)
                r_bot = max(x["bbox"].bottom for x in row)
                r_cy = sum(x["bbox"].cy for x in row) / len(row)
                v_overlap = min(bb.bottom, r_bot) > max(bb.top, r_top) - 0.20 * median_h
                if v_overlap or abs(bb.cy - r_cy) <= row_tol:
                    row.append(u)
                    placed_in_row = True
                    break
            if not placed_in_row:
                rows.append([u])

        for row in rows:
            row.sort(key=lambda u: u["bbox"].left)
        rows.sort(key=lambda r: min(x["bbox"].top for x in r))

        row_spans = [
            (min(x["bbox"].top for x in r), max(x["bbox"].bottom for x in r))
            for r in rows
        ]
        row_gaps = [row_spans[i + 1][0] - row_spans[i][1] for i in range(len(row_spans) - 1)]
        max_row_gap = max(row_gaps) if row_gaps else 0.0

        # 显式排除已规整的网格（行间距均匀 <= 2.0 * median_h 且各列/末行居中对齐）
        if len(rows) >= 2 and all(g <= 2.0 * median_h + 1e-3 for g in row_gaps):
            uniform_gaps = (len(row_gaps) <= 1) or ((max(row_gaps) - min(row_gaps)) <= max(24.0, 0.5 * median_h))
            if uniform_gaps:
                ref_row = max(rows, key=len)
                ref_cxs = [x["bbox"].cx for x in ref_row]
                ref_mid_x = 0.5 * (ref_row[0]["bbox"].left + ref_row[-1]["bbox"].right)
                col_tol = max(18.0, 0.35 * median_w)
                cols_aligned = True
                for r_idx, row in enumerate(rows):
                    if row is ref_row:
                        continue
                    all_match_col = all(any(abs(x["bbox"].cx - rcx) <= col_tol for rcx in ref_cxs) for x in row)
                    if all_match_col:
                        continue
                    is_centered_last = (
                        r_idx == len(rows) - 1
                        and len(row) < len(ref_row)
                        and abs(0.5 * (row[0]["bbox"].left + row[-1]["bbox"].right) - ref_mid_x) <= 20.0
                    )
                    if not is_centered_last:
                        cols_aligned = False
                        break
                if cols_aligned:
                    continue

        # 计算行内最大水平空隙与是否存在孤悬偏离行
        max_col_gap = 0.0
        for row in rows:
            for i in range(len(row) - 1):
                max_col_gap = max(max_col_gap, row[i + 1]["bbox"].left - row[i]["bbox"].right)

        has_huge_row_gap = max_row_gap > max(90.0, 2.2 * median_h)
        has_huge_col_gap = max_col_gap > max(120.0, 2.2 * median_w)
        has_isolated_floating = False
        if len(rows) >= 2:
            for r_idx, row in enumerate(rows):
                if len(row) != 1:
                    continue
                u = row[0]
                if u["bbox"].left <= 120.0:
                    continue
                other_units = [x for oi, orow in enumerate(rows) if oi != r_idx for x in orow]
                other_cxs = [x["bbox"].cx for x in other_units]
                other_mid_x = 0.5 * (
                    min(x["bbox"].left for x in other_units) + max(x["bbox"].right for x in other_units)
                )
                horiz_detached = (
                    all(abs(u["bbox"].cx - ocx) > max(24.0, 0.40 * median_w) for ocx in other_cxs)
                    and abs(u["bbox"].cx - other_mid_x) > 24.0
                )
                adj_gaps = []
                if r_idx > 0:
                    adj_gaps.append(row_gaps[r_idx - 1])
                if r_idx < len(row_gaps):
                    adj_gaps.append(row_gaps[r_idx])
                vert_detached = bool(adj_gaps) and max(adj_gaps) > max(60.0, 1.5 * median_h)
                if horiz_detached or vert_detached:
                    has_isolated_floating = True
                    break

        if not (has_huge_row_gap or has_huge_col_gap or has_isolated_floating):
            continue

        # 4. 复用 placement.choose_cols + pack_rects 执行紧凑网格重排
        ordered_units = [u for row in rows for u in row]
        sizes = [(u["bbox"].width, u["bbox"].height) for u in ordered_units]
        page_w = 540.0
        page_h = 720.0
        margin = 36.0
        col_gap = max(28.0, 1.8 * preset.bond_length)
        row_gap = max(24.0, 1.6 * preset.bond_length)

        def _pack(c: int):
            return pack_rects(
                sizes,
                c,
                page_w=page_w,
                margin=margin,
                origin_y=margin,
                gap_x=col_gap,
                gap_y=row_gap,
                center=True,
            )

        cols = choose_cols(len(sizes), _pack, page_w, page_h, margin)
        plan = _pack(cols)
        while cols > 1 and (
            plan.content.width > 504.0 - 0.5
            or plan.content.left < margin - 0.5
            or plan.content.right > page_w - 18.0 + 0.5
            or fatal_layout_violations(
                find_violations([pl.rect for pl in plan.placed], page_w, max(page_h, plan.content.bottom + margin))
            )
        ):
            cols -= 1
            plan = _pack(cols)

        # 应用位移（保留 pack_rects 水平居中列位，同行内按分子结构中心线对齐且保障零垂直碰撞），并同步刷新父 <group BoundingBox>
        cols_eff = max(1, plan.cols)
        cur_row_top = margin
        for r_start in range(0, len(plan.placed), cols_eff):
            row_pls = plan.placed[r_start : r_start + cols_eff]
            row_up = max(
                ordered_units[pl.index]["frag_bbox"].cy - ordered_units[pl.index]["bbox"].top
                for pl in row_pls
            )
            row_down = max(
                ordered_units[pl.index]["bbox"].bottom - ordered_units[pl.index]["frag_bbox"].cy
                for pl in row_pls
            )
            target_frag_cy = cur_row_top + row_up
            for pl in row_pls:
                u = ordered_units[pl.index]
                dx = pl.rect.left - u["bbox"].left
                dy = target_frag_cy - u["frag_bbox"].cy
                for el in u["elements"]:
                    _shift_element(el, dx, dy)
                    if el.tag == "group":
                        lbb = _live_container_bbox(el, font_map, preset) or _element_bbox(el)
                        if lbb is not None and el.get("BoundingBox") is not None:
                            el.set(
                                "BoundingBox",
                                f"{_fmt(lbb.left)} {_fmt(lbb.top)} {_fmt(lbb.right)} {_fmt(lbb.bottom)}",
                            )
            cur_row_top += row_up + row_down + row_gap

        # 保障重排后左缘 >= 36.0 pt 且页面收敛为单宽页
        live_page_bb = _live_container_bbox(page, font_map, preset) or _children_bbox(page)
        if live_page_bb is not None:
            if live_page_bb.left < margin - 0.1:
                sx = margin - live_page_bb.left
                for ch in page:
                    if ch.tag in _DRAWABLE_TAGS:
                        _shift_element(ch, sx, 0.0)
                live_page_bb = live_page_bb.moved(sx, 0.0)
            if live_page_bb.right <= page_w + 0.5:
                if page.get("WidthPages") is not None:
                    page.set("WidthPages", "1")
                new_ph = max(page_h, float(math.ceil(live_page_bb.bottom + margin)))
                if page.get("HeightPages") is not None:
                    page.set("HeightPages", str(max(1, int(math.ceil(new_ph / page_h)))))
                if page.get("BoundingBox") is not None:
                    page.set("BoundingBox", f"0 0 {_fmt(page_w)} {_fmt(new_ph)}")
                if page.get("Width") is not None:
                    page.set("Width", _fmt_num(page_w))
                if page.get("Height") is not None:
                    page.set("Height", _fmt_num(new_ph))

        total_reflowed += len(ordered_units)

    return total_reflowed


def _align_mixed_scheme_and_stoich_groups(
    root: ET.Element,
    font_map: dict[str, str],
    preset: StylePreset,
    *,
    min_left: float = 36.0,
) -> None:
    """混合画布（反应式 + 下方投料表）样式切换后对齐锁死：scheme_width <= table_width <= single_pw 且单页 WidthPages=1。"""
    for page in root.iter("page"):
        top_groups = page.findall("group")
        stoich_groups = [g for g in top_groups if _has_stoich_tag(g)]
        scheme_groups = [g for g in top_groups if not _has_stoich_tag(g) and not _has_energy_tag(g)]
        if not stoich_groups or not scheme_groups:
            continue

        pbb = _floats(page.get("BoundingBox"), 4)
        cur_pw = (max(pbb[0], pbb[2]) - min(pbb[0], pbb[2])) if pbb else 540.0
        cur_ph = (max(pbb[1], pbb[3]) - min(pbb[1], pbb[3])) if pbb else 720.0
        try:
            cur_wp = max(1, int(page.get("WidthPages") or "1"))
        except ValueError:
            cur_wp = 1
        is_a4 = abs(cur_ph - 769.8) <= 10.0 or abs(cur_pw - 523.2) <= 2.5
        single_pw = 523.2 if is_a4 else (
            (cur_pw / cur_wp) if ((page.get("DrawingSpace") or "").strip().lower() != "poster" and cur_wp > 1) else cur_pw
        )
        if single_pw < 300.0:
            single_pw = 523.2 if is_a4 else 540.0
        # 保留右侧安全边距，防止 ChemDraw 在 A4/Letter 单页下翻出 WidthPages=2
        max_table_w = min(504.0, single_pw - min_left - 4.0)

        scheme_bb: Rect | None = None
        for sg in scheme_groups:
            sbb = _live_container_bbox(sg, font_map, preset) or _element_bbox(sg)
            if sbb is not None and sbb.width > max_table_w + 0.5:
                sbb = _tighten_scheme_group_width(sg, sbb.width - max_table_w, font_map, preset) or sbb
            if sbb is not None:
                scheme_bb = sbb if scheme_bb is None else scheme_bb.union(sbb)
        if scheme_bb is None:
            continue

        for st_g in stoich_groups:
            st_bb = _live_container_bbox(st_g, font_map, preset) or _element_bbox(st_g)
            if st_bb is None:
                continue
            want_w = min(504.0, max(st_bb.width, scheme_bb.width))
            if want_w > st_bb.width + 0.5:
                st_bb = _expand_stoich_group_width(st_g, want_w, font_map, preset) or st_bb

            # 水平居中对齐反应式与投料表，确保 min_x >= min_left 且整体收进单页
            span_w = max(st_bb.width, scheme_bb.width)
            target_left = max(min_left, 0.5 * (single_pw - span_w))
            if target_left + span_w > single_pw - 2.0:
                target_left = max(min_left, single_pw - span_w - 2.0)
            target_cx = target_left + 0.5 * span_w

            dx_st = target_cx - st_bb.cx
            if st_bb.left + dx_st < min_left:
                dx_st = min_left - st_bb.left
            if abs(dx_st) > 0.25:
                _shift_element(st_g, dx_st, 0.0)
                st_bb = st_bb.moved(dx_st, 0.0)
                if st_g.get("BoundingBox") is not None:
                    st_g.set("BoundingBox", f"{_fmt(st_bb.left)} {_fmt(st_bb.top)} {_fmt(st_bb.right)} {_fmt(st_bb.bottom)}")

            dx_sc = st_bb.cx - scheme_bb.cx
            if scheme_bb.left + dx_sc < min_left:
                dx_sc = min_left - scheme_bb.left
            if abs(dx_sc) > 0.25:
                for sg in scheme_groups:
                    _shift_element(sg, dx_sc, 0.0)
                    sg_bb = _live_container_bbox(sg, font_map, preset) or _element_bbox(sg)
                    if sg_bb is not None and sg.get("BoundingBox") is not None:
                        sg.set("BoundingBox", f"{_fmt(sg_bb.left)} {_fmt(sg_bb.top)} {_fmt(sg_bb.right)} {_fmt(sg_bb.bottom)}")
                scheme_bb = scheme_bb.moved(dx_sc, 0.0)

            # 垂直间距保底：投料表与上方反应式保持 >= 24 pt
            if st_bb.top < scheme_bb.bottom + 24.0:
                dy_st = (scheme_bb.bottom + 28.0) - st_bb.top
                _shift_element(st_g, 0.0, dy_st)
                st_bb = st_bb.moved(0.0, dy_st)
                if st_g.get("BoundingBox") is not None:
                    st_g.set("BoundingBox", f"{_fmt(st_bb.left)} {_fmt(st_bb.top)} {_fmt(st_bb.right)} {_fmt(st_bb.bottom)}")

        # 若整体右缘仍落在单页 single_pw 内，保持 WidthPages="1" 不触发扩页
        overall_right = max(scheme_bb.right, *(
            (b.right for g in stoich_groups if (b := (_live_container_bbox(g, font_map, preset) or _element_bbox(g))) is not None)
        ))
        if overall_right <= single_pw + 0.5:
            page.set("WidthPages", "1")
            if page.get("Width") is not None:
                page.set("Width", _fmt_num(single_pw))
            if pbb and cur_ph > 1.0:
                page.set("BoundingBox", f"0 0 {_fmt(single_pw)} {_fmt(cur_ph)}")
            _update_page_bounds_if_needed(page, margin=min_left, font_map=font_map, preset=preset, root=root)
        else:
            _update_page_bounds_if_needed(page, margin=min_left, font_map=font_map, preset=preset, root=root)


def _reflow_scaled_top_groups(
    root: ET.Element,
    pre_group_bbs: dict[ET.Element, Rect],
    top_group_scales: dict[ET.Element, float],
    *,
    font_map: dict[str, str] | None = None,
    preset: StylePreset | None = None,
    min_left: float = 36.0,
    min_vgap: float = 24.0,
    target_vgap: float = 28.0,
) -> None:
    """全画布缩放后保护组左缘 >= 36pt、防止多面板垂直碰撞，并按需扩展 <page> 边界。"""
    fmap = font_map or {}
    for page in root.iter("page"):
        top_groups = [g for g in page.findall("group") if g in pre_group_bbs]
        if not top_groups:
            # 顶层无 <group> 时也保护散落元素不越过左页边距
            if preset is not None:
                pbox = _live_container_bbox(page, fmap, preset)
                if pbox is not None and pbox.left < min_left - 0.1:
                    dx = min_left - pbox.left
                    for ch in page:
                        if ch.tag in _DRAWABLE_TAGS:
                            _shift_element(ch, dx, 0.0)
            _update_page_bounds_if_needed(page, margin=min_left, font_map=fmap, preset=preset, root=root)
            continue
        any_scaled = any(abs(top_group_scales.get(g, 1.0) - 1.0) > 1.5e-3 for g in top_groups)
        if not any_scaled:
            continue

        # 保护组左缘 >= 36.0 pt（使用包含放大文本的实时子元素外框），并在独立反应式放大超 A4 单页右缘时温和收紧
        for g in top_groups:
            cur_bb = (
                _live_container_bbox(g, fmap, preset) if preset is not None else _children_bbox(g)
            ) or _element_bbox(g)
            pre_bb = pre_group_bbs[g]
            if cur_bb is not None and cur_bb.left < min_left - 0.1 and (pre_bb.left >= min_left - 0.5 or _has_mech_tag(g)):
                dx = min_left - cur_bb.left
                _shift_element(g, dx, 0.0)
                cur_bb = cur_bb.moved(dx, 0.0)
            if (
                preset is not None
                and cur_bb is not None
                and cur_bb.right > 520.0
                and top_group_scales.get(g, 1.0) > 1.0 + 1.5e-3
                and g.find("arrow") is not None
                and not _has_mech_tag(g)
                and not _has_energy_tag(g)
                and not _has_stoich_tag(g)
            ):
                cur_bb = _tighten_scheme_group_width(g, cur_bb.right - 518.0, fmap, preset) or cur_bb
            if cur_bb is not None and g.get("BoundingBox") is not None:
                g.set("BoundingBox", f"{_fmt(cur_bb.left)} {_fmt(cur_bb.top)} {_fmt(cur_bb.right)} {_fmt(cur_bb.bottom)}")

        # 多面板防垂直碰撞重排（仅当存在 >= 2 顶层组且至少一个组放大 > 1.0 时）
        has_upscaled = any(top_group_scales.get(g, 1.0) > 1.0 + 1.5e-3 for g in top_groups)
        if len(top_groups) >= 2 and has_upscaled:
            ordered = sorted(top_groups, key=lambda g: (pre_group_bbs[g].top, pre_group_bbs[g].left))
            pre_bbs = [pre_group_bbs[g] for g in ordered]
            cur_bbs = [
                (_live_container_bbox(g, fmap, preset) if preset is not None else _children_bbox(g)) or _element_bbox(g)
                for g in ordered
            ]
            for i in range(1, len(ordered)):
                if cur_bbs[i] is None:
                    continue
                above_bottoms = [
                    cur_bbs[j].bottom
                    for j in range(i)
                    if cur_bbs[j] is not None and _is_vertically_stacked(pre_bbs[j], pre_bbs[i])
                ]
                if not above_bottoms:
                    continue
                prev_bottom = max(above_bottoms)
                if cur_bbs[i].top < prev_bottom + min_vgap:
                    dy = (prev_bottom + target_vgap) - cur_bbs[i].top
                    for k in range(i, len(ordered)):
                        _shift_element(ordered[k], 0.0, dy)
                        if cur_bbs[k] is not None:
                            cur_bbs[k] = cur_bbs[k].moved(0.0, dy)

        _update_page_bounds_if_needed(page, margin=min_left, font_map=fmap, preset=preset, root=root)


def _refresh_group_bounds_and_caption(
    grp: ET.Element,
    preset: StylePreset,
    *,
    scaled_frags: dict[ET.Element, tuple[Rect, Rect]] | None = None,
) -> None:
    """缩放组内片段后刷新 <group> BoundingBox；仅对单分子组（含带外方括号的配位模板组）且结构确实向下放大时微调组标题，严禁破坏多步反应组内文本位置。"""
    frags = grp.findall("fragment")
    graphics = grp.findall("graphic")
    is_coord_single_mol = (
        len(frags) == 1
        and not grp.findall("arrow")
        and _has_coord_tag(grp)
        and all(_is_coord_bracket(g) for g in graphics)
    )
    is_single_mol_group = (
        (len(frags) == 1 and not grp.findall("arrow") and not graphics)
        or is_coord_single_mol
    )
    if is_single_mol_group:
        frag = frags[0]
        old_bb, new_bb = (scaled_frags or {}).get(frag, (None, None))
        if old_bb is not None and new_bb is not None:
            new_struct_bot = new_bb.bottom
            if is_coord_single_mol:
                for g in graphics:
                    gb_el = _element_bbox(g)
                    if gb_el is not None:
                        new_struct_bot = max(new_struct_bot, gb_el.bottom)
            for t in grp.findall("t"):
                if _has_coord_tag(t):
                    tb_el = _element_bbox(t)
                    if tb_el is not None:
                        new_struct_bot = max(new_struct_bot, tb_el.bottom)
                    else:
                        tp_c = _floats(t.get("p"), 2)
                        if tp_c is not None:
                            new_struct_bot = max(new_struct_bot, tp_c[1] + 0.25 * preset.caption_size)
            cap_gap = max(6.0, 0.75 * preset.bond_length)
            target_base_y = new_struct_bot + cap_gap + preset.caption_size * 0.85
            cap_ts: list[tuple[float, ET.Element]] = []
            for t in grp.findall("t"):
                if _has_coord_tag(t):
                    continue
                tp = _floats(t.get("p"), 2)
                if tp and tp[1] >= old_bb.bottom - 2.0:
                    cap_ts.append((tp[1], t))
            if cap_ts:
                cap_ts.sort(key=lambda pair: pair[0])
                first_y = cap_ts[0][0]
                if new_struct_bot > old_bb.bottom + 0.5 and first_y < target_base_y:
                    dy = target_base_y - first_y
                    for _, t in cap_ts:
                        _shift_element(t, 0.0, dy)
                elif new_struct_bot < old_bb.bottom - 0.5 and first_y > target_base_y + 2.0:
                    dy = target_base_y - first_y
                    for _, t in cap_ts:
                        _shift_element(t, 0.0, dy)

    if grp.get("BoundingBox") is not None:
        gb = _children_bbox(grp) or _element_bbox(grp)
        if gb is not None:
            grp.set("BoundingBox", f"{_fmt(gb.left)} {_fmt(gb.top)} {_fmt(gb.right)} {_fmt(gb.bottom)}")


def _arrow_attached_texts_for_bbox(
    container: ET.Element,
    ab: Rect,
    targets: set[ET.Element],
    *,
    frag_boxes: list[Rect] | None = None,
) -> list[ET.Element]:
    fboxes = frag_boxes if frag_boxes is not None else [b for f in container.findall("fragment") if (b := _element_bbox(f)) is not None]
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
                for fb in fboxes
            )
            if not under_frag:
                attached.append(child)
    return attached


def _arrow_attached_texts(container: ET.Element, arrow: ET.Element, targets: set[ET.Element]) -> list[ET.Element]:
    ab = _element_bbox(arrow)
    if ab is None:
        return []
    return _arrow_attached_texts_for_bbox(container, ab, targets)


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
        if child.tag == "t" and child in targets and child not in arrow_texts and not _has_mech_tag(child):
            if "".join(child.itertext()).strip() == "+":
                continue
            tp = _floats(child.get("p"), 2)
            if tp and (fb.left - 24.0) <= tp[0] <= (fb.right + 24.0) and (fb.bottom - 2.0) <= tp[1] <= (fb.bottom + 55.0):
                captions.append(child)
    return captions


def _arrow_attached_fragments_for_bbox(
    container: ET.Element,
    ab: Rect,
    targets: set[ET.Element],
) -> list[ET.Element]:
    """识别位于反应箭头（或复合可逆箭）正上方或正下方的 2D 试剂结构 <fragment>（如 structures_above/below）。"""
    out: list[ET.Element] = []
    for child in container:
        if child.tag != "fragment" or child not in targets or _has_mech_tag(child):
            continue
        fb = _element_bbox(child)
        if fb is None:
            continue
        if (ab.left - 12.0) <= fb.cx <= (ab.right + 12.0):
            # 仅吸附紧邻箭头上/下方的 2D 试剂结构，绝不跨行误吸相邻反应行的主底物/产物
            if (ab.cy - 55.0 <= fb.bottom <= ab.cy - 2.0) or (ab.cy + 2.0 <= fb.top <= ab.cy + 55.0):
                out.append(child)
    return out


def _arrow_attached_fragments(
    container: ET.Element,
    arrow: ET.Element,
    targets: set[ET.Element],
) -> list[ET.Element]:
    ab = _element_bbox(arrow)
    if ab is None:
        return []
    return _arrow_attached_fragments_for_bbox(container, ab, targets)


def _is_curved_arrow_el(arrow: ET.Element) -> bool:
    raw_ang = arrow.get("AngularSize")
    if raw_ang is None:
        return False
    try:
        return abs(float(raw_ang)) > 1e-3
    except ValueError:
        return True


def _arrow_horiz_geom(arrow: ET.Element) -> tuple[Rect, float, float, float, float, bool, float] | None:
    """提取直箭头的几何特征 (bbox, x0, x1, width, shaft_y, is_horizontal, dir_x)。"""
    bb = _element_bbox(arrow)
    if bb is None:
        return None
    if _is_curved_arrow_el(arrow):
        return (bb, bb.left, bb.right, bb.width, bb.cy, False, 0.0)
    if (arrow.get("LineType") or "").strip() == "Dashed" and not arrow.get("ArrowheadHead") and not arrow.get("ArrowheadTail"):
        return (bb, bb.left, bb.right, bb.width, bb.cy, False, 0.0)
    h = _floats(arrow.get("Head3D"), 2)
    t = _floats(arrow.get("Tail3D"), 2)
    if h and t:
        dx = h[0] - t[0]
        dy = h[1] - t[1]
        x0, x1 = min(h[0], t[0]), max(h[0], t[0])
        w = x1 - x0
        shaft_y = (h[1] + t[1]) / 2.0
        is_horiz = abs(dx) >= 4.0 and abs(dy) <= max(4.0, 0.25 * abs(dx))
        dir_x = 1.0 if dx > 0 else (-1.0 if dx < 0 else 0.0)
        return (bb, x0, x1, w, shaft_y, is_horiz, dir_x)
    w = bb.width
    is_horiz = w >= 4.0 and bb.height <= max(10.0, 0.35 * w)
    return (bb, bb.left, bb.right, w, bb.cy, is_horiz, 0.0)


def _group_paired_arrows(arrows: list[ET.Element]) -> list[list[ET.Element]]:
    """识别反向平行/水平配对可逆箭头，将每对半箭合并为同一横向排布单元。"""
    if len(arrows) < 2:
        return [[a] for a in arrows]
    infos = [_arrow_horiz_geom(a) for a in arrows]
    candidates: list[tuple[tuple[int, float, float], int, int]] = []
    for i in range(len(arrows)):
        gi = infos[i]
        if gi is None or not gi[5]:
            continue
        bbi, x0i, x1i, wi, syi, _, dxi = gi
        for j in range(i + 1, len(arrows)):
            gj = infos[j]
            if gj is None or not gj[5]:
                continue
            bbj, x0j, x1j, wj, syj, _, dxj = gj
            min_w = min(wi, wj)
            if min_w <= 1.0:
                continue
            overlap_x = min(x1i, x1j) - max(x0i, x0j)
            if overlap_x < 0.55 * min_w:
                continue
            cy_dist = abs(bbi.cy - bbj.cy)
            shaft_dist = abs(syi - syj)
            if min(cy_dist, shaft_dist) > 12.0:
                continue
            opposite = (dxi != 0.0 and dxj != 0.0 and dxi * dxj < 0.0)
            score = (0 if opposite else 1, shaft_dist, -(overlap_x / min_w))
            candidates.append((score, i, j))

    candidates.sort(key=lambda item: item[0])
    paired_indices: set[int] = set()
    grouped: list[tuple[int, list[ET.Element]]] = []
    for _, i, j in candidates:
        if i in paired_indices or j in paired_indices:
            continue
        paired_indices.add(i)
        paired_indices.add(j)
        syi = infos[i][4] if infos[i] is not None else 0.0
        syj = infos[j][4] if infos[j] is not None else 0.0
        pair = [arrows[i], arrows[j]] if syi <= syj else [arrows[j], arrows[i]]
        grouped.append((min(i, j), pair))

    for idx, ar in enumerate(arrows):
        if idx not in paired_indices:
            grouped.append((idx, [ar]))

    grouped.sort(key=lambda item: item[0])
    return [grp for _, grp in grouped]


def _arrow_group_geometry(arrows: list[ET.Element]) -> tuple[Rect | None, float, float, float]:
    """返回箭头组（单箭或双半箭可逆对）的 (union_bbox, center_y, top_shaft_y, bottom_shaft_y)。"""
    union_bb: Rect | None = None
    shaft_ys: list[float] = []
    for ar in arrows:
        ab = _element_bbox(ar)
        if ab is not None:
            union_bb = ab if union_bb is None else union_bb.union(ab)
        h = _floats(ar.get("Head3D"), 2)
        t = _floats(ar.get("Tail3D"), 2)
        if h and t:
            shaft_ys.append((h[1] + t[1]) / 2.0)
    if union_bb is None:
        return None, 0.0, 0.0, 0.0
    if len(arrows) >= 2 and len(shaft_ys) >= 2:
        top_y, bot_y = min(shaft_ys), max(shaft_ys)
        return union_bb, (top_y + bot_y) / 2.0, top_y, bot_y
    if shaft_ys:
        sy = sum(shaft_ys) / len(shaft_ys)
        return union_bb, sy, sy, sy
    return union_bb, union_bb.cy, union_bb.cy, union_bb.cy


def _reflow_arrow_condition_stack(
    arrow_or_arrows: ET.Element | list[ET.Element],
    cond_texts: list[ET.Element],
    font_map: dict[str, str],
    preset: StylePreset,
    arrow_frags: list[ET.Element] | None = None,
) -> None:
    """样式字号放大后，展开箭头（或复合可逆箭）上下堆叠条件文本行与 2D 试剂结构的垂直间距，并对复合箭条件居中对齐。"""
    arrows = arrow_or_arrows if isinstance(arrow_or_arrows, list) else [arrow_or_arrows]
    if not arrows or (not cond_texts and not arrow_frags):
        return
    ab, mid_y, top_shaft_y, bot_shaft_y = _arrow_group_geometry(arrows)
    if ab is None:
        return
    shaft_pad = max(3.2, 0.24 * preset.bond_length)
    line_gap = max(2.2, 0.20 * preset.condition_size)

    # 复合可逆箭的独行上下条件同步对齐到整体可逆箭中心 x
    if len(arrows) >= 2 and cond_texts:
        t_pos: list[tuple[ET.Element, float]] = []
        for t in cond_texts:
            tp = _floats(t.get("p"), 2)
            if tp is not None:
                t_pos.append((t, tp[1]))
        for t, ty in t_pos:
            same_line = sum(1 for other, oy in t_pos if other is not t and abs(oy - ty) < 6.0)
            if same_line == 0:
                rect = _measured_text_rect(t, font_map, preset.caption_font, preset.condition_size) or _element_bbox(t)
                if rect is not None and abs(rect.cx - ab.cx) > 0.25:
                    _shift_element(t, ab.cx - rect.cx, 0.0)

    above: list[tuple[ET.Element, Rect]] = []
    below: list[tuple[ET.Element, Rect]] = []
    for t in cond_texts:
        tp = _floats(t.get("p"), 2)
        rect = _measured_text_rect(t, font_map, preset.caption_font, preset.condition_size)
        if tp is None or rect is None:
            continue
        if tp[1] < mid_y:
            above.append((t, rect))
        else:
            below.append((t, rect))

    # 上方堆叠：按离箭杆由近及远（y 降序）向上推开
    above.sort(key=lambda pair: pair[1].bottom, reverse=True)
    ceiling = top_shaft_y - shaft_pad
    for t, rect in above:
        if rect.bottom > ceiling:
            dy = ceiling - rect.bottom
            _shift_element(t, 0.0, dy)
            rect = rect.moved(0.0, dy)
        ceiling = rect.top - line_gap

    if arrow_frags:
        for fr in arrow_frags:
            fb = _element_bbox(fr)
            if fb is not None and fb.cy < mid_y and fb.bottom > ceiling - 3.0:
                dy = (ceiling - 3.0) - fb.bottom
                _shift_element(fr, 0.0, dy)

    # 下方堆叠：按离箭杆由近及远（y 升序）向下推开
    below.sort(key=lambda pair: pair[1].top)
    floor_y = bot_shaft_y + shaft_pad
    for t, rect in below:
        if rect.top < floor_y:
            dy = floor_y - rect.top
            _shift_element(t, 0.0, dy)
            rect = rect.moved(0.0, dy)
        raw_txt = "".join(t.itertext())
        n_lines = max(1, raw_txt.count("\n") + 1)
        if n_lines >= 2:
            tp_cur = _floats(t.get("p"), 2)
            s_sizes: list[float] = []
            for s_el in t.findall("s"):
                try:
                    s_sizes.append(float(s_el.get("size") or preset.condition_size))
                except ValueError:
                    pass
            eff_fs = max(s_sizes) if s_sizes else preset.condition_size
            base_y = tp_cur[1] if tp_cur is not None else (rect.top + 0.80 * eff_fs)
            # ChemDraw 实机多行 <t> 内部行距约 1.16 * fs；下缘配紧凑间距使相邻两行基线距约 1.22-1.26 * fs，
            # 同时保底不侵入 text_bbox_from_baseline 底缘（保证 Gate 6 text_overlaps == 0）
            vis_last_base = base_y + (n_lines - 1) * 1.16 * eff_fs
            compact_gap = max(1.4, 0.17 * eff_fs)
            floor_y = max(rect.bottom + 0.25, vis_last_base + 0.25 * eff_fs + compact_gap)
        else:
            floor_y = rect.bottom + line_gap

    if arrow_frags:
        for fr in arrow_frags:
            fb = _element_bbox(fr)
            if fb is not None and fb.cy > mid_y and fb.top < floor_y + 3.0:
                dy = (floor_y + 3.0) - fb.top
                _shift_element(fr, 0.0, dy)


def _align_rows_and_arrows(
    container: ET.Element,
    targets: set[ET.Element],
    preset: StylePreset,
    *,
    font_map: dict[str, str] | None = None,
) -> tuple[int, int]:
    """对齐容器（<page> 或多步反应 <group>）内同行结构垂直中心线，展开箭头条件行，并确保相邻物种/箭头安全净空。"""
    fmap = font_map or {}
    items: list[dict] = []
    arrow_text_set: set[ET.Element] = set()
    arrow_frag_set: set[ET.Element] = set()
    arrow_map: dict[str, ET.Element] = {}
    superseded_graphics: dict[str, list[ET.Element]] = {}
    plus_texts: list[ET.Element] = []
    target_arrows: list[ET.Element] = []

    for child in container:
        if child.tag == "arrow" and child in targets and not _has_mech_tag(child) and not _has_energy_tag(child) and not _has_stoich_tag(child):
            aid = child.get("id")
            if aid:
                arrow_map[aid] = child
            target_arrows.append(child)
        elif child.tag == "t" and child in targets and "".join(child.itertext()).strip() == "+":
            plus_texts.append(child)

    for child in container:
        if child.tag == "graphic" and child.get("SupersededBy"):
            sup_id = child.get("SupersededBy")
            if sup_id in arrow_map:
                superseded_graphics.setdefault(sup_id, []).append(child)

    # 先将反向平行可逆箭头配对为复合排布单元，再做附着条件文本/试剂结构去重归属（避免双半箭互相推开或双重平移文本）
    arrow_groups = _group_paired_arrows(target_arrows)
    arrow_group_by_lead: dict[ET.Element, tuple[list[ET.Element], Rect, float]] = {}
    arrow_member_seen: set[ET.Element] = set()
    group_specs: list[tuple[ET.Element, list[ET.Element], Rect, float]] = []
    for grp_arrows in arrow_groups:
        box, struct_cy, _, _ = _arrow_group_geometry(grp_arrows)
        if box is None:
            continue
        lead = grp_arrows[0]
        arrow_group_by_lead[lead] = (grp_arrows, box, struct_cy)
        group_specs.append((lead, grp_arrows, box, struct_cy))
        for ar in grp_arrows:
            arrow_member_seen.add(ar)

    frag_boxes_all = [b for f in container.findall("fragment") if (b := _element_bbox(f)) is not None]
    texts_by_lead: dict[ET.Element, list[ET.Element]] = {lead: [] for lead, _, _, _ in group_specs}
    frags_by_lead: dict[ET.Element, list[ET.Element]] = {lead: [] for lead, _, _, _ in group_specs}

    # 每个附着条件文本仅归属最近的箭头单元，彻底杜绝双重位移
    text_candidates: dict[ET.Element, list[tuple[float, ET.Element]]] = {}
    frag_candidates: dict[ET.Element, list[tuple[float, ET.Element]]] = {}
    for lead, _, box, struct_cy in group_specs:
        for t in _arrow_attached_texts_for_bbox(container, box, targets, frag_boxes=frag_boxes_all):
            tp = _floats(t.get("p"), 2)
            dist = (abs(tp[0] - box.cx) + 0.5 * abs(tp[1] - struct_cy)) if tp else 0.0
            text_candidates.setdefault(t, []).append((dist, lead))
        for fr in _arrow_attached_fragments_for_bbox(container, box, targets):
            fb = _element_bbox(fr)
            dist = (abs(fb.cx - box.cx) + 0.5 * abs(fb.cy - struct_cy)) if fb else 0.0
            frag_candidates.setdefault(fr, []).append((dist, lead))

    for t, cands in text_candidates.items():
        best_lead = min(cands, key=lambda x: x[0])[1]
        texts_by_lead[best_lead].append(t)
        arrow_text_set.add(t)
    for fr, cands in frag_candidates.items():
        best_lead = min(cands, key=lambda x: x[0])[1]
        frags_by_lead[best_lead].append(fr)
        arrow_frag_set.add(fr)

    # 每个片段下方标题仅归属水平最近的非箭头片段，杜绝跨片段重复归属
    cap_candidates: dict[ET.Element, list[tuple[float, ET.Element]]] = {}
    for child in container:
        if child.tag != "fragment" or child not in targets or _has_mech_tag(child) or child in arrow_frag_set:
            continue
        fb = _element_bbox(child)
        if fb is None:
            continue
        for ct in _fragment_caption_texts(container, child, targets, arrow_text_set):
            tp = _floats(ct.get("p"), 2)
            dist = (abs(tp[0] - fb.cx) + 0.5 * max(0.0, tp[1] - fb.bottom)) if tp else 0.0
            cap_candidates.setdefault(ct, []).append((dist, child))
    captions_by_frag: dict[ET.Element, list[ET.Element]] = {}
    for ct, cands in cap_candidates.items():
        best_frag = min(cands, key=lambda x: x[0])[1]
        captions_by_frag.setdefault(best_frag, []).append(ct)

    for child in container:
        if child.tag not in ("group", "fragment", "arrow"):
            continue
        if child not in targets or _has_mech_tag(child) or _has_energy_tag(child) or _has_stoich_tag(child) or child in arrow_frag_set:
            continue
        captions: list[ET.Element] = []
        group_captions: list[ET.Element] = []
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
                for g_el in child.findall("graphic"):
                    gb_el = _element_bbox(g_el)
                    if gb_el is not None:
                        box = box.union(gb_el)
                for sub_t in child.findall("t"):
                    if _has_coord_tag(sub_t):
                        tb_el = _measured_text_rect(sub_t, fmap, preset.caption_font, preset.caption_size) or _element_bbox(sub_t)
                        if tb_el is not None:
                            box = box.union(tb_el)
            else:
                box = _element_bbox(child)
            full_box = _live_container_bbox(child, fmap, preset) or _element_bbox(child) or box
            els = [child]
            extras: list[ET.Element] = []
            if box is not None and not _has_coord_tag(child):
                for sub_t in child.findall("t"):
                    if _has_coord_tag(sub_t) or _has_mech_tag(sub_t):
                        continue
                    stp = _floats(sub_t.get("p"), 2)
                    if stp and stp[1] >= box.bottom - 2.0:
                        group_captions.append(sub_t)
            struct_cy = box.cy if box is not None else 0.0
        elif child.tag == "fragment":
            box = _element_bbox(child)
            captions = captions_by_frag.get(child, [])
            extras = []
            full_box = box
            if full_box is not None:
                for ct in captions:
                    eb = _measured_text_rect(ct, fmap, preset.caption_font, preset.caption_size) or _element_bbox(ct)
                    if eb is not None:
                        full_box = full_box.union(eb)
            els = [child]
            struct_cy = box.cy if box is not None else 0.0
        else:
            if child not in arrow_group_by_lead:
                continue
            grp_arrows, box, struct_cy = arrow_group_by_lead[child]
            full_box = box
            els = list(grp_arrows)
            extras = list(texts_by_lead.get(child, []))
            extras.extend(frags_by_lead.get(child, []))
            seen_sup: set[int] = set()
            for ar in grp_arrows:
                aid = ar.get("id")
                if aid and aid in superseded_graphics:
                    for sg in superseded_graphics[aid]:
                        if id(sg) not in seen_sup:
                            seen_sup.add(id(sg))
                            extras.append(sg)
        if box is None or full_box is None:
            continue
        items.append({
            "el": els[0],
            "els": els,
            "extras": extras,
            "captions": captions,
            "group_captions": group_captions,
            "struct_cy": struct_cy,
            "struct_box": box,
            "box": full_box,
            "is_arrow": child.tag == "arrow",
        })

    def _shift_item(it: dict, dx: float, dy: float) -> None:
        for el in it["els"]:
            _shift_element(el, dx, dy)
        for ex in it["extras"]:
            _shift_element(ex, dx, dy)
        # 物种下方标题水平随片段同步居中，垂直平移解耦交由行级底标基线统一对齐
        if abs(dx) > 1e-6:
            for ct in it["captions"]:
                _shift_element(ct, dx, 0.0)
        it["box"] = it["box"].moved(dx, dy)
        it["struct_box"] = it["struct_box"].moved(dx, dy)
        it["struct_cy"] += dy

    if len(items) < 2:
        # 即便仅有一支箭头（或一对可逆箭），放大字号时也要展开其条件文本堆叠
        for it in items:
            if it["is_arrow"]:
                conds = [ex for ex in it["extras"] if ex.tag == "t"]
                afrags = [ex for ex in it["extras"] if ex.tag == "fragment"]
                _reflow_arrow_condition_stack(it["els"], conds, fmap, preset, arrow_frags=afrags)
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
    min_gap = max(8.0, preset.ratio("reaction_arrow_min_gap_bl", 0.65) * preset.bond_length)
    min_species_gap = max(8.0, 0.55 * preset.bond_length)
    captioned_species_gap = max(min_species_gap, 1.45 * preset.caption_size)
    captioned_species_floor = max(min_species_gap, 14.0)

    for row in rows:
        if len(row) < 2:
            for it in row:
                if it["is_arrow"]:
                    _reflow_arrow_condition_stack(
                        it["els"],
                        [ex for ex in it["extras"] if ex.tag == "t"],
                        fmap,
                        preset,
                        arrow_frags=[ex for ex in it["extras"] if ex.tag == "fragment"],
                    )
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
                _shift_item(it, 0.0, dy)
                moved_row = True
        if moved_row:
            rows_aligned += 1

        # 展开本行每支箭头（或复合可逆箭）的上下条件堆叠，避免放大至 12pt 后条件行重叠
        for it in row:
            if it["is_arrow"]:
                _reflow_arrow_condition_stack(
                    it["els"],
                    [ex for ex in it["extras"] if ex.tag == "t"],
                    fmap,
                    preset,
                    arrow_frags=[ex for ex in it["extras"] if ex.tag == "fragment"],
                )

        # 同行所有非箭头物种的下方标题统一基线对齐并收紧垂直留白
        species_items = [it for it in row if not it["is_arrow"]]
        if species_items and any(it["captions"] or it["group_captions"] for it in species_items):
            row_bot = max(it["struct_box"].bottom for it in species_items)
            for it in row:
                if it["is_arrow"]:
                    for ex in it["extras"]:
                        if ex.tag == "fragment":
                            fb = _element_bbox(ex)
                            if fb is not None and fb.cy > it["struct_cy"]:
                                row_bot = max(row_bot, fb.bottom)
            cap_gap = max(6.0, 0.75 * preset.bond_length)
            target_base_y = row_bot + cap_gap + preset.caption_size * 0.85
            line_step = max(preset.caption_size * 1.25, 8.0)

            for it in species_items:
                cap_list = it["captions"] or it["group_captions"]
                if not cap_list:
                    continue
                positioned: list[tuple[float, ET.Element]] = []
                for ct in cap_list:
                    tp = _floats(ct.get("p"), 2)
                    if tp is not None:
                        positioned.append((tp[1], ct))
                if not positioned:
                    continue
                positioned.sort(key=lambda pair: pair[0])
                cur_base_y = target_base_y
                for old_y, ct in positioned:
                    dy_c = cur_base_y - old_y
                    if abs(dy_c) > 0.01:
                        _shift_element(ct, 0.0, dy_c)
                    if ct.get("BoundingBox") is not None:
                        _refresh_text_bbox(ct, fmap, preset.caption_font, preset.caption_size)
                    n_lines = max(1, "".join(ct.itertext()).count("\n") + 1)
                    cur_base_y += n_lines * line_step
                if it["el"].tag == "group":
                    gb_sub = _live_container_bbox(it["el"], fmap, preset) or _element_bbox(it["el"])
                    if gb_sub is not None:
                        if it["el"].get("BoundingBox") is not None:
                            it["el"].set(
                                "BoundingBox",
                                f"{_fmt(gb_sub.left)} {_fmt(gb_sub.top)} {_fmt(gb_sub.right)} {_fmt(gb_sub.bottom)}",
                            )
                        it["box"] = gb_sub
                else:
                    fb_union = it["struct_box"]
                    for ct in cap_list:
                        eb = _measured_text_rect(ct, fmap, preset.caption_font, preset.caption_size) or _element_bbox(ct)
                        if eb is not None:
                            fb_union = fb_union.union(eb)
                    it["box"] = fb_union

        row.sort(key=lambda it: it["box"].left)
        row_pluses = [
            pt for pt in plus_texts
            if (p := _floats(pt.get("p"), 2)) is not None and abs(p[1] - ref_cy) <= tol_y
        ]

        # 放大字号后若反应箭头短于上下条件文本宽度，拉长箭头并同步右移右侧产物与底标，确保条件不溢出箭头
        arrow_margin_total = max(20.0, 1.45 * preset.bond_length)
        arrow_margin_floor = 18.0
        arrow_margin_hard_floor = 12.0
        cond_struct_min_gap = max(10.0, 0.65 * preset.bond_length)
        # 为 ChemDraw 实机原生原子标签（如左端 Br、右端 O/OH）与 GDI 字体度量预留 ~18 pt 安全缓冲，确保实机回读严守 width <= 504 pt 且 WidthPages="1"
        max_row_safe_w = 484.0 if preset.bond_length >= 16.0 else 494.0

        def _collect_arrow_cond_info() -> tuple[dict[int, tuple[float, float]], float, float, float]:
            info: dict[int, tuple[float, float]] = {}
            t_ideal = 0.0
            t_floor = 0.0
            t_hard = 0.0
            for i_idx, item in enumerate(row):
                if not item["is_arrow"]:
                    continue
                geoms = [_arrow_horiz_geom(ar) for ar in item["els"]]
                if not geoms or not all(g is not None and g[5] for g in geoms):
                    continue
                c_rects: list[Rect] = []
                for ex in item["extras"]:
                    if ex.tag == "t":
                        cr = _measured_text_rect(ex, fmap, preset.caption_font, preset.condition_size) or _element_bbox(ex)
                        if cr is not None:
                            c_rects.append(cr)
                    elif ex.tag == "fragment":
                        cr = _element_bbox(ex)
                        if cr is not None:
                            c_rects.append(cr)
                if not c_rects:
                    continue
                mcw = max(cr.width for cr in c_rects)
                aw = item["struct_box"].width
                if mcw > 0.0:
                    info[i_idx] = (mcw, aw)
                    t_ideal += max(0.0, (mcw + arrow_margin_total) - aw)
                    t_floor += max(0.0, (mcw + arrow_margin_floor) - aw)
                    t_hard += max(0.0, (mcw + arrow_margin_hard_floor) - aw)
            return info, t_ideal, t_floor, t_hard

        def _split_cond_t_at_comma(t_el: ET.Element) -> bool:
            """在含逗号的单行条件 <t> 中部逗号处安全折行（保留所有 <s> 字体/脚本分片），返回是否成功。"""
            s_els = t_el.findall("s")
            full_s = "".join((s.text or "") for s in s_els) if s_els else (t_el.text or "")
            if "\n" in full_s or ", " not in full_s:
                return False
            mid = len(full_s) / 2.0
            if not s_els:
                hits = [m.start() for m in re.finditer(r",\s+", full_s)]
                if not hits:
                    return False
                pos = min(hits, key=lambda p: abs(p - mid))
                m_at = re.match(r",\s+", full_s[pos:])
                if not m_at:
                    return False
                t_el.text = full_s[:pos] + "\n" + full_s[pos + m_at.end() :]
                return True
            best: tuple[float, ET.Element, int, int] | None = None
            offset = 0
            for s in s_els:
                stxt = s.text or ""
                for m in re.finditer(r",\s+", stxt):
                    gpos = offset + m.start()
                    if gpos <= 0 or (offset + m.end()) >= len(full_s):
                        continue
                    dist = abs(gpos - mid)
                    if best is None or dist < best[0]:
                        best = (dist, s, m.start(), m.end())
                offset += len(stxt)
            if best is None:
                return False
            _, s_hit, ms, me = best
            stxt = s_hit.text or ""
            s_hit.text = stxt[:ms] + "\n" + stxt[me:]
            return True

        arrow_cond_info, total_ideal_grow, total_floor_grow, total_hard_grow = _collect_arrow_cond_info()
        cur_span_w = row[-1]["box"].right - row[0]["box"].left if len(row) >= 2 else 0.0
        projected_gap_push = 0.0
        for g_idx in range(len(row) - 1):
            cur_i, nxt_i = row[g_idx], row[g_idx + 1]
            if cur_i["is_arrow"] or nxt_i["is_arrow"]:
                ar_i, sp_i = (cur_i, nxt_i) if cur_i["is_arrow"] else (nxt_i, cur_i)
                sg = (
                    sp_i["struct_box"].left - ar_i["box"].right
                    if cur_i["is_arrow"]
                    else ar_i["box"].left - sp_i["struct_box"].right
                )
                fg = nxt_i["box"].left - cur_i["box"].right
                projected_gap_push += max(0.0, min_gap - sg, 6.0 - fg)
            else:
                both_c = bool(cur_i["captions"] or cur_i["group_captions"]) and bool(
                    nxt_i["captions"] or nxt_i["group_captions"]
                )
                rg = captioned_species_gap if both_c else min_species_gap
                projected_gap_push += max(0.0, rg - (nxt_i["box"].left - cur_i["box"].right))
        projected_base_w = cur_span_w + projected_gap_push

        if len(row) >= 2 and (projected_base_w + total_floor_grow > max_row_safe_w + 0.5):
            # 样式放大导致同行箭头拉长后将超 504 pt 时，先对过宽逗号条件文本温和折为两行并重排垂直堆叠
            wrapped_any = False
            for i_idx, (mcw, aw) in list(arrow_cond_info.items()):
                if mcw + arrow_margin_floor <= aw + 1.0:
                    continue
                it_ar = row[i_idx]
                did_wrap = False
                for ex in it_ar["extras"]:
                    if ex.tag != "t":
                        continue
                    cr = _measured_text_rect(ex, fmap, preset.caption_font, preset.condition_size) or _element_bbox(ex)
                    if cr is not None and cr.width + arrow_margin_floor > aw + 1.0:
                        if _split_cond_t_at_comma(ex):
                            _refresh_text_bbox(ex, fmap, preset.caption_font, preset.condition_size)
                            did_wrap = True
                            wrapped_any = True
                if did_wrap:
                    _reflow_arrow_condition_stack(
                        it_ar["els"],
                        [ex for ex in it_ar["extras"] if ex.tag == "t"],
                        fmap,
                        preset,
                        arrow_frags=[ex for ex in it_ar["extras"] if ex.tag == "fragment"],
                    )
            if wrapped_any:
                arrow_cond_info, total_ideal_grow, total_floor_grow, total_hard_grow = _collect_arrow_cond_info()

        # 按单页双栏安全宽（504 pt）分级确定箭头余量：优先理想余量(>=20.9/24.7pt) → 次选保底(18pt) → 紧凑单行极限保底(12pt，条件绝不宽出箭头)
        eff_margin_mode = "ideal"
        blend_scale = 1.0
        if len(row) >= 2 and projected_base_w + total_ideal_grow > max_row_safe_w:
            if projected_base_w + total_floor_grow <= max_row_safe_w:
                eff_margin_mode = "floor_to_ideal"
                denom = max(1e-6, total_ideal_grow - total_floor_grow)
                blend_scale = max(0.0, min(1.0, (max_row_safe_w - (projected_base_w + total_floor_grow)) / denom))
            else:
                eff_margin_mode = "hard_to_floor"
                denom = max(1e-6, total_floor_grow - total_hard_grow)
                blend_scale = max(0.0, min(1.0, (max_row_safe_w - (projected_base_w + total_hard_grow)) / denom))

        for idx, it in enumerate(row):
            if not it["is_arrow"]:
                continue
            if idx in arrow_cond_info:
                max_cond_w, ar_w = arrow_cond_info[idx]
                hard_g = max(0.0, (max_cond_w + arrow_margin_hard_floor) - ar_w)
                floor_g = max(0.0, (max_cond_w + arrow_margin_floor) - ar_w)
                ideal_g = max(0.0, (max_cond_w + arrow_margin_total) - ar_w)
                if eff_margin_mode == "ideal":
                    grow = ideal_g
                elif eff_margin_mode == "floor_to_ideal":
                    grow = floor_g + (ideal_g - floor_g) * blend_scale
                else:
                    grow = hard_g + (floor_g - hard_g) * blend_scale
                if grow > 1e-4:
                    for ar in it["els"]:
                        h = _floats(ar.get("Head3D"), 2)
                        t3 = _floats(ar.get("Tail3D"), 2)
                        if h and t3:
                            if h[0] >= t3[0]:
                                rest = (ar.get("Head3D") or "").split()[2:]
                                tail_s = (" " + " ".join(rest)) if rest else ""
                                ar.set("Head3D", f"{_fmt(h[0] + grow)} {_fmt(h[1])}{tail_s}")
                            else:
                                rest = (ar.get("Tail3D") or "").split()[2:]
                                tail_s = (" " + " ".join(rest)) if rest else ""
                                ar.set("Tail3D", f"{_fmt(t3[0] + grow)} {_fmt(t3[1])}{tail_s}")
                        abb = _floats(ar.get("BoundingBox"), 4)
                        if abb:
                            x0, x1 = (abb[0], abb[2]) if abb[0] <= abb[2] else (abb[2], abb[0])
                            ar.set("BoundingBox", f"{_fmt(x0)} {_fmt(abb[1])} {_fmt(x1 + grow)} {_fmt(abb[3])}")
                    for ex in it["extras"]:
                        if ex.tag == "graphic":
                            gbb = _floats(ex.get("BoundingBox"), 4)
                            if gbb:
                                x0, x1 = (gbb[0], gbb[2]) if gbb[0] <= gbb[2] else (gbb[2], gbb[0])
                                ex.set("BoundingBox", f"{_fmt(x0)} {_fmt(gbb[1])} {_fmt(x1 + grow)} {_fmt(gbb[3])}")
                        else:
                            _shift_element(ex, grow * 0.5, 0.0)
                    sb = it["struct_box"]
                    b = it["box"]
                    it["struct_box"] = Rect(sb.left, sb.top, sb.right + grow, sb.bottom)
                    it["box"] = Rect(b.left, b.top, b.right + grow, b.bottom)
                    for k in range(idx + 1, len(row)):
                        _shift_item(row[k], grow, 0.0)
                    for pt in row_pluses:
                        pp = _floats(pt.get("p"), 2)
                        if pp is not None and pp[0] > sb.left:
                            _shift_element(pt, grow, 0.0)
                    arrows_adjusted += 1

            # 同步将条件文本水平外缘纳入箭头碰撞外框，并记录纯文本条件边界用于两侧结构净空校验
            eff_l, eff_r = it["box"].left, it["box"].right
            cond_box: Rect | None = None
            for ex in it["extras"]:
                if ex.tag == "t":
                    cr = _measured_text_rect(ex, fmap, preset.caption_font, preset.condition_size) or _element_bbox(ex)
                    if cr is not None:
                        eff_l = min(eff_l, cr.left)
                        eff_r = max(eff_r, cr.right)
                        cond_box = cr if cond_box is None else cond_box.union(cr)
            it["cond_box"] = cond_box
            if eff_l < it["box"].left or eff_r > it["box"].right:
                it["box"] = Rect(eff_l, it["box"].top, eff_r, it["box"].bottom)

        for idx in range(len(row) - 1):
            cur = row[idx]
            nxt = row[idx + 1]
            is_arrow_pair = cur["is_arrow"] or nxt["is_arrow"]
            both_captioned = (
                (not is_arrow_pair)
                and bool(cur["captions"] or cur["group_captions"])
                and bool(nxt["captions"] or nxt["group_captions"])
            )
            if is_arrow_pair:
                ar_it, sp_it = (cur, nxt) if cur["is_arrow"] else (nxt, cur)
                struct_gap = (
                    sp_it["struct_box"].left - ar_it["box"].right
                    if cur["is_arrow"]
                    else ar_it["box"].left - sp_it["struct_box"].right
                )
                full_gap = nxt["box"].left - cur["box"].right
                cbox = ar_it.get("cond_box")
                cond_dx = 0.0
                if cbox is not None:
                    cond_gap = (
                        sp_it["struct_box"].left - cbox.right
                        if cur["is_arrow"]
                        else cbox.left - sp_it["struct_box"].right
                    )
                    cond_dx = max(0.0, cond_struct_min_gap - cond_gap)
                dx = max(0.0, min_gap - struct_gap, 6.0 - full_gap, cond_dx)
            else:
                req_gap = captioned_species_gap if both_captioned else min_species_gap
                gap = nxt["box"].left - cur["box"].right
                dx = max(0.0, req_gap - gap)
            if dx > 1e-4:
                # 先找位于 cur 与 nxt 之间的 '+' 号以及位于 nxt 右侧的 '+' 号
                mid_pluses: list[ET.Element] = []
                right_pluses: list[ET.Element] = []
                for pt in row_pluses:
                    pp = _floats(pt.get("p"), 2)
                    if pp is None:
                        continue
                    if cur["struct_box"].right - 2.0 <= pp[0] <= nxt["struct_box"].left + 2.0:
                        mid_pluses.append(pt)
                    elif pp[0] > nxt["struct_box"].left + 2.0:
                        right_pluses.append(pt)
                for k in range(idx + 1, len(row)):
                    _shift_item(row[k], dx, 0.0)
                    if row[k].get("cond_box") is not None:
                        row[k]["cond_box"] = row[k]["cond_box"].moved(dx, 0.0)
                for pt in mid_pluses:
                    pp = _floats(pt.get("p"), 2)
                    if pp is not None:
                        new_cx = 0.5 * (cur["struct_box"].right + nxt["struct_box"].left)
                        _shift_element(pt, new_cx - pp[0], 0.0)
                    else:
                        _shift_element(pt, dx * 0.5, 0.0)
                for pt in right_pluses:
                    _shift_element(pt, dx, 0.0)
                if is_arrow_pair:
                    arrows_adjusted += 1

        # 若放大字号/箭头后整行宽度超出单页双栏安全宽（504 pt），温和回收多余空隙（严守最小净空与条件不越界）
        row_span_w = row[-1]["box"].right - row[0]["box"].left if len(row) >= 2 else 0.0
        if row_span_w > max_row_safe_w + 0.5:
            excess_w = row_span_w - max_row_safe_w
            for idx in range(len(row) - 1):
                if excess_w <= 0.1:
                    break
                cur = row[idx]
                nxt = row[idx + 1]
                is_arrow_pair = cur["is_arrow"] or nxt["is_arrow"]
                both_captioned = (
                    (not is_arrow_pair)
                    and bool(cur["captions"] or cur["group_captions"])
                    and bool(nxt["captions"] or nxt["group_captions"])
                )
                if is_arrow_pair:
                    ar_it, sp_it = (cur, nxt) if cur["is_arrow"] else (nxt, cur)
                    struct_gap = (
                        sp_it["struct_box"].left - ar_it["box"].right
                        if cur["is_arrow"]
                        else ar_it["box"].left - sp_it["struct_box"].right
                    )
                    full_gap = nxt["box"].left - cur["box"].right
                    slack = min(struct_gap - min_gap, full_gap - 6.0)
                    cbox = ar_it.get("cond_box")
                    if cbox is not None:
                        cond_gap = (
                            sp_it["struct_box"].left - cbox.right
                            if cur["is_arrow"]
                            else cbox.left - sp_it["struct_box"].right
                        )
                        slack = min(slack, cond_gap - cond_struct_min_gap)
                else:
                    req_gap = captioned_species_floor if both_captioned else min_species_gap
                    slack = (nxt["box"].left - cur["box"].right) - req_gap
                if slack > 0.5:
                    pull = min(slack, excess_w)
                    mid_pluses = []
                    right_pluses = []
                    for pt in row_pluses:
                        pp = _floats(pt.get("p"), 2)
                        if pp is None:
                            continue
                        if cur["struct_box"].right - 2.0 <= pp[0] <= nxt["struct_box"].left + 2.0:
                            mid_pluses.append(pt)
                        elif pp[0] > nxt["struct_box"].left + 2.0:
                            right_pluses.append(pt)
                    for k in range(idx + 1, len(row)):
                        _shift_item(row[k], -pull, 0.0)
                        if row[k].get("cond_box") is not None:
                            row[k]["cond_box"] = row[k]["cond_box"].moved(-pull, 0.0)
                    for pt in mid_pluses:
                        pp = _floats(pt.get("p"), 2)
                        if pp is not None:
                            new_cx = 0.5 * (cur["struct_box"].right + nxt["struct_box"].left)
                            _shift_element(pt, new_cx - pp[0], 0.0)
                    for pt in right_pluses:
                        _shift_element(pt, -pull, 0.0)
                    excess_w -= pull

    if container.tag == "group" and container.get("BoundingBox") is not None:
        gb = _live_container_bbox(container, fmap, preset) or _element_bbox(container)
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
    format_italics: bool = True,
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
    label_font_id = _ensure_font_in_table(root, preset.label_font, next_id_box)
    caption_font_id = _ensure_font_in_table(root, preset.caption_font, next_id_box)
    has_greek_nu = any(
        "\u03bd" in (txt := "".join(t.itertext()))
        or bool(re.search(r"(?<![A-Za-z0-9])h[v\u03bd](?![A-Za-z0-9])", txt))
        for t in root.iter("t")
        if t in targets
    )
    greek_font_id = (
        _ensure_font_in_table(root, GREEK_FONT_NAME, next_id_box)
        if has_greek_nu
        else None
    )
    has_cjk = any(
        bool(_CJK_RUN_RE.search("".join(t.itertext())))
        for t in root.iter("t")
        if t in targets
    )
    cjk_font_id = (
        _ensure_font_in_table(root, CJK_FONT_NAME, next_id_box, charset="gb2312")
        if has_cjk
        else None
    )

    try:
        orig_doc_bl = float(root.get("BondLength") or 0.0)
    except ValueError:
        orig_doc_bl = 0.0
    fallback_doc_bl = orig_doc_bl if orig_doc_bl > 0.1 else None

    try:
        base_caption_size = float(root.get("CaptionSize") or 10.0)
    except ValueError:
        base_caption_size = 10.0

    # 细节防坑 #1：仅全画布模式同步更新 <CDXML> 根节点样式属性与自定义色板；选区模式严禁触碰根节点属性
    if not is_selection_mode:
        root.set("BondLength", _fmt_num(preset.bond_length))
        root.set("LineWidth", _fmt_num(preset.line_width))
        root.set("BoldWidth", _fmt_num(preset.bold_width))
        root.set("BondSpacing", _fmt_num(preset.bond_spacing))
        root.set("HashSpacing", _fmt_num(preset.hash_spacing))
        root.set("MarginWidth", _fmt_num(preset.margin_width))
        root.set("ChainAngle", _fmt_num(preset.chain_angle))
        root.set("LabelFont", label_font_id)
        root.set("LabelSize", _fmt_num(preset.label_size))
        root.set("LabelFace", str(preset.label_face))
        root.set("LabelJustification", preset.label_justification or "Auto")
        root.set("CaptionFont", caption_font_id)
        root.set("CaptionSize", _fmt_num(preset.caption_size))
        if preset.caption_face:
            root.set("CaptionFace", str(preset.caption_face))
        else:
            root.attrib.pop("CaptionFace", None)
        root.set("CaptionJustification", preset.caption_justification or "Left")
        cdxml_extra = preset.cdxml_attrs or {}
        root.set("FractionalWidths", "yes" if cdxml_extra.get("fractional_widths", True) else "no")
        root.set("InterpretChemically", "yes" if cdxml_extra.get("interpret_chemically", True) else "no")
        if preset.magnification is not None:
            root.set("Magnification", str(int(preset.magnification)))
        _sync_colortable_for_preset(root, preset)

    parent_map = {child: parent for parent in root.iter() for child in parent}

    # 记录全文档所有顶层 <group> 缩放前外框，供多面板防垂直碰撞重排使用
    pre_page_group_bbs: dict[ET.Element, Rect] = {}
    for page in root.iter("page"):
        for grp in page.findall("group"):
            gbb = _element_bbox(grp)
            if gbb is not None:
                pre_page_group_bbs[grp] = gbb

    # 0. 对全组命中的机理顶层 <group> 执行整体一致等比缩放（同步覆盖虚线 <arrow LineType="Dashed">、左右拆分方括号、+ 号与标注）
    fragments_styled = 0
    handled_frags: set[ET.Element] = set()
    scaled_mech_groups: set[ET.Element] = set()
    top_group_scales: dict[ET.Element, float] = {}
    for page in root.iter("page"):
        for grp in page.findall("group"):
            if not (grp in targets and _has_mech_tag(grp)):
                continue
            if not all(sub in targets for sub in grp.iter() if sub.tag in _DRAWABLE_TAGS):
                continue
            cov_lens = _group_covalent_bond_lengths(grp, fallback_doc_bl=fallback_doc_bl)
            if cov_lens:
                m_scale = preset.bond_length / statistics.median(cov_lens)
            elif fallback_doc_bl is not None and fallback_doc_bl > 0.1:
                m_scale = preset.bond_length / fallback_doc_bl
            else:
                m_scale = 1.0
            grp_bb = pre_page_group_bbs.get(grp) or _element_bbox(grp)
            ax0, ay0 = (grp_bb.left, grp_bb.top) if grp_bb is not None else (0.0, 0.0)
            fragments_styled += _scale_mechanism_group(
                grp,
                ax0,
                ay0,
                m_scale,
                preset,
                is_selection_mode=is_selection_mode,
                handled_frags=handled_frags,
            )
            scaled_mech_groups.add(grp)
            if abs(m_scale - 1.0) > 1.5e-3:
                top_group_scales[grp] = m_scale

    pre_mech_bboxes: dict[ET.Element, Rect] = {}
    pre_mech_text_pos: dict[ET.Element, list[float]] = {}
    mech_groups_scaled: set[ET.Element] = set()
    scaled_overlays: set[ET.Element] = set()
    for grp in root.iter("group"):
        if grp in targets and _has_mech_tag(grp) and grp not in scaled_mech_groups:
            for sub in grp:
                if sub.tag in ("fragment", "arrow", "graphic") or (sub.tag == "t" and _has_mech_tag(sub)):
                    sbb = _element_bbox(sub)
                    if sbb is not None:
                        pre_mech_bboxes[sub] = sbb
                    if sub.tag == "t":
                        tp = _floats(sub.get("p"), 2)
                        if tp:
                            pre_mech_text_pos[sub] = tp

    # 1. 缩放片段并更新键样式（仅处理顶层 fragment，避免 nested superatom 与已整体缩放机理组重复缩放）
    scaled_frags: dict[ET.Element, tuple[Rect, Rect]] = {}
    for frag in root.iter("fragment"):
        if frag not in targets or frag in handled_frags:
            continue
        p = parent_map.get(frag)
        if p is not None and p.tag == "n":
            continue
        # 记录缩放前的锚点与比例，便于同步缩放局部选中机理阶段组的叠加原语与括号
        pre_pts = [
            pt for n in frag.findall("n") if (pt := _floats(n.get("p"), 2)) is not None
        ]
        ok, old_bb, new_bb, applied_scale = _style_fragment(
            frag,
            preset,
            is_selection_mode=is_selection_mode,
            fallback_doc_bl=fallback_doc_bl,
        )
        if ok:
            fragments_styled += 1
            if old_bb is not None and new_bb is not None:
                scaled_frags[frag] = (old_bb, new_bb)
            if abs(applied_scale - 1.0) > 1.5e-3:
                cur_anc = p
                while cur_anc is not None:
                    if cur_anc in pre_page_group_bbs:
                        top_group_scales[cur_anc] = max(top_group_scales.get(cur_anc, 1.0), applied_scale)
                        break
                    cur_anc = parent_map.get(cur_anc)
            if p is not None and p.tag == "group" and _has_coord_tag(p) and not _has_mech_tag(p) and p not in scaled_mech_groups and pre_pts and abs(applied_scale - 1.0) > 1e-4:
                c_scale = applied_scale
                cx = sum(pt[0] for pt in pre_pts) / len(pre_pts)
                cy = sum(pt[1] for pt in pre_pts) / len(pre_pts)
                updated_bracket_bb: tuple[float, float, float, float] | None = None
                for sib in p:
                    if _is_coord_bracket(sib):
                        gbb = _floats(sib.get("BoundingBox"), 4)
                        if gbb:
                            nx0 = cx + (gbb[0] - cx) * c_scale
                            ny0 = cy + (gbb[1] - cy) * c_scale
                            nx1 = cx + (gbb[2] - cx) * c_scale
                            ny1 = cy + (gbb[3] - cy) * c_scale
                            # 保护缩放后括号内边距，使用真实字体宽度外框确保 >= 10pt 净空、零裁剪 (MECH-02)
                            pad_x = max(10.0, 0.70 * preset.bond_length)
                            pad_y = max(7.0, 0.48 * preset.bond_length)
                            vis_span = _frag_visual_x_span(frag, default_fs=preset.label_size)
                            if vis_span is not None:
                                nx0 = min(nx0, vis_span[0] - pad_x)
                                nx1 = max(nx1, vis_span[1] + pad_x)
                            if new_bb is not None:
                                v_pad_lbl = max(0.58 * preset.label_size, 5.0)
                                ny0 = min(ny0, new_bb.top - v_pad_lbl - pad_y)
                                ny1 = max(ny1, new_bb.bottom + v_pad_lbl + pad_y)
                            sib.set("BoundingBox", f"{_fmt(nx0)} {_fmt(ny0)} {_fmt(nx1)} {_fmt(ny1)}")
                            updated_bracket_bb = (nx0, ny0, nx1, ny1)
                    elif sib.tag == "t" and _has_coord_tag(sib) and not _is_coord_bracket_charge(sib):
                        tp = _floats(sib.get("p"), 2)
                        if tp:
                            _shift_element(sib, (tp[0] - cx) * (c_scale - 1.0), (tp[1] - cy) * (c_scale - 1.0))
                for sib in p:
                    if _is_coord_bracket_charge(sib):
                        tp = _floats(sib.get("p"), 2)
                        if updated_bracket_bb is not None:
                            mark_dx = max(2.8, preset.ratio("bracket_mark_dx_bl", 0.20) * preset.bond_length)
                            tx = updated_bracket_bb[2] + mark_dx + 0.4
                            ty = updated_bracket_bb[1] + preset.label_size * 0.65
                            if tp:
                                _shift_element(sib, tx - tp[0], ty - tp[1])
                            else:
                                sib.set("p", f"{_fmt(tx)} {_fmt(ty)}")
                        elif tp:
                            _shift_element(sib, (tp[0] - cx) * (c_scale - 1.0), (tp[1] - cy) * (c_scale - 1.0))
            if p is not None and p.tag == "group" and _has_mech_tag(p) and p not in scaled_mech_groups and pre_pts and abs(applied_scale - 1.0) > 1e-4:
                scale = applied_scale
                mech_groups_scaled.add(p)
                cx = sum(pt[0] for pt in pre_pts) / len(pre_pts)
                cy = sum(pt[1] for pt in pre_pts) / len(pre_pts)
                for sib in p:
                    if sib not in scaled_overlays and _is_mech_overlay_text(sib):
                        tp = _floats(sib.get("p"), 2)
                        if tp and (
                            old_bb is None
                            or (
                                (old_bb.left - 24.0) <= tp[0] <= (old_bb.right + 24.0)
                                and (old_bb.top - 24.0) <= tp[1] <= (old_bb.bottom + 24.0)
                            )
                        ):
                            _shift_element(sib, (tp[0] - cx) * (scale - 1.0), (tp[1] - cy) * (scale - 1.0))
                            scaled_overlays.add(sib)
                    elif sib not in scaled_overlays and _is_mech_partial_graphic(sib):
                        gbb = _floats(sib.get("BoundingBox"), 4)
                        if gbb:
                            gmx = (gbb[0] + gbb[2]) / 2.0
                            gmy = (gbb[1] + gbb[3]) / 2.0
                            if (
                                old_bb is None
                                or (
                                    (old_bb.left - 24.0) <= gmx <= (old_bb.right + 24.0)
                                    and (old_bb.top - 24.0) <= gmy <= (old_bb.bottom + 24.0)
                                )
                            ):
                                nx0 = cx + (gbb[0] - cx) * scale
                                ny0 = cy + (gbb[1] - cy) * scale
                                nx1 = cx + (gbb[2] - cx) * scale
                                ny1 = cy + (gbb[3] - cy) * scale
                                sib.set("BoundingBox", f"{_fmt(nx0)} {_fmt(ny0)} {_fmt(nx1)} {_fmt(ny1)}")
                                scaled_overlays.add(sib)

    for grp in root.iter("group"):
        if grp not in mech_groups_scaled:
            continue
        for gr in grp:
            if not _is_mech_bracket(gr):
                continue
            old_gr = pre_mech_bboxes.get(gr)
            if old_gr is None:
                continue
            content_bb: Rect | None = None
            for sib in grp:
                if sib.tag in ("fragment", "arrow") or _is_mech_overlay_text(sib) or _is_mech_partial_graphic(sib):
                    pre_bb = pre_mech_bboxes.get(sib)
                    if pre_bb is None:
                        continue
                    if (
                        (old_gr.left - 2.0) <= pre_bb.cx <= (old_gr.right + 2.0)
                        and (old_gr.top - 2.0) <= pre_bb.cy <= (old_gr.bottom + 2.0)
                    ):
                        cur_bb = _element_bbox(sib)
                        if cur_bb is not None:
                            content_bb = cur_bb if content_bb is None else content_bb.union(cur_bb)
            if content_bb is None:
                continue
            if _has_mech_tag(gr, ("resonance_bracket",)):
                pad_x = preset.ratio("res_bracket_pad_x_bl", 0.49) * preset.bond_length
                pad_y = preset.ratio("res_bracket_pad_y_bl", 0.25) * preset.bond_length
            else:
                pad_x = preset.ratio("ts_bracket_pad_x_bl", 0.56) * preset.bond_length
                pad_y = preset.ratio("ts_bracket_pad_y_bl", 0.38) * preset.bond_length
            bx0 = content_bb.left - pad_x
            by0 = content_bb.top - pad_y
            bx1 = content_bb.right + pad_x
            by1 = content_bb.bottom + pad_y
            min_bh = 2.50 * preset.bond_length
            min_bw = 2.78 * preset.bond_length
            if by1 - by0 < min_bh:
                my = (by0 + by1) / 2.0
                by0, by1 = my - min_bh * 0.5, my + min_bh * 0.5
            if bx1 - bx0 < min_bw:
                mx = (bx0 + bx1) / 2.0
                bx0, bx1 = mx - min_bw * 0.5, mx + min_bw * 0.5
            gr.set("BoundingBox", f"{_fmt(bx0)} {_fmt(by0)} {_fmt(bx1)} {_fmt(by1)}")
            dx_m = bx1 - old_gr.right
            dy_m = by0 - old_gr.top
            for sib in grp:
                if _is_mech_bracket_mark(sib):
                    tp = pre_mech_text_pos.get(sib)
                    if tp and (
                        (old_gr.right - 2.0) <= tp[0] <= (old_gr.right + 22.0)
                        and (old_gr.top - 10.0) <= tp[1] <= (old_gr.bottom + 10.0)
                    ):
                        _shift_element(sib, dx_m, dy_m)

    # 2. 刷新受影响 <group> 的外框（仅对单分子组且向下放大时保护标题；跳过已整体缩放的机理组、自由能剖面图组与投料表组）
    for grp in root.iter("group"):
        if grp in targets and grp not in scaled_mech_groups and not _has_energy_tag(grp) and not _has_stoich_tag(grp):
            _refresh_group_bounds_and_caption(grp, preset, scaled_frags=scaled_frags)

    # 3. 更新所有目标箭头样式，并收集箭头附近条件文本（含多步反应 <group> 内箭头）
    cond_texts: set[ET.Element] = set()
    for arrow in root.iter("arrow"):
        if arrow in targets:
            if _in_stoich_block(arrow, parent_map):
                is_bold_rule = (arrow.get("LineType") or "").strip() == "Bold"
                lw_rule = round(max(1.2, preset.line_width * 1.8), 2) if is_bold_rule else round(max(0.6, preset.line_width), 2)
                arrow.set("LineWidth", _fmt_num(lw_rule))
                if is_bold_rule:
                    arrow.set("BoldWidth", _fmt_num(lw_rule))
                continue
            if _in_energy_block(arrow, parent_map):
                is_bold_bar = (arrow.get("LineType") or "").strip() == "Bold"
                has_head = (
                    (arrow.get("ArrowheadHead") or "").strip() not in ("", "None")
                    or (arrow.get("ArrowheadTail") or "").strip() not in ("", "None")
                )
                if is_bold_bar:
                    bold_lw = round(max(2.2, preset.bold_width * 1.15), 2)
                    arrow.set("LineWidth", _fmt_num(bold_lw))
                    arrow.set("BoldWidth", _fmt_num(bold_lw))
                elif not has_head:
                    arrow.set("LineWidth", _fmt_num(round(max(0.75, preset.line_width), 2)))
                else:
                    is_barrier = bool(arrow.get("ArrowheadTail"))
                    target_ar_lw = (
                        round(max(0.75, preset.line_width), 2)
                        if is_barrier
                        else round(max(0.85, preset.line_width * 1.15), 2)
                    )
                    arrow.set("LineWidth", _fmt_num(target_ar_lw))
                continue
            if _has_mech_tag(arrow, ("curved_arrow",)):
                arrow.set("LineWidth", _fmt_num(round(0.70 * preset.line_width, 3)))
                arrow.set("BoldWidth", _fmt_num(preset.bold_width))
                continue
            arrow.set("LineWidth", _fmt_num(preset.line_width))
            arrow.set("BoldWidth", _fmt_num(preset.bold_width))
            is_plain_dashed_line = (
                (arrow.get("LineType") or "").strip() == "Dashed"
                and not (arrow.get("ArrowheadHead") or "").strip()
                and not (arrow.get("ArrowheadTail") or "").strip()
            )
            if is_plain_dashed_line:
                continue
            container = parent_map.get(arrow)
            if container is not None:
                for ct in _arrow_attached_texts(container, arrow, targets):
                    cond_texts.add(ct)

    # 3b. 同步更新自由能剖面图块与投料表块内矢量线段线宽，确保满足目标期刊 PUB-02 底线
    for el in root.iter():
        if el not in targets or el.tag not in ("graphic", "curve"):
            continue
        if _in_stoich_block(el, parent_map):
            if el.tag == "graphic" and (el.get("GraphicType") or "").strip() == "Line":
                is_bold_rule = (el.get("LineType") or "").strip() == "Bold"
                lw_rule = round(max(1.2, preset.line_width * 1.8), 2) if is_bold_rule else round(max(0.6, preset.line_width), 2)
                el.set("LineWidth", _fmt_num(lw_rule))
                if is_bold_rule or el.get("BoldWidth") is not None:
                    el.set("BoldWidth", _fmt_num(lw_rule))
            continue
        if not _in_energy_block(el, parent_map):
            continue
        if el.tag == "graphic" and (el.get("GraphicType") or "").strip() != "Line":
            continue
        try:
            cur_lw = float(el.get("LineWidth") or preset.line_width)
        except ValueError:
            cur_lw = preset.line_width
        is_dashed = (el.get("LineType") or "").strip() == "Dashed"
        is_bold_bar = (el.get("LineType") or "").strip() == "Bold"
        if not is_dashed and (is_bold_bar or cur_lw >= 1.75):
            bold_lw = round(max(2.2, preset.bold_width * 1.15), 2)
            el.set("LineWidth", _fmt_num(bold_lw))
            if is_bold_bar or el.get("BoldWidth") is not None:
                el.set("BoldWidth", _fmt_num(bold_lw))
        elif cur_lw >= 1.1:
            el.set("LineWidth", _fmt_num(round(max(1.25, preset.line_width * 1.6), 2)))
        else:
            el.set("LineWidth", _fmt_num(round(max(0.75, preset.line_width), 2)))

    # 4. 格式化文本（原子标签 / 条件文本 / 标题保护 / 化学式上下标 / ACS 斜体构型 / <t BoundingBox> 同步刷新）
    font_map = {
        str(f.get("id")): str(f.get("name") or preset.font_name)
        for f in root.findall("./fonttable/font")
        if f.get("id")
    }
    texts_styled = 0
    formulas_formatted = 0
    titles_preserved = 0
    descriptors_italicized = 0
    for t in root.iter("t"):
        if t not in targets:
            continue
        if _in_stoich_block(t, parent_map):
            _apply_font_to_runs(
                t,
                caption_font_id,
                target_size=None,
                greek_font_id=greek_font_id,
                cjk_font_id=cjk_font_id,
            )
            s_pub = float(preset.publisher_constraints.get("nominal_scale", 1.0))
            pub_floor = max(5.0, float(preset.publisher_constraints.get("min_final_font_pt", 5.0)))
            for s_el in t.findall("s"):
                raw_sz = s_el.get("size")
                if not raw_sz:
                    continue
                try:
                    cur_sz = float(raw_sz)
                    cur_face = int(s_el.get("face") or "0")
                except ValueError:
                    continue
                fac = 0.75 if (cur_face & 96) in (32, 64) else 1.0
                min_eff = pub_floor * fac
                floor_src = max(7.0, math.ceil((min_eff / max(0.25, s_pub)) * 2.0 - 1e-9) / 2.0)
                if cur_sz * s_pub < min_eff - 0.05:
                    s_el.set("size", _fmt_num(floor_src))
            if t.get("BoundingBox") is not None:
                _refresh_text_bbox(t, font_map, preset.caption_font, preset.caption_size)
            texts_styled += 1
            continue
        if _in_energy_block(t, parent_map):
            _reformat_energy_y_axis_label(t, preset, caption_font_id)
            _apply_font_to_runs(
                t,
                caption_font_id,
                target_size=None,
                greek_font_id=greek_font_id,
                cjk_font_id=cjk_font_id,
            )
            s_pub = float(preset.publisher_constraints.get("nominal_scale", 1.0))
            pub_floor = max(5.0, float(preset.publisher_constraints.get("min_final_font_pt", 5.0)))
            for s_el in t.findall("s"):
                raw_sz = s_el.get("size")
                if not raw_sz:
                    continue
                try:
                    cur_sz = float(raw_sz)
                    cur_face = int(s_el.get("face") or "0")
                except ValueError:
                    continue
                fac = 0.75 if (cur_face & 96) in (32, 64) else 1.0
                min_eff = pub_floor * fac
                floor_src = max(9.0, math.ceil((min_eff / max(0.25, s_pub)) * 2.0 - 1e-9) / 2.0)
                if cur_sz * s_pub < min_eff - 0.05 or cur_sz < 9.0 - 1e-4:
                    s_el.set("size", _fmt_num(floor_src))
            if t.get("BoundingBox") is not None:
                _refresh_text_bbox(t, font_map, preset.caption_font, preset.caption_size)
            texts_styled += 1
            continue
        if _has_mech_tag(t):
            _apply_font_to_runs(
                t,
                caption_font_id,
                target_size=None,
                greek_font_id=greek_font_id,
                cjk_font_id=cjk_font_id,
            )
            # 随期刊放缩同步保障机理/循环标注字号：
            #   1) 放大至高底线期刊（Wiley/ASC）时，将低于终稿底线的字号提升至 ceil_0.5(floor / S_pub)；
            #   2) 缩小至小字号期刊（Nature/RSC）时，对 cycle_block 内部文本按 doc_scale 等比微缩并守住底线，避免缩图叠字。
            doc_scale = (
                preset.bond_length / fallback_doc_bl
                if (fallback_doc_bl is not None and fallback_doc_bl > 0.1)
                else 1.0
            )
            in_cyc_grp = False
            grp_scale = doc_scale
            cur_anc = parent_map.get(t)
            while cur_anc is not None:
                if _has_mech_tag(cur_anc, ("cycle_block",)):
                    in_cyc_grp = True
                if cur_anc in top_group_scales:
                    grp_scale = top_group_scales[cur_anc]
                cur_anc = parent_map.get(cur_anc)
            is_mech_bmark = _is_mech_bracket_mark(t)
            eff_scale = grp_scale if is_mech_bmark else doc_scale
            if eff_scale > 1.05 or ((in_cyc_grp or is_mech_bmark) and eff_scale < 0.95):
                s_pub = float(preset.publisher_constraints.get("nominal_scale", 1.0))
                pub_floor = max(5.0, float(preset.publisher_constraints.get("min_final_font_pt", 5.0)))
                resized_any = False
                for s_el in t.findall("s"):
                    raw_sz = s_el.get("size")
                    if not raw_sz:
                        continue
                    try:
                        cur_sz = float(raw_sz)
                        cur_face = int(s_el.get("face") or "0")
                    except ValueError:
                        continue
                    fac = 0.75 if (cur_face & 96) in (32, 64) else 1.0
                    min_eff = pub_floor * fac
                    floor_src = math.ceil((min_eff / s_pub) * 2.0 - 1e-9) / 2.0
                    if eff_scale > 1.05:
                        if cur_sz * s_pub < min_eff - 0.05:
                            s_el.set("size", _fmt_num(floor_src))
                            resized_any = True
                    elif (in_cyc_grp or is_mech_bmark) and eff_scale < 0.95:
                        scaled_sz = max(floor_src, round(cur_sz * eff_scale * 2.0) / 2.0)
                        if scaled_sz < cur_sz - 1e-4:
                            s_el.set("size", _fmt_num(scaled_sz))
                            resized_any = True
                if resized_any and t.get("BoundingBox") is not None:
                    _refresh_text_bbox(t, font_map, preset.caption_font, preset.caption_size)
            texts_styled += 1
            continue
        if _has_coord_tag(t):
            s_pub = float(preset.publisher_constraints.get("nominal_scale", 1.0))
            pub_floor = max(5.0, float(preset.publisher_constraints.get("min_final_font_pt", 5.0)))
            floor_src = math.ceil((pub_floor / max(0.25, s_pub)) * 2.0 - 1e-9) / 2.0
            if _is_coord_bracket_charge(t):
                btxt = "".join(t.itertext()).strip()
                bc_sz = max(
                    floor_src,
                    round(preset.label_size + 1.0, 1) if btxt in ("\u2212", "+", "-") else preset.label_size,
                )
                _apply_font_to_runs(
                    t,
                    label_font_id,
                    target_size=bc_sz,
                    greek_font_id=greek_font_id,
                    cjk_font_id=cjk_font_id,
                )
            else:
                lbl_sz = max(floor_src, round(preset.caption_size * 0.72, 1))
                _apply_font_to_runs(
                    t,
                    caption_font_id,
                    target_size=lbl_sz,
                    greek_font_id=greek_font_id,
                    cjk_font_id=cjk_font_id,
                )
            if t.get("BoundingBox") is not None:
                _refresh_text_bbox(t, font_map, preset.caption_font, preset.caption_size)
            texts_styled += 1
            continue
        parent = parent_map.get(t)
        is_atom_label = parent is not None and parent.tag == "n"
        if is_atom_label:
            eff_font_id = label_font_id
            eff_font_name = preset.label_font
            target_sz = preset.label_size
        elif t in cond_texts:
            eff_font_id = caption_font_id
            eff_font_name = preset.caption_font
            target_sz = preset.condition_size
        else:
            eff_font_id = caption_font_id
            eff_font_name = preset.caption_font
            target_sz = preset.caption_size
        kept_title, did_formula, did_italic = _style_text_element(
            t,
            eff_font_id,
            target_sz,
            base_caption_size,
            is_atom_label=is_atom_label,
            format_formulas=format_formulas,
            format_italics=format_italics,
            reset_all_text=reset_all_text,
            greek_font_id=greek_font_id,
            cjk_font_id=cjk_font_id,
        )
        if not is_atom_label and (t.get("BoundingBox") is not None or t.get("WordWrapWidth") is not None):
            _refresh_text_bbox(t, font_map, eff_font_name, target_sz)
        texts_styled += 1
        if kept_title:
            titles_preserved += 1
        if did_formula:
            formulas_formatted += 1
        if did_italic:
            descriptors_italicized += 1

    # 5. 同行基线对齐与箭头安全留白（覆盖 <page> 与反应式 <group> 容器）
    rows_aligned = 0
    arrows_adjusted = 0
    if align:
        for page in root.iter("page"):
            ra, aa = _align_rows_and_arrows(page, targets, preset, font_map=font_map)
            rows_aligned += ra
            arrows_adjusted += aa
        for grp in root.iter("group"):
            if grp in targets and (grp.findall("arrow") or len(grp.findall("fragment")) > 1):
                if _in_mech_block(grp, parent_map) or _in_energy_block(grp, parent_map) or _in_stoich_block(grp, parent_map):
                    continue
                ra, aa = _align_rows_and_arrows(grp, targets, preset, font_map=font_map)
                rows_aligned += ra
                arrows_adjusted += aa

    # 6. 全画布缩放后保护组左缘 >= 36pt、防止多面板垂直碰撞、散落独立多分子紧凑重排、对齐混合画布（反应式+投料表）、归一化虚胖 WidthPages 并收束越界 WordWrapWidth
    if not is_selection_mode:
        if top_group_scales:
            _reflow_scaled_top_groups(
                root,
                pre_page_group_bbs,
                top_group_scales,
                font_map=font_map,
                preset=preset,
            )
        if align:
            _reflow_scattered_standalone_fragments(root, targets, preset, font_map)
        _align_mixed_scheme_and_stoich_groups(root, font_map, preset)
        normalize_bloated_page_width_pages(root, font_map=font_map, preset=preset)
        _clamp_text_word_wrap_widths(root, font_map, preset)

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
        descriptors_italicized=descriptors_italicized,
    )
