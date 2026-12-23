"""把 Layout 写成 CDXML（只负责 XML 输出，不做排版计算；无 RDKit / ChemDraw 依赖）。

坐标约定：CDXML 单位 pt，y 轴向下。

原子标签有两种写法：
  · native_labels=True（默认）：节点只写元素、电荷、氢数、同位素与自由基等化学属性，不写文字标签，
    由 ChemDraw 自己生成并排版标签（H 放哪一侧、怎样避开键，用的是它自己的算法）。
    此时编辑结构，标签会跟着重新计算。
  · native_labels=False：自己手写标签文字和对齐方式（HN / NH、上下标电荷）。
    此时同一节点同时有 NumHydrogens 和手写文本，ChemDraw 里个别环内 NH 的 H 会被排到环附近。"""
from __future__ import annotations
import itertools
from xml.sax.saxutils import escape

from .labels import compute_labels, explicit_single_carbon_labels, needs_label
from .layout import Layout, arrange
from .model import BOND_LEN, Atom2D, Bond2D, Mol2D, bond_display_attr          # noqa: F401  （Atom2D 等供外部便利导入）
from .richtext import Run, rich_runs, runs_to_cdxml
from .styles import DEFAULT_STYLE, StylePreset, get_style
from .tidy import text_width
from .xml_emit.doc import (
    CAPTION_FONT_ID,
    CJK_FONT_ID,
    CJK_FONT_NAME,
    FONT_ID,
    GREEK_FONT_ID,
    GREEK_FONT_NAME,
    caption_font_id_for_preset,
    wrap_cdxml_document,
)

__all__ = [
    "FONT_ID",
    "GREEK_FONT_ID",
    "GREEK_FONT_NAME",
    "CJK_FONT_ID",
    "CJK_FONT_NAME",
    "CAPTION_FONT_ID",
    "Atom2D",
    "Bond2D",
    "Mol2D",
    "write_cdxml",
    "build_cdxml",
]


def _fmt(v: float) -> str:
    return f"{v:.2f}"


def _wrap_width(s: str, size: float) -> int:
    """给文本对象显式声明的换行宽度（INT16，单位：屏幕像素@100%，约等于 pt）。

    规范：未给 WordWrapWidth 时换行"未定义"，ChemDraw 的做法是文字碰到页面边缘就自动折行——
    名称靠近页面（海报分页）边界时会被折成一团。所以每个文本都明确声明一个足够宽的值，
    远大于估算的文字宽度，使它永远不会换行。"""
    return int(max(80.0, 1.6 * text_width(s, size) + 24.0) + 0.999)


def _text_el(tid, x, y, s, size, face=0, just="Center", extra="", font_id=FONT_ID) -> str:
    inner = runs_to_cdxml(
        [(s, face)],
        font_id,
        size,
        greek_font_id=GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
    )
    return (
        f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" Justification="{just}" '
        f'WordWrapWidth="{_wrap_width(s, size)}" InterpretChemically="no"{extra}>'
        f'{inner}</t>'
    )


def _rich_text_el(
    tid,
    x,
    y,
    s,
    size,
    *,
    base_face: int = 0,
    just: str = "Center",
    extra: str = "",
    formulas: bool = True,
    italics: bool = True,
    formula_mode: str = "explicit",
    runs: list[Run] | None = None,
    font_id: int = FONT_ID,
) -> str:
    resolved = runs if runs is not None else rich_runs(
        s,
        base_face=base_face,
        formulas=formulas,
        italics=italics,
        formula_mode=formula_mode,
    )
    if not resolved:
        return _text_el(tid, x, y, s, size, face=base_face, just=just, extra=extra, font_id=font_id)
    inner = runs_to_cdxml(
        resolved,
        font_id,
        size,
        greek_font_id=GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
    )
    return (
        f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" Justification="{just}" '
        f'WordWrapWidth="{_wrap_width(s, size)}" InterpretChemically="no"{extra}>'
        f'{inner}</t>'
    )


def _custom_label_just(mol: Mol2D, idx: int) -> str:
    """根据配体/自定义标签原子的邻接方向推断对齐方式。"""
    ax = mol.atoms[idx].x
    dxs = []
    for b in mol.bonds:
        if b.a == idx:
            dxs.append(mol.atoms[b.b].x - ax)
        elif b.b == idx:
            dxs.append(mol.atoms[b.a].x - ax)
    if not dxs:
        return "Center"
    avg_dx = sum(dxs) / len(dxs)
    if avg_dx > 1.5:
        return "Right"
    if avg_dx < -1.5:
        return "Left"
    return "Center"


def _fragment(mol: Mol2D, dx: float, dy: float, ids, size: float, native_labels: bool) -> str:
    n = len(mol.atoms)
    has_nbrs = [False] * n
    for b in mol.bonds:
        has_nbrs[b.a] = has_nbrs[b.b] = True
    labels = {} if native_labels else compute_labels(mol, size)
    single_c = explicit_single_carbon_labels(mol, size)
    if not native_labels and single_c:
        for idx_c, info_c in single_c.items():
            if idx_c not in labels:
                labels[idx_c] = info_c
    x0, y0, x1, y1 = mol.bbox()
    atom_id = {}
    coord_tag = (getattr(mol, "coord_tag", "") or "").strip()
    parts = [f'<fragment id="{next(ids)}" BoundingBox="{_fmt(x0+dx)} {_fmt(y0+dy)} '
             f'{_fmt(x1+dx)} {_fmt(y1+dy)}">']
    if coord_tag:
        parts.append(
            f'<objecttag id="{next(ids)}" Name="ChemChat_Coord" Value="{escape(coord_tag)}"/>'
        )
    half = size * 0.36
    for i, a in enumerate(mol.atoms):
        atom_id[i] = next(ids)
        ax, ay = a.x + dx, a.y + dy
        attrs = f'id="{atom_id[i]}" p="{_fmt(ax)} {_fmt(ay)}"'
        if a.z != 6:
            attrs += f' Element="{a.z}"'
        if a.charge:
            attrs += f' Charge="{a.charge}"'
        iso = int(getattr(a, "isotope", 0) or 0)
        if iso > 0:
            attrs += f' Isotope="{iso}"'
        rad = int(getattr(a, "radical", 0) or 0)
        if rad == 1:
            attrs += ' Radical="Doublet"'
        elif rad >= 2:
            attrs += ' Radical="Triplet"'
        if getattr(a, "ignore_warnings", False):
            attrs += ' IgnoreWarnings="yes"'
        acol = getattr(a, "color", None)
        if acol is not None:
            attrs += f' color="{int(acol)}"'
        custom_lbl = (getattr(a, "label", "") or "").strip()
        if custom_lbl:
            just = _custom_label_just(mol, i)
            t_pdx = half if just == "Right" else (0.0 if just == "Center" else -half)
            runs = f'<s font="{FONT_ID}" size="{size}" face="96">{escape(custom_lbl)}</s>'
            if a.charge:
                sign = (str(abs(a.charge)) if abs(a.charge) > 1 else "") + ("+" if a.charge > 0 else "\u2212")
                runs += f'<s font="{FONT_ID}" size="{size}" face="64">{sign}</s>'
            parts.append(
                f'<n {attrs}><t id="{next(ids)}" p="{_fmt(ax+t_pdx)} {_fmt(ay+size*0.36)}" '
                f'Justification="{just}" LabelJustification="{just}" LabelAlignment="{just}">{runs}</t></n>'
            )
            continue
        if native_labels:                               # 只写化学属性，标签交给 ChemDraw（单碳分子显式标 H3C/CH3）
            if i in single_c:
                text, just, _ = single_c[i]
                t_pdx = half if just == "Right" else (0.0 if just == "Center" else -half)
                attrs += f' NumHydrogens="{a.h}"'
                runs = f'<s font="{FONT_ID}" size="{size}" face="96">{escape(text)}</s>'
                parts.append(
                    f'<n {attrs}><t id="{next(ids)}" p="{_fmt(ax+t_pdx)} {_fmt(ay+size*0.36)}" '
                    f'Justification="{just}" LabelJustification="{just}" LabelAlignment="{just}">{runs}</t></n>'
                )
                continue
            if needs_label(a, has_nbrs[i]) or rad > 0 or iso > 0:
                attrs += f' NumHydrogens="{a.h}"'
            parts.append(f"<n {attrs}/>")
            continue
        if i not in labels:
            if rad > 0 or iso > 0:
                attrs += f' NumHydrogens="{a.h}"'
            parts.append(f"<n {attrs}/>")
            continue
        text, just, _ = labels[i]
        t_pdx = half if just == "Right" else (0.0 if just == "Center" else -half)
        attrs += f' NumHydrogens="{a.h}"'
        runs = f'<s font="{FONT_ID}" size="{size}" face="96">{escape(text)}</s>'
        if a.charge:
            sign = (str(abs(a.charge)) if abs(a.charge) > 1 else "") + ("+" if a.charge > 0 else "\u2212")
            # CDXML face 位：32=下标，64=上标，96=化学式。负电荷使用真减号 U+2212
            runs += f'<s font="{FONT_ID}" size="{size}" face="64">{sign}</s>'
        parts.append(
            f'<n {attrs}><t id="{next(ids)}" p="{_fmt(ax+t_pdx)} {_fmt(ay+size*0.36)}" '
            f'Justification="{just}" LabelJustification="{just}" LabelAlignment="{just}">{runs}</t></n>')
    for b in mol.bonds:
        disp_val = bond_display_attr(b)
        disp = f' Display="{disp_val}"' if disp_val else ""
        bcol = getattr(b, "color", None)
        col_attr = f' color="{int(bcol)}"' if bcol is not None else ""
        if coord_tag and disp_val in ("Dative", "Dash", "Bold", "Wavy", "WedgeBegin", "WedgedHashBegin"):
            parts.append(
                f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{b.order}"{disp}{col_attr}>'
                f'<objecttag id="{next(ids)}" Name="ChemChat_Coord" Value="{escape(coord_tag)}"/></b>'
            )
        else:
            parts.append(
                f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{b.order}"{disp}{col_attr}/>'
            )
    parts.append("</fragment>")
    return "".join(parts)


def write_cdxml(layout: Layout, native_labels: bool = True, style: str | StylePreset | None = None) -> str:
    preset = style if isinstance(style, StylePreset) else get_style(style)
    fs = layout.font_size
    cap_fid = caption_font_id_for_preset(preset)
    ids = itertools.count(100)
    body = []
    if layout.title:
        body.append(
            _rich_text_el(
                next(ids),
                layout.title_cx,
                layout.title_y,
                layout.title,
                fs + 4,
                base_face=1,
                formulas=True,
                italics=True,
                formula_mode="explicit",
                font_id=cap_fid,
            )
        )
    for c in layout.cells:
        m = c.mol
        grp = [f'<group id="{next(ids)}">']
        ctag = (getattr(m, "coord_tag", "") or "").strip()
        if ctag:
            grp.append(f'<objecttag id="{next(ids)}" Name="ChemChat_Coord" Value="{escape(ctag)}"/>')
        grp.append(_fragment(m, c.dx, c.dy, ids, fs, native_labels))
        for lx, ly, ltext, lface, lratio in getattr(m, "extra_labels", []) or []:
            grp.append(_text_el(next(ids), c.dx + lx, c.dy + ly, ltext, max(6.0, fs * lratio), face=lface, font_id=cap_fid))
        if m.name and m.name.strip():
            grp.append(
                _rich_text_el(
                    next(ids),
                    c.cx,
                    c.name_y,
                    m.name,
                    fs,
                    base_face=1,
                    formulas=True,
                    italics=True,
                    formula_mode="explicit",
                    font_id=cap_fid,
                )
            )
        if m.sub and m.sub.strip() not in ("·", ".", "-", "_"):
            grp.append(
                _rich_text_el(
                    next(ids),
                    c.cx,
                    c.sub_y,
                    m.sub.strip(),
                    fs - 1,
                    base_face=0,
                    formulas=True,
                    italics=True,
                    formula_mode="explicit",
                    font_id=cap_fid,
                )
            )
        if m.formula:
            grp.append(_text_el(next(ids), c.cx, c.formula_y, m.formula, fs - 1, face=96, font_id=cap_fid))
        grp.append("</group>")
        body.append("".join(grp))
    body_str = "\n".join(body)
    return wrap_cdxml_document(
        body_str,
        preset,
        layout.width,
        layout.height,
        width_pages=layout.wp,
        height_pages=layout.hp,
        drawing_space="poster",
        include_cjk=None,
        include_xml_header=True,
        page_id=next(ids),
        creation_program="chemdraw_agent",
    )


def build_cdxml(mols: list[Mol2D], native_labels: bool = True, style: str | StylePreset | None = None, **layout_kwargs) -> tuple[str, dict]:
    """排版并生成 CDXML；返回 (xml, 布局信息字典)。layout_kwargs 见 layout.arrange。"""
    layout = arrange(mols, **layout_kwargs)
    return write_cdxml(layout, native_labels, style=style), layout.as_info()
