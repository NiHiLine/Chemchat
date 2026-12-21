"""把 Layout 写成 CDXML（只负责 XML 输出，不做排版计算；无 RDKit / ChemDraw 依赖）。

坐标约定：CDXML 单位 pt，y 轴向下。

原子标签有两种写法：
  · native_labels=True（默认）：节点只写元素、电荷、氢数这些化学属性，不写文字标签，
    由 ChemDraw 自己生成并排版标签（H 放哪一侧、怎样避开键，用的是它自己的算法）。
    此时编辑结构，标签会跟着重新计算。
  · native_labels=False：自己手写标签文字和对齐方式（HN / NH、上下标电荷）。
    此时同一节点同时有 NumHydrogens 和手写文本，ChemDraw 里个别环内 NH 的 H 会被排到环附近。"""
from __future__ import annotations
import itertools
from xml.sax.saxutils import escape

from .labels import compute_labels, needs_label
from .layout import Layout, arrange
from .model import BOND_LEN, Atom2D, Bond2D, Mol2D          # noqa: F401  （Atom2D 等供外部便利导入）
from .richtext import Run, rich_runs, runs_to_cdxml
from .styles import DEFAULT_STYLE, StylePreset, get_style
from .tidy import text_width

__all__ = [
    "FONT_ID",
    "GREEK_FONT_ID",
    "GREEK_FONT_NAME",
    "CJK_FONT_ID",
    "CJK_FONT_NAME",
    "Atom2D",
    "Bond2D",
    "Mol2D",
    "write_cdxml",
    "build_cdxml",
]

FONT_ID = 3          # 对应 fonttable 里的主正文字体（默认 Arial）
GREEK_FONT_ID = 4    # 对应 fonttable 里的衬线希腊字体（用于斜体 ν 呈现弧形右笔）
GREEK_FONT_NAME = "Times New Roman"
CJK_FONT_ID = 5      # 对应 fonttable 里的无衬线中文字体（避免宋体伪粗体粘连糊字）
CJK_FONT_NAME = "Microsoft YaHei"


def _fmt(v: float) -> str:
    return f"{v:.2f}"


def _wrap_width(s: str, size: float) -> int:
    """给文本对象显式声明的换行宽度（INT16，单位：屏幕像素@100%，约等于 pt）。

    规范：未给 WordWrapWidth 时换行"未定义"，ChemDraw 的做法是文字碰到页面边缘就自动折行——
    名称靠近页面（海报分页）边界时会被折成一团。所以每个文本都明确声明一个足够宽的值，
    远大于估算的文字宽度，使它永远不会换行。"""
    return int(max(80.0, 1.6 * text_width(s, size) + 24.0) + 0.999)


def _text_el(tid, x, y, s, size, face=0, just="Center", extra="") -> str:
    return (f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" Justification="{just}" '
            f'WordWrapWidth="{_wrap_width(s, size)}" InterpretChemically="no"{extra}>'
            f'<s font="{FONT_ID}" size="{size}" face="{face}">{escape(s)}</s></t>')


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
) -> str:
    resolved = runs if runs is not None else rich_runs(
        s,
        base_face=base_face,
        formulas=formulas,
        italics=italics,
        formula_mode=formula_mode,
    )
    if not resolved:
        return _text_el(tid, x, y, s, size, face=base_face, just=just, extra=extra)
    inner = runs_to_cdxml(resolved, FONT_ID, size, greek_font_id=GREEK_FONT_ID)
    return (
        f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" Justification="{just}" '
        f'WordWrapWidth="{_wrap_width(s, size)}" InterpretChemically="no"{extra}>'
        f'{inner}</t>'
    )


def _fragment(mol: Mol2D, dx: float, dy: float, ids, size: float, native_labels: bool) -> str:
    n = len(mol.atoms)
    has_nbrs = [False] * n
    for b in mol.bonds:
        has_nbrs[b.a] = has_nbrs[b.b] = True
    labels = {} if native_labels else compute_labels(mol, size)
    x0, y0, x1, y1 = mol.bbox()
    atom_id = {}
    parts = [f'<fragment id="{next(ids)}" BoundingBox="{_fmt(x0+dx)} {_fmt(y0+dy)} '
             f'{_fmt(x1+dx)} {_fmt(y1+dy)}">']
    for i, a in enumerate(mol.atoms):
        atom_id[i] = next(ids)
        ax, ay = a.x + dx, a.y + dy
        attrs = f'id="{atom_id[i]}" p="{_fmt(ax)} {_fmt(ay)}"'
        if a.z != 6:
            attrs += f' Element="{a.z}"'
        if a.charge:
            attrs += f' Charge="{a.charge}"'
        if native_labels:                               # 只写化学属性，标签交给 ChemDraw
            if needs_label(a, has_nbrs[i]):
                attrs += f' NumHydrogens="{a.h}"'
            parts.append(f"<n {attrs}/>")
            continue
        if i not in labels:
            parts.append(f"<n {attrs}/>")
            continue
        text, just, pdx = labels[i]
        attrs += f' NumHydrogens="{a.h}"'
        runs = f'<s font="{FONT_ID}" size="{size}" face="96">{escape(text)}</s>'
        if a.charge:
            sign = (str(abs(a.charge)) if abs(a.charge) > 1 else "") + ("+" if a.charge > 0 else "-")
            # CDXML face 位：32=下标，64=上标，96=化学式。电荷应为上标(64)，用 ASCII 的 +/-
            runs += f'<s font="{FONT_ID}" size="{size}" face="64">{sign}</s>'
        parts.append(
            f'<n {attrs}><t id="{next(ids)}" p="{_fmt(ax+pdx)} {_fmt(ay+size*0.36)}" '
            f'LabelJustification="{just}" LabelAlignment="{just}">{runs}</t></n>')
    for b in mol.bonds:
        disp = {"wedge": ' Display="WedgeBegin"', "hash": ' Display="WedgedHashBegin"'}.get(b.stereo, "")
        parts.append(f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{b.order}"{disp}/>')
    parts.append("</fragment>")
    return "".join(parts)


def write_cdxml(layout: Layout, native_labels: bool = True, style: str | StylePreset | None = None) -> str:
    preset = style if isinstance(style, StylePreset) else get_style(style)
    fs = layout.font_size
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
            )
        )
    for c in layout.cells:
        m = c.mol
        grp = [f'<group id="{next(ids)}">', _fragment(m, c.dx, c.dy, ids, fs, native_labels)]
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
                )
            )
        if m.formula:
            grp.append(_text_el(next(ids), c.cx, c.formula_y, m.formula, fs - 1, face=96))
        grp.append("</group>")
        body.append("".join(grp))
    body_str = "\n".join(body)
    cjk_font_xml = (
        f'<font id="{CJK_FONT_ID}" charset="gb2312" name="{CJK_FONT_NAME}"/>'
        if (f'font="{CJK_FONT_ID}"' in body_str or any("\u4e00" <= ch <= "\u9fff" for ch in body_str))
        else ""
    )
    pw, ph = _fmt(layout.width), _fmt(layout.height)
    head = ('<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            f'<CDXML CreationProgram="chemdraw_agent" BoundingBox="0 0 {pw} {ph}" '
            f'BondLength="{preset.bond_length}" BoldWidth="{preset.bold_width}" LineWidth="{preset.line_width}" MarginWidth="{preset.margin_width}" '
            f'HashSpacing="{preset.hash_spacing}" LabelFont="{FONT_ID}" LabelSize="{preset.label_size}" LabelFace="96" '
            f'CaptionFont="{FONT_ID}" CaptionSize="{preset.caption_size}">\n'
            f'<fonttable><font id="{FONT_ID}" charset="iso-8859-1" name="{preset.font_name}"/>'
            f'<font id="{GREEK_FONT_ID}" charset="iso-8859-1" name="{GREEK_FONT_NAME}"/>{cjk_font_xml}</fonttable>\n'
            f'<page id="{next(ids)}" BoundingBox="0 0 {pw} {ph}" HeightPages="{layout.hp}" '
            f'WidthPages="{layout.wp}" DrawingSpace="poster">\n')
    return head + body_str + "\n</page>\n</CDXML>\n"


def build_cdxml(mols: list[Mol2D], native_labels: bool = True, style: str | StylePreset | None = None, **layout_kwargs) -> tuple[str, dict]:
    """排版并生成 CDXML；返回 (xml, 布局信息字典)。layout_kwargs 见 layout.arrange。"""
    layout = arrange(mols, **layout_kwargs)
    return write_cdxml(layout, native_labels, style=style), layout.as_info()
