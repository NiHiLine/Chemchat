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
import math
from xml.sax.saxutils import escape

from .geom.metrics import FACE_FORMULA, measure_run_width
from .labels import H_FIRST_WHEN_ISOLATED, compute_labels, explicit_single_carbon_labels, isolated_atom_formula, needs_label
from .layout import Layout, arrange, real_rich_line_width, wrap_mol_caption
from .model import BOND_LEN, Atom2D, Bond2D, Mol2D, bond_display_attr, bond_xml_order_display  # noqa: F401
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


def _text_el(
    tid,
    x,
    y,
    s,
    size,
    face=0,
    just="Center",
    extra="",
    font_id=FONT_ID,
    *,
    debold_cjk: bool = True,
) -> str:
    inner = runs_to_cdxml(
        [(s, face)],
        font_id,
        size,
        greek_font_id=GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
        debold_cjk=debold_cjk,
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
    debold_cjk: bool = True,
) -> str:
    resolved = runs if runs is not None else rich_runs(
        s,
        base_face=base_face,
        formulas=formulas,
        italics=italics,
        formula_mode=formula_mode,
        debold_cjk=debold_cjk,
    )
    if not resolved:
        return _text_el(
            tid,
            x,
            y,
            s,
            size,
            face=base_face,
            just=just,
            extra=extra,
            font_id=font_id,
            debold_cjk=debold_cjk,
        )
    inner = runs_to_cdxml(
        resolved,
        font_id,
        size,
        greek_font_id=GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
        debold_cjk=debold_cjk,
    )
    return (
        f'<t id="{tid}" p="{_fmt(x)} {_fmt(y)}" Justification="{just}" '
        f'WordWrapWidth="{_wrap_width(s, size)}" InterpretChemically="no"{extra}>'
        f'{inner}</t>'
    )


_RIGHT_ALIGN_CANONICAL_LABELS: dict[str, str] = {
    "H3C": "CH3",
    "H2C": "CH2",
    "HC": "CH",
    "HO": "OH",
    "H2N": "NH2",
    "HN": "NH",
    "H3N": "NH3",
    "Ph3P": "PPh3",
    "Me3P": "PMe3",
    "Et3P": "PEt3",
    "Cy3P": "PCy3",
    "R3P": "PR3",
    "OC": "CO",
    "NC": "CN",
    "F3C": "CF3",
    "O2N": "NO2",
    "HS": "SH",
    "MeO": "OMe",
    "EtO": "OEt",
    "AcO": "OAc",
    "TfO": "OTf",
    "TsO": "OTs",
    "MsO": "OMs",
    "HOOC": "COOH",
    "OHC": "CHO",
    "H2O": "OH2",
}

# ChemDraw 23.1.1 原生可无警告解析的单价有机/无机基团与中性配位给体标签
_CHEMDRAW_NATIVE_MONO_LABELS: frozenset[str] = frozenset({
    "Me", "Et", "Pr", "iPr", "nPr", "Bu", "nBu", "sBu", "tBu", "Ph", "Bn", "Bz",
    "Ac", "OAc", "OTf", "OTs", "OMs", "OMe", "OEt", "OH", "NH2", "CN", "NO2",
    "CF3", "CH3", "SH", "TMS", "TBS", "TBDMS", "TIPS", "Boc", "Cbz", "Fmoc",
    "COOH", "CHO", "COOMe", "COOEt", "Mes", "Cy", "t-Bu", "i-Pr", "n-Bu", "n-Pr", "s-Bu",
})
_CHEMDRAW_NATIVE_DATIVE_DONORS: frozenset[str] = frozenset({
    "PPh3", "PMe3", "PEt3", "PCy3", "NH3", "CO", "H2O", "OH2",
})


def _cdxml_atom_label_text(text: str, just: str) -> str:
    """ChemDraw 23.1.1 在 `LabelAlignment="Right"` 下会自动反序渲染化学式，故右侧对齐须输出正向标准式。"""
    if just == "Right":
        return _RIGHT_ALIGN_CANONICAL_LABELS.get(text, text)
    return text


def _coord_objecttag_xml(tid: int, coord_tag: str) -> str:
    return (
        f'<objecttag id="{tid}" TagType="String" Visible="no" Persistent="yes" '
        f'Name="ChemChat_Coord" Value="{escape(coord_tag)}"/>'
    )


def _needs_nickname_wrapper(label: str, *, has_dative_bond: bool) -> bool:
    """判断自定义配体缩写是否需要包裹为 ChemDraw 原生 `NodeType="Nickname"` 合法子片段以消除全部 Warning。"""
    s = (label or "").strip()
    if not s:
        return False
    if s in _CHEMDRAW_NATIVE_MONO_LABELS:
        return False
    if has_dative_bond and s in _CHEMDRAW_NATIVE_DATIVE_DONORS:
        return False
    return True


def _nickname_inner_fragment_xml(ids, ax: float, ay: float, nbr_x: float, nbr_y: float) -> str:
    """生成 ChemDraw 23.1.1 合法的最小 Nickname 隐藏子片段（C(H3)-ExternalConnectionPoint），确保零 Warning。"""
    fid = next(ids)
    n1 = next(ids)
    ecp = next(ids)
    bid = next(ids)
    return (
        f'<fragment id="{fid}">'
        f'<n id="{n1}" p="{_fmt(ax)} {_fmt(ay)}" Element="6" NumHydrogens="3"/>'
        f'<n id="{ecp}" p="{_fmt(nbr_x)} {_fmt(nbr_y)}" NodeType="ExternalConnectionPoint"/>'
        f'<b id="{bid}" B="{n1}" E="{ecp}" Order="1"/>'
        f"</fragment>"
    )


def _custom_label_just(mol: Mol2D, idx: int) -> str:
    """根据配体/自定义标签原子的邻接方向推断对齐方式。"""
    ax, ay = mol.atoms[idx].x, mol.atoms[idx].y
    vecs: list[tuple[float, float]] = []
    for b in mol.bonds:
        if b.a == idx:
            vecs.append((mol.atoms[b.b].x - ax, mol.atoms[b.b].y - ay))
        elif b.b == idx:
            vecs.append((mol.atoms[b.a].x - ax, mol.atoms[b.a].y - ay))
    if not vecs:
        return "Center"
    if len(vecs) == 1:
        dx, dy = vecs[0]
        blen = math.hypot(dx, dy)
        text = (getattr(mol.atoms[idx], "label", "") or "").strip()
        if (
            blen > 1e-6
            and abs(dx) < 0.25 * blen
            and dy > 0.0
            and len(text) >= 2
            and text.startswith("C")
            and any(ch.isdigit() for ch in text)
        ):
            return "Left"
    avg_dx = sum(dx for dx, _ in vecs) / len(vecs)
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
    x0, y0, x1, y1 = mol.inner_bbox()
    atom_id = {}
    coord_tag = (getattr(mol, "coord_tag", "") or "").strip()
    parts = [f'<fragment id="{next(ids)}" BoundingBox="{_fmt(x0+dx)} {_fmt(y0+dy)} '
             f'{_fmt(x1+dx)} {_fmt(y1+dy)}">']
    if coord_tag:
        parts.append(_coord_objecttag_xml(next(ids), coord_tag))
    dative_atoms = {idx for b in mol.bonds if bond_xml_order_display(b)[0] == "dative" for idx in (b.a, b.b)}
    first_nbr: dict[int, int] = {}
    for b in mol.bonds:
        first_nbr.setdefault(b.a, b.b)
        first_nbr.setdefault(b.b, b.a)
    frag_graphics: list[str] = []
    half = size * 0.36
    for i, a in enumerate(mol.atoms):
        atom_id[i] = next(ids)
        ax, ay = a.x + dx, a.y + dy
        attrs = f'id="{atom_id[i]}" p="{_fmt(ax)} {_fmt(ay)}"'
        custom_lbl = (getattr(a, "label", "") or "").strip()
        use_nick = bool(custom_lbl) and _needs_nickname_wrapper(
            _cdxml_atom_label_text(custom_lbl, _custom_label_just(mol, i)),
            has_dative_bond=(i in dative_atoms),
        )
        if use_nick:
            attrs += ' NodeType="Nickname"'
        elif a.z != 6:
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
        if custom_lbl:
            just = _custom_label_just(mol, i)
            emit_lbl = _cdxml_atom_label_text(custom_lbl, just)
            t_pdx = half if just == "Right" else (0.0 if just == "Center" else -half)
            runs = f'<s font="{FONT_ID}" size="{size}" face="96">{escape(emit_lbl)}</s>'
            if a.charge:
                sign = (str(abs(a.charge)) if abs(a.charge) > 1 else "") + ("+" if a.charge > 0 else "\u2212")
                runs += f'<s font="{FONT_ID}" size="{size}" face="64">{sign}</s>'
            nick_frag = ""
            if use_nick:
                nb_i = first_nbr.get(i)
                nb_x = (mol.atoms[nb_i].x + dx) if nb_i is not None else (ax + 14.4)
                nb_y = (mol.atoms[nb_i].y + dy) if nb_i is not None else ay
                nick_frag = _nickname_inner_fragment_xml(ids, ax, ay, nb_x, nb_y)
            parts.append(
                f'<n {attrs}>{nick_frag}<t id="{next(ids)}" p="{_fmt(ax+t_pdx)} {_fmt(ay+size*0.36)}" '
                f'Justification="{just}" LabelJustification="{just}" LabelAlignment="{just}">{runs}</t></n>'
            )
            continue
        if native_labels:                               # 只写化学属性，标签交给 ChemDraw（单碳分子显式标 CH3+Right/Left；孤立 H-first 杂原子锁定 H3O+/H2O/HO-/HCl 等方向）
            if i in single_c:
                text, just, _ = single_c[i]
                emit_text = _cdxml_atom_label_text(text, just)
                t_pdx = half if just == "Right" else (0.0 if just == "Center" else -half)
                attrs += f' NumHydrogens="{a.h}"'
                runs = f'<s font="{FONT_ID}" size="{size}" face="96">{escape(emit_text)}</s>'
                parts.append(
                    f'<n {attrs}><t id="{next(ids)}" p="{_fmt(ax+t_pdx)} {_fmt(ay+size*0.36)}" '
                    f'Justification="{just}" LabelJustification="{just}" LabelAlignment="{just}">{runs}</t></n>'
                )
                continue
            if not has_nbrs[i] and a.h >= 1 and a.z in H_FIRST_WHEN_ISOLATED:
                iso_text = isolated_atom_formula(a.z, a.symbol, a.h)
                just = "Left"
                t_pdx = -half
                if a.charge != 0 and 'IgnoreWarnings="yes"' not in attrs:
                    attrs += ' IgnoreWarnings="yes"'
                attrs += f' NumHydrogens="{a.h}"'
                runs = f'<s font="{FONT_ID}" size="{size}" face="96">{escape(iso_text)}</s>'
                if abs(a.charge) == 1:
                    scale = size / 10.0
                    lbl_w = max(size * 0.65, measure_run_width(iso_text, font_name="Arial", font_size=size, face=FACE_FORMULA))
                    lbl_right = ax - half + lbl_w + size * 0.06
                    lbl_top = ay - size * 0.95 * 0.55
                    ox = lbl_right + 2.0 * scale
                    oy = lbl_top + 1.4 * scale
                    sym_r = 4.5 * scale
                    stype = "Plus" if a.charge > 0 else "Minus"
                    frag_graphics.append(
                        f'<graphic id="{next(ids)}" BoundingBox="{_fmt(ox)} {_fmt(oy)} {_fmt(ox - sym_r)} {_fmt(oy)}" '
                        f'IgnoreWarnings="yes" GraphicType="Symbol" SymbolType="{stype}">'
                        f'<represent attribute="Charge" object="{atom_id[i]}"/></graphic>'
                    )
                elif a.charge:
                    sign = (str(abs(a.charge)) if abs(a.charge) > 1 else "") + ("+" if a.charge > 0 else "\u2212")
                    runs += f'<s font="{FONT_ID}" size="{size}" face="64">{sign}</s>'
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
        emit_text = _cdxml_atom_label_text(text, just)
        t_pdx = half if just == "Right" else (0.0 if just == "Center" else -half)
        attrs += f' NumHydrogens="{a.h}"'
        runs = f'<s font="{FONT_ID}" size="{size}" face="96">{escape(emit_text)}</s>'
        if a.charge:
            sign = (str(abs(a.charge)) if abs(a.charge) > 1 else "") + ("+" if a.charge > 0 else "\u2212")
            # CDXML face 位：32=下标，64=上标，96=化学式。负电荷使用真减号 U+2212
            runs += f'<s font="{FONT_ID}" size="{size}" face="64">{sign}</s>'
        parts.append(
            f'<n {attrs}><t id="{next(ids)}" p="{_fmt(ax+t_pdx)} {_fmt(ay+size*0.36)}" '
            f'Justification="{just}" LabelJustification="{just}" LabelAlignment="{just}">{runs}</t></n>')
    for b in mol.bonds:
        ord_val, disp_val = bond_xml_order_display(b)
        disp = f' Display="{disp_val}"' if disp_val else ""
        bcol = getattr(b, "color", None)
        col_attr = f' color="{int(bcol)}"' if bcol is not None else ""
        if coord_tag and (ord_val == "dative" or disp_val in ("Dash", "Bold", "Wavy", "WedgeBegin", "WedgedHashBegin")):
            parts.append(
                f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{ord_val}"{disp}{col_attr}>'
                f'{_coord_objecttag_xml(next(ids), coord_tag)}</b>'
            )
        else:
            parts.append(
                f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{ord_val}"{disp}{col_attr}/>'
            )
    parts.extend(frag_graphics)
    parts.append("</fragment>")
    return "".join(parts)


def write_cdxml(layout: Layout, native_labels: bool = True, style: str | StylePreset | None = None) -> str:
    preset = style if isinstance(style, StylePreset) else get_style(style)
    fs = layout.font_size
    cap_fid = caption_font_id_for_preset(preset)
    cap_font_name = preset.caption_font or preset.label_font or "Arial"
    ids = itertools.count(100)

    # 预计算所有单元格的折行图注与真实字体左缘，若最左居中图注或结构 < 36.0 pt 则整体右移防裁切
    cell_name_lines: list[list[str]] = []
    min_real_x = float("inf")
    for c in layout.cells:
        m = c.mol
        struct_w = max(0.0, c.box[2] - c.box[0])
        nlines = (
            wrap_mol_caption(m.name, fs, struct_w, base_face=1, font_name=cap_font_name)
            if (m.name and m.name.strip())
            else []
        )
        cell_name_lines.append(nlines)
        min_real_x = min(min_real_x, c.box[0])
        if getattr(m, "bracket_charge", ""):
            bx0, _, _, _ = m.coord_bracket_box(font_size=fs, bond_length=preset.bond_length)
            min_real_x = min(min_real_x, bx0 + c.dx)
        for ln in nlines:
            lw = real_rich_line_width(ln, fs, base_face=1, font_name=cap_font_name)
            min_real_x = min(min_real_x, c.cx - lw / 2.0)
        sub_s = (m.sub or "").strip()
        if sub_s and sub_s not in ("·", ".", "-", "_"):
            sw_s = real_rich_line_width(sub_s, fs - 1, base_face=0, font_name=cap_font_name)
            min_real_x = min(min_real_x, c.cx - sw_s / 2.0)
        if m.formula:
            fw_s = real_rich_line_width(m.formula, fs - 1, base_face=FACE_FORMULA, font_name=cap_font_name, formulas=False, italics=False)
            min_real_x = min(min_real_x, c.cx - fw_s / 2.0)
    if layout.title:
        tw_t = real_rich_line_width(layout.title, fs + 4, base_face=1, font_name=cap_font_name)
        min_real_x = min(min_real_x, layout.title_cx - tw_t / 2.0)

    shift_x = (36.0 - min_real_x) if (min_real_x < 36.0 - 1e-6 and layout.width >= 300.0) else 0.0
    step_y = fs + 3.0

    body = []
    if layout.title:
        body.append(
            _rich_text_el(
                next(ids),
                layout.title_cx + shift_x,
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
    for c, nlines in zip(layout.cells, cell_name_lines):
        m = c.mol
        cdx = c.dx + shift_x
        ccx = c.cx + shift_x
        grp = [f'<group id="{next(ids)}">']
        ctag = (getattr(m, "coord_tag", "") or "").strip()
        if ctag:
            grp.append(_coord_objecttag_xml(next(ids), ctag))
        grp.append(_fragment(m, cdx, c.dy, ids, fs, native_labels))
        for lx, ly, ltext, lface, lratio in getattr(m, "extra_labels", []) or []:
            extra_tag = _coord_objecttag_xml(next(ids), ctag) if ctag else ""
            lbl_fs = max(6.0, fs * lratio)
            inner_lbl = runs_to_cdxml(
                [(ltext, lface)],
                cap_fid,
                lbl_fs,
                greek_font_id=GREEK_FONT_ID,
                cjk_font_id=CJK_FONT_ID,
            )
            grp.append(
                f'<t id="{next(ids)}" p="{_fmt(cdx + lx)} {_fmt(c.dy + ly)}" Justification="Center" '
                f'WordWrapWidth="{_wrap_width(ltext, lbl_fs)}" InterpretChemically="no">'
                f'{inner_lbl}{extra_tag}</t>'
            )
        bchg = (getattr(m, "bracket_charge", "") or "").strip().replace("-", "\u2212")
        if bchg:
            bx0, by0, bx1, by1 = m.coord_bracket_box(font_size=fs, bond_length=preset.bond_length)
            bx0 += cdx
            by0 += c.dy
            bx1 += cdx
            by1 += c.dy
            brk_tag = _coord_objecttag_xml(next(ids), ctag or "coord_bracket")
            grp.append(
                f'<graphic id="{next(ids)}" BoundingBox="{_fmt(bx0)} {_fmt(by0)} {_fmt(bx1)} {_fmt(by1)}" '
                f'GraphicType="Bracket" BracketType="SquarePair">{brk_tag}</graphic>'
            )
            mark_dx = max(2.8, preset.ratio("bracket_mark_dx_bl", 0.20) * preset.bond_length)
            bc_x = bx1 + mark_dx + 0.4
            bc_y = by0 + fs * 0.65
            bc_fs = round(fs + 1.0, 1) if bchg in ("\u2212", "+") else fs
            bc_face = 65 if bchg in ("\u2212", "+") else 64
            bc_inner = runs_to_cdxml(
                [(bchg, bc_face)],
                FONT_ID,
                bc_fs,
                greek_font_id=GREEK_FONT_ID,
                cjk_font_id=CJK_FONT_ID,
            )
            bc_tag = _coord_objecttag_xml(next(ids), "bracket_charge")
            grp.append(
                f'<t id="{next(ids)}" p="{_fmt(bc_x)} {_fmt(bc_y)}" Justification="Left" '
                f'WordWrapWidth="{_wrap_width(bchg, bc_fs)}" InterpretChemically="no">'
                f'{bc_inner}{bc_tag}</t>'
            )
        for li, nline in enumerate(nlines):
            grp.append(
                _rich_text_el(
                    next(ids),
                    ccx,
                    c.name_y + li * step_y,
                    nline,
                    fs,
                    base_face=1,
                    formulas=True,
                    italics=True,
                    formula_mode="explicit",
                    font_id=cap_fid,
                )
            )
        if m.sub and m.sub.strip() not in ("·", ".", "-", "_"):
            sub_y_eff = max(c.sub_y, c.name_y + len(nlines) * step_y)
            grp.append(
                _rich_text_el(
                    next(ids),
                    ccx,
                    sub_y_eff,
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
            has_sub_eff = bool(m.sub and m.sub.strip() not in ("·", ".", "-", "_"))
            form_y_eff = max(c.formula_y, c.name_y + (len(nlines) + (1 if has_sub_eff else 0)) * step_y)
            grp.append(_text_el(next(ids), ccx, form_y_eff, m.formula, fs - 1, face=96, font_id=cap_fid))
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
