"""网格排版（纯几何，无 RDKit / ChemDraw 依赖）。

先在原点处排好内容块：网格；每个结构在单元格内水平、垂直居中；同一行名称共用基线；
名称区有三个行位（名称 / 第二行 / 第三行分子式）。再按整页数算出页面大小，把内容块放到页面正中。
输出 Layout（页面坐标），由 cdxml.write_cdxml 写成 XML，由 preview.render_png 画成预览。"""
from __future__ import annotations
import math
import re
from dataclasses import dataclass

from .geom.metrics import measure_run_width, measure_runs
from .model import Mol2D
from .richtext import (
    FACE_FORMULA,
    FACE_PLAIN,
    _expand_greek_nu_runs,
    normalize_parentheses,
    rich_runs,
)
from .tidy import text_width
from .xml_emit.doc import CJK_FONT_ID, CJK_FONT_NAME, FONT_ID, GREEK_FONT_ID, GREEK_FONT_NAME

_TRAILING_PAREN_NOTE_RE = re.compile(r"^(?P<head>.+?)\s+(?P<tail>\((?:[\u4e00-\u9fff]|[A-Za-z]{2,}\s+[A-Za-z])[^()]*\))$")


def real_rich_line_width(
    text: str,
    fs: float,
    *,
    base_face: int = FACE_PLAIN,
    font_name: str = "Arial",
    formulas: bool = True,
    italics: bool = True,
) -> float:
    """使用与 CDXML 渲染完全一致的脚本级字体分片与真实字体度量计算单行宽（pt）。"""
    s = (text or "").strip()
    if not s or fs <= 0:
        return 0.0
    if formulas or italics:
        rr = rich_runs(s, base_face=base_face, formulas=formulas, italics=italics, formula_mode="explicit")
        runs = rr if rr is not None else [(s, base_face)]
    else:
        runs = [(s, base_face)]
    expanded = _expand_greek_nu_runs(
        runs,
        FONT_ID,
        GREEK_FONT_ID,
        cjk_font_id=CJK_FONT_ID,
    )
    font_map = {
        FONT_ID: font_name,
        GREEK_FONT_ID: GREEK_FONT_NAME,
        CJK_FONT_ID: CJK_FONT_NAME,
    }
    total = 0.0
    for seg_txt, seg_face, eff_fid in expanded:
        total += measure_run_width(seg_txt, font_name=font_map.get(eff_fid, font_name), font_size=fs, face=seg_face)
    return max(total, measure_runs(runs, default_font=font_name, font_size=fs)[0] if not expanded else total)


def wrap_mol_caption(
    name: str,
    fs: float,
    struct_w: float,
    *,
    base_face: int = 1,
    font_name: str = "Arial",
) -> list[str]:
    """将超宽分子图注（> max(108.0, struct_w + 24.0)）优雅折为最多 2 行（优先在中文/几何括号前或空格处分行）。"""
    raw = (name or "").strip()
    if not raw:
        return []
    if "\n" in raw:
        lines = [normalize_parentheses(ln.strip()) for ln in raw.splitlines() if ln.strip()]
        return lines[:2] if lines else []
    norm = normalize_parentheses(raw)
    limit_w = max(108.0, float(struct_w) + 24.0)
    full_w = real_rich_line_width(norm, fs, base_face=base_face, font_name=font_name)
    if full_w <= limit_w + 0.5:
        return [norm]

    # 1. 优先在尾部中文/说明性括号前分行（如 反式-PdCl2(PPh3)2 (平面四方) -> 两行）
    m_p = _TRAILING_PAREN_NOTE_RE.match(norm)
    if m_p:
        head = m_p.group("head").strip()
        tail = m_p.group("tail").strip()
        if len(head) >= 2 and len(tail) >= 3:
            w_pair = max(
                real_rich_line_width(head, fs, base_face=base_face, font_name=font_name),
                real_rich_line_width(tail, fs, base_face=base_face, font_name=font_name),
            )
            if w_pair < full_w * 0.94:
                return [head, tail]

    # 2. 次优：在非括号内部空格处平衡折行（如 甲基环己烷 椅式构象）
    best_split: tuple[float, str, str] | None = None
    depth = 0
    for idx, ch in enumerate(norm):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif ch == " " and depth == 0:
            left = norm[:idx].strip()
            right = norm[idx + 1 :].strip()
            if len(left) >= 2 and len(right) >= 2:
                mw = max(
                    real_rich_line_width(left, fs, base_face=base_face, font_name=font_name),
                    real_rich_line_width(right, fs, base_face=base_face, font_name=font_name),
                )
                if best_split is None or mw < best_split[0]:
                    best_split = (mw, left, right)
    if best_split is not None and best_split[0] < full_w * 0.94:
        return [best_split[1], best_split[2]]

    return [norm]


def mol_caption_width(
    mol: Mol2D,
    fs: float,
    struct_w: float,
    *,
    font_name: str = "Arial",
) -> tuple[list[str], float]:
    """返回 (折行后的名称行列表, 单元格图注最大真实宽度)。"""
    name_lines = wrap_mol_caption(mol.name, fs, struct_w, base_face=1, font_name=font_name) if (mol.name and mol.name.strip()) else []
    w_name = max((real_rich_line_width(ln, fs, base_face=1, font_name=font_name) for ln in name_lines), default=0.0)
    sub_s = (mol.sub or "").strip()
    w_sub = (
        real_rich_line_width(sub_s, fs - 1, base_face=0, font_name=font_name)
        if sub_s and sub_s not in ("·", ".", "-", "_")
        else 0.0
    )
    w_form = (
        real_rich_line_width(mol.formula, fs - 1, base_face=FACE_FORMULA, font_name=font_name, formulas=False, italics=False)
        if mol.formula
        else 0.0
    )
    return name_lines, max(w_name, w_sub, w_form)


@dataclass
class Cell:
    mol: Mol2D
    cx: float                 # 单元格中心 x（名称居中于此）
    name_y: float             # 名称基线
    sub_y: float              # 第二行基线
    formula_y: float          # 第三行（分子式）基线
    dx: float                 # 把 mol 坐标平移到页面坐标所需的位移
    dy: float
    box: tuple                # 结构包围盒（页面坐标）


@dataclass
class Layout:
    cells: list[Cell]
    width: float              # 页面大小（整页数 × 单页）
    height: float
    wp: int                   # 页面数（横 / 纵）
    hp: int
    ox: float                 # 内容块左上角在页面中的位置
    oy: float
    content_w: float
    content_h: float
    font_size: float
    title: str | None = None
    title_y: float | None = None
    title_cx: float = 0.0

    def as_info(self) -> dict:
        """字典形式（预览和测试使用）。"""
        return dict(
            cells=[dict(name=c.mol.name, cx=c.cx, name_y=c.name_y, sub_y=c.sub_y, formula_y=c.formula_y,
                        mol=c.mol, dx=c.dx, dy=c.dy, box=c.box) for c in self.cells],
            width=self.width, height=self.height, ox=self.ox, oy=self.oy,
            content_w=self.content_w, content_h=self.content_h,
            title=self.title, title_y=self.title_y, title_cx=self.title_cx)


def arrange(mols: list[Mol2D], cols: int = 4, title: str | None = None,
            font_size: float = 10, gap_x: float = 36, gap_y: float = 26, name_gap: float = 12,
            page_w: float = 540, page_h: float = 720, min_margin: float = 48,
            center_page: bool = True, center_partial_row: bool = True,
            uniform_rows: bool = True) -> Layout:
    if not mols:
        raise ValueError("no molecules")
    cols = max(1, min(cols, len(mols)))
    boxes = [m.bbox() for m in mols]
    cap_info = [mol_caption_width(m, font_size, b[2] - b[0]) for m, b in zip(mols, boxes)]
    cap_widths = [w for _, w in cap_info]
    max_name_lines = max((len(lines) for lines, _ in cap_info), default=1)
    text_w = max(cap_widths, default=0.0)
    # 名称区的行位：只要有一个分子用到某行，所有分子都为它留位，这样每行基线对齐、行距一致。
    any_sub = any(m.sub and m.sub.strip() not in ("·", ".", "-", "_") for m in mols)
    any_formula = any(m.formula for m in mols)
    step = font_size + 3
    extra_name_h = step * max(0, max_name_lines - 1)
    cell_w = max(max(b[2] - b[0] for b in boxes), text_w) + gap_x
    all_band_h = max(b[3] - b[1] for b in boxes)         # 统一行距：所有行按最高的结构取同一高度

    # ---- 第 1 遍：内容块（原点 = 内容左上角）----
    rel, y = [], 0.0
    title_rel = None
    if title:
        title_rel = font_size + 4                        # 标题基线（字号 font_size+4）
        y = title_rel + 22
    for r0 in range(0, len(mols), cols):
        row = list(range(r0, min(r0 + cols, len(mols))))
        band_h = all_band_h if uniform_rows else max(boxes[i][3] - boxes[i][1] for i in row)
        name_y = y + band_h + name_gap + font_size
        sub_y = name_y + extra_name_h + step
        formula_y = name_y + extra_name_h + step * (1 + (1 if any_sub else 0))
        shift = (cols - len(row)) * cell_w / 2 if center_partial_row else 0.0     # 不满一行时整行居中
        for c, i in enumerate(row):
            bx0, by0, bx1, by1 = boxes[i]
            cx = c * cell_w + cell_w / 2 + shift
            rel.append((i, cx, name_y, sub_y, formula_y,
                        cx - (bx0 + bx1) / 2, (y + band_h / 2) - (by0 + by1) / 2))
        y = name_y + extra_name_h + step * ((1 if any_sub else 0) + (1 if any_formula else 0)) + gap_y
    content_w, content_h = cols * cell_w, y - gap_y

    # ---- 页面与整体居中（使用真实字体度量计算左右边缘，严防最左居中图注被画布左缘裁切）----
    title_hw = real_rich_line_width(title, font_size + 4, base_face=1) / 2.0 if title else 0.0
    vis_left = min(
        min(dx + boxes[i][0], cx - cap_widths[i] / 2.0)
        for i, cx, _, _, _, dx, _ in rel
    )
    vis_right = max(
        max(dx + boxes[i][2], cx + cap_widths[i] / 2.0)
        for i, cx, _, _, _, dx, _ in rel
    )
    if title:
        vis_left = min(vis_left, content_w / 2.0 - title_hw)
        vis_right = max(vis_right, content_w / 2.0 + title_hw)
    vis_w = vis_right - vis_left
    fits_single_w = vis_w <= page_w - 36.0 + 1e-6
    eff_margin_y = min(min_margin, 36.0) if content_h <= page_h - 2 * 36.0 + 1e-6 else min_margin
    wp = 1 if fits_single_w else max(1, math.ceil((content_w + 2 * min_margin) / page_w))
    hp = max(1, math.ceil((content_h + 2 * eff_margin_y) / page_h))
    pw, ph = wp * page_w, hp * page_h
    if center_page:
        ox = max(36.0 - vis_left, (pw - (vis_left + vis_right)) / 2.0) if fits_single_w else max(36.0 - vis_left, (pw - content_w) / 2.0)
        oy = (ph - content_h) / 2.0
    else:
        ox = (36.0 - vis_left) if fits_single_w else max(36.0 - vis_left, min_margin)
        oy = eff_margin_y

    # 最终真实左缘硬夹紧 >= 36.0 pt
    if ox + vis_left < 36.0:
        ox = 36.0 - vis_left

    cells = []
    for i, cx, name_y, sub_y, formula_y, dx, dy in rel:
        bx0, by0, bx1, by1 = boxes[i]
        dx, dy = dx + ox, dy + oy
        cells.append(Cell(mols[i], cx + ox, name_y + oy, sub_y + oy, formula_y + oy, dx, dy,
                          (bx0 + dx, by0 + dy, bx1 + dx, by1 + dy)))
    return Layout(cells, pw, ph, wp, hp, ox, oy, content_w, content_h, font_size, title,
                  title_rel + oy if title else None, ox + content_w / 2)
