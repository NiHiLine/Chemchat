"""网格排版（纯几何，无 RDKit / ChemDraw 依赖）。

先在原点处排好内容块：网格；每个结构在单元格内水平、垂直居中；同一行名称共用基线；
名称区有三个行位（名称 / 第二行 / 第三行分子式）。再按整页数算出页面大小，把内容块放到页面正中。
输出 Layout（页面坐标），由 cdxml.write_cdxml 写成 XML，由 preview.render_png 画成预览。"""
from __future__ import annotations
import math
from dataclasses import dataclass

from .model import Mol2D
from .tidy import text_width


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
    text_w = max(max(text_width(m.name, font_size), text_width(m.sub, font_size - 1),
                     text_width(m.formula, font_size - 1)) for m in mols)
    # 名称区的行位：只要有一个分子用到某行，所有分子都为它留位，这样每行基线对齐、行距一致。
    any_sub = any(m.sub and m.sub.strip() not in ("·", ".", "-", "_") for m in mols)
    any_formula = any(m.formula for m in mols)
    step = font_size + 3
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
        sub_y = name_y + step
        formula_y = name_y + step * (1 + (1 if any_sub else 0))
        shift = (cols - len(row)) * cell_w / 2 if center_partial_row else 0.0     # 不满一行时整行居中
        for c, i in enumerate(row):
            bx0, by0, bx1, by1 = boxes[i]
            cx = c * cell_w + cell_w / 2 + shift
            rel.append((i, cx, name_y, sub_y, formula_y,
                        cx - (bx0 + bx1) / 2, (y + band_h / 2) - (by0 + by1) / 2))
        y = name_y + step * ((1 if any_sub else 0) + (1 if any_formula else 0)) + gap_y
    content_w, content_h = cols * cell_w, y - gap_y

    # ---- 页面与整体居中 ----
    # 计算实际视觉跨度（扣除单元格两侧空白 gap_x/2），当视觉内容可放入单页 36pt 边距内时保持 WidthPages=1
    vis_left = min(
        min(
            dx + boxes[i][0],
            cx - max(
                text_width(mols[i].name, font_size),
                text_width(mols[i].sub, font_size - 1),
                text_width(mols[i].formula, font_size - 1),
            ) / 2.0,
        )
        for i, cx, _, _, _, dx, _ in rel
    )
    vis_right = max(
        max(
            dx + boxes[i][2],
            cx + max(
                text_width(mols[i].name, font_size),
                text_width(mols[i].sub, font_size - 1),
                text_width(mols[i].formula, font_size - 1),
            ) / 2.0,
        )
        for i, cx, _, _, _, dx, _ in rel
    )
    vis_w = vis_right - vis_left
    fits_single_w = vis_w <= page_w - 36.0 - 18.0 + 1e-6
    eff_margin_y = min(min_margin, 36.0) if content_h <= page_h - 2 * 36.0 + 1e-6 else min_margin
    wp = 1 if fits_single_w else max(1, math.ceil((content_w + 2 * min_margin) / page_w))
    hp = max(1, math.ceil((content_h + 2 * eff_margin_y) / page_h))
    pw, ph = wp * page_w, hp * page_h
    if center_page:
        ox = max(36.0 - vis_left, (pw - (vis_left + vis_right)) / 2.0) if fits_single_w else (pw - content_w) / 2.0
        oy = (ph - content_h) / 2.0
    else:
        ox = (36.0 - vis_left) if fits_single_w else min_margin
        oy = eff_margin_y

    cells = []
    for i, cx, name_y, sub_y, formula_y, dx, dy in rel:
        bx0, by0, bx1, by1 = boxes[i]
        dx, dy = dx + ox, dy + oy
        cells.append(Cell(mols[i], cx + ox, name_y + oy, sub_y + oy, formula_y + oy, dx, dy,
                          (bx0 + dx, by0 + dy, bx1 + dx, by1 + dy)))
    return Layout(cells, pw, ph, wp, hp, ox, oy, content_w, content_h, font_size, title,
                  title_rel + oy if title else None, ox + content_w / 2)
