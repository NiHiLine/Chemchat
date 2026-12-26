"""页面感知的网格排版 + 版面检查 + 位置修正量（纯几何，无 RDKit / ChemDraw 依赖）。

· pack_grid      按列宽（每列取本列最宽的单元）排网格；每行名称共用基线；不满一行的最后一行居中。
· choose_cols    不指定列数时，按页面大小挑一个"装得下、比例合适"的列数。
· find_violations 检查重叠、出页。
· pack_rects     只知道每个单元的实际大小时的重排（ChemDraw 里读回真实边界之后用）。
· compute_moves  期望位置与实际位置的差，得到要移动的量。

约定：单位 pt，y 向下，BOND_LEN 不缩放（保持 ACS 标准键长，不为了塞进页面而缩小结构）。"""
from __future__ import annotations
import math
from dataclasses import dataclass

from .layout import Cell, mol_caption_width
from .model import Mol2D, Rect
from .tidy import text_width


@dataclass
class Placed:
    index: int
    cell: Cell                # 页面坐标下的几何（供写 CDXML）
    rect: Rect                # 单元（结构 ∪ 名称行）的外框


@dataclass
class Plan:
    placed: list[Placed]
    cols: int
    rows: int
    content: Rect             # 整个内容块
    page_w: float
    page_h: float


def _col_row_layout(sizes_w: list[float], cols: int, gap_x: float, uniform_cols: bool = False):
    n = len(sizes_w)
    k = min(cols, n)
    if uniform_cols:
        max_w = max(sizes_w)
        col_w = [max_w] * k
    else:
        col_w = [max(sizes_w[i] for i in range(c, n, cols)) for c in range(k)]
    content_w = sum(col_w) + gap_x * (len(col_w) - 1)
    return col_w, content_w


def pack_grid(mols: list[Mol2D], cols: int, *, page_w: float, page_h: float, margin: float = 36,
              origin_y: float | None = None, font_size: float = 10, gap_x: float = 30, gap_y: float = 26,
              name_gap: float = 12, uniform_rows: bool = True, uniform_cols: bool = False,
              center: bool = True, anchor_ys: list[float | None] | None = None) -> Plan:
    if not mols:
        raise ValueError("no molecules")
    n = len(mols)
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)
    fs = font_size
    boxes = [m.bbox() for m in mols]
    sw = [b[2] - b[0] for b in boxes]
    sh = [b[3] - b[1] for b in boxes]
    cap_info = [mol_caption_width(m, fs, w) for m, w in zip(mols, sw)]
    tw = [w for _, w in cap_info]
    max_name_lines = max((len(lines) for lines, _ in cap_info), default=1)
    uw = [max(a, b) for a, b in zip(sw, tw)]
    any_sub = any(m.sub and m.sub.strip() not in ("·", ".", "-", "_") for m in mols)
    any_formula = any(m.formula for m in mols)
    step = fs + 3
    extra_name = step * max(0, max_name_lines - 1)
    extra = extra_name + step * ((1 if any_sub else 0) + (1 if any_formula else 0))
    all_band = max(sh)

    use_anchors = (
        anchor_ys is not None
        and len(anchor_ys) == n
        and any(a is not None for a in anchor_ys)
    )
    eff_ay: list[float] = []
    up: list[float] = []
    down: list[float] = []
    if use_anchors:
        for i in range(n):
            ay = anchor_ys[i] if anchor_ys[i] is not None else 0.5 * (boxes[i][1] + boxes[i][3])
            eff_ay.append(float(ay))
            up.append(float(ay) - boxes[i][1])
            down.append(boxes[i][3] - float(ay))
        max_up = max(up)
        max_down = max(down)

    col_w, content_w = _col_row_layout(uw, cols, gap_x, uniform_cols=uniform_cols)
    avail_w = page_w - 2 * margin
    single_row_cap = min(504.0, page_w - margin) if page_w >= 300.0 else avail_w
    if cols > 1 and content_w > avail_w and gap_x > 20.0:
        min_gap_w = sum(col_w) + 20.0 * (len(col_w) - 1)
        if min_gap_w <= single_row_cap + 1e-6:
            target_w = avail_w if min_gap_w <= avail_w + 1e-6 else single_row_cap
            gap_x = max(20.0, min(gap_x, (target_w - sum(col_w)) / (len(col_w) - 1)))
            col_w, content_w = _col_row_layout(uw, cols, gap_x, uniform_cols=uniform_cols)
    elif cols > 1 and content_w < avail_w:
        spare_w = avail_w - content_w
        extra_gap = min(40.0, spare_w / (cols - 1))
        gap_x += extra_gap
        col_w, content_w = _col_row_layout(uw, cols, gap_x, uniform_cols=uniform_cols)

    band = []
    row_up: list[float] = []
    for r in range(rows):
        idx = range(r * cols, min((r + 1) * cols, n))
        if use_anchors:
            ru = max_up if uniform_rows else max(up[i] for i in idx)
            rd = max_down if uniform_rows else max(down[i] for i in idx)
            row_up.append(ru)
            band.append(ru + rd)
        else:
            band.append(all_band if uniform_rows else max(sh[i] for i in idx))
    row_h = [b + name_gap + fs + extra + 3 for b in band]
    content_h = sum(row_h) + gap_y * (rows - 1)

    x0 = max(margin, (page_w - content_w) / 2) if center else margin
    y0 = margin if origin_y is None else origin_y
    placed = []
    top = y0
    for r in range(rows):
        k = min(cols, n - r * cols)
        span = sum(col_w[:k]) + gap_x * (k - 1)
        shift = (content_w - span) / 2 if (center and k < cols) else 0.0       # 不满一行：整行居中
        left = x0 + shift
        for c in range(k):
            i = r * cols + c
            cx = left + col_w[c] / 2
            bx0, by0, bx1, by1 = boxes[i]
            name_y = top + band[r] + name_gap + fs
            sub_y = name_y + extra_name + step
            formula_y = name_y + extra_name + step * (1 + (1 if any_sub else 0))
            dx = cx - (bx0 + bx1) / 2
            if use_anchors:
                dy = (top + row_up[r]) - eff_ay[i]
            else:
                dy = top + band[r] / 2 - (by0 + by1) / 2
            box = (bx0 + dx, by0 + dy, bx1 + dx, by1 + dy)
            last_base = name_y + extra
            rect = Rect(cx - uw[i] / 2, box[1], cx + uw[i] / 2, last_base + 3)
            placed.append(Placed(i, Cell(mols[i], cx, name_y, sub_y, formula_y, dx, dy, box), rect))
            left += col_w[c] + gap_x
        top += row_h[r] + gap_y

    min_real_x = min(min(p.cell.box[0], p.cell.cx - tw[p.index] / 2.0) for p in placed)
    if min_real_x < margin - 1e-6:
        sx = margin - min_real_x
        x0 += sx
        for p in placed:
            c_obj = p.cell
            c_obj.cx += sx
            c_obj.dx += sx
            c_obj.box = (c_obj.box[0] + sx, c_obj.box[1], c_obj.box[2] + sx, c_obj.box[3])
            p.rect = Rect(p.rect.left + sx, p.rect.top, p.rect.right + sx, p.rect.bottom)
    return Plan(placed, cols, rows, Rect(x0, y0, x0 + content_w, y0 + content_h), page_w, page_h)


def _score(content: Rect, page_w: float, page_h: float, margin: float, cols: int, n: int):
    """越小越好。第一优先：装不装得下页面；其次像真人一样排——
    行数少、最后一行不要太空（4 个排 2×2、3 个排一行、6 个排 3×2、8 个排 4×2）。"""
    avail_w = page_w - 2 * margin
    fits_w = content.width <= avail_w + 1e-6
    over_h = max(0.0, content.bottom - (page_h - margin))
    over_w = max(0.0, content.width - avail_w)
    tier = 0 if (fits_w and over_h == 0) else 1 if fits_w else 2
    rows = math.ceil(n / cols)
    last_fill = (n - (rows - 1) * cols) / cols
    cost = rows + 2.0 * (1.0 - last_fill)
    return (tier, round(over_w, 1), round(over_h, 1), round(cost, 3), -cols)


def choose_cols(n: int, pack, page_w: float, page_h: float, margin: float, max_cols: int = 8) -> int:
    """pack(cols) -> 有 .content 的对象。装得下页面的优先；3 个单元可入单行 <= 504pt 时优先 1×3；其余按"像真人排"打分。"""
    if n == 3 and max_cols >= 3:
        p3 = pack(3).content
        single_row_cap = min(504.0, page_w - margin) if page_w >= 300.0 else (page_w - 2 * margin)
        if p3.width <= single_row_cap + 1e-6 and p3.bottom <= page_h - margin + 1e-6:
            return 3
    best = None
    for c in range(1, min(n, max_cols) + 1):
        key = _score(pack(c).content, page_w, page_h, margin, c, n)
        if best is None or key < best[0]:
            best = (key, c)
    return best[1]


def plan_grid(mols: list[Mol2D], *, page_w: float, page_h: float, cols: int | None = None, margin: float = 36,
              origin_y: float | None = None, uniform_cols: bool = False, **kw) -> Plan:
    """cols 为 None 时自动选列数；用户明确指定时不改。"""
    if cols is None:
        cols = choose_cols(len(mols), lambda c: pack_grid(mols, c, page_w=page_w, page_h=page_h, margin=margin,
                                                          origin_y=origin_y, uniform_cols=uniform_cols, **kw),
                           page_w, page_h, margin)
    return pack_grid(mols, cols, page_w=page_w, page_h=page_h, margin=margin, origin_y=origin_y,
                     uniform_cols=uniform_cols, **kw)


# ---------------------------------------------------------------- 版面检查

def find_violations(rects: list[Rect], page_w: float, page_h: float, min_gap: float = 4.0) -> list[dict]:
    """overlap / off_page_x 是必须修的；below_page 只是提醒（内容比一页长）。"""
    out = []
    pad = min_gap / 2
    for i, a in enumerate(rects):
        if a is None:
            continue
        ia = Rect(a.left - pad, a.top - pad, a.right + pad, a.bottom + pad)
        for j in range(i + 1, len(rects)):
            b = rects[j]
            if b is not None and ia.overlap_area(b) > 1.0:
                out.append(dict(type="overlap", a=i, b=j))
        if a.left < -0.5 or a.right > page_w + 0.5:
            out.append(dict(type="off_page_x", i=i))
        if a.bottom > page_h + 0.5:
            out.append(dict(type="below_page", i=i))
    return out


def fatal(violations: list[dict]) -> list[dict]:
    return [v for v in violations if v["type"] in ("overlap", "off_page_x")]


# ---------------------------------------------------------------- 只知道实际大小时的重排

def pack_rects(sizes: list[tuple[float, float]], cols: int, *, page_w: float, margin: float = 36,
               origin_y: float = 36, gap_x: float = 30, gap_y: float = 26, center: bool = True) -> Plan:
    """sizes = [(宽, 高)]。名称在单元底部，所以同一行按底边对齐（名称基线对齐）。"""
    n = len(sizes)
    cols = max(1, min(cols, n))
    rows = math.ceil(n / cols)
    col_w, content_w = _col_row_layout([w for w, _ in sizes], cols, gap_x)
    avail_w = page_w - 2 * margin
    single_row_cap = min(504.0, page_w - margin) if page_w >= 300.0 else avail_w
    if cols > 1 and content_w > avail_w and gap_x > 20.0:
        min_gap_w = sum(col_w) + 20.0 * (len(col_w) - 1)
        if min_gap_w <= single_row_cap + 1e-6:
            target_w = avail_w if min_gap_w <= avail_w + 1e-6 else single_row_cap
            gap_x = max(20.0, min(gap_x, (target_w - sum(col_w)) / (len(col_w) - 1)))
            col_w, content_w = _col_row_layout([w for w, _ in sizes], cols, gap_x)
    row_h = [max(sizes[i][1] for i in range(r * cols, min((r + 1) * cols, n))) for r in range(rows)]
    x0 = max(margin, (page_w - content_w) / 2) if center else margin
    placed, top = [], origin_y
    for r in range(rows):
        k = min(cols, n - r * cols)
        span = sum(col_w[:k]) + gap_x * (k - 1)
        left = x0 + ((content_w - span) / 2 if (center and k < cols) else 0.0)
        for c in range(k):
            i = r * cols + c
            w, h = sizes[i]
            cx = left + col_w[c] / 2
            placed.append(Placed(i, None, Rect(cx - w / 2, top + row_h[r] - h, cx + w / 2, top + row_h[r])))
            left += col_w[c] + gap_x
        top += row_h[r] + gap_y
    content = Rect(x0, origin_y, x0 + content_w, origin_y + sum(row_h) + gap_y * (rows - 1))
    return Plan(placed, cols, rows, content, page_w, 0.0)


def compute_moves(expected: list[Rect], actual: list[Rect | None], tol: float = 0.75) -> list[tuple[int, float, float]]:
    """期望位置与实际位置按中心对齐，返回需要移动的 (序号, dx, dy)。读不到实际边界的跳过。"""
    moves = []
    for i, (e, a) in enumerate(zip(expected, actual)):
        if a is None:
            continue
        dx, dy = e.cx - a.cx, e.cy - a.cy
        if abs(dx) > tol or abs(dy) > tol:
            moves.append((i, dx, dy))
    return moves
