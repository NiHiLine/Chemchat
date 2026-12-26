"""二维分子的纯数据模型（无 RDKit / ChemDraw 依赖）。

坐标约定：单位 pt，y 轴向下；已缩放到 ChemDraw 默认键长 BOND_LEN。"""
from __future__ import annotations
from dataclasses import dataclass, field

from .tidy import label_half_width

BOND_LEN = 14.4

BOND_DISPLAY_MAP: dict[str, str] = {
    "wedge": "WedgeBegin",
    "wedgebegin": "WedgeBegin",
    "wedgeend": "WedgeEnd",
    "hash": "WedgedHashBegin",
    "wedgedhashbegin": "WedgedHashBegin",
    "wedgedhashend": "WedgedHashEnd",
    "dash": "Dash",
    "dative": "Dative",
    "wavy": "Wavy",
    "bold": "Bold",
}


@dataclass
class Atom2D:
    z: int                 # 原子序数
    symbol: str
    x: float
    y: float
    h: int = 0             # 隐式+显式氢总数
    charge: int = 0
    radical: int = 0       # 未成对电子数（0=闭壳层，1=自由基，2=卡宾/双自由基）
    atom_map: int = 0      # SMILES 原子映射号（供机理局部键与电荷/偶极标注定位）
    isotope: int = 0       # 同位素质量数（0=自然丰度，如 2=氘 D、13=13C）
    color: int | None = None  # 可选 CDXML <colortable> 颜色索引（默认 None = 黑色）
    label: str = ""        # 可选显式缩写/配体文本（如 PPh3、CO、NH3，用于配位/构象模板）
    ignore_warnings: bool = False  # 为 True 时输出 IgnoreWarnings="yes"（过渡态/金属配位中心）


@dataclass
class Bond2D:
    a: int                 # 起点（楔形键的窄端 = 手性中心；配位键的给体端）
    b: int
    order: int = 1
    stereo: str | None = None   # None | "wedge" | "hash"
    partial: str = ""           # "" | "forming" | "breaking" | "partial"（虚线部分成键/断键）
    color: int | None = None    # 可选 CDXML <colortable> 颜色索引（默认 None = 黑色）
    display: str = ""           # 可选显式 CDXML Display（WedgeBegin/WedgedHashBegin/Dash/Dative/Wavy/Bold）


def bond_display_attr(b: Bond2D) -> str:
    """将 Bond2D 的 display/partial/stereo 字段统一映射为 CDXML <b Display="..."> 属性值。"""
    raw = (getattr(b, "display", "") or "").strip()
    if raw:
        return BOND_DISPLAY_MAP.get(raw.lower(), raw)
    if b.partial:
        return "Dash"
    st = (b.stereo or "").strip().lower()
    return BOND_DISPLAY_MAP.get(st, "")


def bond_xml_order_display(b: Bond2D) -> tuple[str, str]:
    """返回 CDXML `<b>` 的 (Order, Display) 属性值。

    在 ChemDraw 23.1.1 CDXML 中，配位键必须序列化为 `Order="dative"` 且不写 `Display="Dative"`
    （ChemDraw 会将 `Order="1" Display="Dative"` 剥离为普通共价单键）。
    """
    disp = bond_display_attr(b)
    if disp == "Dative":
        return ("dative", "")
    return (str(b.order), disp)


@dataclass
class Mol2D:
    atoms: list[Atom2D]
    bonds: list[Bond2D]
    name: str = ""         # 第一行：名称（粗体）
    sub: str = ""          # 第二行：英文名 / 缩写等
    formula: str = ""      # 第三行：分子式（数字自动下标）
    coord_tag: str = ""    # 可选 ChemChat_Coord 模板标签（如 square_planar / chair / metalloporphyrin）
    extra_labels: list[tuple[float, float, str, int, float]] = field(default_factory=list)
    bracket_charge: str = ""  # 可选配合物外方括号电荷（如 "−", "+", "2+"）

    def _atom_visual_box(
        self,
        idx: int,
        a: Atom2D,
        nbrs: dict[int, list[int]],
        *,
        font_size: float = 10.0,
        margin_w: float = 1.6,
    ) -> tuple[float, float, float, float]:
        """计算单个原子（含显式多字符配体或原生杂原子标签）在真实字体下的视觉外接框 (l, t, r, b)。"""
        from .geom.metrics import FACE_FORMULA, measure_run_width

        _LEFT_FLIP = {
            "OH": "HO", "NH2": "H2N", "NH3": "H3N", "PPh3": "Ph3P",
            "PR3": "R3P", "PMe3": "Me3P", "PEt3": "Et3P", "PCy3": "Cy3P",
            "CO": "OC", "CN": "NC", "CH3": "H3C", "CF3": "F3C",
            "NO2": "O2N", "SH": "HS", "OMe": "MeO", "OEt": "EtO", "OAc": "AcO",
        }
        half = max(0.45 * font_size, 4.5)
        lbl = (getattr(a, "label", "") or "").strip()
        dxs = [self.atoms[nb].x - a.x for nb in nbrs.get(idx, ())]
        avg_dx = (sum(dxs) / len(dxs)) if dxs else 0.0

        if lbl:
            nb_ids = nbrs.get(idx, ())
            vertical_up_c = False
            if len(nb_ids) == 1 and len(lbl) >= 2 and lbl.startswith("C") and any(ch.isdigit() for ch in lbl):
                nb_a = self.atoms[nb_ids[0]]
                dx_n, dy_n = nb_a.x - a.x, nb_a.y - a.y
                blen_n = (dx_n * dx_n + dy_n * dy_n) ** 0.5
                if blen_n > 1e-6 and abs(dx_n) < 0.25 * blen_n and dy_n > 0.0:
                    vertical_up_c = True
            disp_lbl = _LEFT_FLIP.get(lbl, lbl) if avg_dx > 1.5 else lbl
            w_fwd = measure_run_width(lbl, font_name="Arial", font_size=font_size, face=FACE_FORMULA)
            w_disp = measure_run_width(disp_lbl, font_name="Arial", font_size=font_size, face=FACE_FORMULA)
            w = max(font_size * 0.65, w_fwd, w_disp)
            if vertical_up_c or avg_dx < -1.5:
                al = a.x - half - margin_w
                ar = a.x - half + w + margin_w
            elif avg_dx > 1.5:
                al = a.x + half - w - margin_w
                ar = a.x + half + margin_w
            else:
                al = a.x - 0.5 * w - margin_w
                ar = a.x + 0.5 * w + margin_w
            at = a.y - font_size * 0.58
            ab = a.y + font_size * 0.58
            return (al, at, ar, ab)

        has_nbr = bool(nbrs.get(idx))
        rad = getattr(a, "radical", 0) or 0
        if a.z == 6 and not a.charge and not rad and has_nbr:
            return (a.x - 1.5, a.y - 1.5, a.x + 1.5, a.y + 1.5)

        h_cnt = int(getattr(a, "h", 0) or 0)
        h_str = "" if h_cnt <= 0 else ("H" if h_cnt == 1 else f"H{h_cnt}")
        nat_fwd = f"{a.symbol}{h_str}"
        nat_rev = f"{h_str}{a.symbol}" if h_str else a.symbol
        disp_nat = nat_rev if avg_dx > 1.5 else nat_fwd
        w = max(
            font_size * 0.65,
            measure_run_width(nat_fwd, font_name="Arial", font_size=font_size, face=FACE_FORMULA),
            measure_run_width(disp_nat, font_name="Arial", font_size=font_size, face=FACE_FORMULA),
        )
        if avg_dx > 1.5:
            al = min(a.x - 0.5 * w, a.x + half - w) - margin_w
            ar = max(a.x + 0.5 * w, a.x + half) + margin_w
        elif avg_dx < -1.5:
            al = min(a.x - 0.5 * w, a.x - half) - margin_w
            ar = max(a.x + 0.5 * w, a.x - half + w) + margin_w
        else:
            al = a.x - 0.5 * w - margin_w
            ar = a.x + 0.5 * w + margin_w
        at = a.y - font_size * 0.55
        ab = a.y + font_size * 0.55
        return (al, at, ar, ab)

    def inner_bbox(self):
        """不含外方括号的结构包围盒；x 方向按真实字体与（杂）原子标签对齐宽度外扩，y 方向固定外扩 8pt。"""
        pad = 8.0
        import math
        valid = [(i, a) for i, a in enumerate(self.atoms) if not (math.isnan(a.x) or math.isnan(a.y))]
        if not valid:
            return (-12.0, -pad, 12.0, pad)
        nbrs: dict[int, list[int]] = {}
        for b in self.bonds:
            nbrs.setdefault(b.a, []).append(b.b)
            nbrs.setdefault(b.b, []).append(b.a)
        x0 = float("inf")
        x1 = -float("inf")
        y0 = float("inf")
        y1 = -float("inf")
        for i, a in valid:
            hw = label_half_width(a, has_nbr=(i in nbrs))
            al, ar = a.x - hw, a.x + hw
            if (getattr(a, "label", "") or "").strip():
                vl, _, vr, _ = self._atom_visual_box(i, a, nbrs, font_size=10.0)
                al = min(al, vl)
                ar = max(ar, vr)
            x0 = min(x0, al)
            x1 = max(x1, ar)
            y0 = min(y0, a.y - pad)
            y1 = max(y1, a.y + pad)
        for lx, ly, ltext, _, lratio in (self.extra_labels or ()):
            lfs = max(6.0, 10.0 * float(lratio))
            hw = max(4.0, len(str(ltext)) * lfs * 0.32 + 1.5)
            x0 = min(x0, lx - hw)
            x1 = max(x1, lx + hw)
            y0 = min(y0, ly - lfs * 0.9)
            y1 = max(y1, ly + lfs * 0.35)
        return (x0, y0, x1, y1)

    def coord_bracket_box(
        self,
        *,
        font_size: float = 10.0,
        bond_length: float = BOND_LEN,
    ) -> tuple[float, float, float, float]:
        """计算带电配合物外方括号精确包围盒（使用真实字体宽度与 MarginWidth 外延，保证 >= 10pt 净空、零裁剪）。"""
        import math

        valid = [(i, a) for i, a in enumerate(self.atoms) if not (math.isnan(a.x) or math.isnan(a.y))]
        if not valid:
            return (-20.0, -14.0, 20.0, 14.0)
        nbrs: dict[int, list[int]] = {}
        for b in self.bonds:
            nbrs.setdefault(b.a, []).append(b.b)
            nbrs.setdefault(b.b, []).append(b.a)
        vx0 = float("inf")
        vy0 = float("inf")
        vx1 = -float("inf")
        vy1 = -float("inf")
        for i, a in valid:
            al, at, ar, ab = self._atom_visual_box(i, a, nbrs, font_size=font_size)
            vx0 = min(vx0, al)
            vx1 = max(vx1, ar)
            vy0 = min(vy0, at)
            vy1 = max(vy1, ab)
        for lx, ly, ltext, _, lratio in (self.extra_labels or ()):
            lfs = max(6.0, font_size * float(lratio))
            hw = max(4.0, len(str(ltext)) * lfs * 0.32 + 1.5)
            vx0 = min(vx0, lx - hw)
            vx1 = max(vx1, lx + hw)
            vy0 = min(vy0, ly - lfs * 0.9)
            vy1 = max(vy1, ly + lfs * 0.35)
        pad_x = max(10.0, 0.70 * bond_length)
        pad_y = max(7.0, 0.48 * bond_length)
        bx0, by0, bx1, by1 = vx0 - pad_x, vy0 - pad_y, vx1 + pad_x, vy1 + pad_y
        if by1 - by0 < 2.2 * bond_length:
            my = 0.5 * (by0 + by1)
            by0, by1 = my - 1.1 * bond_length, my + 1.1 * bond_length
        if bx1 - bx0 < 2.6 * bond_length:
            mx = 0.5 * (bx0 + bx1)
            bx0, bx1 = mx - 1.3 * bond_length, mx + 1.3 * bond_length
        return (bx0, by0, bx1, by1)

    def bbox(self):
        """包围盒；若带外方括号电荷，自动计入方括号及右上角电荷上标占宽。"""
        x0, y0, x1, y1 = self.inner_bbox()
        bchg = (getattr(self, "bracket_charge", "") or "").strip()
        if bchg:
            bx0, by0, bx1, by1 = self.coord_bracket_box()
            mark_dx = 3.2
            chg_w = max(8.0, len(bchg) * 5.8 + 2.5)
            x0 = min(x0, bx0)
            y0 = min(y0, by0 - 2.0)
            x1 = max(x1, bx1 + mark_dx + chg_w)
            y1 = max(y1, by1)
        return (x0, y0, x1, y1)


@dataclass
class Rect:
    """页面坐标下的矩形（pt，y 向下）。"""
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def cx(self) -> float:
        return (self.left + self.right) / 2

    @property
    def cy(self) -> float:
        return (self.top + self.bottom) / 2

    def moved(self, dx: float, dy: float) -> "Rect":
        return Rect(self.left + dx, self.top + dy, self.right + dx, self.bottom + dy)

    def overlap_area(self, o: "Rect") -> float:
        w = min(self.right, o.right) - max(self.left, o.left)
        h = min(self.bottom, o.bottom) - max(self.top, o.top)
        return w * h if w > 0 and h > 0 else 0.0

    def union(self, o: "Rect") -> "Rect":
        return Rect(min(self.left, o.left), min(self.top, o.top), max(self.right, o.right), max(self.bottom, o.bottom))
