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

    def bbox(self):
        """包围盒；x 方向按（杂）原子标签的估算宽度外扩，y 方向固定外扩 8pt。"""
        pad = 8.0
        import math
        valid = [(i, a) for i, a in enumerate(self.atoms) if not (math.isnan(a.x) or math.isnan(a.y))]
        if not valid:
            return (-12.0, -pad, 12.0, pad)
        bonded = {idx for b in self.bonds for idx in (b.a, b.b)}
        x0 = min(a.x - label_half_width(a, has_nbr=(i in bonded)) for i, a in valid)
        y0 = min(a.y for _, a in valid) - pad
        x1 = max(a.x + label_half_width(a, has_nbr=(i in bonded)) for i, a in valid)
        y1 = max(a.y for _, a in valid) + pad
        for lx, ly, ltext, _, lratio in (self.extra_labels or ()):
            lfs = max(6.0, 10.0 * float(lratio))
            hw = max(4.0, len(str(ltext)) * lfs * 0.32 + 1.5)
            x0 = min(x0, lx - hw)
            x1 = max(x1, lx + hw)
            y0 = min(y0, ly - lfs * 0.9)
            y1 = max(y1, ly + lfs * 0.35)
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
