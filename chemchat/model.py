"""二维分子的纯数据模型（无 RDKit / ChemDraw 依赖）。

坐标约定：单位 pt，y 轴向下；已缩放到 ChemDraw 默认键长 BOND_LEN。"""
from __future__ import annotations
from dataclasses import dataclass

from .tidy import label_half_width

BOND_LEN = 14.4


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


@dataclass
class Bond2D:
    a: int                 # 起点（楔形键的窄端 = 手性中心）
    b: int
    order: int = 1
    stereo: str | None = None   # None | "wedge" | "hash"
    partial: str = ""           # "" | "forming" | "breaking" | "partial"（虚线部分成键/断键）
    color: int | None = None    # 可选 CDXML <colortable> 颜色索引（默认 None = 黑色）


@dataclass
class Mol2D:
    atoms: list[Atom2D]
    bonds: list[Bond2D]
    name: str = ""         # 第一行：名称（粗体）
    sub: str = ""          # 第二行：英文名 / 缩写等
    formula: str = ""      # 第三行：分子式（数字自动下标）

    def bbox(self):
        """包围盒；x 方向按（杂）原子标签的估算宽度外扩，y 方向固定外扩 8pt。"""
        pad = 8.0
        import math
        valid = [(i, a) for i, a in enumerate(self.atoms) if not (math.isnan(a.x) or math.isnan(a.y))]
        if not valid:
            return (-12.0, -pad, 12.0, pad)
        bonded = {idx for b in self.bonds for idx in (b.a, b.b)}
        return (
            min(a.x - label_half_width(a, has_nbr=(i in bonded)) for i, a in valid),
            min(a.y for _, a in valid) - pad,
            max(a.x + label_half_width(a, has_nbr=(i in bonded)) for i, a in valid),
            max(a.y for _, a in valid) + pad,
        )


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
