"""Pure-Python 2D geometry primitives (unit: CDXML PostScript pt, y-axis downward).

Zero third-party dependencies. Serves as the single source of truth for
bounding boxes, segment/rect/arc intersections, and distances across
layout, linter, mechanism, cycle, and benchmark modules.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Iterator, Sequence, Union

PointLike = Union["Point2D", tuple[float, float], Sequence[float]]


def _xy(p: PointLike) -> tuple[float, float]:
    if isinstance(p, Point2D):
        return p.x, p.y
    return float(p[0]), float(p[1])


@dataclass(frozen=True)
class Point2D:
    """Immutable 2D point in CDXML PostScript points (y-axis downward)."""

    x: float
    y: float

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)

    def distance_to(self, other: PointLike) -> float:
        ox, oy = _xy(other)
        return math.hypot(self.x - ox, self.y - oy)

    def __add__(self, other: PointLike) -> "Point2D":
        ox, oy = _xy(other)
        return Point2D(self.x + ox, self.y + oy)

    def __sub__(self, other: PointLike) -> "Point2D":
        ox, oy = _xy(other)
        return Point2D(self.x - ox, self.y - oy)

    def __iter__(self) -> Iterator[float]:
        yield self.x
        yield self.y

    def __getitem__(self, idx: int) -> float:
        return (self.x, self.y)[idx]


@dataclass(frozen=True)
class BBox:
    """Immutable axis-aligned bounding box (left, top, right, bottom) in pt."""

    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def from_coords(cls, x0: float, y0: float, x1: float, y1: float) -> "BBox":
        return cls(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    @classmethod
    def from_points(cls, pts: Iterable[PointLike]) -> "BBox":
        coords = [_xy(p) for p in pts]
        if not coords:
            raise ValueError("BBox.from_points requires at least one point")
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        return cls(min(xs), min(ys), max(xs), max(ys))

    @classmethod
    def from_rect(cls, rect: object) -> "BBox":
        if isinstance(rect, BBox):
            return rect
        return cls(
            float(getattr(rect, "left")),
            float(getattr(rect, "top")),
            float(getattr(rect, "right")),
            float(getattr(rect, "bottom")),
        )

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def cx(self) -> float:
        return (self.left + self.right) * 0.5

    @property
    def cy(self) -> float:
        return (self.top + self.bottom) * 0.5

    @property
    def area(self) -> float:
        return self.width * self.height

    def expand(self, pad_x: float, pad_y: float | None = None) -> "BBox":
        py = pad_x if pad_y is None else pad_y
        return BBox(self.left - pad_x, self.top - py, self.right + pad_x, self.bottom + py)

    def shift(self, dx: float, dy: float) -> "BBox":
        return BBox(self.left + dx, self.top + dy, self.right + dx, self.bottom + dy)

    def moved(self, dx: float, dy: float) -> "BBox":
        return self.shift(dx, dy)

    def contains_point(self, p: PointLike, pad: float = 0.0) -> bool:
        px, py = _xy(p)
        return (
            (self.left - pad) <= px <= (self.right + pad)
            and (self.top - pad) <= py <= (self.bottom + pad)
        )

    def overlap_area(self, other: "BBox") -> float:
        o = BBox.from_rect(other)
        w = min(self.right, o.right) - max(self.left, o.left)
        h = min(self.bottom, o.bottom) - max(self.top, o.top)
        return (w * h) if (w > 0.0 and h > 0.0) else 0.0

    def intersects(self, other: "BBox", tol: float = 0.0) -> bool:
        """Return True if boxes strictly overlap (or overlap when padded by tol > 0)."""
        o = BBox.from_rect(other)
        return (
            (self.left - tol) < o.right
            and o.left < (self.right + tol)
            and (self.top - tol) < o.bottom
            and o.top < (self.bottom + tol)
        )

    def distance_to_rect(self, other: "BBox") -> float:
        """Minimum Euclidean distance between two axis-aligned rectangles (0 if overlapping/touching)."""
        o = BBox.from_rect(other)
        dx = max(0.0, o.left - self.right, self.left - o.right)
        dy = max(0.0, o.top - self.bottom, self.top - o.bottom)
        return math.hypot(dx, dy)

    def union(self, other: "BBox") -> "BBox":
        o = BBox.from_rect(other)
        return BBox(
            min(self.left, o.left),
            min(self.top, o.top),
            max(self.right, o.right),
            max(self.bottom, o.bottom),
        )


def _cross2(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _on_segment_1d(p: float, a: float, b: float, tol: float) -> bool:
    return min(a, b) - tol <= p <= max(a, b) + tol


def segment_intersection(
    a1: PointLike,
    a2: PointLike,
    b1: PointLike,
    b2: PointLike,
    *,
    tol: float = 1e-9,
    endpoint_margin: float = 0.0,
) -> Point2D | None:
    """Return intersection Point2D of segments [a1, a2] and [b1, b2], or None.

    When endpoint_margin > 0 (e.g. 0.05), restricts parameter t, u to
    (endpoint_margin, 1 - endpoint_margin) to ignore shared endpoints.
    """
    ax1, ay1 = _xy(a1)
    ax2, ay2 = _xy(a2)
    bx1, by1 = _xy(b1)
    bx2, by2 = _xy(b2)

    dx1, dy1 = ax2 - ax1, ay2 - ay1
    dx2, dy2 = bx2 - bx1, by2 - by1
    denom = _cross2(dx1, dy1, dx2, dy2)
    rx, ry = bx1 - ax1, by1 - ay1

    if abs(denom) <= tol:
        # Parallel or collinear
        if endpoint_margin > 0.0:
            return None
        if abs(_cross2(rx, ry, dx1, dy1)) > tol * max(1.0, math.hypot(dx1, dy1)):
            return None
        # Collinear: check 1D overlap on dominant axis
        if abs(dx1) >= abs(dy1) and abs(dx1) > tol:
            lo = max(min(ax1, ax2), min(bx1, bx2))
            hi = min(max(ax1, ax2), max(bx1, bx2))
            if lo <= hi + tol:
                mid_x = 0.5 * (lo + hi)
                t = (mid_x - ax1) / dx1
                return Point2D(mid_x, ay1 + t * dy1)
            return None
        if abs(dy1) > tol:
            lo = max(min(ay1, ay2), min(by1, by2))
            hi = min(max(ay1, ay2), max(by1, by2))
            if lo <= hi + tol:
                mid_y = 0.5 * (lo + hi)
                t = (mid_y - ay1) / dy1
                return Point2D(ax1 + t * dx1, mid_y)
            return None
        # Degenerate point segment [a1, a2]
        if point_to_segment_dist(a1, b1, b2) <= tol:
            return Point2D(ax1, ay1)
        return None

    t = _cross2(rx, ry, dx2, dy2) / denom
    u = _cross2(rx, ry, dx1, dy1) / denom
    if endpoint_margin > 0.0:
        if endpoint_margin < t < (1.0 - endpoint_margin) and endpoint_margin < u < (1.0 - endpoint_margin):
            return Point2D(ax1 + t * dx1, ay1 + t * dy1)
        return None

    if -tol <= t <= 1.0 + tol and -tol <= u <= 1.0 + tol:
        return Point2D(ax1 + t * dx1, ay1 + t * dy1)
    return None


def segments_intersect(
    a1: PointLike,
    a2: PointLike,
    b1: PointLike,
    b2: PointLike,
    tol: float = 1e-9,
    *,
    endpoint_margin: float = 0.0,
) -> bool:
    """Return True if segments [a1, a2] and [b1, b2] intersect."""
    return (
        segment_intersection(a1, a2, b1, b2, tol=tol, endpoint_margin=endpoint_margin)
        is not None
    )


def segment_intersects_rect(
    p1: PointLike,
    p2: PointLike,
    rect: object,
    pad: float = 0.0,
) -> bool:
    """Return True if segment [p1, p2] intersects axis-aligned rect expanded by pad (Liang-Barsky)."""
    x1, y1 = _xy(p1)
    x2, y2 = _xy(p2)
    box = BBox.from_rect(rect).expand(pad) if pad != 0.0 else BBox.from_rect(rect)
    dx = x2 - x1
    dy = y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x1 - box.left),
        (dx, box.right - x1),
        (-dy, y1 - box.top),
        (dy, box.bottom - y1),
    ):
        if p == 0.0:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def point_to_segment_dist(p: PointLike, a: PointLike, b: PointLike) -> float:
    """Minimum Euclidean distance from point p to line segment [a, b]."""
    px, py = _xy(p)
    ax, ay = _xy(a)
    bx, by = _xy(b)
    dx = bx - ax
    dy = by - ay
    len2 = dx * dx + dy * dy
    if len2 <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / len2
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def arc_points(
    center: PointLike,
    radius: float,
    start_ang: float,
    sweep_ang: float,
    steps: int = 16,
) -> list[Point2D]:
    """Sample steps + 1 points along a circular arc (angles in radians, screen coordinates)."""
    cx, cy = _xy(center)
    r = abs(float(radius))
    n = max(1, int(steps))
    out: list[Point2D] = []
    for i in range(n + 1):
        ang = start_ang + sweep_ang * (i / n)
        out.append(Point2D(cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return out


def arc_bbox(
    center: PointLike,
    radius: float,
    start_ang: float,
    sweep_ang: float,
) -> BBox:
    """Exact analytical bounding box of a circular arc (angles in radians)."""
    cx, cy = _xy(center)
    r = abs(float(radius))
    if abs(sweep_ang) >= 2.0 * math.pi - 1e-9:
        return BBox(cx - r, cy - r, cx + r, cy + r)

    end_ang = start_ang + sweep_ang
    lo_ang = min(start_ang, end_ang)
    hi_ang = max(start_ang, end_ang)

    pts = [
        (cx + r * math.cos(start_ang), cy + r * math.sin(start_ang)),
        (cx + r * math.cos(end_ang), cy + r * math.sin(end_ang)),
    ]

    # Include any cardinal extrema (k * pi/2) falling within [lo_ang, hi_ang]
    half_pi = math.pi * 0.5
    k_start = math.ceil((lo_ang - 1e-12) / half_pi)
    k_end = math.floor((hi_ang + 1e-12) / half_pi)
    for k in range(k_start, k_end + 1):
        ang = k * half_pi
        if lo_ang - 1e-12 <= ang <= hi_ang + 1e-12:
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return BBox(min(xs), min(ys), max(xs), max(ys))
