"""Style-aware CDXML `<arrow>` XML builders parameterized by `StylePreset.geometry_ratios`.

Supports:
  - Straight reaction arrows: single, equilibrium, resonance, dashed, retrosynthesis, failed (`NoGo="Cross"`)
  - Curved electron-pushing arrows (2e full arrowhead & 1e fishhook half arrowhead)
"""
from __future__ import annotations

import math
from typing import Iterator

from ..geom.primitives import arc_bbox
from ..styles import DEFAULT_STYLE, StylePreset


def _fmt(v: float) -> str:
    return f"{float(v):.2f}"


def _fmt_num(v: float) -> str:
    return f"{float(v):g}"


def _preset(preset: StylePreset | None) -> StylePreset:
    return preset if isinstance(preset, StylePreset) else DEFAULT_STYLE


def build_straight_arrow_xml(
    ids: Iterator[int],
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    arrow_type: str = "single",
    preset: StylePreset | None = None,
    line_width: float | None = None,
    extra_attrs: str = "",
    inner_xml: str = "",
) -> list[str]:
    """Build one or two (for equilibrium) CDXML `<arrow>` strings from `p0` to `p1`."""
    pr = _preset(preset)
    bl = pr.bond_length
    head_size = int(round(pr.ratio("reaction_arrow_head_size", 1000.0)))
    head_width = int(round(pr.ratio("reaction_arrow_head_width", 250.0)))
    eq_half_off = pr.ratio("equilibrium_shaft_half_offset_bl", 0.153) * bl
    retro_spacing = int(round(pr.ratio("retrosynthesis_shaft_spacing", 300.0)))

    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    # Unit normal pointing "up" in screen coordinates (for horizontal L->R arrow, normal is (0, -1))
    if length > 1e-6:
        nx, ny = dy / length, -dx / length
    else:
        nx, ny = 0.0, -1.0

    lw_attr = f' LineWidth="{_fmt_num(line_width)}"' if line_width is not None else ""
    extra = (f" {extra_attrs.strip()}" if extra_attrs and extra_attrs.strip() else "")
    close_tag = f">{inner_xml}</arrow>" if inner_xml else "/>"
    atype = (arrow_type or "single").strip().lower()

    if atype == "equilibrium":
        tx0, ty0 = x0 + nx * eq_half_off, y0 + ny * eq_half_off
        tx1, ty1 = x1 + nx * eq_half_off, y1 + ny * eq_half_off
        bx0, by0 = x0 - nx * eq_half_off, y0 - ny * eq_half_off
        bx1, by1 = x1 - nx * eq_half_off, y1 - ny * eq_half_off
        t_bb = (
            min(tx0, tx1),
            min(ty0, ty1) - 3.0,
            max(tx0, tx1),
            max(ty0, ty1) + 1.0,
        )
        b_bb = (
            min(bx0, bx1),
            min(by0, by1) - 1.0,
            max(bx0, bx1),
            max(by0, by1) + 3.0,
        )
        return [
            (
                f'<arrow id="{next(ids)}" '
                f'BoundingBox="{_fmt(t_bb[0])} {_fmt(t_bb[1])} {_fmt(t_bb[2])} {_fmt(t_bb[3])}" '
                f'ArrowheadType="Solid" ArrowheadHead="HalfLeft" '
                f'HeadSize="{head_size}" ArrowheadWidth="{head_width}"{lw_attr} '
                f'Head3D="{_fmt(tx1)} {_fmt(ty1)} 0.0" Tail3D="{_fmt(tx0)} {_fmt(ty0)} 0.0"'
                f"{extra}{close_tag}"
            ),
            (
                f'<arrow id="{next(ids)}" '
                f'BoundingBox="{_fmt(b_bb[0])} {_fmt(b_bb[1])} {_fmt(b_bb[2])} {_fmt(b_bb[3])}" '
                f'ArrowheadType="Solid" ArrowheadHead="HalfLeft" '
                f'HeadSize="{head_size}" ArrowheadWidth="{head_width}"{lw_attr} '
                f'Head3D="{_fmt(bx0)} {_fmt(by0)} 0.0" Tail3D="{_fmt(bx1)} {_fmt(by1)} 0.0"'
                f"{extra}{close_tag}"
            ),
        ]

    pad_y = 6.0 if atype in ("failed", "no_go", "no_reaction", "cross") else (5.0 if atype == "retrosynthesis" else 4.0)
    bb = (
        min(x0, x1),
        min(y0, y1) - pad_y,
        max(x0, x1),
        max(y0, y1) + pad_y,
    )
    bb_str = f"{_fmt(bb[0])} {_fmt(bb[1])} {_fmt(bb[2])} {_fmt(bb[3])}"
    pts_str = f'Head3D="{_fmt(x1)} {_fmt(y1)} 0.0" Tail3D="{_fmt(x0)} {_fmt(y0)} 0.0"'

    if atype == "resonance":
        return [
            f'<arrow id="{next(ids)}" BoundingBox="{bb_str}" '
            f'ArrowheadType="Solid" ArrowheadHead="Full" ArrowheadTail="Full" '
            f'HeadSize="{head_size}" ArrowheadWidth="{head_width}"{lw_attr} '
            f"{pts_str}{extra}{close_tag}"
        ]
    if atype == "dashed":
        return [
            f'<arrow id="{next(ids)}" LineType="Dashed" BoundingBox="{bb_str}" '
            f'ArrowheadType="Solid" ArrowheadHead="Full" '
            f'HeadSize="{head_size}" ArrowheadWidth="{head_width}"{lw_attr} '
            f"{pts_str}{extra}{close_tag}"
        ]
    if atype == "retrosynthesis":
        retro_head = int(round(head_size * 1.2))
        retro_width = int(round(head_width * 1.4))
        return [
            f'<arrow id="{next(ids)}" BoundingBox="{bb_str}" '
            f'ArrowheadType="Hollow" ArrowheadHead="Full" ArrowShaftSpacing="{retro_spacing}" '
            f'HeadSize="{retro_head}" ArrowheadWidth="{retro_width}"{lw_attr} '
            f"{pts_str}{extra}{close_tag}"
        ]
    if atype in ("failed", "no_go", "no_reaction", "cross"):
        return [
            f'<arrow id="{next(ids)}" BoundingBox="{bb_str}" '
            f'ArrowheadType="Solid" ArrowheadHead="Full" NoGo="Cross" '
            f'HeadSize="{head_size}" ArrowheadWidth="{head_width}"{lw_attr} '
            f"{pts_str}{extra}{close_tag}"
        ]

    # default: single straight arrow
    return [
        f'<arrow id="{next(ids)}" BoundingBox="{bb_str}" '
        f'ArrowheadType="Solid" ArrowheadHead="Full" '
        f'HeadSize="{head_size}" ArrowheadWidth="{head_width}"{lw_attr} '
        f"{pts_str}{extra}{close_tag}"
    ]


def build_reaction_arrow_xml(
    arrow_x0: float,
    arrow_x1: float,
    arrow_y: float,
    arrow_type: str,
    ids: Iterator[int],
    *,
    preset: StylePreset | None = None,
    extra_attrs: str = "",
) -> list[str]:
    """Convenience wrapper for horizontal reaction arrows (single/equilibrium/resonance/dashed/retrosynthesis/failed)."""
    return build_straight_arrow_xml(
        ids,
        (arrow_x0, arrow_y),
        (arrow_x1, arrow_y),
        arrow_type=arrow_type,
        preset=preset,
        extra_attrs=extra_attrs,
    )


def build_curved_arrow_xml(
    aid: int | str,
    tail: tuple[float, float],
    head: tuple[float, float],
    center: tuple[float, float],
    angular_size_deg: float,
    *,
    preset: StylePreset | None = None,
    electrons: int = 2,
    arrowhead_head: str | None = None,
    line_width: float | None = None,
    extra_attrs: str = "",
    inner_xml: str = "",
) -> str:
    """Build a style-aware circular-arc curved arrow `<arrow>` (electron-pushing 2e or 1e fishhook).

    Uses lighter `HeadSize` (`curved_arrow_head_size`, default 650) than straight reaction arrows.
    `angular_size_deg` follows CDXML sign convention:
      - `angular_size_deg < 0`: clockwise in screen coordinates (positive sweep in atan2)
      - `angular_size_deg > 0`: counter-clockwise in screen coordinates (negative sweep in atan2)
    """
    pr = _preset(preset)
    head_size = int(round(pr.ratio("curved_arrow_head_size", 650.0)))
    head_width = int(round(pr.ratio("curved_arrow_head_width", 200.0)))

    tx, ty = float(tail[0]), float(tail[1])
    hx, hy = float(head[0]), float(head[1])
    cx, cy = float(center[0]), float(center[1])
    radius = max(1e-3, math.hypot(tx - cx, ty - cy))

    start_ang = math.atan2(ty - cy, tx - cx)
    # CDXML AngularSize is negative for clockwise screen sweep (increasing screen angle)
    sweep_rad = -math.radians(float(angular_size_deg))
    bb = arc_bbox((cx, cy), radius, start_ang, sweep_rad).expand(2.0)

    maj_x, maj_y = cx + radius, cy
    min_x, min_y = cx, cy + radius

    if arrowhead_head:
        ah = arrowhead_head
    elif electrons == 1:
        ah = "HalfLeft" if angular_size_deg < 0 else "HalfRight"
    else:
        ah = "Full"

    lw_attr = f' LineWidth="{_fmt_num(line_width)}"' if line_width is not None else ""
    extra = (f" {extra_attrs.strip()}" if extra_attrs and extra_attrs.strip() else "")
    close_tag = f">{inner_xml}</arrow>" if inner_xml else "/>"

    return (
        f'<arrow id="{aid}" '
        f'BoundingBox="{_fmt(bb.left)} {_fmt(bb.top)} {_fmt(bb.right)} {_fmt(bb.bottom)}" '
        f'ArrowheadType="Solid" ArrowheadHead="{ah}" '
        f'HeadSize="{head_size}" ArrowheadWidth="{head_width}" '
        f'AngularSize="{_fmt(angular_size_deg)}"{lw_attr} '
        f'Head3D="{_fmt(hx)} {_fmt(hy)} 0.0" Tail3D="{_fmt(tx)} {_fmt(ty)} 0.0" '
        f'Center3D="{_fmt(cx)} {_fmt(cy)} 0.0" '
        f'MajorAxisEnd3D="{_fmt(maj_x)} {_fmt(maj_y)} 0.0" '
        f'MinorAxisEnd3D="{_fmt(min_x)} {_fmt(min_y)} 0.0"'
        f"{extra}{close_tag}"
    )
