"""Single source of truth for ChemChat geometry primitives and font metrics."""
from __future__ import annotations

from .metrics import (
    measure_run_width,
    measure_run_width_fallback,
    measure_runs,
    measure_text_block,
    text_bbox_from_baseline,
)
from .primitives import (
    BBox,
    Point2D,
    arc_bbox,
    arc_points,
    point_to_segment_dist,
    segment_intersection,
    segment_intersects_rect,
    segments_intersect,
)

__all__ = [
    "Point2D",
    "BBox",
    "segments_intersect",
    "segment_intersection",
    "segment_intersects_rect",
    "point_to_segment_dist",
    "arc_points",
    "arc_bbox",
    "measure_run_width",
    "measure_run_width_fallback",
    "measure_runs",
    "measure_text_block",
    "text_bbox_from_baseline",
]
