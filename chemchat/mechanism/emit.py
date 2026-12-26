"""阶段与整图 SceneGraph 顶层容器、重叠检测及 CDXML 组块发射。"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..cdxml import _fmt
from ..geom.metrics import measure_run_width, measure_runs, text_bbox_from_baseline
from ..model import Rect
from ..richtext import mech_symbol_runs, rich_runs_detailed
from ..styles import StylePreset
from ..tidy import text_width
from .model import MechStageSpec
from .overlays import _coord_tag, _mech_tag, _scale_rect
from .scene_items import (
    _BracketChargeSceneItem,
    _FragmentSceneItem,
    _MechSymbolSceneItem,
    _RichTextSceneItem,
)


@dataclass
class _StageScene:
    """纯几何机理阶段 SceneGraph（单次构图、无 dummy XML、支持纯坐标平移与边界缩放）。"""

    stage: MechStageSpec
    items: list
    struct_bbox: Rect
    bbox: Rect
    content_cx: float
    width: float
    top_span: float
    bot_base: float
    bot_span: float
    caption_lines: list[tuple[str, bool]]
    fs: float
    warnings: list[str] = field(default_factory=list)
    bracket_rect: Rect | None = None
    _captions_attached: bool = False

    def shift(self, dx: float, dy: float) -> None:
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return
        for it in self.items:
            it.shift(dx, dy)
        self.struct_bbox = self.struct_bbox.moved(dx, dy)
        self.bbox = self.bbox.moved(dx, dy)
        if self.bracket_rect is not None:
            self.bracket_rect = self.bracket_rect.moved(dx, dy)
        self.content_cx += dx

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        if abs(scale - 1.0) <= 1e-4:
            return
        for it in self.items:
            it.scale_around(ox, oy, scale)
        self.struct_bbox = _scale_rect(self.struct_bbox, ox, oy, scale)
        self.bbox = _scale_rect(self.bbox, ox, oy, scale)
        if self.bracket_rect is not None:
            self.bracket_rect = _scale_rect(self.bracket_rect, ox, oy, scale)
        self.content_cx = ox + (self.content_cx - ox) * scale

    def attach_captions(self, forced_caption_y: float | None = None) -> None:
        if self._captions_attached or not self.caption_lines:
            self._captions_attached = True
            return
        self._captions_attached = True
        base_lbl_y = self.struct_bbox.bottom + 8.5 + self.fs
        lbl_y = max(base_lbl_y, forced_caption_y) if forced_caption_y is not None else base_lbl_y
        for li, (line_txt, is_primary) in enumerate(self.caption_lines):
            ly = lbl_y + li * (self.fs + 2.5)
            l_fs = self.fs if is_primary else max(7.0, self.fs - 1.0)
            l_face = 1 if is_primary else 0
            self.items.append(
                _RichTextSceneItem(
                    kind="rich",
                    x=self.content_cx,
                    y=ly,
                    text=line_txt,
                    fs=l_fs,
                    just="Center",
                    base_face=l_face,
                )
            )
            lw = max(10.0, text_width(line_txt, l_fs))
            self.bbox = self.bbox.union(
                Rect(self.content_cx - lw / 2.0, ly - l_fs, self.content_cx + lw / 2.0, ly + 3.0)
            )

    def collect_atom_map_coords(self) -> dict[int, tuple[float, float]]:
        out: dict[int, tuple[float, float]] = {}
        for it in self.items:
            if isinstance(it, _FragmentSceneItem):
                for mk, xy in it.atom_map_coords.items():
                    out[mk] = xy
        return out

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        out: list[str] = []
        for it in self.items:
            out.extend(it.emit_xml(ids, preset))
        return out


@dataclass
class _MechDocumentScene:
    """整张机理图的顶层纯几何 SceneGraph：统一执行坐标平移/边界缩放，最后单次序列化为 CDXML。"""

    stage_order: list[str]
    stages: dict[str, _StageScene]
    inter_stage_items: list
    title_item: _RichTextSceneItem | None
    overall_rect: Rect

    def shift(self, dx: float, dy: float) -> None:
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return
        for st in self.stages.values():
            st.shift(dx, dy)
        for it in self.inter_stage_items:
            it.shift(dx, dy)
        if self.title_item is not None:
            self.title_item.shift(dx, dy)
        self.overall_rect = self.overall_rect.moved(dx, dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        if abs(scale - 1.0) <= 1e-4:
            return
        for st in self.stages.values():
            st.scale_around(ox, oy, scale)
        for it in self.inter_stage_items:
            it.scale_around(ox, oy, scale)
        if self.title_item is not None:
            self.title_item.scale_around(ox, oy, scale)
        self.overall_rect = _scale_rect(self.overall_rect, ox, oy, scale)

    def stage_boxes(self) -> dict[str, Rect]:
        return {sid: self.stages[sid].bbox for sid in self.stage_order}

    def atom_coords(self) -> dict[str, dict[int, tuple[float, float]]]:
        return {sid: self.stages[sid].collect_atom_map_coords() for sid in self.stage_order}

    def emit_group_xml(self, ids, preset: StylePreset) -> str:
        body_parts: list[str] = []
        if self.title_item is not None:
            body_parts.extend(self.title_item.emit_xml(ids, preset))
        coord_tags_seen: list[str] = []
        for sid in self.stage_order:
            st_sc = self.stages[sid]
            for it in st_sc.items:
                if isinstance(it, _FragmentSceneItem) and it.coord_tag and it.coord_tag not in coord_tags_seen:
                    coord_tags_seen.append(it.coord_tag)
            body_parts.extend(st_sc.emit_xml(ids, preset))
        for it in self.inter_stage_items:
            body_parts.extend(it.emit_xml(ids, preset))
        r = self.overall_rect
        coord_grp_tags = "".join(_coord_tag(next(ids), ct) for ct in coord_tags_seen)
        return (
            f'<group id="{next(ids)}" BoundingBox="{_fmt(r.left)} {_fmt(r.top)} '
            f'{_fmt(r.right)} {_fmt(r.bottom)}">'
            f'{"".join(body_parts)}'
            f'{_mech_tag(next(ids), "block")}'
            f"{coord_grp_tags}"
            f"</group>"
        )


def _scene_has_text_overlap(doc_scene: _MechDocumentScene, preset: StylePreset) -> bool:
    """在纯几何 SceneGraph 上零开销检测任意两个文本元素是否存在面积 > 0.0 pt² 的重叠。"""
    cap_font = preset.caption_font or preset.font_name or "Arial"
    lbl_font = preset.label_font or preset.font_name or "Arial"
    boxes: list[tuple[float, float, float, float]] = []

    def _add_item(it) -> None:
        if isinstance(it, _RichTextSceneItem):
            txt = (it.text or "").strip()
            if not txt:
                return
            if it.kind == "plain":
                w = measure_run_width(txt, cap_font, it.fs, face=it.base_face)
            else:
                fmode = "formula" if it.kind == "condition" else "explicit"
                rr = rich_runs_detailed(
                    txt,
                    base_face=it.base_face,
                    formulas=True,
                    italics=True,
                    formula_mode=fmode,
                )
                w, _ = measure_runs(rr.runs, default_font=cap_font, font_size=it.fs)
            boxes.append(text_bbox_from_baseline(it.x, it.y, w, it.fs, justification=it.just))
        elif isinstance(it, _BracketChargeSceneItem):
            txt = (it.text or "").strip()
            if not txt:
                return
            w = measure_run_width(txt, lbl_font, it.fs, face=it.face)
            boxes.append(text_bbox_from_baseline(it.x, it.y, w, it.fs, justification="Left"))
        elif isinstance(it, _MechSymbolSceneItem):
            runs = mech_symbol_runs(it.symbol_kind, base_face=it.base_face)
            w, _ = measure_runs(runs, default_font=lbl_font, font_size=it.fs)
            boxes.append(text_bbox_from_baseline(it.x, it.y, w, it.fs, justification=it.just))

    if doc_scene.title_item is not None:
        _add_item(doc_scene.title_item)
    for sid in doc_scene.stage_order:
        for it in doc_scene.stages[sid].items:
            _add_item(it)
    for it in doc_scene.inter_stage_items:
        _add_item(it)

    n = len(boxes)
    for i in range(n):
        l1, t1, r1, b1 = boxes[i]
        for j in range(i + 1, n):
            l2, t2, r2, b2 = boxes[j]
            ow = min(r1, r2) - max(l1, l2)
            if ow <= 0.0:
                continue
            oh = min(b1, b2) - max(t1, t2)
            if oh > 0.0:
                return True
    return False
