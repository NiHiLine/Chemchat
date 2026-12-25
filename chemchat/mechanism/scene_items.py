"""纯几何 SceneGraph 原语节点（两阶段解耦：构图/变换与单次 XML 发射）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from xml.sax.saxutils import escape
import math

from ..cdxml import (
    _cdxml_atom_label_text,
    _fmt,
    _nickname_inner_fragment_xml,
    _rich_text_el,
    _text_el,
    _wrap_width,
)
from ..model import Bond2D, Mol2D, Rect, bond_xml_order_display
from ..reactions import _condition_text_el
from ..richtext import FACE_PLAIN, rich_runs, runs_to_cdxml
from ..styles import StylePreset
from ..xml_emit.arrows import build_curved_arrow_xml, build_straight_arrow_xml
from ..xml_emit.doc import CJK_FONT_ID, FONT_ID, GREEK_FONT_ID
from .overlays import (
    _charge_sign_str,
    _coord_tag,
    _mech_symbol_el,
    _mech_tag,
    _scale_pt,
    _scale_rect,
    _symbol_graphic_el,
)


@dataclass
class _PlacedUnitGeom:
    """已落位物种的几何元数据（供弯箭头端点定位与碰撞避障使用，支持纯几何平移）。"""

    species_index: int
    mol: Mol2D
    atom_label_boxes: dict[int, Rect | None]
    overlay_boxes: list[Rect]
    bbox: Rect
    is_placeholder: bool = False
    overlay_owners: list[tuple[Rect, tuple[int, int] | None]] = field(default_factory=list)
    ho_left_atoms: set[int] = field(default_factory=set)
    charge_sym_centers: dict[int, tuple[float, float]] = field(default_factory=dict)

    def shift(self, dx: float, dy: float) -> None:
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return
        for a in self.mol.atoms:
            a.x += dx
            a.y += dy
        self.atom_label_boxes = {
            k: (v.moved(dx, dy) if v is not None else None) for k, v in self.atom_label_boxes.items()
        }
        self.overlay_boxes = [r.moved(dx, dy) for r in self.overlay_boxes]
        self.overlay_owners = [(r.moved(dx, dy), own) for r, own in self.overlay_owners]
        self.bbox = self.bbox.moved(dx, dy)
        self.charge_sym_centers = {
            k: (xy[0] + dx, xy[1] + dy) for k, xy in self.charge_sym_centers.items()
        }


@dataclass
class _AtomNodeScene:
    atom_idx: int
    x: float
    y: float
    z: int
    h: int
    radical: int
    atom_map: int
    eff_charge: int
    include_element: bool
    include_charge: bool
    ignore_warnings: bool
    include_num_hydrogens: bool
    node_tag_values: list[str]
    explicit_label_text: str | None
    explicit_label_just: str
    explicit_label_show_charge: bool
    fs: float
    isotope: int = 0
    use_nickname_wrapper: bool = False
    nick_nbr_xy: tuple[float, float] | None = None

    def shift(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy
        if self.nick_nbr_xy is not None:
            self.nick_nbr_xy = (self.nick_nbr_xy[0] + dx, self.nick_nbr_xy[1] + dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.x, self.y = _scale_pt((self.x, self.y), ox, oy, scale)
        if self.nick_nbr_xy is not None:
            self.nick_nbr_xy = _scale_pt(self.nick_nbr_xy, ox, oy, scale)

    def emit_xml(self, ids, atom_id: int) -> str:
        attrs = f'id="{atom_id}" p="{_fmt(self.x)} {_fmt(self.y)}"'
        if self.use_nickname_wrapper:
            attrs += ' NodeType="Nickname"'
        elif self.include_element:
            attrs += f' Element="{self.z}"'
        if self.include_charge:
            attrs += f' Charge="{self.eff_charge}"'
        if self.isotope > 0:
            attrs += f' Isotope="{self.isotope}"'
        if self.radical > 0:
            rad_name = "Triplet" if self.radical >= 2 else "Doublet"
            attrs += f' Radical="{rad_name}"'
        if self.ignore_warnings:
            attrs += ' IgnoreWarnings="yes"'

        node_tags = "".join(_mech_tag(next(ids), tv) for tv in self.node_tag_values)
        if self.explicit_label_text is not None:
            eff_just = self.explicit_label_just
            emit_text = _cdxml_atom_label_text(self.explicit_label_text, eff_just)
            t_attrs = attrs if self.use_nickname_wrapper else (attrs + f' NumHydrogens="{self.h}"')
            runs_xml = f'<s font="{FONT_ID}" size="{self.fs}" face="96">{escape(emit_text)}</s>'
            if self.explicit_label_show_charge and self.eff_charge:
                sign = _charge_sign_str(self.eff_charge)
                runs_xml += f'<s font="{FONT_ID}" size="{self.fs}" face="64">{sign}</s>'
            half = self.fs * 0.36
            t_pdx = half if eff_just == "Right" else (0.0 if eff_just == "Center" else -half)
            nick_frag = ""
            if self.use_nickname_wrapper:
                nb_x, nb_y = self.nick_nbr_xy if self.nick_nbr_xy is not None else (self.x + 14.4, self.y)
                nick_frag = _nickname_inner_fragment_xml(ids, self.x, self.y, nb_x, nb_y)
            return (
                f'<n {t_attrs}>{nick_frag}<t id="{next(ids)}" p="{_fmt(self.x + t_pdx)} {_fmt(self.y + self.fs * 0.36)}" '
                f'Justification="{eff_just}" LabelJustification="{eff_just}" LabelAlignment="{eff_just}">{runs_xml}</t>{node_tags}</n>'
            )

        if self.include_num_hydrogens:
            attrs += f' NumHydrogens="{self.h}"'
        if node_tags:
            return f"<n {attrs}>{node_tags}</n>"
        return f"<n {attrs}/>"


@dataclass
class _SymbolGraphicScene:
    cx: float
    cy: float
    symbol_type: str
    radius: float
    attr: str
    target_atom_idx: int
    tag_value: str

    def shift(self, dx: float, dy: float) -> None:
        self.cx += dx
        self.cy += dy

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.cx, self.cy = _scale_pt((self.cx, self.cy), ox, oy, scale)

    def emit_xml(self, ids, atom_id_map: dict[int, int]) -> str:
        return _symbol_graphic_el(
            next(ids),
            self.cx,
            self.cy,
            self.symbol_type,
            self.radius,
            self.attr,
            atom_id_map[self.target_atom_idx],
            ids,
            tag_value=self.tag_value,
        )


@dataclass
class _FragmentSceneItem:
    atoms: list[_AtomNodeScene]
    covalent_bonds: list[Bond2D]
    frag_graphics: list[_SymbolGraphicScene]
    frag_bbox: Rect
    frag_tag_value: str | None
    atom_map_coords: dict[int, tuple[float, float]]
    partial_bonds: list[Bond2D] = field(default_factory=list)
    coord_tag: str = ""

    def shift(self, dx: float, dy: float) -> None:
        for a in self.atoms:
            a.shift(dx, dy)
        for fg in self.frag_graphics:
            fg.shift(dx, dy)
        self.frag_bbox = self.frag_bbox.moved(dx, dy)
        self.atom_map_coords = {
            mk: (xy[0] + dx, xy[1] + dy) for mk, xy in self.atom_map_coords.items()
        }

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        for a in self.atoms:
            a.scale_around(ox, oy, scale)
        for fg in self.frag_graphics:
            fg.scale_around(ox, oy, scale)
        self.frag_bbox = _scale_rect(self.frag_bbox, ox, oy, scale)
        self.atom_map_coords = {
            mk: _scale_pt(xy, ox, oy, scale) for mk, xy in self.atom_map_coords.items()
        }

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        frag_tag = _mech_tag(next(ids), self.frag_tag_value) if self.frag_tag_value else ""
        ctag_xml = _coord_tag(next(ids), self.coord_tag) if self.coord_tag else ""
        parts = [
            f'<fragment id="{next(ids)}" BoundingBox="{_fmt(self.frag_bbox.left)} {_fmt(self.frag_bbox.top)} '
            f'{_fmt(self.frag_bbox.right)} {_fmt(self.frag_bbox.bottom)}">'
        ]
        atom_id: dict[int, int] = {}
        for a in self.atoms:
            aid = next(ids)
            atom_id[a.atom_idx] = aid
            parts.append(a.emit_xml(ids, aid))
        for b in self.covalent_bonds:
            ord_val, disp_val = bond_xml_order_display(b)
            disp = f' Display="{disp_val}"' if disp_val else ""
            if self.coord_tag and (ord_val == "dative" or disp_val in ("Dash", "Bold", "Wavy", "WedgeBegin", "WedgedHashBegin")):
                parts.append(
                    f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{ord_val}"{disp}>'
                    f'{_coord_tag(next(ids), self.coord_tag)}</b>'
                )
            else:
                parts.append(f'<b id="{next(ids)}" B="{atom_id[b.a]}" E="{atom_id[b.b]}" Order="{ord_val}"{disp}/>')
        for pb in self.partial_bonds:
            pkind = str(pb.partial or "partial")
            pb_tag = _mech_tag(next(ids), f"partial_bond:{pkind}")
            parts.append(
                f'<b id="{next(ids)}" B="{atom_id[pb.a]}" E="{atom_id[pb.b]}" Order="1" Display="Dash">'
                f"{pb_tag}</b>"
            )
        for fg in self.frag_graphics:
            parts.append(fg.emit_xml(ids, atom_id))
        if frag_tag:
            parts.append(frag_tag)
        if ctag_xml:
            parts.append(ctag_xml)
        parts.append("</fragment>")
        return ["".join(parts)]


@dataclass
class _PartialBondSceneItem:
    p1: tuple[float, float]
    p2: tuple[float, float]
    partial_kind: str

    def shift(self, dx: float, dy: float) -> None:
        self.p1 = (self.p1[0] + dx, self.p1[1] + dy)
        self.p2 = (self.p2[0] + dx, self.p2[1] + dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.p1 = _scale_pt(self.p1, ox, oy, scale)
        self.p2 = _scale_pt(self.p2, ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        pb_tag = _mech_tag(next(ids), f"partial_bond:{self.partial_kind}")
        return [
            f'<graphic id="{next(ids)}" BoundingBox="{_fmt(self.p1[0])} {_fmt(self.p1[1])} '
            f'{_fmt(self.p2[0])} {_fmt(self.p2[1])}" '
            f'GraphicType="Line" LineType="Dashed">{pb_tag}</graphic>'
        ]


@dataclass
class _MechSymbolSceneItem:
    x: float
    y: float
    symbol_kind: str
    fs: float
    tag_value: str
    just: str = "Center"
    base_face: int = FACE_PLAIN

    def shift(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.x, self.y = _scale_pt((self.x, self.y), ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        return [
            _mech_symbol_el(
                next(ids),
                self.x,
                self.y,
                self.symbol_kind,
                self.fs,
                ids,
                tag_value=self.tag_value,
                just=self.just,
                base_face=self.base_face,
            )
        ]


@dataclass
class _BracketSceneItem:
    rect: Rect
    tag_value: str
    coord_tag: str = ""

    def shift(self, dx: float, dy: float) -> None:
        self.rect = self.rect.moved(dx, dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.rect = _scale_rect(self.rect, ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        b_tag = _mech_tag(next(ids), self.tag_value)
        c_tag = _coord_tag(next(ids), self.coord_tag) if self.coord_tag else ""
        return [
            f'<graphic id="{next(ids)}" BoundingBox="{_fmt(self.rect.left)} {_fmt(self.rect.top)} '
            f'{_fmt(self.rect.right)} {_fmt(self.rect.bottom)}" '
            f'GraphicType="Bracket" BracketType="SquarePair">'
            f"{b_tag}{c_tag}</graphic>"
        ]


@dataclass
class _BracketChargeSceneItem:
    x: float
    y: float
    text: str
    fs: float
    face: int
    coord_tag: str = ""

    def shift(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.x, self.y = _scale_pt((self.x, self.y), ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        bc_tag = _mech_tag(next(ids), "bracket_charge")
        c_tag = _coord_tag(next(ids), self.coord_tag) if self.coord_tag else ""
        runs = [(self.text, self.face)]
        inner = runs_to_cdxml(
            runs,
            FONT_ID,
            self.fs,
            greek_font_id=GREEK_FONT_ID,
            cjk_font_id=CJK_FONT_ID,
        )
        return [
            f'<t id="{next(ids)}" p="{_fmt(self.x)} {_fmt(self.y)}" Justification="Left" '
            f'WordWrapWidth="{_wrap_width(self.text, self.fs)}" InterpretChemically="no">'
            f"{inner}{bc_tag}{c_tag}</t>"
        ]


@dataclass
class _RichTextSceneItem:
    kind: str  # "rich" | "plain" | "condition" | "curved_label"
    x: float
    y: float
    text: str
    fs: float
    just: str = "Center"
    base_face: int = 0
    tag_value: str | None = None

    def shift(self, dx: float, dy: float) -> None:
        self.x += dx
        self.y += dy

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.x, self.y = _scale_pt((self.x, self.y), ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        if self.kind == "plain":
            if self.tag_value:
                inner = runs_to_cdxml(
                    [(self.text, self.base_face)],
                    FONT_ID,
                    self.fs,
                    greek_font_id=GREEK_FONT_ID,
                    cjk_font_id=CJK_FONT_ID,
                )
                tag = _mech_tag(next(ids), self.tag_value)
                return [
                    f'<t id="{next(ids)}" p="{_fmt(self.x)} {_fmt(self.y)}" Justification="{self.just}" '
                    f'WordWrapWidth="{_wrap_width(self.text, self.fs)}" InterpretChemically="no">'
                    f"{inner}{tag}</t>"
                ]
            return [_text_el(next(ids), self.x, self.y, self.text, self.fs, face=self.base_face, just=self.just)]
        if self.kind == "condition":
            return [_condition_text_el(next(ids), self.x, self.y, self.text, self.fs, just=self.just)]
        if self.kind == "curved_label":
            runs = rich_runs(
                self.text,
                base_face=self.base_face,
                formulas=True,
                italics=True,
                formula_mode="explicit",
            )
            inner = runs_to_cdxml(
                runs,
                FONT_ID,
                self.fs,
                greek_font_id=GREEK_FONT_ID,
                cjk_font_id=CJK_FONT_ID,
            )
            tag = _mech_tag(next(ids), self.tag_value or "curved_arrow_label")
            return [
                f'<t id="{next(ids)}" p="{_fmt(self.x)} {_fmt(self.y)}" Justification="{self.just}" '
                f'WordWrapWidth="{_wrap_width(self.text, self.fs)}" InterpretChemically="no">'
                f"{inner}{tag}</t>"
            ]
        return [
            _rich_text_el(
                next(ids),
                self.x,
                self.y,
                self.text,
                self.fs,
                base_face=self.base_face,
                just=self.just,
                formulas=True,
                italics=True,
                formula_mode="explicit",
            )
        ]


@dataclass
class _StraightArrowSceneItem:
    p0: tuple[float, float]
    p1: tuple[float, float]
    arrow_type: str
    tag_value: str | None = None

    def shift(self, dx: float, dy: float) -> None:
        self.p0 = (self.p0[0] + dx, self.p0[1] + dy)
        self.p1 = (self.p1[0] + dx, self.p1[1] + dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.p0 = _scale_pt(self.p0, ox, oy, scale)
        self.p1 = _scale_pt(self.p1, ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        p0 = self.p0
        p1 = self.p1
        if abs(p1[1] - p0[1]) <= 2.0:
            my = (p0[1] + p1[1]) / 2.0
            p0 = (p0[0], my)
            p1 = (p1[0], my)
        inner_xml = _mech_tag(next(ids), self.tag_value) if self.tag_value else ""
        return build_straight_arrow_xml(
            ids,
            p0,
            p1,
            arrow_type=self.arrow_type,
            preset=preset,
            inner_xml=inner_xml,
        )


@dataclass
class _CurvedArrowSceneItem:
    tail: tuple[float, float]
    head: tuple[float, float]
    center: tuple[float, float]
    radius: float
    start_rad: float
    sweep_rad: float
    bbox: Rect
    electrons: int
    cd_head: str
    tag_value: str

    def shift(self, dx: float, dy: float) -> None:
        self.tail = (self.tail[0] + dx, self.tail[1] + dy)
        self.head = (self.head[0] + dx, self.head[1] + dy)
        self.center = (self.center[0] + dx, self.center[1] + dy)
        self.bbox = self.bbox.moved(dx, dy)

    def scale_around(self, ox: float, oy: float, scale: float) -> None:
        self.tail = _scale_pt(self.tail, ox, oy, scale)
        self.head = _scale_pt(self.head, ox, oy, scale)
        self.center = _scale_pt(self.center, ox, oy, scale)
        self.radius *= scale
        self.bbox = _scale_rect(self.bbox, ox, oy, scale)

    def emit_xml(self, ids, preset: StylePreset) -> list[str]:
        angular_deg = -math.degrees(self.sweep_rad)
        tag = _mech_tag(next(ids), self.tag_value)
        curved_lw = round(0.70 * preset.line_width, 3)
        return [
            build_curved_arrow_xml(
                next(ids),
                self.tail,
                self.head,
                self.center,
                angular_deg,
                preset=preset,
                electrons=self.electrons,
                arrowhead_head=self.cd_head,
                line_width=curved_lw,
                extra_attrs='FillType="None"',
                inner_xml=tag,
            )
        ]
