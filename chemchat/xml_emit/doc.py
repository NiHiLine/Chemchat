"""Unified CDXML document, fonttable, colortable, and root-attribute emitter.

Single source of truth for CDXML XML headers, `<CDXML>` root style attributes,
`<colortable>` (standard_8 / okabe_ito_8 / nature_research_17), and `<fonttable>`
(including automatic CJK font declaration and separate LabelFont/CaptionFont).
"""
from __future__ import annotations

import re
from xml.sax.saxutils import escape

from ..styles import DEFAULT_STYLE, StylePreset, get_color_palette, get_style

FONT_ID = 3          # Primary atom-label & default text font (e.g. Arial)
GREEK_FONT_ID = 4    # Serif Greek font (Georgia for unmistakable curved italic ν in hν)
CJK_FONT_ID = 5      # Sans-serif CJK font (Microsoft YaHei, prevents SimSun fallback)
CAPTION_FONT_ID = 6  # Separate caption font (added ONLY when caption_font != label_font)

GREEK_FONT_NAME = "Georgia"
CJK_FONT_NAME = "Microsoft YaHei"

CDXML_XML_DECL = '<?xml version="1.0" encoding="UTF-8" ?>\n'
CDXML_DOCTYPE = '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
CDXML_HEADER = CDXML_XML_DECL + CDXML_DOCTYPE

_CJK_DETECT_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def _fmt_num(v: float) -> str:
    return f"{float(v):g}"


def _fmt_coord(v: float) -> str:
    return f"{float(v):.2f}"


def _fmt_rgb(v: float) -> str:
    s = f"{float(v):.4f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _resolve_preset(style: str | StylePreset | None) -> StylePreset:
    if isinstance(style, StylePreset):
        return style
    if style is None:
        return DEFAULT_STYLE
    return get_style(style)


def has_cjk_content(xml_or_text: str) -> bool:
    """Return True if the XML fragment contains CJK characters or references CJK_FONT_ID."""
    if not xml_or_text:
        return False
    return (
        f'font="{CJK_FONT_ID}"' in xml_or_text
        or bool(_CJK_DETECT_RE.search(xml_or_text))
    )


def caption_font_id_for_preset(preset: StylePreset) -> int:
    """Return CAPTION_FONT_ID (6) when preset separates caption_font from label_font, else FONT_ID (3)."""
    lf = (preset.label_font or preset.font_name or "Arial").strip().lower()
    cf = (preset.caption_font or preset.font_name or "Arial").strip().lower()
    return CAPTION_FONT_ID if cf != lf else FONT_ID


def build_fonttable_xml(
    preset: StylePreset,
    *,
    include_cjk: bool = False,
    include_greek: bool = True,
) -> str:
    """Build `<fonttable>` XML declaring label font, Greek font, optional CJK font, and optional separate caption font."""
    label_font = preset.label_font or preset.font_name or "Arial"
    caption_font = preset.caption_font or preset.font_name or "Arial"
    parts = [f'<font id="{FONT_ID}" charset="iso-8859-1" name="{escape(label_font)}"/>']
    if include_greek:
        parts.append(f'<font id="{GREEK_FONT_ID}" charset="iso-8859-1" name="{escape(GREEK_FONT_NAME)}"/>')
    if include_cjk:
        parts.append(f'<font id="{CJK_FONT_ID}" charset="gb2312" name="{escape(CJK_FONT_NAME)}"/>')
    if caption_font.strip().lower() != label_font.strip().lower():
        parts.append(f'<font id="{CAPTION_FONT_ID}" charset="iso-8859-1" name="{escape(caption_font)}"/>')
    return "<fonttable>" + "".join(parts) + "</fonttable>"


def build_colortable_xml(
    preset: StylePreset,
    *,
    palette_id: str | None = None,
) -> str:
    """Build `<colortable>` XML from the preset's (or requested) RGB color palette."""
    palette = get_color_palette(palette_id or preset.color_palette_id)
    entries = [
        f'<color r="{_fmt_rgb(c["r"])}" g="{_fmt_rgb(c["g"])}" b="{_fmt_rgb(c["b"])}"/>'
        for c in palette
    ]
    return "<colortable>" + "".join(entries) + "</colortable>"


def build_cdxml_root_attrs(
    preset: StylePreset,
    *,
    bounding_box: str | None = None,
    creation_program: str = "ChemChat",
    print_margins: str | None = None,
) -> dict[str, str]:
    """Build the full dictionary of ChemDraw 23.1.1-calibrated `<CDXML>` root attributes."""
    attrs: dict[str, str] = {"CreationProgram": creation_program}
    if bounding_box:
        attrs["BoundingBox"] = bounding_box
    if print_margins:
        attrs["PrintMargins"] = print_margins

    attrs["BondLength"] = _fmt_num(preset.bond_length)
    attrs["BoldWidth"] = _fmt_num(preset.bold_width)
    attrs["LineWidth"] = _fmt_num(preset.line_width)
    attrs["MarginWidth"] = _fmt_num(preset.margin_width)
    attrs["BondSpacing"] = _fmt_num(preset.bond_spacing)
    attrs["HashSpacing"] = _fmt_num(preset.hash_spacing)
    attrs["ChainAngle"] = _fmt_num(preset.chain_angle)
    attrs["LabelFont"] = str(FONT_ID)
    attrs["LabelSize"] = _fmt_num(preset.label_size)
    attrs["LabelFace"] = str(preset.label_face)
    attrs["CaptionFont"] = str(caption_font_id_for_preset(preset))
    attrs["CaptionSize"] = _fmt_num(preset.caption_size)
    if preset.caption_face:
        attrs["CaptionFace"] = str(preset.caption_face)
    attrs["LabelJustification"] = preset.label_justification or "Auto"
    attrs["CaptionJustification"] = preset.caption_justification or "Left"

    cdxml_extra = preset.cdxml_attrs or {}
    frac_w = cdxml_extra.get("fractional_widths", True)
    interp = cdxml_extra.get("interpret_chemically", True)
    attrs["FractionalWidths"] = "yes" if frac_w else "no"
    attrs["InterpretChemically"] = "yes" if interp else "no"
    if preset.magnification is not None:
        attrs["Magnification"] = str(int(preset.magnification))
    return attrs


def format_root_attrs(attrs: dict[str, str]) -> str:
    return " ".join(f'{k}="{escape(str(v))}"' for k, v in attrs.items())


def wrap_cdxml_document(
    body_xml: str,
    preset: str | StylePreset | None,
    page_w: float,
    page_h: float,
    *,
    width_pages: int = 1,
    height_pages: int = 1,
    drawing_space: str = "poster",
    include_cjk: bool | None = None,
    include_xml_header: bool = True,
    include_colortable: bool = True,
    include_greek: bool = True,
    palette_id: str | None = None,
    page_id: int | str = 1,
    creation_program: str = "ChemChat",
    print_margins: str | None = None,
) -> str:
    """Wrap page body XML into a complete, schema-valid CDXML document.

    Automatically detects CJK characters in `body_xml` when `include_cjk is None`
    so the sans-serif CJK font declaration is never omitted.
    """
    p = _resolve_preset(preset)
    pw_str = _fmt_coord(page_w)
    ph_str = _fmt_coord(page_h)
    bbox_str = f"0 0 {pw_str} {ph_str}"

    cjk_needed = has_cjk_content(body_xml) if include_cjk is None else bool(include_cjk)
    root_attrs = build_cdxml_root_attrs(
        p,
        bounding_box=bbox_str,
        creation_program=creation_program,
        print_margins=print_margins,
    )
    fonttable = build_fonttable_xml(p, include_cjk=cjk_needed, include_greek=include_greek)
    colortable = (build_colortable_xml(p, palette_id=palette_id) + "\n") if include_colortable else ""

    header = CDXML_HEADER if include_xml_header else ""
    ds_attr = f' DrawingSpace="{escape(drawing_space)}"' if drawing_space else ""
    return (
        f"{header}"
        f"<CDXML {format_root_attrs(root_attrs)}>\n"
        f"{colortable}"
        f"{fonttable}\n"
        f'<page id="{page_id}" BoundingBox="{bbox_str}" HeightPages="{int(height_pages)}" '
        f'WidthPages="{int(width_pages)}"{ds_attr}>\n'
        f"{body_xml}\n"
        "</page>\n"
        "</CDXML>\n"
    )
