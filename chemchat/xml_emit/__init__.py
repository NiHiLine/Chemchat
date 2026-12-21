"""Unified CDXML document, fonttable, colortable, and arrow emitters."""
from __future__ import annotations

from .arrows import (
    build_curved_arrow_xml,
    build_reaction_arrow_xml,
    build_straight_arrow_xml,
)
from .doc import (
    CAPTION_FONT_ID,
    CDXML_DOCTYPE,
    CDXML_HEADER,
    CDXML_XML_DECL,
    CJK_FONT_ID,
    CJK_FONT_NAME,
    FONT_ID,
    GREEK_FONT_ID,
    GREEK_FONT_NAME,
    build_cdxml_root_attrs,
    build_colortable_xml,
    build_fonttable_xml,
    caption_font_id_for_preset,
    has_cjk_content,
    wrap_cdxml_document,
)

__all__ = [
    "FONT_ID",
    "GREEK_FONT_ID",
    "CJK_FONT_ID",
    "CAPTION_FONT_ID",
    "GREEK_FONT_NAME",
    "CJK_FONT_NAME",
    "CDXML_XML_DECL",
    "CDXML_DOCTYPE",
    "CDXML_HEADER",
    "has_cjk_content",
    "caption_font_id_for_preset",
    "build_fonttable_xml",
    "build_colortable_xml",
    "build_cdxml_root_attrs",
    "wrap_cdxml_document",
    "build_straight_arrow_xml",
    "build_reaction_arrow_xml",
    "build_curved_arrow_xml",
]
