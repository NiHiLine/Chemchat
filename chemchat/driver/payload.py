"""把一个待画单元写成可以插入 ChemDraw 的数据。每个单元（结构 + 名称行）是一个整体：
作为一次插入，ChemDraw 里就是一个组；移动组时名称跟着走（名称是游离对象，单独移动容易错位）。"""
from __future__ import annotations
import re

from ..cdxml import write_cdxml
from ..layout import Layout
from ..placement import Placed
from ..selfcheck import cdxml_to_molblocks


def escape_non_ascii_xml(xml: str) -> str:
    """将非 ASCII 字符转为十进制 XML 字符引用（&#NNN;），避免 ChemDraw COM 无声明头时误判编码生成 '?'。"""
    if xml.isascii():
        return xml
    return "".join(f"&#{ord(ch)};" if ord(ch) > 127 else ch for ch in xml)


def strip_xml_header(xml: str) -> str:
    """ChemDraw 的 Objects.Data('chemical/x-cdxml') 要求以 <CDXML 开头；
    包含 <?xml ...?> 或 <!DOCTYPE ...> 会导致 ChemDraw 静默丢弃插入。
    同时将非 ASCII 字符转义为 7-bit ASCII 字符引用，防止不含 GBK 字符的 Unicode 符号被误判为 '?'。"""
    xml = re.sub(r'<\?xml[^>]+>\s*', '', xml)
    xml = re.sub(r'<!DOCTYPE[^>]+>\s*', '', xml)
    return escape_non_ascii_xml(xml.lstrip())


def unit_cdxml(placed: Placed, font_size: float = 10, native_labels: bool = True, style=None) -> str:
    r = placed.rect
    w, h = max(1.0, r.right + 10), max(1.0, r.bottom + 10)
    layout = Layout(cells=[placed.cell], width=w, height=h, wp=1, hp=1, ox=0.0, oy=0.0,
                    content_w=w, content_h=h, font_size=font_size)
    return strip_xml_header(write_cdxml(layout, native_labels, style=style))


def unit_molfile(cdxml: str) -> str:
    return cdxml_to_molblocks(cdxml)[0]
