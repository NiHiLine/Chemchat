"""学术期刊与出版级排版风格预设（Style Presets）。

支持主流学术出版规范：
  - ACS Document 1996（默认，美国化学会标准）：14.4pt 键长，Arial 字体，0.6pt 线宽；
  - RSC（英国皇家化学会）：18.0pt 键长，Arial 字体，0.7pt 线宽；
  - Wiley（德国应化 Angewandte 等）：15.0pt 键长，Times New Roman 字体；
  - Nature / Science：14.4pt 键长，紧凑精细线条（0.55pt 线宽，9pt 标注）。
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class StylePreset:
    id: str
    name: str
    bond_length: float       # pt
    line_width: float        # pt
    bold_width: float        # pt
    hash_spacing: float      # pt
    margin_width: float      # pt
    font_name: str
    label_size: float        # pt
    caption_size: float      # pt


STYLE_PRESETS: dict[str, StylePreset] = {
    "acs": StylePreset(
        id="acs",
        name="ACS 1996",
        bond_length=14.4,
        line_width=0.6,
        bold_width=2.0,
        hash_spacing=2.5,
        margin_width=1.6,
        font_name="Arial",
        label_size=10.0,
        caption_size=10.0,
    ),
    "rsc": StylePreset(
        id="rsc",
        name="RSC",
        bond_length=18.0,
        line_width=0.7,
        bold_width=2.2,
        hash_spacing=2.8,
        margin_width=1.8,
        font_name="Arial",
        label_size=10.0,
        caption_size=10.0,
    ),
    "wiley": StylePreset(
        id="wiley",
        name="Wiley",
        bond_length=15.0,
        line_width=0.6,
        bold_width=2.0,
        hash_spacing=2.5,
        margin_width=1.6,
        font_name="Times New Roman",
        label_size=10.0,
        caption_size=10.0,
    ),
    "nature": StylePreset(
        id="nature",
        name="Nature",
        bond_length=14.4,
        line_width=0.55,
        bold_width=1.8,
        hash_spacing=2.3,
        margin_width=1.5,
        font_name="Arial",
        label_size=9.0,
        caption_size=9.0,
    ),
}

DEFAULT_STYLE = STYLE_PRESETS["acs"]

STYLE_CHOICES: list[tuple[str, str]] = [
    ("ACS 1996", "ACS 1996（美国化学会标准，14.4pt 键长，Arial）"),
    ("RSC", "RSC（英国皇家化学会，18.0pt 键长，宽松美观）"),
    ("Wiley", "Wiley（德国应化 Angewandte 等，Times 字体）"),
    ("Nature", "Nature（Nature/Science 精细紧凑，0.55pt 线宽）"),
]


def get_style(name_or_id: str | None) -> StylePreset:
    """根据名称或标识获取期刊样式预设，未知时返回默认 ACS 样式。"""
    if not name_or_id:
        return DEFAULT_STYLE
    key = name_or_id.strip().lower()
    for sep in ("（", "("):
        if sep in key:
            key = key.split(sep)[0].strip()
    if key in STYLE_PRESETS:
        return STYLE_PRESETS[key]
    for s in STYLE_PRESETS.values():
        if key in (s.name.lower(), s.id.lower()) or key.startswith(s.name.lower()) or key.startswith(s.id.lower()):
            return s
    return DEFAULT_STYLE
