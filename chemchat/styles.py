"""学术期刊与出版级排版风格预设（Style Presets，JSON Schema v2.0 配置驱动）。

内置配置位于 `chemchat/presets/styles.json`，并支持通过
`%APPDATA%\\ChemChat\\styles.json`（或环境变量 `CHEMCHAT_STYLES_PATH`）扩展或覆盖。
完全兼容仅含旧版 10 个扁平字段的用户自定义 `styles.json`。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import pathlib
from typing import Any

from .config import config_path
from .log import get_logger

_LOG = get_logger(__name__)

_FALLBACK_STANDARD_8: list[dict[str, float]] = [
    {"r": 1.0, "g": 1.0, "b": 1.0},
    {"r": 0.0, "g": 0.0, "b": 0.0},
    {"r": 1.0, "g": 0.0, "b": 0.0},
    {"r": 1.0, "g": 1.0, "b": 0.0},
    {"r": 0.0, "g": 1.0, "b": 0.0},
    {"r": 0.0, "g": 1.0, "b": 1.0},
    {"r": 0.0, "g": 0.0, "b": 1.0},
    {"r": 1.0, "g": 0.0, "b": 1.0},
]

_FALLBACK_GEOMETRY_RATIOS: dict[str, float] = {
    "reaction_arrow_min_len_bl": 3.5,
    "reaction_arrow_default_len_bl": 5.0,
    "reaction_arrow_head_size": 1000.0,
    "reaction_arrow_head_width": 250.0,
    "reaction_arrow_gap_bl": 1.25,
    "reaction_arrow_min_gap_bl": 0.65,
    "equilibrium_shaft_half_offset_bl": 0.153,
    "retrosynthesis_shaft_spacing": 300.0,
    "plus_gap_bl": 0.97,
    "plus_baseline_factor_fs": 0.36,
    "arrow_text_shaft_pad_bl": 0.35,
    "ts_bracket_pad_x_bl": 0.56,
    "ts_bracket_pad_y_bl": 0.38,
    "res_bracket_pad_x_bl": 0.49,
    "res_bracket_pad_y_bl": 0.25,
    "bracket_mark_dx_bl": 0.20,
    "bracket_charge_dx_after_ts_bl": 0.65,
    "partial_bond_min_visible_bl": 0.76,
    "partial_bond_label_pad_bl": 0.21,
    "curved_arrow_head_size": 650.0,
    "curved_arrow_head_width": 200.0,
    "curved_arrow_tail_pad_bl": 0.14,
    "curved_arrow_head_pad_bl": 0.17,
    "curved_arrow_bond_off_bl": 0.19,
    "curved_arrow_sagitta_min": 0.22,
    "curved_arrow_sagitta_default": 0.30,
    "curved_arrow_sagitta_max": 0.45,
    "cycle_min_radius_bl": 6.25,
    "cycle_arc_gap_bl": 3.05,
    "cycle_min_arc_len_bl": 2.22,
    "cycle_exo_radius_ratio": 0.30,
    "scope_gap_x_bl": 2.10,
    "scope_gap_y_bl": 1.80,
    "struct_annotation_min_dist_bl": 0.50,
    "struct_annotation_max_dist_bl": 2.00,
}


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
    bond_spacing: float = 18.0   # % of bond length
    condition_size: float = 10.0 # pt
    description: str = ""
    aliases: tuple[str, ...] = ()
    # Schema v2.0 typed fields (all default safely for legacy constructors & JSON)
    label_font: str = ""
    caption_font: str = ""
    chain_angle: float = 120.0
    label_face: int = 96
    caption_face: int = 0
    label_justification: str = "Auto"
    caption_justification: str = "Left"
    magnification: int | None = None
    color_palette_id: str = "standard_8"
    cdxml_attrs: dict[str, Any] = field(default_factory=dict)
    publisher_constraints: dict[str, Any] = field(default_factory=dict)
    geometry_ratios: dict[str, float] = field(default_factory=dict)
    aesthetic_defaults: dict[str, Any] = field(default_factory=dict)
    source_cds: str = ""

    def __post_init__(self) -> None:
        if not self.label_font:
            object.__setattr__(self, "label_font", self.font_name)
        if not self.caption_font:
            object.__setattr__(self, "caption_font", self.font_name)
        if not self.geometry_ratios:
            object.__setattr__(self, "geometry_ratios", dict(_FALLBACK_GEOMETRY_RATIOS))

    def ratio(self, key: str, default: float = 0.0) -> float:
        """读取指定几何无量纲比例系数（优先取预设覆写，回退至全局默认值与 default）。"""
        val = self.geometry_ratios.get(key)
        if val is None:
            val = DEFAULT_GEOMETRY_RATIOS.get(key)
        if val is None:
            return float(default)
        try:
            return float(val)
        except (TypeError, ValueError):
            return float(default)

    def aesthetic_default(self, key: str, default: Any = None) -> Any:
        """读取指定审美默认值（优先预设级覆写，其次全局 AESTHETIC_DEFAULTS，最后 default）。"""
        if key in self.aesthetic_defaults:
            return self.aesthetic_defaults[key]
        if key in AESTHETIC_DEFAULTS:
            return AESTHETIC_DEFAULTS[key]
        return default

    def get_color_palette(self) -> list[dict[str, float]]:
        """返回该预设关联的 RGB 调色板列表副本。"""
        return get_color_palette(self.color_palette_id)


def builtin_styles_path() -> pathlib.Path:
    """内置期刊样式 JSON 配置文件路径。"""
    return pathlib.Path(__file__).resolve().parent / "presets" / "styles.json"


def user_styles_path() -> pathlib.Path:
    """用户自定义扩展期刊样式 JSON 路径。"""
    env = os.environ.get("CHEMCHAT_STYLES_PATH", "").strip()
    if env:
        return pathlib.Path(env)
    return config_path().parent / "styles.json"


def _parse_ratios(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in raw.items():
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def _parse_palettes(raw: Any) -> dict[str, list[dict[str, float]]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, list[dict[str, float]]] = {}
    for pid, entries in raw.items():
        if not isinstance(entries, list):
            continue
        cleaned: list[dict[str, float]] = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            try:
                cleaned.append({
                    "r": float(item.get("r", 0.0)),
                    "g": float(item.get("g", 0.0)),
                    "b": float(item.get("b", 0.0)),
                })
            except (TypeError, ValueError):
                continue
        if cleaned:
            out[str(pid).strip()] = cleaned
    return out


def _preset_from_dict(
    raw: dict[str, Any],
    key_hint: str = "",
    *,
    base_geometry_ratios: dict[str, float] | None = None,
    base_aesthetic_defaults: dict[str, Any] | None = None,
) -> StylePreset | None:
    if not isinstance(raw, dict):
        return None
    pid = str(raw.get("id") or key_hint or "").strip().lower()
    name = str(raw.get("name") or pid).strip()
    if not pid or not name:
        return None
    aliases_raw = raw.get("aliases") or ()
    aliases = tuple(str(a).strip().lower() for a in aliases_raw if str(a).strip())
    font_name = str(raw.get("font_name", "Arial"))
    label_sz = float(raw.get("label_size", 10.0))
    caption_sz = float(raw.get("caption_size", label_sz))
    cond_sz = float(raw.get("condition_size", caption_sz))

    raw_cdxml = raw.get("cdxml_attrs")
    cdxml_attrs: dict[str, Any] = dict(raw_cdxml) if isinstance(raw_cdxml, dict) else {}
    label_font = str(cdxml_attrs.get("label_font") or raw.get("label_font") or font_name)
    caption_font = str(cdxml_attrs.get("caption_font") or raw.get("caption_font") or font_name)
    chain_angle = float(cdxml_attrs.get("chain_angle", raw.get("chain_angle", 120.0)))
    label_face = int(cdxml_attrs.get("label_face", raw.get("label_face", 96)))
    caption_face = int(cdxml_attrs.get("caption_face", raw.get("caption_face", 0)))
    label_just = str(cdxml_attrs.get("label_justification") or raw.get("label_justification") or "Auto")
    caption_just = str(cdxml_attrs.get("caption_justification") or raw.get("caption_justification") or "Left")

    raw_mag = cdxml_attrs.get("magnification", raw.get("magnification", None))
    magnification = int(raw_mag) if raw_mag is not None else None
    color_palette_id = str(
        cdxml_attrs.get("color_palette_id") or raw.get("color_palette_id") or "standard_8"
    )

    raw_pub = raw.get("publisher_constraints")
    publisher_constraints: dict[str, Any] = dict(raw_pub) if isinstance(raw_pub, dict) else {}

    merged_ratios = dict(_FALLBACK_GEOMETRY_RATIOS)
    if base_geometry_ratios:
        merged_ratios.update(base_geometry_ratios)
    merged_ratios.update(_parse_ratios(raw.get("geometry_ratios")))

    merged_aesthetics: dict[str, Any] = dict(base_aesthetic_defaults or {})
    raw_aes = raw.get("aesthetic_defaults")
    if isinstance(raw_aes, dict):
        merged_aesthetics.update(raw_aes)

    return StylePreset(
        id=pid,
        name=name,
        bond_length=float(raw.get("bond_length", 14.4)),
        line_width=float(raw.get("line_width", 0.6)),
        bold_width=float(raw.get("bold_width", 2.0)),
        hash_spacing=float(raw.get("hash_spacing", 2.5)),
        margin_width=float(raw.get("margin_width", 1.6)),
        font_name=font_name,
        label_size=label_sz,
        caption_size=caption_sz,
        bond_spacing=float(raw.get("bond_spacing", 18.0)),
        condition_size=cond_sz,
        description=str(
            raw.get("description")
            or f"{name}（{raw.get('bond_length', 14.4)}pt 键长，{font_name}）"
        ),
        aliases=aliases,
        label_font=label_font,
        caption_font=caption_font,
        chain_angle=chain_angle,
        label_face=label_face,
        caption_face=caption_face,
        label_justification=label_just,
        caption_justification=caption_just,
        magnification=magnification,
        color_palette_id=color_palette_id,
        cdxml_attrs=cdxml_attrs,
        publisher_constraints=publisher_constraints,
        geometry_ratios=merged_ratios,
        aesthetic_defaults=merged_aesthetics,
        source_cds=str(raw.get("source_cds") or ""),
    )


def _read_styles_bundle(
    path: pathlib.Path,
    *,
    required: bool = False,
    base_ratios: dict[str, float] | None = None,
) -> tuple[dict[str, StylePreset], str | None, dict[str, float], dict[str, list[dict[str, float]]], dict[str, Any]]:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"缺少内置样式配置文件：{path}")
        return {}, None, {}, {}, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        if required:
            raise ValueError(f"内置样式配置解析失败：{e}") from e
        _LOG.debug("跳过无效的用户样式文件 %s: %s", path, e)
        return {}, None, {}, {}, {}

    if not isinstance(data, dict):
        return {}, None, {}, {}, {}

    default_id = str(data.get("default") or "").strip().lower() or None
    file_ratios = _parse_ratios(data.get("default_geometry_ratios"))
    eff_ratios = dict(base_ratios or _FALLBACK_GEOMETRY_RATIOS)
    eff_ratios.update(file_ratios)
    palettes = _parse_palettes(data.get("color_palettes"))
    aesthetics = dict(data.get("aesthetic_defaults")) if isinstance(data.get("aesthetic_defaults"), dict) else {}

    raw_presets = data.get("presets")
    out: dict[str, StylePreset] = {}
    if isinstance(raw_presets, list):
        for item in raw_presets:
            preset = _preset_from_dict(
                item,
                base_geometry_ratios=eff_ratios,
                base_aesthetic_defaults=aesthetics,
            )
            if preset is not None:
                out[preset.id] = preset
    elif isinstance(raw_presets, dict):
        for k, item in raw_presets.items():
            preset = _preset_from_dict(
                item,
                key_hint=str(k),
                base_geometry_ratios=eff_ratios,
                base_aesthetic_defaults=aesthetics,
            )
            if preset is not None:
                out[preset.id] = preset
    return out, default_id, file_ratios, palettes, aesthetics


def _read_presets_file(path: pathlib.Path, *, required: bool = False) -> tuple[dict[str, StylePreset], str | None]:
    out, default_id, _, _, _ = _read_styles_bundle(path, required=required)
    return out, default_id


DEFAULT_GEOMETRY_RATIOS: dict[str, float] = dict(_FALLBACK_GEOMETRY_RATIOS)
COLOR_PALETTES: dict[str, list[dict[str, float]]] = {"standard_8": [dict(c) for c in _FALLBACK_STANDARD_8]}
AESTHETIC_DEFAULTS: dict[str, Any] = {
    "charge_style": "superscript",
    "suppress_internal_title": True,
    "hnu_font": "Times New Roman",
    "prefer_single_col_for_compact": True,
}


def load_style_presets(
    *,
    extra_paths: list[pathlib.Path] | None = None,
    include_user: bool = True,
) -> dict[str, StylePreset]:
    """从内置 JSON 与可选用户扩展 JSON 加载期刊样式预设字典。"""
    merged, _, base_ratios, _, _ = _read_styles_bundle(builtin_styles_path(), required=True)
    eff_ratios = dict(_FALLBACK_GEOMETRY_RATIOS)
    eff_ratios.update(base_ratios)

    paths: list[pathlib.Path] = []
    if include_user:
        paths.append(user_styles_path())
    if extra_paths:
        paths.extend(extra_paths)
    for p in paths:
        extra, _, extra_ratios, _, _ = _read_styles_bundle(
            pathlib.Path(p), required=False, base_ratios=eff_ratios
        )
        eff_ratios.update(extra_ratios)
        merged.update(extra)
    return merged


STYLE_PRESETS: dict[str, StylePreset] = {}
STYLE_CHOICES: list[tuple[str, str]] = []
DEFAULT_STYLE: StylePreset


def reload_styles(
    *,
    extra_paths: list[pathlib.Path] | None = None,
    include_user: bool = True,
) -> dict[str, StylePreset]:
    """重新加载样式配置，原地更新 STYLE_PRESETS / STYLE_CHOICES / DEFAULT_STYLE 及全局调色板/比例表。"""
    global DEFAULT_STYLE
    merged, default_id, base_ratios, base_palettes, base_aesthetics = _read_styles_bundle(
        builtin_styles_path(), required=True
    )
    eff_ratios = dict(_FALLBACK_GEOMETRY_RATIOS)
    eff_ratios.update(base_ratios)
    eff_palettes: dict[str, list[dict[str, float]]] = {
        "standard_8": [dict(c) for c in _FALLBACK_STANDARD_8]
    }
    eff_palettes.update(base_palettes)
    eff_aesthetics = dict(AESTHETIC_DEFAULTS)
    eff_aesthetics.update(base_aesthetics)

    paths: list[pathlib.Path] = []
    if include_user:
        paths.append(user_styles_path())
    if extra_paths:
        paths.extend(extra_paths)
    for p in paths:
        extra, extra_default, extra_ratios, extra_palettes, extra_aesthetics = _read_styles_bundle(
            pathlib.Path(p), required=False, base_ratios=eff_ratios
        )
        eff_ratios.update(extra_ratios)
        eff_palettes.update(extra_palettes)
        eff_aesthetics.update(extra_aesthetics)
        merged.update(extra)
        if extra_default and extra_default in merged:
            default_id = extra_default

    DEFAULT_GEOMETRY_RATIOS.clear()
    DEFAULT_GEOMETRY_RATIOS.update(eff_ratios)
    COLOR_PALETTES.clear()
    COLOR_PALETTES.update(eff_palettes)
    AESTHETIC_DEFAULTS.clear()
    AESTHETIC_DEFAULTS.update(eff_aesthetics)

    STYLE_PRESETS.clear()
    STYLE_PRESETS.update(merged)
    STYLE_CHOICES[:] = [(s.name, s.description or s.name) for s in STYLE_PRESETS.values()]
    DEFAULT_STYLE = (
        STYLE_PRESETS.get(default_id or "acs")
        or STYLE_PRESETS.get("acs")
        or next(iter(STYLE_PRESETS.values()))
    )
    return STYLE_PRESETS


reload_styles()


def get_color_palette(palette_id: str | None = None) -> list[dict[str, float]]:
    """按 ID 获取 RGB 调色板列表（未命中时回退至 standard_8）。"""
    key = (palette_id or "standard_8").strip()
    pal = COLOR_PALETTES.get(key) or COLOR_PALETTES.get("standard_8") or _FALLBACK_STANDARD_8
    return [dict(c) for c in pal]


def default_style() -> StylePreset:
    """返回当前默认期刊样式预设（ACS 1996）。"""
    return DEFAULT_STYLE


def _clean_style_key(name_or_id: str) -> str:
    key = name_or_id.strip().lower()
    for sep in ("（", "("):
        if sep in key:
            key = key.split(sep)[0].strip()
    return key


def resolve_style(
    name_or_id: str | None,
    *,
    presets: dict[str, StylePreset] | None = None,
) -> StylePreset | None:
    """严格解析期刊样式名称或别名；未知名称返回 None。"""
    if not name_or_id or not str(name_or_id).strip():
        return None
    pool = presets if presets is not None else STYLE_PRESETS
    raw_key = str(name_or_id).strip().lower()

    # 1. 优先全串精确匹配（保证 "RSC (2 Column)" 不会被括号剥离误命中 "RSC (1 Column)"）
    if raw_key in pool:
        return pool[raw_key]
    for s in pool.values():
        if raw_key == s.name.lower() or raw_key in s.aliases:
            return s
    # 处理仅剥离全角中文注释括号后的精确匹配（如 "RSC (2 Column)（双栏）"）
    if "（" in raw_key:
        no_zh = raw_key.split("（")[0].strip()
        if no_zh in pool:
            return pool[no_zh]
        for s in pool.values():
            if no_zh == s.name.lower() or no_zh in s.aliases:
                return s

    # 2. 兼容旧调用方传入的带括号说明文本（如 "ACS 1996 (美国化学会)"）
    key = _clean_style_key(str(name_or_id))
    if not key:
        return None
    if key in pool:
        return pool[key]
    for s in pool.values():
        if key == s.name.lower() or key in s.aliases:
            return s
    prefix_matches = [
        s for s in pool.values()
        if key.startswith(s.name.lower()) or key.startswith(s.id.lower())
    ]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    return None


def get_style(name_or_id: str | None) -> StylePreset:
    """根据名称或标识获取期刊样式预设，未知或为空时返回默认 ACS 样式。"""
    return resolve_style(name_or_id) or DEFAULT_STYLE


def list_styles() -> list[StylePreset]:
    """返回当前已加载的全部期刊样式预设。"""
    return list(STYLE_PRESETS.values())


def supported_style_names() -> list[str]:
    """返回当前支持的期刊样式显示名称列表。"""
    return [s.name for s in STYLE_PRESETS.values()]
