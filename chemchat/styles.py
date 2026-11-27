"""学术期刊与出版级排版风格预设（Style Presets，JSON 配置驱动）。

内置配置位于 `chemchat/presets/styles.json`，并支持通过
`%APPDATA%\\ChemChat\\styles.json`（或环境变量 `CHEMCHAT_STYLES_PATH`）扩展或覆盖。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import pathlib
from typing import Any

from .config import config_path
from .log import get_logger

_LOG = get_logger(__name__)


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


def builtin_styles_path() -> pathlib.Path:
    """内置期刊样式 JSON 配置文件路径。"""
    return pathlib.Path(__file__).resolve().parent / "presets" / "styles.json"


def user_styles_path() -> pathlib.Path:
    """用户自定义扩展期刊样式 JSON 路径。"""
    env = os.environ.get("CHEMCHAT_STYLES_PATH", "").strip()
    if env:
        return pathlib.Path(env)
    return config_path().parent / "styles.json"


def _preset_from_dict(raw: dict[str, Any], key_hint: str = "") -> StylePreset | None:
    if not isinstance(raw, dict):
        return None
    pid = str(raw.get("id") or key_hint or "").strip().lower()
    name = str(raw.get("name") or pid).strip()
    if not pid or not name:
        return None
    aliases_raw = raw.get("aliases") or ()
    aliases = tuple(str(a).strip().lower() for a in aliases_raw if str(a).strip())
    label_sz = float(raw.get("label_size", 10.0))
    caption_sz = float(raw.get("caption_size", label_sz))
    cond_sz = float(raw.get("condition_size", caption_sz))
    return StylePreset(
        id=pid,
        name=name,
        bond_length=float(raw.get("bond_length", 14.4)),
        line_width=float(raw.get("line_width", 0.6)),
        bold_width=float(raw.get("bold_width", 2.0)),
        hash_spacing=float(raw.get("hash_spacing", 2.5)),
        margin_width=float(raw.get("margin_width", 1.6)),
        font_name=str(raw.get("font_name", "Arial")),
        label_size=label_sz,
        caption_size=caption_sz,
        bond_spacing=float(raw.get("bond_spacing", 18.0)),
        condition_size=cond_sz,
        description=str(raw.get("description") or f"{name}（{raw.get('bond_length', 14.4)}pt 键长，{raw.get('font_name', 'Arial')}）"),
        aliases=aliases,
    )


def _read_presets_file(path: pathlib.Path, *, required: bool = False) -> tuple[dict[str, StylePreset], str | None]:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"缺少内置样式配置文件：{path}")
        return {}, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:                                           # noqa: BLE001
        if required:
            raise ValueError(f"内置样式配置解析失败：{e}") from e
        _LOG.debug("跳过无效的用户样式文件 %s: %s", path, e)
        return {}, None

    if not isinstance(data, dict):
        return {}, None

    default_id = str(data.get("default") or "").strip().lower() or None
    raw_presets = data.get("presets")
    out: dict[str, StylePreset] = {}
    if isinstance(raw_presets, list):
        for item in raw_presets:
            preset = _preset_from_dict(item)
            if preset is not None:
                out[preset.id] = preset
    elif isinstance(raw_presets, dict):
        for k, item in raw_presets.items():
            preset = _preset_from_dict(item, key_hint=str(k))
            if preset is not None:
                out[preset.id] = preset
    return out, default_id


def load_style_presets(
    *,
    extra_paths: list[pathlib.Path] | None = None,
    include_user: bool = True,
) -> dict[str, StylePreset]:
    """从内置 JSON 与可选用户扩展 JSON 加载期刊样式预设字典。"""
    merged, _ = _read_presets_file(builtin_styles_path(), required=True)
    paths: list[pathlib.Path] = []
    if include_user:
        paths.append(user_styles_path())
    if extra_paths:
        paths.extend(extra_paths)
    for p in paths:
        extra, _ = _read_presets_file(pathlib.Path(p), required=False)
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
    """重新加载样式配置，原地更新 STYLE_PRESETS / STYLE_CHOICES / DEFAULT_STYLE。"""
    global DEFAULT_STYLE
    loaded = load_style_presets(extra_paths=extra_paths, include_user=include_user)
    STYLE_PRESETS.clear()
    STYLE_PRESETS.update(loaded)
    STYLE_CHOICES[:] = [(s.name, s.description or s.name) for s in STYLE_PRESETS.values()]
    DEFAULT_STYLE = STYLE_PRESETS.get("acs") or next(iter(STYLE_PRESETS.values()))
    return STYLE_PRESETS


reload_styles()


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
