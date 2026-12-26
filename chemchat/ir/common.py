"""IR 基础异常、通用常量与跨模块清洗归一化辅助函数。"""
from __future__ import annotations

import re
from typing import Any

class IRValidationError(ValueError):
    """IR 结构或字段校验失败。"""


ARROW_TYPES: tuple[str, ...] = (
    "single",
    "equilibrium",
    "resonance",
    "dashed",
    "retrosynthesis",
    "failed",
)

_ARROW_ALIASES: dict[str, str] = {
    "": "single",
    "single": "single",
    "forward": "single",
    "normal": "single",
    "->": "single",
    "→": "single",
    "equilibrium": "equilibrium",
    "reversible": "equilibrium",
    "<=>": "equilibrium",
    "⇌": "equilibrium",
    "resonance": "resonance",
    "double_headed": "resonance",
    "<->": "resonance",
    "↔": "resonance",
    "dashed": "dashed",
    "dotted": "dashed",
    "-->": "dashed",
    "failed": "failed",
    "no_go": "failed",
    "no-go": "failed",
    "no_reaction": "failed",
    "no reaction": "failed",
    "cross": "failed",
    "retrosynthesis": "retrosynthesis",
    "retro": "retrosynthesis",
    "=>": "retrosynthesis",
    "⇒": "retrosynthesis",
}


def normalize_arrow_type(val: str | None) -> str:
    """规范化箭头类型并校验合法性，未知类型抛出 IRValidationError。"""
    if val is None:
        return "single"
    if not isinstance(val, str):
        raise IRValidationError(f"arrow_type 必须为字符串，收到 {type(val).__name__}")
    key = val.strip().lower()
    if key in _ARROW_ALIASES:
        return _ARROW_ALIASES[key]
    raise IRValidationError(
        f"不支持的箭头类型 {val!r}，可选值：{', '.join(ARROW_TYPES)}"
    )


def normalize_yield(val: Any) -> str:
    """规范化收率文本（如 88 / '88' / '88 %' -> '88%'，保留 '95% (brsm)' 等附加说明）。"""
    if val is None:
        return ""
    if isinstance(val, bool):
        raise IRValidationError("yield 不能为布尔值")
    if isinstance(val, (int, float)):
        num = f"{val:g}"
        return f"{num}%"
    if not isinstance(val, str):
        raise IRValidationError(f"yield 必须为字符串或数字，收到 {type(val).__name__}")
    s = val.strip()
    if not s:
        return ""
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%?", s)
    if m:
        return f"{m.group(1)}%"
    return s


def split_condition_items(val: str | list | tuple | None) -> list[str]:
    """将条件字符串或列表规范化为条目列表，保护 '1,4-dioxane' / 'N,N-DMF' 等定位符逗号。"""
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        out: list[str] = []
        for item in val:
            if item is None:
                continue
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    if not isinstance(val, str):
        raise IRValidationError(f"条件字段必须为字符串或列表，收到 {type(val).__name__}")
    s = val.strip()
    if not s:
        return []
    parts = re.split(r"(?:;\s*|[，；]\s*|,\s+)", s)
    return [p.strip() for p in parts if p and p.strip()]

STYLE_SCOPES: tuple[str, ...] = ("auto", "selection", "all")

def _parse_bool_flag(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "y", "on"):
            return True
        if s in ("false", "0", "no", "n", "off", ""):
            return False
    return bool(val)

def _as_int_map(val: Any, *, field_name: str) -> int:
    if isinstance(val, bool):
        raise IRValidationError(f"{field_name} 必须为整数")
    try:
        num = int(val)
    except (TypeError, ValueError) as e:
        raise IRValidationError(f"{field_name} 必须为整数，收到 {val!r}") from e
    return num
