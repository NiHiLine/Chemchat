"""催化循环常量别名、标签/金属/配体清洗与归一化辅助函数。"""
from __future__ import annotations

import re
from typing import Any

from .common import IRValidationError
from .reaction import SpeciesIR

CYCLE_DIRECTIONS: tuple[str, ...] = ("cw", "ccw")

_CYCLE_DIRECTION_ALIASES: dict[str, str] = {
    "": "cw",
    "cw": "cw",
    "clockwise": "cw",
    "顺时针": "cw",
    "ccw": "ccw",
    "counterclockwise": "ccw",
    "counter-clockwise": "ccw",
    "anticlockwise": "ccw",
    "anti-clockwise": "ccw",
    "逆时针": "ccw",
}

CYCLE_BRANCH_DIRECTIONS: tuple[str, ...] = ("in", "out")

_CYCLE_BRANCH_ALIASES: dict[str, str] = {
    "": "in",
    "in": "in",
    "enter": "in",
    "entering": "in",
    "input": "in",
    "out": "out",
    "exit": "out",
    "leaving": "out",
    "output": "out",
}

OFF_CYCLE_KINDS: tuple[str, ...] = ("resting", "deactivation", "precatalyst", "off_cycle")

_OFF_CYCLE_KIND_ALIASES: dict[str, str] = {
    "": "resting",
    "resting": "resting",
    "resting_state": "resting",
    "resting-state": "resting",
    "resting state": "resting",
    "dormant": "resting",
    "静息态": "resting",
    "deactivation": "deactivation",
    "catalyst_deactivation": "deactivation",
    "catalyst-deactivation": "deactivation",
    "deactivated": "deactivation",
    "dead": "deactivation",
    "失活": "deactivation",
    "催化剂失活": "deactivation",
    "precatalyst": "precatalyst",
    "pre_catalyst": "precatalyst",
    "pre-catalyst": "precatalyst",
    "pre catalyst": "precatalyst",
    "activation": "precatalyst",
    "catalyst_activation": "precatalyst",
    "预催化剂": "precatalyst",
    "活化": "precatalyst",
    "off_cycle": "off_cycle",
    "off-cycle": "off_cycle",
    "offcycle": "off_cycle",
    "side": "off_cycle",
    "branch": "off_cycle",
    "副平衡": "off_cycle",
    "环外": "off_cycle",
}

OFF_CYCLE_SIDES: tuple[str, ...] = ("auto", "top", "bottom", "left", "right", "outer")

_OFF_CYCLE_SIDE_ALIASES: dict[str, str] = {
    "": "auto",
    "auto": "auto",
    "top": "top",
    "up": "top",
    "bottom": "bottom",
    "down": "bottom",
    "left": "left",
    "right": "right",
    "outer": "outer",
    "out": "outer",
}

CYCLE_BRIDGE_KINDS: tuple[str, ...] = ("transfer", "shared_node")
BRIDGE_COUPLING_MODES: tuple[str, ...] = ("auto", "electron_transfer", "group_exchange")

_CYCLE_BRIDGE_KIND_ALIASES: dict[str, tuple[str, str]] = {
    "": ("transfer", ""),
    "transfer": ("transfer", ""),
    "electron_transfer": ("transfer", "SET"),
    "electron-transfer": ("transfer", "SET"),
    "electron transfer": ("transfer", "SET"),
    "et": ("transfer", "SET"),
    "set": ("transfer", "SET"),
    "single_electron_transfer": ("transfer", "SET"),
    "single-electron-transfer": ("transfer", "SET"),
    "single electron transfer": ("transfer", "SET"),
    "group_exchange": ("transfer", "Transmetallation"),
    "group-exchange": ("transfer", "Transmetallation"),
    "group exchange": ("transfer", "Transmetallation"),
    "coupled_arcs": ("transfer", "Transmetallation"),
    "coupled-arcs": ("transfer", "Transmetallation"),
    "coupled arcs": ("transfer", "Transmetallation"),
    "transmetallation": ("transfer", "Transmetallation"),
    "transmetalation": ("transfer", "Transmetallation"),
    "hat": ("transfer", "HAT"),
    "hydrogen_atom_transfer": ("transfer", "HAT"),
    "hydrogen-atom-transfer": ("transfer", "HAT"),
    "ent": ("transfer", "EnT"),
    "energy_transfer": ("transfer", "EnT"),
    "energy-transfer": ("transfer", "EnT"),
    "shared_node": ("shared_node", ""),
    "shared-node": ("shared_node", ""),
    "shared_intermediate": ("shared_node", ""),
    "shared-intermediate": ("shared_node", ""),
    "common_intermediate": ("shared_node", ""),
    "common-intermediate": ("shared_node", ""),
}

_CYCLE_BRIDGE_COUPLING_MAP: dict[str, str] = {
    "electron_transfer": "electron_transfer",
    "electron-transfer": "electron_transfer",
    "electron transfer": "electron_transfer",
    "et": "electron_transfer",
    "set": "electron_transfer",
    "single_electron_transfer": "electron_transfer",
    "single-electron-transfer": "electron_transfer",
    "single electron transfer": "electron_transfer",
    "hat": "electron_transfer",
    "hydrogen_atom_transfer": "electron_transfer",
    "hydrogen-atom-transfer": "electron_transfer",
    "ent": "electron_transfer",
    "energy_transfer": "electron_transfer",
    "energy-transfer": "electron_transfer",
    "group_exchange": "group_exchange",
    "group-exchange": "group_exchange",
    "group exchange": "group_exchange",
    "coupled_arcs": "group_exchange",
    "coupled-arcs": "group_exchange",
    "coupled arcs": "group_exchange",
    "transmetallation": "group_exchange",
    "transmetalation": "group_exchange",
    "shared_node": "group_exchange",
    "shared-node": "group_exchange",
    "shared_intermediate": "group_exchange",
    "shared-intermediate": "group_exchange",
    "common_intermediate": "group_exchange",
    "common-intermediate": "group_exchange",
}

_ET_LABEL_HINT_RE = re.compile(r"(?:\b(?:SET|EnT|HAT)\b|电子转移|单电子|电子|e[-\u2212])", re.IGNORECASE)
_GE_LABEL_HINT_RE = re.compile(r"(?:transmetal|金属转移|转金属|基团交换|group[\s_-]?exchange)", re.IGNORECASE)

_BARE_OX_BRACKET_RE = re.compile(r"\[([A-Z][a-z]?\((?:0|[IVX]{1,4})\))\](?![+-]|\d)")
_COMPOUND_BADGE_RE = re.compile(r"^(?:\d+[A-Za-z]?|[A-Za-z]|[IVX]{1,4})$")
_OUTER_BADGE_UNICODE_TRANS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁺⁻\u2212", "0123456789+--")
_METAL_OX_CORE_RE = re.compile(r"\*?\b([A-Z][a-z]?)\((?:0|[IVX]{1,4})\)\*?")
_CYCLE_STATE_GLOSS_RE = re.compile(
    r"(?:激发态|光激发|基态|还原态|氧化态|催化物种|光催化剂|活性催化剂|中间体|excited|ground|reduced|oxidized|catalyst)",
    re.IGNORECASE,
)


def clean_bare_oxidation_brackets(text: str) -> str:
    """去除裸氧化态外冗余方括号（如 '[Ir(III)] 基态光催化剂' -> 'Ir(III) 基态光催化剂'），保留带配体或电荷的配合物括号（如 '[Ir(ppy)2(dtbbpy)]+'）。"""
    if not text or "[" not in text:
        return text
    return _BARE_OX_BRACKET_RE.sub(r"\1", text)


def outer_label_contains_main(outer_badge: str, main_disp: str) -> bool:
    """判断节点外标是否严格包含主显示文本并附带更完整说明（如 outer='Ni(0)L2 催化物种', main='Ni(0)L2'）。"""
    raw_outer = (outer_badge or "").strip()
    raw_main = (main_disp or "").strip()
    if not raw_outer or not raw_main or _COMPOUND_BADGE_RE.fullmatch(raw_outer):
        return False
    norm_outer = re.sub(r"[\s\[\]]+", "", raw_outer.translate(_OUTER_BADGE_UNICODE_TRANS)).lower()
    norm_main = re.sub(r"[\s\[\]]+", "", raw_main.translate(_OUTER_BADGE_UNICODE_TRANS)).lower()
    if not norm_outer or not norm_main or norm_outer == norm_main:
        return False
    return len(norm_main) >= 2 and norm_main in norm_outer


def is_redundant_cycle_outer_label(outer_badge: str, main_disp: str) -> bool:
    """双向判断节点外标是否与主显示文本冗余重叠（忽略空白、方括号与大小写；保留独立化合物编号如 'A'/'1'/'I'/'II' 与纯氧化态角标）。"""
    raw_outer = (outer_badge or "").strip()
    raw_main = (main_disp or "").strip()
    if not raw_outer or not raw_main:
        return False
    norm_outer = re.sub(r"[\s\[\]]+", "", raw_outer.translate(_OUTER_BADGE_UNICODE_TRANS)).lower()
    norm_main = re.sub(r"[\s\[\]]+", "", raw_main.translate(_OUTER_BADGE_UNICODE_TRANS)).lower()
    if not norm_outer or not norm_main:
        return False
    if norm_outer == norm_main:
        return True
    if _COMPOUND_BADGE_RE.fullmatch(raw_outer):
        return False
    if len(norm_outer) >= 2 and norm_outer in norm_main:
        return True
    if len(norm_main) >= 2 and norm_main in norm_outer:
        return True
    if "*" in norm_outer and "*" in norm_main:
        stripped_outer = norm_outer.replace("*", "")
        stripped_main = norm_main.replace("*", "")
        if (len(stripped_outer) >= 2 and stripped_outer in stripped_main) or (
            len(stripped_main) >= 2 and stripped_main in stripped_outer
        ):
            return True
    # 共享金属氧化态核心 + 激发/基态/催化物种说明（如 outer='激发态 *Ir(III)' 与 main='*[Ir(ppy)2(dtbbpy)]+'）
    m_ox = _METAL_OX_CORE_RE.search(raw_outer)
    if m_ox and _CYCLE_STATE_GLOSS_RE.search(raw_outer):
        metal = m_ox.group(1)
        if re.search(rf"(?:^|[\s*\[\-(]){re.escape(metal)}(?:\(|\[)", raw_main):
            return True
    return False

_CYCLE_META_NOTE_RE = re.compile(
    r"(?:（[^）]*(?:全环统一|中文统一|英文统一|统一标注|统一配体|全图统一|含\s*2D|结构一致|保持一致|语种一致|配体守恒|质量守恒|不要重复|严禁重复)[^）]*）"
    r"|\([^)]*(?:全环统一|中文统一|英文统一|统一标注|统一配体|全图统一|含\s*2D|结构一致|保持一致|语种一致|配体守恒|质量守恒|不要重复|严禁重复)[^)]*\))"
)


def clean_cycle_meta_label(text: str) -> str:
    """剥离催化循环标题/中心标签中误抄入的括号提示词元注释，保留合法化学括号（如 Pd(0)/Pd(II)、[Ir(ppy)2(dtbbpy)]+）。"""
    if not text:
        return ""
    cleaned = _CYCLE_META_NOTE_RE.sub("", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned

_METAL_OR_COMPLEX_RE = re.compile(
    r"(?:\b(?:Pd|Pt|Rh|Ru|Ni|Cu|Fe|Co|Ir|Au|Ag|Mn|Cr|Mo|W|Ti|Zr|Zn|B|Al|Si)\s*\(|"
    r"\[(?:Pd|Pt|Rh|Ru|Ni|Cu|Fe|Co|Ir|Au|Ag|Mn|Cr|Mo|W|Ti|Zr)\b|"
    r"(?:Pd|Pt|Rh|Ru|Ni|Cu|Fe|Co|Ir)(?:0|I|II|III|IV|V|\(0\)|\(I\)|\(II\)|\(III\)|\(IV\)))"
)


def normalize_off_cycle_kind(val: Any) -> str:
    """规范化环外副平衡/失活分支类型。"""
    if val is None:
        return "resting"
    if not isinstance(val, str):
        raise IRValidationError(f"off_cycle kind 必须为字符串，收到 {type(val).__name__}")
    key = val.strip().lower()
    if key in _OFF_CYCLE_KIND_ALIASES:
        return _OFF_CYCLE_KIND_ALIASES[key]
    raise IRValidationError(
        f"不支持的 off_cycle kind {val!r}，可选值：{', '.join(OFF_CYCLE_KINDS)}"
    )


def normalize_off_cycle_side(val: Any) -> str:
    """规范化环外分支方位。"""
    if val is None:
        return "auto"
    if not isinstance(val, str):
        raise IRValidationError(f"off_cycle side 必须为字符串，收到 {type(val).__name__}")
    key = val.strip().lower()
    if key in _OFF_CYCLE_SIDE_ALIASES:
        return _OFF_CYCLE_SIDE_ALIASES[key]
    raise IRValidationError(
        f"不支持的 off_cycle side {val!r}，可选值：{', '.join(OFF_CYCLE_SIDES)}"
    )


def normalize_bridge_kind(val: Any) -> tuple[str, str]:
    """规范化双循环桥接类型，返回 (normalized_kind, auto_label)。"""
    if val is None:
        return "transfer", ""
    if not isinstance(val, str):
        raise IRValidationError(f"bridge kind 必须为字符串，收到 {type(val).__name__}")
    key = val.strip().lower()
    if key in _CYCLE_BRIDGE_KIND_ALIASES:
        return _CYCLE_BRIDGE_KIND_ALIASES[key]
    raise IRValidationError(
        f"不支持的桥接类型 {val!r}，可选值：electron_transfer, group_exchange, transfer, shared_node, set, transmetallation, hat, ent"
    )


def normalize_bridge_coupling_mode(val: Any, *, raw_kind: Any = None, label: str = "") -> str:
    """规范化或推断双循环耦合原语模式（auto / electron_transfer / group_exchange）。"""
    if val is not None:
        if not isinstance(val, str):
            raise IRValidationError(f"bridge coupling_mode 必须为字符串，收到 {type(val).__name__}")
        key = val.strip().lower()
        if key in ("", "auto"):
            mode = "auto"
        elif key in _CYCLE_BRIDGE_COUPLING_MAP:
            return _CYCLE_BRIDGE_COUPLING_MAP[key]
        else:
            raise IRValidationError(
                f"不支持的 bridge coupling_mode {val!r}，可选值：{', '.join(BRIDGE_COUPLING_MODES)}"
            )
    else:
        mode = "auto"

    if mode == "auto" and isinstance(raw_kind, str):
        rk = raw_kind.strip().lower()
        if rk in _CYCLE_BRIDGE_COUPLING_MAP:
            return _CYCLE_BRIDGE_COUPLING_MAP[rk]
    if mode == "auto" and label:
        if _GE_LABEL_HINT_RE.search(label):
            return "group_exchange"
        if _ET_LABEL_HINT_RE.search(label):
            return "electron_transfer"
    return mode


def normalize_cycle_direction(val: Any) -> str:
    """规范化催化循环旋转方向（cw / ccw）。"""
    if val is None:
        return "cw"
    if not isinstance(val, str):
        raise IRValidationError(f"direction 必须为字符串，收到 {type(val).__name__}")
    key = val.strip().lower()
    if key in _CYCLE_DIRECTION_ALIASES:
        return _CYCLE_DIRECTION_ALIASES[key]
    raise IRValidationError(
        f"不支持的循环方向 {val!r}，可选值：{', '.join(CYCLE_DIRECTIONS)}（或 顺时针/逆时针）"
    )


def normalize_branch_direction(val: Any, default: str = "in") -> str:
    """规范化支路进出方向（in / out）。"""
    if val is None:
        return default
    if not isinstance(val, str):
        raise IRValidationError(f"branch direction 必须为字符串，收到 {type(val).__name__}")
    key = val.strip().lower()
    if not key:
        return default
    if key in _CYCLE_BRANCH_ALIASES:
        return _CYCLE_BRANCH_ALIASES[key]
    raise IRValidationError(
        f"不支持的支路方向 {val!r}，可选值：{', '.join(CYCLE_BRANCH_DIRECTIONS)}"
    )


def _species_from_any(raw: Any, *, infer_placeholder: bool = False) -> SpeciesIR:
    if isinstance(raw, SpeciesIR):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise IRValidationError("物种名称不能为空")
        is_ph = bool(infer_placeholder and _METAL_OR_COMPLEX_RE.search(s))
        return SpeciesIR(name=s, placeholder=is_ph)
    if isinstance(raw, dict):
        return SpeciesIR.from_dict(raw)
    raise IRValidationError(f"物种描述必须为字典或字符串，收到 {type(raw).__name__}")

_SET_DUP_REAGENT_TOKENS = frozenset({
    "set",
    "单电子转移",
    "单电子氧化",
    "单电子还原",
    "electron transfer",
    "single electron transfer",
})


def dedupe_cycle_reagents(label: str, reagents: list[str] | tuple[str, ...]) -> list[str]:
    """去除边/桥接 reagents 中与主标签重复的词元（如 label='单电子转移 (SET)' 或 'SET 还原' 时剥离冗余 'SET'）及重复项。"""
    lbl_low = re.sub(r"\s+", " ", (label or "").strip().lower())
    lbl_has_set = bool(
        lbl_low
        and (
            re.search(r"(?<![a-z0-9])set(?![a-z0-9])", lbl_low)
            or "单电子" in lbl_low
            or "electron transfer" in lbl_low
        )
    )
    out: list[str] = []
    seen: set[str] = set()
    for raw in (reagents or ()):
        r = str(raw or "").strip()
        if not r:
            continue
        r_low = re.sub(r"\s+", " ", r.lower())
        if r_low in seen:
            continue
        if lbl_low:
            if r_low == lbl_low:
                continue
            if lbl_has_set and (r_low in _SET_DUP_REAGENT_TOKENS or (r_low in lbl_low and "set" in r_low)):
                continue
        seen.add(r_low)
        out.append(r)
    return out
