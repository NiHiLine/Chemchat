"""机理自由能剖面图（DFT ΔG 矢量台阶图）中间表示（EnergyProfileIR 及子模型）。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

from .common import IRValidationError, _parse_bool_flag

VALID_ENERGY_UNITS: tuple[str, ...] = ("kcal/mol", "kJ/mol")
VALID_ENERGY_STATE_KINDS: tuple[str, ...] = ("minimum", "ts")
VALID_ENERGY_LINE_STYLES: tuple[str, ...] = ("solid", "dashed")

_ENERGY_UNIT_ALIASES: dict[str, str] = {
    "": "kcal/mol",
    "kcal": "kcal/mol",
    "kcal/mol": "kcal/mol",
    "kcal/mole": "kcal/mol",
    "kcal mol-1": "kcal/mol",
    "kcal·mol-1": "kcal/mol",
    "kcal mol−1": "kcal/mol",
    "kcal·mol−1": "kcal/mol",
    "kcal·mol⁻¹": "kcal/mol",
    "kcal mol⁻¹": "kcal/mol",
    "千卡": "kcal/mol",
    "千卡/摩尔": "kcal/mol",
    "kj": "kJ/mol",
    "kj/mol": "kJ/mol",
    "kj/mole": "kJ/mol",
    "kj mol-1": "kJ/mol",
    "kj·mol-1": "kJ/mol",
    "kj mol−1": "kJ/mol",
    "kj·mol−1": "kJ/mol",
    "kj·mol⁻¹": "kJ/mol",
    "kj mol⁻¹": "kJ/mol",
    "千焦": "kJ/mol",
    "千焦/摩尔": "kJ/mol",
}

_STATE_KIND_ALIASES: dict[str, str] = {
    "minimum": "minimum",
    "min": "minimum",
    "int": "minimum",
    "intermediate": "minimum",
    "im": "minimum",
    "reactant": "minimum",
    "reactants": "minimum",
    "product": "minimum",
    "products": "minimum",
    "sm": "minimum",
    "start": "minimum",
    "starting_material": "minimum",
    "ground": "minimum",
    "gs": "minimum",
    "well": "minimum",
    "valley": "minimum",
    "complex": "minimum",
    "rc": "minimum",
    "pc": "minimum",
    "极小值": "minimum",
    "中间体": "minimum",
    "反应物": "minimum",
    "产物": "minimum",
    "ts": "ts",
    "transition_state": "ts",
    "transition-state": "ts",
    "transition state": "ts",
    "transition": "ts",
    "saddle": "ts",
    "barrier": "ts",
    "peak": "ts",
    "ddagger": "ts",
    "\u2021": "ts",
    "过渡态": "ts",
}

_TS_LABEL_RE = re.compile(
    r"(?:\u2021|过渡态|transition\s*state|(?<![A-Za-z])TS(?:\d|[-_'\u2021*]|$|\s|[()\[\]/+.,]))",
    re.IGNORECASE,
)
_TS_UPPER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z])TS(?:\d+[A-Za-z']?|[-_][A-Za-z0-9']+|[a-z']?(?![A-Za-z]))"
)
_UNICODE_SIGN_TRANS = str.maketrans({
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\uff0d": "-",
    "\uff0b": "+",
})


def normalize_energy_unit(val: str | None) -> str:
    """规范化自由能单位为 'kcal/mol' 或 'kJ/mol'；非法值抛出 IRValidationError。"""
    if val is None:
        return "kcal/mol"
    if not isinstance(val, str):
        raise IRValidationError(f"能量单位 unit 必须为字符串，收到 {type(val).__name__}")
    key = re.sub(r"\s+", " ", val.strip()).lower()
    if key in _ENERGY_UNIT_ALIASES:
        return _ENERGY_UNIT_ALIASES[key]
    raise IRValidationError(
        f"不支持的能量单位 {val!r}，可选值：{', '.join(VALID_ENERGY_UNITS)}"
    )


def _infer_kind_from_label(label: str) -> str:
    txt = (label or "").strip()
    if not txt:
        return "minimum"
    if "\u2021" in txt or "过渡态" in txt:
        return "ts"
    if re.search(r"transition\s*state", txt, re.IGNORECASE):
        return "ts"
    # 区分真正的 TS 标签（如 TS / TS1 / TS-2 / TS1a / TS'）与基团缩写 OTs / TsOH
    if _TS_UPPER_TOKEN_RE.search(txt):
        return "ts"
    if re.fullmatch(r"ts[-_\s]*\d*[a-z']*", txt, re.IGNORECASE):
        return "ts"
    return "minimum"


def normalize_energy_state_kind(val: str | None, *, label: str = "") -> str:
    """规范化能级态类型为 'minimum' 或 'ts'；'auto'/空串时依据 label 自动判定。"""
    if val is None:
        return _infer_kind_from_label(label)
    if not isinstance(val, str):
        raise IRValidationError(f"能级态 kind 必须为字符串，收到 {type(val).__name__}")
    key = val.strip().lower()
    if key in ("", "auto"):
        return _infer_kind_from_label(label)
    if key in _STATE_KIND_ALIASES:
        return _STATE_KIND_ALIASES[key]
    raise IRValidationError(
        f"不支持的能级态类型 {val!r}，可选值：{', '.join(VALID_ENERGY_STATE_KINDS)} 或 'auto'"
    )


def _parse_finite_float(val: Any, *, field_name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise IRValidationError(f"{field_name} 必须为有限实数，收到 {val!r}")
    if isinstance(val, (int, float)):
        fval = float(val)
    elif isinstance(val, str):
        s = val.strip().translate(_UNICODE_SIGN_TRANS).replace(" ", "")
        if not s:
            raise IRValidationError(f"{field_name} 不能为空")
        try:
            fval = float(s)
        except ValueError as e:
            raise IRValidationError(f"{field_name} 必须为有限实数，收到 {val!r}") from e
    else:
        raise IRValidationError(f"{field_name} 必须为有限实数，收到 {type(val).__name__}")
    if not math.isfinite(fval):
        raise IRValidationError(f"{field_name} 必须为有限实数，不能为 NaN 或 Inf（收到 {val!r}）")
    return 0.0 if fval == 0.0 else fval


def _normalize_line_style(val: str | None) -> str:
    if val is None:
        return "solid"
    if not isinstance(val, str):
        raise IRValidationError(f"line_style 必须为字符串，收到 {type(val).__name__}")
    key = val.strip().lower()
    if key in ("", "solid"):
        return "solid"
    if key in ("dashed", "dash", "dotted"):
        return "dashed"
    raise IRValidationError(
        f"不支持的线型 {val!r}，可选值：{', '.join(VALID_ENERGY_LINE_STYLES)}"
    )


@dataclass
class EnergyStateIR:
    """自由能剖面图中的单个能级态（反应物 / 中间体 / 过渡态 / 产物）。"""

    label: str
    energy: float
    kind: str = "auto"
    sublabel: str = ""
    x: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str):
            self.label = "" if self.label is None else str(self.label)
        self.label = self.label.strip()
        if not self.label:
            raise IRValidationError("能级态 label 不能为空")
        self.energy = _parse_finite_float(self.energy, field_name=f"态 {self.label!r} 的 energy")
        self.kind = normalize_energy_state_kind(self.kind, label=self.label)
        self.sublabel = str(self.sublabel or "").strip()
        if self.x is not None:
            self.x = _parse_finite_float(self.x, field_name=f"态 {self.label!r} 的 x")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "label": self.label,
            "energy": self.energy,
            "kind": self.kind,
        }
        if self.sublabel:
            out["sublabel"] = self.sublabel
        if self.x is not None:
            out["x"] = self.x
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> "EnergyStateIR":
        if isinstance(raw, EnergyStateIR):
            return raw
        if not isinstance(raw, dict):
            raise IRValidationError(f"能级态条目必须为对象，收到 {type(raw).__name__}")
        label = raw.get("label")
        if label is None:
            label = raw.get("name")
        if label is None:
            label = raw.get("id")
        if label is None:
            label = raw.get("title")

        energy = None
        for ek in ("energy", "dg", "dG", "delta_g", "deltaG", "G", "value", "rel_energy"):
            if ek in raw and raw[ek] is not None:
                energy = raw[ek]
                break

        kind = raw.get("kind")
        if kind is None:
            kind = raw.get("type")
        if kind is None:
            kind = raw.get("state_type")
        if kind is None:
            kind = raw.get("role")
        if kind is None:
            kind = "auto"

        sublabel = raw.get("sublabel")
        if sublabel is None:
            sublabel = raw.get("subtitle") or raw.get("note") or ""

        x_val = raw.get("x")
        if x_val is None and "coord" in raw:
            x_val = raw.get("coord")
        if x_val is None and "position" in raw:
            x_val = raw.get("position")

        return cls(
            label="" if label is None else str(label),
            energy=energy,  # type: ignore[arg-type]
            kind=kind,
            sublabel="" if sublabel is None else str(sublabel),
            x=x_val,
        )


@dataclass
class EnergyPathIR:
    """单条自由能反应路径（至少包含 2 个有序能级态）。"""

    name: str = ""
    states: list[EnergyStateIR] = field(default_factory=list)
    color: str = ""
    line_style: str = "solid"

    def __post_init__(self) -> None:
        self.name = str(self.name or "").strip()
        if not isinstance(self.states, (list, tuple)):
            raise IRValidationError("路径 states 必须为数组")
        self.states = [
            st if isinstance(st, EnergyStateIR) else EnergyStateIR.from_dict(st)
            for st in self.states
        ]
        if len(self.states) < 2:
            pname = f"「{self.name}」" if self.name else ""
            raise IRValidationError(
                f"自由能路径{pname}至少需要 2 个能级态，当前仅 {len(self.states)} 个"
            )
        self.color = str(self.color or "").strip()
        self.line_style = _normalize_line_style(self.line_style)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "states": [st.to_dict() for st in self.states],
        }
        if self.name:
            out["name"] = self.name
        if self.color:
            out["color"] = self.color
        if self.line_style != "solid":
            out["line_style"] = self.line_style
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> "EnergyPathIR":
        if isinstance(raw, EnergyPathIR):
            return raw
        if not isinstance(raw, dict):
            raise IRValidationError(f"自由能路径条目必须为对象，收到 {type(raw).__name__}")
        name = raw.get("name")
        if name is None:
            name = raw.get("label") or raw.get("pathway") or raw.get("id") or ""
        raw_states = None
        for sk in ("states", "levels", "steps", "points", "nodes"):
            if raw.get(sk) is not None:
                raw_states = raw[sk]
                break
        if raw_states is None:
            raw_states = []
        return cls(
            name=str(name or "").strip(),
            states=list(raw_states) if isinstance(raw_states, (list, tuple)) else raw_states,  # type: ignore[arg-type]
            color=str(raw.get("color") or "").strip(),
            line_style=raw.get("line_style") or "solid",
        )


@dataclass
class EnergyBarrierIR:
    """显式能垒 ΔG‡ 双箭头标注指定。"""

    from_state: str = ""
    to_state: str = ""
    path_index: int = 0
    label: str = ""

    def __post_init__(self) -> None:
        self.from_state = str(self.from_state or "").strip()
        self.to_state = str(self.to_state or "").strip()
        if isinstance(self.path_index, bool):
            raise IRValidationError("barrier.path_index 必须为非负整数")
        try:
            pidx = int(self.path_index)
        except (TypeError, ValueError) as e:
            raise IRValidationError(f"barrier.path_index 必须为非负整数，收到 {self.path_index!r}") from e
        if pidx < 0:
            raise IRValidationError(f"barrier.path_index 不能为负数：{pidx}")
        self.path_index = pidx
        self.label = str(self.label or "").strip()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "from_state": self.from_state,
            "to_state": self.to_state,
            "path_index": self.path_index,
        }
        if self.label:
            out["label"] = self.label
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> "EnergyBarrierIR":
        if isinstance(raw, EnergyBarrierIR):
            return raw
        if not isinstance(raw, dict):
            raise IRValidationError(f"能垒标注条目必须为对象，收到 {type(raw).__name__}")
        from_s = raw.get("from_state")
        if from_s is None:
            from_s = raw.get("from") or raw.get("start") or raw.get("ref") or ""
        to_s = raw.get("to_state")
        if to_s is None:
            to_s = raw.get("to") or raw.get("ts") or raw.get("end") or raw.get("target") or ""
        pidx = raw.get("path_index")
        if pidx is None:
            pidx = raw.get("path", 0)
        lbl = raw.get("label")
        if lbl is None:
            lbl = raw.get("text") or ""
        return cls(
            from_state=str(from_s or "").strip(),
            to_state=str(to_s or "").strip(),
            path_index=0 if pidx is None else pidx,
            label=str(lbl or "").strip(),
        )


@dataclass
class EnergyProfileIR:
    """机理自由能剖面图顶层 IR（支持单路径与多路径对比）。"""

    paths: list[EnergyPathIR] = field(default_factory=list)
    unit: str = "kcal/mol"
    show_barriers: bool = True
    barriers: list[EnergyBarrierIR] = field(default_factory=list)
    color_paths: bool | None = None
    y_label: str = ""
    x_label: str = ""
    title: str = ""
    style: str = ""
    revision_of: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        self.unit = normalize_energy_unit(self.unit)
        self.show_barriers = _parse_bool_flag(self.show_barriers, default=True)
        if self.color_paths is not None:
            self.color_paths = _parse_bool_flag(self.color_paths, default=False)
        self.y_label = str(self.y_label or "").strip()
        self.x_label = str(self.x_label or "").strip()
        self.title = str(self.title or "").strip()
        self.style = str(self.style or "").strip()
        self.revision_of = str(self.revision_of or "").strip().lstrip("#")
        self.notes = str(self.notes or "").strip()

        if not isinstance(self.paths, (list, tuple)):
            raise IRValidationError("paths 必须为数组")
        self.paths = [
            p if isinstance(p, EnergyPathIR) else EnergyPathIR.from_dict(p)
            for p in self.paths
        ]
        if not self.paths:
            raise IRValidationError("自由能剖面图至少需要 1 条路径（paths 或 states 不能为空）")

        if not isinstance(self.barriers, (list, tuple)):
            raise IRValidationError("barriers 必须为数组")
        self.barriers = [
            b if isinstance(b, EnergyBarrierIR) else EnergyBarrierIR.from_dict(b)
            for b in self.barriers
        ]
        for bi, b in enumerate(self.barriers):
            if b.path_index >= len(self.paths):
                raise IRValidationError(
                    f"barriers[{bi}].path_index={b.path_index} 越界（共 {len(self.paths)} 条路径）"
                )

    @property
    def total_states(self) -> int:
        return sum(len(p.states) for p in self.paths)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "paths": [p.to_dict() for p in self.paths],
            "unit": self.unit,
            "show_barriers": bool(self.show_barriers),
        }
        if self.barriers:
            out["barriers"] = [b.to_dict() for b in self.barriers]
        if self.color_paths is not None:
            out["color_paths"] = bool(self.color_paths)
        if self.y_label:
            out["y_label"] = self.y_label
        if self.x_label:
            out["x_label"] = self.x_label
        if self.title:
            out["title"] = self.title
        if self.style:
            out["style"] = self.style
        if self.revision_of:
            out["revision_of"] = self.revision_of
        if self.notes:
            out["notes"] = self.notes
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> "EnergyProfileIR":
        if isinstance(raw, EnergyProfileIR):
            return raw
        if not isinstance(raw, dict):
            raise IRValidationError(f"自由能剖面图载荷必须为对象，收到 {type(raw).__name__}")

        raw_paths = None
        for pk in ("paths", "pathways", "curves", "series"):
            if raw.get(pk) is not None:
                raw_paths = raw[pk]
                break

        raw_states = None
        for sk in ("states", "levels", "steps", "points"):
            if raw.get(sk) is not None:
                raw_states = raw[sk]
                break

        paths_list: list[Any]
        if raw_paths is not None:
            if isinstance(raw_paths, dict):
                raw_paths = [raw_paths]
            if not isinstance(raw_paths, (list, tuple)):
                raise IRValidationError("paths 必须为数组")
            if raw_paths:
                paths_list = list(raw_paths)
            elif raw_states is not None:
                if not isinstance(raw_states, (list, tuple)):
                    raise IRValidationError("states 必须为数组")
                paths_list = [{"name": str(raw.get("path_name") or "").strip(), "states": list(raw_states)}]
            else:
                paths_list = []
        elif raw_states is not None:
            if not isinstance(raw_states, (list, tuple)):
                raise IRValidationError("states 必须为数组")
            paths_list = [{"name": str(raw.get("path_name") or "").strip(), "states": list(raw_states)}]
        else:
            paths_list = []

        unit = raw.get("unit")
        if unit is None:
            unit = raw.get("units")

        show_barriers = raw.get("show_barriers")
        if show_barriers is None:
            show_barriers = raw.get("barriers_visible", True)

        raw_barriers = raw.get("barriers")
        if raw_barriers is None:
            barriers_list: list[Any] = []
        elif isinstance(raw_barriers, dict):
            barriers_list = [raw_barriers]
        elif isinstance(raw_barriers, (list, tuple)):
            barriers_list = list(raw_barriers)
        else:
            raise IRValidationError("barriers 必须为数组")

        color_paths = raw.get("color_paths")
        if color_paths is None and "colored" in raw:
            color_paths = raw.get("colored")

        y_label = raw.get("y_label")
        if y_label is None:
            y_label = raw.get("ylabel") or raw.get("y_title") or ""
        x_label = raw.get("x_label")
        if x_label is None:
            x_label = raw.get("xlabel") or raw.get("x_title") or ""

        return cls(
            paths=paths_list,
            unit="kcal/mol" if unit is None else unit,
            show_barriers=show_barriers,
            barriers=barriers_list,
            color_paths=color_paths,
            y_label=str(y_label or "").strip(),
            x_label=str(x_label or "").strip(),
            title=str(raw.get("title") or "").strip(),
            style=str(raw.get("style") or "").strip(),
            revision_of=str(raw.get("revision_of") or "").strip(),
            notes=str(raw.get("notes") or "").strip(),
        )


def energy_profile_from_plan(plan: dict | None) -> EnergyProfileIR | None:
    """从 agent 规划输出 plan 中抽取并校验 EnergyProfileIR；非自由能剖面图计划返回 None。"""
    if not isinstance(plan, dict):
        return None
    raw: dict[str, Any] | None = None
    if isinstance(plan.get("draw_energy_profile"), dict):
        raw = dict(plan["draw_energy_profile"])
    elif isinstance(plan.get("energy_profile"), dict):
        raw = dict(plan["energy_profile"])
    elif plan.get("action") == "draw_energy_profile":
        raw = dict(plan)
    else:
        return None

    for k in ("revision_of", "style", "title", "notes"):
        if not raw.get(k) and plan.get(k):
            raw[k] = plan[k]
    return EnergyProfileIR.from_dict(raw)


def validate_energy_profile_topology(ir: EnergyProfileIR) -> list[str]:
    """校验自由能剖面图的化学势能面（PES）拓扑合法性（PES-01/02/03）。

    规则：
      - PES-01：严禁内部相邻极小值直连（仅允许首步 i==0 无垒配位 R→INT1 或末步 i+1==n-1 无垒脱附 INT→P）；
      - PES-02：严禁相邻过渡态直连（两 TS 之间必须有极小值中间体）；
      - PES-03：内部过渡态能量必须严格高于左邻与右邻极小值（局部极大值）。
    """
    errs: list[str] = []
    multi = len(ir.paths) > 1
    for pi, p in enumerate(ir.paths):
        states = p.states
        n = len(states)
        p_tag = f"路径「{p.name}」" if p.name else (f"路径 #{pi + 1}" if multi else "路径")
        for i in range(n - 1):
            a, b = states[i], states[i + 1]
            if a.kind == "minimum" and b.kind == "minimum":
                if i > 0 and (i + 1) < (n - 1):
                    errs.append(
                        f"[PES-01] {p_tag}存在内部相邻极小值直连：{a.label} ({a.energy:g}) → {b.label} ({b.energy:g}) "
                        f"之间缺少过渡态 TS，请核对是否将 TS 与 INT 顺序颠倒并按正确反应坐标重排。"
                    )
            elif a.kind == "ts" and b.kind == "ts":
                errs.append(
                    f"[PES-02] {p_tag}存在相邻过渡态直连：{a.label} → {b.label}，"
                    f"两个过渡态之间必须存在极小值中间体（INT）。"
                )
        for i in range(1, n - 1):
            st = states[i]
            if st.kind == "ts":
                prev_st, next_st = states[i - 1], states[i + 1]
                if not (st.energy > prev_st.energy and st.energy > next_st.energy):
                    errs.append(
                        f"[PES-03] {p_tag}过渡态 {st.label} ({st.energy:g}) 不是局部能量极大值"
                        f"（左邻 {prev_st.label}={prev_st.energy:g}，右邻 {next_st.label}={next_st.energy:g}），"
                        f"过渡态能量必须严格高于左右相邻态。"
                    )
    return errs
