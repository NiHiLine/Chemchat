"""ChemChat 中间表示（IR）：纯 Python 数据模型与 Schema 校验。

将自然语言规划输出（JSON）与画布排版/渲染逻辑彻底解耦，
确保所有校验与转换均可脱离 LLM 与 ChemDraw 独立单测。
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    "no_go": "dashed",
    "-->": "dashed",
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


@dataclass
class SpeciesIR:
    """反应式中的单个化学实体（底物/中间体/产物/占位符）。"""

    name: str = ""
    smiles: str = ""
    label: str = ""
    sublabel: str = ""
    placeholder: bool = False

    def validate(self) -> None:
        has_id = bool(self.name.strip() or self.smiles.strip())
        if self.placeholder:
            if not (has_id or self.label.strip()):
                raise IRValidationError("placeholder=True 时至少需要 name、label 或 smiles 之一")
            return
        if not has_id:
            raise IRValidationError("化学实体至少需要提供 name 或 smiles")

    @classmethod
    def from_dict(cls, d: dict | str) -> "SpeciesIR":
        if isinstance(d, str):
            return cls(name=d.strip())
        if not isinstance(d, dict):
            raise IRValidationError(f"化学实体必须为字典或字符串，收到 {type(d).__name__}")
        return cls(
            name=str(d.get("name") or "").strip(),
            smiles=str(d.get("smiles") or "").strip(),
            label=str(d.get("label") or "").strip(),
            sublabel=str(d.get("sublabel") or "").strip(),
            placeholder=bool(d.get("placeholder", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.name:
            out["name"] = self.name
        if self.smiles:
            out["smiles"] = self.smiles
        if self.label:
            out["label"] = self.label
        if self.sublabel:
            out["sublabel"] = self.sublabel
        if self.placeholder:
            out["placeholder"] = True
        return out


@dataclass
class ReactionStepIR:
    """反应路线中的单步反应。"""

    reactants: list[SpeciesIR] = field(default_factory=list)
    products: list[SpeciesIR] = field(default_factory=list)
    reagents_above: list[str] = field(default_factory=list)
    conditions_below: list[str] = field(default_factory=list)
    yield_text: str = ""
    arrow_type: str = "single"

    @property
    def yield_pct(self) -> str:
        return self.yield_text

    def validate(self, step_index: int = 0, allow_implicit_reactant: bool = False) -> None:
        self.arrow_type = normalize_arrow_type(self.arrow_type)
        self.yield_text = normalize_yield(self.yield_text)
        if not self.products:
            raise IRValidationError(f"第 {step_index + 1} 步反应缺少产物 (products)")
        if step_index == 0 and not allow_implicit_reactant and not self.reactants:
            raise IRValidationError("第 1 步反应缺少反应物 (reactants)")
        for sp in self.reactants:
            sp.validate()
        for sp in self.products:
            sp.validate()

    @classmethod
    def from_dict(cls, d: dict) -> "ReactionStepIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"反应步骤必须为字典，收到 {type(d).__name__}")
        raw_reactants = d.get("reactants") or []
        raw_products = d.get("products") or []
        if not isinstance(raw_reactants, list) or not isinstance(raw_products, list):
            raise IRValidationError("reactants 与 products 必须为列表")
        raw_above = d.get("reagents_above") if "reagents_above" in d else d.get("reagents")
        raw_below = d.get("conditions_below") if "conditions_below" in d else d.get("conditions")
        raw_yield = d.get("yield")
        if raw_yield is None:
            raw_yield = d.get("yield_pct")
        if raw_yield is None:
            raw_yield = d.get("yield_text")
        return cls(
            reactants=[SpeciesIR.from_dict(x) for x in raw_reactants],
            products=[SpeciesIR.from_dict(x) for x in raw_products],
            reagents_above=split_condition_items(raw_above),
            conditions_below=split_condition_items(raw_below),
            yield_text=normalize_yield(raw_yield),
            arrow_type=normalize_arrow_type(d.get("arrow_type")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "reactants": [r.to_dict() for r in self.reactants],
            "products": [p.to_dict() for p in self.products],
            "reagents_above": list(self.reagents_above),
            "conditions_below": list(self.conditions_below),
            "yield": self.yield_text,
            "arrow_type": self.arrow_type,
        }


@dataclass
class ReactionPathwayIR:
    """完整的单步或多步反应路线中间表示。"""

    steps: list[ReactionStepIR] = field(default_factory=list)
    title: str = ""

    def validate(self) -> None:
        if not self.steps:
            raise IRValidationError("反应路线至少需要包含 1 个反应步骤")
        for idx, step in enumerate(self.steps):
            step.validate(step_index=idx, allow_implicit_reactant=(idx > 0))

    @classmethod
    def from_dict(cls, d: dict) -> "ReactionPathwayIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"ReactionPathwayIR 必须为字典，收到 {type(d).__name__}")
        raw_steps = d.get("steps") if "steps" in d else d.get("reaction_steps")
        if not isinstance(raw_steps, list):
            raise IRValidationError("reaction_steps / steps 必须为列表")
        return cls(
            steps=[ReactionStepIR.from_dict(s) for s in raw_steps],
            title=str(d.get("title") or "").strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"steps": [s.to_dict() for s in self.steps]}
        if self.title:
            out["title"] = self.title
        return out


def legacy_reaction_to_ir(rxn: dict, title: str = "") -> ReactionPathwayIR:
    """将旧版单步 `reaction` 字典转换为 1 步 ReactionPathwayIR。"""
    if not isinstance(rxn, dict):
        raise IRValidationError(f"reaction 必须为字典，收到 {type(rxn).__name__}")
    step = ReactionStepIR.from_dict(rxn)
    return ReactionPathwayIR(steps=[step], title=title.strip())


def pathway_from_plan(plan: dict) -> ReactionPathwayIR | None:
    """从 agent.plan() 输出字典中提取 ReactionPathwayIR（优先 reaction_steps，兼容旧 reaction）。"""
    if not isinstance(plan, dict):
        return None
    title = str(plan.get("title") or "").strip()
    if plan.get("reaction_steps"):
        return ReactionPathwayIR.from_dict({"steps": plan["reaction_steps"], "title": title})
    if plan.get("reaction"):
        return legacy_reaction_to_ir(plan["reaction"], title=title)
    return None


STYLE_SCOPES: tuple[str, ...] = ("auto", "selection", "all")


@dataclass
class StyleFormatIR:
    """期刊样式规范化指令中间表示。"""

    style: str = "ACS 1996"
    scope: str = "auto"
    align: bool = True
    format_formulas: bool = True
    reset_all_text: bool = False

    def validate(self) -> None:
        if not isinstance(self.style, str) or not self.style.strip():
            raise IRValidationError("style 不能为空")
        self.style = self.style.strip()
        if not isinstance(self.scope, str):
            raise IRValidationError(f"scope 必须为字符串，收到 {type(self.scope).__name__}")
        sc = self.scope.strip().lower() or "auto"
        if sc not in STYLE_SCOPES:
            raise IRValidationError(f"不支持的 scope {self.scope!r}，可选值：{', '.join(STYLE_SCOPES)}")
        self.scope = sc

    @classmethod
    def from_dict(cls, d: dict) -> "StyleFormatIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"StyleFormatIR 必须为字典，收到 {type(d).__name__}")
        raw_style = d.get("style")
        if raw_style is None:
            raw_style = ""
        ir = cls(
            style=str(raw_style).strip(),
            scope=str(d.get("scope") or "auto").strip().lower(),
            align=bool(d.get("align", True)),
            format_formulas=bool(d.get("format_formulas", True)),
            reset_all_text=bool(d.get("reset_all_text", False)),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        return {
            "style": self.style,
            "scope": self.scope,
            "align": self.align,
            "format_formulas": self.format_formulas,
            "reset_all_text": self.reset_all_text,
        }


def style_format_from_plan(plan: dict) -> StyleFormatIR | None:
    """从 agent.plan() 输出字典中提取 StyleFormatIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("format_style"), dict):
        return StyleFormatIR.from_dict(plan["format_style"])
    if plan.get("action") == "format_style":
        return StyleFormatIR.from_dict(plan)
    return None
