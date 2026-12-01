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


SCOPE_COMBINATIONS: tuple[str, ...] = ("zip", "product")
SCOPE_ON_INVALID: tuple[str, ...] = ("skip", "abort")
_SCOPE_LABEL_RE = re.compile(r"^(?:.*[A-Za-z]+|.*\d+)$")


@dataclass
class SubstrateScopeIR:
    """底物拓展表批量生成中间表示。"""

    core_smiles: str = ""
    use_selection: bool = True
    substituents: list[str] | dict[str, list[str]] = field(default_factory=list)
    replace_group: str = ""
    combination: str | None = None
    columns: int | None = None
    label_start: str = "3a"
    yield_placeholder: str = "XX% yield"
    yields: list[str] = field(default_factory=list)
    show_substituent: bool | None = None
    show_ee: bool = False
    on_invalid: str = "skip"
    title: str = ""
    style: str = ""

    def validate(self) -> None:
        if not isinstance(self.core_smiles, str):
            raise IRValidationError(f"core_smiles 必须为字符串，收到 {type(self.core_smiles).__name__}")
        self.core_smiles = self.core_smiles.strip()
        self.use_selection = bool(self.use_selection)
        if not isinstance(self.replace_group, str):
            raise IRValidationError("replace_group 必须为字符串")
        self.replace_group = self.replace_group.strip()

        if isinstance(self.substituents, list):
            cleaned = [str(x).strip() for x in self.substituents if isinstance(x, str) and x.strip()]
            if not cleaned or len(cleaned) != len(self.substituents):
                raise IRValidationError("substituents 列表不能为空且每项须为非空字符串")
            self.substituents = cleaned
        elif isinstance(self.substituents, dict):
            if not self.substituents:
                raise IRValidationError("substituents 字典不能为空")
            cleaned_dict: dict[str, list[str]] = {}
            for k, v in self.substituents.items():
                if not isinstance(k, str) or not k.strip():
                    raise IRValidationError("substituents 字典键必须为非空位点名")
                if not isinstance(v, list) or not v:
                    raise IRValidationError(f"位点 {k!r} 的取代基列表不能为空")
                vals = [str(x).strip() for x in v if isinstance(x, str) and x.strip()]
                if len(vals) != len(v):
                    raise IRValidationError(f"位点 {k!r} 包含空取代基")
                cleaned_dict[k.strip()] = vals
            self.substituents = cleaned_dict
        else:
            raise IRValidationError(f"substituents 必须为列表或字典，收到 {type(self.substituents).__name__}")

        if self.combination is not None:
            if not isinstance(self.combination, str):
                raise IRValidationError(f"combination 必须为字符串或 None，收到 {type(self.combination).__name__}")
            comb = self.combination.strip().lower()
            if not comb:
                self.combination = None
            elif comb not in SCOPE_COMBINATIONS:
                raise IRValidationError(f"不支持的 combination {self.combination!r}，可选值：{', '.join(SCOPE_COMBINATIONS)}")
            else:
                self.combination = comb

        if self.columns is not None:
            if isinstance(self.columns, bool) or not isinstance(self.columns, int) or self.columns < 1:
                raise IRValidationError(f"columns 必须为正整数，收到 {self.columns!r}")

        if not isinstance(self.label_start, str) or not self.label_start.strip():
            raise IRValidationError("label_start 不能为空")
        self.label_start = self.label_start.strip()
        if not _SCOPE_LABEL_RE.match(self.label_start):
            raise IRValidationError(f"不支持的编号起始格式 {self.label_start!r}（示例：3a, 1, S1）")

        if not isinstance(self.yield_placeholder, str):
            raise IRValidationError("yield_placeholder 必须为字符串")
        self.yield_placeholder = self.yield_placeholder.strip()
        if not isinstance(self.yields, list):
            raise IRValidationError("yields 必须为列表")
        self.yields = [str(x).strip() for x in self.yields if str(x).strip()]
        if self.show_substituent is not None:
            self.show_substituent = bool(self.show_substituent)
        self.show_ee = bool(self.show_ee)

        if not isinstance(self.on_invalid, str):
            raise IRValidationError("on_invalid 必须为字符串")
        oi = self.on_invalid.strip().lower() or "skip"
        if oi not in SCOPE_ON_INVALID:
            raise IRValidationError(f"不支持的 on_invalid {self.on_invalid!r}，可选值：{', '.join(SCOPE_ON_INVALID)}")
        self.on_invalid = oi

        self.title = str(self.title or "").strip()
        self.style = str(self.style or "").strip()

    @classmethod
    def from_dict(cls, d: dict) -> "SubstrateScopeIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"SubstrateScopeIR 必须为字典，收到 {type(d).__name__}")
        raw_cols = d.get("columns")
        if raw_cols is not None and not isinstance(raw_cols, (int, bool)):
            try:
                raw_cols = int(raw_cols)
            except (TypeError, ValueError) as e:
                raise IRValidationError(f"columns 必须为正整数，收到 {d.get('columns')!r}") from e
        yp = d.get("yield_placeholder")
        raw_yields = d.get("yields")
        raw_show_sub = d.get("show_substituent")
        ir = cls(
            core_smiles=str(d.get("core_smiles") or ""),
            use_selection=bool(d.get("use_selection", True)),
            substituents=d.get("substituents") if d.get("substituents") is not None else [],
            replace_group=str(d.get("replace_group") or ""),
            combination=d.get("combination"),
            columns=raw_cols,
            label_start=str(d.get("label_start") or "3a"),
            yield_placeholder="XX% yield" if yp is None else str(yp),
            yields=list(raw_yields) if isinstance(raw_yields, list) else [],
            show_substituent=None if raw_show_sub is None else bool(raw_show_sub),
            show_ee=bool(d.get("show_ee", False)),
            on_invalid=str(d.get("on_invalid") or "skip"),
            title=str(d.get("title") or ""),
            style=str(d.get("style") or ""),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_smiles": self.core_smiles,
            "use_selection": self.use_selection,
            "substituents": self.substituents,
            "replace_group": self.replace_group,
            "combination": self.combination,
            "columns": self.columns,
            "label_start": self.label_start,
            "yield_placeholder": self.yield_placeholder,
            "yields": list(self.yields),
            "show_substituent": self.show_substituent,
            "show_ee": self.show_ee,
            "on_invalid": self.on_invalid,
            "title": self.title,
            "style": self.style,
        }


def scope_from_plan(plan: dict) -> SubstrateScopeIR | None:
    """从 agent.plan() 输出字典中提取 SubstrateScopeIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("generate_scope"), dict):
        return SubstrateScopeIR.from_dict(plan["generate_scope"])
    if plan.get("action") == "generate_scope":
        return SubstrateScopeIR.from_dict(plan)
    return None


LINT_RULES: tuple[str, ...] = ("valence", "topology", "label", "overlap")


@dataclass
class LinterIR:
    """化学合理性自检与一键修复指令中间表示。"""

    scope: str = "auto"
    fix: bool = False
    rules: list[str] = field(default_factory=lambda: list(LINT_RULES))
    close_tol: float = 3.5

    def validate(self) -> None:
        if not isinstance(self.scope, str):
            raise IRValidationError(f"scope 必须为字符串，收到 {type(self.scope).__name__}")
        sc = self.scope.strip().lower() or "auto"
        if sc not in STYLE_SCOPES:
            raise IRValidationError(f"不支持的 scope {self.scope!r}，可选值：{', '.join(STYLE_SCOPES)}")
        self.scope = sc

        self.fix = bool(self.fix)

        if not isinstance(self.rules, (list, tuple)):
            raise IRValidationError(f"rules 必须为列表，收到 {type(self.rules).__name__}")
        norm_rules: list[str] = []
        seen: set[str] = set()
        for r in self.rules:
            if not isinstance(r, str) or not r.strip():
                raise IRValidationError(f"规则名必须为非空字符串，收到 {r!r}")
            rl = r.strip().lower()
            if rl not in LINT_RULES:
                raise IRValidationError(f"不支持的检查规则 {r!r}，可选值：{', '.join(LINT_RULES)}")
            if rl not in seen:
                seen.add(rl)
                norm_rules.append(rl)
        if not norm_rules:
            raise IRValidationError("rules 不能为空")
        self.rules = norm_rules

        if isinstance(self.close_tol, bool) or not isinstance(self.close_tol, (int, float)):
            raise IRValidationError(f"close_tol 必须为数值，收到 {type(self.close_tol).__name__}")
        tol = float(self.close_tol)
        if not (0.0 < tol <= 10.0):
            raise IRValidationError(f"close_tol 必须在 (0, 10] 范围内，收到 {self.close_tol!r}")
        self.close_tol = tol

    @classmethod
    def from_dict(cls, d: dict) -> "LinterIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"LinterIR 必须为字典，收到 {type(d).__name__}")
        raw_scope = d.get("scope")
        if raw_scope is None:
            raw_scope = "auto"
        elif not isinstance(raw_scope, str):
            raise IRValidationError(f"scope 必须为字符串，收到 {type(raw_scope).__name__}")

        raw_rules = d.get("rules")
        if raw_rules is None:
            rules = list(LINT_RULES)
        elif isinstance(raw_rules, (list, tuple)):
            rules = list(raw_rules)
        else:
            raise IRValidationError(f"rules 必须为列表，收到 {type(raw_rules).__name__}")

        raw_tol = d.get("close_tol")
        if raw_tol is None:
            close_tol: Any = 3.5
        else:
            close_tol = raw_tol

        ir = cls(
            scope=raw_scope.strip().lower() or "auto",
            fix=bool(d.get("fix", False)),
            rules=rules,
            close_tol=close_tol,
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "fix": self.fix,
            "rules": list(self.rules),
            "close_tol": self.close_tol,
        }


def lint_from_plan(plan: dict) -> LinterIR | None:
    """从 agent.plan() 输出字典中提取 LinterIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("lint_chemistry"), dict):
        return LinterIR.from_dict(plan["lint_chemistry"])
    if plan.get("action") == "lint_chemistry":
        return LinterIR.from_dict(plan)
    return None
