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


PROPERTY_FIELDS: tuple[str, ...] = ("formula", "mw", "exact_mass", "hrms", "iupac")
DEFAULT_PROPERTY_FIELDS: tuple[str, ...] = ("formula", "mw", "exact_mass", "hrms")
HRMS_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H]-",
    "[M+Cl]-",
    "[M+HCOO]-",
    "[M+OAc]-",
    "[M+2H]2+",
    "[2M+H]+",
    "[2M+Na]+",
    "[M]+",
    "[M]-",
)
TABLE_FORMATS: tuple[str, ...] = ("latex", "plain")

_ADDUCT_ALIASES: dict[str, str] = {
    "[m+h]+": "[M+H]+",
    "m+h+": "[M+H]+",
    "m+h": "[M+H]+",
    "[mh]+": "[M+H]+",
    "mh+": "[M+H]+",
    "[m+na]+": "[M+Na]+",
    "m+na+": "[M+Na]+",
    "m+na": "[M+Na]+",
    "[m+k]+": "[M+K]+",
    "m+k+": "[M+K]+",
    "m+k": "[M+K]+",
    "[m+nh4]+": "[M+NH4]+",
    "m+nh4+": "[M+NH4]+",
    "m+nh4": "[M+NH4]+",
    "[m-h]-": "[M-H]-",
    "m-h-": "[M-H]-",
    "m-h": "[M-H]-",
    "[m+cl]-": "[M+Cl]-",
    "m+cl-": "[M+Cl]-",
    "m+cl": "[M+Cl]-",
    "[m+hcoo]-": "[M+HCOO]-",
    "m+hcoo-": "[M+HCOO]-",
    "m+hcoo": "[M+HCOO]-",
    "[m+hco2]-": "[M+HCOO]-",
    "m+hco2-": "[M+HCOO]-",
    "m+hco2": "[M+HCOO]-",
    "[m+oac]-": "[M+OAc]-",
    "m+oac-": "[M+OAc]-",
    "m+oac": "[M+OAc]-",
    "[m+ch3coo]-": "[M+OAc]-",
    "m+ch3coo-": "[M+OAc]-",
    "m+ch3coo": "[M+OAc]-",
    "[m+2h]2+": "[M+2H]2+",
    "m+2h2+": "[M+2H]2+",
    "m+2h": "[M+2H]2+",
    "[2m+h]+": "[2M+H]+",
    "2m+h+": "[2M+H]+",
    "2m+h": "[2M+H]+",
    "[2m+na]+": "[2M+Na]+",
    "2m+na+": "[2M+Na]+",
    "2m+na": "[2M+Na]+",
    "[m]+": "[M]+",
    "m+": "[M]+",
    "[m]-": "[M]-",
    "m-": "[M]-",
}

_TABLE_FORMAT_ALIASES: dict[str, str] = {
    "latex": "latex",
    "md": "latex",
    "markdown": "latex",
    "plain": "plain",
    "word": "plain",
    "text": "plain",
}


def normalize_adduct(val: str) -> str:
    """规范化 HRMS 加合离子写法并校验是否在支持列表中。"""
    if not isinstance(val, str) or not val.strip():
        raise IRValidationError(f"adduct 必须为非空字符串，收到 {val!r}")
    key = re.sub(r"\s+", "", val.strip()).replace("−", "-").replace("–", "-").lower()
    if key in _ADDUCT_ALIASES:
        return _ADDUCT_ALIASES[key]
    raise IRValidationError(f"不支持的加合离子 {val!r}，可选值：{', '.join(HRMS_ADDUCTS)}")


@dataclass
class PropertiesIR:
    """SI 理化性质一键标注指令中间表示。"""

    scope: str = "auto"
    fields: list[str] = field(default_factory=lambda: list(DEFAULT_PROPERTY_FIELDS))
    adducts: list[str] = field(default_factory=lambda: ["[M+H]+"])
    ion_source: str = "ESI"
    annotate: bool = True
    table_format: str = "latex"

    def validate(self) -> None:
        if not isinstance(self.scope, str):
            raise IRValidationError(f"scope 必须为字符串，收到 {type(self.scope).__name__}")
        sc = self.scope.strip().lower() or "auto"
        if sc not in STYLE_SCOPES:
            raise IRValidationError(f"不支持的 scope {self.scope!r}，可选值：{', '.join(STYLE_SCOPES)}")
        self.scope = sc

        if not isinstance(self.fields, (list, tuple)):
            raise IRValidationError(f"fields 必须为列表，收到 {type(self.fields).__name__}")
        norm_fields: list[str] = []
        seen_fields: set[str] = set()
        for f in self.fields:
            if not isinstance(f, str) or not f.strip():
                raise IRValidationError(f"字段名必须为非空字符串，收到 {f!r}")
            fl = f.strip().lower()
            if fl not in PROPERTY_FIELDS:
                raise IRValidationError(f"不支持的性质字段 {f!r}，可选值：{', '.join(PROPERTY_FIELDS)}")
            if fl not in seen_fields:
                seen_fields.add(fl)
                norm_fields.append(fl)
        if not norm_fields:
            raise IRValidationError("fields 不能为空")
        self.fields = norm_fields

        if not isinstance(self.adducts, (list, tuple)):
            raise IRValidationError(f"adducts 必须为列表，收到 {type(self.adducts).__name__}")
        norm_adducts: list[str] = []
        seen_adducts: set[str] = set()
        for a in self.adducts:
            na = normalize_adduct(a)
            if na not in seen_adducts:
                seen_adducts.add(na)
                norm_adducts.append(na)
        if "hrms" in self.fields and not norm_adducts:
            raise IRValidationError("启用 hrms 时 adducts 不能为空")
        self.adducts = norm_adducts

        if not isinstance(self.ion_source, str):
            raise IRValidationError(f"ion_source 必须为字符串，收到 {type(self.ion_source).__name__}")
        self.ion_source = self.ion_source.strip() or "ESI"

        self.annotate = bool(self.annotate)

        if not isinstance(self.table_format, str):
            raise IRValidationError(f"table_format 必须为字符串，收到 {type(self.table_format).__name__}")
        tf = _TABLE_FORMAT_ALIASES.get(self.table_format.strip().lower(), "")
        if tf not in TABLE_FORMATS:
            raise IRValidationError(f"不支持的 table_format {self.table_format!r}，可选值：{', '.join(TABLE_FORMATS)}")
        self.table_format = tf

    @classmethod
    def from_dict(cls, d: dict) -> "PropertiesIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"PropertiesIR 必须为字典，收到 {type(d).__name__}")
        raw_scope = d.get("scope")
        if raw_scope is None:
            raw_scope = "auto"
        elif not isinstance(raw_scope, str):
            raise IRValidationError(f"scope 必须为字符串，收到 {type(raw_scope).__name__}")

        raw_fields = d.get("fields")
        if raw_fields is None:
            fields = list(DEFAULT_PROPERTY_FIELDS)
        elif isinstance(raw_fields, (list, tuple)):
            fields = list(raw_fields)
        else:
            raise IRValidationError(f"fields 必须为列表，收到 {type(raw_fields).__name__}")

        raw_adducts = d.get("adducts")
        if raw_adducts is None:
            adducts = ["[M+H]+"]
        elif isinstance(raw_adducts, (list, tuple)):
            adducts = list(raw_adducts)
        else:
            raise IRValidationError(f"adducts 必须为列表，收到 {type(raw_adducts).__name__}")

        raw_ion_source = d.get("ion_source")
        if raw_ion_source is None:
            ion_source = "ESI"
        elif isinstance(raw_ion_source, str):
            ion_source = raw_ion_source
        else:
            raise IRValidationError(f"ion_source 必须为字符串，收到 {type(raw_ion_source).__name__}")

        raw_table_format = d.get("table_format")
        if raw_table_format is None:
            table_format = "latex"
        elif isinstance(raw_table_format, str):
            table_format = raw_table_format
        else:
            raise IRValidationError(f"table_format 必须为字符串，收到 {type(raw_table_format).__name__}")

        ir = cls(
            scope=raw_scope.strip().lower() or "auto",
            fields=fields,
            adducts=adducts,
            ion_source=ion_source,
            annotate=bool(d.get("annotate", True)),
            table_format=table_format,
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "fields": list(self.fields),
            "adducts": list(self.adducts),
            "ion_source": self.ion_source,
            "annotate": self.annotate,
            "table_format": self.table_format,
        }


def properties_from_plan(plan: dict) -> PropertiesIR | None:
    """从 agent.plan() 输出字典中提取 PropertiesIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("annotate_properties"), dict):
        return PropertiesIR.from_dict(plan["annotate_properties"])
    if plan.get("action") == "annotate_properties":
        return PropertiesIR.from_dict(plan)
    return None


IMPORT_SOURCES: tuple[str, ...] = ("text", "file")
IMPORT_FORMATS: tuple[str, ...] = ("auto", "smiles", "inchi", "csv", "tsv")
IMPORT_KINDS: tuple[str, ...] = ("structures", "experimental")

EXPORT_FORMATS: tuple[str, ...] = ("smiles", "inchi", "inchikey", "iupac", "svg", "png", "mol", "sdf", "xyz")
FORCE_FIELDS: tuple[str, ...] = ("auto", "mmff", "uff")


@dataclass
class ImportIR:
    """多源化学格式导入中间表示（批量 SMILES/InChI/CSV/TSV 或实验段落）。"""

    source: str = "text"
    content: str = ""
    path: str = ""
    format: str = "auto"
    kind: str = "structures"
    title: str = ""

    def validate(self) -> None:
        if not isinstance(self.source, str):
            raise IRValidationError(f"source 必须为字符串，收到 {type(self.source).__name__}")
        src = self.source.strip().lower() or "text"
        if src not in IMPORT_SOURCES:
            raise IRValidationError(f"不支持的 source {self.source!r}，可选值：{', '.join(IMPORT_SOURCES)}")
        self.source = src

        if not isinstance(self.format, str):
            raise IRValidationError(f"format 必须为字符串，收到 {type(self.format).__name__}")
        fmt = self.format.strip().lower() or "auto"
        if fmt not in IMPORT_FORMATS:
            raise IRValidationError(f"不支持的 format {self.format!r}，可选值：{', '.join(IMPORT_FORMATS)}")
        self.format = fmt

        if not isinstance(self.kind, str):
            raise IRValidationError(f"kind 必须为字符串，收到 {type(self.kind).__name__}")
        knd = self.kind.strip().lower() or "structures"
        if knd not in IMPORT_KINDS:
            raise IRValidationError(f"不支持的 kind {self.kind!r}，可选值：{', '.join(IMPORT_KINDS)}")
        self.kind = knd

        if not isinstance(self.content, str):
            raise IRValidationError(f"content 必须为字符串，收到 {type(self.content).__name__}")
        if not isinstance(self.path, str):
            raise IRValidationError(f"path 必须为字符串，收到 {type(self.path).__name__}")
        self.path = self.path.strip()
        if not isinstance(self.title, str):
            raise IRValidationError(f"title 必须为字符串，收到 {type(self.title).__name__}")
        self.title = self.title.strip()

        if self.kind == "experimental":
            if not self.content.strip():
                raise IRValidationError("kind='experimental' 时 content 不能为空")
        elif self.source == "text":
            if not self.content.strip():
                raise IRValidationError("source='text' 时 content 不能为空")
        elif self.source == "file":
            if not self.path:
                raise IRValidationError("source='file' 时 path 不能为空")

    @classmethod
    def from_dict(cls, d: dict) -> "ImportIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"ImportIR 必须为字典，收到 {type(d).__name__}")
        ir = cls(
            source=d.get("source") if d.get("source") is not None else "text",
            content=d.get("content") if d.get("content") is not None else "",
            path=d.get("path") if d.get("path") is not None else "",
            format=d.get("format") if d.get("format") is not None else "auto",
            kind=d.get("kind") if d.get("kind") is not None else "structures",
            title=d.get("title") if d.get("title") is not None else "",
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "source": self.source,
            "content": self.content,
            "path": self.path,
            "format": self.format,
            "kind": self.kind,
        }
        if self.title:
            out["title"] = self.title
        return out


@dataclass
class ExportIR:
    """选区或全画布多格式导出中间表示。"""

    scope: str = "auto"
    formats: list[str] = field(default_factory=lambda: ["smiles", "inchi", "inchikey"])
    out_dir: str = ""
    force_field: str = "auto"
    include_h: bool = True

    def validate(self) -> None:
        if not isinstance(self.scope, str):
            raise IRValidationError(f"scope 必须为字符串，收到 {type(self.scope).__name__}")
        sc = self.scope.strip().lower() or "auto"
        if sc not in STYLE_SCOPES:
            raise IRValidationError(f"不支持的 scope {self.scope!r}，可选值：{', '.join(STYLE_SCOPES)}")
        self.scope = sc

        if not isinstance(self.formats, (list, tuple)):
            raise IRValidationError(f"formats 必须为列表，收到 {type(self.formats).__name__}")
        norm_fmts: list[str] = []
        seen: set[str] = set()
        for f in self.formats:
            if not isinstance(f, str) or not f.strip():
                raise IRValidationError(f"formats 项必须为非空字符串，收到 {f!r}")
            fl = f.strip().lower()
            if fl not in EXPORT_FORMATS:
                raise IRValidationError(f"不支持的导出格式 {f!r}，可选值：{', '.join(EXPORT_FORMATS)}")
            if fl not in seen:
                seen.add(fl)
                norm_fmts.append(fl)
        if not norm_fmts:
            raise IRValidationError("formats 不能为空")
        self.formats = norm_fmts

        if not isinstance(self.out_dir, str):
            raise IRValidationError(f"out_dir 必须为字符串，收到 {type(self.out_dir).__name__}")
        self.out_dir = self.out_dir.strip()

        if not isinstance(self.force_field, str):
            raise IRValidationError(f"force_field 必须为字符串，收到 {type(self.force_field).__name__}")
        ff = self.force_field.strip().lower() or "auto"
        if ff not in FORCE_FIELDS:
            raise IRValidationError(f"不支持的 force_field {self.force_field!r}，可选值：{', '.join(FORCE_FIELDS)}")
        self.force_field = ff

        self.include_h = bool(self.include_h)

    @classmethod
    def from_dict(cls, d: dict) -> "ExportIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"ExportIR 必须为字典，收到 {type(d).__name__}")
        raw_fmts = d.get("formats")
        if raw_fmts is None:
            fmts = ["smiles", "inchi", "inchikey"]
        elif isinstance(raw_fmts, (list, tuple)):
            fmts = list(raw_fmts)
        else:
            raise IRValidationError(f"formats 必须为列表，收到 {type(raw_fmts).__name__}")
        ir = cls(
            scope=d.get("scope") if d.get("scope") is not None else "auto",
            formats=fmts,
            out_dir=d.get("out_dir") if d.get("out_dir") is not None else "",
            force_field=d.get("force_field") if d.get("force_field") is not None else "auto",
            include_h=bool(d.get("include_h", True)),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "formats": list(self.formats),
            "out_dir": self.out_dir,
            "force_field": self.force_field,
            "include_h": self.include_h,
        }


def import_from_plan(plan: dict) -> ImportIR | None:
    """从 agent.plan() 输出字典中提取 ImportIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("import_structures"), dict):
        return ImportIR.from_dict(plan["import_structures"])
    if plan.get("action") == "import_structures":
        return ImportIR.from_dict(plan)
    return None


def export_from_plan(plan: dict) -> ExportIR | None:
    """从 agent.plan() 输出字典中提取 ExportIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("export_structures"), dict):
        return ExportIR.from_dict(plan["export_structures"])
    if plan.get("action") == "export_structures":
        return ExportIR.from_dict(plan)
    return None
