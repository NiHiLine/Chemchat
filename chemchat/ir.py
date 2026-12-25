"""ChemChat 中间表示（IR）：纯 Python 数据模型与 Schema 校验。

将自然语言规划输出（JSON）与画布排版/渲染逻辑彻底解耦，
确保所有校验与转换均可脱离 LLM 与 ChemDraw 独立单测。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .coord_templates import VALID_COORD_TEMPLATES, normalize_coord_template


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


@dataclass
class SpeciesIR:
    """反应式中的单个化学实体（底物/中间体/产物/占位符/配位模板）。"""

    name: str = ""
    smiles: str = ""
    label: str = ""
    sublabel: str = ""
    placeholder: bool = False
    coord_template: str = ""
    template_params: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        raw_tpl = str(self.coord_template or "").strip()
        if raw_tpl:
            norm_tpl = normalize_coord_template(raw_tpl)
            if not norm_tpl:
                raise IRValidationError(
                    f"不支持的配位/构象模板 {raw_tpl!r}，可选值：{', '.join(VALID_COORD_TEMPLATES)}"
                )
            self.coord_template = norm_tpl
            if not isinstance(self.template_params, dict):
                raise IRValidationError("template_params 必须为字典")
            return
        self.coord_template = ""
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
        raw_tp = d.get("template_params")
        if raw_tp is None:
            tp: dict[str, Any] = {}
        elif isinstance(raw_tp, dict):
            tp = dict(raw_tp)
        else:
            raise IRValidationError(f"template_params 必须为字典，收到 {type(raw_tp).__name__}")
        return cls(
            name=str(d.get("name") or "").strip(),
            smiles=str(d.get("smiles") or "").strip(),
            label=str(d.get("label") or "").strip(),
            sublabel=str(d.get("sublabel") or "").strip(),
            placeholder=bool(d.get("placeholder", False)),
            coord_template=str(d.get("coord_template") or "").strip(),
            template_params=tp,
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
        if self.coord_template:
            out["coord_template"] = self.coord_template
        if self.template_params:
            out["template_params"] = dict(self.template_params)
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
    structures_above: list[SpeciesIR] = field(default_factory=list)
    structures_below: list[SpeciesIR] = field(default_factory=list)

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
        for sp in self.structures_above:
            sp.validate()
        for sp in self.structures_below:
            sp.validate()

    @classmethod
    def from_dict(cls, d: dict) -> "ReactionStepIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"反应步骤必须为字典，收到 {type(d).__name__}")
        raw_reactants = d.get("reactants") or []
        raw_products = d.get("products") or []
        raw_struct_above = d.get("structures_above") or []
        raw_struct_below = d.get("structures_below") or []
        if not isinstance(raw_reactants, list) or not isinstance(raw_products, list):
            raise IRValidationError("reactants 与 products 必须为列表")
        if not isinstance(raw_struct_above, list) or not isinstance(raw_struct_below, list):
            raise IRValidationError("structures_above 与 structures_below 必须为列表")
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
            structures_above=[SpeciesIR.from_dict(x) for x in raw_struct_above],
            structures_below=[SpeciesIR.from_dict(x) for x in raw_struct_below],
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "reactants": [r.to_dict() for r in self.reactants],
            "products": [p.to_dict() for p in self.products],
            "reagents_above": list(self.reagents_above),
            "conditions_below": list(self.conditions_below),
            "yield": self.yield_text,
            "arrow_type": self.arrow_type,
        }
        if self.structures_above:
            out["structures_above"] = [s.to_dict() for s in self.structures_above]
        if self.structures_below:
            out["structures_below"] = [s.to_dict() for s in self.structures_below]
        return out


@dataclass
class ReactionPathwayIR:
    """完整的单步或多步反应路线中间表示。"""

    steps: list[ReactionStepIR] = field(default_factory=list)
    title: str = ""
    revision_of: str = ""

    def validate(self) -> None:
        if not self.steps:
            raise IRValidationError("反应路线至少需要包含 1 个反应步骤")
        for idx, step in enumerate(self.steps):
            step.validate(step_index=idx, allow_implicit_reactant=(idx > 0))
        self.revision_of = str(self.revision_of or "").strip()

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
            revision_of=str(d.get("revision_of") or "").strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"steps": [s.to_dict() for s in self.steps]}
        if self.title:
            out["title"] = self.title
        if self.revision_of:
            out["revision_of"] = self.revision_of
        return out


def legacy_reaction_to_ir(rxn: dict, title: str = "", revision_of: str = "") -> ReactionPathwayIR:
    """将旧版单步 `reaction` 字典转换为 1 步 ReactionPathwayIR。"""
    if not isinstance(rxn, dict):
        raise IRValidationError(f"reaction 必须为字典，收到 {type(rxn).__name__}")
    step = ReactionStepIR.from_dict(rxn)
    return ReactionPathwayIR(steps=[step], title=title.strip(), revision_of=revision_of.strip())


def pathway_from_plan(plan: dict) -> ReactionPathwayIR | None:
    """从 agent.plan() 输出字典中提取 ReactionPathwayIR（优先 reaction_steps，兼容旧 reaction）。"""
    if not isinstance(plan, dict):
        return None
    title = str(plan.get("title") or "").strip()
    revision_of = str(plan.get("revision_of") or "").strip()
    if plan.get("reaction_steps"):
        return ReactionPathwayIR.from_dict(
            {"steps": plan["reaction_steps"], "title": title, "revision_of": revision_of}
        )
    if plan.get("reaction"):
        return legacy_reaction_to_ir(plan["reaction"], title=title, revision_of=revision_of)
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
    header_reaction: ReactionStepIR | None = None
    highlight_substituents: bool = False
    highlight_color: str = ""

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
        self.highlight_substituents = bool(self.highlight_substituents)
        self.highlight_color = str(self.highlight_color or "").strip()
        if self.header_reaction is not None:
            if isinstance(self.header_reaction, dict):
                self.header_reaction = ReactionStepIR.from_dict(self.header_reaction)
            elif not isinstance(self.header_reaction, ReactionStepIR):
                raise IRValidationError(
                    f"header_reaction 必须为 ReactionStepIR 或字典，收到 {type(self.header_reaction).__name__}"
                )
            self.header_reaction.validate(step_index=0, allow_implicit_reactant=False)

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
        raw_hdr = d.get("header_reaction")
        hdr_ir: ReactionStepIR | None = None
        if isinstance(raw_hdr, ReactionStepIR):
            hdr_ir = raw_hdr
        elif isinstance(raw_hdr, dict):
            hdr_ir = ReactionStepIR.from_dict(raw_hdr)
        elif raw_hdr is not None:
            raise IRValidationError(f"header_reaction 必须为字典，收到 {type(raw_hdr).__name__}")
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
            header_reaction=hdr_ir,
            highlight_substituents=bool(d.get("highlight_substituents", False)),
            highlight_color=str(d.get("highlight_color") or ""),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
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
        if self.header_reaction is not None:
            out["header_reaction"] = self.header_reaction.to_dict()
        if self.highlight_substituents:
            out["highlight_substituents"] = True
        if self.highlight_color:
            out["highlight_color"] = self.highlight_color
        return out


def scope_from_plan(plan: dict) -> SubstrateScopeIR | None:
    """从 agent.plan() 输出字典中提取 SubstrateScopeIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("generate_scope"), dict):
        return SubstrateScopeIR.from_dict(plan["generate_scope"])
    if plan.get("action") == "generate_scope":
        return SubstrateScopeIR.from_dict(plan)
    return None


CLASSIC_LINT_RULES: tuple[str, ...] = ("valence", "topology", "label", "overlap")
PUB_LINT_RULES: tuple[str, ...] = (
    "style_pub",
    "bond_geom",
    "label_iupac",
    "valence_iupac",
    "charge_stereo",
    "mech_cycle",
)
DEFAULT_LINT_RULES: tuple[str, ...] = CLASSIC_LINT_RULES + PUB_LINT_RULES
LINT_RULES: tuple[str, ...] = DEFAULT_LINT_RULES + ("step_balance", "all")


@dataclass
class LinterIR:
    """化学合理性自检与一键修复指令中间表示。"""

    scope: str = "auto"
    fix: bool = False
    rules: list[str] = field(default_factory=lambda: list(DEFAULT_LINT_RULES))
    close_tol: float = 3.5
    style: str = ""
    check_balance: bool = False

    def validate(self) -> None:
        if not isinstance(self.scope, str):
            raise IRValidationError(f"scope 必须为字符串，收到 {type(self.scope).__name__}")
        sc = self.scope.strip().lower() or "auto"
        if sc not in STYLE_SCOPES:
            raise IRValidationError(f"不支持的 scope {self.scope!r}，可选值：{', '.join(STYLE_SCOPES)}")
        self.scope = sc

        self.fix = bool(self.fix)
        self.check_balance = bool(self.check_balance)
        self.style = str(self.style or "").strip()

        if not isinstance(self.rules, (list, tuple)):
            raise IRValidationError(f"rules 必须为列表，收到 {type(self.rules).__name__}")
        norm_rules: list[str] = []
        seen: set[str] = set()
        for r in self.rules:
            if not isinstance(r, str) or not r.strip():
                raise IRValidationError(f"规则名必须为非空字符串，收到 {r!r}")
            rl = r.strip().lower()
            if rl == "balance":
                rl = "step_balance"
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
            rules = list(DEFAULT_LINT_RULES)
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
            style=str(d.get("style") or "").strip(),
            check_balance=bool(d.get("check_balance", False)),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "scope": self.scope,
            "fix": self.fix,
            "rules": list(self.rules),
            "close_tol": self.close_tol,
        }
        if self.style:
            out["style"] = self.style
        if self.check_balance:
            out["check_balance"] = True
        return out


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


@dataclass
class CycleBranchIR:
    """催化循环边上的外切支路（entering / leaving）。"""

    direction: str = "in"
    species: list[SpeciesIR] = field(default_factory=list)
    text: str = ""

    def validate(self) -> None:
        self.direction = normalize_branch_direction(self.direction, default="in")
        if not isinstance(self.text, str):
            raise IRValidationError(f"支路 text 必须为字符串，收到 {type(self.text).__name__}")
        self.text = self.text.strip()
        if not isinstance(self.species, list):
            raise IRValidationError(f"支路 species 必须为列表，收到 {type(self.species).__name__}")
        for sp in self.species:
            sp.validate()
        if not self.species and not self.text:
            raise IRValidationError("催化循环支路至少需要提供 species 或 text")

    @classmethod
    def from_dict(cls, d: dict | str, *, default_direction: str = "in") -> "CycleBranchIR":
        if isinstance(d, str):
            s = d.strip()
            if not s:
                raise IRValidationError("支路文本不能为空")
            ir = cls(direction=default_direction, text=s)
            ir.validate()
            return ir
        if not isinstance(d, dict):
            raise IRValidationError(f"CycleBranchIR 必须为字典或字符串，收到 {type(d).__name__}")
        direction = d.get("direction") if d.get("direction") is not None else default_direction
        raw_species = d.get("species")
        species_list: list[SpeciesIR] = []
        if raw_species is not None:
            if isinstance(raw_species, (list, tuple)):
                species_list = [_species_from_any(item) for item in raw_species]
            else:
                species_list = [_species_from_any(raw_species)]
        elif d.get("name") or d.get("smiles") or d.get("label"):
            species_list = [SpeciesIR.from_dict(d)]
        text = str(d.get("text") or "").strip()
        ir = cls(direction=direction, species=species_list, text=text)
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"direction": self.direction}
        if self.species:
            out["species"] = [sp.to_dict() for sp in self.species]
        if self.text:
            out["text"] = self.text
        return out


def _parse_branch_list(raw: Any, default_direction: str) -> list[CycleBranchIR]:
    if raw is None:
        return []
    if isinstance(raw, (str, dict)):
        return [CycleBranchIR.from_dict(raw, default_direction=default_direction)]
    if not isinstance(raw, (list, tuple)):
        raise IRValidationError(f"支路列表必须为数组，收到 {type(raw).__name__}")
    return [CycleBranchIR.from_dict(item, default_direction=default_direction) for item in raw]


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


@dataclass
class CycleEdgeIR:
    """催化循环相邻节点之间的机理步骤与支路。"""

    label: str = ""
    reagents: list[str] = field(default_factory=list)
    arrow_type: str = "single"
    entering: list[CycleBranchIR] = field(default_factory=list)
    leaving: list[CycleBranchIR] = field(default_factory=list)

    def validate(self) -> None:
        if not isinstance(self.label, str):
            raise IRValidationError(f"edge label 必须为字符串，收到 {type(self.label).__name__}")
        self.label = self.label.strip()
        if not isinstance(self.reagents, list):
            raise IRValidationError(f"edge reagents 必须为列表，收到 {type(self.reagents).__name__}")
        self.reagents = dedupe_cycle_reagents(
            self.label, [str(r).strip() for r in self.reagents if r is not None and str(r).strip()]
        )
        self.arrow_type = normalize_arrow_type(self.arrow_type)
        for br in self.entering:
            br.direction = "in"
            br.validate()
        for br in self.leaving:
            br.direction = "out"
            br.validate()

    @classmethod
    def from_dict(cls, d: dict | str | None) -> "CycleEdgeIR":
        if d is None:
            return cls()
        if isinstance(d, str):
            ir = cls(label=d.strip())
            ir.validate()
            return ir
        if not isinstance(d, dict):
            raise IRValidationError(f"CycleEdgeIR 必须为字典或字符串，收到 {type(d).__name__}")
        entering = _parse_branch_list(d.get("entering"), "in")
        leaving = _parse_branch_list(d.get("leaving"), "out")
        raw_branches = d.get("branches")
        if raw_branches is not None:
            if not isinstance(raw_branches, (list, tuple)):
                raise IRValidationError(f"branches 必须为数组，收到 {type(raw_branches).__name__}")
            for item in raw_branches:
                br = CycleBranchIR.from_dict(item, default_direction="in")
                if br.direction == "out":
                    leaving.append(br)
                else:
                    entering.append(br)
        reagents = split_condition_items(d.get("reagents"))
        ir = cls(
            label=str(d.get("label") or d.get("step_name") or d.get("step") or "").strip(),
            reagents=reagents,
            arrow_type=d.get("arrow_type") if d.get("arrow_type") is not None else "single",
            entering=entering,
            leaving=leaving,
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.label:
            out["label"] = self.label
        if self.reagents:
            out["reagents"] = list(self.reagents)
        if self.arrow_type != "single":
            out["arrow_type"] = self.arrow_type
        if self.entering:
            out["entering"] = [b.to_dict() for b in self.entering]
        if self.leaving:
            out["leaving"] = [b.to_dict() for b in self.leaving]
        return out


@dataclass
class CycleNodeIR:
    """催化循环环上的单个物种/中间体节点。"""

    species: SpeciesIR
    label: str = ""
    sublabel: str = ""

    def validate(self) -> None:
        self.species.validate()
        if not isinstance(self.label, str):
            raise IRValidationError(f"node label 必须为字符串，收到 {type(self.label).__name__}")
        if not isinstance(self.sublabel, str):
            raise IRValidationError(f"node sublabel 必须为字符串，收到 {type(self.sublabel).__name__}")
        self.label = self.label.strip()
        self.sublabel = self.sublabel.strip()
        if self.species.placeholder:
            self.species.name = clean_bare_oxidation_brackets(self.species.name)
            self.species.label = clean_bare_oxidation_brackets(self.species.label)
            main_disp = self.species.name or self.species.label
            if self.label:
                if outer_label_contains_main(self.label, main_disp):
                    promoted = clean_bare_oxidation_brackets(self.label)
                    self.species.name = promoted
                    self.species.label = ""
                    self.label = ""
                elif is_redundant_cycle_outer_label(self.label, main_disp):
                    self.label = ""

    @classmethod
    def from_dict(cls, d: dict | str) -> "CycleNodeIR":
        if isinstance(d, str):
            sp = _species_from_any(d, infer_placeholder=True)
            ir = cls(species=sp)
            ir.validate()
            return ir
        if not isinstance(d, dict):
            raise IRValidationError(f"CycleNodeIR 必须为字典或字符串，收到 {type(d).__name__}")
        if "species" in d and d["species"] is not None:
            sp = _species_from_any(d["species"], infer_placeholder=True)
            outer_label = str(d.get("node_label") or d.get("label") or "").strip()
            outer_sub = str(d.get("oxidation_state") or d.get("sublabel") or "").strip()
        else:
            raw_name = str(d.get("name") or "").strip()
            raw_label = str(d.get("label") or "").strip()
            raw_smiles = str(d.get("smiles") or "").strip()
            raw_sub = str(d.get("sublabel") or "").strip()
            is_ph = bool(d.get("placeholder", False))
            if not is_ph and not raw_smiles and raw_name and _METAL_OR_COMPLEX_RE.search(raw_name):
                is_ph = True
            if is_ph and raw_name and raw_label and raw_label != raw_name:
                clean_name = clean_bare_oxidation_brackets(raw_name)
                cand_outer = str(d.get("node_label") or raw_label).strip()
                if outer_label_contains_main(cand_outer, clean_name):
                    clean_name = clean_bare_oxidation_brackets(cand_outer)
                    cand_outer = ""
                elif is_redundant_cycle_outer_label(cand_outer, clean_name):
                    cand_outer = ""
                sp = SpeciesIR(name=clean_name, smiles=raw_smiles, label="", sublabel="", placeholder=True)
                outer_label = cand_outer
                outer_sub = str(d.get("oxidation_state") or raw_sub).strip()
            else:
                sp = SpeciesIR.from_dict(d)
                if is_ph:
                    sp.placeholder = True
                outer_label = str(d.get("node_label") or "").strip()
                outer_sub = str(d.get("oxidation_state") or "").strip()
        if sp.placeholder:
            sp.name = clean_bare_oxidation_brackets(sp.name)
            sp.label = clean_bare_oxidation_brackets(sp.label)
            if outer_label:
                if outer_label_contains_main(outer_label, sp.name or sp.label):
                    sp.name = clean_bare_oxidation_brackets(outer_label)
                    sp.label = ""
                    outer_label = ""
                elif is_redundant_cycle_outer_label(outer_label, sp.name or sp.label):
                    outer_label = ""
        ir = cls(species=sp, label=outer_label, sublabel=outer_sub)
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"species": self.species.to_dict()}
        if self.label:
            out["label"] = self.label
        if self.sublabel:
            out["sublabel"] = self.sublabel
        return out


def _resolve_node_ref(ref: Any, nodes: list[CycleNodeIR], ctx: str) -> int:
    """将 0-based 整数索引或节点名/标签字符串解析为合法节点索引。"""
    n_cnt = len(nodes)
    if isinstance(ref, bool):
        raise IRValidationError(f"{ctx} 不能为布尔值")
    if isinstance(ref, int):
        if 0 <= ref < n_cnt:
            return ref
        raise IRValidationError(f"{ctx} 索引 {ref} 超出节点范围 [0, {n_cnt - 1}]")
    if isinstance(ref, str):
        s = ref.strip()
        if not s:
            raise IRValidationError(f"{ctx} 节点引用不能为空")
        if s.isdigit():
            idx = int(s)
            if 0 <= idx < n_cnt:
                return idx
            raise IRValidationError(f"{ctx} 索引 {idx} 超出节点范围 [0, {n_cnt - 1}]")
        sl = s.lower()
        for idx, nd in enumerate(nodes):
            cands = (
                nd.species.name.strip().lower(),
                nd.label.strip().lower(),
                nd.species.label.strip().lower(),
            )
            if sl in cands:
                return idx
        raise IRValidationError(f"{ctx} 未匹配到环上节点 {ref!r}")
    raise IRValidationError(f"{ctx} 必须为整数或节点名字符串，收到 {type(ref).__name__}")


@dataclass
class OffCycleBranchIR:
    """催化循环节点挂载的环外静息态/失活副平衡分支。"""

    node_index: int | str = 0
    species: list[SpeciesIR] = field(default_factory=list)
    label: str = ""
    sublabel: str = ""
    arrow_type: str = "equilibrium"
    reagents: list[str] = field(default_factory=list)
    kind: str = "resting"
    side: str = "auto"

    def validate(self) -> None:
        if isinstance(self.node_index, bool):
            raise IRValidationError("off_cycle node_index 不能为布尔值")
        if isinstance(self.node_index, int):
            if self.node_index < 0:
                raise IRValidationError(f"off_cycle node_index 不能为负数，收到 {self.node_index}")
        elif isinstance(self.node_index, str):
            s = self.node_index.strip()
            if not s:
                self.node_index = 0
            elif s.isdigit():
                self.node_index = int(s)
            else:
                self.node_index = s
        else:
            raise IRValidationError(
                f"off_cycle node_index 必须为整数或节点名字符串，收到 {type(self.node_index).__name__}"
            )

        self.kind = normalize_off_cycle_kind(self.kind)
        self.side = normalize_off_cycle_side(self.side)
        self.arrow_type = normalize_arrow_type(self.arrow_type)

        if not isinstance(self.label, str):
            raise IRValidationError(f"off_cycle label 必须为字符串，收到 {type(self.label).__name__}")
        if not isinstance(self.sublabel, str):
            raise IRValidationError(f"off_cycle sublabel 必须为字符串，收到 {type(self.sublabel).__name__}")
        self.label = self.label.strip()
        self.sublabel = self.sublabel.strip()

        if not isinstance(self.reagents, list):
            raise IRValidationError(f"off_cycle reagents 必须为列表，收到 {type(self.reagents).__name__}")
        self.reagents = [str(r).strip() for r in self.reagents if r is not None and str(r).strip()]

        if not isinstance(self.species, list):
            raise IRValidationError(f"off_cycle species 必须为列表，收到 {type(self.species).__name__}")
        for sp in self.species:
            sp.validate()
        if not self.species and not self.label:
            raise IRValidationError("环外分支 (off_cycle) 至少需要提供 species 或 label")

    @classmethod
    def from_dict(cls, d: dict | str, *, default_node_index: int | str | None = None) -> "OffCycleBranchIR":
        if isinstance(d, str):
            s = d.strip()
            if not s:
                raise IRValidationError("off_cycle 文本不能为空")
            ir = cls(
                node_index=0 if default_node_index is None else default_node_index,
                label=s,
            )
            ir.validate()
            return ir
        if not isinstance(d, dict):
            raise IRValidationError(f"OffCycleBranchIR 必须为字典或字符串，收到 {type(d).__name__}")

        raw_node = d.get("node_index")
        if raw_node is None:
            raw_node = d.get("at_node")
        if raw_node is None:
            raw_node = d.get("node")
        if raw_node is None:
            raw_node = 0 if default_node_index is None else default_node_index

        raw_species = d.get("species")
        species_list: list[SpeciesIR] = []
        if raw_species is not None:
            if isinstance(raw_species, (list, tuple)):
                species_list = [_species_from_any(item, infer_placeholder=True) for item in raw_species]
            else:
                species_list = [_species_from_any(raw_species, infer_placeholder=True)]
        elif d.get("name") or d.get("smiles"):
            sp_dict = {
                "name": d.get("name") or "",
                "smiles": d.get("smiles") or "",
                "placeholder": bool(
                    d.get("placeholder", False)
                    or (not d.get("smiles") and _METAL_OR_COMPLEX_RE.search(str(d.get("name") or "")))
                ),
            }
            species_list = [SpeciesIR.from_dict(sp_dict)]

        norm_kind = normalize_off_cycle_kind(d.get("kind"))
        raw_arrow = d.get("arrow_type")
        if raw_arrow is None or (isinstance(raw_arrow, str) and not raw_arrow.strip()):
            arrow_type = "single" if norm_kind in ("deactivation", "precatalyst") else "equilibrium"
        else:
            arrow_type = raw_arrow

        ir = cls(
            node_index=raw_node,
            species=species_list,
            label=str(d.get("label") or "").strip(),
            sublabel=str(d.get("sublabel") or "").strip(),
            arrow_type=arrow_type,
            reagents=split_condition_items(d.get("reagents")),
            kind=norm_kind,
            side=d.get("side") if d.get("side") is not None else "auto",
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "node_index": self.node_index,
            "kind": self.kind,
            "arrow_type": self.arrow_type,
        }
        if self.species:
            out["species"] = [sp.to_dict() for sp in self.species]
        if self.label:
            out["label"] = self.label
        if self.sublabel:
            out["sublabel"] = self.sublabel
        if self.reagents:
            out["reagents"] = list(self.reagents)
        if self.side != "auto":
            out["side"] = self.side
        return out


def _parse_off_cycle_list(raw: Any, *, default_node_index: int | str | None = None) -> list[OffCycleBranchIR]:
    if raw is None:
        return []
    if isinstance(raw, (str, dict)):
        return [OffCycleBranchIR.from_dict(raw, default_node_index=default_node_index)]
    if not isinstance(raw, (list, tuple)):
        raise IRValidationError(f"off_cycle 必须为数组或对象，收到 {type(raw).__name__}")
    return [OffCycleBranchIR.from_dict(item, default_node_index=default_node_index) for item in raw]


def _parse_nodes_with_inline_off_cycle(raw_nodes: list | tuple) -> tuple[list[CycleNodeIR], list[OffCycleBranchIR]]:
    nodes: list[CycleNodeIR] = []
    inline_off_cycles: list[OffCycleBranchIR] = []
    for idx, item in enumerate(raw_nodes):
        nodes.append(CycleNodeIR.from_dict(item))
        if isinstance(item, dict) and item.get("off_cycle") is not None:
            inline_off_cycles.extend(_parse_off_cycle_list(item["off_cycle"], default_node_index=idx))
    return nodes, inline_off_cycles


@dataclass
class CycleSubLoopIR:
    """双催化循环中的单个子循环中间表示（允许 >= 2 节点）。"""

    id: str = ""
    nodes: list[CycleNodeIR] = field(default_factory=list)
    edges: list[CycleEdgeIR] = field(default_factory=list)
    direction: str = "cw"
    center_label: str = ""
    center_sublabel: str = ""
    off_cycle: list[OffCycleBranchIR] = field(default_factory=list)
    start_angle_deg: float | None = None

    def validate(self, *, min_nodes: int = 2) -> None:
        self.direction = normalize_cycle_direction(self.direction)
        for attr in ("id", "center_label", "center_sublabel"):
            val = getattr(self, attr)
            if not isinstance(val, str):
                raise IRValidationError(f"子循环 {attr} 必须为字符串，收到 {type(val).__name__}")
            cleaned = clean_cycle_meta_label(val) if attr in ("center_label", "center_sublabel") else val.strip()
            setattr(self, attr, cleaned)
        if self.start_angle_deg is not None:
            if isinstance(self.start_angle_deg, bool) or not isinstance(self.start_angle_deg, (int, float)):
                raise IRValidationError(f"子循环 start_angle_deg 必须为数值，收到 {self.start_angle_deg!r}")
            self.start_angle_deg = float(self.start_angle_deg)

        if not isinstance(self.nodes, list) or len(self.nodes) < min_nodes:
            cnt = len(self.nodes) if isinstance(self.nodes, list) else 0
            raise IRValidationError(f"子催化循环至少需要 {min_nodes} 个节点，当前仅 {cnt} 个")
        for n in self.nodes:
            n.validate()

        if not isinstance(self.edges, list):
            raise IRValidationError(f"子循环 edges 必须为列表，收到 {type(self.edges).__name__}")
        if not self.edges:
            self.edges = [CycleEdgeIR() for _ in range(len(self.nodes))]
        elif len(self.edges) != len(self.nodes):
            raise IRValidationError(
                f"子催化循环边数 ({len(self.edges)}) 必须与节点数 ({len(self.nodes)}) 一致"
            )
        for e in self.edges:
            e.validate()

        if not isinstance(self.off_cycle, list):
            raise IRValidationError(f"子循环 off_cycle 必须为列表，收到 {type(self.off_cycle).__name__}")
        for br in self.off_cycle:
            br.validate()
            br.node_index = _resolve_node_ref(br.node_index, self.nodes, "子循环 off_cycle.node_index")

    @classmethod
    def from_dict(cls, d: dict, *, min_nodes: int = 2) -> "CycleSubLoopIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"CycleSubLoopIR 必须为字典，收到 {type(d).__name__}")
        raw_nodes = d.get("nodes")
        if not isinstance(raw_nodes, (list, tuple)):
            raise IRValidationError("子催化循环缺少 nodes 数组")
        nodes, inline_off = _parse_nodes_with_inline_off_cycle(raw_nodes)
        raw_edges = d.get("edges")
        edges: list[CycleEdgeIR] = []
        if raw_edges is not None:
            if not isinstance(raw_edges, (list, tuple)):
                raise IRValidationError("子循环 edges 必须为数组")
            edges = [CycleEdgeIR.from_dict(item) for item in raw_edges]
        off_cycle = inline_off + _parse_off_cycle_list(d.get("off_cycle"))
        raw_start_ang = d.get("start_angle_deg")
        if isinstance(raw_start_ang, str) and raw_start_ang.strip():
            try:
                raw_start_ang = float(raw_start_ang.strip())
            except ValueError as exc:
                raise IRValidationError(f"子循环 start_angle_deg 必须为数值，收到 {raw_start_ang!r}") from exc
        ir = cls(
            id=str(d.get("id") or "").strip(),
            nodes=nodes,
            edges=edges,
            direction=d.get("direction") if d.get("direction") is not None else "cw",
            center_label=str(d.get("center_label") or "").strip(),
            center_sublabel=str(d.get("center_sublabel") or "").strip(),
            off_cycle=off_cycle,
            start_angle_deg=raw_start_ang if raw_start_ang != "" else None,
        )
        ir.validate(min_nodes=min_nodes)
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.id:
            out["id"] = self.id
        out["nodes"] = [n.to_dict() for n in self.nodes]
        out["edges"] = [e.to_dict() for e in self.edges]
        out["direction"] = self.direction
        if self.center_label:
            out["center_label"] = self.center_label
        if self.center_sublabel:
            out["center_sublabel"] = self.center_sublabel
        if self.off_cycle:
            out["off_cycle"] = [oc.to_dict() for oc in self.off_cycle]
        if self.start_angle_deg is not None:
            out["start_angle_deg"] = self.start_angle_deg
        return out


@dataclass
class CycleBridgeIR:
    """双催化循环之间的协同桥接中间表示（SET / 转金属化 / 基团交换 / HAT / EnT / 公共中间体）。"""

    kind: str = "transfer"
    from_cycle: int | str = 0
    from_node: int | str | None = None
    from_edge: int | None = None
    to_cycle: int | str = 1
    to_node: int | str | None = None
    to_edge: int | None = None
    label: str = ""
    reagents: list[str] = field(default_factory=list)
    arrow_type: str = "single"
    species: list[SpeciesIR] = field(default_factory=list)
    coupling_mode: str = "auto"

    def validate(self) -> None:
        raw_kind = self.kind
        norm_kind, auto_label = normalize_bridge_kind(self.kind)
        self.kind = norm_kind
        if not isinstance(self.label, str):
            raise IRValidationError(f"bridge label 必须为字符串，收到 {type(self.label).__name__}")
        self.label = self.label.strip() or auto_label
        self.coupling_mode = normalize_bridge_coupling_mode(
            self.coupling_mode, raw_kind=raw_kind, label=self.label
        )
        self.arrow_type = normalize_arrow_type(self.arrow_type)

        if not isinstance(self.reagents, list):
            raise IRValidationError(f"bridge reagents 必须为列表，收到 {type(self.reagents).__name__}")
        self.reagents = dedupe_cycle_reagents(
            self.label, [str(r).strip() for r in self.reagents if r is not None and str(r).strip()]
        )

        if not isinstance(self.species, list):
            raise IRValidationError(f"bridge species 必须为列表，收到 {type(self.species).__name__}")
        for sp in self.species:
            sp.validate()

        for cname in ("from_cycle", "to_cycle"):
            val = getattr(self, cname)
            if isinstance(val, bool) or not isinstance(val, (int, str)):
                raise IRValidationError(f"bridge {cname} 必须为整数索引或子环 id，收到 {val!r}")
            if isinstance(val, str):
                s = val.strip()
                if not s:
                    raise IRValidationError(f"bridge {cname} 不能为空")
                setattr(self, cname, int(s) if s.isdigit() else s)

        for ename in ("from_edge", "to_edge"):
            ev = getattr(self, ename)
            if ev is not None:
                if isinstance(ev, bool) or not isinstance(ev, int) or ev < 0:
                    raise IRValidationError(f"bridge {ename} 必须为非负整数，收到 {ev!r}")

        for nname in ("from_node", "to_node"):
            nv = getattr(self, nname)
            if nv is not None:
                if isinstance(nv, bool) or not isinstance(nv, (int, str)):
                    raise IRValidationError(f"bridge {nname} 必须为整数或节点名字符串，收到 {nv!r}")
                if isinstance(nv, int) and nv < 0:
                    raise IRValidationError(f"bridge {nname} 不能为负数，收到 {nv}")
                if isinstance(nv, str):
                    s = nv.strip()
                    if not s:
                        setattr(self, nname, None)
                    elif s.isdigit():
                        setattr(self, nname, int(s))
                    else:
                        setattr(self, nname, s)

        if self.from_node is not None and self.from_edge is not None:
            raise IRValidationError("bridge 不能同时指定 from_node 与 from_edge")
        if self.to_node is not None and self.to_edge is not None:
            raise IRValidationError("bridge 不能同时指定 to_node 与 to_edge")

    @classmethod
    def from_dict(cls, d: dict) -> "CycleBridgeIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"CycleBridgeIR 必须为字典，收到 {type(d).__name__}")
        raw_species = d.get("species")
        species_list: list[SpeciesIR] = []
        if raw_species is not None:
            if isinstance(raw_species, (list, tuple)):
                species_list = [_species_from_any(item, infer_placeholder=True) for item in raw_species]
            else:
                species_list = [_species_from_any(raw_species, infer_placeholder=True)]
        raw_from_edge = d.get("from_edge")
        if isinstance(raw_from_edge, str) and raw_from_edge.strip().isdigit():
            raw_from_edge = int(raw_from_edge.strip())
        raw_to_edge = d.get("to_edge")
        if isinstance(raw_to_edge, str) and raw_to_edge.strip().isdigit():
            raw_to_edge = int(raw_to_edge.strip())
        ir = cls(
            kind=d.get("kind") if d.get("kind") is not None else "transfer",
            from_cycle=d.get("from_cycle") if d.get("from_cycle") is not None else 0,
            from_node=d.get("from_node"),
            from_edge=raw_from_edge,
            to_cycle=d.get("to_cycle") if d.get("to_cycle") is not None else 1,
            to_node=d.get("to_node"),
            to_edge=raw_to_edge,
            label=str(d.get("label") or "").strip(),
            reagents=split_condition_items(d.get("reagents")),
            arrow_type=d.get("arrow_type") if d.get("arrow_type") is not None else "single",
            species=species_list,
            coupling_mode=d.get("coupling_mode") if d.get("coupling_mode") is not None else "auto",
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "from_cycle": self.from_cycle,
            "to_cycle": self.to_cycle,
        }
        if self.from_node is not None:
            out["from_node"] = self.from_node
        if self.from_edge is not None:
            out["from_edge"] = self.from_edge
        if self.to_node is not None:
            out["to_node"] = self.to_node
        if self.to_edge is not None:
            out["to_edge"] = self.to_edge
        if self.label:
            out["label"] = self.label
        if self.reagents:
            out["reagents"] = list(self.reagents)
        if self.arrow_type != "single":
            out["arrow_type"] = self.arrow_type
        if self.species:
            out["species"] = [sp.to_dict() for sp in self.species]
        if self.coupling_mode and self.coupling_mode != "auto":
            out["coupling_mode"] = self.coupling_mode
        return out


@dataclass
class CatalyticCycleIR:
    """催化循环与环形反应机理中间表示（兼容单循环、环外副平衡与双循环协同拓扑）。"""

    nodes: list[CycleNodeIR] = field(default_factory=list)
    edges: list[CycleEdgeIR] = field(default_factory=list)
    direction: str = "cw"
    title: str = ""
    center_label: str = ""
    style: str = ""
    revision_of: str = ""
    center_sublabel: str = ""
    off_cycle: list[OffCycleBranchIR] = field(default_factory=list)
    cycles: list[CycleSubLoopIR] = field(default_factory=list)
    bridges: list[CycleBridgeIR] = field(default_factory=list)
    color_cycles: bool = False

    @property
    def is_dual(self) -> bool:
        return len(self.cycles) >= 2

    def validate(self) -> None:
        self.direction = normalize_cycle_direction(self.direction)
        self.color_cycles = _parse_bool_flag(self.color_cycles, False)
        for attr in ("title", "center_label", "center_sublabel", "style"):
            val = getattr(self, attr)
            if not isinstance(val, str):
                raise IRValidationError(f"{attr} 必须为字符串，收到 {type(val).__name__}")
            cleaned = clean_cycle_meta_label(val) if attr in ("title", "center_label", "center_sublabel") else val.strip()
            setattr(self, attr, cleaned)
        self.revision_of = str(self.revision_of or "").strip()

        if not isinstance(self.cycles, list):
            raise IRValidationError(f"cycles 必须为列表，收到 {type(self.cycles).__name__}")
        if not isinstance(self.bridges, list):
            raise IRValidationError(f"bridges 必须为列表，收到 {type(self.bridges).__name__}")
        if not isinstance(self.off_cycle, list):
            raise IRValidationError(f"off_cycle 必须为列表，收到 {type(self.off_cycle).__name__}")

        if self.cycles:
            if len(self.cycles) > 2:
                raise IRValidationError(f"双催化循环最多支持 2 个子环，当前收到 {len(self.cycles)} 个")
            if len(self.cycles) == 1:
                if self.nodes:
                    raise IRValidationError("不能同时提供单环 nodes 与单个子环 cycles")
                sub = self.cycles[0]
                self.nodes = list(sub.nodes)
                self.edges = list(sub.edges)
                self.direction = normalize_cycle_direction(sub.direction)
                if not self.center_label and sub.center_label:
                    self.center_label = sub.center_label
                if not self.center_sublabel and sub.center_sublabel:
                    self.center_sublabel = sub.center_sublabel
                self.off_cycle = list(sub.off_cycle) + list(self.off_cycle)
                self.cycles = []
            else:
                seen_ids: set[str] = set()
                id_map: dict[str, int] = {}
                for idx, sub in enumerate(self.cycles):
                    if not sub.id.strip():
                        sub.id = f"cycle_{idx + 1}"
                    sub.validate(min_nodes=2)
                    low_id = sub.id.lower()
                    if low_id in seen_ids:
                        raise IRValidationError(f"双循环子环 id 重复：{sub.id!r}")
                    seen_ids.add(low_id)
                    id_map[low_id] = idx
                    if sub.center_label:
                        id_map.setdefault(sub.center_label.lower(), idx)

                def _resolve_cycle_idx(ref: int | str, field_name: str) -> int:
                    if isinstance(ref, int):
                        if 0 <= ref < len(self.cycles):
                            return ref
                        raise IRValidationError(
                            f"bridge.{field_name} 索引 {ref} 超出子环范围 [0, {len(self.cycles) - 1}]"
                        )
                    key = str(ref).strip().lower()
                    if key in id_map:
                        return id_map[key]
                    raise IRValidationError(f"bridge.{field_name} 未匹配到子环 {ref!r}")

                for br in self.bridges:
                    br.validate()
                    fc = _resolve_cycle_idx(br.from_cycle, "from_cycle")
                    tc = _resolve_cycle_idx(br.to_cycle, "to_cycle")
                    if fc == tc:
                        raise IRValidationError(f"桥接起点与终点不能为同一子环 ({br.from_cycle!r})")
                    br.from_cycle = fc
                    br.to_cycle = tc
                    src_loop = self.cycles[fc]
                    dst_loop = self.cycles[tc]
                    if br.from_node is not None:
                        br.from_node = _resolve_node_ref(br.from_node, src_loop.nodes, "bridge.from_node")
                    if br.to_node is not None:
                        br.to_node = _resolve_node_ref(br.to_node, dst_loop.nodes, "bridge.to_node")
                    if br.from_edge is not None and not (0 <= br.from_edge < len(src_loop.edges)):
                        raise IRValidationError(
                            f"bridge.from_edge 索引 {br.from_edge} 超出范围 [0, {len(src_loop.edges) - 1}]"
                        )
                    if br.to_edge is not None and not (0 <= br.to_edge < len(dst_loop.edges)):
                        raise IRValidationError(
                            f"bridge.to_edge 索引 {br.to_edge} 超出范围 [0, {len(dst_loop.edges) - 1}]"
                        )
                return

        # 单催化循环模式（100% 保持既有 ISSUE-007 规则）
        if self.bridges:
            raise IRValidationError("单催化循环不支持 bridges，请通过 cycles 定义双催化循环")
        if not isinstance(self.nodes, list) or len(self.nodes) < 3:
            cnt = len(self.nodes) if isinstance(self.nodes, list) else 0
            raise IRValidationError(f"催化循环至少需要 3 个节点，当前仅 {cnt} 个")
        for n in self.nodes:
            n.validate()

        if not isinstance(self.edges, list):
            raise IRValidationError(f"edges 必须为列表，收到 {type(self.edges).__name__}")
        if not self.edges:
            self.edges = [CycleEdgeIR() for _ in range(len(self.nodes))]
        elif len(self.edges) != len(self.nodes):
            raise IRValidationError(
                f"催化循环边数 ({len(self.edges)}) 必须与节点数 ({len(self.nodes)}) 一致"
            )
        for e in self.edges:
            e.validate()

        for br in self.off_cycle:
            br.validate()
            br.node_index = _resolve_node_ref(br.node_index, self.nodes, "off_cycle.node_index")

    @classmethod
    def from_dict(cls, d: dict) -> "CatalyticCycleIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"CatalyticCycleIR 必须为字典，收到 {type(d).__name__}")

        raw_cycles = d.get("cycles")
        raw_bridges = d.get("bridges")
        bridges: list[CycleBridgeIR] = []
        if raw_bridges is not None:
            if isinstance(raw_bridges, dict):
                bridges = [CycleBridgeIR.from_dict(raw_bridges)]
            elif isinstance(raw_bridges, (list, tuple)):
                bridges = [CycleBridgeIR.from_dict(item) for item in raw_bridges]
            else:
                raise IRValidationError("bridges 必须为数组")

        if raw_cycles is not None:
            if not isinstance(raw_cycles, (list, tuple)):
                raise IRValidationError("cycles 必须为数组")
            if len(raw_cycles) > 0:
                cycles = [CycleSubLoopIR.from_dict(item, min_nodes=2) for item in raw_cycles]
                raw_nodes = d.get("nodes")
                nodes: list[CycleNodeIR] = []
                inline_off: list[OffCycleBranchIR] = []
                if isinstance(raw_nodes, (list, tuple)) and raw_nodes:
                    nodes, inline_off = _parse_nodes_with_inline_off_cycle(raw_nodes)
                off_cycle = inline_off + _parse_off_cycle_list(d.get("off_cycle"))
                ir = cls(
                    nodes=nodes,
                    edges=[],
                    direction=d.get("direction") if d.get("direction") is not None else "cw",
                    title=str(d.get("title") or "").strip(),
                    center_label=str(d.get("center_label") or "").strip(),
                    center_sublabel=str(d.get("center_sublabel") or "").strip(),
                    style=str(d.get("style") or "").strip(),
                    revision_of=str(d.get("revision_of") or "").strip(),
                    off_cycle=off_cycle,
                    cycles=cycles,
                    bridges=bridges,
                    color_cycles=_parse_bool_flag(d.get("color_cycles"), False),
                )
                ir.validate()
                return ir

        raw_nodes = d.get("nodes")
        if not isinstance(raw_nodes, (list, tuple)):
            raise IRValidationError("催化循环缺少 nodes 数组")
        nodes, inline_off = _parse_nodes_with_inline_off_cycle(raw_nodes)
        raw_edges = d.get("edges")
        edges: list[CycleEdgeIR] = []
        if raw_edges is not None:
            if not isinstance(raw_edges, (list, tuple)):
                raise IRValidationError("edges 必须为数组")
            edges = [CycleEdgeIR.from_dict(item) for item in raw_edges]
        off_cycle = inline_off + _parse_off_cycle_list(d.get("off_cycle"))
        ir = cls(
            nodes=nodes,
            edges=edges,
            direction=d.get("direction") if d.get("direction") is not None else "cw",
            title=str(d.get("title") or "").strip(),
            center_label=str(d.get("center_label") or "").strip(),
            center_sublabel=str(d.get("center_sublabel") or "").strip(),
            style=str(d.get("style") or "").strip(),
            revision_of=str(d.get("revision_of") or "").strip(),
            off_cycle=off_cycle,
            cycles=[],
            bridges=bridges,
            color_cycles=_parse_bool_flag(d.get("color_cycles"), False),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        if self.is_dual:
            out: dict[str, Any] = {
                "cycles": [c.to_dict() for c in self.cycles],
            }
            if self.bridges:
                out["bridges"] = [b.to_dict() for b in self.bridges]
            if self.title:
                out["title"] = self.title
            if self.center_label:
                out["center_label"] = self.center_label
            if self.center_sublabel:
                out["center_sublabel"] = self.center_sublabel
            if self.style:
                out["style"] = self.style
            if self.revision_of:
                out["revision_of"] = self.revision_of
            if self.color_cycles:
                out["color_cycles"] = True
            return out

        out = {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "direction": self.direction,
        }
        if self.title:
            out["title"] = self.title
        if self.center_label:
            out["center_label"] = self.center_label
        if self.center_sublabel:
            out["center_sublabel"] = self.center_sublabel
        if self.off_cycle:
            out["off_cycle"] = [oc.to_dict() for oc in self.off_cycle]
        if self.style:
            out["style"] = self.style
        if self.revision_of:
            out["revision_of"] = self.revision_of
        if self.color_cycles:
            out["color_cycles"] = True
        return out


def cycle_from_plan(plan: dict) -> CatalyticCycleIR | None:
    """从 agent.plan() 输出字典中提取 CatalyticCycleIR。"""
    if not isinstance(plan, dict):
        return None
    top_rev = str(plan.get("revision_of") or "").strip()
    if isinstance(plan.get("draw_catalytic_cycle"), dict):
        d = dict(plan["draw_catalytic_cycle"])
        if top_rev and not d.get("revision_of"):
            d["revision_of"] = top_rev
        return CatalyticCycleIR.from_dict(d)
    if isinstance(plan.get("catalytic_cycle"), dict):
        d = dict(plan["catalytic_cycle"])
        if top_rev and not d.get("revision_of"):
            d["revision_of"] = top_rev
        return CatalyticCycleIR.from_dict(d)
    if plan.get("action") == "draw_catalytic_cycle":
        return CatalyticCycleIR.from_dict(plan)
    return None


PATCH_OPS: tuple[str, ...] = ("replace_fragment", "update_text", "resize_arrow")
ARROW_ANCHORS: tuple[str, ...] = ("center", "tail", "head")
HISTORY_ACTIONS: tuple[str, ...] = ("undo", "redo", "list")


@dataclass
class PatchOperationIR:
    """单条差量局部修改指令中间表示。"""

    op: str
    target_id: str = ""
    target_index: int | None = None
    target_text: str = ""
    target_name: str = ""
    target_smiles: str = ""
    new_smiles: str = ""
    new_name: str = ""
    new_label: str = ""
    old_text: str = ""
    new_text: str = ""
    format_formulas: bool = True
    scale: float | None = None
    length_pt: float | None = None
    delta_pt: float | None = None
    anchor: str = "center"

    def validate(self) -> None:
        if not isinstance(self.op, str) or not self.op.strip():
            raise IRValidationError("PatchOperationIR 缺少 op")
        op = self.op.strip().lower()
        if op not in PATCH_OPS:
            raise IRValidationError(f"不支持的局部操作 {self.op!r}，可选值：{', '.join(PATCH_OPS)}")
        self.op = op

        for attr in (
            "target_id", "target_text", "target_name", "target_smiles",
            "new_smiles", "new_name", "new_label", "old_text", "new_text",
        ):
            val = getattr(self, attr)
            if not isinstance(val, str):
                raise IRValidationError(f"{attr} 必须为字符串，收到 {type(val).__name__}")
            setattr(self, attr, val.strip())

        if self.target_index is not None:
            if isinstance(self.target_index, bool) or not isinstance(self.target_index, int) or self.target_index < 1:
                raise IRValidationError(f"target_index 必须为 >= 1 的整数，收到 {self.target_index!r}")

        self.format_formulas = bool(self.format_formulas)

        if not isinstance(self.anchor, str):
            raise IRValidationError(f"anchor 必须为字符串，收到 {type(self.anchor).__name__}")
        anc = self.anchor.strip().lower() or "center"
        if anc not in ARROW_ANCHORS:
            raise IRValidationError(f"不支持的箭头锚点 {self.anchor!r}，可选值：{', '.join(ARROW_ANCHORS)}")
        self.anchor = anc

        if self.op == "replace_fragment":
            if not (self.new_smiles or self.new_name):
                raise IRValidationError("replace_fragment 必须提供 new_smiles 或 new_name")
        elif self.op == "update_text":
            if not self.new_text and not self.old_text:
                raise IRValidationError("update_text 必须提供 new_text")
        elif self.op == "resize_arrow":
            has_dim = False
            if self.scale is not None:
                if isinstance(self.scale, bool) or not isinstance(self.scale, (int, float)) or float(self.scale) <= 0:
                    raise IRValidationError(f"scale 必须为正数，收到 {self.scale!r}")
                self.scale = float(self.scale)
                has_dim = True
            if self.length_pt is not None:
                if isinstance(self.length_pt, bool) or not isinstance(self.length_pt, (int, float)) or float(self.length_pt) <= 0:
                    raise IRValidationError(f"length_pt 必须为正数，收到 {self.length_pt!r}")
                self.length_pt = float(self.length_pt)
                has_dim = True
            if self.delta_pt is not None:
                if isinstance(self.delta_pt, bool) or not isinstance(self.delta_pt, (int, float)) or float(self.delta_pt) == 0:
                    raise IRValidationError(f"delta_pt 必须为非零数值，收到 {self.delta_pt!r}")
                self.delta_pt = float(self.delta_pt)
                has_dim = True
            if not has_dim:
                raise IRValidationError("resize_arrow 必须提供 scale、length_pt 或 delta_pt")

    @classmethod
    def from_dict(cls, d: dict) -> "PatchOperationIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"PatchOperationIR 必须为字典，收到 {type(d).__name__}")
        raw_idx = d.get("target_index")
        ir = cls(
            op=str(d.get("op") or "").strip().lower(),
            target_id=str(d.get("target_id") or "").strip(),
            target_index=raw_idx,
            target_text=str(d.get("target_text") or "").strip(),
            target_name=str(d.get("target_name") or "").strip(),
            target_smiles=str(d.get("target_smiles") or "").strip(),
            new_smiles=str(d.get("new_smiles") or "").strip(),
            new_name=str(d.get("new_name") or "").strip(),
            new_label=str(d.get("new_label") or "").strip(),
            old_text=str(d.get("old_text") or "").strip(),
            new_text=str(d.get("new_text") or "").strip(),
            format_formulas=bool(d.get("format_formulas", True)),
            scale=d.get("scale"),
            length_pt=d.get("length_pt"),
            delta_pt=d.get("delta_pt"),
            anchor=str(d.get("anchor") or "center").strip().lower(),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op": self.op}
        for attr in (
            "target_id", "target_text", "target_name", "target_smiles",
            "new_smiles", "new_name", "new_label", "old_text", "new_text",
        ):
            val = getattr(self, attr)
            if val:
                out[attr] = val
        if self.target_index is not None:
            out["target_index"] = self.target_index
        if self.op == "update_text":
            out["format_formulas"] = self.format_formulas
        if self.op == "resize_arrow":
            out["anchor"] = self.anchor
            if self.scale is not None:
                out["scale"] = self.scale
            if self.length_pt is not None:
                out["length_pt"] = self.length_pt
            if self.delta_pt is not None:
                out["delta_pt"] = self.delta_pt
        return out


@dataclass
class EditCanvasIR:
    """对话式局部微调指令中间表示。"""

    operations: list[PatchOperationIR] = field(default_factory=list)
    use_selection: bool = True
    notes: str = ""

    def validate(self) -> None:
        if not isinstance(self.operations, list) or not self.operations:
            raise IRValidationError("EditCanvasIR 至少需要 1 条操作")
        for op in self.operations:
            op.validate()
        self.use_selection = bool(self.use_selection)
        if not isinstance(self.notes, str):
            raise IRValidationError(f"notes 必须为字符串，收到 {type(self.notes).__name__}")
        self.notes = self.notes.strip()

    @classmethod
    def from_dict(cls, d: dict) -> "EditCanvasIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"EditCanvasIR 必须为字典，收到 {type(d).__name__}")
        raw_ops = d.get("operations")
        if raw_ops is None and d.get("op"):
            raw_ops = [d]
        if not isinstance(raw_ops, (list, tuple)) or not raw_ops:
            raise IRValidationError("EditCanvasIR 缺少 operations 数组")
        ops = [PatchOperationIR.from_dict(item) for item in raw_ops]
        ir = cls(
            operations=ops,
            use_selection=bool(d.get("use_selection", True)),
            notes=str(d.get("notes") or "").strip(),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "operations": [op.to_dict() for op in self.operations],
            "use_selection": self.use_selection,
        }
        if self.notes:
            out["notes"] = self.notes
        return out


def edit_canvas_from_plan(plan: dict) -> EditCanvasIR | None:
    """从 agent.plan() 输出字典中提取 EditCanvasIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("edit_canvas"), dict):
        return EditCanvasIR.from_dict(plan["edit_canvas"])
    if plan.get("action") == "edit_canvas":
        return EditCanvasIR.from_dict(plan)
    return None


@dataclass
class HistoryControlIR:
    """自然语言多步撤销/重做/历史查看指令中间表示。"""

    action: str = "undo"
    steps: int = 1
    notes: str = ""

    def validate(self) -> None:
        if not isinstance(self.action, str) or not self.action.strip():
            raise IRValidationError("HistoryControlIR 缺少 action")
        act = self.action.strip().lower()
        if act not in HISTORY_ACTIONS:
            raise IRValidationError(f"不支持的历史操作 {self.action!r}，可选值：{', '.join(HISTORY_ACTIONS)}")
        self.action = act

        if isinstance(self.steps, bool) or not isinstance(self.steps, int):
            raise IRValidationError(f"steps 必须为整数，收到 {type(self.steps).__name__}")
        if self.action in ("undo", "redo") and self.steps < 1:
            raise IRValidationError(f"steps 必须 >= 1，收到 {self.steps}")
        if self.action == "list" and self.steps < 0:
            raise IRValidationError(f"steps 不能为负数，收到 {self.steps}")

        if not isinstance(self.notes, str):
            raise IRValidationError(f"notes 必须为字符串，收到 {type(self.notes).__name__}")
        self.notes = self.notes.strip()

    @classmethod
    def from_dict(cls, d: dict) -> "HistoryControlIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"HistoryControlIR 必须为字典，收到 {type(d).__name__}")
        raw_action = d.get("action")
        if raw_action == "history_control" and d.get("history_action"):
            raw_action = d.get("history_action")
        raw_steps = d.get("steps")
        if raw_steps is None:
            raw_steps = 0 if str(raw_action or "").strip().lower() == "list" else 1
        ir = cls(
            action=str(raw_action or "undo").strip().lower(),
            steps=raw_steps,
            notes=str(d.get("notes") or "").strip(),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"action": self.action, "steps": self.steps}
        if self.notes:
            out["notes"] = self.notes
        return out


def history_control_from_plan(plan: dict) -> HistoryControlIR | None:
    """从 agent.plan() 输出字典中提取 HistoryControlIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("history_control"), dict):
        return HistoryControlIR.from_dict(plan["history_control"])
    if plan.get("action") == "history_control":
        return HistoryControlIR.from_dict(plan)
    return None


# ------------------------------------------------------------ 反应机理与基元步 IR（ISSUE-013）

VALID_MECH_STAGE_KINDS = ("species", "ts", "resonance")
VALID_PARTIAL_BOND_KINDS = ("forming", "breaking", "partial")
VALID_MECH_ANNOT_SYMBOLS = (
    "plus_circle",
    "minus_circle",
    "delta_plus",
    "delta_minus",
    "radical",
    "ts",
)
VALID_MECH_LAYOUTS = ("linear", "branched", "gallery")
VALID_CURVED_ARROW_HEADS = ("full", "half_left", "half_right", "auto")
VALID_CURVED_ARROW_SIDES = ("auto", "left", "right", "up", "down", "above", "below")
VALID_CURVED_ENDPOINT_KINDS = ("atom", "bond")

_MECH_STAGE_KIND_ALIASES: dict[str, str] = {
    "species": "species",
    "intermediate": "species",
    "int": "species",
    "reactant": "species",
    "product": "species",
    "ts": "ts",
    "transition_state": "ts",
    "transition": "ts",
    "resonance": "resonance",
    "res": "resonance",
    "hybrid": "resonance",
}

_PARTIAL_BOND_ALIASES: dict[str, str] = {
    "forming": "forming",
    "form": "forming",
    "make": "forming",
    "breaking": "breaking",
    "break": "breaking",
    "cleaving": "breaking",
    "partial": "partial",
    "dash": "partial",
    "dashed": "partial",
}

_MECH_SYMBOL_ALIASES: dict[str, str] = {
    "plus_circle": "plus_circle",
    "\u2295": "plus_circle",
    "cation": "plus_circle",
    "(+)": "plus_circle",
    "minus_circle": "minus_circle",
    "\u2296": "minus_circle",
    "anion": "minus_circle",
    "(-)": "minus_circle",
    "delta_plus": "delta_plus",
    "\u03b4+": "delta_plus",
    "d+": "delta_plus",
    "delta+": "delta_plus",
    "delta_minus": "delta_minus",
    "\u03b4-": "delta_minus",
    "d-": "delta_minus",
    "delta-": "delta_minus",
    "radical": "radical",
    "\u2022": "radical",
    "dot": "radical",
    "ts": "ts",
    "ddagger": "ts",
    "\u2021": "ts",
}

_MECH_LAYOUT_ALIASES: dict[str, str] = {
    "linear": "linear",
    "line": "linear",
    "chain": "linear",
    "branched": "branched",
    "branch": "branched",
    "tree": "branched",
    "fork": "branched",
    "gallery": "gallery",
    "grid": "gallery",
    "row": "gallery",
    "showcase": "gallery",
}

_CURVED_ARROW_HEAD_ALIASES: dict[str, str] = {
    "full": "full",
    "double": "full",
    "two_electron": "full",
    "2e": "full",
    "normal": "full",
    "half_left": "half_left",
    "halfleft": "half_left",
    "fishhook_left": "half_left",
    "left": "half_left",
    "half_right": "half_right",
    "halfright": "half_right",
    "fishhook_right": "half_right",
    "right": "half_right",
    "auto": "auto",
    "half": "auto",
    "fishhook": "auto",
    "single_electron": "auto",
    "1e": "auto",
}

_CURVED_ARROW_SIDE_ALIASES: dict[str, str] = {
    "": "auto",
    "auto": "auto",
    "left": "left",
    "right": "right",
    "up": "up",
    "top": "up",
    "above": "above",
    "down": "down",
    "bottom": "down",
    "below": "below",
}


def normalize_curved_arrow_head(val: Any, *, electrons: int = 2) -> str:
    if val is None or str(val).strip() == "":
        return "full" if electrons == 2 else "auto"
    key = str(val).strip().lower().replace("-", "_").replace(" ", "_")
    if key in _CURVED_ARROW_HEAD_ALIASES:
        mapped = _CURVED_ARROW_HEAD_ALIASES[key]
        if electrons == 1 and mapped == "full":
            return "auto"
        return mapped
    raise IRValidationError(
        f"不支持的弯箭头头类型 {val!r}，可选值：{', '.join(VALID_CURVED_ARROW_HEADS)}"
    )


def normalize_curved_arrow_side(val: Any) -> str:
    key = str(val or "auto").strip().lower()
    if key in _CURVED_ARROW_SIDE_ALIASES:
        return _CURVED_ARROW_SIDE_ALIASES[key]
    raise IRValidationError(
        f"不支持的弯箭头弧向 {val!r}，可选值：{', '.join(VALID_CURVED_ARROW_SIDES)}"
    )


def _parse_bond_maps_pair(raw: Any, *, field_name: str = "bond_maps") -> tuple[int, int] | None:
    if raw is None or raw == "" or raw == []:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if s.lower().startswith("bond:"):
            s = s[5:].strip()
        parts = re.split(r"[\s,\-:;/]+", s)
        parts = [p for p in parts if p]
        if len(parts) != 2:
            raise IRValidationError(f"{field_name} 字符串格式无效：{raw!r}（示例：\"2-3\"）")
        a = _as_int_map(parts[0], field_name=field_name)
        b = _as_int_map(parts[1], field_name=field_name)
    elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
        a = _as_int_map(raw[0], field_name=field_name)
        b = _as_int_map(raw[1], field_name=field_name)
    else:
        raise IRValidationError(f"{field_name} 必须为两个原子映射号，收到 {raw!r}")
    if a < 1 or b < 1:
        raise IRValidationError(f"{field_name} 原子映射号必须 >= 1，收到 ({a}, {b})")
    if a == b:
        raise IRValidationError(f"{field_name} 两端映射号不能相同：{a}")
    return (a, b)


@dataclass
class CurvedArrowEndpointIR:
    """电子推动弯箭头的起止端点描述（支持 atom_map / bond_maps / SMARTS / 语义位点）。"""

    kind: str = "atom"
    atom_map: int = 0
    bond_maps: tuple[int, int] | None = None
    smarts: str = ""
    smarts_index: int = 0
    smarts_index2: int | None = None
    site: str = ""
    species_index: int | None = None
    occurrence: int = 0

    def validate(self) -> None:
        self.kind = str(self.kind or "").strip().lower()
        if self.bond_maps is not None:
            self.bond_maps = _parse_bond_maps_pair(self.bond_maps)
            self.kind = "bond"
        elif self.smarts_index2 is not None:
            self.kind = "bond"
        elif not self.kind:
            self.kind = "atom"
        if self.kind not in VALID_CURVED_ENDPOINT_KINDS:
            raise IRValidationError(
                f"不支持的弯箭头端点类型 {self.kind!r}，可选值：{', '.join(VALID_CURVED_ENDPOINT_KINDS)}"
            )
        self.atom_map = _as_int_map(self.atom_map, field_name="curved_arrow.atom_map")
        if self.atom_map < 0:
            raise IRValidationError("curved_arrow.atom_map 不能为负数")
        self.smarts = str(self.smarts or "").strip()
        self.smarts_index = _as_int_map(self.smarts_index, field_name="curved_arrow.smarts_index")
        if self.smarts_index < 0:
            raise IRValidationError("curved_arrow.smarts_index 不能为负数")
        if self.smarts_index2 is not None:
            self.smarts_index2 = _as_int_map(self.smarts_index2, field_name="curved_arrow.smarts_index2")
            if self.smarts_index2 < 0 or self.smarts_index2 == self.smarts_index:
                raise IRValidationError("curved_arrow.smarts_index2 必须为非负整数且不同于 smarts_index")
        self.site = str(self.site or "").strip().lower().replace("-", "_").replace(" ", "_")
        if self.species_index is not None:
            self.species_index = _as_int_map(self.species_index, field_name="curved_arrow.species_index")
            if self.species_index < 0:
                raise IRValidationError("curved_arrow.species_index 不能为负数")
        self.occurrence = _as_int_map(self.occurrence, field_name="curved_arrow.occurrence")
        if self.occurrence < 0:
            raise IRValidationError("curved_arrow.occurrence 不能为负数")
        if not (self.atom_map > 0 or self.bond_maps is not None or self.smarts or self.site):
            raise IRValidationError("弯箭头端点必须至少提供 atom_map、bond_maps、smarts 或 site 之一")

    @classmethod
    def from_any(cls, raw: Any) -> "CurvedArrowEndpointIR":
        if isinstance(raw, cls):
            raw.validate()
            return raw
        if isinstance(raw, bool):
            raise IRValidationError("弯箭头端点不能为布尔值")
        if isinstance(raw, int):
            obj = cls(kind="atom", atom_map=raw)
            obj.validate()
            return obj
        if isinstance(raw, (list, tuple)):
            pair = _parse_bond_maps_pair(raw)
            obj = cls(kind="bond", bond_maps=pair)
            obj.validate()
            return obj
        if isinstance(raw, str):
            s = raw.strip()
            if not s:
                raise IRValidationError("弯箭头端点不能为空字符串")
            if re.fullmatch(r"\d+", s):
                obj = cls(kind="atom", atom_map=int(s))
            elif re.fullmatch(r"(?:bond:)?\d+\s*[-,:;/]\s*\d+", s, re.IGNORECASE):
                obj = cls(kind="bond", bond_maps=_parse_bond_maps_pair(s))
            elif any(ch in s for ch in ("[", "]", "=", "#", "(", ")")):
                obj = cls(kind="atom", smarts=s)
            else:
                obj = cls(kind="atom", site=s)
            obj.validate()
            return obj
        if isinstance(raw, dict):
            raw_bond = raw.get("bond_maps")
            if raw_bond is None:
                raw_bond = raw.get("bond")
            if raw_bond is None and raw.get("a_map") is not None and raw.get("b_map") is not None:
                raw_bond = (raw.get("a_map"), raw.get("b_map"))
            raw_amap = raw.get("atom_map", raw.get("map", 0))
            raw_sp = raw.get("species_index")
            raw_idx2 = raw.get("smarts_index2", raw.get("smarts_b"))
            raw_kind = raw.get("kind") or ("bond" if (raw_bond is not None or raw_idx2 is not None) else "atom")
            obj = cls(
                kind=str(raw_kind),
                atom_map=0 if raw_amap is None else raw_amap,
                bond_maps=_parse_bond_maps_pair(raw_bond) if raw_bond is not None else None,
                smarts=str(raw.get("smarts") or raw.get("pattern") or "").strip(),
                smarts_index=0 if raw.get("smarts_index") is None else raw.get("smarts_index"),
                smarts_index2=None if raw_idx2 is None else raw_idx2,
                site=str(raw.get("site") or raw.get("role") or "").strip(),
                species_index=None if raw_sp is None else raw_sp,
                occurrence=0 if raw.get("occurrence") is None else raw.get("occurrence"),
            )
            obj.validate()
            return obj
        raise IRValidationError(f"弯箭头端点格式无效：{raw!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.kind != "atom":
            out["kind"] = self.kind
        if self.atom_map:
            out["atom_map"] = self.atom_map
        if self.bond_maps is not None:
            out["bond_maps"] = list(self.bond_maps)
        if self.smarts:
            out["smarts"] = self.smarts
        if self.smarts_index:
            out["smarts_index"] = self.smarts_index
        if self.smarts_index2 is not None:
            out["smarts_index2"] = self.smarts_index2
        if self.site:
            out["site"] = self.site
        if self.species_index is not None:
            out["species_index"] = self.species_index
        if self.occurrence:
            out["occurrence"] = self.occurrence
        return out


@dataclass
class CurvedArrowIR:
    """机理阶段内的电子推动弯箭头（双电子全箭头 / 单电子鱼钩半箭头）。"""

    from_ep: CurvedArrowEndpointIR
    to_ep: CurvedArrowEndpointIR
    electrons: int = 2
    arrow_head: str = "full"
    side: str = "auto"
    curvature: float | None = None
    label: str = ""

    def validate(self) -> None:
        self.from_ep.validate()
        self.to_ep.validate()
        if isinstance(self.electrons, bool):
            raise IRValidationError("curved_arrow.electrons 不能为布尔值")
        try:
            self.electrons = int(self.electrons)
        except (TypeError, ValueError) as e:
            raise IRValidationError(f"curved_arrow.electrons 必须为 1 或 2，收到 {self.electrons!r}") from e
        if self.electrons not in (1, 2):
            raise IRValidationError(f"curved_arrow.electrons 必须为 1（单电子鱼钩）或 2（双电子全箭头），收到 {self.electrons}")
        self.arrow_head = normalize_curved_arrow_head(self.arrow_head, electrons=self.electrons)
        if self.arrow_head in ("half_left", "half_right"):
            self.electrons = 1
        self.side = normalize_curved_arrow_side(self.side)
        if self.curvature is not None:
            if isinstance(self.curvature, bool) or not isinstance(self.curvature, (int, float)):
                raise IRValidationError(f"curved_arrow.curvature 必须为数值，收到 {self.curvature!r}")
            cval = float(self.curvature)
            if not (0.12 <= cval <= 1.2):
                raise IRValidationError(f"curved_arrow.curvature 必须在 [0.12, 1.2] 范围内，收到 {self.curvature!r}")
            self.curvature = cval
        self.label = str(self.label or "").strip()

    @classmethod
    def from_any(cls, raw: Any) -> "CurvedArrowIR":
        if isinstance(raw, cls):
            raw.validate()
            return raw
        if not isinstance(raw, dict):
            raise IRValidationError(f"curved_arrows 条目必须为字典，收到 {type(raw).__name__}")
        raw_from = raw.get("from")
        if raw_from is None:
            raw_from = raw.get("from_ep", raw.get("src", raw.get("source", raw.get("start"))))
        raw_to = raw.get("to")
        if raw_to is None:
            raw_to = raw.get("to_ep", raw.get("dst", raw.get("target", raw.get("end"))))
        if raw_from is None or raw_to is None:
            raise IRValidationError("curved_arrows 条目必须同时提供 from 与 to 端点")
        raw_head = raw.get("arrow_head", raw.get("head", raw.get("arrowhead")))
        raw_e = raw.get("electrons", raw.get("electron_count"))
        if raw_e is None:
            kind_str = str(raw.get("kind") or raw.get("type") or "").strip().lower()
            head_str = str(raw_head or "").strip().lower()
            if kind_str in ("1e", "single", "single_electron", "fishhook", "half", "radical") or head_str in (
                "half_left", "halfleft", "half_right", "halfright", "half", "fishhook", "fishhook_left", "fishhook_right"
            ):
                raw_e = 1
            else:
                raw_e = 2
        try:
            e_int = int(raw_e)
        except (TypeError, ValueError):
            e_int = 2
        if raw_head is None:
            raw_head = "full" if e_int == 2 else "auto"
        obj = cls(
            from_ep=CurvedArrowEndpointIR.from_any(raw_from),
            to_ep=CurvedArrowEndpointIR.from_any(raw_to),
            electrons=raw_e,
            arrow_head=raw_head,
            side=raw.get("side") or raw.get("arc_side") or "auto",
            curvature=raw.get("curvature"),
            label=str(raw.get("label") or "").strip(),
        )
        obj.validate()
        return obj

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "from": self.from_ep.to_dict(),
            "to": self.to_ep.to_dict(),
            "electrons": self.electrons,
            "arrow_head": self.arrow_head,
        }
        if self.side and self.side != "auto":
            out["side"] = self.side
        if self.curvature is not None:
            out["curvature"] = self.curvature
        if self.label:
            out["label"] = self.label
        return out


def normalize_mech_stage_kind(val: Any) -> str:
    s = str(val or "species").strip().lower()
    if s in _MECH_STAGE_KIND_ALIASES:
        return _MECH_STAGE_KIND_ALIASES[s]
    raise IRValidationError(
        f"不支持的机理阶段类型 {val!r}，可选值：{', '.join(VALID_MECH_STAGE_KINDS)}"
    )


def normalize_partial_bond_kind(val: Any) -> str:
    s = str(val or "partial").strip().lower()
    if s in _PARTIAL_BOND_ALIASES:
        return _PARTIAL_BOND_ALIASES[s]
    raise IRValidationError(
        f"不支持的虚键类型 {val!r}，可选值：{', '.join(VALID_PARTIAL_BOND_KINDS)}"
    )


def normalize_mech_symbol(val: Any) -> str:
    raw = str(val or "").strip()
    low = raw.lower()
    if raw in _MECH_SYMBOL_ALIASES:
        return _MECH_SYMBOL_ALIASES[raw]
    if low in _MECH_SYMBOL_ALIASES:
        return _MECH_SYMBOL_ALIASES[low]
    raise IRValidationError(
        f"不支持的机理符号 {val!r}，可选值：{', '.join(VALID_MECH_ANNOT_SYMBOLS)}"
    )


VALID_CHARGE_STYLES: tuple[str, ...] = ("superscript", "circled")

_CHARGE_STYLE_ALIASES: dict[str, str] = {
    "": "",
    "auto": "",
    "default": "",
    "superscript": "superscript",
    "bare": "superscript",
    "plain": "superscript",
    "circled": "circled",
    "circle": "circled",
}


def normalize_charge_style(val: Any) -> str:
    """规范化电荷样式：""（继承预设默认 superscript）、"superscript" 或 "circled"。"""
    if val is None:
        return ""
    if not isinstance(val, str):
        raise IRValidationError(f"charge_style 必须为字符串，收到 {type(val).__name__}")
    s = val.strip().lower()
    if s in _CHARGE_STYLE_ALIASES:
        return _CHARGE_STYLE_ALIASES[s]
    raise IRValidationError(
        f"不支持的电荷样式 {val!r}，可选值：{', '.join(VALID_CHARGE_STYLES)}"
    )


def normalize_mech_layout(val: Any) -> str:
    s = str(val or "linear").strip().lower()
    if s in _MECH_LAYOUT_ALIASES:
        return _MECH_LAYOUT_ALIASES[s]
    raise IRValidationError(
        f"不支持的机理布局模式 {val!r}，可选值：{', '.join(VALID_MECH_LAYOUTS)}"
    )


def _as_int_map(val: Any, *, field_name: str) -> int:
    if isinstance(val, bool):
        raise IRValidationError(f"{field_name} 必须为整数")
    try:
        num = int(val)
    except (TypeError, ValueError) as e:
        raise IRValidationError(f"{field_name} 必须为整数，收到 {val!r}") from e
    return num


@dataclass
class PartialBondIR:
    """过渡态中按 SMILES atom_map 定位的虚线部分成键/断键。"""

    a_map: int
    b_map: int
    kind: str = "partial"
    species_index: int = 0

    def validate(self) -> None:
        self.a_map = _as_int_map(self.a_map, field_name="partial_bonds.a_map")
        self.b_map = _as_int_map(self.b_map, field_name="partial_bonds.b_map")
        if self.a_map < 1 or self.b_map < 1:
            raise IRValidationError(f"partial_bonds 原子映射号必须 >= 1，收到 ({self.a_map}, {self.b_map})")
        if self.a_map == self.b_map:
            raise IRValidationError(f"partial_bonds 两端映射号不能相同：{self.a_map}")
        self.kind = normalize_partial_bond_kind(self.kind)
        self.species_index = _as_int_map(self.species_index, field_name="partial_bonds.species_index")
        if self.species_index < 0:
            raise IRValidationError("partial_bonds.species_index 不能为负数")

    @classmethod
    def from_any(cls, raw: Any) -> "PartialBondIR":
        if isinstance(raw, cls):
            raw.validate()
            return raw
        if isinstance(raw, (list, tuple)):
            if len(raw) < 2:
                raise IRValidationError(f"partial_bonds 列表项至少需要 2 个原子映射号，收到 {raw!r}")
            kind = raw[2] if len(raw) >= 3 and raw[2] is not None else "partial"
            sp_idx = raw[3] if len(raw) >= 4 and raw[3] is not None else 0
            obj = cls(a_map=raw[0], b_map=raw[1], kind=kind, species_index=sp_idx)
            obj.validate()
            return obj
        if isinstance(raw, dict):
            atoms = raw.get("atoms")
            if isinstance(atoms, (list, tuple)) and len(atoms) >= 2:
                a_raw, b_raw = atoms[0], atoms[1]
            else:
                a_raw = raw.get("a_map", raw.get("from_map", raw.get("a")))
                b_raw = raw.get("b_map", raw.get("to_map", raw.get("b")))
            obj = cls(
                a_map=a_raw,
                b_map=b_raw,
                kind=raw.get("kind") or raw.get("type") or "partial",
                species_index=raw.get("species_index", 0) or 0,
            )
            obj.validate()
            return obj
        raise IRValidationError(f"partial_bonds 条目格式无效：{raw!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "a_map": self.a_map,
            "b_map": self.b_map,
            "kind": self.kind,
        }
        if self.species_index:
            out["species_index"] = self.species_index
        return out


@dataclass
class MechAnnotationIR:
    """机理原语符号标注（⊕/⊖/δ+/δ-/•/‡），支持按 atom_map 定位原子。"""

    symbol: str
    atom_map: int = 0
    species_index: int = 0
    position: str = "auto"

    def validate(self) -> None:
        self.symbol = normalize_mech_symbol(self.symbol)
        self.atom_map = _as_int_map(self.atom_map, field_name="annotations.atom_map")
        if self.atom_map < 0:
            raise IRValidationError("annotations.atom_map 不能为负数")
        self.species_index = _as_int_map(self.species_index, field_name="annotations.species_index")
        if self.species_index < 0:
            raise IRValidationError("annotations.species_index 不能为负数")
        self.position = str(self.position or "auto").strip().lower() or "auto"

    @classmethod
    def from_any(cls, raw: Any) -> "MechAnnotationIR":
        if isinstance(raw, cls):
            raw.validate()
            return raw
        if isinstance(raw, str):
            obj = cls(symbol=raw)
            obj.validate()
            return obj
        if isinstance(raw, dict):
            sym = raw.get("symbol", raw.get("kind", raw.get("type")))
            amap = raw.get("atom_map", raw.get("map", 0))
            sp_idx = raw.get("species_index", 0)
            pos = raw.get("position", "auto")
            obj = cls(
                symbol=sym,
                atom_map=0 if amap is None else amap,
                species_index=0 if sp_idx is None else sp_idx,
                position=str(pos or "auto"),
            )
            obj.validate()
            return obj
        raise IRValidationError(f"annotations 条目格式无效：{raw!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"symbol": self.symbol}
        if self.atom_map:
            out["atom_map"] = self.atom_map
        if self.species_index:
            out["species_index"] = self.species_index
        if self.position and self.position != "auto":
            out["position"] = self.position
        return out


@dataclass
class MechStageIR:
    """机理图中的单个基元节点（普通物种/中间体、过渡态 [ ... ]‡、共振杂化 [ A ↔ B ] 或配位/构象模板）。"""

    id: str = ""
    kind: str = "species"
    species: list[SpeciesIR] = field(default_factory=list)
    label: str = ""
    sublabel: str = ""
    partial_bonds: list[PartialBondIR] = field(default_factory=list)
    annotations: list[MechAnnotationIR] = field(default_factory=list)
    curved_arrows: list[CurvedArrowIR] = field(default_factory=list)
    bracket_charge: str = ""
    show_formal_charges: bool = True
    show_radicals: bool = True
    coord_template: str = ""
    template_params: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        self.id = str(self.id or "").strip()
        self.kind = normalize_mech_stage_kind(self.kind)
        raw_tpl = str(self.coord_template or "").strip()
        if raw_tpl:
            norm_tpl = normalize_coord_template(raw_tpl)
            if not norm_tpl:
                raise IRValidationError(
                    f"不支持的配位/构象模板 {raw_tpl!r}，可选值：{', '.join(VALID_COORD_TEMPLATES)}"
                )
            self.coord_template = norm_tpl
            if not isinstance(self.template_params, dict):
                raise IRValidationError("stage.template_params 必须为字典")
            if not self.species:
                self.species = [
                    SpeciesIR(
                        name=self.label or norm_tpl,
                        coord_template=norm_tpl,
                        template_params=dict(self.template_params),
                    )
                ]
        else:
            self.coord_template = ""
        if not self.species:
            raise IRValidationError(f"机理阶段 {self.id or self.kind!r} 至少需要包含 1 个物种")
        for sp in self.species:
            sp.validate()
        if self.kind == "resonance" and len(self.species) < 2:
            raise IRValidationError(f"共振结构阶段 {self.id or 'resonance'!r} 至少需要包含 2 个共振贡献式")
        for pb in self.partial_bonds:
            pb.validate()
        for an in self.annotations:
            an.validate()
        for ca in self.curved_arrows:
            ca.validate()
        self.label = str(self.label or "").strip()
        self.sublabel = str(self.sublabel or "").strip()
        self.bracket_charge = str(self.bracket_charge or "").strip()

    @classmethod
    def from_dict(cls, d: dict) -> "MechStageIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"MechStageIR 必须为字典，收到 {type(d).__name__}")
        raw_tpl = str(d.get("coord_template") or "").strip()
        raw_tp = d.get("template_params")
        if raw_tp is None:
            tp: dict[str, Any] = {}
        elif isinstance(raw_tp, dict):
            tp = dict(raw_tp)
        else:
            raise IRValidationError(f"stage.template_params 必须为字典，收到 {type(raw_tp).__name__}")
        raw_species = d.get("species")
        if raw_species is None:
            if raw_tpl:
                raw_species = [{
                    "name": d.get("name", "") or d.get("label", ""),
                    "coord_template": raw_tpl,
                    "template_params": dict(tp),
                }]
            elif any(d.get(k) for k in ("name", "smiles", "label")):
                raw_species = [{
                    "name": d.get("name", ""),
                    "smiles": d.get("smiles", ""),
                    "label": d.get("label", ""),
                    "sublabel": d.get("sublabel", ""),
                    "placeholder": d.get("placeholder", False),
                }]
            else:
                raw_species = []
        elif isinstance(raw_species, (dict, str)):
            raw_species = [raw_species]
        if not isinstance(raw_species, list):
            raise IRValidationError("stage.species 必须为列表")

        species = [_species_from_any(item) for item in raw_species]
        raw_pbs = d.get("partial_bonds") or []
        if isinstance(raw_pbs, dict):
            raw_pbs = [raw_pbs]
        if not isinstance(raw_pbs, list):
            raise IRValidationError("stage.partial_bonds 必须为列表")
        pbs = [PartialBondIR.from_any(x) for x in raw_pbs]

        raw_ann = d.get("annotations") or []
        if isinstance(raw_ann, (dict, str)):
            raw_ann = [raw_ann]
        if not isinstance(raw_ann, list):
            raise IRValidationError("stage.annotations 必须为列表")
        ann = [MechAnnotationIR.from_any(x) for x in raw_ann]

        raw_ca = d.get("curved_arrows") or []
        if isinstance(raw_ca, dict):
            raw_ca = [raw_ca]
        if not isinstance(raw_ca, list):
            raise IRValidationError("stage.curved_arrows 必须为列表")
        curved_arrows = [CurvedArrowIR.from_any(x) for x in raw_ca]

        st = cls(
            id=str(d.get("id") or "").strip(),
            kind=d.get("kind") or "species",
            species=species,
            label=str(d.get("label") or "").strip(),
            sublabel=str(d.get("sublabel") or "").strip(),
            partial_bonds=pbs,
            annotations=ann,
            curved_arrows=curved_arrows,
            bracket_charge=str(d.get("bracket_charge") or "").strip(),
            show_formal_charges=bool(d.get("show_formal_charges", True)),
            show_radicals=bool(d.get("show_radicals", True)),
            coord_template=raw_tpl,
            template_params=tp,
        )
        st.validate()
        return st

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "species": [s.to_dict() for s in self.species],
        }
        if self.label:
            out["label"] = self.label
        if self.sublabel:
            out["sublabel"] = self.sublabel
        if self.partial_bonds:
            out["partial_bonds"] = [pb.to_dict() for pb in self.partial_bonds]
        if self.annotations:
            out["annotations"] = [an.to_dict() for an in self.annotations]
        if self.curved_arrows:
            out["curved_arrows"] = [ca.to_dict() for ca in self.curved_arrows]
        if self.bracket_charge:
            out["bracket_charge"] = self.bracket_charge
        if not self.show_formal_charges:
            out["show_formal_charges"] = False
        if not self.show_radicals:
            out["show_radicals"] = False
        if self.coord_template:
            out["coord_template"] = self.coord_template
        if self.template_params:
            out["template_params"] = dict(self.template_params)
        return out


@dataclass
class MechArrowIR:
    """机理阶段之间的基元步有向连接箭头。"""

    from_stage: str
    to_stage: str
    arrow_type: str = "single"
    reagents_above: list[str] = field(default_factory=list)
    conditions_below: list[str] = field(default_factory=list)
    yield_text: str = ""
    branch: str = ""

    def validate(self) -> None:
        self.from_stage = str(self.from_stage or "").strip()
        self.to_stage = str(self.to_stage or "").strip()
        if not self.from_stage or not self.to_stage:
            raise IRValidationError("MechArrowIR 必须同时指定 from_stage 与 to_stage")
        if self.from_stage == self.to_stage:
            raise IRValidationError(f"MechArrowIR 不能自环指向同一阶段 {self.from_stage!r}")
        self.arrow_type = normalize_arrow_type(self.arrow_type)
        self.reagents_above = [str(x).strip() for x in self.reagents_above if str(x).strip()]
        self.conditions_below = [str(x).strip() for x in self.conditions_below if str(x).strip()]
        self.yield_text = normalize_yield(self.yield_text)
        self.branch = str(self.branch or "").strip().lower()

    @classmethod
    def from_dict(cls, d: dict) -> "MechArrowIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"MechArrowIR 必须为字典，收到 {type(d).__name__}")
        raw_from = d.get("from_stage", d.get("from", ""))
        raw_to = d.get("to_stage", d.get("to", ""))
        raw_above = d.get("reagents_above", d.get("above", d.get("reagents")))
        if raw_above is None and d.get("label"):
            raw_above = d.get("label")
        raw_below = d.get("conditions_below", d.get("below", d.get("conditions")))
        obj = cls(
            from_stage="" if raw_from is None else str(raw_from),
            to_stage="" if raw_to is None else str(raw_to),
            arrow_type=d.get("arrow_type") or "single",
            reagents_above=split_condition_items(raw_above),
            conditions_below=split_condition_items(raw_below),
            yield_text=str(d.get("yield") or d.get("yield_text") or "").strip(),
            branch=str(d.get("branch") or "").strip(),
        )
        obj.validate()
        return obj

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "from_stage": self.from_stage,
            "to_stage": self.to_stage,
            "arrow_type": self.arrow_type,
        }
        if self.reagents_above:
            out["reagents_above"] = list(self.reagents_above)
        if self.conditions_below:
            out["conditions_below"] = list(self.conditions_below)
        if self.yield_text:
            out["yield"] = self.yield_text
        if self.branch:
            out["branch"] = self.branch
        return out


@dataclass
class MechanismIR:
    """多步基元机理与原语排版中间表示。"""

    stages: list[MechStageIR]
    arrows: list[MechArrowIR] = field(default_factory=list)
    layout: str = "linear"
    title: str = ""
    style: str = ""
    charge_style: str = ""
    revision_of: str = ""
    expand_walden_3d: bool = False

    def validate(self) -> None:
        if not self.stages:
            raise IRValidationError("MechanismIR 至少需要包含 1 个阶段 (stages)")
        self.layout = normalize_mech_layout(self.layout)
        self.charge_style = normalize_charge_style(self.charge_style)

        seen_ids: set[str] = set()
        for idx, st in enumerate(self.stages):
            if not st.id:
                cand = f"s{idx + 1}"
                while cand in seen_ids:
                    cand = f"{cand}_"
                st.id = cand
            st.validate()
            if st.id in seen_ids:
                raise IRValidationError(f"MechanismIR 存在重复的阶段 ID: {st.id!r}")
            seen_ids.add(st.id)

        all_coord_stages = len(self.stages) >= 2 and all(
            bool(st.coord_template) or any(bool(sp.coord_template) for sp in st.species)
            for st in self.stages
        )
        if self.layout == "gallery":
            pass
        elif not self.arrows and all_coord_stages:
            self.layout = "gallery"
        elif not self.arrows and len(self.stages) >= 2:
            self.arrows = [
                MechArrowIR(from_stage=self.stages[i].id, to_stage=self.stages[i + 1].id)
                for i in range(len(self.stages) - 1)
            ]

        id_by_pos = {str(i): st.id for i, st in enumerate(self.stages)}
        out_deg: dict[str, int] = {st.id: 0 for st in self.stages}
        in_deg: dict[str, int] = {st.id: 0 for st in self.stages}
        for ar in self.arrows:
            if ar.from_stage not in seen_ids and ar.from_stage in id_by_pos:
                ar.from_stage = id_by_pos[ar.from_stage]
            if ar.to_stage not in seen_ids and ar.to_stage in id_by_pos:
                ar.to_stage = id_by_pos[ar.to_stage]
            ar.validate()
            if ar.from_stage not in seen_ids:
                raise IRValidationError(f"MechArrowIR 引用了不存在的源阶段 {ar.from_stage!r}")
            if ar.to_stage not in seen_ids:
                raise IRValidationError(f"MechArrowIR 引用了不存在的目标阶段 {ar.to_stage!r}")
            out_deg[ar.from_stage] += 1
            in_deg[ar.to_stage] += 1

        if any(v >= 2 for v in out_deg.values()) or any(v >= 2 for v in in_deg.values()):
            self.layout = "branched"

        self.title = str(self.title or "").strip()
        self.style = str(self.style or "").strip()
        self.revision_of = str(self.revision_of or "").strip().lstrip("#")
        self.expand_walden_3d = bool(self.expand_walden_3d)

    @classmethod
    def from_dict(cls, d: dict) -> "MechanismIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"MechanismIR 必须为字典，收到 {type(d).__name__}")
        raw_stages = d.get("stages")
        if isinstance(raw_stages, dict):
            raw_stages = [raw_stages]
        if not isinstance(raw_stages, list) or not raw_stages:
            raise IRValidationError("MechanismIR 缺少非空 stages 数组")
        stages = [MechStageIR.from_dict(st) for st in raw_stages]

        raw_arrows = d.get("arrows") or []
        if isinstance(raw_arrows, dict):
            raw_arrows = [raw_arrows]
        if not isinstance(raw_arrows, list):
            raise IRValidationError("MechanismIR.arrows 必须为数组")
        arrows = [MechArrowIR.from_dict(ar) for ar in raw_arrows]

        ir = cls(
            stages=stages,
            arrows=arrows,
            layout=d.get("layout") or "linear",
            title=str(d.get("title") or "").strip(),
            style=str(d.get("style") or "").strip(),
            charge_style=str(d.get("charge_style") or "").strip(),
            revision_of=str(d.get("revision_of") or "").strip().lstrip("#"),
            expand_walden_3d=_parse_bool_flag(d.get("expand_walden_3d"), False),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stages": [s.to_dict() for s in self.stages],
            "arrows": [a.to_dict() for a in self.arrows],
            "layout": self.layout,
        }
        if self.title:
            out["title"] = self.title
        if self.style:
            out["style"] = self.style
        if self.charge_style:
            out["charge_style"] = self.charge_style
        if self.revision_of:
            out["revision_of"] = self.revision_of
        if self.expand_walden_3d:
            out["expand_walden_3d"] = True
        return out


def mechanism_from_plan(plan: dict) -> MechanismIR | None:
    """从 agent.plan() 输出字典中提取 MechanismIR。"""
    if not isinstance(plan, dict):
        return None
    raw = None
    if isinstance(plan.get("draw_mechanism"), dict):
        raw = dict(plan["draw_mechanism"])
    elif isinstance(plan.get("mechanism"), dict):
        raw = dict(plan["mechanism"])
    elif plan.get("action") == "draw_mechanism" or "stages" in plan:
        raw = dict(plan)
    if raw is None:
        return None
    if plan.get("revision_of") and not raw.get("revision_of"):
        raw["revision_of"] = plan["revision_of"]
    return MechanismIR.from_dict(raw)
