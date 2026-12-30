"""化学物种与反应路线中间表示（SpeciesIR / ReactionStepIR / ReactionPathwayIR）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..coord_templates import VALID_COORD_TEMPLATES, normalize_coord_template
from .common import (
    IRValidationError,
    normalize_arrow_type,
    normalize_yield,
    split_condition_items,
)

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
    coeff: int = 1

    def validate(self) -> None:
        if isinstance(self.coeff, bool) or not isinstance(self.coeff, int) or self.coeff < 1:
            raise IRValidationError(f"化学计量系数 coeff 必须为正整数 (>= 1)，收到 {self.coeff!r}")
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
        raw_coeff: Any = None
        for k in ("coeff", "stoichiometry", "stoich", "count"):
            if k in d and d[k] is not None and d[k] != "":
                raw_coeff = d[k]
                break
        if raw_coeff is None:
            coeff_val = 1
        elif isinstance(raw_coeff, bool):
            raise IRValidationError(f"化学计量系数 coeff 必须为正整数 (>= 1)，收到 {raw_coeff!r}")
        elif isinstance(raw_coeff, int):
            coeff_val = raw_coeff
        elif isinstance(raw_coeff, str):
            try:
                coeff_val = int(raw_coeff.strip())
            except ValueError as exc:
                raise IRValidationError(f"化学计量系数 coeff 必须为正整数 (>= 1)，收到 {raw_coeff!r}") from exc
        else:
            raise IRValidationError(f"化学计量系数 coeff 必须为正整数 (>= 1)，收到 {raw_coeff!r}")
        return cls(
            name=str(d.get("name") or "").strip(),
            smiles=str(d.get("smiles") or "").strip(),
            label=str(d.get("label") or "").strip(),
            sublabel=str(d.get("sublabel") or "").strip(),
            placeholder=bool(d.get("placeholder", False)),
            coord_template=str(d.get("coord_template") or "").strip(),
            template_params=tp,
            coeff=coeff_val,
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
        if self.coeff != 1:
            out["coeff"] = int(self.coeff)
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
