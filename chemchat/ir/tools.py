"""期刊样式、底物拓展表、化学自检、SI 性质及导入/导出工具中间表示。"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from .common import IRValidationError, STYLE_SCOPES, _parse_bool_flag
from .manuscript_audit import MANUSCRIPT_AUDIT_MODES, ManuscriptAuditIR
from .reaction import ReactionStepIR
from .stoichiometry import STOICH_TABLE_FORMATS, StoichiometryIR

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
    """SI 理化性质一键标注 / 投料当量表 / 论文批量终审指令中间表示。"""

    scope: str = "auto"
    fields: list[str] = field(default_factory=lambda: list(DEFAULT_PROPERTY_FIELDS))
    adducts: list[str] = field(default_factory=lambda: ["[M+H]+"])
    ion_source: str = "ESI"
    annotate: bool = True
    table_format: str = "latex"
    mode: str = "si"
    stoichiometry: StoichiometryIR | None = None
    manuscript_audit: ManuscriptAuditIR | None = None

    def validate(self) -> None:
        if not isinstance(self.scope, str):
            raise IRValidationError(f"scope 必须为字符串，收到 {type(self.scope).__name__}")
        sc = self.scope.strip().lower() or "auto"
        if sc not in STYLE_SCOPES:
            raise IRValidationError(f"不支持的 scope {self.scope!r}，可选值：{', '.join(STYLE_SCOPES)}")
        self.scope = sc

        if not isinstance(self.mode, str):
            raise IRValidationError(f"mode 必须为字符串，收到 {type(self.mode).__name__}")
        md = self.mode.strip().lower() or "si"
        if md not in ("si", "stoichiometry", "manuscript_audit"):
            raise IRValidationError(
                f"不支持的 mode {self.mode!r}，可选值：si, stoichiometry, manuscript_audit"
            )
        self.mode = md

        self.annotate = bool(self.annotate)

        if self.mode == "manuscript_audit":
            if self.manuscript_audit is None:
                raise IRValidationError("mode='manuscript_audit' 时缺少 manuscript_audit 参数")
            if isinstance(self.manuscript_audit, dict):
                self.manuscript_audit = ManuscriptAuditIR.from_dict(self.manuscript_audit)
            elif isinstance(self.manuscript_audit, ManuscriptAuditIR):
                self.manuscript_audit.validate()
            else:
                raise IRValidationError(
                    f"manuscript_audit 必须为 ManuscriptAuditIR，收到 {type(self.manuscript_audit).__name__}"
                )
            self.fields = list(self.manuscript_audit.fields)
            self.adducts = list(self.manuscript_audit.adducts)
            self.ion_source = self.manuscript_audit.ion_source
            self.table_format = self.manuscript_audit.table_format
            return

        if self.mode == "stoichiometry":
            if self.stoichiometry is None:
                raise IRValidationError("mode='stoichiometry' 时缺少 stoichiometry 参数")
            if isinstance(self.stoichiometry, dict):
                self.stoichiometry = StoichiometryIR.from_dict(self.stoichiometry)
            elif isinstance(self.stoichiometry, StoichiometryIR):
                self.stoichiometry.validate()
            else:
                raise IRValidationError(f"stoichiometry 必须为 StoichiometryIR，收到 {type(self.stoichiometry).__name__}")
            self.stoichiometry.scope = self.scope
            self.stoichiometry.annotate = self.annotate
            if isinstance(self.table_format, str) and self.table_format.strip():
                tf_low = self.table_format.strip().lower()
                if tf_low in ("md", "markdown"):
                    self.table_format = "markdown"
                elif tf_low in ("word", "text", "plain"):
                    self.table_format = "plain"
                elif tf_low == "latex":
                    self.table_format = "latex"
                elif tf_low not in STOICH_TABLE_FORMATS:
                    raise IRValidationError(
                        f"不支持的 table_format {self.table_format!r}，可选值：{', '.join(STOICH_TABLE_FORMATS)}"
                    )
            self.stoichiometry.table_format = self.table_format
            return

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

        raw_mode = str(d.get("mode") or "").strip().lower()
        has_audit_keys = any(
            d.get(k) is not None for k in ("folder", "manuscript_dir", "manuscript_audit")
        )
        has_stoich_keys = any(
            d.get(k) is not None
            for k in ("stoich_items", "scale", "scale_mmol", "scale_mg", "expected_yield_pct", "stoichiometry")
        )
        if raw_mode in MANUSCRIPT_AUDIT_MODES or (not raw_mode and has_audit_keys):
            mode = "manuscript_audit"
        elif raw_mode in ("stoich", "stoichiometry", "stoichiometry_table", "投料表", "当量表") or (
            not raw_mode and has_stoich_keys
        ):
            mode = "stoichiometry"
        elif not raw_mode:
            mode = "si"
        else:
            mode = raw_mode

        raw_table_format = d.get("table_format")
        if raw_table_format is None:
            table_format = "latex"
        elif isinstance(raw_table_format, str):
            table_format = raw_table_format
        else:
            raise IRValidationError(f"table_format 必须为字符串，收到 {type(raw_table_format).__name__}")

        annotate_flag = _parse_bool_flag(d.get("annotate", True), True)

        if mode == "manuscript_audit":
            audit_src = d.get("manuscript_audit") if isinstance(d.get("manuscript_audit"), dict) else d
            audit_payload = dict(audit_src)
            audit_payload.setdefault("table_format", table_format)
            for passthrough in (
                "folder",
                "manuscript_dir",
                "out_dir",
                "style",
                "recursive",
                "dry_run",
                "fix",
                "rules",
                "fields",
                "adducts",
                "ion_source",
                "export_csv",
                "deduplicate",
                "locale",
            ):
                if passthrough not in audit_payload and d.get(passthrough) is not None:
                    audit_payload[passthrough] = d[passthrough]
            audit_ir = ManuscriptAuditIR.from_dict(audit_payload)
            ir = cls(
                scope=raw_scope.strip().lower() or "auto",
                fields=list(audit_ir.fields),
                adducts=list(audit_ir.adducts),
                ion_source=audit_ir.ion_source,
                annotate=False,
                table_format=audit_ir.table_format,
                mode="manuscript_audit",
                stoichiometry=None,
                manuscript_audit=audit_ir,
            )
            ir.validate()
            return ir

        if mode == "stoichiometry":
            stoich_src = d.get("stoichiometry") if isinstance(d.get("stoichiometry"), dict) else d
            stoich_payload = dict(stoich_src)
            stoich_payload.setdefault("scope", raw_scope.strip().lower() or "auto")
            stoich_payload.setdefault("annotate", annotate_flag)
            stoich_payload.setdefault("table_format", table_format)
            for passthrough in ("title", "style", "revision_of", "use_selection", "use_memory", "locale"):
                if passthrough not in stoich_payload and d.get(passthrough) is not None:
                    stoich_payload[passthrough] = d[passthrough]
            stoich_ir = StoichiometryIR.from_dict(stoich_payload)
            ir = cls(
                scope=stoich_ir.scope,
                annotate=stoich_ir.annotate,
                table_format=stoich_ir.table_format,
                mode="stoichiometry",
                stoichiometry=stoich_ir,
            )
            ir.validate()
            return ir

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

        ir = cls(
            scope=raw_scope.strip().lower() or "auto",
            fields=fields,
            adducts=adducts,
            ion_source=ion_source,
            annotate=annotate_flag,
            table_format=table_format,
            mode=mode,
            stoichiometry=None,
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        if self.mode == "manuscript_audit":
            return {
                "mode": "manuscript_audit",
                "manuscript_audit": self.manuscript_audit.to_dict() if self.manuscript_audit is not None else None,
            }
        if self.mode == "stoichiometry":
            return {
                "mode": "stoichiometry",
                "scope": self.scope,
                "annotate": self.annotate,
                "table_format": self.table_format,
                "stoichiometry": self.stoichiometry.to_dict() if self.stoichiometry is not None else None,
            }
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
IMPORT_FORMATS: tuple[str, ...] = ("auto", "smiles", "inchi", "csv", "tsv", "txt", "md", "docx", "pdf")
IMPORT_KINDS: tuple[str, ...] = ("structures", "experimental", "literature")
LIT_TABLE_FORMATS: tuple[str, ...] = ("markdown", "latex", "plain")
LIT_LOCALES: tuple[str, ...] = ("auto", "zh", "en")

EXPORT_FORMATS: tuple[str, ...] = ("smiles", "inchi", "inchikey", "iupac", "svg", "png", "mol", "sdf", "xyz")
FORCE_FIELDS: tuple[str, ...] = ("auto", "mmff", "uff")


@dataclass
class ImportIR:
    """多源化学格式导入与文献实验段批量抽取中间表示。"""

    source: str = "text"
    content: str = ""
    path: str = ""
    format: str = "auto"
    kind: str = "structures"
    title: str = ""
    reaction_steps: list[dict[str, Any]] = field(default_factory=list)
    si_entries: list[dict[str, Any]] = field(default_factory=list)
    draw_scheme: bool = True
    extract_si: bool = True
    style: str = ""
    table_format: str = "markdown"
    locale: str = "auto"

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
        if fmt == "markdown":
            fmt = "md"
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

        if not isinstance(self.reaction_steps, list):
            raise IRValidationError(f"reaction_steps 必须为列表，收到 {type(self.reaction_steps).__name__}")
        norm_steps: list[dict[str, Any]] = []
        for idx, st in enumerate(self.reaction_steps):
            if isinstance(st, ReactionStepIR):
                st.validate(step_index=idx, allow_implicit_reactant=(idx > 0))
                norm_steps.append(st.to_dict())
            elif isinstance(st, dict):
                st_ir = ReactionStepIR.from_dict(st)
                st_ir.validate(step_index=idx, allow_implicit_reactant=(idx > 0))
                norm_steps.append(dict(st))
            else:
                raise IRValidationError(f"reaction_steps[{idx}] 必须为字典，收到 {type(st).__name__}")
        self.reaction_steps = norm_steps

        if not isinstance(self.si_entries, list):
            raise IRValidationError(f"si_entries 必须为列表，收到 {type(self.si_entries).__name__}")
        norm_si: list[dict[str, Any]] = []
        for idx, entry in enumerate(self.si_entries):
            if not isinstance(entry, dict) or not entry:
                raise IRValidationError(f"si_entries[{idx}] 必须为非空字典")
            norm_si.append(dict(entry))
        self.si_entries = norm_si

        self.draw_scheme = _parse_bool_flag(self.draw_scheme, True)
        self.extract_si = _parse_bool_flag(self.extract_si, True)

        if not isinstance(self.style, str):
            raise IRValidationError(f"style 必须为字符串，收到 {type(self.style).__name__}")
        self.style = self.style.strip()

        if not isinstance(self.table_format, str):
            raise IRValidationError(f"table_format 必须为字符串，收到 {type(self.table_format).__name__}")
        tf_raw = self.table_format.strip().lower() or "markdown"
        tf_map = {"md": "markdown", "markdown": "markdown", "latex": "latex", "plain": "plain", "word": "plain", "text": "plain"}
        tf = tf_map.get(tf_raw, "")
        if tf not in LIT_TABLE_FORMATS:
            raise IRValidationError(f"不支持的 table_format {self.table_format!r}，可选值：{', '.join(LIT_TABLE_FORMATS)}")
        self.table_format = tf

        if not isinstance(self.locale, str):
            raise IRValidationError(f"locale 必须为字符串，收到 {type(self.locale).__name__}")
        loc = self.locale.strip().lower() or "auto"
        if loc not in LIT_LOCALES:
            raise IRValidationError(f"不支持的 locale {self.locale!r}，可选值：{', '.join(LIT_LOCALES)}")
        self.locale = loc

        if self.kind == "literature":
            if self.source == "file":
                if not self.path:
                    raise IRValidationError("source='file' 时 path 不能为空")
            elif not self.content.strip() and not self.reaction_steps and not self.si_entries:
                raise IRValidationError("kind='literature' 时 content、reaction_steps 与 si_entries 不能同时为空")
        elif self.kind == "experimental":
            if self.source == "file":
                if not self.path:
                    raise IRValidationError("source='file' 时 path 不能为空")
            elif not self.content.strip():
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
        raw_steps = d.get("reaction_steps")
        raw_si = d.get("si_entries")
        ir = cls(
            source=d.get("source") if d.get("source") is not None else "text",
            content=d.get("content") if d.get("content") is not None else "",
            path=d.get("path") if d.get("path") is not None else "",
            format=d.get("format") if d.get("format") is not None else "auto",
            kind=d.get("kind") if d.get("kind") is not None else "structures",
            title=d.get("title") if d.get("title") is not None else "",
            reaction_steps=list(raw_steps) if isinstance(raw_steps, list) else ([] if raw_steps is None else raw_steps),
            si_entries=list(raw_si) if isinstance(raw_si, list) else ([] if raw_si is None else raw_si),
            draw_scheme=d.get("draw_scheme", True),
            extract_si=d.get("extract_si", True),
            style=d.get("style") if d.get("style") is not None else "",
            table_format=d.get("table_format") if d.get("table_format") is not None else "markdown",
            locale=d.get("locale") if d.get("locale") is not None else "auto",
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
        if self.reaction_steps:
            out["reaction_steps"] = list(self.reaction_steps)
        if self.si_entries:
            out["si_entries"] = list(self.si_entries)
        if self.kind == "literature" or not self.draw_scheme:
            out["draw_scheme"] = self.draw_scheme
        if self.kind == "literature" or not self.extract_si:
            out["extract_si"] = self.extract_si
        if self.style:
            out["style"] = self.style
        if self.table_format != "markdown":
            out["table_format"] = self.table_format
        if self.locale != "auto":
            out["locale"] = self.locale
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
