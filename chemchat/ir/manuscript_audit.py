"""论文 / SI 文件夹批量终审与化合物总表生成（Manuscript Audit）纯 Python 中间表示与参数校验。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .common import IRValidationError, _parse_bool_flag

MANUSCRIPT_AUDIT_MODES: tuple[str, ...] = (
    "manuscript_audit",
    "batch_audit",
    "audit",
    "manuscript",
    "folder_audit",
    "论文终审",
    "批量终审",
)

AUDIT_TABLE_FORMATS: tuple[str, ...] = ("latex", "markdown", "plain")
_AUDIT_TABLE_FORMAT_ALIASES: dict[str, str] = {
    "latex": "latex",
    "markdown": "markdown",
    "md": "markdown",
    "plain": "plain",
    "word": "plain",
    "text": "plain",
}

AUDIT_LOCALES: tuple[str, ...] = ("auto", "zh", "en")
_AUDIT_LOCALE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "": "auto",
    "zh": "zh",
    "zh-cn": "zh",
    "zh_cn": "zh",
    "zh-hans": "zh",
    "cn": "zh",
    "chinese": "zh",
    "中文": "zh",
    "en": "en",
    "en-us": "en",
    "en_us": "en",
    "en-gb": "en",
    "english": "en",
    "英文": "en",
}


def _default_lint_rules() -> list[str]:
    from .tools import DEFAULT_LINT_RULES

    return list(DEFAULT_LINT_RULES)


def _default_property_fields() -> list[str]:
    from .tools import DEFAULT_PROPERTY_FIELDS

    return list(DEFAULT_PROPERTY_FIELDS)


def _strip_path_quotes(val: Any, field_name: str) -> str:
    if val is None:
        return ""
    if not isinstance(val, str):
        raise IRValidationError(f"{field_name} 必须为字符串，收到 {type(val).__name__}")
    s = val.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s


@dataclass
class ManuscriptAuditIR:
    """论文 / SI 文件夹批量终审与化合物总表生成指令中间表示。"""

    folder: str = ""
    out_dir: str = ""
    style: str = ""
    recursive: bool = True
    dry_run: bool = False
    fix: bool = False
    rules: list[str] = field(default_factory=_default_lint_rules)
    fields: list[str] = field(default_factory=_default_property_fields)
    adducts: list[str] = field(default_factory=lambda: ["[M+H]+"])
    ion_source: str = "ESI"
    table_format: str = "latex"
    export_csv: bool = False
    deduplicate: bool = True
    locale: str = "auto"

    def validate(self) -> None:
        from ..styles import resolve_style, supported_style_names
        from .tools import LINT_RULES, PROPERTY_FIELDS, normalize_adduct

        self.folder = _strip_path_quotes(self.folder, "folder")
        if not self.folder:
            raise IRValidationError("folder 不能为空，请提供要批量终审的论文/SI 文件夹路径")

        self.out_dir = _strip_path_quotes(self.out_dir, "out_dir")

        if self.style is None:
            self.style = ""
        elif not isinstance(self.style, str):
            raise IRValidationError(f"style 必须为字符串，收到 {type(self.style).__name__}")
        else:
            self.style = self.style.strip()
        if self.style:
            if resolve_style(self.style) is None:
                supported = ", ".join(supported_style_names())
                raise IRValidationError(f"不支持的期刊样式 {self.style!r}，可选样式：{supported}")

        self.recursive = _parse_bool_flag(self.recursive, True)
        self.dry_run = _parse_bool_flag(self.dry_run, False)
        self.fix = _parse_bool_flag(self.fix, False)
        self.export_csv = _parse_bool_flag(self.export_csv, False)
        self.deduplicate = _parse_bool_flag(self.deduplicate, True)

        if not isinstance(self.rules, (list, tuple)):
            raise IRValidationError(f"rules 必须为列表，收到 {type(self.rules).__name__}")
        norm_rules: list[str] = []
        seen_rules: set[str] = set()
        for r in self.rules:
            if not isinstance(r, str) or not r.strip():
                raise IRValidationError(f"规则名必须为非空字符串，收到 {r!r}")
            rl = r.strip().lower()
            if rl == "balance":
                rl = "step_balance"
            if rl not in LINT_RULES:
                raise IRValidationError(f"不支持的检查规则 {r!r}，可选值：{', '.join(LINT_RULES)}")
            if rl not in seen_rules:
                seen_rules.add(rl)
                norm_rules.append(rl)
        if not norm_rules:
            raise IRValidationError("rules 不能为空")
        self.rules = norm_rules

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

        if self.ion_source is None:
            self.ion_source = "ESI"
        elif not isinstance(self.ion_source, str):
            raise IRValidationError(f"ion_source 必须为字符串，收到 {type(self.ion_source).__name__}")
        else:
            self.ion_source = self.ion_source.strip() or "ESI"

        if not isinstance(self.table_format, str):
            raise IRValidationError(f"table_format 必须为字符串，收到 {type(self.table_format).__name__}")
        tf = _AUDIT_TABLE_FORMAT_ALIASES.get(self.table_format.strip().lower(), "")
        if tf not in AUDIT_TABLE_FORMATS:
            raise IRValidationError(
                f"不支持的 table_format {self.table_format!r}，可选值：{', '.join(AUDIT_TABLE_FORMATS)}"
            )
        self.table_format = tf

        if not isinstance(self.locale, str):
            raise IRValidationError(f"locale 必须为字符串，收到 {type(self.locale).__name__}")
        loc = _AUDIT_LOCALE_ALIASES.get(self.locale.strip().lower(), "")
        if loc not in AUDIT_LOCALES:
            raise IRValidationError(f"不支持的 locale {self.locale!r}，可选值：{', '.join(AUDIT_LOCALES)}")
        self.locale = loc

    @classmethod
    def from_dict(cls, d: dict) -> "ManuscriptAuditIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"ManuscriptAuditIR 必须为字典，收到 {type(d).__name__}")
        from .tools import DEFAULT_LINT_RULES, DEFAULT_PROPERTY_FIELDS

        raw_folder = d.get("folder")
        if raw_folder is None:
            raw_folder = d.get("manuscript_dir")
        if raw_folder is None:
            raw_folder = ""

        raw_out_dir = d.get("out_dir")
        if raw_out_dir is None:
            raw_out_dir = ""

        raw_style = d.get("style")
        if raw_style is None:
            raw_style = ""

        raw_rules = d.get("rules")
        if raw_rules is None:
            rules: Any = list(DEFAULT_LINT_RULES)
        elif isinstance(raw_rules, (list, tuple)):
            rules = list(raw_rules)
        else:
            raise IRValidationError(f"rules 必须为列表，收到 {type(raw_rules).__name__}")

        raw_fields = d.get("fields")
        if raw_fields is None:
            fields: Any = list(DEFAULT_PROPERTY_FIELDS)
        elif isinstance(raw_fields, (list, tuple)):
            fields = list(raw_fields)
        else:
            raise IRValidationError(f"fields 必须为列表，收到 {type(raw_fields).__name__}")

        raw_adducts = d.get("adducts")
        if raw_adducts is None:
            adducts: Any = ["[M+H]+"]
        elif isinstance(raw_adducts, (list, tuple)):
            adducts = list(raw_adducts)
        else:
            raise IRValidationError(f"adducts 必须为列表，收到 {type(raw_adducts).__name__}")

        raw_ion_source = d.get("ion_source")
        if raw_ion_source is None:
            ion_source: Any = "ESI"
        else:
            ion_source = raw_ion_source

        raw_table_format = d.get("table_format")
        if raw_table_format is None:
            table_format: Any = "latex"
        else:
            table_format = raw_table_format

        raw_locale = d.get("locale")
        if raw_locale is None:
            locale: Any = "auto"
        else:
            locale = raw_locale

        ir = cls(
            folder=raw_folder,
            out_dir=raw_out_dir,
            style=raw_style,
            recursive=_parse_bool_flag(d.get("recursive", True), True),
            dry_run=_parse_bool_flag(d.get("dry_run", False), False),
            fix=_parse_bool_flag(d.get("fix", False), False),
            rules=rules,
            fields=fields,
            adducts=adducts,
            ion_source=ion_source,
            table_format=table_format,
            export_csv=_parse_bool_flag(d.get("export_csv", False), False),
            deduplicate=_parse_bool_flag(d.get("deduplicate", True), True),
            locale=locale,
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "folder": self.folder,
            "recursive": self.recursive,
            "dry_run": self.dry_run,
            "fix": self.fix,
            "rules": list(self.rules),
            "fields": list(self.fields),
            "adducts": list(self.adducts),
            "ion_source": self.ion_source,
            "table_format": self.table_format,
            "export_csv": self.export_csv,
            "deduplicate": self.deduplicate,
        }
        if self.out_dir:
            out["out_dir"] = self.out_dir
        if self.style:
            out["style"] = self.style
        if self.locale and self.locale != "auto":
            out["locale"] = self.locale
        return out


def manuscript_audit_from_plan(plan: dict) -> ManuscriptAuditIR | None:
    """从 agent.plan() 输出字典中提取 ManuscriptAuditIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("manuscript_audit"), dict):
        return ManuscriptAuditIR.from_dict(plan["manuscript_audit"])
    sub = plan.get("annotate_properties")
    if isinstance(sub, dict):
        if isinstance(sub.get("manuscript_audit"), dict):
            return ManuscriptAuditIR.from_dict(sub["manuscript_audit"])
        if str(sub.get("mode") or "").strip().lower() in MANUSCRIPT_AUDIT_MODES:
            return ManuscriptAuditIR.from_dict(sub)
    if (
        plan.get("action") == "annotate_properties"
        and str(plan.get("mode") or "").strip().lower() in MANUSCRIPT_AUDIT_MODES
    ):
        return ManuscriptAuditIR.from_dict(plan)
    return None
