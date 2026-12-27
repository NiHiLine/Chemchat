"""投料当量表与实验记录联动（Stoichiometry）纯 Python 中间表示与参数校验。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

from .common import IRValidationError, STYLE_SCOPES, _parse_bool_flag

STOICH_ROLES: tuple[str, ...] = (
    "limiting", "reactant", "reagent", "catalyst", "ligand", "base",
    "acid", "oxidant", "reductant", "additive", "solvent", "product",
)

_ROLE_ALIASES: dict[str, str] = {
    "limiting": "limiting", "limiting_reagent": "limiting", "limiting reagent": "limiting",
    "limiting_reactant": "limiting", "limiting reactant": "limiting", "substrate": "limiting",
    "starting_material": "limiting", "starting material": "limiting", "sm": "limiting",
    "主底物": "limiting", "底物": "limiting", "限量试剂": "limiting",
    "限制性反应物": "limiting", "限制反应物": "limiting",
    "reactant": "reactant", "co-reactant": "reactant", "coreactant": "reactant",
    "coupling_partner": "reactant", "反应物": "reactant", "共反应物": "reactant",
    "reagent": "reagent", "试剂": "reagent", "配料": "reagent",
    "catalyst": "catalyst", "cat": "catalyst", "cat.": "catalyst",
    "precatalyst": "catalyst", "催化剂": "catalyst", "预催化剂": "catalyst",
    "ligand": "ligand", "配体": "ligand", "base": "base", "碱": "base",
    "acid": "acid", "酸": "acid", "oxidant": "oxidant", "氧化剂": "oxidant",
    "reductant": "reductant", "reducing_agent": "reductant", "reducing agent": "reductant", "还原剂": "reductant",
    "additive": "additive", "添加剂": "additive", "助剂": "additive",
    "solvent": "solvent", "溶剂": "solvent",
    "product": "product", "main_product": "product", "main product": "product",
    "target": "product", "target_product": "product", "产物": "product", "主产物": "product", "目标产物": "product",
}

STOICH_TABLE_FORMATS: tuple[str, ...] = ("latex", "markdown", "plain")
_STOICH_TABLE_FORMAT_ALIASES: dict[str, str] = {
    "latex": "latex", "markdown": "markdown", "md": "markdown",
    "plain": "plain", "word": "plain", "text": "plain",
}
STOICH_LOCALES: tuple[str, ...] = ("auto", "en", "zh")
_STOICH_LOCALE_ALIASES: dict[str, str] = {
    "auto": "auto", "": "auto",
    "en": "en", "en-us": "en", "en_us": "en", "en-gb": "en", "english": "en", "英文": "en",
    "zh": "zh", "zh-cn": "zh", "zh_cn": "zh", "zh-hans": "zh", "cn": "zh", "chinese": "zh", "中文": "zh",
}

_NUM_UNIT_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$")
_SCALE_MOLAR_FACTORS: dict[str, float] = {
    "mmol": 1.0, "mol": 1000.0, "umol": 1e-3, "\u00b5mol": 1e-3, "\u03bcmol": 1e-3, "nmol": 1e-6,
}
_SCALE_MASS_FACTORS: dict[str, float] = {
    "mg": 1.0, "g": 1000.0, "kg": 1e6, "ug": 1e-3, "\u00b5g": 1e-3, "\u03bcg": 1e-3,
}
_VOLUME_ML_FACTORS: dict[str, float] = {
    "ml": 1.0, "l": 1000.0, "ul": 1e-3, "\u00b5l": 1e-3, "\u03bcl": 1e-3,
}
_DENSITY_FACTORS: dict[str, float] = {
    "g/ml": 1.0, "g/cm3": 1.0, "g/cm^3": 1.0, "g cm-3": 1.0, "g ml-1": 1.0, "kg/l": 1.0,
}
_MOLARITY_FACTORS: dict[str, float] = {"m": 1.0, "mol/l": 1.0, "mmol/ml": 1.0, "mm": 1e-3, "n": 1.0}
_EQUIV_FACTORS: dict[str, float] = {"equiv": 1.0, "equiv.": 1.0, "eq": 1.0, "eq.": 1.0, "当量": 1.0}
_MOLPCT_FACTORS: dict[str, float] = {"mol%": 1.0, "mol %": 1.0, "%": 1.0}
_MW_FACTORS: dict[str, float] = {"g/mol": 1.0, "g mol-1": 1.0, "da": 1.0, "amu": 1.0}


def _norm_unit_str(raw: str) -> str:
    return (raw or "").strip().replace("\u2212", "-").replace("\u03bc", "\u00b5").lower()


def _check_positive_finite(val: Any, field_name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise IRValidationError(f"{field_name} 必须为正实数，收到 {val!r}")
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise IRValidationError(f"{field_name} 必须为有限正数（> 0），收到 {val!r}")
    return fv


def _parse_numeric_with_units(
    val: Any, field_name: str, *, unit_factors: dict[str, float], default_factor: float = 1.0
) -> float:
    if isinstance(val, bool):
        raise IRValidationError(f"{field_name} 不能为布尔值")
    if isinstance(val, (int, float)):
        return _check_positive_finite(val, field_name) * default_factor
    if not isinstance(val, str) or not val.strip():
        raise IRValidationError(f"{field_name} 必须为正数或带单位字符串，收到 {val!r}")
    m = _NUM_UNIT_RE.match(val.strip().replace("\u2212", "-").replace("\u2013", "-"))
    if not m:
        raise IRValidationError(f"无法解析 {field_name}：{val!r}")
    try:
        num = _check_positive_finite(float(m.group(1)), field_name)
    except ValueError as e:
        raise IRValidationError(f"无法解析 {field_name} 数值：{val!r}") from e
    unit = _norm_unit_str(m.group(2))
    if not unit:
        return num * default_factor
    if unit in unit_factors:
        return num * unit_factors[unit]
    raise IRValidationError(f"{field_name} 包含不支持的单位 {m.group(2)!r}（原始输入：{val!r}）")


def _nonempty(val: Any) -> bool:
    return val is not None and str(val).strip() != ""


def normalize_stoich_role(val: Any) -> str:
    """规范化物料角色，支持中英文常用别名。"""
    if val is None:
        return "reagent"
    if not isinstance(val, str):
        raise IRValidationError(f"role 必须为字符串，收到 {type(val).__name__}")
    raw = val.strip()
    if not raw:
        return "reagent"
    hit = _ROLE_ALIASES.get(raw.lower()) or _ROLE_ALIASES.get(raw)
    if hit:
        return hit
    raise IRValidationError(f"不支持的物料角色 {val!r}，可选值：{', '.join(STOICH_ROLES)}")


def parse_scale_string(text: str) -> tuple[float | None, float | None]:
    """解析反应规模字符串（如 '0.5 mmol', '500 µmol', '100 mg', '1.0 g'）为 (scale_mmol, scale_mg)。"""
    if not isinstance(text, str) or not text.strip():
        raise IRValidationError(f"scale 必须为非空字符串，收到 {text!r}")
    m = _NUM_UNIT_RE.match(text.strip().replace("\u2212", "-").replace("\u2013", "-"))
    if not m:
        raise IRValidationError(f"无法解析反应规模 {text!r}（示例：'0.5 mmol', '500 µmol', '100 mg', '1.0 g'）")
    try:
        num = _check_positive_finite(float(m.group(1)), "scale")
    except ValueError as e:
        raise IRValidationError(f"无法解析反应规模数值 {text!r}") from e
    unit = _norm_unit_str(m.group(2))
    if not unit:
        raise IRValidationError(f"反应规模 {text!r} 缺少单位（请指定 mmol / µmol / mol / mg / g）")
    if unit in _SCALE_MOLAR_FACTORS:
        return (num * _SCALE_MOLAR_FACTORS[unit], None)
    if unit in _SCALE_MASS_FACTORS:
        return (None, num * _SCALE_MASS_FACTORS[unit])
    raise IRValidationError(f"不支持的反应规模单位 {m.group(2)!r}（仅支持 mmol/µmol/mol/mg/g/µg）")


def _parse_purity(val: Any) -> float:
    """解析纯度为 (0, 100] 百分比；支持 '95%' / 95 / 0.95（无 % 且 <= 1.0 自动乘 100）。"""
    if not _nonempty(val):
        return 100.0
    if isinstance(val, bool):
        raise IRValidationError("purity 不能为布尔值")
    has_pct = False
    if isinstance(val, str):
        s = val.strip().replace("\u2212", "-")
        if s.endswith("%") or "wt%" in s.lower() or "w/w" in s.lower():
            has_pct = True
            s = re.sub(r"(?:wt\s*%|w/w\s*%?|%)$", "", s, flags=re.IGNORECASE).strip()
        try:
            num = float(s)
        except ValueError as e:
            raise IRValidationError(f"无法解析 purity：{val!r}") from e
    elif isinstance(val, (int, float)):
        num = float(val)
    else:
        raise IRValidationError(f"purity 必须为数值或百分比字符串，收到 {val!r}")
    if not math.isfinite(num) or num <= 0.0:
        raise IRValidationError(f"purity 必须大于 0，收到 {val!r}")
    if not has_pct and num <= 1.0:
        num *= 100.0
    if num > 100.0 + 1e-9:
        raise IRValidationError(f"purity 不能超过 100%，收到 {val!r}")
    return min(100.0, num)


def _parse_expected_yield(val: Any) -> float | None:
    if not _nonempty(val):
        return None
    if isinstance(val, bool):
        raise IRValidationError("expected_yield_pct 不能为布尔值")
    if isinstance(val, str):
        try:
            num = float(val.strip().rstrip("%").strip())
        except ValueError as e:
            raise IRValidationError(f"无法解析 expected_yield_pct：{val!r}") from e
    elif isinstance(val, (int, float)):
        num = float(val)
    else:
        raise IRValidationError(f"expected_yield_pct 必须为数值，收到 {val!r}")
    if not math.isfinite(num) or num <= 0.0 or num > 100.0:
        raise IRValidationError(f"expected_yield_pct 必须在 (0, 100] 范围内，收到 {val!r}")
    return num


@dataclass
class StoichItemIR:
    """投料表单个物料条目中间表示。"""

    name: str = ""
    label: str = ""
    smiles: str = ""
    formula: str = ""
    mw: float | None = None
    role: str = "reagent"
    limiting: bool = False
    equiv: float | None = None
    mol_pct: float | None = None
    mmol: float | None = None
    mass_mg: float | None = None
    density: float | None = None
    purity: float = 100.0
    molarity: float | None = None
    volume_ml: float | None = None
    notes: str = ""

    def validate(self) -> None:
        for attr in ("name", "label", "smiles", "formula", "notes"):
            v = getattr(self, attr)
            if v is None:
                setattr(self, attr, "")
            elif not isinstance(v, str):
                raise IRValidationError(f"{attr} 必须为字符串，收到 {type(v).__name__}")
            else:
                setattr(self, attr, v.strip())
        if not (self.name or self.label or self.smiles or self.formula):
            raise IRValidationError("投料物料至少须提供 name、label、smiles 或 formula 之一")
        self.role = normalize_stoich_role(self.role)
        self.limiting = bool(self.limiting) or (self.role == "limiting")
        if self.limiting and self.role == "product":
            raise IRValidationError("产物 (product) 不能同时设为限制性反应物 (limiting)")
        for pos_attr in ("mw", "equiv", "mol_pct", "mmol", "mass_mg", "density", "molarity", "volume_ml"):
            v = getattr(self, pos_attr)
            if v is not None:
                setattr(self, pos_attr, _check_positive_finite(v, pos_attr))
        self.purity = _parse_purity(self.purity)

    @classmethod
    def from_dict(cls, d: dict) -> "StoichItemIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"StoichItemIR 必须为字典，收到 {type(d).__name__}")
        role = normalize_stoich_role(d.get("role")) if d.get("role") is not None else "reagent"
        limiting = _parse_bool_flag(d.get("limiting", d.get("is_limiting", False)), False) or (role == "limiting")

        mw_raw = d.get("mw", d.get("molecular_weight"))
        mw = _parse_numeric_with_units(mw_raw, "mw", unit_factors=_MW_FACTORS) if _nonempty(mw_raw) else None

        mol_pct = None
        mp_raw = d.get("mol_pct", d.get("mol_percent", d.get("mol%")))
        if _nonempty(mp_raw):
            mol_pct = _parse_numeric_with_units(mp_raw, "mol_pct", unit_factors=_MOLPCT_FACTORS)

        equiv = None
        eq_raw = d.get("equiv", d.get("eq", d.get("equivalents")))
        if _nonempty(eq_raw):
            if isinstance(eq_raw, str) and "mol%" in eq_raw.lower().replace(" ", ""):
                parsed_mp = _parse_numeric_with_units(eq_raw, "mol_pct", unit_factors=_MOLPCT_FACTORS)
                mol_pct = parsed_mp if mol_pct is None else mol_pct
            else:
                equiv = _parse_numeric_with_units(eq_raw, "equiv", unit_factors=_EQUIV_FACTORS)

        mmol = None
        if _nonempty(d.get("mmol")):
            mmol = _parse_numeric_with_units(d["mmol"], "mmol", unit_factors=_SCALE_MOLAR_FACTORS)
        elif _nonempty(d.get("mol")):
            mmol = _parse_numeric_with_units(d["mol"], "mol", unit_factors=_SCALE_MOLAR_FACTORS, default_factor=1000.0)

        mass_mg = None
        if _nonempty(d.get("mass_mg")):
            mass_mg = _parse_numeric_with_units(d["mass_mg"], "mass_mg", unit_factors=_SCALE_MASS_FACTORS)
        elif _nonempty(d.get("mass_g")):
            mass_mg = _parse_numeric_with_units(d["mass_g"], "mass_g", unit_factors=_SCALE_MASS_FACTORS, default_factor=1000.0)
        elif _nonempty(d.get("mass")):
            mass_mg = _parse_numeric_with_units(d["mass"], "mass", unit_factors=_SCALE_MASS_FACTORS)

        dens_raw = d.get("density", d.get("d", d.get("rho")))
        density = _parse_numeric_with_units(dens_raw, "density", unit_factors=_DENSITY_FACTORS) if _nonempty(dens_raw) else None
        purity = _parse_purity(d.get("purity", d.get("wt_pct", 100.0)))
        molc_raw = d.get("molarity", d.get("conc", d.get("concentration")))
        molarity = _parse_numeric_with_units(molc_raw, "molarity", unit_factors=_MOLARITY_FACTORS) if _nonempty(molc_raw) else None

        volume_ml = None
        if _nonempty(d.get("volume_ml")):
            volume_ml = _parse_numeric_with_units(d["volume_ml"], "volume_ml", unit_factors=_VOLUME_ML_FACTORS)
        else:
            for ul_k in ("volume_ul", "volume_\u00b5l", "volume_\u03bcl"):
                if _nonempty(d.get(ul_k)):
                    volume_ml = _parse_numeric_with_units(d[ul_k], ul_k, unit_factors=_VOLUME_ML_FACTORS, default_factor=1e-3)
                    break
            if volume_ml is None and _nonempty(d.get("volume")):
                volume_ml = _parse_numeric_with_units(d["volume"], "volume", unit_factors=_VOLUME_ML_FACTORS)

        raw_amt = d.get("amount")
        if isinstance(raw_amt, str) and raw_amt.strip():
            m_amt = _NUM_UNIT_RE.match(raw_amt.strip().replace("\u2212", "-"))
            if m_amt:
                u_amt = _norm_unit_str(m_amt.group(2))
                if u_amt in _SCALE_MOLAR_FACTORS and mmol is None:
                    mmol = _parse_numeric_with_units(raw_amt, "amount", unit_factors=_SCALE_MOLAR_FACTORS)
                elif u_amt in _SCALE_MASS_FACTORS and mass_mg is None:
                    mass_mg = _parse_numeric_with_units(raw_amt, "amount", unit_factors=_SCALE_MASS_FACTORS)
                elif u_amt in _VOLUME_ML_FACTORS and volume_ml is None:
                    volume_ml = _parse_numeric_with_units(raw_amt, "amount", unit_factors=_VOLUME_ML_FACTORS)

        ir = cls(
            name=str(d.get("name") or "").strip(), label=str(d.get("label") or "").strip(),
            smiles=str(d.get("smiles") or "").strip(), formula=str(d.get("formula") or "").strip(),
            mw=mw, role=role, limiting=limiting, equiv=equiv, mol_pct=mol_pct, mmol=mmol,
            mass_mg=mass_mg, density=density, purity=purity, molarity=molarity,
            volume_ml=volume_ml, notes=str(d.get("notes") or "").strip(),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "role": self.role}
        for k in ("label", "smiles", "formula", "notes"):
            if getattr(self, k):
                out[k] = getattr(self, k)
        if self.limiting:
            out["limiting"] = True
        for k in ("mw", "equiv", "mol_pct", "mmol", "mass_mg", "density", "molarity", "volume_ml"):
            if getattr(self, k) is not None:
                out[k] = getattr(self, k)
        if abs(self.purity - 100.0) > 1e-9:
            out["purity"] = self.purity
        return out


@dataclass
class StoichiometryIR:
    """投料当量表整体指令中间表示。"""

    scale_mmol: float | None = None
    scale_mg: float | None = None
    scale_text: str = ""
    items: list[StoichItemIR] = field(default_factory=list)
    expected_yield_pct: float | None = None
    use_selection: bool = True
    use_memory: bool = True
    scope: str = "auto"
    annotate: bool = True
    table_format: str = "latex"
    locale: str = "auto"
    title: str = ""
    style: str = ""
    revision_of: str = ""

    def validate(self) -> None:
        if self.scale_mmol is not None:
            self.scale_mmol = _check_positive_finite(self.scale_mmol, "scale_mmol")
        if self.scale_mg is not None:
            self.scale_mg = _check_positive_finite(self.scale_mg, "scale_mg")
        if self.scale_text is None:
            self.scale_text = ""
        elif not isinstance(self.scale_text, str):
            raise IRValidationError("scale_text 必须为字符串")
        else:
            self.scale_text = self.scale_text.strip()
        if self.scale_text and self.scale_mmol is None and self.scale_mg is None:
            self.scale_mmol, self.scale_mg = parse_scale_string(self.scale_text)

        if not isinstance(self.items, list):
            raise IRValidationError(f"stoich_items 必须为列表，收到 {type(self.items).__name__}")
        validated: list[StoichItemIR] = []
        for idx, it in enumerate(self.items):
            if isinstance(it, StoichItemIR):
                it.validate()
                validated.append(it)
            elif isinstance(it, dict):
                validated.append(StoichItemIR.from_dict(it))
            else:
                raise IRValidationError(f"stoich_items[{idx}] 必须为对象，收到 {type(it).__name__}")
        self.items = validated

        if self.expected_yield_pct is not None:
            self.expected_yield_pct = _parse_expected_yield(self.expected_yield_pct)
        self.use_selection = bool(self.use_selection)
        self.use_memory = bool(self.use_memory)
        self.annotate = bool(self.annotate)

        if not isinstance(self.scope, str):
            raise IRValidationError(f"scope 必须为字符串，收到 {type(self.scope).__name__}")
        sc = self.scope.strip().lower() or "auto"
        if sc not in STYLE_SCOPES:
            raise IRValidationError(f"不支持的 scope {self.scope!r}，可选值：{', '.join(STYLE_SCOPES)}")
        self.scope = sc

        if not isinstance(self.table_format, str):
            raise IRValidationError(f"table_format 必须为字符串，收到 {type(self.table_format).__name__}")
        tf = _STOICH_TABLE_FORMAT_ALIASES.get(self.table_format.strip().lower(), "")
        if tf not in STOICH_TABLE_FORMATS:
            raise IRValidationError(f"不支持的 table_format {self.table_format!r}，可选值：{', '.join(STOICH_TABLE_FORMATS)}")
        self.table_format = tf
        if not isinstance(self.locale, str):
            raise IRValidationError(f"locale 必须为字符串，收到 {type(self.locale).__name__}")
        loc = _STOICH_LOCALE_ALIASES.get(self.locale.strip().lower(), "")
        if loc not in STOICH_LOCALES:
            raise IRValidationError(f"不支持的 locale {self.locale!r}，可选值：{', '.join(STOICH_LOCALES)}")
        self.locale = loc
        self.title = str(self.title or "").strip()
        self.style = str(self.style or "").strip()
        self.revision_of = str(self.revision_of or "").strip().lstrip("#")

        has_item_scale = any(it.mmol is not None or it.mass_mg is not None for it in self.items)
        if self.scale_mmol is None and self.scale_mg is None and not has_item_scale and not self.revision_of:
            raise IRValidationError("投料表缺少反应规模：请提供 scale（如 '0.5 mmol' 或 '100 mg'），或在限制性反应物中指定 mmol / mass_mg")

    @classmethod
    def from_dict(cls, d: dict) -> "StoichiometryIR":
        if not isinstance(d, dict):
            raise IRValidationError(f"StoichiometryIR 必须为字典，收到 {type(d).__name__}")
        scale_mmol: float | None = None
        scale_mg: float | None = None
        scale_text = str(d.get("scale_text") or "").strip()
        raw_scale = d.get("scale")
        if _nonempty(raw_scale):
            if isinstance(raw_scale, (int, float)) and not isinstance(raw_scale, bool):
                scale_mmol = _check_positive_finite(raw_scale, "scale")
                scale_text = f"{scale_mmol:g} mmol"
            else:
                scale_text = str(raw_scale).strip()
                scale_mmol, scale_mg = parse_scale_string(scale_text)
        if _nonempty(d.get("scale_mmol")):
            scale_mmol = _parse_numeric_with_units(d["scale_mmol"], "scale_mmol", unit_factors=_SCALE_MOLAR_FACTORS)
        if _nonempty(d.get("scale_mg")):
            scale_mg = _parse_numeric_with_units(d["scale_mg"], "scale_mg", unit_factors=_SCALE_MASS_FACTORS)
        elif _nonempty(d.get("scale_g")):
            scale_mg = _parse_numeric_with_units(d["scale_g"], "scale_g", unit_factors=_SCALE_MASS_FACTORS, default_factor=1000.0)

        raw_items = d.get("stoich_items")
        if raw_items is None and isinstance(d.get("items"), list) and all(isinstance(x, (dict, StoichItemIR)) for x in d["items"]):
            raw_items = d["items"]
        if raw_items is None:
            items: list[Any] = []
        elif isinstance(raw_items, list):
            items = list(raw_items)
        else:
            raise IRValidationError(f"stoich_items 必须为列表，收到 {type(raw_items).__name__}")

        ir = cls(
            scale_mmol=scale_mmol, scale_mg=scale_mg, scale_text=scale_text, items=items,
            expected_yield_pct=_parse_expected_yield(d.get("expected_yield_pct", d.get("expected_yield"))),
            use_selection=_parse_bool_flag(d.get("use_selection", True), True),
            use_memory=_parse_bool_flag(d.get("use_memory", True), True),
            scope=str(d.get("scope") or "auto").strip().lower() or "auto",
            annotate=_parse_bool_flag(d.get("annotate", True), True),
            table_format=str(d.get("table_format") or "latex").strip() or "latex",
            locale=str(d.get("locale") or "auto").strip() or "auto",
            title=str(d.get("title") or "").strip(), style=str(d.get("style") or "").strip(),
            revision_of=str(d.get("revision_of") or "").strip().lstrip("#"),
        )
        ir.validate()
        return ir

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "items": [it.to_dict() for it in self.items],
            "use_selection": self.use_selection, "use_memory": self.use_memory,
            "scope": self.scope, "annotate": self.annotate, "table_format": self.table_format,
        }
        for k in ("scale_mmol", "scale_mg", "expected_yield_pct"):
            if getattr(self, k) is not None:
                out[k] = getattr(self, k)
        for k in ("scale_text", "title", "style", "revision_of"):
            if getattr(self, k):
                out[k] = getattr(self, k)
        if self.locale and self.locale != "auto":
            out["locale"] = self.locale
        return out


def stoichiometry_from_plan(plan: dict) -> StoichiometryIR | None:
    """从 agent.plan() 输出字典中提取 StoichiometryIR。"""
    if not isinstance(plan, dict):
        return None
    if isinstance(plan.get("stoichiometry"), dict):
        return StoichiometryIR.from_dict(plan["stoichiometry"])
    sub = plan.get("annotate_properties")
    if isinstance(sub, dict):
        if isinstance(sub.get("stoichiometry"), dict):
            return StoichiometryIR.from_dict(sub["stoichiometry"])
        if str(sub.get("mode") or "").strip().lower() == "stoichiometry":
            return StoichiometryIR.from_dict(sub)
    if plan.get("action") == "annotate_properties" and str(plan.get("mode") or "").strip().lower() == "stoichiometry":
        return StoichiometryIR.from_dict(plan)
    return None
