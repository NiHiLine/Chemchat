"""反应机理、基元步与电子推动弯箭头中间表示（MechanismIR 及子模型）。"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from ..coord_templates import VALID_COORD_TEMPLATES, normalize_coord_template
from .common import (
    IRValidationError,
    _as_int_map,
    _parse_bool_flag,
    normalize_arrow_type,
    normalize_yield,
    split_condition_items,
)
from .cycle_norm import _species_from_any
from .reaction import SpeciesIR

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
    """从 agent.plan() 输出字典中提取 MechanismIR（支持经典人名反应模板一键展开）。"""
    if not isinstance(plan, dict):
        return None
    raw = None
    if isinstance(plan.get("draw_mechanism"), dict):
        raw = dict(plan["draw_mechanism"])
    elif isinstance(plan.get("mechanism"), dict):
        raw = dict(plan["mechanism"])
    elif plan.get("action") == "draw_mechanism" or "stages" in plan or "template" in plan:
        raw = dict(plan)
    if raw is None:
        return None
    if plan.get("revision_of") and not raw.get("revision_of"):
        raw["revision_of"] = plan["revision_of"]
    tpl_name = str(raw.get("template") or "").strip()
    if tpl_name and not raw.get("stages"):
        from ..mechanism_templates import expand_mechanism_template

        raw_walden = raw.get("expand_walden_3d")
        eff_walden = None if raw_walden is None else _parse_bool_flag(raw_walden, False)
        expanded = expand_mechanism_template(
            tpl_name,
            raw.get("substituents"),
            title=str(raw.get("title") or ""),
            style=str(raw.get("style") or ""),
            charge_style=str(raw.get("charge_style") or ""),
            expand_walden_3d=eff_walden,
        )
        if expanded.kind != "mechanism":
            raise IRValidationError(
                f"机理模板 {expanded.template.id!r} 属于催化循环模板 (kind={expanded.kind!r})，"
                "请通过 cycle_from_plan 或 Runner 自动分派渲染"
            )
        merged = dict(expanded.payload)
        if raw.get("layout"):
            merged["layout"] = raw["layout"]
        if raw.get("revision_of"):
            merged["revision_of"] = raw["revision_of"]
        return MechanismIR.from_dict(merged)
    return MechanismIR.from_dict(raw)
