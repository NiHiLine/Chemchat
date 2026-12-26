"""单催化循环与双循环协同拓扑中间表示（CatalyticCycleIR 及子模型）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .common import (
    IRValidationError,
    _parse_bool_flag,
    normalize_arrow_type,
    split_condition_items,
)
from .cycle_norm import (
    _METAL_OR_COMPLEX_RE,
    _species_from_any,
    clean_bare_oxidation_brackets,
    clean_cycle_meta_label,
    dedupe_cycle_reagents,
    is_redundant_cycle_outer_label,
    normalize_branch_direction,
    normalize_bridge_coupling_mode,
    normalize_bridge_kind,
    normalize_cycle_direction,
    normalize_off_cycle_kind,
    normalize_off_cycle_side,
    outer_label_contains_main,
)
from .reaction import SpeciesIR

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


def _cycle_from_template_raw(raw: dict, top_rev: str) -> CatalyticCycleIR | None:
    tpl_name = str(raw.get("template") or "").strip()
    if not tpl_name or raw.get("nodes") or raw.get("cycles") or raw.get("stages"):
        return None
    from ..mechanism_templates import expand_mechanism_template

    expanded = expand_mechanism_template(
        tpl_name,
        raw.get("substituents"),
        title=str(raw.get("title") or ""),
        style=str(raw.get("style") or ""),
    )
    if expanded.kind != "cycle":
        return None
    merged = dict(expanded.payload)
    for k in ("direction", "center_label", "center_sublabel", "title", "style"):
        if raw.get(k):
            merged[k] = raw[k]
    if "color_cycles" in raw and raw.get("color_cycles") is not None:
        merged["color_cycles"] = raw["color_cycles"]
    rev = str(raw.get("revision_of") or top_rev or "").strip()
    if rev:
        merged["revision_of"] = rev
    return CatalyticCycleIR.from_dict(merged)


def cycle_from_plan(plan: dict) -> CatalyticCycleIR | None:
    """从 agent.plan() 输出字典中提取 CatalyticCycleIR（兼容 draw_mechanism 的 cycle 类模板展开）。"""
    if not isinstance(plan, dict):
        return None
    top_rev = str(plan.get("revision_of") or "").strip()
    if isinstance(plan.get("draw_catalytic_cycle"), dict):
        d = dict(plan["draw_catalytic_cycle"])
        if top_rev and not d.get("revision_of"):
            d["revision_of"] = top_rev
        from_tpl = _cycle_from_template_raw(d, top_rev)
        if from_tpl is not None:
            return from_tpl
        return CatalyticCycleIR.from_dict(d)
    if isinstance(plan.get("catalytic_cycle"), dict):
        d = dict(plan["catalytic_cycle"])
        if top_rev and not d.get("revision_of"):
            d["revision_of"] = top_rev
        from_tpl = _cycle_from_template_raw(d, top_rev)
        if from_tpl is not None:
            return from_tpl
        return CatalyticCycleIR.from_dict(d)
    if plan.get("action") == "draw_catalytic_cycle":
        from_tpl = _cycle_from_template_raw(plan, top_rev)
        if from_tpl is not None:
            return from_tpl
        return CatalyticCycleIR.from_dict(plan)
    # 兼容来自 draw_mechanism 的催化循环类模板（如 suzuki_miyaura）
    mech_raw = None
    if isinstance(plan.get("draw_mechanism"), dict):
        mech_raw = plan["draw_mechanism"]
    elif isinstance(plan.get("mechanism"), dict):
        mech_raw = plan["mechanism"]
    elif plan.get("action") == "draw_mechanism":
        mech_raw = plan
    if isinstance(mech_raw, dict) and str(mech_raw.get("template") or "").strip() and not mech_raw.get("stages"):
        return _cycle_from_template_raw(mech_raw, top_rev)
    return None
