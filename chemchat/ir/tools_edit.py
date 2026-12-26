"""画布差量局部编辑与历史撤销/重做控制中间表示。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .common import IRValidationError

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
