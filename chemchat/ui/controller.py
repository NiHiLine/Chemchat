"""ChemChat 面板的控制逻辑（纯 Python，不依赖 tkinter，所以可以完整测试）。

视图（view）只需要实现这些方法：
  set_status(text) · set_busy(bool) · show_message(text, level) · clear_input() · get_input()
  focus_input() · open_settings() · after(ms, fn)

线程模型：绘制在后台线程里跑，进度事件放进队列；界面线程定时调用 pump() 取出来更新界面。"""
from __future__ import annotations
from dataclasses import dataclass, field
import os
import queue
import re
import threading
import time

from ..config import (
    env_api_key,
    get_active_profile_name,
    get_api_base,
    is_confidential_mode,
    is_local_url,
    list_profiles as list_config_profiles,
    set_confidential_mode as set_process_confidential_mode,
    switch_profile as switch_config_profile,
    upsert_profile,
)
from ..log import get_logger
from ..memory import SessionMemory, extract_alias_declarations
from .slash import SlashCompletion, complete_slash, format_memory_summary, parse_slash_command

_LOG = get_logger(__name__)
MAX_WARNINGS_SHOWN = 4
MAX_UNDO = 20

_CN_NUMS = {
    "一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _parse_cn_or_int(token: str) -> int | None:
    t = (token or "").strip()
    if not t:
        return None
    if t.isdigit():
        val = int(t)
        return val if val >= 1 else None
    if t in _CN_NUMS:
        return _CN_NUMS[t]
    if t.startswith("十") and len(t) == 2 and t[1] in _CN_NUMS:
        return 10 + _CN_NUMS[t[1]]
    if len(t) == 2 and t[0] in _CN_NUMS and t[1] == "十":
        return _CN_NUMS[t[0]] * 10
    if len(t) == 3 and t[0] in _CN_NUMS and t[1] == "十" and t[2] in _CN_NUMS:
        return _CN_NUMS[t[0]] * 10 + _CN_NUMS[t[2]]
    return None


_SLASH_HISTORY_RE = re.compile(r"^/(undo|redo)(?:\s+(\d+))?$", re.IGNORECASE)
_EN_HISTORY_RE = re.compile(r"^(undo|redo)(?:\s+(\d+)(?:\s+steps?)?)?$", re.IGNORECASE)
_ZH_UNDO_RE = re.compile(
    r"^(?:请|帮我)?(?:撤销|撤回|回退|退回|取消)\s*(?:上|最近)?\s*(?:([一两二三四五六七八九十\d]+)\s*步|刚才的操作|上一步|这一步)?$"
)
_ZH_REDO_RE = re.compile(
    r"^(?:请|帮我)?(?:重做|恢复|重新执行)\s*(?:上|刚才)?\s*(?:([一两二三四五六七八九十\d]+)\s*步|下一步|这一步)?$"
)
_BACK_PREV_RE = re.compile(r"^(?:回到|恢复到)(?:上一步|刚才修改之前|修改前)$")
_LIST_HISTORY_RE = re.compile(r"^(?:/history|history|查看历史|操作历史|撤销历史)$", re.IGNORECASE)


def parse_history_command(text: str) -> tuple[str, int] | None:
    """解析快捷指令或自然语言多步历史控制命令，返回 (action, steps) 或 None。"""
    s = (text or "").strip()
    if not s:
        return None
    if _LIST_HISTORY_RE.match(s):
        return ("list", 0)
    m = _SLASH_HISTORY_RE.match(s) or _EN_HISTORY_RE.match(s)
    if m:
        act = m.group(1).lower()
        n = int(m.group(2)) if m.group(2) else 1
        return (act, max(1, n))
    if _BACK_PREV_RE.match(s):
        return ("undo", 1)
    m_zu = _ZH_UNDO_RE.match(s)
    if m_zu:
        n = _parse_cn_or_int(m_zu.group(1)) if m_zu.group(1) else 1
        return ("undo", max(1, n or 1))
    m_zr = _ZH_REDO_RE.match(s)
    if m_zr:
        n = _parse_cn_or_int(m_zr.group(1)) if m_zr.group(1) else 1
        return ("redo", max(1, n or 1))
    return None


@dataclass
class UndoEntry:
    """撤销/重做历史栈单步记录（兼容二元组 (runner, snapshot) 解包）。"""

    runner: object
    snapshot: str
    label: str = ""
    action: str = ""
    timestamp: float = field(default_factory=time.time)
    memory_version: int | None = None

    def __iter__(self):
        yield self.runner
        yield self.snapshot

    def __getitem__(self, idx: int):
        if idx == 0:
            return self.runner
        if idx == 1:
            return self.snapshot
        raise IndexError(idx)

    def __len__(self) -> int:
        return 2


def _as_undo_entry(item) -> UndoEntry:
    if isinstance(item, UndoEntry):
        return item
    runner, snap = item[0], item[1]
    return UndoEntry(runner=runner, snapshot=snap)


def progress_text(kind: str, info: dict) -> str | None:
    """进度事件 → 状态栏文字；不需要显示的事件返回 None。"""
    if kind == "thinking":
        return "Thinking"
    if kind == "reading_selection":
        return "读取选区"
    if kind == "resolving":
        return f"查询 {info.get('total', '')} 个化合物"
    if kind in ("drawing", "attach"):
        return "连接 ChemDraw"
    if kind == "drawn":
        return f"绘制 {info.get('index')}/{info.get('total')}"
    if kind == "fixing":
        return "整理排版"
    if kind == "verifying":
        return "核对结构"
    return None


def format_result(res) -> tuple[str, str]:
    """RunResult → (要显示的消息, 级别)。级别：info / warn / error / none。成功且没有任何警告时不显示消息。"""
    if not res.ok:
        return res.summary, "error"
    rep = getattr(res, "report", None)
    rep_kind = getattr(rep, "kind", None)
    rep_meta = getattr(rep, "meta", None) if rep is not None else None
    meta = rep_meta if isinstance(rep_meta, dict) else {}
    if rep_kind == "lint":
        has_issues = bool(meta.get("error_count") or meta.get("warning_count") or res.warnings)
        return (res.notes or res.summary), ("warn" if has_issues else "info")
    if rep_kind == "properties":
        return (res.notes or res.summary), ("warn" if res.warnings else "info")
    if rep_kind == "manuscript_audit":
        has_warn = bool(meta.get("files_corrupted") or meta.get("errors_after") or res.warnings)
        return (res.notes or res.summary), ("warn" if has_warn else "info")
    if rep_kind == "edit":
        if meta.get("needs_confirmation"):
            return (meta.get("confirmation_prompt") or res.summary), "warn"
        return (res.notes or res.summary), ("warn" if res.warnings else "info")
    is_unrendered = res.mode == "file" or bool(meta.get("unrendered_draft"))
    lines = []
    if is_unrendered:
        lines.append("实时插入不可用，已生成离线草稿文件（未经 ChemDraw 实时渲染）并打开。")
    if res.notes:
        lines.append(res.notes)
    ws = list(res.warnings)
    shown = ws[:MAX_WARNINGS_SHOWN]
    lines += [f"⚠ {w}" for w in shown]
    if len(ws) > len(shown):
        lines.append(f"…还有 {len(ws) - len(shown)} 条提示")
    if not lines:
        return "", "none"
    return "\n".join(lines), ("warn" if (ws or is_unrendered) else "info")


def build_followup_chips(res) -> list[dict]:
    """根据执行结果构造轻量一键后续操作芯片（纯 Python 逻辑，脱离 Tk 独立可测）。"""
    if res is None or getattr(res, "ok", True) is False:
        return []
    rep = getattr(res, "report", None)
    if rep is None:
        return []
    kind = getattr(rep, "kind", None)
    meta = getattr(rep, "meta", None)
    if not isinstance(meta, dict):
        return []

    if kind == "lint":
        fixable_count = int(meta.get("fixable_count", 0) or 0)
        fixed = int(meta.get("fixed", 0) or 0)
        if fixable_count > 0 and fixed == 0:
            return [{
                "label": f"一键修复 ({fixable_count} 项)",
                "action": "submit",
                "prompt": "一键修复当前画布可安全修复的化学检查问题",
                "kind": "lint_fix",
            }]
        return []

    if meta.get("needs_confirmation") and meta.get("candidates"):
        chips: list[dict] = []
        for idx, cand in enumerate(list(meta.get("candidates") or [])[:6], 1):
            raw_desc = ""
            if isinstance(cand, dict):
                for key in ("label", "summary", "text", "name", "id"):
                    val = cand.get(key)
                    if val is not None and str(val).strip():
                        raw_desc = str(val).strip()
                        break
                if not raw_desc:
                    raw_desc = f"对象 {idx}"
            else:
                raw_desc = str(cand).strip() or f"对象 {idx}"
            raw_desc = " ".join(raw_desc.split())
            short_desc = raw_desc if len(raw_desc) <= 22 else raw_desc[:21] + "…"
            chips.append({
                "label": f"确认 {idx}. {short_desc}",
                "action": "submit",
                "prompt": str(idx),
                "kind": "disambiguate",
            })
        chips.append({
            "label": "取消",
            "action": "cancel_confirm",
            "prompt": "取消",
            "kind": "cancel",
        })
        return chips

    return []


class PanelController:
    def __init__(self, view, cfg: dict, *, runner_factory, save_cfg=None, thread_factory=threading.Thread):
        self.view, self.cfg = view, cfg
        self._runner_factory, self._save_cfg, self._thread = runner_factory, save_cfg, thread_factory
        self.api_key = cfg.get("api_key") or env_api_key(get_api_base(cfg))
        self.api_base = get_api_base(cfg)
        self.style = cfg.get("style", "ACS 1996")
        self.confidential_mode: bool = is_confidential_mode(cfg)
        self.active_profile: str = get_active_profile_name(cfg)
        self.busy = False
        self._q: queue.Queue = queue.Queue()
        self.last_result = None
        self.last_runner = None
        self.last_markdown_table: str = ""
        self.undo_stack: list[UndoEntry] = []
        self.redo_stack: list[UndoEntry] = []
        self.history: list[str] = []
        self.history_idx: int = -1
        self.pending_confirmation: dict | None = None
        self._pending_label: str = ""
        self.memory: SessionMemory = SessionMemory()
        self._notify_view_badges()

    def _notify_view_badges(self) -> None:
        if hasattr(self.view, "set_confidential_badge"):
            self.view.set_confidential_badge(self.confidential_mode, self.active_profile)

    def _notify_followup_chips(self, chips: list[dict]) -> None:
        fn = getattr(self.view, "show_followup_chips", None)
        if callable(fn):
            fn(chips)
        elif not chips:
            clr = getattr(self.view, "clear_followup_chips", None)
            if callable(clr):
                clr()

    def cancel_confirmation(self) -> None:
        """取消待消歧确认状态并收起后续操作芯片。"""
        self.pending_confirmation = None
        self._notify_followup_chips([])
        self.view.set_status("")
        self.view.show_message("已取消操作。", "info")
        self.view.focus_input()

    # ------------------------------------------------------------ 历史记录与辅助
    def _record_history(self, text: str) -> None:
        if not self.history or self.history[-1] != text:
            self.history.append(text)
        self.history_idx = len(self.history)

    def get_slash_completions(self, text: str, *, limit: int = 12) -> list[SlashCompletion]:
        """返回当前输入对应的确定性 Slash 快捷补全候选（透传当前 Profile 列表）。"""
        return complete_slash(text, profiles=self.list_profiles(), limit=limit)

    def history_prev(self) -> str | None:
        """翻看上一条输入记录（方向键上）。"""
        if not self.history:
            return None
        if self.history_idx > 0:
            self.history_idx -= 1
        elif self.history_idx == -1:
            self.history_idx = len(self.history) - 1
        return self.history[self.history_idx]

    def history_next(self) -> str | None:
        """翻看下一条输入记录（方向键下）。"""
        if not self.history:
            return None
        if self.history_idx < len(self.history) - 1:
            self.history_idx += 1
            return self.history[self.history_idx]
        self.history_idx = len(self.history)
        return ""

    # ------------------------------------------------------------ 选区与撤销操作
    def read_selection(self) -> bool:
        """在后台线程读取当前 ChemDraw 选区结构并填入输入框，不阻塞界面主线程。"""
        if self.busy:
            self.view.show_message("正在处理请求，请稍等。", "info")
            return False
        self.busy = True
        self._notify_followup_chips([])
        self.view.set_busy(True)
        self.view.set_status("读取选区")
        runner = self._runner_factory(self.cfg, self._on_event)

        def _do_read():
            try:
                ctx = runner.get_selection_context() if hasattr(runner, "get_selection_context") else None
                self._q.put(("selection", ctx, None))
            except Exception as e:                             # noqa: BLE001
                self._q.put(("selection_error", str(e), None))

        self._thread(target=_do_read, daemon=True).start()
        return True

    def history_summary(self) -> str:
        """返回当前可撤销与可重做步骤摘要。"""
        if not self.undo_stack and not self.redo_stack:
            return "当前暂无可撤销或可重做的操作记录。"
        lines: list[str] = []
        if self.undo_stack:
            lines.append(f"可撤销步骤（共 {len(self.undo_stack)} 步，由新到旧）：")
            for idx, raw in enumerate(reversed(self.undo_stack), 1):
                entry = _as_undo_entry(raw)
                lbl = entry.label or entry.action or "画布操作"
                lines.append(f"  {idx}. {lbl}")
        if self.redo_stack:
            lines.append(f"可重做步骤（共 {len(self.redo_stack)} 步）：")
            for idx, raw in enumerate(reversed(self.redo_stack), 1):
                entry = _as_undo_entry(raw)
                lbl = entry.label or entry.action or "画布操作"
                lines.append(f"  {idx}. {lbl}")
        return "\n".join(lines)

    def show_history(self) -> bool:
        self.view.show_message(self.history_summary(), "info")
        self.view.focus_input()
        return True

    def undo(self, steps: int = 1) -> bool:
        """撤销最近 N 步操作，将 ChemDraw 恢复到目标步骤之前的状态（支持多步回退与逐级重做）。"""
        if self.busy:
            self.view.show_message("正在处理请求，请稍等。", "info")
            return False
        req_steps = max(1, int(steps))
        if self.undo_stack:
            actual_steps = min(req_steps, len(self.undo_stack))
            popped = [_as_undo_entry(self.undo_stack.pop()) for _ in range(actual_steps)]
            target_entry = popped[-1]
            target_runner, snap = target_entry.runner, target_entry.snapshot
            from_stack = True
        elif self.last_runner and getattr(self.last_runner, "last_snapshot", None):
            actual_steps = 1
            popped = [UndoEntry(runner=self.last_runner, snapshot=self.last_runner.last_snapshot, label="上一步操作")]
            target_runner, snap = self.last_runner, self.last_runner.last_snapshot
            from_stack = False
        else:
            self.view.show_message("没有可撤销的生成记录。", "info")
            return False
        self.busy = True
        self._notify_followup_chips([])
        self.view.set_busy(True)
        self.view.set_status("正在撤销")
        msg_prefix = f"正在撤销最近 {actual_steps} 步操作…" if actual_steps > 1 else "正在恢复到生成前状态…"
        self.view.show_message(msg_prefix, "info")
        before_undo_mem_ver = self.memory.current_version

        def _do_undo():
            try:
                before_undo = target_runner.export_snapshot() if hasattr(target_runner, "export_snapshot") else None
                target_runner.last_snapshot = snap
                res = target_runner.undo()
                if getattr(res, "ok", False) and actual_steps > 1:
                    clamped = f"（请求 {req_steps} 步，已按上限撤销 {actual_steps} 步）" if req_steps > actual_steps else ""
                    msg = f"已连续撤销 {actual_steps} 步操作{clamped}。"
                    res.summary = msg
                    if not getattr(res, "notes", ""):
                        res.notes = msg
                self._q.put(("undo_result", res, (target_runner, snap, from_stack, before_undo, popped, before_undo_mem_ver)))
            except Exception as e:                             # noqa: BLE001
                self._q.put(("undo_crash", f"撤销失败: {e}", (target_runner, snap, from_stack, None, popped, before_undo_mem_ver)))

        self._thread(target=_do_undo, daemon=True).start()
        return True

    def redo(self, steps: int = 1) -> bool:
        """重做最近被撤销的 N 步画布操作。"""
        if self.busy:
            self.view.show_message("正在处理请求，请稍等。", "info")
            return False
        if not self.redo_stack:
            self.view.show_message("没有可重做的操作记录。", "info")
            return False
        req_steps = max(1, int(steps))
        actual_steps = min(req_steps, len(self.redo_stack))
        popped = [_as_undo_entry(self.redo_stack.pop()) for _ in range(actual_steps)]
        target_entry = popped[-1]
        target_runner, redo_snap = target_entry.runner, target_entry.snapshot
        self.busy = True
        self._notify_followup_chips([])
        self.view.set_busy(True)
        self.view.set_status("正在重做")
        msg_prefix = f"正在重做 {actual_steps} 步操作…" if actual_steps > 1 else "正在重做上一步操作…"
        self.view.show_message(msg_prefix, "info")
        before_redo_mem_ver = self.memory.current_version

        def _do_redo():
            try:
                before_redo = target_runner.export_snapshot() if hasattr(target_runner, "export_snapshot") else None
                note_msg = (
                    f"已重做 {actual_steps} 步操作。"
                    if actual_steps > 1
                    else "已重做上一步操作。"
                )
                if req_steps > actual_steps and actual_steps > 1:
                    note_msg = f"已重做 {actual_steps} 步操作（请求 {req_steps} 步，已达最新状态）。"
                if hasattr(target_runner, "restore"):
                    res = target_runner.restore(redo_snap, message=note_msg)
                else:
                    res = target_runner.undo(redo_snap)
                self._q.put(("redo_result", res, (target_runner, redo_snap, before_redo, popped, before_redo_mem_ver)))
            except Exception as e:                             # noqa: BLE001
                self._q.put(("redo_crash", f"重做失败: {e}", (target_runner, redo_snap, None, popped, before_redo_mem_ver)))

        self._thread(target=_do_redo, daemon=True).start()
        return True

    # ------------------------------------------------------------ 发送
    def _handle_slash_command(self, text: str) -> bool:
        """零 LLM 延迟确定性 Slash 命令分派：完全绕过 API Key 与公网拦截。"""
        parsed = parse_slash_command(text, default_style=self.style)
        if parsed is None:
            return False

        if parsed.kind == "history":
            self.view.clear_input()
            act = parsed.args.get("action", "list")
            steps = int(parsed.args.get("steps", 1) or 1)
            if act == "undo":
                return self.undo(steps)
            if act == "redo":
                return self.redo(steps)
            return self.show_history()

        if parsed.kind == "help":
            self.view.clear_input()
            self._record_history(text)
            self.view.show_message(parsed.message, parsed.level)
            self.view.focus_input()
            return True

        if parsed.kind == "error":
            self.view.show_message(parsed.message, "error")
            self.view.focus_input()
            return False

        if parsed.kind == "local":
            if self.busy:
                self.view.show_message("正在处理上一个请求，请稍等。", "info")
                return False
            self.view.clear_input()
            self._record_history(text)
            act = parsed.local_action
            if act == "memory_show":
                self.view.show_message(format_memory_summary(self.memory), "info")
                self.view.focus_input()
                return True
            if act == "memory_clear":
                self.memory.clear()
                self.view.show_message("已清空当前会话化学记忆。", "info")
                self.view.focus_input()
                return True
            if act == "memory_alias":
                rec = self.memory.set_alias(parsed.args["symbol"], parsed.args["target"])
                if rec.smiles:
                    msg = f"已记住会话缩写：{rec.symbol} = {rec.target} ({rec.smiles})"
                else:
                    msg = f"已记住会话缩写：{rec.symbol} = {rec.target}"
                self.view.show_message(msg, "info")
                self.view.focus_input()
                return True
            if act == "privacy_toggle":
                return self.set_confidential_mode(not self.confidential_mode)
            if act == "privacy_set":
                return self.set_confidential_mode(bool(parsed.args.get("enabled")))
            if act == "profile_list":
                profs = self.list_profiles()
                lines = ["可用配置方案（输入 /profile <名称> 切换）："]
                for p in profs:
                    mark = " ✓（当前）" if p == self.active_profile else ""
                    lines.append(f"  • {p}{mark}")
                self.view.show_message("\n".join(lines), "info")
                self.view.focus_input()
                return True
            if act == "profile_switch":
                return self.switch_profile(str(parsed.args.get("name") or ""))
            return False

        if parsed.kind == "direct_plan" and isinstance(parsed.plan, dict):
            if self.busy:
                self.view.show_message("正在处理上一个请求，请稍等。", "info")
                return False
            self._record_history(text)
            self.busy = True
            self._pending_label = parsed.label or text[:48]
            self._notify_followup_chips([])
            self.view.set_busy(True)
            self.view.set_status("执行命令")
            self.view.show_message("", "none")
            self.view.clear_input()
            runner = self._runner_factory(self.cfg, self._on_event)
            mem_snapshot = self.memory.clone()
            self._thread(
                target=self._work_direct,
                args=(runner, parsed.plan, text, mem_snapshot),
                daemon=True,
            ).start()
            return True

        return False

    def submit(self, text: str | None = None) -> bool:
        text = (text if text is not None else self.view.get_input()).strip()
        if not text:
            return False
        # 所有 `/` 开头的指令均由确定性 Slash 引擎拦截（零 LLM 延迟、无 API Key/断网可用）
        if text.startswith("/"):
            return self._handle_slash_command(text)

        # 自然语言历史控制拦截（如 "撤销" / "undo" / "查看历史"）
        hist_cmd = parse_history_command(text)
        if hist_cmd is not None:
            self.view.clear_input()
            act, steps = hist_cmd
            if act == "undo":
                return self.undo(steps)
            if act == "redo":
                return self.redo(steps)
            return self.show_history()

        alias_decls, remainder = extract_alias_declarations(text)
        if alias_decls and not remainder:
            if self.busy:
                self.view.show_message("正在处理上一个请求，请稍等。", "info")
                return False
            self.view.clear_input()
            self._record_history(text)
            saved_items = []
            for sym, tgt in alias_decls:
                rec = self.memory.set_alias(sym, tgt)
                if rec.smiles:
                    saved_items.append(f"{rec.symbol} = {rec.target} ({rec.smiles})")
                else:
                    saved_items.append(f"{rec.symbol} = {rec.target}")
            self.view.show_message("已记住会话缩写：" + "；".join(saved_items), "info")
            self.view.focus_input()
            return True

        if self.busy:
            self.view.show_message("正在处理上一个请求，请稍等。", "info")
            return False

        # 保密离线网关检查与 API Key 校验（兼容环境变量配置的本地地址与保密开关）
        effective_base = self.api_base or get_api_base(self.cfg)
        is_local = is_local_url(effective_base)
        eff_conf = self.confidential_mode or is_confidential_mode(self.cfg)
        if eff_conf and not is_local:
            self.view.show_message(
                "保密离线模式已开启，已拦截公网模型地址。请切换至「本地模型（保密）」配置（Ollama/vLLM/LM Studio）或在设置中关闭保密模式。",
                "error",
            )
            return False
        if not self.api_key and not is_local:
            self.view.show_message("请先在设置里填写 API Key。", "warn")
            self.view.open_settings()
            return False

        # 记录历史
        self._record_history(text)

        work_text = text
        if alias_decls and remainder:
            for sym, tgt in alias_decls:
                self.memory.set_alias(sym, tgt)
            work_text = remainder

        self.busy = True
        self._pending_label = work_text[:48]
        self._notify_followup_chips([])
        self.view.set_busy(True)
        self.view.set_status("Thinking")
        self.view.show_message("", "none")
        self.view.clear_input()
        runner = self._runner_factory(self.cfg, self._on_event)
        mem_snapshot = self.memory.clone()

        self._thread(target=self._work, args=(runner, work_text, mem_snapshot), daemon=True).start()
        return True

    def _on_event(self, kind: str, info: dict) -> None:           # 在后台线程里被调用
        self._q.put(("event", kind, info))

    @staticmethod
    def _match_confirmation_reply(text: str, candidates: list[dict]) -> dict | None:
        s = (text or "").strip()
        m_idx = re.fullmatch(r"(?:第\s*)?(\d+)\s*(?:个|项|号)?", s)
        if m_idx:
            idx = int(m_idx.group(1)) - 1
            if 0 <= idx < len(candidates):
                return candidates[idx]
        m_id = re.fullmatch(r"#?(\d+)", s)
        if m_id:
            tid = m_id.group(1)
            for c in candidates:
                if str(c.get("id")) == tid:
                    return c
        return None

    def _work_direct(self, runner, plan: dict, raw_request: str, mem_snapshot: SessionMemory | None = None) -> None:
        """后台线程执行零 LLM 延迟确定性 plan，结果复用既有 pump/_finish 闭环。"""
        try:
            if mem_snapshot is not None and hasattr(runner, "session_memory"):
                runner.session_memory = mem_snapshot
            if hasattr(runner, "run_direct_plan"):
                res = runner.run_direct_plan(plan, raw_request=raw_request)
            else:
                from ..runner.common import RunResult
                res = RunResult(False, "当前执行器不支持零延迟直调命令。")
            self._q.put(("result", res, runner))
        except Exception as e:                                    # noqa: BLE001
            _LOG.exception("后台直调命令执行异常")
            self._q.put(("crash", f"{type(e).__name__}: {e}", None))

    def _work(self, runner, text: str, mem_snapshot: SessionMemory | None = None) -> None:
        try:
            if mem_snapshot is not None and hasattr(runner, "session_memory"):
                runner.session_memory = mem_snapshot
            final_prompt = text
            if self.pending_confirmation:
                cands = self.pending_confirmation.get("candidates") or []
                orig_req = self.pending_confirmation.get("request") or ""
                chosen = self._match_confirmation_reply(text, cands)
                if chosen is not None:
                    self._pending_label = f"{orig_req} (#{chosen.get('id')})"[:48]
                    final_prompt = (
                        f"[用户确认目标对象: id={chosen.get('id')} ({chosen.get('summary', '')})] "
                        f"原请求：{orig_req}"
                    )
                else:
                    cand_desc = "; ".join(f"{i+1}. id={c.get('id')} {c.get('summary', '')}" for i, c in enumerate(cands))
                    final_prompt = f"[待消歧候选: {cand_desc}] 原请求：{orig_req}；用户补充：{text}"

            sel_triggers = (
                "选中", "选区", "这几个结构", "当前结构", "修改它",
                "把它", "这个", "替换", "换成", "改为", "改成",
                "拉长", "缩短", "加长", "箭头", "文字", "条件", "温度", "收率",
            )
            if any(w in text for w in sel_triggers):
                if hasattr(runner, "get_selection_context"):
                    try:
                        sel_ctx = runner.get_selection_context()
                        if sel_ctx:
                            final_prompt = f"{sel_ctx} 用户要求：{final_prompt}"
                    except Exception as e:                      # noqa: BLE001
                        _LOG.warning("读取选区上下文失败: %s", e)
            if mem_snapshot is not None and not mem_snapshot.is_empty:
                is_local = is_local_url(self.api_base or get_api_base(self.cfg))
                mem_ctx = mem_snapshot.format_context(text, compact=is_local)
                if mem_ctx:
                    final_prompt = f"{mem_ctx}\n{final_prompt}"
            res = runner.run(final_prompt, self.api_key)
            self._q.put(("result", res, runner))
        except Exception as e:                                    # noqa: BLE001  兜底，界面绝不能卡在 Thinking
            _LOG.exception("后台执行异常")
            self._q.put(("crash", f"{type(e).__name__}: {e}", None))

    # ------------------------------------------------------------ 界面线程
    def pump(self) -> None:
        """取出后台线程送来的事件并更新界面。由界面线程定时调用。"""
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                return
            kind = item[0]
            if kind == "event":
                text = progress_text(item[1], item[2])
                if text:
                    self.view.set_status(text)
            elif kind == "result":
                self._finish(item[1], item[2])
            elif kind == "undo_result":
                res, meta = item[1], item[2]
                popped = list(meta[4]) if (meta and len(meta) >= 5 and meta[4]) else []
                before_undo_mem_ver = meta[5] if (meta and len(meta) >= 6) else None
                if res.ok:
                    if popped and popped[-1].memory_version is not None:
                        self.memory.restore_version(popped[-1].memory_version)
                    before_undo = meta[3] if (meta and len(meta) >= 4) else None
                    if before_undo and popped:
                        # popped[0] 为最新操作，popped[-1] 为本次恢复到的目标快照
                        newest = popped[0]
                        self.redo_stack.append(
                            UndoEntry(
                                runner=newest.runner,
                                snapshot=before_undo,
                                label=newest.label,
                                action=newest.action,
                                memory_version=before_undo_mem_ver,
                            )
                        )
                        for idx in range(len(popped) - 1):
                            nxt = popped[idx + 1]
                            cur = popped[idx]
                            self.redo_stack.append(
                                UndoEntry(
                                    runner=nxt.runner,
                                    snapshot=cur.snapshot,
                                    label=nxt.label,
                                    action=nxt.action,
                                    memory_version=cur.memory_version,
                                )
                            )
                        while len(self.redo_stack) > MAX_UNDO:
                            self.redo_stack.pop(0)
                elif meta and meta[2] and popped:
                    for entry in reversed(popped):
                        self.undo_stack.append(entry)
                self._finish(res, None)
            elif kind == "undo_crash":
                msg, meta = item[1], item[2]
                popped = list(meta[4]) if (meta and len(meta) >= 5 and meta[4]) else []
                if meta and meta[2] and popped:
                    for entry in reversed(popped):
                        self.undo_stack.append(entry)
                self.busy = False
                self.view.set_busy(False)
                self.view.set_status("出错了")
                self.view.show_message(f"程序出错：{msg}", "error")
            elif kind == "redo_result":
                res, meta = item[1], item[2]
                popped = list(meta[3]) if (meta and len(meta) >= 4 and meta[3]) else []
                before_redo_mem_ver = meta[4] if (meta and len(meta) >= 5) else None
                if res.ok:
                    if popped and popped[-1].memory_version is not None:
                        self.memory.restore_version(popped[-1].memory_version)
                    before_redo = meta[2] if (meta and len(meta) >= 3) else None
                    if before_redo and popped:
                        first_r = popped[0]
                        self.undo_stack.append(
                            UndoEntry(
                                runner=first_r.runner,
                                snapshot=before_redo,
                                label=first_r.label,
                                action=first_r.action,
                                memory_version=before_redo_mem_ver,
                            )
                        )
                        for idx in range(1, len(popped)):
                            cur_r = popped[idx]
                            prev_r = popped[idx - 1]
                            self.undo_stack.append(
                                UndoEntry(
                                    runner=cur_r.runner,
                                    snapshot=prev_r.snapshot,
                                    label=cur_r.label,
                                    action=cur_r.action,
                                    memory_version=prev_r.memory_version,
                                )
                            )
                        while len(self.undo_stack) > MAX_UNDO:
                            self.undo_stack.pop(0)
                        self.last_runner = meta[0]
                elif meta and popped:
                    for entry in reversed(popped):
                        self.redo_stack.append(entry)
                self._finish(res, None)
            elif kind == "redo_crash":
                msg, meta = item[1], item[2]
                popped = list(meta[3]) if (meta and len(meta) >= 4 and meta[3]) else []
                if meta and popped:
                    for entry in reversed(popped):
                        self.redo_stack.append(entry)
                self.busy = False
                self.view.set_busy(False)
                self.view.set_status("出错了")
                self.view.show_message(f"程序出错：{msg}", "error")
            elif kind == "selection":
                self.busy = False
                self.view.set_busy(False)
                self.view.set_status("")
                ctx = item[1]
                if ctx:
                    if hasattr(self.view, "set_input"):
                        self.view.set_input(ctx + " ")
                    self.view.show_message("已读取 ChemDraw 选区结构，可在此基础上继续输入编辑指令。", "info")
                    self.view.focus_input()
                else:
                    self.view.show_message("未检测到选区或未选中有效结构，请在 ChemDraw 中框选结构后再试。", "warn")
            elif kind == "selection_error":
                self.busy = False
                self.view.set_busy(False)
                self.view.set_status("")
                self.view.show_message(f"读取选区失败：{item[1]}", "error")
            elif kind == "crash":
                self.busy = False
                self.view.set_busy(False)
                self.view.set_status("出错了")
                self.view.show_message(f"程序出错：{item[1]}", "error")

    def _finish(self, res, runner=None) -> None:
        self.busy = False
        self.last_result = res
        rep = getattr(res, "report", None)
        meta = getattr(rep, "meta", None) if rep is not None else None
        if getattr(rep, "kind", None) == "history_control" and isinstance(meta, dict):
            self.view.set_busy(False)
            act = meta.get("action", "undo")
            steps = int(meta.get("steps", 1) or 1)
            if act == "undo":
                self.undo(steps)
            elif act == "redo":
                self.redo(steps)
            else:
                self.show_history()
            return
        if isinstance(meta, dict) and meta.get("needs_confirmation"):
            self.pending_confirmation = {
                "request": self._pending_label or "",
                "candidates": list(meta.get("candidates") or []),
            }
            self.view.set_busy(False)
            self.view.set_status("待确认")
            msg, level = format_result(res)
            self.view.show_message(msg, level)
            self._notify_followup_chips(build_followup_chips(res))
            self.view.focus_input()
            return
        if isinstance(meta, dict) and meta.get("markdown_table"):
            self.last_markdown_table = str(meta["markdown_table"])
        if res.ok and runner is not None:
            self.pending_confirmation = None
            before_mem_ver = self.memory.current_version
            mem_update = getattr(runner, "last_memory_update", None)
            if not mem_update and isinstance(meta, dict):
                mem_update = meta.get("memory_update")
            if mem_update:
                self.memory.apply_update(mem_update)
            snap = getattr(runner, "last_snapshot", None)
            if not snap and getattr(res, "report", None) is not None:
                snap = getattr(res.report, "snapshot", None)
            if snap:
                action_kind = getattr(rep, "kind", "") or "draw"
                label = self._pending_label or res.summary or action_kind
                self.undo_stack.append(
                    UndoEntry(
                        runner=runner,
                        snapshot=snap,
                        label=label,
                        action=action_kind,
                        memory_version=before_mem_ver,
                    )
                )
                if len(self.undo_stack) > MAX_UNDO:
                    self.undo_stack.pop(0)
                self.redo_stack.clear()
                self.last_runner = runner
        self.view.set_busy(False)
        self.view.set_status(f"{res.elapsed:.1f} s" if res.ok else "失败")        # 视频里完成后显示总耗时
        msg, level = format_result(res)
        self.view.show_message(msg, level)
        self._notify_followup_chips(build_followup_chips(res))
        self.view.focus_input()

    # ------------------------------------------------------------ 设置与多 Profile
    def list_profiles(self) -> list[str]:
        return list_config_profiles(self.cfg)

    def _persist_cfg(self) -> None:
        if self._save_cfg:
            try:
                self._save_cfg(self.cfg)
            except OSError:
                self.view.show_message("设置没能保存到磁盘（本次运行仍然有效）。", "warn")

    def switch_profile(self, name: str) -> bool:
        """切换多 Profile 配置（如“云端模型 ↔ 本地模型（保密）”）并同步保密网关与视图状态。"""
        if self.busy:
            self.view.show_message("正在处理请求，请稍等。", "info")
            return False
        try:
            updated = switch_config_profile(self.cfg, name)
        except KeyError as e:
            self.view.show_message(str(e), "warn")
            return False
        self.cfg.clear()
        self.cfg.update(updated)
        self.api_key = self.cfg.get("api_key") or env_api_key(get_api_base(self.cfg))
        self.api_base = get_api_base(self.cfg)
        self.style = self.cfg.get("style", "ACS 1996")
        self.confidential_mode = is_confidential_mode(self.cfg)
        self.active_profile = get_active_profile_name(self.cfg)
        set_process_confidential_mode(self.confidential_mode)
        self._notify_view_badges()
        self._persist_cfg()
        note = "（保密离线模式）" if self.confidential_mode else ""
        self.view.show_message(f"已切换至配置「{self.active_profile}」{note}。", "info")
        self.view.focus_input()
        return True

    def set_confidential_mode(self, enabled: bool) -> bool:
        """开启或关闭保密离线模式并同步写入当前激活 Profile。"""
        if self.busy:
            self.view.show_message("正在处理请求，请稍等。", "info")
            return False
        self.confidential_mode = bool(enabled)
        self.cfg["confidential_mode"] = self.confidential_mode
        if isinstance(self.cfg.get("profiles"), dict) and self.active_profile in self.cfg["profiles"]:
            prof = self.cfg["profiles"][self.active_profile]
            if isinstance(prof, dict):
                prof["confidential_mode"] = self.confidential_mode
        set_process_confidential_mode(self.confidential_mode)
        self._notify_view_badges()
        self._persist_cfg()
        msg = (
            "已开启保密离线模式（已阻断 PubChem 等公网请求）。"
            if self.confidential_mode
            else "已关闭保密离线模式。"
        )
        self.view.show_message(msg, "info")
        self.view.focus_input()
        return True

    def apply_settings(self, *, api_key: str, model: str, native_labels: bool, compact_rows: bool,
                       remember: bool, api_base: str = "", style: str = "",
                       confidential_mode: bool | None = None, profile: str | None = None) -> None:
        self.api_key = api_key.strip()
        if api_base:
            self.api_base = api_base.strip()
            self.cfg["api_base"] = self.api_base
        elif "api_base" in self.cfg:
            self.cfg.pop("api_base", None)
            self.api_base = get_api_base(self.cfg)
        else:
            self.api_base = get_api_base(self.cfg)

        if style:
            self.style = style.strip()
            self.cfg["style"] = self.style
        elif "style" in self.cfg:
            self.style = "ACS 1996"
            self.cfg.pop("style", None)

        self.cfg["model"] = model.strip() or self.cfg.get("model", "")
        self.cfg["native_labels"] = bool(native_labels)
        self.cfg["compact_rows"] = bool(compact_rows)
        if confidential_mode is not None:
            self.confidential_mode = bool(confidential_mode)
            self.cfg["confidential_mode"] = self.confidential_mode
            set_process_confidential_mode(self.confidential_mode)
        elif "confidential_mode" in self.cfg:
            self.confidential_mode = bool(self.cfg["confidential_mode"])
        if remember:
            self.cfg["api_key"] = self.api_key
        else:
            self.cfg.pop("api_key", None)

        if profile is not None or isinstance(self.cfg.get("profiles"), dict):
            target_prof = (profile or "").strip() or self.active_profile
            prof_data = {
                "api_base": api_base.strip() if api_base else "",
                "model": self.cfg.get("model", ""),
                "style": self.cfg.get("style", self.style),
                "native_labels": bool(native_labels),
                "compact_rows": bool(compact_rows),
                "confidential_mode": self.confidential_mode,
            }
            if remember and self.api_key:
                prof_data["api_key"] = self.api_key
            updated = upsert_profile(self.cfg, target_prof, prof_data, activate=True)
            if not remember:
                updated["profiles"][target_prof].pop("api_key", None)
                updated.pop("api_key", None)
            self.cfg.clear()
            self.cfg.update(updated)
            self.active_profile = get_active_profile_name(self.cfg)

        self._notify_view_badges()
        self._persist_cfg()
