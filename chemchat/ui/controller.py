"""ChemChat 面板的控制逻辑（纯 Python，不依赖 tkinter，所以可以完整测试）。

视图（view）只需要实现这些方法：
  set_status(text) · set_busy(bool) · show_message(text, level) · clear_input() · get_input()
  focus_input() · open_settings() · after(ms, fn)

线程模型：绘制在后台线程里跑，进度事件放进队列；界面线程定时调用 pump() 取出来更新界面。"""
from __future__ import annotations
import os
import queue
import threading

from ..config import get_api_base, is_local_url
from ..log import get_logger

_LOG = get_logger(__name__)
MAX_WARNINGS_SHOWN = 4
MAX_UNDO = 20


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
    if getattr(getattr(res, "report", None), "kind", None) == "lint":
        meta = getattr(res.report, "meta", None) or {}
        has_issues = bool(meta.get("error_count") or meta.get("warning_count") or res.warnings)
        return (res.notes or res.summary), ("warn" if has_issues else "info")
    if getattr(getattr(res, "report", None), "kind", None) == "properties":
        return (res.notes or res.summary), ("warn" if res.warnings else "info")
    lines = []
    if res.mode == "file":
        lines.append("实时插入不可用，已生成文件并打开。")
    if res.notes:
        lines.append(res.notes)
    ws = list(res.warnings)
    shown = ws[:MAX_WARNINGS_SHOWN]
    lines += [f"⚠ {w}" for w in shown]
    if len(ws) > len(shown):
        lines.append(f"…还有 {len(ws) - len(shown)} 条提示")
    if not lines:
        return "", "none"
    return "\n".join(lines), ("warn" if (ws or res.mode == "file") else "info")


class PanelController:
    def __init__(self, view, cfg: dict, *, runner_factory, save_cfg=None, thread_factory=threading.Thread):
        self.view, self.cfg = view, cfg
        self._runner_factory, self._save_cfg, self._thread = runner_factory, save_cfg, thread_factory
        self.api_key = cfg.get("api_key") or os.environ.get("DEEPSEEK_API_KEY", "")
        self.api_base = get_api_base(cfg)
        self.style = cfg.get("style", "ACS 1996")
        self.busy = False
        self._q: queue.Queue = queue.Queue()
        self.last_result = None
        self.last_runner = None
        self.last_markdown_table: str = ""
        self.undo_stack: list[tuple[object, str]] = []
        self.redo_stack: list[tuple[object, str]] = []
        self.history: list[str] = []
        self.history_idx: int = -1

    # ------------------------------------------------------------ 历史记录与辅助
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

    def undo(self) -> bool:
        """撤销上一次生成，一键将 ChemDraw 恢复到生成前状态（支持多步快照栈）。"""
        if self.busy:
            self.view.show_message("正在处理请求，请稍等。", "info")
            return False
        if self.undo_stack:
            target_runner, snap = self.undo_stack.pop()
            from_stack = True
        elif self.last_runner and getattr(self.last_runner, "last_snapshot", None):
            target_runner, snap = self.last_runner, self.last_runner.last_snapshot
            from_stack = False
        else:
            self.view.show_message("没有可撤销的生成记录。", "info")
            return False
        self.busy = True
        self.view.set_busy(True)
        self.view.set_status("正在撤销")
        self.view.show_message("正在恢复到生成前状态…", "info")

        def _do_undo():
            try:
                before_undo = target_runner.export_snapshot() if hasattr(target_runner, "export_snapshot") else None
                target_runner.last_snapshot = snap
                res = target_runner.undo()
                self._q.put(("undo_result", res, (target_runner, snap, from_stack, before_undo)))
            except Exception as e:                             # noqa: BLE001
                self._q.put(("undo_crash", f"撤销失败: {e}", (target_runner, snap, from_stack, None)))

        self._thread(target=_do_undo, daemon=True).start()
        return True

    def redo(self) -> bool:
        """重做上一次被撤销的画布操作。"""
        if self.busy:
            self.view.show_message("正在处理请求，请稍等。", "info")
            return False
        if not self.redo_stack:
            self.view.show_message("没有可重做的操作记录。", "info")
            return False
        target_runner, redo_snap = self.redo_stack.pop()
        self.busy = True
        self.view.set_busy(True)
        self.view.set_status("正在重做")
        self.view.show_message("正在重做上一步操作…", "info")

        def _do_redo():
            try:
                before_redo = target_runner.export_snapshot() if hasattr(target_runner, "export_snapshot") else None
                if hasattr(target_runner, "restore"):
                    res = target_runner.restore(redo_snap, message="已重做上一步操作。")
                else:
                    res = target_runner.undo(redo_snap)
                self._q.put(("redo_result", res, (target_runner, redo_snap, before_redo)))
            except Exception as e:                             # noqa: BLE001
                self._q.put(("redo_crash", f"重做失败: {e}", (target_runner, redo_snap, None)))

        self._thread(target=_do_redo, daemon=True).start()
        return True

    # ------------------------------------------------------------ 发送
    def submit(self, text: str | None = None) -> bool:
        text = (text if text is not None else self.view.get_input()).strip()
        if not text:
            return False
        # 快捷指令支持
        if text.lower() in ("/undo", "撤销", "undo"):
            self.view.clear_input()
            return self.undo()
        if text.lower() in ("/redo", "重做", "redo"):
            self.view.clear_input()
            return self.redo()

        if self.busy:
            self.view.show_message("正在处理上一个请求，请稍等。", "info")
            return False

        # 检查是否为本地模型或需要 API Key（兼容环境变量配置的本地地址）
        effective_base = self.api_base or get_api_base(self.cfg)
        is_local = is_local_url(effective_base)
        if not self.api_key and not is_local:
            self.view.show_message("请先在设置里填写 API Key。", "warn")
            self.view.open_settings()
            return False

        # 记录历史
        if not self.history or self.history[-1] != text:
            self.history.append(text)
        self.history_idx = len(self.history)

        self.busy = True
        self.view.set_busy(True)
        self.view.set_status("Thinking")
        self.view.show_message("", "none")
        self.view.clear_input()
        runner = self._runner_factory(self.cfg, self._on_event)

        self._thread(target=self._work, args=(runner, text), daemon=True).start()
        return True

    def _on_event(self, kind: str, info: dict) -> None:           # 在后台线程里被调用
        self._q.put(("event", kind, info))

    def _work(self, runner, text: str) -> None:
        try:
            final_prompt = text
            if any(w in text for w in ("选中", "选区", "这几个结构", "当前结构", "修改它")):
                if hasattr(runner, "get_selection_context"):
                    try:
                        sel_ctx = runner.get_selection_context()
                        if sel_ctx:
                            final_prompt = f"{sel_ctx} 用户要求：{text}"
                    except Exception as e:                      # noqa: BLE001
                        _LOG.warning("读取选区上下文失败: %s", e)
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
                if res.ok:
                    if meta and len(meta) >= 4 and meta[3]:
                        self.redo_stack.append((meta[0], meta[3]))
                        if len(self.redo_stack) > MAX_UNDO:
                            self.redo_stack.pop(0)
                elif meta and meta[2]:
                    self.undo_stack.append((meta[0], meta[1]))
                self._finish(res, None)
            elif kind == "undo_crash":
                msg, meta = item[1], item[2]
                if meta and meta[2]:
                    self.undo_stack.append((meta[0], meta[1]))
                self.busy = False
                self.view.set_busy(False)
                self.view.set_status("出错了")
                self.view.show_message(f"程序出错：{msg}", "error")
            elif kind == "redo_result":
                res, meta = item[1], item[2]
                if res.ok:
                    if meta and meta[2]:
                        self.undo_stack.append((meta[0], meta[2]))
                        if len(self.undo_stack) > MAX_UNDO:
                            self.undo_stack.pop(0)
                        self.last_runner = meta[0]
                elif meta:
                    self.redo_stack.append((meta[0], meta[1]))
                self._finish(res, None)
            elif kind == "redo_crash":
                msg, meta = item[1], item[2]
                if meta:
                    self.redo_stack.append((meta[0], meta[1]))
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
        if isinstance(meta, dict) and meta.get("markdown_table"):
            self.last_markdown_table = str(meta["markdown_table"])
        if res.ok and runner is not None:
            snap = getattr(runner, "last_snapshot", None)
            if not snap and getattr(res, "report", None) is not None:
                snap = getattr(res.report, "snapshot", None)
            if snap:
                self.undo_stack.append((runner, snap))
                if len(self.undo_stack) > MAX_UNDO:
                    self.undo_stack.pop(0)
                self.redo_stack.clear()
                self.last_runner = runner
        self.view.set_busy(False)
        self.view.set_status(f"{res.elapsed:.1f} s" if res.ok else "失败")        # 视频里完成后显示总耗时
        msg, level = format_result(res)
        self.view.show_message(msg, level)
        self.view.focus_input()

    # ------------------------------------------------------------ 设置
    def apply_settings(self, *, api_key: str, model: str, native_labels: bool, compact_rows: bool,
                       remember: bool, api_base: str = "", style: str = "") -> None:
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
        if remember:
            self.cfg["api_key"] = self.api_key
        else:
            self.cfg.pop("api_key", None)
        if self._save_cfg:
            try:
                self._save_cfg(self.cfg)
            except OSError:
                self.view.show_message("设置没能保存到磁盘（本次运行仍然有效）。", "warn")
