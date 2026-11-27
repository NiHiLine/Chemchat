"""ChemChat 面板的控制逻辑（纯 Python，不依赖 tkinter，所以可以完整测试）。

视图（view）只需要实现这些方法：
  set_status(text) · set_busy(bool) · show_message(text, level) · clear_input() · get_input()
  focus_input() · open_settings() · after(ms, fn)

线程模型：绘制在后台线程里跑，进度事件放进队列；界面线程定时调用 pump() 取出来更新界面。"""
from __future__ import annotations
import os
import queue
import threading

MAX_WARNINGS_SHOWN = 4


def progress_text(kind: str, info: dict) -> str | None:
    """进度事件 → 状态栏文字；不需要显示的事件返回 None。"""
    if kind == "thinking":
        return "Thinking"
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
        self.api_base = cfg.get("api_base", "")
        self.style = cfg.get("style", "ACS 1996")
        self.busy = False
        self._q: queue.Queue = queue.Queue()
        self.last_result = None
        self.last_runner = None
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

    # ------------------------------------------------------------ 撤销操作
    def undo(self) -> bool:
        """撤销上一次生成，一键将 ChemDraw 恢复到生成前状态。"""
        if self.busy:
            self.view.show_message("正在处理请求，请稍等。", "info")
            return False
        if not self.last_runner or not getattr(self.last_runner, "last_snapshot", None):
            self.view.show_message("没有可撤销的生成记录。", "info")
            return False
        self.busy = True
        self.view.set_busy(True)
        self.view.set_status("正在撤销")
        self.view.show_message("正在恢复到生成前状态…", "info")

        def _do_undo():
            try:
                res = self.last_runner.undo()
                self._q.put(("result", res, None))
            except Exception as e:                             # noqa: BLE001
                self._q.put(("crash", f"撤销失败: {e}", None))

        self._thread(target=_do_undo, daemon=True).start()
        return True

    # ------------------------------------------------------------ 发送
    def submit(self, text: str | None = None) -> bool:
        text = (text if text is not None else self.view.get_input()).strip()
        if not text:
            return False
        # 快捷指令支持
        if text.lower() in ("/undo", "撤销", "undo"):
            return self.undo()

        if self.busy:
            self.view.show_message("正在处理上一个请求，请稍等。", "info")
            return False

        # 检查是否为本地模型或需要 API Key
        is_local = any(h in self.api_base.lower() for h in ("localhost", "127.0.0.1", "::1", "192.168.", "10."))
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
        self.last_runner = runner

        # 选区感知：若提示词包含选区相关词汇，自动附加 ChemDraw 选区信息
        final_prompt = text
        if any(w in text for w in ("选中", "选区", "这几个结构", "当前结构", "修改它")):
            try:
                sel_ctx = runner.get_selection_context()
                if sel_ctx:
                    final_prompt = f"{sel_ctx} 用户要求：{text}"
            except Exception:
                pass

        self._thread(target=self._work, args=(runner, final_prompt), daemon=True).start()
        return True

    def _on_event(self, kind: str, info: dict) -> None:           # 在后台线程里被调用
        self._q.put(("event", kind, info))

    def _work(self, runner, text: str) -> None:
        try:
            res = runner.run(text, self.api_key)
            self._q.put(("result", res, None))
        except Exception as e:                                    # noqa: BLE001  兜底，界面绝不能卡在 Thinking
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
                self._finish(item[1])
            elif kind == "crash":
                self.busy = False
                self.view.set_busy(False)
                self.view.set_status("出错了")
                self.view.show_message(f"程序出错：{item[1]}", "error")

    def _finish(self, res) -> None:
        self.busy = False
        self.last_result = res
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
            self.api_base = ""
            self.cfg.pop("api_base", None)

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
