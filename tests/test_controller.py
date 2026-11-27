import os, unittest
from chemchat.runner import RunResult
from chemchat.ui.controller import PanelController, format_result, progress_text


class FakeView:
    def __init__(self, text=""):
        self.text, self.status, self.busy, self.msgs, self.settings_opened, self.focused = text, [], [], [], 0, 0

    def get_input(self): return self.text
    def clear_input(self): self.text = ""
    def set_status(self, t): self.status.append(t)
    def set_busy(self, b): self.busy.append(b)
    def show_message(self, t, level): self.msgs.append((t, level))
    def focus_input(self): self.focused += 1
    def open_settings(self): self.settings_opened += 1
    def after(self, ms, fn): pass


class SyncThread:
    def __init__(self, target=None, args=(), daemon=None): self.t, self.a = target, args
    def start(self): self.t(*self.a)


class FakeRunner:
    def __init__(self, result=None, events=(), boom=None):
        self.result, self.events, self.boom, self.emit, self.calls = result, events, boom, None, []

    def run(self, text, key):
        self.calls.append((text, key))
        for k, i in self.events:
            self.emit(k, i)
        if self.boom:
            raise self.boom
        return self.result


def ok_result(**kw):
    d = dict(ok=True, summary="已画 20/20 个 · 自检 20/20", mode="live", drawn=20, expected=20, elapsed=90.6)
    d.update(kw)
    return RunResult(**d)


def make(view, runner, cfg=None, **kw):
    def factory(cfg_, emit):
        runner.emit = emit
        return runner
    return PanelController(view, cfg if cfg is not None else {"api_key": "sk-test"}, runner_factory=factory,
                           thread_factory=SyncThread, **kw)


class Flow(unittest.TestCase):
    def test_send_clears_input_shows_thinking_then_elapsed_like_the_video(self):
        v = FakeView("所有天然氨基酸的结构，附带中文名称")
        r = FakeRunner(ok_result(), events=[("thinking", {}), ("resolving", {"total": 20}), ("drawn", {"index": 3, "total": 20, "name": "x"}),
                                           ("fixing", {}), ("verifying", {})])
        c = make(v, r)
        self.assertTrue(c.submit())
        self.assertEqual(v.text, "")                                    # 发送后输入框清空
        self.assertEqual(v.status[0], "Thinking")
        self.assertEqual(v.busy, [True])
        self.assertTrue(c.busy)
        c.pump()
        self.assertEqual(v.status[1:], ["Thinking", "查询 20 个化合物", "绘制 3/20", "整理排版", "核对结构", "90.6 s"])
        self.assertEqual(v.busy, [True, False])
        self.assertFalse(c.busy)
        self.assertEqual(r.calls, [("所有天然氨基酸的结构，附带中文名称", "sk-test")])
        self.assertGreaterEqual(v.focused, 1)

    def test_successful_run_with_nothing_to_say_shows_no_message(self):
        v = FakeView("x")
        c = make(v, FakeRunner(ok_result()))
        c.submit()
        c.pump()
        self.assertEqual(v.msgs[-1], ("", "none"))

    def test_empty_input_is_ignored(self):
        v = FakeView("   ")
        c = make(v, FakeRunner(ok_result()))
        self.assertFalse(c.submit())
        self.assertEqual(v.status, [])

    def test_second_send_while_busy_is_rejected(self):
        v = FakeView("a")
        class Pending(SyncThread):
            def start(self): pass                                       # 不真正运行：保持 busy
        c = PanelController(v, {"api_key": "k"}, runner_factory=lambda cfg, emit: FakeRunner(ok_result()), thread_factory=Pending)
        self.assertTrue(c.submit())
        v.text = "b"
        self.assertFalse(c.submit())
        self.assertIn("正在处理", v.msgs[-1][0])

    def test_missing_api_key_opens_settings_instead_of_sending(self):
        old = os.environ.pop("DEEPSEEK_API_KEY", None)
        try:
            v = FakeView("画咖啡因")
            c = make(v, FakeRunner(ok_result()), cfg={})
            self.assertFalse(c.submit())
            self.assertEqual(v.settings_opened, 1)
            self.assertEqual(v.text, "画咖啡因")                         # 输入保留，设置好后还能发
            self.assertIn("API Key", v.msgs[-1][0])
        finally:
            if old is not None:
                os.environ["DEEPSEEK_API_KEY"] = old

    def test_failure_shows_error_and_reenables(self):
        v = FakeView("x")
        c = make(v, FakeRunner(RunResult(False, "API Key 无效", elapsed=1.2)))
        c.submit()
        c.pump()
        self.assertEqual(v.status[-1], "失败")
        self.assertEqual(v.msgs[-1], ("API Key 无效", "error"))
        self.assertEqual(v.busy[-1], False)

    def test_unexpected_exception_never_leaves_the_panel_stuck_on_thinking(self):
        v = FakeView("x")
        c = make(v, FakeRunner(boom=RuntimeError("炸了")))
        c.submit()
        c.pump()
        self.assertEqual(v.status[-1], "出错了")
        self.assertIn("炸了", v.msgs[-1][0])
        self.assertFalse(c.busy)
        self.assertEqual(v.busy[-1], False)
        v.text = "再来一次"
        r2 = FakeRunner(ok_result())
        c._runner_factory = lambda cfg, emit: (setattr(r2, "emit", emit), r2)[1]
        self.assertTrue(c.submit())                                     # 崩溃之后还能再发
        c.pump()
        self.assertEqual(v.status[-1], "90.6 s")

    def test_can_send_again_after_finishing(self):
        v = FakeView("a")
        r = FakeRunner(ok_result())
        c = make(v, r)
        c.submit(); c.pump()
        v.text = "b"
        self.assertTrue(c.submit())
        self.assertEqual([x[0] for x in r.calls], ["a", "b"])


class Formatting(unittest.TestCase):
    def test_progress_texts(self):
        self.assertEqual(progress_text("thinking", {}), "Thinking")
        self.assertEqual(progress_text("drawn", {"index": 1, "total": 20}), "绘制 1/20")
        self.assertIsNone(progress_text("log", {"text": "x"}))

    def test_warnings_are_listed_and_capped(self):
        res = ok_result(warnings=[f"w{i}" for i in range(7)], notes="按含量排序")
        text, level = format_result(res)
        self.assertEqual(level, "warn")
        self.assertIn("按含量排序", text)
        self.assertIn("⚠ w0", text)
        self.assertIn("⚠ w3", text)
        self.assertNotIn("w4", text)
        self.assertIn("还有 3 条", text)

    def test_file_mode_is_disclosed(self):
        text, level = format_result(ok_result(mode="file"))
        self.assertIn("实时插入不可用", text)
        self.assertEqual(level, "warn")

    def test_notes_only_is_info(self):
        self.assertEqual(format_result(ok_result(notes="已按教科书顺序")), ("已按教科书顺序", "info"))


class Settings(unittest.TestCase):
    def test_apply_and_persist(self):
        saved = []
        v = FakeView()
        c = make(v, FakeRunner(ok_result()), cfg={}, save_cfg=lambda cfg: saved.append(dict(cfg)))
        c.apply_settings(api_key=" sk-new ", model="deepseek-chat", native_labels=False, compact_rows=True, remember=True)
        self.assertEqual(c.api_key, "sk-new")
        self.assertEqual(saved[-1], {"model": "deepseek-chat", "native_labels": False, "compact_rows": True, "api_key": "sk-new"})
        c.apply_settings(api_key="sk-new", model="", native_labels=True, compact_rows=False, remember=False)
        self.assertNotIn("api_key", saved[-1])                          # 不记住就不写进磁盘
        self.assertEqual(c.api_key, "sk-new")                           # 但本次运行仍有效

    def test_save_failure_is_reported_not_raised(self):
        v = FakeView()
        def bad(cfg): raise OSError("disk")
        c = make(v, FakeRunner(ok_result()), cfg={}, save_cfg=bad)
        c.apply_settings(api_key="k", model="m", native_labels=True, compact_rows=False, remember=True)
        self.assertIn("没能保存", v.msgs[-1][0])


if __name__ == "__main__":
    unittest.main()
