import importlib, sys, unittest
import faketk
from chemchat.runner import RunResult
from chemchat.ui.controller import PanelController


class SyncThread:
    def __init__(self, target=None, args=(), daemon=None): self.t, self.a = target, args
    def start(self): self.t(*self.a)


class FakeRunner:
    def __init__(self, result, events=()):
        self.result, self.events, self.emit = result, events, None

    def run(self, text, key):
        for k, i in self.events:
            self.emit(k, i)
        return self.result


class PanelSmoke(unittest.TestCase):
    def setUp(self):
        self.tk, self.saved = faketk.install()
        for m in ("chemchat.ui.panel",):
            sys.modules.pop(m, None)
        import chemchat.ui as ui_pkg
        if hasattr(ui_pkg, "panel"):
            delattr(ui_pkg, "panel")
        self.mod = importlib.import_module("chemchat.ui.panel")
        self.panel = self.mod.Panel()

    def tearDown(self):
        sys.modules.pop("chemchat.ui.panel", None)
        faketk.uninstall(self.saved)

    def bind(self, result, events=(), cfg=None):
        r = FakeRunner(result, events)
        c = PanelController(self.panel, cfg if cfg is not None else {"api_key": "sk"},
                            runner_factory=lambda cfg_, emit: (setattr(r, "emit", emit), r)[1], thread_factory=SyncThread)
        self.panel.bind_controller(c)
        return c, r

    def test_builds_borderless_topmost_panel_with_placeholder(self):
        p = self.panel
        self.assertEqual(p.get_input(), "")                         # 占位符不算输入
        self.assertEqual(p.entry.get(), self.mod.PLACEHOLDER)
        self.assertEqual(p.send_btn.text, "发送 ↗")
        self.assertTrue(hasattr(p.root, "geom"))
        self.assertTrue(p.root.geom.startswith(f"{self.mod.W}x"))

    def test_focus_hides_placeholder_and_blur_restores_it(self):
        p = self.panel
        p._focus_in()
        self.assertEqual(p.entry.get(), "")
        p.entry.insert(0, "画咖啡因")
        p._focus_out()
        self.assertEqual(p.entry.get(), "画咖啡因")                    # 有内容时不恢复占位符
        self.assertEqual(p.get_input(), "画咖啡因")
        p.entry.delete(0, "end")
        p._focus_out()
        self.assertEqual(p.get_input(), "")
        self.assertEqual(p.entry.get(), self.mod.PLACEHOLDER)

    def test_send_flow_like_the_video(self):
        p = self.panel
        c, r = self.bind(RunResult(True, "已画 20/20 个 · 自检 20/20", elapsed=90.6),
                         events=[("thinking", {}), ("drawn", {"index": 5, "total": 20, "name": "x"})])
        p._focus_in()
        p.entry.insert(0, "所有天然氨基酸的结构，附带中文名称")
        p.entry.bindings["<Return>"](None)                          # 回车发送
        self.assertEqual(p.status.text, "Thinking")
        self.assertEqual(p.send_btn.cfg["state"], "disabled")        # 处理中不能重复发送
        self.assertEqual(p.get_input(), "")                          # 发送后输入框清空，占位符回来
        c.pump()
        self.assertEqual(p.status.text, "90.6 s")                    # 完成后显示总耗时
        self.assertEqual(p.send_btn.cfg["state"], "normal")
        self.assertFalse(p.msg.packed)                               # 没有警告就不占地方

    def test_warnings_are_shown_and_expand_shows_everything(self):
        p = self.panel
        c, _ = self.bind(RunResult(True, "ok", elapsed=3.0, warnings=[f"警告{i}" for i in range(3)], notes="说明"))
        p._focus_in(); p.entry.insert(0, "x"); p._on_send(); c.pump()
        self.assertTrue(p.msg.packed)
        self.assertIn("说明", p.msg.text)
        self.assertEqual(len(p.msg.text.splitlines()), 3)             # 折叠时最多 3 行
        p.toggle_expand()
        self.assertEqual(len(p.msg.text.splitlines()), 4)             # 展开：说明 + 3 条警告
        self.assertEqual(p.msg.cfg["fg"], self.mod.LEVEL_COLOR["warn"])

    def test_error_message_is_red(self):
        p = self.panel
        c, _ = self.bind(RunResult(False, "API Key 无效", elapsed=1.0))
        p._focus_in(); p.entry.insert(0, "x"); p._on_send(); c.pump()
        self.assertEqual(p.msg.cfg["fg"], self.mod.LEVEL_COLOR["error"])
        self.assertEqual(p.status.text, "失败")

    def test_collapse_and_restore(self):
        p = self.panel
        p.body.pack()
        p.show_message("hi", "info")
        p.toggle_collapse()
        self.assertFalse(p.body.packed)                               # 折叠：只剩标题栏
        self.assertFalse(p.msg.packed)
        p.toggle_collapse()
        self.assertTrue(p.body.packed)
        self.assertTrue(p.msg.packed)                                 # 展开后消息回来

    def test_missing_key_opens_settings_dialog_and_saving_updates_controller(self):
        p = self.panel
        c, _ = self.bind(RunResult(True, "ok", elapsed=1.0), cfg={})
        c.api_key = ""
        p._focus_in(); p.entry.insert(0, "x"); p._on_send()
        dialogs = [w for w in faketk.Widget.registry if isinstance(w, self.tk.Toplevel)]
        self.assertTrue(dialogs)
        d = dialogs[-1]
        d.var_key.set("sk-new"); d.var_model.set("m"); d.var_native.set(False); d.var_compact.set(True); d.var_remember.set(False)
        d.save()
        self.assertEqual(c.api_key, "sk-new")
        self.assertEqual((c.cfg["model"], c.cfg["native_labels"], c.cfg["compact_rows"]), ("m", False, True))
        self.assertTrue(getattr(d, "destroyed", False))

    def test_menu_has_settings_output_and_quit(self):
        self.panel.open_menu()
        menus = [w for w in faketk.Widget.registry if isinstance(w, faketk.Menu)]
        self.assertEqual([l for l, _ in menus[-1].items],
                         ["读取当前选区", "复制 SI 汇总表 / 最近消息", "撤销上一步 (Ctrl+Z)", "重做下一步 (Ctrl+Y)", "设置…", "打开输出文件夹", "退出"])

    def test_menu_read_selection_works_before_any_draw(self):
        p = self.panel
        c, r = self.bind(RunResult(True, "ok", elapsed=1.0))
        r.get_selection_context = lambda: "[选中的结构 SMILES: CCO]"
        p.open_menu()
        menus = [w for w in faketk.Widget.registry if isinstance(w, faketk.Menu)]
        read_cmd = dict(menus[-1].items)["读取当前选区"]
        read_cmd()
        c.pump()
        self.assertEqual(p.get_input(), "[选中的结构 SMILES: CCO] ")
        self.assertIn("已读取", p.msg.text)

    def test_menu_undo_triggers_controller_undo(self):
        p = self.panel
        c, r = self.bind(RunResult(True, "ok", elapsed=1.0))
        r.last_snapshot = "<CDXML>before</CDXML>"
        r.undo = lambda: RunResult(True, "已撤销上一次生成")
        c.last_runner = r
        p.open_menu()
        menus = [w for w in faketk.Widget.registry if isinstance(w, faketk.Menu)]
        undo_cmd = dict(menus[-1].items)["撤销上一步 (Ctrl+Z)"]
        undo_cmd()
        c.pump()
        self.assertIsNotNone(c.last_result)
        self.assertIn("已撤销", c.last_result.summary)

    def test_ctrl_z_shortcut_respects_nonempty_input(self):
        p = self.panel
        c, r = self.bind(RunResult(True, "ok", elapsed=1.0))
        called = []
        c.undo = lambda: called.append("undo") or True
        p.set_input("苯乙酮")
        self.assertIsNone(p._on_ctrl_z())
        self.assertEqual(called, [])
        p.clear_input()
        self.assertEqual(p._on_ctrl_z(), "break")
        self.assertEqual(called, ["undo"])

    def test_tick_pumps_the_controller_and_reschedules(self):
        p = self.panel
        c, _ = self.bind(RunResult(True, "ok", elapsed=2.5))
        p._focus_in(); p.entry.insert(0, "x"); p._on_send()
        faketk.Widget.scheduled = []
        p._tick()
        self.assertEqual(p.status.text, "2.5 s")
        self.assertTrue(any(ms == 80 for ms, _ in faketk.Widget.scheduled))


if __name__ == "__main__":
    unittest.main()
