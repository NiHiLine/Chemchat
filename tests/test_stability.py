"""高优先级稳定性修复回归测试：
  1. 反应式通道不重复调用 prepare；
  2. ComPort 在所有路径结束后都被关闭（不泄漏 STA 线程）；ComWorker.close 幂等；
  3. 反应式实时不可用时降级为反应式 .cdxml 文件（保留箭头与条件），且实时/文件模式均运行 selfcheck；
  4. 选区读取移至后台线程，且可在首次绘制前通过菜单触发；
  5. 环境变量 CHEMCHAT_API_BASE / OPENAI_BASE_URL 生效；
  6. 多步撤销栈与失败请求不覆盖上一条可撤销快照。
"""
import os
import tempfile
import threading
import unittest

from chemchat.driver.com_port import ComPort
from chemchat.driver.port import ChemDrawPort, InsertResult, NotAvailable
from chemchat.driver.session import DrawSession
from chemchat.driver.worker import ComWorker, WedgedError
from chemchat.model import Atom2D, Bond2D, Mol2D, Rect
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.reactions import ReactionScheme
from chemchat.runner import RunResult, Runner
from chemchat.ui.controller import PanelController
from fakecom import FakeApp
from helpers import chain


def _rxn_plan():
    return {
        "reaction": {
            "reactants": [{"name": "acetic acid"}, {"name": "ethanol"}],
            "products": [{"name": "ethyl acetate"}],
            "reagents": "H2SO4",
            "conditions": "80 °C",
        },
        "notes": "酯化反应",
    }


def _rxn_prepare():
    calls = []

    def prep(compounds, opts):
        calls.append([c.query for c in compounds])
        units = [
            Unit(chain(4, c.display or c.query), smiles="CCO", warnings=["测试警告"])
            for c in compounds
        ]
        return units, []

    return prep, calls


class TrackingComPort(ComPort):
    instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.closed = False
        TrackingComPort.instances.append(self)

    def close(self):
        self.closed = True
        super().close()


class TestReactionSinglePrepareAndFallback(unittest.TestCase):
    def test_reaction_prepares_each_compound_only_once(self):
        app = FakeApp()
        prep, calls = _rxn_prepare()
        r = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: TrackingComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=_rxn_plan()),
            prepare_fn=prep,
            checker=lambda u, x, n: [dict(status="ok") for _ in u],
        )
        res = r.run("画酯化反应", "sk")
        self.assertTrue(res.ok)
        self.assertEqual(res.mode, "live")
        # W2.1 共享 RefPool 单次解析：反应物与产物在一次 prepare 调用中按去重清单各解析一次，绝不重复解析
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), 3)
        self.assertEqual(set(calls[0]), {"acetic acid", "ethanol", "ethyl acetate"})
        self.assertEqual(len([w for w in res.warnings if "测试警告" in w]), 3)
        self.assertEqual((res.checks_ok, res.checked), (3, 3))

    def test_reaction_falls_back_to_reaction_file_cdxml(self):
        app = FakeApp(supported_mimes=())
        prep, _ = _rxn_prepare()
        r = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: TrackingComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=_rxn_plan()),
            prepare_fn=prep,
            checker=lambda u, x, n: [dict(status="ok") for _ in u],
        )
        res = r.run("画酯化反应", "sk")
        self.assertTrue(res.ok)
        self.assertEqual(res.mode, "file")
        self.assertTrue(res.file and os.path.exists(res.file))
        with open(res.file, encoding="utf-8") as fh:
            xml = fh.read()
        self.assertIn("<arrow", xml)
        self.assertIn("80 °C", xml)
        self.assertTrue(any("反应式文件" in w for w in res.warnings))
        self.assertEqual((res.checks_ok, res.checked), (3, 3))

    def test_reaction_live_runs_selfcheck_and_propagates_wedged(self):
        app = FakeApp()
        prep, _ = _rxn_prepare()
        r = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: TrackingComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=_rxn_plan()),
            prepare_fn=prep,
            checker=lambda u, x, n: [
                dict(status="ok"),
                dict(status="mismatch", detail="结构不符"),
                dict(status="ok"),
            ],
        )
        res = r.run("画酯化反应", "sk")
        self.assertTrue(res.ok)
        self.assertEqual((res.checks_ok, res.checked), (2, 3))
        self.assertTrue(any("自检未通过" in w for w in res.warnings))

        # WedgedError 应直接上报失败而不是退回普通网格
        app2 = FakeApp()
        block = threading.Event()
        app2.docs[0].Objects._put = lambda m, p: block.wait(3)
        r2 = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: ComPort(
                worker=ComWorker(timeout=0.1, grace=0.1), app_factory=lambda: app2, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(text="", plan=_rxn_plan()),
            prepare_fn=prep,
        )
        res2 = r2.run("画酯化反应", "sk")
        block.set()
        self.assertFalse(res2.ok)
        self.assertIn("没有响应", res2.summary)


class TestPortLifecycle(unittest.TestCase):
    def setUp(self):
        TrackingComPort.instances.clear()

    def test_com_port_is_closed_after_every_runner_operation(self):
        app = FakeApp()
        app.docs[0].selected_xml = (
            '<CDXML><page><fragment id="1"><n id="2" p="0 0"/></fragment></page></CDXML>'
        )
        prep, _ = _rxn_prepare()
        r = Runner(
            {"out_dir": tempfile.mkdtemp()},
            port_factory=lambda: TrackingComPort(
                worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0
            ),
            plan_fn=lambda req, k, m, log=None, **kw: dict(
                text="", plan={"compounds": [{"name": "ethanol", "label": "ethanol"}]}
            ),
            prepare_fn=prep,
            checker=lambda u, x, n: [dict(status="ok") for _ in u],
        )
        r.run("画乙醇", "sk")
        r.undo()
        r.get_selection_context()
        self.assertGreaterEqual(len(TrackingComPort.instances), 3)
        self.assertTrue(all(p.closed for p in TrackingComPort.instances))

    def test_com_worker_close_is_idempotent_and_port_context_manager(self):
        w = ComWorker(timeout=1, grace=0.1)
        w.close()
        w.close()  # 第二次调用不应报错或重复投递
        self.assertTrue(w._closed)

        class DummyPort(ChemDrawPort):
            def __init__(self):
                self.closed = False

            def attach(self): return "dummy"
            def ensure_document(self): return "doc"
            def export_cdxml(self): return "<CDXML/>"
            def insert(self, payload, mime): return InsertResult(0, 0, None)
            def bounds_of(self, group_index): return None
            def move_group(self, group_index, dx, dy): pass
            def open_file(self, path): pass
            def close(self): self.closed = True

        with DummyPort() as dp:
            self.assertFalse(dp.closed)
        self.assertTrue(dp.closed)


class TestSelectionEnvAndUndoStack(unittest.TestCase):
    def test_selection_context_runs_off_main_thread(self):
        events = []

        class View:
            def __init__(self, text):
                self.text = text
                self.msgs = []
            def get_input(self): return self.text
            def clear_input(self): self.text = ""
            def set_status(self, t): pass
            def set_busy(self, b): pass
            def show_message(self, t, level): self.msgs.append((t, level))
            def focus_input(self): pass
            def open_settings(self): pass
            def set_input(self, t): self.text = t

        class DeferredThread:
            def __init__(self, target=None, args=(), daemon=None):
                self.t, self.a = target, args
            def start(self):
                events.append("thread_started")

        class SelRunner:
            def get_selection_context(self):
                events.append("get_selection")
                return "[选中的结构 SMILES: c1ccccc1]"
            def run(self, text, key):
                events.append(("run", text))
                return RunResult(True, "ok", elapsed=0.1)

        c = PanelController(
            View("把选中的结构加上硝基"),
            {"api_key": "sk-test"},
            runner_factory=lambda cfg, emit: SelRunner(),
            thread_factory=DeferredThread,
        )
        self.assertTrue(c.submit())
        # submit() 返回时主线程绝不能已经调用 get_selection_context
        self.assertEqual(events, ["thread_started"])

    def test_env_api_base_honored_by_runner_and_controller(self):
        seen = {}

        def fake_plan(req, k, m, log=None, **kw):
            seen["api_base"] = kw.get("api_base")
            return dict(text="", plan={"compounds": [{"name": "water"}]})

        old_env = os.environ.get("CHEMCHAT_API_BASE")
        os.environ["CHEMCHAT_API_BASE"] = "http://localhost:11434"
        try:
            r = Runner({"out_dir": tempfile.mkdtemp()}, plan_fn=fake_plan, prepare_fn=_rxn_prepare()[0])
            r.run("water", "")
            self.assertEqual(seen.get("api_base"), "http://localhost:11434")

            class FakeView:
                settings_opened = 0
                def get_input(self): return "画水"
                def clear_input(self): pass
                def set_status(self, t): pass
                def set_busy(self, b): pass
                def show_message(self, t, level): pass
                def focus_input(self): pass
                def open_settings(self): self.settings_opened += 1

            class SyncThread:
                def __init__(self, target=None, args=(), daemon=None): self.t, self.a = target, args
                def start(self): self.t(*self.a)

            v = FakeView()
            c = PanelController(
                v, {},
                runner_factory=lambda cfg, emit: type(
                    "R", (), {"run": lambda self_, t, k: RunResult(True, "ok", elapsed=0.1)}
                )(),
                thread_factory=SyncThread,
            )
            self.assertTrue(c.submit())
            self.assertEqual(v.settings_opened, 0)
        finally:
            if old_env is None:
                os.environ.pop("CHEMCHAT_API_BASE", None)
            else:
                os.environ["CHEMCHAT_API_BASE"] = old_env

    def test_multi_step_undo_and_failed_run_preserves_previous_snapshot(self):
        undone = []

        class FakeView:
            def __init__(self):
                self.text = ""
                self.msgs = []
            def get_input(self): return self.text
            def clear_input(self): self.text = ""
            def set_status(self, t): pass
            def set_busy(self, b): pass
            def show_message(self, t, level): self.msgs.append((t, level))
            def focus_input(self): pass
            def open_settings(self): pass

        class SyncThread:
            def __init__(self, target=None, args=(), daemon=None): self.t, self.a = target, args
            def start(self): self.t(*self.a)

        outcomes = iter([
            ("snap1", True),
            ("snap2", True),
            (None, False),  # 第三次请求失败，不应破坏前两次的撤销栈
        ])

        def factory(cfg, emit):
            snap, ok = next(outcomes)
            class R:
                last_snapshot = snap
                def run(self, t, k):
                    return RunResult(ok, "ok" if ok else "失败", elapsed=0.1)
                def undo(self):
                    if self.last_snapshot == "fail_once":
                        return RunResult(False, "临时失败")
                    undone.append(self.last_snapshot)
                    self.last_snapshot = None
                    return RunResult(True, "已撤销")
            return R()

        v = FakeView()
        c = PanelController(v, {"api_key": "sk"}, runner_factory=factory, thread_factory=SyncThread)
        c.submit("1"); c.pump()
        c.submit("2"); c.pump()
        c.submit("3"); c.pump()  # 失败

        self.assertEqual(len(c.undo_stack), 2)
        c.undo(); c.pump()
        c.undo(); c.pump()
        self.assertEqual(undone, ["snap2", "snap1"])
        self.assertFalse(c.undo())


if __name__ == "__main__":
    unittest.main()
