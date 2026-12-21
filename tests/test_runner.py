import json, os, tempfile, unittest
from chemchat import agent
from chemchat.cdxml_read import fragment_centroids
from chemchat.driver.com_port import ComPort
from chemchat.driver.port import NotAvailable
from chemchat.driver.worker import ComWorker
from chemchat.filemode import build_file_cdxml, write_file_mode
from chemchat.prepare import Unit
from chemchat.runner import Runner
from fakecom import FakeApp
from helpers import chain


def plan_fn(plan, text=""):
    return lambda request, key, model, log=None, **kw: dict(text=text, plan=plan)


def prepare_fn(fail=()):
    def prep(compounds, opts):
        units, errors = [], []
        for i, c in enumerate(compounds):
            if (c.query or c.display) in fail:
                errors.append(dict(name=c.query, error="PubChem 中找不到"))
                continue
            units.append(Unit(chain(4 + i % 5, c.display or c.query, "", ""), smiles="CCO", warnings=[]))
        return units, errors
    return prep


def make(app, plan, cfg=None, prep=None, emit=None, **kw):
    cfg = cfg if cfg is not None else {}
    saved = []
    out = tempfile.mkdtemp()
    cfg.setdefault("out_dir", out)
    r = Runner(cfg, port_factory=lambda: ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0),
               plan_fn=plan_fn(plan), prepare_fn=prep or prepare_fn(), save_cfg=lambda c: saved.append(dict(c)),
               emit=(lambda k, i: emit.append((k, i))) if emit is not None else None,
               checker=lambda u, x, n: [dict(status="ok") for _ in u], **kw)
    return r, saved, cfg


PLAN = {"compounds": [{"name": n, "label": n} for n in ("water", "urea", "creatinine", "glycine", "citric acid", "glucose")],
        "notes": "尿液的主要成分"}


class Live(unittest.TestCase):
    def test_one_sentence_to_drawing(self):
        app, ev = FakeApp(), []
        r, saved, cfg = make(app, PLAN, emit=ev)
        res = r.run("尿液的主要成分", "key")
        self.assertTrue(res.ok)
        self.assertEqual((res.mode, res.drawn, res.expected), ("live", 6, 6))
        self.assertEqual(res.summary, "已画 6/6 个 · 自检 6/6")
        self.assertEqual(res.notes, "尿液的主要成分")
        self.assertEqual(len(app.docs[0].groups), 6)
        kinds = [k for k, _ in ev]
        for a, b in (("thinking", "resolving"), ("resolving", "drawing"), ("drawing", "attach"),
                     ("attach", "drawn"), ("drawn", "fixing"), ("fixing", "verifying")):
            self.assertLess(kinds.index(a), kinds.index(b), (a, b))

    def test_progress_events_reach_the_ui_with_their_details(self):
        """回归：Runner 与 DrawSession 的回调约定曾不一致，TypeError 被吞掉，界面收不到任何绘制进度。"""
        app, ev = FakeApp(), []
        r, *_ = make(app, PLAN, emit=ev)
        r.run("x", "k")
        drawn = [i for k, i in ev if k == "drawn"]
        self.assertEqual([d["index"] for d in drawn], [1, 2, 3, 4, 5, 6])
        self.assertEqual({d["total"] for d in drawn}, {6})
        self.assertTrue(all(d["name"] for d in drawn))

    def test_no_confirmation_step_exists(self):
        """整个流程只有一次 run()；中间没有任何"等用户确认"的回调。"""
        app = FakeApp()
        r, *_ = make(app, PLAN)
        self.assertTrue(r.run("x", "k").ok)

    def test_successful_format_is_remembered_for_next_time(self):
        app = FakeApp(supported_mimes=("chemical/x-cdxml",))
        r, saved, cfg = make(app, PLAN)
        r.run("x", "k")
        self.assertEqual(cfg["insert_format"], ["chemical/x-cdxml", "cdxml"])
        self.assertTrue(saved and saved[-1]["insert_format"] == ["chemical/x-cdxml", "cdxml"])
        app2 = FakeApp(supported_mimes=("chemical/x-cdxml",))
        r2, *_ = make(app2, PLAN, cfg=cfg)
        r2.run("x", "k")
        self.assertEqual(app2.docs[0].puts[0], "chemical/x-cdxml")           # 第二次不再试 text/xml

    def test_final_document_is_saved_for_the_record(self):
        app = FakeApp()
        r, _, cfg = make(app, PLAN)
        res = r.run("x", "k")
        self.assertTrue(res.file and os.path.exists(res.file))
        with open(res.file, encoding="utf-8") as fh:
            self.assertEqual(len(fragment_centroids(fh.read())), 6)

    def test_options_come_from_plan_but_preferences_from_config(self):
        app = FakeApp()
        plan = dict(PLAN, columns=2, native_labels=False, compact_rows=True)
        r, _, cfg = make(app, plan, cfg={"native_labels": True})
        res = r.run("x", "k")
        self.assertEqual(res.report.cols, 2)                                  # 用户明确指定的列数
        xml = app.docs[0]._export()
        import xml.etree.ElementTree as ET
        self.assertEqual(ET.fromstring(xml).findall(".//n/t"), [])            # native_labels 来自配置，模型改不了（无手写原子标签）

    def test_partial_resolution_failures_are_reported_not_fatal(self):
        app = FakeApp()
        r, *_ = make(app, PLAN, prep=prepare_fn(fail=("urea",)))
        res = r.run("x", "k")
        self.assertTrue(res.ok)
        self.assertEqual(res.drawn, 5)
        self.assertTrue(any("urea" in w for w in res.warnings))


class Failures(unittest.TestCase):
    def test_llm_error(self):
        def boom(*a, **k):
            raise agent.LLMError("API Key 无效")
        r = Runner({}, plan_fn=boom)
        res = r.run("x", "k")
        self.assertFalse(res.ok)
        self.assertEqual(res.summary, "API Key 无效")

    def test_model_gave_no_compounds(self):
        r, *_ = make(FakeApp(), None)
        res = r.run("x", "k")
        self.assertFalse(res.ok)
        self.assertIn("换种说法", res.summary)

    def test_nothing_could_be_resolved(self):
        r, *_ = make(FakeApp(), PLAN, prep=prepare_fn(fail=("water", "urea", "creatinine", "glycine", "citric acid", "glucose")))
        res = r.run("x", "k")
        self.assertFalse(res.ok)
        self.assertIn("解析失败", res.summary)

    def test_blocked_chemdraw_is_a_clear_error(self):
        import threading
        app = FakeApp()
        block = threading.Event()
        app.docs[0].Objects._put = lambda m, p: block.wait(3)
        cfg = {"out_dir": tempfile.mkdtemp()}
        r = Runner(cfg, port_factory=lambda: ComPort(worker=ComWorker(timeout=0.1, grace=0.1), app_factory=lambda: app, settle=0.0),
                   plan_fn=plan_fn(PLAN), prepare_fn=prepare_fn())
        res = r.run("x", "k")
        block.set()
        self.assertFalse(res.ok)
        self.assertIn("没有响应", res.summary)


class FileFallback(unittest.TestCase):
    def test_falls_back_when_chemdraw_accepts_no_format(self):
        app = FakeApp(supported_mimes=())
        r, *_ = make(app, PLAN)
        res = r.run("x", "k")
        self.assertTrue(res.ok)
        self.assertEqual(res.mode, "file")
        self.assertTrue(os.path.exists(res.file))
        self.assertTrue(any("改为生成文件" in w for w in res.warnings))
        self.assertEqual(app.opened, [res.file])                              # 通过 ChemDraw 打开
        self.assertEqual(len(app.docs[0].groups), 0)                          # 原文档没被弄脏

    def test_falls_back_when_chemdraw_is_not_available(self):
        opened = []
        def no_port():
            raise NotAvailable("需要安装 pywin32")
        cfg = {"out_dir": tempfile.mkdtemp()}
        r = Runner(cfg, port_factory=no_port, plan_fn=plan_fn(PLAN), prepare_fn=prepare_fn(),
                   open_file_fn=lambda p: (opened.append(p), True)[1])
        res = r.run("x", "k")
        self.assertTrue(res.ok)
        self.assertEqual(res.mode, "file")
        self.assertEqual(opened, [res.file])                                  # 交给系统默认程序打开
        self.assertTrue(any("pywin32" in w for w in res.warnings))

    def test_manual_open_hint_when_nothing_can_open_it(self):
        def no_port():
            raise NotAvailable("x")
        r = Runner({"out_dir": tempfile.mkdtemp()}, port_factory=no_port, plan_fn=plan_fn(PLAN),
                   prepare_fn=prepare_fn(), open_file_fn=lambda p: False)
        res = r.run("x", "k")
        self.assertTrue(any("手动" in w for w in res.warnings))


class FileMode(unittest.TestCase):
    def test_file_is_a_valid_centered_grid(self):
        units = [Unit(chain(5, f"m{i}", "x"), smiles="CCO") for i in range(7)]
        from chemchat.options import RenderOptions
        xml = build_file_cdxml(units, RenderOptions())
        cents = fragment_centroids(xml)
        self.assertEqual(len(cents), 7)
        self.assertAlmostEqual(sum(c[0] for c in cents) / 7, 270, delta=60)
        path, xml2 = write_file_mode(units, RenderOptions(columns=3), tempfile.mkdtemp())
        self.assertTrue(path.endswith(".cdxml") and os.path.exists(path))
        self.assertIn("WordWrapWidth", xml2)

    def test_long_lists_extend_the_page_count(self):
        units = [Unit(chain(8, f"m{i}", "x"), smiles="CCO") for i in range(60)]
        from chemchat.options import RenderOptions
        xml = build_file_cdxml(units, RenderOptions())
        import re
        self.assertGreaterEqual(int(re.search(r'HeightPages="(\d+)"', xml).group(1)), 2)


if __name__ == "__main__":
    unittest.main()
