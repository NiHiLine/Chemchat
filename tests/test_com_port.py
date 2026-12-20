import threading, unittest
from chemchat.cdxml_read import content_bounds
from chemchat.driver.com_port import ComPort, _dispid, data_get, data_put, member_names
from chemchat.driver.payload import unit_cdxml
from chemchat.driver.port import ChemDrawError
from chemchat.driver.worker import ComWorker, WedgedError
from chemchat.placement import pack_grid
from fakecom import FakeApp
from helpers import chain


def payload(n=5, name="x"):
    plan = pack_grid([chain(n, name, "sub")], 1, page_w=540, page_h=720)
    return unit_cdxml(plan.placed[0]), plan.placed[0].rect


def port(app, **kw):
    p = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0, **kw)
    p.attach()
    p.ensure_document()
    return p


class Basics(unittest.TestCase):
    def test_attach_makes_chemdraw_visible_and_describes_it(self):
        app = FakeApp()
        p = ComPort(worker=ComWorker(timeout=2), app_factory=lambda: app)
        self.assertIn("99.0-fake", p.attach())
        self.assertTrue(app.Visible)

    def test_insert_counts_atoms_and_groups(self):
        app = FakeApp()
        p = port(app)
        pl, _ = payload(5)
        r = p.insert(pl, "text/xml")
        self.assertEqual((r.atoms_added, r.groups_added, r.group_index), (7, 1, 1))     # 5 个 C + N + O
        r2 = p.insert(pl, "text/xml")
        self.assertEqual((r2.atoms_added, r2.group_index), (7, 2))

    def test_wrong_mime_is_detected_as_silent_noop(self):
        app = FakeApp(supported_mimes=("text/xml",))
        p = port(app)
        r = p.insert(payload()[0], "chemical/x-bogus")
        self.assertEqual((r.atoms_added, r.groups_added, r.group_index), (0, 0, None))
        self.assertEqual(len(app.docs[0].groups), 0)                                   # 确实什么也没插

    def test_stale_counts_do_not_cause_false_noop(self):
        app = FakeApp(stale_reads=2)
        p = port(app)
        r = p.insert(payload()[0], "text/xml")
        self.assertGreater(r.atoms_added, 0)
        self.assertEqual(r.group_index, 1)

    def test_active_document_none_is_retried(self):
        app = FakeApp(active_none=2)
        p = ComPort(worker=ComWorker(timeout=2), app_factory=lambda: app, settle=0.0)
        p.attach()
        self.assertEqual(p.ensure_document(), "Untitled Document")

    def test_working_document_is_tracked_by_name(self):
        app = FakeApp()
        p = port(app)
        app.Documents.Add()                                                            # 用户新开了一个文档，它成为 ActiveDocument
        p.insert(payload()[0], "text/xml")
        self.assertEqual(len(app.docs[0].groups), 1)                                   # 仍然画在原来的文档里
        self.assertEqual(len(app.docs[1].groups), 0)

    def test_no_document_creates_one(self):
        app = FakeApp()
        app.docs.clear()
        p = ComPort(worker=ComWorker(timeout=2), app_factory=lambda: app, settle=0.0)
        p.attach()
        self.assertTrue(p.ensure_document().startswith("Untitled"))

    def test_bounds_and_move(self):
        app = FakeApp()
        p = port(app)
        pl, rect = payload()
        p.insert(pl, "text/xml")
        b = p.bounds_of(1)
        self.assertAlmostEqual(b.cx, rect.cx, delta=8)
        p.move_group(1, 30, -10)
        b2 = p.bounds_of(1)
        self.assertAlmostEqual(b2.cx - b.cx, 30, places=3)
        self.assertAlmostEqual(b2.cy - b.cy, -10, places=3)

    def test_bounds_unreadable_returns_none(self):
        app = FakeApp(bounds_missing=True)
        p = port(app)
        p.insert(payload()[0], "text/xml")
        self.assertIsNone(p.bounds_of(1))

    def test_export_reflects_moves(self):
        app = FakeApp()
        p = port(app)
        p.insert(payload()[0], "text/xml")
        before = content_bounds(p.export_cdxml())
        p.move_group(1, 50, 20)
        after = content_bounds(p.export_cdxml())
        self.assertAlmostEqual(after.left - before.left, 50, places=1)
        self.assertAlmostEqual(after.top - before.top, 20, places=1)

    def test_open_file_resets_document_tracking(self):
        app = FakeApp()
        p = port(app)
        p.open_file(r"C:\tmp\x.cdxml")
        self.assertEqual(app.opened, [r"C:\tmp\x.cdxml"])
        self.assertEqual(p.ensure_document(), "x.cdxml")

    def test_ensure_page_size_expands_pages(self):
        app = FakeApp()
        p = port(app)
        wp, hp = p.ensure_page_size(500, 1300)
        self.assertEqual((wp, hp), (1, 2))
        self.assertEqual(app.docs[0].NumPagesHigh, 2)
        self.assertEqual(app.docs[0].NumPagesWide, 1)

    def test_restore_snapshot_syncs_doc_settings_before_put_and_reverses_on_undo(self):
        app = FakeApp()
        doc = app.docs[0]
        events: list[tuple[str, object]] = []

        class _MockSettings:
            def __init__(self):
                self._vals: dict[str, object] = {}

            def __setattr__(self, name, value):
                if name.startswith("_"):
                    super().__setattr__(name, value)
                    return
                if name == "HashSpacing":
                    raise AttributeError("simulated read-only property")
                self._vals[name] = value
                events.append(("set", (name, value)))

            def __getattr__(self, name):
                if name in self._vals:
                    return self._vals[name]
                raise AttributeError(name)

        doc.Settings = _MockSettings()
        orig_put = doc.Objects._put

        def _spy_put(mime, data):
            events.append(("put", doc.Settings.BondLength))
            return orig_put(mime, data)

        doc.Objects._put = _spy_put
        p = port(app)

        rsc_xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            '<CDXML BondLength="18" LineWidth="0.7" BoldWidth="2.4" BondSpacing="18" '
            'HashSpacing="2.7" MarginWidth="1.6" LabelFont="3" LabelSize="10" '
            'CaptionFont="3" CaptionSize="10">'
            '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>'
            '<page id="1" BoundingBox="0 0 540 720">'
            '<fragment id="2"><n id="3" p="50.00 50.00"/><n id="4" p="68.00 50.00"/>'
            '<b id="5" B="3" E="4" Order="1"/></fragment>'
            '</page></CDXML>'
        )
        acs_xml = rsc_xml.replace('BondLength="18"', 'BondLength="14.4"').replace('LineWidth="0.7"', 'LineWidth="0.6"')

        p.restore_snapshot(rsc_xml)
        self.assertAlmostEqual(doc.Settings.BondLength, 18.0, places=4)
        self.assertAlmostEqual(doc.Settings.LineWidth, 0.7, places=4)
        self.assertAlmostEqual(doc.Settings.BoldWidth, 2.4, places=4)
        self.assertAlmostEqual(doc.Settings.BondSpacing, 18.0, places=4)
        self.assertAlmostEqual(doc.Settings.MarginWidth, 1.6, places=4)
        self.assertAlmostEqual(doc.Settings.LabelSize, 10.0, places=4)
        self.assertAlmostEqual(doc.Settings.CaptionSize, 10.0, places=4)
        self.assertEqual(doc.Settings.LabelFont, "Arial")
        self.assertEqual(doc.Settings.CaptionFont, "Arial")
        # BondLength=18.0 必须在 data_put 之前写入
        put_events = [ev for ev in events if ev[0] == "put"]
        self.assertEqual(put_events, [("put", 18.0)])

        # Undo 写回 ACS 14.4 快照时，doc.Settings.BondLength 同步恢复为 14.4
        p.restore_snapshot(acs_xml)
        self.assertAlmostEqual(doc.Settings.BondLength, 14.4, places=4)
        self.assertAlmostEqual(doc.Settings.LineWidth, 0.6, places=4)
        put_events = [ev for ev in events if ev[0] == "put"]
        self.assertEqual(put_events[-1], ("put", 14.4))


class RealPywin32Shape(unittest.TestCase):
    """回归：真实 ChemDraw 上导出和所有插入都报 "'int' object is not subscriptable"——
    pywin32 的 GetIDsOfNames 对单个名字返回整数，适配器却对它做了 [0]。"""

    def test_dispid_accepts_an_integer_like_real_pywin32(self):
        class Real:
            class _oleobj_:
                @staticmethod
                def GetIDsOfNames(n): return 7
        self.assertEqual(_dispid(Real, "Data"), 7)

    def test_dispid_also_accepts_tuples_and_lists(self):
        for ids in ((7,), [7]):
            class O:
                class _oleobj_:
                    @staticmethod
                    def GetIDsOfNames(n, ids=ids): return ids
            self.assertEqual(_dispid(O, "Data"), 7)

    def test_the_fake_now_returns_an_int_so_the_default_tests_exercise_the_real_shape(self):
        app = FakeApp()
        self.assertIsInstance(app.docs[0].Objects._oleobj_.GetIDsOfNames("Data"), int)

    def test_insert_and_export_work_with_int_dispids_and_with_tuples(self):
        for tuple_ids in (False, True):
            app = FakeApp(tuple_ids=tuple_ids)
            p = port(app)
            r = p.insert(payload()[0], "text/xml")
            self.assertGreater(r.atoms_added, 0, tuple_ids)
            self.assertIn("<fragment", p.export_cdxml())

    def test_version_failure_does_not_break_attach(self):
        app = FakeApp(version_error=True)
        p = ComPort(worker=ComWorker(timeout=2), app_factory=lambda: app)
        self.assertEqual(p.attach(), "ChemDraw")                       # 真实报告里就是这样

    def test_errors_say_where_they_happened(self):
        app = FakeApp(put_error=OSError("boom"))
        p = port(app)
        with self.assertRaises(ChemDrawError) as cm:
            p.insert(payload()[0], "text/xml")
        msg = str(cm.exception)
        self.assertIn("OSError: boom", msg)
        self.assertRegex(msg, r"（\w+\.py:\d+ \w+）")                       # （文件:行 函数）——下次一眼定位

    def test_counts_fall_back_to_the_exported_document(self):
        app = FakeApp(counts_broken=True)                             # doc.Atoms / doc.Groups 读不到
        p = port(app)
        r = p.insert(payload()[0], "text/xml")
        self.assertEqual(r.atoms_added, 7)                            # 靠数导出 CDXML 里的 <n>
        self.assertEqual((r.groups_added, r.group_index), (0, None))  # 组数未知：不会瞎猜一个组号
        r2 = p.insert(payload()[0], "text/xml")
        self.assertEqual(r2.atoms_added, 7)

    def test_counts_fallback_still_detects_silent_noop(self):
        app = FakeApp(counts_broken=True, supported_mimes=("text/xml",))
        p = port(app)
        self.assertEqual(p.insert(payload()[0], "chemical/x-bogus").atoms_added, 0)

    def test_describe_com_lists_member_names_only(self):
        app = FakeApp()
        p = port(app)
        p.insert(payload()[0], "text/xml")
        inv = p.describe_com()
        for k in ("Application", "Document", "Objects", "Groups", "Atoms", "Documents", "Group", "Group.Objects"):
            self.assertIn(k, inv)
        self.assertIn("Documents", inv["Application"])
        self.assertIn("Move", inv["Group.Objects"])
        self.assertTrue(all(isinstance(n, str) for names in inv.values() for n in names))

    def test_member_names_prefers_the_type_library(self):
        class TI:
            def GetTypeAttr(self):
                return type("A", (), {"cFuncs": 2, "cVars": 1})
            def GetFuncDesc(self, i): return type("F", (), {"memid": i})
            def GetVarDesc(self, i): return type("V", (), {"memid": 10 + i})
            def GetNames(self, memid): return {0: ("Move",), 1: ("Data", "mime"), 10: ("Left",)}[memid]
        class Obj:
            class _oleobj_:
                @staticmethod
                def GetTypeInfo(): return TI()
        self.assertEqual(member_names(Obj), ["Data", "Left", "Move"])


class Errors(unittest.TestCase):
    def test_com_errors_become_chemdraw_errors_with_context(self):
        app = FakeApp(put_error=OSError("(-2147352567, 'Exception occurred.')"))
        p = port(app)
        with self.assertRaises(ChemDrawError) as cm:
            p.insert(payload()[0], "text/xml")
        self.assertIn("ChemDraw 调用失败", str(cm.exception))
        self.assertIn("OSError", str(cm.exception))

    def test_not_attached(self):
        p = ComPort(worker=ComWorker(timeout=1), app_factory=lambda: FakeApp())
        with self.assertRaises(ChemDrawError):
            p.ensure_document()

    def test_blocked_chemdraw_surfaces_as_wedged(self):
        block = threading.Event()
        app = FakeApp()
        p = ComPort(worker=ComWorker(timeout=0.1, grace=0.1), app_factory=lambda: app, settle=0.0)
        p.attach()
        p.ensure_document()
        orig = app.docs[0].Objects._put
        app.docs[0].Objects._put = lambda m, d: block.wait(3)
        with self.assertRaises(WedgedError):
            p.insert(payload()[0], "text/xml")
        block.set()

    def test_parameterized_property_uses_raw_invoke_with_correct_flags(self):
        calls = []
        class Spy:
            class _oleobj_:
                @staticmethod
                def GetIDsOfNames(n): return [42]
                @staticmethod
                def Invoke(*a): calls.append(a); return "ret"
        self.assertEqual(data_get(Spy, "text/xml"), "ret")
        data_put(Spy, "chemical/x-cdx", "PAYLOAD")
        self.assertEqual(calls[0], (42, 0, 2, 1, "text/xml"))                          # PROPERTYGET，要返回值
        self.assertEqual(calls[1], (42, 0, 4, 0, "chemical/x-cdx", "PAYLOAD"))         # PROPERTYPUT：mime 在前，值在后


if __name__ == "__main__":
    unittest.main()
