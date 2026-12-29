import threading, time, unittest
from chemchat.cdxml_read import content_bounds
from chemchat.driver import winutil
from chemchat.driver.com_port import (
    ComPort,
    _dispid,
    _text,
    data_get,
    data_put,
    fix_mojibake,
    member_names,
)
from chemchat.driver.payload import unit_cdxml
from chemchat.driver.port import ChemDrawError
from chemchat.driver.worker import BULK_TIMEOUT, DEFAULT_TIMEOUT, SLOW_TIMEOUT, ComWorker, WedgedError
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


class ExplodingApp:
    """任何属性访问或设置都立即抛 AssertionError，用于断言零 COM 触碰路径。"""

    def __getattribute__(self, name):
        raise AssertionError("COM must not be touched")

    def __setattr__(self, name, value):
        raise AssertionError("COM must not be touched")


class TestFastStatusAndResetWithoutCOM(unittest.TestCase):
    def test_fast_status_and_reset_never_touch_exploding_app(self):
        p = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: FakeApp(), settle=0.0)
        p._app = ExplodingApp()
        p._doc_name = "SecretDoc.cdxml"
        p._hwnd = 98765
        p._pid = None
        p._w._wedged = True
        p._w._current_op = "export_cdxml"
        p._w._op_started_at = time.monotonic() - 0.5

        st = p.fast_status()
        self.assertTrue(st["connected"])
        self.assertTrue(st["wedged"])
        self.assertEqual(st["current_op"], "export_cdxml")
        self.assertGreater(st["op_elapsed"], 0.0)
        self.assertEqual(st["hwnd"], 98765)
        self.assertEqual(st["doc_name"], "SecretDoc.cdxml")

        p.reset_connection()
        st2 = p.fast_status()
        self.assertFalse(st2["connected"])
        self.assertFalse(st2["wedged"])
        self.assertIsNone(st2["current_op"])
        self.assertEqual(st2["op_elapsed"], 0.0)
        self.assertIsNone(st2["doc_name"])
        self.assertIsNone(st2["hwnd"])
        p.close()


class TestDeadProxyRecovery(unittest.TestCase):
    FOUR_HRESULTS = (
        (0x800706BA, -2147023174),
        (0x80010108, -2147417848),
        (0x800706BE, -2147023170),
        (0x80010001, -2147418111),
    )

    def test_idempotent_read_reconnects_across_all_4_hresults(self):
        pl1, _ = payload(3, "before_dead")
        pl2, _ = payload(4, "after_reconnect")
        for u_hr, s_hr in self.FOUR_HRESULTS:
            for hr in (u_hr, s_hr):
                with self.subTest(hr=hr):
                    app1 = FakeApp(preload_cdxml=pl1)
                    app2 = FakeApp(preload_cdxml=pl2)
                    apps = iter([app1, app2])
                    calls = []

                    def factory():
                        calls.append(1)
                        return next(apps)

                    p = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=factory, settle=0.0)
                    p.attach()
                    p.ensure_document()
                    app1.dead_proxy_hresult = hr
                    exported = p.export_cdxml()
                    self.assertIn("after_reconnect", exported)
                    self.assertEqual(len(calls), 2)
                    self.assertIs(p._app, app2)
                    p.close()

    def test_non_idempotent_insert_does_not_retry_and_clears_cache(self):
        pl, _ = payload(3, "no_dup")
        for u_hr, s_hr in self.FOUR_HRESULTS:
            for hr in (u_hr, s_hr):
                with self.subTest(hr=hr):
                    app1 = FakeApp(dead_proxy_methods=("put", "visible"))
                    calls = []

                    def factory():
                        calls.append(1)
                        return app1

                    p = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=factory, settle=0.0)
                    p.attach()
                    p.ensure_document()
                    app1.dead_proxy_hresult = hr
                    with self.assertRaises(ChemDrawError) as cm:
                        p.insert(pl, "text/xml")
                    expected_hex = f"0x{hr & 0xFFFFFFFF:08X}"
                    self.assertIn(expected_hex, str(cm.exception))
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(len(app1.docs[0].groups), 0)
                    self.assertFalse(p.fast_status()["connected"])
                    self.assertIsNone(p._doc_name)
                    self.assertIsNone(p._hwnd)
                    p.close()


class TestEncodingAndMojibake(unittest.TestCase):
    def test_text_decodes_memoryview_utf8_with_cjk_and_symbols(self):
        import xml.etree.ElementTree as ET

        sample = "水杨酸→阿司匹林 hν −"
        mv = memoryview(sample.encode("utf-8"))
        self.assertEqual(_text(mv), sample)

        pl, _ = payload(4, sample)
        app = FakeApp(preload_cdxml=pl, return_memoryview=True)
        p = port(app)
        exported = p.export_cdxml()
        texts = ["".join(t.itertext()) for t in ET.fromstring(exported).iter("t")]
        self.assertTrue(any(sample in txt for txt in texts))
        p.close()

    def test_fix_mojibake_repairs_cp1252_and_preserves_valid_unicode(self):
        self.assertEqual(fix_mojibake("Ã©"), "é")
        self.assertEqual(fix_mojibake("âˆ\u2019"), "−")
        self.assertEqual(fix_mojibake("æ°´æ\x9d¨é…¸"), "水杨酸")
        self.assertEqual(fix_mojibake("hÎ½"), "hν")

        for clean in ("水杨酸→阿司匹林", "α, β, hν", "−", "Å²"):
            self.assertEqual(fix_mojibake(clean), clean)

    def test_mojibake_export_switches_repaired_by_com_port(self):
        import xml.etree.ElementTree as ET

        sample = "水杨酸→阿司匹林 hν −"
        pl, _ = payload(4, sample)
        for flag in ("mojibake_export", "return_mojibake_bytes"):
            with self.subTest(flag=flag):
                app = FakeApp(preload_cdxml=pl, **{flag: True})
                p = port(app)
                exported = p.export_cdxml()
                texts = ["".join(t.itertext()) for t in ET.fromstring(exported).iter("t")]
                self.assertTrue(any(sample in txt for txt in texts))
                p.close()


class TestGraphicsPutBytesReadonlyAndOpenFile(unittest.TestCase):
    def test_restore_snapshot_clears_doc_graphics(self):
        app = FakeApp()
        doc = app.docs[0]
        doc.Graphics.Add()
        doc.Graphics.Add()
        self.assertEqual(doc.Graphics.Count, 2)
        p = port(app)
        p.restore_snapshot(payload(3, "restored")[0])
        self.assertEqual(doc.Graphics.Count, 0)
        self.assertGreaterEqual(doc.graphics_cleared, 1)
        p.close()

    def test_data_put_prefers_utf8_bytes_and_falls_back_to_str(self):
        pl, _ = payload(3, "salicylic")
        pl = pl.replace("salicylic", "水杨酸")
        app = FakeApp()
        p = port(app)
        r = p.insert(pl, "text/xml")
        self.assertGreater(r.atoms_added, 0)
        rec = app.docs[0].recorded_put_payloads
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0][0], "text/xml")
        self.assertIsInstance(rec[0][1], bytes)
        self.assertIn("水杨酸".encode("utf-8"), rec[0][1])
        p.close()

        app_fb = FakeApp(put_reject_bytes=True)
        p_fb = port(app_fb)
        r_fb = p_fb.insert(pl, "text/xml")
        self.assertGreater(r_fb.atoms_added, 0)
        rec_fb = app_fb.docs[0].recorded_put_payloads
        self.assertEqual(len(rec_fb), 2)
        self.assertIsInstance(rec_fb[0][1], bytes)
        self.assertIsInstance(rec_fb[1][1], str)
        self.assertIn("水杨酸", p_fb.export_cdxml())
        p_fb.close()

    def test_readonly_operations_do_not_call_activate(self):
        app = FakeApp()
        p = port(app)
        p.insert(payload(3, "ro")[0], "text/xml")
        doc = app.docs[0]
        doc.selected_xml = p.export_cdxml()
        doc.activate_count = 0

        self.assertIn("<fragment", p.export_cdxml())
        self.assertIsNotNone(p.bounds_of(1))
        self.assertIsNotNone(p.get_selection_cdxml())
        self.assertIsNotNone(p.export_data("text/xml"))
        self.assertIn("Document", p.describe_com())
        self.assertEqual(doc.activate_count, 0)
        self.assertEqual(doc.activate_calls, 0)
        p.close()

    def test_attach_caches_main_hwnd(self):
        app = FakeApp(main_hwnd=0x12345)
        p = ComPort(worker=ComWorker(timeout=2), app_factory=lambda: app, settle=0.0)
        p.attach()
        self.assertEqual(p.fast_status()["hwnd"], 0x12345)
        p.close()

    def test_open_file_validation_none_and_reuse_existing(self):
        app = FakeApp()
        p = port(app)
        for bad in ("", "   "):
            with self.assertRaises(ChemDrawError):
                p.open_file(bad)

        p.open_file(r"C:\tmp\demo.cdxml")
        self.assertEqual(len(app.docs), 2)
        self.assertEqual(len(app.opened), 1)
        self.assertEqual(app.docs[1].FullName, r"C:\tmp\demo.cdxml")
        self.assertEqual(app.docs[1].activate_calls, 1)

        # 再次打开同路径（斜杠样式不同）应直接复用，不新增文档
        p.open_file("C:/tmp/demo.cdxml")
        self.assertEqual(len(app.docs), 2)
        self.assertEqual(len(app.opened), 1)
        self.assertEqual(app.docs[1].activate_calls, 2)
        self.assertEqual(p.ensure_document(), "demo.cdxml")
        p.close()

        app_none = FakeApp(open_returns_none=True)
        p_none = port(app_none)
        with self.assertRaises(ChemDrawError):
            p_none.open_file(r"C:\tmp\fail.cdxml")
        p_none.close()

    def test_tiered_timeouts_passed_to_worker(self):
        calls: list[tuple[str, float | None]] = []

        class SpyWorker(ComWorker):
            def call(self, fn, *args, timeout=None, op=""):
                calls.append((op, timeout))
                return super().call(fn, *args, timeout=timeout, op=op)

        app = FakeApp()
        w = SpyWorker(timeout=15.0, grace=0.2)
        p = ComPort(worker=w, app_factory=lambda: app, settle=0.0)
        p.attach()
        p.ensure_document()
        small_pl, _ = payload(3, "s")
        p.insert(small_pl, "text/xml")
        p.bounds_of(1)
        p.move_group(1, 10, 0)
        p.ensure_page_size(500, 700)
        p.set_poster_mode(500, 700)
        p.export_cdxml()
        p.export_data("text/xml")
        p.describe_com()
        p.open_file(r"C:\tmp\t.cdxml")
        p.restore_snapshot(small_pl)
        bulk_pl = small_pl + (" " * 200_500)
        p.insert(bulk_pl, "text/xml")
        p.restore_snapshot(bulk_pl)
        p.close()

        by_op: dict[str, list[float | None]] = {}
        for op, t in calls:
            by_op.setdefault(op, []).append(t)

        for light_op in ("attach", "ensure_document", "bounds_of", "move_group", "ensure_page_size", "set_poster_mode"):
            self.assertEqual(by_op[light_op][-1], DEFAULT_TIMEOUT, light_op)
        for heavy_op in ("export_cdxml", "export_data", "describe_com", "open_file"):
            self.assertEqual(by_op[heavy_op][-1], SLOW_TIMEOUT, heavy_op)
        self.assertEqual(by_op["insert"], [SLOW_TIMEOUT, BULK_TIMEOUT])
        self.assertEqual(by_op["restore_snapshot"], [SLOW_TIMEOUT, BULK_TIMEOUT])

    def test_winutil_safe_guards(self):
        self.assertEqual(winutil.CHEMDRAW_WINDOW_CLASS, "CSWFrame")
        self.assertFalse(winutil.is_pid_alive(-1))
        self.assertFalse(winutil.is_pid_alive(0))
        self.assertFalse(winutil.is_pid_alive(None))
        self.assertFalse(winutil.terminate_pid(None))
        self.assertFalse(winutil.terminate_pid(-1))
        self.assertFalse(winutil.terminate_pid(0))
        self.assertIsNone(winutil.window_pid(None))
        self.assertIsNone(winutil.window_pid(0))


class _ChemDraw23GraphicItem:
    def __init__(self, owner, *, use_objects_clear: bool = False):
        self._owner = owner
        self._use_objects_clear = use_objects_clear
        self.deleted = False

    def Delete(self):
        if self._use_objects_clear:
            raise AttributeError("Delete")
        self.deleted = True
        if self in self._owner._items:
            self._owner._items.remove(self)

    @property
    def Objects(self):
        item = self

        class _Obj:
            @staticmethod
            def Clear():
                item.deleted = True
                if item in item._owner._items:
                    item._owner._items.remove(item)

        return _Obj()


class _ChemDraw23GraphicsCollection:
    """模拟 ChemDraw 23.1.1.3 的 doc.Graphics：仅有 Count / Item，无 .Clear()。"""

    def __init__(self, *, com_member_not_found: bool = False):
        self._items: list[_ChemDraw23GraphicItem] = []
        self._com_member_not_found = com_member_not_found

    def add_item(self, *, use_objects_clear: bool = False):
        it = _ChemDraw23GraphicItem(self, use_objects_clear=use_objects_clear)
        self._items.append(it)
        return it

    @property
    def Count(self):
        return len(self._items)

    def Item(self, idx: int):
        return self._items[idx - 1]

    def __getattr__(self, name: str):
        if name == "Clear" and self._com_member_not_found:
            from fakecom import FakeComError

            def _raise_missing():
                raise FakeComError(0x80020003, "DISP_E_MEMBERNOTFOUND")

            return _raise_missing
        raise AttributeError(f"<unknown>.{name}")


class TestWave3DefectsComPort(unittest.TestCase):
    def test_clear_doc_graphics_and_restore_snapshot_without_clear_method(self):
        from chemchat.driver.com_port import _clear_doc_graphics

        # 1. 空 Graphics 集合（无 .Clear()）-> already_empty, ok=True
        app_empty = FakeApp()
        app_empty.docs[0].Graphics = _ChemDraw23GraphicsCollection()
        res_empty = _clear_doc_graphics(app_empty.docs[0])
        self.assertEqual(
            res_empty,
            {"has_graphics": True, "method": "already_empty", "cleared": 0, "remaining": 0, "ok": True},
        )
        p_empty = port(app_empty)
        p_empty.restore_snapshot(payload(3, "ok_empty")[0])
        self.assertIn("ok_empty", p_empty.export_cdxml())
        p_empty.close()

        # 2. 非空 Graphics 集合（无 .Clear()，含 Delete 与 Objects.Clear 两种项）-> 逆序清空, ok=True
        for use_com_err in (False, True):
            with self.subTest(com_member_not_found=use_com_err):
                app_nonempty = FakeApp()
                gcol = _ChemDraw23GraphicsCollection(com_member_not_found=use_com_err)
                gcol.add_item(use_objects_clear=False)
                gcol.add_item(use_objects_clear=True)
                app_nonempty.docs[0].Graphics = gcol
                p_ne = port(app_nonempty)
                p_ne.restore_snapshot(payload(3, "ok_deleted")[0])
                self.assertEqual(gcol.Count, 0)
                self.assertIn("ok_deleted", p_ne.export_cdxml())
                p_ne.close()

    def test_clear_doc_graphics_rethrows_dead_proxy_error(self):
        from chemchat.driver.com_port import _clear_doc_graphics
        from fakecom import FakeComError

        class _DeadGraphics:
            Count = 1

            def Clear(self):
                raise FakeComError(0x800706BA, "RPC_S_SERVER_UNAVAILABLE")

        doc = type("_Doc", (), {"Graphics": _DeadGraphics()})()
        with self.assertRaises(FakeComError):
            _clear_doc_graphics(doc)

    def test_single_page_a4_poster_does_not_bloat_width_pages_for_518pt_content(self):
        # 复现实机 GF-01（空白 A4 宽 523.20pt，内容右缘 518.23pt）：绝不能扩到 591/627pt
        app = FakeApp(page=(523.2, 769.8), drawing_space=0)
        p = port(app)
        p.set_poster_mode(518.23 + 12.0, 151.8)
        self.assertEqual(app.docs[0].DrawingSpace, 1)
        self.assertAlmostEqual(app.docs[0].Width, 523.2, places=2)
        self.assertEqual(app.docs[0].NumPagesWide, 1)

        gf01_style_xml = (
            '<CDXML BondLength="14.4"><fonttable><font id="3" name="Arial"/></fonttable>'
            '<page id="1" BoundingBox="0 0 523.20 769.80" WidthPages="1" HeightPages="1" DrawingSpace="poster">'
            '<group id="2"><fragment id="3">'
            '<n id="4" p="41.23 76.85"/><n id="5" p="518.23 76.85"/>'
            '<b id="6" B="4" E="5" Order="1"/></fragment></group></page></CDXML>'
        )
        p.insert(gf01_style_xml, "text/xml")
        self.assertAlmostEqual(app.docs[0].Width, 523.2, places=2)
        self.assertEqual(app.docs[0].NumPagesWide, 1)

        # restore_snapshot 在海报模式下也不得把 513pt 内容撑过单页宽 523.2pt
        p.restore_snapshot(gf01_style_xml.replace("518.23", "513.00"))
        self.assertAlmostEqual(app.docs[0].Width, 523.2, places=2)
        self.assertEqual(app.docs[0].NumPagesWide, 1)
        p.close()

    def test_sn2_dash_partial_bonds_median_2304_temporarily_matches_doc_bond_length_and_restores(self):
        from chemchat.driver.com_port import _coord_paste_ref_bond_length

        # 复现 GF-05 含 3 条 14.4pt C-H + 2 条 23.04pt Dash 轴向虚键 + 27.9/30.4pt 端键（全部 7 条键中位数 23.04pt）
        sn2_dash_xml = (
            '<CDXML BondLength="14.4"><fonttable><font id="3" name="Arial"/></fonttable>'
            '<page id="1" BoundingBox="0 0 523.20 769.80" WidthPages="1" HeightPages="1" DrawingSpace="poster">'
            '<group id="459">'
            '<fragment id="406">'
            '<n id="407" p="108.64 67.50" Element="6" NumHydrogens="3"/>'
            '<n id="409" p="136.54 67.50" Element="35" NumHydrogens="0"/>'
            '<b id="410" B="407" E="409" Order="1"/>'
            '</fragment>'
            '<fragment id="417">'
            '<n id="418" p="238.54 68.60" Element="8" NumHydrogens="1"/>'
            '<n id="420" p="261.58 68.60"/>'
            '<n id="421" p="284.62 68.60" Element="35" NumHydrogens="0"/>'
            '<n id="422" p="261.58 54.20" Element="1" NumHydrogens="0"/>'
            '<n id="423" p="253.95 80.81" Element="1" NumHydrogens="0"/>'
            '<n id="424" p="269.21 80.81" Element="1" NumHydrogens="0"/>'
            '<b id="425" B="420" E="422" Order="1"/>'
            '<b id="426" B="420" E="423" Order="1" Display="WedgeBegin"/>'
            '<b id="427" B="420" E="424" Order="1" Display="WedgedHashBegin"/>'
            '<b id="429" B="420" E="421" Order="1" Display="Dash"/>'
            '<b id="431" B="418" E="420" Order="1" Display="Dash"/>'
            '</fragment>'
            '<fragment id="445">'
            '<n id="446" p="419.56 67.50" Element="6" NumHydrogens="3"/>'
            '<n id="448" p="389.16 67.50" Element="8" NumHydrogens="1"/>'
            '<b id="449" B="446" E="448" Order="1"/>'
            '</fragment>'
            '</group></page></CDXML>'
        )
        ref_bl = _coord_paste_ref_bond_length(sn2_dash_xml, 14.4)
        self.assertIsNotNone(ref_bl)
        self.assertAlmostEqual(ref_bl, 23.04, delta=0.05)

        app = FakeApp(page=(523.2, 769.8), drawing_space=0)
        doc = app.docs[0]

        class _MockSettings:
            def __init__(self) -> None:
                self.BondLength = 14.4

        doc.Settings = _MockSettings()
        seen_bl: list[float] = []
        orig_put = doc.Objects._put

        def _spy_put(mime, data):
            seen_bl.append(float(doc.Settings.BondLength))
            return orig_put(mime, data)

        doc.Objects._put = _spy_put
        p = port(app)
        p.insert(sn2_dash_xml, "text/xml")
        self.assertEqual(len(seen_bl), 1)
        self.assertAlmostEqual(seen_bl[0], 23.04, delta=0.05)
        self.assertAlmostEqual(doc.Settings.BondLength, 14.4, places=3)
        p.close()


if __name__ == "__main__":
    unittest.main()
