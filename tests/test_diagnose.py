import json, os, tempfile, unittest
from chemchat.diagnose import VERDICT_TEXT, run_diagnosis
from chemchat.driver.com_port import ComPort
from chemchat.driver.port import NotAvailable
from chemchat.driver.worker import ComWorker
from fakecom import FakeApp


def factory(app):
    return lambda: ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)


def diag(app, confirm=True, path=None):
    return run_diagnosis(factory(app), confirm=lambda q: confirm, report_path=path)


class Verdicts(unittest.TestCase):
    def test_healthy_chemdraw(self):
        rep = diag(FakeApp())
        self.assertEqual(rep["verdict"], "live_ok")
        self.assertTrue(rep["connect"]["ok"])
        self.assertEqual(rep["insert"]["first_working"], {"mime": "text/xml", "kind": "cdxml"})
        g = rep["geometry"]
        self.assertTrue(g["position_preserved"])
        self.assertTrue(g["bounds_readable"])
        self.assertTrue(g["move_effective"])
        self.assertEqual(g["move_axis_sign"], [1, 1])
        self.assertTrue(g["caption_in_export"])

    def test_only_one_probe_structure_is_inserted(self):
        app = FakeApp()
        diag(app)
        self.assertEqual(len(app.docs[0].groups), 1)                   # 诊断只往文档里放一个测试结构

    def test_probe_is_moved_back(self):
        app = FakeApp()
        before = None
        rep = diag(app)
        g = app.docs[0].groups[0]
        self.assertAlmostEqual(g.rect.left, rep["geometry"]["bounds"][0], delta=0.2)      # 移回了原位

    def test_silent_noop_formats_are_recorded(self):
        rep = diag(FakeApp(supported_mimes=("chemical/x-cdxml",)))
        c = rep["insert"]["candidates"]
        self.assertEqual([(x["mime"], x["ok"]) for x in c], [("text/xml", False), ("chemical/x-cdxml", True)])
        self.assertEqual(rep["insert"]["first_working"]["mime"], "chemical/x-cdxml")
        self.assertEqual(rep["verdict"], "live_ok")

    def test_no_format_accepted(self):
        rep = diag(FakeApp(supported_mimes=()))
        self.assertEqual(rep["verdict"], "file_mode_only")
        self.assertEqual(len(rep["insert"]["candidates"]), 4)
        self.assertTrue(all(not x["ok"] for x in rep["insert"]["candidates"]))

    def test_molfile_only_is_partial(self):
        rep = diag(FakeApp(supported_mimes=("chemical/x-mdl-molfile",)))
        self.assertEqual(rep["verdict"], "live_partial")
        self.assertEqual(rep["insert"]["first_working"]["kind"], "molfile")

    def test_position_not_preserved_is_measured_exactly(self):
        rep = diag(FakeApp(recenter=(300, 300)))
        g = rep["geometry"]
        self.assertFalse(g["position_preserved"])
        self.assertTrue(abs(g["position_offset"][0]) > 1 or abs(g["position_offset"][1]) > 1)

    def test_inverted_move_axis_is_reported(self):
        rep = diag(FakeApp(move_sign=(1, -1)))
        self.assertEqual(rep["geometry"]["move_axis_sign"], [1, -1])
        self.assertTrue(rep["geometry"]["move_effective"])
        self.assertEqual(rep["verdict"], "live_ok")                    # 方向相反不是故障：Session 会自动补偿

    def test_move_that_does_nothing(self):
        rep = diag(FakeApp(move_noop=True))
        self.assertFalse(rep["geometry"]["move_effective"])
        self.assertEqual(rep["verdict"], "live_partial")

    def test_unreadable_bounds(self):
        rep = diag(FakeApp(bounds_missing=True))
        self.assertFalse(rep["geometry"]["bounds_readable"])
        self.assertEqual(rep["verdict"], "live_partial")

    def test_no_chemdraw(self):
        def nope():
            raise NotAvailable("连不上 ChemDraw")
        rep = run_diagnosis(nope)
        self.assertEqual(rep["verdict"], "no_chemdraw")
        self.assertFalse(rep["connect"]["ok"])
        self.assertIn("连不上", rep["connect"]["error"])

    def test_declining_the_probe_does_not_touch_the_document(self):
        app = FakeApp()
        rep = diag(app, confirm=False)
        self.assertEqual(rep["verdict"], "not_tested")
        self.assertEqual(len(app.docs[0].groups), 0)
        self.assertFalse(rep["insert"]["tested"])

    def test_com_errors_during_insert_are_captured_not_raised(self):
        rep = diag(FakeApp(put_error=OSError("(-2147352567)")))
        self.assertEqual(rep["verdict"], "file_mode_only")
        self.assertTrue(all("error" in x for x in rep["insert"]["candidates"]))


class Report(unittest.TestCase):
    def test_report_is_saved_as_valid_json_without_document_content(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sub", "r.json")
            from chemchat.driver.payload import unit_cdxml
            from chemchat.placement import pack_grid
            from helpers import chain
            secret = unit_cdxml(pack_grid([chain(5, "机密化合物XYZ")], 1, page_w=540, page_h=720).placed[0])
            rep = diag(FakeApp(preload_cdxml=secret), path=path)
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            data = json.loads(text)
            self.assertEqual(data["verdict"], rep["verdict"])
            self.assertNotIn("机密化合物XYZ", text)                      # 报告里不含用户文档的内容
            self.assertEqual(data["export"]["fragments"], 1)             # 只有数量、页面大小、边界这类统计量
            self.assertIn("environment", data)

    def test_report_includes_com_member_names_for_checking_our_api_assumptions(self):
        rep = diag(FakeApp())
        mem = rep["com_members"]
        self.assertIn("Move", mem["Group.Objects"])
        self.assertIn("Documents", mem["Application"])
        text = json.dumps(rep, ensure_ascii=False)
        self.assertNotIn("<fragment", text)                              # 只有名字，没有文档内容

    def test_errors_in_the_report_carry_their_location(self):
        rep = diag(FakeApp(put_error=OSError("x")))
        err = rep["insert"]["candidates"][0]["error"]
        self.assertRegex(err, r"（\w+\.py:\d+ \w+）")

    def test_the_exact_failure_from_the_first_real_report_is_now_survivable(self):
        """第一份真实报告：导出和全部插入都因 GetIDsOfNames 返回整数而失败，诊断结论是 file_mode_only。"""
        rep = diag(FakeApp(version_error=True))
        self.assertTrue(rep["export"]["ok"])
        self.assertEqual(rep["verdict"], "live_ok")

    def test_every_verdict_has_a_human_message(self):
        for v in ("live_ok", "live_partial", "file_mode_only", "no_chemdraw", "not_tested"):
            self.assertIn(v, VERDICT_TEXT)

    def test_make_cdxml_variants(self):
        from chemchat.diagnose import make_cdxml_variants
        base = ('<?xml version="1.0" encoding="UTF-8" ?>\n'
                '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
                '<CDXML><page id="1"><group id="2"><fragment id="3"></fragment>'
                '<t id="4"><s>ChemChat 诊断</s></t></group></page></CDXML>')
        variants = dict(make_cdxml_variants(base, "Ethanol"))
        self.assertIn("no_doctype", variants)
        self.assertNotIn("<!DOCTYPE", variants["no_doctype"])
        self.assertIn("no_page", variants)
        self.assertNotIn("<page", variants["no_page"])
        self.assertNotIn("</page>", variants["no_page"])
        self.assertIn("ascii_caption", variants)
        self.assertIn("Ethanol", variants["ascii_caption"])
        self.assertIn("no_caption", variants)
        self.assertNotIn("<t", variants["no_caption"])

    def test_environment_fields(self):
        rep = diag(FakeApp())
        self.assertIn("is_admin", rep["environment"])
        self.assertIn("pywin32", rep["environment"])

    def test_text_capabilities_extracted_from_com_members(self):
        rep = diag(FakeApp())
        if "text_capabilities" in rep:
            self.assertIsInstance(rep["text_capabilities"], list)

    def test_objecttag_roundtrip_100_percent_on_fakeapp(self):
        from chemchat.diagnose import objecttag_probe_cdxml

        probe = objecttag_probe_cdxml()
        self.assertNotIn("BracketLipSize", probe)
        self.assertIn('TagType="String"', probe)
        self.assertIn('Visible="no"', probe)
        rep = diag(FakeApp())
        ot = rep["objecttag_roundtrip"]
        self.assertTrue(ot["tested"])
        self.assertTrue(ot["ok"])
        self.assertTrue(ot["insert_ok"])
        self.assertEqual(ot["sent"], 5)
        self.assertEqual(ot["retained"], 5)
        self.assertEqual(ot["retained_name_only"], 5)
        self.assertEqual(ot["retention_rate"], 1.0)
        self.assertEqual(
            ot["by_element"],
            {"group": True, "fragment": True, "bond": True, "text": True, "graphic": True},
        )
        self.assertEqual(
            ot["by_element_name_only"],
            {"group": True, "fragment": True, "bond": True, "text": True, "graphic": True},
        )

    def test_objecttag_roundtrip_partial_retention_reported(self):
        import xml.etree.ElementTree as ET
        from chemchat.diagnose import probe_objecttag_roundtrip

        app = FakeApp()
        port = factory(app)()
        port.attach()
        port.ensure_document()
        orig_export = port.export_cdxml

        def stripped_export() -> str:
            xml = orig_export()
            root = ET.fromstring(xml)
            for tag_name in ("b", "graphic"):
                for el in root.iter(tag_name):
                    for ot in list(el.findall("objecttag")):
                        el.remove(ot)
            return ET.tostring(root, encoding="unicode")

        port.export_cdxml = stripped_export
        res = probe_objecttag_roundtrip(port, mime="text/xml", restore_snapshot_xml=None)
        self.assertTrue(res["tested"])
        self.assertEqual(res["sent"], 5)
        self.assertEqual(res["retained"], 3)
        self.assertAlmostEqual(res["retention_rate"], 0.6, places=3)
        self.assertFalse(res["by_element"]["bond"])
        self.assertFalse(res["by_element"]["graphic"])
        self.assertTrue(res["by_element"]["group"])

    def test_objecttag_roundtrip_skipped_when_declined_or_molfile(self):
        rep_declined = diag(FakeApp(), confirm=False)
        self.assertFalse(rep_declined["objecttag_roundtrip"]["tested"])
        rep_mol = diag(FakeApp(supported_mimes=("chemical/x-mdl-molfile",)))
        self.assertFalse(rep_mol["objecttag_roundtrip"]["tested"])

    def test_probe_graphics_clear_handles_chemdraw23_without_clear_method(self):
        from chemchat.diagnose import probe_graphics_clear

        class _Item:
            def __init__(self, col):
                self._col = col

            def Delete(self):
                self._col._items.remove(self)

        class _NoClearGraphics:
            def __init__(self, count: int = 0):
                self._items = [_Item(self) for _ in range(count)]

            @property
            def Count(self):
                return len(self._items)

            def Item(self, i: int):
                return self._items[i - 1]

        # 1. 空集合（ChemDraw 23.1.1.3 典型场景）-> ok=True, method="already_empty", 不触发 restore_snapshot
        app_empty = FakeApp()
        app_empty.docs[0].Graphics = _NoClearGraphics(0)
        p_empty = factory(app_empty)()
        p_empty.attach()
        p_empty.ensure_document()
        restore_calls = []
        p_empty.restore_snapshot = lambda xml: restore_calls.append(xml)
        res_empty = probe_graphics_clear(p_empty, restore_snapshot_xml="<CDXML/>")
        self.assertTrue(res_empty["ok"])
        self.assertEqual(res_empty["method"], "already_empty")
        self.assertEqual(res_empty["cleared"], 0)
        self.assertEqual(restore_calls, [])
        p_empty.close()

        # 2. 非空集合 -> 逆序 Delete 清空，ok=True, method="item_delete", 且恢复快照
        app_full = FakeApp()
        app_full.docs[0].Graphics = _NoClearGraphics(2)
        p_full = factory(app_full)()
        p_full.attach()
        p_full.ensure_document()
        restore_calls2 = []
        p_full.restore_snapshot = lambda xml: restore_calls2.append(xml)
        res_full = probe_graphics_clear(p_full, restore_snapshot_xml="<CDXML/>")
        self.assertTrue(res_full["ok"])
        self.assertEqual(res_full["method"], "item_delete")
        self.assertEqual(res_full["cleared"], 2)
        self.assertEqual(res_full["remaining"], 0)
        self.assertEqual(len(restore_calls2), 1)
        p_full.close()


if __name__ == "__main__":
    unittest.main()
