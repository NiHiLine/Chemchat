"""端到端（需要 RDKit，沙箱里没有会自动跳过——请在你的机器上运行）：
真实的化学解析 → 实时插入（假 ChemDraw）→ 从"ChemDraw 里的文档"读回 → 与 SMILES 比对（含手性）。
这条链上除了真实 ChemDraw，其余都是真的。"""
import importlib.util, os, tempfile, unittest

HAVE = importlib.util.find_spec("rdkit") is not None


def drawn(app, compounds, opts=None, **kw):
    from chemchat.driver.com_port import ComPort
    from chemchat.driver.session import DrawSession
    from chemchat.driver.worker import ComWorker
    from chemchat.options import RenderOptions
    from chemchat.prepare import prepare_units
    opts = opts or RenderOptions(use_pubchem=False)
    units, errors = prepare_units(compounds, opts)
    port = ComPort(worker=ComWorker(timeout=5, grace=1), app_factory=lambda: app, settle=0.0)
    rep = DrawSession(port, native_labels=opts.native_labels, **kw).draw(units, opts)
    return units, errors, rep


@unittest.skipUnless(HAVE, "需要 RDKit")
class AminoAcids(unittest.TestCase):
    def compounds(self, lang="zh"):
        from chemchat.compounds import compounds_from_preset
        return compounds_from_preset("standard_20", lang)

    def test_the_video_scenario_20_amino_acids_with_chinese_names(self):
        from fakecom import FakeApp
        from chemchat.options import RenderOptions
        app = FakeApp()
        units, errors, rep = drawn(app, self.compounds("zh"), RenderOptions(use_pubchem=False, show_english=False))
        self.assertEqual(errors, [])
        self.assertEqual((rep.drawn, rep.expected), (20, 20))
        self.assertEqual([u.name for u in units[:4]], ["甘氨酸", "丙氨酸", "缬氨酸", "亮氨酸"])      # 教科书顺序
        self.assertEqual([c["status"] for c in rep.checks], ["ok"] * 20, rep.checks)              # 手性全部读回一致
        xml = app.docs[0]._export()
        for name in ("甘氨酸", "异亮氨酸", "组氨酸"):
            self.assertIn(name, xml)
        self.assertNotIn("Glycine", xml)                                                           # 只有中文名，和视频一样
        rects = [g.rect for g in app.docs[0].groups]
        self.assertGreaterEqual(min(r.left for r in rects), 0)
        self.assertLessEqual(max(r.right for r in rects), 540)

    def test_survives_chemdraw_recentering_every_paste(self):
        from fakecom import FakeApp
        from chemchat.placement import fatal, find_violations
        app = FakeApp(recenter=(270, 360))
        units, _, rep = drawn(app, self.compounds("zh"))
        self.assertGreater(rep.moves, 0)
        self.assertEqual([c["status"] for c in rep.checks], ["ok"] * 20)
        self.assertEqual(fatal(find_violations([g.rect for g in app.docs[0].groups], 540, 720)), [])

    def test_both_label_modes_read_back_correctly(self):
        from fakecom import FakeApp
        from chemchat.options import RenderOptions
        for native in (True, False):
            app = FakeApp()
            _, _, rep = drawn(app, self.compounds("en"), RenderOptions(use_pubchem=False, native_labels=native))
            self.assertEqual([c["status"] for c in rep.checks], ["ok"] * 20, native)

    def test_22_amino_acids_with_unusual_residues(self):
        from fakecom import FakeApp
        from chemchat.compounds import compounds_from_preset
        app = FakeApp()
        units, _, rep = drawn(app, compounds_from_preset("proteinogenic_22", "zh"))
        self.assertEqual(rep.drawn, 22)
        self.assertEqual([c["status"] for c in rep.checks], ["ok"] * 22, [c for c in rep.checks if c["status"] != "ok"])


@unittest.skipUnless(HAVE, "需要 RDKit")
class OtherChemistry(unittest.TestCase):
    def test_salts_small_molecules_drugs_and_metabolites(self):
        from fakecom import FakeApp
        from chemchat.compounds import Compound
        smi = [("水", "O"), ("氯化钠", "[Na+].[Cl-]"), ("氯化镁", "[Mg+2].[Cl-].[Cl-]"), ("氯化铵", "[NH4+].[Cl-]"),
               ("尿素", "NC(N)=O"), ("尿酸", "C12=C(NC(=O)N1)NC(=O)NC2=O"), ("咖啡因", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
               ("布洛芬", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"), ("对乙酰氨基酚", "CC(=O)Nc1ccc(O)cc1"),
               ("硝基苯甲醚", "O=[N+]([O-])c1ccc(OC)cc1"), ("脱氧腺苷酸", "Nc1ncnc2c1ncn2[C@H]1C[C@H](O)[C@@H](COP(=O)(O)O)O1")]
        app = FakeApp()
        units, errors, rep = drawn(app, [Compound(display=n, smiles=s) for n, s in smi])
        self.assertEqual(errors, [])
        self.assertEqual([c["status"] for c in rep.checks], ["ok"] * len(smi), rep.checks)

    def test_ions_are_placed_apart_inside_their_unit(self):
        from fakecom import FakeApp
        from chemchat.compounds import Compound
        app = FakeApp()
        drawn(app, [Compound(display="氯化钠", smiles="[Na+].[Cl-]")])
        self.assertEqual(len(app.docs[0].groups), 1)
        r = app.docs[0].groups[0].rect
        self.assertGreater(r.width, 40)                                  # 两个离子没有叠在一起


@unittest.skipUnless(HAVE, "需要 RDKit")
class FullRunner(unittest.TestCase):
    def test_one_sentence_all_the_way_with_real_chemistry(self):
        from fakecom import FakeApp
        from chemchat.driver.com_port import ComPort
        from chemchat.driver.worker import ComWorker
        from chemchat.options import RenderOptions
        from chemchat.prepare import prepare_units
        from chemchat.runner import Runner
        app = FakeApp()
        plan = {"preset": "standard_20", "preset_language": "zh", "compounds": [], "show_english": False,
                "notes": "20 种标准氨基酸，教科书顺序"}
        r = Runner({"out_dir": tempfile.mkdtemp()},
                   port_factory=lambda: ComPort(worker=ComWorker(timeout=5, grace=1), app_factory=lambda: app, settle=0.0),
                   plan_fn=lambda req, key, model, log=None, **kw: dict(text="", plan=plan),
                   prepare_fn=lambda cs, o: prepare_units(cs, RenderOptions(use_pubchem=False, show_english=o.show_english)))
        res = r.run("所有天然氨基酸的结构，附带中文名称", "k")
        self.assertTrue(res.ok, res.summary)
        self.assertEqual(res.summary, "已画 20/20 个 · 自检 20/20")
        self.assertEqual(res.mode, "live")


if __name__ == "__main__":
    unittest.main()
