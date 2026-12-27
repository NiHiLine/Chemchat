"""Wave 2.5 (W2.5) 专项回归测试：
  1. Clean-room 离线结构简式解析器 (chemchat/formula_parser.py) 及 compounds.py Tier-2 离线接入；
  2. 反向保护基/超原子缩写别名 (properties.py) 与 selfcheck.py Nickname 展开 + MolToInchi 往返校验；
  3. patcher.py MCS + 3× 杂原子加权 2D Kabsch 朝向锁定 (Δθ_MCS <= 2.0°) + resize_arrow 条件同步 + 跨模块兼容矩阵；
  4. agent.py 全工具 SMILES/循环预提交护栏、7 工具别名归一化、SYSTEM 瘦身 (>= 30%) 及离线路由 evals 100% 通过。
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

from rdkit import Chem

from chemchat import agent, compounds, config, properties
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict
from chemchat.driver.com_port import ComPort
from chemchat.driver.worker import ComWorker
from chemchat.formula_parser import parse_condensed_formula
from chemchat.ir import EditCanvasIR, PatchOperationIR, PropertiesIR
from chemchat.linter import lint_cdxml
from chemchat.patcher import apply_patch_to_cdxml
from chemchat.prepare import Unit
from chemchat.properties import _NICKNAME_SMILES, annotate_cdxml
from chemchat.reactions import ReactionScheme, plan_reaction_layout
from chemchat.runner import Runner
from chemchat.selfcheck import cdxml_to_molblocks, compare
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header, parse_floats
from chemchat.ui.controller import PanelController

TESTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from conftest import OfflineSocketGuard
import fakecom
from golden_auditor import audit_mcs_orientation_delta
from helpers import FakeView, SyncThread


def _canon(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    assert m is not None, f"bad test reference smiles: {smi}"
    return Chem.MolToSmiles(m, isomericSmiles=True)


class TestCondensedFormulaParserAndOfflineCompounds(unittest.TestCase):
    REQUIRED_FORMULAS = (
        ("PhB(OH)2", "OB(O)c1ccccc1"),
        ("Et3N", "CCN(CC)CC"),
        ("Me3SiCl", "C[Si](C)(C)Cl"),
        ("Me3SiCN", "C[Si](C)(C)C#N"),
        ("PhSiMe3", "C[Si](C)(C)c1ccccc1"),
        ("PhCH2Br", "BrCc1ccccc1"),
        ("PhCH2OH", "OCc1ccccc1"),
        ("PhCH2Cl", "ClCc1ccccc1"),
        ("PhCOOH", "O=C(O)c1ccccc1"),
        ("PhCO2H", "O=C(O)c1ccccc1"),
        ("PhCOCl", "O=C(Cl)c1ccccc1"),
        ("PhC(=O)Cl", "O=C(Cl)c1ccccc1"),
        ("PhCHO", "O=Cc1ccccc1"),
        ("PhNH2", "Nc1ccccc1"),
        ("PhOH", "Oc1ccccc1"),
        ("PhOMe", "COc1ccccc1"),
        ("PhNO2", "O=[N+]([O-])c1ccccc1"),
        ("PhCN", "N#Cc1ccccc1"),
        ("PhCCH", "C#Cc1ccccc1"),
        ("PhC#CH", "C#Cc1ccccc1"),
        ("Ph3P", "c1ccc(P(c2ccccc2)c2ccccc2)cc1"),
        ("Ph2P(O)H", "O=[PH](c1ccccc1)c1ccccc1"),
        ("B(OMe)3", "COB(OC)OC"),
        ("(MeO)3B", "COB(OC)OC"),
        ("Et2O", "CCOCC"),
        ("Et2NH", "CCNCC"),
        ("Me2NH", "CNC"),
        ("i-Pr2NEt", "CCN(C(C)C)C(C)C"),
        ("EtN(i-Pr)2", "CCN(C(C)C)C(C)C"),
        ("t-BuOH", "CC(C)(C)O"),
        ("t-BuBr", "CC(C)(C)Br"),
        ("i-PrOH", "CC(C)O"),
        ("(CH3)3COH", "CC(C)(C)O"),
        ("(CH3)2CHOH", "CC(C)O"),
        ("(CH3)2C=O", "CC(C)=O"),
        ("CF3COOH", "O=C(O)C(F)(F)F"),
        ("CF3CO2H", "O=C(O)C(F)(F)F"),
        ("CH2Cl2", "ClCCl"),
        ("CHCl3", "ClC(Cl)Cl"),
        ("CCl4", "ClC(Cl)(Cl)Cl"),
        ("CH3COCH3", "CC(C)=O"),
        ("CH3CONMe2", "CC(=O)N(C)C"),
        ("Me2SO", "CS(C)=O"),
        ("MeO2CCH2CH2CO2Me", "COC(=O)CCC(=O)OC"),
        ("HOCH2CH2OH", "OCCO"),
        ("ClCH2CH2Cl", "ClCCCl"),
        ("Br(CH2)3Br", "BrCCCBr"),
        ("CH2=CHCO2Me", "C=CC(=O)OC"),
        ("BocNHCH2COOH", "CC(C)(C)OC(=O)NCC(=O)O"),
        ("p-MeOC6H4Br", "COc1ccc(Br)cc1"),
        ("4-MeOC6H4Br", "COc1ccc(Br)cc1"),
        ("o-ClC6H4OH", "Oc1ccccc1Cl"),
        ("m-BrC6H4CHO", "O=Cc1cccc(Br)c1"),
        ("4-FC6H4B(OH)2", "OB(O)c1ccc(F)cc1"),
        ("HOOCCH2COOH", "O=C(O)CC(=O)O"),
    )

    def test_required_condensed_formulas_parse_to_exact_canonical_smiles(self):
        with OfflineSocketGuard() as guard:
            for expr, exp_smi in self.REQUIRED_FORMULAS:
                with self.subTest(expr=expr):
                    got = parse_condensed_formula(expr)
                    self.assertIsNotNone(got, f"failed to parse {expr!r}")
                    self.assertEqual(got, _canon(exp_smi), f"{expr}: got {got}, expected {_canon(exp_smi)}")
            self.assertEqual(guard.blocked_attempts, [])

    def test_rejects_markush_prose_cjk_bare_radicals_and_invalid_valences(self):
        rejects = (
            "",
            "   ",
            "aspirin",
            "Aspirin",
            "benzene",
            "acetic acid",
            "phenylboronic acid",
            "苯",
            "阿司匹林",
            "ArBr",
            "ArB(OH)2",
            "RCOOH",
            "R2NH",
            "RX",
            "Ph-R",
            "HetBr",
            "Ph",
            "Me",
            "Boc",
            "OH",
            "CN",
            "NO",
            "CO",
            "CH5",
            "B(OH)4",
            "C(C)(C",
            "C6H4Br2",
            "TotallyUnknownConfidentialMolecule123",
        )
        for expr in rejects:
            with self.subTest(expr=expr):
                self.assertIsNone(parse_condensed_formula(expr), f"should reject {expr!r}")

    def test_compounds_tier2_offline_lookup_resolve_and_crosscheck(self):
        with OfflineSocketGuard() as guard, config.confidential_scope(True):
            # Tier 1 local-dict priority stays intact
            r_pph3 = compounds.lookup("PPh3")
            self.assertTrue(r_pph3["source"].startswith("local-dict"))

            # Tier 2 formula-parser resolves offline condensed formulas with zero network access
            for expr, exp_smi in (
                ("Me3SiCN", "C[Si](C)(C)C#N"),
                ("PhCH2OH", "OCc1ccccc1"),
                ("MeO2CCH2CH2CO2Me", "COC(=O)CCC(=O)OC"),
                ("BocNHCH2COOH", "CC(C)(C)OC(=O)NCC(=O)O"),
                ("p-MeOC6H4Br", "COc1ccc(Br)cc1"),
                ("Ph2P(O)H", "O=[PH](c1ccccc1)c1ccccc1"),
            ):
                res = compounds.lookup(expr)
                self.assertEqual(res["source"], "formula-parser", expr)
                self.assertIsNone(res["cid"])
                self.assertEqual(res["smiles"], _canon(exp_smi), expr)

                c = compounds.resolve(compounds.Compound(query=expr), use_pubchem=True)
                self.assertEqual(c.source, "formula-parser", expr)
                self.assertEqual(c.smiles, _canon(exp_smi), expr)

            # Offline cross-check replaces hallucinated SMILES with formula-parser structure
            c_fix = compounds.resolve(
                compounds.Compound(query="Me3SiCN", smiles="CCC"),
                use_pubchem=True,
            )
            self.assertEqual(c_fix.smiles, _canon("C[Si](C)(C)C#N"))
            self.assertIn("replaced mismatched SMILES", c_fix.source)
            self.assertTrue(c_fix.warnings)

            self.assertEqual(guard.blocked_attempts, [])


class TestReversedProtectingGroupsAndSelfcheckInchi(unittest.TestCase):
    REQUIRED_ALIASES = (
        "BocHN", "CbzHN", "FmocHN", "BnO2CHN", "AcHN", "TfaHN", "TsHN", "NHTs",
        "MsHN", "NHMs", "BnHN", "NHBn", "OCF3", "F3CO", "B(OH)2", "CONH2",
        "CONMe2", "SO3H", "SO2NH2", "MeS", "SMe", "CO2Me", "CO2Et", "CO2tBu",
        "MeO2C", "EtO2C", "tBuO2C", "HO2C", "O2N", "NC", "F3C", "MeO", "EtO",
        "BnO", "PhO", "AcO", "TsO", "MsO", "TfO", "TBSO", "OTBS", "OTBDMS",
        "TBDMSO", "TMSO", "OTMS", "PivO", "OPiv", "BzO", "OBz",
    )

    def test_all_reversed_and_superatom_aliases_valid_single_dummy_rdkit(self):
        for alias in self.REQUIRED_ALIASES:
            with self.subTest(alias=alias):
                self.assertIn(alias, _NICKNAME_SMILES)
                smi = _NICKNAME_SMILES[alias]
                mol = Chem.MolFromSmiles(smi)
                self.assertIsNotNone(mol, f"invalid SMILES for {alias}: {smi}")
                dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
                self.assertEqual(len(dummies), 1)
                self.assertEqual(dummies[0].GetDegree(), 1)

        # Pairwise chemical equivalence of reversed spellings
        for a, b in (
            ("BocHN", "NHBoc"),
            ("CbzHN", "BnO2CHN"),
            ("OCF3", "F3CO"),
            ("CO2tBu", "tBuO2C"),
            ("TBSO", "OTBS"),
            ("OTBDMS", "TBDMSO"),
            ("TMSO", "OTMS"),
            ("PivO", "OPiv"),
            ("BzO", "OBz"),
            ("TsHN", "NHTs"),
            ("MsHN", "NHMs"),
            ("BnHN", "NHBn"),
            ("MeS", "SMe"),
        ):
            self.assertEqual(_canon(_NICKNAME_SMILES[a]), _canon(_NICKNAME_SMILES[b]), f"{a} vs {b}")

    def test_selfcheck_nickname_fallback_and_inchi_verification(self):
        def _nick_cdxml(label: str, *, node_type: str = "Nickname") -> str:
            nt_attr = f' NodeType="{node_type}"' if node_type else ""
            return (
                '<?xml version="1.0" encoding="UTF-8" ?>'
                '<CDXML BondLength="14.4"><page id="1">'
                '<fragment id="10">'
                '<n id="11" p="100 100"/><n id="12" p="114.4 100"/>'
                f'<n id="13" p="128.8 100"{nt_attr}><t id="14" p="128.8 100"><s font="3" size="10">{label}</s></t></n>'
                '<b id="21" B="11" E="12" Order="1"/><b id="22" B="12" E="13" Order="1"/>'
                '</fragment></page></CDXML>'
            )

        for label, exp_smi in (
            ("BocHN", "CCNC(=O)OC(C)(C)C"),
            ("OCF3", "CCOC(F)(F)F"),
            ("B(OH)2", "CCB(O)O"),
            ("OTBS", "CCO[Si](C)(C)C(C)(C)C"),
        ):
            with self.subTest(label=label):
                xml = _nick_cdxml(label)
                blocks = cdxml_to_molblocks(xml)
                self.assertEqual(len(blocks), 1)
                cmp_ok = compare(exp_smi, blocks[0])
                self.assertEqual(cmp_ok["status"], "ok", cmp_ok)
                self.assertTrue(cmp_ok["inchi_match"], cmp_ok)

                # Also verify annotate_cdxml computes exact formula offline
                rep = annotate_cdxml(xml, PropertiesIR(scope="all", annotate=False))
                self.assertEqual(len(rep.results), 1)

        # Nested <fragment> Nickname (Ph-OMe) roundtrips cleanly through cdxml_to_molblocks + InChI
        nested_ome = (
            '<?xml version="1.0" encoding="UTF-8" ?>'
            '<CDXML BondLength="14.4"><page id="1">'
            '<fragment id="10">'
            '<n id="11" p="100 100"/><n id="12" p="114 100"/><n id="13" p="121 112"/>'
            '<n id="14" p="114 124"/><n id="15" p="100 124"/><n id="16" p="93 112"/>'
            '<n id="17" p="128 100" NodeType="Nickname">'
            '  <fragment id="18">'
            '    <n id="19" p="128 100" Element="8"/><n id="20" p="142 100"/>'
            '    <n id="21" p="120 100" Element="0" NodeType="ExternalConnectionPoint"/>'
            '    <b id="22" B="21" E="19" Order="1"/><b id="23" B="19" E="20" Order="1"/>'
            '  </fragment>'
            '</n>'
            '<b id="31" B="11" E="12" Order="1.5"/><b id="32" B="12" E="13" Order="1.5"/>'
            '<b id="33" B="13" E="14" Order="1.5"/><b id="34" B="14" E="15" Order="1.5"/>'
            '<b id="35" B="15" E="16" Order="1.5"/><b id="36" B="16" E="11" Order="1.5"/>'
            '<b id="37" B="12" E="17" Order="1"/>'
            '</fragment></page></CDXML>'
        )
        mbs_nested = cdxml_to_molblocks(nested_ome)
        cmp_nested = compare("COc1ccccc1", mbs_nested[0])
        self.assertEqual(cmp_nested["status"], "ok")
        self.assertTrue(cmp_nested["inchi_match"])

        # Genuine Markush wildcards (R / Ar / X) under Nickname still raise ValueError
        for markush in ("R", "Ar", "X"):
            with self.subTest(markush=markush):
                with self.assertRaises(ValueError):
                    cdxml_to_molblocks(_nick_cdxml(markush))

        # Chiral enantiomer check: compare returns stereo_mismatch + inchi_match=False
        dep_l = depict("C[C@@H](C(=O)O)N", "L-Ala")
        xml_l, _ = build_cdxml([dep_l.mol2d])
        mb_l = cdxml_to_molblocks(xml_l)[0]
        res_same = compare("C[C@@H](C(=O)O)N", mb_l)
        self.assertEqual(res_same["status"], "ok")
        self.assertTrue(res_same["inchi_match"])
        res_enant = compare("C[C@H](C(=O)O)N", mb_l)
        self.assertEqual(res_enant["status"], "stereo_mismatch")
        self.assertFalse(res_enant["inchi_match"])


class TestPatcherMcsKabschAndArrowSync(unittest.TestCase):
    def _build_rotated_single_mol_cdxml(self, smiles: str, label: str, angle_deg: float) -> str:
        dep = depict(smiles, label)
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        for a in dep.mol2d.atoms:
            a.x, a.y = a.x * ca - a.y * sa, a.x * sa + a.y * ca
        xml, _ = build_cdxml([dep.mol2d])
        return xml

    def test_replace_fragment_preserves_mcs_orientation_and_core_pinning(self):
        cases = (
            ("Clc1ccncc1", "4-Chloropyridine", 37.0, "COc1ccncc1", "4-甲氧基吡啶"),
            ("Brc1ccc2[nH]ccc2c1", "5-Bromoindole", 53.0, "COc1ccc2[nH]ccc2c1", "5-甲氧基吲哚"),
            ("O=Cc1ccc(Br)cc1", "4-Bromobenzaldehyde", 25.0, "O=Cc1ccc(OC)cc1", "4-甲氧基苯甲醛"),
        )
        for old_smi, old_lbl, rot_deg, new_smi, new_zh in cases:
            with self.subTest(old=old_lbl, rot=rot_deg):
                xml = self._build_rotated_single_mol_cdxml(old_smi, old_lbl, rot_deg)
                # Inject a custom <objecttag> on the old fragment to verify preservation
                hdr, body = extract_xml_header(xml)
                root_in = ET.fromstring(body)
                old_frag_in = root_in.find(".//fragment")
                self.assertIsNotNone(old_frag_in)
                ET.SubElement(old_frag_in, "objecttag", {"id": "9999", "Name": "KeepMe", "Value": "v1"})
                xml_tagged = hdr + ET.tostring(root_in, encoding="unicode")
                old_frag = ET.fromstring(extract_xml_header(xml_tagged)[1]).find(".//fragment")

                rep = apply_patch_to_cdxml(
                    xml_tagged,
                    EditCanvasIR(
                        operations=[
                            PatchOperationIR(
                                op="replace_fragment",
                                new_smiles=new_smi,
                                new_name=new_zh,
                                new_label=new_zh,
                            )
                        ]
                    ),
                )
                self.assertEqual(rep.applied, 1, rep.warnings)
                new_root = ET.fromstring(extract_xml_header(rep.cdxml)[1])
                new_frag = new_root.find(".//fragment")
                self.assertIsNotNone(new_frag)

                # Orientation lock: Δθ_MCS <= 2.0°
                mcs_rep = audit_mcs_orientation_delta(old_frag, new_frag, max_delta_deg=2.0)
                self.assertTrue(mcs_rep.passed, f"{old_lbl}: {mcs_rep}")
                self.assertLessEqual(mcs_rep.delta_deg, 2.0)

                # Objecttag preserved + CJK font hygiene on updated caption
                self.assertIsNotNone(new_frag.find("./objecttag[@Name='KeepMe']"))
                font_map = {f.get("id"): f.get("name") for f in new_root.findall("./fonttable/font")}
                cap_t = next(t for t in new_root.iter("t") if new_zh in "".join(t.itertext()))
                cjk_runs = [s for s in cap_t.findall("s") if any("\u4e00" <= ch <= "\u9fff" for ch in (s.text or ""))]
                self.assertTrue(cjk_runs)
                self.assertTrue(all("YaHei" in (font_map.get(s.get("font")) or "") for s in cjk_runs))

                # Cross-module compatibility: style_apply + linter zero errors
                styled = apply_style_to_cdxml(rep.cdxml, "RSC")
                lint_rep = lint_cdxml(styled.cdxml)
                self.assertEqual(lint_rep.error_count, 0, lint_rep.issues)

    def test_resize_arrow_syncs_scheme_step_and_spatial_conditions(self):
        # 1. Real reactions.py scheme with <scheme><step ReactionStepArrows / ObjectsAbove / ObjectsBelow>
        scheme = ReactionScheme(
            reactants=[Unit(mol=depict("Brc1ccccc1", "Bromobenzene").mol2d, smiles="Brc1ccccc1")],
            products=[Unit(mol=depict("c1ccc(-c2ccccc2)cc1", "Biphenyl").mol2d, smiles="c1ccc(-c2ccccc2)cc1")],
            reagents="Pd(PPh3)4, PhB(OH)2",
            conditions="K2CO3, THF/H2O, 80 °C",
        )
        _, rxn_xml, _ = plan_reaction_layout(scheme, style="ACS 1996")
        r_before = ET.fromstring(extract_xml_header(rxn_xml)[1])
        step = r_before.find(".//step")
        self.assertIsNotNone(step)
        above_ids = (step.get("ReactionStepObjectsAboveArrow") or "").split()
        below_ids = (step.get("ReactionStepObjectsBelowArrow") or "").split()
        self.assertTrue(above_ids and below_ids)

        arr_before = r_before.find(".//arrow")
        t_b = parse_floats(arr_before.get("Tail3D"), 2)
        h_b = parse_floats(arr_before.get("Head3D"), 2)
        old_cx = (t_b[0] + h_b[0]) / 2.0
        cond_before = {
            cid: parse_floats(r_before.find(f".//*[@id='{cid}']").get("p"), 2)
            for cid in above_ids + below_ids
        }
        frag_before = {
            f.get("id"): parse_floats(f.find("n").get("p"), 2)
            for f in r_before.iter("fragment")
        }

        rep = apply_patch_to_cdxml(
            rxn_xml,
            EditCanvasIR(operations=[PatchOperationIR(op="resize_arrow", delta_pt=40.0, anchor="tail")]),
        )
        self.assertEqual(rep.applied, 1)
        r_after = ET.fromstring(extract_xml_header(rep.cdxml)[1])
        arr_after = r_after.find(".//arrow")
        t_a = parse_floats(arr_after.get("Tail3D"), 2)
        h_a = parse_floats(arr_after.get("Head3D"), 2)
        new_cx = (t_a[0] + h_a[0]) / 2.0
        dx = new_cx - old_cx
        self.assertAlmostEqual(dx, 20.0, places=1)

        # All above & below condition texts shifted by +20.0 pt in X and 0 in Y
        for cid in above_ids + below_ids:
            el = r_after.find(f".//*[@id='{cid}']")
            pa = parse_floats(el.get("p"), 2)
            pb = cond_before[cid]
            self.assertAlmostEqual(pa[0] - pb[0], dx, places=2)
            self.assertAlmostEqual(pa[1] - pb[1], 0.0, places=2)

        # Reactant & product fragments remained strictly untouched
        for fid, p0 in frag_before.items():
            f_after = next(f for f in r_after.iter("fragment") if f.get("id") == fid)
            p1 = parse_floats(f_after.find("n").get("p"), 2)
            self.assertEqual(p1, p0)

        # Style apply + linter compatibility after resize_arrow
        styled = apply_style_to_cdxml(rep.cdxml, "ACS 1996")
        self.assertEqual(lint_cdxml(styled.cdxml).error_count, 0)

    def test_patcher_undo_redo_atomicity_via_controller(self):
        xml = self._build_rotated_single_mol_cdxml("Clc1ccncc1", "4-Chloropyridine", 30.0)
        app = fakecom.FakeApp(preload_cdxml=xml)
        view = FakeView()

        def make_port():
            return ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"api_key": "sk-test", "out_dir": tmp}
            ctrl = PanelController(
                view,
                cfg,
                runner_factory=lambda c, emit: Runner(
                    c,
                    port_factory=make_port,
                    plan_fn=lambda req, key, model, **kw: {
                        "text": "",
                        "plan": {
                            "action": "edit_canvas",
                            "edit_canvas": {
                                "operations": [
                                    {
                                        "op": "replace_fragment",
                                        "new_smiles": "COc1ccncc1",
                                        "new_name": "4-Methoxypyridine",
                                        "new_label": "4-Methoxypyridine",
                                    }
                                ]
                            },
                        },
                    },
                    emit=emit,
                ),
                thread_factory=SyncThread,
            )
            self.assertTrue(ctrl.submit("把氯换成甲氧基"))
            ctrl.pump()
            self.assertTrue(ctrl.last_result.ok, ctrl.last_result.summary)
            self.assertIn("4-Methoxypyridine", app.ActiveDocument._export())
            self.assertEqual(len(ctrl.undo_stack), 1)

            self.assertTrue(ctrl.undo())
            ctrl.pump()
            self.assertIn("4-Chloropyridine", app.ActiveDocument._export())


class TestAgentFullToolGuardsPromptSlimmingAndEvals(unittest.TestCase):
    def test_full_tool_smiles_and_cycle_guards_with_self_repair(self):
        # 1. draw: invalid SMILES in structures_above
        errs_draw = agent._find_tool_validation_errors(
            "draw",
            {
                "reaction_steps": [
                    {
                        "reactants": [{"name": "benzene", "smiles": "c1ccccc1"}],
                        "products": [{"name": "toluene", "smiles": "Cc1ccccc1"}],
                        "structures_above": [{"name": "UnknownCat1", "smiles": "C(C)(C"}],
                    }
                ]
            },
        )
        self.assertTrue(errs_draw)

        # 2. draw_catalytic_cycle: < 2 nodes, empty cycles, out-of-range bridge, duplicate IDs, bad SMILES
        self.assertTrue(agent._find_tool_validation_errors("draw_catalytic_cycle", {"nodes": [{"name": "A", "placeholder": True}]}))
        self.assertTrue(agent._find_tool_validation_errors("draw_catalytic_cycle", {"cycles": []}))
        self.assertTrue(
            agent._find_tool_validation_errors(
                "draw_catalytic_cycle",
                {
                    "cycles": [
                        {"id": "c1", "nodes": [{"name": "A", "placeholder": True}, {"name": "B", "placeholder": True}]},
                        {"id": "", "nodes": [{"name": "C", "placeholder": True}, {"name": "D", "placeholder": True}]},
                    ],
                    "bridges": [{"kind": "set", "from_cycle": 0, "to_cycle": 5, "from_edge": 9}],
                },
            )
        )
        self.assertTrue(
            agent._find_tool_validation_errors(
                "draw_catalytic_cycle",
                {
                    "nodes": [
                        {"name": "Pd(0)L2", "placeholder": True},
                        {"name": "Ph-Pd(II)(Br)L2", "placeholder": True},
                        {"name": "Ph-Pd(II)(Ph)L2", "placeholder": True},
                    ],
                    "off_cycle": [{"node_index": 0, "species": [{"name": "BadOff", "smiles": "C(C)(C"}]}],
                },
            )
        )

        # 3. draw_mechanism: regular invalid SMILES & TS partial-bond invalid SMILES
        self.assertTrue(
            agent._find_tool_validation_errors(
                "draw_mechanism",
                {"stages": [{"id": "s1", "kind": "species", "species": [{"name": "Bad", "smiles": "C(C)(C)(C)(C)C"}]}]},
            )
        )
        self.assertTrue(
            agent._find_tool_validation_errors(
                "draw_mechanism",
                {
                    "stages": [
                        {
                            "id": "ts1",
                            "kind": "ts",
                            "species": [{"name": "TS", "smiles": "[OH-:1].[CH3:2](("}],
                            "partial_bonds": [{"a_map": 1, "b_map": 2, "kind": "forming"}],
                        }
                    ]
                },
            )
        )

        # 4. edit_canvas: invalid new_smiles & target_smiles
        self.assertTrue(
            agent._find_tool_validation_errors(
                "edit_canvas",
                {"operations": [{"op": "replace_fragment", "new_smiles": "c1ccc(", "new_name": "Bad"}]},
            )
        )
        self.assertTrue(
            agent._find_tool_validation_errors(
                "edit_canvas",
                {"operations": [{"op": "replace_fragment", "target_smiles": "c1ccc(", "new_smiles": "CCO"}]},
            )
        )

        # 5. generate_scope: valid Markush tokens pass; malformed core_smiles & bad header_reaction fail
        self.assertEqual(
            agent._find_tool_validation_errors(
                "generate_scope",
                {
                    "core_smiles": "[FG]c1cc([R1])c([R2])c([R3])c1[X]",
                    "substituents": ["H", "Me"],
                    "header_reaction": {
                        "reactants": [{"name": "PhBr", "smiles": "Brc1ccccc1"}],
                        "products": [{"name": "PhMe", "smiles": "Cc1ccccc1"}],
                    },
                },
            ),
            [],
        )
        self.assertTrue(
            agent._find_tool_validation_errors(
                "generate_scope",
                {"core_smiles": "c1ccc([Ar])cc", "substituents": ["H", "Me"]},
            )
        )
        self.assertTrue(
            agent._find_tool_validation_errors(
                "generate_scope",
                {
                    "core_smiles": "c1ccc([R])cc1",
                    "substituents": ["H", "Me"],
                    "header_reaction": {"reactants": [{"name": "BadHdr", "smiles": "C(C)(C"}], "products": [{"name": "P", "smiles": "CC"}]},
                },
            )
        )

        # End-to-end 2-round self-repair in agent.plan for generate_scope
        seq = [
            {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "generate_scope",
                                "arguments": json.dumps({"core_smiles": "c1ccc([R])cc", "substituents": ["H", "Me"]}),
                            },
                        }],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "generate_scope",
                                "arguments": json.dumps({"core_smiles": "c1ccc([R])cc1", "substituents": ["H", "Me"]}),
                            },
                        }],
                    }
                }]
            },
        ]
        seen: list[list[dict]] = []
        res = agent.plan(
            "拓展底物表",
            api_key="",
            api_base="http://127.0.0.1:11434/v1",
            confidential=True,
            chat_fn=lambda msgs, k, m, tls: (seen.append(list(msgs)), seq.pop(0))[1],
        )
        self.assertEqual(len(seen), 2)
        self.assertIn("core_smiles", seen[1][-1]["content"])
        self.assertEqual(res["plan"]["action"], "generate_scope")

    def test_alias_normalization_across_all_upgraded_tools(self):
        self.assertEqual(
            agent.normalize_tool_args("format_style", {"journal": "Wiley", "target": "selection", "align_rows": False}),
            {"style": "Wiley", "scope": "selection", "align": False},
        )
        self.assertEqual(
            agent.normalize_tool_args("lint_chemistry", {"auto_fix": True, "checks": "valence, label", "tolerance": 2.5}),
            {"fix": True, "rules": ["valence", "label"], "close_tol": 2.5},
        )
        self.assertEqual(
            agent.normalize_tool_args("annotate_properties", {"properties": "formula, hrms", "ions": "[M+H]+, [M+Na]+", "write_canvas": False}),
            {"fields": ["formula", "hrms"], "adducts": ["[M+H]+", "[M+Na]+"], "annotate": False},
        )
        self.assertEqual(
            agent.normalize_tool_args("import_structures", {"file_path": "a.smi"}),
            {"path": "a.smi", "source": "file"},
        )
        self.assertEqual(
            agent.normalize_tool_args("export_structures", {"format": "smiles, xyz", "ff": "uff", "with_h": False}),
            {"formats": ["smiles", "xyz"], "force_field": "uff", "include_h": False},
        )
        norm_scope = agent.normalize_tool_args(
            "generate_scope",
            {"scaffold": "c1ccc([R])cc1", "groups": "H, Me, OMe", "cols": 3, "start_label": "5a"},
        )
        self.assertEqual(norm_scope["core_smiles"], "c1ccc([R])cc1")
        self.assertEqual(norm_scope["substituents"], ["H", "Me", "OMe"])
        self.assertEqual(norm_scope["columns"], 3)
        self.assertEqual(norm_scope["label_start"], "5a")

    def test_system_prompt_slimming_and_budget_redlines(self):
        baseline_len = 8841
        cur_len = len(agent.SYSTEM)
        reduction = (baseline_len - cur_len) / baseline_len
        self.assertLessEqual(cur_len, 6000)
        self.assertGreaterEqual(reduction, 0.30, f"reduction={reduction:.1%} < 30%")

        for needle in ("没有任何确认", "顺序", "教科书", "中文", "columns", "show_english=false", "reaction_steps", "过渡态", "中英混排"):
            self.assertIn(needle, agent.SYSTEM, needle)

        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.TOOLS), 15)
        full_chars = cur_len + len(json.dumps(agent._tools_openai(compact=False), ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(agent._tools_openai(compact=True), ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)

    def test_offline_routing_eval_harness_100_percent_pass(self):
        from evals.run_routing_eval import run_eval

        with OfflineSocketGuard() as guard:
            passed, total, failures = run_eval()
            self.assertEqual(guard.blocked_attempts, [])
        self.assertGreaterEqual(total, 24)
        self.assertEqual(failures, [], f"Routing eval failures: {failures}")
        self.assertEqual(passed, total)


if __name__ == "__main__":
    unittest.main()
