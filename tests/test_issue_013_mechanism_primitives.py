"""ISSUE-013 专项测试：机理出版级原语、基元步排版引擎与前置工程优化。"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.driver.port import NotAvailable
from chemchat.ir import (
    IRValidationError,
    MechAnnotationIR,
    MechArrowIR,
    MechanismIR,
    MechStageIR,
    PartialBondIR,
    mechanism_from_plan,
)
from chemchat.linter import lint_cdxml
from chemchat.mechanism import (
    MECH_TAG_NAME,
    MechAnnotationSpec,
    MechArrowSpec,
    MechanismScheme,
    MechStageSpec,
    plan_mechanism_layout,
)
from chemchat.memory import SessionMemory
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.richtext import FACE_PLAIN, mech_symbol_runs
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.ui.controller import PanelController
from fakecom import FakeApp
from helpers import FakeView, SyncThread, assert_valid_layout_cdxml, chain, make_fake_port


def _mech_unit(smiles: str, name: str = "", *, partial_bonds=None) -> Unit:
    dep = depict_mechanism_smiles(smiles, partial_bonds=partial_bonds, name=name)
    return Unit(dep.mol2d, smiles=smiles, source="test", query=name)


def _sn2_scheme() -> MechanismScheme:
    u1 = _mech_unit("[OH-:1].[CH3:2][Br:3]", "Reactants")
    u_ts = _mech_unit(
        "[OH-:1].[CH3:2][Br:3]",
        "TS",
        partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
    )
    u2 = _mech_unit("[CH3:2][OH:1].[Br-:3]", "Products")
    return MechanismScheme(
        stages=[
            MechStageSpec(
                id="s1",
                kind="species",
                units=[u1],
                label="Reactants",
                annotations=[
                    MechAnnotationSpec(symbol="delta_plus", atom_map=2),
                    MechAnnotationSpec(symbol="delta_minus", atom_map=3),
                ],
            ),
            MechStageSpec(
                id="ts1",
                kind="ts",
                units=[u_ts],
                label="TS-1",
                bracket_charge="-",
                annotations=[
                    MechAnnotationSpec(symbol="delta_minus", atom_map=1),
                    MechAnnotationSpec(symbol="delta_minus", atom_map=3),
                ],
            ),
            MechStageSpec(id="s2", kind="species", units=[u2], label="Products"),
        ],
        arrows=[
            MechArrowSpec(from_stage="s1", to_stage="ts1", reagents_above=["SN2"]),
            MechArrowSpec(from_stage="ts1", to_stage="s2"),
        ],
        layout="linear",
        title="SN2 Mechanism",
    )


class TestPreworkOptimizations(unittest.TestCase):
    def test_check_gate_helpers_pass_without_running_subtests(self):
        import sys

        scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import check_gate

        ok_docs, _ = check_gate.check_docs_untracked()
        ok_tools, msg_tools = check_gate.check_tools_limit(15)
        ok_compact, msg_compact = check_gate.check_compact_budget(15000)
        ok_handoff, _ = check_gate.check_handoff_lines()
        self.assertTrue(ok_docs)
        self.assertTrue(ok_tools, msg_tools)
        self.assertTrue(ok_compact, msg_compact)
        self.assertTrue(ok_handoff)
        self.assertEqual(check_gate.main(["--skip-tests"]), 0)

    def test_assert_valid_layout_cdxml_positive_and_negative(self):
        res = plan_mechanism_layout(_sn2_scheme(), style="ACS 1996")
        info = assert_valid_layout_cdxml(self, res.cdxml, style="RSC", expected_tags=(MECH_TAG_NAME,))
        self.assertGreaterEqual(info["bounds"].left, 36.0)

        # 负向校验：左边界违规 < 36pt
        bad_left = res.cdxml.replace('p="', 'p="-100 ', 1)
        bad_left = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            '<CDXML BondLength="14.40"><page id="1" BoundingBox="0 0 540 720">'
            '<fragment id="2"><n id="3" p="10.00 80.00"/><n id="4" p="24.40 80.00"/><b id="5" B="3" E="4" Order="1"/></fragment>'
            '</page></CDXML>'
        )
        with self.assertRaises(AssertionError):
            assert_valid_layout_cdxml(self, bad_left)

        # 负向校验：包含 NaN 坐标
        bad_nan = bad_left.replace('p="10.00 80.00"', 'p="nan 80.00"')
        with self.assertRaises(AssertionError):
            assert_valid_layout_cdxml(self, bad_nan)


class TestMechanismIRAndValidation(unittest.TestCase):
    def test_mechanism_ir_roundtrip_and_auto_chain(self):
        plan = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {"id": "r", "kind": "species", "species": [{"name": "CH3Br", "smiles": "[CH3:1][Br:2]"}]},
                    {
                        "id": "ts1",
                        "kind": "ts",
                        "species": [{"name": "SN2 TS", "smiles": "[OH-:3][CH3:1][Br:2]"}],
                        "partial_bonds": [[3, 1, "forming"], [1, 2, "breaking"]],
                        "annotations": [{"symbol": "δ-", "atom_map": 3}],
                    },
                ],
                "layout": "linear",
                "revision_of": "ir-2",
            },
        }
        ir = mechanism_from_plan(plan)
        self.assertIsNotNone(ir)
        self.assertEqual(len(ir.arrows), 1)
        self.assertEqual((ir.arrows[0].from_stage, ir.arrows[0].to_stage), ("r", "ts1"))
        self.assertEqual(ir.stages[1].partial_bonds[0].kind, "forming")
        self.assertEqual(ir.stages[1].annotations[0].symbol, "delta_minus")
        self.assertEqual(ir.revision_of, "ir-2")
        rebuilt = MechanismIR.from_dict(ir.to_dict())
        self.assertEqual(rebuilt.to_dict(), ir.to_dict())

    def test_mechanism_ir_validation_errors(self):
        with self.assertRaises(IRValidationError):
            MechanismIR.from_dict({"stages": []})
        with self.assertRaises(IRValidationError):
            MechStageIR.from_dict({"kind": "resonance", "species": [{"name": "A", "smiles": "CC"}]})
        with self.assertRaises(IRValidationError):
            PartialBondIR.from_any([1, 1, "forming"])
        with self.assertRaises(IRValidationError):
            MechAnnotationIR.from_any({"symbol": "bad_sym"})
        with self.assertRaises(IRValidationError):
            MechanismIR.from_dict({
                "stages": [{"id": "s1", "species": [{"name": "A", "smiles": "C"}]}],
                "arrows": [{"from_stage": "s1", "to_stage": "missing"}],
            })

    def test_normalize_tool_args_for_draw_mechanism(self):
        norm = agent.normalize_tool_args(
            "draw_mechanism",
            {
                "stages": json.dumps({
                    "id": "ts1",
                    "kind": "ts",
                    "species": {"name": "TS", "smiles": "[OH-:1][CH3:2][Br:3]"},
                    "partial_bonds": '{"a_map": 1, "b_map": 2, "kind": "forming"}',
                    "annotations": "delta_minus",
                }),
                "arrows": {"from_stage": "s1", "to_stage": "s2", "reagents_above": "base"},
                "revision_of": " #ir-4 ",
            },
        )
        self.assertIsInstance(norm["stages"], list)
        self.assertIsInstance(norm["stages"][0]["species"], list)
        self.assertIsInstance(norm["stages"][0]["partial_bonds"], list)
        self.assertIsInstance(norm["stages"][0]["annotations"], list)
        self.assertIsInstance(norm["arrows"], list)
        self.assertEqual(norm["arrows"][0]["reagents_above"], ["base"])
        self.assertEqual(norm["revision_of"], "ir-4")


class TestMechanismPrimitivesAndLayouts(unittest.TestCase):
    def test_ts_brackets_partial_bonds_charges_dipoles_and_radicals_reuse_richtext(self):
        # 1. 连接态五价 SN2 过渡态 + 自由基 + 偶极 + 形式电荷圆圈
        u_ts_conn = _mech_unit(
            "[OH-:1][CH3:2][Br:3]",
            "SN2 TS",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        u_rad = _mech_unit("[CH3]", "Methyl radical")
        u_cat = _mech_unit("C[CH2+]", "Ethyl cation")
        u_an = _mech_unit("[Br-]", "Bromide")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="ts1",
                    kind="ts",
                    units=[u_ts_conn],
                    label="TS-1",
                    bracket_charge="-",
                    annotations=[
                        MechAnnotationSpec(symbol="delta_plus", atom_map=2),
                        MechAnnotationSpec(symbol="delta_minus", atom_map=3),
                    ],
                ),
                MechStageSpec(id="rad", kind="species", units=[u_rad], label="Me•"),
                MechStageSpec(id="cat", kind="species", units=[u_cat], label="Et+"),
                MechStageSpec(id="an", kind="species", units=[u_an], label="Br-"),
            ],
            arrows=[
                MechArrowSpec(from_stage="ts1", to_stage="rad", arrow_type="dashed"),
                MechArrowSpec(from_stage="rad", to_stage="cat", reagents_above=["-e-"]),
                MechArrowSpec(from_stage="cat", to_stage="an"),
            ],
        )
        res = plan_mechanism_layout(scheme, style="ACS 1996")
        self.assertNotIn("BracketLipSize", res.cdxml)
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)

        groups = list(root.iter("group"))
        self.assertEqual(len(groups), 1)
        grp_bb = groups[0].get("BoundingBox")
        self.assertIsNotNone(grp_bb)
        bb_vals = [float(v) for v in grp_bb.split()[:4]]
        self.assertAlmostEqual(bb_vals[0], res.rect.left, delta=0.1)
        self.assertAlmostEqual(bb_vals[1], res.rect.top, delta=0.1)
        self.assertAlmostEqual(bb_vals[2], res.rect.right, delta=0.1)
        self.assertAlmostEqual(bb_vals[3], res.rect.bottom, delta=0.1)
        mech_ots = [ot for ot in root.iter("objecttag") if ot.get("Name") == MECH_TAG_NAME]
        self.assertTrue(mech_ots)
        self.assertTrue(all(ot.get("TagType") == "String" and ot.get("Visible") == "no" for ot in mech_ots))

        # 验证自适应方括号 <graphic GraphicType="Bracket" BracketType="SquarePair">
        brackets = [
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Bracket" and g.get("BracketType") == "SquarePair"
        ]
        self.assertEqual(len(brackets), 1)
        # 验证虚线部分键使用原生 <b Display="Dash"> + ChemChat_Mech="partial_bond:..."（节点标 IgnoreWarnings="yes" 零价态告警）
        ts_frag = next(
            f for f in root.iter("fragment")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_fragment" for ot in f.findall("objecttag"))
        )
        dash_bonds = [b for b in ts_frag.findall("b") if b.get("Display") == "Dash"]
        self.assertEqual(len(dash_bonds), 2)
        self.assertTrue(
            all(
                any(
                    ot.get("Name") == MECH_TAG_NAME and (ot.get("Value") or "").startswith("partial_bond:")
                    for ot in b.findall("objecttag")
                )
                for b in dash_bonds
            )
        )
        self.assertTrue(all(n.get("IgnoreWarnings") == "yes" for n in ts_frag.findall("n") if n.get("Element") in ("8", "35")))

        # 验证非原生符号复用 richtext.mech_symbol_runs() 且带 ChemChat_Mech 标签；自由基采用单一真源原生 Electron 符号（无重复 <t>•</t>）
        tagged_texts = {}
        rad_t_elems = []
        for t in root.iter("t"):
            for ot in t.findall("objecttag"):
                if ot.get("Name") == MECH_TAG_NAME:
                    runs = [(s.text or "", int(s.get("face") or "0")) for s in t.findall("s")]
                    tagged_texts.setdefault(ot.get("Value"), []).append(runs)
                    if ot.get("Value") == "radical":
                        rad_t_elems.append(t)

        self.assertIn("ts_mark", tagged_texts)
        self.assertEqual(tagged_texts["ts_mark"][0], mech_symbol_runs("ts", base_face=FACE_PLAIN))
        self.assertIn("delta:delta_plus", tagged_texts)
        self.assertEqual(tagged_texts["delta:delta_plus"][0], mech_symbol_runs("delta_plus"))
        self.assertIn("delta:delta_minus", tagged_texts)
        self.assertEqual(tagged_texts["delta:delta_minus"][0], mech_symbol_runs("delta_minus"))
        self.assertEqual(len(rad_t_elems), 0)

        # 默认 charge_style="superscript"：无 CirclePlus/CircleMinus 混排，自由基保留原生 Electron + Radical="Doublet"
        nodes_by_id = {n.get("id"): n for n in root.iter("n") if n.get("id")}
        sym_graphics = {}
        for g in root.iter("graphic"):
            if g.get("GraphicType") == "Symbol":
                stype = g.get("SymbolType")
                rep = g.find("represent")
                self.assertIsNotNone(rep)
                sym_graphics.setdefault(stype, []).append((g, rep))
        self.assertNotIn("CirclePlus", sym_graphics)
        self.assertNotIn("CircleMinus", sym_graphics)
        self.assertIn("Electron", sym_graphics)
        self.assertEqual(sym_graphics["Electron"][0][1].get("attribute"), "Radical")
        rad_nodes = [n for n in nodes_by_id.values() if n.get("Radical") == "Doublet"]
        self.assertEqual(len(rad_nodes), 1)

        # 显式指定 charge_style="circled" 时，单电荷离子统一使用原生 CirclePlus / CircleMinus
        res_circ = plan_mechanism_layout(scheme, style="ACS 1996", charge_style="circled")
        root_circ = ET.fromstring(extract_xml_header(res_circ.cdxml)[1])
        circ_nodes = {n.get("id"): n for n in root_circ.iter("n") if n.get("id")}
        circ_syms = {}
        for g in root_circ.iter("graphic"):
            if g.get("GraphicType") == "Symbol":
                rep = g.find("represent")
                self.assertIsNotNone(rep)
                circ_syms.setdefault(g.get("SymbolType"), []).append((g, rep))
        self.assertIn("CirclePlus", circ_syms)
        self.assertIn("CircleMinus", circ_syms)
        self.assertEqual(circ_syms["CirclePlus"][0][1].get("attribute"), "Charge")
        self.assertEqual(circ_nodes[circ_syms["CirclePlus"][0][1].get("object")].get("Charge"), "1")
        self.assertEqual(circ_syms["CircleMinus"][0][1].get("attribute"), "Charge")
        self.assertEqual(circ_nodes[circ_syms["CircleMinus"][0][1].get("object")].get("Charge"), "-1")

        # 验证中性物种/未绑定标注：circled 严格复用 mech_symbol_runs，superscript 降级裸上标禁止发射 ⊕
        u_neut = _mech_unit("C", "Methane")
        neut_scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="fb",
                    kind="species",
                    units=[u_neut],
                    annotations=[
                        MechAnnotationSpec(symbol="plus_circle", atom_map=0),
                        MechAnnotationSpec(symbol="radical", atom_map=0),
                    ],
                )
            ],
            charge_style="circled",
        )
        neut_root = ET.fromstring(extract_xml_header(plan_mechanism_layout(neut_scheme).cdxml)[1])
        neut_texts = {
            ot.get("Value"): [(s.text or "", int(s.get("face") or "0")) for s in t.findall("s")]
            for t in neut_root.iter("t")
            for ot in t.findall("objecttag")
            if ot.get("Name") == MECH_TAG_NAME
        }
        self.assertEqual(neut_texts["charge:plus_circle"], mech_symbol_runs("plus_circle"))
        self.assertEqual(neut_texts["radical"], mech_symbol_runs("radical"))
        neut_sup_root = ET.fromstring(
            extract_xml_header(
                plan_mechanism_layout(MechanismScheme(stages=neut_scheme.stages, charge_style="superscript")).cdxml
            )[1]
        )
        neut_sup_texts = {
            ot.get("Value"): [(s.text or "", int(s.get("face") or "0")) for s in t.findall("s")]
            for t in neut_sup_root.iter("t")
            for ot in t.findall("objecttag")
            if ot.get("Name") == MECH_TAG_NAME
        }
        self.assertEqual(neut_sup_texts["charge:plus_circle"], [("+", 64)])

        for style_name in ("ACS 1996", "RSC", "Wiley"):
            assert_valid_layout_cdxml(self, res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_diels_alder_cyclic_ts_and_resonance_hybrid(self):
        u_da = _mech_unit(
            "[CH2:1]=[CH:2][CH:3]=[CH2:4].[CH2:5]=[CH2:6]",
            "DA TS",
            partial_bonds=[(1, 5, "forming"), (4, 6, "forming")],
        )
        u_res1 = _mech_unit("CC(=O)[O-]", "")
        u_res2 = _mech_unit("CC([O-])=O", "")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="da", kind="ts", units=[u_da], label="Diels-Alder TS"),
                MechStageSpec(
                    id="res",
                    kind="resonance",
                    units=[u_res1, u_res2],
                    label="Carboxylate",
                    bracket_charge="-",
                ),
            ],
            arrows=[MechArrowSpec(from_stage="da", to_stage="res", reagents_above=["H2O"])],
        )
        res = plan_mechanism_layout(scheme, style="RSC")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        res_arrows = [
            ar for ar in root.iter("arrow")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "resonance_arrow" for ot in ar.findall("objecttag"))
        ]
        self.assertEqual(len(res_arrows), 1)
        self.assertEqual(res_arrows[0].get("ArrowheadTail"), "Full")
        brackets = [g for g in root.iter("graphic") if g.get("BracketType") == "SquarePair"]
        self.assertEqual(len(brackets), 2)
        for style_name in ("ACS 1996", "RSC", "Wiley"):
            assert_valid_layout_cdxml(self, res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_linear_wrapping_and_branched_mechanism_non_overlapping(self):
        # 1. 窄页宽线性折行
        linear_res = plan_mechanism_layout(_sn2_scheme(), page_w=320.0, style="ACS 1996")
        self.assertEqual(linear_res.layout_mode, "linear")
        assert_valid_layout_cdxml(self, linear_res.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

        # 2. 分支机理分叉排版（SN1/E1 竞争路径）
        u_sub = _mech_unit("CC(C)(C)Br", "t-BuBr")
        u_cat = _mech_unit("C[C+](C)C", "t-Bu+")
        u_sn1 = _mech_unit("CC(C)(C)O", "t-BuOH")
        u_e1 = _mech_unit("CC(=C)C", "Isobutene")
        branched_scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="s1", kind="species", units=[u_sub], label="t-BuBr"),
                MechStageSpec(id="s2", kind="species", units=[u_cat], label="INT-1"),
                MechStageSpec(id="s3", kind="species", units=[u_sn1], label="SN1 Product"),
                MechStageSpec(id="s4", kind="species", units=[u_e1], label="E1 Product"),
            ],
            arrows=[
                MechArrowSpec(from_stage="s1", to_stage="s2", conditions_below=["slow"]),
                MechArrowSpec(from_stage="s2", to_stage="s3", reagents_above=["H2O"], branch="upper"),
                MechArrowSpec(from_stage="s2", to_stage="s4", reagents_above=["-H+"], branch="lower"),
            ],
            layout="branched",
        )
        br_res = plan_mechanism_layout(branched_scheme, style="Wiley")
        self.assertEqual(br_res.layout_mode, "branched")
        # 校验上/下分支外框绝不重叠
        self.assertEqual(br_res.stage_boxes["s3"].overlap_area(br_res.stage_boxes["s4"]), 0.0)
        self.assertGreater(br_res.stage_boxes["s4"].top, br_res.stage_boxes["s3"].bottom)
        for style_name in ("ACS 1996", "RSC", "Wiley"):
            assert_valid_layout_cdxml(self, br_res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_mixed_canvas_linter_exempts_mech_ts_but_flags_broken_molecule(self):
        # 在同一画布内混合合法的 ChemChat_Mech 五价 TS 与未打标签的错误五价碳分子
        ts_res = plan_mechanism_layout(_sn2_scheme(), style="ACS 1996")
        _, body = extract_xml_header(ts_res.cdxml)
        root = ET.fromstring(body)
        page = root.find("page")
        broken_frag = ET.fromstring(
            '<fragment id="9001" BoundingBox="40.00 220.00 80.00 260.00">'
            '<n id="9002" p="60.00 240.00"/>'
            '<n id="9003" p="46.00 240.00"/><n id="9004" p="74.00 240.00"/>'
            '<n id="9005" p="60.00 226.00"/><n id="9006" p="60.00 254.00"/>'
            '<n id="9007" p="70.00 250.00"/>'
            '<b id="9010" B="9002" E="9003" Order="1"/>'
            '<b id="9011" B="9002" E="9004" Order="1"/>'
            '<b id="9012" B="9002" E="9005" Order="1"/>'
            '<b id="9013" B="9002" E="9006" Order="1"/>'
            '<b id="9014" B="9002" E="9007" Order="1"/>'
            '</fragment>'
        )
        page.append(broken_frag)
        mixed_xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            + ET.tostring(root, encoding="unicode")
        )
        rep = lint_cdxml(mixed_xml)
        valence_issues = [i for i in rep.issues if i.rule == "valence"]
        self.assertEqual(len(valence_issues), 1)
        self.assertEqual(valence_issues[0].code, "pentavalent_carbon")
        self.assertEqual(valence_issues[0].element_ids, ["9002"])

    def test_multispecies_annotation_routing_and_duplicate_charge_suppression(self):
        u_oh = _mech_unit("[OH-:1]", "OH-")
        u_ch3br = _mech_unit("[CH3:2][Br:3]", "CH3Br")
        u_meoh = _mech_unit("CO", "CH3OH")
        u_br = _mech_unit("[Br-]", "Br-")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[u_oh, u_ch3br],
                    annotations=[
                        MechAnnotationSpec(symbol="delta_plus", atom_map=2, species_index=0),
                        MechAnnotationSpec(symbol="delta_minus", atom_map=3, species_index=0),
                    ],
                ),
                MechStageSpec(
                    id="s2",
                    kind="species",
                    units=[u_meoh, u_br],
                    annotations=[
                        MechAnnotationSpec(symbol="minus_circle", atom_map=0, species_index=0),
                    ],
                ),
            ],
            arrows=[MechArrowSpec(from_stage="s1", to_stage="s2")],
        )
        res = plan_mechanism_layout(scheme, style="ACS 1996", charge_style="circled")
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        plus_xs = sorted(
            float(t.get("p").split()[0])
            for t in root.iter("t")
            if "".join(t.itertext()).strip() == "+" and t.get("p")
        )
        self.assertEqual(len(plus_xs), 2)
        s1_plus_x = plus_xs[0]

        deltas_s1 = []
        minus_circles = []
        for t in root.iter("t"):
            ots = [ot.get("Value") or "" for ot in t.findall("objecttag") if ot.get("Name") == MECH_TAG_NAME]
            if not ots or not t.get("p"):
                continue
            tx = float(t.get("p").split()[0])
            if any(v.startswith("delta:") for v in ots):
                deltas_s1.append(tx)
            if any(v == "charge:minus_circle" for v in ots):
                minus_circles.append(tx)
        for g in root.iter("graphic"):
            if g.get("GraphicType") == "Symbol" and g.get("SymbolType") == "CircleMinus":
                ots = [ot.get("Value") or "" for ot in g.findall("objecttag") if ot.get("Name") == MECH_TAG_NAME]
                if any(v == "charge:minus_circle" for v in ots) and g.get("BoundingBox"):
                    minus_circles.append(float(g.get("BoundingBox").split()[0]))

        # δ+ 和 δ- 必须精确落到 "+" 右侧的 CH3Br 上，且与 "+" 保持充足水平留白（>= 6pt）
        self.assertEqual(len(deltas_s1), 2)
        self.assertTrue(all(x > s1_plus_x + 6.0 for x in deltas_s1), (deltas_s1, s1_plus_x))
        # OH- 的原生 CircleMinus 也在 "+" 左侧且不挤占 "+"
        self.assertLess(minus_circles[0], s1_plus_x - 6.0)
        # Stage 1 (OH-) + Stage 2 (Br-) 各有 1 个 ⊖，CH3OH 不得出现重复 ⊖
        self.assertEqual(len(minus_circles), 2, minus_circles)
        assert_valid_layout_cdxml(self, res.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

    def test_linear_row_wrap_places_incoming_arrow_on_wrapped_row(self):
        u1a = _mech_unit("[OH-:1]", "HO-")
        u1b = _mech_unit("[CH3:2][Br:3]", "CH3Br")
        u_ts = _mech_unit(
            "[OH-:1].[CH3:2][Br:3]",
            "TS",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        u2a = _mech_unit("CO", "CH3OH")
        u2b = _mech_unit("[Br-]", "Br-")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="s1", kind="species", units=[u1a, u1b], label="1", sublabel="OH- + CH3Br"),
                MechStageSpec(id="ts1", kind="ts", units=[u_ts], label="TS-1", bracket_charge="-"),
                MechStageSpec(id="s2", kind="species", units=[u2a, u2b], label="2", sublabel="CH3OH + Br-"),
            ],
            arrows=[
                MechArrowSpec(
                    from_stage="s1",
                    to_stage="ts1",
                    reagents_above=["backside attack"],
                    conditions_below=["H2O, SN2, concerted"],
                ),
                MechArrowSpec(
                    from_stage="ts1",
                    to_stage="s2",
                    reagents_above=["Br- leaves"],
                    conditions_below=["inversion of configuration"],
                ),
            ],
            layout="linear",
        )
        res = plan_mechanism_layout(scheme, page_w=540.0, style="ACS 1996")
        self.assertGreater(res.stage_boxes["s2"].top, res.stage_boxes["ts1"].bottom)
        self.assertLessEqual(res.rect.right, 540.0)
        _, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        page = root.find("page")
        self.assertEqual(page.get("WidthPages"), "1")
        arrows = list(root.iter("arrow"))
        self.assertEqual(len(arrows), 2)
        ar2_head = [float(x) for x in arrows[1].get("Head3D").split()[:2]]
        ar2_tail = [float(x) for x in arrows[1].get("Tail3D").split()[:2]]
        # 第二支箭头应位于折行第 2 行，与第 3 阶段分子中轴齐平并指向其左侧
        last_frag_ys = [
            float(n.get("p").split()[1])
            for n in list(root.iter("fragment"))[-1].findall("n")
            if n.get("p")
        ]
        s2_struct_cy = sum(last_frag_ys) / len(last_frag_ys)
        self.assertAlmostEqual(ar2_head[1], s2_struct_cy, delta=1.5)
        self.assertAlmostEqual(ar2_tail[1], s2_struct_cy, delta=1.5)
        self.assertLess(ar2_head[0], res.stage_boxes["s2"].left)
        assert_valid_layout_cdxml(self, res.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

    def test_style_apply_and_linter_survive_value_stripped_objecttags(self):
        u_ts = _mech_unit(
            "[OH-:1][CH3:2][Br:3]",
            "SN2 TS",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        u_res1 = _mech_unit("CC(=O)[O-]", "")
        u_res2 = _mech_unit("CC([O-])=O", "")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="ts1", kind="ts", units=[u_ts], label="TS-1", bracket_charge="-"),
                MechStageSpec(id="res", kind="resonance", units=[u_res1, u_res2], label="Carboxylate", bracket_charge="-"),
            ],
            arrows=[MechArrowSpec(from_stage="ts1", to_stage="res")],
        )
        res = plan_mechanism_layout(scheme, style="ACS 1996")
        hdr, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)
        for ot in root.iter("objecttag"):
            if ot.get("Name") == MECH_TAG_NAME:
                ot.attrib.pop("Value", None)

        stripped_xml = hdr + ET.tostring(root, encoding="unicode")
        # 1. style_apply 两轮应用于 RSC 应保持幂等且方括号完整
        r1 = apply_style_to_cdxml(stripped_xml, "RSC")
        r2 = apply_style_to_cdxml(r1.cdxml, "RSC")
        g1 = list(ET.fromstring(extract_xml_header(r1.cdxml)[1]).iter("graphic"))
        g2 = list(ET.fromstring(extract_xml_header(r2.cdxml)[1]).iter("graphic"))
        brackets1 = [g.get("BoundingBox") for g in g1 if g.get("GraphicType") == "Bracket"]
        self.assertEqual(len(brackets1), 2)
        self.assertEqual(len(g1), len(g2))
        self.assertEqual([g.get("BoundingBox") for g in g1], [g.get("BoundingBox") for g in g2])

        # 2. linter 对去掉 Value 的 TS 机理依然零误报，但仍能捕获同画布无标签五价碳
        self.assertEqual(lint_cdxml(r2.cdxml).issues, [])
        root2 = ET.fromstring(extract_xml_header(r2.cdxml)[1])
        root2.find("page").append(
            ET.fromstring(
                '<fragment id="9501" BoundingBox="40.00 240.00 80.00 280.00">'
                '<n id="9502" p="60.00 260.00"/>'
                '<n id="9503" p="46.00 260.00"/><n id="9504" p="74.00 260.00"/>'
                '<n id="9505" p="60.00 246.00"/><n id="9506" p="60.00 274.00"/>'
                '<n id="9507" p="70.00 270.00"/>'
                '<b id="9510" B="9502" E="9503" Order="1"/><b id="9511" B="9502" E="9504" Order="1"/>'
                '<b id="9512" B="9502" E="9505" Order="1"/><b id="9513" B="9502" E="9506" Order="1"/>'
                '<b id="9514" B="9502" E="9507" Order="1"/>'
                '</fragment>'
            )
        )
        rep = lint_cdxml(hdr + ET.tostring(root2, encoding="unicode"))
        v_issues = [i for i in rep.issues if i.rule == "valence"]
        self.assertEqual(len(v_issues), 1)
        self.assertEqual(v_issues[0].element_ids, ["9502"])

    def test_strip_xml_header_escapes_non_ascii_to_numeric_entities(self):
        from chemchat.driver.payload import strip_xml_header

        u_rad = _mech_unit("[CH3]", "CH3•")
        u_res1 = _mech_unit("CC(=O)[O-]", "")
        u_res2 = _mech_unit("CC([O-])=O", "")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="r", kind="species", units=[u_rad], label="CH3•", sublabel="甲基自由基"),
                MechStageSpec(id="res", kind="resonance", units=[u_res1, u_res2], label="CH3COO⁻ ↔ CH3C(O⁻)=O"),
            ],
            arrows=[MechArrowSpec(from_stage="r", to_stage="res", reagents_above=["δ+ / −1"])],
        )
        raw_xml = plan_mechanism_layout(scheme, style="ACS 1996").cdxml
        com_xml = strip_xml_header(raw_xml)
        self.assertTrue(com_xml.isascii())
        self.assertIn("&#8226;", com_xml)
        self.assertIn("&#8596;", com_xml)
        roundtrip_text = "".join(ET.fromstring(com_xml).itertext())
        self.assertIn("•", roundtrip_text)
        self.assertIn("↔", roundtrip_text)
        self.assertIn("甲基自由基", roundtrip_text)

    def test_mechanism_checker_passes_atom_mapped_charged_and_radical_species(self):
        from chemchat.driver.session import mechanism_checker
        from chemchat.mechanism import mechanism_drawn_units

        # 1. SN2 含 atom_map 物种 + 离子 + TS
        u1a = _mech_unit("[OH-:1]", "OH-")
        u1b = _mech_unit("[CH3:2][Br:3]", "CH3Br")
        u_ts = _mech_unit("[OH-:1].[CH3:2][Br:3]", "TS", partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")])
        u2a = _mech_unit("[CH3:2][OH:1]", "CH3OH")
        u2b = _mech_unit("[Br-:3]", "Br-")
        sn2 = MechanismScheme(
            stages=[
                MechStageSpec(id="s1", kind="species", units=[u1a, u1b]),
                MechStageSpec(id="ts1", kind="ts", units=[u_ts], bracket_charge="-"),
                MechStageSpec(id="s2", kind="species", units=[u2a, u2b]),
            ],
            arrows=[MechArrowSpec("s1", "ts1"), MechArrowSpec("ts1", "s2")],
        )
        sn2_xml = plan_mechanism_layout(sn2, style="RSC").cdxml
        sn2_checks = mechanism_checker(mechanism_drawn_units(sn2), sn2_xml, 0)
        self.assertEqual([c["status"] for c in sn2_checks], ["ok"] * 5, sn2_checks)

        # 2. CH3• + 乙酸根共振对
        u_rad = _mech_unit("[CH3]", "Methyl radical")
        u_r1 = _mech_unit("CC(=O)[O-]", "Acetate 1")
        u_r2 = _mech_unit("CC([O-])=O", "Acetate 2")
        rad_res = MechanismScheme(
            stages=[
                MechStageSpec(id="rad", kind="species", units=[u_rad]),
                MechStageSpec(id="res", kind="resonance", units=[u_r1, u_r2], bracket_charge="-"),
            ],
            arrows=[MechArrowSpec("rad", "res")],
        )
        rr_xml = plan_mechanism_layout(rad_res, style="RSC").cdxml
        rr_checks = mechanism_checker(mechanism_drawn_units(rad_res), rr_xml, 0)
        self.assertEqual([c["status"] for c in rr_checks], ["ok"] * 3, rr_checks)

    def test_native_symbol_does_not_overlap_multichar_atom_label(self):
        from chemchat.mechanism import _atom_label_box, _boxes_overlap
        from chemchat.labels import compute_labels
        from chemchat.model import Rect

        u_ox = _mech_unit("CC(C)(C)[OH2+]", "t-BuOH2+")
        u_oh = _mech_unit("[OH-]", "HO-")
        res = plan_mechanism_layout(
            MechanismScheme(
                stages=[MechStageSpec(id="s1", kind="species", units=[u_ox, u_oh])],
            ),
            style="ACS 1996",
            charge_style="circled",
        )
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        nodes_by_id = {n.get("id"): n for n in root.iter("n") if n.get("id")}
        for unit_obj, sym_type, has_nbr_flag in ((u_ox, "CirclePlus", True), (u_oh, "CircleMinus", False)):
            g_sym = next(
                g for g in root.iter("graphic")
                if g.get("GraphicType") == "Symbol" and g.get("SymbolType") == sym_type
                and nodes_by_id[g.find("represent").get("object")].get("Element") == "8"
            )
            ox, oy = [float(v) for v in g_sym.get("BoundingBox").split()[:2]]
            o_node = nodes_by_id[g_sym.find("represent").get("object")]
            ax, ay = [float(v) for v in o_node.get("p").split()[:2]]
            labels = compute_labels(unit_obj.mol, 10.0)
            o_idx = next(i for i, a in enumerate(unit_obj.mol.atoms) if a.z == 8)
            lbl_box = _atom_label_box(ax, ay, unit_obj.mol.atoms[o_idx], has_nbr_flag, labels.get(o_idx), 10.0, native_labels=True, charge_style="circled")
            self.assertIsNotNone(lbl_box)
            self.assertFalse(_boxes_overlap(Rect(ox - 3.4, oy - 3.4, ox + 3.4, oy + 3.4), lbl_box, pad=1.5), (sym_type, ox, oy, lbl_box))

    def test_isolated_oh_with_delta_and_circle_minus_no_label_overlap(self):
        import math
        from chemchat.labels import compute_labels
        from chemchat.mechanism import _atom_label_box, _boxes_overlap, _symbol_box
        from chemchat.model import Rect
        from chemchat.tidy import text_width

        u_oh = _mech_unit("[OH-:1]", "OH-")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[u_oh],
                    annotations=[MechAnnotationSpec(symbol="delta_minus", atom_map=1)],
                    show_formal_charges=True,
                )
            ]
        )
        res = plan_mechanism_layout(scheme, style="ACS 1996", native_labels=True, charge_style="circled")
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        nodes_by_id = {n.get("id"): n for n in root.iter("n") if n.get("id")}
        oh_node = next(n for n in root.iter("n") if n.get("Element") == "8")
        ax, ay = [float(v) for v in oh_node.get("p").split()[:2]]

        cm_g = next(
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Symbol"
            and g.get("SymbolType") == "CircleMinus"
            and nodes_by_id[g.find("represent").get("object")].get("Element") == "8"
        )
        ox, oy = [float(v) for v in cm_g.get("BoundingBox").split()[:2]]

        # Batch H: 孤立正式离子（HO-）严禁附加冗余 δ− 偏电荷标注，仅保留清晰的 CircleMinus 形式电荷
        delta_ts = [
            t for t in root.iter("t")
            if any(
                ot.get("Name") == MECH_TAG_NAME and (ot.get("Value") or "").startswith("delta:")
                for ot in t.findall("objecttag")
            )
        ]
        self.assertEqual(delta_ts, [])

        labels = compute_labels(u_oh.mol, 10.0)
        lbl_box = _atom_label_box(ax, ay, u_oh.mol.atoms[0], False, labels.get(0), 10.0, native_labels=True)
        self.assertIsNotNone(lbl_box)
        self.assertGreaterEqual(lbl_box.width, text_width("OH", 10.0), lbl_box)
        self.assertGreaterEqual(lbl_box.right, ax + 11.2, lbl_box)

        # ChemDraw 23.1.1 实测对孤立 [OH-] 渲染为左对齐 "OH"（相对原子中心约 [-3.9..+11.2, -4.7..+4.0]）
        oh_actual = Rect(ax - 3.9, ay - 4.7, ax + 11.2, ay + 4.0)
        dx_gap = max(oh_actual.left - ox, 0.0, ox - oh_actual.right)
        dy_gap = max(oh_actual.top - oy, 0.0, oy - oh_actual.bottom)
        center_clearance = math.hypot(dx_gap, dy_gap)
        self.assertGreaterEqual(center_clearance, 2.5, (ox, oy, oh_actual, center_clearance))
        self.assertGreaterEqual(ox - oh_actual.right, 3.0, (ox, oh_actual))
        self.assertGreaterEqual(oh_actual.top - oy, 3.0, (oy, oh_actual))
        self.assertFalse(_boxes_overlap(Rect(ox - 2.7, oy - 2.7, ox + 2.7, oy + 2.7), oh_actual, pad=2.5))
        assert_valid_layout_cdxml(self, res.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

    def test_isolated_carbon_radical_explicit_label_tight_electron_and_selfcheck(self):
        import math
        from chemchat.driver.session import mechanism_checker
        from chemchat.mechanism import _boxes_overlap, _dist_to_rect, mechanism_drawn_units
        from chemchat.model import Rect

        u_rad = _mech_unit("[CH3]", "Methyl radical")
        scheme = MechanismScheme(stages=[MechStageSpec(id="rad", kind="species", units=[u_rad])])
        res = plan_mechanism_layout(scheme, style="ACS 1996", native_labels=True, charge_style="circled")
        hdr, body = extract_xml_header(res.cdxml)
        root = ET.fromstring(body)

        c_node = next(n for n in root.iter("n") if n.get("Element") == "6")
        self.assertEqual(c_node.get("NumHydrogens"), "3")
        self.assertEqual(c_node.get("Radical"), "Doublet")
        self.assertEqual(c_node.get("IgnoreWarnings"), "yes")

        t_el = c_node.find("t")
        self.assertIsNotNone(t_el)
        self.assertEqual(t_el.get("LabelJustification"), "Left")
        self.assertEqual(t_el.get("LabelAlignment"), "Left")
        self.assertEqual("".join(t_el.itertext()), "CH3")
        self.assertTrue(any(s.get("face") == "96" and s.text == "CH3" for s in t_el.findall("s")))
        self.assertTrue(
            any(ot.get("Name") == MECH_TAG_NAME and (ot.get("Value") or "").startswith("radical_atom:") for ot in c_node.findall("objecttag"))
        )

        # 单一真源原生自由基点：无重复独立 <t>•</t>，仅发射原生 <graphic SymbolType="Electron">
        rad_ts = [
            t for t in root.iter("t")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "radical" for ot in t.findall("objecttag"))
        ]
        self.assertEqual(rad_ts, [])

        ax, ay = [float(v) for v in c_node.get("p").split()[:2]]
        el_g = next(
            g for g in root.iter("graphic")
            if g.get("GraphicType") == "Symbol" and g.get("SymbolType") == "Electron"
        )
        el_rep = el_g.find("represent")
        self.assertIsNotNone(el_rep)
        self.assertEqual(el_rep.get("attribute"), "Radical")
        self.assertEqual(el_rep.get("object"), c_node.get("id"))
        ex, ey = [float(v) for v in el_g.get("BoundingBox").split()[:2]]
        self.assertGreater(ex, ax + 13.0, (ax, ay, ex, ey))
        self.assertLess(ey, ay - 3.5, (ax, ay, ex, ey))
        ch3_actual = Rect(ax - 3.9, ay - 4.7, ax + 15.0, ay + 4.5)
        self.assertLessEqual(_dist_to_rect(ex, ey, ch3_actual), 7.0, (ax, ay, ex, ey, ch3_actual))
        self.assertFalse(_boxes_overlap(Rect(ex - 1.8, ey - 1.8, ex + 1.8, ey + 1.8), ch3_actual, pad=0.5))

        units = mechanism_drawn_units(scheme)
        checks = mechanism_checker(units, res.cdxml, 0)
        self.assertEqual([c["status"] for c in checks], ["ok"], checks)

        # 模拟导出 XML 剥离 <n Radical=...> 后依靠 radical_atom 标签仍能自检通过
        c_node.attrib.pop("Radical", None)
        fallback_xml = hdr + ET.tostring(root, encoding="unicode")
        self.assertEqual([c["status"] for c in mechanism_checker(units, fallback_xml, 0)], ["ok"])
        assert_valid_layout_cdxml(self, res.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

        for smi, exp_txt, exp_sym in (("[CH3+]", "CH3", "Plus"), ("[CH3-]", "CH3", "Minus"), ("C", "CH4", None)):
            u_iso = _mech_unit(smi, smi)
            sc_iso = MechanismScheme(stages=[MechStageSpec(id="s1", kind="species", units=[u_iso])])
            iso_xml = plan_mechanism_layout(sc_iso, style="ACS 1996", native_labels=True).cdxml
            iso_root = ET.fromstring(extract_xml_header(iso_xml)[1])
            n_iso = next(iso_root.iter("n"))
            self.assertEqual(n_iso.get("Element"), "6")
            self.assertIsNotNone(n_iso.find("t"))
            self.assertEqual("".join(n_iso.find("t").itertext()), exp_txt)
            if exp_sym is not None:
                syms = [g.get("SymbolType") for g in iso_root.iter("graphic") if g.get("GraphicType") == "Symbol"]
                self.assertIn(exp_sym, syms)
            self.assertEqual([c["status"] for c in mechanism_checker([u_iso], iso_xml, 0)], ["ok"])

    def test_ts_explicit_oh_label_and_br_circle_minus_association_distance(self):
        import math
        from chemchat.mechanism import _boxes_overlap
        from chemchat.model import Rect

        u_ts = _mech_unit(
            "[OH-:1].[CH3:2][Br:3]",
            "TS",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        res_ts = plan_mechanism_layout(
            MechanismScheme(stages=[MechStageSpec(id="ts1", kind="ts", units=[u_ts], bracket_charge="-")]),
            style="ACS 1996",
            native_labels=True,
        )
        root_ts = ET.fromstring(extract_xml_header(res_ts.cdxml)[1])
        o_node = next(n for n in root_ts.iter("n") if n.get("Element") == "8")
        c_node = next(n for n in root_ts.iter("n") if (n.get("Element") or "6") == "6")
        br_node = next(n for n in root_ts.iter("n") if n.get("Element") == "35")
        h_nodes = [n for n in root_ts.iter("n") if n.get("Element") == "1"]
        self.assertEqual(o_node.get("NumHydrogens"), "1")
        self.assertEqual(o_node.get("IgnoreWarnings"), "yes")
        self.assertIsNone(o_node.get("Charge"))
        self.assertIsNone(br_node.get("Charge"))
        o_t = o_node.find("t")
        self.assertIsNotNone(o_t)
        # ChemDraw 23.1.1 在 LabelAlignment="Right" 下将正向 "OH" 反序渲染为 "HO"（键连至 O）
        self.assertEqual("".join(o_t.itertext()), "OH")
        self.assertEqual(o_t.get("LabelAlignment"), "Right")
        self.assertTrue(any(s.get("face") == "96" and s.text == "OH" for s in o_t.findall("s")))
        # W2.2 SN2 三角双锥过渡态：中心碳展开为 3 个显式 H（上实键 + 左下实楔 + 右下虚楔），中心碳去 H 居中
        self.assertEqual(len(h_nodes), 3)
        self.assertEqual(c_node.get("IgnoreWarnings"), "yes")
        ts_cm = [
            g for g in root_ts.iter("graphic")
            if g.get("GraphicType") == "Symbol" and g.get("SymbolType") in ("CircleMinus", "CirclePlus")
        ]
        self.assertEqual(ts_cm, [])

        u_br = _mech_unit("[Br-]", "Br-")
        res_br = plan_mechanism_layout(
            MechanismScheme(stages=[MechStageSpec(id="br", kind="species", units=[u_br])]),
            style="ACS 1996",
            native_labels=True,
            charge_style="circled",
        )
        root_br = ET.fromstring(extract_xml_header(res_br.cdxml)[1])
        br_node = next(n for n in root_br.iter("n") if n.get("Element") == "35")
        br_cm = next(
            g for g in root_br.iter("graphic")
            if g.get("GraphicType") == "Symbol" and g.get("SymbolType") == "CircleMinus"
        )
        bax, bay = [float(v) for v in br_node.get("p").split()[:2]]
        bgx, bgy = [float(v) for v in br_cm.get("BoundingBox").split()[:2]]
        self.assertLessEqual(math.hypot(bgx - bax, bgy - bay), 14.5, (bax, bay, bgx, bgy))
        br_actual = Rect(bax - 3.4, bay - 4.5, bax + 6.7, bay + 4.0)
        self.assertFalse(_boxes_overlap(Rect(bgx - 2.7, bgy - 2.7, bgx + 2.7, bgy + 2.7), br_actual, pad=1.5))

    def test_branched_continuation_stays_horizontal_on_same_lane(self):
        u_sub = _mech_unit("CC(C)(C)Br", "t-BuBr")
        u_ts1 = _mech_unit("[C+:1](C)(C)C.[Br-:2]", "TS-1", partial_bonds=[(1, 2, "breaking")])
        u_int1 = _mech_unit("C[C+](C)C", "t-Bu+")
        u_int2 = _mech_unit("CC(C)(C)[OH2+]", "t-BuOH2+")
        u_p1 = _mech_unit("CC(C)(C)O", "t-BuOH")
        u_p2 = _mech_unit("CC(=C)C", "Isobutene")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="s1", kind="species", units=[u_sub], label="S1"),
                MechStageSpec(id="ts1", kind="ts", units=[u_ts1], label="TS-1"),
                MechStageSpec(id="int1", kind="species", units=[u_int1], label="INT-1"),
                MechStageSpec(id="int2", kind="species", units=[u_int2], label="INT-2"),
                MechStageSpec(id="p1", kind="species", units=[u_p1], label="P1"),
                MechStageSpec(id="p2", kind="species", units=[u_p2], label="P2"),
            ],
            arrows=[
                MechArrowSpec(from_stage="s1", to_stage="ts1", reagents_above=["H2O/EtOH"], conditions_below=["50 °C"]),
                MechArrowSpec(from_stage="ts1", to_stage="int1"),
                MechArrowSpec(from_stage="int1", to_stage="int2", reagents_above=["H2O"], conditions_below=["50 °C"], branch="upper"),
                MechArrowSpec(from_stage="int2", to_stage="p1", reagents_above=["−H+"], conditions_below=["H2O, 50 °C"], branch="upper"),
                MechArrowSpec(from_stage="int1", to_stage="p2", reagents_above=["H2O"], conditions_below=["−H+, E1"], branch="lower"),
            ],
            layout="branched",
        )
        res = plan_mechanism_layout(scheme, style="ACS 1996")
        self.assertEqual(res.layout_mode, "branched")
        from chemchat.mechanism import _assign_columns, _assign_lanes
        col_m = _assign_columns(scheme.stages, scheme.arrows)
        lane_m = _assign_lanes(scheme.stages, scheme.arrows, col_m)
        self.assertEqual(lane_m["int2"], -1.0)
        self.assertEqual(lane_m["p1"], -1.0)
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        int2_cx = res.stage_boxes["int2"].cx
        p1_cx = res.stage_boxes["p1"].cx
        horiz_cont_arrows = [
            ar for ar in root.iter("arrow")
            if float(ar.get("Tail3D").split()[0]) > int2_cx and float(ar.get("Head3D").split()[0]) < p1_cx
            and abs(float(ar.get("Head3D").split()[1]) - float(ar.get("Tail3D").split()[1])) <= 0.5
        ]
        self.assertEqual(len(horiz_cont_arrows), 1)
        frags = list(root.iter("fragment"))
        int2_box = res.stage_boxes["int2"]
        p1_box = res.stage_boxes["p1"]

        def _closest_frag(box):
            return min(
                frags,
                key=lambda f: (
                    (sum(float(n.get("p").split()[0]) for n in f.findall("n")) / len(f.findall("n")) - box.cx) ** 2
                    + (sum(float(n.get("p").split()[1]) for n in f.findall("n")) / len(f.findall("n")) - box.cy) ** 2
                ),
            )

        int2_frag = _closest_frag(int2_box)
        p1_frag = _closest_frag(p1_box)
        int2_y_vals = [float(n.get("p").split()[1]) for n in int2_frag.findall("n")]
        p1_y_vals = [float(n.get("p").split()[1]) for n in p1_frag.findall("n")]
        self.assertAlmostEqual((min(int2_y_vals) + max(int2_y_vals)) / 2.0, (min(p1_y_vals) + max(p1_y_vals)) / 2.0, delta=0.5)
        assert_valid_layout_cdxml(self, res.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

    def test_diagonal_branch_arrow_condition_text_zero_intersection_with_shaft(self):
        from chemchat.labels import seg_hits
        from chemchat.tidy import text_width

        u_int1 = _mech_unit("C[C+](C)C", "t-Bu+")
        u_int2 = _mech_unit("CC(C)(C)[OH2+]", "t-BuOH2+")
        u_p1 = _mech_unit("CC(C)(C)O", "t-BuOH")
        u_p2 = _mech_unit("CC(=C)C", "Isobutene")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="int1", kind="species", units=[u_int1], label="INT-1"),
                MechStageSpec(id="int2", kind="species", units=[u_int2], label="INT-2"),
                MechStageSpec(id="p1", kind="species", units=[u_p1], label="P1"),
                MechStageSpec(id="p2", kind="species", units=[u_p2], label="P2"),
            ],
            arrows=[
                MechArrowSpec(from_stage="int1", to_stage="int2", reagents_above=["H2O"], conditions_below=["H2O, 50 °C"], branch="upper"),
                MechArrowSpec(from_stage="int2", to_stage="p1", reagents_above=["−H+"], conditions_below=["H2O, 50 °C"], branch="upper"),
                MechArrowSpec(from_stage="int1", to_stage="p2", reagents_above=["H2O"], conditions_below=["−H+, E1"], branch="lower"),
            ],
            layout="branched",
        )
        for style_name in ("ACS 1996", "RSC", "Wiley"):
            res = plan_mechanism_layout(scheme, style=style_name)
            root = ET.fromstring(extract_xml_header(res.cdxml)[1])
            diag_arrows = []
            for ar in root.iter("arrow"):
                tx, ty = [float(v) for v in ar.get("Tail3D").split()[:2]]
                hx, hy = [float(v) for v in ar.get("Head3D").split()[:2]]
                if abs(hy - ty) > 2.0:
                    diag_arrows.append((tx, ty, hx, hy))
            self.assertEqual(len(diag_arrows), 2)

            cond_texts = []
            stage_labels = {"INT-1", "INT-2", "P1", "P2"}
            for t in root.iter("t"):
                if any(ot.get("Name") == MECH_TAG_NAME for ot in t.findall("objecttag")):
                    continue
                txt = "".join(t.itertext()).strip()
                if not txt or txt in stage_labels:
                    continue
                px, py = [float(v) for v in t.get("p").split()[:2]]
                cfs = max(float(s.get("size") or 9.0) for s in t.findall("s"))
                lw = text_width(txt, cfs)
                just = (t.get("Justification") or "Center").strip()
                if just == "Right":
                    rect = (px - lw, px, py - cfs, py + 2.0)
                elif just == "Left":
                    rect = (px, px + lw, py - cfs, py + 2.0)
                else:
                    rect = (px - lw / 2.0, px + lw / 2.0, py - cfs, py + 2.0)
                cond_texts.append((txt, px, py, just, rect))

            self.assertGreaterEqual(len(cond_texts), 4)
            for tx, ty, hx, hy in diag_arrows:
                for txt, _, _, just, (x0, x1, y0, y1) in cond_texts:
                    padded = (x0 - 1.5, x1 + 1.5, y0 - 1.5, y1 + 1.5)
                    self.assertFalse(
                        seg_hits((tx, ty), (hx, hy), padded),
                        f"{style_name}: diagonal arrow {(tx, ty)}->{(hx, hy)} hits '{txt}' ({just}) rect={padded}",
                    )
            assert_valid_layout_cdxml(self, res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_untitled_methyl_radical_arrow_clearance_from_ch3_right_edge(self):
        u_rad = _mech_unit("[CH3]", "CH3")
        u_r1 = _mech_unit("CC(=O)[O-]", "Acetate 1")
        u_r2 = _mech_unit("CC([O-])=O", "Acetate 2")
        scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="rad", kind="species", units=[u_rad], label="", sublabel=""),
                MechStageSpec(id="res", kind="resonance", units=[u_r1, u_r2], bracket_charge="-"),
            ],
            arrows=[MechArrowSpec(from_stage="rad", to_stage="res")],
        )
        for style_name in ("ACS 1996", "RSC"):
            res = plan_mechanism_layout(scheme, style=style_name, native_labels=True)
            root = ET.fromstring(extract_xml_header(res.cdxml)[1])
            rad_frag = next(
                f for f in root.iter("fragment")
                if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "radical_fragment" for ot in f.findall("objecttag"))
            )
            c_node = rad_frag.find("n")
            ax = float(c_node.get("p").split()[0])
            ch3_right_actual = ax + 15.0
            rxn_arrow = next(
                ar for ar in root.iter("arrow")
                if not any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "resonance_arrow" for ot in ar.findall("objecttag"))
            )
            tail_x = float(rxn_arrow.get("Tail3D").split()[0])
            self.assertGreaterEqual(tail_x - ch3_right_actual, 8.0, (style_name, ax, ch3_right_actual, tail_x))
            assert_valid_layout_cdxml(self, res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_ts_zero_valence_partial_bond_bare_tbu_cation_and_4coord_ts_delta_clearance(self):
        import math
        from chemchat.driver.session import mechanism_checker
        from chemchat.labels import seg_hits
        from chemchat.mechanism import mechanism_drawn_units
        from chemchat.tidy import text_width

        # 1. TS 虚线部分键使用原生 <b Display="Dash"> + ChemChat_Mech="partial_bond:..."，selfcheck 与 linter 均通过
        u_sn2_ts = _mech_unit(
            "[OH-:1].[CH3:2][Br:3]",
            "SN2 TS",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        sn2_sc = MechanismScheme(stages=[MechStageSpec(id="ts1", kind="ts", units=[u_sn2_ts], bracket_charge="-")])
        sn2_xml = plan_mechanism_layout(sn2_sc, style="ACS 1996", native_labels=True).cdxml
        sn2_root = ET.fromstring(extract_xml_header(sn2_xml)[1])
        sn2_frag = next(f for f in sn2_root.iter("fragment"))
        dash_bonds = [
            b for b in sn2_frag.findall("b")
            if b.get("Display") == "Dash"
            and any(ot.get("Name") == MECH_TAG_NAME and (ot.get("Value") or "").startswith("partial_bond:") for ot in b.findall("objecttag"))
        ]
        self.assertEqual(len(dash_bonds), 2)
        self.assertEqual([c["status"] for c in mechanism_checker(mechanism_drawn_units(sn2_sc), sn2_xml, 0)], ["ok"])
        assert_valid_layout_cdxml(self, sn2_xml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

        # 2. 裸 t-Bu+ 碳正离子不返回虚拟 C 标签框：默认使用原生无圈 Plus，显式 circled 使用 CirclePlus，均紧密贴合碳中心 (<= 10.0pt)
        u_tbu_cat = _mech_unit("C[C+](C)C", "t-Bu+")
        cat_sc = MechanismScheme(stages=[MechStageSpec(id="cat", kind="species", units=[u_tbu_cat])])
        for cs_mode, exp_stype in (("superscript", "Plus"), ("circled", "CirclePlus")):
            cat_xml = plan_mechanism_layout(cat_sc, style="ACS 1996", native_labels=True, charge_style=cs_mode).cdxml
            cat_root = ET.fromstring(extract_xml_header(cat_xml)[1])
            cat_c = next(n for n in cat_root.iter("n") if n.get("Charge") == "1")
            self.assertIsNone(cat_c.find("t"))
            cat_cp = next(
                g for g in cat_root.iter("graphic")
                if g.get("GraphicType") == "Symbol" and g.get("SymbolType") == exp_stype
            )
            self.assertEqual(cat_cp.find("represent").get("object"), cat_c.get("id"))
            cx, cy = [float(v) for v in cat_c.get("p").split()[:2]]
            gx, gy = [float(v) for v in cat_cp.get("BoundingBox").split()[:2]]
            self.assertLessEqual(math.hypot(gx - cx, gy - cy), 10.0, (cs_mode, cx, cy, gx, gy))

        # 3. 4 配位 t-Bu---Br TS 中心碳的 δ+ 沿空隙中分线摆放，不压任何邻键（单 δ+ 与 ⊕+δ+ 双场景）
        u_tbu_ts = _mech_unit(
            "[C+:1](C)(C)C.[Br-:2]",
            "t-BuBr TS",
            partial_bonds=[(1, 2, "breaking")],
        )
        for show_chg in (False, True):
            ts_sc = MechanismScheme(
                stages=[
                    MechStageSpec(
                        id="ts1",
                        kind="ts",
                        units=[u_tbu_ts],
                        show_formal_charges=show_chg,
                        annotations=[
                            MechAnnotationSpec(symbol="delta_plus", atom_map=1),
                            MechAnnotationSpec(symbol="delta_minus", atom_map=2),
                        ],
                    )
                ]
            )
            ts_xml = plan_mechanism_layout(ts_sc, style="ACS 1996", native_labels=True).cdxml
            ts_root = ET.fromstring(extract_xml_header(ts_xml)[1])
            ts_frag = next(f for f in ts_root.iter("fragment"))
            nodes_by_id = {n.get("id"): n for n in ts_frag.findall("n") if n.get("id")}
            cov_bonds = [b for b in ts_frag.findall("b") if b.get("Display") != "Dash"]
            partial_bs = [b for b in ts_frag.findall("b") if b.get("Display") == "Dash"]
            self.assertEqual(len(cov_bonds), 3)
            self.assertEqual(len(partial_bs), 1)
            self.assertTrue(all(n.get("Charge") is None and n.get("Radical") is None for n in nodes_by_id.values()))
            self.assertEqual(
                [g for g in ts_root.iter("graphic") if g.get("GraphicType") == "Symbol"],
                [],
            )
            deg = {nid: 0 for nid in nodes_by_id}
            nbr_ids = {nid: [] for nid in nodes_by_id}
            for b in cov_bonds:
                ba, be = b.get("B"), b.get("E")
                if ba in deg and be in deg:
                    deg[ba] += 1
                    deg[be] += 1
                    nbr_ids[ba].append(be)
                    nbr_ids[be].append(ba)
            center_id = max(deg, key=lambda nid: deg[nid])
            self.assertEqual(deg[center_id], 3)
            br_id = next(nid for nid, n in nodes_by_id.items() if n.get("Element") == "35")
            all_4_nbrs = nbr_ids[center_id] + [br_id]
            tcx, tcy = [float(v) for v in nodes_by_id[center_id].get("p").split()[:2]]
            delta_p = next(
                t for t in ts_root.iter("t")
                if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "delta:delta_plus" for ot in t.findall("objecttag"))
            )
            dx, dy = [float(v) for v in delta_p.get("p").split()[:2]]
            d_ang = math.degrees(math.atan2(dy - tcy, dx - tcx))
            dw = text_width("δ+", 9.0)
            d_rect = (dx - dw / 2.0, dx + dw / 2.0, dy - 9.0, dy + 2.0)
            for nbid in all_4_nbrs:
                nbx, nby = [float(v) for v in nodes_by_id[nbid].get("p").split()[:2]]
                b_ang = math.degrees(math.atan2(nby - tcy, nbx - tcx))
                diff = abs((d_ang - b_ang + 180.0) % 360.0 - 180.0)
                self.assertGreaterEqual(diff, 28.0, (show_chg, d_ang, b_ang, diff))
                self.assertFalse(seg_hits((tcx, tcy), (nbx, nby), d_rect), (show_chg, (tcx, tcy), (nbx, nby), d_rect))
            assert_valid_layout_cdxml(self, ts_xml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))


class TestMechanismEndToEndAndCompatibility(unittest.TestCase):
    def _make_mech_plan(self, *, title: str = "SN2"):
        return {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {
                        "id": "s1",
                        "kind": "species",
                        "label": "Substrates",
                        "species": [
                            {"name": "hydroxide", "smiles": "[OH-:1]"},
                            {"name": "bromomethane", "smiles": "[CH3:2][Br:3]"},
                        ],
                    },
                    {
                        "id": "ts1",
                        "kind": "ts",
                        "label": "TS-1",
                        "bracket_charge": "-",
                        "species": [{"name": "SN2 TS", "smiles": "[OH-:1][CH3:2][Br:3]"}],
                        "partial_bonds": [
                            {"a_map": 1, "b_map": 2, "kind": "forming"},
                            {"a_map": 2, "b_map": 3, "kind": "breaking"},
                        ],
                    },
                    {
                        "id": "s2",
                        "kind": "species",
                        "label": "Methanol",
                        "species": [{"name": "methanol", "smiles": "CO"}],
                    },
                ],
                "arrows": [
                    {"from_stage": "s1", "to_stage": "ts1", "reagents_above": ["SN2"]},
                    {"from_stage": "ts1", "to_stage": "s2", "conditions_below": ["25 °C"]},
                ],
                "title": title,
            },
            "notes": "SN2 baseline",
        }

    def test_runner_live_filemode_revision_and_controller_undo_redo(self):
        # 1. 离线 file-mode 降级
        with tempfile.TemporaryDirectory() as td:
            def _no_port():
                raise NotAvailable("no chemdraw")

            runner_file = Runner(
                {"out_dir": td, "confidential_mode": True},
                port_factory=_no_port,
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": self._make_mech_plan()},
            )
            res_f = runner_file.run("画 SN2 机理", "")
            self.assertTrue(res_f.ok)
            self.assertEqual(res_f.mode, "file")
            self.assertTrue(Path(res_f.file).exists())
            file_xml = Path(res_f.file).read_text(encoding="utf-8")
            self.assertIn(MECH_TAG_NAME, file_xml)
            self.assertIn("ChemChat_Entity", file_xml)
            assert_valid_layout_cdxml(self, file_xml, style="RSC", expected_tags=(MECH_TAG_NAME,))

        # 2. Live FakeApp + 旁观者分子 + revision_of 原地替换 + PanelController Undo/Redo 原子回滚
        from chemchat.driver.payload import unit_cdxml
        from chemchat.placement import pack_grid

        bystander_u = Unit(chain(4, "Bystander"), smiles="CCCC")
        bystander_xml = unit_cdxml(pack_grid([bystander_u.mol], 1, page_w=540, page_h=720).placed[0])
        app = FakeApp(preload_cdxml=bystander_xml)
        self.assertEqual(len(app.docs[0].groups), 1)

        plans = [self._make_mech_plan(title="SN2 v1")]
        revised_plan = self._make_mech_plan(title="SN2 v2")
        revised_plan["revision_of"] = "ir-1"
        revised_plan["draw_mechanism"]["arrows"][1]["conditions_below"] = ["80 °C"]
        plans.append(revised_plan)

        with tempfile.TemporaryDirectory() as td:
            view = FakeView()
            ctrl = PanelController(
                view,
                cfg={
                    "out_dir": td,
                    "api_key": "",
                    "api_base": "http://127.0.0.1:11434/v1",
                    "model": "qwen2.5:7b",
                    "confidential_mode": True,
                },
                runner_factory=lambda cfg, on_event=None: Runner(
                    cfg,
                    emit=on_event,
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw2: {"text": "", "plan": plans.pop(0)},
                ),
                thread_factory=SyncThread,
                save_cfg=lambda c: None,
            )
            ver0 = ctrl.memory.current_version
            ctrl.submit("画 SN2 反应机理")
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 1)
            ver1 = ctrl.memory.current_version
            self.assertGreater(ver1, ver0)
            snap1 = ctrl.memory.get_active_snapshot("mechanism")
            self.assertIsNotNone(snap1)
            self.assertEqual(snap1.uid, "ir-1")

            def _plain_text(xml_str: str) -> str:
                return "".join(ET.fromstring(extract_xml_header(xml_str)[1]).itertext())

            exported1 = app.docs[0]._export()
            plain1 = _plain_text(exported1)
            self.assertIn("Bystander", plain1)
            self.assertIn("SN2 v1", plain1)
            self.assertIn(">+<", exported1)
            assert_valid_layout_cdxml(self, exported1, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

            # 第二轮：基于 ir-1 原地替换机理块
            ctrl.submit("把第二步温度改成 80 °C")
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 2)
            ver2 = ctrl.memory.current_version
            exported2 = app.docs[0]._export()
            plain2 = _plain_text(exported2)
            self.assertIn("Bystander", plain2)
            self.assertIn("SN2 v2", plain2)
            self.assertNotIn("SN2 v1", plain2)
            self.assertIn("80 °C", plain2)

            # Undo 1 步 → 回到 SN2 v1 + ver1
            ctrl.undo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver1)
            plain_u1 = _plain_text(app.docs[0]._export())
            self.assertIn("SN2 v1", plain_u1)
            self.assertNotIn("SN2 v2", plain_u1)

            # Redo 1 步 → 恢复 SN2 v2 + ver2
            ctrl.redo(1)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver2)
            self.assertIn("SN2 v2", _plain_text(app.docs[0]._export()))

            # 再 Undo 2 步 → 回到初始仅含 Bystander 画布与 ver0
            ctrl.undo(2)
            ctrl.pump()
            self.assertEqual(ctrl.memory.current_version, ver0)
            plain0 = _plain_text(app.docs[0]._export())
            self.assertIn("Bystander", plain0)
            self.assertNotIn("SN2 v1", plain0)

    def test_local_compact_protocol_and_confidential_mode_e2e(self):
        app = FakeApp()
        seen_payloads: list[dict] = []

        def fake_chat(messages, api_key, model, tools=None):
            seen_payloads.append({
                "system": messages[0]["content"],
                "compact_tools": agent._tools_openai(tools, compact=True),
            })
            return {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "draw_mechanism",
                                "arguments": json.dumps(self._make_mech_plan()["draw_mechanism"], ensure_ascii=False),
                            },
                        }],
                    }
                }]
            }

        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {
                    "out_dir": td,
                    "api_base": "http://127.0.0.1:11434/v1",
                    "model": "qwen2.5:7b",
                    "confidential_mode": True,
                },
                port_factory=lambda: make_fake_port(app),
                chat_fn=fake_chat,
            )
            res = runner.run("画 SN2 过渡态机理", "")
            self.assertTrue(res.ok, res.summary)
            self.assertEqual(len(seen_payloads), 1)
            self.assertIn("draw_mechanism", seen_payloads[0]["system"])
            compact_chars = len(seen_payloads[0]["system"]) + len(
                json.dumps(seen_payloads[0]["compact_tools"], ensure_ascii=False)
            )
            self.assertLess(compact_chars, 15000)

    def test_runner_merges_split_ts_species_and_preserves_partial_bonds_and_annotations(self):
        app = FakeApp()
        split_ts_plan = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {
                        "id": "s1",
                        "kind": "species",
                        "label": "Reactants",
                        "species": [
                            {"name": "hydroxide", "smiles": "[OH-:1]"},
                            {"name": "bromomethane", "smiles": "[CH3:2][Br:3]"},
                        ],
                        "annotations": [
                            {"symbol": "delta_minus", "atom_map": 1, "species_index": 0},
                            {"symbol": "delta_plus", "atom_map": 2, "species_index": 1},
                            {"symbol": "delta_minus", "atom_map": 3, "species_index": 1},
                        ],
                    },
                    {
                        "id": "ts1",
                        "kind": "ts",
                        "label": "TS",
                        "bracket_charge": "-",
                        "species": [
                            {"name": "hydroxide", "smiles": "[OH-:1]"},
                            {"name": "bromomethane", "smiles": "[CH3:2][Br:3]"},
                        ],
                        "partial_bonds": [[1, 2, "forming"], [2, 3, "breaking"]],
                        "annotations": [
                            {"symbol": "delta_minus", "atom_map": 1, "species_index": 0},
                            {"symbol": "delta_plus", "atom_map": 2, "species_index": 1},
                            {"symbol": "delta_minus", "atom_map": 3, "species_index": 1},
                        ],
                    },
                    {
                        "id": "s2",
                        "kind": "species",
                        "label": "Products",
                        "species": [
                            {"name": "methanol", "smiles": "[CH3:2][OH:1]"},
                            {"name": "bromide", "smiles": "[Br-:3]"},
                        ],
                    },
                ],
                "arrows": [
                    {"from_stage": "s1", "to_stage": "ts1", "reagents_above": ["backside attack"]},
                    {"from_stage": "ts1", "to_stage": "s2", "reagents_above": ["C-Br cleavage"]},
                ],
                "layout": "linear",
            },
            "notes": "SN2 split TS test",
        }
        mem = SessionMemory()
        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {"out_dir": td, "confidential_mode": True},
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": split_ts_plan},
                session_memory=mem,
            )
            res = runner.run("画 SN2 机理", "")
            self.assertTrue(res.ok, res.summary)
            self.assertEqual(res.checked, 5)
            self.assertEqual(res.checks_ok, 5)

        exported = app.docs[0]._export()
        root = ET.fromstring(extract_xml_header(exported)[1])
        ts_frags = [
            f for f in root.iter("fragment")
            if any(
                ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_fragment"
                for ot in f.findall("objecttag")
            )
        ]
        self.assertEqual(len(ts_frags), 1)
        # W2.2 SN2 三角双锥 TS：6 个原子 (HO + C + Br + 3 显式 H) + 2 条原生 <b Display="Dash"> + 3 条赤道 C-H 键
        self.assertEqual(len(ts_frags[0].findall("n")), 6)
        dash_bonds = [
            b for b in ts_frags[0].findall("b")
            if b.get("Display") == "Dash"
            and any(ot.get("Name") == MECH_TAG_NAME and (ot.get("Value") or "").startswith("partial_bond:") for ot in b.findall("objecttag"))
        ]
        self.assertEqual(len(dash_bonds), 2)

        delta_tags = [
            ot for t in root.iter("t")
            for ot in t.findall("objecttag")
            if ot.get("Name") == MECH_TAG_NAME and (ot.get("Value") or "").startswith("delta:")
        ]
        # s1 孤立正式离子 OH- 剥离冗余 δ−（保留 CH3Br 上 2 个 δ+/δ−）+ ts1 内 3 个 δ−/δ+/δ− = 5
        self.assertEqual(len(delta_tags), 5)

        snap = mem.get_active_snapshot("mechanism")
        self.assertIsNotNone(snap)
        ts_stage = snap.ir_dict["stages"][1]
        self.assertEqual(len(ts_stage["species"]), 1)
        self.assertTrue(all(pb.get("species_index", 0) == 0 for pb in ts_stage["partial_bonds"]))
        self.assertTrue(all(an.get("species_index", 0) == 0 for an in ts_stage["annotations"]))
        assert_valid_layout_cdxml(self, exported, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

    def test_replace_ir_block_remaps_represent_and_scales_mismatched_bond_length(self):
        import math
        from chemchat.memory import replace_ir_block_in_cdxml, tag_cdxml_entities
        from chemchat.style_apply import element_bbox, parse_floats

        u_bystander = Unit(chain(4, "Bystander"), smiles="CCCC")
        from chemchat.driver.payload import unit_cdxml
        from chemchat.placement import pack_grid

        bystander_xml = unit_cdxml(pack_grid([u_bystander.mol], 1, page_w=540, page_h=720).placed[0])
        app = FakeApp(preload_cdxml=bystander_xml)

        init_plan = self._make_mech_plan(title="SN2 v1")
        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {"out_dir": td, "confidential_mode": True, "style": "ACS 1996"},
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": init_plan},
            )
            r1 = runner.run("画 SN2", "")
            self.assertTrue(r1.ok)

        doc_cdxml = app.docs[0]._export()
        doc_root_orig = ET.fromstring(extract_xml_header(doc_cdxml)[1])
        self.assertAlmostEqual(float(doc_root_orig.get("BondLength")), 14.4, delta=0.05)

        def _wiley_unit(smi: str, nm: str, *, partial_bonds=None) -> Unit:
            dep = depict_mechanism_smiles(smi, partial_bonds=partial_bonds, name=nm, bond_length=17.0)
            return Unit(dep.mol2d, smiles=smi, source="test", query=nm)

        u_rad = _wiley_unit("[CH3]", "Methyl radical")
        u_cat = _wiley_unit("C[C+](C)C", "t-Bu+")
        u_br = _wiley_unit("[Br-]", "Br-")
        u_ts = _wiley_unit("[OH-:1].[CH3:2][Br:3]", "TS", partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")])
        wiley_scheme = MechanismScheme(
            stages=[
                MechStageSpec(id="s1", kind="species", units=[u_rad, u_cat, u_br], label="Rad + Cat + Br"),
                MechStageSpec(id="ts1", kind="ts", units=[u_ts], label="TS-1", bracket_charge="-"),
            ],
            arrows=[MechArrowSpec(from_stage="s1", to_stage="ts1")],
        )
        wiley_block = tag_cdxml_entities(
            plan_mechanism_layout(wiley_scheme, style="Wiley", native_labels=True).cdxml,
            ir_uid="ir-1",
            kind="mechanism",
        )
        wiley_root = ET.fromstring(extract_xml_header(wiley_block)[1])
        self.assertAlmostEqual(float(wiley_root.get("BondLength")), 17.0, delta=0.05)
        def _dash_bond_lens(el: ET.Element) -> list[float]:
            pos = {n.get("id"): parse_floats(n.get("p"), 2) for n in el.iter("n") if n.get("id")}
            lens = []
            for b in el.iter("b"):
                if b.get("Display") != "Dash":
                    continue
                pa, pb = pos.get(b.get("B") or ""), pos.get(b.get("E") or "")
                if pa and pb:
                    lens.append(math.hypot(pb[0] - pa[0], pb[1] - pa[1]))
            return lens

        wiley_dash_lens = _dash_bond_lens(wiley_root)
        self.assertEqual(len(wiley_dash_lens), 2)

        rep = replace_ir_block_in_cdxml(doc_cdxml, wiley_block, target_ir_uid="ir-1")
        self.assertTrue(rep.replaced)
        out_root = ET.fromstring(extract_xml_header(rep.cdxml)[1])
        out_page = out_root.find("page")
        top_groups = [c for c in out_page if c.tag == "group"]
        self.assertEqual(len(top_groups), 2)

        def _cov_bond_lens(el: ET.Element) -> list[float]:
            pos = {n.get("id"): parse_floats(n.get("p"), 2) for n in el.iter("n") if n.get("id")}
            lens = []
            for b in el.iter("b"):
                if b.get("Display") == "Dash":
                    continue
                pa, pb = pos.get(b.get("B") or ""), pos.get(b.get("E") or "")
                if pa and pb:
                    lens.append(math.hypot(pb[0] - pa[0], pb[1] - pa[1]))
            return lens

        bystander_grp, replaced_grp = top_groups[0], top_groups[1]
        for bl in _cov_bond_lens(bystander_grp):
            self.assertAlmostEqual(bl, 14.4, delta=0.1)
        rep_lens = _cov_bond_lens(replaced_grp)
        self.assertTrue(rep_lens)
        for bl in rep_lens:
            self.assertAlmostEqual(bl, 14.4, delta=0.25)

        rep_dash_lens = _dash_bond_lens(replaced_grp)
        self.assertEqual(len(rep_dash_lens), 2)
        for pre_l, post_l in zip(wiley_dash_lens, rep_dash_lens):
            self.assertAlmostEqual(post_l / pre_l, 14.4 / 17.0, delta=0.05)

        # 字号保持不变（未随坐标 0.8x 缩小）
        for s in replaced_grp.iter("s"):
            sz = float(s.get("size") or "10")
            self.assertGreaterEqual(sz, 9.0)

        # 所有 <represent object="..."/> 必须指向替换后同一 fragment 内的真实 <n id="..."/>
        node_ids_in_grp = {n.get("id") for n in replaced_grp.iter("n") if n.get("id")}
        reps_in_grp = list(replaced_grp.iter("represent"))
        self.assertGreaterEqual(len(reps_in_grp), 2)
        for frag in replaced_grp.iter("fragment"):
            f_nodes = {n.get("id") for n in frag.findall("n") if n.get("id")}
            for r_el in frag.iter("represent"):
                self.assertIn(r_el.get("object"), f_nodes)
        self.assertTrue(all(r_el.get("object") in node_ids_in_grp for r_el in reps_in_grp))
        self.assertIsNotNone(element_bbox(replaced_grp))

    def test_runner_auto_splits_dot_separated_species_stage_with_plus_and_annotations(self):
        # 1. 单条 dot 分隔反应物/产物物种应自动拆分为多 Unit 并绘制 "+" 号及正确路由 δ+/δ-
        app = FakeApp()
        dot_plan = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {
                        "id": "s1",
                        "kind": "species",
                        "label": "Reactants",
                        "species": [{"name": "OH- + CH3Br", "smiles": "[OH-:1].[CH3:2][Br:3]"}],
                        "annotations": [
                            {"symbol": "delta_minus", "atom_map": 1, "species_index": 0},
                            {"symbol": "delta_plus", "atom_map": 2, "species_index": 0},
                            {"symbol": "delta_minus", "atom_map": 3, "species_index": 0},
                        ],
                    },
                    {
                        "id": "ts1",
                        "kind": "ts",
                        "label": "TS-1",
                        "bracket_charge": "-",
                        "species": [{"name": "SN2 TS", "smiles": "[OH-:1].[CH3:2][Br:3]"}],
                        "partial_bonds": [[1, 2, "forming"], [2, 3, "breaking"]],
                    },
                    {
                        "id": "s2",
                        "kind": "species",
                        "label": "Products",
                        "species": [{"name": "CH3OH + Br-", "smiles": "[CH3:2][OH:1].[Br-:3]"}],
                    },
                ],
                "arrows": [
                    {"from_stage": "s1", "to_stage": "ts1"},
                    {"from_stage": "ts1", "to_stage": "s2"},
                ],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {"out_dir": td, "confidential_mode": True},
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": dot_plan},
            )
            res = runner.run("画 SN2 机理", "")
            self.assertTrue(res.ok, res.summary)
            self.assertEqual(res.checked, 5)
            self.assertEqual(res.checks_ok, 5)

        exported = app.docs[0]._export()
        root = ET.fromstring(extract_xml_header(exported)[1])
        self.assertEqual(len(list(root.iter("fragment"))), 5)
        plus_texts = [t for t in root.iter("t") if "".join(t.itertext()).strip() == "+"]
        self.assertEqual(len(plus_texts), 2)
        delta_tags = [
            ot for t in root.iter("t")
            for ot in t.findall("objecttag")
            if ot.get("Name") == MECH_TAG_NAME and (ot.get("Value") or "").startswith("delta:")
        ]
        # s1 孤立正式离子 OH- 剥离冗余 δ−（保留 CH3Br 上 2 个 δ+/δ−）+ ts1 自动补齐 SN2 三点 δ−/δ+/δ− = 5
        self.assertEqual(len(delta_tags), 5)
        assert_valid_layout_cdxml(self, exported, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

        # 2. 防误拆守卫：无机盐 [Na+].[OH-] 与有机盐离子对 CC(=O)[O-].[Na+] 不得被拆出 "+" 号
        for salt_name, salt_smi in (("NaOH", "[Na+].[OH-]"), ("NaOAc", "CC(=O)[O-].[Na+]")):
            app_s = FakeApp()
            salt_plan = {
                "action": "draw_mechanism",
                "draw_mechanism": {
                    "stages": [
                        {
                            "id": "s1",
                            "kind": "species",
                            "label": salt_name,
                            "species": [{"name": salt_name, "smiles": salt_smi}],
                        }
                    ]
                },
            }
            with tempfile.TemporaryDirectory() as td:
                runner_s = Runner(
                    {"out_dir": td, "confidential_mode": True},
                    port_factory=lambda: make_fake_port(app_s),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": salt_plan},
                )
                rs = runner_s.run(f"画 {salt_name}", "")
                self.assertTrue(rs.ok, rs.summary)
            s_root = ET.fromstring(extract_xml_header(app_s.docs[0]._export())[1])
            self.assertEqual(len(list(s_root.iter("fragment"))), 1)
            self.assertEqual([t for t in s_root.iter("t") if "".join(t.itertext()).strip() == "+"], [])

    def test_resonance_runner_aligns_skeleton_and_differentiates_contributors(self):
        import math
        from chemchat.driver.session import mechanism_checker
        from chemchat.mechanism import mechanism_drawn_units

        def _carbonyl_centered_sig(frag: ET.Element):
            nodes = {n.get("id"): n for n in frag.findall("n") if n.get("id")}
            deg = {nid: 0 for nid in nodes}
            for b in frag.findall("b"):
                ba, be = b.get("B"), b.get("E")
                if ba in deg and be in deg:
                    deg[ba] += 1
                    deg[be] += 1
            center_id = max(deg, key=lambda nid: deg[nid])
            cx, cy = [float(v) for v in nodes[center_id].get("p").split()[:2]]
            rel_pts = sorted(
                (
                    round(float(n.get("p").split()[0]) - cx, 2),
                    round(float(n.get("p").split()[1]) - cy, 2),
                )
                for n in frag.findall("n")
            )
            dbl_ox = None
            for b in frag.findall("b"):
                if b.get("Order") == "2":
                    for end_id in (b.get("B"), b.get("E")):
                        if nodes[end_id].get("Element") == "8":
                            px, py = [float(v) for v in nodes[end_id].get("p").split()[:2]]
                            dbl_ox = (px - cx, py - cy)
            chg_ox = None
            for n in frag.findall("n"):
                if n.get("Element") == "8" and n.get("Charge") == "-1":
                    px, py = [float(v) for v in n.get("p").split()[:2]]
                    chg_ox = (px - cx, py - cy)
            return rel_pts, dbl_ox, chg_ox

        for smis in (["CC(=O)[O-]", "CC([O-])=O"], ["CC(=O)[O-]", "O=C(C)[O-]"]):
            app = FakeApp()
            plan = {
                "action": "draw_mechanism",
                "draw_mechanism": {
                    "stages": [
                        {
                            "id": "res1",
                            "kind": "resonance",
                            "label": "Acetate",
                            "bracket_charge": "-",
                            "species": [
                                {"name": "acetate", "smiles": smis[0]},
                                {"name": "乙酸根", "smiles": smis[1]},
                            ],
                        }
                    ],
                },
            }
            with tempfile.TemporaryDirectory() as td:
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plan},
                )
                res = runner.run("画乙酸根共振结构", "")
                self.assertTrue(res.ok, res.summary)
                self.assertEqual(res.checked, 2)
                self.assertEqual(res.checks_ok, 2)

            exported = app.docs[0]._export()
            root = ET.fromstring(extract_xml_header(exported)[1])
            frags = list(root.iter("fragment"))
            self.assertEqual(len(frags), 2)
            pts1, dbl1, chg1 = _carbonyl_centered_sig(frags[0])
            pts2, dbl2, chg2 = _carbonyl_centered_sig(frags[1])
            self.assertEqual(len(pts1), len(pts2))
            for p1, p2 in zip(pts1, pts2):
                self.assertLessEqual(math.hypot(p1[0] - p2[0], p1[1] - p2[1]), 0.15, (pts1, pts2))
            self.assertIsNotNone(dbl1)
            self.assertIsNotNone(dbl2)
            self.assertIsNotNone(chg1)
            self.assertIsNotNone(chg2)
            self.assertGreater(math.hypot(dbl1[0] - dbl2[0], dbl1[1] - dbl2[1]), 5.0, (dbl1, dbl2))
            self.assertGreater(math.hypot(chg1[0] - chg2[0], chg1[1] - chg2[1]), 5.0, (chg1, chg2))

        # 覆盖硝基、碳酸根（三贡献式）与烯丙基等对称离域体系
        for smis in (
            ["C[N+](=O)[O-]", "O=[N+]([O-])C"],
            ["[O-]C(=O)[O-]", "O=C([O-])[O-]", "[O-]C([O-])=O"],
            ["C=C[CH2+]", "C=C[CH2+]"],
        ):
            units = [_mech_unit(s, "") for s in smis]
            sc = MechanismScheme(stages=[MechStageSpec(id="r", kind="resonance", units=units)])
            xml = plan_mechanism_layout(sc, style="ACS 1996").cdxml
            self.assertEqual([c["status"] for c in mechanism_checker(mechanism_drawn_units(sc), xml, 0)], ["ok"] * len(smis))
            r_root = ET.fromstring(extract_xml_header(xml)[1])
            f_sigs = []
            for frag in r_root.iter("fragment"):
                ns = {n.get("id"): n for n in frag.findall("n")}
                cx = sum(float(n.get("p").split()[0]) for n in frag.findall("n")) / len(ns)
                cy = sum(float(n.get("p").split()[1]) for n in frag.findall("n")) / len(ns)
                dbs = tuple(sorted(
                    tuple(sorted((
                        (round(float(ns[b.get("B")].get("p").split()[0]) - cx, 1),
                         round(float(ns[b.get("B")].get("p").split()[1]) - cy, 1)),
                        (round(float(ns[b.get("E")].get("p").split()[0]) - cx, 1),
                         round(float(ns[b.get("E")].get("p").split()[1]) - cy, 1)),
                    )))
                    for b in frag.findall("b") if b.get("Order") == "2"
                ))
                chgs = tuple(sorted(
                    (
                        round(float(n.get("p").split()[0]) - cx, 1),
                        round(float(n.get("p").split()[1]) - cy, 1),
                        n.get("Charge") or "",
                    )
                    for n in frag.findall("n") if n.get("Charge")
                ))
                f_sigs.append((dbs, chgs))
            self.assertEqual(len(set(f_sigs)), len(smis), (smis, f_sigs))

    def test_single_carbon_molecules_render_explicit_ch3_labels_and_pass_selfcheck(self):
        from chemchat.driver.session import mechanism_checker
        from chemchat.mechanism import mechanism_drawn_units
        from chemchat.model import Atom2D, Bond2D, Mol2D

        for smi in ("[CH3:2][Br:3]", "[CH3:2][OH:1]", "CCl", "CI"):
            u = _mech_unit(smi, smi)
            sc = MechanismScheme(stages=[MechStageSpec(id="s1", kind="species", units=[u])])
            xml = plan_mechanism_layout(sc, style="ACS 1996", native_labels=True).cdxml
            root = ET.fromstring(extract_xml_header(xml)[1])
            c_node = next(n for n in root.iter("n") if n.get("Element") == "6")
            self.assertEqual(c_node.get("NumHydrogens"), "3")
            t_el = c_node.find("t")
            self.assertIsNotNone(t_el)
            c_x = float(c_node.get("p").split()[0])
            nbr_x = next(float(n.get("p").split()[0]) for n in root.iter("n") if n is not c_node)
            if nbr_x >= c_x:
                # ChemDraw 23.1.1 在 LabelAlignment="Right" 下将正向 "CH3" 自动反序渲染为 "H3C"（键连至 C）
                self.assertEqual("".join(t_el.itertext()), "CH3")
                self.assertEqual(t_el.get("LabelJustification"), "Right")
                self.assertEqual(t_el.get("LabelAlignment"), "Right")
            else:
                self.assertEqual("".join(t_el.itertext()), "CH3")
                self.assertEqual(t_el.get("LabelJustification"), "Left")
            self.assertEqual([c["status"] for c in mechanism_checker(mechanism_drawn_units(sc), xml, 0)], ["ok"])
            assert_valid_layout_cdxml(self, xml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

        # 验证邻居在左侧时的 Br—CH3 输出左对齐 CH3
        flipped_mol = Mol2D(
            atoms=[Atom2D(35, "Br", 0.0, 0.0), Atom2D(6, "C", 14.4, 0.0, h=3)],
            bonds=[Bond2D(0, 1, 1)],
            name="BrCH3",
        )
        u_flip = Unit(flipped_mol, smiles="BrC", source="test", query="BrCH3")
        sc_flip = MechanismScheme(stages=[MechStageSpec(id="s1", kind="species", units=[u_flip])])
        flip_xml = plan_mechanism_layout(sc_flip, style="ACS 1996", native_labels=True).cdxml
        flip_root = ET.fromstring(extract_xml_header(flip_xml)[1])
        c_flip = next(n for n in flip_root.iter("n") if n.get("Element") == "6")
        t_flip = c_flip.find("t")
        self.assertIsNotNone(t_flip)
        self.assertEqual("".join(t_flip.itertext()), "CH3")
        self.assertEqual(t_flip.get("LabelJustification"), "Left")
        self.assertEqual([c["status"] for c in mechanism_checker([u_flip], flip_xml, 0)], ["ok"])
        assert_valid_layout_cdxml(self, flip_xml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

    def test_sn2_ts_180_collinear_left_nuc_right_lg_no_dup_dagger_no_charge_clash(self):
        from chemchat.labels import compute_labels
        from chemchat.mechanism import _atom_label_box, _boxes_overlap, _explicit_carbon_labels

        for smi in ("[OH-:1].[CH3:2][Br:3]", "[OH-:1][CH3:2][Br:3]"):
            u_ts = _mech_unit(smi, "SN2 TS", partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")])
            sc = MechanismScheme(
                stages=[
                    MechStageSpec(
                        id="ts1",
                        kind="ts",
                        units=[u_ts],
                        label="TS",
                        bracket_charge="-",
                        annotations=[
                            MechAnnotationSpec(symbol="ts", atom_map=0),
                            MechAnnotationSpec(symbol="delta_minus", atom_map=1),
                            MechAnnotationSpec(symbol="delta_plus", atom_map=2),
                            MechAnnotationSpec(symbol="delta_minus", atom_map=3),
                        ],
                    )
                ]
            )
            res = plan_mechanism_layout(sc, style="ACS 1996", native_labels=True)
            root = ET.fromstring(extract_xml_header(res.cdxml)[1])
            o_node = next(n for n in root.iter("n") if n.get("Element") == "8")
            c_node = next(n for n in root.iter("n") if (n.get("Element") or "6") == "6")
            br_node = next(n for n in root.iter("n") if n.get("Element") == "35")
            h_nodes = [n for n in root.iter("n") if n.get("Element") == "1"]
            ox, oy = [float(v) for v in o_node.get("p").split()[:2]]
            cx, cy = [float(v) for v in c_node.get("p").split()[:2]]
            brx, bry = [float(v) for v in br_node.get("p").split()[:2]]

            self.assertLess(ox, cx)
            self.assertLess(cx, brx)
            self.assertLessEqual(abs(oy - cy), 0.5)
            self.assertLessEqual(abs(bry - cy), 0.5)
            self.assertGreaterEqual(cx - ox, 20.0)
            self.assertLessEqual(cx - ox, 45.0)
            self.assertGreaterEqual(brx - cx, 20.0)
            self.assertLessEqual(brx - cx, 45.0)

            # ChemDraw 23.1.1 在 LabelAlignment="Right" 下将正向 "OH" 反序渲染为 "HO"（键连至 O）
            self.assertEqual("".join(o_node.find("t").itertext()), "OH")
            self.assertEqual(o_node.find("t").get("LabelJustification"), "Right")
            self.assertEqual(o_node.find("t").get("LabelAlignment"), "Right")
            self.assertEqual(len(h_nodes), 3)
            self.assertEqual(c_node.get("IgnoreWarnings"), "yes")

            ts_marks = [
                t for t in root.iter("t")
                if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_mark" for ot in t.findall("objecttag"))
            ]
            self.assertEqual(len(ts_marks), 1)
            self.assertEqual("".join(root.itertext()).count("‡"), 1)

            bc_t = next(
                t for t in root.iter("t")
                if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
            )
            self.assertEqual("".join(bc_t.itertext()), "\u2212")
            self.assertTrue(all(n.get("Charge") is None for n in (o_node, c_node, br_node)))
            self.assertEqual(
                [g for g in root.iter("graphic") if g.get("GraphicType") == "Symbol"],
                [],
            )

            # 原生 <b Display="Dash"> 虚线部分键 + 实楔/虚楔三角双锥投影
            dash_bs = [b for b in root.iter("b") if b.get("Display") == "Dash"]
            self.assertEqual(len(dash_bs), 2)
            displays = {b.get("Display") for b in root.iter("b") if b.get("Display")}
            self.assertIn("WedgeBegin", displays)
            self.assertIn("WedgedHashBegin", displays)
            assert_valid_layout_cdxml(self, res.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

        # 保护 Diels-Alder 环状 TS 2D 构型不被压成一维水平直线
        u_da = _mech_unit(
            "[CH2:1]=[CH:2][CH:3]=[CH2:4].[CH2:5]=[CH2:6]",
            "DA TS",
            partial_bonds=[(1, 5, "forming"), (4, 6, "forming")],
        )
        da_ys = [a.y for a in u_da.mol.atoms]
        self.assertGreater(max(da_ys) - min(da_ys), 15.0)

        # 多碳 SN2 保持 180° O—C—Br 共线且 C 上取代基沿垂直方向展开
        u_mc = _mech_unit(
            "CC[O-:1].[CH:2](C)(CC)[Br:3]",
            "Multi-C SN2",
            partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
        )
        mc_sc = MechanismScheme(stages=[MechStageSpec(id="ts1", kind="ts", units=[u_mc], bracket_charge="-")])
        mc_res = plan_mechanism_layout(mc_sc, style="ACS 1996")
        mc_coords = mc_res.atom_coords["ts1"]
        self.assertLess(mc_coords[1][0], mc_coords[2][0])
        self.assertLess(mc_coords[2][0], mc_coords[3][0])
        self.assertLessEqual(abs(mc_coords[1][1] - mc_coords[2][1]), 0.5)
        self.assertLessEqual(abs(mc_coords[3][1] - mc_coords[2][1]), 0.5)
        mc_root = ET.fromstring(extract_xml_header(mc_res.cdxml)[1])
        all_ys = [float(n.get("p").split()[1]) for n in mc_root.iter("n")]
        self.assertGreater(max(all_ys) - min(all_ys), 15.0)

    def test_tbu_br_ts_zero_ghost_radical_no_formal_partial_mix_and_br_delta_clearance(self):
        import math

        for smi in ("[C+:1](C)(C)C.[Br-:2]", "[C+:1](C)(C)(C)[Br-:2]"):
            u_ts1 = _mech_unit(smi, "TS-1", partial_bonds=[(1, 2, "breaking")])
            self.assertTrue(all(a.radical == 0 for a in u_ts1.mol.atoms), u_ts1.mol.atoms)

            sc = MechanismScheme(
                stages=[
                    MechStageSpec(
                        id="ts1",
                        kind="ts",
                        units=[u_ts1],
                        label="TS-1",
                        annotations=[
                            MechAnnotationSpec(symbol="delta_plus", atom_map=1),
                            MechAnnotationSpec(symbol="delta_minus", atom_map=2),
                        ],
                    )
                ]
            )
            res = plan_mechanism_layout(sc, style="ACS 1996", native_labels=True)
            root = ET.fromstring(extract_xml_header(res.cdxml)[1])
            ts_frag = next(f for f in root.iter("fragment"))
            nodes = ts_frag.findall("n")
            self.assertTrue(all(n.get("Radical") is None for n in nodes))
            self.assertTrue(all(n.get("Charge") is None for n in nodes))
            self.assertEqual([g for g in root.iter("graphic") if g.get("GraphicType") == "Symbol"], [])

            deg = {n.get("id"): 0 for n in nodes if n.get("id")}
            for b in ts_frag.findall("b"):
                ba, be = b.get("B"), b.get("E")
                if ba in deg and be in deg:
                    deg[ba] += 1
                    deg[be] += 1
            center_id = max(deg, key=lambda nid: deg[nid])
            br_node = next(n for n in nodes if n.get("Element") == "35")
            br_x, br_y = [float(v) for v in br_node.get("p").split()[:2]]
            methyl_coords = [
                [float(v) for v in n.get("p").split()[:2]]
                for n in nodes
                if n.get("id") != center_id and n is not br_node
            ]
            delta_m = next(
                t for t in root.iter("t")
                if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "delta:delta_minus" for ot in t.findall("objecttag"))
            )
            dx, dy = [float(v) for v in delta_m.get("p").split()[:2]]
            d_br = math.hypot(dx - br_x, dy - br_y)
            self.assertLess(d_br, min(math.hypot(dx - mx, dy - my) for mx, my in methyl_coords), (smi, d_br, methyl_coords))
            assert_valid_layout_cdxml(self, res.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

    def test_panel1_and_panel2_fit_single_row_and_wrap_long_stage_captions(self):
        from chemchat.tidy import text_width

        def _panel1_scheme(bl: float) -> MechanismScheme:
            def _u(s: str, nm: str, pb=None) -> Unit:
                dep = depict_mechanism_smiles(s, partial_bonds=pb, name=nm, bond_length=bl)
                return Unit(dep.mol2d, smiles=s, source="test", query=nm)

            return MechanismScheme(
                stages=[
                    MechStageSpec(
                        id="s1",
                        kind="species",
                        units=[_u("[OH-:1]", "OH-"), _u("[CH3:2][Br:3]", "CH3Br")],
                        label="1",
                        annotations=[
                            MechAnnotationSpec(symbol="delta_plus", atom_map=2),
                            MechAnnotationSpec(symbol="delta_minus", atom_map=3),
                        ],
                    ),
                    MechStageSpec(
                        id="ts",
                        kind="ts",
                        units=[_u("[OH-:1].[CH3:2][Br:3]", "TS", [(1, 2, "forming"), (2, 3, "breaking")])],
                        label="TS",
                        bracket_charge="-",
                    ),
                    MechStageSpec(
                        id="s2",
                        kind="species",
                        units=[_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")],
                        label="2",
                    ),
                ],
                arrows=[MechArrowSpec("s1", "ts"), MechArrowSpec("ts", "s2")],
                layout="linear",
            )

        for style_name, bl, doc_bl in (("ACS 1996", 14.4, None), ("Wiley", 17.0, None), ("Wiley", 17.0, 14.4)):
            res1 = plan_mechanism_layout(_panel1_scheme(bl), page_w=540.0, style=style_name, doc_bond_length=doc_bl)
            self.assertLessEqual(abs(res1.stage_boxes["s1"].bottom - res1.stage_boxes["s2"].bottom), 1.0, (style_name, doc_bl, res1.stage_boxes))
            self.assertLess(res1.stage_boxes["s1"].right, res1.stage_boxes["ts"].left)
            self.assertLess(res1.stage_boxes["ts"].right, res1.stage_boxes["s2"].left)
            self.assertLessEqual(res1.rect.right, 540.0)
            root1 = ET.fromstring(extract_xml_header(res1.cdxml)[1])
            self.assertEqual(root1.find("page").get("WidthPages"), "1")
            assert_valid_layout_cdxml(self, res1.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

        # 面板 2：CH3• → acetate ion — resonance hybrid (delocalized negative charge)（62 字符长标题自动折行且不切分到两行）
        long_label = "acetate ion — resonance hybrid (delocalized negative charge)"
        p2 = MechanismScheme(
            stages=[
                MechStageSpec(id="rad", kind="species", units=[_mech_unit("[CH3]", "methyl radical")], label="methyl radical"),
                MechStageSpec(
                    id="res",
                    kind="resonance",
                    units=[_mech_unit("CC(=O)[O-]", ""), _mech_unit("CC([O-])=O", "")],
                    label=long_label,
                    bracket_charge="-",
                ),
            ],
            arrows=[MechArrowSpec("rad", "res")],
            layout="linear",
        )
        res2 = plan_mechanism_layout(p2, page_w=540.0, style="ACS 1996")
        self.assertLess(res2.stage_boxes["rad"].right, res2.stage_boxes["res"].left)
        self.assertLessEqual(res2.rect.right, 540.0)
        root2 = ET.fromstring(extract_xml_header(res2.cdxml)[1])
        frags2 = list(root2.iter("fragment"))
        frag_cys = [
            (min(float(n.get("p").split()[1]) for n in f.findall("n")) + max(float(n.get("p").split()[1]) for n in f.findall("n"))) / 2.0
            for f in frags2
        ]
        self.assertLessEqual(abs(frag_cys[0] - frag_cys[1]), 1.0, frag_cys)

        caption_lines = [
            "".join(t.itertext()).strip()
            for t in root2.iter("t")
            if not any(ot.get("Name") == MECH_TAG_NAME for ot in t.findall("objecttag"))
            and "".join(t.itertext()).strip() not in ("", "+", "methyl radical")
        ]
        self.assertGreaterEqual(len(caption_lines), 2, caption_lines)
        self.assertTrue(all(text_width(ln, 10.0) <= 220.0 for ln in caption_lines), caption_lines)
        self.assertEqual(
            [
                ot for t in root2.iter("t")
                for ot in t.findall("objecttag")
                if ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "bracket_charge"
            ],
            [],
        )
        self.assertEqual(
            len([g for g in root2.iter("graphic") if g.get("GraphicType") == "Symbol" and g.get("SymbolType") == "CircleMinus"]),
            0,
        )
        # 两个 O- 负离子均使用原生 Charge="-1" + 无圈 <graphic SymbolType="Minus">（零 ChemDraw 标签警告）
        o_minus_ids = {
            n.get("id")
            for n in root2.iter("n")
            if n.get("Element") == "8" and n.get("Charge") == "-1"
        }
        bare_minus_targets = {
            rep.get("object")
            for g in root2.iter("graphic")
            if g.get("GraphicType") == "Symbol" and g.get("SymbolType") == "Minus"
            for rep in g.findall("represent")
            if rep.get("attribute") == "Charge"
        }
        self.assertEqual(len(o_minus_ids), 2)
        self.assertEqual(bare_minus_targets, o_minus_ids)
        assert_valid_layout_cdxml(self, res2.cdxml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

    def test_mechanism_page_break_snapping_layout_and_session(self):
        from chemchat.driver.session import DrawSession

        branched_sc = MechanismScheme(
            stages=[
                MechStageSpec(id="s1", kind="species", units=[_mech_unit("CC(C)(C)Br", "SM")], label="SM", sublabel="tertiary alkyl bromide"),
                MechStageSpec(id="ts1", kind="ts", units=[_mech_unit("[C+:1](C)(C)C.[Br-:2]", "TS-1", partial_bonds=[(1, 2, "breaking")])], label="TS-1", sublabel="C-Br heterolysis"),
                MechStageSpec(id="int1", kind="species", units=[_mech_unit("C[C+](C)C", "INT-1")], label="INT-1", sublabel="planar carbocation"),
                MechStageSpec(id="int2", kind="species", units=[_mech_unit("CC(C)(C)[OH2+]", "INT-2")], label="INT-2", sublabel="water capture"),
                MechStageSpec(id="p1", kind="species", units=[_mech_unit("CC(C)(C)O", "P1")], label="P1", sublabel="SN1 substitution product"),
                MechStageSpec(id="p2", kind="species", units=[_mech_unit("CC(=C)C", "P2")], label="P2", sublabel="E1 elimination product"),
            ],
            arrows=[
                MechArrowSpec("s1", "ts1", reagents_above=["solvolysis"], conditions_below=["slow"]),
                MechArrowSpec("ts1", "int1"),
                MechArrowSpec("int1", "int2", reagents_above=["H2O"], conditions_below=["50 °C"], branch="upper"),
                MechArrowSpec("int2", "p1", reagents_above=["H2O"], conditions_below=["−H+"], branch="upper"),
                MechArrowSpec("int1", "p2", reagents_above=["H2O (acts as base)"], conditions_below=["E1 branch, −H+"], branch="lower"),
            ],
            layout="branched",
        )
        res = plan_mechanism_layout(branched_sc, page_w=540.0, page_h=719.75, origin_y=560.0, style="ACS 1996")
        self.assertGreaterEqual(res.rect.top, 719.75 + 36.0 - 0.5)
        self.assertFalse(res.rect.top < 719.75 < res.rect.bottom, res.rect)
        root = ET.fromstring(extract_xml_header(res.cdxml)[1])
        self.assertGreaterEqual(int(root.find("page").get("HeightPages") or "1"), 2)

        preload = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            '<CDXML BondLength="14.4"><page id="1" BoundingBox="0 0 540 719.75" WidthPages="1" HeightPages="1">'
            '<group id="10" BoundingBox="40.00 400.00 200.00 560.00">'
            '<fragment id="11"><n id="12" p="60.00 480.00"/><n id="13" p="74.40 480.00"/>'
            '<b id="14" B="12" E="13" Order="1"/></fragment>'
            '</group></page></CDXML>'
        )
        app = FakeApp(preload_cdxml=preload, page=(540.0, 719.75))
        session = DrawSession(make_fake_port(app))
        rep = session.draw_mechanism(branched_sc, RenderOptions(style="ACS 1996"))
        self.assertTrue(all(c["status"] == "ok" for c in rep.checks), rep.checks)
        self.assertEqual(len(app.docs[0].groups), 2)
        mech_rect = app.docs[0].groups[1].rect
        self.assertGreaterEqual(mech_rect.top, 719.75 + 36.0 - 1.0, mech_rect)
        self.assertFalse(mech_rect.top < 719.75 < mech_rect.bottom, mech_rect)
        self.assertGreaterEqual(app.docs[0].NumPagesHigh, 2)

    def test_backfill_mechanism_plan_inherits_stages_and_merges_partial_arrows_on_revision(self):
        from chemchat.memory import backfill_mechanism_plan

        init_plan = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "stages": [
                    {"id": "sm", "kind": "species", "label": "SM", "species": [{"name": "t-BuBr", "smiles": "CC(C)(C)Br"}]},
                    {"id": "ts1", "kind": "ts", "label": "TS-1", "species": [{"name": "TS-1", "smiles": "[C+:1](C)(C)C.[Br-:2]"}], "partial_bonds": [[1, 2, "breaking"]]},
                    {"id": "int1", "kind": "species", "label": "INT-1", "species": [{"name": "t-Bu+", "smiles": "C[C+](C)C"}, {"name": "Br-", "smiles": "[Br-]"}]},
                    {"id": "int2", "kind": "species", "label": "INT-2", "species": [{"name": "t-BuOH2+", "smiles": "CC(C)(C)[OH2+]"}]},
                    {"id": "p1", "kind": "species", "label": "P1", "species": [{"name": "t-BuOH", "smiles": "CC(C)(C)O"}]},
                    {"id": "p2", "kind": "species", "label": "P2", "species": [{"name": "isobutene", "smiles": "CC(=C)C"}]},
                ],
                "arrows": [
                    {"from_stage": "sm", "to_stage": "ts1", "reagents_above": ["polar protic solvent"]},
                    {"from_stage": "ts1", "to_stage": "int1"},
                    {"from_stage": "int1", "to_stage": "int2", "reagents_above": ["H2O"], "branch": "upper"},
                    {"from_stage": "int2", "to_stage": "p1", "reagents_above": ["H2O"], "conditions_below": ["-H+"], "branch": "upper"},
                    {"from_stage": "int1", "to_stage": "p2", "reagents_above": ["H2O"], "conditions_below": ["E1"], "branch": "lower"},
                ],
                "layout": "branched",
            },
        }
        partial_rev_plan = {
            "action": "draw_mechanism",
            "draw_mechanism": {
                "revision_of": "ir-1",
                "arrows": [
                    {"from_stage": "INT-1", "to_stage": "INT-2", "reagents_above": ["H2O"], "conditions_below": ["50 °C"]},
                ],
            },
        }

        mem = SessionMemory()
        app = FakeApp()
        plans = [init_plan, partial_rev_plan]
        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {"out_dir": td, "confidential_mode": True},
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": plans.pop(0)},
                session_memory=mem,
            )
            r1 = runner.run("画 SN1/E1 分支机理", "")
            self.assertTrue(r1.ok, r1.summary)
            self.assertEqual(r1.checks_ok, 7)

            # 直接验证 backfill_mechanism_plan 能继承 stages 且仅更新 INT-1 -> INT-2 箭头
            bf, snap = backfill_mechanism_plan(
                partial_rev_plan,
                mem,
                "把刚才机理图上支路 INT-1 到 INT-2 箭头上的条件改成 H2O 和 50 °C",
            )
            self.assertIsNotNone(snap)
            self.assertEqual(len(bf["draw_mechanism"]["stages"]), 6)
            self.assertEqual(len(bf["draw_mechanism"]["arrows"]), 5)
            ar_u = next(a for a in bf["draw_mechanism"]["arrows"] if a["from_stage"] == "int1" and a["to_stage"] == "int2")
            self.assertEqual(ar_u["reagents_above"], ["H2O"])
            self.assertEqual(ar_u["conditions_below"], ["50 °C"])
            self.assertEqual(ar_u["branch"], "upper")

            # 端到端执行第二轮增量替换
            r2 = runner.run("把刚才机理图上支路 INT-1 到 INT-2 箭头上的条件改成 H2O 和 50 °C", "")
            self.assertTrue(r2.ok, r2.summary)
            self.assertEqual(r2.checks_ok, 7)

        exported = app.docs[0]._export()
        plain = "".join(ET.fromstring(extract_xml_header(exported)[1]).itertext())
        self.assertIn("50 °C", plain)
        self.assertIn("P1", plain)
        self.assertIn("P2", plain)

    def test_sn2_ts_partial_bond_clearances_under_chemdraw_left_boxes_and_cross_bl(self):
        """修复 1 回归：SN2 TS 在 ACS 14.4 / Wiley 17.0 / Wiley->ACS 下模拟真实左对齐外框，虚线净空 >= 2.0pt 且长度充足。"""
        for style_name, bl, doc_bl in (("ACS 1996", 14.4, None), ("Wiley", 17.0, None), ("Wiley", 17.0, 14.4)):
            dep = depict_mechanism_smiles(
                "[OH-:1].[CH3:2][Br:3]",
                partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
                name="SN2 TS",
                bond_length=bl,
            )
            u_ts = Unit(dep.mol2d, smiles="[OH-:1].[CH3:2][Br:3]", source="test", query="SN2 TS")
            orig_coords = [(a.x, a.y) for a in u_ts.mol.atoms]
            sc = MechanismScheme(
                stages=[
                    MechStageSpec(
                        id="ts1",
                        kind="ts",
                        units=[u_ts],
                        label="TS",
                        bracket_charge="-",
                        annotations=[
                            MechAnnotationSpec("delta_minus", 1),
                            MechAnnotationSpec("delta_plus", 2),
                            MechAnnotationSpec("delta_minus", 3),
                        ],
                    )
                ]
            )
            res = plan_mechanism_layout(sc, style=style_name, doc_bond_length=doc_bl, native_labels=True)
            # 确认未篡改调用方 Unit.mol 坐标
            self.assertEqual([(a.x, a.y) for a in u_ts.mol.atoms], orig_coords)

            root = ET.fromstring(extract_xml_header(res.cdxml)[1])
            cscale = (doc_bl / bl) if doc_bl else 1.0
            o_node = next(n for n in root.iter("n") if n.get("Element") == "8")
            c_node = next(n for n in root.iter("n") if (n.get("Element") or "6") == "6")
            br_node = next(n for n in root.iter("n") if n.get("Element") == "35")
            self.assertEqual(o_node.find("t").get("LabelJustification"), "Right")

            ox, oy = [float(v) * cscale for v in o_node.get("p").split()[:2]]
            cx, cy = [float(v) * cscale for v in c_node.get("p").split()[:2]]
            brx, bry = [float(v) * cscale for v in br_node.get("p").split()[:2]]
            self.assertLess(ox, cx)
            self.assertLess(cx, brx)
            self.assertAlmostEqual(oy, cy, delta=0.5)
            self.assertAlmostEqual(bry, cy, delta=0.5)

            dash_bs = [b for b in root.iter("b") if b.get("Display") == "Dash"]
            self.assertEqual(len(dash_bs), 2)
            # 中心裸碳与 HO/Br 的可见虚键长度均 >= 10.9 pt 且左右严格等长
            ho_vis = (cx - ox) - 3.6 - 1.6
            br_vis = (brx - cx) - 4.8 - 1.6
            self.assertGreaterEqual(ho_vis, 10.9, (style_name, doc_bl, ho_vis))
            self.assertGreaterEqual(br_vis, 10.9, (style_name, doc_bl, br_vis))
            self.assertAlmostEqual(cx - ox, brx - cx, delta=0.5)

            # 方括号 ‡ 与 − 角标在缩放后仍保持清晰间距
            ts_mark_t = next(
                t for t in root.iter("t")
                if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_mark" for ot in t.findall("objecttag"))
            )
            bc_t = next(
                t for t in root.iter("t")
                if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
            )
            ts_mx = float(ts_mark_t.get("p").split()[0]) * cscale
            bc_mx = float(bc_t.get("p").split()[0]) * cscale
            self.assertGreaterEqual(bc_mx - ts_mx, 4.4, (style_name, doc_bl, ts_mx, bc_mx))
            assert_valid_layout_cdxml(self, res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_multispecies_plus_sign_visually_centered_against_real_species_boxes(self):
        """修复 2 回归：多物种 CH3OH + Br-、OH- + CH3Br、t-Bu+ + Br- 的 '+' 号在 14.4 与 17.0->14.4 下居中偏差 <= 1.0pt。"""
        for style_name, bl, doc_bl in (("ACS 1996", 14.4, None), ("Wiley", 17.0, 14.4)):
            cscale = (doc_bl / bl) if doc_bl else 1.0

            def _u(s: str, nm: str) -> Unit:
                dep = depict_mechanism_smiles(s, name=nm, bond_length=bl)
                return Unit(dep.mol2d, smiles=s, source="test", query=nm)

            # 1. CH3—OH + Br-
            sc1 = MechanismScheme(stages=[MechStageSpec("s1", "species", [_u("[CH3:2][OH:1]", "CH3OH"), _u("[Br-:3]", "Br-")])])
            r1 = ET.fromstring(extract_xml_header(plan_mechanism_layout(sc1, style=style_name, doc_bond_length=doc_bl).cdxml)[1])
            p1_x = next(float(t.get("p").split()[0]) * cscale for t in r1.iter("t") if "".join(t.itertext()).strip() == "+")
            f1s = list(r1.iter("fragment"))
            o_x = next(float(n.get("p").split()[0]) * cscale for n in f1s[0].findall("n") if n.get("Element") == "8")
            br_x = next(float(n.get("p").split()[0]) * cscale for n in f1s[1].findall("n") if n.get("Element") == "35")
            mid1 = ((o_x + 11.38) + (br_x - 3.34)) / 2.0
            self.assertLessEqual(abs(p1_x - mid1), 1.0, (style_name, doc_bl, "CH3OH+Br-", p1_x, mid1))

            # 2. OH- + CH3—Br（circled 模式测试 CircleMinus，默认 superscript 模式测试无圈上标）
            sc2 = MechanismScheme(stages=[MechStageSpec("s2", "species", [_u("[OH-:1]", "OH-"), _u("[CH3:2][Br:3]", "CH3Br")])])
            r2 = ET.fromstring(extract_xml_header(plan_mechanism_layout(sc2, style=style_name, doc_bond_length=doc_bl, charge_style="circled").cdxml)[1])
            p2_x = next(float(t.get("p").split()[0]) * cscale for t in r2.iter("t") if "".join(t.itertext()).strip() == "+")
            f2s = list(r2.iter("fragment"))
            cm_x = next(
                float(g.get("BoundingBox").split()[0]) * cscale
                for g in f2s[0].findall("graphic")
                if g.get("SymbolType") == "CircleMinus"
            )
            c_x = next(float(n.get("p").split()[0]) * cscale for n in f2s[1].findall("n") if n.get("Element") == "6")
            mid2 = ((cm_x + 4.2) + (c_x - 15.84)) / 2.0
            self.assertLessEqual(abs(p2_x - mid2), 1.5, (style_name, doc_bl, "OH-+CH3Br", p2_x, mid2))

            # 3. t-Bu+ + Br-
            sc3 = MechanismScheme(stages=[MechStageSpec("s3", "species", [_u("C[C+](C)C", "t-Bu+"), _u("[Br-]", "Br-")])])
            r3 = ET.fromstring(extract_xml_header(plan_mechanism_layout(sc3, style=style_name, doc_bond_length=doc_bl).cdxml)[1])
            p3_x = next(float(t.get("p").split()[0]) * cscale for t in r3.iter("t") if "".join(t.itertext()).strip() == "+")
            f3s = list(r3.iter("fragment"))
            tbu_right = max(float(n.get("p").split()[0]) * cscale for n in f3s[0].findall("n")) + 1.5
            br3_x = next(float(n.get("p").split()[0]) * cscale for n in f3s[1].findall("n") if n.get("Element") == "35")
            mid3 = (tbu_right + (br3_x - 3.34)) / 2.0
            self.assertLessEqual(abs(p3_x - mid3), 1.0, (style_name, doc_bl, "tBu++Br-", p3_x, mid3))

    def test_dipole_deltas_centered_on_atom_visual_centers_and_horizontally_aligned(self):
        """修复 3 回归：CH3Br 与 SN2 TS 的 δ+/δ- 对齐对应原子视觉中心（偏差 <= 1.0pt）且同水平线纵坐标齐平（差值 <= 1.0pt）。"""
        for style_name, bl, doc_bl in (("ACS 1996", 14.4, None), ("Wiley", 17.0, None), ("Wiley", 17.0, 14.4)):
            cscale = (doc_bl / bl) if doc_bl else 1.0

            def _u(s: str, nm: str, pb=None) -> Unit:
                dep = depict_mechanism_smiles(s, partial_bonds=pb, name=nm, bond_length=bl)
                return Unit(dep.mol2d, smiles=s, source="test", query=nm)

            sc = MechanismScheme(
                stages=[
                    MechStageSpec(
                        "s1",
                        "species",
                        [_u("[CH3:2][Br:3]", "CH3Br")],
                        annotations=[
                            MechAnnotationSpec("delta_plus", 2),
                            MechAnnotationSpec("delta_minus", 3),
                        ],
                    ),
                    MechStageSpec(
                        "ts",
                        "ts",
                        [_u("[OH-:1].[CH3:2][Br:3]", "TS", [(1, 2, "forming"), (2, 3, "breaking")])],
                        bracket_charge="-",
                        annotations=[
                            MechAnnotationSpec("delta_minus", 1),
                            MechAnnotationSpec("delta_plus", 2),
                            MechAnnotationSpec("delta_minus", 3),
                        ],
                    ),
                ],
                arrows=[MechArrowSpec("s1", "ts")],
            )
            res = plan_mechanism_layout(sc, style=style_name, doc_bond_length=doc_bl, native_labels=True)
            root = ET.fromstring(extract_xml_header(res.cdxml)[1])
            frags = list(root.iter("fragment"))
            f_ch3br, f_ts = frags[0], frags[1]

            # W2.2 精确节点锚定：δ+/δ- 水平严格对准宿主原子节点坐标 ax（|δ.x - atom.x| <= 1.0pt）
            c1_x = next(float(n.get("p").split()[0]) * cscale for n in f_ch3br.findall("n") if (n.get("Element") or "6") == "6")
            br1_x = next(float(n.get("p").split()[0]) * cscale for n in f_ch3br.findall("n") if n.get("Element") == "35")

            o2_x = next(float(n.get("p").split()[0]) * cscale for n in f_ts.findall("n") if n.get("Element") == "8")
            c2_x = next(float(n.get("p").split()[0]) * cscale for n in f_ts.findall("n") if (n.get("Element") or "6") == "6")
            br2_x = next(float(n.get("p").split()[0]) * cscale for n in f_ts.findall("n") if n.get("Element") == "35")

            deltas = [
                (
                    float(t.get("p").split()[0]) * cscale,
                    float(t.get("p").split()[1]) * cscale,
                    next(ot.get("Value") for ot in t.findall("objecttag") if ot.get("Name") == MECH_TAG_NAME),
                )
                for t in root.iter("t")
                if any(
                    ot.get("Name") == MECH_TAG_NAME and (ot.get("Value") or "").startswith("delta:")
                    for ot in t.findall("objecttag")
                )
            ]
            self.assertEqual(len(deltas), 5)
            d_s1 = sorted(deltas[:2], key=lambda item: item[0])
            d_ts = sorted(deltas[2:], key=lambda item: item[0])

            # 1. CH3Br: 水平精确对准原子节点 <= 1.0pt 且纵坐标齐平 <= 1.0pt
            self.assertLessEqual(abs(d_s1[0][0] - c1_x), 1.0, (style_name, doc_bl, d_s1[0], c1_x))
            self.assertLessEqual(abs(d_s1[1][0] - br1_x), 1.0, (style_name, doc_bl, d_s1[1], br1_x))
            self.assertLessEqual(abs(d_s1[0][1] - d_s1[1][1]), 1.0, (style_name, doc_bl, d_s1))

            # 2. SN2 TBP TS: HO 多字符外端标签的 δ- 居中对齐到标签视觉中心（位于 O 左侧），C/Br 精确对准原子 <= 1.0pt，且两侧 δ- 纵坐标齐平 <= 1.0pt
            self.assertLess(d_ts[0][0], o2_x, (style_name, doc_bl, d_ts[0], o2_x))
            self.assertLessEqual(o2_x - d_ts[0][0], 6.5, (style_name, doc_bl, d_ts[0], o2_x))
            self.assertLessEqual(abs(d_ts[1][0] - c2_x), 1.0, (style_name, doc_bl, d_ts[1], c2_x))
            self.assertLessEqual(abs(d_ts[2][0] - br2_x), 1.0, (style_name, doc_bl, d_ts[2], br2_x))
            self.assertLessEqual(abs(d_ts[0][1] - d_ts[2][1]), 1.0, (style_name, doc_bl, d_ts))
            assert_valid_layout_cdxml(self, res.cdxml, style=style_name, expected_tags=(MECH_TAG_NAME,))

    def test_append_ir_block_and_draw_mechanism_cross_group_self_healing(self):
        """修复 4 回归：append_ir_block_to_cdxml 严格隔离旧组，且 DrawSession.draw_mechanism 检测到 COM 串组/散落时自动原子自愈。"""
        from chemchat.driver.port import InsertResult
        from chemchat.driver.session import DrawSession
        from chemchat.memory import append_ir_block_to_cdxml
        from chemchat.style_apply import element_bbox

        # 构造 Panel 1（SN2）、Panel 2（CH3• -> Acetate 共振）、Panel 3（含 '+' 的 SN1 物种阶段）
        p1_sc = _sn2_scheme()
        p2_sc = MechanismScheme(
            stages=[
                MechStageSpec("rad", "species", [_mech_unit("[CH3]", "CH3")], label="CH3•"),
                MechStageSpec(
                    "res",
                    "resonance",
                    [_mech_unit("CC(=O)[O-]", ""), _mech_unit("CC([O-])=O", "")],
                    label="Acetate",
                    bracket_charge="-",
                ),
            ],
            arrows=[MechArrowSpec("rad", "res")],
        )
        p3_sc = MechanismScheme(
            stages=[
                MechStageSpec("s1", "species", [_mech_unit("CC(C)(C)Br", "t-BuBr")], label="SM"),
                MechStageSpec("int1", "species", [_mech_unit("C[C+](C)C", "t-Bu+"), _mech_unit("[Br-]", "Br-")], label="INT-1"),
            ],
            arrows=[MechArrowSpec("s1", "int1")],
        )

        # 1. 直接验证 append_ir_block_to_cdxml（跨 BondLength 18.0 -> 14.4 + 旧组字节级零污染）
        doc_p1 = plan_mechanism_layout(p1_sc, style="ACS 1996").cdxml
        p2_rsc = plan_mechanism_layout(p2_sc, style="RSC", doc_bond_length=14.4).cdxml
        app2 = append_ir_block_to_cdxml(doc_p1, p2_rsc, target_top=180.0, target_cx=270.0)
        self.assertTrue(app2.appended)
        r_doc2 = ET.fromstring(extract_xml_header(app2.cdxml)[1])
        top_g2 = [c for c in r_doc2.find("page") if c.tag == "group"]
        self.assertEqual(len(top_g2), 2)
        orig_g1 = [c for c in ET.fromstring(extract_xml_header(doc_p1)[1]).find("page") if c.tag == "group"][0]
        self.assertEqual(ET.tostring(top_g2[0], encoding="unicode"), ET.tostring(orig_g1, encoding="unicode"))
        self.assertIsNotNone(element_bbox(top_g2[1]))

        # 2. 用带串组/散落故障注入的 FakePort 测试 DrawSession.draw_mechanism 自动自愈
        for mode in ("suck_plus_into_panel2", "loose_plus_on_page"):
            app = FakeApp(preload_cdxml=app2.cdxml, page=(540.0, 719.75))
            base_port = make_fake_port(app)
            restore_calls: list[str] = []

            class _CorruptingPort:
                def __init__(self, inner, corrupt_mode: str):
                    self._inner = inner
                    self._mode = corrupt_mode
                    self._corrupted = False

                def __getattr__(self, name):
                    return getattr(self._inner, name)

                def insert(self, payload: str, mime: str) -> InsertResult:
                    return self._inner.insert(payload, mime)

                def export_cdxml(self) -> str:
                    xml = self._inner.export_cdxml()
                    # 在第 3 个面板刚插入后的首次 export 中模拟 ChemDraw 串组/游离 '+' 异常
                    root = ET.fromstring(extract_xml_header(xml)[1])
                    page = root.find("page")
                    top_gs = [c for c in page if c.tag == "group"]
                    if not self._corrupted and len(top_gs) == 3:
                        self._corrupted = True
                        plus_el = next(
                            (t for t in top_gs[2].findall("t") if "".join(t.itertext()).strip() == "+"),
                            None,
                        )
                        if plus_el is not None:
                            top_gs[2].remove(plus_el)
                            if self._mode == "suck_plus_into_panel2":
                                top_gs[1].append(plus_el)
                            else:
                                page.append(plus_el)
                        return ET.tostring(root, encoding="unicode")
                    return xml

                def restore_snapshot(self, snapshot: str) -> None:
                    restore_calls.append(snapshot)
                    return self._inner.restore_snapshot(snapshot)

            corrupt_port = _CorruptingPort(base_port, mode)
            session = DrawSession(corrupt_port)
            before_g1_xml = ET.tostring(app.docs[0].groups[0].el, encoding="unicode")
            before_g2_xml = ET.tostring(app.docs[0].groups[1].el, encoding="unicode")
            before_g2_t_cnt = sum(1 for _ in app.docs[0].groups[1].el.iter("t"))

            rep = session.draw_mechanism(p3_sc, RenderOptions(style="ACS 1996"), ir_uid="ir-3")
            self.assertEqual(len(restore_calls), 1, f"{mode}: expected 1 self-heal restore_snapshot")
            self.assertTrue(all(c["status"] == "ok" for c in rep.checks), (mode, rep.checks))

            final_xml = app.docs[0]._export()
            final_root = ET.fromstring(extract_xml_header(final_xml)[1])
            final_page = final_root.find("page")
            final_groups = [c for c in final_page if c.tag == "group"]
            loose_els = [c for c in final_page if c.tag in ("t", "fragment", "graphic", "arrow", "curve")]

            # 恢复为 3 个独立完整 <group>、页面级游离元素 = 0、Panel 1 & 2 零污染、Panel 3 保留 '+' 与 3 个 fragment
            self.assertEqual(len(final_groups), 3, mode)
            self.assertEqual(loose_els, [], mode)
            self.assertEqual(ET.tostring(final_groups[0], encoding="unicode"), before_g1_xml, mode)
            self.assertEqual(ET.tostring(final_groups[1], encoding="unicode"), before_g2_xml, mode)
            self.assertEqual(sum(1 for _ in final_groups[1].iter("t")), before_g2_t_cnt, mode)
            p3_plus = [t for t in final_groups[2].findall("t") if "".join(t.itertext()).strip() == "+"]
            self.assertEqual(len(p3_plus), 1, mode)
            self.assertEqual(len(list(final_groups[2].iter("fragment"))), 3, mode)
            assert_valid_layout_cdxml(self, final_xml, style="ACS 1996", expected_tags=(MECH_TAG_NAME,))

    def test_rsc_style_apply_scales_chemdraw_exported_mechanism_group_and_reflows_two_panels(self):
        """Round 2 DEFECT-01 回归：ChemDraw 导出的机理 CDXML（含 SupersededBy 虚线 arrow、左右拆分 Square 括号、+、δ±、‡/−、CircleMinus 与双面板）转 RSC 18pt 零碰撞。"""
        import copy
        import math
        from chemchat.driver.session import DrawSession
        from chemchat.ir import StyleFormatIR
        from chemchat.style_apply import element_bbox, max_numeric_id
        from chemchat.styles import get_style

        # 构造 Panel 1（SN2：OH- + CH3Br -> [HO···CH3···Br]‡- -> CH3OH + Br-）与 Panel 2（CH3• -> Acetate 共振）
        p1_sc = MechanismScheme(
            stages=[
                MechStageSpec(
                    id="s1",
                    kind="species",
                    units=[_mech_unit("[OH-:1]", "OH-"), _mech_unit("[CH3:2][Br:3]", "CH3Br")],
                    label="Reactants",
                    annotations=[
                        MechAnnotationSpec("delta_plus", 2, species_index=1),
                        MechAnnotationSpec("delta_minus", 3, species_index=1),
                    ],
                ),
                MechStageSpec(
                    id="ts1",
                    kind="ts",
                    units=[_mech_unit("[OH-:1].[CH3:2][Br:3]", "TS", partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")])],
                    label="TS-1",
                    bracket_charge="-",
                    annotations=[
                        MechAnnotationSpec("delta_minus", 1),
                        MechAnnotationSpec("delta_plus", 2),
                        MechAnnotationSpec("delta_minus", 3),
                    ],
                ),
                MechStageSpec(
                    id="s2",
                    kind="species",
                    units=[_mech_unit("[CH3:2][OH:1]", "CH3OH"), _mech_unit("[Br-:3]", "Br-")],
                    label="Products",
                ),
            ],
            arrows=[
                MechArrowSpec("s1", "ts1", reagents_above=["backside attack"]),
                MechArrowSpec("ts1", "s2"),
            ],
            layout="linear",
            title="SN2 Mechanism",
        )
        p2_sc = MechanismScheme(
            stages=[
                MechStageSpec("rad", "species", [_mech_unit("[CH3]", "CH3")], label="Methyl radical"),
                MechStageSpec(
                    "res",
                    "resonance",
                    [_mech_unit("CC(=O)[O-]", ""), _mech_unit("CC([O-])=O", "")],
                    label="Acetate",
                    bracket_charge="-",
                ),
            ],
            arrows=[MechArrowSpec("rad", "res")],
            layout="linear",
        )

        p1_res = plan_mechanism_layout(p1_sc, page_w=540.0, style="ACS 1996", native_labels=True, charge_style="circled")
        p2_res = plan_mechanism_layout(
            p2_sc,
            page_w=540.0,
            origin_y=p1_res.rect.bottom + 28.0,
            style="ACS 1996",
            native_labels=True,
            charge_style="circled",
        )

        # 合并两面板，并模拟 ChemDraw 23.1.1 真实导出变形：
        # 1) 将 <graphic LineType="Dashed"> 挂上 SupersededBy 指向伴生 <arrow LineType="Dashed">
        # 2) 将 <graphic BracketType="SquarePair"> 拆成左右两条 <graphic BracketType="Square">，左侧括号不带 ChemChat_Mech 标签
        hdr, p1_body = extract_xml_header(p1_res.cdxml)
        _, p2_body = extract_xml_header(p2_res.cdxml)
        root = ET.fromstring(p1_body)
        page = root.find("page")
        p2_root = ET.fromstring(p2_body)
        next_id = max_numeric_id(root) + 10

        p2_grp = copy.deepcopy(p2_root.find("page").find("group"))
        id_map: dict[str, str] = {}
        for el in p2_grp.iter():
            old_id = el.get("id")
            if old_id:
                id_map[old_id] = str(next_id)
                el.set("id", str(next_id))
                next_id += 1
        for el in p2_grp.iter():
            if el.tag == "b":
                for ep in ("B", "E"):
                    if el.get(ep) in id_map:
                        el.set(ep, id_map[el.get(ep)])
            elif el.tag == "represent" and el.get("object") in id_map:
                el.set("object", id_map[el.get("object")])
        page.append(p2_grp)

        p1_grp = page.findall("group")[0]
        # 兼容模拟旧版 ChemDraw 导出的伴生虚线 <arrow LineType="Dashed"> + 左右拆分 Square 括号
        ts_frag_pre = next(
            f for f in p1_grp.findall("fragment")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_fragment" for ot in f.findall("objecttag"))
        )
        ts_nodes_pre = {n.get("id"): [float(v) for v in n.get("p").split()[:2]] for n in ts_frag_pre.findall("n") if n.get("id")}
        for b in list(ts_frag_pre.findall("b")):
            if b.get("Display") == "Dash":
                pa, pb = ts_nodes_pre[b.get("B")], ts_nodes_pre[b.get("E")]
                x0_d, x1_d = min(pa[0], pb[0]) + 5.0, max(pa[0], pb[0]) - 5.0
                ym_d = 0.5 * (pa[1] + pb[1])
                ar_id = str(next_id)
                next_id += 1
                ET.SubElement(
                    p1_grp,
                    "arrow",
                    {
                        "id": ar_id,
                        "BoundingBox": f"{x0_d:.2f} {ym_d:.2f} {x1_d:.2f} {ym_d:.2f}",
                        "LineType": "Dashed",
                        "Head3D": f"{x1_d:.2f} {ym_d:.2f} 0",
                        "Tail3D": f"{x0_d:.2f} {ym_d:.2f} 0",
                    },
                )
        for gr in list(p1_grp):
            if gr.tag == "graphic" and gr.get("GraphicType") == "Bracket" and gr.get("BracketType") == "SquarePair":
                bb = [float(v) for v in gr.get("BoundingBox").split()[:4]]
                p1_grp.remove(gr)
                # 左侧括号故意不带 ChemChat_Mech 标签，且 x0==x1（零宽单边）
                ET.SubElement(
                    p1_grp,
                    "graphic",
                    {
                        "id": str(next_id),
                        "GraphicType": "Bracket",
                        "BracketType": "Square",
                        "BoundingBox": f"{bb[0]:.2f} {bb[1]:.2f} {bb[0]:.2f} {bb[3]:.2f}",
                    },
                )
                next_id += 1
                rb = ET.SubElement(
                    p1_grp,
                    "graphic",
                    {
                        "id": str(next_id),
                        "GraphicType": "Bracket",
                        "BracketType": "Square",
                        "BoundingBox": f"{bb[2]:.2f} {bb[3]:.2f} {bb[2]:.2f} {bb[1]:.2f}",
                    },
                )
                next_id += 1
                ET.SubElement(
                    rb,
                    "objecttag",
                    {"id": str(next_id), "TagType": "String", "Visible": "no", "Name": MECH_TAG_NAME, "Value": "ts_bracket"},
                )
                next_id += 1

        exported_cdxml = hdr + ET.tostring(root, encoding="unicode")
        pre_dash_lens = [
            abs(float(a.get("Head3D").split()[0]) - float(a.get("Tail3D").split()[0]))
            for a in p1_grp.findall("arrow")
            if a.get("LineType") == "Dashed"
        ]
        self.assertEqual(len(pre_dash_lens), 2)

        pre_cov_lens = []
        for frag in root.iter("fragment"):
            pos = {n.get("id"): [float(v) for v in n.get("p").split()[:2]] for n in frag.findall("n") if n.get("id") and n.get("p")}
            for b in frag.findall("b"):
                if b.get("Display") == "Dash":
                    continue
                pa, pb = pos[b.get("B")], pos[b.get("E")]
                pre_cov_lens.append(math.hypot(pb[0] - pa[0], pb[1] - pa[1]))

        # 应用 Wiley 样式（14.4 -> 17.0，1.1806x 放大）
        rep1 = apply_style_to_cdxml(exported_cdxml, "Wiley")
        out_root = ET.fromstring(extract_xml_header(rep1.cdxml)[1])
        self.assertEqual(out_root.get("BondLength"), "17")

        out_groups = out_root.find("page").findall("group")
        self.assertEqual(len(out_groups), 2)
        g1, g2 = out_groups[0], out_groups[1]

        # 1. 所有共价键按精确 17.0/14.4 比例缩放（常规键变为 17.0 pt，显式标号保护键同比例放大）
        cov_lens = []
        for frag in out_root.iter("fragment"):
            pos = {n.get("id"): [float(v) for v in n.get("p").split()[:2]] for n in frag.findall("n") if n.get("id") and n.get("p")}
            for b in frag.findall("b"):
                if b.get("Display") == "Dash":
                    continue
                pa, pb = pos[b.get("B")], pos[b.get("E")]
                cov_lens.append(math.hypot(pb[0] - pa[0], pb[1] - pa[1]))
        self.assertEqual(len(cov_lens), len(pre_cov_lens))
        self.assertTrue(cov_lens)
        normal_count = 0
        for pre_bl, post_bl in zip(pre_cov_lens, cov_lens):
            self.assertAlmostEqual(post_bl / pre_bl, 17.0 / 14.4, delta=0.015)
            if abs(pre_bl - 14.4) < 0.2:
                self.assertAlmostEqual(post_bl, 17.0, delta=0.15)
                normal_count += 1
        self.assertGreater(normal_count, 0)

        # 2. 伴生虚线 <arrow LineType="Dashed"> 同步放大 17.0/14.4，且端点距 HO/CH3/Br 净空 >= 3.0 pt
        dash_arrows = sorted(
            [a for a in g1.findall("arrow") if a.get("LineType") == "Dashed"],
            key=lambda a: float(a.get("Tail3D").split()[0]),
        )
        self.assertEqual(len(dash_arrows), 2)
        for pre_l, ar in zip(pre_dash_lens, dash_arrows):
            post_l = abs(float(ar.get("Head3D").split()[0]) - float(ar.get("Tail3D").split()[0]))
            self.assertAlmostEqual(post_l / pre_l, 17.0 / 14.4, delta=0.02)

        ts_frag = next(
            f for f in g1.findall("fragment")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_fragment" for ot in f.findall("objecttag"))
        )
        ox = next(float(n.get("p").split()[0]) for n in ts_frag.findall("n") if n.get("Element") == "8")
        cx = next(float(n.get("p").split()[0]) for n in ts_frag.findall("n") if (n.get("Element") or "6") == "6")
        brx = next(float(n.get("p").split()[0]) for n in ts_frag.findall("n") if n.get("Element") == "35")
        self.assertLess(ox, cx)
        self.assertLess(cx, brx)

        # 3. 左右两条 BracketType="Square" 同步外扩，完整包裹 TS 全部内容且与 ‡ / − 无碰撞
        sq_brackets = sorted(
            [g for g in g1.findall("graphic") if g.get("GraphicType") == "Bracket" and g.get("BracketType") == "Square"],
            key=lambda g: float(g.get("BoundingBox").split()[0]),
        )
        self.assertEqual(len(sq_brackets), 2)
        lb_bb = [float(v) for v in sq_brackets[0].get("BoundingBox").split()[:4]]
        rb_bb = [float(v) for v in sq_brackets[1].get("BoundingBox").split()[:4]]
        self.assertLess(lb_bb[0], ox - 3.62 - 2.0)
        self.assertGreater(rb_bb[0], brx + 6.66 + 2.0)
        self.assertGreater(rb_bb[0] - lb_bb[0], 75.0)
        # 确认左右括号朝向均保留（左括号 y0 < y1，右括号 y0 > y1）
        self.assertLess(lb_bb[1], lb_bb[3])
        self.assertGreater(rb_bb[1], rb_bb[3])

        ts_mark = next(
            t for t in g1.findall("t")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "ts_mark" for ot in t.findall("objecttag"))
        )
        bc_mark = next(
            t for t in g1.findall("t")
            if any(ot.get("Name") == MECH_TAG_NAME and ot.get("Value") == "bracket_charge" for ot in t.findall("objecttag"))
        )
        ts_mx = float(ts_mark.get("p").split()[0])
        bc_mx = float(bc_mark.get("p").split()[0])
        self.assertGreater(ts_mx, rb_bb[0] + 1.5)
        self.assertGreater(bc_mx, ts_mx + 5.0)

        # 4. "+" 号依然居中（偏差 <= 1.5 pt）
        frags_g1 = g1.findall("fragment")
        plus_xs = sorted(float(t.get("p").split()[0]) for t in g1.findall("t") if "".join(t.itertext()).strip() == "+")
        self.assertEqual(len(plus_xs), 2)
        cm_oh_x = next(float(g.get("BoundingBox").split()[0]) for g in frags_g1[0].findall("graphic") if g.get("SymbolType") == "CircleMinus")
        ch3br_cx = next(float(n.get("p").split()[0]) for n in frags_g1[1].findall("n") if n.get("Element") == "6")
        mid_reactants = ((cm_oh_x + 4.2) + (ch3br_cx - 15.84)) / 2.0
        self.assertLessEqual(abs(plus_xs[0] - mid_reactants), 2.5, (plus_xs[0], mid_reactants))

        # 5. 双面板垂直无重叠（间距 >= 24.0 pt）且左缘 >= 36.0 pt，再次应用 RSC 严格幂等
        g1_bb = element_bbox(g1)
        g2_bb = element_bbox(g2)
        self.assertIsNotNone(g1_bb)
        self.assertIsNotNone(g2_bb)
        self.assertGreaterEqual(g1_bb.left, 35.9)
        self.assertGreaterEqual(g2_bb.left, 35.9)
        self.assertGreaterEqual(g2_bb.top - g1_bb.bottom, 24.0, (g1_bb, g2_bb))

        rep2 = apply_style_to_cdxml(rep1.cdxml, "Wiley")
        out_root2 = ET.fromstring(extract_xml_header(rep2.cdxml)[1])
        self.assertEqual(
            [a.get("Head3D") for a in out_root.iter("arrow")],
            [a.get("Head3D") for a in out_root2.iter("arrow")],
        )
        self.assertEqual(
            [g.get("BoundingBox") for g in out_root.iter("graphic")],
            [g.get("BoundingBox") for g in out_root2.iter("graphic")],
        )

        # 6. DrawSession.apply_style 写入前自动扩页不裁切
        app = FakeApp(preload_cdxml=exported_cdxml, page=(540.0, 720.0))
        session = DrawSession(make_fake_port(app))
        s_rep = session.apply_style(StyleFormatIR(style="Wiley", scope="all"), get_style("Wiley"))
        self.assertGreater(s_rep.drawn, 0)
        self.assertGreaterEqual(app.docs[0].NumPagesWide, 2)

    def test_draw_mechanism_prepended_new_group_still_passes_selfcheck_3_of_3(self):
        """Round 2 DEFECT-02 回归：ChemDraw 导出多面板时若将 Turn 2 新 <group> 排在 Turn 1 旧 <group> 之前，mechanism_checker 仍精准命中 3/3 ok。"""
        from chemchat.driver.session import DrawSession

        p1_sc = _sn2_scheme()
        p2_sc = MechanismScheme(
            stages=[
                MechStageSpec("rad", "species", [_mech_unit("[CH3]", "CH3")], label="CH3•"),
                MechStageSpec(
                    "res",
                    "resonance",
                    [_mech_unit("CC(=O)[O-]", ""), _mech_unit("CC([O-])=O", "")],
                    label="Acetate",
                    bracket_charge="-",
                ),
            ],
            arrows=[MechArrowSpec("rad", "res")],
        )

        for strip_entity_value, ir_uid in ((False, "ir-2"), (True, "ir-2"), (False, "")):
            doc_p1 = plan_mechanism_layout(p1_sc, style="ACS 1996").cdxml
            # 给 Turn 1 赋予与 Turn 2 不冲突的真实 ChemDraw 风格高位 ID
            hdr, body1 = extract_xml_header(doc_p1)
            r1 = ET.fromstring(body1)
            for el in r1.iter():
                if el.get("id") and el.get("id").isdigit():
                    el.set("id", str(int(el.get("id")) + 5000))
                if el.tag == "b":
                    for ep in ("B", "E"):
                        if el.get(ep) and el.get(ep).isdigit():
                            el.set(ep, str(int(el.get(ep)) + 5000))
                elif el.tag == "represent" and el.get("object") and el.get("object").isdigit():
                    el.set("object", str(int(el.get("object")) + 5000))
            preload_p1 = hdr + ET.tostring(r1, encoding="unicode")

            app = FakeApp(preload_cdxml=preload_p1, page=(540.0, 720.0))
            base_port = make_fake_port(app)

            class _PrependExportPort:
                def __init__(self, inner):
                    self._inner = inner

                def __getattr__(self, name):
                    return getattr(self._inner, name)

                def export_cdxml(self) -> str:
                    xml = self._inner.export_cdxml()
                    root = ET.fromstring(extract_xml_header(xml)[1])
                    page = root.find("page")
                    top_gs = [c for c in page if c.tag == "group"]
                    if len(top_gs) >= 2:
                        # 模拟 ChemDraw 23.1.1 将新插入的 Turn 2 <group> 排在旧 Turn 1 <group> 之前
                        new_g = top_gs[-1]
                        page.remove(new_g)
                        if strip_entity_value:
                            for ot in new_g.iter("objecttag"):
                                if ot.get("Name") == "ChemChat_Entity":
                                    ot.attrib.pop("Value", None)
                        page.insert(0, new_g)
                    return ET.tostring(root, encoding="unicode")

            session = DrawSession(_PrependExportPort(base_port))
            rep = session.draw_mechanism(p2_sc, RenderOptions(style="ACS 1996"), ir_uid=ir_uid)
            self.assertEqual(len(rep.checks), 3, (strip_entity_value, ir_uid, rep.checks))
            self.assertEqual(
                [c["status"] for c in rep.checks],
                ["ok", "ok", "ok"],
                (strip_entity_value, ir_uid, rep.checks),
            )


if __name__ == "__main__":
    unittest.main()
