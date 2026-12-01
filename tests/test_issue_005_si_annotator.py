"""ISSUE-005 SI 理化性质一键标注（SI Property Annotator）离线回归测试。"""
from __future__ import annotations

import json
import pathlib
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

from rdkit import Chem

from chemchat import agent
from chemchat.driver.session import DrawSession
from chemchat.ir import IRValidationError, PropertiesIR, properties_from_plan
from chemchat.properties import (
    ELECTRON_MASS,
    SI_TAG_NAME,
    annotate_cdxml,
    compute_hrms,
    compute_masses_from_mol,
    format_properties_table,
    hill_formula_parts,
)
from chemchat.runner import Runner
from chemchat.style_apply import STANDARD_CDXML_HEADER, extract_xml_header, max_numeric_id, parse_floats
from chemchat.ui.controller import PanelController, format_result
from tests.fakecom import FakeApp
from tests.helpers import FakeView, SyncThread, make_fake_port


def _wrap_cdxml(
    inner: str,
    *,
    header: str = STANDARD_CDXML_HEADER,
    root_attrs: str = 'BondLength="14.4" LabelFont="3" CaptionFont="3" CaptionSize="10"',
) -> str:
    return f'{header}<CDXML {root_attrs}><page id="1" BoundingBox="0 0 540 720">{inner}</page></CDXML>'


def _mol_to_cdxml_fragment(
    smiles: str,
    *,
    frag_id: str = "10",
    start_id: int = 11,
    offset_x: float = 120.0,
    offset_y: float = 120.0,
    caption: str = "",
) -> str:
    """用 RDKit 生成确定性的单片段 CDXML（纯离线），可选附带名称标题 <t>。"""
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    AllChem.Compute2DCoords(mol)
    conf = mol.GetConformer()
    scale = 14.4 / 1.5
    nid = start_id
    atom_ids: dict[int, str] = {}
    parts = [f'<fragment id="{frag_id}">']
    xs, ys = [], []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        pos = conf.GetAtomPosition(idx)
        x = offset_x + pos.x * scale
        y = offset_y - pos.y * scale
        xs.append(x)
        ys.append(y)
        aid = str(nid)
        nid += 1
        atom_ids[idx] = aid
        attrs = [f'id="{aid}"', f'p="{x:.2f} {y:.2f}"']
        z = atom.GetAtomicNum()
        if z != 6:
            attrs.append(f'Element="{z}"')
        chg = atom.GetFormalCharge()
        if chg:
            attrs.append(f'Charge="{chg}"')
        iso = atom.GetIsotope()
        if iso:
            attrs.append(f'Isotope="{iso}"')
        parts.append("<n " + " ".join(attrs) + "/>")
    for bond in mol.GetBonds():
        bid = str(nid)
        nid += 1
        bt = bond.GetBondType()
        order = "1"
        if bt == Chem.BondType.DOUBLE:
            order = "2"
        elif bt == Chem.BondType.TRIPLE:
            order = "3"
        elif bt == Chem.BondType.AROMATIC:
            order = "1.5"
        parts.append(
            f'<b id="{bid}" B="{atom_ids[bond.GetBeginAtomIdx()]}" '
            f'E="{atom_ids[bond.GetEndAtomIdx()]}" Order="{order}"/>'
        )
    parts.append("</fragment>")
    if caption:
        cx = sum(xs) / len(xs)
        cy = max(ys) + 16.0
        tid = str(nid)
        parts.append(
            f'<t id="{tid}" p="{cx:.2f} {cy:.2f}" Justification="Center">'
            f'<s font="3" size="10" face="0">{caption}</s></t>'
        )
    return "".join(parts)


class TestChemicalCalculations(unittest.TestCase):
    def test_hill_system_ordering_and_runs(self):
        # 含碳：C -> H -> 其余字母序
        p1, r1, l1 = hill_formula_parts({"Cl": 3, "H": 1, "C": 1})
        self.assertEqual(p1, "CHCl3")
        self.assertEqual(r1, [("C", 0), ("H", 0), ("Cl", 0), ("3", 32)])
        self.assertEqual(l1, r"\mathrm{CHCl_{3}}")

        # 无碳：全元素字母序 (H2O4S)
        p2, r2, l2 = hill_formula_parts({"S": 1, "O": 4, "H": 2})
        self.assertEqual(p2, "H2O4S")
        self.assertEqual(r2, [("H", 0), ("2", 32), ("O", 0), ("4", 32), ("S", 0)])
        self.assertEqual(l2, r"\mathrm{H_{2}O_{4}S}")

        # 氘代苯 C6D6 & 带电离子
        p3, r3, l3 = hill_formula_parts({"C": 6, "D": 6}, charge=1)
        self.assertEqual(p3, "C6D6+")
        self.assertEqual(r3[-1], ("+", 64))
        self.assertEqual(l3, r"\mathrm{C_{6}D_{6}^{+}}")

    def test_caffeine_reference_values_and_electron_mass_correction(self):
        # Caffeine: C8H10N4O2
        caffeine = Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
        counts, mw, atoms_mono, exact_mass, q = compute_masses_from_mol(caffeine)
        self.assertEqual(q, 0)
        self.assertEqual(counts, {"C": 8, "H": 10, "N": 4, "O": 2})
        self.assertAlmostEqual(mw, 194.19, places=2)
        self.assertAlmostEqual(exact_mass, 194.0804, places=4)

        hrms = compute_hrms(
            counts,
            atoms_mono,
            q,
            ["[M+H]+", "[M+Na]+", "[M+K]+", "[M+NH4]+", "[M-H]-"],
        )
        by_adduct = {h.adduct: h for h in hrms}
        self.assertAlmostEqual(by_adduct["[M+H]+"].mz, 195.0877, places=4)
        self.assertAlmostEqual(by_adduct["[M+Na]+"].mz, 217.0696, places=4)
        self.assertAlmostEqual(by_adduct["[M+K]+"].mz, 233.0435, places=4)
        self.assertAlmostEqual(by_adduct["[M+NH4]+"].mz, 212.1142, places=4)
        self.assertAlmostEqual(by_adduct["[M-H]-"].mz, 193.0731, places=4)

        # 验证电子质量修正方向与幅度（+1 离子扣除 m_e，-1 离子加上 m_e）
        no_e_mh = atoms_mono + 1.0078250322
        self.assertAlmostEqual(no_e_mh - by_adduct["[M+H]+"].mz, ELECTRON_MASS, places=6)
        no_e_m_minus_h = atoms_mono - 1.0078250322
        self.assertAlmostEqual(by_adduct["[M-H]-"].mz - no_e_m_minus_h, ELECTRON_MASS, places=6)

    def test_charged_species_and_missing_h_adduct_skip(self):
        # 固有带电季铵盐 Me4N+ (C4H12N+)
        quat = Chem.MolFromSmiles("C[N+](C)(C)C")
        counts, mw, atoms_mono, exact_mass, q = compute_masses_from_mol(quat)
        self.assertEqual(q, 1)
        hrms = compute_hrms(counts, atoms_mono, q, ["[M+H]+", "[M+Na]+"])
        self.assertEqual(len(hrms), 1)
        self.assertEqual(hrms[0].adduct, "[M]+")
        self.assertAlmostEqual(hrms[0].mz, exact_mass, places=6)

        # CCl4 无 H，[M-H]- 应被优雅跳过
        ccl4 = Chem.MolFromSmiles("ClC(Cl)(Cl)Cl")
        c2, _, am2, _, q2 = compute_masses_from_mol(ccl4)
        h2 = compute_hrms(c2, am2, q2, ["[M-H]-", "[M+Cl]-"])
        self.assertEqual([x.adduct for x in h2], ["[M+Cl]-"])


class TestDOMAnnotationAndDeduplication(unittest.TestCase):
    def test_dom_redlines_id_allocation_and_idempotent_dedup(self):
        frag_xml = _mol_to_cdxml_fragment("Cn1cnc2c1c(=O)n(C)c(=O)n2C", frag_id="10", start_id=11, caption="Caffeine")
        # 注入自定义未知属性和原有非 SI objecttag，及自定义 DOCTYPE 头
        custom_header = '<?xml version="1.0" encoding="UTF-8" ?>\n<!DOCTYPE CDXML SYSTEM "http://example.com/custom.dtd" >\n'
        cdxml = _wrap_cdxml(
            f'<group id="5" CustomAttr="keep-me">{frag_xml}'
            '<objecttag id="90" TagType="String" Name="UserCustomTag" Value="abc"/>'
            '</group>',
            header=custom_header,
        )
        old_max = max_numeric_id(ET.fromstring(extract_xml_header(cdxml)[1]))

        rep1 = annotate_cdxml(cdxml, PropertiesIR(scope="all", adducts=["[M+H]+", "[M+Na]+"]))
        self.assertEqual(rep1.annotated, 1)
        self.assertEqual(rep1.replaced, 0)
        hdr1, body1 = extract_xml_header(rep1.cdxml)
        self.assertIn("custom.dtd", hdr1)

        root1 = ET.fromstring(body1)
        grp1 = root1.find(".//group[@id='5']")
        self.assertEqual(grp1.get("CustomAttr"), "keep-me")
        self.assertIsNotNone(grp1.find("./objecttag[@Name='UserCustomTag']"))

        si_tags1 = [t for t in root1.iter("t") if t.find(f"./objecttag[@Name='{SI_TAG_NAME}']") is not None]
        self.assertEqual(len(si_tags1), 1)
        t_el1 = si_tags1[0]
        tid1 = int(t_el1.get("id"))
        ot_id1 = int(t_el1.find(f"./objecttag[@Name='{SI_TAG_NAME}']").get("id"))
        self.assertEqual(tid1, old_max + 1)
        self.assertEqual(ot_id1, old_max + 2)
        self.assertEqual(t_el1.find(f"./objecttag[@Name='{SI_TAG_NAME}']").get("Value"), "frag:10")
        # 确认下标 face=32 与上标 face=64 存在
        faces = {s.get("face") for s in t_el1.findall("s")}
        self.assertIn("32", faces)
        self.assertIn("64", faces)
        # 左边界 Clamp >= 36.0
        bb1 = parse_floats(t_el1.get("BoundingBox"), 4)
        self.assertIsNotNone(bb1)
        self.assertGreaterEqual(bb1[0], 36.0 - 0.01)

        # 模拟用户拖动该标注框位置 p，再次标注应原地替换，保留 id 与用户拖动的 p
        t_el1.set("p", "250.00 310.00")
        dragged_cdxml = custom_header + ET.tostring(root1, encoding="unicode")
        rep2 = annotate_cdxml(dragged_cdxml, PropertiesIR(scope="all", adducts=["[M+K]+"]))
        self.assertEqual(rep2.annotated, 0)
        self.assertEqual(rep2.replaced, 1)

        root2 = ET.fromstring(extract_xml_header(rep2.cdxml)[1])
        si_tags2 = [t for t in root2.iter("t") if t.find(f"./objecttag[@Name='{SI_TAG_NAME}']") is not None]
        self.assertEqual(len(si_tags2), 1)
        self.assertEqual(int(si_tags2[0].get("id")), tid1)
        self.assertEqual(si_tags2[0].get("p"), "250.00 310.00")
        self.assertIn("[M+K]", "".join(si_tags2[0].itertext()))

    def test_geometry_fallback_after_chemdraw_renumbering(self):
        frag_xml = _mol_to_cdxml_fragment("CCO", frag_id="10", start_id=11)
        cdxml1 = _wrap_cdxml(frag_xml)
        rep1 = annotate_cdxml(cdxml1, PropertiesIR(scope="all"))
        self.assertEqual(rep1.annotated, 1)

        # 模拟 ChemDraw 写回后将 fragment id 从 10 改为 999
        root = ET.fromstring(extract_xml_header(rep1.cdxml)[1])
        frag = root.find(".//fragment[@id='10']")
        frag.set("id", "999")
        renumbered_cdxml = STANDARD_CDXML_HEADER + ET.tostring(root, encoding="unicode")

        rep2 = annotate_cdxml(renumbered_cdxml, PropertiesIR(scope="all", adducts=["[M+Na]+"]))
        self.assertEqual(rep2.annotated, 0)
        self.assertEqual(rep2.replaced, 1)
        root2 = ET.fromstring(extract_xml_header(rep2.cdxml)[1])
        si_tags = [t for t in root2.iter("t") if t.find(f"./objecttag[@Name='{SI_TAG_NAME}']") is not None]
        self.assertEqual(len(si_tags), 1)
        self.assertEqual(si_tags[0].find(f"./objecttag[@Name='{SI_TAG_NAME}']").get("Value"), "frag:999")

    def test_selection_mode_preserves_root_and_unselected_fragments(self):
        f1 = _mol_to_cdxml_fragment("c1ccccc1", frag_id="10", start_id=11, offset_x=100.0, caption="Benzene")
        f2 = _mol_to_cdxml_fragment("CCO", frag_id="50", start_id=51, offset_x=300.0, caption="Ethanol")
        cdxml = _wrap_cdxml(f1 + f2, root_attrs='BondLength="14.4" CaptionFont="3" CaptionSize="10" CustomRoot="ok"')
        sel_xml = f'<CDXML><page id="1">{f2}</page></CDXML>'

        rep = annotate_cdxml(cdxml, PropertiesIR(scope="selection"), selection_cdxml=sel_xml)
        self.assertEqual(rep.scope_applied, "selection")
        self.assertEqual(len(rep.results), 1)
        self.assertEqual(rep.results[0].frag_id, "50")

        root = ET.fromstring(extract_xml_header(rep.cdxml)[1])
        self.assertEqual(root.get("CustomRoot"), "ok")
        self.assertEqual(root.get("BondLength"), "14.4")
        si_tags = [t for t in root.iter("t") if t.find(f"./objecttag[@Name='{SI_TAG_NAME}']") is not None]
        self.assertEqual(len(si_tags), 1)
        self.assertEqual(si_tags[0].find(f"./objecttag[@Name='{SI_TAG_NAME}']").get("Value"), "frag:50")


class TestSkipAndNicknameExpansion(unittest.TestCase):
    def test_skip_r_group_ar_and_polymer_brackets(self):
        r_frag = (
            '<fragment id="10">'
            '<n id="11" p="100 100"/>'
            '<n id="12" p="114 100" NodeType="GenericNickname" GenericNickname="R1"><t id="13" p="114 100"><s font="3" size="10">R1</s></t></n>'
            '<b id="14" B="11" E="12" Order="1"/>'
            '</fragment>'
        )
        ar_frag = (
            '<fragment id="20">'
            '<n id="21" p="200 100"/>'
            '<n id="22" p="214 100"><t id="23" p="214 100"><s font="3" size="10">Ar</s></t></n>'
            '<b id="24" B="21" E="22" Order="1"/>'
            '</fragment>'
        )
        poly_frag = (
            '<fragment id="30">'
            '<n id="31" p="300 100"/><n id="32" p="314 100"/>'
            '<b id="33" B="31" E="32" Order="1"/>'
            '</fragment>'
            '<bracketedgroup id="34" BracketedObjectIDs="30 31 32"/>'
        )
        cdxml = _wrap_cdxml(r_frag + ar_frag + poly_frag)
        rep = annotate_cdxml(cdxml, PropertiesIR(scope="all"))
        self.assertEqual(len(rep.results), 0)
        self.assertEqual(len(rep.skipped), 3)
        self.assertEqual(rep.annotated, 0)
        self.assertEqual(rep.cdxml, cdxml)

    def test_expand_nested_ome_nickname(self):
        # 苯甲醚：苯环连一个含嵌套 <fragment> 的 OMe Nickname
        benz_with_ome = (
            '<fragment id="10">'
            '<n id="11" p="100 100"/><n id="12" p="114 100"/><n id="13" p="121 112"/>'
            '<n id="14" p="114 124"/><n id="15" p="100 124"/><n id="16" p="93 112"/>'
            '<n id="17" p="128 100" NodeType="Nickname">'
            '  <fragment id="18">'
            '    <n id="19" p="128 100" Element="8"/>'
            '    <n id="20" p="142 100"/>'
            '    <n id="21" p="120 100" Element="0" NodeType="ExternalConnectionPoint"/>'
            '    <b id="22" B="21" E="19" Order="1"/>'
            '    <b id="23" B="19" E="20" Order="1"/>'
            '  </fragment>'
            '</n>'
            '<b id="31" B="11" E="12" Order="1.5"/><b id="32" B="12" E="13" Order="1.5"/>'
            '<b id="33" B="13" E="14" Order="1.5"/><b id="34" B="14" E="15" Order="1.5"/>'
            '<b id="35" B="15" E="16" Order="1.5"/><b id="36" B="16" E="11" Order="1.5"/>'
            '<b id="37" B="12" E="17" Order="1"/>'
            '</fragment>'
        )
        rep = annotate_cdxml(_wrap_cdxml(benz_with_ome), PropertiesIR(scope="all"))
        self.assertEqual(len(rep.results), 1)
        self.assertEqual(rep.results[0].formula_plain, "C7H8O")
        self.assertAlmostEqual(rep.results[0].exact_mass, 108.0575, places=4)


class TestTableIRAndIntegration(unittest.TestCase):
    def test_markdown_table_latex_and_plain_with_iupac(self):
        cdxml = _wrap_cdxml(_mol_to_cdxml_fragment("CCO", frag_id="10", start_id=11, caption="Compound 1a"))
        rep_latex = annotate_cdxml(
            cdxml,
            PropertiesIR(scope="all", fields=["formula", "mw", "exact_mass", "hrms", "iupac"], table_format="latex"),
            iupac_resolver=lambda smi: "ethanol",
        )
        self.assertIn(r"$\mathrm{C_{2}H_{6}O}$", rep_latex.markdown_table)
        self.assertIn("ethanol", rep_latex.markdown_table)
        self.assertIn("Compound 1a", rep_latex.markdown_table)

        table_plain = format_properties_table(
            rep_latex.results,
            ["formula", "mw", "exact_mass", "hrms"],
            ["[M+H]+"],
            table_format="plain",
        )
        self.assertNotIn(r"\mathrm", table_plain)
        self.assertIn("C2H6O", table_plain)

    def test_properties_ir_validation_and_roundtrip(self):
        ir = PropertiesIR.from_dict({
            "scope": "SELECTION",
            "fields": ["Formula", "MW", "HRMS", "formula"],
            "adducts": ["M+H", "[M+Na]+", "m-h"],
            "ion_source": "ESI-TOF",
            "annotate": False,
            "table_format": "word",
        })
        self.assertEqual(ir.scope, "selection")
        self.assertEqual(ir.fields, ["formula", "mw", "hrms"])
        self.assertEqual(ir.adducts, ["[M+H]+", "[M+Na]+", "[M-H]-"])
        self.assertEqual(ir.table_format, "plain")
        self.assertFalse(ir.annotate)

        roundtrip = properties_from_plan({"action": "annotate_properties", "annotate_properties": ir.to_dict()})
        self.assertEqual(roundtrip, ir)

        with self.assertRaises(IRValidationError):
            PropertiesIR.from_dict({"adducts": ["[M+Fe]+"]})
        with self.assertRaises(IRValidationError):
            PropertiesIR.from_dict({"fields": ["unknown"]})

    def test_agent_plan_routes_to_annotate_properties(self):
        def fake_chat(messages, api_key, model, tools):
            return {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_prop_1",
                            "function": {
                                "name": "annotate_properties",
                                "arguments": json.dumps({
                                    "scope": "all",
                                    "adducts": ["[M+H]+", "[M+Na]+"],
                                    "notes": "已标注理化性质",
                                }),
                            },
                        }],
                    }
                }]
            }

        res = agent.plan("标注画布分子的分子量和 HRMS", "sk-test", chat_fn=fake_chat)
        self.assertEqual(res["plan"]["action"], "annotate_properties")
        self.assertEqual(res["plan"]["annotate_properties"]["adducts"], ["[M+H]+", "[M+Na]+"])

    def test_session_and_controller_undo_atomicity(self):
        # 1. 空画布 / annotate=False 不调 restore_snapshot、不入撤销栈
        empty_app = FakeApp()
        empty_rep = DrawSession(make_fake_port(empty_app)).annotate_properties(PropertiesIR(scope="all"))
        self.assertIsNone(empty_rep.snapshot)
        self.assertTrue(empty_rep.warnings)

        preload = _wrap_cdxml(_mol_to_cdxml_fragment("CCO", frag_id="10", start_id=11, caption="EtOH"))
        app = FakeApp(preload_cdxml=preload)

        def runner_factory(cfg, emit):
            return Runner(
                cfg,
                port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, key, model, log=None, **kw: {
                    "text": "",
                    "plan": {
                        "action": "annotate_properties",
                        "annotate_properties": {
                            "scope": "all",
                            "annotate": "不写画布" not in req,
                        },
                    },
                },
                emit=emit,
            )

        view = FakeView()
        ctrl = PanelController(view, {"api_key": "sk-test"}, runner_factory=runner_factory, thread_factory=SyncThread)

        with mock.patch.object(pathlib.Path, "write_text", return_value=0), mock.patch.object(pathlib.Path, "mkdir"):
            # 仅出表，不写画布
            ctrl.submit("仅生成 SI 表格不写画布")
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 0)
            self.assertIn("C_{2}H_{6}O", ctrl.last_markdown_table)
            self.assertEqual(format_result(ctrl.last_result)[1], "info")

            # 写回画布：压栈 1 条，单次 undo 完整恢复
            before_xml = app.ActiveDocument._export()
            self.assertNotIn(SI_TAG_NAME, before_xml)
            ctrl.submit("一键标注理化性质")
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 1)
            self.assertIn(SI_TAG_NAME, app.ActiveDocument._export())

            ctrl.undo()
            ctrl.pump()
            self.assertEqual(len(ctrl.undo_stack), 0)
            self.assertNotIn(SI_TAG_NAME, app.ActiveDocument._export())


if __name__ == "__main__":
    unittest.main()
