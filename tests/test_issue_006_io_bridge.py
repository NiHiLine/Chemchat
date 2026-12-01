"""ISSUE-006 多源化学格式双向打通（Import & Export Bridge）离线回归测试。"""
from __future__ import annotations

import datetime
import json
import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

from rdkit import Chem

from chemchat import agent
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict
from chemchat.io_bridge import (
    detect_format,
    embed_3d,
    enrich_pathway_with_text,
    export_from_cdxml,
    extract_conditions,
    format_export_report,
    format_import_report,
    iupac_name,
    load_import_source,
    mol_identifiers,
    parse_structures,
)
from chemchat.ir import (
    ExportIR,
    IRValidationError,
    ImportIR,
    ReactionPathwayIR,
    export_from_plan,
    import_from_plan,
)
from chemchat.properties import fragment_to_mol
from chemchat.runner import Runner
from chemchat.selfcheck import cdxml_to_mols
from tests.fakecom import FakeApp
from tests.helpers import make_fake_port


def _canon(smi: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smi), isomericSmiles=True, canonical=True)


class TestImportParsing(unittest.TestCase):
    def test_mixed_smiles_and_inchi_line_numbers(self) -> None:
        text = (
            "# comment line\n"
            "CCO ethanol\n"
            "INVALID_SMILES_XXX\n"
            "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3\n"
            "C[C@H](N)C(=O)O\n"
            "InChI=1S/BAD_INCHI\n"
        )
        res = parse_structures(text, fmt="auto")
        self.assertEqual(len(res.rows), 3)
        self.assertEqual(len(res.errors), 2)
        self.assertEqual([e.line_no for e in res.errors], [3, 6])
        self.assertEqual(res.rows[0].name, "ethanol")
        self.assertEqual(res.rows[2].smiles, _canon("C[C@H](N)C(=O)O"))
        rep = format_import_report(res)
        self.assertIn("成功 3 条 / 失败 2 条", rep)
        self.assertIn("第 3 行", rep)
        self.assertIn("第 6 行", rep)

    def test_csv_with_quoted_comma_and_name_only(self) -> None:
        text = (
            'smiles,name,label\n'
            '"CC(=O)O","acetic acid, glacial",1a\n'
            'BAD_SMI,broken,1b\n'
            ',aspirin,1c\n'
        )
        self.assertEqual(detect_format(text), "csv")
        res = parse_structures(text, fmt="auto")
        self.assertEqual(res.fmt, "csv")
        self.assertEqual(len(res.rows), 2)
        self.assertEqual(len(res.errors), 1)
        self.assertEqual(res.errors[0].line_no, 3)
        self.assertEqual(res.rows[0].name, "acetic acid, glacial")
        self.assertEqual(res.rows[0].label, "1a")
        self.assertEqual(res.rows[1].smiles, "")
        self.assertEqual(res.rows[1].name, "aspirin")

    def test_tsv_and_all_invalid(self) -> None:
        tsv = "SMILES\tLabel\nc1ccccc1\tPhH\nC1CC\tbad\n"
        self.assertEqual(detect_format(tsv), "tsv")
        res = parse_structures(tsv, fmt="auto")
        self.assertEqual(len(res.rows), 1)
        self.assertEqual(res.rows[0].label, "PhH")
        self.assertEqual(res.errors[0].line_no, 3)

        bad_only = "NOT_A_SMILES\nC(C(C\n"
        res2 = parse_structures(bad_only)
        self.assertEqual(res2.rows, [])
        self.assertEqual(len(res2.errors), 2)

    def test_load_import_source_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "batch.tsv"
            p.write_text("smiles\tlabel\nCCO\tEtOH\n", encoding="utf-8")
            ir = ImportIR(source="file", path=str(p))
            ir.validate()
            content, fmt = load_import_source(ir)
            self.assertEqual(fmt, "tsv")
            self.assertIn("CCO", content)

        missing = ImportIR(source="file", path=r"W:\definitely_missing_12345.csv")
        missing.validate()
        with self.assertRaises(IRValidationError):
            load_import_source(missing)


class TestStereoPreservation(unittest.TestCase):
    def test_cdxml_roundtrip_preserves_rs_and_ez(self) -> None:
        cases = [
            ("L-Ala", "C[C@H](N)C(=O)O"),
            ("D-Ala", "C[C@@H](N)C(=O)O"),
            ("E-butene", "C/C=C/C"),
            ("Z-butene", "C/C=C\\C"),
            ("trans-ring", "O[C@H]1CC[C@@H](C)CC1"),
        ]
        mols_2d = [depict(smi, name).mol2d for name, smi in cases]
        xml, _ = build_cdxml(mols_2d)
        parsed = cdxml_to_mols(xml)
        self.assertEqual(len(parsed), len(cases))
        for (name, expected_smi), (_fid, mol, reason) in zip(cases, parsed):
            self.assertIsNone(reason, msg=name)
            self.assertIsNotNone(mol, msg=name)
            got_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
            self.assertEqual(got_smi, _canon(expected_smi), msg=f"{name}: {got_smi} != {_canon(expected_smi)}")

    def test_nickname_adjacent_to_chiral_center_preserves_stereo(self) -> None:
        frag_xml = """
        <fragment id="10">
          <n id="11" p="100.0 100.0" Element="6"/>
          <n id="12" p="114.4 100.0" Element="6"/>
          <n id="13" p="100.0 85.6" Element="9"/>
          <n id="14" p="90.0 110.0" NodeType="Nickname"><t><s font="3" size="10">OMe</s></t></n>
          <n id="15" p="110.0 110.0" Element="17"/>
          <b id="21" B="11" E="12"/>
          <b id="22" B="11" E="13"/>
          <b id="23" B="11" E="14" Display="WedgeBegin"/>
          <b id="24" B="11" E="15" Display="WedgedHashBegin"/>
        </fragment>
        """
        frag = ET.fromstring(frag_xml)
        mol_no_stereo, r0 = fragment_to_mol(frag, keep_stereo=False)
        self.assertIsNone(r0)
        self.assertEqual(Chem.MolToSmiles(mol_no_stereo, isomericSmiles=True), "CO[C](C)(F)Cl".replace("[C]", "C"))

        mol_stereo, r1 = fragment_to_mol(frag, keep_stereo=True)
        self.assertIsNone(r1)
        smi_stereo = Chem.MolToSmiles(mol_stereo, isomericSmiles=True)
        self.assertTrue("@" in smi_stereo, msg=f"应保留手性标记: {smi_stereo}")


class TestExportAnd3D(unittest.TestCase):
    def test_embed_3d_mmff_and_uff_stereo_preserved(self) -> None:
        for smi in ("C[C@H](N)C(=O)O", "C/C=C/C", "C/C=C\\C"):
            mol = Chem.MolFromSmiles(smi)
            mol3d_auto, ff_auto = embed_3d(mol, force_field="auto", include_h=True)
            self.assertEqual(ff_auto, "MMFF94")
            self.assertEqual(mol3d_auto.GetNumConformers(), 1)
            self.assertTrue(mol3d_auto.GetConformer().Is3D())

            check = Chem.Mol(mol3d_auto)
            Chem.AssignStereochemistryFrom3D(check)
            self.assertEqual(_canon(Chem.MolToSmiles(Chem.RemoveHs(check))), _canon(smi))

            mol3d_uff, ff_uff = embed_3d(mol, force_field="uff", include_h=True)
            self.assertEqual(ff_uff, "UFF")
            xyz = Chem.MolToXYZBlock(mol3d_uff)
            first_line = int(xyz.splitlines()[0].strip())
            self.assertEqual(first_line, mol3d_uff.GetNumAtoms())

    def test_embed_3d_reproducible_with_fixed_seed(self) -> None:
        mol = Chem.MolFromSmiles("C[C@H](N)C(=O)O")
        m1, _ = embed_3d(mol, seed=12345)
        m2, _ = embed_3d(mol, seed=12345)
        self.assertEqual(Chem.MolToXYZBlock(m1), Chem.MolToXYZBlock(m2))

    def test_export_from_cdxml_files_and_skipped_and_offline_iupac(self) -> None:
        mols_2d = [depict("C[C@H](N)C(=O)O", "L-Ala").mol2d, depict("CC(C)O", "iPrOH").mol2d]
        xml, _ = build_cdxml(mols_2d)
        # 在文档里注入一个含 R 取代基的 fragment 以测试 skipped
        root = ET.fromstring(xml)
        page = root.find("page")
        r_frag = ET.SubElement(page, "fragment", {"id": "999"})
        ET.SubElement(r_frag, "n", {"id": "998", "p": "50 50", "NodeType": "GenericNickname", "GenericNickname": "R"})
        xml_with_r = ET.tostring(root, encoding="unicode")

        with tempfile.TemporaryDirectory() as td:
            ir = ExportIR(
                scope="all",
                formats=["smiles", "inchi", "inchikey", "iupac", "svg", "mol", "sdf", "xyz"],
                out_dir=td,
            )
            ir.validate()
            rep = export_from_cdxml(
                xml_with_r,
                ir,
                fetch_name=lambda s: "L-alanine" if "N" in s else (_ for _ in ()).throw(OSError("offline")),
                now=datetime.datetime(2026, 12, 1, 10, 0, 0),
            )
            self.assertEqual(len(rep.entries), 2)
            self.assertEqual(len(rep.skipped), 1)
            self.assertEqual(rep.entries[0].iupac, "L-alanine")
            self.assertIn("不可用", rep.entries[1].iupac)
            self.assertTrue(pathlib.Path(rep.sdf_path).exists())
            sdf_text = pathlib.Path(rep.sdf_path).read_text(encoding="utf-8")
            self.assertIn("InChIKey", sdf_text)
            for ext in ("svg", "mol", "xyz"):
                self.assertTrue(pathlib.Path(rep.entries[0].files[ext]).exists())
            text_rep = format_export_report(rep, ir.formats)
            self.assertIn("SMILES:", text_rep)
            self.assertIn("已跳过片段", text_rep)

    def test_text_only_export_creates_no_directory_and_unassigned_chiral_warns(self) -> None:
        mols_2d = [depict("CC(N)C(=O)O", "DL-Ala").mol2d]
        xml, _ = build_cdxml(mols_2d)
        ir = ExportIR(scope="all", formats=["smiles", "inchikey"])
        ir.validate()
        rep = export_from_cdxml(xml, ir)
        self.assertEqual(rep.out_dir, "")
        self.assertEqual(len(rep.entries), 1)
        self.assertTrue(any("未指定立体中心" in w for w in rep.warnings))
        ids = mol_identifiers(Chem.MolFromSmiles("CCO"))
        self.assertTrue(ids["inchi"].startswith("InChI="))
        self.assertEqual(len(ids["inchikey"]), 27)
        self.assertIn("不可用", iupac_name("CCO", fetch=lambda _: None))


class TestExperimentalExtraction(unittest.TestCase):
    def test_extract_conditions_and_enrich_without_overwrite(self) -> None:
        para = (
            "To a solution of benzaldehyde in dry THF (10 mL) under N2 atmosphere was added NaBH4 "
            "at 0 °C. The mixture was stirred for 2 h to afford benzyl alcohol in 85% yield."
        )
        cond = extract_conditions(para)
        self.assertEqual(cond["temperature"], "0 °C")
        self.assertEqual(cond["time"], "2 h")
        self.assertIn("THF", cond["solvents"])
        self.assertEqual(cond["atmosphere"], "N2")
        self.assertEqual(cond["yield_text"], "85%")

        ir = ReactionPathwayIR.from_dict({
            "steps": [{
                "reactants": [{"name": "benzaldehyde"}],
                "products": [{"name": "benzyl alcohol"}],
                "reagents_above": ["NaBH4"],
                "conditions_below": ["THF"],
                "yield": "90%",
            }]
        })
        enrich_pathway_with_text(ir, para)
        st = ir.steps[0]
        # 不覆盖已有 yield，不重复 THF，补齐 0 °C / 2 h / N2
        self.assertEqual(st.yield_text, "90%")
        self.assertEqual(sum(1 for c in st.conditions_below if c.lower() == "thf"), 1)
        self.assertIn("0 °C", st.conditions_below)
        self.assertIn("2 h", st.conditions_below)
        self.assertIn("N2", st.conditions_below)


class TestIRAgentAndRunner(unittest.TestCase):
    def test_ir_validation_and_from_plan(self) -> None:
        with self.assertRaises(IRValidationError):
            ImportIR(source="text", content="").validate()
        with self.assertRaises(IRValidationError):
            ImportIR(source="file", path="").validate()
        with self.assertRaises(IRValidationError):
            ImportIR(format="mol2", content="CCO").validate()
        with self.assertRaises(IRValidationError):
            ExportIR(formats=["unknown"]).validate()
        with self.assertRaises(IRValidationError):
            ExportIR(force_field="amber").validate()

        imp = import_from_plan({"action": "import_structures", "content": "CCO\nc1ccccc1"})
        self.assertIsNotNone(imp)
        self.assertEqual(imp.source, "text")
        exp = export_from_plan({"export_structures": {"scope": "selection", "formats": ["smiles", "xyz"]}})
        self.assertIsNotNone(exp)
        self.assertEqual(exp.scope, "selection")

    def test_agent_tool_mapping(self) -> None:
        def _fake_chat(call_payload):
            def fn(msgs, k, m, tls):
                return {
                    "choices": [{
                        "message": {
                            "content": "",
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": call_payload[0],
                                    "arguments": json.dumps(call_payload[1]),
                                },
                            }],
                        }
                    }]
                }
            return fn

        res1 = agent.plan("import", "k", "m", chat_fn=_fake_chat(("import_structures", {
            "source": "text", "content": "CCO\nBAD", "kind": "structures",
        })))
        self.assertEqual(res1["plan"]["action"], "import_structures")

        res2 = agent.plan("exp", "k", "m", chat_fn=_fake_chat(("import_structures", {
            "kind": "experimental",
            "content": "Stirred in THF at rt for 2 h (80% yield).",
            "reaction_steps": [{"reactants": [{"name": "benzaldehyde"}], "products": [{"name": "benzyl alcohol"}]}],
        })))
        self.assertIn("reaction_steps", res2["plan"])
        self.assertIn("experimental_text", res2["plan"])

        res3 = agent.plan("export", "k", "m", chat_fn=_fake_chat(("export_structures", {
            "scope": "selection", "formats": ["smiles", "xyz"],
        })))
        self.assertEqual(res3["plan"]["action"], "export_structures")

    def test_runner_import_partial_and_all_invalid_and_readonly_export(self) -> None:
        app = FakeApp()
        port_factory = lambda: make_fake_port(app)

        # 1. 全部非法：不写画布、不入撤销栈
        def plan_bad(req, key, model, **_kw):
            return {"text": "", "plan": {"action": "import_structures", "import_structures": {"content": "XXX\nYYY"}}}

        r = Runner(cfg={"style": "ACS 1996"}, port_factory=port_factory, plan_fn=plan_bad)
        res_bad = r.run("导入", "k")
        self.assertFalse(res_bad.ok)
        self.assertIsNone(r.last_snapshot)

        # 2. 混合合法与非法：写入合法结构，warnings 包含行号
        def plan_mix(req, key, model, **_kw):
            return {"text": "", "plan": {"action": "import_structures", "import_structures": {"content": "CCO\nBAD_ROW\nc1ccccc1"}}}

        r2 = Runner(cfg={"style": "ACS 1996"}, port_factory=port_factory, plan_fn=plan_mix)
        res_mix = r2.run("导入", "k")
        self.assertTrue(res_mix.ok)
        self.assertEqual(res_mix.drawn, 2)
        self.assertTrue(any("第 2 行" in w for w in res_mix.warnings))

        # 3. 只读导出：使用前一步写入画布的 FakeApp，last_snapshot 为 None
        def plan_exp(req, key, model, **_kw):
            return {"text": "", "plan": {"action": "export_structures", "export_structures": {"scope": "all", "formats": ["smiles", "inchikey"]}}}

        r3 = Runner(cfg={"style": "ACS 1996"}, port_factory=port_factory, plan_fn=plan_exp)
        res_exp = r3.run("导出", "k")
        self.assertTrue(res_exp.ok)
        self.assertEqual(res_exp.drawn, 2)
        self.assertIsNone(r3.last_snapshot)
        self.assertIn("CCO", res_exp.notes)


if __name__ == "__main__":
    unittest.main()
