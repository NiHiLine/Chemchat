"""ISSUE-021 专项测试：论文 / SI 文件夹批量终审、强制先备份再写回、去重立体保真、质量门禁与无头零污染。"""
from __future__ import annotations

import copy
import csv
import json
import pathlib
import tempfile
import unittest
import xml.etree.ElementTree as ET

from chemchat import agent
from chemchat.cdxml import build_cdxml
from chemchat.chem2d import depict
from chemchat.config import confidential_scope
from chemchat.ir import IRValidationError, ManuscriptAuditIR, PropertiesIR
from chemchat.ir.energy_profile import EnergyProfileIR
from chemchat.ir.stoichiometry import StoichiometryIR
from chemchat.linter import lint_cdxml
from chemchat.manuscript_audit import audit_manuscript_folder, discover_cdxml_files
from chemchat.mechanism import (
    MechArrowSpec,
    MechCurvedArrowEndpoint,
    MechCurvedArrowSpec,
    MechStageSpec,
    MechanismScheme,
    plan_mechanism_layout,
)
from chemchat.prepare import Unit
from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, plan_reaction_layout
from chemchat.runner import Runner
from chemchat.scope import build_scope_cdxml, generate_scope_units
from chemchat.stoichiometry import compute_stoichiometry
from chemchat.stoichiometry_render import build_stoichiometry_cdxml
from chemchat.style_apply import extract_xml_header
from chemchat.ui.controller import PanelController, UndoEntry

try:
    from tests import conftest as test_conftest
    from tests import golden_auditor as ga
    from tests.helpers import FakeView, SyncThread
except ImportError:
    import conftest as test_conftest  # type: ignore[no-redef]
    import golden_auditor as ga  # type: ignore[no-redef]
    from helpers import FakeView, SyncThread  # type: ignore[no-redef]


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _u(smiles: str, name: str) -> Unit:
    return Unit(mol=depict(smiles, name).mol2d, smiles=smiles)


def _forbid_com_port():
    raise AssertionError("禁止连接 ChemDraw COM")


def _build_reaction_cdxml() -> str:
    scheme = ReactionPathwayScheme(
        steps=[
            ReactionStepSpec(
                [_u("O=C(O)c1ccccc1O", "Salicylic acid"), _u("CC(=O)OC(=O)C", "Ac2O")],
                [_u("CC(=O)Oc1ccccc1C(=O)O", "Aspirin"), _u("CC(=O)O", "AcOH")],
                ["H3PO4"],
                ["60 °C", "1 h"],
                "92%",
            )
        ]
    )
    _, cdxml, _ = plan_reaction_layout(scheme, page_w=540.0, style="ACS 1996")
    return cdxml


def _build_scope_cdxml() -> str:
    sc_res = generate_scope_units(
        core_smiles="c1ccc([R])cc1",
        substituents=["H", "Me", "OMe", "F"],
        label_start="2a",
        yields=["90%", "88%", "92%", "85%"],
    )
    cdxml, _ = build_scope_cdxml(sc_res.units, cols=2, style="ACS 1996")
    return cdxml


def _build_mechanism_cdxml() -> str:
    scheme = MechanismScheme(
        stages=[
            MechStageSpec(
                "s0",
                "species",
                [_u("C[C:1](C)(C)[Br:2]", "t-BuBr")],
                curved_arrows=[
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                        electrons=2,
                    )
                ],
            ),
            MechStageSpec("cat", "species", [_u("C[C+](C)C", "t-Bu+")]),
        ],
        arrows=[MechArrowSpec("s0", "cat", reagents_above=["- Br-"], conditions_below=["RDS"])],
    )
    return plan_mechanism_layout(scheme, page_w=540.0, style="ACS 1996").cdxml


def _build_stoich_cdxml() -> str:
    st_ir = StoichiometryIR.from_dict(
        {
            "scale": "1.0 mmol",
            "stoich_items": [
                {"name": "Bromobenzene", "smiles": "Brc1ccccc1", "role": "limiting"},
                {"name": "K2CO3", "role": "base", "equiv": 2.0},
            ],
        }
    )
    rep = compute_stoichiometry(st_ir)
    return build_stoichiometry_cdxml(rep, style="ACS 1996")


def _build_fixable_defects_cdxml() -> str:
    """构造含 Aspirin（与 01_reaction 重复）、COOh 拼写错误、孤立残点与悬空键的 CDXML。"""
    m_asp = depict("CC(=O)Oc1ccccc1C(=O)O", "Aspirin").mol2d
    xml, _ = build_cdxml([m_asp], style="ACS 1996")
    hdr, body = extract_xml_header(xml)
    root = ET.fromstring(body)
    page = root.find("page")
    assert page is not None

    f_typo = ET.SubElement(page, "fragment", {"id": "9000"})
    ET.SubElement(f_typo, "n", {"id": "9001", "p": "320.00 105.60"})
    ET.SubElement(f_typo, "n", {"id": "9002", "p": "332.47 112.80"})
    ET.SubElement(f_typo, "n", {"id": "9003", "p": "332.47 127.20"})
    ET.SubElement(f_typo, "n", {"id": "9004", "p": "320.00 134.40"})
    ET.SubElement(f_typo, "n", {"id": "9005", "p": "307.53 127.20"})
    ET.SubElement(f_typo, "n", {"id": "9006", "p": "307.53 112.80"})
    n_cooh = ET.SubElement(f_typo, "n", {"id": "9007", "p": "346.87 112.80", "NodeType": "Nickname"})
    t_cooh = ET.SubElement(n_cooh, "t", {"id": "9008", "p": "346.87 116.00"})
    s_cooh = ET.SubElement(t_cooh, "s", {"font": "3", "size": "10"})
    s_cooh.text = "COOh"
    bonds = [
        ("9001", "9002", "1.5"),
        ("9002", "9003", "1.5"),
        ("9003", "9004", "1.5"),
        ("9004", "9005", "1.5"),
        ("9005", "9006", "1.5"),
        ("9006", "9001", "1.5"),
        ("9002", "9007", "1"),
    ]
    for bi, (a, b, order) in enumerate(bonds, start=9010):
        ET.SubElement(f_typo, "b", {"id": str(bi), "B": a, "E": b, "Order": order})

    # 确定性可修复缺陷：孤立残点 + 悬空键
    ET.SubElement(f_typo, "n", {"id": "9050", "p": "400.00 120.00"})
    ET.SubElement(f_typo, "b", {"id": "9051", "B": "9003", "E": "9999", "Order": "1"})
    return hdr + ET.tostring(root, encoding="unicode")


def _build_unfixable_and_rgroup_cdxml() -> str:
    """构造含不可自动修复的五价碳 Error 与 R 基团通用片段的 CDXML。"""
    m_bz = depict("c1ccccc1", "Benzene").mol2d
    xml, _ = build_cdxml([m_bz], style="ACS 1996")
    hdr, body = extract_xml_header(xml)
    root = ET.fromstring(body)
    page = root.find("page")
    assert page is not None

    # 五价碳片段
    f_pent = ET.SubElement(page, "fragment", {"id": "9500"})
    ET.SubElement(f_pent, "n", {"id": "9501", "p": "120.00 220.00"})
    for idx, (nx, ny) in enumerate(
        ((134.4, 220.0), (105.6, 220.0), (120.0, 205.6), (120.0, 234.4), (130.0, 230.0)),
        start=9502,
    ):
        ET.SubElement(f_pent, "n", {"id": str(idx), "p": f"{nx:.2f} {ny:.2f}"})
        ET.SubElement(f_pent, "b", {"id": str(idx + 20), "B": "9501", "E": str(idx), "Order": "1"})

    # 含 R 基团片段
    f_rg = ET.SubElement(page, "fragment", {"id": "9600"})
    ET.SubElement(f_rg, "n", {"id": "9601", "p": "220.00 205.60"})
    ET.SubElement(f_rg, "n", {"id": "9602", "p": "232.47 212.80"})
    ET.SubElement(f_rg, "n", {"id": "9603", "p": "232.47 227.20"})
    ET.SubElement(f_rg, "n", {"id": "9604", "p": "220.00 234.40"})
    ET.SubElement(f_rg, "n", {"id": "9605", "p": "207.53 227.20"})
    ET.SubElement(f_rg, "n", {"id": "9606", "p": "207.53 212.80"})
    n_r = ET.SubElement(
        f_rg,
        "n",
        {"id": "9607", "p": "246.87 212.80", "NodeType": "GenericNickname", "GenericNickname": "R"},
    )
    t_r = ET.SubElement(n_r, "t", {"id": "9608", "p": "246.87 216.00"})
    s_r = ET.SubElement(t_r, "s", {"font": "3", "size": "10"})
    s_r.text = "R"
    for bi, (a, b, order) in enumerate(
        [
            ("9601", "9602", "1.5"),
            ("9602", "9603", "1.5"),
            ("9603", "9604", "1.5"),
            ("9604", "9605", "1.5"),
            ("9605", "9606", "1.5"),
            ("9606", "9601", "1.5"),
            ("9602", "9607", "1"),
        ],
        start=9610,
    ):
        ET.SubElement(f_rg, "b", {"id": str(bi), "B": a, "E": b, "Order": order})

    return hdr + ET.tostring(root, encoding="unicode")


def _populate_mixed_manuscript_dir(root: pathlib.Path) -> None:
    files = {
        "01_reaction.cdxml": _build_reaction_cdxml(),
        "02_scope.cdxml": _build_scope_cdxml(),
        "03_mechanism.cdxml": _build_mechanism_cdxml(),
        "04_stoich.cdxml": _build_stoich_cdxml(),
        "sub/05_fixable_defects.cdxml": _build_fixable_defects_cdxml(),
        "sub/06_unfixable_and_rgroup.cdxml": _build_unfixable_and_rgroup_cdxml(),
        "sub/07_corrupted.cdxml": "<CDXML><page><fragment",
        "backups/ignored_backup.cdxml": _build_stoich_cdxml(),
        ".hidden/ignored_hidden.cdxml": _build_stoich_cdxml(),
    }
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")


def _snapshot_tree_bytes(root: pathlib.Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for entry in sorted(root.rglob("*")):
        if entry.is_file():
            snap[entry.relative_to(root).as_posix()] = entry.read_bytes()
    return snap


def _assert_post_audit_quality(
    tc: unittest.TestCase,
    cdxml: str,
    *,
    style_name: str,
    ctx: str,
) -> None:
    lrep = lint_cdxml(cdxml, rules=["all"])
    tc.assertEqual(lrep.error_count, 0, f"{ctx} lint errors: {lrep.issues}")

    ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
    tc.assertTrue(ov.passed, f"{ctx} text overlaps: {ov.overlaps}")

    pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
    tc.assertTrue(pb.passed, f"{ctx} page bounds: {pb}")
    tc.assertEqual(pb.width_pages, 1, f"{ctx} WidthPages != 1: {pb.width_pages}")

    cjk = ga.audit_cjk_font_hygiene(cdxml)
    tc.assertTrue(cjk.passed, f"{ctx} CJK font hygiene: {cjk.violations}")

    ra = ga.audit_root_style_attrs(cdxml, style_name)
    tc.assertTrue(ra.passed, f"{ctx} root style attrs ({style_name}): {ra.mismatches}")


class TestIRSchemaNormalizeGuardsAndBudget(unittest.TestCase):
    """1. IR / Schema / Normalize / Guards 与上下文/代码预算防回归测试。"""

    def test_budget_limits_and_manuscript_audit_loc(self):
        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.TOOLS), 15)
        self.assertLessEqual(len(agent.SYSTEM), 6000)

        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars * 2, full_chars)

        ma_path = REPO_ROOT / "chemchat" / "manuscript_audit.py"
        loc = len(ma_path.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 1200, f"chemchat/manuscript_audit.py LOC={loc} > 1200")

    def test_properties_ir_si_and_stoichiometry_zero_regression(self):
        si_ir = PropertiesIR.from_dict({})
        self.assertEqual(si_ir.mode, "si")
        self.assertTrue(si_ir.annotate)
        self.assertEqual(si_ir.adducts, ["[M+H]+"])

        stoich_ir = PropertiesIR.from_dict(
            {
                "mode": "stoichiometry",
                "scale": "0.5 mmol",
                "stoich_items": [
                    {"name": "PhBr", "smiles": "Brc1ccccc1", "role": "limiting"},
                    {"name": "K2CO3", "role": "base", "equiv": 2.0},
                ],
            }
        )
        self.assertEqual(stoich_ir.mode, "stoichiometry")
        self.assertIsNotNone(stoich_ir.stoichiometry)
        self.assertAlmostEqual(stoich_ir.stoichiometry.scale_mmol, 0.5, places=6)
        self.assertEqual(len(stoich_ir.stoichiometry.items), 2)

    def test_manuscript_audit_ir_validation_and_invalid_params(self):
        ok_ir = PropertiesIR.from_dict(
            {
                "mode": "manuscript_audit",
                "folder": "./si_files",
                "style": "Wiley",
                "fix": True,
                "export_csv": True,
                "adducts": ["M+H", "M+Na"],
            }
        )
        self.assertEqual(ok_ir.mode, "manuscript_audit")
        self.assertFalse(ok_ir.annotate)
        self.assertIsNotNone(ok_ir.manuscript_audit)
        self.assertEqual(ok_ir.manuscript_audit.style, "Wiley")
        self.assertEqual(ok_ir.adducts, ["[M+H]+", "[M+Na]+"])

        bad_cases = [
            {"mode": "manuscript_audit"},
            {"folder": ""},
            {"folder": "./si", "style": "UnknownJournalXYZ"},
            {"folder": "./si", "rules": ["unknown_rule"]},
            {"folder": "./si", "adducts": ["[M+XYZ]+"]},
        ]
        for payload in bad_cases:
            with self.subTest(payload=payload):
                with self.assertRaises(IRValidationError):
                    ManuscriptAuditIR.from_dict(payload)
                with self.assertRaises(IRValidationError):
                    PropertiesIR.from_dict({"mode": "manuscript_audit", **payload})

    def test_normalize_tool_args_aliases_and_mode_inference(self):
        for path_key in ("dir", "directory", "path"):
            norm = agent.normalize_tool_args(
                "annotate_properties",
                {
                    path_key: ' "./manuscript_si" ',
                    "preview": "true",
                    "auto_fix": "false",
                    "csv": "true",
                    "dedup": "false",
                    "subdirs": "false",
                    "journal": "Wiley",
                    "adducts": "[M+H]+, [M+Na]+",
                },
            )
            self.assertEqual(norm["mode"], "manuscript_audit")
            self.assertEqual(norm["folder"], "./manuscript_si")
            self.assertIs(norm["dry_run"], True)
            self.assertIs(norm["fix"], False)
            self.assertIs(norm["export_csv"], True)
            self.assertIs(norm["deduplicate"], False)
            self.assertIs(norm["recursive"], False)
            self.assertEqual(norm["style"], "Wiley")
            self.assertEqual(norm["adducts"], ["[M+H]+", "[M+Na]+"])

    def test_guard_rejects_missing_folder_and_bad_style_and_allows_valid(self):
        err_missing = agent._find_tool_validation_errors(
            "annotate_properties",
            {"mode": "manuscript_audit", "style": "Wiley"},
        )
        self.assertTrue(any("folder" in e for e in err_missing), err_missing)

        err_style = agent._find_tool_validation_errors(
            "annotate_properties",
            {"mode": "manuscript_audit", "folder": "./paper_si", "style": "NoSuchStyle999"},
        )
        self.assertTrue(any("不支持的期刊样式" in e for e in err_style), err_style)

        ok_errs = agent._find_tool_validation_errors(
            "annotate_properties",
            {
                "mode": "manuscript_audit",
                "folder": "./paper_si",
                "style": "ACS 1996",
                "fix": True,
                "export_csv": True,
            },
        )
        self.assertEqual(ok_errs, [])


class TestMixedManuscriptDiscoveryDryRunBackupAndWriteback(unittest.TestCase):
    """2-4. 混合稿件目录扫描、dry_run=True 严格零写盘、强制先备份再写回与双产物落盘。"""

    def test_discover_cdxml_files_recursive_and_exclusions(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)

                rec_rels = [p.relative_to(root).as_posix() for p in discover_cdxml_files(root, recursive=True)]
                self.assertEqual(
                    rec_rels,
                    [
                        "01_reaction.cdxml",
                        "02_scope.cdxml",
                        "03_mechanism.cdxml",
                        "04_stoich.cdxml",
                        "sub/05_fixable_defects.cdxml",
                        "sub/06_unfixable_and_rgroup.cdxml",
                        "sub/07_corrupted.cdxml",
                    ],
                )

                top_rels = [p.relative_to(root).as_posix() for p in discover_cdxml_files(root, recursive=False)]
                self.assertEqual(
                    top_rels,
                    [
                        "01_reaction.cdxml",
                        "02_scope.cdxml",
                        "03_mechanism.cdxml",
                        "04_stoich.cdxml",
                    ],
                )

    def test_dry_run_strict_zero_disk_writes_and_non_empty_reports(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                before_snap = _snapshot_tree_bytes(root)

                ir_dry = ManuscriptAuditIR(
                    folder=str(root),
                    style="Wiley",
                    recursive=True,
                    dry_run=True,
                    fix=True,
                    export_csv=True,
                    deduplicate=True,
                )
                report = audit_manuscript_folder(ir_dry)

                after_snap = _snapshot_tree_bytes(root)
                self.assertEqual(set(after_snap.keys()), set(before_snap.keys()))
                self.assertFalse((root / "backups" / "audit_").exists())
                for rel, orig_bytes in before_snap.items():
                    self.assertEqual(after_snap[rel], orig_bytes, f"dry_run modified {rel}")

                self.assertTrue(report.dry_run)
                self.assertEqual(report.backup_dir, "")
                self.assertEqual(report.si_markdown_path, "")
                self.assertEqual(report.si_csv_path, "")
                self.assertEqual(report.audit_report_path, "")
                self.assertEqual(report.files_scanned, 7)
                self.assertEqual(report.files_corrupted, 1)
                self.assertTrue(report.si_markdown.strip())
                self.assertTrue(report.audit_report_markdown.strip())
                self.assertIn("7", report.audit_report_markdown)
                self.assertIn("C9H8O4", report.si_markdown.replace("_{", "").replace("}", ""))

    def test_live_audit_backup_integrity_outputs_and_mixed_defect_handling(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                before_snap = _snapshot_tree_bytes(root)

                ir_live = ManuscriptAuditIR(
                    folder=str(root),
                    style="Wiley",
                    recursive=True,
                    dry_run=False,
                    fix=True,
                    export_csv=True,
                    deduplicate=True,
                )
                report = audit_manuscript_folder(ir_live)

                self.assertFalse(report.dry_run)
                self.assertTrue(report.backup_dir)
                backup_root = pathlib.Path(report.backup_dir)
                self.assertTrue(backup_root.exists() and backup_root.is_dir())
                self.assertEqual(backup_root.parent, (root / "backups").resolve())
                self.assertTrue(backup_root.name.startswith("audit_"))

                by_rel = {fr.rel_path: fr for fr in report.file_results}
                modified_files = [fr for fr in report.file_results if fr.status == "modified"]
                self.assertGreaterEqual(len(modified_files), 5)
                for fr in modified_files:
                    self.assertTrue(fr.backup_path)
                    bpath = pathlib.Path(fr.backup_path)
                    self.assertTrue(bpath.exists(), f"missing backup for {fr.rel_path}")
                    self.assertEqual(bpath.relative_to(backup_root).as_posix(), fr.rel_path)
                    self.assertEqual(bpath.read_bytes(), before_snap[fr.rel_path], f"backup mismatch: {fr.rel_path}")

                # 产物真实落盘且 CSV 可被标准库 csv.reader 正确解析
                for p_attr in (report.si_markdown_path, report.si_csv_path, report.audit_report_path):
                    self.assertTrue(p_attr and pathlib.Path(p_attr).exists(), f"missing output file: {p_attr}")
                md_text = pathlib.Path(report.si_markdown_path).read_text(encoding="utf-8")
                rpt_text = pathlib.Path(report.audit_report_path).read_text(encoding="utf-8")
                self.assertIn("Canonical Isomeric SMILES", md_text)
                self.assertIn("07_corrupted.cdxml", rpt_text)

                with pathlib.Path(report.si_csv_path).open("r", encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                self.assertGreaterEqual(len(rows), 2)
                self.assertEqual(rows[0][0], "Index")
                self.assertIn("Canonical Isomeric SMILES", rows[0])

                # 07_corrupted 容错
                fr_bad = by_rel["sub/07_corrupted.cdxml"]
                self.assertEqual(fr_bad.status, "corrupted")
                self.assertTrue(fr_bad.error_message)

                # 05_fixable_defects 修复前后收敛
                fr_fix = by_rel["sub/05_fixable_defects.cdxml"]
                self.assertGreater(fr_fix.fixed_count, 0)
                self.assertLess(fr_fix.errors_after + fr_fix.warnings_after, fr_fix.errors_before + fr_fix.warnings_before)

                # 06_unfixable_and_rgroup 保留五价碳 Error 并跳过 R 基团
                fr_unfix = by_rel["sub/06_unfixable_and_rgroup.cdxml"]
                self.assertGreaterEqual(fr_unfix.errors_after, 1)
                self.assertTrue(any(iss.get("rule") == "valence" for iss in fr_unfix.remaining_issues))
                self.assertGreaterEqual(fr_unfix.skipped_count, 1)


class TestDedupStereoAndPostAuditQuality(unittest.TestCase):
    """5-6. 跨文件 Canonical Isomeric SMILES 去重、手性保真与终审后质量门禁。"""

    def test_cross_file_dedup_and_keep_all_occurrences(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)

                rep_dedup = audit_manuscript_folder(
                    ManuscriptAuditIR(folder=str(root), dry_run=True, fix=True, deduplicate=True)
                )
                aspirin_smi = "CC(=O)Oc1ccccc1C(=O)O"
                asp_matches = [c for c in rep_dedup.compounds if c.smiles == aspirin_smi]
                self.assertEqual(len(asp_matches), 1)
                asp = asp_matches[0]
                self.assertIn("01_reaction.cdxml", asp.sources)
                self.assertIn("sub/05_fixable_defects.cdxml", asp.sources)
                self.assertGreaterEqual(asp.occurrence_count, 2)
                self.assertTrue(any(dc.smiles == aspirin_smi for dc in rep_dedup.duplicate_compounds))

                rep_nodedup = audit_manuscript_folder(
                    ManuscriptAuditIR(folder=str(root), dry_run=True, fix=True, deduplicate=False)
                )
                self.assertEqual(len(rep_nodedup.compounds), rep_nodedup.total_occurrences)
                asp_all = [c for c in rep_nodedup.compounds if c.smiles == aspirin_smi]
                self.assertGreaterEqual(len(asp_all), 2)

    def test_chiral_enantiomers_not_merged_by_deduplication(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                m_r = depict("C[C@@H](O)c1ccccc1", "(R)-1-phenylethanol").mol2d
                m_s = depict("C[C@H](O)c1ccccc1", "(S)-1-phenylethanol").mol2d
                xml_r, _ = build_cdxml([m_r], style="ACS 1996")
                xml_s, _ = build_cdxml([m_s], style="ACS 1996")
                (root / "01_r.cdxml").write_text(xml_r, encoding="utf-8")
                (root / "02_s.cdxml").write_text(xml_s, encoding="utf-8")
                (root / "03_r_dup.cdxml").write_text(xml_r, encoding="utf-8")

                rep = audit_manuscript_folder(
                    ManuscriptAuditIR(folder=str(root), dry_run=True, deduplicate=True)
                )
                smiles_set = {c.smiles for c in rep.compounds}
                self.assertEqual(len(rep.compounds), 2)
                self.assertEqual(smiles_set, {"C[C@@H](O)c1ccccc1", "C[C@H](O)c1ccccc1"})
                by_smi = {c.smiles: c for c in rep.compounds}
                self.assertEqual(by_smi["C[C@@H](O)c1ccccc1"].occurrence_count, 2)
                self.assertEqual(by_smi["C[C@@H](O)c1ccccc1"].sources, ["01_r.cdxml", "03_r_dup.cdxml"])
                self.assertEqual(by_smi["C[C@H](O)c1ccccc1"].occurrence_count, 1)

    def test_post_audit_quality_gates_on_normal_files(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                audit_manuscript_folder(
                    ManuscriptAuditIR(
                        folder=str(root),
                        style="Wiley",
                        recursive=True,
                        dry_run=False,
                        fix=True,
                    )
                )
                for rel in (
                    "01_reaction.cdxml",
                    "02_scope.cdxml",
                    "03_mechanism.cdxml",
                    "04_stoich.cdxml",
                    "sub/05_fixable_defects.cdxml",
                ):
                    with self.subTest(file=rel):
                        xml = (root / rel).read_text(encoding="utf-8")
                        _assert_post_audit_quality(self, xml, style_name="Wiley", ctx=rel)


class TestHeadlessZeroComUndoZeroPollutionAndConfidential(unittest.TestCase):
    """7. 纯无头零 COM、Undo/Redo 栈零污染与 confidential_mode=True 离线执行。"""

    def test_runner_headless_zero_com_and_no_snapshot(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                plan = {
                    "action": "annotate_properties",
                    "annotate_properties": {
                        "mode": "manuscript_audit",
                        "folder": str(root),
                        "style": "ACS 1996",
                        "dry_run": True,
                    },
                }
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=_forbid_com_port,
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                )
                res = runner.run("预审论文文件夹", "")
                self.assertTrue(res.ok, res.summary)
                self.assertEqual(res.mode, "headless")
                self.assertIsNone(runner.last_snapshot)
                self.assertEqual(res.report.kind, "manuscript_audit")
                self.assertTrue(res.report.meta["markdown_table"])

    def test_panel_controller_undo_redo_zero_pollution_and_si_sync(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                plan = {
                    "action": "annotate_properties",
                    "annotate_properties": {
                        "mode": "manuscript_audit",
                        "folder": str(root),
                        "style": "Wiley",
                        "dry_run": True,
                    },
                }
                ctrl = PanelController(
                    FakeView(),
                    {"api_key": "", "api_base": "http://127.0.0.1:11434/v1", "confidential_mode": True, "out_dir": td},
                    runner_factory=lambda cfg, emit: Runner(
                        cfg,
                        emit=emit,
                        port_factory=_forbid_com_port,
                        plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                    ),
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )
                u1 = UndoEntry(runner=object(), snapshot="snap1", label="step1", action="draw")
                u2 = UndoEntry(runner=object(), snapshot="snap2", label="step2", action="draw")
                u3 = UndoEntry(runner=object(), snapshot="snap3", label="step3", action="style")
                r1 = UndoEntry(runner=object(), snapshot="redo1", label="redo1", action="draw")
                ctrl.undo_stack = [u1, u2, u3]
                ctrl.redo_stack = [r1]

                ctrl.submit("批量终审论文文件夹")
                ctrl.pump()

                self.assertIsNotNone(ctrl.last_result)
                self.assertTrue(ctrl.last_result.ok, ctrl.last_result.summary)
                self.assertEqual(ctrl.undo_stack, [u1, u2, u3])
                self.assertEqual(ctrl.redo_stack, [r1])
                self.assertTrue(ctrl.last_markdown_table)
                self.assertIn("Canonical Isomeric SMILES", ctrl.last_markdown_table)

    def test_confidential_mode_offline_zero_outbound_and_iupac_warning(self):
        with confidential_scope(True), test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard() as sock_guard:
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                _populate_mixed_manuscript_dir(root)
                ir = ManuscriptAuditIR(
                    folder=str(root),
                    style="ACS 1996",
                    dry_run=True,
                    fields=["formula", "mw", "exact_mass", "hrms", "iupac"],
                )
                report = audit_manuscript_folder(ir)
                self.assertEqual(sock_guard.blocked_attempts, [])
                self.assertTrue(report.si_markdown)
                self.assertTrue(report.audit_report_markdown)
                self.assertTrue(
                    any("保密离线模式" in w or "IUPAC" in w for w in report.warnings),
                    report.warnings,
                )


class TestIssue021DefectRegressions(unittest.TestCase):
    """ISSUE-021 复验精修回归断言：DEFECT-03（机理符号误拾取）与 DEFECT-04（Wiley 右缘折行）。"""

    def test_mechanism_audit_si_table_never_picks_operator_or_delta_as_compound_name(self):
        from chemchat.driver.port import NotAvailable

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                base = pathlib.Path(td)
                gen_dir = base / "gen"
                root = base / "manuscript"
                gen_dir.mkdir(parents=True, exist_ok=True)
                root.mkdir(parents=True, exist_ok=True)

                def _offline_file_mode_port():
                    raise NotAvailable("offline file-mode generation")

                sn2_plan = {
                    "action": "draw_mechanism",
                    "template": "sn2",
                    "substituents": {"Nu": "HO-", "R": "CH3", "LG": "Br"},
                    "style": "ACS 1996",
                }
                runner = Runner(
                    {"out_dir": str(gen_dir), "confidential_mode": True, "use_pubchem": False},
                    port_factory=_offline_file_mode_port,
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(sn2_plan)},
                )
                gen_res = runner.run("绘制 SN2 机理", "")
                self.assertTrue(gen_res.ok and gen_res.file, gen_res.summary)
                sn2_xml = pathlib.Path(gen_res.file).read_text(encoding="utf-8")
                self.assertIn("δ", sn2_xml)
                self.assertIn(">+<", sn2_xml)
                (root / "04_sn2_mechanism.cdxml").write_text(sn2_xml, encoding="utf-8")

                rep = audit_manuscript_folder(
                    ManuscriptAuditIR(
                        folder=str(root),
                        style="Wiley",
                        dry_run=False,
                        fix=True,
                        deduplicate=True,
                    )
                )
                forbidden_names = {"+", "-", "\u2212", "δ+", "δ-", "δ\u2212", "δ⁺", "δ⁻", "‡", "⊕", "⊖", "•"}
                self.assertGreaterEqual(len(rep.compounds), 4)
                for comp in rep.compounds:
                    self.assertNotIn(comp.name.strip(), forbidden_names, f"误拾取机理符号为化合物名: {comp}")
                for line in rep.si_markdown.splitlines():
                    if not line.startswith("|") or line.startswith("| 序号") or line.startswith("| ---"):
                        continue
                    cols = [c.strip() for c in line.strip("|").split("|")]
                    if len(cols) >= 2:
                        self.assertNotIn(cols[1], forbidden_names, f"SI 总表含非法化合物名: {line}")

    def test_suzuki_reaction_wiley_audit_product_caption_no_page_wrap(self):
        from chemchat.style_apply import _measured_text_rect, parse_floats
        from chemchat.styles import get_style

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                scheme = ReactionPathwayScheme(
                    steps=[
                        ReactionStepSpec(
                            [
                                _u("O=Cc1ccc(Br)cc1", "4-Bromobenzaldehyde"),
                                _u("OB(O)c1ccccc1", "Phenylboronic acid"),
                            ],
                            [_u("O=Cc1ccc(-c2ccccc2)cc1", "4-Phenylbenzaldehyde")],
                            reagents_above=["Pd(PPh3)4 (5 mol%)", "K2CO3 (2.0 equiv)"],
                            conditions_below=["Dioxane/H2O (4:1), 80 °C, 12 h"],
                            yield_text="94%",
                        )
                    ]
                )
                _, acs_xml, _ = plan_reaction_layout(scheme, page_w=540.0, style="ACS 1996")
                target = root / "01_suzuki_reaction.cdxml"
                target.write_text(acs_xml, encoding="utf-8")

                audit_manuscript_folder(
                    ManuscriptAuditIR(
                        folder=str(root),
                        style="Wiley",
                        dry_run=False,
                        fix=True,
                    )
                )
                wiley_xml = target.read_text(encoding="utf-8")
                _assert_post_audit_quality(self, wiley_xml, style_name="Wiley", ctx="01_suzuki_wiley")

                _, body = extract_xml_header(wiley_xml)
                wroot = ET.fromstring(body)
                fmap = {str(f.get("id")): str(f.get("name")) for f in wroot.findall("./fonttable/font")}
                wpreset = get_style("Wiley")
                p_cap = next(
                    t for t in wroot.iter("t") if "".join(t.itertext()).strip() == "4-Phenylbenzaldehyde"
                )
                ww_raw = p_cap.get("WordWrapWidth")
                self.assertIsNotNone(ww_raw)
                ww = float(ww_raw)
                tp = parse_floats(p_cap.get("p"), 2)
                self.assertIsNotNone(tp)
                p_rect = _measured_text_rect(p_cap, fmap, wpreset.caption_font, wpreset.caption_size)
                self.assertIsNotNone(p_rect)

                # 硬断言：保留足够 WordWrapWidth 防孤立折行，且右缘与 wrap 盒均不触发单页裁切折行
                self.assertGreaterEqual(ww, p_rect.width + 15.0)
                self.assertLessEqual(tp[0] + 0.5 * ww, 540.0)
                self.assertLessEqual(p_rect.right, 523.2)

                # Round 2 (01_suzuki) 回归断言：
                # 1) 底物(4-Bromobenzaldehyde)与产物(4-Phenylbenzaldehyde)醛基 C=O 氧原子同侧朝向
                def _aldehyde_o_dy(frag: ET.Element) -> float:
                    npos = {
                        n.get("id"): parse_floats(n.get("p"), 2)
                        for n in frag.findall("n")
                        if n.get("id")
                    }
                    nelem = {n.get("id"): int(n.get("Element") or "6") for n in frag.findall("n") if n.get("id")}
                    for b in frag.findall("b"):
                        if (b.get("Order") or "1").strip() != "2":
                            continue
                        u, v = b.get("B") or "", b.get("E") or ""
                        if nelem.get(u) == 8 and nelem.get(v) == 6:
                            return npos[u][1] - npos[v][1]
                        if nelem.get(v) == 8 and nelem.get(u) == 6:
                            return npos[v][1] - npos[u][1]
                    raise AssertionError("未找到醛基 C=O 双键")

                frags_w = sorted(
                    list(wroot.iter("fragment")),
                    key=lambda f: min(parse_floats(n.get("p"), 2)[0] for n in f.findall("n") if parse_floats(n.get("p"), 2)),
                )
                self.assertEqual(len(frags_w), 3)
                sub_dy = _aldehyde_o_dy(frags_w[0])
                prod_dy = _aldehyde_o_dy(frags_w[-1])
                self.assertGreater(sub_dy * prod_dy, 0.0, f"底物/产物醛基 =O 朝向不一致: {sub_dy} vs {prod_dy}")

                # 2) 左两底物标题水平净空 >= 14 pt
                cap_br = next(t for t in wroot.iter("t") if "".join(t.itertext()).strip() == "4-Bromobenzaldehyde")
                cap_bo = next(t for t in wroot.iter("t") if "".join(t.itertext()).strip() == "Phenylboronic acid")
                r_br = _measured_text_rect(cap_br, fmap, wpreset.caption_font, wpreset.caption_size)
                r_bo = _measured_text_rect(cap_bo, fmap, wpreset.caption_font, wpreset.caption_size)
                self.assertIsNotNone(r_br)
                self.assertIsNotNone(r_bo)
                self.assertGreaterEqual(r_bo.left - r_br.right, 13.9, f"左两底标水平净空不足: {r_bo.left - r_br.right:.2f} pt")

                # 3) 箭头下方多行条件间距合理且零重叠
                arrow_el = next(wroot.iter("arrow"))
                ah = parse_floats(arrow_el.get("Head3D"), 2)
                at = parse_floats(arrow_el.get("Tail3D"), 2)
                self.assertIsNotNone(ah)
                self.assertIsNotNone(at)
                ar_left, ar_right = min(ah[0], at[0]), max(ah[0], at[0])
                ar_y = 0.5 * (ah[1] + at[1])
                below_rects = []
                for t in wroot.iter("t"):
                    if t in (cap_br, cap_bo, p_cap):
                        continue
                    t_rect = _measured_text_rect(t, fmap, wpreset.caption_font, wpreset.condition_size)
                    if t_rect is not None and (ar_left - 24.0) <= t_rect.cx <= (ar_right + 24.0) and t_rect.top > ar_y:
                        below_rects.append(t_rect)
                below_rects.sort(key=lambda r: r.top)
                self.assertGreaterEqual(len(below_rects), 1)
                self.assertGreater(below_rects[0].top - ar_y, 2.0)
                for idx_b in range(len(below_rects) - 1):
                    vgap = below_rects[idx_b + 1].top - below_rects[idx_b].bottom
                    self.assertGreaterEqual(vgap, 0.2, f"箭头下方多行条件重叠: vgap={vgap:.2f}")
                    self.assertLessEqual(vgap, 14.0, f"箭头下方多行条件间距过大: vgap={vgap:.2f}")

    def test_sn2_frontside_and_missing_h_linter_and_backside_walden_regression(self):
        from chemchat.driver.port import NotAvailable
        from chemchat.style_apply import parse_floats

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                def _offline_port():
                    raise NotAvailable("offline")

                sn2_plan = {
                    "action": "draw_mechanism",
                    "template": "sn2",
                    "substituents": {"Nu": "OH-", "R": "Me", "LG": "Br"},
                    "style": "ACS 1996",
                }
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=_offline_port,
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(sn2_plan)},
                )
                gen_res = runner.run("绘制 SN2 机理", "")
                self.assertTrue(gen_res.ok and gen_res.file, gen_res.summary)
                new_xml = pathlib.Path(gen_res.file).read_text(encoding="utf-8")

                # 1) 新展开 sn2(Nu="OH-", R="Me", LG="Br")：背面进攻、TS 含 CH3 + 实楔/虚楔 H、MECH-07/08 全零
                rep_ok = lint_cdxml(new_xml, rules=["all"])
                self.assertEqual([i for i in rep_ok.issues if i.rule_id == "MECH-07"], [])
                self.assertEqual([i for i in rep_ok.issues if i.rule_id == "MECH-08"], [])
                self.assertEqual(rep_ok.error_count, 0, rep_ok.issues)

                hdr, body = extract_xml_header(new_xml)
                root_ok = ET.fromstring(body)
                frags_ok = list(root_ok.iter("fragment"))

                # 定位底物 EtBr 片段（含 Br 且非 TS、且有 C-Br 键）
                sub_frag = None
                ts_frag = None
                for frag in frags_ok:
                    is_ts = any(
                        ot.get("Name") == "ChemChat_Mech" and (ot.get("Value") or "").startswith("ts_fragment")
                        for ot in frag.findall("objecttag")
                    )
                    if is_ts:
                        ts_frag = frag
                    elif any((n.get("Element") or "6") == "35" for n in frag.findall("n")) and frag.findall("b"):
                        sub_frag = frag
                self.assertIsNotNone(sub_frag)
                self.assertIsNotNone(ts_frag)

                sub_pos = {n.get("id"): parse_floats(n.get("p"), 2) for n in sub_frag.findall("n")}
                br_node = next(n for n in sub_frag.findall("n") if (n.get("Element") or "6") == "35")
                br_id = br_node.get("id")
                c_br_bond = next(b for b in sub_frag.findall("b") if br_id in (b.get("B"), b.get("E")))
                c_id = c_br_bond.get("E") if c_br_bond.get("B") == br_id else c_br_bond.get("B")
                self.assertGreater(sub_pos[br_id][0], sub_pos[c_id][0], "SN2 底物应满足背面进攻 Br.x > C.x")

                ts_texts = ["".join(n.itertext()).strip() for n in ts_frag.findall("n")]
                ts_displays = {(b.get("Display") or "").strip() for b in ts_frag.findall("b")}
                ts_h_nodes = [n for n in ts_frag.findall("n") if (n.get("Element") or "6") == "1"]
                self.assertIn("CH3", ts_texts)
                self.assertGreaterEqual(len(ts_h_nodes), 2)
                self.assertIn("WedgeBegin", ts_displays)
                self.assertIn("WedgedHashBegin", ts_displays)

                # 2) 构造旧式正面进攻（翻转底物使 Br.x < C.x）+ 缺氢倒 T 过渡态 -> 必触发 MECH-07(error) & MECH-08(warning)
                root_bad = ET.fromstring(body)
                for frag in root_bad.iter("fragment"):
                    is_ts = any(
                        ot.get("Name") == "ChemChat_Mech" and (ot.get("Value") or "").startswith("ts_fragment")
                        for ot in frag.findall("objecttag")
                    )
                    if is_ts:
                        h_ids = {n.get("id") for n in frag.findall("n") if (n.get("Element") or "6") == "1"}
                        for n in list(frag.findall("n")):
                            if n.get("id") in h_ids:
                                frag.remove(n)
                        for b in list(frag.findall("b")):
                            if b.get("B") in h_ids or b.get("E") in h_ids:
                                frag.remove(b)
                    elif any((n.get("Element") or "6") == "35" for n in frag.findall("n")) and frag.findall("b"):
                        npos = {n.get("id"): parse_floats(n.get("p"), 2) for n in frag.findall("n")}
                        br_n = next(n for n in frag.findall("n") if (n.get("Element") or "6") == "35")
                        b_cb = next(b for b in frag.findall("b") if br_n.get("id") in (b.get("B"), b.get("E")))
                        cid_b = b_cb.get("E") if b_cb.get("B") == br_n.get("id") else b_cb.get("B")
                        cx = npos[cid_b][0]
                        for n in frag.findall("n"):
                            p = npos[n.get("id")]
                            n.set("p", f"{2.0 * cx - p[0]:.2f} {p[1]:.2f}")
                bad_xml = hdr + ET.tostring(root_bad, encoding="unicode")
                rep_bad = lint_cdxml(bad_xml, rules=["all"])
                m07 = [i for i in rep_bad.issues if i.rule_id == "MECH-07"]
                m08 = [i for i in rep_bad.issues if i.rule_id == "MECH-08"]
                self.assertGreaterEqual(len(m07), 1, f"旧式正面进攻未触发 MECH-07: {rep_bad.issues}")
                self.assertTrue(all(i.severity == "error" for i in m07))
                self.assertGreaterEqual(len(m08), 1, f"缺氢倒 T 过渡态未触发 MECH-08: {rep_bad.issues}")
                self.assertTrue(all(i.severity == "warning" for i in m08))

    def test_para_benzaldehyde_scope_horizontal_axis_and_shared_core_y_alignment(self):
        import math
        from chemchat.style_apply import parse_floats

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root_dir = pathlib.Path(td)
                sc_res = generate_scope_units(
                    core_smiles="[H]C(=O)c1ccc([*:1])cc1",
                    substituents=["Ph", "4-MeOC6H4", "4-FC6H4", "4-CF3C6H4"],
                    label_start="2a",
                    yields=["94%", "91%", "89%", "85%"],
                )
                acs_xml, _ = build_scope_cdxml(sc_res.units, cols=2, style="ACS 1996")
                target = root_dir / "02_scope.cdxml"
                target.write_text(acs_xml, encoding="utf-8")

                # ACS 原始生成：共享母核同行齐平 < 1.0 pt
                ca_acs = ga.audit_scope_row_core_alignment(acs_xml, max_y_diff_pt=1.0)
                self.assertTrue(ca_acs.passed, ca_acs)

                audit_manuscript_folder(
                    ManuscriptAuditIR(folder=str(root_dir), style="Wiley", dry_run=False, fix=True)
                )
                wiley_xml = target.read_text(encoding="utf-8")
                _assert_post_audit_quality(self, wiley_xml, style_name="Wiley", ctx="02_scope_wiley")

                # Wiley 终审后：2a/2b 同行共享母核 y 差 < 2.0 pt（实际 < 1.0 pt）
                ca_wiley = ga.audit_scope_row_core_alignment(wiley_xml, max_y_diff_pt=2.0)
                self.assertTrue(ca_wiley.passed, ca_wiley)
                self.assertLess(ca_wiley.rows[0].y_spread_pt, 1.0, ca_wiley.rows[0])

                # 验证每个产物中带醛基的 1,4-对位苯环主轴水平（角度偏差 < 2°）
                _, body = extract_xml_header(wiley_xml)
                wroot = ET.fromstring(body)
                checked = 0
                for frag in wroot.iter("fragment"):
                    pos = {n.get("id"): parse_floats(n.get("p"), 2) for n in frag.findall("n") if n.get("id")}
                    elem = {n.get("id"): int(n.get("Element") or "6") for n in frag.findall("n") if n.get("id")}
                    adj: dict[str, list[str]] = {nid: [] for nid in pos}
                    ald_c = None
                    for b in frag.findall("b"):
                        u, v = b.get("B") or "", b.get("E") or ""
                        if u in adj and v in adj:
                            adj[u].append(v)
                            adj[v].append(u)
                        if (b.get("Order") or "1").strip() == "2":
                            if elem.get(u) == 8 and elem.get(v) == 6:
                                ald_c = v
                            elif elem.get(v) == 8 and elem.get(u) == 6:
                                ald_c = u
                    self.assertIsNotNone(ald_c)
                    # 找与醛基碳直连的苯环 ipso 碳及对位碳（图距离 3 且在 6 元环内）
                    ipso = next(nb for nb in adj[ald_c] if elem.get(nb) == 6 and len(adj[nb]) == 3)
                    # BFS 找环内距离 3 的对位碳
                    dist = {ipso: 0}
                    q = [ipso]
                    while q:
                        cur = q.pop(0)
                        if dist[cur] >= 3:
                            continue
                        for nb in adj[cur]:
                            if nb != ald_c and nb not in dist:
                                dist[nb] = dist[cur] + 1
                                q.append(nb)
                    para_cands = [nid for nid, d in dist.items() if d == 3 and sum(1 for nb in adj[nid] if dist.get(nb) == 2) == 2]
                    self.assertEqual(len(para_cands), 1)
                    pa, pb = pos[ipso], pos[para_cands[0]]
                    ang = abs(math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0]))) % 180.0
                    dev = min(ang, 180.0 - ang)
                    self.assertLess(dev, 2.0, f"1,4-对位主轴未水平拉平: dev={dev:.2f}°")
                    checked += 1
                self.assertEqual(checked, 4)

    def test_scattered_defects_canvas_compact_grid_reflow_and_structured_whitelist(self):
        from chemchat.placement import fatal as fatal_violations, find_violations
        from chemchat.style_apply import _element_bbox, _measured_text_rect, _shift_element
        from chemchat.styles import get_style

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                root_dir = pathlib.Path(td)

                # 构造 3 分子大片死空白散落画布（05_defects.cdxml）
                mols = [
                    depict("CC(=O)Oc1ccccc1C(=O)O", "Aspirin").mol2d,
                    depict("O=C(O)c1ccccc1", "Benzoic acid").mol2d,
                    depict("Cc1ccccc1", "Toluene").mol2d,
                ]
                placements = [(48.0, 48.0), (375.0, 72.0), (265.0, 405.0)]
                x0, _ = build_cdxml([mols[0]], style="ACS 1996")
                hdr, b0 = extract_xml_header(x0)
                r0 = ET.fromstring(b0)
                p0 = r0.find("page")
                assert p0 is not None
                # 展开顶层 <group> 为直接 <fragment> + <t>，并移至散落坐标
                init_children = []
                for ch in list(p0):
                    p0.remove(ch)
                    init_children.extend(list(ch) if ch.tag == "group" else [ch])
                bb0 = _element_bbox(init_children[0])
                for ch in init_children:
                    _shift_element(ch, placements[0][0] - bb0.left, placements[0][1] - bb0.top)
                    p0.append(ch)
                for idx_m, (mol_k, (tx, ty)) in enumerate(zip(mols[1:], placements[1:]), start=1):
                    xk, _ = build_cdxml([mol_k], style="ACS 1996")
                    rk = ET.fromstring(extract_xml_header(xk)[1])
                    pk = rk.find("page")
                    offset = idx_m * 1000
                    for el in pk.iter():
                        if el.get("id"):
                            el.set("id", str(int(el.get("id")) + offset))
                        if el.tag == "b":
                            el.set("B", str(int(el.get("B")) + offset))
                            el.set("E", str(int(el.get("E")) + offset))
                    ck = []
                    for ch in list(pk):
                        ck.extend(list(ch) if ch.tag == "group" else [ch])
                    bbk = _element_bbox(ck[0])
                    for ch in ck:
                        _shift_element(ch, tx - bbk.left, ty - bbk.top)
                        p0.append(ch)
                scat_xml = hdr + ET.tostring(r0, encoding="unicode")
                pb_before = ga.audit_page_and_bounds(scat_xml, max_width_pt=504.0, min_left_pt=36.0)

                (root_dir / "05_defects.cdxml").write_text(scat_xml, encoding="utf-8")
                (root_dir / "02_scope.cdxml").write_text(_build_scope_cdxml(), encoding="utf-8")
                (root_dir / "01_reaction.cdxml").write_text(_build_reaction_cdxml(), encoding="utf-8")

                audit_manuscript_folder(
                    ManuscriptAuditIR(folder=str(root_dir), style="Wiley", dry_run=False, fix=True)
                )

                # 1) 05_defects 触发紧凑网格重排：高度/空白大幅收紧、边界与零重叠达标、标题紧随对应分子
                defects_after = (root_dir / "05_defects.cdxml").read_text(encoding="utf-8")
                _assert_post_audit_quality(self, defects_after, style_name="Wiley", ctx="05_defects_reflow")
                pb_after = ga.audit_page_and_bounds(defects_after, max_width_pt=504.0, min_left_pt=36.0)
                self.assertLess(pb_after.content_height, 0.50 * pb_before.content_height)
                self.assertGreaterEqual(pb_after.min_x, 36.0)
                self.assertLessEqual(pb_after.content_width, 504.0)
                self.assertEqual(pb_after.width_pages, 1)

                aroot = ET.fromstring(extract_xml_header(defects_after)[1])
                apage = aroot.find("page")
                fmap = {str(f.get("id")): str(f.get("name")) for f in aroot.findall("./fonttable/font")}
                wpreset = get_style("Wiley")
                frag_bbs = [_element_bbox(f) for f in apage.findall("fragment")]
                self.assertEqual(len(frag_bbs), 3)
                self.assertEqual(fatal_violations(find_violations(frag_bbs, 540.0, 720.0)), [])
                for t in apage.findall("t"):
                    tbb = _measured_text_rect(t, fmap, wpreset.caption_font, wpreset.caption_size)
                    self.assertIsNotNone(tbb)
                    nearest = min(frag_bbs, key=lambda fb: abs(tbb.cx - fb.cx))
                    self.assertLess(abs(tbb.cx - nearest.cx), 20.0)
                    self.assertGreaterEqual(tbb.top, nearest.bottom - 2.0)
                    self.assertLess(tbb.top - nearest.bottom, 30.0)

                # 2) 已规整底物表(02_scope)与反应式(01_reaction)不被误触发重排
                scope_after = (root_dir / "02_scope.cdxml").read_text(encoding="utf-8")
                rxn_after = (root_dir / "01_reaction.cdxml").read_text(encoding="utf-8")
                _assert_post_audit_quality(self, scope_after, style_name="Wiley", ctx="02_scope_no_reflow")
                _assert_post_audit_quality(self, rxn_after, style_name="Wiley", ctx="01_reaction_no_reflow")
                # 02_scope 保持 2×2 双行结构（不会被压缩成 1×4 单行）
                ca_sc = ga.audit_scope_row_core_alignment(scope_after, max_y_diff_pt=2.0)
                self.assertTrue(ca_sc.passed, ca_sc)
                self.assertEqual(ca_sc.rows_checked, 2)
                # 01_reaction 保留反应箭头与 <scheme>
                r_root = ET.fromstring(extract_xml_header(rxn_after)[1])
                self.assertGreaterEqual(len(list(r_root.iter("arrow"))), 1)
                self.assertGreaterEqual(len(list(r_root.iter("scheme"))), 1)


if __name__ == "__main__":
    unittest.main()
