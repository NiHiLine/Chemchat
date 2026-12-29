"""ISSUE-020 专项测试：文献实验段批量抽取、DOCX/PDF 读取降级、SI 表征与 RDKit HRMS 核对、6 维兼容矩阵与预算守卫。"""
from __future__ import annotations

import copy
import json
import pathlib
import re
import sys
import tempfile
import types
import unittest
from unittest import mock
import xml.etree.ElementTree as ET
import zipfile

from chemchat import agent
from chemchat.config import confidential_scope
from chemchat.driver.port import NotAvailable
from chemchat.driver.session import LiveUnavailable
from chemchat.ir import IRValidationError
from chemchat.linter import lint_cdxml
from chemchat.lit_extract import (
    SICompoundRecord,
    extract_bilingual_conditions,
    extract_docx_text,
    extract_literature_batch,
    extract_pdf_text,
    read_literature_document,
    split_literature_sections,
    verify_si_hrms,
)
from chemchat.runner import Runner
from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header
from chemchat.ui.controller import MAX_UNDO, PanelController

try:
    from tests import conftest as test_conftest
    from tests import golden_auditor as ga
    from tests.fakecom import FakeApp
    from tests.helpers import FakeView, SyncThread, make_fake_port
except ImportError:
    import conftest as test_conftest  # type: ignore[no-redef]
    import golden_auditor as ga  # type: ignore[no-redef]
    from fakecom import FakeApp  # type: ignore[no-redef]
    from helpers import FakeView, SyncThread, make_fake_port  # type: ignore[no-redef]


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _no_port_not_available():
    raise NotAvailable("offline file-mode test: no COM port")


def _no_port_live_unavailable():
    raise LiveUnavailable("offline file-mode test: LiveUnavailable")


def _parse_body(cdxml: str) -> ET.Element:
    _, body = extract_xml_header(cdxml)
    return ET.fromstring(body)


def _plain_text(cdxml: str) -> str:
    root = _parse_body(cdxml)
    return " ".join(
        "".join(t.itertext()).strip()
        for t in root.iter("t")
        if "".join(t.itertext()).strip()
    )


def _build_minimal_docx(path: pathlib.Path, paragraphs: list[str], table_rows: list[list[str]] | None = None) -> None:
    """使用纯 Python zipfile + XML 构造合法最小 .docx（含 <w:p> 段落与 <w:tbl> 表格）。"""
    from xml.sax.saxutils import escape

    p_xml = "".join(f"<w:p><w:r><w:t>{escape(p)}</w:t></w:r></w:p>" for p in paragraphs)
    tbl_xml = ""
    if table_rows:
        tr_parts = []
        for row in table_rows:
            tc_parts = "".join(f"<w:tc><w:p><w:r><w:t>{escape(c)}</w:t></w:r></w:p></w:tc>" for c in row)
            tr_parts.append(f"<w:tr>{tc_parts}</w:tr>")
        tbl_xml = f"<w:tbl>{''.join(tr_parts)}</w:tbl>"
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{_W_NS}"><w:body>{p_xml}{tbl_xml}<w:sectPr/></w:body></w:document>'
    )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/document.xml", doc_xml)


def _assert_bw_and_true_minus(tc: unittest.TestCase, cdxml: str, ctx: str = "") -> None:
    root = _parse_body(cdxml)
    colored = [
        el for el in root.iter()
        if el.tag in ("graphic", "arrow", "s", "t") and el.get("color") is not None
    ]
    tc.assertEqual(colored, [], f"{ctx}: expected 100% B&W with no color attrs, got {colored}")
    for t in root.iter("t"):
        raw_t = "".join(t.itertext()).strip()
        tc.assertIsNone(
            re.fullmatch(r"-\d+(?:\.\d+)?", raw_t),
            f"{ctx}: bare ASCII minus found in <t>: {raw_t!r}",
        )


def _assert_literature_golden_and_lint(
    tc: unittest.TestCase,
    cdxml: str,
    *,
    style_name: str = "ACS 1996",
    ctx: str = "",
    lint_rules: list[str] | None = None,
) -> None:
    eff_rules = list(lint_rules) if lint_rules is not None else ["all"]
    lrep = lint_cdxml(cdxml, rules=eff_rules)
    tc.assertEqual(lrep.error_count, 0, f"{ctx} lint(rules={eff_rules}) errors: {lrep.issues}")
    tc.assertEqual(lrep.warning_count, 0, f"{ctx} lint(rules={eff_rules}) warnings: {lrep.issues}")

    ov = ga.audit_pairwise_text_overlaps(cdxml, min_area_pt2=0.0)
    tc.assertTrue(ov.passed, f"{ctx} text overlaps: {ov.overlaps}")

    pb = ga.audit_page_and_bounds(cdxml, max_width_pt=504.0, min_left_pt=36.0)
    tc.assertTrue(pb.passed, f"{ctx} page bounds: {pb}")
    tc.assertEqual(pb.width_pages, 1, f"{ctx} WidthPages != 1: {pb.width_pages}")

    cjk = ga.audit_cjk_font_hygiene(cdxml)
    tc.assertTrue(cjk.passed, f"{ctx} CJK font hygiene: {cjk.violations}")

    chem = ga.audit_chemical_notation(cdxml)
    tc.assertTrue(chem.passed, f"{ctx} chemical notation: {chem.violations}")

    ra = ga.audit_root_style_attrs(cdxml, style_name)
    tc.assertTrue(ra.passed, f"{ctx} root style attrs ({style_name}): {ra.mismatches}")

    _assert_bw_and_true_minus(tc, cdxml, ctx=ctx)


def _balanced_two_step_payload(*, bilingual: bool = False, title: str = "") -> dict:
    """构造原子守恒的 2 步文献实验 + SI 核对载荷（供 Runner / Matrix 测试使用）。"""
    if bilingual:
        content = (
            "步骤一：Diels-Alder 环加成制备 3-环己烯-1-甲醛 (2a)\n"
            "底物在甲苯中于 −20 °C 氮气保护下反应 4 h，收率 90%。\n\n"
            "步骤二：Aldol 加成制备酮醇产物 (3a)\n"
            "化合物 2a 与丙酮在四氢呋喃中于 -78 °C 升至室温反应 2 h，收率 85%。\n"
            "白色固体，熔点 76-78 °C，HRMS (ESI) calcd for C10H12NaO2 [M+Na]+ 187.0730, found 187.0732。"
        )
    else:
        content = (
            "Step 1: Synthesis of 3-cyclohexene-1-carbaldehyde (2a)\n"
            "Stirred in toluene at -20 °C for 4 h under N2 to give 2a in 90% yield.\n\n"
            "Step 2: Synthesis of 4-hydroxy-4-(cyclohex-3-en-1-yl)butan-2-one (3a)\n"
            "Stirred in THF at -78 °C to rt for 2 h under Ar to afford 3a in 85% yield."
        )
    inner: dict = {
        "kind": "literature",
        "content": content,
        "reaction_steps": [
            {
                "reactants": [
                    {"name": "1,3-butadiene", "label": "1a", "smiles": "C=CC=C"},
                    {"name": "acrolein", "label": "1b", "smiles": "C=CC=O"},
                ],
                "products": [{"name": "3-cyclohexene-1-carbaldehyde", "label": "2a", "smiles": "O=CC1CC=CCC1"}],
                "conditions_below": ["toluene", "-20 °C", "4 h", "N2"],
                "yield": "90%",
            },
            {
                "reactants": [
                    {"name": "3-cyclohexene-1-carbaldehyde", "label": "2a", "smiles": "O=CC1CC=CCC1"},
                    {"name": "acetone", "label": "2b", "smiles": "CC(C)=O"},
                ],
                "products": [{"name": "4-hydroxy-4-(cyclohex-3-en-1-yl)butan-2-one", "label": "3a", "smiles": "CC(=O)CC(O)C1CC=CCC1"}],
                "conditions_below": ["THF", "-78 °C to rt", "2 h", "Ar"],
                "yield": "85%",
            },
        ],
        "si_entries": [
            {
                "code": "2a",
                "name": "3-cyclohexene-1-carbaldehyde",
                "smiles": "O=CC1CC=CCC1",
                "appearance": "colorless oil",
                "adduct": "[M+H]+",
                "reported_formula": "C7H11O+",
                "reported_hrms_found": 111.0805,
            },
            {
                "code": "3a",
                "name": "4-hydroxy-4-(cyclohex-3-en-1-yl)butan-2-one",
                "smiles": "CC(=O)CC(O)C1CC=CCC1",
                "appearance": "白色固体" if bilingual else "white solid",
                "melting_point": "76-78 °C",
                "adduct": "[M+Na]+",
                "reported_formula": "C10H12NaO2+",
                "reported_hrms_found": 187.0731,
            },
        ],
    }
    if title:
        inner["title"] = title
    return {"action": "import_structures", "import_structures": inner}


class TestDocumentReadingAndFallbacks(unittest.TestCase):
    """1. .txt/.md/.docx/.pdf 文档读取、依赖缺失与扫描件/损坏文件降级测试。"""

    def test_txt_and_md_utf8_cjk_and_gb18030(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                td_p = pathlib.Path(td)
                txt_p = td_p / "exp_zh.txt"
                md_p = td_p / "exp_zh.md"
                gb_p = td_p / "exp_gb.txt"

                zh_body = "步骤一：在四氢呋喃中冰浴反应 2 h，收率 88%。\n白色固体，熔点 142-144 ℃。"
                txt_p.write_text(zh_body, encoding="utf-8-sig")
                md_p.write_text(f"# 化合物 2a 合成\n\n{zh_body}", encoding="utf-8")
                gb_p.write_bytes("步骤二：乙醇回流过夜，收率 91%。".encode("gb18030"))

                t1, f1, w1 = read_literature_document(txt_p)
                self.assertEqual((f1, w1), ("txt", []))
                self.assertIn("四氢呋喃", t1)
                self.assertIn("收率 88%", t1)

                t2, f2, w2 = read_literature_document(md_p)
                self.assertEqual((f2, w2), ("md", []))
                self.assertIn("# 化合物 2a 合成", t2)

                t3, f3, w3 = read_literature_document(gb_p)
                self.assertEqual((f3, w3), ("txt", []))
                self.assertIn("乙醇回流过夜", t3)

                with self.assertRaises(IRValidationError):
                    read_literature_document(td_p / "missing_file.txt")
                doc_legacy = td_p / "legacy.doc"
                doc_legacy.write_bytes(b"legacy binary")
                with self.assertRaises(IRValidationError) as ctx_doc:
                    read_literature_document(doc_legacy)
                self.assertIn(".docx", str(ctx_doc.exception))

    def test_docx_zipfile_paragraphs_and_tables(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                docx_p = pathlib.Path(td) / "si_experiment.docx"
                _build_minimal_docx(
                    docx_p,
                    paragraphs=[
                        "General Procedure A: Suzuki Coupling",
                        "Compound 2a: white solid, mp 88-90 °C, HRMS (ESI) calcd for C13H13O+ [M+H]+ 185.0961, found 185.0963.",
                    ],
                    table_rows=[
                        ["Entry", "Solvent", "Temp", "Yield"],
                        ["1", "THF", "-78 °C", "92%"],
                    ],
                )
                txt_direct = extract_docx_text(docx_p)
                txt, fmt, warns = read_literature_document(docx_p)
                self.assertEqual(txt, txt_direct)
                self.assertEqual((fmt, warns), ("docx", []))
                self.assertIn("General Procedure A: Suzuki Coupling", txt)
                self.assertIn("Compound 2a:", txt)
                self.assertIn("Entry | Solvent | Temp | Yield", txt)
                self.assertIn("1 | THF | -78 °C | 92%", txt)

    def test_corrupted_and_invalid_docx_raises_chinese_ir_error(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                td_p = pathlib.Path(td)
                bad_zip = td_p / "corrupt.docx"
                bad_zip.write_bytes(b"NOT_A_VALID_ZIP_ARCHIVE")
                with self.assertRaises(IRValidationError) as c1:
                    read_literature_document(bad_zip)
                self.assertIn("DOCX", str(c1.exception))
                self.assertIn("损坏", str(c1.exception))

                no_doc_xml = td_p / "missing_doc_xml.docx"
                with zipfile.ZipFile(no_doc_xml, "w") as zf:
                    zf.writestr("[Content_Types].xml", "<Types/>")
                with self.assertRaises(IRValidationError) as c2:
                    read_literature_document(no_doc_xml)
                self.assertIn("word/document.xml", str(c2.exception))

                bad_xml = td_p / "broken_xml.docx"
                with zipfile.ZipFile(bad_xml, "w") as zf:
                    zf.writestr("word/document.xml", "<w:document><w:body><w:p></w:document>")
                with self.assertRaises(IRValidationError) as c3:
                    read_literature_document(bad_xml)
                self.assertIn("XML", str(c3.exception))

    def test_pdf_missing_dependency_raises_ir_error_with_paste_hint(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                pdf_p = pathlib.Path(td) / "paper.pdf"
                pdf_p.write_bytes(b"%PDF-1.4\n%%EOF\n")
                with mock.patch.dict(sys.modules, {"pypdf": None, "PyPDF2": None}):
                    with self.assertRaises(IRValidationError) as ctx:
                        read_literature_document(pdf_p)
                msg = str(ctx.exception)
                self.assertIn("pypdf", msg)
                self.assertIn("纯文本粘贴", msg)

    def test_pdf_mock_reader_multipage_and_scanned_empty_ocr_warning(self):
        class _FakePage:
            def __init__(self, text: str) -> None:
                self._text = text

            def extract_text(self) -> str:
                return self._text

        class _FakePdfReader:
            def __init__(self, path: str) -> None:
                self.path = path
                self.pages = [_FakePage("Step 1: Stirred in THF at -78 °C."), _FakePage("Step 2: Heated to reflux overnight.")]

        class _ScannedPdfReader:
            def __init__(self, path: str) -> None:
                self.pages = [_FakePage(""), _FakePage("   \n  ")]

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                pdf_p = pathlib.Path(td) / "si.pdf"
                pdf_p.write_bytes(b"%PDF-1.4\n")

                fake_mod = types.SimpleNamespace(PdfReader=_FakePdfReader)
                with mock.patch.dict(sys.modules, {"pypdf": fake_mod}):
                    txt, fmt, warns = read_literature_document(pdf_p)
                self.assertEqual(fmt, "pdf")
                self.assertEqual(warns, [])
                self.assertIn("Step 1: Stirred in THF", txt)
                self.assertIn("Step 2: Heated to reflux", txt)

                scan_mod = types.SimpleNamespace(PdfReader=_ScannedPdfReader)
                with mock.patch.dict(sys.modules, {"pypdf": scan_mod}):
                    txt_s, warns_s = extract_pdf_text(pdf_p)
                self.assertEqual(txt_s, "")
                self.assertEqual(len(warns_s), 1)
                self.assertIn("OCR", warns_s[0])
                self.assertIn("扫描件", warns_s[0])


class TestBilingualSplittingConditionsAndHRMS(unittest.TestCase):
    """2. 中英文多段切分、条件抽取与 RDKit HRMS 核对（ok/warn/mismatch/加合离子等价/分子式不符）。"""

    def test_english_3step_experimental_splitting_and_conditions(self):
        text = (
            "General Procedure A\n"
            "Reactants: benzaldehyde + nitromethane\n"
            "Products: 2-nitro-1-phenylethanol (2a)\n"
            "To a solution in dry THF at -78 °C to rt under N2 was added n-BuLi and stirred for 4 h to afford compound 2a in 91% yield.\n\n"
            "Step 1: Suzuki Coupling of Compound 3a\n"
            "Reactants: bromobenzene + phenylboronic acid\n"
            "Products: biphenyl (3a)\n"
            "Heated with Pd(PPh3)4 and K2CO3 in dioxane at 80 °C overnight under Ar balloon (86% isolated yield).\n\n"
            "Step 2: Bromination to Compound 3b\n"
            "Reactants: biphenyl\n"
            "Products: 4-bromobiphenyl (3b)\n"
            "Treated with NBS in DCM at -20 °C for 6 h to give compound 3b in 82% yield."
        )
        secs = split_literature_sections(text)
        self.assertEqual(len(secs), 3)
        self.assertEqual([s.compound_code for s in secs], ["2a", "3a", "3b"])

        c0 = extract_bilingual_conditions(secs[0].body)
        self.assertEqual(c0["temperature"], "-78 °C to rt")
        self.assertEqual(c0["time"], "4 h")
        self.assertIn("THF", c0["solvents"])
        self.assertEqual(c0["atmosphere"], "N2")
        self.assertEqual(c0["yield_text"], "91%")
        self.assertIn("n-BuLi", c0["reagents"])

        c1 = extract_bilingual_conditions(secs[1].body)
        self.assertEqual(c1["temperature"], "80 °C")
        self.assertEqual(c1["time"], "overnight")
        self.assertIn("dioxane", c1["solvents"])
        self.assertEqual(c1["atmosphere"], "Ar")
        self.assertEqual(c1["yield_text"], "86%")
        self.assertIn("Pd(PPh3)4", c1["reagents"])
        self.assertIn("K2CO3", c1["reagents"])

        res = extract_literature_batch(text, locale="en")
        self.assertEqual(len(res.steps), 3)
        self.assertEqual(res.steps[0].yield_text, "91%")
        self.assertEqual(res.steps[1].yield_text, "86%")
        self.assertEqual(res.steps[2].yield_text, "82%")
        self.assertIn("### Reaction Steps Summary", res.markdown_table)
        self.assertIn("\u221278 °C to rt", res.markdown_table)
        self.assertIn("\u221220 °C", res.markdown_table)

    def test_chinese_multistep_splitting_conditions_and_markdown_table(self):
        zh_text = (
            "步骤一：化合物 2a 的制备\n"
            "反应物: 苯甲醛\n"
            "产物: 苯甲醇 (2a)\n"
            "在四氢呋喃中加入硼氢化钠，冰浴反应后升至室温搅拌过夜，氮气保护，收率 88%。\n"
            "白色固体，熔点 142-144 ℃，HRMS (ESI) calcd for C7H9O+ [M+H]+ 109.0648, found 109.0649。\n\n"
            "步骤二：化合物 3a 的合成\n"
            "反应物: 苯甲醇 (2a)\n"
            "产物: 乙酸苄酯 (3a)\n"
            "在二氯甲烷中加入乙酸酐和三乙胺，-15 °C 反应 3 小时后回流 1 小时，收率 92%。\n"
            "无色液体，HRMS (ESI) calcd for C9H10NaO2+ [M+Na]+ 173.0573, found 173.0570。"
        )
        secs = split_literature_sections(zh_text)
        self.assertEqual(len(secs), 2)
        self.assertEqual([s.compound_code for s in secs], ["2a", "3a"])

        cond1 = extract_bilingual_conditions(secs[0].body)
        self.assertIn("THF", cond1["solvents"])
        self.assertIn(cond1["temperature"], ("0 °C", "0 °C to rt"))
        self.assertEqual(cond1["time"], "overnight")
        self.assertEqual(cond1["atmosphere"], "N2")
        self.assertEqual(cond1["yield_text"], "88%")
        self.assertIn("NaBH4", cond1["reagents"])

        cond2 = extract_bilingual_conditions(secs[1].body)
        self.assertIn("DCM", cond2["solvents"])
        self.assertIn("-15 °C", cond2["temperature"])
        self.assertEqual(cond2["yield_text"], "92%")

        # 再验证中文 "室温" 与 "回流" 独立抽取
        self.assertEqual(extract_bilingual_conditions("在乙醇中室温搅拌 2 小时")["temperature"], "rt")
        self.assertEqual(extract_bilingual_conditions("在甲苯中回流反应过夜")["temperature"], "reflux")

        res = extract_literature_batch(zh_text)
        self.assertEqual(len(res.steps), 2)
        self.assertEqual(len(res.si_records), 2)
        md = res.markdown_table
        self.assertIn("### 反应步骤汇总表", md)
        self.assertIn("### SI 表征与 HRMS 核对总表", md)
        self.assertIn("白色固体", md)
        self.assertIn("mp 142-144 °C", md)
        self.assertIn("\u221215 °C", md)
        self.assertIn("\u2212", md)

    def test_hrms_verification_ok_warn_mismatch_and_adduct_equivalence(self):
        smi = "COc1ccc(-c2ccccc2)cc1"  # 4-methoxybiphenyl, C13H12O

        # 1. <= 5 ppm -> ok
        rec_ok = SICompoundRecord(
            code="2a", name="4-methoxybiphenyl", smiles=smi,
            adduct="[M+H]+", reported_formula="C13H12O", reported_hrms_found=185.0963,
        )
        v_ok = verify_si_hrms(rec_ok)
        self.assertEqual(v_ok.status, "ok")
        self.assertTrue(v_ok.formula_match)
        self.assertLessEqual(abs(v_ok.delta_ppm), 5.0)
        self.assertEqual(v_ok.warnings, [])

        # 2. 5–10 ppm -> warn
        rec_warn = SICompoundRecord(
            code="2b", name="4-methoxybiphenyl", smiles=smi,
            adduct="[M+H]+", reported_formula="C13H12O", reported_hrms_found=185.0974,
        )
        v_warn = verify_si_hrms(rec_warn)
        self.assertEqual(v_warn.status, "warn")
        self.assertGreater(abs(v_warn.delta_ppm), 5.0)
        self.assertLessEqual(abs(v_warn.delta_ppm), 10.0)
        self.assertTrue(any("5–10 ppm" in w for w in v_warn.warnings))

        # 3. > 10 ppm (负偏差) -> mismatch + 告警 + Markdown 真减号
        rec_mis = SICompoundRecord(
            code="2c", name="4-methoxybiphenyl", smiles=smi,
            adduct="[M+H]+", reported_formula="C13H12O", reported_hrms_found=185.0900,
        )
        v_mis = verify_si_hrms(rec_mis)
        self.assertEqual(v_mis.status, "mismatch")
        self.assertGreater(abs(v_mis.delta_ppm), 10.0)
        self.assertLess(v_mis.delta_ppm, 0.0)
        self.assertTrue(any(">10 ppm" in w for w in v_mis.warnings))

        # 4. 加合离子式等价（C13H12ONa [M+Na]+ 与尾数带原子下标的 C15H15O2+ 不误报分子式不符）
        rec_add = SICompoundRecord(
            code="2d", name="4-methoxybiphenyl", smiles=smi,
            adduct="[M+Na]+", reported_formula="C13H12ONa", reported_hrms_found=207.0781,
        )
        v_add = verify_si_hrms(rec_add)
        self.assertTrue(v_add.formula_match, f"adduct formula C13H12ONa should match: {v_add.warnings}")
        self.assertEqual(v_add.status, "ok")
        self.assertEqual(v_add.warnings, [])

        # 4b. 回归：末尾原子下标紧邻电荷号（如 C15H15O2+ / C₁₅H₁₅O₂⁺ / [C15H16O2]2+ / C15H16O2²⁺）不误吞氧下标 2
        from chemchat.lit_extract import parse_formula_counts
        self.assertEqual(parse_formula_counts("C15H15O2+"), {"C": 15, "H": 15, "O": 2})
        self.assertEqual(parse_formula_counts("C₁₅H₁₅O₂⁺"), {"C": 15, "H": 15, "O": 2})
        self.assertEqual(parse_formula_counts("[C15H16O2]2+"), {"C": 15, "H": 16, "O": 2})
        self.assertEqual(parse_formula_counts("C15H16O2²⁺"), {"C": 15, "H": 16, "O": 2})
        rec_3a = SICompoundRecord(
            code="3a", name="4'-methoxyacetophenone-biphenyl",
            smiles="CC(=O)c1ccc(-c2ccc(OC)cc2)cc1",
            adduct="[M+H]+", reported_formula="C15H15O2+", reported_hrms_found=227.1068,
        )
        v_3a = verify_si_hrms(rec_3a)
        self.assertTrue(v_3a.formula_match, f"C15H15O2+ should match ion formula: {v_3a.warnings}")
        self.assertEqual(v_3a.status, "ok")

        # 4c. 回归：文本行内带嵌套括号的 SMILES（如 COc1ccc(Br)cc1 与 "2a, SMILES"）无损解析
        nested_txt = (
            "Step 1: Suzuki Coupling\n"
            "Reactants: 4-bromoanisole (COc1ccc(Br)cc1) + phenylboronic acid (OB(O)c1ccccc1)\n"
            "Products: 4-methoxybiphenyl (2a, COc1ccc(-c2ccccc2)cc1)\n"
            "In dioxane/H2O at 85 °C for 12 h, 88% yield.\n"
        )
        nested_res = extract_literature_batch(nested_txt)
        self.assertEqual(len(nested_res.steps), 1)
        self.assertEqual(nested_res.steps[0].reactants[0]["smiles"], "COc1ccc(Br)cc1")
        self.assertEqual(nested_res.steps[0].products[0]["label"], "2a")
        self.assertEqual(nested_res.steps[0].products[0]["smiles"], "COc1ccc(-c2ccccc2)cc1")

        # 5. 真正分子式不符 -> formula_mismatch + 告警
        rec_bad_f = SICompoundRecord(
            code="2e", name="4-methoxybiphenyl", smiles=smi,
            adduct="[M+H]+", reported_formula="C14H14O", reported_hrms_found=185.0961,
        )
        v_bad_f = verify_si_hrms(rec_bad_f)
        self.assertFalse(v_bad_f.formula_match)
        self.assertEqual(v_bad_f.status, "formula_mismatch")
        self.assertTrue(any("不符" in w for w in v_bad_f.warnings))

        batch = extract_literature_batch(
            si_entries=[
                {"code": "2c", "name": "4-methoxybiphenyl", "smiles": smi, "adduct": "[M+H]+", "reported_hrms_found": 185.0900}
            ],
            locale="zh",
        )
        self.assertIn("\u2212", batch.markdown_table)
        self.assertIn("❌ 超差 (>10 ppm)", batch.markdown_table)


class TestDualOutputMarkdownOnlyAndBackwardCompat(unittest.TestCase):
    """3. 双输出联动（画布+.md+记忆）、draw_scheme=False 仅抽表与向下兼容回归。"""

    def test_literature_draw_scheme_true_dual_output_and_memory(self):
        app = FakeApp()
        plan = _balanced_two_step_payload(bilingual=True, title="Literature Route")
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                ctrl = PanelController(
                    FakeView(),
                    {"api_key": "", "api_base": "http://127.0.0.1:11434/v1", "use_pubchem": False, "confidential_mode": True, "out_dir": td},
                    runner_factory=lambda cfg, emit: Runner(
                        cfg, emit=emit, port_factory=lambda: make_fake_port(app),
                        plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                        session_memory=ctrl.memory,
                    ),
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )
                ctrl.submit("抽取两步文献反应与 SI 核对")
                ctrl.pump()
                res = ctrl.last_result
                self.assertIsNotNone(res)
                self.assertTrue(res.ok, res.summary)
                self.assertGreaterEqual(len(app.docs[0].groups), 1)
                root = _parse_body(app.docs[0]._export())
                self.assertEqual(len(list(root.iter("arrow"))), 2)

                md_path = res.report.meta.get("markdown_path")
                self.assertTrue(md_path and pathlib.Path(md_path).exists())
                md_table = res.report.meta.get("markdown_table") or ""
                self.assertIn("### 反应步骤汇总表", md_table)
                self.assertIn("### SI 表征与 HRMS 核对总表", md_table)
                self.assertEqual(ctrl.last_markdown_table, md_table)
                self.assertEqual(len(ctrl.undo_stack), 1)

                ent_2a = ctrl.memory.lookup_entity("2a")
                ent_3a = ctrl.memory.lookup_entity("3a")
                self.assertIsNotNone(ent_2a)
                self.assertIsNotNone(ent_3a)
                self.assertEqual(ent_2a.smiles, "O=CC1CC=CCC1")
                self.assertEqual(ent_3a.smiles, "CC(=O)CC(O)C1CC=CCC1")

    def test_draw_scheme_false_no_canvas_mutation_no_undo_but_md_and_memory(self):
        app = FakeApp(preload_cdxml=(
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<CDXML BondLength="14.4"><page id="1" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">'
            '<t id="9" p="100 100"><s font="3" size="10">existing</s></t></page></CDXML>'
        ))
        before_xml = app.docs[0]._export()
        plan = _balanced_two_step_payload(bilingual=False)
        plan["import_structures"]["draw_scheme"] = False

        created_runners: list[Runner] = []

        def _make_runner(cfg, emit):
            r = Runner(
                cfg, emit=emit, port_factory=lambda: make_fake_port(app),
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                session_memory=ctrl.memory,
            )
            created_runners.append(r)
            return r

        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                ctrl = PanelController(
                    FakeView(),
                    {"api_key": "", "api_base": "http://127.0.0.1:11434/v1", "use_pubchem": False, "confidential_mode": True, "out_dir": td},
                    runner_factory=_make_runner,
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )
                ctrl.submit("仅抽表核对 HRMS，不修改画布")
                ctrl.pump()
                res = ctrl.last_result
                self.assertIsNotNone(res)
                self.assertTrue(res.ok, res.summary)
                self.assertIs(res.report.meta.get("drawn_on_canvas"), False)
                self.assertEqual(app.docs[0]._export(), before_xml)
                self.assertEqual(len(created_runners), 1)
                self.assertIsNone(created_runners[0].last_snapshot)
                self.assertEqual(len(ctrl.undo_stack), 0)

                md_path = res.report.meta.get("markdown_path")
                self.assertTrue(md_path and pathlib.Path(md_path).exists())
                self.assertTrue(ctrl.last_markdown_table)
                self.assertIn("4-hydroxy-4-(cyclohex-3-en-1-yl)butan-2-one", ctrl.last_markdown_table)
                ent_3a = ctrl.memory.lookup_entity("3a")
                self.assertIsNotNone(ent_3a)
                self.assertEqual(ent_3a.smiles, "CC(=O)CC(O)C1CC=CCC1")

    def test_backward_compatibility_structures_and_single_experimental(self):
        app = FakeApp()
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                # 1. kind="structures" (CSV)
                csv_plan = {
                    "action": "import_structures",
                    "import_structures": {
                        "source": "text",
                        "kind": "structures",
                        "content": "smiles,name,label\nc1ccccc1,benzene,1a\nCc1ccccc1,toluene,1b\n",
                    },
                }
                r1 = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(csv_plan)},
                )
                res1 = r1.run("导入结构", "")
                self.assertTrue(res1.ok, res1.summary)
                self.assertEqual(res1.drawn, 2)

                # 2. kind="experimental" 单段英文实验
                exp_plan = {
                    "action": "import_structures",
                    "import_structures": {
                        "kind": "experimental",
                        "content": "To benzaldehyde in dry THF (5 mL) under N2 at 0 °C was added NaBH4. Stirred for 2 h to give benzyl alcohol (85% yield).",
                        "reaction_steps": [{
                            "reactants": [{"name": "benzaldehyde", "smiles": "O=Cc1ccccc1"}],
                            "products": [{"name": "benzyl alcohol", "smiles": "OCc1ccccc1"}],
                            "reagents_above": ["NaBH4"],
                        }],
                    },
                }
                app2 = FakeApp()
                r2 = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                    port_factory=lambda: make_fake_port(app2),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(exp_plan)},
                )
                res2 = r2.run("抽取单段实验", "")
                self.assertTrue(res2.ok, res2.summary)
                plain2 = _plain_text(app2.docs[0]._export())
                self.assertIn("THF", plain2)
                self.assertIn("85%", plain2)


class TestLiteratureCompatibilityMatrix(unittest.TestCase):
    """4. 6 维跨功能兼容矩阵硬断言。"""

    def _render_multistep_cdxml(self, *, bilingual: bool = True) -> str:
        """经 Runner(filemode) 离线渲染抽取产出的多步文献路线，完整保留 <scheme><step> 与全部排版元数据。"""
        plan = _balanced_two_step_payload(bilingual=bilingual)
        with tempfile.TemporaryDirectory() as td:
            runner = Runner(
                {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                port_factory=_no_port_not_available,
                plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                open_file_fn=lambda _: False,
            )
            res = runner.run("抽取两步文献反应", "")
            self.assertTrue(res.ok, res.summary)
            self.assertTrue(res.file and pathlib.Path(res.file).exists())
            return pathlib.Path(res.file).read_text(encoding="utf-8")

    def test_dim1_style_switching_acs_rsc_wiley_nature(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            cdxml = self._render_multistep_cdxml(bilingual=False)
            for style_name in ("ACS 1996", "RSC", "Wiley", "Nature"):
                with self.subTest(style=style_name):
                    styled = apply_style_to_cdxml(cdxml, style_name, scope="all").cdxml
                    _assert_literature_golden_and_lint(self, styled, style_name=style_name, ctx=f"dim1_{style_name}")

    def test_dim2_lint_cdxml_all_zero_false_positives_and_valence_catch(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            cdxml = self._render_multistep_cdxml(bilingual=True)
            rep_ok = lint_cdxml(cdxml, rules=["all"])
            self.assertEqual(rep_ok.error_count, 0, rep_ok.issues)
            self.assertEqual(rep_ok.warning_count, 0, rep_ok.issues)

            hdr, body = extract_xml_header(cdxml)
            bad_root = ET.fromstring(body)
            bad_page = bad_root.find("page")
            frag = ET.SubElement(bad_page, "fragment", {"id": "9500"})
            ET.SubElement(frag, "n", {"id": "9501", "p": "120.00 320.00"})
            for idx, (nx, ny) in enumerate(
                ((134.4, 320.0), (105.6, 320.0), (120.0, 305.6), (120.0, 334.4), (130.0, 330.0)),
                start=9502,
            ):
                ET.SubElement(frag, "n", {"id": str(idx), "p": f"{nx:.2f} {ny:.2f}"})
                ET.SubElement(frag, "b", {"id": str(idx + 20), "B": "9501", "E": str(idx), "Order": "1"})
            bad_xml = hdr + ET.tostring(bad_root, encoding="unicode")
            rep_bad = lint_cdxml(bad_xml, rules=["all"])
            self.assertTrue(any(iss.rule == "valence" and "9501" in iss.element_ids for iss in rep_bad.issues), rep_bad.issues)

    def test_dim3_golden_auditor_cjk_true_minus_and_bw(self):
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            cdxml = self._render_multistep_cdxml(bilingual=True)
            _assert_literature_golden_and_lint(self, cdxml, style_name="ACS 1996", ctx="dim3_bilingual")
            self.assertIn("\u221278", cdxml)
            self.assertIn("\u221220", cdxml)

    def test_dim4_panel_controller_20_step_undo_redo_and_failed_no_push(self):
        self.assertEqual(MAX_UNDO, 20)

        def _lit_plan(style: str = "", yield1: str = "90%"):
            pl = _balanced_two_step_payload(bilingual=False)
            pl["import_structures"]["reaction_steps"][0]["yield"] = yield1
            if style:
                pl["import_structures"]["style"] = style
            return pl

        scripted: list[tuple[bool, str, dict]] = []
        for idx in range(1, 21):
            if idx == 7:
                scripted.append((False, "失败请求：不存在的文献文件", {
                    "action": "import_structures",
                    "import_structures": {"source": "file", "kind": "literature", "path": "no_such_lit_020.docx"},
                }))
            if idx == 15:
                scripted.append((False, "失败请求：未知样式", {
                    "action": "format_style", "format_style": {"style": "NoSuchJournal999", "scope": "all"},
                }))
            if idx % 3 == 0:
                st_nm = ("RSC", "Wiley", "Nature", "ACS 1996")[(idx // 3) % 4]
                scripted.append((True, f"Step-{idx:02d} 切换样式 {st_nm}", {
                    "action": "format_style", "format_style": {"style": st_nm, "scope": "all"},
                }))
            else:
                scripted.append((True, f"Step-{idx:02d} 文献抽取", _lit_plan(yield1=f"{70 + idx}%")))

        self.assertEqual(sum(1 for ok, _, _ in scripted if ok), 20)
        self.assertEqual(sum(1 for ok, _, _ in scripted if not ok), 2)

        app = FakeApp()
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                ctrl = PanelController(
                    FakeView(),
                    {"api_key": "", "api_base": "http://127.0.0.1:11434/v1", "use_pubchem": False, "confidential_mode": True, "out_dir": td},
                    runner_factory=lambda cfg, emit: Runner(
                        cfg, emit=emit, port_factory=lambda: make_fake_port(app),
                        plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(scripted[0][2])},
                    ),
                    thread_factory=SyncThread,
                    save_cfg=lambda c: None,
                )

                snapshots: list[tuple[int, int, str]] = [(ctrl.memory.current_version, 0, "")]
                valid_done = 0
                while scripted:
                    expect_ok, prompt, _ = scripted[0]
                    ctrl.submit(prompt)
                    scripted.pop(0)
                    ctrl.pump()
                    self.assertIsNotNone(ctrl.last_result)
                    if expect_ok:
                        valid_done += 1
                        self.assertTrue(ctrl.last_result.ok, f"step {valid_done} ({prompt}) failed: {ctrl.last_result.summary}")
                        self.assertEqual(len(ctrl.undo_stack), valid_done)
                        snapshots.append((ctrl.memory.current_version, len(app.docs[0].groups), app.docs[0]._export()))
                    else:
                        self.assertFalse(ctrl.last_result.ok, f"expected failure for {prompt}")
                        self.assertEqual(len(ctrl.undo_stack), valid_done)
                        self.assertEqual(ctrl.memory.current_version, snapshots[-1][0])
                        self.assertEqual(len(app.docs[0].groups), snapshots[-1][1])
                        self.assertEqual(app.docs[0]._export(), snapshots[-1][2])

                self.assertEqual(valid_done, 20)
                for k in range(19, -1, -1):
                    ctrl.undo(1)
                    ctrl.pump()
                    self.assertTrue(ctrl.last_result.ok, f"undo to {k} failed")
                    self.assertEqual(len(ctrl.undo_stack), k)
                    self.assertEqual(len(ctrl.redo_stack), 20 - k)
                    exp_ver, exp_groups, exp_xml = snapshots[k]
                    self.assertEqual(ctrl.memory.current_version, exp_ver)
                    self.assertEqual(len(app.docs[0].groups), exp_groups)
                    if k > 0:
                        self.assertEqual(_plain_text(app.docs[0]._export()), _plain_text(exp_xml))

                for k in range(1, 21):
                    ctrl.redo(1)
                    ctrl.pump()
                    self.assertTrue(ctrl.last_result.ok, f"redo to {k} failed")
                    self.assertEqual(len(ctrl.undo_stack), k)
                    self.assertEqual(len(ctrl.redo_stack), 20 - k)
                    exp_ver, exp_groups, exp_xml = snapshots[k]
                    self.assertEqual(ctrl.memory.current_version, exp_ver)
                    self.assertEqual(len(app.docs[0].groups), exp_groups)
                    self.assertEqual(_plain_text(app.docs[0]._export()), _plain_text(exp_xml))

    def test_dim5_offline_filemode_not_available_and_live_unavailable(self):
        plan = _balanced_two_step_payload(bilingual=True)
        with test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard():
            with tempfile.TemporaryDirectory() as td:
                for label, pf in (("NotAvailable", _no_port_not_available), ("LiveUnavailable", _no_port_live_unavailable)):
                    with self.subTest(err=label):
                        runner = Runner(
                            {"out_dir": td, "confidential_mode": True, "use_pubchem": False},
                            port_factory=pf,
                            plan_fn=lambda req, k, m, _p=plan, **kw: {"text": "", "plan": copy.deepcopy(_p)},
                            open_file_fn=lambda _: False,
                        )
                        res = runner.run("离线文献批量抽取", "")
                        self.assertTrue(res.ok, f"{label}: {res.summary}")
                        self.assertEqual(res.mode, "file")
                        self.assertIs(res.report.meta.get("unrendered_draft"), True)
                        self.assertTrue(res.file and pathlib.Path(res.file).exists())
                        md_path = res.report.meta.get("markdown_path")
                        self.assertTrue(md_path and pathlib.Path(md_path).exists())
                        xml = pathlib.Path(res.file).read_text(encoding="utf-8")
                        _assert_literature_golden_and_lint(self, xml, style_name="ACS 1996", ctx=f"dim5_{label}")

    def test_dim6_confidential_mode_docx_zero_outbound(self):
        app = FakeApp()
        with confidential_scope(True), test_conftest.RealDirLeakGuard(), test_conftest.OfflineSocketGuard() as sock_guard:
            with tempfile.TemporaryDirectory() as td:
                docx_p = pathlib.Path(td) / "confidential_paper.docx"
                _build_minimal_docx(
                    docx_p,
                    paragraphs=[
                        "Step 1: Diels-Alder Reaction (2a)",
                        "Reactants: 1,3-butadiene + acrolein",
                        "Products: 3-cyclohexene-1-carbaldehyde (2a)",
                        "Stirred in toluene at -20 °C for 4 h under N2 (90% yield).",
                        "Colorless oil, HRMS (ESI) calcd for C7H11O+ [M+H]+ 111.0804, found 111.0805.",
                    ],
                )
                plan = {
                    "action": "import_structures",
                    "import_structures": {
                        "source": "file",
                        "kind": "literature",
                        "path": str(docx_p),
                        "reaction_steps": [
                            {
                                "reactants": [
                                    {"name": "1,3-butadiene", "label": "1a", "smiles": "C=CC=C"},
                                    {"name": "acrolein", "label": "1b", "smiles": "C=CC=O"},
                                ],
                                "products": [{"name": "3-cyclohexene-1-carbaldehyde", "label": "2a", "smiles": "O=CC1CC=CCC1"}],
                                "conditions_below": ["toluene", "-20 °C", "4 h", "N2"],
                                "yield": "90%",
                            }
                        ],
                    },
                }
                runner = Runner(
                    {"out_dir": td, "confidential_mode": True, "use_pubchem": True},
                    port_factory=lambda: make_fake_port(app),
                    plan_fn=lambda req, k, m, **kw: {"text": "", "plan": copy.deepcopy(plan)},
                )
                res = runner.run("保密模式下解析 docx 并核对 HRMS", "")
                self.assertTrue(res.ok, res.summary)
                self.assertEqual(sock_guard.blocked_attempts, [])
                self.assertIn("111.0805", res.report.meta["markdown_table"])
                self.assertIn("✅", res.report.meta["markdown_table"])
                _assert_literature_golden_and_lint(self, app.docs[0]._export(), style_name="ACS 1996", ctx="dim6_docx")


class TestBudgetLocAndToolGuardSelfRepair(unittest.TestCase):
    """5. 上下文/代码预算、lit_extract.py LOC 与 import_structures 工具守卫及两轮自修复验证。"""

    def test_budget_and_lit_extract_loc(self):
        self.assertEqual(len(agent.TOOLS), 14)
        self.assertLessEqual(len(agent.TOOLS), 15)
        self.assertLessEqual(len(agent.SYSTEM), 6000)

        full_tools = agent._tools_openai(compact=False)
        compact_tools = agent._tools_openai(compact=True)
        full_chars = len(agent.SYSTEM) + len(json.dumps(full_tools, ensure_ascii=False))
        compact_chars = len(agent.LOCAL_SYSTEM) + len(json.dumps(compact_tools, ensure_ascii=False))
        self.assertLess(compact_chars, 15000)
        self.assertLess(compact_chars, 0.5 * full_chars)

        lit_path = REPO_ROOT / "chemchat" / "lit_extract.py"
        loc = len(lit_path.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 1200, f"chemchat/lit_extract.py LOC={loc} > 1200")

    def test_import_tool_guard_boundaries_and_two_round_self_repair(self):
        bad_cases = [
            {"source": "file", "kind": "literature"},
            {
                "kind": "literature",
                "reaction_steps": [{
                    "reactants": [{"name": "UnknownSubX", "smiles": "C(C)(C"}],
                    "products": [{"name": "biphenyl", "smiles": "c1ccc(-c2ccccc2)cc1"}],
                }],
            },
            {
                "kind": "literature",
                "si_entries": [{"code": "2a", "name": "UnknownLitZ", "smiles": "c1cc(C(=O)O)cccc1"}],
            },
        ]
        for bc in bad_cases:
            self.assertTrue(agent._find_tool_validation_errors("import_structures", bc), f"expected reject for {bc}")

        good_args = _balanced_two_step_payload(bilingual=False)["import_structures"]
        self.assertEqual(agent._find_tool_validation_errors("import_structures", good_args), [])

        bad_args = copy.deepcopy(good_args)
        bad_args["si_entries"][0]["name"] = "UnknownBadSI"
        bad_args["si_entries"][0]["smiles"] = "C(C)(C"

        def _msg(call_id: str, args: dict) -> dict:
            return {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {"name": "import_structures", "arguments": json.dumps(args, ensure_ascii=False)},
                        }],
                    }
                }]
            }

        seq = [_msg("c1", bad_args), _msg("c2", good_args)]
        seen: list[list[dict]] = []
        res = agent.plan(
            "抽取两步文献并核对 HRMS",
            api_key="",
            api_base="http://127.0.0.1:11434/v1",
            confidential=True,
            chat_fn=lambda msgs, k, m, tls: (seen.append(list(msgs)), seq.pop(0))[1],
        )
        self.assertEqual(len(seen), 2)
        self.assertIn("UnknownBadSI", seen[1][-1]["content"])
        self.assertEqual(res["plan"]["action"], "import_structures")
        self.assertEqual(len(res["plan"]["import_structures"]["si_entries"]), 2)


class TestLiteratureGeometryLayoutStyleAndChemChecks(unittest.TestCase):
    """6. 联苯/对位苯水平拉平、多步贪心两行打包、Wiley 箭头自适配、共溶剂斜杠/中文体例与化学禁区告警。"""

    def test_para_aryl_and_biphenyl_horizontal_while_ortho_stays_pointy_top(self):
        import math
        from chemchat.chem2d import _find_linear_para_aryl_axis, _mol2d_to_sanitized_rdmol, depict, ensure_aromatic_six_ring_pointy_top_mol2d

        # 1. 4-bromoanisole 与联苯 2a/3a/3b 主轴水平夹角 <= 1.0°
        for name, smi in (("4-bromoanisole", "COc1ccc(Br)cc1"), ("2a", "COc1ccc(-c2ccccc2)cc1"),
                          ("3a", "CC(=O)c1ccc(-c2ccc(OC)cc2)cc1"), ("3b", "CC(O)c1ccc(-c2ccc(OC)cc2)cc1")):
            m2 = ensure_aromatic_six_ring_pointy_top_mol2d(depict(smi, name).mol2d)
            rd = _mol2d_to_sanitized_rdmol(m2)
            aro6 = [tuple(r) for r in rd.GetRingInfo().AtomRings() if len(r) == 6 and all(rd.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
            axis = _find_linear_para_aryl_axis(rd, aro6)
            self.assertIsNotNone(axis, f"{name} should match linear para/biphenyl axis")
            a_idx, b_idx = axis
            ang = abs(math.degrees(math.atan2(m2.atoms[b_idx].y - m2.atoms[a_idx].y, m2.atoms[b_idx].x - m2.atoms[a_idx].x))) % 180.0
            self.assertLessEqual(min(ang, 180.0 - ang), 1.0, f"{name} axis not horizontal")

        # 2. 水杨酸 / 阿司匹林（1,2-邻位）严守 90° 尖顶朝上
        for name, smi in (("salicylic acid", "O=C(O)c1ccccc1O"), ("aspirin", "CC(=O)Oc1ccccc1C(=O)O")):
            m2 = ensure_aromatic_six_ring_pointy_top_mol2d(depict(smi, name).mol2d)
            rd = _mol2d_to_sanitized_rdmol(m2)
            aro6 = [tuple(r) for r in rd.GetRingInfo().AtomRings() if len(r) == 6 and all(rd.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
            self.assertIsNone(_find_linear_para_aryl_axis(rd, aro6))
            ring = aro6[0]
            edge_angs = [abs(math.degrees(math.atan2(m2.atoms[ring[(k + 1) % 6]].y - m2.atoms[ring[k]].y,
                                                     m2.atoms[ring[(k + 1) % 6]].x - m2.atoms[ring[k]].x))) % 180.0 for k in range(6)]
            self.assertLessEqual(min(abs(a - 90.0) for a in edge_angs), 1.0, f"{name} lost 90° pointy-top")

    def _build_lit01_three_step_acs(self) -> str:
        from chemchat.chem2d import depict
        from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, Unit, plan_reaction_layout

        _u = lambda smi, name: Unit(mol=depict(smi, name).mol2d, smiles=smi)
        u_1a, u_1b = _u("COc1ccc(Br)cc1", "4-溴苯甲醚"), _u("OB(O)c1ccccc1", "苯硼酸")
        u_2a, u_3a, u_3b = _u("COc1ccc(-c2ccccc2)cc1", "2a"), _u("CC(=O)c1ccc(-c2ccc(OC)cc2)cc1", "3a"), _u("CC(O)c1ccc(-c2ccc(OC)cc2)cc1", "3b")
        pathway = ReactionPathwayScheme(steps=[
            ReactionStepSpec([u_1a, u_1b], [u_2a], ["Pd(PPh3)4", "K2CO3"], ["dioxane/H2O", "85 °C", "过夜", "N2"], "88%"),
            ReactionStepSpec([u_2a], [u_3a], ["AcCl", "AlCl3"], ["DCM", "0 °C 至室温", "3 小时"], "82%"),
            ReactionStepSpec([u_3a], [u_3b], ["NaBH4"], ["MeOH", "0 °C 至室温", "2 小时"], "94%"),
        ])
        _, acs_xml, _ = plan_reaction_layout(pathway, page_w=540.0, style="ACS 1996")
        return acs_xml

    def test_three_step_lit01_greedy_two_row_packing_and_short_cjk_bold_weight(self):
        from chemchat.chem2d import depict
        from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec, Unit, plan_reaction_layout

        acs_xml = self._build_lit01_three_step_acs()
        root = ga.parse_cdxml_root(acs_xml)
        arrows = list(root.iter("arrow"))
        self.assertEqual(len(arrows), 3)
        row_ys = sorted({round(float(a.get("Tail3D").split()[1]), 1) for a in arrows})
        self.assertEqual(len(row_ys), 2, f"Expected 2 packed rows instead of 3, got arrow ys={row_ys}")
        pb = ga.audit_page_and_bounds(acs_xml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed and pb.width_pages == 1, pb)
        self.assertTrue(ga.audit_pairwise_text_overlaps(acs_xml, min_area_pt2=0.0).passed)
        self.assertTrue(ga.audit_cjk_font_hygiene(acs_xml).passed)
        self.assertEqual(lint_cdxml(acs_xml).error_count, 0, lint_cdxml(acs_xml).issues)

        short_faces = {"".join(t.itertext()).strip(): [str(s.get("face") or "0") for s in t.findall("s")]
                       for t in root.iter("t") if "".join(t.itertext()).strip() in ("4-溴苯甲醚", "苯硼酸", "2a", "3a", "3b")}
        for lbl in ("4-溴苯甲醚", "苯硼酸", "2a", "3a", "3b"):
            self.assertTrue(lbl in short_faces and all(f == "1" for f in short_faces[lbl]), f"{lbl}: {short_faces.get(lbl)}")

        long_u = Unit(mol=depict("CC(=O)Oc1ccccc1C(=O)NC", "N-甲基-2-乙酰氧基苯甲酰胺").mol2d, smiles="CC(=O)Oc1ccccc1C(=O)NC")
        _, long_xml, _ = plan_reaction_layout(ReactionPathwayScheme([ReactionStepSpec([long_u], [long_u])]), style="ACS 1996")
        cjk_long_faces = [int(s.get("face") or "0") for t in ga.parse_cdxml_root(long_xml).iter("t") for s in t.findall("s") if "乙酰氧基" in (s.text or "")]
        self.assertTrue(cjk_long_faces and all((f & 1) == 0 for f in cjk_long_faces))

    def test_acs_to_wiley_arrow_adaptive_width_clearance_and_single_page_bounds(self):
        from chemchat.style_apply import _arrow_attached_texts_for_bbox, _element_bbox, _measured_text_rect
        from chemchat.styles import get_style

        wxml = apply_style_to_cdxml(self._build_lit01_three_step_acs(), "wiley", scope="all").cdxml
        pb = ga.audit_page_and_bounds(wxml, max_width_pt=504.0, min_left_pt=36.0)
        self.assertTrue(pb.passed and pb.width_pages == 1, pb)
        self.assertTrue(ga.audit_pairwise_text_overlaps(wxml, min_area_pt2=0.0).passed)
        self.assertTrue(ga.audit_cjk_font_hygiene(wxml).passed)
        self.assertEqual(lint_cdxml(wxml).error_count, 0, lint_cdxml(wxml).issues)

        rt = ga.parse_cdxml_root(wxml)
        fmap = {str(f.get("id")): str(f.get("name") or "Arial") for f in rt.findall("./fonttable/font")}
        preset, targets, checked_arrows = get_style("wiley"), set(rt.iter()), 0
        for grp in rt.iter("group"):
            if not grp.findall("arrow"):
                continue
            fboxes = [b for f in grp.findall("fragment") if (b := _element_bbox(f)) is not None]
            for ar in grp.findall("arrow"):
                ab = _element_bbox(ar)
                ts = _arrow_attached_texts_for_bbox(grp, ab, targets, frag_boxes=fboxes)
                self.assertTrue(ts)
                max_cw = max((_measured_text_rect(t, fmap, preset.caption_font, preset.condition_size) or _element_bbox(t)).width for t in ts)
                self.assertGreaterEqual(ab.width, max_cw + 18.0 - 0.1, f"Wiley arrow {ab.width:.2f} < {max_cw:.2f}+18")
                checked_arrows += 1
        self.assertEqual(checked_arrows, 3)

    def test_cosolvent_slash_zh_locale_consistency_and_chemistry_hazard_warnings(self):
        zh_cosolv_txt = (
            "步骤一：Suzuki 偶联合成 4-甲氧基联苯 (2a)\n"
            "反应物: 4-溴苯甲醚 (COc1ccc(Br)cc1) + 苯硼酸 (OB(O)c1ccccc1)\n"
            "产物: 4-甲氧基联苯 (2a, COc1ccc(-c2ccccc2)cc1)\n"
            "在 1,4-二氧六环/水 混合溶剂中加入 Pd(PPh3)4 和碳酸钾，85 °C 氮气保护下搅拌过夜，收率 88%。\n"
        )
        c_zh = extract_bilingual_conditions(zh_cosolv_txt, locale="zh")
        self.assertEqual((c_zh["solvents"], c_zh["time"]), (["dioxane", "H2O"], "过夜"))
        c_zh_range = extract_bilingual_conditions("在四氢呋喃中于 -78 °C 升至室温搅拌 12 小时", locale="zh")
        self.assertEqual((c_zh_range["temperature"], c_zh_range["time"]), ("\u221278 °C 至室温", "12 小时"))
        c_zh_cross = extract_bilingual_conditions("在无水四氢呋喃中，于 −78 °C 氮气保护下加入正丁基锂，随后加入硼酸三甲酯，升至室温搅拌过夜", locale="zh")
        self.assertEqual((c_zh_cross["temperature"], c_zh_cross["time"]), ("\u221278 °C 至室温", "过夜"))
        self.assertEqual(extract_bilingual_conditions("在乙醇中室温反应", locale="zh")["temperature"], "室温")
        self.assertEqual(extract_bilingual_conditions("在甲苯中回流反应", locale="zh")["temperature"], "回流")

        res_zh = extract_literature_batch(zh_cosolv_txt, locale="zh")
        conds = res_zh.steps[0].conditions_below
        self.assertIn("dioxane/H2O", conds)
        self.assertNotIn("dioxane", conds)
        self.assertIn("过夜", conds)
        self.assertNotIn("overnight", res_zh.markdown_table.lower())

        res_merge = extract_literature_batch(
            reaction_steps=[{"reactants": [{"name": "4-bromoanisole", "smiles": "COc1ccc(Br)cc1"}],
                             "products": [{"name": "4-methoxybiphenyl", "label": "2a", "smiles": "COc1ccc(-c2ccccc2)cc1"}],
                             "reagents_above": ["Pd(PPh3)4", "K2CO3"], "conditions_below": ["dioxane", "H2O", "85 °C", "overnight"], "yield": "88%"}],
            locale="zh",
        )
        self.assertIn("dioxane/H2O", res_merge.steps[0].conditions_below)
        self.assertIn("过夜", res_merge.steps[0].conditions_below)
        self.assertNotIn("overnight", res_merge.steps[0].conditions_below)

        res_haz = extract_literature_batch(
            reaction_steps=[
                {"reactants": [{"name": "4-methoxybiphenyl", "smiles": "COc1ccc(-c2ccccc2)cc1"}],
                 "products": [{"name": "3a", "smiles": "CC(=O)c1ccc(-c2ccc(OC)cc2)cc1"}],
                 "reagents_above": ["AcCl", "AlCl3"], "conditions_below": ["THF", "0 °C to rt"], "yield": "70%"},
                {"reactants": [{"name": "4-bromoanisole", "smiles": "COc1ccc(Br)cc1"}],
                 "products": [{"name": "2a", "smiles": "COc1ccc(-c2ccccc2)cc1"}],
                 "reagents_above": ["Pd(PPh3)4", "K2CO3"], "conditions_below": ["dioxane/H2O", "-78 °C", "4 h"], "yield": "15%"},
            ],
            locale="zh",
        )
        self.assertTrue(any("步骤 1" in w and "AlCl3" in w and "醚类溶剂" in w for w in res_haz.warnings))
        self.assertTrue(any("步骤 2" in w and "钯催化偶联" in w and "极低温" in w for w in res_haz.warnings))


if __name__ == "__main__":
    unittest.main()
