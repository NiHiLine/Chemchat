"""文献实验段批量抽取与 SI 表征 / RDKit HRMS 自动核对引擎（ISSUE-020）。

零新增硬依赖（纯 Python stdlib + RDKit；.pdf 仅在函数内可选懒导入 pypdf / PyPDF2）：
  - 文档读取：.txt/.md（utf-8-sig 回退 gb18030）、.docx（zipfile + ElementTree 解析段落与表格）、.pdf（懒导入）；
  - 中英文多 Procedure / Step / 化合物切分与反应条件、试剂、收率抽取；
  - 结构化 SI 表征提取与 RDKit HRMS 理论 vs 实测核对（元素计数等价比对、ΔmDa/ppm 告警）；
  - 输出 ELN / Word / LaTeX 就绪的结构化 Markdown 总表（负温度与负偏差用真减号 −）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import pathlib
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

from .ir import IRValidationError, normalize_adduct
from .properties import compute_hrms, compute_masses_from_mol, hill_formula_parts

_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_SUBSCRIPT_TRANS = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-", "−": "-", "–": "-", "—": "-",
})


def _norm_chem_text(text: str) -> str:
    return (text or "").translate(_SUBSCRIPT_TRANS)


def _has_cjk(text: str) -> bool:
    return bool(text and _CJK_RE.search(text))


def _display_minus(text: str) -> str:
    """Markdown 展示负温度与负偏差时采用出版级真减号（U+2212）。"""
    return re.sub(r"(^|[\s(,/])-(?=\d)", r"\1−", text or "")


# ------------------------------------------------------------ 数据类

@dataclass
class LiteratureSection:
    index: int
    heading: str = ""
    compound_code: str = ""
    compound_name: str = ""
    body: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "heading": self.heading, "compound_code": self.compound_code,
                "compound_name": self.compound_name, "body": self.body}


@dataclass
class HRMSVerification:
    adduct: str = ""
    ion_source: str = "ESI"
    reported_formula: str = ""
    calc_formula: str = ""
    calc_ion_formula: str = ""
    calc_formula_latex: str = ""
    calc_ion_formula_latex: str = ""
    reported_calc: float | None = None
    reported_found: float | None = None
    calc_mz: float | None = None
    delta_mda: float | None = None
    delta_ppm: float | None = None
    formula_match: bool | None = None
    status: str = "unverified"  # ok | warn | mismatch | formula_mismatch | unverified
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        r = lambda v, n: round(v, n) if v is not None else None
        return {"adduct": self.adduct, "ion_source": self.ion_source, "reported_formula": self.reported_formula,
                "calc_formula": self.calc_formula, "calc_ion_formula": self.calc_ion_formula,
                "reported_calc": self.reported_calc, "reported_found": self.reported_found,
                "calc_mz": r(self.calc_mz, 4), "delta_mda": r(self.delta_mda, 2), "delta_ppm": r(self.delta_ppm, 2),
                "formula_match": self.formula_match, "status": self.status, "warnings": list(self.warnings)}


@dataclass
class SICompoundRecord:
    code: str = ""
    name: str = ""
    smiles: str = ""
    appearance: str = ""
    melting_point: str = ""
    yield_text: str = ""
    reported_formula: str = ""
    calc_formula: str = ""
    calc_formula_latex: str = ""
    mw: float | None = None
    exact_mass: float | None = None
    ion_source: str = "ESI"
    adduct: str = ""
    reported_hrms_calc: float | None = None
    reported_hrms_found: float | None = None
    hrms: HRMSVerification | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "name": self.name, "smiles": self.smiles, "appearance": self.appearance,
                "melting_point": self.melting_point, "yield_text": self.yield_text,
                "reported_formula": self.reported_formula, "calc_formula": self.calc_formula,
                "mw": round(self.mw, 2) if self.mw is not None else None,
                "exact_mass": round(self.exact_mass, 4) if self.exact_mass is not None else None,
                "ion_source": self.ion_source, "adduct": self.adduct,
                "reported_hrms_calc": self.reported_hrms_calc, "reported_hrms_found": self.reported_hrms_found,
                "hrms": self.hrms.to_dict() if self.hrms is not None else None, "warnings": list(self.warnings)}


@dataclass
class LiteratureStepRecord:
    step_no: int
    heading: str = ""
    reactants: list[dict[str, Any]] = field(default_factory=list)
    products: list[dict[str, Any]] = field(default_factory=list)
    reagents_above: list[str] = field(default_factory=list)
    conditions_below: list[str] = field(default_factory=list)
    yield_text: str = ""
    arrow_type: str = "single"
    structures_above: list[dict[str, Any]] = field(default_factory=list)
    structures_below: list[dict[str, Any]] = field(default_factory=list)

    def to_step_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "reactants": [dict(x) for x in self.reactants], "products": [dict(x) for x in self.products],
            "reagents_above": list(self.reagents_above), "conditions_below": list(self.conditions_below),
            "yield": self.yield_text, "arrow_type": self.arrow_type,
        }
        if self.structures_above:
            out["structures_above"] = [dict(x) for x in self.structures_above]
        if self.structures_below:
            out["structures_below"] = [dict(x) for x in self.structures_below]
        return out


@dataclass
class LiteratureExtractionResult:
    title: str = ""
    source_format: str = "text"
    sections: list[LiteratureSection] = field(default_factory=list)
    steps: list[LiteratureStepRecord] = field(default_factory=list)
    si_records: list[SICompoundRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    markdown_table: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "source_format": self.source_format, "section_count": len(self.sections),
                "step_count": len(self.steps), "si_count": len(self.si_records),
                "steps": [st.to_step_dict() for st in self.steps],
                "si_records": [r.to_dict() for r in self.si_records], "warnings": list(self.warnings)}


# ------------------------------------------------------------ 文档读取（零新增硬依赖）

def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _docx_paragraph_text(p_elem: ET.Element) -> str:
    parts: list[str] = []
    for node in p_elem.iter():
        lt = _local_tag(node.tag)
        if lt == "t" and node.text:
            parts.append(node.text)
        elif lt == "tab":
            parts.append("\t")
        elif lt in ("br", "cr"):
            parts.append("\n")
    return "".join(parts).strip()


def _docx_table_lines(tbl_elem: ET.Element) -> list[str]:
    rows_out: list[str] = []
    for tr in tbl_elem:
        if _local_tag(tr.tag) != "tr":
            continue
        cells = [
            " ".join(t for t in (_docx_paragraph_text(p) for p in tc if _local_tag(p.tag) == "p") if t).strip()
            for tc in tr if _local_tag(tc.tag) == "tc"
        ]
        if any(cells):
            rows_out.append(" | ".join(cells))
    return rows_out


def extract_docx_text(path: str | pathlib.Path) -> str:
    """使用 zipfile + ElementTree 纯 Python 解析 .docx（段落 w:p 与表格 w:tbl）。"""
    p = pathlib.Path(path)
    if not p.exists() or not p.is_file():
        raise IRValidationError(f"DOCX 文件不存在：{p}")
    try:
        zf = zipfile.ZipFile(p, "r")
    except (zipfile.BadZipFile, OSError) as e:
        raise IRValidationError(f"无法打开 DOCX 文件（文件损坏或非合法 zip 格式）：{p}（{e}）") from e
    with zf:
        if "word/document.xml" not in zf.namelist():
            raise IRValidationError(f"无效的 DOCX 文件（缺少 word/document.xml）：{p}")
        try:
            root = ET.fromstring(zf.read("word/document.xml"))
        except (KeyError, OSError, ET.ParseError) as e:
            raise IRValidationError(f"解析 DOCX 正文 XML 失败：{p}（{e}）") from e
    body = next((c for c in root if _local_tag(c.tag) == "body"), root)
    lines: list[str] = []
    def _collect_docx(el: ET.Element) -> None:
        lt = _local_tag(el.tag)
        if lt == "p":
            if txt := _docx_paragraph_text(el):
                lines.append(txt)
        elif lt == "tbl":
            lines.extend(_docx_table_lines(el))
    for elem in body:
        if _local_tag(elem.tag) == "sdt":
            for sub in elem.iter():
                _collect_docx(sub)
        else:
            _collect_docx(elem)
    return "\n".join(lines).strip()


def extract_pdf_text(path: str | pathlib.Path) -> tuple[str, list[str]]:
    """可选懒导入 pypdf（降级 PyPDF2）逐页提取 PDF 文本；缺依赖或扫描件给出清晰中文提示。"""
    p = pathlib.Path(path)
    if not p.exists() or not p.is_file():
        raise IRValidationError(f"PDF 文件不存在：{p}")
    try:
        import pypdf  # type: ignore[import-not-found]
        reader_cls = pypdf.PdfReader
    except ImportError:
        try:
            import PyPDF2  # type: ignore[import-not-found]
            reader_cls = PyPDF2.PdfReader
        except ImportError as e:
            raise IRValidationError("读取 .pdf 文件需要可选依赖 pypdf（当前未安装）。可运行 `pip install pypdf` 安装，或直接复制 PDF 中的实验段纯文本粘贴给 ChemChat。") from e
    try:
        pages = [t.strip() for page in reader_cls(str(p)).pages if (t := (page.extract_text() or "")).strip()]
    except Exception as e:                                           # noqa: BLE001
        raise IRValidationError(f"解析 PDF 文件失败：{p}（{e}）") from e
    joined = "\n\n".join(pages).strip()
    return joined, ([] if joined else [f"PDF 文件（{p.name}）未提取到可选中文本，可能为扫描件图片型 PDF；建议先进行 OCR 识别，或直接复制实验段纯文本粘贴。"])


def read_literature_document(path: str | pathlib.Path) -> tuple[str, str, list[str]]:
    """统一读取 .txt / .md / .docx / .pdf 文献文件，返回 (text, ext_fmt, warnings)。"""
    p = pathlib.Path(path)
    if not p.exists() or not p.is_file():
        raise IRValidationError(f"文献文件不存在：{p}")
    ext = p.suffix.lower()
    if ext == ".docx":
        text = extract_docx_text(p)
        return text, "docx", ([f"DOCX 文件（{p.name}）正文为空。"] if not text else [])
    if ext == ".pdf":
        text, warns = extract_pdf_text(p)
        return text, "pdf", warns
    if ext in (".txt", ".md", ".markdown", ".csv", ".tsv", ".smi", ""):
        try:
            raw = p.read_bytes()
        except OSError as e:
            raise IRValidationError(f"无法读取文献文件 {p}：{e}") from e
        warns: list[str] = []
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = raw.decode("gb18030")
            except UnicodeDecodeError:
                text = raw.decode("utf-8", errors="replace")
                warns.append(f"文件 {p.name} 存在非 UTF-8/GB18030 字符，已按容错模式解码。")
        fmt = "md" if ext in (".md", ".markdown") else (ext.lstrip(".") or "txt")
        return text.strip(), fmt, warns
    if ext == ".doc":
        raise IRValidationError(f"暂不支持旧版二进制 .doc 格式（{p.name}），请另存为 .docx 或直接粘贴纯文本。")
    raise IRValidationError(f"不支持的文献文件格式 {ext!r}，支持：.txt, .md, .docx, .pdf")


# ------------------------------------------------------------ 多 Procedure / Step / 化合物切分

_SECTION_HEADING_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat, flags)
    for pat, flags in (
        (r"^#{1,6}\s+(.+?)\s*$", 0),
        (r"^(?:General\s+Procedure|Procedure|Method)\s+[A-Z0-9]+(?:\s*[:.\-–—].*)?$", re.IGNORECASE),
        (r"^(?:Step|Stage)\s+\d+(?:\s*[:.\-–—].*)?$", re.IGNORECASE),
        (r"^(?:Synthesis|Preparation)\s+of\s+.+$", re.IGNORECASE),
        (r"^Compound\s+[A-Za-z]?\d+[a-zA-Z]?(?:\s*[:.\-–—(\[].*)?$", re.IGNORECASE),
        (r"^(?:步骤\s*[一二三四五六七八九十\d]+|第\s*[一二三四五六七八九十\d]+\s*步)(?:\s*[:：.\-–—].*)?$", 0),
        (r"^(?:通用方法|实验步骤|制备方法|合成步骤)(?:\s*[A-Z0-9一二三四五六七八九十]+)?(?:\s*[:：.\-–—].*)?$", 0),
        (r"^(?:化合物|产物)\s*[A-Za-z]?\d+[a-zA-Z]?(?:\s*[:：.\-–—(（\[].*)?$", 0),
        (r"^.{2,64}的(?:合成|制备)(?:\s*[（(][A-Za-z]?\d+[a-zA-Z]?[）)])?\s*[:：]?$", 0),
    )
)
_INLINE_CODE_HEADER_RE = re.compile(
    r"^(?:(?P<code1>(?:[A-Z]{1,3}-)?\d+[a-zA-Z]?)\s*[:：]\s*(?P<name1>.{2,80})|"
    r"(?P<name2>[A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9\u4e00-\u9fff\s,\-'()]{1,72})\s*[（(](?P<code2>(?:[A-Z]{1,3}-)?\d+[a-zA-Z]?)[）)]\s*[:：.]?)$"
)
_CODE_IN_HEADING_RE = re.compile(
    r"(?:[（(]\s*(?P<pcode>(?:[A-Z]{1,4}-)?\d+[a-zA-Z]?)\s*[）)]|"
    r"(?:Compound|化合物|产物)\s*(?P<ccode>(?:[A-Z]{1,4}-)?\d+[a-zA-Z]?)\b|"
    r"^(?P<lcode>(?:[A-Z]{1,4}-)?\d+[a-zA-Z]?)\s*[:：\-–—])",
    re.IGNORECASE,
)
_DATA_LINE_PREFIX_RE = re.compile(
    r"^(?:Reactants?|Substrates?|Products?|Reagents?|Conditions?|SMILES|HRMS|1H NMR|13C NMR|Yield|mp|m\.p\.|底物|反应物|产物|试剂|条件|收率|熔点|分子式)\b",
    re.IGNORECASE,
)


def _extract_code_and_name_from_heading(heading: str) -> tuple[str, str]:
    h = re.sub(r"^#{1,6}\s+", "", (heading or "").strip()).strip()
    if not h:
        return "", ""
    m_code = _CODE_IN_HEADING_RE.search(h)
    code = (m_code.group("pcode") or m_code.group("ccode") or m_code.group("lcode") or "").strip() if m_code else ""
    name = h
    for pat, fl in (
        (r"^(?:General\s+Procedure|Procedure|Method)\s+[A-Z0-9]+\s*[:.\-–—]?\s*", re.IGNORECASE),
        (r"^(?:Step|Stage)\s+\d+\s*[:.\-–—]?\s*", re.IGNORECASE),
        (r"^(?:Synthesis|Preparation)\s+of\s+", re.IGNORECASE),
        (r"^(?:Compound|化合物|产物)\s*(?:[A-Za-z]?\d+[a-zA-Z]?)?\s*[:：.\-–—]?\s*", re.IGNORECASE),
        (r"^(?:步骤\s*[一二三四五六七八九十\d]+|第\s*[一二三四五六七八九十\d]+\s*步)\s*[:：.\-–—]?\s*", 0),
        (r"^(?:通用方法|实验步骤|制备方法|合成步骤)(?:\s*[A-Z0-9一二三四五六七八九十]+)?\s*[:：.\-–—]?\s*", 0),
        (r"的(?:合成|制备)\s*(?:[（(][^）)]+[）)])?\s*[:：]?$", 0),
    ):
        name = re.sub(pat, "", name, flags=fl)
    if code:
        name = re.sub(rf"\s*[（(]\s*{re.escape(code)}\s*[）)]\s*", " ", name)
        name = re.sub(rf"^{re.escape(code)}\s*[:：\-–—]\s*", "", name)
    return code, name.strip(" :：.-–—")


def _is_section_heading(line: str, prev_blank: bool) -> bool:
    s = line.strip()
    if not s or len(s) > 140 or _DATA_LINE_PREFIX_RE.match(s):
        return False
    if any(pat.match(s) for pat in _SECTION_HEADING_PATTERNS):
        return True
    if prev_blank and len(s) <= 90 and not s.endswith(("。", ";", "；")):
        m = _INLINE_CODE_HEADER_RE.match(s)
        if m:
            cand = (m.group("name1") or m.group("name2") or "").strip()
            return bool(cand and not re.search(r"\b(?:was|were|added|stirred|heated|afford|yield|mL|mmol|HRMS)\b", cand, re.IGNORECASE))
    return False


def split_literature_sections(text: str) -> list[LiteratureSection]:
    """将中英文文献实验段按 Procedure / Step / 化合物 / Markdown 标题切分为有序分段。"""
    src = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not src:
        return []
    raw_chunks: list[tuple[str, list[str]]] = []
    cur_h, cur_lines, prev_blank = "", [], True
    for ln in src.split("\n"):
        s = ln.strip()
        if not s:
            if cur_lines:
                cur_lines.append("")
            prev_blank = True
            continue
        if _is_section_heading(s, prev_blank):
            if cur_h or any(x.strip() for x in cur_lines):
                raw_chunks.append((cur_h, cur_lines))
            cur_h = re.sub(r"^#{1,6}\s+", "", s).strip()
            cur_lines, prev_blank = [], False
            continue
        cur_lines.append(ln)
        prev_blank = False
    if cur_h or any(x.strip() for x in cur_lines):
        raw_chunks.append((cur_h, cur_lines))

    chunks = [(h, "\n".join(ls).strip()) for h, ls in raw_chunks if "\n".join(ls).strip() or len(raw_chunks) == 1]
    if not chunks:
        h0 = raw_chunks[0][0] if raw_chunks else ""
        c0, n0 = _extract_code_and_name_from_heading(h0)
        return [LiteratureSection(index=1, heading=h0, compound_code=c0, compound_name=n0, body=src)]

    sections: list[LiteratureSection] = []
    for idx, (h, body) in enumerate(chunks, start=1):
        code, name = _extract_code_and_name_from_heading(h)
        if not code and body:
            mb = re.search(
                r"(?:(?:afforded|gave|yielded|obtained|得到|制得|生成)\s+(?:compound\s+|产物\s*|化合物\s*)?[^（(\n]{0,40}?[（(](?P<c1>(?:[A-Z]{1,3}-)?\d+[a-zA-Z]?)[）)]|"
                r"\b(?:compound|化合物|产物)\s+(?P<c2>(?:[A-Z]{1,3}-)?\d+[a-zA-Z]?)\b)",
                body[:320],
                re.IGNORECASE,
            )
            if mb:
                code = (mb.group("c1") or mb.group("c2") or "").strip()
        sections.append(LiteratureSection(index=idx, heading=h, compound_code=code, compound_name=name, body=body or h))
    return sections


# ------------------------------------------------------------ 中英文反应条件、试剂与收率抽取

_MP_STRIP_RE = re.compile(
    r"(?i)(?:\bm\.?\s*p\.?|melting\s+point|熔点)\s*[:：]?\s*[<>~≈]?\s*\d+(?:\.\d+)?(?:\s*[-–—~]\s*\d+(?:\.\d+)?)?\s*(?:°\s*C|℃|度)?(?:\s*\(dec\.?\))?"
)
_CHROM_STRIP_RE = re.compile(
    r"(?i)(?:purified\s+by\s+(?:flash\s+)?(?:silica\s+gel\s+)?(?:column\s+)?chromatography[^.\n]*|柱层析[^。\n]*|洗脱剂[^。\n]*|eluent[^.\n]*)"
)
_TEMP_RANGE_RE = re.compile(
    r"(?i)(?:(?P<t1>-?\d+(?:\.\d+)?)\s*(?:°\s*C|℃|deg\s*C|度)?\s*(?:to|→|->|至|升温至|升至|回温至)\s*"
    r"(?P<t2>rt|r\.t\.|room\s+temperature|室温|reflux|回流|-?\d+(?:\.\d+)?\s*(?:°\s*C|℃|deg\s*C|度))"
    r"|(?P<ice>ice\s+bath|冰浴)\s*(?:to|→|->|至|升温至|升至|回温至)\s*(?P<t3>rt|r\.t\.|room\s+temperature|室温|-?\d+(?:\.\d+)?\s*(?:°\s*C|℃|deg\s*C|度)))"
)
_TEMP_SINGLE_RE = re.compile(
    r"(?i)(?:(?P<deg>-?\d+(?:\.\d+)?)\s*(?:°\s*C|℃|deg\s*C\b|度)|\b(?P<en_word>rt|r\.t\.|room\s+temperature|reflux|ice\s+bath)\b|(?P<zh_word>室温|回流|冰浴))"
)
_TIME_BI_RE = re.compile(
    r"(?i)(?:\b(?P<v1>\d+(?:\.\d+)?)\s*(?P<u1>hours?|hrs?|h|minutes?|mins?|min|days?|d)\b"
    r"|(?P<v2>\d+(?:\.\d+)?)\s*(?P<u2>小时|分钟|天)|\b(?P<en_on>overnight)\b|(?P<zh_on>过夜))"
)
_ATM_BI_RE = re.compile(
    r"(?i)(?:\b(?:under|in)\s+(?:an?\s+)?(?P<a1>N2|Ar|argon|nitrogen|air|O2|oxygen)\b"
    r"|\b(?P<a2>N2|Ar|argon|nitrogen|O2|oxygen)\s+(?:atmosphere|balloon|protection|gas)\b|(?P<a3>氮气|氩气|氧气|空气))"
)
_YIELD_BI_RE = re.compile(
    r"(?i)(?:(?:isolated\s+)?yield(?:\s+of)?\s*[:=：]?\s*(?P<y1>\d+(?:\.\d+)?)\s*%"
    r"|(?P<y2>\d+(?:\.\d+)?)\s*%\s*(?:isolated\s+|overall\s+)?yield"
    r"|(?:收率|产率)(?:为|约)?\s*[:=：]?\s*(?P<y3>\d+(?:\.\d+)?)\s*%"
    r"|[（(][^）)\n]{0,40}?(?:mg|g|mmol)\s*[,，]\s*(?P<y4>\d+(?:\.\d+)?)\s*%(?:\s*yield)?[）)])"
)

_SOLVENT_PATTERNS_BI = tuple((k, re.compile(p, re.IGNORECASE)) for k, p in (
    ("THF", r"(?:\b(?:dry\s+|anhydrous\s+)?(?:THF|tetrahydrofuran)\b|四氢呋喃)"),
    ("DCM", r"(?:\b(?:dry\s+|anhydrous\s+)?(?:DCM|CH2Cl2|dichloromethane)\b|二氯甲烷)"),
    ("DMF", r"(?:\b(?:dry\s+|anhydrous\s+)?(?:DMF|dimethylformamide)\b|二甲基甲酰胺)"),
    ("DMSO", r"(?:\b(?:dry\s+|anhydrous\s+)?DMSO\b|二甲基亚砜)"),
    ("MeCN", r"(?:\b(?:dry\s+|anhydrous\s+)?(?:MeCN|CH3CN|acetonitrile)\b|乙腈)"),
    ("MeOH", r"(?:\b(?:MeOH|methanol)\b|甲醇)"), ("EtOH", r"(?:\b(?:EtOH|ethanol)\b|乙醇)"),
    ("Et2O", r"(?:\b(?:Et2O|diethyl\s+ether)\b|乙醚)"), ("EtOAc", r"(?:\b(?:EtOAc|ethyl\s+acetate)\b|乙酸乙酯)"),
    ("toluene", r"(?:\btoluene\b|(?<![二三四邻间对])甲苯)"), ("dioxane", r"(?:\b(?:1,4-)?dioxane\b|(?:1,4-)?二氧六环)"),
    ("DCE", r"(?:\b(?:DCE|1,2-dichloroethane)\b|二氯乙烷)"), ("CHCl3", r"(?:\b(?:CHCl3|chloroform)\b|氯仿|三氯甲烷)"),
    ("AcOH", r"(?:\b(?:AcOH|HOAc|acetic\s+acid)\b|冰醋酸|乙酸(?!乙酯|甲酯|丁酯|钠|钾|钯|酐))"),
    ("H2O", r"(?:\b(?:H2O|water)\b|(?<![无脱除冰排热冷])水(?=[溶液/（(\s,，中]|$))"),
))
_REAGENT_PATTERNS_BI = tuple((k, re.compile(p)) for k, p in (
    ("Pd(PPh3)4", r"Pd\(PPh3\)4"), ("Pd(OAc)2", r"Pd\(OAc\)2"), ("Pd(dppf)Cl2", r"Pd\(dppf\)Cl2"),
    ("Pd2(dba)3", r"Pd2\(dba\)3"), ("Pd/C", r"(?i)(?:\d+%\s*)?Pd/C\b|钯碳"),
    ("K2CO3", r"\bK2CO3\b|碳酸钾"), ("Cs2CO3", r"\bCs2CO3\b|碳酸铯"), ("Na2CO3", r"\bNa2CO3\b|碳酸钠"),
    ("NaHCO3", r"\bNaHCO3\b|碳酸氢钠"), ("K3PO4", r"\bK3PO4\b|磷酸钾"),
    ("NaOH", r"\bNaOH\b|氢氧化钠"), ("KOH", r"\bKOH\b|氢氧化钾"), ("LiOH", r"\bLiOH\b|氢氧化锂"),
    ("Et3N", r"\b(?:Et3N|NEt3|TEA)\b|三乙胺"), ("DIPEA", r"\b(?:DIPEA|DIEA|i-?Pr2NEt)\b"),
    ("DMAP", r"\bDMAP\b"), ("EDCI", r"\b(?:EDCI|EDC(?:\·HCl|\.HCl)?)\b"), ("HATU", r"\bHATU\b"),
    ("HOBt", r"\bHOBt\b"), ("DCC", r"\bDCC\b"), ("NaBH4", r"\bNaBH4\b|硼氢化钠"),
    ("LiAlH4", r"\b(?:LiAlH4|LAH)\b|氢化铝锂"), ("SOCl2", r"\bSOCl2\b|氯化亚砜"),
    ("Ac2O", r"\bAc2O\b|乙酸酐|醋酸酐"), ("TFA", r"\bTFA\b|三氟乙酸"),
    ("HCl", r"\bHCl\b|(?<!盐)盐酸"), ("H2SO4", r"\bH2SO4\b|硫酸(?!钠|镁|氢)"), ("HNO3", r"\bHNO3\b|硝酸"),
    ("NBS", r"\bNBS\b"), ("NIS", r"\bNIS\b"), ("mCPBA", r"(?i)\bm-?CPBA\b"),
    ("CuI", r"\bCuI\b|碘化亚铜"), ("PPh3", r"(?<!Pd\()\bPPh3\b|三苯基膦"),
    ("BINAP", r"\bBINAP\b"), ("XPhos", r"\bXPhos\b"),
    ("H2", r"\bH2\b(?:\s*\(|(?=\s*(?:balloon|gas|atmosphere|,|，|/|。|$)))|氢气"),
    ("NaH", r"\bNaH\b|氢化钠"), ("n-BuLi", r"\bn-?BuLi\b|正丁基锂"),
    ("KOtBu", r"\b(?:KOtBu|t-?BuOK|KOt-Bu)\b|叔丁醇钾"), ("BBr3", r"\bBBr3\b|三溴化硼"),
    ("AlCl3", r"\bAlCl3\b|三氯化铝|氯化铝"), ("TBAF", r"\bTBAF\b"), ("Boc2O", r"\bBoc2O\b"),
    ("TsCl", r"\bTsCl\b"), ("MsCl", r"\bMsCl\b"),
))
_KNOWN_SOLVENTS_LOWER = {k.lower(): k for k, _ in _SOLVENT_PATTERNS_BI}
_ALCL3_RE = re.compile(r"(?i)\bAlCl3\b|三氯化铝|氯化铝")
_ETHER_SOLV_RE = re.compile(r"(?i)\b(?:THF|Et2O|dioxane|1,4-dioxane|diethyl\s+ether|tetrahydrofuran)\b|四氢呋喃|乙醚|二氧六环")
_PD_COUPLING_RE = re.compile(r"(?i)Pd\(PPh3\)4|Pd\(OAc\)2|Pd\(dppf\)Cl2|Pd2\(dba\)3|Pd\(PPh3\)2Cl2")
_NEG_TEMP_TOK_RE = re.compile(r"(?:^|[\s,;(])[-−](\d+(?:\.\d+)?)\s*(?:°\s*C|℃)")


def _norm_temp_endpoint(tok: str) -> str:
    s = _norm_chem_text(tok).strip()
    low = s.lower()
    if low in ("rt", "r.t.", "room temperature", "室温"):
        return "rt"
    if low in ("reflux", "回流"):
        return "reflux"
    if low in ("ice bath", "冰浴"):
        return "0 °C"
    m = re.match(r"(-?\d+(?:\.\d+)?)", s)
    return f"{m.group(1)} °C" if m else s


def _localize_cond_token(tok: str, locale: str) -> str:
    """显式 locale='zh' 时将纯英文时间/温度体例统一为中文（过夜/室温/回流/至室温/小时）。"""
    s = (tok or "").strip()
    if not s or (locale or "auto").strip().lower() != "zh":
        return s
    low = s.lower()
    if low == "overnight":
        return "过夜"
    if low in ("rt", "r.t.", "room temperature"):
        return "室温"
    if low == "reflux":
        return "回流"
    if m_tr := re.fullmatch(r"(?i)(-?\d+(?:\.\d+)?\s*°\s*C)\s+to\s+(rt|r\.t\.|reflux|-?\d+(?:\.\d+)?\s*°\s*C)", s):
        t1 = _display_minus(re.sub(r"\s*°\s*C", " °C", m_tr.group(1)))
        t2_raw = m_tr.group(2).strip()
        t2 = {"rt": "室温", "r.t.": "室温", "reflux": "回流"}.get(t2_raw.lower())
        return f"{t1} 至{t2}" if t2 else f"{t1} 至 {_display_minus(re.sub(r'\s*°\s*C', ' °C', t2_raw))}"
    if m_tm := re.fullmatch(r"(?i)(\d+(?:\.\d+)?)\s*(h|hr|hrs|hours?|min|mins?|minutes?|d|days?)", s):
        u = m_tm.group(2).lower()
        return f"{m_tm.group(1)} {'小时' if u.startswith('h') else ('分钟' if u.startswith('m') else '天')}"
    return s


def _merge_cosolvents(items: list[str]) -> list[str]:
    """将同一条件列表中的 >=2 个独立已知纯溶剂条目合并为斜杠共溶剂格式（如 dioxane/H2O）。"""
    solv_idxs = [i for i, x in enumerate(items) if "/" not in x and x.strip().lower() in _KNOWN_SOLVENTS_LOWER]
    if len(solv_idxs) < 2:
        return items
    merged_str = "/".join(_KNOWN_SOLVENTS_LOWER[items[i].strip().lower()] for i in solv_idxs)
    out: list[str] = []
    drop = set(solv_idxs[1:])
    for i, x in enumerate(items):
        if i == solv_idxs[0]:
            out.append(merged_str)
        elif i not in drop:
            out.append(x)
    return out


def extract_bilingual_conditions(text: str, *, locale: str = "auto") -> dict[str, Any]:
    """从中英文实验描述中抽取温度、时间、溶剂（按原文出现顺序）、气氛、收率及常见试剂/催化剂。"""
    src_full = _norm_chem_text(text or "")
    src_rxn = re.sub(r"(?i)HRMS[^\n。.]*", " ", _CHROM_STRIP_RE.sub(" ", _MP_STRIP_RE.sub(" ", src_full)))
    zh_mode = (locale or "auto").strip().lower() == "zh"

    temperature = ""
    if m_tr := _TEMP_RANGE_RE.search(src_rxn):
        t_start = "0 °C" if m_tr.group("ice") else _norm_temp_endpoint(m_tr.group("t1"))
        t_end = _norm_temp_endpoint(m_tr.group("t3") if m_tr.group("ice") else m_tr.group("t2"))
        temperature = f"{t_start} to {t_end}"
    elif m_ts := _TEMP_SINGLE_RE.search(src_rxn):
        temperature = f"{m_ts.group('deg')} °C" if m_ts.group("deg") else _norm_temp_endpoint(m_ts.group("en_word") or m_ts.group("zh_word") or "")
        if m_ts.group("deg"):
            tail_after_t = src_rxn[m_ts.end():]
            if re.search(r"(?i)(?:warm(?:ed|ing)?\s+to\s+(?:r\.?t\.?|room\s+temperature)|(?:升|升温|回温|恢复)至室温)", tail_after_t):
                temperature = f"{temperature} to rt"
            elif re.search(r"(?i)(?:heat(?:ed|ing)?\s+to\s+reflux|(?:升|加热)至回流)", tail_after_t):
                temperature = f"{temperature} to reflux"

    time_str = ""
    if m_tm := _TIME_BI_RE.search(src_rxn):
        if m_tm.group("en_on") or m_tm.group("zh_on"):
            time_str = "overnight"
        elif m_tm.group("v1"):
            u = m_tm.group("u1").lower()
            time_str = f"{m_tm.group('v1')} {'h' if u.startswith('h') else ('min' if u.startswith('m') else 'd')}"
        elif m_tm.group("v2"):
            time_str = f"{m_tm.group('v2')} { {'小时': 'h', '分钟': 'min', '天': 'd'}.get(m_tm.group('u2'), m_tm.group('u2')) }"

    if zh_mode:
        temperature = _localize_cond_token(temperature, "zh")
        time_str = _localize_cond_token(time_str, "zh")

    solv_hits = [(m.start(), k) for k, pat in _SOLVENT_PATTERNS_BI if (m := pat.search(src_rxn))]
    solvents = [k for _, k in sorted(solv_hits)]
    atmosphere = ""
    if m_atm := _ATM_BI_RE.search(src_rxn):
        raw_a = (m_atm.group("a1") or m_atm.group("a2") or m_atm.group("a3") or "").strip().lower()
        atmosphere = {"n2": "N2", "nitrogen": "N2", "氮气": "N2", "ar": "Ar", "argon": "Ar", "氩气": "Ar",
                      "o2": "O2", "oxygen": "O2", "氧气": "O2", "air": "air", "空气": "air"}.get(raw_a, raw_a)
    yield_text = ""
    if m_y := _YIELD_BI_RE.search(src_full):
        val = m_y.group("y1") or m_y.group("y2") or m_y.group("y3") or m_y.group("y4")
        if val:
            yield_text = f"{val}%"
    reagents = [k for k, pat in _REAGENT_PATTERNS_BI if pat.search(src_rxn)]
    return {"temperature": temperature, "time": time_str, "solvents": solvents,
            "atmosphere": atmosphere, "yield_text": yield_text, "reagents": reagents}


# ------------------------------------------------------------ 离线 SMILES 解析与 HRMS 核对

_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_formula_counts(formula: str) -> dict[str, int]:
    """将分子式字符串（如 C13H12ONa / C15H15O2+ / C₁₅H₁₅O₂⁺ / [C15H16O2]2+）解析为元素计数字典。"""
    raw = (formula or "").strip()
    if not raw:
        return {}
    # 先剥离显式电荷标记：Unicode 上标电荷（如 ²⁺）、方括号外电荷（如 ]2+）、^/空格后电荷（如 ^2+ / 2+）
    raw = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]*[⁺⁻]+$", "", raw)
    raw = re.sub(r"\]\s*\d*[+-]+$", "", raw)
    raw = re.sub(r"(?:\^|\s+)\d*[+-]+$", "", raw)
    # 规范化下标/符号并去除空白、方括号及末尾裸单电荷 +/-（严禁误删紧邻 +/- 的原子下标如 O2+）
    s = re.sub(r"[+-]+$", "", re.sub(r"[\[\]\s]", "", _norm_chem_text(raw).strip()))
    if not s:
        return {}
    counts: dict[str, int] = {}
    pos = 0
    for m in _FORMULA_TOKEN_RE.finditer(s):
        if m.start() != pos:
            return {}
        counts[m.group(1)] = counts.get(m.group(1), 0) + (int(m.group(2)) if m.group(2) else 1)
        pos = m.end()
    return counts if pos == len(s) else {}


def _canon_smiles(smi: str) -> str:
    s = (smi or "").strip()
    if not s:
        return ""
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True) if mol is not None else ""
    except Exception:                                                # noqa: BLE001
        return ""


def _resolve_smiles_offline(name_or_smiles: str) -> str:
    """严格离线解析 SMILES（绝不发公网请求）：本地词典 -> 内置库 -> PubChem 缓存 -> 简式解析 -> 合法 SMILES。"""
    raw = (name_or_smiles or "").strip()
    if not raw:
        return ""
    try:
        from . import data, pubchem
        from .formula_parser import parse_condensed_formula
        for hit in (data.lookup_local_dict(raw), data.lookup_builtin(raw), pubchem.get_cached(raw, kind="name")):
            if hit and hit.get("smiles"):
                return _canon_smiles(str(hit["smiles"])) or str(hit["smiles"]).strip()
        if parsed := parse_condensed_formula(raw):
            return _canon_smiles(parsed) or parsed
    except Exception:                                                # noqa: BLE001
        pass
    if " " not in raw and (any(c in raw for c in "=#()[]@/\\.") or re.search(r"[a-z]\d", raw) or re.fullmatch(r"[BCNOPSFIbcnops\d]+", raw)):
        return _canon_smiles(raw)
    return ""


def verify_si_hrms(record: SICompoundRecord) -> HRMSVerification:
    """基于 RDKit 计算理论分子式、MW、Exact Mass 与 HRMS m/z，并核对报道实测值与报道分子式。"""
    from rdkit import Chem

    ion_source = (record.ion_source or "ESI").strip() or "ESI"
    raw_add = (record.adduct or "").strip()
    adduct_warn = ""
    if raw_add:
        try:
            adduct = normalize_adduct(raw_add)
        except IRValidationError:
            adduct, adduct_warn = "[M+H]+", f"无法识别的加合离子 {raw_add!r}，已按默认 [M+H]+ 核对。"
    else:
        adduct = "[M-H]-" if ion_source.upper().endswith("-") else "[M+H]+"

    ver = HRMSVerification(
        adduct=adduct, ion_source=ion_source,
        reported_formula=(record.reported_formula or "").strip(),
        reported_calc=record.reported_hrms_calc, reported_found=record.reported_hrms_found,
    )
    if adduct_warn:
        ver.warnings.append(adduct_warn)

    lbl = record.code or record.name or "化合物"
    smi = (record.smiles or "").strip()
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None:
        if smi:
            ver.warnings.append(f"{lbl} 的 SMILES 无法解析（{smi}），跳过 HRMS 核对。")
        elif ver.reported_found is not None or ver.reported_formula:
            ver.warnings.append(f"{lbl} 缺少有效 SMILES，无法执行 RDKit HRMS 理论核对。")
        record.hrms = ver
        return ver

    counts, mw, atoms_mono, exact_mass, mol_charge = compute_masses_from_mol(mol)
    neutral_plain, _, neutral_latex = hill_formula_parts(counts, mol_charge)
    record.calc_formula, record.calc_formula_latex = neutral_plain, neutral_latex
    record.mw, record.exact_mass = mw, exact_mass
    ver.calc_formula, ver.calc_formula_latex = neutral_plain, neutral_latex

    hrms_list = compute_hrms(counts, atoms_mono, mol_charge, [adduct])
    if not hrms_list:
        ver.warnings.append(f"{lbl} 无法计算加合离子 {adduct} 的理论 HRMS。")
        record.hrms = ver
        return ver

    h_res = hrms_list[0]
    ver.adduct = record.adduct = h_res.adduct
    ver.calc_mz = h_res.mz
    ver.calc_ion_formula, ver.calc_ion_formula_latex = h_res.ion_formula_plain, h_res.ion_formula_latex

    # 1. 分子式核对：元素计数字典同时比对中性 Hill 式与加合离子式
    ion_counts = parse_formula_counts(h_res.ion_formula_plain)
    if ver.reported_formula:
        rep_counts = parse_formula_counts(ver.reported_formula)
        if not rep_counts:
            ver.warnings.append(f"{lbl} 报道分子式 {ver.reported_formula!r} 无法解析。")
        elif rep_counts == counts or (ion_counts and rep_counts == ion_counts):
            ver.formula_match = True
        else:
            ver.formula_match = False
            ver.warnings.append(
                f"{lbl} 报道分子式 {ver.reported_formula} 与结构理论式不符"
                f"（理论中性式 {neutral_plain}，理论 {ver.adduct} 离子式 {ver.calc_ion_formula}）。"
            )

    # 2. HRMS m/z 偏差核对（<=5 ppm ok, 5-10 ppm warn, >10 ppm mismatch）
    if ver.reported_found is not None and ver.calc_mz and ver.calc_mz > 0:
        ver.delta_mda = (ver.reported_found - ver.calc_mz) * 1000.0
        ver.delta_ppm = (ver.reported_found - ver.calc_mz) / ver.calc_mz * 1e6
        abs_ppm = abs(ver.delta_ppm)
        if ver.formula_match is False:
            ver.status = "formula_mismatch"
            if abs_ppm > 10.0:
                ver.warnings.append(f"{lbl} HRMS 实测值 {ver.reported_found:.4f} 与理论值 {ver.calc_mz:.4f} 偏差过大（Δ={ver.delta_mda:+.2f} mDa / {ver.delta_ppm:+.2f} ppm）。")
        elif abs_ppm <= 5.0:
            ver.status = "ok"
        elif abs_ppm <= 10.0:
            ver.status = "warn"
            ver.warnings.append(f"{lbl} HRMS 偏差处于临界区间（5–10 ppm）：理论 {ver.calc_mz:.4f}，实测 {ver.reported_found:.4f}（Δ={ver.delta_mda:+.2f} mDa / {ver.delta_ppm:+.2f} ppm）。")
        else:
            ver.status = "mismatch"
            ver.warnings.append(f"{lbl} HRMS 实测值超差（>10 ppm）：理论 {ver.calc_mz:.4f}，实测 {ver.reported_found:.4f}（Δ={ver.delta_mda:+.2f} mDa / {ver.delta_ppm:+.2f} ppm），请核对结构或加合离子。")
    elif ver.formula_match is False:
        ver.status = "formula_mismatch"

    if ver.reported_calc is not None and ver.calc_mz is not None and abs(ver.reported_calc - ver.calc_mz) > 0.005:
        ver.warnings.append(f"{lbl} 文献报道理论值 ({ver.reported_calc:.4f}) 与 RDKit 精确计算值 ({ver.calc_mz:.4f}) 存在差异。")

    record.hrms = ver
    return ver


# ------------------------------------------------------------ SI 表征文本抽取与合并

_APPEARANCE_RE = re.compile(
    r"(?i)(?:\b(?:off-white|pale\s+yellow|light\s+yellow|bright\s+yellow|dark\s+yellow|white|yellow|colorless|colourless|"
    r"brown|pale\s+brown|red|orange|pink|green|blue|gray|grey|black)\s+"
    r"(?:crystalline\s+solid|amorphous\s+solid|fluffy\s+solid|needle-like\s+solid|solid|powder|needles|crystals|prism|oil|viscous\s+oil|liquid|foam|gum|wax|paste)\b"
    r"|(?:类白色|白色|淡黄色|浅黄色|黄色|亮黄色|橙色|红色|棕色|褐色|灰白色|无色)(?:针状晶体|晶体|粉末|固体|粘稠油状物|油状物|油状液体|液体|泡沫状固体))"
)
_MP_EXTRACT_RE = re.compile(
    r"(?i)(?:\bm\.?\s*p\.?|melting\s+point|熔点)\s*[:：]?\s*(?P<val>[<>~≈]?\s*\d+(?:\.\d+)?(?:\s*[-–—~]\s*\d+(?:\.\d+)?)?\s*(?:°\s*C|℃|度)?(?:\s*\(dec\.?\))?)"
)
_HRMS_LINE_RE = re.compile(r"(?i)(?:HRMS|高分辨质谱)(?P<tail>[^\n]{8,240})")
_ION_SOURCE_RE = re.compile(r"(?i)\b(ESI[+-]?|APCI[+-]?|EI[+-]?|MALDI[+-]?|FAB[+-]?|CI[+-]?)\b")
_ADDUCT_IN_TEXT_RE = re.compile(
    r"\[\s*(?:2\s*)?M\s*[+-]\s*(?:2\s*H|NH4|HCOO|HCO2|CH3COO|OAc|Na|K|Cl|H)?\s*\]\s*(?:2?[+-])?|\[\s*M\s*\]\s*[+-]",
    re.IGNORECASE,
)
_FORMULA_IN_HRMS_RE = re.compile(r"(?i)(?:for|式|分子式)\s*[:：]?\s*(?P<f>C\d+H\d+[A-Za-z0-9]*)|(?P<f2>\bC\d+H\d+[A-Za-z0-9]*\b)")
_CALC_NUM_RE = re.compile(r"(?i)(?:calcd\.?|calc\.?|calculated|理论值|计算值)[^0-9\n]{0,48}?(?P<num>\d{2,5}\.\d{2,6})")
_FOUND_NUM_RE = re.compile(r"(?i)(?:found|obs\.?|observed|measured|实测值|测得)[^0-9\n]{0,24}?(?P<num>\d{2,5}\.\d{2,6})")
_INLINE_SMILES_RE = re.compile(r"(?i)\bSMILES\s*[:：=]\s*(?P<smi>\S+)")
_STANDALONE_FORMULA_RE = re.compile(r"(?i)(?:Formula|分子式)\s*[:：=]\s*(?P<f>C\d+H\d+[A-Za-z0-9]*)")


def _parse_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    m = re.search(r"-?\d+(?:\.\d+)?", str(val).strip())
    return float(m.group(0)) if m else None


def _extract_si_from_section(sec: LiteratureSection) -> SICompoundRecord | None:
    full_txt = f"{sec.heading}\n{sec.body}".strip()
    norm_txt = _norm_chem_text(full_txt)
    m_app = _APPEARANCE_RE.search(full_txt)
    appearance = re.sub(r"\s+", " ", m_app.group(0)).strip() if m_app else ""

    melting_point = ""
    if m_mp := _MP_EXTRACT_RE.search(full_txt):
        mp_val = re.sub(r"\s+", " ", m_mp.group("val")).strip().replace("℃", "°C").replace("度", "°C")
        melting_point = mp_val if re.search(r"°\s*C", mp_val) else f"{mp_val} °C"

    yield_text = extract_bilingual_conditions(full_txt).get("yield_text", "")
    m_smi = _INLINE_SMILES_RE.search(full_txt)
    smiles = _canon_smiles(m_smi.group("smi").strip().rstrip(".,;。；")) if m_smi else ""

    ion_source, adduct, reported_formula = "ESI", "", ""
    reported_calc = reported_found = None
    if m_hrms := _HRMS_LINE_RE.search(norm_txt):
        tail = m_hrms.group("tail")
        if m_src := _ION_SOURCE_RE.search(tail):
            ion_source = m_src.group(1).upper()
        if m_add := _ADDUCT_IN_TEXT_RE.search(tail):
            adduct = re.sub(r"\s+", "", m_add.group(0))
        if m_f := _FORMULA_IN_HRMS_RE.search(tail):
            reported_formula = (m_f.group("f") or m_f.group("f2") or "").strip()
        if m_c := _CALC_NUM_RE.search(tail):
            reported_calc = _parse_float(m_c.group("num"))
        if m_fd := _FOUND_NUM_RE.search(tail):
            reported_found = _parse_float(m_fd.group("num"))
    if not reported_formula and (m_sf := _STANDALONE_FORMULA_RE.search(norm_txt)):
        reported_formula = m_sf.group("f").strip()

    if not any([appearance, melting_point, reported_formula, reported_calc is not None, reported_found is not None]):
        return None
    return SICompoundRecord(
        code=sec.compound_code, name=sec.compound_name, smiles=smiles,
        appearance=appearance, melting_point=melting_point, yield_text=yield_text,
        reported_formula=reported_formula, ion_source=ion_source, adduct=adduct,
        reported_hrms_calc=reported_calc, reported_hrms_found=reported_found,
    )


def _si_record_from_llm_dict(d: dict[str, Any]) -> SICompoundRecord:
    return SICompoundRecord(
        code=str(d.get("code") or d.get("label") or d.get("id") or "").strip(),
        name=str(d.get("name") or d.get("compound") or "").strip(),
        smiles=str(d.get("smiles") or "").strip(),
        appearance=str(d.get("appearance") or d.get("state") or d.get("physical_state") or "").strip(),
        melting_point=str(d.get("melting_point") or d.get("mp") or "").strip(),
        yield_text=str(d.get("yield") or d.get("yield_text") or "").strip(),
        reported_formula=str(d.get("reported_formula") or d.get("formula") or "").strip(),
        ion_source=str(d.get("ion_source") or "ESI").strip() or "ESI",
        adduct=str(d.get("adduct") or "").strip(),
        reported_hrms_calc=_parse_float(d.get("reported_hrms_calc") if d.get("reported_hrms_calc") is not None else d.get("hrms_calc")),
        reported_hrms_found=_parse_float(d.get("reported_hrms_found") if d.get("reported_hrms_found") is not None else d.get("hrms_found")),
    )


def _merge_si_record(primary: SICompoundRecord, fallback: SICompoundRecord) -> SICompoundRecord:
    return SICompoundRecord(
        code=primary.code or fallback.code, name=primary.name or fallback.name,
        smiles=primary.smiles or fallback.smiles, appearance=primary.appearance or fallback.appearance,
        melting_point=primary.melting_point or fallback.melting_point,
        yield_text=primary.yield_text or fallback.yield_text,
        reported_formula=primary.reported_formula or fallback.reported_formula,
        ion_source=primary.ion_source if (primary.ion_source and primary.ion_source != "ESI") else (fallback.ion_source or "ESI"),
        adduct=primary.adduct or fallback.adduct,
        reported_hrms_calc=primary.reported_hrms_calc if primary.reported_hrms_calc is not None else fallback.reported_hrms_calc,
        reported_hrms_found=primary.reported_hrms_found if primary.reported_hrms_found is not None else fallback.reported_hrms_found,
    )


# ------------------------------------------------------------ 步骤抽取与多步串联

_LABELED_REACTANTS_RE = re.compile(r"(?i)^(?:Reactants?|Substrates?|Starting\s+Materials?|底物|反应物|原料)\s*[:：]\s*(.+)$")
_LABELED_PRODUCTS_RE = re.compile(r"(?i)^(?:Products?|Target|产物|目标产物)\s*[:：]\s*(.+)$")
_LABELED_REAGENTS_RE = re.compile(r"(?i)^(?:Reagents?|Catalysts?|试剂|催化剂)\s*[:：]\s*(.+)$")
_LABELED_CONDITIONS_RE = re.compile(r"(?i)^(?:Conditions?|条件)\s*[:：]\s*(.+)$")
_ARROW_LINE_RE = re.compile(r"^(.+?)\s*(?:-->|->|=>|→|⟶)\s*(.+)$")


def _split_trailing_parens(text: str) -> tuple[str, str] | None:
    """从右向左按括号深度平衡拆出末尾成对圆括号内容，支持含嵌套括号的 SMILES。"""
    s = (text or "").strip()
    if not s or s[-1] not in (")", "）"):
        return None
    depth = 0
    for idx in range(len(s) - 1, -1, -1):
        ch = s[idx]
        if ch in (")", "）"):
            depth += 1
        elif ch in ("(", "（"):
            depth -= 1
            if depth == 0:
                head = s[:idx].strip()
                inside = s[idx + 1 : -1].strip()
                return (head, inside) if head and inside else None
    return None


def _parse_species_tokens(raw_line: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    code_re = re.compile(r"^(?:[A-Z]{1,3}-)?\d+[a-zA-Z]?$")
    for tok in (p.strip() for p in re.split(r"\s+\+\s+|[;；]", raw_line) if p.strip()):
        name, label, smi = tok, "", ""
        for _ in range(2):
            pair = _split_trailing_parens(name)
            if not pair:
                break
            head, inside = pair
            if not label and code_re.fullmatch(inside):
                name, label = head, inside
                continue
            if not smi:
                if re.search(r"[,，]", inside):
                    p1, p2 = [x.strip() for x in re.split(r"[,，]", inside, maxsplit=1)]
                    if not label and code_re.fullmatch(p1) and (cand2 := _canon_smiles(p2)):
                        name, label, smi = head, p1, cand2
                        continue
                if cand := _canon_smiles(inside):
                    name, smi = head, cand
                    continue
            break
        if not smi:
            smi = _resolve_smiles_offline(name)
        sp: dict[str, Any] = {"name": name}
        if smi:
            sp["smiles"] = smi
        if label:
            sp["label"] = label
        out.append(sp)
    return out


def _enrich_step_conditions(step: LiteratureStepRecord, cond: dict[str, Any], *, fill_reagents_if_empty: bool = True, locale: str = "auto") -> None:
    """仅补缺、不覆盖：用抽取条件补全单步反应的试剂、共溶剂、温度、时间、气氛与收率。"""
    if (locale or "auto").strip().lower() == "zh":
        step.conditions_below = [_localize_cond_token(x, "zh") for x in step.conditions_below]
    ex = " ".join(step.conditions_below + step.reagents_above).lower()
    if fill_reagents_if_empty and not step.reagents_above:
        for r in cond.get("reagents") or []:
            if r.lower() not in ex:
                step.reagents_above.append(r)
                ex += " " + r.lower()
    new_solvs = [s for s in (cond.get("solvents") or []) if s.lower() not in ex]
    if new_solvs:
        joined_s = "/".join(new_solvs) if len(new_solvs) >= 2 else new_solvs[0]
        step.conditions_below.append(joined_s)
        ex += " " + joined_s.lower()
    step.conditions_below = _merge_cosolvents(step.conditions_below)
    if temp := _localize_cond_token(cond.get("temperature") or "", locale):
        t0 = _norm_chem_text(temp).split()[0]
        if temp.lower() not in ex and not (t0.lstrip("-").replace(".", "", 1).isdigit() and f"{t0}°" in _norm_chem_text(ex).replace(" ", "")):
            step.conditions_below.append(temp)
            ex += " " + temp.lower()
    if (t_val := _localize_cond_token(cond.get("time") or "", locale)) and t_val.lower() not in ex and t_val.replace(" ", "").lower() not in ex.replace(" ", ""):
        step.conditions_below.append(t_val)
        ex += " " + t_val.lower()
    if (atm := cond.get("atmosphere") or "") and atm.lower() not in ex:
        step.conditions_below.append(atm)
    if not step.yield_text and cond.get("yield_text"):
        step.yield_text = cond["yield_text"]


def _check_step_condition_chemistry(step: LiteratureStepRecord) -> list[str]:
    """轻量有机化学禁区自检：识别 AlCl3+醚类溶剂失活、极低温钯催化偶联等经典不兼容条件。"""
    warns: list[str] = []
    all_txt = " ".join(step.reagents_above + step.conditions_below)
    if _ALCL3_RE.search(all_txt) and _ETHER_SOLV_RE.search(all_txt):
        warns.append(f"步骤 {step.step_no}：AlCl3 与醚类溶剂（THF/Et2O）易发生强配位失活，常规傅克反应通常使用 DCM/DCE/硝基苯等非配位溶剂，请核对原文条件。")
    if _PD_COUPLING_RE.search(all_txt) and any((m := _NEG_TEMP_TOK_RE.search(c)) and float(m.group(1)) > 0.0 for c in step.conditions_below):
        warns.append(f"步骤 {step.step_no}：钯催化偶联反应在极低温（< 0 °C）下通常难以进行，请核对原文温度条件或步骤归属。")
    return warns


def _extract_steps_deterministically(sections: list[LiteratureSection], si_by_idx: dict[int, SICompoundRecord], *, locale: str = "auto") -> list[LiteratureStepRecord]:
    steps: list[LiteratureStepRecord] = []
    prev_prod: dict[str, Any] | None = None
    for sec in sections:
        reactants: list[dict[str, Any]] = []
        products: list[dict[str, Any]] = []
        reagents: list[str] = []
        conditions: list[str] = []
        for s in (ln.strip() for ln in sec.body.splitlines() if ln.strip()):
            if m := _LABELED_REACTANTS_RE.match(s):
                reactants.extend(_parse_species_tokens(m.group(1)))
            elif m := _LABELED_PRODUCTS_RE.match(s):
                products.extend(_parse_species_tokens(m.group(1)))
            elif m := _LABELED_REAGENTS_RE.match(s):
                reagents.extend(x.strip() for x in re.split(r"[,，;；]", m.group(1)) if x.strip())
            elif m := _LABELED_CONDITIONS_RE.match(s):
                conditions.extend(x.strip() for x in re.split(r"[,，;；]", m.group(1)) if x.strip())
            elif not reactants and not products and not re.search(r"(?i)(?:°\s*C|℃|\brt\b|室温|HRMS)", s):
                if m := _ARROW_LINE_RE.match(s):
                    lhs, rhs = _parse_species_tokens(m.group(1)), _parse_species_tokens(m.group(2))
                    if any(sp.get("smiles") for sp in lhs + rhs):
                        reactants.extend(lhs)
                        products.extend(rhs)
        if not products and sec.index in si_by_idx and si_by_idx[sec.index].smiles and (reactants or prev_prod is not None):
            si_r = si_by_idx[sec.index]
            p_sp: dict[str, Any] = {"name": si_r.name or si_r.code or f"Product {sec.index}", "smiles": si_r.smiles}
            if si_r.code:
                p_sp["label"] = si_r.code
            products.append(p_sp)
        if products and not reactants and prev_prod is not None:
            reactants.append(dict(prev_prod))
        if not products:
            continue
        if sec.compound_code and not products[0].get("label"):
            products[0]["label"] = sec.compound_code
        step = LiteratureStepRecord(
            step_no=len(steps) + 1, heading=sec.heading, reactants=reactants,
            products=products, reagents_above=reagents, conditions_below=conditions,
        )
        _enrich_step_conditions(
            step, extract_bilingual_conditions(f"{sec.heading}\n{sec.body}", locale=locale), locale=locale
        )
        steps.append(step)
        prev_prod = dict(products[0])
    return steps


def _match_section_for_step(step_idx: int, step_dict: dict[str, Any], sections: list[LiteratureSection], total: int) -> LiteratureSection | None:
    if not sections:
        return None
    if len(sections) == total:
        return sections[step_idx]
    keys = [str(sp.get(k) or "").strip().lower() for sp in (step_dict.get("products") or []) if isinstance(sp, dict) for k in ("label", "name") if str(sp.get(k) or "").strip()]
    for sec in sections:
        head = f"{sec.compound_code} {sec.compound_name} {sec.heading}".lower()
        if any(pk in head for pk in keys):
            return sec
    return sections[step_idx] if step_idx < len(sections) else sections[-1]


def extract_literature_batch(
    text: str = "",
    *,
    reaction_steps: list[dict[str, Any]] | None = None,
    si_entries: list[dict[str, Any]] | None = None,
    title: str = "",
    locale: str = "auto",
    table_format: str = "markdown",
    extract_si: bool = True,
    source_format: str = "text",
) -> LiteratureExtractionResult:
    """文献批量抽取总入口：分段切分 → 条件补全/兜底抽步 → SI 合并与 RDKit HRMS 核对 → Markdown 总表。"""
    src_text = (text or "").strip()
    sections = split_literature_sections(src_text)
    loc_req = (locale or "auto").strip().lower()
    eff_locale = loc_req if loc_req in ("zh", "en") else ("zh" if _has_cjk(f"{title} {src_text[:300]}") else "en")

    regex_si: list[SICompoundRecord] = []
    si_by_idx: dict[int, SICompoundRecord] = {}
    if extract_si or si_entries:
        for sec in sections:
            if rec := _extract_si_from_section(sec):
                regex_si.append(rec)
                si_by_idx[sec.index] = rec

    steps: list[LiteratureStepRecord] = []
    if reaction_steps:
        for idx, raw_st in enumerate(reaction_steps):
            if not isinstance(raw_st, dict):
                continue
            st = LiteratureStepRecord(
                step_no=idx + 1,
                reactants=[dict(x) for x in (raw_st.get("reactants") or []) if isinstance(x, dict)],
                products=[dict(x) for x in (raw_st.get("products") or []) if isinstance(x, dict)],
                reagents_above=[str(x).strip() for x in (raw_st.get("reagents_above") or []) if str(x).strip()],
                conditions_below=[str(x).strip() for x in (raw_st.get("conditions_below") or []) if str(x).strip()],
                yield_text=str(raw_st.get("yield") or raw_st.get("yield_text") or "").strip(),
                arrow_type=str(raw_st.get("arrow_type") or "single").strip() or "single",
                structures_above=[dict(x) for x in (raw_st.get("structures_above") or []) if isinstance(x, dict)],
                structures_below=[dict(x) for x in (raw_st.get("structures_below") or []) if isinstance(x, dict)],
            )
            if sec := _match_section_for_step(idx, raw_st, sections, len(reaction_steps)):
                st.heading = sec.heading
                _enrich_step_conditions(st, extract_bilingual_conditions(f"{sec.heading}\n{sec.body}", locale=eff_locale), locale=eff_locale)
            elif src_text and len(reaction_steps) == 1:
                _enrich_step_conditions(st, extract_bilingual_conditions(src_text, locale=eff_locale), locale=eff_locale)
            else:
                _enrich_step_conditions(st, {}, fill_reagents_if_empty=False, locale=eff_locale)
            steps.append(st)
    elif sections:
        steps = _extract_steps_deterministically(sections, si_by_idx, locale=eff_locale)

    merged_si: list[SICompoundRecord] = []
    if extract_si or si_entries:
        used: set[int] = set()
        for raw_e in (si_entries or []):
            if not isinstance(raw_e, dict):
                continue
            llm_r = _si_record_from_llm_dict(raw_e)
            hit = next(
                (i for i, rr in enumerate(regex_si) if i not in used and (
                    (llm_r.code and rr.code and llm_r.code.lower() == rr.code.lower())
                    or (llm_r.name and rr.name and llm_r.name.lower() == rr.name.lower())
                )),
                None,
            )
            if hit is not None:
                used.add(hit)
                merged_si.append(_merge_si_record(llm_r, regex_si[hit]))
            else:
                merged_si.append(llm_r)
        merged_si.extend(rr for i, rr in enumerate(regex_si) if i not in used)

    prod_by_code = {str(sp["label"]).strip().lower(): sp for st in steps for sp in st.products if str(sp.get("label") or "").strip()}
    prod_by_name = {str(sp["name"]).strip().lower(): sp for st in steps for sp in st.products if str(sp.get("name") or "").strip()}
    for idx, rec in enumerate(merged_si):
        linked = (prod_by_code.get(rec.code.lower()) if rec.code else None) or (prod_by_name.get(rec.name.lower()) if rec.name else None) or (
            steps[idx].products[0] if len(merged_si) == len(steps) and idx < len(steps) and steps[idx].products else None
        )
        if linked is not None:
            rec.smiles, rec.name, rec.code = rec.smiles or str(linked.get("smiles") or "").strip(), rec.name or str(linked.get("name") or "").strip(), rec.code or str(linked.get("label") or "").strip()
            if rec.smiles and not linked.get("smiles"):
                linked["smiles"] = rec.smiles
            if rec.code and not linked.get("label"):
                linked["label"] = rec.code
        rec.smiles = _resolve_smiles_offline(rec.name) if (not rec.smiles and rec.name) else (_canon_smiles(rec.smiles) or rec.smiles if rec.smiles else "")
        if not rec.yield_text and len(merged_si) == len(steps) and idx < len(steps):
            rec.yield_text = steps[idx].yield_text

    all_warnings: list[str] = []
    for st in steps:
        all_warnings.extend(w for w in _check_step_condition_chemistry(st) if w not in all_warnings)
    for rec in merged_si:
        ver = verify_si_hrms(rec)
        rec.warnings.extend(w for w in ver.warnings if w not in rec.warnings)
        all_warnings.extend(w for w in ver.warnings if w not in all_warnings)

    result = LiteratureExtractionResult(
        title=(title or "").strip(), source_format=source_format,
        sections=sections, steps=steps, si_records=merged_si, warnings=all_warnings,
    )
    result.markdown_table = format_literature_markdown(result, table_format=table_format, locale=locale)
    return result


# ------------------------------------------------------------ Markdown 总表渲染

def _resolve_locale(result: LiteratureExtractionResult, locale: str) -> str:
    loc = (locale or "auto").strip().lower()
    if loc in ("zh", "en"):
        return loc
    probe = [result.title] + [f"{s.heading} {s.body[:120]}" for s in result.sections[:3]] + [f"{r.name} {r.appearance}" for r in result.si_records[:3]]
    return "zh" if _has_cjk(" ".join(probe)) else "en"


def _fmt_species_cell(species_list: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for sp in species_list:
        lbl, nm = str(sp.get("label") or "").strip(), str(sp.get("name") or "").strip()
        if nm and lbl and lbl.lower() != nm.lower():
            parts.append(f"{nm} (**{lbl}**)")
        elif lbl:
            parts.append(f"**{lbl}**")
        elif nm:
            parts.append(nm)
        elif sp.get("smiles"):
            parts.append(f"`{sp['smiles']}`")
    return " + ".join(parts) if parts else "—"


def _fmt_status_cell(ver: HRMSVerification | None, zh: bool) -> str:
    st = ver.status if ver is not None else "unverified"
    mapping = (
        {"ok": "✅ 通过", "warn": "⚠️ 临界 (5–10 ppm)", "mismatch": "❌ 超差 (>10 ppm)", "formula_mismatch": "❌ 分子式不符", "unverified": "— 未核对"}
        if zh else
        {"ok": "✅ OK", "warn": "⚠️ Warn (5–10 ppm)", "mismatch": "❌ Mismatch (>10 ppm)", "formula_mismatch": "❌ Formula Mismatch", "unverified": "— Unverified"}
    )
    return mapping.get(st, st)


def format_literature_markdown(
    result: LiteratureExtractionResult,
    *,
    table_format: str = "markdown",
    locale: str = "auto",
) -> str:
    """生成可直接粘贴进 ELN / Word / LaTeX 的文献反应步骤与 SI HRMS 核对 Markdown 总表。"""
    zh = _resolve_locale(result, locale) == "zh"
    use_latex = (table_format or "markdown").strip().lower() == "latex"
    lines: list[str] = []
    if result.title:
        lines.extend([f"## {result.title}", ""])

    if result.steps:
        lines.extend([
            "### 反应步骤汇总表" if zh else "### Reaction Steps Summary",
            "",
            "| 步骤 | 底物 | 试剂与催化剂 | 反应条件 | 产物 | 收率 |" if zh else "| Step | Substrates | Reagents & Catalysts | Conditions | Products | Yield |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for st in result.steps:
            reag_s = ", ".join(st.reagents_above) if st.reagents_above else "—"
            cond_s = _display_minus(", ".join(st.conditions_below)) if st.conditions_below else "—"
            lines.append(
                f"| {st.step_no} | {_fmt_species_cell(st.reactants)} | {reag_s} | {cond_s} | {_fmt_species_cell(st.products)} | {st.yield_text or '—'} |"
            )
        lines.append("")

    if result.si_records:
        lines.extend([
            "### SI 表征与 HRMS 核对总表" if zh else "### SI Characterization & HRMS Verification",
            "",
            "| 编号 | 化合物 / 分子式 | 外观与熔点 | 收率 | 加合离子 | 理论 HRMS | 实测 HRMS | 偏差 (ΔmDa / ppm) | 核对状态 |"
            if zh else
            "| Code | Compound / Formula | Appearance & mp | Yield | Adduct | Calc. HRMS | Found HRMS | ΔmDa (ppm) | Status |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for idx, rec in enumerate(result.si_records, start=1):
            code_s = f"**{rec.code}**" if rec.code else f"#{idx}"
            f_disp = (f"${rec.calc_formula_latex}$" if (use_latex and rec.calc_formula_latex) else rec.calc_formula) if rec.calc_formula else rec.reported_formula
            cmpd_s = f"{rec.name} ({f_disp})" if (rec.name and f_disp) else (rec.name or f_disp or "—")
            app_s = "; ".join(x for x in (rec.appearance, f"mp {_display_minus(rec.melting_point)}" if rec.melting_point else "") if x) or "—"
            ver = rec.hrms
            adduct_s = (ver.adduct if ver and ver.adduct else rec.adduct) or "—"
            calc_v = ver.calc_mz if (ver and ver.calc_mz is not None) else rec.reported_hrms_calc
            found_v = ver.reported_found if (ver and ver.reported_found is not None) else rec.reported_hrms_found
            delta_s = f"{_display_minus(f'{ver.delta_mda:+.2f}')} mDa ({_display_minus(f'{ver.delta_ppm:+.2f}')} ppm)" if (ver and ver.delta_mda is not None and ver.delta_ppm is not None) else "—"
            lines.append(f"| {code_s} | {cmpd_s} | {app_s} | {rec.yield_text or '—'} | {adduct_s} | {f'{calc_v:.4f}' if calc_v is not None else '—'} | {f'{found_v:.4f}' if found_v is not None else '—'} | {delta_s} | {_fmt_status_cell(ver, zh)} |")
        lines.append("")

    if result.warnings:
        lines.extend(["### 核对提示与告警" if zh else "### Verification Alerts & Warnings", ""])
        lines.extend(f"- {_display_minus(w)}" for w in result.warnings)
        lines.append("")

    return "\n".join(lines).strip()
