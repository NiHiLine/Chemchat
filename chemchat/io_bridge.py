"""多源化学格式双向打通（Import & Export Bridge）。

支持：
  - 导入：批量 SMILES / InChI / CSV / TSV 一键解析（物理行号逐行报错，保留其余合法条目）；
    英文 Experimental Section 段落正则校对与条件补全（temperature / time / solvent / atmosphere / yield）。
  - 导出：选区或全画布导出 Canonical Isomeric SMILES、InChI、InChIKey、IUPAC Name、
    SVG / PNG、3D 初始构象（ETKDGv3 + MMFF94/UFF 优化与立体回检）为 MOL / SDF / XYZ。
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import datetime
import io
import pathlib
import re
from typing import Any, Callable

from .ir import (
    EXPORT_FORMATS,
    ExportIR,
    IRValidationError,
    ImportIR,
    ReactionPathwayIR,
)
from .lit_extract import (
    HRMSVerification,
    LiteratureExtractionResult,
    LiteratureSection,
    LiteratureStepRecord,
    SICompoundRecord,
    extract_bilingual_conditions,
    extract_docx_text,
    extract_literature_batch,
    extract_pdf_text,
    format_literature_markdown,
    read_literature_document,
    split_literature_sections,
    verify_si_hrms,
)
from .pubchem import fetch_name_by_smiles
from .selfcheck import cdxml_to_mols

_TEXT_ONLY_FORMATS = frozenset({"smiles", "inchi", "inchikey", "iupac"})
_3D_FORMATS = frozenset({"mol", "sdf", "xyz"})

_SMILES_HEADERS = frozenset({"smiles", "smi", "canonical_smiles", "isomeric_smiles"})
_INCHI_HEADERS = frozenset({"inchi"})
_NAME_HEADERS = frozenset({"name", "compound", "title", "名称", "化合物"})
_LABEL_HEADERS = frozenset({"label", "id", "编号", "标签"})


@dataclass
class ImportRow:
    """单条解析成功的导入记录。"""

    line_no: int
    raw: str
    smiles: str
    name: str = ""
    label: str = ""


@dataclass
class ImportLineError:
    """单行解析失败记录（物理行号从 1 开始）。"""

    line_no: int
    raw: str
    reason: str


@dataclass
class ImportResult:
    """批量结构导入解析结果。"""

    rows: list[ImportRow] = field(default_factory=list)
    errors: list[ImportLineError] = field(default_factory=list)
    fmt: str = "smiles"


@dataclass
class ExportEntry:
    """单个导出分子的标识符、文件路径与警告。"""

    name: str
    smiles: str = ""
    inchi: str = ""
    inchikey: str = ""
    iupac: str = ""
    force_field: str = ""
    files: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ExportReport:
    """多格式导出汇总报告。"""

    entries: list[ExportEntry] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    out_dir: str = ""
    sdf_path: str = ""


def _looks_like_header(cells: list[str]) -> bool:
    norm = {c.strip().lower() for c in cells if c.strip()}
    known = _SMILES_HEADERS | _INCHI_HEADERS | _NAME_HEADERS | _LABEL_HEADERS
    return bool(norm & known)


def detect_format(text: str) -> str:
    """自动识别文本格式：tsv / csv / inchi / smiles。"""
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "\t" in s:
            return "tsv"
        if "," in s:
            try:
                cells = next(csv.reader([s], delimiter=","))
            except csv.Error:
                cells = s.split(",")
            if len(cells) >= 2 and _looks_like_header(cells):
                return "csv"
            # 若不含引号逗号也可能是无表头 CSV（如 "CCO,ethanol"），避免把带逗号的特殊文本误判
            if len(cells) >= 2 and not s.startswith("InChI="):
                return "csv"
        if s.startswith("InChI="):
            return "inchi"
        return "smiles"
    return "smiles"


def _parse_mol_token(token: str):
    from rdkit import Chem

    tok = (token or "").strip()
    if not tok:
        return None, "空结构字符串"
    if tok.startswith("InChI="):
        try:
            mol = Chem.MolFromInchi(tok, sanitize=True, removeHs=True)
        except Exception as e:                                       # noqa: BLE001
            return None, f"无法解析 InChI：{e}"
        if mol is None:
            return None, "无法解析 InChI"
        return mol, ""
    mol = Chem.MolFromSmiles(tok)
    if mol is None:
        return None, "无法解析 SMILES"
    return mol, ""


def _canon_isomeric_smiles(mol) -> str:
    from rdkit import Chem

    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def parse_structures(text: str, fmt: str = "auto") -> ImportResult:
    """批量解析 SMILES / InChI / CSV / TSV；非法行逐行记录行号，保留其余合法条目。"""
    resolved_fmt = (fmt or "auto").strip().lower()
    if resolved_fmt == "auto":
        resolved_fmt = detect_format(text)

    if resolved_fmt in ("csv", "tsv"):
        return _parse_delimited(text, resolved_fmt)
    return _parse_line_format(text, resolved_fmt)


def _parse_line_format(text: str, fmt: str) -> ImportResult:
    rows: list[ImportRow] = []
    errors: list[ImportLineError] = []
    for line_no, raw_line in enumerate((text or "").splitlines(), start=1):
        s = raw_line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        token = parts[0]
        name = parts[1].strip() if len(parts) > 1 else ""
        mol, err = _parse_mol_token(token)
        if mol is None:
            errors.append(ImportLineError(line_no=line_no, raw=s, reason=err))
            continue
        rows.append(ImportRow(
            line_no=line_no,
            raw=s,
            smiles=_canon_isomeric_smiles(mol),
            name=name,
            label=name,
        ))
    return ImportResult(rows=rows, errors=errors, fmt=fmt)


def _parse_delimited(text: str, fmt: str) -> ImportResult:
    delim = "\t" if fmt == "tsv" else ","
    rows: list[ImportRow] = []
    errors: list[ImportLineError] = []
    col_map: dict[str, int] | None = None
    header_checked = False

    for line_no, raw_line in enumerate((text or "").splitlines(), start=1):
        s = raw_line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            cells = next(csv.reader([raw_line], delimiter=delim))
        except csv.Error as e:
            errors.append(ImportLineError(line_no=line_no, raw=s, reason=f"分隔符解析失败：{e}"))
            continue

        if not header_checked:
            header_checked = True
            if _looks_like_header(cells):
                col_map = {}
                for idx, h in enumerate(cells):
                    hl = h.strip().lower()
                    if hl in _SMILES_HEADERS and "smiles" not in col_map:
                        col_map["smiles"] = idx
                    elif hl in _INCHI_HEADERS and "inchi" not in col_map:
                        col_map["inchi"] = idx
                    elif hl in _NAME_HEADERS and "name" not in col_map:
                        col_map["name"] = idx
                    elif hl in _LABEL_HEADERS and "label" not in col_map:
                        col_map["label"] = idx
                continue

        def _cell(key: str, default_idx: int | None = None) -> str:
            if col_map is not None:
                idx = col_map.get(key)
            else:
                idx = default_idx
            if idx is None or idx >= len(cells):
                return ""
            return cells[idx].strip()

        smi_tok = _cell("smiles", 0 if col_map is None else None)
        inchi_tok = _cell("inchi", None)
        name = _cell("name", 1 if col_map is None else None)
        label = _cell("label", 2 if col_map is None else None)

        token = smi_tok or inchi_tok
        if token:
            mol, err = _parse_mol_token(token)
            if mol is None:
                errors.append(ImportLineError(line_no=line_no, raw=s, reason=err))
                continue
            rows.append(ImportRow(
                line_no=line_no,
                raw=s,
                smiles=_canon_isomeric_smiles(mol),
                name=name or label,
                label=label or name,
            ))
        elif name:
            # 仅含名称列，留待 compounds.resolve() 解析
            rows.append(ImportRow(
                line_no=line_no,
                raw=s,
                smiles="",
                name=name,
                label=label or name,
            ))
        else:
            errors.append(ImportLineError(line_no=line_no, raw=s, reason="缺少 SMILES、InChI 或化合物名称"))

    return ImportResult(rows=rows, errors=errors, fmt=fmt)


def load_import_source(ir: ImportIR) -> tuple[str, str]:
    """根据 ImportIR 读取文本内容并推断实际格式（支持 .txt / .md / .docx / .pdf 文献读取）。"""
    fmt = ir.format
    if ir.source == "file":
        p = pathlib.Path(ir.path)
        if not p.exists() or not p.is_file():
            raise IRValidationError(f"导入文件不存在：{ir.path}")
        ext = p.suffix.lower()
        if ir.kind in ("experimental", "literature") or ext in (".docx", ".pdf"):
            content, doc_fmt, _warns = read_literature_document(p)
            return content, (doc_fmt if fmt == "auto" else fmt)
        try:
            raw = p.read_bytes()
        except OSError as e:
            raise IRValidationError(f"无法读取导入文件 {ir.path}：{e}") from e
        try:
            content = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            content = raw.decode("gb18030", errors="replace")
        if fmt == "auto":
            fmt = {".csv": "csv", ".tsv": "tsv", ".smi": "smiles", ".txt": "txt", ".md": "md"}.get(ext, "auto")
        return content, fmt
    return ir.content, fmt


def format_import_report(result: ImportResult) -> str:
    """格式化批量导入统计与逐行错误报告。"""
    n_ok = len(result.rows)
    n_err = len(result.errors)
    lines = [f"导入解析完成：成功 {n_ok} 条 / 失败 {n_err} 条（格式：{result.fmt}）"]
    for err in result.errors[:20]:
        preview = err.raw if len(err.raw) <= 60 else err.raw[:57] + "..."
        lines.append(f"  - 第 {err.line_no} 行：`{preview}` → {err.reason}")
    if n_err > 20:
        lines.append(f"  - 其余 {n_err - 20} 条错误已省略")
    return "\n".join(lines)


# ---- Experimental Section 条件正则抽取与校对补全 ----

_TEMP_RE = re.compile(
    r"(?i)(?:(?P<deg>-?\d+(?:\.\d+)?)\s*(?:°\s*C|℃|deg\s*C\b)|\b(?P<word>rt|r\.t\.|room temperature|reflux)\b)"
)
_TIME_RE = re.compile(
    r"(?i)(?:\b(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>hours?|hrs?|h|minutes?|mins?|min)\b|\b(?P<overnight>overnight)\b)"
)
_ATM_RE = re.compile(r"(?i)\b(?:under|in)?\s*(?P<atm>N2|Ar|argon|nitrogen|air|O2)\s*(?:atmosphere)?\b")
_YIELD_RE = re.compile(
    r"(?i)(?:yield(?:\s+of)?\s*[:=]?\s*(?P<y1>\d+(?:\.\d+)?)\s*%|(?P<y2>\d+(?:\.\d+)?)\s*%\s*(?:isolated\s+)?yield)"
)
_SOLVENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("THF", re.compile(r"(?i)\b(?:dry\s+|anhydrous\s+)?(?:THF|tetrahydrofuran)\b")),
    ("DCM", re.compile(r"(?i)\b(?:dry\s+|anhydrous\s+)?(?:DCM|CH2Cl2|dichloromethane)\b")),
    ("DMF", re.compile(r"(?i)\b(?:dry\s+|anhydrous\s+)?(?:DMF|dimethylformamide)\b")),
    ("DMSO", re.compile(r"(?i)\b(?:dry\s+|anhydrous\s+)?DMSO\b")),
    ("MeCN", re.compile(r"(?i)\b(?:dry\s+|anhydrous\s+)?(?:MeCN|CH3CN|acetonitrile)\b")),
    ("MeOH", re.compile(r"(?i)\b(?:MeOH|methanol)\b")),
    ("EtOH", re.compile(r"(?i)\b(?:EtOH|ethanol)\b")),
    ("Et2O", re.compile(r"(?i)\b(?:Et2O|diethyl ether)\b")),
    ("EtOAc", re.compile(r"(?i)\b(?:EtOAc|ethyl acetate)\b")),
    ("toluene", re.compile(r"(?i)\btoluene\b")),
    ("dioxane", re.compile(r"(?i)\b(?:1,4-)?dioxane\b")),
    ("H2O", re.compile(r"(?i)\b(?:H2O|water)\b")),
)


def extract_conditions(text: str) -> dict[str, Any]:
    """从英文 Experimental Section 段落正则抽取温度、时间、溶剂、气氛与收率。"""
    src = text or ""
    temperature = ""
    m_temp = _TEMP_RE.search(src)
    if m_temp:
        if m_temp.group("deg"):
            temperature = f"{m_temp.group('deg')} °C"
        else:
            w = m_temp.group("word").lower()
            temperature = "rt" if w in ("rt", "r.t.", "room temperature") else "reflux"

    time_str = ""
    m_time = _TIME_RE.search(src)
    if m_time:
        if m_time.group("overnight"):
            time_str = "overnight"
        else:
            unit = m_time.group("unit").lower()
            norm_unit = "h" if unit.startswith("h") else "min"
            time_str = f"{m_time.group('val')} {norm_unit}"

    solvents: list[str] = []
    for canonical, pat in _SOLVENT_PATTERNS:
        if pat.search(src) and canonical not in solvents:
            solvents.append(canonical)

    atmosphere = ""
    m_atm = _ATM_RE.search(src)
    if m_atm:
        raw_atm = m_atm.group("atm").lower()
        atmosphere = {"nitrogen": "N2", "n2": "N2", "argon": "Ar", "ar": "Ar", "air": "air", "o2": "O2"}.get(
            raw_atm, m_atm.group("atm")
        )

    yield_text = ""
    m_y = _YIELD_RE.search(src)
    if m_y:
        val = m_y.group("y1") or m_y.group("y2")
        if val:
            yield_text = f"{val}%"

    return {
        "temperature": temperature,
        "time": time_str,
        "solvents": solvents,
        "atmosphere": atmosphere,
        "yield_text": yield_text,
    }


def enrich_pathway_with_text(ir: ReactionPathwayIR, text: str) -> ReactionPathwayIR:
    """用正则抽取的条件补全 ReactionPathwayIR（仅补缺，绝不覆盖 LLM 已给出的值）。"""
    if not ir.steps or not (text or "").strip():
        return ir
    extracted = extract_conditions(text)
    step = ir.steps[-1]
    existing_lower = " ".join(step.conditions_below + step.reagents_above).lower()

    for solv in extracted["solvents"]:
        if solv.lower() not in existing_lower:
            step.conditions_below.append(solv)
            existing_lower += " " + solv.lower()

    temp = extracted["temperature"]
    if temp:
        temp_num = temp.split()[0]
        if temp.lower() not in existing_lower and not (temp_num.lstrip("-").isdigit() and f"{temp_num}°" in existing_lower.replace(" ", "")):
            step.conditions_below.append(temp)
            existing_lower += " " + temp.lower()

    t_val = extracted["time"]
    if t_val and t_val.lower() not in existing_lower and t_val.replace(" ", "").lower() not in existing_lower.replace(" ", ""):
        step.conditions_below.append(t_val)
        existing_lower += " " + t_val.lower()

    atm = extracted["atmosphere"]
    if atm and atm.lower() not in existing_lower:
        step.conditions_below.append(atm)

    if not step.yield_text and extracted["yield_text"]:
        step.yield_text = extracted["yield_text"]
    return ir


# ---- 导出与 3D 构象生成 ----

def mol_identifiers(mol) -> dict[str, str]:
    """计算 Canonical Isomeric SMILES、InChI 与 InChIKey。"""
    from rdkit import Chem

    smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    inchi = ""
    inchikey = ""
    try:
        inchi = Chem.MolToInchi(mol) or ""
        if inchi:
            inchikey = Chem.InchiToInchiKey(inchi) or ""
    except Exception:                                               # noqa: BLE001
        pass
    return {"smiles": smiles, "inchi": inchi, "inchikey": inchikey}


def iupac_name(smiles: str, fetch: Callable[[str], str | None] | None = None) -> str:
    """反查 IUPAC / 常见名称；离线或失败时降级提示而不阻断导出。"""
    from .config import ConfidentialModeError

    fn = fetch or fetch_name_by_smiles
    try:
        name = fn(smiles)
    except ConfidentialModeError:
        return "不可用（保密离线模式已拦截 PubChem 出网）"
    except Exception:                                               # noqa: BLE001
        name = None
    return name if name else "不可用（离线或未收录）"


def _ensure_2d_mol(mol):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    m = Chem.Mol(mol)
    if m.GetNumConformers() == 0:
        rdDepictor.Compute2DCoords(m)
    try:
        Chem.WedgeMolBonds(m, m.GetConformer())
    except Exception:                                               # noqa: BLE001
        pass
    return m


def render_svg(mol, width: int = 400, height: int = 300) -> str:
    """渲染保留立体楔形键的 SVG 字符串。"""
    from rdkit.Chem.Draw import rdMolDraw2D

    m = _ensure_2d_mol(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    drawer.DrawMolecule(m)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def render_png(mol, width: int = 400, height: int = 300) -> bytes:
    """渲染保留立体楔形键的 PNG 字节（依赖 RDKit Cairo 支持）。"""
    from rdkit.Chem.Draw import rdMolDraw2D

    if not hasattr(rdMolDraw2D, "MolDraw2DCairo"):
        raise RuntimeError("当前 RDKit 构建未启用 Cairo PNG 渲染")
    m = _ensure_2d_mol(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    drawer.DrawMolecule(m)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def embed_3d(
    mol,
    *,
    force_field: str = "auto",
    seed: int = 0xC0FFEE,
    max_tries: int = 3,
    include_h: bool = True,
):
    """生成 3D 构象（ETKDGv3 + MMFF94/UFF 优化）并回检 R/S 与 E/Z 立体化学。"""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    expected_smi = _canon_isomeric_smiles(mol)
    ff_req = (force_field or "auto").strip().lower()

    for attempt in range(max_tries):
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = seed + attempt
        cid = AllChem.EmbedMolecule(mol_h, params)
        if cid < 0:
            continue

        ff_used = "none"
        if ff_req in ("auto", "mmff") and AllChem.MMFFHasAllMoleculeParams(mol_h):
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=500)
            ff_used = "MMFF94"
        else:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=500)
            ff_used = "UFF"

        # 立体回检：从 3D 坐标重新感知手性与顺反异构
        check = Chem.Mol(mol_h)
        Chem.AssignStereochemistryFrom3D(check)
        got_smi = _canon_isomeric_smiles(Chem.RemoveHs(check))
        if got_smi == expected_smi:
            out_mol = mol_h if include_h else Chem.RemoveHs(mol_h)
            return out_mol, ff_used

    raise ValueError("3D 构象无法保持立体构型")


def default_export_dir(now: datetime.datetime | None = None) -> pathlib.Path:
    """默认导出目录：%USERPROFILE%\\Documents\\ChemChat\\exports\\<YYYYmmdd_HHMMSS>。"""
    ts = (now or datetime.datetime.now()).strftime("%Y%m%d_%H%M%S")
    return pathlib.Path.home() / "Documents" / "ChemChat" / "exports" / ts


def _safe_filename(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "").strip()).strip("_.")
    return cleaned or fallback


def write_exports(
    mols: list[tuple[str, Any]],
    formats: list[str],
    out_dir: str | pathlib.Path = "",
    *,
    force_field: str = "auto",
    include_h: bool = True,
    fetch_name: Callable[[str], str | None] | None = None,
    now: datetime.datetime | None = None,
) -> ExportReport:
    """将一组 ``(name, rdkit_mol)`` 导出为指定格式并按需落盘。"""
    from rdkit import Chem

    fmts = [f.strip().lower() for f in formats if f.strip().lower() in EXPORT_FORMATS]
    need_files = any(f not in _TEXT_ONLY_FORMATS for f in fmts)
    need_3d = any(f in _3D_FORMATS for f in fmts)
    need_iupac = "iupac" in fmts

    target_dir: pathlib.Path | None = None
    if need_files:
        target_dir = pathlib.Path(out_dir) if out_dir else default_export_dir(now=now)
        target_dir.mkdir(parents=True, exist_ok=True)

    report = ExportReport(out_dir=str(target_dir) if target_dir else "")
    sdf_mols: list[Any] = []

    for idx, (raw_name, mol) in enumerate(mols, start=1):
        name = raw_name or f"cmpd_{idx}"
        safe = _safe_filename(name, f"cmpd_{idx}")
        ids = mol_identifiers(mol)
        entry = ExportEntry(
            name=name,
            smiles=ids["smiles"],
            inchi=ids["inchi"],
            inchikey=ids["inchikey"],
        )
        if need_iupac:
            entry.iupac = iupac_name(ids["smiles"], fetch=fetch_name)

        # 未指定立体中心只报警告，不猜测构型
        unassigned = [
            str(a_idx)
            for a_idx, code in Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
            if code == "?"
        ]
        if unassigned:
            msg = f"{name} 存在未指定立体中心（原子索引 {', '.join(unassigned)}），未猜测构型"
            entry.warnings.append(msg)
            report.warnings.append(msg)

        if target_dir is not None:
            if "svg" in fmts:
                svg_path = target_dir / f"{safe}.svg"
                svg_path.write_text(render_svg(mol), encoding="utf-8")
                entry.files["svg"] = str(svg_path)
            if "png" in fmts:
                try:
                    png_bytes = render_png(mol)
                    png_path = target_dir / f"{safe}.png"
                    png_path.write_bytes(png_bytes)
                    entry.files["png"] = str(png_path)
                except Exception as e:                           # noqa: BLE001
                    w = f"{name} PNG 渲染已跳过：{e}"
                    entry.warnings.append(w)
                    report.warnings.append(w)

            if need_3d:
                mol_3d, ff_used = embed_3d(mol, force_field=force_field, include_h=include_h)
                entry.force_field = ff_used
                mol_3d.SetProp("_Name", name)
                mol_3d.SetProp("SMILES", ids["smiles"])
                if ids["inchikey"]:
                    mol_3d.SetProp("InChIKey", ids["inchikey"])
                if "mol" in fmts:
                    mol_path = target_dir / f"{safe}.mol"
                    mol_path.write_text(Chem.MolToMolBlock(mol_3d), encoding="utf-8")
                    entry.files["mol"] = str(mol_path)
                if "xyz" in fmts:
                    xyz_path = target_dir / f"{safe}.xyz"
                    xyz_path.write_text(Chem.MolToXYZBlock(mol_3d), encoding="utf-8")
                    entry.files["xyz"] = str(xyz_path)
                if "sdf" in fmts:
                    sdf_mols.append(mol_3d)

        report.entries.append(entry)

    if target_dir is not None and "sdf" in fmts and sdf_mols:
        sdf_path = target_dir / "export.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        for m in sdf_mols:
            writer.write(m)
        writer.close()
        report.sdf_path = str(sdf_path)
        for entry in report.entries:
            entry.files["sdf"] = str(sdf_path)

    return report


def export_from_cdxml(
    xml: str,
    ir: ExportIR,
    *,
    scope_ids: set[str] | None = None,
    fetch_name: Callable[[str], str | None] | None = None,
    now: datetime.datetime | None = None,
) -> ExportReport:
    """从 CDXML（全文档或选区）解析分子并导出所有请求格式。"""
    parsed = cdxml_to_mols(xml, scope_ids=scope_ids)
    valid_mols: list[tuple[str, Any]] = []
    skipped: list[tuple[str, str]] = []

    for idx, (fid, mol, reason) in enumerate(parsed, start=1):
        label = f"cmpd_{idx}" if not fid else f"cmpd_{idx}_{fid}"
        if mol is None:
            skipped.append((label, reason or "无法解析"))
        else:
            valid_mols.append((f"cmpd_{idx}", mol))

    if not valid_mols:
        return ExportReport(skipped=skipped)

    report = write_exports(
        valid_mols,
        ir.formats,
        out_dir=ir.out_dir,
        force_field=ir.force_field,
        include_h=ir.include_h,
        fetch_name=fetch_name,
        now=now,
    )
    report.skipped = skipped
    return report


def format_export_report(rep: ExportReport, formats: list[str] | None = None) -> str:
    """将 ExportReport 格式化为可在面板展示/复制的纯文本报告。"""
    fmts = set(formats or EXPORT_FORMATS)
    lines: list[str] = []
    if rep.out_dir:
        lines.append(f"导出目录：{rep.out_dir}")
    for entry in rep.entries:
        lines.append(f"\n[{entry.name}]")
        if "smiles" in fmts or entry.smiles:
            lines.append(f"  SMILES: {entry.smiles}")
        if "inchi" in fmts and entry.inchi:
            lines.append(f"  InChI: {entry.inchi}")
        if "inchikey" in fmts and entry.inchikey:
            lines.append(f"  InChIKey: {entry.inchikey}")
        if "iupac" in fmts and entry.iupac:
            lines.append(f"  IUPAC: {entry.iupac}")
        if entry.force_field:
            lines.append(f"  3D 力场: {entry.force_field}")
        for f_fmt, f_path in entry.files.items():
            lines.append(f"  {f_fmt.upper()}: {f_path}")
    if rep.warnings:
        lines.append("\n警告：")
        for w in rep.warnings:
            lines.append(f"  - {w}")
    if rep.skipped:
        lines.append("\n已跳过片段：")
        for lbl, reason in rep.skipped:
            lines.append(f"  - {lbl}：{reason}")
    return "\n".join(lines).strip()
