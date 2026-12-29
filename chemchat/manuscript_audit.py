"""论文 / SI 文件夹批量终审与化合物总表生成引擎（纯 Python，无头运行，零 ChemDraw 依赖）。

核心职责：
  1. 递归扫描目标目录中的 .cdxml 文件（默认排除 backups/ 及隐藏目录/文件，按相对 POSIX 路径稳定排序）；
  2. 对每个文件独立容错：可选按期刊样式统一排版、执行化学合理性自检及可选确定性安全修复；
  3. 强制先备份再写回：非 dry_run 且内容发生变化时，先字节级无损备份至
     `<folder>/backups/audit_<YYYYmmdd_HHMMSS>/<rel_path>` 并校验字节长度后再写回原文件；
     严禁直接删除任何原始文件，dry_run=True 默认 100% 零写盘；
  4. 提取每个文件的 Canonical Isomeric SMILES、Hill 分子式、MW、Exact Mass、HRMS（及可选 IUPAC），
     按 Canonical Isomeric SMILES 跨文件去重汇总 SI 化合物总表（Markdown / 可选 CSV）与逐文件终审报告。
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import datetime
import io
import os
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from .ir.common import IRValidationError
from .ir.manuscript_audit import ManuscriptAuditIR
from .linter import apply_safe_fixes, lint_cdxml
from .model import Rect
from .properties import (
    HRMSResult,
    _collect_polymer_ids,
    _find_fragment_caption,
    compute_hrms,
    compute_masses_from_mol,
    fragment_to_mol,
    hill_formula_parts,
)
from .selfcheck import top_fragments
from .style_apply import apply_style_to_cdxml, element_bbox, extract_xml_header
from .styles import StylePreset, resolve_style, supported_style_names

DEFAULT_EXCLUDE_DIRS: tuple[str, ...] = (
    "backups",
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
)


@dataclass
class AuditedCompound:
    """批量终审汇总后的化合物条目（支持跨文件去重与出处追踪）。"""

    index: int
    name: str
    aliases: list[str] = field(default_factory=list)
    smiles: str = ""
    formula_plain: str = ""
    formula_latex: str = ""
    charge: int = 0
    mw: float = 0.0
    exact_mass: float = 0.0
    hrms: list[HRMSResult] = field(default_factory=list)
    iupac: str = ""
    sources: list[str] = field(default_factory=list)
    occurrence_count: int = 1
    frag_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "aliases": list(self.aliases),
            "smiles": self.smiles,
            "formula": self.formula_plain,
            "formula_latex": self.formula_latex,
            "charge": self.charge,
            "mw": round(self.mw, 2),
            "exact_mass": round(self.exact_mass, 4),
            "hrms": [
                {
                    "adduct": h.adduct,
                    "ion_formula": h.ion_formula_plain,
                    "ion_formula_latex": h.ion_formula_latex,
                    "mz": round(h.mz, 4),
                    "charge": h.charge,
                }
                for h in self.hrms
            ],
            "iupac": self.iupac,
            "sources": list(self.sources),
            "occurrence_count": self.occurrence_count,
            "frag_ids": list(self.frag_ids),
        }


@dataclass
class FileAuditResult:
    """单个 .cdxml 文件的终审结果明细。"""

    rel_path: str
    abs_path: str
    status: str = "ok"  # "ok" | "modified" | "corrupted" | "error"
    error_message: str = ""
    backup_path: str = ""
    style_before: str = ""
    style_after: str = ""
    style_applied: bool = False
    fragments_styled: int = 0
    texts_styled: int = 0
    errors_before: int = 0
    warnings_before: int = 0
    fixable_before: int = 0
    fixed_count: int = 0
    fixed_details: list[str] = field(default_factory=list)
    errors_after: int = 0
    warnings_after: int = 0
    remaining_issues: list[dict[str, Any]] = field(default_factory=list)
    compound_count: int = 0
    skipped_count: int = 0
    skipped_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "abs_path": self.abs_path,
            "status": self.status,
            "error_message": self.error_message,
            "backup_path": self.backup_path,
            "style_before": self.style_before,
            "style_after": self.style_after,
            "style_applied": self.style_applied,
            "fragments_styled": self.fragments_styled,
            "texts_styled": self.texts_styled,
            "errors_before": self.errors_before,
            "warnings_before": self.warnings_before,
            "fixable_before": self.fixable_before,
            "fixed_count": self.fixed_count,
            "fixed_details": list(self.fixed_details),
            "errors_after": self.errors_after,
            "warnings_after": self.warnings_after,
            "remaining_issues": list(self.remaining_issues),
            "compound_count": self.compound_count,
            "skipped_count": self.skipped_count,
            "skipped_reasons": list(self.skipped_reasons),
            "warnings": list(self.warnings),
        }


@dataclass
class ManuscriptAuditReport:
    """整批论文 / SI 终审报告与汇总产物。"""

    folder: str
    out_dir: str
    dry_run: bool
    style_requested: str = ""
    style_applied_name: str = ""
    backup_dir: str = ""
    files_scanned: int = 0
    files_ok: int = 0
    files_modified: int = 0
    files_corrupted: int = 0
    file_results: list[FileAuditResult] = field(default_factory=list)
    compounds: list[AuditedCompound] = field(default_factory=list)
    total_occurrences: int = 0
    duplicate_compounds: list[AuditedCompound] = field(default_factory=list)
    total_skipped: int = 0
    si_markdown: str = ""
    si_csv: str = ""
    audit_report_markdown: str = ""
    si_markdown_path: str = ""
    si_csv_path: str = ""
    audit_report_path: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_meta(self) -> dict[str, Any]:
        errors_before = sum(fr.errors_before for fr in self.file_results)
        warnings_before = sum(fr.warnings_before for fr in self.file_results)
        fixed_count = sum(fr.fixed_count for fr in self.file_results)
        errors_after = sum(fr.errors_after for fr in self.file_results)
        warnings_after = sum(fr.warnings_after for fr in self.file_results)
        return {
            "mode": "manuscript_audit",
            "folder": self.folder,
            "out_dir": self.out_dir,
            "dry_run": self.dry_run,
            "style_requested": self.style_requested,
            "style_applied_name": self.style_applied_name,
            "backup_dir": self.backup_dir,
            "files_scanned": self.files_scanned,
            "files_ok": self.files_ok,
            "files_modified": self.files_modified,
            "files_corrupted": self.files_corrupted,
            "compound_count": len(self.compounds),
            "total_occurrences": self.total_occurrences,
            "duplicate_count": len(self.duplicate_compounds),
            "total_skipped": self.total_skipped,
            "errors_before": errors_before,
            "warnings_before": warnings_before,
            "fixed_count": fixed_count,
            "errors_after": errors_after,
            "warnings_after": warnings_after,
            "si_markdown_path": self.si_markdown_path,
            "si_csv_path": self.si_csv_path,
            "audit_report_path": self.audit_report_path,
            "markdown_table": self.si_markdown,
            "report_text": self.audit_report_markdown,
            "file_results": [fr.to_dict() for fr in self.file_results],
            "compounds": [c.to_dict() for c in self.compounds],
        }


def discover_cdxml_files(
    folder: str | Path,
    *,
    recursive: bool = True,
    exclude_dirs: tuple[str, ...] = DEFAULT_EXCLUDE_DIRS,
) -> list[Path]:
    """扫描目录中的 .cdxml 文件，跳过 backups/ 与隐藏目录/文件，按相对 POSIX 路径稳定排序。"""
    root = Path(folder)
    if not root.exists() or not root.is_dir():
        raise IRValidationError(f"目标文件夹不存在或不是目录：{folder}")

    exclude_lower = {d.strip().lower() for d in exclude_dirs if d and d.strip()}
    found: list[Path] = []

    if recursive:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames
                if not d.startswith(".") and d.lower() not in exclude_lower
            )
            base = Path(dirpath)
            for fname in filenames:
                if fname.startswith("."):
                    continue
                if fname.lower().endswith(".cdxml"):
                    found.append(base / fname)
    else:
        for entry in root.iterdir():
            if not entry.is_file():
                continue
            if entry.name.startswith("."):
                continue
            if entry.suffix.lower() == ".cdxml":
                found.append(entry)

    found.sort(key=lambda p: p.relative_to(root).as_posix())
    return found


def _summarize_cdxml_style(root: ET.Element, preset_name: str = "") -> str:
    """提取 <CDXML> 根节点关键样式概要字符串。"""
    font_map: dict[str, str] = {}
    ft = root.find("fonttable")
    if ft is not None:
        for f_el in ft.findall("font"):
            fid = (f_el.get("id") or "").strip()
            fname = (f_el.get("name") or "").strip()
            if fid and fname:
                font_map[fid] = fname

    parts: list[str] = []
    bl = (root.get("BondLength") or "").strip()
    if bl:
        parts.append(f"BL={bl}pt")
    lw = (root.get("LineWidth") or "").strip()
    if lw:
        parts.append(f"LW={lw}pt")
    cf = (root.get("CaptionFont") or root.get("LabelFont") or "").strip()
    cs = (root.get("CaptionSize") or root.get("LabelSize") or "").strip()
    if cf or cs:
        fname = font_map.get(cf, cf) if cf else ""
        font_desc = " ".join(x for x in (fname, f"{cs}pt" if cs else "") if x)
        if font_desc:
            parts.append(f"Font={font_desc}")

    body = ", ".join(parts) if parts else "default"
    return f"{preset_name} ({body})" if preset_name else body


def _esc_md(text: str) -> str:
    return (text or "").replace("|", r"\|").replace("\r\n", " ").replace("\n", " ").strip()


def _resolve_locale(locale: str) -> str:
    return "en" if (locale or "").strip().lower() == "en" else "zh"


def _collect_adduct_columns(
    compounds: list[AuditedCompound],
    fields: list[str],
    adducts: list[str],
) -> list[str]:
    if "hrms" not in fields:
        return []
    cols: list[str] = []
    seen: set[str] = set()
    for a in adducts:
        if any(h.adduct == a for c in compounds for h in c.hrms):
            seen.add(a)
            cols.append(a)
    for c in compounds:
        for h in c.hrms:
            if h.adduct not in seen:
                seen.add(h.adduct)
                cols.append(h.adduct)
    if not cols:
        cols.extend(adducts)
    return cols


def format_manuscript_si_table(
    compounds: list[AuditedCompound],
    fields: list[str],
    adducts: list[str],
    *,
    ion_source: str = "ESI",
    table_format: str = "latex",
    locale: str = "auto",
) -> str:
    """生成论文 / SI 跨文件化合物总表（Markdown 表格）。"""
    if not compounds:
        return ""
    loc = _resolve_locale(locale)
    use_latex = (table_format or "latex").strip().lower() == "latex"
    adduct_cols = _collect_adduct_columns(compounds, fields, adducts)

    if loc == "en":
        headers: list[str] = ["#", "Compound"]
        if "formula" in fields:
            headers.append("Formula")
        if "mw" in fields:
            headers.append("MW (g/mol)")
        if "exact_mass" in fields:
            headers.append("Exact Mass")
        for a in adduct_cols:
            headers.append(f"HRMS ({ion_source}) {a}")
        if "iupac" in fields:
            headers.append("IUPAC Name")
        headers.extend(["Canonical Isomeric SMILES", "Sources"])
    else:
        headers = ["序号", "名称/编号"]
        if "formula" in fields:
            headers.append("分子式")
        if "mw" in fields:
            headers.append("MW (g/mol)")
        if "exact_mass" in fields:
            headers.append("Exact Mass")
        for a in adduct_cols:
            headers.append(f"HRMS ({ion_source}) {a}")
        if "iupac" in fields:
            headers.append("IUPAC 名称")
        headers.extend(["Canonical Isomeric SMILES", "出处文件"])

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for comp in compounds:
        name_cell = _esc_md(comp.name)
        if comp.aliases:
            alias_str = ", ".join(_esc_md(a) for a in comp.aliases)
            name_cell = f"{name_cell} ({alias_str})"

        row: list[str] = [str(comp.index), name_cell]
        if "formula" in fields:
            row.append(f"${comp.formula_latex}$" if (use_latex and comp.formula_latex) else _esc_md(comp.formula_plain))
        if "mw" in fields:
            row.append(f"{comp.mw:.2f}")
        if "exact_mass" in fields:
            row.append(f"{comp.exact_mass:.4f}")

        hmap = {h.adduct: h for h in comp.hrms}
        for a in adduct_cols:
            h = hmap.get(a)
            if h is None:
                row.append("—")
            else:
                f_str = f"${h.ion_formula_latex}$" if (use_latex and h.ion_formula_latex) else _esc_md(h.ion_formula_plain)
                row.append(f"calcd for {f_str}: {h.mz:.4f}")
        if "iupac" in fields:
            row.append(_esc_md(comp.iupac) if comp.iupac else "—")

        row.append(f"`{_esc_md(comp.smiles)}`")
        src_str = ", ".join(_esc_md(s) for s in comp.sources)
        if comp.occurrence_count > 1:
            src_str = f"{src_str} (×{comp.occurrence_count})"
        row.append(src_str)
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def format_manuscript_si_csv(
    compounds: list[AuditedCompound],
    fields: list[str],
    adducts: list[str],
    *,
    ion_source: str = "ESI",
) -> str:
    """使用标准库 csv 模块生成 SI 化合物总表 CSV 文本。"""
    adduct_cols = _collect_adduct_columns(compounds, fields, adducts)
    headers: list[str] = ["Index", "Compound", "Aliases"]
    if "formula" in fields:
        headers.append("Formula")
    if "mw" in fields:
        headers.append("MW (g/mol)")
    if "exact_mass" in fields:
        headers.append("Exact Mass")
    for a in adduct_cols:
        headers.append(f"HRMS ({ion_source}) {a} Formula")
        headers.append(f"HRMS ({ion_source}) {a} m/z")
    if "iupac" in fields:
        headers.append("IUPAC Name")
    headers.extend(["Canonical Isomeric SMILES", "Occurrences", "Sources"])

    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)

    for comp in compounds:
        row: list[Any] = [comp.index, comp.name, "; ".join(comp.aliases)]
        if "formula" in fields:
            row.append(comp.formula_plain)
        if "mw" in fields:
            row.append(f"{comp.mw:.2f}")
        if "exact_mass" in fields:
            row.append(f"{comp.exact_mass:.4f}")
        hmap = {h.adduct: h for h in comp.hrms}
        for a in adduct_cols:
            h = hmap.get(a)
            if h is None:
                row.extend(["", ""])
            else:
                row.extend([h.ion_formula_plain, f"{h.mz:.4f}"])
        if "iupac" in fields:
            row.append(comp.iupac)
        row.extend([comp.smiles, comp.occurrence_count, "; ".join(comp.sources)])
        writer.writerow(row)
    return buf.getvalue()


def format_manuscript_audit_report(
    report: ManuscriptAuditReport,
    *,
    locale: str = "auto",
) -> str:
    """生成逐文件终审校对报告 Markdown。"""
    loc = _resolve_locale(locale)
    err_before = sum(fr.errors_before for fr in report.file_results)
    warn_before = sum(fr.warnings_before for fr in report.file_results)
    fixed_total = sum(fr.fixed_count for fr in report.file_results)
    err_after = sum(fr.errors_after for fr in report.file_results)
    warn_after = sum(fr.warnings_after for fr in report.file_results)

    lines: list[str] = []
    if loc == "en":
        lines.append("# Manuscript & SI Batch Audit Report")
        lines.append("")
        lines.append("## Summary")
        lines.append(f"- **Target Folder**: `{report.folder}`")
        lines.append(f"- **Execution Mode**: {'Dry-Run Preview (no disk writes)' if report.dry_run else 'Live Audit & Writeback'}")
        lines.append(
            f"- **Files Scanned**: {report.files_scanned} "
            f"(OK: {report.files_ok}, Modified: {report.files_modified}, Corrupted/Error: {report.files_corrupted})"
        )
        if report.style_applied_name:
            lines.append(f"- **Style Preset**: {report.style_applied_name}")
        else:
            lines.append("- **Style Preset**: Skipped")
        if report.backup_dir:
            lines.append(f"- **Backup Directory**: `{report.backup_dir}`")
        lines.append(
            f"- **Chemistry Lint**: Before {err_before} Error / {warn_before} Warning → "
            f"Fixed {fixed_total} → After {err_after} Error / {warn_after} Warning"
        )
        lines.append(
            f"- **Compounds**: {len(report.compounds)} listed / {report.total_occurrences} total occurrences "
            f"(Duplicates: {len(report.duplicate_compounds)}, Skipped fragments: {report.total_skipped})"
        )
        if report.si_markdown_path:
            lines.append(f"- **SI Compound Table (MD)**: `{report.si_markdown_path}`")
        if report.si_csv_path:
            lines.append(f"- **SI Compound Table (CSV)**: `{report.si_csv_path}`")
        if report.audit_report_path:
            lines.append(f"- **Audit Report (MD)**: `{report.audit_report_path}`")
    else:
        lines.append("# 论文 / SI 文件夹批量终审报告")
        lines.append("")
        lines.append("## 总览")
        lines.append(f"- **扫描目录**：`{report.folder}`")
        lines.append(f"- **执行模式**：{'Dry-Run 预审（零写盘，未修改任何文件）' if report.dry_run else '正式终审（修改前已强制备份）'}")
        lines.append(
            f"- **扫描文件数**：{report.files_scanned} "
            f"（正常 {report.files_ok} / 已修改 {report.files_modified} / 损坏或异常 {report.files_corrupted}）"
        )
        if report.style_applied_name:
            lines.append(f"- **统一样式预设**：{report.style_applied_name}")
        else:
            lines.append("- **统一样式预设**：未启用（保留原样式）")
        if report.backup_dir:
            lines.append(f"- **原文件备份目录**：`{report.backup_dir}`")
        lines.append(
            f"- **化学自检汇总**：修复前 {err_before} Error / {warn_before} Warning → "
            f"自动修复 {fixed_total} 项 → 修复后 {err_after} Error / {warn_after} Warning"
        )
        lines.append(
            f"- **化合物汇总**：清单 {len(report.compounds)} 个 / 总出现 {report.total_occurrences} 次 "
            f"（重复化合物 {len(report.duplicate_compounds)} 个，跳过片段 {report.total_skipped} 个）"
        )
        if report.si_markdown_path:
            lines.append(f"- **SI 化合物总表 (Markdown)**：`{report.si_markdown_path}`")
        if report.si_csv_path:
            lines.append(f"- **SI 化合物总表 (CSV)**：`{report.si_csv_path}`")
        if report.audit_report_path:
            lines.append(f"- **终审校对报告 (Markdown)**：`{report.audit_report_path}`")

    # 逐文件明细表
    lines.append("")
    lines.append("## Per-File Audit Details" if loc == "en" else "## 逐文件终审明细")
    if not report.file_results:
        lines.append("No `.cdxml` files found." if loc == "en" else "未在目标目录中发现 `.cdxml` 文件。")
    else:
        if loc == "en":
            lines.append("| File | Status | Style (Before → After) | Lint Before (E/W) | Fixed | Lint After (E/W) | Compounds (Valid/Skip) |")
        else:
            lines.append("| 文件路径 | 状态 | 样式对比（前 → 后） | 自检前 (E/W) | 已修复 | 自检后 (E/W) | 化合物 (有效/跳过) |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for fr in report.file_results:
            if fr.style_applied:
                style_col = f"{_esc_md(fr.style_before)} → {_esc_md(fr.style_after)}"
            else:
                style_col = _esc_md(fr.style_before) or "—"
            lines.append(
                f"| `{_esc_md(fr.rel_path)}` | {fr.status} | {style_col} | "
                f"{fr.errors_before}/{fr.warnings_before} | {fr.fixed_count} | "
                f"{fr.errors_after}/{fr.warnings_after} | {fr.compound_count}/{fr.skipped_count} |"
            )

    # 损坏 / 错误文件详情
    bad_files = [fr for fr in report.file_results if fr.status in ("corrupted", "error")]
    if bad_files:
        lines.append("")
        lines.append("## Corrupted / Error Files" if loc == "en" else "## 损坏或异常文件详情")
        for fr in bad_files:
            lines.append(f"- `{fr.rel_path}` ({fr.status}): {fr.error_message}")

    # 剩余 Linter 问题清单
    files_with_issues = [fr for fr in report.file_results if fr.remaining_issues]
    if files_with_issues:
        lines.append("")
        lines.append("## Remaining Linter Issues" if loc == "en" else "## 剩余化学自检问题清单")
        for fr in files_with_issues:
            lines.append(f"### `{fr.rel_path}` ({fr.errors_after} Error / {fr.warnings_after} Warning)")
            for iss in fr.remaining_issues:
                sev = str(iss.get("severity") or "warning").upper()
                rule = str(iss.get("rule") or iss.get("code") or "")
                msg = str(iss.get("message") or "")
                fix_tag = " [fixable]" if iss.get("fixable") else ""
                lines.append(f"- **[{sev}]** (`{rule}`){fix_tag}: {msg}")

    # 跨文件 / 重复化合物清单
    if report.duplicate_compounds:
        lines.append("")
        lines.append("## Duplicate / Repeated Compounds" if loc == "en" else "## 跨文件 / 多次出现的重复化合物清单")
        if loc == "en":
            lines.append("| Compound | Formula | Occurrences | Canonical Isomeric SMILES | Sources |")
        else:
            lines.append("| 名称/编号 | 分子式 | 出现次数 | Canonical Isomeric SMILES | 出处文件 |")
        lines.append("| --- | --- | --- | --- | --- |")
        for dc in report.duplicate_compounds:
            nm = _esc_md(dc.name)
            if dc.aliases:
                nm += " (" + ", ".join(_esc_md(a) for a in dc.aliases) + ")"
            lines.append(
                f"| {nm} | {_esc_md(dc.formula_plain)} | {dc.occurrence_count} | "
                f"`{_esc_md(dc.smiles)}` | {', '.join(_esc_md(s) for s in dc.sources)} |"
            )

    # 跳过片段汇总
    all_skips = [reason for fr in report.file_results for reason in fr.skipped_reasons]
    if all_skips:
        lines.append("")
        lines.append("## Skipped Fragments" if loc == "en" else "## 跳过的片段（含 R/Ar/聚合物或无效结构）")
        for reason in all_skips:
            lines.append(f"- {reason}")

    # 其他警告
    if report.warnings:
        lines.append("")
        lines.append("## Warnings" if loc == "en" else "## 警告与提示")
        for w in report.warnings:
            lines.append(f"- {w}")

    return "\n".join(lines)


@dataclass
class _ExtractedEntry:
    name: str
    is_default_name: bool
    smiles: str
    formula_plain: str
    formula_latex: str
    charge: int
    mw: float
    exact_mass: float
    hrms: list[HRMSResult]
    rel_path: str
    frag_id: str


def _allocate_backup_dir(folder_path: Path, run_ts: str) -> Path:
    backups_root = folder_path / "backups"
    candidate = backups_root / f"audit_{run_ts}"
    suffix = 1
    while candidate.exists():
        candidate = backups_root / f"audit_{run_ts}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def _extract_file_compounds(
    root: ET.Element,
    *,
    rel_path: str,
    file_stem: str,
    ir: ManuscriptAuditIR,
) -> tuple[list[_ExtractedEntry], list[str]]:
    from rdkit import Chem

    all_frags = top_fragments(root)
    polymer_ids = _collect_polymer_ids(root)
    parent_map = {child: parent for parent in root.iter() for child in parent}

    entries: list[_ExtractedEntry] = []
    skipped_reasons: list[str] = []

    for ord_idx, frag in enumerate(all_frags, start=1):
        fid = frag.get("id") or str(ord_idx)
        mol, skip_reason = fragment_to_mol(frag, polymer_ids=polymer_ids, keep_stereo=True)
        if mol is None:
            skipped_reasons.append(f"{rel_path}#{fid}: {skip_reason or '无法解析结构，已跳过'}")
            continue

        smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        counts, mw, atoms_mono, exact_mass, mol_charge = compute_masses_from_mol(mol)
        f_plain, _, f_latex = hill_formula_parts(counts, mol_charge)
        hrms_list = (
            compute_hrms(counts, atoms_mono, mol_charge, ir.adducts)
            if "hrms" in ir.fields
            else []
        )

        container = parent_map.get(frag)
        if container is None:
            container = next(root.iter("page"), root)
        frag_bbox = element_bbox(frag) or Rect(100.0, 100.0, 140.0, 140.0)
        cap_name, _ = _find_fragment_caption(container, frag, frag_bbox)
        clean_cap = (cap_name or "").strip()
        is_default = not clean_cap
        disp_name = clean_cap if clean_cap else f"{file_stem}-#{ord_idx}"

        entries.append(
            _ExtractedEntry(
                name=disp_name,
                is_default_name=is_default,
                smiles=smi,
                formula_plain=f_plain,
                formula_latex=f_latex,
                charge=mol_charge,
                mw=mw,
                exact_mass=exact_mass,
                hrms=hrms_list,
                rel_path=rel_path,
                frag_id=f"{rel_path}:{fid}",
            )
        )
    return entries, skipped_reasons


def _aggregate_compounds(
    entries: list[_ExtractedEntry],
    *,
    deduplicate: bool,
) -> tuple[list[AuditedCompound], list[AuditedCompound]]:
    """按 Canonical Isomeric SMILES 聚合化合物清单，并返回 (compounds, duplicate_compounds)。"""
    grouped: dict[str, AuditedCompound] = {}
    grouped_is_default: dict[str, bool] = {}

    for ent in entries:
        existing = grouped.get(ent.smiles)
        if existing is None:
            grouped[ent.smiles] = AuditedCompound(
                index=0,
                name=ent.name,
                aliases=[],
                smiles=ent.smiles,
                formula_plain=ent.formula_plain,
                formula_latex=ent.formula_latex,
                charge=ent.charge,
                mw=ent.mw,
                exact_mass=ent.exact_mass,
                hrms=list(ent.hrms),
                sources=[ent.rel_path],
                occurrence_count=1,
                frag_ids=[ent.frag_id],
            )
            grouped_is_default[ent.smiles] = ent.is_default_name
        else:
            existing.occurrence_count += 1
            if ent.rel_path not in existing.sources:
                existing.sources.append(ent.rel_path)
            existing.frag_ids.append(ent.frag_id)
            if not ent.is_default_name:
                if grouped_is_default[ent.smiles]:
                    existing.name = ent.name
                    grouped_is_default[ent.smiles] = False
                elif ent.name != existing.name and ent.name not in existing.aliases:
                    existing.aliases.append(ent.name)

    if deduplicate:
        compounds = list(grouped.values())
        for idx, comp in enumerate(compounds, start=1):
            comp.index = idx
        duplicates = [c for c in compounds if c.occurrence_count > 1]
        return compounds, duplicates

    compounds = [
        AuditedCompound(
            index=idx,
            name=ent.name,
            aliases=[],
            smiles=ent.smiles,
            formula_plain=ent.formula_plain,
            formula_latex=ent.formula_latex,
            charge=ent.charge,
            mw=ent.mw,
            exact_mass=ent.exact_mass,
            hrms=list(ent.hrms),
            sources=[ent.rel_path],
            occurrence_count=1,
            frag_ids=[ent.frag_id],
        )
        for idx, ent in enumerate(entries, start=1)
    ]
    duplicates = [c for c in grouped.values() if c.occurrence_count > 1]
    for idx, dc in enumerate(duplicates, start=1):
        dc.index = idx
    return compounds, duplicates


def _resolve_iupac_names(
    compounds: list[AuditedCompound],
    *,
    iupac_resolver=None,
    warnings: list[str],
) -> None:
    from .config import ConfidentialModeError

    resolver = iupac_resolver
    if resolver is None:
        from .pubchem import fetch_name_by_smiles

        resolver = fetch_name_by_smiles

    cache: dict[str, str] = {}
    confidential_blocked = False
    for comp in compounds:
        if comp.smiles in cache:
            comp.iupac = cache[comp.smiles]
            continue
        if confidential_blocked:
            cache[comp.smiles] = ""
            comp.iupac = ""
            continue
        try:
            resolved = resolver(comp.smiles) or ""
        except ConfidentialModeError as e:
            confidential_blocked = True
            warnings.append(f"保密离线模式已启用，跳过 PubChem IUPAC 名称查询：{e}")
            resolved = ""
        except Exception as e:  # noqa: BLE001
            warnings.append(f"化合物 {comp.name} ({comp.smiles}) IUPAC 名称查询失败：{e}")
            resolved = ""
        cache[comp.smiles] = resolved
        comp.iupac = resolved


def audit_manuscript_folder(
    ir: ManuscriptAuditIR,
    *,
    iupac_resolver=None,
    write_outputs: bool | None = None,
) -> ManuscriptAuditReport:
    """对论文 / SI 文件夹执行无头批量终审、强制先备份再写回并汇总化合物总表。"""
    if not isinstance(ir, ManuscriptAuditIR):
        ir = ManuscriptAuditIR.from_dict(ir)
    else:
        ir.validate()

    folder_path = Path(ir.folder).resolve()
    if not folder_path.exists() or not folder_path.is_dir():
        raise IRValidationError(f"目标文件夹不存在或不是目录：{ir.folder}")

    preset: StylePreset | None = None
    if ir.style:
        preset = resolve_style(ir.style)
        if preset is None:
            supported = ", ".join(supported_style_names())
            raise IRValidationError(f"不支持的期刊样式 {ir.style!r}，可选样式：{supported}")

    out_dir_path = Path(ir.out_dir).resolve() if ir.out_dir else folder_path
    should_write_outputs = (not ir.dry_run) if write_outputs is None else bool(write_outputs)
    files = discover_cdxml_files(folder_path, recursive=ir.recursive)

    run_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir_path: Path | None = None

    def _ensure_backup_dir() -> Path:
        nonlocal backup_dir_path
        if backup_dir_path is None:
            backup_dir_path = _allocate_backup_dir(folder_path, run_ts)
        return backup_dir_path

    check_bal = ("step_balance" in ir.rules) or ("all" in ir.rules)
    file_results: list[FileAuditResult] = []
    all_entries: list[_ExtractedEntry] = []
    report_warnings: list[str] = []

    if not files:
        report_warnings.append(f"目录 {folder_path} 下未发现任何 .cdxml 文件。")

    for file_path in files:
        rel_path = file_path.relative_to(folder_path).as_posix()
        fres = FileAuditResult(rel_path=rel_path, abs_path=str(file_path))
        try:
            original_bytes = file_path.read_bytes()
            original_xml = original_bytes.decode("utf-8-sig")
            _, orig_body = extract_xml_header(original_xml)
            orig_root = ET.fromstring(orig_body)
            if orig_root.tag.lower() != "cdxml":
                raise ET.ParseError(f"XML 根节点为 <{orig_root.tag}>，不是有效的 CDXML 文档")

            fres.style_before = _summarize_cdxml_style(orig_root)
            current_xml = original_xml

            if preset is not None:
                st_rep = apply_style_to_cdxml(
                    current_xml,
                    preset,
                    scope="all",
                    align=True,
                    format_formulas=True,
                    reset_all_text=False,
                    ensure_header=True,
                )
                current_xml = st_rep.cdxml
                fres.style_applied = True
                fres.fragments_styled = st_rep.fragments_styled
                fres.texts_styled = st_rep.texts_styled
                fres.warnings.extend(st_rep.warnings)
                _, st_body = extract_xml_header(current_xml)
                fres.style_after = _summarize_cdxml_style(ET.fromstring(st_body), preset.name)
            else:
                fres.style_after = fres.style_before

            before_lint = lint_cdxml(
                current_xml,
                scope="all",
                rules=ir.rules,
                style=preset,
                check_balance=check_bal,
            )
            fres.errors_before = before_lint.error_count
            fres.warnings_before = before_lint.warning_count
            fres.fixable_before = before_lint.fixable_count
            fres.warnings.extend(before_lint.warnings)

            if ir.fix and before_lint.fixable_count > 0:
                after_lint = apply_safe_fixes(
                    current_xml,
                    before_lint,
                    scope="all",
                    rules=ir.rules,
                    style=preset,
                    check_balance=check_bal,
                    ensure_header=True,
                )
                current_xml = after_lint.cdxml
                fres.fixed_count = after_lint.fixed
                fres.fixed_details = list(after_lint.fixed_details)
                fres.errors_after = after_lint.error_count
                fres.warnings_after = after_lint.warning_count
                fres.remaining_issues = [iss.to_dict() for iss in after_lint.issues]
                for w in after_lint.warnings:
                    if w not in fres.warnings:
                        fres.warnings.append(w)
            else:
                fres.errors_after = before_lint.error_count
                fres.warnings_after = before_lint.warning_count
                fres.remaining_issues = [iss.to_dict() for iss in before_lint.issues]

            # 强制先字节级无损备份并校验后再写回原 .cdxml（dry_run=True 零写盘）
            if not ir.dry_run and current_xml != original_xml:
                bdir = _ensure_backup_dir()
                bpath = bdir / Path(rel_path)
                bpath.parent.mkdir(parents=True, exist_ok=True)
                bpath.write_bytes(original_bytes)
                if not bpath.exists() or bpath.stat().st_size != len(original_bytes):
                    raise OSError(f"原文件备份校验失败，已中止写回：{bpath}")
                file_path.write_text(current_xml, encoding="utf-8")
                fres.backup_path = str(bpath)
                fres.status = "modified"
            else:
                fres.status = "ok"

            _, cur_body = extract_xml_header(current_xml)
            cur_root = ET.fromstring(cur_body)
            entries, skipped_reasons = _extract_file_compounds(
                cur_root,
                rel_path=rel_path,
                file_stem=file_path.stem,
                ir=ir,
            )
            fres.compound_count = len(entries)
            fres.skipped_count = len(skipped_reasons)
            fres.skipped_reasons = skipped_reasons
            all_entries.extend(entries)

        except (ET.ParseError, UnicodeDecodeError) as exc:
            fres.status = "corrupted"
            fres.error_message = f"CDXML 解析失败：{exc}"
            report_warnings.append(f"文件 {rel_path} 损坏或无法解析：{exc}")
        except Exception as exc:  # noqa: BLE001
            fres.status = "error"
            fres.error_message = f"处理异常：{exc}"
            report_warnings.append(f"文件 {rel_path} 处理失败：{exc}")

        file_results.append(fres)

    compounds, duplicate_compounds = _aggregate_compounds(all_entries, deduplicate=ir.deduplicate)
    if "iupac" in ir.fields and compounds:
        _resolve_iupac_names(compounds, iupac_resolver=iupac_resolver, warnings=report_warnings)
        iupac_by_smi = {c.smiles: c.iupac for c in compounds if c.iupac}
        for dc in duplicate_compounds:
            if not dc.iupac and dc.smiles in iupac_by_smi:
                dc.iupac = iupac_by_smi[dc.smiles]

    si_md = format_manuscript_si_table(
        compounds,
        ir.fields,
        ir.adducts,
        ion_source=ir.ion_source,
        table_format=ir.table_format,
        locale=ir.locale,
    )
    si_csv = format_manuscript_si_csv(
        compounds,
        ir.fields,
        ir.adducts,
        ion_source=ir.ion_source,
    )

    files_ok = sum(1 for fr in file_results if fr.status == "ok")
    files_modified = sum(1 for fr in file_results if fr.status == "modified")
    files_corrupted = sum(1 for fr in file_results if fr.status in ("corrupted", "error"))
    total_skipped = sum(fr.skipped_count for fr in file_results)

    report = ManuscriptAuditReport(
        folder=str(folder_path),
        out_dir=str(out_dir_path),
        dry_run=ir.dry_run,
        style_requested=ir.style,
        style_applied_name=preset.name if preset is not None else "",
        backup_dir=str(backup_dir_path) if backup_dir_path is not None else "",
        files_scanned=len(file_results),
        files_ok=files_ok,
        files_modified=files_modified,
        files_corrupted=files_corrupted,
        file_results=file_results,
        compounds=compounds,
        total_occurrences=len(all_entries),
        duplicate_compounds=duplicate_compounds,
        total_skipped=total_skipped,
        si_markdown=si_md,
        si_csv=si_csv,
        warnings=report_warnings,
    )

    if should_write_outputs:
        out_dir_path.mkdir(parents=True, exist_ok=True)
        si_md_file = out_dir_path / f"si_compounds_summary_{run_ts}.md"
        audit_md_file = out_dir_path / f"manuscript_audit_report_{run_ts}.md"
        report.si_markdown_path = str(si_md_file)
        report.audit_report_path = str(audit_md_file)
        if ir.export_csv:
            si_csv_file = out_dir_path / f"si_compounds_summary_{run_ts}.csv"
            report.si_csv_path = str(si_csv_file)

    report.audit_report_markdown = format_manuscript_audit_report(report, locale=ir.locale)

    if should_write_outputs:
        si_body = si_md if si_md else ("# SI Compound Summary\n\nNo valid compounds extracted." if _resolve_locale(ir.locale) == "en" else "# SI 化合物总表\n\n未提取到有效化合物结构。")
        Path(report.si_markdown_path).write_text(si_body + "\n", encoding="utf-8")
        Path(report.audit_report_path).write_text(report.audit_report_markdown + "\n", encoding="utf-8")
        if ir.export_csv and report.si_csv_path:
            Path(report.si_csv_path).write_text(si_csv, encoding="utf-8")

    return report
