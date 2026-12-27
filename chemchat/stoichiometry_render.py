"""投料当量表（Stoichiometry）出版级纯黑白三线表 CDXML 渲染与反应箭头条件双向同步引擎。"""
from __future__ import annotations

import itertools
import json
import math
import re
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

from .cdxml import _fmt, _wrap_width
from .geom.metrics import measure_runs, text_bbox_from_baseline
from .geom.primitives import BBox
from .model import Rect
from .richtext import (
    FACE_BOLD, FACE_ITALIC, FACE_PLAIN, FACE_SUBSCRIPT, FACE_SUPERSCRIPT, Run,
    _ALKYL_ISOMER_PREFIX_RE, _CJK_RUN_RE, _expand_greek_nu_runs,
    rich_runs_detailed, runs_to_cdxml, runs_to_elements,
)
from .style_apply import (
    _ensure_font_in_table, _measured_text_rect, element_bbox,
    extract_xml_header, max_numeric_id, parse_floats, serialize_cdxml,
)
from .styles import DEFAULT_STYLE, StylePreset, get_style
from .xml_emit.doc import (
    CAPTION_FONT_ID, CJK_FONT_ID, CJK_FONT_NAME, FONT_ID,
    GREEK_FONT_ID, GREEK_FONT_NAME, caption_font_id_for_preset, wrap_cdxml_document,
)

if TYPE_CHECKING:
    from .stoichiometry import StoichiometryLayout, StoichiometryReport, StoichRow

_ID_PROTECT_RE = re.compile(r"^(?:\d+[A-Za-z'\u2032]?|(?:INT|TS|SM|Cat|Prod|Sub)[-_\s]*\d+[A-Za-z'\u2032]?)$")
_ASCII_NEG_RE = re.compile(r"(?:(?<=^)|(?<=[\s=(\[,;]))-(\d+(?:\.\d+)?)")
_DENSITY_SYMBOL_RE = re.compile(r"(?<![A-Za-z0-9])(?P<sym>d)(?=\s*=\s*\d)")
_COND_AMT_RE = re.compile(
    r"(?P<open>\(\s*)?(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>mol\s*%|equiv\.?|eq\.?)(?P<close>\s*\))?",
    re.IGNORECASE,
)

_SYNC_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"et3n", "net3", "tea", "triethylamine", "三乙胺"}),
    frozenset({"dipea", "diea", "i-pr2net", "(i-pr)2net", "hunig'sbase"}),
    frozenset({"t-buok", "tbuok", "kotbu", "ko-t-bu", "叔丁醇钾"}),
    frozenset({"t-buona", "tbuona", "naotbu", "叔丁醇钠"}),
    frozenset({"acoh", "hoac", "aceticacid", "乙酸", "醋酸"}),
    frozenset({"p-tsoh", "tsoh", "ptsa", "对甲苯磺酸"}),
    frozenset({"k2co3", "碳酸钾"}), frozenset({"cs2co3", "碳酸铯"}),
    frozenset({"na2co3", "碳酸钠"}), frozenset({"nahco3", "碳酸氢钠"}),
    frozenset({"k3po4", "磷酸钾"}), frozenset({"naoh", "氢氧化钠"}), frozenset({"koh", "氢氧化钾"}),
    frozenset({"pd(oac)2", "醋酸钯", "乙酸钯"}), frozenset({"pd(pph3)4", "四(三苯基膦)钯"}),
    frozenset({"pd2(dba)3", "三(二亚苄基丙酮)二钯"}), frozenset({"nabh4", "硼氢化钠"}),
    frozenset({"n-buli", "nbuli", "正丁基锂"}), frozenset({"(cocl)2", "草酰氯", "oxalylchloride"}),
    frozenset({"socl2", "二氯亚砜", "氯化亚砜"}),
)


def _resolve_preset(style: str | StylePreset | None) -> StylePreset:
    return style if isinstance(style, StylePreset) else (DEFAULT_STYLE if (style is None or not str(style).strip()) else get_style(style))


def _fmt_num(v: float) -> str:
    return f"{float(v):g}"


def _italicize_regex_in_runs(runs: list[Run], pattern: re.Pattern, group_name: str) -> list[Run]:
    out: list[Run] = []
    for txt, face in runs:
        if not txt or (face & (FACE_SUBSCRIPT | FACE_SUPERSCRIPT)) or (face & FACE_ITALIC) or not pattern.search(txt):
            out.append((txt, face)); continue
        pos = 0
        for m in pattern.finditer(txt):
            s, e = m.span(group_name)
            if s > pos: out.append((txt[pos:s], face))
            out.append((txt[s:e], face | FACE_ITALIC)); pos = e
        if pos < len(txt): out.append((txt[pos:], face))
    return out


def _cell_runs(
    text: str, *, base_face: int = FACE_PLAIN, allow_formulas: bool = False, allow_density_italic: bool = False,
) -> list[Run]:
    from .stoichiometry import _normalize_locant_primes
    if not text: return []
    norm = _normalize_locant_primes(_ASCII_NEG_RE.sub("\u2212\\1", text))
    if not allow_formulas:
        runs: list[Run] = [(norm, base_face)]
        return _italicize_regex_in_runs(runs, _DENSITY_SYMBOL_RE, "sym") if allow_density_italic else runs

    out: list[Run] = []
    pos = 0
    for m in re.finditer(r"[^\s,;，；/]+", norm):
        s, e = m.span()
        if s > pos: out.append((norm[pos:s], base_face))
        tok = m.group(0)
        core, star = (tok[:-1], "*") if tok.endswith("*") else (tok, "")
        if not core or _ID_PROTECT_RE.fullmatch(core):
            out.append((tok, base_face))
        else:
            rr = rich_runs_detailed(core, base_face=base_face, formulas=True, italics=True, formula_mode="explicit", debold_cjk=True)
            out.extend(_italicize_regex_in_runs(rr.runs or [(core, base_face)], _ALKYL_ISOMER_PREFIX_RE, "prefix"))
            if star: out.append((star, base_face))
        pos = e
    if pos < len(norm): out.append((norm[pos:], base_face))
    return _italicize_regex_in_runs(out, _DENSITY_SYMBOL_RE, "sym") if allow_density_italic else out


def _measure_runs_pt(runs: list[Run], font_size: float, *, cap_font_id: int, cap_font_name: str) -> tuple[float, float]:
    if not runs: return (0.0, font_size)
    expanded = _expand_greek_nu_runs(runs, cap_font_id, GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID, debold_cjk=True)
    fnames = {FONT_ID: cap_font_name, CAPTION_FONT_ID: cap_font_name, GREEK_FONT_ID: GREEK_FONT_NAME, CJK_FONT_ID: CJK_FONT_NAME}
    w, h = measure_runs([(txt, face, fnames.get(fid, cap_font_name), font_size) for txt, face, fid in expanded], default_font=cap_font_name, font_size=font_size)
    return max(2.0, w), max(font_size, h)


_NUM_UNIT_RE = re.compile(
    r"\d+(?:\.\d+)?\s+(?:mg|g|mL|\u00b5L|uL|mmol|mol%|g/mL|M|purity|\u7eaf\u5ea6)(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _avoid_unit_split(rem: str, split_at: int) -> int:
    for m in _NUM_UNIT_RE.finditer(rem):
        if m.start() < split_at < m.end():
            if m.start() >= 4:
                return m.start()
            break
    return split_at


def _wrap_text_lines(
    text: str, max_w: float, font_size: float, *, cap_font_id: int, cap_font_name: str,
    allow_formulas: bool = False, allow_density_italic: bool = False, max_lines: int = 2,
) -> list[str]:
    """按真实渲染宽度将单元格文本安全折行为 <= max_lines 行，绝不溢出列宽、不拆数字单位、不留词尾孤字。"""
    s = (text or "").strip()
    if not s: return [""]
    eff_limit = max(18.0, max_w / 1.08)

    def _w(cand: str) -> float:
        return _measure_runs_pt(_cell_runs(cand, allow_formulas=allow_formulas, allow_density_italic=allow_density_italic), font_size, cap_font_id=cap_font_id, cap_font_name=cap_font_name)[0]

    if _w(s) <= eff_limit: return [s]
    lines, rem = [], s
    for line_idx in range(max_lines):
        if _w(rem) <= eff_limit: lines.append(rem); break
        if line_idx == max_lines - 1:
            ell, lo, hi, best = "\u2026", 1, len(rem), 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if _w(rem[:mid].rstrip(" ,;-") + ell) <= eff_limit: best, lo = mid, mid + 1
                else: hi = mid - 1
            lines.append(rem[:best].rstrip(" ,;-") + ell); break
        lo, hi, fit = 1, len(rem), 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if _w(rem[:mid]) <= eff_limit: fit, lo = mid, mid + 1
            else: hi = mid - 1
        split_at = fit
        found_sep = False
        for sep in ("; ", ", ", " ", "-"):
            min_pos = 4 if sep == "-" else 1
            idx = rem.rfind(sep, min_pos, min(len(rem), fit + 1))
            if idx >= min_pos:
                cand_split = idx + len(sep) if sep == "-" else idx
                cand_split = _avoid_unit_split(rem, cand_split)
                if cand_split >= min_pos:
                    split_at = cand_split
                    found_sep = True
                    break
        if not found_sep:
            tail_len = len(rem) - split_at
            if rem[:split_at].isascii() and tail_len <= 3 and split_at >= 6:
                split_at = max(4, len(rem) - 4)
            elif tail_len == 1 and split_at >= 4:
                split_at -= 1
        head = rem[:split_at].strip() or rem[:fit]
        rem = (rem[split_at:] if rem[:split_at].strip() else rem[fit:]).strip().lstrip(",;").strip()
        lines.append(head)
        if not rem: break
    return lines or [s]


def _pub_font_floor(preset: StylePreset) -> float:
    s_pub = float(preset.publisher_constraints.get("nominal_scale", 1.0))
    pub_min = float(preset.publisher_constraints.get("min_final_font_pt", 5.0))
    return max(7.0, math.ceil((pub_min / max(0.25, s_pub)) * 2.0 - 1e-9) / 2.0)


def _compute_widths_helper(
    col_defs, raw_rows, fs: float, eff_max_w: float, col_gap: float, side_pad: float,
    width_safety: float, cap_font_id: int, cap_font_name: str,
) -> tuple[list[float], list[list[list[str]]], float]:
    nat_w: list[float] = []
    for ci, (ckey, hdr, _, allow_f, _, min_w) in enumerate(col_defs):
        allow_d = ckey == "notes"
        hdr_lns = hdr.split("\n")
        w = min_w
        for h_idx, h_ln in enumerate(hdr_lns):
            h_fs = fs if h_idx == 0 else max(7.0, round(fs - 1.0, 1))
            h_face = FACE_BOLD if h_idx == 0 else FACE_PLAIN
            w = max(w, _measure_runs_pt(_cell_runs(h_ln, base_face=h_face), h_fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)[0] * width_safety)
        for _, rvals in raw_rows:
            w = max(w, _measure_runs_pt(_cell_runs(rvals[ci], allow_formulas=allow_f, allow_density_italic=allow_d), fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)[0] * width_safety)
        nat_w.append(w)

    avail = eff_max_w - 2.0 * side_pad - col_gap * max(0, len(col_defs) - 1)
    col_w = list(nat_w)
    if sum(col_w) > avail:
        w_idxs = [i for i, c in enumerate(col_defs) if c[4]]
        rem = avail - sum(col_w[i] for i, c in enumerate(col_defs) if not c[4])
        if rem >= sum(col_defs[i][5] for i in w_idxs) and w_idxs:
            cur_w = max(1.0, sum(col_w[i] for i in w_idxs))
            for i in w_idxs: col_w[i] = max(col_defs[i][5], min(col_w[i], rem * (col_w[i] / cur_w)))
            overflow = sum(col_w) - avail
            if overflow > 0.0:
                for i in sorted(w_idxs, key=lambda k: col_w[k] - col_defs[k][5], reverse=True):
                    take = min(max(0.0, col_w[i] - col_defs[i][5]), overflow)
                    col_w[i] -= take; overflow -= take
        else:
            for i in w_idxs: col_w[i] = col_defs[i][5]

    wrapped = [
        [
            _wrap_text_lines(rvals[ci], col_w[ci], fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name, allow_formulas=c[3], allow_density_italic=(c[0] == "notes"), max_lines=2)
            if c[4] else [rvals[ci]]
            for ci, c in enumerate(col_defs)
        ]
        for _, rvals in raw_rows
    ]
    return col_w, wrapped, 2.0 * side_pad + sum(col_w) + col_gap * max(0, len(col_defs) - 1)


def plan_stoichiometry_layout(
    report: StoichiometryReport, *, style: str | StylePreset | None = None,
    page_w: float = 540.0, page_h: float = 720.0, origin_x: float = 36.0, origin_y: float = 36.0,
    max_width: float = 468.0, start_id: int = 100, wrap_document: bool = True,
) -> StoichiometryLayout:
    """规划并渲染出版级 100% 纯黑白三线表 CDXML，返回 StoichiometryLayout(full_cdxml, rect, ...)。"""
    from .stoichiometry import (
        STOICH_META_TAG_NAME, STOICH_TAG_NAME, StoichiometryLayout,
        _fmt_compact_num, _fmt_equiv, _fmt_mass, _fmt_mmol, _fmt_mw, _fmt_volume,
    )

    preset = _resolve_preset(style or report.style or None)
    cap_font_id, cap_font_name = caption_font_id_for_preset(preset), (preset.caption_font or preset.font_name or "Arial")
    font_floor = _pub_font_floor(preset)
    base_fs, min_fs = max(9.0, font_floor), max(7.0, font_floor)
    is_zh = (getattr(report, "locale", "en") or "en") == "zh"

    has_vol, has_notes = any(r.volume_ml is not None for r in report.rows), any(bool(r.notes) for r in report.rows)
    col_defs: list[tuple[str, str, str, bool, bool, float]] = (
        [("compound", "物料名称", "Left", True, True, 86.0), ("role", "角色", "Left", False, False, 34.0),
         ("mw", "MW\n(g/mol)", "Right", False, False, 34.0), ("equiv", "当量", "Right", False, False, 28.0),
         ("mmol", "mmol", "Right", False, False, 32.0), ("mass", "质量", "Right", False, False, 44.0)]
        if is_zh else
        [("compound", "Compound", "Left", True, True, 92.0), ("role", "Role", "Left", False, False, 38.0),
         ("mw", "MW\n(g/mol)", "Right", False, False, 34.0), ("equiv", "Equiv", "Right", False, False, 30.0),
         ("mmol", "mmol", "Right", False, False, 32.0), ("mass", "Mass", "Right", False, False, 44.0)]
    )
    if has_vol: col_defs.append(("volume", "体积" if is_zh else "Volume", "Right", False, False, 40.0))
    if has_notes: col_defs.append(("notes", "备注" if is_zh else "Notes", "Left", False, True, 56.0))

    raw_rows: list[tuple[StoichRow, list[str]]] = []
    for r in report.rows:
        vals = [f"{r.display_name}*" if r.limiting else r.display_name, r.role_display, _fmt_mw(r.mw), _fmt_equiv(r.equiv, r.mol_pct), _fmt_mmol(r.mmol), _fmt_mass(r.mass_mg)]
        if has_vol: vals.append(_fmt_volume(r.volume_ml))
        if has_notes: vals.append(r.notes or "\u2014")
        raw_rows.append((r, vals))

    eff_max_w = min(float(max_width), max(240.0, float(page_w) - 2.0 * float(origin_x)))
    col_gap = 8.0 if len(col_defs) >= 8 else 9.0
    side_pad, width_safety = 4.0, 1.10
    table_fs = base_fs
    col_widths, wrapped_rows, total_w = _compute_widths_helper(col_defs, raw_rows, table_fs, eff_max_w, col_gap, side_pad, width_safety, cap_font_id, cap_font_name)
    if total_w > eff_max_w + 0.5 and table_fs > min_fs:
        for cand_fs in (8.5, 8.0, 7.5, min_fs):
            if cand_fs < min_fs - 1e-4: continue
            table_fs, col_widths, wrapped_rows, total_w = (cand_fs, *_compute_widths_helper(col_defs, raw_rows, cand_fs, eff_max_w, col_gap, side_pad, width_safety, cap_font_id, cap_font_name))
            if total_w <= eff_max_w + 0.5: break
    if total_w > eff_max_w + 0.5 and len(col_defs) > 1:
        actual_cut = min(total_w - eff_max_w, max(0.0, (col_gap - 8.5) * (len(col_defs) - 1)))
        col_gap -= actual_cut / (len(col_defs) - 1); total_w -= actual_cut

    table_w = max(total_w, min(eff_max_w, max(total_w, 260.0)))
    left_x = max(float(origin_x), 0.5 * (float(page_w) - table_w))
    if left_x + table_w > page_w - float(origin_x) + 0.5: left_x = float(origin_x)
    right_x = left_x + table_w
    if table_w > total_w + 0.5: col_widths[0] += table_w - total_w

    col_edges: list[tuple[float, float]] = []
    cx = left_x + side_pad
    for w in col_widths: col_edges.append((cx, cx + w)); cx += w + col_gap

    thick_lw, thin_lw = round(max(1.2, preset.line_width * 1.8), 2), round(max(0.6, preset.line_width), 2)
    title_fs, footer_fs = max(table_fs + 1.0, min(10.5, font_floor + 1.5)), max(min_fs, min(8.5, table_fs - 0.5))
    line_step, single_row_h, header_h, rule_pad_v = round(table_fs * 1.32, 2), max(19.0, round(table_fs * 2.15, 2)), max(21.0, round(table_fs * 2.35, 2)), 5.0
    ids, body_parts = itertools.count(max(100, int(start_id))), []

    def _tag_xml(val: str) -> str:
        return f'<objecttag id="{next(ids)}" TagType="Unknown" Name="{STOICH_TAG_NAME}" Value="{escape(val)}"/>'

    def _add_line(y: float, lw: float, role_val: str, *, bold: bool = False, dashed: bool = False) -> None:
        lt = ' LineType="Dashed"' if dashed else (' LineType="Bold"' if bold else "")
        bw = f' BoldWidth="{_fmt_num(lw)}"' if bold else ""
        body_parts.append(
            f'<graphic id="{next(ids)}" BoundingBox="{_fmt(left_x)} {_fmt(y)} {_fmt(right_x)} {_fmt(y)}" '
            f'GraphicType="Line"{lt}{bw} LineWidth="{_fmt_num(lw)}">{_tag_xml(role_val)}</graphic>'
        )

    def _add_text(px: float, py: float, runs: list[Run], fs: float, just: str, role_val: str, plain: str) -> BBox:
        w, _ = _measure_runs_pt(runs, fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)
        l, ty, r, by = text_bbox_from_baseline(px, py, w, fs, justification=just, n_lines=1)
        inner = runs_to_cdxml(runs, cap_font_id, _fmt_num(fs), greek_font_id=GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID, debold_cjk=True)
        ww = _fmt(max(float(_wrap_width(plain, fs)), w + 18.0))
        body_parts.append(
            f'<t id="{next(ids)}" p="{_fmt(px)} {_fmt(py)}" BoundingBox="{_fmt(l)} {_fmt(ty)} {_fmt(r)} {_fmt(by)}" '
            f'Justification="{just}" WordWrapWidth="{ww}" InterpretChemically="no">{inner}{_tag_xml(role_val)}</t>'
        )
        return BBox(l, ty, r, by)

    meta_json = json.dumps(
        {"limiting": report.limiting_name, "scale_mmol": round(report.scale_mmol, 4), "row_count": len(report.rows), "expected_yield_pct": report.expected_yield_pct, "locale": "zh" if is_zh else "en"},
        ensure_ascii=False, separators=(",", ":"),
    )
    body_parts.append(f'<objecttag id="{next(ids)}" TagType="Unknown" Name="{STOICH_TAG_NAME}" Value="stoich_table"/>')
    body_parts.append(f'<objecttag id="{next(ids)}" TagType="Unknown" Name="{STOICH_META_TAG_NAME}" Value="{escape(meta_json, {chr(34): "&quot;"})}"/>')

    all_boxes: list[BBox] = []
    title_scale = report.scale_display.replace(" (", ", ").rstrip(")") if " (" in report.scale_display else report.scale_display
    title_txt = report.title or (f"投料当量表 ({title_scale})" if is_zh else f"Stoichiometry Table ({title_scale})")
    t_box = _add_text(left_x, float(origin_y) + 0.80 * title_fs, _cell_runs(title_txt, base_face=FACE_BOLD), title_fs, "Left", "title", title_txt)
    all_boxes.append(t_box)

    top_rule_y = t_box.bottom + rule_pad_v + 1.5
    _add_line(top_rule_y, thick_lw, "rule_top", bold=True)
    all_boxes.append(BBox(left_x, top_rule_y, right_x, top_rule_y))

    has_two_line_hdr = any("\n" in c[1] for c in col_defs)
    hdr_sub_fs = max(min_fs, round(table_fs - 1.0, 1))
    hdr_sub_step = round(hdr_sub_fs * 1.25, 2)
    hdr_py0 = top_rule_y + rule_pad_v + 0.80 * table_fs + 1.0
    hdr_single_py = hdr_py0 + (0.45 * hdr_sub_step if has_two_line_hdr else 0.0)
    hdr_bottom = hdr_py0 + 0.25 * table_fs
    for ci, (_, hdr_txt, just, _, _, _) in enumerate(col_defs):
        px = col_edges[ci][1] if just == "Right" else col_edges[ci][0]
        hdr_lns = hdr_txt.split("\n")
        if len(hdr_lns) == 1:
            hb = _add_text(px, hdr_single_py, _cell_runs(hdr_lns[0], base_face=FACE_BOLD), table_fs, just, "header", hdr_lns[0])
            all_boxes.append(hb); hdr_bottom = max(hdr_bottom, hb.bottom)
        else:
            for hi, hln in enumerate(hdr_lns):
                h_fs = table_fs if hi == 0 else hdr_sub_fs
                h_face = FACE_BOLD if hi == 0 else FACE_PLAIN
                h_py = hdr_py0 + hi * hdr_sub_step
                hb = _add_text(px, h_py, _cell_runs(hln, base_face=h_face), h_fs, just, "header", hln)
                all_boxes.append(hb); hdr_bottom = max(hdr_bottom, hb.bottom)

    mid_rule_y = max(top_rule_y + header_h + (hdr_sub_step if has_two_line_hdr else 0.0), hdr_bottom + rule_pad_v + 0.5)
    _add_line(mid_rule_y, thin_lw, "rule_mid")
    all_boxes.append(BBox(left_x, mid_rule_y, right_x, mid_rule_y))
    cur_y, drew_prod_sep = mid_rule_y, False

    for r_idx, (row_obj, _) in enumerate(raw_rows):
        if row_obj.is_product and not drew_prod_sep and r_idx > 0:
            _add_line(cur_y, thin_lw, "rule_sep", dashed=True)
            all_boxes.append(BBox(left_x, cur_y, right_x, cur_y)); drew_prod_sep = True
        row_lns = wrapped_rows[r_idx]
        max_lns = max(len(lns) for lns in row_lns)
        first_py = cur_y + rule_pad_v + 0.80 * table_fs
        row_bottom = first_py + (max_lns - 1) * line_step + 0.25 * table_fs
        for ci, (ckey, _, just, allow_f, _, _) in enumerate(col_defs):
            px = col_edges[ci][1] if just == "Right" else col_edges[ci][0]
            for li, ln_txt in enumerate(row_lns[ci]):
                if not ln_txt: continue
                cb = _add_text(px, first_py + li * line_step, _cell_runs(ln_txt, allow_formulas=allow_f, allow_density_italic=(ckey == "notes")), table_fs, just, "cell", ln_txt)
                all_boxes.append(cb); row_bottom = max(row_bottom, cb.bottom)
        cur_y += max(single_row_h + (max_lns - 1) * line_step, (row_bottom - cur_y) + rule_pad_v)

    bot_rule_y = cur_y
    _add_line(bot_rule_y, thick_lw, "rule_bot", bold=True)
    all_boxes.append(BBox(left_x, bot_rule_y, right_x, bot_rule_y))

    if is_zh:
        foot_parts = ["*限制性反应物（主底物）。"]
        if report.product_rows:
            p0 = report.product_rows[0]
            if p0.mass_mg is not None: foot_parts.append(f"理论产量 (100%): {_fmt_mass(p0.mass_mg)} ({_fmt_mmol(p0.mmol)} mmol)。")
            if report.expected_yield_pct is not None and p0.expected_mass_mg is not None:
                foot_parts.append(f"预期 ({_fmt_compact_num(report.expected_yield_pct)}%): {_fmt_mass(p0.expected_mass_mg)}。")
        foot_full = "".join(foot_parts)
    else:
        foot_parts = ["*Limiting reagent."]
        if report.product_rows:
            p0 = report.product_rows[0]
            if p0.mass_mg is not None: foot_parts.append(f"Theo. yield (100%): {_fmt_mass(p0.mass_mg)} ({_fmt_mmol(p0.mmol)} mmol).")
            if report.expected_yield_pct is not None and p0.expected_mass_mg is not None:
                foot_parts.append(f"Exp. ({_fmt_compact_num(report.expected_yield_pct)}%): {_fmt_mass(p0.expected_mass_mg)}.")
        foot_full = " ".join(foot_parts)

    foot_lines = _wrap_text_lines(foot_full, table_w, footer_fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name, max_lines=2)
    foot_py0, foot_step = bot_rule_y + rule_pad_v + 0.80 * footer_fs + 1.0, round(footer_fs * 1.32, 2)
    for fi, fln in enumerate(foot_lines):
        all_boxes.append(_add_text(left_x, foot_py0 + fi * foot_step, _cell_runs(fln), footer_fs, "Left", "footer", fln))

    overall = all_boxes[0]
    for bx in all_boxes[1:]: overall = overall.union(bx)

    grp_xml = f'<group id="{next(ids)}" BoundingBox="{_fmt(overall.left)} {_fmt(overall.top)} {_fmt(overall.right)} {_fmt(overall.bottom)}">' + "".join(body_parts) + "</group>"
    if not wrap_document:
        return StoichiometryLayout(grp_xml, Rect(overall.left, overall.top, overall.right, overall.bottom), len(report.rows), list(report.warnings), {"table_width": round(table_w, 2), "font_size": table_fs, "locale": "zh" if is_zh else "en"})

    hp = max(1, math.ceil((overall.bottom + float(origin_x)) / max(100.0, float(page_h))))
    full_cdxml = wrap_cdxml_document(grp_xml, preset, page_w=page_w, page_h=max(page_h, hp * page_h), width_pages=1, height_pages=hp, drawing_space="poster")
    return StoichiometryLayout(
        full_cdxml=full_cdxml, rect=Rect(overall.left, overall.top, overall.right, overall.bottom),
        row_count=len(report.rows), warnings=list(report.warnings),
        meta={"table_width": round(table_w, 2), "font_size": table_fs, "limiting_name": report.limiting_name, "scale_mmol": round(report.scale_mmol, 4), "locale": "zh" if is_zh else "en"},
    )


def build_stoichiometry_cdxml(
    report: StoichiometryReport, *, style: str | StylePreset | None = None, page_w: float = 540.0,
    origin_x: float = 36.0, origin_y: float = 36.0, max_width: float = 468.0, start_id: int = 100, wrap_document: bool = True,
) -> str:
    """快捷入口：直接构建出版级纯黑白三线表完整 CDXML 字符串。"""
    return plan_stoichiometry_layout(
        report, style=style, page_w=page_w, origin_x=origin_x, origin_y=origin_y,
        max_width=max_width, start_id=start_id, wrap_document=wrap_document,
    ).full_cdxml


# ------------------------------------------------------------------ 反应箭头条件与投料表 Single Source of Truth 同步

def _norm_sync_key(text: str) -> str:
    from .stoichiometry import _UNICODE_SUB_TRANS
    s = (text or "").translate(_UNICODE_SUB_TRANS).strip().replace("\uff08", "(").replace("\uff09", ")")
    return re.sub(r"\s+", "", re.sub(r"[\u00b7\u2022\u22c5]", ".", s)).lower()


def _build_sync_row_entries(report: StoichiometryReport | dict) -> list[tuple[StoichRow, set[str]]]:
    from .stoichiometry import StoichRow
    raw_rows = report.get("rows", []) if isinstance(report, dict) else report.rows
    entries: list[tuple[StoichRow, set[str]]] = []
    for item in raw_rows:
        row = (
            StoichRow(
                name=str(item.get("name") or ""), label=str(item.get("label") or ""),
                display_name=str(item.get("display_name") or item.get("name") or ""),
                role=str(item.get("role") or "reagent"), role_display=str(item.get("role_display") or ""),
                formula=str(item.get("formula") or ""), equiv=item.get("equiv"),
                mol_pct=item.get("mol_pct"), is_product=bool(item.get("is_product", False)),
            )
            if isinstance(item, dict) else item
        )
        if row.is_product or (row.equiv is None and row.mol_pct is None): continue
        keys: set[str] = set()
        raw_cands = [row.name, row.label, row.display_name]
        if row.display_name and "(" in row.display_name:
            head = row.display_name.split("(", 1)[0].strip()
            if head: raw_cands.append(head)
        if row.formula and len(row.formula) >= 3: raw_cands.append(row.formula)
        for cand in raw_cands:
            nk = _norm_sync_key(cand)
            if nk:
                keys.add(nk)
                for grp in _SYNC_SYNONYM_GROUPS:
                    if nk in grp: keys.update(grp)
        if keys: entries.append((row, keys))
    return entries


def _split_top_level_clauses(line: str) -> list[tuple[str, str]]:
    """按括号深度 0 处的逗号/分号切分单行试剂条件，保留原始分隔符。"""
    out, depth, start, i, n = [], 0, 0, 0, len(line)
    while i < n:
        ch = line[i]
        if ch in ("(", "[", "\uff08"): depth += 1
        elif ch in (")", "]", "\uff09"): depth = max(0, depth - 1)
        elif depth == 0 and ch in (",", ";", "\uff0c", "\uff1b"):
            if ch == "," and 0 < i < n - 1 and line[i - 1].isdigit() and line[i + 1].isdigit():
                i += 1; continue
            j = i + 1
            while j < n and line[j] == " ": j += 1
            out.append((line[start:i], line[i:j])); start = i = j; continue
        i += 1
    if start <= n: out.append((line[start:], ""))
    return out


def _match_row_for_clause(clause_without_amt: str, row_entries: list[tuple[StoichRow, set[str]]]) -> StoichRow | None:
    nk = _norm_sync_key(clause_without_amt).strip(".,;:/-")
    if not nk: return None
    for row, keys in row_entries:
        if nk in keys: return row
    best_row, best_len = None, 0
    for row, keys in row_entries:
        for k in keys:
            if len(k) < 3 or k not in nk or len(k) <= best_len: continue
            idx = nk.find(k)
            if (idx == 0 or not nk[idx - 1].isalnum()) and (idx + len(k) == len(nk) or not nk[idx + len(k)].isalnum()):
                best_row, best_len = row, len(k)
    return best_row


def _sync_condition_line(line: str, row_entries: list[tuple[StoichRow, set[str]]]) -> tuple[str, int]:
    from .stoichiometry import _fmt_compact_num, _fmt_equiv_short
    if not line or not _COND_AMT_RE.search(line): return line, 0
    out_parts, updated = [], 0
    for clause, sep in _split_top_level_clauses(line):
        m = _COND_AMT_RE.search(clause)
        if not m: out_parts.append(clause + sep); continue
        row = _match_row_for_clause((clause[:m.start()] + " " + clause[m.end():]).strip(), row_entries)
        if row is None: out_parts.append(clause + sep); continue
        is_mol_pct_orig = re.sub(r"\s+", "", m.group("unit").lower()) == "mol%"
        if row.mol_pct is not None and (is_mol_pct_orig or row.equiv is None or row.equiv < 0.2):
            new_amt = f"{_fmt_compact_num(row.mol_pct)} mol%"
        elif is_mol_pct_orig and row.equiv is not None and row.equiv < 0.2:
            new_amt = f"{_fmt_compact_num(row.equiv * 100.0)} mol%"
        elif row.equiv is not None:
            new_amt = f"{_fmt_equiv_short(row.equiv)} equiv"
        else:
            out_parts.append(clause + sep); continue
        replacement = f"{m.group('open') or ''}{new_amt}{m.group('close') or ''}"
        if replacement != m.group(0):
            out_parts.append(clause[:m.start()] + replacement + clause[m.end():] + sep); updated += 1
        else:
            out_parts.append(clause + sep)
    return "".join(out_parts), updated


def _is_straight_rxn_arrow_el(ar: ET.Element) -> bool:
    if (raw_ang := ar.get("AngularSize")) is not None:
        try:
            if abs(float(raw_ang)) > 1e-3: return False
        except ValueError: return False
    t3, h3 = parse_floats(ar.get("Tail3D"), 2), parse_floats(ar.get("Head3D"), 2)
    if t3 and h3:
        dx, dy = abs(h3[0] - t3[0]), abs(h3[1] - t3[1])
        return dx > 6.0 and dy <= max(10.0, 0.4 * dx)
    bb = element_bbox(ar)
    return bb is not None and bb.width > 6.0 and bb.height <= max(12.0, 0.4 * bb.width)


def sync_reaction_conditions_with_stoichiometry(doc_cdxml: str, report: StoichiometryReport) -> tuple[str, int]:
    """扫描画布反应箭头关联条件文本，将其中的 mol% / equiv 与最新投料表 report 同步。"""
    from .stoichiometry import _in_excluded_block
    if not doc_cdxml or not doc_cdxml.strip(): return doc_cdxml, 0
    row_entries = _build_sync_row_entries(report)
    if not row_entries: return doc_cdxml, 0
    header, body = extract_xml_header(doc_cdxml)
    if not body.strip(): return doc_cdxml, 0
    try: root = ET.fromstring(body)
    except ET.ParseError: return doc_cdxml, 0

    parent_map = {ch: par for par in root.iter() for ch in par}
    arrows: list[tuple[float, float, float]] = []
    for ar in root.iter("arrow"):
        if _in_excluded_block(ar, parent_map) or not _is_straight_rxn_arrow_el(ar): continue
        t3, h3 = parse_floats(ar.get("Tail3D"), 2), parse_floats(ar.get("Head3D"), 2)
        if t3 and h3: arrows.append((min(t3[0], h3[0]), max(t3[0], h3[0]), 0.5 * (t3[1] + h3[1])))
        elif (ab := element_bbox(ar)) is not None: arrows.append((ab.left, ab.right, ab.cy))
    if not arrows: return doc_cdxml, 0

    def _has_ancestor(el: ET.Element, tags: tuple[str, ...]) -> bool:
        cur = parent_map.get(el)
        while cur is not None:
            if cur.tag in tags: return True
            cur = parent_map.get(cur)
        return False

    font_map = {str(f.get("id")): str(f.get("name") or "Arial") for f in root.findall("./fonttable/font") if f.get("id")}
    next_id_box = [max_numeric_id(root) + 1]
    default_fid, default_sz = str(root.get("CaptionFont") or "3"), str(root.get("CaptionSize") or "10")
    cjk_fid = next((k for k, v in font_map.items() if v.strip().lower() == CJK_FONT_NAME.lower()), None)
    greek_fid = next((k for k, v in font_map.items() if v.strip().lower() == GREEK_FONT_NAME.lower()), None)

    total_updated = 0
    for t in root.iter("t"):
        if _in_excluded_block(t, parent_map) or _has_ancestor(t, ("n", "objecttag")): continue
        tb, tp = element_bbox(t), parse_floats(t.get("p"), 2)
        if tb is None and tp is None: continue
        t_cx, t_cy = (tb.cx, tb.cy) if tb is not None else (tp[0], tp[1])
        if not any((al - 36.0) <= t_cx <= (ar + 36.0) and (abs(t_cy - acy) <= 65.0 or (tb is not None and (abs(tb.bottom - acy) <= 65.0 or abs(tb.top - acy) <= 65.0))) for al, ar, acy in arrows):
            continue
        s_els = t.findall("s")
        raw_text = "".join(s.text or "" for s in s_els) if s_els else (t.text or "")
        if not raw_text or not _COND_AMT_RE.search(raw_text): continue

        new_lines, t_changes = [], 0
        for ln in raw_text.split("\n"):
            synced_ln, cnt = _sync_condition_line(ln, row_entries)
            new_lines.append(synced_ln); t_changes += cnt
        if t_changes == 0: continue

        new_text = "\n".join(new_lines)
        base_fid, base_sz, base_col, base_face = default_fid, default_sz, None, FACE_PLAIN
        for s in s_els:
            stxt, sfid = s.text or "", s.get("font")
            if sfid and not _CJK_RUN_RE.fullmatch(stxt) and stxt not in ("\u03bd", "h\u03bd"):
                base_fid, base_sz, base_col = sfid, s.get("size") or default_sz, s.get("color")
                try:
                    if int(s.get("face") or "0") & FACE_BOLD: base_face = FACE_BOLD
                except ValueError: pass
                break
        else:
            if s_els: base_fid, base_sz, base_col = s_els[0].get("font") or default_fid, s_els[0].get("size") or default_sz, s_els[0].get("color")

        if _CJK_RUN_RE.search(new_text) and cjk_fid is None:
            cjk_fid = _ensure_font_in_table(root, CJK_FONT_NAME, next_id_box, charset="gb2312"); font_map[cjk_fid] = CJK_FONT_NAME
        if ("\u03bd" in new_text or re.search(r"(?<![A-Za-z0-9])h[v\u03bd](?![A-Za-z0-9])", new_text)) and greek_fid is None:
            greek_fid = _ensure_font_in_table(root, GREEK_FONT_NAME, next_id_box); font_map[greek_fid] = GREEK_FONT_NAME

        other_children = [ch for ch in list(t) if ch.tag != "s"]
        for ch in list(t): t.remove(ch)
        t.text = None
        rr = rich_runs_detailed(new_text, base_face=base_face, formulas=True, italics=True, formula_mode="explicit", debold_cjk=True)
        runs = _italicize_regex_in_runs(rr.runs or [(new_text, base_face)], _ALKYL_ISOMER_PREFIX_RE, "prefix")
        runs_to_elements(t, runs, base_fid, base_sz, color=base_col, greek_font_id=greek_fid, cjk_font_id=cjk_fid, debold_cjk=True)
        for ch in other_children: t.append(ch)

        try: eff_fs = float(base_sz)
        except ValueError: eff_fs = 10.0
        if (rect := _measured_text_rect(t, font_map, font_map.get(base_fid, "Arial"), eff_fs)) is not None:
            t.set("BoundingBox", f"{_fmt(rect.left)} {_fmt(rect.top)} {_fmt(rect.right)} {_fmt(rect.bottom)}")
            try: old_ww_f = float(t.get("WordWrapWidth") or "0")
            except ValueError: old_ww_f = 0.0
            t.set("WordWrapWidth", _fmt(max(old_ww_f, rect.width + 18.0)))
        total_updated += t_changes

    if total_updated == 0: return doc_cdxml, 0
    return serialize_cdxml(root, header=header, ensure_header=bool(header)), total_updated


def sync_reaction_ir_conditions_with_stoichiometry(ir_dict: dict, report: StoichiometryReport | dict) -> bool:
    """原地同步最近 reaction IRSnapshot.ir_dict 中 reagents_above / conditions_below 的试剂用量。"""
    if not isinstance(ir_dict, dict) or not isinstance(ir_dict.get("steps"), list): return False
    row_entries = _build_sync_row_entries(report)
    if not row_entries: return False
    changed = False
    for st in ir_dict["steps"]:
        if not isinstance(st, dict): continue
        for key in ("reagents_above", "conditions_below"):
            arr = st.get(key)
            if not isinstance(arr, list): continue
            new_arr, key_changed = [], False
            for item in arr:
                synced, cnt = _sync_condition_line(str(item or ""), row_entries)
                if cnt > 0: key_changed = changed = True
                new_arr.append(synced)
            if key_changed: st[key] = new_arr
    return changed
