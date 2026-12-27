"""机理自由能剖面图（DFT ΔG 矢量台阶图）纯 Python 排版与 CDXML 发射引擎。

零第三方图形硬依赖；单顶层 <group> + ChemChat_Energy/ChemChat_Energy_Meta 标签；
默认单/多路径均为纯黑白灰阶（显式 color_paths=True 启用 Okabe–Ito），共享起终态去重；
严守单页幅宽、字号/线宽底线、斜体 G 与真减号 −、零倾角箭头与 2D 确定性防重叠避障。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import json
import math
import re
from typing import Any
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

from .cdxml import _fmt, _wrap_width
from .geom.metrics import measure_runs, text_bbox_from_baseline
from .geom.primitives import BBox, point_to_segment_dist, segment_intersects_rect
from .ir.energy_profile import EnergyPathIR, EnergyProfileIR, EnergyStateIR
from .model import Rect
from .richtext import (
    FACE_BOLD, FACE_ITALIC, FACE_PLAIN, FACE_SUBSCRIPT, FACE_SUPERSCRIPT,
    Run, _expand_greek_nu_runs, rich_runs_detailed, runs_to_cdxml,
)
from .styles import DEFAULT_STYLE, StylePreset, get_style
from .xml_emit.arrows import build_straight_arrow_xml
from .xml_emit.doc import (
    CAPTION_FONT_ID, CJK_FONT_ID, CJK_FONT_NAME, FONT_ID, GREEK_FONT_ID, GREEK_FONT_NAME,
    caption_font_id_for_preset, wrap_cdxml_document,
)

ENERGY_TAG_NAME = "ChemChat_Energy"
ENERGY_META_TAG_NAME = "ChemChat_Energy_Meta"
OKABE_ITO_PATH_COLORS: tuple[str, ...] = ("5", "4", "6", "7", "9", "8")
# monochrome_gray: Path 0 纯黑实线；Path 1 深灰 #666666 虚线；Path 2 纯黑虚线；Path 3 中灰 #888888 实线
_MONO_MULTIPATH_CYCLE: tuple[tuple[str | None, bool], ...] = (
    (None, False), ("4", True), (None, True), ("5", False), ("5", True), ("6", False),
)

_NAMED_PATH_COLORS: dict[str, str | None] = {
    "blue": "5", "navy": "5", "vermilion": "4", "red": "4", "red-orange": "4", "crimson": "4",
    "green": "6", "teal": "6", "bluishgreen": "6", "bluish_green": "6",
    "orange": "7", "amber": "7", "purple": "9", "magenta": "9", "pink": "9",
    "reddishpurple": "9", "reddish_purple": "9", "skyblue": "8", "sky_blue": "8", "cyan": "8",
    "black": None,
}

_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_STATE_ID_PROTECT_RE = re.compile(
    r"^(?:(?:TS|INT|IM|SM|RC|PC|PR|Prod|Sub|Cat|Path|State|React|Step)[-_\s]*\d+[A-Za-z']?|[A-Z]\d+[a-z']?)$"
)
_DIATOMIC_GAS_RE = re.compile(r"^(?:H2|N2|O2|F2|I2)$")
_ASCII_NEG_NUM_RE = re.compile(r"(?:(?<=^)|(?<=[\s=(\[,;]))-(\d+(?:\.\d+)?)")
_THERMO_TOKEN_RE = re.compile(r"(\u0394G(?![A-Za-z])|\u2021|\u207b\u00b9|mol[\u2212-]1(?![A-Za-z0-9]))")


@dataclass(frozen=True)
class _PathVisualStyle:
    color: str | None; level_lw: float; conn_dashed: bool; swatch_lw: float

@dataclass
class EnergyProfileLayout:
    full_cdxml: str; rect: Rect; state_count: int; path_count: int
    warnings: list[str] = field(default_factory=list); meta: dict[str, Any] = field(default_factory=dict)
    @property
    def cdxml(self) -> str: return self.full_cdxml

@dataclass
class _LevelBar:
    key: tuple[int, str, int]; col_slot: float; cx: float; x0: float; x1: float; y: float
    label: str; sublabel: str; energy: float; kind: str; color: str | None; line_width: float; shared: bool
    path_indices: list[int] = field(default_factory=list); neighbor_energies: list[float] = field(default_factory=list)

@dataclass
class _LineSeg:
    x0: float; y0: float; x1: float; y1: float; line_width: float
    dashed: bool = False; color: str | None = None; role: str = "connector"

@dataclass
class _ArrowItem:
    p0: tuple[float, float]; p1: tuple[float, float]; line_width: float
    double_headed: bool = False; dashed: bool = False; color: str | None = None; role: str = "axis"

@dataclass
class _TextItem:
    px: float; py: float; runs: list[Run]; font_size: float; just: str; bbox: BBox
    color: str | None = None; role: str = "label"; plain_text: str = ""

@dataclass
class _CollisionCtx:
    placed_texts: list[_TextItem]; line_segs: list[_LineSeg]; arrows: list[_ArrowItem]
    cap_font_id: int; cap_font_name: str; axis_x: float; axis_y: float
    min_left: float; max_right: float; min_top: float

    def measure(self, runs: list[Run], font_size: float) -> tuple[float, float]:
        return _measure_styled_text(runs, font_size, cap_font_id=self.cap_font_id, cap_font_name=self.cap_font_name)

    def make_text(self, px: float, py: float, runs: list[Run], fs: float, just: str, role: str, txt: str, color: str | None) -> _TextItem:
        w, _ = self.measure(runs, fs)
        l, t, r, b = text_bbox_from_baseline(px, py, w, fs, justification=just, n_lines=1)
        return _TextItem(px=px, py=py, runs=runs, font_size=fs, just=just, bbox=BBox(l, t, r, b), color=color, role=role, plain_text=txt)

    @staticmethod
    def _safe_box(box: BBox) -> BBox:
        # 水平 +10% 宽度安全系数（覆盖 Windows GDI / Wiley 字体渲染宽度差异）
        extra = 0.05 * box.width
        return BBox(box.left - extra, box.top, box.right + extra, box.bottom)

    def box_clear(
        self,
        box: BBox,
        *,
        extra_texts: list[_TextItem] = (),  # type: ignore[assignment]
        extra_segs: list[_LineSeg] = (),    # type: ignore[assignment]
        extra_arrows: list[_ArrowItem] = (),  # type: ignore[assignment]
        text_pad: float = 3.8,
        line_pad: float = 3.2,
        arrow_pad: float = 3.5,
    ) -> bool:
        sbox = self._safe_box(box)
        if box.left < self.min_left - 0.1 or box.right > self.max_right + 0.1:
            return False
        if box.top < self.min_top - 0.1 or box.bottom > (self.axis_y - 3.5) + 0.1:
            return False
        for pt in itertools.chain(self.placed_texts, extra_texts):
            if sbox.distance_to_rect(self._safe_box(pt.bbox)) < text_pad:
                return False
        for ar in itertools.chain(self.arrows, extra_arrows):
            if _seg_to_bbox_dist(ar.p0, ar.p1, sbox) < arrow_pad:
                return False
        for seg in itertools.chain(self.line_segs, extra_segs):
            if _seg_to_bbox_dist((seg.x0, seg.y0), (seg.x1, seg.y1), sbox) < line_pad:
                return False
        return True


# ------------------------------------------------------------------ 文本与数值格式化

def _resolve_preset(style: str | StylePreset | None) -> StylePreset:
    if isinstance(style, StylePreset):
        return style
    return DEFAULT_STYLE if (style is None or not str(style).strip()) else get_style(style)


def _fmt_num(v: float) -> str:
    return f"{float(v):g}"


def _fmt_energy_val(v: float) -> str:
    """格式化自由能数值：零值无负号，负值强制使用排版真减号 − (U+2212)。"""
    if abs(v) < 1e-9:
        return "0.0"
    sign = "\u2212" if v < 0.0 else ""
    av = abs(v)
    r1 = round(av, 1)
    if abs(av - r1) <= 1e-4:
        return f"{sign}{r1:.1f}"
    s2 = f"{av:.2f}".rstrip("0")
    return f"{sign}{s2 + '0' if s2.endswith('.') else s2}"


def _fmt_tick_val(v: float, step: float) -> str:
    if abs(v) < 1e-9:
        return "0"
    sign = "\u2212" if v < 0.0 else ""
    av = abs(v)
    if abs(step - round(step)) < 1e-6 and abs(av - round(av)) < 1e-6:
        return f"{sign}{int(round(av))}"
    return f"{sign}{f'{av:.1f}'.rstrip('0').rstrip('.')}"


def _merge_runs(runs: list[Run]) -> list[Run]:
    merged: list[Run] = []
    for txt, face in runs:
        if not txt:
            continue
        if merged and merged[-1][1] == face:
            merged[-1] = (merged[-1][0] + txt, face)
        else:
            merged.append((txt, face))
    return merged


def _default_y_label(unit: str, preset: StylePreset) -> str:
    """按期刊体例生成默认纵轴标题：ACS 用 ΔG (unit)，Wiley/RSC/Nature 等用 ΔG [unit mol⁻¹]。"""
    if (preset.id or "").strip().lower() == "acs":
        return f"\u0394G ({unit})"
    num = unit.split("/", 1)[0].strip() or "kcal"
    return f"\u0394G [{num} mol\u207b\u00b9]"


_STEREO_SUB_WORDS = frozenset({"endo", "exo", "syn", "anti", "cis", "trans", "fac", "mer", "rac", "meso", "erythro", "threo", "e", "z", "r", "s"})
_UNDERSCORE_SUB_RE = re.compile(r"^([A-Za-z][A-Za-z0-9'\u2032]*)_([A-Za-z0-9+\-\u2212]+)$")
_PAREN_STEREO_RE = re.compile(r"^(\()(endo|exo|syn|anti|cis|trans|fac|mer|rac|meso|erythro|threo)(\))$", re.IGNORECASE)


def _formula_segment_runs(seg: str, *, base_face: int, allow_formulas: bool) -> list[Run]:
    if not seg or not allow_formulas:
        return [(seg, base_face)] if seg else []
    out_runs: list[Run] = []
    pos = 0
    for m in re.finditer(r"[^\s,;，；+/]+", seg):
        s, e = m.span()
        if s > pos:
            out_runs.append((seg[pos:s], base_face))
        tok = m.group(0)
        m_us = _UNDERSCORE_SUB_RE.fullmatch(tok)
        m_ps = None if m_us else _PAREN_STEREO_RE.fullmatch(tok)
        if m_us:
            stem, sub = m_us.group(1), m_us.group(2)
            out_runs.extend([(stem, base_face), (sub, base_face | FACE_SUBSCRIPT | (FACE_ITALIC if sub.lower() in _STEREO_SUB_WORDS else 0))])
        elif m_ps:
            out_runs.extend([(m_ps.group(1), base_face), (m_ps.group(2), base_face | FACE_ITALIC), (m_ps.group(3), base_face)])
        elif _STATE_ID_PROTECT_RE.fullmatch(tok) and not _DIATOMIC_GAS_RE.fullmatch(tok):
            out_runs.append((tok, base_face))
        else:
            rr = rich_runs_detailed(tok, base_face=base_face, formulas=True, italics=True, formula_mode="explicit", debold_cjk=True)
            out_runs.extend(rr.runs or [(tok, base_face)])
        pos = e
    if pos < len(seg):
        out_runs.append((seg[pos:], base_face))
    return out_runs


def _profile_runs(text: str, *, base_face: int = FACE_PLAIN, allow_formulas: bool = True) -> list[Run]:
    """拆分自由能图文本 runs：正体 Δ + 斜体 G、上标 ‡ 与 mol⁻¹、保护态编号、支持真实化学式与真减号。"""
    if not text:
        return []
    norm_txt = _ASCII_NEG_NUM_RE.sub("\u2212\\1", text)
    out: list[Run] = []
    pos = 0
    for m in _THERMO_TOKEN_RE.finditer(norm_txt):
        s, e = m.span()
        if s > pos:
            out.extend(_formula_segment_runs(norm_txt[pos:s], base_face=base_face, allow_formulas=allow_formulas))
        tok = m.group(1)
        if tok == "\u0394G":
            out.append(("\u0394", base_face))
            out.append(("G", base_face | FACE_ITALIC))
        elif tok == "\u2021":
            out.append(("\u2021", base_face | FACE_SUPERSCRIPT))
        elif tok == "\u207b\u00b9":
            out.append(("\u22121", base_face | FACE_SUPERSCRIPT))
        else:
            out.append(("mol", base_face))
            out.append(("\u22121", base_face | FACE_SUPERSCRIPT))
        pos = e
    if pos < len(norm_txt):
        out.extend(_formula_segment_runs(norm_txt[pos:], base_face=base_face, allow_formulas=allow_formulas))
    return _merge_runs(out)


def _measure_styled_text(runs: list[Run], font_size: float, *, cap_font_id: int, cap_font_name: str) -> tuple[float, float]:
    expanded = _expand_greek_nu_runs(runs, cap_font_id, GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID, debold_cjk=True)
    fnames = {FONT_ID: cap_font_name, CAPTION_FONT_ID: cap_font_name, GREEK_FONT_ID: GREEK_FONT_NAME, CJK_FONT_ID: CJK_FONT_NAME}
    specs = [(txt, face, fnames.get(eff_fid, cap_font_name), font_size) for txt, face, eff_fid in expanded]
    w, h = measure_runs(specs, default_font=cap_font_name, font_size=font_size)
    return max(2.0, w), max(font_size, h)


def _text_box(px: float, py: float, runs: list[Run], font_size: float, just: str, *, cap_font_id: int, cap_font_name: str) -> BBox:
    w, _ = _measure_styled_text(runs, font_size, cap_font_id=cap_font_id, cap_font_name=cap_font_name)
    return BBox(*text_bbox_from_baseline(px, py, w, font_size, justification=just, n_lines=1))


# ------------------------------------------------------------------ 几何距离、刻度与能垒选择

def _seg_to_bbox_dist(p0: tuple[float, float], p1: tuple[float, float], box: BBox) -> float:
    if segment_intersects_rect(p0, p1, box, pad=0.0):
        return 0.0
    dx0, dy0 = max(box.left - p0[0], 0.0, p0[0] - box.right), max(box.top - p0[1], 0.0, p0[1] - box.bottom)
    dx1, dy1 = max(box.left - p1[0], 0.0, p1[0] - box.right), max(box.top - p1[1], 0.0, p1[1] - box.bottom)
    corners = ((box.left, box.top), (box.right, box.top), (box.right, box.bottom), (box.left, box.bottom))
    return min(math.hypot(dx0, dy0), math.hypot(dx1, dy1), min(point_to_segment_dist(c, p0, p1) for c in corners))


def _compute_nice_ticks(e_min: float, e_max: float) -> tuple[float, float, float, list[float]]:
    """生成 4–7 格紧凑圆整 Y 轴刻度，消除底部/顶部过度留白同时保障极值态标签空间。"""
    span = e_max - e_min
    if span < 1e-6:
        span = max(10.0, abs(e_min) * 0.4)
        e_min_eff, e_max_eff = e_min - span * 0.4, e_max + span * 0.4
        min_bot_pad = min_top_pad = 0.0
    else:
        e_min_eff, e_max_eff = e_min, e_max
        min_bot_pad = max(0.06 * span, 1.2)
        min_top_pad = max(0.04 * span, 1.0)

    raw_step = max((e_max_eff - e_min_eff + min_bot_pad + min_top_pad) / 5.5, 1e-6)
    exp10 = 10.0 ** math.floor(math.log10(raw_step))
    best: tuple[float, float, float, float, list[float]] | None = None
    for mult in (0.5, 1.0, 2.0, 2.5, 4.0, 5.0, 10.0, 20.0):
        step = mult * exp10
        y_lo = math.floor((e_min_eff - min_bot_pad) / step + 1e-9) * step
        y_hi = math.ceil((e_max_eff + min_top_pad) / step - 1e-9) * step
        n_int = int(round((y_hi - y_lo) / step))
        if not (4 <= n_int <= 7):
            continue
        waste = ((y_hi - y_lo) - max(span, 1e-6)) / max(span, 1e-6)
        has_zero = (y_lo <= 1e-9 <= y_hi) and (abs(y_lo / step - round(y_lo / step)) < 1e-6)
        mult_pen = 0.08 if mult == 4.0 else (0.12 if mult == 2.5 else 0.0)
        score = waste * 4.0 + abs(n_int - 5.5) * 0.35 + mult_pen - (0.15 if has_zero else 0.0)
        ticks = [round(y_lo + k * step, 8) for k in range(n_int + 1)]
        if best is None or score < best[0]:
            best = (score, y_lo, y_hi, step, ticks)
    if best is not None:
        return best[1], best[2], best[3], best[4]

    for mult in (0.5, 1.0, 2.0, 2.5, 4.0, 5.0, 10.0, 20.0, 25.0, 50.0):
        step = mult * exp10
        y_lo = math.floor((e_min_eff - min_bot_pad) / step + 1e-9) * step
        y_hi = math.ceil((e_max_eff + min_top_pad) / step - 1e-9) * step
        cnt = int(round((y_hi - y_lo) / step))
        if 3 <= cnt <= 8:
            return y_lo, y_hi, step, [round(y_lo + k * step, 8) for k in range(cnt + 1)]
    step = 2.5 * exp10
    y_lo = math.floor((e_min_eff - min_bot_pad) / step) * step
    y_hi = math.ceil((e_max_eff + min_top_pad) / step) * step
    cnt = max(2, int(round((y_hi - y_lo) / step)))
    return y_lo, y_hi, step, [round(y_lo + k * step, 8) for k in range(cnt + 1)]


def _resolve_path_styles(
    ir: EnergyProfileIR,
    *,
    use_color: bool,
    level_lw: float,
    swatch_lw: float,
) -> tuple[list[_PathVisualStyle], str | None]:
    """为每条路径生成单数据源 _PathVisualStyle 与色板 ID（默认 100% 纯黑白/灰阶）。"""
    if len(ir.paths) == 1:
        col = _resolve_path_color(ir.paths[0], 0, use_color)
        return [_PathVisualStyle(col, level_lw, True, swatch_lw)], ("okabe_ito_8" if use_color else None)

    styles: list[_PathVisualStyle] = []
    if use_color:
        for i, p in enumerate(ir.paths):
            col = _resolve_path_color(p, i, True)
            # 色彩 + 线型双编码：Path 0 实线，Path 1 虚线，后续交替
            dsh = (i % 2 == 1) or (p.line_style == "dashed")
            styles.append(_PathVisualStyle(col, level_lw, dsh, swatch_lw))
        return styles, "okabe_ito_8"

    for i, p in enumerate(ir.paths):
        col, dsh = _MONO_MULTIPATH_CYCLE[i % len(_MONO_MULTIPATH_CYCLE)]
        if p.line_style == "dashed":
            dsh = True
        styles.append(_PathVisualStyle(col, level_lw, dsh, swatch_lw))
    return styles, "monochrome_gray"


def _resolve_path_color(path: EnergyPathIR, idx: int, use_color: bool) -> str | None:
    if not use_color:
        return None
    raw = (path.color or "").strip().lower()
    if raw:
        if raw in _NAMED_PATH_COLORS:
            return _NAMED_PATH_COLORS[raw]
        if raw.isdigit() and 4 <= int(raw) <= 9:
            return raw
    return OKABE_ITO_PATH_COLORS[idx % len(OKABE_ITO_PATH_COLORS)]


def _assign_x_slots(paths: list[EnergyPathIR]) -> tuple[list[list[float]], float]:
    n_max = max(len(p.states) for p in paths)
    max_slot = float(max(1, n_max - 1))
    if all(all(st.x is not None for st in p.states) for p in paths):
        xs = [float(st.x) for p in paths for st in p.states if st.x is not None]
        span = max(xs) - min(xs)
        if span > 1e-6:
            x_lo = min(xs)
            return [[(float(st.x) - x_lo) * max_slot / span for st in p.states] for p in paths], max_slot
    per_path = [
        [float(j) for j in range(len(p.states))]
        if len(p.states) == n_max
        else [j * max_slot / float(len(p.states) - 1) for j in range(len(p.states))]
        for p in paths
    ]
    if len(paths) >= 2:
        all_e = [st.energy for p in paths for st in p.states]
        e_tol, hb = max(0.06 * (max(all_e) - min(all_e)), 1.5), 0.22

        def _hits(x0: float, y0: float, x1: float, y1: float, bx: float, by: float) -> bool:
            lo, hi = max(min(x0, x1), bx - hb - 0.04), min(max(x0, x1), bx + hb + 0.04)
            if hi <= lo or abs(x1 - x0) < 1e-6:
                return False
            ya, yb = y0 + (y1 - y0) * ((lo - x0) / (x1 - x0)), y0 + (y1 - y0) * ((hi - x0) / (x1 - x0))
            return (min(ya, yb) - e_tol) <= by <= (max(ya, yb) + e_tol)

        for pi, p in enumerate(paths):
            if len(p.states) >= n_max:
                continue
            others = [(per_path[oi][oj], ost.energy) for oi, op in enumerate(paths) if oi != pi for oj, ost in enumerate(op.states) if 0 < oj < len(op.states) - 1]
            for j in range(1, len(p.states) - 1):
                if p.states[j].x is not None:
                    continue
                orig, sl_l, sl_r = per_path[pi][j], per_path[pi][j - 1], per_path[pi][j + 1]
                e_l, e_c, e_r = p.states[j - 1].energy, p.states[j].energy, p.states[j + 1].energy
                best_s = (999.0, orig)
                for d in (0.0, -0.25, -0.40, -0.55, 0.25, 0.40):
                    s = orig + d
                    if s <= sl_l + 0.55 or s >= sl_r - 0.55:
                        continue
                    hits = sum(1 for bx, by in others if _hits(sl_l + hb, e_l, s - hb, e_c, bx, by) or _hits(s + hb, e_c, sl_r - hb, e_r, bx, by))
                    score = hits * 10.0 + sum(1 for bx, _ in others if abs(s - bx) < 0.35) * 1.5 + abs(d)
                    if score < best_s[0]:
                        best_s = (score, s)
                per_path[pi][j] = best_s[1]
    return per_path, max_slot


def _match_state_index(states: list[EnergyStateIR], ref: str) -> int | None:
    key = (ref or "").strip()
    if not key:
        return None
    if key.isdigit() and 0 <= int(key) < len(states):
        return int(key)
    low = key.lower()
    for idx, st in enumerate(states):
        if st.label.strip().lower() == low:
            return idx
    for idx, st in enumerate(states):
        if low in st.label.strip().lower():
            return idx
    return None


def _select_barriers(
    ir: EnergyProfileIR,
    path_bar_keys: list[list[tuple[int, str, int]]],
    bars_by_key: dict[tuple[int, str, int], _LevelBar],
) -> tuple[list[tuple[int, _LevelBar, _LevelBar, str, bool, float]], list[dict[str, Any]]]:
    """选择待标能垒（每条路径的最高能垒 RDS 置最高优先级必标，其次尝试标注次级基元能垒）。"""
    rds_records: list[dict[str, Any]] = []
    for pi, p in enumerate(ir.paths):
        keys = path_bar_keys[pi]
        best_step: tuple[float, _LevelBar, _LevelBar] | None = None
        for j, st in enumerate(p.states):
            if st.kind != "ts" or j == 0:
                continue
            prev_mins = [k for k in range(j - 1, -1, -1) if p.states[k].kind != "ts"]
            ri = prev_mins[0] if prev_mins else min(range(j), key=lambda k: p.states[k].energy)
            rb, tb = bars_by_key[keys[ri]], bars_by_key[keys[j]]
            dg = tb.energy - rb.energy
            if dg > 0.5 and (best_step is None or dg > best_step[0]):
                best_step = (dg, rb, tb)
        if best_step is not None:
            rds_records.append({
                "path_index": pi,
                "from": best_step[1].label,
                "to": best_step[2].label,
                "dg": round(best_step[0], 4),
            })

    if not ir.show_barriers:
        return [], rds_records
    if ir.barriers:
        explicit: list[tuple[int, _LevelBar, _LevelBar, str, bool, float]] = []
        for b in ir.barriers:
            p, keys = ir.paths[b.path_index], path_bar_keys[b.path_index]
            ri, ti = _match_state_index(p.states, b.from_state), _match_state_index(p.states, b.to_state)
            if ri is None or ti is None or ri == ti:
                continue
            rb, tb = bars_by_key[keys[ri]], bars_by_key[keys[ti]]
            dg = tb.energy - rb.energy
            txt = b.label or f"\u0394G\u2021 = {_fmt_energy_val(dg)}"
            explicit.append((b.path_index, rb, tb, txt, True, dg))
        return explicit, rds_records

    rds_tier: list[tuple[float, int, _LevelBar, _LevelBar, str]] = []
    sec_tier: list[tuple[float, int, _LevelBar, _LevelBar, str]] = []
    for pi, p in enumerate(ir.paths):
        keys = path_bar_keys[pi]
        cands: list[tuple[float, int, _LevelBar, _LevelBar, str]] = []
        for j, st in enumerate(p.states):
            if st.kind != "ts" or j == 0:
                continue
            prev_mins = [k for k in range(j - 1, -1, -1) if p.states[k].kind != "ts"]
            ri = prev_mins[0] if prev_mins else min(range(j), key=lambda k: p.states[k].energy)
            rb, tb = bars_by_key[keys[ri]], bars_by_key[keys[j]]
            dg = tb.energy - rb.energy
            if dg > 0.5 and (rb.y - tb.y) >= 18.0:
                cands.append((dg, j, rb, tb, f"\u0394G\u2021 = {_fmt_energy_val(dg)}"))
        if not cands:
            continue
        cands.sort(key=lambda c: (-c[0], c[1]))
        rds_c = cands[0]
        rds_tier.append((rds_c[0], pi, rds_c[2], rds_c[3], rds_c[4]))
        for sc in cands[1:2]:
            sec_tier.append((sc[0], pi, sc[2], sc[3], sc[4]))

    rds_tier.sort(key=lambda c: -c[0])
    sec_tier.sort(key=lambda c: -c[0])
    ordered: list[tuple[int, _LevelBar, _LevelBar, str, bool, float]] = [
        (pi, rb, tb, txt, True, dg) for dg, pi, rb, tb, txt in rds_tier
    ] + [
        (pi, rb, tb, txt, False, dg) for dg, pi, rb, tb, txt in sec_tier
    ]
    return ordered, rds_records


# ------------------------------------------------------------------ 2D 避障求解

def _place_bar_labels(bar: _LevelBar, ctx: _CollisionCtx, *, state_fs: float, energy_fs: float) -> list[_TextItem]:
    """为单个能级短线确定性放置态名称与能量值，保证零文本重叠与零压线。"""
    lbl_text = f"{bar.label} ({bar.sublabel})" if bar.sublabel else bar.label
    val_text = _fmt_energy_val(bar.energy)
    lbl_runs = _profile_runs(lbl_text, base_face=FACE_BOLD, allow_formulas=True)
    val_runs = _profile_runs(val_text, base_face=FACE_PLAIN, allow_formulas=False)
    lbl_w, _ = ctx.measure(lbl_runs, state_fs)
    val_w, _ = ctx.measure(val_runs, energy_fs)

    nbrs = bar.neighbor_energies
    is_peak = (bar.kind == "ts") or (bool(nbrs) and all(bar.energy > ne + 1e-6 for ne in nbrs))
    is_valley = (not is_peak) and bool(nbrs) and all(bar.energy < ne - 1e-6 for ne in nbrs)
    gap_bar, gap_stack = 4.0, 2.6

    def _anchor(cx: float, w: float) -> tuple[float, str]:
        if cx - w * 0.5 < max(ctx.min_left, ctx.axis_x + 4.0):
            return max(ctx.min_left, ctx.axis_x + 4.5, bar.x0), "Left"
        if cx + w * 0.5 > ctx.max_right:
            return min(ctx.max_right, bar.x1), "Right"
        return cx, "Center"

    cands: list[tuple[float, _TextItem, _TextItem]] = []

    def _add_mode(mode: str, dx: float, vo: float, base_pen: float) -> None:
        cx = bar.cx + dx
        v_px, v_just = _anchor(cx, val_w)
        l_px, l_just = _anchor(cx, lbl_w)
        if mode == "stack_above":
            v_it = ctx.make_text(v_px, bar.y - gap_bar - vo - 0.25 * energy_fs, val_runs, energy_fs, v_just, "energy_val", val_text, bar.color)
            l_it = ctx.make_text(l_px, v_it.bbox.top - gap_stack - 0.25 * state_fs, lbl_runs, state_fs, l_just, "state_label", lbl_text, bar.color)
        elif mode == "stack_below":
            v_it = ctx.make_text(v_px, bar.y + gap_bar + vo + 0.80 * energy_fs, val_runs, energy_fs, v_just, "energy_val", val_text, bar.color)
            l_it = ctx.make_text(l_px, v_it.bbox.bottom + gap_stack + 0.80 * state_fs, lbl_runs, state_fs, l_just, "state_label", lbl_text, bar.color)
        elif mode == "split_val_up":
            v_it = ctx.make_text(v_px, bar.y - gap_bar - vo - 0.25 * energy_fs, val_runs, energy_fs, v_just, "energy_val", val_text, bar.color)
            l_it = ctx.make_text(l_px, bar.y + gap_bar + vo + 0.80 * state_fs, lbl_runs, state_fs, l_just, "state_label", lbl_text, bar.color)
        else:
            l_it = ctx.make_text(l_px, bar.y - gap_bar - vo - 0.25 * state_fs, lbl_runs, state_fs, l_just, "state_label", lbl_text, bar.color)
            v_it = ctx.make_text(v_px, bar.y + gap_bar + vo + 0.80 * energy_fs, val_runs, energy_fs, v_just, "energy_val", val_text, bar.color)
        cands.append((base_pen + 0.12 * abs(dx) + 0.18 * abs(vo), l_it, v_it))

    mode_order = (
        (("stack_above", 0.0), ("split_lbl_up", 1.4), ("split_val_up", 2.0), ("stack_below", 5.5))
        if is_peak
        else ((("stack_below", 0.0), ("split_val_up", 1.0), ("stack_above", 2.4), ("split_lbl_up", 3.0))
              if is_valley
              else (("split_val_up", 0.0), ("stack_above", 0.9), ("stack_below", 1.2), ("split_lbl_up", 1.8)))
    )
    for dx in (0.0, 6.0, -6.0, 12.0, -12.0, 18.0, -18.0, 26.0, -26.0):
        for vo in (0.0, 4.0, 9.0, 15.0):
            for mode, pen in mode_order:
                _add_mode(mode, dx, vo, pen)

    cands.sort(key=lambda c: c[0])
    for tpad, lpad, apad in ((3.8, 3.2, 3.5), (2.4, 2.2, 2.5)):
        for _, l_it, v_it in cands:
            if (
                l_it.bbox.distance_to_rect(v_it.bbox) >= 2.2
                and ctx.box_clear(l_it.bbox, text_pad=tpad, line_pad=lpad, arrow_pad=apad)
                and ctx.box_clear(v_it.bbox, text_pad=tpad, line_pad=lpad, arrow_pad=apad)
            ):
                return [l_it, v_it]

    # 独立逐项求解兜底（密集多路径场景仍严守零文本重叠）
    placed: list[_TextItem] = []
    for role, txt, runs, fs, w, pref_up in (
        ("state_label", lbl_text, lbl_runs, state_fs, lbl_w, is_peak),
        ("energy_val", val_text, val_runs, energy_fs, val_w, not is_valley),
    ):
        y_signs = (-1.0, 1.0) if pref_up else (1.0, -1.0)
        best: tuple[float, _TextItem] | None = None
        for tpad, lpad, apad in ((3.8, 3.6, 3.5), (2.4, 3.2, 2.5)):
            for dx in (0.0, 6.0, -6.0, 12.0, -12.0, 20.0, -20.0, 30.0, -30.0, 40.0, -40.0):
                for ys in y_signs:
                    for dy in (4.0, 9.0, 15.0, 22.0, 30.0):
                        px, just = _anchor(bar.cx + dx, w)
                        py = (bar.y - dy - 0.25 * fs) if ys < 0 else (bar.y + dy + 0.80 * fs)
                        it = ctx.make_text(px, py, runs, fs, just, role, txt, bar.color)
                        if ctx.box_clear(it.bbox, extra_texts=placed, text_pad=tpad, line_pad=lpad, arrow_pad=apad):
                            cost = 0.15 * abs(dx) + 0.25 * dy + (0.0 if ys == y_signs[0] else 2.5)
                            if best is None or cost < best[0]:
                                best = (cost, it)
            if best is not None:
                break
        if best is not None:
            placed.append(best[1])
    return placed


def _try_place_barrier(
    ref_bar: _LevelBar,
    ts_bar: _LevelBar,
    text: str,
    ctx: _CollisionCtx,
    *,
    color: str | None,
    barrier_fs: float,
    barrier_lw: float,
    tick_lw: float,
    is_rds: bool = False,
) -> tuple[_ArrowItem, list[_LineSeg], _TextItem] | None:
    """为单个能垒寻找零碰撞竖直双箭头 + ΔG‡ 标注落位（仅紧邻 ts_bar、杜绝超长辅助线）。"""
    y_top, y_bot = ts_bar.y + 2.5, ref_bar.y - 2.5
    if y_bot - y_top < 15.0:
        return None
    runs = _profile_runs(text, base_face=FACE_PLAIN, allow_formulas=False)
    valid_xs: list[float] = []
    # 上升侧优先（前序极小值 → TS 之间，底端参考虚线直连前序极小值黑杠），下降侧仅作避障回退
    cand_xs = (
        (ts_bar.x0 - 8.0, ts_bar.x0 - 5.0, ts_bar.x0 - 12.0, ts_bar.x0 + 4.0, ts_bar.cx, ts_bar.x0 - 18.0, ts_bar.x1 - 5.0, ts_bar.x1 + 8.0, ts_bar.x1 + 14.0, ts_bar.x1 + 20.0)
        if ref_bar.cx <= ts_bar.cx
        else (ts_bar.x1 + 8.0, ts_bar.x1 + 5.0, ts_bar.x1 + 12.0, ts_bar.x1 - 4.0, ts_bar.cx, ts_bar.x0 - 8.0, ts_bar.x0 - 14.0)
    )
    for cx in cand_xs:
        if ctx.axis_x + 8.0 < cx < ctx.max_right - 4.0 and all(abs(cx - vx) >= 2.0 for vx in valid_xs):
            valid_xs.append(cx)

    col_diff = abs(ts_bar.col_slot - ref_bar.col_slot)
    other_levels = [
        sg for sg in ctx.line_segs
        if sg.role == "level"
        and abs(sg.y0 - ref_bar.y) > 1.0
        and abs(sg.y0 - ts_bar.y) > 1.0
    ]

    pad_passes = ((3.8, 3.2, 3.5), (2.4, 2.2, 2.6)) if is_rds else ((3.8, 3.2, 3.5),)
    for tpad, lpad, apad in pad_passes:
        best: tuple[float, _ArrowItem, list[_LineSeg], _TextItem] | None = None
        for rank_x, bx in enumerate(valid_xs):
            p0, p1 = (bx, y_bot), (bx, y_top)
            if any(_seg_to_bbox_dist(p0, p1, ctx._safe_box(pt.bbox)) < apad for pt in ctx.placed_texts):
                continue
            if any(abs(ar.p0[0] - ar.p1[0]) < 1.0 and abs(ar.p0[0] - bx) < 8.0 for ar in ctx.arrows):
                continue

            # 仅当 ref_bar 与 ts_bar 紧邻且不穿越任何态柱/文本时才延伸至 ref_bar，否则仅画 18pt 短参考刻度虚线
            aux: list[_LineSeg] = []
            if bx > ref_bar.x1 + 1.5 or bx < ref_bar.x0 - 1.5:
                ext_x0, ext_x1 = (ref_bar.x1, bx + 2.0) if bx > ref_bar.x1 + 1.5 else (bx - 2.0, ref_bar.x0)
                ext_clear = (
                    col_diff <= 1.15
                    and abs(ext_x1 - ext_x0) <= 56.0
                    and all(_seg_to_bbox_dist((ext_x0, ref_bar.y), (ext_x1, ref_bar.y), ctx._safe_box(pt.bbox)) >= 2.6 for pt in ctx.placed_texts)
                    and not any(
                        abs(lv.y0 - ref_bar.y) < 3.5 and min(ext_x1, lv.x1) > max(ext_x0, lv.x0) + 1.0
                        for lv in other_levels
                    )
                )
                if ext_clear:
                    aux.append(_LineSeg(ext_x0, ref_bar.y, ext_x1, ref_bar.y, tick_lw, dashed=True, color=color, role="barrier_aux"))
                else:
                    tx0, tx1 = (bx - 14.0, bx + 4.0) if ref_bar.cx < bx else (bx - 4.0, bx + 14.0)
                    tx0 = max(ctx.axis_x + 3.0, tx0)
                    tx1 = min(ctx.max_right - 2.0, tx1)
                    aux.append(_LineSeg(tx0, ref_bar.y, tx1, ref_bar.y, tick_lw, dashed=True, color=color, role="barrier_aux"))
            if bx < ts_bar.x0 - 1.5:
                aux.append(_LineSeg(bx - 2.0, ts_bar.y, ts_bar.x0, ts_bar.y, tick_lw, dashed=True, color=color, role="barrier_aux"))
            elif bx > ts_bar.x1 + 1.5:
                aux.append(_LineSeg(ts_bar.x1, ts_bar.y, bx + 2.0, ts_bar.y, tick_lw, dashed=True, color=color, role="barrier_aux"))
            if any(_seg_to_bbox_dist((sg.x0, sg.y0), (sg.x1, sg.y1), ctx._safe_box(pt.bbox)) < 2.2 for sg in aux for pt in ctx.placed_texts):
                continue

            is_desc_side = (bx > ts_bar.cx + 1.0) if ref_bar.cx <= ts_bar.cx else (bx < ts_bar.cx - 1.0)
            desc_pen = 12.0 if is_desc_side else 0.0
            level_cross_pen = 25.0 * sum(
                1 for lv in other_levels
                if lv.x0 - 1.5 <= bx <= lv.x1 + 1.5 and y_top <= lv.y0 <= y_bot
            )
            other_conn_pen = 16.0 * sum(
                1 for sg in ctx.line_segs
                if sg.role == "connector" and sg.color != color
                and min(sg.x0, sg.x1) < bx < max(sg.x0, sg.x1)
                and y_top < (sg.y0 + (sg.y1 - sg.y0) * ((bx - sg.x0) / max(1e-6, sg.x1 - sg.x0))) < y_bot
            )
            ar_item = _ArrowItem(p0=p0, p1=p1, line_width=barrier_lw, double_headed=True, dashed=True, color=color, role="barrier")
            for frac in (0.50, 0.58, 0.66, 0.42, 0.74, 0.34, 0.26, 0.80, 0.20):
                py = y_top + (y_bot - y_top) * frac + 0.28 * barrier_fs
                for side_idx, (px, just) in enumerate((
                    (bx + 4.2, "Left"), (bx + 6.5, "Left"),
                    (bx - 4.2, "Right"), (bx - 6.5, "Right"),
                    (bx + 10.0, "Left"), (bx - 10.0, "Right"),
                )):
                    it = ctx.make_text(px, py, runs, barrier_fs, just, "barrier_label", text, color)
                    if it.bbox.left < ctx.axis_x + 4.0:
                        continue
                    if ctx.box_clear(it.bbox, extra_segs=aux, extra_arrows=[ar_item], text_pad=tpad, line_pad=lpad, arrow_pad=apad):
                        bridge_box = BBox(
                            min(bx, it.bbox.left) + 0.5,
                            it.bbox.top + 1.0,
                            max(bx, it.bbox.right) - 0.5,
                            it.bbox.bottom - 1.0,
                        )
                        sep_pen = (
                            60.0
                            if (
                                bridge_box.width > 1.0
                                and any(
                                    sg.role == "connector" and segment_intersects_rect((sg.x0, sg.y0), (sg.x1, sg.y1), bridge_box, pad=0.0)
                                    for sg in ctx.line_segs
                                )
                            )
                            else 0.0
                        )
                        cost = rank_x * 1.6 + abs(frac - 0.54) * 4.5 + side_idx * 0.4 + sep_pen + level_cross_pen + desc_pen + other_conn_pen
                        if best is None or cost < best[0]:
                            best = (cost, ar_item, aux, it)
            if best is not None and best[0] <= 2.2:
                break
        if best is not None:
            return best[1], best[2], best[3]
    return None


# ------------------------------------------------------------------ 主排版引擎

def plan_energy_profile_layout(
    ir: EnergyProfileIR,
    *,
    page_w: float = 540.0,
    page_h: float = 720.0,
    margin: float = 36.0,
    origin_y: float | None = None,
    style: str | StylePreset | None = None,
    font_size: float | None = None,
) -> EnergyProfileLayout:
    """规划自由能剖面图矢量排版并生成完整 CDXML。"""
    if not isinstance(ir, EnergyProfileIR):
        ir = EnergyProfileIR.from_dict(ir)

    preset = _resolve_preset(style or ir.style)
    cap_font_id = caption_font_id_for_preset(preset)
    cap_font_name = preset.caption_font or preset.font_name or "Arial"

    fs_scale = min(1.12, float(font_size) / 10.0) if (font_size is not None and font_size > 10.0) else 1.0
    tick_fs = energy_fs = barrier_fs = round(max(9.0, 9.0 * fs_scale), 1)
    state_fs = legend_fs = round(max(9.5, 9.5 * fs_scale), 1)
    axis_fs = round(max(10.0, 10.0 * fs_scale), 1)
    title_fs = round(max(11.5, 11.5 * fs_scale), 1)

    level_lw = round(max(2.2, preset.bold_width * 1.15), 2)
    swatch_lw = round(max(1.25, preset.line_width * 1.6), 2)
    conn_lw = tick_lw = barrier_lw = round(max(0.75, preset.line_width), 2)
    axis_lw = round(max(0.85, preset.line_width * 1.15), 2)

    # 默认 100% 纯黑白/单色灰阶（含多路径）；仅显式 color_paths=True 时启用 Okabe–Ito 彩色
    use_color = ir.color_paths is True
    path_styles, palette_id = _resolve_path_styles(ir, use_color=use_color, level_lw=level_lw, swatch_lw=swatch_lw)

    any_cjk = any(
        bool(s and _CJK_RE.search(s))
        for s in (
            [ir.title, ir.x_label, ir.y_label]
            + [p.name for p in ir.paths]
            + [st.label for p in ir.paths for st in p.states]
            + [st.sublabel for p in ir.paths for st in p.states]
        )
    )
    y_label_text = ir.y_label or _default_y_label(ir.unit, preset)
    x_label_text = ir.x_label or ("反应坐标" if any_cjk else "Reaction Coordinate")

    # 1. Y 轴圆整刻度
    all_energies = [st.energy for p in ir.paths for st in p.states]
    y_lo, y_hi, y_step, y_ticks = _compute_nice_ticks(min(all_energies), max(all_energies))
    tick_strs = [_fmt_tick_val(tv, y_step) for tv in y_ticks]

    # 2. 横向几何尺寸（严守 min_x >= 36.0 pt & content_width <= 468.0 pt，全期刊单页零出栏）
    left_margin = max(36.0, float(margin))
    max_total_w = min(468.0, page_w - 2.0 * left_margin) if page_w >= 440.0 else 468.0
    max_right_abs = left_margin + max_total_w

    max_tick_w = max(
        _measure_styled_text([(ts, FACE_PLAIN)], tick_fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)[0]
        for ts in tick_strs
    )
    tick_len, tick_gap = 4.0, 4.5
    axis_x = left_margin + max(max_tick_w + tick_len + tick_gap + 2.0, 26.0)

    per_path_slots, max_slot = _assign_x_slots(ir.paths)
    n_cols = max(2, int(round(max_slot)) + 1)
    avail_plot_w = max_right_abs - axis_x - 16.0
    bar_w = 34.0 if n_cols <= 5 else (28.0 if n_cols <= 7 else 22.0)
    pad_left, pad_right = (22.0, 18.0) if n_cols <= 6 else (16.0, 12.0)
    target_gap = 44.0 if n_cols <= 4 else (38.0 if n_cols <= 6 else 26.0)
    desired_plot_w = pad_left + n_cols * bar_w + (n_cols - 1) * target_gap + pad_right
    if desired_plot_w > avail_plot_w:
        bar_w = max(16.0, min(bar_w, (avail_plot_w - pad_left - pad_right - (n_cols - 1) * 14.0) / n_cols))
        col_gap = max(8.0, (avail_plot_w - pad_left - pad_right - n_cols * bar_w) / max(1, n_cols - 1))
        plot_w = pad_left + n_cols * bar_w + (n_cols - 1) * col_gap + pad_right
    else:
        plot_w = max(min(desired_plot_w, avail_plot_w), min(250.0, avail_plot_w))
        col_gap = (plot_w - pad_left - pad_right - n_cols * bar_w) / max(1, n_cols - 1)

    first_col_cx = axis_x + pad_left + bar_w * 0.5
    col_span_x = (n_cols - 1) * (bar_w + col_gap)
    x_axis_end = min(max_right_abs, axis_x + plot_w + 14.0)
    diag_cx_est = 0.5 * (left_margin + x_axis_end)

    # 3. 纵向区带：标题 -> 图例 -> Y 轴标题 -> 绘图区 -> X 轴标题
    cur_y = max(36.0, float(origin_y)) if origin_y is not None else left_margin
    placed_texts: list[_TextItem] = []
    line_segs: list[_LineSeg] = []
    arrows: list[_ArrowItem] = []
    warnings: list[str] = []

    if ir.title:
        t_runs = _profile_runs(ir.title, base_face=FACE_BOLD, allow_formulas=True)
        tw, _ = _measure_styled_text(t_runs, title_fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)
        t_cx = max(left_margin + tw * 0.5, min(diag_cx_est, max_right_abs - tw * 0.5))
        t_py = cur_y + 0.80 * title_fs
        t_bb = _text_box(t_cx, t_py, t_runs, title_fs, "Center", cap_font_id=cap_font_id, cap_font_name=cap_font_name)
        placed_texts.append(_TextItem(t_cx, t_py, t_runs, title_fs, "Center", t_bb, role="title", plain_text=ir.title))
        cur_y = t_bb.bottom + 10.0

    if len(ir.paths) >= 2 and any(p.name for p in ir.paths):
        swatch_w, swatch_gap, item_gap = 18.0, 5.0, 16.0
        leg_rows: list[list[tuple[str, list[Run], float, str | None, float, bool]]] = [[]]
        row_w, max_leg_w = 0.0, x_axis_end - left_margin
        for pi, p in enumerate(ir.paths):
            pname = p.name or f"Path {pi + 1}"
            pruns = _profile_runs(pname, base_face=FACE_PLAIN, allow_formulas=True)
            pw_t, _ = _measure_styled_text(pruns, legend_fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)
            psty = path_styles[pi]
            ent = (pname, pruns, pw_t, psty.color, psty.swatch_lw, psty.conn_dashed)
            ent_w = swatch_w + swatch_gap + pw_t
            if leg_rows[-1] and (row_w + item_gap + ent_w) > max_leg_w:
                leg_rows.append([ent])
                row_w = ent_w
            else:
                row_w = (row_w + item_gap + ent_w) if leg_rows[-1] else ent_w
                leg_rows[-1].append(ent)
        for r_items in leg_rows:
            tot_rw = sum(swatch_w + swatch_gap + e[2] for e in r_items) + item_gap * max(0, len(r_items) - 1)
            rx = max(left_margin, diag_cx_est - tot_rw * 0.5)
            l_py, sw_y = cur_y + 0.80 * legend_fs, cur_y + 0.50 * legend_fs
            row_bot = cur_y + legend_fs
            for pname, pruns, _, pcol, plw, p_dashed in r_items:
                line_segs.append(_LineSeg(rx, sw_y, rx + swatch_w, sw_y, plw, dashed=p_dashed, color=pcol, role="legend_swatch"))
                tx = rx + swatch_w + swatch_gap
                t_bb = _text_box(tx, l_py, pruns, legend_fs, "Left", cap_font_id=cap_font_id, cap_font_name=cap_font_name)
                placed_texts.append(_TextItem(tx, l_py, pruns, legend_fs, "Left", t_bb, color=pcol, role="legend", plain_text=pname))
                row_bot, rx = max(row_bot, t_bb.bottom), t_bb.right + item_gap
            cur_y = row_bot + 6.0
        cur_y += 4.0

    y_lbl_runs = _profile_runs(y_label_text, base_face=FACE_BOLD, allow_formulas=False)
    y_lbl_w, _ = _measure_styled_text(y_lbl_runs, axis_fs, cap_font_id=cap_font_id, cap_font_name=cap_font_name)
    y_lbl_x, y_lbl_py = max(left_margin, axis_x - y_lbl_w * 0.5), cur_y + 0.80 * axis_fs
    y_lbl_bb = _text_box(y_lbl_x, y_lbl_py, y_lbl_runs, axis_fs, "Left", cap_font_id=cap_font_id, cap_font_name=cap_font_name)
    placed_texts.append(_TextItem(y_lbl_x, y_lbl_py, y_lbl_runs, axis_fs, "Left", y_lbl_bb, role="y_label", plain_text=y_label_text))

    y_axis_top = y_lbl_bb.bottom + 9.5
    plot_top = y_axis_top + 20.0
    plot_h = 205.0 if len(ir.paths) == 1 else 220.0
    axis_y = plot_top + plot_h

    def _energy_to_y(e: float) -> float:
        return axis_y - ((e - y_lo) / max(1e-6, y_hi - y_lo)) * plot_h

    def _slot_to_cx(slot: float) -> float:
        return first_col_cx if max_slot <= 1e-6 else first_col_cx + (slot / max_slot) * col_span_x

    arrows.append(_ArrowItem((axis_x, axis_y), (axis_x, y_axis_top), axis_lw, role="y_axis"))
    arrows.append(_ArrowItem((axis_x, axis_y), (x_axis_end, axis_y), axis_lw, role="x_axis"))

    for tv, tstr in zip(y_ticks, tick_strs):
        ty = _energy_to_y(tv)
        line_segs.append(_LineSeg(axis_x - tick_len, ty, axis_x, ty, tick_lw, role="tick"))
        t_px, t_py = axis_x - tick_len - tick_gap, ty + 0.30 * tick_fs
        t_bb = _text_box(t_px, t_py, [(tstr, FACE_PLAIN)], tick_fs, "Right", cap_font_id=cap_font_id, cap_font_name=cap_font_name)
        placed_texts.append(_TextItem(t_px, t_py, [(tstr, FACE_PLAIN)], tick_fs, "Right", t_bb, role="tick_label", plain_text=tstr))

    x_lbl_runs = _profile_runs(x_label_text, base_face=FACE_BOLD, allow_formulas=False)
    x_lbl_cx, x_lbl_py = 0.5 * (axis_x + x_axis_end), axis_y + 10.5 + 0.80 * axis_fs
    x_lbl_bb = _text_box(x_lbl_cx, x_lbl_py, x_lbl_runs, axis_fs, "Center", cap_font_id=cap_font_id, cap_font_name=cap_font_name)
    placed_texts.append(_TextItem(x_lbl_cx, x_lbl_py, x_lbl_runs, axis_fs, "Center", x_lbl_bb, role="x_label", plain_text=x_label_text))

    # 4. 构建能级短线（共享态自动去重为中性黑线）与同源连接线
    bars_by_key: dict[tuple[int, str, int], _LevelBar] = {}
    bar_order: list[tuple[int, str, int]] = []
    path_bar_keys: list[list[tuple[int, str, int]]] = []

    for pi, p in enumerate(ir.paths):
        p_keys: list[tuple[int, str, int]] = []
        psty = path_styles[pi]
        for j, st in enumerate(p.states):
            sl = per_path_slots[pi][j]
            key = (int(round(sl * 1000.0)), st.label.strip().lower(), int(round(st.energy * 1_000_000.0)))
            if key in bars_by_key:
                bar = bars_by_key[key]
                bar.shared, bar.color, bar.line_width = True, None, level_lw
                if pi not in bar.path_indices:
                    bar.path_indices.append(pi)
            else:
                cx, y_val = _slot_to_cx(sl), _energy_to_y(st.energy)
                bar = _LevelBar(
                    key, sl, cx, cx - bar_w * 0.5, cx + bar_w * 0.5, y_val,
                    st.label, st.sublabel, st.energy, st.kind, psty.color, psty.level_lw, False, [pi],
                )
                bars_by_key[key] = bar
                bar_order.append(key)
            p_keys.append(key)
        path_bar_keys.append(p_keys)

    for pi, keys in enumerate(path_bar_keys):
        psty = path_styles[pi]
        for j, k in enumerate(keys):
            cur_b = bars_by_key[k]
            if j > 0:
                prev_b = bars_by_key[keys[j - 1]]
                cur_b.neighbor_energies.append(prev_b.energy)
                if cur_b.x0 > prev_b.x1 + 0.5:
                    line_segs.append(_LineSeg(prev_b.x1, prev_b.y, cur_b.x0, cur_b.y, conn_lw, dashed=psty.conn_dashed, color=psty.color))
                elif prev_b.x0 > cur_b.x1 + 0.5:
                    line_segs.append(_LineSeg(prev_b.x0, prev_b.y, cur_b.x1, cur_b.y, conn_lw, dashed=psty.conn_dashed, color=psty.color))
            if j + 1 < len(keys):
                cur_b.neighbor_energies.append(bars_by_key[keys[j + 1]].energy)

    for k in bar_order:
        b = bars_by_key[k]
        line_segs.append(_LineSeg(b.x0, b.y, b.x1, b.y, b.line_width, dashed=False, color=b.color, role="level"))

    # 5. 2D 确定性避障放置全部态标签与能量值
    ctx = _CollisionCtx(placed_texts, line_segs, arrows, cap_font_id, cap_font_name, axis_x, axis_y, left_margin, max_right_abs, y_axis_top + 2.0)
    for bar in sorted((bars_by_key[k] for k in bar_order), key=lambda b: (0 if b.kind == "ts" else 1, b.col_slot, b.y)):
        placed_texts.extend(_place_bar_labels(bar, ctx, state_fs=state_fs, energy_fs=energy_fs))

    # 6. 能垒 ΔG‡ 双箭头与标注（每条路径的决速步 RDS 优先必标）
    barriers_drawn = 0
    drawn_barrier_records: list[dict[str, Any]] = []
    sel_barriers, rds_records = _select_barriers(ir, path_bar_keys, bars_by_key)
    for pi, rb, tb, b_txt, is_rds, dg_val in sel_barriers:
        sol = _try_place_barrier(
            rb, tb, b_txt, ctx,
            color=path_styles[pi].color, barrier_fs=barrier_fs, barrier_lw=barrier_lw, tick_lw=tick_lw, is_rds=is_rds,
        )
        if sol is None:
            warnings.append(f"画布空间紧凑，已跳过{'决速步' if is_rds else '次要'}能垒标注（{rb.label} → {tb.label}: {b_txt}）以避免重叠。")
            continue
        ar_item, aux_segs, t_item = sol
        arrows.append(ar_item)
        line_segs.extend(aux_segs)
        placed_texts.append(t_item)
        barriers_drawn += 1
        drawn_barrier_records.append({
            "path_index": pi, "from": rb.label, "to": tb.label, "dg": round(dg_val, 4), "text": b_txt, "is_rds": is_rds,
        })

    # 7. 真实包围盒与水平居中（严守 min_x >= 36.0 pt）
    all_boxes = (
        [t.bbox for t in placed_texts]
        + [BBox.from_coords(s.x0, s.y0, s.x1, s.y1) for s in line_segs]
        + [BBox.from_coords(a.p0[0], a.p0[1], a.p1[0], a.p1[1]).expand(3.5) for a in arrows]
    )
    overall = all_boxes[0]
    for bx in all_boxes[1:]:
        overall = overall.union(bx)

    shift_x = 0.0
    if overall.left < left_margin:
        shift_x = left_margin - overall.left
    elif overall.width < page_w - 2.0 * left_margin:
        target_left = max(left_margin, 0.5 * (page_w - overall.width))
        if target_left + overall.width <= page_w - left_margin + 0.5:
            shift_x = target_left - overall.left

    if abs(shift_x) > 1e-4:
        for t in placed_texts:
            t.px += shift_x
            t.bbox = t.bbox.shift(shift_x, 0.0)
        for sg in line_segs:
            sg.x0 += shift_x
            sg.x1 += shift_x
        for ar in arrows:
            ar.p0 = (ar.p0[0] + shift_x, ar.p0[1])
            ar.p1 = (ar.p1[0] + shift_x, ar.p1[1])
        overall = overall.shift(shift_x, 0.0)

    # 8. 单次序列化为单顶层 <group> CDXML（附隐藏势能面元数据供 Linter PES-01..05 真实审计）
    ids = itertools.count(100)
    pes_meta_json = json.dumps(
        {
            "unit": ir.unit, "show_barriers": bool(ir.show_barriers),
            "paths": [{"name": p.name, "states": [{"label": st.label, "energy": st.energy, "kind": st.kind} for st in p.states]} for p in ir.paths],
            "rds": rds_records, "drawn_barriers": drawn_barrier_records,
        },
        ensure_ascii=False, separators=(",", ":"),
    )
    body_parts: list[str] = [
        f'<objecttag id="{next(ids)}" TagType="String" Visible="no" Persistent="yes" Name="{ENERGY_TAG_NAME}" Value="energy_profile"/>',
        f'<objecttag id="{next(ids)}" TagType="String" Visible="no" Persistent="yes" Name="{ENERGY_META_TAG_NAME}" Value="{escape(pes_meta_json, {chr(34): "&quot;"})}"/>',
    ]
    role_order = {"barrier_aux": 0, "connector": 1, "tick": 2, "level": 3, "legend_swatch": 4}
    for sg in sorted(line_segs, key=lambda s: role_order.get(s.role, 2)):
        is_bold_bar = (not sg.dashed) and sg.role == "level"
        lt = ' LineType="Dashed"' if sg.dashed else (' LineType="Bold"' if is_bold_bar else "")
        bw_attr = f' BoldWidth="{_fmt_num(sg.line_width)}"' if is_bold_bar else ""
        col = f' color="{escape(sg.color)}"' if sg.color else ""
        body_parts.append(
            f'<graphic id="{next(ids)}" BoundingBox="{_fmt(sg.x0)} {_fmt(sg.y0)} {_fmt(sg.x1)} {_fmt(sg.y1)}" '
            f'GraphicType="Line"{lt}{bw_attr} LineWidth="{_fmt_num(sg.line_width)}"{col}/>'
        )
    for ar in arrows:
        c_attr = f'color="{escape(ar.color)}"' if ar.color else ""
        if ar.double_headed:
            lt = ' LineType="Dashed"' if ar.dashed else ""
            col_s = f" {c_attr}" if c_attr else ""
            body_parts.append(
                f'<arrow id="{next(ids)}"{lt} '
                f'BoundingBox="{_fmt(min(ar.p0[0], ar.p1[0]) - 3.5)} {_fmt(min(ar.p0[1], ar.p1[1]))} '
                f'{_fmt(max(ar.p0[0], ar.p1[0]) + 3.5)} {_fmt(max(ar.p0[1], ar.p1[1]))}" '
                f'ArrowheadType="Solid" ArrowheadHead="Full" ArrowheadTail="Full" '
                f'HeadSize="700" ArrowheadWidth="200" LineWidth="{_fmt_num(ar.line_width)}" '
                f'Head3D="{_fmt(ar.p1[0])} {_fmt(ar.p1[1])} 0.0" Tail3D="{_fmt(ar.p0[0])} {_fmt(ar.p0[1])} 0.0"{col_s}/>'
            )
        else:
            body_parts.extend(build_straight_arrow_xml(ids, ar.p0, ar.p1, arrow_type="single", preset=preset, line_width=ar.line_width, extra_attrs=c_attr))
    for t in placed_texts:
        inner = runs_to_cdxml(t.runs, cap_font_id, _fmt_num(t.font_size), color=t.color, greek_font_id=GREEK_FONT_ID, cjk_font_id=CJK_FONT_ID, debold_cjk=True)
        bb = t.bbox
        plain = t.plain_text or "".join(r[0] for r in t.runs)
        body_parts.append(
            f'<t id="{next(ids)}" p="{_fmt(t.px)} {_fmt(t.py)}" '
            f'BoundingBox="{_fmt(bb.left)} {_fmt(bb.top)} {_fmt(bb.right)} {_fmt(bb.bottom)}" '
            f'Justification="{t.just}" WordWrapWidth="{_wrap_width(plain, t.font_size)}" '
            f'InterpretChemically="no">{inner}</t>'
        )

    grp_xml = (
        f'<group id="{next(ids)}" BoundingBox="{_fmt(overall.left)} {_fmt(overall.top)} {_fmt(overall.right)} {_fmt(overall.bottom)}">'
        + "".join(body_parts)
        + "</group>"
    )
    hp = max(1, math.ceil((overall.bottom + left_margin) / max(100.0, page_h)))
    full_cdxml = wrap_cdxml_document(
        grp_xml, preset, page_w=page_w, page_h=max(page_h, hp * page_h),
        width_pages=1, height_pages=hp, drawing_space="poster", palette_id=palette_id,
    )
    return EnergyProfileLayout(
        full_cdxml=full_cdxml,
        rect=Rect(overall.left, overall.top, overall.right, overall.bottom),
        state_count=len(bar_order),
        path_count=len(ir.paths),
        warnings=warnings,
        meta={
            "unit": ir.unit,
            "path_count": len(ir.paths),
            "unique_level_count": len(bar_order),
            "total_state_count": ir.total_states,
            "barriers_drawn": barriers_drawn,
            "drawn_barriers": drawn_barrier_records,
            "rds": rds_records,
            "use_color": use_color,
            "palette_id": palette_id or preset.color_palette_id,
            "y_range": [y_lo, y_hi],
            "y_step": y_step,
        },
    )


def build_energy_profile_cdxml(ir: EnergyProfileIR, **kwargs) -> str:
    """快捷入口：直接构建自由能剖面图完整 CDXML 字符串。"""
    return plan_energy_profile_layout(ir, **kwargs).full_cdxml


# ------------------------------------------------------------------ 几何与排版自检

def check_energy_profile_geometry(cdxml: str) -> list[str]:
    """自检自由能剖面图 CDXML 的页宽、左缘、文本重叠、文本-线段/箭头净空、字号底线与真减号。"""
    idx = (cdxml or "").find("<CDXML")
    body = cdxml[idx:] if idx >= 0 else (cdxml or "")
    if not body.strip():
        return ["空 CDXML 文档"]
    try:
        root = ET.fromstring(body)
    except ET.ParseError as e:
        return [f"CDXML 解析失败：{e}"]

    fmap = {str(f.get("id")): str(f.get("name") or "Arial") for f in root.findall("./fonttable/font") if f.get("id")}
    default_font = fmap.get(str(root.get("CaptionFont") or "3"), "Arial") or "Arial"
    try:
        default_size = float(root.get("CaptionSize") or 10.0)
    except ValueError:
        default_size = 10.0

    issues: list[str] = []
    texts: list[tuple[str, str, BBox]] = []
    lines: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    arrows: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    all_boxes: list[BBox] = []

    for gr in root.iter("graphic"):
        raw_bb = (gr.get("BoundingBox") or "").split()
        if len(raw_bb) >= 4:
            try:
                x0, y0, x1, y1 = (float(raw_bb[k]) for k in range(4))
            except ValueError:
                continue
            all_boxes.append(BBox.from_coords(x0, y0, x1, y1))
            if (gr.get("GraphicType") or "").strip() == "Line":
                lines.append((gr.get("id") or "?", (x0, y0), (x1, y1)))

    for ar in root.iter("arrow"):
        t_raw, h_raw = (ar.get("Tail3D") or "").split(), (ar.get("Head3D") or "").split()
        if len(t_raw) >= 2 and len(h_raw) >= 2:
            try:
                p0, p1 = (float(t_raw[0]), float(t_raw[1])), (float(h_raw[0]), float(h_raw[1]))
            except ValueError:
                continue
            all_boxes.append(BBox.from_points([p0, p1]))
            has_head = (
                (ar.get("ArrowheadHead") or "").strip() not in ("", "None")
                or (ar.get("ArrowheadTail") or "").strip() not in ("", "None")
            )
            if not has_head:
                # ChemDraw 23.1.1 回读导出时会将无箭尖 <graphic GraphicType="Line"> 转为无箭尖 <arrow>
                lines.append((ar.get("id") or "?", p0, p1))
                continue
            arrows.append((ar.get("id") or "?", p0, p1))
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-4:
                ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])) % 180.0
                dev = min(min(ang, 180.0 - ang), abs(ang - 90.0))
                if dev > 0.5:
                    issues.append(f"箭头 #{ar.get('id')} 倾角 {dev:.2f}° > 0.5°")

    for t in root.iter("t"):
        raw = "".join(t.itertext()).strip()
        if not raw:
            continue
        tid = t.get("id") or "?"
        if re.fullmatch(r"-\d+(?:\.\d+)?", raw):
            issues.append(f"文本 #{tid} ({raw!r}) 使用 ASCII 连字符而非真减号 '−'")
        tp_raw = (t.get("p") or "").split()
        specs, max_fs = [], 0.0
        for s in t.findall("s"):
            stxt = s.text or ""
            if not stxt:
                continue
            try:
                sz = float(s.get("size") or default_size)
                face = int(s.get("face") or "0")
            except ValueError:
                sz, face = default_size, 0
            if sz < 9.0 - 1e-4:
                issues.append(f"文本 #{tid} ({raw!r}) 字号 {sz:g} pt < 9.0 pt 底线")
            max_fs = max(max_fs, sz)
            specs.append((stxt, face, fmap.get(str(s.get("font") or "")) or None, sz))
        eff_fs = max_fs if max_fs > 0.0 else default_size
        if len(tp_raw) >= 2 and specs:
            try:
                px, py = float(tp_raw[0]), float(tp_raw[1])
            except ValueError:
                continue
            w, _ = measure_runs(specs, default_font=default_font, font_size=eff_fs)
            bb = BBox(*text_bbox_from_baseline(px, py, max(2.0, w), eff_fs, justification=(t.get("Justification") or "Left").strip()))
            texts.append((tid, raw, bb))
            all_boxes.append(bb)

    if all_boxes:
        union = all_boxes[0]
        for b in all_boxes[1:]:
            union = union.union(b)
        if union.left < 36.0 - 0.5:
            issues.append(f"左缘越界：min_x={union.left:.2f} pt < 36.0 pt")
        if union.width > 504.0 + 0.5:
            issues.append(f"内容过宽：width={union.width:.2f} pt > 504.0 pt")
    page = root.find("page")
    if page is not None and page.get("WidthPages") not in (None, "1"):
        issues.append(f"WidthPages={page.get('WidthPages')!r} != '1'")

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            area = texts[i][2].overlap_area(texts[j][2])
            if area > 0.05:
                issues.append(f"文本重叠：#{texts[i][0]}({texts[i][1]!r}) 与 #{texts[j][0]}({texts[j][1]!r}) 面积 {area:.2f} pt²")
    for tid, txt, bb in texts:
        for aid, p0, p1 in arrows:
            d = _seg_to_bbox_dist(p0, p1, bb)
            if d < 1.5:
                issues.append(f"文本-箭头过近：#{tid}({txt!r}) 距箭头 #{aid} 仅 {d:.2f} pt")
        for lid, p0, p1 in lines:
            d = _seg_to_bbox_dist(p0, p1, bb)
            if d < 0.8:
                issues.append(f"文本-线段碰撞：#{tid}({txt!r}) 距线段 #{lid} 仅 {d:.2f} pt")
    return issues
