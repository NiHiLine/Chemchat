"""Single source of truth for text width and baseline-anchored bounding-box metrics.

On Windows (`sys.platform == "win32"`), uses thread-safe cached Windows GDI
`GetTextExtentPoint32W` via stdlib `ctypes` (`gdi32.dll`) with a high-DPI
logical height multiplier (`mul = 10`) for sub-pixel accuracy, and automatically
falls back to an accurate script-aware proportional character-width table on
non-Windows platforms or when GDI measurement is unavailable.
"""
from __future__ import annotations

import ctypes
from functools import lru_cache
import re
import sys
import threading
from typing import Sequence

FACE_PLAIN = 0
FACE_BOLD = 1
FACE_ITALIC = 2
FACE_SUBSCRIPT = 32
FACE_SUPERSCRIPT = 64
FACE_FORMULA = 96

_CJK_CHAR_RE = re.compile(r"[\u2e80-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]+")
_SUBSCRIPT_DIGIT_RE = re.compile(r"(?<=[A-Za-z)\]])(\d+)")

_SUB_SUPER_SCALE = 0.72
_BOLD_FALLBACK_SCALE = 1.07
_GDI_MUL = 10

# ---------------------------------------------------------------- Windows GDI backend
_GDI_LOCK = threading.Lock()
_GDI_READY = False
_GDI32 = None


class _SIZE(ctypes.Structure):
    _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]


def _init_gdi() -> bool:
    global _GDI_READY, _GDI32
    if _GDI_READY:
        return _GDI32 is not None
    _GDI_READY = True
    if sys.platform != "win32":
        return False
    try:
        gdi32 = ctypes.windll.gdi32
        gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
        gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
        gdi32.DeleteDC.argtypes = [ctypes.c_void_p]
        gdi32.DeleteDC.restype = ctypes.c_int
        gdi32.CreateFontW.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_wchar_p,
        ]
        gdi32.CreateFontW.restype = ctypes.c_void_p
        gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        gdi32.SelectObject.restype = ctypes.c_void_p
        gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
        gdi32.DeleteObject.restype = ctypes.c_int
        gdi32.GetTextExtentPoint32W.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_int,
            ctypes.POINTER(_SIZE),
        ]
        gdi32.GetTextExtentPoint32W.restype = ctypes.c_int
        _GDI32 = gdi32
        return True
    except Exception:
        _GDI32 = None
        return False


@lru_cache(maxsize=4096)
def _gdi_measure_width_cached(
    text: str,
    font_name: str,
    height_tenths: int,
    weight: int,
    italic: int,
) -> float | None:
    if not text or height_tenths <= 0:
        return 0.0
    if not _init_gdi() or _GDI32 is None:
        return None
    with _GDI_LOCK:
        hdc = _GDI32.CreateCompatibleDC(None)
        if not hdc:
            return None
        hfont = None
        old_obj = None
        try:
            hfont = _GDI32.CreateFontW(
                -height_tenths,
                0,
                0,
                0,
                weight,
                italic,
                0,
                0,
                1,  # DEFAULT_CHARSET
                0,  # OUT_DEFAULT_PRECIS
                0,  # CLIP_DEFAULT_PRECIS
                0,  # DEFAULT_QUALITY
                0,  # DEFAULT_PITCH
                font_name,
            )
            if not hfont:
                return None
            old_obj = _GDI32.SelectObject(hdc, hfont)
            sz = _SIZE()
            ok = _GDI32.GetTextExtentPoint32W(hdc, text, len(text), ctypes.byref(sz))
            if not ok:
                return None
            return sz.cx / float(_GDI_MUL)
        except Exception:
            return None
        finally:
            if old_obj:
                _GDI32.SelectObject(hdc, old_obj)
            if hfont:
                _GDI32.DeleteObject(hfont)
            _GDI32.DeleteDC(hdc)


# ---------------------------------------------------------------- Proportional fallback table
_ARIAL_WIDTHS: dict[str, float] = {
    " ": 0.278,
    "!": 0.278,
    '"': 0.355,
    "#": 0.556,
    "$": 0.556,
    "%": 0.889,
    "&": 0.667,
    "'": 0.191,
    "(": 0.333,
    ")": 0.333,
    "*": 0.389,
    "+": 0.584,
    ",": 0.278,
    "-": 0.333,
    ".": 0.278,
    "/": 0.278,
    ":": 0.278,
    ";": 0.278,
    "<": 0.584,
    "=": 0.584,
    ">": 0.584,
    "?": 0.556,
    "@": 1.015,
    "[": 0.278,
    "\\": 0.278,
    "]": 0.278,
    "^": 0.469,
    "_": 0.556,
    "`": 0.333,
    "{": 0.334,
    "|": 0.260,
    "}": 0.334,
    "~": 0.584,
    # Uppercase
    "A": 0.667,
    "B": 0.667,
    "C": 0.722,
    "D": 0.722,
    "E": 0.667,
    "F": 0.611,
    "G": 0.778,
    "H": 0.722,
    "I": 0.278,
    "J": 0.500,
    "K": 0.667,
    "L": 0.556,
    "M": 0.833,
    "N": 0.722,
    "O": 0.778,
    "P": 0.667,
    "Q": 0.778,
    "R": 0.722,
    "S": 0.667,
    "T": 0.611,
    "U": 0.722,
    "V": 0.667,
    "W": 0.944,
    "X": 0.667,
    "Y": 0.667,
    "Z": 0.611,
    # Lowercase
    "a": 0.556,
    "b": 0.556,
    "c": 0.500,
    "d": 0.556,
    "e": 0.556,
    "f": 0.278,
    "g": 0.556,
    "h": 0.556,
    "i": 0.222,
    "j": 0.222,
    "k": 0.500,
    "l": 0.222,
    "m": 0.833,
    "n": 0.556,
    "o": 0.556,
    "p": 0.556,
    "q": 0.556,
    "r": 0.333,
    "s": 0.500,
    "t": 0.278,
    "u": 0.556,
    "v": 0.500,
    "w": 0.722,
    "x": 0.500,
    "y": 0.500,
    "z": 0.500,
    # Common chemistry / typography symbols
    "\u2212": 0.584,  # − minus
    "\u2013": 0.556,  # – en-dash
    "\u2014": 1.000,  # — em-dash
    "\u00b0": 0.400,  # ° degree
    "\u00b7": 0.278,  # · middle dot
    "\u2022": 0.350,  # • bullet/radical
    "\u2021": 0.556,  # ‡ double dagger
    "\u2295": 0.780,  # ⊕
    "\u2296": 0.780,  # ⊖
    "\u03b1": 0.580,  # α
    "\u03b2": 0.580,  # β
    "\u03b3": 0.520,  # γ
    "\u03b4": 0.556,  # δ
    "\u03b5": 0.500,  # ε
    "\u03b7": 0.556,  # η
    "\u03ba": 0.520,  # κ
    "\u03bc": 0.576,  # μ
    "\u03bd": 0.500,  # ν
    "\u03c0": 0.610,  # π
    "\u0394": 0.612,  # Δ
}

_SERIF_FONT_TOKENS = ("times", "georgia", "garamond", "cambria", "serif", "palatino")


def _is_cjk_char(ch: str) -> bool:
    o = ord(ch)
    return (
        0x2E80 <= o <= 0x303F
        or 0x3040 <= o <= 0x30FF
        or 0x3400 <= o <= 0x4DBF
        or 0x4E00 <= o <= 0x9FFF
        or 0xAC00 <= o <= 0xD7AF
        or 0xFF00 <= o <= 0xFFEF
    )


def _fallback_char_em(ch: str, is_serif: bool) -> float:
    if _is_cjk_char(ch):
        return 1.00
    if ch.isdigit():
        return 0.500 if is_serif else 0.556
    base = _ARIAL_WIDTHS.get(ch)
    if base is not None:
        return base * (0.90 if is_serif else 1.0)
    if 0x0370 <= ord(ch) <= 0x03FF:
        return 0.54 if is_serif else 0.58
    if ch.isupper():
        return 0.64 if is_serif else 0.68
    if ch.islower():
        return 0.48 if is_serif else 0.54
    return 0.58


def measure_run_width_fallback(
    text: str,
    font_name: str = "Arial",
    font_size: float = 10.0,
    face: int = 0,
) -> float:
    """Pure-Python proportional character-width estimator (used when GDI is unavailable)."""
    if not text or font_size <= 0.0:
        return 0.0
    is_serif = any(tok in (font_name or "").lower() for tok in _SERIF_FONT_TOKENS)
    bold_mult = _BOLD_FALLBACK_SCALE if (face & FACE_BOLD) else 1.0
    sub_bits = face & FACE_FORMULA

    if sub_bits in (FACE_SUBSCRIPT, FACE_SUPERSCRIPT):
        eff_size = font_size * _SUB_SUPER_SCALE
        return sum(_fallback_char_em(ch, is_serif) for ch in text) * eff_size * bold_mult

    if sub_bits == FACE_FORMULA:
        # In CDXML formula mode (face=96), digits following letters or )/] render at subscript scale
        total = 0.0
        pos = 0
        for m in _SUBSCRIPT_DIGIT_RE.finditer(text):
            s, e = m.span()
            if s > pos:
                total += sum(_fallback_char_em(ch, is_serif) for ch in text[pos:s]) * font_size
            total += sum(_fallback_char_em(ch, is_serif) for ch in m.group(1)) * (font_size * _SUB_SUPER_SCALE)
            pos = e
        if pos < len(text):
            total += sum(_fallback_char_em(ch, is_serif) for ch in text[pos:]) * font_size
        return total * bold_mult

    return sum(_fallback_char_em(ch, is_serif) for ch in text) * font_size * bold_mult


def _measure_single_segment(
    text: str,
    font_name: str,
    eff_size: float,
    face: int,
    *,
    use_gdi: bool = True,
) -> float:
    if not text or eff_size <= 0.0:
        return 0.0
    if use_gdi and sys.platform == "win32":
        height_tenths = max(1, int(round(eff_size * _GDI_MUL)))
        weight = 700 if (face & FACE_BOLD) else 400
        italic = 1 if (face & FACE_ITALIC) else 0
        w = _gdi_measure_width_cached(text, font_name or "Arial", height_tenths, weight, italic)
        if w is not None and w > 0.0:
            return w
    return measure_run_width_fallback(text, font_name=font_name, font_size=eff_size, face=(face & ~FACE_FORMULA))


def measure_run_width(
    text: str,
    font_name: str = "Arial",
    font_size: float = 10.0,
    face: int = 0,
    *,
    use_gdi: bool = True,
) -> float:
    """Measure the advance width (in pt) of a single styled text run (single line).

    Handles bold, italic, subscript/superscript (`face & 96 in (32, 64)` scaled by 0.72),
    and CDXML formula runs (`face & 96 == 96`, scaling subscript digits after letters).
    """
    if not text or font_size <= 0.0:
        return 0.0
    if "\n" in text:
        return max(
            measure_run_width(ln, font_name=font_name, font_size=font_size, face=face, use_gdi=use_gdi)
            for ln in text.split("\n")
        )

    sub_bits = face & FACE_FORMULA
    if sub_bits in (FACE_SUBSCRIPT, FACE_SUPERSCRIPT):
        return _measure_single_segment(text, font_name, font_size * _SUB_SUPER_SCALE, face, use_gdi=use_gdi)

    if sub_bits == FACE_FORMULA:
        total = 0.0
        pos = 0
        for m in _SUBSCRIPT_DIGIT_RE.finditer(text):
            s, e = m.span()
            if s > pos:
                total += _measure_single_segment(text[pos:s], font_name, font_size, face & ~FACE_FORMULA, use_gdi=use_gdi)
            total += _measure_single_segment(
                m.group(1), font_name, font_size * _SUB_SUPER_SCALE, face & ~FACE_FORMULA, use_gdi=use_gdi
            )
            pos = e
        if pos < len(text):
            total += _measure_single_segment(text[pos:], font_name, font_size, face & ~FACE_FORMULA, use_gdi=use_gdi)
        return total

    return _measure_single_segment(text, font_name, font_size, face, use_gdi=use_gdi)


def _split_script_segments(
    text: str,
    base_font: str,
    cjk_font: str,
    greek_font: str,
) -> list[tuple[str, str]]:
    """Split a text run into (segment, resolved_font) by CJK and Greek nu boundaries."""
    if not text:
        return []
    out: list[tuple[str, str]] = []
    pos = 0
    for m in _CJK_CHAR_RE.finditer(text):
        s, e = m.span()
        if s > pos:
            out.append((text[pos:s], base_font))
        out.append((m.group(0), cjk_font))
        pos = e
    if pos < len(text):
        out.append((text[pos:], base_font))

    final: list[tuple[str, str]] = []
    for seg, fnt in out:
        if fnt == base_font and "\u03bd" in seg:
            p = 0
            for idx, ch in enumerate(seg):
                if ch == "\u03bd":
                    if idx > p:
                        final.append((seg[p:idx], fnt))
                    final.append(("\u03bd", greek_font))
                    p = idx + 1
            if p < len(seg):
                final.append((seg[p:], fnt))
        else:
            final.append((seg, fnt))
    return final


def measure_runs(
    runs: Sequence[tuple],
    default_font: str = "Arial",
    font_size: float = 10.0,
    cjk_font: str = "Microsoft YaHei",
    greek_font: str = "Times New Roman",
    *,
    line_height_ratio: float = 1.25,
    use_gdi: bool = True,
) -> tuple[float, float]:
    """Measure multi-run (and optionally multi-line) styled text as `(width_pt, height_pt)`.

    Each item in `runs` may be:
      - `(text, face)`
      - `(text, face, font_name)`
      - `(text, face, font_name, run_size)`
    """
    if not runs:
        return (0.0, 0.0)

    line_widths: list[float] = [0.0]
    line_max_sizes: list[float] = [float(font_size)]
    any_text = False

    for item in runs:
        txt = str(item[0]) if len(item) >= 1 and item[0] is not None else ""
        if not txt:
            continue
        any_text = True
        face = int(item[1]) if len(item) >= 2 and item[1] is not None else 0
        explicit_font = item[2] if len(item) >= 3 and item[2] else None
        run_size = float(item[3]) if len(item) >= 4 and item[3] is not None else float(font_size)

        parts = txt.split("\n")
        for idx, part in enumerate(parts):
            if idx > 0:
                line_widths.append(0.0)
                line_max_sizes.append(run_size)
            elif run_size > line_max_sizes[-1]:
                line_max_sizes[-1] = run_size
            if not part:
                continue
            if explicit_font is not None:
                line_widths[-1] += measure_run_width(
                    part, font_name=str(explicit_font), font_size=run_size, face=face, use_gdi=use_gdi
                )
            else:
                for seg, seg_font in _split_script_segments(part, default_font, cjk_font, greek_font):
                    line_widths[-1] += measure_run_width(
                        seg, font_name=seg_font, font_size=run_size, face=face, use_gdi=use_gdi
                    )

    if not any_text:
        return (0.0, 0.0)

    max_w = max(line_widths)
    n_lines = len(line_widths)
    ref_fs = max(line_max_sizes) if line_max_sizes else float(font_size)
    total_h = (n_lines - 1) * ref_fs * line_height_ratio + 1.05 * ref_fs
    return (max_w, total_h)


def measure_text_block(
    text: str,
    font_size: float = 10.0,
    font_name: str = "Arial",
    face: int = 0,
    line_height_ratio: float = 1.25,
    *,
    cjk_font: str = "Microsoft YaHei",
    greek_font: str = "Times New Roman",
    use_gdi: bool = True,
) -> tuple[float, float]:
    """Measure a plain or multi-line text string as `(max_line_width_pt, total_height_pt)`."""
    if not text or font_size <= 0.0:
        return (0.0, 0.0)
    return measure_runs(
        [(text, face)],
        default_font=font_name,
        font_size=font_size,
        cjk_font=cjk_font,
        greek_font=greek_font,
        line_height_ratio=line_height_ratio,
        use_gdi=use_gdi,
    )


def text_bbox_from_baseline(
    px: float,
    py: float,
    width: float,
    font_size: float,
    justification: str = "Left",
    n_lines: int = 1,
    line_height_ratio: float = 1.25,
) -> tuple[float, float, float, float]:
    """Convert CDXML baseline-anchored `<t p="px py">` + width into `(left, top, right, bottom)`.

    In CDXML, `p.y` is the first line's baseline:
      - `top = py - 0.80 * font_size`
      - `bottom = py + (n_lines - 1) * font_size * line_height_ratio + 0.25 * font_size`
    """
    just = (justification or "Left").strip().lower()
    if just == "center":
        left = px - width * 0.5
        right = px + width * 0.5
    elif just == "right":
        left = px - width
        right = px
    else:
        left = px
        right = px + width
    lines = max(1, int(n_lines))
    top = py - 0.80 * font_size
    bottom = py + (lines - 1) * font_size * line_height_ratio + 0.25 * font_size
    return (left, top, right, bottom)
