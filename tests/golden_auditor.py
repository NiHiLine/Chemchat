"""Independent Objective Gate 6 Geometric & Chemical CDXML Auditor.

100% independent of `chemchat.cycle`, `chemchat.mechanism`, `chemchat.reactions`,
`chemchat.scope`, `chemchat.linter`, and `chemchat.style_apply`.

Imports ONLY stdlib (XML / math / re / dataclasses), `chemchat.geom.metrics`,
`chemchat.geom.primitives`, `chemchat.styles`, and `rdkit` (for MCS angle checks).
Never trusts stale XML `BoundingBox` on `<t>` elements: measures exact real-font
AABBs directly from `<t>` baseline coordinates, `Justification`, `<s>` runs, and
`<fonttable>` using `chemchat.geom.metrics`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Sequence
import xml.etree.ElementTree as ET

from chemchat.geom.metrics import (
    FACE_FORMULA,
    FACE_ITALIC,
    FACE_SUBSCRIPT,
    FACE_SUPERSCRIPT,
    measure_run_width,
    measure_runs,
    measure_text_block,
    text_bbox_from_baseline,
)
from chemchat.geom.primitives import BBox
from chemchat.styles import StylePreset, get_style, resolve_style

# ------------------------------------------------------------------ Constants

_CJK_CHAR_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_LATIN_OR_DIGIT_RE = re.compile(r"[A-Za-z0-9]")
_PURE_ASCII_MINUS_CHARGE_RE = re.compile(r"^(?:\d+-|-\d*)$")
_CJK_SANS_FONTS = frozenset({
    "microsoft yahei",
    "arial unicode ms",
    "simhei",
    "pingfang sc",
    "noto sans cjk sc",
    "noto sans sc",
    "source han sans",
    "source han sans cn",
    "source han sans sc",
    "heiti sc",
})
_SERIF_FONT_TOKENS = ("times", "georgia", "garamond", "cambria", "serif", "palatino")

_Z_TO_SYMBOL: tuple[str, ...] = (
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",
)


# ------------------------------------------------------------------ XML Helpers

def parse_cdxml_root(cdxml: str) -> ET.Element:
    """Parse CDXML text (stripping XML declaration and DOCTYPE) into root `<CDXML>` element."""
    idx = cdxml.find("<CDXML")
    body = cdxml[idx:] if idx >= 0 else cdxml
    return ET.fromstring(body)


def _parse_floats(raw: str | None, count: int) -> tuple[float, ...] | None:
    if not raw:
        return None
    parts = raw.split()
    if len(parts) < count:
        return None
    try:
        return tuple(float(parts[i]) for i in range(count))
    except ValueError:
        return None


def _font_table(root: ET.Element) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in root.findall("./fonttable/font"):
        fid = f.get("id")
        if fid:
            out[str(fid)] = str(f.get("name") or "").strip()
    return out


def _parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {child: parent for parent in root.iter() for child in parent}


def _has_ancestor_tag(el: ET.Element, pmap: dict[ET.Element, ET.Element], tags: tuple[str, ...]) -> bool:
    cur = pmap.get(el)
    while cur is not None:
        if cur.tag in tags:
            return True
        cur = pmap.get(cur)
    return False


def _elem_symbol(z: int) -> str:
    if 1 <= z <= len(_Z_TO_SYMBOL):
        return _Z_TO_SYMBOL[z - 1]
    return f"Z{z}"


def _is_cjk_font_name(name: str) -> bool:
    low = (name or "").strip().lower()
    return low in _CJK_SANS_FONTS or any(tok in low for tok in ("yahei", "simhei", "arial unicode", "pingfang", "noto sans cjk", "source han"))


def _is_serif_font_name(name: str) -> bool:
    low = (name or "").strip().lower()
    return any(tok in low for tok in _SERIF_FONT_TOKENS)


def measure_text_element_bbox(
    t: ET.Element,
    font_map: dict[str, str],
    default_font: str = "Arial",
    default_size: float = 10.0,
) -> BBox | None:
    """Independently compute real-font AABB of `<t>` from baseline `p` & `<s>` runs.

    NEVER trusts stale XML `BoundingBox` when `p` is available.
    """
    raw_txt = "".join(t.itertext())
    if not raw_txt.strip():
        return None

    tp = _parse_floats(t.get("p"), 2)
    if tp is None:
        bb = _parse_floats(t.get("BoundingBox"), 4)
        return BBox.from_coords(*bb) if bb is not None else None

    s_els = t.findall("s")
    max_fs = 0.0
    if s_els:
        run_specs: list[tuple] = []
        for s in s_els:
            stxt = s.text or ""
            if not stxt:
                continue
            try:
                sz = float(s.get("size") or default_size)
            except ValueError:
                sz = default_size
            try:
                face = int(s.get("face") or "0")
            except ValueError:
                face = 0
            max_fs = max(max_fs, sz)
            fid = s.get("font")
            fname = font_map.get(fid) if fid else None
            run_specs.append((stxt, face, fname or None, sz))
        font_sz = max_fs if max_fs > 0.0 else default_size
        w, _ = measure_runs(run_specs, default_font=default_font, font_size=font_sz)
    else:
        font_sz = default_size
        w, _ = measure_text_block(raw_txt, font_size=font_sz, font_name=default_font)

    w = max(2.0, w)
    n_lines = max(1, raw_txt.count("\n") + 1)
    just = (t.get("Justification") or "Left").strip()
    l, top, r, bot = text_bbox_from_baseline(
        tp[0], tp[1], w, font_sz, justification=just, n_lines=n_lines
    )
    return BBox(l, top, r, bot)


# ------------------------------------------------------------------ Report Types

@dataclass(frozen=True)
class TextOverlapFinding:
    id1: str
    id2: str
    text1: str
    text2: str
    area_pt2: float
    ox_pt: float
    oy_pt: float
    bbox1: BBox
    bbox2: BBox


@dataclass(frozen=True)
class PairwiseTextOverlapReport:
    passed: bool
    total_texts: int
    min_area_pt2: float
    max_overlap_area_pt2: float
    overlaps: list[TextOverlapFinding] = field(default_factory=list)


@dataclass(frozen=True)
class RootStyleAttrsReport:
    passed: bool
    preset_id: str
    mismatches: list[str] = field(default_factory=list)
    observed: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CjkFontHygieneReport:
    passed: bool
    has_cjk: bool
    cjk_fonts_declared: list[tuple[str, str]] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ChemicalNotationReport:
    passed: bool
    violations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SchemeHygieneReport:
    passed: bool
    scheme_count: int
    step_count: int
    reaction_arrow_count: int
    violations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PageBoundsReport:
    passed: bool
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    content_width: float
    content_height: float
    width_pages: int | None
    violations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class McsOrientationReport:
    passed: bool
    delta_deg: float
    mcs_atoms: int
    rmsd_pt: float
    threshold_deg: float


@dataclass(frozen=True)
class QuatCarbonFinding:
    fragment_id: str
    node_id: str
    min_angle_deg: float
    all_angles_deg: tuple[float, ...]


@dataclass(frozen=True)
class QuatCarbonReport:
    passed: bool
    quaternary_carbons_checked: int
    min_observed_angle_deg: float | None
    threshold_deg: float
    violations: list[QuatCarbonFinding] = field(default_factory=list)


@dataclass(frozen=True)
class VisibleBondFinding:
    fragment_id: str
    bond_id: str
    label_a: str
    label_b: str
    raw_dist_pt: float
    visible_len_pt: float


@dataclass(frozen=True)
class VisibleBondReport:
    passed: bool
    labeled_bonds_checked: int
    min_visible_pt: float | None
    threshold_pt: float
    bonds: list[VisibleBondFinding] = field(default_factory=list)
    violations: list[VisibleBondFinding] = field(default_factory=list)


@dataclass(frozen=True)
class StraightArrowFinding:
    arrow_id: str
    angle_deg: float
    axis_deviation_deg: float
    length_pt: float


@dataclass(frozen=True)
class StraightArrowTiltReport:
    passed: bool
    max_tilt_deg: float
    threshold_deg: float
    arrows: list[StraightArrowFinding] = field(default_factory=list)
    violations: list[StraightArrowFinding] = field(default_factory=list)


@dataclass(frozen=True)
class RadicalDedupFinding:
    text_id: str
    host_id: str
    host_kind: str
    distance_pt: float


@dataclass(frozen=True)
class RadicalDedupReport:
    passed: bool
    native_radicals: int
    electron_graphics: int
    standalone_dots: int
    violations: list[RadicalDedupFinding] = field(default_factory=list)


@dataclass(frozen=True)
class BracketSymmetryFinding:
    bracket_id: str
    left_arrow_id: str
    right_arrow_id: str
    gap_left_pt: float
    gap_right_pt: float
    ratio: float


@dataclass(frozen=True)
class BracketSymmetryReport:
    passed: bool
    max_ratio: float | None
    threshold_ratio: float
    brackets: list[BracketSymmetryFinding] = field(default_factory=list)
    violations: list[BracketSymmetryFinding] = field(default_factory=list)


# ------------------------------------------------------------------ 1. Pairwise Text Overlaps

def audit_pairwise_text_overlaps(
    cdxml: str,
    min_area_pt2: float = 0.5,
) -> PairwiseTextOverlapReport:
    """Find every colliding pair of standalone `<t>` elements using real-font AABBs."""
    root = parse_cdxml_root(cdxml)
    fmap = _font_table(root)
    pmap = _parent_map(root)
    default_font = fmap.get(str(root.get("CaptionFont") or "3"), "Arial") or "Arial"
    try:
        default_size = float(root.get("CaptionSize") or 10.0)
    except ValueError:
        default_size = 10.0

    items: list[tuple[str, str, BBox]] = []
    for t in root.iter("t"):
        if _has_ancestor_tag(t, pmap, ("n", "objecttag")):
            continue
        raw = "".join(t.itertext()).strip()
        if not raw:
            continue
        bb = measure_text_element_bbox(t, fmap, default_font=default_font, default_size=default_size)
        if bb is not None:
            items.append((t.get("id") or "?", raw, bb))

    overlaps: list[TextOverlapFinding] = []
    max_area = 0.0
    for i in range(len(items)):
        id1, txt1, b1 = items[i]
        for j in range(i + 1, len(items)):
            id2, txt2, b2 = items[j]
            ox = min(b1.right, b2.right) - max(b1.left, b2.left)
            oy = min(b1.bottom, b2.bottom) - max(b1.top, b2.top)
            if ox > 0.0 and oy > 0.0:
                area = ox * oy
                if area > max_area:
                    max_area = area
                if area > min_area_pt2:
                    overlaps.append(
                        TextOverlapFinding(
                            id1=id1,
                            id2=id2,
                            text1=txt1,
                            text2=txt2,
                            area_pt2=round(area, 4),
                            ox_pt=round(ox, 4),
                            oy_pt=round(oy, 4),
                            bbox1=b1,
                            bbox2=b2,
                        )
                    )

    return PairwiseTextOverlapReport(
        passed=(len(overlaps) == 0),
        total_texts=len(items),
        min_area_pt2=min_area_pt2,
        max_overlap_area_pt2=round(max_area, 4),
        overlaps=overlaps,
    )


# ------------------------------------------------------------------ 2. Root Style Attrs

def audit_root_style_attrs(
    cdxml: str,
    preset_id: str | StylePreset,
    tol: float = 1e-3,
) -> RootStyleAttrsReport:
    """Validate `<CDXML>` root geometry/font attributes against `StylePreset` truth."""
    preset = preset_id if isinstance(preset_id, StylePreset) else (resolve_style(preset_id) or get_style(preset_id))
    root = parse_cdxml_root(cdxml)
    fmap = _font_table(root)

    numeric_expected: list[tuple[str, float]] = [
        ("BondLength", preset.bond_length),
        ("LineWidth", preset.line_width),
        ("BoldWidth", preset.bold_width),
        ("BondSpacing", preset.bond_spacing),
        ("HashSpacing", preset.hash_spacing),
        ("MarginWidth", preset.margin_width),
        ("ChainAngle", preset.chain_angle),
        ("LabelSize", preset.label_size),
        ("CaptionSize", preset.caption_size),
    ]

    mismatches: list[str] = []
    observed: dict[str, Any] = {}

    for attr, exp in numeric_expected:
        raw = root.get(attr)
        if raw is None:
            mismatches.append(f"Missing root attribute {attr} (expected {exp:g})")
            observed[attr] = None
            continue
        try:
            got = float(raw)
        except ValueError:
            mismatches.append(f"Non-numeric root attribute {attr}={raw!r} (expected {exp:g})")
            observed[attr] = raw
            continue
        observed[attr] = got
        if abs(got - exp) > tol:
            mismatches.append(f"Root {attr}={got:g} != expected {exp:g} (tol={tol})")

    for attr, exp_font in (("LabelFont", preset.label_font), ("CaptionFont", preset.caption_font)):
        fid = root.get(attr)
        if fid is None:
            mismatches.append(f"Missing root attribute {attr} (expected font {exp_font!r})")
            observed[attr] = None
            continue
        resolved_name = fmap.get(str(fid), "")
        observed[attr] = (fid, resolved_name)
        if not resolved_name:
            mismatches.append(f"Root {attr}={fid!r} not declared in <fonttable>")
        elif resolved_name.strip().lower() != exp_font.strip().lower():
            mismatches.append(f"Root {attr}={fid!r} resolved to {resolved_name!r} != expected {exp_font!r}")

    return RootStyleAttrsReport(
        passed=(len(mismatches) == 0),
        preset_id=preset.id,
        mismatches=mismatches,
        observed=observed,
    )


# ------------------------------------------------------------------ 3. CJK Font Hygiene

def audit_cjk_font_hygiene(cdxml: str) -> CjkFontHygieneReport:
    """Verify CJK sans-serif font declaration and strict character-level script run splitting."""
    root = parse_cdxml_root(cdxml)
    fmap = _font_table(root)
    pmap = _parent_map(root)

    cjk_font_ids = {fid for fid, fname in fmap.items() if _is_cjk_font_name(fname)}
    cjk_fonts_declared = [(fid, fmap[fid]) for fid in sorted(cjk_font_ids)]

    has_cjk = False
    violations: list[str] = []

    for t in root.iter("t"):
        if _has_ancestor_tag(t, pmap, ("objecttag",)):
            continue
        full_txt = "".join(t.itertext())
        if _CJK_CHAR_RE.search(full_txt):
            has_cjk = True
        tid = t.get("id") or "?"
        s_els = t.findall("s")
        if not s_els:
            if _CJK_CHAR_RE.search(full_txt):
                violations.append(f"<t id={tid}> contains bare CJK text without <s> font run: {full_txt!r}")
            continue
        for s in s_els:
            txt = s.text or ""
            if not txt:
                continue
            has_cjk_s = bool(_CJK_CHAR_RE.search(txt))
            has_lat_s = bool(_LATIN_OR_DIGIT_RE.search(txt))
            fid = str(s.get("font") or "")
            if has_cjk_s and has_lat_s:
                violations.append(f"<t id={tid}> mixes CJK and Latin/digits in one <s> run: {txt!r}")
            elif has_cjk_s:
                if fid not in cjk_font_ids:
                    violations.append(
                        f"<t id={tid}> CJK run {txt!r} uses non-CJK font={fid!r} ({fmap.get(fid, 'UNKNOWN')!r})"
                    )
            elif has_lat_s:
                if fid in cjk_font_ids:
                    violations.append(
                        f"<t id={tid}> Latin/digit run {txt!r} wrongly assigned to CJK font={fid!r} ({fmap.get(fid)!r})"
                    )

    if has_cjk and not cjk_font_ids:
        violations.insert(0, "Document contains CJK characters but <fonttable> declares no sans-serif CJK font")

    return CjkFontHygieneReport(
        passed=(len(violations) == 0),
        has_cjk=has_cjk,
        cjk_fonts_declared=cjk_fonts_declared,
        violations=violations,
    )


# ------------------------------------------------------------------ 4. Chemical Notation

def audit_chemical_notation(cdxml: str) -> ChemicalNotationReport:
    """Detect inverted SN₁/SN₂, fragmented/non-italic-serif hν, and ASCII '-' charge superscripts."""
    root = parse_cdxml_root(cdxml)
    fmap = _font_table(root)
    pmap = _parent_map(root)
    default_fid = str(root.get("CaptionFont") or "3")
    violations: list[str] = []

    for t in root.iter("t"):
        if _has_ancestor_tag(t, pmap, ("objecttag",)):
            continue
        tid = t.get("id") or "?"
        in_node = _has_ancestor_tag(t, pmap, ("n",))
        s_els = t.findall("s")
        runs: list[tuple[str, int, str]] = []
        for s in s_els:
            txt = s.text or ""
            if not txt:
                continue
            try:
                face = int(s.get("face") or "0")
            except ValueError:
                face = 0
            fid = str(s.get("font") or default_fid)
            runs.append((txt, face, fid))

        full_txt = "".join(r[0] for r in runs) if runs else "".join(t.itertext())

        # 1. Direct Unicode inverted SN₁ / SN₂
        if "SN\u2081" in full_txt or "SN\u2082" in full_txt:
            violations.append(f"<t id={tid}> contains Unicode inverted SN₁/SN₂: {full_txt!r}")

        for idx, (txt, face, fid) in enumerate(runs):
            sub_bits = face & FACE_FORMULA

            # 1b. Inverted SN + subscript(1|2)
            if sub_bits == FACE_SUBSCRIPT and txt.strip() in ("1", "2"):
                prev_txt = runs[idx - 1][0] if idx > 0 else ""
                prev_sub = (runs[idx - 1][1] & FACE_FORMULA) if idx > 0 else 0
                if prev_sub == 0 and re.search(r"(?<![A-Za-z])SN$", prev_txt):
                    violations.append(
                        f"<t id={tid}> inverted SN subscript: {prev_txt!r} followed by subscript {txt!r}"
                    )

            # 2a. Single-run hν must be italic serif
            if re.search(r"(?<![A-Za-z0-9])h\u03bd(?![A-Za-z0-9])", txt):
                fname = fmap.get(fid, "")
                if not _is_serif_font_name(fname):
                    violations.append(
                        f"<t id={tid}> 'hν' uses non-serif font {fname!r} (id={fid!r}); expected Times New Roman"
                    )
                if (face & FACE_ITALIC) == 0:
                    violations.append(f"<t id={tid}> 'hν' is not italic (face={face})")

            # 2b. Split h + ν across adjacent runs must share unified italic serif font
            if idx + 1 < len(runs):
                nxt_txt, nxt_face, nxt_fid = runs[idx + 1]
                if (
                    re.search(r"(?<![A-Za-z0-9])h$", txt)
                    and re.match(r"^\u03bd(?![A-Za-z0-9])", nxt_txt)
                ):
                    fname1 = fmap.get(fid, "")
                    fname2 = fmap.get(nxt_fid, "")
                    if fid != nxt_fid or not _is_serif_font_name(fname1) or not _is_serif_font_name(fname2):
                        violations.append(
                            f"<t id={tid}> split 'h'+'ν' font mismatch: h={fname1!r}({fid}), ν={fname2!r}({nxt_fid})"
                        )
                    if (face & FACE_ITALIC) == 0 or (nxt_face & FACE_ITALIC) == 0:
                        violations.append(
                            f"<t id={tid}> split 'h'+'ν' missing italic (faces={face}, {nxt_face})"
                        )

            # 3. ASCII '-' in pure charge superscripts on standalone <t>
            if not in_node and sub_bits == FACE_SUPERSCRIPT:
                stripped = txt.strip()
                if stripped and _PURE_ASCII_MINUS_CHARGE_RE.match(stripped):
                    violations.append(
                        f"<t id={tid}> pure charge superscript uses ASCII hyphen {txt!r} instead of Unicode minus '−'"
                    )

    return ChemicalNotationReport(
        passed=(len(violations) == 0),
        violations=violations,
    )


# ------------------------------------------------------------------ 5. Scheme Hygiene

def _is_curved_or_fishhook_arrow(ar: ET.Element) -> bool:
    """ChemDraw 23.1.1 writes `Center3D` onto straight arrows on save; only treat non-zero `AngularSize` as curved."""
    raw_ang = ar.get("AngularSize")
    if raw_ang is not None:
        try:
            if abs(float(raw_ang)) > 1e-3:
                return True
        except ValueError:
            return True
    return False


def _is_reaction_arrow(ar: ET.Element) -> bool:
    if _is_curved_or_fishhook_arrow(ar):
        return False
    if (ar.get("LineType") or "").strip() == "Dashed" and not ar.get("ArrowheadHead") and not ar.get("ArrowheadTail"):
        return False
    return bool(ar.get("ArrowheadHead") or ar.get("ArrowheadTail") or ar.get("ArrowheadType"))


def audit_scheme_hygiene(cdxml: str) -> SchemeHygieneReport:
    """Verify zero `<group>` self-referencing `<scheme>` explosions and zero curved/fishhook arrows in `<scheme>`."""
    root = parse_cdxml_root(cdxml)
    pmap = _parent_map(root)

    all_arrows = list(root.iter("arrow"))
    arrow_by_id = {ar.get("id"): ar for ar in all_arrows if ar.get("id")}
    curved_ids = {aid for aid, ar in arrow_by_id.items() if _is_curved_or_fishhook_arrow(ar)}
    reaction_arrow_count = sum(1 for ar in all_arrows if _is_reaction_arrow(ar))

    groups_by_id = {g.get("id"): g for g in root.iter("group") if g.get("id")}
    schemes = list(root.iter("scheme"))
    steps = list(root.iter("step"))
    violations: list[str] = []

    if schemes and len(steps) > max(1, reaction_arrow_count):
        violations.append(
            f"<scheme> step explosion: {len(steps)} <step> elements > max(1, {reaction_arrow_count} reaction arrows)"
        )

    for sc in schemes:
        sc_id = sc.get("id") or "?"
        # Ancestor <group> IDs of this <scheme>
        anc_group_ids: set[str] = set()
        cur = pmap.get(sc)
        while cur is not None:
            if cur.tag == "group" and cur.get("id"):
                anc_group_ids.add(cur.get("id") or "")
            cur = pmap.get(cur)

        for st in sc.findall("step"):
            st_id = st.get("id") or "?"
            reactants = set((st.get("ReactionStepReactants") or "").split())
            products = set((st.get("ReactionStepProducts") or "").split())
            step_arrows = set((st.get("ReactionStepArrows") or "").split())
            above = set((st.get("ReactionStepObjectsAboveArrow") or "").split())
            below = set((st.get("ReactionStepObjectsBelowArrow") or "").split())
            all_refs = reactants | products | step_arrows | above | below

            # Self-reference: same ID in both reactants and products
            both = reactants & products
            if both:
                violations.append(
                    f"<scheme id={sc_id}><step id={st_id}> self-references {sorted(both)} as both reactant and product"
                )

            # Enclosing group referenced inside its own scheme step
            anc_hits = all_refs & anc_group_ids
            if anc_hits:
                violations.append(
                    f"<scheme id={sc_id}><step id={st_id}> references enclosing <group> {sorted(anc_hits)}"
                )

            # Any curved/fishhook arrow directly referenced in step
            curved_hits = all_refs & curved_ids
            if curved_hits:
                violations.append(
                    f"<scheme id={sc_id}><step id={st_id}> references curved/fishhook arrow(s) {sorted(curved_hits)}"
                )

            # Any referenced <group> containing curved/fishhook arrows
            for gid in (reactants | products):
                grp = groups_by_id.get(gid)
                if grp is not None and any(_is_curved_or_fishhook_arrow(a) for a in grp.iter("arrow")):
                    violations.append(
                        f"<scheme id={sc_id}><step id={st_id}> references <group id={gid}> containing curved/fishhook arrows"
                    )

    return SchemeHygieneReport(
        passed=(len(violations) == 0),
        scheme_count=len(schemes),
        step_count=len(steps),
        reaction_arrow_count=reaction_arrow_count,
        violations=violations,
    )


# ------------------------------------------------------------------ 6. Page & Bounds

def audit_page_and_bounds(
    cdxml: str,
    max_width_pt: float = 504.0,
    min_left_pt: float = 36.0,
) -> PageBoundsReport:
    """Verify real content bounds (`min_x >= min_left_pt`, `width <= max_width_pt`) and `WidthPages='1'`."""
    root = parse_cdxml_root(cdxml)
    fmap = _font_table(root)
    pmap = _parent_map(root)
    default_font = fmap.get(str(root.get("CaptionFont") or "3"), "Arial") or "Arial"
    try:
        default_size = float(root.get("CaptionSize") or 10.0)
    except ValueError:
        default_size = 10.0

    boxes: list[BBox] = []

    for n in root.iter("n"):
        if _has_ancestor_tag(n, pmap, ("n", "objecttag")):
            continue
        p = _parse_floats(n.get("p"), 2)
        if p is not None:
            boxes.append(BBox(p[0], p[1], p[0], p[1]))

    for ar in root.iter("arrow"):
        pts: list[tuple[float, float]] = []
        for attr in ("Head3D", "Tail3D"):
            v = _parse_floats(ar.get(attr), 2)
            if v is not None:
                pts.append((v[0], v[1]))
        bb = _parse_floats(ar.get("BoundingBox"), 4)
        if bb is not None:
            boxes.append(BBox.from_coords(*bb))
        elif pts:
            boxes.append(BBox.from_points(pts))

    for gr in root.iter("graphic"):
        bb = _parse_floats(gr.get("BoundingBox"), 4)
        if bb is not None:
            boxes.append(BBox.from_coords(*bb))

    for t in root.iter("t"):
        if _has_ancestor_tag(t, pmap, ("n", "objecttag")):
            continue
        tb = measure_text_element_bbox(t, fmap, default_font=default_font, default_size=default_size)
        if tb is not None:
            boxes.append(tb)

    page = root.find("page")
    width_pages: int | None = None
    if page is not None and page.get("WidthPages") is not None:
        try:
            width_pages = int(page.get("WidthPages") or "0")
        except ValueError:
            width_pages = None

    if not boxes:
        return PageBoundsReport(
            passed=False,
            min_x=0.0,
            max_x=0.0,
            min_y=0.0,
            max_y=0.0,
            content_width=0.0,
            content_height=0.0,
            width_pages=width_pages,
            violations=["Document has no measurable drawable content"],
        )

    union = boxes[0]
    for b in boxes[1:]:
        union = union.union(b)

    violations: list[str] = []
    if union.left < min_left_pt - 0.5:
        violations.append(f"min_x={union.left:.2f} pt < min_left_pt={min_left_pt:.2f} pt")
    if union.width > max_width_pt + 0.5:
        violations.append(f"content_width={union.width:.2f} pt > max_width_pt={max_width_pt:.2f} pt")
    if union.width <= 504.0 + 0.5 and width_pages is not None and width_pages != 1:
        violations.append(
            f"WidthPages={width_pages} != 1 even though content_width={union.width:.2f} pt <= 504.0 pt"
        )

    return PageBoundsReport(
        passed=(len(violations) == 0),
        min_x=round(union.left, 2),
        max_x=round(union.right, 2),
        min_y=round(union.top, 2),
        max_y=round(union.bottom, 2),
        content_width=round(union.width, 2),
        content_height=round(union.height, 2),
        width_pages=width_pages,
        violations=violations,
    )


# ------------------------------------------------------------------ 7. MCS Orientation Delta

def _fragment_to_rdmol_and_coords(frag_el: ET.Element):
    from rdkit import Chem

    rw = Chem.RWMol()
    id_to_idx: dict[str, int] = {}
    coords: list[tuple[float, float]] = []

    for n in frag_el.findall("n"):
        nid = n.get("id")
        p = _parse_floats(n.get("p"), 2)
        if not nid or p is None:
            continue
        ntype = (n.get("NodeType") or "").strip()
        if ntype in ("GenericNickname", "ExternalConnectionPoint", "Unspecified"):
            z = 0
        else:
            try:
                z = int(n.get("Element") or "6")
            except ValueError:
                z = 6
        atom = Chem.Atom(max(0, z))
        if n.get("Charge"):
            try:
                atom.SetFormalCharge(int(n.get("Charge") or "0"))
            except ValueError:
                pass
        idx = rw.AddAtom(atom)
        id_to_idx[nid] = idx
        coords.append((p[0], p[1]))

    btype_map = {
        "1": Chem.BondType.SINGLE,
        "2": Chem.BondType.DOUBLE,
        "3": Chem.BondType.TRIPLE,
        "1.5": Chem.BondType.AROMATIC,
    }
    for b in frag_el.findall("b"):
        if (b.get("Display") or "").strip() == "Dash":
            continue
        ia = id_to_idx.get(b.get("B") or "")
        ib = id_to_idx.get(b.get("E") or "")
        if ia is None or ib is None or ia == ib:
            continue
        if rw.GetBondBetweenAtoms(ia, ib) is None:
            bt = btype_map.get((b.get("Order") or "1").strip(), Chem.BondType.SINGLE)
            rw.AddBond(ia, ib, bt)

    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        try:
            Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            pass
    return mol, coords


def audit_mcs_orientation_delta(
    frag_a_el: ET.Element,
    frag_b_el: ET.Element,
    max_delta_deg: float = 2.0,
) -> McsOrientationReport:
    """Compute exact 2D MCS orientation delta (degrees) between two `<fragment>` elements."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS

    mol_a, coords_a = _fragment_to_rdmol_and_coords(frag_a_el)
    mol_b, coords_b = _fragment_to_rdmol_and_coords(frag_b_el)

    res = rdFMCS.FindMCS(
        [mol_a, mol_b],
        timeout=2,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrder,
    )
    if res.numAtoms < 2 or not res.smartsString:
        return McsOrientationReport(
            passed=False,
            delta_deg=180.0,
            mcs_atoms=int(res.numAtoms),
            rmsd_pt=float("inf"),
            threshold_deg=max_delta_deg,
        )

    query = Chem.MolFromSmarts(res.smartsString)
    ma = mol_a.GetSubstructMatch(query)
    matches_b = mol_b.GetSubstructMatches(query, uniquify=False)
    if not ma or not matches_b:
        return McsOrientationReport(
            passed=False,
            delta_deg=180.0,
            mcs_atoms=int(res.numAtoms),
            rmsd_pt=float("inf"),
            threshold_deg=max_delta_deg,
        )

    pts_a = [coords_a[i] for i in ma]
    cax = sum(p[0] for p in pts_a) / len(pts_a)
    cay = sum(p[1] for p in pts_a) / len(pts_a)
    va = [(p[0] - cax, p[1] - cay) for p in pts_a]

    best_key: tuple[float, float] | None = None
    best_delta = 180.0
    best_rmsd = float("inf")

    for mb in matches_b:
        pts_b = [coords_b[i] for i in mb]
        cbx = sum(p[0] for p in pts_b) / len(pts_b)
        cby = sum(p[1] for p in pts_b) / len(pts_b)
        vb = [(p[0] - cbx, p[1] - cby) for p in pts_b]

        # Optimal 2D proper rotation angle aligning va -> vb
        num = sum(ax * by - ay * bx for (ax, ay), (bx, by) in zip(va, vb))
        den = sum(ax * bx + ay * by for (ax, ay), (bx, by) in zip(va, vb))
        theta = math.atan2(num, den)
        ca, sa = math.cos(theta), math.sin(theta)

        sq_err = 0.0
        for (ax, ay), (bx, by) in zip(va, vb):
            rx = ax * ca - ay * sa
            ry = ax * sa + ay * ca
            sq_err += (rx - bx) ** 2 + (ry - by) ** 2
        rmsd = math.sqrt(sq_err / len(va))
        delta_deg = abs(math.degrees(theta))
        key = (round(rmsd, 2), delta_deg)
        if best_key is None or key < best_key:
            best_key = key
            best_delta = delta_deg
            best_rmsd = rmsd

    return McsOrientationReport(
        passed=(best_delta <= max_delta_deg),
        delta_deg=round(best_delta, 3),
        mcs_atoms=int(res.numAtoms),
        rmsd_pt=round(best_rmsd, 4),
        threshold_deg=max_delta_deg,
    )


# ------------------------------------------------------------------ 8. Quaternary Carbon Angle

def _edge_in_cycle(adj: dict[str, set[str]], u: str, v: str) -> bool:
    seen = {u}
    stack = [u]
    while stack:
        cur = stack.pop()
        for nb in adj.get(cur, ()):
            if (cur == u and nb == v) or (cur == v and nb == u):
                continue
            if nb == v:
                return True
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return False


def audit_quaternary_carbon_min_angle(
    cdxml: str,
    min_angle_deg: float = 85.0,
) -> QuatCarbonReport:
    """Check minimum inter-bond angle on every acyclic degree-4 carbon (`>= 85.0°`)."""
    root = parse_cdxml_root(cdxml)
    checked = 0
    min_obs: float | None = None
    violations: list[QuatCarbonFinding] = []

    for frag in root.iter("fragment"):
        fid = frag.get("id") or "?"
        pos: dict[str, tuple[float, float]] = {}
        elem: dict[str, int] = {}
        for n in frag.findall("n"):
            nid = n.get("id")
            p = _parse_floats(n.get("p"), 2)
            if not nid or p is None:
                continue
            pos[nid] = (p[0], p[1])
            try:
                elem[nid] = int(n.get("Element") or "6")
            except ValueError:
                elem[nid] = 6

        adj: dict[str, set[str]] = {nid: set() for nid in pos}
        for b in frag.findall("b"):
            if (b.get("Display") or "").strip() == "Dash":
                continue
            a_id = b.get("B") or ""
            b_id = b.get("E") or ""
            if a_id in adj and b_id in adj and a_id != b_id:
                adj[a_id].add(b_id)
                adj[b_id].add(a_id)

        for nid, nbrs in adj.items():
            if elem.get(nid, 6) != 6 or len(nbrs) != 4:
                continue
            # Acyclic check: none of the 4 incident edges may belong to a ring
            if any(_edge_in_cycle(adj, nid, nb) for nb in nbrs):
                continue
            checked += 1
            x0, y0 = pos[nid]
            angs = sorted(
                math.atan2(pos[nb][1] - y0, pos[nb][0] - x0) % (2.0 * math.pi)
                for nb in nbrs
            )
            gaps = [
                math.degrees((angs[(k + 1) % 4] - angs[k]) % (2.0 * math.pi))
                for k in range(4)
            ]
            local_min = min(gaps)
            if min_obs is None or local_min < min_obs:
                min_obs = local_min
            if local_min < min_angle_deg:
                violations.append(
                    QuatCarbonFinding(
                        fragment_id=fid,
                        node_id=nid,
                        min_angle_deg=round(local_min, 2),
                        all_angles_deg=tuple(round(g, 2) for g in gaps),
                    )
                )

    return QuatCarbonReport(
        passed=(len(violations) == 0),
        quaternary_carbons_checked=checked,
        min_observed_angle_deg=round(min_obs, 2) if min_obs is not None else None,
        threshold_deg=min_angle_deg,
        violations=violations,
    )


# ------------------------------------------------------------------ 9. Visible Bond Lengths

def _node_label_info(
    n: ET.Element,
    fmap: dict[str, str],
    label_font: str,
    label_size: float,
) -> tuple[str, float, float] | None:
    """Return `(label_text, width_pt, height_pt)` if atom `<n>` renders a visible label, else None."""
    t = n.find("t")
    if t is not None:
        raw = "".join(t.itertext()).strip()
        if raw:
            s_els = t.findall("s")
            if s_els:
                run_specs = []
                max_sz = 0.0
                for s in s_els:
                    stxt = s.text or ""
                    if not stxt:
                        continue
                    try:
                        sz = float(s.get("size") or label_size)
                    except ValueError:
                        sz = label_size
                    try:
                        face = int(s.get("face") or "96")
                    except ValueError:
                        face = FACE_FORMULA
                    max_sz = max(max_sz, sz)
                    fname = fmap.get(str(s.get("font") or ""))
                    run_specs.append((stxt, face, fname or None, sz))
                eff_sz = max_sz if max_sz > 0.0 else label_size
                w, h = measure_runs(run_specs, default_font=label_font, font_size=eff_sz)
            else:
                w, h = measure_text_block(raw, font_size=label_size, font_name=label_font, face=FACE_FORMULA)
            return raw, w, h

    # Native ChemDraw label inference (when no child <t> is present)
    try:
        z = int(n.get("Element") or "6")
    except ValueError:
        z = 6
    num_h_raw = n.get("NumHydrogens")
    if z == 6 and num_h_raw is None:
        return None
    sym = _elem_symbol(z)
    h_cnt = 0
    if num_h_raw is not None:
        try:
            h_cnt = max(0, int(num_h_raw))
        except ValueError:
            h_cnt = 0
    if z == 6 and h_cnt == 0:
        return None
    if h_cnt == 0:
        txt = sym
    elif h_cnt == 1:
        txt = f"{sym}H"
    else:
        txt = f"{sym}H{h_cnt}"
    w = measure_run_width(txt, font_name=label_font, font_size=label_size, face=FACE_FORMULA)
    h = 1.05 * label_size
    return txt, w, h


def _half_extent_along_bond(w: float, h: float, ux: float, uy: float) -> float:
    """Half-extent of a label box along bond unit vector (equals w/2 on horizontal bonds)."""
    ax = abs(ux)
    ay = abs(uy)
    candidates: list[float] = []
    if ax > 1e-6:
        candidates.append((0.5 * w) / ax)
    if ay > 1e-6:
        candidates.append((0.5 * h) / ay)
    return min(candidates) if candidates else 0.5 * w


def audit_visible_bond_lengths(
    cdxml: str,
    min_visible_pt: float | None = None,
) -> VisibleBondReport:
    """Compute visible bond length `(dist - half_w1 - half_w2 - 2*MarginWidth)` between labeled atoms."""
    root = parse_cdxml_root(cdxml)
    fmap = _font_table(root)
    try:
        margin_w = float(root.get("MarginWidth") or 1.6)
    except ValueError:
        margin_w = 1.6
    try:
        bond_len = float(root.get("BondLength") or 14.4)
    except ValueError:
        bond_len = 14.4
    try:
        label_size = float(root.get("LabelSize") or 10.0)
    except ValueError:
        label_size = 10.0
    label_font = fmap.get(str(root.get("LabelFont") or "3"), "Arial") or "Arial"
    threshold = float(min_visible_pt) if min_visible_pt is not None else round(0.70 * bond_len, 2)

    bonds_out: list[VisibleBondFinding] = []
    violations: list[VisibleBondFinding] = []
    min_obs: float | None = None

    for frag in root.iter("fragment"):
        fid = frag.get("id") or "?"
        pos: dict[str, tuple[float, float]] = {}
        lbls: dict[str, tuple[str, float, float]] = {}
        for n in frag.findall("n"):
            nid = n.get("id")
            p = _parse_floats(n.get("p"), 2)
            if not nid or p is None:
                continue
            pos[nid] = (p[0], p[1])
            info = _node_label_info(n, fmap, label_font, label_size)
            if info is not None:
                lbls[nid] = info

        for b in frag.findall("b"):
            if (b.get("Display") or "").strip() == "Dash":
                continue
            a_id = b.get("B") or ""
            b_id = b.get("E") or ""
            if a_id not in lbls or b_id not in lbls:
                continue
            pa, pb = pos[a_id], pos[b_id]
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                continue
            ux, uy = dx / dist, dy / dist
            la, wa, ha = lbls[a_id]
            lb, wb, hb = lbls[b_id]
            half_a = _half_extent_along_bond(wa, ha, ux, uy)
            half_b = _half_extent_along_bond(wb, hb, ux, uy)
            vis = dist - half_a - half_b - 2.0 * margin_w
            finding = VisibleBondFinding(
                fragment_id=fid,
                bond_id=b.get("id") or "?",
                label_a=la,
                label_b=lb,
                raw_dist_pt=round(dist, 2),
                visible_len_pt=round(vis, 2),
            )
            bonds_out.append(finding)
            if min_obs is None or vis < min_obs:
                min_obs = vis
            if vis < threshold:
                violations.append(finding)

    return VisibleBondReport(
        passed=(len(violations) == 0),
        labeled_bonds_checked=len(bonds_out),
        min_visible_pt=round(min_obs, 2) if min_obs is not None else None,
        threshold_pt=threshold,
        bonds=bonds_out,
        violations=violations,
    )


# ------------------------------------------------------------------ 10. Straight Arrow Tilt

def audit_straight_arrow_tilt(
    cdxml: str,
    arrow_ids: Sequence[str] | None = None,
    max_tilt_deg: float = 0.5,
) -> StraightArrowTiltReport:
    """Measure deviation from `0°` or `90°` for straight reaction/bridge/entry arrows."""
    root = parse_cdxml_root(cdxml)
    wanted = {str(a) for a in arrow_ids} if arrow_ids is not None else None

    arrows: list[StraightArrowFinding] = []
    violations: list[StraightArrowFinding] = []
    worst = 0.0

    for ar in root.iter("arrow"):
        aid = str(ar.get("id") or "?")
        if wanted is not None and aid not in wanted:
            continue
        if wanted is None and not _is_reaction_arrow(ar):
            continue
        tail = _parse_floats(ar.get("Tail3D"), 2)
        head = _parse_floats(ar.get("Head3D"), 2)
        if tail is None or head is None:
            continue
        dx = head[0] - tail[0]
        dy = head[1] - tail[1]
        length = math.hypot(dx, dy)
        if length < 1e-4:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        mod180 = ang % 180.0
        dev_h = min(mod180, 180.0 - mod180)
        dev_v = abs(mod180 - 90.0)
        dev = min(dev_h, dev_v)
        if dev > worst:
            worst = dev
        finding = StraightArrowFinding(
            arrow_id=aid,
            angle_deg=round(ang, 3),
            axis_deviation_deg=round(dev, 3),
            length_pt=round(length, 2),
        )
        arrows.append(finding)
        if dev > max_tilt_deg:
            violations.append(finding)

    return StraightArrowTiltReport(
        passed=(len(violations) == 0),
        max_tilt_deg=round(worst, 3),
        threshold_deg=max_tilt_deg,
        arrows=arrows,
        violations=violations,
    )


# ------------------------------------------------------------------ 11. Radical Dedup

def audit_radical_dedup(
    cdxml: str,
    radius_pt: float = 15.0,
) -> RadicalDedupReport:
    """Detect duplicate standalone `<t>•</t>` within `15 pt` of `<n Radical=...>` + `<graphic SymbolType='Electron'>`."""
    root = parse_cdxml_root(cdxml)
    pmap = _parent_map(root)

    radical_nodes: list[tuple[str, float, float]] = []
    for n in root.iter("n"):
        if (n.get("Radical") or "").strip():
            p = _parse_floats(n.get("p"), 2)
            if p is not None:
                radical_nodes.append((n.get("id") or "?", p[0], p[1]))

    electron_graphics: list[tuple[str, float, float]] = []
    for g in root.iter("graphic"):
        if (g.get("SymbolType") or "").strip() == "Electron":
            bb = _parse_floats(g.get("BoundingBox"), 4)
            if bb is not None:
                electron_graphics.append((g.get("id") or "?", 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])))

    standalone_dots: list[tuple[str, float, float]] = []
    for t in root.iter("t"):
        if _has_ancestor_tag(t, pmap, ("n", "objecttag")):
            continue
        txt = "".join(t.itertext()).strip()
        if txt in ("\u2022", "\u00b7"):
            p = _parse_floats(t.get("p"), 2)
            if p is None:
                bb = _parse_floats(t.get("BoundingBox"), 4)
                if bb is not None:
                    p = (0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3]))
            if p is not None:
                standalone_dots.append((t.get("id") or "?", p[0], p[1]))

    violations: list[RadicalDedupFinding] = []
    hosts = [(nid, x, y, "node_radical") for nid, x, y in radical_nodes] + [
        (gid, x, y, "electron_graphic") for gid, x, y in electron_graphics
    ]

    for tid, tx, ty in standalone_dots:
        nearest: tuple[float, str, str] | None = None
        for hid, hx, hy, hkind in hosts:
            d = math.hypot(tx - hx, ty - hy)
            if d <= radius_pt and (nearest is None or d < nearest[0]):
                nearest = (d, hid, hkind)
        if nearest is not None:
            violations.append(
                RadicalDedupFinding(
                    text_id=tid,
                    host_id=nearest[1],
                    host_kind=nearest[2],
                    distance_pt=round(nearest[0], 2),
                )
            )

    return RadicalDedupReport(
        passed=(len(violations) == 0),
        native_radicals=len(radical_nodes),
        electron_graphics=len(electron_graphics),
        standalone_dots=len(standalone_dots),
        violations=violations,
    )


# ------------------------------------------------------------------ 12. Bracket-Arrow Symmetry

def audit_bracket_arrow_symmetry(
    cdxml: str,
    max_ratio: float = 1.35,
) -> BracketSymmetryReport:
    """Compute left/right bracket-to-arrow gap ratio (`<= 1.35` target)."""
    root = parse_cdxml_root(cdxml)

    # Collect horizontal straight reaction arrows
    h_arrows: list[tuple[str, float, float, float]] = []
    for ar in root.iter("arrow"):
        if not _is_reaction_arrow(ar):
            continue
        tail = _parse_floats(ar.get("Tail3D"), 2)
        head = _parse_floats(ar.get("Head3D"), 2)
        if tail is None or head is None:
            continue
        if abs(head[1] - tail[1]) <= max(8.0, 0.25 * abs(head[0] - tail[0])):
            h_arrows.append((ar.get("id") or "?", min(tail[0], head[0]), max(tail[0], head[0]), 0.5 * (tail[1] + head[1])))

    # Collect bracket boxes (SquarePair graphic elements)
    brackets: list[tuple[str, BBox]] = []
    for g in root.iter("graphic"):
        if (g.get("GraphicType") or "").strip() == "Bracket":
            bb = _parse_floats(g.get("BoundingBox"), 4)
            if bb is not None:
                brackets.append((g.get("id") or "?", BBox.from_coords(*bb)))

    findings: list[BracketSymmetryFinding] = []
    violations: list[BracketSymmetryFinding] = []
    worst_ratio: float | None = None

    for bid, b_box in brackets:
        y_tol = max(35.0, b_box.height * 0.75)
        left_cands = [
            (b_box.left - ax1, aid)
            for aid, ax0, ax1, ay in h_arrows
            if abs(ay - b_box.cy) <= y_tol and ax1 <= b_box.cx
        ]
        right_cands = [
            (ax0 - b_box.right, aid)
            for aid, ax0, ax1, ay in h_arrows
            if abs(ay - b_box.cy) <= y_tol and ax0 >= b_box.cx
        ]
        if not left_cands or not right_cands:
            continue
        gap_l, left_id = min(left_cands, key=lambda item: abs(item[0]))
        gap_r, right_id = min(right_cands, key=lambda item: abs(item[0]))
        if gap_l <= 0.0 or gap_r <= 0.0:
            ratio = float("inf")
        else:
            ratio = max(gap_l, gap_r) / min(gap_l, gap_r)

        finding = BracketSymmetryFinding(
            bracket_id=bid,
            left_arrow_id=left_id,
            right_arrow_id=right_id,
            gap_left_pt=round(gap_l, 2),
            gap_right_pt=round(gap_r, 2),
            ratio=round(ratio, 3) if math.isfinite(ratio) else float("inf"),
        )
        findings.append(finding)
        if worst_ratio is None or ratio > worst_ratio:
            worst_ratio = ratio
        if not math.isfinite(ratio) or ratio > max_ratio:
            violations.append(finding)

    return BracketSymmetryReport(
        passed=(len(violations) == 0),
        max_ratio=round(worst_ratio, 3) if (worst_ratio is not None and math.isfinite(worst_ratio)) else worst_ratio,
        threshold_ratio=max_ratio,
        brackets=findings,
        violations=violations,
    )
