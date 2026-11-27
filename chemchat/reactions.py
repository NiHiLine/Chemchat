"""化学反应方程式与箭头排版支持（Reaction & Mechanism）。

支持反应物 + 反应箭头（带试剂/温度/条件标注）+ 产物的规范化学方程式排版，
支持渐进式步骤生成与整体排版定位，避免页面上部多余留白。
"""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import re

from .cdxml import FONT_ID, _fragment, _text_el, _fmt
from .model import Mol2D, Rect
from .prepare import Unit
from .styles import DEFAULT_STYLE, StylePreset, get_style
from .tidy import text_width


@dataclass
class ReactionScheme:
    reactants: list[Unit]
    products: list[Unit]
    reagents: str = ""        # 箭头上方标注（催化剂、试剂，例如 "HBr", "conc. H2SO4"）
    conditions: str = ""      # 箭头下方标注（温度、时间、溶剂，例如 "Et2O, 0 °C -> rt", "reflux, 2 h"）
    title: str = ""           # 反应名称 / 说明
    arrow_len: float = 72.0   # 箭头长度（pt）
    gap: float = 22.0         # 分子与符号/箭头间的水平间距（充足留白，严禁箭头穿透结构）
    plus_gap: float = 14.0


@dataclass
class ReactionStep:
    name: str                 # 步骤名称（供 UI 显示进度）
    cdxml: str                # 可独立插入 ChemDraw 的 CDXML
    target_rect: Rect         # 在页面上的目标绝对外框


def _clean_condition_text(text: str) -> str:
    """依据 IUPAC/ACS 规范清洗条件文本：规范希腊字母、清理机理名、清理多余中文与冗余 Δ。"""
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r"(?i)\bepsilon-", "ε-", t)
    t = re.sub(r"(?i)\balpha-", "α-", t)
    t = re.sub(r"(?i)\bbeta-", "β-", t)
    t = re.sub(r"(?i)\bgamma-", "γ-", t)
    t = re.sub(r"(?i)\b(rearrangement|hydrolysis|重排|水解)\b", "", t).strip(" ,，")
    t = re.sub(r"\(或[^)]+\)", "", t).strip()
    if re.search(r"\d+\s*°C", t):
        t = re.sub(r"(?i)\s*,\s*(\bdelta\b|[Δ△])", "", t)
        t = re.sub(r"(?i)(\bdelta\b|[Δ△])\s*,\s*", "", t)
        t = re.sub(r"(?i)^\s*(\bdelta\b|[Δ△])\s*", "", t)
        t = re.sub(r"(?i)\s*(\bdelta\b|[Δ△])\s*$", "", t)
        t = re.sub(r"(?i)\bdelta\b|[Δ△]", "", t)
    t = re.sub(r"(\d+)\s*-\s*(\d+)", r"\1–\2", t)
    t = re.sub(r"(\d+)\s*(°C|h|min|s|atm|equiv|eq)\b", r"\1 \2", t)
    return t.strip(" ,，")


def _format_chem_label(name: str) -> str:
    """规范化化合物名称（如将英文单词 epsilon- 替换为希腊字母 ε-）。"""
    if not name:
        return ""
    n = name.strip()
    n = re.sub(r"(?i)\bepsilon-", "ε-", n)
    n = re.sub(r"(?i)\balpha-", "α-", n)
    n = re.sub(r"(?i)\bbeta-", "β-", n)
    return n


def _condition_text_el(tid: int, x: float, y: float, text: str, fs: float) -> str:
    """生成带化学式下标的条件文本 XML。包含数字下标（如 H2SO4, Et2O）时启用 Formula Face 96。"""
    has_formula = bool(re.search(r"[A-Z][a-z]?\d", text))
    face = 96 if has_formula else 0
    return _text_el(tid, x, y, text, fs, face=face)


def _wrap_cdxml(body: str, preset: StylePreset, total_w: float, total_h: float, ids) -> str:
    pw, ph = _fmt(total_w + 50.0), _fmt(total_h + 50.0)
    head = (
        f'<CDXML CreationProgram="ChemChat" '
        f'BondLength="{preset.bond_length}" BoldWidth="{preset.bold_width}" '
        f'LineWidth="{preset.line_width}" MarginWidth="{preset.margin_width}" '
        f'HashSpacing="{preset.hash_spacing}" LabelFont="{FONT_ID}" '
        f'LabelSize="{preset.label_size}" LabelFace="96" '
        f'CaptionFont="{FONT_ID}" CaptionSize="{preset.caption_size}">\n'
        f'<fonttable><font id="{FONT_ID}" charset="iso-8859-1" name="{preset.font_name}"/></fonttable>\n'
        f'<page id="{next(ids)}" BoundingBox="0 0 {pw} {ph}" HeightPages="1" WidthPages="1">\n'
    )
    return head + body + "\n</page>\n</CDXML>\n"


def plan_reaction_layout(scheme: ReactionScheme, *, page_w: float = 540.0, page_h: float = 720.0,
                         origin_y: float = 36.0, style: str | StylePreset | None = None,
                         font_size: float = 10.0, native_labels: bool = True) -> tuple[list[ReactionStep], str, Rect]:
    """规划反应方程式在画板上的排版与完整 CDXML 生成。

    遵循 IUPAC / ACS Document 1996 规范：
      - 中轴线对齐：底物、加号、箭头、产物沿水平中轴齐平
      - 基线对齐：所有化合物下方名称统一在同一水平线基线对齐
      - 留白保护：箭头两端留有安全间距，严禁切断穿透结构式
      - 条件规范：试剂居上方，物理条件居下方；单一条件居上方
    """
    preset = style if isinstance(style, StylePreset) else get_style(style)
    fs = font_size
    ids = itertools.count(300)

    all_units = scheme.reactants + scheme.products
    if not all_units:
        raise ValueError("反应方程式至少需要包含一个化合物")

    # 规范化条件
    reagents = _clean_condition_text(scheme.reagents)
    conditions = _clean_condition_text(scheme.conditions)
    # 单一物理条件（无试剂时）：条件移至箭头上方，下方留空
    if not reagents and conditions:
        reagents = conditions
        conditions = ""

    all_sh = [u.mol.bbox()[3] - u.mol.bbox()[1] for u in all_units]
    max_sh = max(all_sh) if all_sh else 40.0
    yc = origin_y + max_sh / 2.0 + 8.0     # 公共水平中心线（中轴线）
    # 全局化合物名称基线对齐（Baseline Alignment）
    name_y = yc + max_sh / 2.0 + 14.0 + fs

    # 计算条件文字宽度，确保箭头宽度适宜
    reagents_w = text_width(reagents, fs - 1) if reagents else 0.0
    conds_w = text_width(conditions, fs - 1) if conditions else 0.0
    eff_arrow_len = max(scheme.arrow_len, reagents_w + 24.0, conds_w + 24.0, 72.0)

    # 第一遍测量：计算总宽，实现页面水平居中
    est_w = 0.0
    for idx, u in enumerate(scheme.reactants):
        uname = _format_chem_label(u.name)
        bx0, _, bx1, _ = u.mol.bbox()
        nw = text_width(uname, fs) if uname else 0.0
        w = max(bx1 - bx0, nw)
        est_w += w + scheme.gap
        if idx < len(scheme.reactants) - 1:
            est_w += scheme.plus_gap + scheme.gap
    est_w += 8.0 + eff_arrow_len + scheme.gap + 8.0
    for idx, u in enumerate(scheme.products):
        uname = _format_chem_label(u.name)
        bx0, _, bx1, _ = u.mol.bbox()
        nw = text_width(uname, fs) if uname else 0.0
        w = max(bx1 - bx0, nw)
        est_w += w + scheme.gap
        if idx < len(scheme.products) - 1:
            est_w += scheme.plus_gap + scheme.gap

    origin_x = max(36.0, (page_w - est_w) / 2.0)
    cur_x = origin_x

    steps: list[ReactionStep] = []
    full_body_parts = [f'<group id="{next(ids)}">']

    # 1. 排布反应物
    for idx, u in enumerate(scheme.reactants):
        uname = _format_chem_label(u.name)
        bx0, by0, bx1, by1 = u.mol.bbox()
        w = max(1.0, bx1 - bx0)
        h = max(1.0, by1 - by0)
        nw = text_width(uname, fs) if uname else 0.0
        comp_w = max(w, nw)

        u_cx = cur_x + comp_w / 2.0
        dx = u_cx - (bx0 + bx1) / 2.0
        dy = yc - (by0 + by1) / 2.0

        step_parts = [f'<group id="{next(ids)}">']
        frag_el = _fragment(u.mol, dx, dy, ids, fs, native_labels)
        step_parts.append(frag_el)
        full_body_parts.append(frag_el)

        if uname:
            t_el = _text_el(next(ids), u_cx, name_y, uname, fs, face=1)
            step_parts.append(t_el)
            full_body_parts.append(t_el)

        step_parts.append("</group>")
        step_rect = Rect(cur_x, yc - h / 2.0, cur_x + comp_w, name_y + 4.0)
        step_xml = _wrap_cdxml("".join(step_parts), preset, step_rect.width + 20, step_rect.height + 20, ids)
        steps.append(ReactionStep(f"反应物: {uname}", step_xml, step_rect))

        cur_x += comp_w + scheme.gap
        if idx < len(scheme.reactants) - 1:
            plus_cx = cur_x + scheme.plus_gap / 2.0
            plus_el = _text_el(next(ids), plus_cx, yc + 3.0, "+", fs + 2, face=1)
            full_body_parts.append(plus_el)
            cur_x += scheme.plus_gap + scheme.gap

    # 2. 排布反应箭头与条件（箭头两端保留安全防护留白 8pt）
    cur_x += 8.0
    arrow_x0 = cur_x
    arrow_x1 = arrow_x0 + eff_arrow_len
    arrow_cx = (arrow_x0 + arrow_x1) / 2.0
    arrow_y = yc

    arrow_step_parts = [f'<group id="{next(ids)}">']
    arrow_id = next(ids)
    arrow_tag = (
        f'<arrow id="{arrow_id}" '
        f'BoundingBox="{_fmt(arrow_x0)} {_fmt(arrow_y - 4.0)} {_fmt(arrow_x1)} {_fmt(arrow_y + 4.0)}" '
        f'ArrowheadType="Solid" ArrowheadHead="Full" HeadSize="1000" ArrowheadWidth="250" '
        f'Head3D="{_fmt(arrow_x1)} {_fmt(arrow_y)} 0.0" Tail3D="{_fmt(arrow_x0)} {_fmt(arrow_y)} 0.0"/>'
    )
    arrow_step_parts.append(arrow_tag)
    full_body_parts.append(arrow_tag)

    if reagents:
        r_el = _condition_text_el(next(ids), arrow_cx, arrow_y - 8.0, reagents, fs - 1)
        arrow_step_parts.append(r_el)
        full_body_parts.append(r_el)
    if conditions:
        c_el = _condition_text_el(next(ids), arrow_cx, arrow_y + 14.0, conditions, fs - 1)
        arrow_step_parts.append(c_el)
        full_body_parts.append(c_el)

    arrow_step_parts.append("</group>")
    arrow_top = arrow_y - 18.0 if reagents else arrow_y - 4.0
    arrow_bottom = arrow_y + 24.0 if conditions else arrow_y + 4.0
    arrow_rect = Rect(arrow_x0, arrow_top, arrow_x1, arrow_bottom)
    arrow_xml = _wrap_cdxml("".join(arrow_step_parts), preset, arrow_rect.width + 20, arrow_rect.height + 30, ids)
    steps.append(ReactionStep("反应箭头与条件", arrow_xml, arrow_rect))

    cur_x = arrow_x1 + scheme.gap + 8.0

    # 3. 排布产物
    for idx, u in enumerate(scheme.products):
        uname = _format_chem_label(u.name)
        bx0, by0, bx1, by1 = u.mol.bbox()
        w = max(1.0, bx1 - bx0)
        h = max(1.0, by1 - by0)
        nw = text_width(uname, fs) if uname else 0.0
        comp_w = max(w, nw)

        u_cx = cur_x + comp_w / 2.0
        dx = u_cx - (bx0 + bx1) / 2.0
        dy = yc - (by0 + by1) / 2.0

        step_parts = [f'<group id="{next(ids)}">']
        frag_el = _fragment(u.mol, dx, dy, ids, fs, native_labels)
        step_parts.append(frag_el)
        full_body_parts.append(frag_el)

        if uname:
            t_el = _text_el(next(ids), u_cx, name_y, uname, fs, face=1)
            step_parts.append(t_el)
            full_body_parts.append(t_el)

        step_parts.append("</group>")
        step_rect = Rect(cur_x, yc - h / 2.0, cur_x + comp_w, name_y + 4.0)
        step_xml = _wrap_cdxml("".join(step_parts), preset, step_rect.width + 20, step_rect.height + 20, ids)
        steps.append(ReactionStep(f"产物: {uname}", step_xml, step_rect))

        cur_x += comp_w + scheme.gap
        if idx < len(scheme.products) - 1:
            plus_cx = cur_x + scheme.plus_gap / 2.0
            plus_el = _text_el(next(ids), plus_cx, yc + 3.0, "+", fs + 2, face=1)
            full_body_parts.append(plus_el)
            cur_x += scheme.plus_gap + scheme.gap

    full_body_parts.append("</group>")
    total_w = cur_x - origin_x
    total_h = max(name_y - origin_y + 20.0, 60.0)
    full_rect = Rect(origin_x, origin_y, origin_x + total_w, origin_y + total_h)
    full_cdxml = _wrap_cdxml("".join(full_body_parts), preset, full_rect.right + 20.0, full_rect.bottom + 20.0, ids)

    return steps, full_cdxml, full_rect


def build_reaction_cdxml(scheme: ReactionScheme, *, style: str | StylePreset | None = None,
                         font_size: float = 10.0, native_labels: bool = True) -> tuple[str, Rect]:
    """向下兼容的反应式单块 CDXML 生成器。"""
    _, full_cdxml, rect = plan_reaction_layout(scheme, style=style, font_size=font_size, native_labels=native_labels)
    return full_cdxml, rect
