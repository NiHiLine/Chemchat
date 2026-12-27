"""兜底：实时插入走不通（没有 pywin32 / 没装 ChemDraw / ChemDraw 不接受任何插入格式）时，
把整页排好写成 .cdxml 文件，再用 ChemDraw 打开。结果是同样的排版，只是没有"逐个出现"的过程。"""
from __future__ import annotations
import datetime
import math
import os
import pathlib

from .cdxml import write_cdxml
from .layout import Layout
from .options import RenderOptions
from .placement import plan_grid
from .prepare import Unit

PAGE = (540.0, 720.0)
MARGIN = 36.0


def build_unrendered_draft_meta(path: str, *, kind: str = "structures", reason: str = "") -> dict:
    """构建离线 file-mode 草稿的结构化元数据字典。"""
    meta = {
        "unrendered_draft": True,
        "render_mode": "file",
        "file_path": str(path),
        "kind": kind,
        "rendered_by_chemdraw": False,
    }
    if reason:
        meta["reason"] = reason
    return meta


class FileDraftResult(tuple):
    """离线 file-mode 返回值：完全兼容 `(path, xml)` 2-tuple 解包，并附带 `unrendered_draft` 结构化元数据。"""

    def __new__(
        cls,
        pair_or_path,
        cdxml: str | None = None,
        *,
        unrendered_draft: bool = True,
        kind: str = "structures",
        reason: str = "",
    ) -> "FileDraftResult":
        if cdxml is None and isinstance(pair_or_path, (tuple, list)) and len(pair_or_path) == 2:
            raw_path, raw_xml = pair_or_path[0], pair_or_path[1]
        elif cdxml is not None:
            raw_path, raw_xml = pair_or_path, cdxml
        else:
            raise TypeError("FileDraftResult requires (path, cdxml) or a 2-tuple")
        path_str = str(raw_path)
        xml_str = str(raw_xml)
        obj = super().__new__(cls, (path_str, xml_str))
        obj.path = path_str
        obj.cdxml = xml_str
        obj.unrendered_draft = bool(unrendered_draft)
        obj.kind = kind
        obj.reason = reason
        return obj

    def to_meta(self) -> dict:
        meta = build_unrendered_draft_meta(self.path, kind=self.kind, reason=self.reason)
        meta["unrendered_draft"] = self.unrendered_draft
        return meta


def build_file_cdxml(units: list[Unit], opts: RenderOptions, font_size: float = 10, page=PAGE) -> str:
    pw, ph = page
    plan = plan_grid([u.mol for u in units], page_w=pw, page_h=ph, cols=opts.columns, margin=MARGIN,
                     font_size=font_size, uniform_rows=not opts.compact_rows)
    hp = max(1, math.ceil((plan.content.bottom + MARGIN) / ph))
    layout = Layout(cells=[p.cell for p in plan.placed], width=pw, height=hp * ph, wp=1, hp=hp, ox=0.0, oy=0.0,
                    content_w=plan.content.width, content_h=plan.content.height, font_size=font_size)
    return write_cdxml(layout, opts.native_labels, style=getattr(opts, "style", None))


def write_file_mode(units: list[Unit], opts: RenderOptions, out_dir: str) -> FileDraftResult:
    """返回兼容 `(文件路径, CDXML 文本)` 解包的 `FileDraftResult`。"""
    xml = build_file_cdxml(units, opts)
    d = pathlib.Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"ChemChat_{datetime.datetime.now():%Y%m%d_%H%M%S}.cdxml"
    path.write_text(xml, encoding="utf-8")
    return FileDraftResult(str(path), xml, unrendered_draft=True, kind="structures")


def write_reaction_file_mode(scheme, opts: RenderOptions, out_dir: str,
                             font_size: float = 10.0, page=PAGE) -> FileDraftResult:
    """反应式离线兜底：生成整页反应式 .cdxml 并返回兼容 `(文件路径, CDXML 文本)` 解包的 `FileDraftResult`。"""
    from .reactions import plan_reaction_layout
    _, xml, _ = plan_reaction_layout(
        scheme, page_w=page[0], page_h=page[1], origin_y=MARGIN,
        style=getattr(opts, "style", None), font_size=font_size, native_labels=opts.native_labels,
    )
    if not xml.lstrip().startswith("<?xml"):
        xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            + xml
        )
    d = pathlib.Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"ChemChat_{datetime.datetime.now():%Y%m%d_%H%M%S}.cdxml"
    path.write_text(xml, encoding="utf-8")
    return FileDraftResult(str(path), xml, unrendered_draft=True, kind="reaction")


def write_scope_file_mode(units: list[Unit], opts: RenderOptions, out_dir: str,
                          *, cols: int | None = None, title: str = "",
                          header_reaction=None,
                          highlight_substituents: bool = False,
                          highlight_color: str = "",
                          font_size: float = 10.0, page=PAGE) -> FileDraftResult:
    """底物拓展表离线兜底：生成整表 .cdxml 并返回兼容 `(文件路径, CDXML 文本)` 解包的 `FileDraftResult`。"""
    from .scope import build_scope_cdxml
    xml, _ = build_scope_cdxml(
        units,
        page_w=page[0],
        page_h=page[1],
        cols=cols,
        origin_y=MARGIN,
        font_size=font_size,
        native_labels=opts.native_labels,
        style=getattr(opts, "style", None),
        title=title,
        header_reaction=header_reaction,
        highlight_substituents=highlight_substituents,
        highlight_color=highlight_color,
    )
    d = pathlib.Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"ChemChat_{datetime.datetime.now():%Y%m%d_%H%M%S}.cdxml"
    path.write_text(xml, encoding="utf-8")
    return FileDraftResult(str(path), xml, unrendered_draft=True, kind="scope")


def write_cycle_file_mode(scheme, opts: RenderOptions, out_dir: str,
                          font_size: float = 10.0, page=PAGE) -> FileDraftResult:
    """催化循环离线兜底：生成整页催化循环 .cdxml 并返回兼容 `(文件路径, CDXML 文本)` 解包的 `FileDraftResult`。"""
    from .cycle import plan_catalytic_cycle
    layout = plan_catalytic_cycle(
        scheme,
        page_w=page[0],
        page_h=page[1],
        origin_y=MARGIN,
        style=getattr(opts, "style", None),
        font_size=font_size,
        native_labels=opts.native_labels,
    )
    xml = layout.cdxml
    if not xml.lstrip().startswith("<?xml"):
        xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            + xml
        )
    d = pathlib.Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"ChemChat_{datetime.datetime.now():%Y%m%d_%H%M%S}.cdxml"
    path.write_text(xml, encoding="utf-8")
    return FileDraftResult(str(path), xml, unrendered_draft=True, kind="cycle")


def write_mechanism_file_mode(scheme, opts: RenderOptions, out_dir: str,
                              font_size: float = 10.0, page=PAGE) -> FileDraftResult:
    """机理图离线兜底：生成整页机理 .cdxml 并返回兼容 `(文件路径, CDXML 文本)` 解包的 `FileDraftResult`。"""
    from .mechanism import plan_mechanism_layout
    layout = plan_mechanism_layout(
        scheme,
        page_w=page[0],
        page_h=page[1],
        origin_y=MARGIN,
        style=getattr(opts, "style", None),
        font_size=font_size,
        native_labels=opts.native_labels,
    )
    xml = layout.cdxml
    if not xml.lstrip().startswith("<?xml"):
        xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            + xml
        )
    d = pathlib.Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"ChemChat_{datetime.datetime.now():%Y%m%d_%H%M%S}.cdxml"
    path.write_text(xml, encoding="utf-8")
    return FileDraftResult(str(path), xml, unrendered_draft=True, kind="mechanism")


def write_energy_profile_file_mode(layout, opts: RenderOptions, out_dir: str,
                                   font_size: float = 10.0, page=PAGE) -> FileDraftResult:
    """自由能剖面图离线兜底：写出带完整 XML/CDXML 头的 .cdxml 并返回 `FileDraftResult`。"""
    from .energy_profile import EnergyProfileLayout, plan_energy_profile_layout

    if not isinstance(layout, EnergyProfileLayout):
        layout = plan_energy_profile_layout(
            layout,
            page_w=page[0],
            page_h=page[1],
            margin=MARGIN,
            origin_y=MARGIN,
            style=getattr(opts, "style", None),
            font_size=font_size,
        )
    xml = layout.full_cdxml
    if not xml.lstrip().startswith("<?xml"):
        xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            + xml
        )
    d = pathlib.Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"ChemChat_{datetime.datetime.now():%Y%m%d_%H%M%S}.cdxml"
    path.write_text(xml, encoding="utf-8")
    return FileDraftResult(str(path), xml, unrendered_draft=True, kind="energy_profile")


def write_stoichiometry_file_mode(
    report_or_cdxml,
    opts: RenderOptions,
    out_dir: str,
    *,
    page=PAGE,
) -> FileDraftResult:
    """投料当量表离线兜底：写出带完整 XML/CDXML 头的三线表 .cdxml 并返回 `FileDraftResult`。"""
    from .stoichiometry import StoichiometryLayout, plan_stoichiometry_layout

    if isinstance(report_or_cdxml, str):
        xml = report_or_cdxml
    elif isinstance(report_or_cdxml, StoichiometryLayout):
        xml = report_or_cdxml.full_cdxml
    else:
        layout = plan_stoichiometry_layout(
            report_or_cdxml,
            style=getattr(opts, "style", None),
            page_w=page[0],
            page_h=page[1],
            origin_x=MARGIN,
            origin_y=MARGIN,
        )
        xml = layout.full_cdxml
    if not xml.lstrip().startswith("<?xml"):
        xml = (
            '<?xml version="1.0" encoding="UTF-8" ?>\n'
            '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
            + xml
        )
    d = pathlib.Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"ChemChat_Stoich_{datetime.datetime.now():%Y%m%d_%H%M%S}.cdxml"
    path.write_text(xml, encoding="utf-8")
    return FileDraftResult(str(path), xml, unrendered_draft=True, kind="stoichiometry")


def open_with_default_app(path: str) -> bool:
    """没有 COM 时的最后手段：交给系统用默认程序（通常就是 ChemDraw）打开。"""
    try:
        os.startfile(path)                                    # noqa: S606  仅 Windows
        return True
    except (AttributeError, OSError):
        return False
