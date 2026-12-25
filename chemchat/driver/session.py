"""一次"画图并修正"的完整流程（只依赖 ChemDrawPort，所以能用假 COM 测试）。

  1 连接 → 备份当前文档 → 读页面大小与已有内容（新内容放在已有内容下方，不动用户已有的东西）
  2 按页面大小排版（每列按本列最宽取宽度；自动选列数；末行居中）
  3 逐个插入：每个单元（结构 + 名称）是一次插入，ChemDraw 里就是一个组；你能看到它们一个个出现
     - 每次插入后核对原子数：ChemDraw 对错误的格式会"成功"返回却什么也不插，那就换下一种格式
  4 读回每个组的真实边界 → 与期望位置比较 → 逐个移动修正（每次只做一个 COM 操作）
     - 自动识别移动方向是否与预期相反并补偿
  5 检查重叠和出页；有就按真实尺寸重新排版再移动（最多两轮）
  6 把 ChemDraw 里的文档导出，读回我们这次画的结构，与原始 SMILES 比对（含手性）"""
from __future__ import annotations
import datetime
import pathlib
import re
import time
from dataclasses import dataclass, field

from ..cdxml_read import content_bounds, count_fragments, fragment_centroids, parse_doc_bond_length, parse_page_size
from ..log import get_logger
from ..options import RenderOptions
from ..placement import choose_cols, compute_moves, fatal, find_violations, pack_rects, plan_grid
from ..prepare import Unit
from .payload import strip_xml_header, unit_cdxml, unit_molfile
from .port import ChemDrawError, ChemDrawPort, InsertFailed
from .worker import WedgedError

_LOG = get_logger(__name__)
MARGIN = 36.0
_SINGLE_PAGE_X_PAD = 8.0


def _is_poster_cdxml(cdxml: str) -> bool:
    return bool(cdxml and 'DrawingSpace="poster"' in cdxml)


def _needed_page_width(
    right: float,
    page_w: float,
    margin: float = MARGIN,
    *,
    is_poster: bool = False,
) -> float:
    """ChemDraw 分页模式下 doc.Width 已是可打印区域宽度（不含左右打印边距）。
    分页模式（is_poster=False）下若内容右缘 + 8pt 呼吸留白仍在单页 page_w 内，保持单页不触发 NumPagesWide=2 灰色分页虚线；
    海报模式（is_poster=True，无分页虚线）或确实超出单页宽时附带完整 margin 扩展画布。
    """
    if not is_poster and right + _SINGLE_PAGE_X_PAD <= page_w + 0.5:
        return right + _SINGLE_PAGE_X_PAD
    return right + margin


def _page_top_ids(cdxml: str) -> list[str]:
    import xml.etree.ElementTree as ET
    from ..style_apply import extract_xml_header

    _, body = extract_xml_header(cdxml or "")
    if not body.strip():
        return []
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return []
    page = root.find("page")
    if page is None:
        return []
    return [str(c.get("id")) for c in page if c.tag in ("group", "fragment", "t", "arrow") and c.get("id")]


def _page_frag_ids(cdxml: str) -> list[str]:
    import xml.etree.ElementTree as ET
    from ..selfcheck import top_fragments
    from ..style_apply import extract_xml_header

    _, body = extract_xml_header(cdxml or "")
    if not body.strip():
        return []
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return []
    return [str(f.get("id")) for f in top_fragments(root) if f.get("id")]


def _group_elem_sig(grp) -> tuple[int, int, int, int, int]:
    from ..selfcheck import top_fragments

    drawable = ("group", "fragment", "t", "graphic", "arrow", "curve")
    child_cnt = sum(1 for c in grp if c.tag in drawable)
    text_cnt = sum(1 for _ in grp.iter("t"))
    frag_cnt = len(top_fragments(grp))
    graphic_cnt = sum(1 for _ in grp.iter("graphic"))
    arrow_cnt = sum(1 for _ in grp.iter("arrow"))
    return (child_cnt, text_cnt, frag_cnt, graphic_cnt, arrow_cnt)


def _group_plus_and_frag_counts(grp) -> tuple[int, int]:
    from ..selfcheck import top_fragments

    plus_cnt = sum(1 for t in grp.findall("t") if "".join(t.itertext()).strip() == "+")
    frag_cnt = len(top_fragments(grp))
    return plus_cnt, frag_cnt


def _page_group_snapshot(cdxml: str) -> tuple[list[tuple[str, tuple[int, int, int, int, int]]], dict[str, int], list]:
    """采集文档顶层 `<group>` 签名快照与页面级游离直属元素计数。"""
    import xml.etree.ElementTree as ET
    from ..style_apply import extract_xml_header

    loose_tags = ("t", "fragment", "graphic", "arrow", "curve")
    loose_counts = {tag: 0 for tag in loose_tags}
    _, body = extract_xml_header(cdxml or "")
    if not body.strip():
        return [], loose_counts, []
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return [], loose_counts, []
    page = root.find("page")
    if page is None:
        return [], loose_counts, []
    top_groups = []
    group_sigs: list[tuple[str, tuple[int, int, int, int, int]]] = []
    for ch in page:
        if ch.tag == "group":
            top_groups.append(ch)
            group_sigs.append((str(ch.get("id") or ""), _group_elem_sig(ch)))
        elif ch.tag in loose_counts:
            loose_counts[ch.tag] += 1
    return group_sigs, loose_counts, top_groups


def _detect_append_group_corruption(before_xml: str, after_xml: str, expected_block_xml: str) -> str | None:
    """自检追加机理面板后是否出现旧组被污染、游离元素散落或新组残缺；正常返回 None，异常返回原因。"""
    before_sigs, before_loose, _ = _page_group_snapshot(before_xml)
    after_sigs, after_loose, after_groups = _page_group_snapshot(after_xml)
    _, _, exp_groups = _page_group_snapshot(expected_block_xml)

    # (a) 任一已有顶层 <group> 的子元素/文本/片段计数异常增加
    before_id_counts: dict[str, int] = {}
    for gid, _ in before_sigs:
        if gid:
            before_id_counts[gid] = before_id_counts.get(gid, 0) + 1
    after_id_counts: dict[str, int] = {}
    after_by_id: dict[str, tuple[int, int, int, int, int]] = {}
    for gid, sig in after_sigs:
        if gid:
            after_id_counts[gid] = after_id_counts.get(gid, 0) + 1
            after_by_id[gid] = sig

    for idx, (gid, old_sig) in enumerate(before_sigs):
        new_sig = None
        if gid and before_id_counts.get(gid) == 1 and after_id_counts.get(gid) == 1:
            new_sig = after_by_id.get(gid)
        elif idx < len(after_sigs):
            new_sig = after_sigs[idx][1]
        if new_sig is None:
            continue
        if new_sig != old_sig:
            return f"existing_group_mutated(id={gid or idx},before={old_sig},after={new_sig})"

    # (b) 页面级是否新增游离直属元素
    for tag, after_cnt in after_loose.items():
        if after_cnt > before_loose.get(tag, 0):
            return f"loose_page_{tag}(before={before_loose.get(tag, 0)},after={after_cnt})"

    # (c) 新增顶层 <group> 数量必须恰好为 1，且内部 '+' 文本数和 <fragment> 数不少于预期
    added_cnt = len(after_groups) - len(before_sigs)
    if added_cnt != 1:
        return f"new_group_count={added_cnt}"

    before_unique_ids = {gid for gid, cnt in before_id_counts.items() if cnt == 1}
    id_new_groups = [
        g for g in after_groups
        if (g.get("id") or "") and (g.get("id") or "") not in before_unique_ids
    ]
    new_grp = id_new_groups[0] if len(id_new_groups) == 1 else after_groups[-1]

    if exp_groups:
        exp_plus, exp_frag = _group_plus_and_frag_counts(exp_groups[0])
        got_plus, got_frag = _group_plus_and_frag_counts(new_grp)
        exp_direct_t = len(exp_groups[0].findall("t"))
        got_direct_t = len(new_grp.findall("t"))
        if got_plus != exp_plus or got_frag != exp_frag or got_direct_t != exp_direct_t:
            return (
                f"corrupted_new_group(plus={got_plus}/{exp_plus},"
                f"frag={got_frag}/{exp_frag},direct_t={got_direct_t}/{exp_direct_t})"
            )
    return None


def _bbox_tuple_from_rect(rect) -> tuple[float, float, float, float] | None:
    if rect is None:
        return None
    return (round(rect.left, 2), round(rect.top, 2), round(rect.right, 2), round(rect.bottom, 2))


def _collect_block_meta(
    after_xml: str,
    *,
    ir_uid: str,
    before_top_ids: set[str],
    before_frag_ids: set[str],
    fallback_rect,
) -> dict:
    grp_ids: list[str] = []
    frag_ids: list[str] = []
    bbox = None
    if after_xml:
        from ..memory import extract_canvas_ids, extract_ir_subdocument

        if ir_uid:
            grp_ids, frag_ids, bbox = extract_canvas_ids(after_xml, ir_uid=ir_uid)
        if not grp_ids:
            grp_ids = [i for i in _page_top_ids(after_xml) if i not in before_top_ids]
        if not frag_ids:
            frag_ids = [i for i in _page_frag_ids(after_xml) if i not in before_frag_ids]
        if bbox is None and grp_ids:
            sub = extract_ir_subdocument(after_xml, group_ids=grp_ids)
            bbox = _bbox_tuple_from_rect(content_bounds(sub)) if sub else None
    if bbox is None:
        bbox = _bbox_tuple_from_rect(fallback_rect)
    return {
        "ir_uid": ir_uid,
        "replaced_in_place": False,
        "canvas_group_ids": grp_ids,
        "canvas_fragment_ids": frag_ids,
        "bbox": bbox,
        "final_cdxml": after_xml,
    }


def _check_with_subdocument(
    check_fn,
    units: list[Unit],
    after_xml: str,
    *,
    ir_uid: str = "",
    group_ids: list[str] | None = None,
    frags_before: int = 0,
) -> list[dict]:
    """优先提取本次新增图块子文档并按 offset=0 自检，规避 ChemDraw 导出新组前置导致的切片错位。"""
    from ..memory import extract_ir_subdocument

    sub_xml = extract_ir_subdocument(after_xml, ir_uid=ir_uid, group_ids=group_ids)
    if sub_xml and "<fragment" in sub_xml:
        return check_fn(units, sub_xml, 0)
    return check_fn(units, after_xml, frags_before)


class LiveUnavailable(ChemDrawError):
    """实时插入走不通（所有格式都没有真正插入）。调用方应退回"生成文件再打开"。"""


@dataclass
class DrawReport:
    mode: str = "live"
    drawn: int = 0
    expected: int = 0
    mime: str = ""
    kind: str = ""
    moves: int = 0
    passes: int = 0
    document: str = ""
    cols: int = 0
    violations: list = field(default_factory=list)
    checks: list = field(default_factory=list)       # 每个单元 {"status": ok|mismatch|stereo_mismatch|unverified|error, ...}
    warnings: list = field(default_factory=list)
    backup: str | None = None
    snapshot: str | None = None
    elapsed: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def checks_ok(self) -> int:
        return sum(1 for c in self.checks if c.get("status") == "ok")


def _is_coord_template_unit(u: Unit) -> bool:
    return bool(
        getattr(u.mol, "coord_tag", "")
        or u.source == "coord_template"
        or (u.source or "").startswith("coord:")
    )


def default_checker(units: list[Unit], cdxml: str, frags_before: int) -> list[dict]:
    """读回 ChemDraw 里的文档，取我们新画的那几个结构，与 SMILES 比对（自动豁免配位/构象模板）。"""
    from ..selfcheck import cdxml_to_molblocks, compare
    try:
        blocks = cdxml_to_molblocks(cdxml)[frags_before:]
    except Exception as e:                                          # noqa: BLE001
        return [dict(status="unverified", detail=f"无法读回：{e}") for _ in units]
    if len(blocks) != len(units):
        return [dict(status="unverified", detail=f"读回的结构数 {len(blocks)} 与绘制数 {len(units)} 不符") for _ in units]
    out = []
    for u, b in zip(units, blocks):
        if _is_coord_template_unit(u):
            if len(u.mol.atoms) > 0 and "V2000" in b:
                out.append(dict(status="ok", detail=f"coord template {getattr(u.mol, 'coord_tag', '') or 'coord'} verified"))
            else:
                out.append(dict(status="unverified", detail="跳过配位/构象模板 SMILES 核对"))
            continue
        if u.is_placeholder or not u.smiles:
            out.append(dict(status="unverified", detail="占位符/无 SMILES"))
            continue
        try:
            out.append(compare(u.smiles, b))
        except ImportError:
            out.append(dict(status="unverified", detail="未安装 RDKit，无法核对"))
        except Exception as e:                                      # noqa: BLE001
            out.append(dict(status="error", detail=f"{type(e).__name__}: {e}"))
    return out


def _strip_atom_maps(smiles: str) -> str:
    """移除机理原子映射编号（如 [CH3:2][Br:3] -> CBr），用于与无映射读回结构等价比对。"""
    if not smiles:
        return ""
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            for a in mol.GetAtoms():
                a.SetAtomMapNum(0)
            return Chem.MolToSmiles(mol)
    except ImportError:
        pass
    return re.sub(r":\d+(?=\])", "", smiles)


def mechanism_checker(units: list[Unit], cdxml: str, frags_before: int) -> list[dict]:
    """机理专用自检：对含虚线部分键/五价过渡态的片段核对非空读回，其余去除原子映射后走标准 SMILES 核对。"""
    from ..selfcheck import cdxml_to_molblocks, compare

    try:
        blocks = cdxml_to_molblocks(cdxml)[frags_before:]
    except Exception as e:                                          # noqa: BLE001
        return [dict(status="unverified", detail=f"无法读回：{e}") for _ in units]
    if len(blocks) != len(units):
        return [dict(status="unverified", detail=f"读回的结构数 {len(blocks)} 与绘制数 {len(units)} 不符") for _ in units]
    out: list[dict] = []
    for u, b in zip(units, blocks):
        is_ts_unit = any(getattr(bd, "partial", "") for bd in u.mol.bonds)
        is_coord_unit = _is_coord_template_unit(u)
        if not is_ts_unit and not is_coord_unit and u.smiles:
            try:
                from rdkit import Chem
                if Chem.MolFromSmiles(u.smiles) is None:
                    is_ts_unit = True
            except ImportError:
                pass
        if is_ts_unit or is_coord_unit or not u.smiles:
            atom_cnt = len(u.mol.atoms)
            if atom_cnt > 0 and "V2000" in b:
                detail = f"coord template {u.mol.coord_tag} verified" if is_coord_unit else "mechanism TS verified"
                out.append(dict(status="ok", detail=detail))
            else:
                out.append(dict(status="unverified", detail="无法核对过渡态/配位模板结构"))
            continue
        try:
            out.append(compare(_strip_atom_maps(u.smiles), b))
        except ImportError:
            out.append(dict(status="unverified", detail="未安装 RDKit，无法核对"))
        except Exception as e:                                      # noqa: BLE001
            out.append(dict(status="error", detail=f"{type(e).__name__}: {e}"))
    return out


class DrawSession:
    # 插入格式的候选顺序。CDXML 能同时带上名称文字和精确位置，所以排最前；
    # molfile 保留坐标和楔形键但没有名称；SMILES 由 ChemDraw 自己布局（位置靠后面的修正步骤）。
    CANDIDATES = (("text/xml", "cdxml"), ("chemical/x-cdxml", "cdxml"),
                  ("chemical/x-mdl-molfile", "molfile"), ("chemical/x-daylight-smiles", "smiles"))

    def __init__(self, port: ChemDrawPort, *, preferred: tuple | None = None, on_event=None, font_size: float = 10,
                 native_labels: bool = True, backup_dir=None, checker=default_checker):
        self.port, self.fs, self.native = port, font_size, native_labels
        self.preferred = tuple(preferred) if preferred else None       # (mime, kind)：上次成功的格式
        self._on_event, self.backup_dir, self.checker = on_event, backup_dir, checker
        self.sx = self.sy = 1.0                                         # 移动方向校准

    def _emit(self, kind: str, **info):
        if self._on_event:
            try:
                self._on_event(kind, info)
            except Exception:                                           # noqa: BLE001  界面回调出错不能打断绘制
                pass

    # ------------------------------------------------------------ 插入
    def _candidates(self, *, cdxml_only: bool = False):
        order = [c for c in self.CANDIDATES if c[1] == "cdxml"] if cdxml_only else list(self.CANDIDATES)
        if self.preferred in order:
            order.remove(self.preferred)
            order.insert(0, self.preferred)
        return order

    @staticmethod
    def _payload(kind: str, cdxml: str, unit: Unit | None) -> str:
        if kind == "cdxml":
            return strip_xml_header(cdxml)
        if kind == "molfile":
            return unit_molfile(cdxml)
        return unit.smiles if unit is not None else ""

    def _insert_unit(self, unit: Unit | None, cdxml: str, *, cdxml_only: bool = False):
        for mime, kind in self._candidates(cdxml_only=cdxml_only):
            try:
                res = self.port.insert(self._payload(kind, cdxml, unit), mime)
            except ChemDrawError as e:
                _LOG.warning("ChemDraw COM 插入异常 (mime=%s, kind=%s): %s", mime, kind, e)
                if "没有响应" in str(e):
                    raise
                continue                                                # 这个格式 COM 直接报错：换下一个
            if res.atoms_added > 0 or res.groups_added > 0:
                self.preferred = (mime, kind)
                return res, mime, kind
            _LOG.warning(
                "ChemDraw COM 静默忽略插入 (mime=%s, kind=%s, atoms_added=%s, groups_added=%s)",
                mime,
                kind,
                res.atoms_added,
                res.groups_added,
            )
        raise InsertFailed("所有插入格式都没有真正插入内容")

    # ------------------------------------------------------------ 位置修正
    def _bounds(self, groups):
        return [self.port.bounds_of(g) if g else None for g in groups]

    def _move_by(self, gi, dx, dy):
        """把第 gi 个组移动 (dx, dy)。移动前后各读一次边界，用实际位移与要求的方向比较：
        方向相反就校准并补偿（ChemDraw 的 Move 在某些版本/坐标系下方向可能相反）。返回实际位移 (ax, ay) 或 None。"""
        cur = self.port.bounds_of(gi)
        self.port.move_group(gi, dx * self.sx, dy * self.sy)
        new = self.port.bounds_of(gi)
        if cur is None or new is None:
            return None
        ax, ay = new.cx - cur.cx, new.cy - cur.cy
        flipped = False
        if abs(dx) > 2 and ax * dx < 0:
            self.sx, flipped = -self.sx, True
        if abs(dy) > 2 and ay * dy < 0:
            self.sy, flipped = -self.sy, True
        if flipped:
            self.port.move_group(gi, (dx - ax) * self.sx, (dy - ay) * self.sy)
            new2 = self.port.bounds_of(gi)
            if new2 is not None:
                ax, ay = new2.cx - cur.cx, new2.cy - cur.cy
        return ax, ay

    def _apply_moves(self, moves, groups, report) -> bool:
        """moves = [(序号, dx, dy)]；每次只做一个 COM 操作。返回移动是否确实生效。"""
        ineffective = 0
        for k, dx, dy in moves:
            got = self._move_by(groups[k], dx, dy)
            report.moves += 1
            if got is not None and abs(got[0]) < 0.2 and abs(got[1]) < 0.2 and (abs(dx) > 2 or abs(dy) > 2):
                ineffective += 1
        return not (moves and ineffective == len(moves))

    def _apply_rects(self, targets, groups, actual, report, tol=0.75) -> bool:
        return self._apply_moves(compute_moves(targets, actual, tol), groups, report)

    def _atom_moves(self, plan, units, groups, frags_before, tol=0.75):
        """按"原子实际在哪"精确计算要移动的量。fragment 数对不上（有插入失败等）时返回 None。"""
        try:
            cents = fragment_centroids(self.port.export_cdxml())[frags_before:]
        except ChemDrawError:
            return None
        if len(cents) != len(units) or any(g is None for g in groups):
            return None
        moves = []
        for pl in plan.placed:
            c = pl.cell
            n = len(c.mol.atoms)
            ex = sum(c.dx + a.x for a in c.mol.atoms) / n
            ey = sum(c.dy + a.y for a in c.mol.atoms) / n
            dx, dy = ex - cents[pl.index][0], ey - cents[pl.index][1]
            if abs(dx) > tol or abs(dy) > tol:
                moves.append((pl.index, dx, dy))
        return moves

    # ------------------------------------------------------------ 主流程
    def draw(self, units: list[Unit], opts: RenderOptions) -> DrawReport:
        if not units:
            raise ValueError("没有要画的结构")
        t0 = time.monotonic()
        rep = DrawReport(expected=len(units))
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        before = self.port.export_cdxml()
        self.last_snapshot = before
        rep.snapshot = before
        rep.backup = self._backup(before)
        page_w, page_h = parse_page_size(before)
        existing = content_bounds(before)
        frags_before = count_fragments(before)
        before_is_empty = existing is None and frags_before == 0
        is_poster = _is_poster_cdxml(before) or before_is_empty
        before_frag_ids = set(_page_frag_ids(before))
        origin_y = None if existing is None else existing.bottom + 36.0
        plan = plan_grid([u.mol for u in units], page_w=page_w, page_h=page_h, cols=opts.columns, margin=MARGIN,
                         origin_y=origin_y, font_size=self.fs, uniform_rows=not opts.compact_rows)
        need_w = _needed_page_width(plan.content.right, page_w, is_poster=is_poster)
        need_h = plan.content.bottom + MARGIN
        if before_is_empty:
            self.port.set_poster_mode(need_w + 108.0, need_h + 108.0)
        # 根据排版内容所需的总宽高，自动扩展 ChemDraw 画布（空文档已切入 Poster 模式，消除灰色分页虚线）
        wp, hp = self.port.ensure_page_size(need_w, need_h)
        doc_page_w, doc_page_h = wp * page_w, hp * page_h
        rep.cols = plan.cols
        n = len(units)
        groups: list[int | None] = [None] * n

        # ---- 逐个插入（你能看到它们一个个出现）----
        for k, placed in enumerate(plan.placed):
            unit = units[placed.index]
            cdxml = unit_cdxml(placed, self.fs, self.native, style=getattr(opts, "style", None))
            try:
                res, mime, kind = self._insert_unit(unit, cdxml)
            except InsertFailed:
                if rep.drawn == 0:
                    raise LiveUnavailable("ChemDraw 没有接受任何一种插入格式") from None
                rep.warnings.append(f"“{unit.name}”未能插入")
                continue
            groups[placed.index] = res.group_index
            rep.drawn += 1
            rep.mime, rep.kind = mime, kind
            is_coord = _is_coord_template_unit(unit)
            if res.atoms_added != len(unit.mol.atoms) and not (is_coord and res.atoms_added >= len(unit.mol.atoms)):
                rep.warnings.append(f"“{unit.name}”插入的原子数 {res.atoms_added} 与预期 {len(unit.mol.atoms)} 不同")
            if res.group_index is None:
                rep.warnings.append(f"“{unit.name}”没有形成独立的组，无法单独校准位置")
            self._emit("drawn", index=k + 1, total=n, name=unit.name)
        if rep.kind != "cdxml":
            rep.warnings.append("ChemDraw 没有接受 CDXML 格式：结构已画出，但名称文字无法随结构插入。")

        # ---- 读回真实边界，修正位置 ----
        self._emit("fixing")
        expected = [None] * n
        for pl in plan.placed:
            expected[pl.index] = pl.rect
        actual = self._bounds(groups)
        if all(a is None for a in actual):
            rep.warnings.append("读不到 ChemDraw 里对象的边界，跳过位置校验。")
        else:
            moves = self._atom_moves(plan, units, groups, frags_before)
            if moves is None:                                         # 无法精确测量：退回外框比较（容差放宽，避免被文字宽度的估计误差带偏）
                ok = self._apply_rects([e if e is not None else a for e, a in zip(expected, actual)],
                                       groups, actual, rep, tol=6.0)
            else:
                ok = self._apply_moves(moves, groups, rep)
            if not ok:
                rep.warnings.append("移动对象没有生效：位置可能与预期不一致。")
            actual = self._bounds(groups)
            rep.passes = 1
            # ---- 重叠 / 出页：按真实尺寸重排 ----
            for _ in range(2):
                viol = find_violations(actual, doc_page_w, doc_page_h)
                if not fatal(viol):
                    break
                idx = [i for i in range(n) if actual[i] is not None]
                sizes = [(actual[i].width, actual[i].height) for i in idx]
                cols = opts.columns or choose_cols(len(idx), lambda c: pack_rects(
                    sizes, c, page_w=page_w, margin=MARGIN, origin_y=origin_y or MARGIN), page_w, page_h, MARGIN)
                repack = pack_rects(sizes, cols, page_w=page_w, margin=MARGIN, origin_y=origin_y or MARGIN)
                # 若重排后的内容超出当前页面，再次自动扩展页面
                re_wp, re_hp = self.port.ensure_page_size(
                    _needed_page_width(repack.content.right, page_w, is_poster=is_poster),
                    repack.content.bottom + MARGIN,
                )
                doc_page_w, doc_page_h = re_wp * page_w, re_hp * page_h
                targets = [None] * len(idx)
                for pl in repack.placed:
                    targets[pl.index] = pl.rect
                self._apply_rects(targets, [groups[i] for i in idx], [actual[i] for i in idx], rep)
                actual = self._bounds(groups)
                rep.passes += 1
            rep.violations = find_violations(actual, doc_page_w, doc_page_h)
            for v in rep.violations:
                if v["type"] == "overlap":
                    rep.warnings.append(f"“{units[v['a']].name}”与“{units[v['b']].name}”仍有重叠")
                elif v["type"] == "off_page_x":
                    rep.warnings.append(f"“{units[v['i']].name}”超出页面左右边界")

        # ---- 读回 ChemDraw 里的结构，与原始 SMILES 比对 ----
        self._emit("verifying")
        after_xml = ""
        try:
            after_xml = self.port.export_cdxml()
            rep.checks = self.checker(units, after_xml, frags_before)
        except ChemDrawError as e:
            rep.checks = [dict(status="unverified", detail=str(e)) for _ in units]
        if after_xml:
            rep.meta["canvas_fragment_ids"] = [i for i in _page_frag_ids(after_xml) if i not in before_frag_ids]
        self.port.clear_selection()
        self.port.bring_to_front()
        rep.elapsed = time.monotonic() - t0
        return rep

    # ------------------------------------------------------------ 化学反应式渐进式绘制
    def draw_reaction(
        self,
        scheme,
        opts: RenderOptions,
        *,
        ir_uid: str = "",
        entity_codes: list[str] | None = None,
        replace_target: dict | None = None,
    ) -> DrawReport:
        t0 = time.monotonic()
        rep = DrawReport(expected=0)
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        before = self.port.export_cdxml()
        self.last_snapshot = before
        rep.snapshot = before
        rep.backup = self._backup(before)
        page_w, page_h = parse_page_size(before)
        existing = content_bounds(before)
        frags_before = count_fragments(before)
        before_top_ids = set(_page_top_ids(before))
        before_frag_ids = set(_page_frag_ids(before))
        # 页面顶部规范定位，已有内容则在其下方 36pt，空文档则置顶 36pt (MARGIN)，杜绝上部留白
        origin_y = MARGIN if existing is None else existing.bottom + 36.0

        from ..reactions import plan_reaction_layout, reaction_drawn_units
        steps, full_cdxml, full_rect = plan_reaction_layout(
            scheme, page_w=page_w, page_h=page_h, origin_y=origin_y,
            style=getattr(opts, "style", None), font_size=self.fs, native_labels=self.native
        )
        if ir_uid:
            from ..memory import tag_cdxml_entities
            full_cdxml = tag_cdxml_entities(full_cdxml, ir_uid=ir_uid, kind="reaction", entity_codes=entity_codes)
        rep.expected = len(steps)

        if isinstance(replace_target, dict) and replace_target.get("ir_uid"):
            from ..memory import extract_canvas_ids, extract_ir_subdocument, replace_ir_block_in_cdxml
            rep_res = replace_ir_block_in_cdxml(
                before,
                full_cdxml,
                target_ir_uid=str(replace_target.get("ir_uid") or ""),
                fallback_group_ids=replace_target.get("group_ids"),
                fallback_bbox=replace_target.get("bbox"),
                margin=MARGIN,
            )
            if rep_res.replaced:
                new_bounds = content_bounds(rep_res.cdxml)
                if new_bounds is not None:
                    self.port.ensure_page_size(
                        _needed_page_width(new_bounds.right, page_w, is_poster=_is_poster_cdxml(before)),
                        new_bounds.bottom + MARGIN,
                    )
                self._emit("fixing")
                self.port.restore_snapshot(rep_res.cdxml)
                rep.drawn = len(steps)
                rep.mime, rep.kind = "text/xml", "cdxml"
                for k, step in enumerate(steps):
                    self._emit("drawn", index=k + 1, total=len(steps), name=step.name)
                self._emit("verifying")
                rxn_units = reaction_drawn_units(scheme)
                after_xml = ""
                try:
                    after_xml = self.port.export_cdxml()
                    sub_xml = extract_ir_subdocument(after_xml, ir_uid=ir_uid, group_ids=rep_res.new_group_ids)
                    rep.checks = self.checker(rxn_units, sub_xml or after_xml, 0)
                except ChemDrawError as e:
                    rep.checks = [dict(status="unverified", detail=str(e)) for _ in rxn_units]
                grp_ids, frag_ids, bbox = extract_canvas_ids(after_xml, ir_uid=ir_uid) if after_xml else ([], [], None)
                rep.meta = {
                    "ir_uid": ir_uid,
                    "replaced_in_place": True,
                    "replaced_from": str(replace_target.get("ir_uid") or ""),
                    "matched_by": rep_res.matched_by,
                    "canvas_group_ids": grp_ids or list(rep_res.new_group_ids),
                    "canvas_fragment_ids": frag_ids or list(rep_res.new_fragment_ids),
                    "bbox": bbox if bbox is not None else rep_res.new_bbox,
                    "final_cdxml": after_xml or rep_res.cdxml,
                }
                self.port.clear_selection()
                self.port.bring_to_front()
                rep.elapsed = time.monotonic() - t0
                return rep
            rep.warnings.append("未在当前画布中定位到原反应图块，已作为新图追加绘制。")

        before_is_empty = existing is None and frags_before == 0
        is_poster = _is_poster_cdxml(before) or before_is_empty
        need_w = _needed_page_width(
            max(full_rect.right, existing.right if existing else 0.0),
            page_w,
            is_poster=is_poster,
        )
        need_h = max(full_rect.bottom, existing.bottom if existing else 0.0) + MARGIN
        if before_is_empty:
            self.port.set_poster_mode(need_w + 108.0, need_h + 108.0)
        wp, hp = self.port.ensure_page_size(need_w, need_h)

        # 原子化一次性写入整套反应方程式（full_cdxml），仅使用 CDXML（禁止退化为单分子 molfile/smiles）
        try:
            res, mime, kind = self._insert_unit(None, full_cdxml, cdxml_only=True)
        except InsertFailed:
            raise LiveUnavailable("ChemDraw 没有接受反应式 CDXML 插入格式") from None
        rep.drawn = len(steps)
        rep.mime, rep.kind = mime, kind
        for k, step in enumerate(steps):
            self._emit("drawn", index=k + 1, total=len(steps), name=step.name)
        after_bounds = None
        if res.group_index is not None:
            actual = self.port.bounds_of(res.group_index)
            if actual is not None:
                dx = full_rect.cx - actual.cx
                dy = full_rect.cy - actual.cy
                if abs(dx) > 0.5 or abs(dy) > 0.5:
                    self._move_by(res.group_index, dx, dy)
                    rep.moves += 1
                after_bounds = self.port.bounds_of(res.group_index)
                if after_bounds is not None and after_bounds.left < MARGIN - 0.5:
                    self._move_by(res.group_index, MARGIN - after_bounds.left, 0.0)
                    rep.moves += 1
                    after_bounds = self.port.bounds_of(res.group_index)
                if after_bounds is not None:
                    real_w = max(need_w, _needed_page_width(after_bounds.right, page_w, is_poster=is_poster))
                    real_h = max(need_h, after_bounds.bottom + MARGIN)
                    if real_w > need_w + 0.5 or real_h > need_h + 0.5:
                        self.port.ensure_page_size(real_w, real_h)

        self._emit("fixing")
        self._emit("verifying")
        rxn_units = reaction_drawn_units(scheme)
        after_xml = ""
        meta = None
        try:
            after_xml = self.port.export_cdxml()
            meta = _collect_block_meta(
                after_xml,
                ir_uid=ir_uid,
                before_top_ids=before_top_ids,
                before_frag_ids=before_frag_ids,
                fallback_rect=after_bounds or full_rect,
            )
            rep.checks = _check_with_subdocument(
                self.checker,
                rxn_units,
                after_xml,
                ir_uid=ir_uid,
                group_ids=meta.get("canvas_group_ids"),
                frags_before=frags_before,
            )
        except ChemDrawError as e:
            rep.checks = [dict(status="unverified", detail=str(e)) for _ in rxn_units]
        if meta is None:
            meta = _collect_block_meta(
                after_xml,
                ir_uid=ir_uid,
                before_top_ids=before_top_ids,
                before_frag_ids=before_frag_ids,
                fallback_rect=after_bounds or full_rect,
            )
        rep.meta = meta
        self.port.clear_selection()
        self.port.bring_to_front()
        rep.elapsed = time.monotonic() - t0
        return rep

    # ------------------------------------------------------------ 底物拓展表整表原子写入
    def draw_scope(self, units: list[Unit], opts: RenderOptions, *, cols: int | None = None,
                   title: str = "", header_reaction=None,
                   highlight_substituents: bool = False,
                   highlight_color: str = "") -> DrawReport:
        if not units:
            raise ValueError("没有要画的底物")
        t0 = time.monotonic()
        rep = DrawReport(expected=len(units))
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        before = self.port.export_cdxml()
        self.last_snapshot = before
        rep.snapshot = before
        rep.backup = self._backup(before)
        page_w, page_h = parse_page_size(before)
        existing = content_bounds(before)
        frags_before = count_fragments(before)
        origin_y = MARGIN if existing is None else existing.bottom + 36.0

        from ..scope import build_scope_cdxml
        before_top_ids = set(_page_top_ids(before))
        before_frag_ids = set(_page_frag_ids(before))
        full_cdxml, plan = build_scope_cdxml(
            units,
            page_w=page_w,
            page_h=page_h,
            cols=cols,
            origin_y=origin_y,
            font_size=self.fs,
            native_labels=self.native,
            style=getattr(opts, "style", None),
            title=title,
            header_reaction=header_reaction,
            highlight_substituents=highlight_substituents,
            highlight_color=highlight_color,
        )
        rep.cols = plan.cols
        before_is_empty = existing is None and frags_before == 0
        is_poster = _is_poster_cdxml(before) or before_is_empty
        need_w = _needed_page_width(
            max(plan.content.right, existing.right if existing else 0.0),
            page_w,
            is_poster=is_poster,
        )
        need_h = max(plan.content.bottom, existing.bottom if existing else 0.0) + MARGIN
        if before_is_empty:
            self.port.set_poster_mode(need_w + 108.0, need_h + 108.0)
        self.port.ensure_page_size(need_w, need_h)

        try:
            res, mime, kind = self._insert_unit(None, full_cdxml, cdxml_only=True)
        except InsertFailed:
            raise LiveUnavailable("ChemDraw 没有接受底物拓展表 CDXML 插入格式") from None
        rep.drawn = len(units)
        rep.mime, rep.kind = mime, kind
        for k, u in enumerate(units):
            self._emit("drawn", index=k + 1, total=len(units), name=u.name)
        if res.group_index is not None:
            actual = self.port.bounds_of(res.group_index)
            if actual is not None:
                dx = plan.content.cx - actual.cx
                dy = plan.content.cy - actual.cy
                if abs(dx) > 0.5 or abs(dy) > 0.5:
                    self._move_by(res.group_index, dx, dy)
                    rep.moves += 1
                after_bounds = self.port.bounds_of(res.group_index)
                if after_bounds is not None and after_bounds.left < MARGIN - 0.5:
                    self._move_by(res.group_index, MARGIN - after_bounds.left, 0.0)
                    rep.moves += 1
                    after_bounds = self.port.bounds_of(res.group_index)
                if after_bounds is not None:
                    real_w = max(need_w, _needed_page_width(after_bounds.right, page_w, is_poster=is_poster))
                    real_h = max(need_h, after_bounds.bottom + MARGIN)
                    if real_w > need_w + 0.5 or real_h > need_h + 0.5:
                        self.port.ensure_page_size(real_w, real_h)

        self._emit("fixing")
        self._emit("verifying")
        check_units = list(units)
        if header_reaction is not None:
            from ..reactions import ReactionPathwayScheme, ReactionStepSpec, reaction_drawn_units

            hdr_scheme = (
                ReactionPathwayScheme(steps=[header_reaction])
                if isinstance(header_reaction, ReactionStepSpec)
                else header_reaction
            )
            check_units = reaction_drawn_units(hdr_scheme) + check_units
        after_xml = ""
        try:
            after_xml = self.port.export_cdxml()
            new_group_ids = [i for i in _page_top_ids(after_xml) if i not in before_top_ids]
            all_checks = _check_with_subdocument(
                self.checker,
                check_units,
                after_xml,
                group_ids=new_group_ids,
                frags_before=frags_before,
            )
            rep.checks = all_checks[-len(units):] if len(all_checks) >= len(units) else all_checks
        except ChemDrawError as e:
            rep.checks = [dict(status="unverified", detail=str(e)) for _ in units]
        if after_xml:
            rep.meta["canvas_fragment_ids"] = [i for i in _page_frag_ids(after_xml) if i not in before_frag_ids]
        self.port.clear_selection()
        self.port.bring_to_front()
        rep.elapsed = time.monotonic() - t0
        return rep

    # ------------------------------------------------------------ 催化循环单事务原子写入
    def draw_cycle(
        self,
        scheme,
        opts: RenderOptions,
        *,
        ir_uid: str = "",
        entity_codes: list[str] | None = None,
        replace_target: dict | None = None,
    ) -> DrawReport:
        """规划催化循环几何排版并以单顶层 <group> full_cdxml 原子化写入 ChemDraw。"""
        t0 = time.monotonic()
        all_nodes = getattr(scheme, "all_nodes", None)
        if all_nodes is None:
            all_nodes = list(scheme.nodes)
        rep = DrawReport(expected=len(all_nodes))
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        before = self.port.export_cdxml()
        self.last_snapshot = before
        rep.snapshot = before
        rep.backup = self._backup(before)
        page_w, page_h = parse_page_size(before)
        existing = content_bounds(before)
        frags_before = count_fragments(before)
        before_top_ids = set(_page_top_ids(before))
        before_frag_ids = set(_page_frag_ids(before))
        origin_y = MARGIN if existing is None else existing.bottom + 36.0

        from ..cycle import plan_catalytic_cycle
        layout = plan_catalytic_cycle(
            scheme,
            page_w=page_w,
            page_h=page_h,
            origin_y=origin_y,
            style=getattr(opts, "style", None),
            font_size=self.fs,
            native_labels=self.native,
        )
        effective_origin_y = origin_y
        # 追加绘制时防横跨单页水平分页虚线：若当前页剩余高度不足以完整容纳新图，自动推到下一页安全顶部
        if existing is not None and not replace_target and page_h > 2.0 * MARGIN:
            diag_h = layout.rect.height
            page_idx = int(origin_y // page_h)
            page_safe_bottom = (page_idx + 1) * page_h - MARGIN
            if diag_h <= (page_h - 2.0 * MARGIN) and (origin_y + diag_h) > page_safe_bottom:
                next_origin_y = (page_idx + 1) * page_h + MARGIN
                effective_origin_y = next_origin_y
                layout = plan_catalytic_cycle(
                    scheme,
                    page_w=page_w,
                    page_h=page_h,
                    origin_y=next_origin_y,
                    style=getattr(opts, "style", None),
                    font_size=self.fs,
                    native_labels=self.native,
                )
        rep.warnings.extend(layout.warnings)
        full_cdxml = layout.cdxml
        if ir_uid:
            from ..memory import tag_cdxml_entities
            full_cdxml = tag_cdxml_entities(full_cdxml, ir_uid=ir_uid, kind="cycle", entity_codes=entity_codes)

        if isinstance(replace_target, dict) and replace_target.get("ir_uid"):
            from ..memory import extract_canvas_ids, extract_ir_subdocument, replace_ir_block_in_cdxml
            rep_res = replace_ir_block_in_cdxml(
                before,
                full_cdxml,
                target_ir_uid=str(replace_target.get("ir_uid") or ""),
                fallback_group_ids=replace_target.get("group_ids"),
                fallback_bbox=replace_target.get("bbox"),
                margin=MARGIN,
            )
            if rep_res.replaced:
                new_bounds = content_bounds(rep_res.cdxml)
                if new_bounds is not None:
                    self.port.ensure_page_size(
                        _needed_page_width(new_bounds.right, page_w, is_poster=_is_poster_cdxml(before)),
                        new_bounds.bottom + MARGIN,
                    )
                self._emit("fixing")
                self.port.restore_snapshot(rep_res.cdxml)
                rep.drawn = len(all_nodes)
                rep.mime, rep.kind = "text/xml", "cdxml"
                for k, node in enumerate(all_nodes):
                    self._emit("drawn", index=k + 1, total=len(all_nodes), name=node.unit.name or node.outer_label)
                self._emit("verifying")
                after_xml = ""
                try:
                    after_xml = self.port.export_cdxml()
                    if layout.drawn_units:
                        sub_xml = extract_ir_subdocument(after_xml, ir_uid=ir_uid, group_ids=rep_res.new_group_ids)
                        rep.checks = self.checker(layout.drawn_units, sub_xml or after_xml, 0)
                except ChemDrawError as e:
                    if layout.drawn_units:
                        rep.checks = [dict(status="unverified", detail=str(e)) for _ in layout.drawn_units]
                grp_ids, frag_ids, bbox = extract_canvas_ids(after_xml, ir_uid=ir_uid) if after_xml else ([], [], None)
                rep.meta = {
                    "node_count": len(all_nodes),
                    "is_dual": bool(getattr(scheme, "is_dual", False)),
                    "direction": scheme.direction,
                    "radius": layout.radius,
                    "warnings": list(layout.warnings),
                    "ir_uid": ir_uid,
                    "replaced_in_place": True,
                    "replaced_from": str(replace_target.get("ir_uid") or ""),
                    "matched_by": rep_res.matched_by,
                    "canvas_group_ids": grp_ids or list(rep_res.new_group_ids),
                    "canvas_fragment_ids": frag_ids or list(rep_res.new_fragment_ids),
                    "bbox": bbox if bbox is not None else rep_res.new_bbox,
                    "final_cdxml": after_xml or rep_res.cdxml,
                }
                self.port.clear_selection()
                self.port.bring_to_front()
                rep.elapsed = time.monotonic() - t0
                return rep
            rep.warnings.append("未在当前画布中定位到原催化循环图块，已作为新图追加绘制。")

        before_is_empty = existing is None and frags_before == 0
        is_poster = _is_poster_cdxml(before) or before_is_empty
        need_w = _needed_page_width(
            max(layout.rect.right, existing.right if existing else 0.0),
            page_w,
            is_poster=is_poster,
        )
        need_h = max(layout.rect.bottom, existing.bottom if existing else 0.0) + MARGIN
        if before_is_empty:
            self.port.set_poster_mode(need_w + 108.0, need_h + 108.0)
        self.port.ensure_page_size(need_w, need_h)

        try:
            res, mime, kind = self._insert_unit(None, full_cdxml, cdxml_only=True)
        except InsertFailed:
            raise LiveUnavailable("ChemDraw 没有接受催化循环 CDXML 插入格式") from None

        rep.drawn = len(all_nodes)
        rep.mime, rep.kind = mime, kind
        for k, node in enumerate(all_nodes):
            self._emit("drawn", index=k + 1, total=len(all_nodes), name=node.unit.name or node.outer_label)

        after_bounds = None
        if res.group_index is not None:
            actual = self.port.bounds_of(res.group_index)
            if actual is not None:
                dx = layout.rect.cx - actual.cx
                dy = layout.rect.cy - actual.cy
                if abs(dx) > 0.5 or abs(dy) > 0.5:
                    self._move_by(res.group_index, dx, dy)
                    rep.moves += 1
                after_bounds = self.port.bounds_of(res.group_index)
                if after_bounds is not None:
                    min_top = max(MARGIN, effective_origin_y)
                    fix_dx = (MARGIN - after_bounds.left) if after_bounds.left < MARGIN - 0.5 else 0.0
                    fix_dy = (min_top - after_bounds.top) if after_bounds.top < min_top - 0.5 else 0.0
                    if fix_dx > 0.0 or fix_dy > 0.0:
                        self._move_by(res.group_index, fix_dx, fix_dy)
                        rep.moves += 1
                        after_bounds = self.port.bounds_of(res.group_index)
                if after_bounds is not None:
                    real_w = max(need_w, _needed_page_width(after_bounds.right, page_w, is_poster=is_poster))
                    real_h = max(need_h, after_bounds.bottom + MARGIN)
                    if real_w > need_w + 0.5 or real_h > need_h + 0.5:
                        self.port.ensure_page_size(real_w, real_h)

        self._emit("fixing")
        self._emit("verifying")
        after_xml = ""
        meta = None
        try:
            after_xml = self.port.export_cdxml()
            meta = _collect_block_meta(
                after_xml,
                ir_uid=ir_uid,
                before_top_ids=before_top_ids,
                before_frag_ids=before_frag_ids,
                fallback_rect=after_bounds or layout.rect,
            )
            if layout.drawn_units:
                rep.checks = _check_with_subdocument(
                    self.checker,
                    layout.drawn_units,
                    after_xml,
                    ir_uid=ir_uid,
                    group_ids=meta.get("canvas_group_ids"),
                    frags_before=frags_before,
                )
        except ChemDrawError as e:
            if layout.drawn_units:
                rep.checks = [dict(status="unverified", detail=str(e)) for _ in layout.drawn_units]
        if meta is None:
            meta = _collect_block_meta(
                after_xml,
                ir_uid=ir_uid,
                before_top_ids=before_top_ids,
                before_frag_ids=before_frag_ids,
                fallback_rect=after_bounds or layout.rect,
            )
        meta.update({
            "node_count": len(all_nodes),
            "is_dual": bool(getattr(scheme, "is_dual", False)),
            "direction": scheme.direction,
            "radius": layout.radius,
            "warnings": list(layout.warnings),
        })
        rep.meta = meta
        self.port.clear_selection()
        self.port.bring_to_front()
        rep.elapsed = time.monotonic() - t0
        return rep

    # ------------------------------------------------------------ 反应机理与基元步排版
    def draw_mechanism(
        self,
        scheme,
        opts: RenderOptions,
        *,
        ir_uid: str = "",
        entity_codes: list[str] | None = None,
        replace_target: dict | None = None,
    ) -> DrawReport:
        """规划反应机理原语与基元步布局并以单顶层 <group> full_cdxml 原子化写入 ChemDraw。"""
        t0 = time.monotonic()
        rep = DrawReport(expected=len(scheme.stages))
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        before = self.port.export_cdxml()
        self.last_snapshot = before
        rep.snapshot = before
        rep.backup = self._backup(before)
        page_w, page_h = parse_page_size(before)
        doc_bl = parse_doc_bond_length(before)
        is_replace = isinstance(replace_target, dict) and bool(replace_target.get("ir_uid"))
        existing = content_bounds(before)
        frags_before = count_fragments(before)
        before_top_ids = set(_page_top_ids(before))
        before_frag_ids = set(_page_frag_ids(before))
        origin_y = MARGIN if existing is None else existing.bottom + 36.0

        from ..mechanism import plan_mechanism_layout, snap_origin_y_away_from_page_break
        start_id = 400
        if existing is not None and before:
            try:
                import xml.etree.ElementTree as _ET
                from ..style_apply import extract_xml_header, max_numeric_id

                _, _bbody = extract_xml_header(before)
                if _bbody.strip():
                    start_id = max(400, max_numeric_id(_ET.fromstring(_bbody)) + 50)
            except Exception:
                start_id = 400
        layout = plan_mechanism_layout(
            scheme,
            page_w=page_w,
            page_h=page_h,
            origin_y=origin_y,
            style=getattr(opts, "style", None),
            font_size=self.fs,
            native_labels=self.native,
            doc_bond_length=(doc_bl if existing is not None else None),
            snap_page_break=not is_replace,
            start_id=start_id,
        )
        rep.warnings.extend(layout.warnings)
        full_cdxml = layout.cdxml
        if ir_uid:
            from ..memory import tag_cdxml_entities
            full_cdxml = tag_cdxml_entities(full_cdxml, ir_uid=ir_uid, kind="mechanism", entity_codes=entity_codes)

        check_fn = mechanism_checker if self.checker is default_checker else self.checker

        if isinstance(replace_target, dict) and replace_target.get("ir_uid"):
            from ..memory import extract_canvas_ids, extract_ir_subdocument, replace_ir_block_in_cdxml
            rep_res = replace_ir_block_in_cdxml(
                before,
                full_cdxml,
                target_ir_uid=str(replace_target.get("ir_uid") or ""),
                fallback_group_ids=replace_target.get("group_ids"),
                fallback_bbox=replace_target.get("bbox"),
                margin=MARGIN,
            )
            if rep_res.replaced:
                new_bounds = content_bounds(rep_res.cdxml)
                if new_bounds is not None:
                    self.port.ensure_page_size(
                        _needed_page_width(new_bounds.right, page_w, is_poster=_is_poster_cdxml(before)),
                        new_bounds.bottom + MARGIN,
                    )
                self._emit("fixing")
                self.port.restore_snapshot(rep_res.cdxml)
                rep.drawn = len(scheme.stages)
                rep.mime, rep.kind = "text/xml", "cdxml"
                for k, st in enumerate(scheme.stages):
                    self._emit("drawn", index=k + 1, total=len(scheme.stages), name=st.label or st.id)
                self._emit("verifying")
                after_xml = ""
                try:
                    after_xml = self.port.export_cdxml()
                    if layout.drawn_units:
                        sub_xml = extract_ir_subdocument(after_xml, ir_uid=ir_uid, group_ids=rep_res.new_group_ids)
                        rep.checks = check_fn(layout.drawn_units, sub_xml or after_xml, 0)
                except ChemDrawError as e:
                    if layout.drawn_units:
                        rep.checks = [dict(status="unverified", detail=str(e)) for _ in layout.drawn_units]
                grp_ids, frag_ids, bbox = extract_canvas_ids(after_xml, ir_uid=ir_uid) if after_xml else ([], [], None)
                rep.meta = {
                    "stage_count": len(scheme.stages),
                    "layout_mode": layout.layout_mode,
                    "warnings": list(layout.warnings),
                    "ir_uid": ir_uid,
                    "replaced_in_place": True,
                    "replaced_from": str(replace_target.get("ir_uid") or ""),
                    "matched_by": rep_res.matched_by,
                    "canvas_group_ids": grp_ids or list(rep_res.new_group_ids),
                    "canvas_fragment_ids": frag_ids or list(rep_res.new_fragment_ids),
                    "bbox": bbox if bbox is not None else rep_res.new_bbox,
                    "final_cdxml": after_xml or rep_res.cdxml,
                }
                self.port.clear_selection()
                self.port.bring_to_front()
                rep.elapsed = time.monotonic() - t0
                return rep
            rep.warnings.append("未在当前画布中定位到原机理图块，已作为新图追加绘制。")

        before_is_empty = existing is None and frags_before == 0
        is_poster = _is_poster_cdxml(before) or before_is_empty
        need_w = _needed_page_width(
            max(layout.rect.right, existing.right if existing else 0.0),
            page_w,
            is_poster=is_poster,
        )
        need_h = max(layout.rect.bottom, existing.bottom if existing else 0.0) + MARGIN
        if before_is_empty:
            self.port.set_poster_mode(need_w + 108.0, need_h + 108.0)
        self.port.ensure_page_size(need_w, need_h)

        try:
            res, mime, kind = self._insert_unit(None, full_cdxml, cdxml_only=True)
        except InsertFailed:
            raise LiveUnavailable("ChemDraw 没有接受机理 CDXML 插入格式") from None

        rep.drawn = len(scheme.stages)
        rep.mime, rep.kind = mime, kind
        for k, st in enumerate(scheme.stages):
            self._emit("drawn", index=k + 1, total=len(scheme.stages), name=st.label or st.id)

        after_bounds = None
        if res.group_index is not None:
            actual = self.port.bounds_of(res.group_index)
            if actual is not None:
                target_cx = layout.rect.cx
                min_left = MARGIN
                if actual.width <= page_w - 24.0:
                    if actual.width <= page_w - 54.0:
                        min_left = MARGIN
                        target_left = max(MARGIN, min((page_w - actual.width) / 2.0, page_w - 18.0 - actual.width))
                    else:
                        min_left = 18.0 if actual.width <= page_w - 36.0 else max(12.0, (page_w - actual.width) / 2.0)
                        target_left = max(min_left, min((page_w - actual.width) / 2.0, page_w - min_left - actual.width))
                    target_cx = target_left + actual.width / 2.0
                dx = target_cx - actual.cx
                dy = layout.rect.top - actual.top
                if abs(dx) > 0.5 or abs(dy) > 0.5:
                    self._move_by(res.group_index, dx, dy)
                    rep.moves += 1
                after_bounds = self.port.bounds_of(res.group_index)
                if after_bounds is not None and after_bounds.left < min_left - 0.5:
                    self._move_by(res.group_index, min_left - after_bounds.left, 0.0)
                    rep.moves += 1
                    after_bounds = self.port.bounds_of(res.group_index)
                if not is_replace and after_bounds is not None:
                    snapped_y = snap_origin_y_away_from_page_break(
                        after_bounds.top, after_bounds.height, page_h, MARGIN
                    )
                    if snapped_y > after_bounds.top + 0.5:
                        self._move_by(res.group_index, 0.0, snapped_y - after_bounds.top)
                        rep.moves += 1
                        after_bounds = self.port.bounds_of(res.group_index)
                if after_bounds is not None:
                    real_w = max(need_w, _needed_page_width(after_bounds.right, page_w, is_poster=is_poster))
                    real_h = max(need_h, after_bounds.bottom + MARGIN)
                    if real_w > need_w + 0.5 or real_h > need_h + 0.5:
                        self.port.ensure_page_size(real_w, real_h)

        self._emit("fixing")
        self._emit("verifying")
        after_xml = ""
        meta = None
        try:
            after_xml = self.port.export_cdxml()
            if existing is not None and after_xml:
                corrupt_reason = _detect_append_group_corruption(before, after_xml, full_cdxml)
                if corrupt_reason:
                    _LOG.warning(
                        "检测到机理图追加存在串组/散落异常 (%s)，启用原子 CDXML 合并自愈",
                        corrupt_reason,
                    )
                    from ..memory import append_ir_block_to_cdxml
                    from ..model import Rect

                    app_res = append_ir_block_to_cdxml(
                        before,
                        full_cdxml,
                        target_top=origin_y,
                        target_cx=layout.rect.cx,
                        margin=MARGIN,
                        page_w=page_w,
                        page_h=page_h,
                    )
                    if app_res.appended:
                        healed_bounds = content_bounds(app_res.cdxml)
                        if healed_bounds is not None:
                            self.port.ensure_page_size(
                                max(need_w, _needed_page_width(healed_bounds.right, page_w, is_poster=_is_poster_cdxml(before))),
                                max(need_h, healed_bounds.bottom + MARGIN),
                            )
                        self.port.restore_snapshot(app_res.cdxml)
                        after_xml = self.port.export_cdxml()
                        if app_res.new_bbox is not None:
                            after_bounds = Rect(*app_res.new_bbox)
            meta = _collect_block_meta(
                after_xml,
                ir_uid=ir_uid,
                before_top_ids=before_top_ids,
                before_frag_ids=before_frag_ids,
                fallback_rect=after_bounds or layout.rect,
            )
            if layout.drawn_units:
                rep.checks = _check_with_subdocument(
                    check_fn,
                    layout.drawn_units,
                    after_xml,
                    ir_uid=ir_uid,
                    group_ids=meta.get("canvas_group_ids"),
                    frags_before=frags_before,
                )
        except ChemDrawError as e:
            if layout.drawn_units:
                rep.checks = [dict(status="unverified", detail=str(e)) for _ in layout.drawn_units]
        if meta is None:
            meta = _collect_block_meta(
                after_xml,
                ir_uid=ir_uid,
                before_top_ids=before_top_ids,
                before_frag_ids=before_frag_ids,
                fallback_rect=after_bounds or layout.rect,
            )
        meta.update({
            "stage_count": len(scheme.stages),
            "layout_mode": layout.layout_mode,
            "warnings": list(layout.warnings),
        })
        rep.meta = meta
        self.port.clear_selection()
        self.port.bring_to_front()
        rep.elapsed = time.monotonic() - t0
        return rep

    # ------------------------------------------------------------ 原地期刊样式规范化
    def apply_style(self, ir, preset) -> DrawReport:
        """导出当前文档并按期刊预设做 CDXML DOM 局部/全局规范化，再通过 restore_snapshot 原子写回。"""
        from ..style_apply import apply_style_to_cdxml, has_drawable_content

        t0 = time.monotonic()
        rep = DrawReport(mode="live", kind="style", expected=0)
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        before = self.port.export_cdxml()
        if not has_drawable_content(before):
            rep.warnings.append("当前画布为空，没有可规范化的对象。")
            rep.elapsed = time.monotonic() - t0
            return rep

        sel_xml = None
        if getattr(ir, "scope", "auto") in ("auto", "selection"):
            sel_xml = self.port.get_selection_cdxml()
            if ir.scope == "selection" and not sel_xml:
                rep.warnings.append("当前未检测到选区，请先在 ChemDraw 中选中对象，或直接要求规范化全画布。")
                rep.elapsed = time.monotonic() - t0
                return rep

        styled = apply_style_to_cdxml(
            before,
            preset,
            selection_cdxml=sel_xml,
            scope=getattr(ir, "scope", "auto"),
            align=bool(getattr(ir, "align", True)),
            format_formulas=bool(getattr(ir, "format_formulas", True)),
            reset_all_text=bool(getattr(ir, "reset_all_text", False)),
        )
        if getattr(ir, "scope", "auto") == "selection" and (
            styled.scope_applied != "selection" or (styled.fragments_styled == 0 and styled.texts_styled == 0)
        ):
            rep.warnings.extend(styled.warnings or ["未在当前画布中匹配到选中对象。"])
            rep.elapsed = time.monotonic() - t0
            return rep

        self.last_snapshot = before
        rep.snapshot = before
        rep.backup = self._backup(before)
        new_bounds = content_bounds(styled.cdxml)
        if new_bounds is not None:
            pw_cur, _ = parse_page_size(before)
            self.port.ensure_page_size(
                _needed_page_width(new_bounds.right, pw_cur, is_poster=_is_poster_cdxml(before)),
                new_bounds.bottom + MARGIN,
            )
        self._emit("fixing")
        self.port.restore_snapshot(styled.cdxml)
        self.port.clear_selection()
        self.port.bring_to_front()

        total_items = styled.fragments_styled + styled.texts_styled
        rep.drawn = max(1, total_items)
        rep.expected = rep.drawn
        rep.warnings.extend(styled.warnings)
        rep.meta = {
            "scope_applied": styled.scope_applied,
            "style_name": preset.name,
            "fragments_styled": styled.fragments_styled,
            "texts_styled": styled.texts_styled,
            "formulas_formatted": styled.formulas_formatted,
            "titles_preserved": styled.titles_preserved,
            "arrows_adjusted": styled.arrows_adjusted,
            "rows_aligned": styled.rows_aligned,
            "styled_cdxml": styled.cdxml,
        }
        rep.elapsed = time.monotonic() - t0
        return rep

    # ------------------------------------------------------------ 化学合理性自检与一键修复
    def lint_chemistry(self, ir) -> DrawReport:
        """导出当前文档做化学合理性自检；仅当 fix=True 且存在确定性安全修复项时原子写回。"""
        from ..linter import apply_safe_fixes, format_lint_report, lint_cdxml
        from ..style_apply import has_drawable_content

        t0 = time.monotonic()
        rep = DrawReport(mode="live", kind="lint", expected=0)
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        before = self.port.export_cdxml()
        if not has_drawable_content(before):
            rep.warnings.append("当前画布为空，没有可检查的结构。")
            rep.elapsed = time.monotonic() - t0
            return rep

        scope = getattr(ir, "scope", "auto")
        sel_xml = None
        if scope in ("auto", "selection"):
            sel_xml = self.port.get_selection_cdxml()
            if scope == "selection" and not sel_xml:
                rep.warnings.append("当前未检测到选区，请先在 ChemDraw 中选中对象，或直接要求检查全画布。")
                rep.elapsed = time.monotonic() - t0
                return rep

        rules = getattr(ir, "rules", None)
        close_tol = float(getattr(ir, "close_tol", 3.5))
        fix_requested = bool(getattr(ir, "fix", False))
        lint_style = getattr(ir, "style", "") or None
        check_balance = bool(getattr(ir, "check_balance", False))

        lint_rep = lint_cdxml(
            before,
            selection_cdxml=sel_xml,
            scope=scope,
            rules=rules,
            close_tol=close_tol,
            style=lint_style,
            check_balance=check_balance,
        )
        if scope == "selection" and lint_rep.scope_applied != "selection":
            rep.warnings.extend(lint_rep.warnings or ["未在当前画布中匹配到选中对象。"])
            rep.elapsed = time.monotonic() - t0
            return rep
        if lint_rep.warnings and not lint_rep.issues:
            rep.warnings.extend(lint_rep.warnings)
            rep.elapsed = time.monotonic() - t0
            return rep

        if fix_requested and lint_rep.fixable_count > 0:
            lint_rep = apply_safe_fixes(
                before,
                lint_rep,
                selection_cdxml=sel_xml,
                scope=scope,
                rules=rules,
                close_tol=close_tol,
                style=lint_style,
                check_balance=check_balance,
            )

        if lint_rep.fixed > 0:
            self.last_snapshot = before
            rep.snapshot = before
            rep.backup = self._backup(before)
            self._emit("fixing")
            self.port.restore_snapshot(lint_rep.cdxml)
            self.port.clear_selection()
            self.port.bring_to_front()
            rep.drawn = lint_rep.fixed
            rep.expected = lint_rep.fixed

        report_text = format_lint_report(lint_rep, fixed_requested=fix_requested)
        rep.warnings.extend(lint_rep.warnings)
        rep.meta = {
            "scope_applied": lint_rep.scope_applied,
            "fix_requested": fix_requested,
            "fixed": lint_rep.fixed,
            "fixed_details": list(lint_rep.fixed_details),
            "issues": [i.to_dict() for i in lint_rep.issues],
            "error_count": lint_rep.error_count,
            "warning_count": lint_rep.warning_count,
            "fixable_count": lint_rep.fixable_count,
            "report_text": report_text,
            "fixed_cdxml": lint_rep.cdxml if lint_rep.fixed > 0 else "",
        }
        rep.elapsed = time.monotonic() - t0
        return rep

    # ------------------------------------------------------------ SI 理化性质一键标注
    def annotate_properties(self, ir) -> DrawReport:
        """导出当前文档并计算 SI 理化性质，可选原子写回带防重标签的标注块。"""
        from ..properties import annotate_cdxml
        from ..style_apply import has_drawable_content

        t0 = time.monotonic()
        rep = DrawReport(mode="live", kind="properties", expected=0)
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        before = self.port.export_cdxml()
        if not has_drawable_content(before):
            rep.warnings.append("当前画布为空，没有可标注的结构。")
            rep.elapsed = time.monotonic() - t0
            return rep

        scope = getattr(ir, "scope", "auto")
        sel_xml = None
        if scope in ("auto", "selection"):
            sel_xml = self.port.get_selection_cdxml()
            if scope == "selection" and not sel_xml:
                rep.warnings.append("当前未检测到选区，请先在 ChemDraw 中选中对象，或直接要求标注全画布。")
                rep.elapsed = time.monotonic() - t0
                return rep

        prop_rep = annotate_cdxml(before, ir, selection_cdxml=sel_xml)
        if scope == "selection" and prop_rep.scope_applied != "selection":
            rep.warnings.extend(prop_rep.warnings or ["未在当前画布中匹配到选中对象。"])
            rep.elapsed = time.monotonic() - t0
            return rep

        changed = bool(getattr(ir, "annotate", True)) and (prop_rep.annotated > 0 or prop_rep.replaced > 0)
        if changed:
            self.last_snapshot = before
            rep.snapshot = before
            rep.backup = self._backup(before)
            new_bounds = content_bounds(prop_rep.cdxml)
            if new_bounds is not None:
                pw_cur, _ = parse_page_size(before)
                self.port.ensure_page_size(_needed_page_width(new_bounds.right, pw_cur), new_bounds.bottom + MARGIN)
            self._emit("fixing")
            self.port.restore_snapshot(prop_rep.cdxml)
            self.port.clear_selection()
            self.port.bring_to_front()
            rep.drawn = prop_rep.annotated + prop_rep.replaced
            rep.expected = rep.drawn

        rep.warnings.extend(prop_rep.warnings)
        for sk in prop_rep.skipped:
            rep.warnings.append(f"Fragment {sk.frag_id}: {sk.reason}")

        summary_parts = [f"共计算 {len(prop_rep.results)} 个结构"]
        if prop_rep.annotated:
            summary_parts.append(f"新增标注 {prop_rep.annotated} 个")
        if prop_rep.replaced:
            summary_parts.append(f"原地更新 {prop_rep.replaced} 个")
        if prop_rep.skipped:
            summary_parts.append(f"跳过 {len(prop_rep.skipped)} 个")
        summary_line = "，".join(summary_parts) + "。"
        report_text = summary_line
        if prop_rep.markdown_table:
            report_text = summary_line + "\n\n" + prop_rep.markdown_table

        rep.meta = {
            "scope_applied": prop_rep.scope_applied,
            "annotated": prop_rep.annotated,
            "replaced": prop_rep.replaced,
            "total_computed": len(prop_rep.results),
            "skipped_count": len(prop_rep.skipped),
            "skipped": [s.to_dict() for s in prop_rep.skipped],
            "results": [r.to_dict() for r in prop_rep.results],
            "markdown_table": prop_rep.markdown_table,
            "report_text": report_text,
            "annotated_cdxml": prop_rep.cdxml if changed else "",
        }
        rep.elapsed = time.monotonic() - t0
        return rep

    def export_structures(self, ir) -> DrawReport:
        """只读导出当前文档或选区结构为 SMILES/InChI/InChIKey/IUPAC/SVG/PNG/MOL/SDF/XYZ。"""
        from ..io_bridge import export_from_cdxml, format_export_report
        from ..style_apply import extract_selection_ids, has_drawable_content

        t0 = time.monotonic()
        rep = DrawReport(mode="live", kind="export", expected=0)
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        xml = self.port.export_cdxml()
        if not has_drawable_content(xml):
            rep.warnings.append("当前画布为空，没有可导出的结构。")
            rep.elapsed = time.monotonic() - t0
            return rep

        scope = getattr(ir, "scope", "auto")
        scope_ids: set[str] | None = None
        if scope in ("auto", "selection"):
            sel_xml = self.port.get_selection_cdxml()
            if scope == "selection" and not sel_xml:
                rep.warnings.append("当前未检测到选区，请先在 ChemDraw 中选中对象，或指定导出全画布。")
                rep.elapsed = time.monotonic() - t0
                return rep
            if sel_xml:
                sel_ids = extract_selection_ids(sel_xml)
                if sel_ids:
                    scope_ids = sel_ids
                elif scope == "selection":
                    rep.warnings.append("未能识别选区中的对象 ID，请重新选择后再试。")
                    rep.elapsed = time.monotonic() - t0
                    return rep

        exp_rep = export_from_cdxml(xml, ir, scope_ids=scope_ids)
        rep.warnings.extend(exp_rep.warnings)
        for lbl, reason in exp_rep.skipped:
            rep.warnings.append(f"{lbl}: {reason}")
        rep.drawn = len(exp_rep.entries)
        rep.expected = rep.drawn
        rep.meta = {
            "export_report": exp_rep,
            "report_text": format_export_report(exp_rep, getattr(ir, "formats", None)),
            "exported_count": len(exp_rep.entries),
            "skipped_count": len(exp_rep.skipped),
            "out_dir": exp_rep.out_dir,
        }
        rep.elapsed = time.monotonic() - t0
        return rep

    # ------------------------------------------------------------ 对话式原地差量局部微调
    def patch_canvas(self, edit_ir, *, resolver=None) -> DrawReport:
        """导出当前文档，按选区或条件执行差量 DOM Patch；多候选时中止写回并请求确认。"""
        from ..patcher import apply_patch_to_cdxml
        from ..style_apply import has_drawable_content

        t0 = time.monotonic()
        rep = DrawReport(mode="live", kind="edit", expected=0)
        self._emit("attach")
        self.port.attach()
        rep.document = self.port.ensure_document()
        before = self.port.export_cdxml()
        if not has_drawable_content(before):
            rep.warnings.append("当前画布为空，没有可局部修改的对象。")
            rep.elapsed = time.monotonic() - t0
            return rep

        sel_xml = None
        if getattr(edit_ir, "use_selection", True):
            sel_xml = self.port.get_selection_cdxml()

        patch_rep = apply_patch_to_cdxml(
            before,
            edit_ir,
            selection_cdxml=sel_xml,
            native_labels=self.native,
            font_size=self.fs,
            resolver=resolver,
        )
        if patch_rep.needs_confirmation:
            rep.warnings.extend(patch_rep.warnings)
            rep.meta = {
                "needs_confirmation": True,
                "confirmation_prompt": patch_rep.confirmation_prompt,
                "candidates": [c.to_dict() for c in patch_rep.candidates],
                "applied": 0,
            }
            rep.elapsed = time.monotonic() - t0
            return rep

        if patch_rep.applied == 0:
            rep.warnings.extend(patch_rep.warnings or ["未执行任何局部修改。"])
            rep.meta = {"applied": 0}
            rep.elapsed = time.monotonic() - t0
            return rep

        self.last_snapshot = before
        rep.snapshot = before
        rep.backup = self._backup(before)
        new_bounds = content_bounds(patch_rep.cdxml)
        if new_bounds is not None:
            pw_cur, _ = parse_page_size(before)
            self.port.ensure_page_size(
                _needed_page_width(new_bounds.right, pw_cur, is_poster=_is_poster_cdxml(before)),
                new_bounds.bottom + MARGIN,
            )
        self._emit("fixing")
        self.port.restore_snapshot(patch_rep.cdxml)
        self.port.clear_selection()
        self.port.bring_to_front()

        rep.drawn = patch_rep.applied
        rep.expected = patch_rep.applied
        rep.warnings.extend(patch_rep.warnings)
        rep.meta = {
            "applied": patch_rep.applied,
            "operations_applied": list(patch_rep.operations_applied),
            "changed_ids": list(patch_rep.changed_ids),
            "patched_cdxml": patch_rep.cdxml,
            "needs_confirmation": False,
        }
        rep.elapsed = time.monotonic() - t0
        return rep

    # ------------------------------------------------------------ 备份
    def _backup(self, cdxml: str) -> str | None:
        """操作前备份（ChemDraw 的撤销对 COM 发起的编辑无效）。只在文档里已有内容时才备份。"""
        if not self.backup_dir or content_bounds(cdxml) is None:
            return None
        try:
            d = pathlib.Path(self.backup_dir)
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"backup_{datetime.datetime.now():%Y%m%d_%H%M%S}.cdxml"
            p.write_text(cdxml, encoding="utf-8")
            return str(p)
        except OSError:
            return None
