"""诊断：在装了 ChemDraw 的 Windows 机器上运行，弄清这台机器上 ChemDraw 的真实行为，写成 JSON 报告。

    python -m chemchat.diagnose

它会（在你确认后）往当前文档插入一个很小的测试结构（乙醇，带标注文字），依次测试：
  · 连得上哪个 ProgID、ChemDraw 版本、当前文档
  · 能读出文档内容吗（页面大小、已有内容边界）
  · 哪种插入格式真的有效（ChemDraw 对错误的格式会"成功"返回但什么也不插）
  · 插入后位置是否被保留（还是被挪到视图中央）
  · 能读到对象的外框吗；Move 是否生效、方向是否与预期一致
报告里没有任何你的文档内容。把报告发给开发者，就能把适配器调准。"""
from __future__ import annotations
import html
import json
import pathlib
import platform
import re
import sys
import xml.etree.ElementTree as ET

from .cdxml_read import content_bounds, count_fragments, fragment_centroids, parse_page_size
from .driver.payload import escape_non_ascii_xml, strip_xml_header, unit_cdxml
from .driver.port import ChemDrawError
from .driver.session import DrawSession
from .model import Atom2D, Bond2D, Mol2D
from .placement import pack_grid
from .prepare import Unit
from .style_apply import extract_xml_header

PROBE_NAME = "ChemChat 诊断"


def probe_unit() -> Unit:
    at = [Atom2D(6, "C", 0.0, 0.0, 3), Atom2D(6, "C", 12.47, -7.2, 2), Atom2D(8, "O", 24.94, 0.0, 1)]
    bd = [Bond2D(0, 1), Bond2D(1, 2)]
    return Unit(Mol2D(at, bd, name=PROBE_NAME), smiles="CCO", formula="C2H6O")


def make_cdxml_variants(cdxml: str, english_name: str = "Ethanol") -> list[tuple[str, str]]:
    """生成不同的 CDXML 格式变体用于诊断测试。"""
    variants = []
    # 1. no_doctype: 去掉 <!DOCTYPE ...>
    no_doctype = re.sub(r'<!DOCTYPE[^>]+>\n?', '', cdxml)
    variants.append(("no_doctype", no_doctype))

    # 2. no_page: 去掉 <page ...> 和 </page>
    no_page = re.sub(r'<page\b[^>]*>\s*', '', cdxml)
    no_page = re.sub(r'</page>\s*', '', no_page)
    variants.append(("no_page", no_page))

    # 3. no_page_no_doctype: 既无 DOCTYPE 也无 <page>
    no_page_no_doctype = re.sub(r'<!DOCTYPE[^>]+>\n?', '', no_page)
    variants.append(("no_page_no_doctype", no_page_no_doctype))

    # 4. no_decl_no_doctype: 去掉 <?xml ...?> 和 <!DOCTYPE ...>
    no_decl = re.sub(r'<\?xml[^>]+>\n?', '', no_doctype)
    variants.append(("no_decl_no_doctype", no_decl))

    # 5. ascii_caption: 纯英文字符，避免任何 CJK 编码问题
    ascii_xml = cdxml.replace(f'>{PROBE_NAME}<', f'>{english_name}<')
    ascii_xml = ascii_xml.replace(f'>{escape_non_ascii_xml(PROBE_NAME)}<', f'>{english_name}<')
    variants.append(("ascii_caption", ascii_xml))

    # 6. no_caption: 纯结构，不带 <t> 文本
    no_caption = re.sub(r'<t\b[^>]*>.*?</t>', '', cdxml, flags=re.DOTALL)
    variants.append(("no_caption", no_caption))

    return variants


def objecttag_probe_cdxml() -> str:
    """生成用于检测 ChemDraw COM 插入-导出往返是否保留 <objecttag> 的最小探针 CDXML。"""
    return (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
        '<CDXML CreationProgram="ChemChat" BondLength="14.40" LineWidth="0.60" BoldWidth="2.00" '
        'MarginWidth="1.60" HashSpacing="2.50" LabelFont="3" LabelSize="10" LabelFace="96" '
        'CaptionFont="3" CaptionSize="10">\n'
        '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>\n'
        '<page id="1" BoundingBox="0 0 540.00 720.00" HeightPages="1" WidthPages="1">\n'
        '<group id="2">'
        '<fragment id="3" BoundingBox="65.00 62.00 79.40 78.00">'
        '<n id="4" p="65.00 70.00"/>'
        '<n id="5" p="79.40 70.00"/>'
        '<b id="6" B="4" E="5" Order="1" Display="Dash" IgnoreWarnings="yes">'
        '<objecttag id="12" TagType="String" Visible="no" Persistent="yes" Name="ChemChat_Mech" Value="probe:bond"/>'
        '</b>'
        '<objecttag id="11" TagType="String" Visible="no" Persistent="yes" Name="ChemChat_Mech" Value="probe:fragment"/>'
        '</fragment>'
        '<t id="7" p="92.00 58.00" Justification="Left" InterpretChemically="no">'
        '<s font="3" size="10" face="64">\u2021</s>'
        '<objecttag id="13" TagType="String" Visible="no" Persistent="yes" Name="ChemChat_Mech" Value="probe:text"/>'
        '</t>'
        '<graphic id="8" BoundingBox="50.00 50.00 90.00 90.00" GraphicType="Bracket" '
        'BracketType="SquarePair">'
        '<objecttag id="14" TagType="String" Visible="no" Persistent="yes" Name="ChemChat_Mech" Value="probe:graphic"/>'
        '</graphic>'
        '<objecttag id="10" TagType="String" Visible="no" Persistent="yes" Name="ChemChat_Mech" Value="probe:group"/>'
        '</group>\n'
        '</page>\n'
        '</CDXML>\n'
    )


def probe_objecttag_roundtrip(
    port,
    *,
    mime: str = "text/xml",
    restore_snapshot_xml: str | None = None,
) -> dict:
    """往文档插入带 5 类 <objecttag> 的探针图块并导出核对保留率，随后尽量恢复原文档快照。"""
    probe_xml = strip_xml_header(objecttag_probe_cdxml())
    targets = {
        "group": ("group", "probe:group"),
        "fragment": ("fragment", "probe:fragment"),
        "bond": ("b", "probe:bond"),
        "text": ("t", "probe:text"),
        "graphic": ("graphic", "probe:graphic"),
    }
    try:
        ins = port.insert(probe_xml, mime)
        insert_ok = bool(ins.atoms_added > 0 or ins.groups_added > 0)
        after = port.export_cdxml()
        _, body = extract_xml_header(after)
        root = ET.fromstring(body)
        by_element: dict[str, bool] = {}
        by_element_name_only: dict[str, bool] = {}
        anywhere: dict[str, bool] = {}
        all_ots = list(root.iter("objecttag"))
        for key, (tag_name, tag_val) in targets.items():
            by_element[key] = any(
                ot.get("Name") == "ChemChat_Mech" and ot.get("Value") == tag_val
                for el in root.iter(tag_name)
                for ot in el.findall("objecttag")
            )
            by_element_name_only[key] = any(
                ot.get("Name") == "ChemChat_Mech"
                for el in root.iter(tag_name)
                for ot in el.findall("objecttag")
            )
            anywhere[key] = any(
                ot.get("Name") == "ChemChat_Mech" and ot.get("Value") == tag_val
                for ot in all_ots
            )
        retained = sum(1 for v in by_element.values() if v)
        retained_name_only = sum(1 for v in by_element_name_only.values() if v)
        retained_anywhere = sum(1 for v in anywhere.values() if v)
        return {
            "tested": True,
            "ok": insert_ok,
            "insert_ok": insert_ok,
            "atoms_added": ins.atoms_added,
            "groups_added": ins.groups_added,
            "mime": mime,
            "sent": len(targets),
            "retained": retained,
            "retained_name_only": retained_name_only,
            "retained_anywhere": retained_anywhere,
            "retention_rate": round(retained / len(targets), 3),
            "by_element": by_element,
            "by_element_name_only": by_element_name_only,
        }
    finally:
        if restore_snapshot_xml is not None and mime == "text/xml" and hasattr(port, "restore_snapshot"):
            try:
                port.restore_snapshot(restore_snapshot_xml)
            except Exception:                                      # noqa: BLE001
                pass


def probe_utf8_bytes_put(port, *, mime: str = "text/xml", restore_snapshot_xml: str | None = None) -> dict:
    """W3.1 探测：经 data_put(..., as_utf8_bytes=True) 写入含中文 / hν / 真减号 − 的 CDXML 后读回 _text() 是否无乱码。"""
    from .driver.com_port import _text, data_get, data_put

    probe_label = "水杨酸 h\u03bd \u2212"
    probe_xml = (
        '<CDXML CreationProgram="ChemChat" BondLength="14.40" LineWidth="0.60" '
        'LabelFont="3" LabelSize="10" CaptionFont="3" CaptionSize="10">\n'
        '<fonttable><font id="3" charset="iso-8859-1" name="Arial"/></fonttable>\n'
        '<page id="1" BoundingBox="0 0 540.00 720.00" HeightPages="1" WidthPages="1">\n'
        '<group id="2">'
        '<fragment id="3"><n id="4" p="65.00 70.00"/><n id="5" p="79.40 70.00"/>'
        '<b id="6" B="4" E="5" Order="1"/></fragment>'
        f'<t id="7" p="65.00 90.00" Justification="Left" InterpretChemically="no">'
        f'<s font="3" size="10">{probe_label}</s></t>'
        '</group>\n'
        '</page>\n'
        '</CDXML>'
    )
    try:
        if hasattr(port, "_run") and hasattr(port, "_find_doc"):
            def _do_roundtrip():
                doc = port._find_doc(activate=True)
                data_put(doc.Objects, mime, probe_xml, as_utf8_bytes=True)
                return _text(data_get(doc.Objects, "text/xml"))
            after = port._run(_do_roundtrip, op="diagnose_utf8_bytes_put")
        else:
            port.insert(probe_xml, mime)
            after = port.export_cdxml()
        plain = html.unescape(after or "")
        chinese_ok = "水杨酸" in plain
        hnu_ok = "h\u03bd" in plain
        minus_ok = "\u2212" in plain
        return {
            "tested": True,
            "ok": bool(chinese_ok and hnu_ok and minus_ok),
            "mime": mime,
            "chinese_ok": chinese_ok,
            "hnu_ok": hnu_ok,
            "minus_ok": minus_ok,
        }
    finally:
        if restore_snapshot_xml is not None and mime == "text/xml" and hasattr(port, "restore_snapshot"):
            try:
                port.restore_snapshot(restore_snapshot_xml)
            except Exception:                                      # noqa: BLE001
                pass


def probe_graphics_clear(port, *, restore_snapshot_xml: str | None = None) -> dict:
    """W3.1 探测：检查 doc.Graphics 清理能力（兼容 ChemDraw 26 .Clear() 与 ChemDraw 23.1.1 逐项回退）。"""
    from .driver.com_port import _clear_doc_graphics

    cleared_any = False
    try:
        if hasattr(port, "_run") and hasattr(port, "_find_doc"):
            def _do_check():
                nonlocal cleared_any
                doc = port._find_doc(activate=False)
                res = _clear_doc_graphics(doc)
                cleared_any = int(res.get("cleared", 0) or 0) > 0
                method = str(res.get("method") or "none")
                has_g = bool(res.get("has_graphics", False))
                ok = bool(res.get("ok", False))
                return {
                    "tested": True,
                    "ok": ok,
                    "has_graphics": has_g,
                    "method": method,
                    "cleared": int(res.get("cleared", 0) or 0),
                    "remaining": int(res.get("remaining", 0) or 0),
                    "clear_called": method not in ("none", "already_empty"),
                    "clear_ok": ok if has_g else None,
                }
            return port._run(_do_check, op="diagnose_graphics_clear")
        return {
            "tested": True,
            "ok": True,
            "has_graphics": False,
            "method": "none",
            "cleared": 0,
            "remaining": 0,
            "clear_called": False,
            "clear_ok": None,
        }
    finally:
        if cleared_any and restore_snapshot_xml is not None and hasattr(port, "restore_snapshot"):
            try:
                port.restore_snapshot(restore_snapshot_xml)
            except Exception:                                      # noqa: BLE001
                pass


def probe_readonly_and_fast_status(port) -> dict:
    """W3.1 探测：验证非阻塞 fast_status()、缓存 hwnd/pid 与只读导出不报错。"""
    fs = port.fast_status() if hasattr(port, "fast_status") else {}
    xml = port.export_cdxml()
    return {
        "ok": bool(xml) and isinstance(fs, dict),
        "readonly_export_ok": bool(xml),
        "hwnd": fs.get("hwnd") if isinstance(fs, dict) else None,
        "pid": fs.get("pid") if isinstance(fs, dict) else None,
        "process_alive": fs.get("process_alive") if isinstance(fs, dict) else None,
        "fast_status": fs,
    }


def _try(report: dict, key: str, fn):
    try:
        report[key] = fn()
        return report[key]
    except Exception as e:                                         # noqa: BLE001  诊断要尽量多收集信息
        report[key] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return None


def environment() -> dict:
    env = {"platform": platform.platform(), "python": sys.version.split()[0]}
    try:
        import win32com  # noqa: F401
        env["pywin32"] = True
    except ImportError:
        env["pywin32"] = False
    try:
        import rdkit
        env["rdkit"] = rdkit.__version__
    except ImportError:
        env["rdkit"] = None
    try:
        import ctypes
        env["is_admin"] = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        env["is_admin"] = None
    try:
        from .driver import winutil
        hw = winutil.find_chemdraw_window()
        env["chemdraw_window_found"] = bool(hw)
        if hw:
            env["chemdraw_window_title"] = hw[0]
    except Exception:                                              # noqa: BLE001
        env["chemdraw_window_found"] = None
    return env


def run_diagnosis(port_factory, *, confirm=lambda q: False, report_path=None) -> dict:
    rep: dict = {"environment": environment()}
    try:
        port = port_factory()
        desc = port.attach()
        doc = port.ensure_document()
        rep["connect"] = {"ok": True, "description": desc, "document": doc}
    except ChemDrawError as e:
        rep["connect"] = {"ok": False, "error": str(e)}
        rep["verdict"] = "no_chemdraw"
        return _save(rep, report_path)

    before = ""

    def export():
        nonlocal before
        before = port.export_cdxml()
        b = content_bounds(before)
        exp_res = {"ok": bool(before), "chars": len(before), "page": list(parse_page_size(before)),
                   "fragments": count_fragments(before), "content_bounds": None if b is None else
                   [round(b.left, 1), round(b.top, 1), round(b.right, 1), round(b.bottom, 1)]}
        # 探测当前文档支持哪些 MIME 格式导出
        supported_exports = {}
        if hasattr(port, "export_data"):
            for m in ("text/xml", "chemical/x-cdxml", "chemical/x-cdx", "chemical/x-mdl-molfile", "chemical/x-smiles"):
                try:
                    val = port.export_data(m)
                    if val is not None:
                        is_b = isinstance(val, (bytes, bytearray))
                        sample = bytes(val[:60]).hex() if is_b else str(val[:120]).replace("\n", " ")
                        supported_exports[m] = {"ok": True, "type": "bytes" if is_b else "str",
                                                "length": len(val), "sample": sample}
                    else:
                        supported_exports[m] = {"ok": False, "note": "returned None"}
                except Exception as e:
                    supported_exports[m] = {"ok": False, "error": str(e)}
            exp_res["formats"] = supported_exports
        return exp_res
    _try(rep, "export", export)
    ro_res = _try(rep, "readonly_no_focus", lambda: probe_readonly_and_fast_status(port))
    if isinstance(ro_res, dict) and isinstance(ro_res.get("fast_status"), dict):
        rep["fast_status"] = ro_res["fast_status"]

    if not confirm("将在当前 ChemDraw 文档里插入一个很小的测试结构（乙醇，带标注文字）。之后需要你手动删除。"
                   "建议先在一个新建的空白文档里运行。继续吗？"):
        rep["insert"] = {"tested": False}
        rep["objecttag_roundtrip"] = {"tested": False}
        rep["utf8_bytes_put"] = {"tested": False}
        rep["graphics_clear"] = {"tested": False}
        rep["verdict"] = "not_tested"
        return _save(rep, report_path)

    def insert():
        unit = probe_unit()
        pw, ph = rep.get("export", {}).get("page", [540, 720]) if isinstance(rep.get("export"), dict) else [540, 720]
        b = content_bounds(before)
        plan = pack_grid([unit.mol], 1, page_w=pw, page_h=ph, origin_y=None if b is None else b.bottom + 36)
        placed = plan.placed[0]
        cdxml = unit_cdxml(placed, 10, True)
        frags_before = count_fragments(before)
        out = {"tested": True, "candidates": []}
        working = None
        for mime, kind in DrawSession.CANDIDATES:
            try:
                res = port.insert(DrawSession._payload(kind, cdxml, unit), mime)
                ok = res.atoms_added > 0
                out["candidates"].append({"mime": mime, "kind": kind, "ok": ok, "atoms_added": res.atoms_added,
                                          "groups_added": res.groups_added, "group_index": res.group_index})
            except ChemDrawError as e:
                out["candidates"].append({"mime": mime, "kind": kind, "ok": False, "error": str(e)})
                continue
            if ok:
                working = (mime, kind, res, placed, frags_before)
                break                                              # 只插一个，避免把用户的文档弄得到处都是
            # 如果 CDXML 候选均未成功，在退到 molfile 之前尝试 CDXML 变体
            if kind == "cdxml" and mime == "chemical/x-cdxml" and not any(c.get("ok") for c in out["candidates"]):
                var_tests = []
                for v_name, v_xml in make_cdxml_variants(cdxml):
                    for v_mime in ("chemical/x-cdxml", "text/xml"):
                        try:
                            v_res = port.insert(v_xml, v_mime)
                            v_ok = v_res.atoms_added > 0
                            var_tests.append({"variant": v_name, "mime": v_mime, "ok": v_ok,
                                              "atoms_added": v_res.atoms_added, "groups_added": v_res.groups_added,
                                              "group_index": v_res.group_index})
                            if v_ok:
                                working = (v_mime, "cdxml", v_res, placed, frags_before)
                                out["working_variant"] = {"variant": v_name, "mime": v_mime}
                                break
                        except ChemDrawError as e:
                            var_tests.append({"variant": v_name, "mime": v_mime, "ok": False, "error": str(e)})
                    if working:
                        break
                out["cdxml_variants"] = var_tests
                if working:
                    break
        out["first_working"] = None if not working else {"mime": working[0], "kind": working[1]}
        rep["insert"] = out
        return working

    try:
        working = insert()
    except Exception as e:                                         # noqa: BLE001
        rep["insert"] = {"tested": True, "error": f"{type(e).__name__}: {e}"}
        working = None

    geo: dict = {}
    rep["geometry"] = geo
    if working:
        mime, kind, res, placed, frags_before = working
        gi = res.group_index
        geo["group_created"] = gi is not None
        try:
            after = port.export_cdxml()
            plain_after = html.unescape(after)
            try:
                _, after_body = extract_xml_header(after)
                after_root = ET.fromstring(after_body)
                text_chunks = ["".join(t.itertext()) for t in after_root.iter("t")]
            except Exception:                                      # noqa: BLE001
                text_chunks = []
            geo["caption_in_export"] = (
                PROBE_NAME in plain_after
                or any(PROBE_NAME in chunk for chunk in text_chunks)
            )
            cents = fragment_centroids(after)[frags_before:]
            if cents:
                c = placed.cell
                n = len(c.mol.atoms)
                ex = sum(c.dx + a.x for a in c.mol.atoms) / n
                ey = sum(c.dy + a.y for a in c.mol.atoms) / n
                off = (round(cents[0][0] - ex, 2), round(cents[0][1] - ey, 2))
                geo["position_offset"] = list(off)
                geo["position_preserved"] = abs(off[0]) < 1.0 and abs(off[1]) < 1.0
        except Exception as e:                                     # noqa: BLE001
            geo["export_error"] = f"{type(e).__name__}: {e}"
        if gi is not None:
            try:
                b0 = port.bounds_of(gi)
                geo["bounds_readable"] = b0 is not None
                if b0 is not None:
                    geo["bounds"] = [round(b0.left, 1), round(b0.top, 1), round(b0.right, 1), round(b0.bottom, 1)]
                    port.move_group(gi, 20.0, 10.0)
                    b1 = port.bounds_of(gi)
                    ax, ay = b1.cx - b0.cx, b1.cy - b0.cy
                    geo["move_effective"] = abs(ax) > 1 or abs(ay) > 1
                    geo["move_axis_sign"] = [1 if ax * 20 > 0 else -1, 1 if ay * 10 > 0 else -1]
                    geo["move_achieved"] = [round(ax, 2), round(ay, 2)]
                    s = geo["move_axis_sign"]
                    port.move_group(gi, -20.0 * s[0], -10.0 * s[1])          # 移回原位
                    # 页面外探测：测试移动到页面外部时边界读取与导出状态
                    try:
                        pw, ph = rep.get("export", {}).get("page", [540, 720]) if isinstance(rep.get("export"), dict) else [540, 720]
                        port.move_group(gi, pw * s[0], ph * s[1])
                        b_out = port.bounds_of(gi)
                        after_out = port.export_cdxml()
                        geo["off_page_readable"] = b_out is not None and (b_out.left > pw or b_out.top > ph)
                        if c and c.mol and c.mol.name:
                            off_plain = html.unescape(after_out)
                            try:
                                _, off_body = extract_xml_header(after_out)
                                off_root = ET.fromstring(off_body)
                                off_texts = ["".join(t.itertext()) for t in off_root.iter("t")]
                            except Exception:                      # noqa: BLE001
                                off_texts = []
                            geo["off_page_in_export"] = (
                                c.mol.name in off_plain
                                or any(c.mol.name in chunk for chunk in off_texts)
                            )
                        else:
                            geo["off_page_in_export"] = False
                        port.move_group(gi, -pw * s[0], -ph * s[1])          # 恢复原位
                    except Exception as e:
                        geo["off_page_error"] = str(e)
            except Exception as e:                                 # noqa: BLE001
                geo["move_error"] = f"{type(e).__name__}: {e}"
    if working and working[1] == "cdxml":
        snap_before_ot: str | None = None
        try:
            snap_before_ot = port.export_cdxml()
        except Exception:                                          # noqa: BLE001
            snap_before_ot = None
        _try(
            rep,
            "objecttag_roundtrip",
            lambda: probe_objecttag_roundtrip(port, mime=working[0], restore_snapshot_xml=snap_before_ot),
        )
        _try(
            rep,
            "utf8_bytes_put",
            lambda: probe_utf8_bytes_put(port, mime=working[0], restore_snapshot_xml=snap_before_ot),
        )
        _try(
            rep,
            "graphics_clear",
            lambda: probe_graphics_clear(port, restore_snapshot_xml=snap_before_ot),
        )
    else:
        rep["objecttag_roundtrip"] = {"tested": False}
        rep["utf8_bytes_put"] = {"tested": False}
        rep["graphics_clear"] = {"tested": False}
    if hasattr(port, "describe_com"):                              # 只有成员名：用来核对我们假设的 API 名字是否存在
        try:
            rep["com_members"] = port.describe_com()
            # 提取可能用于创建文字/标注的成员
            caps = []
            for target, members in rep["com_members"].items():
                if isinstance(members, list):
                    hits = [m for m in members if any(k in m.lower() for k in ("caption", "text", "label", "paste", "create", "add"))]
                    if hits:
                        caps.append({"target": target, "members": hits})
            if caps:
                rep["text_capabilities"] = caps
        except Exception as e:                                     # noqa: BLE001
            rep["com_members"] = {"error": f"{type(e).__name__}: {e}"}
    rep["verdict"] = _verdict(rep)
    return _save(rep, report_path)


def _verdict(rep: dict) -> str:
    ins = rep.get("insert", {})
    if not ins.get("first_working"):
        return "file_mode_only"
    g = rep.get("geometry", {})
    if ins["first_working"]["kind"] == "cdxml" and g.get("bounds_readable") and g.get("move_effective", False) \
            and g.get("caption_in_export", False):
        return "live_ok"
    return "live_partial"


def _save(rep: dict, path) -> dict:
    if path:
        p = pathlib.Path(path)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            rep["_saved_to"] = str(p)
        except OSError:
            pass
    return rep


VERDICT_TEXT = {
    "live_ok": "✅ 可以实时画进 ChemDraw：插入、位置读取、移动、名称都正常。",
    "live_partial": "⚠ 能插入，但有些能力缺失（见报告的 geometry 部分）；程序会自动降级，但排版修正可能不完整。",
    "file_mode_only": "❌ ChemDraw 没有接受任何插入格式：程序会退回“生成文件再打开”。请把报告发给开发者。",
    "no_chemdraw": "❌ 连不上 ChemDraw（见报告的 connect.error）。",
    "not_tested": "（没有做插入测试）",
}


def main():
    from .driver.com_port import ComPort
    from .config import config_path
    out = config_path().parent / "diagnose_report.json"
    local_out = pathlib.Path.cwd() / "diagnose_report.json"
    print("ChemChat 诊断\n" + "=" * 40)
    rep = run_diagnosis(lambda: ComPort(), report_path=out,
                        confirm=lambda q: input(q + " [y/N] ").strip().lower() in ("y", "yes", "是"))
    try:
        local_out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass
    print("\n" + VERDICT_TEXT.get(rep.get("verdict"), rep.get("verdict", "")))
    print(f"\n完整报告已保存至：\n1. {out}\n2. {local_out.resolve()}\n请把这个文件发给开发者。")


if __name__ == "__main__":
    main()
