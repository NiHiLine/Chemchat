"""工具参数归一化与 plan → Compound / RenderOptions 转换。"""
from __future__ import annotations

import json
import re

from ..compounds import Compound, compounds_from_preset
from ..data import PRESETS
from ..options import RenderOptions

_JSON_CONTAINER_FIELDS = (
    "compounds",
    "reaction",
    "reaction_steps",
    "nodes",
    "edges",
    "off_cycle",
    "cycles",
    "bridges",
    "stages",
    "arrows",
    "partial_bonds",
    "annotations",
    "operations",
    "substituents",
    "fields",
    "adducts",
    "formats",
    "rules",
    "yields",
    "header_reaction",
    "states",
    "paths",
    "barriers",
    "stoich_items",
    "si_entries",
)


def _decode_json_container(val):
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return val
    return val


def _normalize_species_dict(item):
    if not isinstance(item, dict):
        return item
    out = dict(item)
    _alias_first(out, "coeff", ("stoichiometry", "stoich", "count"))
    if "coeff" in out:
        raw_c = out["coeff"]
        if raw_c is None or raw_c == "":
            out.pop("coeff", None)
        elif isinstance(raw_c, str):
            s = raw_c.strip()
            if s.isdigit():
                out["coeff"] = int(s)
    return out


def _as_species_list(val):
    val = _decode_json_container(val)
    if val is None:
        return []
    if isinstance(val, list):
        return [_normalize_species_dict(x) for x in val]
    if isinstance(val, dict):
        return [_normalize_species_dict(val)]
    if isinstance(val, str):
        s = val.strip()
        return [{"name": s}] if s else []
    return val


def _as_str_list(val):
    val = _decode_json_container(val)
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    return val


_TARGET_ID_PREFIX_RE = re.compile(r"^(?:fragment|text|arrow|group|object)?\s*#", re.IGNORECASE)
_CSV_SPLIT_RE = re.compile(r"\s*[,;，；]\s*")


def _alias_first(d: dict, canonical: str, aliases: tuple[str, ...]) -> None:
    if d.get(canonical) is not None:
        return
    for a in aliases:
        if a in d and d[a] is not None:
            d[canonical] = d.pop(a)
            return


def _as_csv_str_list(val):
    val = _decode_json_container(val)
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return []
        if any(sep in s for sep in (",", ";", "，", "；")):
            return [p.strip() for p in _CSV_SPLIT_RE.split(s) if p.strip()]
        return [s]
    return val


def _normalize_reaction_steps_list(raw_steps):
    if isinstance(raw_steps, dict):
        raw_steps = [raw_steps]
    if not isinstance(raw_steps, list):
        return raw_steps
    norm_steps = []
    for st in raw_steps:
        if isinstance(st, dict):
            st_copy = dict(st)
            _alias_first(st_copy, "reagents_above", ("reagents",))
            _alias_first(st_copy, "conditions_below", ("conditions",))
            _alias_first(st_copy, "yield", ("yield_pct", "yield_text"))
            if "reactants" in st_copy:
                st_copy["reactants"] = _as_species_list(st_copy["reactants"])
            if "products" in st_copy:
                st_copy["products"] = _as_species_list(st_copy["products"])
            if "reagents_above" in st_copy:
                st_copy["reagents_above"] = _as_str_list(st_copy["reagents_above"])
            if "conditions_below" in st_copy:
                st_copy["conditions_below"] = _as_str_list(st_copy["conditions_below"])
            if "structures_above" in st_copy:
                st_copy["structures_above"] = _as_species_list(st_copy["structures_above"])
            if "structures_below" in st_copy:
                st_copy["structures_below"] = _as_species_list(st_copy["structures_below"])
            norm_steps.append(st_copy)
        else:
            norm_steps.append(st)
    return norm_steps


def normalize_tool_args(name: str, args: dict, request: str = "") -> dict:
    """对本地小模型常见的工具参数畸变与参数别名做安全归一化。"""
    if not isinstance(args, dict):
        return {}
    out = dict(args)
    for k in _JSON_CONTAINER_FIELDS:
        if k in out:
            out[k] = _decode_json_container(out[k])

    if name == "draw":
        _alias_first(out, "reaction_steps", ("steps",))
        _alias_first(out, "compounds", ("molecules", "structures", "items"))
        _alias_first(out, "style", ("journal", "journal_style", "preset_style"))
        _alias_first(out, "columns", ("cols",))
        if "reaction_steps" in out:
            out["reaction_steps"] = _normalize_reaction_steps_list(_decode_json_container(out["reaction_steps"]))
        if isinstance(out.get("reaction"), dict):
            rxn = dict(out["reaction"])
            if "reactants" in rxn:
                rxn["reactants"] = _as_species_list(rxn["reactants"])
            if "products" in rxn:
                rxn["products"] = _as_species_list(rxn["products"])
            if "structures_above" in rxn:
                rxn["structures_above"] = _as_species_list(rxn["structures_above"])
            if "structures_below" in rxn:
                rxn["structures_below"] = _as_species_list(rxn["structures_below"])
            if rxn.get("reagents") is None and rxn.get("reagents_above") is not None:
                ra = _as_str_list(rxn.pop("reagents_above"))
                rxn["reagents"] = ", ".join(str(x) for x in ra) if isinstance(ra, list) else str(ra)
            if rxn.get("conditions") is None and rxn.get("conditions_below") is not None:
                cb = _as_str_list(rxn.pop("conditions_below"))
                rxn["conditions"] = ", ".join(str(x) for x in cb) if isinstance(cb, list) else str(cb)
            out["reaction"] = rxn
        if "compounds" in out and isinstance(out["compounds"], (dict, str)):
            out["compounds"] = _as_species_list(out["compounds"])
        if isinstance(out.get("compounds"), list):
            norm_comps = []
            for item in out["compounds"]:
                if isinstance(item, dict) and "template_params" in item:
                    ic = dict(item)
                    ic["template_params"] = _decode_json_container(ic["template_params"])
                    norm_comps.append(ic)
                else:
                    norm_comps.append(item)
            out["compounds"] = norm_comps

        has_explicit = bool(out.get("reaction_steps") or out.get("reaction") or out.get("compounds"))
        req_low = (request or "").lower()
        wants_aa = any(k in req_low for k in ("氨基酸", "amino acid", "amino_acid", "standard_20", "proteinogenic"))
        if out.get("preset") and has_explicit and not wants_aa:
            out.pop("preset", None)
            out.pop("preset_language", None)
        if "revision_of" in out:
            out["revision_of"] = str(out.get("revision_of") or "").strip().lstrip("#")
    elif name == "generate_scope":
        _alias_first(out, "core_smiles", ("core", "scaffold", "scaffold_smiles"))
        _alias_first(out, "substituents", ("groups", "r_groups", "subs"))
        _alias_first(out, "combination", ("mode", "combine"))
        _alias_first(out, "columns", ("cols",))
        _alias_first(out, "label_start", ("start_label", "numbering_start"))
        _alias_first(out, "style", ("journal", "journal_style"))
        _alias_first(out, "highlight_substituents", ("highlight",))
        if isinstance(out.get("substituents"), str):
            out["substituents"] = _as_csv_str_list(out["substituents"])
        if isinstance(out.get("yields"), str):
            out["yields"] = _as_csv_str_list(out["yields"])
        if isinstance(out.get("header_reaction"), dict):
            hr = _normalize_reaction_steps_list([out["header_reaction"]])
            if isinstance(hr, list) and hr:
                out["header_reaction"] = hr[0]
    elif name == "lint_chemistry":
        _alias_first(out, "fix", ("auto_fix", "autofix", "repair"))
        _alias_first(out, "rules", ("checks", "rule"))
        _alias_first(out, "scope", ("target",))
        _alias_first(out, "close_tol", ("tolerance", "merge_tol"))
        _alias_first(out, "style", ("journal", "journal_style"))
        if isinstance(out.get("rules"), str):
            out["rules"] = _as_csv_str_list(out["rules"])
    elif name == "annotate_properties":
        if "items" in out:
            raw_items = _decode_json_container(out["items"])
            if isinstance(raw_items, dict):
                out.pop("items", None)
                out.setdefault("stoich_items", [raw_items])
            elif isinstance(raw_items, list) and raw_items and all(isinstance(x, dict) for x in raw_items):
                out.pop("items", None)
                out.setdefault("stoich_items", raw_items)
        _alias_first(out, "folder", ("dir", "directory", "path", "folder_path", "manuscript_dir"))
        _alias_first(out, "out_dir", ("output_dir", "export_dir"))
        _alias_first(out, "dry_run", ("preview", "readonly", "read_only"))
        _alias_first(out, "fix", ("auto_fix", "autofix"))
        _alias_first(out, "export_csv", ("csv",))
        _alias_first(out, "deduplicate", ("dedup",))
        _alias_first(out, "recursive", ("subdirs",))
        _alias_first(out, "stoich_items", ("reagents", "stoichiometry", "species", "entries", "rows"))
        _alias_first(out, "scale", ("limiting_scale", "reaction_scale"))
        _alias_first(out, "expected_yield_pct", ("expected_yield", "yield_pct", "target_yield"))
        _alias_first(out, "style", ("journal", "journal_style"))
        _alias_first(out, "fields", ("properties", "metrics", "items"))
        _alias_first(out, "adducts", ("ions", "adduct"))
        _alias_first(out, "annotate", ("write_canvas", "on_canvas"))
        _alias_first(out, "table_format", ("format", "output_format"))
        _alias_first(out, "scope", ("target",))
        _alias_first(out, "ion_source", ("source",))
        for pkey in ("folder", "out_dir"):
            if isinstance(out.get(pkey), str):
                ps = out[pkey].strip()
                if len(ps) >= 2 and ((ps[0] == '"' and ps[-1] == '"') or (ps[0] == "'" and ps[-1] == "'")):
                    ps = ps[1:-1].strip()
                out[pkey] = ps
        if isinstance(out.get("stoich_items"), dict):
            out["stoich_items"] = [out["stoich_items"]]
        if "mode" in out and out.get("mode") is not None:
            m_low = str(out["mode"]).strip().lower()
            if m_low in ("manuscript_audit", "batch_audit", "audit", "manuscript", "folder_audit", "论文终审", "批量终审"):
                out["mode"] = "manuscript_audit"
            elif m_low in ("stoich", "stoichiometry", "stoichiometry_table", "投料表", "当量表"):
                out["mode"] = "stoichiometry"
            elif m_low in ("si", "properties", "property", "si_properties"):
                out["mode"] = "si"
        elif any(out.get(k) is not None for k in ("folder", "manuscript_audit")):
            out["mode"] = "manuscript_audit"
        elif any(
            out.get(k) is not None
            for k in ("stoich_items", "scale", "scale_mmol", "scale_mg", "expected_yield_pct")
        ):
            out["mode"] = "stoichiometry"
        for bkey in ("annotate", "recursive", "dry_run", "fix", "export_csv", "deduplicate"):
            if isinstance(out.get(bkey), str):
                bv = out[bkey].strip().lower()
                if bv in ("true", "1", "yes", "on"):
                    out[bkey] = True
                elif bv in ("false", "0", "no", "off"):
                    out[bkey] = False
        if "revision_of" in out:
            out["revision_of"] = str(out.get("revision_of") or "").strip().lstrip("#")
        if isinstance(out.get("rules"), str):
            out["rules"] = _as_csv_str_list(out["rules"])
        if isinstance(out.get("fields"), str):
            out["fields"] = _as_csv_str_list(out["fields"])
        if isinstance(out.get("adducts"), str):
            out["adducts"] = _as_csv_str_list(out["adducts"])
    elif name == "import_structures":
        _alias_first(out, "content", ("text", "data", "input", "smiles"))
        _alias_first(out, "path", ("file", "file_path", "filepath"))
        _alias_first(out, "kind", ("mode", "type"))
        _alias_first(out, "reaction_steps", ("steps",))
        _alias_first(out, "si_entries", ("si", "compounds_si", "characterization", "hrms_entries"))
        _alias_first(out, "draw_scheme", ("draw", "render_scheme", "write_canvas"))
        _alias_first(out, "extract_si", ("verify_hrms", "check_hrms", "with_si"))
        _alias_first(out, "style", ("journal", "journal_style"))
        _alias_first(out, "table_format", ("output_format",))
        if out.get("path") and not out.get("source"):
            out["source"] = "file"
        if "reaction_steps" in out:
            out["reaction_steps"] = _normalize_reaction_steps_list(_decode_json_container(out["reaction_steps"]))
        if "si_entries" in out:
            raw_si = _decode_json_container(out["si_entries"])
            if isinstance(raw_si, dict):
                out["si_entries"] = [raw_si]
            else:
                out["si_entries"] = raw_si
        for bkey in ("draw_scheme", "extract_si"):
            if bkey in out and isinstance(out[bkey], str):
                bv = out[bkey].strip().lower()
                if bv in ("true", "1", "yes", "on"):
                    out[bkey] = True
                elif bv in ("false", "0", "no", "off"):
                    out[bkey] = False
        if not out.get("kind"):
            raw_path_low = str(out.get("path") or "").strip().lower()
            if out.get("si_entries") or raw_path_low.endswith((".docx", ".pdf", ".md")):
                out["kind"] = "literature"
    elif name == "export_structures":
        _alias_first(out, "formats", ("format", "export_formats", "types"))
        _alias_first(out, "out_dir", ("output_dir", "dir", "directory", "path"))
        _alias_first(out, "scope", ("target",))
        _alias_first(out, "force_field", ("ff",))
        _alias_first(out, "include_h", ("hydrogens", "with_h"))
        if isinstance(out.get("formats"), str):
            out["formats"] = _as_csv_str_list(out["formats"])
    elif name == "format_style":
        _alias_first(out, "style", ("journal", "journal_style", "preset", "template"))
        _alias_first(out, "scope", ("target",))
        _alias_first(out, "align", ("align_rows",))
        _alias_first(out, "format_formulas", ("subscripts", "format_formula"))
    elif name == "draw_catalytic_cycle":
        if isinstance(out.get("nodes"), dict):
            out["nodes"] = [out["nodes"]]
        if isinstance(out.get("edges"), dict):
            out["edges"] = [out["edges"]]
        if isinstance(out.get("off_cycle"), (dict, str)):
            out["off_cycle"] = [out["off_cycle"]]
        if isinstance(out.get("cycles"), dict):
            out["cycles"] = [out["cycles"]]
        if isinstance(out.get("cycles"), list):
            norm_cycles = []
            for cyc in out["cycles"]:
                if isinstance(cyc, dict):
                    cc = dict(cyc)
                    for ck in ("nodes", "edges", "off_cycle"):
                        if ck in cc:
                            cc[ck] = _decode_json_container(cc[ck])
                            if isinstance(cc[ck], dict) or (ck == "off_cycle" and isinstance(cc[ck], str)):
                                cc[ck] = [cc[ck]]
                    norm_cycles.append(cc)
                else:
                    norm_cycles.append(cyc)
            out["cycles"] = norm_cycles
        if isinstance(out.get("bridges"), dict):
            out["bridges"] = [out["bridges"]]
        if isinstance(out.get("bridges"), list):
            norm_bridges = []
            for br in out["bridges"]:
                if isinstance(br, dict):
                    bc = dict(br)
                    if "reagents" in bc:
                        bc["reagents"] = _as_str_list(bc["reagents"])
                    if "species" in bc:
                        bc["species"] = _as_species_list(bc["species"])
                    norm_bridges.append(bc)
                else:
                    norm_bridges.append(br)
            out["bridges"] = norm_bridges
        if "revision_of" in out:
            out["revision_of"] = str(out.get("revision_of") or "").strip().lstrip("#")
        if "color_cycles" in out and isinstance(out["color_cycles"], str):
            cv = out["color_cycles"].strip().lower()
            out["color_cycles"] = cv in ("true", "1", "yes", "on")
    elif name == "draw_mechanism":
        _alias_first(out, "template", ("template_name", "named_reaction", "reaction_template", "mechanism_template"))
        _alias_first(out, "substituents", ("subs", "r_groups", "groups", "site_substituents"))
        if out.get("template") is not None:
            tpl_s = str(out["template"]).strip()
            if tpl_s:
                out["template"] = tpl_s
            else:
                out.pop("template", None)
        if "substituents" in out and out["substituents"] is not None:
            raw_subs = _decode_json_container(out["substituents"])
            if isinstance(raw_subs, str) and "=" in raw_subs:
                parsed_subs: dict[str, str] = {}
                for part in _CSV_SPLIT_RE.split(raw_subs.strip()):
                    if "=" in part:
                        sk, sv = part.split("=", 1)
                        sk_c, sv_c = sk.strip(), sv.strip()
                        if sk_c and sv_c:
                            parsed_subs[sk_c] = sv_c
                if parsed_subs:
                    raw_subs = parsed_subs
            if isinstance(raw_subs, dict):
                out["substituents"] = {
                    str(k).strip(): str(v).strip()
                    for k, v in raw_subs.items()
                    if str(k).strip() and v is not None and str(v).strip()
                }
            else:
                out["substituents"] = raw_subs
        if isinstance(out.get("stages"), dict):
            out["stages"] = [out["stages"]]
        if isinstance(out.get("arrows"), dict):
            out["arrows"] = [out["arrows"]]
        if isinstance(out.get("stages"), list):
            norm_stages = []
            for st in out["stages"]:
                if isinstance(st, dict):
                    st_copy = dict(st)
                    if "species" in st_copy:
                        st_copy["species"] = _as_species_list(st_copy["species"])
                    if "partial_bonds" in st_copy:
                        st_copy["partial_bonds"] = _decode_json_container(st_copy["partial_bonds"])
                        if isinstance(st_copy["partial_bonds"], dict):
                            st_copy["partial_bonds"] = [st_copy["partial_bonds"]]
                    if "annotations" in st_copy:
                        st_copy["annotations"] = _decode_json_container(st_copy["annotations"])
                        if isinstance(st_copy["annotations"], (dict, str)):
                            st_copy["annotations"] = [st_copy["annotations"]]
                    if "curved_arrows" in st_copy:
                        st_copy["curved_arrows"] = _decode_json_container(st_copy["curved_arrows"])
                        if isinstance(st_copy["curved_arrows"], dict):
                            st_copy["curved_arrows"] = [st_copy["curved_arrows"]]
                    if "template_params" in st_copy:
                        st_copy["template_params"] = _decode_json_container(st_copy["template_params"])
                    norm_stages.append(st_copy)
                else:
                    norm_stages.append(st)
            out["stages"] = norm_stages
        if isinstance(out.get("arrows"), list):
            norm_arrows = []
            for ar in out["arrows"]:
                if isinstance(ar, dict):
                    ar_copy = dict(ar)
                    if "reagents_above" in ar_copy:
                        ar_copy["reagents_above"] = _as_str_list(ar_copy["reagents_above"])
                    if "conditions_below" in ar_copy:
                        ar_copy["conditions_below"] = _as_str_list(ar_copy["conditions_below"])
                    norm_arrows.append(ar_copy)
                else:
                    norm_arrows.append(ar)
            out["arrows"] = norm_arrows
        if "revision_of" in out:
            out["revision_of"] = str(out.get("revision_of") or "").strip().lstrip("#")
    elif name == "draw_energy_profile":
        _alias_first(out, "states", ("levels", "steps", "points"))
        _alias_first(out, "paths", ("pathways", "curves", "series"))
        _alias_first(out, "unit", ("units",))
        _alias_first(out, "style", ("journal", "journal_style"))
        _alias_first(out, "y_label", ("ylabel", "y_title"))
        _alias_first(out, "x_label", ("xlabel", "x_title"))
        if "states" in out:
            out["states"] = _decode_json_container(out["states"])
            if isinstance(out["states"], dict):
                out["states"] = [out["states"]]
        if "paths" in out:
            out["paths"] = _decode_json_container(out["paths"])
            if isinstance(out["paths"], dict):
                out["paths"] = [out["paths"]]
            if isinstance(out["paths"], list):
                norm_paths = []
                for p_item in out["paths"]:
                    if isinstance(p_item, dict):
                        pc = dict(p_item)
                        _alias_first(pc, "states", ("levels", "steps", "points", "nodes"))
                        if "states" in pc:
                            pc["states"] = _decode_json_container(pc["states"])
                            if isinstance(pc["states"], dict):
                                pc["states"] = [pc["states"]]
                        norm_paths.append(pc)
                    else:
                        norm_paths.append(p_item)
                out["paths"] = norm_paths
        if "barriers" in out:
            out["barriers"] = _decode_json_container(out["barriers"])
            if isinstance(out["barriers"], dict):
                out["barriers"] = [out["barriers"]]
        for bkey in ("show_barriers", "color_paths"):
            if bkey in out and isinstance(out[bkey], str):
                bv = out[bkey].strip().lower()
                if bv in ("true", "1", "yes", "on"):
                    out[bkey] = True
                elif bv in ("false", "0", "no", "off"):
                    out[bkey] = False
        if "revision_of" in out:
            out["revision_of"] = str(out.get("revision_of") or "").strip().lstrip("#")
    elif name == "edit_canvas":
        if isinstance(out.get("operations"), dict):
            out["operations"] = [out["operations"]]
        if isinstance(out.get("operations"), list):
            norm_ops = []
            for op in out["operations"]:
                if isinstance(op, dict) and op.get("target_id") is not None:
                    op_copy = dict(op)
                    op_copy["target_id"] = _TARGET_ID_PREFIX_RE.sub("", str(op_copy["target_id"]).strip()).strip()
                    norm_ops.append(op_copy)
                else:
                    norm_ops.append(op)
            out["operations"] = norm_ops
    return out

def _compound_from_item(c: dict) -> Compound:
    tp = c.get("template_params")
    return Compound(
        query=c.get("name", ""),
        display=c.get("label", ""),
        sub=c.get("sublabel", ""),
        smiles=c.get("smiles", ""),
        placeholder=bool(c.get("placeholder", False)),
        coord_template=str(c.get("coord_template") or "").strip(),
        template_params=dict(tp) if isinstance(tp, dict) else {},
    )


def compounds_from_plan(p: dict) -> list[Compound]:
    """预设清单在前（已是教科书顺序），其后是模型逐个列出的化合物。若为反应式，合并反应物与产物。"""
    out = compounds_from_preset(p["preset"], p.get("preset_language") or "en") if p.get("preset") in PRESETS else []
    for c in p.get("compounds") or []:
        out.append(_compound_from_item(c))
    if p.get("reaction_steps"):
        for step in p["reaction_steps"]:
            for c in step.get("reactants") or []:
                out.append(_compound_from_item(c))
            for c in step.get("structures_above") or []:
                out.append(_compound_from_item(c))
            for c in step.get("structures_below") or []:
                out.append(_compound_from_item(c))
            for c in step.get("products") or []:
                out.append(_compound_from_item(c))
    elif p.get("reaction"):
        rxn = p["reaction"]
        for c in rxn.get("reactants") or []:
            out.append(_compound_from_item(c))
        for c in rxn.get("products") or []:
            out.append(_compound_from_item(c))
    return out


_AGENT_CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
_CHINESE_ONLY_CUES = (
    "只要中文",
    "仅中文",
    "纯中文",
    "不要英文",
    "不显示英文",
    "不用英文",
    "全中文",
    "中文标签",
    "用中文",
)
_BILINGUAL_OR_ENGLISH_CUES = (
    "中英文",
    "中英双语",
    "双语",
    "带英文",
    "加英文",
    "英文名",
    "英文",
    "in english",
    "english name",
    "english label",
    "english",
    "bilingual",
)


def _plan_has_cjk_species_labels(p: dict) -> bool:
    """检查反应式、催化循环或反应机理 plan 中是否包含中文物种名称/标签。"""
    if not isinstance(p, dict):
        return False

    def _walk(obj) -> bool:
        if isinstance(obj, str):
            return bool(_AGENT_CJK_RE.search(obj))
        if isinstance(obj, list):
            return any(_walk(x) for x in obj)
        if isinstance(obj, dict):
            for k in ("name", "label", "text", "species", "nodes", "edges", "entering", "leaving",
                      "branches", "off_cycle", "cycles", "bridges", "stages",
                      "reaction", "reaction_steps", "reactants", "products",
                      "draw_catalytic_cycle", "catalytic_cycle", "draw_mechanism", "mechanism"):
                if k in obj and _walk(obj[k]):
                    return True
        return False

    return _walk(p)


def options_from_plan(
    p: dict,
    base: RenderOptions | None = None,
    request: str = "",
    memory=None,
) -> RenderOptions:
    """模型只能设置白名单里的选项（列数、英文名、分子式、紧凑行距、标题）；native_labels 等用户偏好来自 base。
    严格防误触：若用户提问未明确要求'分子式'或'化学式'，强制关闭 show_formula；
    同时遵守中文/双语标签语言偏好并在多轮 SessionMemory 中持续保持一致。"""
    opts = RenderOptions.from_args(p, base)
    req_text = (request or "").strip()
    req_lower = req_text.lower()
    if req_text:
        if not any(k in req_lower for k in ("分子式", "化学式", "formula")):
            opts.show_formula = False

    has_req_cjk = bool(_AGENT_CJK_RE.search(req_text))
    explicit_show_english: bool | None = None
    explicit_lang = ""
    if req_text:
        if any(k in req_lower for k in _CHINESE_ONLY_CUES):
            explicit_show_english = False
            explicit_lang = "zh"
        elif any(k in req_lower for k in _BILINGUAL_OR_ENGLISH_CUES):
            explicit_show_english = True
            explicit_lang = "bilingual" if any(k in req_lower for k in ("中英", "双语", "bilingual")) else "en"

    is_cycle_or_mech = bool(
        isinstance(p, dict)
        and (
            p.get("action") in ("draw_catalytic_cycle", "draw_mechanism")
            or p.get("draw_catalytic_cycle")
            or p.get("catalytic_cycle")
            or p.get("draw_mechanism")
            or p.get("mechanism")
        )
    )
    is_draw_reaction = bool(
        isinstance(p, dict)
        and (p.get("reaction") or p.get("reaction_steps"))
    )
    plan_explicit_eng = isinstance(p, dict) and p.get("show_english") is not None
    mem_pref = getattr(memory, "preferred_show_english", None) if memory is not None else None

    if explicit_show_english is not None:
        opts.show_english = explicit_show_english
        opts.prefer_chinese = not explicit_show_english
        if memory is not None and hasattr(memory, "set_language_preference"):
            memory.set_language_preference(explicit_lang, explicit_show_english, commit=False)
    elif plan_explicit_eng:
        if not opts.show_english and (has_req_cjk or _plan_has_cjk_species_labels(p)):
            opts.prefer_chinese = True
        else:
            opts.prefer_chinese = False
        if memory is not None and hasattr(memory, "set_language_preference"):
            memory.set_language_preference("bilingual" if opts.show_english else "zh", opts.show_english, commit=False)
    elif mem_pref is not None:
        opts.show_english = bool(mem_pref)
        if not opts.show_english and (has_req_cjk or _plan_has_cjk_species_labels(p)):
            opts.prefer_chinese = True
    elif is_cycle_or_mech or is_draw_reaction:
        if _plan_has_cjk_species_labels(p) or has_req_cjk:
            opts.show_english = False
            opts.prefer_chinese = True
            if memory is not None and hasattr(memory, "set_language_preference"):
                memory.set_language_preference("zh", False, commit=False)

    return opts
