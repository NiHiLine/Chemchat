"""工具提交前 SMILES、催化循环拓扑、弯箭头及机理完整性硬校验。"""
from __future__ import annotations

import re

_MARKUSH_CORE_TOKEN_RE = re.compile(r"\[(?:R\d*|R'+|X|Ar|FG|\*(?::\d+)?)\]")
_METAL_OX_RE = re.compile(
    r"\b(Ni|Pd|Ir|Ru|Rh|Cu|Fe|Co|Mn|Cr|Au|Ag|Pt|Os|Re|Ti|Zr|Mo|W)\s*\(\s*(0|I{1,3}|IV|V|VI)\s*\)"
)
_ENTERING_HALIDE_TEXT_RE = re.compile(
    r"(?:^|[\s,;，；(/-])(?:Ar|Ph|R|Me|Et|Vinyl|Allyl|Alk)?-(Cl|Br|I)(?:$|[\s,;，；)])"
)
_NODE_HALIDE_LIGAND_RE = re.compile(
    r"(?:\(\s*(Cl|Br|I)\s*\)|-(Cl|Br|I)(?![A-Za-z])"
    r"|(?:Ni|Pd|Ir|Ru|Rh|Cu|Fe|Co|Mn|Cr|Au|Ag|Pt|Os|Re|Ti|Zr|Mo|W)(Cl|Br|I)(?![a-z]))"
)
_LEAVING_HALIDE_ION_RE = re.compile(r"(?<![A-Za-z])(Cl|Br|I)\s*[-−⁻](?![A-Za-z0-9])")
_HALIDE_BYPRODUCT_RE = re.compile(
    r"(?<![A-Za-z])(?:H|K|Na|Li|Cs|Ag|Cu|B\(OH\)2|R3Si|TMS|BF3)(Cl|Br|I)(?![A-Za-z0-9])"
)
_COMPACT_HALIDE_NAME_RE = re.compile(
    r"(?<![A-Za-z])(?:Ar|Ph|Me|Et|R)(Cl|Br|I)(?![a-z])"
)
_NAMED_HALIDE_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"碘苯|芳基碘|碘代|碘化|碘负离子|碘离子|iodobenzene|aryl\s*iodide|phenyl\s*iodide", re.IGNORECASE), "I"),
    (re.compile(r"溴苯|芳基溴|溴代|溴化|溴负离子|溴离子|bromobenzene|aryl\s*bromide|phenyl\s*bromide", re.IGNORECASE), "Br"),
    (re.compile(r"氯苯|芳基氯|氯代|氯化|氯负离子|氯离子|chlorobenzene|aryl\s*chloride|phenyl\s*chloride", re.IGNORECASE), "Cl"),
)
_LEADING_MINUS_LEAVING_RE = re.compile(r"^[-−]\s+\S")
_HOMOLYSIS_LEAVING_RE = re.compile(r"(?:(?:^|[\s,;，；])[-−]\s*[A-Za-z0-9]|loss|脱|离去)", re.IGNORECASE)
_ATOM_SYM_MAP: dict[int, str] = {
    5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I",
}


def _is_rescuable_name(name: str, label: str) -> bool:
    from .. import data, pubchem
    from ..formula_parser import parse_condensed_formula

    for k in (name, label):
        if not k:
            continue
        if (
            data.lookup_local_dict(k)
            or data.lookup_builtin(k)
            or pubchem.get_cached(k, kind="name")
            or parse_condensed_formula(k)
        ):
            return True
    return False


def _validate_species_smiles(
    species_list: list[dict],
    *,
    allow_rescue: bool = True,
    ctx_prefix: str = "",
) -> list[str]:
    try:
        from ..chem2d import describe
    except ImportError:
        return []
    bad: list[str] = []
    for sp in species_list:
        if not isinstance(sp, dict) or sp.get("placeholder") or sp.get("coord_template"):
            continue
        smi = str(sp.get("smiles") or "").strip()
        if not smi:
            continue
        try:
            describe(smi)
        except Exception as e:
            name = str(sp.get("name") or "").strip()
            label = str(sp.get("label") or "").strip()
            if allow_rescue and _is_rescuable_name(name, label):
                continue
            prefix = f"{ctx_prefix}" if ctx_prefix else ""
            bad.append(f"{prefix}{name or label or '?'} ({smi}): {e}")
    return bad


def _find_unrescuable_invalid_smiles(args: dict) -> list[str]:
    """检查 draw 载荷中是否有无法被本地词典/简式解析/内置库/缓存挽救的非法 SMILES。"""
    species_list: list[dict] = []
    if isinstance(args.get("compounds"), list):
        species_list.extend(x for x in args["compounds"] if isinstance(x, dict))
    if isinstance(args.get("reaction"), dict):
        rxn = args["reaction"]
        for key in ("reactants", "products", "structures_above", "structures_below"):
            if isinstance(rxn.get(key), list):
                species_list.extend(x for x in rxn[key] if isinstance(x, dict))
    if isinstance(args.get("reaction_steps"), list):
        for st in args["reaction_steps"]:
            if isinstance(st, dict):
                for key in ("reactants", "products", "structures_above", "structures_below"):
                    if isinstance(st.get(key), list):
                        species_list.extend(x for x in st[key] if isinstance(x, dict))
    return _validate_species_smiles(species_list, allow_rescue=True)


def _collect_cycle_species(args: dict) -> list[dict]:
    species: list[dict] = []

    def _add_branch_list(raw):
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list):
            return
        for item in raw:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("species"), list):
                species.extend(x for x in item["species"] if isinstance(x, dict))
            elif isinstance(item.get("species"), dict):
                species.append(item["species"])
            elif item.get("smiles"):
                species.append(item)

    def _walk_loop(loop: dict):
        for nd in (loop.get("nodes") or []):
            if isinstance(nd, dict):
                species.append(nd)
                if nd.get("off_cycle") is not None:
                    _add_branch_list(nd.get("off_cycle"))
        for ed in (loop.get("edges") or []):
            if isinstance(ed, dict):
                _add_branch_list(ed.get("entering"))
                _add_branch_list(ed.get("leaving"))
        _add_branch_list(loop.get("off_cycle"))

    _walk_loop(args)
    if isinstance(args.get("cycles"), list):
        for cyc in args["cycles"]:
            if isinstance(cyc, dict):
                _walk_loop(cyc)
    _add_branch_list(args.get("bridges"))
    return species


def _smiles_halogens(smi: str) -> set[str]:
    s = (smi or "").strip()
    if not s:
        return set()
    try:
        from rdkit import Chem
        m = Chem.MolFromSmiles(s)
        if m is not None:
            return {a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum() in (17, 35, 53)}
    except Exception:
        pass
    return set(re.findall(r"Cl|Br|(?<![A-Za-z])I(?![a-z])", s))


def _text_halogens(text: str, *, include_node_ligands: bool = False) -> set[str]:
    s = (text or "").strip()
    if not s:
        return set()
    hals: set[str] = set()
    try:
        from .. import data
        hit = data.lookup_local_dict(s) or data.lookup_builtin(s)
        if hit:
            hit_smi = hit[0] if isinstance(hit, (tuple, list)) else (hit.get("smiles", "") if isinstance(hit, dict) else str(hit))
            if hit_smi:
                hals.update(_smiles_halogens(hit_smi))
    except Exception:
        pass
    cleaned = _METAL_OX_RE.sub(r"\1", s)
    for pat, sym in _NAMED_HALIDE_MAP:
        if pat.search(cleaned):
            hals.add(sym)
    for pat in (_ENTERING_HALIDE_TEXT_RE, _LEAVING_HALIDE_ION_RE, _HALIDE_BYPRODUCT_RE, _COMPACT_HALIDE_NAME_RE):
        for m in pat.finditer(cleaned):
            hals.add(m.group(1))
    if include_node_ligands:
        for m in _NODE_HALIDE_LIGAND_RE.finditer(cleaned):
            h = m.group(1) or m.group(2) or m.group(3)
            if h:
                hals.add(h)
    return hals


def _species_halogens(sp: object, *, include_node_ligands: bool = False) -> set[str]:
    if sp is None:
        return set()
    if isinstance(sp, dict):
        smi = str(sp.get("smiles") or "").strip()
        texts = [str(sp.get(k) or "").strip() for k in ("name", "label", "sublabel")]
    else:
        smi = str(getattr(sp, "smiles", "") or "").strip()
        texts = [str(getattr(sp, k, "") or "").strip() for k in ("name", "label", "sublabel")]
    hals = _smiles_halogens(smi) if smi else set()
    for t in texts:
        if t:
            hals.update(_text_halogens(t, include_node_ligands=include_node_ligands))
    return hals


def _branch_items(raw) -> list[dict]:
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    return []


def _branch_halogens(br: dict, *, include_node_ligands: bool = False) -> set[str]:
    hals: set[str] = set()
    sps = br.get("species")
    if isinstance(sps, dict):
        sps = [sps]
    if isinstance(sps, list):
        for sp in sps:
            hals.update(_species_halogens(sp, include_node_ligands=include_node_ligands))
    if br.get("smiles"):
        hals.update(_smiles_halogens(str(br["smiles"])))
    for k in ("text", "label", "name"):
        if br.get(k):
            hals.update(_text_halogens(str(br[k]), include_node_ligands=include_node_ligands))
    for r_tok in (br.get("reagents") or []):
        hals.update(_text_halogens(str(r_tok or ""), include_node_ligands=include_node_ligands))
    return hals


def _extract_loop_halogens(loop: dict) -> tuple[set[str], set[str], set[str], set[str]]:
    edges = loop.get("edges") if isinstance(loop.get("edges"), list) else []
    nodes = loop.get("nodes") if isinstance(loop.get("nodes"), list) else []
    entering_hals: set[str] = set()
    leaving_hals: set[str] = set()
    node_hals: set[str] = set()
    off_hals: set[str] = set()

    for ed in edges:
        if not isinstance(ed, dict):
            continue
        for br in _branch_items(ed.get("entering")):
            entering_hals.update(_branch_halogens(br))
        for r_tok in (ed.get("reagents") or []):
            entering_hals.update(_text_halogens(str(r_tok or "")))
        for br in _branch_items(ed.get("leaving")):
            leaving_hals.update(_branch_halogens(br))

    def _walk_off(raw_off) -> None:
        for oc in _branch_items(raw_off):
            if str(oc.get("kind") or "").strip().lower() == "precatalyst":
                continue
            off_hals.update(_branch_halogens(oc, include_node_ligands=True))

    for nd in nodes:
        if not isinstance(nd, dict):
            continue
        node_hals.update(_species_halogens(nd, include_node_ligands=True))
        if isinstance(nd.get("species"), dict):
            node_hals.update(_species_halogens(nd["species"], include_node_ligands=True))
        if nd.get("off_cycle") is not None:
            _walk_off(nd.get("off_cycle"))
    _walk_off(loop.get("off_cycle"))
    return entering_hals, node_hals, leaving_hals, off_hals


def _check_cycle_loop_consistency(loop: dict, ctx: str) -> list[str]:
    """检查单个催化循环内部的卤素一致性、中心氧化态完整性与 leaving 支路前导负号冗余。"""
    errs: list[str] = []
    edges = loop.get("edges") if isinstance(loop.get("edges"), list) else []
    nodes = loop.get("nodes") if isinstance(loop.get("nodes"), list) else []

    # 检查 leaving 支路前导冗余 "- " / "− "
    for ed in edges:
        if not isinstance(ed, dict):
            continue
        for br in _branch_items(ed.get("leaving")):
            ltxt = str(br.get("text") or "").strip()
            if ltxt and _LEADING_MINUS_LEAVING_RE.match(ltxt):
                cleaned = re.sub(r"^[-−]\s+", "", ltxt)
                errs.append(
                    f"{ctx}leaving 支路文本 {ltxt!r} 不应以冗余的 '- '/'− ' 开头"
                    f"（离去箭头本身已表示脱除，请直接写为 {cleaned!r}）"
                )

    entering_hals, node_hals, leaving_hals, off_hals = _extract_loop_halogens(loop)
    other_hals = node_hals | leaving_hals | off_hals
    if len(entering_hals) > 1:
        errs.append(
            f"{ctx}entering 进料卤素冲突：同时出现 {', '.join(sorted(entering_hals))}，请统一卤素类型"
        )
    elif len(entering_hals) == 1:
        exp_hal = next(iter(entering_hals))
        mismatched = other_hals - {exp_hal}
        if mismatched:
            errs.append(
                f"{ctx}跨节点卤素不一致：进料含 {exp_hal}，但环节点/离去基/off_cycle 出现了 "
                f"{', '.join(sorted(mismatched))}，请统一卤素类型"
            )
    elif len(other_hals) > 1:
        errs.append(
            f"{ctx}跨节点卤素不一致：环节点/离去基/off_cycle 同时出现 {', '.join(sorted(other_hals))}，请统一卤素类型"
        )

    # 2. 中心副标题氧化态序列完整性（如 center_sublabel 写了 Ni(0)/Ni(II)/Ni(III) 但环节点出现 Ni(I)）
    csub = str(loop.get("center_sublabel") or "").strip()
    if csub:
        sub_ox_by_metal: dict[str, set[str]] = {}
        for metal, ox in _METAL_OX_RE.findall(csub):
            sub_ox_by_metal.setdefault(metal, set()).add(ox)
        for metal, sub_oxs in sub_ox_by_metal.items():
            if len(sub_oxs) < 2:
                continue
            node_oxs: set[str] = set()
            for nd in nodes:
                if not isinstance(nd, dict):
                    continue
                ntxt = f"{nd.get('name', '')} {nd.get('label', '')}"
                for nm, nox in _METAL_OX_RE.findall(ntxt):
                    if nm == metal:
                        node_oxs.add(nox)
            missing_oxs = node_oxs - sub_oxs
            if missing_oxs:
                miss_str = ", ".join(f"{metal}({ox})" for ox in sorted(missing_oxs))
                errs.append(
                    f"{ctx}center_sublabel ({csub!r}) 遗漏了环节点中存在的氧化态 {miss_str}，请补全中心氧化态标题"
                )

    return errs


def _find_cycle_structure_errors(args: dict) -> list[str]:
    """对 draw_catalytic_cycle 做结构预校验（节点数、空循环、重复/缺失子环 ID、桥接越界）。"""
    errs: list[str] = []
    has_rev = bool(str(args.get("revision_of") or "").strip())
    raw_cycles = args.get("cycles")
    raw_nodes = args.get("nodes")
    raw_edges = args.get("edges")
    raw_bridges = args.get("bridges")

    if has_rev and raw_cycles is None and raw_nodes is None:
        return []

    if raw_cycles is not None:
        if not isinstance(raw_cycles, list) or len(raw_cycles) == 0:
            errs.append("cycles 不能为空数组，请提供 2 个有效子环（单循环请使用 nodes）")
            return errs
        if len(raw_cycles) > 2:
            errs.append(f"双催化循环最多支持 2 个子环，当前收到 {len(raw_cycles)} 个")
            return errs

        min_nodes = 3 if len(raw_cycles) == 1 else 2
        seen_ids: set[str] = set()
        id_map: dict[str, int] = {}
        loop_node_cnts: list[int] = []
        loop_edge_cnts: list[int] = []
        explicit_id_flags: list[bool] = []

        for idx, cyc in enumerate(raw_cycles):
            if not isinstance(cyc, dict):
                errs.append(f"cycles[{idx}] 必须为对象")
                loop_node_cnts.append(0)
                loop_edge_cnts.append(0)
                explicit_id_flags.append(False)
                continue
            cnodes = cyc.get("nodes")
            n_cnt = len(cnodes) if isinstance(cnodes, list) else 0
            loop_node_cnts.append(n_cnt)
            if n_cnt < min_nodes:
                errs.append(f"cycles[{idx}] 至少需要 {min_nodes} 个节点，当前仅 {n_cnt} 个")
            cedges = cyc.get("edges")
            if isinstance(cedges, list) and cedges:
                loop_edge_cnts.append(len(cedges))
                if len(cedges) != n_cnt:
                    errs.append(f"cycles[{idx}] 边数 ({len(cedges)}) 与节点数 ({n_cnt}) 不一致")
            else:
                loop_edge_cnts.append(n_cnt)

            has_id_key = "id" in cyc
            cid = str(cyc.get("id") or "").strip()
            explicit_id_flags.append(bool(cid))
            if has_id_key and not cid:
                errs.append(f"cycles[{idx}] 的 id 不能为空")
            elif cid:
                low = cid.lower()
                if low in seen_ids:
                    errs.append(f"双循环子环 id 重复：{cid!r}")
                else:
                    seen_ids.add(low)
                    id_map[low] = idx
            clbl = str(cyc.get("center_label") or "").strip()
            if clbl:
                id_map.setdefault(clbl.lower(), idx)
            errs.extend(_check_cycle_loop_consistency(cyc, f"cycles[{idx}] "))

        if len(raw_cycles) == 2 and any(explicit_id_flags) and not all(explicit_id_flags):
            errs.append("双循环存在缺失的子环 id，请为两个子环均提供唯一 id 或全部使用整数索引")

        if isinstance(raw_bridges, list):
            for bi, br in enumerate(raw_bridges):
                if not isinstance(br, dict):
                    errs.append(f"bridges[{bi}] 必须为对象")
                    continue

                def _resolve_cref(val, field_name: str) -> int | None:
                    if isinstance(val, bool):
                        errs.append(f"bridges[{bi}].{field_name} 不能为布尔值")
                        return None
                    if isinstance(val, int):
                        if 0 <= val < len(raw_cycles):
                            return val
                        errs.append(f"bridges[{bi}].{field_name} 索引 {val} 越界 [0, {len(raw_cycles) - 1}]")
                        return None
                    if isinstance(val, str):
                        s = val.strip()
                        if not s:
                            errs.append(f"bridges[{bi}].{field_name} 不能为空")
                            return None
                        if s.isdigit():
                            iv = int(s)
                            if 0 <= iv < len(raw_cycles):
                                return iv
                            errs.append(f"bridges[{bi}].{field_name} 索引 {iv} 越界 [0, {len(raw_cycles) - 1}]")
                            return None
                        if s.lower() in id_map:
                            return id_map[s.lower()]
                        errs.append(f"bridges[{bi}].{field_name} 引用了不存在的子环 id {val!r}")
                        return None
                    errs.append(f"bridges[{bi}].{field_name} 类型无效：{val!r}")
                    return None

                fc = _resolve_cref(br.get("from_cycle", 0), "from_cycle")
                tc = _resolve_cref(br.get("to_cycle", 1), "to_cycle")
                if fc is not None and tc is not None and fc == tc:
                    errs.append(f"bridges[{bi}] 起点与终点不能为同一子环 ({fc})")
                for ef, cidx in (("from_edge", fc), ("to_edge", tc)):
                    ev = br.get(ef)
                    if ev is not None and cidx is not None:
                        if isinstance(ev, str) and ev.strip().isdigit():
                            ev = int(ev.strip())
                        ecnt = loop_edge_cnts[cidx]
                        if isinstance(ev, bool) or not isinstance(ev, int) or ev < 0 or (ecnt > 0 and ev >= ecnt):
                            errs.append(f"bridges[{bi}].{ef} 索引 {ev!r} 越界 [0, {max(0, ecnt - 1)}]")
                for nf, cidx in (("from_node", fc), ("to_node", tc)):
                    nv = br.get(nf)
                    if isinstance(nv, int) and not isinstance(nv, bool) and cidx is not None:
                        ncnt = loop_node_cnts[cidx]
                        if nv < 0 or (ncnt > 0 and nv >= ncnt):
                            errs.append(f"bridges[{bi}].{nf} 索引 {nv} 越界 [0, {max(0, ncnt - 1)}]")
                # 双循环桥接语义防呆：SET 严禁连到还原消除/氧化加成；自由基转移严禁连到 Ni(I)
                if fc is not None and tc is not None and fc != tc:
                    br_txt = f"{br.get('kind', '')} {br.get('coupling_mode', '')} {br.get('label', '')} {' '.join(br.get('reagents') or [])}"
                    is_rad_br = ("\u2022" in br_txt) or bool(re.search(r"自由基|radical", br_txt, re.IGNORECASE))
                    is_set_br = (not is_rad_br) and bool(re.search(r"\b(?:set|electron_transfer)\b|单电子|电子转移", br_txt, re.IGNORECASE))
                    t_cyc = raw_cycles[tc] if isinstance(raw_cycles[tc], dict) else {}
                    t_edges = t_cyc.get("edges") if isinstance(t_cyc.get("edges"), list) else []
                    t_nodes = t_cyc.get("nodes") if isinstance(t_cyc.get("nodes"), list) else []
                    te_v = br.get("to_edge")
                    if isinstance(te_v, str) and te_v.strip().isdigit():
                        te_v = int(te_v.strip())
                    if is_set_br and isinstance(te_v, int) and 0 <= te_v < len(t_edges) and isinstance(t_edges[te_v], dict):
                        te_lbl = str(t_edges[te_v].get("label") or t_edges[te_v].get("step_name") or "").strip()
                        if re.search(r"还原消除|氧化加成|reductive\s+elimination|oxidative\s+addition", te_lbl, re.IGNORECASE):
                            errs.append(f"bridges[{bi}] 为 SET 单电子转移桥接，不应连接到非氧化还原步骤 ({te_lbl!r})，请改连 SET 还原/催化剂再生弧段")
                    tn_v = br.get("to_node")
                    if isinstance(tn_v, str) and tn_v.strip().isdigit():
                        tn_v = int(tn_v.strip())
                    if is_rad_br and isinstance(tn_v, int) and 0 <= tn_v < len(t_nodes) and isinstance(t_nodes[tn_v], dict):
                        tn_txt = f"{t_nodes[tn_v].get('name', '')} {t_nodes[tn_v].get('label', '')}"
                        if re.search(r"\bNi\s*\(\s*I\s*\)|\bNi\s*\(\s*1\s*\)", tn_txt):
                            errs.append(f"bridges[{bi}] 为自由基转移桥接，不应连接到 Ni(I) ({tn_txt.strip()!r})，请改连自由基捕获弧段")

        # 双循环跨子环 + bridges 全局卤素一致性校验（阻断 Cycle 0 ↔ Cycle 1 ↔ bridges 串台）
        if not any("卤素" in e for e in errs):
            all_ent: set[str] = set()
            all_other: set[str] = set()
            for cyc in raw_cycles:
                if isinstance(cyc, dict):
                    eh, nh, lh, oh = _extract_loop_halogens(cyc)
                    all_ent.update(eh)
                    all_other.update(nh | lh | oh)
            for br in _branch_items(raw_bridges):
                all_other.update(_branch_halogens(br, include_node_ligands=True))
            combined_hals = all_ent | all_other
            if len(all_ent) > 1 or (len(all_ent) == 1 and (all_other - all_ent)) or len(combined_hals) > 1:
                errs.append(
                    f"双循环跨子环/桥接卤素不一致：全局同时出现 {', '.join(sorted(combined_hals))}，请统一子环与 bridges 卤素类型"
                )
        return errs

    # 单循环结构预校验
    if raw_bridges:
        errs.append("单催化循环不支持 bridges，请通过 cycles 定义双催化循环")
    if not isinstance(raw_nodes, list) or len(raw_nodes) < 3:
        cnt = len(raw_nodes) if isinstance(raw_nodes, list) else 0
        errs.append(f"单催化循环至少需要 3 个节点，当前仅 {cnt} 个")
    elif isinstance(raw_edges, list) and raw_edges and len(raw_edges) != len(raw_nodes):
        errs.append(f"催化循环边数 ({len(raw_edges)}) 必须与节点数 ({len(raw_nodes)}) 一致")
    else:
        errs.extend(_check_cycle_loop_consistency(args, "催化循环 "))
    return errs


def _find_mechanism_species_smiles_errors(args: dict) -> list[str]:
    """校验 draw_mechanism 中所有非占位符物种的 SMILES（含 TS 虚键映射 SMILES）。"""
    raw_stages = args.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return []
    try:
        from rdkit import Chem
        from ..chem2d import depict_mechanism_smiles, describe
    except ImportError:
        return []

    errs: list[str] = []
    for s_idx, st in enumerate(raw_stages):
        if not isinstance(st, dict):
            continue
        st_id = str(st.get("id") or f"stage_{s_idx + 1}")
        st_kind = str(st.get("kind") or "species").strip().lower()
        raw_pbs = st.get("partial_bonds") if isinstance(st.get("partial_bonds"), list) else []
        pb_tuples: list[tuple[int, int, str]] = []
        for pb in raw_pbs:
            if isinstance(pb, dict) and pb.get("a_map") is not None and pb.get("b_map") is not None:
                try:
                    pb_tuples.append((int(pb["a_map"]), int(pb["b_map"]), str(pb.get("kind") or "partial")))
                except (TypeError, ValueError):
                    pass

        for sp in (st.get("species") or []):
            if not isinstance(sp, dict) or sp.get("placeholder") or sp.get("coord_template"):
                continue
            smi = str(sp.get("smiles") or "").strip()
            if not smi:
                continue
            lbl = str(sp.get("name") or sp.get("label") or "?").strip()
            if st_kind == "ts" or pb_tuples:
                if Chem.MolFromSmiles(smi, sanitize=False) is None:
                    errs.append(f"阶段 {st_id!r} 过渡态物种 {lbl} 的 SMILES 无效 ({smi})")
                    continue
                try:
                    depict_mechanism_smiles(smi, partial_bonds=pb_tuples or None)
                except Exception as e:
                    errs.append(f"阶段 {st_id!r} 过渡态物种 {lbl} ({smi}) 解析失败：{e}")
            else:
                try:
                    describe(smi)
                except Exception as e:
                    errs.append(f"阶段 {st_id!r} 物种 {lbl} 的 SMILES 无效 ({smi})：{e}")
    return errs


def _find_edit_canvas_smiles_errors(args: dict) -> list[str]:
    try:
        from ..chem2d import describe
    except ImportError:
        return []
    errs: list[str] = []
    ops = args.get("operations")
    if not isinstance(ops, list):
        return []
    for idx, op in enumerate(ops):
        if not isinstance(op, dict):
            continue
        for field in ("new_smiles", "target_smiles"):
            smi = str(op.get(field) or "").strip()
            if not smi:
                continue
            try:
                describe(smi)
            except Exception as e:
                errs.append(f"operations[{idx}].{field} 的 SMILES 无效 ({smi})：{e}")
    return errs


def _validate_markush_core_smiles(core_smiles: str) -> str | None:
    try:
        from rdkit import Chem
    except ImportError:
        return None
    s = (core_smiles or "").strip()
    if not s:
        return None
    if s.count("[") != s.count("]"):
        return f"core_smiles 括号未闭合 ({s})"
    mapped = _MARKUSH_CORE_TOKEN_RE.sub("[*]", s)
    if Chem.MolFromSmiles(mapped) is None:
        return f"core_smiles 无效 ({s})"
    return None


def _find_scope_validation_errors(args: dict) -> list[str]:
    errs: list[str] = []
    core_smi = str(args.get("core_smiles") or "").strip()
    if core_smi:
        cerr = _validate_markush_core_smiles(core_smi)
        if cerr:
            errs.append(cerr)
    hdr = args.get("header_reaction")
    if isinstance(hdr, dict):
        errs.extend(_find_unrescuable_invalid_smiles({"reaction": hdr}))
    return errs


def _find_tool_validation_errors(name: str, args: dict) -> list[str]:
    """全工具提交前 SMILES 与拓扑结构硬校验，覆盖 draw / draw_catalytic_cycle / draw_mechanism / edit_canvas / generate_scope。"""
    if not isinstance(args, dict):
        return []
    if name == "draw":
        return _find_unrescuable_invalid_smiles(args)
    if name == "draw_catalytic_cycle":
        errs = _find_cycle_structure_errors(args)
        errs.extend(_validate_species_smiles(_collect_cycle_species(args), allow_rescue=False, ctx_prefix="催化循环物种 "))
        return errs
    if name == "draw_mechanism":
        errs: list[str] = []
        raw_stages = args.get("stages")
        raw_tpl = str(args.get("template") or "").strip()
        if raw_tpl and not (isinstance(raw_stages, list) and raw_stages):
            try:
                from ..ir.common import IRValidationError
                from ..mechanism_templates import expand_mechanism_template

                expanded = expand_mechanism_template(
                    raw_tpl,
                    args.get("substituents"),
                    title=str(args.get("title") or ""),
                    style=str(args.get("style") or ""),
                    charge_style=str(args.get("charge_style") or ""),
                    expand_walden_3d=args.get("expand_walden_3d"),
                )
            except IRValidationError as e:
                return [str(e)]
            if expanded.kind == "cycle":
                errs = _find_cycle_structure_errors(expanded.payload)
                errs.extend(
                    _validate_species_smiles(
                        _collect_cycle_species(expanded.payload),
                        allow_rescue=False,
                        ctx_prefix="催化循环物种 ",
                    )
                )
                return errs
            errs.extend(_find_mechanism_species_smiles_errors(expanded.payload))
            if not errs:
                errs.extend(_find_mechanism_curved_arrow_errors(expanded.payload))
                errs.extend(_find_mechanism_integrity_errors(expanded.payload))
            return errs
        if (not isinstance(raw_stages, list) or not raw_stages) and not args.get("revision_of"):
            errs.append("draw_mechanism 的 stages 不能为空（可传 template 展开经典机理模板，或传 revision_of 修改已有快照）")
            return errs
        errs.extend(_find_mechanism_species_smiles_errors(args))
        if not errs:
            errs.extend(_find_mechanism_curved_arrow_errors(args))
            errs.extend(_find_mechanism_integrity_errors(args))
        return errs
    if name == "edit_canvas":
        return _find_edit_canvas_smiles_errors(args)
    if name == "generate_scope":
        return _find_scope_validation_errors(args)
    if name == "draw_energy_profile":
        return _find_energy_profile_errors(args)
    if name == "annotate_properties":
        return _find_properties_validation_errors(args)
    if name == "import_structures":
        return _find_import_validation_errors(args)
    return []


def _find_import_validation_errors(args: dict) -> list[str]:
    """校验 import_structures 的 ImportIR 参数及 reaction_steps / si_entries 中无法本地挽救的非法 SMILES。"""
    from ..ir import IRValidationError, ImportIR

    try:
        ImportIR.from_dict(args)
    except IRValidationError as e:
        return [str(e)]
    errs: list[str] = []
    if isinstance(args.get("reaction_steps"), list) and args["reaction_steps"]:
        errs.extend(_find_unrescuable_invalid_smiles({"reaction_steps": args["reaction_steps"]}))
    if isinstance(args.get("si_entries"), list) and args["si_entries"]:
        si_sp = [
            {
                "name": str(it.get("name") or it.get("code") or "").strip(),
                "label": str(it.get("code") or "").strip(),
                "smiles": str(it.get("smiles") or "").strip(),
            }
            for it in args["si_entries"]
            if isinstance(it, dict) and str(it.get("smiles") or "").strip()
        ]
        if si_sp:
            errs.extend(_validate_species_smiles(si_sp, allow_rescue=True, ctx_prefix="SI 化合物 "))
    return errs


def _find_properties_validation_errors(args: dict) -> list[str]:
    """对 annotate_properties（stoichiometry 与 manuscript_audit 模式）执行参数硬校验。"""
    from ..ir import IRValidationError, MANUSCRIPT_AUDIT_MODES, PropertiesIR

    raw_mode = str(args.get("mode") or "").strip().lower()
    is_audit = raw_mode in MANUSCRIPT_AUDIT_MODES or (
        not raw_mode and any(args.get(k) is not None for k in ("folder", "manuscript_dir", "manuscript_audit"))
    )
    if is_audit:
        try:
            PropertiesIR.from_dict(args)
        except IRValidationError as e:
            return [str(e)]
        return []
    is_stoich = raw_mode in ("stoich", "stoichiometry", "stoichiometry_table", "投料表", "当量表") or any(
        args.get(k) is not None
        for k in ("stoich_items", "scale", "scale_mmol", "scale_mg", "expected_yield_pct", "stoichiometry")
    )
    if not is_stoich:
        return []
    try:
        prop_ir = PropertiesIR.from_dict(args)
    except IRValidationError as e:
        return [str(e)]
    errs: list[str] = []
    if prop_ir.stoichiometry is not None:
        sp_dicts = [
            {"name": it.name or it.label, "label": it.label, "smiles": it.smiles}
            for it in prop_ir.stoichiometry.items
            if it.smiles
        ]
        if sp_dicts:
            errs.extend(_validate_species_smiles(sp_dicts, allow_rescue=False, ctx_prefix="投料物料 "))
    return errs


def _find_energy_profile_errors(args: dict) -> list[str]:
    """对 draw_energy_profile 执行能级态数、有限实数能量、非空标签、合法单位与 PES 拓扑硬校验。"""
    from ..ir import EnergyProfileIR, IRValidationError, normalize_energy_unit, validate_energy_profile_topology

    has_rev = bool(str(args.get("revision_of") or "").strip())
    has_data = any(
        args.get(k) is not None
        for k in ("states", "levels", "steps", "points", "paths", "pathways", "curves", "series")
    )
    if has_rev and not has_data:
        if args.get("unit") is not None:
            try:
                normalize_energy_unit(args.get("unit"))
            except IRValidationError as e:
                return [str(e)]
        return []
    try:
        ir = EnergyProfileIR.from_dict(args)
    except IRValidationError as e:
        return [str(e)]
    return validate_energy_profile_topology(ir)


def _find_mechanism_curved_arrow_errors(args: dict) -> list[str]:
    """对 draw_mechanism 中的电子推动弯箭头做确定性化学硬伤校验（防反向推入负离子超价、防共轭共振漏画协同第二箭）。"""
    raw_stages = args.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return []
    try:
        from ..chem2d import depict_mechanism_smiles, match_mechanism_endpoint
        from ..ir import MechanismIR
    except Exception:
        return []
    try:
        mir = MechanismIR.from_dict(args)
    except Exception:
        return []

    errs: list[str] = []
    for st in mir.stages:
        if not st.curved_arrows:
            continue
        if st.kind == "ts":
            errs.append(
                f"过渡态 stage (id={st.id!r}, kind='ts') 方括号内严禁绘制弯箭头 (curved_arrows)；"
                "弯箭头仅允许画在基态反应物或碳正离子等中间体 stage 上，请将 curved_arrows 移至对应反应物/中间体 stage。"
            )
            continue
        mols: list = []
        for sp in st.species:
            if sp.placeholder or not sp.smiles:
                mols.append(None)
                continue
            try:
                mols.append(depict_mechanism_smiles(sp.smiles).mol2d)
            except Exception:
                mols.append(None)

        def _resolve_ep(ep):
            cands = (
                [(ep.species_index, mols[ep.species_index])]
                if (ep.species_index is not None and 0 <= ep.species_index < len(mols))
                else list(enumerate(mols))
            )
            for s_idx, m in cands:
                if m is None:
                    continue
                hit = match_mechanism_endpoint(
                    m,
                    kind=ep.kind,
                    atom_map=ep.atom_map,
                    bond_maps=ep.bond_maps,
                    smarts=ep.smarts,
                    smarts_index=ep.smarts_index,
                    smarts_index2=ep.smarts_index2,
                    site=ep.site,
                    occurrence=ep.occurrence,
                )
                if hit is not None:
                    return s_idx, m, hit[0], hit[1]
            return None

        for ca_idx, ca in enumerate(st.curved_arrows, 1):
            src_hit = _resolve_ep(ca.from_ep)
            dst_hit = _resolve_ep(ca.to_ep)
            if src_hit is None or dst_hit is None:
                errs.append(
                    f"阶段 {st.id!r} 第 {ca_idx} 条弯箭头的{'起点' if src_hit is None else '终点'}无法匹配到物种原子/键，"
                    "请检查 atom_map / bond_maps / species_index 是否与 SMILES 严格一致"
                )
                continue
            _, _, s_kind, _ = src_hit
            _, d_mol, d_kind, d_idxs = dst_hit
            if ca.electrons == 2 and d_kind == "atom":
                d_atom = d_mol.atoms[d_idxs[0]]
                # 2e- 箭头禁止直接指向已带负电荷的富电子原子（如 O-），否则导致氧/碳超价
                if d_atom.charge < 0:
                    errs.append(
                        f"阶段 {st.id!r} 第 {ca_idx} 条弯箭头将双电子推向已带负电荷的 {d_atom.symbol}- 原子，违反电子流向与价键规则；"
                        "电子应从负电荷/孤对电子原子出发指向相邻键，再由相邻 π 键推向末端原子"
                    )

        # 3 原子共轭负离子共振（如烯醇负离子 CH2=C(O-)CH3 ↔ -CH2-C(=O)CH3）至少需要 2 条协同弯箭头
        if st.kind == "resonance" and len(st.curved_arrows) == 1 and len(mols) >= 2 and mols[0] is not None:
            m0 = mols[0]
            has_anion = any(a.charge < 0 for a in m0.atoms)
            has_pi = any(b.order >= 2 for b in m0.bonds)
            if has_anion and has_pi:
                errs.append(
                    f"共振阶段 {st.id!r} 包含带负电荷原子与共轭 π 键，仅画了 1 条弯箭头不完整；"
                    "请协同画出 2 条双电子弯箭头（例如 ① 从负电荷原子 O- 指向 C-O 单键成双键，② 从 C=C π 键指向末端碳原子）并指定 species_index=0"
                )
    return errs


_HALIDE_SYMBOLS: dict[int, str] = {9: "F", 17: "Cl", 35: "Br", 53: "I"}
_HOMOLYSIS_OR_RAD_ARROW_RE = re.compile(
    r"(?:h\s*[νv]|Δ|heat|aibn|peroxide|光解|均裂|自由基|\bSET\b|[+-]\s*e[-−⁻])",
    re.IGNORECASE,
)
_DEPROTONATION_OR_BASE_RE = re.compile(
    r"(?:[-−]\s*H\s*[+⁺]|H3O\s*[+⁺]|OH3\s*[+⁺]|deproton|去质子|脱质子|"
    r"(?:^|[\s,;，；+])(?:OH-|HO-|OH⁻|HO⁻|NaOH|KOH|Et3N|NEt3|pyridine|Py|DBU|K2CO3|NaHCO3|Na2CO3|t-?BuOK|NaOMe|NaOEt|base|碱)(?:[\s,;，；]|$))",
    re.IGNORECASE,
)
_HYDROXIDE_NAME_RE = re.compile(
    r"(?:^|[\s,;，；+])(?:OH[-−⁻]|HO[-−⁻]|hydroxide|氢氧根)(?:[\s,;，；]|$)",
    re.IGNORECASE,
)


def _find_mechanism_integrity_errors(args: dict) -> list[str]:
    """对 draw_mechanism 执行闭壳层 TS 化学完整性（亲核试剂丢 H / 虚假卤素自由基）与步级质量/电荷守恒预提交拦截。"""
    raw_stages = args.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return []
    try:
        from collections import Counter
        from rdkit import Chem
        from ..ir import MechanismIR
        from ..mechanism import _parse_arrow_charge_delta, _parse_bracket_charge_int
    except Exception:
        return []
    try:
        mir = MechanismIR.from_dict(args)
    except Exception:
        return []

    errs: list[str] = []
    stage_by_id = {st.id: st for st in mir.stages}
    in_arrows: dict[str, list] = {st.id: [] for st in mir.stages}
    out_arrows: dict[str, list] = {st.id: [] for st in mir.stages}
    for ar in mir.arrows:
        if ar.from_stage in stage_by_id and ar.to_stage in stage_by_id:
            in_arrows[ar.to_stage].append(ar)
            out_arrows[ar.from_stage].append(ar)

    def _stage_has_hydroxide(st) -> bool:
        for sp in st.species:
            if _HYDROXIDE_NAME_RE.search(sp.name or "") or _HYDROXIDE_NAME_RE.search(sp.label or ""):
                return True
            smi = (sp.smiles or "").strip()
            if not smi:
                continue
            for seg in smi.split("."):
                seg = seg.strip()
                if not seg:
                    continue
                m = Chem.MolFromSmiles(seg)
                if m is not None and m.GetNumAtoms() == 1:
                    a = m.GetAtomWithIdx(0)
                    if a.GetAtomicNum() == 8 and a.GetFormalCharge() == -1 and a.GetTotalNumHs() == 1:
                        return True
        return False

    def _stage_stats(st) -> dict | None:
        if st.kind == "resonance" or not st.species or st.coord_template:
            return None
        if any(sp.placeholder or sp.coord_template or not (sp.smiles or "").strip() for sp in st.species):
            return None
        heavy: Counter[int] = Counter()
        h_total = 0
        chg_sum = 0
        has_rad = False
        if st.kind == "ts" or st.partial_bonds:
            merged = ".".join((sp.smiles or "").strip() for sp in st.species)
            raw = Chem.MolFromSmiles(merged, sanitize=False)
            if raw is None:
                return None
            try:
                raw.UpdatePropertyCache(strict=False)
            except Exception:
                pass
            for a in raw.GetAtoms():
                z = a.GetAtomicNum()
                if z > 1:
                    heavy[z] += 1
                    h_total += a.GetTotalNumHs()
                elif z == 1:
                    h_total += 1
                chg_sum += a.GetFormalCharge()
        else:
            for sp in st.species:
                m = Chem.MolFromSmiles((sp.smiles or "").strip())
                if m is None:
                    return None
                c = max(1, int(getattr(sp, "coeff", 1) or 1))
                for a in m.GetAtoms():
                    z = a.GetAtomicNum()
                    if z > 1:
                        heavy[z] += c
                        h_total += a.GetTotalNumHs() * c
                    elif z == 1:
                        h_total += c
                    chg_sum += a.GetFormalCharge() * c
                    if a.GetNumRadicalElectrons() > 0:
                        has_rad = True
        return {"heavy": heavy, "h": h_total, "charge": chg_sum, "has_radical": has_rad}

    stats_by_id = {st.id: _stage_stats(st) for st in mir.stages}

    # 0. SN2 碳过渡态反回退硬校验：禁止在 kind="ts" 中使用无虚线部分键的碳 trigonal_bipyramid 或 5 实键五价碳
    raw_stages_by_id = {
        str(s.get("id") or ""): s for s in raw_stages if isinstance(s, dict)
    }
    for st in mir.stages:
        if st.kind != "ts":
            continue
        raw_st = raw_stages_by_id.get(st.id, {})
        raw_st_tpl = str(raw_st.get("coord_template") or "").strip().lower()
        tpl_checks: list[tuple[str, dict]] = []
        if raw_st_tpl:
            tpl_checks.append((raw_st_tpl, dict(st.template_params or {})))
        raw_sps = raw_st.get("species") if isinstance(raw_st.get("species"), list) else []
        for sp_idx, sp in enumerate(st.species):
            raw_sp_tpl = (
                str(raw_sps[sp_idx].get("coord_template") or "").strip().lower()
                if sp_idx < len(raw_sps) and isinstance(raw_sps[sp_idx], dict)
                else (sp.coord_template or "").strip().lower()
            )
            if raw_sp_tpl:
                tpl_checks.append((raw_sp_tpl, dict(sp.template_params or {})))
        for rtpl, rtp in tpl_checks:
            if rtpl in ("trigonal_bipyramid", "trigonal_bipyramidal", "tbp"):
                c_sym = str(rtp.get("center") or rtp.get("metal") or "").strip()
                ax_disp = str(rtp.get("axial_display") or "").strip().lower()
                if c_sym == "C" and ax_disp != "dash" and not st.partial_bonds:
                    errs.append(
                        f"过渡态 stage {st.id!r} 对碳中心使用了无虚线部分键的 coord_template='trigonal_bipyramid'；"
                        "SN2 过渡态必须使用点号拼接 SMILES 配合 partial_bonds（forming/breaking）绘制水平虚线部分键 HO···C···Br"
                    )
        if not st.partial_bonds:
            for sp in st.species:
                smi = (sp.smiles or "").strip()
                if sp.placeholder or not smi:
                    continue
                raw_m = Chem.MolFromSmiles(smi, sanitize=False)
                if raw_m is None:
                    continue
                try:
                    raw_m.UpdatePropertyCache(strict=False)
                except Exception:
                    pass
                if any(
                    a.GetAtomicNum() == 6 and (a.GetDegree() >= 5 or a.GetDegree() + a.GetTotalNumHs() >= 5)
                    for a in raw_m.GetAtoms()
                ):
                    errs.append(
                        f"过渡态 stage {st.id!r} 包含 5 配位实键碳 ({smi}) 且缺少 partial_bonds；"
                        "SN2 过渡态严禁画 5 条实键五价碳，请用点号拼接物种并声明 partial_bonds（forming/breaking）"
                    )
                    break

    # 1. 闭壳层 SN2 过渡态 SMILES 化学完整性护栏（亲核试剂 O 丢 H / 中性孤立卤素引发虚假自由基）
    for st in mir.stages:
        if st.kind != "ts" or not st.partial_bonds:
            continue
        non_ph_smis = [(sp.smiles or "").strip() for sp in st.species if not sp.placeholder and (sp.smiles or "").strip()]
        if not non_ph_smis:
            continue
        raw_ts = Chem.MolFromSmiles(".".join(non_ph_smis), sanitize=False)
        if raw_ts is None:
            continue
        try:
            raw_ts.UpdatePropertyCache(strict=False)
        except Exception:
            pass
        amap = {a.GetAtomMapNum(): a for a in raw_ts.GetAtoms() if a.GetAtomMapNum() > 0}
        forming_maps = {pb.a_map for pb in st.partial_bonds if pb.kind in ("forming", "partial")} | {
            pb.b_map for pb in st.partial_bonds if pb.kind in ("forming", "partial")
        }
        all_pb_maps = {pb.a_map for pb in st.partial_bonds} | {pb.b_map for pb in st.partial_bonds}

        in_stages = [stage_by_id[ar.from_stage] for ar in in_arrows.get(st.id, ())]
        out_stages = [stage_by_id[ar.to_stage] for ar in out_arrows.get(st.id, ())]
        in_arrow_txt = " ".join(
            " ".join(ar.reagents_above + ar.conditions_below) for ar in in_arrows.get(st.id, ())
        )
        is_homolysis_ts = bool(_HOMOLYSIS_OR_RAD_ARROW_RE.search(in_arrow_txt))
        has_oh_reactant = any(_stage_has_hydroxide(rs) for rs in in_stages)

        if has_oh_reactant:
            for mk in sorted(forming_maps):
                a = amap.get(mk)
                if a is not None and a.GetAtomicNum() == 8 and a.GetDegree() == 0 and a.GetTotalNumHs() == 0:
                    errs.append(
                        "SN2 过渡态中亲核试剂 O 丢失了 H 原子（不能写 [O-] 或 [O]，请使用 [OH-:1].[CH3:2][Br:3]）"
                    )
                    break

        is_ionic_sn2_ts = (
            not is_homolysis_ts
            and (
                len(st.partial_bonds) >= 2
                or bool(st.bracket_charge)
                or any(an.symbol in ("delta_plus", "delta_minus") for an in st.annotations)
                or any((stats_by_id.get(s.id) or {}).get("charge", 0) != 0 for s in in_stages + out_stages)
            )
        )
        if is_ionic_sn2_ts:
            for mk in sorted(all_pb_maps):
                a = amap.get(mk)
                if (
                    a is not None
                    and a.GetAtomicNum() in _HALIDE_SYMBOLS
                    and a.GetDegree() == 0
                    and a.GetFormalCharge() == 0
                    and a.GetTotalNumHs() == 0
                ):
                    sym = _HALIDE_SYMBOLS[a.GetAtomicNum()]
                    errs.append(
                        f"SN2 过渡态中离去基团 [{sym}:{mk}] 为无共价键的中性原子，会引入虚假自由基电子；"
                        '请保持与底物碳共价连接或标明离子形式（如 [OH-:1].[CH3:2][Br:3] 并设置 bracket_charge="-"）'
                    )
                    break

    # 2. 步级质量与电荷守恒预提交护栏
    eff_charge: dict[str, int] = {}
    for st in mir.stages:
        stt = stats_by_id.get(st.id)
        if stt is None:
            continue
        q = int(stt["charge"])
        if q == 0 and st.kind == "ts":
            bc_q = _parse_bracket_charge_int((st.bracket_charge or "").strip().replace("-", "\u2212"))
            if bc_q is not None and bc_q != 0:
                q = bc_q
            else:
                for ar in in_arrows.get(st.id, ()):
                    if ar.from_stage in eff_charge:
                        q = eff_charge[ar.from_stage] + _parse_arrow_charge_delta(
                            ar.reagents_above, ar.conditions_below
                        )
                        if q != 0:
                            break
        eff_charge[st.id] = q

    for ar in mir.arrows:
        from_st = stage_by_id.get(ar.from_stage)
        to_st = stage_by_id.get(ar.to_stage)
        if from_st is None or to_st is None:
            continue
        f_stat = stats_by_id.get(from_st.id)
        t_stat = stats_by_id.get(to_st.id)
        if f_stat is None or t_stat is None:
            continue

        arrow_txt = " , ".join(list(ar.reagents_above or ()) + list(ar.conditions_below or ()))
        is_rad_step = (
            any(ca.electrons == 1 for ca in from_st.curved_arrows)
            or f_stat["has_radical"]
            or t_stat["has_radical"]
            or bool(_HOMOLYSIS_OR_RAD_ARROW_RE.search(arrow_txt))
        )
        if is_rad_step:
            # 纯单步均裂质量守恒防呆（如 Br2 --(hν)--> Br• 缺少另一半自由基且箭头无离去标注）
            if (
                from_st.kind == "species"
                and to_st.kind == "species"
                and (any(ca.electrons == 1 for ca in from_st.curved_arrows) or t_stat["has_radical"])
                and not f_stat["has_radical"]
                and not _HOMOLYSIS_LEAVING_RE.search(arrow_txt)
            ):
                f_heavy = f_stat["heavy"]
                t_heavy = t_stat["heavy"]
                f_total = sum(f_heavy.values())
                t_total = sum(t_heavy.values())
                if (
                    f_total >= 2
                    and 0 < t_total < f_total
                    and all(t_heavy[z] <= f_heavy[z] for z in t_heavy)
                ):
                    missing_parts = [
                        f"{_ATOM_SYM_MAP.get(z, f'Z{z}')}×{f_heavy[z] - t_heavy[z]}"
                        for z in sorted(f_heavy)
                        if f_heavy[z] > t_heavy[z]
                    ]
                    errs.append(
                        f"均裂步骤 {ar.from_stage} -> {ar.to_stage} 重原子质量不守恒"
                        f"（产物缺少 {', '.join(missing_parts)}；例如 Br2 均裂应列出两个独立自由基 [Br] + [Br] 或设 coeff=2 输出 2 Br•，"
                        "或在箭头条件标注离去副产物）。"
                    )
            continue

        q_from = eff_charge.get(from_st.id, f_stat["charge"])
        q_to = eff_charge.get(to_st.id, t_stat["charge"])
        arrow_q_delta = _parse_arrow_charge_delta(ar.reagents_above, ar.conditions_below)

        # (a) 丢失卤素离去基团（如 t-BuBr -> t-Bu+ 既未写 '- Br-' 也未在产物中列出 [Br-]）
        halide_missing = False
        if q_to > 0 and q_to > q_from:
            for hz, hsym in _HALIDE_SYMBOLS.items():
                if f_stat["heavy"][hz] > t_stat["heavy"][hz]:
                    halide_mentioned = bool(
                        re.search(
                            rf"(?:^|[\s,;，；+−-])(?:H?{hsym})(?:[-−⁻]|[\s,;，；]|$)",
                            arrow_txt,
                        )
                    )
                    if not halide_mentioned:
                        errs.append(
                            f"步骤 {ar.from_stage} -> {ar.to_stage} 缺少离去基团 {hsym}⁻"
                            f"（请在箭头条件写 '- {hsym}-' 或在产物加入 [{hsym}-] 以保证质量与电荷守恒）。"
                        )
                        halide_missing = True
                        break

        # (b) 正电荷/质子凭空消失（如 TS2(+1) / t-BuOH2+ -> t-BuOH 既未写 '- H+' 也未在产物补全 [OH3+]）
        if not halide_missing and q_from > 0:
            expected_q = q_from + arrow_q_delta
            if q_to < expected_q and not _DEPROTONATION_OR_BASE_RE.search(arrow_txt):
                errs.append(
                    f"步骤 {ar.from_stage} -> {ar.to_stage} 电荷/质子不守恒"
                    "（正电荷或质子凭空消失，请补全质子化中间体或在箭头条件标注 '- H+' / 产物补全 [OH3+]）。"
                )

    return errs
