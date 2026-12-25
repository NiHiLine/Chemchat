"""自检：把生成的 .cdxml 读回成分子，与原始 SMILES 比对（含手性）。

cdxml_to_molblocks 是纯 Python（可单独测试）：解析我们自己生成的 CDXML，转成标准 V2000 MolBlock，
楔形/虚线键按 MolBlock 约定（窄端在前）。compare 用 RDKit 读 MolBlock——和读 .mol 文件走同一条
RDKit 路径（含楔形键 → 手性、坐标 → 双键 E/Z 的识别）。这样检查的是最终写出的文件，而不是中间变量。"""
from __future__ import annotations
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

_SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
            "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
            "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()
_SCALE = 14.4 / 1.5            # pt → Å（键长 14.4pt ↔ 1.5Å）


_WEDGE = {"WedgeBegin": (1, False), "WedgeEnd": (1, True),
          "WedgedHashBegin": (6, False), "WedgedHashEnd": (6, True)}


def top_fragments(root):
    """文档里的顶层结构片段。ChemDraw 导出的缩写基团（Nickname）在 <n> 里嵌套了 <fragment>，不能算作独立结构。"""
    out = []

    def walk(el):
        for ch in el:
            if ch.tag == "fragment":
                out.append(ch)
            elif ch.tag != "n":
                walk(ch)
    walk(root)
    return out


_RADICAL_MAP = {"Singlet": 1, "Doublet": 2, "Triplet": 3}
_RADICAL_SYM_MAP = {"RadicalSinglet": 1, "RadicalDoublet": 2, "RadicalTriplet": 3}


def _parse_molblock_bond_order(order_raw: str | None) -> int:
    raw = (order_raw or "1").strip().lower()
    if raw in ("1.5", "aromatic"):
        return 4
    try:
        val = int(float(raw))
        return val if val in (1, 2, 3, 4) else 1
    except ValueError:
        # 非数字零价键（如 hydrogen / dative / ionic / threecenter）读回为 1 以保持 V2000 连通拓扑
        return 1


def _frag_needs_nickname_expansion(frag: ET.Element) -> bool:
    """判断 <fragment> 是否包含嵌套缩写片段、Nickname 节点或可识别的多重原子化学缩写标签。"""
    try:
        from .properties import _NICKNAME_SMILES, _SINGLE_ATOM_LABELS, _normalize_nickname_label
    except Exception:
        return any(
            (n.find("fragment") is not None) or ((n.get("NodeType") or "").strip() == "Nickname")
            for n in frag.findall("n")
        )
    for n in frag.findall("n"):
        if n.find("fragment") is not None:
            return True
        if (n.get("NodeType") or "").strip() == "Nickname":
            return True
        if n.get("Element") is None:
            norm_txt = _normalize_nickname_label(_node_text(n))
            if norm_txt and norm_txt in _NICKNAME_SMILES and norm_txt not in _SINGLE_ATOM_LABELS:
                return True
    return False


def _mol_to_stereo_molblock(mol) -> str:
    """将 RDKit Mol 导出为保留 2D 手性/楔形键的 V2000 MolBlock。"""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor

    out = Chem.Mol(mol)
    if out.GetNumConformers() == 0:
        rdDepictor.Compute2DCoords(out)
    try:
        Chem.WedgeMolBonds(out, out.GetConformer())
    except Exception:
        pass
    mb = Chem.MolToMolBlock(out)
    # 校验 MolBlock 读回未丢失立体构型；若紧凑接枝坐标导致歧义，则重新生成 2D 坐标后再写 MolBlock
    try:
        exp_smi = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)
        rt = Chem.MolFromMolBlock(mb, sanitize=True, removeHs=True)
        if rt is None or Chem.MolToSmiles(rt, isomericSmiles=True) != exp_smi:
            tmp = Chem.Mol(mol)
            rdDepictor.Compute2DCoords(tmp)
            Chem.WedgeMolBonds(tmp, tmp.GetConformer())
            mb2 = Chem.MolToMolBlock(tmp)
            rt2 = Chem.MolFromMolBlock(mb2, sanitize=True, removeHs=True)
            if rt2 is not None and Chem.MolToSmiles(rt2, isomericSmiles=True) == exp_smi:
                return mb2
    except Exception:
        pass
    return mb


def _is_coord_fragment(frag: ET.Element) -> bool:
    return any(ot.get("Name") == "ChemChat_Coord" for ot in frag.findall("objecttag"))


def cdxml_to_molblocks(xml: str) -> list[str]:
    root = ET.fromstring(xml)
    blocks = []
    for frag in top_fragments(root):
        is_coord = _is_coord_fragment(frag)
        if not is_coord and _frag_needs_nickname_expansion(frag):
            from .properties import fragment_to_mol

            mol, reason = fragment_to_mol(frag, keep_stereo=True)
            if mol is None:
                raise ValueError(reason or "含缩写基团（Nickname），无法读回核对")
            blocks.append(_mol_to_stereo_molblock(mol))
            continue

        rep_radicals: dict[str, int] = {}
        for g in frag.findall("graphic"):
            if (g.get("GraphicType") or "").strip() != "Symbol":
                continue
            stype = (g.get("SymbolType") or "").strip()
            rep = g.find("represent")
            if rep is None or (rep.get("attribute") or "").strip() != "Radical":
                continue
            oid = (rep.get("object") or "").strip()
            if not oid:
                continue
            if stype in _RADICAL_SYM_MAP:
                rep_radicals[oid] = _RADICAL_SYM_MAP[stype]
            elif stype == "Electron":
                rep_radicals[oid] = 3 if rep_radicals.get(oid, 0) >= 2 else 2

        idx, atoms, charges, radicals = {}, [], [], []
        for n in frag.findall("n"):
            if not is_coord and n.find("fragment") is not None:
                raise ValueError("含缩写基团（Nickname），无法读回核对")
            x, y = (float(v) for v in n.get("p").split()[:2])
            z = int(n.get("Element", "6"))
            if z < 1 or z > len(_SYMBOLS):
                raise ValueError(f"unsupported element number {z}")
            nid = n.get("id")
            idx[nid] = len(atoms) + 1
            atoms.append((x / _SCALE, -y / _SCALE, _SYMBOLS[z - 1]))      # y 翻回向上
            charges.append(int(n.get("Charge", "0")))
            rad = _RADICAL_MAP.get((n.get("Radical") or "").strip(), 0)
            if not rad and nid:
                rad = rep_radicals.get(nid, 0)
            if not rad:
                for ot in n.findall("objecttag"):
                    if ot.get("Name") == "ChemChat_Mech":
                        val = (ot.get("Value") or "").strip()
                        if val.startswith("radical_atom:"):
                            try:
                                rnum = int(val.split(":", 1)[1] or "1")
                            except ValueError:
                                rnum = 1
                            rad = 3 if rnum >= 2 else 2
                            break
            radicals.append(rad)
        bonds = []
        for b in frag.findall("b"):
            a_id, b_id = b.get("B"), b.get("E")
            if a_id not in idx or b_id not in idx:
                continue                                                   # 连到文本/外部连接点的键，忽略
            flag, swap = _WEDGE.get(b.get("Display", ""), (0, False))
            if swap:                                                       # WedgeEnd：窄端在 E，MolBlock 要求窄端在前
                a_id, b_id = b_id, a_id
            o = _parse_molblock_bond_order(b.get("Order"))
            bonds.append((idx[a_id], idx[b_id], o, flag))
        lines = ["", "  chemchat selfcheck", "",
                 f"{len(atoms):3d}{len(bonds):3d}  0  0  1  0  0  0  0  0999 V2000"]
        for x, y, sym in atoms:
            lines.append(f"{x:10.4f}{y:10.4f}{0.0:10.4f} {sym:<3} 0  0  0  0  0  0  0  0  0  0  0  0")
        for a, b, o, s_ in bonds:
            lines.append(f"{a:3d}{b:3d}{o:3d}{s_:3d}")
        chg = [(i + 1, c) for i, c in enumerate(charges) if c]
        for k in range(0, len(chg), 8):
            part = chg[k:k + 8]
            lines.append(f"M  CHG{len(part):3d}" + "".join(f" {i:3d} {c:3d}" for i, c in part))
        rad_list = [(i + 1, r) for i, r in enumerate(radicals) if r]
        for k in range(0, len(rad_list), 8):
            part = rad_list[k:k + 8]
            lines.append(f"M  RAD{len(part):3d}" + "".join(f" {i:3d} {r:3d}" for i, r in part))
        lines.append("M  END")
        blocks.append("\n".join(lines) + "\n")
    return blocks


def _safe_mol_to_inchi(mol) -> str:
    from rdkit import Chem, rdBase
    try:
        with rdBase.BlockLogs():
            return Chem.MolToInchi(mol) or ""
    except Exception:
        return ""


def compare(expected_smiles: str, molblock: str) -> dict:
    """返回 dict(status=ok|stereo_mismatch|mismatch|error, expected, got, inchi_match, detail)。"""
    from rdkit import Chem
    exp = Chem.MolFromSmiles(expected_smiles)
    got = Chem.MolFromMolBlock(molblock, sanitize=True, removeHs=True)
    if exp is None or got is None:
        return dict(
            status="error",
            detail="读回失败：无法解析 " + ("SMILES" if exp is None else "文件内容"),
            inchi_match=False,
        )
    e, g = Chem.MolToSmiles(exp), Chem.MolToSmiles(got)
    exp_inchi = _safe_mol_to_inchi(exp)
    got_inchi = _safe_mol_to_inchi(got)
    inchi_match = bool(exp_inchi and got_inchi and exp_inchi == got_inchi)
    if e == g:
        return dict(status="ok", expected=e, got=g, inchi_match=inchi_match, detail="")
    if Chem.MolToSmiles(exp, isomericSmiles=False) == Chem.MolToSmiles(got, isomericSmiles=False):
        return dict(
            status="stereo_mismatch",
            expected=e,
            got=g,
            inchi_match=inchi_match,
            detail="平面结构一致，但立体构型不一致（可能画成了对映体/异构体）",
        )
    return dict(
        status="mismatch",
        expected=e,
        got=g,
        inchi_match=inchi_match,
        detail="读回的结构与期望不一致",
    )


_SITE_RE = re.compile(r"^(?:R\d*|R'+|X|Ar|\*)$")
_SITE_NODE_TYPES = frozenset({"GenericNickname", "Unspecified", "Variable", "ExternalConnectionPoint"})


@dataclass
class CoreParse:
    """从选区或文档 CDXML 解析出的母核信息。"""
    molblock: str
    sites: dict[int, str] = field(default_factory=dict)
    site_order: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _node_text(node: ET.Element) -> str:
    parts: list[str] = []
    for t in node.findall("t"):
        runs = [s.text or "" for s in t.findall("s")]
        if runs:
            parts.append("".join(runs))
        elif t.text:
            parts.append(t.text)
    return "".join(parts).strip()


def _detect_site_label(node: ET.Element) -> str | None:
    txt = _node_text(node)
    node_type = (node.get("NodeType") or "").strip()
    gn = (node.get("GenericNickname") or "").strip()
    if node_type in _SITE_NODE_TYPES:
        cand = gn or txt
        if not cand and node_type == "ExternalConnectionPoint":
            cand = "*"
        return cand or "R"
    if gn:
        return gn
    if txt and _SITE_RE.match(txt):
        return txt
    return None


def _frag_to_core(frag: ET.Element) -> tuple[str, dict[int, str], list[str]]:
    idx: dict[str, int] = {}
    atoms: list[tuple[float, float, str]] = []
    charges: list[int] = []
    rgps: list[tuple[int, int]] = []
    sites: dict[int, str] = {}
    site_order: list[str] = []

    for n in frag.findall("n"):
        site_label = _detect_site_label(n)
        if site_label is None and n.find("fragment") is not None:
            raise ValueError(
                "母核包含未展开的缩写基团（Nickname），请先在 ChemDraw 中执行 Structure → Expand Label 展开后再试，或直接提供母核 SMILES。"
            )
        p_attr = n.get("p") or "0 0"
        x, y = (float(v) for v in p_attr.split()[:2])
        idx[n.get("id")] = len(atoms) + 1
        if site_label is not None:
            rgp_id = len(rgps) + 1
            atoms.append((x / _SCALE, -y / _SCALE, "R#"))
            charges.append(0)
            rgps.append((len(atoms), rgp_id))
            sites[rgp_id] = site_label
            if site_label not in site_order:
                site_order.append(site_label)
        else:
            z = int(n.get("Element", "6"))
            if z < 1 or z > len(_SYMBOLS):
                raise ValueError(f"unsupported element number {z}")
            atoms.append((x / _SCALE, -y / _SCALE, _SYMBOLS[z - 1]))
            charges.append(int(n.get("Charge", "0")))

    bonds = []
    for b in frag.findall("b"):
        a_id, b_id = b.get("B"), b.get("E")
        if a_id not in idx or b_id not in idx:
            continue
        flag, swap = _WEDGE.get(b.get("Display", ""), (0, False))
        if swap:
            a_id, b_id = b_id, a_id
        o = _parse_molblock_bond_order(b.get("Order"))
        bonds.append((idx[a_id], idx[b_id], o, flag))

    lines = [
        "",
        "  chemchat core",
        "",
        f"{len(atoms):3d}{len(bonds):3d}  0  0  1  0  0  0  0  0999 V2000",
    ]
    for x, y, sym in atoms:
        lines.append(f"{x:10.4f}{y:10.4f}{0.0:10.4f} {sym:<3} 0  0  0  0  0  0  0  0  0  0  0  0")
    for a, b, o, s_ in bonds:
        lines.append(f"{a:3d}{b:3d}{o:3d}{s_:3d}")
    chg = [(i + 1, c) for i, c in enumerate(charges) if c]
    for k in range(0, len(chg), 8):
        part = chg[k:k + 8]
        lines.append(f"M  CHG{len(part):3d}" + "".join(f" {i:3d} {c:3d}" for i, c in part))
    for k in range(0, len(rgps), 8):
        part = rgps[k:k + 8]
        lines.append(f"M  RGP{len(part):3d}" + "".join(f" {a_idx:3d} {rgp_id:3d}" for a_idx, rgp_id in part))
    lines.append("M  END")
    return "\n".join(lines) + "\n", sites, site_order


def cdxml_to_core(xml: str) -> CoreParse:
    """解析含 R/R1/R2/X/Ar/* 替换位点的母核 CDXML 为带 M  RGP 的 V2000 MolBlock。"""
    root = ET.fromstring(xml)
    frags = top_fragments(root)
    if not frags:
        raise ValueError("选区中未找到有效的化学结构")
    if len(frags) == 1:
        mb, sites, site_order = _frag_to_core(frags[0])
        return CoreParse(molblock=mb, sites=sites, site_order=site_order)

    first_valid: tuple[str, dict[int, str], list[str]] | None = None
    first_err: Exception | None = None
    for frag in frags:
        try:
            parsed = _frag_to_core(frag)
        except ValueError as e:
            if first_err is None:
                first_err = e
            continue
        if first_valid is None:
            first_valid = parsed
        if parsed[1]:
            return CoreParse(
                molblock=parsed[0],
                sites=parsed[1],
                site_order=parsed[2],
                warnings=["选区包含多个结构，已自动选用首个含替换位点的结构作为母核"],
            )
    if first_valid is not None:
        return CoreParse(
            molblock=first_valid[0],
            sites=first_valid[1],
            site_order=first_valid[2],
            warnings=["选区包含多个结构，已自动选用第一个结构"],
        )
    assert first_err is not None
    raise first_err


def cdxml_to_mols(xml: str, scope_ids: set[str] | None = None) -> list[tuple[str, object | None, str | None]]:
    """从 CDXML 中解析每个顶层片段为保留立体化学的 RDKit Mol。

    返回 ``[(frag_id, mol_or_none, skip_reason), ...]``。
    若提供 ``scope_ids``，仅处理片段自身 id 或任意子节点 id 在其中的片段。
    """
    from .properties import _collect_polymer_ids, fragment_to_mol

    root = ET.fromstring(xml)
    polymer_ids = _collect_polymer_ids(root)
    results: list[tuple[str, object | None, str | None]] = []
    for frag in top_fragments(root):
        fid = frag.get("id") or ""
        if scope_ids is not None:
            matched = fid in scope_ids or any((sub.get("id") or "") in scope_ids for sub in frag.iter())
            if not matched:
                continue
        mol, reason = fragment_to_mol(frag, polymer_ids=polymer_ids, keep_stereo=True)
        results.append((fid, mol, reason))
    return results

