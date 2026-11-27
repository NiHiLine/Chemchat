"""自检：把生成的 .cdxml 读回成分子，与原始 SMILES 比对（含手性）。

cdxml_to_molblocks 是纯 Python（可单独测试）：解析我们自己生成的 CDXML，转成标准 V2000 MolBlock，
楔形/虚线键按 MolBlock 约定（窄端在前）。compare 用 RDKit 读 MolBlock——和读 .mol 文件走同一条
RDKit 路径（含楔形键 → 手性、坐标 → 双键 E/Z 的识别）。这样检查的是最终写出的文件，而不是中间变量。"""
from __future__ import annotations
import xml.etree.ElementTree as ET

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


def cdxml_to_molblocks(xml: str) -> list[str]:
    root = ET.fromstring(xml)
    blocks = []
    for frag in top_fragments(root):
        idx, atoms, charges = {}, [], []
        for n in frag.findall("n"):
            if n.find("fragment") is not None:
                raise ValueError("含缩写基团（Nickname），无法读回核对")
            x, y = (float(v) for v in n.get("p").split()[:2])
            z = int(n.get("Element", "6"))
            if z < 1 or z > len(_SYMBOLS):
                raise ValueError(f"unsupported element number {z}")
            idx[n.get("id")] = len(atoms) + 1
            atoms.append((x / _SCALE, -y / _SCALE, _SYMBOLS[z - 1]))      # y 翻回向上
            charges.append(int(n.get("Charge", "0")))
        bonds = []
        for b in frag.findall("b"):
            a_id, b_id = b.get("B"), b.get("E")
            if a_id not in idx or b_id not in idx:
                continue                                                   # 连到文本/外部连接点的键，忽略
            flag, swap = _WEDGE.get(b.get("Display", ""), (0, False))
            if swap:                                                       # WedgeEnd：窄端在 E，MolBlock 要求窄端在前
                a_id, b_id = b_id, a_id
            order = b.get("Order", "1")
            o = 4 if order == "1.5" else int(float(order))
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
        lines.append("M  END")
        blocks.append("\n".join(lines) + "\n")
    return blocks


def compare(expected_smiles: str, molblock: str) -> dict:
    """返回 dict(status=ok|stereo_mismatch|mismatch|error, expected, got, detail)。"""
    from rdkit import Chem
    exp = Chem.MolFromSmiles(expected_smiles)
    got = Chem.MolFromMolBlock(molblock, sanitize=True, removeHs=True)
    if exp is None or got is None:
        return dict(status="error", detail="读回失败：无法解析 " + ("SMILES" if exp is None else "文件内容"))
    e, g = Chem.MolToSmiles(exp), Chem.MolToSmiles(got)
    if e == g:
        return dict(status="ok", expected=e, got=g, detail="")
    if Chem.MolToSmiles(exp, isomericSmiles=False) == Chem.MolToSmiles(got, isomericSmiles=False):
        return dict(status="stereo_mismatch", expected=e, got=g,
                    detail="平面结构一致，但立体构型不一致（可能画成了对映体/异构体）")
    return dict(status="mismatch", expected=e, got=g, detail="读回的结构与期望不一致")

