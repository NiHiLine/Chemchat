"""SMILES → Mol2D（RDKit 适配层），含"Clean Up"：
  · 无模板时用 CoordGen（排版更接近出版风格）+ StraightenDepiction（键角取 30° 整数倍）
  · 含 N–Cα–COOH 主链的（氨基酸）统一主链朝向
  · 同一批里的相似分子（核苷酸等）用最大公共子结构对齐到第一个分子，朝向一致
  · 其余分子把长轴转到水平（按 30° 取整）
  · 统一键长到 ChemDraw 默认的 14.4 pt
每一步都有回退：某个 RDKit 功能在你的版本里不可用时，自动退回到更基础的做法。"""
import math
from typing import NamedTuple

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdCIPLabeler, rdDepictor, rdFingerprintGenerator, rdFMCS, rdMolDescriptors
from rdkit.Geometry import Point2D, Point3D

from .cdxml import BOND_LEN, Atom2D, Bond2D, Mol2D
from .tidy import rotate, separate_fragments, snap_rotation

try:
    from rdkit.Chem import rdCoordGen
except Exception:                      # 个别构建没有 CoordGen
    rdCoordGen = None

_BACKBONE = Chem.MolFromSmarts("[NX3;!$(N-C=O);!$(N=*)][CX4;H1,H2][CX3](=O)[OX2H1]")
_TEMPLATE = [(0.0, 0.0), (1.3, 0.75), (2.6, 0.0), (2.6, -1.5), (3.9, 0.75)]   # N, Cα, C, =O, OH（y 向上）


def cip_labels(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    rdCIPLabeler.AssignCIPLabels(mol)
    return "".join(sorted(a.GetProp("_CIPCode") for a in mol.GetAtoms() if a.HasProp("_CIPCode")))


def describe(smiles: str) -> dict:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    return dict(canonical=Chem.MolToSmiles(mol), formula=rdMolDescriptors.CalcMolFormula(mol),
                mw=round(Descriptors.MolWt(mol), 2), stereocenters=len(centers),
                undefined_stereocenters=sum(1 for _, t in centers if t == "?"),
                charge=Chem.GetFormalCharge(mol), cip=cip_labels(smiles))


def invert_single_stereocenter(smiles: str) -> str | None:
    """当分子仅含 1 个确定手性中心 (R/S) 时，翻转该手性中心并返回规范化同分异构 SMILES。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    if len(centers) != 1 or centers[0][1] not in ("R", "S"):
        return None
    atom = mol.GetAtomWithIdx(centers[0][0])
    tag = atom.GetChiralTag()
    if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
        atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
        atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    else:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True)


class Depiction(NamedTuple):
    """一次出图的两样产物，分开保存，不往对象上临时挂属性：
      mol2d  —— 排版/写文件用的纯数据（不含任何 RDKit 对象，可单独测试、序列化）；
      rdmol  —— 带 2D 坐标、保留芳香性的 RDKit 分子，仅供后面的相似分子做对齐参考。"""
    mol2d: Mol2D
    rdmol: Chem.Mol


class RefPool:
    """已画好（带坐标）的分子池，为新分子挑选对齐参考。

    只在值得时才做对齐：
      · 太小的分子（< min_heavy 个重原子，如水、氨、各种离子）既不当参考也不被对齐；
      · 先用 Morgan 指纹的 Tanimoto 相似度快速筛选（≥ min_sim），再选最相似的一个当参考，
        避免对不相关的分子白白做耗时的最大公共子结构计算；
      · 参考是"已画好的最相似分子"而不是固定的第一个，所以第一个分子是什么不影响后面。"""

    def __init__(self, min_heavy: int = 6, min_sim: float = 0.30):
        self.min_heavy, self.min_sim = min_heavy, min_sim
        self._gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self._items = []                       # [(带坐标的 rdkit 分子, 指纹)]

    def pick(self, smiles: str):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumHeavyAtoms() < self.min_heavy:
                return None
            fp = self._gen.GetFingerprint(mol)
            best, best_sim = None, self.min_sim
            for rd, f in self._items:
                sim = DataStructs.TanimotoSimilarity(fp, f)
                if sim >= best_sim and (best is None or sim > best_sim):
                    best, best_sim = rd, sim
            return best
        except Exception:
            return None

    def add(self, dep: Depiction) -> None:
        rd = dep.rdmol
        try:
            if rd.GetNumHeavyAtoms() >= self.min_heavy:
                self._items.append((rd, self._gen.GetFingerprint(rd)))
        except Exception:
            pass


def _mean_bond_len(mol) -> float:
    if mol.GetNumConformers() == 0 or mol.GetNumBonds() == 0:
        return 1.5
    conf = mol.GetConformer()
    lens = []
    for b in mol.GetBonds():
        p1 = conf.GetAtomPosition(b.GetBeginAtomIdx())
        p2 = conf.GetAtomPosition(b.GetEndAtomIdx())
        lens.append(((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5)
    return sum(lens) / len(lens) if lens else 1.5


def _mcs_coordmap(mol, ref, min_atoms: int = 6, min_frac: float = 0.5) -> dict:
    """用最大公共子结构，把 mol 的坐标固定成与 ref 一致（并缩放到 RDKit Compute2DCoords 的 1.5 键长基准）。"""
    res = rdFMCS.FindMCS([ref, mol], timeout=1, ringMatchesRingOnly=True, completeRingsOnly=True,
                         atomCompare=rdFMCS.AtomCompare.CompareElements,
                         bondCompare=rdFMCS.BondCompare.CompareOrder)
    if res.numAtoms < min_atoms:
        return {}
    if res.numAtoms < min_frac * min(ref.GetNumHeavyAtoms(), mol.GetNumHeavyAtoms()):
        return {}
    q = Chem.MolFromSmarts(res.smartsString)
    rm, mm = ref.GetSubstructMatch(q), mol.GetSubstructMatch(q)
    if not rm or not mm:
        return {}
    conf = ref.GetConformer()
    bl = _mean_bond_len(ref)
    scale = (1.5 / bl) if bl > 1e-4 else 1.0
    return {
        mi: Point2D(conf.GetAtomPosition(ri).x * scale, conf.GetAtomPosition(ri).y * scale)
        for ri, mi in zip(rm, mm)
    }


def _depict(mol, coord_map: dict) -> None:
    if coord_map:
        try:
            rdDepictor.Compute2DCoords(mol, coordMap=coord_map, canonOrient=False, useRingTemplates=True)
        except TypeError:                                   # 旧版没有 useRingTemplates
            rdDepictor.Compute2DCoords(mol, coordMap=coord_map, canonOrient=False)
        return
    if rdCoordGen is not None:
        try:
            rdCoordGen.AddCoords(mol)
            if mol.GetNumConformers() > 0:
                conf = mol.GetConformer()
                has_nan = any(math.isnan(conf.GetAtomPosition(i).x) or math.isnan(conf.GetAtomPosition(i).y)
                              for i in range(mol.GetNumAtoms()))
                if not has_nan:
                    return
            mol.RemoveAllConformers()
        except Exception:
            mol.RemoveAllConformers()
    try:
        rdDepictor.Compute2DCoords(mol, useRingTemplates=True)
    except TypeError:
        rdDepictor.Compute2DCoords(mol)

    if mol.GetNumConformers() > 0:
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            if math.isnan(p.x) or math.isnan(p.y):
                conf.SetAtomPosition(i, Point3D(0.0, 0.0, 0.0))


def _orient(mol) -> None:
    """Straighten 之后，把长轴转到水平（30° 取整）。直接改构象。"""
    conf = mol.GetConformer()
    pts = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(mol.GetNumAtoms())]
    ang = snap_rotation(pts)
    if abs(ang) > 1e-6:
        for i, (x, y) in enumerate(rotate(pts, ang)):
            conf.SetAtomPosition(i, Point3D(x, y, 0.0))


def _is_distorted(mol, threshold: float = 1.20) -> bool:
    """检查 2D 坐标是否存在严重键长畸变（例如部分环约束导致的拉伸畸变）。"""
    if mol.GetNumConformers() == 0:
        return True
    conf = mol.GetConformer()
    lens = []
    for b in mol.GetBonds():
        p1 = conf.GetAtomPosition(b.GetBeginAtomIdx())
        p2 = conf.GetAtomPosition(b.GetEndAtomIdx())
        d = ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5
        lens.append(d)
    if not lens or min(lens) < 1e-4:
        return False
    return (max(lens) / min(lens)) > threshold


def _has_clash(mol, threshold: float = 0.50) -> bool:
    """检查 2D 坐标中非直接成键的重原子间是否存在严重碰撞（基于 1.5 Å 键长基准）。"""
    if mol.GetNumConformers() == 0 or mol.GetNumBonds() == 0:
        return False
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    bonded = set()
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bonded.add((min(i, j), max(i, j)))
    pts = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(n)]
    thr2 = threshold * threshold
    for i in range(n):
        if mol.GetAtomWithIdx(i).GetAtomicNum() <= 1:
            continue
        xi, yi = pts[i]
        for j in range(i + 1, n):
            if mol.GetAtomWithIdx(j).GetAtomicNum() <= 1:
                continue
            if (i, j) in bonded:
                continue
            dx, dy = xi - pts[j][0], yi - pts[j][1]
            if dx * dx + dy * dy < thr2:
                return True
    return False


def depict_mol(mol: Chem.Mol, name: str = "", sub: str = "", align_backbone: bool = True, ref=None,
               bond_length: float = BOND_LEN, coord_map: dict | None = None,
               check_clash: bool = False, fallback_on_distort: bool = True,
               relaxed: bool = False) -> Depiction:
    """从 RDKit Mol 生成 2D 坐标与 Mol2D（支持外部传入 coord_map 固定母核朝向）。"""
    mol = Chem.Mol(mol)
    # 显式标出醛基氢原子（IUPAC/ACS 1996 规范：醛基端部显式画出 H，避免与羰基混淆）
    if not relaxed:
        try:
            ald_matches = mol.GetSubstructMatches(Chem.MolFromSmarts("[CH1](=O)"))
            if ald_matches:
                mol = Chem.AddHs(mol, onlyOnAtoms=[m[0] for m in ald_matches])
        except Exception:
            pass

    cmap = dict(coord_map) if coord_map else {}
    if not cmap and align_backbone:
        m = mol.GetSubstructMatch(_BACKBONE)
        if m:
            cmap = {idx: Point2D(*xy) for idx, xy in zip(m, _TEMPLATE)}
    if not cmap and ref is not None:
        try:
            cmap = _mcs_coordmap(mol, ref)
        except Exception:
            cmap = {}
    try:
        _depict(mol, cmap)
    except Exception:
        mol.RemoveAllConformers()
        rdDepictor.Compute2DCoords(mol)

    # 约束对齐若导致键长严重畸变或重原子碰撞，按配置回退或抛弃约束
    if cmap and (_is_distorted(mol) or (check_clash and _has_clash(mol))):
        if not fallback_on_distort:
            raise ValueError("coord_map_distorted_or_clashed")
        mol.RemoveAllConformers()
        _depict(mol, {})
        cmap = {}

    if not cmap:
        try:
            rdDepictor.StraightenDepiction(mol)
        except Exception:
            pass
        try:
            _orient(mol)
        except Exception:
            pass
    rd_copy = Chem.Mol(mol)                      # 带坐标的副本，供后续分子做 MCS 对齐
    conf = mol.GetConformer()
    if relaxed:
        try:
            Chem.WedgeMolBonds(mol, conf)
        except Exception:
            pass
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except Exception:
            pass
    else:
        Chem.WedgeMolBonds(mol, conf)
        Chem.Kekulize(mol, clearAromaticFlags=True)

    n = mol.GetNumAtoms()
    pos = []
    for i in range(n):
        p = conf.GetAtomPosition(i)
        px = 0.0 if math.isnan(p.x) else p.x
        py = 0.0 if math.isnan(p.y) else -p.y
        pos.append((px, py))
    lens = [((pos[b.GetBeginAtomIdx()][0] - pos[b.GetEndAtomIdx()][0]) ** 2 +
             (pos[b.GetBeginAtomIdx()][1] - pos[b.GetEndAtomIdx()][1]) ** 2) ** 0.5
            for b in mol.GetBonds()]
    # 没有键（如 Na+ / Cl- 这样的单原子离子）时，不能按键长缩放；RDKit 默认键长是 1.5
    target_bl = float(bond_length) if bond_length and bond_length > 0 else BOND_LEN
    s = target_bl / (sum(lens) / len(lens)) if lens else target_bl / 1.5
    atoms = [Atom2D(z=a.GetAtomicNum(), symbol=a.GetSymbol(), x=pos[a.GetIdx()][0] * s,
                    y=pos[a.GetIdx()][1] * s, h=a.GetTotalNumHs(), charge=a.GetFormalCharge(),
                    radical=a.GetNumRadicalElectrons(), atom_map=a.GetAtomMapNum(),
                    isotope=a.GetIsotope())
             for a in mol.GetAtoms()]
    bonds = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        stereo = {Chem.BondDir.BEGINWEDGE: "wedge", Chem.BondDir.BEGINDASH: "hash"}.get(b.GetBondDir())
        if stereo and mol.GetAtomWithIdx(j).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED \
                and mol.GetAtomWithIdx(i).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            i, j = j, i                          # 窄端必须是手性中心
        order = max(1, int(round(b.GetBondTypeAsDouble())))
        bonds.append(Bond2D(i, j, order, stereo))
    separate_fragments(atoms, bonds)              # 盐/多片段：各片段水平排开，避免叠在一起
    return Depiction(Mol2D(atoms, bonds, name=name, sub=sub), rd_copy)


def depict(smiles: str, name: str = "", sub: str = "", align_backbone: bool = True, ref=None,
           bond_length: float = BOND_LEN, coord_map: dict | None = None) -> Depiction:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    return depict_mol(mol, name=name, sub=sub, align_backbone=align_backbone, ref=ref,
                      bond_length=bond_length, coord_map=coord_map)


def _enforce_sn2_collinear_geometry(mol2d: Mol2D, target_bl: float) -> None:
    """将非环 SN2 过渡态中心强约束为 180° 水平共线（亲核试剂在左、中心在中间、离去基在右）。"""
    n_atoms = len(mol2d.atoms)
    if n_atoms < 3:
        return

    partial_inc: list[list[tuple[int, str]]] = [[] for _ in range(n_atoms)]
    for b in mol2d.bonds:
        if b.partial:
            partial_inc[b.a].append((b.b, b.partial))
            partial_inc[b.b].append((b.a, b.partial))

    # 寻找同时连有 1 条 forming 与 1 条 breaking 部分键的中心原子（排除同型双形成如 Diels-Alder）
    candidate: tuple[int, int, int] | None = None
    for idx in range(n_atoms):
        inc = partial_inc[idx]
        if len(inc) != 2:
            continue
        (n1, k1), (n2, k2) = inc
        if k1 == k2 and k1 in ("forming", "breaking"):
            continue
        if k1 == "forming" or k2 == "breaking":
            nuc_idx, lg_idx = n1, n2
        elif k2 == "forming" or k1 == "breaking":
            nuc_idx, lg_idx = n2, n1
        elif mol2d.atoms[idx].z == 6:
            m1, m2 = mol2d.atoms[n1].atom_map, mol2d.atoms[n2].atom_map
            if m1 > 0 and m2 > 0 and m1 != m2:
                nuc_idx, lg_idx = (n1, n2) if m1 < m2 else (n2, n1)
            else:
                nuc_idx, lg_idx = (n1, n2) if n1 < n2 else (n2, n1)
        else:
            continue
        candidate = (idx, nuc_idx, lg_idx)
        break

    if candidate is None:
        return
    c_idx, nuc_idx, lg_idx = candidate

    # 仅处理非环桥接过渡态：去除这两条部分键后，亲核/中心/离去三端所属连通分量必须两两不相交
    cov_adj: list[list[int]] = [[] for _ in range(n_atoms)]
    cov_order: dict[tuple[int, int], int] = {}
    for b in mol2d.bonds:
        if b.partial:
            continue
        cov_adj[b.a].append(b.b)
        cov_adj[b.b].append(b.a)
        cov_order[(min(b.a, b.b), max(b.a, b.b))] = b.order

    def _bfs(start: int, blocked: set[int] | None = None) -> set[int]:
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nb in cov_adj[cur]:
                if (blocked and nb in blocked) or nb in seen:
                    continue
                seen.add(nb)
                stack.append(nb)
        return seen

    comp_c = _bfs(c_idx)
    comp_nuc = _bfs(nuc_idx)
    comp_lg = _bfs(lg_idx)
    if (comp_c & comp_nuc) or (comp_c & comp_lg) or (comp_nuc & comp_lg):
        return

    def _shift(indices: set[int], dx: float, dy: float) -> None:
        for i in indices:
            mol2d.atoms[i].x += dx
            mol2d.atoms[i].y += dy

    def _rotate_around(indices: set[int], cx: float, cy: float, delta: float) -> None:
        if abs(delta) < 1e-6:
            return
        ca, sa = math.cos(delta), math.sin(delta)
        for i in indices:
            dx = mol2d.atoms[i].x - cx
            dy = mol2d.atoms[i].y - cy
            mol2d.atoms[i].x = cx + dx * ca - dy * sa
            mol2d.atoms[i].y = cy + dx * sa + dy * ca

    # 1. 将中心原子放到 (0, 0)，并沿垂直方向展开中心上的非部分键取代基
    _shift(comp_c, -mol2d.atoms[c_idx].x, -mol2d.atoms[c_idx].y)
    c_nbrs = [nb for nb in cov_adj[c_idx] if nb in comp_c]
    if c_nbrs:
        branches: list[set[int]] = []
        visited_br: set[int] = set()
        for nb in c_nbrs:
            if nb in visited_br:
                continue
            br = _bfs(nb, blocked={c_idx})
            visited_br.update(br)
            branches.append(br)
        if len(branches) == 1:
            tgt_angles = [-math.pi / 2.0]
        elif len(branches) == 2:
            tgt_angles = [-math.pi / 2.0, math.pi / 2.0]
        else:
            tgt_angles = [-math.pi / 2.0, 0.35 * math.pi, 0.65 * math.pi]
            extra_idx = 0
            while len(tgt_angles) < len(branches):
                ang = -0.35 * math.pi if extra_idx % 2 == 0 else -0.65 * math.pi
                tgt_angles.append(ang)
                extra_idx += 1
        for br, tgt_ang in zip(branches, tgt_angles):
            br_nbrs = [nb for nb in c_nbrs if nb in br]
            bx = sum(mol2d.atoms[nb].x for nb in br_nbrs)
            by = sum(mol2d.atoms[nb].y for nb in br_nbrs)
            if math.hypot(bx, by) > 1e-4:
                _rotate_around(br, 0.0, 0.0, tgt_ang - math.atan2(by, bx))

    # 2. 确定部分键长度，为居中 CH3 与左右 HO/Br 预留清晰虚线净空
    c_atom = mol2d.atoms[c_idx]
    has_center_label = c_atom.z == 6 and c_atom.h > 0 and not c_nbrs
    pb_len = max(1.45 * target_bl, 25.5) if has_center_label else max(1.45 * target_bl, 21.0)

    # 3. 亲核试剂置于左侧 (-pb_len, 0)，离去基置于右侧 (+pb_len, 0)
    def _place_side(comp: set[int], anchor_idx: int, target_x: float, outward_left: bool) -> None:
        _shift(comp, target_x - mol2d.atoms[anchor_idx].x, -mol2d.atoms[anchor_idx].y)
        nbrs = [nb for nb in cov_adj[anchor_idx] if nb in comp]
        if not nbrs:
            return
        vx = sum(mol2d.atoms[nb].x - target_x for nb in nbrs)
        vy = sum(mol2d.atoms[nb].y for nb in nbrs)
        if math.hypot(vx, vy) <= 1e-4:
            return
        cur_ang = math.atan2(vy, vx)
        is_linear = (
            len(nbrs) == 1
            and (
                cov_order.get((min(anchor_idx, nbrs[0]), max(anchor_idx, nbrs[0])), 1) >= 3
                or (mol2d.atoms[anchor_idx].z == 6 and len(cov_adj[nbrs[0]]) <= 2)
            )
        )
        straight_ang = math.pi if outward_left else 0.0
        if len(nbrs) >= 2 or is_linear:
            _rotate_around(comp, target_x, 0.0, straight_ang - cur_ang)
            return

        pref_ang = (-5.0 * math.pi / 6.0) if outward_left else (-math.pi / 6.0)
        _rotate_around(comp, target_x, 0.0, pref_ang - cur_ang)
        intrudes = (
            max(mol2d.atoms[i].x for i in comp) > target_x + 2.0
            if outward_left
            else min(mol2d.atoms[i].x for i in comp) < target_x - 2.0
        )
        if intrudes:
            _rotate_around(comp, target_x, 0.0, straight_ang - pref_ang)

    _place_side(comp_nuc, nuc_idx, -pb_len, outward_left=True)
    _place_side(comp_lg, lg_idx, pb_len, outward_left=False)


def depict_mechanism_smiles(
    smiles: str,
    *,
    partial_bonds: list[tuple[int, int, str]] | None = None,
    name: str = "",
    sub: str = "",
    bond_length: float = BOND_LEN,
) -> Depiction:
    """解析机理物种或过渡态 SMILES（支持五价碳等非标准价态与 atom_map 虚线部分键连接）。"""
    if not partial_bonds:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return depict_mol(
                mol,
                name=name,
                sub=sub,
                align_backbone=False,
                bond_length=bond_length,
                relaxed=False,
            )

    raw = Chem.MolFromSmiles(smiles, sanitize=False)
    if raw is None:
        raise ValueError(f"invalid mechanism SMILES: {smiles}")

    rw = Chem.RWMol(raw)
    amap = {a.GetAtomMapNum(): a.GetIdx() for a in rw.GetAtoms() if a.GetAtomMapNum() > 0}
    partial_pairs: dict[tuple[int, int], str] = {}
    for m1, m2, kind in (partial_bonds or []):
        if m1 in amap and m2 in amap:
            i1, i2 = amap[m1], amap[m2]
            if i1 != i2:
                partial_pairs[(min(i1, i2), max(i1, i2))] = kind or "partial"

    orig_radicals = [a.GetNumRadicalElectrons() for a in raw.GetAtoms()]
    try:
        m_raw = Chem.Mol(raw)
        m_raw.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m_raw, Chem.SanitizeFlags.SANITIZE_FINDRADICALS)
        rad_raw = [a.GetNumRadicalElectrons() for a in m_raw.GetAtoms()]
    except Exception:
        rad_raw = list(orig_radicals)

    try:
        rw_nopb = Chem.RWMol(raw)
        for i1, i2 in partial_pairs:
            if rw_nopb.GetBondBetweenAtoms(i1, i2) is not None:
                rw_nopb.RemoveBond(i1, i2)
        m_nopb = rw_nopb.GetMol()
        m_nopb.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(m_nopb, Chem.SanitizeFlags.SANITIZE_FINDRADICALS)
        rad_nopb = [a.GetNumRadicalElectrons() for a in m_nopb.GetAtoms()]
    except Exception:
        rad_nopb = list(rad_raw)

    orig_radicals = [min(r1, r2) for r1, r2 in zip(rad_raw, rad_nopb)]

    for i1, i2 in partial_pairs:
        if rw.GetBondBetweenAtoms(i1, i2) is None:
            rw.AddBond(i1, i2, Chem.BondType.SINGLE)

    mol = rw.GetMol()
    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    try:
        Chem.SanitizeMol(
            mol,
            Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
        )
    except Exception:
        try:
            Chem.SanitizeMol(
                mol,
                Chem.SanitizeFlags.SANITIZE_FINDRADICALS
                | Chem.SanitizeFlags.SANITIZE_SYMMRINGS
                | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
                | Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION,
            )
        except Exception:
            pass

    for idx, rad in enumerate(orig_radicals):
        try:
            mol.GetAtomWithIdx(idx).SetNumRadicalElectrons(rad)
        except Exception:
            pass

    dep = depict_mol(
        mol,
        name=name,
        sub=sub,
        align_backbone=False,
        bond_length=bond_length,
        relaxed=True,
    )
    for idx, rad in enumerate(orig_radicals):
        if idx < len(dep.mol2d.atoms):
            dep.mol2d.atoms[idx].radical = rad
    if partial_pairs:
        for b in dep.mol2d.bonds:
            pk = partial_pairs.get((min(b.a, b.b), max(b.a, b.b)))
            if pk:
                b.partial = pk
        target_bl = float(bond_length) if bond_length and bond_length > 0 else BOND_LEN
        _enforce_sn2_collinear_geometry(dep.mol2d, target_bl)
    return dep


# ------------------------------------------------------------ 弯箭头端点语义/SMARTS 匹配（ISSUE-014）

_BOND_ORDER_TO_RD = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
}

# 反应位点语义名 → [(SMARTS, kind, idx1, idx2), ...]（按优先级依次尝试）
SEMANTIC_SITE_SMARTS: dict[str, list[tuple[str, str, int, int | None]]] = {
    "carbonyl_c": [("[CX3]=[OX1]", "atom", 0, None), ("[CX3]=[SX1]", "atom", 0, None)],
    "carbonyl_o": [("[OX1]=[CX3]", "atom", 0, None)],
    "carbonyl_pi": [("[CX3]=[OX1]", "bond", 0, 1)],
    "carboxylate_o": [("[O-][CX3]=O", "atom", 0, None), ("[OX1]=[CX3][O-]", "atom", 0, None)],
    "double_bond": [("[*]=[*]", "bond", 0, 1)],
    "pi_bond": [("[*]=[*]", "bond", 0, 1), ("[*]#[*]", "bond", 0, 1)],
    "triple_bond": [("[*]#[*]", "bond", 0, 1)],
    "cc_double": [("[#6]=[#6]", "bond", 0, 1)],
    "cx_bond": [("[#6]-[F,Cl,Br,I]", "bond", 0, 1)],
    "co_bond": [("[#6]-[#8]", "bond", 0, 1), ("[#6]=[#8]", "bond", 0, 1)],
    "oh_bond": [("[#8]-[H]", "bond", 0, 1)],
    "nh_bond": [("[#7]-[H]", "bond", 0, 1)],
    "ch_bond": [("[#6]-[H]", "bond", 0, 1)],
    "xx_bond": [("[F,Cl,Br,I]-[F,Cl,Br,I]", "bond", 0, 1)],
    "oo_bond": [("[#8]-[#8]", "bond", 0, 1)],
    "homolytic_bond": [
        ("[F,Cl,Br,I]-[F,Cl,Br,I]", "bond", 0, 1),
        ("[#8]-[#8]", "bond", 0, 1),
        ("[#6]-[F,Cl,Br,I]", "bond", 0, 1),
    ],
    "leaving_group": [
        ("[F,Cl,Br,I;D1]", "atom", 0, None),
        ("[F,Cl,Br,I]", "atom", 0, None),
        ("[OX2H2+]", "atom", 0, None),
        ("[OX2]S(=O)(=O)", "atom", 0, None),
    ],
    "electrophile": [
        ("[CX3]=[OX1]", "atom", 0, None),
        ("[CX4][F,Cl,Br,I]", "atom", 0, None),
        ("[#6][OX2]S(=O)(=O)", "atom", 0, None),
        ("[*+]", "atom", 0, None),
    ],
    "nucleophile": [
        ("[*-]", "atom", 0, None),
        ("[NX3;H2,H1,H0;!$(NC=O);!$(N=*)]", "atom", 0, None),
        ("[OX2H1,OX2H0]", "atom", 0, None),
        ("[SX2]", "atom", 0, None),
        ("[PX3]", "atom", 0, None),
        ("[#6]=[#6]", "atom", 0, None),
    ],
    "lone_pair": [
        ("[*-]", "atom", 0, None),
        ("[#7,#8,#16,#15,#9,#17,#35,#53]", "atom", 0, None),
    ],
    "anion": [("[*-]", "atom", 0, None)],
    "cation": [("[*+]", "atom", 0, None)],
}


def mol2d_to_rdmol(mol2d: Mol2D) -> Chem.Mol:
    """将已落位的 Mol2D 转为保持 0..N-1 原子索引 1:1 对应的 RDKit Mol（供 SMARTS 确定性匹配）。"""
    rw = Chem.RWMol()
    for a in mol2d.atoms:
        ra = Chem.Atom(max(0, int(a.z)))
        if a.charge:
            ra.SetFormalCharge(int(a.charge))
        if a.radical:
            ra.SetNumRadicalElectrons(int(a.radical))
        if a.h >= 0:
            ra.SetNoImplicit(True)
            ra.SetNumExplicitHs(int(a.h))
        if a.atom_map > 0:
            ra.SetAtomMapNum(int(a.atom_map))
        if getattr(a, "isotope", 0) > 0:
            ra.SetIsotope(int(a.isotope))
        rw.AddAtom(ra)
    for b in mol2d.bonds:
        if b.partial:
            continue
        if b.a == b.b or b.a < 0 or b.b < 0 or b.a >= len(mol2d.atoms) or b.b >= len(mol2d.atoms):
            continue
        if rw.GetBondBetweenAtoms(b.a, b.b) is None:
            rw.AddBond(b.a, b.b, _BOND_ORDER_TO_RD.get(b.order, Chem.BondType.SINGLE))
    mol = rw.GetMol()
    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    try:
        Chem.FastFindRings(mol)
    except Exception:
        pass
    try:
        Chem.SanitizeMol(
            mol,
            Chem.SanitizeFlags.SANITIZE_SYMMRINGS
            | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
            | Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION,
        )
    except Exception:
        pass
    return mol


def _match_smarts_endpoint(
    rdmol: Chem.Mol,
    smarts: str,
    *,
    kind: str,
    smarts_index: int = 0,
    smarts_index2: int | None = None,
    occurrence: int = 0,
) -> tuple[str, tuple[int, ...]] | None:
    if not smarts:
        return None
    query = Chem.MolFromSmarts(smarts)
    if query is None:
        return None
    matches = rdmol.GetSubstructMatches(query, uniquify=True)
    if not matches:
        return None
    if occurrence >= len(matches):
        return None
    m = matches[occurrence]
    if smarts_index >= len(m):
        return None
    want_bond = (kind == "bond") or (smarts_index2 is not None)
    if want_bond:
        idx2 = smarts_index2 if smarts_index2 is not None else (smarts_index + 1)
        if idx2 >= len(m) or idx2 == smarts_index:
            return None
        return ("bond", (int(m[smarts_index]), int(m[idx2])))
    return ("atom", (int(m[smarts_index]),))


def match_mechanism_endpoint(
    mol2d: Mol2D,
    *,
    kind: str = "atom",
    atom_map: int = 0,
    bond_maps: tuple[int, int] | None = None,
    smarts: str = "",
    smarts_index: int = 0,
    smarts_index2: int | None = None,
    site: str = "",
    occurrence: int = 0,
) -> tuple[str, tuple[int, ...]] | None:
    """确定性匹配弯箭头端点，返回 ("atom", (idx,)) 或 ("bond", (idx_a, idx_b))。

    优先级：bond_maps → atom_map → smarts → site（均严格绑定 mol2d.atoms 真实索引）。
    """
    if not mol2d.atoms:
        return None

    amap_to_idx: dict[int, int] = {}
    for idx, a in enumerate(mol2d.atoms):
        if a.atom_map > 0 and a.atom_map not in amap_to_idx:
            amap_to_idx[a.atom_map] = idx

    if bond_maps is not None:
        m1, m2 = bond_maps
        if m1 in amap_to_idx and m2 in amap_to_idx:
            i1, i2 = amap_to_idx[m1], amap_to_idx[m2]
            if i1 != i2:
                return ("bond", (i1, i2))
        return None

    if atom_map > 0:
        if atom_map in amap_to_idx:
            return ("atom", (amap_to_idx[atom_map],))
        return None

    rdmol: Chem.Mol | None = None
    if smarts:
        rdmol = mol2d_to_rdmol(mol2d)
        hit = _match_smarts_endpoint(
            rdmol,
            smarts,
            kind=kind,
            smarts_index=smarts_index,
            smarts_index2=smarts_index2,
            occurrence=occurrence,
        )
        if hit is not None:
            return hit

    site_key = (site or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not site_key:
        return None

    # 直接拓扑/电子态匹配（避免 SMARTS 对自由基或部分键的遗漏）
    if site_key == "radical":
        hits = [i for i, a in enumerate(mol2d.atoms) if a.radical > 0]
        return ("atom", (hits[occurrence],)) if occurrence < len(hits) else None
    if site_key == "anion":
        hits = [i for i, a in enumerate(mol2d.atoms) if a.charge < 0]
        return ("atom", (hits[occurrence],)) if occurrence < len(hits) else None
    if site_key == "cation":
        hits = [i for i, a in enumerate(mol2d.atoms) if a.charge > 0]
        return ("atom", (hits[occurrence],)) if occurrence < len(hits) else None
    if site_key in ("partial_bond", "forming_bond", "breaking_bond"):
        want = "" if site_key == "partial_bond" else ("forming" if site_key == "forming_bond" else "breaking")
        bhits = [(b.a, b.b) for b in mol2d.bonds if b.partial and (not want or b.partial == want)]
        return ("bond", bhits[occurrence]) if occurrence < len(bhits) else None
    if site_key in ("single_bond", "sigma_bond"):
        bhits = [(b.a, b.b) for b in mol2d.bonds if not b.partial and b.order == 1]
        return ("bond", bhits[occurrence]) if occurrence < len(bhits) else None

    if site_key in SEMANTIC_SITE_SMARTS:
        if rdmol is None:
            rdmol = mol2d_to_rdmol(mol2d)
        for pat, pkind, pi1, pi2 in SEMANTIC_SITE_SMARTS[site_key]:
            eff_kind = kind if (kind == "bond" and pkind == "bond") else pkind
            hit = _match_smarts_endpoint(
                rdmol,
                pat,
                kind=eff_kind,
                smarts_index=pi1,
                smarts_index2=pi2,
                occurrence=occurrence,
            )
            if hit is not None:
                return hit

    return None


