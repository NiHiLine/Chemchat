"""SMILES → Mol2D（RDKit 适配层），含"Clean Up"：
  · 无模板时用 CoordGen（排版更接近出版风格）+ StraightenDepiction（键角取 30° 整数倍）
  · 含 N–Cα–COOH 主链的（氨基酸）统一主链朝向
  · 同一批里的相似分子（核苷酸等）用最大公共子结构对齐到第一个分子，朝向一致
  · 其余分子把长轴转到水平（按 30° 取整）
  · 统一键长到 ChemDraw 默认的 14.4 pt
每一步都有回退：某个 RDKit 功能在你的版本里不可用时，自动退回到更基础的做法。"""
import copy
import math
import re
from typing import NamedTuple

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdCIPLabeler, rdDepictor, rdFingerprintGenerator, rdFMCS, rdMolDescriptors
from rdkit.Geometry import Point2D, Point3D

from .cdxml import BOND_LEN, Atom2D, Bond2D, Mol2D
from .geom.metrics import FACE_FORMULA, measure_run_width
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
                fp_mol = Chem.RemoveHs(rd)
                self._items.append((rd, self._gen.GetFingerprint(fp_mol)))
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


def _rotate_conformer(mol: Chem.Mol, angle_rad: float) -> None:
    if abs(angle_rad) <= 1e-7 or mol.GetNumConformers() == 0:
        return
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    pts = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(n)]
    for i, (x, y) in enumerate(rotate(pts, angle_rad)):
        conf.SetAtomPosition(i, Point3D(x, y, 0.0))


def _pick_pointy_top_rotation_deg(pts: list[tuple[float, float]], ring: tuple[int, ...]) -> float:
    """给定 2D 点集与 6 元芳香环顶点序号，返回使其竖直边对齐 90° ± 0.1° 且优先横向(landscape)的最小旋转角(度)。"""
    if len(ring) != 6:
        return 0.0
    edge_angs: list[float] = []
    for k in range(6):
        i, j = ring[k], ring[(k + 1) % 6]
        dx = pts[j][0] - pts[i][0]
        dy = pts[j][1] - pts[i][1]
        if math.hypot(dx, dy) > 1e-6:
            edge_angs.append(math.degrees(math.atan2(dy, dx)) % 180.0)
    if not edge_angs:
        return 0.0
    if min(abs(a - 90.0) for a in edge_angs) <= 1.0:
        return 0.0

    # 对每条环边方向计算将其转到 90° 所需的旋转角 d ∈ (-90°, 90°]
    raw_deltas: list[float] = []
    for a in edge_angs:
        d = (90.0 - a) % 180.0
        if d > 90.0:
            d -= 180.0
        if not any(abs(d - prev) < 1.0 for prev in raw_deltas):
            raw_deltas.append(d)
    if not raw_deltas:
        return 0.0

    min_abs = min(abs(d) for d in raw_deltas)
    minimal = [d for d in raw_deltas if abs(d) <= min_abs + 2.0]

    def _eval(delta_deg: float) -> tuple[int, float, float, int]:
        rpts = rotate(pts, math.radians(delta_deg))
        xs = [p[0] for p in rpts]
        ys = [p[1] for p in rpts]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        is_portrait = 0 if w >= h - 1e-3 else 1
        aspect = w / max(h, 1e-4)
        # 优先横向(landscape)、其次宽高比更大、其次旋转角更小、最后确定性偏好正角
        return (is_portrait, -round(aspect, 4), round(abs(delta_deg), 3), 0 if delta_deg >= 0 else 1)

    pool = minimal
    if all(_eval(d)[0] == 1 for d in minimal):
        pool = raw_deltas
    return min(pool, key=_eval)


def _find_linear_para_aryl_axis(
    mol: Chem.Mol,
    aro6: list[tuple[int, ...]],
) -> tuple[int, int] | None:
    """识别联苯/多芳基对位链或纯 1,4-对位二取代单苯环的水平主轴原子对 (a_idx, b_idx)。

    - 情况 A：非环单键连接两个及以上非稠合 6 元芳香环（联苯/多联苯），取最长环链两端环的对位顶点；
    - 情况 B：单个非稠合 6 元芳香环且恰好 2 个 1,4-对位顶点带环外重原子取代基（如 4-bromoanisole）；
    - 其余情况（邻/间位取代如水杨酸/阿司匹林、单取代、多取代、稠环）返回 None，沿用尖顶 90° 逻辑。
    """
    if not aro6:
        return None
    all_rings = mol.GetRingInfo().AtomRings()
    atom_ring_cnt: dict[int, int] = {}
    for r in all_rings:
        for idx in r:
            atom_ring_cnt[idx] = atom_ring_cnt.get(idx, 0) + 1

    non_fused_indices = [
        r_idx for r_idx, r in enumerate(aro6) if all(atom_ring_cnt.get(idx, 0) == 1 for idx in r)
    ]
    atom_to_ring: dict[int, int] = {}
    for r_idx in non_fused_indices:
        for idx in aro6[r_idx]:
            atom_to_ring[idx] = r_idx

    # 情况 A：非环单键连接的非稠合 6 元芳香环链（联苯 / 多芳基）
    ring_adj: dict[int, list[tuple[int, int, int]]] = {}
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        ri, rj = atom_to_ring.get(u), atom_to_ring.get(v)
        if ri is not None and rj is not None and ri != rj:
            ring_adj.setdefault(ri, []).append((rj, u, v))
            ring_adj.setdefault(rj, []).append((ri, v, u))

    if ring_adj:
        visited: set[int] = set()
        components: list[list[int]] = []
        for start in sorted(ring_adj):
            if start in visited:
                continue
            comp: list[int] = []
            stack = [start]
            visited.add(start)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb, _, _ in ring_adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            components.append(sorted(comp))

        best_comp = max(components, key=lambda c: (len(c), -c[0]))
        best_pair: tuple[int, int, int, int, int] | None = None
        for src in best_comp:
            dist = {src: 0}
            first_u: dict[int, int] = {}
            last_v: dict[int, int] = {}
            queue = [src]
            q_head = 0
            while q_head < len(queue):
                cur = queue[q_head]
                q_head += 1
                for nb, u, v in ring_adj[cur]:
                    if nb not in dist:
                        dist[nb] = dist[cur] + 1
                        first_u[nb] = u if cur == src else first_u[cur]
                        last_v[nb] = v
                        queue.append(nb)
            for dst, d in dist.items():
                if d <= 0:
                    continue
                cand = (d, -src, -dst, first_u[dst], last_v[dst])
                if best_pair is None or cand > best_pair:
                    best_pair = cand
        if best_pair is not None:
            _, neg_src, neg_dst, u_att, v_att = best_pair
            r_start = aro6[-neg_src]
            r_end = aro6[-neg_dst]
            a_idx = r_start[(r_start.index(u_att) + 3) % 6]
            b_idx = r_end[(r_end.index(v_att) + 3) % 6]
            return (a_idx, b_idx)

    # 情况 B：纯 1,4-对位二取代非稠合单苯环（仅限纯单键取代基如 4-bromoanisole，
    # 排除含 C=O / N=O 等双键取代基的对位醛/硝基酚/酰胺以保护既有基准与零 lint 误报）
    if len(aro6) == 1 and len(non_fused_indices) == 1:
        ring = aro6[0]
        ring_set = set(ring)
        sub_pos: list[int] = []
        for pos, a_idx in enumerate(ring):
            atom = mol.GetAtomWithIdx(a_idx)
            if any(nb.GetAtomicNum() > 1 and nb.GetIdx() not in ring_set for nb in atom.GetNeighbors()):
                sub_pos.append(pos)
        has_exo_multi_bond = any(
            (not b.IsInRing())
            and b.GetBondType() != Chem.BondType.SINGLE
            and b.GetBeginAtom().GetAtomicNum() > 1
            and b.GetEndAtom().GetAtomicNum() > 1
            for b in mol.GetBonds()
        )
        if len(sub_pos) == 2 and (sub_pos[1] - sub_pos[0]) % 6 == 3 and not has_exo_multi_bond:
            return (ring[sub_pos[0]], ring[sub_pos[1]])

    return None


def _pick_axis_horizontal_rotation_deg(
    pts: list[tuple[float, float]],
    a_idx: int,
    b_idx: int,
) -> float:
    """计算将向量 pts[b_idx] - pts[a_idx] 旋转至水平（0° 或 180°）的最小旋转角 delta ∈ (-90°, 90°]。"""
    dx = pts[b_idx][0] - pts[a_idx][0]
    dy = pts[b_idx][1] - pts[a_idx][1]
    if math.hypot(dx, dy) <= 1e-6:
        return 0.0
    ang = math.degrees(math.atan2(dy, dx))

    def _norm_deg(x: float) -> float:
        x = (x + 180.0) % 360.0 - 180.0
        return 180.0 if abs(x + 180.0) < 1e-9 else x

    d0 = _norm_deg(-ang)
    d1 = _norm_deg(180.0 - ang)
    if abs(abs(d0) - abs(d1)) <= 1e-6:
        return d0
    return d0 if abs(d0) < abs(d1) else d1


def _align_aromatic_six_rings_pointy_top(mol: Chem.Mol) -> None:
    """将含 6 元芳香环的 2D 构象对齐：联苯/纯 1,4-对位单苯环水平拉平，其余对齐尖顶（竖直边 90° ± 1°）。"""
    if mol.GetNumConformers() == 0 or mol.GetNumAtoms() < 6:
        return
    rinfo = mol.GetRingInfo()
    atom_rings = rinfo.AtomRings()
    if not atom_rings:
        try:
            Chem.FastFindRings(mol)
            atom_rings = mol.GetRingInfo().AtomRings()
        except Exception:
            return
    aro6 = [
        tuple(ring)
        for ring in atom_rings
        if len(ring) == 6 and all(mol.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring)
    ]
    if not aro6:
        return

    conf = mol.GetConformer()
    pts = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(mol.GetNumAtoms())]
    axis_pair = _find_linear_para_aryl_axis(mol, aro6)
    if axis_pair is not None:
        delta_deg = _pick_axis_horizontal_rotation_deg(pts, axis_pair[0], axis_pair[1])
        if abs(delta_deg) > 1e-4:
            _rotate_conformer(mol, math.radians(delta_deg))
        return

    # 选主导 6 元芳香环：优先稠环共享原子数多、其次取代度高、平手取首个
    atom_ring_cnt: dict[int, int] = {}
    for r in aro6:
        for idx in r:
            atom_ring_cnt[idx] = atom_ring_cnt.get(idx, 0) + 1

    def _ring_rank(item: tuple[int, tuple[int, ...]]) -> tuple[int, int, int]:
        ridx, r = item
        shared = sum(1 for idx in r if atom_ring_cnt.get(idx, 0) > 1)
        deg_sum = sum(mol.GetAtomWithIdx(idx).GetDegree() for idx in r)
        return (-shared, -deg_sum, ridx)

    _, dominant = min(enumerate(aro6), key=_ring_rank)
    delta_deg = _pick_pointy_top_rotation_deg(pts, dominant)
    if abs(delta_deg) > 1e-4:
        _rotate_conformer(mol, math.radians(delta_deg))


def _conformer_cip_signature(mol: Chem.Mol) -> str:
    tmp = Chem.Mol(mol)
    try:
        Chem.WedgeMolBonds(tmp, tmp.GetConformer())
        mb = Chem.MolToMolBlock(tmp)
        rt = Chem.MolFromMolBlock(mb, sanitize=True, removeHs=True)
        if rt is None:
            return ""
        centers = Chem.FindMolChiralCenters(rt, includeUnassigned=True, useLegacyImplementation=False)
        return "".join(sorted(c for _, c in centers if c in ("R", "S")))
    except Exception:
        return ""


def _fix_acyclic_quaternary_carbons(mol: Chem.Mol, fixed_atoms: set[int] | None = None) -> None:
    """修复非环 4 度季碳（如 t-BuBr、t-BuOH、Pivalic acid）的锐角畸变，使 4 条邻键呈 90° 正交十字。"""
    if mol.GetNumConformers() == 0 or mol.GetNumAtoms() < 5:
        return
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    fixed = fixed_atoms or set()

    adj: list[list[int]] = [[] for _ in range(n)]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].append(j)
        adj[j].append(i)

    def _subtree(start: int, blocked: int) -> set[int]:
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb == blocked or nb in seen:
                    continue
                seen.add(nb)
                stack.append(nb)
        return seen

    has_chiral = any(a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms())
    orig_cip = _conformer_cip_signature(mol) if has_chiral else ""

    for c_idx in range(n):
        atom = mol.GetAtomWithIdx(c_idx)
        if atom.GetAtomicNum() != 6 or atom.GetDegree() != 4:
            continue
        if any(b.IsInRing() for b in atom.GetBonds()):
            continue
        nbrs = [nb.GetIdx() for nb in atom.GetNeighbors()]
        if len(nbrs) != 4:
            continue

        pc = conf.GetAtomPosition(c_idx)
        cx, cy = pc.x, pc.y
        angs = [
            math.atan2(conf.GetAtomPosition(nb).y - cy, conf.GetAtomPosition(nb).x - cx) % (2.0 * math.pi)
            for nb in nbrs
        ]
        s_angs = sorted(angs)
        gaps = [math.degrees((s_angs[(k + 1) % 4] - s_angs[k]) % (2.0 * math.pi)) for k in range(4)]
        if min(gaps) >= 85.0:
            continue

        subs = [_subtree(nb, c_idx) for nb in nbrs]
        # 确认 4 棵子树两两不交（严格非环季碳）
        union_cnt = len(set().union(*subs))
        if union_cnt != sum(len(s) for s in subs):
            continue

        fixed_hits = [k for k, s in enumerate(subs) if (s & fixed)]
        if len(fixed_hits) >= 2:
            continue

        if len(fixed_hits) == 1:
            anchor_k = fixed_hits[0]
            base_ang = angs[anchor_k]
        else:
            def _sub_rank(k: int) -> tuple[int, int, int, int]:
                s = subs[k]
                has_ring = 1 if any(mol.GetAtomWithIdx(i).IsInRing() for i in s) else 0
                nb_z = mol.GetAtomWithIdx(nbrs[k]).GetAtomicNum()
                return (len(s), has_ring, nb_z, -nbrs[k])

            anchor_k = max(range(4), key=_sub_rank)
            if len(subs[anchor_k]) > 1:
                base_ang = angs[anchor_k]
            else:
                # 独立小分子（如 t-BuBr / t-BuOH）：优先将主导杂原子放在右侧 0°，形成经典正交十字
                base_ang = 0.0

        # 保持绕中心碳的逆时针循环顺序，最大限度保持 2D 构型与手性一致
        anchor_ang = angs[anchor_k]
        order = sorted(range(4), key=lambda k: (angs[k] - anchor_ang) % (2.0 * math.pi))

        backup = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(n)]
        had_clash = _has_clash(mol)

        for slot, k in enumerate(order):
            target_ang = base_ang + slot * (math.pi / 2.0)
            delta = target_ang - angs[k]
            # 归一化到 (-pi, pi]
            delta = (delta + math.pi) % (2.0 * math.pi) - math.pi
            if abs(delta) <= 1e-6:
                continue
            ca, sa = math.cos(delta), math.sin(delta)
            for idx in subs[k]:
                p = conf.GetAtomPosition(idx)
                dx, dy = p.x - cx, p.y - cy
                conf.SetAtomPosition(idx, Point3D(cx + dx * ca - dy * sa, cy + dx * sa + dy * ca, 0.0))

        clash_broken = (not had_clash) and _has_clash(mol)
        cip_broken = bool(has_chiral and orig_cip and _conformer_cip_signature(mol) != orig_cip)
        if clash_broken or cip_broken:
            for i, (bx, by) in enumerate(backup):
                conf.SetAtomPosition(i, Point3D(bx, by, 0.0))
            # 回退 1：紧凑扇形搜索（保持锚键不动，尝试无碰撞的 >=86° 扇区）
            resolved = False
            cand_patterns = (
                (86.0, 86.0, 86.0),
                (90.0, 86.0, 86.0),
                (86.0, 86.0, 90.0),
                (94.0, 86.0, 86.0),
                (86.0, 90.0, 86.0),
                (90.0, 88.0, 88.0),
            )
            for g1, g2, g3 in cand_patterns:
                offsets_deg = (0.0, g1, g1 + g2, g1 + g2 + g3)
                for slot, k in enumerate(order):
                    if slot == 0:
                        continue
                    target_ang = base_ang + math.radians(offsets_deg[slot])
                    delta = (target_ang - angs[k] + math.pi) % (2.0 * math.pi) - math.pi
                    if abs(delta) <= 1e-6:
                        continue
                    ca, sa = math.cos(delta), math.sin(delta)
                    for idx in subs[k]:
                        p = conf.GetAtomPosition(idx)
                        dx, dy = p.x - cx, p.y - cy
                        conf.SetAtomPosition(idx, Point3D(cx + dx * ca - dy * sa, cy + dx * sa + dy * ca, 0.0))
                bad_rel = ((not had_clash) and _has_clash(mol)) or bool(
                    has_chiral and orig_cip and _conformer_cip_signature(mol) != orig_cip
                )
                if not bad_rel:
                    resolved = True
                    break
                for i, (bx, by) in enumerate(backup):
                    conf.SetAtomPosition(i, Point3D(bx, by, 0.0))

            # 回退 2：对末端大位阻季碳基团（如 tBuXPhos 的 -tBu），沿非环母键微旋整棵季碳子树 ±15°~±30° 再施加 90° 正交十字
            if not resolved and len(fixed_hits) == 0 and all(len(subs[k]) == 1 for k in range(4) if k != anchor_k):
                parent_idx = nbrs[anchor_k]
                if not mol.GetAtomWithIdx(parent_idx).IsInRing():
                    quat_group = {c_idx} | {nbrs[k] for k in range(4) if k != anchor_k}
                    if not (quat_group & fixed):
                        px, py = conf.GetAtomPosition(parent_idx).x, conf.GetAtomPosition(parent_idx).y
                        for swing_deg in (15.0, -15.0, 25.0, -25.0, 30.0, -30.0):
                            for i, (bx, by) in enumerate(backup):
                                conf.SetAtomPosition(i, Point3D(bx, by, 0.0))
                            srad = math.radians(swing_deg)
                            sca, ssa = math.cos(srad), math.sin(srad)
                            for idx in quat_group:
                                p = conf.GetAtomPosition(idx)
                                dx, dy = p.x - px, p.y - py
                                conf.SetAtomPosition(idx, Point3D(px + dx * sca - dy * ssa, py + dx * ssa + dy * sca, 0.0))
                            ncx, ncy = conf.GetAtomPosition(c_idx).x, conf.GetAtomPosition(c_idx).y
                            n_base = math.atan2(py - ncy, px - ncx) % (2.0 * math.pi)
                            n_angs = [
                                math.atan2(conf.GetAtomPosition(nb).y - ncy, conf.GetAtomPosition(nb).x - ncx) % (2.0 * math.pi)
                                for nb in nbrs
                            ]
                            for slot, k in enumerate(order):
                                if slot == 0:
                                    continue
                                target_ang = n_base + slot * (math.pi / 2.0)
                                delta = (target_ang - n_angs[k] + math.pi) % (2.0 * math.pi) - math.pi
                                ca, sa = math.cos(delta), math.sin(delta)
                                for idx in subs[k]:
                                    p = conf.GetAtomPosition(idx)
                                    dx, dy = p.x - ncx, p.y - ncy
                                    conf.SetAtomPosition(idx, Point3D(ncx + dx * ca - dy * sa, ncy + dx * sa + dy * ca, 0.0))
                            bad_sw = ((not had_clash) and _has_clash(mol)) or bool(
                                has_chiral and orig_cip and _conformer_cip_signature(mol) != orig_cip
                            )
                            if not bad_sw:
                                resolved = True
                                break
                        if not resolved:
                            for i, (bx, by) in enumerate(backup):
                                conf.SetAtomPosition(i, Point3D(bx, by, 0.0))

        # 展开因 90° 刚性旋转导致的末端支链向内卷曲（路径长度 4~6 的端基间距落入伪未闭合环区间）
        bl_vals = [
            math.hypot(
                conf.GetAtomPosition(b.GetBeginAtomIdx()).x - conf.GetAtomPosition(b.GetEndAtomIdx()).x,
                conf.GetAtomPosition(b.GetBeginAtomIdx()).y - conf.GetAtomPosition(b.GetEndAtomIdx()).y,
            )
            for b in mol.GetBonds()
        ]
        if bl_vals:
            bl_vals.sort()
            med_bl = bl_vals[len(bl_vals) // 2]
            deg1_nodes = [i for i in range(n) if len(adj[i]) == 1]

            def _deg1_pseudo_ring_metrics() -> tuple[int, float]:
                bad_cnt = 0
                min_d = float("inf")
                for a_p in range(len(deg1_nodes)):
                    u_i = deg1_nodes[a_p]
                    pu = conf.GetAtomPosition(u_i)
                    for b_p in range(a_p + 1, len(deg1_nodes)):
                        v_i = deg1_nodes[b_p]
                        if v_i in adj[u_i]:
                            continue
                        pv = conf.GetAtomPosition(v_i)
                        d_uv = math.hypot(pu.x - pv.x, pu.y - pv.y)
                        if d_uv < min_d:
                            min_d = d_uv
                        if 0.75 * med_bl <= d_uv <= 1.25 * med_bl:
                            # BFS shortest path length up to 6
                            q = [(u_i, 0)]
                            seen_p = {u_i}
                            plen = None
                            while q:
                                cur_p, dp = q.pop(0)
                                if dp >= 6:
                                    continue
                                for nb_p in adj[cur_p]:
                                    if nb_p == v_i:
                                        plen = dp + 1
                                        break
                                    if nb_p not in seen_p:
                                        seen_p.add(nb_p)
                                        q.append((nb_p, dp + 1))
                                if plen is not None:
                                    break
                            if plen is not None and 4 <= plen <= 6:
                                bad_cnt += 1
                return bad_cnt, min_d

            base_pr, base_md = _deg1_pseudo_ring_metrics()
            if base_pr > 0:
                cur_snap = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(n)]
                pc_now = conf.GetAtomPosition(c_idx)
                best_choice = (base_pr, -base_md, None)
                for k_sub in range(4):
                    s_set = subs[k_sub]
                    if len(s_set) < 2 or (s_set & fixed):
                        continue
                    if any(mol.GetAtomWithIdx(ii).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for ii in s_set):
                        continue
                    if any(
                        b.GetBondType() == Chem.BondType.DOUBLE and b.GetStereo() > Chem.BondStereo.STEREOANY
                        for b in mol.GetBonds()
                        if b.GetBeginAtomIdx() in s_set and b.GetEndAtomIdx() in s_set
                    ):
                        continue
                    nb_k = nbrs[k_sub]
                    pnb = conf.GetAtomPosition(nb_k)
                    vx, vy = pnb.x - pc_now.x, pnb.y - pc_now.y
                    vl = math.hypot(vx, vy)
                    if vl < 1e-4:
                        continue
                    ux, uy = vx / vl, vy / vl
                    for idx_s in s_set:
                        dx_s, dy_s = cur_snap[idx_s][0] - pc_now.x, cur_snap[idx_s][1] - pc_now.y
                        proj = dx_s * ux + dy_s * uy
                        conf.SetAtomPosition(
                            idx_s,
                            Point3D(pc_now.x + 2.0 * proj * ux - dx_s, pc_now.y + 2.0 * proj * uy - dy_s, 0.0),
                        )
                    bad_ref = _has_clash(mol) or bool(
                        has_chiral and orig_cip and _conformer_cip_signature(mol) != orig_cip
                    )
                    if not bad_ref:
                        pr_c, md_c = _deg1_pseudo_ring_metrics()
                        cand_key = (pr_c, -md_c)
                        if cand_key < (best_choice[0], best_choice[1]):
                            best_choice = (
                                pr_c,
                                -md_c,
                                [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(n)],
                            )
                    for i, (sx, sy) in enumerate(cur_snap):
                        conf.SetAtomPosition(i, Point3D(sx, sy, 0.0))
                if best_choice[2] is not None:
                    for i, (fx, fy) in enumerate(best_choice[2]):
                        conf.SetAtomPosition(i, Point3D(fx, fy, 0.0))


def _half_extent_along_bond(w: float, h: float, ux: float, uy: float) -> float:
    """与 golden_auditor 一致的标签盒沿键方向半宽（水平键时等于 w/2）。"""
    ax = abs(ux)
    ay = abs(uy)
    cands: list[float] = []
    if ax > 1e-6:
        cands.append((0.5 * w) / ax)
    if ay > 1e-6:
        cands.append((0.5 * h) / ay)
    return min(cands) if cands else 0.5 * w


def _orient_two_atom_horizontal(atoms: list[Atom2D], bonds: list[Bond2D], target_bl: float) -> None:
    """将独立 2 重原子单键分子规整为水平朝向，且单碳杂原子分子保持 C 在左（H3C—Br / H3C—OH）。"""
    if len(atoms) != 2 or len(bonds) != 1 or bonds[0].partial:
        return
    a0, a1 = atoms[0], atoms[1]
    dist = math.hypot(a1.x - a0.x, a1.y - a0.y)
    if dist < 1e-4:
        dist = target_bl
    is_c0 = (a0.z == 6 and a0.h > 0)
    is_c1 = (a1.z == 6 and a1.h > 0)
    if is_c0 and a1.z != 6:
        a0.x, a0.y = -0.5 * dist, 0.0
        a1.x, a1.y = 0.5 * dist, 0.0
    elif is_c1 and a0.z != 6:
        a1.x, a1.y = -0.5 * dist, 0.0
        a0.x, a0.y = 0.5 * dist, 0.0
    elif abs(a1.y - a0.y) > 1e-3:
        if a0.x <= a1.x:
            a0.x, a0.y = -0.5 * dist, 0.0
            a1.x, a1.y = 0.5 * dist, 0.0
        else:
            a1.x, a1.y = -0.5 * dist, 0.0
            a0.x, a0.y = 0.5 * dist, 0.0


def expand_starved_labeled_bonds(
    mol: Mol2D,
    *,
    bond_length: float = BOND_LEN,
    label_size: float = 10.0,
    label_font: str = "Arial",
    margin_width: float = 1.6,
    explicit_single_carbon: bool = True,
    fixed_atoms: set[int] | None = None,
) -> Mol2D:
    """保护两端均有可见原子标签的非环键（如 Br—Br、H3C—Br、H3C—OH、Cl—Cl、HO—OH），
    确保真实字体扣减后可见键长 >= max(0.72 * BL, 10.5 pt @ ACS)。绝不形变环系。"""
    atoms = mol.atoms
    bonds = mol.bonds
    n = len(atoms)
    if n < 2 or not bonds:
        return mol

    bl = float(bond_length) if bond_length and bond_length > 0 else BOND_LEN
    is_homonuclear_diatomic = (
        n == 2
        and len(bonds) == 1
        and atoms[0].z == atoms[1].z
        and atoms[0].z in (8, 9, 16, 17, 35, 53)
    )
    if is_homonuclear_diatomic:
        # 均裂双原子分子（Br—Br、Cl—Cl、I—I、F—F、HO—OH）留出宽裕可见键干（>= 14.2 pt），供镜像鱼钩弯箭头舒展拱起
        min_vis = max(0.98 * bl, 14.2 * (bl / 14.4))
    else:
        min_vis = max(0.72 * bl, 10.5 * (bl / 14.4))
    fixed = fixed_atoms or set()

    adj: list[list[int]] = [[] for _ in range(n)]
    explicit_h_nbrs = [0] * n
    for b in bonds:
        if 0 <= b.a < n and 0 <= b.b < n and b.a != b.b:
            adj[b.a].append(b.b)
            adj[b.b].append(b.a)
            if atoms[b.b].z == 1:
                explicit_h_nbrs[b.a] += 1
            if atoms[b.a].z == 1:
                explicit_h_nbrs[b.b] += 1

    carbon_count = sum(1 for a in atoms if a.z == 6)

    # 识别 IUPAC GR-2.1.2 共线双同阶键中间碳（如 EDC/DCC/DIC 的 N=C=N、丙二烯 C=C=C），同步纳入可见键长保护
    collinear_c_idxs: set[int] = set()
    cov_edges_vis: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for b in bonds:
        if 0 <= b.a < n and 0 <= b.b < n and b.a != b.b and not b.partial:
            ord_f = float(b.order or 1)
            cov_edges_vis[b.a].append((b.b, ord_f))
            cov_edges_vis[b.b].append((b.a, ord_f))
    for idx_c, a in enumerate(atoms):
        if a.z != 6 or a.charge != 0 or getattr(a, "radical", 0) > 0:
            continue
        if len(cov_edges_vis[idx_c]) == 2 and len(adj[idx_c]) == 2:
            (nb1, o1), (nb2, o2) = cov_edges_vis[idx_c]
            if abs(o1 - o2) <= 0.1 and o1 in (1.0, 2.0):
                v1x, v1y = atoms[nb1].x - a.x, atoms[nb1].y - a.y
                v2x, v2y = atoms[nb2].x - a.x, atoms[nb2].y - a.y
                l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if l1 > 1e-4 and l2 > 1e-4:
                    ca = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                    if math.degrees(math.acos(ca)) >= 170.0:
                        collinear_c_idxs.add(idx_c)

    def _label_dims(idx: int) -> tuple[float, float] | None:
        a = atoms[idx]
        has_nbr = bool(adj[idx])
        is_single_c = (
            explicit_single_carbon
            and carbon_count == 1
            and n >= 2
            and a.z == 6
            and a.h > 0
            and explicit_h_nbrs[idx] == 0
        )
        visible = (
            a.z != 6
            or a.charge != 0
            or getattr(a, "radical", 0) > 0
            or getattr(a, "isotope", 0) > 0
            or not has_nbr
            or is_single_c
            or idx in collinear_c_idxs
        )
        if not visible:
            return None
        sym = a.symbol or "C"
        if a.h <= 0:
            cands = (sym,)
        elif a.h == 1:
            cands = (f"{sym}H", f"H{sym}")
        else:
            cands = (f"{sym}H{a.h}", f"H{a.h}{sym}")
        w = max(
            measure_run_width(txt, font_name=label_font, font_size=label_size, face=FACE_FORMULA)
            for txt in cands
        )
        h = 1.05 * label_size
        return w, h

    dims = [_label_dims(i) for i in range(n)]

    def _comp_without_edge(start: int, u: int, v: int) -> set[int]:
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if (cur == u and nb == v) or (cur == v and nb == u):
                    continue
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        return seen

    clash_thr2 = (0.45 * bl) ** 2

    def _introduces_clash(moving: set[int], stationary: set[int], sx: float, sy: float) -> bool:
        for i in moving:
            if atoms[i].z <= 1:
                continue
            xi, yi = atoms[i].x + sx, atoms[i].y + sy
            for j in stationary:
                if atoms[j].z <= 1:
                    continue
                if j in adj[i]:
                    continue
                dx_c = xi - atoms[j].x
                dy_c = yi - atoms[j].y
                if dx_c * dx_c + dy_c * dy_c < clash_thr2:
                    # 仅当移动前未碰撞、移动后碰撞才拒绝
                    ox = atoms[i].x - atoms[j].x
                    oy = atoms[i].y - atoms[j].y
                    if ox * ox + oy * oy >= clash_thr2:
                        return True
        return False

    for b in bonds:
        if b.partial:
            continue
        ia, ib = b.a, b.b
        if ia == ib or not (0 <= ia < n and 0 <= ib < n):
            continue
        da, db = dims[ia], dims[ib]
        if da is None or db is None:
            continue

        # 桥键判定：移除该键后 ia 与 ib 不再连通（绝不形变环）
        comp_a = _comp_without_edge(ia, ia, ib)
        if ib in comp_a:
            continue
        comp_b = _comp_without_edge(ib, ia, ib)

        dx = atoms[ib].x - atoms[ia].x
        dy = atoms[ib].y - atoms[ia].y
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        ux, uy = dx / dist, dy / dist
        half_a = _half_extent_along_bond(da[0], da[1], ux, uy)
        half_b = _half_extent_along_bond(db[0], db[1], ux, uy)
        vis = dist - half_a - half_b - 2.0 * margin_width
        if vis >= min_vis - 1e-4:
            continue
        delta = min_vis - vis

        if n == 2:
            atoms[ia].x -= 0.5 * delta * ux
            atoms[ia].y -= 0.5 * delta * uy
            atoms[ib].x += 0.5 * delta * ux
            atoms[ib].y += 0.5 * delta * uy
            continue

        a_fixed = bool(comp_a & fixed)
        b_fixed = bool(comp_b & fixed)
        if a_fixed and b_fixed:
            continue
        if a_fixed:
            moving, stationary, sign = comp_b, comp_a, 1.0
        elif b_fixed:
            moving, stationary, sign = comp_a, comp_b, -1.0
        elif len(comp_b) <= len(comp_a):
            moving, stationary, sign = comp_b, comp_a, 1.0
        else:
            moving, stationary, sign = comp_a, comp_b, -1.0

        sx, sy = sign * delta * ux, sign * delta * uy
        if _introduces_clash(moving, stationary, sx, sy):
            continue
        for idx in moving:
            atoms[idx].x += sx
            atoms[idx].y += sy

    return mol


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
               relaxed: bool = False,
               fix_quat_exclude: set[int] | None = None) -> Depiction:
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
        try:
            _align_aromatic_six_rings_pointy_top(mol)
        except Exception:
            pass
    if not relaxed:
        try:
            _fix_acyclic_quaternary_carbons(mol, fixed_atoms=set(cmap.keys()) if cmap else None)
        except Exception:
            pass
    elif fix_quat_exclude is not None:
        try:
            _fix_acyclic_quaternary_carbons(mol, fixed_atoms=set(fix_quat_exclude))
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
    if not cmap and not relaxed:
        _orient_two_atom_horizontal(atoms, bonds, target_bl)
    separate_fragments(atoms, bonds)              # 盐/多片段：各片段水平排开，避免叠在一起
    mol2d = Mol2D(atoms, bonds, name=name, sub=sub)
    if not relaxed:
        scale_ratio = target_bl / BOND_LEN
        expand_starved_labeled_bonds(
            mol2d,
            bond_length=target_bl,
            label_size=10.0 * scale_ratio,
            margin_width=1.6 * scale_ratio,
            explicit_single_carbon=True,
            fixed_atoms=set(cmap.keys()) if cmap else None,
        )
    return Depiction(mol2d, rd_copy)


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

    # 1. 将中心原子放到 (0, 0)，并沿垂直方向/三角双锥展开中心上的取代基
    _shift(comp_c, -mol2d.atoms[c_idx].x, -mol2d.atoms[c_idx].y)
    c_atom = mol2d.atoms[c_idx]
    c_nbrs = [nb for nb in cov_adj[c_idx] if nb in comp_c]
    expanded_tbp_center = False
    if not c_nbrs and c_atom.z == 6 and c_atom.h == 3:
        # 出版级 SN2 甲基三角双锥过渡态（ISSUE-016 / GF-05）：
        # 展开 3 个显式赤道面 C-H 键（上垂直实键 + 左下实楔 + 右下虚楔），中心碳去 H 居中使 δ+ 精准正对 C 节点
        c_atom.h = 0
        c_atom.radical = 0
        c_atom.ignore_warnings = True
        eq_len = target_bl
        h_specs = [
            (-math.pi / 2.0, None, ""),
            (math.radians(122.0), "wedge", "WedgeBegin"),
            (math.radians(58.0), "hash", "WedgedHashBegin"),
        ]
        for ang, st, disp in h_specs:
            h_idx = len(mol2d.atoms)
            mol2d.atoms.append(
                Atom2D(
                    z=1,
                    symbol="H",
                    x=eq_len * math.cos(ang),
                    y=eq_len * math.sin(ang),
                    h=0,
                    charge=0,
                    radical=0,
                )
            )
            mol2d.bonds.append(
                Bond2D(
                    a=c_idx,
                    b=h_idx,
                    order=1,
                    stereo=st,
                    display=disp,
                )
            )
            comp_c.add(h_idx)
            c_nbrs.append(h_idx)
        expanded_tbp_center = True
    elif c_nbrs:
        branches: list[set[int]] = []
        visited_br: set[int] = set()
        for nb in c_nbrs:
            if nb in visited_br:
                continue
            br = _bfs(nb, blocked={c_idx})
            visited_br.update(br)
            branches.append(br)
        # 一级 R-CH2（1 取代基 + 2 隐式 H）与二级 R1R2CH（2 取代基 + 1 隐式 H）SN2 TBP 过渡态：
        # 自动展开中心碳剩余隐式氢为显式赤道面实楔/虚楔 C-H 键，避免光秃倒 T 字
        is_primary_tbp = (c_atom.z == 6 and len(branches) == 1 and len(c_nbrs) == 1 and c_atom.h == 2)
        is_secondary_tbp = (c_atom.z == 6 and len(branches) == 2 and len(c_nbrs) == 2 and c_atom.h == 1)
        if is_primary_tbp:
            tgt_angles = [-math.pi / 2.0]
        elif is_secondary_tbp:
            tgt_angles = [-math.pi / 2.0, math.radians(122.0)]
        elif len(branches) == 1:
            tgt_angles = [-math.pi / 2.0]
        elif len(branches) == 2:
            tgt_angles = [-math.pi / 2.0, math.pi / 2.0]
        else:
            tgt_angles = [-math.pi / 2.0, math.radians(122.0), math.radians(58.0)]
            extra_idx = 0
            while len(tgt_angles) < len(branches):
                ang = -0.35 * math.pi if extra_idx % 2 == 0 else -0.65 * math.pi
                tgt_angles.append(ang)
                extra_idx += 1
        has_any_stereo = any(
            (b.stereo or b.display)
            for b in mol2d.bonds
            if not b.partial and (b.a == c_idx or b.b == c_idx)
        )
        for bi, (br, tgt_ang) in enumerate(zip(branches, tgt_angles)):
            br_nbrs = [nb for nb in c_nbrs if nb in br]
            bx = sum(mol2d.atoms[nb].x for nb in br_nbrs)
            by = sum(mol2d.atoms[nb].y for nb in br_nbrs)
            if math.hypot(bx, by) > 1e-4:
                _rotate_around(br, 0.0, 0.0, tgt_ang - math.atan2(by, bx))
            if (
                ((len(branches) == 3 and bi in (1, 2)) or (is_secondary_tbp and bi == 1))
                and not has_any_stereo
                and len(br_nbrs) == 1
            ):
                nb_id = br_nbrs[0]
                for b in mol2d.bonds:
                    if b.partial:
                        continue
                    if (b.a == c_idx and b.b == nb_id) or (b.b == c_idx and b.a == nb_id):
                        b.a, b.b = c_idx, nb_id
                        b.stereo = "wedge" if bi == 1 else "hash"
                        b.display = "WedgeBegin" if bi == 1 else "WedgedHashBegin"
                        break
        if is_primary_tbp or is_secondary_tbp:
            c_atom.h = 0
            c_atom.radical = 0
            c_atom.ignore_warnings = True
            eq_len = target_bl
            add_h_specs = (
                [
                    (math.radians(122.0), "wedge", "WedgeBegin"),
                    (math.radians(58.0), "hash", "WedgedHashBegin"),
                ]
                if is_primary_tbp
                else [(math.radians(58.0), "hash", "WedgedHashBegin")]
            )
            for ang, st, disp in add_h_specs:
                h_idx = len(mol2d.atoms)
                mol2d.atoms.append(
                    Atom2D(
                        z=1,
                        symbol="H",
                        x=eq_len * math.cos(ang),
                        y=eq_len * math.sin(ang),
                        h=0,
                        charge=0,
                        radical=0,
                    )
                )
                mol2d.bonds.append(
                    Bond2D(
                        a=c_idx,
                        b=h_idx,
                        order=1,
                        stereo=st,
                        display=disp,
                    )
                )
                comp_c.add(h_idx)
                c_nbrs.append(h_idx)
            expanded_tbp_center = True

    # 2. 确定部分键长度，为居中 C/CH3 与左右 HO/Br 预留清晰虚线净空（L_vis >= max(0.76*BL, 3.5*HashSpacing)）
    mol2d.atoms[c_idx].ignore_warnings = True
    mol2d.atoms[nuc_idx].ignore_warnings = True
    mol2d.atoms[lg_idx].ignore_warnings = True
    has_center_label = (not expanded_tbp_center) and c_atom.z == 6 and c_atom.h > 0 and not c_nbrs
    pb_len = max(1.65 * target_bl, 25.5) if has_center_label else max(1.52 * target_bl, 22.0)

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
    """解析机理物种或过渡态 SMILES（支持五价碳等非标准价态、显式映射氢与 atom_map 虚线部分键连接）。"""
    keep_mapped_h = bool(re.search(r"\[(?:\d+)?H:\d+\]", smiles or ""))
    if not partial_bonds:
        if keep_mapped_h:
            ps = Chem.SmilesParserParams()
            ps.removeHs = False
            ps.sanitize = True
            mol = Chem.MolFromSmiles(smiles, ps)
        else:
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

    if keep_mapped_h:
        ps_raw = Chem.SmilesParserParams()
        ps_raw.removeHs = False
        ps_raw.sanitize = False
        raw = Chem.MolFromSmiles(smiles, ps_raw)
    else:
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

    explicit_radicals = [a.GetNumRadicalElectrons() for a in raw.GetAtoms()]
    orig_radicals = list(explicit_radicals)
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

    # 闭壳层/部分键端点绝不由 RDKit SANITIZE_FINDRADICALS 凭空合成虚假自由基电子点（如 [O-:1].[CH3:2].[Br:3] 或 [OH:1].[CH3:2].[Br:3]）
    partial_atoms = {idx for pair in partial_pairs for idx in pair}
    orig_radicals = [
        explicit_radicals[i] if i in partial_atoms else min(r1, r2)
        for i, (r1, r2) in enumerate(zip(rad_raw, rad_nopb))
    ]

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
        fix_quat_exclude=partial_atoms,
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
        scale_ratio = target_bl / BOND_LEN
        expand_starved_labeled_bonds(
            dep.mol2d,
            bond_length=target_bl,
            label_size=10.0 * scale_ratio,
            margin_width=1.6 * scale_ratio,
            explicit_single_carbon=True,
        )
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


# ------------------------------------------------------------ 路径级 MCS 骨架朝向锁定（W2.1）

def _mol2d_to_sanitized_rdmol(mol2d: Mol2D) -> Chem.Mol:
    """将 Mol2D 转为保留 0..N-1 索引且完成芳香性感知的 RDKit Mol（与 golden_auditor 同口径）。"""
    rw = Chem.RWMol()
    for a in mol2d.atoms:
        ra = Chem.Atom(max(0, int(a.z)))
        if a.charge:
            ra.SetFormalCharge(int(a.charge))
        if a.radical:
            ra.SetNumRadicalElectrons(int(a.radical))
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
        Chem.SanitizeMol(mol)
    except Exception:
        try:
            Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            pass
    return mol


def _rotate_mol2d_copy(mol: Mol2D, angle_rad: float) -> Mol2D:
    copied = copy.deepcopy(mol)
    if not copied.atoms or abs(angle_rad) <= 1e-7:
        return copied
    pts = [(a.x, a.y) for a in copied.atoms]
    for a, (nx, ny) in zip(copied.atoms, rotate(pts, angle_rad)):
        a.x, a.y = nx, ny
    return copied


def ensure_aromatic_six_ring_pointy_top_mol2d(mol: Mol2D) -> Mol2D:
    """对齐 Mol2D 中 6 元芳香环：联苯/纯 1,4-对位单苯环水平拉平，其余旋转为尖顶（90° ± 1°）。"""
    if len(mol.atoms) < 6 or not mol.bonds:
        return copy.deepcopy(mol)
    rd = _mol2d_to_sanitized_rdmol(mol)
    rinfo = rd.GetRingInfo()
    atom_rings = rinfo.AtomRings()
    if not atom_rings:
        try:
            Chem.FastFindRings(rd)
            atom_rings = rd.GetRingInfo().AtomRings()
        except Exception:
            return copy.deepcopy(mol)
    aro6 = [
        tuple(ring)
        for ring in atom_rings
        if len(ring) == 6 and all(rd.GetAtomWithIdx(idx).GetIsAromatic() for idx in ring)
    ]
    if not aro6:
        return copy.deepcopy(mol)
    pts = [(a.x, a.y) for a in mol.atoms]
    axis_pair = _find_linear_para_aryl_axis(rd, aro6)
    if axis_pair is not None:
        delta_deg = _pick_axis_horizontal_rotation_deg(pts, axis_pair[0], axis_pair[1])
        if abs(delta_deg) <= 1e-4:
            return copy.deepcopy(mol)
        return _rotate_mol2d_copy(mol, math.radians(delta_deg))
    atom_ring_cnt: dict[int, int] = {}
    for r in aro6:
        for idx in r:
            atom_ring_cnt[idx] = atom_ring_cnt.get(idx, 0) + 1
    _, dominant = min(
        enumerate(aro6),
        key=lambda item: (
            -sum(1 for idx in item[1] if atom_ring_cnt.get(idx, 0) > 1),
            -sum(rd.GetAtomWithIdx(idx).GetDegree() for idx in item[1]),
            item[0],
        ),
    )
    delta_deg = _pick_pointy_top_rotation_deg(pts, dominant)
    if abs(delta_deg) <= 1e-4:
        return copy.deepcopy(mol)
    return _rotate_mol2d_copy(mol, math.radians(delta_deg))


def _best_kabsch_2d(
    mol_pts: list[tuple[float, float]],
    ref_pts: list[tuple[float, float]],
    matches_m: tuple[tuple[int, ...], ...],
    rm: tuple[int, ...],
) -> tuple[float, float, tuple[int, ...]] | None:
    """寻找将 mol 匹配子结构旋转对齐至 ref 的最优 2D 刚体旋转 (best_rmsd, best_theta_rad, best_mm)。"""
    r_sub = [ref_pts[i] for i in rm]
    crx = sum(p[0] for p in r_sub) / len(r_sub)
    cry = sum(p[1] for p in r_sub) / len(r_sub)
    vr = [(p[0] - crx, p[1] - cry) for p in r_sub]

    best_key: tuple[float, float, int, float] | None = None
    best_out: tuple[float, float, tuple[int, ...]] | None = None

    for mm in matches_m:
        m_sub = [mol_pts[i] for i in mm]
        cmx = sum(p[0] for p in m_sub) / len(m_sub)
        cmy = sum(p[1] for p in m_sub) / len(m_sub)
        vm = [(p[0] - cmx, p[1] - cmy) for p in m_sub]

        # 旋转角 theta 将 vm 旋转至 vr
        num = sum(mx * ry - my * rx for (mx, my), (rx, ry) in zip(vm, vr))
        den = sum(mx * rx + my * ry for (mx, my), (rx, ry) in zip(vm, vr))
        theta = math.atan2(num, den)
        ca, sa = math.cos(theta), math.sin(theta)
        sq = 0.0
        for (mx, my), (rx, ry) in zip(vm, vr):
            tx = mx * ca - my * sa
            ty = mx * sa + my * ca
            sq += (tx - rx) ** 2 + (ty - ry) ** 2
        rmsd = math.sqrt(sq / len(vm))
        delta_deg = abs(math.degrees(theta))
        # 对称苯环等最小转角平手（如 +30° vs -30°）时，优先选横向(landscape)包围盒（如 Ph-B(OH)2 横向舒展）
        rxs = [p[0] * ca - p[1] * sa for p in mol_pts]
        rys = [p[0] * sa + p[1] * ca for p in mol_pts]
        rw = max(rxs) - min(rxs)
        rh = max(rys) - min(rys)
        is_portrait = 0 if rw >= rh - 1e-3 else 1
        aspect = rw / max(rh, 1e-4)
        key = (round(rmsd, 2), round(delta_deg, 1), is_portrait, -round(aspect, 3))
        if best_key is None or key < best_key:
            best_key = key
            best_out = (rmsd, theta, mm)
    return best_out


def mcs_atom_count(mol_a: Mol2D, mol_b: Mol2D) -> int:
    """计算两个 Mol2D 的环完整最大公共子结构重原子数（供路径锚点匹配选参）。"""
    if len(mol_a.atoms) < 2 or len(mol_b.atoms) < 2:
        return 0
    try:
        ra = _mol2d_to_sanitized_rdmol(mol_a)
        rb = _mol2d_to_sanitized_rdmol(mol_b)
        res = rdFMCS.FindMCS(
            [ra, rb],
            timeout=1,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrder,
        )
        return int(res.numAtoms)
    except Exception:
        return 0


def align_mol2d_to_reference(
    mol: Mol2D,
    ref: Mol2D,
    smiles: str = "",
    ref_smiles: str = "",
    *,
    bond_length: float = BOND_LEN,
    min_atoms: int = 5,
) -> Mol2D:
    """将 mol 按最大公共子结构（MCS）锁定至 ref 的 2D 朝向（Δθ_MCS <= 2.0°）。

    1. 优先尝试纯 2D Kabsch 刚体旋转（100% 保持手性与坐标）；若 RMSD <= 0.35 * BL 直接采用；
    2. 若 2D 存在镜像翻转（RMSD 较大），构造 Å 级 coord_map 重新出图并校验 Δθ_MCS <= 2.0° 与 CIP；
    3. 重新出图回退时安全退回到最佳刚体旋转，绝不损坏分子结构。
    """
    _ = ref_smiles
    if len(mol.atoms) < min_atoms or len(ref.atoms) < min_atoms:
        return copy.deepcopy(mol)

    bl = float(bond_length) if bond_length and bond_length > 0 else BOND_LEN
    rd_mol = _mol2d_to_sanitized_rdmol(mol)
    rd_ref = _mol2d_to_sanitized_rdmol(ref)

    res = rdFMCS.FindMCS(
        [rd_ref, rd_mol],
        timeout=2,
        ringMatchesRingOnly=True,
        completeRingsOnly=True,
        atomCompare=rdFMCS.AtomCompare.CompareElements,
        bondCompare=rdFMCS.BondCompare.CompareOrder,
    )
    if res.numAtoms < min_atoms or not res.smartsString:
        return copy.deepcopy(mol)

    query = Chem.MolFromSmarts(res.smartsString)
    if query is None:
        return copy.deepcopy(mol)
    has_ring_mcs = any(b.IsInRing() for b in query.GetBonds()) or ("@" in res.smartsString)
    min_heavy = min(
        sum(1 for a in mol.atoms if a.z > 1),
        sum(1 for a in ref.atoms if a.z > 1),
    )
    if not has_ring_mcs and res.numAtoms < 0.45 * max(1, min_heavy):
        return copy.deepcopy(mol)

    rm = rd_ref.GetSubstructMatch(query)
    matches_m = rd_mol.GetSubstructMatches(query, uniquify=False)
    if not rm or not matches_m:
        return copy.deepcopy(mol)

    ref_pts = [(a.x, a.y) for a in ref.atoms]
    mol_pts = [(a.x, a.y) for a in mol.atoms]
    kabsch = _best_kabsch_2d(mol_pts, ref_pts, matches_m, rm)
    if kabsch is None:
        return copy.deepcopy(mol)

    best_rmsd, best_theta, best_mm = kabsch
    rigid_rotated = _rotate_mol2d_copy(mol, best_theta)
    # 同时检查对齐后单原子最大偏差（避免大分子公共母核内局部醛基 =O/-H 上下翻转被全局 RMSD 稀释）
    crx = sum(ref.atoms[ri].x for ri in rm) / len(rm)
    cry = sum(ref.atoms[ri].y for ri in rm) / len(rm)
    cmx = sum(rigid_rotated.atoms[mi].x for mi in best_mm) / len(best_mm)
    cmy = sum(rigid_rotated.atoms[mi].y for mi in best_mm) / len(best_mm)
    max_atom_err = max(
        math.hypot(
            (rigid_rotated.atoms[mi].x - cmx) - (ref.atoms[ri].x - crx),
            (rigid_rotated.atoms[mi].y - cmy) - (ref.atoms[ri].y - cry),
        )
        for ri, mi in zip(rm, best_mm)
    )
    if best_rmsd <= 0.35 * bl and max_atom_err <= 0.75 * bl:
        return rigid_rotated

    # Phase 2: 2D 镜像翻转或构象差异较大时，用 ref 坐标构象约束重排
    src_rd = Chem.MolFromSmiles(smiles) if smiles else None
    if src_rd is not None:
        # 与 depict_mol 一致：先展开显式醛基氢，确保含 [#1] 的醛基 MCS 查询可完整匹配并锁定 =O / -H 同侧朝向
        try:
            ald_matches = src_rd.GetSubstructMatches(Chem.MolFromSmarts("[CH1](=O)"))
            if ald_matches:
                ald_idxs = [m[0] for m in ald_matches if src_rd.GetAtomWithIdx(m[0]).GetNumImplicitHs() > 0]
                if ald_idxs:
                    src_rd = Chem.AddHs(src_rd, onlyOnAtoms=ald_idxs)
        except Exception:
            pass
    else:
        src_rd = rd_mol
    mm_src = src_rd.GetSubstructMatch(query)
    if mm_src and len(mm_src) == len(rm):
        pt_to_ang = 1.5 / bl
        cmap = {
            int(mi): Point2D(ref.atoms[ri].x * pt_to_ang, -ref.atoms[ri].y * pt_to_ang)
            for ri, mi in zip(rm, mm_src)
        }
        try:
            dep = depict_mol(
                src_rd,
                name=mol.name,
                sub=mol.sub,
                align_backbone=False,
                bond_length=bl,
                coord_map=cmap,
                check_clash=True,
                fallback_on_distort=True,
            )
            cand = dep.mol2d
            cand.formula = mol.formula
            # 校验重排后的 CIP（若原 SMILES 带确定手性中心）
            cip_ok = True
            if smiles:
                exp_cip = cip_labels(smiles)
                if exp_cip:
                    from .prepare import _rendered_centers

                    centers = _rendered_centers(cand)
                    got_cip = "".join(sorted(c for _, c in centers if c in ("R", "S")))
                    if got_cip != exp_cip:
                        cip_ok = False
            if cip_ok:
                rd_cand = _mol2d_to_sanitized_rdmol(cand)
                cand_matches = rd_cand.GetSubstructMatches(query, uniquify=False)
                if cand_matches:
                    cand_pts = [(a.x, a.y) for a in cand.atoms]
                    k2 = _best_kabsch_2d(cand_pts, ref_pts, cand_matches, rm)
                    if k2 is not None:
                        c_rmsd, c_theta, _ = k2
                        c_delta = abs(math.degrees(c_theta))
                        if c_delta <= 2.0 and c_rmsd <= best_rmsd + 0.5:
                            return cand
                        if c_rmsd <= 0.35 * bl:
                            return _rotate_mol2d_copy(cand, c_theta)
        except Exception:
            pass

    return rigid_rotated


