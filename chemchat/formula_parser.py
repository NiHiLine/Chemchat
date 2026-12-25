"""Clean-room generative condensed structural formula parser (stdlib + RDKit only).

Converts standard organic/inorganic condensed structural formulas (e.g.
``PhB(OH)2``, ``Me3SiCN``, ``i-Pr2NEt``, ``MeO2CCH2CH2CO2Me``, ``BocNHCH2COOH``,
``p-MeOC6H4Br``, ``Ph2P(O)H``) into RDKit-sanitized canonical SMILES purely from
standard covalent valence rules and common textbook organic substituent macros.

Returns ``None`` cleanly on natural-language prose, trivial/IUPAC names, CJK text,
Markush wildcards (``Ar``, ``R``, ``X``, etc.), or chemically invalid strings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable

from rdkit import Chem

# ------------------------------------------------------------------ Normalization & Guards

_UNICODE_TRANS = str.maketrans({
    "\u2080": "0", "\u2081": "1", "\u2082": "2", "\u2083": "3", "\u2084": "4",
    "\u2085": "5", "\u2086": "6", "\u2087": "7", "\u2088": "8", "\u2089": "9",
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2261": "#",
})

_REJECT_RE = re.compile(r"[\s\u3000-\u303f\u4e00-\u9fff\uff00-\uffef\*\.\u00b7\u2022,@\[\]{};:?!/\\]")
_MARKUSH_WORD_RE = re.compile(
    r"(?:^|(?<=[^A-Za-z]))(?:Ar|Het|PG|LG|EWG|EDG|Nu|El)(?=$|[^a-z])"
)
# Standalone R / X (not part of valid element/macro like Br, Pr, Cr, Fr, Sr, Zr, Ir, Kr, Xe)
_ARYL_SPLIT_RE = re.compile(r"^(o-|m-|p-|2-|3-|4-)(.+)C6H4(.+)$")

# Standard covalent valences for supported organic / main-group elements.
_ALLOWED_VALENCES: dict[str, tuple[int, ...]] = {
    "H": (1,),
    "D": (1,),
    "F": (1,),
    "Cl": (1,),
    "Br": (1,),
    "I": (1,),
    "Li": (1,),
    "B": (3,),
    "C": (4,),
    "Si": (4,),
    "N": (3,),
    "P": (3, 5),
    "O": (2,),
    "S": (2, 4, 6),
    "Se": (2,),
    "Mg": (2,),
}

_ELEMENT_Z: dict[str, int] = {
    "H": 1, "D": 1, "Li": 3, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "Mg": 12, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Se": 34, "Br": 35, "I": 53,
}

# Monovalent textbook organic substituent macros ([*] marks the single attachment point).
_MACROS: dict[str, str] = {
    "tert-Bu": "[*]C(C)(C)C",
    "sec-Bu": "[*]C(C)CC",
    "iso-Pr": "[*]C(C)C",
    "iso-Bu": "[*]CC(C)C",
    "TBDMS": "[*][Si](C)(C)C(C)(C)C",
    "TBDPS": "[*][Si](c1ccccc1)(c1ccccc1)C(C)(C)C",
    "c-Hex": "[*]C1CCCCC1",
    "Fmoc": "[*]C(=O)OCC1c2ccccc2-c2ccccc12",
    "TIPS": "[*][Si](C(C)C)(C(C)C)C(C)C",
    "Bpin": "[*]B1OC(C)(C)C(C)(C)O1",
    "C6H5": "[*]c1ccccc1",
    "C6F5": "[*]c1c(F)c(F)c(F)c(F)c1F",
    "p-Tol": "[*]c1ccc(C)cc1",
    "o-Tol": "[*]c1ccccc1C",
    "m-Tol": "[*]c1cccc(C)c1",
    "n-Pr": "[*]CCC",
    "i-Pr": "[*]C(C)C",
    "n-Bu": "[*]CCCC",
    "i-Bu": "[*]CC(C)C",
    "s-Bu": "[*]C(C)CC",
    "t-Bu": "[*]C(C)(C)C",
    "c-Pr": "[*]C1CC1",
    "Boc": "[*]C(=O)OC(C)(C)C",
    "Cbz": "[*]C(=O)OCc1ccccc1",
    "TMS": "[*][Si](C)(C)C",
    "TBS": "[*][Si](C)(C)C(C)(C)C",
    "Piv": "[*]C(=O)C(C)(C)C",
    "Tfa": "[*]C(=O)C(F)(F)F",
    "PMB": "[*]Cc1ccc(OC)cc1",
    "MOM": "[*]COC",
    "Mes": "[*]c1c(C)cc(C)cc1C",
    "nPr": "[*]CCC",
    "iPr": "[*]C(C)C",
    "nBu": "[*]CCCC",
    "iBu": "[*]CC(C)C",
    "sBu": "[*]C(C)CC",
    "tBu": "[*]C(C)(C)C",
    "cPr": "[*]C1CC1",
    "Ph": "[*]c1ccccc1",
    "Bn": "[*]Cc1ccccc1",
    "Me": "[*]C",
    "Et": "[*]CC",
    "Pr": "[*]CCC",
    "Bu": "[*]CCCC",
    "Cy": "[*]C1CCCCC1",
    "Ac": "[*]C(=O)C",
    "Bz": "[*]C(=O)c1ccccc1",
    "Ts": "[*]S(=O)(=O)c1ccc(C)cc1",
    "Ms": "[*]S(=O)(=O)C",
    "Tf": "[*]S(=O)(=O)C(F)(F)F",
}

_SORTED_MACROS: tuple[str, ...] = tuple(sorted(_MACROS.keys(), key=len, reverse=True))
_SORTED_ELEMENTS: tuple[str, ...] = tuple(sorted(_ELEMENT_Z.keys(), key=len, reverse=True))

_MONOVALENT_ELEMENTS = frozenset({"H", "D", "F", "Cl", "Br", "I", "Li"})


# ------------------------------------------------------------------ Lightweight Graph Model


@dataclass
class _Atom:
    sym: str
    z: int
    charge: int = 0
    isotope: int = 0
    allowed_val: tuple[int, ...] = (4,)
    fixed_val: bool = False  # True for atoms imported from a pre-validated macro/functional template


@dataclass
class _Bond:
    a: int
    b: int
    order: int = 1


@dataclass
class _Graph:
    atoms: list[_Atom] = field(default_factory=list)
    bonds: list[_Bond] = field(default_factory=list)

    def copy(self) -> "_Graph":
        return _Graph(
            atoms=[_Atom(a.sym, a.z, a.charge, a.isotope, a.allowed_val, a.fixed_val) for a in self.atoms],
            bonds=[_Bond(b.a, b.b, b.order) for b in self.bonds],
        )

    def add_atom(
        self,
        sym: str,
        *,
        charge: int = 0,
        isotope: int = 0,
        allowed_val: tuple[int, ...] | None = None,
        fixed_val: bool = False,
    ) -> int:
        z = _ELEMENT_Z[sym]
        if sym == "D" and isotope == 0:
            isotope = 2
        av = allowed_val if allowed_val is not None else _ALLOWED_VALENCES[sym]
        self.atoms.append(_Atom(sym, z, charge, isotope, av, fixed_val))
        return len(self.atoms) - 1

    def add_bond(self, a: int, b: int, order: int = 1) -> None:
        self.bonds.append(_Bond(a, b, order))

    def bond_order_sum(self, idx: int) -> int:
        total = 0
        for b in self.bonds:
            if b.a == idx or b.b == idx:
                total += b.order
        return total

    def merge(self, other: "_Graph") -> list[int]:
        offset = len(self.atoms)
        for a in other.atoms:
            self.atoms.append(_Atom(a.sym, a.z, a.charge, a.isotope, a.allowed_val, a.fixed_val))
        for b in other.bonds:
            self.bonds.append(_Bond(b.a + offset, b.b + offset, b.order))
        return list(range(offset, offset + len(other.atoms)))

    def remaining_valences(self, idx: int) -> tuple[int, ...]:
        a = self.atoms[idx]
        used = self.bond_order_sum(idx)
        return tuple(v - used for v in a.allowed_val if v >= used)

    def to_rdmol(self) -> Chem.Mol | None:
        if not self.atoms:
            return None
        rw = Chem.RWMol()
        for a in self.atoms:
            ra = Chem.Atom(a.z)
            if a.charge:
                ra.SetFormalCharge(a.charge)
            if a.isotope:
                ra.SetIsotope(a.isotope)
            rw.AddAtom(ra)
        bmap = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
        for b in self.bonds:
            if b.a == b.b:
                return None
            if rw.GetBondBetweenAtoms(b.a, b.b) is not None:
                return None
            bt = bmap.get(b.order)
            if bt is None:
                return None
            rw.AddBond(b.a, b.b, bt)
        mol = rw.GetMol()
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return None
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() <= 0:
                return None
            if atom.GetNumRadicalElectrons() != 0:
                return None
        return mol


def _graph_from_macro_smiles(smiles: str) -> tuple[_Graph, int]:
    """Build a _Graph from a monovalent [*]-anchored SMILES; returns (graph, attach_idx)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid macro smiles: {smiles}")
    mol = Chem.AddHs(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)

    dummy_idx = None
    attach_old = None
    for a in mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            nbrs = a.GetNeighbors()
            if len(nbrs) != 1:
                raise ValueError(f"macro must have degree-1 dummy: {smiles}")
            dummy_idx = a.GetIdx()
            attach_old = nbrs[0].GetIdx()
            break
    if dummy_idx is None or attach_old is None:
        raise ValueError(f"macro missing dummy atom: {smiles}")

    g = _Graph()
    idx_map: dict[int, int] = {}
    for a in mol.GetAtoms():
        if a.GetIdx() == dummy_idx:
            continue
        sym = "D" if (a.GetAtomicNum() == 1 and a.GetIsotope() == 2) else a.GetSymbol()
        # Total valence of this atom in the macro (including the removed dummy bond for attach_old)
        deg_sum = int(round(sum(b.GetBondTypeAsDouble() for b in a.GetBonds())))
        idx_map[a.GetIdx()] = g.add_atom(
            sym,
            charge=a.GetFormalCharge(),
            isotope=a.GetIsotope(),
            allowed_val=(deg_sum,),
            fixed_val=True,
        )
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i == dummy_idx or j == dummy_idx:
            continue
        order = max(1, int(round(b.GetBondTypeAsDouble())))
        g.add_bond(idx_map[i], idx_map[j], order)
    return g, idx_map[attach_old]


_MACRO_GRAPHS: dict[str, tuple[_Graph, int]] = {
    name: _graph_from_macro_smiles(smi) for name, smi in _MACROS.items()
}


# ------------------------------------------------------------------ Tokenizer


@dataclass
class _Token:
    kind: str  # "MACRO" | "ATOM" | "BOND" | "GROUP"
    value: object
    count: int = 1


def _read_int(s: str, pos: int) -> tuple[int, int]:
    start = pos
    while pos < len(s) and s[pos].isdigit():
        pos += 1
    if pos == start:
        return 1, pos
    val = int(s[start:pos])
    if val <= 0 or val > 40:
        return -1, pos
    return val, pos


def _tokenize_slice(s: str, start: int = 0, end: int | None = None) -> list[_Token] | None:
    if end is None:
        end = len(s)
    tokens: list[_Token] = []
    pos = start
    while pos < end:
        ch = s[pos]
        if ch == "(":
            depth = 1
            j = pos + 1
            while j < end and depth > 0:
                if s[j] == "(":
                    depth += 1
                elif s[j] == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                return None
            inner = _tokenize_slice(s, pos + 1, j - 1)
            if not inner:
                return None
            cnt, next_pos = _read_int(s, j)
            if cnt < 1:
                return None
            tokens.append(_Token("GROUP", inner, cnt))
            pos = next_pos
            continue
        if ch == ")":
            return None
        if ch in ("=", "#", "-"):
            if ch == "-":
                # Check if '-' is part of a macro prefix? No, macros with '-' start with letters (i-Pr, t-Bu).
                tokens.append(_Token("BOND", 1, 1))
            elif ch == "=":
                tokens.append(_Token("BOND", 2, 1))
            else:
                tokens.append(_Token("BOND", 3, 1))
            pos += 1
            continue

        # Try macros longest-first
        matched_macro = None
        for m in _SORTED_MACROS:
            if s.startswith(m, pos):
                # Guard: C6H5 / C6F5 must not be followed by another digit
                end_m = pos + len(m)
                if m in ("C6H5", "C6F5") and end_m < end and s[end_m].isdigit():
                    continue
                # Guard: lowercase-initial prefix macro (e.g. t-Bu, iPr, nBu) cannot follow lowercase letter
                if m[0].islower() and pos > start and s[pos - 1].islower():
                    continue
                matched_macro = m
                break
        if matched_macro is not None:
            cnt, next_pos = _read_int(s, pos + len(matched_macro))
            if cnt < 1:
                return None
            tokens.append(_Token("MACRO", matched_macro, cnt))
            pos = next_pos
            continue

        # Try organic / main-group elements longest-first
        matched_el = None
        for el in _SORTED_ELEMENTS:
            if s.startswith(el, pos):
                matched_el = el
                break
        if matched_el is not None:
            cnt, next_pos = _read_int(s, pos + len(matched_el))
            if cnt < 1:
                return None
            tokens.append(_Token("ATOM", matched_el, cnt))
            pos = next_pos
            continue

        # Any unconsumed character (lowercase English words, Markush R/X, invalid symbols) fails cleanly
        return None
    return tokens


# ------------------------------------------------------------------ Functional Unit Folding & Parsing


@dataclass
class _Unit:
    """A structural unit in a linear condensed sequence.

    kind:
      - "MONO": monovalent substituent (1 open valence on ``port``), repeated ``count`` times.
      - "OXO":  divalent double-bonded pendant (e.g. ``(=O)`` / ``(O)``), attaches via bond order 2.
      - "CENTER": multivalent atom or divalent linker (``left_port`` -> ``right_port``).
      - "BOND": explicit bond order between adjacent units (1, 2, or 3).
    """

    kind: str
    graph: _Graph | None = None
    left_port: int = 0
    right_port: int = 0
    count: int = 1
    bond_order: int = 1
    can_be_oxo_pendant: bool = False  # True for bare ATOM("O", 1)
    is_explicit_h: bool = False


def _make_nitro_graph() -> tuple[_Graph, int]:
    g = _Graph()
    n_idx = g.add_atom("N", charge=1, allowed_val=(4,), fixed_val=True)
    o1 = g.add_atom("O", charge=0, allowed_val=(2,), fixed_val=True)
    o2 = g.add_atom("O", charge=-1, allowed_val=(1,), fixed_val=True)
    g.add_bond(n_idx, o1, 2)
    g.add_bond(n_idx, o2, 1)
    return g, n_idx


def _make_carboxyl_linker(*, reversed_dir: bool) -> tuple[_Graph, int, int]:
    """Build divalent -C(=O)-O- (forward) or -O-C(=O)- (reversed)."""
    g = _Graph()
    c_idx = g.add_atom("C", allowed_val=(4,), fixed_val=True)
    o_dbl = g.add_atom("O", allowed_val=(2,), fixed_val=True)
    o_sgl = g.add_atom("O", allowed_val=(2,), fixed_val=True)
    g.add_bond(c_idx, o_dbl, 2)
    g.add_bond(c_idx, o_sgl, 1)
    if reversed_dir:
        return g, o_sgl, c_idx
    return g, c_idx, o_sgl


def _make_sulfonyl_linker() -> tuple[_Graph, int, int]:
    g = _Graph()
    s_idx = g.add_atom("S", allowed_val=(6,), fixed_val=True)
    o1 = g.add_atom("O", allowed_val=(2,), fixed_val=True)
    o2 = g.add_atom("O", allowed_val=(2,), fixed_val=True)
    g.add_bond(s_idx, o1, 2)
    g.add_bond(s_idx, o2, 2)
    return g, s_idx, s_idx


def _make_single_atom_unit(sym: str, count: int) -> _Unit:
    g = _Graph()
    idx = g.add_atom(sym)
    if sym in _MONOVALENT_ELEMENTS:
        return _Unit(
            kind="MONO",
            graph=g,
            left_port=idx,
            right_port=idx,
            count=count,
            is_explicit_h=(sym in ("H", "D")),
        )
    if count > 1:
        # Rare subscripted multivalent atom outside folded NO2/CO2/SO2/O2C
        return _Unit(kind="MULTI_ATOM", graph=g, left_port=idx, right_port=idx, count=count)
    return _Unit(
        kind="CENTER",
        graph=g,
        left_port=idx,
        right_port=idx,
        count=1,
        can_be_oxo_pendant=(sym == "O"),
    )


def _tokens_to_units(tokens: list[_Token], depth: int = 0) -> list[_Unit] | None:
    if depth > 6:
        return None
    units: list[_Unit] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]

        # 1. Explicit bond
        if tok.kind == "BOND":
            units.append(_Unit(kind="BOND", bond_order=int(tok.value)))
            i += 1
            continue

        # 2. Macro -> MONO
        if tok.kind == "MACRO":
            mg, mp = _MACRO_GRAPHS[str(tok.value)]
            units.append(_Unit(kind="MONO", graph=mg.copy(), left_port=mp, right_port=mp, count=tok.count))
            i += 1
            continue

        # 3. Parenthesized GROUP
        if tok.kind == "GROUP":
            inner: list[_Token] = tok.value  # type: ignore[assignment]
            # Special case: (=O), (=S), (O) -> divalent oxo/thio pendant
            if (
                len(inner) == 2
                and inner[0].kind == "BOND"
                and inner[0].value == 2
                and inner[1].kind == "ATOM"
                and inner[1].value in ("O", "S")
                and inner[1].count == 1
            ):
                g = _Graph()
                oidx = g.add_atom(str(inner[1].value), allowed_val=(2,), fixed_val=True)
                units.append(_Unit(kind="OXO", graph=g, left_port=oidx, right_port=oidx, count=tok.count))
                i += 1
                continue
            if (
                len(inner) == 1
                and inner[0].kind == "ATOM"
                and inner[0].value in ("O", "S")
                and inner[0].count == 1
            ):
                g = _Graph()
                oidx = g.add_atom(str(inner[0].value), allowed_val=(2,), fixed_val=True)
                units.append(_Unit(kind="OXO", graph=g, left_port=oidx, right_port=oidx, count=tok.count))
                i += 1
                continue

            # Explicit (=...) double-bonded group (e.g. (=NH), (=CH2))
            explicit_dbl = False
            if inner and inner[0].kind == "BOND" and inner[0].value == 2:
                explicit_dbl = True
                inner = inner[1:]

            inner_units = _tokens_to_units(inner, depth + 1)
            if not inner_units:
                return None

            if explicit_dbl:
                # Must parse as a divalent fragment with 2 open valences on a single port
                res2 = _solve_open_fragment(inner_units, target_open_left=2, target_open_right=0)
                if res2 is None:
                    return None
                fg, port, _ = res2
                units.append(_Unit(kind="OXO", graph=fg, left_port=port, right_port=port, count=tok.count))
                i += 1
                continue

            # Try as monovalent substituent first (e.g. (OH)2, (OMe)3, (MeO)3, (CH3)3, (i-Pr)2, (CO2Et)2)
            # Exception: divalent chain repeat like (CH2)3, (CF2)2 has open valence 2 (not 1), so monovalent fails
            # and falls cleanly to divalent chain unrolling!
            mono_res = _solve_monovalent_group(inner_units)
            if mono_res is not None:
                fg, port = mono_res
                units.append(_Unit(kind="MONO", graph=fg, left_port=port, right_port=port, count=tok.count))
                i += 1
                continue

            # Try as divalent chain repeat (e.g. (CH2)3 -> CH2 - CH2 - CH2)
            div_res = _solve_divalent_group(inner_units)
            if div_res is not None:
                fg, lp, rp = div_res
                for _ in range(tok.count):
                    units.append(_Unit(kind="CENTER", graph=fg.copy(), left_port=lp, right_port=rp, count=1))
                i += 1
                continue

            return None

        # 4. Functional atom patterns (NO2, O2N, CO2, O2C, SO2, OHC)
        if tok.kind == "ATOM":
            sym = str(tok.value)
            cnt = tok.count

            # NO2 -> monovalent nitro
            if (
                sym == "N"
                and cnt == 1
                and i + 1 < n
                and tokens[i + 1].kind == "ATOM"
                and tokens[i + 1].value == "O"
                and tokens[i + 1].count == 2
            ):
                ng, np = _make_nitro_graph()
                units.append(_Unit(kind="MONO", graph=ng, left_port=np, right_port=np, count=1))
                i += 2
                continue

            # O2N -> reversed monovalent nitro
            if (
                sym == "O"
                and cnt == 2
                and i + 1 < n
                and tokens[i + 1].kind == "ATOM"
                and tokens[i + 1].value == "N"
                and tokens[i + 1].count == 1
            ):
                ng, np = _make_nitro_graph()
                units.append(_Unit(kind="MONO", graph=ng, left_port=np, right_port=np, count=1))
                i += 2
                continue

            # SO2 -> divalent sulfonyl linker -S(=O)(=O)- (or SO3H when followed by O3 H)
            if (
                sym == "S"
                and cnt == 1
                and i + 1 < n
                and tokens[i + 1].kind == "ATOM"
                and tokens[i + 1].value == "O"
                and tokens[i + 1].count == 2
            ):
                sg, slp, srp = _make_sulfonyl_linker()
                units.append(_Unit(kind="CENTER", graph=sg, left_port=slp, right_port=srp, count=1))
                i += 2
                continue
            if (
                sym == "S"
                and cnt == 1
                and i + 1 < n
                and tokens[i + 1].kind == "ATOM"
                and tokens[i + 1].value == "O"
                and tokens[i + 1].count == 3
            ):
                sg, slp, srp = _make_sulfonyl_linker()
                o_oh = sg.add_atom("O", allowed_val=(2,), fixed_val=True)
                sg.add_bond(srp, o_oh, 1)
                units.append(_Unit(kind="CENTER", graph=sg, left_port=slp, right_port=o_oh, count=1))
                i += 2
                continue

            # CO2 -> divalent -C(=O)-O- (unless standalone CO2, which is O=C=O)
            if (
                sym == "C"
                and cnt == 1
                and i + 1 < n
                and tokens[i + 1].kind == "ATOM"
                and tokens[i + 1].value == "O"
                and tokens[i + 1].count == 2
                and not (i == 0 and n == 2)
            ):
                cg, clp, crp = _make_carboxyl_linker(reversed_dir=False)
                units.append(_Unit(kind="CENTER", graph=cg, left_port=clp, right_port=crp, count=1))
                i += 2
                continue

            # O2C -> reversed divalent -O-C(=O)- (e.g. MeO2C..., HO2C..., EtO2C...)
            if (
                sym == "O"
                and cnt == 2
                and i + 1 < n
                and tokens[i + 1].kind == "ATOM"
                and tokens[i + 1].value == "C"
                and tokens[i + 1].count == 1
            ):
                cg, clp, crp = _make_carboxyl_linker(reversed_dir=True)
                units.append(_Unit(kind="CENTER", graph=cg, left_port=clp, right_port=crp, count=1))
                i += 2
                continue

            # OOC -> reversed divalent -O-C(=O)- (e.g. HOOCCH2COOH, MeOOCCH2COOMe)
            if (
                sym == "O"
                and cnt == 1
                and i + 2 < n
                and tokens[i + 1].kind == "ATOM"
                and tokens[i + 1].value == "O"
                and tokens[i + 1].count == 1
                and tokens[i + 2].kind == "ATOM"
                and tokens[i + 2].value == "C"
                and tokens[i + 2].count == 1
                and units
                and units[-1].kind == "MONO"
            ):
                cg, clp, crp = _make_carboxyl_linker(reversed_dir=True)
                units.append(_Unit(kind="CENTER", graph=cg, left_port=clp, right_port=crp, count=1))
                i += 3
                continue

            # OHC at start -> reversed aldehyde H-C(=O)-
            if (
                i == 0
                and sym == "O"
                and cnt == 1
                and i + 2 < n
                and tokens[i + 1].kind == "ATOM"
                and tokens[i + 1].value == "H"
                and tokens[i + 1].count == 1
                and tokens[i + 2].kind == "ATOM"
                and tokens[i + 2].value == "C"
                and tokens[i + 2].count == 1
            ):
                ag = _Graph()
                c_idx = ag.add_atom("C", allowed_val=(4,), fixed_val=True)
                o_idx = ag.add_atom("O", allowed_val=(2,), fixed_val=True)
                h_idx = ag.add_atom("H", allowed_val=(1,), fixed_val=True)
                ag.add_bond(c_idx, o_idx, 2)
                ag.add_bond(c_idx, h_idx, 1)
                units.append(_Unit(kind="MONO", graph=ag, left_port=c_idx, right_port=c_idx, count=1))
                i += 3
                continue

            # Standalone O2 (in CO2 or H2O2 or O2)
            if sym == "O" and cnt == 2:
                # Expand O2 into two O atoms (e.g. H2O2 -> H-O-O-H, or CO2 -> O=C=O handled via C + 2x OXO)
                if i == 1 and n == 2 and tokens[0].kind == "ATOM" and tokens[0].value == "C" and tokens[0].count == 1:
                    g = _Graph()
                    oidx = g.add_atom("O", allowed_val=(2,), fixed_val=True)
                    units.append(_Unit(kind="OXO", graph=g, left_port=oidx, right_port=oidx, count=2))
                else:
                    for _ in range(2):
                        units.append(_make_single_atom_unit("O", 1))
                i += 1
                continue

            # Reject subscripted non-monovalent elements like C6 or N3 that weren't folded
            if sym not in _MONOVALENT_ELEMENTS and cnt > 1:
                return None

            units.append(_make_single_atom_unit(sym, cnt))
            i += 1
            continue

        return None

    return units


# ------------------------------------------------------------------ Valence-Driven Chain Solver


@dataclass
class _Node:
    graph: _Graph
    left_port: int
    right_port: int
    bond_to_prev: int = 0  # 0 = unspecified (infer 1/2/3), 1/2/3 = explicit


def _attach_unit_to_port(host: _Graph, host_port: int, sub: _Unit, bond_order: int = 1) -> bool:
    assert sub.graph is not None
    rem = host.remaining_valences(host_port)
    need = bond_order * sub.count
    if not any(r >= need for r in rem):
        return False
    for _ in range(sub.count):
        mapping = host.merge(sub.graph)
        host.add_bond(host_port, mapping[sub.left_port], bond_order)
    return True


def _build_candidate_chains(units: list[_Unit]) -> list[list[_Node]]:
    """Convert a sequence of _Units into 1+ candidate linear backbone _Node lists.

    Branching happens only on the rare chemically ambiguous choice: whether an
    unsubscripted ``O`` immediately following an unsaturated backbone atom (C/P/S)
    acts as a carbonyl/phosphoryl/sulfoxide ``=O`` pendant OR as an ether/alcohol
    ``-O-`` chain linker.
    """
    # Step 1: Collect leading MONO units before the first CENTER
    first_center = next((idx for idx, u in enumerate(units) if u.kind == "CENTER"), None)
    if first_center is None:
        # Pure monovalent expression (e.g. t-BuBr, PhCl, HCl, Br2, Ph-Br)
        monos = [u for u in units if u.kind == "MONO"]
        bonds = [u for u in units if u.kind == "BOND"]
        if any(u.kind not in ("MONO", "BOND") for u in units):
            return []
        if len(bonds) > 1 or (bonds and bonds[0].bond_order != 1):
            return []
        expanded: list[_Unit] = []
        for m in monos:
            for _ in range(m.count):
                expanded.append(_Unit("MONO", m.graph.copy(), m.left_port, m.right_port, 1))
        if len(expanded) == 1:
            u0 = expanded[0]
            return [[_Node(u0.graph.copy(), u0.left_port, u0.right_port, 0)]]
        if len(expanded) == 2:
            u0, u1 = expanded
            return [[
                _Node(u0.graph.copy(), u0.left_port, u0.right_port, 0),
                _Node(u1.graph.copy(), u1.left_port, u1.right_port, 1),
            ]]
        return []

    leading_monos: list[_Unit] = []
    explicit_bond_to_first = 0
    for u in units[:first_center]:
        if u.kind == "MONO":
            leading_monos.append(u)
        elif u.kind == "BOND":
            explicit_bond_to_first = u.bond_order
        else:
            return []

    first_u = units[first_center]
    assert first_u.graph is not None
    base_g = first_u.graph.copy()
    # Attach leading monovalents to the first center's left_port
    for lm in leading_monos:
        bo = explicit_bond_to_first if (len(leading_monos) == 1 and lm.count == 1 and explicit_bond_to_first) else 1
        if not _attach_unit_to_port(base_g, first_u.left_port, lm, bo):
            return []

    init_nodes = [_Node(base_g, first_u.left_port, first_u.right_port, 0)]
    results: list[list[_Node]] = []

    def _rec(idx: int, nodes: list[_Node], pending_bond: int) -> None:
        if len(results) >= 16:
            return
        if idx >= len(units):
            if pending_bond == 0:
                results.append(nodes)
            return

        u = units[idx]
        cur = nodes[-1]

        if u.kind == "BOND":
            if pending_bond != 0:
                return
            _rec(idx + 1, nodes, u.bond_order)
            return

        if u.kind == "OXO":
            if pending_bond != 0:
                return
            g2 = cur.graph.copy()
            if _attach_unit_to_port(g2, cur.right_port, u, bond_order=2):
                new_nodes = nodes[:-1] + [_Node(g2, cur.left_port, cur.right_port, cur.bond_to_prev)]
                _rec(idx + 1, new_nodes, 0)
            return

        if u.kind == "MONO":
            # Look ahead: is there another CENTER ahead?
            # If pending_bond == 0 and u is a trailing substituent on cur (e.g., H2, F3, Cl2, (OH)2, Me3)
            # OR u is at the end of the chain: attach to cur.right_port!
            # Wait: what if u is a leading substituent of the NEXT center (e.g. Me in Ph-O-Me vs CH3CONMe2)?
            # Notice:
            #   - If u is at the end (no CENTER after idx): MUST attach to cur.right_port.
            #   - If u is explicit H/D, or count >= 2, or came from a parenthesized group:
            #     could attach to cur.right_port; if cur cannot take it and a CENTER follows, it may belong to next CENTER!
            has_next_center = any(units[k].kind == "CENTER" for k in range(idx + 1, len(units)))
            tried = False

            # Branch A: attach MONO to current center
            g2 = cur.graph.copy()
            bo = pending_bond if pending_bond else 1
            if (bo == 1 or u.count == 1) and _attach_unit_to_port(g2, cur.right_port, u, bond_order=bo):
                tried = True
                new_nodes = nodes[:-1] + [_Node(g2, cur.left_port, cur.right_port, cur.bond_to_prev)]
                _rec(idx + 1, new_nodes, 0)

            # Branch B: if a CENTER follows and this is NOT an explicit H belonging to cur,
            # allow MONO to sit on the chain as a leading substituent? Wait: in linear condensed formulas
            # like MeO2CCH2CH2CO2Me, Me is before O2C (handled by leading_monos). Inside a chain,
            # e.g., ClCH2CH2Cl -> first Cl is leading, second Cl is at end.
            # What about CH3CH(Me)OH -> (Me) attaches to CH!
            # What about PhCH2O(CH2)2OH -> no non-H mono before next center.
            # What about Ph-O-CH2-Ph -> Ph is leading, O is center, CH2 is center, Ph is at end.
            # What about PhCH2CO2Me -> Ph leading, CH2 center, CO2 center, Me at end.
            # Still, if cur is ALREADY saturated (e.g. cannot accept u) and there IS a next center,
            # no need to branch because cur has no bond left to reach the next center anyway!
            _ = (has_next_center, tried)
            return

        if u.kind == "CENTER":
            assert u.graph is not None
            # Special chemical branch: bare O immediately after unsaturated C / P / S without explicit bond
            # can be either a pendant `=O` (as in PhCOOH, PhCOCl, CH3COCH3, CH3CONMe2)
            # OR a chain bridge `-O-` (as in PhCH2OH, (CH3)3COH, HOCH2CH2OH, PhOMe, PhCHO).
            cur_sym = cur.graph.atoms[cur.right_port].sym
            if (
                pending_bond == 0
                and u.can_be_oxo_pendant
                and cur_sym in ("C", "P", "S")
                and idx + 1 < len(units)
            ):
                # Branch 1 (preferred for carbonyl C=O when more atoms follow): attach O as `=O` pendant on cur
                g_oxo = cur.graph.copy()
                oxo_u = _Unit("OXO", u.graph.copy(), u.left_port, u.right_port, 1)
                if _attach_unit_to_port(g_oxo, cur.right_port, oxo_u, bond_order=2):
                    # Ensure cur still has >= 1 valence left to connect to the remaining atoms
                    if any(r >= 1 for r in g_oxo.remaining_valences(cur.right_port)):
                        new_nodes = nodes[:-1] + [_Node(g_oxo, cur.left_port, cur.right_port, cur.bond_to_prev)]
                        _rec(idx + 1, new_nodes, 0)

            # Branch 2: standard chain continuation (u is the next backbone CENTER)
            next_node = _Node(u.graph.copy(), u.left_port, u.right_port, pending_bond)
            _rec(idx + 1, nodes + [next_node], 0)
            return

    _rec(first_center + 1, init_nodes, 0)
    return results


def _solve_chain_bond_orders(
    nodes: list[_Node],
    *,
    open_left: int = 0,
    open_right: int = 0,
) -> tuple[_Graph, int, int] | None:
    """Assign bond orders (1, 2, 3) between adjacent backbone _Nodes so every atom
    satisfies one of its allowed covalent valences, leaving exactly ``open_left``
    free valences on ``nodes[0].left_port`` and ``open_right`` on ``nodes[-1].right_port``.
    """
    m = len(nodes)
    if m == 0:
        return None

    # Precompute allowed remaining valences at left_port and right_port of each node
    def _port_needs(node: _Node, ext_left: int, ext_right: int) -> list[tuple[int, int]] | None:
        # Returns allowed (need_left_bond, need_right_bond) pairs? We check directly below.
        return None

    # Merge all node graphs into one combined graph, keeping port indices
    comb = _Graph()
    lports: list[int] = []
    rports: list[int] = []
    for nd in nodes:
        mp = comb.merge(nd.graph)
        lports.append(mp[nd.left_port])
        rports.append(mp[nd.right_port])

    # Quick check: every non-port atom must already satisfy its allowed valence
    port_set = set(lports) | set(rports)
    for idx, atom in enumerate(comb.atoms):
        if idx not in port_set:
            if comb.bond_order_sum(idx) not in atom.allowed_val:
                return None

    if m == 1:
        lp, rp = lports[0], rports[0]
        if lp == rp:
            rem = comb.remaining_valences(lp)
            if (open_left + open_right) in rem:
                return comb, lp, rp
            return None
        if open_left in comb.remaining_valences(lp) and open_right in comb.remaining_valences(rp):
            return comb, lp, rp
        return None

    # Assign bond orders o_0, o_1, ..., o_{m-2} between rports[k] and lports[k+1]
    orders = [0] * (m - 1)

    def _node_valid_with(k: int, b_left: int, b_right: int) -> bool:
        lp, rp = lports[k], rports[k]
        if lp == rp:
            return (b_left + b_right) in comb.remaining_valences(lp)
        return (b_left in comb.remaining_valences(lp)) and (b_right in comb.remaining_valences(rp))

    def _backtrack(k: int, prev_order: int) -> bool:
        if k == m - 1:
            return _node_valid_with(k, prev_order, open_right)

        explicit = nodes[k + 1].bond_to_prev
        cand_orders = (explicit,) if explicit in (1, 2, 3) else (1, 2, 3)
        for o in cand_orders:
            b_left = open_left if k == 0 else prev_order
            if not _node_valid_with(k, b_left, o):
                continue
            orders[k] = o
            if _backtrack(k + 1, o):
                return True
        return False

    if not _backtrack(0, open_left):
        return None

    for k, o in enumerate(orders):
        comb.add_bond(rports[k], lports[k + 1], o)
    return comb, lports[0], rports[-1]


def _solve_open_fragment(
    units: list[_Unit],
    *,
    target_open_left: int,
    target_open_right: int,
) -> tuple[_Graph, int, int] | None:
    chains = _build_candidate_chains(units)
    for nodes in chains:
        solved = _solve_chain_bond_orders(nodes, open_left=target_open_left, open_right=target_open_right)
        if solved is not None:
            return solved
    return None


def _solve_monovalent_group(units: list[_Unit]) -> tuple[_Graph, int] | None:
    """Resolve a parenthesized monovalent group (like OH, OMe, MeO, CH3, i-Pr, CO2Et)."""
    # Try open valence on left port first (e.g. (OH), (OMe), (CO2Et), (CH3))
    res = _solve_open_fragment(units, target_open_left=1, target_open_right=0)
    if res is not None:
        return res[0], res[1]
    # Try open valence on right port (reversed spelling like (MeO), (HO), (EtO2C))
    res = _solve_open_fragment(units, target_open_left=0, target_open_right=1)
    if res is not None:
        return res[0], res[2]
    return None


def _solve_divalent_group(units: list[_Unit]) -> tuple[_Graph, int, int] | None:
    """Resolve a parenthesized divalent chain repeat (like (CH2), (CF2), (CH2CH2O))."""
    return _solve_open_fragment(units, target_open_left=1, target_open_right=1)


# ------------------------------------------------------------------ Disubstituted Aryl (o-/m-/p- C6H4)


def _parse_disubstituted_aryl(expr: str) -> Chem.Mol | None:
    m = _ARYL_SPLIT_RE.match(expr)
    if not m:
        return None
    prefix, left_str, right_str = m.group(1), m.group(2), m.group(3)
    if not left_str or not right_str:
        return None
    left_toks = _tokenize_slice(left_str)
    right_toks = _tokenize_slice(right_str)
    if not left_toks or not right_toks:
        return None
    left_units = _tokens_to_units(left_toks)
    right_units = _tokens_to_units(right_toks)
    if not left_units or not right_units:
        return None

    # Left substituent attaches on its RIGHT port (fallback left port); right attaches on its LEFT port
    l_res = _solve_open_fragment(left_units, target_open_left=0, target_open_right=1)
    if l_res is not None:
        lg, lp = l_res[0], l_res[2]
    else:
        l_res2 = _solve_open_fragment(left_units, target_open_left=1, target_open_right=0)
        if l_res2 is None:
            return None
        lg, lp = l_res2[0], l_res2[1]

    r_res = _solve_open_fragment(right_units, target_open_left=1, target_open_right=0)
    if r_res is not None:
        rg, rp = r_res[0], r_res[1]
    else:
        r_res2 = _solve_open_fragment(right_units, target_open_left=0, target_open_right=1)
        if r_res2 is None:
            return None
        rg, rp = r_res2[0], r_res2[2]

    # Build benzene ring with 1,2 / 1,3 / 1,4 attachment points
    pos_idx = {"o-": 1, "2-": 1, "m-": 2, "3-": 2, "p-": 3, "4-": 3}[prefix]
    g = _Graph()
    ring_c = [g.add_atom("C", allowed_val=(4,), fixed_val=True) for _ in range(6)]
    for k in range(6):
        g.add_bond(ring_c[k], ring_c[(k + 1) % 6], 2 if k % 2 == 0 else 1)
    for k in range(6):
        if k not in (0, pos_idx):
            h_idx = g.add_atom("H", allowed_val=(1,), fixed_val=True)
            g.add_bond(ring_c[k], h_idx, 1)

    l_map = g.merge(lg)
    r_map = g.merge(rg)
    g.add_bond(ring_c[0], l_map[lp], 1)
    g.add_bond(ring_c[pos_idx], r_map[rp], 1)
    return g.to_rdmol()


# ------------------------------------------------------------------ Public Entrypoint


def parse_condensed_formula(expr: str) -> str | None:
    """Parse a condensed structural formula into canonical RDKit-sanitized SMILES.

    Returns ``None`` on prose, trivial/IUPAC names, CJK text, Markush wildcards,
    single bare radicals/elements, or invalid valence formulas.
    """
    if not isinstance(expr, str):
        return None
    raw = expr.strip().translate(_UNICODE_TRANS)
    if not raw or len(raw) > 120:
        return None
    if _REJECT_RE.search(raw):
        return None
    if _MARKUSH_WORD_RE.search(raw):
        return None
    # Reject all-lowercase strings (English trivial names like "aspirin", "phenol", "water")
    if raw.islower():
        return None

    # Disubstituted phenylene shortcut (o-/m-/p-/2-/3-/4-...C6H4...)
    if "C6H4" in raw:
        mol_aryl = _parse_disubstituted_aryl(raw)
        if mol_aryl is None:
            return None
        mol_clean = Chem.RemoveHs(mol_aryl)
        if mol_clean is None or mol_clean.GetNumHeavyAtoms() < 1:
            return None
        smi = Chem.MolToSmiles(mol_clean, isomericSmiles=True)
        return smi if Chem.MolFromSmiles(smi) is not None else None

    tokens = _tokenize_slice(raw)
    if not tokens:
        return None
    units = _tokens_to_units(tokens)
    if not units:
        return None

    chains = _build_candidate_chains(units)
    for nodes in chains:
        solved = _solve_chain_bond_orders(nodes, open_left=0, open_right=0)
        if solved is None:
            continue
        graph, _, _ = solved
        # Require at least 2 atoms in the explicit graph (rejects single bare symbols)
        if len(graph.atoms) < 2:
            continue
        rdmol = graph.to_rdmol()
        if rdmol is None:
            continue
        mol_clean = Chem.RemoveHs(rdmol)
        if mol_clean is None:
            continue
        # Reject pure H2 if needed? Actually H2 has 0 heavy atoms; keep H2 valid only if explicit "H2"
        if mol_clean.GetNumHeavyAtoms() == 0 and raw not in ("H2", "D2", "HD"):
            continue
        smi = Chem.MolToSmiles(mol_clean, isomericSmiles=True)
        # Final roundtrip sanity check with full RDKit sanitization
        verified = Chem.MolFromSmiles(smi)
        if verified is None:
            continue
        if any(a.GetAtomicNum() <= 0 for a in verified.GetAtoms()):
            continue
        return Chem.MolToSmiles(verified, isomericSmiles=True)
    return None
