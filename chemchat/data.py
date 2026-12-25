"""内置化合物与化学缩写本地词典：
1. 22 种天然氨基酸（含名称、中文名、缩写、兜底 SMILES、期望 CIP 构型）；
2. 常用芳烃、杂环、溶剂与反应试剂兜底库；
3. 常见有机配体、保护基、催化剂、碱/缩合/氧化还原试剂与溶剂本地词典（ISSUE-010）。
"""
from __future__ import annotations

import re

# (PubChem 查询名, 显示名, 三字母, 单字母, 兜底 SMILES, 期望 CIP 标签(排序后拼接))
_AA = [
    ("L-alanine",        "L-Alanine",        "Ala", "A", "C[C@@H](C(=O)O)N", "S"),
    ("L-arginine",       "L-Arginine",       "Arg", "R", "C(C[C@@H](C(=O)O)N)CN=C(N)N", "S"),
    ("L-asparagine",     "L-Asparagine",     "Asn", "N", "C([C@@H](C(=O)O)N)C(=O)N", "S"),
    ("L-aspartic acid",  "L-Aspartic acid",  "Asp", "D", "C([C@@H](C(=O)O)N)C(=O)O", "S"),
    ("L-cysteine",       "L-Cysteine",       "Cys", "C", "C([C@@H](C(=O)O)N)S", "R"),
    ("L-glutamine",      "L-Glutamine",      "Gln", "Q", "C(CC(=O)N)[C@@H](C(=O)O)N", "S"),
    ("L-glutamic acid",  "L-Glutamic acid",  "Glu", "E", "C(CC(=O)O)[C@@H](C(=O)O)N", "S"),
    ("glycine",          "Glycine",          "Gly", "G", "C(C(=O)O)N", ""),
    ("L-histidine",      "L-Histidine",      "His", "H", "C1=C(NC=N1)C[C@@H](C(=O)O)N", "S"),
    ("L-isoleucine",     "L-Isoleucine",     "Ile", "I", "CC[C@H](C)[C@@H](C(=O)O)N", "SS"),
    ("L-leucine",        "L-Leucine",        "Leu", "L", "CC(C)C[C@@H](C(=O)O)N", "S"),
    ("L-lysine",         "L-Lysine",         "Lys", "K", "C(CCN)C[C@@H](C(=O)O)N", "S"),
    ("L-methionine",     "L-Methionine",     "Met", "M", "CSCC[C@@H](C(=O)O)N", "S"),
    ("L-phenylalanine",  "L-Phenylalanine",  "Phe", "F", "C1=CC=C(C=C1)C[C@@H](C(=O)O)N", "S"),
    ("L-proline",        "L-Proline",        "Pro", "P", "C1C[C@H](NC1)C(=O)O", "S"),
    ("L-serine",         "L-Serine",         "Ser", "S", "C([C@@H](C(=O)O)N)O", "S"),
    ("L-threonine",      "L-Threonine",      "Thr", "T", "C[C@H]([C@@H](C(=O)O)N)O", "RS"),
    ("L-tryptophan",     "L-Tryptophan",     "Trp", "W", "C1=CC=C2C(=C1)C(=CN2)C[C@@H](C(=O)O)N", "S"),
    ("L-tyrosine",       "L-Tyrosine",       "Tyr", "Y", "C1=CC(=CC=C1C[C@@H](C(=O)O)N)O", "S"),
    ("L-valine",         "L-Valine",         "Val", "V", "CC(C)[C@@H](C(=O)O)N", "S"),
]
_EXTRA = [
    ("L-selenocysteine", "L-Selenocysteine", "Sec", "U", "C([C@@H](C(=O)O)N)[SeH]", "R"),
    ("L-pyrrolysine",    "L-Pyrrolysine",    "Pyl", "O",
     "C[C@@H]1CC=N[C@H]1C(=O)NCCCC[C@@H](C(=O)O)N", "RRS"),
]


# 中文名（按三字母缩写）
ZH_NAMES = {
    "Gly": "甘氨酸", "Ala": "丙氨酸", "Val": "缬氨酸", "Leu": "亮氨酸", "Ile": "异亮氨酸", "Pro": "脯氨酸",
    "Phe": "苯丙氨酸", "Trp": "色氨酸", "Met": "甲硫氨酸", "Ser": "丝氨酸", "Thr": "苏氨酸", "Cys": "半胱氨酸",
    "Tyr": "酪氨酸", "Asn": "天冬酰胺", "Gln": "谷氨酰胺", "Asp": "天冬氨酸", "Glu": "谷氨酸", "Lys": "赖氨酸",
    "Arg": "精氨酸", "His": "组氨酸", "Sec": "硒代半胱氨酸", "Pyl": "吡咯赖氨酸",
}

# 教科书里最常用的排列顺序（视频里也是这个顺序）：
# 甘 丙 缬 亮 异亮 脯 / 苯丙 色 甲硫 丝 苏 半胱 / 酪 天冬酰胺 谷氨酰胺 天冬 谷 赖 精 组；硒代半胱、吡咯赖排在最后
TEXTBOOK_ORDER = ["G", "A", "V", "L", "I", "P", "F", "W", "M", "S", "T", "C",
                  "Y", "N", "Q", "D", "E", "K", "R", "H", "U", "O"]


def _mk(rows):
    out = [dict(query=q, display=d, abbr3=a3, abbr1=a1, smiles=s, cip=c, zh=ZH_NAMES[a3])
           for q, d, a3, a1, s, c in rows]
    rank = {k: i for i, k in enumerate(TEXTBOOK_ORDER)}
    return sorted(out, key=lambda e: rank[e["abbr1"]])


PRESETS = {
    "standard_20": _mk(_AA),
    "proteinogenic_22": _mk(_AA + _EXTRA),
}

_KEY_TRANS = str.maketrans({
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "·": ".", "•": ".", "∙": ".",
    "–": "-", "—": "-", "−": "-",
    "′": "'", "’": "'", "‘": "'",
})
_SPACE_RE = re.compile(r"\s+")


def _normalize_key(name: str) -> str:
    """归一化化学名称/缩写键：清理 Unicode 下标/中点/短横/引号并折叠空白与大小写。"""
    s = (name or "").strip().translate(_KEY_TRANS)
    s = _SPACE_RE.sub(" ", s)
    return s.lower()


# 名称 → 内置条目（用于自由输入名称时的兜底 / 校验）
_BY_NAME: dict[str, dict] = {}
for _e in PRESETS["proteinogenic_22"]:
    base = _e["query"].lower().removeprefix("l-")
    for k in {_e["query"].lower(), base, _e["display"].lower(), _e["abbr3"].lower(), _e["zh"]}:
        _BY_NAME[_normalize_key(k)] = _e


# 常用芳烃、杂环、溶剂与反应试剂兜底库
_COMMON_COMPOUNDS = [
    ("fluorene", "Fluorene", "芴", "C1C2=CC=CC=C2C3=CC=CC=C31"),
    ("anthracene", "Anthracene", "蒽", "C1=CC=C2C=C3C=CC=CC3=CC2=C1"),
    ("phenanthrene", "Phenanthrene", "菲", "C1=CC=C2C(=C1)C=CC3=CC=CC=C32"),
    ("pyrene", "Pyrene", "芘", "C1=CC2=C3C(=C1)C=CC4=CC=CC(=C43)C=C2"),
    ("naphthalene", "Naphthalene", "萘", "C1=CC=C2C=CC=CC2=C1"),
    ("quinoline", "Quinoline", "喹啉", "C1=CC=C2C(=C1)C=CC=N2"),
    ("isoquinoline", "Isoquinoline", "异喹啉", "C1=CC=C2C=NC=CC2=C1"),
    ("indole", "Indole", "吲哚", "C1=CC=C2C(=C1)C=CN2"),
    ("ellipticine", "Ellipticine", "椭圆玫瑰树碱", "CC1=C2C(=NC=C1C)C3=C(C2)C4=CC=CC=C4N3"),
    ("psoralen", "Psoralen", "补骨脂素", "C1=CC(=O)OC2=C1C=CC3=C2C=CO3"),
    ("ethyl acetate", "Ethyl acetate", "乙酸乙酯", "CCOC(=O)C"),
    ("sodium hydroxide", "Sodium hydroxide", "氢氧化钠", "[OH-].[Na+]"),
    ("sodium acetate", "Sodium acetate", "乙酸钠", "CC(=O)[O-].[Na+]"),
    ("ethanol", "Ethanol", "乙醇", "CCO"),
    ("benzaldehyde", "Benzaldehyde", "苯甲醛", "C1=CC=C(C=C1)C=O"),
    ("acetone", "Acetone", "丙酮", "CC(=O)C"),
    ("chalcone", "Chalcone", "查尔酮", "O=C(/C=C/c1ccccc1)c1ccccc1"),
    ("dihydrochalcone", "Dihydrochalcone", "二氢查尔酮", "O=C(CCc1ccccc1)c1ccccc1"),
    ("acetophenone", "Acetophenone", "苯乙酮", "CC(=O)c1ccccc1"),
    ("acetic acid", "Acetic acid", "乙酸", "CC(=O)O"),
    ("water", "Water", "水", "O"),
    ("benzene", "Benzene", "苯", "c1ccccc1"),
    ("toluene", "Toluene", "甲苯", "Cc1ccccc1"),
    ("acetyl chloride", "Acetyl chloride", "乙酰氯", "CC(=O)Cl"),
    ("phenol", "Phenol", "苯酚", "Oc1ccccc1"),
    ("aniline", "Aniline", "苯胺", "Nc1ccccc1"),
    ("benzoic acid", "Benzoic acid", "苯甲酸", "O=C(O)c1ccccc1"),
    ("biphenyl", "Biphenyl", "联苯", "c1ccc(-c2ccccc2)cc1"),
    ("styrene", "Styrene", "苯乙烯", "C=Cc1ccccc1"),
    ("bromobenzene", "Bromobenzene", "溴苯", "Brc1ccccc1"),
    ("iodobenzene", "Iodobenzene", "碘苯", "Ic1ccccc1"),
    ("fluorobenzene", "Fluorobenzene", "氟苯", "Fc1ccccc1"),
    ("nitrobenzene", "Nitrobenzene", "硝基苯", "O=[N+]([O-])c1ccccc1"),
    ("benzyl alcohol", "Benzyl alcohol", "苯甲醇", "OCc1ccccc1"),
    ("4-nitrophenol", "4-Nitrophenol", "对硝基苯酚", "O=[N+]([O-])c1ccc(O)cc1"),
    ("4-aminophenol", "4-Aminophenol", "对氨基苯酚", "Nc1ccc(O)cc1"),
    ("acetaminophen", "Acetaminophen", "对乙酰氨基酚", "CC(=O)Nc1ccc(O)cc1"),
    ("benzoyl chloride", "Benzoyl chloride", "苯甲酰氯", "O=C(Cl)c1ccccc1"),
    ("anisole", "Anisole", "苯甲醚", "COc1ccccc1"),
    ("cyclohexanone", "Cyclohexanone", "环己酮", "O=C1CCCCC1"),
    ("cyclohexene", "Cyclohexene", "环己烯", "C1=CCCCC1"),
    ("salicylic acid", "Salicylic acid", "水杨酸", "O=C(O)c1ccccc1O"),
    ("aspirin", "Aspirin", "阿司匹林", "CC(=O)Oc1ccccc1C(=O)O"),
    ("caffeine", "Caffeine", "咖啡因", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("ibuprofen", "Ibuprofen", "布洛芬", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
]

for _q, _d, _zh, _s in _COMMON_COMPOUNDS:
    _entry = dict(query=_q, display=_d, abbr3="", abbr1="", smiles=_s, cip="", zh=_zh)
    for _alias in {_q, _d, _zh}:
        _BY_NAME[_normalize_key(_alias)] = _entry


def _d(
    query: str,
    display: str,
    smiles: str,
    category: str,
    aliases: tuple[str, ...],
    zh: str = "",
    *,
    group_smiles: str = "",
    prefer_local: bool = True,
) -> dict:
    entry = {
        "query": query,
        "display": display,
        "smiles": smiles,
        "category": category,
        "aliases": list(aliases),
        "zh": zh,
        "abbr3": "",
        "abbr1": "",
        "cip": "",
        "prefer_local": prefer_local,
    }
    if group_smiles:
        entry["group_smiles"] = group_smiles
    return entry


# 有机化学常用配体、保护基、催化剂、试剂与溶剂本地词典
LOCAL_DICTIONARY: list[dict] = [
    # ---- 配体 (ligand) ----
    _d("PPh3", "PPh3", "c1ccc(P(c2ccccc2)c2ccccc2)cc1", "ligand",
       ("PPh3", "Ph3P", "TPP", "triphenylphosphine"), "三苯基膦"),
    _d("PCy3", "PCy3", "P(C1CCCCC1)(C1CCCCC1)C1CCCCC1", "ligand",
       ("PCy3", "Cy3P", "tricyclohexylphosphine"), "三环己基膦"),
    _d("P(t-Bu)3", "P(t-Bu)3", "CC(C)(C)P(C(C)(C)C)C(C)(C)C", "ligand",
       ("P(t-Bu)3", "PtBu3", "P(tBu)3", "tri-tert-butylphosphine"), "三叔丁基膦"),
    _d("P(o-tol)3", "P(o-tol)3", "Cc1ccccc1P(c1ccccc1C)c1ccccc1C", "ligand",
       ("P(o-tol)3", "P(o-Tol)3", "P(o-tolyl)3", "tri(o-tolyl)phosphine"), "三(邻甲苯基)膦"),
    _d("PMe3", "PMe3", "CP(C)C", "ligand", ("PMe3", "Me3P", "trimethylphosphine"), "三甲基膦"),
    _d("PEt3", "PEt3", "CCP(CC)CC", "ligand", ("PEt3", "Et3P", "triethylphosphine"), "三乙基膦"),
    _d("PBu3", "PBu3", "CCCCP(CCCC)CCCC", "ligand", ("PBu3", "Bu3P", "n-Bu3P", "tributylphosphine"), "三丁基膦"),
    _d("P(OPh)3", "P(OPh)3", "c1ccc(OP(Oc2ccccc2)Oc2ccccc2)cc1", "ligand",
       ("P(OPh)3", "triphenyl phosphite"), "亚磷酸三苯酯"),
    _d("P(OMe)3", "P(OMe)3", "COP(OC)OC", "ligand", ("P(OMe)3", "trimethyl phosphite"), "亚磷酸三甲酯"),
    _d("P(OEt)3", "P(OEt)3", "CCOP(OCC)OCC", "ligand", ("P(OEt)3", "triethyl phosphite"), "亚磷酸三乙酯"),
    _d("dppf", "dppf", "[Fe+2].c1ccc(P(c2ccccc2)[c-]2cccc2)cc1.c1ccc(P(c2ccccc2)[c-]2cccc2)cc1", "ligand",
       ("dppf", "1,1'-bis(diphenylphosphino)ferrocene"), "1,1'-双(二苯基膦)二茂铁"),
    _d("dppm", "dppm", "c1ccc(P(CP(c2ccccc2)c2ccccc2)c2ccccc2)cc1", "ligand",
       ("dppm", "bis(diphenylphosphino)methane"), "双(二苯基膦)甲烷"),
    _d("dppe", "dppe", "c1ccc(P(CCP(c2ccccc2)c2ccccc2)c2ccccc2)cc1", "ligand",
       ("dppe", "1,2-bis(diphenylphosphino)ethane"), "1,2-双(二苯基膦)乙烷"),
    _d("dppp", "dppp", "c1ccc(P(CCCP(c2ccccc2)c2ccccc2)c2ccccc2)cc1", "ligand",
       ("dppp", "1,3-bis(diphenylphosphino)propane"), "1,3-双(二苯基膦)丙烷"),
    _d("dppb", "dppb", "c1ccc(P(CCCCP(c2ccccc2)c2ccccc2)c2ccccc2)cc1", "ligand",
       ("dppb", "1,4-bis(diphenylphosphino)butane"), "1,4-双(二苯基膦)丁烷"),
    _d("XPhos", "XPhos", "CC(C)c1cc(C(C)C)c(-c2ccccc2P(C2CCCCC2)C2CCCCC2)c(C(C)C)c1", "ligand",
       ("XPhos", "X-Phos"), "XPhos"),
    _d("SPhos", "SPhos", "COc1cccc(OC)c1-c1ccccc1P(C1CCCCC1)C1CCCCC1", "ligand",
       ("SPhos", "S-Phos"), "SPhos"),
    _d("RuPhos", "RuPhos", "CC(C)Oc1cccc(OC(C)C)c1-c1ccccc1P(C1CCCCC1)C1CCCCC1", "ligand",
       ("RuPhos", "Ru-Phos"), "RuPhos"),
    _d("BrettPhos", "BrettPhos", "COc1ccc(OC)c(P(C2CCCCC2)C2CCCCC2)c1-c1c(C(C)C)cc(C(C)C)cc1C(C)C", "ligand",
       ("BrettPhos",), "BrettPhos"),
    _d("JohnPhos", "JohnPhos", "CC(C)(C)P(c1ccccc1-c1ccccc1)C(C)(C)C", "ligand",
       ("JohnPhos",), "JohnPhos"),
    _d("DavePhos", "DavePhos", "CN(C)c1ccccc1-c1ccccc1P(C1CCCCC1)C1CCCCC1", "ligand",
       ("DavePhos",), "DavePhos"),
    _d("MePhos", "MePhos", "Cc1ccccc1-c1ccccc1P(C1CCCCC1)C1CCCCC1", "ligand",
       ("MePhos",), "MePhos"),
    _d("CPhos", "CPhos", "CN(C)c1cccc(N(C)C)c1-c1ccccc1P(C1CCCCC1)C1CCCCC1", "ligand",
       ("CPhos",), "CPhos"),
    _d("tBuXPhos", "tBuXPhos", "CC(C)c1cc(C(C)C)c(-c2ccccc2P(C(C)(C)C)C(C)(C)C)c(C(C)C)c1", "ligand",
       ("tBuXPhos", "t-BuXPhos", "tBu-XPhos"), "tBuXPhos"),
    _d("Xantphos", "Xantphos", "CC1(C)c2cccc(P(c3ccccc3)c3ccccc3)c2Oc2c(P(c3ccccc3)c3ccccc3)cccc21", "ligand",
       ("Xantphos", "XantPhos"), "Xantphos"),
    _d("DPEphos", "DPEphos", "c1ccc(P(c2ccccc2)c2ccccc2Oc2ccccc2P(c2ccccc2)c2ccccc2)cc1", "ligand",
       ("DPEphos", "DPEPhos"), "DPEphos"),
    _d("BINAP", "BINAP", "c1ccc(P(c2ccccc2)c2ccc3ccccc3c2-c2c(P(c3ccccc3)c3ccccc3)ccc3ccccc23)cc1", "ligand",
       ("BINAP", "(±)-BINAP", "rac-BINAP"), "BINAP"),
    _d("(R)-BINAP", "(R)-BINAP", "c1ccc(P(c2ccccc2)c2ccc3ccccc3c2-c2c(P(c3ccccc3)c3ccccc3)ccc3ccccc23)cc1", "ligand",
       ("(R)-BINAP", "R-BINAP", "(R)-(+)-BINAP"), "(R)-BINAP"),
    _d("(S)-BINAP", "(S)-BINAP", "c1ccc(P(c2ccccc2)c2ccc3ccccc3c2-c2c(P(c3ccccc3)c3ccccc3)ccc3ccccc23)cc1", "ligand",
       ("(S)-BINAP", "S-BINAP", "(S)-(-)-BINAP"), "(S)-BINAP"),
    _d("bpy", "bpy", "c1ccc(-c2ccccn2)nc1", "ligand",
       ("bpy", "2,2'-bipyridine", "bipy"), "2,2'-联吡啶"),
    _d("dtbbpy", "dtbbpy", "CC(C)(C)c1ccnc(-c2cc(C(C)(C)C)ccn2)c1", "ligand",
       ("dtbbpy", "4,4'-di-tert-butyl-2,2'-bipyridine"), "4,4'-二叔丁基-2,2'-联吡啶"),
    _d("phen", "phen", "c1cnc2c(c1)ccc1cccnc12", "ligand",
       ("phen", "1,10-phenanthroline"), "1,10-菲啰啉"),
    _d("TMEDA", "TMEDA", "CN(C)CCN(C)C", "ligand",
       ("TMEDA", "N,N,N',N'-tetramethylethylenediamine"), "四甲基乙二胺"),
    _d("COD", "COD", "C1=C\\CC/C=C\\CC/1", "ligand",
       ("COD", "1,5-cyclooctadiene"), "1,5-环辛二烯"),
    _d("dba", "dba", "O=C(/C=C/c1ccccc1)/C=C/c1ccccc1", "ligand",
       ("dba", "dibenzylideneacetone"), "二亚苄基丙酮"),
    _d("acac", "acac", "CC(=O)CC(=O)C", "ligand",
       ("acac", "acetylacetone"), "乙酰丙酮"),
    _d("IMes", "IMes", "Cc1cc(C)c(-n2cc[n+]([c-]2)c2c(C)cc(C)cc2C)c(C)c1", "ligand",
       ("IMes",), "IMes"),
    _d("IPr", "IPr", "CC(C)c1cccc(C(C)C)c1-n1cc[n+]([c-]1)c1c(C(C)C)cccc1C(C)C", "ligand",
       ("IPr",), "IPr"),

    # ---- 保护基/官能团缩写 (protecting_group) ----
    _d("OTf", "OTf", "[O-]S(=O)(=O)C(F)(F)F", "protecting_group",
       ("OTf", "triflate", "trifluoromethanesulfonate"), "三氟甲磺酸酯基",
       group_smiles="[*:1]OS(=O)(=O)C(F)(F)F"),
    _d("Bpin", "Bpin", "B1OC(C)(C)C(C)(C)O1", "protecting_group",
       ("Bpin", "pinacolboryl"), "频哪醇硼酯基",
       group_smiles="[*:1]B1OC(C)(C)C(C)(C)O1"),
    _d("Boc", "Boc", "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C", "protecting_group",
       ("Boc", "t-Boc", "tert-butyloxycarbonyl"), "叔丁氧羰基",
       group_smiles="[*:1]C(=O)OC(C)(C)C"),
    _d("Fmoc", "Fmoc", "O=C(Cl)OCC1c2ccccc2-c2ccccc21", "protecting_group",
       ("Fmoc", "9-fluorenylmethoxycarbonyl"), "芴甲氧羰基",
       group_smiles="[*:1]C(=O)OCC1c2ccccc2-c2ccccc21"),
    _d("Cbz", "Cbz", "O=C(Cl)OCc1ccccc1", "protecting_group",
       ("Cbz", "CBz", "benzyloxycarbonyl"), "苄氧羰基",
       group_smiles="[*:1]C(=O)OCc1ccccc1"),
    _d("TBS", "TBS", "CC(C)(C)[Si](C)(C)Cl", "protecting_group",
       ("TBS", "TBDMS", "tert-butyldimethylsilyl"), "叔丁基二甲基硅基",
       group_smiles="[*:1][Si](C)(C)C(C)(C)C"),
    _d("PMB", "PMB", "COc1ccc(CCl)cc1", "protecting_group",
       ("PMB", "MPM", "p-methoxybenzyl", "4-methoxybenzyl"), "对甲氧基苄基",
       group_smiles="[*:1]Cc1ccc(OC)cc1"),
    _d("TMS", "TMS", "C[Si](C)(C)Cl", "protecting_group",
       ("TMS", "trimethylsilyl"), "三甲基硅基",
       group_smiles="[*:1][Si](C)(C)C"),
    _d("TIPS", "TIPS", "CC(C)[Si](Cl)(C(C)C)C(C)C", "protecting_group",
       ("TIPS", "triisopropylsilyl"), "三异丙基硅基",
       group_smiles="[*:1][Si](C(C)C)(C(C)C)C(C)C"),
    _d("TBDPS", "TBDPS", "CC(C)(C)[Si](Cl)(c1ccccc1)c1ccccc1", "protecting_group",
       ("TBDPS", "tert-butyldiphenylsilyl"), "叔丁基二苯基硅基",
       group_smiles="[*:1][Si](c1ccccc1)(c1ccccc1)C(C)(C)C"),
    _d("MOM", "MOM", "COCCl", "protecting_group",
       ("MOM", "methoxymethyl"), "甲氧基甲基",
       group_smiles="[*:1]COC"),
    _d("Ts", "Ts", "Cc1ccc(S(=O)(=O)Cl)cc1", "protecting_group",
       ("Ts", "Tosyl", "tosyl"), "对甲苯磺酰基",
       group_smiles="[*:1]S(=O)(=O)c1ccc(C)cc1"),
    _d("Ms", "Ms", "CS(=O)(=O)Cl", "protecting_group",
       ("Ms", "Mesyl", "mesyl"), "甲磺酰基",
       group_smiles="[*:1]S(=O)(=O)C"),
    _d("Tf", "Tf", "O=S(=O)(OS(=O)(=O)C(F)(F)F)C(F)(F)F", "protecting_group",
       ("Tf", "Triflyl", "triflyl"), "三氟甲磺酰基",
       group_smiles="[*:1]S(=O)(=O)C(F)(F)F"),

    # ---- 催化剂 (catalyst) ----
    _d("Pd(PPh3)4", "Pd(PPh3)4",
       "[Pd].c1ccc(P(c2ccccc2)c2ccccc2)cc1.c1ccc(P(c2ccccc2)c2ccccc2)cc1.c1ccc(P(c2ccccc2)c2ccccc2)cc1.c1ccc(P(c2ccccc2)c2ccccc2)cc1",
       "catalyst", ("Pd(PPh3)4", "Pd(Ph3P)4", "tetrakis(triphenylphosphine)palladium(0)"), "四(三苯基膦)钯"),
    _d("Pd(OAc)2", "Pd(OAc)2", "CC(=O)[O-].CC(=O)[O-].[Pd+2]", "catalyst",
       ("Pd(OAc)2", "palladium(II) acetate", "palladium acetate"), "醋酸钯"),
    _d("PdCl2", "PdCl2", "Cl[Pd]Cl", "catalyst",
       ("PdCl2", "palladium(II) chloride", "palladium chloride"), "氯化钯"),
    _d("PdCl2(PPh3)2", "PdCl2(PPh3)2",
       "Cl[Pd](Cl)(P(c1ccccc1)(c1ccccc1)c1ccccc1)P(c1ccccc1)(c1ccccc1)c1ccccc1", "catalyst",
       ("PdCl2(PPh3)2", "Pd(PPh3)2Cl2"), "二(三苯基膦)二氯化钯"),
    _d("Pd(dppf)Cl2", "Pd(dppf)Cl2",
       "Cl[Pd]Cl.[Fe+2].c1ccc(P(c2ccccc2)[c-]2cccc2)cc1.c1ccc(P(c2ccccc2)[c-]2cccc2)cc1", "catalyst",
       ("Pd(dppf)Cl2", "PdCl2(dppf)"), "[1,1'-双(二苯基膦)二茂铁]二氯化钯"),
    _d("Pd2(dba)3", "Pd2(dba)3",
       "[Pd].[Pd].O=C(/C=C/c1ccccc1)/C=C/c1ccccc1.O=C(/C=C/c1ccccc1)/C=C/c1ccccc1.O=C(/C=C/c1ccccc1)/C=C/c1ccccc1",
       "catalyst", ("Pd2(dba)3", "tris(dibenzylideneacetone)dipalladium(0)"), "三(二亚苄基丙酮)二钯"),
    _d("Pd(dba)2", "Pd(dba)2",
       "[Pd].O=C(/C=C/c1ccccc1)/C=C/c1ccccc1.O=C(/C=C/c1ccccc1)/C=C/c1ccccc1", "catalyst",
       ("Pd(dba)2", "bis(dibenzylideneacetone)palladium(0)"), "双(二亚苄基丙酮)钯"),
    _d("Pd(TFA)2", "Pd(TFA)2", "[Pd+2].O=C([O-])C(F)(F)F.O=C([O-])C(F)(F)F", "catalyst",
       ("Pd(TFA)2", "Pd(O2CCF3)2", "palladium(II) trifluoroacetate"), "三氟乙酸钯"),
    _d("Pd(MeCN)2Cl2", "Pd(MeCN)2Cl2", "CC#N.CC#N.Cl[Pd]Cl", "catalyst",
       ("Pd(MeCN)2Cl2", "PdCl2(MeCN)2", "Pd(CH3CN)2Cl2"), "二(乙腈)二氯化钯"),
    _d("CuI", "CuI", "[Cu]I", "catalyst", ("CuI", "copper(I) iodide", "cuprous iodide"), "碘化亚铜"),
    _d("CuBr", "CuBr", "[Cu]Br", "catalyst", ("CuBr", "copper(I) bromide"), "溴化亚铜"),
    _d("CuCl", "CuCl", "[Cu]Cl", "catalyst", ("CuCl", "copper(I) chloride"), "氯化亚铜"),
    _d("Cu(OAc)2", "Cu(OAc)2", "CC(=O)[O-].CC(=O)[O-].[Cu+2]", "catalyst",
       ("Cu(OAc)2", "copper(II) acetate"), "醋酸铜"),
    _d("Cu(OTf)2", "Cu(OTf)2", "[Cu+2].[O-]S(=O)(=O)C(F)(F)F.[O-]S(=O)(=O)C(F)(F)F", "catalyst",
       ("Cu(OTf)2", "copper(II) triflate"), "三氟甲磺酸铜"),
    _d("NiCl2", "NiCl2", "Cl[Ni]Cl", "catalyst", ("NiCl2", "nickel(II) chloride"), "氯化镍"),
    _d("NiBr2", "NiBr2", "Br[Ni]Br", "catalyst", ("NiBr2", "nickel(II) bromide"), "溴化镍"),
    _d("Ni(COD)2", "Ni(COD)2", "[Ni].C1=C\\CC/C=C\\CC/1.C1=C\\CC/C=C\\CC/1", "catalyst",
       ("Ni(COD)2", "Ni(cod)2", "bis(1,5-cyclooctadiene)nickel(0)"), "双(1,5-环辛二烯)镍"),
    _d("RhCl(PPh3)3", "RhCl(PPh3)3",
       "Cl[Rh](P(c1ccccc1)(c1ccccc1)c1ccccc1)(P(c1ccccc1)(c1ccccc1)c1ccccc1)P(c1ccccc1)(c1ccccc1)c1ccccc1",
       "catalyst", ("RhCl(PPh3)3", "Wilkinson's catalyst", "Wilkinson catalyst"), "威尔金森催化剂"),
    _d("RuCl3", "RuCl3", "Cl[Ru](Cl)Cl", "catalyst", ("RuCl3", "ruthenium(III) chloride"), "三氯化钌"),
    _d("Sc(OTf)3", "Sc(OTf)3",
       "[Sc+3].[O-]S(=O)(=O)C(F)(F)F.[O-]S(=O)(=O)C(F)(F)F.[O-]S(=O)(=O)C(F)(F)F", "catalyst",
       ("Sc(OTf)3", "scandium(III) triflate"), "三氟甲磺酸钪"),
    _d("AgOTf", "AgOTf", "[Ag+].[O-]S(=O)(=O)C(F)(F)F", "catalyst",
       ("AgOTf", "silver triflate"), "三氟甲磺酸银"),
    _d("AlCl3", "AlCl3", "Cl[Al](Cl)Cl", "catalyst", ("AlCl3", "aluminum chloride"), "三氯化铝"),
    _d("BF3.OEt2", "BF3·OEt2", "CCOCC.FB(F)F", "catalyst",
       ("BF3.OEt2", "BF3·OEt2", "BF3-OEt2", "BF3OEt2", "boron trifluoride diethyl etherate"), "三氟化硼乙醚"),
    _d("TiCl4", "TiCl4", "Cl[Ti](Cl)(Cl)Cl", "catalyst", ("TiCl4", "titanium tetrachloride"), "四氯化钛"),
    _d("FeCl3", "FeCl3", "Cl[Fe](Cl)Cl", "catalyst", ("FeCl3", "iron(III) chloride"), "三氯化铁"),
    _d("ZnCl2", "ZnCl2", "Cl[Zn]Cl", "catalyst", ("ZnCl2", "zinc chloride"), "氯化锌"),

    # ---- 常用试剂 / 碱 / 缩合剂 / 氧化还原 / 酸 (reagent) ----
    _d("DIPEA", "DIPEA", "CCN(C(C)C)C(C)C", "reagent",
       ("DIPEA", "DIEA", "i-Pr2NEt", "iPr2NEt", "Hunig's base", "Hünig's base", "N,N-diisopropylethylamine"),
       "N,N-二异丙基乙胺"),
    _d("DBU", "DBU", "C1CCC2=NCCCN2CC1", "reagent",
       ("DBU", "1,8-diazabicyclo[5.4.0]undec-7-ene"), "1,8-二氮杂双环[5.4.0]十一碳-7-烯"),
    _d("DBN", "DBN", "C1CN=C2CCCN2C1", "reagent",
       ("DBN", "1,5-diazabicyclo[4.3.0]non-5-ene"), "1,5-二氮杂双环[4.3.0]壬-5-烯"),
    _d("DABCO", "DABCO", "C1CN2CCN1CC2", "reagent",
       ("DABCO", "1,4-diazabicyclo[2.2.2]octane"), "三乙烯二胺"),
    _d("DMAP", "DMAP", "CN(C)c1ccncc1", "reagent",
       ("DMAP", "4-dimethylaminopyridine", "4-(dimethylamino)pyridine"), "4-二甲氨基吡啶"),
    _d("Et3N", "Et3N", "CCN(CC)CC", "reagent",
       ("Et3N", "NEt3", "TEA", "triethylamine"), "三乙胺"),
    _d("pyridine", "Pyridine", "c1ccncc1", "reagent", ("pyridine",), "吡啶"),
    _d("2,6-lutidine", "2,6-Lutidine", "Cc1cccc(C)n1", "reagent",
       ("2,6-lutidine", "lutidine"), "2,6-二甲基吡啶"),
    _d("imidazole", "Imidazole", "c1c[nH]cn1", "reagent", ("imidazole",), "咪唑"),
    _d("KOtBu", "KOtBu", "CC(C)(C)[O-].[K+]", "reagent",
       ("KOtBu", "t-BuOK", "tBuOK", "potassium tert-butoxide"), "叔丁醇钾"),
    _d("NaOtBu", "NaOtBu", "CC(C)(C)[O-].[Na+]", "reagent",
       ("NaOtBu", "t-BuONa", "tBuONa", "sodium tert-butoxide"), "叔丁醇钠"),
    _d("NaOMe", "NaOMe", "C[O-].[Na+]", "reagent", ("NaOMe", "MeONa", "sodium methoxide"), "甲醇钠"),
    _d("NaOEt", "NaOEt", "CC[O-].[Na+]", "reagent", ("NaOEt", "EtONa", "sodium ethoxide"), "乙醇钠"),
    _d("LDA", "LDA", "CC(C)[N-](C(C)C).[Li+]", "reagent",
       ("LDA", "lithium diisopropylamide"), "二异丙基氨基锂"),
    _d("LiHMDS", "LiHMDS", "C[Si](C)(C)[N-][Si](C)(C)C.[Li+]", "reagent",
       ("LiHMDS", "LHMDS", "lithium bis(trimethylsilyl)amide"), "六甲基二硅基氨基锂"),
    _d("NaHMDS", "NaHMDS", "C[Si](C)(C)[N-][Si](C)(C)C.[Na+]", "reagent",
       ("NaHMDS", "sodium bis(trimethylsilyl)amide"), "六甲基二硅基氨基钠"),
    _d("KHMDS", "KHMDS", "C[Si](C)(C)[N-][Si](C)(C)C.[K+]", "reagent",
       ("KHMDS", "potassium bis(trimethylsilyl)amide"), "六甲基二硅基氨基钾"),
    _d("n-BuLi", "n-BuLi", "CCCC[Li]", "reagent", ("n-BuLi", "nBuLi", "BuLi", "n-butyllithium"), "正丁基锂"),
    _d("s-BuLi", "s-BuLi", "CCC(C)[Li]", "reagent", ("s-BuLi", "sBuLi", "sec-BuLi", "sec-butyllithium"), "仲丁基锂"),
    _d("t-BuLi", "t-BuLi", "CC(C)(C)[Li]", "reagent", ("t-BuLi", "tBuLi", "tert-BuLi", "tert-butyllithium"), "叔丁基锂"),
    _d("MeLi", "MeLi", "C[Li]", "reagent", ("MeLi", "methyllithium"), "甲基锂"),
    _d("NaH", "NaH", "[H-].[Na+]", "reagent", ("NaH", "sodium hydride"), "氢化钠"),
    _d("KH", "KH", "[H-].[K+]", "reagent", ("KH", "potassium hydride"), "氢化钾"),
    _d("K2CO3", "K2CO3", "O=C([O-])[O-].[K+].[K+]", "reagent", ("K2CO3", "potassium carbonate"), "碳酸钾"),
    _d("Cs2CO3", "Cs2CO3", "O=C([O-])[O-].[Cs+].[Cs+]", "reagent", ("Cs2CO3", "cesium carbonate"), "碳酸铯"),
    _d("K3PO4", "K3PO4", "O=P([O-])([O-])[O-].[K+].[K+].[K+]", "reagent",
       ("K3PO4", "potassium phosphate", "tripotassium phosphate"), "磷酸钾"),
    _d("Na2CO3", "Na2CO3", "O=C([O-])[O-].[Na+].[Na+]", "reagent", ("Na2CO3", "sodium carbonate"), "碳酸钠"),
    _d("NaHCO3", "NaHCO3", "O=C([O-])O.[Na+]", "reagent", ("NaHCO3", "sodium bicarbonate"), "碳酸氢钠"),
    _d("KOH", "KOH", "[OH-].[K+]", "reagent", ("KOH", "potassium hydroxide"), "氢氧化钾"),
    _d("LiOH", "LiOH", "[OH-].[Li+]", "reagent", ("LiOH", "lithium hydroxide"), "氢氧化锂"),
    _d("NaOH", "Sodium hydroxide", "[OH-].[Na+]", "reagent", ("NaOH", "sodium hydroxide"), "氢氧化钠"),
    _d("HATU", "HATU", "CN(C)C(=[N+](C)C)On1nnc2cccnc21.F[P-](F)(F)(F)(F)F", "reagent", ("HATU",), "HATU"),
    _d("HBTU", "HBTU", "CN(C)C(=[N+](C)C)On1nnc2ccccc21.F[P-](F)(F)(F)(F)F", "reagent", ("HBTU",), "HBTU"),
    _d("PyBOP", "PyBOP", "F[P-](F)(F)(F)(F)F.c1ccc2c(c1)nnn2O[P+](N1CCCC1)(N1CCCC1)N1CCCC1", "reagent",
       ("PyBOP",), "PyBOP"),
    _d("EDC", "EDC", "CCN=C=NCCCN(C)C", "reagent", ("EDC", "EDCI", "EDAC"), "EDC"),
    _d("DCC", "DCC", "C1CCC(N=C=NC2CCCCC2)CC1", "reagent",
       ("DCC", "N,N'-dicyclohexylcarbodiimide"), "N,N'-二环己基碳二亚胺"),
    _d("DIC", "DIC", "CC(C)N=C=NC(C)C", "reagent",
       ("DIC", "N,N'-diisopropylcarbodiimide"), "N,N'-二异丙基碳二亚胺"),
    _d("CDI", "CDI", "O=C(n1ccnc1)n1ccnc1", "reagent", ("CDI", "1,1'-carbonyldiimidazole"), "N,N'-羰基二咪唑"),
    _d("HOBt", "HOBt", "On1nnc2ccccc21", "reagent", ("HOBt", "1-hydroxybenzotriazole"), "1-羟基苯并三唑"),
    _d("HOAt", "HOAt", "On1nnc2cccnc21", "reagent", ("HOAt", "1-hydroxy-7-azabenzotriazole"), "1-羟基-7-氮杂苯并三唑"),
    _d("Oxyma", "Oxyma", "CCOC(=O)/C(=N/O)C#N", "reagent", ("Oxyma", "OxymaPure"), "Oxyma"),
    _d("DPPA", "DPPA", "[N-]=[N+]=NP(=O)(Oc1ccccc1)Oc1ccccc1", "reagent",
       ("DPPA", "diphenylphosphoryl azide"), "叠氮磷酸二苯酯"),
    _d("DEAD", "DEAD", "CCOC(=O)/N=N/C(=O)OCC", "reagent",
       ("DEAD", "diethyl azodicarboxylate"), "偶氮二甲酸二乙酯"),
    _d("DIAD", "DIAD", "CC(C)OC(=O)/N=N/C(=O)OC(C)C", "reagent",
       ("DIAD", "diisopropyl azodicarboxylate"), "偶氮二甲酸二异丙酯"),
    _d("mCPBA", "mCPBA", "O=C(OO)c1cccc(Cl)c1", "reagent",
       ("mCPBA", "m-CPBA", "meta-chloroperoxybenzoic acid"), "间氯过氧苯甲酸"),
    _d("NBS", "NBS", "O=C1CCC(=O)N1Br", "reagent", ("NBS", "N-bromosuccinimide"), "N-溴代丁二酰亚胺"),
    _d("NCS", "NCS", "O=C1CCC(=O)N1Cl", "reagent", ("NCS", "N-chlorosuccinimide"), "N-氯代丁二酰亚胺"),
    _d("NIS", "NIS", "O=C1CCC(=O)N1I", "reagent", ("NIS", "N-iodosuccinimide"), "N-碘代丁二酰亚胺"),
    _d("DDQ", "DDQ", "N#CC1=C(C#N)C(=O)C(Cl)=C(Cl)C1=O", "reagent", ("DDQ",), "DDQ"),
    _d("IBX", "IBX", "O=C1O[I](=O)(O)c2ccccc21", "reagent", ("IBX", "2-iodoxybenzoic acid"), "2-碘酰基苯甲酸"),
    _d("DMP", "DMP", "CC(=O)O[I]1(OC(C)=O)(OC(C)=O)OC(=O)c2ccccc21", "reagent",
       ("DMP", "Dess-Martin periodinane"), "戴斯-马丁氧化剂"),
    _d("NMO", "NMO", "C[N+]1([O-])CCOCC1", "reagent", ("NMO", "N-methylmorpholine N-oxide"), "N-甲基吗啉氧化物"),
    _d("AIBN", "AIBN", "CC(C)(C#N)/N=N/C(C)(C)C#N", "reagent",
       ("AIBN", "azobisisobutyronitrile"), "偶氮二异丁腈"),
    _d("BHT", "BHT", "Cc1cc(C(C)(C)C)c(O)c(C(C)(C)C)c1", "reagent",
       ("BHT", "butylated hydroxytoluene"), "2,6-二叔丁基对甲酚"),
    _d("NaBH4", "NaBH4", "[BH4-].[Na+]", "reagent", ("NaBH4", "sodium borohydride"), "硼氢化钠"),
    _d("LiAlH4", "LiAlH4", "[AlH4-].[Li+]", "reagent",
       ("LiAlH4", "LAH", "lithium aluminum hydride"), "四氢铝锂"),
    _d("DIBAL-H", "DIBAL-H", "CC(C)C[AlH]CC(C)C", "reagent",
       ("DIBAL-H", "DIBAL", "DIBAH", "diisobutylaluminum hydride"), "二异丁基氢化铝"),
    _d("NaBH3CN", "NaBH3CN", "N#C[BH3-].[Na+]", "reagent",
       ("NaBH3CN", "sodium cyanoborohydride"), "氰基硼氢化钠"),
    _d("NaBH(OAc)3", "NaBH(OAc)3", "CC(=O)O[BH-](OC(C)=O)OC(C)=O.[Na+]", "reagent",
       ("NaBH(OAc)3", "STAB", "sodium triacetoxyborohydride"), "三乙酰氧基硼氢化钠"),
    _d("TBAF", "TBAF", "CCCC[N+](CCCC)(CCCC)CCCC.[F-]", "reagent",
       ("TBAF", "tetra-n-butylammonium fluoride", "tetrabutylammonium fluoride"), "四丁基氟化铵"),
    _d("TFA", "TFA", "O=C(O)C(F)(F)F", "reagent", ("TFA", "trifluoroacetic acid"), "三氟乙酸"),
    _d("TsOH", "TsOH", "Cc1ccc(S(=O)(=O)O)cc1", "reagent",
       ("TsOH", "p-TsOH", "PTSA", "p-toluenesulfonic acid"), "对甲苯磺酸"),
    _d("MsOH", "MsOH", "CS(=O)(=O)O", "reagent", ("MsOH", "methanesulfonic acid"), "甲磺酸"),
    _d("HCl", "HCl", "Cl", "reagent", ("HCl", "hydrochloric acid"), "氯化氢"),
    _d("H2SO4", "H2SO4", "O=S(=O)(O)O", "reagent", ("H2SO4", "sulfuric acid"), "硫酸"),
    _d("HNO3", "HNO3", "O=[N+]([O-])O", "reagent", ("HNO3", "nitric acid"), "硝酸"),
    _d("H2O2", "H2O2", "OO", "reagent", ("H2O2", "hydrogen peroxide"), "过氧化氢"),

    # ---- 保护基安装试剂与硼酸/硼酯试剂 (reagent) ----
    _d("Boc2O", "Boc2O", "CC(C)(C)OC(=O)OC(=O)OC(C)(C)C", "reagent",
       ("Boc2O", "(Boc)2O", "di-tert-butyl dicarbonate"), "二碳酸二叔丁酯"),
    _d("Fmoc-Cl", "Fmoc-Cl", "O=C(Cl)OCC1c2ccccc2-c2ccccc21", "reagent",
       ("Fmoc-Cl", "FmocCl"), "氯甲酸-9-芴甲酯"),
    _d("Fmoc-OSu", "Fmoc-OSu", "O=C1CCC(=O)N1OC(=O)OCC1c2ccccc2-c2ccccc21", "reagent",
       ("Fmoc-OSu", "FmocOSu"), "Fmoc-OSu"),
    _d("Cbz-Cl", "Cbz-Cl", "O=C(Cl)OCc1ccccc1", "reagent", ("Cbz-Cl", "CbzCl"), "氯甲酸苄酯"),
    _d("TBSCl", "TBSCl", "CC(C)(C)[Si](C)(C)Cl", "reagent",
       ("TBSCl", "TBDMSCl", "TBS-Cl", "TBDMS-Cl"), "叔丁基二甲基氯硅烷"),
    _d("TBSOTf", "TBSOTf", "CC(C)(C)[Si](C)(C)OS(=O)(=O)C(F)(F)F", "reagent",
       ("TBSOTf", "TBDMSOTf"), "三氟甲磺酸叔丁基二甲基硅酯"),
    _d("TMSCl", "TMSCl", "C[Si](C)(C)Cl", "reagent", ("TMSCl", "TMS-Cl"), "三甲基氯硅烷"),
    _d("TMSOTf", "TMSOTf", "C[Si](C)(C)OS(=O)(=O)C(F)(F)F", "reagent", ("TMSOTf",), "三氟甲磺酸三甲基硅酯"),
    _d("TIPSCl", "TIPSCl", "CC(C)[Si](Cl)(C(C)C)C(C)C", "reagent", ("TIPSCl", "TIPS-Cl"), "三异丙基氯硅烷"),
    _d("TBDPSCl", "TBDPSCl", "CC(C)(C)[Si](Cl)(c1ccccc1)c1ccccc1", "reagent",
       ("TBDPSCl", "TBDPS-Cl"), "叔丁基二苯基氯硅烷"),
    _d("PMBCl", "PMBCl", "COc1ccc(CCl)cc1", "reagent", ("PMBCl", "PMB-Cl"), "对甲氧基苄氯"),
    _d("PMBOH", "PMBOH", "COc1ccc(CO)cc1", "reagent", ("PMBOH", "PMB-OH"), "对甲氧基苯甲醇"),
    _d("MOMCl", "MOMCl", "COCCl", "reagent", ("MOMCl", "MOM-Cl"), "氯甲基甲醚"),
    _d("BnBr", "BnBr", "BrCc1ccccc1", "reagent", ("BnBr", "benzyl bromide"), "溴苄"),
    _d("BnCl", "BnCl", "ClCc1ccccc1", "reagent", ("BnCl", "benzyl chloride"), "氯苄"),
    _d("TsCl", "TsCl", "Cc1ccc(S(=O)(=O)Cl)cc1", "reagent", ("TsCl", "tosyl chloride"), "对甲苯磺酰氯"),
    _d("MsCl", "MsCl", "CS(=O)(=O)Cl", "reagent", ("MsCl", "mesyl chloride"), "甲磺酰氯"),
    _d("Tf2O", "Tf2O", "O=S(=O)(OS(=O)(=O)C(F)(F)F)C(F)(F)F", "reagent",
       ("Tf2O", "triflic anhydride"), "三氟甲磺酸酐"),
    _d("TfOH", "TfOH", "O=S(=O)(O)C(F)(F)F", "reagent", ("TfOH", "triflic acid"), "三氟甲磺酸"),
    _d("Ac2O", "Ac2O", "CC(=O)OC(C)=O", "reagent", ("Ac2O", "acetic anhydride"), "乙酸酐"),
    _d("PivCl", "PivCl", "CC(C)(C)C(=O)Cl", "reagent", ("PivCl", "pivaloyl chloride"), "特戊酰氯"),
    _d("BzCl", "BzCl", "O=C(Cl)c1ccccc1", "reagent", ("BzCl", "benzoyl chloride"), "苯甲酰氯"),
    _d("B2pin2", "B2pin2", "CC1(C)OB(B2OC(C)(C)C(C)(C)O2)OC1(C)C", "reagent",
       ("B2pin2", "bis(pinacolato)diboron"), "联硼酸频那醇酯"),
    _d("HBpin", "HBpin", "CC1(C)OBOC1(C)C", "reagent", ("HBpin", "pinacolborane"), "频哪醇硼烷"),
    _d("B(OH)3", "B(OH)3", "OB(O)O", "reagent", ("B(OH)3", "H3BO3", "boric acid"), "硼酸"),
    _d("PhB(OH)2", "PhB(OH)2", "OB(O)c1ccccc1", "reagent", ("PhB(OH)2", "phenylboronic acid"), "苯硼酸"),

    # ---- 常见溶剂 (solvent) ----
    _d("THF", "THF", "C1CCOC1", "solvent", ("THF", "tetrahydrofuran"), "四氢呋喃"),
    _d("2-MeTHF", "2-MeTHF", "CC1CCCO1", "solvent",
       ("2-MeTHF", "MeTHF", "2-methyltetrahydrofuran"), "2-甲基四氢呋喃"),
    _d("DMF", "DMF", "CN(C)C=O", "solvent", ("DMF", "N,N-dimethylformamide"), "N,N-二甲基甲酰胺"),
    _d("DMSO", "DMSO", "CS(C)=O", "solvent", ("DMSO", "dimethyl sulfoxide"), "二甲基亚砜"),
    _d("DCM", "DCM", "ClCCl", "solvent", ("DCM", "CH2Cl2", "dichloromethane"), "二氯甲烷"),
    _d("DCE", "DCE", "ClCCCl", "solvent", ("DCE", "1,2-dichloroethane"), "1,2-二氯乙烷"),
    _d("CHCl3", "CHCl3", "ClC(Cl)Cl", "solvent", ("CHCl3", "chloroform"), "三氯甲烷"),
    _d("MeCN", "MeCN", "CC#N", "solvent", ("MeCN", "CH3CN", "ACN", "acetonitrile"), "乙腈"),
    _d("MeOH", "MeOH", "CO", "solvent", ("MeOH", "CH3OH", "methanol"), "甲醇"),
    _d("EtOH", "Ethanol", "CCO", "solvent", ("EtOH", "ethanol", "CH3CH2OH"), "乙醇"),
    _d("iPrOH", "i-PrOH", "CC(C)O", "solvent", ("iPrOH", "i-PrOH", "IPA", "isopropanol"), "异丙醇"),
    _d("t-BuOH", "t-BuOH", "CC(C)(C)O", "solvent", ("t-BuOH", "tBuOH", "tert-butanol"), "叔丁醇"),
    _d("EtOAc", "Ethyl acetate", "CCOC(=O)C", "solvent", ("EtOAc", "EA", "ethyl acetate"), "乙酸乙酯"),
    _d("PhMe", "Toluene", "Cc1ccccc1", "solvent", ("PhMe", "toluene"), "甲苯"),
    _d("Et2O", "Et2O", "CCOCC", "solvent", ("Et2O", "diethyl ether"), "乙醚"),
    _d("MTBE", "MTBE", "COC(C)(C)C", "solvent", ("MTBE", "methyl tert-butyl ether"), "甲基叔丁基醚"),
    _d("1,4-dioxane", "1,4-Dioxane", "C1COCCO1", "solvent", ("1,4-dioxane", "dioxane"), "1,4-二氧六环"),
    _d("DME", "DME", "COCCOC", "solvent", ("DME", "1,2-dimethoxyethane"), "乙二醇二甲醚"),
    _d("NMP", "NMP", "CN1CCCC1=O", "solvent", ("NMP", "N-methyl-2-pyrrolidone"), "N-甲基吡咯烷酮"),
    _d("DMAc", "DMAc", "CC(=O)N(C)C", "solvent", ("DMAc", "DMA", "N,N-dimethylacetamide"), "N,N-二甲基乙酰胺"),
    _d("HMPA", "HMPA", "CN(C)P(=O)(N(C)C)N(C)C", "solvent",
       ("HMPA", "hexamethylphosphoramide"), "六甲基磷酰三胺"),
    _d("DMPU", "DMPU", "CN1CCCN(C)C1=O", "solvent", ("DMPU",), "DMPU"),
    _d("HFIP", "HFIP", "OC(C(F)(F)F)C(F)(F)F", "solvent",
       ("HFIP", "hexafluoroisopropanol"), "六氟异丙醇"),
    _d("TFE", "TFE", "OCC(F)(F)F", "solvent", ("TFE", "2,2,2-trifluoroethanol"), "三氟乙醇"),
    _d("hexane", "Hexane", "CCCCCC", "solvent", ("hexane", "n-hexane", "hexanes"), "正己烷"),
    _d("pentane", "Pentane", "CCCCC", "solvent", ("pentane", "n-pentane"), "正戊烷"),
    _d("cyclohexane", "Cyclohexane", "C1CCCCC1", "solvent", ("cyclohexane",), "环己烷"),
    _d("heptane", "Heptane", "CCCCCCC", "solvent", ("heptane", "n-heptane"), "正庚烷"),
    _d("PhCl", "Chlorobenzene", "Clc1ccccc1", "solvent", ("PhCl", "chlorobenzene"), "氯苯"),
    _d("MeNO2", "MeNO2", "C[N+](=O)[O-]", "solvent", ("MeNO2", "CH3NO2", "nitromethane"), "硝基甲烷"),
    _d("AcOH", "Acetic acid", "CC(=O)O", "solvent", ("AcOH", "HOAc", "acetic acid"), "乙酸"),
    _d("H2O", "Water", "O", "solvent", ("H2O", "water"), "水"),
]

_LOCAL_BY_KEY: dict[str, dict] = {}
_AA_KEYS = {
    _normalize_key(k)
    for _e in PRESETS["proteinogenic_22"]
    for k in (_e["query"], _e["query"].lower().removeprefix("l-"), _e["display"], _e["abbr3"], _e["zh"])
}

for _entry in LOCAL_DICTIONARY:
    keys = [_entry["query"], _entry["display"], *_entry.get("aliases", [])]
    if _entry.get("zh"):
        keys.append(_entry["zh"])
    for _alias in keys:
        _norm = _normalize_key(_alias)
        if not _norm:
            continue
        _LOCAL_BY_KEY.setdefault(_norm, _entry)
        # 绝不覆盖 22 种天然氨基酸；对其余兜底库键按优先本地词典补充别名
        if _norm not in _AA_KEYS:
            _BY_NAME.setdefault(_norm, _entry)


def lookup_local_dict(name: str) -> dict | None:
    """按归一化化学名称或缩写查询本地扩展词典（配体/保护基/催化剂/试剂/溶剂）。"""
    norm = _normalize_key(name)
    if not norm:
        return None
    return _LOCAL_BY_KEY.get(norm)


def list_local_dict(category: str | None = None) -> list[dict]:
    """按分类列出本地词典条目（category 为 None 时返回全部）。"""
    if not category:
        return list(LOCAL_DICTIONARY)
    cat = category.strip().lower()
    return [e for e in LOCAL_DICTIONARY if e.get("category") == cat]


def lookup_builtin(name: str):
    """查询内置氨基酸、常用化合物与扩展本地词典（精确匹配优先于立体前缀剥离）。"""
    norm = _normalize_key(name)
    if not norm:
        return None
    hit = _BY_NAME.get(norm)
    if hit is not None:
        return hit
    stripped = norm
    for pre in ("(s)-", "(2s)-", "l-"):
        if stripped.startswith(pre):
            stripped = stripped[len(pre):]
    return _BY_NAME.get(stripped)
