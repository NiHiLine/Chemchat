"""内置氨基酸清单：名称、中文名、缩写、兜底 SMILES、期望的 CIP 构型（用于校验 PubChem 结果）。
清单按教科书顺序排列。"""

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

# 名称 → 内置条目（用于自由输入名称时的兜底 / 校验）
_BY_NAME = {}
for _e in PRESETS["proteinogenic_22"]:
    base = _e["query"].lower().removeprefix("l-")
    for k in {_e["query"].lower(), base, _e["display"].lower(), _e["abbr3"].lower(), _e["zh"]}:
        _BY_NAME[k] = _e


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
]

for _q, _d, _zh, _s in _COMMON_COMPOUNDS:
    _entry = dict(query=_q, display=_d, abbr3="", abbr1="", smiles=_s, cip="", zh=_zh)
    for _alias in {_q.lower(), _d.lower(), _zh}:
        _BY_NAME[_alias] = _entry


def lookup_builtin(name: str):
    k = name.strip().lower()
    for pre in ("(s)-", "(2s)-", "l-"):
        if k.startswith(pre):
            k = k[len(pre):]
    return _BY_NAME.get(k) or _BY_NAME.get(name.strip().lower())
