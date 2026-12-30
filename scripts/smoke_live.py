"""ChemChat 实机视觉冒烟画廊脚本（Wave 3 W3.3）。

串行在隔离新建空白 ChemDraw 文档中跑通 10 个核心实机冒烟用例：
  1. GF-01             多步折行反应（水杨酸 → 阿司匹林 → 酰氯 → 酰胺）
  2. GF-02             手性母核 6 底物拓展表
  3. GF-03             SN1/E1 分支机理（中英混排 + 季碳保护）
  4. GF-04a            Br2 均裂鱼钩双箭头
  5. GF-04b            烯醇共振 2e 弯箭头
  6. GF-05             SN2 立体过渡态（三角双锥 + 水平虚键 + 括号 + δ±）
  7. GF-06             Suzuki 单催化循环（单栏紧凑）
  8. GF-07             Ir/Ni 双协同催化循环（正交 SET (e⁻) + 中文碘苯）
  9. GF-08_style_switch GF-01 实机切换至 Nature 样式并验证读回属性
 10. LIVE-09_local_edit GF-01 实机局部微调并验证修改生效且其余片段无损

每个用例执行三重硬校验：
  1) 实机导出 CDXML 与 BoundingBox 非空有效（width > 20, height > 15）
  2) tests/golden_auditor.py 断言（generated_cdxml 全套门禁 + live_cdxml 完整性与关键属性/文本）
  3) 300 dpi PNG 导出与纯标准库非空像素校验（零 Pillow 依赖）

默认输出落盘至 `%TEMP%\\chemchat_qa\\smoke_<timestamp>\\`，绝不污染仓库目录。
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback
from typing import Any, Callable
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chemchat.cdxml_read import content_bounds, count_fragments
from chemchat.chem2d import depict, depict_mechanism_smiles
from chemchat.cycle import (
    CatalyticCycleScheme,
    CycleBranchSpec,
    CycleBridgeSpec,
    CycleEdgeSpec,
    CycleNodeSpec,
    CycleSubLoopSpec,
)
from chemchat.driver.com_port import ComPort
from chemchat.driver.pngutil import encode_rgb_png, validate_png_nonempty
from chemchat.driver.port import ChemDrawPort
from chemchat.driver.session import DrawSession
from chemchat.ir import EditCanvasIR, PatchOperationIR, StyleFormatIR
from chemchat.mechanism import (
    MechAnnotationSpec,
    MechArrowSpec,
    MechCurvedArrowEndpoint,
    MechCurvedArrowSpec,
    MechStageSpec,
    MechanismScheme,
)
from chemchat.model import Mol2D
from chemchat.options import RenderOptions
from chemchat.prepare import Unit
from chemchat.reactions import ReactionPathwayScheme, ReactionStepSpec
from chemchat.scope import generate_scope_units
from chemchat.selfcheck import cdxml_to_molblocks
from chemchat.styles import resolve_style
from tests import golden_auditor as ga

__all__ = [
    "ALL_CASE_IDS",
    "encode_rgb_png",
    "validate_png_nonempty",
    "run_smoke_suite",
    "main",
]

ALL_CASE_IDS: tuple[str, ...] = (
    "GF-01",
    "GF-02",
    "GF-03",
    "GF-04a",
    "GF-04b",
    "GF-05",
    "GF-06",
    "GF-07",
    "GF-08_style_switch",
    "LIVE-09_local_edit",
)

_CDXML_HEADER = (
    '<?xml version="1.0" encoding="UTF-8" ?>\n'
    '<!DOCTYPE CDXML SYSTEM "http://www.cambridgesoft.com/xml/cdxml.dtd" >\n'
)


# ------------------------------------------------------------------ Helpers

def _ensure_cdxml_header(xml_text: str) -> str:
    txt = (xml_text or "").lstrip()
    if not txt:
        return ""
    if txt.startswith("<?xml"):
        return txt
    return _CDXML_HEADER + txt


def _u_smi(smi: str, name: str = "", sub: str = "", *, partial_bonds=None) -> Unit:
    if partial_bonds:
        dep = depict_mechanism_smiles(smi, partial_bonds=partial_bonds, name=name, sub=sub)
    else:
        dep = depict(smi, name=name, sub=sub)
    return Unit(dep.mol2d, smiles=smi, source="smoke_live", query=name)


def _u_ph(name: str) -> Unit:
    return Unit(Mol2D([], [], name=name), smiles="", source="placeholder", is_placeholder=True, query=name)


def _chiral_core_cdxml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" ?>\n'
        '<CDXML BoundingBox="0 0 540 720" BondLength="14.4">'
        '<page id="1" BoundingBox="0 0 540 720" WidthPages="1" HeightPages="1">'
        '<fragment id="2">'
        '<n id="10" p="100.00 100.00"/>'
        '<n id="11" p="112.47 107.20"/>'
        '<n id="12" p="112.47 121.60"/>'
        '<n id="13" p="100.00 128.80"/>'
        '<n id="14" p="87.53 121.60"/>'
        '<n id="15" p="87.53 107.20"/>'
        '<n id="16" p="100.00 85.60" NodeType="GenericNickname" GenericNickname="R">'
        '<t id="66" p="100.00 85.60"><s font="3" size="10">R</s></t></n>'
        '<n id="17" p="100.00 143.20"/>'
        '<n id="18" p="112.47 150.40" Element="8" NumHydrogens="1"/>'
        '<n id="19" p="87.53 150.40"/>'
        '<b id="30" B="10" E="11" Order="2"/>'
        '<b id="31" B="11" E="12" Order="1"/>'
        '<b id="32" B="12" E="13" Order="2"/>'
        '<b id="33" B="13" E="14" Order="1"/>'
        '<b id="34" B="14" E="15" Order="2"/>'
        '<b id="35" B="15" E="10" Order="1"/>'
        '<b id="36" B="10" E="16" Order="1"/>'
        '<b id="37" B="13" E="17" Order="1"/>'
        '<b id="38" B="17" E="18" Order="1" Display="WedgeBegin"/>'
        '<b id="39" B="17" E="19" Order="1"/>'
        '</fragment></page></CDXML>'
    )


def _extract_all_texts(cdxml: str) -> str:
    try:
        root = ga.parse_cdxml_root(cdxml)
    except Exception:                                                # noqa: BLE001
        return ""
    return "\n".join("".join(t.itertext()) for t in root.iter("t"))


def _canonical_fragment_smiles(cdxml: str) -> list[str]:
    from rdkit import Chem

    blocks = cdxml_to_molblocks(cdxml)
    out: list[str] = []
    for mb in blocks:
        mol = Chem.MolFromMolBlock(mb, sanitize=True, removeHs=True)
        if mol is None:
            mol = Chem.MolFromMolBlock(mb, sanitize=False, removeHs=False)
        if mol is None:
            out.append("")
        else:
            out.append(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))
    return out


class _RecordingPortProxy:
    """透传 ChemDrawPort 并记录最近写入的 CDXML 载荷，零侵入获取 generated_cdxml。"""

    def __init__(self, inner: ChemDrawPort):
        self._inner = inner
        self.last_inserted_cdxml: str = ""
        self.last_restored_cdxml: str = ""

    def insert(self, payload: str, mime: str):
        if isinstance(payload, str) and "<CDXML" in payload:
            self.last_inserted_cdxml = payload
        return self._inner.insert(payload, mime)

    def restore_snapshot(self, snapshot: str) -> None:
        if isinstance(snapshot, str) and "<CDXML" in snapshot:
            self.last_restored_cdxml = snapshot
        return self._inner.restore_snapshot(snapshot)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


# ------------------------------------------------------------------ Scheme Builders (GF-01 ~ GF-07)

def _build_gf01_scheme() -> ReactionPathwayScheme:
    return ReactionPathwayScheme(
        steps=[
            ReactionStepSpec(
                [_u_smi("O=C(O)c1ccccc1O", "Salicylic acid")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")],
                reagents_above=["Ac2O", "H2SO4"],
                conditions_below=["60 °C, 1 h"],
                yield_text="92%",
            ),
            ReactionStepSpec(
                [_u_smi("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)Cl", "Acyl chloride")],
                reagents_above=["SOCl2", "cat. DMF"],
                conditions_below=["reflux, 2 h"],
                arrow_type="normal",
            ),
            ReactionStepSpec(
                [_u_smi("CC(=O)Oc1ccccc1C(=O)Cl", "Acyl chloride")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)NC", "Amide")],
                reagents_above=["MeNH2"],
                conditions_below=["DCM, 0 °C"],
                yield_text="85%",
            ),
        ]
    )


def _build_gf08_scheme() -> ReactionPathwayScheme:
    """GF-08 专用含可逆双箭 `⇌` 的多步反应，用于样式切换可逆双箭回归验证。"""
    return ReactionPathwayScheme(
        steps=[
            ReactionStepSpec(
                [_u_smi("O=C(O)c1ccccc1O", "Salicylic acid")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")],
                reagents_above=["Ac2O", "H2SO4"],
                conditions_below=["60 °C, 1 h"],
                yield_text="92%",
            ),
            ReactionStepSpec(
                [_u_smi("CC(=O)Oc1ccccc1C(=O)O", "Aspirin")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)Cl", "Acyl chloride")],
                reagents_above=["SOCl2"],
                conditions_below=["reflux, 2 h"],
                arrow_type="reversible",
            ),
            ReactionStepSpec(
                [_u_smi("CC(=O)Oc1ccccc1C(=O)Cl", "Acyl chloride")],
                [_u_smi("CC(=O)Oc1ccccc1C(=O)NC", "Amide")],
                reagents_above=["MeNH2"],
                conditions_below=["DCM, 0 °C"],
                yield_text="85%",
            ),
        ]
    )


def _build_gf02_units() -> list[Unit]:
    sc_res = generate_scope_units(
        selection_cdxml=_chiral_core_cdxml(),
        substituents={"R": ["H", "Me", "OMe", "F", "Cl", "CF3"]},
        label_start="3a",
        yields=["91%", "88%", "94%", "85%", "82%", "79%"],
        show_ee=True,
    )
    return list(sc_res.units)


def _build_gf03_scheme() -> MechanismScheme:
    return MechanismScheme(
        stages=[
            MechStageSpec(
                "s0",
                "species",
                [_u_smi("C[C:1](C)(C)[Br:2]", "叔丁基溴")],
                label="SN1 / E1 起始底物",
                curved_arrows=[
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                        electrons=2,
                    ),
                ],
            ),
            MechStageSpec("cat", "species", [_u_smi("C[C+](C)C", "碳正离子")], label="碳正离子中间体"),
            MechStageSpec("p_sn1", "species", [_u_smi("CC(C)(C)O", "叔丁醇")], label="SN1 产物 (H2O)"),
            MechStageSpec("p_e1", "species", [_u_smi("CC(=C)C", "异丁烯")], label="E1 消除产物"),
        ],
        arrows=[
            MechArrowSpec("s0", "cat", reagents_above=["- Br-"], conditions_below=["慢 (RDS)"]),
            MechArrowSpec("cat", "p_sn1", reagents_above=["H2O", "- H+"], conditions_below=["SN1 路径"], branch="SN1"),
            MechArrowSpec("cat", "p_e1", reagents_above=["- H+"], conditions_below=["E1 路径"], branch="E1"),
        ],
        layout="branched",
    )


def _build_gf04a_scheme() -> MechanismScheme:
    rad_u1 = _u_smi("[Br:1]", "Br radical")
    rad_u1.mol.atoms[0].radical = 1
    return MechanismScheme(
        stages=[
            MechStageSpec(
                "br2",
                "species",
                [_u_smi("[Br:1][Br:2]", "Br2")],
                label="均裂起始",
                curved_arrows=[
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=1),
                        electrons=1,
                        side="up",
                    ),
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2)),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                        electrons=1,
                        side="down",
                    ),
                ],
            ),
            MechStageSpec("rad", "species", [rad_u1], unit_coeffs=[2], label="溴自由基"),
        ],
        arrows=[MechArrowSpec("br2", "rad", reagents_above=["hν"])],
        layout="linear",
    )


def _build_gf04b_scheme() -> MechanismScheme:
    return MechanismScheme(
        stages=[
            MechStageSpec(
                "res",
                "resonance",
                [_u_smi("[CH2-:1][C:2](=[O:3])C", "Enolate A"), _u_smi("[CH2:1]=[C:2]([O-:3])C", "Enolate B")],
                label="烯醇负离子共振",
                curved_arrows=[
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="atom", atom_map=1, species_index=0),
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(1, 2), species_index=0),
                        electrons=2,
                    ),
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3), species_index=0),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=3, species_index=0),
                        electrons=2,
                    ),
                ],
            )
        ],
        layout="linear",
    )


def _build_gf05_scheme() -> MechanismScheme:
    return MechanismScheme(
        stages=[
            MechStageSpec(
                "s1",
                "species",
                [_u_smi("[OH-:1]", "OH-"), _u_smi("[CH3:2][Br:3]", "CH3Br")],
                label="SN2 反应物",
                curved_arrows=[
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="atom", atom_map=1),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=2),
                        electrons=2,
                    ),
                    MechCurvedArrowSpec(
                        MechCurvedArrowEndpoint(kind="bond", bond_maps=(2, 3)),
                        MechCurvedArrowEndpoint(kind="atom", atom_map=3),
                        electrons=2,
                    ),
                ],
            ),
            MechStageSpec(
                "ts",
                "ts",
                [
                    _u_smi(
                        "[OH-:1].[CH3:2][Br:3]",
                        "TS",
                        partial_bonds=[(1, 2, "forming"), (2, 3, "breaking")],
                    )
                ],
                label="SN2 过渡态",
                bracket_charge="-",
                annotations=[
                    MechAnnotationSpec("delta_minus", 1),
                    MechAnnotationSpec("delta_plus", 2),
                    MechAnnotationSpec("delta_minus", 3),
                ],
            ),
            MechStageSpec(
                "s2",
                "species",
                [_u_smi("[CH3:2][OH:1]", "CH3OH"), _u_smi("[Br-:3]", "Br-")],
                label="SN2 产物",
            ),
        ],
        arrows=[MechArrowSpec("s1", "ts", reagents_above=["H2O"]), MechArrowSpec("ts", "s2")],
        layout="linear",
        expand_walden_3d=True,
    )


def _build_gf06_scheme() -> CatalyticCycleScheme:
    return CatalyticCycleScheme(
        nodes=[
            CycleNodeSpec(_u_ph("Pd(0)L2")),
            CycleNodeSpec(_u_ph("Ar-Pd(II)(Br)L2")),
            CycleNodeSpec(_u_ph("Ar-Pd(II)(R)L2")),
        ],
        edges=[
            CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", text="Ar-Br")]),
            CycleEdgeSpec(
                label="转金属",
                entering=[CycleBranchSpec("in", text="R-B(OH)2, Base")],
                leaving=[CycleBranchSpec("out", text="B(OH)2Br")],
            ),
            CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", text="Ar-R")]),
        ],
        center_label="Suzuki 偶联",
        center_sublabel="Pd(0)/Pd(II)",
    )


def _build_gf07_scheme() -> CatalyticCycleScheme:
    return CatalyticCycleScheme(
        cycles=[
            CycleSubLoopSpec(
                id="ir",
                direction="ccw",
                center_label="光氧化还原循环",
                center_sublabel="[Ir(ppy)2(dtbbpy)]+",
                nodes=[
                    CycleNodeSpec(_u_ph("Ir(III)")),
                    CycleNodeSpec(_u_ph("*Ir(III)")),
                    CycleNodeSpec(_u_ph("Ir(II)")),
                ],
                edges=[
                    CycleEdgeSpec(label="光激发", reagents=["hν"]),
                    CycleEdgeSpec(
                        label="还原猝灭",
                        entering=[CycleBranchSpec("in", text="Me-BF3K")],
                        leaving=[CycleBranchSpec("out", text="Me•")],
                    ),
                    CycleEdgeSpec(label="SET 再生"),
                ],
            ),
            CycleSubLoopSpec(
                id="ni",
                direction="cw",
                center_label="镍催化循环",
                center_sublabel="Ni(0)/Ni(I)/Ni(II)/Ni(III)",
                nodes=[
                    CycleNodeSpec(_u_ph("Ni(0)L2")),
                    CycleNodeSpec(_u_ph("Ph-Ni(II)(I)L2")),
                    CycleNodeSpec(_u_ph("Ph-Ni(III)(Me)(I)L2")),
                    CycleNodeSpec(_u_ph("Ni(I)(I)L2")),
                ],
                edges=[
                    CycleEdgeSpec(label="氧化加成", entering=[CycleBranchSpec("in", [_u_smi("Ic1ccccc1", "碘苯")])]),
                    CycleEdgeSpec(label="自由基捕获", entering=[CycleBranchSpec("in", text="Me•")]),
                    CycleEdgeSpec(label="还原消除", leaving=[CycleBranchSpec("out", [_u_smi("Cc1ccccc1", "甲苯")])]),
                    CycleEdgeSpec(label="SET 还原", leaving=[CycleBranchSpec("out", text="I-")]),
                ],
            ),
        ],
        bridges=[CycleBridgeSpec(from_cycle=0, from_edge=2, to_cycle=1, to_edge=3, label="SET (e-)")],
    )


# ------------------------------------------------------------------ Auditing

def _audit_generated_cdxml(case_id: str, generated_cdxml: str) -> tuple[dict[str, Any], list[str]]:
    """对 generated_cdxml 执行完整 Gate 6 golden_auditor 断言。"""
    errors: list[str] = []
    summary: dict[str, Any] = {}
    if not generated_cdxml or "<CDXML" not in generated_cdxml:
        return {"ok": False}, ["generated_cdxml 为空或缺少 <CDXML>"]

    style_id = "nature" if case_id == "GF-08_style_switch" else "acs"
    ra = ga.audit_root_style_attrs(generated_cdxml, style_id, tol=1e-3)
    summary["root_style"] = {"passed": ra.passed, "preset": ra.preset_id, "mismatches": ra.mismatches}
    if not ra.passed:
        errors.append(f"generated root_style({style_id}): {'; '.join(ra.mismatches)}")

    ov = ga.audit_pairwise_text_overlaps(generated_cdxml, min_area_pt2=0.0)
    summary["text_overlaps"] = {
        "passed": ov.passed,
        "count": len(ov.overlaps),
        "max_area_pt2": ov.max_overlap_area_pt2,
        "total_texts": ov.total_texts,
    }
    if not ov.passed:
        errors.append(f"generated text_overlaps: {len(ov.overlaps)} pair(s), max={ov.max_overlap_area_pt2} pt²")

    max_w = 340.0 if case_id == "GF-06" else (540.0 if case_id == "GF-08_style_switch" else 504.0)
    pb = ga.audit_page_and_bounds(generated_cdxml, max_width_pt=max_w, min_left_pt=36.0)
    summary["page_bounds"] = {
        "passed": pb.passed,
        "width": pb.content_width,
        "height": pb.content_height,
        "min_x": pb.min_x,
        "width_pages": pb.width_pages,
        "violations": pb.violations,
    }
    if not pb.passed:
        errors.append(f"generated page_bounds: {'; '.join(pb.violations)}")

    chem = ga.audit_chemical_notation(generated_cdxml)
    summary["chemical_notation"] = {"passed": chem.passed, "violations": chem.violations}
    if not chem.passed:
        errors.append(f"generated chemical_notation: {'; '.join(chem.violations)}")

    sch = ga.audit_scheme_hygiene(generated_cdxml)
    summary["scheme_hygiene"] = {
        "passed": sch.passed,
        "schemes": sch.scheme_count,
        "steps": sch.step_count,
        "violations": sch.violations,
    }
    if not sch.passed:
        errors.append(f"generated scheme_hygiene: {'; '.join(sch.violations)}")

    if case_id in ("GF-03", "GF-04a", "GF-04b", "GF-05", "GF-06", "GF-07"):
        cjk = ga.audit_cjk_font_hygiene(generated_cdxml)
        summary["cjk_font_hygiene"] = {"passed": cjk.passed, "has_cjk": cjk.has_cjk, "violations": cjk.violations}
        if not cjk.passed:
            errors.append(f"generated cjk_font_hygiene: {'; '.join(cjk.violations)}")
        if case_id in ("GF-03", "GF-05", "GF-06", "GF-07") and not cjk.has_cjk:
            errors.append("generated cjk_font_hygiene: expected CJK text")

    if case_id in ("GF-01", "LIVE-09_local_edit"):
        frags = list(ga.parse_cdxml_root(generated_cdxml).iter("fragment"))
        deltas = []
        for idx in range(len(frags) - 1):
            mcs = ga.audit_mcs_orientation_delta(frags[idx], frags[idx + 1], max_delta_deg=2.0)
            deltas.append(mcs.delta_deg)
            if not mcs.passed:
                errors.append(f"generated mcs_orientation pair {idx}->{idx + 1}: delta={mcs.delta_deg}° > 2.0°")
        summary["mcs_deltas_deg"] = deltas
        cap = ga.audit_caption_row_baseline(generated_cdxml, max_baseline_diff_pt=1.5, max_gap_bl=2.2)
        summary["caption_row_baseline"] = {
            "passed": cap.passed,
            "max_spread_pt": cap.max_baseline_spread_pt,
            "max_gap_pt": cap.max_gap_pt,
        }
        if not cap.passed:
            errors.append(f"generated caption_row_baseline: {[v.detail for v in cap.violations]}")

    elif case_id == "GF-02":
        frags = list(ga.parse_cdxml_root(generated_cdxml).iter("fragment"))
        deltas = []
        for idx in range(1, len(frags)):
            mcs = ga.audit_mcs_orientation_delta(frags[0], frags[idx], max_delta_deg=1.0)
            deltas.append(mcs.delta_deg)
            if not mcs.passed:
                errors.append(f"generated scope core drift #{idx}: delta={mcs.delta_deg}° > 1.0°")
        summary["scope_mcs_deltas_deg"] = deltas
        ca = ga.audit_scope_row_core_alignment(generated_cdxml, max_y_diff_pt=1.0)
        summary["scope_core_alignment"] = {"passed": ca.passed, "max_y_spread_pt": ca.max_y_spread_pt}
        if not ca.passed:
            errors.append(f"generated scope_core_alignment: max_y_spread={ca.max_y_spread_pt} pt > 1.0 pt")
        st = ga.audit_stoich_and_cycle_consistency(
            generated_cdxml,
            expected_fragment_count=6,
            max_element_counts={"F": 1},
            required_tokens=("CF3",),
        )
        summary["stoich_consistency"] = {"passed": st.passed, "violations": st.violations}
        if not st.passed:
            errors.append(f"generated stoich_consistency: {'; '.join(st.violations)}")

    elif case_id == "GF-03":
        qc = ga.audit_quaternary_carbon_min_angle(generated_cdxml, min_angle_deg=85.0)
        summary["quat_carbon"] = {
            "passed": qc.passed,
            "checked": qc.quaternary_carbons_checked,
            "min_angle_deg": qc.min_observed_angle_deg,
        }
        if not qc.passed or qc.quaternary_carbons_checked < 2:
            errors.append(
                f"generated quat_carbon: passed={qc.passed}, checked={qc.quaternary_carbons_checked}, min={qc.min_observed_angle_deg}°"
            )
        chg = ga.audit_charge_symbols_and_occlusion(generated_cdxml)
        summary["charge_symbols"] = {"passed": chg.passed, "checked": chg.charged_nodes_checked}
        if not chg.passed:
            errors.append(f"generated charge_symbols: {[v.detail for v in chg.violations]}")
        st = ga.audit_stoich_and_cycle_consistency(
            generated_cdxml,
            required_tokens=("碳正离子中间体", "H2O"),
            forbidden_tokens=("SN1 碳正离子中间体",),
        )
        if not st.passed:
            errors.append(f"generated stoich_consistency: {'; '.join(st.violations)}")

    elif case_id == "GF-04a":
        rad = ga.audit_radical_dedup(generated_cdxml, radius_pt=15.0)
        vis = ga.audit_visible_bond_lengths(generated_cdxml, min_visible_pt=10.0)
        plus = ga.audit_plus_sign_alignment(generated_cdxml)
        st = ga.audit_stoich_and_cycle_consistency(
            generated_cdxml,
            expected_fragment_count=2,
            expected_element_counts={"Br": 3},
            min_radical_fragments=1,
        )
        all_t = _extract_all_texts(generated_cdxml)
        has_coeff_2 = "2" in all_t.split()
        summary["radical_dedup"] = {
            "passed": rad.passed,
            "native_radicals": rad.native_radicals,
            "standalone_dots": rad.standalone_dots,
        }
        summary["visible_bonds"] = {"passed": vis.passed, "min_visible_pt": vis.min_visible_pt}
        summary["plus_alignment"] = {"passed": plus.passed, "checked": plus.plus_signs_checked}
        summary["stoich_consistency"] = {"passed": st.passed, "violations": st.violations}
        summary["stoich_coeff_2"] = has_coeff_2
        if not rad.passed or rad.standalone_dots != 0 or rad.native_radicals != 1:
            errors.append(
                f"generated radical_dedup: passed={rad.passed}, native={rad.native_radicals}, standalone_dots={rad.standalone_dots}"
            )
        if not vis.passed:
            errors.append(f"generated visible_bonds: min={vis.min_visible_pt} pt < 10.0 pt")
        if not plus.passed or plus.plus_signs_checked != 0:
            errors.append(
                f"generated plus_alignment: checked={plus.plus_signs_checked} (expected 0), {[v.detail for v in plus.violations]}"
            )
        if not st.passed:
            errors.append(f"generated stoich_consistency: {'; '.join(st.violations)}")
        if not has_coeff_2:
            errors.append("generated stoich_coeff: missing stoichiometric coefficient '2' before Br•")

    elif case_id == "GF-04b":
        chg = ga.audit_charge_symbols_and_occlusion(generated_cdxml)
        summary["charge_symbols"] = {"passed": chg.passed, "checked": chg.charged_nodes_checked}
        if not chg.passed or chg.charged_nodes_checked < 2:
            errors.append(f"generated charge_symbols: {[v.detail for v in chg.violations]}")

    elif case_id == "GF-05":
        vis = ga.audit_visible_bond_lengths(generated_cdxml, min_visible_pt=10.0)
        bsym = ga.audit_bracket_arrow_symmetry(generated_cdxml, max_ratio=1.35)
        chg = ga.audit_charge_symbols_and_occlusion(generated_cdxml)
        plus = ga.audit_plus_sign_alignment(generated_cdxml)
        dlt = ga.audit_delta_clearance(generated_cdxml, min_clearance_pt=2.5)
        st = ga.audit_stoich_and_cycle_consistency(generated_cdxml, min_wedge_bonds=2, min_hash_bonds=2)
        summary["visible_bonds"] = {"passed": vis.passed, "min_visible_pt": vis.min_visible_pt}
        summary["bracket_symmetry"] = {"passed": bsym.passed, "max_ratio": bsym.max_ratio}
        summary["charge_symbols"] = {"passed": chg.passed, "checked": chg.charged_nodes_checked}
        summary["plus_alignment"] = {"passed": plus.passed, "checked": plus.plus_signs_checked}
        summary["delta_clearance"] = {"passed": dlt.passed, "min_clearance_pt": dlt.min_clearance_pt}
        summary["stoich_consistency"] = {"passed": st.passed, "wedge": st.wedge_bond_count, "hash": st.hash_bond_count}
        if not vis.passed:
            errors.append(f"generated visible_bonds: min={vis.min_visible_pt} pt < 10.0 pt")
        if not bsym.passed:
            errors.append(f"generated bracket_symmetry: ratio={bsym.max_ratio} > 1.35")
        if not chg.passed or chg.charged_nodes_checked < 2:
            errors.append(f"generated charge_symbols: {[v.detail for v in chg.violations]}")
        if not plus.passed or plus.plus_signs_checked < 2:
            errors.append(f"generated plus_alignment: {[v.detail for v in plus.violations]}")
        if not dlt.passed or dlt.deltas_checked < 3:
            errors.append(f"generated delta_clearance: min={dlt.min_clearance_pt} pt < 2.5 pt")
        if not st.passed:
            errors.append(f"generated stoich_consistency: {'; '.join(st.violations)}")

    elif case_id == "GF-06":
        st = ga.audit_stoich_and_cycle_consistency(
            generated_cdxml,
            required_tokens=("R-B(OH)2", "Base", "B(OH)2Br"),
        )
        tac = ga.audit_text_arrow_clearance(generated_cdxml, pad=1.5)
        summary["stoich_consistency"] = {"passed": st.passed, "violations": st.violations}
        summary["text_arrow_clearance"] = {
            "passed": tac.passed,
            "min_clearance_pt": tac.min_clearance_pt,
            "violations": [f"{v.text} vs arrow {v.arrow_id} ({v.clearance_pt} pt)" for v in tac.violations],
        }
        if not st.passed:
            errors.append(f"generated stoich_consistency: {'; '.join(st.violations)}")
        if not tac.passed:
            errors.append(
                f"generated text_arrow_clearance: min={tac.min_clearance_pt} pt < 1.5 pt ({summary['text_arrow_clearance']['violations']})"
            )

    elif case_id == "GF-07":
        tilt = ga.audit_straight_arrow_tilt(generated_cdxml, max_tilt_deg=0.5)
        st = ga.audit_stoich_and_cycle_consistency(
            generated_cdxml,
            expected_element_counts={"I": 1},
            required_tokens=(
                "Ph-Ni(II)(I)L2",
                "Ph-Ni(III)(Me)(I)L2",
                "Ni(I)(I)L2",
                "Ni(0)/Ni(I)/Ni(II)/Ni(III)",
                "I−",
                "碘苯",
                "甲苯",
                "Me-BF3K",
                "Me•",
            ),
            forbidden_tokens=("Br", "Iodobenzene", "- I-", "− I−", "− I", "- Br-", "− Br−"),
        )
        root07 = ga.parse_cdxml_root(generated_cdxml)
        br_atom_cnt = sum(1 for n in root07.iter("n") if (n.get("Element") or "").strip() == "35")
        tac = ga.audit_text_arrow_clearance(generated_cdxml, pad=1.5)
        summary["arrow_tilt"] = {"passed": tilt.passed, "max_tilt_deg": tilt.max_tilt_deg, "arrows": len(tilt.arrows)}
        summary["stoich_consistency"] = {"passed": st.passed, "violations": st.violations, "br_atoms": br_atom_cnt}
        summary["text_arrow_clearance"] = {
            "passed": tac.passed,
            "min_clearance_pt": tac.min_clearance_pt,
            "violations": [f"{v.text} vs arrow {v.arrow_id} ({v.clearance_pt} pt)" for v in tac.violations],
        }
        if not tilt.passed or len(tilt.arrows) < 1:
            errors.append(f"generated arrow_tilt: passed={tilt.passed}, max={tilt.max_tilt_deg}°")
        if not st.passed:
            errors.append(f"generated stoich_consistency: {'; '.join(st.violations)}")
        if br_atom_cnt > 0:
            errors.append(f"generated stoich_consistency: found {br_atom_cnt} unexpected Br atom(s) in GF-07")
        if not tac.passed:
            errors.append(
                f"generated text_arrow_clearance: min={tac.min_clearance_pt} pt < 1.5 pt ({summary['text_arrow_clearance']['violations']})"
            )

    elif case_id == "GF-08_style_switch":
        cap = ga.audit_caption_row_baseline(generated_cdxml, max_baseline_diff_pt=1.5, max_gap_bl=2.2)
        summary["caption_row_baseline"] = {
            "passed": cap.passed,
            "max_spread_pt": cap.max_baseline_spread_pt,
            "max_gap_pt": cap.max_gap_pt,
        }
        if not cap.passed or cap.rows_checked < 1:
            errors.append(f"generated caption_row_baseline: {[v.detail for v in cap.violations]}")
        r08 = ga.parse_cdxml_root(generated_cdxml)
        half_ars = [
            a for a in r08.iter("arrow")
            if (a.get("ArrowheadHead") or "") in ("HalfLeft", "HalfRight")
            and a.get("AngularSize") is None
        ]
        if len(half_ars) != 2:
            errors.append(f"generated GF-08 expected 2 reversible half-arrows, got {len(half_ars)}")
        else:
            spans = []
            for ha in half_ars:
                hp = [float(v) for v in (ha.get("Head3D") or "0 0").split()[:2]]
                tp = [float(v) for v in (ha.get("Tail3D") or "0 0").split()[:2]]
                spans.append((min(hp[0], tp[0]), max(hp[0], tp[0])))
            min_w = min(spans[0][1] - spans[0][0], spans[1][1] - spans[1][0])
            ov_r = ((min(spans[0][1], spans[1][1]) - max(spans[0][0], spans[1][0])) / min_w) if min_w > 0 else 0.0
            summary["reversible_arrow_overlap"] = round(ov_r, 4)
            if ov_r < 0.99:
                errors.append(f"generated GF-08 reversible arrow overlap={ov_r:.4f} < 0.99")

    summary["ok"] = len(errors) == 0
    return summary, errors


def _audit_live_nature_style(live_cdxml: str) -> tuple[dict[str, Any], list[str]]:
    """校验实机读回 CDXML 是否符合 Nature 预设（兼容 ChemDraw 省略默认属性或微小浮点舍入）。"""
    preset = resolve_style("nature")
    root = ga.parse_cdxml_root(live_cdxml)
    fmap = {str(f.get("id")): str(f.get("name") or "").strip() for f in root.findall("./fonttable/font") if f.get("id")}
    full_ra = ga.audit_root_style_attrs(live_cdxml, preset, tol=0.25)
    errors: list[str] = []
    observed: dict[str, Any] = {}

    # BondLength 必须存在且接近 Nature 10.8 pt（容差 0.25 pt）
    raw_bl = root.get("BondLength")
    if raw_bl is None:
        errors.append("live_cdxml 缺少根属性 BondLength（无法确认 Nature 样式生效）")
    else:
        try:
            bl = float(raw_bl)
            observed["BondLength"] = bl
            if abs(bl - preset.bond_length) > 0.25:
                errors.append(f"live_cdxml BondLength={bl:g} != Nature {preset.bond_length:g} (±0.25)")
        except ValueError:
            errors.append(f"live_cdxml BondLength 非法值: {raw_bl!r}")

    # 其余数值根属性：凡在实机导出中出现者均须匹配 Nature（容差 0.25）
    for attr, exp in (
        ("LineWidth", preset.line_width),
        ("BoldWidth", preset.bold_width),
        ("BondSpacing", preset.bond_spacing),
        ("HashSpacing", preset.hash_spacing),
        ("MarginWidth", preset.margin_width),
        ("ChainAngle", preset.chain_angle),
        ("LabelSize", preset.label_size),
        ("CaptionSize", preset.caption_size),
    ):
        raw = root.get(attr)
        if raw is None:
            continue
        try:
            got = float(raw)
        except ValueError:
            errors.append(f"live_cdxml {attr}={raw!r} 非法数值")
            continue
        observed[attr] = got
        if abs(got - exp) > 0.25:
            errors.append(f"live_cdxml {attr}={got:g} != Nature {exp:g} (±0.25)")

    # 字号切换实证：LabelSize/CaptionSize 或文本 <s> size 必须反映 Nature 6pt（未停留在 10pt）
    s_sizes: list[float] = []
    for s in root.iter("s"):
        sv = s.get("size")
        if sv:
            try:
                s_sizes.append(float(sv))
            except ValueError:
                pass
    if s_sizes:
        observed["min_run_size"] = min(s_sizes)
        observed["max_run_size"] = max(s_sizes)
    has_root_size = ("LabelSize" in observed) or ("CaptionSize" in observed)
    if not has_root_size:
        if not s_sizes or min(s_sizes) > preset.label_size + 0.5:
            errors.append(f"live_cdxml 未检测到 Nature {preset.label_size:g}pt 字号")

    # 字体族检查（若存在则须匹配 Arial）
    for attr, exp_font in (("LabelFont", preset.label_font), ("CaptionFont", preset.caption_font)):
        fid = root.get(attr)
        if fid and fid in fmap:
            observed[attr] = fmap[fid]
            if fmap[fid].lower() != exp_font.lower():
                errors.append(f"live_cdxml {attr}={fmap[fid]!r} != Nature {exp_font!r}")

    return {
        "ok": len(errors) == 0,
        "observed": observed,
        "full_root_style_passed": full_ra.passed,
        "full_root_style_mismatches": full_ra.mismatches,
    }, errors


def _audit_live_cdxml(
    case_id: str,
    live_cdxml: str,
    *,
    extra: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, float] | None, list[str]]:
    """对实机 ChemDraw 读回 CDXML 做 BoundingBox、片段数、关键文字与专项完整性校验。"""
    errors: list[str] = []
    bb = content_bounds(live_cdxml)
    bbox_dict = None
    if bb is None:
        errors.append("live_cdxml content_bounds 为空")
    else:
        bbox_dict = {
            "left": round(bb.left, 2),
            "top": round(bb.top, 2),
            "right": round(bb.right, 2),
            "bottom": round(bb.bottom, 2),
            "width": round(bb.width, 2),
            "height": round(bb.height, 2),
        }
        if bb.width <= 20.0 or bb.height <= 15.0:
            errors.append(f"live_cdxml BoundingBox 过小: {bb.width:.2f}x{bb.height:.2f} pt (要求 > 20x15)")

    frag_cnt = count_fragments(live_cdxml)
    all_txt = _extract_all_texts(live_cdxml)
    all_txt_compact = re.sub(r"\s+", "", all_txt)

    min_frags_map = {
        "GF-01": 4,
        "GF-02": 6,
        "GF-03": 4,
        "GF-04a": 2,
        "GF-04b": 2,
        "GF-05": 5,
        "GF-06": 0,
        "GF-07": 2,
        "GF-08_style_switch": 4,
        "LIVE-09_local_edit": 4,
    }
    req_frags = min_frags_map.get(case_id, 0)
    if frag_cnt < req_frags:
        errors.append(f"live_cdxml 片段数 {frag_cnt} < 预期 {req_frags}")

    required_texts_map: dict[str, tuple[str, ...]] = {
        "GF-01": ("Salicylic acid", "Aspirin", "Acyl chloride", "Amide", "92%", "85%"),
        "GF-02": ("3a", "3f", "91%", "79%", "CF3"),
        "GF-03": ("起始底物", "碳正离子中间体", "产物", "消除产物", "慢 (RDS)", "路径"),
        "GF-04a": ("均裂起始", "溴自由基", "2"),
        "GF-04b": ("烯醇负离子共振",),
        "GF-05": ("过渡态", "δ"),
        "GF-06": ("Suzuki", "氧化加成", "转金属", "还原消除", "Base", "B(OH)2Br"),
        "GF-07": ("碘苯", "甲苯", "SET", "光氧化还原循环", "镍催化循环", "Ni(0)/Ni(I)/Ni(II)/Ni(III)"),
        "GF-08_style_switch": ("Salicylic acid", "Aspirin", "Acyl chloride", "Amide"),
        "LIVE-09_local_edit": ("80 °C, 3 h", "96%", "Salicylic acid", "Aspirin", "Acyl chloride", "Amide"),
    }
    forbidden_texts_map: dict[str, tuple[str, ...]] = {
        "GF-03": ("SN1 碳正离子中间体",),
        "GF-07": ("Iodobenzene", "Br"),
        "LIVE-09_local_edit": ("reflux, 2 h", "92%"),
    }

    missing_texts = [
        tok
        for tok in required_texts_map.get(case_id, ())
        if tok not in all_txt and re.sub(r"\s+", "", tok) not in all_txt_compact
    ]
    if missing_texts:
        errors.append(f"live_cdxml 缺少关键文本: {missing_texts}")

    bad_texts = [tok for tok in forbidden_texts_map.get(case_id, ()) if tok in all_txt]
    if bad_texts:
        errors.append(f"live_cdxml 残留禁止文本: {bad_texts}")

    summary: dict[str, Any] = {
        "fragment_count": frag_cnt,
        "required_fragments": req_frags,
        "missing_texts": missing_texts,
        "forbidden_texts_found": bad_texts,
    }

    # 记录实机读回的文本重叠诊断信息（便于主控审阅，不因 ChemDraw 重排版小抖动误杀）
    try:
        live_ov = ga.audit_pairwise_text_overlaps(live_cdxml, min_area_pt2=1.0)
        summary["live_text_overlaps_diag"] = {
            "count": len(live_ov.overlaps),
            "max_area_pt2": live_ov.max_overlap_area_pt2,
        }
    except Exception as e:                                           # noqa: BLE001
        summary["live_text_overlaps_diag"] = {"error": str(e)}

    if case_id == "GF-08_style_switch":
        nat_summary, nat_errs = _audit_live_nature_style(live_cdxml)
        summary["nature_style_live"] = nat_summary
        errors.extend(nat_errs)

    if case_id == "LIVE-09_local_edit":
        before_smiles = extra.get("before_smiles") or []
        after_smiles = _canonical_fragment_smiles(live_cdxml)
        applied = int(extra.get("patch_applied") or 0)
        summary["patch_applied"] = applied
        summary["before_smiles"] = before_smiles
        summary["after_smiles"] = after_smiles
        if applied < 2:
            errors.append(f"LIVE-09 patch_applied={applied} < 2")
        if extra.get("needs_confirmation"):
            errors.append("LIVE-09 意外触发 needs_confirmation")
        if len(after_smiles) != len(before_smiles) or sorted(after_smiles) != sorted(before_smiles):
            errors.append(
                f"LIVE-09 局部微调后其余片段受损: before={before_smiles}, after={after_smiles}"
            )

    summary["ok"] = len(errors) == 0
    return summary, bbox_dict, errors


# ------------------------------------------------------------------ Case Runner

_CASE_TITLES: dict[str, str] = {
    "GF-01": "多步折行反应（水杨酸→阿司匹林→酰氯→酰胺）",
    "GF-02": "手性母核 6 底物拓展表",
    "GF-03": "SN1/E1 分支机理（中英混排+季碳保护）",
    "GF-04a": "Br2 均裂鱼钩双箭头",
    "GF-04b": "烯醇共振 2e 弯箭头",
    "GF-05": "SN2 立体 TS（三角双锥+水平虚键+括号+δ±）",
    "GF-06": "Suzuki 单催化循环（单栏紧凑）",
    "GF-07": "Ir/Ni 双协同催化循环（正交 SET + 中文碘苯）",
    "GF-08_style_switch": "GF-01 实机切换 Nature 样式",
    "LIVE-09_local_edit": "GF-01 实机局部微调（条件+产率）",
}


def _execute_case(case_id: str, session: DrawSession, proxy: _RecordingPortProxy) -> tuple[str, dict[str, Any]]:
    opts_acs = RenderOptions(style="ACS 1996")
    extra: dict[str, Any] = {}

    if case_id == "GF-01":
        session.draw_reaction(_build_gf01_scheme(), opts_acs)
        gen = proxy.last_inserted_cdxml
    elif case_id == "GF-02":
        session.draw_scope(_build_gf02_units(), opts_acs, cols=3)
        gen = proxy.last_inserted_cdxml
    elif case_id == "GF-03":
        session.draw_mechanism(_build_gf03_scheme(), opts_acs)
        gen = proxy.last_inserted_cdxml
    elif case_id == "GF-04a":
        session.draw_mechanism(_build_gf04a_scheme(), opts_acs)
        gen = proxy.last_inserted_cdxml
    elif case_id == "GF-04b":
        session.draw_mechanism(_build_gf04b_scheme(), opts_acs)
        gen = proxy.last_inserted_cdxml
    elif case_id == "GF-05":
        session.draw_mechanism(_build_gf05_scheme(), opts_acs)
        gen = proxy.last_inserted_cdxml
    elif case_id == "GF-06":
        session.draw_cycle(_build_gf06_scheme(), opts_acs)
        gen = proxy.last_inserted_cdxml
    elif case_id == "GF-07":
        session.draw_cycle(_build_gf07_scheme(), opts_acs)
        gen = proxy.last_inserted_cdxml
    elif case_id == "GF-08_style_switch":
        session.draw_reaction(_build_gf08_scheme(), opts_acs)
        preset = resolve_style("nature")
        rep = session.apply_style(StyleFormatIR(style="nature", scope="all"), preset)
        gen = str(rep.meta.get("styled_cdxml") or proxy.last_restored_cdxml)
        extra["style_meta"] = {k: v for k, v in rep.meta.items() if k != "styled_cdxml"}
    elif case_id == "LIVE-09_local_edit":
        session.draw_reaction(_build_gf01_scheme(), opts_acs)
        before_live = proxy.export_cdxml()
        extra["before_smiles"] = _canonical_fragment_smiles(before_live)
        edit_ir = EditCanvasIR(
            operations=[
                PatchOperationIR(
                    op="update_text",
                    target_text="reflux, 2 h",
                    old_text="reflux, 2 h",
                    new_text="80 °C, 3 h",
                ),
                PatchOperationIR(
                    op="update_text",
                    target_text="92%",
                    old_text="92%",
                    new_text="96%",
                ),
            ],
            use_selection=False,
        )
        rep = session.patch_canvas(edit_ir)
        gen = str(rep.meta.get("patched_cdxml") or proxy.last_restored_cdxml)
        extra["patch_applied"] = rep.meta.get("applied", 0)
        extra["needs_confirmation"] = bool(rep.meta.get("needs_confirmation", False))
        extra["operations_applied"] = list(rep.meta.get("operations_applied") or [])
    else:
        raise ValueError(f"未知冒烟用例 ID: {case_id}")

    return _ensure_cdxml_header(gen), extra


def _export_png_compat(port: ChemDrawPort, png_path: Path, *, dpi: int, prefer_emf_300dpi: bool) -> dict:
    if prefer_emf_300dpi:
        try:
            return port.export_png(str(png_path), dpi=dpi, prefer_emf_300dpi=True)  # type: ignore[call-arg]
        except TypeError:
            pass
    return port.export_png(str(png_path), dpi=dpi)


def _render_gallery_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# ChemChat Live Visual Smoke Gallery Report",
        "",
        f"- **Timestamp**: `{report['timestamp']}`",
        f"- **Result**: **{report['passed']}/{report['total']} PASS** (`all_passed={report['all_passed']}`)",
        f"- **DPI**: `{report['dpi']}`",
        f"- **Total Elapsed**: `{report['elapsed_sec']:.2f}s`",
        f"- **Output Directory**: `{report['out_dir']}`",
        "",
        "## Summary Table",
        "",
        "| Case | Status | Time | BBox (W×H pt) | PNG (W×H @ pHYs / eff DPI, ink%) | Channel | Auditor | Errors |",
        "|---|---|---:|---|---|---|---|---|",
    ]
    for c in report["cases"]:
        status = "PASS" if c["passed"] else "FAIL"
        bb = c.get("bbox")
        bb_str = f"{bb['width']:.1f}×{bb['height']:.1f}" if bb else "N/A"
        png = c.get("png") or {}
        if png.get("width"):
            dpi_val = png.get("dpi_x")
            dpi_s = f"{dpi_val:.0f}" if dpi_val else "-"
            eff_val = c.get("effective_dpi")
            if eff_val is None:
                eff_val = png.get("effective_dpi")
            eff_s = f"{eff_val:.1f}" if eff_val is not None else "-"
            png_str = f"{png['width']}×{png['height']} @ {dpi_s} / {eff_s} eff, {png.get('ink_ratio', 0.0) * 100:.2f}%"
        else:
            png_str = "FAIL"
        gen_ok = bool((c.get("generated_audit") or {}).get("ok"))
        live_ok = bool((c.get("live_audit") or {}).get("ok"))
        aud_str = f"gen={'OK' if gen_ok else 'FAIL'} / live={'OK' if live_ok else 'FAIL'}"
        err_str = "; ".join(c.get("errors") or []) or "-"
        err_str = err_str.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{c['id']}` | **{status}** | {c['elapsed_sec']:.2f}s | {bb_str} | {png_str} | "
            f"`{c.get('export_channel') or '-'}` | {aud_str} | {err_str} |"
        )

    lines.extend(["", "## Artifacts Checklist", ""])
    for c in report["cases"]:
        lines.append(f"### `{c['id']}` — {c['title']}")
        lines.append(f"- PNG: `{c.get('png_path') or ''}`")
        lines.append(f"- Generated CDXML: `{c.get('generated_cdxml_path') or ''}`")
        lines.append(f"- Live Readback CDXML: `{c.get('live_cdxml_path') or ''}`")
        lines.append("")
    return "\n".join(lines)


def run_smoke_suite(
    *,
    out_dir: str | Path | None = None,
    cases: list[str] | tuple[str, ...] | None = None,
    dpi: int = 300,
    port_factory: Callable[[], ChemDrawPort] | None = None,
    keep_docs: bool = False,
    prefer_emf_300dpi: bool = False,
) -> dict[str, Any]:
    """执行实机（或注入 FakePort）视觉冒烟套件，输出 gallery_report.json 与 gallery.md。"""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    target_dir = Path(out_dir) if out_dir else (Path(tempfile.gettempdir()) / "chemchat_qa" / f"smoke_{ts}")
    target_dir.mkdir(parents=True, exist_ok=True)

    selected = list(ALL_CASE_IDS) if not cases else [c.strip() for c in cases if c and c.strip()]
    unknown = [c for c in selected if c not in _CASE_TITLES]
    if unknown:
        raise ValueError(f"包含未知冒烟用例 ID: {unknown}（可选：{list(ALL_CASE_IDS)}）")

    t_suite_start = time.monotonic()
    port = port_factory() if port_factory is not None else ComPort()
    case_reports: list[dict[str, Any]] = []

    try:
        port.attach()
        for case_id in selected:
            t0 = time.monotonic()
            gen_path = target_dir / f"{case_id}_generated.cdxml"
            live_path = target_dir / f"{case_id}_live.cdxml"
            png_path = target_dir / f"{case_id}.png"
            doc_name = ""
            errors: list[str] = []
            gen_audit: dict[str, Any] = {}
            live_audit: dict[str, Any] = {}
            bbox_dict: dict[str, float] | None = None
            png_info: dict[str, Any] = {}
            export_channel = ""

            doc_opened = False
            try:
                doc_name = port.new_document()
                doc_opened = True
                proxy = _RecordingPortProxy(port)
                session = DrawSession(proxy)  # type: ignore[arg-type]

                generated_cdxml, extra = _execute_case(case_id, session, proxy)
                live_cdxml = port.export_cdxml()

                gen_path.write_text(generated_cdxml, encoding="utf-8")
                live_path.write_text(_ensure_cdxml_header(live_cdxml), encoding="utf-8")

                # 1 & 2. generated_cdxml + live_cdxml 审计
                gen_audit, gen_errs = _audit_generated_cdxml(case_id, generated_cdxml)
                errors.extend(gen_errs)

                live_audit, bbox_dict, live_errs = _audit_live_cdxml(case_id, live_cdxml, extra=extra)
                errors.extend(live_errs)

                # 3. 300 dpi PNG 导出与非空像素校验
                try:
                    exp_res = _export_png_compat(
                        port,
                        png_path,
                        dpi=dpi,
                        prefer_emf_300dpi=prefer_emf_300dpi,
                    )
                    export_channel = str(exp_res.get("channel") or "")
                    if not exp_res.get("ok"):
                        errors.append(f"export_png 返回失败: {exp_res}")
                except Exception as e:                               # noqa: BLE001
                    errors.append(f"export_png 异常: {type(e).__name__}: {e}")

                png_info = validate_png_nonempty(png_path)
                if not png_info.get("ok"):
                    errors.append(f"PNG 校验失败: {png_info.get('error')}")
            except Exception as e:                                   # noqa: BLE001
                tb_tail = traceback.format_exc().strip().splitlines()[-1]
                errors.append(f"用例执行异常: {type(e).__name__}: {e} ({tb_tail})")
            finally:
                if doc_opened and not keep_docs:
                    try:
                        port.close_document(save=False)
                    except Exception as e:                           # noqa: BLE001
                        errors.append(f"close_document 异常: {type(e).__name__}: {e}")

            effective_dpi: float | None = None
            if isinstance(png_info, dict) and png_info.get("width") and bbox_dict and bbox_dict.get("width", 0.0) > 0:
                effective_dpi = round(float(png_info["width"]) / (float(bbox_dict["width"]) / 72.0), 1)
                png_info["effective_dpi"] = effective_dpi

            case_reports.append(
                {
                    "id": case_id,
                    "title": _CASE_TITLES[case_id],
                    "passed": len(errors) == 0,
                    "elapsed_sec": round(time.monotonic() - t0, 3),
                    "document": doc_name,
                    "generated_cdxml_path": str(gen_path),
                    "live_cdxml_path": str(live_path),
                    "png_path": str(png_path),
                    "export_channel": export_channel,
                    "bbox": bbox_dict,
                    "effective_dpi": effective_dpi,
                    "png": png_info,
                    "generated_audit": gen_audit,
                    "live_audit": live_audit,
                    "errors": errors,
                }
            )
    finally:
        try:
            port.close()
        except Exception:                                            # noqa: BLE001
            pass

    passed_cnt = sum(1 for c in case_reports if c["passed"])
    total_cnt = len(case_reports)
    report: dict[str, Any] = {
        "timestamp": ts,
        "out_dir": str(target_dir),
        "dpi": int(dpi),
        "passed": passed_cnt,
        "failed": total_cnt - passed_cnt,
        "total": total_cnt,
        "all_passed": passed_cnt == total_cnt and total_cnt > 0,
        "elapsed_sec": round(time.monotonic() - t_suite_start, 3),
        "cases": case_reports,
    }

    report_json_path = target_dir / "gallery_report.json"
    gallery_md_path = target_dir / "gallery.md"
    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    gallery_md_path.write_text(_render_gallery_markdown(report), encoding="utf-8")
    report["report_json_path"] = str(report_json_path)
    report["gallery_md_path"] = str(gallery_md_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ChemChat 实机视觉冒烟画廊（GF-01~GF-08 + LIVE-09）")
    parser.add_argument("--out-dir", default=None, help="输出目录（默认 %%TEMP%%\\chemchat_qa\\smoke_<时间戳>）")
    parser.add_argument(
        "--cases",
        default=None,
        help=f"逗号分隔的用例 ID（默认全部 10 项：{','.join(ALL_CASE_IDS)}）",
    )
    parser.add_argument("--dpi", type=int, default=300, help="目标 PNG 分辨率（默认 300）")
    parser.add_argument("--keep-docs", action="store_true", help="用例完成后保留新建的 ChemDraw 文档不关闭")
    parser.add_argument(
        "--prefer-emf-300dpi",
        action="store_true",
        help="优先走 EMF → Windows GDI32 300 dpi 光栅化通道导出 PNG",
    )
    args = parser.parse_args(argv)
    cases = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None

    report = run_smoke_suite(
        out_dir=args.out_dir,
        cases=cases,
        dpi=args.dpi,
        keep_docs=args.keep_docs,
        prefer_emf_300dpi=args.prefer_emf_300dpi,
    )
    for c in report["cases"]:
        status = "PASS" if c["passed"] else "FAIL"
        png = c.get("png") or {}
        print(
            f"[{status}] {c['id']:<18} {c['elapsed_sec']:5.2f}s  "
            f"png={png.get('width', 0)}x{png.get('height', 0)}@{png.get('dpi_x') or '-'}"
            f"(eff={c.get('effective_dpi') or '-'}) "
            f"ink={png.get('ink_ratio', 0.0) * 100:.2f}%  ch={c.get('export_channel') or '-'}"
        )
        for err in c.get("errors") or []:
            print(f"       -> {err}")
    print(f"\nSummary: {report['passed']}/{report['total']} PASS | Report: {report['gallery_md_path']}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
