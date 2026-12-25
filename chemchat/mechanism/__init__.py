"""机理出版级原语与基元步排版引擎（ISSUE-013）。

提供：
  - 过渡态自适应方括号 `[ ... ]‡`（CDXML `<graphic GraphicType="Bracket" BracketType="SquarePair">`）
  - 共振结构 `[ A ↔ B ]`（多贡献式 + 共振双箭头 + 自适应方括号）
  - 虚线部分成键 / 断键（`<graphic GraphicType="Line" LineType="Dashed">` + `ChemChat_Mech` 标签）
  - 形式电荷圆圈 `⊕`/`⊖`、偶极 `δ+`/`δ-`、自由基点 `•`、过渡态角标 `‡`（统一复用 `chemchat.richtext` 原语）
  - 线性自动折行与分支多步基元机理拓扑排版（单顶层 `<group>` 原子化 `full_cdxml` 输出）
  - 全原语统一挂载 `<objecttag Name="ChemChat_Mech" Value="..."/>`，供 `linter.py` 与 `style_apply.py` 精准豁免
"""
from __future__ import annotations

from .charges_ts import (
    _ARROW_ION_TOKEN_RE,
    _ARROW_SUP_SUB_TRANS,
    _apply_sn2_walden_inversion,
    _auto_populate_sn2_ts_deltas,
    _build_walden_3d_methyl_unit,
    _detect_closed_shell_ts_ids,
    _effective_bracket_charge,
    _format_bracket_charge,
    _infer_ts_conserved_charges,
    _mirror_unit_horizontal,
    _normalize_bracket_charge,
    _parse_arrow_charge_delta,
    _parse_bracket_charge_int,
    _stage_net_charge,
)
from .curved_arrow import (
    _ArcCandidate,
    _PlacedArcInfo,
    _ResolvedCurvedEndpoint,
    _arc_bbox,
    _build_circular_arc,
    _build_stage_curved_arrows,
    _pick_curved_arrow_arc,
    _point_to_seg_dist,
    _resolve_stage_endpoint,
    _seg_intersect,
    _solve_symmetric_homolysis_pair,
    _visible_bond_trim,
)
from .emit import _MechDocumentScene, _StageScene, _scene_has_text_overlap
from .fragment_scene import _build_fragment_scene
from .layout import _assign_lanes, plan_mechanism_layout, snap_origin_y_away_from_page_break
from .model import (
    MARGIN,
    MECH_TAG_NAME,
    MechAnnotationSpec,
    MechArrowSpec,
    MechCurvedArrowEndpoint,
    MechCurvedArrowSpec,
    MechStageSpec,
    MechanismLayoutResult,
    MechanismScheme,
    _assign_columns,
    _order_stages_and_mode,
    mechanism_drawn_units,
)
from .overlays import (
    _angular_gap_bisectors,
    _atom_label_box,
    _box_exit_dist,
    _boxes_overlap,
    _charge_sign_str,
    _clip_partial_segment,
    _clone_scaled_mol,
    _clone_scaled_unit,
    _collect_atom_overlays,
    _coord_tag,
    _dist_to_rect,
    _expand_partial_bond_spans,
    _explicit_carbon_labels,
    _formula_text_width,
    _mech_symbol_el,
    _mech_tag,
    _open_direction,
    _overlay_directions,
    _pick_gap_dirs,
    _rotate_vec,
    _scale_pt,
    _scale_rect,
    _symbol_box,
    _symbol_graphic_el,
    _unit_struct_rect,
)
from .resonance_align import (
    _active_electronic_sig,
    _apply_skeleton_map,
    _find_skeleton_map,
    _heavy_graph,
    _stereo_orientation_flipped,
    align_resonance_units,
)
from .scene_items import (
    _AtomNodeScene,
    _BracketChargeSceneItem,
    _BracketSceneItem,
    _CurvedArrowSceneItem,
    _FragmentSceneItem,
    _MechSymbolSceneItem,
    _PartialBondSceneItem,
    _PlacedUnitGeom,
    _RichTextSceneItem,
    _StraightArrowSceneItem,
    _SymbolGraphicScene,
)
from .stage_scene import (
    _build_arrow_with_conditions_scene,
    _build_stage_scene,
    _extract_stage_arrow_occupied_dirs,
    _route_stage_annotations,
    _wrap_single_caption,
    _wrap_stage_caption_lines,
)
