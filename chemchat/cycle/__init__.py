"""催化循环与环形反应机理排版引擎（Catalytic Cycle Builder v2）。

核心特性：
  - 单催化循环（3–8+ 节点）与双循环协同拓扑（左/右双子环，子环支持 2–8+ 节点）
  - 节点级自适应 Trim Angle（逐节点计算入射/出射裁剪角），防止弧形箭头刺入结构
  - 环中心两层标题（center_label + center_sublabel）与沿弧线外侧基元步名防碰撞排版
  - 边中点外切支路箭头（entering / leaving / both）与径向外偏移物种标签
  - 环外静息态/失活副平衡分支（off_cycle）：自动避障方向搜索与安全裁剪直箭头
  - 跨环协同桥接（transfer：SET/Transmetallation/HAT/EnT，shared_node：公共中间体）与多桥分离
  - 集成统一富文本引擎 richtext.py（化学式下标、电荷/激发态上标、自由基点、hν 衬线斜体）
  - 单顶层 <group>（含 ChemChat_Mech=cycle_block 保护标签）原子化输出与左边界 >= 36 pt 保护
"""
from __future__ import annotations

from .bridge_norm import (
    _CAPTURE_EDGE_RE,
    _NON_REDOX_BRIDGE_EDGE_RE,
    _QUENCH_EDGE_RE,
    _RADICAL_BRIDGE_TEXT_RE,
    _RADICAL_TOKEN_EXTRACT_RE,
    _SolvedLoop,
    _choose_dual_loop_start_angle,
    _edge_has_radical_branch,
    _extract_radical_branch_label,
    _find_quenching_edge,
    _find_radical_capture_edge,
    _find_redox_regen_edge,
    _is_electron_transfer_bridge,
    _is_radical_transfer_bridge,
    _loop_edge_text,
    _loop_node_text,
    _map_redox_node_to_edge,
    _normalize_dual_bridges_for_layout,
)
from .dual_bridge import (
    _bridge_anchor_point,
    _bridge_effective_spec,
    _plan_dual_bridges,
    _push_past_band_obstacles,
)
from .emit import (
    _emit_dual_bridges,
    _emit_solved_loop,
)
from .geom_helpers import (
    _arc_bbox,
    _arc_sample_points,
    _arrow_head_attr,
    _bowed_bridge_arrow_el,
    _bowed_bridge_sample_points,
    _branch_species_size,
    _compute_edge_label_layout,
    _compute_trim_angle,
    _curved_arrow_el,
    _dist_point_to_segment,
    _emit_units_row,
    _node_outer_label_layout,
    _off_cycle_block_size,
    _point_in_rect,
    _point_to_rect_dist,
    _polylines_clear_each_other,
    _ray_box_half_dist,
    _ray_rect_exit_dist,
    _rect_clears_points,
    _rect_clears_polylines,
    _rect_outside_circle,
    _rects_overlap,
    _seg_sample_points,
    _segment_clears_polylines,
    _segment_intersects_rect,
    _segment_to_segment_dist,
    _segments_intersect,
    _single_curved_arrow,
    _straight_arrow_el,
    _units_row_layout,
    _units_row_plus_rects,
    _units_row_size,
)
from .loop_solver import _solve_single_loop
from .model import (
    MARGIN,
    MECH_TAG_NAME,
    CatalyticCycleScheme,
    CycleBranchSpec,
    CycleBridgeSpec,
    CycleEdgeSpec,
    CycleLayoutResult,
    CycleNodeSpec,
    CycleSubLoopSpec,
    OffCycleBranchSpec,
    _CHEM_ENDASH_RE,
    _CHEM_SUBSCRIPT_HINT_RE,
    _CHIRAL_ORGANIC_FOLLOW_RE,
    _CJK_CHAR_RE,
    _COMPLEX_OR_SPECIES_BODY_RE,
    _CYCLE_UNICODE_NORM_TRANS,
    _ELECTRON_TOKEN_RE,
    _ET_BRIDGE_TEXT_RE,
    _METAL_DIRECT_R_LIGAND_RE,
    _METAL_IN_TOKEN_RE,
    _METAL_SYMBOL_PATTERN,
    _NON_FORMULA_UNIT_RE,
    _REDOX_EDGE_HINT_RE,
    _SPECIAL_CYCLE_TOKEN_RE,
    _SPECIES_KEY_DASH_RE,
    _TRAILING_CHARGE_BODY_RE,
    _is_visible_unit,
    _iter_scheme_loops,
    _visible_units,
    cycle_drawn_units,
)
from .relax_and_plan import (
    _relax_cycle_text_overlaps,
    _sanitize_orphan_plus,
    plan_catalytic_cycle,
)
from .richtext_ext import (
    _CYCLE_FONT_NAMES,
    _cached_cycle_text_width,
    _canonical_coupling_label,
    _clean_cycle_meta_label,
    _cycle_rich_runs,
    _cycle_text_el,
    _formula_text_el,
    _line_height,
    _merge_runs,
    _metal_ligand_r_indices,
    _multiline_rect,
    _node_core_size,
    _node_display_and_outer,
    _norm_species_key,
    _normalize_cycle_text,
    _real_text_width,
    _split_cycle_special_token,
    _text_rect,
    _wrap_complex_node_text,
    _wrap_cycle_text,
    text_width,
)
