import math, unittest
from chemchat.model import Rect
from chemchat.placement import (choose_cols, compute_moves, fatal, find_violations, pack_grid, pack_rects, plan_grid)
from helpers import chain, units

PAGE = dict(page_w=540.0, page_h=720.0)


class PackGrid(unittest.TestCase):
    def test_columns_use_their_own_width(self):
        # 第 2 列有一个很宽的单元；第 1、3 列都是窄的 → 第 2 列更宽，间距随之变宽
        ms = units([3, 12, 3, 3, 3, 3])
        p = pack_grid(ms, 3, **PAGE)
        cx = [pl.cell.cx for pl in p.placed[:3]]
        self.assertGreater(cx[2] - cx[1], cx[1] - cx[0] - 1e-6 + 0)            # 宽列两侧间距更大
        xs = {round(pl.cell.cx, 3) for pl in p.placed[3:]}
        self.assertEqual(xs, {round(c, 3) for c in cx})                        # 同一列所有行 x 相同

    def test_row_baselines_shared_and_rows_uniform(self):
        ms = [chain(3, "a", "A"), chain(9, "b", "B"), chain(3, "c", "C"), chain(5, "d", "D")]
        p = pack_grid(ms, 2, **PAGE)
        ys = [pl.cell.name_y for pl in p.placed]
        self.assertEqual(ys[0], ys[1])
        self.assertEqual(ys[2], ys[3])
        self.assertGreater(ys[2], ys[0])

    def test_partial_last_row_centered_in_content(self):
        ms = units([4] * 7)
        p = pack_grid(ms, 4, **PAGE)
        last = [pl.rect for pl in p.placed[4:]]
        mid = (last[0].left + last[-1].right) / 2
        self.assertAlmostEqual(mid, p.content.cx, delta=1.0)

    def test_single_item_last_row_is_centered_like_the_video(self):
        ms = units([4] * 13)                                       # 4 列 → 最后一行只有 1 个
        p = pack_grid(ms, 4, **PAGE)
        self.assertAlmostEqual(p.placed[-1].rect.cx, p.content.cx, delta=1.0)

    def test_content_centered_on_page_horizontally(self):
        p = pack_grid(units([4] * 6), 3, **PAGE)
        self.assertAlmostEqual(p.content.cx, 270.0, delta=0.5)

    def test_no_overlaps_and_names_below_structures(self):
        ms = units([3, 8, 5, 12, 4, 6, 9, 3], sub="x", formula="C2H6")
        p = pack_grid(ms, 3, **PAGE)
        self.assertEqual(fatal(find_violations([pl.rect for pl in p.placed], 540, 720)), [])
        for pl in p.placed:
            self.assertGreater(pl.cell.name_y, pl.cell.box[3])
            self.assertGreater(pl.rect.bottom, pl.cell.formula_y)

    def test_origin_y_places_content_below_existing(self):
        p = pack_grid(units([4] * 4), 2, origin_y=300.0, **PAGE)
        self.assertGreaterEqual(min(pl.rect.top for pl in p.placed), 300.0)

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            pack_grid([], 2, **PAGE)


class ChooseCols(unittest.TestCase):
    def test_picks_a_layout_that_fits_the_page_width(self):
        ms = units([8] * 20)
        p = plan_grid(ms, **PAGE)
        self.assertLessEqual(p.content.width, 540 - 72 + 1e-6)
        self.assertGreaterEqual(p.cols, 2)

    def test_prefers_layouts_that_fit_both_dimensions(self):
        ms = units([6] * 12)
        p = plan_grid(ms, **PAGE)
        self.assertLessEqual(p.content.bottom, 720 - 36 + 1e-6)

    def test_explicit_columns_are_respected(self):
        p = plan_grid(units([4] * 10), cols=5, **PAGE)
        self.assertEqual(p.cols, 5)

    def test_more_content_than_a_page_still_fits_width(self):
        p = plan_grid(units([8] * 60), **PAGE)
        self.assertLessEqual(p.content.width, 540 - 72 + 1e-6)

    def test_single_huge_molecule_falls_back_to_one_column(self):
        p = plan_grid(units([60, 60]), **PAGE)
        self.assertEqual(p.cols, 1)

    def test_small_sets_are_laid_out_like_a_person_would(self):
        # 以前按"像页面的纵横比"评分，4 个小结构会排成一整列；真人会排成一行或 2×2
        wide = {2: 2, 3: 3, 4: 2, 6: 3, 8: 3}          # 氨基酸那样宽（约 100pt）的结构：4 个一行放不下
        for n, want in wide.items():
            p = plan_grid(units([7] * n, sub="x"), **PAGE)
            self.assertEqual(p.cols, want, f"宽结构 {n} 个应排 {want} 列，实际 {p.cols}")
        narrow = {4: 4, 8: 4}                           # 很窄的结构：一行能放 4 个就放 4 个
        for n, want in narrow.items():
            p = plan_grid(units([3] * n, sub="x"), **PAGE)
            self.assertEqual(p.cols, want, f"窄结构 {n} 个应排 {want} 列，实际 {p.cols}")

    def test_last_row_is_not_left_nearly_empty_when_a_balanced_option_exists(self):
        p = plan_grid(units([3] * 10, sub="x"), **PAGE)
        last = 10 - (p.rows - 1) * p.cols
        self.assertGreaterEqual(last / p.cols, 0.5)

    def test_fitting_the_page_still_beats_looking_balanced(self):
        p = plan_grid(units([7] * 20, sub="x"), **PAGE)                 # 宽度装得下的列数里，纵向也装得下的优先
        self.assertLessEqual(p.content.width, 540 - 72 + 1e-6)
        self.assertLessEqual(p.content.bottom, 720 - 36 + 1e-6)

    def test_choose_cols_function(self):
        calls = []
        def pack(c):
            calls.append(c)
            return pack_grid(units([5] * 9), c, **PAGE)
        c = choose_cols(9, pack, 540, 720, 36)
        self.assertIn(c, calls)
        self.assertEqual(calls, list(range(1, 8 + 1)))                 # 列数上限 8：再多一页里不好看


class Violations(unittest.TestCase):
    def test_overlap_and_off_page(self):
        rects = [Rect(0, 0, 100, 100), Rect(90, 10, 200, 90), Rect(500, 0, 560, 50)]
        v = find_violations(rects, 540, 720)
        self.assertIn(dict(type="overlap", a=0, b=1), v)
        self.assertIn(dict(type="off_page_x", i=2), v)
        self.assertEqual(len(fatal(v)), 2)

    def test_gap_counts_as_overlap(self):
        rects = [Rect(0, 0, 100, 100), Rect(101, 0, 200, 100)]          # 间隙 1pt < min_gap 4pt
        self.assertTrue(find_violations(rects, 540, 720))
        self.assertFalse(find_violations(rects, 540, 720, min_gap=1.0))

    def test_below_page_is_not_fatal(self):
        v = find_violations([Rect(10, 700, 100, 760)], 540, 720)
        self.assertEqual([x["type"] for x in v], ["below_page"])
        self.assertEqual(fatal(v), [])

    def test_none_rects_are_skipped(self):
        self.assertEqual(find_violations([None, Rect(0, 0, 10, 10)], 540, 720), [])


class RepackAndMoves(unittest.TestCase):
    def test_pack_rects_aligns_bottoms_within_a_row(self):
        p = pack_rects([(80, 60), (80, 100), (60, 80), (60, 50)], 2, page_w=540)
        r = [pl.rect for pl in p.placed]
        self.assertAlmostEqual(r[0].bottom, r[1].bottom)
        self.assertAlmostEqual(r[2].bottom, r[3].bottom)
        self.assertGreater(r[2].top, r[1].bottom)
        self.assertEqual(fatal(find_violations(r, 540, 720)), [])

    def test_pack_rects_centers_partial_row(self):
        p = pack_rects([(80, 60)] * 5, 3, page_w=540)
        last = [pl.rect for pl in p.placed[3:]]
        self.assertAlmostEqual((last[0].left + last[-1].right) / 2, p.content.cx, delta=1.0)

    def test_compute_moves(self):
        exp = [Rect(0, 0, 100, 100), Rect(200, 0, 300, 100), Rect(0, 200, 100, 300)]
        act = [Rect(0, 0, 100, 100), Rect(150, 20, 250, 120), None]
        self.assertEqual(compute_moves(exp, act), [(1, 50.0, -20.0)])

    def test_compute_moves_tolerance(self):
        self.assertEqual(compute_moves([Rect(0, 0, 10, 10)], [Rect(0.3, 0.3, 10.3, 10.3)]), [])

    def test_moves_use_centers_so_size_differences_do_not_cause_drift(self):
        exp, act = Rect(0, 0, 100, 100), Rect(10, 10, 130, 110)          # 实际比估计大
        (i, dx, dy), = compute_moves([exp], [act])
        self.assertAlmostEqual(act.moved(dx, dy).cx, exp.cx)
        self.assertAlmostEqual(act.moved(dx, dy).cy, exp.cy)


if __name__ == "__main__":
    unittest.main()
