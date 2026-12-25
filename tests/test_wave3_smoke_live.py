"""Wave 3 W3.3 无头单测：纯标准库 PNG 编解码/校验、GDI32 EMF 光栅化、ComPort 隔离文档与 10 用例冒烟套件。"""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

from chemchat.driver.com_port import ComPort
from chemchat.driver.pngutil import (
    PNG_SIGNATURE,
    _png_chunk,
    encode_rgb_png,
    rasterize_emf_bytes_to_png,
    rasterize_emf_file_to_png,
    validate_png_bytes,
    validate_png_nonempty,
)
from chemchat.driver.port import ChemDrawError, ChemDrawPort
from chemchat.driver.worker import ComWorker
try:
    from tests.fakecom import FakeApp
except ImportError:
    from fakecom import FakeApp  # type: ignore[no-redef]
from scripts.smoke_live import (
    ALL_CASE_IDS,
    encode_rgb_png as smoke_encode_rgb_png,
    run_smoke_suite,
    validate_png_nonempty as smoke_validate_png_nonempty,
)


def _make_sample_rgb_png(
    width: int = 160,
    height: int = 120,
    *,
    dpi: int = 300,
    draw_ink: bool = True,
    all_black: bool = False,
) -> bytes:
    rows: list[bytes] = []
    if all_black:
        rows = [b"\x00\x00\x00" * width for _ in range(height)]
        return encode_rgb_png(width, height, rows, dpi=dpi)
    for y in range(height):
        row = bytearray(b"\xff\xff\xff" * width)
        if draw_ink and 20 <= y < height - 20:
            # 水平黑线 + 竖直边界构成明确前景图形
            if y in (20, 21, height - 21, height - 22) or (y % 15 == 0):
                for x in range(20, width - 20):
                    row[3 * x : 3 * x + 3] = b"\x00\x00\x00"
            else:
                for x in (20, 21, width - 22, width - 21, width // 2):
                    row[3 * x : 3 * x + 3] = b"\x00\x00\x00"
        rows.append(bytes(row))
    return encode_rgb_png(width, height, rows, dpi=dpi)


def _encode_filtered_png(
    width: int,
    height: int,
    raw_rows: list[bytes],
    *,
    color_type: int,
    bit_depth: int = 8,
    filters: list[int] | None = None,
    dpi: int | None = 300,
    palette: list[tuple[int, int, int]] | None = None,
    trns: bytes | None = None,
) -> bytes:
    """按指定 PNG filter (0..4) 手工编码，用于精准测试解码器五种滤波器与所有色彩类型。"""
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    bpp = max(1, (channels * bit_depth + 7) // 8)
    stride = len(raw_rows[0])

    def _paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        return b if pb <= pc else c

    prev = bytes(stride)
    scanlines = bytearray()
    for y, row in enumerate(raw_rows):
        ftype = filters[y] if filters is not None else (y % 5)
        scanlines.append(ftype)
        if ftype == 0:
            scanlines.extend(row)
        elif ftype == 1:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                scanlines.append((row[i] - a) & 0xFF)
        elif ftype == 2:
            for i in range(stride):
                scanlines.append((row[i] - prev[i]) & 0xFF)
        elif ftype == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                scanlines.append((row[i] - ((a + prev[i]) >> 1)) & 0xFF)
        elif ftype == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                scanlines.append((row[i] - _paeth(a, b, c)) & 0xFF)
        prev = row

    parts = [PNG_SIGNATURE, _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0))]
    if dpi:
        ppm = int(round(dpi / 0.0254))
        parts.append(_png_chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1)))
    if palette is not None:
        pal_bytes = b"".join(bytes(rgb) for rgb in palette)
        parts.append(_png_chunk(b"PLTE", pal_bytes))
    if trns is not None:
        parts.append(_png_chunk(b"tRNS", trns))
    comp = zlib.compress(bytes(scanlines))
    # 故意拆成两个 IDAT 块验证多 IDAT 拼接
    mid = max(1, len(comp) // 2)
    parts.append(_png_chunk(b"IDAT", comp[:mid]))
    parts.append(_png_chunk(b"IDAT", comp[mid:]))
    parts.append(_png_chunk(b"IEND", b""))
    return b"".join(parts)


def _create_in_memory_win32_emf() -> bytes:
    """纯内存 Windows GDI32 生成测试用 EMF（不触碰任何 COM/ChemDraw）。"""
    import ctypes
    from ctypes import wintypes

    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    gdi32.CreateEnhMetaFileW.argtypes = [wintypes.HDC, wintypes.LPCWSTR, ctypes.POINTER(wintypes.RECT), wintypes.LPCWSTR]
    gdi32.CreateEnhMetaFileW.restype = wintypes.HDC
    gdi32.CloseEnhMetaFile.argtypes = [wintypes.HDC]
    gdi32.CloseEnhMetaFile.restype = wintypes.HANDLE
    gdi32.DeleteEnhMetaFile.argtypes = [wintypes.HANDLE]
    gdi32.DeleteEnhMetaFile.restype = wintypes.BOOL
    gdi32.GetEnhMetaFileBits.argtypes = [wintypes.HANDLE, wintypes.UINT, ctypes.c_void_p]
    gdi32.GetEnhMetaFileBits.restype = wintypes.UINT
    gdi32.CreatePen.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.COLORREF]
    gdi32.CreatePen.restype = wintypes.HANDLE
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HANDLE]
    gdi32.SelectObject.restype = wintypes.HANDLE
    gdi32.DeleteObject.argtypes = [wintypes.HANDLE]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.Rectangle.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    gdi32.Rectangle.restype = wintypes.BOOL
    gdi32.MoveToEx.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    gdi32.MoveToEx.restype = wintypes.BOOL
    gdi32.LineTo.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.LineTo.restype = wintypes.BOOL

    # Frame: 40mm x 30mm (in 0.01 mm units -> 4000 x 3000)
    frame = wintypes.RECT(0, 0, 4000, 3000)
    hdc = gdi32.CreateEnhMetaFileW(None, None, ctypes.byref(frame), None)
    assert hdc, "CreateEnhMetaFileW failed"
    pen = gdi32.CreatePen(0, 3, 0x00000000)
    old_pen = gdi32.SelectObject(hdc, pen)
    try:
        gdi32.Rectangle(hdc, 20, 20, 140, 100)
        gdi32.MoveToEx(hdc, 20, 20, None)
        gdi32.LineTo(hdc, 140, 100)
        gdi32.MoveToEx(hdc, 140, 20, None)
        gdi32.LineTo(hdc, 20, 100)
    finally:
        gdi32.SelectObject(hdc, old_pen)
        gdi32.DeleteObject(pen)
    hemf = gdi32.CloseEnhMetaFile(hdc)
    assert hemf, "CloseEnhMetaFile failed"
    try:
        size = gdi32.GetEnhMetaFileBits(hemf, 0, None)
        buf = ctypes.create_string_buffer(size)
        got = gdi32.GetEnhMetaFileBits(hemf, size, buf)
        assert got == size and size > 0
        return buf.raw
    finally:
        gdi32.DeleteEnhMetaFile(hemf)


class TestPngCodecAndValidator(unittest.TestCase):
    def test_valid_300dpi_rgb_png_passes_and_smoke_reexports(self):
        self.assertIs(smoke_encode_rgb_png, encode_rgb_png)
        self.assertIs(smoke_validate_png_nonempty, validate_png_nonempty)

        png_bytes = _make_sample_rgb_png(160, 120, dpi=300, draw_ink=True)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "valid.png"
            p.write_bytes(png_bytes)
            res = validate_png_nonempty(p)
            self.assertTrue(res["ok"], res)
            self.assertEqual((res["width"], res["height"]), (160, 120))
            self.assertAlmostEqual(res["dpi_x"], 300.0, delta=0.1)
            self.assertAlmostEqual(res["dpi_y"], 300.0, delta=0.1)
            self.assertGreater(res["non_white_pixels"], 50)
            self.assertEqual(res["total_pixels"], 160 * 120)
            self.assertGreaterEqual(res["ink_ratio"], 0.0005)
            self.assertLessEqual(res["ink_ratio"], 0.90)
            self.assertEqual(res["error"], "")

    def test_all_white_all_black_tiny_and_corrupt_pngs_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. 全白 PNG -> ok=False
            white_p = Path(tmp) / "white.png"
            white_p.write_bytes(_make_sample_rgb_png(120, 100, draw_ink=False))
            r_white = validate_png_nonempty(white_p)
            self.assertFalse(r_white["ok"])
            self.assertEqual(r_white["non_white_pixels"], 0)

            # 2. 全黑 PNG -> ok=False (ink_ratio > 0.90)
            black_p = Path(tmp) / "black.png"
            black_p.write_bytes(_make_sample_rgb_png(120, 100, all_black=True))
            r_black = validate_png_nonempty(black_p)
            self.assertFalse(r_black["ok"])
            self.assertGreater(r_black["ink_ratio"], 0.90)

            # 3. 过小 PNG (< 64x64) -> ok=False
            tiny_p = Path(tmp) / "tiny.png"
            tiny_p.write_bytes(_make_sample_rgb_png(48, 48, draw_ink=True))
            r_tiny = validate_png_nonempty(tiny_p)
            self.assertFalse(r_tiny["ok"])

            # 4. 非 PNG 损坏字节 -> ok=False
            bad_p = Path(tmp) / "bad.png"
            bad_p.write_bytes(b"NOT A PNG FILE AT ALL" * 10)
            r_bad = validate_png_nonempty(bad_p)
            self.assertFalse(r_bad["ok"])

            # 5. CRC 破坏 -> ok=False（翻转末尾 IEND CRC 字节）
            good = bytearray(_make_sample_rgb_png(80, 80, draw_ink=True))
            good[-1] ^= 0xFF
            crc_p = Path(tmp) / "bad_crc.png"
            crc_p.write_bytes(bytes(good))
            r_crc = validate_png_nonempty(crc_p)
            self.assertFalse(r_crc["ok"])
            self.assertIn("CRC", r_crc["error"])

            # 6. 文件不存在 -> ok=False
            r_miss = validate_png_nonempty(Path(tmp) / "missing.png")
            self.assertFalse(r_miss["ok"])

    def test_all_five_png_filters_decode_exact_non_white_count(self):
        w, h = 80, 80
        # 精确绘制 10 行 × 20 列 = 200 个非白像素（含彩色与黑色，确保跨滤波精确复原）
        rows: list[bytes] = []
        for y in range(h):
            row = bytearray(b"\xff\xff\xff" * w)
            if 10 <= y < 20:
                for x in range(15, 35):
                    row[3 * x : 3 * x + 3] = bytes([(x * 3) & 0x7F, (y * 5) & 0x7F, 10])
            rows.append(bytes(row))

        for ftype in (0, 1, 2, 3, 4):
            with self.subTest(filter_type=ftype):
                data = _encode_filtered_png(w, h, rows, color_type=2, filters=[ftype] * h)
                res = validate_png_bytes(data)
                self.assertTrue(res["ok"], res)
                self.assertEqual(res["non_white_pixels"], 200)

        # 混合 5 种滤波器交替出现
        mixed = _encode_filtered_png(w, h, rows, color_type=2, filters=[y % 5 for y in range(h)])
        res_mix = validate_png_bytes(mixed)
        self.assertTrue(res_mix["ok"], res_mix)
        self.assertEqual(res_mix["non_white_pixels"], 200)

    def test_grayscale_rgba_gray_alpha_and_indexed_palette_pngs(self):
        w, h = 80, 80

        # 1. Color type 0: Grayscale (exact 160 non-white pixels)
        g_rows = []
        for y in range(h):
            row = bytearray(b"\xff" * w)
            if 10 <= y < 18:
                for x in range(10, 30):
                    row[x] = 20
            g_rows.append(bytes(row))
        res_g = validate_png_bytes(_encode_filtered_png(w, h, g_rows, color_type=0))
        self.assertTrue(res_g["ok"], res_g)
        self.assertEqual(res_g["non_white_pixels"], 160)

        # 2. Color type 6: RGBA with transparent black background (0,0,0,0) + opaque black ink (exact 180 pixels)
        rgba_rows = []
        for y in range(h):
            row = bytearray(b"\x00\x00\x00\x00" * w)
            if 20 <= y < 29:
                for x in range(10, 30):
                    row[4 * x : 4 * x + 4] = b"\x00\x00\x00\xff"
            rgba_rows.append(bytes(row))
        res_rgba = validate_png_bytes(_encode_filtered_png(w, h, rgba_rows, color_type=6))
        self.assertTrue(res_rgba["ok"], res_rgba)
        self.assertEqual(res_rgba["non_white_pixels"], 180)

        # 3. Color type 4: Grayscale + Alpha (transparent background + 150 opaque dark pixels)
        ga_rows = []
        for y in range(h):
            row = bytearray(b"\x00\x00" * w)
            if 30 <= y < 35:
                for x in range(10, 40):
                    row[2 * x : 2 * x + 2] = b"\x10\xff"
            ga_rows.append(bytes(row))
        res_ga = validate_png_bytes(_encode_filtered_png(w, h, ga_rows, color_type=4))
        self.assertTrue(res_ga["ok"], res_ga)
        self.assertEqual(res_ga["non_white_pixels"], 150)

        # 4. Color type 3: Indexed palette + PLTE + tRNS (idx 0 white, idx 1 black, idx 2 transparent black)
        pal = [(255, 255, 255), (0, 0, 0), (0, 0, 0)]
        trns = bytes([255, 255, 0])
        pal_rows = []
        for y in range(h):
            row = bytearray(b"\x02" * w)
            if 5 <= y < 15:
                for x in range(5, 25):
                    row[x] = 1
            elif 40 <= y < 45:
                for x in range(5, 25):
                    row[x] = 0
            pal_rows.append(bytes(row))
        res_pal = validate_png_bytes(_encode_filtered_png(w, h, pal_rows, color_type=3, palette=pal, trns=trns))
        self.assertTrue(res_pal["ok"], res_pal)
        self.assertEqual(res_pal["non_white_pixels"], 200)

    @unittest.skipUnless(sys.platform.startswith("win"), "Win32 GDI32 EMF rasterization only runs on Windows")
    def test_win32_gdi32_emf_rasterization_to_300dpi_png(self):
        emf_bytes = _create_in_memory_win32_emf()
        png_bytes = rasterize_emf_bytes_to_png(emf_bytes, dpi=300)
        res = validate_png_bytes(png_bytes)
        self.assertTrue(res["ok"], res)
        self.assertAlmostEqual(res["dpi_x"], 300.0, delta=0.1)
        self.assertGreater(res["width"], 400)
        self.assertGreater(res["non_white_pixels"], 200)

        with tempfile.TemporaryDirectory() as tmp:
            emf_file = Path(tmp) / "sample.emf"
            emf_file.write_bytes(emf_bytes)
            png_from_file = rasterize_emf_file_to_png(emf_file, dpi=300)
            res2 = validate_png_bytes(png_from_file)
            self.assertTrue(res2["ok"], res2)
            self.assertEqual((res2["width"], res2["height"]), (res["width"], res["height"]))


class TestPortIsolationAndPngChannels(unittest.TestCase):
    def test_base_port_default_methods(self):
        class MinimalPort(ChemDrawPort):
            def attach(self): return "mock"
            def ensure_document(self): return "Doc1"
            def export_cdxml(self): return ""
            def insert(self, payload, mime): raise NotImplementedError
            def bounds_of(self, group_index): return None
            def move_group(self, group_index, dx, dy): pass
            def open_file(self, path): pass

        mp = MinimalPort()
        self.assertEqual(mp.new_document(), "Doc1")
        self.assertIsNone(mp.close_document(save=False))
        with self.assertRaises(ChemDrawError):
            mp.export_png("out.png")

    def test_com_port_new_and_close_document_isolate_existing_user_doc(self):
        app = FakeApp(doc_name="UserOriginal.cdxml")
        p = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app, settle=0.0)
        try:
            p.attach()
            self.assertEqual(len(app.docs), 1)
            new_name = p.new_document()
            self.assertNotEqual(new_name, "UserOriginal.cdxml")
            self.assertEqual(len(app.docs), 2)
            p.close_document(save=False)
            self.assertEqual(len(app.docs), 1)
            self.assertEqual(app.docs[0].Name, "UserOriginal.cdxml")
            self.assertFalse(app.docs[0].closed)
            self.assertIsNone(p.fast_status()["doc_name"])
        finally:
            p.close()

    def test_com_port_export_png_channels_and_errors(self):
        valid_png = _make_sample_rgb_png(160, 120, dpi=300, draw_ink=True)
        with tempfile.TemporaryDirectory() as tmp:
            # Channel 1: SaveAs PNG
            app1 = FakeApp(save_png_bytes=valid_png)
            p1 = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app1, settle=0.0)
            try:
                p1.attach()
                p1.ensure_document()
                out1 = Path(tmp) / "sub1" / "ch_saveas.png"
                r1 = p1.export_png(str(out1), dpi=300)
                self.assertTrue(r1["ok"])
                self.assertEqual(r1["channel"], "save_as_png")
                self.assertTrue(validate_png_nonempty(out1)["ok"])
            finally:
                p1.close()

            # Channel 2: data_get("image/png") fallback when SaveAs unavailable
            app2 = FakeApp(png_data_bytes=valid_png)
            p2 = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app2, settle=0.0)
            try:
                p2.attach()
                p2.ensure_document()
                out2 = Path(tmp) / "sub2" / "ch_dataget.png"
                r2 = p2.export_png(str(out2), dpi=300)
                self.assertTrue(r2["ok"])
                self.assertEqual(r2["channel"], "data_get_png")
                self.assertTrue(validate_png_nonempty(out2)["ok"])
            finally:
                p2.close()

            # Channel 3: EMF + GDI32 300 dpi fallback, SaveAs EMF fallback, and low-res upgrade
            if sys.platform.startswith("win"):
                emf_bytes = _create_in_memory_win32_emf()
                app3 = FakeApp(save_png_bytes=valid_png, emf_data_bytes=emf_bytes)
                p3 = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app3, settle=0.0)
                try:
                    p3.attach()
                    p3.ensure_document()
                    out3 = Path(tmp) / "sub3" / "ch_emf.png"
                    r3 = p3.export_png(str(out3), dpi=300, prefer_emf_300dpi=True)
                    self.assertTrue(r3["ok"])
                    self.assertEqual(r3["channel"], "emf_gdi_data")
                    self.assertTrue(validate_png_nonempty(out3)["ok"])
                finally:
                    p3.close()

                # Channel 3b: SaveAs(.emf) -> GDI32 300 dpi when data_get returns None
                app3b = FakeApp(save_emf_bytes=emf_bytes)
                p3b = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app3b, settle=0.0)
                try:
                    p3b.attach()
                    p3b.ensure_document()
                    out3b = Path(tmp) / "sub3b" / "ch_emf_saveas.png"
                    r3b = p3b.export_png(str(out3b), dpi=300)
                    self.assertTrue(r3b["ok"])
                    self.assertEqual(r3b["channel"], "emf_gdi_saveas")
                    self.assertTrue(validate_png_nonempty(out3b)["ok"])
                finally:
                    p3b.close()

                # Low-res PNG (<300px without 300dpi pHYs) auto-upgrades to EMF 300 dpi
                low_res_png = _make_sample_rgb_png(100, 80, dpi=72, draw_ink=True)
                app3c = FakeApp(save_png_bytes=low_res_png, emf_data_bytes=emf_bytes)
                p3c = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app3c, settle=0.0)
                try:
                    p3c.attach()
                    p3c.ensure_document()
                    out3c = Path(tmp) / "sub3c" / "ch_upgrade.png"
                    r3c = p3c.export_png(str(out3c), dpi=300)
                    self.assertTrue(r3c["ok"])
                    self.assertEqual(r3c["channel"], "emf_gdi_data")
                    self.assertGreater(r3c["width"], 400)
                finally:
                    p3c.close()

            # All channels failing raises ChemDrawError
            app4 = FakeApp()
            p4 = ComPort(worker=ComWorker(timeout=2, grace=0.2), app_factory=lambda: app4, settle=0.0)
            try:
                p4.attach()
                p4.ensure_document()
                with self.assertRaises(ChemDrawError):
                    p4.export_png(str(Path(tmp) / "fail.png"), dpi=300)
            finally:
                p4.close()


class TestSmokeLiveEndToEndHeadless(unittest.TestCase):
    @staticmethod
    def _synthetic_doc_png(doc) -> bytes:
        """只有文档非空时产出有效 300 dpi PNG，空文档产出全白图（防止假绿）。"""
        return _make_sample_rgb_png(240, 160, dpi=300, draw_ink=bool(doc.groups))

    def test_full_10_case_smoke_suite_passes_with_fakeapp(self):
        app = FakeApp(doc_name="PreExistingUserDoc.cdxml", save_png_bytes=self._synthetic_doc_png)

        def _factory():
            return ComPort(worker=ComWorker(timeout=5, grace=0.2), app_factory=lambda: app, settle=0.0)

        with tempfile.TemporaryDirectory() as tmp:
            report = run_smoke_suite(out_dir=tmp, dpi=300, port_factory=_factory, keep_docs=False)
            self.assertTrue(
                report["all_passed"],
                f"Smoke suite failed: {[(c['id'], c['errors']) for c in report['cases'] if not c['passed']]}",
            )
            self.assertEqual(report["total"], 10)
            self.assertEqual(report["passed"], 10)
            self.assertEqual(report["failed"], 0)
            self.assertEqual([c["id"] for c in report["cases"]], list(ALL_CASE_IDS))

            out_dir = Path(tmp)
            self.assertTrue((out_dir / "gallery_report.json").is_file())
            self.assertTrue((out_dir / "gallery.md").is_file())

            loaded = json.loads((out_dir / "gallery_report.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["passed"], 10)
            self.assertEqual(loaded["total"], 10)
            for c in loaded["cases"]:
                expected_eff = round(c["png"]["width"] / (c["bbox"]["width"] / 72.0), 1)
                self.assertEqual(c["effective_dpi"], expected_eff, c["id"])
                self.assertEqual(c["png"]["effective_dpi"], expected_eff, c["id"])

            md_text = (out_dir / "gallery.md").read_text(encoding="utf-8")
            self.assertIn("10/10 PASS", md_text)
            self.assertIn("eff", md_text)

            for cid in ALL_CASE_IDS:
                self.assertTrue((out_dir / f"{cid}_generated.cdxml").is_file(), cid)
                self.assertTrue((out_dir / f"{cid}_live.cdxml").is_file(), cid)
                png_file = out_dir / f"{cid}.png"
                self.assertTrue(png_file.is_file(), cid)
                self.assertTrue(validate_png_nonempty(png_file)["ok"], cid)

            # 原有用户文档毫发无损，且所有临时冒烟文档均已安全关闭
            self.assertEqual(len(app.docs), 1)
            self.assertEqual(app.docs[0].Name, "PreExistingUserDoc.cdxml")
            self.assertEqual(len(app.docs[0].groups), 0)
            self.assertFalse(app.docs[0].closed)

    def test_smoke_suite_detects_blank_png_failure(self):
        blank_png = _make_sample_rgb_png(160, 120, dpi=300, draw_ink=False)
        app = FakeApp(save_png_bytes=blank_png)

        def _factory():
            return ComPort(worker=ComWorker(timeout=5, grace=0.2), app_factory=lambda: app, settle=0.0)

        with tempfile.TemporaryDirectory() as tmp:
            report = run_smoke_suite(out_dir=tmp, cases=["GF-01"], dpi=300, port_factory=_factory)
            self.assertFalse(report["all_passed"])
            self.assertEqual(report["passed"], 0)
            self.assertEqual(report["failed"], 1)
            self.assertTrue(any("PNG" in e or "export_png" in e for e in report["cases"][0]["errors"]))


if __name__ == "__main__":
    unittest.main()
