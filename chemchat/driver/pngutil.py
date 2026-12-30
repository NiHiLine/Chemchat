"""纯标准库 PNG 编解码/非空校验与 Windows GDI32 EMF → 300 dpi PNG 光栅化工具。

零第三方依赖（仅使用 Python 标准库 struct / zlib / ctypes / pathlib），
严禁引入 Pillow/PIL。
"""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

DEFAULT_MIN_WIDTH = 64
DEFAULT_MIN_HEIGHT = 64
DEFAULT_MIN_NON_WHITE = 50
DEFAULT_MIN_INK_RATIO = 0.0005
DEFAULT_MAX_INK_RATIO = 0.90

_NONWHITE_BYTE_TABLE = bytes([1] * 250 + [0] * 6)

# (x0, y0, dx, dy) for Adam7 interlaced passes
_ADAM7_PASSES: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)

_COLOR_CHANNELS: dict[int, int] = {
    0: 1,  # Grayscale
    2: 3,  # Truecolor RGB
    3: 1,  # Indexed-color (PLTE)
    4: 2,  # Grayscale + Alpha
    6: 4,  # Truecolor RGBA
}

_VALID_BIT_DEPTHS: dict[int, frozenset[int]] = {
    0: frozenset({1, 2, 4, 8, 16}),
    2: frozenset({8, 16}),
    3: frozenset({1, 2, 4, 8}),
    4: frozenset({8, 16}),
    6: frozenset({8, 16}),
}


# ------------------------------------------------------------------ PNG Encoder

def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _normalize_rgb_rows(width: int, height: int, rgb_rows) -> list[bytes]:
    row_bytes_len = width * 3
    if isinstance(rgb_rows, (bytes, bytearray, memoryview)):
        raw = bytes(rgb_rows)
        expected = row_bytes_len * height
        if len(raw) != expected:
            raise ValueError(f"平铺 RGB 字节长度 {len(raw)} 与 {width}x{height}x3={expected} 不符")
        return [raw[y * row_bytes_len : (y + 1) * row_bytes_len] for y in range(height)]

    rows_out: list[bytes] = []
    for y, row in enumerate(rgb_rows):
        if isinstance(row, (bytes, bytearray, memoryview)):
            b = bytes(row)
            if len(b) != row_bytes_len:
                raise ValueError(f"第 {y} 行 RGB 长度 {len(b)} != {row_bytes_len}")
            rows_out.append(b)
        else:
            seq = list(row)
            if len(seq) == width and (width == 0 or isinstance(seq[0], (tuple, list))):
                buf = bytearray(row_bytes_len)
                idx = 0
                for px in seq:
                    buf[idx] = int(px[0]) & 0xFF
                    buf[idx + 1] = int(px[1]) & 0xFF
                    buf[idx + 2] = int(px[2]) & 0xFF
                    idx += 3
                rows_out.append(bytes(buf))
            elif len(seq) == row_bytes_len:
                rows_out.append(bytes(int(v) & 0xFF for v in seq))
            else:
                raise ValueError(f"第 {y} 行 RGB 长度 {len(seq)} 与 width={width} 不匹配")
    if len(rows_out) != height:
        raise ValueError(f"RGB 行数 {len(rows_out)} != height={height}")
    return rows_out


def encode_rgb_png(width: int, height: int, rgb_rows, *, dpi: int = 300) -> bytes:
    """将 24-bit RGB 行数据编码为带 pHYs 物理分辨率块的标准 PNG 字节流。"""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"无效 PNG 尺寸: {w}x{h}")
    norm_rows = _normalize_rgb_rows(w, h, rgb_rows)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    parts = [PNG_SIGNATURE, _png_chunk(b"IHDR", ihdr)]
    if dpi is not None and float(dpi) > 0:
        ppm = max(1, int(round(float(dpi) / 0.0254)))
        parts.append(_png_chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1)))

    raw_scanlines = b"".join(b"\x00" + r for r in norm_rows)
    compressed = zlib.compress(raw_scanlines, level=6)
    parts.append(_png_chunk(b"IDAT", compressed))
    parts.append(_png_chunk(b"IEND", b""))
    return b"".join(parts)


# ------------------------------------------------------------------ PNG Decoder & Validator

def _unfilter_scanline(ftype: int, raw_row: memoryview, prev_row: bytearray, bpp: int) -> bytearray:
    n = len(raw_row)
    if ftype == 0:
        return bytearray(raw_row)
    out = bytearray(n)
    if ftype == 1:  # Sub
        out[:bpp] = raw_row[:bpp]
        for i in range(bpp, n):
            out[i] = (raw_row[i] + out[i - bpp]) & 0xFF
        return out
    if ftype == 2:  # Up
        for i in range(n):
            out[i] = (raw_row[i] + prev_row[i]) & 0xFF
        return out
    if ftype == 3:  # Average
        for i in range(bpp):
            out[i] = (raw_row[i] + (prev_row[i] >> 1)) & 0xFF
        for i in range(bpp, n):
            out[i] = (raw_row[i] + ((out[i - bpp] + prev_row[i]) >> 1)) & 0xFF
        return out
    if ftype == 4:  # Paeth
        for i in range(bpp):
            out[i] = (raw_row[i] + prev_row[i]) & 0xFF
        for i in range(bpp, n):
            a = out[i - bpp]
            b = prev_row[i]
            c = prev_row[i - bpp]
            p = a + b - c
            pa = p - a
            if pa < 0:
                pa = -pa
            pb = p - b
            if pb < 0:
                pb = -pb
            pc = p - c
            if pc < 0:
                pc = -pc
            if pa <= pb and pa <= pc:
                pr = a
            elif pb <= pc:
                pr = b
            else:
                pr = c
            out[i] = (raw_row[i] + pr) & 0xFF
        return out
    raise ValueError(f"不支持的 PNG 滤波器类型: {ftype}")


def _bit_count(val: int) -> int:
    if hasattr(val, "bit_count"):
        return val.bit_count()
    return bin(val).count("1")


def _build_palette_nonwhite_table(palette: list[tuple[int, int, int]], trns: bytes | None) -> bytes:
    tbl = bytearray(256)
    n_pal = len(palette)
    n_trns = len(trns) if trns else 0
    for idx in range(n_pal):
        r, g, b = palette[idx]
        a = trns[idx] if idx < n_trns else 255
        if a <= 5:
            tbl[idx] = 0
            continue
        if a == 255:
            tbl[idx] = 1 if (r < 250 or g < 250 or b < 250) else 0
        else:
            inv = 255 - a
            er = (r * a + 255 * inv + 127) // 255
            eg = (g * a + 255 * inv + 127) // 255
            eb = (b * a + 255 * inv + 127) // 255
            tbl[idx] = 1 if (er < 250 or eg < 250 or eb < 250) else 0
    return bytes(tbl)


def _unpack_subbyte_values(row: bytearray | bytes, width: int, bit_depth: int) -> list[int]:
    out: list[int] = []
    mask = (1 << bit_depth) - 1
    per_byte = 8 // bit_depth
    for b in row:
        for shift in range(8 - bit_depth, -1, -bit_depth):
            out.append((b >> shift) & mask)
            if len(out) == width:
                return out
    return out[:width]


def _count_non_white_row(
    row: bytearray,
    width: int,
    color_type: int,
    bit_depth: int,
    pal_table: bytes | None,
    trns: bytes | None,
) -> int:
    tr = _NONWHITE_BYTE_TABLE

    if color_type == 2:  # RGB
        if bit_depth == 8:
            if trns and len(trns) >= 6:
                kr = trns[1]
                kg = trns[3]
                kb = trns[5]
                cnt = 0
                for i in range(0, width * 3, 3):
                    r, g, b = row[i], row[i + 1], row[i + 2]
                    if r == kr and g == kg and b == kb:
                        continue
                    if r < 250 or g < 250 or b < 250:
                        cnt += 1
                return cnt
            mr = bytes(row[0::3]).translate(tr)
            mg = bytes(row[1::3]).translate(tr)
            mb = bytes(row[2::3]).translate(tr)
            mask = int.from_bytes(mr, "little") | int.from_bytes(mg, "little") | int.from_bytes(mb, "little")
            return _bit_count(mask)
        # 16-bit RGB
        if trns and len(trns) >= 6:
            kr, kg, kb = struct.unpack(">HHH", trns[:6])
            cnt = 0
            for i in range(0, width * 6, 6):
                r16 = (row[i] << 8) | row[i + 1]
                g16 = (row[i + 2] << 8) | row[i + 3]
                b16 = (row[i + 4] << 8) | row[i + 5]
                if r16 == kr and g16 == kg and b16 == kb:
                    continue
                if row[i] < 250 or row[i + 2] < 250 or row[i + 4] < 250:
                    cnt += 1
            return cnt
        mr = bytes(row[0::6]).translate(tr)
        mg = bytes(row[2::6]).translate(tr)
        mb = bytes(row[4::6]).translate(tr)
        mask = int.from_bytes(mr, "little") | int.from_bytes(mg, "little") | int.from_bytes(mb, "little")
        return _bit_count(mask)

    if color_type == 6:  # RGBA
        if bit_depth == 8:
            as_ = bytes(row[3::4])
            if as_ == b"\xff" * width:
                mr = bytes(row[0::4]).translate(tr)
                mg = bytes(row[1::4]).translate(tr)
                mb = bytes(row[2::4]).translate(tr)
                mask = int.from_bytes(mr, "little") | int.from_bytes(mg, "little") | int.from_bytes(mb, "little")
                return _bit_count(mask)
            if as_ == b"\x00" * width:
                return 0
            cnt = 0
            for i in range(0, width * 4, 4):
                a = row[i + 3]
                if a <= 5:
                    continue
                if (255 - row[i]) * a > 1402 or (255 - row[i + 1]) * a > 1402 or (255 - row[i + 2]) * a > 1402:
                    cnt += 1
            return cnt
        # 16-bit RGBA (use high bytes)
        cnt = 0
        for i in range(0, width * 8, 8):
            a = row[i + 6]
            if a <= 5:
                continue
            if (255 - row[i]) * a > 1402 or (255 - row[i + 2]) * a > 1402 or (255 - row[i + 4]) * a > 1402:
                cnt += 1
        return cnt

    if color_type == 0:  # Grayscale
        if bit_depth == 8:
            if trns and len(trns) >= 2:
                kg = trns[1]
                return sum(1 for g in row[:width] if g != kg and g < 250)
            return bytes(row[:width]).translate(tr).count(1)
        if bit_depth == 16:
            if trns and len(trns) >= 2:
                kg = struct.unpack(">H", trns[:2])[0]
                cnt = 0
                for i in range(0, width * 2, 2):
                    g16 = (row[i] << 8) | row[i + 1]
                    if g16 != kg and row[i] < 250:
                        cnt += 1
                return cnt
            return bytes(row[0::2]).translate(tr).count(1)
        # 1 / 2 / 4-bit grayscale
        max_v = (1 << bit_depth) - 1
        kg = struct.unpack(">H", trns[:2])[0] if (trns and len(trns) >= 2) else -1
        vals = _unpack_subbyte_values(row, width, bit_depth)
        return sum(1 for v in vals if v != kg and ((v * 255) // max_v) < 250)

    if color_type == 4:  # Grayscale + Alpha
        if bit_depth == 8:
            as_ = bytes(row[1::2])
            if as_ == b"\xff" * width:
                return bytes(row[0::2]).translate(tr).count(1)
            if as_ == b"\x00" * width:
                return 0
            cnt = 0
            for i in range(0, width * 2, 2):
                a = row[i + 1]
                if a <= 5:
                    continue
                if (255 - row[i]) * a > 1402:
                    cnt += 1
            return cnt
        # 16-bit Gray + Alpha
        cnt = 0
        for i in range(0, width * 4, 4):
            a = row[i + 2]
            if a <= 5:
                continue
            if (255 - row[i]) * a > 1402:
                cnt += 1
        return cnt

    if color_type == 3:  # Indexed palette
        if pal_table is None:
            raise ValueError("索引色彩 PNG 缺少 PLTE 调色板块")
        if bit_depth == 8:
            return bytes(row[:width]).translate(pal_table).count(1)
        vals = _unpack_subbyte_values(row, width, bit_depth)
        return sum(pal_table[v] for v in vals)

    raise ValueError(f"不支持的 PNG color_type={color_type}")


def _fail_result(error: str, **extra) -> dict:
    res = {
        "ok": False,
        "width": 0,
        "height": 0,
        "dpi_x": None,
        "dpi_y": None,
        "non_white_pixels": 0,
        "total_pixels": 0,
        "ink_ratio": 0.0,
        "error": error,
    }
    res.update(extra)
    return res


def validate_png_bytes(
    data: bytes,
    *,
    min_width: int = DEFAULT_MIN_WIDTH,
    min_height: int = DEFAULT_MIN_HEIGHT,
    min_non_white: int = DEFAULT_MIN_NON_WHITE,
    min_ink_ratio: float = DEFAULT_MIN_INK_RATIO,
    max_ink_ratio: float = DEFAULT_MAX_INK_RATIO,
) -> dict:
    """完整解析并校验 PNG 字节流（魔数/CRC/IHDR/pHYs/PLTE/IDAT/5种Filter/非空像素门禁）。"""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return _fail_result("PNG 数据必须为字节流")
    raw = bytes(data)
    if len(raw) < 33 or not raw.startswith(PNG_SIGNATURE):
        return _fail_result("缺少合法 PNG 文件头魔数")

    pos = 8
    ihdr_seen = False
    iend_seen = False
    width = height = bit_depth = color_type = compression = filter_method = interlace = 0
    dpi_x: float | None = None
    dpi_y: float | None = None
    palette: list[tuple[int, int, int]] | None = None
    trns: bytes | None = None
    idat_parts: list[bytes] = []

    total_len = len(raw)
    while pos < total_len:
        if pos + 12 > total_len:
            return _fail_result("PNG 块长度被截断")
        chunk_len = struct.unpack(">I", raw[pos : pos + 4])[0]
        chunk_type = raw[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + chunk_len
        crc_end = data_end + 4
        if crc_end > total_len:
            return _fail_result(f"PNG 块 {chunk_type!r} 数据越界")
        chunk_data = raw[data_start:data_end]
        expected_crc = struct.unpack(">I", raw[data_end:crc_end])[0]
        actual_crc = zlib.crc32(chunk_data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            return _fail_result(f"PNG 块 {chunk_type.decode('ascii', 'replace')} CRC 校验失败")
        pos = crc_end

        if not ihdr_seen:
            if chunk_type != b"IHDR" or chunk_len != 13:
                return _fail_result("PNG 首个数据块必须为 13 字节 IHDR")
            width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            ihdr_seen = True
            if width <= 0 or height <= 0:
                return _fail_result(f"PNG IHDR 尺寸非法: {width}x{height}")
            if color_type not in _COLOR_CHANNELS:
                return _fail_result(f"不支持的 PNG 色彩类型: {color_type}")
            if bit_depth not in _VALID_BIT_DEPTHS[color_type]:
                return _fail_result(f"PNG color_type={color_type} 不支持 bit_depth={bit_depth}")
            if compression != 0 or filter_method != 0 or interlace not in (0, 1):
                return _fail_result(
                    f"PNG IHDR 参数非法: comp={compression}, filter={filter_method}, interlace={interlace}"
                )
        elif chunk_type == b"pHYs":
            if chunk_len == 9:
                ppu_x, ppu_y, unit = struct.unpack(">IIB", chunk_data)
                if unit == 1 and ppu_x > 0 and ppu_y > 0:
                    dpi_x = round(ppu_x * 0.0254, 2)
                    dpi_y = round(ppu_y * 0.0254, 2)
        elif chunk_type == b"PLTE":
            if chunk_len == 0 or (chunk_len % 3) != 0:
                return _fail_result(f"PNG PLTE 块长度非法: {chunk_len}")
            palette = [
                (chunk_data[i], chunk_data[i + 1], chunk_data[i + 2])
                for i in range(0, chunk_len, 3)
            ]
        elif chunk_type == b"tRNS":
            trns = chunk_data
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            iend_seen = True
            break

    if not ihdr_seen:
        return _fail_result("PNG 缺少 IHDR 块")
    if not iend_seen:
        return _fail_result("PNG 缺少 IEND 结束块")
    if not idat_parts:
        return _fail_result("PNG 缺少 IDAT 像素数据块")
    if color_type == 3 and not palette:
        return _fail_result("索引色彩 PNG 缺少 PLTE 调色板块")

    try:
        decompressed = zlib.decompress(b"".join(idat_parts))
    except zlib.error as e:
        return _fail_result(f"PNG IDAT zlib 解压失败: {e}", width=width, height=height, dpi_x=dpi_x, dpi_y=dpi_y)

    channels = _COLOR_CHANNELS[color_type]
    bpp = max(1, (channels * bit_depth + 7) // 8)
    pal_table = _build_palette_nonwhite_table(palette, trns) if (color_type == 3 and palette) else None

    mv = memoryview(decompressed)
    non_white = 0
    total_pixels = width * height

    try:
        if interlace == 0:
            stride = (width * channels * bit_depth + 7) // 8
            expected_bytes = height * (1 + stride)
            if len(mv) != expected_bytes:
                return _fail_result(
                    f"PNG 解压长度 {len(mv)} != 预期 {expected_bytes}",
                    width=width,
                    height=height,
                    dpi_x=dpi_x,
                    dpi_y=dpi_y,
                    total_pixels=total_pixels,
                )
            prev_row = bytearray(stride)
            off = 0
            for _ in range(height):
                ftype = mv[off]
                raw_row = mv[off + 1 : off + 1 + stride]
                off += 1 + stride
                recon = _unfilter_scanline(ftype, raw_row, prev_row, bpp)
                non_white += _count_non_white_row(recon, width, color_type, bit_depth, pal_table, trns)
                prev_row = recon
        else:
            off = 0
            for x0, y0, dx, dy in _ADAM7_PASSES:
                pw = (width - x0 + dx - 1) // dx
                ph = (height - y0 + dy - 1) // dy
                if pw <= 0 or ph <= 0:
                    continue
                stride = (pw * channels * bit_depth + 7) // 8
                need = ph * (1 + stride)
                if off + need > len(mv):
                    return _fail_result(
                        "PNG Adam7 解压数据长度不足",
                        width=width,
                        height=height,
                        dpi_x=dpi_x,
                        dpi_y=dpi_y,
                        total_pixels=total_pixels,
                    )
                prev_row = bytearray(stride)
                for _ in range(ph):
                    ftype = mv[off]
                    raw_row = mv[off + 1 : off + 1 + stride]
                    off += 1 + stride
                    recon = _unfilter_scanline(ftype, raw_row, prev_row, bpp)
                    non_white += _count_non_white_row(recon, pw, color_type, bit_depth, pal_table, trns)
                    prev_row = recon
            if off != len(mv):
                return _fail_result(
                    f"PNG Adam7 解压尾部多余字节 ({off} != {len(mv)})",
                    width=width,
                    height=height,
                    dpi_x=dpi_x,
                    dpi_y=dpi_y,
                    total_pixels=total_pixels,
                )
    except ValueError as e:
        return _fail_result(str(e), width=width, height=height, dpi_x=dpi_x, dpi_y=dpi_y, total_pixels=total_pixels)

    ink_ratio = (non_white / total_pixels) if total_pixels > 0 else 0.0
    errors: list[str] = []
    if width < min_width or height < min_height:
        errors.append(f"尺寸 {width}x{height} 小于门禁 {min_width}x{min_height}")
    if non_white < min_non_white:
        errors.append(f"非白像素 {non_white} < {min_non_white}（疑似空白图）")
    if ink_ratio < min_ink_ratio:
        errors.append(f"墨迹占比 {ink_ratio:.6f} < {min_ink_ratio}（画面过空）")
    elif ink_ratio > max_ink_ratio:
        errors.append(f"墨迹占比 {ink_ratio:.6f} > {max_ink_ratio}（疑似纯黑/反转图）")

    return {
        "ok": len(errors) == 0,
        "width": width,
        "height": height,
        "dpi_x": dpi_x,
        "dpi_y": dpi_y,
        "non_white_pixels": non_white,
        "total_pixels": total_pixels,
        "ink_ratio": round(ink_ratio, 6),
        "error": "; ".join(errors),
    }


def validate_png_nonempty(png_path: Path | str) -> dict:
    """读取磁盘 PNG 文件并执行完整标准库解包与非空像素硬门禁校验。"""
    p = Path(png_path)
    if not p.is_file():
        return _fail_result(f"PNG 文件不存在: {p}")
    try:
        raw = p.read_bytes()
    except OSError as e:
        return _fail_result(f"无法读取 PNG 文件: {e}")
    return validate_png_bytes(raw)


# ------------------------------------------------------------------ Win32 GDI32 EMF -> 300 dpi PNG

_GDI_CACHE = None


def _gdi_libs():
    global _GDI_CACHE
    if not sys.platform.startswith("win"):
        raise RuntimeError("GDI32 EMF 光栅化仅支持 Windows 平台")
    if _GDI_CACHE is not None:
        return _GDI_CACHE

    import ctypes
    from ctypes import wintypes

    class RECTL(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    class SIZEL(ctypes.Structure):
        _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]

    class ENHMETAHEADER(ctypes.Structure):
        _fields_ = [
            ("iType", wintypes.DWORD),
            ("nSize", wintypes.DWORD),
            ("rclBounds", RECTL),
            ("rclFrame", RECTL),
            ("dSignature", wintypes.DWORD),
            ("nVersion", wintypes.DWORD),
            ("nBytes", wintypes.DWORD),
            ("nRecords", wintypes.DWORD),
            ("nHandles", wintypes.WORD),
            ("sReserved", wintypes.WORD),
            ("nDescription", wintypes.DWORD),
            ("offDescription", wintypes.DWORD),
            ("nPalEntries", wintypes.DWORD),
            ("szlDevice", SIZEL),
            ("szlMillimeters", SIZEL),
            ("cbPixelFormat", wintypes.DWORD),
            ("offPixelFormat", wintypes.DWORD),
            ("bOpenGL", wintypes.DWORD),
            ("szlMicrometers", SIZEL),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    HENHMETAFILE = wintypes.HANDLE
    HBITMAP = wintypes.HANDLE
    HGDIOBJ = wintypes.HANDLE
    HDC = wintypes.HDC

    gdi32.SetEnhMetaFileBits.argtypes = [wintypes.UINT, ctypes.c_void_p]
    gdi32.SetEnhMetaFileBits.restype = HENHMETAFILE
    gdi32.GetEnhMetaFileW.argtypes = [wintypes.LPCWSTR]
    gdi32.GetEnhMetaFileW.restype = HENHMETAFILE
    gdi32.DeleteEnhMetaFile.argtypes = [HENHMETAFILE]
    gdi32.DeleteEnhMetaFile.restype = wintypes.BOOL
    gdi32.GetEnhMetaFileHeader.argtypes = [HENHMETAFILE, wintypes.UINT, ctypes.POINTER(ENHMETAHEADER)]
    gdi32.GetEnhMetaFileHeader.restype = wintypes.UINT
    gdi32.CreateCompatibleDC.argtypes = [HDC]
    gdi32.CreateCompatibleDC.restype = HDC
    gdi32.DeleteDC.argtypes = [HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.CreateDIBSection.argtypes = [
        HDC,
        ctypes.c_void_p,
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    gdi32.CreateDIBSection.restype = HBITMAP
    gdi32.SelectObject.argtypes = [HDC, HGDIOBJ]
    gdi32.SelectObject.restype = HGDIOBJ
    gdi32.DeleteObject.argtypes = [HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.PlayEnhMetaFile.argtypes = [HDC, HENHMETAFILE, ctypes.POINTER(wintypes.RECT)]
    gdi32.PlayEnhMetaFile.restype = wintypes.BOOL
    gdi32.SetStretchBltMode.argtypes = [HDC, ctypes.c_int]
    gdi32.SetStretchBltMode.restype = ctypes.c_int
    gdi32.SetBrushOrgEx.argtypes = [HDC, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    gdi32.SetBrushOrgEx.restype = wintypes.BOOL
    gdi32.StretchBlt.argtypes = [
        HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.DWORD,
    ]
    gdi32.StretchBlt.restype = wintypes.BOOL
    gdi32.SetBkMode.argtypes = [HDC, ctypes.c_int]
    gdi32.SetBkMode.restype = ctypes.c_int
    gdi32.GdiFlush.argtypes = []
    gdi32.GdiFlush.restype = wintypes.BOOL

    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, HDC]
    user32.ReleaseDC.restype = ctypes.c_int

    _GDI_CACHE = (ctypes, wintypes, gdi32, user32, ENHMETAHEADER, BITMAPINFOHEADER)
    return _GDI_CACHE


def _rasterize_hemf_to_png(hemf, *, dpi: int = 300, max_dim: int = 6000) -> bytes:
    ctypes, wintypes, gdi32, user32, ENHMETAHEADER, BITMAPINFOHEADER = _gdi_libs()

    hdr = ENHMETAHEADER()
    if not gdi32.GetEnhMetaFileHeader(hemf, ctypes.sizeof(hdr), ctypes.byref(hdr)):
        raise RuntimeError("GetEnhMetaFileHeader 读取 EMF 头失败")

    frame_w_mm = (hdr.rclFrame.right - hdr.rclFrame.left) / 100.0
    frame_h_mm = (hdr.rclFrame.bottom - hdr.rclFrame.top) / 100.0
    eff_dpi = max(72.0, float(dpi))

    if frame_w_mm > 0.1 and frame_h_mm > 0.1:
        px_w = int(round((frame_w_mm / 25.4) * eff_dpi))
        px_h = int(round((frame_h_mm / 25.4) * eff_dpi))
    else:
        bnd_w = max(1, hdr.rclBounds.right - hdr.rclBounds.left)
        bnd_h = max(1, hdr.rclBounds.bottom - hdr.rclBounds.top)
        scale = eff_dpi / 96.0
        px_w = int(round(bnd_w * scale))
        px_h = int(round(bnd_h * scale))

    px_w = max(64, px_w)
    px_h = max(64, px_h)
    pad = max(8, int(round(eff_dpi * 0.08)))
    total_w = px_w + 2 * pad
    total_h = px_h + 2 * pad
    if max(total_w, total_h) > max_dim:
        shrink = max_dim / float(max(total_w, total_h))
        px_w = max(64, int(round(px_w * shrink)))
        px_h = max(64, int(round(px_h * shrink)))
        pad = max(4, int(round(pad * shrink)))
        total_w = px_w + 2 * pad
        total_h = px_h + 2 * pad

    screen_dc = user32.GetDC(None)
    mem_dc = gdi32.CreateCompatibleDC(screen_dc)
    hi_dc = None
    # 3× 超采样 + HALFTONE 下采样实现纯 GDI32 抗锯齿（超大图自动降级 2×/1× 防内存峰值）
    ss = 3
    while ss > 1 and max(total_w * ss, total_h * ss) > 8192:
        ss -= 1
    if ss > 1:
        hi_dc = gdi32.CreateCompatibleDC(screen_dc)
    if screen_dc:
        user32.ReleaseDC(None, screen_dc)
    if not mem_dc:
        if hi_dc:
            gdi32.DeleteDC(hi_dc)
        raise RuntimeError("CreateCompatibleDC 失败")
    if not hi_dc:
        ss = 1

    hbmp = None
    old_bmp = None
    hi_bmp = None
    old_hi_bmp = None
    try:
        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = total_w
        bmi.biHeight = -total_h  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0  # BI_RGB
        ppm = max(1, int(round(eff_dpi / 0.0254)))
        bmi.biXPelsPerMeter = ppm
        bmi.biYPelsPerMeter = ppm

        bits_ptr = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(mem_dc, ctypes.byref(bmi), 0, ctypes.byref(bits_ptr), None, 0)
        if not hbmp or not bits_ptr.value:
            raise RuntimeError("CreateDIBSection 创建白底 DIB 位图失败")

        old_bmp = gdi32.SelectObject(mem_dc, hbmp)
        buf_size = total_w * total_h * 4
        ctypes.memset(bits_ptr, 0xFF, buf_size)  # 纯白背景
        gdi32.SetStretchBltMode(mem_dc, 4)       # HALFTONE
        gdi32.SetBrushOrgEx(mem_dc, 0, 0, None)
        gdi32.SetBkMode(mem_dc, 1)               # TRANSPARENT

        if ss > 1 and hi_dc:
            hi_w, hi_h = total_w * ss, total_h * ss
            hi_bmi = BITMAPINFOHEADER()
            hi_bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            hi_bmi.biWidth = hi_w
            hi_bmi.biHeight = -hi_h
            hi_bmi.biPlanes = 1
            hi_bmi.biBitCount = 32
            hi_bmi.biCompression = 0
            hi_ppm = max(1, int(round((eff_dpi * ss) / 0.0254)))
            hi_bmi.biXPelsPerMeter = hi_ppm
            hi_bmi.biYPelsPerMeter = hi_ppm
            hi_bits_ptr = ctypes.c_void_p()
            hi_bmp = gdi32.CreateDIBSection(hi_dc, ctypes.byref(hi_bmi), 0, ctypes.byref(hi_bits_ptr), None, 0)
            if hi_bmp and hi_bits_ptr.value:
                old_hi_bmp = gdi32.SelectObject(hi_dc, hi_bmp)
                ctypes.memset(hi_bits_ptr, 0xFF, hi_w * hi_h * 4)
                gdi32.SetStretchBltMode(hi_dc, 4)
                gdi32.SetBkMode(hi_dc, 1)
                play_rc = wintypes.RECT(pad * ss, pad * ss, (pad + px_w) * ss, (pad + px_h) * ss)
                ok = gdi32.PlayEnhMetaFile(hi_dc, hemf, ctypes.byref(play_rc))
                gdi32.GdiFlush()
                if not ok:
                    raise RuntimeError("PlayEnhMetaFile 渲染 EMF 失败")
                gdi32.StretchBlt(
                    mem_dc, 0, 0, total_w, total_h,
                    hi_dc, 0, 0, hi_w, hi_h,
                    0x00CC0020,  # SRCCOPY
                )
                gdi32.GdiFlush()
            else:
                ss = 1

        if ss == 1:
            play_rc = wintypes.RECT(pad, pad, pad + px_w, pad + px_h)
            ok = gdi32.PlayEnhMetaFile(mem_dc, hemf, ctypes.byref(play_rc))
            gdi32.GdiFlush()
            if not ok:
                raise RuntimeError("PlayEnhMetaFile 渲染 EMF 失败")

        raw_bgra = ctypes.string_at(bits_ptr, buf_size)
        row_bgra_len = total_w * 4
        row_rgb_len = total_w * 3
        rgb_rows: list[bytes] = []
        mv = memoryview(raw_bgra)
        for y in range(total_h):
            bgra_row = mv[y * row_bgra_len : (y + 1) * row_bgra_len]
            rgb = bytearray(row_rgb_len)
            rgb[0::3] = bgra_row[2::4]  # R
            rgb[1::3] = bgra_row[1::4]  # G
            rgb[2::3] = bgra_row[0::4]  # B
            rgb_rows.append(bytes(rgb))
        return encode_rgb_png(total_w, total_h, rgb_rows, dpi=int(round(eff_dpi)))
    finally:
        if old_hi_bmp and hi_dc:
            gdi32.SelectObject(hi_dc, old_hi_bmp)
        if hi_bmp:
            gdi32.DeleteObject(hi_bmp)
        if hi_dc:
            gdi32.DeleteDC(hi_dc)
        if old_bmp:
            gdi32.SelectObject(mem_dc, old_bmp)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(mem_dc)


def rasterize_emf_bytes_to_png(emf_bytes: bytes, *, dpi: int = 300) -> bytes:
    """将内存中的 EMF 字节流通过 Windows GDI32 光栅化为带 300 dpi pHYs 块的白底 RGB PNG。"""
    if not emf_bytes:
        raise ValueError("EMF 字节流为空")
    ctypes, _, gdi32, _, _, _ = _gdi_libs()
    raw = bytes(emf_bytes)
    buf = ctypes.create_string_buffer(raw, len(raw))
    hemf = gdi32.SetEnhMetaFileBits(len(raw), buf)
    if not hemf:
        raise RuntimeError("SetEnhMetaFileBits 无法解析 EMF 字节流")
    try:
        return _rasterize_hemf_to_png(hemf, dpi=dpi)
    finally:
        gdi32.DeleteEnhMetaFile(hemf)


def rasterize_emf_file_to_png(emf_path: str | Path, *, dpi: int = 300) -> bytes:
    """将磁盘上的 EMF 文件通过 Windows GDI32 光栅化为带 300 dpi pHYs 块的白底 RGB PNG。"""
    path_str = os.path.abspath(str(emf_path))
    if not os.path.isfile(path_str):
        raise FileNotFoundError(f"EMF 文件不存在: {path_str}")
    _, _, gdi32, _, _, _ = _gdi_libs()
    hemf = gdi32.GetEnhMetaFileW(path_str)
    if not hemf:
        raise RuntimeError(f"GetEnhMetaFileW 无法打开 EMF 文件: {path_str}")
    try:
        return _rasterize_hemf_to_png(hemf, dpi=dpi)
    finally:
        gdi32.DeleteEnhMetaFile(hemf)


# ------------------------------------------------------------------ 3-Tier COM Document PNG Export

def _as_bytes(v) -> bytes:
    if v is None:
        return b""
    if isinstance(v, memoryview):
        return v.tobytes()
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    return b""


def export_doc_png(
    doc,
    abs_path: str,
    *,
    dpi: int = 300,
    prefer_emf_300dpi: bool = False,
    data_get_fn,
    is_dead_proxy_fn,
) -> dict:
    """在 STA 线程内按多级通道将 ChemDraw Document 导出为校验通过的 PNG 文件。

    通道：
      - save_as_png: doc.SaveAs(abs_path) / doc.SaveAs(abs_path, 'image/png')
      - data_get_png: data_get(doc.Objects, 'image/png')
      - emf_gdi: data_get('image/x-emf') 或 SaveAs('.emf') + Win32 GDI32 300 dpi 光栅化
    """
    target_dpi = max(72, int(dpi))
    updated_doc_name = ""

    def _try_save_as_png() -> tuple[bytes | None, dict | None, str]:
        nonlocal updated_doc_name
        if not hasattr(doc, "SaveAs"):
            return None, None, "no SaveAs"
        last_err = "SaveAs 未生成有效 PNG"
        for call_args in ((abs_path,), (abs_path, "image/png")):
            try:
                doc.SaveAs(*call_args)
            except Exception as e:                                   # noqa: BLE001
                if is_dead_proxy_fn(e):
                    raise
                last_err = f"SaveAs({len(call_args)}): {type(e).__name__}: {e}"
                continue
            try:
                cur_name = str(getattr(doc, "Name", "") or "")
                if cur_name:
                    updated_doc_name = cur_name
            except Exception:                                        # noqa: BLE001
                pass
            if os.path.isfile(abs_path):
                try:
                    with open(abs_path, "rb") as fh:
                        raw = fh.read()
                except OSError as e:
                    last_err = f"read PNG failed: {e}"
                    continue
                if raw.startswith(PNG_SIGNATURE):
                    info = validate_png_bytes(raw)
                    if info["ok"]:
                        return raw, info, ""
                    last_err = f"SaveAs PNG 校验未通过: {info['error']}"
        return None, None, last_err

    def _try_data_get_png() -> tuple[bytes | None, dict | None, str]:
        try:
            raw = _as_bytes(data_get_fn(doc.Objects, "image/png"))
        except Exception as e:                                       # noqa: BLE001
            if is_dead_proxy_fn(e):
                raise
            return None, None, f"data_get(image/png): {type(e).__name__}: {e}"
        if not raw or not raw.startswith(PNG_SIGNATURE):
            return None, None, "data_get(image/png) 返回空或非 PNG"
        info = validate_png_bytes(raw)
        if not info["ok"]:
            return None, None, f"data_get(image/png) 校验未通过: {info['error']}"
        return raw, info, ""

    def _try_emf_gdi() -> tuple[bytes | None, dict | None, str, str]:
        errs: list[str] = []
        try:
            emf_raw = _as_bytes(data_get_fn(doc.Objects, "image/x-emf"))
        except Exception as e:                                       # noqa: BLE001
            if is_dead_proxy_fn(e):
                raise
            emf_raw = b""
            errs.append(f"data_get(image/x-emf): {type(e).__name__}: {e}")
        if emf_raw:
            try:
                png_raw = rasterize_emf_bytes_to_png(emf_raw, dpi=target_dpi)
                info = validate_png_bytes(png_raw)
                if info["ok"]:
                    return png_raw, info, "emf_gdi_data", ""
                errs.append(f"emf_gdi_data 校验未通过: {info['error']}")
            except Exception as e:                                   # noqa: BLE001
                errs.append(f"emf_gdi_data: {type(e).__name__}: {e}")

        if hasattr(doc, "SaveAs"):
            emf_path = os.path.splitext(abs_path)[0] + ".emf"
            for call_args in ((emf_path,), (emf_path, "image/x-emf")):
                try:
                    doc.SaveAs(*call_args)
                except Exception as e:                               # noqa: BLE001
                    if is_dead_proxy_fn(e):
                        raise
                    errs.append(f"SaveAs(emf,{len(call_args)}): {type(e).__name__}: {e}")
                    continue
                if os.path.isfile(emf_path) and os.path.getsize(emf_path) > 0:
                    try:
                        png_raw = rasterize_emf_file_to_png(emf_path, dpi=target_dpi)
                        info = validate_png_bytes(png_raw)
                        if info["ok"]:
                            return png_raw, info, "emf_gdi_saveas", ""
                        errs.append(f"emf_gdi_saveas 校验未通过: {info['error']}")
                    except Exception as e:                           # noqa: BLE001
                        errs.append(f"emf_gdi_saveas: {type(e).__name__}: {e}")
        return None, None, "", "; ".join(errs) or "EMF 通道不可用"

    def _is_low_res(info: dict) -> bool:
        if target_dpi < 200:
            return False
        dx = info.get("dpi_x")
        if dx is not None and float(dx) >= target_dpi * 0.85:
            return False
        return max(int(info.get("width", 0)), int(info.get("height", 0))) < 300

    errors: list[str] = []
    fallback: tuple[bytes, dict, str] | None = None
    order = (
        ("emf_gdi", "save_as_png", "data_get_png")
        if prefer_emf_300dpi
        else ("save_as_png", "data_get_png", "emf_gdi")
    )

    for ch in order:
        if ch == "save_as_png":
            raw, info, err = _try_save_as_png()
            ch_name = "save_as_png"
        elif ch == "data_get_png":
            raw, info, err = _try_data_get_png()
            ch_name = "data_get_png"
        else:
            raw, info, ch_name, err = _try_emf_gdi()

        if raw is not None and info is not None:
            if ch != "emf_gdi" and not prefer_emf_300dpi and _is_low_res(info):
                if fallback is None:
                    fallback = (raw, info, ch_name)
                continue
            with open(abs_path, "wb") as fh:
                fh.write(raw)
            return {
                "ok": True,
                "path": abs_path,
                "channel": ch_name,
                "dpi": target_dpi,
                "width": info["width"],
                "height": info["height"],
                "dpi_x": info["dpi_x"],
                "dpi_y": info["dpi_y"],
                "doc_name": updated_doc_name,
            }
        if err:
            errors.append(f"{ch}: {err}")

    if fallback is not None:
        raw, info, ch_name = fallback
        with open(abs_path, "wb") as fh:
            fh.write(raw)
        return {
            "ok": True,
            "path": abs_path,
            "channel": ch_name,
            "dpi": target_dpi,
            "width": info["width"],
            "height": info["height"],
            "dpi_x": info["dpi_x"],
            "dpi_y": info["dpi_y"],
            "doc_name": updated_doc_name,
        }

    return {"ok": False, "path": abs_path, "error": "; ".join(errors) or "所有通道均失败"}

