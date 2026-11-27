"""Windows 小工具（ctypes，不需要 pywin32）：找 ChemDraw 窗口、发 Escape、把窗口前置。
非 Windows 或任何失败都返回 None / False，不抛异常——这些只是辅助。"""
from __future__ import annotations
import sys

from ..model import Rect

IS_WINDOWS = sys.platform.startswith("win")
WM_KEYDOWN, WM_KEYUP, VK_ESCAPE = 0x0100, 0x0101, 0x1B


def _user32():
    import ctypes
    return ctypes, ctypes.windll.user32


def find_chemdraw_window():
    """返回 (hwnd, Rect) 或 None。取标题含 "ChemDraw" 的第一个可见顶层窗口（排除我们自己的面板）。"""
    if not IS_WINDOWS:
        return None
    try:
        ctypes, u = _user32()
        from ctypes import wintypes
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def cb(hwnd, _):
            if not u.IsWindowVisible(hwnd):
                return True
            n = u.GetWindowTextLengthW(hwnd)
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(hwnd, buf, n + 1)
            if "ChemDraw" in buf.value and "ChemChat" not in buf.value:
                rc = wintypes.RECT()
                u.GetWindowRect(hwnd, ctypes.byref(rc))
                found.append((hwnd, Rect(rc.left, rc.top, rc.right, rc.bottom)))
                return False
            return True
        u.EnumWindows(cb, 0)
        return found[0] if found else None
    except Exception:
        return None


def send_escape() -> bool:
    """给 ChemDraw 当前有焦点的控件发一个 Escape，退出文本编辑等模态状态（ChemDraw 卡在这种状态时 COM 调用会一直阻塞）。"""
    if not IS_WINDOWS:
        return False
    try:
        ctypes, u = _user32()
        from ctypes import wintypes
        hw = find_chemdraw_window()
        if not hw:
            return False
        hwnd = hw[0]
        tid = u.GetWindowThreadProcessId(hwnd, None)

        class GUITHREADINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD), ("hwndActive", wintypes.HWND),
                        ("hwndFocus", wintypes.HWND), ("hwndCapture", wintypes.HWND), ("hwndMenuOwner", wintypes.HWND),
                        ("hwndMoveSize", wintypes.HWND), ("hwndCaret", wintypes.HWND), ("rcCaret", wintypes.RECT)]
        info = GUITHREADINFO()
        info.cbSize = ctypes.sizeof(GUITHREADINFO)
        target = hwnd
        if u.GetGUIThreadInfo(tid, ctypes.byref(info)) and info.hwndFocus:
            target = info.hwndFocus
        u.PostMessageW(target, WM_KEYDOWN, VK_ESCAPE, 0)
        u.PostMessageW(target, WM_KEYUP, VK_ESCAPE, 0)
        return True
    except Exception:
        return False


def bring_to_front() -> bool:
    if not IS_WINDOWS:
        return False
    try:
        _, u = _user32()
        hw = find_chemdraw_window()
        return bool(hw and u.SetForegroundWindow(hw[0]))
    except Exception:
        return False
