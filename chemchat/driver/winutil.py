"""Windows 小工具（ctypes，不需要 pywin32/psutil）：找 ChemDraw 窗口、进程探活/强杀、发 Escape、把窗口前置。
非 Windows 或任何失败都返回 None / False，不抛异常——这些只是辅助。"""
from __future__ import annotations
import sys

from ..model import Rect

IS_WINDOWS = sys.platform.startswith("win")
CHEMDRAW_WINDOW_CLASS = "CSWFrame"

WM_KEYDOWN, WM_KEYUP, VK_ESCAPE = 0x0100, 0x0101, 0x1B
SW_RESTORE = 9

PROCESS_TERMINATE = 0x0001
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259
ERROR_ACCESS_DENIED = 5

_K32_CACHE = None


def _user32():
    import ctypes
    return ctypes, ctypes.windll.user32


def _kernel32():
    global _K32_CACHE
    import ctypes
    from ctypes import wintypes

    if _K32_CACHE is None:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.TerminateProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        k32.GetCurrentThreadId.argtypes = []
        k32.GetCurrentThreadId.restype = wintypes.DWORD
        _K32_CACHE = k32
    return ctypes, _K32_CACHE


def _as_hwnd(ctypes_mod, hwnd: int):
    from ctypes import wintypes
    return wintypes.HWND(int(hwnd))


def _window_rect(ctypes_mod, u, hwnd: int) -> Rect:
    from ctypes import wintypes
    rc = wintypes.RECT()
    u.GetWindowRect(_as_hwnd(ctypes_mod, hwnd), ctypes_mod.byref(rc))
    return Rect(rc.left, rc.top, rc.right, rc.bottom)


def find_chemdraw_window(preferred_hwnd: int | None = None):
    """返回 (hwnd, Rect) 或 None。
    若提供有效且可见的 preferred_hwnd 则直接返回；
    否则优先匹配窗口类名 CSWFrame，未命中再兜底匹配标题含 "ChemDraw" 且不含 "ChemChat" 的可见顶层窗口。
    """
    if not IS_WINDOWS:
        return None
    try:
        ctypes, u = _user32()
        from ctypes import wintypes

        if preferred_hwnd:
            ph = _as_hwnd(ctypes, preferred_hwnd)
            if u.IsWindow(ph) and u.IsWindowVisible(ph):
                return (int(preferred_hwnd), _window_rect(ctypes, u, int(preferred_hwnd)))

        class_matches = []
        title_matches = []
        cls_buf = ctypes.create_unicode_buffer(256)

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def cb(hwnd, _):
            if not u.IsWindowVisible(hwnd):
                return True
            try:
                clen = u.GetClassNameW(hwnd, cls_buf, 256)
                if clen > 0 and cls_buf.value == CHEMDRAW_WINDOW_CLASS:
                    rc = wintypes.RECT()
                    u.GetWindowRect(hwnd, ctypes.byref(rc))
                    class_matches.append((int(hwnd), Rect(rc.left, rc.top, rc.right, rc.bottom)))
                    return False
            except Exception:
                pass
            n = u.GetWindowTextLengthW(hwnd)
            if n <= 0:
                return True
            buf = ctypes.create_unicode_buffer(n + 1)
            u.GetWindowTextW(hwnd, buf, n + 1)
            if "ChemDraw" in buf.value and "ChemChat" not in buf.value:
                rc = wintypes.RECT()
                u.GetWindowRect(hwnd, ctypes.byref(rc))
                title_matches.append((int(hwnd), Rect(rc.left, rc.top, rc.right, rc.bottom)))
            return True

        u.EnumWindows(cb, 0)
        if class_matches:
            return class_matches[0]
        if title_matches:
            return title_matches[0]
        return None
    except Exception:
        return None


def window_pid(hwnd: int | None) -> int | None:
    """获取指定窗口所属进程 PID；非 Windows 或失败返回 None。"""
    if not IS_WINDOWS or not hwnd:
        return None
    try:
        ctypes, u = _user32()
        from ctypes import wintypes

        pid = wintypes.DWORD(0)
        u.GetWindowThreadProcessId(_as_hwnd(ctypes, hwnd), ctypes.byref(pid))
        return int(pid.value) if pid.value > 0 else None
    except Exception:
        return None


def is_pid_alive(pid: int | None) -> bool:
    """纯 Win32 ctypes 检测进程是否存活（零第三方依赖）；非 Windows 返回 False。"""
    if not IS_WINDOWS or not pid or int(pid) <= 0:
        return False
    try:
        ctypes, k32 = _kernel32()
        from ctypes import wintypes

        pid_int = int(pid)
        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
        if not handle:
            err = ctypes.get_last_error()
            if err == ERROR_ACCESS_DENIED:
                return True
            handle = k32.OpenProcess(PROCESS_QUERY_INFORMATION, False, pid_int)
            if not handle:
                return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD(0)
            ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok and code.value == STILL_ACTIVE)
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return False


def terminate_pid(pid: int | None) -> bool:
    """纯 Win32 ctypes 强杀进程（零第三方依赖）；非 Windows 或失败返回 False。"""
    if not IS_WINDOWS or not pid or int(pid) <= 0:
        return False
    try:
        _, k32 = _kernel32()
        handle = k32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
        if not handle:
            return False
        try:
            return bool(k32.TerminateProcess(handle, 1))
        finally:
            k32.CloseHandle(handle)
    except Exception:
        return False


def _resolve_hwnd(ctypes_mod, u, hwnd: int | None) -> int | None:
    if hwnd:
        try:
            if u.IsWindow(_as_hwnd(ctypes_mod, hwnd)):
                return int(hwnd)
        except Exception:
            pass
    hw = find_chemdraw_window()
    return int(hw[0]) if hw else None


def send_escape(hwnd: int | None = None) -> bool:
    """给 ChemDraw 当前有焦点/光标的控件发一个 Escape，退出文本编辑等模态状态。"""
    if not IS_WINDOWS:
        return False
    try:
        ctypes, u = _user32()
        from ctypes import wintypes

        target_hwnd = _resolve_hwnd(ctypes, u, hwnd)
        if not target_hwnd:
            return False
        tid = u.GetWindowThreadProcessId(_as_hwnd(ctypes, target_hwnd), None)

        class GUITHREADINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD), ("hwndActive", wintypes.HWND),
                        ("hwndFocus", wintypes.HWND), ("hwndCapture", wintypes.HWND), ("hwndMenuOwner", wintypes.HWND),
                        ("hwndMoveSize", wintypes.HWND), ("hwndCaret", wintypes.HWND), ("rcCaret", wintypes.RECT)]
        info = GUITHREADINFO()
        info.cbSize = ctypes.sizeof(GUITHREADINFO)
        target = target_hwnd
        if tid and u.GetGUIThreadInfo(tid, ctypes.byref(info)):
            target = info.hwndFocus or info.hwndCaret or target_hwnd
        t_handle = _as_hwnd(ctypes, target)
        u.PostMessageW(t_handle, WM_KEYDOWN, VK_ESCAPE, 0)
        u.PostMessageW(t_handle, WM_KEYUP, VK_ESCAPE, 0)
        return True
    except Exception:
        return False


def bring_to_front(hwnd: int | None = None) -> bool:
    """恢复最小化窗口并将 ChemDraw 置前；必要时通过 AttachThreadInput 安全挂载前台线程输入队列重试。"""
    if not IS_WINDOWS:
        return False
    try:
        ctypes, u = _user32()
        _, k32 = _kernel32()
        target_hwnd = _resolve_hwnd(ctypes, u, hwnd)
        if not target_hwnd:
            return False
        h = _as_hwnd(ctypes, target_hwnd)
        if u.IsIconic(h):
            u.ShowWindow(h, SW_RESTORE)
        if u.SetForegroundWindow(h):
            return True

        from ctypes import wintypes
        try:
            u.GetForegroundWindow.restype = wintypes.HWND
        except Exception:
            pass
        fg = u.GetForegroundWindow()
        fg_tid = u.GetWindowThreadProcessId(_as_hwnd(ctypes, fg), None) if fg else 0
        target_tid = u.GetWindowThreadProcessId(h, None)
        cur_tid = k32.GetCurrentThreadId()
        attached_fg = False
        attached_target = False
        try:
            if fg_tid and fg_tid != cur_tid:
                attached_fg = bool(u.AttachThreadInput(cur_tid, fg_tid, True))
            if target_tid and target_tid != cur_tid and target_tid != fg_tid:
                attached_target = bool(u.AttachThreadInput(cur_tid, target_tid, True))
            u.BringWindowToTop(h)
            return bool(u.SetForegroundWindow(h))
        finally:
            if attached_target:
                try:
                    u.AttachThreadInput(cur_tid, target_tid, False)
                except Exception:
                    pass
            if attached_fg:
                try:
                    u.AttachThreadInput(cur_tid, fg_tid, False)
                except Exception:
                    pass
    except Exception:
        return False
