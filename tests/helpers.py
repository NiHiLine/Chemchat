"""测试辅助：造 Mol2D（不需要 RDKit）。"""
import math
from chemchat.model import Atom2D, Bond2D, Mol2D

L = 14.4


def chain(n: int, name: str, sub: str = "", formula: str = "", hetero: bool = True) -> Mol2D:
    """n 个碳的锯齿链，两端 NH2 / OH；宽度约 n * 12.5 pt。"""
    at, bd = [], []
    for i in range(n):
        at.append(Atom2D(6, "C", i * L * math.cos(math.radians(30)), (i % 2) * L * 0.5, 2))
        if i:
            bd.append(Bond2D(i - 1, i))
    if hetero:
        at.append(Atom2D(7, "N", -L * 0.87, -L * 0.5, 2)); bd.append(Bond2D(len(at) - 1, 0))
        at.append(Atom2D(8, "O", at[n - 1].x + L * 0.87, at[n - 1].y - L * 0.5, 1)); bd.append(Bond2D(n - 1, len(at) - 1))
    m = Mol2D(at, bd, name=name, sub=sub)
    m.formula = formula
    return m


def units(widths, **kw):
    """widths：每个分子的碳链长度，决定宽度。"""
    return [chain(w, f"m{i}", **kw) for i, w in enumerate(widths)]


def make_fake_port(app, *, timeout: float = 2.0, grace: float = 0.2, settle: float = 0.0, **kw):
    """构造绑定到 FakeApp 的无头 ComPort（禁用真实 COM/Esc 副作用）。"""
    from chemchat.driver.com_port import ComPort
    from chemchat.driver.worker import ComWorker

    return ComPort(
        worker=ComWorker(init=lambda: None, nudge=lambda: None, timeout=timeout, grace=grace),
        app_factory=lambda: app,
        settle=settle,
        **kw,
    )


class FakeView:
    """供 PanelController 离线测试复用的最小视图替身。"""

    def __init__(self):
        self.messages: list[tuple[str, str]] = []
        self.statuses: list[str] = []
        self.busy_states: list[bool] = []
        self.input_text = ""

    def set_status(self, text: str) -> None:
        self.statuses.append(text)

    def set_busy(self, busy: bool) -> None:
        self.busy_states.append(busy)

    def show_message(self, text: str, level: str) -> None:
        self.messages.append((text, level))

    def clear_input(self) -> None:
        self.input_text = ""

    def get_input(self) -> str:
        return self.input_text

    def set_input(self, text: str) -> None:
        self.input_text = text

    def focus_input(self) -> None:
        pass

    def open_settings(self) -> None:
        pass

    def after(self, ms: int, fn) -> None:
        pass


class SyncThread:
    """同步执行目标函数的线程替身，避免测试中的异步竞态。"""

    def __init__(self, target, args=(), kwargs=None, daemon: bool = True):
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}
        self.daemon = daemon

    def start(self) -> None:
        self._target(*self._args, **self._kwargs)
