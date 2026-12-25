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
        at.append(Atom2D(7, "N", -L * 0.87, L * 0.5, 2)); bd.append(Bond2D(len(at) - 1, 0))
        o_dy = L * 0.5 if ((n - 1) % 2 == 0) else -L * 0.5
        at.append(Atom2D(8, "O", at[n - 1].x + L * 0.87, at[n - 1].y + o_dy, 1)); bd.append(Bond2D(n - 1, len(at) - 1))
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


def assert_valid_layout_cdxml(
    tc,
    cdxml: str,
    *,
    min_left: float = 36.0,
    style: str = "RSC",
    expected_tags: tuple[str, ...] = (),
    check_lint: bool = True,
    check_style: bool = True,
    check_style_idempotent: bool = True,
) -> dict:
    """通用 CDXML 排版防呆断言：无 NaN/Inf、左边界 >= min_left、保留 <objecttag>、零 lint 误报与样式幂等。"""
    from collections import Counter
    import xml.etree.ElementTree as ET

    from chemchat.cdxml_read import content_bounds
    from chemchat.linter import lint_cdxml
    from chemchat.style_apply import apply_style_to_cdxml, extract_xml_header, has_drawable_content

    def _assert_no_nan(root_el: ET.Element, label: str) -> None:
        coord_attrs = ("p", "BoundingBox", "Head3D", "Tail3D", "Center3D", "MajorAxisEnd3D", "MinorAxisEnd3D")
        for el in root_el.iter():
            for attr in coord_attrs:
                raw = el.get(attr)
                if not raw:
                    continue
                for tok in raw.split():
                    val = float(tok)
                    tc.assertFalse(math.isnan(val) or math.isinf(val), f"{label}: NaN/Inf in <{el.tag} {attr}={raw!r}>")

    def _tag_counter(root_el: ET.Element) -> Counter:
        return Counter((ot.get("Name") or "", ot.get("Value") or "") for ot in root_el.iter("objecttag"))

    def _runs_sig(root_el: ET.Element):
        return [[(s.text or "", s.get("face") or "0") for s in t.findall("s")] for t in root_el.iter("t")]

    tc.assertTrue(has_drawable_content(cdxml), "CDXML has no drawable content")
    _, body = extract_xml_header(cdxml)
    root = ET.fromstring(body)
    _assert_no_nan(root, "raw")

    bounds = content_bounds(body)
    tc.assertIsNotNone(bounds, "content_bounds returned None")
    tc.assertGreaterEqual(bounds.left, min_left - 0.5, f"left bound {bounds.left:.2f} < {min_left}")
    tc.assertGreaterEqual(bounds.top, 0.0, f"top bound {bounds.top:.2f} < 0")

    orig_tags = _tag_counter(root)
    tag_names = {name for name, _ in orig_tags}
    for exp_name in expected_tags:
        tc.assertIn(exp_name, tag_names, f"missing expected <objecttag Name={exp_name!r}>")

    lint_rep = None
    if check_lint:
        lint_rep = lint_cdxml(cdxml)
        tc.assertEqual(lint_rep.issues, [], f"unexpected lint issues on raw CDXML: {lint_rep.issues}")

    rep1 = None
    if check_style:
        rep1 = apply_style_to_cdxml(cdxml, style)
        _, body1 = extract_xml_header(rep1.cdxml)
        root1 = ET.fromstring(body1)
        _assert_no_nan(root1, "styled")
        styled_tags = _tag_counter(root1)
        for key, cnt in orig_tags.items():
            tc.assertGreaterEqual(
                styled_tags[key],
                cnt,
                f"<objecttag> {key!r} lost after apply_style_to_cdxml({style!r})",
            )
        if check_lint:
            lint1 = lint_cdxml(rep1.cdxml)
            tc.assertEqual(lint1.issues, [], f"unexpected lint issues after style {style!r}: {lint1.issues}")
        if check_style_idempotent:
            rep2 = apply_style_to_cdxml(rep1.cdxml, style)
            _, body2 = extract_xml_header(rep2.cdxml)
            root2 = ET.fromstring(body2)
            tc.assertEqual(_tag_counter(root1), _tag_counter(root2))
            tc.assertEqual(_runs_sig(root1), _runs_sig(root2))

    return {"bounds": bounds, "lint": lint_rep, "styled": rep1}
