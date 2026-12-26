"""COM 工作线程：所有对 ChemDraw 的调用都在这一条专用线程里串行执行。

按 live-chemdraw-mcp 记录的经验设计（只借鉴事实，代码自己写）：
  · ChemDraw 是单线程套间（STA）程序，COM 调用必须在初始化过 COM 的同一线程里做；
  · 文本编辑等状态会让 ChemDraw 进入模态循环，COM 调用就此阻塞。超时后先"推一下"（给 ChemDraw 发 Escape），
    给一段宽限期；还是不动，才判定为卡死（wedged），之后的调用立即失败并给出明确的错误，直到 reset()；
  · 卡住的那次调用若后来自己返回了，工作线程自动恢复；
  · 不要在一次提交里循环做很多次修改性调用——每次提交只做一个操作，超时才有意义。"""
from __future__ import annotations
import queue
import threading
import time
from concurrent.futures import Future, TimeoutError as FutureTimeout

DEFAULT_TIMEOUT = 15.0
SLOW_TIMEOUT = 45.0
BULK_TIMEOUT = 180.0
NUDGE_GRACE = 6.0


class WedgedError(RuntimeError):
    """ChemDraw 没有响应（很可能卡在某个对话框或文本编辑状态）。"""


class ComWorker:
    def __init__(
        self,
        init=None,
        nudge=None,
        timeout: float = DEFAULT_TIMEOUT,
        grace: float = NUDGE_GRACE,
        name: str = "chemchat-com",
    ):
        self._init, self._nudge = init, nudge
        self.timeout, self.grace, self._name = timeout, grace, name
        self._wedged = False
        self._closed = False
        self._lock = threading.Lock()
        self._op_lock = threading.Lock()
        self._current_op: str | None = None
        self._op_started_at: float | None = None
        self._start()

    # ------------------------------------------------------------ 线程
    def _start(self):
        self._q: queue.Queue = queue.Queue()
        t = threading.Thread(target=self._loop, args=(self._q,), name=self._name, daemon=True)
        self._thread = t
        t.start()

    def _loop(self, q: queue.Queue):
        if self._init:
            try:
                self._init()                           # 例如 pythoncom.CoInitialize()
            except Exception:
                pass
        while True:
            item = q.get()
            if item is None:
                break
            fn, args, fut, op_name = item
            if not fut.set_running_or_notify_cancel():
                continue
            started = time.monotonic()
            if q is self._q:
                with self._op_lock:
                    self._current_op = op_name
                    self._op_started_at = started
            try:
                result = fn(*args)
            except BaseException as e:                  # noqa: BLE001  原样交还给调用方
                fut.set_exception(e)
            else:
                fut.set_result(result)
            finally:
                if q is self._q:                        # 迟到返回的调用说明线程活着：自动恢复
                    with self._op_lock:
                        self._current_op = None
                        self._op_started_at = None
                    self._wedged = False

    # ------------------------------------------------------------ 可观测状态与调用
    @property
    def wedged(self) -> bool:
        return self._wedged

    @property
    def current_op(self) -> str | None:
        with self._op_lock:
            return self._current_op

    @property
    def op_elapsed(self) -> float:
        with self._op_lock:
            started = self._op_started_at
        if started is None:
            return 0.0
        return max(0.0, time.monotonic() - started)

    def call(self, fn, *args, timeout: float | None = None, op: str = ""):
        if self._wedged:
            if self._nudge:
                try:
                    self._nudge()
                except Exception:
                    pass
            cur = self.current_op
            cur_hint = f"（当前阻塞操作：{cur}）" if cur else ""
            raise WedgedError(
                f"ChemDraw 没有响应：上一次操作仍卡住{cur_hint}。"
                "请关闭 ChemDraw 里弹出的对话框或退出文字编辑状态后重试，或调用 reset_connection 重建连接。"
            )
        op_name = op or getattr(fn, "__name__", None) or "call"
        fut: Future = Future()
        self._q.put((fn, args, fut, op_name))
        t = self.timeout if timeout is None else timeout
        try:
            return fut.result(t)
        except FutureTimeout:
            pass
        if self._nudge:                                 # 第一步：推一下（发 Escape），退出模态循环
            try:
                self._nudge()
            except Exception:
                pass
        try:
            return fut.result(self.grace)
        except FutureTimeout:
            self._wedged = True
            op_hint = f"（操作：{op_name}）" if op else ""
            raise WedgedError(
                f"ChemDraw 在 {t + self.grace:.0f} 秒内没有响应{op_hint}，已放弃这次操作。"
                "请检查 ChemDraw 是否有未关闭的对话框或文本编辑状态；"
                "注意后台操作仍可能在恢复后迟到落入画布，建议检查画布内容或调用 reset_connection 重建连接。"
            ) from None

    def reset(self):
        """放弃卡死的线程（它是 daemon，会随进程结束），换一条新的。"""
        with self._lock:
            old = self._q
            old.put(None)
            self._wedged = False
            self._closed = False
            with self._op_lock:
                self._current_op = None
                self._op_started_at = None
            self._start()

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._q.put(None)
