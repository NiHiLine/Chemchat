import threading, time, unittest
from chemchat.driver.worker import (
    BULK_TIMEOUT,
    DEFAULT_TIMEOUT,
    NUDGE_GRACE,
    SLOW_TIMEOUT,
    ComWorker,
    WedgedError,
)


class Worker(unittest.TestCase):
    def test_runs_in_one_dedicated_thread_and_returns_results(self):
        w = ComWorker(timeout=2)
        main = threading.get_ident()
        ids = {w.call(threading.get_ident) for _ in range(5)}
        self.assertEqual(len(ids), 1)
        self.assertNotIn(main, ids)
        self.assertEqual(w.call(lambda a, b: a + b, 2, 3), 5)

    def test_initializer_runs_on_the_worker_thread(self):
        seen = []
        w = ComWorker(init=lambda: seen.append(threading.get_ident()), timeout=2)
        tid = w.call(threading.get_ident)
        self.assertEqual(seen, [tid])                       # CoInitialize 必须在执行 COM 调用的同一线程

    def test_exceptions_propagate_and_worker_survives(self):
        w = ComWorker(timeout=2)
        with self.assertRaises(ZeroDivisionError):
            w.call(lambda: 1 / 0)
        self.assertEqual(w.call(lambda: "ok"), "ok")

    def test_nudge_releases_a_blocked_call(self):
        gate = threading.Event()
        nudged = []
        w = ComWorker(nudge=lambda: (nudged.append(1), gate.set()), timeout=0.2, grace=2)
        self.assertEqual(w.call(lambda: (gate.wait(5), "released")[1]), "released")
        self.assertEqual(nudged, [1])
        self.assertFalse(w.wedged)

    def test_unrecoverable_block_marks_wedged_then_fails_fast(self):
        block = threading.Event()
        w = ComWorker(nudge=lambda: None, timeout=0.1, grace=0.1)
        with self.assertRaises(WedgedError):
            w.call(lambda: block.wait(5))
        self.assertTrue(w.wedged)
        t = time.monotonic()
        with self.assertRaises(WedgedError):
            w.call(lambda: 1)
        self.assertLess(time.monotonic() - t, 0.05)         # 立即失败，不再排队等
        block.set()

    def test_late_return_heals_the_worker(self):
        block = threading.Event()
        w = ComWorker(timeout=0.1, grace=0.1)
        with self.assertRaises(WedgedError):
            w.call(lambda: block.wait(5))
        block.set()                                         # 卡住的调用终于返回
        for _ in range(50):
            if not w.wedged:
                break
            time.sleep(0.02)
        self.assertFalse(w.wedged)
        self.assertEqual(w.call(lambda: "back"), "back")

    def test_reset_abandons_the_stuck_thread(self):
        block = threading.Event()
        w = ComWorker(timeout=0.1, grace=0.1)
        with self.assertRaises(WedgedError):
            w.call(lambda: block.wait(5))
        w.reset()
        self.assertFalse(w.wedged)
        self.assertEqual(w.call(lambda: "fresh"), "fresh")
        block.set()

    def test_nudge_errors_are_ignored(self):
        w = ComWorker(nudge=lambda: 1 / 0, timeout=0.05, grace=0.05)
        with self.assertRaises(WedgedError):
            w.call(lambda: time.sleep(0.5))

    def test_tiered_timeout_and_grace_constants(self):
        self.assertEqual(DEFAULT_TIMEOUT, 15.0)
        self.assertEqual(SLOW_TIMEOUT, 45.0)
        self.assertEqual(BULK_TIMEOUT, 180.0)
        self.assertEqual(NUDGE_GRACE, 6.0)

    def test_current_op_and_op_elapsed_during_blocking_call(self):
        w = ComWorker(timeout=2)
        started = threading.Event()
        release = threading.Event()
        out = []

        def _run_call():
            out.append(
                w.call(
                    lambda: (started.set(), release.wait(5), "done")[2],
                    op="export_cdxml",
                )
            )

        t = threading.Thread(target=_run_call, daemon=True)
        t.start()
        self.assertTrue(started.wait(2))
        time.sleep(0.02)
        self.assertEqual(w.current_op, "export_cdxml")
        self.assertGreater(w.op_elapsed, 0.0)
        release.set()
        t.join(timeout=2)
        self.assertEqual(out, ["done"])
        self.assertIsNone(w.current_op)
        self.assertEqual(w.op_elapsed, 0.0)
        w.close()

    def test_wedged_message_warns_late_canvas_and_reset_clears_state(self):
        block = threading.Event()
        w = ComWorker(nudge=lambda: None, timeout=0.05, grace=0.05)
        with self.assertRaises(WedgedError) as cm:
            w.call(lambda: block.wait(5), op="insert")
        msg = str(cm.exception)
        self.assertIn("迟到", msg)
        self.assertIn("画布", msg)
        self.assertIn("insert", msg)
        self.assertTrue(w.wedged)
        self.assertEqual(w.current_op, "insert")
        with self.assertRaises(WedgedError) as cm2:
            w.call(lambda: "x", op="export_cdxml")
        self.assertIn("insert", str(cm2.exception))
        w.reset()
        self.assertFalse(w.wedged)
        self.assertIsNone(w.current_op)
        self.assertEqual(w.op_elapsed, 0.0)
        self.assertEqual(w.call(lambda: "ok"), "ok")
        block.set()
        w.close()


if __name__ == "__main__":
    unittest.main()
