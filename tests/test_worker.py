import threading, time, unittest
from chemchat.driver.worker import ComWorker, WedgedError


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


if __name__ == "__main__":
    unittest.main()
