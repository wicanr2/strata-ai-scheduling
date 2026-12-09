"""多引擎行程（decide_server 的 Engine、Pool、start_engines、parse_cpu_sets 與 needle_server 的 spawn）的單元測試。

用一個假引擎（標準函式庫的 Python 腳本）代替 strata-laya／strata-needle：
啟動時印 INFO 與 READY，每行請求回一行 "R pid=<pid> cpus=<親和性> <原請求>"；請求是 "SLEEP s" 時先睡 s 秒。
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from serve import decide_server as D  # noqa: E402

FAKE = r'''
import os, sys, time
arch = sys.argv[1]
flag = sys.argv[2] if len(sys.argv) > 2 else ""
if flag:  # 第二次啟動起回 ERR：測試 start_engines 失敗時的收尾
    n = int(open(flag).read() or 0) if os.path.exists(flag) else 0
    open(flag, "w").write(str(n + 1))
    if n >= 1:
        print("ERR refuse", flush=True)
        sys.exit(1)
print(f"INFO engine=fake-0 arch={arch} vocab=16", flush=True)
print("READY 64", flush=True)
for line in sys.stdin:
    line = line.rstrip("\n")
    if line == "QUIT":
        break
    if line.startswith("SLEEP "):
        time.sleep(float(line.split()[1]))
    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0)))) if hasattr(os, "sched_getaffinity") else "-"
    print(f"R pid={os.getpid()} cpus={cpus} {line}", flush=True)
'''


def _field(reply: str, key: str) -> str:
    for tok in reply.split():
        if tok.startswith(key + "="):
            return tok.split("=", 1)[1]
    raise KeyError(key)


class EnginePoolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.fake = os.path.join(cls.tmp.name, "fake_engine.py")
        Path(cls.fake).write_text(FAKE)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def argv(self, arch="laya", flag=""):
        return [sys.executable, self.fake, arch] + ([flag] if flag else [])

    def test_parse_cpu_sets_list(self):
        self.assertEqual(D.parse_cpu_sets("0-2/3,5", 2), [{0, 1, 2}, {3, 5}])
        self.assertEqual(D.parse_cpu_sets("7", 1), [{7}])
        for spec, k in (("0-2/3", 3), ("3-1", 1), ("0-1//2", 3), ("x", 1)):
            with self.assertRaises(ValueError, msg=spec):
                D.parse_cpu_sets(spec, k)

    def test_parse_cpu_sets_auto(self):
        self.assertIsNone(D.parse_cpu_sets("auto", 1))
        if not hasattr(os, "sched_getaffinity"):
            self.skipTest("no sched_getaffinity")
        allowed = set(os.sched_getaffinity(0))
        sets = D.parse_cpu_sets("auto", 2)
        if sets is None:  # 讀不到拓撲或實體核不足兩個：不綁核
            return
        self.assertEqual(len(sets), 2)
        self.assertFalse(sets[0] & sets[1])
        self.assertTrue((sets[0] | sets[1]) <= allowed)

    def test_engine_pinned(self):
        if not hasattr(os, "sched_getaffinity"):
            self.skipTest("no sched_getaffinity")
        cpu = min(os.sched_getaffinity(0))
        e = D.Engine(self.argv(), cpus={cpu})
        try:
            self.assertEqual(_field(e.request("PING"), "cpus"), str(cpu))
        finally:
            e.close()

    def test_pool_parallel_and_lifo(self):
        engines = D.start_engines(self.argv(), 3, None)
        try:
            pool = D.Pool(engines)
            pids, lock = [], threading.Lock()

            def one():
                with pool.acquire() as e:
                    r = e.request("SLEEP 0.4")
                with lock:
                    pids.append(_field(r, "pid"))

            t0 = time.monotonic()
            ts = [threading.Thread(target=one) for _ in range(3)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertLess(time.monotonic() - t0, 1.0)  # 三筆同時跑；串行至少 1.2 秒
            self.assertEqual(len(set(pids)), 3)
            with pool.acquire() as a:
                pass
            with pool.acquire() as b:
                self.assertIs(a, b)  # 剛放回的先被取出
        finally:
            for e in engines:
                e.close()

    def test_pool_one_engine_serializes(self):
        engines = D.start_engines(self.argv(), 1, None)
        try:
            pool = D.Pool(engines)

            def one():
                with pool.acquire() as e:
                    e.request("SLEEP 0.3")

            t0 = time.monotonic()
            ts = [threading.Thread(target=one) for _ in range(3)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertGreaterEqual(time.monotonic() - t0, 0.9)
        finally:
            for e in engines:
                e.close()

    def test_start_engines_cleans_up(self):
        made = []

        class Recording(D.Engine):
            def __init__(self, *a, **kw):
                made.append(self)
                super().__init__(*a, **kw)

        flag = os.path.join(self.tmp.name, "count")
        orig = D.Engine
        D.Engine = Recording
        try:
            with self.assertRaises(RuntimeError):
                D.start_engines(self.argv(flag=flag), 3, None)
        finally:
            D.Engine = orig
        self.assertEqual(len(made), 2)
        made[0].p.wait(timeout=10)
        self.assertIsNotNone(made[0].p.poll())  # 第一個已關掉

    def test_start_engines_checks(self):
        with self.assertRaises(ValueError):
            D.start_engines(self.argv(), 0, None)
        with self.assertRaises(ValueError):
            D.start_engines(self.argv(), 2, [{0}])

    def test_needle_spawn(self):
        from serve import needle_server as N
        svc = N.NeedleService.__new__(N.NeedleService)
        svc.engine = D.Engine(self.argv(arch="needle"))
        svc.cur, svc.tok, svc.vocab = [1, 2, 3], object(), 16
        try:
            w = svc.spawn()
            try:
                self.assertIsNot(w.engine, svc.engine)
                self.assertIs(w.tok, svc.tok)
                self.assertEqual((w.cur, svc.cur), ([], [1, 2, 3]))
                self.assertNotEqual(_field(w.engine.request("X"), "pid"), _field(svc.engine.request("X"), "pid"))
            finally:
                w.engine.close()
        finally:
            svc.engine.close()


if __name__ == "__main__":
    unittest.main()
