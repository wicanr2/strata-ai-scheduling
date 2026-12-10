"""多引擎行程（decide_server 的 Engine、Pool、start_engines、parse_cpu_sets、BacklogServer 與 needle_server 的 spawn）的單元測試。

用一個假引擎（標準函式庫的 Python 腳本）代替 strata-laya／strata-needle：
啟動時印 INFO（環境變數 FAKE_INFO 附加欄位）與 READY，每行請求回一行 "R pid=<pid> cpus=<親和性> <原請求>"；請求是 "SLEEP s" 時先睡 s 秒。
needle_server 的 StepBatcher、SeqEngine 與 views 也在這裡測。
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
print(f"INFO engine=fake-0 arch={arch} vocab=16" + os.environ.get("FAKE_INFO", ""), flush=True)
print("READY 64", flush=True)
for line in sys.stdin:
    line = line.rstrip("\n")
    if line == "QUIT":
        break
    if line.startswith("SLEEP "):
        time.sleep(float(line.split()[1]))
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0)))) if hasattr(os, "sched_getaffinity") else "-"
    if line.startswith("BATCH "):  # 每段一行；有一段含 bad 時整批回 ERR
        segs = line.split()[1:]
        if any("bad" in s for s in segs):
            print("ERR BATCH: bad segment", flush=True)
        else:
            print("\n".join(f"R pid={os.getpid()} cpus={cpus} n={len(segs)} {s}" for s in segs), flush=True)
        continue
    if "bad" in line:
        print("ERR bad", flush=True)
        continue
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

    def _batch_jobs(self, batcher, payloads, gap=0.05):
        """依序（間隔 gap 秒）從不同執行緒送出 payloads，回各自的 (回應, 排隊毫秒, 批次題數)。"""
        out = [None] * len(payloads)

        def one(i):
            out[i] = batcher.send(0, [1, 2], payloads[i])

        ts = []
        for i in range(len(payloads)):
            t = threading.Thread(target=one, args=(i,))
            t.start()
            ts.append(t)
            time.sleep(gap)
        for t in ts:
            t.join()
        return out

    def test_batcher_groups_queued(self):
        os.environ["FAKE_SLEEP"] = "0.3"
        try:
            engines = D.start_engines(self.argv(), 1, None)
        finally:
            del os.environ["FAKE_SLEEP"]
        try:
            b = D.Batcher(engines, 4)
            out = self._batch_jobs(b, [[5], [6], [7], [8], [9]])
            self.assertTrue(out[0][0].endswith("SCORE qtype=0 markers=1,2 5"))  # 第一題來時佇列是空的：單題 SCORE
            self.assertEqual(out[0][2], 1)
            for i, ids in enumerate((6, 7, 8, 9), start=1):  # 第一題前向期間到的四題併成一批
                reply, _, size = out[i]
                self.assertEqual(size, 4)
                self.assertTrue(reply.endswith(f"n=4 0:1,2:{ids}"), reply)
        finally:
            for e in engines:
                e.close()

    def test_batcher_err_falls_back(self):
        os.environ["FAKE_SLEEP"] = "0.3"
        try:
            engines = D.start_engines(self.argv(), 1, None)
        finally:
            del os.environ["FAKE_SLEEP"]
        try:
            b = D.Batcher(engines, 8)
            out = [None] * 4
            errs = [None] * 4

            def one(i, ids):
                try:
                    out[i] = b.send(0, [1, 2], ids)
                except Exception as e:  # noqa: BLE001
                    errs[i] = e

            payloads = [[5], [6], ["bad"], [7]]
            ts = []
            for i, p in enumerate(payloads):
                t = threading.Thread(target=one, args=(i, p))
                t.start()
                ts.append(t)
                time.sleep(0.05)
            for t in ts:
                t.join()
            self.assertEqual(errs, [None] * 4)
            self.assertTrue(out[1][0].endswith("SCORE qtype=0 markers=1,2 6"))  # BATCH 回 ERR 後逐題 SCORE
            self.assertEqual(out[2][0], "ERR bad")
            self.assertTrue(out[3][0].endswith("SCORE qtype=0 markers=1,2 7"))
            with self.assertRaises(D.laya_kind.BadRequest):
                b.send(0, [1, 2], [5], dump="x")
        finally:
            for e in engines:
                e.close()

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

    def _fake_needle(self, seqs: int, sleep: str = "0"):
        os.environ["FAKE_SLEEP"], os.environ["FAKE_INFO"] = sleep, f" seqs={seqs}"
        try:
            return D.Engine(self.argv(arch="needle"))
        finally:
            del os.environ["FAKE_SLEEP"], os.environ["FAKE_INFO"]

    def _submit_all(self, batcher, items, gap=0.05):
        """items 是 (seq, 指令)，依序（間隔 gap 秒）從不同執行緒送出，回各自的回應或例外。"""
        out = [None] * len(items)

        def one(i):
            try:
                out[i] = batcher.submit(*items[i])
            except Exception as e:  # noqa: BLE001
                out[i] = e

        ts = []
        for i in range(len(items)):
            t = threading.Thread(target=one, args=(i,))
            t.start()
            ts.append(t)
            time.sleep(gap)
        for t in ts:
            t.join()
        return out

    def test_step_batcher_groups(self):
        from serve import needle_server as N
        e = self._fake_needle(4, "0.3")
        try:
            b = N.StepBatcher(e)
            out = self._submit_all(b, [(0, "FEED 5"), (1, "FEED top=64 6"), (2, "TRUNC 3"), (3, "FEED 7,8")])
            self.assertTrue(out[0].endswith(" FEED seq=0 5"), out[0])  # 第一筆來時沒有進行中的一輪：單筆 FEED
            self.assertTrue(out[2].endswith(" TRUNC seq=2 3"), out[2])  # 其餘三筆在同一輪：TRUNC 逐筆送
            self.assertTrue(out[1].endswith(" n=2 1/64:6"), out[1])     # 兩筆 FEED 合成 BATCH，各自的 top
            self.assertTrue(out[3].endswith(" n=2 3/1:7,8"), out[3])
            self.assertEqual((b.rounds, b.batched), (2, 1))
        finally:
            e.close()

    def test_step_batcher_err_falls_back(self):
        from serve import needle_server as N
        e = self._fake_needle(4, "0.3")
        try:
            b = N.StepBatcher(e)
            out = self._submit_all(b, [(0, "FEED 5"), (1, "FEED 6"), (2, "FEED bad"), (3, "FEED 7")])
            self.assertTrue(out[1].endswith(" FEED seq=1 6"), out[1])  # BATCH 回 ERR 後逐筆 FEED
            self.assertEqual(out[2], "ERR bad")
            self.assertTrue(out[3].endswith(" FEED seq=3 7"), out[3])
        finally:
            e.close()

    def test_step_batcher_many_threads(self):
        """8 條序列各送 20 個指令，每個回應都是自己的。"""
        from serve import needle_server as N
        e = self._fake_needle(8, "0.002")
        try:
            b = N.StepBatcher(e)
            bad = []

            def worker(s):
                for i in range(20):
                    r = b.submit(s, f"FEED {100 * s + i}")
                    if not (r.endswith(f" FEED seq={s} {100 * s + i}") or r.endswith(f" {s}/1:{100 * s + i}")):
                        bad.append(r)

            ts = [threading.Thread(target=worker, args=(s,)) for s in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(bad, [])
            self.assertGreater(b.batched, 0)
        finally:
            e.close()

    def test_needle_views(self):
        from serve import needle_server as N
        svc = N.NeedleService.__new__(N.NeedleService)
        svc.engine = N.wrap_engine(self._fake_needle(3))
        svc.cur, svc.tok, svc.vocab = [1, 2, 3], object(), 16
        try:
            vs = svc.views()
            self.assertEqual([v.engine.seq for v in vs], [0, 1, 2])
            self.assertEqual(len({id(v.engine.batcher) for v in vs}), 1)
            self.assertEqual([v.cur for v in vs], [[1, 2, 3], [], []])
            self.assertTrue(vs[2].engine.request("RESET").endswith(" RESET seq=2"))
            os.environ["FAKE_INFO"] = " seqs=3"  # 真的引擎由 argv 的 --seqs 決定；假引擎由環境變數
            try:
                w = svc.spawn()  # 另一個引擎行程，有自己的批次器
            finally:
                del os.environ["FAKE_INFO"]
            try:
                self.assertIsNot(w.engine.batcher, svc.engine.batcher)
                self.assertEqual(len(w.views()), 3)
            finally:
                w.engine.close()
            plain = N.NeedleService.__new__(N.NeedleService)
            plain.engine = N.wrap_engine(self._fake_needle(1))
            try:
                self.assertIsInstance(plain.engine, D.Engine)  # seqs=1：不經批次器
                self.assertEqual(plain.views(), [plain])
            finally:
                plain.engine.close()
        finally:
            svc.engine.close()

    def test_backlog_server_burst(self):
        """一次 60 條連線全部有回應，佇列至少 64。本機容器實測：佇列 5 時 60 筆要 3.9 到 11.1 s（溢出的 SYN 被丟掉，客戶端
        1 s 後重送），256 時 0.5 到 0.6 s；ada 上溢出的連線改走 SYN cookie 時會被重設。時間不做斷言，避免負載高時誤判。"""
        import http.client
        from http.server import BaseHTTPRequestHandler
        self.assertGreaterEqual(D.BacklogServer.request_queue_size, 64)
        one_at_a_time = threading.Lock()

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                with one_at_a_time:
                    time.sleep(0.002)
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        srv = D.BacklogServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port, n = srv.server_address[1], 60
        go, ok, errs = threading.Barrier(n), [], []

        def one():
            go.wait()
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
                c.request("GET", "/")
                ok.append(c.getresponse().read())
                c.close()
            except OSError as e:
                errs.append(repr(e))
        ts = [threading.Thread(target=one) for _ in range(n)]
        try:
            for t in ts:
                t.start()
            for t in ts:
                t.join()
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertEqual(errs, [])
        self.assertEqual(ok, [b"ok"] * n)


if __name__ == "__main__":
    unittest.main()
