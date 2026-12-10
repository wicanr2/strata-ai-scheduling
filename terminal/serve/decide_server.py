"""Strata 的決策伺服器：一個打分型引擎（目前是 strata-laya）對外的 HTTP 入口。

serve/server.py 的請求路徑圍繞生成協定（GEN／T／DONE、取樣、chat template）。Laya 這類模型只做一次前向、回各選項分數，
不生成 token，所以另開這個入口，沿用同一套引擎行協定（INFO／READY／ERR／QUIT）與「每個模型一個伺服器」的部署方式。

端點：
    GET  /health      {"status": "ok", "engine": INFO 行的欄位}
    GET  /v1/models   OpenAI 式模型清單
    POST /v1/decide   {"state": <字串或 JSON>, "questions": {<qid>: {"type": "choice"|"score"|"noul", "instructions": ..., "criteria": ...}}}
                      回 {"model", "answers": {<qid>: ...}, "usage": {"input_tokens", "output_tokens": 0}, "timing": {...}}
答案欄位見 serve/laya_kind.py。一個引擎行程一次處理一筆；--engines K 開 K 個行程，最多 K 筆請求同時處理，
同一筆請求的多個題目依序送出。--batch B 時，各引擎把佇列裡已有的題目（最多 B 題）併成一次前向（Batcher），
不另等待；timing.batch_size 是該請求的題目所在批次的最大題數。timing.queue_ms 是等待引擎的時間，total_ms 含等待。

用法：
    python -m serve.decide_server --engine <strata-laya> --model <laya.gguf> [--threads 8] [--engines 1] [--engine-cpus auto|0-5/6-11] [--batch 1] [--host 127.0.0.1] [--port 8096]
只用標準函式庫（http.server），與 serve/server.py 相同。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from serve import laya_kind  # noqa: E402
from tools.gguf_reader import GGUFFile  # noqa: E402
from tools.sp_tokenizer import SpTokenizer  # noqa: E402

MAX_BODY = 4 << 20


class BacklogServer(ThreadingHTTPServer):
    """listen 佇列加深的 ThreadingHTTPServer，決策、Needle 3、Gemma 4 三個伺服器共用。socketserver 預設的佇列是 5：
    16 個客戶端各自連線送請求時，溢出的連線由核心以 SYN cookie 接下，伺服器收到 ACK 時佇列仍滿就丟掉，客戶端最後收到
    connection reset（ada 上 Needle 3 的多引擎量測，每 139 筆有 0 到 3 筆）。請求改在伺服器裡排隊。
    做法與預設值同上游 serve/server_parts/http_api.py 的 Server，STRATA_HTTP_BACKLOG 覆寫。"""
    request_queue_size = max(5, int(os.environ.get("STRATA_HTTP_BACKLOG") or 256))


def parse_cpu_sets(spec: str, k: int) -> list[set[int]] | None:
    """--engine-cpus 的值轉成 k 組 CPU。
    "auto"：把本行程可用的 CPU 依實體核平分成 k 組（SMT 兄弟核同組），沿用 --replicas 的 serve/cpu_affinity.py；
            k 為 1、不是 Linux 或讀不到拓撲時回 None（不綁核）。
    "0-5/6-11,20"：斜線分隔各引擎，逗號與連字號同 taskset 的 CPU 清單，組數必須是 k。"""
    if spec == "auto":
        if k < 2 or not hasattr(os, "sched_getaffinity"):
            return None
        from serve.cpu_affinity import partition_cpu_sets
        try:
            return [set(s) for s in partition_cpu_sets(k, set(os.sched_getaffinity(0)))]
        except (ValueError, OSError) as e:
            print(f"[engines] no separate CPU cores ({e})", file=sys.stderr, flush=True)
            return None
    out = []
    for part in spec.split("/"):
        cpus: set[int] = set()
        for item in part.split(","):
            item = item.strip()
            if not item:
                continue
            lo, _, hi = item.partition("-")
            a, b = int(lo), int(hi or lo)
            if a < 0 or b < a:
                raise ValueError(f"bad CPU range {item!r}")
            cpus.update(range(a, b + 1))
        if not cpus:
            raise ValueError(f"empty CPU set in {spec!r}")
        out.append(cpus)
    if len(out) != k:
        raise ValueError(f"{len(out)} CPU set(s) for {k} engine(s)")
    return out


class Engine:
    """引擎子行程：stdin 送一行請求，stdout 讀一行回應。讀取放在背景執行緒，逾時不會卡住伺服器。
    cpus 給定時，引擎行程與它之後建立的執行緒只跑在這組 CPU 上（與 serve/server.py 的 StrataEngine 相同，用 preexec_fn）。"""

    def __init__(self, argv: list[str], ready_timeout: float = 120.0, reply_timeout: float = 60.0,
                 cpus: set[int] | None = None):
        self.argv = argv
        self.cpus = cpus
        self.reply_timeout = reply_timeout
        self.lock = threading.Lock()
        pin = {}
        if cpus and hasattr(os, "sched_setaffinity"):
            pin["preexec_fn"] = lambda: os.sched_setaffinity(0, cpus)
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
                                  bufsize=1, **pin)
        self.lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()
        self.info: dict = {}
        self.max_len = 0
        deadline = time.monotonic() + ready_timeout
        while True:
            line = self._next(deadline - time.monotonic(), "READY")
            if line.startswith("INFO "):
                self.info = laya_kind.parse_info(line)
            elif line.startswith("READY "):
                self.max_len = int(line.split()[1])
                break
            elif line.startswith("ERR"):
                raise RuntimeError(f"engine refused to start: {line}")

    def _pump(self):
        for line in self.p.stdout:
            self.lines.put(line.rstrip("\n"))
        self.lines.put(None)

    def _next(self, timeout: float, what: str) -> str:
        try:
            line = self.lines.get(timeout=max(0.0, timeout))
        except queue.Empty:
            raise RuntimeError(f"engine: no {what} within the time limit") from None
        if line is None:
            raise RuntimeError(f"engine exited (code {self.p.poll()}) before {what}")
        return line

    def request(self, line: str) -> str:
        with self.lock:
            if self.p.poll() is not None:
                raise RuntimeError(f"engine is not running (code {self.p.returncode})")
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
            return self._next(self.reply_timeout, "reply")

    def request_lines(self, line: str, n: int) -> list[str]:
        """送一行請求、讀 n 行回應（strata-gemma4 的 BATCH 每段回一行）；第一行是 ERR 時只回那一行。"""
        with self.lock:
            if self.p.poll() is not None:
                raise RuntimeError(f"engine is not running (code {self.p.returncode})")
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
            out = [self._next(self.reply_timeout, "reply")]
            if out[0].startswith("ERR"):
                return out
            while len(out) < n:
                out.append(self._next(self.reply_timeout, "reply"))
            return out

    def close(self):
        with self.lock:
            if self.p.poll() is None:
                try:
                    self.p.stdin.write("QUIT\n")
                    self.p.stdin.flush()
                    self.p.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    self.p.kill()


class Pool:
    """一組可互換的工作者（引擎，或帶序列狀態的服務物件）。請求取一個閒置的，用完放回。
    放回的先被取出（LIFO）：並行度低時一直用同一個，Needle 的前綴快取因此常保持在同一個引擎上。"""

    def __init__(self, items: list):
        if not items:
            raise ValueError("pool needs at least one item")
        self.items = list(items)
        self.idle: queue.LifoQueue = queue.LifoQueue()
        for it in reversed(self.items):
            self.idle.put(it)

    def __len__(self) -> int:
        return len(self.items)

    @contextlib.contextmanager
    def acquire(self):
        it = self.idle.get()
        try:
            yield it
        finally:
            self.idle.put(it)


def start_engines(argv: list[str], k: int, cpu_sets: list[set[int]] | None) -> list[Engine]:
    """依序啟動 k 個相同的引擎；cpu_sets 給定時長度必須是 k。任何一個失敗就關掉已啟動的再拋出。"""
    if k < 1:
        raise ValueError(f"engines must be >= 1, got {k}")
    if cpu_sets is not None and len(cpu_sets) != k:
        raise ValueError(f"{len(cpu_sets)} CPU set(s) for {k} engine(s)")
    out: list[Engine] = []
    try:
        for i in range(k):
            out.append(Engine(argv, cpus=cpu_sets[i] if cpu_sets else None))
    except Exception:
        for e in out:
            e.close()
        raise
    return out


class Batcher:
    """--batch B（B > 1）：每個引擎一條工作執行緒。執行緒先等到佇列裡有一題，再把當下已在佇列的題目一起取出（最多 B 題），
    合成一個 BATCH 送給自己的引擎；不為了湊批而等待，所以只有一題時照舊送 SCORE，延遲與不批次相同。
    做法同 llama.cpp tools/server 的 update_slots：每一輪把當時待處理的請求併成一個 batch。
    引擎對 BATCH 回 ERR 時改成逐題 SCORE，只有出錯的那一題失敗。"""

    class Job:
        __slots__ = ("seg", "line", "reply", "err", "done", "t_submit", "t_start", "size")

        def __init__(self, seg: str, line: str):
            self.seg, self.line, self.reply, self.err = seg, line, None, None
            self.done = threading.Event()
            self.t_submit = time.perf_counter()
            self.t_start, self.size = self.t_submit, 1

    def __init__(self, engines: list[Engine], max_batch: int):
        if max_batch < 2:
            raise ValueError(f"max_batch must be >= 2, got {max_batch}")
        self.q: queue.Queue = queue.Queue()
        self.max_batch = max_batch
        for e in engines:
            threading.Thread(target=self._run, args=(e,), daemon=True).start()

    def send(self, qtype: int, markers: list[int], ids: list[int], dump: str | None = None) -> tuple[str, float, int]:
        """送出一題、等到結果，回 (回應行, 排隊毫秒, 所在批次的題數)。"""
        if dump:
            raise laya_kind.BadRequest("dump is not available with --batch")
        job = Batcher.Job(laya_kind.batch_segment(qtype, markers, ids), laya_kind.score_line(qtype, markers, ids))
        self.q.put(job)
        job.done.wait()
        if job.err is not None:
            raise job.err
        return job.reply, (job.t_start - job.t_submit) * 1000, job.size

    def _run(self, eng: Engine):
        while True:
            jobs = [self.q.get()]
            while len(jobs) < self.max_batch:
                try:
                    jobs.append(self.q.get_nowait())
                except queue.Empty:
                    break
            t = time.perf_counter()
            for j in jobs:
                j.t_start, j.size = t, len(jobs)
            try:
                if len(jobs) == 1:
                    replies = [eng.request(jobs[0].line)]
                else:
                    replies = eng.request_lines("BATCH " + " ".join(j.seg for j in jobs), len(jobs))
                    if replies[0].startswith("ERR"):
                        replies = [eng.request(j.line) for j in jobs]
                for j, r in zip(jobs, replies):
                    j.reply = r
            except Exception as e:  # 引擎結束或逾時：這一批都失敗
                for j in jobs:
                    j.err = e if isinstance(e, RuntimeError) else RuntimeError(str(e))
            finally:
                for j in jobs:
                    j.done.set()


class LayaService:
    def __init__(self, model: str, engine_exe: str, threads: int, name: str | None = None,
                 engines: int = 1, cpu_sets: list[set[int]] | None = None, batch: int = 1):
        t0 = time.monotonic()
        meta = GGUFFile(pathlib.Path(model)).metadata
        if meta.get("general.architecture") != laya_kind.ARCH:
            raise ValueError(f"{model}: general.architecture is {meta.get('general.architecture')!r}, not laya")
        self.tok = SpTokenizer.from_json_text(meta["laya.tokenizer.hf_json"])
        tcfg = json.loads(meta["laya.tokenizer.config_json"])
        ids = {}
        for role in ("cls", "sep", "mask"):
            text = tcfg[f"{role}_token"]
            i = self.tok.token_id(text)
            if i is None:
                raise ValueError(f"{role}_token {text!r} is not in the vocabulary")
            ids[role] = i
        self.special = {**ids, "mask_text": tcfg["mask_token"]}
        self.max_len = int(meta["laya.max_len"])
        self.head_max_len = int(meta["laya.head_max_len"])
        self.temperature = [float(v) for v in meta.get("laya.temperature", [1.0, 1.0, 1.0])]
        self.temp_by_options = json.loads(meta.get("laya.temperature_by_options_json") or "{}")
        self.revision = meta.get("laya.source.revision", "")
        self.name = name or pathlib.Path(model).stem
        self.load_s = time.monotonic() - t0
        self.pool = Pool(start_engines([engine_exe, "--serve", "--model", model, "--threads", str(threads)], engines, cpu_sets))
        self.engine = self.pool.items[0]  # /health 回報用；請求一律經 self.pool
        if self.engine.max_len < self.max_len:
            self.close()
            raise RuntimeError(f"engine READY {self.engine.max_len} < laya.max_len {self.max_len}")
        self.batcher = Batcher(self.pool.items, batch) if batch > 1 else None

    def close(self):
        for e in self.pool.items:
            e.close()

    def decide(self, body: dict) -> dict:
        if not isinstance(body, dict) or "questions" not in body:
            raise laya_kind.BadRequest("body must be an object with \"questions\" (and \"state\")")
        qs = body["questions"]
        if not isinstance(qs, dict) or not qs:
            raise laya_kind.BadRequest("\"questions\" must be a non-empty object qid -> question")
        state = body.get("state", "")
        dump = body.get("dump")
        t_all = time.perf_counter()
        if self.batcher is not None and not dump:
            out = self._decide(self.batcher.send, qs, state, None, body)
        else:
            with self.pool.acquire() as eng:
                wait_ms = (time.perf_counter() - t_all) * 1000
                out = self._decide(lambda qt, mk, ids, dn: (eng.request(laya_kind.score_line(qt, mk, ids, dn)), 0.0, 1), qs, state, dump, body)
            out["timing"]["queue_ms"] = round(out["timing"]["queue_ms"] + wait_ms, 3)
        out["timing"]["total_ms"] = round((time.perf_counter() - t_all) * 1000, 3)
        return out

    def _decide(self, send, qs: dict, state, dump, body: dict) -> dict:
        """send(qtype, markers, ids, dump 名稱) 回 (引擎回應行, 排隊毫秒, 批次題數)。"""
        answers, n_tok, tok_ms, eng_ms, fwd_ms, q_ms, bsize = {}, 0, 0.0, 0.0, 0.0, 0.0, 1
        t_all = time.perf_counter()
        for qid, q in qs.items():
            iq = laya_kind.to_internal(qid, q)
            t0 = time.perf_counter()
            ids, markers = laya_kind.build_sequence(self.tok, self.special, state, iq, self.max_len, self.head_max_len)
            t1 = time.perf_counter()
            k = len(laya_kind.render_options(iq))
            if len(markers) != k:
                raise laya_kind.BadRequest(f"question {qid!r}: {k - len(markers)} option(s) fall outside max_len")
            qt = laya_kind.QTYPES[iq["t"]]
            reply, wq, bs = send(qt, markers, ids, f"{dump}.{qid}" if dump else None)
            logits, act, ms = laya_kind.parse_reply(reply)
            q_ms, bsize = q_ms + wq, max(bsize, bs)
            t2 = time.perf_counter()
            temp = laya_kind.temperature_for(self.temperature, self.temp_by_options, qt, k)
            answers[qid] = laya_kind.make_answer(iq, logits, act, temp)
            if body.get("return_ids"):
                answers[qid]["input_ids"], answers[qid]["markers"] = ids, markers
            n_tok += len(ids)
            tok_ms += (t1 - t0) * 1000
            eng_ms += (t2 - t1) * 1000
            fwd_ms += ms
        total = (time.perf_counter() - t_all) * 1000
        return {"model": self.name, "answers": answers, "usage": {"input_tokens": n_tok, "output_tokens": 0},
                "timing": {"tokenize_ms": round(tok_ms, 3), "engine_roundtrip_ms": round(eng_ms, 3),
                           "engine_forward_ms": round(fwd_ms, 3), "queue_ms": round(q_ms, 3), "batch_size": bsize,
                           "total_ms": round(total, 3)}}


def make_handler(svc: LayaService):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[decide] %s %s\n" % (self.address_string(), fmt % args))

        def _send(self, code: int, obj: dict):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send(200, {"status": "ok", "engine": svc.engine.info, "engines": len(svc.pool),
                                 "batch": svc.batcher.max_batch if svc.batcher else 1, "tokenizer_load_s": round(svc.load_s, 3)})
            elif path in ("/v1/models", "/models"):
                self._send(200, {"object": "list", "data": [{"id": svc.name, "object": "model", "owned_by": "strata",
                                                             "arch": laya_kind.ARCH, "revision": svc.revision}]})
            else:
                self._send(404, {"error": {"message": f"no route {path}"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/v1/decide":
                self._send(404, {"error": {"message": f"no route {path}"}})
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n <= 0 or n > MAX_BODY:
                self._send(400 if n <= 0 else 413, {"error": {"message": f"body length {n} (1..{MAX_BODY})"}})
                return
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                self._send(200, svc.decide(body))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                self._send(400, {"error": {"message": f"invalid JSON: {e}"}})
            except laya_kind.BadRequest as e:
                self._send(400, {"error": {"message": str(e)}})
            except RuntimeError as e:
                self._send(500, {"error": {"message": str(e)}})

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Strata decision server (Laya)")
    ap.add_argument("--engine", required=True, help="strata-laya 執行檔")
    ap.add_argument("--model", required=True, help="laya_to_gguf.py 產生的 GGUF")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8096)
    ap.add_argument("--engines", type=int, default=1, help="引擎行程數；每個行程各用 --threads 條執行緒，權重以 mmap 共用")
    ap.add_argument("--engine-cpus", default=None, help="每個引擎綁的 CPU：auto 依實體核平分，或斜線分隔的清單，例如 0-5/6-11（組數須等於 --engines）")
    ap.add_argument("--batch", type=int, default=1, help="每個引擎一次前向最多併幾題（BATCH）；1 為不併，見 Batcher")
    ap.add_argument("--name", default=None, help="對外的模型名稱，預設為檔名")
    a = ap.parse_args(argv)
    if not laya_kind.is_laya_exe(a.engine):
        print(f"[decide] {a.engine}: not a {laya_kind.EXE_PREFIX} executable", file=sys.stderr)
        return 2
    cpu_sets = parse_cpu_sets(a.engine_cpus, a.engines) if a.engine_cpus else None
    svc = LayaService(a.model, a.engine, a.threads, a.name, a.engines, cpu_sets, a.batch)
    srv = BacklogServer((a.host, a.port), make_handler(svc))
    print(f"[decide] {svc.name} on http://{a.host}:{a.port} engine {svc.engine.info.get('engine')} engines {len(svc.pool)} batch {a.batch} "
          f"threads {a.threads} each tokenizer {svc.load_s:.1f} s", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
