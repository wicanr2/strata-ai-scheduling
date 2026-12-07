"""Strata 的決策伺服器：一個打分型引擎（目前是 strata-laya）對外的 HTTP 入口。

serve/server.py 的請求路徑圍繞生成協定（GEN／T／DONE、取樣、chat template）。Laya 這類模型只做一次前向、回各選項分數，
不生成 token，所以另開這個入口，沿用同一套引擎行協定（INFO／READY／ERR／QUIT）與「每個模型一個伺服器」的部署方式。

端點：
    GET  /health      {"status": "ok", "engine": INFO 行的欄位}
    GET  /v1/models   OpenAI 式模型清單
    POST /v1/decide   {"state": <字串或 JSON>, "questions": {<qid>: {"type": "choice"|"score"|"noul", "instructions": ..., "criteria": ...}}}
                      回 {"model", "answers": {<qid>: ...}, "usage": {"input_tokens", "output_tokens": 0}, "timing": {...}}
答案欄位見 serve/laya_kind.py。引擎一次處理一筆，多個題目依序送出。

用法：
    python -m serve.decide_server --engine <strata-laya> --model <laya.gguf> [--threads 8] [--host 127.0.0.1] [--port 8096]
只用標準函式庫（http.server），與 serve/server.py 相同。
"""
from __future__ import annotations

import argparse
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


class Engine:
    """引擎子行程：stdin 送一行請求，stdout 讀一行回應。讀取放在背景執行緒，逾時不會卡住伺服器。"""

    def __init__(self, argv: list[str], ready_timeout: float = 120.0, reply_timeout: float = 60.0):
        self.argv = argv
        self.reply_timeout = reply_timeout
        self.lock = threading.Lock()
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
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


class LayaService:
    def __init__(self, model: str, engine_exe: str, threads: int, name: str | None = None):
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
        self.engine = Engine([engine_exe, "--serve", "--model", model, "--threads", str(threads)])
        if self.engine.max_len < self.max_len:
            raise RuntimeError(f"engine READY {self.engine.max_len} < laya.max_len {self.max_len}")

    def decide(self, body: dict) -> dict:
        if not isinstance(body, dict) or "questions" not in body:
            raise laya_kind.BadRequest("body must be an object with \"questions\" (and \"state\")")
        qs = body["questions"]
        if not isinstance(qs, dict) or not qs:
            raise laya_kind.BadRequest("\"questions\" must be a non-empty object qid -> question")
        state = body.get("state", "")
        dump = body.get("dump")
        answers, n_tok, tok_ms, eng_ms, fwd_ms = {}, 0, 0.0, 0.0, 0.0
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
            line = laya_kind.score_line(qt, markers, ids, f"{dump}.{qid}" if dump else None)
            logits, act, ms = laya_kind.parse_reply(self.engine.request(line))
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
                           "engine_forward_ms": round(fwd_ms, 3), "total_ms": round(total, 3)}}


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
                self._send(200, {"status": "ok", "engine": svc.engine.info, "tokenizer_load_s": round(svc.load_s, 3)})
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
    ap.add_argument("--name", default=None, help="對外的模型名稱，預設為檔名")
    a = ap.parse_args(argv)
    if not laya_kind.is_laya_exe(a.engine):
        print(f"[decide] {a.engine}: not a {laya_kind.EXE_PREFIX} executable", file=sys.stderr)
        return 2
    svc = LayaService(a.model, a.engine, a.threads, a.name)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(svc))
    print(f"[decide] {svc.name} on http://{a.host}:{a.port} engine {svc.engine.info.get('engine')} threads {a.threads} "
          f"tokenizer {svc.load_s:.1f} s", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        svc.engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
