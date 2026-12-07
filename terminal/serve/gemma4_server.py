"""Gemma 4 E4B 的 OpenAI 相容伺服器：strata-gemma4 對外的 HTTP 入口（G5）。

分詞、chat template、取樣與停止條件在這裡；引擎只收 token id。一個排程執行緒獨占引擎，
把進行中的請求（至多 --seqs 個，各占一條序列）每步併成一個 BATCH：新請求的 prompt 與其他請求的解碼 token 同一批前向。
序列結束後保留引擎內的 KV，下一個同 LoRA 的請求以 TRUNC 截回共同前綴重用；截斷超出滑動層環狀緩衝的範圍時改 RESET。

端點：
    GET  /health                 {"status": "ok", "engine": INFO 行的欄位, "slots": 各序列狀態}
    GET  /v1/models              底座與各 LoRA（LoRA 的 parent 是底座），名稱即請求的 model
    POST /v1/chat/completions    messages（純文字，見 gemma4_kind.render_chat）、model、max_tokens／max_completion_tokens、
                                 temperature、top_p、top_k、seed、stop、stream、stream_options.include_usage、
                                 skip_special_tokens（預設 true）、return_token_ids（另回 prompt_token_ids、token_ids）
    POST /v1/completions         prompt（字串）與上列取樣欄位；prompt 照 tokenizer.json 編碼（不補 BOS）
取樣欄位省略時用 generation_config.json 的預設（temperature 1.0、top_k 64、top_p 0.95）；temperature 0 為貪婪。
n 只支援 1；logprobs、tools 不支援。

用法：
    python -m serve.gemma4_server --engine <strata-gemma4> --model <BF16 GGUF> --tokenizer <tokenizer.json>
        [--lora 名稱=路徑]… [--ctx 32768] [--chunk 256] [--seqs 2] [--name gemma-4-e4b] [--host 127.0.0.1] [--port 8098]
只用標準函式庫。
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import queue
import random
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from serve import gemma4_kind as gk  # noqa: E402
from serve.decide_server import Engine  # noqa: E402
from tools.sp_tokenizer import SpTokenizer  # noqa: E402

MAX_BODY = 8 << 20


class Req:
    def __init__(self, prompt_ids, lora, max_tokens, sp, stops, skip_special):
        self.prompt_ids = prompt_ids
        self.lora = lora
        self.max_tokens = max_tokens
        self.sp = sp
        self.top = gk.engine_top(sp)
        self.rng = random.Random(sp["seed"]) if sp["seed"] is not None else random.Random()
        self.stops = stops
        self.skip_special = skip_special
        self.gen: list[int] = []
        self.pending: list[int] = []
        self.slot = None
        self.reused = 0
        self.finish = None
        self.error = None
        self.text = ""
        self.events: queue.Queue = queue.Queue()  # 每產生一個 token 放一次 None，結束放 "done"
        self.t_submit = time.perf_counter()
        self.t_start = self.t_first = self.t_end = None
        self.engine_ms = 0.0


class Slot:
    def __init__(self, idx):
        self.idx = idx
        self.lora = None
        self.ids: list[int] = []
        self.req: Req | None = None
        self.used = 0.0


class Gemma4Service:
    def __init__(self, a):
        t0 = time.monotonic()
        self.tok = SpTokenizer.from_file(a.tokenizer)
        self.load_s = time.monotonic() - t0
        self.name = a.name
        self.loras = {}
        argv = [a.engine, "--serve", "--model", a.model, "--ctx", str(a.ctx), "--chunk", str(a.chunk), "--seqs", str(a.seqs)]
        for spec in a.lora or []:
            name, _, path = spec.partition("=")
            if not name or not path or name in self.loras or name == self.name:
                raise SystemExit(f"bad --lora {spec}")
            self.loras[name] = path
            argv += ["--lora", f"{name}={path}"]
        self.engine = Engine(argv, ready_timeout=600.0, reply_timeout=900.0)
        if self.engine.info.get("arch") != gk.ARCH:
            raise RuntimeError(f"engine arch {self.engine.info.get('arch')!r}, expected {gk.ARCH}")
        self.slots = [Slot(i) for i in range(int(self.engine.info["seqs"]))]
        self.cv = threading.Condition()
        self.waiting: list[Req] = []
        self.stopped = False
        threading.Thread(target=self._run, daemon=True).start()

    # ------------------------------------------------------------ 請求
    def model_lora(self, model):
        if model in (None, "", self.name):
            return None
        if model in self.loras:
            return model
        raise gk.BadRequest(f"model {model!r} not found; available: {[self.name] + list(self.loras)}")

    def build(self, body: dict, chat: bool) -> Req:
        if body.get("n", 1) != 1:
            raise gk.BadRequest("only n=1 is supported")
        for k in ("tools", "tool_choice", "logprobs", "top_logprobs", "response_format"):
            if body.get(k):
                raise gk.BadRequest(f"{k} is not supported")
        if chat:
            if body.get("chat_template_kwargs") or body.get("add_generation_prompt") is False:
                raise gk.BadRequest("chat_template_kwargs / add_generation_prompt=false are not supported")
            prompt_ids = self.tok.encode(gk.render_chat(body.get("messages")))
        else:
            p = body.get("prompt")
            if not isinstance(p, str) or not p:
                raise gk.BadRequest("prompt must be a non-empty string")
            prompt_ids = self.tok.encode(p)
        lora = self.model_lora(body.get("model"))
        room = self.engine.max_len - len(prompt_ids)
        mt = body.get("max_completion_tokens", body.get("max_tokens"))
        if mt is None:
            mt = room
        if not isinstance(mt, int) or isinstance(mt, bool) or mt < 1:
            raise gk.BadRequest("bad max_tokens")
        if mt > room:
            raise gk.BadRequest(f"prompt {len(prompt_ids)} + max_tokens {mt} exceeds context {self.engine.max_len}")
        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        if not isinstance(stops, list) or not all(isinstance(s, str) and s for s in stops) or len(stops) > 16:
            raise gk.BadRequest("bad stop")
        skip = body.get("skip_special_tokens", True)
        return Req(prompt_ids, lora, mt, gk.sampling(body), stops, bool(skip))

    def submit(self, r: Req):
        with self.cv:
            if self.stopped:
                raise RuntimeError("engine stopped")
            self.waiting.append(r)
            self.cv.notify()

    # ------------------------------------------------------------ 排程
    def _admit(self):
        for r in list(self.waiting):
            free = [s for s in self.slots if s.req is None]
            if not free:
                return
            best = max(free, key=lambda s: (s.lora == r.lora, gk.lcp(s.ids, r.prompt_ids) if s.lora == r.lora else 0, -s.used))
            keep = min(gk.lcp(best.ids, r.prompt_ids), len(r.prompt_ids) - 1) if best.lora == r.lora else 0
            ok = False
            if keep > 0:
                ok = self.engine.request(f"TRUNC seq={best.idx} {keep}") == f"OK {keep}"
            if not ok:
                keep = 0
                rep = self.engine.request(f"RESET seq={best.idx} lora={r.lora or 'none'}")
                if rep != "OK 0":
                    raise RuntimeError(f"engine: {rep}")
                best.lora = r.lora
            best.ids = best.ids[:keep]
            best.req = r
            r.slot, r.reused = best, keep
            r.pending = r.prompt_ids[keep:]
            r.t_start = time.perf_counter()
            self.waiting.remove(r)

    def _sample(self, r: Req, top):
        sp = r.sp
        if sp["temperature"] == 0:
            return top[0][0]
        k = len(top) if sp["top_k"] in (0, -1) else min(sp["top_k"], len(top))
        cand = top[:k]
        t = sp["temperature"]
        m = cand[0][1]
        w = [math.exp((v - m) / t) for _, v in cand]
        z = sum(w)
        if sp["top_p"] < 1.0:
            acc, n = 0.0, 0
            for x in w:
                acc += x / z
                n += 1
                if acc >= sp["top_p"]:
                    break
            cand, w = cand[:n], w[:n]
        return r.rng.choices([i for i, _ in cand], weights=w, k=1)[0]

    def _finish(self, r: Req, reason, error=None):
        r.finish, r.error = reason, error
        r.t_end = time.perf_counter()
        if r.slot is not None:
            r.slot.req = None
            r.slot.used = time.monotonic()
        r.events.put("done")

    def _text(self, r: Req) -> str:
        ids = [t for t in r.gen if t not in gk.STOP_IDS]
        return self.tok.decode(ids, skip_special_tokens=r.skip_special)

    def _step(self):
        active = [s.req for s in self.slots if s.req is not None]
        if not active:
            return
        line = f"BATCH top={max(r.top for r in active)} " + " ".join(f"{r.slot.idx}:{','.join(map(str, r.pending))}" for r in active)
        t0 = time.perf_counter()
        replies = self.engine.request_lines(line, len(active))
        ms = (time.perf_counter() - t0) * 1000
        if len(replies) == 1 and replies[0].startswith("ERR"):
            for r in active:
                r.slot.ids, r.slot.lora = [], None
                self._finish(r, "error", replies[0])
            return
        for r, rep in zip(active, replies):
            seq, n, top, _, _ = gk.parse_reply(rep)
            s = r.slot
            s.ids += r.pending
            if seq != s.idx or n != len(s.ids):
                s.ids, s.lora = [], None
                self._finish(r, "error", f"engine length {n} != server length {len(s.ids)}")
                continue
            r.engine_ms += ms
            if r.t_first is None:
                r.t_first = time.perf_counter()
            tok = self._sample(r, top)
            r.gen.append(tok)
            r.pending = [tok]
            if tok in gk.STOP_IDS:
                r.text = self._text(r)
                self._finish(r, "stop")
                continue
            r.text = self._text(r)
            cut = min((r.text.find(x) for x in r.stops if x in r.text), default=-1)
            if cut >= 0:
                r.text = r.text[:cut]
                self._finish(r, "stop")
                continue
            if len(r.gen) >= r.max_tokens:
                self._finish(r, "length")
                continue
            r.events.put(None)

    def _run(self):
        while True:
            with self.cv:
                while not self.waiting and all(s.req is None for s in self.slots):
                    self.cv.wait()
            try:
                with self.cv:
                    self._admit()
                self._step()
            except Exception as e:  # 引擎出錯：所有進行中與等待中的請求都失敗
                with self.cv:
                    for r in [s.req for s in self.slots if s.req is not None] + self.waiting:
                        self._finish(r, "error", str(e))
                    self.waiting.clear()
                    for s in self.slots:
                        s.ids, s.lora, s.req = [], None, None
                    if self.engine.p.poll() is not None:
                        self.stopped = True
                        return

    # ------------------------------------------------------------ 輸出
    def usage(self, r: Req) -> dict:
        return {"prompt_tokens": len(r.prompt_ids), "completion_tokens": len(r.gen), "total_tokens": len(r.prompt_ids) + len(r.gen)}

    def timing(self, r: Req) -> dict:
        ms = lambda a, b: None if a is None or b is None else round((b - a) * 1000, 3)
        return {"queue_ms": ms(r.t_submit, r.t_start), "first_token_ms": ms(r.t_submit, r.t_first), "total_ms": ms(r.t_submit, r.t_end),
                "engine_ms": round(r.engine_ms, 3), "reused_prefix_tokens": r.reused, "seq": r.slot.idx if r.slot else None}

    def model_name(self, r: Req) -> str:
        return r.lora or self.name


def make_handler(svc: Gemma4Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[gemma4] %s %s\n" % (self.address_string(), fmt % args))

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
                slots = [{"seq": s.idx, "lora": s.lora, "cached_tokens": len(s.ids), "busy": s.req is not None} for s in svc.slots]
                self._send(200, {"status": "ok" if not svc.stopped else "stopped", "engine": svc.engine.info, "slots": slots,
                                 "waiting": len(svc.waiting), "tokenizer_load_s": round(svc.load_s, 3)})
            elif path in ("/v1/models", "/models"):
                data = [{"id": svc.name, "object": "model", "owned_by": "strata", "arch": gk.ARCH, "max_model_len": svc.engine.max_len}]
                data += [{"id": n, "object": "model", "owned_by": "strata", "parent": svc.name, "root": p} for n, p in svc.loras.items()]
                self._send(200, {"object": "list", "data": data})
            else:
                self._send(404, {"error": {"message": f"no route {path}"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            chat = path in ("/v1/chat/completions", "/chat/completions")
            if not chat and path not in ("/v1/completions", "/completions"):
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
                if not isinstance(body, dict):
                    raise gk.BadRequest("body must be a JSON object")
                r = svc.build(body, chat)
                svc.submit(r)
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                self._send(400, {"error": {"message": f"invalid JSON: {e}"}})
                return
            except gk.BadRequest as e:
                self._send(400, {"error": {"message": str(e)}})
                return
            except RuntimeError as e:
                self._send(503, {"error": {"message": str(e)}})
                return
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            if body.get("stream"):
                self._stream(svc, r, rid, created, chat, bool((body.get("stream_options") or {}).get("include_usage")))
                return
            while r.events.get() != "done":
                pass
            if r.finish == "error":
                self._send(500, {"error": {"message": r.error}})
                return
            choice = {"index": 0, "finish_reason": r.finish}
            if chat:
                choice["message"] = {"role": "assistant", "content": r.text}
            else:
                choice["text"] = r.text
            out = {"id": rid, "object": "chat.completion" if chat else "text_completion", "created": created, "model": svc.model_name(r),
                   "choices": [choice], "usage": svc.usage(r), "timing": svc.timing(r)}
            if body.get("return_token_ids"):
                out["prompt_token_ids"], choice["token_ids"] = r.prompt_ids, r.gen
            self._send(200, out)

        def _stream(self, svc, r, rid, created, chat, include_usage):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            obj = "chat.completion.chunk" if chat else "text_completion"
            sent = 0
            first = True

            def emit(delta_text, finish=None):
                if chat:
                    d = {"role": "assistant", "content": delta_text} if first else {"content": delta_text}
                    ch = {"index": 0, "delta": d if (delta_text or first) else {}, "finish_reason": finish}
                else:
                    ch = {"index": 0, "text": delta_text, "finish_reason": finish}
                ev = {"id": rid, "object": obj, "created": created, "model": svc.model_name(r), "choices": [ch]}
                self.wfile.write(b"data: " + json.dumps(ev, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()

            try:
                while True:
                    ev = r.events.get()
                    text = r.text
                    if ev == "done":
                        if r.finish == "error":
                            self.wfile.write(b"data: " + json.dumps({"error": {"message": r.error}}).encode("utf-8") + b"\n\n")
                        else:
                            emit(text[sent:], r.finish)
                            if include_usage:
                                u = {"id": rid, "object": obj, "created": created, "model": svc.model_name(r), "choices": [], "usage": svc.usage(r)}
                                self.wfile.write(b"data: " + json.dumps(u).encode("utf-8") + b"\n\n")
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
                    # 尚未完整的 UTF-8（U+FFFD 結尾）或可能是停止字串開頭的尾巴先不送
                    hold = len(text)
                    if text.endswith("�"):
                        hold = len(text.rstrip("�"))
                    for s in r.stops:
                        for k in range(min(len(s) - 1, hold), 0, -1):
                            if text[:hold].endswith(s[:k]):
                                hold -= k
                                break
                    if hold > sent:
                        emit(text[sent:hold])
                        first = False
                        sent = hold
            except (BrokenPipeError, ConnectionResetError):
                pass  # 客戶端斷線；請求仍會跑完並釋放序列

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Strata OpenAI-compatible server (Gemma 4 E4B)")
    ap.add_argument("--engine", required=True, help="strata-gemma4 執行檔")
    ap.add_argument("--model", required=True, help="BF16 GGUF")
    ap.add_argument("--tokenizer", required=True, help="HF 的 tokenizer.json")
    ap.add_argument("--lora", action="append", help="名稱=adapter GGUF，可重複；名稱即請求的 model")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seqs", type=int, default=2)
    ap.add_argument("--name", default="gemma-4-e4b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8098)
    a = ap.parse_args(argv)
    if not gk.is_gemma4_exe(a.engine):
        print(f"[gemma4] {a.engine}: not a {gk.EXE_PREFIX} executable", file=sys.stderr)
        return 2
    svc = Gemma4Service(a)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(svc))
    print(f"[gemma4] {svc.name} (+{len(svc.loras)} LoRA) on http://{a.host}:{a.port} seqs {len(svc.slots)} ctx {svc.engine.max_len} "
          f"tokenizer {svc.load_s:.2f} s", flush=True)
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
