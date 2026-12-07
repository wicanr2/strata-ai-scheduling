"""Gemma 4 E4B 的 OpenAI 相容伺服器：strata-gemma4 對外的 HTTP 入口（G5），以及觀察與介入的端點（G6）。

分詞、chat template、取樣與停止條件在這裡；引擎只收 token id。一個排程執行緒獨占引擎，
把進行中的請求（至多 --seqs 個，各占一條序列）每步併成一個 BATCH：新請求的 prompt 與其他請求的解碼 token 同一批前向。
序列結束後保留引擎內的 KV，下一個 LoRA 與控制向量都相同的請求以 TRUNC 截回共同前綴重用；截斷超出滑動層環狀緩衝的範圍時改 RESET。
載入、卸除與擷取也在排程執行緒裡、兩步之間執行。

端點：
    GET  /health                 {"status": "ok", "engine": INFO 行的欄位, "slots": 各序列狀態}
    GET  /v1/models              底座與各 LoRA（LoRA 的 parent 是底座），名稱即請求的 model
    POST /v1/chat/completions    messages（見 gemma4_kind.render_chat）、tools、tool_choice（只收 "auto"）、model、max_tokens／max_completion_tokens、
                                 temperature、top_p、top_k、seed、stop、stream、stream_options.include_usage、
                                 skip_special_tokens（預設 true）、return_token_ids（另回 prompt_token_ids、token_ids）、
                                 cvec、cvec_scale（控制向量，見下）
    POST /v1/completions         prompt（字串）與上列取樣欄位；prompt 照 tokenizer.json 編碼（不補 BOS）
  觀察與介入（G6）：
    POST /v1/probe               model、messages 或 prompt、cvec、cvec_scale；resid（層號清單，-1 是詞嵌入、42 是 final norm 之後）、
                                 attn（層號清單 0..41，各頭串接、o 投影之前）、positions（"last"、"all" 或位置清單，預設 "last"）、
                                 top_logprobs（預設 10）、encoding（"base64" 為 little-endian f32，或 "float"）。
                                 整段 prompt 重新前向（RESET），回 prompt_token_ids、tokens、各層各位置的向量、最後一個位置的前幾名
    GET  /v1/deltas              執行中的 LoRA（名稱、路徑、倍率、rank、alpha）
    POST /v1/deltas              {"name", "path", "scale"}：載入 LoRA；path 要在 --delta-dir 之下
    DELETE /v1/deltas/<名稱>      卸除 LoRA；有進行中的請求用它時回 409
    GET  /v1/cvecs               控制向量（名稱、非零的層與各層 L2 範數）
    POST /v1/cvecs               {"name", "data"}（[42][2560] f32 的 base64）或 {"name", "layers": {"層號": 2560 個數或其 base64}}
    DELETE /v1/cvecs/<名稱>       卸除控制向量；有進行中的請求用它時回 409
控制向量加在指定層的輸出上（含 layer_output_scale），倍率為 cvec_scale（預設 1），prompt 與生成的每個位置都加。
取樣欄位省略時用 generation_config.json 的預設（temperature 1.0、top_k 64、top_p 0.95）；temperature 0 為貪婪。
有 tools 時，回應的 message 帶 tool_calls（arguments 為 JSON 字串）、content（工具呼叫以外的文字，沒有則為 null）與 reasoning_content（思考段，有才帶），
finish_reason 為 tool_calls；工具呼叫解析失敗時原文留在 content，另帶 tool_call_error。有 tools 時不支援串流。
n 只支援 1；logprobs、response_format 不支援。

用法：
    python -m serve.gemma4_server --engine <strata-gemma4> --model <BF16 GGUF> --tokenizer <tokenizer.json>
        [--lora 名稱=路徑]… [--delta-dir 目錄]… [--work-dir 目錄] [--ctx 32768] [--chunk 256] [--seqs 2] [--name gemma-4-e4b]
        [--host 127.0.0.1] [--port 8098]
只用標準函式庫。
"""
from __future__ import annotations

import argparse
import array
import base64
import json
import math
import pathlib
import queue
import random
import re
import sys
import tempfile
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
LAYERS, HIDDEN = 42, 2560
PROBE_MAX_FLOATS = 32 << 20  # 一次 probe 回傳的數值上限（128 MiB）
_NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class JobError(Exception):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


class Req:
    def __init__(self, prompt_ids, key, max_tokens, sp, stops, skip_special, tools=False):
        self.prompt_ids = prompt_ids
        self.tools = tools
        self.key = key  # (lora, cvec, cscale)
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


class Job:
    """在排程執行緒裡執行的操作；needs_slot 時拿一條空閒序列給 fn"""

    def __init__(self, fn, needs_slot=False):
        self.fn = fn
        self.needs_slot = needs_slot
        self.done = threading.Event()
        self.result = None
        self.error: Exception | None = None


class Slot:
    def __init__(self, idx):
        self.idx = idx
        self.key = None  # 引擎內這條序列綁的 (lora, cvec, cscale)；None 表示狀態未知，要 RESET
        self.ids: list[int] = []
        self.req: Req | None = None
        self.used = 0.0


def reset_line(idx: int, key) -> str:
    lora, cvec, cscale = key
    return f"RESET seq={idx} lora={lora or 'none'} cvec={cvec or 'none'} cscale={format(cscale, '.9g')}"


class Gemma4Service:
    def __init__(self, a):
        t0 = time.monotonic()
        self.tok = SpTokenizer.from_file(a.tokenizer)
        self.load_s = time.monotonic() - t0
        self.name = a.name
        self.loras: dict[str, dict] = {}
        self.cvecs: dict[str, dict] = {}
        self.delta_dirs = [pathlib.Path(d).resolve() for d in (a.delta_dir or [])]
        self.work = pathlib.Path(a.work_dir or tempfile.mkdtemp(prefix="strata-gemma4-"))
        self.work.mkdir(parents=True, exist_ok=True)
        argv = [a.engine, "--serve", "--model", a.model, "--ctx", str(a.ctx), "--chunk", str(a.chunk), "--seqs", str(a.seqs)]
        for spec in a.lora or []:
            name, _, path = spec.partition("=")
            if not _NAME.match(name) or name == "none" or not path or name in self.loras or name == self.name:
                raise SystemExit(f"bad --lora {spec}")
            self.loras[name] = {"path": path, "scale": 1.0}
            argv += ["--lora", f"{name}={path}"]
        self.engine = Engine(argv, ready_timeout=600.0, reply_timeout=900.0)
        if self.engine.info.get("arch") != gk.ARCH:
            raise RuntimeError(f"engine arch {self.engine.info.get('arch')!r}, expected {gk.ARCH}")
        self.slots = [Slot(i) for i in range(int(self.engine.info["seqs"]))]
        self.cv = threading.Condition()
        self.waiting: list[Req] = []
        self.jobs: list[Job] = []
        self.stopped = False
        threading.Thread(target=self._run, daemon=True).start()

    # ------------------------------------------------------------ 請求
    def model_lora(self, model):
        if model in (None, "", self.name):
            return None
        if model in self.loras:
            return model
        raise gk.BadRequest(f"model {model!r} not found; available: {[self.name] + list(self.loras)}")

    def key_of(self, body: dict):
        lora = self.model_lora(body.get("model"))
        cvec = body.get("cvec")
        if cvec in (None, "", "none"):
            return (lora, None, 0.0)
        if not isinstance(cvec, str) or cvec not in self.cvecs:
            raise gk.BadRequest(f"cvec {cvec!r} not found; available: {list(self.cvecs)}")
        sc = body.get("cvec_scale", 1.0)
        if not isinstance(sc, (int, float)) or isinstance(sc, bool) or not math.isfinite(sc):
            raise gk.BadRequest("bad cvec_scale")
        return (lora, cvec, float(sc))

    def prompt_of(self, body: dict, chat: bool) -> list[int]:
        if chat:
            if body.get("chat_template_kwargs") or body.get("add_generation_prompt") is False:
                raise gk.BadRequest("chat_template_kwargs / add_generation_prompt=false are not supported")
            return self.tok.encode(gk.render_chat(body.get("messages"), tools=body.get("tools")))
        p = body.get("prompt")
        if not isinstance(p, str) or not p:
            raise gk.BadRequest("prompt must be a non-empty string")
        return self.tok.encode(p)

    def build(self, body: dict, chat: bool) -> Req:
        if body.get("n", 1) != 1:
            raise gk.BadRequest("only n=1 is supported")
        for k in ("logprobs", "top_logprobs", "response_format"):
            if body.get(k):
                raise gk.BadRequest(f"{k} is not supported")
        tools = bool(body.get("tools"))
        if body.get("tools") is not None and not chat:
            raise gk.BadRequest("tools need /v1/chat/completions")
        if body.get("tool_choice") not in (None, "auto"):
            raise gk.BadRequest("only tool_choice \"auto\" is supported")
        if tools and body.get("stream"):
            raise gk.BadRequest("stream with tools is not supported")
        prompt_ids = self.prompt_of(body, chat)
        key = self.key_of(body)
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
        return Req(prompt_ids, key, mt, gk.sampling(body), stops, bool(skip), tools)

    def submit(self, r: Req):
        with self.cv:
            if self.stopped:
                raise RuntimeError("engine stopped")
            self.waiting.append(r)
            self.cv.notify()

    def run_job(self, job: Job):
        with self.cv:
            if self.stopped:
                raise RuntimeError("engine stopped")
            self.jobs.append(job)
            self.cv.notify()
        job.done.wait()
        if job.error is not None:
            raise job.error
        return job.result

    # ------------------------------------------------------------ 排程
    def _free_slot(self, key=None, ids=()):
        free = [s for s in self.slots if s.req is None]
        if not free:
            return None
        return max(free, key=lambda s: (s.key == key, gk.lcp(s.ids, list(ids)) if s.key == key else 0, -s.used))

    def _reset(self, slot: Slot, key):
        rep = self.engine.request(reset_line(slot.idx, key))
        slot.ids = []
        if rep != "OK 0":
            slot.key = None
            return rep
        slot.key = key
        return None

    def _jobs(self):
        for job in list(self.jobs):
            slot = None
            if job.needs_slot:
                slot = self._free_slot()
                if slot is None:
                    continue  # 等序列空出來
            try:
                job.result = job.fn(slot)
            except Exception as e:  # noqa: BLE001  錯誤交回呼叫端
                job.error = e
            if slot is not None:
                slot.used = time.monotonic()
            self.jobs.remove(job)
            job.done.set()

    def _admit(self):
        for r in list(self.waiting):
            best = self._free_slot(r.key, r.prompt_ids)
            if best is None:
                return
            keep = min(gk.lcp(best.ids, r.prompt_ids), len(r.prompt_ids) - 1) if best.key == r.key else 0
            ok = False
            if keep > 0:
                ok = self.engine.request(f"TRUNC seq={best.idx} {keep}") == f"OK {keep}"
            self.waiting.remove(r)
            if not ok:
                keep = 0
                err = self._reset(best, r.key)
                if err:
                    self._finish(r, "error", f"engine: {err}")
                    continue
            best.ids = best.ids[:keep]
            best.req = r
            r.slot, r.reused = best, keep
            r.pending = r.prompt_ids[keep:]
            r.t_start = time.perf_counter()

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
                r.slot.ids, r.slot.key = [], None
                self._finish(r, "error", replies[0])
            return
        for r, rep in zip(active, replies):
            seq, n, top, _, _ = gk.parse_reply(rep)
            s = r.slot
            s.ids += r.pending
            if seq != s.idx or n != len(s.ids):
                s.ids, s.key = [], None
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
                while not self.waiting and not self.jobs and all(s.req is None for s in self.slots):
                    self.cv.wait()
            try:
                with self.cv:
                    self._jobs()
                    self._admit()
                self._step()
            except Exception as e:  # 引擎出錯：所有進行中與等待中的請求都失敗
                with self.cv:
                    for r in [s.req for s in self.slots if s.req is not None] + self.waiting:
                        self._finish(r, "error", str(e))
                    self.waiting.clear()
                    for s in self.slots:
                        s.ids, s.key, s.req = [], None, None
                    if self.engine.p.poll() is not None:
                        self.stopped = True
                        for j in self.jobs:
                            j.error = RuntimeError("engine stopped")
                            j.done.set()
                        self.jobs.clear()
                        return

    # ------------------------------------------------------------ 觀察與介入（G6）
    def _in_use(self, which: int, name: str) -> bool:
        return any(r.key[which] == name for r in [s.req for s in self.slots if s.req is not None] + self.waiting)

    def _unbind(self, which: int, name: str):
        """閒置序列綁著 name（LoRA 或控制向量）的，RESET 成什麼都不綁"""
        for s in self.slots:
            if s.req is None and s.key is not None and s.key[which] == name:
                err = self._reset(s, (None, None, 0.0))
                if err:
                    raise JobError(500, f"engine: {err}")

    def probe(self, body: dict) -> dict:
        chat = "messages" in body
        if chat == ("prompt" in body):
            raise gk.BadRequest("give exactly one of messages or prompt")
        ids = self.prompt_of(body, chat)
        if len(ids) > self.engine.max_len:
            raise gk.BadRequest(f"prompt {len(ids)} exceeds context {self.engine.max_len}")
        key = self.key_of(body)

        def layers(k, lo, hi):
            v = body.get(k) or []
            if not isinstance(v, list) or not all(isinstance(x, int) and not isinstance(x, bool) and lo <= x <= hi for x in v) or len(set(v)) != len(v):
                raise gk.BadRequest(f"{k} must be a list of distinct layer numbers in {lo}..{hi}")
            return v

        resid, attn = layers("resid", -1, LAYERS), layers("attn", 0, LAYERS - 1)
        if not resid and not attn:
            raise gk.BadRequest("ask for at least one layer in resid or attn")
        n = len(ids)
        pos = body.get("positions", "last")
        if pos == "last":
            pos = [n - 1]
        elif pos == "all":
            pos = list(range(n))
        elif isinstance(pos, list) and pos and all(isinstance(p, int) and not isinstance(p, bool) and -n <= p < n for p in pos):
            pos = [p % n for p in pos]
        else:
            raise gk.BadRequest(f"positions must be 'last', 'all' or a list of indices in -{n}..{n - 1}")
        enc = body.get("encoding", "base64")
        if enc not in ("base64", "float"):
            raise gk.BadRequest("encoding must be base64 or float")
        topk = body.get("top_logprobs", 10)
        if not isinstance(topk, int) or isinstance(topk, bool) or not 1 <= topk <= 1024:
            raise gk.BadRequest("top_logprobs must be 1..1024")
        width = {l: 8 * (512 if l % 6 == 5 else 256) for l in attn}  # 全域層 5、11、…、41 的 head_dim 512
        if len(pos) * (len(resid) * HIDDEN + sum(width.values())) > PROBE_MAX_FLOATS:
            raise gk.BadRequest(f"probe would return more than {PROBE_MAX_FLOATS} floats; ask for fewer layers or positions")

        def fn(slot: Slot):
            t0 = time.perf_counter()
            err = self._reset(slot, key)
            if err:
                raise JobError(400 if "沒有名為" in err else 500, f"engine: {err}")
            path = self.work / f"probe-{uuid.uuid4().hex[:12]}"
            line = f"FEED seq={slot.idx} top={topk} probe={path}"
            if resid:
                line += " resid=" + ",".join(map(str, resid))
            if attn:
                line += " attn=" + ",".join(map(str, attn))
            rep = self.engine.request(line + " " + ",".join(map(str, ids)))
            if not rep.startswith("R "):
                slot.key = None
                raise JobError(500, f"engine: {rep}")
            slot.ids = list(ids)
            _, _, top, lse, ms = gk.parse_reply(rep)
            files = [pathlib.Path(str(path) + s) for s in (".json", ".resid.f32", ".attn.f32", ".logits.f32")]
            try:
                lay = json.loads(files[0].read_text(encoding="utf-8"))
                rb, ab = files[1].read_bytes(), files[2].read_bytes()
            finally:
                for f in files:
                    f.unlink(missing_ok=True)

            def pack(buf: bytes, base: int, w: int):
                rows = b"".join(buf[(base + p * w) * 4:(base + (p + 1) * w) * 4] for p in pos)
                if enc == "base64":
                    return base64.b64encode(rows).decode("ascii")
                a = array.array("f")
                a.frombytes(rows)
                return a.tolist()

            out_r = {str(l): {"shape": [len(pos), HIDDEN], "data": pack(rb, i * n * HIDDEN, HIDDEN)} for i, l in enumerate(lay["resid"])}
            out_a = {str(b["layer"]): {"shape": [len(pos), b["width"]], "heads": b["heads"], "head_dim": b["head_dim"],
                                       "data": pack(ab, b["offset"], b["width"])} for b in lay["attn"]}
            return {"object": "probe", "model": key[0] or self.name, "cvec": key[1], "cvec_scale": key[2] if key[1] else None,
                    "prompt_token_ids": ids, "tokens": [self.tok.id_to_piece.get(i, "") for i in ids], "positions": pos, "encoding": enc,
                    "dtype": "float32-le", "resid": out_r, "attn": out_a,
                    "top_logprobs": [{"id": i, "token": self.tok.id_to_piece.get(i, ""), "logit": v, "logprob": v - lse} for i, v in top],
                    "timing": {"engine_ms": ms, "total_ms": round((time.perf_counter() - t0) * 1000, 3), "seq": slot.idx}}

        return self.run_job(Job(fn, needs_slot=True))

    def lora_load(self, body: dict) -> dict:
        name, path, scale = body.get("name"), body.get("path"), body.get("scale", 1.0)
        if not isinstance(name, str) or not _NAME.match(name) or name in ("none", self.name):
            raise gk.BadRequest("name must match [A-Za-z0-9._-]{1,64} and differ from none and the base model name")
        if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(scale):
            raise gk.BadRequest("bad scale")
        if not self.delta_dirs:
            raise JobError(403, "loading LoRA at runtime is disabled; start the server with --delta-dir")
        if not isinstance(path, str) or not path:
            raise gk.BadRequest("path must be a string")
        p = pathlib.Path(path).resolve()
        if not any(p.is_relative_to(d) for d in self.delta_dirs) or not p.is_file() or " " in str(p):
            raise JobError(403, f"{path} is not a file under --delta-dir (paths with spaces are not accepted)")

        def fn(_slot):
            if name in self.loras:
                raise JobError(409, f"LoRA {name} already loaded")
            rep = self.engine.request(f"LORA_LOAD name={name} path={p} scale={format(float(scale), '.9g')}")
            if rep != "OK 0":
                raise JobError(400, f"engine: {rep}")
            self.loras[name] = {"path": str(p), "scale": float(scale)}
            return {"id": name, "object": "delta", "path": str(p), "scale": float(scale)}

        return self.run_job(Job(fn))

    def lora_drop(self, name: str) -> dict:
        def fn(_slot):
            if name not in self.loras:
                raise JobError(404, f"LoRA {name} not found")
            if self._in_use(0, name):
                raise JobError(409, f"LoRA {name} is used by a running or queued request")
            self._unbind(0, name)
            rep = self.engine.request(f"LORA_DROP name={name}")
            if rep != "OK 0":
                raise JobError(500, f"engine: {rep}")
            del self.loras[name]
            return {"id": name, "object": "delta", "deleted": True}

        return self.run_job(Job(fn))

    def cvec_load(self, body: dict) -> dict:
        name = body.get("name")
        if not isinstance(name, str) or not _NAME.match(name) or name == "none":
            raise gk.BadRequest("name must match [A-Za-z0-9._-]{1,64} and differ from none")
        vec = array.array("f", bytes(LAYERS * HIDDEN * 4))

        def floats(x, what, count):
            if isinstance(x, str):
                try:
                    raw = base64.b64decode(x, validate=True)
                except ValueError:
                    raise gk.BadRequest(f"{what}: bad base64") from None
                if len(raw) != count * 4:
                    raise gk.BadRequest(f"{what}: expected {count * 4} bytes, got {len(raw)}")
                a = array.array("f")
                a.frombytes(raw)
                return a
            if isinstance(x, list) and len(x) == count and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x):
                return array.array("f", x)
            raise gk.BadRequest(f"{what}: expected {count} numbers or their base64")

        if "data" in body:
            vec = floats(body["data"], "data", LAYERS * HIDDEN)
        elif isinstance(body.get("layers"), dict) and body["layers"]:
            for k, v in body["layers"].items():
                if not re.fullmatch(r"\d{1,2}", k) or int(k) >= LAYERS:
                    raise gk.BadRequest(f"layers: bad layer {k!r}")
                l = int(k)
                vec[l * HIDDEN:(l + 1) * HIDDEN] = floats(v, f"layers[{k}]", HIDDEN)
        else:
            raise gk.BadRequest("give data ([42][2560] f32 as base64) or layers ({layer: 2560 numbers})")
        if not all(math.isfinite(v) for v in vec):
            raise gk.BadRequest("control vector has non-finite values")
        norms = {l: math.sqrt(sum(v * v for v in vec[l * HIDDEN:(l + 1) * HIDDEN])) for l in range(LAYERS)}
        info = {"layers": [l for l in range(LAYERS) if norms[l] > 0], "norms": {str(l): norms[l] for l in range(LAYERS) if norms[l] > 0}}

        def fn(_slot):
            if name in self.cvecs:
                raise JobError(409, f"control vector {name} already loaded")
            path = self.work / f"cvec-{uuid.uuid4().hex[:12]}.f32"
            path.write_bytes(vec.tobytes())
            try:
                rep = self.engine.request(f"CVEC_LOAD name={name} path={path}")
            finally:
                path.unlink(missing_ok=True)
            if rep != "OK 0":
                raise JobError(400, f"engine: {rep}")
            self.cvecs[name] = info
            return {"id": name, "object": "cvec", **info}

        return self.run_job(Job(fn))

    def cvec_drop(self, name: str) -> dict:
        def fn(_slot):
            if name not in self.cvecs:
                raise JobError(404, f"control vector {name} not found")
            if self._in_use(1, name):
                raise JobError(409, f"control vector {name} is used by a running or queued request")
            self._unbind(1, name)
            rep = self.engine.request(f"CVEC_DROP name={name}")
            if rep != "OK 0":
                raise JobError(500, f"engine: {rep}")
            del self.cvecs[name]
            return {"id": name, "object": "cvec", "deleted": True}

        return self.run_job(Job(fn))

    def deltas(self) -> dict:
        rep = self.engine.request("LIST")  # OK loras=名稱:rank:alpha:倍率,… cvecs=… lora_gpu_mib=N
        f = dict(p.split("=", 1) for p in rep.split()[1:]) if rep.startswith("OK ") else {}
        eng = {}
        for it in (f.get("loras", "none").split(",") if f.get("loras", "none") != "none" else []):
            n, r, al, sc = it.split(":")
            eng[n] = {"rank": int(r), "alpha": float(al), "scale": float(sc)}
        data = [{"id": n, "object": "delta", "path": v["path"], **eng.get(n, {"scale": v["scale"]})} for n, v in self.loras.items()]
        return {"object": "list", "data": data, "lora_gpu_mib": float(f.get("lora_gpu_mib", "nan"))}

    # ------------------------------------------------------------ 輸出
    def chat_message(self, r: Req) -> dict:
        """完成的請求 → OpenAI 的 assistant message；有 tools 時解析工具呼叫"""
        if not r.tools:
            return {"role": "assistant", "content": r.text}
        ids = [t for t in r.gen if t not in gk.STOP_IDS]
        p = gk.parse_output(ids, lambda x, skip: self.tok.decode(x, skip_special_tokens=skip))
        content = self.tok.decode(p["content_ids"], skip_special_tokens=r.skip_special)
        m = {"role": "assistant", "content": content if (content.strip() or not p["tool_calls"]) else None}
        if p["tool_calls"]:
            m["tool_calls"] = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                                "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for n, a in p["tool_calls"]]
        if p["reasoning"]:
            m["reasoning_content"] = p["reasoning"]
        if p["error"]:
            m["tool_call_error"] = p["error"]
        return m

    def usage(self, r: Req) -> dict:
        return {"prompt_tokens": len(r.prompt_ids), "completion_tokens": len(r.gen), "total_tokens": len(r.prompt_ids) + len(r.gen)}

    def timing(self, r: Req) -> dict:
        ms = lambda a, b: None if a is None or b is None else round((b - a) * 1000, 3)
        return {"queue_ms": ms(r.t_submit, r.t_start), "first_token_ms": ms(r.t_submit, r.t_first), "total_ms": ms(r.t_submit, r.t_end),
                "engine_ms": round(r.engine_ms, 3), "reused_prefix_tokens": r.reused, "seq": r.slot.idx if r.slot else None}

    def model_name(self, r: Req) -> str:
        return r.key[0] or self.name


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

        def _body(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n <= 0 or n > MAX_BODY:
                self._send(400 if n <= 0 else 413, {"error": {"message": f"body length {n} (1..{MAX_BODY})"}})
                return None
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                self._send(400, {"error": {"message": f"invalid JSON: {e}"}})
                return None
            if not isinstance(body, dict):
                self._send(400, {"error": {"message": "body must be a JSON object"}})
                return None
            return body

        def _call(self, fn, *args):
            try:
                self._send(200, fn(*args))
            except gk.BadRequest as e:
                self._send(400, {"error": {"message": str(e)}})
            except JobError as e:
                self._send(e.code, {"error": {"message": str(e)}})
            except RuntimeError as e:
                self._send(503, {"error": {"message": str(e)}})

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                slots = [{"seq": s.idx, "lora": s.key[0] if s.key else None, "cvec": s.key[1] if s.key else None, "cached_tokens": len(s.ids),
                          "busy": s.req is not None} for s in svc.slots]
                self._send(200, {"status": "ok" if not svc.stopped else "stopped", "engine": svc.engine.info, "slots": slots,
                                 "waiting": len(svc.waiting), "tokenizer_load_s": round(svc.load_s, 3)})
            elif path in ("/v1/models", "/models"):
                data = [{"id": svc.name, "object": "model", "owned_by": "strata", "arch": gk.ARCH, "max_model_len": svc.engine.max_len}]
                data += [{"id": n, "object": "model", "owned_by": "strata", "parent": svc.name, "root": v["path"]} for n, v in list(svc.loras.items())]
                self._send(200, {"object": "list", "data": data})
            elif path == "/v1/deltas":
                self._call(svc.deltas)
            elif path == "/v1/cvecs":
                self._send(200, {"object": "list", "data": [{"id": n, "object": "cvec", **v} for n, v in list(svc.cvecs.items())]})
            else:
                self._send(404, {"error": {"message": f"no route {path}"}})

        def do_DELETE(self):
            path = self.path.split("?", 1)[0]
            for prefix, fn in (("/v1/deltas/", svc.lora_drop), ("/v1/cvecs/", svc.cvec_drop)):
                if path.startswith(prefix) and len(path) > len(prefix):
                    self._call(fn, path[len(prefix):])
                    return
            self._send(404, {"error": {"message": f"no route {path}"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            admin = {"/v1/probe": svc.probe, "/v1/deltas": svc.lora_load, "/v1/cvecs": svc.cvec_load}
            chat = path in ("/v1/chat/completions", "/chat/completions")
            if path not in admin and not chat and path not in ("/v1/completions", "/completions"):
                self._send(404, {"error": {"message": f"no route {path}"}})
                return
            body = self._body()
            if body is None:
                return
            if path in admin:
                self._call(admin[path], body)
                return
            try:
                r = svc.build(body, chat)
                svc.submit(r)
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
                choice["message"] = svc.chat_message(r)
                if choice["message"].get("tool_calls"):
                    choice["finish_reason"] = "tool_calls"
            else:
                choice["text"] = r.text
            out = {"id": rid, "object": "chat.completion" if chat else "text_completion", "created": created, "model": svc.model_name(r),
                   "choices": [choice], "usage": svc.usage(r), "timing": svc.timing(r)}
            if r.key[1]:
                out["cvec"], out["cvec_scale"] = r.key[1], r.key[2]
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
    ap.add_argument("--delta-dir", action="append", help="POST /v1/deltas 可載入的 LoRA 所在目錄，可重複；未指定時停用")
    ap.add_argument("--work-dir", help="probe 與控制向量的暫存檔目錄（預設新建暫存目錄）")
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
          f"tokenizer {svc.load_s:.2f} s work {svc.work}", flush=True)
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
