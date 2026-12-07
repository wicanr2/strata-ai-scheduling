"""Needle 3 的工具呼叫伺服器：strata-needle 對外的 HTTP 入口。

解碼由這裡逐步驅動：分詞、組 prompt、每步送一個 token 給引擎、取 top-1、遇到停止 token 結束、解析工具呼叫。
文法限制解碼（needle_kind.ToolGrammar）在 <tool_call> 與 </tool_call> 之間限制工具名與參數鍵：要篩選的那一步向引擎取
top-K（grammar_top，預設 64），選第一個合法 token。top-K 依 logit 排序，所以只要裡面有合法 token，結果就與全詞表遮罩相同；
top-K 裡沒有合法 token 時，TRUNC 退回一個位置、重餵同一個 token 取整個詞表，再選第一個合法者，整個詞表都不合法才不限制。
連續請求的工具清單相同時，prompt 前綴相同，引擎以 TRUNC 截回共同前綴，只餵新的部分。

端點：
    GET  /health         {"status": "ok", "engine": INFO 行的欄位}
    GET  /v1/models      OpenAI 式模型清單
    POST /v1/tool_call   {"tools": [...] 或 JSON 字串, "query": "...", "system": 可省, "max_new_tokens": 可省（256）,
                          "return_ids": 可省, "no_cache": 可省（true 時不重用前綴）, "confidence": 可省（預設 true）,
                          "grammar": 可省（預設 true）, "grammar_top": 可省（預設 64，1..詞表大小）}
                         回 {"model", "text", "calls", "stop", "confidence", "confidence_logit", "call_probability", "grammar", "usage", "timing"}；
                         grammar 為 {"enabled", "constrained_steps", "changed_steps", "refetches"}：篩選過的步數、選到的不是第一名的步數、
                         top-K 沒有合法 token 而重取整個詞表的次數；
                         calls 解析失敗為 null；引擎沒有信心頭或請求關閉時 confidence 為 null。
                         confidence 只來自信心頭。call_probability 是 <tool_call> 到 </tool_call>（含兩端標記）每個 token
                         實際選中 token 的機率（未遮罩的分布）乘積；3.2.0 取信心頭與「呼叫的解碼機率」較小者，其解碼機率的定義未公開，這裡不合併。
                         return_ids 時另回每個生成 token 的 log 機率 gen_logprobs

用法：
    python -m serve.needle_server --engine <strata-needle> --model <needle3.cact> [--threads 4] [--host 127.0.0.1] [--port 8097]
只用標準函式庫。尚未實作：grounding gate、工具名正規化（3.2.0 閉源引擎的行為）。
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE.parent) not in sys.path:
    sys.path.insert(0, str(_HERE.parent))

from serve import needle_kind  # noqa: E402
from serve.decide_server import Engine  # noqa: E402
from tools.needle_tokenizer import NeedleTokenizer  # noqa: E402

MAX_BODY = 4 << 20


class NeedleService:
    def __init__(self, model: str, engine_exe: str, threads: int, name: str | None = None):
        t0 = time.monotonic()
        self.tok = NeedleTokenizer.from_cact(model)
        self.im_end = self.tok.token_id(needle_kind.IM_END)
        if self.im_end is None:
            raise ValueError(f"{model}: {needle_kind.IM_END} is not in the vocabulary")
        self.stops = {self.tok.eos_id: "eos", self.im_end: "im_end"}
        self.tc_start = self.tok.token_id(needle_kind.TOOL_CALL_START)
        self.tc_end = self.tok.token_id(needle_kind.TOOL_CALL_END)
        self.tok_bytes = needle_kind.token_byte_table(self.tok)
        self.name = name or pathlib.Path(model).stem
        self.load_s = time.monotonic() - t0
        self.engine = Engine([engine_exe, "--serve", "--model", model, "--threads", str(threads)])
        if self.engine.info.get("arch") != needle_kind.ARCH:
            raise RuntimeError(f"engine arch {self.engine.info.get('arch')!r}, expected {needle_kind.ARCH}")
        self.cur: list[int] = []  # 引擎目前持有的序列
        self.has_conf = self.engine.info.get("confidence") == "1"
        self.vocab = int(self.engine.info.get("vocab", len(self.tok)))

    def _feed_top(self, ids, top: int = 1):
        n, tops, ms, lse = needle_kind.parse_reply(self.engine.request(needle_kind.feed_line(ids, top)))
        self.cur += ids
        if n != len(self.cur):
            msg = f"engine length {n} != server length {len(self.cur)}"
            self.cur = []
            self.engine.request("RESET")
            raise RuntimeError(msg)
        return tops, ms, lse

    def _feed(self, ids):
        tops, ms, lse = self._feed_top(ids)
        return tops[0][0], ms, (tops[0][1] - lse if lse is not None else None)

    def _trunc(self, keep: int):
        reply = self.engine.request(f"TRUNC {keep}")
        if reply != f"OK {keep}":
            self.cur = []
            self.engine.request("RESET")
            raise RuntimeError(f"engine: {reply}")
        self.cur = self.cur[:keep]

    def _step(self, ids, grammar, gtop: int, gs: dict):
        """餵 ids，回 (下一個 token, 其 log 機率, 毫秒)。grammar 要篩選時取 top-gtop 選第一個合法者，見模組說明。"""
        if grammar is None or not grammar.constrained():
            nxt, ms, lp = self._feed(ids)
            return nxt, lp, ms
        tops, ms, lse = self._feed_top(ids, gtop)
        choice = grammar.pick(tops)
        if choice is None and len(tops) < self.vocab:
            gs["refetches"] += 1
            self._trunc(len(self.cur) - 1)
            tops, ms2, lse = self._feed_top([ids[-1]], self.vocab)
            ms += ms2
            choice = grammar.pick(tops)
        if choice is None:  # 整個詞表都沒有合法 token：不限制
            choice = tops[0]
        gs["constrained_steps"] += 1
        gs["changed_steps"] += choice[0] != tops[0][0]
        return choice[0], (choice[1] - lse if lse is not None else None), ms

    def tool_call(self, body: dict) -> dict:
        tools, query, system, max_new = needle_kind.check_body(body)
        use_grammar = body.get("grammar", True)
        gtop = body.get("grammar_top", 64)
        if not isinstance(use_grammar, bool):
            raise needle_kind.BadRequest("\"grammar\" must be a boolean")
        if not isinstance(gtop, int) or isinstance(gtop, bool) or not 1 <= gtop <= self.vocab:
            raise needle_kind.BadRequest(f"\"grammar_top\" must be an integer in 1..{self.vocab}")
        grammar = needle_kind.ToolGrammar(tools, self.tok_bytes, self.tc_start, self.tc_end) if use_grammar else None
        gs = {"enabled": bool(grammar and grammar.enabled), "constrained_steps": 0, "changed_steps": 0, "refetches": 0}
        t_all = time.perf_counter()
        prompt_ids = [self.tok.bos_id] + self.tok.encode(needle_kind.render_prompt(tools, query, system))
        tok_ms = (time.perf_counter() - t_all) * 1000
        if len(prompt_ids) + max_new > self.engine.max_len:
            raise needle_kind.BadRequest(f"prompt {len(prompt_ids)} + max_new_tokens {max_new} exceeds {self.engine.max_len}")
        t1 = time.perf_counter()
        keep = 0 if body.get("no_cache") else min(needle_kind.lcp(self.cur, prompt_ids), len(prompt_ids) - 1)
        if keep != len(self.cur):
            self._trunc(keep)
        nxt, prefill_ms, lp = self._feed(prompt_ids[keep:])
        gen, lps, decode_ms, stop = [], [], 0.0, "max_new"
        while True:
            gen.append(nxt)
            lps.append(lp)
            if nxt in self.stops:
                stop = self.stops[nxt]
                break
            if len(gen) >= max_new:
                break
            if grammar is not None:
                grammar.update(nxt)
            nxt, lp, ms = self._step([nxt], grammar, gtop, gs)
            decode_ms += ms
        conf = conf_logit = None
        conf_ms = 0.0
        if self.has_conf and body.get("confidence", True):
            if stop == "im_end":  # 與 JAX 參考相同：打分的序列含 <|im_end|>
                _, ms, _ = self._feed([nxt])
                decode_ms += ms
            n, conf_logit, conf, conf_ms = needle_kind.parse_conf(self.engine.request("CONF"))
            if n != len(self.cur):
                raise RuntimeError(f"engine length {n} != server length {len(self.cur)}")
        t2 = time.perf_counter()
        text = self.tok.decode([t for t in gen if t not in self.stops])
        call_lp = None
        if self.tc_start in gen and self.tc_end in gen and None not in lps:
            s, e = gen.index(self.tc_start), gen.index(self.tc_end)
            if s < e:
                call_lp = sum(lps[s:e + 1])
        out = {"model": self.name, "text": text, "calls": needle_kind.parse_calls(text), "stop": stop,
               "confidence": None if conf is None else round(conf, 6), "confidence_logit": None if conf_logit is None else round(conf_logit, 6),
               "call_probability": None if call_lp is None else round(math.exp(call_lp), 6), "grammar": gs,
               "usage": {"input_tokens": len(prompt_ids), "output_tokens": len(gen), "reused_prefix_tokens": keep},
               "timing": {"tokenize_ms": round(tok_ms, 3), "engine_prefill_ms": round(prefill_ms, 3),
                          "engine_decode_ms": round(decode_ms, 3), "engine_confidence_ms": round(conf_ms, 3),
                          "engine_roundtrip_ms": round((t2 - t1) * 1000, 3),
                          "total_ms": round((time.perf_counter() - t_all) * 1000, 3)}}
        if body.get("return_ids"):
            out["prompt_ids"], out["gen_ids"] = prompt_ids, gen
            out["gen_logprobs"] = [None if x is None else round(x, 6) for x in lps]
        return out


def make_handler(svc: NeedleService):
    svc_lock = threading.Lock()  # 一次解一題：引擎只有一條序列

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            sys.stderr.write("[needle] %s %s\n" % (self.address_string(), fmt % args))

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
                                                             "arch": needle_kind.ARCH}]})
            else:
                self._send(404, {"error": {"message": f"no route {path}"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/v1/tool_call":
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
                with svc_lock:
                    self._send(200, svc.tool_call(body))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                self._send(400, {"error": {"message": f"invalid JSON: {e}"}})
            except needle_kind.BadRequest as e:
                self._send(400, {"error": {"message": str(e)}})
            except RuntimeError as e:
                self._send(500, {"error": {"message": str(e)}})

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Strata tool-call server (Needle 3)")
    ap.add_argument("--engine", required=True, help="strata-needle 執行檔")
    ap.add_argument("--model", required=True, help="needle3.cact")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--name", default=None, help="對外的模型名稱，預設為檔名")
    a = ap.parse_args(argv)
    if not needle_kind.is_needle_exe(a.engine):
        print(f"[needle] {a.engine}: not a {needle_kind.EXE_PREFIX} executable", file=sys.stderr)
        return 2
    svc = NeedleService(a.model, a.engine, a.threads, a.name)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(svc))
    print(f"[needle] {svc.name} on http://{a.host}:{a.port} engine {svc.engine.info.get('engine')} threads {a.threads} "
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
