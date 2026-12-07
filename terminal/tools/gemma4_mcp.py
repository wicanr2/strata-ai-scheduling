"""Gemma 4 E4B 伺服器（serve/gemma4_server.py）的 MCP 工具：觀察與介入（G6）。

stdio 上的 JSON-RPC 2.0（MCP 2025-06-18，也回 2025-03-26、2024-11-05），只用標準函式庫，所有動作都經伺服器的 HTTP 端點，
不安裝、不啟動任何東西。--url 指向伺服器（預設 http://127.0.0.1:8098，或環境變數 GEMMA4_URL）。

工具：
    gemma4_status              /health：引擎資訊與各序列狀態
    gemma4_models              /v1/models：底座與各 LoRA
    gemma4_chat                /v1/chat/completions：messages 或 prompt，可帶 tools、LoRA（model）、控制向量；回 message、usage、timing（逐請求量測）
    gemma4_probe               /v1/probe：指定層的殘差與注意力輸出；vectors 為 stats（每層每位置的範數、平均、標準差、最大絕對值）、
                               base64（原始 little-endian f32）或 none
    gemma4_deltas              /v1/deltas 與 /v1/cvecs：執行中的 LoRA 與控制向量
    gemma4_lora_load／drop     載入、卸除 LoRA（path 要在伺服器的 --delta-dir 之下）
    gemma4_cvec_load／drop     載入、卸除控制向量（layers：{"層號": 2560 個數或其 base64}）
    gemma4_cvec_from_contrast  正、負兩組 prompt 經 /v1/probe 取指定位置的殘差，向量 = 正組平均 − 負組平均（float64 累加、依序相加），
                               乘上 scale 後以 name 載入（contrastive activation addition，Rimsky et al. 2023）

用法（在 ada 上與伺服器容器共用網路，主機不需要 Python）：
    ssh <ada> docker run -i --rm --name s1lab-gemma4-mcp --network container:<伺服器容器> \\
        -v ~/s1lab/src/strata-ai-scheduling/terminal:/strata:ro s1lab-strata-build:cuda13.0.0 python3 -I /strata/tools/gemma4_mcp.py
"""
from __future__ import annotations

import argparse
import array
import base64
import json
import math
import os
import sys
import threading
import traceback
import urllib.error
import urllib.request

PROTOCOL = "2025-06-18"
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
VERSION = "0.1.0"
HIDDEN = 2560
LAYERS = 42
INSTRUCTIONS = ("Gemma 4 E4B on Strata: chat, read activations (gemma4_probe), and steer them (control vectors, LoRA). "
                "Residual layers are -1 (embeddings), 0..41 (layer outputs) and 42 (after the final norm); attention layers 0..41.")


def log(msg: str) -> None:
    print(f"gemma4_mcp: {msg}", file=sys.stderr, flush=True)


class ToolError(Exception):
    pass


class Client:
    def __init__(self, url: str, timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def call(self, method: str, path: str, body=None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read()).get("error", {}).get("message", "")
            except (ValueError, AttributeError):
                msg = ""
            raise ToolError(f"{method} {path}: HTTP {e.code} {msg}".strip()) from None
        except (urllib.error.URLError, OSError) as e:
            raise ToolError(f"{method} {path}: cannot reach {self.url}: {e}") from None


# ------------------------------------------------------------ 參數檢查


def check(schema: dict, args, where="arguments"):
    t = schema.get("type")
    ok = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list), "string": lambda v: isinstance(v, str),
          "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
          "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool), "boolean": lambda v: isinstance(v, bool)}
    types = t if isinstance(t, list) else [t] if t else []
    if types and not any(ok[x](args) for x in types):
        raise ToolError(f"{where} must be {' or '.join(types)}")
    if "enum" in schema and args not in schema["enum"]:
        raise ToolError(f"{where} must be one of {schema['enum']}")
    if isinstance(args, dict) and "properties" in schema:
        for k in schema.get("required", []):
            if k not in args:
                raise ToolError(f"{where}.{k} is required")
        for k, v in args.items():
            if k not in schema["properties"]:
                if schema.get("additionalProperties") is False:
                    raise ToolError(f"{where}: unknown field {k!r}")
                continue
            check(schema["properties"][k], v, f"{where}.{k}")
    if isinstance(args, list) and "items" in schema:
        for i, v in enumerate(args):
            check(schema["items"], v, f"{where}[{i}]")
    return args


MSGS = {"type": "array", "items": {"type": "object"}, "description": "OpenAI chat messages"}
PROMPT = {"type": "string", "description": "單一 user 訊息"}
MODEL = {"type": "string", "description": "底座名稱或 LoRA 名稱（見 gemma4_models）"}
CVEC = {"type": "string", "description": "控制向量名稱（見 gemma4_deltas）"}
CSCALE = {"type": "number", "description": "控制向量倍率，預設 1"}
LAYERLIST = {"type": "array", "items": {"type": "integer"}}


def obj(props: dict, required=()):
    return {"type": "object", "additionalProperties": False, "properties": props, "required": list(required)}


DEFS = [
    {"name": "gemma4_status", "description": "伺服器與引擎狀態（/health）", "inputSchema": obj({})},
    {"name": "gemma4_models", "description": "可用的 model：底座與各 LoRA（/v1/models）", "inputSchema": obj({})},
    {"name": "gemma4_chat", "description": "對話生成；temperature 預設 0。回 message（含 tool_calls）、finish_reason、usage、timing",
     "inputSchema": obj({"messages": MSGS, "prompt": PROMPT, "model": MODEL, "tools": {"type": "array", "items": {"type": "object"}},
                         "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"}, "seed": {"type": "integer"},
                         "max_tokens": {"type": "integer"}, "stop": {"type": "array", "items": {"type": "string"}},
                         "cvec": CVEC, "cvec_scale": CSCALE, "return_token_ids": {"type": "boolean"}})},
    {"name": "gemma4_probe", "description": "讀激活：指定層的殘差（-1..42）與注意力輸出（0..41，o 投影之前），以及最後一個位置的前幾名",
     "inputSchema": obj({"messages": MSGS, "prompt": PROMPT, "model": MODEL, "cvec": CVEC, "cvec_scale": CSCALE,
                         "resid": LAYERLIST, "attn": LAYERLIST,
                         "positions": {"type": ["string", "array"], "description": "\"last\"（預設）、\"all\" 或位置清單（可負）"},
                         "top_logprobs": {"type": "integer"},
                         "vectors": {"type": "string", "enum": ["stats", "base64", "none"], "description": "預設 stats"},
                         "max_floats": {"type": "integer", "description": "vectors=base64 時回傳的上限，預設 1048576"}})},
    {"name": "gemma4_deltas", "description": "執行中的 LoRA 與控制向量", "inputSchema": obj({})},
    {"name": "gemma4_lora_load", "description": "載入 LoRA（GGUF，path 要在伺服器的 --delta-dir 之下）",
     "inputSchema": obj({"name": {"type": "string"}, "path": {"type": "string"}, "scale": {"type": "number"}}, ["name", "path"])},
    {"name": "gemma4_lora_drop", "description": "卸除 LoRA；有進行中的請求用它時失敗", "inputSchema": obj({"name": {"type": "string"}}, ["name"])},
    {"name": "gemma4_cvec_load", "description": "載入控制向量：layers 為 {\"層號\": 2560 個數或其 base64（little-endian f32）}",
     "inputSchema": obj({"name": {"type": "string"}, "layers": {"type": "object"}}, ["name", "layers"])},
    {"name": "gemma4_cvec_drop", "description": "卸除控制向量", "inputSchema": obj({"name": {"type": "string"}}, ["name"])},
    {"name": "gemma4_cvec_from_contrast",
     "description": "由對照 prompt 產生並載入控制向量：每層向量 = scale ×（positive 平均 − negative 平均），取各 prompt 指定位置的殘差",
     "inputSchema": obj({"name": {"type": "string"}, "layers": LAYERLIST,
                         "positive": {"type": "array", "items": {"type": ["string", "array"]}, "description": "prompt 字串或 messages"},
                         "negative": {"type": "array", "items": {"type": ["string", "array"]}},
                         "model": MODEL, "position": {"type": "integer", "description": "預設 -1（最後一個位置）"},
                         "scale": {"type": "number", "description": "預設 1"}, "replace": {"type": "boolean", "description": "同名已存在時先卸除"}},
                        ["name", "layers", "positive", "negative"])},
]


def messages_of(args) -> list:
    if ("messages" in args) == ("prompt" in args):
        raise ToolError("give exactly one of messages or prompt")
    return args["messages"] if "messages" in args else [{"role": "user", "content": args["prompt"]}]


def floats(b64: str) -> array.array:
    a = array.array("f")
    a.frombytes(base64.b64decode(b64))
    if sys.byteorder != "little":
        a.byteswap()
    return a


def stats(a, rows: int, width: int) -> list:
    out = []
    for r in range(rows):
        x = a[r * width:(r + 1) * width]
        s = math.fsum(x)
        mean = s / width
        var = math.fsum((v - mean) ** 2 for v in x) / width
        out.append({"norm": math.sqrt(math.fsum(v * v for v in x)), "mean": mean, "std": math.sqrt(var), "max_abs": max(abs(v) for v in x)})
    return out


class Tools:
    def __init__(self, client: Client):
        self.c = client
        self.defs = {d["name"]: d for d in DEFS}

    def call(self, name: str, args) -> dict:
        d = self.defs[name]
        args = check(d["inputSchema"], args if args is not None else {})
        return getattr(self, name)(args)

    def gemma4_status(self, _):
        return self.c.call("GET", "/health")

    def gemma4_models(self, _):
        return self.c.call("GET", "/v1/models")

    def gemma4_chat(self, a):
        body = {k: v for k, v in a.items() if k not in ("messages", "prompt")}
        body["messages"] = messages_of(a)
        body.setdefault("temperature", 0)
        r = self.c.call("POST", "/v1/chat/completions", body)
        ch = r["choices"][0]
        out = {"model": r["model"], "message": ch["message"], "finish_reason": ch["finish_reason"], "usage": r["usage"], "timing": r.get("timing")}
        if a.get("return_token_ids"):
            out["prompt_token_ids"], out["token_ids"] = r.get("prompt_token_ids"), ch.get("token_ids")
        if r.get("cvec"):
            out["cvec"], out["cvec_scale"] = r["cvec"], r["cvec_scale"]
        return out

    def gemma4_probe(self, a):
        body = {k: a[k] for k in ("model", "cvec", "cvec_scale", "resid", "attn", "positions", "top_logprobs") if k in a}
        body["messages"] = messages_of(a)
        body["encoding"] = "base64"
        mode = a.get("vectors", "stats")
        cap = a.get("max_floats", 1 << 20)
        r = self.c.call("POST", "/v1/probe", body)
        total = sum(v["shape"][0] * v["shape"][1] for part in ("resid", "attn") for v in r[part].values())
        if mode == "base64" and total > cap:
            raise ToolError(f"probe returned {total} floats, above max_floats {cap}; ask for fewer layers or positions, or use vectors=stats")
        for part in ("resid", "attn"):
            for v in r[part].values():
                if mode == "stats":
                    v["stats"] = stats(floats(v["data"]), v["shape"][0], v["shape"][1])
                if mode != "base64":
                    del v["data"]
        if mode == "base64":
            r["encoding"] = "base64"
        else:
            r.pop("encoding", None)
        return r

    def gemma4_deltas(self, _):
        return {"loras": self.c.call("GET", "/v1/deltas"), "cvecs": self.c.call("GET", "/v1/cvecs")}

    def gemma4_lora_load(self, a):
        return self.c.call("POST", "/v1/deltas", a)

    def gemma4_lora_drop(self, a):
        return self.c.call("DELETE", "/v1/deltas/" + a["name"])

    def gemma4_cvec_load(self, a):
        return self.c.call("POST", "/v1/cvecs", a)

    def gemma4_cvec_drop(self, a):
        return self.c.call("DELETE", "/v1/cvecs/" + a["name"])

    def _acts(self, prompts, layers, pos, model):
        out = []
        for p in prompts:
            msgs = [{"role": "user", "content": p}] if isinstance(p, str) else p
            body = {"messages": msgs, "resid": layers, "positions": [pos], "encoding": "base64", "top_logprobs": 1}
            if model:
                body["model"] = model
            r = self.c.call("POST", "/v1/probe", body)
            out.append({l: floats(r["resid"][str(l)]["data"]) for l in layers})
        return out

    def gemma4_cvec_from_contrast(self, a):
        layers = a["layers"]
        if not layers or len(set(layers)) != len(layers) or not all(0 <= l < LAYERS for l in layers):
            raise ToolError(f"layers must be distinct layer numbers 0..{LAYERS - 1}")
        if not a["positive"] or not a["negative"]:
            raise ToolError("positive and negative must each have at least one prompt")
        pos, scale = a.get("position", -1), a.get("scale", 1.0)
        P = self._acts(a["positive"], layers, pos, a.get("model"))
        N = self._acts(a["negative"], layers, pos, a.get("model"))
        vec, info = {}, {}
        for l in layers:
            sp = [0.0] * HIDDEN
            sn = [0.0] * HIDDEN
            for x in P:
                v = x[l]
                for i in range(HIDDEN):
                    sp[i] += v[i]
            for x in N:
                v = x[l]
                for i in range(HIDDEN):
                    sn[i] += v[i]
            d = array.array("f", (scale * (sp[i] / len(P) - sn[i] / len(N)) for i in range(HIDDEN)))
            info[str(l)] = {"norm": math.sqrt(math.fsum(v * v for v in d)),
                            "positive_mean_norm": math.sqrt(math.fsum((s / len(P)) ** 2 for s in sp))}
            if sys.byteorder != "little":
                d.byteswap()
            vec[str(l)] = base64.b64encode(d.tobytes()).decode("ascii")
        if a.get("replace"):
            try:
                self.c.call("DELETE", "/v1/cvecs/" + a["name"])
            except ToolError:
                pass
        loaded = self.c.call("POST", "/v1/cvecs", {"name": a["name"], "layers": vec})
        return {"name": a["name"], "layers": info, "positive": len(P), "negative": len(N), "position": pos, "scale": scale, "loaded": loaded,
                "data": vec}


class McpServer:
    def __init__(self, tools: Tools, out):
        self.tools = tools
        self.out = out
        self.lock = threading.Lock()
        self.protocol = PROTOCOL

    def send(self, msg: dict) -> None:
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        with self.lock:
            self.out.write(data)
            self.out.flush()

    @staticmethod
    def result(rid, result):
        return {"jsonrpc": "2.0", "id": rid, "result": result}

    @staticmethod
    def error(rid, code, message):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}

    def content(self, res: dict, error: bool) -> dict:
        out = {"content": [{"type": "text", "text": json.dumps(res, indent=1, ensure_ascii=False)}], "isError": error}
        if self.protocol >= "2025-06-18":
            out["structuredContent"] = res
        return out

    def handle(self, msg):
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return self.error(msg.get("id") if isinstance(msg, dict) else None, -32600, "invalid request")
        if "method" not in msg or "id" not in msg:
            return None
        method, rid, params = msg["method"], msg["id"], msg.get("params") or {}
        if not isinstance(params, dict):
            return self.error(rid, -32602, "params must be an object")
        if method == "initialize":
            asked = str(params.get("protocolVersion") or PROTOCOL)
            self.protocol = asked if asked in PROTOCOLS else PROTOCOL
            return self.result(rid, {"protocolVersion": self.protocol, "capabilities": {"tools": {"listChanged": False}},
                                     "serverInfo": {"name": "strata-gemma4", "title": "Strata Gemma 4", "version": VERSION},
                                     "instructions": INSTRUCTIONS})
        if method == "ping":
            return self.result(rid, {})
        if method == "tools/list":
            return self.result(rid, {"tools": DEFS})
        if method == "tools/call":
            name = params.get("name")
            if name not in self.tools.defs:
                return self.error(rid, -32602, f"unknown tool: {name}")
            try:
                return self.result(rid, self.content(self.tools.call(name, params.get("arguments")), error=False))
            except ToolError as e:
                return self.result(rid, self.content({"error": str(e)}, error=True))
            except Exception as e:  # noqa: BLE001 - 程式錯誤不能讓伺服器結束
                log("tool failed:\n" + traceback.format_exc())
                return self.result(rid, self.content({"error": f"internal error in {name}: {e}"}, error=True))
        if method in ("resources/list", "prompts/list"):
            return self.result(rid, {method.split("/")[0]: []})
        return self.error(rid, -32601, f"method not found: {method}")

    def serve(self, inp) -> None:
        for raw in inp:
            line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                self.send(self.error(None, -32700, "parse error"))
                continue
            if isinstance(msg, list):
                out = [r for r in (self.handle(m) for m in msg) if r is not None]
                if out:
                    self.send(out)
            else:
                r = self.handle(msg)
                if r is not None:
                    self.send(r)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MCP tools for the Strata Gemma 4 server")
    ap.add_argument("--url", default=os.environ.get("GEMMA4_URL", "http://127.0.0.1:8098"))
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args(argv)
    McpServer(Tools(Client(a.url, a.timeout)), sys.stdout.buffer).serve(sys.stdin.buffer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
