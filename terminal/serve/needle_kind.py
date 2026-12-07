"""Needle 3 的請求處理：組 prompt、與 strata-needle 的 FEED／TRUNC 行協定、前綴重用、解析工具呼叫。

prompt 照 cactus 7faf26b 的 needle/model/finetune.py render_example（L201-L214）：
    [system 段] <|im_start|>user\\n<tools>{工具 JSON，緊湊格式}</tools>\\n{query}<|im_end|>\\n<|im_start|>assistant\\n
前面加 BOS（needle/model/run.py generate）。輸出遇到 EOS 或 <|im_end|> 停止。

引擎每步回 top-K 的 id 與 logit，貪婪解碼取第一名。
信心：引擎的 CONF 以信心頭對 prompt 加生成內容打分（sigmoid）。打分的序列含 <|im_end|>、不含 EOS，
與 JAX 參考（ada/tools/needle_ref.py）相同。
"""
from __future__ import annotations

import json

EXE_PREFIX = "strata-needle"
ARCH = "needle"
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOLS_START, TOOLS_END = "<tools>", "</tools>"
TOOL_CALL_START, TOOL_CALL_END = "<tool_call>", "</tool_call>"


class BadRequest(ValueError):
    pass


def tools_json(tools) -> str:
    if isinstance(tools, str):
        return tools
    return json.dumps(tools, separators=(",", ":"), ensure_ascii=False)


def render_prompt(tools, query: str, system: str | None = None) -> str:
    system = (system or "").strip()
    prefix = IM_START + "system\n" + system + IM_END + "\n" if system else ""
    return prefix + IM_START + "user\n" + TOOLS_START + tools_json(tools) + TOOLS_END + "\n" + query + IM_END + "\n" + IM_START + "assistant\n"


def parse_calls(text: str):
    """<tool_call> 與 </tool_call> 之間的 JSON；沒有或不合法時回 None。"""
    s, e = text.find(TOOL_CALL_START), text.find(TOOL_CALL_END)
    if s < 0 or e < 0:
        return None
    try:
        return json.loads(text[s + len(TOOL_CALL_START):e])
    except json.JSONDecodeError:
        return None


def check_body(body) -> tuple:
    if not isinstance(body, dict):
        raise BadRequest("body must be an object with \"tools\" and \"query\"")
    tools, query = body.get("tools"), body.get("query")
    if not isinstance(query, str) or not query:
        raise BadRequest("\"query\" must be a non-empty string")
    if not isinstance(tools, (list, str)):
        raise BadRequest("\"tools\" must be a list of tool schemas or a JSON string")
    system = body.get("system")
    if system is not None and not isinstance(system, str):
        raise BadRequest("\"system\" must be a string")
    max_new = body.get("max_new_tokens", 256)
    if not isinstance(max_new, int) or not 1 <= max_new <= 4096:
        raise BadRequest("\"max_new_tokens\" must be an integer in 1..4096")
    return tools, query, system, max_new


def lcp(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def feed_line(ids, top: int = 1, dump: str | None = None) -> str:
    opts = f" top={top}" if top != 1 else ""
    if dump:
        opts += f" dump={dump}"
    return "FEED" + opts + " " + ",".join(map(str, ids))


def parse_reply(line: str):
    """R len=<n> top=<id>:<logit>,... lse=<x> ms=<毫秒> → (n, [(id, logit)], ms, lse)。沒有 lse 時為 None。ERR 行丟 RuntimeError。"""
    if not line.startswith("R "):
        raise RuntimeError(f"engine: {line}")
    kv = dict(p.split("=", 1) for p in line.split()[1:])
    top = [(int(t.split(":")[0]), float(t.split(":")[1])) for t in kv["top"].split(",")]
    return int(kv["len"]), top, float(kv["ms"]), (float(kv["lse"]) if "lse" in kv else None)


def parse_conf(line: str):
    """C len=<n> logit=<x> conf=<p> ms=<毫秒> → (n, logit, conf, ms)。ERR 行丟 RuntimeError。"""
    if not line.startswith("C "):
        raise RuntimeError(f"engine: {line}")
    kv = dict(p.split("=", 1) for p in line.split()[1:])
    return int(kv["len"]), float(kv["logit"]), float(kv["conf"]), float(kv["ms"])


def is_needle_exe(exe) -> bool:
    import os
    return os.path.basename(str(exe or "")).startswith(EXE_PREFIX)
