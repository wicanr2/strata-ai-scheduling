"""Gemma 4 E4B 的對話格式、請求檢查與引擎行協定（serve/gemma4_server.py 用）。

render_chat 照 HF google/gemma-4-E4B-it（revision ee0ef60）chat_template.jinja 的純文字子集：
  - 第一則為 system 或 developer 時放進開頭的 system 回合；內容為字串時 trim，為片段陣列時每段 text trim 後補一個空白
  - 其餘 user、assistant、system 各成一個回合；assistant 的角色名是 model，內容去掉 <|channel>…<channel|> 思考段後 trim
  - 連續的 assistant 併成同一個 model 回合
  - add_generation_prompt 時結尾補 <|turn>model\\n
不支援的部分（tools、tool_calls、tool 角色、圖片／音訊／影片片段、reasoning 欄位、enable_thinking）一律拒絕，不猜。
與 HF apply_chat_template 的逐字對拍見實驗 repo 的 ada/tools/gemma4_tokenizer_parity.py。
"""
from __future__ import annotations

import os

ARCH = "gemma4"
EXE_PREFIX = "strata-gemma4"
BOS = "<bos>"
# generation_config.json：eos_token_id [1, 106, 50]，即 <eos>、<turn|>、<|tool_response>
STOP_IDS = (1, 106, 50)
# generation_config.json 的取樣預設
GEN_DEFAULTS = {"temperature": 1.0, "top_k": 64, "top_p": 0.95}
# top_k 關閉（0 或 -1）時，取樣只看引擎回傳的前 TOPK_CAP 名
TOPK_CAP = 1024


class BadRequest(ValueError):
    pass


def _trim(s: str) -> str:
    return s.strip()


def _strip_thinking(text: str) -> str:
    out = ""
    for part in text.split("<channel|>"):
        out += part.split("<|channel>")[0] if "<|channel>" in part else part
    return _trim(out)


def _text_parts(content, where: str) -> list[str]:
    if not isinstance(content, list):
        raise BadRequest(f"{where}: content must be a string or a list of text parts")
    out = []
    for it in content:
        if not isinstance(it, dict) or it.get("type") != "text" or not isinstance(it.get("text", ""), str):
            raise BadRequest(f"{where}: only text content parts are supported")
        out.append(it.get("text", ""))
    return out


def render_chat(messages, add_generation_prompt: bool = True) -> str:
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise BadRequest("messages must be a list of objects")
    for i, m in enumerate(messages):
        role = m.get("role")
        if role not in ("system", "developer", "user", "assistant") or (role == "developer" and i != 0):
            raise BadRequest(f"messages[{i}]: role {role!r} is not supported")
        for k in ("tool_calls", "tool_responses", "reasoning", "reasoning_content"):
            if m.get(k):
                raise BadRequest(f"messages[{i}]: {k} is not supported")
    out = BOS
    loop = messages
    if messages and messages[0]["role"] in ("system", "developer"):
        out += "<|turn>system\n"
        c = messages[0].get("content")
        if isinstance(c, str):
            out += _trim(c)
        elif c is not None:
            out += "".join(_trim(t) + " " for t in _text_parts(c, "messages[0]"))
        out += "<turn|>\n"
        loop = messages[1:]
    prev_role = None
    for i, m in enumerate(loop):
        role = "model" if m["role"] == "assistant" else m["role"]
        if not (role == "model" and prev_role == "assistant"):
            out += "<|turn>" + role + "\n"
        c = m.get("content")
        texts = [] if c is None else [c] if isinstance(c, str) else _text_parts(c, f"messages[{i}]")
        for t in texts:
            out += _strip_thinking(t) if role == "model" else _trim(t)
        nxt = loop[i + 1]["role"] if i + 1 < len(loop) else None
        if not (role == "model" and nxt == "assistant"):
            out += "<turn|>\n"
        prev_role = m["role"]
    if add_generation_prompt:
        out += "<|turn>model\n"
    return out


def sampling(body: dict) -> dict:
    """OpenAI 的取樣欄位；省略時用 generation_config.json 的預設。temperature 0 為貪婪。"""
    out = dict(GEN_DEFAULTS)
    for k in ("temperature", "top_p"):
        if body.get(k) is not None:
            v = body[k]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0 or (k == "top_p" and not 0 < v <= 1):
                raise BadRequest(f"bad {k}")
            out[k] = float(v)
    if body.get("top_k") is not None:
        v = body["top_k"]
        if not isinstance(v, int) or isinstance(v, bool) or v < -1:
            raise BadRequest("bad top_k")
        out["top_k"] = v
    seed = body.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise BadRequest("bad seed")
    out["seed"] = seed
    return out


def engine_top(sp: dict) -> int:
    """這次請求要引擎回幾名"""
    if sp["temperature"] == 0:
        return 1
    k = sp["top_k"]
    return TOPK_CAP if k in (0, -1) else min(k, TOPK_CAP)


def parse_reply(line: str):
    """R seq=S len=N top=id:logit,… lse=X ms=Y → (seq, len, [(id, logit)], lse, ms)"""
    if not line.startswith("R "):
        raise RuntimeError(f"engine: {line}")
    f = dict(p.split("=", 1) for p in line.split()[1:])
    top = [(int(i), float(v)) for i, v in (t.split(":") for t in f["top"].split(","))]
    return int(f["seq"]), int(f["len"]), top, float(f["lse"]), float(f["ms"])


def lcp(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def is_gemma4_exe(exe) -> bool:
    return os.path.basename(str(exe or "")).startswith(EXE_PREFIX)
