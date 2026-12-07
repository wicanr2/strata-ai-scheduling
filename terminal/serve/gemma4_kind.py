"""Gemma 4 E4B 的對話格式、工具呼叫、請求檢查與引擎行協定（serve/gemma4_server.py 用）。

render_chat 照 HF google/gemma-4-E4B-it（revision ee0ef60）chat_template.jinja，enable_thinking 關閉：
  - 有 tools 或第一則為 system／developer 時，開頭放一個 system 回合：system 內容（字串 trim；片段陣列每段 text trim 後補一個空白），
    接著每個工具一段 <|tool>declaration:…<tool|>（format_function_declaration，鍵依 jinja dictsort 不分大小寫排序）
  - 其餘 user、assistant、system 各成一個回合；assistant 的角色名是 model，內容去掉 <|channel>…<channel|> 思考段後 trim
  - assistant 的 tool_calls 寫成 <|tool_call>call:名稱{鍵:值,…}<tool_call|>；arguments 可為 JSON 物件或其字串
  - 緊接在 tool_calls 之後的 tool 訊息寫成 <|tool_response>response:名稱{value:…}<tool_response|>，名稱依 tool_call_id 對回
  - 連續的 assistant 併成同一個 model 回合；工具回應之後沒有內容也沒有下一則時，model 回合不關閉
  - add_generation_prompt 時，若最後不是工具呼叫或工具回應，結尾補 <|turn>model\\n
不支援的部分（reasoning 欄位、tool_responses 舊格式、圖片／音訊／影片片段、enable_thinking）一律拒絕，不猜。
與 HF apply_chat_template 的逐字對拍見實驗 repo 的 ada/tools/gemma4_tokenizer_parity.py。

parse_output 把生成的 token 切成思考段（<|channel>…<channel|>）、工具呼叫（<|tool_call>…<tool_call|>）與一般內容；
工具呼叫的參數照 format_argument 的寫法解析：字串以 <|"|> 包住，鍵不加引號，另有數字、true、false、null、{…}、[…]。
"""
from __future__ import annotations

import json
import os

ARCH = "gemma4"
EXE_PREFIX = "strata-gemma4"
BOS = "<bos>"
# generation_config.json：eos_token_id [1, 106, 50]，即 <eos>、<turn|>、<|tool_response>
STOP_IDS = (1, 106, 50)
# tokenizer.json 的 added token
TOOL_CALL, TOOL_CALL_END, CHANNEL, CHANNEL_END = 48, 49, 100, 101
Q = '<|"|>'
# generation_config.json 的取樣預設
GEN_DEFAULTS = {"temperature": 1.0, "top_k": 64, "top_p": 0.95}
# top_k 關閉（0 或 -1）時，取樣只看引擎回傳的前 TOPK_CAP 名
TOPK_CAP = 1024


class BadRequest(ValueError):
    pass


_MISSING = object()


def _g(v, k):
    """jinja 的 v['k']：v 不是 dict 或沒有 k 時為 undefined"""
    return v[k] if isinstance(v, dict) and k in v else _MISSING


def _s(x) -> str:
    """jinja 的 {{ x }}：undefined 為空字串"""
    return "" if x is _MISSING else str(x)


def _up(x) -> str:
    """jinja 的 x | upper"""
    return _s(x).upper()


def _truthy(x) -> bool:
    return x is not _MISSING and bool(x)


def _dictsort(d: dict):
    """jinja 的 dictsort（case_sensitive=False，依鍵）"""
    return sorted(d.items(), key=lambda kv: kv[0].lower() if isinstance(kv[0], str) else kv[0])


def _trim(s: str) -> str:
    return s.strip()


def _strip_thinking(text: str) -> str:
    out = ""
    for part in text.split("<channel|>"):
        out += part.split("<|channel>")[0] if "<|channel>" in part else part
    return _trim(out)


def format_argument(arg, escape_keys: bool = True) -> str:
    if arg is None:
        return "null"
    if isinstance(arg, str):
        return Q + arg + Q
    if isinstance(arg, bool):
        return "true" if arg else "false"
    if isinstance(arg, dict):
        return "{" + ",".join((Q + k + Q if escape_keys else k) + ":" + format_argument(v, escape_keys) for k, v in _dictsort(arg)) + "}"
    if isinstance(arg, (list, tuple)):
        return "[" + ",".join(format_argument(v, escape_keys) for v in arg) + "]"
    return str(arg)


def _quoted_list(items) -> str:
    return ",".join(Q + _s(x) + Q for x in items)


def _format_parameters(properties: dict, filter_keys: bool = False) -> str:
    standard = ("description", "type", "properties", "required", "nullable")
    out = ""
    first = True
    for key, value in _dictsort(properties):
        if filter_keys and key in standard:
            continue
        if not first:
            out += ","
        first = False
        out += f"{key}:{{"
        parts = []
        if _truthy(_g(value, "description")):
            parts.append("description:" + Q + _s(_g(value, "description")) + Q)
        t = _up(_g(value, "type"))
        if t == "STRING":
            if _truthy(_g(value, "enum")):
                parts.append("enum:" + format_argument(value["enum"]))
        elif t == "ARRAY":
            items = _g(value, "items")
            if isinstance(items, dict) and items:
                sub = []
                for ik, iv in _dictsort(items):
                    if iv is None:
                        continue
                    if ik == "properties":
                        sub.append("properties:{" + (_format_parameters(iv) if isinstance(iv, dict) else "") + "}")
                    elif ik == "required":
                        sub.append("required:[" + _quoted_list(iv) + "]")
                    elif ik == "type":
                        sub.append("type:" + format_argument(iv.upper() if isinstance(iv, str) else [_up(x) for x in iv]))
                    else:
                        sub.append(f"{ik}:" + format_argument(iv))
                parts.append("items:{" + ",".join(sub) + "}")
        if _truthy(_g(value, "nullable")):
            parts.append("nullable:true")
        if t == "OBJECT":
            props = _g(value, "properties")
            if isinstance(props, dict):
                parts.append("properties:{" + _format_parameters(props) + "}")
            elif isinstance(value, dict):
                parts.append("properties:{" + _format_parameters(value, filter_keys=True) + "}")
            if _truthy(_g(value, "required")):
                parts.append("required:[" + _quoted_list(value["required"]) + "]")
        parts.append("type:" + Q + t + Q + "}")
        out += ",".join(parts)
    return out


def format_function_declaration(tool: dict) -> str:
    f = tool["function"]
    out = "declaration:" + _s(_g(f, "name")) + "{description:" + Q + _s(_g(f, "description")) + Q
    params = _g(f, "parameters")
    if _truthy(params):
        out += ",parameters:{"
        if _truthy(_g(params, "properties")):
            out += "properties:{" + _format_parameters(params["properties"]) + "},"
        if _truthy(_g(params, "required")):
            out += "required:[" + _quoted_list(params["required"]) + "],"
        if _truthy(_g(params, "type")):
            out += "type:" + Q + _up(params["type"]) + Q + "}"
    if "response" in f:
        r = f["response"]
        out += ",response:{"
        if _truthy(_g(r, "description")):
            out += "description:" + Q + _s(r["description"]) + Q + ","
        if _up(_g(r, "type")) == "OBJECT":
            out += "type:" + Q + _up(r["type"]) + Q + "}"
    return (out + "}").strip()


def _format_tool_response(name: str, response) -> str:
    if isinstance(response, dict):
        body = "response:" + name + "{" + ",".join(f"{k}:" + format_argument(v, escape_keys=False) for k, v in _dictsort(response)) + "}"
    else:
        body = "response:" + name + "{value:" + format_argument(response, escape_keys=False) + "}"
    return "<|tool_response>" + body + "<tool_response|>"


def _text_parts(content, where: str) -> list[str]:
    if not isinstance(content, list):
        raise BadRequest(f"{where}: content must be a string or a list of text parts")
    out = []
    for it in content:
        if not isinstance(it, dict) or it.get("type") != "text" or not isinstance(it.get("text", ""), str):
            raise BadRequest(f"{where}: only text content parts are supported")
        out.append(it.get("text", ""))
    return out


def check_tools(tools) -> list:
    """OpenAI 的 tools：[{"type": "function", "function": {"name", "description", "parameters"}}]"""
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise BadRequest("tools must be a list")
    for i, t in enumerate(tools):
        f = t.get("function") if isinstance(t, dict) else None
        if not isinstance(t, dict) or t.get("type", "function") != "function" or not isinstance(f, dict):
            raise BadRequest(f"tools[{i}]: only function tools are supported")
        if not isinstance(f.get("name"), str) or not f["name"]:
            raise BadRequest(f"tools[{i}]: function.name must be a non-empty string")
        p = f.get("parameters")
        if p is not None and not isinstance(p, dict):
            raise BadRequest(f"tools[{i}]: function.parameters must be an object")
        try:
            format_function_declaration(t)
        except (AttributeError, TypeError, KeyError) as e:
            raise BadRequest(f"tools[{i}]: cannot render declaration: {e}") from None
    return tools


def _tool_calls(m: dict, i: int) -> list:
    calls = m.get("tool_calls") or []
    if m["role"] != "assistant" or not isinstance(calls, list):
        raise BadRequest(f"messages[{i}]: tool_calls must be a list on an assistant message")
    out = []
    for j, tc in enumerate(calls):
        f = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise BadRequest(f"messages[{i}].tool_calls[{j}]: function.name is required")
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                raise BadRequest(f"messages[{i}].tool_calls[{j}]: arguments is not valid JSON") from None
        if args is not None and not isinstance(args, dict):
            raise BadRequest(f"messages[{i}].tool_calls[{j}]: arguments must be a JSON object")
        out.append({"id": tc.get("id"), "name": f["name"], "arguments": args})
    return out


def render_chat(messages, add_generation_prompt: bool = True, tools=None) -> str:
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise BadRequest("messages must be a list of objects")
    tools = check_tools(tools)
    for i, m in enumerate(messages):
        role = m.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool") or (role == "developer" and i != 0):
            raise BadRequest(f"messages[{i}]: role {role!r} is not supported")
        for k in ("tool_responses", "reasoning", "reasoning_content"):
            if m.get(k):
                raise BadRequest(f"messages[{i}]: {k} is not supported")
    out = BOS
    loop = messages
    prev_type = None
    if tools or (messages and messages[0]["role"] in ("system", "developer")):
        out += "<|turn>system\n"
        if messages and messages[0]["role"] in ("system", "developer"):
            c = messages[0].get("content")
            if isinstance(c, str):
                out += _trim(c)
            elif c is not None:
                out += "".join(_trim(t) + " " for t in _text_parts(c, "messages[0]"))
            loop = messages[1:]
        for t in tools:
            out += "<|tool>" + format_function_declaration(t) + "<tool|>"
        if tools:
            prev_type = "tool"
        out += "<turn|>\n"
    off = len(messages) - len(loop)
    # tool 訊息只能緊接在帶 tool_calls 的 assistant（或另一則 tool）之後
    for i, m in enumerate(loop):
        if m["role"] == "tool":
            j = i - 1
            while j >= 0 and loop[j]["role"] == "tool":
                j -= 1
            if j < 0 or loop[j]["role"] != "assistant" or not loop[j].get("tool_calls"):
                raise BadRequest(f"messages[{i + off}]: a tool message must follow an assistant message with tool_calls")
    prev_non_tool = None
    for i, m in enumerate(loop):
        if m["role"] == "tool":
            continue
        prev_type = None
        role = "model" if m["role"] == "assistant" else m["role"]
        if not (role == "model" and prev_non_tool == "assistant"):
            out += "<|turn>" + role + "\n"
        calls = _tool_calls(m, i + off) if m.get("tool_calls") else []
        for tc in calls:
            out += "<|tool_call>call:" + tc["name"] + "{"
            if tc["arguments"] is not None:
                out += ",".join(f"{k}:" + format_argument(v, escape_keys=False) for k, v in _dictsort(tc["arguments"]))
            out += "}<tool_call|>"
        if calls:
            prev_type = "tool_call"
        responded = False
        if calls:
            for k in range(i + 1, len(loop)):
                f = loop[k]
                if f["role"] != "tool":
                    break
                name = f.get("name") or "unknown"
                for tc in calls:
                    if tc["id"] == f.get("tool_call_id"):
                        name = tc["name"]
                body = f.get("content")
                if isinstance(body, list):
                    body = "".join(_text_parts(body, f"messages[{k + off}]"))
                elif isinstance(body, dict):
                    raise BadRequest(f"messages[{k + off}]: tool content must be a string or a list of text parts")
                out += _format_tool_response(name, body)
                responded = True
                prev_type = "tool_response"
        c = m.get("content")
        texts = [] if c is None else [c] if isinstance(c, str) else _text_parts(c, f"messages[{i + off}]")
        captured = "".join(_strip_thinking(t) if role == "model" else _trim(t) for t in texts)
        out += captured
        nxt = next((loop[j]["role"] for j in range(i + 1, len(loop)) if loop[j]["role"] != "tool"), None)
        continues = role == "model" and nxt == "assistant" and (not calls or responded)
        if prev_type == "tool_call" and not responded:
            out += "<|tool_response>"
        elif continues:
            pass
        elif not (responded and not captured.strip() and nxt is None):
            out += "<turn|>\n"
        prev_non_tool = m["role"]
    if add_generation_prompt and prev_type not in ("tool_response", "tool_call"):
        out += "<|turn>model\n"
    return out


# ------------------------------------------------------------ 輸出解析


class _ArgParser:
    def __init__(self, s: str):
        self.s, self.i = s, 0

    def fail(self, what):
        raise ValueError(f"{what} at {self.i}: {self.s[self.i:self.i + 40]!r}")

    def value(self):
        s = self.s
        if s.startswith(Q, self.i):
            j = s.find(Q, self.i + len(Q))
            if j < 0:
                self.fail("unterminated string")
            v = s[self.i + len(Q):j]
            self.i = j + len(Q)
            return v
        if s.startswith("{", self.i):
            return self.obj()
        if s.startswith("[", self.i):
            self.i += 1
            out = []
            if s.startswith("]", self.i):
                self.i += 1
                return out
            while True:
                out.append(self.value())
                if s.startswith(",", self.i):
                    self.i += 1
                elif s.startswith("]", self.i):
                    self.i += 1
                    return out
                else:
                    self.fail("expected , or ]")
        j = self.i
        while j < len(s) and s[j] not in ",}]":
            j += 1
        word = s[self.i:j].strip()
        self.i = j
        if word in ("true", "false"):
            return word == "true"
        if word == "null":
            return None
        try:
            return int(word)
        except ValueError:
            pass
        try:
            return float(word)
        except ValueError:
            self.fail(f"bad value {word!r}")

    def obj(self):
        s = self.s
        if not s.startswith("{", self.i):
            self.fail("expected {")
        self.i += 1
        out = {}
        if s.startswith("}", self.i):
            self.i += 1
            return out
        while True:
            if s.startswith(Q, self.i):
                key = self.value()
            else:
                j = s.find(":", self.i)
                if j < 0:
                    self.fail("expected key")
                key = s[self.i:j].strip()
                self.i = j
            if not s.startswith(":", self.i):
                self.fail("expected :")
            self.i += 1
            out[key] = self.value()
            if s.startswith(",", self.i):
                self.i += 1
            elif s.startswith("}", self.i):
                self.i += 1
                return out
            else:
                self.fail("expected , or }")


def parse_call(text: str) -> tuple[str, dict]:
    """call:名稱{…} → (名稱, 參數)"""
    if not text.startswith("call:"):
        raise ValueError(f"tool call must start with 'call:': {text[:40]!r}")
    j = text.find("{")
    if j < 0:
        raise ValueError("tool call has no arguments object")
    name = text[5:j].strip()
    p = _ArgParser(text)
    p.i = j
    args = p.obj()
    if p.i != len(text):
        raise ValueError(f"trailing text after arguments: {text[p.i:p.i + 40]!r}")
    if not name:
        raise ValueError("tool call has no name")
    return name, args


def parse_output(ids: list[int], decode) -> dict:
    """生成的 token（不含停止 token）→ {"content", "reasoning", "tool_calls": [(名稱, 參數)], "error"}。
    decode(ids, skip_special) 是分詞器的解碼。工具呼叫解析失敗時，整段原文留在 content，error 記原因。"""
    content, reasoning, calls, error = [], [], [], None
    i, n = 0, len(ids)
    while i < n:
        t = ids[i]
        if t in (CHANNEL, TOOL_CALL):
            end = CHANNEL_END if t == CHANNEL else TOOL_CALL_END
            j = i + 1
            while j < n and ids[j] != end:
                j += 1
            body = decode(ids[i + 1:j], False)
            if t == CHANNEL:
                reasoning.append(body[len("thought\n"):] if body.startswith("thought\n") else body)
            elif j >= n:
                error = "unterminated tool call"
                content.extend(ids[i:j])
            else:
                try:
                    calls.append(parse_call(body))
                except ValueError as e:
                    error = str(e)
                    content.extend(ids[i:j + 1])
            i = j + 1
        else:
            content.append(t)
            i += 1
    return {"content_ids": content, "reasoning": "".join(reasoning) or None, "tool_calls": calls, "error": error}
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
