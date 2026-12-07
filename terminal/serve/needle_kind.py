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


# ---------------------------------------------------------------- 文法限制解碼
#
# 移植自 needle-rs（Geekgineer/needle-rs commit 4de5049，MIT）的 crates/needle-infer/src/constrained.rs：
# 只在 <tool_call> 與 </tool_call> 之間啟用；輸出是緊湊 JSON [{"name":"…","arguments":{"k":v,…}}]，
# 狀態機逐位元組追蹤，在工具名字串（"name":" 之後，arguments 之外）與參數鍵字串（arguments 那一層的 {" 或 ," 之後）
# 兩處限制：token 的位元組沿字典樹走，遇到 " 時目前節點必須是完整的名稱，中途沒有路就不合法，走完沒遇到 " 算合法前綴。
# 同一個呼叫裡寫過的鍵不再允許（needle-rs v3 的 with_unique_arg_keys）；鍵全用過時改回不過濾。
# 退回不限制的情況與 needle-rs 相同：已寫的部分不在字典樹上、工具名不在宣告裡、整個詞表沒有合法 token。
# 位元組內容空白的 token（control、unknown）在字典樹上視為合法前綴，與 needle-rs 相同。

FREE, IN_NAME, IN_ARG_KEY = 0, 1, 2
_NAME_TRIGGER = b'"name":"'
_ARGS_TRIGGER = b'"arguments":{'
_TAIL = len(_ARGS_TRIGGER)


class Trie:
    def __init__(self, words=()):
        self.kids: list[dict] = [{}]
        self.term: list[bool] = [False]
        for w in words:
            self.insert(w)

    def insert(self, word: bytes):
        cur = 0
        for c in word:
            nxt = self.kids[cur].get(c)
            if nxt is None:
                nxt = len(self.kids)
                self.kids.append({})
                self.term.append(False)
                self.kids[cur][c] = nxt
            cur = nxt
        self.term[cur] = True

    def advance(self, node: int, data: bytes):
        for c in data:
            node = self.kids[node].get(c)
            if node is None:
                return None
        return node

    def token_ok(self, node: int, data: bytes) -> bool:
        """needle-rs check_token_valid：遇到 " 時節點須為完整名稱；走不下去不合法；走完沒遇到 " 為合法前綴。"""
        for c in data:
            if c == 0x22:
                return self.term[node]
            node = self.kids[node].get(c)
            if node is None:
                return False
        return True


class JsonStateMachine:
    """needle-rs JsonStateMachine.feed_byte 的逐行移植。in_string 只追蹤值字串（由 :" 開啟）。"""

    def __init__(self):
        self.state = FREE
        self.current_function = ""
        self.buf = bytearray()
        self.used_keys: list[str] = []
        self.in_arguments = False
        self.arguments_depth = 0
        self.depth = 0
        self.in_string = False
        self.escape = False
        self.tail = bytearray()

    def feed(self, data: bytes):
        for b in data:
            self.feed_byte(b)

    def feed_byte(self, b: int):
        if self.state != FREE:
            if b == 0x22:
                text = self.buf.decode("utf-8", "replace")
                if self.state == IN_NAME:
                    self.current_function = text
                elif text and text not in self.used_keys:
                    self.used_keys.append(text)
                self.buf.clear()
                self.state = FREE
            else:
                self.buf.append(b)
            return
        self.tail.append(b)
        if len(self.tail) > _TAIL:
            del self.tail[:len(self.tail) - _TAIL]
        if self.in_string:
            if self.escape:
                self.escape = False
            elif b == 0x5C:
                self.escape = True
            elif b == 0x22:
                self.in_string = False
            return
        if b in (0x7B, 0x5B):  # { [
            self.depth += 1
        elif b in (0x7D, 0x5D):  # } ]
            self.depth = max(0, self.depth - 1)
            if b == 0x7D and self.in_arguments and self.depth < self.arguments_depth:
                self.in_arguments = False
            return
        if not self.in_arguments and self.tail.endswith(_NAME_TRIGGER):
            self.state = IN_NAME
            self.buf.clear()
            self.used_keys = []
            return
        if self.tail.endswith(_ARGS_TRIGGER):
            self.in_arguments = True
            self.arguments_depth = self.depth
            return
        n = len(self.tail)
        if self.in_arguments and self.depth == self.arguments_depth and n >= 2 and self.tail[n - 2] in (0x7B, 0x2C) and self.tail[n - 1] == 0x22:
            self.state = IN_ARG_KEY
            self.buf.clear()
            return
        if b == 0x22 and n >= 2 and self.tail[n - 2] == 0x3A:
            self.in_string = True


def tool_defs(tools) -> list:
    """[(工具名, [參數鍵…])]。參數取 parameters.properties 的鍵；沒有 properties 時取值為物件的鍵（needle-rs extract_param_keys）。
    也接受 OpenAI 的 {"type":"function","function":{…}} 包裝。工具名照宣告原樣，不做大小寫轉換（prompt 也照原樣）。"""
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError:
            return []
    if isinstance(tools, dict):
        tools = [tools]
    out = []
    for t in tools if isinstance(tools, list) else []:
        if isinstance(t, dict) and isinstance(t.get("function"), dict):
            t = t["function"]
        if not isinstance(t, dict) or not isinstance(t.get("name"), str):
            continue
        p = t.get("parameters")
        if isinstance(p, dict) and isinstance(p.get("properties"), dict):
            keys = list(p["properties"])
        elif isinstance(p, dict):
            keys = [k for k, v in p.items() if isinstance(v, dict)]
        else:
            keys = []
        out.append((t["name"], keys))
    return out


def token_byte_table(tok) -> list:
    """每個 id 解碼後的位元組（▁ 換成空白；byte fallback 為單一位元組；control、unknown 為空）。"""
    from tools.needle_tokenizer import META_SPACE, TK_BYTE, TK_CONTROL, TK_UNKNOWN
    out = []
    for p, t in zip(tok.pieces, tok.types):
        if t == TK_BYTE:
            out.append(bytes([int(p[3:5], 16)]))
        elif t in (TK_CONTROL, TK_UNKNOWN):
            out.append(b"")
        else:
            out.append(p.replace(META_SPACE, " ").encode("utf-8"))
    return out


class ToolGrammar:
    """一次生成用的文法狀態。update(id) 依序餵入生成的 token；constrained() 為真時，下一個 token 要經 allowed() 篩選。"""

    def __init__(self, tools, token_bytes: list, tc_start: int, tc_end: int, unique_keys: bool = True):
        defs = tool_defs(tools)
        self.names = Trie(n.encode("utf-8") for n, _ in defs)
        self.keys = {n: ks for n, ks in defs}
        self.token_bytes = token_bytes
        self.tc_start, self.tc_end = tc_start, tc_end
        self.unique = unique_keys
        self.enabled = bool(defs)
        self.active = False
        self.sm = JsonStateMachine()

    def update(self, tid: int):
        if not self.enabled:
            return
        if tid == self.tc_start:
            self.active = True
        elif tid == self.tc_end:
            self.active = False
        elif self.active:
            self.sm.feed(self.token_bytes[tid] if 0 <= tid < len(self.token_bytes) else b"")

    def _where(self):
        """目前要篩選時回 (字典樹, 節點)；不篩選時回 None。"""
        if not self.active or self.sm.state == FREE:
            return None
        if self.sm.state == IN_NAME:
            trie = self.names
        else:
            ks = self.keys.get(self.sm.current_function)
            if ks is None:
                return None
            if self.unique:
                rest = [k for k in ks if k not in self.sm.used_keys]
                ks = rest or ks
            trie = Trie(k.encode("utf-8") for k in ks)
        node = trie.advance(0, bytes(self.sm.buf))
        return None if node is None else (trie, node)

    def constrained(self) -> bool:
        return self._where() is not None

    def pick(self, top):
        """top 是依 logit 由高到低的 [(id, logit)]：回傳第一個合法者；都不合法回 None。不篩選時回第一名。"""
        w = self._where()
        if w is None:
            return top[0]
        trie, node = w
        for tid, lg in top:
            if 0 <= tid < len(self.token_bytes) and trie.token_ok(node, self.token_bytes[tid]):
                return tid, lg
        return None
