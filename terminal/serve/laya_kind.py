"""Laya 決策模型在伺服器端的部分：題目轉成 token 序列、溫度校準、引擎行協定、答案格式。

引擎是 strata-laya（engine/src/laya/laya_main.cpp），只吃 token id、只做前向：
    啟動  INFO engine=strata-laya-0 arch=laya ...   READY <max_len>
    請求  SCORE qtype=<0|1|2> markers=<p,...> [dump=<prefix>] <id,...>
    回應  R logits=<...> act=<回答>,<升級> ms=<前向毫秒>      失敗時 ERR <原因>
分詞（tools/sp_tokenizer.py）、序列組成、溫度都在這一邊。

序列組成照 checkpoint 附的 rl_common.py（convaiinnovations/laya-multilingual d271d56 的 rl_common.py:29-79，
render_options、serialize_state、build_sequence）：
    [CLS] "<t> question: <ins>" [SEP] [MASK] " opt0" [MASK] " opt1" ... [SEP] state [SEP]
list 型態的狀態（對話）超長時保留尾端，溫度限制在 [0.5, 5]：照 receptron/laya 60d5ee6 的 src/sequence.ts:166-198 與 README「Limits」。
答案欄位照 receptron/laya 的 src/laya.ts:133-165（choice、score、noul 三型），另加 act（回答與升級的機率）與 logits。
"""
from __future__ import annotations

import json
import math

ARCH = "laya"
EXE_PREFIX = "strata-laya"
QTYPES = {"choice": 0, "score": 1, "noul": 2}
QTYPE_NAMES = ["choice", "score", "noul"]
TEMP_MIN, TEMP_MAX = 0.5, 5.0
OPTION_TOKENS = 48  # 每個選項文字最多取的 token 數（rl_common.build_sequence）


class BadRequest(ValueError):
    pass


# ---------------------------------------------------------------- 題目
def to_internal(qid: str, q: dict) -> dict:
    """API 的題目 {type, instructions, criteria} 轉成 rl_common 的 {t, ins, crit}。"""
    if not isinstance(q, dict):
        raise BadRequest(f"question {qid!r}: must be an object")
    t = q.get("type")
    if t not in QTYPES:
        raise BadRequest(f"question {qid!r}: type must be one of {list(QTYPES)}")
    ins = q.get("instructions", "")
    ins = ins if isinstance(ins, str) else json.dumps(ins, ensure_ascii=False)
    crit = q.get("criteria")
    if t == "choice":
        if isinstance(crit, list):
            seen = set()
            for i, c in enumerate(crit):
                if not isinstance(c, str):
                    raise BadRequest(f"question {qid!r}: choice label {i} must be a string")
                if c in seen:
                    raise BadRequest(f"question {qid!r}: choice label {i} ({c!r}) repeats an earlier label")
                seen.add(c)
            crit = {c: None for c in crit}
        if not isinstance(crit, dict) or len(crit) < 2:
            raise BadRequest(f"question {qid!r}: choice needs at least 2 labels (a list, or an object label -> description)")
        for k, v in crit.items():
            if v is not None and not isinstance(v, str):
                raise BadRequest(f"question {qid!r}: description of {k!r} must be a string or null")
    elif t == "score":
        if not isinstance(crit, list) or len(crit) < 2 or not all(isinstance(c, str) for c in crit):
            raise BadRequest(f"question {qid!r}: score needs a list of at least 2 level descriptions")
    else:
        if crit is not None and not (isinstance(crit, dict) and set(crit) <= {"true", "false"}):
            raise BadRequest(f"question {qid!r}: noul criteria must be null or {{true, false}}")
    return {"t": t, "ins": ins, "crit": crit}


def render_options(q: dict) -> list[str]:
    t, crit = q["t"], q.get("crit")
    if t == "choice":
        return [k if not v else "%s: %s" % (k, v) for k, v in crit.items()]
    if t == "score":
        return ["level %d: %s" % (i, c) for i, c in enumerate(crit)]
    crit = crit or {}
    return ["false: " + (crit.get("false") or "no, the statement does not hold"),
            "true: " + (crit.get("true") or "yes, the statement holds")]


def serialize_state(state) -> str:
    return state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)


def build_sequence(tok, special: dict, state, q: dict, max_len: int, head_max_len: int) -> tuple[list[int], list[int]]:
    """special：{"cls": id, "sep": id, "mask": id, "mask_text": "<mask>"}。回傳 (ids, 各選項 [MASK] 的位置)。"""
    mask_text = special["mask_text"]
    opts = render_options(q)
    ins = str(q["ins"]).replace(mask_text, " ")
    head_ids = tok.encode("%s question: %s" % (q["t"], ins))
    opt_ids = [[special["mask"]] + tok.encode(" " + o.replace(mask_text, " "))[:OPTION_TOKENS] for o in opts]
    budget = head_max_len - sum(len(o) for o in opt_ids)
    if budget < 16:  # 選項太多或太長：每個選項平均縮短
        per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
        opt_ids = [o[:per] for o in opt_ids]
        budget = head_max_len - sum(len(o) for o in opt_ids)
    head_ids = head_ids[:max(8, budget)]
    ids = [special["cls"]] + head_ids + [special["sep"]]
    markers = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(special["sep"])
    room = max(0, max_len - len(ids) - 1)
    st = tok.encode(serialize_state(state).replace(mask_text, " "))
    st = st[len(st) - room:] if isinstance(state, list) and room < len(st) else st[:room]
    ids = ids + st + [special["sep"]]
    return ids[:max_len], [m for m in markers if m < max_len]


# ---------------------------------------------------------------- 溫度與答案
def temp_bucket(qtype: int, k: int) -> str:
    size = "2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+"
    return "%s:%s" % (QTYPE_NAMES[qtype], size)


def clamp_temperature(t, fallback: float = 1.0) -> float:
    v = t if isinstance(t, (int, float)) and math.isfinite(t) else fallback
    return min(TEMP_MAX, max(TEMP_MIN, float(v)))


def temperature_for(temperature: list, by_options: dict, qtype: int, k: int) -> float:
    b = (by_options or {}).get(temp_bucket(qtype, k))
    if isinstance(b, (int, float)) and math.isfinite(b):
        return clamp_temperature(b)
    base = temperature[qtype] if qtype < len(temperature) else None
    return clamp_temperature(base)


def softmax(x: list[float]) -> list[float]:
    m = max(x)
    e = [math.exp(v - m) for v in x]
    s = sum(e)
    return [v / s for v in e]


def confidence_from_probs(p: list[float]) -> float:
    k = len(p)
    if k < 2:
        return 1.0
    ent = -sum(v * math.log(max(v, 1e-12)) for v in p)
    return 1 - ent / math.log(k)


def r4(x: float) -> float:
    return round(x, 4)


def make_answer(q: dict, logits: list[float], act: list[float], temp: float) -> dict:
    p = softmax([v / temp for v in logits])
    best = max(range(len(p)), key=lambda i: p[i])
    ext = {"act_probability": r4(act[0]), "act": {"answer": act[0], "escalate": act[1] if len(act) > 1 else None},
           "logits": logits, "temperature": temp}
    base = {"answer_confidence": r4(p[best]), "rl_agent": ext}
    if q["t"] == "choice":
        keys = list(q["crit"].keys())
        return {"type": "choice", "choice": keys[best], "probabilities": {k: r4(v) for k, v in zip(keys, p)},
                "confidence": r4(confidence_from_probs(p)), **base}
    if q["t"] == "score":
        return {"type": "score", "score": r4(sum(i * v for i, v in enumerate(p))),
                "legend": {str(i): c for i, c in enumerate(q["crit"])},
                "probabilities": {str(i): r4(v) for i, v in enumerate(p)},
                "confidence": r4(confidence_from_probs(p)), **base}
    return {"type": "noul", "noul": r4(p[1]), **base}


# ---------------------------------------------------------------- 引擎協定
def score_line(qtype: int, markers: list[int], ids: list[int], dump: str | None = None) -> str:
    keys = f"qtype={qtype} markers={','.join(map(str, markers))}"
    if dump:
        if any(c.isspace() for c in dump):
            raise BadRequest("dump prefix must not contain whitespace")
        keys += f" dump={dump}"
    return f"SCORE {keys} {','.join(map(str, ids))}"


def batch_segment(qtype: int, markers: list[int], ids: list[int]) -> str:
    """引擎 BATCH 請求的一段：<qtype>:<markers>:<ids>（strata-laya 的協定說明）。"""
    return f"{qtype}:{','.join(map(str, markers))}:{','.join(map(str, ids))}"


def parse_reply(line: str) -> tuple[list[float], list[float], float]:
    if line.startswith("ERR"):
        raise RuntimeError("engine: " + line[3:].strip())
    if not line.startswith("R "):
        raise RuntimeError("engine: unexpected reply " + line[:200])
    kv = dict(p.split("=", 1) for p in line.split()[1:])
    return [float(v) for v in kv["logits"].split(",")], [float(v) for v in kv["act"].split(",")], float(kv["ms"])


def parse_info(line: str) -> dict:
    out = {}
    for p in line.split()[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k] = v
    return out


def is_laya_exe(exe) -> bool:
    import os
    return os.path.basename(str(exe or "")).startswith(EXE_PREFIX)
