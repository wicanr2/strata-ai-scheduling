"""tools/sp_tokenizer.py：SentencePiece 式 BPE 分詞器（HF tokenizers 的 BPE＋byte fallback），讀 tokenizer.json。

Strata 既有的 tools/strata_tokenizer.py 是 byte-level BPE（GPT-2 式：每個 byte 先對應成可印字元再合併）。
Gemma 系的詞表不同：合併的單位是 Unicode 字元，空白換成 `▁`，詞表裡沒有的字元才拆成 `<0xXX>` byte token。
Laya 多語版（mmBERT，256,000 片）與 Gemma 4 E4B（262,144 片）都屬這一類，差別只在正規化與前處理的設定。

支援範圍以 tokenizer.json 實際出現的元件為準，遇到其他元件就拒絕，不猜：
  normalizer      null、Replace（字串樣式）、Sequence
  pre_tokenizer   null、Metaspace（prepend_scheme always|first|never，split）、Split（字串樣式，非 invert）、Sequence
  model           BPE（dropout null、無 continuing_subword_prefix／end_of_word_suffix），byte_fallback、fuse_unk、ignore_merges
  added_tokens    以最左最長比對切出；lstrip／rstrip／single_word；normalized 的 token 在正規化後的文字上比對

語意對照 HF tokenizers 0.23（tokenizers/src/tokenizer/added_vocabulary.rs、normalizer.rs 的 split、
pre_tokenizers/metaspace.rs、models/bpe/word.rs 的 merge_all），逐 id 對拍見 ada/tools/sp_tokenizer_parity.py（實驗 repo）。
另有解碼（Gemma 4 伺服器用；Laya 只用編碼）。
"""
from __future__ import annotations

import heapq
import json
import pathlib
from typing import Iterable

SPACE = "▁"
# Rust char::is_whitespace（Unicode White_Space）。Python 的 str.isspace 另含 U+001C–U+001F，不能混用
_WS = frozenset("\t\n\x0b\x0c\r \x85\xa0                　")


class Unsupported(ValueError):
    pass


def _str_pattern(p: dict) -> str:
    if set(p) != {"String"}:
        raise Unsupported(f"pattern {p}: only String patterns are supported")
    return p["String"]


def _split_on(text: str, delim: str, behavior: str) -> list[str]:
    """HF NormalizedString::split 加單一字串樣式：先列出每個符合（match）與其間的片段，再依 behavior 合併。"""
    if not delim:
        raise Unsupported("empty split pattern")
    segs: list[tuple[str, bool]] = []
    i = 0
    while True:
        j = text.find(delim, i)
        if j < 0:
            break
        if j > i:
            segs.append((text[i:j], False))
        segs.append((delim, True))
        i = j + len(delim)
    if i < len(text):
        segs.append((text[i:], False))
    out: list[str] = []
    if behavior == "MergedWithNext":
        # 由後往前：分隔符併進它後面那一段；連續的分隔符各自成段（"▁▁▁a" -> "▁", "▁", "▁a"）
        prev = False
        for s, m in reversed(segs):
            if m and not prev and out:
                out[-1] = s + out[-1]
            else:
                out.append(s)
            prev = m
        out.reverse()
    elif behavior == "MergedWithPrevious":
        prev = False
        for s, m in segs:
            if m and not prev and out:
                out[-1] += s
            else:
                out.append(s)
            prev = m
    elif behavior == "Isolated":
        out = [s for s, _ in segs]
    elif behavior == "Removed":
        out = [s for s, m in segs if not m]
    else:
        raise Unsupported(f"split behavior {behavior}")
    return [s for s in out if s]


class SpTokenizer:
    def __init__(self, tj: dict):
        m = tj.get("model") or {}
        if m.get("type") != "BPE":
            raise Unsupported(f"model type {m.get('type')}: only BPE")
        if m.get("dropout") not in (None, 0, 0.0) or m.get("continuing_subword_prefix") or m.get("end_of_word_suffix"):
            raise Unsupported("BPE dropout / continuing_subword_prefix / end_of_word_suffix")
        self.vocab: dict[str, int] = m["vocab"]
        self.byte_fallback = bool(m.get("byte_fallback"))
        self.fuse_unk = bool(m.get("fuse_unk"))
        self.ignore_merges = bool(m.get("ignore_merges"))
        unk = m.get("unk_token")
        self.unk_id = self.vocab.get(unk) if unk is not None else None
        # merges：(左 id, 右 id) -> (rank, 合併後 id)；tokenizer.json 的 merges 可能是 "a b" 字串或 [a, b] 陣列
        self.merges: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, mg in enumerate(m["merges"]):
            a, b = mg if isinstance(mg, list) else mg.split(" ", 1)
            ia, ib, inew = self.vocab.get(a), self.vocab.get(b), self.vocab.get(a + b)
            if ia is None or ib is None or inew is None:
                raise Unsupported(f"merge {rank} ({a!r}, {b!r}) names a token outside the vocabulary")
            self.merges.setdefault((ia, ib), (rank, inew))
        self.byte_ids = {b: self.vocab.get("<0x%02X>" % b) for b in range(256)}
        self.normalizers = self._flatten(tj.get("normalizer"), "normalizer")
        for n in self.normalizers:
            if n["type"] != "Replace":
                raise Unsupported(f"normalizer {n['type']}")
        self.pre = self._flatten(tj.get("pre_tokenizer"), "pre_tokenizer")
        for p in self.pre:
            if p["type"] == "Metaspace":
                if p.get("prepend_scheme", "always") not in ("always", "first", "never"):
                    raise Unsupported(f"Metaspace prepend_scheme {p.get('prepend_scheme')}")
            elif p["type"] == "Split":
                if p.get("invert"):
                    raise Unsupported("Split invert")
                _str_pattern(p["pattern"])
            else:
                raise Unsupported(f"pre_tokenizer {p['type']}")
        # added tokens：依內容長度由長到短比對（等同 Aho-Corasick 的最左最長）
        self.added = sorted(tj.get("added_tokens") or [], key=lambda a: -len(a["content"]))
        self.added_raw = self._index([a for a in self.added if not a.get("normalized")])
        self.added_norm = self._index([a for a in self.added if a.get("normalized")])
        self.special = {a["content"]: a["id"] for a in self.added if a.get("special")}
        self.special_ids = frozenset(self.special.values())
        self._cache: dict[str, list[int]] = {}
        # 解碼：id -> 片段（added token 覆蓋同 id 的詞表項）。decoder 只支援 Replace（字串樣式）、ByteFallback、Fuse；
        # 其他元件不在建構時拒絕（只編碼的 Laya 用不到解碼），呼叫 decode 時才拒絕
        self.id_to_piece: dict[int, str] = {i: s for s, i in self.vocab.items()}
        for a in self.added:
            self.id_to_piece[a["id"]] = a["content"]
        self.decoders = self._flatten_decoder(tj.get("decoder"))
        self.decoder_unsupported = next((d["type"] for d in self.decoders if d["type"] not in ("Replace", "ByteFallback", "Fuse")
                                         or (d["type"] == "Replace" and set(d["pattern"]) != {"String"})), None)

    @staticmethod
    def _index(tokens: list[dict]) -> dict[str, list[dict]]:
        """首字 -> 以該字開頭的 added token（長的在前）"""
        idx: dict[str, list[dict]] = {}
        for a in tokens:
            if a["content"]:
                idx.setdefault(a["content"][0], []).append(a)
        return idx

    @staticmethod
    def _flatten(node, what: str) -> list[dict]:
        if node is None:
            return []
        if node.get("type") == "Sequence":
            key = "normalizers" if what == "normalizer" else "pretokenizers"
            out = []
            for n in node[key]:
                out += SpTokenizer._flatten(n, what)
            return out
        return [node]

    @staticmethod
    def _flatten_decoder(node) -> list[dict]:
        if node is None:
            return []
        if node.get("type") == "Sequence":
            out = []
            for n in node["decoders"]:
                out += SpTokenizer._flatten_decoder(n)
            return out
        return [node]

    # ---------------------------------------------------------------- 載入
    @classmethod
    def from_json_text(cls, text: str) -> "SpTokenizer":
        return cls(json.loads(text))

    @classmethod
    def from_file(cls, path) -> "SpTokenizer":
        return cls.from_json_text(pathlib.Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_gguf(cls, path, key: str) -> "SpTokenizer":
        """從 GGUF metadata 的字串鍵讀 tokenizer.json 原文（例如 laya_to_gguf.py 寫的 laya.tokenizer.hf_json）。"""
        try:
            from tools.gguf_reader import GGUFFile
        except ImportError:  # 直接在 tools/ 目錄執行時
            from gguf_reader import GGUFFile
        meta = GGUFFile(pathlib.Path(path)).metadata
        if key not in meta:
            raise KeyError(f"{path}: no metadata key {key}")
        return cls.from_json_text(meta[key])

    def token_id(self, s: str) -> int | None:
        return self.vocab.get(s)

    # ---------------------------------------------------------------- 編碼
    def _added_splits(self, text: str, tokens: dict[str, list[dict]]) -> list[tuple[str, int | None]]:
        """把文字切成 (片段, None) 與 (added token, id)；lstrip／rstrip 會把相鄰的空白併進 token 一起吃掉。"""
        if not tokens or not text:
            return [(text, None)] if text else []
        out: list[tuple[str, int | None]] = []
        pos, start = 0, 0
        n = len(text)
        while pos < n:
            hit = None
            for a in tokens.get(text[pos], ()):
                c = a["content"]
                if text.startswith(c, pos):
                    if a.get("single_word"):
                        before = text[pos - 1] if pos > 0 else ""
                        after = text[pos + len(c)] if pos + len(c) < n else ""
                        if (before and (before.isalnum() or before == "_")) or (after and (after.isalnum() or after == "_")):
                            continue
                    hit = a
                    break
            if hit is None:
                pos += 1
                continue
            s, e = pos, pos + len(hit["content"])
            if hit.get("lstrip"):
                while s > start and text[s - 1] in _WS:
                    s -= 1
            if hit.get("rstrip"):
                while e < n and text[e] in _WS:
                    e += 1
            if s > start:
                out.append((text[start:s], None))
            out.append((text[s:e], hit["id"]))
            pos = start = e
        if start < n:
            out.append((text[start:], None))
        return out

    def _normalize(self, s: str) -> str:
        for nm in self.normalizers:
            s = s.replace(_str_pattern(nm["pattern"]), nm["content"])
        return s

    def _pretokenize(self, s: str, first: bool) -> list[str]:
        words = [s]
        for p in self.pre:
            nxt: list[str] = []
            for w in words:
                if p["type"] == "Metaspace":
                    rep = p.get("replacement", SPACE)
                    w = w.replace(" ", rep)
                    scheme = p.get("prepend_scheme", "always")
                    if (scheme == "always" or (scheme == "first" and first)) and not w.startswith(rep):
                        w = rep + w
                    nxt += _split_on(w, rep, "MergedWithNext") if p.get("split", True) else [w]
                else:  # Split
                    nxt += _split_on(w, _str_pattern(p["pattern"]), p.get("behavior", "Isolated"))
            words = nxt
        return words

    def _bpe(self, word: str) -> list[int]:
        hit = self._cache.get(word)
        if hit is not None:
            return hit
        if self.ignore_merges and word in self.vocab:
            ids = [self.vocab[word]]
            self._cache[word] = ids
            return ids
        # 照 HF BPE::merge_word：詞表命中時才送出暫存的 unk；byte fallback 不送出暫存的 unk（所以它可能排在 byte token 之後）；
        # 沒有 unk token 時，查不到的字元直接丟掉
        sym: list[int] = []
        pending = False
        for ch in word:
            i = self.vocab.get(ch)
            if i is not None:
                if pending:
                    sym.append(self.unk_id)
                    pending = False
                sym.append(i)
                continue
            if self.byte_fallback:
                bids = [self.byte_ids[b] for b in ch.encode("utf-8")]
                if all(b is not None for b in bids):
                    sym += bids
                    continue
            if self.unk_id is None:
                continue
            if pending and not self.fuse_unk:
                sym.append(self.unk_id)
            pending = True
        if pending:
            sym.append(self.unk_id)
        # merge_all：佇列依 (rank, 位置) 取最小；以雙向鏈結追蹤仍存活的符號
        n = len(sym)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        alive = [True] * n
        q = []
        for p in range(n - 1):
            mg = self.merges.get((sym[p], sym[p + 1]))
            if mg:
                q.append((mg[0], p, mg[1]))
        heapq.heapify(q)
        while q:
            rank, p, new = heapq.heappop(q)
            if not alive[p] or nxt[p] >= n:
                continue
            r = nxt[p]
            mg = self.merges.get((sym[p], sym[r]))
            if not mg or mg[1] != new:
                continue
            sym[p] = new
            alive[r] = False
            nxt[p] = nxt[r]
            if nxt[r] < n:
                prev[nxt[r]] = p
            if prev[p] >= 0:
                mg = self.merges.get((sym[prev[p]], sym[p]))
                if mg:
                    heapq.heappush(q, (mg[0], prev[p], mg[1]))
            if nxt[p] < n:
                mg = self.merges.get((sym[p], sym[nxt[p]]))
                if mg:
                    heapq.heappush(q, (mg[0], p, mg[1]))
        ids = [s for s, a in zip(sym, alive) if a]
        if len(self._cache) < 100_000:
            self._cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        """等同 HF `tokenizer(text, add_special_tokens=False)["input_ids"]`。"""
        out: list[int] = []
        first = True
        for seg, aid in self._added_splits(text, self.added_raw):
            if aid is not None:
                out.append(aid)
                first = False
                continue
            norm = self._normalize(seg)
            for seg2, aid2 in self._added_splits(norm, self.added_norm):
                if aid2 is not None:
                    out.append(aid2)
                    first = False
                    continue
                for w in self._pretokenize(seg2, first):
                    out += self._bpe(w)
                first = False
        return out

    def encode_batch(self, texts: Iterable[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    # ---------------------------------------------------------------- 解碼
    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False) -> str:
        """等同 HF `tokenizer.decode(ids, skip_special_tokens=...)`（tokenizers 的 decoder 鏈：Replace、ByteFallback、Fuse）。

        skip_special_tokens 只略過 special 的 added token。added token 以原文輸出、不經 decoder 鏈，
        前後的一般 token 各自經過 decoder 鏈；與 HF 的對拍見實驗 repo 的 ada/tools/gemma4_tokenizer_parity.py。
        """
        if self.decoder_unsupported:
            raise Unsupported(f"decoder {self.decoder_unsupported}")
        pieces: list[tuple[str, bool]] = []  # (片段, 是否為 added token)
        added_ids = {a["id"] for a in self.added}
        for i in ids:
            if skip_special_tokens and i in self.special_ids:
                continue
            p = self.id_to_piece.get(i)
            if p is None:
                raise ValueError(f"token id {i} is outside the vocabulary")
            pieces.append((p, i in added_ids))
        out: list[str] = []
        run: list[tuple[str, bool]] = []
        for p, added in pieces + [("", True)]:
            if added:
                if run:
                    out.append(self._decode_chain([x for x, _ in run]))
                    run = []
                out.append(p)
            else:
                run.append((p, added))
        return "".join(out)

    def _decode_chain(self, tokens: list[str]) -> str:
        for d in self.decoders:
            t = d["type"]
            if t == "Replace":
                pat = _str_pattern(d["pattern"])
                tokens = [x.replace(pat, d["content"]) for x in tokens]
            elif t == "ByteFallback":
                # 連續的 <0xXX> 併成位元組；能以 UTF-8 解碼就輸出，否則每個位元組輸出一個 U+FFFD（tokenizers decoders/byte_fallback.rs）
                nt: list[str] = []
                buf = bytearray()
                for x in tokens + [None]:
                    b = None
                    if x is not None and len(x) == 6 and x.startswith("<0x") and x.endswith(">"):
                        try:
                            b = int(x[3:5], 16)
                        except ValueError:
                            b = None
                    if b is not None:
                        buf.append(b)
                        continue
                    if buf:
                        try:
                            nt.append(buf.decode("utf-8"))
                        except UnicodeDecodeError:
                            nt += ["�"] * len(buf)
                        buf = bytearray()
                    if x is not None:
                        nt.append(x)
                tokens = nt
            elif t == "Fuse":
                tokens = ["".join(tokens)]
        return "".join(tokens)


def main() -> int:
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="encode text with a tokenizer.json (one line in, one id list out)")
    ap.add_argument("tokenizer_json")
    a = ap.parse_args()
    tok = SpTokenizer.from_file(a.tokenizer_json)
    for line in sys.stdin:
        print(",".join(map(str, tok.encode(line.rstrip("\n")))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
