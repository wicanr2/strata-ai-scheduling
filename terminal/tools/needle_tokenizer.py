"""Needle 3 的分詞器：讀 needle3.cact 內嵌的 SentencePiece BPE 詞表，編碼結果與 sentencepiece 相同。

依據 cactus 7faf26b 的 needle/model/export.py：
  _tokenizer_blob、parse_tokenizer_blob  詞表的序列化格式（L341-L363、L509-L523）
  RefTokenizer                           編碼與解碼的參考實作（L526-L599）
needle3.cact 的 SentencePiece 設定是 identity 正規化、不加前綴空白、不移除多餘空白、byte fallback（參考執行的 meta.json）。

編碼步驟：空白換成 U+2581；先切出使用者定義的標記（<|im_start|> 等，長的優先）；其餘片段逐字元做 BPE，
每輪合併「合併後字串在詞表中、分數最高」的相鄰一對，同分取最左；合併不下去的字元以 UTF-8 位元組退回 <0xXX>。
RefTokenizer 每輪掃描全部相鄰對（O(n²)），這裡用 heap 加延遲失效，選擇規則相同。只用標準函式庫。
"""
from __future__ import annotations

import heapq
import pathlib
import re
import struct

TK_NORMAL, TK_UNKNOWN, TK_CONTROL, TK_USER_DEFINED, TK_BYTE = 0, 1, 2, 3, 4
META_SPACE = "▁"
_TK_HDR = "<IIIIIBBH"
_TK_REC = "<fBH"
_CACT_TAG = 0x05E12A84
_CACT_HDR = 49 * 4
_CACT_REC = 44
_DTYPE_RAW = 4


def read_cact_tokenizer_blob(path) -> bytes:
    """回傳 .cact 的 RAW 張量（分詞器詞表）。只讀標頭、目錄與該張量。"""
    with open(path, "rb") as f:
        hdr = f.read(_CACT_HDR)
        if len(hdr) != _CACT_HDR:
            raise ValueError(f"{path}: file too small for a .cact header")
        h = struct.unpack("<48I", hdr[:192])
        if h[0] != _CACT_TAG:
            raise ValueError(f"{path}: not a Needle 3 .cact (tag {h[0]:#x})")
        ntens, cb_len = h[1], h[2]
        f.seek(_CACT_HDR + cb_len * 4)
        d = f.read(ntens * _CACT_REC)
        raws = []
        for i in range(ntens):
            rec = d[i * _CACT_REC:(i + 1) * _CACT_REC]
            if rec[0] == _DTYPE_RAW:
                off, nbytes = struct.unpack_from("<QQ", rec, 20)
                raws.append((off, nbytes))
        if len(raws) != 1:
            raise ValueError(f"{path}: expected one RAW tensor, found {len(raws)}")
        f.seek(raws[0][0])
        blob = f.read(raws[0][1])
        if len(blob) != raws[0][1]:
            raise ValueError(f"{path}: tokenizer blob truncated")
        return blob


class NeedleTokenizer:
    def __init__(self, blob: bytes):
        n, self.pad_id, self.eos_id, self.bos_id, self.unk_id, add_dummy, byte_fb, _ = struct.unpack_from(_TK_HDR, blob, 0)
        self.add_dummy_prefix, self.byte_fallback = bool(add_dummy), bool(byte_fb)
        off, rec = struct.calcsize(_TK_HDR), struct.calcsize(_TK_REC)
        self.pieces: list[str] = []
        self.scores: list[float] = []
        self.types: list[int] = []
        for _ in range(n):
            score, t, ln = struct.unpack_from(_TK_REC, blob, off)
            off += rec
            self.pieces.append(blob[off:off + ln].decode("utf-8"))
            self.scores.append(score)
            self.types.append(t)
            off += ln
        if off != len(blob):
            raise ValueError(f"tokenizer blob has {len(blob) - off} trailing bytes")
        self.p2id = {p: i for i, p in enumerate(self.pieces)}
        self.byte_id = {int(p[3:5], 16): i for i, (p, t) in enumerate(zip(self.pieces, self.types)) if t == TK_BYTE}
        markers = sorted((p for p, t in zip(self.pieces, self.types) if t == TK_USER_DEFINED), key=len, reverse=True)
        self.markers = markers
        self._marker_re = re.compile("|".join(re.escape(m) for m in markers)) if markers else None

    @classmethod
    def from_cact(cls, path) -> "NeedleTokenizer":
        return cls(read_cact_tokenizer_blob(pathlib.Path(path)))

    def __len__(self):
        return len(self.pieces)

    def token_id(self, piece: str):
        return self.p2id.get(piece)

    def _bpe(self, seg: str) -> list[int]:
        if not seg:
            return []
        text = list(seg)
        n = len(text)
        nxt = list(range(1, n + 1))
        prv = list(range(-1, n - 1))
        alive = [True] * n
        heap: list[tuple[float, int, int, str]] = []
        p2id, scores = self.p2id, self.scores

        def push(i: int, j: int):
            merged = text[i] + text[j]
            idx = p2id.get(merged)
            if idx is not None:
                heapq.heappush(heap, (-scores[idx], i, j, merged))

        for i in range(n - 1):
            push(i, i + 1)
        while heap:
            _, i, j, merged = heapq.heappop(heap)
            if not (alive[i] and alive[j] and nxt[i] == j and text[i] + text[j] == merged):
                continue
            text[i] = merged
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] < n:
                prv[nxt[j]] = i
            if prv[i] >= 0:
                push(prv[i], i)
            if nxt[i] < n:
                push(i, nxt[i])
        ids: list[int] = []
        i = 0
        while i < n:
            s = text[i]
            idx = p2id.get(s)
            if idx is not None:
                ids.append(idx)
            elif self.byte_fallback:
                ids.extend(self.byte_id[b] for b in s.encode("utf-8"))
            else:
                ids.append(self.unk_id)
            i = nxt[i]
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        esc = text.replace(" ", META_SPACE)
        if self.add_dummy_prefix:
            esc = META_SPACE + esc
        if self._marker_re is None:
            return self._bpe(esc)
        ids: list[int] = []
        pos = 0
        for m in self._marker_re.finditer(esc):
            ids += self._bpe(esc[pos:m.start()])
            ids.append(self.p2id[m.group(0)])
            pos = m.end()
        ids += self._bpe(esc[pos:])
        return ids

    def decode(self, ids) -> str:
        buf = bytearray()
        for i in ids:
            t = self.types[i]
            if t == TK_BYTE:
                buf.append(int(self.pieces[i][3:5], 16))
            elif t in (TK_CONTROL, TK_UNKNOWN):
                continue
            else:
                buf += self.pieces[i].encode("utf-8")
        text = buf.decode("utf-8", "replace").replace(META_SPACE, " ")
        if self.add_dummy_prefix and text.startswith(" "):
            text = text[1:]
        return text
