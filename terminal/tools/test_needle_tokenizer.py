"""tools/needle_tokenizer.py 的單元測試：用手寫的小詞表檢查合併順序（分數高者先、同分取最左）、標記切分、byte fallback、
解碼，並與逐輪掃描全部相鄰對的直譯實作（cactus export.RefTokenizer 的算法）比對隨機字串。
真實詞表與 sentencepiece 的逐 id 對拍在實驗 repo 的 ada/c5-needle-tokenizer.sh。

    python -m pytest tools/test_needle_tokenizer.py
"""
from __future__ import annotations

import random
import struct
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from tools.needle_tokenizer import (META_SPACE, TK_BYTE, TK_CONTROL, TK_NORMAL, TK_UNKNOWN,  # noqa: E402
                                    TK_USER_DEFINED, NeedleTokenizer)

S = META_SPACE
# (piece, score, type)
PIECES = [("<pad>", 0.0, TK_CONTROL), ("</s>", 0.0, TK_CONTROL), ("<s>", 0.0, TK_CONTROL), ("<unk>", 0.0, TK_UNKNOWN),
          ("<|im_start|>", 0.0, TK_USER_DEFINED), ("<|im_end|>", 0.0, TK_USER_DEFINED), ("<tool_call>", 0.0, TK_USER_DEFINED)]
PIECES += [(f"<0x{b:02X}>", 0.0, TK_BYTE) for b in range(256)]
PIECES += [("a", -1.0, TK_NORMAL), ("b", -1.0, TK_NORMAL), ("c", -1.0, TK_NORMAL), (S, -1.0, TK_NORMAL),
           ("ab", -2.0, TK_NORMAL), ("bc", -2.0, TK_NORMAL), ("abc", -3.0, TK_NORMAL), (S + "a", -1.5, TK_NORMAL),
           ("ca", -2.0, TK_NORMAL), ("aa", -4.0, TK_NORMAL), ("中", -1.0, TK_NORMAL)]


def blob(pieces=PIECES, add_dummy=0):
    out = bytearray(struct.pack("<IIIIIBBH", len(pieces), 0, 1, 2, 3, add_dummy, 1, 0))
    for p, s, t in pieces:
        b = p.encode("utf-8")
        out += struct.pack("<fBH", s, t, len(b)) + b
    return bytes(out)


def ref_encode(tok, text):
    """cactus export.RefTokenizer.encode 的直譯（每輪掃描全部相鄰對）。"""
    def bpe(seg):
        syms = list(seg)
        while len(syms) > 1:
            best, bj = None, -1
            for j in range(len(syms) - 1):
                idx = tok.p2id.get(syms[j] + syms[j + 1])
                if idx is not None and (best is None or tok.scores[idx] > best):
                    best, bj = tok.scores[idx], j
            if bj < 0:
                break
            syms[bj:bj + 2] = [syms[bj] + syms[bj + 1]]
        ids = []
        for s in syms:
            idx = tok.p2id.get(s)
            ids.extend([idx] if idx is not None else [tok.byte_id[b] for b in s.encode("utf-8")])
        return ids
    if not text:
        return []
    esc = text.replace(" ", S)
    ids, buf, i = [], [], 0
    while i < len(esc):
        m = next((m for m in tok.markers if esc.startswith(m, i)), None)
        if m is not None:
            ids += bpe("".join(buf))
            buf = []
            ids.append(tok.p2id[m])
            i += len(m)
        else:
            buf.append(esc[i])
            i += 1
    return ids + bpe("".join(buf))


class NeedleTokenizerTest(unittest.TestCase):
    def setUp(self):
        self.t = NeedleTokenizer(blob())

    def pieces(self, text):
        return [self.t.pieces[i] for i in self.t.encode(text)]

    def test_header(self):
        self.assertEqual((self.t.pad_id, self.t.eos_id, self.t.bos_id, self.t.unk_id), (0, 1, 2, 3))
        self.assertFalse(self.t.add_dummy_prefix)
        self.assertTrue(self.t.byte_fallback)

    def test_merge_by_score(self):
        # ab、bc 同分 -2：取最左的 ab，之後 abc（-3）可合
        self.assertEqual(self.pieces("abc"), ["abc"])
        # ca（-2）與 ab（-2）同分，最左的 ca 先合，剩 b
        self.assertEqual(self.pieces("cab"), ["ca", "b"])
        # 空白換成 U+2581，▁a 分數 -1.5 高於 ab
        self.assertEqual(self.pieces(" ab"), [S + "a", "b"])

    def test_no_dummy_prefix(self):
        self.assertEqual(self.pieces("a"), ["a"])

    def test_markers(self):
        self.assertEqual(self.pieces("<|im_start|>ab<|im_end|>"), ["<|im_start|>", "ab", "<|im_end|>"])
        self.assertEqual(self.pieces("<tool_call>"), ["<tool_call>"])

    def test_byte_fallback(self):
        self.assertEqual(self.pieces("é"), ["<0xC3>", "<0xA9>"])
        self.assertEqual(self.pieces("中"), ["中"])

    def test_decode(self):
        for s in ["abc a", "é中 <|im_end|>", " x y", ""]:
            self.assertEqual(self.t.decode(self.t.encode(s)), s)

    def test_matches_reference_on_random_strings(self):
        rng = random.Random(0)
        alphabet = ["a", "b", "c", " ", "中", "é", "<|im_end|>", "<tool_call>", "x", "\n"]
        for _ in range(3000):
            s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
            self.assertEqual(self.t.encode(s), ref_encode(self.t, s), s)

    def test_trailing_bytes_rejected(self):
        with self.assertRaises(ValueError):
            NeedleTokenizer(blob() + b"\0")


if __name__ == "__main__":
    unittest.main()
