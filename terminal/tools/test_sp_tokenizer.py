"""tools/sp_tokenizer.py 的單元測試：用手寫的小詞表檢查 HF tokenizers 的語意（Metaspace 切分、BPE 合併順序、
byte fallback、unk 合併、added token 的 lstrip）。真實詞表的逐 id 對拍在實驗 repo 的 ada/c5-laya-tokenizer.sh。

    python -m pytest tools/test_sp_tokenizer.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from tools.sp_tokenizer import SpTokenizer, Unsupported, _split_on  # noqa: E402

VOCAB = {"<unk>": 0, "▁": 1, "a": 2, "b": 3, "▁a": 4, "ab": 5, "▁ab": 6, "<0xE4>": 7, "<0xB8>": 8, "<0xAD>": 9, "<m>": 10, "c": 11, "bc": 12}


def make(**over):
    tj = {"model": {"type": "BPE", "vocab": dict(VOCAB), "merges": ["a b", "▁ ab", "▁ a", "b c"], "byte_fallback": True, "fuse_unk": True,
                    "unk_token": "<unk>"},
          "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
          "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
          "added_tokens": [{"id": 10, "content": "<m>", "special": True, "lstrip": True, "rstrip": False, "single_word": False, "normalized": False}]}
    for k, v in over.items():
        if k in tj["model"]:
            tj["model"][k] = v
        else:
            tj[k] = v
    return SpTokenizer(tj)


class SplitTest(unittest.TestCase):
    def test_merged_with_next_keeps_each_delimiter_apart(self):
        # HF：連續的分隔符各自成段，只有最後一個併進後面的文字
        self.assertEqual(_split_on("▁▁▁a▁b", "▁", "MergedWithNext"), ["▁", "▁", "▁a", "▁b"])
        self.assertEqual(_split_on("a▁", "▁", "MergedWithNext"), ["a", "▁"])
        self.assertEqual(_split_on("▁a▁▁b", "▁", "MergedWithNext"), ["▁a", "▁", "▁b"])

    def test_merged_with_previous(self):
        self.assertEqual(_split_on("a▁▁b", "▁", "MergedWithPrevious"), ["a▁", "▁", "b"])


class EncodeTest(unittest.TestCase):
    def setUp(self):
        self.t = make()

    def test_merge_order_by_rank(self):
        # a+b（rank 0）先合併，再 ▁+ab（rank 1）；▁+a（rank 2）因此用不到
        self.assertEqual(self.t.encode("ab"), [6])
        self.assertEqual(self.t.encode("a b"), [4, 1, 3])

    def test_byte_fallback_and_fused_unk(self):
        self.assertEqual(self.t.encode("中"), [1, 7, 8, 9])
        self.assertEqual(self.t.encode("éé"), [1, 0])                # 兩個查不到的字併成一個 unk
        self.assertEqual(make(fuse_unk=False).encode("éé"), [1, 0, 0])

    def test_pending_unk_goes_after_byte_tokens(self):
        # HF BPE::merge_word：byte fallback 不送出暫存的 unk，詞表命中時才送出
        self.assertEqual(self.t.encode("é中a"), [1, 7, 8, 9, 0, 2])

    def test_added_token_lstrip_and_prepend_per_segment(self):
        self.assertEqual(self.t.encode("ab  <m>ab"), [6, 10, 6])     # <m> 吃掉左邊的空白；每段各自補 ▁
        self.assertEqual(self.t.encode("<m>"), [10])

    def test_prepend_first_and_never(self):
        first = make(pre_tokenizer={"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": True})
        self.assertEqual(first.encode("ab<m>ab"), [6, 10, 5])
        never = make(pre_tokenizer={"type": "Metaspace", "replacement": "▁", "prepend_scheme": "never", "split": True})
        self.assertEqual(never.encode("ab"), [5])

    def test_unsupported_parts_are_refused(self):
        with self.assertRaises(Unsupported):
            make(normalizer={"type": "NFKC"})
        with self.assertRaises(Unsupported):
            make(pre_tokenizer={"type": "ByteLevel"})


if __name__ == "__main__":
    unittest.main()
