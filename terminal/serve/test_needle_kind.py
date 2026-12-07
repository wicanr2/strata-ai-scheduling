"""serve/needle_kind.py 的單元測試。

    python -m pytest serve/test_needle_kind.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import needle_kind as nk  # noqa: E402


class NeedleKindTest(unittest.TestCase):
    def test_render_prompt(self):
        tools = [{"name": "f", "description": "中文", "parameters": {"type": "object"}}]
        p = nk.render_prompt(tools, "q")
        self.assertEqual(p, '<|im_start|>user\n<tools>[{"name":"f","description":"中文","parameters":{"type":"object"}}]</tools>\n'
                            "q<|im_end|>\n<|im_start|>assistant\n")
        self.assertTrue(nk.render_prompt("[]", "q", system=" s ").startswith("<|im_start|>system\ns<|im_end|>\n<|im_start|>user\n"))

    def test_parse_calls(self):
        self.assertEqual(nk.parse_calls('<think>\nx\n</think>\n<tool_call>[{"name":"f","arguments":{}}]</tool_call>'),
                         [{"name": "f", "arguments": {}}])
        self.assertEqual(nk.parse_calls("<tool_call>[]</tool_call>"), [])
        self.assertIsNone(nk.parse_calls("<tool_call>[{"))
        self.assertIsNone(nk.parse_calls("no call"))

    def test_check_body(self):
        self.assertEqual(nk.check_body({"tools": [], "query": "q"}), ([], "q", None, 256))
        for bad in [None, {"tools": [], "query": ""}, {"tools": 3, "query": "q"}, {"tools": [], "query": "q", "max_new_tokens": 0}]:
            with self.assertRaises(nk.BadRequest):
                nk.check_body(bad)

    def test_lcp(self):
        self.assertEqual(nk.lcp([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(nk.lcp([], [1]), 0)
        self.assertEqual(nk.lcp([1, 2], [1, 2, 3]), 2)

    def test_feed_and_reply(self):
        self.assertEqual(nk.feed_line([5, 6]), "FEED 5,6")
        self.assertEqual(nk.feed_line([5], top=3, dump="/w/x"), "FEED top=3 dump=/w/x 5")
        self.assertEqual(nk.parse_reply("R len=7 top=10:1.5,3:-2 ms=4.25"), (7, [(10, 1.5), (3, -2.0)], 4.25, None))
        self.assertEqual(nk.parse_reply("R len=7 top=10:1.5 lse=2.5 ms=4.25"), (7, [(10, 1.5)], 4.25, 2.5))
        with self.assertRaises(RuntimeError):
            nk.parse_reply("ERR token id out of range: 9999")

    def test_parse_conf(self):
        self.assertEqual(nk.parse_conf("C len=480 logit=-0.4328 conf=0.3934 ms=12.5"), (480, -0.4328, 0.3934, 12.5))
        with self.assertRaises(RuntimeError):
            nk.parse_conf("ERR CONF: this .cact has no confidence head")


if __name__ == "__main__":
    unittest.main()
