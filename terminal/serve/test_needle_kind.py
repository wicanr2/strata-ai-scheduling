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



# 文法測試用的小詞表：id 0 是 control（空位元組），1、2 是 <tool_call>、</tool_call>，其餘是下列字串
_PIECES = ['[{"name":"', "inspect", "_slot", "retrieve", "_pallet", "inspect_slot", '"', '",', '"arguments":{"', "slot",
           "pallet", "destination", '":"', "C12", '","', '"}}]', "move", "x", '"name":"', "dest"]
_TC_START, _TC_END = 1, 2
_TOKENS = [b"", b"<tool_call>", b"</tool_call>"] + [p.encode() for p in _PIECES]
_ID = {p: i + 3 for i, p in enumerate(_PIECES)}
_TOOLS = [{"name": "inspect_slot", "parameters": {"type": "object", "properties": {"slot": {"type": "string"}}}},
          {"name": "retrieve_pallet", "parameters": {"type": "object", "properties": {"pallet": {}, "destination": {}}}}]


def _grammar():
    return nk.ToolGrammar(_TOOLS, _TOKENS, _TC_START, _TC_END)


def _feed(g, *pieces):
    for p in pieces:
        g.update(p if isinstance(p, int) else _ID[p])


def _top(*pieces):
    return [(_ID[p], 10.0 - i) for i, p in enumerate(pieces)]


class NeedleGrammarTest(unittest.TestCase):
    def test_tool_defs(self):
        self.assertEqual(nk.tool_defs(_TOOLS), [("inspect_slot", ["slot"]), ("retrieve_pallet", ["pallet", "destination"])])
        self.assertEqual(nk.tool_defs('[{"name":"f","parameters":{"a":{"type":"string"},"b":1}}]'), [("f", ["a"])])
        self.assertEqual(nk.tool_defs([{"type": "function", "function": {"name": "g"}}]), [("g", [])])
        self.assertEqual(nk.tool_defs("not json"), [])

    def test_trie(self):
        t = nk.Trie([b"inspect_slot", b"in"])
        root = 0
        self.assertTrue(t.token_ok(root, b"insp"))
        self.assertTrue(t.token_ok(root, b'in"'))
        self.assertFalse(t.token_ok(root, b'insp"'))
        self.assertTrue(t.token_ok(root, b'inspect_slot","x'))  # " 之後不再檢查
        self.assertFalse(t.token_ok(root, b"x"))
        self.assertTrue(t.token_ok(root, b""))

    def test_inactive_outside_tool_call(self):
        g = _grammar()
        _feed(g, '[{"name":"')
        self.assertFalse(g.constrained())
        self.assertEqual(g.pick(_top("retrieve", "inspect")), (_ID["retrieve"], 10.0))

    def test_name(self):
        g = _grammar()
        _feed(g, _TC_START, '[{"name":"')
        self.assertTrue(g.constrained())
        self.assertEqual(g.pick(_top("move", "x", "retrieve")), (_ID["retrieve"], 8.0))
        self.assertIsNone(g.pick(_top("move", "x")))
        _feed(g, "inspect")
        self.assertEqual(g.pick(_top('"', "_pallet", "_slot")), (_ID["_slot"], 8.0))  # "inspect" 不是完整名稱
        _feed(g, "_slot")
        self.assertEqual(g.pick(_top('",')), (_ID['",'], 10.0))
        _feed(g, '",')
        self.assertFalse(g.constrained())
        self.assertEqual(g.sm.current_function, "inspect_slot")

    def test_arg_keys_unique_and_values_free(self):
        g = _grammar()
        _feed(g, _TC_START, '[{"name":"', "retrieve", "_pallet", '",', '"arguments":{"')
        self.assertTrue(g.constrained())
        self.assertEqual(g.pick(_top("slot", "dest", "pallet")), (_ID["dest"], 9.0))
        _feed(g, "pallet", '":"')
        self.assertFalse(g.constrained())  # 值字串不限制
        _feed(g, '"name":"')  # 值裡出現 "name":" 不觸發
        self.assertFalse(g.constrained())
        _feed(g, '","')
        self.assertTrue(g.constrained())
        self.assertEqual(g.pick(_top("pallet", "destination")), (_ID["destination"], 9.0))  # pallet 已用過
        _feed(g, "destination", '":"', "C12", '"}}]', _TC_END)
        self.assertFalse(g.constrained())

    def test_unknown_function_and_off_trie_unconstrained(self):
        g = _grammar()
        _feed(g, _TC_START, '[{"name":"', "move", '",', '"arguments":{"')
        self.assertFalse(g.constrained())  # 工具名不在宣告裡
        g = _grammar()
        _feed(g, _TC_START, '[{"name":"', "x")
        self.assertFalse(g.constrained())  # 已寫的部分不在字典樹上

    def test_server_step_refetch(self):
        """top-K 沒有合法 token 時 TRUNC 退一格、以整個詞表重餵同一個 token。"""
        from serve import needle_server

        class FakeEngine:
            def __init__(self):
                self.log = []
                self.n = 10

            def request(self, line):
                self.log.append(line)
                if line.startswith("TRUNC"):
                    self.n = int(line.split()[1])
                    return f"OK {self.n}"
                self.n += len(line.split()[-1].split(","))
                k = int(line.split()[1][4:]) if line.split()[1].startswith("top=") else 1
                order = [_ID["move"], _ID["x"], _ID["retrieve"]] + [i for i in range(len(_TOKENS)) if i not in (_ID["move"], _ID["x"], _ID["retrieve"])]
                return f"R len={self.n} top=" + ",".join(f"{t}:{-j}" for j, t in enumerate(order[:k])) + " lse=1 ms=1"

        svc = needle_server.NeedleService.__new__(needle_server.NeedleService)
        svc.engine, svc.cur, svc.vocab = FakeEngine(), list(range(10)), len(_TOKENS)
        g = _grammar()
        _feed(g, _TC_START, '[{"name":"')
        gs = {"constrained_steps": 0, "changed_steps": 0, "refetches": 0}
        nxt, lp, _ = svc._step([7], g, 2, gs)
        self.assertEqual((nxt, lp), (_ID["retrieve"], -3.0))
        self.assertEqual(gs, {"constrained_steps": 1, "changed_steps": 1, "refetches": 1})
        self.assertEqual(svc.engine.log, ["FEED top=2 7", "TRUNC 10", f"FEED top={len(_TOKENS)} 7"])
        self.assertEqual(len(svc.cur), 11)
        nxt, _, _ = svc._step([8], g, 3, gs)  # top-3 內有合法 token：不重取
        self.assertEqual((nxt, gs["refetches"]), (_ID["retrieve"], 1))


if __name__ == "__main__":
    unittest.main()
