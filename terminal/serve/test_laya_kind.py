"""serve/laya_kind.py 的單元測試：題目檢查、序列組成（預算縮減、狀態截斷）、溫度、答案格式、引擎行協定。
用假的分詞器（每個字元一個 id），不需要權重。真實分詞器與參考序列的對拍在實驗 repo 的 ada/c5-laya-tokenizer.sh。

    python -m pytest serve/test_laya_kind.py
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import laya_kind as K  # noqa: E402

SPECIAL = {"cls": 2, "sep": 1, "mask": 4, "mask_text": "<mask>"}


class CharTok:
    """每個字元一個 id（1000 + 碼位），足以檢查長度與截斷。"""

    def encode(self, text):
        return [1000 + ord(c) for c in text]


class QuestionTest(unittest.TestCase):
    def test_choice_list_becomes_labels(self):
        q = K.to_internal("d", {"type": "choice", "instructions": "x", "criteria": ["a", "b"]})
        self.assertEqual(q["crit"], {"a": None, "b": None})
        self.assertEqual(K.render_options(q), ["a", "b"])

    def test_bad_questions(self):
        for bad in ({"type": "pick"}, {"type": "choice", "criteria": ["a", "a"]}, {"type": "choice", "criteria": ["a"]},
                    {"type": "score", "criteria": ["only"]}, {"type": "noul", "criteria": {"maybe": "x"}}):
            with self.assertRaises(K.BadRequest):
                K.to_internal("q", bad)

    def test_options_render_like_rl_common(self):
        self.assertEqual(K.render_options({"t": "choice", "crit": {"go": "now", "wait": None}}), ["go: now", "wait"])
        self.assertEqual(K.render_options({"t": "score", "crit": ["low", "high"]}), ["level 0: low", "level 1: high"])
        self.assertEqual(K.render_options({"t": "noul", "crit": None}),
                         ["false: no, the statement does not hold", "true: yes, the statement holds"])

    def test_instructions_object_is_json(self):
        q = K.to_internal("d", {"type": "noul", "instructions": {"任務": 1}})
        self.assertEqual(q["ins"], '{"任務": 1}')


class SequenceTest(unittest.TestCase):
    def test_layout_and_markers(self):
        q = {"t": "noul", "ins": "ok?", "crit": {"true": "y", "false": "n"}}
        ids, markers = K.build_sequence(CharTok(), SPECIAL, "s", q, 1024, 256)
        head = CharTok().encode("noul question: ok?")
        self.assertEqual(ids[:1 + len(head) + 1], [2] + head + [1])
        self.assertEqual([ids[m] for m in markers], [4, 4])
        self.assertEqual(ids[markers[1] + 1:markers[1] + 9], CharTok().encode(" true: y"))
        self.assertEqual(ids[-2:], [1000 + ord("s"), 1])

    def test_mask_text_is_removed(self):
        q = {"t": "noul", "ins": "a<mask>b", "crit": None}
        ids, markers = K.build_sequence(CharTok(), SPECIAL, "x<mask>y", q, 1024, 256)
        head = CharTok().encode("noul question: a b")
        self.assertEqual(ids[1:1 + len(head)], head)
        self.assertEqual(ids[-4:-1], CharTok().encode("x y"))
        self.assertEqual([i for i, v in enumerate(ids) if v == 4], markers)   # 只有選項前的 [MASK]

    def test_option_budget_shrinks_every_option(self):
        q = {"t": "score", "crit": ["z" * 60] * 6, "ins": "q"}
        ids, markers = K.build_sequence(CharTok(), SPECIAL, "", q, 1024, 256)
        lens = [b - a for a, b in zip(markers, markers[1:])]
        self.assertTrue(all(n == max(4, (256 - 16) // 6) for n in lens))     # 每個選項（含 [MASK]）縮成 40

    def test_state_truncation_keeps_start_or_end(self):
        q = {"t": "noul", "ins": "", "crit": None}
        text = "".join(chr(0x4e00 + i) for i in range(400))
        ids, _ = K.build_sequence(CharTok(), SPECIAL, text, q, 128, 64)
        self.assertEqual(len(ids), 128)
        self.assertIn(1000 + 0x4e00, ids)                              # 字串狀態保留開頭
        self.assertNotIn(1000 + 0x4e00 + 399, ids)
        convo = ["m%03d" % i for i in range(200)]
        ids2, _ = K.build_sequence(CharTok(), SPECIAL, convo, q, 128, 64)
        self.assertEqual(len(ids2), 128)
        self.assertEqual(ids2[-3:-1], CharTok().encode('"]'))          # 對話（list）保留尾端

    def test_no_room_for_state(self):
        q = {"t": "choice", "ins": "q" * 300, "crit": {"a": None, "b": None}}
        ids, markers = K.build_sequence(CharTok(), SPECIAL, ["x"] * 50, q, 64, 256)
        self.assertLessEqual(len(ids), 64)


class TemperatureAnswerTest(unittest.TestCase):
    def test_bucket_and_clamp(self):
        self.assertEqual(K.temp_bucket(0, 2), "choice:2")
        self.assertEqual(K.temp_bucket(1, 7), "score:6-10")
        self.assertEqual(K.temperature_for([1.0, 1.0, 1.0], {"choice:11+": 0.1006}, 0, 12), 0.5)
        self.assertEqual(K.temperature_for([9.0, 1.0, 1.0], {}, 0, 3), 5.0)
        self.assertEqual(K.temperature_for([float("nan"), 1.0, 1.0], {}, 0, 3), 1.0)

    def test_answers(self):
        q = {"t": "choice", "crit": {"go": None, "wait": None, "up": None}}
        a = K.make_answer(q, [0.0, 0.0, math.log(2)], [0.9, 0.1], 1.0)
        self.assertEqual(a["choice"], "up")
        self.assertEqual(a["probabilities"], {"go": 0.25, "wait": 0.25, "up": 0.5})
        self.assertEqual(a["answer_confidence"], 0.5)
        n = K.make_answer({"t": "noul", "crit": None}, [0.0, 0.0], [0.2, 0.8], 1.0)
        self.assertEqual((n["noul"], n["rl_agent"]["act"]["escalate"]), (0.5, 0.8))
        s = K.make_answer({"t": "score", "crit": ["a", "b"]}, [0.0, 0.0], [1.0, 0.0], 1.0)
        self.assertEqual(s["score"], 0.5)


class ProtocolTest(unittest.TestCase):
    def test_lines(self):
        self.assertEqual(K.score_line(2, [5, 9], [2, 3, 1]), "SCORE qtype=2 markers=5,9 2,3,1")
        self.assertEqual(K.score_line(0, [1, 2], [7], "/w/x"), "SCORE qtype=0 markers=1,2 dump=/w/x 7")
        with self.assertRaises(K.BadRequest):
            K.score_line(0, [1, 2], [7], "/w x")
        self.assertEqual(K.parse_reply("R logits=1.5,-2 act=1,0 ms=3.25"), ([1.5, -2.0], [1.0, 0.0], 3.25))
        with self.assertRaises(RuntimeError):
            K.parse_reply("ERR need at least 2 option markers")
        self.assertEqual(K.parse_info("INFO engine=strata-laya-0 arch=laya threads=8")["threads"], "8")


if __name__ == "__main__":
    unittest.main()
