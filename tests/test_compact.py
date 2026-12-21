import unittest

from checkpoints import check_names
from compact import compact_pairs
from src.common import config


class CompactPairs(unittest.TestCase):
    def test_order_and_ties(self):
        data = [{"id": str(i), "question": "Q", "answer": "3"} for i in range(2)]
        groups = [
            {
                "id": "0",
                "samples": [
                    {"text": t, "tokens": n}
                    for t, n in [
                        ("long #### 3", 10),
                        ("#### 3", 5),
                        ("#### 1", 5),
                        ("no number", 256),
                    ]
                ],
            },
            {"id": "1", "samples": [{"text": "#### 6", "tokens": 4}] * 4},
        ]
        pairs, lengths = compact_pairs(data, groups)
        self.assertEqual(lengths, [(5, 256)])
        self.assertEqual(pairs[0]["chosen"], "#### 3")
        self.assertEqual(pairs[0]["rejected"], "no number")
        groups[0]["samples"][0]["tokens"] = 5
        self.assertEqual(compact_pairs(data, groups)[0][0]["chosen"], "long #### 3")
        with self.assertRaises(ValueError):
            compact_pairs(data, groups[::-1])

    def test_first_negative(self):
        data = [{"id": "a", "question": "Q", "answer": "5"}]
        group = [
            {
                "id": "a",
                "samples": [
                    {"text": "#### 6", "tokens": 5},
                    {"text": "no answer", "tokens": 256},
                    {"text": "#### 5", "tokens": 5},
                ],
            }
        ]
        pairs, lengths = compact_pairs(data, group, first_negative=True)
        self.assertEqual(pairs[0]["rejected"], "#### 6")
        self.assertEqual(lengths, [(5, 5)])

    def test_variant(self):
        cfg = config()
        self.assertTrue(
            check_names(["base", "grpo", *cfg["dpo_betas"], "dpo05_compact"], cfg)
        )
