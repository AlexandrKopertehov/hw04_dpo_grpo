import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from collect_pairs import build_pairs
from evaluate import choose, summary
from predict import infer
from score import extract_answer
from src.common import bind, config, jsonl, read, rows, save, train_rows
from train import accuracy_reward, latest, verify_groups
from validate_submission import check, replay_rate, validate


def answer(text):
    return {"text": text, "answer": extract_answer(text), "tokens": 6}


class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.refs = [
            {"id": str(i), "question": "?", "solution": "x", "answer": str(i)}
            for i in range(3)
        ]

    def test_scoring(self):
        self.assertEqual(
            accuracy_reward(
                ["#### $1,200.0", "#### -2\n#### 3", "42", "#### 5.0"],
                ["1200", 3, 42, 5],
            ),
            [1, 0, 0, 1],
        )

    def test_groups(self):
        groups = [
            {"id": str(i), "samples": [answer(s) for s in values]}
            for i, values in enumerate(
                [["#### 0", "oops"], ["#### 1", "#### 1"], ["#### 3", "#### 4"]]
            )
        ]
        pairs, counts = build_pairs(self.refs, groups)
        self.assertEqual([p["chosen"] for p in pairs], ["#### 0"])
        self.assertEqual(
            counts, {"all_wrong": 1, "all_correct": 1, "mixed": 1, "invalid": 1}
        )

    def test_budget(self):
        cfg = config()
        self.assertEqual(cfg["budget"], 2000)
        self.assertEqual(cfg["steps"] * cfg["grpo_batch"], cfg["budget"])
        if Path("data/train.jsonl").exists():
            samples = train_rows(cfg)
            self.assertEqual(samples, train_rows(cfg))
            self.assertEqual(len({r["id"] for r in samples}), 500)
        bind(self.root, cfg)
        with self.assertRaises(ValueError):
            bind(self.root, config(True))

    def test_checkpoint(self):
        for i in [3, 20, 45]:
            folder = self.root / f"checkpoint-{i}"
            folder.mkdir()
            if i < 45:
                save(folder / "complete.json", {})
        self.assertEqual(latest(self.root).name, "checkpoint-20")

    def test_files(self):
        data = [{"id": r["id"], **answer("#### " + r["id"])} for r in self.refs]
        self.assertEqual(check(self.refs, data), 1)
        self.assertEqual(replay_rate(data, data[::-1]), 1)
        with self.assertRaises(ValueError):
            check(self.refs, data[:-1] + [data[0]])
        data[0]["text"] = "wrong"
        with self.assertRaises(ValueError):
            check(self.refs, data)

    @patch("builtins.print")
    @patch("predict.load_model")
    @patch("predict.tokenizer")
    @patch("predict.generate")
    def test_resume(self, generate, *_):
        src = self.root / "dev_inputs.jsonl"
        out = self.root / "base/dev.jsonl"
        state = self.root / "base/dev_state.json"
        jsonl(src, self.refs)
        generate.side_effect = [
            [answer("#### 0"), answer("oops")],
            RuntimeError("interruption"),
        ]
        with self.assertRaises(RuntimeError):
            infer(src, out, batch_size=2, state_path=state)
        self.assertFalse(out.exists())
        self.assertEqual(len(read(state)["records"]), 2)
        generate.side_effect = [[answer("#### 2")]]
        infer(src, out, batch_size=2, state_path=state)
        self.assertEqual(len(rows(out)), 3)
        metrics = summary(self.root, config())[0]
        self.assertAlmostEqual(metrics["dev_accuracy"], 2 / 3)
        self.assertEqual(metrics["at_limit"], 0)

    def test_grpo_logging(self):
        logged = {}
        rewards = accuracy_reward(
            ["#### 2", "oops", "#### 3", "#### 1"],
            ["2", "2", "3", "3"],
            log_metric=logged.__setitem__,
            source_index=[1, 1, 0, 0],
            group_size=[2] * 4,
        )
        self.assertEqual(rewards, [1, 0, 1, 0])
        self.assertEqual(
            logged, {"source_0": 1, "source_1": 0, "formatted": 0.75, "sample_count": 4}
        )
        with self.assertRaises(ValueError):
            accuracy_reward(
                ["a", "b"],
                ["1", "2"],
                log_metric=logged.__setitem__,
                source_index=[0, 1],
                group_size=[2, 2],
            )

    def test_duplicate_grpo_questions(self):
        cfg = config() | {"questions": 4}
        with self.assertRaises(ValueError):
            verify_groups(
                [{"source_0": 1, "source_1": 2}, {"source_0": 1, "source_1": 3}], cfg
            )

    def test_cache_identity(self):
        path = self.root / "in.jsonl"
        jsonl(path, self.refs)
        state = self.root / "state.json"
        save(state, {"signature": "stale", "records": []})
        with self.assertRaises(ValueError):
            infer(path, self.root / "out.jsonl", state_path=state)

    def test_smoke_is_excluded(self):
        with self.assertRaises(ValueError):
            choose([], config(True))

    @patch("builtins.print")
    def test_thresholds(self, *_):
        # Synthetic ids only. No official files need to be created or modified.
        refs = [{"id": i} for i in range(1319)]

        def predictions(count):
            return [
                r | answer("#### 2" if r["id"] < count else "missing") for r in refs
            ]

        pred = predictions(1254)
        sample = refs[:64]
        mapped = {
            "test_inputs.jsonl": refs,
            "test_answers_base.jsonl": predictions(0),
            "test_answers_dpo.jsonl": pred,
            "test_answers_grpo.jsonl": pred,
            "inputs.jsonl": sample,
            "dpo.jsonl": pred[:64],
            "grpo.jsonl": pred[:64],
        }
        with patch(
            "validate_submission.rows", side_effect=lambda path: mapped[Path(path).name]
        ):
            validate(self.root, self.root / "replay")
            mapped["test_answers_dpo.jsonl"] = predictions(1253)
            with self.assertRaisesRegex(ValueError, "dpo <95%"):
                validate(self.root, self.root / "replay")
            mapped["test_answers_dpo.jsonl"] = pred
            mapped["grpo.jsonl"] = predictions(57)[:64]
            with self.assertRaisesRegex(ValueError, "grpo <90%"):
                validate(self.root, self.root / "replay")
            mapped["grpo.jsonl"] = predictions(58)[:64]
            validate(self.root, self.root / "replay")

    def test_selection(self):
        cfg = config()
        items = [
            {
                "name": n,
                "method": n[:3].upper(),
                "generations": 2000,
                "format_share": f,
                "dev_accuracy": a,
            }
            for n, f, a in [
                ("base", 0.8, 0.4),
                ("dpo", 0.99, 0.5),
                ("dpo05", 0.94, 0.6),
                ("dpo30", 0.98, 0.52),
                ("grpo", 0.99, 0.55),
            ]
        ]
        self.assertEqual(choose(items, cfg), "dpo30")
        items[-1]["generations"] = 1999
        with self.assertRaises(ValueError):
            choose(items, cfg)


if __name__ == "__main__":
    unittest.main()
