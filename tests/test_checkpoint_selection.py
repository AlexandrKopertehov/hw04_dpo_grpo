import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from checkpoints import check_names
from evaluate import choose
from predict import infer
from run import verify_adapter
from src.common import config, jsonl, save


class DevSelection(unittest.TestCase):
    def test_variant(self):
        cfg = config()
        names = ["base", *cfg["dpo_betas"], "dpo05_step50", "grpo"]
        self.assertTrue(check_names(names, cfg))
        self.assertFalse(check_names(names + ["dpo05_step50"], cfg))
        self.assertFalse(check_names(names + ["unknown"], cfg))
        self.assertFalse(check_names(names[1:], cfg))
        items = [
            {
                "name": n,
                "method": "DPO" if n.startswith("dpo") else n.upper(),
                "generations": cfg["budget"] if n != "base" else 0,
                "dev_accuracy": 0.48 if n == "dpo05_step50" else 0.53,
                "format_share": 0.99 if n == "dpo05_step50" else 0.92,
            }
            for n in names
        ]
        # No model with both high coverage and at least base accuracy.
        self.assertEqual(choose(items, cfg), "dpo05_step50")
        # Prefer an improving model over one with high format but low accuracy.
        items[0]["dev_accuracy"] = 0.44
        items[-2]["dev_accuracy"] = 0.31
        items[1]["format_share"] = 0.96
        self.assertEqual(choose(items, cfg), "dpo")

    @patch("predict.load_model")
    @patch("predict.tokenizer")
    @patch("predict.generate")
    def test_verify_adapter(self, generate, *_):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "dpo"
            adapter = folder / "adapter"
            save(adapter / "adapter_config.json", {"lora_alpha": 32})
            weights = adapter / "adapter_model.safetensors"
            weights.write_bytes(b"fixture")
            inputs = root / "dev.jsonl"
            sample = [{"id": "1", "question": "?"}]
            jsonl(inputs, sample)
            generate.return_value = [{"text": "#### 1", "answer": "1", "tokens": 3}]
            infer(
                inputs,
                folder / "dev.jsonl",
                adapter,
                state_path=folder / "dev_state.json",
            )
            with patch("run.rows", return_value=sample):
                verify_adapter(root, "dpo")
                weights.write_bytes(b"different")
                with self.assertRaises(ValueError):
                    verify_adapter(root, "dpo")
                weights.write_bytes(b"fixture")
                save(adapter / "adapter_config.json", {"lora_alpha": 16})
                with self.assertRaises(ValueError):
                    verify_adapter(root, "dpo")
