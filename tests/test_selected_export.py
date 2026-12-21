"""The transfer, prediction, replay and export must use the same two adapters."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from evaluate import selection
from run import final
from scripts.transfer_mac import pack
from src.common import MODEL, config, read, save, write


class SelectedExport(unittest.TestCase):
    @patch("builtins.print")
    def test_scaled_selection(self, _):
        cfg = config()
        chosen = {"dpo": "dpo05_a16", "grpo": "grpo_a8"}
        items = []
        for n in (
            "base",
            *cfg["dpo_betas"],
            "dpo05_step50",
            "grpo",
            "dpo05_a16",
            "grpo_a16",
            "grpo_a8",
        ):
            items.append(
                {
                    "name": n,
                    "method": "BASE"
                    if n == "base"
                    else n.split("_")[0].rstrip("053").upper(),
                    "dev_accuracy": 0.51 if n in chosen.values() else 0.52,
                    "format_share": 0.98 if n in chosen.values() else 0.93,
                    "generations": 0 if n == "base" else cfg["budget"],
                }
            )
        self.assertEqual(selection(items, cfg), chosen)
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            root = runs / "main"
            for filename in (
                "samples.json",
                "pairs_stats.json",
                "dpo_train_ids.json",
                "grpo/train_ids.json",
                "grpo/curve.json",
            ):
                save(root / filename, [])
            for item in items:
                n = item["name"]
                for filename in (
                    "dev.jsonl",
                    "dev_state.json",
                    "training.json",
                    "history.json",
                ):
                    save(root / n / filename, {})
                if n != "base":
                    folder = root / n / "adapter"
                    save(
                        folder / "adapter_config.json",
                        {
                            "base_model_name_or_path": MODEL,
                            "lora_alpha": int(n.split("_a")[1]) if "_a" in n else 32,
                        },
                    )
                    write(folder / "adapter_model.safetensors", n)
            with (
                patch("scripts.transfer_mac.audit_budget"),
                patch("scripts.transfer_mac.summary", return_value=items),
                patch("scripts.transfer_mac.verify_adapter"),
            ):
                pack(runs)
            with ZipFile(runs / "hw04_for_t4.zip") as z:
                self.assertEqual(
                    {
                        name.split("/")[1]
                        for name in z.namelist()
                        if "/adapter/" in name
                    },
                    set(chosen.values()),
                )
                self.assertEqual(json.loads(z.read("main/selection.json")), chosen)

            calls = []

            def mock_predict(adapter, inputs, output, state=None):
                calls.append(adapter)
                write(output, "{}")
                if state:
                    save(state, {"records": []})

            save(root / "replay/audit.json", {"failures": []})
            for filename in (
                "reward_curve.png",
                "experiments.csv",
                "details.csv",
                "report_draft.md",
            ):
                write(root / filename, "fixture")
            with (
                patch("run.predict", side_effect=mock_predict),
                patch("run.rows", return_value=[{"id": i} for i in range(64)]),
                patch("run.audit_budget"),
                patch("run.verify_adapter"),
                patch("run.validate"),
                patch("src.bundle.draft"),
            ):
                final(root, cfg, items)
            self.assertEqual(
                calls,
                [
                    "none",
                    *[
                        root / name / "adapter"
                        for name in chosen.values()
                        for _ in range(2)
                    ],
                ],
            )
            self.assertEqual(read(root / "selection.json"), chosen)
            with ZipFile(root / "hw04_submission.zip") as z:
                for method, n in chosen.items():
                    self.assertEqual(
                        z.read(f"adapters/{method}/adapter_model.safetensors"),
                        n.encode(),
                    )
                    self.assertEqual(
                        json.loads(z.read(f"adapters/{method}/adapter_config.json"))[
                            "lora_alpha"
                        ],
                        int(n.split("_a")[1]),
                    )
                self.assertFalse(
                    any(
                        name.startswith("project/data/")
                        or (
                            name.startswith("project/")
                            and name.endswith(".safetensors")
                        )
                        for name in z.namelist()
                    )
                )
