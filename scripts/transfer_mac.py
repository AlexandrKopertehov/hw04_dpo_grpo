"""Pack only the finished dev runs and the two selected adapters for Colab."""

import argparse
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import selection, summary
from run import audit_budget, verify_adapter
from src.common import MODEL, REVISION, bind, config, read, save


def pack(runs):
    cfg = config()
    root = runs / "main"
    bind(root, cfg)
    audit_budget(root, cfg)
    metrics = summary(root, cfg)
    chosen = selection(metrics, cfg)
    save(root / "selection.json", chosen)
    files = [
        "settings.json",
        "selection.json",
        "samples.json",
        "pairs_stats.json",
        "dpo_train_ids.json",
        "grpo/train_ids.json",
        "grpo/curve.json",
    ]
    for row in metrics:
        name = row["name"]
        files.extend([f"{name}/dev.jsonl", f"{name}/dev_state.json"])
        if name != "base":
            files.extend([f"{name}/training.json", f"{name}/history.json"])
    for name in chosen.values():
        verify_adapter(root, name)
        metadata = read(root / name / "adapter/adapter_config.json")
        if metadata["base_model_name_or_path"] != MODEL or metadata.get(
            "revision"
        ) not in (None, REVISION):
            raise ValueError(f"{name}: check adapter origin")
        files.extend(
            [
                f"{name}/adapter/adapter_config.json",
                f"{name}/adapter/adapter_model.safetensors",
            ]
        )
    target = runs / "hw04_for_t4.zip"
    tmp = target.with_suffix(".partial")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=2) as archive:
        for path in files:
            archive.write(root / path, "main/" + path)
    with ZipFile(tmp) as archive:
        if archive.testzip() is not None:
            raise OSError("Archive verification failed")
    tmp.replace(target)
    print("Для T4:", target, chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs_mac"))
    pack(parser.parse_args().runs)
