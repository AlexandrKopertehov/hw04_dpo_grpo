"""Execute stages in isolated processes, freeing GPU memory after each."""

import argparse
import hashlib
import random
import subprocess
import sys
from pathlib import Path

from checkpoints import COMPACT, stage, variants
from compact import fit_compact
from evaluate import selection, summary
from prepare_data import prepare
from scales import TARGET, check_scales
from score import score
from src.common import (
    LIMIT,
    MODEL,
    REVISION,
    SYSTEM,
    bind,
    config,
    digest,
    jsonl,
    read,
    rows,
    save,
    train_rows,
)
from train import verify_groups
from validate_submission import validate


def invoke(*args):
    print("▶", *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def predict(adapter, inputs, output, state=None):
    extra = ["--state", state] if state else []
    invoke(
        "predict.py",
        "--adapter",
        adapter,
        "--input",
        inputs,
        "--output",
        output,
        *extra,
    )


def audit_budget(root, cfg):
    expected = sorted(r["id"] for r in train_rows(cfg))
    for file in ("dpo_train_ids.json", "grpo/train_ids.json"):
        if sorted(read(root / file)) != expected:
            raise ValueError(f"{file}: training sample differs from configured subset")
    groups = read(root / "samples.json")["groups"]
    if sorted(g["id"] for g in groups) != expected or any(
        len(g["samples"]) != cfg["group"] for g in groups
    ):
        raise ValueError("Incomplete DPO sample")
    curve = read(root / "grpo/curve.json")
    if [r["step"] for r in curve] != list(range(1, cfg["steps"] + 1)) or any(
        r["sample_count"] != cfg["grpo_batch"] for r in curve
    ):
        raise ValueError("Incomplete GRPO sample")
    if verify_groups(curve, cfg) != read(root / "grpo/train_ids.json"):
        raise ValueError("GRPO training ids do not match reward logs")
    print(
        f"Проверен бюджет каждого метода: {len(expected)} задач × {cfg['group']} решения"
    )


def verify_adapter(root, name):
    """Match the selected weights and metadata to the saved dev run before test."""
    folder = root / name
    adapter = folder / "adapter"
    weight_hash = hashlib.sha256(
        (adapter / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    key = digest([weight_hash, read(adapter / "adapter_config.json")])
    dev = rows("data/dev.jsonl")
    signature = digest([dev, key, 16, MODEL, REVISION, SYSTEM, LIMIT])
    if read(folder / "dev_state.json")["signature"] != signature:
        raise ValueError(f"{name}: adapter or inference settings differ from dev")


def final(root, cfg, items):
    selected = selection(items, cfg)
    audit_budget(root, cfg)
    for candidate in selected.values():
        verify_adapter(root, candidate)
    path = root / "selection.json"
    if path.exists() and read(path) != selected:
        raise ValueError(
            "Selected adapters changed since export. Use a fresh run folder."
        )
    save(path, selected)
    test = Path("data/test_inputs.jsonl")
    repeat = root / "replay"
    sample = random.Random(137).sample(rows(test), 64)
    jsonl(repeat / "inputs.jsonl", sample)
    for method, name in [("base", "base"), *selected.items()]:
        adapter = "none" if name == "base" else root / name / "adapter"
        predict(
            adapter,
            test,
            root / f"test_answers_{method}.jsonl",
            root / name / "test_state.json",
        )
        if method != "base":
            predict(adapter, repeat / "inputs.jsonl", repeat / f"{method}.jsonl")
    validate(root, repeat, strict=False)
    from src.bundle import package

    package(root, cfg, items, selected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument(
        "--mode",
        choices=["main", "smoke", "dpo", "grpo", "custom", "summary", "final", "all"],
        default="main",
    )
    parser.add_argument("--stages", nargs="+")
    a = parser.parse_args()
    smoke = a.mode == "smoke"
    cfg = config(smoke)
    root = a.runs / ("smoke" if smoke else "main")
    prepare()
    bind(root, cfg)
    dev = rows("data/dev.jsonl")
    jsonl(root / "dev_inputs.jsonl", dev[:8] if smoke else dev)
    full = ["base", "pairs", *cfg["dpo_betas"], "grpo"]
    stages = {
        "main": full,
        "all": full,
        "smoke": full,
        "dpo": full[:-1],
        "grpo": ["grpo"],
        "custom": a.stages,
        "summary": [],
        "final": [],
    }[a.mode]
    if stages is None or any(s not in full for s in stages):
        parser.error(f"Choose --stages from {full}")
    options = ["--runs", root] + (["--smoke"] if smoke else [])
    for name in stages:
        if name == "pairs" or name.startswith("dpo"):
            if not (root / "pairs_stats.json").exists():
                invoke("collect_pairs.py", *options)
            if name == "pairs":
                continue
        if name != "base" and not (root / name / "training.json").exists():
            invoke("train.py", name, *options)
        adapter = "none" if name == "base" else root / name / "adapter"
        if not (root / name / "dev.jsonl").exists():
            predict(
                adapter,
                root / "dev_inputs.jsonl",
                root / name / "dev.jsonl",
                root / name / "dev_state.json",
            )
    for variant, (parent, step) in variants(cfg).items():
        if parent not in stages or (root / variant / "dev.jsonl").exists():
            continue
        checkpoint = root / parent / "checkpoints" / f"checkpoint-{step}"
        if not (checkpoint / "complete.json").exists():
            print(f"{variant} пропущен, нет сохранения на шаге {step}")
            continue
        if read(root / parent / "training.json")["steps"] <= step:
            continue
        stage(root, root, cfg, variant)
        folder = root / variant
        predict(
            folder / "adapter",
            root / "dev_inputs.jsonl",
            folder / "dev.jsonl",
            folder / "dev_state.json",
        )
    if not smoke and stages:
        parents = [*cfg["dpo_betas"], *variants(cfg)]
        if (
            "dpo05" in cfg["dpo_betas"]
            and set(stages).intersection(cfg["dpo_betas"])
            and all((root / n / "dev.jsonl").exists() for n in cfg["dpo_betas"])
        ):
            candidates = [
                root / n for n in parents if (root / n / "dev.jsonl").exists()
            ]
            best_format = check_scales(root, root, cfg, "dpo05", candidates, predict)
            if best_format < TARGET:
                fit_compact(root, root, cfg, invoke, predict)
                if (root / "base/dev.jsonl").exists():
                    compact_score = score(rows(root / COMPACT / "dev.jsonl"), dev)
                    baseline = score(rows(root / "base/dev.jsonl"), dev)
                    if compact_score["accuracy"] < baseline["accuracy"]:
                        fit_compact(
                            root, root, cfg, invoke, predict, first_negative=True
                        )
        if "grpo" in stages:
            check_scales(root, root, cfg, "grpo", [root / "grpo"], predict)
    items = summary(root, cfg)
    if (
        not smoke
        and a.mode not in ("final", "all")
        and (root / "grpo/training.json").exists()
        and (root / "pairs_stats.json").exists()
    ):
        audit_budget(root, cfg)
    if a.mode in ("final", "all"):
        final(root, cfg, items)


if __name__ == "__main__":
    main()
