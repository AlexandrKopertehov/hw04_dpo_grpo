"""One more DPO fit on the original samples if solutions still run out of space."""

import shutil
from statistics import mean

from score import is_correct
from src.common import bind, jsonl, read, rows, save, train_rows

NAME = "dpo05_compact"
SHORT = "dpo05_short"


def compact_pairs(data, groups, first_negative=False):
    pairs, lengths = [], []
    for row, group in zip(data, groups, strict=True):
        if row["id"] != group["id"]:
            raise ValueError("Wrong question order")
        good, bad = [], []
        for sample in group["samples"]:
            (good if is_correct(sample["text"], row["answer"]) else bad).append(sample)
        if good and bad:
            chosen = min(good, key=lambda x: x["tokens"])
            rejected = bad[0] if first_negative else max(bad, key=lambda x: x["tokens"])
            lengths.append((chosen["tokens"], rejected["tokens"]))
            pairs.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "chosen": chosen["text"],
                    "rejected": rejected["text"],
                }
            )
    return pairs, lengths


def prepare(root, dest, cfg, first_negative=False):
    if cfg["smoke"] or read(root / "settings.json") != read(dest / "settings.json"):
        raise ValueError("Source mismatch")
    work = dest / ("short_fit" if first_negative else "compact_fit")
    bind(work, cfg)
    groups = read(root / "samples.json")["groups"]
    if len(groups) * cfg["group"] != cfg["budget"] or any(
        len(g["samples"]) != cfg["group"] for g in groups
    ):
        raise ValueError("Incomplete samples")
    pairs, lengths = compact_pairs(train_rows(cfg), groups, first_negative)
    stats = read(root / "pairs_stats.json")
    if len(pairs) != stats["mixed"] or stats["generations"] != cfg["budget"]:
        raise ValueError("Inconsistent DPO budget")
    path = work / "pairs.jsonl"
    if path.exists() and rows(path) != pairs:
        raise ValueError("Changed compact pairs")
    jsonl(path, pairs)
    save(work / "pairs_stats.json", stats)
    print(
        "Pairs",
        len(pairs),
        "mean lengths",
        [mean(x) for x in zip(*lengths)],
        flush=True,
    )
    return work


def fit_compact(root, dest, cfg, invoke, predict, first_negative=False):
    work = prepare(root, dest, cfg, first_negative)
    source = work / "dpo05"
    target = dest / (SHORT if first_negative else NAME)
    if not (source / "training.json").exists():
        invoke("train.py", "dpo05", "--runs", work)
    for f in (
        "adapter/adapter_config.json",
        "adapter/adapter_model.safetensors",
        "training.json",
        "history.json",
    ):
        path = target / f
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / f, path)
    predict(
        target / "adapter",
        root / "dev_inputs.jsonl",
        target / "dev.jsonl",
        target / "dev_state.json",
    )
