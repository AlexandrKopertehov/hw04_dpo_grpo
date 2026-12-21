"""One unbiased first correct/first incorrect pair per mixed group."""

import argparse
import time
from pathlib import Path

from score import is_correct
from src.common import bind, config, jsonl, read, save, train_rows
from src.generation import generate
from src.model import load_model, peak_gib, tokenizer


def build_pairs(data, groups):
    pairs = []
    counts = {"mixed": 0, "all_correct": 0, "all_wrong": 0, "invalid": 0}
    for row, group in zip(data, groups, strict=True):
        if row["id"] != group["id"]:
            raise ValueError("Different training subset or order")
        good, bad = [], []
        for ans in group["samples"]:
            counts["invalid"] += int(ans["answer"] is None)
            (good if is_correct(ans["text"], row["answer"]) else bad).append(
                ans["text"]
            )
        if good and bad:
            counts["mixed"] += 1
            pairs.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "chosen": good[0],
                    "rejected": bad[0],
                }
            )
        else:
            counts["all_correct" if good else "all_wrong"] += 1
    return pairs, counts


def collect(root, cfg):
    from transformers import set_seed

    data = train_rows(cfg)
    progress = root / "samples.json"
    state = (
        read(progress)
        if progress.exists()
        else {"groups": [], "seconds": 0, "peak_gib": 0}
    )
    groups = state["groups"]
    g = cfg["group"]
    size = 16 // g
    if len(groups) < len(data):
        tok = tokenizer()
        model = load_model()
        for start in range(len(groups), len(data), size):
            batch = data[start : start + size]
            set_seed(cfg["seed"] + start)
            t = time.perf_counter()
            answers = generate(model, tok, batch, cfg)
            if len(answers) != len(batch) * g:
                raise RuntimeError("Unexpected generation count")
            for i, r in enumerate(batch):
                groups.append({"id": r["id"], "samples": answers[i * g : (i + 1) * g]})
            state["seconds"] += time.perf_counter() - t
            state["peak_gib"] = max(state["peak_gib"], peak_gib())
            save(progress, state)
            print(f"DPO: {len(groups) * g}/{cfg['budget']} генераций", flush=True)
    if any(len(gr["samples"]) != g for gr in groups):
        raise ValueError("Incomplete DPO groups")
    pairs, stats = build_pairs(data, groups)
    if not pairs:
        raise ValueError("Нет смешанных групп для DPO. Проверьте samples.json.")
    stats.update(
        generations=sum(len(gr["samples"]) for gr in groups),
        minutes=state["seconds"] / 60,
        peak_gib=state["peak_gib"],
    )
    if stats["generations"] != cfg["budget"]:
        raise ValueError("Incomplete generation budget")
    save(root / "dpo_train_ids.json", [gr["id"] for gr in groups])
    jsonl(root / "pairs.jsonl", pairs)
    save(root / "pairs_stats.json", stats)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = config(a.smoke)
    bind(a.runs, cfg)
    collect(a.runs, cfg)
