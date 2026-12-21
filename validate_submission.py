"""Structural checks require no test labels and never modify predictions."""

import argparse
import csv
import math
import re
from pathlib import Path

from score import extract_answer, same_number
from src.common import rows, save


def check(data, pred):
    expected = {r["id"] for r in data}
    if expected != {r["id"] for r in pred} or len(expected) != len(pred):
        raise ValueError("Missing, duplicate or unexpected ids")
    valid = 0
    for r in pred:
        if not isinstance(r["text"], str) or r["answer"] != extract_answer(r["text"]):
            raise ValueError(f"{r['id']}: text and answer disagree")
        valid += int(r["answer"] is not None)
    return valid / len(pred)


def replay_rate(original, repeated):
    original = {r["id"]: r["answer"] for r in original}
    return sum(same_number(original[r["id"]], r["answer"]) for r in repeated) / len(
        repeated
    )


def validate(folder, replay=None, strict=True):
    data = rows("data/test_inputs.jsonl")
    stats = {}
    failures = []
    for name in ("base", "dpo", "grpo"):
        pred = rows(folder / f"test_answers_{name}.jsonl")
        share = check(data, pred)
        stats[name] = {"format": share}
        if name != "base":
            if share < 0.95:
                failures.append(f"{name} <95% formatted")
            if replay:
                repeated = rows(replay / f"{name}.jsonl")
                check(rows(replay / "inputs.jsonl"), repeated)
                rate = replay_rate(pred, repeated)
                stats[name]["replay"] = rate
                if rate < 0.90:
                    failures.append(f"{name} <90% replay")
    print(stats)
    if replay:
        save(replay / "audit.json", {"stats": stats, "failures": failures})
    if failures:
        if strict:
            raise ValueError(", ".join(failures))
        print("Пороги не пройдены:", ", ".join(failures))
    return stats


def check_project(folder):
    """Run after publishing the adapters and editing the draft report."""
    from checkpoints import check_names
    from src.common import config

    cfg = config()
    for filename in (
        "README.md",
        "report.md",
        "requirements.txt",
        "collect_pairs.py",
        "train.py",
        "run.py",
        "predict.py",
        "score.py",
        "experiments.csv",
        "reward_curve.png",
    ):
        path = folder / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty file: {filename}")
    report = (folder / "report.md").read_text(encoding="utf-8")
    readme = (folder / "README.md").read_text(encoding="utf-8")
    if len(report.split()) > 1500:
        raise ValueError("report.md exceeds 1500 words")
    if "TODO" in report or "TODO" in readme or "**Черновик.**" in report:
        raise ValueError("Complete report.md and README.md before submitting")
    for method in ("DPO", "GRPO"):
        if not re.search(rf"(?im)^.*{method}.*https?://", readme):
            raise ValueError(f"Missing adapter URL on the {method} line in README")
    with (folder / "experiments.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "name",
            "method",
            "generations",
            "train_minutes",
            "dev_accuracy",
            "mean_answer_tokens",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("experiments.csv has missing columns")
        records = list(reader)
    if not check_names([r["name"] for r in records], cfg):
        raise ValueError("Missing or repeated experiments")
    for row in records:
        name = row["name"]
        method = (
            "BASE" if name == "base" else ("GRPO" if name.startswith("grpo") else "DPO")
        )
        minutes = float(row["train_minutes"])
        if (
            row["method"] != method
            or int(row["generations"]) != (0 if name == "base" else cfg["budget"])
            or not 0 <= float(row["dev_accuracy"]) <= 1
            or not 0 <= float(row["mean_answer_tokens"]) <= 256
            or not math.isfinite(minutes)
            or minutes < 0
        ):
            raise ValueError(f"Check experiments.csv row {name}")
    with (folder / "reward_curve.png").open("rb") as f:
        if f.read(8) != bytes.fromhex("89504e470d0a1a0a"):
            raise ValueError("reward_curve.png is not PNG")
    print(
        "Комплект проверен. Проверьте вручную доступность ссылок, выводы и разбор пяти ошибок."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("."))
    p.add_argument("--replay", type=Path)
    p.add_argument(
        "--project",
        action="store_true",
        help="Also check the edited report, README and experiments",
    )
    a = p.parse_args()
    validate(a.folder, a.replay)
    if a.project:
        check_project(a.folder)
