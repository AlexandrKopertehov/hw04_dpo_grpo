"""Recompute all metrics from raw dev answers using the original scorer."""

import csv
import io
from statistics import mean

from checkpoints import COMPACT, SHORT, check_names, variants
from scales import TARGET
from scales import names as scaled_names
from score import ANSWER_RE, compare, score
from src.common import LIMIT, jsonl, read, rows, save, write
from validate_submission import check

FIELDS = [
    "name",
    "method",
    "generations",
    "train_minutes",
    "dev_accuracy",
    "mean_answer_tokens",
]


def plot(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curve = read(root / "grpo/curve.json")
    steps = [r["step"] for r in curve]
    reward = [r["reward"] for r in curve]
    smooth = [mean(reward[max(0, i - 19) : i + 1]) for i in range(len(curve))]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.plot(steps, reward, color="#9bc5cc", marker=".", lw=1, label="Среднее за шаг")
    ax.plot(
        steps, smooth, color="#064e58", lw=2.3, label="Скользящее среднее за 20 шагов"
    )
    ax.set(
        title="GRPO · доля верных решений при обучении",
        xlabel="Шаг оптимизации",
        ylabel="Награда",
        ylim=(-0.03, 1.03),
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(loc="best")
    fig.savefig(root / "reward_curve.png", dpi=170)
    plt.close(fig)


def table(path, items, fields):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(items)
    write(path, out.getvalue())


def evaluate(root, name, refs, base):
    folder = root / name
    pred = rows(folder / "dev.jsonl")
    check(refs, pred)
    result = score(pred, refs)
    state = read(folder / "dev_state.json")
    tokens = {r["id"]: r["tokens"] for r in state["records"]}
    if pred != [{k: r[k] for k in ("id", "text", "answer")} for r in state["records"]]:
        raise ValueError(f"{name}: dev.jsonl does not match generation state")
    by_id = {r["id"]: r for r in refs}
    errors, suspects = [], []
    for p in pred:
        key = p["id"]
        ref = by_id[key]
        match = ANSWER_RE.search(p["text"])
        record = {
            "id": key,
            "question": ref["question"],
            "reference": ref["answer"],
            "solution": ref["solution"],
            "text": p["text"],
            "answer": p["answer"],
            "tokens": tokens[key],
            "correct": result["correct"][key],
        }
        if not record["correct"]:
            reason = (
                "wrong_number"
                if match
                else ("limit" if tokens[key] >= LIMIT else "format")
            )
            errors.append(record | {"reason": reason})
        if match and (
            len(p["text"][: match.start()].strip()) < 12 or p["text"].count("####") > 1
        ):
            suspects.append(record)
    jsonl(folder / "errors.jsonl", errors)
    jsonl(folder / "inspect.jsonl", suspects)
    stats = read(folder / "training.json") if name != "base" else {}
    method = (
        "BASE" if name == "base" else ("GRPO" if name.startswith("grpo") else "DPO")
    )
    fmt = result["answer_share"]
    metrics = {
        "name": name,
        "method": method,
        "generations": stats.get("generations", 0),
        "train_minutes": round(stats.get("seconds", 0) / 60, 3),
        "dev_accuracy": result["accuracy"],
        "mean_answer_tokens": round(mean(tokens.values()), 2),
        "format_share": fmt,
        "accuracy_if_formatted": result["accuracy"] / fmt if fmt else 0,
        "at_limit": sum(v == LIMIT for v in tokens.values()),
        "inspect": len(suspects),
        "inspect_correct": sum(r["correct"] for r in suspects),
        "peak_gib": round(stats["peak_gib"], 3) if stats else None,
        "dev_peak_gib": round(state["peak_gib"], 3) if "peak_gib" in state else None,
        "device": stats.get("device", state.get("device")),
        "dev_minutes": round(state["seconds"] / 60, 3),
        "beta": stats.get("beta"),
        "steps": stats.get("steps", 0),
        "collection_minutes": round(read(root / "pairs_stats.json")["minutes"], 3)
        if method == "DPO"
        else 0,
        "delta": None,
        "p_value": None,
        "only_new": None,
        "only_base": None,
    }
    if base and name != "base":
        metrics.update(compare(result, base))
    save(folder / "metrics.json", metrics)
    return metrics, result


def summary(root, cfg):
    items = []
    base = None
    refs = rows(root / "dev_inputs.jsonl")
    for name in [
        "base",
        *cfg["dpo_betas"],
        *variants(cfg),
        "grpo",
        *scaled_names(),
        COMPACT,
        SHORT,
    ]:
        if (root / name / "dev.jsonl").exists():
            metrics, result = evaluate(root, name, refs, base)
            if name == "base":
                base = result
            items.append(metrics)
    if items:
        table(root / "experiments.csv", items, FIELDS)
        table(root / "details.csv", items, list(items[0]))
        print((root / "details.csv").read_text())
    if (root / "grpo/curve.json").exists():
        plot(root)
    return items


def choose(items, cfg, method="DPO"):
    if cfg["smoke"]:
        raise ValueError("Smoke results cannot be submitted")
    if not check_names([r["name"] for r in items], cfg):
        raise ValueError("Complete all experiments before final")
    if any(r["generations"] != cfg["budget"] for r in items if r["name"] != "base"):
        raise ValueError("Generation budgets differ")
    candidates = [r for r in items if r["method"] == method]
    # Do not reward a collapse in accuracy solely for a better completion rate.
    baseline = next(r["dev_accuracy"] for r in items if r["name"] == "base")
    viable = [
        r
        for r in candidates
        if r["format_share"] >= 0.95 and r["dev_accuracy"] >= baseline
    ]
    candidates = viable or candidates
    # Prefer reliable formatting, then maximize dev accuracy.
    return max(
        candidates,
        key=lambda r: (
            min(r["format_share"], TARGET),
            r["dev_accuracy"],
            r["format_share"],
        ),
    )["name"]


def selection(items, cfg):
    return {method.lower(): choose(items, cfg, method) for method in ("DPO", "GRPO")}
