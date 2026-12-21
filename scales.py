"""Optional dev-only check of weaker LoRA updates after a full training run."""

from src.common import MODEL, read, rows, save
from validate_submission import check

# For standard LoRA the update is alpha/r * B @ A. Keep A, B and r fixed.
ALPHAS = (16, 8)
TARGET = 0.97
PARENTS = ("dpo05", "grpo")


def names():
    return [f"{parent}_a{alpha}" for parent in PARENTS for alpha in ALPHAS]


def stage_scale(root, dest, cfg, parent, alpha):
    if cfg["smoke"] or parent not in PARENTS or alpha not in ALPHAS:
        raise ValueError("Unsupported dev experiment")
    source = root / parent
    meta = read(source / "adapter/adapter_config.json")
    stats = read(source / "training.json")
    if (
        meta["base_model_name_or_path"] != MODEL
        or meta["peft_type"] != "LORA"
        or meta["lora_alpha"] != cfg["alpha"]
        or meta["r"] != cfg["rank"]
        or meta.get("alpha_pattern")
        or meta.get("use_dora")
        or meta.get("use_rslora")
        or stats["generations"] != cfg["budget"]
        or (parent == "grpo" and stats["steps"] != cfg["steps"])
    ):
        raise ValueError("Unexpected LoRA settings or budget")
    variant = f"{parent}_a{alpha}"
    folder = dest / variant
    config_path = folder / "adapter/adapter_config.json"
    weights = folder / "adapter/adapter_model.safetensors"
    raw = (source / "adapter/adapter_model.safetensors").read_bytes()
    target = meta | {"lora_alpha": alpha}
    if config_path.exists() and read(config_path) != target:
        raise ValueError("Conflicting LoRA metadata")
    if weights.exists() and weights.read_bytes() != raw:
        raise ValueError("Conflicting LoRA weights")
    save(config_path, target)
    if not weights.exists():
        tmp = weights.with_suffix(".partial")
        tmp.write_bytes(raw)
        tmp.replace(weights)
    save(folder / "training.json", stats | {"parent": parent, "eval_alpha": alpha})
    save(folder / "history.json", read(source / "history.json"))
    return variant


def check_scales(root, dest, cfg, parent, candidates, predict):
    """Stop once an adapter of this method reaches the dev format target."""
    refs = rows("data/dev.jsonl")
    dev = root / "dev_inputs.jsonl"
    if rows(dev) != refs or parent not in PARENTS or not candidates:
        raise ValueError("Expected complete dev data and candidate paths")
    best = max(check(refs, rows(p / "dev.jsonl")) for p in candidates)
    for alpha in ALPHAS:
        if best >= TARGET:
            break
        name = stage_scale(root, dest, cfg, parent, alpha)
        folder = dest / name
        print(f"{parent}, dev format {best:.2%}, checking alpha={alpha}", flush=True)
        predict(
            folder / "adapter", dev, folder / "dev.jsonl", folder / "dev_state.json"
        )
        best = max(best, check(refs, rows(folder / "dev.jsonl")))
    print(f"{parent}, best dev format {best:.2%}", flush=True)
    return best
