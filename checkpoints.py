"""Re-use a saved DPO adapter, with its own training time, for dev selection."""

from pathlib import Path

from compact import NAME as COMPACT
from compact import SHORT
from scales import names as scaled_names
from src.common import read, save

# Additional dev evaluations, excluded from the fixed-duration beta ablation.
EARLY = {"dpo05_step50": ("dpo05", 50)}


def variants(cfg):
    return {} if cfg["smoke"] else EARLY


def check_names(names, cfg):
    required = {"base", "grpo", *cfg["dpo_betas"]}
    return required <= set(names) <= required.union(
        variants(cfg), scaled_names(), {COMPACT, SHORT}
    ) and len(names) == len(set(names))


def stage(root, dest, cfg, variant):
    name, step = variants(cfg)[variant]
    run = Path(root) / name
    checkpoint = run / "checkpoints" / f"checkpoint-{step}"
    info = read(run / "training.json")
    state = read(checkpoint / "trainer_state.json")
    usage = read(checkpoint / "complete.json")
    if (
        state["global_step"] != step
        or state["max_steps"] != info["steps"]
        or info["steps"] <= step
        or info["beta"] != cfg["dpo_betas"][name]
        or info["generations"] != cfg["budget"]
        or read(root / "pairs_stats.json")["generations"] != cfg["budget"]
        or state["log_history"] != read(run / "history.json")[:step]
    ):
        raise ValueError("Inconsistent DPO checkpoint")
    out = Path(dest) / variant
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        target = out / "adapter" / filename
        source = (checkpoint / filename).read_bytes()
        if target.exists() and source != target.read_bytes():
            raise ValueError("Different adapter already staged")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".partial")
            tmp.write_bytes(source)
            tmp.replace(target)
    save(out / "history.json", state["log_history"])
    save(out / "training.json", info | usage | {"steps": step})
