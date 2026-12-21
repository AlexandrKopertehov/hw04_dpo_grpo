"""Train a fresh LoRA adapter with TRL. One process and one GPU per run."""

import argparse
import math
import time
from pathlib import Path

from score import extract_answer, is_correct
from src.common import LIMIT, bind, config, digest, prompt, read, rows, save, train_rows
from src.model import device_label, load_model, lora, peak_gib, tokenizer


def accuracy_reward(
    completions, answer, log_metric=None, source_index=None, group_size=None, **kwargs
):
    if source_index is not None:
        group = group_size[0]
        if len(source_index) != len(completions) or len(completions) % group:
            raise ValueError("Incomplete GRPO groups")
        for i in range(0, len(source_index), group):
            if len(set(source_index[i : i + group])) != 1:
                raise ValueError("GRPO group mixes questions")
            log_metric(f"source_{i // group}", float(source_index[i]))
    if log_metric is not None:
        log_metric(
            "formatted",
            sum(extract_answer(x) is not None for x in completions) / len(completions),
        )
        log_metric("sample_count", float(len(completions)))
    return [float(is_correct(x, y)) for x, y in zip(completions, answer, strict=True)]


def make_trainer(name, cfg, root, model, tok, cpu=False):
    import pyarrow as pa
    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

    def dataset(records):
        # Fingerprint source strings directly, independent of Arrow serialization.
        return Dataset(pa.Table.from_pylist(records), fingerprint=digest(records)[:32])

    common = {
        "output_dir": str(root / name / "checkpoints"),
        "seed": cfg["seed"],
        "data_seed": cfg["seed"],
        "report_to": "none",
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": 25,
        "save_total_limit": 2,
        "fp16": not cpu and torch.cuda.is_available(),
        "bf16": False,
        "use_cpu": cpu,
        "activation_checkpointing": True,
        "activation_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "adamw_torch",
        "lr_scheduler_type": "constant",
        "num_train_epochs": 1,
        "dataloader_pin_memory": not cpu and torch.cuda.is_available(),
        "disable_tqdm": True,
    }
    shared = {"model": model, "processing_class": tok, "peft_config": lora(cfg)}
    if name == "grpo":
        data = [
            {
                "prompt": prompt(tok, r["question"]),
                "answer": str(r["answer"]),
                "source_index": i,
                "group_size": cfg["group"],
            }
            for i, r in enumerate(train_rows(cfg))
        ]
        batch = cfg["grpo_batch"]
        args = GRPOConfig(
            **common,
            learning_rate=cfg["grpo_lr"],
            beta=cfg["grpo_beta"],
            loss_type="grpo",
            num_generations=cfg["group"],
            max_completion_length=LIMIT,
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            top_k=0,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=batch // 2,
            generation_batch_size=batch,
            max_steps=cfg["steps"],
            num_iterations=1,
            generation_kwargs={"use_cache": True},
            remove_unused_columns=False,
        )
        return GRPOTrainer(
            **shared,
            args=args,
            train_dataset=dataset(data),
            reward_funcs=accuracy_reward,
        )
    data = [
        {
            "prompt": prompt(tok, r["question"]),
            "chosen": r["chosen"],
            "rejected": r["rejected"],
        }
        for r in rows(root / "pairs.jsonl")
    ]
    args = DPOConfig(
        **common,
        learning_rate=cfg["dpo_lr"],
        beta=cfg["dpo_betas"][name],
        max_length=None,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_steps=1 if cfg["smoke"] else -1,
    )
    return DPOTrainer(**shared, args=args, train_dataset=dataset(data))


def verify_groups(curve, cfg):
    per_step = cfg["grpo_batch"] // cfg["group"]
    indices = [int(row[f"source_{i}"]) for row in curve for i in range(per_step)]
    if not cfg["smoke"] and sorted(indices) != list(range(cfg["questions"])):
        raise ValueError("GRPO repeated or skipped train questions")
    sample = train_rows(cfg)
    return [sample[i]["id"] for i in indices]


def latest(path):
    valid = [p for p in path.glob("checkpoint-*") if (p / "complete.json").is_file()]
    return max(valid, key=lambda p: int(p.name.split("-")[-1]), default=None)


def fit(name, cfg, root, trainer, cpu=False):
    from transformers import TrainerCallback

    out = root / name
    previous = latest(out / "checkpoints")
    before = (
        read(previous / "complete.json") if previous else {"seconds": 0, "peak_gib": 0}
    )
    start = time.perf_counter()

    def usage():
        peak = 0 if cpu else peak_gib()
        return {
            "seconds": before["seconds"] + time.perf_counter() - start,
            "peak_gib": max(before["peak_gib"], peak),
        }

    class MarkComplete(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            save(
                Path(args.output_dir)
                / f"checkpoint-{state.global_step}"
                / "complete.json",
                usage(),
            )

    trainer.add_callback(MarkComplete())
    trainable = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n in trainable):
        raise RuntimeError("Only LoRA parameters may be trained")
    trainer.train(resume_from_checkpoint=str(previous) if previous else None)
    # Mixed-precision loss scaling can produce a non-finite diagnostic (grad_norm).
    # Preserve missing diagnostics as JSON null, never substitute a zero reward.
    history = [
        {
            k: None if isinstance(v, float) and not math.isfinite(v) else v
            for k, v in row.items()
        }
        for row in trainer.state.log_history
    ]
    if name == "grpo":
        curve = [x for x in history if "reward" in x]
        if any(
            row["reward"] is None or row["sample_count"] != cfg["grpo_batch"]
            for row in curve
        ):
            raise RuntimeError("Invalid reward or incomplete GRPO generation batch")
        generations = sum(int(row["sample_count"]) for row in curve)
        if (
            generations != cfg["steps"] * cfg["grpo_batch"]
            or len(curve) != cfg["steps"]
        ):
            raise RuntimeError(
                f"GRPO: {generations} generations over {len(curve)} steps, check logs"
            )
        save(out / "train_ids.json", verify_groups(curve, cfg))
        save(out / "curve.json", curve)
        beta, lr = cfg["grpo_beta"], cfg["grpo_lr"]
    else:
        generations = read(root / "pairs_stats.json")["generations"]
        beta, lr = cfg["dpo_betas"][name], cfg["dpo_lr"]
    trainer.model.save_pretrained(
        out / "adapter", safe_serialization=True, save_embedding_layers=False
    )
    save(out / "history.json", history)
    stats = usage()
    stats.update(
        generations=generations,
        steps=trainer.state.global_step,
        beta=beta,
        lr=lr,
        device="cpu" if cpu else device_label(),
    )
    save(out / "training.json", stats)
    print(name, stats)


def main():
    from transformers import set_seed

    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    cfg = config(a.smoke)
    bind(a.runs, cfg)
    if a.name not in [*cfg["dpo_betas"], "grpo"]:
        p.error("Unknown run")
    if (a.runs / a.name / "training.json").exists():
        print(a.name, "уже обучен")
        return
    set_seed(cfg["seed"])
    trainer = make_trainer(a.name, cfg, a.runs, load_model(training=True), tokenizer())
    fit(a.name, cfg, a.runs, trainer)


if __name__ == "__main__":
    main()
