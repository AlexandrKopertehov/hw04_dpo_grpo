"""One greedy inference path for base, DPO and GRPO."""

import argparse
import hashlib
import time
from pathlib import Path

from src.common import LIMIT, MODEL, REVISION, SYSTEM, digest, jsonl, read, rows, save
from src.generation import generate
from src.model import device_label, load_model, peak_gib, tokenizer


def record_device(state, model):
    if getattr(model.device, "type", None) in ("cuda", "mps"):
        if "device" not in state:
            state["device"] = device_label()
        state["peak_gib"] = max(state.get("peak_gib", 0), peak_gib())


def infer(inputs, output, adapter="none", batch_size=16, state_path=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    data = rows(inputs)
    state = {"records": [], "seconds": 0}
    if state_path:
        weights = Path(adapter) / "adapter_model.safetensors"
        metadata = weights.with_name("adapter_config.json")
        key = (
            digest([hashlib.sha256(weights.read_bytes()).hexdigest(), read(metadata)])
            if weights.exists()
            else str(adapter)
        )
        state["signature"] = digest(
            [data, key, batch_size, MODEL, REVISION, SYSTEM, LIMIT]
        )
        if state_path.exists():
            previous = read(state_path)
            if state["signature"] != previous["signature"]:
                raise ValueError(f"Incompatible inference cache: {state_path}")
            state = previous
    records = state["records"]
    if len(records) < len(data):
        tok = tokenizer()
        model = load_model(adapter)
        for start in range(len(records), len(data), batch_size):
            batch = data[start : start + batch_size]
            t = time.perf_counter()
            for row, answer in zip(batch, generate(model, tok, batch), strict=True):
                records.append({"id": row["id"], **answer})
            state["seconds"] += time.perf_counter() - t
            if state_path:
                record_device(state, model)
                save(state_path, state)
            print(
                f"{output.name} {len(records)}/{len(data)} • {60 * len(records) / state['seconds']:.1f} ответов/мин",
                flush=True,
            )
    if [r["id"] for r in data] != [r["id"] for r in records]:
        raise ValueError("Prediction ids do not match input")
    jsonl(output, ({k: r[k] for k in ("id", "text", "answer")} for r in records))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--state", type=Path, help="Optional resume file with token counts")
    a = p.parse_args()
    infer(a.input, a.output, a.adapter, a.batch_size, a.state)
