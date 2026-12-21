import hashlib
import json
import random
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
LIMIT = 256
SYSTEM = (
    "Solve the math problem in a few short steps. Show the calculations. "
    "Keep the solution under 120 words. End with a separate line in the exact "
    "format #### <number>, using only the final numeric answer after ####. "
    "Do not include units or commentary on that line."
)


def prompt(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with open(path, encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    if not data or len({r["id"] for r in data}) != len(data):
        raise ValueError(f"Empty or duplicate ids in {path}")
    return data


def write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save(path, data):
    write(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def jsonl(path, data):
    write(
        path,
        "".join(
            json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in data
        ),
    )


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def config(smoke=False):
    cfg = read("configs/experiments.json")
    if smoke:
        cfg.update(questions=16, dpo_betas={"dpo": 0.1})
    n, g, b = cfg["questions"], cfg["group"], cfg["grpo_batch"]
    if not (1 <= n <= 1000 and g in (2, 4) and b > 0 and b % g == 0 and n * g % b == 0):
        raise ValueError("Check question count, group size and GRPO batch divisibility")
    cfg.update(smoke=smoke, budget=n * g, steps=1 if smoke else n * g // b)
    return cfg


def train_rows(cfg):
    return random.Random(cfg["seed"]).sample(rows("data/train.jsonl"), cfg["questions"])


def bind(folder, cfg):
    """Do not combine runs with different code or parameters."""
    folder = Path(folder)
    files = sorted(
        [
            *Path("src").glob("*.py"),
            *map(
                Path,
                [
                    "predict.py",
                    "collect_pairs.py",
                    "train.py",
                    "score.py",
                    "requirements.txt",
                    "prepare_data.py",
                ],
            ),
        ]
    )
    signature = {"config": cfg, "code": digest([p.read_text() for p in files])}
    path = folder / "settings.json"
    if path.exists() and read(path) != signature:
        raise ValueError("Изменились параметры или код. Выберите новый RUN_FOLDER.")
    save(path, signature)
