"""Fetch only the course splits and check their exact contents."""

import hashlib
import time
from pathlib import Path
from urllib.request import urlopen

REV = "1347d27bbeef34551cee8e9ac4983541487af2f4"
URL = f"https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{REV}/homeworks/hw04_dpo_grpo/data/"
DIGESTS = {
    "train": "580526f3e24eb925a5eeae0211ce9df3a201b21cb924e1f3195b24030736849d",
    "dev": "6e81b459044e220ed198f35a109005287dcd5d8f1b9f67e339e012f072fcabe2",
    "test_inputs": "4a21b4eb450162769fca6a3ca9d366a3139f14f082785a5410be3b59f680fc08",
}


def prepare():
    Path("data").mkdir(exist_ok=True)
    for name, digest in DIGESTS.items():
        dest = Path(f"data/{name}.jsonl")
        if not dest.exists():
            for attempt in range(3):
                try:
                    with urlopen(URL + dest.name, timeout=60) as f:
                        data = f.read()
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise ValueError(f"Bad download: {name}")
                    dest.write_bytes(data)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"{dest} отличается от файла курса. Переместите его и повторите загрузку."
            )
        print(dest, "OK")


if __name__ == "__main__":
    prepare()
