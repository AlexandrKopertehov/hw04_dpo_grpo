import os
import subprocess
import threading
import time

from src.common import MODEL, REVISION

SOURCE = os.environ.get("HW04_MODEL_DIR") or MODEL
_mps_peak = 0


def device_label():
    import torch

    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    chip = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    return f"{chip} (MPS)"


def peak_gib():
    import torch

    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 2**30
    return max(_mps_peak, torch.mps.driver_allocated_memory()) / 2**30


def sample_metal():
    """Sample Metal driver allocations, including its cache, every 0.5 seconds."""
    import torch

    global _mps_peak
    while True:
        _mps_peak = max(_mps_peak, torch.mps.driver_allocated_memory())
        time.sleep(0.5)


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(SOURCE, revision=REVISION, padding_side="left")


def load_model(adapter="none", training=False):
    import torch
    from transformers import AutoModelForCausalLM

    cuda = torch.cuda.is_available()
    if not cuda and not torch.backends.mps.is_available():
        raise RuntimeError("Нужна среда с CUDA или Apple Metal.")
    if not cuda:
        threading.Thread(target=sample_metal, daemon=True).start()
    model = AutoModelForCausalLM.from_pretrained(
        SOURCE,
        revision=REVISION,
        dtype=torch.float32 if training else torch.float16,
        device_map={"": 0} if cuda else None,
    )
    if not cuda:
        model = model.to("mps")
    if SOURCE != MODEL:
        # Keep adapter metadata portable when loading a local snapshot.
        model.name_or_path = MODEL
        model.config.name_or_path = MODEL
    if training:
        return model
    if adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter))
    return model.eval()


def lora(cfg):
    from peft import LoraConfig

    return LoraConfig(
        task_type="CAUSAL_LM",
        r=cfg["rank"],
        lora_alpha=cfg["alpha"],
        target_modules="all-linear",
        lora_dropout=0.0,
        bias="none",
    )
