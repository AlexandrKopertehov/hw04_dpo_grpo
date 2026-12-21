from score import extract_answer
from src.common import LIMIT, prompt


def generate(model, tok, batch, sampling=None):
    import torch
    from transformers import GenerationConfig

    inp = tok(
        [prompt(tok, r["question"]) for r in batch],
        padding=True,
        add_special_tokens=False,
        return_token_type_ids=False,
        return_tensors="pt",
    ).to(model.device)
    kwargs = {}
    if sampling:
        kwargs.update(
            temperature=sampling["temperature"],
            top_p=sampling["top_p"],
            top_k=0,
            num_return_sequences=sampling["group"],
        )
    mode = GenerationConfig(
        do_sample=bool(sampling),
        num_beams=1,
        max_new_tokens=LIMIT,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        disable_compile=True,
        **kwargs,
    )
    with torch.inference_mode():
        out = model.generate(**inp, generation_config=mode)
    tokens = out[:, inp.input_ids.shape[1] :].tolist()
    results = []
    for ids in tokens:
        if tok.eos_token_id in ids:
            ids = ids[: ids.index(tok.eos_token_id)]
        text = tok.decode(ids, skip_special_tokens=True)
        results.append(
            {"text": text, "answer": extract_answer(text), "tokens": len(ids)}
        )
    return results
