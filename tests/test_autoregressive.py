"""Sanity checks for the baseline decoder that every speedup is measured against."""

import torch

from specdec.autoregressive import autoregressive_generate


def test_cached_decoding_matches_recomputing_from_scratch(models):
    target, prompt = models["target"], torch.tensor([1, 5, 9])
    seq = prompt.tolist()
    with torch.inference_mode():
        for _ in range(20):
            seq.append(int(target(torch.tensor([seq])).logits[0, -1].argmax()))
    assert autoregressive_generate(target, prompt, max_new_tokens=20).tokens == seq[3:]


def test_seeded_sampling_is_reproducible(models):
    def run() -> list[int]:
        g = torch.Generator().manual_seed(7)
        return autoregressive_generate(
            models["target"], torch.tensor([3]), max_new_tokens=15, temperature=1.0, generator=g
        ).tokens

    assert run() == run()


def test_stops_after_eos(models):
    target, prompt = models["target"], torch.tensor([1, 5, 9])
    full = autoregressive_generate(target, prompt, max_new_tokens=20).tokens
    eos = full[5]
    got = autoregressive_generate(target, prompt, max_new_tokens=20, eos_token_id=eos).tokens
    assert got == full[: full.index(eos) + 1]
