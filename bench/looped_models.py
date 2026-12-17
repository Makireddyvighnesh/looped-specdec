"""The looped models the benchmarks run, behind one loader.

- nanbeige: Nanbeige/Nanbeige4.3-3B, dense, 22 layers x 2 loops, about 8.4 GB in bf16.
- inkling: thinkingmachines/Inkling-2-Mini, MoE, a 12-layer core x 3 passes, about 53 GB in bf16.

Both have a reasoning switch, so every prompt runs in two modes: "thinking" and "non_thinking".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from specdec.sampling import eos_ids

MODELS = ("nanbeige", "inkling")
MODES = ("non_thinking", "thinking")


@dataclass
class Looped:
    name: str
    repo: str
    revision: str
    model: Any
    tokenizer: Any
    lm: Any
    """The LoopSpec adapter: LoopedLM or InklingLM."""
    eos: frozenset[int]

    def template_kwargs(self, mode: str) -> dict:
        """Chat-template arguments for a reasoning mode."""
        thinking = mode == "thinking"
        if self.name == "nanbeige":
            return {"enable_thinking": thinking}
        # Inkling's template states an effort level in a system message: 0.9 by default, 0 turns
        # reasoning off.
        return {} if thinking else {"reasoning_effort": "none"}


def load_looped(name: str, *, dtype: torch.dtype = torch.bfloat16, device: str = "cuda") -> Looped:
    if name == "nanbeige":
        from specdec.looped import NANBEIGE_REPO, NANBEIGE_REVISION, LoopedLM, load_nanbeige

        model, tokenizer = load_nanbeige(dtype=dtype, device=device)
        return Looped(name, NANBEIGE_REPO, NANBEIGE_REVISION, model, tokenizer, LoopedLM(model), eos_ids(model.config.eos_token_id))
    if name == "inkling":
        from specdec.inkling import INKLING_REPO, INKLING_REVISION, InklingLM, load_inkling

        model, tokenizer = load_inkling(dtype=dtype, device=device)
        return Looped(name, INKLING_REPO, INKLING_REVISION, model, tokenizer, InklingLM(model), eos_ids(model.config.eos_token_id))
    raise ValueError(f"unknown model {name!r}, pick one of {MODELS}")
