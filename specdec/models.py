"""Loading draft/target pairs and turning chat prompts into token ids."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase


def load_model(name: str, dtype: torch.dtype = torch.float32):
    return AutoModelForCausalLM.from_pretrained(name, dtype=dtype).eval()


def load_tokenizer(name: str) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(name)


def check_same_vocab(a: PreTrainedTokenizerBase, b: PreTrainedTokenizerBase) -> None:
    """Draft and target must give token ids the same meaning, or verification is meaningless."""
    if a.get_vocab() != b.get_vocab():
        raise ValueError("draft and target tokenizers have different vocabularies")


def chat_prompt_ids(tokenizer: PreTrainedTokenizerBase, text: str, **template_kwargs) -> torch.Tensor:
    """One user turn, formatted with the model's chat template, as a 1-D LongTensor.

    Extra keyword arguments go to the template, e.g. enable_thinking=False for Nanbeige.
    """
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False, **template_kwargs
    )
    assert isinstance(prompt, str)
    return tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids[0]
