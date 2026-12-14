"""KV-cache helpers.

transformers 5.x changed `DynamicCache.crop`: a negative argument removes that many tokens from
the end, and a positive one (the old meaning, "keep the first n") is deprecated. `keep_first`
hides the difference.
"""

from __future__ import annotations

from transformers import DynamicCache


def keep_first(cache: DynamicCache, n: int) -> None:
    """Drop every cached token after the first n. Does nothing if the cache holds n or fewer."""
    extra = cache.get_seq_length() - n
    if extra > 0:
        cache.crop(-extra)
