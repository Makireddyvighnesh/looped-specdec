"""What every decoder returns, and the numbers the benchmark derives from it."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GenerationResult:
    tokens: list[int]
    """Generated token ids, prompt excluded."""
    wall_time_s: float = 0.0
    """The whole call, prefill included."""
    accepted_per_cycle: list[int] = field(default_factory=list)
    """Speculative decoders only: how many drafts each draft-then-verify cycle kept, as decided
    before the output is trimmed to max_new_tokens or eos."""
    draft_time_s: float = 0.0
    """Speculative decoders only: time spent running the drafter."""
    verify_time_s: float = 0.0
    """Speculative decoders only: time spent in target forward passes."""

    @property
    def tokens_per_s(self) -> float:
        return len(self.tokens) / self.wall_time_s if self.wall_time_s > 0 else 0.0

    @property
    def tau(self) -> float:
        """Mean tokens committed per target forward: the kept drafts plus the one token the
        target adds itself. Autoregressive decoding has tau = 1."""
        cycles = self.accepted_per_cycle
        return 1 + sum(cycles) / len(cycles) if cycles else 1.0


def acceptance_by_position(accepted_per_cycle: list[int], gamma: int) -> list[float]:
    """For draft positions j = 1..gamma: of the cycles that kept drafts 1..j-1, the share that
    also kept draft j."""
    rates = []
    for j in range(1, gamma + 1):
        reached = sum(1 for n in accepted_per_cycle if n >= j - 1)
        kept = sum(1 for n in accepted_per_cycle if n >= j)
        rates.append(kept / reached if reached else float("nan"))
    return rates
