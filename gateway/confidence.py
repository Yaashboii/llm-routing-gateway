"""Turn token log-probabilities into one confidence number between 0 and 1.

The router never asks a model how sure it is. It only reads the probability the
model gave to the tokens it actually produced.
"""

import math


def mean_prob(logprobs: list[float]) -> float | None:
    """Geometric mean of the token probabilities (exp of the mean log-probability)."""
    if not logprobs:
        return None
    return math.exp(sum(logprobs) / len(logprobs))


def min_prob(logprobs: list[float]) -> float | None:
    """Probability of the single least likely token."""
    if not logprobs:
        return None
    return math.exp(min(logprobs))


SIGNALS = {"mean": mean_prob, "min": min_prob}


def should_escalate(confidence: float | None, threshold: float) -> bool:
    """Missing confidence means we know nothing, so take the safe path and escalate."""
    return confidence is None or confidence < threshold
