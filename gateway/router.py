"""The routing decision: try the small model, escalate when its answer looks shaky.

`route` yields text as it becomes safe to show and fills in an `Outcome`. Streaming
and non-streaming requests use the same path, so they cannot behave differently.
"""

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from gateway.confidence import SIGNALS, min_prob, should_escalate
from gateway.providers import Completion, Provider, ProviderError, add_chunk


@dataclass
class Outcome:
    route: str = "failed"  # small | escalated | small_failed | large_failed | failed
    model: str | None = None
    confidence: float | None = None
    min_prob: float | None = None
    small: Completion = field(default_factory=Completion)
    large: Completion = field(default_factory=Completion)
    text: str = ""
    finish_reason: str = "stop"
    error: str | None = None  # why a model was not used, if one failed
    provider_s: float = 0.0  # time spent waiting on providers

    @property
    def escalated(self) -> bool:
        return self.route in ("escalated", "large_failed")


class Router:
    def __init__(self, small: Provider, large: Provider, threshold: float, signal="mean", hold=0):
        self.small, self.large = small, large
        self.threshold, self.score, self.hold = threshold, SIGNALS[signal], hold

    def worst_case_cost(self, messages: list[dict], max_tokens: int) -> float:
        """Upper bound for one request. A token is at least one byte, so the byte count
        bounds the prompt tokens (plus room for the chat template). Retries are counted
        because a failed attempt may still be billed."""
        prompt = sum(len(m["content"].encode()) + 16 for m in messages) + 64
        return sum(
            p.config.cost(prompt, max_tokens) * (p.retries + 1) for p in (self.small, self.large)
        )

    def cost(self, o: Outcome) -> float:
        return self.small.config.cost(
            o.small.prompt_tokens, o.small.completion_tokens
        ) + self.large.config.cost(o.large.prompt_tokens, o.large.completion_tokens)

    def baseline_cost(self, o: Outcome) -> float:
        """What the large model alone would have cost. When it was not called this is an
        estimate that assumes it would have used as many tokens as the small model did."""
        used = o.large if o.large.prompt_tokens else o.small
        return self.large.config.cost(used.prompt_tokens, used.completion_tokens)

    async def route(
        self, messages: list[dict], max_tokens: int, temperature: float, o: Outcome
    ) -> AsyncIterator[str]:
        args = (messages, max_tokens, temperature)
        small_ok = True
        shown = False  # True once small-model text has reached the user
        held = ""
        small_skipped = self.small.breaker.is_open()
        try:
            async for chunk in _timed(self.small.stream(*args), o):
                add_chunk(o.small, chunk)
                held += chunk.text
                if not shown and self.hold and len(o.small.logprobs) >= self.hold:
                    self._score(o)
                    if should_escalate(o.confidence, self.threshold):
                        break  # stop paying for an answer we will not use
                    shown = True
                    o.route, o.model = "small", self.small.config.model
                if shown and held:
                    o.text += held
                    yield held
                    held = ""
        except ProviderError as err:
            o.error = str(err)
            if shown:
                o.route = "failed"
                raise  # the user has already read part of this answer
            small_ok = False
        finally:
            _fill_usage(o.small, messages)
        if shown:
            o.finish_reason = o.small.finish_reason
            return
        if small_ok:
            self._score(o)
            if o.small.text and not should_escalate(o.confidence, self.threshold):
                o.route, o.model = "small", self.small.config.model
                o.text, o.finish_reason = o.small.text, o.small.finish_reason
                yield o.text
                return

        o.route, o.model = "escalated" if small_ok else "small_failed", self.large.config.model
        try:
            async for chunk in _timed(self.large.stream(*args, force=not small_ok), o):
                add_chunk(o.large, chunk)
                o.model = o.large.model or o.model
                if chunk.text:
                    o.text += chunk.text
                    yield chunk.text
            if not o.text:
                raise ProviderError(
                    f"{self.large.config.model}: no text, finish reason {o.large.finish_reason}"
                )
            o.finish_reason = o.large.finish_reason
        except ProviderError as err:
            o.error = str(err)
            # A finished small answer beats an error, unless large text was already shown.
            if small_skipped and not o.text:
                # The breaker skipped the small model, but it may be back: try it for real.
                async for chunk in _timed(self.small.stream(*args, force=True), o):
                    add_chunk(o.small, chunk)
                small_ok = True
                o.confidence, o.min_prob = self.score(o.small.logprobs), min_prob(o.small.logprobs)
            complete = o.small.text and small_ok and (small_skipped or not self._cut_short(o))
            if o.text or not complete:
                o.route = "failed"
                raise
            o.route, o.model = "large_failed", self.small.config.model
            o.text, o.finish_reason = o.small.text, o.small.finish_reason
            yield o.text
        finally:
            _fill_usage(o.small, messages)
            _fill_usage(o.large, messages)

    def _score(self, o: Outcome) -> None:
        logprobs = o.small.logprobs[: self.hold] if self.hold else o.small.logprobs
        o.confidence, o.min_prob = self.score(logprobs), min_prob(logprobs)

    def _cut_short(self, o: Outcome) -> bool:
        """True if we stopped the small model early, so its text is only a fragment."""
        return bool(self.hold) and len(o.small.logprobs) >= self.hold


async def _timed(chunks, o: Outcome):
    """Add up the time spent waiting for a provider, so gateway overhead can be separated."""
    try:
        while True:
            start = time.perf_counter()
            try:
                chunk = await anext(chunks)
            except StopAsyncIteration:
                return
            finally:
                o.provider_s += time.perf_counter() - start
            yield chunk
    finally:
        await chunks.aclose()


def _fill_usage(done: Completion, messages: list[dict]) -> None:
    """Providers report token counts at the end of a stream. If a stream was cut short,
    estimate them, so a partial answer is not logged as free."""
    if done.text and not done.prompt_tokens:
        done.prompt_tokens = sum(len(m["content"]) for m in messages) // 4
        done.completion_tokens = len(done.logprobs) or len(done.text) // 4
