"""Client for any OpenAI-compatible chat API (OpenRouter, llama.cpp, ...)."""

import asyncio
import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx

RETRYABLE = {408, 429, 500, 502, 503, 504}


class ProviderError(Exception):
    """The provider could not give a usable answer."""


@dataclass
class Completion:
    text: str = ""
    logprobs: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    model: str = ""  # the model that really answered, if the provider used a backup


@dataclass
class Chunk:
    """One streamed piece. The last chunk of a stream carries the token counts."""

    text: str = ""
    logprobs: list[float] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    model: str = ""


@dataclass(frozen=True)
class ModelConfig:
    model: str
    base_url: str
    api_key: str = ""
    price_in: float = 0.0  # USD per million tokens
    price_out: float = 0.0
    logprobs: bool = False
    extra_body: dict = field(default_factory=dict)

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1e6


class Breaker:
    """After `limit` failures in a row, skip the provider for `cooldown` seconds.

    Without this, every request during an outage waits for a timeout before failing over.
    """

    def __init__(self, limit: int = 3, cooldown: float = 30.0):
        self.limit, self.cooldown = limit, cooldown
        self.failures = 0
        self.open_until = 0.0

    def is_open(self) -> bool:
        return time.monotonic() < self.open_until

    def record(self, ok: bool) -> None:
        if ok:
            self.failures, self.open_until = 0, 0.0
            return
        self.failures += 1
        if self.failures >= self.limit:
            self.open_until = time.monotonic() + self.cooldown


class Provider:
    def __init__(
        self,
        config: ModelConfig,
        client: httpx.AsyncClient,
        timeout: float = 60.0,
        idle: float = 15.0,
        retries: int = 1,
        backoff: float = 0.3,
        breaker: Breaker | None = None,
    ):
        self.config = config
        self.client = client
        self.timeout = httpx.Timeout(timeout, connect=5.0)
        self.total, self.idle = timeout, idle
        self.retries = retries
        self.backoff = backoff
        self.breaker = breaker or Breaker()

    async def stream(self, messages: list[dict], max_tokens: int, temperature: float, force=False):
        """Yield chunks. Retries only until the first chunk arrives: after that a
        retry could repeat text the caller has already used. `force` ignores the breaker,
        for when there is nothing else left to try."""
        if self.breaker.is_open() and not force:
            raise ProviderError(f"{self.config.model}: skipped, recent failures")
        for attempt in range(self.retries + 1):
            started = False
            try:
                attempt_chunks = self._attempt(messages, max_tokens, temperature)
                async for chunk in self._with_deadline(attempt_chunks):
                    started = True
                    yield chunk
                self.breaker.record(True)
                return
            except (httpx.HTTPError, ProviderError, ValueError, KeyError) as err:
                retryable = not isinstance(err, _Permanent)
                if started or not retryable or attempt == self.retries:
                    self.breaker.record(False)
                    # Our own messages are safe to show. Library errors may contain URLs.
                    why = str(err) if isinstance(err, ProviderError) else type(err).__name__
                    raise ProviderError(f"{self.config.model}: {why}") from err
                await asyncio.sleep(self.backoff * 2**attempt)

    async def complete(
        self, messages: list[dict], max_tokens: int, temperature: float, force=False
    ):
        return await collect(self.stream(messages, max_tokens, temperature, force))

    async def _with_deadline(self, chunks):
        """Limit the wait for each chunk and for the whole answer.

        httpx's read timeout is not enough: providers send keep-alive lines while a request
        is queued, and each one resets it, so a stuck request could wait forever. A timeout
        is not retried, because the user has already waited and another model may be free."""
        end = time.monotonic() + self.total
        try:
            while True:
                wait = min(self.idle, end - time.monotonic())
                try:
                    chunk = await asyncio.wait_for(anext(chunks), max(wait, 0.001))
                except StopAsyncIteration:
                    return
                except TimeoutError:
                    raise _Permanent("timed out") from None
                yield chunk
        finally:
            await chunks.aclose()

    async def _attempt(self, messages, max_tokens, temperature) -> AsyncIterator[Chunk]:
        cfg = self.config
        body = {
            "model": cfg.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
            **cfg.extra_body,
        }
        if cfg.logprobs:
            body["logprobs"] = True
        headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
        url = cfg.base_url.rstrip("/") + "/chat/completions"
        finished = False
        async with self.client.stream(
            "POST", url, json=body, headers=headers, timeout=self.timeout
        ) as resp:
            if resp.status_code != 200:
                kind = ProviderError if resp.status_code in RETRYABLE else _Permanent
                raise kind(f"HTTP {resp.status_code}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = parse_chunk(json.loads(data))
                finished = finished or chunk.finish_reason is not None
                yield chunk
        if not finished:
            raise ProviderError("stream ended early")


class _Permanent(ProviderError):
    """An error that a retry will not fix, such as a bad key."""


def parse_chunk(data: dict) -> Chunk:
    if data.get("error"):
        raise ProviderError("provider sent an error inside the stream")
    usage = data.get("usage") or {}
    chunk = Chunk(
        prompt_tokens=usage.get("prompt_tokens") or 0,
        completion_tokens=usage.get("completion_tokens") or 0,
        model=data.get("model") or "",
    )
    for choice in data.get("choices") or []:
        text = (choice.get("delta") or {}).get("content") or ""
        chunk.text += text
        chunk.finish_reason = choice.get("finish_reason") or chunk.finish_reason
        tokens = (choice.get("logprobs") or {}).get("content") or []
        # Reasoning models also stream hidden thinking. Only words the user sees count.
        chunk.logprobs += [t["logprob"] for t in tokens] if text else []
    return chunk


def add_chunk(done: Completion, chunk: Chunk) -> None:
    done.text += chunk.text
    done.logprobs += chunk.logprobs
    done.prompt_tokens = chunk.prompt_tokens or done.prompt_tokens
    done.completion_tokens = chunk.completion_tokens or done.completion_tokens
    done.finish_reason = chunk.finish_reason or done.finish_reason
    done.model = chunk.model or done.model


async def collect(chunks: AsyncIterator[Chunk]) -> Completion:
    done = Completion()
    async for chunk in chunks:
        add_chunk(done, chunk)
    return done
