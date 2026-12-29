"""The HTTP API. `POST /v1/chat/completions` follows the OpenAI format."""

import asyncio
import hashlib
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from gateway.config import Settings, from_env
from gateway.limits import Budget, ExactCache, RateLimiter
from gateway.providers import Provider, ProviderError
from gateway.router import Outcome, Router
from gateway.store import Store

log = logging.getLogger("gateway")
ROOT = Path(__file__).parent.parent


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=50)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=0.0, ge=0, le=2)
    stream: bool = False


def create_app(settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=50)
    client = httpx.AsyncClient(transport=transport, limits=limits)
    small, large = (
        Provider(m, client, settings.timeout_s, settings.idle_timeout_s, settings.retries)
        for m in (settings.small, settings.large)
    )
    router = Router(small, large, settings.threshold, settings.signal, settings.hold_tokens)
    store = Store(settings.db_path)
    limiter = RateLimiter(settings.rate_per_minute)
    budget = Budget(settings.daily_budget_usd, store.spent_today())
    cache = ExactCache(settings.cache_items)
    # Compare hashes, so lookup time says nothing useful about the real keys.
    callers = {_sha(secret): name for secret, name in settings.api_keys.items()}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await client.aclose()

    app = FastAPI(title="LLM Routing Gateway", lifespan=lifespan)

    def caller(request: Request) -> str:
        secret = request.headers.get("authorization", "").removeprefix("Bearer ")
        name = callers.get(_sha(secret))
        if name is None:
            raise HTTPException(401, "Missing or unknown API key")
        return name

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/api/stats")
    async def stats(days: float = 7, _: str = Depends(caller)):
        return {
            **store.stats(time.time() - days * 86400),
            "small_model": settings.small.model,
            "large_model": settings.large.model,
            "threshold": settings.threshold,
            "signal": settings.signal,
            "budget_usd": settings.daily_budget_usd,
            "spent_today_usd": budget.spent,
            "prices_note": settings.prices_note,
        }

    @app.get("/api/requests")
    async def recent(limit: int = 25, _: str = Depends(caller)):
        return store.recent(max(1, min(limit, 100)))

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, name: str = Depends(caller)):
        started = time.perf_counter()
        messages = [m.model_dump() for m in body.messages]
        if sum(len(m["content"]) for m in messages) > settings.max_prompt_chars:
            raise HTTPException(413, f"Prompt is over {settings.max_prompt_chars} characters")
        if not limiter.allow(name):
            raise HTTPException(429, "Rate limit reached, try again in a minute")
        max_tokens = min(body.max_tokens or settings.max_tokens, settings.max_tokens)

        request_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        key = cache.key(name, messages, max_tokens, body.temperature)
        # Above temperature 0 the caller wants variety, so do not replay an old answer.
        cached: Outcome | None = cache.get(key) if body.temperature == 0 else None
        worst = 0.0 if cached else router.worst_case_cost(messages, max_tokens)
        if not cached and not budget.reserve(worst):
            raise HTTPException(429, "The daily spending cap is reached")
        outcome = cached or Outcome()
        first_token_ms: float | None = None

        async def pieces():
            """Yield answer text, and always settle the budget and log the request,
            even if the caller disconnects halfway."""
            nonlocal first_token_ms
            status = 499  # stays 499 only if the caller goes away
            try:
                if cached:
                    first_token_ms = _ms(started)
                    yield cached.text
                else:
                    async for text in router.route(messages, max_tokens, body.temperature, outcome):
                        first_token_ms = first_token_ms or _ms(started)
                        yield text
                    # A degraded answer should not outlive the outage that caused it.
                    if body.temperature == 0 and outcome.route in ("small", "escalated"):
                        cache.put(key, outcome)
                status = 200
            except ProviderError as err:
                status = 502
                log.warning("request %s failed: %s", request_id, err)
                raise
            finally:
                cost = 0.0 if cached else router.cost(outcome)
                if not cached:
                    budget.settle(worst, cost)
                latency = _ms(started)
                provider_ms = 0.0 if cached else outcome.provider_s * 1000
                store.add(
                    {
                        "id": request_id,
                        "ts": time.time(),
                        "caller": name,
                        "model": outcome.model,
                        "route": outcome.route,
                        "confidence": outcome.confidence,
                        "min_prob": outcome.min_prob,
                        "escalated": outcome.escalated,
                        "cached": bool(cached),
                        "streamed": body.stream,
                        "status": status,
                        "prompt_tokens": outcome.small.prompt_tokens + outcome.large.prompt_tokens,
                        "completion_tokens": outcome.small.completion_tokens
                        + outcome.large.completion_tokens,
                        "cost_usd": cost,
                        "baseline_usd": router.baseline_cost(outcome),
                        "latency_ms": latency,
                        "first_token_ms": first_token_ms,
                        "overhead_ms": max(0.0, latency - provider_ms),
                    }
                )

        def about() -> dict:
            return {
                "route": outcome.route,
                "model": outcome.model,
                "confidence": outcome.confidence,
                "escalated": outcome.escalated,
                "cached": bool(cached),
                "error": outcome.error,
                "cost_usd": 0.0 if cached else router.cost(outcome),
                "latency_ms": _ms(started),
            }

        if not body.stream:
            try:
                text = "".join([t async for t in pieces()])
            except ProviderError:
                raise HTTPException(502, f"No model could answer ({outcome.error})") from None
            message = {"role": "assistant", "content": text}
            prompt = outcome.small.prompt_tokens + outcome.large.prompt_tokens
            completion = outcome.small.completion_tokens + outcome.large.completion_tokens
            return JSONResponse(
                {
                    "id": request_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": outcome.model,
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": outcome.finish_reason}
                    ],
                    "usage": {
                        "prompt_tokens": prompt,
                        "completion_tokens": completion,
                        "total_tokens": prompt + completion,
                    },
                    "gateway": about(),
                }
            )

        def event(delta: dict, finish: str | None = None, **extra) -> str:
            data = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": outcome.model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                **extra,
            }
            return f"data: {json.dumps(data)}\n\n"

        async def events(source, first: str):
            try:
                yield event({"role": "assistant", "content": first})
                async for text in source:
                    yield event({"content": text})
                yield event({}, outcome.finish_reason, gateway=about())
            except ProviderError:
                error = {"message": "The answer was cut off by a provider error"}
                yield f"data: {json.dumps({'error': error})}\n\n"
            finally:
                await source.aclose()
            yield "data: [DONE]\n\n"

        # Wait for the first text before sending headers. A total failure can then still
        # be a proper 502 instead of a broken 200.
        source = pieces()
        try:
            first = await anext(source)
        except ProviderError:
            raise HTTPException(502, f"No model could answer ({outcome.error})") from None
        except asyncio.CancelledError:
            await source.aclose()
            raise
        return StreamingResponse(
            events(source, first),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    dist = ROOT / "dashboard" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True))
    app.state.budget, app.state.store = budget, store
    app.state.small, app.state.large = small, large
    return app


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def app() -> FastAPI:
    """Entry point: uvicorn --factory gateway.app:app"""
    return create_app(from_env())
