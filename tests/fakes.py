"""A fake OpenAI-compatible provider, so tests need no network and no real model."""

import asyncio
import json
import math

import httpx

from gateway.config import Settings
from gateway.providers import ModelConfig

KEY = "test-key-0123456789"
AUTH = {"Authorization": f"Bearer {KEY}"}


class Fake(httpx.AsyncBaseTransport):
    """`small` and `large` each describe how that model behaves."""

    def __init__(self, small=None, large=None):
        self.plan = {"small": small or {}, "large": large or {}}
        self.calls: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(await request.aread())
        model = body["model"]
        self.calls.append(model)
        plan = self.plan[model]
        await asyncio.sleep(plan.get("delay", 0))
        if plan.get("connect_error"):
            raise httpx.ConnectError("down", request=request)
        statuses = plan.get("statuses")
        status = statuses.pop(0) if statuses else plan.get("status", 200)
        if status != 200:
            return httpx.Response(status, json={"error": "x"})
        return httpx.Response(200, stream=_Body(model, plan, body.get("logprobs")))


class _Body(httpx.AsyncByteStream):
    def __init__(self, model, plan, logprobs):
        self.model, self.plan, self.logprobs = model, plan, logprobs

    async def __aiter__(self):
        words = self.plan.get("words", [f"{self.model} ", "answer"])
        prob = self.plan.get("prob", 0.95)
        while self.plan.get("stuck"):  # queued forever, but sending keep-alives
            yield b": PROCESSING\n\n"
            await asyncio.sleep(0.01)
        if self.plan.get("answered_by"):
            yield self._line({"model": self.plan["answered_by"], "choices": []})
        for _ in range(self.plan.get("thinking", 0)):
            # Hidden reasoning: no visible text, and tokens the model was unsure about.
            hidden = {"content": [{"token": "hm", "logprob": -5.0}]}
            choice = {"delta": {"content": "", "reasoning": "hm"}, "logprobs": hidden}
            yield self._line({"choices": [choice]})
        for i, word in enumerate(words):
            if self.plan.get("die_after") == i:
                raise httpx.ReadError("connection lost")
            choice = {"delta": {"content": word}, "finish_reason": None}
            if self.logprobs and prob is not None:
                choice["logprobs"] = {"content": [{"token": word, "logprob": math.log(prob)}]}
            yield self._line({"choices": [choice]})
        yield self._line({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        usage = {"prompt_tokens": 100, "completion_tokens": len(words)}
        yield self._line({"choices": [], "usage": usage})
        yield b"data: [DONE]\n\n"

    @staticmethod
    def _line(data):
        return f"data: {json.dumps(data)}\n\n".encode()


def settings(**changes) -> Settings:
    base = {
        "small": ModelConfig("small", "http://fake/v1", price_in=1, price_out=1, logprobs=True),
        "large": ModelConfig("large", "http://fake/v1", price_in=10, price_out=10),
        "api_keys": {KEY: "tester"},
        "threshold": 0.8,
        "daily_budget_usd": 100.0,
        "rate_per_minute": 1000,
        "db_path": ":memory:",
        "retries": 0,
    }
    return Settings(**{**base, **changes})
