"""All settings come from environment variables. See .env.example."""

import json
import os
from dataclasses import dataclass

from gateway.providers import ModelConfig


@dataclass(frozen=True)
class Settings:
    small: ModelConfig
    large: ModelConfig
    api_keys: dict[str, str]  # secret -> caller name
    threshold: float = 0.8
    signal: str = "mean"
    hold_tokens: int = 0  # 0 = hold the whole small answer until it is scored
    daily_budget_usd: float = 0.5
    rate_per_minute: int = 10
    max_tokens: int = 512
    max_prompt_chars: int = 8000
    timeout_s: float = 60.0  # for a whole answer
    idle_timeout_s: float = 15.0  # without any progress
    retries: int = 1
    cache_items: int = 500
    db_path: str = "gateway.db"
    prices_note: str = ""


def parse_keys(raw: str) -> dict[str, str]:
    """'alice:secret1,bob:secret2' -> {'secret1': 'alice', 'secret2': 'bob'}"""
    keys = {}
    for pair in filter(None, (p.strip() for p in raw.split(","))):
        name, _, secret = pair.partition(":")
        if not name or len(secret) < 16:
            raise ValueError("GATEWAY_API_KEYS needs name:secret pairs, secrets of 16+ characters")
        keys[secret] = name
    if not keys:
        raise ValueError("GATEWAY_API_KEYS is empty: refusing to start an open gateway")
    return keys


def load_model(prefix: str, env, logprobs: bool) -> ModelConfig:
    return ModelConfig(
        model=env[f"{prefix}_MODEL"],
        base_url=env.get(f"{prefix}_BASE_URL") or env["PROVIDER_BASE_URL"],
        api_key=env.get(f"{prefix}_API_KEY") or env.get("PROVIDER_API_KEY", ""),
        price_in=float(env.get(f"{prefix}_PRICE_IN") or 0),
        price_out=float(env.get(f"{prefix}_PRICE_OUT") or 0),
        logprobs=logprobs,
        extra_body=json.loads(env.get(f"{prefix}_EXTRA_BODY") or "{}"),
    )


def from_env(env=os.environ) -> Settings:
    def number(name, default, kind=float):
        return kind(env.get(name) or default)

    signal = env.get("CONFIDENCE_SIGNAL") or "mean"
    if signal not in ("mean", "min"):
        raise ValueError("CONFIDENCE_SIGNAL must be mean or min")
    return Settings(
        small=load_model("SMALL", env, logprobs=True),
        large=load_model("LARGE", env, logprobs=False),
        api_keys=parse_keys(env.get("GATEWAY_API_KEYS", "")),
        threshold=number("CONFIDENCE_THRESHOLD", 0.8),
        signal=signal,
        hold_tokens=number("HOLD_TOKENS", 0, int),
        daily_budget_usd=number("DAILY_BUDGET_USD", 0.5),
        rate_per_minute=number("RATE_PER_MINUTE", 10, int),
        max_tokens=number("MAX_TOKENS", 512, int),
        max_prompt_chars=number("MAX_PROMPT_CHARS", 8000, int),
        timeout_s=number("TIMEOUT_S", 60),
        idle_timeout_s=number("IDLE_TIMEOUT_S", 15),
        retries=number("RETRIES", 1, int),
        cache_items=int(env.get("CACHE_ITEMS") or 500),
        db_path=env.get("DB_PATH") or "gateway.db",
        prices_note=env.get("PRICES_NOTE") or "",
    )
