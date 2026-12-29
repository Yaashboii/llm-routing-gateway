import pytest
from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.config import from_env
from gateway.limits import Budget, ExactCache, RateLimiter
from tests.fakes import AUTH, Fake, settings

BODY = {"messages": [{"role": "user", "content": "my secret question"}]}


def client(fake=None, **changes):
    app = create_app(settings(**changes), fake or Fake())
    return TestClient(app), app


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/stats", "/api/requests"])
def test_key_is_required(path):
    c, _ = client()
    call = c.post if "chat" in path else c.get
    assert call(path).status_code == 401
    assert call(path, headers={"Authorization": "Bearer nope"}).status_code == 401


def test_rate_limit():
    c, _ = client(rate_per_minute=2)
    codes = [c.post("/v1/chat/completions", json=BODY, headers=AUTH).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rate_limit_window_slides():
    now = [0.0]
    limiter = RateLimiter(1, clock=lambda: now[0])
    assert limiter.allow("a") and not limiter.allow("a") and limiter.allow("b")
    now[0] = 60.0
    assert limiter.allow("a")


def test_spending_cap_blocks_before_any_model_is_called():
    fake = Fake()
    c, _ = client(fake, daily_budget_usd=0.000001)
    assert c.post("/v1/chat/completions", json=BODY, headers=AUTH).status_code == 429
    assert fake.calls == []


def test_budget_counts_requests_still_running():
    budget = Budget(1.0)
    assert budget.reserve(0.6)
    assert not budget.reserve(0.6)
    budget.settle(0.6, 0.1)
    assert budget.reserve(0.6)


def test_budget_resets_at_midnight_utc():
    now = [0.0]
    budget = Budget(1.0, spent_today=1.0, clock=lambda: now[0])
    assert not budget.reserve(0.1)
    now[0] = 86400.0
    assert budget.reserve(0.1)


def test_actual_spend_is_charged_and_reservation_released():
    c, app = client()
    c.post("/v1/chat/completions", json=BODY, headers=AUTH)
    assert app.state.budget.reserved == 0
    assert app.state.budget.spent == pytest.approx(app.state.store.recent(1)[0]["cost_usd"])


def test_cache_hit_is_free_and_exact():
    fake = Fake()
    c, app = client(fake)
    first = c.post("/v1/chat/completions", json=BODY, headers=AUTH).json()
    again = c.post("/v1/chat/completions", json=BODY, headers=AUTH).json()
    assert again["choices"] == first["choices"]
    assert again["gateway"]["cached"] and fake.calls == ["small"]
    assert app.state.store.recent(1)[0]["cost_usd"] == 0
    other = {"messages": [{"role": "user", "content": "my secret question?"}]}
    c.post("/v1/chat/completions", json=other, headers=AUTH)
    assert fake.calls == ["small", "small"]


def test_nonzero_temperature_skips_the_cache():
    fake = Fake()
    c, _ = client(fake)
    for _ in range(2):
        c.post("/v1/chat/completions", json={**BODY, "temperature": 0.7}, headers=AUTH)
    assert len(fake.calls) == 2


def test_degraded_answers_are_not_cached():
    fake = Fake(small={"prob": 0.5}, large={"connect_error": True})
    c, _ = client(fake)
    for _ in range(2):
        c.post("/v1/chat/completions", json=BODY, headers=AUTH)
    assert fake.calls.count("small") == 2


def test_cache_expires_evicts_and_separates_callers():
    now = [0.0]
    cache = ExactCache(max_items=1, ttl=10, clock=lambda: now[0])
    a = cache.key("alice", [], 1, 0)
    assert a != cache.key("bob", [], 1, 0)
    cache.put(a, "x")
    assert cache.get(a) == "x"
    now[0] = 11.0
    assert cache.get(a) is None
    cache.put(a, "x")
    cache.put("other", "y")
    assert cache.get(a) is None


def test_prompts_are_never_stored():
    c, app = client()
    c.post("/v1/chat/completions", json=BODY, headers=AUTH)
    assert "secret question" not in "".join(app.state.store.db.iterdump())


def test_long_prompts_are_refused():
    c, _ = client(max_prompt_chars=5)
    assert c.post("/v1/chat/completions", json=BODY, headers=AUTH).status_code == 413


def test_stats_add_up():
    c, _ = client(Fake(small={"prob": 0.5}))
    c.post("/v1/chat/completions", json=BODY, headers=AUTH)
    stats = c.get("/api/stats", headers=AUTH).json()
    assert (stats["requests"], stats["escalation_rate"]) == (1, 1.0)
    assert stats["saved_share"] < 0  # escalating everything costs more than the large model alone


def test_cache_hits_do_not_count_as_routing_savings():
    c, _ = client()
    c.post("/v1/chat/completions", json=BODY, headers=AUTH)
    before = c.get("/api/stats", headers=AUTH).json()["saved_share"]
    c.post("/v1/chat/completions", json=BODY, headers=AUTH)
    after = c.get("/api/stats", headers=AUTH).json()
    assert (after["cached"], after["saved_share"]) == (1, before)


ENV = {"SMALL_MODEL": "s", "LARGE_MODEL": "l", "PROVIDER_BASE_URL": "http://x"}


def test_refuses_to_start_without_strong_keys():
    for keys in ("", "bob:short"):
        with pytest.raises(ValueError):
            from_env({**ENV, "GATEWAY_API_KEYS": keys})
    assert from_env({**ENV, "GATEWAY_API_KEYS": "bob:0123456789abcdef"}).api_keys
