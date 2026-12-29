import json

import pytest
from fastapi.testclient import TestClient

from gateway.app import create_app
from tests.fakes import AUTH, Fake, settings


def ask(fake, stream=False, app=None, **changes):
    app = app or create_app(settings(**changes), fake)
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": stream}
    resp = TestClient(app).post("/v1/chat/completions", json=body, headers=AUTH)
    return resp, app.state.store.recent(1)[0]


def stream_text(resp):
    events = [json.loads(x[6:]) for x in resp.text.split("\n\n") if x.startswith("data: {")]
    return "".join(e["choices"][0]["delta"].get("content", "") for e in events if "choices" in e)


@pytest.mark.parametrize("stream", [False, True])
def test_confident_small_answer_is_kept(stream):
    fake = Fake(small={"prob": 0.95})
    resp, row = ask(fake, stream)
    text = stream_text(resp) if stream else resp.json()["choices"][0]["message"]["content"]
    assert text == "small answer"
    assert fake.calls == ["small"]
    assert (row["route"], row["escalated"]) == ("small", 0)
    assert row["confidence"] == pytest.approx(0.95)


@pytest.mark.parametrize("stream", [False, True])
def test_shaky_small_answer_escalates_and_is_never_shown(stream):
    fake = Fake(small={"prob": 0.5})
    resp, row = ask(fake, stream)
    text = stream_text(resp) if stream else resp.json()["choices"][0]["message"]["content"]
    assert text == "large answer"
    assert "small answer" not in resp.text
    assert (row["route"], row["escalated"]) == ("escalated", 1)


def test_threshold_is_the_boundary():
    assert ask(Fake(small={"prob": 0.81}))[1]["route"] == "small"
    assert ask(Fake(small={"prob": 0.79}))[1]["route"] == "escalated"


def test_missing_logprobs_escalates():
    assert ask(Fake(small={"prob": None}))[1]["route"] == "escalated"


def test_empty_small_answer_escalates():
    assert ask(Fake(small={"words": [""]}))[1]["route"] == "escalated"


@pytest.mark.parametrize(
    "broken", [{"connect_error": True}, {"status": 503}, {"status": 401}, {"die_after": 1}]
)
def test_small_model_outage_falls_through_to_large(broken):
    resp, row = ask(Fake(small=broken))
    assert resp.status_code == 200
    assert (row["route"], row["escalated"]) == ("small_failed", 0)


@pytest.mark.parametrize("broken", [{"connect_error": True}, {"status": 503}])
def test_large_model_outage_returns_the_small_answer(broken):
    resp, row = ask(Fake(small={"prob": 0.5}, large=broken))
    assert resp.json()["choices"][0]["message"]["content"] == "small answer"
    assert row["route"] == "large_failed"


@pytest.mark.parametrize("stream", [False, True])
def test_both_down_is_a_clean_502(stream):
    down = {"connect_error": True}
    resp, row = ask(Fake(small=down, large=down), stream)
    assert resp.status_code == 502
    assert (row["status"], row["route"]) == (502, "failed")


def test_large_dying_midway_does_not_mix_two_answers():
    resp, row = ask(Fake(small={"prob": 0.5}, large={"die_after": 1}), stream=True)
    assert "small answer" not in resp.text
    assert "cut off" in resp.text
    assert row["status"] == 502


def test_retry_recovers_from_one_bad_response():
    fake = Fake(small={"statuses": [503, 200]})
    assert ask(fake, retries=1)[1]["route"] == "small"
    assert fake.calls == ["small", "small"]


def test_bad_key_is_not_retried():
    fake = Fake(small={"status": 401})
    ask(fake, retries=3)
    assert fake.calls == ["small", "large"]


def test_breaker_stops_calling_a_dead_provider():
    fake = Fake(small={"connect_error": True})
    app = create_app(settings(cache_items=0), fake)
    for _ in range(5):
        ask(fake, app=app)
    assert fake.calls.count("small") == 3
    assert fake.calls.count("large") == 5


def test_hold_tokens_decides_early():
    words = [f"w{i} " for i in range(10)]
    resp, row = ask(Fake(small={"prob": 0.5, "words": words}), stream=True, hold_tokens=3)
    assert row["route"] == "escalated"
    assert row["completion_tokens"] == 3 + 2  # 3 small tokens before stopping, 2 large
    resp, row = ask(Fake(small={"prob": 0.9, "words": words}), stream=True, hold_tokens=3)
    assert stream_text(resp) == "".join(words)


def test_costs_and_baseline():
    _, row = ask(Fake(small={"prob": 0.95}))
    assert row["cost_usd"] == pytest.approx(102e-6)
    assert row["baseline_usd"] == pytest.approx(1020e-6)
    _, row = ask(Fake(small={"prob": 0.5}))
    assert row["cost_usd"] == pytest.approx(102e-6 + 1020e-6)


def trip(provider):
    for _ in range(3):
        provider.breaker.record(False)


def test_recovered_small_model_is_used_when_large_goes_down():
    """Found by the outage test: the small model was healthy, but its breaker was open."""
    app = create_app(settings(), Fake(large={"connect_error": True}))
    trip(app.state.small)
    resp, row = ask(None, app=app)
    assert resp.json()["choices"][0]["message"]["content"] == "small answer"
    assert (row["status"], row["route"]) == (200, "large_failed")
    assert not app.state.small.breaker.is_open()


def test_recovered_large_model_is_used_when_small_is_down():
    app = create_app(settings(), Fake(small={"connect_error": True}))
    trip(app.state.large)
    assert ask(None, app=app)[1]["route"] == "small_failed"


def test_hidden_reasoning_does_not_change_confidence():
    _, row = ask(Fake(small={"prob": 0.95, "thinking": 5}))
    assert row["confidence"] == pytest.approx(0.95)


def test_small_model_that_only_reasons_escalates():
    """Seen live: the small model spent its whole token limit thinking."""
    resp, row = ask(Fake(small={"words": [], "thinking": 5}))
    assert row["route"] == "escalated"
    assert resp.json()["choices"][0]["message"]["content"] == "large answer"


def test_errors_name_the_model_and_status():
    resp, _ = ask(Fake(small={"words": [], "thinking": 5}, large={"status": 404}))
    assert resp.status_code == 502
    assert "large: HTTP 404" in resp.json()["detail"]


def test_reports_the_backup_model_that_answered():
    resp, row = ask(Fake(small={"prob": 0.5}, large={"answered_by": "backup"}))
    assert resp.json()["model"] == row["model"] == resp.json()["gateway"]["model"] == "backup"


def test_keep_alives_do_not_hide_a_stuck_provider():
    """Seen live: a queued request kept sending keep-alive lines and never timed out."""
    stuck = Fake(small={"prob": 0.5}, large={"stuck": True})
    resp, row = ask(stuck, idle_timeout_s=0.2, retries=2)
    assert resp.json()["choices"][0]["message"]["content"] == "small answer"
    assert (row["route"], stuck.calls) == ("large_failed", ["small", "large"])


def test_whole_answer_has_a_deadline():
    slow = {"stuck": True}
    resp, _ = ask(Fake(small=slow, large=slow), timeout_s=0.2)
    assert (resp.status_code, "timed out" in resp.json()["detail"]) == (502, True)
