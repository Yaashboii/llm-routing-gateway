"""Rate limits, the daily spending cap, and the exact-match cache.

All of this lives in memory in one process, which is enough for one server.
Running several servers would need a shared store.
"""

import json
import time
from collections import OrderedDict, deque


class RateLimiter:
    """At most `per_minute` requests per key in any 60-second window."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self.hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = self.clock()
        hits = self.hits.setdefault(key, deque())
        while hits and hits[0] <= now - 60:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return False
        hits.append(now)
        return True


class Budget:
    """Hard daily cap in USD.

    The worst-case cost is reserved before a request starts and corrected after it
    ends. Checking only afterwards would let parallel requests overshoot the cap.
    """

    def __init__(self, daily_usd: float, spent_today: float = 0.0, clock=time.time):
        self.daily_usd, self.clock = daily_usd, clock
        self.day = self._today()
        self.spent = spent_today
        self.reserved = 0.0

    def _today(self) -> int:
        return int(self.clock() // 86400)  # UTC day

    def reserve(self, worst_case: float) -> bool:
        if self._today() != self.day:
            self.day, self.spent = self._today(), 0.0
        if self.spent + self.reserved + worst_case > self.daily_usd:
            return False
        self.reserved += worst_case
        return True

    def settle(self, worst_case: float, actual: float) -> None:
        self.reserved = max(0.0, self.reserved - worst_case)
        self.spent += actual


class ExactCache:
    """Reuses an answer only when the whole request is identical.

    The key includes the caller, so one user can never be served another's answer.
    """

    def __init__(self, max_items: int = 500, ttl: float = 3600.0, clock=time.monotonic):
        self.max_items, self.ttl, self.clock = max_items, ttl, clock
        self.items: OrderedDict[str, tuple[float, object]] = OrderedDict()

    @staticmethod
    def key(caller: str, messages: list[dict], max_tokens: int, temperature: float) -> str:
        return json.dumps([caller, messages, max_tokens, temperature], sort_keys=True)

    def get(self, key: str):
        item = self.items.get(key)
        if item is None:
            return None
        if self.clock() - item[0] > self.ttl:
            del self.items[key]
            return None
        self.items.move_to_end(key)
        return item[1]

    def put(self, key: str, value) -> None:
        if self.max_items <= 0:
            return
        self.items[key] = (self.clock(), value)
        self.items.move_to_end(key)
        while len(self.items) > self.max_items:
            self.items.popitem(last=False)
