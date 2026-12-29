"""Request log in SQLite. Prompts and answers are never stored."""

import sqlite3
import time

COLUMNS = {
    "id": "TEXT PRIMARY KEY",
    "ts": "REAL NOT NULL",
    "caller": "TEXT NOT NULL",
    "model": "TEXT",
    "route": "TEXT NOT NULL",
    "confidence": "REAL",
    "min_prob": "REAL",
    "escalated": "INTEGER NOT NULL",
    "cached": "INTEGER NOT NULL",
    "streamed": "INTEGER NOT NULL",
    "status": "INTEGER NOT NULL",
    "prompt_tokens": "INTEGER NOT NULL",
    "completion_tokens": "INTEGER NOT NULL",
    "cost_usd": "REAL NOT NULL",
    "baseline_usd": "REAL NOT NULL",
    "latency_ms": "REAL NOT NULL",
    "first_token_ms": "REAL",
    "overhead_ms": "REAL NOT NULL",
}


class Store:
    def __init__(self, path: str):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        cols = ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items())
        self.db.execute(f"CREATE TABLE IF NOT EXISTS requests ({cols})")
        self.db.execute("CREATE INDEX IF NOT EXISTS requests_ts ON requests (ts)")
        self.db.commit()

    def add(self, row: dict) -> None:
        names = ", ".join(COLUMNS)
        marks = ", ".join(f":{name}" for name in COLUMNS)
        self.db.execute(f"INSERT INTO requests ({names}) VALUES ({marks})", row)
        self.db.commit()

    def spent_today(self) -> float:
        midnight = time.time() // 86400 * 86400
        query = "SELECT COALESCE(SUM(cost_usd), 0) FROM requests WHERE ts >= ?"
        return self.db.execute(query, (midnight,)).fetchone()[0]

    def recent(self, limit: int) -> list[dict]:
        query = "SELECT * FROM requests ORDER BY ts DESC LIMIT ?"
        return [dict(r) for r in self.db.execute(query, (limit,))]

    def stats(self, since: float) -> dict:
        rows = self.db.execute("SELECT * FROM requests WHERE ts >= ?", (since,)).fetchall()
        served = [r for r in rows if r["status"] == 200]
        fresh = [r for r in served if not r["cached"]]
        cost = sum(r["cost_usd"] for r in rows)
        # Cache hits are left out: a gateway with only the large model could cache too.
        baseline = sum(r["baseline_usd"] for r in fresh)
        return {
            "requests": len(rows),
            "served": len(served),
            "failed": len(rows) - len(served),
            "callers": len({r["caller"] for r in rows}),
            "cached": len(served) - len(fresh),
            "escalated": sum(r["escalated"] for r in fresh),
            "escalation_rate": _ratio(sum(r["escalated"] for r in fresh), len(fresh)),
            "cost_usd": cost,
            "baseline_usd": baseline,
            "saved_share": None if not baseline else 1 - cost / baseline,
            "latency_ms": _percentiles([r["latency_ms"] for r in served]),
            "overhead_ms": _percentiles([r["overhead_ms"] for r in served]),
        }


def _ratio(part: float, whole: float) -> float | None:
    return part / whole if whole else None


def _percentiles(values: list[float]) -> dict:
    """Nearest-rank percentiles."""
    ordered = sorted(values)

    def at(q: int) -> float | None:
        return ordered[max(0, -(-q * len(ordered) // 100) - 1)] if ordered else None

    return {"p50": at(50), "p99": at(99)}
