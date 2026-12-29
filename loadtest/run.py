"""Load test and outage test against real server processes on this machine.

    uv run python -m loadtest.run

1. Load: raise the number of parallel users and record throughput and latency.
2. Outage: kill a provider process mid-run, bring it back, and count failed requests.
"""

import asyncio
import itertools
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import httpx

KEY = "load-test-key-0123456789"
SMALL, LARGE, GATEWAY = 8101, 8102, 8100
DELAY = {SMALL: 0.1, LARGE: 0.3}
URL = f"http://127.0.0.1:{GATEWAY}"
numbers = itertools.count()


def start_provider(port):
    cmd = [sys.executable, "-m", "loadtest.fake_provider", str(port), str(DELAY[port])]
    return subprocess.Popen(cmd)


def start_gateway(db):
    env = {
        **os.environ,
        "SMALL_MODEL": "small",
        "LARGE_MODEL": "large",
        "SMALL_BASE_URL": f"http://127.0.0.1:{SMALL}/v1",
        "LARGE_BASE_URL": f"http://127.0.0.1:{LARGE}/v1",
        "PROVIDER_BASE_URL": "unused",
        "GATEWAY_API_KEYS": f"load:{KEY}",
        "RATE_PER_MINUTE": "100000000",
        "DB_PATH": db,
        "TIMEOUT_S": "5",
    }
    cmd = [sys.executable, "-m", "uvicorn", "--factory", "gateway.app:app", "--port", str(GATEWAY)]
    return subprocess.Popen([*cmd, "--log-level", "error"], env=env)


async def wait_up(client, port):
    for _ in range(100):
        try:
            await client.get(f"http://127.0.0.1:{port}/healthz")
            return
        except httpx.HTTPError:
            await asyncio.sleep(0.1)
    raise RuntimeError(f"port {port} did not come up")


async def drive(client, users, seconds):
    """`users` workers, each sending its next request as soon as the last one returns."""
    end, results = time.perf_counter() + seconds, []

    async def worker():
        while time.perf_counter() < end:
            n = next(numbers)
            body = {"messages": [{"role": "user", "content": f"question {n}"}]}
            t = time.perf_counter()
            try:
                r = await client.post(f"{URL}/v1/chat/completions", json=body, timeout=30)
                status, about = r.status_code, r.json().get("gateway", {})
            except httpx.HTTPError as err:
                status, about = type(err).__name__, {}
            expected = DELAY[SMALL] + (DELAY[LARGE] if n % 10 < 3 else 0)
            latency = time.perf_counter() - t
            results.append((status, about.get("route"), latency, latency - expected))

    began = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(users)))
    return results, time.perf_counter() - began


def at(values, q):
    ordered = sorted(values)
    return round(1000 * ordered[max(0, -(-q * len(ordered) // 100) - 1)], 1)


async def main():
    procs = {p: start_provider(p) for p in (SMALL, LARGE)}
    tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    gateway = start_gateway(str(Path(tmp.name) / "load.db"))
    report = {"cpu": platform.processor(), "cores": os.cpu_count(), "load": [], "outages": []}
    try:
        limits = httpx.Limits(max_connections=500)
        headers = {"Authorization": f"Bearer {KEY}"}
        async with httpx.AsyncClient(limits=limits, headers=headers) as client:
            for port in (SMALL, LARGE, GATEWAY):
                await wait_up(client, port)
            await drive(client, 5, 1)  # warm up
            for users in (1, 10, 25, 50):
                rows, took = await drive(client, users, 7)
                row = {
                    "users": users,
                    "requests": len(rows),
                    "failed": sum(r[0] != 200 for r in rows),
                    "per_second": round(len(rows) / took, 1),
                    "p50_ms": at([r[2] for r in rows], 50),
                    "p99_ms": at([r[2] for r in rows], 99),
                    "added_p50_ms": at([r[3] for r in rows], 50),
                    "added_p99_ms": at([r[3] for r in rows], 99),
                }
                report["load"].append(row)
                print(row, flush=True)
            for name, port in (("small", SMALL), ("large", LARGE)):
                run = asyncio.create_task(drive(client, 10, 9))
                await asyncio.sleep(3)
                procs[port].kill()
                procs[port].wait()
                await asyncio.sleep(3)
                procs[port] = start_provider(port)
                rows, _ = await run
                row = {
                    "killed": name,
                    "requests": len(rows),
                    "failed": sum(r[0] != 200 for r in rows),
                    "statuses": dict(Counter(str(r[0]) for r in rows)),
                    "routes": dict(Counter(str(r[1]) for r in rows)),
                    "p99_ms": at([r[2] for r in rows], 99),
                }
                report["outages"].append(row)
                print(row, flush=True)
                await asyncio.sleep(1)
    finally:
        for p in [gateway, *procs.values()]:
            p.kill()
            p.wait()
        tmp.cleanup()
    out = Path(__file__).parent / "results.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    asyncio.run(main())
