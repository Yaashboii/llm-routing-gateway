"""Run local models over the questions and save every answer with its token log-probs.

Resumable: answers already saved are skipped.
Run: uv run python -m evals.collect --server PATH/llama-server --models DIR
"""

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

import httpx

from evals.grading import grade
from gateway.providers import ModelConfig, Provider

DATA = Path(__file__).parent / "data"
MAX_TOKENS = {"arc": 4, "mmlu": 4, "triviaqa": 32, "gsm8k": 400}
PORT = 8091
SLOTS = 4


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line]


async def wait_ready(client: httpx.AsyncClient) -> None:
    for _ in range(240):
        try:
            if (await client.get(f"http://127.0.0.1:{PORT}/health")).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.5)
    raise RuntimeError("llama-server did not start")


async def run(size: str, questions: list[dict], out: Path, sample: int, temperature: float):
    done = {(r["id"], r["sample"]) for r in load(out)}
    todo = [q for q in questions if (q["id"], sample) not in done]
    async with httpx.AsyncClient() as client:
        await wait_ready(client)
        config = ModelConfig(size, f"http://127.0.0.1:{PORT}/v1", logprobs=True)
        provider = Provider(config, client, timeout=300, idle=300)
        gate = asyncio.Semaphore(SLOTS)
        with out.open("a", encoding="utf-8") as f:

            async def one(q):
                async with gate:
                    messages = [{"role": "user", "content": q["prompt"]}]
                    a = await provider.complete(messages, MAX_TOKENS[q["dataset"]], temperature)
                row = {
                    "id": q["id"],
                    "dataset": q["dataset"],
                    "sample": sample,
                    "correct": grade(q["dataset"], a.text, q["gold"]),
                    "text": a.text,
                    # Full precision matters: rounded to 4 decimals, most confident
                    # multiple-choice answers tie at exactly 1.0 and cannot be ranked.
                    "logprobs": a.logprobs,
                    "prompt_tokens": a.prompt_tokens,
                    "completion_tokens": a.completion_tokens,
                    "finish_reason": a.finish_reason,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()

            start = time.time()
            await asyncio.gather(*(one(q) for q in todo))
    print(size, f"sample={sample} new={len(todo)} seconds={time.time() - start:.0f}", flush=True)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--server", required=True)
    args.add_argument("--models", required=True)
    args.add_argument("--sizes", nargs="+", default=["1.5b", "3b", "7b"])
    args.add_argument("--limit", type=int, help="questions per dataset, for a quick check")
    args.add_argument("--datasets", nargs="+", help="only these datasets")
    args.add_argument("--shard", help="PART/PARTS, to split the work across machines")
    args.add_argument("--out", default=str(DATA))
    args.add_argument("--resample", type=int, default=0, help="extra TriviaQA samples at T=0.7")
    a = args.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    questions = load(DATA / "questions.jsonl")
    if a.datasets:
        questions = [q for q in questions if q["dataset"] in a.datasets]
    if a.limit:
        names = dict.fromkeys(q["dataset"] for q in questions)
        questions = [
            q for n in names for q in [x for x in questions if x["dataset"] == n][: a.limit]
        ]
    if a.shard:
        part, parts = map(int, a.shard.split("/"))
        questions = questions[part::parts]
    for size in a.sizes:
        # The 7B file is split in two. llama-server finds part 2 from part 1.
        model = min(Path(a.models).glob(f"qwen2.5-{size}-instruct-q4_k_m*.gguf"))
        cmd = [a.server, "-m", str(model), "--port", str(PORT), "--host", "127.0.0.1"]
        cmd += ["-np", str(SLOTS), "-c", str(SLOTS * 2048), "--no-webui"]
        server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            out = Path(a.out) / f"answers-{size}.jsonl"
            asyncio.run(run(size, questions, out, 0, 0.0))
            trivia = [q for q in questions if q["dataset"] == "triviaqa"]
            for s in range(1, a.resample + 1):
                asyncio.run(run(size, trivia, out, s, 0.7))
        finally:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
