"""Pick the evaluation questions once and save them, so every run uses the same ones.

ARC and MMLU come from the CS 4650 study repo at a fixed commit. TriviaQA and GSM8K
come from Hugging Face. Run: uv run python -m evals.build_questions
"""

import json
import random
import time
from pathlib import Path

import httpx

OUT = Path(__file__).parent / "data" / "questions.jsonl"
STUDY = "https://raw.githubusercontent.com/Yaashboii/cs4650-mcqa-scoring/1599604/data"
ROWS = "https://datasets-server.huggingface.co/rows"
SEED = 4650


def get(client, url, **params):
    for attempt in range(6):
        resp = client.get(url, params=params)
        if resp.status_code == 200:
            return resp
        time.sleep(2**attempt)
    resp.raise_for_status()


def multiple_choice(client, name, count):
    lines = get(client, f"{STUDY}/{name}/test_1000.jsonl").text.split("\n")
    rows = random.Random(SEED).sample([json.loads(x) for x in lines if x.strip()], count)
    for r in rows:
        options = "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(r["choices"]))
        prompt = (
            f"{r['question']}\n\n{options}\n\nReply with only the letter of the correct answer."
        )
        yield {"id": str(r["id"]), "prompt": prompt, "gold": [r["answer"]]}


def hf_rows(client, dataset, config, split, total, count):
    """Sample whole pages at random offsets, because the API serves up to 100 rows a call."""
    pages = random.Random(SEED).sample(range(total // 100), count // 100)
    for page in pages:
        data = get(
            client, ROWS, dataset=dataset, config=config, split=split, offset=page * 100, length=100
        ).json()
        for item in data["rows"]:
            yield item["row_idx"], item["row"]


def triviaqa(client, count):
    rows = hf_rows(client, "mandarjoshi/trivia_qa", "rc.nocontext", "validation", 17900, count)
    for _, r in rows:
        prompt = f"{r['question']}\n\nReply with only the answer, in as few words as possible."
        gold = r["answer"]["normalized_aliases"]
        yield {"id": r["question_id"], "prompt": prompt, "gold": gold}


def gsm8k(client, count):
    for idx, r in hf_rows(client, "openai/gsm8k", "main", "test", 1319, count):
        prompt = (
            f"{r['question']}\n\nWork it out in a few short steps, then end with a line "
            "'Answer: <number>'."
        )
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        yield {"id": f"gsm8k-{idx}", "prompt": prompt, "gold": [gold]}


if __name__ == "__main__":
    with httpx.Client(timeout=60) as client, OUT.open("w", encoding="utf-8") as out:
        for name, rows in {
            "arc": multiple_choice(client, "arc_challenge", 500),
            "mmlu": multiple_choice(client, "mmlu", 500),
            "triviaqa": triviaqa(client, 500),
            "gsm8k": gsm8k(client, 300),
        }.items():
            n = 0
            for row in rows:
                out.write(json.dumps({"dataset": name, **row}, ensure_ascii=False) + "\n")
                n += 1
            print(name, n)
