# LLM Routing Gateway

An API that sits between an app and two LLMs. Each question goes to a small, cheap model first. If
the probabilities the model gave its own words look shaky, a larger model answers instead.

**Live demo:** https://llm-routing-gateway.onrender.com (the first visit can take a minute to wake it up).
The results are open to everyone. Asking questions needs an access key, because the free models allow only
about 50 calls a day. Open an issue to request one.

It never asks a model how sure it is. An earlier class study found that stated confidence is
unreliable: on MMLU, 7B models claimed maximum confidence on about 99% of answers and got about 63%
right.

```mermaid
flowchart LR
    App -->|question| Guard[Key, rate limit,<br/>spending cap, cache]
    Guard --> Small[Small model]
    Small --> Score{Mean token<br/>probability<br/>≥ threshold?}
    Score -->|yes| Answer
    Score -->|no| Large[Large model]
    Small -.->|down| Large
    Large --> Answer
    Large -.->|down: small answer| Answer
    Answer --> Log[(SQLite log)]
    Log --> Dashboard
```

## Does the routing work?

**Sometimes.** With Qwen2.5 1.5B as the small model and 7B as the large one, routing clearly beat random
escalation on three of four datasets, by 4 to 6 points. On TriviaQA it gave no benefit. In every case it
cost less than using the 7B alone, and was less accurate than it.

![Accuracy against cost for the 1.5B to 7B pair on four datasets](evals/curve.svg)

Qwen2.5 models answered 1,800 questions. The threshold was set on half of them, to escalate 30%, and
every number below comes from the other half. "Random" is the accuracy from escalating the same
share of questions at random, so routing is only useful where it beats that.

<!-- results:start -->
| Small → large | Dataset | Small alone | Large alone | Escalated | **Routed** | Random | Gain over random (95% CI) | Cost saved |
|---|---|---|---|---|---|---|---|---|
| 1.5B → 7B | arc | 69.4% | 87.9% | 25.4% | **77.8%** | 74.1% | +3.8 pts (+0.4 to +7.0) | 56.6% |
| 1.5B → 7B | mmlu | 59.4% | 67.9% | 23.5% | **66.7%** | 61.4% | +5.3 pts (+1.8 to +8.7) | 59.1% |
| 1.5B → 7B | triviaqa | 30.2% | 50.8% | 26.2% | **35.7%** | 35.6% | +0.2 pts (-2.3 to +2.7) | 57.7% |
| 1.5B → 7B | gsm8k | 65.8% | 84.6% | 30.2% | **77.2%** | 71.4% | +5.7 pts (+2.2 to +9.4) | 57.7% |
| 3B → 7B | arc | 79.8% | 87.9% | 25.8% | **87.1%** | 81.9% | +5.2 pts (+2.5 to +7.9) | 57.2% |
| 3B → 7B | mmlu | 64.1% | 67.9% | 25.6% | **66.2%** | 65.1% | +1.2 pts (-2.3 to +4.6) | 56.3% |
| 3B → 7B | triviaqa | 38.5% | 50.8% | 29.4% | **42.5%** | 42.1% | +0.4 pts (-2.1 to +2.9) | 54.5% |
| 3B → 7B | gsm8k | 82.6% | 84.6% | 24.2% | **83.9%** | 83.0% | +0.9 pts (-2.5 to +4.2) | 61.7% |
<!-- results:end -->

What the table shows:

- **Clear gains in 4 of 8 cases**, where the 95% range stays above zero: 1.5B on ARC, MMLU and GSM8K, and
  3B on ARC. The other four could be chance.
- **It is a trade, not a free win.** On ARC, 1.5B with routing saved 57% of the cost but scored 77.8%
  against 87.9% for the 7B alone. The best case was 3B on ARC: 87.1%, at 57% less cost.
- **Knowing the small model is wrong is not enough.** On TriviaQA, confidence was good at spotting wrong
  answers (0.806 below), yet routing did not help. In the third of questions where the 1.5B model was
  least confident, the 7B was right only 31% of the time. Those questions were hard for both.

How well each signal separates right answers from wrong ones (AUROC: 0.5 is a coin flip, 1 is
perfect), for the 1.5B model on the test half:

<!-- signals:start -->
| Signal | arc | mmlu | triviaqa | gsm8k |
|---|---|---|---|---|
| mean probability | 0.782 | 0.799 | 0.806 | 0.720 |
| minimum probability | 0.782 | 0.799 | 0.758 | 0.637 |
| first 5 tokens | 0.782 | 0.799 | 0.805 | 0.526 |
| first 20 tokens | 0.782 | 0.799 | 0.804 | 0.525 |
| question length only | 0.513 | 0.602 | 0.509 | 0.715 |
| trained classifier | 0.626 | 0.743 | 0.786 | 0.775 |
| agreement of 4 samples | – | – | 0.720 | – |
<!-- signals:end -->

- **The plain mean was the best general signal.** Asking four more times and checking agreement cost five
  times as many small-model calls and did worse.
- **The first tokens of a long answer say almost nothing** (0.526 on GSM8K, where 0.5 is a coin flip). This
  is why the gateway scores the whole answer before showing it.
- **On GSM8K, question length alone worked about as well as confidence.** Longer problems are harder.

Reproduce both tables from the saved answers, with no model needed:

```
uv run python -m evals.report
```

## Speed and reliability

Measured with `uv run python -m loadtest.run` on a laptop (Intel i7-1255U, 16 GB RAM, Windows 11).
The gateway, the load generator and two fake model servers all shared that machine. The fake models
wait a fixed 100 ms (small) and 300 ms (large), so this measures the gateway, not a model.

- **Added latency:** 7.4 ms at the median (116.8 ms through the gateway, 109.4 ms direct).
- **Throughput:** 149 requests per second with 50 parallel users, none failed. p50 214 ms, p99 648 ms.
- **Outages:** a provider process was killed for 3 seconds mid-run. Failed requests: **0 of 238** with
  the small model down and **0 of 308** with the large model down. p99 rose to about 4 to 4.5 s,
  because the first requests wait for connection errors before failing over.

## Run it

You need [uv](https://docs.astral.sh/uv/), Node, and an API key for any OpenAI-compatible provider
whose small model returns `logprobs`.

```
cp .env.example .env        # then fill in the two blank keys
cd dashboard && npm ci && npm run build && cd ..
uv run --env-file .env uvicorn --factory gateway.app:app
```

Open http://localhost:8000 for the dashboard, or call the API. It follows the OpenAI format, so
existing clients work by changing the base URL:

```
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_GATEWAY_SECRET" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Who wrote Dune?"}]}'
```

The reply includes a `gateway` field with the route, confidence and cost.

**Tests:** `uv run pytest`. They use fake models and need no network.

**Deploy:** `render.yaml` sets up a free Render service. Free services sleep after 15 minutes idle, take
about a minute to wake, and lose the request log when they restart.

## Limitations

- Results come from Qwen2.5 models at 4-bit precision. The live demo uses different models, and its
  threshold of 0.8 has **not** been tuned for them, so these results do not describe the demo.
- One threshold does not suit every kind of question. A single cutoff tuned on all four datasets
  escalated 73% of TriviaQA questions but only 1% of GSM8K.
- Each test half has 150 to 250 questions, so small gains are uncertain. The table shows 95% ranges.
- Cost figures combine measured token counts with list prices of comparable hosted models. The
  evaluation itself ran for free.
- TriviaQA answers count as right if an accepted answer appears in the reply, which is lenient.
- Free model tiers may keep prompts. Do not send private data to the demo.

[docs/DESIGN.md](docs/DESIGN.md) explains the design decisions and their tradeoffs.

## Credits

The idea comes from a four-person [CS 4650 project](https://github.com/Yaashboii/cs4650-mcqa-scoring),
which was built on the code of Balepur et al., "Check The Scoreboard: An Analysis of Scoring Schemes on
Multiple-Choice Evaluation" (EMNLP 2026). `analysis/simulate_routing.py` is the early simulation on that
study's data. Questions come from ARC, MMLU, TriviaQA and GSM8K.
