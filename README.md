# LLM Routing Gateway

An API that sits between an app and two LLMs. Each question goes to a small, cheap model first. If
the probabilities the model gave its own words look shaky, a larger model answers instead.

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

Qwen2.5 models answered 1,800 questions. The threshold was set on half of them, to escalate 30%, and
every number below comes from the other half. "Random" is the accuracy from escalating the same
share of questions at random, so routing is only useful where it beats that.

<!-- results:start -->
*Not measured yet.*
<!-- results:end -->

How well each signal separates right answers from wrong ones (AUROC: 0.5 is a coin flip, 1 is
perfect), for the 1.5B model on the test half:

<!-- signals:start -->
*Not measured yet.*
<!-- signals:end -->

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

- Results come from Qwen2.5 models at 4-bit precision. A threshold does not carry over to another
  model: tune it again for the models you deploy.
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
