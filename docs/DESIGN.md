# Design decisions

Each section gives the problem, the choice, and what it costs.

## 1. How confident is a free-text answer?

A multiple-choice answer has one token to read a probability from. A sentence has many.
`evals/report.py` compares these signals on the same questions:

- **Mean token probability:** the geometric mean over the answer. No extra calls.
- **Minimum token probability:** the weakest token. One bad word is enough to escalate, but
  long answers nearly always contain an unlikely word that does not matter.
- **First 5 or 20 tokens:** the same mean on a prefix, which would allow deciding earlier.
- **Agreement:** ask four more times at temperature 0.7 and count matching answers. Costs four
  extra small-model calls.
- **Trained classifier:** logistic regression on the signals above, fitted on the tuning half.
- **Question length only:** a baseline that never looks at the answer.

**Result.** The mean was the best general choice. Agreement did worse on TriviaQA (AUROC 0.720 against
0.806) and cost five times as many calls. The classifier won only on GSM8K. All signals share a limit:
they predict whether the small model is wrong, not whether the large model would be right. Routing needs
the second. A better router would be trained on that directly.

**A measurement bug worth knowing about.** The first run saved log-probabilities rounded to four
decimals. That made 87% of the 3B model's ARC answers tie at exactly 1.0, so the router could not rank
them and a 30% threshold escalated 12.5%. The mismatch gave it away. ARC and MMLU were collected again at
full precision. Some ties remain because the model server works in 32-bit numbers.

The gateway uses the mean by default. `CONFIDENCE_SIGNAL=min` switches it.

If a provider returns no log-probabilities, confidence is unknown and the request escalates.

## 2. Streaming or escalation?

Text the user has read cannot be taken back. The small model's answer is therefore held until it is
scored. If it passes, it is sent. If not, the large model's answer is streamed as it arrives.

The cost is that the first word appears only when the small model has finished. `HOLD_TOKENS=N`
scores the first N tokens instead and streams the rest. It shows text sooner and stops paying for
answers it will reject. For long answers the data argues against it: on GSM8K the first 5 or 20 tokens
predicted correctness no better than a coin flip (0.526 and 0.525, against 0.720 for the whole answer). Also, a provider failure after token N can no longer be
hidden by failing over.

## 3. When does routing save money?

Every question pays for the small model. Escalated ones also pay for the large one. With average
costs `S` and `L` per question, routing is cheaper than the large model alone when

    S + e * L < L      so      e < 1 - S / L

where `e` is the escalation rate. `results.json` reports this break-even rate per dataset from
measured token counts. It was 83% to 88%, far above the 24% to 30% actually escalated. Money is rarely
the tight limit. Latency is: every escalated user waits for
both models.

The formula assumes escalated questions cost the same as the average one. The measured savings in
the results table do not assume that.

## 4. What happens when a provider fails?

| Failure | Result |
|---|---|
| Small model down | The large model answers. Costs more, works. |
| Large model down after an escalation | The small answer is returned and logged as `large_failed`. |
| Large model dies after its text was shown | The stream ends with an error. Two answers are never mixed. |
| Both down | A clean 502. |

Timeouts, connection errors, 429s and 5xx errors are retried once with backoff, but only before any
text has arrived. After three failures in a row a circuit breaker skips the provider for 30 seconds,
so requests do not all wait for the same timeout.

**A bug the outage test found.** The breaker originally refused a provider for the full 30 seconds
no matter what. If the small model had just recovered when the large one went down, the gateway
returned errors although a healthy model was available. Now the breaker only skips a provider when
there is something else to try.

**Three problems only the live deployment showed.** Local fake models had hidden all of them.

- Some models always write hidden reasoning first, and it counts against the token limit. The small
  model could spend its whole limit thinking and return nothing. An empty answer escalates, and hidden
  tokens never count toward confidence.
- Free models are often rate limited, so the large model has free backups.
- A queued request kept sending keep-alive lines, which reset the HTTP read timeout, so it never timed
  out. Timeouts now measure progress on the answer, not network activity.

## 5. Caching

Only exact repeats are cached: same caller, messages, token limit, and temperature 0. Semantic
caching is left out, because two similar questions can need different answers and its error rate has
not been measured. Degraded answers are not cached.

## 6. The spending cap

The worst possible cost of a request is reserved before it starts and corrected when it ends.
Checking the total only afterwards would let parallel requests pass the cap together. Prompt tokens
are bounded by counting bytes, since a token is at least one byte.

The counter restarts from the request log. On a host with a temporary disk, a restart resets it, so
also set a credit limit on the provider key.

## 7. What was left out

- **No database server.** One process and SQLite are enough. Rate limits, budget and cache live in
  memory, so running several copies would need a shared store such as Redis.
- **No dashboard framework.** The page is one TypeScript file.
- **No stored prompts.** The log holds counts, costs, times and routes only.
