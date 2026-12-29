"""Turn the saved answers into the results table, the chart and results.json.

    uv run python -m evals.report

Needs no model and no network. The rules below were fixed before looking at results:
- Questions are split in half by a hash of their id: one half tunes, the other tests.
- The threshold is the one that escalates 30% of the tuning half.
- Every number in the table comes from the test half.
"""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from evals.collect import DATA, load
from evals.grading import normalize

ROOT = Path(__file__).parent.parent
TARGET = 0.30
PAIRS = [("1.5b", "7b"), ("3b", "7b")]
PRIMARY = "1.5b->7b"
DATASETS = ["arc", "mmlu", "triviaqa", "gsm8k"]
FREE_TEXT = ["triviaqa", "gsm8k"]
# OpenRouter list prices in USD per million tokens (input, output), read 2026-12-29, for
# liquid/lfm-3-1.7b and z-ai/glm-5.3. Qwen2.5 ran locally for free, so cost here means
# "the measured token counts at these prices", not money that was spent.
PRICES = {"small": (0.08, 0.20), "large": (0.45, 2.00)}
RNG_SEED = 4650


def is_tune(question_id: str) -> bool:
    return hashlib.sha256(question_id.encode()).digest()[0] % 2 == 0


def mean_prob(lp):
    return math.exp(sum(lp) / len(lp)) if lp else 0.0


def features(row, question):
    lp = row["logprobs"] or [-20.0]
    return [sum(lp) / len(lp), min(lp), sum(lp[:5]) / len(lp[:5]), math.log(len(lp)),
            math.log(len(question["prompt"]))]  # fmt: skip


def fit_logistic(x, y, steps=2000, rate=0.3, l2=0.01):
    """Plain logistic regression by gradient descent. Returns a scoring function."""
    mean, std = x.mean(0), x.std(0) + 1e-9
    z = np.c_[(x - mean) / std, np.ones(len(x))]
    w = np.zeros(z.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-z @ w))
        w -= rate * (z.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0])
    return lambda new: 1 / (1 + np.exp(-np.c_[(new - mean) / std, np.ones(len(new))] @ w))


def auroc(score, correct):
    right, wrong = score[correct], score[~correct]
    if not len(right) or not len(wrong):
        return None
    diff = right[:, None] - wrong[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def cost(rows, prices):
    return np.array(
        [(r["prompt_tokens"] * prices[0] + r["completion_tokens"] * prices[1]) / 1e6 for r in rows]
    )


def signals(small, questions, tune, resamples):
    """Every candidate confidence score. Higher means more trusted."""
    lps = [r["logprobs"] for r in small]
    correct = np.array([r["correct"] for r in small])
    out = {
        "mean probability": np.array([mean_prob(lp) for lp in lps]),
        "minimum probability": np.array([math.exp(min(lp)) if lp else 0.0 for lp in lps]),
        "first 5 tokens": np.array([mean_prob(lp[:5]) for lp in lps]),
        "first 20 tokens": np.array([mean_prob(lp[:20]) for lp in lps]),
        "question length only": np.array([-float(len(q["prompt"])) for q in questions]),
    }
    x = np.array([features(r, q) for r, q in zip(small, questions)])
    out["trained classifier"] = fit_logistic(x[tune], correct[tune].astype(float))(x)
    if resamples and all(len(resamples.get(r["id"], [])) == 4 for r in small):
        agree = []
        for r in small:
            others = resamples.get(r["id"], [])
            agree.append(sum(normalize(t) == normalize(r["text"]) for t in others) / 4)
        out["agreement of 4 samples"] = np.array(agree)
    return out, correct


def evaluate(score, correct_s, correct_l, cost_s, cost_l, tune, rng):
    """Choose the threshold on the tuning half, then measure on the test half."""
    test = ~tune
    threshold = float(np.quantile(score[tune], TARGET))
    up = score[test] < threshold
    s, l = correct_s[test].astype(float), correct_l[test].astype(float)
    routed = np.where(up, l, s)
    rate = up.mean()
    # Paired bootstrap: resample questions, recompute the gain over random each time.
    picks = rng.integers(0, len(s), (4000, len(s)))
    b_rate = up[picks].mean(1)
    b_random = (1 - b_rate) * s[picks].mean(1) + b_rate * l[picks].mean(1)
    gain = routed[picks].mean(1) - b_random
    routed_cost = cost_s[test].sum() + cost_l[test][up].sum()
    return {
        "n_test": int(test.sum()),
        "threshold": threshold,
        "escalated": float(rate),
        "small_only": float(s.mean()),
        "large_only": float(l.mean()),
        "routed": float(routed.mean()),
        "random": float((1 - rate) * s.mean() + rate * l.mean()),
        "gain": float(routed.mean() - ((1 - rate) * s.mean() + rate * l.mean())),
        "gain_ci95": [float(v) for v in np.quantile(gain, [0.025, 0.975])],
        "cost_saved": float(1 - routed_cost / cost_l[test].sum()),
        "break_even_escalation": float(1 - cost_s[test].sum() / cost_l[test].sum()),
        "auroc": auroc(score[test], correct_s[test]),
    }


def curve(score, correct_s, correct_l, cost_s, cost_l, tune):
    """Test accuracy and cost at thresholds taken from the tuning half."""
    test, points = ~tune, []
    s, l = correct_s[test], correct_l[test]
    for target in np.linspace(0, 1, 21):
        cut = np.quantile(score[tune], target) if target < 1 else np.inf
        up = score[test] < (cut if target > 0 else -np.inf)
        total = cost_s[test].sum() + cost_l[test][up].sum()
        points.append((float(total / cost_l[test].sum()), float(np.where(up, l, s).mean())))
    return points


def analyse():
    questions = {q["id"]: q for q in load(DATA / "questions.jsonl")}
    answers, resamples = {}, {}
    for size in ("1.5b", "3b", "7b"):
        rows = load(DATA / f"answers-{size}.jsonl")
        answers[size] = {r["id"]: r for r in rows if r["sample"] == 0}
        for r in rows:
            if r["sample"]:
                resamples.setdefault(size, {}).setdefault(r["id"], []).append(r["text"])
    rng = np.random.default_rng(RNG_SEED)
    results = {"target_escalation": TARGET, "prices": PRICES, "pairs": {}}
    for a, b in PAIRS:
        pair, pooled = {}, []
        for name in DATASETS:
            ids = [i for i, q in questions.items() if q["dataset"] == name]
            missing = sum(i not in answers[a] or i not in answers[b] for i in ids)
            if missing:
                print(f"skipping {a}->{b} {name}: {missing} of {len(ids)} answers missing")
                continue
            small, large = [answers[a][i] for i in ids], [answers[b][i] for i in ids]
            tune = np.array([is_tune(i) for i in ids])
            extra = resamples.get(a) if name == "triviaqa" else None
            scores, correct_s = signals(small, [questions[i] for i in ids], tune, extra)
            correct_l = np.array([r["correct"] for r in large])
            args = (
                correct_s,
                correct_l,
                cost(small, PRICES["small"]),
                cost(large, PRICES["large"]),
            )
            pair[name] = {
                "signals": {k: evaluate(v, *args, tune, rng) for k, v in scores.items()},
                "curve": curve(scores["mean probability"], *args, tune),
                "cut_off_answers": {
                    a: sum(r["finish_reason"] == "length" for r in small),
                    b: sum(r["finish_reason"] == "length" for r in large),
                },
            }
            pooled.append((name, scores["mean probability"], *args, tune))
        if len(pooled) == len(DATASETS):
            joined = [np.concatenate(col) for col in list(zip(*pooled))[1:]]
            one = evaluate(*joined, rng)
            names = np.concatenate([[p[0]] * len(p[1]) for p in pooled])
            test = ~joined[-1]
            one["escalated_by_dataset"] = {
                n: float((joined[0][test & (names == n)] < one["threshold"]).mean())
                for n in DATASETS
            }
            pair["one threshold for everything"] = one
        if pair:
            results["pairs"][f"{a}->{b}"] = pair
    return results


def pct(x):
    return f"{100 * x:.1f}%"


def table(results):
    lines = [
        "| Small → large | Dataset | Small alone | Large alone | Escalated | **Routed** "
        + "| Random | Gain over random (95% CI) | Cost saved |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pair, data in results["pairs"].items():
        for name in DATASETS:
            if name not in data:
                continue
            r = data[name]["signals"]["mean probability"]
            lo, hi = r["gain_ci95"]
            lines.append(
                f"| {pair.replace('->', ' → ').upper()} | {name} | {pct(r['small_only'])} | "
                f"{pct(r['large_only'])} | {pct(r['escalated'])} | **{pct(r['routed'])}** | "
                f"{pct(r['random'])} | {100 * r['gain']:+.1f} pts ({100 * lo:+.1f} to "
                f"{100 * hi:+.1f}) | {pct(r['cost_saved'])} |"
            )
    return "\n".join(lines)


def signal_table(results):
    pair = results["pairs"].get(PRIMARY, {})
    names = [n for n in DATASETS if n in pair]
    keys = list(dict.fromkeys(k for n in names for k in pair[n]["signals"]))
    lines = ["| Signal | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key in keys:
        cells = []
        for n in names:
            r = pair[n]["signals"].get(key)
            cells.append(f"{r['auroc']:.3f}" if r and r["auroc"] is not None else "–")
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def draw(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "svg.hashsalt": "gateway"})
    ink, soft, grid, blue = "#191919", "#666666", "#e6e6e6", "#257de0"
    data = results["pairs"][PRIMARY]
    names = [n for n in DATASETS if n in data]
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.5), squeeze=False)
    titles = {"arc": "ARC", "mmlu": "MMLU", "triviaqa": "TriviaQA", "gsm8k": "GSM8K"}
    for ax, name in zip(axes[0], names):
        points = np.array(data[name]["curve"]) * 100
        r = data[name]["signals"]["mean probability"]
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.plot(points[[0, -1], 0], points[[0, -1], 1], color=soft, linewidth=1.5, dashes=(4, 3),
                label="Random escalation")  # fmt: skip
        ax.plot(points[:, 0], points[:, 1], color=blue, linewidth=2, label="Routed by confidence")
        ax.plot(100 * (1 - r["cost_saved"]), 100 * r["routed"], "o", color=blue, markersize=9,
                markeredgecolor="white", markeredgewidth=2, label="Threshold used in the table")  # fmt: skip
        ax.plot(100, 100 * r["large_only"], "s", color=ink, markersize=7, markeredgecolor="white",
                markeredgewidth=1.5, label="Large model only")  # fmt: skip
        ax.set_title(titles[name], loc="left", color=ink, fontsize=11, fontweight="bold")
        ax.set_xlabel("Cost, % of large model only", color=soft, fontsize=9)
        ax.tick_params(colors=soft, labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0][0].set_ylabel("Test accuracy, %", color=soft, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, facecolor="white", metadata={"Date": None})
    fig.savefig(path.with_suffix(".png"), facecolor="white", dpi=130)


def fill_readme(results):
    path = ROOT / "README.md"
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    for tag, content in {"results": table(results), "signals": signal_table(results)}.items():
        block = f"<!-- {tag}:start -->\n{content}\n<!-- {tag}:end -->"
        text = re.sub(
            f"<!-- {tag}:start -->.*?<!-- {tag}:end -->",
            lambda _, b=block: b,
            text,
            flags=re.DOTALL,
        )
    path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    found = analyse()
    out = ROOT / "evals" / "results.json"
    out.write_text(json.dumps(found, indent=1), encoding="utf-8", newline="\n")
    print(table(found), "\n")
    print(signal_table(found))
    if PRIMARY in found["pairs"]:
        draw(found, ROOT / "evals" / "curve.svg")
        for name, r in found["pairs"].items():
            if "one threshold for everything" in r:
                print(name, "one threshold:", json.dumps(r["one threshold for everything"]))
    fill_readme(found)
