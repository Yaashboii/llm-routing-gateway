import csv

PATH = "extracted/main_500_final/%s/mlx_Qwen_Qwen2.5-%s-Instruct/normal.csv"


def load(dataset, model):
    with open(PATH % (dataset, model), encoding="utf-8") as f:
        return {(r["question_id"], r["sample_id"]): r for r in csv.DictReader(f)}


for dataset in ("arc_challenge", "mmlu"):
    large = load(dataset, "7B")
    for name in ("1.5B", "3B"):
        small = load(dataset, name)
        keys = [k for k in small if k in large]
        n = len(keys)
        s = {k: float(small[k]["score"]) for k in keys}
        l = {k: float(large[k]["score"]) for k in keys}
        # A reply that could not be parsed counts as zero confidence.
        p = {
            k: 0.0 if small[k]["parse_failed"] == "True" else float(small[k]["p_chosen"] or 0)
            for k in keys
        }
        right = [p[k] for k in keys if s[k]]
        wrong = [p[k] for k in keys if not s[k]]
        auroc = sum((x > y) + 0.5 * (x == y) for x in right for y in wrong) / (
            len(right) * len(wrong)
        )
        acc_s, acc_l = sum(s.values()) / n, sum(l.values()) / n
        print(dataset, name, f"small={acc_s:.3f} 7B={acc_l:.3f} AUROC={auroc:.3f}")
        order = sorted(keys, key=lambda k: p[k])
        for frac in (0.2, 0.3, 0.4, 0.5, 0.6):
            escalated = set(order[: int(frac * n)])
            routed = sum(l[k] if k in escalated else s[k] for k in keys) / n
            random_acc = (1 - frac) * acc_s + frac * acc_l
            print(f"  escalate {frac:.0%}: routed={routed:.3f} random={random_acc:.3f}")
