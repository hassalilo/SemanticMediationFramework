"""Paired bootstrap confidence intervals over the 27 reference correspondences.

Answers the statistical-significance question raised during review: with 27
reference pairs, are the recall gaps between bridge, TF-IDF and annotation
separable? For each approach the per-pair outcome (recovered / not) is read
from results/error_analysis.csv; 10 000 paired resamples of the 27 pairs give
percentile 95% CIs for each recall and for each paired recall difference, and
exact McNemar tests quantify the discordance between approach pairs.

Deterministic: fixed seed, no wall-clock involved.
Output: results/bootstrap_ci.csv
"""
import csv
import random
from itertools import combinations
from pathlib import Path

APPROACHES = ["direct", "bridge", "vector", "annotation"]
B = 10_000
SEED = 20261105

OUT = Path(__file__).resolve().parent / "results"


def load_recovered():
    rows = list(csv.DictReader(open(OUT / "error_analysis.csv",
                                    encoding="utf-8")))
    return {a: [1 if r[a] == "recovered" else 0 for r in rows]
            for a in APPROACHES}


def mcnemar_exact(x, y):
    """Exact binomial McNemar on paired binary outcomes."""
    b = sum(1 for xi, yi in zip(x, y) if xi == 1 and yi == 0)
    c = sum(1 for xi, yi in zip(x, y) if xi == 0 and yi == 1)
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(p, 1.0), b, c


def comb(n, k):
    from math import comb as _c
    return _c(n, k)


def percentile(values, q):
    values = sorted(values)
    idx = q * (len(values) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(values) - 1)
    frac = idx - lo
    return values[lo] * (1 - frac) + values[hi] * frac


def main():
    rec = load_recovered()
    n = len(rec["bridge"])
    rng = random.Random(SEED)

    draws = {a: [] for a in APPROACHES}
    diffs = {f"{a}-{b}": [] for a, b in combinations(APPROACHES, 2)}
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        means = {a: sum(rec[a][i] for i in idx) / n for a in APPROACHES}
        for a in APPROACHES:
            draws[a].append(means[a])
        for a, b in combinations(APPROACHES, 2):
            diffs[f"{a}-{b}"].append(means[a] - means[b])

    rows = []
    for a in APPROACHES:
        est = sum(rec[a]) / n
        rows.append({"quantity": f"recall_{a}", "estimate": round(est, 4),
                     "ci95_low": round(percentile(draws[a], 0.025), 4),
                     "ci95_high": round(percentile(draws[a], 0.975), 4)})
    for key, vals in diffs.items():
        a, b = key.split("-")
        est = sum(rec[a]) / n - sum(rec[b]) / n
        rows.append({"quantity": f"recall_diff_{key}",
                     "estimate": round(est, 4),
                     "ci95_low": round(percentile(vals, 0.025), 4),
                     "ci95_high": round(percentile(vals, 0.975), 4)})
    for a, b in combinations(APPROACHES, 2):
        p, disc_ab, disc_ba = mcnemar_exact(rec[a], rec[b])
        print(f"mcnemar {a}-{b}: p={p:.4f} (discordant {disc_ab}/{disc_ba})")

    with open(OUT / "bootstrap_ci.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["quantity", "estimate",
                                           "ci95_low", "ci95_high"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['quantity']:28s} {r['estimate']:7.4f} "
              f"[{r['ci95_low']:7.4f}, {r['ci95_high']:7.4f}]")
    print(f"Wrote {OUT / 'bootstrap_ci.csv'}")


if __name__ == "__main__":
    main()
