"""Threshold sensitivity analysis -> results/sensitivity.csv + fig1_sensitivity.png

For each approach and each acceptance threshold, computes micro precision,
recall and F1 over the five scenarios against the ground-truth alignment.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mediation_approaches import (BASE, TfidfMatcher, load_domain,
                                  load_ground_truth, propose_mappings)
from run_experiments import SCENARIOS, THRESHOLDS

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def metrics_at(approach, threshold, domains, gold, matcher):
    tp = fp = total_gold = 0
    for _, file_a, file_b in SCENARIOS:
        iris = {next(iter(domains[f].values())).uri.split("#")[0]
                for f in (file_a, file_b)}
        gold_here = {p for p in gold
                     if {u.split("#")[0] for u in p} == iris}
        proposed = propose_mappings(domains[file_a], domains[file_b],
                                    approach, threshold, matcher=matcher)
        hits = sum(1 for p in proposed if p in gold_here)
        tp += hits
        fp += len(proposed) - hits
        total_gold += len(gold_here)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / total_gold if total_gold else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return precision, recall, f1


def main():
    gold = load_ground_truth()
    files = sorted(p.name for p in (BASE / "domains").glob("*.ttl"))
    domains = {f: load_domain(f) for f in files}
    matcher = TfidfMatcher(domains)

    rows = []
    curves = {}
    for approach in ["direct", "bridge", "vector", "annotation"]:
        curves[approach] = []
        for thr in THRESHOLDS:
            p, r, f = metrics_at(approach, thr, domains, gold, matcher)
            rows.append({"approach": approach, "threshold": thr,
                         "precision": round(p, 4), "recall": round(r, 4),
                         "f1": round(f, 4)})
            curves[approach].append((thr, p, r, f))

    with open(OUT / "sensitivity.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    styles = {"direct": ("Direct Mapping", "tab:gray"),
              "bridge": ("Bridge Ontology (SOSA)", "tab:blue"),
              "vector": ("TF-IDF Cosine", "tab:orange"),
              "annotation": ("Semantic Annotation", "tab:green")}
    for ax, (metric, idx) in zip(axes,
                                 [("Precision", 1), ("Recall", 2), ("F1", 3)]):
        for approach, (label, color) in styles.items():
            xs = [c[0] for c in curves[approach]]
            ys = [c[idx] for c in curves[approach]]
            ax.plot(xs, ys, marker="o", ms=2.5, lw=1.1, color=color,
                    label=label)
        ax.set_title(metric, fontsize=8)
        ax.set_xlabel("acceptance threshold", fontsize=7)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel("score", fontsize=7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6.5,
               frameon=False, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    fig.savefig(OUT / "fig1_sensitivity.png", dpi=300,
                bbox_inches="tight")
    print(f"Wrote {OUT / 'sensitivity.csv'} and fig1_sensitivity.png")
    for approach in curves:
        best = max(curves[approach], key=lambda c: c[3])
        print(f"{approach}: best F1 {best[3]:.3f} at threshold {best[0]}")


if __name__ == "__main__":
    main()
