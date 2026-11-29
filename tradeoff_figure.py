"""Accuracy-cost trade-off figure -> results/fig2_tradeoff.png

Reads results/mediation_results.csv, the released output of run_experiments.py,
and plots micro F1 against measured overhead (log scale); marker style encodes
the structural maintenance surface (60 bridge anchors vs up to 174 maintained
pairwise 1:1 correspondences).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"
LABELS = {"direct": "Direct Mapping", "bridge": "Bridge (SOSA)",
          "vector": "TF-IDF Cosine", "annotation": "Semantic Annotation"}


def main():
    rows = list(csv.DictReader(open(OUT / "mediation_results.csv",
                                    encoding="utf-8")))
    colors = {"direct": "tab:gray", "bridge": "tab:blue",
              "vector": "tab:orange", "annotation": "tab:green"}
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for row in rows:
        approach = row["approach"]
        axioms = int(row["maintained_axioms_federation"])
        anchored = approach == "bridge"
        suffix = f"{axioms:,} anchors" if anchored else f"\u2264{axioms:,} axioms"
        ax.plot(float(row["f1"]), float(row["overhead_pct_vs_direct"]),
                marker="s" if anchored else "o", ms=6, lw=1.0, ls=":",
                color=colors[approach],
                label=f"{LABELS[approach]} ({suffix})")
    ax.set_yscale("log")
    ax.set_xlabel("micro F1", fontsize=8)
    ax.set_ylabel("overhead (% of baseline, log)", fontsize=8)
    ax.set_xlim(0.05, 0.95)
    ax.grid(alpha=0.3, which="both")
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=5.6, loc="lower left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_tradeoff.png", dpi=300, bbox_inches="tight")
    print(f"Wrote {OUT / 'fig2_tradeoff.png'}")


if __name__ == "__main__":
    main()
