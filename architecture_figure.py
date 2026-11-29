"""Architecture figure -> results/fig3_architecture.png

System view of the proposed framework and its contrast with a federation that
mediates nothing: panel (a) draws the pairwise topology an IoT platform falls
into when D domain vocabularies are aligned directly, panel (b) draws the
framework as a system -- inputs, mediation layer, outputs -- with the four
mediation mechanisms annotated by the metrics actually measured in
results/mediation_results.csv.

Every number printed in the figure is read from the released ontologies or
from the reference run; nothing is typed into this script.
"""
import csv
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from mediation_approaches import load_domain
from run_experiments import (SCENARIOS, bridge_candidate_pairs,
                             maintainability_axioms)

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"

# Short display names for the shipped domain ontologies.
PRETTY = {"agriculture": "Agriculture", "automotive": "Automotive",
          "healthcare": "Healthcare", "industrial": "Industrial",
          "smart_city": "Smart City", "smart_home": "Smart Home",
          "supply_chain": "Supply Chain"}

LABELS = {"direct": "Direct lexical", "bridge": "Bridge (SOSA gate)",
          "vector": "TF-IDF cosine", "annotation": "Semantic annotation"}
COLORS = {"direct": "#9e9e9e", "bridge": "#1f77b4",
          "vector": "#ff7f0e", "annotation": "#2ca02c"}

INK = "#262626"
FILL_INPUT = "#eef3fa"
FILL_FRAME = "#f7f7f7"
FILL_OUTPUT = "#eef7ee"


def fmt2(value):
    """Two-decimal rounding that matches the manuscript (half-up, not banker's)."""
    return f"{Decimal(str(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}"


def box(ax, x, y, w, h, text, fc="white", ec="#666666", fs=5.6, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.18,rounding_size=0.5",
                                linewidth=0.5, edgecolor=ec, facecolor=fc,
                                mutation_scale=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, fontweight=weight, zorder=5, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, color=INK, style="-|>", lw=0.7, ls="-", alpha=1.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=6, linewidth=lw, color=color,
                                 linestyle=ls, alpha=alpha,
                                 shrinkA=0, shrinkB=0, zorder=3))


def load_metrics():
    rows = list(csv.DictReader(open(OUT / "mediation_results.csv",
                                    encoding="utf-8")))
    return {r["approach"]: r for r in rows}


def load_domains():
    files = sorted(p.stem for p in (BASE / "ontologies" / "domains").glob("*.ttl"))
    classes = {f: load_domain(f + ".ttl") for f in files}
    pairwise, one_to_one, anchored = maintainability_axioms(classes)
    in_anchor = bridge_candidate_pairs(classes)
    return classes, pairwise, one_to_one, anchored, in_anchor


def draw_pairwise(ax, classes, pairwise, one_to_one):
    ax.set_xlim(0, 21.6)
    ax.set_ylim(0, 30)
    ax.set_aspect("equal")
    ax.axis("off")

    names = [PRETTY[f] for f in classes]
    cx, cy, r = 10.8, 15.6, 7.4
    pts = []
    for i in range(len(names)):
        angle = math.pi / 2 + 2 * math.pi * i / len(names)
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))

    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                    lw=0.35, color="#b0b0b0", zorder=1)

    for (x, y), name in zip(pts, names):
        box(ax, x - 2.5, y - 0.8, 5.0, 1.6, name, fc="white",
            ec="#7a7a7a", fs=4.9)

    ax.text(10.8, 28.6, "(a)  Federation without mediation",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
    ax.text(cx, cy, f"{len(names) * (len(names) - 1) // 2}\npairwise\nmappings",
            ha="center", va="center", fontsize=4.8, color="#666666", zorder=6,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    ax.text(10.8, 4.6,
            f"{pairwise:,} candidate class pairs to score; up to {one_to_one:,}\n"
            "1:1 correspondences to maintain (measured surface)",
            ha="center", va="center", fontsize=5.2, color=INK)
    ax.text(10.8, 2.0,
            "transport layer (MQTT, CoAP, NGSI-LD)\ncarries payloads, not meaning:\n"
            "each new domain adds D-1 hand-tuned links",
            ha="center", va="center", fontsize=4.8, color="#666666")


def draw_framework(ax, classes, pairwise, one_to_one, anchored, in_anchor,
                   metrics):
    ax.set_xlim(0, 46.7)
    ax.set_ylim(0, 30)
    ax.set_aspect("equal")
    ax.axis("off")

    total_classes = sum(len(c) for c in classes.values())
    ax.text(23.35, 28.6, "(b)  Semantic mediation framework (this work)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=INK)
    ax.text(5.6, 27.7, "domain inputs", ha="center", va="center",
            fontsize=4.8, style="italic", color="#777777")
    ax.text(40.65, 27.7, "platform outputs", ha="center", va="center",
            fontsize=4.8, style="italic", color="#777777")

    # --- inputs
    box(ax, 0.8, 18.6, 9.6, 8.4,
        f"INPUT\n{len(classes)} domain ontologies\n"
        f"{total_classes} classes, bilingual\nlabels + definitions",
        fc=FILL_INPUT, ec="#5b84b1", fs=5.0)
    box(ax, 0.8, 10.4, 9.6, 7.0,
        "unmodified\nW3C SOSA core\n(Sensor, Observation,\nObservableProperty, ...)",
        fc=FILL_INPUT, ec="#5b84b1", fs=5.0)
    box(ax, 0.8, 2.6, 9.6, 6.6,
        "reference set\nskos:closeMatch\n(threshold tuning only)",
        fc=FILL_INPUT, ec="#5b84b1", fs=5.0)

    # --- mediation layer
    ax.add_patch(FancyBboxPatch((11.6, 2.2), 22.4, 25.0,
                                boxstyle="round,pad=0.2,rounding_size=0.6",
                                linewidth=0.7, edgecolor="#444444",
                                facecolor=FILL_FRAME, zorder=0))
    ax.text(22.8, 25.8, "MEDIATION LAYER", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=INK, zorder=2)
    ax.text(22.8, 24.9, "application layer, above MQTT / CoAP / NGSI-LD transport",
            ha="center", va="center", fontsize=4.6, style="italic",
            color="#777777", zorder=2)

    box(ax, 12.4, 19.6, 20.8, 4.4,
        "anchoring: every class subclassed to a SOSA term\n"
        f"-> {anchored:,} anchor axioms replace up to {one_to_one:,} maintained\n"
        f"pairwise correspondences ({pairwise:,} -> {in_anchor:,} candidates)",
        fc="white", ec="#444444", fs=4.6)

    mechanisms = ["bridge", "vector", "annotation", "direct"]
    for i, key in enumerate(mechanisms):
        row, col = divmod(i, 2)
        x = 12.4 + col * 10.6
        y = 12.4 - row * 4.6
        m = metrics[key]
        box(ax, x, y, 10.0, 3.8,
            f"{LABELS[key]}\nF1 {fmt2(m['f1'])}  |  "
            f"{float(m['overhead_pct_vs_direct']):,.0f} % of baseline",
            fc="white", ec=COLORS[key], fs=4.8)

    box(ax, 12.4, 3.2, 20.8, 3.6,
        "acceptance gate: best-match 1:1 above threshold t",
        fc="white", ec="#444444", fs=5.0)

    # --- outputs
    box(ax, 35.4, 20.6, 10.5, 6.6,
        "OUTPUT\ncorrespondence set\n(accepted mappings)",
        fc=FILL_OUTPUT, ec="#4a8c4a", fs=5.0)
    box(ax, 35.4, 12.4, 10.5, 6.6,
        "annotated payloads\nready for cross-domain\nfusion and querying",
        fc=FILL_OUTPUT, ec="#4a8c4a", fs=5.0)
    box(ax, 35.4, 3.6, 10.5, 7.4,
        f"evaluation artefacts\n{len(SCENARIOS)} scenarios, micro P/R/F1,\n"
        "overhead medians, error\nclasses (Table IV)",
        fc=FILL_OUTPUT, ec="#4a8c4a", fs=4.9)

    for y in (22.8, 13.9, 5.9):
        arrow(ax, 10.4, y, 11.6, min(y, 24.5))
    for y in (23.9, 15.7, 7.3):
        arrow(ax, 34.0, y, 35.4, y)
    arrow(ax, 22.8, 19.6, 22.8, 16.4, color="#444444")
    arrow(ax, 22.8, 7.8, 22.8, 6.8, color="#444444")

    # feedback: error analysis feeds mechanism / threshold choice
    arrow(ax, 40.6, 3.6, 40.6, 1.2, color="#888888", style="-")
    arrow(ax, 40.6, 1.2, 22.8, 1.2, color="#888888", style="-")
    arrow(ax, 22.8, 1.2, 22.8, 2.2, color="#888888")
    ax.text(31.7, 0.5, "error analysis -> mechanism and threshold choice",
            ha="center", va="center", fontsize=4.6, color="#777777")


def main():
    metrics = load_metrics()
    classes, pairwise, one_to_one, anchored, in_anchor = load_domains()

    fig = plt.figure(figsize=(7.2, 3.2))
    ax_a = fig.add_axes([0.005, 0.02, 0.30, 0.96])
    ax_b = fig.add_axes([0.335, 0.02, 0.66, 0.96])
    draw_pairwise(ax_a, classes, pairwise, one_to_one)
    draw_framework(ax_b, classes, pairwise, one_to_one, anchored, in_anchor,
                   metrics)
    fig.savefig(OUT / "fig3_architecture.png", dpi=300)
    print(f"Wrote {OUT / 'fig3_architecture.png'}")
    print(f"candidate_pairs={pairwise:,} max_1to1_axioms={one_to_one:,} "
          f"anchors={anchored:,} in_anchor_candidates={in_anchor:,}")


if __name__ == "__main__":
    main()
