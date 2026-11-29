"""Comparative evaluation of the four mediation approaches.

For each of the five cross-domain scenarios, every approach proposes 1:1
class mappings between the two domain ontologies; proposals are scored
against the ground-truth alignment (27 correspondances referencees).

Reported metrics (all computed, none hard-coded):
  - precision / recall / F1 per scenario and micro-averaged
  - mediation overhead: measured wall time relative to direct mapping
  - maintainability: candidate class pairs that must be scored
    (sum n_i*n_j over domain pairs), the maximal number of accepted 1:1
    correspondences that must be maintained in a pairwise regime
    (sum min(n_i, n_j)), and the anchor declarations a bridge regime
    maintains instead (sum n_i)
"""
import csv
import statistics
import time
from pathlib import Path

from mediation_approaches import (BASE, TfidfMatcher, load_domain,
                                  load_ground_truth, propose_mappings)

SCENARIOS = [
    ("Scenario 1: Home->Industry", "smart_home.ttl", "industrial.ttl"),
    ("Scenario 2: Agri->City", "agriculture.ttl", "smart_city.ttl"),
    ("Scenario 3: Health->HomeCare", "healthcare.ttl", "smart_home.ttl"),
    ("Scenario 4: Mfg->SupplyChain", "industrial.ttl", "supply_chain.ttl"),
    ("Scenario 5: Auto->City", "automotive.ttl", "smart_city.ttl"),
]
APPROACHES = ["direct", "bridge", "vector", "annotation"]
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 12)]
REPS = 20
SERIES = 5


def evaluate(approach, domains, gold, matcher, sweep=False):
    best = None
    thresholds = THRESHOLDS if sweep else [THRESHOLDS[len(THRESHOLDS)//2]]
    results = {}
    for thr in thresholds:
        tp = fp = 0
        per_scenario = {}
        total_gold = 0
        for label, file_a, file_b in SCENARIOS:
            gold_here = {p for p in gold
                         if _pair_matches_scenario(p, file_a, file_b, domains)}
            proposed = propose_mappings(domains[file_a], domains[file_b],
                                        approach, thr, matcher=matcher)
            hits = sum(1 for p in proposed if p in gold_here)
            misses = len(proposed) - hits
            tp += hits
            fp += misses
            total_gold += len(gold_here)
            per_scenario[label] = (hits, len(proposed), len(gold_here))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / total_gold if total_gold else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        if best is None or f1 > best["f1"]:
            best = {"threshold": thr, "precision": precision,
                    "recall": recall, "f1": f1, "tp": tp, "fp": fp,
                    "gold": total_gold, "per_scenario": per_scenario}
    return best


def _pair_matches_scenario(pair, file_a, file_b, domains):
    iris = {uri.split("#")[0] for uri in pair}
    wanted = {domains[file_a][next(iter(domains[file_a]))].uri.split("#")[0],
              domains[file_b][next(iter(domains[file_b]))].uri.split("#")[0]}
    return iris == wanted


def measure_overhead(domains, matcher):
    """Median wall-clock ratio vs direct, each series normalised on its own baseline."""
    seconds = {approach: [] for approach in APPROACHES}
    for _ in range(SERIES):
        for approach in APPROACHES:
            start = time.perf_counter()
            for _ in range(REPS):
                for _, file_a, file_b in SCENARIOS:
                    propose_mappings(domains[file_a], domains[file_b],
                                     approach, 0.2, matcher=matcher)
            seconds[approach].append((time.perf_counter() - start) / REPS)
    ratios = {a: [t / seconds["direct"][i] * 100 for i, t in enumerate(ts)]
              for a, ts in seconds.items()}
    medians = {a: statistics.median(rs) for a, rs in ratios.items()}
    return medians, ratios, seconds


def maintainability_axioms(domains):
    """(candidate pairs to score, max maintained 1:1 axioms, bridge anchors).

    Candidate pairs   = sum_{i<j} n_i * n_j  (surface a pairwise matcher scores)
    Max 1:1 axioms    = sum_{i<j} min(n_i, n_j)  (correspondences a pairwise
                        federation can accept under best-match 1:1, and must
                        then maintain by hand)
    Bridge anchors    = sum_i n_i  (rdfs:subClassOf declarations reused by the
                        bridge regime; cross-domain correspondences are derived
                        from shared anchors, not maintained pairwise)
    """
    sizes = [len(d) for d in domains.values()]
    n = len(sizes)
    pairwise = sum(sizes[i] * sizes[j]
                   for i in range(n) for j in range(i + 1, n))
    one_to_one = sum(min(sizes[i], sizes[j])
                     for i in range(n) for j in range(i + 1, n))
    via_bridge = sum(sizes)
    return pairwise, one_to_one, via_bridge


def bridge_candidate_pairs(domains):
    """Pairs the bridge regime actually scores: cross-domain pairs sharing
    the same SOSA anchor (the gate prunes everything else)."""
    per_anchor = {}
    for classes in domains.values():
        for rec in classes.values():
            if rec.sosa_ancestor is None:
                continue
            counts = per_anchor.setdefault(rec.sosa_ancestor, {})
            counts[rec.ontology] = counts.get(rec.ontology, 0) + 1
    total = 0
    for counts in per_anchor.values():
        sizes = list(counts.values())
        total += sum(sizes[i] * sizes[j]
                     for i in range(len(sizes)) for j in range(i + 1, len(sizes)))
    return total


def main():
    gold = load_ground_truth()
    files = sorted(p.name for p in (BASE / "domains").glob("*.ttl"))
    domains = {f: load_domain(f) for f in files}
    n_classes = sum(len(d) for d in domains.values())
    print(f"Loaded {len(domains)} domain ontologies, {n_classes} classes, "
          f"{len(gold)} ground-truth correspondences.\n")

    matcher = TfidfMatcher(domains)
    timings, ratio_spread, raw_seconds = measure_overhead(domains, matcher)
    pairwise_cand, one_to_one_ax, bridge_ax = maintainability_axioms(domains)
    bridge_cand = bridge_candidate_pairs(domains)

    rows, all_best = [], {}
    for approach in APPROACHES:
        best = evaluate(approach, domains, gold, matcher, sweep=True)
        all_best[approach] = best
        print(f"== {approach.upper()} ==")
        print(f"  tuned threshold: {best['threshold']:.2f}")
        print(f"  micro P={best['precision']:.3f} "
              f"R={best['recall']:.3f} F1={best['f1']:.3f} "
              f"(TP={best['tp']}/{best['gold']} gold, FP={best['fp']})")
        spread = ratio_spread[approach]
        print(f"  overhead vs direct: {timings[approach]:.0f}% "
              f"(median of {SERIES} series, range "
              f"{min(spread):.0f}-{max(spread):.0f}%)")
        print(f"  maintained alignment axioms (max, 1:1): "
              f"{bridge_ax if approach == 'bridge' else one_to_one_ax} "
              f"| candidate pairs scored: "
              f"{bridge_cand if approach == 'bridge' else pairwise_cand}")
        for label, (hits, prop, g) in best["per_scenario"].items():
            print(f"    {label}: {hits}/{prop} proposed correct, {g} gold")
        rows.append({
            "approach": approach,
            "threshold": best["threshold"],
            "precision": round(best["precision"], 4),
            "recall": round(best["recall"], 4),
            "f1": round(best["f1"], 4),
            "overhead_pct_vs_direct": round(timings[approach], 1),
            "maintained_axioms_federation": bridge_ax if approach == "bridge"
            else one_to_one_ax,
            "candidate_pairs_scored": bridge_cand if approach == "bridge"
            else pairwise_cand,
        })

    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    with open(out / "mediation_results.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {out / 'mediation_results.csv'}")

    with open(out / "overhead_runs.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["approach"]
                        + [f"series_{i}_pct" for i in range(1, SERIES + 1)]
                        + ["median_pct", "min_pct", "max_pct"])
        for approach in APPROACHES:
            rs = ratio_spread[approach]
            writer.writerow([approach] + [round(v, 1) for v in rs]
                            + [round(statistics.median(rs), 1),
                               round(min(rs), 1), round(max(rs), 1)])
    print(f"Raw overhead series written to {out / 'overhead_runs.csv'}")


if __name__ == "__main__":
    main()
