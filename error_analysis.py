"""Which reference correspondences each approach recovers, and why the rest fail.

Re-uses the exact scoring path of run_experiments (same features, same tuned
threshold, same 1:1 greedy dedup) and classifies every gold pair as:
  recovered        the pair is in the accepted mapping
  anchor_mismatch  the two classes hang from different SOSA primitives
  no_candidate     the source class has no gated candidate at all
  outranked        the gold target lost to a higher-scoring competitor
  below_threshold  gold target was the best candidate but scored under threshold
  conflict_1to1    above threshold, but the greedy 1:1 dedup dropped the pair

Writes results/error_analysis.csv and prints a per-cause tally.
"""
import csv
from pathlib import Path

from mediation_approaches import (BASE, TfidfMatcher, _features, fuzzy_dice,
                                  load_domain, load_ground_truth,
                                  propose_mappings)
from run_experiments import SCENARIOS, evaluate

OUT = Path(__file__).resolve().parent / "results"
APPROACHES = ["direct", "bridge", "vector", "annotation"]


def score(a, b, approach, matcher):
    if approach == "vector":
        return matcher.similarity(a, b)
    return fuzzy_dice(_features(a, approach), _features(b, approach))


def rank_source(a, classes_b, approach, matcher):
    best, best_sim = None, 0.0
    for b in classes_b.values():
        if approach == "bridge" and b.sosa_ancestor != a.sosa_ancestor:
            continue
        sim = score(a, b, approach, matcher)
        if sim > best_sim:
            best, best_sim = b, sim
    return best, best_sim


def classify(pair, domains, approach, threshold, matcher, accepted):
    uri_a, uri_b = sorted(pair)
    for _, file_a, file_b in SCENARIOS:
        for src_f, dst_f, src, dst in ((file_a, file_b, uri_a, uri_b),
                                       (file_a, file_b, uri_b, uri_a)):
            if src not in domains[src_f] or dst not in domains[dst_f]:
                continue
            a, classes_b = domains[src_f][src], domains[dst_f]
            gold = classes_b[dst]
            if frozenset((src, dst)) in accepted:
                return "recovered", score(a, gold, approach, matcher), None
            if approach == "bridge" and gold.sosa_ancestor != a.sosa_ancestor:
                return "anchor_mismatch", 0.0, None
            best, best_sim = rank_source(a, classes_b, approach, matcher)
            if best is None:
                return "no_candidate", 0.0, None
            if best.uri != gold.uri:
                return "outranked", best_sim, best
            if best_sim < threshold:
                return "below_threshold", best_sim, None
            return "conflict_1to1", best_sim, None
    return "not_in_scenario", 0.0, None


def main():
    gold = load_ground_truth()
    files = sorted(p.name for p in (BASE / "domains").glob("*.ttl"))
    domains = {f: load_domain(f) for f in files}
    matcher = TfidfMatcher(domains)

    tuned, accepted = {}, {}
    for approach in APPROACHES:
        best = evaluate(approach, domains, gold, matcher, sweep=True)
        tuned[approach] = best["threshold"]
        acc = set()
        for _, file_a, file_b in SCENARIOS:
            acc |= set(propose_mappings(domains[file_a], domains[file_b],
                                        approach, best["threshold"],
                                        matcher=matcher))
        accepted[approach] = acc

    fields = ["class_a", "anchor_a", "class_b", "anchor_b"]
    for approach in APPROACHES:
        fields += [approach, f"{approach}_score", f"{approach}_top"]

    rows = []
    for pair in sorted(gold, key=lambda p: sorted(p)):
        uri_a, uri_b = sorted(pair)
        rec_a = next(domains[f][uri_a] for f in files if uri_a in domains[f])
        rec_b = next(domains[f][uri_b] for f in files if uri_b in domains[f])
        row = {"class_a": rec_a.name, "class_b": rec_b.name,
               "anchor_a": (rec_a.sosa_ancestor or "-").split("/")[-1],
               "anchor_b": (rec_b.sosa_ancestor or "-").split("/")[-1]}
        for approach in APPROACHES:
            outcome, sim, rival = classify(pair, domains, approach,
                                           tuned[approach], matcher,
                                           accepted[approach])
            row[approach] = outcome
            row[f"{approach}_score"] = round(sim, 3)
            row[f"{approach}_top"] = rival.name if rival else ""
        rows.append(row)

    with open(OUT / "error_analysis.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print("tuned thresholds:", tuned)
    for approach in APPROACHES:
        tally = {}
        for row in rows:
            tally[row[approach]] = tally.get(row[approach], 0) + 1
        print(f"{approach:>11}: {tally}")

    strong = ["bridge", "vector", "annotation"]
    union = set().union(*(accepted[a] for a in strong))
    correct = {p for p in union if p in gold}
    print(f"\nunion of {strong}: {len(union)} accepted pairs, "
          f"{len(correct)} correct -> recall "
          f"{len(correct)/len(gold):.3f}, precision "
          f"{len(correct)/len(union):.3f}")
    per_pair = [row for row in rows
                if any(row[a] == "recovered" for a in strong)]
    print(f"gold pairs recovered by at least one strong approach: "
          f"{len(per_pair)}/{len(rows)}")
    print(f"\nWrote {OUT / 'error_analysis.csv'}")


if __name__ == "__main__":
    main()
