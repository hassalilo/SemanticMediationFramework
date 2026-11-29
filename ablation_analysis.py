"""Ablation of the two factors that separate bridge from annotation.

Bridge and semantic annotation differ in TWO respects: the SOSA anchor gate
(bridge only) and the text fields scored (labels+definitions for bridge, the
full annotation surface for annotation). This script runs the 2x2 factorial
over {features: labels+definitions | full surface} x {gate: on | off}, plus a
TF-IDF variant whose document excludes the SOSA anchor token, to answer
whether the anchor gate or the richer text drives the accuracy gap, and how
much of the TF-IDF signal comes from the anchor token itself.

All configurations are scored at the reference threshold 0.05 (the tuned
operating point of the anchored and lexical approaches in the main run).
Deterministic: no wall-clock involved.
Output: results/ablation.csv
"""
import csv
from pathlib import Path

from mediation_approaches import (TfidfMatcher, fuzzy_dice, load_domain,
                                  load_ground_truth)
from run_experiments import SCENARIOS, _pair_matches_scenario

BASE = Path(__file__).resolve().parent / "ontologies"
OUT = Path(__file__).resolve().parent / "results"
THRESHOLD = 0.05


def features_ld(rec):
    return rec.label_tokens | rec.def_tokens


def features_all(rec):
    return rec.all_tokens()


def propose(classes_a, classes_b, feature_fn, gate, matcher=None):
    scored = []
    for a in classes_a.values():
        if a.sosa_ancestor is None:
            continue
        best, best_sim = None, 0.0
        for b in classes_b.values():
            if gate and b.sosa_ancestor != a.sosa_ancestor:
                continue
            if matcher is not None:
                sim = matcher.similarity(a, b)
            else:
                sim = fuzzy_dice(feature_fn(a), feature_fn(b))
            if sim > best_sim:
                best, best_sim = b.uri, sim
        if best is not None and best_sim >= THRESHOLD:
            scored.append((best_sim, a.uri, best))
    scored.sort(reverse=True)
    taken_a, taken_b, mapping = set(), set(), []
    for sim, src, dst in scored:
        if src in taken_a or dst in taken_b:
            continue
        taken_a.add(src)
        taken_b.add(dst)
        mapping.append(frozenset((src, dst)))
    return mapping


def evaluate(domains, gold, feature_fn=None, gate=False, matcher=None):
    tp = fp = gold_n = 0
    for _, file_a, file_b in SCENARIOS:
        gold_here = {p for p in gold
                     if _pair_matches_scenario(p, file_a, file_b, domains)}
        proposed = propose(domains[file_a], domains[file_b],
                           feature_fn, gate, matcher=matcher)
        tp += sum(1 for p in proposed if p in gold_here)
        fp += len(proposed) - sum(1 for p in proposed if p in gold_here)
        gold_n += len(gold_here)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / gold_n if gold_n else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"tp": tp, "fp": fp, "gold": gold_n, "precision": precision,
            "recall": recall, "f1": f1}


def main():
    gold = load_ground_truth()
    files = sorted(p.name for p in (BASE / "domains").glob("*.ttl"))
    domains = {f: load_domain(f) for f in files}

    no_anchor = {f: load_domain(f) for f in files}
    for classes in no_anchor.values():
        for rec in classes.values():
            rec.field_sets = rec.field_sets[:3]
    matcher_anchor = TfidfMatcher(domains)
    matcher_noanchor = TfidfMatcher(no_anchor)

    configs = [
        ("bridge (labels+defs, gate on)", dict(feature_fn=features_ld, gate=True)),
        ("labels+defs, gate off", dict(feature_fn=features_ld, gate=False)),
        ("full surface, gate on", dict(feature_fn=features_all, gate=True)),
        ("annotation (full surface, gate off)", dict(feature_fn=features_all, gate=False)),
        ("tfidf (document incl. anchor)", dict(matcher=matcher_anchor)),
        ("tfidf (document excl. anchor)", dict(matcher=matcher_noanchor)),
    ]
    rows = []
    for name, kw in configs:
        r = evaluate(domains, gold, **kw)
        rows.append({"configuration": name, "threshold": THRESHOLD,
                     "tp": r["tp"], "fp": r["fp"], "gold": r["gold"],
                     "precision": round(r["precision"], 4),
                     "recall": round(r["recall"], 4),
                     "f1": round(r["f1"], 4)})
        print(f"{name:38s} P={r['precision']:.3f} R={r['recall']:.3f} "
              f"F1={r['f1']:.3f} (TP={r['tp']}/{r['gold']}, FP={r['fp']})")

    with open(OUT / "ablation.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {OUT / 'ablation.csv'}")


if __name__ == "__main__":
    main()
