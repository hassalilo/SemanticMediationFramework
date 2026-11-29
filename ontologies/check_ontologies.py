"""Integrity checker for the framework's ontology assets.

Verifies that every .ttl file parses, that SOSA classes referenced as
superclasses exist, and that every term used in the ground-truth alignment
is defined in its domain ontology.
"""
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

BASE = Path(__file__).parent
SOSA = "http://www.w3.org/ns/sosa/"

SOSA_NEEDED = {"Sensor", "Actuator", "Platform", "ObservableProperty",
               "FeatureOfInterest", "Observation", "Procedure"}


def load(path):
    g = Graph()
    g.parse(path, format="turtle")
    return g


def main():
    sosa = load(BASE / "mediation" / "sosa.ttl")
    sosa_classes = {s for s in sosa.subjects(RDF.type, OWL.Class)
                    if str(s).startswith(SOSA)}
    missing = {URIRef(SOSA + c) for c in SOSA_NEEDED} - sosa_classes
    print(f"[mediation] sosa.ttl: {len(sosa)} triples, "
          f"{len(sosa_classes)} classes")
    if missing:
        raise SystemExit(f"ERROR: missing SOSA classes {missing}")

    defined = {}
    for f in sorted((BASE / "domains").glob("*.ttl")):
        g = load(f)
        terms = set(g.subjects(RDF.type, OWL.Class))
        for t in terms:
            defined[str(t)] = g
        for s, p, o in g.triples((None, RDFS.subClassOf, None)):
            if str(o).startswith(SOSA) and o not in sosa_classes:
                raise SystemExit(f"ERROR: {f.name} subclasses unknown {o}")
        print(f"[domain] {f.name}: {len(g)} triples, {len(terms)} classes")

    gt = load(BASE / "alignments" / "ground_truth_alignments.ttl")
    pairs = list(gt.subject_objects(SKOS.closeMatch))
    dangling = [t for pair in pairs for t in pair if str(t) not in defined]
    print(f"[alignment] {len(pairs)} ground-truth correspondences")
    if dangling:
        raise SystemExit(f"ERROR: undefined terms used in alignment: {dangling}")
    print("OK: all ontologies parse and all alignment terms resolve.")


if __name__ == "__main__":
    main()
