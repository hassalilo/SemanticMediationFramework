"""Four real mediation strategies over RDF ontologies.

Direct Mapping        - lexical similarity of class names only.
Bridge Ontology       - candidates gated by shared W3C SOSA ancestor, ranked
                        by label/definition similarity.
Semantic Annotation   - similarity over the full annotation surface (labels
                        EN/FR, definition, SOSA ancestor tokens).
Vector Space (TF-IDF) - cosine similarity over TF-IDF-weighted annotation
                        surfaces, with document frequencies computed over
                        the whole seven-domain corpus (learning-free
                        information-retrieval matcher).

No result is hard-coded: every score below is computed from the .ttl assets
in ontologies/.
"""
import math
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

BASE = Path(__file__).resolve().parent / "ontologies"
SOSA_NS = "http://www.w3.org/ns/sosa/"

STOPWORDS = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for",
             "that", "which", "is", "are", "by", "with", "at", "its"}


def norm(token):
    token = unicodedata.normalize("NFKD", token)
    token = "".join(c for c in token if not unicodedata.combining(c))
    return token.lower()


def tokenize(text):
    parts = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    parts = re.split(r"[^A-Za-zÀ-ÿ]+", parts)
    return {norm(p) for p in parts if len(p) > 2 and norm(p) not in STOPWORDS}


def token_sim(a, b):
    if a == b:
        return True
    if min(len(a), len(b)) < 4:
        return False
    return SequenceMatcher(None, a, b).ratio() >= 0.78


def fuzzy_dice(a_set, b_set):
    if not a_set or not b_set:
        return 0.0
    used, matches = set(), 0
    for tok in a_set:
        for other in b_set:
            if other not in used and token_sim(tok, other):
                used.add(other)
                matches += 1
                break
    return 2.0 * matches / (len(a_set) + len(b_set))


class ClassRecord:
    def __init__(self, uri, ontology):
        self.uri = str(uri)
        self.ontology = ontology
        self.name = self.uri.split("#")[-1]
        self.name_tokens = set()
        self.label_tokens = set()
        self.def_tokens = set()
        self.sosa_ancestor = None
        self.field_sets = []

    def all_tokens(self):
        tokens = self.name_tokens | self.label_tokens | self.def_tokens
        if self.sosa_ancestor:
            tokens |= tokenize(self.sosa_ancestor.split("/")[-1])
        return tokens

    def document(self):
        """Token multiset over the class's annotation fields (name, labels,
        definition, SOSA anchor): a token recurring across fields gets a
        higher term frequency."""
        doc = Counter()
        for token_set in self.field_sets:
            doc.update(token_set)
        return doc


def _sosa_closure(graph, cls):
    seen, stack = set(), [cls]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        for parent in graph.objects(node, RDFS.subClassOf):
            if str(parent).startswith(SOSA_NS):
                return str(parent)
            stack.append(parent)
    return None


def load_domain(filename):
    path = BASE / "domains" / filename
    graph = Graph()
    graph.parse(path, format="turtle")
    records = {}
    for cls in graph.subjects(RDF.type, OWL.Class):
        if not str(cls).startswith("http://example.org/ontology/"):
            continue
        rec = ClassRecord(cls, filename)
        rec.name_tokens = tokenize(rec.name)
        for label in graph.objects(cls, RDFS.label):
            rec.label_tokens |= tokenize(label)
        for definition in graph.objects(cls, SKOS.definition):
            rec.def_tokens |= tokenize(definition)
        rec.sosa_ancestor = _sosa_closure(graph, cls)
        rec.field_sets = [rec.name_tokens, rec.label_tokens, rec.def_tokens]
        if rec.sosa_ancestor:
            rec.field_sets.append(tokenize(rec.sosa_ancestor.split("/")[-1]))
        records[str(cls)] = rec
    return records


class TfidfMatcher:
    """Cosine similarity over TF-IDF weighted annotation surfaces.

    Document frequencies are computed across every class of the corpus, so
    tokens shared by the whole benchmark ("sensor", "device", ...) are
    automatically down-weighted instead of inflating every score.
    """

    def __init__(self, records_by_ontology):
        docs = {}
        df = Counter()
        for classes in records_by_ontology.values():
            for rec in classes.values():
                doc = rec.document()
                docs[rec.uri] = doc
                df.update(doc.keys())
        n_docs = len(docs)
        self.vectors = {}
        for uri, doc in docs.items():
            weights = {}
            for token, tf in doc.items():
                idf = math.log((1.0 + n_docs) / (1.0 + df[token])) + 1.0
                weights[token] = (1.0 + math.log(tf)) * idf
            norm = math.sqrt(sum(w * w for w in weights.values()))
            if norm:
                weights = {t: w / norm for t, w in weights.items()}
            self.vectors[uri] = weights

    def similarity(self, rec_a, rec_b):
        vec_a = self.vectors.get(rec_a.uri, {})
        vec_b = self.vectors.get(rec_b.uri, {})
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        return sum(weight * vec_b.get(token, 0.0)
                   for token, weight in vec_a.items())


def load_ground_truth():
    graph = Graph()
    graph.parse(BASE / "alignments" / "ground_truth_alignments.ttl",
                format="turtle")
    return {frozenset((str(s), str(o)))
            for s, o in graph.subject_objects(SKOS.closeMatch)}


def _features(rec, approach):
    if approach == "direct":
        return rec.name_tokens
    if approach == "bridge":
        return rec.label_tokens | rec.def_tokens
    return rec.all_tokens()


def propose_mappings(classes_a, classes_b, approach, threshold, matcher=None):
    """Best-match 1:1 partial mapping of A classes onto B classes."""
    scored = []
    for a in classes_a.values():
        if a.sosa_ancestor is None:
            continue
        best, best_sim = None, 0.0
        for b in classes_b.values():
            if approach == "bridge":
                if b.sosa_ancestor != a.sosa_ancestor:
                    continue
            if approach == "vector":
                sim = matcher.similarity(a, b)
            else:
                sim = fuzzy_dice(_features(a, approach),
                                 _features(b, approach))
            if sim > best_sim:
                best, best_sim = b.uri, sim
        if best is not None and best_sim >= threshold:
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
