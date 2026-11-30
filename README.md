# Semantic Mediation Framework

Replication package for **“Semantic Mediation Framework for Interoperable IoT Data Fusion Across Heterogeneous Domains”**, accepted as a poster at **ICAITC 2026**, Constantine, Algeria, 1–2 December 2026.

**Authors:** Ali HASSAOUI, Mouloud ATMANI, Mourad AMAD.

The framework evaluates four semantic-mediation mechanisms for heterogeneous IoT domains: direct mapping, bridge mediation over the W3C SOSA vocabulary, a training-free TF-IDF matcher, and full semantic annotation. The benchmark contains seven domain ontologies (60 classes), five cross-domain scenarios, and 27 expert-authored `skos:closeMatch` reference alignments.

## Repository

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24699076.svg)](https://doi.org/10.5281/zenodo.24699076)

Public source: <https://github.com/hassalilo/SemanticMediationFramework>

Archival release with a permanent DOI: <https://doi.org/10.5281/zenodo.24699076> (Zenodo, release v1.0.2, MIT licence).

## Installation

Python 3.14.7, `rdflib` 7.6.0, and `matplotlib` 3.11.1 were used for the reference run. The declared minimum versions are in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python ontologies/check_ontologies.py
```

The ontology check validates the bundled SOSA vocabulary, the seven domain ontologies, and every term used by the reference alignments. It does not require network access.

## Reproduce all analyses

Run the following commands from this directory:

```bash
python run_experiments.py        # P/R/F1, measured overhead, maintained axioms
python sensitivity_analysis.py   # threshold sweep and sensitivity figure
python error_analysis.py         # outcome of every reference pair, by approach
python bootstrap_analysis.py     # paired bootstrap CIs and exact McNemar tests
python ablation_analysis.py      # 2x2 feature/gate ablation and TF-IDF anchor test
python tradeoff_figure.py        # accuracy/cost figure from the results CSV
python architecture_figure.py    # architecture figure from the results CSV
```

`bootstrap_analysis.py` reads `results/error_analysis.csv`, so run it after `error_analysis.py`. The two figure scripts read `results/mediation_results.csv`, so run them after `run_experiments.py`.

Outputs are written to `results/`: the main results CSV, raw overhead series, sensitivity data, error analysis, bootstrap intervals, ablation results, summary text, and three PNG figures. French-language reproduction notes are available in [Reproduction des Résultats.txt](Reproduction%20des%20R%C3%A9sultats.txt).

The PNG numbering follows script order, not paper numbering: `fig1_sensitivity.png` is paper Figure 2, `fig2_tradeoff.png` is paper Figure 3, and `fig3_architecture.png` is paper Figure 1.

## Reference results

| Approach | Micro-F1 | Measured overhead vs. direct | Maintained axioms (max. 1:1) | Candidate pairs scored |
|---|---:|---:|---:|---:|
| Direct mapping | 0.125 | 100% (baseline) | 174 | 1,542 |
| SOSA bridge | 0.7119 | 289.2% | 60 | 243 |
| TF-IDF | 0.6897 | 3.8% | 174 | 1,542 |
| Semantic annotation | 0.8000 | 2461.2% | 174 | 1,542 |

Precision, recall, and F1 are deterministic for the bundled assets. Overhead is the median of five independent series of 20 repetitions, each series normalized against its own direct-mapping baseline. Wall-clock ratios depend on the machine: independent runs on the same desktop varied by about ±15%, while the ordering of the costs remained stable. Raw per-series values are included in `results/overhead_runs.csv`.

Thresholds are selected on the supplied 27-reference benchmark. The package is a controlled replication benchmark, not an independent held-out generalization test.

## Contents

- `mediation_approaches.py`: RDF loading and the four mediation mechanisms.
- `run_experiments.py`: comparative evaluation, timing, and maintainability calculations.
- `sensitivity_analysis.py`, `error_analysis.py`, `bootstrap_analysis.py`, `ablation_analysis.py`: the four supporting analyses.
- `tradeoff_figure.py`, `architecture_figure.py`: figure generation.
- `ontologies/domains/`: seven SOSA-aligned domain ontologies.
- `ontologies/mediation/sosa.ttl`: bundled W3C/OGC SOSA vocabulary.
- `ontologies/alignments/ground_truth_alignments.ttl`: 27 expert-authored references.
- `results/`: reference outputs and figures.

See [Structure du Framework.md](Structure%20du%20Framework.md) for the annotated layout.

## Citation

```bibtex
@inproceedings{hassaoui2026semanticmediation,
  title     = {Semantic Mediation Framework for Interoperable IoT Data Fusion Across Heterogeneous Domains},
  author    = {HASSAOUI, Ali and ATMANI, Mouloud and AMAD, Mourad},
  booktitle = {2nd International Conference on Artificial Intelligence and Telecommunication (ICAITC 2026)},
  address   = {Constantine, Algeria},
  year      = {2026},
  note      = {Accepted poster}
}
```

No article DOI, volume, or page range is asserted here because none has been confirmed.

## License and third-party notices

The original framework code, domain ontologies, reference alignments, documentation, and generated results are released under the [MIT License](LICENSE).

The bundled `ontologies/mediation/sosa.ttl` is the W3C/OGC SOSA ontology (copyright 2017 W3C/OGC) and retains its original W3C and OGC license notices. Those third-party terms continue to apply to that file.
