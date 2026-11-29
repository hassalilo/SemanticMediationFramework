SemanticMediationFramework/
├── requirements.txt          # rdflib>=6.3, matplotlib>=3.8
├── mediation_approaches.py   # moteur : chargement RDF + 4 stratégies de médiation
├── run_experiments.py        # évaluation comparative (5 scénarios, P/R/F1, overhead)
├── sensitivity_analysis.py   # balayage de seuils -> Figure 2 du papier
├── error_analysis.py         # cause de chaque échec par approche -> Table 4
├── bootstrap_analysis.py     # intervalles bootstrap appariés + McNemar exact
├── ablation_analysis.py      # ablation 2x2 facteurs + test du token SOSA
├── tradeoff_figure.py        # F1 contre coût (lit mediation_results.csv) -> Figure 3
├── architecture_figure.py    # architecture (lit mediation_results.csv) -> Figure 1
├── ontologies/
│   ├── check_ontologies.py               # garde-fou d'intégrité
│   ├── mediation/sosa.ttl                # W3C SOSA officiel
│   ├── domains/*.ttl                     # 7 ontologies de domaine (60 classes)
│   └── alignments/ground_truth_alignments.ttl  # 27 correspondances de référence
└── results/                  # sorties régénérables : mediation_results.csv,
                              # overhead_runs.csv (séries brutes), sensitivity.csv,
                              # error_analysis.csv, bootstrap_ci.csv, ablation.csv,
                              # mediation_summary.txt et les trois PNG
