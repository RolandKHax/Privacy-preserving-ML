# Privacy-preserving ML

Projet complet de machine learning preserveur de vie privee: simulation d'apprentissage federe, baseline centralise, FedAvg non prive, FedAvg avec confidentialite differentielle client-level, mesure utility/privacy et cout de communication.

Le projet est autonome et reproductible sans dependances externes lourdes. Il illustre les concepts demandes dans le mini-projet: federated learning, differential privacy, epsilon, utility et communication cost.

## Structure

```text
.
├── configs/config.json
├── notebooks/01_privacy_preserving_workflow.ipynb
├── reports/
│   ├── experiment_results.json
│   ├── privacy_report.md
│   └── latex/
├── scripts/run_experiment.py
├── slides/presentation.md
├── src/privacy_preserving_ml/
└── tests/
```

## Execution rapide

```bash
python scripts/run_experiment.py
python -m unittest discover -s tests
python -m compileall -q src scripts tests
```

## Resultats generes

- `reports/experiment_results.json`
- `reports/privacy_report.md`
- `reports/latex/rapport_privacy_preserving_ml.tex`
- `reports/latex/rapport_privacy_preserving_ml.pdf`
- `slides/presentation.md`

## Methodologie

Le pipeline compare trois scenarios:

1. **Centralized baseline**: toutes les donnees sont regroupees pour entrainer une regression logistique.
2. **FedAvg**: les clients entrainent localement, puis le serveur agrege les updates.
3. **DP-FedAvg**: les updates clients sont clipses, bruites par mecanisme gaussien, puis agregees.

Les metriques principales sont:

- accuracy et F1 pour l'utility;
- epsilon et delta pour la privacy;
- bytes communiques pour le cout de communication.

## Limites

L'epsilon est calcule avec un accountant approximatif et conservateur, suffisant pour une comparaison pedagogique. Une production utiliserait Opacus, TensorFlow Privacy ou un accountant RDP valide sur le runtime cible.

