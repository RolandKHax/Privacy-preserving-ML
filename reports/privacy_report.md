# Privacy-preserving ML - Rapport experimental

## Objectif

Prototyper un apprentissage preserveur de vie privee en comparant un baseline centralise, un entrainement federe FedAvg et un FedAvg avec confidentialite differentielle client-level.

## Configuration

- Clients: 8
- Exemples par client: 180
- Features: 10
- Rounds federes: 24
- Clients par round: 5
- Delta DP: 1e-05

## Resultats

| Experience | Accuracy | F1 | Epsilon | Communication bytes |
| --- | ---: | ---: | ---: | ---: |
| Centralized baseline | 0.790 | 0.791 | n/a | 0 |
| FedAvg non-prive | 0.806 | 0.810 | inf | 10560 |
| DP-FedAvg | 0.774 | 0.785 | 21.10 | 10560 |

## Lecture des resultats

Le baseline centralise sert de reference d'utility. FedAvg montre l'effet de la decentralisation des donnees. DP-FedAvg ajoute clipping et bruit gaussien sur les updates clients afin de quantifier un compromis utility/privacy. L'epsilon obtenu est une approximation conservatrice adaptee au mini-projet; une production utiliserait un accountant RDP robuste.

## Livrables

- `reports/experiment_results.json`
- `reports/privacy_report.md`
- `reports/latex/rapport_privacy_preserving_ml.pdf`
- `slides/presentation.md`
- `notebooks/01_privacy_preserving_workflow.ipynb`
