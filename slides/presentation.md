# Privacy-preserving ML

## Motivation

- Les donnees sensibles ne doivent pas toujours etre centralisees.
- Le federated learning permet d'entrainer sans deplacer les donnees brutes.
- La confidentialite differentielle limite l'information revelee par les updates.

## Objectif

Comparer trois scenarios:

1. baseline centralise;
2. FedAvg non prive;
3. DP-FedAvg avec clipping et bruit gaussien.

## Methode

- Dataset synthetique non-IID reparti sur plusieurs clients.
- Regression logistique binaire.
- Entrainement local sur chaque client.
- Agregation serveur par moyenne des updates.
- Ajout d'un mecanisme DP client-level.

## Metriques

- Utility: accuracy, precision, recall, F1.
- Privacy: epsilon pour un delta fixe.
- Communication: bytes echanges client/serveur.

## Resultats

Les resultats sont generes dans:

- `reports/experiment_results.json`
- `reports/privacy_report.md`
- `reports/latex/rapport_privacy_preserving_ml.pdf`

## Limites

- Accountant DP approximatif pour usage pedagogique.
- Dataset synthetique.
- Pas de framework Flower/Opacus pour rester executable sans dependances lourdes.

## Extensions

- Remplacer l'accountant par Opacus/RDP.
- Ajouter Flower pour orchestration reelle.
- Tester attaques membership inference.
- Evaluer plusieurs niveaux de bruit.

