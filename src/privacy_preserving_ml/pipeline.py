"""End-to-end privacy-preserving ML experiment pipeline."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict

from .dataset import flatten_clients, generate_federated_dataset
from .federated import FederatedConfig, run_fedavg
from .model import LogisticModel, binary_metrics, train_centralized
from .serialization import save_json


def _format_epsilon(value: float) -> str:
    if isinstance(value, str):
        return value
    return "Infinity" if math.isinf(value) else f"{value:.2f}"


def _markdown_report(results: Dict) -> str:
    centralized = results["experiments"]["centralized"]
    fedavg = results["experiments"]["fedavg"]
    dp = results["experiments"]["dp_fedavg"]
    return f"""# Privacy-preserving ML - Rapport experimental

## Objectif

Prototyper un apprentissage preserveur de vie privee en comparant un baseline centralise, un entrainement federe FedAvg et un FedAvg avec confidentialite differentielle client-level.

## Configuration

- Clients: {results["config"]["dataset"]["n_clients"]}
- Exemples par client: {results["config"]["dataset"]["samples_per_client"]}
- Features: {results["config"]["dataset"]["n_features"]}
- Rounds federes: {results["config"]["federated"]["rounds"]}
- Clients par round: {results["config"]["federated"]["clients_per_round"]}
- Delta DP: {results["config"]["federated"]["delta"]}

## Resultats

| Experience | Accuracy | F1 | Epsilon | Communication bytes |
| --- | ---: | ---: | ---: | ---: |
| Centralized baseline | {centralized["metrics"]["accuracy"]:.3f} | {centralized["metrics"]["f1"]:.3f} | n/a | 0 |
| FedAvg non-prive | {fedavg["metrics"]["accuracy"]:.3f} | {fedavg["metrics"]["f1"]:.3f} | inf | {fedavg["communication_bytes"]} |
| DP-FedAvg | {dp["metrics"]["accuracy"]:.3f} | {dp["metrics"]["f1"]:.3f} | {_format_epsilon(dp["epsilon"])} | {dp["communication_bytes"]} |

## Lecture des resultats

Le baseline centralise sert de reference d'utility. FedAvg montre l'effet de la decentralisation des donnees. DP-FedAvg ajoute clipping et bruit gaussien sur les updates clients afin de quantifier un compromis utility/privacy. L'epsilon obtenu est une approximation conservatrice adaptee au mini-projet; une production utiliserait un accountant RDP robuste.

## Livrables

- `reports/experiment_results.json`
- `reports/privacy_report.md`
- `reports/latex/rapport_privacy_preserving_ml.pdf`
- `slides/presentation.md`
- `notebooks/01_privacy_preserving_workflow.ipynb`
"""


def run_pipeline(config: Dict | None = None, project_root: str | Path | None = None) -> Dict:
    root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    config = config or {
        "dataset": {
            "n_clients": 8,
            "samples_per_client": 180,
            "test_samples": 500,
            "n_features": 10,
            "random_state": 42,
        },
        "centralized": {
            "epochs": 30,
            "learning_rate": 0.08,
        },
        "federated": {
            "rounds": 24,
            "clients_per_round": 5,
            "local_epochs": 2,
            "learning_rate": 0.08,
            "clip_norm": 1.2,
            "noise_multiplier": 1.1,
            "delta": 1e-5,
            "random_state": 42,
        },
    }

    dataset = generate_federated_dataset(**config["dataset"])
    train_x, train_y = flatten_clients(dataset.clients)

    centralized_model = LogisticModel.create(dataset.n_features, random_state=101)
    train_centralized(
        centralized_model,
        train_x,
        train_y,
        epochs=config["centralized"]["epochs"],
        learning_rate=config["centralized"]["learning_rate"],
        random_state=101,
    )

    fed_config = FederatedConfig(
        rounds=config["federated"]["rounds"],
        clients_per_round=config["federated"]["clients_per_round"],
        local_epochs=config["federated"]["local_epochs"],
        learning_rate=config["federated"]["learning_rate"],
        clip_norm=config["federated"]["clip_norm"],
        noise_multiplier=0.0,
        delta=config["federated"]["delta"],
        random_state=config["federated"]["random_state"],
    )
    dp_config = FederatedConfig(
        rounds=config["federated"]["rounds"],
        clients_per_round=config["federated"]["clients_per_round"],
        local_epochs=config["federated"]["local_epochs"],
        learning_rate=config["federated"]["learning_rate"],
        clip_norm=config["federated"]["clip_norm"],
        noise_multiplier=config["federated"]["noise_multiplier"],
        delta=config["federated"]["delta"],
        random_state=config["federated"]["random_state"],
    )

    fed_result = run_fedavg(dataset.clients, dataset.test_x, dataset.test_y, dataset.n_features, fed_config)
    dp_result = run_fedavg(dataset.clients, dataset.test_x, dataset.test_y, dataset.n_features, dp_config)

    results = {
        "config": config,
        "experiments": {
            "centralized": {
                "metrics": binary_metrics(centralized_model, dataset.test_x, dataset.test_y),
                "epsilon": None,
                "communication_bytes": 0,
            },
            "fedavg": {
                "metrics": fed_result.metrics,
                "epsilon": "Infinity",
                "communication_bytes": fed_result.communication_bytes,
                "history": fed_result.history,
            },
            "dp_fedavg": {
                "metrics": dp_result.metrics,
                "epsilon": dp_result.epsilon,
                "communication_bytes": dp_result.communication_bytes,
                "history": dp_result.history,
            },
        },
        "privacy": {
            "delta": config["federated"]["delta"],
            "clip_norm": config["federated"]["clip_norm"],
            "noise_multiplier": config["federated"]["noise_multiplier"],
            "accountant": "lightweight conservative FedAvg Gaussian approximation",
        },
    }

    reports_dir = root / "reports"
    save_json(results, reports_dir / "experiment_results.json")
    (reports_dir / "privacy_report.md").write_text(_markdown_report(results), encoding="utf-8")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run privacy-preserving ML experiments")
    parser.add_argument("--project-root", default=".", help="Project root for report outputs")
    parser.add_argument("--config", default=None, help="Optional JSON config path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = None
    if args.config:
        with Path(args.config).open("r", encoding="utf-8") as handle:
            config = json.load(handle)
    results = run_pipeline(config=config, project_root=args.project_root)
    dp = results["experiments"]["dp_fedavg"]
    print("Pipeline termine")
    print(f"DP-FedAvg accuracy: {dp['metrics']['accuracy']:.3f}")
    print(f"DP-FedAvg epsilon: {_format_epsilon(dp['epsilon'])}")
    print("Rapport: reports/privacy_report.md")


if __name__ == "__main__":
    main()
