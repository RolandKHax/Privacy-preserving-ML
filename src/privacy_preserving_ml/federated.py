"""Federated averaging with optional client-level differential privacy."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, List, Optional, Sequence

from .dataset import ClientDataset
from .dp import add_gaussian_noise, approximate_fedavg_epsilon, clip_by_l2
from .model import (
    LogisticModel,
    apply_gradient,
    binary_metrics,
    gradients,
    vector_add,
    vector_scale,
    vector_sub,
)


@dataclass(frozen=True)
class FederatedConfig:
    rounds: int = 24
    clients_per_round: int = 5
    local_epochs: int = 2
    learning_rate: float = 0.08
    clip_norm: float = 1.2
    noise_multiplier: float = 0.0
    delta: float = 1e-5
    random_state: int = 42


@dataclass(frozen=True)
class FederatedResult:
    model: LogisticModel
    metrics: Dict[str, float]
    epsilon: float
    communication_bytes: int
    history: List[Dict[str, float]]


def _local_train(
    global_model: LogisticModel,
    client: ClientDataset,
    local_epochs: int,
    learning_rate: float,
    rng: random.Random,
) -> LogisticModel:
    local = global_model.clone()
    indices = list(range(len(client.x)))

    for _ in range(local_epochs):
        rng.shuffle(indices)
        for idx in indices:
            grad = gradients(local, client.x[idx], client.y[idx])
            apply_gradient(local, grad, learning_rate)

    return local


def run_fedavg(
    clients: Sequence[ClientDataset],
    test_x: Sequence[Sequence[float]],
    test_y: Sequence[int],
    n_features: int,
    config: FederatedConfig,
) -> FederatedResult:
    """Run FedAvg with optional client-update clipping and Gaussian noise."""

    if config.clients_per_round > len(clients):
        raise ValueError("clients_per_round cannot exceed number of clients")

    rng = random.Random(config.random_state)
    model = LogisticModel.create(n_features, random_state=config.random_state)
    param_count = len(model.parameter_vector())
    communication_bytes = 0
    history: List[Dict[str, float]] = []

    for round_idx in range(1, config.rounds + 1):
        selected = rng.sample(list(clients), config.clients_per_round)
        global_params = model.parameter_vector()
        summed_update = [0.0 for _ in global_params]

        for client in selected:
            local_rng = random.Random(config.random_state + round_idx * 1000 + client.client_id)
            local = _local_train(model, client, config.local_epochs, config.learning_rate, local_rng)
            update = vector_sub(local.parameter_vector(), global_params)
            clipped = clip_by_l2(update, config.clip_norm)
            summed_update = vector_add(summed_update, clipped)
            communication_bytes += 2 * param_count * 4

        averaged_update = vector_scale(summed_update, 1.0 / len(selected))
        if config.noise_multiplier > 0:
            noise_std = config.clip_norm * config.noise_multiplier / len(selected)
            averaged_update = add_gaussian_noise(averaged_update, noise_std, rng)

        model.set_parameter_vector(vector_add(global_params, averaged_update))
        round_metrics = binary_metrics(model, test_x, test_y)
        history.append({
            "round": round_idx,
            "accuracy": round_metrics["accuracy"],
            "f1": round_metrics["f1"],
        })

    epsilon = approximate_fedavg_epsilon(
        rounds=config.rounds,
        sampling_rate=config.clients_per_round / len(clients),
        noise_multiplier=config.noise_multiplier,
        delta=config.delta,
    )
    metrics = binary_metrics(model, test_x, test_y)
    return FederatedResult(
        model=model,
        metrics=metrics,
        epsilon=epsilon,
        communication_bytes=communication_bytes,
        history=history,
    )

