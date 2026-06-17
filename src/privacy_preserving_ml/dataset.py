"""Synthetic non-IID data for privacy-preserving ML experiments."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import List, Sequence, Tuple


Vector = List[float]
Matrix = List[Vector]


@dataclass(frozen=True)
class ClientDataset:
    """Data held by one federated client."""

    client_id: int
    x: Matrix
    y: List[int]


@dataclass(frozen=True)
class FederatedDataset:
    """Complete experiment dataset."""

    clients: List[ClientDataset]
    test_x: Matrix
    test_y: List[int]
    n_features: int


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _make_sample(
    rng: random.Random,
    weights: Sequence[float],
    client_shift: float,
    label_bias: float,
) -> Tuple[Vector, int]:
    features = []
    for idx in range(len(weights)):
        base = rng.gauss(client_shift if idx % 2 == 0 else -client_shift, 1.0)
        features.append(base)

    logit = _dot(weights, features) + label_bias + rng.gauss(0.0, 0.65)
    probability = _sigmoid(logit)
    label = 1 if rng.random() < probability else 0
    return features, label


def _standardize(train_rows: Matrix, test_rows: Matrix) -> Tuple[Matrix, Matrix, Vector, Vector]:
    n_features = len(train_rows[0])
    means: Vector = []
    scales: Vector = []

    for col in range(n_features):
        values = [row[col] for row in train_rows]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        scale = math.sqrt(variance) or 1.0
        means.append(mean)
        scales.append(scale)

    def transform(rows: Matrix) -> Matrix:
        return [
            [(row[col] - means[col]) / scales[col] for col in range(n_features)]
            for row in rows
        ]

    return transform(train_rows), transform(test_rows), means, scales


def generate_federated_dataset(
    n_clients: int = 8,
    samples_per_client: int = 180,
    test_samples: int = 500,
    n_features: int = 10,
    random_state: int = 42,
) -> FederatedDataset:
    """Generate a deterministic binary classification dataset split by clients.

    The client distributions are deliberately non-IID: each client receives a
    different feature shift and label bias. This makes FedAvg meaningful while
    keeping the experiment reproducible and lightweight.
    """

    if n_clients < 2:
        raise ValueError("n_clients must be at least 2")
    if samples_per_client < 20:
        raise ValueError("samples_per_client must be at least 20")
    if n_features < 3:
        raise ValueError("n_features must be at least 3")

    rng = random.Random(random_state)
    true_weights = [rng.uniform(-1.3, 1.3) for _ in range(n_features)]
    raw_clients = []
    all_train_rows: Matrix = []
    all_train_labels: List[int] = []

    for client_id in range(n_clients):
        client_rng = random.Random(random_state + 1009 * (client_id + 1))
        shift = (client_id - (n_clients - 1) / 2.0) * 0.22
        label_bias = -0.45 + (client_id % 4) * 0.3
        rows: Matrix = []
        labels: List[int] = []
        for _ in range(samples_per_client):
            x, y = _make_sample(client_rng, true_weights, shift, label_bias)
            rows.append(x)
            labels.append(y)
        raw_clients.append((client_id, rows, labels))
        all_train_rows.extend(rows)
        all_train_labels.extend(labels)

    test_rows: Matrix = []
    test_labels: List[int] = []
    test_rng = random.Random(random_state + 99991)
    for _ in range(test_samples):
        x, y = _make_sample(test_rng, true_weights, 0.0, 0.0)
        test_rows.append(x)
        test_labels.append(y)

    standardized_train, standardized_test, _, _ = _standardize(all_train_rows, test_rows)

    clients: List[ClientDataset] = []
    cursor = 0
    for client_id, rows, labels in raw_clients:
        next_cursor = cursor + len(rows)
        clients.append(ClientDataset(client_id, standardized_train[cursor:next_cursor], labels))
        cursor = next_cursor

    return FederatedDataset(clients=clients, test_x=standardized_test, test_y=test_labels, n_features=n_features)


def flatten_clients(clients: Sequence[ClientDataset]) -> Tuple[Matrix, List[int]]:
    """Merge client data for centralized baseline training."""

    rows: Matrix = []
    labels: List[int] = []
    for client in clients:
        rows.extend(client.x)
        labels.extend(client.y)
    return rows, labels

