"""Pure-Python logistic regression model and metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Sequence, Tuple


Vector = List[float]
Matrix = List[Vector]


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


@dataclass
class LogisticModel:
    """Small binary classifier used by centralized and federated training."""

    weights: Vector
    bias: float = 0.0

    @classmethod
    def create(cls, n_features: int, random_state: int = 42) -> "LogisticModel":
        rng = random.Random(random_state)
        scale = 1.0 / math.sqrt(n_features)
        return cls([rng.gauss(0.0, scale) for _ in range(n_features)], 0.0)

    def clone(self) -> "LogisticModel":
        return LogisticModel(self.weights[:], self.bias)

    def predict_proba_one(self, sample: Sequence[float]) -> float:
        return sigmoid(sum(w * x for w, x in zip(self.weights, sample)) + self.bias)

    def predict_one(self, sample: Sequence[float], threshold: float = 0.5) -> int:
        return 1 if self.predict_proba_one(sample) >= threshold else 0

    def predict_batch(self, samples: Sequence[Sequence[float]]) -> List[int]:
        return [self.predict_one(sample) for sample in samples]

    def parameter_vector(self) -> Vector:
        return self.weights[:] + [self.bias]

    def set_parameter_vector(self, values: Sequence[float]) -> None:
        self.weights = list(values[:-1])
        self.bias = values[-1]


def gradients(model: LogisticModel, sample: Sequence[float], label: int) -> Vector:
    error = model.predict_proba_one(sample) - label
    return [error * value for value in sample] + [error]


def apply_gradient(model: LogisticModel, grad: Sequence[float], learning_rate: float) -> None:
    for idx in range(len(model.weights)):
        model.weights[idx] -= learning_rate * grad[idx]
    model.bias -= learning_rate * grad[-1]


def train_centralized(
    model: LogisticModel,
    samples: Matrix,
    labels: Sequence[int],
    epochs: int = 30,
    learning_rate: float = 0.08,
    batch_l2: float = 0.0005,
    random_state: int = 42,
) -> LogisticModel:
    """Train a baseline model using ordinary non-private SGD."""

    rng = random.Random(random_state)
    indices = list(range(len(samples)))

    for _ in range(epochs):
        rng.shuffle(indices)
        for row_idx in indices:
            grad = gradients(model, samples[row_idx], labels[row_idx])
            for idx in range(len(model.weights)):
                grad[idx] += batch_l2 * model.weights[idx]
            apply_gradient(model, grad, learning_rate)

    return model


def binary_metrics(model: LogisticModel, samples: Matrix, labels: Sequence[int]) -> Dict[str, float]:
    predictions = model.predict_batch(samples)
    tp = sum(1 for pred, label in zip(predictions, labels) if pred == 1 and label == 1)
    tn = sum(1 for pred, label in zip(predictions, labels) if pred == 0 and label == 0)
    fp = sum(1 for pred, label in zip(predictions, labels) if pred == 1 and label == 0)
    fn = sum(1 for pred, label in zip(predictions, labels) if pred == 0 and label == 1)
    total = len(labels)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
    }


def vector_add(left: Sequence[float], right: Sequence[float]) -> Vector:
    return [a + b for a, b in zip(left, right)]


def vector_sub(left: Sequence[float], right: Sequence[float]) -> Vector:
    return [a - b for a, b in zip(left, right)]


def vector_scale(values: Sequence[float], scale: float) -> Vector:
    return [value * scale for value in values]


def l2_norm(values: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in values))

