from pathlib import Path
import math
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from privacy_preserving_ml.dataset import generate_federated_dataset
from privacy_preserving_ml.dp import approximate_fedavg_epsilon, clip_by_l2
from privacy_preserving_ml.federated import FederatedConfig, run_fedavg


class PrivacyPipelineTests(unittest.TestCase):
    def test_dataset_is_reproducible(self):
        first = generate_federated_dataset(n_clients=3, samples_per_client=40, test_samples=50, random_state=7)
        second = generate_federated_dataset(n_clients=3, samples_per_client=40, test_samples=50, random_state=7)
        self.assertEqual(first.clients[0].x, second.clients[0].x)
        self.assertEqual(first.test_y, second.test_y)

    def test_clip_by_l2_respects_norm(self):
        clipped = clip_by_l2([3.0, 4.0], max_norm=2.0)
        norm = math.sqrt(sum(value * value for value in clipped))
        self.assertLessEqual(norm, 2.000001)

    def test_epsilon_decreases_when_noise_increases(self):
        low_noise = approximate_fedavg_epsilon(20, 0.5, 0.8, 1e-5)
        high_noise = approximate_fedavg_epsilon(20, 0.5, 1.6, 1e-5)
        self.assertGreater(low_noise, high_noise)

    def test_fedavg_runs_with_dp(self):
        dataset = generate_federated_dataset(n_clients=4, samples_per_client=60, test_samples=80, random_state=9)
        config = FederatedConfig(rounds=5, clients_per_round=2, local_epochs=1, noise_multiplier=1.0)
        result = run_fedavg(dataset.clients, dataset.test_x, dataset.test_y, dataset.n_features, config)
        self.assertIn("accuracy", result.metrics)
        self.assertGreater(result.communication_bytes, 0)
        self.assertGreater(result.epsilon, 0)


if __name__ == "__main__":
    unittest.main()

