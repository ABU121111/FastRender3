"""Checks for the four-point bridge-time training variant."""

import json
import random
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from launch.runner import Settings, make_configs
from train_bridge_mixed import MixedProgressProxyBridge, normalize_progress_schedule


class MixedProgressTests(unittest.TestCase):
    def test_config_matches_requested_distribution_and_original_training_size(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            settings = Settings(SimpleNamespace(repo=str(root), work=str(base / "work"),
                env=str(base / "env"), model=str(base / "model"), data=str(base / "data"),
                output=str(base / "output"), cache=str(base / "cache")))
            config_dir = make_configs(settings, destination=base / "configs", variants=("mixed",))
            config = json.loads((config_dir / "mixed.json").read_text())
        self.assertEqual(config["progress_schedule"], {
            "values": [0.0, 0.25, 0.5, 0.75],
            "probabilities": [0.5, 0.2, 0.2, 0.1],
        })
        self.assertEqual(config["micro_batch_size"], 4)
        self.assertEqual(config["global_batch_size"], 32)
        self.assertEqual(config["gradient_accumulation_steps"], 1)
        self.assertEqual(config["curriculum"]["short"]["max_steps"], 1500)
        self.assertEqual(config["max_steps"], 1200)
        self.assertEqual(normalize_progress_schedule(config["progress_schedule"]),
                         ((0.0, 0.25, 0.5, 0.75), (0.5, 0.2, 0.2, 0.1)))

    def test_sampling_uses_one_configured_point_per_micro_batch(self):
        bridge = MixedProgressProxyBridge.__new__(MixedProgressProxyBridge)
        bridge.progress_values = (0.0, 0.25, 0.5, 0.75)
        bridge.progress_probabilities = (0.5, 0.2, 0.2, 0.1)
        random.seed(42)
        samples = [bridge.sample_progress() for _ in range(20000)]
        self.assertEqual(set(samples), set(bridge.progress_values))
        for value, expected in zip(bridge.progress_values, bridge.progress_probabilities):
            observed = samples.count(value) / len(samples)
            self.assertLess(abs(observed - expected), 0.025)

    def test_invalid_schedule_is_rejected(self):
        for schedule in (
            None,
            {"values": [0, .5], "probabilities": [.8]},
            {"values": [0, 1.1], "probabilities": [.5, .5]},
            {"values": [0, .5], "probabilities": [.5, .6]},
            {"values": [0, 0], "probabilities": [.5, .5]},
        ):
            with self.assertRaises(ValueError):
                normalize_progress_schedule(schedule)


if __name__ == "__main__":
    unittest.main()
