"""Latent bridge training with four mixed progress points and one-step inference."""

import random

from train_bridge import ProxyBridge, main


def normalize_progress_schedule(schedule):
    """Validate and normalize one shared progress distribution."""
    if not isinstance(schedule, dict):
        raise ValueError("Mixed-progress training requires progress_schedule")
    values = schedule.get("values")
    probabilities = schedule.get("probabilities")
    if not isinstance(values, list) or not isinstance(probabilities, list):
        raise ValueError("progress_schedule values/probabilities must be lists")
    if len(values) != len(probabilities) or not values:
        raise ValueError("progress_schedule values/probabilities must have equal nonzero length")
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1 for value in values):
        raise ValueError("progress_schedule values must be in [0, 1]")
    if any(not isinstance(probability, (int, float)) or isinstance(probability, bool) or probability < 0 for probability in probabilities):
        raise ValueError("progress_schedule probabilities must be nonnegative")
    total = sum(probabilities)
    if total <= 0 or abs(total - 1.0) > 1e-6:
        raise ValueError("progress_schedule probabilities must sum to 1")
    if len(set(values)) != len(values):
        raise ValueError("progress_schedule values must be unique")
    return tuple(float(value) for value in values), tuple(float(probability) for probability in probabilities)


class MixedProgressProxyBridge(ProxyBridge):
    """Keep the original endpoint loss while broadening bridge-time coverage."""

    def __init__(self, cfg, device, *, init_lora=None):
        self.progress_values, self.progress_probabilities = normalize_progress_schedule(
            cfg.get("progress_schedule")
        )
        super().__init__(cfg, device, init_lora=init_lora)

    def sample_progress(self):
        # One point per local micro-batch matches the existing DiT timestep
        # broadcast. DDP ranks may draw different points, which is valid: each
        # rank contributes a gradient from the same configured distribution.
        return random.choices(self.progress_values, weights=self.progress_probabilities, k=1)[0]


if __name__ == "__main__":
    main(
        bridge_class=MixedProgressProxyBridge,
        default_config="configs/train_magpie_mixed_b32.json",
    )
