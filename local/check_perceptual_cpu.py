"""Prepare pretrained LPIPS weights and verify its real backward pass on CPU."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from perceptual_loss import RGBPerceptualLoss


torch.set_num_threads(2)
torch.manual_seed(42)
criterion = RGBPerceptualLoss(net="vgg").cpu().train()
prediction = (torch.rand(1, 3, 64, 64) * 2 - 1).requires_grad_()
target = torch.rand_like(prediction) * 2 - 1
lpips, grad = criterion(prediction, target)
lpips.backward()
assert torch.isfinite(lpips) and torch.isfinite(grad)
assert prediction.grad is not None and prediction.grad.abs().sum() > 0
assert all(p.grad is None and not p.requires_grad for p in criterion.parameters())
assert not criterion.metric.training
with torch.no_grad():
    identical, _ = criterion(target, target)
assert abs(identical.item()) < 1e-6
result = {
    "device": "cpu", "lpips_net": "vgg", "lpips_version": "0.1", "pretrained": True,
    "lpips": lpips.item(), "gradient": grad.item(), "identical_lpips": identical.item(),
    "prediction_grad_norm": prediction.grad.norm().item(), "metric_weights_frozen": True,
    "gpu_training_started": False,
}
(ROOT / "local/perceptual_cpu_check.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2), flush=True)
