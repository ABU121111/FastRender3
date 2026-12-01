#!/usr/bin/env python3
"""Prepare torchvision-compatible LPIPS VGG16 weights via the domestic HF mirror.

timm/vgg16.tv_in1k publishes the torchvision ImageNet-1k weights as safetensors.
Only classifier key names and equivalent Conv2d/Linear shapes need conversion.
LPIPS uses the unchanged convolutional feature weights.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_assets import download

REVISION = "b8d8aa2dd860af9233c8c67385a8097fd6c35d3f"
SOURCE_SHA256 = "57b026918159a6bf9faf8405c3a551903768e7138989d9c6224a14227203fad8"
SOURCE_BYTES = 553432986
URL = f"https://hf-mirror.com/timm/vgg16.tv_in1k/resolve/{REVISION}/model.safetensors"


def converted_state(state):
    """Preserve values and reshape the two equivalent fully connected layers."""
    mapping = {"pre_logits.fc1": "classifier.0",
               "pre_logits.fc2": "classifier.3", "head.fc": "classifier.6"}
    result = {}
    for key, tensor in state.items():
        if key.startswith("features."):
            result[key] = tensor
            continue
        prefix, field = key.rsplit(".", 1)
        if prefix not in mapping or field not in ("weight", "bias"):
            raise ValueError(f"Unexpected timm VGG16 tensor: {key}")
        if field == "weight":
            tensor = tensor.reshape(tensor.shape[0], -1)
        result[mapping[prefix] + "." + field] = tensor
    expected_features = {f"features.{index}.{field}" for index in
                         (0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28)
                         for field in ("weight", "bias")}
    expected_classifier = {f"classifier.{index}.{field}" for index in (0, 3, 6)
                           for field in ("weight", "bias")}
    if set(result) != expected_features | expected_classifier:
        raise ValueError("VGG16 state dict differs from the torchvision architecture")
    return result


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    cache = Path(os.environ.get("TORCH_HOME", Path(__file__).resolve().parents[1] / "cache/torch"))
    cache = cache / "hub/checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / "vgg16-397923af.pth"
    receipt = output.with_suffix(".cn.json")
    if output.is_file():
        current = digest(output)
        valid = current.startswith("397923af")
        if receipt.is_file():
            valid |= json.loads(receipt.read_text()).get("sha256") == current
        if valid:
            print("VGG16_READY", output)
            return
    with tempfile.TemporaryDirectory(prefix=".vgg16-", dir=cache) as tmp:
        source = Path(tmp) / "model.safetensors"
        download((source, URL, SOURCE_BYTES, SOURCE_SHA256))
        converted = converted_state(load_file(str(source)))
        target = Path(tmp) / output.name
        torch.save(converted, target)
        converted_digest = digest(target)
        target.replace(output)
    receipt.write_text(json.dumps({"source": URL, "source_sha256": SOURCE_SHA256,
                                   "sha256": converted_digest}, indent=2) + "\n")
    print("VGG16_READY", output)


if __name__ == "__main__":
    main()

