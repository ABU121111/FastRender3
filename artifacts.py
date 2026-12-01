"""Keep one current checkpoint under the repository output directory."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


OUTPUT_ROOT = Path(os.environ.get("FASTRENDER_OUTPUT_ROOT", Path(__file__).resolve().parent / "output"))


def checkpoint_path(output_dir):
    return Path(output_dir) / "ckpt" / "latest.safetensors"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_latest_checkpoint(model, cfg, step, *, completed=False):
    checkpoint = checkpoint_path(cfg["output_dir"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # export_lora writes a temporary file before replacing the previous weights.
    model.export_lora(checkpoint)
    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    metadata = {
        "checkpoint": str(checkpoint.resolve()),
        "stage": cfg.get("stage"),
        "optimizer_step": step,
        "completed": completed,
        "sha256": digest,
        "bytes": checkpoint.stat().st_size,
    }
    write_json(checkpoint.parent / "training_config.json", cfg)
    write_json(checkpoint.parent / "latest.json", metadata)
    return checkpoint
