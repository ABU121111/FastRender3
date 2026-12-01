"""Paired proxy-to-RGB bridge on stock Wan2.2 TI2V-5B."""

import argparse
import json
import math
import random
import re
import tempfile
import time
from pathlib import Path

import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from artifacts import OUTPUT_ROOT, checkpoint_path, save_latest_checkpoint
from diffsynth.diffusion.training_module import DiffusionTrainingModule
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from diffsynth.utils.data import save_video

from prompt_rewrite import format_proxy_prompt, read_prompt_index, tokenize_prompt_batch
from proxy_types import PROXY_TYPES, validate_proxy_type
from solar_pairs import SolarPairs, curriculum_records, read_clip, read_ref, segment_ranges
from validation import load_validation_cases, save_validation_videos


def fix_reference(latent, reference):
    return torch.cat((reference, latent[:, :, 1:]), dim=2)


def endpoint_loss(prediction, target, model_frames, frame_counts):
    # The first latent is fixed, and the last latent covers up to four real frames.
    error = (prediction[:, :, 1:] - target[:, :, 1:]).square()
    full, last = error[:, :, :-1], error[:, :, -1:]
    weights = error.new_tensor([(4 - (model_frames - count)) / 4 for count in frame_counts])
    latent_axes = (1, 2, 3, 4)
    numerator = full.sum(dim=latent_axes) + weights * last.sum(dim=latent_axes)
    denominator = full[0].numel() + weights * last[0].numel()
    return (numerator / denominator).mean()


def load_config(path, stage=None):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    # Independent experiments need independent stage handoffs. All still live
    # below output/, with one replaceable checkpoint per experiment.
    name = cfg.get("experiment_name")
    if name is not None and (not isinstance(name, str) or re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) is None):
        raise ValueError("experiment_name must be a simple lowercase name")
    output = OUTPUT_ROOT / name if name else OUTPUT_ROOT
    cfg["output_dir"] = str(output)
    if cfg.get("default_proxy_type") is not None:
        validate_proxy_type(cfg["default_proxy_type"])
    if stage is None:
        return cfg

    curriculum = cfg.get("curriculum")
    if curriculum is None:
        raise ValueError("Training with --stage needs a curriculum in the config")
    cfg.update(curriculum[stage])
    cfg["output_dir"] = str(output)
    cfg["stage"] = stage
    if stage == "short":
        cfg["segments_per_video"] = curriculum["segments_per_video"]
    else:
        cfg["init_lora"] = str(checkpoint_path(output))
    return cfg


def validate_video_shape(cfg):
    if cfg["frames"] < 5 or cfg["frames"] % 4 != 1 or cfg["width"] % 32 or cfg["height"] % 32:
        raise ValueError("Wan2.2 TI2V requires 4k+1 frames and spatial dimensions divisible by 32")
    source = cfg.get("source_frames", cfg["frames"])
    ranges = segment_ranges(source, cfg.get("segments_per_video", 1))
    lengths = (end - start for start, end in ranges)
    if any(length < 2 or not 0 <= cfg["frames"] - length <= 3 for length in lengths):
        raise ValueError("Every clip needs at least two real frames and zero to three padded frames")


class ProxyBridge(DiffusionTrainingModule):
    def __init__(self, cfg, device, *, init_lora=None):
        super().__init__()
        if cfg.get("prompt_index"):
            header = read_prompt_index(cfg["prompt_index"], header_only=True)
            self.prompt_padding_floor = header["rewritten"]["max_tokens"]
        else:
            self.prompt_padding_floor = 512
        root = Path(cfg["model_dir"])
        index = json.loads((root / "diffusion_pytorch_model.safetensors.index.json").read_text())
        shards = sorted(set(index["weight_map"].values()))
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=[
                ModelConfig(path=[str(root / name) for name in shards]),
                ModelConfig(path=str(root / "Wan2.2_VAE.pth")),
                ModelConfig(path=str(root / "models_t5_umt5-xxl-enc-bf16.pth")),
            ],
            tokenizer_config=ModelConfig(path=str(root / "google" / "umt5-xxl")),
            redirect_common_files=False,
        )
        self.pipe.freeze_except([])
        self.pipe.dit = self.add_lora_to_model(
            self.pipe.dit, cfg["lora_targets"], cfg["lora_rank"], upcast_dtype=torch.float32
        )
        self.endpoint_probability = cfg["endpoint_probability"]
        self.bridge_sigma = cfg["bridge_sigma"]
        self.model_frames = cfg["frames"]
        if init_lora is not None:
            self.restore_lora(init_lora)

    @torch.no_grad()
    def encode_batch(self, videos, *, model_frames=None):
        prepared = []
        for frames in videos:
            if model_frames is not None:
                # Wan's causal VAE consumes one initial frame, then groups of four.
                padding = model_frames - len(frames)
                if not 0 <= padding <= 3:
                    raise ValueError(f"Cannot pad {len(frames)} real frames to {model_frames} frames")
                frames = frames + [frames[-1]] * padding
            prepared.append(self.pipe.preprocess_video(frames, device="cpu")[0])
        return self.pipe.vae.encode(prepared, device=self.pipe.device, tiled=False)

    @torch.no_grad()
    def conditions(self, proxies, references, prompts, *, model_frames):
        proxy = self.encode_batch(proxies, model_frames=model_frames)
        reference = self.encode_batch(([frame] for frame in references))
        ids, mask = tokenize_prompt_batch(self.pipe.tokenizer, prompts, self.prompt_padding_floor)
        ids, mask = ids.to(self.pipe.device), mask.to(self.pipe.device)
        context = self.pipe.text_encoder(ids, mask)
        context = context.masked_fill(~mask.bool().unsqueeze(-1), 0)
        return proxy, reference, context

    def endpoint(self, state, progress, reference, context, checkpoint=False):
        inputs = fix_reference(state.to(torch.bfloat16), reference.to(torch.bfloat16))
        timestep = inputs.new_tensor([1000.0 * (1.0 - progress)])
        velocity = self.pipe.model_fn(
            dit=self.pipe.dit, latents=inputs, timestep=timestep, context=context,
            fuse_vae_embedding_in_latents=True, use_gradient_checkpointing=checkpoint,
        )
        prediction = inputs.float() - (1.0 - progress) * velocity.float()
        return fix_reference(prediction, reference.float())

    def forward(self, pairs, progress=None, checkpoint=True):
        if isinstance(pairs, dict):
            pairs = (pairs,)
        source, reference, context = self.conditions(
            [pair["proxy"] for pair in pairs],
            [pair["reference"] for pair in pairs],
            [format_proxy_prompt(pair["prompt"], pair.get("proxy_type")) for pair in pairs],
            model_frames=self.model_frames,
        )
        target = self.encode_batch(
            (pair["target"] for pair in pairs), model_frames=self.model_frames,
        ).float()
        if source.shape != target.shape or reference.shape != target[:, :, :1].shape:
            raise ValueError(f"Source/target/reference latent shape mismatch for {[pair['id'] for pair in pairs]}")
        # The default keeps the original two-point training behavior. Variant
        # entry points can override sample_progress without changing inference.
        if progress is None:
            progress = self.sample_progress()
        state = source.float()
        if progress:
            state = self.interpolate(state, target, progress)
        prediction = self.endpoint(state, progress, reference, context, checkpoint)
        return self.training_loss(prediction, target, pairs)

    def sample_progress(self):
        """Sample one bridge position shared by the local micro-batch."""
        return 0.0 if random.random() < self.endpoint_probability else 0.5

    def training_loss(self, prediction, target, pairs):
        frame_counts = [len(pair["target"]) for pair in pairs]
        return endpoint_loss(prediction, target, self.model_frames, frame_counts)

    def interpolate(self, source, target, progress):
        state = torch.lerp(source, target, progress)
        sigma = self.bridge_sigma * math.sqrt(progress * (1.0 - progress))
        return state + sigma * torch.randn_like(state) if sigma else state

    def export_lora(self, path):
        tensors = {key: param.detach().cpu().contiguous()
                   for key, param in self.pipe.dit.named_parameters() if param.requires_grad}
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            save_file(tensors, str(temporary_path))
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def restore_lora(self, path):
        expected = {key for key, param in self.pipe.dit.named_parameters() if param.requires_grad}
        tensors = load_file(path)
        if set(tensors) != expected:
            raise ValueError("Checkpoint does not match this Wan LoRA configuration")
        self.pipe.dit.load_state_dict(tensors, strict=False)

    @torch.no_grad()
    def render(self, proxy, reference, prompt, steps, *, proxy_type=None):
        # Validation uses the full held-out clip, including during short-window training.
        render_frames = 1 + 4 * ((len(proxy) - 1 + 3) // 4)
        source, anchor, context = self.conditions(
            [proxy], [reference], [format_proxy_prompt(prompt, proxy_type)], model_frames=render_frames,
        )
        prediction = self.endpoint(source, 0.0, anchor, context)
        if steps == 2:
            midpoint = torch.lerp(source.float(), prediction, 0.5)
            prediction = self.endpoint(midpoint, 0.5, anchor, context)
        video = self.pipe.vae.decode(prediction.to(torch.bfloat16), device=self.pipe.device, tiled=False)
        return self.pipe.vae_output_to_video(video[:, :, :len(proxy)])


def collate_pairs(rows):
    return tuple(rows)


def setup_data(cfg):
    prompts = read_prompt_index(cfg["prompt_index"]) if cfg.get("prompt_index") else None
    data = SolarPairs(
        cfg["dataset_dir"], cfg["selected_shards"], cfg.get("source_frames", cfg["frames"]),
        cfg["width"], cfg["height"], cfg["fps"], require_full_clip="source_frames" in cfg,
        segments=cfg.get("segments_per_video", 1), prompts=prompts, typed_proxies=cfg.get("typed_proxies", False),
        default_proxy_type=cfg.get("default_proxy_type"),
    )
    if "expected_pairs" in cfg and len(data.records) != cfg["expected_pairs"]:
        raise ValueError(f"Expected {cfg['expected_pairs']} source pairs, found {len(data.records)}")
    prepared_manifest = cfg.get("prepared_curriculum_manifest") or cfg.get("stage1_manifest")
    if prepared_manifest:
        manifest = json.loads(Path(prepared_manifest).read_text())
        manifest_stage = manifest.get("stage", "short")
        if cfg.get("stage") != manifest_stage:
            raise ValueError(f"Prepared dataset is for stage {manifest_stage}, got {cfg.get('stage')}")
        curriculum = cfg["curriculum"]
        original_ids = manifest["source_keys"]
        if len(original_ids) != manifest["source_count"] or len(set(original_ids)) != len(original_ids):
            raise ValueError("Invalid original-video catalog in curriculum manifest")
        selected = curriculum_records(
            [(None, key, None) for key in original_ids],
            curriculum["short_source_pairs"], curriculum["split_seed"], manifest_stage,
        )
        selected_ids = [record[1] for record in selected]
        by_id = {record[1]: record for record in data.records}
        if selected_ids != manifest["selected_ids"] or set(by_id) != set(selected_ids):
            raise ValueError("Prepared video IDs do not match the reference curriculum split")
        data.records = [by_id[key] for key in selected_ids]
    elif cfg.get("stage"):
        curriculum = cfg["curriculum"]
        data.records = curriculum_records(
            data.records, curriculum["short_source_pairs"], curriculum["split_seed"], cfg["stage"],
        )
    return data


def training_loop(cfg, bridge_class=ProxyBridge):
    accelerator = Accelerator(
        mixed_precision="bf16",
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        kwargs_handlers=[DistributedDataParallelKwargs(broadcast_buffers=False)],
    )
    set_seed(cfg["seed"], device_specific=True)
    validation = cfg.get("validation")
    validation_every = cfg.get("validation_every", cfg["save_every"])
    if not isinstance(validation_every, int) or validation_every < 0:
        raise ValueError("validation_every must be a nonnegative integer; 0 uses external final rendering")
    validation_cases = (
        load_validation_cases(validation, default_proxy_type=cfg.get("default_proxy_type"))
        if accelerator.is_main_process else []
    )
    dataset = setup_data(cfg)
    micro_batch_size = cfg.get("micro_batch_size", 1)
    if micro_batch_size < 1:
        raise ValueError("micro_batch_size must be positive")
    global_batch = micro_batch_size * accelerator.num_processes * cfg["gradient_accumulation_steps"]
    expected_batch = cfg.get("global_batch_size", global_batch)
    if global_batch != expected_batch:
        raise ValueError(f"Actual global batch {global_batch} differs from configured {expected_batch}")
    loader = DataLoader(
        dataset, batch_size=micro_batch_size, shuffle=True, drop_last=cfg.get("drop_last", True),
        num_workers=cfg["data_workers"], collate_fn=collate_pairs,
        generator=torch.Generator().manual_seed(cfg["seed"]),
        persistent_workers=cfg["data_workers"] > 0,
    )
    model = bridge_class(cfg, accelerator.device, init_lora=cfg.get("init_lora"))
    trainable = list(model.trainable_modules())
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    steps = 0
    out = Path(cfg["output_dir"])
    if accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=True)
        if cfg.get("stage"):
            lengths = sorted({end - start for start, end in dataset.frame_ranges})
            print(
                f"Stage: {cfg['stage']}  Source pairs: {len(dataset.records)}  "
                f"Training segment lengths: {lengths}  Initial LoRA: {cfg.get('init_lora', 'new')}",
                flush=True,
            )
        print(
            f"Source frames: {dataset.frames}  FPS: {dataset.fps}  "
            f"Source clip duration: {dataset.frames / dataset.fps:.3f}s  "
            f"VAE input frames: {cfg['frames']}  Batches per epoch: {len(loader)}",
            flush=True,
        )
        print(
            f"Samples: {len(dataset)}  Trainable parameters: {sum(p.numel() for p in trainable):,}  "
            f"GPUs: {accelerator.num_processes}  Micro-batch/GPU: {micro_batch_size}  "
            f"Accumulation: {cfg['gradient_accumulation_steps']}  Global batch: {global_batch}",
            flush=True,
        )
    started_at = time.monotonic()
    optimizer.zero_grad()
    for epoch in range(cfg["epochs"]):
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        model.train()
        # Use fixed VAE and text-encoder inference behavior throughout training.
        accelerator.unwrap_model(model).pipe.vae.eval()
        accelerator.unwrap_model(model).pipe.text_encoder.eval()
        for pairs in loader:
            with accelerator.accumulate(model):
                loss = model(pairs)
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable, cfg["gradient_clip"])
                optimizer.step()
                optimizer.zero_grad()
            if not accelerator.sync_gradients:
                continue
            steps += 1
            if steps == 1 or steps % cfg["log_every"] == 0:
                mean_loss = accelerator.reduce(loss.detach(), reduction="mean").item()
                components = getattr(accelerator.unwrap_model(model), "loss_components", {})
                components = {
                    name: accelerator.reduce(value, reduction="mean").item()
                    for name, value in components.items()
                }
                if not math.isfinite(mean_loss):
                    raise RuntimeError(f"Non-finite loss at optimizer step {steps}: {mean_loss}")
                if accelerator.is_main_process:
                    elapsed = time.monotonic() - started_at
                    details = "".join(f" {name}={value:.6f}" for name, value in components.items())
                    print(f"epoch={epoch+1} step={steps} bridge_loss={mean_loss:.5f}{details} elapsed_s={elapsed:.1f}", flush=True)
            if steps % cfg["save_every"] == 0:
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    bridge = accelerator.unwrap_model(model)
                    save_latest_checkpoint(bridge, cfg, steps)
                    if validation_cases and validation_every and steps % validation_every == 0:
                        save_validation_videos(bridge, cfg, validation_cases, out, steps)
                if validation:
                    accelerator.wait_for_everyone()
            if steps >= cfg["max_steps"]:
                break
        if steps >= cfg["max_steps"]:
            break
    if cfg.get("stage") and steps != cfg["max_steps"]:
        raise RuntimeError(f"Stage {cfg['stage']} ended at step {steps}, expected {cfg['max_steps']}")
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        bridge = accelerator.unwrap_model(model)
        save_latest_checkpoint(bridge, cfg, steps, completed=True)
        if validation_cases and validation_every and steps % validation_every:
            save_validation_videos(bridge, cfg, validation_cases, out, steps)
    accelerator.end_training()


def main(bridge_class=ProxyBridge, default_config="configs/train_magpie_full_b32.json"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=default_config)
    sub = parser.add_subparsers(dest="mode", required=True)
    train = sub.add_parser("train")
    check = sub.add_parser("preflight")
    for command in (train, check):
        command.add_argument("--stage", choices=("short", "full"))
    check.add_argument("--sample", type=int, default=0)
    render = sub.add_parser("render")
    render.add_argument("--proxy", required=True)
    render.add_argument("--proxy-type", choices=tuple(PROXY_TYPES), help="Prefix the prompt with this proxy's type and guidance")
    render.add_argument("--reference", required=True)
    render.add_argument("--prompt", required=True)
    render.add_argument("--lora", required=True)
    render.add_argument("--output", required=True)
    render.add_argument("--steps", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    cfg = load_config(args.config, getattr(args, "stage", None))
    if args.mode in ("train", "preflight") and "pixel_loss" in cfg and bridge_class is ProxyBridge:
        raise ValueError("pixel_loss requires train_bridge_perceptual.py or launch/train/perceptual.sh")
    validate_video_shape(cfg)
    if args.mode in ("train", "preflight") and cfg.get("init_lora") and not Path(cfg["init_lora"]).is_file():
        raise FileNotFoundError(f"Full stage needs the short-stage LoRA: {cfg['init_lora']}")
    if args.mode in ("train", "preflight") and cfg.get("stage") == "full":
        metadata_path = checkpoint_path(cfg["output_dir"]).with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("stage") != "short" or not metadata.get("completed"):
            raise ValueError("Full-stage training needs a completed short-stage checkpoint in output/ckpt")
    if args.mode == "train":
        training_loop(cfg, bridge_class=bridge_class)
    elif args.mode == "preflight":
        set_seed(cfg["seed"])
        dataset = setup_data(cfg)
        sample = dataset[args.sample]
        model = bridge_class(cfg, "cuda", init_lora=cfg.get("init_lora"))
        loss = model(sample, progress=0.0)
        if not (loss.requires_grad and torch.isfinite(loss).item()):
            raise RuntimeError("One-step loss must be finite and connected to the LoRA graph")
        print(f"PREFLIGHT OK pairs={len(dataset)} sample={sample['id']} loss={loss.item():.6f} optimizer_steps=0", flush=True)
    else:
        size = (cfg["width"], cfg["height"])
        proxy_type = args.proxy_type or cfg.get("default_proxy_type")
        proxy, _ = read_clip(
            args.proxy, cfg.get("source_frames", cfg["frames"]), size, cfg["fps"],
            require_full_clip="source_frames" in cfg, proxy_type=proxy_type,
        )
        reference = read_ref(args.reference, size)
        model = bridge_class(cfg, "cuda").eval()
        model.restore_lora(args.lora)
        frames = model.render(proxy, reference, args.prompt, args.steps, proxy_type=proxy_type)
        save_video(frames, args.output, fps=cfg["fps"], quality=5)


if __name__ == "__main__":
    main()
