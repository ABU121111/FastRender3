#!/usr/bin/env python3
"""Exercise both bridge endpoints, backward, AdamW and LoRA export on one GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from contextlib import nullcontext
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from accelerate.utils import set_seed
from safetensors import safe_open
from train_bridge import ProxyBridge, load_config, setup_data, validate_video_shape
from prompt_rewrite import read_prompt_index
from solar_pairs import SolarPairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=['short', 'full'], default='short')
    parser.add_argument('--variant', choices=['latent', 'perceptual', 'mixed'], default='latent')
    parser.add_argument('--worst-case-pixel-frames', action='store_true',
                        help='Force the latest real RGB frames, exercising the longest VAE history')
    parser.add_argument('--selected-shards', help='Validate already prepared stage-one shards while the others download')
    args = parser.parse_args()
    cfg = load_config(args.config, args.stage)
    validate_video_shape(cfg)
    set_seed(cfg['seed'])
    if args.selected_shards:
        data = SolarPairs(cfg['dataset_dir'], args.selected_shards, cfg['source_frames'],
                          cfg['width'], cfg['height'], cfg['fps'], require_full_clip=True,
                          segments=cfg.get('segments_per_video', 1), prompts=read_prompt_index(cfg['prompt_index']),
                          default_proxy_type=cfg.get('default_proxy_type'))
        manifest_path = cfg.get('prepared_curriculum_manifest') or cfg['stage1_manifest']
        manifest = json.loads(Path(manifest_path).read_text())
        if not {row[1] for row in data.records}.issubset(set(manifest['selected_ids'])):
            raise RuntimeError('Early validation contains videos outside the selected curriculum split')
    else:
        data = setup_data(cfg)
    # Include 31-frame and 32-frame segments and the last segment, whose
    # decoder also verifies the complete 158-frame source video.
    sample_indices = [0, 1, 4, 5] if args.stage == 'short' else list(range(cfg['micro_batch_size']))
    pairs = tuple(data[sample_indices[i] if i < len(sample_indices) else i]
                  for i in range(cfg['micro_batch_size']))
    bridge_class = ProxyBridge
    if args.variant == 'perceptual':
        from train_bridge_perceptual import PerceptualProxyBridge
        bridge_class = PerceptualProxyBridge
    elif args.variant == 'mixed':
        from train_bridge_mixed import MixedProgressProxyBridge
        bridge_class = MixedProgressProxyBridge
    model = bridge_class(cfg, 'cuda', init_lora=cfg.get('init_lora'))
    trainable = list(model.trainable_modules())
    assert sum(parameter.numel() for parameter in trainable) == 314_880_000
    optimizer = torch.optim.AdamW(trainable, lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    model.train()
    model.pipe.vae.eval()
    model.pipe.text_encoder.eval()
    results = []
    progress_points = (0.0, 0.25, 0.5, 0.75) if args.variant == 'mixed' else (0.0, 0.5)
    for step, progress in enumerate(progress_points, 1):
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        def last_frames(frame_count, count, *, device, generator=None):
            start = max(1, frame_count-min(count, frame_count-1))
            return torch.arange(start, frame_count, device=device)

        selection = patch('train_bridge_perceptual.select_frames', side_effect=last_frames) if (
            args.variant == 'perceptual' and args.worst_case_pixel_frames
        ) else nullcontext()
        with selection:
            loss = model(pairs, progress=progress)
        if not loss.requires_grad or not torch.isfinite(loss).item():
            raise RuntimeError(f'Invalid smoke-test loss: {loss}')
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg['gradient_clip'])
        if not math.isfinite(grad_norm.item()) or grad_norm.item() <= 0:
            raise RuntimeError(f'Invalid LoRA gradient norm: {grad_norm}')
        optimizer.step()
        torch.cuda.synchronize()
        result = {'step': step, 'progress': progress, 'loss': loss.item(), 'gradient_norm': grad_norm.item(),
                  'seconds': time.monotonic()-started, 'peak_allocated_GiB': torch.cuda.max_memory_allocated()/2**30,
                  'peak_reserved_GiB': torch.cuda.max_memory_reserved()/2**30}
        results.append(result)
        print('SMOKE_STEP ' + json.dumps(result), flush=True)
    output = Path(cfg['output_dir']) / 'ckpt'
    output.mkdir(parents=True, exist_ok=True)
    # Smoke checks must not overwrite the completed checkpoint needed by stage two.
    with tempfile.TemporaryDirectory(prefix='.smoke-', dir=output) as tmp:
        checkpoint = Path(tmp)/'smoke.safetensors'
        model.export_lora(checkpoint)
        with safe_open(str(checkpoint), framework='pt', device='cpu') as file:
            expected = {name for name, parameter in model.pipe.dit.named_parameters() if parameter.requires_grad}
            if set(file.keys()) != expected:
                raise RuntimeError('Exported LoRA keys differ from trainable parameter keys')
    summary = {'stage': args.stage, 'variant': args.variant, 'samples': len(data), 'micro_batch_size': len(pairs), 'optimizer_steps': len(results), 'results': results,
               'config_sha256': hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
               'worst_case_pixel_frames': args.worst_case_pixel_frames,
               'sample_ids': [pair['id'] for pair in pairs],
               'init_lora': cfg.get('init_lora'), 'frames': cfg['frames'],
               'checkpoint_retained': False, 'torch': torch.__version__, 'cuda': torch.version.cuda}
    (output/'smoke.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('SINGLE_CARD_TRAINING_OK ' + str(output/'smoke.json'), flush=True)


if __name__ == '__main__':
    main()
