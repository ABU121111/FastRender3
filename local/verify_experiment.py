#!/usr/bin/env python3
"""Reload a completed experiment and produce its five final held-out videos."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import av
import torch
from accelerate.utils import set_seed
from safetensors import safe_open

from artifacts import checkpoint_path, write_json
from train_bridge import ProxyBridge, load_config
from validation import load_validation_cases, save_validation_videos


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_video(path, cfg):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if abs(float(stream.average_rate) - cfg['fps']) > .05:
            raise RuntimeError(f'Wrong frame rate: {path}')
        count = 0
        for frame in container.decode(stream):
            if (frame.width, frame.height) != (cfg['width'], cfg['height']):
                raise RuntimeError(f'Wrong frame dimensions: {path}')
            count += 1
    if count != cfg['source_frames']:
        raise RuntimeError(f'Incomplete video: {path} ({count} frames)')
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', choices=['short', 'full'], required=True)
    args = parser.parse_args()
    cfg = load_config(args.config, args.stage)
    final = checkpoint_path(cfg['output_dir'])
    metadata = json.loads(final.with_suffix('.json').read_text())
    saved = json.loads((final.parent/'training_config.json').read_text())
    digest = sha256(final)
    if (metadata.get('stage') != args.stage or not metadata.get('completed')
            or metadata.get('optimizer_step') != cfg['max_steps'] or metadata.get('sha256') != digest
            or saved != cfg):
        raise RuntimeError('Final checkpoint/configuration does not match this completed experiment')
    total = 0
    with safe_open(str(final), framework='pt', device='cpu') as file:
        for key in file.keys():
            tensor = file.get_tensor(key)
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all().item():
                raise RuntimeError(f'Invalid LoRA tensor: {key}')
            total += tensor.numel()
    if total != 314_880_000:
        raise RuntimeError(f'Wrong LoRA parameter count: {total}')
    cases = load_validation_cases(cfg['validation'], default_proxy_type=cfg.get('default_proxy_type'))
    if len(cases) != 5:
        raise RuntimeError('Exactly five held-out cases are required')
    set_seed(cfg['seed'])
    started = time.monotonic()
    # All variants export the same generator. The extra training losses do not
    # participate in rendering. This checks strict LoRA keys on a fresh model.
    model = ProxyBridge(cfg, 'cuda', init_lora=str(final)).eval()
    save_validation_videos(model, cfg, cases, cfg['output_dir'], cfg['max_steps'])
    stage_name = 'stage1' if args.stage == 'short' else 'stage2'
    folder = Path(cfg['output_dir'])/'validation'/stage_name
    index = json.loads((folder/'cases.json').read_text())
    if ([row['id'] for row in index['cases']] != cfg['validation']['cases']
            or index.get('checkpoint_sha256') != digest or index.get('denoiser_steps') != 1):
        raise RuntimeError('Final validation index does not match the completed checkpoint')
    videos = []
    for row in index['cases']:
        path = folder/row['generated']
        count = check_video(path, cfg)
        videos.append({'path': str(path), 'frames': count, 'sha256': sha256(path)})
        # Comparison inputs share the existing data bytes; links are confined
        # to the repository output and the held-out inputs remain across stages.
        for field, suffix in [('proxy', 'proxy.mp4'), ('first_frame', 'first_frame.png'), ('rgb_target', 'target.mp4')]:
            link = folder/f"{Path(row['generated']).stem}_{suffix}"
            link.symlink_to(Path(row[field]).resolve())
    receipt = {
        'experiment': cfg.get('experiment_name', 'original'), 'stage': args.stage,
        'optimizer_steps': cfg['max_steps'], 'checkpoint': str(final), 'sha256': digest,
        'checkpoint_metadata_verified': True, 'reload_verified': True,
        'validation_decode_verified': True, 'cases': [row['id'] for row in index['cases']],
        'videos': videos, 'validation_index': str(folder/'cases.json'),
        'validation_seconds': time.monotonic()-started,
    }
    write_json(Path(cfg['output_dir'])/f'{stage_name}_verified.json', receipt)
    print('EXPERIMENT_VERIFIED '+json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
