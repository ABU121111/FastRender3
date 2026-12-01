#!/usr/bin/env python3
"""Download only the selected reference curriculum stage into compact tars."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import tarfile
import threading
import time

import requests

ROOT = Path(os.environ.get('FASTRENDER_DATA_ROOT', str(Path(__file__).resolve().parents[1] / 'data')))
DEST = ROOT / 'FastRender/stage1'
REVISION = '607df0191a6b928694a4abb226e262a279105f3b'
PRINT_LOCK = threading.Lock()
SUFFIXES = ('render.mp4', 'condition.mp4', 'first_frame.png', 'json')
CACHED_STAGE = None


def report(message):
    with PRINT_LOCK:
        print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def rounded(size):
    return (size + 511) // 512 * 512


def cached_sample_sizes(shard, rows):
    """Reuse pinned original headers from an already prepared other stage.

    Compact archives retain the publisher's headers verbatim. Their member sizes
    let us seek past excluded samples without downloading those headers again.
    Selected samples are still checked against the remote headers and index.
    """
    if CACHED_STAGE is None:
        return {}
    path = CACHED_STAGE / shard
    receipt = path.with_suffix('.verified.json')
    if not path.is_file() or not receipt.is_file():
        return {}
    saved = json.loads(receipt.read_text())
    if (saved.get('source_revision') != REVISION or saved.get('source_shard') != shard
            or path.stat().st_size != saved.get('bytes')):
        raise ValueError(f'Unverified cached source headers: {path}')
    indexed = {row['clip_id'].removeprefix('magpie/'): row for row in rows}
    with tarfile.open(path, 'r:') as archive:
        members = {entry.name: entry for entry in archive if entry.isfile()}
        sizes = {}
        for key in saved['selected_ids']:
            entries = [members[f'{key}.{suffix}'] for suffix in SUFFIXES]
            with archive.extractfile(entries[-1]) as metadata:
                if json.load(metadata) != indexed[key]:
                    raise ValueError(f'Cached metadata differs from pinned index: {key}')
            sizes[key] = sum(512 + rounded(entry.size) for entry in entries)
    return sizes


class Source:
    def __init__(self, shard, size):
        self.shard, self.size = shard, size
        self.session = requests.Session()
        self.url = None

    def resolve(self):
        url = f'https://hf-mirror.com/datasets/Enderfga/SolarRenderer-Data/resolve/{REVISION}/{self.shard}?download=true&resolve={time.time_ns()}'
        with self.session.get(url, stream=True, timeout=(25, 80)) as response:
            response.raise_for_status()
            self.url = response.url

    def get(self, offset, length):
        for attempt in range(8):
            try:
                if self.url is None:
                    self.resolve()
                end = min(offset + length - 1, self.size - 1)
                response = self.session.get(self.url, headers={'Range': f'bytes={offset}-{end}'}, stream=True, timeout=(25, 100))
                if response.status_code in (401, 403):
                    response.close()
                    self.url = None
                    raise RuntimeError('Refresh signed URL')
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    response.close()
                    raise RuntimeError(f'Unexpected range response at {offset}')
                return response
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(min(attempt + 1, 8))

    def header(self, offset):
        with self.get(offset, 512) as response:
            block = response.raw.read(512)
        if len(block) != 512:
            raise RuntimeError(f'Short tar header at {offset}')
        return tarfile.TarInfo.frombuf(block, 'utf-8', 'strict')


def prepare_shard(shard, rows, selected, size):
    path = DEST / shard
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_suffix('.verified.json')
    desired = [row['clip_id'].removeprefix('magpie/') for row in rows if row['clip_id'].removeprefix('magpie/') in selected]
    if path.is_file() and receipt.is_file():
        saved = json.loads(receipt.read_text())
        if saved['selected_ids'] == desired and path.stat().st_size == saved['bytes']:
            report(f'VERIFIED {path.name} pairs={len(desired)}')
            return
    partial = path.with_suffix('.tar.part')
    checkpoint = path.with_suffix('.progress.json')
    state = {'next_sample': 0, 'source_offset': 0, 'output_offset': 0, 'kept': 0}
    if checkpoint.exists() and partial.exists():
        state = json.loads(checkpoint.read_text())
    source = Source(shard, size)
    known_sizes = cached_sample_sizes(shard, rows)
    started = time.monotonic()
    report(f'START {path.name} source_pairs={len(rows)} selected={len(desired)} resume_sample={state["next_sample"]}')
    with partial.open('r+b' if partial.exists() else 'w+b') as destination:
        destination.truncate(state['output_offset'])
        destination.seek(state['output_offset'])
        for number in range(state['next_sample'], len(rows)):
            row = rows[number]
            key = row['clip_id'].removeprefix('magpie/')
            offset = state['source_offset']
            if key in selected:
                for attempt in range(8):
                    try:
                        destination.seek(state['output_offset'])
                        destination.truncate()
                        cursor = offset
                        with source.get(offset, min(128 * 1024 * 1024, source.size - offset)) as response:
                            for suffix in SUFFIXES:
                                header = response.raw.read(512)
                                if len(header) != 512:
                                    raise RuntimeError(f'Short selected header: {key}')
                                info = tarfile.TarInfo.frombuf(header, 'utf-8', 'strict')
                                if info.name != f'{key}.{suffix}' or not info.isfile():
                                    raise RuntimeError(f'Unexpected tar member: {info.name} != {key}.{suffix}')
                                destination.write(header)
                                remaining = rounded(info.size)
                                metadata = bytearray()
                                while remaining:
                                    block = response.raw.read(min(8 * 1024 * 1024, remaining))
                                    if not block:
                                        raise RuntimeError(f'Truncated selected member: {info.name}')
                                    destination.write(block)
                                    if suffix == 'json':
                                        metadata.extend(block)
                                    remaining -= len(block)
                                if suffix == 'json' and json.loads(metadata[:info.size]) != row:
                                    raise RuntimeError(f'Source metadata differs from pinned index: {key}')
                                cursor += 512 + rounded(info.size)
                        state['source_offset'] = cursor
                        state['kept'] += 1
                        break
                    except Exception as error:
                        if attempt == 7:
                            raise
                        report(f'RETRY {path.name} {key} {type(error).__name__}: {error}')
                        source.url = None
                        time.sleep(min(attempt + 1, 8))
            elif key in known_sizes:
                state['source_offset'] = offset + known_sizes[key]
            else:
                # Original index and tar use the same row order. Read only the
                # media headers; excluded videos are skipped with HTTP ranges.
                for suffix in SUFFIXES[:3]:
                    info = source.header(offset)
                    if info.name != f'{key}.{suffix}' or not info.isfile():
                        raise RuntimeError(f'Unexpected omitted member {info.name}, expected {key}.{suffix}')
                    offset += 512 + rounded(info.size)
                # The pinned publisher serializes each JSON exactly like its
                # index row. Verify that convention on every omitted sample.
                info = source.header(offset)
                if info.name != f'{key}.json':
                    raise RuntimeError(f'Unexpected JSON member {info.name}')
                offset += 512 + rounded(info.size)
                state['source_offset'] = offset
            state['next_sample'] = number + 1
            state['output_offset'] = destination.tell()
            destination.flush()
            atomic_json(checkpoint, state)
            if (number + 1) % 40 == 0:
                report(f'PROGRESS {path.name} scanned={number + 1}/{len(rows)} kept={state["kept"]}/{len(desired)} MiB={destination.tell()/2**20:.1f}')
        if state['kept'] != len(desired):
            raise RuntimeError(f'Wrong selected count for {path.name}')
        destination.write(b'\0' * 1024)
        destination.write(b'\0' * ((-destination.tell()) % 10240))
    digest = hashlib.sha256()
    with partial.open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b''):
            digest.update(block)
    partial.replace(path)
    atomic_json(receipt, {'source_revision': REVISION, 'source_shard': shard, 'selected_ids': desired, 'pairs': len(desired), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()})
    checkpoint.unlink(missing_ok=True)
    report(f'DONE {path.name} pairs={len(desired)} GiB={path.stat().st_size/2**30:.3f} elapsed_s={time.monotonic()-started:.1f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--limit-shards', type=int)
    parser.add_argument('--stage', choices=['short', 'full'], default='short')
    parser.add_argument('--config', help='Use this training config\'s dataset root and curriculum manifest')
    parser.add_argument('--reuse-excluded-from', type=Path,
                        help='Read pinned headers from existing compact stage media to skip excluded samples')
    args = parser.parse_args()
    stage_name = 'stage1' if args.stage == 'short' else 'stage2'
    global DEST, CACHED_STAGE
    CACHED_STAGE = args.reuse_excluded_from
    dataset_root = ROOT / 'FastRender'
    manifest_path = dataset_root / f'{stage_name}_manifest.json'
    cfg = None
    if args.config:
        cfg = json.loads(Path(args.config).read_text())
        cfg.update(cfg['curriculum'][args.stage])
        dataset_root = Path(cfg['dataset_dir'])
        manifest_path = Path(cfg.get('prepared_curriculum_manifest') or cfg['stage1_manifest'])
    DEST = dataset_root / stage_name
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('stage', 'short') != args.stage:
        raise ValueError(f'Manifest {manifest_path} is for a different stage')
    selected = set(manifest['selected_ids'])
    if len(selected) != manifest['selected_count']:
        raise ValueError('Manifest selected count does not match its unique video IDs')
    if cfg is not None:
        short_count = cfg['curriculum']['short_source_pairs']
        expected = short_count if args.stage == 'short' else manifest['source_count'] - short_count
        if manifest['selected_count'] != expected or cfg['expected_pairs'] != expected:
            raise ValueError('Training config and download manifest use different curriculum splits')
    groups = {}
    for line in (ROOT / 'SolarRenderer-Data/train/index.jsonl').open():
        row = json.loads(line)
        if row['source'] == 'magpie':
            groups.setdefault(row['shard'], []).append(row)
    sizes = {row['path']: row['size'] for row in json.loads((Path(__file__).parent/'hf-mirror_files.json').read_text())}
    items = list(groups.items())[:args.limit_shards] if args.limit_shards else list(groups.items())
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(prepare_shard, name, rows, selected, sizes[name]) for name, rows in items]
        for future in as_completed(futures):
            future.result()
    if not args.limit_shards:
        totals = [json.loads((DEST/name).with_suffix('.verified.json').read_text()) for name in groups]
        if sum(item['pairs'] for item in totals) != manifest['selected_count']:
            raise RuntimeError('Final selected pair count mismatch')
        atomic_json(dataset_root/f'{stage_name}_ready.json', {'pairs': sum(item['pairs'] for item in totals), 'shards': len(totals), 'bytes': sum(item['bytes'] for item in totals), 'source_revision': REVISION,
                    'manifest': str(manifest_path.resolve()), 'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest()})
    report(f'ALL_{stage_name.upper()}_DATA_READY')


if __name__ == '__main__':
    main()
