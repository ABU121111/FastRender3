#!/usr/bin/env python3
"""Download pinned FastRender assets, resume partial files, and verify SHA-256."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import quote

import requests

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('FASTRENDER_ROOT', REPO))
MODEL_DIR = Path(os.environ.get('FASTRENDER_MODEL_DIR', ROOT / 'model/Wan2.2-TI2V-5B'))
DATA_ROOT = Path(os.environ.get('FASTRENDER_DATA_ROOT', ROOT / 'data'))
DATA_REVISION = '607df0191a6b928694a4abb226e262a279105f3b'
LOCK = threading.Lock()


def report(message):
    with LOCK:
        print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


def download(asset):
    path, url, expected_size, expected_sha = asset
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_name(path.name + '.verified.json')
    if path.is_file() and path.stat().st_size == expected_size and receipt.is_file():
        stored = json.loads(receipt.read_text())
        if stored.get('sha256') == expected_sha:
            report(f'VERIFIED {path.name}')
            return
    part = path.with_name(path.name + '.part')
    for attempt in range(1, 11):
        try:
            if path.is_file() and path.stat().st_size == expected_size:
                part = path
            offset = part.stat().st_size if part.exists() else 0
            digest = hashlib.sha256()
            if offset:
                with part.open('rb') as source:
                    for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
                        digest.update(block)
            started = time.monotonic()
            if offset < expected_size:
                headers = {'Range': f'bytes={offset}-'} if offset else {}
                report(f'START {path.name} offset={offset} size={expected_size}')
                # A unique query avoids serving an expired cached signed redirect.
                request_url = url + ('&' if '?' in url else '?') + f'download=true&attempt={time.time_ns()}'
                with requests.get(request_url, headers=headers, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    if offset and response.status_code != 206:
                        offset = 0
                        digest = hashlib.sha256()
                    with part.open('ab' if offset else 'wb') as target:
                        for block in response.iter_content(8 * 1024 * 1024):
                            if block:
                                target.write(block)
                                digest.update(block)
                if part.stat().st_size != expected_size:
                    raise RuntimeError(f'Wrong size: {part.stat().st_size} != {expected_size}')
            actual_sha = digest.hexdigest()
            if expected_sha and actual_sha != expected_sha:
                if part != path:
                    part.unlink()
                raise RuntimeError(f'SHA-256 mismatch: {actual_sha} != {expected_sha}')
            if part != path:
                os.replace(part, path)
            receipt.write_text(json.dumps({'size': expected_size, 'sha256': actual_sha, 'source': url}, indent=2) + '\n')
            report(f'DONE {path.name} GiB={expected_size / 2**30:.3f} elapsed_s={time.monotonic() - started:.1f}')
            return
        except Exception as error:
            report(f'RETRY {path.name} attempt={attempt} {type(error).__name__}: {error}')
            if attempt == 10:
                raise
            time.sleep(min(2 * attempt, 20))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['model', 'data'])
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    assets = []
    if args.kind == 'model':
        for entry in json.loads((REPO / 'local/modelscope_files.json').read_text())['Data']['Files']:
            name = entry['Path']
            if entry['Type'] != 'blob' or name.startswith(('assets/', 'examples/', '.')):
                continue
            url = 'https://modelscope.cn/api/v1/models/Wan-AI/Wan2.2-TI2V-5B/repo?Revision=master&FilePath=' + quote(name, safe='')
            assets.append((MODEL_DIR / name, url, entry['Size'], entry['Sha256']))
    else:
        entries = json.loads((REPO / 'local/hf-mirror_files.json').read_text())
        entries = entries[:args.limit] if args.limit else entries
        for entry in entries:
            name = entry['path']
            url = f'https://hf-mirror.com/datasets/Enderfga/SolarRenderer-Data/resolve/{DATA_REVISION}/{name}'
            assets.append((DATA_ROOT / 'SolarRenderer-Data' / name, url, entry['size'], entry['lfs']['oid']))
    report(f'ASSETS {args.kind} files={len(assets)} GiB={sum(a[2] for a in assets) / 2**30:.3f}')
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(download, assets))
    report(f'ALL_ASSETS_VERIFIED {args.kind}')


if __name__ == '__main__':
    main()
