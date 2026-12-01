#!/usr/bin/env python3
"""Resume the pinned SolarRenderer train index from the domestic HF mirror."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import requests

ROOT = Path(os.environ.get('FASTRENDER_ROOT', Path(__file__).resolve().parents[1]))
REVISION = '607df0191a6b928694a4abb226e262a279105f3b'
URL = f'https://hf-mirror.com/datasets/Enderfga/SolarRenderer-Data/resolve/{REVISION}/train/index.jsonl'
OUTPUT = Path(os.environ.get('FASTRENDER_DATA_ROOT', ROOT / 'data')) / 'SolarRenderer-Data/train/index.jsonl'
INDEX_BYTES = 248320561
INDEX_SHA256 = '8809a2000980c8dd0b207ec338b1483da5a78259ef03558581e0a08d1643f951'


def verified(path):
    if not path.is_file() or path.stat().st_size != INDEX_BYTES:
        return False
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest() == INDEX_SHA256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if verified(output):
        print(f'INDEX_VERIFIED {output} sha256={INDEX_SHA256}', flush=True)
        return
    part = output.with_suffix(output.suffix + '.part')
    for attempt in range(1, 8):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset >= INDEX_BYTES:
                if verified(part):
                    part.replace(output)
                    break
                part.unlink()
                offset = 0
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            url = URL + f'?download=true&attempt={time.time_ns()}'
            with requests.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                if offset and response.status_code != 206:
                    offset = 0
                    part.unlink(missing_ok=True)
                mode = 'ab' if offset else 'wb'
                with part.open(mode) as target:
                    for block in response.iter_content(8 * 1024 * 1024):
                        if block:
                            target.write(block)
            if not verified(part):
                if part.stat().st_size >= INDEX_BYTES:
                    part.unlink()
                raise RuntimeError('Pinned train index size/SHA256 mismatch')
            part.replace(output)
            break
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(2 * attempt, 15))
    rows = [json.loads(line) for line in output.open() if line.strip()]
    magpie = [row for row in rows if row.get('source') == 'magpie']
    if len(magpie) != 30597:
        raise RuntimeError(f'Expected 30597 Magpie rows, found {len(magpie)}')
    receipt = output.with_suffix('.verified.json')
    receipt.write_text(json.dumps({'url': URL, 'revision': REVISION, 'bytes': output.stat().st_size,
                                   'rows': len(rows), 'magpie_rows': len(magpie),
                                   'sha256': INDEX_SHA256}, indent=2) + '\n')
    print(f'INDEX_READY {output} rows={len(rows)} magpie={len(magpie)}', flush=True)


if __name__ == '__main__':
    main()
