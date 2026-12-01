#!/usr/bin/env python3
"""Use all source annotations to preserve the reference UMT5 padding floor."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt_rewrite import rewrite_prompt, token_stats, tokenize_prompt_batch, SCHEMA
from diffsynth.models.wan_video_text_encoder import HuggingfaceTokenizer

ROOT = Path(os.environ.get('FASTRENDER_ROOT', Path(__file__).resolve().parents[1]))
DATA_ROOT = Path(os.environ.get('FASTRENDER_DATA_ROOT', ROOT / 'data'))
INDEX = DATA_ROOT / 'SolarRenderer-Data/train/index.jsonl'
OUTPUT = DATA_ROOT / 'FastRender/magpie_prompts.jsonl'
TOKENIZER = Path(os.environ.get('FASTRENDER_MODEL_DIR', ROOT / 'model/Wan2.2-TI2V-5B')) / 'google/umt5-xxl'


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = HuggingfaceTokenizer(str(TOKENIZER), clean='whitespace')
    rows = [json.loads(line) for line in INDEX.open()]
    rows = [row for row in rows if row['source'] == 'magpie']
    if len(rows) != 30597:
        raise RuntimeError(f'Expected 30,597 source annotations, got {len(rows)}')
    originals, rewritten, output_rows = [], [], []
    for start in range(0, len(rows), 64):
        batch = rows[start:start + 64]
        prompts = [rewrite_prompt(row['prompt'], row.get('training_input')) for row in batch]
        _, original_mask = tokenize_prompt_batch(tokenizer, [row['prompt'] for row in batch])
        _, rewritten_mask = tokenize_prompt_batch(tokenizer, prompts)
        original_counts = original_mask.sum(dim=1).tolist()
        counts = rewritten_mask.sum(dim=1).tolist()
        originals.extend(original_counts)
        rewritten.extend(counts)
        output_rows.extend({'id': row['clip_id'].removeprefix('magpie/'), 'prompt': prompt, 'tokens': count}
                           for row, prompt, count in zip(batch, prompts, counts, strict=True))
        if start % 2048 == 0:
            print(f'Prompt annotations {min(start+64, len(rows))}/{len(rows)}', flush=True)
    header = {'schema': SCHEMA, 'count': len(rows), 'original': token_stats(originals), 'rewritten': token_stats(rewritten)}
    temporary = OUTPUT.with_suffix('.jsonl.part')
    with temporary.open('w', encoding='utf-8') as destination:
        destination.write(json.dumps(header) + '\n')
        for row in output_rows:
            destination.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(OUTPUT)
    print(json.dumps(header, indent=2), flush=True)
    print(f'PROMPT_INDEX_READY {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
