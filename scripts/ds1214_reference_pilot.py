#!/usr/bin/env python3
"""Generate eight seeded synthetic 512-token DeepSeek score cases."""

import argparse
from pathlib import Path
import random

from ds1214_reference import save_json, validate_output_paths


SEED = 1214
LENGTH = 512
CASE_COUNT = 8
SITES = ('harbor', 'archive', 'orchard', 'workshop', 'library', 'observatory', 'greenhouse', 'warehouse')
ITEMS = ('glass', 'copper', 'paper', 'canvas', 'rubber', 'cedar', 'linen', 'steel')


def pilot_cases(tokenizer, seed):
    bos = tokenizer.token_to_id('<｜begin▁of▁sentence｜>')
    if bos != 0:
        raise ValueError('expected the DeepSeek tokenizer with BOS ID 0')
    cases = {}
    for case in range(CASE_COUNT):
        rng = random.Random(f'{seed}:{case}')
        blocks = []
        for i in range(32):
            site, destination = rng.sample(SITES, 2)
            item = rng.choice(ITEMS)
            n, m = rng.randrange(10, 170), rng.randrange(1, 9)
            blocks.append(rng.choice((
                f'At the {site}, Mira counted {n} {item} samples. She sent every {m}th sample to the '
                f'{destination} and recorded a separate note for the ones that stayed.',
                f'| Station | Material | Count | Teams |\n| {site} | {item} | {n} | {m} |\n'
                f'Check row {i + 1} before forwarding the worksheet to the {destination}.',
                f'```python\nstock = {{"{site}": {n}, "{destination}": {m}}}\n'
                f'batches, remainder = divmod(stock["{site}"], stock["{destination}"])\n```',
                f'“Can we move all {n} boxes?” asked Lee. “Not in one trip,” came the reply. '
                f'The {destination} has {m} carts, and the crew at the {site} is still sorting the {item}.',
            )))
        encoded = tokenizer.encode('\n\n'.join(blocks), add_special_tokens=False).ids
        if len(encoded) < LENGTH - 1:
            raise ValueError('synthetic text did not reach 512 tokens')
        cases[f'pilot {case + 1}'] = {'ids': [bos, *encoded[:LENGTH - 1]]}
    return {'read': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer', required=True, type=Path, help='checkpoint tokenizer.json')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--output', required=True, type=Path, help='bitcmp read-input JSON (token IDs only)')
    args = parser.parse_args()
    try:
        validate_output_paths((('--output', args.output),), inputs=(args.tokenizer,))
        from tokenizers import Tokenizer

        save_json(args.output, pilot_cases(Tokenizer.from_file(str(args.tokenizer)), args.seed))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
