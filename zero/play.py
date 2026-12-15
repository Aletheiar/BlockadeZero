import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import torch

from core import network, restore
from search import selfplay


def generate(model, out, parent_hash, games, sims, seed, limit, starts=None):
    raw = starts.read_bytes() if starts else None
    prefixes = json.loads(raw) if raw is not None else None
    if starts and (not isinstance(prefixes, list) or not prefixes or
                   not all(isinstance(path, list) and all(type(m) is int and 0 <= m <= 675
                                                         for m in path) for path in prefixes)):
        raise ValueError('expected an array of starting positions in numeric action format')
    data, info, records = selfplay(model, games, sims, seed, limit, prefixes)
    if starts:
        info['starts_sha256'] = hashlib.sha256(raw).hexdigest()
        (out/'starts.json').write_bytes(raw)
    info['parent'] = parent_hash
    print('completed', info['completed'], 'samples', info['samples'], 'time', info['seconds'], flush=True)
    (out/'games.json').write_text(json.dumps(records))
    (out/'selfplay.json').write_text(json.dumps(info, indent=2)+'\n')
    np.savez_compressed(out/'samples.npz', **dict(zip(('b','pi','z','groups','remaining'), data)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--sims', type=int, default=32)
    p.add_argument('--games', type=int, default=128)
    p.add_argument('--seed', type=int, default=231001)
    p.add_argument('--limit', type=int, default=120)
    p.add_argument('--starts', type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = network('cuda')
    restore(model, args.model)
    generate(model, args.out, hashlib.sha256(args.model.read_bytes()).hexdigest(),
             args.games, args.sims, args.seed, args.limit, args.starts)
