import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import torch

from core import network
from search import selfplay


def generate(model, out, parent_hash, games, sims, seed, limit):
    data, info, records = selfplay(model, games, sims, seed, limit)
    info['parent'] = parent_hash
    print('completed', info['completed'], 'samples', info['samples'], 'time', info['seconds'], flush=True)
    (out/'games.json').write_text(json.dumps(records))
    (out/'selfplay.json').write_text(json.dumps(info, indent=2)+'\n')
    np.savez_compressed(out/'samples.npz', **dict(zip(('b','pi','z','groups'), data)))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--sims', type=int, default=32)
    p.add_argument('--games', type=int, default=128)
    p.add_argument('--seed', type=int, default=231001)
    p.add_argument('--limit', type=int, default=120)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    model = network('cuda')
    model.load_state_dict(torch.load(args.model, weights_only=True, map_location='cpu'))
    generate(model, args.out, hashlib.sha256(args.model.read_bytes()).hexdigest(), args.games, args.sims, args.seed, args.limit)
