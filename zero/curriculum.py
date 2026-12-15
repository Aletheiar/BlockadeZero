"""Sample one live turn boundary per historical *training* game."""
import argparse
import json
from pathlib import Path

import numpy as np

from core import ROOT
from search import initial_boards


def sample(seed):
    rng = np.random.default_rng(seed)
    starts = []
    for generation in (13, 14):
        folder = ROOT / f'runs/self{generation}'
        if json.loads((folder/'config.json').read_text())['opponent'] != 'self':
            raise ValueError(f'{folder} is not a self-play run')
        for game in json.loads((folder/'games.json').read_text()):
            turns = game['actions']
            if len(turns) < 3:
                continue
            k = int(rng.integers(max(1, len(turns)*4//10), len(turns)*85//100+1))
            seq = []
            for turn in turns[:k]:
                if len(turn) > 5:
                    raise ValueError('invalid AP budget')
                seq.extend(turn)
                if len(turn) < 5:
                    seq.append(675)
            starts.append(seq)
    boards = initial_boards(starts)
    print('starts', len(starts), 'unique', len(np.unique(boards, axis=0)),
          'side B', int(boards[:, 227].sum()), 'prefix actions', sum(map(len, starts)))
    return starts


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output', type=Path)
    p.add_argument('--seed', type=int, default=231009)
    args = p.parse_args()
    prefixes = sample(args.seed)
    with args.output.open('xb') as f:
        f.write(json.dumps(prefixes, separators=(',', ':')).encode() + b'\n')
