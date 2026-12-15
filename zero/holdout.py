"""Compare checkpoint predictions on the same fresh games, weighting each game equally."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from core import encode, network, restore


def compare(run, models):
    meta = json.loads((run/'result.json').read_text())
    info, training = meta['selfplay'], meta['training']
    # The new games occupy the final consecutive block in the replay window.
    # Reject sparse legacy windows, where this offset would be ambiguous.
    offset = training['games'] - info['games']
    holdout = np.array(training['validation_games']) - offset
    if holdout.min() < 0 or holdout.max() >= info['games']:
        raise ValueError('requires a complete replay window with a fresh holdout')
    with np.load(run/'samples.npz') as data:
        keep = np.isin(data['groups'], holdout)
        if keep.sum() != training['validation']:
            raise ValueError('replay holdout does not match saved counts')
        b, pi, z, groups, left = [data[k][keep] for k in ('b','pi','z','groups','remaining')]
    lengths = np.array(info.get('prefix_lengths', [0]*info['games']))
    resumed = lengths[groups] > 0
    features, ids = encode(b)
    out = dict(validation=run.name, models={})
    for f in models:
        model = network('cuda' if torch.cuda.is_available() else 'cpu')
        restore(model, f)
        model.eval()
        dev = next(model.parameters()).device
        metrics = []
        with torch.no_grad():
            for i in range(0, len(b), 512):
                sl = slice(i,i+512)
                p, v, cutoff, draw = model(torch.as_tensor(features[sl], device=dev),
                                           torch.as_tensor(left[sl], device=dev))
                p = p.masked_fill(torch.as_tensor(ids[sl]<0, device=dev), -1e9).log_softmax(1)
                ce = -(p.cpu().numpy()*pi[sl]).sum(1)
                risk = cutoff.sigmoid()
                tie = (1-risk)*draw.sigmoid()
                ev = (1-risk-tie)*v - info['penalty']*risk - info['draw_cost']*tie
                metrics.append(np.stack((ce, (ev.cpu().numpy()-z[sl])**2), axis=1))
        metrics = np.concatenate(metrics)
        row = dict(sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        for name, selection in [('standard', ~resumed), ('resumed', resumed)]:
            subset = np.unique(groups[selection])
            if not len(subset):
                continue
            game_means = [metrics[groups == g].mean(0) for g in subset]
            ce, mse = np.mean(game_means, axis=0)
            row[name] = dict(games=len(subset), positions=int(selection.sum()),
                             policy_ce=float(ce), reward_mse=float(mse))
        out['models'][f.parent.name] = row
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('models', type=Path, nargs='+')
    args = p.parse_args()
    print(json.dumps(compare(args.run, args.models), indent=2))
