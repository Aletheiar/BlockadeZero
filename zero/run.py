"""One offline AlphaZero iteration. Reuse only complete, matching self-play caches."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from arena import arena, verify
from core import DRAW_COST, PENALTY, network, restore
from fit import fit
from play import generate


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(paths):
    batches = []
    offset = 0
    for path in paths:
        with np.load(path) as data:
            b, pi, z, groups = [data[k] for k in ('b', 'pi', 'z', 'groups')]
            if 'remaining' in data:
                remaining = data['remaining']
            else:
                # Recover the pre-action clock from older time-ordered batches.
                report = json.loads((path.parent/'result.json').read_text())['selfplay']
                clock = np.full(report['games'], report['limit'], np.int32)
                remaining = np.empty(len(b), np.int32)
                for i, g in enumerate(groups):
                    remaining[i] = clock[g]
                    clock[g] -= int(b[i, 228] == 5)
                # A turn starts at AP=5, so its other steps share that clock.
                remaining += (b[:, 228] < 5)
        if not len(b):
            continue
        # Earlier rounds stored finished draws as zero. Unresolved games
        # were either excluded (AZ01-03) or labeled -1.5 (AZ04).
        z[z == 0] = -DRAW_COST
        batches.append((b, pi, z, groups + offset, remaining))
        offset += int(groups.max()) + 1
    if not batches:
        raise ValueError('no games reached separation')
    return tuple(map(np.concatenate, zip(*batches)))


def run(args):
    t = time.monotonic()
    torch.manual_seed(args.seed)
    print(torch.cuda.get_device_name(), flush=True)
    parent = network('cuda')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        raise FileExistsError('completed round, use another directory')
    if args.parent:
        restore(parent, args.parent)
    else:
        torch.save(parent.state_dict(), out/'initial.pt')
    parent_hash = sha(args.parent or out/'initial.pt')
    params = dict(games=args.games, sims=args.sims, seed=args.seed, limit=args.limit)
    if not (out/'samples.npz').exists():
        generate(parent, out, parent_hash, **params, starts=args.starts)
    info = json.loads((out/'selfplay.json').read_text())
    if (any(info[k] != v for k, v in params.items()) or info['parent'] != parent_hash
            or info.get('penalty') != float(parent.cost) or info.get('draw_cost') != DRAW_COST
            or info.get('starts_sha256') != (sha(args.starts) if args.starts else None)):
        raise ValueError('self-play configuration mismatch')
    checked = verify(json.loads((out/'games.json').read_text()), info['areas'])
    print(checked, flush=True)
    data = replay([*args.replay, out/'samples.npz'])
    model = network('cuda')
    model.load_state_dict(parent.state_dict())
    opt_state = torch.load(args.optimizer, map_location='cpu', weights_only=True) if args.optimizer else None
    training, optimizer = fit(model, data, args.epochs, args.batch, args.lr, args.seed, opt_state,
                              fresh_games=args.games)
    torch.save(model.state_dict(), out/'model.pt')
    torch.save(optimizer, out/'optimizer.pt')
    test = dict(games=args.pairs*2, sims=args.eval_sims,
                seed=args.seed+100000 if args.eval_seed is None else args.eval_seed,
                limit=args.eval_limit)
    extra = {'LV3': arena(model, **test, baseline='LV3')} if args.lv3 else {}
    vs_g14 = arena(model, **test)
    vs_parent = arena(model, **test, other=parent)
    result = dict(parent=parent_hash, model=sha(out/'model.pt'), gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), selfplay=info, verified=checked, training=training,
                  replay=[sha(p) for p in args.replay], lr=args.lr, batch=args.batch,
                  optimizer=sha(args.optimizer) if args.optimizer else None,
                  G14=vs_g14, previous=vs_parent, seconds=time.monotonic()-t, **extra)
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--parent', type=Path)
    p.add_argument('--starts', type=Path, help='JSON array of self-play opening prefixes')
    p.add_argument('--optimizer', type=Path)
    p.add_argument('--replay', type=Path, nargs='*', default=[])
    p.add_argument('--sims', type=int, default=32)
    p.add_argument('--games', type=int, default=128)
    p.add_argument('--seed', type=int, default=231001)
    p.add_argument('--limit', type=int, default=120)
    p.add_argument('--pairs', type=int, default=4)
    p.add_argument('--eval-limit', type=int, default=120)
    p.add_argument('--eval-sims', type=int, default=48)
    p.add_argument('--eval-seed', type=int, help='fixed paired opening set for every opponent')
    p.add_argument('--lv3', action='store_true', help='also evaluate the original LV3 on the same openings')
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--lr', type=float, default=.0005)
    p.add_argument('--epochs', type=int, default=5)
    run(p.parse_args())
