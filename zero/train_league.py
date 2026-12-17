"""One hybrid training iteration with frozen opponents and a disjoint arena."""
import argparse
import json
import time

import numpy as np
import torch

from arena import arena, verify
from audit import audit
from calibration import calibrate, score_clocks
from core import CACHE, network, restore
from fit import fit
from league import focus_indices, generate, prepare, sha
from publish import publish
from run import replay
from diagnostics import run as diagnose


def split(info):
    # A stall and its source must stay together, even when sides are swapped.
    rng = np.random.default_rng(info['seed'])
    chosen = []
    for source in ('g14', 'self', 'historical', 'lv3'):
        ids = np.flatnonzero(np.array(info['sources']) == source)
        chosen.extend(rng.choice(ids, max(1,len(ids)//10), replace=False))
    return np.flatnonzero(np.isin(info['families'], chosen))


def train(n, workers):
    if n < 10:
        raise ValueError('league starts at AZ10')
    out = CACHE/f'az{n:02d}'
    if (out/'result.json').exists():
        return out
    seed = 231000+n
    parent = CACHE/f'az{n-1:02d}'
    history = CACHE/f'az{n-2:02d}'
    torch.manual_seed(seed)
    extended = n >= 11
    branches = n == 12 or n >= 15
    diagnostics = diagnose(out/'diagnostics',workers) if n == 13 else None
    cost = diagnostics['selected'] if diagnostics else float(
        json.loads((parent/'result.json').read_text())['selfplay']['penalty'])
    stage = n if n >= 13 else 0
    batches = generate(out/'league',parent/'model.pt',history/'model.pt',seed,workers,extended,branches,stage)
    info = prepare(out, batches, parent/'model.pt', 96, seed, cost)
    checked = verify(json.loads((out/'games.json').read_text()), info['areas'])
    start = time.monotonic()
    # Keep the two exploratory PUCT anchors, plus the most recent league.
    paths = [CACHE/'az08/samples.npz', CACHE/'az09/samples.npz']
    if n > 10:
        paths.append(parent/'samples.npz')
    data = replay([*paths, out/'samples.npz'])
    old = network('cuda')
    restore(old, parent/'model.pt')
    model = network('cuda')
    model.load_state_dict(old.state_dict())
    model.cost.fill_(cost)
    model.strategy.fill_(max(0,stage-13))
    opt = torch.load(parent/'optimizer.pt', map_location='cpu', weights_only=True)
    val = split(info)
    offset = int(data[3].max()+1-info['games'])
    anchor_games = sum(json.loads((p.parent/'result.json').read_text())['selfplay']['games'] for p in paths[:2])
    focus = focus_indices(info, data[3]-offset) if branches else None
    training, moments = fit(model, data, 4, 512, .00012, seed, opt, fresh_games=info['games'],
                            validation=val+offset, hybrid_start=anchor_games, focus=focus)
    fresh = tuple(a[-info['samples']:] for a in data)
    if branches:
        # Deliberately non-greedy alternatives would skew deployed risk estimates.
        normal = np.array(info['sources'])[fresh[3]-offset] != 'forks'
        fresh = tuple(a[normal] for a in fresh)
    lv3_groups = np.flatnonzero(np.array(info['sources']) == 'lv3')+offset if extended else None
    if stage:
        sources = np.array(json.loads((parent/'result.json').read_text())['selfplay']['sources'])
        prior = (data[3] >= anchor_games) & (data[3] < offset)
        keep = np.flatnonzero(prior)
        keep = keep[sources[data[3][keep]-anchor_games] != 'forks']
        fresh = tuple(np.concatenate((a[keep],f)) for a,f in zip(data,fresh))
        lv3_groups = np.r_[lv3_groups, anchor_games+np.flatnonzero(sources == 'lv3')]
    training['calibration'] = calibrate(model, fresh, val+offset, lv3_groups)
    training['extended_search'] = extended
    print('calibration',training['calibration'],flush=True)
    torch.save(model.state_dict(),out/'model.pt')
    torch.save(moments,out/'optimizer.pt')
    result = dict(parent=info['parent'],model=sha(out/'model.pt'),gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),selfplay=info,verified=checked,training=training,
                  replay=[sha(p) for p in paths],lr=.00012,batch=512,optimizer=sha(parent/'optimizer.pt'))
    if diagnostics:
        result['diagnostics'] = diagnostics
    games, audit_seed = (12,846271) if 13 <= n <= 15 else (24,2840232)
    for name, opponent in [('G14','G14-browser'),('LV3','LV3')]:
        match = arena(model,games,0,audit_seed,180,baseline=opponent,mode='hybrid',
                      workers_count=workers,extended=extended)
        match['risk_by_clock'] = score_clocks(match, old, model)
        result[name] = match
        print(name, match['risk_by_clock'], flush=True)
    result['seconds'] = info['seconds']+time.monotonic()-start
    tmp = out/'result.tmp'
    tmp.write_text(json.dumps(result, indent=2)+'\n')
    tmp.replace(out/'result.json')
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('first', type=int)
    p.add_argument('--rounds', type=int, default=1)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--publish', action='store_true')
    args = p.parse_args()
    for n in range(args.first, args.first+args.rounds):
        folder = train(n,args.workers)
        audit(folder)
        if args.publish:
            publish(folder)
