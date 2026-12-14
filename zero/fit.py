"""Fit legal policy targets and final outcomes from the side to act."""
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as fn

from core import CACHE, ROOT, advance, encode, network, start, transform


def demonstrations(paths):
    boards, moves, outcomes, groups = [], [], [], []
    count = 0
    for path in paths:
        for game in json.loads(path.read_text()):
            if not game['area']:
                continue
            b = start(1)
            for k, turn in enumerate(game['actions']):
                assert b[0, 227] == k % 2 and len(turn) <= 5
                for m in turn:
                    boards.append(b[0].copy())
                    moves.append(advance(b, [m])[0])
                if len(turn) < 5 and not b[0, 229]:
                    boards.append(b[0].copy())
                    moves.append(advance(b, [675])[0])
            assert b[0, 229:].tolist() == game['area']
            result = np.sign(game['area'][0] - game['area'][1])
            outcomes.extend([result] * (len(boards) - len(outcomes)))
            groups.extend([count] * (len(boards) - len(groups)))
            count += 1
    b = np.array(boards)
    z = np.array(outcomes, np.float32) * (1 - 2*b[:, 227].astype(np.float32))
    return b, np.eye(21, dtype=np.float32)[moves], z, np.array(groups)


def fit(model, data, epochs, batch, lr, seed, opt_state=None, policy_only=False):
    device = next(model.parameters()).device
    b, pi, z, groups = data
    x, ids = encode(b)
    assert np.isfinite(pi).all() and np.allclose(pi.sum(1), 1) and not pi[ids < 0].any()
    assert np.isin(z, [-1, 0, 1]).all()
    x, pi, mask, z = [torch.as_tensor(a, device=device) for a in (x, pi, ids < 0, z)]
    rng = np.random.default_rng(seed)
    games = rng.permutation(np.unique(groups))
    if len(games) < 2:
        raise ValueError('need two completed games for a whole-game split')
    valid = np.isin(groups, games[:max(1, len(games)//10)])
    train, test = [torch.as_tensor(np.flatnonzero(a), device=device) for a in (~valid, valid)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=device.type=='cuda')
    if opt_state is not None:
        optimizer.load_state_dict(opt_state)
        for group in optimizer.param_groups:
            group['lr'] = lr

    def loss(idx, symmetry=0):
        xx, p, illegal = transform(x[idx], pi[idx], mask[idx], symmetry)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type=='cuda'):
            logits, value = model(xx)
        logp = fn.log_softmax(logits.float().masked_fill(illegal, -1.e9), dim=1)
        return -(p*logp).sum(1).mean(), fn.mse_loss(value.float(), z[idx])

    @torch.no_grad()
    def evaluate():
        model.eval()
        metrics = sum(torch.stack(loss(i))*len(i) for i in test.split(batch))/len(test)
        if not torch.isfinite(metrics).all():
            raise FloatingPointError(metrics)
        return metrics.tolist()

    t = time.monotonic()
    info = dict(games=len(games), train=len(train), validation=len(test), before=evaluate(), epochs=[])
    print('training', info, flush=True)
    for epoch in range(epochs):
        model.train()
        for idx in train[torch.randperm(len(train), device=device)].split(batch):
            optimizer.zero_grad(set_to_none=True)
            policy, value = loss(idx, rng.integers(8))
            (policy if policy_only else policy + value).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        info['epochs'].append(evaluate())
        print('epoch', epoch+1, info['epochs'][-1], round(time.monotonic()-t, 2), flush=True)
    info['seconds'] = time.monotonic()-t
    if device.type == 'cuda':
        info['peak_MiB'] = torch.cuda.max_memory_allocated()/2**20
    return info, optimizer.state_dict()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=78121)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    print(torch.cuda.get_device_name(), flush=True)
    paths = [ROOT / f'runs/self{i}/games.json' for i in (13, 14)]
    model = network('cuda')
    torch.nn.init.zeros_(model.value[-2].weight)
    torch.nn.init.zeros_(model.value[-2].bias)
    data = demonstrations(paths)
    info, _ = fit(model, data, args.epochs, 512, .001, args.seed, policy_only=True)
    info.update(policy_only=True, seed=args.seed, sources=[p.relative_to(ROOT).as_posix() for p in paths],
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    torch.save(model.state_dict(), CACHE/'warm.pt')
    (CACHE/'warm.json').write_text(json.dumps(info, indent=2)+'\n')
