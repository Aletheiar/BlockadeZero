"""Fit legal policy targets and final outcomes from the side to act."""
import argparse
import copy
import json
import time

import numpy as np
import torch
from torch.nn import functional as fn

from core import CACHE, ROOT, DRAW_COST, PENALTY, TIMEOUT_COSTS, capped_target, advance, encode, network, start, transform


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
    z[z == 0] = -DRAW_COST
    return b, np.eye(21, dtype=np.float32)[moves], z, np.array(groups), np.ones(len(b), np.int32)


def fit(model, data, epochs, batch, lr, seed, opt_state=None, policy_only=False, fresh_games=None,
        validation=None, hybrid_start=None, focus=None):
    device = next(model.parameters()).device
    b, pi, z, groups, remaining = data
    x, ids = encode(b)
    assert np.isfinite(pi).all() and np.allclose(pi.sum(1), 1) and not pi[ids < 0].any()
    assert np.isin(z, np.array([-c for c in TIMEOUT_COSTS]+[-1,-DRAW_COST,1],np.float32)).all() and remaining.min() > 0
    left = torch.as_tensor(remaining, device=device)
    x, pi, mask, z = [torch.as_tensor(a, device=device) for a in (x, pi, ids < 0, z)]
    rng = np.random.default_rng(seed)
    games = rng.permutation(np.unique(groups))
    if len(games) < 2:
        raise ValueError('need two games for a whole-game split')
    # Only new games can provide positions not previously seen in replay.
    eligible = games if fresh_games is None else games[games >= groups.max()+1-fresh_games]
    holdout = eligible[:max(1, len(eligible)//10)].copy()
    if fresh_games is not None:
        capped = np.intersect1d(eligible, np.unique(groups[capped_target(z.cpu().numpy())]))
        if len(capped) >= 2 and not np.isin(holdout, capped).any():
            holdout[-1] = rng.choice(capped)
    if validation is not None:
        holdout = np.asarray(validation)
        if not len(holdout) or not np.isin(holdout, eligible).all():
            raise ValueError('invalid validation games')
    valid = np.isin(groups, holdout)
    policy_weight = None
    if focus is not None:
        focus = focus[~valid[focus]]
        policy_weight = torch.ones(len(groups), device=device)
        policy_weight[torch.as_tensor(focus, device=device)] = 16.
    # PUCT risk labels come from PUCT games. Hybrid risk is calibrated
    # separately at turn boundaries, where it is used for reranking.
    puct = torch.as_tensor(groups < hybrid_start, device=device) if hybrid_start is not None else None
    train, test = [torch.as_tensor(np.flatnonzero(a), device=device) for a in (~valid, valid)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, fused=device.type=='cuda')
    if opt_state is not None:
        # AZ01-03 predate the risk head. Preserve existing Adam moments and
        # let Adam initialize only the newly appended parameters.
        params = opt_state['param_groups'][0]['params']
        if len(list(model.parameters()))-len(params) in (2, 6):
            params.extend(range(len(params), len(list(model.parameters()))))
        optimizer.load_state_dict(opt_state)
        for group in optimizer.param_groups:
            group['lr'] = lr

    def loss(idx, symmetry=0):
        xx, p, illegal = transform(x[idx], pi[idx], mask[idx], symmetry)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type=='cuda'):
            logits, value, risk, draw = model(xx, left[idx])
        logp = fn.log_softmax(logits.float().masked_fill(illegal, -1.e9), dim=1)
        capped = capped_target(z[idx])
        drawn = z[idx] == -DRAW_COST
        outcome = ((value.float()-z[idx]).square() * ~(capped | drawn)).mean()
        risk_loss = fn.binary_cross_entropy_with_logits(risk.float(), capped.float(), reduction='none')
        if puct is not None:
            risk_loss = risk_loss * puct[idx]
        draw_loss = fn.binary_cross_entropy_with_logits(draw.float(), drawn.float(), reduction='none')
        ce = -(p*logp).sum(1)
        if policy_weight is not None:
            ce = ce*policy_weight[idx]
        return ce.mean(), outcome, risk_loss.mean(), (draw_loss * ~capped).mean()

    @torch.no_grad()
    def evaluate():
        model.eval()
        metrics = sum(torch.stack(loss(i))*len(i) for i in test.split(batch))/len(test)
        if not torch.isfinite(metrics).all():
            raise FloatingPointError(metrics)
        return metrics.tolist()

    t = time.monotonic()
    info = dict(games=len(games), train=len(train), validation=len(test), before=evaluate(), epochs=[],
                validation_games=holdout.tolist(), validation_capped_samples=int(capped_target(z[test]).sum()))
    if focus is not None:
        info.update(focus_actions=len(focus), focus_weight=16)
    print('training', info, flush=True)
    best = float('inf')
    for epoch in range(epochs):
        model.train()
        for idx in train[torch.randperm(len(train), device=device)].split(batch):
            optimizer.zero_grad(set_to_none=True)
            policy, value, risk, draw = loss(idx, rng.integers(8))
            (policy if policy_only else policy + value + PENALTY*risk + DRAW_COST*draw).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        info['epochs'].append(evaluate())
        p, v, r, d = info['epochs'][-1]
        score = p if policy_only else p + v + PENALTY*r + DRAW_COST*d
        if score < best:
            best = score
            info['selected_epoch'] = epoch+1
            weights = copy.deepcopy(model.state_dict())
            moments = copy.deepcopy(optimizer.state_dict())
        print('epoch', epoch+1, info['epochs'][-1], round(time.monotonic()-t, 2), flush=True)
    info['seconds'] = time.monotonic()-t
    if device.type == 'cuda':
        info['peak_MiB'] = torch.cuda.max_memory_allocated()/2**20
    model.load_state_dict(weights)
    return info, moments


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
