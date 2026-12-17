"""Calibrate timeout probabilities for full-turn play and score them by clock."""
import numpy as np
import torch
from torch.nn import functional as F

from core import advance, capped_target, encode, risk_features, start


@torch.no_grad()
def features(model, boards, left):
    model.eval()
    device = next(model.parameters()).device
    rows = []
    for lo in range(0, len(boards), 512):
        sl = slice(lo, lo+512)
        x = torch.as_tensor(encode(boards[sl])[0], device=device)
        clock = torch.as_tensor(left[sl], device=device)
        raw = model(x, clock)[2]
        rows.append(risk_features(x, clock, raw))
    return torch.cat(rows)


def metrics(y, p):
    return dict(n=len(y), actual=float(y.mean()), predicted=float(p.mean()),
                brier=float((p-y).square().mean()))


def calibrate(model, data, holdout, lv3_groups=None):
    b, _, z, groups, left = data
    use = b[:,228] == 5
    x = features(model, b[use], left[use])
    if lv3_groups is not None:
        indicator = torch.as_tensor(np.isin(groups[use], lv3_groups), device=x.device)
        x = torch.cat((x, indicator.float()[:,None]), 1)
    y = torch.as_tensor(capped_target(z[use]), device=x.device, dtype=torch.float32)
    test = torch.as_tensor(np.isin(groups[use], holdout), device=x.device)
    # Fit on training games only. Standardize before ridge regularization.
    train = x[~test]
    target = y[~test]
    mean = train.mean(0)
    scale = train.std(0).clamp_min(.01)
    mean[0], scale[0] = 0, 1
    design = (train-mean)/scale
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(design@w, target) + .02*w[1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        coef = w/scale
        coef[0] -= mean@coef
        if not torch.isfinite(coef).all():
            raise FloatingPointError('invalid calibration')
        model.hybrid_risk.copy_(coef[:7])
        model.lv3_offset.fill_(0)
        if lv3_groups is not None:
            model.lv3_offset.copy_(coef[7])
        return dict(train_turns=len(train), weights=coef.tolist(),
                    raw=metrics(y[test],x[test,1].sigmoid()),
                    calibrated=metrics(y[test],(x[test]@coef).sigmoid()))


def score_clocks(match, parent, model):
    # No fitting: compare both checkpoints on exactly the same turn starts.
    boards, labels, left = [], [], []
    for moves, area in zip(match['actions'], match['areas']):
        b = start(1)
        r = match['limit']
        for m in moves:
            if b[0,228] == 5:
                if r in (120, 60, 20, 5, 1):
                    boards.append(b[0].copy())
                    labels.append(area[0] == 0)
                    left.append(r)
                r -= 1
            advance(b, [m])
        assert b[0,229:].tolist() == area
    if not left:
        return {}
    boards, left = np.array(boards), np.array(left)
    y = torch.tensor(labels, device=next(model.parameters()).device, dtype=torch.float32)
    out = {}
    for name, net in [('parent',parent), ('current',model)]:
        x = features(net, boards, left)
        offset = net.lv3_offset if match['opponent'] == 'LV3' else 0
        p = (x@net.hybrid_risk + offset).sigmoid()
        for clock in sorted(set(left),reverse=True):
            mask = torch.as_tensor(left == clock,device=x.device)
            out.setdefault(str(clock),{})[name] = metrics(y[mask],p[mask])
    return out


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path
    from arena import verify
    from core import network, restore

    parser = argparse.ArgumentParser(description='Rescore saved games without updating weights.')
    parser.add_argument('parent', type=Path)
    parser.add_argument('current', type=Path)
    parser.add_argument('matches', nargs='+', type=Path)
    args = parser.parse_args()
    nets = []
    for path in (args.parent, args.current):
        net = network('cuda' if torch.cuda.is_available() else 'cpu')
        restore(net,path)
        nets.append(net)
    results = {}
    for path in args.matches:
        match = json.loads(path.read_text())
        verify(match['actions'], match['areas'])
        results[path.name] = score_clocks(match,*nets)
    print(json.dumps(results, indent=2))
