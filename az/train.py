"""Self-play -> replay buffer -> fit PUCT visits and final outcomes -> JS weights."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        def head(n):
            return nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 16),
                                 nn.ReLU(), nn.Linear(16, 1))
        self.policy, self.value = head(53), head(24)

    def export(self, file, generation, guard, **meta):
        def layers(head):
            return [dict(w=m.weight.detach().flatten().tolist(), b=m.bias.detach().tolist())
                    for m in head if isinstance(m, nn.Linear)]
        dump(file, dict(generation=generation, valueHint=0.55 if guard else 0, **meta,
                        policy=layers(self.policy), value=layers(self.value)))

def dump(path, obj):
    path.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False), encoding='utf-8')

def read_samples(folders):
    training, validation = [], []
    for folder in folders:
        records = json.loads((folder/'games.json').read_text())
        for rec in records:
            idx = rec['index']
            buf = np.fromfile(folder/f'{idx}.bin', dtype='<f4')
            offset = 0
            for _ in range(rec['samples']):
                n, outcome = int(buf[offset]), buf[offset+1]
                rows = buf[offset+2:offset+2+n*55].reshape(n, 55)
                assert np.isclose(rows[:, -1].sum(), 1)
                (validation if idx % 10 == 0 else training).append((rows, outcome))
                offset += 2 + n*55
            assert offset == len(buf)
    def batch(data):
        x = np.zeros((len(data), max(len(r) for r,_ in data), 55), dtype='f')
        x[:, :, -2] = -1e9
        target = np.zeros(len(data), dtype='f')
        for i,(r,z) in enumerate(data):
            x[i,:len(r)] = r
            target[i] = z
        return torch.from_numpy(x), torch.from_numpy(target)
    return batch(training), batch(validation)

def losses(model, x, z):
    # The fixed heuristic is a logit offset, never a value or policy label.
    logits = model.policy(x[:, :, :53]).squeeze(-1) + x[:, :, -2]
    pi = x[:, :, -1]
    kl = F.kl_div(logits.log_softmax(1), pi, reduction='batchmean')
    v = model.value(x[:, 0, :24]).squeeze(-1).tanh()
    return kl, F.mse_loss(v, z)

def main():
    p = argparse.ArgumentParser()
    for name, default in dict(rounds=8, games=160, workers=12, sims=32, limit=100,
                              seed=712000, epochs=5, buffer=3, batch=192).items():
        p.add_argument('--'+name, type=int, default=default)
    p.add_argument('--out', type=Path, default=Path('runs'))
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--guard-from', type=int, default=9,
                   help='First generation to train with tactical defense and blended value targets')
    args = p.parse_args()
    if min(args.rounds, args.games, args.workers, args.sims, args.limit, args.epochs, args.buffer,
           args.batch, args.guard_from)<1 or args.games<2:
        p.error('positive parameters and at least 2 games required')
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    model = Model().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.001)
    def folder(r):
        return args.out / f'r{r:02d}'
    for r in range(1, args.rounds+1):
        d = folder(r)
        d.mkdir(parents=True, exist_ok=True)
        guard = r >= args.guard_from
        if (d/'games.json').exists():
            saved = json.loads((d/'config.json').read_text())
            if saved.get('guard', False) != guard:
                p.error('guard schedule changed, use a new --out directory')
        ckpt = d/'train.pt'
        if ckpt.exists():
            state = torch.load(ckpt, weights_only=True, map_location='cpu')
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['opt'])
            torch.set_rng_state(state['rng'])
            model.export(d/'model.json', r, guard)
            continue
        start = time.time()
        if not (d/'games.json').exists():
            cfg = dict(opponent='self', out=str(d), seed=args.seed+(r-1)*10000,
                       games=args.games, workers=args.workers, sims=args.sims, limit=args.limit,
                       model=str(folder(r-1)/'model.json') if r>1 else None, guard=guard)
            dump(d/'config.json', cfg)
            result = subprocess.check_output(['node', str(HERE/'matches.js'), str(d/'config.json')],text=True)
            print('selfplay', r, result.strip(),flush=True)
        first = max(args.guard_from if guard else 1, r-args.buffer+1)
        (x,z),(xv,zv) = read_samples([folder(i) for i in range(first, r+1)])
        x,z,xv,zv = (tensor.to(args.device) for tensor in (x,z,xv,zv))
        def validate():
            with torch.no_grad():
                return [round(v.item(), 5) for v in losses(model,xv,zv)]
        before = validate()
        for _ in range(args.epochs):
            for idx in torch.randperm(len(x)).to(args.device).split(args.batch):
                kl, mse = losses(model, x[idx], z[idx])
                opt.zero_grad()
                (kl+mse).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2)
                opt.step()
        after = validate()
        assert np.isfinite(after).all()
        model.export(d/'model.json', r, guard)
        metrics = dict(round=r,train=len(x),validation=len(xv),before_kl_mse=before,
                       after_kl_mse=after,seconds=round(time.time()-start,2),
                       epochs=args.epochs,batch=args.batch,buffer=args.buffer,device=str(x.device))
        dump(d/'metrics.json', metrics)
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state()),d/'tmp.pt')
        (d/'tmp.pt').replace(ckpt)
        print(metrics,flush=True)

if __name__ == '__main__':
    main()
