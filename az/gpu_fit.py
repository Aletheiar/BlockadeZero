"""CUDA policy/value fitting on complete previous self-play games."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from train import Model, dump, losses

def data(folders):
    groups = [[], []]
    for folder in folders:
        for game in json.loads((folder/'games.json').read_text()):
            raw = np.fromfile(folder/f"{game['index']}.bin", dtype='<f4')
            pos = 0
            turn = []
            for _ in range(game['samples']):
                n, z = int(raw[pos]), raw[pos+1]
                rows = raw[pos+2:pos+2+55*n].reshape(n,55)
                turn.append((rows,z))
                pos += 2+55*n
            assert pos == raw.size
            # Use only same-player samples within a game for the auxiliary
            # territory target. Tactical exits without search have no rows.
            for i,(rows,z) in enumerate(turn):
                values=[]
                for distance in (2,4,6):
                    if i+distance<len(turn):
                        f=turn[i+distance][0][0]
                        values.append(np.tanh(2.0*f[1]+f[7]-f[17]+f[9]-f[19]))
                target = 0.65*z+0.35*np.mean(values) if values else z
                groups[int(game['index']%10==0)].append((rows,target))
    def tensor(group):
        x = np.zeros((len(group), max(len(r) for r,_ in group),55), dtype=np.float32)
        x[:,:,53]=-1e9
        for i,(r,_) in enumerate(group):
            x[i,:len(r)] = r
        return torch.from_numpy(x), torch.tensor([z for _,z in group], dtype=torch.float32)
    return [tensor(group) for group in groups]

def fit(args):
    start=time.time()
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    (x,z),(u,v) = data(args.data)
    model=Model().to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, weights_only=True,map_location='cpu')['model'])
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    x,z,u,v=[a.to(device) for a in (x,z,u,v)]
    def evaluate():
        with torch.no_grad():
            return [float(a) for a in losses(model,u,v)]
    args.out.mkdir(parents=True,exist_ok=True)
    before=evaluate()
    best=float('inf')
    print('train / validation', len(x), len(u), before,flush=True)
    for epoch in range(args.epochs):
        for idx in torch.randperm(len(x), device=device).split(args.batch):
            kl,mse=losses(model,x[idx],z[idx])
            opt.zero_grad(set_to_none=True)
            (kl+mse).backward()
            nn.utils.clip_grad_norm_(model.parameters(),2)
            opt.step()
        val=evaluate()
        if sum(val)<best:
            best=sum(val)
            model.export(args.out/'model.json', args.generation, True, planner='beam')
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict()), args.out/'train.pt')
            info=dict(torch=str(torch.__version__),device=torch.cuda.get_device_name(),train=len(x),validation=len(u),
                      epoch=epoch+1,before=before,after=val,peakMiB=torch.cuda.max_memory_allocated()/2**20,
                      seed=args.seed,seconds=time.time()-start,folders=[str(f) for f in args.data])
            dump(args.out/'metrics.json',info)
        print(epoch+1,val,flush=True)
    assert np.isfinite(best)
    print(info)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path,nargs='+')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--generation',type=int,default=13)
    p.add_argument('--resume',type=Path)
    p.add_argument('--seed',type=int,default=14498)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--batch',type=int,default=512)
    fit(p.parse_args())
