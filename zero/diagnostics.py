"""Frozen AZ12 diagnostics. No evaluation prefixes may enter training."""
import json
import time
from pathlib import Path
from arena import arena, count_turns, verify
from core import CACHE, ROOT, network, restore
from league import openings, sha


def cutoff(path, n):
    left = n
    ap = 0
    for k,m in enumerate(path):
        ap += 1
        if m == 675 or ap == 5:
            left -= 1
            ap = 0
            if not left:
                return path[:k+1]
    return path


def summary(match, limit):
    stats = dict(wins=0,losses=0,draws=0,capped=0)
    for i, (moves, area) in enumerate(zip(match['actions'],match['areas'])):
        a,b = area[i%2],area[1-i%2]
        if not a or len(cutoff(moves,limit)) < len(moves):
            stats['capped'] += 1
        else:
            stats['wins' if a>b else 'losses' if a<b else 'draws'] += 1
    return stats


def run(out,workers=8):
    out.mkdir(parents=True, exist_ok=True)
    model = network('cuda')
    ckpt = CACHE/'az12/model.pt'
    restore(model, ckpt)
    ref = json.loads((ROOT/'zero/results/az12-hybrid-G14-browser-2840232.json').read_text())
    assert sha(ckpt)==ref['model']
    prefixes = ref['actions'][:12]
    assert all(count_turns(p)==180 for p in prefixes) and ref['areas'][:12]==[[0,0]]*12
    report = dict(parent=ref['model'], cost_trials={})
    def play(name, starts, seed, limit, cost):
        file = out/(name+'.json')
        if not file.exists():
            print('starting',name,flush=True)
            t = time.monotonic()
            model.cost.fill_(cost)
            data = arena(model,len(starts),0,seed,limit,mode='hybrid',extended=True,
                         prefixes=starts,workers_count=workers)
            data.update(parent=ref['model'],cost=cost,seconds=time.monotonic()-t)
            tmp=file.with_suffix('.tmp')
            tmp.write_text(json.dumps(data))
            tmp.replace(file)
        data=json.loads(file.read_text())
        assert (data['parent'],data['cost'],data['seed'],data['limit'])==(ref['model'],cost,seed,limit)
        assert len(data['actions'])==len(starts)
        assert all(g[:len(p)]==p for g,p in zip(data['actions'],starts))
        verify(data['actions'],data['areas'])
        return data
    long = play('continuation',prefixes,602713,540,1.5)
    report['continuation']={str(k):summary(long,k) for k in (240,360,540)}
    print(report,flush=True)
    starts=[p for p in openings(6,603013) for _ in range(2)]
    for cost in (.3,.5,1.5):
        trial=play('cost-'+str(cost),starts,603013,180,cost)
        report['cost_trials'][str(cost)]=summary(trial,180)
    def rank(key):
        a=report['cost_trials'][key]
        return (a['wins']-a['losses'], -a['capped'], -float(key))
    report['selected']=float(max(report['cost_trials'],key=rank))
    (out/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)
    return report


if __name__=='__main__':
    run(CACHE/'az13/diagnostics')
