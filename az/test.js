const assert=require('node:assert/strict');
const reference=require('./game').engine;
const e=require('./rules');
const create=require('./agent');
const {rng}=require('./matches');
const model=process.argv[2]?JSON.parse(require('node:fs').readFileSync(process.argv[2],'utf8')):require('../model.json');
const random=rng(9510),agent=create(e,model,random);
const sort=a=>a.slice().sort((a,b)=>a-b);
function check(s,t,seq) {
  assert(seq.length<=5);
  for(const m of seq) {
    assert(!s.end && reference.legal(s,t).includes(m));
    s=reference.step(s,t,m);
  }
  return s;
}
let n=0, tactical=0;
for(let trial=0;trial<60;trial++) {
  let s=e.init();
  if(trial%2) s.p=[80,144];
  for(let k=0;k<180 && !s.end;k++) {
    const t=Math.floor(k/5)%2;
    assert.deepEqual(sort(e.legal(s,t)),sort(reference.legal(s,t)));
    if(k%10===0) {
      for(const solver of [e.cuts,e.capture]) {
        const candidate=solver(s,t);
        if(candidate) {
          const end=check(s,t,candidate.path).end;
          assert(end && end[t]>=end[1-t]);
          tactical++;
        }
      }
    }
    let moves=e.legal(s,t);
    const steps=moves.filter(m=>m<225);
    if(steps.length && random()<0.75) moves=steps;
    const m=moves[Math.floor(random()*moves.length)];
    const next=e.step(s,t,m);
    assert.deepEqual(next,reference.step(s,t,m));
    s=next;
    n++;
  }
}
assert(tactical>0);
if(model.config?.mixed) {
  // Reduced from a G13 defeat. No fixed construction zone contains
  // a winning cut. The successful turn must build, move, and build again.
  const s=e.init();
  s.p=[40,57];
  for(const m of [243,273,276,307,308,335,368,395,396,422,423,446,448,449,
                  450,451,453,454,473,496,498,500,502,503,506,508,531,534,
                  537,538,563,565,566]) s.w[m]=1;
  assert(!e.capture(s,1)&&!e.cuts(s,1));
  const {path}=agent.search(s,1);
  assert(path.some((m,i)=>m<225&&path.slice(0,i).some(n=>n>=225)));
  const result=check(s,1,path);
  assert(result.end&&result.end[1]>result.end[0]);
  const bridge=e.init();
  for(let y=0;y<15;y++) if(y!==7) bridge.w[e.edge(y*15+6,y*15+7)]=1;
  bridge.p=[110,114];
  assert(agent.planner.race(bridge,1)>0);
  assert(agent.planner.race(bridge,0)<0);
  const won=check(bridge,1,agent.search(bridge,1).path);
  assert.deepEqual(won.end,[105,120]);
  for(let remaining=0;remaining<=5;remaining++) {
    for(const state of [s,bridge,e.init()]) {
      const choice=agent.search(state,1,{remaining,sims:24});
      assert(choice.path.length<=remaining);
      check(state,1,choice.path);
    }
  }
}
for(const [a,b] of [[0,1],[31,16],[221,224],[112,113]]) {
  const s=e.init(); s.p=[a,b];
  const {path}=agent.search(s,0,{guard:true,sims:8});
  const result=check(s,0,path);
  assert(result.end && result.end[0]>result.end[1]);
}
for(let trial=0;trial<3;trial++) {
  let s=e.init(),history=[];
  for(let k=0;k<40&&!s.end;k++) {
    const t=k%2,z=agent.search(s,t,{guard:true,history,sims:12});
    if(z.rows) {
      assert(Number.isFinite(z.value));
      assert(Math.abs(z.rows.reduce((sum,row)=>sum+row[2],0)-1)<1e-6);
    }
    history.push(e.stamp(s,t));
    s=check(s,t,z.path);
  }
}
console.log('OK',n,'actions,',tactical,'tactical lines. Reference:',e===reference?'standalone':'local engine');
