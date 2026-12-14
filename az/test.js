const assert=require('node:assert/strict');
const reference=require('./game').engine;
const e=require('./rules');
const create=require('./agent');
const {rng}=require('./matches');
const model=require('../model.json');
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
