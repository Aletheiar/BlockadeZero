// Replay the five paired series and isolate the empty-turn failure in historical G14.
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const rules = require('../az/rules');
const {engine} = require('../az/game');
const reference = require('./results/az05-g14.json');
const data = require('./results/az05-matched.json');
const legacy = {...reference, player:'AZ05', opponent:'G14-original'};
assert.equal(reference.model, data.model);
assert.equal(data.model, require('./results/az05.json').model);
assert.equal(data.engineHash, require('../evaluation.json').engineHash);
for (const field of ['games','seed','limit']) assert.equal(reference[field],data[field]);
const cases = [];

function replay(moves) {
  let s = rules.init(), t = 0, ap = 5;
  const starts = [];
  for (const [index, m] of moves.entries()) {
    assert(!s.end);
    if (ap === 5) starts.push(index);
    if (m !== 675) {
      assert(rules.legal(s,t).includes(m));
      s = rules.step(s,t,m);
    }
    if (--ap === 0 || m === 675) { t ^= 1; ap = 5; }
  }
  return {s,t,starts,ap};
}

for (const series of [legacy,...data.matches]) {
  const counts = {wins:0,losses:0,draws:0,capped:0};
  assert.equal(series.actions.length,data.games);
  for (const [i,moves] of series.actions.entries()) {
    const side = i%2;
    if (i >= 2) {
      assert.deepEqual(moves.slice(0,10),reference.actions[i-side].slice(0,10));
      assert(moves.slice(0,10).every(m=>m<225));
    }
    const {s,starts,ap} = replay(moves);
    assert.deepEqual(s.end||[0,0],series.areas[i]);
    assert(starts.length<=data.limit);
    if (!s.end) {
      assert(starts.length===data.limit && ap===5);
      counts.capped++;
      continue;
    }
    const diff = s.end[side]-s.end[1-side];
    counts[diff>0?'wins':diff<0?'losses':'draws']++;
    if (series===legacy && diff>0) {
      const pass = starts.at(-2);
      assert.equal(moves[pass],675);
      assert.equal(starts.at(-1),pass+1);
      const before = replay(moves.slice(0,pass));
      assert.equal(before.t,1-side);
      assert(rules.capture(before.s,side));
      assert.equal(s.end[1-side],1);
      cases.push({id:i,seed:data.seed+Math.floor(i/2),moves:moves.slice(0,pass)});
    }
  }
  for (const k in counts) assert.equal(counts[k],series[k]);
  console.log(series.player,series.opponent,counts);
}

assert.equal(cases.length,13);
for (const opponent of ['G14-browser', ...(engine.playLevel ? ['G14-original','LV3'] : [])]) {
  const input = cases.map(c=>JSON.stringify(c)).join('\n')+'\n';
  const output = execFileSync(process.execPath,[require.resolve('./reference'),opponent],{input,encoding:'utf8'});
  const paths = output.trim().split('\n').map(line=>JSON.parse(line));
  assert.equal(paths.length,cases.length);
  for (const [i,path] of paths.entries()) {
    if (opponent==='G14-original') assert.deepEqual(path,[]);
    else {
      assert(path.length<=5);
      assert.deepEqual(replay(cases[i].moves.concat(path)).s.end,[1,1]);
    }
  }
  console.log(opponent,'verified',paths.length,'critical positions');
}
