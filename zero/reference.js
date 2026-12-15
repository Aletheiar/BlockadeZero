// Cross-check games independently of the search helpers used by the bot.
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const fs = require('node:fs');
const {engine: e} = require('../az/game');
const create = require('../az/agent');
const {rng} = require('../az/matches');
const raw = fs.readFileSync(require.resolve('../models/G14.json'));
const digest = createHash('sha256').update(raw).digest('hex');
assert.equal(digest, '48a2b06d68844e38c5558f83f61bb3d68eb3164b01fa3452be7fdfd21c430d8b');
const model = JSON.parse(raw);
function replay(moves, check=false) {
  let s=e.init(), t=0, ap=5;
  const history=[], legal=[];
  for(const m of moves) {
    assert(!s.end);
    const list=e.legal(s,t).concat(675).sort((a,b)=>a-b);
    if(check) legal.push(list);
    assert(list.includes(m));
    if(ap===5) history.push(e.stamp(s,t));
    if(m!==675) s=e.step(s,t,m);
    if(--ap===0 || m===675) { t^=1; ap=5; }
  }
  return {s,t,ap,history,legal};
}
if(process.argv[2]==='verify') {
  const [games,areas] = JSON.parse(fs.readFileSync(0,'utf8'));
  for(const [i, moves] of games.entries()) {
    const {s} = replay(moves);
    assert.deepEqual(s.end||[0,0],areas[i]);
  }
  console.log(JSON.stringify({verified:games.length,actions:games.reduce((n,g)=>n+g.length,0)}));
} else if(process.argv[2]==='legal') {
  console.log(JSON.stringify(JSON.parse(fs.readFileSync(0,'utf8')).map(m=>replay(m,true).legal)));
} else {
  const opponent=process.argv[2]||'G14-browser';
  assert(['G14','G14-browser','G14-original','LV3'].includes(opponent));
  if(opponent==='G14-original'||opponent==='LV3') {
    assert(e.playLevel,'The original engine.js is required for this opponent');
  }
  const searchRules=opponent==='G14-original'?e:require('../az/rules');
  // Keep the bot RNG and the position history between turns.
  const bots = new Map();
  require('node:readline').createInterface({input:process.stdin}).on('line',line=>{
    const {id,seed,moves}=JSON.parse(line);
    if(!bots.has(id)) bots.set(id,create(searchRules,model,rng(seed)));
    const {s,t,ap,history}=replay(moves);
    assert(!s.end && ap===5);
    const seq=opponent==='LV3' ? e.playLevel(s,t,[],2,history)
      : bots.get(id).search(s,t,{history,guard:true,sims:96}).path;
    assert(seq.length<=5);
    console.log(JSON.stringify(seq));
  });
}
