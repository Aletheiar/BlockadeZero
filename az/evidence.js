// Replay all recorded turns with an implementation independent of the LV3 engine.
// --collect additionally packages two freshly generated evaluation directories.
const fs=require('node:fs');
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {engine,dir}=require('./game');
const rules=require('./rules');
const path=require('node:path');
const {rng}=require('./matches');
const model=require('../model.json');
const digest=s=>createHash('sha256').update(s).digest('hex');
const modelHash=digest(JSON.stringify(model));
const collect=process.argv[2]==='--collect';
const archive=collect?{generation:model.generation,modelHash,engineHash:digest(fs.readFileSync(path.join(dir,'engine.js'))),games:[]}:
  JSON.parse(fs.readFileSync('evaluation.json','utf8'));
assert.equal(archive.modelHash,modelHash);
if(collect) {
  for(const folder of process.argv.slice(3)) {
    const config=JSON.parse(fs.readFileSync(path.join(folder,'config.json')));
    assert(['lv3','model'].includes(config.opponent));
    let opponent='LV3';
    if(config.opponent==='model') {
      const other=JSON.parse(fs.readFileSync(config.other));
      opponent='G'+other.generation;
      assert.equal(digest(JSON.stringify(other)),digest(JSON.stringify(require('../models/'+opponent+'.json'))));
    }
    assert(!config.noNet&&!config.portable);
    assert.equal(digest(JSON.stringify(JSON.parse(fs.readFileSync(config.model)))),modelHash);
    const logs=JSON.parse(fs.readFileSync(path.join(folder,'games.json')));
    assert.equal(logs.length,config.games);
    for(const g of logs) archive.games.push({...g,opponent,opening:config.opening,limit:config.limit,sims:config.sims});
  }
}
const verifyBot=process.argv.includes('--verify-bots');
const create=require('./agent');
if(verifyBot) {
  assert(engine.playLevel,'LV3 engine required');
  assert.equal(digest(fs.readFileSync(path.join(dir,'engine.js'))),archive.engineHash);
}
const records={},historySet=new Set(),pairs=new Map();
for(const g of archive.games) {
  const history=[];
  let state=rules.init();
  assert.equal(g.actions.length,g.turns);
  assert(g.turns<=g.limit);
  const bot=verifyBot?create(engine,model,rng(g.seed)):null;
  const rival=g.opponent||'LV3';
  assert(/^(LV3|G[0-9]+)$/.test(rival));
  const other=verifyBot&&rival!=='LV3'?create(engine,require('../models/'+rival+'.json'),rng(g.seed+12345)):null;
  for(const [i,turn] of g.actions.entries()) {
    assert(!state.end && turn.length<=5);
    const side=i%2;
    if(verifyBot && i>=g.opening) {
      const expected=side===g.side?bot.search(state,side,{history,sims:g.sims,guard:true}).path:
        other?other.search(state,side,{history,sims:g.sims,guard:true}).path:engine.playLevel(state,side,[],2,history);
      assert.deepEqual(turn,expected);
    }
    history.push(rules.stamp(state,side));
    for(const m of turn) {
      assert(!state.end && rules.legal(state,side).includes(m));
      if(i<g.opening) assert(m<225);
      state=rules.step(state,side,m);
    }
  }
  assert.deepEqual(state.end,g.area);
  if(!state.end) assert.equal(g.turns,g.limit);
  assert(g.result===(state.end?Math.sign(state.end[g.side]-state.end[1-g.side]):0));
  const key=rival+'-'+g.opening+'-'+g.seed;
  const paired=pairs.get(key)||[];
  assert(!paired[g.side]);
  paired[g.side]=g.actions.slice(0,g.opening);
  pairs.set(key,paired);
  historySet.add(digest(JSON.stringify(g.actions)));
  const name=rival+'-'+(g.opening?'varied':'standard')+'-'+'AB'[g.side];
  const row=records[name]??={win:0,loss:0,draw:0,limit:0};
  row[!g.area?'limit':g.result===1?'win':g.result===-1?'loss':'draw']++;
}
for(const pair of pairs.values()) assert.deepEqual(pair[0],pair[1]);
assert(archive.games.length>0);
console.log('Verified',archive.games.length,'games,',historySet.size,'unique histories',records);
if(collect) fs.writeFileSync('evaluation.json',JSON.stringify(archive)+'\n');
