const fs=require('node:fs'),path=require('node:path');
const {execFileSync}=require('node:child_process');
const [model,opponent='prior',games='40',sims='96',name='test',opening='0',seed='930000',workers='10',limit='120']=process.argv.slice(2);
const duel=opponent.endsWith('.json')&&fs.existsSync(opponent);
if(!model||!(duel||['random','prior','lv1','lv2','lv3'].includes(opponent))||!(+games>0&&+games%2===0&&+workers>0&&+sims>0)) {
  throw Error('node az/arena.js model.json prior|random|lv1|lv2|lv3|other.json even_games sims name opening_turns seed workers limit');
}
if(opponent.startsWith('lv')&&!require('./game').engine.playLevel) throw Error('LV1–3 require the original engine. Set BLOCKADE_DIR or use prior or random.');
const out=path.join('arena',name+'-'+(duel?'model':opponent));
if(fs.existsSync(path.join(out,'games.json'))) throw Error('Choose a new evaluation name or directory');
fs.mkdirSync(out,{recursive:true});
const cfg={out,model,opponent,games:+games,sims:+sims,workers:+workers,limit:+limit,seed:+seed,opening:+opening};
if(duel) {cfg.other=opponent;cfg.opponent='model';}
if(process.env.ZERO_USE_PORTABLE_RULES==='1') cfg.portable=true;
if(process.env.ZERO_NO_NET_SCORE==='1') cfg.noNet=true;
const file=path.join(out,'config.json');
fs.writeFileSync(file,JSON.stringify(cfg));
const summary=JSON.parse(execFileSync(process.execPath,[path.join(__dirname,'matches.js'),file],{encoding:'utf8'}));
const gamesLog=JSON.parse(fs.readFileSync(path.join(out,'games.json')));
for(const side of [0,1]) {
  const logs=gamesLog.filter(g=>g.side===side);
  const count=v=>logs.filter(g=>g.area&&g.result===v).length;
  summary['AB'[side]]={win:count(1),loss:count(-1),draw:count(0),limit:logs.filter(g=>!g.area).length};
}
fs.writeFileSync(path.join(out,'summary.json'),JSON.stringify(summary));
console.log(out,summary);
