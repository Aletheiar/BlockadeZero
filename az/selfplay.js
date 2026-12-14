const fs=require('node:fs');
const path=require('node:path');
const {execFileSync}=require('node:child_process');
const [source,out,games='96',sims='60',seed='120098',workers='14',limit='220',overrides='{}']=process.argv.slice(2);
if(!source||!out) throw Error('node az/selfplay.js model.json output_folder games sims seed workers limit config_json');
const weights=JSON.parse(fs.readFileSync(source,'utf8'));
weights.config={...weights.config,...JSON.parse(overrides)};
const cfg={out,opponent:'self',games:+games,sims:+sims,seed:+seed,workers:+workers,
  limit:+limit,guard:true,model:path.join(out,'model.json')};
if(![cfg.games,cfg.sims,cfg.workers,cfg.limit].every(n=>Number.isInteger(n)&&n>0))
  throw Error('games, sims, workers and limit must be positive integers');
if(fs.existsSync(out)) throw Error('Self-play output already exists');
fs.mkdirSync(out,{recursive:true});
fs.writeFileSync(cfg.model,JSON.stringify(weights));
const file=path.join(out,'config.json');
fs.writeFileSync(file,JSON.stringify(cfg));
execFileSync(process.execPath,[path.join(__dirname,'matches.js'),file],{stdio:'inherit'});
