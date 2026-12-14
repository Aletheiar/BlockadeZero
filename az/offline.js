const fs=require('node:fs'), path=require('node:path');
const read=name=>fs.readFileSync(path.join(__dirname,name),'utf8');
const weights=JSON.parse(fs.readFileSync(process.argv[2]||'model.json','utf8'));
const core='const module={};\n'+read('rules.js')+'\nconst game=module.exports;\n';
const worker=core+read('agent.js')+'\nconst bot=createAgent(game,'+JSON.stringify(weights)+');\n'+
  'onmessage=({data})=>postMessage(bot.search(data.s,data.t,{history:data.history,sims:96,guard:true}).path);';
const html=read('play.html')
  .replace('<!doctype html>',()=> '<!doctype html>\n<!--\n'+read('../LICENSE')+'\n-->')
  .replace('/*RULES*/',()=>core)
  .replace('/*WORKER*/',()=>JSON.stringify(worker))
  .replace('{{GEN}}',weights.generation);
fs.writeFileSync('PlayZero.html',html);
console.log('Built PlayZero.html');
