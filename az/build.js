const fs=require('node:fs'), path=require('node:path');
const {read}=require('./game');
const model=JSON.parse(fs.readFileSync(process.argv[2]||'model.json','utf8'));
const sims=Number(process.argv[3]||96);
if(!Number.isInteger(sims)||sims<1) throw Error('invalid simulations');
const agent=['tactics.js','beam.js','agent.js'].map(name=>fs.readFileSync(path.join(__dirname,name),'utf8')).join('\n');
const worker=read('engine.js')+'\n'+agent+'\n'+
  'const azBot=createAgent({edge,legal,step,stamp,capture,cuts},'+JSON.stringify(model)+');\n'+
  'function selectBot(s,t,w,level,history){return level===3?azBot.search(s,t,{history,guard:true,sims:'+sims+'}).path:playLevel(s,t,w,level,history)}';
let html=read('template.html');
function edit(token,str) {
  if(!html.includes(token)) throw Error('Unsupported template token '+token);
  html=html.replace(token,()=>str);
}
for(const [key,name] of Object.entries({EXAMPLE:'example',MATCH:'lv3v3',QUICK:'lv2v3'}))
  edit('/*'+key+'*/',read(name+'.json'));
edit('/*WEIGHTS*/',JSON.stringify(JSON.parse(read('model.json')).w));
edit('/*ENGINE*/',worker);
edit('postMessage(playLevel(...data))','postMessage(selectBot(...data))');
edit('level=2,s=init()', 'level=3,s=init()');
edit('挑战 · LV3</option>', '挑战 · LV3</option><option>BlockadeZero · 第 '+model.generation+' 代</option>');
edit("'挑战'][level]", "'挑战','BlockadeZero'][level]");
edit("const hosted=location.protocol!=='file:'", "const hosted=false");
edit("if(location.protocol==='file:')", "if(!hosted)");
edit("if(me&&h!==2", "if(l!==3&&me&&h!==2");
edit("$('aiOptions').hidden=local;",`
  $('aiOptions').hidden=local;
  if(!local && $('difficulty').selectedIndex===3) {
    $('practice').checked=true;
    $('explain').textContent='${model.planner==='beam'?'GPU 训练 · 交替行动搜索 · 预判对手应手':'离线自我对弈模型 · 每回合最多 '+sims+' 次树搜索'}。每方 60 秒，不计分。';
    $('ok').textContent='开始练习';
    return;
  }`);
edit('<title>封锁游戏 · Blockade</title>', '<title>BlockadeZero · 封锁游戏</title>');
edit('>人机对弈</button>', '>人机对弈 · Zero</button>');
fs.writeFileSync('BlockadeZero.html',html);
console.log('Built BlockadeZero.html, generation',model.generation);
