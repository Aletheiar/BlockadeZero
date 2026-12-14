// Node worker pool. One seed per game keeps results independent of scheduling.
const {isMainThread,Worker,workerData,parentPort}=require('node:worker_threads');
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const {engine:e}=require('./game');
const create=require('./agent');

function rng(seed) {
  return ()=>{
    let z=(seed+=0x6D2B79F5)|0;
    z=Math.imul(z^(z>>>15),z|1);
    z^=z+Math.imul(z^(z>>>7),z|61);
    return ((z^(z>>>14))>>>0)/4294967296;
  };
}
function play(cfg,index,weights,opponentWeights=null) {
  const training=cfg.opponent==='self', side=index%2;
  const seed=cfg.seed+(training?index:Math.floor(index/2));
  if(cfg.noNet) {
    assert.equal(weights.planner,'beam');
    weights={...weights,config:{...weights.config,pScale:0,vScale:0}};
  }
  const random=rng(seed), bot=create(cfg.portable?require('./rules'):e,weights,random), baseline=create(e,opponentWeights,rng(seed+12345));
  const open=rng(seed+991), opponent=rng(seed+1234);
  let s=e.init(), result=0, k=0;
  const history=[],turns=[],samples=[];
  function choose(s,t,r,moveOnly=false) {
    const seq=[];
    for(let i=0;i<5&&!s.end;i++) {
      const legal=e.legal(s,t).filter(m=>!moveOnly||m<225);
      if(!legal.length) break;
      const a=legal[Math.floor(r()*legal.length)];
      seq.push(a); s=e.step(s,t,a);
    }
    return seq;
  }
  for(;k<cfg.limit&&!s.end;k++) {
    const t=k%2;
    let seq;
    if(training) {
      const z=bot.search(s,t,{history,noise:true,guard:cfg.guard,sims:cfg.sims,temperature:k<16?1:0.75});
      seq=z.path;
      if(z.rows) samples.push({t,rows:z.rows,turn:k,influence:Math.tanh(bot.score(z.base))});
    } else if(k<cfg.opening) {
      seq=choose(s,t,open,true);
    } else if(t===side) {
      seq=bot.search(s,t,{history,sims:cfg.sims,guard:true}).path;
    } else if(cfg.opponent==='random') {
      seq=choose(s,t,opponent);
    } else if(cfg.opponent==='prior'||cfg.opponent==='model') {
      seq=baseline.search(s,t,{history,sims:cfg.sims,guard:true}).path;
    } else {
      assert(/^lv[123]$/.test(cfg.opponent));
      seq=e.playLevel(s,t,[],Number(cfg.opponent[2])-1,history);
    }
    history.push(e.stamp(s,t));
    assert(seq.length<=5);
    for(const m of seq) {
      assert(!s.end && e.legal(s,t).includes(m),'illegal move '+m);
      s=e.step(s,t,m);
    }
    turns.push(seq);
  }
  if(s.end) result=Math.sign(s.end[0]-s.end[1]);
  const meta={index,seed,side:training?null:side,turns:k,area:s.end,
    reason:s.end?'separation':'limit',result:training?result:result*(1-2*side),samples:samples.length};
  if(training) {
    const size=samples.reduce((a,b)=>a+2+55*b.rows.length,0);
    const flat=new Float32Array(size);
    let pos=0;
    for(let i=0;i<samples.length;i++) {
      const {rows,t,turn}=samples[i];
      flat[pos++]=rows.length;
      const future=samples[i+2];
      const target=result*(1-2*t);
      const blend=cfg.guard && future && future.turn===turn+2 ? 0.4 : 0;
      flat[pos++]=target*(1-blend)+blend*(future?.influence||0);
      for(const [x,prior,p] of rows) {
        flat.set(x,pos);pos+=x.length;
        flat[pos++]=prior;flat[pos++]=p;
      }
    }
    assert.equal(pos,size);
    fs.writeFileSync(path.join(cfg.out,index+'.bin'),flat);
  }
  return {...meta,actions:turns};
}
if(isMainThread && require.main===module) {
  const cfg=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
  fs.mkdirSync(cfg.out,{recursive:true});
  const start=Date.now(), logs=[];
  let issued=0;
  for(let i=0;i<Math.min(cfg.workers,cfg.games);i++) {
    const worker=new Worker(__filename,{workerData:cfg});
    const dispatch=()=>issued<cfg.games?worker.postMessage(issued++):worker.postMessage(-1);
    worker.on('message',log=>{
      logs.push(log);
      dispatch();
      if(logs.length===cfg.games) {
        logs.sort((a,b)=>a.index-b.index);
        fs.writeFileSync(path.join(cfg.out,'games.json'),JSON.stringify(logs));
        const count=v=>logs.filter(l=>l.area&&l.result===v).length;
        const total={games:logs.length,win:count(1),loss:count(-1),draw:count(0),
          limit:logs.filter(l=>!l.area).length,samples:logs.reduce((a,b)=>a+b.samples,0),
          seconds:(Date.now()-start)/1000};
        console.log(JSON.stringify(total));
      }
    });
    dispatch();
  }
} else if(!isMainThread) {
  const weights=workerData.model?JSON.parse(fs.readFileSync(workerData.model,'utf8')):null;
  const other=workerData.other?JSON.parse(fs.readFileSync(workerData.other,'utf8')):null;
  parentPort.on('message',i=>i<0?parentPort.close():parentPort.postMessage(play(workerData,i,weights,other)));
}
module.exports={rng,play};
