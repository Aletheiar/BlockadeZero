(function installBlockadeAdvisor(){
  'use strict';
  if(window.top!==window||document.getElementById('bz-hints')) return;
  const target=document.querySelector('canvas#board'), live=document.getElementById('live');
  if(!target||!live) return;
  const generation=/*GENERATION*/;
  const workerSource=/*ENGINE_SOURCE*/;
  const host=document.createElement('div');
  host.id='bz-hints';host.hidden=true;
  live.after(host);
  const ui=host.attachShadow({mode:'open'});
  ui.innerHTML=`
    <style>
      :host{display:block;margin-top:9px;color:#342563;font:13px/1.55 system-ui,"Microsoft YaHei",sans-serif;text-align:left}
      :host([hidden]),[hidden]{display:none!important}
      .panel{border:1px solid #d7cef9;border-radius:12px;background:#f5f2ff;padding:9px 11px}
      header,nav{display:flex;gap:6px;align-items:center;justify-content:space-between}
      strong{font-size:13px}small{font:11px monospace;color:#684ea9}
      button{cursor:pointer;border:1px solid #d6cafa;border-radius:7px;padding:4px 8px;background:#fff;color:#5135a5;font:inherit;white-space:nowrap}
      button:hover{background:#e8e1ff}button:disabled{opacity:.42}
      button[aria-pressed=true]{background:#603aca;color:#fff;border-color:#603aca}
      #suggest{font-size:14px;margin-top:5px;font-weight:650}
      details{margin-top:3px}summary{cursor:pointer}ol{margin:4px 0;padding-left:23px}
      #detail{color:#665882}nav{margin-top:6px}input{width:100%;min-width:30px;accent-color:#603aca}
      #controls{display:flex;gap:6px;margin-top:7px;align-items:center}
      #auto{flex:1;min-width:0;border:1px solid #d6cafa;border-radius:7px;background:white;color:#342563;padding:6px;font:inherit}
      #stop{background:#763123;color:white;border-color:#763123}
      #status{font-size:12px;margin-top:3px;color:#614734}
    </style>
    <div class="panel">
      <header><strong>推荐点位 <small>G${generation}</small></strong><button id="refresh">重算</button><button id="toggle" aria-pressed="true">已开启</button></header>
      <div id="controls">
        <select id="auto" aria-label="下棋模式">
          <option value="manual">手动下棋 · 仅推荐</option>
          <option value="moves">自动落子 · 手动确认</option>
          <option value="full">自动下棋 · 自动确认回合</option>
        </select>
        <button id="stop" hidden>停止</button>
      </div>
      <div id="status" role="status"></div>
      <nav id="nav" hidden><button id="prev">上一步</button><input id="pos" aria-label="赛后复盘进度" type="range" min="0"><button id="next">下一步</button></nav>
      <div id="detail"></div>
      <div id="suggest" aria-live="polite"></div>
      <details id="line" hidden><summary>查看本回合路线</summary><ol></ol></details>
    </div>`;
  const el=id=>ui.getElementById(id);
  const overlay=document.createElement('canvas');
  overlay.id='bz-layer';overlay.width=overlay.height=1640;overlay.hidden=true;
  overlay.style.cssText='position:fixed;pointer-events:none;z-index:20;border-radius:2.4%;background:transparent;box-shadow:none;display:none';
  document.body.append(overlay);
  const c=overlay.getContext('2d');
  c.scale(2,2);
  const point=i=>[60+50*(i%15),60+50*Math.floor(i/15)];
  const coord=i=>'('+(i%15+1)+', '+(Math.floor(i/15)+1)+')';
  function ends(m) {
    const i=(m-225)>>1;
    return [i,i+(m%2===1?1:15)];
  }
  function label(m) {
    if(m===-1) return '跳过';
    return m<225?'移动到 '+coord(m):'筑墙 '+ends(m).map(coord).join(' — ');
  }
  function align(){
    if(overlay.hidden) return;
    const r=target.getBoundingClientRect();
    Object.assign(overlay.style,{top:r.top+'px',left:r.left+'px',width:r.width+'px',height:r.height+'px'});
  }
  window.addEventListener('scroll',align,{passive:true,capture:true});
  window.addEventListener('resize',align);
  new ResizeObserver(align).observe(target);
  function clear() {
    decision=null;
    c.clearRect(0,0,820,820);
    overlay.hidden=true;overlay.style.display='none';delete overlay.dataset.action;
    el('line').hidden=true;
  }
  function wall(m,color,width){
    const [i,j]=ends(m),[x,y]=point(i),vertical=j===i+1;
    c.beginPath();c.lineCap='round';c.lineWidth=width;c.strokeStyle=color;
    if(vertical){c.moveTo(x+25,y-18);c.lineTo(x+25,y+18);}
    else{c.moveTo(x-18,y+25);c.lineTo(x+18,y+25);}
    c.stroke();
  }
  function disk(i,r,color){
    c.fillStyle=color;c.beginPath();c.arc(...point(i),r,0,Math.PI*2);c.fill();
  }
  function textAt(value,x,y,color){
    c.fillStyle=color;c.font='bold 16px system-ui';c.textAlign='center';c.textBaseline='middle';
    c.fillText(value,x,y);
  }
  function reviewBoard(state){
    c.fillStyle='#193d39';c.fillRect(0,0,820,820);
    for(let i=0;i<15;i++) {
      for(const offset of [18,802]){
        textAt(i+1,offset,60+50*i,'#ccddd8');
        textAt(i+1,60+50*i,offset,'#ccddd8');
      }
    }
    for(let i=0;i<225;i++){
      const [x,y]=point(i);c.fillStyle=i%2?'#f8f8ef':'#ebeee6';c.fillRect(x-24.5,y-24.5,49,49);
    }
    for(let m=225;m<state.w.length;m++) if(state.w[m]) wall(m,'#153636',7);
    state.p.forEach((p,i)=>{disk(p,18,i?'#db641e':'#00836a');textAt('AB'[i],...point(p),'white');});
  }
  function mark(state,m,reviewing) {
    if(reviewing) reviewBoard(state);
    if(m!==undefined) {
      overlay.dataset.action=String(m);
      if(m<225) {
        disk(m,19,'#fff');disk(m,16,'#6332db');disk(m,7,'white');
      } else {
        wall(m,'#fff',15);wall(m,'#6332db',10);wall(m,'#d7c6ff',3);
      }
    }
    if(m!==undefined||reviewing) {
      overlay.hidden=false;overlay.style.display='block';align();
    }
  }
  let worker,serial=0,last='',active=true,reviewAt=-1,finished=false,failed=false,reviewOn=false;
  const cache=new Map();
  const stateKey=(state,side,ap,round)=>[round,side,ap,...state.p,state.w.join('')].join('/');
  // A decision belongs to a single worker request and a single board state.
  // A controller lives only for this match and only for the selected side.
  let controller=null,decision=null,executing=false;
  const liveKey=()=>stateKey(s,t,5-moves.length,turn);
  const matchId=()=>online?roomState:positions;
  function status(message) {
    if(el('status').textContent!==message) el('status').textContent=message;
  }
  function stop(message='') {
    controller=null;
    el('auto').value='manual';
    el('stop').hidden=true;
    status(message);
  }
  function record(action,losing=false) {
    decision={action,losing,key:liveKey(),id:serial,ready:Date.now()+(action===undefined?950:550)};
  }
  function clickAction(action) {
    const rect=target.getBoundingClientRect();
    const [a,b]=action<225?[action,action]:ends(action);
    const [x,y]=point(a),[u,v]=point(b);
    const click=new MouseEvent('click',{bubbles:true,cancelable:true,view:window,
      clientX:rect.left+(x+u)*rect.width/1640,clientY:rect.top+(y+v)*rect.height/1640});
    if(!rect.width||!rect.height||!can()||!legal(s,t).includes(action)||hit(click)!==action) {
      throw Error('落点校验失败');
    }
    const n=moves.length;
    target.dispatchEvent(click);
    if(moves.length!==n+1||hist.at(-1)?.a!==action) throw Error('页面未接受这一步');
  }
  function confirmTurn(owner) {
    const done=document.getElementById('done'), dialog=document.getElementById('modal');
    if(!done||done.disabled||!dialog||dialog.open) throw Error('暂时无法确认');
    const before=liveKey();
    done.click();
    const ok=dialog.querySelector('#ok');
    // Only accept the turn dialog opened synchronously by our own click.
    if(!dialog.open||!['确认结束','确认结算'].includes(ok?.textContent.trim())||
        !['结束本回合？','确认结束对局？'].includes(dialog.querySelector('h2')?.textContent.trim())||
        controller!==owner||matchId()!==owner.match||!mine()||liveKey()!==before) {
      throw Error('请手动检查弹窗');
    }
    owner.submitted=turn;
    ok.click();
  }
  function drive(){
    const owner=controller;
    if(!owner) return;
    if(owner.match!==matchId()||owner.player!==human||home||planning||review||finished||failed||!active||
        !target.isConnected||s.end||localResult||turn<owner.start) return stop();
    if(owner.submitted===turn) {
      if(online&&roomState?.busy) return status('正在确认回合…');
      return stop('提交未确认，已停止。请手动检查。');
    }
    if(t!==owner.side||!mine()) return status('只代下 '+'AB'[owner.side]+' 方 · 等待回合 · Esc 停止');
    if(document.querySelector('dialog[open]')||!decision||decision.id!==serial||decision.key!==liveKey()) {
      return status('等待局面就绪 · Esc 停止');
    }
    if(decision.losing) return stop('已停止，当前封口将落败。请手动检查。');
    const action=decision.action;
    if(action===undefined&&owner.mode==='moves') return status('请手动确认回合 · Esc 停止');
    status('代下 '+'AB'[owner.side]+' 方 · '+(action===undefined?'即将确认回合':'即将落子')+' · Esc 停止');
    if(Date.now()<Math.max(owner.ready,decision.ready)) return;
    if(Date.now()>=(online?roomState.until:localDeadline)) return stop('回合已超时，已停止。');
    try {
      executing=true;
      decision=null;
      if(action===undefined) confirmTurn(owner);
      else clickAction(action);
      sync();
    } catch(err) {
      stop(err.message+'，已停止。');
    } finally {executing=false;}
  }
  function show(state,path,reviewing) {
    clear();
    mark(state,path[0],reviewing);
    el('suggest').textContent=path.length?label(path[0]):'建议结束本回合';
    if(!reviewing) record(path[0]);
    el('line').hidden=!path.length;
    const list=ui.querySelector('ol');list.replaceChildren();
    for(const action of path){
      const item=document.createElement('li');item.textContent=label(action);list.append(item);
    }
    align();
  }
  function spawn(){
    const url=URL.createObjectURL(new Blob([workerSource],{type:'text/javascript'}));
    try {worker=new Worker(url);} finally {URL.revokeObjectURL(url);}
    worker.onerror=()=>{
      stop();
      clear();el('suggest').textContent='计算失败，请点击重算。';
      worker.terminate();worker=null;
    };
    worker.onmessage=({data})=>{
      sync();
      if(data.id!==serial||host.hidden||!(finished?reviewOn:active)) return;
      if(data.error){stop();clear();el('suggest').textContent=data.error;return;}
      const {initial,side,ap,path,frames}=data;
      if(data.area) {
        const area=data.area;
        clear();mark(initial,undefined,reviewAt>=0);
        const advice=area[side]>area[1-side]?'确认结算可胜':area[side]<area[1-side]?'建议悔棋，避免落败':'确认可和，也可悔棋';
        el('suggest').textContent='已隔离 · A '+area[0]+' / B '+area[1]+' · '+advice;
        if(reviewAt<0) record(undefined,area[side]<area[1-side]);
        return;
      }
      if(reviewAt<0){
        const all=[initial,...frames];
        for(let i=0;i<all.length;i++) if(!all[i].end) cache.set(stateKey(all[i],side,ap-i,turn),path.slice(i));
      }
      show(initial,path,reviewAt>=0);
    };
  }
  function hide() {
    if(!host.hidden||last){serial++;last='';host.hidden=true;clear();}
    cache.clear();reviewAt=-1;finished=false;
  }
  function sync(){
    if(failed) return;
    try {
      if(home||review||planning||live.hidden||!target.isConnected){stop();hide();return;}
      if(controller&&(controller.match!==matchId()||controller.player!==human||turn<controller.start)){
        stop();hide();
      }
      const ended=!!(s.end||localResult||(online&&roomState?.finished));
      if(ended&&!finished) {
        stop();
        cache.clear();reviewOn=false;
        for(let i=hist.length-1;i>=0;i--) if(hist[i].a>=0&&(human>=2||hist[i].t===human)){reviewAt=i;break;}
      }
      if(!ended) reviewAt=-1;
      finished=ended;
      if(!ended&&(!mine()||(controller&&t!==controller.side))){
        if(!controller){hide();return;}
        if(last!=='waiting'){
          serial++;clear();cache.clear();last='waiting';
          el('suggest').textContent='';el('detail').textContent='';
          el('refresh').hidden=true;
        }
        return;
      }
      const ap=5-moves.length;
      const enabled=ended?reviewOn:active;
      const key=(enabled?'on/':'off/')+stateKey(s,t,ap,turn)+'/'+reviewAt+'/'+ended;
      if(last===key) return;
      host.hidden=false;last=key;serial++;clear();
      el('toggle').textContent=enabled?(ended?'退出复盘':'已开启'):(ended?'赛后复盘':'开启');
      el('toggle').setAttribute('aria-pressed',String(enabled));
      el('nav').hidden=!enabled||reviewAt<0;
      el('controls').hidden=ended||!enabled||human===3;
      el('refresh').hidden=!enabled;
      el('detail').textContent='';el('suggest').textContent='';
      if(!enabled) return;
      if(ended&&reviewAt<0){el('suggest').textContent='本局没有可复盘的行动。';return;}
      if(reviewAt>=0) {
        const record=hist[reviewAt];
        el('pos').max=hist.length-1;el('pos').value=reviewAt;
        el('prev').disabled=reviewAt===0;el('next').disabled=reviewAt>=hist.length-1;
        el('detail').textContent='复盘 · 第 '+record.turn+' 回合 · '+'AB'[record.t]+' 实际'+label(record.a);
      } else {
        const cached=cache.get(stateKey(s,t,ap,turn));
        if(cached){show(s,cached,false);return;}
      }
      el('suggest').textContent='正在计算…';
      if(!worker) spawn();
      worker.postMessage({id:serial,index:reviewAt,state:{p:[...s.p],w:Uint8Array.from(s.w),end:null},
        side:t,ap,history:online?[]:positions.slice(),events:reviewAt<0?[]:hist.map(h=>({turn:h.turn,t:h.t,a:h.a}))});
    } catch(err) {
      failed=true;stop();clear();host.hidden=false;
      el('suggest').textContent='页面状态不可用，请刷新并确认脚本运行在页面环境。';
      console.warn('BlockadeZero',err.message);
    }
  }
  el('auto').onchange=()=>{
    const mode=el('auto').value;
    if(mode==='manual'){stop();sync();return;}
    if(!active||home||review||planning||finished||human===3||(!controller&&!mine())) return stop();
    const side=controller?.side??t;
    controller={mode,match:matchId(),player:human,side,start:turn,ready:Date.now()+800};
    el('stop').hidden=false;
    status('代下 '+'AB'[side]+' 方 · Esc 停止');
    align();
  };
  el('stop').onclick=()=>{stop();sync();};
  document.addEventListener('keydown',event=>{
    if(event.key==='Escape'&&controller){stop();sync();}
  },true);
  document.addEventListener('click',event=>{
    if(!controller||executing||t!==controller.side) return;
    if(event.target===target||event.target.closest?.('#undo,#plan,#new,#homeButton,#resign,#leave')||
        (controller.mode==='full'&&event.target.closest?.('#done'))) stop();
  },true);
  el('toggle').onclick=()=>{stop();if(finished)reviewOn=!reviewOn;else active=!active;last='';sync();};
  el('refresh').onclick=()=>{cache.clear();last='';failed=false;sync();};
  el('prev').onclick=()=>{if(reviewAt>0)reviewAt--;sync();};
  el('next').onclick=()=>{if(reviewAt<hist.length-1)reviewAt++;sync();};
  el('pos').oninput=()=>{reviewAt=Number(el('pos').value);sync();};
  ui.querySelector('details').ontoggle=align;
  const timer=setInterval(()=>{sync();drive();},120);
  window.addEventListener('pagehide',e=>{if(!e.persisted){clearInterval(timer);worker?.terminate();}},{once:true});
  sync();
})();
