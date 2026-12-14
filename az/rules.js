// Standalone 15 x 15 rules. Numeric actions are compatible with the local UI.
const CELLS=225;
function edge(a,b) {
  const first=Math.min(a,b);
  return CELLS+first*2+Number(Math.abs(a-b)===15);
}
const graph=Array.from({length:CELLS},()=>[]);
for(let a=0;a<CELLS;a++) {
  for(const offset of [1,15]) {
    const b=a+offset;
    if(b>=CELLS||(offset===1 && b%15===0)) continue;
    const id=edge(a,b);
    graph[a].push({to:b,id});
    graph[b].push({to:a,id});
  }
}
function init() {
  return {p:[0,224],w:new Uint8Array(675),end:null};
}
function stamp(s,t) {
  let count=0;
  for(let i=CELLS;i<s.w.length;i++) count+=s.w[i];
  return [t,s.p[0],s.p[1],count].join(',');
}
function legal(s,t) {
  if(s.end) return [];
  const start=s.p[t], zone=[start], actions=[];
  for(const {to,id} of graph[start]) if(!s.w[id]) {
    zone.push(to);
    if(to!==s.p[t^1]) actions.push(to);
  }
  for(const cell of zone) for(const link of graph[cell]) {
    if(link.to!==start && !s.w[link.id]) actions.push(link.id);
  }
  return actions;
}
function mark(w,labels,start,tag) {
  const cells=[start];
  labels[start]=tag;
  for(let h=0;h<cells.length;h++) {
    for(const {to,id} of graph[cells[h]]) if(!w[id] && labels[to]===0) {
      labels[to]=tag;
      cells.push(to);
    }
  }
  return cells.length;
}
// The caller supplies an action returned by legal().
function step(s,t,m) {
  const p=s.p.slice();
  if(m<CELLS) {
    p[t]=m;
    return {p,w:s.w,end:null};
  }
  const w=s.w.slice();
  w[m]=1;
  const labels=new Int16Array(CELLS);
  const a=mark(w,labels,p[0],1);
  const end=labels[p[1]] ? null : [a,mark(w,labels,p[1],2)];
  return {p,w,end};
}
function run(s,t,actions) {
  const path=[];
  for(const m of actions) {
    path.push(m);
    s=step(s,t,m);
    if(s.end) return {path,score:Math.sign(s.end[t]-s.end[t^1]),s};
  }
  return null;
}
function routes(s,t,max) {
  const found=new Map([[s.p[t],[]]]);
  for(const [cell,path] of found) {
    if(path.length>=max) break;
    for(const {to,id} of graph[cell]) {
      if(!s.w[id]&&to!==s.p[t^1]&&!found.has(to)) found.set(to,[...path,to]);
    }
  }
  return found;
}
function capture(s,t) {
  const exits=graph[s.p[t^1]].filter(z=>!s.w[z.id]);
  for(const [cell,path] of routes(s,t,5-exits.length)) {
    const gate=exits.find(z=>z.to===cell);
    if(!gate) continue;
    const close=exits.filter(z=>z!==gate).map(z=>z.id);
    const outcome=run(s,t,[...path,...close,gate.id]);
    if(outcome?.score===1) return outcome;
  }
  return null;
}
// Contract all edges outside the construction zone. Enumerate only partitions
// of the resulting small graph, then replay the cut in legal construction order.
function cuts(s,t,budget=5) {
  const rival=s.p[t^1];
  let draw=null;
  for(const [cell,path] of routes(s,t,budget-1)) {
    const zone=[cell];
    for(const z of graph[cell]) if(!s.w[z.id]) zone.push(z.to);
    const labels=new Int16Array(CELLS);
    zone.forEach((pos,i)=>labels[pos]=i+1);
    let groups=zone.length;
    if(!labels[rival] && mark(s.w,labels,rival,++groups)>112) continue;
    const links=[];
    for(const pos of zone) for(const {to,id} of graph[pos]) {
      if(s.w[id]||to===cell) continue;
      if(!labels[to]) mark(s.w,labels,to,++groups);
      links.push({id,bits:(1<<(labels[pos]-1))|(1<<(labels[to]-1)),inner:pos===cell});
    }
    const opponentBit=1<<(labels[rival]-1);
    for(let set=opponentBit;set<(1<<groups);set+=2) {
      if(!(set&opponentBit)) continue;
      const inside=[],outer=[];
      for(const {id,bits,inner} of links) {
        if((set&bits)!==0 && (set&bits)!==bits) (inner?inside:outer).push(id);
        if(inside.length+outer.length>budget-path.length) break;
      }
      if(path.length+inside.length+outer.length>budget) continue;
      const end=run(s,t,[...path,...outer,...inside]);
      if(end?.score===1) return end;
      if(end?.score===0) draw=end;
    }
  }
  return draw;
}
module.exports={edge,legal,init,stamp,step,capture,cuts};
