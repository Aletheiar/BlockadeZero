// Shared by the Node self-play workers and the offline browser worker.
function createAgent(game, weights, random = Math.random) {
  const {edge,legal,step,stamp,capture,cuts} = game;
  const x = i => i%15, y = i => (i/15)|0;
  const md = (i,j) => Math.abs(x(i)-x(j))+Math.abs(y(i)-y(j));
  const center = i => md(i,112);
  const adj = Array.from({length:225},(_,i)=>[i-15,i+15,i-1,i+1]
    .filter(j=>j>=0 && j<225 && md(i,j)===1).map(j=>[j,edge(i,j)]));
  const ends = Array(675), links = Array.from({length:675},()=>[]);
  const vertices = Array.from({length:256},()=>[]);
  for(let i=0;i<225;i++) for(const [j,e] of adj[i]) if(j>i) {
    ends[e]=[i,j];
    const v=16*y(j)+x(j);
    vertices[v].push(e);
    vertices[v+(j===i+1?16:1)].push(e);
  }
  for(const list of vertices) for(const e of list) links[e].push(list);
  function joint(w,e) {
    let count=0;
    for(const list of links[e]) {
      if(list.length<=3) count++;
      else for(const f of list) if(w[f]) {count++;break;}
    }
    return count;
  }
  const queue=new Int16Array(225), aDist=new Int16Array(225), bDist=new Int16Array(225);
  const parent=new Int16Array(225);
  function distances(w,start,d,block=-1,limit=999) {
    d.fill(999); d[start]=0; queue[0]=start;
    let n=1;
    for(let k=0;k<n;k++) {
      const i=queue[k], next=d[i]+1;
      if(next>limit) break;
      // Inline the four neighbour tests in the BFS hot loop. Keep the
      // up/down/left/right order used by adj for deterministic paths.
      const base=225+2*i, col=i%15;
      let j=i-15;
      if(i>=15&&d[j]===999&&j!==block&&!w[base-29]) {parent[j]=i;d[j]=next;queue[n++]=j;}
      j=i+15;
      if(i<210&&d[j]===999&&j!==block&&!w[base+1]) {parent[j]=i;d[j]=next;queue[n++]=j;}
      j=i-1;
      if(col&&d[j]===999&&j!==block&&!w[base-2]) {parent[j]=i;d[j]=next;queue[n++]=j;}
      j=i+1;
      if(col<14&&d[j]===999&&j!==block&&!w[base]) {parent[j]=i;d[j]=next;queue[n++]=j;}
    }
    return n;
  }
  function degree(w,i) {
    let d=0;
    for(const pair of adj[i]) d+=1-w[pair[1]];
    return d;
  }
  // Index 0 is the shortest distance. The two 10-element blocks are relative
  // to the side to move. The network never sees absolute colour or direction.
  function features(w,a,b) {
    distances(w,a,aDist);
    const d=aDist[b];
    if(d===999) return null;
    distances(w,b,bDist);
    let area=0, ties=0, a2=0,b2=0,a5=0,b5=0,a9=0,b9=0,safeA=0,safeB=0;
    let slackA=-99,slackB=-99,attackA=0,attackB=0;
    const da=degree(w,a), db=degree(w,b);
    for(let i=0;i<225;i++) {
      const u=aDist[i], v=bDist[i];
      if(u===999) continue;
      area+=Math.sign(v-u); ties+=u===v;
      a2+=u<=2; b2+=v<=2; a9+=u<=9; b9+=v<=9;
      if(u<=5 || v<=5) {
        const g=degree(w,i);
        if(u<=5 && v>0) {
          a5++; safeA+=v+g>6;
          slackA=Math.max(slackA,v+g);
          attackA+=v<=3 && v+g>6;
        }
        if(v<=5 && u>0) {
          b5++; safeB+=u+g>6;
          slackB=Math.max(slackB,u+g);
          attackB+=u<=3 && u+g>6;
        }
      }
    }
    return [Math.min(d,30)/15,area/150,ties/100,+(d+db<=6),
      da/4,center(a)/14,a2/13,a5/60,a9/150,safeA/60,attackA/12,
      Math.max(0,slackA-6)/20,+(safeA===0),Math.min(1,safeA/8),
      db/4,center(b)/14,b2/13,b5/60,b9/150,safeB/60,attackB/12,
      Math.max(0,slackB-6)/20,+(safeB===0),Math.min(1,safeB/8)];
  }
  function score(f) {
    return 1.5*f[1]+0.45*(f[4]-f[14])+0.85*(f[7]-f[17])
      +0.55*(f[9]-f[19])+0.4*(f[13]-f[23])+0.45*(f[15]-f[5]);
  }
  function network(net,input) {
    for(const layer of net) {
      const {w,b}=layer, out=new Float32Array(b.length);
      for(let i=0,k=0;i<b.length;i++) {
        let v=b[i];
        for(let j=0;j<input.length;j++) v+=input[j]*w[k++];
        out[i]=b.length===1?v:Math.max(0,v);
      }
      input=out;
    }
    return input[0];
  }
  // Generate shortest routes and local wall combinations. Only non-radial
  // walls may be built via a neighbour, so recompute legal edges after each wall.
  function propose(s,t) {
    const a=s.p[t], b=s.p[1-t], w=s.w;
    const n=distances(w,a,aDist,b,5), routes=[];
    for(let k=0;k<n;k++) {
      const i=queue[k], path=[];
      for(let j=i;j!==a;j=parent[j]) path.unshift(j);
      const d=md(i,b), g=degree(w,i);
      const rank=-center(i)*1.2-0.28*d+0.65*g-7*(d+g<=6)-0.16*Math.abs(d-3);
      routes.push({i,path,rank});
    }
    routes.sort((a,b)=>b.rank-a.rank);
    const picks=routes.slice(0,4);
    for(const ap of [4,3,2,1,0]) {
      const z=routes.find(r=>r.path.length===ap);
      if(z&&!picks.includes(z)) picks.push(z);
    }
    if(n>4) picks.push(routes[Math.floor(random()*n)]);
    const out=[], seen=new Set();
    for(const {i,path} of picks) {
      const p=s.p.slice(); p[t]=i;
      let r={p,w,end:null};
      const seq=path.slice();
      let joints=0, pressure=0;
      function add() {
        const key=i+':'+seq.slice(path.length).sort().join();
        if(seen.has(key)) return;
        seen.add(key);
        out.push({s:r,path:seq.slice(),walls:seq.length-path.length,joints,pressure});
      }
      add();
      while(seq.length<5) {
        let best=-Infinity, wall, connect, attack;
        for(const e of legal(r,t)) if(e>=225) {
          const [j,k]=ends[e], near=Math.min(md(j,b),md(k,b));
          const link=joint(r.w,e);
          const radial=j===i||k===i;
          const v=2*link-2.6*radial+2.5*(near===0)-0.56*near
            +0.45*Math.min(5,center(i)-Math.min(center(j),center(k)))+random()*3.7;
          if(v>best) {best=v;wall=e;connect=link;attack=near<=1;}
        }
        if(wall===undefined) break;
        const next=r.w.slice(); next[wall]=1;
        r={p,w:next,end:null}; seq.push(wall);
        joints+=connect; pressure+=attack;
        if(seq.length===5 || seq.length===path.length+1 || connect===2) add();
        if(!degree(next,i)) break;
      }
    }
    return out;
  }
  function replay(s,t,path) {
    let len=0;
    for(const action of path) {
      s=step(s,t,action); len++;
      if(s.end) break;
    }
    return {s,path:path.slice(0,len)};
  }
  function terminal(node,v,path) {
    node.solved=v; node.path=path; return v;
  }
  function expand(node,history) {
    const {s,t}=node, u=1-t, a=s.p[t],b=s.p[u];
    if(s.end) return terminal(node,Math.sign(s.end[t]-s.end[u]),[]);
    if(md(a,b)+degree(s.w,b)<=6) {
      const win=capture(s,t);
      if(win) return terminal(node,1,win.path);
    }
    const base=node.base=features(s.w,a,b);
    let options=[], escape=null;
    for(const z of propose(s,t)) {
      const f=features(z.s.w,z.s.p[t],b);
      if(!f) {
        const actual=replay(s,t,z.path);
        if(actual.s.end[t]>actual.s.end[u]) return terminal(node,1,actual.path);
        if(actual.s.end[t]<actual.s.end[u]) continue;
        Object.assign(z,actual);
      } else if(f[0]*15+f[4]*4<=6.01 && capture(z.s,u)) {
        if(!escape) escape=z.path;
        continue;
      }
      const after=f||base;
      const prior=f ? 2.3*score(f)+0.15*z.joints+0.14*z.pressure
        -0.02*z.walls-0.65*f[0]-0.8*(z.path.length===0) : 0;
      const input=base.concat(after,[z.path.length/5,z.walls/5,z.joints/8,z.pressure/5,+!f]);
      const logit=prior+(weights?network(weights.policy,input):0);
      options.push({s:z.s,t:u,pathIn:z.path,prior,logit,input,n:0,sum:0});
    }
    if(!options.length) return terminal(node,-1,escape||[]);
    if(history) {
      const fresh=options.filter(z=>!history.includes(stamp(z.s,u)));
      if(fresh.length) options=fresh;
    }
    node.edges=options;
    const max=Math.max(...options.map(z=>z.logit));
    let sum=0;
    for(const z of options) sum+=z.p=Math.exp(z.logit-max);
    for(const z of options) z.p/=sum;
    const hint=score(base)*0.65;
    return node.value=Math.tanh(weights
      ? network(weights.value,base)+(weights.valueHint??0)*hint
      : hint);
  }
  function simulate(node) {
    if(node.solved!==undefined) return node.solved;
    if(!node.edges) return expand(node);
    let best=-Infinity, choice, unvisitedMass=0;
    const c=1.75*Math.sqrt(node.n+1);
    for(const z of node.edges) if(!z.n) unvisitedMass+=z.p;
    for(const z of node.edges) {
      const q=z.n?z.sum/z.n:node.value-0.16*Math.sqrt(Math.max(0,1-unvisitedMass));
      const u=q+c*z.p/(1+z.n);
      if(u>best) {choice=z;best=u;}
    }
    const v=-simulate(choice);
    choice.sum+=v; choice.n++;
    return v;
  }
  function search(s,t,{sims=32,history=[],noise=false,temperature=0,guard=false}={}) {
    const root={s,t,n:0};
    const fallback=(guard||noise)?(capture(s,t)||cuts(s,t)):null;
    if(fallback?.score>0) return {path:fallback.path};
    expand(root,history);
    if(!root.edges) return {path:root.solved===1?root.path:(fallback?.path||root.path)};
    const options=root.edges;
    if(noise) {
      // Independent Gamma(1) variates normalised to Dirichlet(1,...,1).
      const g=options.map(()=>-Math.log(Math.max(1e-15,random())));
      const total=g.reduce((a,b)=>a+b,0);
      options.forEach((z,i)=>z.p=0.72*z.p+0.28*g[i]/total);
    }
    for(let k=0;k<sims;k++) {simulate(root);root.n++;}
    options.sort((a,b)=>b.n-a.n||b.p-a.p);
    let choice=options[0];
    if(temperature) {
      const mass=options.map(z=>Math.pow(z.n,1/temperature));
      let r=random()*mass.reduce((a,b)=>a+b,0);
      choice=options.find((_,i)=>(r-=mass[i])<0)||choice;
    }
    if(guard) {
      const isSafe=z=>z.s.end||!(capture(z.s,1-t)||cuts(z.s,1-t)?.score>0);
      const safe=noise&&isSafe(choice)?choice:options.find(isSafe);
      if(safe) choice=safe;
      if(fallback && (!safe||choice.sum<0)) return {path:fallback.path};
    }
    return {path:choice.pathIn,base:root.base,value:root.value,
      rows:options.map(z=>[z.input,z.prior,z.n/sims])};
  }
  const result={search,features,network,propose,score};
  if(weights?.planner==='beam') {
    const build=typeof makePlanner==='function'?makePlanner:require('./beam');
    result.planner=build(game,weights,random,{features,network,adj,degree,distances,joint,center});
    result.search=result.planner.plan;
  }
  return result;
}
if(typeof module!=='undefined') module.exports=createAgent;
