// Complete-turn beam search with legal movement between construction actions.
// The static evaluator uses geodesic control, including cells reachable only
// through the opposing pawn. The learned evaluator reranks distinct turns.
function makePlanner(game, weights, random, helpers) {
  const {capture,cuts,legal,step,stamp}=game;
  const {features,network,adj,degree,distances,joint,center}=helpers;
  const da=new Int16Array(225), db=new Int16Array(225);
  const K=weights.config||{};
  function assess(s,t) {
    const w=s.w,a=s.p[t],b=s.p[1-t];
    const n=distances(w,a,da,b),m=distances(w,b,db,a);
    let d=999;
    for(const [j,e] of adj[b]) if(!w[e]) d=Math.min(d,da[j]+1);
    if(d===999) return null;
    const g=degree(w,a),h=degree(w,b);
    let area=0,spread=0,local=0,far=0,front=0;
    for(let i=0;i<225;i++) {
      const u=da[i],v=db[i];
      if(u===v) continue;
      const lead=v-u;
      area+=lead>0?1:-1;
      spread+=Math.min(5,Math.max(-5,lead));
      local+=(u<=5)-(v<=5);
      far+=(u<=9)-(v<=9);
      front+=(lead>2)-(lead< -2);
    }
    const control=0.22*area+0.055*spread+0.14*front+0.18*(n-m);
    const mobility=0.36*local+0.25*far+3*(g-h);
    const v=control+mobility-1.0*center(a)-Math.max(0,d-5)*0.8;
    return {v,d,unsafe:d+g<=6,cost:d+h-1};
  }
  function beam(s,t,width,history) {
    const u=1-t;
    const seen=new Set(),all=[];
    let level=[{s,path:[],visited:[s.p[t]],walls:[],link:0}];
    for(let ap=1;ap<=5;ap++) {
      const next=[];
      for(const z of level) for(const m of legal(z.s,t)) {
        const move=m<225;
        if(move&&z.visited.includes(m)) continue;
        const i=move?m:z.s.p[t];
        const walls=move?z.walls:z.walls.concat(m).sort();
        const key=i+'/'+walls.join();
        if(seen.has(key)) continue;
        seen.add(key);
        const p=z.s.p.slice();
        let w=z.s.w;
        if(move) p[t]=m;
        else {w=w.slice();w[m]=1;}
        const r={p,w,end:null};
        const f=assess(r,t);
        if(!f) {
          const terminal=step(z.s,t,m);
          if(terminal.end[t]>terminal.end[u]) return [{path:z.path.concat(m),win:true,s:terminal}];
          continue;
        }
        const link=z.link+(move?0:joint(z.s.w,m));
        const bonus=(K.link??1.4)*link+(K.wall??0.35)*walls.length;
        const v=f.v+bonus;
        const rank=v-(f.unsafe?ap===5?500:10:0)+(f.cost<=5-ap?1000:0)+random()*(K.jitter??0.6);
        next.push({s:r,path:z.path.concat(m),rank,v,unsafe:f.unsafe,link,walls,
          visited:move?z.visited.concat(i):z.visited});
      }
      next.sort((a,b)=>b.rank-a.rank);
      level=[];
      const counts=new Map();
      for(const z of next) {
        const i=z.s.p[t],count=counts.get(i)||0;
        if(count>=Math.ceil(width/3)) continue;
        counts.set(i,count+1);
        level.push(z);
        if(!z.unsafe && (!history||z.walls.length||!history.includes(stamp(z.s,u)))) all.push(z);
        if(level.length===width) break;
      }
    }
    return all.sort((a,b)=>b.v-a.v);
  }

  function rank(s,t,list) {
    const base=features(s.w,s.p[t],s.p[1-t]);
    for(const z of list) {
      const f=features(z.s.w,z.s.p[t],z.s.p[1-t]);
      const opp=features(z.s.w,z.s.p[1-t],z.s.p[t]);
      const input=base.concat(f,[z.path.length/5,z.walls.length/5,z.link/8,0,0]);
      const policy=network(weights.policy,input);
      const value=-Math.tanh(network(weights.value,opp));
      z.input=input;
      z.prior=z.v/15;
      z.eval=z.v+(K.vScale??28)*value+(K.pScale??1.6)*policy;
    }
    list.sort((a,b)=>b.eval-a.eval);
    return list;
  }

  function plan(s,t,{history=[],sims=96,noise=false,temperature=0}={}) {
    const u=1-t;
    const forced=capture(s,t)||cuts(s,t);
    if(forced?.score>0) return {path:forced.path};
    const list=beam(s,t,K.width??22,history);
    if(list[0]?.win) return {path:list[0].path};
    const top=rank(s,t,list.slice(0,36));
    const options=[],perCell=new Map();
    const limit=Math.max(2,Math.min(14,Math.round(sims/12)));
    for(const z of top) {
      const i=z.s.p[t],n=perCell.get(i)||0;
      if(n>=2) continue;
      if(capture(z.s,u)||cuts(z.s,u)?.score>0) continue;
      perCell.set(i,n+1);
      options.push(z);
      if(options.length>=limit) break;
    }
    if(!options.length) return {path:forced?.path||list[0]?.path||[]};
    for(const z of options) {
      const reply=beam(z.s,u,K.reply??5);
      if(reply[0]?.win) {z.final=-10000;continue;}
      const answers=rank(z.s,u,reply.slice(0,10));
      let worst=120;
      for(const r of answers) {
        if(capture(r.s,t)) continue;
        worst=-r.eval;
        break;
      }
      z.final=(K.mix??0.42)*z.eval+(1-(K.mix??0.42))*worst;
    }
    options.sort((a,b)=>b.final-a.final);
    if(forced && options[0].final<-40) return {path:forced.path};
    const best=options[0].final;
    const mass=options.map(z=>Math.exp((z.final-best)/6));
    const total=mass.reduce((x,y)=>x+y);
    let selected=options[0];
    if(noise && temperature) {
      let r=random()*total;
      selected=options.find((_,i)=>(r-=mass[i])<=0)||selected;
    }
    return {path:selected.path,value:Math.tanh(best/100),
      base:options[0].input.slice(0,24),rows:options.map((z,i)=>[z.input,z.prior,mass[i]/total])};
  }
  return {plan,assess,beam};
}
if(typeof module!=='undefined') module.exports=makePlanner;
