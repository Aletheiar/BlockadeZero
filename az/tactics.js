// Search small separating wall sets that can be built at multiple positions.
// Every separating set hits every surviving path between the final pawns.
// Restrict branching to one such path, then schedule the walls in AP order.
function makeTactics(game,adj) {
  const {step,legal}=game;
  const parent=new Int16Array(225),via=new Int16Array(225),queue=new Int16Array(225);
  const allowed=new Uint8Array(675), forbidden=new Uint8Array(675);
  const dist=new Int16Array(225);
  function flood(w,src,goal) {
    parent.fill(-1);parent[src]=src;queue[0]=src;
    let n=1;
    for(let k=0;k<n;k++) {
      const i=queue[k],row=adj[i];
      for(let h=0;h<row.length;h++) {
        const j=row[h][0],e=row[h][1];
        if(parent[j]===-1&&!w[e]) {
          parent[j]=i;via[j]=e;
          if(j===goal) return 0;
          queue[n++]=j;
        }
      }
    }
    return n;
  }
  function mixed(s,t,budget=5) {
    const origin=s.p[t], goal=s.p[1-t];
    const w=s.w.slice(), route=[origin], walls=[];
    const total=flood(w,origin,-1);
    const marked=new Int16Array(225);
    // If the opponent retains a majority even when every potentially
    // buildable edge is removed, the corresponding route cannot win.
    function holdsMajority() {
      if(marked[goal]) return false;
      dist.fill(0);dist[goal]=1;queue[0]=goal;
      let n=1;
      for(let k=0;k<n;k++) {
        const row=adj[queue[k]];
        for(let h=0;h<row.length;h++) {
          const j=row[h][0];
          if(!dist[j]&&!marked[j]&&!w[row[h][1]]) {
            dist[j]=1;queue[n++]=j;
            if(2*n>=total) return true;
          }
        }
      }
      return false;
    }
    function schedule(state,k,left,path) {
      const actions=legal(state,t);
      const next=route[k+1];
      if(next!==undefined&&actions.includes(next)) {
        const win=schedule(step(state,t,next),k+1,left,path.concat(next));
        if(win) return win;
      }
      for(let i=0;i<left.length;i++) {
        const e=left[i];
        if(!actions.includes(e)) continue;
        const r=step(state,t,e);
        if(r.end) {
          if(r.end[t]>r.end[1-t]) return path.concat(e);
        } else {
          const win=schedule(r,k,left.filter(m=>m!==e),path.concat(e));
          if(win) return win;
        }
      }
    }
    function visit(last,left) {
      const n=flood(w,goal,last);
      if(n) {
        if(n*2>=total||walls.length<2) return null;
        const own=flood(w,last,-1);
        if(own>n) return schedule(s,0,walls,[]);
        return null;
      }
      if(!left) return null;
      const candidates=[];
      for(let j=last;j!==goal;j=parent[j]) {
        const e=via[j];
        if(allowed[e]&&!forbidden[e]) candidates.push(e);
      }
      let win=null;
      for(const e of candidates) {
        walls.push(e);w[e]=1;
        win=visit(last,left-1);
        w[e]=0;walls.pop();
        if(win) break;
        forbidden[e]=1;
      }
      for(const e of candidates) forbidden[e]=0;
      return win;
    }
    function walk(i,depth) {
      marked[i]++;
      for(const [j,e] of adj[i]) if(!w[e]) marked[j]++;
      let win=null;
      if(depth>0&&!holdsMajority()) {
        allowed.fill(0);
        for(const pos of route) for(const [j,e] of adj[pos]) if(!w[e]) {
          allowed[e]=1;
          for(const link of adj[j]) allowed[link[1]]=1;
        }
        win=visit(i,budget-depth);
      }
      if(!win&&depth<budget-2) for(const [j,e] of adj[i]) {
        if(w[e]||j===goal||route.includes(j)) continue;
        route.push(j);
        win=walk(j,depth+1);
        route.pop();
        if(win) break;
      }
      marked[i]--;
      for(const [j,e] of adj[i]) if(!w[e]) marked[j]--;
      return win;
    }
    return walk(origin,0);
  }
  return mixed;
}
if(typeof module!=='undefined') module.exports=makeTactics;
