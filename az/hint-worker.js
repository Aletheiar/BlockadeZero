// Worker-only input: pawn indices, wall bits, side, AP and public moves.
// Validate every suggestion against the standalone rules before displaying it.
const advisor=createAgent(game,weights);
function historyAt(events,n) {
  let state=game.init(),turn=0,used=0;
  const history=[];
  for(let i=0;i<=n;i++) {
    const e=events[i];
    if(!e||![0,1].includes(e.t)||e.turn<turn) throw Error('无法解析该局棋谱');
    // On the hosted site, a draft can continue after isolation until confirmation.
    if(state.end&&e.turn===turn) state={...state,end:null};
    if(state.end) throw Error('棋谱在隔离后换手');
    if(e.turn!==turn) {
      turn=e.turn;used=0;history.push(game.stamp(state,e.t));
    }
    if(i===n) return {state,side:e.t,ap:5-used,history};
    if(e.a===-1) continue;
    if(++used>5||!game.legal(state,e.t).includes(e.a)) throw Error('棋谱与本地规则不符');
    state=game.step(state,e.t,e.a);
  }
}
onmessage=({data})=>{
  const {id,events,index}=data;
  try {
    let {state,side,ap,history}=index>=0?historyAt(events,index):data;
    const initial=state;
    const labels=new Int16Array(225);
    const a=mark(state.w,labels,state.p[0],1);
    if(!labels[state.p[1]]) {
      const area=[a,mark(state.w,labels,state.p[1],2)];
      postMessage({id,initial,side,ap,area});
      return;
    }
    const {path}=advisor.search(state,side,{remaining:ap,history,guard:true,sims:96});
    if(path.length>ap) throw Error('行动力不足');
    const frames=[];
    for(const action of path) {
      if(state.end||!game.legal(state,side).includes(action)) throw Error('推荐走法无效');
      state=game.step(state,side,action);
      frames.push(state);
    }
    postMessage({id,initial,side,ap,path,frames});
  } catch(error) {
    postMessage({id,error:error.message});
  }
};
