// Minimum edge cut between two connected geodesic regions. Multi-source
// augmenting paths contract the two regions without explicit infinite edges.
API void territory(int n, const Board *states, int *out, U *gates) {
    for (int k=0; k<n; ++k, out+=6, gates+=675) {
        const Board &s=states[k];
        int actor=s.t^1; // after a complete candidate turn
        U a[225],b[225],cap[225][4],parent[225];
        int total=s.flood(s.p[actor],a);
        s.flood(s.p[s.t],b);
        int band=std::min<int>(3,a[s.p[s.t]]);
        int role[225]={},queue[225],head=0,flow=0;
        for(int i=0;i<225;++i) {
            int lead=int(b[i])-int(a[i]);
            if(lead>=band) { role[i]=1; queue[head++]=i; }
            if(lead<=-band) role[i]=-1;
            for(int d=0;d<4;++d) cap[i][d]=!(s.w[i]&(1<<d));
        }
        for(;;) {
            memset(parent,255,225);
            for(int i=0;i<head;++i) parent[queue[i]]=4;
            int sink=-1,end=head;
            for(int j=0;j<end && sink<0;++j) {
                int u=queue[j];
                for(int d=0;d<4;++d) if(cap[u][d]) {
                    int v=u+D[d];
                    if(parent[v]!=255) continue;
                    parent[v]=d;
                    if(role[v]<0) { sink=v; break; }
                    queue[end++]=v;
                }
            }
            if(sink<0) break;
            ++flow;
            while(parent[sink]!=4) {
                int d=parent[sink], u=sink-D[d];
                --cap[u][d]; ++cap[sink][d^2]; sink=u;
            }
        }
        int ours=0,nearA=225,nearB=225,farA=0,count=0;
        for(int i=0;i<225;++i) {
            ours+=parent[i]!=255;
            for(int d=1;d<=2;++d) if(!(s.w[i]&(1<<d))) {
                int j=i+D[d];
                if((parent[i]==255)==(parent[j]==255)) continue;
                gates[225+2*i+(d==2)]=1;
                ++count;
                int da=std::min(a[i],a[j]), db=std::min(b[i],b[j]);
                nearA=std::min(nearA,da); nearB=std::min(nearB,db);
                farA=std::max(farA,da);
            }
        }
        out[0]=count==flow ? flow : -1;
        out[1]=ours; out[2]=total-ours; out[3]=nearA; out[4]=nearB; out[5]=farA;
    }
}
