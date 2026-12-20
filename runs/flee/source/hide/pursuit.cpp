// Included after world.cpp. Keep the seeker World layout and resume format intact.
namespace {
struct Pursuit {
    World w;
    Actor last;
    int vx,vy,blocked,exposed;
    bool practice;
};

int hunt(Pursuit &p){
    World &w=p.w;
    const int period[]={10,6,3};
    // A periodic beacon and direct sightings update the last known location.
    if(w.seen || w.ticks%period[w.mode]==0)p.last=w.h;
    int goal=tile(p.last.x,p.last.y),start=tile(w.s.x,w.s.y);
    if(start==goal)return 5;
    // Search on the static floor. A closed shutter stalls the actual move.
    int q[N],i=0,j=1;
    bool marked[N]={};
    q[0]=goal;marked[goal]=true;
    while(i<j){
        int u=q[i++];
        for(int d=0;d<4;d++){
            int t=u-dx[d]-W*dy[d];
            if(t==start)return d;
            if(w.wall[t]||marked[t])continue;
            q[j++]=t;marked[t]=true;
        }
    }
    return 6;
}
int flee(Pursuit &p,int action,int opponent,float &reward){
    World &w=p.w;
    if(w.finish){reward=0;return w.finish;}
    int chase=opponent<0?hunt(p):opponent;
    w.ticks++;
    auto move=[&](Actor &a,int choice,int &mx,int &my,int &blocked){
        Actor old=a;
        blocked=0;
        if(choice<4){
            a.d=choice;
            int x=a.x+dx[choice],y=a.y+dy[choice];
            if(solid(w,x,y))blocked=1;
            else {a.x=x;a.y=y;}
        }else if(choice<6)a.d=(a.d+(choice==4?3:1))%4;
        mx=a.x-old.x;my=a.y-old.y;
    };
    // Both choose from the previous snapshot. A successful seeker move
    // ends the turn before the hider can slip through the tag.
    move(w.s,chase,w.mx,w.my,w.blocked);
    int gap=separation(w,w.h.x,w.h.y);
    int lastX=p.vx,lastY=p.vy;
    if(!tag(w))move(w.h,action,p.vx,p.vy,p.blocked);
    int dist=separation(w,w.h.x,w.h.y);
    bool now=visible(w,w.s,w.h.x,w.h.y);
    if(now)p.exposed++;
    if(w.seen&&!now)w.loss++;
    if(!now)w.missing++;
    if(now&&w.missing){
        w.returns++;w.totalGap+=w.missing;w.missing=0;
    }
    w.longest=std::max(w.longest,w.missing);
    w.seen=now;
    if(tag(w))w.finish=1;
    else if(w.ticks>=limit)w.finish=2;
    // Staying out of sight is valuable even before an escape. Distance
    // shaping is capped so running to a distant corner stops earning it.
    reward=.055f-.13f*now-.10f*(dist<=3)-.07f*p.blocked
        +.11f*(std::min(dist,7)-std::min(gap,7))
        +(w.finish==2?7.f:w.finish==1?-6.f:0.f);
    if(p.practice){
        // Encourage exploration while training and discourage oscillation
        // in dead ends. Evaluation always uses the original reward.
        int square=tile(w.h.x,w.h.y);
        bool reverse=lastX*p.vx+lastY*p.vy<0;
        reward+=.065f+.085f*!w.visited[square]-.12f*reverse;
        w.visited[square]=1;
    }
    return w.finish;
}
void hiderInput(const Pursuit &p,float *out){
    World view=p.w;
    std::swap(view.s,view.h);
    view.mx=p.vx;view.my=p.vy;view.blocked=p.blocked;
    view.seen=visible(view,view.s,view.h.x,view.h.y);
    observe(view,out);
    // Nearby footsteps provide bearing only, including behind cover.
    bool heard=separation(view,view.h.x,view.h.y)<=5;
    int x=view.h.x-view.s.x,y=view.h.y-view.s.y;
    out[19]=heard?((x>0)-(x<0)):0;
    out[20]=heard?((y>0)-(y<0)):0;
}
}
extern "C" {
int pursuit_size(){return sizeof(Pursuit);}
void pursuit_init(Pursuit *p,int n,int *ids,int *seeds,int mode,int delay){
    for(int i=0;i<n;i++){
        auto &g=p[ids[i]];
        g=Pursuit{};
        reset(g.w,seeds[i],mode,delay);
        g.last=g.w.h;
    }
}
void practice_starts(Pursuit *p,int n,int *ids,int *seeds){
    for(int i=0;i<n;i++){
        auto &g=p[ids[i]];
        World &w=g.w;
        g.practice=true;
        int seed=seeds[i];
        // Half of training spawns use a nearby pursuer from varying sides.
        // The other half use exactly the normal entry lane.
        if(hash(seed,90)%2){
            for(int j=0;j<48;j++){
                int stream=100+5*j;
                int x=7+hash(seed,stream)%21,y=1+hash(seed,stream+1)%17;
                int d=hash(seed,stream+2)%4,range=3+hash(seed,stream+3)%4;
                int u=x+range*dx[d],v=y+range*dy[d];
                if(u<6||solid(w,x,y)||solid(w,u,v))continue;
                w.h={x,y,int(hash(seed,stream+4)%4)};
                w.s={u,v,(d+2)%4};
                w.seen=visible(w,w.s,x,y);
                g.last=w.h;
                break;
            }
        }
        std::fill_n(w.visited,N,0);
        w.visited[tile(w.h.x,w.h.y)]=1;
    }
}
void pursuit_sensors(Pursuit *p,int n,float *out,int seeker){
    for(int i=0;i<n;i++){
        if(seeker)observe(p[i].w,out+19*i);
        else hiderInput(p[i],out+21*i);
    }
}
void pursuit_step(Pursuit *p,int n,int *actions,float *reward,int *done,int *opponents){
    for(int i=0;i<n;i++)done[i]=flee(p[i],actions[i],opponents?opponents[i]:-1,reward[i]);
}
void pursuit_stats(Pursuit *p,int n,int *out){
    for(int i=0;i<n;i++){
        stats(&p[i].w,1,out);out[8]=p[i].exposed;out+=9;
    }
}
}

