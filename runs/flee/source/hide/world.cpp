// Hide & Seek. Tile centres use integer coordinates. No rendering dependencies.
#include <algorithm>
#include <cmath>
#include <cstdint>
namespace {
constexpr int W=29,H=19,N=W*H,mid=H/2,limit=96;
constexpr int dx[]={1,0,-1,0},dy[]={0,1,0,-1};
struct Actor {int x,y,d;};
struct World {
    unsigned char wall[N], visited[N];
    Actor s,h;
    int ticks,mode,side,delay,door,finish,first,loss,missing,returns,totalGap,longest;
    int mx,my,blocked,seen,evading,diverted;
};
int tile(int x,int y){return y*W+x;}
unsigned hash(unsigned n,int stream){
    n+=stream*0x9e3779b9u;
    n^=n>>16;n*=0x7feb352du;n^=n>>15;n*=0x846ca68bu;n^=n>>16;
    return n;
}
bool closed(const World &w){return w.ticks>0 && w.ticks<=w.delay;}
bool solid(const World &w,int x,int y){
    return x<0||x>=W||y<0||y>=H||w.wall[tile(x,y)]||(x==5 && closed(w));
}
// Supercover traversal. Two tiles touching at a corner cannot admit a ray.
bool sight(const World &w,Actor a,int x,int y){
    int u=x-a.x,v=y-a.y, sx=(u>0)-(u<0),sy=(v>0)-(v<0);
    int m=std::abs(u),n=std::abs(v),i=0,j=0;
    while(i<m||j<n){
        int cmp=(1+2*i)*n-(1+2*j)*m;
        if(cmp==0&&(solid(w,a.x+sx,a.y)||solid(w,a.x,a.y+sy)))return false;
        if(cmp<=0){a.x+=sx;i++;}
        if(cmp>=0){a.y+=sy;j++;}
        if(solid(w,a.x,a.y))return false;
    }
    return true;
}
bool visible(const World &w,Actor a,int x,int y){
    int u=x-a.x,v=y-a.y,dot=u*dx[a.d]+v*dy[a.d],dist=u*u+v*v;
    return dot>=0 && 2*dot*dot>=dist && dist<=36 && sight(w,a,x,y);
}
bool tag(const World &w){
    int u=w.h.x-w.s.x,v=w.h.y-w.s.y;
    return u*u+v*v<=1 && visible(w,w.s,w.h.x,w.h.y);
}
Actor headStart(int side,int tick){
    if(tick<3)return {5+tick,mid,0};
    return {7,mid+side,side>0?1:3};
}
void reset(World &w,int seed,int mode,int delay){
    w=World{};
    w.mode=mode<0?hash(seed,3)%3:mode;
    w.side=hash(seed,4)%2?1:-1;
    w.delay=delay<0?(hash(seed,5)%2?10:2):delay;
    w.door=4+int(hash(seed,1)%2);
    for(int y=0;y<H;y++)for(int x=0;x<W;x++){
        int a=std::min(y,H-1-y);
        w.wall[tile(x,y)]=!x||!y||x==W-1||y==H-1||
            (x==5&&std::abs(y-mid)>1)||
            (x==13&&y!=mid&&a!=w.door&&a!=w.door+1)||
            (x>=15&&y==mid);
    }
    for(int sign:{-1,1}){
        // Leave the entry lanes, both doorways and the outside loop clear.
        auto crate=[&](int x,int offset){w.wall[tile(x,mid+sign*offset)]=1;};
        crate(2+hash(seed,sign+10)%2,6);
        crate(2+hash(seed,sign+40)%2,3);
        crate(9+hash(seed,sign+20)%3,7);
        crate(9+hash(seed,sign+50)%3,2);
        crate(16,2);
        crate(16,7);
        int cover=3+hash(seed,sign+30)%3;
        crate(20,cover);
        crate(20,cover+1);
        crate(23,2+hash(seed,sign+60)%2);
        crate(24,6+hash(seed,sign+70)%2);
    }
    w.s={2,mid,0};
    w.h=headStart(w.side,3);
    w.visited[tile(w.s.x,w.s.y)]=1;
    w.seen=visible(w,w.s,w.h.x,w.h.y);
    w.first=w.seen?0:-1;
}

// The scripted opponent hears nearby footsteps (even behind cover).
// Route choices never enter tagging range. Once interrupted, don't try to
// rejoin an old route through the pursuer.
int separation(const World &w,int x,int y){
    return std::abs(w.s.x-x)+std::abs(w.s.y-y);
}
void hide(World &w){
    auto &h=w.h;
    int gap=separation(w,h.x,h.y);
    w.evading=gap<=2 || (gap<=5 && (h.x>=13 || w.diverted));
    if(w.evading)w.diverted=1;
    int direction=-1;
    if(w.diverted){
        // Hold and Relocate stop once safe. Double back keeps circling.
        if(!w.evading && w.mode!=2)return;
        // Pursuers are faster. Hold moves every other tick, the others
        // get two out of three ticks during a close chase.
        if(w.mode==0 ? w.ticks%2 : w.ticks%3==0)return;
        int best=-1000;
        for(int i=0;i<4;i++){
            int d=(h.d+i)%4,x=h.x+dx[d],y=h.y+dy[d];
            int dist=separation(w,x,y);
            if(solid(w,x,y)||dist<=1||(w.evading && dist<gap))continue;
            int exits=0;
            for(int j=0;j<4;j++)
                if(j!=(d+2)%4 && !solid(w,x+dx[j],y+dy[j]))exits++;
            int score=3*exits+4*(d==h.d)-6*(i==2);
            if(w.evading){
                if(!sight(w,w.s,x,y))score+=7;
                if(!visible(w,w.s,x,y))score+=2;
            }
            if(score>best){best=score;direction=d;}
        }
    }else{
        int y=w.side<0?w.door:H-1-w.door;
        int outward=w.side<0?3:1;
        if(h.x==7 && h.y!=y)direction=outward;
        else if(h.x<18 && w.ticks<=15)direction=0;
        else if(w.mode && w.ticks>=16 && w.ticks%2==0){
            // Round the central stack. Relocate stops at the far corner.
            int phase=(w.ticks-16)/2, rise=std::abs(y-(w.side<0?1:H-2));
            if(phase<rise)direction=outward;
            else if(w.mode==2 || phase<rise+8){
                int k=(phase-rise)%30;
                direction=k<8?0:k<15?(outward+2)%4:k<23?2:outward;
            }
        }
    }
    if(direction<0)return;
    int x=h.x+dx[direction],y=h.y+dy[direction];
    if(!solid(w,x,y) && separation(w,x,y)>1)h={x,y,direction};
}
// Distance on the static floor graph used only by the training reward.
// Reverse BFS stops as soon as both positions have been reached.
int progress(const World &w,Actor old){
    if(!w.mx&&!w.my)return 0;
    int start=tile(w.h.x,w.h.y),a=tile(old.x,old.y),b=tile(w.s.x,w.s.y);
    int q[N],i=0,j=1;
    unsigned char d[N]={};
    d[start]=1;q[0]=start;
    while(i<j&&(!d[a]||!d[b])){
        int p=q[i++];
        for(int k:{1,-1,W,-W}){
            int t=p+k;
            if(!w.wall[t]&&!d[t]){q[j++]=t;d[t]=d[p]+1;}
        }
    }
    return int(d[a])-int(d[b]);
}
int step(World &w,int action,float &reward){
    if(w.finish){reward=0;return w.finish;}
    Actor old=w.s;
    auto &a=w.s;
    w.ticks++;
    w.blocked=0;
    if(action<4){
        a.d=action;
        int x=a.x+dx[a.d],y=a.y+dy[a.d];
        if(solid(w,x,y))w.blocked=1;
        else {a.x=x;a.y=y;}
    }else if(action<6)a.d=(a.d+(action==4?3:1))%4;
    w.mx=a.x-old.x;w.my=a.y-old.y;
    if(!tag(w))hide(w);
    int now=visible(w,w.s,w.h.x,w.h.y);
    if(!now&&w.seen)w.loss++;
    if(!now&&w.first>=0){
        w.missing++;
        w.longest=std::max(w.longest,w.missing);
    }
    bool foundAgain=now&&w.missing&&!w.returns;
    if(now&&w.missing){
        w.returns++;w.totalGap+=w.missing;w.missing=0;
    }
    if(now&&w.first<0)w.first=w.ticks;
    w.seen=now;
    if(tag(w))w.finish=1;
    else if(w.ticks>=limit)w.finish=2;
    int p=tile(a.x,a.y);
    reward=.19f*progress(w,old)-.035f-.09f*w.blocked+.045f*!w.visited[p]
        +.85f*foundAgain
        +(w.finish==1?9.f:w.finish==2?-3.f:0.f);
    w.visited[p]=1;
    return w.finish;
}
void observe(const World &w,float *out){
    auto a=w.s;
    *out++=a.x/float(W-1);*out++=a.y/float(H-1);
    *out++=dx[a.d];*out++=dy[a.d];*out++=w.mx;*out++=w.my;
    *out++=1-w.ticks/float(limit);*out++=w.blocked;
    for(int i=0;i<8;i++){
        int u=dx[i/2]+(i%2)*dx[(i/2+1)%4],v=dy[i/2]+(i%2)*dy[(i/2+1)%4];
        int k=1;
        while(k<=6&&!solid(w,a.x+k*u,a.y+k*v))k++;
        *out++=(k-1)/6.f;
    }
    *out++=w.seen;
    *out++=w.seen?std::clamp((w.h.x-a.x)/6.f,-1.f,1.f):0;
    *out++=w.seen?std::clamp((w.h.y-a.y)/6.f,-1.f,1.f):0;
}
}
extern "C" {
int world_size(){return sizeof(World);}
void init(World *w,int n,int *ids,int *seeds,int mode,int delay){
    for(int i=0;i<n;i++)reset(w[ids[i]],seeds[i],mode,delay);
}
void sensors(World *w,int n,float *obs){for(int i=0;i<n;i++)observe(w[i],obs+i*19);}
void advance_world(World *w,int n,int *actions,float *reward,int *done){
    for(int i=0;i<n;i++)done[i]=step(w[i],actions[i],reward[i]);
}
void stats(World *world,int n,int *out){
    for(int i=0;i<n;i++){
        auto &w=world[i];
        for(int v:{w.finish,w.ticks,w.mode,w.delay,w.loss,w.returns,w.totalGap,w.longest})*out++=v;
    }
}
void snapshot(World *w,int *data,unsigned char *cells,int prep){
    World copy;
    if(prep>=0){
        copy=*w;w=&copy;
        w->h=headStart(w->side,prep);
        w->seen=false;
    }
    for(int v:{w->s.x,w->s.y,w->s.d,w->h.x,w->h.y,w->h.d,w->seen,w->returns,w->finish,int(closed(*w)),w->evading})*data++=v;
    for(int y=0;y<H;y++)for(int x=0;x<W;x++)
        *cells++=w->wall[tile(x,y)] | ((prep<0&&visible(*w,w->s,x,y))<<1) | (visible(*w,w->h,x,y)<<2);
}
}

