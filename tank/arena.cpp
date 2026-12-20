// Headless fixed-step arcade physics. Python owns one contiguous World per arena.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstring>
namespace {
constexpr int W=360,H=240,R=11,N=16,limit=180;
constexpr double pi=3.141592653589793;
struct Actor { double x,y,angle; int cooldown,shots,hits; };
struct Shell { double x,y,vx,vy; int life,owner,rebounds; double range; };
struct Wall { double x,y,w,h; };
struct World {
    Actor a[2]; Wall walls[4]; Shell bullets[N];
    int ticks, battle, hard, period, outcome, bounces, seed;
    double speed,patrolPhase;
    double gun[2],closest,hitRange;
    int direct;
    int duration,shotsPerWindow;
};
double noise(int seed,int stream) {
    uint32_t n=uint32_t(seed)+uint32_t(stream)*0x9e3779b9u;
    n^=n>>16;n*=0x7feb352du;n^=n>>15;n*=0x846ca68bu;n^=n>>16;
    return double(n)/4294967296.;
}
void reset(World &v,int seed,int mode,int hard,int duration=limit,int shots=0){
    v=World{};v.seed=seed;
    v.battle=mode<0?noise(seed,1)<.75:mode;
    v.hard=hard<0?noise(seed,2)<.25:hard;
    v.duration=v.battle?limit:duration;
    v.shotsPerWindow=v.battle?0:shots;
    v.period=(v.hard?14:22)+int(noise(seed,3)*6);
    v.speed=(v.hard?8.:6.)+noise(seed,4);
    double y=70+100*noise(seed,5),z=70+100*noise(seed,6);
    double a=atan2(z-y,280);
    double offset=.42*(noise(seed,7)-.5);
    v.a[0]={40,y,a+offset,0,0,0};
    v.a[1]={320,z,a+pi-offset,0,0,0};
    v.gun[0]=v.a[0].angle;
    v.gun[1]=v.a[1].angle;
    v.closest=hypot(280,z-y);
    v.patrolPhase=2*pi*noise(seed,8);
    // Open central firing lane. Staggered side cover with variable gaps.
    for(int i=0;i<4;i++){
        double x=(i<2?85:220)+noise(seed,10+i)*43;
        double h=32+noise(seed,20+i)*39;
        v.walls[i]={x,i%2?H-h:0,14+noise(seed,30+i)*12,h};
    }
}
bool inside(double x,double y,Wall b,double pad){
    return x>b.x-pad&&x<b.x+b.w+pad&&y>b.y-pad&&y<b.y+b.h+pad;
}
bool freeAt(World &v,double x,double y,Actor other){
    if(x<R||x>W-R||y<R||y>H-R||hypot(x-other.x,y-other.y)<2*R)return false;
    for(auto w:v.walls)if(inside(x,y,w,R))return false;
    return true;
}
void fire(World &v,int id){
    Actor &a=v.a[id];
    if(a.cooldown || (!id&&!v.battle))return;
    for(auto &b:v.bullets)if(!b.life){
        // Launch from centre with a short shooter-only grace period.
        double range=hypot(a.x-v.a[1-id].x,a.y-v.a[1-id].y);
        b={a.x,a.y,v.speed*cos(v.gun[id]),v.speed*sin(v.gun[id]),90,id,0,range};
        a.cooldown=15; a.shots++;return;
    }
}
void reflect(World &v,Shell &b){
    double x=b.x+b.vx/5, y=b.y+b.vy/5;
    bool rx=x<0||x>W,ry=y<0||y>H;
    for(auto wall:v.walls)if(inside(x,y,wall,0)){
        bool horizontal=b.x<=wall.x||b.x>=wall.x+wall.w;
        bool vertical=b.y<=wall.y||b.y>=wall.y+wall.h;
        rx|=horizontal;ry|=vertical;
    }
    if(rx){b.vx=-b.vx;x=b.x+b.vx/5;}
    if(ry){b.vy=-b.vy;y=b.y+b.vy/5;}
    if(rx||ry){v.bounces++;b.rebounds++;}
    b.x=x;b.y=y;
}
bool trigger(int act){return act==5||act==10||act==11||act==12;}

// The rival weaves between firing positions. Course and cadence depend
// only on the map seed and clock, so policies face the same patrol.
void patrol(World &v){
    auto &a=v.a[1];
    double t=v.ticks, phase=v.patrolPhase;
    double x=300+31*cos(.054*t+phase);
    double y=120+(v.hard?59:43)*sin((v.hard?.057:.044)*t+phase);
    double dx=x-a.x,dy=y-a.y;
    double f=std::min(1.,(v.hard?2.9:2.2)/std::max(.01,hypot(dx,dy)));
    if(freeAt(v,a.x+dx*f,a.y,v.a[0]))a.x+=dx*f;
    if(freeAt(v,a.x,a.y+dy*f,v.a[0]))a.y+=dy*f;
}

// Reward a change in projected clearance from an incoming shot. Only the
// reward sees velocity. The policy still has to infer motion from history.
double evasion(World &v,double x,double y){
    double delta=0;
    for(const auto &b:v.bullets)if(b.life && b.owner==1){
        double dx=x-b.x,dy=y-b.y;
        double ticks=(dx*b.vx+dy*b.vy)/(v.speed*v.speed);
        if(ticks<=0 || ticks>std::min(18,b.life))continue;
        auto risk=[&](double u,double w){
            double miss=fabs((u-b.x)*b.vy-(w-b.y)*b.vx)/v.speed;
            return std::max(0.,1.-miss/22.);
        };
        delta+=risk(x,y)-risk(v.a[0].x,v.a[0].y);
    }
    return std::clamp(delta,-.2,.2);
}

int step(World &v,int p,int q,float &reward,double gun=NAN,double gun2=NAN){
    if(v.outcome){reward=0;return v.outcome;}
    v.ticks++;
    bool blocked=false;
    auto &me=v.a[0],&enemy=v.a[1];
    const double x0=me.x,y0=me.y;
    const double before=hypot(enemy.x-x0,enemy.y-y0);
    for(auto &a:v.a)if(a.cooldown)a.cooldown--;
    const bool script=q<0;
    if(script){
        if(q==-1)patrol(v);
        // Seed and clock, never the agent's action, determine shot jitter.
        // The default cadence and jitter reproduce the training maps. Optional
        // Survival rates schedule shots relative to tick 4, without timer drift.
        int shotIndex=v.ticks/v.period;
        bool shoot=(v.ticks-4)%v.period==0;
        if(v.shotsPerWindow){
            int elapsed=std::max(0,v.ticks-4);
            shotIndex=elapsed*v.shotsPerWindow/limit;
            shoot=v.ticks==4 || (elapsed>0 && shotIndex>(elapsed-1)*v.shotsPerWindow/limit);
        }
        double err=(noise(v.seed,100+shotIndex)-.5)*(v.hard?.085:.145);
        v.gun[1]=atan2(me.y-enemy.y,me.x-enemy.x)+err;
        enemy.angle=v.gun[1];
        q=shoot?5:0;
        if(q==5)enemy.cooldown=0;
    }
    for(int i=0;i<2;i++){
        auto &a=v.a[i];int act=i?q:p;
        a.angle+=((act==4||act==7)-(act==3||act==6))*.14;
        double d=act==2?-3.1:act==1||act==6||act==7||act==12?3.6:0.;
        double command=i?gun2:gun;
        if(!i||!script){
            if(std::isfinite(command)){
                double change=std::remainder(command-v.gun[i],2*pi);
                v.gun[i]+=std::clamp(change,-.19,.19);
            }else v.gun[i]=a.angle;
        }
        double strafe=act==8||act==10?-3.3:act==9||act==11?3.3:0;
        double x=a.x+d*cos(a.angle)-strafe*sin(a.angle);
        double y=a.y+d*sin(a.angle)+strafe*cos(a.angle);
        if(freeAt(v,x,y,v.a[1-i])){a.x=x;a.y=y;}
        else if(!i)blocked=true;
    }
    const double range=hypot(enemy.x-me.x,enemy.y-me.y);
    v.closest=std::min(v.closest,range);
    double dodge=evasion(v,x0,y0);
    bool shot=trigger(p)&&!me.cooldown&&v.battle;
    if(trigger(p))fire(v,0);
    if(trigger(q))fire(v,1);
    bool hit[2]={false,false};
    for(auto &b:v.bullets)if(b.life){
        for(int j=0;j<5&&b.life;j++){
            reflect(v,b);
            for(int i=0;i<2;i++){
                // Scripted rival cannot destroy itself. All player shells can rebound.
                if(i==b.owner && (b.life>=86||(script&&i==1)))continue;
                auto a=v.a[i];
                if((b.x-a.x)*(b.x-a.x)+(b.y-a.y)*(b.y-a.y)<=R*R){
                    hit[i]=true;
                    if(i!=b.owner){
                        v.a[b.owner].hits++;
                        if(b.owner==0){
                            v.direct=b.rebounds==0;
                            v.hitRange=b.range;
                        }
                    }
                    b.life=0;break;
                }
            }
        }
        if(b.life)--b.life;
    }
    // 1 win/survival, 2 loss, 3 draw. The finite horizon is a game rule.
    if(hit[0]||hit[1])v.outcome=hit[0]&&hit[1]?3:hit[0]?2:1;
    else if(v.ticks==v.duration)v.outcome=v.battle?3:1;
    double alignment=cos(atan2(enemy.y-me.y,enemy.x-me.x)-v.gun[0]);
    double lateral=fabs((me.x-x0)*(enemy.y-y0)-(me.y-y0)*(enemy.x-x0))
                  /hypot(enemy.x-x0,enemy.y-y0);
    // Potential is flat in the preferred combat band. A hit is paid at
    // its launch range so firing from spawn then rushing cannot exploit it.
    auto gap=[](double d){return std::max(0.,d-108.)+std::max(0.,60.-d);};
    double closing=.082*(gap(before)-gap(range));
    double shotValue=range>165 ? -.85 : .55*exp(12*(alignment-1))-.08;
    double win=v.direct?(v.hitRange<=165?9.:2.):.75;
    reward=(v.battle?closing+.006*lateral:.014+.006*lateral)
        +.56*dodge-(blocked?.06:0)
        +(shot?shotValue:0)-(trigger(p)&&!shot?.04:0)
        -(v.battle&&range<145&&!me.cooldown?.055:0)
        +(v.outcome==2?-6.:v.outcome==1?(v.battle?win:5.):0);
    return v.outcome;
}
void observe(World &v,int id,float *out){
    const auto &a=v.a[id],&b=v.a[1-id];
    const double cs=cos(a.angle),sn=sin(a.angle),dx=b.x-a.x,dy=b.y-a.y,d=hypot(dx,dy);
    *out++=a.x/W;*out++=a.y/H;*out++=cs;*out++=sn;
    *out++=a.cooldown/15.;*out++=v.battle;
    *out++=(cs*dx+sn*dy)/d;*out++=(cs*dy-sn*dx)/d;*out++=d/433.;
    for(int k=0;k<8;k++){
        double t=a.angle+pi*k/4,ux=cos(t),uy=sin(t);
        int s=1;
        while(s<=12&&freeAt(v,a.x+ux*7*s,a.y+uy*7*s,b))s++;
        *out++=(s-1)/12.;
    }
    // Nearest six positions in world axes. No velocities, IDs, ages or owners.
    const Shell *near[6]={}; double ranges[6]={};
    for(auto &s:v.bullets)if(s.life){
        double r=(s.x-a.x)*(s.x-a.x)+(s.y-a.y)*(s.y-a.y);
        for(int j=0;j<6;j++)if(!near[j]||r<ranges[j]||
            (r==ranges[j]&&(s.x<near[j]->x||(s.x==near[j]->x&&s.y<near[j]->y)))){
            for(int k=5;k>j;k--){near[k]=near[k-1];ranges[k]=ranges[k-1];}
            near[j]=&s;ranges[j]=r;break;
        }
    }
    for(auto s:near){
        *out++=s?(s->x-a.x)/W:0;
        *out++=s?(s->y-a.y)/H:0;
        *out++=s?1:0;
    } 
    *out++=b.x/W;*out++=b.y/W;*out++=v.speed/10;
    *out++=cos(v.gun[id]-a.angle);*out++=sin(v.gun[id]-a.angle);
}
}
extern "C" {
int world_size(){return sizeof(World);}
void init(World *v,int count,int *idx,int *seeds,int mode,int hard,int duration,int shots){
    for(int j=0;j<count;j++)reset(v[idx[j]],seeds[j],mode,hard,duration,shots);
}
void advance_world(World *v,int count,int *a,int *b,float *r,int *out,float *g,float *g2){
    for(int j=0;j<count;j++)out[j]=step(v[j],a[j],b[j],r[j],g[j],g2[j]);
}
void sensors(World *v,int count,int id,float *out){
    for(int j=0;j<count;j++)observe(v[j],id,out+j*40);
}
void snapshot(World *v,int count,float *out){
    for(int j=0;j<count;j++){
        auto &w=v[j];
        for(auto a:w.a)for(double d:{a.x,a.y,a.angle,double(a.cooldown),double(a.shots),double(a.hits)})*out++=d;
        for(auto b:w.bullets)for(double d:{b.x,b.y,double(b.life),double(b.owner)})*out++=d;
        for(auto b:w.walls)for(double d:{b.x,b.y,b.w,b.h})*out++=d;
        for(double d:{w.gun[0],w.gun[1],w.closest,w.hitRange,double(w.direct)})*out++=d;
        for(int d:{w.ticks,w.battle,w.hard,w.outcome,w.bounces})*out++=d;
    }
}
}
