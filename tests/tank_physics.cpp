#include "../tank/arena.cpp"
#include <cassert>
int main(){
    World v{};
    reset(v,466,1,0);
    Shell s{0.5,0.5,-6,-6,8,1};
    reflect(v,s);
    assert(s.x>0 && s.y>0 && s.vx>0 && s.vy>0 && v.bounces==1);
    auto wall=v.walls[0];
    s={wall.x-1,10,9,0,80,0};
    for(int j=0;j<5;j++)reflect(v,s);
    assert(s.vx<0 && s.x<wall.x);
    float r=0;
    for(int i=0;i<2;i++)v.bullets[i]={v.a[i].x,v.a[i].y,6,0,70,1-i};
    assert(step(v,0,0,r)==3);
    reset(v,1,1,1);
    v.bullets[0]={v.a[0].x,v.a[0].y,6,0,70,0};
    assert(step(v,0,0,r)==2);
    reset(v,1,1,1);
    v.bullets[0]={150,150,7,0,1,1};
    step(v,0,0,r);
    assert(v.bullets[0].life==0);
    float before[40],after[40];
    v.bullets[0]={150,120,7,0,34,0};
    observe(v,0,before);
    v.bullets[0]={150,120,-7,0,25,1};
    observe(v,0,after);
    assert(!memcmp(before,after,sizeof(after)));

    // Holding still loses this exchange. A lateral shot clears the
    // incoming shell while hitting the opponent on the same trajectory.
    reset(v,11,1,0);
    v.a[0]={40,120,0,0,0,0};
    v.a[1]={320,120,pi,0,0,0};
    v.bullets[0]={110,120,-v.speed,0,82,1};
    World still=v;
    for(int i=0;i<20 && !still.outcome;i++)step(still,0,0,r);
    assert(still.outcome==2);
    step(v,10,0,r);
    assert(v.a[0].shots==1 && v.a[0].y<120);
    for(int i=0;i<60 && !v.outcome;i++)step(v,i<5?8:0,0,r);
    assert(v.outcome==1 && v.a[0].hits==1);
    assert(v.direct && v.hitRange>270);
    // A banked shell can win but cannot count as a direct win.
    reset(v,11,1,0);
    v.a[1].x=330; v.a[1].y=120;
    v.bullets[0]={359,120,v.speed,0,60,0,0,230};
    for(int i=0;i<9 && !v.outcome;i++)step(v,0,0,r);
    assert(v.bounces==1 && v.outcome==1 && !v.direct && v.hitRange==230);
    reset(v,11,1,0);
    v.a[0]={120,120,0,0,0,0};
    v.a[1]={240,120,pi,0,0,0};
    step(v,5,0,r,0);
    assert(r>.4);
    for(int i=0;i<25 && !v.outcome;i++)step(v,0,0,r);
    assert(v.direct && v.hitRange==120 && r>8);


    // Isolate the clock and firing schedule from early deaths.
    for(int shots: {14,16,18,20,22,24,26,28,30}){
        reset(v,466,0,1,900,shots);
        for(int i=1;i<=900;i++){
            for(auto &b:v.bullets)b.life=0;
            step(v,5,-1,r);
            assert(v.outcome==(i==900?1:0));
            if(i%180==0)assert(v.a[1].shots==shots*(i/180));
            assert(v.a[0].shots==0);
        }
    }
}
