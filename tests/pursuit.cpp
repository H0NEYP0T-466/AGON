#include "../hide/arena.cpp"
#include <cassert>
#include <cstring>

int main(){
    Pursuit p{};
    auto &w=p.w;
    reset(w,466,0,2);
    p.last=w.h;
    float obs[21], other[21], reward;
    // A hidden, distant seeker cannot influence the hider's inputs.
    w.h={18,4,0};w.s={10,4,0};
    hiderInput(p,obs);
    w.s={9,4,0};
    hiderInput(p,other);
    assert(!memcmp(obs,other,sizeof(obs)));
    for(int i=16;i<21;i++)assert(!obs[i]);
    // Footsteps reveal only the bearing when the hider faces away.
    w.s={15,4,0};
    hiderInput(p,obs);
    w.s={16,4,0};
    hiderInput(p,other);
    assert(!memcmp(obs,other,sizeof(obs)) && obs[19]==-1 && !obs[16]);
    w.h.d=2;
    hiderInput(p,obs);
    assert(obs[16] && obs[17]<0);
    // A game ending on tick 96 is an escape unless a tag occurs.
    w.ticks=limit-1;
    w.s={2,mid,0};
    assert(flee(p,6,6,reward)==2 && reward>0);
    w.ticks=limit-1; w.finish=0;
    w.s={16,4,0};w.h={18,4,0};
    assert(flee(p,0,0,reward)==1 && reward<0 && w.h.x==18);
    // All scripts keep their last known target between updates.
    for(int mode=0;mode<3;mode++){
        reset(w,466,mode,2);
        w.ticks=1;w.seen=false;p.last={8,mid,0};
        hunt(p);
        assert(p.last.x==8);
        w.ticks=mode==0?10:mode==1?6:3;
        hunt(p);
        assert(p.last.x==w.h.x && p.last.y==w.h.y);
    }
}
