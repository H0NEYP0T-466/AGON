#include "../hide/world.cpp"
#include <cassert>
#include <cstring>
int main(){
    World w{};
    float reward;
    for(int seed=0;seed<1000;seed++){
        reset(w,seed,-1,10);
        assert(w.seen && !tag(w));
        // All walkable squares must be reachable after the shutter opens.
        bool visited[N]={};
        int q[N]={tile(w.s.x,w.s.y)},i=0,j=1;
        visited[q[0]]=true;
        while(i<j){
            int p=q[i++];
            for(int k:{1,-1,W,-W}){
                int t=p+k;
                if(!w.wall[t]&&!visited[t]){visited[t]=true;q[j++]=t;}
            }
        }
        for(int k=0;k<N;k++)assert(visited[k]!=bool(w.wall[k]));
        World opposite=w;
        opposite.side=-w.side;
        opposite.h=headStart(opposite.side,3);
        for(int t=1;t<=10;t++){
            step(w,0,reward);step(opposite,0,reward);
            assert(w.s.x<=4 && !w.seen && !opposite.seen);
            float x[19],y[19];
            observe(w,x);observe(opposite,y);
            assert(!memcmp(x,y,sizeof(x)) && !x[16] && !x[17] && !x[18]);
        }
        step(w,0,reward);
        assert(w.s.x==5 && !closed(w));
        for(int mode=0;mode<3;mode++){
            reset(w,seed,mode,2);
            for(int t=1;t<=limit;t++){
                Actor before=w.h;
                step(w,6,reward);
                int distance=std::abs(before.x-w.h.x)+std::abs(before.y-w.h.y);
                assert(!w.evading && !solid(w,w.h.x,w.h.y));
                assert(distance<=1);
                if(t==15)assert(w.h.x==18);
                if(t>=42)assert(distance==(mode==2 && !(t%2)));
            }
            // A nearby pursuer interrupts even Hold. A detour must never
            // walk into a tag or shorten the gap when in danger.
            w.h={18,4,2};w.s={16,4,0};w.ticks=44;
            hide(w);
            assert(w.evading && separation(w,w.h.x,w.h.y)==3);
            for(int d=0;d<4;d++)for(int gap=1;gap<=5;gap++){
                w.s={18+dx[d]*gap,4+dy[d]*gap,0};
                if(solid(w,w.s.x,w.s.y))continue;
                w.h={18,4,d};
                hide(w);
                assert(separation(w,w.h.x,w.h.y)>gap);
            }
        }
    }
    reset(w,466,0,2);
    w.s={4,mid,0};w.h={6,mid,2};
    assert(sight(w,w.s,6,mid));
    w.ticks=1;
    assert(!sight(w,w.s,6,mid)&&!tag(w));
    w.ticks=5;
    w.s={14,mid,0};w.h={15,mid-1,2};
    assert(!sight(w,w.s,15,mid-1)); // Corner
    w.s={14,mid-1,2};
    assert(!tag(w));
    w.s.d=0;
    assert(tag(w));
    w.s={14,4,0};w.h={14,4,0};
    assert(tag(w));
    w.s={6,mid,0};
    assert(visible(w,w.s,12,mid) && !visible(w,w.s,13,mid));
    assert(visible(w,w.s,7,mid-1) && !visible(w,w.s,7,mid-2));
}
