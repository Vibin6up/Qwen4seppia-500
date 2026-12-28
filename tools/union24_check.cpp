// CPU-only layout and upper-bound checks against a direct enumeration.
#include "kernels/attn/kv_resident.h"
#include "union24.h"
#include <cassert>
#include <bitset>
#include <iostream>
#include <random>
#include <set>

int main(){
    std::mt19937 rng(2408);
    seppia::experiment::Plan plan;
    using Slot = seppia::kernels::SlotInput;
    int together=0, split=0;
    for(int t=0; t<65536; ++t) {
        int total=0;
        const int rows=17+(t%8);
        Slot slots[8]{};
        for(int i=0;i<8;++i){
            int width=i==7 ? rows-total : 1+rng()%std::min(7,rows-total-(7-i));
            if(width>16){ --t;total=0;break; }
            slots[i].slot_id=7-i;
            slots[i].seq_tokens=65536+(rng()%65500);
            slots[i].offset_rows=total;
            slots[i].draft_tokens=width-1;
            total+=width;
        }
        if(!total) continue;
        assert(plan.setup(slots,8,rows,16));
        int next=0, checked=0;
        for(int j=0;j<plan.groups;++j){
            const auto g=plan.tiles[j];
            assert(g.first==next && g.size>0 && next+g.size<=8);
            int width=0;
            for(int i=0;i<g.size;i++) width+=slots[next+i].draft_tokens+1;
            assert(g.rows==width && 512*width+3*g.size<=8224 && width<=16);
            checked+=width;
            next+=g.size;
        }
        assert(checked==rows && next==8);
        if(t<512) {
            int upper=0,exact=0;
            for(const auto& s:slots){
                std::bitset<8192> seen;
                std::set<int> need;
                int extra=0;
                for(int k=0;k<512*(1+s.draft_tokens);k++){
                    int block=t%3==0?k*4:int(rng()%(t%3==1?500:37000));
                    if(t%3 && k%9==0)block=-1;
                    if(block<0) continue;
                    int page=block/4;
                    if(page<8192) seen.set(page);
                    else ++extra;
                    need.insert(page);
                }
                for(int p=(s.seq_tokens/4)*4;p<=s.seq_tokens+s.draft_tokens;p++) need.insert(p/16);
                upper+=int(seen.count())+extra+3;
                exact+=int(need.size());
            }
            assert(upper>=exact);
            if(upper<=8224)++together;else ++split;
        }
        assert(!plan.setup(slots,8,rows+1,16));
        slots[0].slot_id=slots[1].slot_id;
        assert(!plan.setup(slots,8,rows,16));
    }
    assert(together>0 && split>0);
    std::cout<<"65536 layouts, 512 page bounds, combined "<<together
             <<", split "<<split<<"\n";
}
