#pragma once
#include <array>
namespace seppia::experiment {
struct Tile { int first{}, size{}, rows{}; };
struct Plan {
    std::array<Tile,8> tiles{};
    int united{}, peak{}, groups{},calls{},launches{},max_tile{},active{},total{};
    template<class Slots>
    bool setup(const Slots& slots,int n,int rows,int cap) {
        *this = {};
        if (cap<1 || cap>16 || n<1 || n>8 || rows<1 || rows>24) return false;
        unsigned seen=0;
        for (int i=0; i<n; ++i) {
            const auto& s=slots[i];
            if (s.slot_id<0 || s.slot_id>=8 || (seen & (1u<<s.slot_id)) ||
                s.seq_tokens<65536 || s.offset_rows!=total ||
                s.draft_tokens<0 || s.draft_tokens>=cap) return false;
            seen |= (1u<<s.slot_id);
            const int width=1+s.draft_tokens;
            if (!groups || tiles[groups-1].rows+width>cap) tiles[groups++].first=i;
            auto& group=tiles[groups-1];
            group.size++;
            group.rows+=width;
            if (group.rows>max_tile) max_tile=group.rows;
            total+=width;
        }
        if (total!=rows) return false;
        active=n;
        return true;
    }
};
inline thread_local Plan plan{};
}

namespace seppia::kernels::attn {
int page_bound24(const SlotInput*, const int*, int, int, int, void*, Stream);
}
