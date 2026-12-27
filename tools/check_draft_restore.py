"""CPU-only regression for the measured patch stack in a trusted Seppia tree.

Run with Python 3 and g++ (C++20). This compiles just the transfer method
against simulated device storage. CUDA stream behavior requires a live test.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import subprocess

if not __debug__ or len(sys.argv) != 2:
    raise SystemExit("Run python3 tools/check_draft_restore.py /path/to/patched/seppia")
src = Path(sys.argv[1]) / "src"


def portion(file, start, stop):
    text = (src / file).read_text()
    first = text.index(start)
    return text[first:text.index(stop, first)]


transfer = portion("models/common/dflash2/slots.cpp", "bool DFlash2::transfer_ring",
                   "void DFlash2::reset_slot")
state = portion("models/common/dflash2.h", "    struct RingSnapshot", "    std::byte* kv_ring_base_")
body = r'''#include <array>
#include <cstdint>
#include <vector>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <algorithm>
#include <stdexcept>
using Stream=int;
int syncs=0;
bool fail=false;
namespace cuda {void sync_download(int) {++syncs;if(fail)throw std::runtime_error("sync failed");}}
enum Dir{cudaMemcpyDeviceToHost,cudaMemcpyHostToDevice};
#define CUDA_CHECK(x) x
struct DFlash2{
 static constexpr int N=8,B=2048;
 std::array<std::array<std::byte,B>,N> storage{};
 std::size_t kv_ring_bytes_=B;
 int slot_count_=8,batch_pending_slots_=1,length_=0;
 struct Event{int waits=0;void wait(int){++waits;} operator bool()const{return true;}}batch_draft_done_;
 std::byte* slot_ring_base(int i){return storage.at(i).data();}
 void retain_slot_prefix(int i,int pos,Stream){if(i==0)length_=pos;}
 void cudaMemcpyAsync(void* dst,void* src,std::size_t n,Dir d,int){
   bool src_slot=false,dst_slot=false;
   for(auto& row:storage){src_slot|=src==row.data();dst_slot|=dst==row.data();}
   assert((d==cudaMemcpyDeviceToHost)==src_slot && (d==cudaMemcpyHostToDevice)==dst_slot);
   std::memcpy(dst,src,n);
 }
 bool transfer_ring(int32_t,int,int,bool,Stream);
'''
body += state + "};\n" + transfer + r'''
int main(){
 for(int n:{4,8}){
   DFlash2 d;
   d.slot_count_=n;
   const int p=n==4?261632:130544;
   assert(!d.transfer_ring(0,0,p,false,0));
   for(int round=0;round<4;++round){
      for(int i=0;i<n;++i){
        for(int j=0;j<d.B;++j)d.storage[i][j]=std::byte((j*17+round*31+i)%256);
        assert(d.transfer_ring(i,i,p+round*16,true,0));
      }
      const auto saved=d.storage;
      for(auto& row:d.storage)row.fill(std::byte{0});
      for(int i=0;i<n;++i){
        int slot=(i+1)%n;
        assert(!d.transfer_ring(slot,i,p+round*16-1,false,0));
        assert(d.transfer_ring(slot,i,p+round*16,false,0));
        assert(saved[i]==d.storage[slot]);
      }
      assert(d.length_==p+round*16);
   }
   assert(!d.transfer_ring(n,0,p,true,0));
   assert(!d.transfer_ring(0,-1,p,true,0));
   assert(!d.transfer_ring(-1,0,p,true,0));
   assert(!d.transfer_ring(0,8,p,true,0));
   assert(!d.transfer_ring(0,0,0,true,0));
   d.kv_ring_bytes_-=1;
   assert(!d.transfer_ring(0,0,p+48,false,0));
   d.kv_ring_bytes_+=1;
   fail=true;
   try{d.transfer_ring(0,0,p+48,true,0);assert(false);}catch(std::runtime_error&){}
   fail=false;
   assert(!d.transfer_ring(0,0,p+48,false,0));
   assert(d.batch_draft_done_.waits>=8*n);
 }
 assert(syncs==98);
 puts("48 shuffled ring round trips, 98 sync attempts, invalid restores and interrupted save OK");
}
'''
with TemporaryDirectory(dir=Path.cwd()) as work:
    Path(work, "ring.cpp").write_text(body)
    subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
                    "ring.cpp", "-o", "ring"], check=True, cwd=work)
    subprocess.run(["./ring"], check=True, cwd=work, stderr=subprocess.DEVNULL)


admit = portion("engine/loop.cpp", "spec_gate_.bind_slot(slot_id, req->id);",
                "ar->suffix_synced_pos = start_pos;")
restore = portion("engine/loop_decode.cpp", "spec_gate_.bind_slot(new_slot_id",
                  "target->is_prefilling = true;")
for path in (admit, restore):
    assert path.index("reset_slot(") < path.index("observe_slot(") < path.index("transfer_ring(")
trees = portion("models/qwen4/state.cpp", "s.supports_batch_trees =", "return s;")
assert "!state_->kv_resident.is_active()" in trees
assert "resident KV requires linear verification" in (src / "models/qwen4/batch.cpp").read_text()
print("Initial and readmission restore ordering, resident tree exclusion OK")

decode = (src / "engine/loop_decode.cpp").read_text()
assert "bounded_restore ? 16 :" in decode and "row_cursor <= max_verify_rows" in decode
assert 16 * (2048 // 4 + 2) <= 139264 // 16
print("Measured profile fits the conservative page bound for 16 rows")
