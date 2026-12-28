#include "kernels/moe/moe.h"
#include <cuda_bf16.h>
using namespace seppia;
using namespace seppia::kernels;
using namespace seppia::kernels::moe;
static Shape spec(){return Shape{.hidden=2048,.inter=512,.experts=256,.top_k=8,.softcap_act=false};}
extern "C" size_t size37(int n){return n>=2&&n<=128?route_scratch_bytes(n,spec()):0;}
extern "C" int expert37(int n,const uint16_t*x,const float*logits,const void*gu,const void*down,
 int*ids,float*wt,uint16_t*act,uint16_t*md,uint16_t*out,int8_t*q,float*ds,int*order,void*buf,size_t cap,cudaStream_t stream){
 if(!size37(n)||size37(n)!=cap)return -1;
 try{
  const auto sh=spec();
  LaunchPolicy pol{.cc=86,.sms=82,.smem_block_optin_bytes=101376};
  Expert e{.w13=gu,.w2=down,.w13_format=ExpertFormat::iq4_xs,.w2_format=ExpertFormat::q4_k,.gate_up=GateUpLayout::split};
  auto w=bind_route_work(Workspace{.scratch=buf,.scratch_bytes=cap},n,sh);
  topk(logits,nullptr,n,ids,wt,w.counts,stream,sh,RouterScore::softmax);
  route(ids,n,w,stream);
  quantize_q8(x,n,2048,q,ds,stream);
  wgemm_gate_up_q8(e,q,ds,n,w,act,pol,stream);
  quantize_q8(act,8*n,512,q,ds,stream);
  wgemm_down_q8(e,q,ds,n,w,md,pol,stream);
  combine(md,wt,n,out,stream,sh);
  return (int)cudaMemcpyAsync(order,w.pair_dst,8*n*sizeof(int),cudaMemcpyDeviceToDevice,stream);
 }catch(...){return -2;}
}
