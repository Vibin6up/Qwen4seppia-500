#include "kernels/gdn/gdn.h"
#include <cuda_runtime.h>
using namespace seppia::kernels::gdn;
static Shape shape(){ Shape s{};s.head_map=HeadMap::tiled;return s;}
extern "C" size_t capacity(int n){return n>=2&&n<=128?prefill_conv_workspace_bytes(shape(),n):0;}
using B=__nv_bfloat16;
extern "C" int run36(int n,const B*xz,const B*ba,const float*w,const float*a,const float*d,const float*r,
 float*conv,float*state,B*core,B*gated,void*work,size_t bytes,cudaStream_t st){
 if(!capacity(n)||capacity(n)!=bytes)return -1;
 try {
 prefill_conv(shape(),{.qkv=xz,.qkv_stride=12288,.conv_w=w,.conv_state_in=conv,.conv_state_out=conv,
 .a=ba+32,.b=ba,.ba_stride=64,.a_log=a,.dt_bias=d,.a_is_neg_exp=true,
 .state_in=state,.state_out=state,.out=core,.tokens=n,.sms=82,.workspace=work,.workspace_bytes=bytes},st);
 rms_norm_gated_sigmoid_strided(core,xz+8192,12288,r,n,32,128,1e-6f,gated,st);
 return int(cudaPeekAtLastError());
 }catch(...){return -2;}
}
