#include <cuda_bf16.h>
#include <cuda_runtime.h>
using B=__nv_bfloat16;
__global__ void joint(int n,const B*u,const B*s,const B*g,B*o){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n*2048)o[i]=__float2bfloat16_rn(fmaf(1.f/(1.f+expf(-float(g[i/2048]))),float(s[i]),float(u[i])));
}
__global__ void activate(int n,const B*g,const B*u,B*o){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n*512)o[i]=__float2bfloat16_rn(float(g[i])/(1.f+expf(-float(g[i])))*float(u[i]));
}
extern "C" int blend(int n,const B*x,const B*y,const B*g,B*o,cudaStream_t st){
 if(n<2||n>128)return -1;
 if(g)joint<<<n*8,256,0,st>>>(n,x,y,g,o);else activate<<<n*2,256,0,st>>>(n,x,y,o);
 return int(cudaPeekAtLastError());
}
