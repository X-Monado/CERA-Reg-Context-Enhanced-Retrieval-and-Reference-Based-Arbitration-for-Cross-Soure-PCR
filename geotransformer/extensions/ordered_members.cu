// The score sort stays in PyTorch. Keep the seed, then the first positive
// entry with two unused endpoints. Each ballot filters a whole row at once.
#include <cuda_runtime.h>
#include <cstdint>
using Index = int64_t;
__global__ void members(const Index *r,const Index *s,const Index *groups,
                        const Index *order,const float *weights,
                        int rows,int width,Index *out,float *mass){
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=rows)return;
    const int lane=threadIdx.x%32;
    groups+=row*width; order+=row*width; weights+=row*width;
    out+=row*16; mass+=row*16;
    if(!(weights[0]>0))return;
    int from[2]; Index ref[2],src[2]; bool alive[2];
    #pragma unroll
    for (int part=0;part<2;++part){
        const int t=lane+part*32;
        from[part]=t<width ? int(order[t]) : 0;
        const Index id=groups[from[part]];
        ref[part]=r[id]; src[part]=s[id];
        alive[part]=t<width && weights[from[part]]>0;
    }
    int pos=0;
    for (int i=0;i<16;++i) {
        const Index id=groups[pos];
        if(lane==0) {out[i]=id; mass[i]=weights[pos];}
        if(i==15)break;
        unsigned m[2];
        #pragma unroll
        for(int part=0;part<2;++part){
            alive[part]=alive[part] && ref[part]!=r[id] && src[part]!=s[id];
            m[part]=__ballot_sync(0xffffffff,alive[part]);
        }
        if(!(m[0]|m[1]))break;
        const int next = m[0] ? __ffs(m[0])-1 : 31+__ffs(m[1]);
        pos=int(order[next]);
    }
}
extern "C" int ordered_members(const Index* r,const Index* s,const Index* groups,
                               const Index* order,const float* weights,int rows,int width,
                               Index* out,float* mass,cudaStream_t stream) {
    if(width<1 || width>64 || rows<=0)return cudaErrorInvalidValue;
    members<<<(rows+3)/4,128,0,stream>>>(r,s,groups,order,weights,rows,width,out,mass);
    return cudaGetLastError();
}

// Emit the same interleaved sin/cos as the unmodified sinusoidal position encoder.
__global__ void angles(const float *x,const float *freq,float2 *y, int pairs){
    int k=threadIdx.x+blockIdx.x*blockDim.x;
    if(k<pairs){
        float theta=x[k>>7]*freq[k&127];
        y[k]=make_float2(sinf(theta),cosf(theta));
    }
}
extern "C" int sincos256(const float *x,const float *freq,float *y,int n,cudaStream_t stream) {
    if(n<=0 || n>(1<<23))return cudaErrorInvalidValue;
    angles<<<(n+1)/2,256,0,stream>>>(x,freq,reinterpret_cast<float2*>(y),n*128);
    return cudaGetLastError();
}

// No contraction across squared XYZ terms. Keep the original [M,H,K]
// layout so that the following batched product sees identical strides.
__global__ void kpweight(const float3* q,const float3* p,const int64_t* index,
                         const float3* k,int rows,int n,int width,float inv,float inf,
                         float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows*width*15)return;
    int a=i/15;
    int64_t point=index[a];
    float3 u=q[a/width];
    float3 v=point==n?make_float3(inf,inf,inf):p[point];
    float3 offset=k[i%15];
    float x=(v.x-u.x)-offset.x, y=(v.y-u.y)-offset.y, z=(v.z-u.z)-offset.z;
    // The last-dimension float32 sum of three elements in the tested
    // PyTorch CUDA build combines lanes 0 and 2 before adding lane 1.
    float sq=__fadd_rn(__fadd_rn(__fmul_rn(x,x),__fmul_rn(z,z)),__fmul_rn(y,y));
    out[i]=fmaxf(0.f,__fsub_rn(1.f,__fmul_rn(sqrtf(sq),inv)));
}
extern "C" int kpweight15(const float3* q,const float3* p,const int64_t* idx,
                         const float3* k,int rows,int n,int width,float inv,float inf,
                         float* out,cudaStream_t stream){
    kpweight<<<(rows*width*15+255)/256,256,0,stream>>>(q,p,idx,k,rows,n,width,inv,inf,out);
    return cudaGetLastError();
}
