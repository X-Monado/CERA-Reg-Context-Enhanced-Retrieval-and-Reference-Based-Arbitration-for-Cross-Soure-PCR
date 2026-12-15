// Radius-capped neighbors for float32 point clouds. Compare squared distances
// in double, sort only the in-radius entries, and flag k-boundary ties for SciPy.
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <math_constants.h>
#include <cstdint>
using I64 = int64_t;

template<int NT, int ITEMS>
__global__ void radius_topk(const float3* query, const float3* points,
                            int n, int k, double radius2, float* distances,
                            I64* indices, int* retry) {
    constexpr int limit = NT * ITEMS;
    using Sort = cub::BlockRadixSort<double,NT,ITEMS,int>;
    __shared__ union Shared {
        typename Sort::TempStorage temp;
        struct { double d[limit]; int j[limit]; } hits;
    } sm;
    __shared__ int count;
    const int row = blockIdx.x, t = threadIdx.x;
    if (t == 0) count = 0;
    __syncthreads();
    const float3 q = query[row];
    for (int i=t; i<n; i+=NT) {
        float3 p = points[i];
        double x=double(p.x)-q.x, y=double(p.y)-q.y, z=double(p.z)-q.z;
        double d=(x*x+y*y)+z*z;
        if (d < radius2) {
            int pos=atomicAdd(&count,1);
            if (pos<limit) {sm.hits.d[pos]=d; sm.hits.j[pos]=i;}
        }
    }
    __syncthreads();
    if (count>limit) {
        if(t==0) retry[row]=1;
        return;
    }
    double keys[ITEMS]; int ids[ITEMS];
    #pragma unroll
    for (int i=0; i<ITEMS; ++i) {
        int l=t+i*NT;
        keys[i]=(l<count) ? sm.hits.d[l] : CUDART_INF;
        ids[i]=(l<count) ? sm.hits.j[l] : n;
    }
    __syncthreads();
    Sort(sm.temp).SortBlockedToStriped(keys,ids);
    __syncthreads();
    sm.hits.d[t]=keys[0];
    __syncthreads();
    if(t<k) {
        distances[row*k+t]=float(sqrt(keys[0]));
        indices[row*k+t]=ids[0];
        if (t+1<count && sqrt(keys[0])==sqrt(sm.hits.d[t+1]))
            atomicExch(retry+row,1);
    }
}

extern "C" int radius_topk_f32(const float3* query, const float3* points,
                              int m, int n, int k, double radius,
                              float* d, I64* j, int* retry, cudaStream_t stream) {
    if (m<=0 || n<=0 || k<1 || k>128) return cudaErrorInvalidValue;
    radius_topk<256,4><<<m,256,0,stream>>>(query,points,n,k,radius*radius,d,j,retry);
    return cudaGetLastError();
}
