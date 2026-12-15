#include <math_constants.h>
// The same double-precision metric as scipy cKDTree on float32 inputs.
// Each thread owns one query. Skip tree traversal and the full Q x N allocation.
#include <cuda_runtime.h>
__global__ void nearest(const float3* queries, const float3* points,
                        int count, int n, double* distances, int* ids) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float3 q = queries[i];
    double best = CUDART_INF;
    int id = -1;
    #pragma unroll 8
    for (int j = 0; j < n; ++j) {
        float3 p = points[j];
        double x = double(p.x) - q.x, y = double(p.y) - q.y, z = double(p.z) - q.z;
        double d = (x*x + y*y) + z*z;
        id = (d < best) ? j : ((d == best) ? -1 : id);
        best = fmin(d, best);
    }
    // Resolve exact ties on the host using the original tree ordering.
    ids[i] = id;
    distances[i] = sqrt(best);
}

extern "C" int csr_nearest(const float3* q, const float3* p, int m, int n,
                           double* dist, int* ids, cudaStream_t stream) {
    nearest<<<(m+127)/128,128,0,stream>>>(q,p,m,n,dist,ids);
    return cudaGetLastError();
}

// The released descriptor is 512 floats. Four groups of eight lanes follow
// NumPy's 128-element pairwise summation, preserving thresholds in the trees.
__global__ void dot512(const float* a, const float* b, int n, float* out, int m) {
    int pair = (blockDim.x * blockIdx.x + threadIdx.x) >> 5;
    if (pair >= m*n) return;
    int lane = threadIdx.x & 31;
    int offset = (lane / 8) * 128 + lane % 8;
    a += (pair / n) * 512 + offset;
    b += (pair % n) * 512 + offset;
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 128; j += 8) sum += a[j] * b[j];
    #pragma unroll
    for (int k = 1; k < 32; k *= 2) sum += __shfl_xor_sync(0xffffffff, sum, k);
    if (!lane) out[pair] = sum;
}
extern "C" int csr_dots(const float* a, const float* b, int m, int n, float* out, cudaStream_t stream) {
    dot512<<<(m*n+7)/8,256,0,stream>>>(a,b,n,out,m);
    return cudaGetLastError();
}

// Numeric HistGradientBoosting trees. A thread follows one sample through all
// trees in training order. Thresholds, leaves and the accumulator are doubles.
__global__ void forest(const float* x, int rows, int cols, const double* nodes,
                       int trees, int stride, double bias, double* out) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    double score = bias;
    for (int t = 0; t < trees; ++t) {
        const double* tree = nodes + 4*t*stride;
        const double* p = tree;
        while (p[0] >= 0) {
            double v = x[row*cols + int(p[0])];
            p = tree + 4*int(v <= p[1] ? p[2] : p[3]);
        }
        score += p[1];
    }
    out[row] = score;
}
extern "C" int csr_forest(const float* x, int rows, int cols, const double* nodes,
                           int trees, int stride, double bias, double* out, cudaStream_t stream) {
    forest<<<(rows+127)/128,128,0,stream>>>(x,rows,cols,nodes,trees,stride,bias,out);
    return cudaGetLastError();
}

// One warp for each candidate. 64 global FPS samples and 128 regional
// samples share nearest-neighbor evidence. The 64-item reductions follow
// the same eight accumulators and pairwise merges as NumPy.
template<class T>
__device__ T pair_sum(const T* x) {
    T sums[8] = {};
    for (int i=0; i<64; ++i) sums[i%8] += x[i];
    return ((sums[0]+sums[1])+(sums[2]+sums[3]))+
           ((sums[4]+sums[5])+(sums[6]+sums[7]));
}
__device__ double quant(double* sorted, int q) {
    double a=sorted[q-1], b=sorted[q];
    double frac=1.0-q/64.;
    return frac >= .5 ? b-(b-a)*(1.-frac) : a+(b-a)*frac;
}
__global__ void aggregate(const double* dist,const int* ids,const float* dots,
                          const int* mapping,int n,int keys,double* out){
    int lane=threadIdx.x%32, w=threadIdx.x/32, row=blockIdx.x*4+w;
    if(row>=n) return;
    __shared__ double sd[4][128], sc[4][64], ss[4][128], weighted[4][64];
    __shared__ float cosine[4][128];
    double *d=sd[w], *c=sc[w], *s=ss[w], *wt=weighted[w];
    float* sim=cosine[w];
    double *dst=out+row*42;
    for(int i=lane;i<128;i+=32){
        int col=mapping[i], k=row*128+col;
        d[i]=dist[k];
        sim[i]=dots[col*keys+ids[k]];
        double z=d[i]/.1;
        s[i]=exp(-.5*(z*z));
        if(i<64){ c[i]=sim[i]; wt[i]=s[i]*sim[i]; }
    }
    __syncwarp();
    if(lane<8){
        double p=0, t=0, close=0, tight=0;
        int count=0;
        for(int i=0;i<128;++i) if(mapping[128+i]==lane){
            ++count; p+=s[i]; t+=s[i]*sim[i]; close+=d[i]<.1; tight+=d[i]<.025;
        }
        int k=10+lane*4;
        count=max(count,1);
        dst[k]=close/count; dst[k+1]=p/count; dst[k+2]=t/count; dst[k+3]=tight/count;
    }
    if(lane>=8 && lane<12){
        double sum=0, r=.025*(1<<(lane-8));
        for(int i=0;i<64;++i) sum+=d[i]<r;
        dst[lane-8]=sum/64.;
    }
    if(lane==12) dst[7]=pair_sum(sim)/64.f;
    if(lane==13) dst[9]=pair_sum(wt)/64.;
    __syncwarp();
    for(int span=2;span<=64;span*=2){
        for(int gap=span/2;gap;gap/=2){
            int a=lane*2-(lane&(gap-1)), b=a+gap;
            if((d[a]>d[b]) != bool(a&span)){double t=d[a];d[a]=d[b];d[b]=t;}
            if((c[a]>c[b]) != bool(a&span)){double t=c[a];c[a]=c[b];c[b]=t;}
            __syncwarp();
        }
    }
    if(lane<3) dst[4+lane]=fmin(1.,quant(d,16*(lane+1)));
    // NumPy interpolates using a float32 difference for the cosine quartile.
    if(lane==3) dst[8]=c[16]-double(float(c[16])-float(c[15]))*.25;
}
extern "C" int csr_aggregate(const double* dist,const int* ids,const float* dots,
                             const int* mapping,int n,int keys,double* out,cudaStream_t stream) {
    aggregate<<<(n+3)/4,128,0,stream>>>(dist,ids,dots,mapping,n,keys,out);
    return cudaGetLastError();
}
