// One warp per 1-NN query. Each lane searches one of the 27 adjacent
// two-metre cells. Candidate distances remain binary64, without contraction.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

__device__ inline void update(double alt, int index, double &best, int &id) {
    if (alt < best) {
        best = alt;
        id = index;
    } else if (alt == best && best < 4.0) {
        id = -2; // ambiguous, replay with cKDTree on CPU
    }
}

__global__ void search_cells(const double3 *queries, const double3 *points,
                             const int *start, const int *order, int count,
                             int3 origin, int3 shape, double *dist, int64_t *ids) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= count) return;
    int lane = threadIdx.x % 32;
    double3 q = queries[i];
    double best = 4.0;
    int id = -1;
    if (lane < 27 && fabs(q.x) < 1.e9 && fabs(q.y) < 1.e9 && fabs(q.z) < 1.e9) {
        int x = __double2int_rd(q.x * 0.5) - origin.x + lane / 9 - 1;
        int y = __double2int_rd(q.y * 0.5) - origin.y + lane / 3 % 3 - 1;
        int z = __double2int_rd(q.z * 0.5) - origin.z + lane % 3 - 1;
        if (unsigned(x) < shape.x && unsigned(y) < shape.y && unsigned(z) < shape.z) {
            int cell = (x * shape.y + y) * shape.z + z;
            int end = start[cell+1];
            for (int j = start[cell]; j < end; ++j) {
                double3 p = points[j];
                double dx = q.x - p.x, dy = q.y - p.y, dz = q.z - p.z;
                update((dx * dx + dy * dy) + dz * dz, j, best, id);
            }
        }
    }
    #pragma unroll
    for (int w = 16; w > 0; w /= 2) {
        double other = __shfl_down_sync(0xffffffff, best, w);
        int idx = __shfl_down_sync(0xffffffff, id, w);
        if (lane < w) update(other, idx, best, id);
    }
    if (lane == 0) {
        dist[i] = id == -1 ? CUDART_INF : sqrt(best);
        ids[i] = id < 0 ? id : order[id];
    }
}

extern "C" int outdoor_nn(const double3 *queries, const double3 *points,
                           const int *start, const int *order, int count,
                           int x, int y, int z, int a, int b, int c,
                           double *d, int64_t *j, cudaStream_t stream) {
    search_cells<<<(count + 3) / 4,128,0,stream>>>(queries,points,start,order,count,
        make_int3(x,y,z),make_int3(a,b,c),d,j);
    return cudaGetLastError();
}
