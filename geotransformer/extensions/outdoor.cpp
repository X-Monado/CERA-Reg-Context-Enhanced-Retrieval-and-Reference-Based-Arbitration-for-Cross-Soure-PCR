// Fuse gather, plane residuals, overlap masks and both support sums.
// With multiple poses NumPy reduces strided columns in point order.
// Disable contraction and reassociation to keep the original comparisons.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" void outdoor_support(const double *moved, const double *rotated,
        const double *distance, const int64_t *index, const double *target,
        const double *normals, const double *weight, const double *source_rel,
        const double *target_rel, const int64_t *split, int batch, int n,
        int groups, int workers, double pitch, double *out) {
    #pragma omp parallel for schedule(static) num_threads(workers) if(workers>1 && batch*n>20000)
    for (int i = 0; i < batch; ++i) {
        double mass[4] = {}, score[4] = {}, plane[4] = {};
        for (int j = 0; j < n; ++j) {
            const int q = i*n+j;
            if (distance[q] >= 1.6 && distance[j] >= 1.6) continue;
            const double w = weight[j];
            const int g = groups == 1 ? 0 : int(split[j]) + 1;
            mass[0] += w;
            if (g) mass[g] += w;
            if (distance[q] >= pitch || index[q] < 0) continue;
            const int k = int(index[q]);
            const double *y = moved + 3*q, *r = rotated + 3*q;
            const double *x = target + 3*k, *u = normals + 3*k;
            const double z = std::abs(((y[0]-x[0])*u[0] + (y[1]-x[1])*u[1]) + (y[2]-x[2])*u[2]);
            const double a = (r[0]*u[0] + r[1]*u[1]) + r[2]*u[2];
            const double rel = source_rel[j]*target_rel[k];
            const double normal = (1-rel) + rel*(a*a);
            const double d = distance[q]/pitch, h = z/(pitch*0.5);
            const double kernel = std::max(1-d*d,0.);
            const double projected = kernel*std::max(1-h*h,0.)*normal;
            score[0] += w*kernel;
            plane[0] += w*projected;
            if (g) {
                score[g] += w*kernel;
                plane[g] += w*projected;
            }
        }
        for (int g=0; g<groups; ++g) {
            double norm = std::max(mass[g],1.e-12);
            out[(i*groups+g)*2] = score[g] / norm;
            out[(i*groups+g)*2+1] = plane[g] / norm;
        }
    }
}
