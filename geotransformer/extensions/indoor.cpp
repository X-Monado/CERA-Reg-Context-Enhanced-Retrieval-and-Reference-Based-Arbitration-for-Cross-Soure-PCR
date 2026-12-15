// CPU hot loops for the indoor release. Compile without reassociation or FMA.
#include <algorithm>
#include <cstdint>
#include <vector>

extern "C" void csr_members(const int64_t* rr, const int64_t* ss, const int64_t* groups,
                           const int64_t* order, const float* weights, int rows, int width,
                           int64_t* indices, float* mass) {
    for (int j = 0; j < rows; ++j) {
        const int64_t* group = groups + j*width;
        const float* w = weights + j*width;
        if (!(w[0] > 0)) continue; // Seed receives the maximum weight.
        int used = 1;
        auto selected = indices + j*16;
        auto scores = mass + j*16;
        selected[0] = group[0];
        scores[0] = w[0];
        for (int k = 0; k < width && used < 16; ++k) {
            int pos = order[j*width+k];
            if (!(w[pos] > 0)) continue;
            int64_t id = group[pos];
            bool valid = true;
            for (int i = 0; i < used; ++i) {
                int64_t prev = selected[i];
                if (rr[prev] == rr[id] || ss[prev] == ss[id]) {valid = false; break;}
            }
            if (valid) {
                selected[used] = id;
                scores[used++] = w[pos];
            }
        }
    }
}

extern "C" void csr_cover(const float* p, int n, int first, int count, int64_t* ids) {
    std::vector<float> dist(n, 1e38f);
    int next = first;
    for (int k = 0; k < count; ++k) {
        ids[k] = next;
        const float* q = p + 3*next;
        dist[next] = -1;
        for (int i = 0; i < n; ++i) {
            float x = p[i*3]-q[0], y = p[i*3+1]-q[1], z = p[i*3+2]-q[2];
            dist[i] = std::min(dist[i], (x*x+y*y)+z*z);
        }
        next = std::max_element(dist.begin(), dist.end()) - dist.begin();
    }
}

// XYZ-only ASCII PLY body. Use integer division for short decimal literals;
// use the standard parser for exponents or higher precision.
#include <cstdlib>
#include <cmath>
static bool number(const char*& p, const char* end, double& v) {
    while (p < end && (*p == ' ' || *p == '\t')) ++p;
    if (p == end) return false;
    const char* start = p;
    const bool neg = *p == '-';
    p += neg;
    int digits = 0, decimals = 0;
    uint64_t a = 0;
    while (p < end && *p >= '0' && *p <= '9') { a = 10*a + (*p++-'0'); ++digits; }
    if (p < end && *p == '.') {
        ++p;
        while (p < end && *p >= '0' && *p <= '9') {
            a = 10*a + (*p++-'0'); ++digits; ++decimals;
        }
    }
    if (!digits || digits > 15 || (p < end && *p > ' ')) {
        char* stop = nullptr;
        v = std::strtod(start, &stop);
        if (stop <= start || stop > end) return false;
        p = stop;
    } else {
        static const double powers[] = {1,10,100,1000,1e4,1e5,1e6,1e7,1e8,1e9,1e10,1e11,1e12,1e13,1e14,1e15};
        v = (neg ? -double(a) : double(a)) / powers[decimals];
    }
    return p == end || *p <= ' ';
}

#include <cstring>
extern "C" int csr_xyz(const char* data, size_t bytes, int rows, double* out) {
    const char* end = data + bytes;
    for (int r = 0; r < rows; ++r) {
        const auto line = static_cast<const char*>(std::memchr(data, '\n', end-data));
        const char* limit = line ? line : end;
        for (int k = 0; k < 3; ++k) if (!number(data, limit, *out++)) return 0;
        data = line ? line+1 : end;
    }
    return 1;
}
