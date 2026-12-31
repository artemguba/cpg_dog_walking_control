// Simulate the CUDA branch with groups of eight CPU threads. This exercises
// the real shuffle, ballot, lane and tail-block logic, not GPU arithmetic.
#include <array>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

namespace host {
#define izh_run host_run
#include "../intels00/fast/izh_cuda.cu"
#undef izh_run
#undef FN
#undef KERNEL
}

namespace warp {
struct Index { unsigned x; };
thread_local Index blockIdx, threadIdx;
constexpr Index blockDim{32};
struct Group {
    std::barrier<> sync{8};
    int value[8]{};
} groups[4];

static unsigned ballot(unsigned mask, int value, int source) {
    const unsigned group = threadIdx.x / 8;
    assert(mask == (0xffu << (group * 8)));
    auto &g = groups[group];
    g.value[threadIdx.x % 8] = value;
    g.sync.arrive_and_wait();
    unsigned result = 0;
    if (source >= 0) result = g.value[source];
    else for (unsigned i = 0; i < 8; ++i)
        if (g.value[i]) result |= 1u << (group*8+i);
    g.sync.arrive_and_wait(); // finish reads before the next write
    return result;
}
int __shfl_sync(unsigned mask, int v, int source, int width) {
    assert(width == 8 && source >= 0 && source < 8);
    return static_cast<int>(ballot(mask, v, source));
}
unsigned __ballot_sync(unsigned mask, int v) { return ballot(mask, v, -1); }
int __any_sync(unsigned mask, int v) { return __ballot_sync(mask, v) != 0; }
double __longlong_as_double(long long v) { return std::bit_cast<double>(v); }
using std::isfinite;
#define __CUDACC__ 1
#define __global__
#define __device__
#define __forceinline__ inline
#include "../intels00/fast/izh_cuda.cu"
#undef __CUDACC__
#undef __global__
#undef __device__
#undef __forceinline__
#undef FN
#undef KERNEL
}

static void check(int n, int frames, int base) {
    const bool force_overflow = base == 2;
    std::vector<float> x(n*44, 0.f), w(64+8*base*base*base*base, 0.f);
    for (int k=0; k<n; ++k) {
        float *p = x.data() + k*44;
        for (int i=0; i<8; ++i) {
            p[i] = -65.f + (i%2) + k*.01f;
            p[i+8] = .2f*p[i];
            p[16+i/2] = force_overflow ? 1.e6f : 5.f + .01f*(i/2);
            p[20+i] = 1.5f;
            p[36+i] = 1.55f + .01f*i;
            w[8*i+(i^1)] = 1.f;
            w[8*i+(i+2)%8] = .1f;
        }
    }
    for (int k=0; k<base*base*base*base; ++k) {
        for (int i=0; i<8; ++i) {
            int digits = k;
            for (int j=0; j<8; ++j) {
                w[64+8*k+i] += (digits%base)*w[8*i+j];
                if (j&1) digits /= base;
            }
        }
    }
    // Tick = 0.2 ms. A frame ends between neural steps for 3 of 4 frames.
    double table[20]{};
    table[0] = base;
    for (int i=1; i<=4; ++i) {
        const double ms = .2*i;
        table[4*i] = ms/1000.;
        table[4*i+1] = ms;
        table[4*i+2] = std::exp(-float(ms)/40.f);
        table[4*i+3] = std::exp(-float(ms)/20.f);
    }
    std::vector<float> s[2];
    std::vector<double> e[2];
    std::vector<long long> c[2];
    for (int k=0; k<2; ++k) {
        s[k].resize(n*frames*32, -222.f-k);
        e[k].resize(n*frames*10, -222.-k);
        c[k].resize(n*frames*2, -222-k);
    }
    host::host_run(n, frames, 4, 8, 25, 1, x.data(), w.data(), table,
                   s[0].data(), e[0].data(), c[0].data());
    for (int b=0; b<(n+3)/4; ++b) {
        std::vector<std::jthread> threads;
        for (unsigned t=0; t<32; ++t) threads.emplace_back([&, t] {
            warp::threadIdx.x = t;
            warp::blockIdx.x = b;
            warp::izh_run(n, frames, 4, 8, 25, 1, x.data(), w.data(), table,
                          s[1].data(), e[1].data(), c[1].data());
        });
    }
    assert(s[0] == s[1] && c[0] == c[1]);
    bool partial = false;
    for (size_t i=0; i<e[0].size(); ++i) {
        const double a=e[0][i], b=e[1][i];
        assert(a == b || (std::isnan(a) && std::isnan(b)));
        if (i%10 == 8) {
            partial |= a > 0. && a < 15.;
            assert(bool(int(a) & 16) == (force_overflow && IZH_TORCH_LUT));
        }
    }
    if (!force_overflow) assert(partial);
}

int main() {
    check(7, 120, 8);  // all four subgroups, then a short final block
    check(1, 3, 2);    // just eight active lanes; intentionally exceed LUT
}
