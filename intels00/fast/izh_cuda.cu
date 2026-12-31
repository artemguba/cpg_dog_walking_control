// Batched, open-loop Izh CPG rollout. NVRTC: --fmad=false --ftz=false
// --prec-div=true, no fast math. CPU: -ffp-contract=off -fno-fast-math.
// Use one-dimensional CUDA launches, blockDim.x divisible by 8, 8*n threads
// rounded up to whole blocks. Host arrays are contiguous with the same ABI.
// Inputs are the post-reset, latched states. Zero queue/conductance at t=0.
// The outputs are at END of each frame. Isaac must still apply the t=0 pose.
// events[..., 8] packs four independent A-cell validity flags as bits 0..3.
// With IZH_TORCH_LUT=1 append [base**4,8] float32 jumps to weights[8,8].
// The unused zero-duration row table[0] stores the base (2..20, zero -> 8).
// The caller MUST reject the entire plan if bit 4 of events[...,8] is set.
//
// This specialization assumes IzhConfig/CPGCfg defaults except for weights,
// actual current, initial values and radius targets, supplied explicitly.
#if defined(__CUDACC__)
#define FN static __device__ __forceinline__
#define KERNEL __global__
FN bool finite_value(float v) { return isfinite(v); }
FN bool finite_value(double v) { return isfinite(v); }
FN double no_spike() { return -__longlong_as_double(0x7ff0000000000000LL); }
FN double no_period() { return __longlong_as_double(0x7ff8000000000000LL); }
#else
#include <cmath>
#include <limits>
#define FN static inline
#define KERNEL
FN bool finite_value(float v) { return std::isfinite(v); }
FN bool finite_value(double v) { return std::isfinite(v); }
FN double no_spike() { return -std::numeric_limits<double>::infinity(); }
FN double no_period() { return std::numeric_limits<double>::quiet_NaN(); }
#endif

#ifndef IZH_TORCH_LUT
#define IZH_TORCH_LUT 0
#endif

namespace {
using Tick = long long;

// Each of eight neurons is paired with one independent radius coordinate.
// Radius indices are flattened [leg, axis]. Neural indices are [leg, A/B].
// Neither rhythm phase nor radius enters the neuronal dynamics.
struct Lane {
    float v, u, current, syn;
    float r, dr, ddr, mu;
    int pending;
    bool failed;
    double last, onset, period;
};

FN Lane initial(const float *row, int i) {
    return Lane{row[i], row[8+i], row[16+i/2], 0.f,
                row[20+i], row[28+i], 0.f, row[36+i],
                0, false, no_spike(), no_spike(), no_period()};
}

FN float voltage_rate(float v, float u, float current, float mid) {
    return .04f * (v*v) + 5.f*v + 140.f - u + current - mid*(v - (-80.f));
}

FN float recovery_rate(float v, float u) {
    return .005f * (.2f*v - u);
}

FN void integrate(Lane &p, const double *dt, double now) {
    // Precomputed by PyTorch for this duration on the same backend. The two
    // clock increments use float64. ODE arithmetic itself uses float32.
    const float seconds = static_cast<float>(dt[0]);
    const float h = static_cast<float>(dt[1]);
    p.ddr = 150.f * (37.5f * (p.mu - p.r) - p.dr);
    p.dr += p.ddr * seconds;
    p.r += p.dr * seconds;
    p.r = p.r < 1.f ? 1.f : (p.r > 2.f ? 2.f : p.r);

    const float mid = p.syn * static_cast<float>(dt[2]);
    const float k1 = voltage_rate(p.v, p.u, p.current, mid);
    const float l1 = recovery_rate(p.v, p.u);
    const float pv = p.v + h * k1;
    const float pu = p.u + h * l1;
    const float k2 = voltage_rate(pv, pu, p.current, mid);
    const float l2 = recovery_rate(pv, pu);
    p.v += (.5f * h) * (k1 + k2);
    p.u += (.5f * h) * (l1 + l2);
    p.syn *= static_cast<float>(dt[3]);

    if (p.v >= 30.f) {
        p.v = -50.f;
        p.u += 2.f;
        ++p.pending;
        if (now - p.last >= 40.) {
            p.period = finite_value(p.onset) ? now - p.onset : no_period();
            p.onset = now;
        }
        p.last = now;
    }
    // Same ordering as IzhNeuralCore: detect non-finite states after reset,
    // before applying the pending synaptic jumps at this endpoint.
    p.failed |= !(finite_value(p.v) && finite_value(p.u) && finite_value(p.syn));
}

FN bool sample(const Lane &p, int i, double now, bool failed, float *s, double *e) {
    s[i] = p.r;
    s[8+i] = p.dr;
    s[16+i] = p.ddr;
    if (i & 1) return true;  // A-cell phase only
    const int leg = i/2;
    e[leg] = p.onset;
    e[4+leg] = p.period;
    const double age = now - p.onset;
    const bool known = finite_value(p.period) && p.period > 0.;
    const bool valid = known && age <= 1.5 * p.period && p.current > 0.f && !failed;
    const double safe_period = known ? p.period : 1.;
    double fraction = age / safe_period;
    // Before any burst age is +inf. The original PyTorch code maps it to
    // 1.0 and clamps it just below 1.0 even though the readout is invalid.
    if (!(fraction >= 0.)) fraction = 0.;
    if (fraction > 1. - 1.e-6) fraction = 1. - 1.e-6;
    constexpr double tau = 6.283185307179586476925286766559;
    s[24+leg] = static_cast<float>(tau * fraction);
    s[28+leg] = valid && age < safe_period ? static_cast<float>((tau * 1000.) / safe_period) : 0.f;
    return valid;
}

// Work in gcd units to index the time/decay table without integer division in
// the inner loop. Retain all absolute boundaries across consecutive frames.
// The caller validates positive, exactly divisible tick counts and dimensions.
struct Clock {
    Tick h, g, frame, tick, next_h, next_g, steps, deliveries;
    double now;
};

FN const double *advance(Clock &c, const double *table, Tick end, bool &due) {
    Tick stop = c.next_h < c.next_g ? c.next_h : c.next_g;
    if (end < stop) stop = end;
    const double *dt = table + 4*(stop - c.tick);
    c.tick = stop;
    c.now += dt[1];  // Match sequential float64 additions at every boundary
    ++c.steps;
    if (stop == c.next_h) c.next_h += c.h;
    due = (stop == c.next_g);
    if (due) {
        c.next_g += c.g;
        ++c.deliveries;
    }
    return dt;
}

#if IZH_TORCH_LUT
// Each target has at most one incoming nonzero weight per A/B module.
// Row k in the lookup table is the actual PyTorch matrix product for the
// counts ([k % base, (k/base) % base, ...] duplicated over A/B). For a specific
// target, use the count of just its connected source in each module.
FN void encode(unsigned &index, bool &overflow, int count, int j, const float *row,
               unsigned place, unsigned base) {
    if (row[j] != 0.f) {
        overflow |= static_cast<unsigned>(count) >= base || ((j & 1) && row[j-1] != 0.f);
        index += static_cast<unsigned>(count) * place;
    }
}
#endif

#if defined(__CUDACC__)
FN void deliver(Lane &p, const float *weights, int lane, unsigned mask, bool &overflow, unsigned base) {
    // All eight source counts are sampled before any lane clears its queue.
    // Avoid shuffles/matmul when no spike is pending in this environment.
    if (__any_sync(mask, p.pending != 0)) {
        const float *row = weights + 8*lane;
#if IZH_TORCH_LUT
        unsigned index = 0, place = 1;
        overflow |= __any_sync(mask, static_cast<unsigned>(p.pending) >= base);
#else
        (void)overflow;
        (void)base;
#endif
        float jump = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int count = __shfl_sync(mask, p.pending, j, 8);
#if IZH_TORCH_LUT
            encode(index, overflow, count, j, row, place, base);
            if (j & 1) place *= base;
#endif
            jump += static_cast<float>(count) * row[j];
        }
#if IZH_TORCH_LUT
        // Never index beyond the LUT, even on a rejected trajectory.
        if (!overflow) jump = weights[64 + 8*index + lane];
#endif
        p.syn += jump;
        p.pending = 0;
    }
}
#else
FN void deliver(Lane *p, const float *weights, bool &overflow, unsigned base) {
    bool any = false;
    for (int i = 0; i < 8; ++i) {
        any |= p[i].pending != 0;
#if IZH_TORCH_LUT
        overflow |= static_cast<unsigned>(p[i].pending) >= base;
#endif
    }
    if (!any) return;
    for (int i = 0; i < 8; ++i) {
#if IZH_TORCH_LUT
        unsigned index = 0, place = 1;
        bool bad = false;
        for (int j = 0; j < 8; ++j) {
            encode(index, bad, p[j].pending, j, weights + 8*i, place, base);
            if (j & 1) place *= base;
        }
        overflow |= bad;
#else
        (void)overflow;
        (void)base;
#endif
        float jump = 0.f;
        for (int j = 0; j < 8; ++j)
            jump += static_cast<float>(p[j].pending) * weights[8*i+j];
#if IZH_TORCH_LUT
        if (!overflow) jump = weights[64 + 8*index + i];
#endif
        p[i].syn += jump;
    }
    for (int i = 0; i < 8; ++i) p[i].pending = 0;
}
#endif
} // namespace

extern "C" KERNEL void izh_run(
    int n, int frames, long long h, long long g, long long frame_ticks, long long unit,
    const float *init, const float *weights, const double *table,
    float *states, double *events, long long *counts) {
    const Tick dh = h / unit, dg = g / unit, df = frame_ticks / unit;
#if defined(__CUDACC__)
    const int env = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (env >= n) return;
    const int lane = threadIdx.x & 7;
    const unsigned mask = 0xffu << (threadIdx.x & 24u);
    {
        Lane p = initial(init + 44LL*env, lane);
#else
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
    #endif
    for (int env = 0; env < n; ++env) {
        Lane p[8];
        for (int i = 0; i < 8; ++i) p[i] = initial(init + 44LL*env, i);
#endif
        Clock c{dh, dg, df, 0, dh, dg, 0, 0, 0.};
        bool overflow = false;
        unsigned base = 8;
#if IZH_TORCH_LUT
        if (table[0] != 0.) {
            if (table[0] >= 2. && table[0] <= 20.) base = static_cast<unsigned>(table[0]);
            overflow = table[0] != static_cast<double>(base);
        }
#endif
        for (int f = 0; f < frames; ++f) {
            const Tick end = (f + 1LL)*c.frame;
            while (c.tick < end) {
                bool due;
                const double *dt = advance(c, table, end, due);
#if defined(__CUDACC__)
                integrate(p, dt, c.now);
                if (due) deliver(p, weights, lane, mask, overflow, base);
#else
                for (int i = 0; i < 8; ++i) integrate(p[i], dt, c.now);
                if (due) deliver(p, weights, overflow, base);
#endif
            }
            const Tick pos = static_cast<Tick>(f)*n + env;
            float *s = states + 32*pos;
            double *e = events + 10*pos;
#if defined(__CUDACC__)
            const bool failed = __any_sync(mask, p.failed);
            const bool ok = sample(p, lane, c.now, failed, s, e);
            // Warp ballot uses absolute lane offsets. Gather the even lanes
            // of this environment, then compact bits 0,2,4,6 to 0,1,2,3.
            unsigned valid = __ballot_sync(mask, ok) >> (threadIdx.x & 24u);
            valid &= 0x55u;
            valid = (valid | (valid >> 1)) & 0x33u;
            valid = (valid | (valid >> 2)) & 0x0fu;
#if IZH_TORCH_LUT
            if (__any_sync(mask, overflow)) valid |= 16u;
#endif
            if (lane != 0) continue;
#else
            bool failed = false;
            for (int i = 0; i < 8; ++i) failed |= p[i].failed;
            unsigned valid = 0;
            for (int i = 0; i < 8; ++i) {
                const bool ok = sample(p[i], i, c.now, failed, s, e);
                if (!(i & 1) && ok) valid |= 1u << (i/2);
            }
            if (overflow) valid |= 16u;
#endif
            e[8] = static_cast<double>(valid);
            e[9] = failed ? 1. : 0.;
            counts[2*pos] = c.steps;
            counts[2*pos+1] = c.deliveries;
        }
    }
}

// Advance the *live* controller for one aligned physics interval. Both ends
// must be delivery boundaries, so there is no pending queue across calls.
// The Go2 training profile uses 100 steps and delivery_stride=2. dt holds
// one [seconds, ms, mid_decay, syn_decay] row, trace_decay, and the LUT base.
extern "C" KERNEL void izh_step(
    int n, int steps, int delivery_stride, const float *weights, const double *dt,
    float *v, float *u, float *syn, float *trace, const float *current,
    float *r, float *dr, float *ddr, const float *mu, double *now_ms,
    double *last, double *onset, double *period, long long *spikes, long long *bursts) {
#if defined(__CUDACC__)
    const int env = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (env >= n) return;
    const int first = threadIdx.x & 7;
    const unsigned mask = 0xffu << (threadIdx.x & 24u);
    constexpr int width = 1;
    {
#else
    constexpr int first = 0, width = 8;
    #if defined(_OPENMP)
    #pragma omp parallel for schedule(static)
    #endif
    for (int env = 0; env < n; ++env) {
#endif
        double now = now_ms[env];
        Lane state[width];
        float tr[width];
        int spike_delta[width]{}, burst_delta[width]{};
        for (int i = 0; i < width; ++i) {
            const Tick k = 8LL*env + first + i, leg = k/2;
            // Only A cells own (and access) the four shared burst histories.
            state[i] = Lane{v[k], u[k], current[leg], syn[k], r[k], dr[k], ddr[k], mu[k],
                            0, false, last[k], (k & 1) ? no_spike() : onset[leg],
                            (k & 1) ? no_period() : period[leg]};
            tr[i] = trace[k];
        }
        constexpr unsigned base = 8;
        bool overflow = steps <= 0 || delivery_stride <= 0 || steps % delivery_stride != 0
                        || dt[5] != static_cast<double>(base);
        const int length = overflow ? 0 : steps;
        int remaining = delivery_stride;
        for (int t = 0; t < length; ++t) {
            now += dt[1];
            for (int i = 0; i < width; ++i) {
                Lane &p = state[i];
                const int queued = p.pending;
                integrate(p, dt, now);
                const int fired = p.pending - queued;
                spike_delta[i] += fired;
                burst_delta[i] += fired && p.onset == now;
                tr[i] = tr[i] * static_cast<float>(dt[4]) + static_cast<float>(fired);
            }
            if (--remaining == 0) {
#if defined(__CUDACC__)
                deliver(state[0], weights, first, mask, overflow, base);
#else
                deliver(state, weights, overflow, base);
#endif
                remaining = delivery_stride;
            }
        }
#if defined(__CUDACC__)
        overflow = __any_sync(mask, overflow);
        #if defined(__CUDA_ARCH__)
        // Every lane must have read its row's initial clock before lane 0 writes.
        __syncwarp(mask);
        #endif
#endif
        if (first == 0) now_ms[env] = now;
        for (int i = 0; i < width; ++i) {
            const Tick k = 8LL*env + first + i, leg = k/2;
            const Lane &p = state[i];
            v[k] = (overflow || p.failed) ? static_cast<float>(no_period()) : p.v;
            u[k] = p.u;
            syn[k] = p.syn;
            trace[k] = tr[i];
            r[k] = p.r;
            dr[k] = p.dr;
            ddr[k] = p.ddr;
            last[k] = p.last;
            spikes[k] += spike_delta[i];
            if (!(k & 1)) {
                onset[leg] = p.onset;
                period[leg] = p.period;
                bursts[leg] += burst_delta[i];
            }
        }
    }
}
