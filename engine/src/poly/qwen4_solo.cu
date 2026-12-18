// Narrow Qwen4 Q8_0 gated residual kernels. The model has 4 x 2048 channels,
// and the low-rank projection has exactly 256 entries (8 blocks of 32).
#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_solo.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {
// Q8_0 blocks have only two-byte alignment. Q8_1 starts with a half2.
struct Weight {
    half d;
    int8_t qs[32];
};

struct Input {
    half2 ds;
    int8_t qs[32];
};

static_assert(sizeof(Weight) == 34 && alignof(Weight) == 2 && sizeof(Input) == 36);

__device__ __forceinline__ int load_pair(const int8_t* src, int i) {
#if defined(__HIP_PLATFORM_AMD__)
    // Let clang select an unaligned dword load. Q8_0 blocks have a 34-byte stride.
    int word;
    __builtin_memcpy(&word, src + 4 * i, sizeof(word));
    return word;
#else
    const auto* p = reinterpret_cast<const uint16_t*>(src);
    return int(uint32_t(p[2 * i]) | (uint32_t(p[2 * i + 1]) << 16));
#endif
}

template <int W> __device__ __forceinline__ float reduce(float x) {
#pragma unroll
    for (int d = W / 2; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d, W);
    return x;
}

__device__ __forceinline__ void pack(Input* out, int lane, float value) {
    const float sum = reduce<32>(value);
    float m = fabsf(value);
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d, 32));
    const float scale = kernels::q8_1_finite(kernels::q81_div(m, 127.f));
    out->qs[lane] = kernels::q8_1_quant(value, scale, m);
    if (!lane) out->ds = kernels::q8_1_ds(scale, sum);
}

// A group owns a column. Preserve the 32-lane XOR tree of the ordinary kernel,
// computing its first stages within a thread when the group has fewer lanes.
template <int N, int G>
__global__ void __launch_bounds__(G * 32)
    solo_up(const Weight* __restrict__ up, const Input* lo, const float* xn, float* mixed, Input* out) {
    kernels::pdl_trigger();
    kernels::pdl_wait();
    static_assert(G == 16 || G == 8);
    static_assert(N <= G);
    constexpr int F = 32 / G;
    const int tid = threadIdx.x;
    const int lane = tid % G, col = tid / G;
    const int d = blockIdx.x * 32 + col;
    __shared__ float vals[N][32];
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float a[F][N];
#pragma unroll
        for (int j = 0; j < F; ++j) {
            const int p = lane + j * G;
            const int b = p / 4;
            const int i = 2 * (p % 4);
            const Weight& w = up[(c * 2048 + d) * 8 + b];
            const int v0 = load_pair(w.qs, i), v1 = load_pair(w.qs, i + 1);
            const float scale = __half2float(w.d);
#pragma unroll
            for (int t = 0; t < N; ++t) {
                const Input& x = lo[t * 8 + b];
                const int* words = reinterpret_cast<const int*>(x.qs);
                int q = STRATA_DP4A(v0, words[i], 0);
                q = STRATA_DP4A(v1, words[i + 1], q);
                a[j][t] = fmaf(scale * __low2float(x.ds), float(q), 0.f);
            }
        }
        float mine = 0.f;
#pragma unroll
        for (int t = 0; t < N; ++t) {
            float y = a[0][t];
            if constexpr (F == 2) y += a[1][t];
            if constexpr (F == 4) y = (y + a[2][t]) + (a[1][t] + a[3][t]);
            y = reduce<G>(y);
            if (lane == t) mine = y;
        }
        if (lane < N) sum = fmaf(xn[(lane * 4 + c) * 2048 + d], 1.f / (1.f + expf(-mine)), sum);
    }
    if (lane < N) vals[lane][col] = sum * 0.25f;
    __syncthreads();
    const int row = tid / 32;
    if (row < N) {
        const int x = tid % 32;
        const float y = vals[row][x];
        mixed[row * 2048 + blockIdx.x * 32 + x] = y;
        pack(out + row * 64 + blockIdx.x, x, y);
    }
}

// Each of the 256 threads holds eight residual entries until the RMS
// reduction is complete. Keep the original traversal and FMA order.
template <bool Write>
__global__ void __launch_bounds__(256) solo_norm(float* state, const float* block_out, const float* inject,
                                                 const float* __restrict__ norm, float* xn, Input* xq, float eps) {
    kernels::pdl_trigger();
    kernels::pdl_wait();
    const int tid = threadIdx.x, row = blockIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int off = row * 2048;
    __shared__ float part[8];
    float weight = 0;
    if constexpr (Write) weight = 2.f * (1.f / (1.f + expf(-inject[row] * .25f)));
    float a[8], sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = tid + 256 * k;
        float x = state[off + i];
        if constexpr (Write) {
            x = fmaf(block_out[(row / 4) * 2048 + i], weight, x);
            state[off + i] = x;
        }
        a[k] = x;
        sum = fmaf(x, x, sum);
    }
    sum = reduce<32>(sum);
    if (!lane) part[warp] = sum;
    __syncthreads();
    if (!warp) {
        float total = reduce<32>(lane < 8 ? part[lane] : 0.f);
        if (!lane) part[0] = total;
    }
    __syncthreads();
    const float inv = rsqrtf(part[0] / 2048.f + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = tid + 256 * k;
        const float u = a[k] * inv * __ldg(norm + (row % 4) * 2048 + i);
        xn[off + i] = u;
        pack(xq + row * 64 + k * 8 + warp, lane, u);
    }
}

// Sum the four partial products in warp order, then reduce the 32 lanes.
// The last four output rows contain the injection weights, without SiLU.
template <int N>
__global__ void __launch_bounds__(128)
    solo_down(const Weight* __restrict__ down, const Input* xq, float* lo, float* inject) {
    kernels::pdl_trigger();
    kernels::pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    __shared__ float part[3][N][32];
    float a[N] = {};
#pragma unroll 2
    for (int p = tid; p < 1024; p += 128) {
        const int b = p / 4, i = 2 * (p % 4);
        const Weight& w = down[r * 256 + b];
        const int v0 = load_pair(w.qs, i), v1 = load_pair(w.qs, i + 1);
        const float dw = __half2float(w.d);
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const Input& x = xq[t * 256 + b];
            const int* words = reinterpret_cast<const int*>(x.qs);
            int q = STRATA_DP4A(v0, words[i], 0);
            q = STRATA_DP4A(v1, words[i + 1], q);
            a[t] = fmaf(dw * __low2float(x.ds), float(q), a[t]);
        }
    }
    if (warp) {
#pragma unroll
        for (int t = 0; t < N; ++t) part[warp - 1][t][lane] = a[t];
    }
    __syncthreads();
    if (warp) return;
    float mine = 0.f;
#pragma unroll
    for (int t = 0; t < N; ++t) {
        float v = a[t] + part[0][t][lane] + part[1][t][lane] + part[2][t][lane];
        v = reduce<32>(v);
        if (lane == t) mine = v;
    }
    if (lane < N) {
        if (r >= 256)
            inject[lane * 4 + (r - 256)] = mine;
        else {
            const float v = mine * .25f;
            lo[lane * 256 + r] = v * (1.f / (1.f + expf(-v)));
        }
    }
}

__global__ void solo_quant(const float* lo, Input* out) {
    kernels::pdl_trigger();
    kernels::pdl_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    pack(out + i / 32, threadIdx.x % 32, lo[i]);
}

// The low-rank activation is a separate grid so all 256 outputs of
// each token are available for the eight independent Q8_1 blocks.
template <int N>
void project(const Weight* down, const Input* xq, float* lo, Input* lo_q, float* inject, const Weight* up,
             const float* xn, float* mixed, Input* out, cudaStream_t st) {
    constexpr int G = N <= 3 ? 16 : 8;
    kernels::launch_pdl(solo_down<N>, dim3(260), dim3(128), 0, st, down, xq, lo, inject);
    kernels::launch_pdl(solo_quant, dim3(N), dim3(256), 0, st, lo, lo_q);
    kernels::launch_pdl(solo_up<N, G>, dim3(64), dim3(G * 32), 0, st, up, lo_q, xn, mixed, out);
}

// Q6_K head. Pair 210-byte blocks so the load base is always word-aligned.
// A warp owns a row. Its four accumulators have exactly the ownership and
// reduction order of the four original warps (even when n_out is large).
template <int B> __device__ __forceinline__ uint32_t head_word(const uint32_t* row, int i) {
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t word;
    __builtin_memcpy(&word, reinterpret_cast<const uint8_t*>(row) + B * 210 + 4 * i, sizeof(word));
    return word;
#else
    const uint32_t* p = row + (B * 210) / 4;
    if constexpr (B & 1) return __funnelshift_r(p[i], p[i + 1], 16);
    return p[i];
#endif
}

template <int N, int B>
__device__ __forceinline__ void head_dot(const uint32_t* row, const Input* x, float (&dot)[N]) {
    const int lane = threadIdx.x % 32;
    const auto* bytes = reinterpret_cast<const uint8_t*>(row) + B * 210;
    const auto* scales = reinterpret_cast<const int8_t*>(bytes + 192);
    const int off = 4 * (lane / 16) + (lane % 16) / 8;
    const int sc = 8 * (lane / 16) + (lane % 16) / 4;
    const int s0 = scales[sc], s1 = scales[sc + 4];
    const uint32_t lo = head_word<B>(row, lane);
    const uint32_t hi = head_word<B>(row, 32 + 8 * (lane / 16) + lane % 8) >> (2 * ((lane % 16) / 8));
    // Each unsigned six-bit lane needs -32. Adding 96 cannot carry out of
    // a byte, and toggling its high bit yields the signed byte for DP4A.
    const int q0 = int((((lo & 0x0f0f0f0fu) | ((hi << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
    const int q1 = int(((((lo >> 4) & 0x0f0f0f0fu) | (hi & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
    const float d = __half2float(*reinterpret_cast<const half*>(bytes + 208));
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const Input* v = x + j * 64 + B * 8 + off;
        const int a = reinterpret_cast<const int*>(v[0].qs)[lane % 8];
        const int b = reinterpret_cast<const int*>(v[2].qs)[lane % 8];
        float t = __low2float(v[0].ds) * float(STRATA_DP4A(q0, a, 0) * s0);
        t = fmaf(__low2float(v[2].ds), float(STRATA_DP4A(q1, b, 0) * s1), t);
        dot[j] = fmaf(d, t, dot[j]);
    }
}

template <int N, int B> __device__ __forceinline__ void head_dot(const Weight* row, const Input* x, float (&dot)[N]) {
    const int lane = threadIdx.x % 32;
    const int b = B * 8 + lane / 4;
    const int i = 2 * (lane % 4);
    int q0, q1;
#if defined(__HIP_PLATFORM_AMD__)
    q0 = load_pair(row[b].qs, i);
    q1 = load_pair(row[b].qs, i + 1);
#else
    // Two adjacent Q8_0 blocks occupy 17 aligned words. In an even
    // block the signed bytes start halfway through the first word.
    {
        const auto* src = reinterpret_cast<const uint32_t*>(row) + (b * 34 + 2) / 4 + i;
        q0 = b & 1 ? int(src[0]) : int(__funnelshift_r(src[0], src[1], 16));
        q1 = b & 1 ? int(src[1]) : int(__funnelshift_r(src[1], src[2], 16));
    }
#endif
    const float d = __half2float(row[b].d);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const Input& v = x[j * 64 + b];
        const int* words = reinterpret_cast<const int*>(v.qs);
        int q = STRATA_DP4A(q0, words[i], 0);
        q = STRATA_DP4A(q1, words[i + 1], q);
        dot[j] = fmaf(d * __low2float(v.ds), float(q), dot[j]);
    }
}

template <int N, typename W>
__global__ void head_2048(const W* __restrict__ w, const Input* __restrict__ x, float* __restrict__ y, int rows) {
    constexpr int stride = sizeof(W) == sizeof(Weight) ? 64 : 8 * 210 / 4;
    const int r = blockIdx.x * 4 + threadIdx.x / 32;
    const W* row = w + r * stride;
    float part[4][N] = {};
    head_dot<N, 0>(row, x, part[0]);
    head_dot<N, 1>(row, x, part[1]);
    head_dot<N, 2>(row, x, part[2]);
    head_dot<N, 3>(row, x, part[3]);
    head_dot<N, 4>(row, x, part[0]);
    head_dot<N, 5>(row, x, part[1]);
    head_dot<N, 6>(row, x, part[2]);
    head_dot<N, 7>(row, x, part[3]);
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float total = reduce<32>(part[0][j] + part[1][j] + part[2][j] + part[3][j]);
        if (threadIdx.x % 32 == j) y[j * rows + r] = total;
    }
}

template <int N> void launch_head(int type, int rows, const void* w, const Input* x, float* y, cudaStream_t st) {
    if (type == 14)
        head_2048<N><<<rows / 4, 128, 0, st>>>(static_cast<const uint32_t*>(w), x, y, rows);
    else
        head_2048<N><<<rows / 4, 128, 0, st>>>(static_cast<const Weight*>(w), x, y, rows);
}
} // namespace

void q4_solo_head(int type, int n, int rows, const void* weights, const void* xq, float* logits, void* stream) {
    if ((type != 14 && type != 8) || n < 2 || n > 8 || rows < 4 || rows % 4 ||
        (reinterpret_cast<uintptr_t>(weights) & 3))
        throw std::invalid_argument("Qwen4 solo head geometry");
    using Fn = decltype(&launch_head<2>);
    static constexpr Fn launch[] = {launch_head<2>, launch_head<3>, launch_head<4>, launch_head<5>,
                                    launch_head<6>, launch_head<7>, launch_head<8>};
    launch[n - 2](type, rows, weights, static_cast<const Input*>(xq), logits, static_cast<cudaStream_t>(stream));
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("Qwen4 solo head: ") + cudaGetErrorString(e));
}

void q4_solo_gr(int rows, float* state, const float* block_out, const float* prev_inj, const float* norm,
                const void* down_weights, const void* up_weights, float* xn, void* xq, float* lo, void* lo_q,
                float* mixed, void* mixed_q, float* inject, float eps, void* stream) {
    using Fn = decltype(&project<1>);
    static constexpr Fn dispatch[] = {project<1>, project<2>, project<3>, project<4>,
                                      project<5>, project<6>, project<7>, project<8>};
    if (rows < 1 || rows > 8) throw std::invalid_argument("Qwen4 solo GR row count");
    auto st = static_cast<cudaStream_t>(stream);
    kernels::launch_pdl(block_out ? solo_norm<true> : solo_norm<false>, dim3(rows * 4), dim3(256), 0, st, state,
                        block_out, prev_inj, norm, xn, static_cast<Input*>(xq), eps);
    dispatch[rows - 1](static_cast<const Weight*>(down_weights), static_cast<const Input*>(xq), lo,
                       static_cast<Input*>(lo_q), inject, static_cast<const Weight*>(up_weights), xn, mixed,
                       static_cast<Input*>(mixed_q), st);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("Qwen4 solo GR: ") + cudaGetErrorString(e));
}
} // namespace strata::poly
