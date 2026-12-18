// Wave32 transport for Qwen4 verification windows and ordinary batched steps.
#if defined(KVMEM_Q4_HIP_SOLO)
// The build force-includes Strata's CUDA shim. Keep its shuffle macros out
// of hipCUB's native bf16 overload declarations, then restore wave32 operations.
#pragma push_macro("__shfl_sync")
#pragma push_macro("__shfl_up_sync")
#pragma push_macro("__shfl_down_sync")
#pragma push_macro("__shfl_xor_sync")
#undef __shfl_sync
#undef __shfl_up_sync
#undef __shfl_down_sync
#undef __shfl_xor_sync
#include <hipcub/block/block_radix_sort.hpp>
#pragma pop_macro("__shfl_xor_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_sync")
namespace q4_primitives = hipcub;
#else
#include <cub/block/block_radix_sort.cuh>
namespace q4_primitives = cub;
#endif

#include "bell.cuh"
#include "qwen4_batch.hpp"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {
// Each warp lane checks one of eight picks per sequence. Preserve job order and rank within
// each sequence so cpu_experts accumulates the same products in the same order. Only rows
// needing a CPU expert are packed. The non-deferred doorbell has seq[3] free for their mask.
__global__ void send_rows(const void* const* slots, const int32_t* ids, const float* w, int ne, int layer,
                          const float* x, float* hx, int width, int rows, ExpertBell* bell, uint32_t* seq) {
    __shared__ unsigned active;
    const unsigned i = threadIdx.x;
    if (i < 32) {
        const unsigned stopped = __shfl_sync(0xffffffffu, i == 0 ? bell_peek(&bell->abort) : 0u, 0);
        unsigned mask = 0;
        int n_jobs = 0;
        for (int base = 0; !stopped && base < rows; base += 4) {
            const int k = base * 8 + int(i);
            const int e = k < rows * 8 ? ids[k] : -1;
            const bool outside = e >= 0 && e < ne && !slots[e];
            const unsigned jobs = __ballot_sync(0xffffffffu, outside);
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (jobs & (255u << (8 * r))) mask |= 1u << (base + r);
            if (outside) {
                const int j = n_jobs + __popc(jobs & ((1u << i) - 1));
                bell->e[j] = e;
                bell->row[j] = __popc(mask & ((1u << (k / 8)) - 1));
                bell->w[j] = w[k];
            }
            n_jobs += __popc(jobs);
        }
        if (i == 0) {
            active = mask;
            seq[3] = mask;
            if (mask) {
                bell->layer = layer;
                bell->n = n_jobs;
                bell->rows = __popc(mask);
            } else {
                seq[1] = 0;
            }
        }
    }
    __syncthreads();
    if (!active) return;
    int dst = 0;
    for (unsigned left = active; left; left &= left - 1) {
        const int row = __ffs(left) - 1;
        for (int j = i; j < width; j += blockDim.x) hx[dst * width + j] = x[row * width + j];
        ++dst;
    }
    __threadfence_system();
    __syncthreads();
    if (i == 0) {
        uint32_t s = ++seq[0];
        if (!s) s = ++seq[0];
        bell_poke(&bell->ring, s);
        __threadfence_system();
        seq[1] = s;
    }
}

__global__ void receive_rows(const ExpertBell* bell, const uint32_t* seq, const volatile float* hy, float* acc,
                             int width, int rows) {
    const uint32_t s = seq[1];
    if (!s) return;
    const unsigned active = seq[3];
    if (threadIdx.x == 0) bell_wait(bell, s);
    __syncthreads();
    __threadfence_system();
    int src = 0;
    for (int r = 0; r < rows; ++r) {
        const bool sent = active & (1u << r);
        for (int j = threadIdx.x; j < width; j += blockDim.x)
            acc[r * width + j] += sent ? hy[src * width + j] : 0.f;
        src += int(sent);
    }
}

__global__ void select_candidates(const float* logits, int vocab, Q4Candidates* out) {
    // Load in blocked ID order. A stable descending radix sort then breaks equal
    // scores by token ID, just like Sampler. Keep the unmodified float as the payload.
    constexpr int n = Q4Candidates::kKeys;
    using Sort = q4_primitives::BlockRadixSort<float, Q4Candidates::kThreads, n, int>;
    __shared__ typename Sort::TempStorage storage;
    const int part = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const int lo = vocab * part / Q4Candidates::kRanges, hi = vocab * (part + 1) / Q4Candidates::kRanges;
    const float* src = logits + row * vocab;
    float keys[n];
    int ids[n];
    bool bad = false;
#pragma unroll
    for (int j = 0; j < n; ++j) {
        const int id = lo + lane * n + j;
        const float v = id < hi ? src[id] : -CUDART_INF_F;
        if (id < hi && !isfinite(v)) bad = true;
        keys[j] = v == 0.f ? 0.f : v;
        ids[j] = id;
    }
    if (__syncthreads_or(bad)) {
        if (!lane) out[row].invalid[part] = 1;
        return;
    }
    if (!lane) out[row].invalid[part] = 0;
    Sort(storage).SortDescendingBlockedToStriped(keys, ids);
    if (lane < Q4Candidates::kKeep) {
        const int j = part * Q4Candidates::kKeep + lane;
        out[row].ids[j] = ids[0];
        out[row].values[j] = src[ids[0]];
    }
}
}  // namespace

void q4_collect_candidates(const float* logits, int vocab, int rows, Q4Candidates* dst, void* stream) {
    const dim3 grid(Q4Candidates::kRanges, rows);
    select_candidates<<<grid, Q4Candidates::kThreads, 0, static_cast<cudaStream_t>(stream)>>>(logits, vocab, dst);
    if (const auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string("Qwen4 candidate selection: ") + cudaGetErrorString(err));
}

void q4_send_rows(const void* const* slots, const int32_t* ids, const float* w, int ne, int layer,
                  const float* x, float* hx, int width, int rows, ExpertBell* bell, uint32_t* seq, void* st) {
    send_rows<<<1, 256, 0, static_cast<cudaStream_t>(st)>>>(slots, ids, w, ne, layer, x, hx, width, rows, bell, seq);
    if (const auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string("Qwen4 CPU input copy: ") + cudaGetErrorString(err));
}
void q4_receive_rows(const ExpertBell* bell, const uint32_t* seq, const float* hy, float* acc, int width, int rows, void* st) {
    receive_rows<<<1, 512, 0, static_cast<cudaStream_t>(st)>>>(bell, seq, hy, acc, width, rows);
    if (const auto err = cudaGetLastError(); err != cudaSuccess)
        throw std::runtime_error(std::string("Qwen4 CPU output copy: ") + cudaGetErrorString(err));
}
}  // namespace strata::poly
