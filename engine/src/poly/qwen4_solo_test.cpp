// Compare every intermediate and the unused tail of each buffer against
// the reference Qwen4 kernels, both directly and in a CUDA or HIP graph.
#include "qwen4_kernels.hpp"
#include "qwen4_solo.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace strata::poly;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static void replay(cudaStream_t stream) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphLaunch(exec, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
}

template <class T> struct Buf {
    T* p = nullptr;
    size_t bytes;

    explicit Buf(size_t n) : bytes(n * sizeof(T)) { check(cudaMalloc(reinterpret_cast<void**>(&p), bytes)); }

    ~Buf() { cudaFree(p); }

    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;

    void put(const std::vector<T>& data) {
        if (data.size() * sizeof(T) != bytes) throw std::runtime_error("wrong device buffer size");
        check(cudaMemcpy(p, data.data(), bytes, cudaMemcpyHostToDevice));
    }

    std::vector<uint8_t> get() const {
        std::vector<uint8_t> result(bytes);
        check(cudaMemcpy(result.data(), p, bytes, cudaMemcpyDeviceToHost));
        return result;
    }
};

// Check the Q6_K and Q8_0 output projections independently of the GR
// outputs. Include zero, signed scales, all positive bytes and unused rows.
static void check_head(cudaStream_t stream) {
    constexpr int vocab = 4096, cols = 8;
    std::mt19937 rng(17003);
    Buf<uint8_t> x(64 * 36 * cols);
    Buf<float> dst(vocab * cols);
    int tests = 0;
#ifndef STRATA_USE_HIP
    strata::kernels::native_mmvq_set_b6_rows(2);
#endif
    for (int type : {14, 8}) {
        const int block = type == 14 ? 210 : 34;
        Buf<uint8_t> w(size_t(vocab) * (type == 14 ? 8 : 64) * block);
        std::vector<uint8_t> weights(w.bytes), activation(x.bytes);
        for (auto& b : weights) b = uint8_t(rng());
        for (size_t i = 0; i < weights.size(); i += block) {
            uint16_t scale = uint16_t((rng() & 1 ? 0x8000 : 0) + 0x0800 + rng() % 4096);
            std::memcpy(&weights[i + (type == 14 ? 208 : 0)], &scale, 2);
        }
        w.put(weights);
        for (int seed = 0; seed < 4; ++seed) {
            for (auto& b : activation) b = uint8_t(rng());
            for (size_t i = 0; i < x.bytes; i += 36) {
                uint16_t scale = seed == 1 ? 0 : uint16_t(0x1900 + rng() % 2048);
                if (seed == 2) std::memset(&activation[i + 4], 0x7f, 32);
                std::memcpy(&activation[i], &scale, 2);
            }
            x.put(activation);
            check(cudaDeviceSynchronize()); // This stream is non-blocking with respect to the host uploads.
            for (int n = 2; n <= cols; ++n) {
                check(cudaMemsetAsync(dst.p, 0x55, dst.bytes, stream));
                strata::kernels::native_mmvq(type, w.p, x.p, dst.p, 2048, vocab, n, stream);
                check(cudaStreamSynchronize(stream));
                const auto ref = dst.get();
                for (bool capture : {false, true}) {
                    check(cudaMemsetAsync(dst.p, 0x55, dst.bytes, stream));
                    if (capture) check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    q4_solo_head(type, n, vocab, w.p, x.p, dst.p, stream);
                    if (capture) replay(stream);
                    check(cudaStreamSynchronize(stream));
                    const auto actual = dst.get();
                    if (ref != actual) {
                        const auto diff = std::mismatch(ref.begin(), ref.end(), actual.begin());
                        std::fprintf(stderr, "head type=%d seed=%d rows=%d graph=%d byte=%zu\n", type, seed, n,
                                     int(capture), size_t(diff.first - ref.begin()));
                        throw std::runtime_error("Qwen4 head differs from native_mmvq");
                    }
                    ++tests;
                }
            }
        }
    }
    std::printf("Qwen4 solo head bitwise checks=%d\n", tests);
}

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s\n", prop.name);
#ifdef STRATA_USE_HIP
    if (prop.warpSize != 32) return 77;
#endif
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    constexpr int width = 2048, hc = 4, dim = width * hc, rank = 256, rows = 8;
    Buf<uint8_t> up(dim * (rank / 32) * 34), down((rank + hc) * (dim / 32) * 34);
    Buf<uint8_t> lo_q(rows * (rank / 32) * 36), xq(rows * (dim / 32) * 36), mixed_q(rows * (width / 32) * 36);
    Buf<float> state(rows * dim), prev(rows * hc), block(rows * width), norm(dim), xn(rows * dim), lo(rows * rank),
        inject(rows * hc), mixed(rows * width);
    std::mt19937 rng(2057);
    int tests = 0;
#ifdef STRATA_USE_HIP
    // HIP normally uses the counters in gr_down/uppers, unlike CUDA's GR_FAST.
    Buf<unsigned> counts(width / 32);
    unsigned* counters = counts.p;
    check(cudaMemsetAsync(counters, 0, counts.bytes, stream));
    q4_gr_fast_override(0);
#else
    unsigned* counters = nullptr;
    q4_gr_fast_override(1);
#endif
    for (int seed = 0; seed < 8; ++seed) {
        auto weights = [&](size_t bytes) {
            std::vector<uint8_t> data(bytes);
            for (size_t i = 0; i < bytes; i += 34) {
                uint16_t scale = static_cast<uint16_t>(0x0b00 + rng() % 2048);
                if (rng() & 1) scale |= 0x8000;
                if (seed == 1) scale = 0;
                if (seed == 2) scale = 0x1000;
                std::memcpy(data.data() + i, &scale, sizeof(scale));
                for (int j = 2; j < 34; ++j) data[i + j] = uint8_t(seed == 2 ? 127 : rng());
            }
            return data;
        };
        auto floats = [&](size_t count, float magnitude) {
            std::vector<float> data(count);
            for (float& x : data) x = float(int(rng() % 4096) - 2048) * magnitude / 2048.f;
            return data;
        };
        up.put(weights(up.bytes));
        down.put(weights(down.bytes));
        const auto initial = floats(rows * dim, seed == 1 ? 0.f : 3.f);
        block.put(floats(rows * width, seed == 1 ? 0.f : 2.f));
        prev.put(floats(rows * hc, 5.f));
        norm.put(floats(dim, 1.f));
        const float eps = (seed % 2) ? 1e-6f : 1e-5f;
        const auto reset = [&] {
            state.put(initial);
            check(cudaDeviceSynchronize()); // Non-blocking stream must see the host uploads.
            for (auto* b : {&xn, &mixed, &lo, &inject}) check(cudaMemsetAsync(b->p, 0x55, b->bytes, stream));
            for (auto* b : {&xq, &lo_q, &mixed_q}) check(cudaMemsetAsync(b->p, 0x55, b->bytes, stream));
        };
        const auto snapshot = [&] {
            check(cudaGetLastError());
            check(cudaStreamSynchronize(stream));
            return std::vector<std::vector<uint8_t>>{state.get(), xn.get(),     xq.get(),    lo.get(),
                                                     lo_q.get(),  inject.get(), mixed.get(), mixed_q.get()};
        };
        for (int n = 1; n <= rows; ++n)
            for (bool write : {false, true}) {
                reset();
                if (write)
                    q4_gr_write_norm_quant(state.p, block.p, prev.p, norm.p, xn.p, xq.p, width, hc, n, eps, stream);
                else
                    q4_gr_norm_quant(state.p, norm.p, xn.p, xq.p, width, hc, n, eps, stream);
                if (!q4_gr_down_silu_quant(8, down.p, xq.p, xn.p, lo.p, lo_q.p, inject.p, counters, dim, rank, hc,
                                           true, n, stream) ||
                    !q4_gr_up_gate_mean_quant(8, up.p, lo_q.p, lo.p, xn.p, mixed.p, mixed_q.p, counters, width, hc,
                                              rank, n, stream))
                    throw std::runtime_error("Q8_0 reference kernels were skipped");
                const auto reference = snapshot();
                for (bool capture : {false, true}) {
                    reset();
                    if (capture) check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    q4_solo_gr(n, state.p, write ? block.p : nullptr, write ? prev.p : nullptr, norm.p, down.p, up.p,
                               xn.p, xq.p, lo.p, lo_q.p, mixed.p, mixed_q.p, inject.p, eps, stream);
                    if (capture) replay(stream);
                    const auto actual = snapshot();
                    for (size_t i = 0; i < reference.size(); ++i)
                        if (actual[i] != reference[i]) {
                            const auto diff =
                                std::mismatch(reference[i].begin(), reference[i].end(), actual[i].begin());
                            std::fprintf(stderr, "seed=%d rows=%d write=%d graph=%d buffer=%zu byte=%zu\n", seed, n,
                                         int(write), int(capture), i, size_t(diff.first - reference[i].begin()));
                            return 1;
                        }
                    ++tests;
                }
            }
    }
    q4_gr_fast_override(-1);
    check_head(stream);
    check(cudaStreamDestroy(stream));
    std::printf("Qwen4 solo GR bitwise checks=%d\n", tests);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
