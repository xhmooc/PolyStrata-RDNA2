// Link-time availability of the Qwen4 decode helpers. Keep capability checks
// local to their call sites. Other backends can implement the same functions
// independently, without importing CUDA or opting in to a memory policy.
#pragma once
#include "qwen4_fast.hpp"

#if defined(STRATA_KVMEM) && defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#define KVMEM_Q4_CUDA_PROFILE 1
#ifndef KVMEM_Q4_NO_BATCH_GRAPH
#define KVMEM_Q4_HAS_BATCH_GRAPH 1
#endif
#elif defined(STRATA_KVMEM) && defined(_WIN32) && defined(STRATA_USE_HIP) && defined(KVMEM_Q4_HIP_SOLO)
#define KVMEM_Q4_HIP_PROFILE 1
#endif

#if defined(KVMEM_Q4_CUDA_PROFILE) || defined(KVMEM_Q4_HIP_PROFILE)
#ifndef KVMEM_Q4_NO_TOPK
#define KVMEM_Q4_HAS_TOPK 1
#endif
#ifndef KVMEM_Q4_NO_PACK
#define KVMEM_Q4_HAS_PACK 1
#endif
#ifndef KVMEM_Q4_NO_HEAD
#define KVMEM_Q4_HAS_HEAD 1
#endif
#ifndef KVMEM_Q4_NO_GR
#define KVMEM_Q4_HAS_GR 1
#endif
#endif

namespace strata::poly {

#ifdef KVMEM_Q4_HIP_PROFILE
// Only the discrete RDNA 3/4 wave32 targets packaged by this build.
// The gfx1151 APU shares a bundle with gfx11, but has a different memory model.
inline bool q4_hip_supported(const char* arch, int wave, size_t bytes, bool dmtp, int window) {
    if (!arch || wave != 32 || window < 2 || window > 8) return false;
    const size_t n = std::strcspn(arch, ":");
    if (n != 7 || (std::strncmp(arch, "gfx1100", n) && std::strncmp(arch, "gfx1101", n) &&
                   std::strncmp(arch, "gfx1102", n) && std::strncmp(arch, "gfx1200", n) &&
                   std::strncmp(arch, "gfx1201", n))) return false;
    return dmtp ? bytes >= (size_t(15) << 30) : (window == 4 && bytes >= (size_t(7) << 30));
}
#endif

#ifdef KVMEM_Q4_CUDA_PROFILE
inline bool q4_cuda_desktop(const char* name, size_t bytes) {
    return std::strstr(name, "RTX 5060 Ti") && bytes >= (size_t(15) << 30);
}

inline bool q4_cuda_supported(const char* name, size_t bytes, bool dmtp, int window) {
    const bool desktop = q4_cuda_desktop(name, bytes);
    const bool laptop = std::strstr(name, "RTX 5050 Laptop") && bytes >= (size_t(7) << 30);
    return (desktop && dmtp) || (laptop && !dmtp && window == 4);
}
#endif

constexpr Q4Features q4_capabilities() {
    Q4Features f{};
#if defined(STRATA_KVMEM) && defined(_WIN32)
    // Host-only policies. In particular, having a kernel implementation
    // never grants permission to borrow or grow the expert cache.
    f.buffered_ple = true;
    f.prefetch_ple = true;
#endif
#ifdef KVMEM_Q4_CUDA_PROFILE
    f.defer_refill = true;
#endif
#ifdef KVMEM_Q4_HAS_TOPK
    f.topk = true;
#endif
#ifdef KVMEM_Q4_HAS_PACK
    f.pack = true;
#endif
#ifdef KVMEM_Q4_HAS_HEAD
    f.head = true;
#endif
#ifdef KVMEM_Q4_HAS_GR
    f.gr = true;
#endif
    return f;
}

}  // namespace strata::poly
