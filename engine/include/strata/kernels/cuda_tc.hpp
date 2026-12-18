// include/strata/kernels/cuda_tc.hpp - CUDA hardware Tensor Core detection and pre-sm_70 build macros.
//
// Turing TU116/TU117 cards (GTX 16xx, MX450, MX550) report compute capability 7.5 (sm_75) for binary
// compatibility with RTX 20xx, but physically lack Tensor Core units. Executing WMMA / MMA PTX on them
// falls back to slow emulation rather than native FP16 / DP4A CUDA-core execution.
//
// STRATA_CUDA_GRID_CONSTANT omits `__grid_constant__` only under STRATA_EXPERIMENTAL_SM60 (the CUDA 12
// multi-arch build that includes Pascal sm_60 / sm_61, where nvcc rejects `__grid_constant__` below
// compute_70). Standard sm_75+ / CUDA 13 RTX 50 builds keep `__grid_constant__` unchanged.
#pragma once

#include <atomic>
#include <cstring>

#if defined(STRATA_EXPERIMENTAL_SM60)
#define STRATA_CUDA_GRID_CONSTANT
#else
#define STRATA_CUDA_GRID_CONSTANT __grid_constant__
#endif

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(GGML_USE_HIP) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include <cuda_runtime.h>
#endif

namespace strata::kernels {

/// True when `device_name` identifies an sm_75 Turing GPU without physical Tensor Cores
/// (TU116/TU117 GeForce GTX 16-series and MX450/MX550). Deliberately does not match Tesla T4.
inline bool is_turing_no_tensor_core_name(const char* device_name) noexcept {
    if (device_name == nullptr || device_name[0] == '\0') return false;
    return std::strstr(device_name, "GTX 16") != nullptr ||
           std::strstr(device_name, "MX450") != nullptr ||
           std::strstr(device_name, "MX550") != nullptr;
}

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(GGML_USE_HIP) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
/// True when CUDA device `dev` has physical Tensor Cores (Volta sm_70, Turing RTX/T4 sm_75, Ampere+ sm_80+).
/// False on Pascal (sm_60 / sm_61) and Turing cards without Tensor Cores (GTX 16xx, MX450, MX550).
/// Cached once per device; Ampere/Ada/Hopper/Blackwell return true without calling cudaGetDeviceProperties.
inline bool cuda_device_has_tensor_cores(int dev) noexcept {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> cached[64];   // 0 unknown, 1 no, 2 yes
    const int v = cached[dev].load(std::memory_order_acquire);
    if (v != 0) return v == 2;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    bool has_tc = false;
    if (major >= 8) {
        has_tc = true;
    } else if (major == 7) {
        if (minor < 5) {
            has_tc = true;   // Volta sm_70
        } else {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                has_tc = !is_turing_no_tensor_core_name(prop.name);
            } else {
                (void) cudaGetLastError();
                has_tc = true;
            }
        }
    }
    cached[dev].store(has_tc ? 2 : 1, std::memory_order_release);
    return has_tc;
}

inline bool cuda_current_device_has_tensor_cores() noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return cuda_device_has_tensor_cores(dev);
}
#endif

}  // namespace strata::kernels
