// Host-only unit test for Turing no-Tensor-Core GPU detection (GTX 16xx / MX450 / MX550).
#include "strata/kernels/cuda_tc.hpp"

#include <cstdio>

namespace {

int g_failed = 0;

void check(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", expr);
        ++g_failed;
    }
}

}  // namespace

int main() {
    using strata::kernels::is_turing_no_tensor_core_name;

    // TU116 / TU117 sm_75 GPUs without hardware Tensor Cores.
    check(is_turing_no_tensor_core_name("NVIDIA GeForce GTX 1660"), "GTX 1660");
    check(is_turing_no_tensor_core_name("NVIDIA GeForce GTX 1660 SUPER"), "GTX 1660 SUPER");
    check(is_turing_no_tensor_core_name("NVIDIA GeForce GTX 1660 Ti"), "GTX 1660 Ti");
    check(is_turing_no_tensor_core_name("NVIDIA GeForce GTX 1650"), "GTX 1650");
    check(is_turing_no_tensor_core_name("NVIDIA GeForce GTX 1650 SUPER"), "GTX 1650 SUPER");
    check(is_turing_no_tensor_core_name("NVIDIA GeForce GTX 1650 Ti with Max-Q Design"), "GTX 1650 Ti Max-Q");
    check(is_turing_no_tensor_core_name("NVIDIA GeForce MX450"), "MX450");
    check(is_turing_no_tensor_core_name("NVIDIA GeForce MX550"), "MX550");

    // GPUs WITH hardware Tensor Cores or non-sm_75 cards must NOT match.
    check(!is_turing_no_tensor_core_name("NVIDIA GeForce RTX 2060"), "RTX 2060");
    check(!is_turing_no_tensor_core_name("NVIDIA GeForce RTX 2080 Ti"), "RTX 2080 Ti");
    check(!is_turing_no_tensor_core_name("NVIDIA TITAN RTX"), "TITAN RTX");
    check(!is_turing_no_tensor_core_name("Tesla T4"), "Tesla T4");
    check(!is_turing_no_tensor_core_name("Tesla V100-PCIE-32GB"), "V100");
    check(!is_turing_no_tensor_core_name("Tesla P100-PCIE-16GB"), "P100");
    check(!is_turing_no_tensor_core_name("Tesla P40"), "P40");
    check(!is_turing_no_tensor_core_name("NVIDIA GeForce GTX 1080 Ti"), "GTX 1080 Ti");
    check(!is_turing_no_tensor_core_name("NVIDIA GeForce RTX 3080 Ti Laptop GPU"), "RTX 3080 Ti");
    check(!is_turing_no_tensor_core_name("NVIDIA GeForce RTX 5050 Laptop GPU"), "RTX 5050");
    check(!is_turing_no_tensor_core_name(""), "empty");
    check(!is_turing_no_tensor_core_name(nullptr), "nullptr");

    if (g_failed) return 1;
    std::puts("PASS: cuda_tc_test");
    return 0;
}
