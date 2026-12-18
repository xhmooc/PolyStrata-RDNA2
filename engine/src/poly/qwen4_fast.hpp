// Qwen4 decode policy. No runtime headers, kernel types or device operations here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::poly {

// Capabilities are upper bounds. Neither an environment override nor a valid
// model shape can opt an unsupported device or a missing implementation in.
struct Q4Features {
    bool buffered_ple = false;
    bool prefetch_ple = false;
    bool defer_refill = false;
    bool topk = false;
    bool pack = false;
    bool gr = false;
    bool head = false;

    constexpr bool any() const { return buffered_ple || defer_refill || topk || pack || gr || head; }

    // Only at model load. A zero also works as a per-feature fallback
    // without changing the preset or the existing fast-batch switch.
    static bool enabled(const char* key) {
        const char* v = std::getenv(key);
        return !v || std::strcmp(v, "1") == 0;
    }

    void configure(bool solo, bool batch, bool dmtp, bool batch_compute = false) {
        const bool compute = solo || (batch && batch_compute);
        buffered_ple &= (solo || batch) && enabled("KVMEM_POLY_QWEN4_BUFFERED_PLE");
        prefetch_ple &= buffered_ple && solo && dmtp && enabled("KVMEM_POLY_QWEN4_PREFETCH_PLE");
        defer_refill &= solo && enabled("KVMEM_POLY_QWEN4_DEFER_REFILL");
        topk &= (solo || batch) && enabled("KVMEM_POLY_QWEN4_TOPK");
        pack &= (solo || batch) && enabled("KVMEM_POLY_QWEN4_PACK");
        head &= compute && enabled("KVMEM_POLY_QWEN4_HEAD") &&
                !std::getenv("STRATA_B6_MMVQ_ROWS") && !std::getenv("STRATA_TSUM");
        gr &= compute && enabled("KVMEM_POLY_QWEN4_GR") &&
              !std::getenv("STRATA_POLY_GR_FAST") && !std::getenv("STRATA_POLY_GR_FUSED");
    }
};

// Only use a complete match to the prefetched prefix. An abandoned or
// shortened draft must never supply rows from a different n-gram history.
inline size_t q4_ple_prefix(const uint32_t* saved, size_t count, const uint32_t* asked, size_t n) {
    const size_t match = count < n ? count : n;
    return match && std::memcmp(saved, asked, match * sizeof(uint32_t)) == 0 ? match : 0;
}

// Hide reads and transfers during decode without publishing a timing-
// dependent subset of experts. Growth is capped at four 64 MiB pieces.
// Reclamation, a change of execution path or a failed transfer drains early.
inline constexpr int64_t q4_refill_due(int64_t tick, size_t pieces) {
    return pieces ? tick + 4 * int64_t(pieces < 4 ? pieces : 4) : 0;
}

}  // namespace strata::poly
