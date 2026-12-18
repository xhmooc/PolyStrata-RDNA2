#pragma once
#include <chrono>

namespace strata::poly {

struct KvmemPromptTiming {
    using Clock = std::chrono::steady_clock;

    double compute_ms = 0.0;     // pure forward prefill (read_native + eval_native, excl. KVMem hooks)
    double restore_ms = 0.0;     // managed_sessions.resume / restore_prefix / start_request
    double paging_ms = 0.0;      // memory_->before (evict/archive/paging) + capture prep/commit
    double checkpoint_ms = 0.0;  // managed_sessions.checkpoint
    double recall_ms = 0.0;      // freeze_and_rewind + refresh_for_tool_turn + finish_query

    bool in_compute = false;
    Clock::time_point compute_started{};

    double live_compute_ms() const noexcept {
        if (!in_compute) return compute_ms;
        return compute_ms +
               std::chrono::duration<double, std::milli>(Clock::now() - compute_started).count();
    }

    double total_kvmem_ms() const noexcept {
        return restore_ms + paging_ms + checkpoint_ms + recall_ms;
    }
};

// Defined in engine.cpp so every target linking engine.cpp resolves it cleanly.
KvmemPromptTiming*& active_kvmem_prompt_timing() noexcept;

struct KvmemPromptTimingScope {
    KvmemPromptTiming* prev = nullptr;
    explicit KvmemPromptTimingScope(KvmemPromptTiming* ptr) noexcept
        : prev(active_kvmem_prompt_timing()) {
        active_kvmem_prompt_timing() = ptr;
    }
    ~KvmemPromptTimingScope() { active_kvmem_prompt_timing() = prev; }
    KvmemPromptTimingScope(const KvmemPromptTimingScope&) = delete;
    KvmemPromptTimingScope& operator=(const KvmemPromptTimingScope&) = delete;
};

struct KvmemTimingAccumulator {
    using Clock = std::chrono::steady_clock;
    double* target = nullptr;
    Clock::time_point started{};
    explicit KvmemTimingAccumulator(double* t) noexcept : target(t) {
        if (target) started = Clock::now();
    }
    ~KvmemTimingAccumulator() {
        if (target) {
            *target += std::chrono::duration<double, std::milli>(Clock::now() - started).count();
        }
    }
    KvmemTimingAccumulator(const KvmemTimingAccumulator&) = delete;
    KvmemTimingAccumulator& operator=(const KvmemTimingAccumulator&) = delete;
};

struct KvmemComputeTimingGuard {
    using Clock = std::chrono::steady_clock;
    KvmemPromptTiming* owner = nullptr;
    bool active = false;
    explicit KvmemComputeTimingGuard(KvmemPromptTiming* o) noexcept : owner(o) {
        if (owner && !owner->in_compute) {
            owner->in_compute = true;
            owner->compute_started = Clock::now();
            active = true;
        }
    }
    ~KvmemComputeTimingGuard() {
        if (active && owner) {
            owner->compute_ms +=
                std::chrono::duration<double, std::milli>(Clock::now() - owner->compute_started).count();
            owner->in_compute = false;
        }
    }
    KvmemComputeTimingGuard(const KvmemComputeTimingGuard&) = delete;
    KvmemComputeTimingGuard& operator=(const KvmemComputeTimingGuard&) = delete;
};

} // namespace strata::poly
