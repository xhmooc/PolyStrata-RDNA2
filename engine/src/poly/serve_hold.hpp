// src/poly/serve_hold.hpp - GEN / BGEN hold=N:ID thinking-budget stop control for strata-poly.
#pragma once

#include "strata/core/serve_stop_bound.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>

namespace strata::poly {

// Parses GEN/BGEN hold=<budget>:<end_id> strictly: budget > 0 (int64) and 0 <= end_id <= INT32_MAX,
// with ASCII digits on both sides of ':' and no trailing characters.
inline bool parse_hold(const char* v, int64_t& hold_budget, int32_t& hold_end) {
    if (!v || *v < '0' || *v > '9') return false;
    errno = 0;
    char* colon = nullptr;
    const long long budget = std::strtoll(v, &colon, 10);
    if (errno || colon == v || *colon != ':' || budget <= 0) return false;
    const char* id_str = colon + 1;
    if (*id_str < '0' || *id_str > '9') return false;
    errno = 0;
    char* end = nullptr;
    const long long id = std::strtoll(id_str, &end, 10);
    if (errno || end == id_str || *end != '\0' || id < 0 || id > INT32_MAX) return false;
    hold_budget = int64_t(budget);
    hold_end = int32_t(id);
    return true;
}

// Per-request hold state for solo decode (and BGEN admission where pass_max_new == 1 while total_max_new == admit_max).
struct SoloHold {
    bool active = false;
    int64_t budget = 0;
    int32_t end_id = -1;
    int64_t pass_max_new = 0;
    int64_t total_max_new = 0;

    static SoloHold make(int64_t hold_budget, int32_t hold_end, int64_t max_new, int64_t total_max = -1) {
        SoloHold h;
        h.active = hold_budget > 0 && hold_end >= 0;
        h.budget = hold_budget;
        h.end_id = hold_end;
        h.pass_max_new = max_new;
        h.total_max_new = total_max > 0 ? total_max : max_new;
        return h;
    }

    // Evaluates the stop reason after emitting token `t` as token #`produced` (1-based).
    // Clears `active` first when `t == end_id` so natural closure on or before `budget` never stops as "hold".
    // Priority: EOS ("stop") > STOP ("cancel") > total_max_new ("length") > hold ("hold") > pass_max_new ("length").
    // Returns nullptr when generation should continue.
    const char* on_emit(int32_t t, int64_t produced, bool is_eos, bool cancelled) {
        if (active && t == end_id) active = false;
        if (is_eos) return "stop";
        if (cancelled) return "cancel";
        if (produced >= total_max_new) return "length";
        if (active && produced >= budget) return "hold";
        if (produced >= pass_max_new) return "length";
        return nullptr;
    }

    // Effective upper bound for the current speculative / lookup window (including w[0]).
    // w[0] has already been emitted (`produced` includes it); at most `rem` more tokens remain before the cap.
    // When rem <= 1, returns 1 so the caller takes the single-token eval() path without wasting drafts.
    // When not holding, leaves `most` untouched.
    int window_limit(int most, int64_t produced) const {
        if (!active) return most;
        const int64_t cap = std::min(pass_max_new, budget);
        const int64_t rem = cap - produced;
        if (rem <= 1) return 1;
        return int(std::min<int64_t>(most, rem));
    }

    // Whether the current window of `window_t` rows may fuse the next round's draft block.
    bool allow_fuse_draft(int64_t produced, int window_t) const {
        if (produced + window_t >= pass_max_new) return false;
        if (active && produced + window_t >= budget) return false;
        return true;
    }
};

// Batch slot finish decision with optional SlotHold.
// Mirrors solo priority: EOS ("stop") > BSTOP ("cancel") > max_new/context ("length") > hold ("hold").
inline const char* slot_finish_reason(bool is_eos, bool stopped, long long produced, long long max_new,
                                      long long held_size, int max_context, const strata::core::SlotHold& hold) {
    if (is_eos) return "stop";
    if (stopped) return "cancel";
    if (produced >= max_new || held_size + 2 > max_context) return "length";
    if (strata::core::slot_hold_reached(hold, produced, max_new)) return "hold";
    return nullptr;
}

}  // namespace strata::poly
