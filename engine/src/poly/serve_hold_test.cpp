// src/poly/serve_hold_test.cpp - Unit tests for strata-poly GEN/BGEN hold=N:ID protocol and MTP/batch stop control.
#undef NDEBUG
#include "serve_hold.hpp"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using strata::core::SlotHold;
using strata::core::slot_cap;
using strata::core::slot_hold_emitted;
using strata::core::slot_hold_from;
using strata::poly::SoloHold;
using strata::poly::parse_hold;
using strata::poly::slot_finish_reason;

namespace {

constexpr int32_t kEos = 2;
constexpr int32_t kThinkEnd = 248069;

enum class DraftMode {
    AllHit,
    PartialOne,
    PartialTwo,
    AllMiss,
    Alternating,
};

struct SimOutcome {
    std::vector<int32_t> emitted;
    std::vector<int32_t> committed;
    std::string finish;
    int max_window_used = 0;
    bool drafted_when_rem_one = false;
    bool fused_at_or_past_cap = false;
};

// Mirrors main.cpp Session::generate() solo decode loop verbatim (with configurable MTP draft hit patterns).
SimOutcome run_solo_sim(const std::vector<int32_t>& prompt, const std::vector<int32_t>& stream,
                        int64_t max_new, int64_t hold_budget, int32_t hold_end,
                        int most, DraftMode mode, int64_t cancel_at = -1, int64_t total_max = -1) {
    SimOutcome out;
    out.committed = prompt;
    int64_t produced = 0;
    SoloHold hold = SoloHold::make(hold_budget, hold_end, max_new, total_max);
    out.finish = "length";

    auto show = [&](int32_t tok) -> bool {
        out.emitted.push_back(tok);
        ++produced;
        const bool cancelled = cancel_at > 0 && produced >= cancel_at;
        if (const char* fin = hold.on_emit(tok, produced, tok == kEos, cancelled)) {
            out.finish = fin;
            return false;
        }
        return true;
    };

    if (max_new <= 0) return out;

    size_t cursor = 0;  // index into `stream` of next token to pick
    int32_t t = stream[cursor++];
    int round_idx = 0;
    while (show(t)) {
        const int round_most = hold.window_limit(most, produced);
        if (hold.active) {
            const int64_t rem = std::min(max_new, hold_budget) - produced;
            if (rem <= 1 && round_most != 1) out.drafted_when_rem_one = true;
            assert(round_most <= std::max<int64_t>(1, rem));
        }
        const int use_t = round_most;
        out.max_window_used = std::max(out.max_window_used, use_t);
        ++round_idx;

        if (use_t == 1) {
            out.committed.push_back(t);
            t = stream[cursor++];
            continue;
        }

        // Build draft window w[0..use_t-1]
        std::vector<int32_t> w(static_cast<size_t>(use_t));
        w[0] = t;
        for (int i = 1; i < use_t; ++i) {
            const int32_t truth = stream[cursor + size_t(i - 1)];
            bool hit = false;
            switch (mode) {
                case DraftMode::AllHit: hit = true; break;
                case DraftMode::PartialOne: hit = (i == 1); break;
                case DraftMode::PartialTwo: hit = (i <= 2); break;
                case DraftMode::AllMiss: hit = false; break;
                case DraftMode::Alternating: hit = ((round_idx % 2 == 1) ? true : (i == 1)); break;
            }
            w[size_t(i)] = hit ? truth : (truth + 77777);
        }

        const bool fused = hold.allow_fuse_draft(produced, use_t);
        if (fused) {
            if (produced + use_t >= max_new || (hold.active && produced + use_t >= hold_budget))
                out.fused_at_or_past_cap = true;
        }

        int right = 0;
        bool more = true;
        t = stream[cursor++];
        while (right < use_t - 1 && t == w[size_t(right + 1)] && (more = show(t))) {
            ++right;
            t = stream[cursor++];
        }
        for (int i = 0; i < right + 1; ++i) out.committed.push_back(w[size_t(i)]);
        if (!more) break;
    }
    return out;
}

// Single-token reference implementation for exact equivalence checking.
SimOutcome run_reference(const std::vector<int32_t>& prompt, const std::vector<int32_t>& stream,
                         int64_t max_new, int64_t hold_budget, int32_t hold_end,
                         int64_t cancel_at = -1, int64_t total_max = -1) {
    return run_solo_sim(prompt, stream, max_new, hold_budget, hold_end, 1, DraftMode::AllMiss, cancel_at, total_max);
}

void test_parse_hold() {
    int64_t budget = 123;
    int32_t end_id = 456;

    assert(parse_hold("1:0", budget, end_id) && budget == 1 && end_id == 0);
    assert(parse_hold("6144:248069", budget, end_id) && budget == 6144 && end_id == 248069);
    assert(parse_hold("16:151668", budget, end_id) && budget == 16 && end_id == 151668);
    assert(parse_hold("5:2147483647", budget, end_id) && budget == 5 && end_id == INT32_MAX);
    assert(parse_hold("9223372036854775807:10", budget, end_id) && budget == LLONG_MAX && end_id == 10);

    const char* bad[] = {
        nullptr, "", "0:10", "-1:10", "+5:10", "5:-1", "5:+1", "5:", ":10", "5",
        "5:10:1", "5:10x", "5x:10", " 5:10", "5: 10", "abc:10", "5:abc",
        "999999999999999999999999:10", "5:2147483648", "5:999999999999999999999999",
    };
    budget = 77;
    end_id = 88;
    for (const char* s : bad) {
        assert(!parse_hold(s, budget, end_id));
        assert(budget == 77 && end_id == 88);
    }
}

void test_solo_exact_hold_and_mtp() {
    const std::vector<int32_t> prompt = {10, 11, 12, 13, 14, 15, 16, 17};
    std::vector<int32_t> stream(64);
    for (size_t i = 0; i < stream.size(); ++i) stream[i] = int32_t(1000 + i);
    stream[40] = kEos;

    const DraftMode modes[] = {
        DraftMode::AllHit, DraftMode::PartialOne, DraftMode::PartialTwo, DraftMode::AllMiss, DraftMode::Alternating
    };

    // Exact hold stop across K = 1, 2, 3, 4, 16 for serial (window=1) and MTP (window=4).
    for (int64_t K : {int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(16)}) {
        const auto ref = run_reference(prompt, stream, 32, K, kThinkEnd);
        assert(ref.finish == "hold");
        assert(int64_t(ref.emitted.size()) == K);
        assert(int64_t(ref.committed.size()) == int64_t(prompt.size()) + K - 1);
        for (int i = 0; i < K - 1; ++i)
            assert(ref.committed[prompt.size() + size_t(i)] == ref.emitted[size_t(i)]);

        for (int most : {1, 4}) {
            for (DraftMode mode : modes) {
                const auto got = run_solo_sim(prompt, stream, 32, K, kThinkEnd, most, mode);
                assert(got.finish == "hold");
                assert(got.emitted == ref.emitted);
                assert(got.committed == ref.committed);
                assert(!got.drafted_when_rem_one);
                assert(!got.fused_at_or_past_cap);
            }
        }
    }

    // Natural closure: hold_end appears BEFORE K or AT EXACT K -> hold clears and continues until EOS.
    for (int64_t K : {int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(16)}) {
        std::vector<int64_t> positions = {K - 1};  // exact K-th token (0-based index K-1)
        if (K >= 2) positions.push_back(0);
        if (K >= 4) positions.push_back(K / 2);
        for (int64_t pos : positions) {
            auto s = stream;
            s[size_t(pos)] = kThinkEnd;
            const auto ref = run_reference(prompt, s, 60, K, kThinkEnd);
            assert(ref.finish == "stop");
            assert(ref.emitted.size() == 41);  // up to kEos at index 40 inclusive
            assert(ref.committed.size() == prompt.size() + 40);
            for (int most : {1, 4}) {
                for (DraftMode mode : modes) {
                    const auto got = run_solo_sim(prompt, s, 60, K, kThinkEnd, most, mode);
                    assert(got.finish == "stop");
                    assert(got.emitted == ref.emitted);
                    assert(got.committed == ref.committed);
                    assert(!got.fused_at_or_past_cap);
                }
            }
        }
    }

    // Natural closure continuing until max_new ("length").
    {
        auto s = stream;
        s[3] = kThinkEnd;   // exact 4th token
        s[40] = 5000;       // remove EOS
        const auto got = run_solo_sim(prompt, s, 20, 4, kThinkEnd, 4, DraftMode::AllHit);
        assert(got.finish == "length");
        assert(got.emitted.size() == 20);
        assert(got.committed.size() == prompt.size() + 19);
    }

    // Priority: hold_budget >= max_new -> "length" wins over "hold".
    for (int64_t max_new : {int64_t(1), int64_t(4), int64_t(8)}) {
        for (int64_t hold_b : {max_new, max_new + 5}) {
            for (int most : {1, 4}) {
                for (DraftMode mode : modes) {
                    const auto got = run_solo_sim(prompt, stream, max_new, hold_b, kThinkEnd, most, mode);
                    assert(got.finish == "length");
                    assert(int64_t(got.emitted.size()) == max_new);
                    assert(int64_t(got.committed.size()) == int64_t(prompt.size()) + max_new - 1);
                }
            }
        }
    }

    // Priority: EOS before hold and EOS at exact hold -> "stop" wins over "hold".
    for (int64_t eos_idx : {int64_t(0), int64_t(2), int64_t(3)}) {
        auto s = stream;
        s[size_t(eos_idx)] = kEos;
        for (int most : {1, 4}) {
            for (DraftMode mode : modes) {
                const auto got = run_solo_sim(prompt, s, 32, 4, kThinkEnd, most, mode);
                assert(got.finish == "stop");
                assert(int64_t(got.emitted.size()) == eos_idx + 1);
                assert(int64_t(got.committed.size()) == int64_t(prompt.size()) + eos_idx);
            }
        }
    }

    // Priority: STOP (cancel) before hold and at exact hold -> "cancel" wins over "hold".
    for (int64_t cancel_at : {int64_t(1), int64_t(2), int64_t(4)}) {
        for (int most : {1, 4}) {
            for (DraftMode mode : modes) {
                const auto got = run_solo_sim(prompt, stream, 32, 4, kThinkEnd, most, mode, cancel_at);
                assert(got.finish == "cancel");
                assert(int64_t(got.emitted.size()) == cancel_at);
                assert(int64_t(got.committed.size()) == int64_t(prompt.size()) + cancel_at - 1);
            }
        }
    }
}

void test_batch_hold_and_bgen() {
    // BGEN admission (pass_max_new=1, total_max_new=admit_max):
    {
        // hold=1 with admit_max=64 and first != hold_end -> "hold" (BADM slot 0)
        SoloHold h = SoloHold::make(1, kThinkEnd, 1, 64);
        const char* fin = h.on_emit(100, 1, false, false);
        assert(fin && std::strcmp(fin, "hold") == 0);
    }
    {
        // hold=1 with admit_max=1 -> "length" wins over "hold"
        SoloHold h = SoloHold::make(1, kThinkEnd, 1, 1);
        const char* fin = h.on_emit(100, 1, false, false);
        assert(fin && std::strcmp(fin, "length") == 0);
    }
    {
        // hold=1 with admit_max=64 and first == hold_end -> hold clears, returns "length" so slot continues with hold.on=false
        SoloHold h = SoloHold::make(1, kThinkEnd, 1, 64);
        const char* fin = h.on_emit(kThinkEnd, 1, false, false);
        assert(!h.active);
        assert(fin && std::strcmp(fin, "length") == 0);
        assert(!slot_hold_from(1, kThinkEnd, false).on);
    }
    {
        // hold=16 with admit_max=64 and first != hold_end -> returns "length" (pass_max_new=1), slot starts with hold.on=true
        SoloHold h = SoloHold::make(16, kThinkEnd, 1, 64);
        const char* fin = h.on_emit(100, 1, false, false);
        assert(h.active);
        assert(fin && std::strcmp(fin, "length") == 0);
        const SlotHold sh = slot_hold_from(16, kThinkEnd, true);
        assert(sh.on && sh.n == 16 && sh.id == kThinkEnd);
    }

    // Batch slot step simulation (1-row step, 2-row --batch-mtp, and 4-row dspark_step).
    std::vector<int32_t> stream(48);
    for (size_t i = 0; i < stream.size(); ++i) stream[i] = int32_t(2000 + i);
    stream[30] = kEos;

    for (int64_t K : {int64_t(1), int64_t(2), int64_t(3), int64_t(4), int64_t(16)}) {
        for (int max_rows : {1, 2, 4}) {
            for (int64_t id_pos : {int64_t(-1), int64_t(0), K - 1}) {
                auto s = stream;
                if (id_pos >= 0) s[size_t(id_pos)] = kThinkEnd;
                const auto ref = run_reference({1, 2, 3}, s, 40, K, kThinkEnd);

                // Admission (token 1)
                std::vector<int32_t> emitted = {s[0]};
                std::vector<int32_t> held = {1, 2, 3};
                SoloHold adm = SoloHold::make(K, kThinkEnd, 1, 40);
                const char* adm_fin = adm.on_emit(s[0], 1, s[0] == kEos, false);
                assert(adm_fin != nullptr);
                std::string fin = adm_fin;
                bool active = (fin == "length" && 40 > 1);
                SlotHold sh = slot_hold_from(K, kThinkEnd, s[0] != kThinkEnd);
                long long produced = 1;
                int32_t next = s[0];
                size_t cursor = 1;

                while (active) {
                    const long long cap = slot_cap(40, sh);
                    const int rows = int(std::min<long long>({max_rows, std::max<long long>(1, cap - produced)}));
                    std::vector<int32_t> win(static_cast<size_t>(rows));
                    win[0] = next;
                    for (int r = 1; r < rows; ++r) win[size_t(r)] = s[cursor + size_t(r - 1)];

                    int committed = 1;
                    next = s[cursor++];
                    SlotHold sim_hold = sh;
                    while (committed < rows && next == win[size_t(committed)]) {
                        slot_hold_emitted(sim_hold, next);
                        if (slot_finish_reason(next == kEos, false, produced + committed, 40,
                                               (long long) held.size() + committed, 4096, sim_hold))
                            break;
                        next = s[cursor++];
                        ++committed;
                    }
                    for (int i = 0; i < committed; ++i) {
                        held.push_back(win[size_t(i)]);
                        if (i != 0) {
                            ++produced;
                            slot_hold_emitted(sh, win[size_t(i)]);
                            emitted.push_back(win[size_t(i)]);
                            const char* f = slot_finish_reason(win[size_t(i)] == kEos, false, produced, 40,
                                                               (long long) held.size(), 4096, sh);
                            assert(f == nullptr);
                        }
                    }
                    ++produced;
                    slot_hold_emitted(sh, next);
                    emitted.push_back(next);
                    if (const char* f = slot_finish_reason(next == kEos, false, produced, 40,
                                                           (long long) held.size(), 4096, sh)) {
                        fin = f;
                        active = false;
                    }
                }

                assert(fin == ref.finish);
                assert(emitted == ref.emitted);
                assert(held == ref.committed);
            }
        }
    }
}

}  // namespace

int main() {
    test_parse_hold();
    test_solo_exact_hold_and_mtp();
    test_batch_hold_and_bgen();
    std::cout << "poly_serve_hold_test PASS\n";
    return 0;
}
