// Backend interface for Qwen4 decode. Both stream arguments and buffers
// are opaque to the host policy. Backends may supply just one operation.
#pragma once
#include <cstdint>
namespace strata::poly {
class Engine;
struct ExpertBell;
void q4_send_rows(const void* const*, const int32_t*, const float*, int, int, const float*, float*, int, int,
                  ExpertBell*, uint32_t*, void*);
void q4_receive_rows(const ExpertBell*, const uint32_t*, const float*, float*, int, int, void*);

// The global top 20 are a subset of the union of each contiguous range's top 20.
// Ranges and ties are both in increasing vocabulary ID order.
struct Q4Candidates {
    static constexpr int kRanges = 128, kKeep = 20, kSize = kRanges * kKeep;
    static constexpr int kThreads = 256, kKeys = 8, kMaxVocab = kRanges * kThreads * kKeys;
    float values[kSize];
    int32_t ids[kSize];
    int invalid[kRanges];
};
void q4_collect_candidates(const float* logits, int vocab, int rows, Q4Candidates* dst, void* stream);
const Q4Candidates* q4_step_for_sampling(Engine& engine, const int* seqs, const int32_t* tokens, int n,
                                         const int32_t* guesses = nullptr);
const Q4Candidates* q4_draft_for_sampling(Engine& engine, const int* seqs, const int32_t* tokens, int n,
                                          int32_t* guesses);
const Q4Candidates* q4_window_for_sampling(Engine& engine, const int32_t* tokens, int n);
}  // namespace strata::poly
