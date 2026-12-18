// Fixed 4 x 2048 residual channels, rank 256, Q8_0 down + inject and up.
// The caller checks dimensions, output buffers and eligibility before dispatch.
#pragma once

namespace strata::poly {
void q4_solo_gr(int rows, float* state, const float* block_out, const float* prev_inj, const float* norm,
                const void* down_weights, const void* up_weights, float* xn, void* xq, float* lo, void* lo_q,
                float* mixed, void* mixed_q, float* inject, float eps, void* stream);

// Word-aligned Q6_K or Q8_0 output, 2048 inputs, 2..8 tokens and
// a vocabulary divisible by 4. Use exactly the native MMVQ reductions.
void q4_solo_head(int type, int n, int rows, const void* weights, const void* xq, float* logits, void* stream);
} // namespace strata::poly
