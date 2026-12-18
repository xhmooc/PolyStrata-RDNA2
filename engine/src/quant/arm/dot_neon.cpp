// src/quant/arm/dot_neon.cpp - the NEON tier's dot-kernel table and Strata's optimised kernels for Q8_0, Q4_K, Q5_K and IQ4_XS.
//
// Compiled with -march=armv8.2-a+dotprod+fp16+i8mm (no SVE), GCC or Apple Clang (cmake/backends/quant.cmake).  The namespace neon holds the
// reference kernels dot_<N> (arm_dots.inc, with arm_helpers.inc and arm_tables.inc: included here, not part of this file) which are the bit oracles
// of the four optimised kernels below.  The optimised kernels give the oracle's bits exactly: the integer sums are exact, and the float steps are
// the oracle's, found by probing it (tests/clean_p2/neon_probe_*.cpp, neon_model_*.cpp):
//
//   Q8_0 x Q8_0   blocks are taken in pairs, the even block into accumulator A0 and the odd block into A1, each a float32x4 over the four int32
//                 lanes of the block (lane l: elements 4l..4l+3 and 16+4l..16+4l+3): A_k[l] = fma(d, float(I_l), A_k[l]) with d = dw * da;
//                 result = (A0[0]+A0[1])+(A0[2]+A0[3]) + the same for A1; a last odd block is one scalar step s = fma(d, float(whole block sum), s).
//   Q4_K x Q8_K   one scalar chain over the blocks: s = fma(-dmin_b, float(summin), s); then s = fma(d_b, float(sumi), s), with d_b = yd * dx,
//                 dmin_b = yd * dxmin, sumi = sum sc_j I_j and summin = sum m_j (bsums[2j] + bsums[2j+1]) in exact int32.
//   Q5_K x Q8_K   per block q = fma(d_b, float(sumi), -(dmin_b * float(summin))), then s = s + q along one chain.
//   IQ4_XS x Q8_K one scalar chain: s = fma(d_b, float(sumi), s), sumi = sum (ls_ib - 32) * sum kvalues[nibble] qa.
//
// Layouts (FORMAT-SPEC): Q8_0 34 bytes (d half, qs[32]); Q8_K 292 bytes (d float, qs[256], bsums[16] int16 at 260); Q4_K 144 (d, dmin, scales[12], qs[128]);
// Q5_K 176 (d, dmin, scales[12], qh[32], qs[128]); IQ4_XS 136 (d, scales_h u16, scales_l[4], qs[128]).
#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"

namespace strata::quant {
namespace neon {

#include "arm_helpers.inc"
#include "arm_tables.inc"
#include "arm_dots.inc"

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)

namespace {

inline uint16_t dn_u16(const uint8_t* p) {
    uint16_t t;
    std::memcpy(&t, p, sizeof t);
    return t;
}
inline float dn_h2f(const uint8_t* p) {
    __fp16 t;
    std::memcpy(&t, p, sizeof t);
    return (float) t;
}
inline float dn_f32(const uint8_t* p) {
    float f;
    std::memcpy(&f, p, sizeof f);
    return f;
}
// (x0 + x1) + (x2 + x3)
inline float dn_hsum(float32x4_t x) {
    const float32x2_t p = vpadd_f32(vget_low_f32(x), vget_high_f32(x));
    return vget_lane_f32(p, 0) + vget_lane_f32(p, 1);
}
// exact int32 dot of 32 signed bytes: one int32x4 whose lane l sums the products of bytes 4l..4l+3 of both halves
inline int32x4_t dn_dot32(const int8_t* w, const int8_t* a) {
    const int8x16x2_t wv = vld1q_s8_x2(w), av = vld1q_s8_x2(a);
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), wv.val[0], av.val[0]), wv.val[1], av.val[1]);
}
// the same for two 16-byte halves already loaded
inline int32x4_t dn_dot32v(int8x16_t w0, int8x16_t w1, const int8_t* a) {
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(a)), w1, vld1q_s8(a + 16));
}

const int8_t dn_kvalues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// the eight 6-bit scales and minimums of a Q4_K / Q5_K block (scales[12] at s; 12 bytes are read):
//   scl = int32 sc[0..3], sch = int32 sc[4..7], mn = int16 m[0..7].  The bit shuffling is done on 32-bit integers (scalar pipes), the widening
//   is three table lookups.
const uint8_t dn_idx_scl[16] = {0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3, 255, 255, 255};
const uint8_t dn_idx_sch[16] = {8, 255, 255, 255, 9, 255, 255, 255, 10, 255, 255, 255, 11, 255, 255, 255};
const uint8_t dn_idx_mn[16] = {4, 255, 5, 255, 6, 255, 7, 255, 12, 255, 13, 255, 14, 255, 15, 255};

inline void dn_scales_k(const uint8_t* s, int32x4_t& scl, int32x4_t& sch, int16x8_t& mn) {
    uint32_t u0, u1, u2;
    std::memcpy(&u0, s, 4);
    std::memcpy(&u1, s + 4, 4);
    std::memcpy(&u2, s + 8, 4);
    const uint32_t k6 = 0x3f3f3f3fu, k4 = 0x0f0f0f0fu, k2 = 0x03030303u;
    const uint32_t sc_lo = u0 & k6, mn_lo = u1 & k6;
    const uint32_t sc_hi = (u2 & k4) | (((u0 >> 6) & k2) << 4);
    const uint32_t mn_hi = ((u2 >> 4) & k4) | (((u1 >> 6) & k2) << 4);
    // bytes [sc0..3 | m0..3 | sc4..7 | m4..7]
    const uint8x16_t v = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64((uint64_t) sc_lo | ((uint64_t) mn_lo << 32)), vcreate_u64((uint64_t) sc_hi | ((uint64_t) mn_hi << 32))));
    scl = vreinterpretq_s32_u8(vqtbl1q_u8(v, vld1q_u8(dn_idx_scl)));
    sch = vreinterpretq_s32_u8(vqtbl1q_u8(v, vld1q_u8(dn_idx_sch)));
    mn = vreinterpretq_s16_u8(vqtbl1q_u8(v, vld1q_u8(dn_idx_mn)));
}

// sum_j m_j * (bsums[2j] + bsums[2j+1]), exact, as four int32 partial sums
inline int32x4_t dn_summin(int16x8_t mn, const uint8_t* ybsums) {
    const int16x8_t lo = vreinterpretq_s16_u8(vld1q_u8(ybsums));
    const int16x8_t hi = vreinterpretq_s16_u8(vld1q_u8(ybsums + 16));
    const int16x8_t pair = vpaddq_s16(lo, hi);   // 8 sums of two bsums (|value| <= 4064)
    return vmlal_s16(vmull_s16(vget_low_s16(pair), vget_low_s16(mn)), vget_high_s16(pair), vget_high_s16(mn));
}
// (sum of a, sum of b) of two int32x4 as a float pair
inline float32x2_t dn_sums2f(int32x4_t a, int32x4_t b) {
    const int32x4_t r = vpaddq_s32(a, b);
    return vcvt_f32_s32(vpadd_s32(vget_low_s32(r), vget_high_s32(r)));
}

}  // namespace

// one pair of blocks (even block at index ib, odd block at ib + 1): the four half scales are loaded as lanes of one vector and converted together,
// d = (dw0 * da0, dw1 * da1), then each block's four int32 lane sums are fused into its accumulator
#define DN_Q80_PAIR(IB)                                                                                  \
    {                                                                                                    \
        const uint8_t* w0 = w + 34 * (IB);                                                               \
        const uint8_t* a0 = a + 34 * (IB);                                                               \
        const uint8_t* w1 = w0 + 34;                                                                     \
        const uint8_t* a1 = a0 + 34;                                                                     \
        uint16x4_t hs = vld1_lane_u16((const uint16_t*) w0, vdup_n_u16(0), 0);                           \
        hs = vld1_lane_u16((const uint16_t*) w1, hs, 1);                                                 \
        hs = vld1_lane_u16((const uint16_t*) a0, hs, 2);                                                 \
        hs = vld1_lane_u16((const uint16_t*) a1, hs, 3);                                                 \
        const float32x4_t f = vcvt_f32_f16(vreinterpret_f16_u16(hs));                                    \
        const float32x2_t d = vmul_f32(vget_low_f32(f), vget_high_f32(f));                               \
        const int32x4_t p0 = dn_dot32((const int8_t*) (w0 + 2), (const int8_t*) (a0 + 2));               \
        const int32x4_t p1 = dn_dot32((const int8_t*) (w1 + 2), (const int8_t*) (a1 + 2));               \
        acc0 = vfmaq_lane_f32(acc0, vcvtq_f32_s32(p0), d, 0);                                            \
        acc1 = vfmaq_lane_f32(acc1, vcvtq_f32_s32(p1), d, 1);                                            \
    }

void dot_q8_0_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* w = (const uint8_t*) vx;
    const uint8_t* a = (const uint8_t*) vy;
    const int nb = n / 32;
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    int ib = 0;
    for (; ib + 7 < nb; ib += 8) {   // four pairs per turn (the accumulators still see the blocks in order)
        DN_Q80_PAIR(ib)
        DN_Q80_PAIR(ib + 2)
        DN_Q80_PAIR(ib + 4)
        DN_Q80_PAIR(ib + 6)
    }
    for (; ib + 3 < nb; ib += 4) {
        DN_Q80_PAIR(ib)
        DN_Q80_PAIR(ib + 2)
    }
    for (; ib + 1 < nb; ib += 2) DN_Q80_PAIR(ib)
    float sum = dn_hsum(acc0) + dn_hsum(acc1);
    for (; ib < nb; ++ib) {
        const uint8_t* w0 = w + 34 * ib;
        const uint8_t* a0 = a + 34 * ib;
        const int32_t i = vaddvq_s32(dn_dot32((const int8_t*) (w0 + 2), (const int8_t*) (a0 + 2)));
        sum = std::fmaf(dn_h2f(w0) * dn_h2f(a0), (float) i, sum);
    }
    *s = sum;
}

// weights of one 64-element group g of a Q4_K block: low nibbles are sub-block 2g, high nibbles 2g+1
#define DN_Q4K_GROUP(G, SCV, LA, LB)                                                                                                    \
    {                                                                                                                                   \
        const uint8x16_t b0 = vld1q_u8(qs + 32 * (G)), b1 = vld1q_u8(qs + 32 * (G) + 16);                                              \
        const int8_t* qg = qa + 64 * (G);                                                                                               \
        const int32x4_t d_lo = dn_dot32v(vreinterpretq_s8_u8(vandq_u8(b0, m4)), vreinterpretq_s8_u8(vandq_u8(b1, m4)), qg);            \
        const int32x4_t d_hi = dn_dot32v(vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), qg + 32);     \
        isum = vmlaq_laneq_s32(isum, d_lo, SCV, LA);                                                                                    \
        isum = vmlaq_laneq_s32(isum, d_hi, SCV, LB);                                                                                    \
    }

void dot_q4_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* w = (const uint8_t*) vx;
    const uint8_t* y = (const uint8_t*) vy;
    const int nb = n / 256;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* wb = w + 144 * ib;
        const uint8_t* yb = y + 292 * ib;
        int32x4_t scl, sch;
        int16x8_t mn;
        dn_scales_k(wb + 4, scl, sch, mn);
        const int8_t* qa = (const int8_t*) (yb + 4);
        const uint8_t* qs = wb + 16;
        int32x4_t isum = vdupq_n_s32(0);
        DN_Q4K_GROUP(0, scl, 0, 1)
        DN_Q4K_GROUP(1, scl, 2, 3)
        DN_Q4K_GROUP(2, sch, 0, 1)
        DN_Q4K_GROUP(3, sch, 2, 3)
        const float32x2_t fs = dn_sums2f(isum, dn_summin(mn, yb + 260));   // (sumi, summin) as floats
        const float yd = dn_f32(yb);
        const float d = yd * dn_h2f(wb);
        const float dm = yd * dn_h2f(wb + 2);
        sum = std::fmaf(-dm, vget_lane_f32(fs, 1), sum);
        sum = std::fmaf(d, vget_lane_f32(fs, 0), sum);
    }
    *s = sum;
}

// the fifth bit of sub-block J moved to bit 4 of each byte of qh, merged into the nibbles with a bit select
#define DN_Q5K_GROUP(G, SCV, LA, LB)                                                                                                    \
    {                                                                                                                                   \
        const uint8x16_t b0 = vld1q_u8(qs + 32 * (G)), b1 = vld1q_u8(qs + 32 * (G) + 16);                                              \
        const int8x16_t sa = vdupq_n_s8((int8_t) (4 - 2 * (G))), sb = vdupq_n_s8((int8_t) (3 - 2 * (G)));                              \
        const int8x16_t lo0 = vreinterpretq_s8_u8(vbslq_u8(m10, vshlq_u8(qh0, sa), vandq_u8(b0, m4)));                                  \
        const int8x16_t lo1 = vreinterpretq_s8_u8(vbslq_u8(m10, vshlq_u8(qh1, sa), vandq_u8(b1, m4)));                                  \
        const int8x16_t hi0 = vreinterpretq_s8_u8(vbslq_u8(m10, vshlq_u8(qh0, sb), vshrq_n_u8(b0, 4)));                                 \
        const int8x16_t hi1 = vreinterpretq_s8_u8(vbslq_u8(m10, vshlq_u8(qh1, sb), vshrq_n_u8(b1, 4)));                                 \
        const int8_t* qg = qa + 64 * (G);                                                                                               \
        const int32x4_t d_lo = dn_dot32v(lo0, lo1, qg);                                                                                 \
        const int32x4_t d_hi = dn_dot32v(hi0, hi1, qg + 32);                                                                            \
        isum = vmlaq_laneq_s32(isum, d_lo, SCV, LA);                                                                                    \
        isum = vmlaq_laneq_s32(isum, d_hi, SCV, LB);                                                                                    \
    }

void dot_q5_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* w = (const uint8_t*) vx;
    const uint8_t* y = (const uint8_t*) vy;
    const int nb = n / 256;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const uint8x16_t m10 = vdupq_n_u8(0x10);
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* wb = w + 176 * ib;
        const uint8_t* yb = y + 292 * ib;
        int32x4_t scl, sch;
        int16x8_t mn;
        dn_scales_k(wb + 4, scl, sch, mn);
        const int8_t* qa = (const int8_t*) (yb + 4);
        const uint8x16_t qh0 = vld1q_u8(wb + 16), qh1 = vld1q_u8(wb + 32);
        const uint8_t* qs = wb + 48;
        int32x4_t isum = vdupq_n_s32(0);
        DN_Q5K_GROUP(0, scl, 0, 1)
        DN_Q5K_GROUP(1, scl, 2, 3)
        DN_Q5K_GROUP(2, sch, 0, 1)
        DN_Q5K_GROUP(3, sch, 2, 3)
        const float32x2_t fs = dn_sums2f(isum, dn_summin(mn, yb + 260));   // (sumi, summin) as floats
        const float yd = dn_f32(yb);
        const float d = yd * dn_h2f(wb);
        const float dm = yd * dn_h2f(wb + 2);
        const float pm = dm * vget_lane_f32(fs, 1);   // rounded first
        sum = sum + std::fmaf(d, vget_lane_f32(fs, 0), -pm);
    }
    *s = sum;
}

void dot_iq4_xs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* w = (const uint8_t*) vx;
    const uint8_t* y = (const uint8_t*) vy;
    const int nb = n / 256;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int8x16_t kv = vld1q_s8(dn_kvalues);
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* wb = w + 136 * ib;
        const uint8_t* yb = y + 292 * ib;
        const uint16_t sh = (uint16_t) (wb[2] | (wb[3] << 8));
        const uint8_t* sl = wb + 4;
        const uint8_t* qs = wb + 8;
        const int8_t* qa = (const int8_t*) (yb + 4);
        int32x4_t isum = vdupq_n_s32(0);
        for (int g = 0; g < 8; ++g) {
            const int ls = ((sl[g >> 1] >> (4 * (g & 1))) & 15) | (((sh >> (2 * g)) & 3) << 4);
            const uint8x16_t q = vld1q_u8(qs + 16 * g);
            const int8x16_t lo = vqtbl1q_s8(kv, vandq_u8(q, m4));
            const int8x16_t hi = vqtbl1q_s8(kv, vshrq_n_u8(q, 4));
            isum = vmlaq_n_s32(isum, dn_dot32v(lo, hi, qa + 32 * g), ls - 32);
        }
        const int32_t sumi = vaddvq_s32(isum);
        const float d = dn_f32(yb) * dn_h2f(wb);
        sum = std::fmaf(d, (float) sumi, sum);
    }
    *s = sum;
}

// Fused multi-row NEON dotprod IQ2_XS x Q8_K: unpacks iq2xs_grid + keven_signs_q2xs + scales ONCE per
// 256-weight block and accumulates R activation rows simultaneously (bit-exact vs dot_iq2_xs_q8_K).
template <int R>
void rows_iq2_xs_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq2_xs* STRATA_RESTRICT x = (const block_iq2_xs*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    const uint64_t* signs64 = (const uint64_t*) keven_signs_q2xs;
    const uint8x8_t m0f = vdup_n_u8(0xf);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint16_t* STRATA_RESTRICT q2 = x[i].qs;
        const uint8x8_t scales8 = vld1_u8(x[i].scales);
        const uint8x8_t scales_l = vand_u8(scales8, m0f);
        const uint8x8_t scales_h = vshr_n_u8(scales8, 4);
        uint8x16_t scales = vcombine_u8(vzip1_u8(scales_l, scales_h), vzip2_u8(scales_l, scales_h));
        scales = vaddq_u8(vshlq_n_u8(scales, 1), m1);
        const uint16x8_t scales1 = vmovl_u8(vget_low_u8(scales));
        const uint16x8_t scales2 = vmovl_u8(vget_high_u8(scales));
        int32x4x4_t scales32;
        scales32.val[0] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales1)));
        scales32.val[1] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales1)));
        scales32.val[2] = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales2)));
        scales32.val[3] = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(scales2)));

        int32x4_t sumi[R];
        for (int r = 0; r < R; ++r) sumi[r] = vzero;

        for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
            // Unpack 64 signed int8 weights once per ib64 slice; pairwise sign mul keeps live q2s <= 2 regs.
            const int8x16_t q2u0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xs_grid + (q2[0] & 511))),
                            vld1_s8((const int8_t*) (iq2xs_grid + (q2[1] & 511)))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + (q2[0] >> 9))),
                            vld1_s8((const int8_t*) (signs64 + (q2[1] >> 9)))));
            const int8x16_t q2u1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xs_grid + (q2[2] & 511))),
                            vld1_s8((const int8_t*) (iq2xs_grid + (q2[3] & 511)))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + (q2[2] >> 9))),
                            vld1_s8((const int8_t*) (signs64 + (q2[3] >> 9)))));
            const int8x16_t q2u2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xs_grid + (q2[4] & 511))),
                            vld1_s8((const int8_t*) (iq2xs_grid + (q2[5] & 511)))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + (q2[4] >> 9))),
                            vld1_s8((const int8_t*) (signs64 + (q2[5] >> 9)))));
            const int8x16_t q2u3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xs_grid + (q2[6] & 511))),
                            vld1_s8((const int8_t*) (iq2xs_grid + (q2[7] & 511)))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + (q2[6] >> 9))),
                            vld1_s8((const int8_t*) (signs64 + (q2[7] >> 9)))));
            q2 += 8;

            const int32x4_t sc = scales32.val[ib64];
            const int q8_off = ib64 * 64;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int8x16_t q8_0 = vld1q_s8(q8 + 0);
                const int8x16_t q8_1 = vld1q_s8(q8 + 16);
                const int8x16_t q8_2 = vld1q_s8(q8 + 32);
                const int8x16_t q8_3 = vld1q_s8(q8 + 48);
                const int32x4_t p1 = vdotq_s32(vzero, q2u0, q8_0);
                const int32x4_t p2 = vdotq_s32(vzero, q2u1, q8_1);
                const int32x4_t p3 = vdotq_s32(vzero, q2u2, q8_2);
                const int32x4_t p4 = vdotq_s32(vzero, q2u3, q8_3);
                const int32x4_t p = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
                sumi[r] = vmlaq_s32(sumi[r], p, sc);
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * vaddvq_s32(sumi[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.125f * sumf[r];
}

// Fused multi-row NEON dotprod IQ3_XXS x Q8_K (bit-exact vs dot_iq3_xxs_q8_K; used in UD-Q2_K_XL mixed packs).
template <int R>
void rows_iq3_xxs_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq3_xxs* STRATA_RESTRICT x = (const block_iq3_xxs*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    const uint64_t* signs64 = (const uint64_t*) keven_signs_q2xs;
    const int32x4_t vzero = vdupq_n_s32(0);
    uint32_t aux32[2];

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint8_t* STRATA_RESTRICT q3 = x[i].qs;
        const uint8_t* STRATA_RESTRICT gas = x[i].qs + QK_K / 4;

        float sumf1[R], sumf2[R];
        for (int r = 0; r < R; ++r) sumf1[r] = 0.0f, sumf2[r] = 0.0f;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            std::memcpy(aux32, gas, 2 * sizeof(uint32_t));
            gas += 2 * sizeof(uint32_t);
            const uint32x4_t aux32x4_0 = ggml_vld1q_u32(iq3xxs_grid[q3[ 0]], iq3xxs_grid[q3[ 1]], iq3xxs_grid[q3[ 2]], iq3xxs_grid[q3[ 3]]);
            const uint32x4_t aux32x4_1 = ggml_vld1q_u32(iq3xxs_grid[q3[ 4]], iq3xxs_grid[q3[ 5]], iq3xxs_grid[q3[ 6]], iq3xxs_grid[q3[ 7]]);
            const uint32x4_t aux32x4_2 = ggml_vld1q_u32(iq3xxs_grid[q3[ 8]], iq3xxs_grid[q3[ 9]], iq3xxs_grid[q3[10]], iq3xxs_grid[q3[11]]);
            const uint32x4_t aux32x4_3 = ggml_vld1q_u32(iq3xxs_grid[q3[12]], iq3xxs_grid[q3[13]], iq3xxs_grid[q3[14]], iq3xxs_grid[q3[15]]);
            q3 += 16;
            const int8x16_t q3s0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[0] >>  0) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[0] >>  7) & 127)))),
                vreinterpretq_s8_u32(aux32x4_0));
            const int8x16_t q3s1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[0] >> 14) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[0] >> 21) & 127)))),
                vreinterpretq_s8_u32(aux32x4_1));
            const int8x16_t q3s2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[1] >>  0) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[1] >>  7) & 127)))),
                vreinterpretq_s8_u32(aux32x4_2));
            const int8x16_t q3s3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[1] >> 14) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[1] >> 21) & 127)))),
                vreinterpretq_s8_u32(aux32x4_3));
            const float sc1 = 0.5f + (aux32[0] >> 28);
            const float sc2 = 0.5f + (aux32[1] >> 28);
            const int q8_off = ib32 * 32;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vzero, q3s0, vld1q_s8(q8 +  0)), q3s1, vld1q_s8(q8 + 16));
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vzero, q3s2, vld1q_s8(q8 + 32)), q3s3, vld1q_s8(q8 + 48));
                sumf1[r] += vaddvq_s32(p1) * sc1;
                sumf2[r] += vaddvq_s32(p2) * sc2;
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * (sumf1[r] + sumf2[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.5f * sumf[r];
}

// Fused multi-row NEON dotprod IQ2_XXS x Q8_K (bit-exact vs dot_iq2_xxs_q8_K).
template <int R>
void rows_iq2_xxs_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq2_xxs* STRATA_RESTRICT x = (const block_iq2_xxs*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    const uint64_t* signs64 = (const uint64_t*) keven_signs_q2xs;
    const int32x4_t vzero = vdupq_n_s32(0);
    uint32_t aux32[4];
    const uint8_t* aux8 = (const uint8_t*) aux32;

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint16_t* STRATA_RESTRICT q2 = x[i].qs;

        float sumf1[R], sumf2[R];
        for (int r = 0; r < R; ++r) sumf1[r] = 0.0f, sumf2[r] = 0.0f;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            std::memcpy(aux32, q2, 4 * sizeof(uint32_t));
            q2 += 8;
            const int8x16_t q2u0 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 0])),
                            vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 1]))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[1] >>  0) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[1] >>  7) & 127)))));
            const int8x16_t q2u1 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 2])),
                            vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 3]))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[1] >> 14) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[1] >> 21) & 127)))));
            const int8x16_t q2u2 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 8])),
                            vld1_s8((const int8_t*) (iq2xxs_grid + aux8[ 9]))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[3] >>  0) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[3] >>  7) & 127)))));
            const int8x16_t q2u3 = vmulq_s8(
                vcombine_s8(vld1_s8((const int8_t*) (iq2xxs_grid + aux8[10])),
                            vld1_s8((const int8_t*) (iq2xxs_grid + aux8[11]))),
                vcombine_s8(vld1_s8((const int8_t*) (signs64 + ((aux32[3] >> 14) & 127))),
                            vld1_s8((const int8_t*) (signs64 + ((aux32[3] >> 21) & 127)))));
            const float sc1 = 0.5f + (aux32[1] >> 28);
            const float sc2 = 0.5f + (aux32[3] >> 28);
            const int q8_off = ib32 * 32;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vzero, q2u0, vld1q_s8(q8 +  0)), q2u1, vld1q_s8(q8 + 16));
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vzero, q2u2, vld1q_s8(q8 + 32)), q2u3, vld1q_s8(q8 + 48));
                sumf1[r] += vaddvq_s32(p1) * sc1;
                sumf2[r] += vaddvq_s32(p2) * sc2;
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * (sumf1[r] + sumf2[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.25f * sumf[r];
}

// Fused multi-row NEON dotprod IQ2_S x Q8_K (bit-exact vs dot_iq2_s_q8_K; used in UD-IQ2_XS & GSQ-RCO-IQ3_XXS).
// Vector int32 accumulation across all 16 sub-blocks is exact (max |sumi| <= 16 * 16 * 43 * 128 * 31 = 43.7M << INT32_MAX).
template <int R>
void rows_iq2_s_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq2_s* STRATA_RESTRICT x = (const block_iq2_s*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    const uint8x16_t mask1_0 = vld1q_u8(k_mask1);
    const uint8x16_t mask1_1 = vld1q_u8(k_mask1 + 16);
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        const uint8_t* STRATA_RESTRICT qh = x[i].qh;
        const uint8_t* STRATA_RESTRICT signs = x[i].qs + QK_K / 8;

        int32x4_t vsum[R];
        for (int r = 0; r < R; ++r) vsum[r] = vzero;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            uint32_t s32_0, s32_1;
            std::memcpy(&s32_0, signs, 4);
            std::memcpy(&s32_1, signs + 4, 4);
            signs += 8;

            const uint8x16_t sv0 = vreinterpretq_u8_u32(vdupq_n_u32(s32_0));
            const uint8x16_t vs0 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv0, mask1_0), mask2), mask2), m1);
            const uint8x16_t vs1 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv0, mask1_1), mask2), mask2), m1);
            const int8x16_t q2s0 = vmulq_s8(
                vreinterpretq_s8_u8(vs0),
                vcombine_s8(vld1_s8((const int8_t*) (iq2s_grid + (qs[0] | ((qh[ib32 + 0] << 8) & 0x300)))),
                            vld1_s8((const int8_t*) (iq2s_grid + (qs[1] | ((qh[ib32 + 0] << 6) & 0x300))))));
            const int8x16_t q2s1 = vmulq_s8(
                vreinterpretq_s8_u8(vs1),
                vcombine_s8(vld1_s8((const int8_t*) (iq2s_grid + (qs[2] | ((qh[ib32 + 0] << 4) & 0x300)))),
                            vld1_s8((const int8_t*) (iq2s_grid + (qs[3] | ((qh[ib32 + 0] << 2) & 0x300))))));

            const uint8x16_t sv1 = vreinterpretq_u8_u32(vdupq_n_u32(s32_1));
            const uint8x16_t vs2 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv1, mask1_0), mask2), mask2), m1);
            const uint8x16_t vs3 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv1, mask1_1), mask2), mask2), m1);
            const int8x16_t q2s2 = vmulq_s8(
                vreinterpretq_s8_u8(vs2),
                vcombine_s8(vld1_s8((const int8_t*) (iq2s_grid + (qs[4] | ((qh[ib32 + 1] << 8) & 0x300)))),
                            vld1_s8((const int8_t*) (iq2s_grid + (qs[5] | ((qh[ib32 + 1] << 6) & 0x300))))));
            const int8x16_t q2s3 = vmulq_s8(
                vreinterpretq_s8_u8(vs3),
                vcombine_s8(vld1_s8((const int8_t*) (iq2s_grid + (qs[6] | ((qh[ib32 + 1] << 4) & 0x300)))),
                            vld1_s8((const int8_t*) (iq2s_grid + (qs[7] | ((qh[ib32 + 1] << 2) & 0x300))))));
            qs += 8;

            const int32_t sc0 = 1 + 2 * (x[i].scales[ib32 + 0] & 0xf);
            const int32_t sc1 = 1 + 2 * (x[i].scales[ib32 + 0] >>  4);
            const int32_t sc2 = 1 + 2 * (x[i].scales[ib32 + 1] & 0xf);
            const int32_t sc3 = 1 + 2 * (x[i].scales[ib32 + 1] >>  4);
            const int q8_off = ib32 * 32;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int32x4_t p1 = vdotq_s32(vzero, q2s0, vld1q_s8(q8 +  0));
                const int32x4_t p2 = vdotq_s32(vzero, q2s1, vld1q_s8(q8 + 16));
                const int32x4_t p3 = vdotq_s32(vzero, q2s2, vld1q_s8(q8 + 32));
                const int32x4_t p4 = vdotq_s32(vzero, q2s3, vld1q_s8(q8 + 48));
                vsum[r] = vmlaq_n_s32(vsum[r], p1, sc0);
                vsum[r] = vmlaq_n_s32(vsum[r], p2, sc1);
                vsum[r] = vmlaq_n_s32(vsum[r], p3, sc2);
                vsum[r] = vmlaq_n_s32(vsum[r], p4, sc3);
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * vaddvq_s32(vsum[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = 0.125f * sumf[r];
}

// Fused multi-row NEON dotprod IQ3_S x Q8_K (bit-exact vs dot_iq3_s_q8_K; 55% of GSQ-RCO-IQ3_XXS routed experts).
// Vector int32 accumulation across all 8 sub-blocks is exact (max |sumi| <= 8 * 32 * 15 * 128 * 31 = 15.2M << INT32_MAX).
template <int R>
void rows_iq3_s_q8_K(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* const* vy) {
    assert(n % QK_K == 0);
    const block_iq3_s* STRATA_RESTRICT x = (const block_iq3_s*) vx;
    const block_q8_K* y[R];
    for (int r = 0; r < R; ++r) y[r] = (const block_q8_K*) vy[r];
    const int nb = n / QK_K;

    typedef union {
        uint16x8_t vec_index;
        uint16_t   index[8];
    } vec_index_t;

    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
    };
    static const uint8_t k_mask2[16] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    static const int16_t k_shift[8] = {8, 7, 6, 5, 4, 3, 2, 1};

    const uint8x16_t mask1_0 = vld1q_u8(k_mask1);
    const uint8x16_t mask1_1 = vld1q_u8(k_mask1 + 16);
    const uint8x16_t mask2 = vld1q_u8(k_mask2);
    const int16x8_t hshift = vld1q_s16(k_shift);
    const uint16x8_t m256 = vdupq_n_u16(256);
    const uint8x16_t m1 = vdupq_n_u8(1);
    const int32x4_t vzero = vdupq_n_s32(0);

    vec_index_t idx;
    uint32_t scales32[2];
    const uint8_t* scales8 = (const uint8_t*) scales32;

    float sumf[R];
    for (int r = 0; r < R; ++r) sumf[r] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            __builtin_prefetch(&x[i + 2], 0, 0);
        }
        const float dw = h2f(x[i].d);
        const uint8_t* STRATA_RESTRICT qs = x[i].qs;
        const uint8_t* STRATA_RESTRICT qh = x[i].qh;
        const uint8_t* STRATA_RESTRICT signs = x[i].signs;

        std::memcpy(scales32, x[i].scales, 4);
        scales32[1] = (((scales32[0] >> 4) & 0x0f0f0f0f) << 1) | 0x01010101;
        scales32[0] = ((scales32[0] & 0x0f0f0f0f) << 1) | 0x01010101;

        int32x4_t vsum[R];
        for (int r = 0; r < R; ++r) vsum[r] = vzero;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const uint8x16_t idx_l = vld1q_u8(qs);
            qs += 16;
            idx.vec_index = vorrq_u16(vmovl_u8(vget_low_u8(idx_l)),
                                      vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32 + 0]), hshift), m256));
            const uint32x4_t aux32x4_0 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]],
                                                        iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
            const uint32x4_t aux32x4_1 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]],
                                                        iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);
            idx.vec_index = vorrq_u16(vmovl_u8(vget_high_u8(idx_l)),
                                      vandq_u16(vshlq_u16(vdupq_n_u16(qh[ib32 + 1]), hshift), m256));
            const uint32x4_t aux32x4_2 = ggml_vld1q_u32(iq3s_grid[idx.index[0]], iq3s_grid[idx.index[1]],
                                                        iq3s_grid[idx.index[2]], iq3s_grid[idx.index[3]]);
            const uint32x4_t aux32x4_3 = ggml_vld1q_u32(iq3s_grid[idx.index[4]], iq3s_grid[idx.index[5]],
                                                        iq3s_grid[idx.index[6]], iq3s_grid[idx.index[7]]);

            uint32_t s32_0, s32_1;
            std::memcpy(&s32_0, signs, 4);
            std::memcpy(&s32_1, signs + 4, 4);
            signs += 8;

            const uint8x16_t sv0 = vreinterpretq_u8_u32(vdupq_n_u32(s32_0));
            const uint8x16_t vs0 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv0, mask1_0), mask2), mask2), m1);
            const uint8x16_t vs1 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv0, mask1_1), mask2), mask2), m1);
            const int8x16_t q3s0 = vmulq_s8(vreinterpretq_s8_u8(vs0), vreinterpretq_s8_u32(aux32x4_0));
            const int8x16_t q3s1 = vmulq_s8(vreinterpretq_s8_u8(vs1), vreinterpretq_s8_u32(aux32x4_1));

            const uint8x16_t sv1 = vreinterpretq_u8_u32(vdupq_n_u32(s32_1));
            const uint8x16_t vs2 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv1, mask1_0), mask2), mask2), m1);
            const uint8x16_t vs3 = vorrq_u8(vceqq_u8(vandq_u8(vqtbl1q_u8(sv1, mask1_1), mask2), mask2), m1);
            const int8x16_t q3s2 = vmulq_s8(vreinterpretq_s8_u8(vs2), vreinterpretq_s8_u32(aux32x4_2));
            const int8x16_t q3s3 = vmulq_s8(vreinterpretq_s8_u8(vs3), vreinterpretq_s8_u32(aux32x4_3));

            const int32_t sc1 = (int32_t) scales8[ib32 / 2 + 0];
            const int32_t sc2 = (int32_t) scales8[ib32 / 2 + 4];
            const int q8_off = ib32 * 32;
            for (int r = 0; r < R; ++r) {
                const int8_t* STRATA_RESTRICT q8 = y[r][i].qs + q8_off;
                const int32x4_t p1 = vdotq_s32(vdotq_s32(vzero, q3s0, vld1q_s8(q8 +  0)), q3s1, vld1q_s8(q8 + 16));
                const int32x4_t p2 = vdotq_s32(vdotq_s32(vzero, q3s2, vld1q_s8(q8 + 32)), q3s3, vld1q_s8(q8 + 48));
                vsum[r] = vmlaq_n_s32(vsum[r], p1, sc1);
                vsum[r] = vmlaq_n_s32(vsum[r], p2, sc2);
            }
        }
        for (int r = 0; r < R; ++r) {
            const float d = dw * y[r][i].d;
            sumf[r] += d * vaddvq_s32(vsum[r]);
        }
    }
    for (int r = 0; r < R; ++r) s[r] = sumf[r];
}

template <void (*Two)(int, float*, const void*, const void* const*),
          void (*Three)(int, float*, const void*, const void* const*),
          void (*Four)(int, float*, const void*, const void* const*),
          void (*One)(int, float*, const void*, const void*)>
void rows_by_four(int n, int rows, float* s, const void* w, const void* const* a) {
    for (; rows >= 4; rows -= 4, s += 4, a += 4) Four(n, s, w, a);
    switch (rows) {
    case 3: Three(n, s, w, a); break;
    case 2: Two(n, s, w, a); break;
    case 1: One(n, s, w, a[0]); break;
    default: break;
    }
}

#endif  // __ARM_NEON && __ARM_FEATURE_DOTPROD

}  // namespace neon

DotRowsFn neon_dot_rows(Type w) noexcept {
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_NEON_DOT_ROWS");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (!enabled) return nullptr;
    using namespace neon;
    switch (w) {
    case Type::IQ2_XXS:
        return rows_by_four<rows_iq2_xxs_q8_K<2>, rows_iq2_xxs_q8_K<3>, rows_iq2_xxs_q8_K<4>, dot_iq2_xxs_q8_K>;
    case Type::IQ2_XS:
        return rows_by_four<rows_iq2_xs_q8_K<2>, rows_iq2_xs_q8_K<3>, rows_iq2_xs_q8_K<4>, dot_iq2_xs_q8_K>;
    case Type::IQ2_S:
        return rows_by_four<rows_iq2_s_q8_K<2>, rows_iq2_s_q8_K<3>, rows_iq2_s_q8_K<4>, dot_iq2_s_q8_K>;
    case Type::IQ3_XXS:
        return rows_by_four<rows_iq3_xxs_q8_K<2>, rows_iq3_xxs_q8_K<3>, rows_iq3_xxs_q8_K<4>, dot_iq3_xxs_q8_K>;
    case Type::IQ3_S:
        return rows_by_four<rows_iq3_s_q8_K<2>, rows_iq3_s_q8_K<3>, rows_iq3_s_q8_K<4>, dot_iq3_s_q8_K>;
    default:
        return nullptr;
    }
#else
    (void) w;
    return nullptr;
#endif
}

namespace {

#define ENTRY(W, A, N) {neon::dot_##N, Type::W, Type::A, Arith::Neon, Isa::Neon, "neon_" #N}
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define ENTRY_OPT(W, A, N) {neon::dot_##N##_opt, Type::W, Type::A, Arith::Neon, Isa::Neon, "neon_" #N}
#else
#define ENTRY_OPT(W, A, N) ENTRY(W, A, N)
#endif

const DotKernel kTable[] = {
    ENTRY(Q2_0, Q8_0, q2_0_q8_0),
    ENTRY(Q4_0, Q8_0, q4_0_q8_0),
    ENTRY(Q4_1, Q8_1, q4_1_q8_1),
    ENTRY(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY(Q8_0, Q8_0, q8_0_q8_0),   // the oracle: the optimised kernel measured 2 to 4 % slower than it on an M4
    ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0),
    ENTRY(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0),
    ENTRY(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY_OPT(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_OPT(Q5_K, Q8_K, q5_K_q8_K),
    ENTRY(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),
    ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY(IQ2_XS, Q8_K, iq2_xs_q8_K),
    ENTRY(IQ2_S, Q8_K, iq2_s_q8_K),
    ENTRY(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_OPT(IQ4_XS, Q8_K, iq4_xs_q8_K),
};

#undef ENTRY
#undef ENTRY_OPT

}  // namespace

DotTable neon_dot_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }

}  // namespace strata::quant
