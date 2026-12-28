// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <climits>
#include <cstddef>
#include <cstdint>
#include <math.h>
#include <stdint.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/dsa/csa_compressor_fwd/bf16_csa_compressor_fwd.hpp"

namespace hip_dsa_numeric {
// Standard BF16 round-to-nearest-even. The compiler handles finite values,
// subnormals, infinities and quieting NaNs; no arithmetic is performed in BF16.
__device__ __forceinline__ uint16_t bf16_rne(float value) { return __builtin_bit_cast(uint16_t, (__bf16)value); }

// Two independent FP32 -> BF16 conversions, followed by a bitwise 32-bit
// payload store. This is not a conversion of a BF16 pair to a numeric float.
__device__ __forceinline__ uint32_t bf16_pair(float lo, float hi) {
#if defined(__gfx938__)
    // DCC 26.04 does not select the packed instruction from convertvector.
    // gfx936 lacks this instruction and uses the compiler lowering below.
    auto bits = __builtin_hcu_cvt_pk_bf16_f32(0, lo, 0, hi, 0);
    return __builtin_bit_cast(uint32_t, bits);
#else
    using Float2  = float __attribute__((ext_vector_type(2)));
    using BFloat2 = __bf16 __attribute__((ext_vector_type(2)));
    BFloat2 bits  = __builtin_convertvector((Float2){lo, hi}, BFloat2);
    return __builtin_bit_cast(uint32_t, bits);
#endif
}
}  // namespace hip_dsa_numeric

namespace {
typedef uint16_t csc_bf16;

__device__ __forceinline__ float csc_bf16_to_float(uint16_t v) {
    union {
        float f;
        uint32_t u;
    } conv;
    conv.u = (uint32_t)v << 16;
    return conv.f;
}

// Round-to-nearest-even fp32 -> bf16 (matches torch's bf16 cast).
__device__ __forceinline__ uint16_t csc_float_to_bf16_rne(float f) { return hip_dsa_numeric::bf16_rne(f); }

// Pinned round-to-nearest fp32 multiply / fused-multiply-add (no contraction).
__device__ __forceinline__ float csc_fmul_rn(float a, float b) {
    float r;
    asm volatile("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}

__device__ __forceinline__ float csc_ffma_rn(float a, float b, float c) {
    float r;
    asm volatile("v_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

// The contiguous (D=1) Torch softmax uses descending xor-tree sums.
template<int N>
__device__ __forceinline__ float csc_contiguous_sum(float (&v)[N]) {
#pragma unroll
    for (int offset = N / 2; offset > 0; offset /= 2) {
#pragma unroll
        for (int i = 0; i < offset; ++i) v[i] += v[i + offset];
    }
    return v[0];
}

// Segment owning compressed block bb (binary search over cu_comp).
__device__ __forceinline__ int csc_segment_of_block(const int* __restrict__ cuc, int n_seq, int bb) {
    int lo = 0, hi = n_seq;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (cuc[mid] <= bb)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

// Zero only slots no window consumes. Each slot has exactly one CTA owner,
// disjoint from every gradient store, so caller buffers may be uninitialized.
__device__ __forceinline__ void csc_zero_unconsumed(csc_bf16* gkv, csc_bf16* gs, const int* cu, const int* cuc, int bb,
                                                    int nb_total, int n_seq, int ratio, int d, int coff, int j,
                                                    int total_tokens) {
    if (j >= d || bb >= nb_total) return;
    const int W     = coff * d;
    auto zero_token = [&](int t, bool both) {
        const size_t off = (size_t)t * W + j;
        gkv[off]         = 0;
        gs[off]          = 0;
        if (both && coff == 2) {
            gkv[off + d] = 0;
            gs[off + d]  = 0;
        }
    };
    if (bb == 0) {
        for (int s = 0; s < n_seq; ++s) {
            const int begin = cu[s], end = cu[s + 1];
            if (cuc[s] == cuc[s + 1] && begin >= 0 && end >= begin && end <= total_tokens)
                for (int t = begin; t < end; ++t) zero_token(t, true);
        }
    }
    const int pad0 = cu[n_seq];
    if (pad0 >= 0 && pad0 <= total_tokens)
        for (int64_t t = (int64_t)pad0 + bb; t < total_tokens; t += nb_total) zero_token((int)t, true);
    if (bb < cuc[n_seq]) {
        const int seq   = csc_segment_of_block(cuc, n_seq, bb);
        const int begin = cu[seq], end = cu[seq + 1];
        const int64_t tok = (int64_t)begin + ((int64_t)bb - cuc[seq]) * ratio;
        if (begin >= 0 && end >= begin && end <= total_tokens && tok >= begin && tok + ratio <= end &&
            (int64_t)cuc[seq + 1] - cuc[seq] == (end - begin) / ratio && bb + 1 == cuc[seq + 1]) {
            if (coff == 2)
                for (int k = 0; k < ratio; ++k) zero_token((int)tok + k, false);
            for (int t = (int)tok + ratio; t < end; ++t) zero_token(t, true);
        }
    }
}

struct CscWin {
    float s;  // score + ape
    float u;  // kv
    int off;  // flat offset of the consumed element (or -1)
};

__device__ __forceinline__ CscWin csc_window_elem(const csc_bf16* __restrict__ kv, const csc_bf16* __restrict__ score,
                                                  const float* __restrict__ ape, int tok0, int ratio, int d, int W,
                                                  int j, int k, int bis, bool coff2) {
    CscWin w;
    if (coff2 && k < ratio) {
        if (bis > 0) {
            w.off = (tok0 - ratio + k) * W + j;
            w.s   = csc_bf16_to_float(score[w.off]) + ape[k * W + j];
            w.u   = csc_bf16_to_float(kv[w.off]);
        } else {
            // Invalid first-in-segment window: constant -inf score (no APE
            // add), zero kv -- exactly like the eager overlap transform.
            w.s   = -INFINITY;
            w.u   = 0.0f;
            w.off = -1;
        }
    } else {
        const int col     = coff2 ? (d + j) : j;
        w.off             = (coff2 ? (tok0 + (k - ratio)) : (tok0 + k)) * W + col;
        const int ape_row = (k >= ratio) ? (k - ratio) : k;
        w.s               = csc_bf16_to_float(score[w.off]) + ape[ape_row * W + col];
        w.u               = csc_bf16_to_float(kv[w.off]);
    }
    return w;
}

__global__ void __launch_bounds__(256)
    csa_compressor_fwd_kernel(const csc_bf16* __restrict__ kv,     // (total_tokens * W) bf16
                              const csc_bf16* __restrict__ score,  // (total_tokens * W) bf16
                              const float* __restrict__ ape,       // (ratio * W) fp32
                              const int* __restrict__ cu,          // (n_seq + 1)
                              const int* __restrict__ cuc,         // (n_seq + 1)
                              csc_bf16* __restrict__ out,          // (nb_total * head_dim) bf16
                              int nb_total, int n_seq, int ratio, int d, int coff, int W, int total_tokens) {
    const int bb = blockIdx.x;
    const int j  = blockIdx.y * blockDim.x + threadIdx.x;
    if (bb >= nb_total || j >= d) return;

    const int nb_valid = max(0, min(nb_total, cuc[n_seq]));
    int seq_idx        = 0;
    int64_t bis        = 0;
    if (bb < nb_valid) {
        seq_idx = csc_segment_of_block(cuc, n_seq, bb);
        bis     = (int64_t)bb - cuc[seq_idx];
    }
    const int64_t begin = cu[seq_idx], end = cu[seq_idx + 1];
    const int64_t tok = begin + (int64_t)bis * ratio;
    const bool window_valid =
        cuc[seq_idx] >= 0 && begin >= 0 && end >= begin && end <= total_tokens && tok >= begin &&
        tok + ratio <= total_tokens &&
        (bb >= nb_valid || (tok + ratio <= end && (int64_t)cuc[seq_idx + 1] - cuc[seq_idx] == (end - begin) / ratio));
    const int tok0 = window_valid ? (int)tok : 0;
    if (!window_valid) {
        out[(size_t)bb * d + j] = csc_float_to_bf16_rne(0.0f);
        return;
    }
    const int win    = (coff == 2) ? 2 * ratio : ratio;
    const bool coff2 = (coff == 2);

    // Serial max over the window (same order as the eager softmax).
    float mx = -INFINITY;
    for (int k = 0; k < win; k++) {
        const CscWin w = csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, k, bis, coff2);
        if (w.s > mx) mx = w.s;
    }
    // Serial exp-sum (den).
    float den = 0.0f;
    for (int k = 0; k < win; k++) {
        const CscWin w  = csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, k, bis, coff2);
        den            += expf(w.s - mx);
    }
    // Serial gated weighted sum: acc += mul_rn(kv, exp/den).
    float acc = 0.0f;
    for (int k = 0; k < win; k++) {
        const CscWin w  = csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, k, bis, coff2);
        acc            += csc_fmul_rn(w.u, expf(w.s - mx) / den);
    }
    out[(size_t)bb * d + j] = (csc_bf16)csc_float_to_bf16_rne(acc);
}

// ratio128/coff1: eight logical groups of32 dimensions per CTA; hardware
// wavefronts remain64 lanes. Each group computes16 window entries, then
// group0 accumulates den, weighted output and S in original index order.
// The17.5KiB LDS tile permits more resident CTAs than the64-dimension tile.

// Cache short windows in registers. Arithmetic sums retain increasing-k order.
template<int Capacity, bool Backward, bool Overlap, bool FastReciprocal = false>
__global__ void __launch_bounds__(128)
    csa_compressor_cached_kernel(const csc_bf16* __restrict__ kv, const csc_bf16* __restrict__ score,
                                 const float* __restrict__ ape, const int* __restrict__ cu, const int* __restrict__ cuc,
                                 csc_bf16* __restrict__ out, const csc_bf16* __restrict__ go,
                                 csc_bf16* __restrict__ gkv, csc_bf16* __restrict__ gs, float* __restrict__ gape,
                                 int nb_total, int n_seq, int ratio, int d, int W, int total_tokens) {
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr bool NativeReciprocal = FastReciprocal;
#else
    constexpr bool NativeReciprocal = false;
#endif
    const int bb = blockIdx.x;
    const int j  = blockIdx.y * blockDim.x + threadIdx.x;
    if (bb >= nb_total || j >= d) return;
    if constexpr (Backward)
        csc_zero_unconsumed(gkv, gs, cu, cuc, bb, nb_total, n_seq, ratio, d, Overlap ? 2 : 1, j, total_tokens);
    const int nb_valid = max(0, min(nb_total, cuc[n_seq]));
    if (Backward && bb >= nb_valid) return;
    const int seq       = bb < nb_valid ? csc_segment_of_block(cuc, n_seq, bb) : 0;
    const int64_t bis   = bb < nb_valid ? (int64_t)bb - cuc[seq] : 0;
    const int64_t begin = cu[seq], end = cu[seq + 1];
    const int64_t tok = begin + bis * ratio;
    const bool valid =
        cuc[seq] >= 0 && begin >= 0 && end >= begin && end <= total_tokens && tok >= begin &&
        tok + ratio <= total_tokens &&
        (bb >= nb_valid || (tok + ratio <= end && (int64_t)cuc[seq + 1] - cuc[seq] == (end - begin) / ratio));
    if (!valid) {
        if (!Backward) out[(size_t)bb * d + j] = 0;
        return;
    }
    const int tok0 = (int)tok;
    if constexpr (Capacity == 1 && !Overlap) {
        // A one-element softmax is exactly one. Gradients of score and APE
        // remain in the caller-zeroed buffers; no contended zero atomics.
        if (Backward)
            gkv[(size_t)tok0 * W + j] = go[(size_t)bb * d + j];
        else
            out[(size_t)bb * d + j] = kv[(size_t)tok0 * W + j];
        return;
    }
    const int win = (Overlap ? 2 : 1) * ratio;
    float p[Capacity], u[Capacity];
    float mx = -INFINITY;
#pragma unroll
    for (int k = 0; k < Capacity; ++k) {
        CscWin v = {-INFINITY, 0.f, -1};
        if (k < win) v = csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, k, bis, Overlap);
        p[k] = v.s;
        u[k] = v.u;
        mx   = fmaxf(mx, v.s);
    }
    float den = 0.f;
#pragma unroll
    for (int k = 0; k < Capacity; ++k) {
        p[k] = expf(p[k] - mx);
        if (k < win) den += p[k];
    }
    if (d == 1 && win == Capacity) {
        float terms[Capacity];
#pragma unroll
        for (int k = 0; k < Capacity; ++k) terms[k] = p[k];
        den = csc_contiguous_sum(terms);
    }
    bool use_reciprocal = NativeReciprocal && den >= 1.f && den <= Capacity;
    if constexpr (NativeReciprocal) {
#pragma unroll
        for (int k = 0; k < Capacity; ++k) use_reciprocal = use_reciprocal && (p[k] >= 0x1p-118f || p[k] == 0.f);
    }
    const float inverse = use_reciprocal ? 1.f / den : 0.f;
    const float g       = Backward ? csc_bf16_to_float(go[(size_t)bb * d + j]) : 0.f;
    float sum           = 0.f, terms[Capacity];
#pragma unroll
    for (int k = 0; k < Capacity; ++k) {
        if (use_reciprocal) {
            // Refine one shared reciprocal using the source R128 quotient step.
            const float quotient = p[k] * inverse;
            const float residual = csc_ffma_rn(-quotient, den, p[k]);
            p[k]                 = csc_ffma_rn(residual, inverse, quotient);
        } else {
            p[k] /= den;
        }
        if (k < win) {
            const float value  = Backward ? csc_fmul_rn(g, u[k]) : u[k];
            terms[k]           = csc_fmul_rn(value, p[k]);
            sum               += terms[k];
        }
    }
    if constexpr (Backward) {
        if (d == 1 && win == Capacity) sum = csc_contiguous_sum(terms);
#pragma unroll
        for (int k = 0; k < Capacity; ++k) {
            if (k < win && !(Overlap && k < ratio && bis == 0)) {
                const int col    = Overlap && k >= ratio ? d + j : j;
                const int row    = Overlap && k >= ratio ? k - ratio : k;
                const int token  = Overlap && k < ratio ? tok0 - ratio + k : tok0 + row;
                const size_t off = (size_t)token * W + col;
                const float dp   = csc_fmul_rn(g, u[k]);
                const float ds   = csc_ffma_rn(p[k], -sum, csc_fmul_rn(dp, p[k]));
                gkv[off]         = csc_float_to_bf16_rne(g * p[k]);
                gs[off]          = csc_float_to_bf16_rne(ds);
                atomicAdd(gape + (size_t)row * W + col, ds);
            }
        }
    } else {
        out[(size_t)bb * d + j] = csc_float_to_bf16_rne(sum);
    }
}

#if defined(__gfx936__) || defined(__gfx938__)
using CscFloatPair = float __attribute__((ext_vector_type(2)));

template<int D>
constexpr bool csc_short_uses_packed_normalization = D == 128 || D == 512;

__device__ __forceinline__ CscFloatPair csc_pair_mul(CscFloatPair a, CscFloatPair b) {
    CscFloatPair result;
    asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
    return result;
}

__device__ __forceinline__ CscFloatPair csc_pair_add(CscFloatPair a, CscFloatPair b) {
    CscFloatPair result;
    asm volatile("v_pk_add_f32 %0, %1, %2" : "=v"(result) : "v"(a), "v"(b));
    return result;
}

__device__ __forceinline__ CscFloatPair csc_pair_fma(CscFloatPair a, CscFloatPair b, CscFloatPair c) {
    CscFloatPair result;
    asm volatile("v_pk_fma_f32 %0, %1, %2, %3" : "=v"(result) : "v"(a), "v"(b), "v"(c));
    return result;
}

#    if __clang_major__ >= 22 && defined(__gfx938__)
// The deltas are nonpositive or NaN. Keep DTK's rounded range reduction
// and lower cutoff, using packed arithmetic for the two channels.
__device__ __forceinline__ CscFloatPair csc_pair_exp(CscFloatPair delta) {
    constexpr float log2_hi = 0x1.715476p+0f, log2_lo = 0x1.4ae0bep-26f;
    const CscFloatPair high       = {log2_hi, log2_hi};
    const CscFloatPair low        = {log2_lo, log2_lo};
    const CscFloatPair product    = csc_pair_mul(delta, high);
    const CscFloatPair nearest    = {__builtin_rintf(product[0]), __builtin_rintf(product[1])};
    const CscFloatPair residual   = csc_pair_fma(delta, high, -product);
    const CscFloatPair correction = csc_pair_fma(delta, low, residual);
    const CscFloatPair remainder  = csc_pair_add(csc_pair_add(product, -nearest), correction);
    CscFloatPair result;
#        pragma unroll
    for (int channel = 0; channel < 2; ++channel) {
        int exponent;
        asm("v_cvt_i32_f32 %0, %1" : "=v"(exponent) : "v"(nearest[channel]));
        const float value = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f(remainder[channel]), exponent);
        result[channel]   = delta[channel] < __uint_as_float(0xc2ce8ed0u) ? 0.f : value;
    }
    return result;
}
#    endif
#endif

template<int D>
__device__ __forceinline__ float csc_short_inverse(float den) {
#if defined(__gfx936__) || defined(__gfx938__)
    if constexpr (csc_short_uses_packed_normalization<D>) {
        // Callers only pass finite denominators in [1, 8].
        float reciprocal;
        asm volatile("v_rcp_f32 %0, %1" : "=v"(reciprocal) : "v"(den));
        const float residual = csc_ffma_rn(-den, reciprocal, 1.f);
        return csc_ffma_rn(residual, reciprocal, reciprocal);
    }
#endif
    return 1.f / den;
}

// For the packed D512 training layout, each lane loads and stores two
// consecutive channels together. Keep the scalar reduction order per channel.
template<int Ratio, int D = 512, bool WideCta = false>
#if defined(__gfx936__)
__global__ void __launch_bounds__(D == 512 ? 256 : 128)
#else
__global__ void __launch_bounds__(WideCta ? 256 : 128)
#endif
    csa_compressor_short_vec2(const csc_bf16* __restrict__ kv, const csc_bf16* __restrict__ score,
                              const float* __restrict__ ape, const int* __restrict__ cu, const int* __restrict__ cuc,
                              csc_bf16* __restrict__ out, int total_tokens) {
    constexpr int Width = 2 * D, Blocks = 4096 / Ratio, Win = 2 * Ratio;
    constexpr int RowsPerBlock = D == 128 ? 2 : 1;
    const int bb               = blockIdx.x * RowsPerBlock + (RowsPerBlock == 2 ? threadIdx.x / 64 : 0);
    const int column    = RowsPerBlock == 2 ? (threadIdx.x & 63) * 2 : (blockIdx.y * blockDim.x + threadIdx.x) * 2;
    const int nb_valid  = max(0, min(Blocks, cuc[1]));
    const int64_t bis   = bb < nb_valid ? int64_t(bb) - cuc[0] : 0;
    const int64_t begin = cu[0], end = cu[1], tok = begin + bis * Ratio;
    const bool valid = cuc[0] >= 0 && begin >= 0 && end >= begin && end <= total_tokens && tok >= begin &&
                       tok + Ratio <= total_tokens &&
                       (bb >= nb_valid || (tok + Ratio <= end && int64_t(cuc[1]) - cuc[0] == (end - begin) / Ratio));
    auto* destination = reinterpret_cast<uint32_t*>(out + size_t(bb) * D + column);
    if (!valid) {
        *destination = 0;
        return;
    }

    float logits[2][Win], values[2][Win];
    float maximum[2] = {-INFINITY, -INFINITY};
#if defined(__gfx936__) || defined(__gfx938__)
#    if __clang_major__ >= 22 && defined(__gfx938__)
    if constexpr (D == 512 || D == 128) {
#    else
    if constexpr (D == 512) {
#    endif
        const auto store_window = [&](int k, uint32_t packed_score, CscFloatPair bias, uint32_t packed_value) {
            const float score0 = csc_bf16_to_float(packed_score) + bias[0];
            const float score1 = csc_bf16_to_float(packed_score >> 16) + bias[1];
            logits[0][k]       = score0;
            logits[1][k]       = score1;
            values[0][k]       = csc_bf16_to_float(packed_value);
            values[1][k]       = csc_bf16_to_float(packed_value >> 16);
            maximum[0]         = fmaxf(maximum[0], score0);
            maximum[1]         = fmaxf(maximum[1], score1);
        };
        const auto load_window_pair = [&](int k, int first_bias_row, int col) {
            const size_t offset   = size_t(tok + k - Ratio) * Width + col;
            const int bias_offset = first_bias_row * Width + col;
            const auto scores0    = *reinterpret_cast<const uint32_t*>(score + offset);
            const auto scores1    = *reinterpret_cast<const uint32_t*>(score + offset + Width);
            const auto biases0    = *reinterpret_cast<const CscFloatPair*>(ape + bias_offset);
            const auto biases1    = *reinterpret_cast<const CscFloatPair*>(ape + bias_offset + Width);
            const auto values0    = *reinterpret_cast<const uint32_t*>(kv + offset);
            const auto values1    = *reinterpret_cast<const uint32_t*>(kv + offset + Width);
            // Leave both window entries in independent registers before consuming either one.
            asm volatile("" ::"v"(scores0), "v"(scores1), "v"(biases0), "v"(biases1), "v"(values0), "v"(values1)
                         : "memory");
            store_window(k, scores0, biases0, values0);
            store_window(k + 1, scores1, biases1, values1);
        };
        if (bis > 0) {
#    pragma unroll
            for (int k = 0; k < Ratio; k += 2) load_window_pair(k, k, column);
        } else {
#    pragma unroll
            for (int k = 0; k < Ratio; ++k) {
                logits[0][k] = logits[1][k] = -INFINITY;
                values[0][k] = values[1][k] = 0.f;
            }
        }
#    pragma unroll
        for (int k = Ratio; k < Win; k += 2) load_window_pair(k, k - Ratio, D + column);
    } else
#endif
#pragma unroll
        for (int k = 0; k < Win; ++k) {
            const bool previous = k < Ratio;
            const int ape_row   = previous ? k : k - Ratio;
            const int col       = previous ? column : D + column;
            uint32_t inputs     = 0;
            float2 sums{-INFINITY, -INFINITY};
            if (!previous || bis > 0) {
                const size_t offset   = size_t(tok + k - Ratio) * Width + col;
                const uint32_t scores = *reinterpret_cast<const uint32_t*>(score + offset);
                const float2 bias     = *reinterpret_cast<const float2*>(ape + ape_row * Width + col);
                sums                  = {csc_bf16_to_float(scores) + bias.x, csc_bf16_to_float(scores >> 16) + bias.y};
                inputs                = *reinterpret_cast<const uint32_t*>(kv + offset);
            }
            logits[0][k] = sums.x;
            logits[1][k] = sums.y;
            values[0][k] = csc_bf16_to_float(inputs);
            values[1][k] = csc_bf16_to_float(inputs >> 16);
            maximum[0]   = fmaxf(maximum[0], sums.x);
            maximum[1]   = fmaxf(maximum[1], sums.y);
        }

#if defined(__gfx936__) || defined(__gfx938__)
    if constexpr (csc_short_uses_packed_normalization<D>) {
        CscFloatPair probabilities[Win];
        CscFloatPair den = {0.f, 0.f};
#    pragma unroll
        for (int k = 0; k < Win; ++k) {
#    if __clang_major__ >= 22 && defined(__gfx938__)
            if constexpr ((D == 512 && WideCta) || D == 128)
                probabilities[k] = csc_pair_exp(CscFloatPair{logits[0][k] - maximum[0], logits[1][k] - maximum[1]});
            else
#    endif
                probabilities[k] = {expf(logits[0][k] - maximum[0]), expf(logits[1][k] - maximum[1])};
            den = csc_pair_add(den, probabilities[k]);
        }

        bool reciprocal[2] = {den[0] >= 1.f && den[0] <= Win, den[1] >= 1.f && den[1] <= Win};
#    pragma unroll
        for (int k = 0; k < Win; ++k) {
            reciprocal[0] &= probabilities[k][0] >= 0x1p-118f || probabilities[k][0] == 0.f;
            reciprocal[1] &= probabilities[k][1] >= 0x1p-118f || probabilities[k][1] == 0.f;
        }
        CscFloatPair sum = {0.f, 0.f};
        if (reciprocal[0] && reciprocal[1]) {
            const CscFloatPair inverse      = {csc_short_inverse<D>(den[0]), csc_short_inverse<D>(den[1])};
            const CscFloatPair negative_den = {-den[0], -den[1]};
#    pragma unroll
            for (int k = 0; k < Win; ++k) {
                const CscFloatPair p        = probabilities[k];
                const CscFloatPair quotient = csc_pair_mul(p, inverse);
                const CscFloatPair residual = csc_pair_fma(quotient, negative_den, p);
                const CscFloatPair fraction = csc_pair_fma(residual, inverse, quotient);
                sum = csc_pair_add(sum, csc_pair_mul(CscFloatPair{values[0][k], values[1][k]}, fraction));
            }
        } else {
#    pragma unroll
            for (int channel = 0; channel < 2; ++channel) {
                float channel_sum = 0.f;
                if (reciprocal[channel]) {
                    const float inverse = csc_short_inverse<D>(den[channel]);
#    pragma unroll
                    for (int k = 0; k < Win; ++k) {
                        const float p         = probabilities[k][channel];
                        const float quotient  = p * inverse;
                        const float residual  = csc_ffma_rn(-quotient, den[channel], p);
                        const float fraction  = csc_ffma_rn(residual, inverse, quotient);
                        channel_sum          += csc_fmul_rn(values[channel][k], fraction);
                    }
                } else {
#    pragma unroll
                    for (int k = 0; k < Win; ++k)
                        channel_sum += csc_fmul_rn(values[channel][k], probabilities[k][channel] / den[channel]);
                }
                sum[channel] = channel_sum;
            }
        }
        *destination = uint32_t(csc_float_to_bf16_rne(sum[0])) | (uint32_t(csc_float_to_bf16_rne(sum[1])) << 16);
        return;
    }
#endif

    uint32_t result = 0;
#pragma unroll
    for (int column_in_pair = 0; column_in_pair < 2; ++column_in_pair) {
        float den = 0.f;
#pragma unroll
        for (int k = 0; k < Win; ++k) {
            logits[column_in_pair][k]  = expf(logits[column_in_pair][k] - maximum[column_in_pair]);
            den                       += logits[column_in_pair][k];
        }
        bool use_reciprocal = den >= 1.f && den <= Win;
#pragma unroll
        for (int k = 0; k < Win; ++k) {
            const float p  = logits[column_in_pair][k];
            use_reciprocal = use_reciprocal && (p >= 0x1p-118f || p == 0.f);
        }
        const float inverse = use_reciprocal ? csc_short_inverse<D>(den) : 0.f;
        float sum           = 0.f;
#pragma unroll
        for (int k = 0; k < Win; ++k) {
            const float p = logits[column_in_pair][k];
            float fraction;
            if (use_reciprocal) {
                const float quotient = p * inverse;
                const float residual = csc_ffma_rn(-quotient, den, p);
                fraction             = csc_ffma_rn(residual, inverse, quotient);
            } else {
                fraction = p / den;
            }
            sum += csc_fmul_rn(values[column_in_pair][k], fraction);
        }
        result |= uint32_t(csc_float_to_bf16_rne(sum)) << (16 * column_in_pair);
    }
    *destination = result;
}

template<int Capacity, bool Backward, bool OVERLAP>
static void csc_launch_cached(hipStream_t stream, const void* kv, const void* score, const float* ape, const int* cu,
                              const int* cuc, void* out, const void* go, void* gkv, void* gs, float* gape, int nb_total,
                              int n_seq, int ratio, int d, int coff, int total_tokens) {
#define CSC_CACHED(O, FAST_RECIPROCAL)                                                         \
    hipLaunchKernelGGL((csa_compressor_cached_kernel<Capacity, Backward, O, FAST_RECIPROCAL>), \
                       dim3(nb_total, (d + 127) / 128),                                        \
                       dim3(128),                                                              \
                       0,                                                                      \
                       stream,                                                                 \
                       (const csc_bf16*)kv,                                                    \
                       (const csc_bf16*)score,                                                 \
                       ape,                                                                    \
                       cu,                                                                     \
                       cuc,                                                                    \
                       (csc_bf16*)out,                                                         \
                       (const csc_bf16*)go,                                                    \
                       (csc_bf16*)gkv,                                                         \
                       (csc_bf16*)gs,                                                          \
                       gape,                                                                   \
                       nb_total,                                                               \
                       n_seq,                                                                  \
                       ratio,                                                                  \
                       d,                                                                      \
                       coff* d,                                                                \
                       total_tokens)
    if constexpr (OVERLAP) {
        if constexpr (!Backward && (Capacity == 4 || Capacity == 8)) {
            if (ratio * 2 == Capacity && nb_total == 4096 / ratio && n_seq == 1 && (d == 128 || d == 512)) {
                const uintptr_t pointers = reinterpret_cast<uintptr_t>(kv) | reinterpret_cast<uintptr_t>(score) |
                                           reinterpret_cast<uintptr_t>(ape) | reinterpret_cast<uintptr_t>(out);
                if ((pointers & 7) == 0) {
                    const bool gfx936 = ftrain::currentDevice().arch == "gfx936";
                    const bool gfx938 = ftrain::currentDevice().arch == "gfx938";
                    if (d == 128 && (gfx936 || gfx938)) {
                        // One complete 64-lane wave owns each compressed row.
                        hipLaunchKernelGGL((csa_compressor_short_vec2<Capacity / 2, 128>),
                                           dim3(nb_total / 2),
                                           dim3(128),
                                           0,
                                           stream,
                                           static_cast<const csc_bf16*>(kv),
                                           static_cast<const csc_bf16*>(score),
                                           ape,
                                           cu,
                                           cuc,
                                           static_cast<csc_bf16*>(out),
                                           total_tokens);
                        return;
                    }
#if __clang_major__ >= 22
                    if (d == 512 && gfx938) {
                        // One CTA owns both column halves of the output row.
                        hipLaunchKernelGGL((csa_compressor_short_vec2<Capacity / 2, 512, true>),
                                           dim3(nb_total),
                                           dim3(256),
                                           0,
                                           stream,
                                           static_cast<const csc_bf16*>(kv),
                                           static_cast<const csc_bf16*>(score),
                                           ape,
                                           cu,
                                           cuc,
                                           static_cast<csc_bf16*>(out),
                                           total_tokens);
                        return;
                    }
#endif
                    if (d == 512 && (gfx936 || gfx938)) {
                        hipLaunchKernelGGL((csa_compressor_short_vec2<Capacity / 2>),
                                           dim3(nb_total, gfx936 ? 1 : 2),
                                           dim3(gfx936 ? 256 : 128),
                                           0,
                                           stream,
                                           static_cast<const csc_bf16*>(kv),
                                           static_cast<const csc_bf16*>(score),
                                           ape,
                                           cu,
                                           cuc,
                                           static_cast<csc_bf16*>(out),
                                           total_tokens);
                        return;
                    }
                }
                CSC_CACHED(true, true);
                return;
            }
        }
        CSC_CACHED(true, false);
    } else {
        CSC_CACHED(false, false);
    }
#undef CSC_CACHED
}

// Generalize the r128 cooperative algorithm to bounded window buckets.
// Comparison-only max is parallel; FP32 den/output/S sums keep k order.
template<int Capacity, int Dim, bool Backward, bool Overlap>
__global__ void __launch_bounds__(256)
    csa_compressor_tiled_kernel(const csc_bf16* __restrict__ kv, const csc_bf16* __restrict__ score,
                                const float* __restrict__ ape, const int* __restrict__ cu, const int* __restrict__ cuc,
                                csc_bf16* __restrict__ out, const csc_bf16* __restrict__ go, csc_bf16* __restrict__ gkv,
                                csc_bf16* __restrict__ gs, float* __restrict__ gape, int nb_total, int n_seq, int ratio,
                                int d, int W, int total_tokens) {
    constexpr int Groups = 256 / Dim;
    constexpr int Items  = (Capacity + Groups - 1) / Groups;
    const int lane = threadIdx.x % Dim, group = threadIdx.x / Dim;
    const int bb = blockIdx.x, j = blockIdx.y * Dim + lane;
    const bool active = j < d;
    if constexpr (Backward) {
        if (group == 0 && active)
            csc_zero_unconsumed(gkv, gs, cu, cuc, bb, nb_total, n_seq, ratio, d, Overlap ? 2 : 1, j, total_tokens);
    }
    const int nb_valid = max(0, min(nb_total, cuc[n_seq]));
    if (bb >= nb_total || (Backward && bb >= nb_valid)) return;
    const int seq       = bb < nb_valid ? csc_segment_of_block(cuc, n_seq, bb) : 0;
    const int64_t bis   = bb < nb_valid ? (int64_t)bb - cuc[seq] : 0;
    const int64_t begin = cu[seq], end = cu[seq + 1];
    const int64_t tok = begin + bis * ratio;
    const bool valid =
        cuc[seq] >= 0 && begin >= 0 && end >= begin && end <= total_tokens && tok >= begin &&
        tok + ratio <= total_tokens &&
        (bb >= nb_valid || (tok + ratio <= end && (int64_t)cuc[seq + 1] - cuc[seq] == (end - begin) / ratio));
    if (!valid) {
        if (!Backward && active && group == 0) out[(size_t)bb * d + j] = 0;
        return;
    }
    const int tok0 = (int)tok;
    const int win  = (Overlap ? 2 : 1) * ratio;
    __shared__ float temp[Capacity * Dim], part_max[Groups * Dim];
    __shared__ float den_shared[Dim], sum_shared[Dim];
    float p[Items], mx = -INFINITY;
#pragma unroll
    for (int z = 0; z < Items; ++z) {
        const int k = group + z * Groups;
        float s     = -INFINITY;
        if (active && k < win) s = csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, k, bis, Overlap).s;
        p[z] = s;
        mx   = fmaxf(mx, s);
    }
    part_max[group * Dim + lane] = mx;
    __syncthreads();
#pragma unroll
    for (int g = 0; g < Groups; ++g) mx = fmaxf(mx, part_max[g * Dim + lane]);
#pragma unroll
    for (int z = 0; z < Items; ++z) {
        const int k = group + z * Groups;
        p[z]        = active && k < win ? expf(p[z] - mx) : 0.f;
        if (k < Capacity) temp[k * Dim + lane] = p[z];
    }
    __syncthreads();
    if (group == 0) {
        float den = 0.f;
#pragma unroll 8
        for (int k = 0; k < win; ++k) den += temp[k * Dim + lane];
        den_shared[lane] = den;
    }
    __syncthreads();
    const float den = den_shared[lane];
    const float g   = Backward && active ? csc_bf16_to_float(go[(size_t)bb * d + j]) : 0.f;
#pragma unroll
    for (int z = 0; z < Items; ++z) {
        const int k = group + z * Groups;
        float u     = 0.f;
        if (active && k < win) u = csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, k, bis, Overlap).u;
        p[z] /= den;
        if (k < Capacity) temp[k * Dim + lane] = csc_fmul_rn(Backward ? csc_fmul_rn(g, u) : u, p[z]);
    }
    __syncthreads();
    if (group == 0) {
        float sum = 0.f;
#pragma unroll 8
        for (int k = 0; k < win; ++k) sum += temp[k * Dim + lane];
        if (Backward)
            sum_shared[lane] = sum;
        else if (active)
            out[(size_t)bb * d + j] = csc_float_to_bf16_rne(sum);
    }
    if constexpr (Backward) {
        __syncthreads();
        const float sum = sum_shared[lane];
        if (active) {
#pragma unroll
            for (int z = 0; z < Items; ++z) {
                const int k = group + z * Groups;
                if (k < win && !(Overlap && k < ratio && bis == 0)) {
                    const int col    = Overlap && k >= ratio ? d + j : j;
                    const int row    = Overlap && k >= ratio ? k - ratio : k;
                    const int token  = Overlap && k < ratio ? tok0 - ratio + k : tok0 + row;
                    const size_t off = (size_t)token * W + col;
                    const float dp   = csc_fmul_rn(g, csc_bf16_to_float(kv[off]));
                    const float ds   = csc_ffma_rn(p[z], -sum, csc_fmul_rn(dp, p[z]));
                    gkv[off]         = csc_float_to_bf16_rne(g * p[z]);
                    gs[off]          = csc_float_to_bf16_rne(ds);
                    atomicAdd(gape + (size_t)row * W + col, ds);
                }
            }
        }
    }
}

template<int Capacity, int Dim, bool Backward, bool OVERLAP>
static void csc_launch_tiled(hipStream_t stream, const void* kv, const void* score, const float* ape, const int* cu,
                             const int* cuc, void* out, const void* go, void* gkv, void* gs, float* gape, int nb_total,
                             int n_seq, int ratio, int d, int coff, int total_tokens) {
#define CSC_TILED(O)                                                              \
    hipLaunchKernelGGL((csa_compressor_tiled_kernel<Capacity, Dim, Backward, O>), \
                       dim3(nb_total, (d + Dim - 1) / Dim),                       \
                       dim3(256),                                                 \
                       0,                                                         \
                       stream,                                                    \
                       (const csc_bf16*)kv,                                       \
                       (const csc_bf16*)score,                                    \
                       ape,                                                       \
                       cu,                                                        \
                       cuc,                                                       \
                       (csc_bf16*)out,                                            \
                       (const csc_bf16*)go,                                       \
                       (csc_bf16*)gkv,                                            \
                       (csc_bf16*)gs,                                             \
                       gape,                                                      \
                       nb_total,                                                  \
                       n_seq,                                                     \
                       ratio,                                                     \
                       d,                                                         \
                       coff* d,                                                   \
                       total_tokens)
    if constexpr (OVERLAP) {
        CSC_TILED(true);
    } else {
        CSC_TILED(false);
    }
#undef CSC_TILED
}

// Bound LDS for arbitrarily large windows. Each slab is produced in parallel
// and consumed in increasing-k order, retaining the FP32 reduction contract.
template<bool Backward, bool Overlap>
__global__ void __launch_bounds__(256)
    csa_compressor_streamed_kernel(const csc_bf16* __restrict__ kv, const csc_bf16* __restrict__ score,
                                   const float* __restrict__ ape, const int* __restrict__ cu,
                                   const int* __restrict__ cuc, csc_bf16* __restrict__ out,
                                   const csc_bf16* __restrict__ go, csc_bf16* __restrict__ gkv,
                                   csc_bf16* __restrict__ gs, float* __restrict__ gape, int nb_total, int n_seq,
                                   int ratio, int d, int W, int total_tokens) {
    constexpr int Dim = 8, Groups = 32, Chunk = 256, Items = Chunk / Groups;
    const int lane = threadIdx.x % Dim, group = threadIdx.x / Dim;
    const int bb = blockIdx.x, j = blockIdx.y * Dim + lane;
    const bool active = j < d;
    if constexpr (Backward) {
        if (group == 0 && active)
            csc_zero_unconsumed(gkv, gs, cu, cuc, bb, nb_total, n_seq, ratio, d, Overlap ? 2 : 1, j, total_tokens);
    }
    const int nb_valid = max(0, min(nb_total, cuc[n_seq]));
    if (bb >= nb_total || (Backward && bb >= nb_valid)) return;
    const int seq       = bb < nb_valid ? csc_segment_of_block(cuc, n_seq, bb) : 0;
    const int64_t bis   = bb < nb_valid ? (int64_t)bb - cuc[seq] : 0;
    const int64_t begin = cu[seq], end = cu[seq + 1];
    const int64_t tok = begin + bis * ratio;
    const bool valid =
        cuc[seq] >= 0 && begin >= 0 && end >= begin && end <= total_tokens && tok >= begin &&
        tok + ratio <= total_tokens &&
        (bb >= nb_valid || (tok + ratio <= end && (int64_t)cuc[seq + 1] - cuc[seq] == (end - begin) / ratio));
    if (!valid) {
        if (!Backward && active && group == 0) out[(size_t)bb * d + j] = 0;
        return;
    }
    const int tok0 = (int)tok;
    const int win  = (Overlap ? 2 : 1) * ratio;
    __shared__ float temp[Chunk * Dim], part_max[Groups * Dim];
    __shared__ float den_shared[Dim], sum_shared[Dim];
    float mx = -INFINITY;
    for (int64_t k = group; k < win; k += Groups) {
        const float s =
            active ? csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, (int)k, bis, Overlap).s : -INFINITY;
        mx = fmaxf(mx, s);
    }
    part_max[group * Dim + lane] = mx;
    __syncthreads();
#pragma unroll
    for (int g = 0; g < Groups; ++g) mx = fmaxf(mx, part_max[g * Dim + lane]);
    float den = 0.f;
    for (int64_t tile = 0; tile < win; tile += Chunk) {
#pragma unroll
        for (int z = 0; z < Items; ++z) {
            const int local = group * Items + z;
            const int64_t k = tile + local;
            float s         = -INFINITY;
            if (active && k < win) s = csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, (int)k, bis, Overlap).s;
            temp[local * Dim + lane] = expf(s - mx);
        }
        __syncthreads();
        if (group == 0) {
#pragma unroll 8
            for (int k = 0; k < min((int64_t)Chunk, win - tile); ++k) den += temp[k * Dim + lane];
        }
        __syncthreads();
    }
    if (group == 0) den_shared[lane] = den;
    __syncthreads();
    den           = den_shared[lane];
    const float g = Backward && active ? csc_bf16_to_float(go[(size_t)bb * d + j]) : 0.f;
    float sum     = 0.f;
    for (int64_t tile = 0; tile < win; tile += Chunk) {
#pragma unroll
        for (int z = 0; z < Items; ++z) {
            const int local = group * Items + z;
            const int64_t k = tile + local;
            CscWin v        = {-INFINITY, 0.f, -1};
            if (active && k < win) v = csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, (int)k, bis, Overlap);
            const float p            = expf(v.s - mx) / den;
            temp[local * Dim + lane] = csc_fmul_rn(Backward ? csc_fmul_rn(g, v.u) : v.u, p);
        }
        __syncthreads();
        if (group == 0) {
#pragma unroll 8
            for (int k = 0; k < min((int64_t)Chunk, win - tile); ++k) sum += temp[k * Dim + lane];
        }
        __syncthreads();
    }
    if (group == 0) {
        if (Backward)
            sum_shared[lane] = sum;
        else if (active)
            out[(size_t)bb * d + j] = csc_float_to_bf16_rne(sum);
    }
    if constexpr (Backward) {
        __syncthreads();
        sum = sum_shared[lane];
        if (active)
            for (int64_t k = group; k < win; k += Groups) {
                const CscWin v = csc_window_elem(kv, score, ape, tok0, ratio, d, W, j, (int)k, bis, Overlap);
                if (v.off < 0) continue;
                const float p  = expf(v.s - mx) / den;
                const float dp = csc_fmul_rn(g, v.u);
                const float ds = csc_ffma_rn(p, -sum, csc_fmul_rn(dp, p));
                gkv[v.off]     = csc_float_to_bf16_rne(g * p);
                gs[v.off]      = csc_float_to_bf16_rne(ds);
                const int col  = Overlap && k >= ratio ? d + j : j;
                const int row  = Overlap && k >= ratio ? (int)(k - ratio) : (int)k;
                atomicAdd(gape + (size_t)row * W + col, ds);
            }
    }
}

// The cooperative path favors scarce output rows. Filled large-D grids
// can favor the original serial window kernel: more resident waves, no LDS.

// Experiment: fixed r128 cooperative chunks; only partials use LDS.
template<int Dim, bool Backward, bool Overlap, bool WindowMajor = false, bool FixedD512 = false>
__global__ void __launch_bounds__(256)
    csa_compressor_r128_kernel(const csc_bf16* __restrict__ kv, const csc_bf16* __restrict__ score,
                               const float* __restrict__ ape, const int* __restrict__ cu, const int* __restrict__ cuc,
                               csc_bf16* __restrict__ out, const csc_bf16* __restrict__ go, csc_bf16* __restrict__ gkv,
                               csc_bf16* __restrict__ gs, float* __restrict__ gape, int nb_total, int n_seq, int d,
                               int total_tokens) {
    constexpr int Ratio = 128, WFactor = Overlap ? 2 : 1;
    constexpr int Groups = 256 / Dim, Items = Ratio * WFactor / Groups;
    const int lane = threadIdx.x % Dim, group = threadIdx.x / Dim;
    // Adjacent forward CTAs visit adjacent dimensions of the same window.
    // Keep the backward traversal (and atomic accumulation order) unchanged.
    const int bb = WindowMajor && !Backward ? blockIdx.y : blockIdx.x;
#if defined(__gfx936__) || defined(__gfx938__)
    constexpr bool fixed_d512 = FixedD512 && WindowMajor && !Backward && !Overlap;
#else
    constexpr bool fixed_d512 = false;
#endif
    const int width = fixed_d512 ? 512 : d;
    const int j = (WindowMajor && !Backward ? blockIdx.x : blockIdx.y) * Dim + lane, W = WFactor * width;
    const bool active = fixed_d512 || j < width;
    if constexpr (Backward) {
        if (group == 0 && active)
            csc_zero_unconsumed(gkv, gs, cu, cuc, bb, nb_total, n_seq, Ratio, d, WFactor, j, total_tokens);
    }
    const int nb_valid = max(0, min(nb_total, cuc[n_seq]));
    if (bb >= nb_total || (Backward && bb >= nb_valid)) return;
    const int seq       = bb < nb_valid ? csc_segment_of_block(cuc, n_seq, bb) : 0;
    const int64_t bis   = bb < nb_valid ? (int64_t)bb - cuc[seq] : 0;
    const int64_t begin = cu[seq], end = cu[seq + 1], tok = begin + bis * Ratio;
    const bool valid =
        cuc[seq] >= 0 && begin >= 0 && end >= begin && end <= total_tokens && tok >= begin &&
        tok + Ratio <= total_tokens &&
        (bb >= nb_valid || (tok + Ratio <= end && (int64_t)cuc[seq + 1] - cuc[seq] == (end - begin) / Ratio));
    if (!valid) {
        if (!Backward && group == 0 && active) out[(size_t)bb * d + j] = 0;
        return;
    }
    const int tok0 = (int)tok;
    __shared__ float maxima[256], denoms[256], sums[256];
    float p[Items], mx = -INFINITY;
    if (fixed_d512) {
        const int first_row  = group * Items;
        const int score_base = (tok0 + first_row) * W + j;
        const int ape_base   = first_row * W + j;
#pragma unroll
        for (int first = 0; first < Items; first += 4) {
            unsigned raw_score[4];
            float bias[4];
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                const int offset = (first + item) * W;
                raw_score[item]  = score[score_base + offset];
                bias[item]       = ape[ape_base + offset];
            }
            asm volatile("" ::"v"(raw_score[0]),
                         "v"(raw_score[1]),
                         "v"(raw_score[2]),
                         "v"(raw_score[3]),
                         "v"(bias[0]),
                         "v"(bias[1]),
                         "v"(bias[2]),
                         "v"(bias[3]));
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                p[first + item] = csc_bf16_to_float(raw_score[item]) + bias[item];
                mx              = fmaxf(mx, p[first + item]);
            }
        }
    } else {
#pragma unroll
        for (int z = 0; z < Items; ++z) {
            const int k = group * Items + z;
            p[z]        = active ? csc_window_elem(kv, score, ape, tok0, Ratio, d, W, j, k, bis, Overlap).s : -INFINITY;
            mx          = fmaxf(mx, p[z]);
        }
    }
    maxima[threadIdx.x] = mx;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < Groups; ++q) mx = fmaxf(mx, maxima[q * Dim + lane]);
    float den = 0.f;
#pragma unroll
    for (int z = 0; z < Items; ++z) {
        const float delta = p[z] - mx;
        // Native exp flushes FP32 subnormals on gfx938. Keep precise tails,
        // including large-KV cases where a tiny probability has a visible result.
        p[z]  = (delta > -80.f || delta == -INFINITY) ? __expf(delta) : expf(delta);
        den  += p[z];
    }
    denoms[threadIdx.x] = den;
    __syncthreads();
    den = 0.f;
#pragma unroll
    for (int q = 0; q < Groups; ++q) den += denoms[q * Dim + lane];
    const float inv_den = (WindowMajor && !Backward) ? 1.f / den : 0.f;
    const float g       = Backward && active ? csc_bf16_to_float(go[(size_t)bb * d + j]) : 0.f;
    float sum           = 0.f;
#pragma unroll
    for (int z = 0; z < Items; ++z) {
        const int k = group * Items + z;
        if constexpr (WindowMajor && !Backward) {
            // Refine the shared reciprocal for normal-range quotients.
            if (p[z] >= 0x1p-118f && den >= 1.f && den <= Ratio * WFactor) {
                const float quotient = p[z] * inv_den;
                const float residual = csc_ffma_rn(-quotient, den, p[z]);
                p[z]                 = csc_ffma_rn(residual, inv_den, quotient);
            } else {
                p[z] /= den;
            }
        } else {
            p[z] /= den;
        }
        const float u  = active ? csc_window_elem(kv, score, ape, tok0, Ratio, d, W, j, k, bis, Overlap).u : 0.f;
        sum           += csc_fmul_rn(Backward ? csc_fmul_rn(g, u) : u, p[z]);
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    sum = 0.f;
#pragma unroll
    for (int q = 0; q < Groups; ++q) sum += sums[q * Dim + lane];
    if constexpr (Backward) {
        if (active) {
#pragma unroll
            for (int z = 0; z < Items; ++z) {
                const int k = group * Items + z;
                if (!(Overlap && k < Ratio && bis == 0)) {
                    const CscWin v = csc_window_elem(kv, score, ape, tok0, Ratio, d, W, j, k, bis, Overlap);
                    const float dp = csc_fmul_rn(g, v.u);
                    const float ds = csc_ffma_rn(p[z], -sum, csc_fmul_rn(dp, p[z]));
                    gkv[v.off]     = csc_float_to_bf16_rne(g * p[z]);
                    gs[v.off]      = csc_float_to_bf16_rne(ds);
                    const int col  = Overlap && k >= Ratio ? d + j : j;
                    atomicAdd(gape + (size_t)(k % Ratio) * W + col, ds);
                }
            }
        }
    } else if (group == 0 && active)
        out[(size_t)bb * d + j] = csc_float_to_bf16_rne(sum);
}

template<int Dim, bool Backward, bool WindowMajor, bool OVERLAP>
static void csc_launch_r128_dim(hipStream_t stream, const void* kv, const void* score, const float* ape, const int* cu,
                                const int* cuc, void* out, const void* go, void* gkv, void* gs, float* gape,
                                int nb_total, int n_seq, int d, int coff, int total_tokens) {
    const dim3 grid =
        WindowMajor && !Backward ? dim3((d + Dim - 1) / Dim, nb_total) : dim3(nb_total, (d + Dim - 1) / Dim);
#define CSC_R128(O)                                                                 \
    hipLaunchKernelGGL((csa_compressor_r128_kernel<Dim, Backward, O, WindowMajor>), \
                       grid,                                                        \
                       dim3(256),                                                   \
                       0,                                                           \
                       stream,                                                      \
                       (const csc_bf16*)kv,                                         \
                       (const csc_bf16*)score,                                      \
                       ape,                                                         \
                       cu,                                                          \
                       cuc,                                                         \
                       (csc_bf16*)out,                                              \
                       (const csc_bf16*)go,                                         \
                       (csc_bf16*)gkv,                                              \
                       (csc_bf16*)gs,                                               \
                       gape,                                                        \
                       nb_total,                                                    \
                       n_seq,                                                       \
                       d,                                                           \
                       total_tokens)
    if constexpr (OVERLAP) {
        CSC_R128(true);
    } else {
        CSC_R128(false);
    }
#undef CSC_R128
}

// The wider backward tile avoids excessive CTA/atomic pressure on filled D512 grids.

// Coarsen independent output rows, retaining the per-row arithmetic exactly.
template<int Ratio, bool Overlap, int Rows>
__global__ void __launch_bounds__(128)
    csa_compressor_short_bwd_kernel(const csc_bf16* __restrict__ kv, const csc_bf16* __restrict__ score,
                                    const float* __restrict__ ape, const int* __restrict__ cu,
                                    const int* __restrict__ cuc, const csc_bf16* __restrict__ go,
                                    csc_bf16* __restrict__ gkv, csc_bf16* __restrict__ gs, float* __restrict__ gape,
                                    int nb_total, int n_seq, int d, int total_tokens) {
    constexpr int Win = Ratio * (Overlap ? 2 : 1);
    const int j = blockIdx.y * 128 + threadIdx.x, W = (Overlap ? 2 : 1) * d;
    if (j >= d) return;
    float da[Win]      = {};
    const int nb_valid = max(0, min(nb_total, cuc[n_seq]));
#pragma unroll 1
    for (int rr = 0; rr < Rows; ++rr) {
        const int bb = blockIdx.x * Rows + rr;
        if (bb >= nb_total) break;
        csc_zero_unconsumed(gkv, gs, cu, cuc, bb, nb_total, n_seq, Ratio, d, Overlap ? 2 : 1, j, total_tokens);
        if (bb >= nb_valid) continue;
        const int seq       = csc_segment_of_block(cuc, n_seq, bb);
        const int64_t bis   = (int64_t)bb - cuc[seq];
        const int64_t begin = cu[seq], end = cu[seq + 1], tok = begin + bis * Ratio;
        const bool valid = cuc[seq] >= 0 && begin >= 0 && end >= begin && end <= total_tokens && tok >= begin &&
                           tok + Ratio <= end && (int64_t)cuc[seq + 1] - cuc[seq] == (end - begin) / Ratio;
        if (!valid) continue;
        const int tok0 = (int)tok;
        float p[Win], u[Win], mx = -INFINITY;
#pragma unroll
        for (int k = 0; k < Win; ++k) {
            const CscWin v = csc_window_elem(kv, score, ape, tok0, Ratio, d, W, j, k, bis, Overlap);
            p[k]           = v.s;
            u[k]           = v.u;
            mx             = fmaxf(mx, v.s);
        }
        float den = 0.f;
#pragma unroll
        for (int k = 0; k < Win; ++k) {
            p[k]  = expf(p[k] - mx);
            den  += p[k];
        }
        if (d == 1) {
            float terms[Win];
#pragma unroll
            for (int k = 0; k < Win; ++k) terms[k] = p[k];
            den = csc_contiguous_sum(terms);
        }
        const float g = csc_bf16_to_float(go[(size_t)bb * d + j]);
        float sum     = 0.f, terms[Win];
#pragma unroll
        for (int k = 0; k < Win; ++k) {
            p[k]     /= den;
            terms[k]  = csc_fmul_rn(csc_fmul_rn(g, u[k]), p[k]);
            sum      += terms[k];
        }
        if (d == 1) sum = csc_contiguous_sum(terms);
#pragma unroll
        for (int k = 0; k < Win; ++k) {
            if (!(Overlap && k < Ratio && bis == 0)) {
                const int col = Overlap && k >= Ratio ? d + j : j;
                const int row = k % Ratio, token = Overlap && k < Ratio ? tok0 - Ratio + k : tok0 + row;
                const size_t off  = (size_t)token * W + col;
                const float ds    = csc_ffma_rn(p[k], -sum, csc_fmul_rn(csc_fmul_rn(g, u[k]), p[k]));
                gkv[off]          = csc_float_to_bf16_rne(g * p[k]);
                gs[off]           = csc_float_to_bf16_rne(ds);
                da[k]            += ds;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < Win; ++k) {
        const int col = Overlap && k >= Ratio ? d + j : j;
        atomicAdd(gape + (size_t)(k % Ratio) * W + col, da[k]);
    }
}

}  // namespace

namespace ftrain {
namespace dsa {

template<class Implementation, int CAPACITY, int DIM, bool OVERLAP>
bool launchBf16CSACompressorFwd(hipStream_t stream, const void* kv, const void* score, const float* ape,
                                const int* cu_seqlens, const int* cu_seqlens_comp, void* compressed, int total_comp,
                                int num_sequences, int ratio, int head_dim, int coff, int total_tokens) {
    const int width = coff * head_dim;
    const dim3 grid(total_comp, (head_dim + 255) / 256);
    if constexpr (Implementation::kSerial) {
        hipLaunchKernelGGL(csa_compressor_fwd_kernel,
                           grid,
                           256,
                           0,
                           stream,
                           (const csc_bf16*)kv,
                           (const csc_bf16*)score,
                           ape,
                           cu_seqlens,
                           cu_seqlens_comp,
                           (csc_bf16*)compressed,
                           total_comp,
                           num_sequences,
                           ratio,
                           head_dim,
                           coff,
                           width,
                           total_tokens);
    } else if constexpr (Implementation::kCached) {
        csc_launch_cached<CAPACITY, false, OVERLAP>(stream,
                                                    kv,
                                                    score,
                                                    ape,
                                                    cu_seqlens,
                                                    cu_seqlens_comp,
                                                    compressed,
                                                    nullptr,
                                                    nullptr,
                                                    nullptr,
                                                    nullptr,
                                                    total_comp,
                                                    num_sequences,
                                                    ratio,
                                                    head_dim,
                                                    coff,
                                                    total_tokens);
    } else if constexpr (Implementation::kTiled) {
        csc_launch_tiled<CAPACITY, DIM, false, OVERLAP>(stream,
                                                        kv,
                                                        score,
                                                        ape,
                                                        cu_seqlens,
                                                        cu_seqlens_comp,
                                                        compressed,
                                                        nullptr,
                                                        nullptr,
                                                        nullptr,
                                                        nullptr,
                                                        total_comp,
                                                        num_sequences,
                                                        ratio,
                                                        head_dim,
                                                        coff,
                                                        total_tokens);
    } else if constexpr (Implementation::kR128) {
        csc_launch_r128_dim<16, false, false, OVERLAP>(stream,
                                                       kv,
                                                       score,
                                                       ape,
                                                       cu_seqlens,
                                                       cu_seqlens_comp,
                                                       compressed,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       nullptr,
                                                       total_comp,
                                                       num_sequences,
                                                       head_dim,
                                                       coff,
                                                       total_tokens);
    } else if constexpr (Implementation::kR128WindowMajor) {
        if constexpr (!OVERLAP) {
            if (head_dim == 512) {
                hipLaunchKernelGGL((csa_compressor_r128_kernel<16, false, false, true, true>),
                                   dim3(512 / 16, total_comp),
                                   256,
                                   0,
                                   stream,
                                   (const csc_bf16*)kv,
                                   (const csc_bf16*)score,
                                   ape,
                                   cu_seqlens,
                                   cu_seqlens_comp,
                                   (csc_bf16*)compressed,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   nullptr,
                                   total_comp,
                                   num_sequences,
                                   head_dim,
                                   total_tokens);
            } else {
                csc_launch_r128_dim<16, false, true, false>(stream,
                                                            kv,
                                                            score,
                                                            ape,
                                                            cu_seqlens,
                                                            cu_seqlens_comp,
                                                            compressed,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            nullptr,
                                                            total_comp,
                                                            num_sequences,
                                                            head_dim,
                                                            coff,
                                                            total_tokens);
            }
        } else {
            csc_launch_r128_dim<16, false, true, OVERLAP>(stream,
                                                          kv,
                                                          score,
                                                          ape,
                                                          cu_seqlens,
                                                          cu_seqlens_comp,
                                                          compressed,
                                                          nullptr,
                                                          nullptr,
                                                          nullptr,
                                                          nullptr,
                                                          total_comp,
                                                          num_sequences,
                                                          head_dim,
                                                          coff,
                                                          total_tokens);
        }
    }
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        FTRAIN_THROW(FTRAIN_STATUS_INTERNAL_ERROR, "CSA launch failed: %s", hipGetErrorString(status));
    }
    return true;
}

// Explicit fixed launch instances used by the C++ configuration code.
#define FTRAIN_INSTANTIATE_LAUNCH(Implementation, CAPACITY, DIM, OVERLAP)                                        \
    template bool launchBf16CSACompressorFwd<Implementation, CAPACITY, DIM, OVERLAP>(hipStream_t stream,         \
                                                                                     const void* kv,             \
                                                                                     const void* score,          \
                                                                                     const float* ape,           \
                                                                                     const int* cu_seqlens,      \
                                                                                     const int* cu_seqlens_comp, \
                                                                                     void* compressed,           \
                                                                                     int total_comp,             \
                                                                                     int num_sequences,          \
                                                                                     int ratio,                  \
                                                                                     int head_dim,               \
                                                                                     int coff,                   \
                                                                                     int total_tokens);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwd, 1, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwd, 1, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCached, 4, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCached, 4, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity16, 16, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity16, 16, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity32, 32, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity32, 32, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity64, 64, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity64, 64, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity2, 2, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity2, 2, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity8, 8, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdCachedCapacity8, 8, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdR128, 1, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdR128, 1, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdR128WindowMajor, 1, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdR128WindowMajor, 1, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiled, 64, 32, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiled, 64, 32, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity128, 128, 32, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity128, 128, 32, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity160, 160, 32, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity160, 160, 32, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity256, 256, 32, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity256, 256, 32, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity256Dim16, 256, 16, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity256Dim16, 256, 16, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity256Dim4, 256, 4, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity256Dim4, 256, 4, true);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity256Dim8, 256, 8, false);
FTRAIN_INSTANTIATE_LAUNCH(Bf16CSACompressorFwdTiledCapacity256Dim8, 256, 8, true);
#undef FTRAIN_INSTANTIATE_LAUNCH

}  // namespace dsa
}  // namespace ftrain
