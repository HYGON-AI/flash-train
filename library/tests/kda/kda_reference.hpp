// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TESTS_KDA_KDA_REFERENCE_HPP_
#define FLASH_TRAIN_TESTS_KDA_KDA_REFERENCE_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "device.hpp"
#include "numerics.hpp"

namespace ftrain_test {
namespace kda {

// T packed tokens over H heads, the state [K, V]; cu splits the rows into sequences, empty for one. Chunks
// are 64 rows each, and every sequence starts on a chunk of its own.
struct Shape final {
    std::uint32_t t, h, k, v;
    std::vector<std::int32_t> cu;
};

// The switches of one call.
struct Options final {
    bool gate       = false;  // the raw gate activated inside
    bool l2norm     = true;   // q and k l2-normalized inside
    bool with_h0    = false;  // an initial state
    bool with_final = false;
    bool save_qkn   = false;  // the normalized q and k saved
    bool save_h     = false;  // the recurrent state saved (K = V = 128)
    bool keep_state = false;
    int cp_phase    = 0;
};

// The inputs of one call as the device reads them: q, k, v and d_out in the dtype, the log decay and beta in
// FP32 or the raw gate in bf16 with the gate's parameters, the states in FP32. draw() puts every value on a
// power-of-two grid, which every dtype holds exactly, so the references read the same numbers the kernels do.
struct Inputs final {
    std::vector<float> q, k, v, dout;
    std::vector<float> g;               // (T, H, K)
    std::vector<float> beta;            // (T, H)
    std::vector<float> a_log, dt_bias;  // (H), (H, K), with the gate
    std::vector<float> h0, dht;         // (N, H, K, V), when the call has them
    float scale       = 0.125F;
    float lower_bound = -1.0F;
    bool l2norm       = true;  // the reference normalizes q and k as the call does
    // The normalized rows as a forward wrote them, in bf16: with them set, the backward's reference reads
    // these instead of its own rounding of q and k.
    std::vector<std::uint8_t> qn_bytes, kn_bytes;
};

inline std::size_t rowAt(const Shape& s, std::size_t t, std::size_t h, std::size_t i) {
    return (t * s.h + h) * s.k + i;
}
inline std::size_t vAt(const Shape& s, std::size_t t, std::size_t h, std::size_t j) { return (t * s.h + h) * s.v + j; }
inline std::size_t betaAt(const Shape& s, std::size_t t, std::size_t h) { return t * s.h + h; }
inline std::size_t scoreAt(const Shape& s, std::size_t t, std::size_t h, std::size_t j) {
    return (t * s.h + h) * 64 + j;
}
inline std::size_t stateAt(const Shape& s, std::size_t n, std::size_t h, std::size_t i, std::size_t j) {
    return ((n * s.h + h) * s.k + i) * s.v + j;
}

inline int seqs(const Shape& s) { return s.cu.empty() ? 1 : static_cast<int>(s.cu.size()) - 1; }

// One used chunk of the packed stream: its first token, its count and its sequence.
struct Chunk final {
    std::int64_t first, count, sequence;
};

// Every used chunk in order: every sequence starts on a chunk of its own.
inline std::vector<Chunk> chunks(const Shape& s) {
    std::vector<Chunk> out;
    for (int n = 0; n < seqs(s); ++n) {
        const std::int64_t begin = s.cu.empty() ? 0 : s.cu[static_cast<std::size_t>(n)];
        const std::int64_t end = s.cu.empty() ? static_cast<std::int64_t>(s.t) : s.cu[static_cast<std::size_t>(n) + 1];
        for (std::int64_t first = begin; first < end; first += 64) {
            out.push_back({first, std::min<std::int64_t>(64, end - first), n});
        }
    }
    return out;
}

// ftrainKdaChunks: the chunk capacity of the packed stream, past the used chunks the slack that no
// implementation writes.
inline std::int64_t chunkCount(const Shape& s) {
    return (!s.cu.empty() || s.t % 64 != 0) ? (static_cast<std::int64_t>(s.t) + 63) / 64 + seqs(s)
                                            : static_cast<std::int64_t>(s.t) / 64;
}

// The inputs of the shape: small q, k and v, a log decay in [-0.75, -0.25] or a raw gate in [-0.5, 0.5],
// beta in [0, 1], small states. Each case draws from its own xorshift stream, so a case's inputs do not
// depend on the cases before it.
inline Inputs draw(const Shape& s, FTrainDataType type, const Options& o, bool with_dht, std::uint32_t seed) {
    std::uint32_t state = seed;
    const auto next     = [&state] {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(static_cast<int>(state % 256U) - 128) / 128.0F;
    };
    const auto filled = [&next](std::size_t count, float factor, float shift) {
        std::vector<float> values(count);
        for (float& value : values) { value = next() * factor + shift; }
        return values;
    };
    Inputs in;
    const std::size_t rows    = static_cast<std::size_t>(s.t) * s.h * s.k;
    const std::size_t columns = static_cast<std::size_t>(s.t) * s.h * s.v;
    const std::size_t tokens  = static_cast<std::size_t>(s.t) * s.h;
    in.q                      = filled(rows, 0.25F, 0.0F);
    in.k                      = filled(rows, 0.25F, 0.0F);
    in.v                      = filled(columns, 0.5F, 0.0F);
    in.dout                   = filled(columns, 0.5F, 0.0F);
    in.g                      = o.gate ? filled(rows, 0.5F, 0.0F) : filled(rows, 0.25F, -0.5F);
    in.beta                   = filled(tokens, 0.5F, 0.5F);
    if (o.gate) {
        in.a_log   = filled(s.h, 0.5F, 0.0F);
        in.dt_bias = filled(static_cast<std::size_t>(s.h) * s.k, 0.25F, 0.0F);
    }
    if (o.with_h0) { in.h0 = filled(static_cast<std::size_t>(seqs(s)) * s.h * s.k * s.v, 0.25F, 0.0F); }
    if (with_dht) { in.dht = filled(static_cast<std::size_t>(seqs(s)) * s.h * s.k * s.v, 0.25F, 0.0F); }
    in.l2norm = o.l2norm;
    // The storage's own values, as the device reads them: a formality on the grids draw() uses.
    roundToStorage(in.q, type);
    roundToStorage(in.k, type);
    roundToStorage(in.v, type);
    roundToStorage(in.dout, type);
    if (o.gate) { roundToStorage(in.g, FTRAIN_DATA_TYPE_BF16); }
    return in;
}

// The identity as the K x K start of the transition matrix, in place of the drawn initial state: the phases
// that carry the transition matrix start it from the identity when the call has an initial state.
inline void identityH0(Inputs& in, const Shape& s) {
    in.h0.assign(static_cast<std::size_t>(seqs(s)) * s.h * s.k * s.v, 0.0F);
    for (int n = 0; n < seqs(s); ++n) {
        for (std::size_t h = 0; h < s.h; ++h) {
            for (std::size_t i = 0; i < s.k; ++i) { in.h0[stateAt(s, static_cast<std::size_t>(n), h, i, i)] = 1.0F; }
        }
    }
}

// ---- The references, in double, each over one (sequence, head) at a time.

// One bf16 element of a saved normalized row, as the forward wrote it.
inline double savedAt(const std::vector<std::uint8_t>& bytes, std::size_t index) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, bytes.data() + index * sizeof(bits), sizeof(bits));
    return decode16(bits, FTRAIN_DATA_TYPE_BF16);
}

// The row as the recurrence reads it: x itself when the call does not normalize, else x / sqrt(sum of
// squares + 1e-6), the sum over the dtype's values. rounded takes the bf16-rounded value the forward saves
// as qn / kn: the forward's own bytes when the inputs carry them, else the reference's rounding of them.
inline double normalized(const Shape& s, const Inputs& in, std::size_t t, std::size_t h, std::size_t i, bool key,
                         bool rounded) {
    const std::vector<float>& x = key ? in.k : in.q;
    if (!in.l2norm) { return static_cast<double>(x[rowAt(s, t, h, i)]); }
    if (rounded) {
        const std::vector<std::uint8_t>& saved = key ? in.kn_bytes : in.qn_bytes;
        if (!saved.empty()) { return savedAt(saved, rowAt(s, t, h, i)); }
    }
    double squares = 0.0;
    for (std::size_t c = 0; c < s.k; ++c) { squares += std::pow(static_cast<double>(x[rowAt(s, t, h, c)]), 2); }
    const double value = static_cast<double>(x[rowAt(s, t, h, i)]) / std::sqrt(squares + 1e-6);
    if (!rounded) { return value; }
    return roundToStorage(static_cast<float>(value), FTRAIN_DATA_TYPE_BF16);
}

// The call's decay per channel: the per-token log decay itself, or the raw gate through
// lower_bound * sigmoid(exp(a_log) * (g + dt_bias)).
inline double activated(const Shape& s, const Inputs& in, const Options& o, std::size_t t, std::size_t h,
                        std::size_t i) {
    const double g = in.g[rowAt(s, t, h, i)];
    if (!o.gate) { return g; }
    const double z = std::exp(in.a_log[h]) * (g + in.dt_bias[h * s.k + i]);
    return in.lower_bound / (1.0 + std::exp(-z));
}

inline double decayOf(const Shape& s, const Inputs& in, const Options& o, std::size_t t, std::size_t h, std::size_t i) {
    return std::exp(activated(s, in, o, t, h, i));
}

// One step of the recurrence on a [K, V] state: the decay per row, the prediction, the correction towards
// v by beta, the output; hands back the correction's residual and the output's row when asked for.
inline void step(const Shape& s, const Inputs& in, const Options& o, std::size_t t, std::size_t h, bool rounded,
                 std::vector<double>& state, bool value, std::vector<double>* residual, std::vector<double>* output) {
    const std::size_t kv = static_cast<std::size_t>(s.k) * s.v;
    std::vector<double> decayed(kv);
    for (std::size_t i = 0; i < s.k; ++i) {
        const double decay = decayOf(s, in, o, t, h, i);
        for (std::size_t j = 0; j < s.v; ++j) { decayed[i * s.v + j] = state[i * s.v + j] * decay; }
    }
    const double beta = in.beta[betaAt(s, t, h)];
    std::vector<double> res(s.v);
    for (std::size_t j = 0; j < s.v; ++j) {
        double prediction = 0.0;
        for (std::size_t i = 0; i < s.k; ++i) {
            prediction += normalized(s, in, t, h, i, true, rounded) * decayed[i * s.v + j];
        }
        res[j] = (value ? in.v[vAt(s, t, h, j)] : 0.0) - prediction;
        for (std::size_t i = 0; i < s.k; ++i) {
            state[i * s.v + j] = decayed[i * s.v + j] + beta * normalized(s, in, t, h, i, true, rounded) * res[j];
        }
    }
    if (residual != nullptr) { *residual = res; }
    if (output != nullptr) {
        output->assign(s.v, 0.0);
        for (std::size_t j = 0; j < s.v; ++j) {
            for (std::size_t i = 0; i < s.k; ++i) {
                (*output)[j] += normalized(s, in, t, h, i, false, rounded) * state[i * s.v + j];
            }
            (*output)[j] *= in.scale;
        }
    }
}

// The forward's outputs, every one the call may produce; the ones it does not stay empty.
struct Forward final {
    std::vector<double> out;         // (T, H, V)
    std::vector<double> final;       // (N, H, K, V)
    std::vector<double> matrix;      // (N, H, K, K), the phases 2 and 6 carry
    std::vector<double> qn, kn;      // (T, H, K), the normalized rows
    std::vector<double> qrst, krst;  // (T, H)
    std::vector<double> h;           // (H, chunks, K, V), the states entering the chunks
    std::vector<double> state;       // (H, chunks, K * V + 128 * V): the chunk's states, updates and outputs
    std::vector<double> aqk, akk;    // (T, H, 64)
};

// KDA forward: the token recurrence over each (sequence, head), with the chunk starts recorded for h and
// state, and the normalized rows and their factors. Phase 6's summary starts from zero, the other phases
// from h0 when the call has it. rounded takes the bf16 qn / kn the forward saved as the normalized rows.
inline Forward forward(const Shape& s, const Inputs& in, const Options& o, bool rounded = false) {
    Forward ref;
    const std::size_t rows     = static_cast<std::size_t>(s.t) * s.h * s.k;
    const std::size_t columns  = static_cast<std::size_t>(s.t) * s.h * s.v;
    const std::size_t tokens   = static_cast<std::size_t>(s.t) * s.h;
    const std::size_t kv       = static_cast<std::size_t>(s.k) * s.v;
    const std::size_t capacity = static_cast<std::size_t>(chunkCount(s));
    // o in the phases 0 and 3; the final state in 0, 1, 3 and 6; the transition matrix in 2 and 6.
    const bool write_o     = o.cp_phase == 0 || o.cp_phase == 3;
    const bool recurrence  = o.cp_phase != 4 && o.cp_phase != 2;
    const bool want_final  = o.with_final && (o.cp_phase == 0 || o.cp_phase == 1 || o.cp_phase == 3 || o.cp_phase == 6);
    const bool want_matrix = o.with_final && (o.cp_phase == 2 || o.cp_phase == 6);
    ref.out.assign(write_o ? columns : 0, 0.0);
    ref.final.assign(want_final ? static_cast<std::size_t>(seqs(s)) * s.h * kv : 0, 0.0);
    ref.matrix.assign(want_matrix ? static_cast<std::size_t>(seqs(s)) * s.h * s.k * s.k : 0, 0.0);
    ref.qrst.assign(tokens, 0.0);
    ref.krst.assign(tokens, 0.0);
    if (o.save_qkn) {
        ref.qn.assign(rows, 0.0);
        ref.kn.assign(rows, 0.0);
    }
    if (o.save_h) { ref.h.assign(static_cast<std::size_t>(s.h) * capacity * kv, 0.0); }
    if (o.keep_state) {
        ref.state.assign(static_cast<std::size_t>(s.h) * capacity * (kv + 128 * static_cast<std::size_t>(s.v)), 0.0);
    }
    ref.aqk.assign(tokens * 64, 0.0);
    ref.akk.assign(tokens * 64, 0.0);
    // The l2 factors and the normalized rows.
    for (std::size_t t = 0; t < s.t; ++t) {
        for (std::size_t h = 0; h < s.h; ++h) {
            if (!o.l2norm) { continue; }
            double qs = 0.0, ks = 0.0;
            for (std::size_t i = 0; i < s.k; ++i) {
                qs += std::pow(in.q[rowAt(s, t, h, i)], 2);
                ks += std::pow(in.k[rowAt(s, t, h, i)], 2);
            }
            ref.qrst[betaAt(s, t, h)] = 1.0 / std::sqrt(qs + 1e-6);
            ref.krst[betaAt(s, t, h)] = 1.0 / std::sqrt(ks + 1e-6);
            if (o.save_qkn) {
                for (std::size_t i = 0; i < s.k; ++i) {
                    ref.qn[rowAt(s, t, h, i)] = normalized(s, in, t, h, i, false, true);
                    ref.kn[rowAt(s, t, h, i)] = normalized(s, in, t, h, i, true, true);
                }
            }
        }
    }
    // The recurrence over every (sequence, head).
    if (recurrence) {
        const std::vector<Chunk> table = chunks(s);
        for (int n = 0; n < seqs(s); ++n) {
            const std::int64_t begin = s.cu.empty() ? 0 : s.cu[static_cast<std::size_t>(n)];
            const std::int64_t end =
                s.cu.empty() ? static_cast<std::int64_t>(s.t) : s.cu[static_cast<std::size_t>(n) + 1];
            for (std::size_t h = 0; h < s.h; ++h) {
                std::vector<double> state(kv, 0.0);
                if (o.with_h0 && o.cp_phase != 6) {
                    for (std::size_t i = 0; i < kv; ++i) {
                        state[i] = in.h0[stateAt(s, static_cast<std::size_t>(n), h, i / s.v, i % s.v)];
                    }
                }
                for (std::int64_t t = begin; t < end; ++t) {
                    const std::size_t in_chunk = static_cast<std::size_t>((t - begin) % 64);
                    // The chunk's index in the packed stream.
                    std::int64_t chunk = 0;
                    for (const Chunk& c : table) {
                        if (c.sequence == n && c.first <= t && t < c.first + c.count) { break; }
                        ++chunk;
                    }
                    if ((o.save_h || o.keep_state) && in_chunk == 0) {
                        const std::size_t at = (h * capacity + static_cast<std::size_t>(chunk)) * kv;
                        for (std::size_t i = 0; i < kv; ++i) {
                            if (o.save_h) { ref.h[at + i] = state[i]; }
                            if (o.keep_state) {
                                ref.state[(h * capacity + static_cast<std::size_t>(chunk)) *
                                              (kv + 128 * static_cast<std::size_t>(s.v)) +
                                          i] = state[i];
                            }
                        }
                    }
                    std::vector<double> residual, output;
                    step(s, in, o, static_cast<std::size_t>(t), h, rounded, state, true, &residual, &output);
                    if (write_o) {
                        for (std::size_t j = 0; j < s.v; ++j) {
                            ref.out[vAt(s, static_cast<std::size_t>(t), h, j)] = output[j];
                        }
                    }
                    if (o.keep_state) {
                        const std::size_t base = (h * capacity + static_cast<std::size_t>(chunk)) *
                                                 (kv + 128 * static_cast<std::size_t>(s.v));
                        const double beta = in.beta[betaAt(s, static_cast<std::size_t>(t), h)];
                        for (std::size_t j = 0; j < s.v; ++j) {
                            ref.state[base + kv + in_chunk * s.v + j] = beta * residual[j];
                            ref.state[base + kv + 64 * static_cast<std::size_t>(s.v) + in_chunk * s.v + j] = output[j];
                        }
                    }
                }
                if (ref.final.size() == static_cast<std::size_t>(seqs(s)) * s.h * kv) {
                    for (std::size_t i = 0; i < kv; ++i) {
                        ref.final[stateAt(s, static_cast<std::size_t>(n), h, i / s.v, i % s.v)] = state[i];
                    }
                }
            }
        }
    }
    // The transition matrix: the recurrence with the value term zeroed, from h0 or zero.
    if (!ref.matrix.empty()) {
        for (int n = 0; n < seqs(s); ++n) {
            const std::int64_t begin = s.cu.empty() ? 0 : s.cu[static_cast<std::size_t>(n)];
            const std::int64_t end =
                s.cu.empty() ? static_cast<std::int64_t>(s.t) : s.cu[static_cast<std::size_t>(n) + 1];
            for (std::size_t h = 0; h < s.h; ++h) {
                std::vector<double> state(static_cast<std::size_t>(s.k) * s.k, 0.0);
                if (o.with_h0 && s.k == s.v) {
                    for (std::size_t i = 0; i < static_cast<std::size_t>(s.k) * s.k; ++i) {
                        state[i] = in.h0[stateAt(s, static_cast<std::size_t>(n), h, i / s.k, i % s.k)];
                    }
                }
                const Shape square{s.t, s.h, s.k, s.k, s.cu};
                for (std::int64_t t = begin; t < end; ++t) {
                    step(square, in, o, static_cast<std::size_t>(t), h, rounded, state, false, nullptr, nullptr);
                }
                for (std::size_t i = 0; i < static_cast<std::size_t>(s.k) * s.k; ++i) {
                    ref.matrix[stateAt(square, static_cast<std::size_t>(n), h, i / s.k, i % s.k)] = state[i];
                }
            }
        }
    }
    // The chunk scores.
    for (const Chunk& c : chunks(s)) {
        for (std::size_t h = 0; h < s.h; ++h) {
            const std::size_t n = static_cast<std::size_t>(c.count);
            std::vector<double> cumulative(n * s.k, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t channel = 0; channel < s.k; ++channel) {
                    cumulative[i * s.k + channel] =
                        activated(s, in, o, static_cast<std::size_t>(c.first + i), h, channel) +
                        (i > 0 ? cumulative[(i - 1) * s.k + channel] : 0.0);
                }
            }
            std::vector<double> inverse(n * n, 0.0), raw(n * n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j <= i; ++j) {
                    double score_q = 0.0, score_k = 0.0;
                    for (std::size_t channel = 0; channel < s.k; ++channel) {
                        const double decay = std::exp(cumulative[i * s.k + channel] - cumulative[j * s.k + channel]);
                        score_q +=
                            normalized(s, in, static_cast<std::size_t>(c.first + i), h, channel, false, rounded) *
                            normalized(s, in, static_cast<std::size_t>(c.first + j), h, channel, true, rounded) * decay;
                        score_k += normalized(s, in, static_cast<std::size_t>(c.first + i), h, channel, true, rounded) *
                                   normalized(s, in, static_cast<std::size_t>(c.first + j), h, channel, true, rounded) *
                                   decay;
                    }
                    ref.aqk[scoreAt(s, static_cast<std::size_t>(c.first + i), h, j)] = in.scale * score_q;
                    if (j < i) {
                        raw[i * n + j] = in.beta[betaAt(s, static_cast<std::size_t>(c.first + i), h)] * score_k;
                    }
                }
            }
            // The inverse of I + raw: forward substitution down each column.
            for (std::size_t j = 0; j < n; ++j) {
                inverse[j * n + j] = 1.0;
                for (std::size_t i = j + 1; i < n; ++i) {
                    double sum = 0.0;
                    for (std::size_t m = j; m < i; ++m) { sum += raw[i * n + m] * inverse[m * n + j]; }
                    inverse[i * n + j] = -sum;
                }
                for (std::size_t i = 0; i < n; ++i) {
                    ref.akk[scoreAt(s, static_cast<std::size_t>(c.first + i), h, j)] = inverse[i * n + j];
                }
            }
        }
    }
    return ref;
}

// One backward's gradients.
struct Gradients final {
    std::vector<double> dq, dk, dv, dg, dbeta, da_log, ddt_bias, dh0;
};

// KDA backward: the adjoint of forward() over the normalized rows and the activated gate, the decayed state
// and the residual of every step kept from a sweep ahead, then the sweep back with the gradient of the
// state; the l2 normalization's and the gate's adjoints at the end. rounded takes the bf16 qn / kn the
// forward saved as the normalized rows, the backward's position when it has no q and k.
inline Gradients backward(const Shape& s, const Inputs& in, const Options& o, bool rounded, bool want_dh0) {
    Gradients ref;
    const std::size_t rows    = static_cast<std::size_t>(s.t) * s.h * s.k;
    const std::size_t columns = static_cast<std::size_t>(s.t) * s.h * s.v;
    const std::size_t tokens  = static_cast<std::size_t>(s.t) * s.h;
    const std::size_t kv      = static_cast<std::size_t>(s.k) * s.v;
    ref.dq.assign(rows, 0.0);
    ref.dk.assign(rows, 0.0);
    ref.dv.assign(columns, 0.0);
    ref.dg.assign(rows, 0.0);
    ref.dbeta.assign(tokens, 0.0);
    ref.da_log.assign(s.h, 0.0);
    ref.ddt_bias.assign(static_cast<std::size_t>(s.h) * s.k, 0.0);
    if (want_dh0) { ref.dh0.assign(static_cast<std::size_t>(seqs(s)) * s.h * kv, 0.0); }
    // The gradient against the normalized rows, before the normalization's adjoint.
    std::vector<double> dqy(rows, 0.0), dky(rows, 0.0);
    for (int n = 0; n < seqs(s); ++n) {
        const std::int64_t begin = s.cu.empty() ? 0 : s.cu[static_cast<std::size_t>(n)];
        const std::int64_t end  = s.cu.empty() ? static_cast<std::int64_t>(s.t) : s.cu[static_cast<std::size_t>(n) + 1];
        const std::size_t count = static_cast<std::size_t>(end - begin);
        for (std::size_t h = 0; h < s.h; ++h) {
            std::vector<double> decayed(count * kv, 0.0), residual(count * s.v, 0.0), state(kv, 0.0);
            if (o.with_h0) {
                for (std::size_t i = 0; i < kv; ++i) {
                    state[i] = in.h0[stateAt(s, static_cast<std::size_t>(n), h, i / s.v, i % s.v)];
                }
            }
            for (std::size_t u = 0; u < count; ++u) {
                std::vector<double> res;
                step(s,
                     in,
                     o,
                     static_cast<std::size_t>(begin + static_cast<std::int64_t>(u)),
                     h,
                     rounded,
                     state,
                     true,
                     &res,
                     nullptr);
                std::copy(res.begin(), res.end(), residual.begin() + u * s.v);
                // step() advanced the state; the decayed one is the state before the correction, which the
                // adjoint recomputes from the residual: state = decayed + beta * k * residual.
                const double beta =
                    in.beta[betaAt(s, static_cast<std::size_t>(begin + static_cast<std::int64_t>(u)), h)];
                for (std::size_t i = 0; i < s.k; ++i) {
                    for (std::size_t j = 0; j < s.v; ++j) {
                        decayed[u * kv + i * s.v + j] =
                            state[i * s.v + j] -
                            beta *
                                normalized(s,
                                           in,
                                           static_cast<std::size_t>(begin + static_cast<std::int64_t>(u)),
                                           h,
                                           i,
                                           true,
                                           rounded) *
                                res[j];
                    }
                }
            }
            std::vector<double> into(kv, 0.0);
            if (!in.dht.empty()) {
                for (std::size_t i = 0; i < kv; ++i) {
                    into[i] = in.dht[stateAt(s, static_cast<std::size_t>(n), h, i / s.v, i % s.v)];
                }
            }
            for (std::size_t u = count; u-- > 0;) {
                const std::size_t t = static_cast<std::size_t>(begin + static_cast<std::int64_t>(u));
                const double beta   = in.beta[betaAt(s, t, h)];
                const double* p     = &decayed[u * kv];
                const double* e     = &residual[u * s.v];
                for (std::size_t i = 0; i < s.k; ++i) {
                    double sum_q = 0.0;
                    for (std::size_t j = 0; j < s.v; ++j) {
                        const double d = in.dout[vAt(s, t, h, j)];
                        sum_q += (p[i * s.v + j] + beta * normalized(s, in, t, h, i, true, rounded) * e[j]) * d;
                        into[i * s.v + j] += in.scale * normalized(s, in, t, h, i, false, rounded) * d;
                    }
                    dqy[rowAt(s, t, h, i)] += in.scale * sum_q;
                }
                std::vector<double> kd(s.v, 0.0), de(s.v, 0.0);
                for (std::size_t i = 0; i < s.k; ++i) {
                    for (std::size_t j = 0; j < s.v; ++j) {
                        kd[j] += normalized(s, in, t, h, i, true, rounded) * into[i * s.v + j];
                    }
                }
                double sum_beta = 0.0;
                for (std::size_t j = 0; j < s.v; ++j) {
                    de[j]                    = beta * kd[j];
                    ref.dv[vAt(s, t, h, j)]  = de[j];
                    sum_beta                += kd[j] * e[j];
                }
                ref.dbeta[betaAt(s, t, h)] = sum_beta;
                for (std::size_t i = 0; i < s.k; ++i) {
                    const double ki    = normalized(s, in, t, h, i, true, rounded);
                    const double decay = decayOf(s, in, o, t, h, i);
                    double sum_k = 0.0, sum_g = 0.0;
                    for (std::size_t j = 0; j < s.v; ++j) {
                        sum_k             += beta * (into[i * s.v + j] * e[j] - kd[j] * p[i * s.v + j]);
                        const double dp    = into[i * s.v + j] - ki * de[j];
                        sum_g             += dp * p[i * s.v + j];
                        into[i * s.v + j]  = decay * dp;
                    }
                    dky[rowAt(s, t, h, i)] += sum_k;
                    // The activated gate's gradient, then the gate's own adjoint.
                    double raw = sum_g;
                    if (o.gate) {
                        const double g        = in.g[rowAt(s, t, h, i)];
                        const double weight   = std::exp(in.a_log[h]);
                        const double sigmoid  = 1.0 / (1.0 + std::exp(-weight * (g + in.dt_bias[h * s.k + i])));
                        raw                  *= in.lower_bound * sigmoid * (1.0 - sigmoid) * weight;
                        ref.da_log[h]        += raw * (g + in.dt_bias[h * s.k + i]);
                    }
                    ref.dg[rowAt(s, t, h, i)] += raw;
                    if (o.gate) { ref.ddt_bias[h * s.k + i] += raw; }
                }
            }
            if (want_dh0) {
                for (std::size_t i = 0; i < kv; ++i) {
                    ref.dh0[stateAt(s, static_cast<std::size_t>(n), h, i / s.v, i % s.v)] = into[i];
                }
            }
        }
    }
    // The normalization's adjoint: x = y / r gives r * (dy - y * (y . dy)).
    for (std::size_t t = 0; t < s.t; ++t) {
        for (std::size_t h = 0; h < s.h; ++h) {
            if (!o.l2norm) {
                for (std::size_t i = 0; i < s.k; ++i) {
                    ref.dq[rowAt(s, t, h, i)] = dqy[rowAt(s, t, h, i)];
                    ref.dk[rowAt(s, t, h, i)] = dky[rowAt(s, t, h, i)];
                }
                continue;
            }
            double qs = 0.0, ks = 0.0, dot_q = 0.0, dot_k = 0.0;
            for (std::size_t i = 0; i < s.k; ++i) {
                qs    += std::pow(in.q[rowAt(s, t, h, i)], 2);
                ks    += std::pow(in.k[rowAt(s, t, h, i)], 2);
                dot_q += dqy[rowAt(s, t, h, i)] * normalized(s, in, t, h, i, false, rounded);
                dot_k += dky[rowAt(s, t, h, i)] * normalized(s, in, t, h, i, true, rounded);
            }
            const double rq = 1.0 / std::sqrt(qs + 1e-6), rk = 1.0 / std::sqrt(ks + 1e-6);
            for (std::size_t i = 0; i < s.k; ++i) {
                ref.dq[rowAt(s, t, h, i)] =
                    rq * (dqy[rowAt(s, t, h, i)] - normalized(s, in, t, h, i, false, rounded) * dot_q);
                ref.dk[rowAt(s, t, h, i)] =
                    rk * (dky[rowAt(s, t, h, i)] - normalized(s, in, t, h, i, true, rounded) * dot_k);
            }
        }
    }
    return ref;
}

// ---- The opaque saved state's reference bytes.

// The quiet NaN the tests blank outputs with, as a float: the stand-in for every element of h or state no
// implementation writes, so an untouched element equals the blanked output's sentinel bytes exactly.
inline float sentinelValue() { return decode16(0x7FA5, FTRAIN_DATA_TYPE_BF16); }

// The saved h's bytes in bf16: the states entering the used chunks, every chunk of the slack at the
// sentinel.
inline Bytes hReference(const Shape& s, const std::vector<double>& h) {
    const std::size_t kv       = static_cast<std::size_t>(s.k) * s.v;
    const std::size_t capacity = static_cast<std::size_t>(chunkCount(s));
    std::vector<float> values(static_cast<std::size_t>(s.h) * capacity * kv, sentinelValue());
    const std::vector<Chunk> used = chunks(s);
    for (std::size_t head = 0; head < s.h; ++head) {
        for (std::size_t ci = 0; ci < used.size(); ++ci) {
            const std::size_t base = (head * capacity + ci) * kv;
            for (std::size_t i = 0; i < kv; ++i) { values[base + i] = static_cast<float>(h[base + i]); }
        }
    }
    return encode(values, FTRAIN_DATA_TYPE_BF16);
}

// The saved state's bytes in bf16: each used chunk's entering state and, for its tokens, the update and the
// output; the slack chunks and the slots of the tokens past a chunk's count at the sentinel.
inline Bytes stateReference(const Shape& s, const std::vector<double>& state) {
    const std::size_t kv        = static_cast<std::size_t>(s.k) * s.v;
    const std::size_t per_chunk = kv + 128 * static_cast<std::size_t>(s.v);
    const std::size_t capacity  = static_cast<std::size_t>(chunkCount(s));
    std::vector<float> values(static_cast<std::size_t>(s.h) * capacity * per_chunk, sentinelValue());
    const std::vector<Chunk> used = chunks(s);
    for (std::size_t head = 0; head < s.h; ++head) {
        for (std::size_t ci = 0; ci < used.size(); ++ci) {
            const Chunk& chunk     = used[ci];
            const std::size_t base = (head * capacity + ci) * per_chunk;
            for (std::size_t i = 0; i < kv; ++i) { values[base + i] = static_cast<float>(state[base + i]); }
            for (std::size_t u = 0; u < static_cast<std::size_t>(chunk.count); ++u) {
                for (std::size_t j = 0; j < s.v; ++j) {
                    values[base + kv + u * s.v + j] = static_cast<float>(state[base + kv + u * s.v + j]);
                    values[base + kv + 64 * static_cast<std::size_t>(s.v) + u * s.v + j] =
                        static_cast<float>(state[base + kv + 64 * static_cast<std::size_t>(s.v) + u * s.v + j]);
                }
            }
        }
    }
    return encode(values, FTRAIN_DATA_TYPE_BF16);
}

// A double reference as the bytes of its storage.
inline Bytes encodeReference(const std::vector<double>& values, FTrainDataType type) {
    return encode(std::vector<float>(values.begin(), values.end()), type);
}

// The generic Primitive's budget against the reference: fp32's reductions, and the 16-bit storages' own
// rounding of a computed result on top.
inline Tolerance referenceBudget(FTrainDataType type) {
    return type == FTRAIN_DATA_TYPE_FP32 ? Tolerance{1e-4, 1e-5} : Tolerance{1e-2, 1e-3};
}

// Every Primitive but the generic one against the generic one's outputs: the G2 kernels compute in bf16 MMACs
// over bf16 operands, so the worst error of an output is judged against its largest magnitude, as the
// validation of the kernels did.
inline Tolerance againstGeneric() { return Tolerance{3e-2, 1e-3, true}; }

// One judged gradient of the backward: the device tensor, the member of the reference gradients it is judged
// against, and its dtype.
struct JudgedGradient final {
    DeviceTensor* tensor;
    const char* what;
    std::vector<double> Gradients::* member;
    FTrainDataType type;
};

// The reference gradient of a judged one, in its dtype.
inline Bytes referenceOf(const Gradients& gradients, const JudgedGradient& judged) {
    return encodeReference(gradients.*(judged.member), judged.type);
}

// A device tensor shifted by offset_bytes to exercise non-16B-aligned contiguous slices (e.g. A_log[2:4]).
class ShiftedTensor final {
  public:
    ShiftedTensor(std::vector<std::uint32_t> dims, FTrainDataType type, std::size_t offset_bytes)
        : dims_(std::move(dims)), type_(type), offset_(offset_bytes), payload_(count(dims_) * elementSize(type_)),
          buffer_(offset_ + payload_) {}

    FTrainTensor view() const {
        FTrainTensor tensor{};
        tensor.memory = static_cast<char*>(buffer_.get()) + offset_;
        std::copy(dims_.begin(), dims_.end(), tensor.dims);
        tensor.data_type = type_;
        tensor.num_dims  = static_cast<std::uint8_t>(dims_.size());
        return tensor;
    }
    void setHost(Bytes bytes) {
        EXPECT_EQ(bytes.size(), payload_);
        host_ = std::move(bytes);
    }
    void setHost(const std::vector<float>& values) { setHost(encode(values, type_)); }
    void upload() const {
        ASSERT_EQ(host_.size(), payload_);
        ASSERT_EQ(hipMemcpy(static_cast<char*>(buffer_.get()) + offset_, host_.data(), payload_, hipMemcpyHostToDevice),
                  hipSuccess);
    }
    void blank() const {
        const Bytes s = sentinelBytes(count(dims_), type_);
        ASSERT_EQ(hipMemcpy(static_cast<char*>(buffer_.get()) + offset_, s.data(), payload_, hipMemcpyHostToDevice),
                  hipSuccess);
    }
    Bytes download() const {
        Bytes out(payload_);
        EXPECT_EQ(hipMemcpy(out.data(), static_cast<char*>(buffer_.get()) + offset_, payload_, hipMemcpyDeviceToHost),
                  hipSuccess);
        return out;
    }

  private:
    static std::size_t count(const std::vector<std::uint32_t>& dims) {
        std::size_t n = 1;
        for (const std::uint32_t d : dims) { n *= d; }
        return n;
    }

    std::vector<std::uint32_t> dims_;
    FTrainDataType type_;
    std::size_t offset_;
    std::size_t payload_;
    DeviceBuffer buffer_;
    Bytes host_;
};

struct UnalignedExpected final {
    const char* what;
    FTrainDataType type;
    Bytes reference;
    std::function<Bytes()> download;
};

// Runs every Primitive in a Plan with a +4B unaligned workspace pointer and trailing guard check.
template<typename Api>
void checkUnalignedPlan(const typename Api::Args& args, const std::function<void(std::uint32_t)>& prepare,
                        const std::function<void()>& reset_io, const std::vector<UnalignedExpected>& expected) {
    typename Api::Plan plan = nullptr;
    ASSERT_EQ(Api::create(&plan, &args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    std::uint32_t count = 0;
    ASSERT_EQ(Api::count(plan, &count), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_GT(count, 0u);
    std::vector<const char*> names(count, nullptr);
    std::vector<std::uint64_t> bytes(count, 0);
    std::string listing;
    for (std::uint32_t i = 0; i < count; ++i) {
        ASSERT_EQ(Api::name(plan, i, &names[i]), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
        ASSERT_EQ(Api::workspace(plan, i, &bytes[i]), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
        listing += std::string(i ? " " : "") + names[i];
    }
    testing::Test::RecordProperty("primitives", listing);

    constexpr std::size_t kWsOffset = 4, kWsGuard = 4096;
    const std::uint64_t max_ws = *std::max_element(bytes.begin(), bytes.end());
    DeviceBuffer ws_buf(max_ws ? kWsOffset + max_ws + kWsGuard : 0);
    std::vector<Bytes> generic;
    for (std::uint32_t i = 0; i < count; ++i) {
        SCOPED_TRACE(names[i]);
        if (prepare) { prepare(i); }
        reset_io();
        void* ws_ptr = nullptr;
        if (bytes[i] > 0) {
            ws_ptr = static_cast<char*>(ws_buf.get()) + kWsOffset;
            ASSERT_NE(reinterpret_cast<std::uintptr_t>(ws_ptr) % 16, 0u);
            ASSERT_EQ(hipMemset(ws_ptr, 0xA5, bytes[i]), hipSuccess);
            ASSERT_EQ(hipMemset(static_cast<char*>(ws_ptr) + bytes[i], 0x5A, kWsGuard), hipSuccess);
        }
        ASSERT_EQ(Api::execute(plan, i, ws_ptr, bytes[i], nullptr), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        if (bytes[i] > 0) {
            const Bytes all = ws_buf.download();
            for (std::size_t g = 0; g < kWsGuard; ++g) {
                ASSERT_EQ(all[kWsOffset + bytes[i] + g], 0x5A) << names[i] << " wrote past unaligned workspace +" << g;
            }
        }
        std::vector<Bytes> actual;
        actual.reserve(expected.size());
        for (const auto& e : expected) { actual.push_back(e.download()); }
        if (i == 0) { generic = actual; }
        for (std::size_t k = 0; k < expected.size(); ++k) {
            const std::string what = std::string(names[i]) + ": " + expected[k].what;
            if (i == 0) {
                compareBytes(
                    actual[k], expected[k].reference, expected[k].type, referenceBudget(expected[k].type), what);
            } else {
                compareBytes(actual[k], generic[k], expected[k].type, againstGeneric(), what);
            }
        }
    }
    EXPECT_EQ(Api::destroy(plan), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
}

}  // namespace kda
}  // namespace ftrain_test

#endif
