// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "flash_train/error.hpp"
#include "flash_train/kda/generic_tile.hpp"
#include "flash_train/kda/kda_forward.hpp"
#include "flash_train/kda/kda_forward/generic_kda_forward.hpp"

namespace ftrain {
namespace kda {

namespace {

constexpr unsigned kColumns      = generic::kColumns;
constexpr std::uint64_t kMaxGrid = 65535;
// The channels one pass of the scores kernel stages.
constexpr unsigned kScoreChannels = 16;

// The l2 factors of every (token, head) row and, when the call saves them, the normalized q and k.
__global__ void genericKdaNormKernel(GenericKdaForwardCall call) {
    __shared__ generic::ColumnSums sums;
    const unsigned tid = threadIdx.x;
    for (std::uint64_t th = blockIdx.x; th < call.tokens * call.heads; th += gridDim.x) {
        const std::uint64_t t = th / call.heads, h = th - t * call.heads;
        const generic::HeadOffsets offsets = generic::headOffsets(h, call.heads, call.key, call.value);
        float squares[2]                   = {0.0f, 0.0f};
        for (std::uint64_t row = tid; row < call.key; row += generic::kThreads) {
            const std::uint64_t index  = offsets.q_base + t * offsets.q_step + row;
            const float q              = generic::loadElement(call.q, index, call.types[0]);
            const float k              = generic::loadElement(call.k, index, call.types[1]);
            squares[0]                += q * q;
            squares[1]                += k * k;
        }
        generic::columnSums(squares, sums);
        const float q_factor = generic::l2Factor(squares[0]), k_factor = generic::l2Factor(squares[1]);
        if (tid == 0) {
            generic::storeElement(call.q_rstd, t * call.heads + h, call.types[9], q_factor);
            generic::storeElement(call.k_rstd, t * call.heads + h, call.types[10], k_factor);
        }
        if (call.qn == nullptr) { continue; }
        for (std::uint64_t row = tid; row < call.key; row += generic::kThreads) {
            const std::uint64_t index = offsets.q_base + t * offsets.q_step + row;
            generic::storeElement(
                call.qn, index, call.types[13], generic::loadElement(call.q, index, call.types[0]) * q_factor);
            generic::storeElement(
                call.kn, index, call.types[14], generic::loadElement(call.k, index, call.types[1]) * k_factor);
        }
    }
}

// A block per (chunk, head): aqk, each token's scores against the tokens before it in its chunk,
// scale * sum_c q_i[c] * k_j[c] * exp(G_i[c] - G_j[c]) with G the chunk's cumulative gate, zero above the
// diagonal; and akk, the rows of the inverse of I + A, A[i][j] = beta_i * sum_c k_i[c] * k_j[c] *
// exp(G_i[c] - G_j[c]) below the diagonal, which the backward multiplies with. The channels go through
// shared memory in tiles of kScoreChannels.
__global__ void genericKdaScoresKernel(GenericKdaForwardCall call) {
    __shared__ float lq[64][kScoreChannels], lk[64][kScoreChannels], lg[64][kScoreChannels];
    __shared__ float lm[64][64];
    const unsigned tid                 = threadIdx.x;
    const std::uint64_t h              = blockIdx.y;
    const generic::HeadOffsets offsets = generic::headOffsets(h, call.heads, call.key, call.value);
    for (std::uint64_t c = blockIdx.x; c < call.chunks; c += gridDim.x) {
        std::int64_t first = 0, count = 0;
        if (!generic::chunkRange(call.cu_seqlens, call.seqs, static_cast<std::int64_t>(call.tokens), c, first, count) ||
            count <= 0) {
            continue;
        }
        const int n       = static_cast<int>(count);
        const float a_log = call.gate ? call.a_log[h] : 0.0f;
        // The thread's row and its group of sixteen columns.
        const unsigned i = tid >> 2, jj = tid & 3;
        float acc_q[16], acc_k[16];
        for (unsigned j = 0; j < 16; ++j) {
            acc_q[j] = 0.0f;
            acc_k[j] = 0.0f;
        }
        for (std::uint64_t c0 = 0; c0 < call.key; c0 += kScoreChannels) {
            for (unsigned index = tid; index < 64 * kScoreChannels; index += generic::kThreads) {
                const unsigned row = index / kScoreChannels, cc = index - row * kScoreChannels;
                const std::uint64_t channel = c0 + cc;
                float q = 0.0f, k = 0.0f, g = 0.0f;
                if (row < static_cast<unsigned>(n) && channel < call.key) {
                    const std::uint64_t at =
                        offsets.q_base + static_cast<std::uint64_t>(first + row) * offsets.q_step + channel;
                    const std::uint64_t token_head = static_cast<std::uint64_t>(first + row) * call.heads + h;
                    const float q_factor =
                        call.l2norm ? generic::loadElement(call.q_rstd, token_head, call.types[9]) : 1.0f;
                    const float k_factor =
                        call.l2norm ? generic::loadElement(call.k_rstd, token_head, call.types[10]) : 1.0f;
                    q = generic::loadElement(call.q, at, call.types[0]) * q_factor;
                    k = generic::loadElement(call.k, at, call.types[1]) * k_factor;
                    g = generic::loadElement(call.g, at, call.types[3]);
                    if (call.gate) {
                        g = generic::activateGate(g, a_log, call.dt_bias[h * call.key + channel], call.lower_bound);
                    }
                }
                lq[row][cc] = q;
                lk[row][cc] = k;
                lg[row][cc] = g;
            }
            __syncthreads();
            if (tid < kScoreChannels) {
                // The chunk's cumulative gate, inclusive, per channel.
                float sum = 0.0f;
                for (unsigned row = 0; row < 64; ++row) {
                    sum          += lg[row][tid];
                    lg[row][tid]  = sum;
                }
            }
            __syncthreads();
            if (i < static_cast<unsigned>(n)) {
                for (unsigned j = 0; j < 16; ++j) {
                    const unsigned column = 16 * jj + j;
                    if (column > i) { continue; }
                    float score_q = 0.0f, score_k = 0.0f;
                    for (unsigned cc = 0; cc < kScoreChannels; ++cc) {
                        const float decay  = expf(lg[i][cc] - lg[column][cc]);
                        score_q           += lq[i][cc] * lk[column][cc] * decay;
                        score_k           += lk[i][cc] * lk[column][cc] * decay;
                    }
                    acc_q[j] += score_q;
                    acc_k[j] += score_k;
                }
            }
            __syncthreads();
        }
        for (unsigned index = tid; index < 64 * 64; index += generic::kThreads) { lm[index / 64][index % 64] = 0.0f; }
        __syncthreads();
        if (i < static_cast<unsigned>(n)) {
            const float beta =
                generic::loadElement(call.beta,
                                     offsets.beta_base + static_cast<std::uint64_t>(first + i) * offsets.beta_step,
                                     call.types[4]);
            for (unsigned j = 0; j < 16; ++j) {
                const unsigned column  = 16 * jj + j;
                const std::uint64_t at = (static_cast<std::uint64_t>(first + i) * call.heads + h) * 64 + column;
                generic::storeElement(call.aqk, at, call.types[11], column <= i ? call.scale * acc_q[j] : 0.0f);
                if (column < i) { lm[i][column] = beta * acc_k[j]; }
            }
        }
        __syncthreads();
        // The inverse of I + lm is unit lower triangular: forward substitution down each column, column j by
        // thread j, each row against the rows before it. Every column of every row is written: the columns
        // past the chunk's rows hold zeros, as the rows' upper triangles do.
        if (tid < 64) {
            float column[64];
            column[tid] = 1.0f;
            if (tid < static_cast<unsigned>(n)) {
                for (int row = tid + 1; row < n; ++row) {
                    float sum = 0.0f;
                    for (int m = tid; m < row; ++m) { sum += lm[row][m] * column[m]; }
                    column[row] = -sum;
                }
            }
            for (int row = 0; row < n; ++row) {
                generic::storeElement(
                    call.akk,
                    (static_cast<std::uint64_t>(first + row) * call.heads + h) * 64 + tid,
                    call.types[12],
                    tid < static_cast<unsigned>(n) && row >= static_cast<int>(tid) ? column[row] : 0.0f);
            }
        }
        __syncthreads();  // the next chunk's tiles over lq, lk, lg and lm wait for this one's readers
    }
}

// A block per (sequence, head) and four columns of the state, which is [K, V] or, for the transition
// matrix, [K, K] carried with the value term zeroed from the initial state, the identity when the caller
// passes it: each step's decay per row, prediction, correction and output, the chunk starts to h and state,
// the end to the final state when asked for.
template<unsigned Rows, bool Homogeneous>
__global__ void genericKdaForwardKernel(GenericKdaForwardCall call) {
    __shared__ generic::ColumnSums sums;
    const unsigned tid          = threadIdx.x;
    const std::uint64_t columns = Homogeneous ? call.key : call.value;
    const std::uint64_t tiles   = (columns + kColumns - 1) / kColumns;
    // The state-only phases, 1 and 6, write no o, as the G2 runner does.
    const bool write_o = !Homogeneous && call.cp_phase != 1 && call.cp_phase != 6;
    for (std::uint64_t sh = blockIdx.x; sh < static_cast<std::uint64_t>(call.seqs) * call.heads; sh += gridDim.x) {
        const std::uint64_t n = sh / call.heads, h = sh - n * call.heads;
        const generic::HeadOffsets offsets = generic::headOffsets(h, call.heads, call.key, call.value);
        const std::int64_t begin           = call.has_cu ? call.cu_seqlens[n] : 0;
        const std::int64_t end = call.has_cu ? call.cu_seqlens[n + 1] : static_cast<std::int64_t>(call.tokens);
        const float a_log      = call.gate ? call.a_log[h] : 0.0f;
        const std::uint64_t first_chunk =
            static_cast<std::uint64_t>(generic::firstChunk(call.cu_seqlens, static_cast<int>(n)));
        for (std::uint64_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
            const std::uint64_t column = tile * kColumns;
            float state[Rows][kColumns], bias[Rows];
            for (unsigned r = 0; r < Rows; ++r) {
                const std::uint64_t row = tid + generic::kThreads * r;
                bias[r]                 = call.gate && row < call.key ? call.dt_bias[h * call.key + row] : 0.0f;
                for (unsigned c = 0; c < kColumns; ++c) {
                    const bool inside      = row < call.key && column + c < columns;
                    const std::uint64_t at = offsets.state_base + n * offsets.state_step + row * columns + column + c;
                    state[r][c] = !inside ? 0.0f : call.initial_state != nullptr ? call.initial_state[at] : 0.0f;
                }
            }
            for (std::int64_t t = begin; t < end; ++t) {
                const std::int64_t in_chunk = (t - begin) % generic::kChunk;
                const std::uint64_t token   = static_cast<std::uint64_t>(t);
                const std::uint64_t chunk   = first_chunk + static_cast<std::uint64_t>(t - begin) / generic::kChunk;
                if (!Homogeneous && in_chunk == 0) {
                    // The state entering the chunk, to h and to state's first region.
                    for (unsigned r = 0; r < Rows; ++r) {
                        const std::uint64_t row = tid + generic::kThreads * r;
                        for (unsigned c = 0; c < kColumns; ++c) {
                            if (row < call.key && column + c < call.value) {
                                const std::uint64_t index =
                                    (h * call.chunks + chunk) * call.key * call.value + row * call.value + column + c;
                                if (call.h != nullptr) {
                                    generic::storeElement(call.h, index, call.types[15], state[r][c]);
                                }
                                if (call.state != nullptr) {
                                    generic::storeElement(
                                        call.state,
                                        (h * call.chunks + chunk) *
                                                (call.key * call.value + 2 * generic::kChunk * call.value) +
                                            row * call.value + column + c,
                                        call.types[16],
                                        state[r][c]);
                                }
                            }
                        }
                    }
                }
                const std::uint64_t token_head = token * call.heads + h;
                const float q_factor =
                    call.l2norm ? generic::loadElement(call.q_rstd, token_head, call.types[9]) : 1.0f;
                const float k_factor =
                    call.l2norm ? generic::loadElement(call.k_rstd, token_head, call.types[10]) : 1.0f;
                const float beta =
                    generic::loadElement(call.beta, offsets.beta_base + token * offsets.beta_step, call.types[4]);
                float k[Rows], q[Rows], decay[Rows], v[kColumns];
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    if (row >= call.key) {
                        k[r] = q[r] = decay[r] = 0.0f;
                        continue;
                    }
                    const std::uint64_t at = offsets.q_base + token * offsets.q_step + row;
                    k[r]                   = generic::loadElement(call.k, at, call.types[1]) * k_factor;
                    q[r]                   = generic::loadElement(call.q, at, call.types[0]) * q_factor;
                    const float g          = generic::loadElement(call.g, at, call.types[3]);
                    decay[r] = expf(call.gate ? generic::activateGate(g, a_log, bias[r], call.lower_bound) : g);
                }
                for (unsigned c = 0; c < kColumns; ++c) {
                    v[c] = Homogeneous || column + c >= call.value
                               ? 0.0f
                               : generic::loadElement(
                                     call.v, offsets.v_base + token * offsets.v_step + column + c, call.types[2]);
                }
                // The state decayed per row predicts v: each column the dot of k with it.
                float prediction[kColumns] = {}, output[kColumns] = {};
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        state[r][c]   *= decay[r];
                        prediction[c] += k[r] * state[r][c];
                    }
                }
                generic::columnSums(prediction, sums);
                // The correction towards v, then the output: each column the dot of q with the state.
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        state[r][c] += beta * k[r] * (v[c] - prediction[c]);
                        output[c]   += q[r] * state[r][c];
                    }
                }
                generic::columnSums(output, sums);
                if (!Homogeneous && tid == 0) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        if (column + c >= call.value) { continue; }
                        const std::uint64_t v_at = offsets.v_base + token * offsets.v_step + column + c;
                        if (write_o) { generic::storeElement(call.o, v_at, call.types[8], call.scale * output[c]); }
                        if (call.state != nullptr) {
                            // This implementation's opaque layout: the chunk's states, then each token's
                            // update beta * (v - prediction), then each token's output.
                            const std::uint64_t base =
                                (h * call.chunks + chunk) * (call.key * call.value + 2 * generic::kChunk * call.value) +
                                call.key * call.value + static_cast<std::uint64_t>(in_chunk) * call.value + column + c;
                            generic::storeElement(call.state, base, call.types[16], beta * (v[c] - prediction[c]));
                            generic::storeElement(call.state,
                                                  base + generic::kChunk * call.value,
                                                  call.types[16],
                                                  call.scale * output[c]);
                        }
                    }
                }
            }
            float* const out = Homogeneous ? call.matrix_state : call.final_state;
            if (out != nullptr) {
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    for (unsigned c = 0; c < kColumns; ++c) {
                        if (row < call.key && column + c < columns) {
                            out[offsets.state_base + n * offsets.state_step + row * columns + column + c] = state[r][c];
                        }
                    }
                }
            }
        }
    }
}

template<unsigned Rows>
void launchRows(const GenericKdaForwardCall& call, hipStream_t stream, bool homogeneous) {
    const std::uint64_t columns = homogeneous ? call.key : call.value;
    const dim3 grid(static_cast<unsigned>(std::min(static_cast<std::uint64_t>(call.seqs) * call.heads, kMaxGrid)),
                    static_cast<unsigned>(std::min((columns + kColumns - 1) / kColumns, kMaxGrid)));
    if (homogeneous) {
        genericKdaForwardKernel<Rows, true><<<grid, generic::kThreads, 0, stream>>>(call);
    } else {
        genericKdaForwardKernel<Rows, false><<<grid, generic::kThreads, 0, stream>>>(call);
    }
}

void launchRecurrence(const GenericKdaForwardCall& call, hipStream_t stream, bool homogeneous) {
    switch (call.rows) {
        case 1: launchRows<1>(call, stream, homogeneous); break;
        case 2: launchRows<2>(call, stream, homogeneous); break;
        case 4: launchRows<4>(call, stream, homogeneous); break;
        case 8: launchRows<8>(call, stream, homogeneous); break;
        case 16: launchRows<16>(call, stream, homogeneous); break;
        case 32: launchRows<32>(call, stream, homogeneous); break;
        default: launchRows<64>(call, stream, homogeneous); break;
    }
}

}  // namespace

bool GenericKdaForward::isApplicable(const KdaForwardProblem& problem) {
    using P = KdaForwardProblem;
    return generic::portsLoadable(problem, P::kCuSeqlens) &&
           static_cast<std::uint64_t>(problem.getShape().key_dim) <= generic::kThreads * generic::kMaxRows &&
           generic::fp32Ports(problem, {P::kALog, P::kDtBias, P::kQRstd, P::kKRstd, P::kInitialState, P::kFinalState});
}

GenericKdaForward::GenericKdaForward(const KdaForwardProblem& problem) {
    using P               = KdaForwardProblem;
    const KdaShape& shape = problem.getShape();
    call_.q               = problem.getMemory(P::kQ);
    call_.k               = problem.getMemory(P::kK);
    call_.v               = problem.getMemory(P::kV);
    call_.g               = problem.getMemory(P::kG);
    call_.beta            = problem.getMemory(P::kBeta);
    call_.a_log           = static_cast<const float*>(problem.getMemory(P::kALog));
    call_.dt_bias         = static_cast<const float*>(problem.getMemory(P::kDtBias));
    call_.cu_seqlens      = static_cast<const int*>(problem.getMemory(P::kCuSeqlens));
    call_.o               = problem.getMemory(P::kO);
    call_.q_rstd          = problem.getMemory(P::kQRstd);
    call_.k_rstd          = problem.getMemory(P::kKRstd);
    call_.aqk             = problem.getMemory(P::kAqk);
    call_.akk             = problem.getMemory(P::kAkk);
    call_.qn              = problem.getMemory(P::kQn);
    call_.kn              = problem.getMemory(P::kKn);
    call_.h               = problem.getMemory(P::kH);
    call_.state           = problem.getMemory(P::kState);
    call_.initial_state   = static_cast<const float*>(problem.getMemory(P::kInitialState));
    call_.final_state     = static_cast<float*>(problem.getMemory(P::kFinalState));
    call_.matrix_state    = nullptr;
    for (std::size_t index = 0; index < P::kCount; ++index) { call_.types[index] = problem.getDataType(index); }
    call_.tokens                    = static_cast<std::uint64_t>(shape.tokens);
    call_.heads                     = static_cast<std::uint64_t>(shape.heads);
    call_.key                       = static_cast<std::uint64_t>(shape.key_dim);
    call_.value                     = static_cast<std::uint64_t>(shape.value_dim);
    call_.seqs                      = static_cast<int>(shape.seqs);
    call_.rows                      = generic::rowsPerThread(call_.key);
    const KdaAttributes& attributes = problem.getAttributes();
    call_.scale                     = attributes.getScale();
    call_.lower_bound               = attributes.getLowerBound();
    call_.l2norm                    = attributes.isL2NormQk();
    call_.gate                      = attributes.isGateInKernel();
    call_.has_cu                    = problem.hasMemory(P::kCuSeqlens);
    call_.cp_phase                  = attributes.getCpPhase();
    call_.chunks = static_cast<std::uint64_t>(ftrainKdaChunks(shape.tokens, shape.seqs, call_.has_cu ? 1 : 0));
}

void GenericKdaForward::execute(void*, uint64_t, hipStream_t stream) const {
    GenericKdaForwardCall call = call_;
    if (call.l2norm) {
        const dim3 grid(static_cast<unsigned>(std::min(call.tokens * call.heads, kMaxGrid)));
        genericKdaNormKernel<<<grid, generic::kThreads, 0, stream>>>(call);
    }
    {
        const dim3 grid(static_cast<unsigned>(std::min(call.chunks, kMaxGrid)),
                        static_cast<unsigned>(std::min(call.heads, kMaxGrid)));
        genericKdaScoresKernel<<<grid, generic::kThreads, 0, stream>>>(call);
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
    if (call.cp_phase == 4) { return; }  // the preprocessing alone
    if (call.cp_phase == 2) {
        // The transition matrix alone.
        call.matrix_state = call.final_state;
        call.final_state  = nullptr;
        launchRecurrence(call, stream, true);
    } else {
        // Phase 6's initial_state is the matrix's start: the summary starts from zero.
        const float* matrix_start = call.initial_state;
        if (call.cp_phase == 6) { call.initial_state = nullptr; }
        launchRecurrence(call, stream, false);
        if (call.cp_phase == 6) {
            call.matrix_state =
                call.final_state + static_cast<std::uint64_t>(call.seqs) * call.heads * call.key * call.value;
            call.final_state   = nullptr;
            call.initial_state = matrix_start;
            launchRecurrence(call, stream, true);
        }
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}

}  // namespace kda
}  // namespace ftrain
