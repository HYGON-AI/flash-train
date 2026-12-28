// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "flash_train/error.hpp"
#include "flash_train/kda/detail.hpp"
#include "flash_train/kda/generic_tile.hpp"
#include "flash_train/kda/kda_backward.hpp"
#include "flash_train/kda/kda_backward/generic_kda_backward.hpp"

namespace ftrain {
namespace kda {

namespace {

constexpr unsigned kColumns      = generic::kColumns;
constexpr std::uint64_t kMaxGrid = 65535;

// The normalized q or k of token t at row: qn or kn when the forward saved them, else the row times its l2
// factor, else the row.
__device__ float queryRow(const GenericKdaBackwardCall& call, const generic::HeadOffsets& offsets, std::uint64_t t,
                          std::uint64_t row, bool key) noexcept {
    const std::uint64_t at = offsets.q_base + t * offsets.q_step + row;
    if (call.use_qn) {
        return generic::loadElement(
            key ? call.kn : call.qn, at, call.types[key ? KdaBackwardProblem::kKn : KdaBackwardProblem::kQn]);
    }
    const float value = generic::loadElement(
        key ? call.k : call.q, at, call.types[key ? KdaBackwardProblem::kK : KdaBackwardProblem::kQ]);
    if (!call.l2norm) { return value; }
    return value * generic::loadElement(key ? call.k_rstd : call.q_rstd,
                                        t * call.heads + offsets.beta_base,
                                        call.types[key ? KdaBackwardProblem::kKRstd : KdaBackwardProblem::kQRstd]);
}

// The decay of one row of token t, at its element of g: exp of g itself, or of the gate's activation.
__device__ float decayAt(const GenericKdaBackwardCall& call, std::uint64_t at, float a_log, float bias) noexcept {
    const float g = generic::loadElement(call.g, at, call.types[KdaBackwardProblem::kG]);
    return expf(call.gate ? generic::activateGate(g, a_log, bias, call.lower_bound) : g);
}

// The kept chunk each sequence's states start at: the chunk counts of the sequences before it.
__global__ void genericKdaTablesKernel(GenericKdaBackwardCall call) {
    for (int s = threadIdx.x; s <= call.seqs; s += generic::kThreads) {
        std::uint64_t offset = 0;
        for (int u = 0; u < s; ++u) {
            const std::int64_t length  = static_cast<std::int64_t>(call.cu_seqlens[u + 1]) - call.cu_seqlens[u];
            offset                    += (static_cast<std::uint64_t>(length) + call.stride - 1) / call.stride;
        }
        call.tables[s] = static_cast<int>(offset);
    }
}

// One step of the forward for the block's columns: the state decayed per row, then corrected towards v by
// beta.
template<unsigned Rows>
__device__ void advance(float (&state)[Rows][kColumns], std::uint64_t t, std::uint64_t column, float a_log,
                        const float (&bias)[Rows], const GenericKdaBackwardCall& call,
                        const generic::HeadOffsets& offsets, generic::ColumnSums& sums) {
    const unsigned tid = threadIdx.x;
    const float beta   = generic::loadElement(
        call.beta, offsets.beta_base + t * offsets.beta_step, call.types[KdaBackwardProblem::kBeta]);
    float k[Rows], v[kColumns];
    for (unsigned r = 0; r < Rows; ++r) {
        const std::uint64_t row = tid + generic::kThreads * r;
        k[r]                    = row < call.key ? queryRow(call, offsets, t, row, true) : 0.0f;
    }
    for (unsigned c = 0; c < kColumns; ++c) {
        v[c] = column + c < call.value
                   ? generic::loadElement(
                         call.v, offsets.v_base + t * offsets.v_step + column + c, call.types[KdaBackwardProblem::kV])
                   : 0.0f;
    }
    float prediction[kColumns] = {};
    for (unsigned r = 0; r < Rows; ++r) {
        const std::uint64_t row = tid + generic::kThreads * r;
        if (row >= call.key) { continue; }
        const float decay = decayAt(call, offsets.q_base + t * offsets.q_step + row, a_log, bias[r]);
        for (unsigned c = 0; c < kColumns; ++c) {
            state[r][c]   *= decay;
            prediction[c] += k[r] * state[r][c];
        }
    }
    generic::columnSums(prediction, sums);
    for (unsigned r = 0; r < Rows; ++r) {
        for (unsigned c = 0; c < kColumns; ++c) { state[r][c] += beta * k[r] * (v[c] - prediction[c]); }
    }
}

// A block per (sequence, head) and four columns: the forward once more with every stride-th state kept,
// then the sequence backwards with the gradient of the state, each step's state replayed from the kept one
// before it.
template<unsigned Rows>
__global__ void genericKdaBackwardKernel(GenericKdaBackwardCall call) {
    __shared__ generic::ColumnSums sums;
    const unsigned tid = threadIdx.x;
    for (std::uint64_t sh = blockIdx.x; sh < static_cast<std::uint64_t>(call.seqs) * call.heads; sh += gridDim.x) {
        const std::uint64_t n = sh / call.heads, h = sh - n * call.heads;
        const generic::HeadOffsets offsets = generic::headOffsets(h, call.heads, call.key, call.value);
        const std::int64_t begin           = call.has_cu ? call.cu_seqlens[n] : 0;
        const std::int64_t end          = call.has_cu ? call.cu_seqlens[n + 1] : static_cast<std::int64_t>(call.tokens);
        const std::uint64_t kept_offset = call.has_cu ? static_cast<std::uint64_t>(call.tables[n]) : 0;
        const float a_log               = call.gate ? call.a_log[h] : 0.0f;
        float bias[Rows];
        for (unsigned r = 0; r < Rows; ++r) {
            const std::uint64_t row = tid + generic::kThreads * r;
            bias[r]                 = call.gate && row < call.key ? call.dt_bias[h * call.key + row] : 0.0f;
        }
        for (std::uint64_t tile = blockIdx.y; tile < call.tiles; tile += gridDim.y) {
            const std::uint64_t column    = tile * kColumns;
            const std::uint64_t kept_base = ((h * call.tiles + tile) * call.bound + kept_offset) * call.key * kColumns;
            const std::uint64_t part      = (h * call.tiles + tile) * call.tokens;
            float state[Rows][kColumns];
            for (unsigned r = 0; r < Rows; ++r) {
                const std::uint64_t row = tid + generic::kThreads * r;
                for (unsigned c = 0; c < kColumns; ++c) {
                    state[r][c] = call.initial_state != nullptr && row < call.key && column + c < call.value
                                      ? call.initial_state[offsets.state_base + n * offsets.state_step +
                                                           row * call.value + column + c]
                                      : 0.0f;
                }
            }
            for (std::int64_t t = begin; t < end; ++t) {
                if (static_cast<std::uint64_t>(t - begin) % call.stride == 0) {
                    const std::uint64_t chunk = static_cast<std::uint64_t>(t - begin) / call.stride;
                    for (unsigned r = 0; r < Rows; ++r) {
                        const std::uint64_t row = tid + generic::kThreads * r;
                        if (row >= call.key) { continue; }
                        for (unsigned c = 0; c < kColumns; ++c) {
                            call.states[kept_base + chunk * call.key * kColumns + row * kColumns + c] = state[r][c];
                        }
                    }
                }
                advance(state, static_cast<std::uint64_t>(t), column, a_log, bias, call, offsets, sums);
            }
            // The gradient of the state: what the final state takes when the call asks for it.
            float gradient[Rows][kColumns];
            for (unsigned r = 0; r < Rows; ++r) {
                const std::uint64_t row = tid + generic::kThreads * r;
                for (unsigned c = 0; c < kColumns; ++c) {
                    gradient[r][c] =
                        call.dht != nullptr && row < call.key && column + c < call.value
                            ? call.dht[offsets.state_base + n * offsets.state_step + row * call.value + column + c]
                            : 0.0f;
                }
            }
            for (std::int64_t t = end; t-- > begin;) {
                // The state before the step: the kept one at its chunk's start, replayed to the step.
                const std::int64_t start =
                    t - static_cast<std::int64_t>(static_cast<std::uint64_t>(t - begin) % call.stride);
                const std::uint64_t chunk = static_cast<std::uint64_t>(start - begin) / call.stride;
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    if (row >= call.key) { continue; }
                    for (unsigned c = 0; c < kColumns; ++c) {
                        state[r][c] = call.states[kept_base + chunk * call.key * kColumns + row * kColumns + c];
                    }
                }
                for (std::int64_t u = start; u < t; ++u) {
                    advance(state, static_cast<std::uint64_t>(u), column, a_log, bias, call, offsets, sums);
                }

                // The step's forward quantities: the state decayed per row and what it predicts of v.
                const std::uint64_t token = static_cast<std::uint64_t>(t);
                const float beta          = generic::loadElement(
                    call.beta, offsets.beta_base + token * offsets.beta_step, call.types[KdaBackwardProblem::kBeta]);
                float k[Rows], q[Rows], decay[Rows], v[kColumns], d[kColumns];
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    if (row >= call.key) {
                        k[r] = q[r] = decay[r] = 0.0f;
                        continue;
                    }
                    const std::uint64_t at = offsets.q_base + token * offsets.q_step + row;
                    k[r]                   = queryRow(call, offsets, token, row, true);
                    q[r]                   = queryRow(call, offsets, token, row, false);
                    decay[r]               = decayAt(call, at, a_log, bias[r]);
                }
                for (unsigned c = 0; c < kColumns; ++c) {
                    const std::uint64_t index = offsets.v_base + token * offsets.v_step + column + c;
                    v[c]                      = column + c < call.value
                                                    ? generic::loadElement(call.v, index, call.types[KdaBackwardProblem::kV])
                                                    : 0.0f;
                    d[c]                      = column + c < call.value
                                                    ? generic::loadElement(call.grad_output, index, call.types[KdaBackwardProblem::kDO])
                                                    : 0.0f;
                }
                float prediction[kColumns] = {};
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) { prediction[c] += k[r] * state[r][c] * decay[r]; }
                }
                generic::columnSums(prediction, sums);
                // The gradient into the state after the step: what the output takes, plus what the later
                // steps take; its column sums against k give dv, dbeta and the correction's share.
                float kd[kColumns] = {};
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        kd[c] += k[r] * (gradient[r][c] + call.scale * q[r] * d[c]);
                    }
                }
                generic::columnSums(kd, sums);
                const std::uint64_t base = (part + token) * call.key;
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    if (row >= call.key) { continue; }
                    float sum_q = 0.0f, sum_k = 0.0f, sum_g = 0.0f;
                    for (unsigned c = 0; c < kColumns; ++c) {
                        const float decayed   = state[r][c] * decay[r];
                        const float residual  = v[c] - prediction[c];
                        const float into      = gradient[r][c] + call.scale * q[r] * d[c];
                        const float to_decay  = into - beta * k[r] * kd[c];
                        sum_q                += d[c] * (decayed + beta * k[r] * residual);
                        sum_k                += beta * (into * residual - kd[c] * decayed);
                        sum_g                += decayed * to_decay;
                        gradient[r][c]        = decay[r] * to_decay;
                    }
                    call.dq_partial[base + row] = call.scale * sum_q;
                    call.dk_partial[base + row] = sum_k;
                    call.dg_partial[base + row] = sum_g;
                }
                if (tid == 0) {
                    float sum_beta = 0.0f;
                    for (unsigned c = 0; c < kColumns; ++c) {
                        sum_beta += kd[c] * (v[c] - prediction[c]);
                        if (column + c < call.value) {
                            generic::storeElement(call.dv,
                                                  offsets.v_base + token * offsets.v_step + column + c,
                                                  call.types[KdaBackwardProblem::kDv],
                                                  beta * kd[c]);
                        }
                    }
                    call.dbeta_partial[part + token] = sum_beta;
                }
            }
            if (call.dh0 != nullptr) {
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row = tid + generic::kThreads * r;
                    for (unsigned c = 0; c < kColumns; ++c) {
                        if (row < call.key && column + c < call.value) {
                            call.dh0[offsets.state_base + n * offsets.state_step + row * call.value + column + c] =
                                gradient[r][c];
                        }
                    }
                }
            }
        }
    }
}

// A block per (token, head): the tiles' partials of dq, dk, dg and dbeta summed in tile order, then the l2
// normalization's adjoint on dq and dk and the gate's on dg.
__global__ void genericKdaBackwardSumKernel(GenericKdaBackwardCall call) {
    __shared__ generic::ColumnSums sums;
    const unsigned tid = threadIdx.x;
    for (std::uint64_t th = blockIdx.x; th < call.tokens * call.heads; th += gridDim.x) {
        const std::uint64_t t = th / call.heads, h = th - t * call.heads;
        const generic::HeadOffsets offsets = generic::headOffsets(h, call.heads, call.key, call.value);
        const float a_log                  = call.gate ? call.a_log[h] : 0.0f;
        const float q_factor =
            call.l2norm ? generic::loadElement(call.q_rstd, t * call.heads + h, call.types[KdaBackwardProblem::kQRstd])
                        : 1.0f;
        const float k_factor =
            call.l2norm ? generic::loadElement(call.k_rstd, t * call.heads + h, call.types[KdaBackwardProblem::kKRstd])
                        : 1.0f;
        // The row sums of the normalized gradients against the normalized rows.
        float dots[2] = {0.0f, 0.0f};
        for (std::uint64_t row = tid; row < call.key; row += generic::kThreads) {
            float sum_q = 0.0f, sum_k = 0.0f;
            for (std::uint64_t tile = 0; tile < call.tiles; ++tile) {
                const std::uint64_t base  = ((h * call.tiles + tile) * call.tokens + t) * call.key + row;
                sum_q                    += call.dq_partial[base];
                sum_k                    += call.dk_partial[base];
            }
            dots[0] += sum_q * queryRow(call, offsets, t, row, false);
            dots[1] += sum_k * queryRow(call, offsets, t, row, true);
        }
        generic::columnSums(dots, sums);
        for (std::uint64_t row = tid; row < call.key; row += generic::kThreads) {
            float sum_q = 0.0f, sum_k = 0.0f, sum_g = 0.0f;
            for (std::uint64_t tile = 0; tile < call.tiles; ++tile) {
                const std::uint64_t base  = ((h * call.tiles + tile) * call.tokens + t) * call.key + row;
                sum_q                    += call.dq_partial[base];
                sum_k                    += call.dk_partial[base];
                sum_g                    += call.dg_partial[base];
            }
            // The normalization's adjoint: x = y / r gives r * (dy - y * (y . dy)); without it the rows are
            // their own normalized selves.
            const std::uint64_t index = offsets.q_base + t * offsets.q_step + row;
            const float dq =
                call.l2norm ? q_factor * (sum_q - queryRow(call, offsets, t, row, false) * dots[0]) : sum_q;
            const float dk = call.l2norm ? k_factor * (sum_k - queryRow(call, offsets, t, row, true) * dots[1]) : sum_k;
            generic::storeElement(call.dq, index, call.types[KdaBackwardProblem::kDq], dq);
            generic::storeElement(call.dk, index, call.types[KdaBackwardProblem::kDk], dk);
            if (call.gate) {
                const float g  = generic::loadElement(call.g, index, call.types[KdaBackwardProblem::kG]);
                sum_g         *= generic::gateDerivative(g, a_log, call.dt_bias[h * call.key + row], call.lower_bound);
                // The gate's parameter gradients sum this in FP32: dg carries it rounded to g's dtype.
                call.gate_partial[(h * call.tokens + t) * call.key + row] = sum_g;
            }
            generic::storeElement(call.dg, index, call.types[KdaBackwardProblem::kDg], sum_g);
        }
        if (tid == 0) {
            float sum_beta = 0.0f;
            for (std::uint64_t tile = 0; tile < call.tiles; ++tile) {
                sum_beta += call.dbeta_partial[(h * call.tiles + tile) * call.tokens + t];
            }
            generic::storeElement(call.dbeta,
                                  offsets.beta_base + t * offsets.beta_step,
                                  call.types[KdaBackwardProblem::kDBeta],
                                  sum_beta);
        }
    }
}

// A block per head: the gate's parameter gradients, which sum over the tokens of the gate's raw gradient
// the sum kernel left in FP32: ddt_bias per channel and da_log as the whole head's sum.
__global__ void genericKdaGateKernel(GenericKdaBackwardCall call) {
    __shared__ generic::ColumnSums sums;
    const unsigned tid = threadIdx.x;
    for (std::uint64_t h = blockIdx.x; h < call.heads; h += gridDim.x) {
        float total[1] = {0.0f};
        for (std::uint64_t row = tid; row < call.key; row += generic::kThreads) {
            float sum_bias = 0.0f, sum_a = 0.0f;
            const float bias = call.dt_bias[h * call.key + row];
            for (std::uint64_t t = 0; t < call.tokens; ++t) {
                const std::uint64_t index = (t * call.heads + h) * call.key + row;
                const float raw           = call.gate_partial[(h * call.tokens + t) * call.key + row];
                const float argument  = generic::loadElement(call.g, index, call.types[KdaBackwardProblem::kG]) + bias;
                sum_bias             += raw;
                sum_a                += raw * argument;
            }
            call.ddt_bias[h * call.key + row]  = sum_bias;
            total[0]                          += sum_a;
        }
        generic::columnSums(total, sums);
        if (tid == 0) { call.da_log[h] = total[0]; }
    }
}

template<unsigned Rows>
void launchRows(const GenericKdaBackwardCall& call, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(std::min(static_cast<std::uint64_t>(call.seqs) * call.heads, kMaxGrid)),
                    static_cast<unsigned>(std::min(call.tiles, kMaxGrid)));
    genericKdaBackwardKernel<Rows><<<grid, generic::kThreads, 0, stream>>>(call);
}

void launch(const GenericKdaBackwardCall& call, hipStream_t stream) {
    if (call.has_cu) { genericKdaTablesKernel<<<1, generic::kThreads, 0, stream>>>(call); }
    switch (call.rows) {
        case 1: launchRows<1>(call, stream); break;
        case 2: launchRows<2>(call, stream); break;
        case 4: launchRows<4>(call, stream); break;
        case 8: launchRows<8>(call, stream); break;
        case 16: launchRows<16>(call, stream); break;
        case 32: launchRows<32>(call, stream); break;
        default: launchRows<64>(call, stream); break;
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
    if (call.cp_phase == 1) { return; }  // the summary: dh0 is its only output
    const dim3 sum_grid(static_cast<unsigned>(std::min(call.tokens * call.heads, kMaxGrid)));
    genericKdaBackwardSumKernel<<<sum_grid, generic::kThreads, 0, stream>>>(call);
    if (call.gate) {
        const dim3 gate_grid(static_cast<unsigned>(std::min(call.heads, kMaxGrid)));
        genericKdaGateKernel<<<gate_grid, generic::kThreads, 0, stream>>>(call);
    }
    FTRAIN_CHECK_HIP(hipGetLastError);
}

}  // namespace

bool GenericKdaBackward::isApplicable(const KdaBackwardProblem& problem) {
    using P = KdaBackwardProblem;
    return generic::portsLoadable(problem, P::kCuSeqlens) &&
           static_cast<std::uint64_t>(problem.getShape().key_dim) <= generic::kThreads * generic::kMaxRows &&
           generic::fp32Ports(problem,
                              {P::kALog,
                               P::kDtBias,
                               P::kQRstd,
                               P::kKRstd,
                               P::kDALog,
                               P::kDDtBias,
                               P::kInitialState,
                               P::kDht,
                               P::kDh0});
}

GenericKdaBackward::GenericKdaBackward(const KdaBackwardProblem& problem) {
    using P               = KdaBackwardProblem;
    const KdaShape& shape = problem.getShape();
    call_.q               = problem.getMemory(P::kQ);
    call_.k               = problem.getMemory(P::kK);
    call_.v               = problem.getMemory(P::kV);
    call_.g               = problem.getMemory(P::kG);
    call_.beta            = problem.getMemory(P::kBeta);
    call_.grad_output     = problem.getMemory(P::kDO);
    call_.a_log           = static_cast<const float*>(problem.getMemory(P::kALog));
    call_.dt_bias         = static_cast<const float*>(problem.getMemory(P::kDtBias));
    call_.cu_seqlens      = static_cast<const int*>(problem.getMemory(P::kCuSeqlens));
    call_.q_rstd          = problem.getMemory(P::kQRstd);
    call_.k_rstd          = problem.getMemory(P::kKRstd);
    call_.qn              = problem.getMemory(P::kQn);
    call_.kn              = problem.getMemory(P::kKn);
    call_.dq              = problem.getMemory(P::kDq);
    call_.dk              = problem.getMemory(P::kDk);
    call_.dv              = problem.getMemory(P::kDv);
    call_.dg              = problem.getMemory(P::kDg);
    call_.dbeta           = problem.getMemory(P::kDBeta);
    call_.da_log          = static_cast<float*>(problem.getMemory(P::kDALog));
    call_.ddt_bias        = static_cast<float*>(problem.getMemory(P::kDDtBias));
    call_.initial_state   = static_cast<const float*>(problem.getMemory(P::kInitialState));
    call_.dht             = static_cast<const float*>(problem.getMemory(P::kDht));
    call_.dh0             = static_cast<float*>(problem.getMemory(P::kDh0));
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
    call_.use_qn                    = !problem.hasMemory(P::kQ);
    call_.cp_phase                  = attributes.getCpPhase();
    call_.tiles                     = (call_.value + kColumns - 1) / kColumns;
    call_.stride                    = generic::stateStride(
        generic::product({call_.heads, call_.tiles, call_.tokens, call_.key, kColumns, sizeof(float)}));
    // Every sequence keeps at most ceil(length / stride) chunks, T / stride + N over all of them.
    call_.bound =
        (call_.tokens + call_.stride - 1) / call_.stride + (call_.has_cu ? static_cast<std::uint64_t>(call_.seqs) : 0);
    const std::uint64_t tables = call_.has_cu ? (static_cast<std::uint64_t>(call_.seqs) + 1) * sizeof(int) : 0;
    const std::uint64_t states =
        generic::product({call_.heads, call_.tiles, call_.bound, call_.key, kColumns, sizeof(float)});
    const std::uint64_t partials =
        generic::product({call_.heads, call_.tiles, call_.tokens, 3 * call_.key + 1, sizeof(float)});
    // With the gate, the raw gate gradients [head][t][K] the parameter gradients sum in FP32.
    const std::uint64_t gate = call_.gate ? generic::product({call_.heads, call_.tokens, call_.key, sizeof(float)}) : 0;
    workspace_bytes_         = tables + states + partials + gate + 16;
}

void GenericKdaBackward::execute(void* workspace, uint64_t, hipStream_t stream) const {
    if (call_.cp_phase == 4) { return; }  // the preprocessing alone: nothing is read of this phase
    GenericKdaBackwardCall call      = call_;
    auto* base                       = static_cast<char*>(detail::alignTo16(workspace));
    const std::uint64_t tables       = call.has_cu ? (static_cast<std::uint64_t>(call.seqs) + 1) * sizeof(int) : 0;
    call.tables                      = reinterpret_cast<int*>(base);
    call.states                      = reinterpret_cast<float*>(base + tables);
    const std::uint64_t row_partials = call.heads * call.tiles * call.tokens * call.key;
    call.dq_partial                  = call.states + call.heads * call.tiles * call.bound * call.key * kColumns;
    call.dk_partial                  = call.dq_partial + row_partials;
    call.dg_partial                  = call.dk_partial + row_partials;
    call.dbeta_partial               = call.dg_partial + row_partials;
    // dbeta's partials are one a (head, tile, token): the raw gate gradients [head][t][K] come after them.
    call.gate_partial = call.dbeta_partial + call.heads * call.tiles * call.tokens;
    launch(call, stream);
}

}  // namespace kda
}  // namespace ftrain
