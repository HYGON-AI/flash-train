// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "flash_train/error.hpp"
#include "flash_train/gdn/gdn2_forward.hpp"
#include "flash_train/gdn/gdn2_forward/generic_gdn2_forward.hpp"
#include "flash_train/gdn/generic_tile.hpp"

namespace ftrain {
namespace gdn {

namespace {

constexpr unsigned kColumns      = generic::kColumns;
constexpr std::uint64_t kMaxGrid = 65535;

// A block per (b, hv) and four columns of the state: the state from zero, each step's per-channel decay,
// the erased key's prediction, the correction towards what the write gate lets of v, and the output.
template<unsigned Rows>
__global__ void genericGdn2ForwardKernel(GenericGdn2ForwardCall call) {
    __shared__ generic::ColumnSums sums;
    const unsigned tid        = threadIdx.x;
    const std::uint64_t tiles = (call.value + kColumns - 1) / kColumns;
    for (std::uint64_t bh = blockIdx.x; bh < call.batch * call.value_heads; bh += gridDim.x) {
        const generic::OperandOffsets offsets =
            generic::operandOffsets(bh, call.sequence, call.heads, call.value_heads, call.key, call.value);
        for (std::uint64_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
            const std::uint64_t column = tile * kColumns;
            float state[Rows][kColumns];
            for (unsigned r = 0; r < Rows; ++r) {
                for (unsigned c = 0; c < kColumns; ++c) { state[r][c] = 0.0f; }
            }
            for (std::uint64_t t = 0; t < call.sequence; ++t) {
                float k[Rows], erased[Rows], q[Rows], v[kColumns], write[kColumns];
                for (unsigned r = 0; r < Rows; ++r) {
                    const std::uint64_t row  = tid + generic::kThreads * r;
                    const std::uint64_t gate = offsets.c_base + t * offsets.c_step + row;
                    const std::uint64_t key  = offsets.q_base + t * offsets.q_step + row;
                    const bool live          = row < call.key;
                    k[r]                     = live ? generic::loadElement(call.k, key, call.types[1]) : 0.0f;
                    // The decay is per channel: each row of the state ages at its own rate.
                    const float decay = expf(live ? generic::loadElement(call.g, gate, call.types[3]) : 0.0f);
                    erased[r]         = k[r] * (live ? generic::loadElement(call.b, gate, call.types[4]) : 0.0f);
                    q[r]              = live ? generic::loadElement(call.q, key, call.types[0]) : 0.0f;
                    for (unsigned c = 0; c < kColumns; ++c) { state[r][c] *= decay; }
                }
                for (unsigned c = 0; c < kColumns; ++c) {
                    const std::uint64_t index = offsets.v_base + t * offsets.v_step + column + c;
                    const bool live           = column + c < call.value;
                    v[c]                      = live ? generic::loadElement(call.v, index, call.types[2]) : 0.0f;
                    write[c]                  = live ? generic::loadElement(call.w, index, call.types[5]) : 0.0f;
                }
                // The decayed state predicts the written v: each column the dot of the erased key with it.
                float prediction[kColumns];
                for (unsigned c = 0; c < kColumns; ++c) { prediction[c] = 0.0f; }
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) { prediction[c] += erased[r] * state[r][c]; }
                }
                generic::columnSums(prediction, sums);
                // The correction towards what the write gate lets of v, then the output.
                float output[kColumns];
                for (unsigned c = 0; c < kColumns; ++c) { output[c] = 0.0f; }
                for (unsigned r = 0; r < Rows; ++r) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        state[r][c] += k[r] * (write[c] * v[c] - prediction[c]);
                        output[c]   += q[r] * state[r][c];
                    }
                }
                generic::columnSums(output, sums);
                if (tid == 0) {
                    for (unsigned c = 0; c < kColumns; ++c) {
                        if (column + c < call.value) {
                            generic::storeElement(call.out,
                                                  offsets.v_base + t * offsets.v_step + column + c,
                                                  call.types[6],
                                                  call.scale * output[c]);
                        }
                    }
                }
            }
        }
    }
}

template<unsigned Rows>
void launchRows(const GenericGdn2ForwardCall& call, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(std::min(call.batch * call.value_heads, kMaxGrid)),
                    static_cast<unsigned>(std::min((call.value + kColumns - 1) / kColumns, kMaxGrid)));
    genericGdn2ForwardKernel<Rows><<<grid, generic::kThreads, 0, stream>>>(call);
}

void launch(const GenericGdn2ForwardCall& call, hipStream_t stream) {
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
}

}  // namespace

bool GenericGdn2Forward::isApplicable(const Gdn2ForwardProblem& problem) {
    return generic::portsLoadable(problem) && problem.getK() <= generic::kThreads * generic::kMaxRows;
}

GenericGdn2Forward::GenericGdn2Forward(const Gdn2ForwardProblem& problem) {
    call_.q   = problem.getMemory(0);
    call_.k   = problem.getMemory(1);
    call_.v   = problem.getMemory(2);
    call_.g   = problem.getMemory(3);
    call_.b   = problem.getMemory(4);
    call_.w   = problem.getMemory(5);
    call_.out = problem.getMemory(6);
    for (std::size_t index = 0; index < 7; ++index) { call_.types[index] = problem.getDataType(index); }
    call_.batch       = problem.getB();
    call_.sequence    = problem.getS();
    call_.heads       = problem.getH();
    call_.value_heads = problem.getHV();
    call_.key         = problem.getK();
    call_.value       = problem.getV();
    call_.rows        = generic::rowsPerThread(problem.getK());
    call_.scale       = problem.getScale();
}

void GenericGdn2Forward::execute(void*, uint64_t, hipStream_t stream) const { launch(call_, stream); }

}  // namespace gdn
}  // namespace ftrain
