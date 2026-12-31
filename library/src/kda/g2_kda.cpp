// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <initializer_list>
#include <type_traits>

#include "flash_train/kda/g2_kda.hpp"

namespace ftrain {
namespace kda {
namespace {

constexpr std::int64_t kHeadDim  = 128;
constexpr std::int64_t kMaxElems = (std::int64_t{1} << 31) - 1;

struct PortRequirement final {
    std::size_t port;
    FTrainDataType type;
    std::size_t align;
};

// The shared value checklist: architecture, head dims, size limits, dtypes and per-port alignment matching
// the widest memory access the G2 kernels issue on each port.
template<typename Problem>
bool checkCommon(const Problem& problem, std::initializer_list<PortRequirement> ports) {
    const Device& device = problem.getDevice();
    if (device.arch != "gfx936" && !(device.arch == "gfx938" && kda_g2::gfx938KernelsUsable(device.id))) {
        return false;
    }
    const KdaShape& shape = problem.getShape();
    if (shape.key_dim != kHeadDim || shape.value_dim != kHeadDim) { return false; }
    if (shape.tokens * shape.heads * kHeadDim > kMaxElems) { return false; }
    const KdaAttributes& attributes = problem.getAttributes();
    if (attributes.isGateInKernel() && !(attributes.getLowerBound() >= -5.0F && attributes.getLowerBound() < 0.0F)) {
        return false;
    }
    for (const auto& [port, want, align] : ports) {
        if (!problem.hasMemory(port)) { continue; }
        if (problem.getDataType(port) != want) { return false; }
        if (reinterpret_cast<std::uintptr_t>(problem.getMemory(port)) % align != 0) { return false; }
    }
    return true;
}

FTrainDataType gateType(const KdaAttributes& attributes) {
    return attributes.isGateInKernel() ? FTRAIN_DATA_TYPE_BF16 : FTRAIN_DATA_TYPE_FP32;
}

// The state port's three regions (bf16 elements per chunk-head): bN(h) 16384 | v_new native
// 8192 | v_new A-natural 8192. Null base -> all null (the state is not exchanged).
template<typename Ptr>
void splitState(Ptr base, const kda_g2::Shape& s, Ptr& hbn, Ptr& vn, Ptr& anv) {
    using Byte    = std::conditional_t<std::is_const_v<std::remove_pointer_t<Ptr>>, const char, char>;
    const auto ch = static_cast<std::uint64_t>(s.chunks()) * static_cast<std::uint64_t>(s.heads);
    Byte* b       = static_cast<Byte*>(base);
    hbn           = base == nullptr ? nullptr : static_cast<Ptr>(b);
    vn            = base == nullptr ? nullptr : static_cast<Ptr>(b + ch * 16384 * 2);
    anv           = base == nullptr ? nullptr : static_cast<Ptr>(b + ch * (16384 + 8192) * 2);
}

kda_g2::Shape makeShape(const KdaShape& shape, const KdaAttributes& attributes, bool has_cu) {
    kda_g2::Shape s;
    s.tokens         = shape.tokens;
    s.heads          = shape.heads;
    s.seqs           = shape.seqs;
    s.has_cu_seqlens = has_cu;
    s.l2norm_qk      = attributes.isL2NormQk();
    s.gate_in_kernel = attributes.isGateInKernel();
    s.cp_phase       = attributes.getCpPhase();
    return s;
}

}  // namespace

// ---------------------------------------------------------------- forward

bool G2KdaForward::isApplicable(const KdaForwardProblem& problem) {
    using P                   = KdaForwardProblem;
    const FTrainDataType bf16 = FTRAIN_DATA_TYPE_BF16, fp32 = FTRAIN_DATA_TYPE_FP32;
    const auto& attrs         = problem.getAttributes();
    const std::size_t g_align = attrs.isGateInKernel() ? 4 : 8;
    return checkCommon(problem,
                       {
                           {P::kQ,            bf16,                   8      },
                           {P::kK,            bf16,                   8      },
                           {P::kV,            bf16,                   8      },
                           {P::kG,            gateType(attrs),        g_align},
                           {P::kBeta,         fp32,                   4      },
                           {P::kALog,         fp32,                   4      },
                           {P::kDtBias,       fp32,                   8      },
                           {P::kCuSeqlens,    FTRAIN_DATA_TYPE_INT32, 4      },
                           {P::kO,            bf16,                   8      },
                           {P::kQRstd,        fp32,                   4      },
                           {P::kKRstd,        fp32,                   4      },
                           {P::kAqk,          bf16,                   8      },
                           {P::kAkk,          bf16,                   8      },
                           {P::kQn,           bf16,                   8      },
                           {P::kKn,           bf16,                   8      },
                           {P::kH,            bf16,                   16     },
                           {P::kState,        bf16,                   16     },
                           {P::kInitialState, fp32,                   4      },
                           {P::kFinalState,   fp32,                   4      }
    });
}

G2KdaForward::G2KdaForward(const KdaForwardProblem& problem) {
    using P                         = KdaForwardProblem;
    const KdaAttributes& attributes = problem.getAttributes();
    shape_                          = makeShape(problem.getShape(), attributes, problem.hasMemory(P::kCuSeqlens));
    args_.q                         = problem.getMemory(P::kQ);
    args_.k                         = problem.getMemory(P::kK);
    args_.v                         = problem.getMemory(P::kV);
    args_.g                         = problem.getMemory(P::kG);
    args_.beta                      = problem.getMemory(P::kBeta);
    args_.a_log                     = problem.getMemory(P::kALog);
    args_.dt_bias                   = problem.getMemory(P::kDtBias);
    args_.cu_seqlens                = static_cast<const int*>(problem.getMemory(P::kCuSeqlens));
    args_.o                         = problem.getMemory(P::kO);
    args_.q_rstd                    = problem.getMemory(P::kQRstd);
    args_.k_rstd                    = problem.getMemory(P::kKRstd);
    args_.aqk                       = problem.getMemory(P::kAqk);
    args_.akk                       = problem.getMemory(P::kAkk);
    args_.qn                        = problem.getMemory(P::kQn);
    args_.kn                        = problem.getMemory(P::kKn);
    args_.saved_h                   = problem.getMemory(P::kH);
    splitState<void*>(problem.getMemory(P::kState), shape_, args_.state_hbn, args_.state_vn, args_.state_anv);
    args_.initial_state = problem.getMemory(P::kInitialState);
    args_.final_state   = problem.getMemory(P::kFinalState);
    args_.scale         = attributes.getScale();
    args_.lower_bound   = attributes.getLowerBound();
}

// ---------------------------------------------------------------- backward

bool G2KdaBackward::isApplicable(const KdaBackwardProblem& problem) {
    using P                   = KdaBackwardProblem;
    const FTrainDataType bf16 = FTRAIN_DATA_TYPE_BF16, fp32 = FTRAIN_DATA_TYPE_FP32;
    const auto& attrs         = problem.getAttributes();
    const FTrainDataType gt   = gateType(attrs);
    const std::size_t g_align = attrs.isGateInKernel() ? 4 : 8;
    return checkCommon(problem,
                       {
                           {P::kDO,           bf16,                   8      },
                           {P::kQ,            bf16,                   8      },
                           {P::kK,            bf16,                   8      },
                           {P::kV,            bf16,                   8      },
                           {P::kG,            gt,                     g_align},
                           {P::kBeta,         fp32,                   4      },
                           {P::kALog,         fp32,                   4      },
                           {P::kDtBias,       fp32,                   8      },
                           {P::kCuSeqlens,    FTRAIN_DATA_TYPE_INT32, 4      },
                           {P::kQRstd,        fp32,                   4      },
                           {P::kKRstd,        fp32,                   4      },
                           {P::kAqk,          bf16,                   8      },
                           {P::kAkk,          bf16,                   8      },
                           {P::kQn,           bf16,                   8      },
                           {P::kKn,           bf16,                   8      },
                           {P::kDq,           bf16,                   8      },
                           {P::kDk,           bf16,                   8      },
                           {P::kDv,           bf16,                   8      },
                           {P::kDg,           gt,                     16     },
                           {P::kDBeta,        fp32,                   4      },
                           {P::kDALog,        fp32,                   4      },
                           {P::kDDtBias,      fp32,                   4      },
                           {P::kH,            bf16,                   16     },
                           {P::kState,        bf16,                   16     },
                           {P::kInitialState, fp32,                   4      },
                           {P::kDht,          fp32,                   4      },
                           {P::kDh0,          fp32,                   4      }
    });
}

G2KdaBackward::G2KdaBackward(const KdaBackwardProblem& problem) {
    using P                         = KdaBackwardProblem;
    const KdaAttributes& attributes = problem.getAttributes();
    shape_                          = makeShape(problem.getShape(), attributes, problem.hasMemory(P::kCuSeqlens));
    shape_.has_state                = problem.hasMemory(P::kState);
    shape_.has_saved_h              = problem.hasMemory(P::kH);
    // dq | dk as one buffer (dk right after dq, 16-byte aligned for fp32 vector loads) host the gate scratch
    // when qn / kn need no staging.
    const auto row_bytes = static_cast<std::uintptr_t>(problem.getShape().tokens * problem.getShape().heads * 128 * 2);
    shape_.g_in_dqdk     = problem.hasMemory(P::kQn) && problem.hasMemory(P::kDq) && problem.hasMemory(P::kDk) &&
                       reinterpret_cast<std::uintptr_t>(problem.getMemory(P::kDq)) % 16 == 0 &&
                       reinterpret_cast<std::uintptr_t>(problem.getMemory(P::kDk)) ==
                           reinterpret_cast<std::uintptr_t>(problem.getMemory(P::kDq)) + row_bytes;
    args_.d_o        = problem.getMemory(P::kDO);
    args_.q          = problem.getMemory(P::kQ);
    args_.k          = problem.getMemory(P::kK);
    args_.v          = problem.getMemory(P::kV);
    args_.g          = problem.getMemory(P::kG);
    args_.beta       = problem.getMemory(P::kBeta);
    args_.a_log      = problem.getMemory(P::kALog);
    args_.dt_bias    = problem.getMemory(P::kDtBias);
    args_.cu_seqlens = static_cast<const int*>(problem.getMemory(P::kCuSeqlens));
    args_.q_rstd     = problem.getMemory(P::kQRstd);
    args_.k_rstd     = problem.getMemory(P::kKRstd);
    args_.aqk        = problem.getMemory(P::kAqk);
    args_.akk        = problem.getMemory(P::kAkk);
    args_.qn         = problem.getMemory(P::kQn);
    args_.kn         = problem.getMemory(P::kKn);
    args_.dq         = problem.getMemory(P::kDq);
    args_.dk         = problem.getMemory(P::kDk);
    args_.dv         = problem.getMemory(P::kDv);
    args_.dg         = problem.getMemory(P::kDg);
    args_.dbeta      = problem.getMemory(P::kDBeta);
    args_.da_log     = problem.getMemory(P::kDALog);
    args_.ddt_bias   = problem.getMemory(P::kDDtBias);
    args_.saved_h    = problem.getMemory(P::kH);
    splitState<const void*>(problem.getMemory(P::kState), shape_, args_.state_hbn, args_.state_vn, args_.state_anv);
    args_.initial_state = problem.getMemory(P::kInitialState);
    args_.dht           = problem.getMemory(P::kDht);
    args_.dh0           = problem.getMemory(P::kDh0);
    args_.scale         = attributes.getScale();
    args_.lower_bound   = attributes.getLowerBound();
}

}  // namespace kda
}  // namespace ftrain
