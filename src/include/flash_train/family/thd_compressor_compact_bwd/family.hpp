// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_BWD_FAMILY_HPP_
#define FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_BWD_FAMILY_HPP_

#include <memory>
#include <vector>

#include "flash_train/pattern.hpp"
#include "flash_train/ops_args.hpp"
#include "flash_train/family/thd_compressor_compact_bwd/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

struct ThdCompressorCompactBwdFamily {
    using Problem = ThdCompressorCompactBwdProblem;

    struct Roles {
        Pattern pattern;
        FTrainTensorId grad_compact;
        FTrainTensorId cu_seqlens;
        FTrainTensorId grad_hidden;
        FTrainTensorId grad_halo;
        FTrainTensorId global_start;
        FTrainTensorId ratio;
        FTrainTensorId compressor_halo;
        FTrainThdCompressorCompactBwdOpId thd_compressor_compact_bwd;
    };

    static const Roles& makeRoles() {
        static const Roles roles = [] {
            PatternBuilder pattern;
            const FTrainTensorId grad_compact    = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId cu_seqlens      = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId grad_hidden     = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId grad_halo       = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId global_start    = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId ratio           = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compressor_halo = pattern.addOperand<OperandKind::kTensor>();
            const FTrainThdCompressorCompactBwdOpId thd_compressor_compact_bwd =
                pattern.addOperation<OperationKind::kThdCompressorCompactBwd>(
                    grad_compact, cu_seqlens, grad_hidden, grad_halo, global_start, ratio, compressor_halo);
            return Roles{pattern.buildPattern(),
                         grad_compact,
                         cu_seqlens,
                         grad_hidden,
                         grad_halo,
                         global_start,
                         ratio,
                         compressor_halo,
                         thd_compressor_compact_bwd};
        }();
        return roles;
    }

    static Pattern makePattern() { return makeRoles().pattern; }

    static std::vector<std::shared_ptr<const Primitive<ThdCompressorCompactBwdProblem>>> makeRecords();

    static ThdCompressorCompactBwdProblem makeProblem(const Args& args) {
        const Roles& roles = makeRoles();
        return ThdCompressorCompactBwdProblem{
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.grad_compact))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.cu_seqlens))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.grad_hidden))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.grad_halo))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.global_start))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.ratio))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compressor_halo))),
            std::get<ThdCompressorCompactBwdAttributes>(
                *args.getOpArgument(OperationTraits<OperationKind::kThdCompressorCompactBwd>::createPatternOperationId(
                    roles.thd_compressor_compact_bwd)))};
    }
};

}  // namespace ftrain

#endif
