// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_FWD_FAMILY_HPP_
#define FTRAIN_FAMILY_THD_COMPRESSOR_COMPACT_FWD_FAMILY_HPP_

#include <memory>
#include <vector>

#include "flash_train/pattern.hpp"
#include "flash_train/ops_args.hpp"
#include "flash_train/family/thd_compressor_compact_fwd/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

struct ThdCompressorCompactFwdFamily {
    using Problem = ThdCompressorCompactFwdProblem;

    struct Roles {
        Pattern pattern;
        FTrainTensorId hidden;
        FTrainTensorId halo;
        FTrainTensorId cu_seqlens;
        FTrainTensorId compact;
        FTrainTensorId group_ids;
        FTrainTensorId positions;
        FTrainTensorId local_cu;
        FTrainTensorId local_cu_comp;
        FTrainTensorId global_cu_comp;
        FTrainTensorId global_start;
        FTrainTensorId ratio;
        FTrainTensorId compressor_halo;
        FTrainThdCompressorCompactFwdOpId thd_compressor_compact_fwd;
    };

    static const Roles& makeRoles() {
        static const Roles roles = [] {
            PatternBuilder pattern;
            const FTrainTensorId hidden          = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId halo            = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId cu_seqlens      = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compact         = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId group_ids       = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId positions       = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId local_cu        = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId local_cu_comp   = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId global_cu_comp  = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId global_start    = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId ratio           = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compressor_halo = pattern.addOperand<OperandKind::kTensor>();
            const FTrainThdCompressorCompactFwdOpId thd_compressor_compact_fwd =
                pattern.addOperation<OperationKind::kThdCompressorCompactFwd>(
                    hidden, halo, cu_seqlens, compact, group_ids, positions, local_cu, local_cu_comp, global_cu_comp,
                    global_start, ratio, compressor_halo);
            return Roles{pattern.buildPattern(),
                         hidden,
                         halo,
                         cu_seqlens,
                         compact,
                         group_ids,
                         positions,
                         local_cu,
                         local_cu_comp,
                         global_cu_comp,
                         global_start,
                         ratio,
                         compressor_halo,
                         thd_compressor_compact_fwd};
        }();
        return roles;
    }

    static Pattern makePattern() { return makeRoles().pattern; }

    static std::vector<std::shared_ptr<const Primitive<ThdCompressorCompactFwdProblem>>> makeRecords();

    static ThdCompressorCompactFwdProblem makeProblem(const Args& args) {
        const Roles& roles = makeRoles();
        return ThdCompressorCompactFwdProblem{
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.hidden))),
            std::get<Tensor>(*args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.halo))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.cu_seqlens))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compact))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.group_ids))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.positions))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.local_cu))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.local_cu_comp))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.global_cu_comp))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.global_start))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.ratio))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compressor_halo))),
            std::get<ThdCompressorCompactFwdAttributes>(
                *args.getOpArgument(OperationTraits<OperationKind::kThdCompressorCompactFwd>::createPatternOperationId(
                    roles.thd_compressor_compact_fwd)))};
    }
};

}  // namespace ftrain

#endif
