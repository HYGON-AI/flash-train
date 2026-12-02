// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_COMPRESSOR_RANK_ROW_FAMILY_HPP_
#define FTRAIN_FAMILY_THD_COMPRESSOR_RANK_ROW_FAMILY_HPP_

#include <memory>
#include <vector>

#include "flash_train/pattern.hpp"
#include "flash_train/ops_args.hpp"
#include "flash_train/family/thd_compressor_rank_row/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

struct ThdCompressorRankRowFamily {
    using Problem = ThdCompressorRankRowProblem;

    struct Roles {
        Pattern pattern;
        FTrainTensorId cu_seqlens;
        FTrainTensorId cu_seqlens_comp;
        FTrainTensorId rank_rows;
        FTrainTensorId local_rows;
        FTrainTensorId cp_size;
        FTrainTensorId ratio;
        FTrainTensorId compressor_halo;
        FTrainTensorId capacity;
        FTrainThdCompressorRankRowOpId thd_compressor_rank_row;
    };

    static const Roles& makeRoles() {
        static const Roles roles = [] {
            PatternBuilder pattern;
            const FTrainTensorId cu_seqlens      = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId cu_seqlens_comp = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId rank_rows       = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId local_rows      = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId cp_size         = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId ratio           = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compressor_halo = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId capacity        = pattern.addOperand<OperandKind::kTensor>();
            const FTrainThdCompressorRankRowOpId thd_compressor_rank_row =
                pattern.addOperation<OperationKind::kThdCompressorRankRow>(
                    cu_seqlens, cu_seqlens_comp, rank_rows, local_rows, cp_size, ratio, compressor_halo, capacity);
            return Roles{
                pattern.buildPattern(), cu_seqlens, cu_seqlens_comp,        rank_rows, local_rows, cp_size, ratio,
                compressor_halo,        capacity,   thd_compressor_rank_row};
        }();
        return roles;
    }

    static Pattern makePattern() { return makeRoles().pattern; }

    static std::vector<std::shared_ptr<const Primitive<ThdCompressorRankRowProblem>>> makeRecords();

    static ThdCompressorRankRowProblem makeProblem(const Args& args) {
        const Roles& roles = makeRoles();
        return ThdCompressorRankRowProblem{
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.cu_seqlens))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.cu_seqlens_comp))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.rank_rows))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.local_rows))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.cp_size))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.ratio))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compressor_halo))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.capacity))),
            std::get<ThdCompressorRankRowAttributes>(
                *args.getOpArgument(OperationTraits<OperationKind::kThdCompressorRankRow>::createPatternOperationId(
                    roles.thd_compressor_rank_row)))};
    }
};

}  // namespace ftrain

#endif
