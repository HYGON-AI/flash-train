// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_THD_ATTENTION_INDICES_FAMILY_HPP_
#define FTRAIN_FAMILY_THD_ATTENTION_INDICES_FAMILY_HPP_

#include <memory>
#include <vector>

#include "flash_train/pattern.hpp"
#include "flash_train/ops_args.hpp"
#include "flash_train/family/thd_attention_indices/problem.hpp"
#include "flash_train/primitive.hpp"

namespace ftrain {

struct ThdAttentionIndicesFamily {
    using Problem = ThdAttentionIndicesProblem;

    struct Roles {
        Pattern pattern;
        FTrainTensorId cu_seqlens;
        FTrainTensorId cu_unpadded;
        FTrainTensorId cu_compressed;
        FTrainTensorId compressed_topk;
        FTrainTensorId seq_to_rank_row;
        FTrainTensorId indices;
        FTrainTensorId topk_length;
        FTrainTensorId physical_rows;
        FTrainTensorId padding_mask;
        FTrainTensorId window_indices;
        FTrainTensorId global_start;
        FTrainTensorId window_halo;
        FTrainTensorId window_size;
        FTrainTensorId ratio;
        FTrainTensorId compressed_width;
        FTrainTensorId sequence_major_rows;
        FTrainTensorId compressed_rows;
        FTrainTensorId compressed_base;
        FTrainTensorId for_indexer_loss;
        FTrainTensorId compressed_is_sequence_major;
        FTrainTensorId compressed_topk_is_physical;
        FTrainTensorId mask_padding_rows;
        FTrainThdAttentionIndicesOpId thd_attention_indices;
    };

    static const Roles& makeRoles() {
        static const Roles roles = [] {
            PatternBuilder pattern;
            const FTrainTensorId cu_seqlens                   = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId cu_unpadded                  = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId cu_compressed                = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compressed_topk              = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId seq_to_rank_row              = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId indices                      = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId topk_length                  = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId physical_rows                = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId padding_mask                 = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId window_indices               = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId global_start                 = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId window_halo                  = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId window_size                  = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId ratio                        = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compressed_width             = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId sequence_major_rows          = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compressed_rows              = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compressed_base              = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId for_indexer_loss             = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compressed_is_sequence_major = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId compressed_topk_is_physical  = pattern.addOperand<OperandKind::kTensor>();
            const FTrainTensorId mask_padding_rows            = pattern.addOperand<OperandKind::kTensor>();
            const FTrainThdAttentionIndicesOpId thd_attention_indices =
                pattern.addOperation<OperationKind::kThdAttentionIndices>(
                    cu_seqlens, cu_unpadded, cu_compressed, compressed_topk, seq_to_rank_row, indices, topk_length,
                    physical_rows, padding_mask, window_indices, global_start, window_halo, window_size, ratio,
                    compressed_width, sequence_major_rows, compressed_rows, compressed_base, for_indexer_loss,
                    compressed_is_sequence_major, compressed_topk_is_physical, mask_padding_rows);
            return Roles{pattern.buildPattern(),
                         cu_seqlens,
                         cu_unpadded,
                         cu_compressed,
                         compressed_topk,
                         seq_to_rank_row,
                         indices,
                         topk_length,
                         physical_rows,
                         padding_mask,
                         window_indices,
                         global_start,
                         window_halo,
                         window_size,
                         ratio,
                         compressed_width,
                         sequence_major_rows,
                         compressed_rows,
                         compressed_base,
                         for_indexer_loss,
                         compressed_is_sequence_major,
                         compressed_topk_is_physical,
                         mask_padding_rows,
                         thd_attention_indices};
        }();
        return roles;
    }

    static Pattern makePattern() { return makeRoles().pattern; }

    static std::vector<std::shared_ptr<const Primitive<ThdAttentionIndicesProblem>>> makeRecords();

    static ThdAttentionIndicesProblem makeProblem(const Args& args) {
        const Roles& roles = makeRoles();
        return ThdAttentionIndicesProblem{
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.cu_seqlens))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.cu_unpadded))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.cu_compressed))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compressed_topk))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.seq_to_rank_row))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.indices))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.topk_length))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.physical_rows))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.padding_mask))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.window_indices))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.global_start))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.window_halo))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.window_size))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.ratio))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compressed_width))),
            std::get<Tensor>(*args.getOperand(
                OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.sequence_major_rows))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compressed_rows))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compressed_base))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.for_indexer_loss))),
            std::get<Tensor>(*args.getOperand(
                OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compressed_is_sequence_major))),
            std::get<Tensor>(*args.getOperand(
                OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.compressed_topk_is_physical))),
            std::get<Tensor>(
                *args.getOperand(OperandTraits<OperandKind::kTensor>::createPatternOperandId(roles.mask_padding_rows))),
            std::get<ThdAttentionIndicesAttributes>(
                *args.getOpArgument(OperationTraits<OperationKind::kThdAttentionIndices>::createPatternOperationId(
                    roles.thd_attention_indices)))};
    }
};

}  // namespace ftrain

#endif
