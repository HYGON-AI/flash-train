// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <limits>
#include <memory>

#include <gtest/gtest.h>

#include "flash_train/common.h"
#include "flash_train/error.hpp"
#include "flash_train/family/thd_compressor_compact_bwd/problem.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/fp32_thd_compressor_compact_bwd.hpp"
#include "flash_train/storage_view.hpp"
#include "flash_train/tensor.hpp"

namespace ftrain {
namespace {

struct ProblemPorts {
    alignas(16) unsigned char hidden_data[3 * 5 * 4]{};
    alignas(16) unsigned char halo_data[5 * 4]{};
    alignas(16) unsigned char compact_data[6 * 5 * 4]{};
    std::int32_t prefix_data[2]{};

    std::int64_t hidden_dims[2]{3, 5};
    std::int64_t halo_dims[2]{1, 5};
    std::int64_t compact_dims[2]{6, 5};
    std::int64_t prefix_dims[1]{2};

    std::int64_t global_start    = 3;
    std::int64_t ratio           = 2;
    std::int64_t compressor_halo = 1;

    void* grad_hidden                   = hidden_data;
    FTrainNumericType grad_hidden_type  = FTRAIN_NUMERIC_TYPE_FP32;
    FTrainIndexType grad_hidden_index   = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool grad_hidden_is_host            = false;
    void* grad_halo                     = halo_data;
    FTrainNumericType grad_halo_type    = FTRAIN_NUMERIC_TYPE_FP32;
    FTrainIndexType grad_halo_index     = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool grad_halo_is_host              = false;
    void* grad_compact                  = compact_data;
    FTrainNumericType grad_compact_type = FTRAIN_NUMERIC_TYPE_FP32;
    FTrainIndexType grad_compact_index  = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool grad_compact_is_host           = false;
    void* cu_seqlens                    = prefix_data;
    FTrainNumericType cu_seqlens_type   = FTRAIN_NUMERIC_TYPE_INT32;
    FTrainIndexType cu_seqlens_index    = FTRAIN_INDEX_TYPE_CONTINUOUS;
    bool cu_seqlens_is_host             = false;
    const std::int64_t* ratio_dims      = nullptr;
    std::uint8_t ratio_rank             = 0;
    FTrainNumericType ratio_type        = FTRAIN_NUMERIC_TYPE_INT64;
    bool ratio_is_host                  = true;
};

Tensor makeDeviceTensor(void* memory, const std::int64_t* dims, std::uint8_t rank, FTrainNumericType numeric_type,
                        FTrainIndexType index_type = FTRAIN_INDEX_TYPE_CONTINUOUS, bool is_host_memory = false) {
    FTrainStorageView view{};
    view.memory         = memory;
    view.dims           = dims;
    view.strides        = nullptr;
    view.num_dims       = rank;
    view.numeric_type   = numeric_type;
    view.index_type     = index_type;
    view.is_host_memory = is_host_memory;
    return Tensor{StorageView{view}};
}

Tensor makeHostScalar(const void* memory, FTrainNumericType numeric_type = FTRAIN_NUMERIC_TYPE_INT64,
                      const std::int64_t* dims = nullptr, std::uint8_t rank = 0, bool is_host_memory = true) {
    FTrainStorageView view{};
    view.memory         = const_cast<void*>(memory);
    view.dims           = dims;
    view.strides        = nullptr;
    view.num_dims       = rank;
    view.numeric_type   = numeric_type;
    view.index_type     = FTRAIN_INDEX_TYPE_CONTINUOUS;
    view.is_host_memory = is_host_memory;
    return Tensor{StorageView{view}};
}

ThdCompressorCompactBwdProblem makeProblem(const ProblemPorts& ports) {
    return ThdCompressorCompactBwdProblem{
        makeDeviceTensor(ports.grad_compact, ports.compact_dims, 2, ports.grad_compact_type, ports.grad_compact_index,
                         ports.grad_compact_is_host),
        makeDeviceTensor(ports.cu_seqlens, ports.prefix_dims, 1, ports.cu_seqlens_type, ports.cu_seqlens_index,
                         ports.cu_seqlens_is_host),
        makeDeviceTensor(ports.grad_hidden, ports.hidden_dims, 2, ports.grad_hidden_type, ports.grad_hidden_index,
                         ports.grad_hidden_is_host),
        makeDeviceTensor(ports.grad_halo, ports.halo_dims, 2, ports.grad_halo_type, ports.grad_halo_index,
                         ports.grad_halo_is_host),
        makeHostScalar(&ports.global_start),
        makeHostScalar(&ports.ratio, ports.ratio_type, ports.ratio_dims, ports.ratio_rank, ports.ratio_is_host),
        makeHostScalar(&ports.compressor_halo),
        ThdCompressorCompactBwdAttributes{}};
}

const Constraints kConstraints{0};

}  // namespace

TEST(Fp32ThdCompressorCompactBwdTest, AcceptsContinuousAlignedOperands) {
    Fp32ThdCompressorCompactBwd primitive;
    const ProblemPorts ports;
    const ThdCompressorCompactBwdProblem problem = makeProblem(ports);
    EXPECT_EQ(problem.getRowBytes(), 20);
    EXPECT_TRUE(primitive.isApplicable(problem, kConstraints).isSuccess());
    EXPECT_STREQ(primitive.getName(), "Fp32ThdCompressorCompactBwd");
    EXPECT_EQ(primitive.getRequiredWorkspaceBytes(), 0U);
}

TEST(Fp32ThdCompressorCompactBwdTest, RejectsOtherStoragePrecisions) {
    Fp32ThdCompressorCompactBwd primitive;

    ProblemPorts bf16_ports;
    bf16_ports.grad_hidden_type  = FTRAIN_NUMERIC_TYPE_BF16;
    bf16_ports.grad_halo_type    = FTRAIN_NUMERIC_TYPE_BF16;
    bf16_ports.grad_compact_type = FTRAIN_NUMERIC_TYPE_BF16;
    EXPECT_FALSE(primitive.isApplicable(makeProblem(bf16_ports), kConstraints).isSuccess());

    ProblemPorts fp16_ports;
    fp16_ports.grad_hidden_type  = FTRAIN_NUMERIC_TYPE_FP16;
    fp16_ports.grad_halo_type    = FTRAIN_NUMERIC_TYPE_FP16;
    fp16_ports.grad_compact_type = FTRAIN_NUMERIC_TYPE_FP16;
    EXPECT_FALSE(primitive.isApplicable(makeProblem(fp16_ports), kConstraints).isSuccess());
}

TEST(Fp32ThdCompressorCompactBwdTest, ClonesWithTheSameNameAndWorkspace) {
    Fp32ThdCompressorCompactBwd primitive;
    std::unique_ptr<PrimitiveBase> clone = primitive.clone();
    ASSERT_NE(clone, nullptr);
    EXPECT_STREQ(clone->getName(), primitive.getName());
    EXPECT_EQ(clone->getRequiredWorkspaceBytes(), 0U);
}

TEST(ThdCompressorCompactBwdProblemTest, KeyChangesWithDtypeAndIgnoresReboundGeometry) {
    const ProblemPorts original;
    const ThdCompressorCompactBwdProblem problem = makeProblem(original);
    ProblemPorts rebound;
    rebound.global_start                       = 5;
    rebound.hidden_dims[0]                     = 2;
    const ThdCompressorCompactBwdProblem moved = makeProblem(rebound);
    EXPECT_EQ(problem.getCapacity(), 3);
    EXPECT_EQ(moved.getLocalRows(), 2);
    EXPECT_NE(problem.getGradHidden(), moved.getGradHidden());
    EXPECT_EQ(problem.getProblemKey(), moved.getProblemKey());

    ProblemPorts bf16_ports;
    bf16_ports.grad_hidden_type  = FTRAIN_NUMERIC_TYPE_BF16;
    bf16_ports.grad_halo_type    = FTRAIN_NUMERIC_TYPE_BF16;
    bf16_ports.grad_compact_type = FTRAIN_NUMERIC_TYPE_BF16;
    const auto bf16_key          = makeProblem(bf16_ports).getProblemKey();
    ProblemPorts fp16_ports;
    fp16_ports.grad_hidden_type  = FTRAIN_NUMERIC_TYPE_FP16;
    fp16_ports.grad_halo_type    = FTRAIN_NUMERIC_TYPE_FP16;
    fp16_ports.grad_compact_type = FTRAIN_NUMERIC_TYPE_FP16;
    const auto fp16_key          = makeProblem(fp16_ports).getProblemKey();

    EXPECT_NE(bf16_key, problem.getProblemKey());
    EXPECT_NE(fp16_key, problem.getProblemKey());
    EXPECT_NE(bf16_key, fp16_key);
}

TEST(ThdCompressorCompactBwdProblemTest, ChecksScalarViewsAndGeometry) {
    ProblemPorts device_ratio;
    device_ratio.ratio_is_host = false;
    EXPECT_THROW(makeProblem(device_ratio), Exception);

    ProblemPorts wrong_ratio_type;
    wrong_ratio_type.ratio_type = FTRAIN_NUMERIC_TYPE_INT32;
    EXPECT_THROW(makeProblem(wrong_ratio_type), Exception);

    const std::int64_t scalar_dims[]{1};
    ProblemPorts rank_one_ratio;
    rank_one_ratio.ratio_dims = scalar_dims;
    rank_one_ratio.ratio_rank = 1;
    EXPECT_THROW(makeProblem(rank_one_ratio), Exception);

    ProblemPorts zero_ratio;
    zero_ratio.ratio = 0;
    EXPECT_THROW(makeProblem(zero_ratio), Exception);

    ProblemPorts indivisible_rows;
    indivisible_rows.ratio = 4;
    EXPECT_THROW(makeProblem(indivisible_rows), Exception);

    ProblemPorts negative_start;
    negative_start.global_start = -1;
    EXPECT_THROW(makeProblem(negative_start), Exception);

    ProblemPorts overflowing_start;
    overflowing_start.global_start = std::numeric_limits<int>::max();
    EXPECT_THROW(makeProblem(overflowing_start), Exception);

    ProblemPorts oversized_halo;
    oversized_halo.compressor_halo = 2;
    EXPECT_THROW(makeProblem(oversized_halo), Exception);

    ProblemPorts negative_halo;
    negative_halo.compressor_halo = -1;
    EXPECT_THROW(makeProblem(negative_halo), Exception);

    ProblemPorts empty_input;
    empty_input.hidden_dims[0] = 0;
    empty_input.grad_hidden    = nullptr;
    EXPECT_EQ(makeProblem(empty_input).getLocalRows(), 0);
}

TEST(ThdCompressorCompactBwdProblemTest, ChecksRowsAndPrefix) {
    ProblemPorts wrong_halo_width;
    wrong_halo_width.halo_dims[1] = 4;
    EXPECT_THROW(makeProblem(wrong_halo_width), Exception);

    ProblemPorts wrong_halo_type;
    wrong_halo_type.grad_halo_type = FTRAIN_NUMERIC_TYPE_FP16;
    EXPECT_THROW(makeProblem(wrong_halo_type), Exception);

    ProblemPorts wrong_prefix_type;
    wrong_prefix_type.cu_seqlens_type = FTRAIN_NUMERIC_TYPE_INT64;
    EXPECT_THROW(makeProblem(wrong_prefix_type), Exception);

    ProblemPorts empty_prefix;
    empty_prefix.prefix_dims[0] = 0;
    EXPECT_THROW(makeProblem(empty_prefix), Exception);

    ProblemPorts misaligned_prefix;
    misaligned_prefix.cu_seqlens = reinterpret_cast<char*>(misaligned_prefix.prefix_data) + 1;
    EXPECT_THROW(makeProblem(misaligned_prefix), Exception);
}

TEST(ThdCompressorCompactBwdProblemTest, ChecksStorageAndRejectsOverlap) {
    ProblemPorts host_grad_hidden;
    host_grad_hidden.grad_hidden_is_host = true;
    EXPECT_THROW(makeProblem(host_grad_hidden), Exception);

    ProblemPorts host_grad_halo;
    host_grad_halo.grad_halo_is_host = true;
    EXPECT_THROW(makeProblem(host_grad_halo), Exception);

    ProblemPorts host_grad_compact;
    host_grad_compact.grad_compact_is_host = true;
    EXPECT_THROW(makeProblem(host_grad_compact), Exception);

    ProblemPorts host_cu_seqlens;
    host_cu_seqlens.cu_seqlens_is_host = true;
    EXPECT_THROW(makeProblem(host_cu_seqlens), Exception);

    ProblemPorts noncontiguous_grad_hidden;
    noncontiguous_grad_hidden.grad_hidden_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_grad_hidden), Exception);

    ProblemPorts noncontiguous_grad_halo;
    noncontiguous_grad_halo.grad_halo_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_grad_halo), Exception);

    ProblemPorts noncontiguous_grad_compact;
    noncontiguous_grad_compact.grad_compact_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_grad_compact), Exception);

    ProblemPorts noncontiguous_cu_seqlens;
    noncontiguous_cu_seqlens.cu_seqlens_index = FTRAIN_INDEX_TYPE_GROUPED_CONTINUOUS;
    EXPECT_THROW(makeProblem(noncontiguous_cu_seqlens), Exception);

    ProblemPorts null_grad_hidden;
    null_grad_hidden.grad_hidden = nullptr;
    EXPECT_THROW(makeProblem(null_grad_hidden), Exception);

    ProblemPorts null_grad_halo;
    null_grad_halo.grad_halo = nullptr;
    EXPECT_THROW(makeProblem(null_grad_halo), Exception);

    ProblemPorts null_grad_compact;
    null_grad_compact.grad_compact = nullptr;
    EXPECT_THROW(makeProblem(null_grad_compact), Exception);

    ProblemPorts null_cu_seqlens;
    null_cu_seqlens.cu_seqlens = nullptr;
    EXPECT_THROW(makeProblem(null_cu_seqlens), Exception);

    ProblemPorts inputs_and_output_overlap;
    inputs_and_output_overlap.grad_hidden = inputs_and_output_overlap.grad_compact;
    EXPECT_THROW(makeProblem(inputs_and_output_overlap), Exception);

    ProblemPorts outputs_overlap;
    outputs_overlap.grad_halo = outputs_overlap.grad_hidden;
    EXPECT_THROW(makeProblem(outputs_overlap), Exception);
}

TEST(ThdCompressorCompactBwdProblemTest, RejectsOverflowingByteCount) {
    ProblemPorts overflowing;
    overflowing.compact_dims[1] = std::numeric_limits<std::int64_t>::max();
    try {
        static_cast<void>(makeProblem(overflowing));
        ADD_FAILURE() << "expected byte-count overflow";
    }
    catch (const Exception& ex) {
        EXPECT_EQ(ex.getResult().getStatus(), FTRAIN_STATUS_OVERFLOW);
    }
}

}  // namespace ftrain
