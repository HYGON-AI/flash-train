// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <memory>

#include <gtest/gtest.h>

#include "flash_train/common.h"
#include "flash_train/family/thd_compressor_compact_bwd/problem.hpp"
#include "flash_train/primitive/hygon/thd_compressor_compact_bwd/bf16_thd_compressor_compact_bwd.hpp"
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
    FTrainNumericType grad_hidden_type  = FTRAIN_NUMERIC_TYPE_BF16;
    void* grad_halo                     = halo_data;
    FTrainNumericType grad_halo_type    = FTRAIN_NUMERIC_TYPE_BF16;
    void* grad_compact                  = compact_data;
    FTrainNumericType grad_compact_type = FTRAIN_NUMERIC_TYPE_BF16;
    void* cu_seqlens                    = prefix_data;
    FTrainNumericType cu_seqlens_type   = FTRAIN_NUMERIC_TYPE_INT32;
};

Tensor makeDeviceTensor(void* memory, const std::int64_t* dims, std::uint8_t rank, FTrainNumericType numeric_type) {
    FTrainStorageView view{};
    view.memory         = memory;
    view.dims           = dims;
    view.strides        = nullptr;
    view.num_dims       = rank;
    view.numeric_type   = numeric_type;
    view.index_type     = FTRAIN_INDEX_TYPE_CONTINUOUS;
    view.is_host_memory = false;
    return Tensor{StorageView{view}};
}

Tensor makeHostScalar(const void* memory) {
    FTrainStorageView view{};
    view.memory         = const_cast<void*>(memory);
    view.dims           = nullptr;
    view.strides        = nullptr;
    view.num_dims       = 0;
    view.numeric_type   = FTRAIN_NUMERIC_TYPE_INT64;
    view.index_type     = FTRAIN_INDEX_TYPE_CONTINUOUS;
    view.is_host_memory = true;
    return Tensor{StorageView{view}};
}

ThdCompressorCompactBwdProblem makeProblem(const ProblemPorts& ports) {
    return ThdCompressorCompactBwdProblem{
        makeDeviceTensor(ports.grad_compact, ports.compact_dims, 2, ports.grad_compact_type),
        makeDeviceTensor(ports.cu_seqlens, ports.prefix_dims, 1, ports.cu_seqlens_type),
        makeDeviceTensor(ports.grad_hidden, ports.hidden_dims, 2, ports.grad_hidden_type),
        makeDeviceTensor(ports.grad_halo, ports.halo_dims, 2, ports.grad_halo_type),
        makeHostScalar(&ports.global_start),
        makeHostScalar(&ports.ratio),
        makeHostScalar(&ports.compressor_halo),
        ThdCompressorCompactBwdAttributes{}};
}

const Constraints kConstraints{0};

}  // namespace

TEST(Bf16ThdCompressorCompactBwdTest, AcceptsContinuousAlignedOperands) {
    Bf16ThdCompressorCompactBwd primitive;
    const ProblemPorts ports;
    const ThdCompressorCompactBwdProblem problem = makeProblem(ports);
    EXPECT_EQ(problem.getRowBytes(), 10);
    EXPECT_TRUE(primitive.isApplicable(problem, kConstraints).isSuccess());
    EXPECT_STREQ(primitive.getName(), "Bf16ThdCompressorCompactBwd");
    EXPECT_EQ(primitive.getRequiredWorkspaceBytes(), 0U);
}

TEST(Bf16ThdCompressorCompactBwdTest, RejectsOtherStoragePrecisions) {
    Bf16ThdCompressorCompactBwd primitive;

    ProblemPorts fp16_ports;
    fp16_ports.grad_hidden_type  = FTRAIN_NUMERIC_TYPE_FP16;
    fp16_ports.grad_halo_type    = FTRAIN_NUMERIC_TYPE_FP16;
    fp16_ports.grad_compact_type = FTRAIN_NUMERIC_TYPE_FP16;
    EXPECT_FALSE(primitive.isApplicable(makeProblem(fp16_ports), kConstraints).isSuccess());

    ProblemPorts fp32_ports;
    fp32_ports.grad_hidden_type  = FTRAIN_NUMERIC_TYPE_FP32;
    fp32_ports.grad_halo_type    = FTRAIN_NUMERIC_TYPE_FP32;
    fp32_ports.grad_compact_type = FTRAIN_NUMERIC_TYPE_FP32;
    EXPECT_FALSE(primitive.isApplicable(makeProblem(fp32_ports), kConstraints).isSuccess());
}

TEST(Bf16ThdCompressorCompactBwdTest, ClonesWithTheSameNameAndWorkspace) {
    Bf16ThdCompressorCompactBwd primitive;
    std::unique_ptr<PrimitiveBase> clone = primitive.clone();
    ASSERT_NE(clone, nullptr);
    EXPECT_STREQ(clone->getName(), primitive.getName());
    EXPECT_EQ(clone->getRequiredWorkspaceBytes(), 0U);
}

}  // namespace ftrain
