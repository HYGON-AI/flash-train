// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/restrict.hpp"
#include "flash_train/mhc/h_post_bda_bwd.hpp"
#include "flash_train/mhc/h_post_bda_bwd/bf16_h_post_bda_bwd.hpp"
#include "flash_train/mhc/h_post_bda_bwd/fp16_h_post_bda_bwd.hpp"
#include "flash_train/mhc/h_post_bda_bwd/fp32_h_post_bda_bwd.hpp"
#include "flash_train/mhc/h_post_bda_bwd/generic_h_post_bda_bwd.hpp"

namespace {

// The H-post BDA backward's name: at the head of its messages.
constexpr const char* kMHCHPostBdaBwd = "MHCHPostBdaBwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kMHCHPostBdaBwd, name);
        }
        bytes *= dim;
    }
}

// Whether two Tensors have the same shape.
bool sameShape(const FTrainTensor& a, const FTrainTensor& b) {
    if (a.num_dims != b.num_dims) { return false; }
    for (std::uint32_t index = 0; index < a.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        if (a.dims[index] != b.dims[index]) { return false; }
    }
    return true;
}

}  // namespace

namespace ftrain {
namespace mhc {

HPostBdaBwdProblem::HPostBdaBwdProblem(const FTrainMHCHPostBdaBwdArgs& args, const Device& device,
                                       const Restrictions& restrictions)
    : grad_output_(args.grad_output), residual_(args.residual), x_(args.x), bias_(args.bias), h_res_(args.h_res),
      h_post_(args.h_post), grad_residual_(args.grad_residual), grad_x_(args.grad_x), grad_h_res_(args.grad_h_res),
      grad_h_post_(args.grad_h_post), grad_bias_(args.grad_bias), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[11] = {&grad_output_,
                                             &residual_,
                                             &x_,
                                             bias_,
                                             &h_res_,
                                             &h_post_,
                                             &grad_residual_,
                                             &grad_x_,
                                             &grad_h_res_,
                                             &grad_h_post_,
                                             grad_bias_};
    const char* const names[11]           = {"grad_output",
                                             "residual",
                                             "x",
                                             "bias",
                                             "h_res",
                                             "h_post",
                                             "grad_residual",
                                             "grad_x",
                                             "grad_h_res",
                                             "grad_h_post",
                                             "grad_bias"};
    for (std::size_t index = 0; index < 11; ++index) {
        if (tensors[index] == nullptr) { continue; }
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kMHCHPostBdaBwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kMHCHPostBdaBwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    if (bias_ != nullptr) {
        FTRAIN_REQUIRE((*bias_).data_type == FTRAIN_DATA_TYPE_FP32,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: bias must be FP32, got %s",
                       kMHCHPostBdaBwd,
                       (*bias_));
    }

    FTRAIN_REQUIRE(grad_output_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_output must be (S,B,N,C), got %s",
                   kMHCHPostBdaBwd,
                   grad_output_);
    FTRAIN_REQUIRE(residual_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: residual must be (S,B,N,C), got %s",
                   kMHCHPostBdaBwd,
                   residual_);
    FTRAIN_REQUIRE(
        x_.num_dims == 3, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: x must be (S,B,C), got %s", kMHCHPostBdaBwd, x_);
    FTRAIN_REQUIRE(bias_ == nullptr || (*bias_).num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: bias must be (C), got %s",
                   kMHCHPostBdaBwd,
                   (*bias_));
    FTRAIN_REQUIRE(h_res_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_res must be (S,B,N,N), got %s",
                   kMHCHPostBdaBwd,
                   h_res_);
    FTRAIN_REQUIRE(h_post_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h_post must be (S,B,N), got %s",
                   kMHCHPostBdaBwd,
                   h_post_);
    FTRAIN_REQUIRE(grad_residual_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_residual must be (S,B,N,C), got %s",
                   kMHCHPostBdaBwd,
                   grad_residual_);
    FTRAIN_REQUIRE(grad_x_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_x must be (S,B,C), got %s",
                   kMHCHPostBdaBwd,
                   grad_x_);
    FTRAIN_REQUIRE(grad_h_res_.num_dims == 4,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_h_res must be (S,B,N,N), got %s",
                   kMHCHPostBdaBwd,
                   grad_h_res_);
    FTRAIN_REQUIRE(grad_h_post_.num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_h_post must be (S,B,N), got %s",
                   kMHCHPostBdaBwd,
                   grad_h_post_);
    FTRAIN_REQUIRE(grad_bias_ == nullptr || (*grad_bias_).num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_bias must be (C), got %s",
                   kMHCHPostBdaBwd,
                   (*grad_bias_));
    FTRAIN_REQUIRE(sameShape(grad_output_, residual_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_output must have residual's shape, got %s and %s",
                   kMHCHPostBdaBwd,
                   grad_output_,
                   residual_);
    FTRAIN_REQUIRE(sameShape(grad_residual_, residual_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_residual must have residual's shape, got %s and %s",
                   kMHCHPostBdaBwd,
                   grad_residual_,
                   residual_);
    FTRAIN_REQUIRE(sameShape(grad_x_, x_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_x must have x's shape, got %s and %s",
                   kMHCHPostBdaBwd,
                   grad_x_,
                   x_);
    FTRAIN_REQUIRE(sameShape(grad_h_res_, h_res_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_h_res must have h_res's shape, got %s and %s",
                   kMHCHPostBdaBwd,
                   grad_h_res_,
                   h_res_);
    FTRAIN_REQUIRE(sameShape(grad_h_post_, h_post_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_h_post must have h_post's shape, got %s and %s",
                   kMHCHPostBdaBwd,
                   grad_h_post_,
                   h_post_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_res_.dims[2]) == static_cast<int64_t>(h_res_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of h_res must equal dimension 3 of h_res, got %s and %s",
                   kMHCHPostBdaBwd,
                   h_res_,
                   h_res_);
    FTRAIN_REQUIRE(static_cast<int64_t>(residual_.dims[2]) == static_cast<int64_t>(h_res_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of residual must equal dimension 2 of h_res, got %s and %s",
                   kMHCHPostBdaBwd,
                   residual_,
                   h_res_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_post_.dims[0]) == static_cast<int64_t>(residual_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of h_post must equal dimension 0 of residual, got %s and %s",
                   kMHCHPostBdaBwd,
                   h_post_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_post_.dims[1]) == static_cast<int64_t>(residual_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of h_post must equal dimension 1 of residual, got %s and %s",
                   kMHCHPostBdaBwd,
                   h_post_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(h_post_.dims[2]) == static_cast<int64_t>(residual_.dims[2]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of h_post must equal dimension 2 of residual, got %s and %s",
                   kMHCHPostBdaBwd,
                   h_post_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(x_.dims[0]) == static_cast<int64_t>(residual_.dims[0]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of x must equal dimension 0 of residual, got %s and %s",
                   kMHCHPostBdaBwd,
                   x_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(x_.dims[1]) == static_cast<int64_t>(residual_.dims[1]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 1 of x must equal dimension 1 of residual, got %s and %s",
                   kMHCHPostBdaBwd,
                   x_,
                   residual_);
    FTRAIN_REQUIRE(static_cast<int64_t>(x_.dims[2]) == static_cast<int64_t>(residual_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 2 of x must equal dimension 3 of residual, got %s and %s",
                   kMHCHPostBdaBwd,
                   x_,
                   residual_);
    FTRAIN_REQUIRE(bias_ == nullptr || (bias_ == nullptr ? 0 : static_cast<int64_t>(bias_->dims[0])) ==
                                           static_cast<int64_t>(residual_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of bias must equal dimension 3 of residual, got %s and %s",
                   kMHCHPostBdaBwd,
                   (*bias_),
                   residual_);
    FTRAIN_REQUIRE(grad_bias_ == nullptr || (grad_bias_ == nullptr ? 0 : static_cast<int64_t>(grad_bias_->dims[0])) ==
                                                static_cast<int64_t>(residual_.dims[3]),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: dimension 0 of grad_bias must equal dimension 3 of residual, got %s and %s",
                   kMHCHPostBdaBwd,
                   (*grad_bias_),
                   residual_);
}

bool HPostBdaBwdProblem::hasInt32Indexing() const noexcept {
    constexpr std::int32_t limit = std::numeric_limits<std::int32_t>::max();
    for (const FTrainTensor* tensor : {&grad_output_,
                                       &residual_,
                                       &x_,
                                       bias_,
                                       &h_res_,
                                       &h_post_,
                                       &grad_residual_,
                                       &grad_x_,
                                       &grad_h_res_,
                                       &grad_h_post_,
                                       grad_bias_}) {
        if (tensor == nullptr) { continue; }
        std::uint64_t count = 1;
        for (std::uint32_t index = 0; index < tensor->num_dims; ++index) {
            const std::uint32_t dim = tensor->dims[index];
            if (dim > static_cast<std::uint32_t>(limit)) { return false; }
            if (dim != 0 && count > static_cast<std::uint64_t>(limit) / dim) { return false; }
            count *= dim;
        }
    }
    return true;
}

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const HPostBdaBwdProblem& problem) {
    const FTrainDataType first = problem.getGradOutputDataType();
    if (first == problem.getResidualDataType() && first == problem.getXDataType() &&
        (first == FTRAIN_DATA_TYPE_BF16 || first == FTRAIN_DATA_TYPE_FP16)) {
        return first;
    }
    return FTRAIN_DATA_TYPE_FP32;
}

// The Meta of an implementation of the H-post BDA backward: the entry points a Plan takes it through.
struct HPostBdaBwdPrimMeta final {
    bool (*isApplicable)(const HPostBdaBwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const HPostBdaBwdProblem& problem);
};

// The Meta of TImpl, an implementation of the H-post BDA backward: it has a static isApplicable(const
// HPostBdaBwdProblem&) and a constructor from const HPostBdaBwdProblem&.
template<typename TImpl>
HPostBdaBwdPrimMeta makeHPostBdaBwdPrimMeta() {
    return HPostBdaBwdPrimMeta{[](const HPostBdaBwdProblem& problem) { return TImpl::isApplicable(problem); },
                               [](const HPostBdaBwdProblem& problem) -> std::unique_ptr<Primitive> {
                                   return std::make_unique<TImpl>(problem);
                               }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerHPostBdaBwdPrim(std::map<std::string, HPostBdaBwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeHPostBdaBwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "MHCHPostBdaBwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the H-post BDA backward, in develop's registration order.
std::map<std::string, HPostBdaBwdPrimMeta> registerAllPrims() {
    std::map<std::string, HPostBdaBwdPrimMeta> result;
    registerHPostBdaBwdPrim<Bf16HPostBdaBwd>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB1>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB1Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB2>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB2Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB4>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB8>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB8Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB16Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB32>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTileB32Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdBias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled1Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled1Chunk2>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled1Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled1Chunk4>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled1Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled1Chunk8>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled1Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled4Chunk2>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled4Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled4Chunk4>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled4Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled4Chunk8>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled4Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized1Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized1Chunk2>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized1Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized1Chunk4>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized1Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized1Chunk8>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized1Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized4Chunk2>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized4Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized4Chunk4>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized4Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized4Chunk8>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized4Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced1Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced1Chunk2>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced1Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced1Chunk4>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced1Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced4Chunk2>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced4Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced4Chunk4>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced4Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled1>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdTiled4>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized1>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdVectorized4>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced1>(result);
    registerHPostBdaBwdPrim<Bf16HPostBdaBwdCoalesced4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwd>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB1>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB1Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB2>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB2Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB8>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB8Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB16Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB32>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTileB32Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdBias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled1Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled1Chunk2>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled1Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled1Chunk4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled1Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled1Chunk8>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled1Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled4Chunk2>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled4Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled4Chunk4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled4Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled4Chunk8>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled4Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized1Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized1Chunk2>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized1Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized1Chunk4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized1Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized1Chunk8>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized1Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized4Chunk2>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized4Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized4Chunk4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized4Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized4Chunk8>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized4Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced1Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced1Chunk2>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced1Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced1Chunk4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced1Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced4Chunk2>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced4Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced4Chunk4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced4Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled1>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdTiled4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized1>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdVectorized4>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced1>(result);
    registerHPostBdaBwdPrim<Fp32HPostBdaBwdCoalesced4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwd>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB1>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB1Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB2>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB2Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB8>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB8Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB16Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB32>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTileB32Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdBias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled1Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled1Chunk2>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled1Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled1Chunk4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled1Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled1Chunk8>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled1Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled4Chunk2>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled4Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled4Chunk4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled4Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled4Chunk8>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled4Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized1Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized1Chunk2>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized1Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized1Chunk4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized1Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized1Chunk8>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized1Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized4Chunk2>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized4Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized4Chunk4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized4Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized4Chunk8>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized4Chunk8Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced1Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced1Chunk2>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced1Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced1Chunk4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced1Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced4Chunk2>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced4Chunk2Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced4Chunk4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced4Chunk4Bias16>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled1>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdTiled4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized1>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdVectorized4>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced1>(result);
    registerHPostBdaBwdPrim<Fp16HPostBdaBwdCoalesced4>(result);
    return result;
}

// Every registered implementation of the H-post BDA backward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, HPostBdaBwdPrimMeta> all_prims = registerAllPrims();

// develop's HPostBdaBwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain, its
// preferred implementation first.
std::vector<std::string> findCandidates(const HPostBdaBwdProblem& problem) {
    const char* base = nullptr;
    switch (computeType(problem)) {
        case FTRAIN_DATA_TYPE_BF16: base = "Bf16HPostBdaBwd"; break;
        case FTRAIN_DATA_TYPE_FP16: base = "Fp16HPostBdaBwd"; break;
        case FTRAIN_DATA_TYPE_FP32: base = "Fp32HPostBdaBwd"; break;
        default: return {};
    }
    const auto channels        = problem.getChannels();
    const auto rows            = problem.getBatchStride();
    const bool aligned_vectors = ((reinterpret_cast<std::uintptr_t>(problem.getGradOutputMemory()) |
                                   reinterpret_cast<std::uintptr_t>(problem.getResidualMemory()) |
                                   reinterpret_cast<std::uintptr_t>(problem.getXMemory())) &
                                  15) == 0;
    // The row-reuse schedule in Coalesced4 wins on the measured FP32 N=4 grid.
    const bool prefer_row_reuse =
        aligned_vectors && rows >= 2048 && rows <= 32768 && (channels == 4096 || channels == 7168);
    const auto preferred =
        (computeType(problem) == FTRAIN_DATA_TYPE_FP32 && problem.getStreams() == 4 && channels >= 4096 &&
         rows >= 1024 && !prefer_row_reuse)
            ? std::string("Tiled4")
        : ((problem.getStreams() == 2 || problem.getStreams() == 4) && channels >= 512 &&
           channels % (computeType(problem) == FTRAIN_DATA_TYPE_FP32 ? 256 : 512) == 0 && aligned_vectors)
            ? (problem.getBatchStride() >= 256 ? std::string("Coalesced4") : std::string("Coalesced1"))
        : (problem.getStreams() == 2 || problem.getStreams() == 4 || problem.getStreams() == 8 ||
           problem.getStreams() == 16)
            ? (problem.hasVectorChannels()
                   ? (problem.getBatchStride() >= 256 ? std::string("Vectorized4") : std::string("Vectorized1"))
                   : (problem.getBatchStride() >= 256 ? std::string("Tiled4") : std::string("Tiled1")))
            : std::string("");
    std::vector<std::string> candidates{std::string(base) + preferred};
    for (const char* suffix : {"Coalesced1", "Coalesced4", "", "Tiled1", "Tiled4", "Vectorized1", "Vectorized4"}) {
        if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
    }
    // Preserve the established algorithm order, resolving its former internal schedule here.
    const auto algorithms = candidates;
    candidates.clear();
    const auto append = [&](const std::string& name) {
        if (std::find(candidates.begin(), candidates.end(), name) == candidates.end()) candidates.push_back(name);
    };
    const auto streams = problem.getStreams();
    const auto batch   = problem.getBatchStride();
    auto chunks        = batch > 0 ? 1 + 127 / batch : 1;
    if (chunks > streams) chunks = streams;
    if (streams == 16 && chunks == 1) chunks = 2;
    while (chunks > 1 && streams % chunks != 0) --chunks;
    const auto chunk                = chunks > 0 ? streams / chunks : 1;
    const bool fp32                 = computeType(problem) == FTRAIN_DATA_TYPE_FP32;
    const bool short_fp32_bias      = fp32 && streams == 8 && channels >= 512 && channels % 4 == 0 && batch >= 128;
    const bool small_grid_bias_tile = fp32 && (streams == 2 || streams == 16) && channels >= 512 && channels < 1024 &&
                                      channels % 4 == 0 && batch >= 64 && (problem.getDevice().arch == "gfx938");
    const bool narrow_bf16_bias = problem.hasNarrowBf16BiasShape() && (problem.getDevice().arch == "gfx938");
    const bool bias16           = problem.hasBiasGradient() && channels >= 128 &&
                        (batch >= 256 || short_fp32_bias || small_grid_bias_tile || narrow_bf16_bias);
    int tile_b = 64;
    while (streams <= 32 && tile_b * streams * (streams + 1) * sizeof(float) > 65536) tile_b /= 2;
    // Narrow scalar channel tiles favor four waves once there are enough
    // rows. FP32 changes the mapping-gradient chunk after 96 rows.
    if (problem.hasBiasGradient() && streams == 16 && batch > 0 && batch <= 1025 && channels >= 512 &&
        channels < 1032 && channels % 8 == 4 && (problem.getDevice().arch == "gfx938")) {
        const char* schedule = !fp32         ? (batch == 1 ? "Tiled1Bias16" : "Tiled4Bias16")
                               : batch <= 16 ? "Tiled1Chunk2Bias16"
                               : batch <= 96 ? "Tiled4Chunk2Bias16"
                                             : "Tiled4Chunk4Bias16";
        append(std::string(base) + schedule);
    }
    const auto resolve = [&](std::string name) {
        if (name == base) {
            if (tile_b != 64) name += "TileB" + std::to_string(tile_b);
        } else if (chunk != 1) {
            name += "Chunk" + std::to_string(chunk);
        }
        if (bias16) name += "Bias16";
        return name;
    };
    // The single-wave schedule wins the biased, short-grid benchmarks.
    const bool bf16 = computeType(problem) == FTRAIN_DATA_TYPE_BF16;
    if (problem.hasBiasGradient() && computeType(problem) == FTRAIN_DATA_TYPE_FP32 && streams == 8 && channels >= 512 &&
        channels < 1024 && channels % 8 == 4 && batch <= 256 && (problem.getDevice().arch == "gfx938")) {
        if (batch < 128)
            append(std::string(base) + (batch < 48 ? "Tiled1Bias16" : "Tiled4Bias16"));
        else if (aligned_vectors)
            append(std::string(base) + (batch < 192 ? "Vectorized4Bias16" : "Vectorized4Chunk2Bias16"));
    }
    if (bias16 && aligned_vectors && streams == 4 &&
        ((batch == 256 && channels == 512) || (bf16 && batch == 1024 && channels == 1024))) {
        append(std::string(base) + (bf16 ? "Coalesced1Chunk2Bias16" : "Coalesced1Bias16"));
    }
    if (narrow_bf16_bias) {
        append(std::string(base) + (batch < 48 ? "Tiled1Bias16" : batch < 128 ? "Tiled4Bias16" : "Tiled4Chunk2Bias16"));
    }
    for (const auto& algorithm : algorithms) append(resolve(algorithm));
    for (const auto& algorithm : algorithms) {
        for (int chunk_size : {1, 2, 4, 8}) {
            if (algorithm == base && chunk_size != 1) continue;
            if (algorithm.find("Coalesced") != std::string::npos && chunk_size == 8) continue;
            const auto fixed = algorithm + (chunk_size == 1 ? "" : "Chunk" + std::to_string(chunk_size));
            append(fixed);
            append(fixed + "Bias16");
        }
    }

    for (int tile : {1, 2, 4, 8, 16, 32}) {
        const auto name = std::string(base) + "TileB" + std::to_string(tile);
        append(name);
        append(name + "Bias16");
    }
    return candidates;
}

void findHandSelectedPrims(std::vector<const char*>& names, const HPostBdaBwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const HPostBdaBwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace mhc
}  // namespace ftrain

FTrainMHCHPostBdaBwdPlanStruct::FTrainMHCHPostBdaBwdPlanStruct(const FTrainMHCHPostBdaBwdArgs& args) {
    const ftrain::mhc::HPostBdaBwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::mhc::GenericHPostBdaBwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "MHCHPostBdaBwd: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::mhc::GenericHPostBdaBwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::mhc::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::mhc::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::mhc::GenericHPostBdaBwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::mhc::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::mhc::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "MHCHPostBdaBwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
