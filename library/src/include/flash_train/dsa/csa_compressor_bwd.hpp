// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_DSA_CSA_COMPRESSOR_BWD_HPP_
#define FTRAIN_DSA_CSA_COMPRESSOR_BWD_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/dsa.h"
#include "flash_train/primitive.hpp"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace dsa {

// One CSA compressor backward call's parameters as a support checklist: walking the getters is the
// whole list of properties an implementation needs to decide whether it supports the call. It is the
// gradient of the CSA compressor forward's compressed with respect to the tokens' values and scores and
// the position bias, under grad_compressed. Every Tensor is BF16, FP32 or INT32 as the C header fixes
// it. The tensors are args' own: args must outlive the Problem. Throws Exception with
// FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor whose memory is null, and
// with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class CSACompressorBwdProblem final {
  public:
    explicit CSACompressorBwdProblem(const FTrainDSACSACompressorBwdArgs& args, const Device& device,
                                     const Restrictions& restrictions);

    void* getKvMemory() const noexcept { return kv_.memory; }
    void* getScoreMemory() const noexcept { return score_.memory; }
    void* getApeMemory() const noexcept { return ape_.memory; }
    void* getCuSeqLensMemory() const noexcept { return cu_seqlens_.memory; }
    void* getCuSeqLensCompMemory() const noexcept { return cu_seqlens_comp_.memory; }
    void* getGradCompressedMemory() const noexcept { return grad_compressed_.memory; }
    void* getGradKvMemory() const noexcept { return grad_kv_.memory; }
    void* getGradScoreMemory() const noexcept { return grad_score_.memory; }
    void* getGradApeMemory() const noexcept { return grad_ape_.memory; }

    uint32_t getTotalTokens() const noexcept { return kv_.dims[0]; }
    uint32_t getWidth() const noexcept { return kv_.dims[1]; }
    uint32_t getNumSequences() const noexcept { return cu_seqlens_.dims[0] - 1; }
    uint32_t getTotalCompressed() const noexcept { return grad_compressed_.dims[0]; }

    FTrainDataType getKvDataType() const noexcept { return kv_.data_type; }
    FTrainDataType getScoreDataType() const noexcept { return score_.data_type; }

    int64_t getRatio() const noexcept { return ratio_; }
    int64_t getHeadDim() const noexcept { return head_dim_; }
    int64_t getCoff() const noexcept { return coff_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: ratio, head_dim and coff
    // and each operand's element count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    bool usesOrderedBackward() const noexcept { return restrictions_.force_deterministic; }

  private:
    const FTrainTensor& kv_;
    const FTrainTensor& score_;
    const FTrainTensor& ape_;
    const FTrainTensor& cu_seqlens_;
    const FTrainTensor& cu_seqlens_comp_;
    const FTrainTensor& grad_compressed_;
    const FTrainTensor& grad_kv_;
    const FTrainTensor& grad_score_;
    const FTrainTensor& grad_ape_;
    int64_t ratio_{};
    int64_t head_dim_{};
    int64_t coff_{};
    Device device_;
    Restrictions restrictions_;
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const CSACompressorBwdProblem& problem);

}  // namespace dsa
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainDSACSACompressorBwdPlanStruct final {
    // Converts args into the Problem of one CSA compressor backward call, then takes the Primitives
    // that support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainDSACSACompressorBwdPlanStruct(const FTrainDSACSACompressorBwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
