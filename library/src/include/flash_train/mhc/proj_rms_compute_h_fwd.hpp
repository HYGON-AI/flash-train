// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_PROJ_RMS_COMPUTE_H_FWD_HPP_
#define FTRAIN_MHC_PROJ_RMS_COMPUTE_H_FWD_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/mhc.h"
#include "flash_train/primitive.hpp"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace mhc {

// One projection RMS and compute-H forward call's parameters as a support checklist: walking the
// getters is the whole list of properties an implementation needs to decide whether it supports the
// call. proj is x times weight's transpose and r each row's root mean square; the first n columns
// through alpha_pre and the bias give h_pre, a sigmoid plus compute_h_eps, the next n through
// alpha_post give h_post, twice a sigmoid, and the rest through alpha_res give h_res, each over r plus
// eps. The tensors are args' own: args must outlive the Problem. Throws Exception with
// FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, such as a Tensor whose memory is null, and
// with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does not fit in uint64_t.
class ProjRmsComputeHFwdProblem final {
  public:
    explicit ProjRmsComputeHFwdProblem(const FTrainMHCProjRmsComputeHFwdArgs& args, const Device& device,
                                       const Restrictions& restrictions);

    void* getXMemory() const noexcept { return x_.memory; }
    void* getWeightMemory() const noexcept { return weight_.memory; }
    void* getAlphaPreMemory() const noexcept { return alpha_pre_.memory; }
    void* getAlphaPostMemory() const noexcept { return alpha_post_.memory; }
    void* getAlphaResMemory() const noexcept { return alpha_res_.memory; }
    void* getBiasMemory() const noexcept { return bias_.memory; }
    void* getHPreMemory() const noexcept { return h_pre_.memory; }
    void* getHPostMemory() const noexcept { return h_post_.memory; }
    void* getHResMemory() const noexcept { return h_res_.memory; }
    void* getRMemory() const noexcept { return r_.memory; }
    void* getProjMemory() const noexcept { return proj_.memory; }

    FTrainDataType getXDataType() const noexcept { return x_.data_type; }
    FTrainDataType getWeightDataType() const noexcept { return weight_.data_type; }
    FTrainDataType getAlphaPreDataType() const noexcept { return alpha_pre_.data_type; }
    FTrainDataType getAlphaPostDataType() const noexcept { return alpha_post_.data_type; }
    FTrainDataType getAlphaResDataType() const noexcept { return alpha_res_.data_type; }
    FTrainDataType getBiasDataType() const noexcept { return bias_.data_type; }
    FTrainDataType getHPreDataType() const noexcept { return h_pre_.data_type; }
    FTrainDataType getHPostDataType() const noexcept { return h_post_.data_type; }
    FTrainDataType getHResDataType() const noexcept { return h_res_.data_type; }
    FTrainDataType getRDataType() const noexcept { return r_.data_type; }
    FTrainDataType getProjDataType() const noexcept { return proj_.data_type; }

    int64_t getN() const noexcept { return n_; }
    float getEps() const noexcept { return eps_; }
    float getComputeHEps() const noexcept { return compute_h_eps_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: n and each operand's
    // element count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    std::uint64_t getNumStreams() const noexcept { return static_cast<std::uint64_t>(n_); }

    std::uint64_t getOutputs() const noexcept { return static_cast<std::uint64_t>(weight_.dims[0]); }

    std::uint64_t getReduction() const noexcept { return static_cast<std::uint64_t>(x_.dims[1]); }

    std::uint64_t getRows() const noexcept { return static_cast<std::uint64_t>(x_.dims[0]); }

    std::int64_t getStreamCount() const noexcept { return n_; }

    bool supportsAllOutputSplit(bool extended = false) const noexcept {
        const auto k = getReduction(), m = getRows();
        const auto outputs     = getOutputs();
        const bool masked_tail = extended && k % 16 == 0;
        return getXDataType() == FTRAIN_DATA_TYPE_BF16 && getWeightDataType() == FTRAIN_DATA_TYPE_FP32 &&
               getProjDataType() == FTRAIN_DATA_TYPE_FP32 && getNumStreams() == 4 &&
               (outputs == 24 || (extended && (outputs == 20 || outputs == 28 || outputs == 32))) &&
               (k % 128 == 0 || masked_tail) &&
               ((k >= 7168 && k <= 28672) || (m >= 64 && m <= 256 && k >= 4096 && k < 7168));
    }

    bool supportsShortHalfFragment() const noexcept {
        return getRows() <= 1024 && getReduction() >= 4096 && getReduction() % 16 == 8;
    }

    bool supportsWideOffsetTail() const noexcept {
        const auto m = getRows(), k = getReduction();
        return getOutputs() == 24 && m > 1024 && m <= 4096 && k > 8192 && k <= 8240 && k % 8 == 0;
    }

  private:
    const FTrainTensor& x_;
    const FTrainTensor& weight_;
    const FTrainTensor& alpha_pre_;
    const FTrainTensor& alpha_post_;
    const FTrainTensor& alpha_res_;
    const FTrainTensor& bias_;
    const FTrainTensor& h_pre_;
    const FTrainTensor& h_post_;
    const FTrainTensor& h_res_;
    const FTrainTensor& r_;
    const FTrainTensor& proj_;
    int64_t n_{};
    float eps_{};
    float compute_h_eps_{};
    Device device_;
    Restrictions restrictions_;
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const ProjRmsComputeHFwdProblem& problem);

}  // namespace mhc
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainMHCProjRmsComputeHFwdPlanStruct final {
    // Converts args into the Problem of one projection RMS and compute-H forward call, then takes the
    // Primitives that support it, each configured for that Problem: the generic implementation first,
    // then the implementations the finds select for it, falling back to every one that supports it, and
    // never a null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are
    // inconsistent, with FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support
    // them, and with FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainMHCProjRmsComputeHFwdPlanStruct(const FTrainMHCProjRmsComputeHFwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
