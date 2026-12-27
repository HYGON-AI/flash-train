// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_MHC_SINKHORN_FWD_HPP_
#define FTRAIN_MHC_SINKHORN_FWD_HPP_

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

// One Sinkhorn forward call's parameters as a support checklist: walking the getters is the whole list
// of properties an implementation needs to decide whether it supports the call. m_init is each matrix's
// row softmax of the logits plus eps; output is m_init after num_iterations of a column normalization,
// each but the first after a row normalization, the sums plus eps. The tensors are args' own: args must
// outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent,
// such as a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a tensor's byte size does
// not fit in uint64_t.
class SinkhornFwdProblem final {
  public:
    explicit SinkhornFwdProblem(const FTrainMHCSinkhornFwdArgs& args, const Device& device,
                                const Restrictions& restrictions);

    void* getLogitsMemory() const noexcept { return logits_.memory; }
    void* getOutputMemory() const noexcept { return output_.memory; }
    void* getMInitMemory() const noexcept { return m_init_.memory; }

    FTrainDataType getLogitsDataType() const noexcept { return logits_.data_type; }
    FTrainDataType getOutputDataType() const noexcept { return output_.data_type; }
    FTrainDataType getMInitDataType() const noexcept { return m_init_.data_type; }

    int64_t getNumIterations() const noexcept { return num_iterations_; }
    float getEps() const noexcept { return eps_; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: num_iterations and each
    // operand's element count fit an int32_t.
    bool hasInt32Indexing() const noexcept;

    std::uint64_t getBatch() const noexcept { return numElements(logits_) / getMatrixSize() / getMatrixSize(); }

    std::uint64_t getMatrixSize() const noexcept {
        return static_cast<std::uint64_t>(static_cast<std::uint64_t>(logits_.dims[logits_.num_dims - 1]));
    }

    bool hasEmptyOutput() const noexcept { return getBatch() == 0; }

  private:
    const FTrainTensor& logits_;
    const FTrainTensor& output_;
    const FTrainTensor& m_init_;
    int64_t num_iterations_{};
    float eps_{};
    Device device_;
    Restrictions restrictions_;

    static std::uint64_t numElements(const FTrainTensor& port) noexcept {
        std::uint64_t count = 1;
        for (std::uint32_t index = 0; index < port.num_dims; ++index) { count *= port.dims[index]; }
        return count;
    }
};

// The compute type develop's torch layer derived from the tensors' dtypes: uniform BF16 or FP16 storage is its
// own type, and all FP32 storage, or any mix, computes in FP32.
FTrainDataType computeType(const SinkhornFwdProblem& problem);

}  // namespace mhc
}  // namespace ftrain

// Opaque C API handle backs. The structs live in the global namespace to
// match the C header declarations.
struct FTrainMHCSinkhornFwdPlanStruct final {
    // Converts args into the Problem of one Sinkhorn forward call, then takes the Primitives that
    // support it, each configured for that Problem: the generic implementation first, then the
    // implementations the finds select for it, falling back to every one that supports it, and never a
    // null one. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT when args are inconsistent, with
    // FTRAIN_STATUS_UNSUPPORTED when the generic implementation does not support them, and with
    // FTRAIN_STATUS_INTERNAL_ERROR when HIP does not report the current device.
    explicit FTrainMHCSinkhornFwdPlanStruct(const FTrainMHCSinkhornFwdArgs& args);

    const std::vector<std::unique_ptr<ftrain::Primitive>>& getPrimitives() const noexcept { return primitives; }

    // The name of the implementation behind the Primitive at index, which is below the number of
    // Primitives.
    const char* getPrimitiveName(uint32_t index) const noexcept { return primitives[index]->getName(); }

  private:
    std::vector<std::unique_ptr<ftrain::Primitive>> primitives;
};

#endif
