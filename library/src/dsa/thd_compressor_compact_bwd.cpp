// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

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
#include "flash_train/dsa/thd_compressor_compact_bwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/bf16_thd_compressor_compact_bwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/fp16_thd_compressor_compact_bwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/fp32_thd_compressor_compact_bwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_bwd/generic_thd_compressor_compact_bwd.hpp"

namespace {

// The THD compressor compact backward's name: at the head of its messages.
constexpr const char* kDSAThdCompressorCompactBwd = "DSAThdCompressorCompactBwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW,
                         "%s: %s's byte size does not fit in uint64_t",
                         kDSAThdCompressorCompactBwd,
                         name);
        }
        bytes *= dim;
    }
}

// Whether two Tensors' byte ranges meet: the constructor has already seen to each byte count fitting a uint64_t.
bool overlaps(const FTrainTensor& a, const FTrainTensor& b) {
    const auto bytes = [](const FTrainTensor& tensor) {
        std::uint64_t count = ftrain::elementBytes(tensor.data_type);
        for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
            count *= tensor.dims[index];
        }
        return count;
    };
    const std::uint64_t a_bytes = bytes(a), b_bytes = bytes(b);
    if (a_bytes == 0 || b_bytes == 0) { return false; }
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a.memory);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b.memory);
    // The lower address leaves the higher, not an end pointer that could wrap.
    return a_begin <= b_begin ? b_begin - a_begin < a_bytes : a_begin - b_begin < b_bytes;
}

// Whether two Tensors have the same rank and the same dimensions but the first.
bool sameTrailingShape(const FTrainTensor& a, const FTrainTensor& b) {
    if (a.num_dims != b.num_dims) { return false; }
    for (std::uint32_t index = 1; index < a.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        if (a.dims[index] != b.dims[index]) { return false; }
    }
    return true;
}

// The bytes one row of a Tensor takes, its elements over every dimension but the first. Throws Exception with
// FTRAIN_STATUS_OVERFLOW when they take more bytes than an int64_t counts.
std::int64_t rowBytes(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 1; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW,
                         "%s: %s's row byte size does not fit in int64_t",
                         kDSAThdCompressorCompactBwd,
                         name);
        }
        bytes *= dim;
    }
    return static_cast<std::int64_t>(bytes);
}
}  // namespace

namespace ftrain {
namespace dsa {

ThdCompressorCompactBwdProblem::ThdCompressorCompactBwdProblem(const FTrainDSAThdCompressorCompactBwdArgs& args,
                                                               const Device& device, const Restrictions& restrictions)
    : grad_compact_(args.grad_compact), cu_seqlens_(args.cu_seqlens), grad_hidden_(args.grad_hidden),
      grad_halo_(args.grad_halo), global_start_(args.global_start), ratio_(args.ratio),
      compressor_halo_(args.compressor_halo), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[4] = {&grad_compact_, &cu_seqlens_, &grad_hidden_, &grad_halo_};
    const char* const names[4]           = {"grad_compact", "cu_seqlens", "grad_hidden", "grad_halo"};
    for (std::size_t index = 0; index < 4; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSAThdCompressorCompactBwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSAThdCompressorCompactBwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    constexpr std::int32_t int32_max = std::numeric_limits<std::int32_t>::max();
    FTRAIN_REQUIRE(ratio_ >= 0 && ratio_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be in [0, %d], got %lld",
                   kDSAThdCompressorCompactBwd,
                   int32_max,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(compressor_halo_ >= 0 && compressor_halo_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compressor_halo must be in [0, %d], got %lld",
                   kDSAThdCompressorCompactBwd,
                   int32_max,
                   static_cast<long long>(compressor_halo_));
    const FTrainTensor* const inputs[]  = {&grad_compact_, &cu_seqlens_};
    const char* const input_names[]     = {"grad_compact", "cu_seqlens"};
    const FTrainTensor* const outputs[] = {&grad_hidden_, &grad_halo_};
    const char* const output_names[]    = {"grad_hidden", "grad_halo"};
    for (std::size_t output = 0; output < 2; ++output) {
        for (std::size_t input = 0; input < 2; ++input) {
            FTRAIN_REQUIRE(!overlaps(*outputs[output], *inputs[input]),
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: %s overlaps %s",
                           kDSAThdCompressorCompactBwd,
                           output_names[output],
                           input_names[input]);
        }
        for (std::size_t before = 0; before < output; ++before) {
            FTRAIN_REQUIRE(!overlaps(*outputs[output], *outputs[before]),
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: %s overlaps %s",
                           kDSAThdCompressorCompactBwd,
                           output_names[output],
                           output_names[before]);
        }
    }
    FTRAIN_REQUIRE(grad_hidden_.num_dims >= 1 && grad_compact_.num_dims >= 1 &&
                       grad_hidden_.data_type == grad_compact_.data_type &&
                       (grad_hidden_.data_type == FTRAIN_DATA_TYPE_FP32 ||
                        grad_hidden_.data_type == FTRAIN_DATA_TYPE_FP16 ||
                        grad_hidden_.data_type == FTRAIN_DATA_TYPE_BF16) &&
                       sameTrailingShape(grad_hidden_, grad_compact_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_hidden must have grad_compact's rank, dimensions but the first, and dtype, in FP32, FP16 "
                   "or BF16; " "got %s and %s",
                   kDSAThdCompressorCompactBwd,
                   grad_hidden_,
                   grad_compact_);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(grad_hidden_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_hidden has more rows than %d: %lld",
                   kDSAThdCompressorCompactBwd,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(grad_hidden_.dims[0])));
    const std::int64_t local_rows = static_cast<std::int64_t>(grad_hidden_.dims[0]);
    FTRAIN_REQUIRE(grad_halo_.num_dims >= 1 && grad_compact_.num_dims >= 1 &&
                       grad_halo_.data_type == grad_compact_.data_type &&
                       (grad_halo_.data_type == FTRAIN_DATA_TYPE_FP32 ||
                        grad_halo_.data_type == FTRAIN_DATA_TYPE_FP16 ||
                        grad_halo_.data_type == FTRAIN_DATA_TYPE_BF16) &&
                       sameTrailingShape(grad_halo_, grad_compact_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_halo must have grad_compact's rank, dimensions but the first, and dtype, in FP32, FP16 or "
                   "BF16; got " "%s and %s",
                   kDSAThdCompressorCompactBwd,
                   grad_halo_,
                   grad_compact_);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(grad_halo_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_halo has more rows than %d: %lld",
                   kDSAThdCompressorCompactBwd,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(grad_halo_.dims[0])));
    const std::int64_t halo_rows = static_cast<std::int64_t>(grad_halo_.dims[0]);
    FTRAIN_REQUIRE(grad_compact_.num_dims >= 1 && (grad_compact_.data_type == FTRAIN_DATA_TYPE_FP32 ||
                                                   grad_compact_.data_type == FTRAIN_DATA_TYPE_FP16 ||
                                                   grad_compact_.data_type == FTRAIN_DATA_TYPE_BF16),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_compact must be a tensor of rank one or more in FP32, FP16 or BF16, got %s",
                   kDSAThdCompressorCompactBwd,
                   grad_compact_);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(grad_compact_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: grad_compact has more rows than %d: %lld",
                   kDSAThdCompressorCompactBwd,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(grad_compact_.dims[0])));
    const std::int64_t compact_rows = static_cast<std::int64_t>(grad_compact_.dims[0]);
    FTRAIN_REQUIRE(global_start_ >= 0 && global_start_ <= int32_max - local_rows &&
                       halo_rows <= int32_max - local_rows && compressor_halo_ >= 0 && compressor_halo_ <= halo_rows &&
                       ratio_ > 0 && compact_rows > 0 && compact_rows % ratio_ == 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: invalid THD compressor geometry: global_start %lld, ratio %lld, compressor_halo %lld, "
                   "local_rows %lld, halo_rows %lld, compact_rows %lld",
                   kDSAThdCompressorCompactBwd,
                   static_cast<long long>(global_start_),
                   static_cast<long long>(ratio_),
                   static_cast<long long>(compressor_halo_),
                   static_cast<long long>(local_rows),
                   static_cast<long long>(halo_rows),
                   static_cast<long long>(compact_rows));
    row_bytes_ = rowBytes(grad_compact_, "grad_compact");
    FTRAIN_REQUIRE(cu_seqlens_.num_dims == 1 && static_cast<std::int64_t>(cu_seqlens_.dims[0]) >= 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be rank one and hold at least one entry, got %s",
                   kDSAThdCompressorCompactBwd,
                   cu_seqlens_);
    FTRAIN_REQUIRE(cu_seqlens_.data_type == FTRAIN_DATA_TYPE_INT32 && cu_seqlens_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be rank 1 in INT32, got %s",
                   kDSAThdCompressorCompactBwd,
                   cu_seqlens_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(cu_seqlens_.memory) % ftrain::elementBytes(cu_seqlens_.data_type) == 0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: cu_seqlens must be aligned to its element size, got memory %p",
        kDSAThdCompressorCompactBwd,
        cu_seqlens_.memory);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(cu_seqlens_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens has more entries than %d: %lld",
                   kDSAThdCompressorCompactBwd,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(cu_seqlens_.dims[0])));
}

// The Meta of an implementation of the THD compressor compact backward: the entry points a Plan takes it through.
struct ThdCompressorCompactBwdPrimMeta final {
    bool (*isApplicable)(const ThdCompressorCompactBwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const ThdCompressorCompactBwdProblem& problem);
};

// The Meta of TImpl, an implementation of the THD compressor compact backward: it has a static isApplicable(const
// ThdCompressorCompactBwdProblem&) and a constructor from const ThdCompressorCompactBwdProblem&.
template<typename TImpl>
ThdCompressorCompactBwdPrimMeta makeThdCompressorCompactBwdPrimMeta() {
    return ThdCompressorCompactBwdPrimMeta{
        [](const ThdCompressorCompactBwdProblem& problem) { return TImpl::isApplicable(problem); },
        [](const ThdCompressorCompactBwdProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerThdCompressorCompactBwdPrim(std::map<std::string, ThdCompressorCompactBwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeThdCompressorCompactBwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAThdCompressorCompactBwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the THD compressor compact backward, in develop's registration order.
std::map<std::string, ThdCompressorCompactBwdPrimMeta> registerAllPrims() {
    std::map<std::string, ThdCompressorCompactBwdPrimMeta> result;
    registerThdCompressorCompactBwdPrim<Bf16ThdCompressorCompactBwd>(result);
    registerThdCompressorCompactBwdPrim<Fp16ThdCompressorCompactBwd>(result);
    registerThdCompressorCompactBwdPrim<Fp32ThdCompressorCompactBwd>(result);
    return result;
}

// Every registered implementation of the THD compressor compact backward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, ThdCompressorCompactBwdPrimMeta> all_prims = registerAllPrims();

// develop's ThdCompressorCompactBwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype
// chain, its preferred implementation first.
std::vector<std::string> findCandidates(const ThdCompressorCompactBwdProblem& problem) {
    switch (problem.getGradCompactDataType()) {
        case FTRAIN_DATA_TYPE_BF16: return {"Bf16ThdCompressorCompactBwd"};
        case FTRAIN_DATA_TYPE_FP16: return {"Fp16ThdCompressorCompactBwd"};
        case FTRAIN_DATA_TYPE_FP32: return {"Fp32ThdCompressorCompactBwd"};
        default: return {};
    }
}

void findHandSelectedPrims(std::vector<const char*>& names, const ThdCompressorCompactBwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const ThdCompressorCompactBwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSAThdCompressorCompactBwdPlanStruct::FTrainDSAThdCompressorCompactBwdPlanStruct(
    const FTrainDSAThdCompressorCompactBwdArgs& args) {
    const ftrain::dsa::ThdCompressorCompactBwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericThdCompressorCompactBwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAThdCompressorCompactBwd: generic implementation %s does not support problem, tell develop to "
                   "update " "generic implementation",
                   ftrain::dsa::GenericThdCompressorCompactBwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericThdCompressorCompactBwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAThdCompressorCompactBwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
