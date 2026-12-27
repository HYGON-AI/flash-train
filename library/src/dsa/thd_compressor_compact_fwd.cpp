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
#include "flash_train/dsa/thd_compressor_compact_fwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/bf16_thd_compressor_compact_fwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/fp16_thd_compressor_compact_fwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/fp32_thd_compressor_compact_fwd.hpp"
#include "flash_train/dsa/thd_compressor_compact_fwd/generic_thd_compressor_compact_fwd.hpp"

namespace {

// The THD compressor compact forward's name: at the head of its messages.
constexpr const char* kDSAThdCompressorCompactFwd = "DSAThdCompressorCompactFwd";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW,
                         "%s: %s's byte size does not fit in uint64_t",
                         kDSAThdCompressorCompactFwd,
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
                         kDSAThdCompressorCompactFwd,
                         name);
        }
        bytes *= dim;
    }
    return static_cast<std::int64_t>(bytes);
}
}  // namespace

namespace ftrain {
namespace dsa {

ThdCompressorCompactFwdProblem::ThdCompressorCompactFwdProblem(const FTrainDSAThdCompressorCompactFwdArgs& args,
                                                               const Device& device, const Restrictions& restrictions)
    : hidden_(args.hidden), halo_(args.halo), cu_seqlens_(args.cu_seqlens), compact_(args.compact),
      group_ids_(args.group_ids), positions_(args.positions), local_cu_(args.local_cu),
      local_cu_comp_(args.local_cu_comp), global_cu_comp_(args.global_cu_comp), global_start_(args.global_start),
      ratio_(args.ratio), compressor_halo_(args.compressor_halo), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[9] = {&hidden_,
                                            &halo_,
                                            &cu_seqlens_,
                                            &compact_,
                                            &group_ids_,
                                            &positions_,
                                            &local_cu_,
                                            &local_cu_comp_,
                                            &global_cu_comp_};
    const char* const names[9]           = {"hidden",
                                            "halo",
                                            "cu_seqlens",
                                            "compact",
                                            "group_ids",
                                            "positions",
                                            "local_cu",
                                            "local_cu_comp",
                                            "global_cu_comp"};
    for (std::size_t index = 0; index < 9; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSAThdCompressorCompactFwd,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSAThdCompressorCompactFwd,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    constexpr std::int32_t int32_max = std::numeric_limits<std::int32_t>::max();
    FTRAIN_REQUIRE(ratio_ >= 0 && ratio_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be in [0, %d], got %lld",
                   kDSAThdCompressorCompactFwd,
                   int32_max,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(compressor_halo_ >= 0 && compressor_halo_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compressor_halo must be in [0, %d], got %lld",
                   kDSAThdCompressorCompactFwd,
                   int32_max,
                   static_cast<long long>(compressor_halo_));
    const FTrainTensor* const inputs[]  = {&hidden_, &halo_, &cu_seqlens_};
    const char* const input_names[]     = {"hidden", "halo", "cu_seqlens"};
    const FTrainTensor* const outputs[] = {
        &compact_, &group_ids_, &positions_, &local_cu_, &local_cu_comp_, &global_cu_comp_};
    const char* const output_names[] = {
        "compact", "group_ids", "positions", "local_cu", "local_cu_comp", "global_cu_comp"};
    for (std::size_t output = 0; output < 6; ++output) {
        for (std::size_t input = 0; input < 3; ++input) {
            FTRAIN_REQUIRE(!overlaps(*outputs[output], *inputs[input]),
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: %s overlaps %s",
                           kDSAThdCompressorCompactFwd,
                           output_names[output],
                           input_names[input]);
        }
        for (std::size_t before = 0; before < output; ++before) {
            FTRAIN_REQUIRE(!overlaps(*outputs[output], *outputs[before]),
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: %s overlaps %s",
                           kDSAThdCompressorCompactFwd,
                           output_names[output],
                           output_names[before]);
        }
    }
    FTRAIN_REQUIRE(hidden_.num_dims >= 1 &&
                       (hidden_.data_type == FTRAIN_DATA_TYPE_FP32 || hidden_.data_type == FTRAIN_DATA_TYPE_FP16 ||
                        hidden_.data_type == FTRAIN_DATA_TYPE_BF16),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: hidden must be a tensor of rank one or more in FP32, FP16 or BF16, got %s",
                   kDSAThdCompressorCompactFwd,
                   hidden_);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(hidden_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: hidden has more rows than %d: %lld",
                   kDSAThdCompressorCompactFwd,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(hidden_.dims[0])));
    const std::int64_t local_rows = static_cast<std::int64_t>(hidden_.dims[0]);
    FTRAIN_REQUIRE(
        halo_.num_dims >= 1 && hidden_.num_dims >= 1 && halo_.data_type == hidden_.data_type &&
            (halo_.data_type == FTRAIN_DATA_TYPE_FP32 || halo_.data_type == FTRAIN_DATA_TYPE_FP16 ||
             halo_.data_type == FTRAIN_DATA_TYPE_BF16) &&
            sameTrailingShape(halo_, hidden_),
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: halo must have hidden's rank, dimensions but the first, and dtype, in FP32, FP16 or BF16; got %s and %s",
        kDSAThdCompressorCompactFwd,
        halo_,
        hidden_);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(halo_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: halo has more rows than %d: %lld",
                   kDSAThdCompressorCompactFwd,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(halo_.dims[0])));
    const std::int64_t halo_rows = static_cast<std::int64_t>(halo_.dims[0]);
    FTRAIN_REQUIRE(compact_.num_dims >= 1 && hidden_.num_dims >= 1 && compact_.data_type == hidden_.data_type &&
                       (compact_.data_type == FTRAIN_DATA_TYPE_FP32 || compact_.data_type == FTRAIN_DATA_TYPE_FP16 ||
                        compact_.data_type == FTRAIN_DATA_TYPE_BF16) &&
                       sameTrailingShape(compact_, hidden_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compact must have hidden's rank, dimensions but the first, and dtype, in FP32, FP16 or BF16; "
                   "got %s and %s",
                   kDSAThdCompressorCompactFwd,
                   compact_,
                   hidden_);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(compact_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compact has more rows than %d: %lld",
                   kDSAThdCompressorCompactFwd,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(compact_.dims[0])));
    const std::int64_t compact_rows = static_cast<std::int64_t>(compact_.dims[0]);
    FTRAIN_REQUIRE(global_start_ >= 0 && global_start_ <= int32_max - local_rows &&
                       halo_rows <= int32_max - local_rows && compressor_halo_ >= 0 && compressor_halo_ <= halo_rows &&
                       ratio_ > 0 && compact_rows > 0 && compact_rows % ratio_ == 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: invalid THD compressor geometry: global_start %lld, ratio %lld, compressor_halo %lld, "
                   "local_rows %lld, halo_rows %lld, compact_rows %lld",
                   kDSAThdCompressorCompactFwd,
                   static_cast<long long>(global_start_),
                   static_cast<long long>(ratio_),
                   static_cast<long long>(compressor_halo_),
                   static_cast<long long>(local_rows),
                   static_cast<long long>(halo_rows),
                   static_cast<long long>(compact_rows));
    const std::int64_t capacity = compact_rows / ratio_;
    row_bytes_                  = rowBytes(hidden_, "hidden");
    FTRAIN_REQUIRE(cu_seqlens_.num_dims == 1 && static_cast<std::int64_t>(cu_seqlens_.dims[0]) >= 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be rank one and hold at least one entry, got %s",
                   kDSAThdCompressorCompactFwd,
                   cu_seqlens_);
    FTRAIN_REQUIRE(cu_seqlens_.data_type == FTRAIN_DATA_TYPE_INT32 && cu_seqlens_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be rank 1 in INT32, got %s",
                   kDSAThdCompressorCompactFwd,
                   cu_seqlens_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(cu_seqlens_.memory) % ftrain::elementBytes(cu_seqlens_.data_type) == 0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: cu_seqlens must be aligned to its element size, got memory %p",
        kDSAThdCompressorCompactFwd,
        cu_seqlens_.memory);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(cu_seqlens_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens has more entries than %d: %lld",
                   kDSAThdCompressorCompactFwd,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(cu_seqlens_.dims[0])));
    const std::int64_t prefix_length = static_cast<std::int64_t>(cu_seqlens_.dims[0]);
    FTRAIN_REQUIRE(group_ids_.data_type == FTRAIN_DATA_TYPE_INT32 && group_ids_.num_dims == 1 &&
                       static_cast<std::int64_t>(group_ids_.dims[0]) == capacity,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: group_ids must be rank 1 with dimensions (%lld) in INT32, got %s",
                   kDSAThdCompressorCompactFwd,
                   static_cast<long long>(capacity),
                   group_ids_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(group_ids_.memory) % ftrain::elementBytes(group_ids_.data_type) == 0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: group_ids must be aligned to its element size, got memory %p",
        kDSAThdCompressorCompactFwd,
        group_ids_.memory);
    FTRAIN_REQUIRE(positions_.data_type == FTRAIN_DATA_TYPE_INT32 && positions_.num_dims == 1 &&
                       static_cast<std::int64_t>(positions_.dims[0]) == capacity,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: positions must be rank 1 with dimensions (%lld) in INT32, got %s",
                   kDSAThdCompressorCompactFwd,
                   static_cast<long long>(capacity),
                   positions_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(positions_.memory) % ftrain::elementBytes(positions_.data_type) == 0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: positions must be aligned to its element size, got memory %p",
        kDSAThdCompressorCompactFwd,
        positions_.memory);
    FTRAIN_REQUIRE(local_cu_.data_type == FTRAIN_DATA_TYPE_INT32 && local_cu_.num_dims == 1 &&
                       static_cast<std::int64_t>(local_cu_.dims[0]) == prefix_length,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: local_cu must be rank 1 with dimensions (%lld) in INT32, got %s",
                   kDSAThdCompressorCompactFwd,
                   static_cast<long long>(prefix_length),
                   local_cu_);
    FTRAIN_REQUIRE(reinterpret_cast<std::uintptr_t>(local_cu_.memory) % ftrain::elementBytes(local_cu_.data_type) == 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: local_cu must be aligned to its element size, got memory %p",
                   kDSAThdCompressorCompactFwd,
                   local_cu_.memory);
    FTRAIN_REQUIRE(local_cu_comp_.data_type == FTRAIN_DATA_TYPE_INT32 && local_cu_comp_.num_dims == 1 &&
                       static_cast<std::int64_t>(local_cu_comp_.dims[0]) == prefix_length,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: local_cu_comp must be rank 1 with dimensions (%lld) in INT32, got %s",
                   kDSAThdCompressorCompactFwd,
                   static_cast<long long>(prefix_length),
                   local_cu_comp_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(local_cu_comp_.memory) % ftrain::elementBytes(local_cu_comp_.data_type) == 0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: local_cu_comp must be aligned to its element size, got memory %p",
        kDSAThdCompressorCompactFwd,
        local_cu_comp_.memory);
    FTRAIN_REQUIRE(global_cu_comp_.data_type == FTRAIN_DATA_TYPE_INT32 && global_cu_comp_.num_dims == 1 &&
                       static_cast<std::int64_t>(global_cu_comp_.dims[0]) == prefix_length,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: global_cu_comp must be rank 1 with dimensions (%lld) in INT32, got %s",
                   kDSAThdCompressorCompactFwd,
                   static_cast<long long>(prefix_length),
                   global_cu_comp_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(global_cu_comp_.memory) % ftrain::elementBytes(global_cu_comp_.data_type) == 0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: global_cu_comp must be aligned to its element size, got memory %p",
        kDSAThdCompressorCompactFwd,
        global_cu_comp_.memory);
}

// The Meta of an implementation of the THD compressor compact forward: the entry points a Plan takes it through.
struct ThdCompressorCompactFwdPrimMeta final {
    bool (*isApplicable)(const ThdCompressorCompactFwdProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const ThdCompressorCompactFwdProblem& problem);
};

// The Meta of TImpl, an implementation of the THD compressor compact forward: it has a static isApplicable(const
// ThdCompressorCompactFwdProblem&) and a constructor from const ThdCompressorCompactFwdProblem&.
template<typename TImpl>
ThdCompressorCompactFwdPrimMeta makeThdCompressorCompactFwdPrimMeta() {
    return ThdCompressorCompactFwdPrimMeta{
        [](const ThdCompressorCompactFwdProblem& problem) { return TImpl::isApplicable(problem); },
        [](const ThdCompressorCompactFwdProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerThdCompressorCompactFwdPrim(std::map<std::string, ThdCompressorCompactFwdPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeThdCompressorCompactFwdPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAThdCompressorCompactFwd: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the THD compressor compact forward, in develop's registration order.
std::map<std::string, ThdCompressorCompactFwdPrimMeta> registerAllPrims() {
    std::map<std::string, ThdCompressorCompactFwdPrimMeta> result;
    registerThdCompressorCompactFwdPrim<Bf16ThdCompressorCompactFwd>(result);
    registerThdCompressorCompactFwdPrim<Fp16ThdCompressorCompactFwd>(result);
    registerThdCompressorCompactFwdPrim<Fp32ThdCompressorCompactFwd>(result);
    return result;
}

// Every registered implementation of the THD compressor compact forward by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, ThdCompressorCompactFwdPrimMeta> all_prims = registerAllPrims();

// develop's ThdCompressorCompactFwdRegistrationOrderFinder::findCandidates: the registered names of the call's dtype
// chain, its preferred implementation first.
std::vector<std::string> findCandidates(const ThdCompressorCompactFwdProblem& problem) {
    switch (problem.getHiddenDataType()) {
        case FTRAIN_DATA_TYPE_BF16: return {"Bf16ThdCompressorCompactFwd"};
        case FTRAIN_DATA_TYPE_FP16: return {"Fp16ThdCompressorCompactFwd"};
        case FTRAIN_DATA_TYPE_FP32: return {"Fp32ThdCompressorCompactFwd"};
        default: return {};
    }
}

void findHandSelectedPrims(std::vector<const char*>& names, const ThdCompressorCompactFwdProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const ThdCompressorCompactFwdProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSAThdCompressorCompactFwdPlanStruct::FTrainDSAThdCompressorCompactFwdPlanStruct(
    const FTrainDSAThdCompressorCompactFwdArgs& args) {
    const ftrain::dsa::ThdCompressorCompactFwdProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericThdCompressorCompactFwd::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAThdCompressorCompactFwd: generic implementation %s does not support problem, tell develop to "
                   "update " "generic implementation",
                   ftrain::dsa::GenericThdCompressorCompactFwd::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericThdCompressorCompactFwd>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAThdCompressorCompactFwd: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
