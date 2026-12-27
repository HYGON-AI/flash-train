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
#include "flash_train/dsa/thd_compressor_rank_row.hpp"
#include "flash_train/dsa/thd_compressor_rank_row/int32_thd_compressor_rank_row.hpp"
#include "flash_train/dsa/thd_compressor_rank_row/generic_thd_compressor_rank_row.hpp"

namespace {

// The THD compressor rank-row's name: at the head of its messages.
constexpr const char* kDSAThdCompressorRankRow = "DSAThdCompressorRankRow";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSAThdCompressorRankRow, name);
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
}  // namespace

namespace ftrain {
namespace dsa {

ThdCompressorRankRowProblem::ThdCompressorRankRowProblem(const FTrainDSAThdCompressorRankRowArgs& args,
                                                         const Device& device, const Restrictions& restrictions)
    : cu_seqlens_(args.cu_seqlens), cu_seqlens_comp_(args.cu_seqlens_comp), rank_rows_(args.rank_rows),
      local_rows_(args.local_rows), cp_size_(args.cp_size), ratio_(args.ratio), compressor_halo_(args.compressor_halo),
      capacity_(args.capacity), device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[3] = {&cu_seqlens_, &cu_seqlens_comp_, &rank_rows_};
    const char* const names[3]           = {"cu_seqlens", "cu_seqlens_comp", "rank_rows"};
    for (std::size_t index = 0; index < 3; ++index) {
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSAThdCompressorRankRow,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSAThdCompressorRankRow,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    constexpr std::int32_t int32_max = std::numeric_limits<std::int32_t>::max();
    FTRAIN_REQUIRE(local_rows_ >= 0 && local_rows_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: local_rows must be in [0, %d], got %lld",
                   kDSAThdCompressorRankRow,
                   int32_max,
                   static_cast<long long>(local_rows_));
    FTRAIN_REQUIRE(cp_size_ >= 0 && cp_size_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cp_size must be in [0, %d], got %lld",
                   kDSAThdCompressorRankRow,
                   int32_max,
                   static_cast<long long>(cp_size_));
    FTRAIN_REQUIRE(ratio_ >= 0 && ratio_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be in [0, %d], got %lld",
                   kDSAThdCompressorRankRow,
                   int32_max,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(compressor_halo_ >= 0 && compressor_halo_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compressor_halo must be in [0, %d], got %lld",
                   kDSAThdCompressorRankRow,
                   int32_max,
                   static_cast<long long>(compressor_halo_));
    FTRAIN_REQUIRE(capacity_ >= 0 && capacity_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: capacity must be in [0, %d], got %lld",
                   kDSAThdCompressorRankRow,
                   int32_max,
                   static_cast<long long>(capacity_));
    FTRAIN_REQUIRE(!overlaps(rank_rows_, cu_seqlens_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: rank_rows overlaps cu_seqlens",
                   kDSAThdCompressorRankRow);
    FTRAIN_REQUIRE(!overlaps(rank_rows_, cu_seqlens_comp_),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: rank_rows overlaps cu_seqlens_comp",
                   kDSAThdCompressorRankRow);
    FTRAIN_REQUIRE(cu_seqlens_.num_dims == 1 && static_cast<std::int64_t>(cu_seqlens_.dims[0]) >= 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be rank one and hold at least one entry, got %s",
                   kDSAThdCompressorRankRow,
                   cu_seqlens_);
    FTRAIN_REQUIRE(cu_seqlens_.data_type == FTRAIN_DATA_TYPE_INT32 && cu_seqlens_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be rank 1 in INT32, got %s",
                   kDSAThdCompressorRankRow,
                   cu_seqlens_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(cu_seqlens_.memory) % ftrain::elementBytes(cu_seqlens_.data_type) == 0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: cu_seqlens must be aligned to its element size, got memory %p",
        kDSAThdCompressorRankRow,
        cu_seqlens_.memory);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(cu_seqlens_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens has more entries than %d: %lld",
                   kDSAThdCompressorRankRow,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(cu_seqlens_.dims[0])));
    const std::int64_t prefix_length = static_cast<std::int64_t>(cu_seqlens_.dims[0]);
    FTRAIN_REQUIRE(cu_seqlens_comp_.data_type == FTRAIN_DATA_TYPE_INT32 && cu_seqlens_comp_.num_dims == 1 &&
                       static_cast<std::int64_t>(cu_seqlens_comp_.dims[0]) == prefix_length,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens_comp must be rank 1 with dimensions (%lld) in INT32, got %s",
                   kDSAThdCompressorRankRow,
                   static_cast<long long>(prefix_length),
                   cu_seqlens_comp_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(cu_seqlens_comp_.memory) % ftrain::elementBytes(cu_seqlens_comp_.data_type) ==
            0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: cu_seqlens_comp must be aligned to its element size, got memory %p",
        kDSAThdCompressorRankRow,
        cu_seqlens_comp_.memory);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(rank_rows_.num_dims) == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: THD compressor rank map must be rank one",
                   kDSAThdCompressorRankRow);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(rank_rows_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: rank_rows has more entries than %d: %lld",
                   kDSAThdCompressorRankRow,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(rank_rows_.dims[0])));
    const std::int64_t mapped_rows = static_cast<std::int64_t>(rank_rows_.dims[0]);
    FTRAIN_REQUIRE(rank_rows_.data_type == FTRAIN_DATA_TYPE_INT32 && rank_rows_.num_dims == 1 &&
                       static_cast<std::int64_t>(rank_rows_.dims[0]) == mapped_rows,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: rank_rows must be rank 1 with dimensions (%lld) in INT32, got %s",
                   kDSAThdCompressorRankRow,
                   static_cast<long long>(mapped_rows),
                   rank_rows_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(rank_rows_.memory) % ftrain::elementBytes(rank_rows_.data_type) == 0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: rank_rows must be aligned to its element size, got memory %p",
        kDSAThdCompressorRankRow,
        rank_rows_.memory);
    FTRAIN_REQUIRE(cp_size_ > 0 && capacity_ > 0 && cp_size_ <= int32_max / capacity_ && local_rows_ >= 0 &&
                       local_rows_ <= int32_max / cp_size_ && ratio_ > 0 && compressor_halo_ >= 0 &&
                       (mapped_rows == 0 || local_rows_ > 0),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: invalid THD compressor rank-row geometry: local_rows %lld, cp_size %lld, ratio %lld, "
                   "compressor_halo %lld, capacity %lld, mapped_rows %lld",
                   kDSAThdCompressorRankRow,
                   static_cast<long long>(local_rows_),
                   static_cast<long long>(cp_size_),
                   static_cast<long long>(ratio_),
                   static_cast<long long>(compressor_halo_),
                   static_cast<long long>(capacity_),
                   static_cast<long long>(mapped_rows));
}

// The Meta of an implementation of the THD compressor rank-row: the entry points a Plan takes it through.
struct ThdCompressorRankRowPrimMeta final {
    bool (*isApplicable)(const ThdCompressorRankRowProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const ThdCompressorRankRowProblem& problem);
};

// The Meta of TImpl, an implementation of the THD compressor rank-row: it has a static isApplicable(const
// ThdCompressorRankRowProblem&) and a constructor from const ThdCompressorRankRowProblem&.
template<typename TImpl>
ThdCompressorRankRowPrimMeta makeThdCompressorRankRowPrimMeta() {
    return ThdCompressorRankRowPrimMeta{
        [](const ThdCompressorRankRowProblem& problem) { return TImpl::isApplicable(problem); },
        [](const ThdCompressorRankRowProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerThdCompressorRankRowPrim(std::map<std::string, ThdCompressorRankRowPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeThdCompressorRankRowPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAThdCompressorRankRow: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the THD compressor rank-row, in develop's registration order.
std::map<std::string, ThdCompressorRankRowPrimMeta> registerAllPrims() {
    std::map<std::string, ThdCompressorRankRowPrimMeta> result;
    registerThdCompressorRankRowPrim<Int32ThdCompressorRankRow>(result);
    return result;
}

// Every registered implementation of the THD compressor rank-row by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, ThdCompressorRankRowPrimMeta> all_prims = registerAllPrims();

// develop's ThdCompressorRankRowRegistrationOrderFinder::findCandidates: the registered names of the call's dtype
// chain, its preferred implementation first.
std::vector<std::string> findCandidates(const ThdCompressorRankRowProblem&) { return {"Int32ThdCompressorRankRow"}; }

void findHandSelectedPrims(std::vector<const char*>& names, const ThdCompressorRankRowProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const ThdCompressorRankRowProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSAThdCompressorRankRowPlanStruct::FTrainDSAThdCompressorRankRowPlanStruct(
    const FTrainDSAThdCompressorRankRowArgs& args) {
    const ftrain::dsa::ThdCompressorRankRowProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericThdCompressorRankRow::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAThdCompressorRankRow: generic implementation %s does not support problem, tell develop to "
                   "update " "generic implementation",
                   ftrain::dsa::GenericThdCompressorRankRow::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericThdCompressorRankRow>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAThdCompressorRankRow: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
