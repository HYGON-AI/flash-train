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
#include "flash_train/dsa/thd_attention_indices.hpp"
#include "flash_train/dsa/thd_attention_indices/int32_thd_attention_indices.hpp"
#include "flash_train/dsa/thd_attention_indices/int64_thd_attention_indices.hpp"
#include "flash_train/dsa/thd_attention_indices/generic_thd_attention_indices.hpp"

namespace {

// The THD attention indices's name: at the head of its messages.
constexpr const char* kDSAThdAttentionIndices = "DSAThdAttentionIndices";

// FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
void requireBytesFit(const FTrainTensor& tensor, const char* name) {
    std::uint64_t bytes = ftrain::elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(
                FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kDSAThdAttentionIndices, name);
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

ThdAttentionIndicesProblem::ThdAttentionIndicesProblem(const FTrainDSAThdAttentionIndicesArgs& args,
                                                       const Device& device, const Restrictions& restrictions)
    : cu_seqlens_(args.cu_seqlens), cu_unpadded_(args.cu_unpadded), cu_compressed_(args.cu_compressed),
      compressed_topk_(args.compressed_topk), seq_to_rank_row_(args.seq_to_rank_row), indices_(args.indices),
      topk_length_(args.topk_length), physical_rows_(args.physical_rows), padding_mask_(args.padding_mask),
      global_start_(args.global_start), window_halo_(args.window_halo), window_size_(args.window_size),
      ratio_(args.ratio), compressed_width_(args.compressed_width), compressed_rows_(args.compressed_rows),
      compressed_base_(args.compressed_base), compressed_is_sequence_major_(args.compressed_is_sequence_major),
      device_(device), restrictions_(restrictions) {
    const FTrainTensor* const tensors[9] = {&cu_seqlens_,
                                            cu_unpadded_,
                                            cu_compressed_,
                                            compressed_topk_,
                                            seq_to_rank_row_,
                                            &indices_,
                                            topk_length_,
                                            physical_rows_,
                                            padding_mask_};
    const char* const names[9]           = {"cu_seqlens",
                                            "cu_unpadded",
                                            "cu_compressed",
                                            "compressed_topk",
                                            "seq_to_rank_row",
                                            "indices",
                                            "topk_length",
                                            "physical_rows",
                                            "padding_mask"};
    for (std::size_t index = 0; index < 9; ++index) {
        if (tensors[index] == nullptr) { continue; }
        FTRAIN_REQUIRE(tensors[index]->memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: %s memory is null",
                       kDSAThdAttentionIndices,
                       names[index]);
        FTRAIN_REQUIRE(
            tensors[index]->data_type != FTRAIN_DATA_TYPE_INVALID && tensors[index]->data_type < FTRAIN_DATA_TYPE_COUNT,
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: %s has an invalid data type %u",
            kDSAThdAttentionIndices,
            names[index],
            static_cast<unsigned>(tensors[index]->data_type));
        requireBytesFit(*tensors[index], names[index]);
    }

    constexpr std::int32_t int32_max = std::numeric_limits<std::int32_t>::max();
    FTRAIN_REQUIRE(window_halo_ >= 0 && window_halo_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: window_halo must be in [0, %d], got %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(window_halo_));
    FTRAIN_REQUIRE(window_size_ >= 0 && window_size_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: window_size must be in [0, %d], got %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(window_size_));
    FTRAIN_REQUIRE(ratio_ >= 0 && ratio_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: ratio must be in [0, %d], got %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(ratio_));
    FTRAIN_REQUIRE(compressed_width_ >= 0 && compressed_width_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compressed_width must be in [0, %d], got %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(compressed_width_));
    const std::int64_t sequence_major_rows_value = getSequenceMajorRows();
    FTRAIN_REQUIRE(sequence_major_rows_value >= 0 && sequence_major_rows_value <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: sequence_major_rows must be in [0, %d], got %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(sequence_major_rows_value));
    FTRAIN_REQUIRE(compressed_rows_ >= 0 && compressed_rows_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compressed_rows must be in [0, %d], got %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(compressed_rows_));
    FTRAIN_REQUIRE(compressed_base_ >= 0 && compressed_base_ <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: compressed_base must be in [0, %d], got %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(compressed_base_));
    const bool for_indexer_loss_value  = physical_rows_ != nullptr;
    const FTrainTensor* const inputs[] = {
        &cu_seqlens_, cu_unpadded_, cu_compressed_, compressed_topk_, seq_to_rank_row_};
    const char* const input_names[] = {
        "cu_seqlens", "cu_unpadded", "cu_compressed", "compressed_topk", "seq_to_rank_row"};
    const FTrainTensor* const outputs[] = {&indices_, topk_length_, physical_rows_, padding_mask_};
    const char* const output_names[]    = {"indices", "topk_length", "physical_rows", "padding_mask"};
    for (std::size_t output = 0; output < 4; ++output) {
        if (outputs[output] == nullptr) { continue; }
        for (std::size_t input = 0; input < 5; ++input) {
            if (inputs[input] == nullptr) { continue; }
            FTRAIN_REQUIRE(!overlaps(*outputs[output], *inputs[input]),
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: %s overlaps %s",
                           kDSAThdAttentionIndices,
                           output_names[output],
                           input_names[input]);
        }
        for (std::size_t before = 0; before < output; ++before) {
            if (outputs[before] == nullptr) { continue; }
            FTRAIN_REQUIRE(!overlaps(*outputs[output], *outputs[before]),
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: %s overlaps %s",
                           kDSAThdAttentionIndices,
                           output_names[output],
                           output_names[before]);
        }
    }
    const FTrainDataType prefix_type = cu_seqlens_.data_type;
    FTRAIN_REQUIRE(prefix_type == FTRAIN_DATA_TYPE_INT32 || prefix_type == FTRAIN_DATA_TYPE_INT64,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: THD attention prefixes must use int32 or int64: prefix_type %s",
                   kDSAThdAttentionIndices,
                   ftrain::dataTypeToText(prefix_type));
    FTRAIN_REQUIRE(cu_seqlens_.num_dims == 1 && static_cast<std::int64_t>(cu_seqlens_.dims[0]) >= 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be rank one and hold at least one entry, got %s",
                   kDSAThdAttentionIndices,
                   cu_seqlens_);
    FTRAIN_REQUIRE(cu_seqlens_.data_type == prefix_type && cu_seqlens_.num_dims == 1,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens must be rank 1 in cu_seqlens's dtype, got %s",
                   kDSAThdAttentionIndices,
                   cu_seqlens_);
    FTRAIN_REQUIRE(
        reinterpret_cast<std::uintptr_t>(cu_seqlens_.memory) % ftrain::elementBytes(cu_seqlens_.data_type) == 0,
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: cu_seqlens must be aligned to its element size, got memory %p",
        kDSAThdAttentionIndices,
        cu_seqlens_.memory);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(cu_seqlens_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cu_seqlens has more entries than %d: %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(cu_seqlens_.dims[0])));
    const std::int64_t prefix_length = static_cast<std::int64_t>(cu_seqlens_.dims[0]);
    const bool has_unpadded          = (cu_unpadded_ != nullptr);
    const bool has_compressed_prefix = (cu_compressed_ != nullptr);
    const bool has_topk              = (compressed_topk_ != nullptr);
    const bool has_rank_map          = (seq_to_rank_row_ != nullptr);
    if (has_unpadded) {
        FTRAIN_REQUIRE(cu_unpadded_->data_type == prefix_type && cu_unpadded_->num_dims == 1 &&
                           static_cast<std::int64_t>(cu_unpadded_->dims[0]) == prefix_length,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: cu_unpadded must be rank 1 with dimensions (%lld) in cu_seqlens's dtype, got %s",
                       kDSAThdAttentionIndices,
                       static_cast<long long>(prefix_length),
                       (*cu_unpadded_));
        FTRAIN_REQUIRE(reinterpret_cast<std::uintptr_t>((*cu_unpadded_).memory) %
                               ftrain::elementBytes((*cu_unpadded_).data_type) ==
                           0,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: cu_unpadded must be aligned to its element size, got memory %p",
                       kDSAThdAttentionIndices,
                       (*cu_unpadded_).memory);
    }
    if (has_compressed_prefix) {
        FTRAIN_REQUIRE(cu_compressed_->data_type == prefix_type && cu_compressed_->num_dims == 1 &&
                           static_cast<std::int64_t>(cu_compressed_->dims[0]) == prefix_length,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: cu_compressed must be rank 1 with dimensions (%lld) in cu_seqlens's dtype, got %s",
                       kDSAThdAttentionIndices,
                       static_cast<long long>(prefix_length),
                       (*cu_compressed_));
        FTRAIN_REQUIRE(reinterpret_cast<std::uintptr_t>((*cu_compressed_).memory) %
                               ftrain::elementBytes((*cu_compressed_).data_type) ==
                           0,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: cu_compressed must be aligned to its element size, got memory %p",
                       kDSAThdAttentionIndices,
                       (*cu_compressed_).memory);
    }
    if (has_rank_map) {
        FTRAIN_REQUIRE(static_cast<std::int64_t>(seq_to_rank_row_->num_dims) == 1,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: THD attention rank map must be rank one",
                       kDSAThdAttentionIndices);
        FTRAIN_REQUIRE(static_cast<std::int64_t>(seq_to_rank_row_->dims[0]) <= int32_max,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: seq_to_rank_row has more entries than %d: %lld",
                       kDSAThdAttentionIndices,
                       int32_max,
                       static_cast<long long>(static_cast<std::int64_t>(seq_to_rank_row_->dims[0])));
        FTRAIN_REQUIRE(seq_to_rank_row_->data_type == FTRAIN_DATA_TYPE_INT32 && seq_to_rank_row_->num_dims == 1,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: seq_to_rank_row must be rank 1 in INT32, got %s",
                       kDSAThdAttentionIndices,
                       (*seq_to_rank_row_));
        FTRAIN_REQUIRE(reinterpret_cast<std::uintptr_t>((*seq_to_rank_row_).memory) %
                               ftrain::elementBytes((*seq_to_rank_row_).data_type) ==
                           0,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: seq_to_rank_row must be aligned to its element size, got memory %p",
                       kDSAThdAttentionIndices,
                       (*seq_to_rank_row_).memory);
    }
    FTRAIN_REQUIRE(static_cast<std::int64_t>(indices_.num_dims) == 2,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: THD attention indices must be rank two",
                   kDSAThdAttentionIndices);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(indices_.dims[0]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: indices has more entries than %d: %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(indices_.dims[0])));
    const std::int64_t local_rows = static_cast<std::int64_t>(indices_.dims[0]);
    FTRAIN_REQUIRE(static_cast<std::int64_t>(indices_.dims[1]) <= int32_max,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: indices has more entries than %d: %lld",
                   kDSAThdAttentionIndices,
                   int32_max,
                   static_cast<long long>(static_cast<std::int64_t>(indices_.dims[1])));
    const std::int64_t total_width = static_cast<std::int64_t>(indices_.dims[1]);
    FTRAIN_REQUIRE(indices_.data_type == FTRAIN_DATA_TYPE_INT32 && indices_.num_dims == 2 &&
                       static_cast<std::int64_t>(indices_.dims[0]) == local_rows &&
                       static_cast<std::int64_t>(indices_.dims[1]) == total_width,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: indices must be rank 2 with dimensions (%lld, %lld) in INT32, got %s",
                   kDSAThdAttentionIndices,
                   static_cast<long long>(local_rows),
                   static_cast<long long>(total_width),
                   indices_);
    FTRAIN_REQUIRE(reinterpret_cast<std::uintptr_t>(indices_.memory) % ftrain::elementBytes(indices_.data_type) == 0,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: indices must be aligned to its element size, got memory %p",
                   kDSAThdAttentionIndices,
                   indices_.memory);
    if (has_topk) {
        FTRAIN_REQUIRE(compressed_topk_->data_type == FTRAIN_DATA_TYPE_INT32 && compressed_topk_->num_dims == 2 &&
                           static_cast<std::int64_t>(compressed_topk_->dims[0]) == local_rows &&
                           static_cast<std::int64_t>(compressed_topk_->dims[1]) == compressed_width_,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: compressed_topk must be rank 2 with dimensions (%lld, %lld) in INT32, got %s",
                       kDSAThdAttentionIndices,
                       static_cast<long long>(local_rows),
                       static_cast<long long>(compressed_width_),
                       (*compressed_topk_));
        FTRAIN_REQUIRE(reinterpret_cast<std::uintptr_t>((*compressed_topk_).memory) %
                               ftrain::elementBytes((*compressed_topk_).data_type) ==
                           0,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: compressed_topk must be aligned to its element size, got memory %p",
                       kDSAThdAttentionIndices,
                       (*compressed_topk_).memory);
    }
    const std::int64_t map_rows =
        compressed_is_sequence_major_ ? compressed_rows_
        : has_rank_map ? (seq_to_rank_row_ == nullptr ? 0 : static_cast<std::int64_t>(seq_to_rank_row_->dims[0]))
                       : 0;
    FTRAIN_REQUIRE(global_start_ >= 0 && global_start_ <= std::numeric_limits<std::int64_t>::max() - local_rows &&
                       window_halo_ >= 0 && window_halo_ <= int32_max - local_rows && window_size_ >= 0 &&
                       window_size_ <= total_width && compressed_width_ >= 0 &&
                       compressed_width_ <= total_width - window_size_ && ratio_ >= 0 && compressed_base_ >= 0 &&
                       compressed_rows_ >= 0 &&
                       std::int64_t(compressed_base_) + compressed_rows_ <= std::int64_t(int32_max) + 1 &&
                       sequence_major_rows_value >= 0 && sequence_major_rows_value <= map_rows,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: invalid THD attention geometry: global_start %lld, local_rows %lld, window_halo %lld, "
                   "window_size %lld, total_width %lld, compressed_width %lld, ratio %lld, compressed_base %lld, "
                   "compressed_rows %lld, sequence_major_rows %lld, map_rows %lld",
                   kDSAThdAttentionIndices,
                   static_cast<long long>(global_start_),
                   static_cast<long long>(local_rows),
                   static_cast<long long>(window_halo_),
                   static_cast<long long>(window_size_),
                   static_cast<long long>(total_width),
                   static_cast<long long>(compressed_width_),
                   static_cast<long long>(ratio_),
                   static_cast<long long>(compressed_base_),
                   static_cast<long long>(compressed_rows_),
                   static_cast<long long>(sequence_major_rows_value),
                   static_cast<long long>(map_rows));
    FTRAIN_REQUIRE(
        (!for_indexer_loss_value || has_topk) &&
            (compressed_is_sequence_major_ || compressed_width_ == 0 || has_rank_map || sequence_major_rows_value == 0),
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: missing THD attention inputs for the selected mode: for_indexer_loss %lld, has_topk %lld, "
        "compressed_is_sequence_major %lld, compressed_width %lld, has_rank_map %lld, sequence_major_rows %lld",
        kDSAThdAttentionIndices,
        static_cast<long long>(for_indexer_loss_value),
        static_cast<long long>(has_topk),
        static_cast<long long>(compressed_is_sequence_major_),
        static_cast<long long>(compressed_width_),
        static_cast<long long>(has_rank_map),
        static_cast<long long>(sequence_major_rows_value));
    if (for_indexer_loss_value) {
        FTRAIN_REQUIRE(topk_length_ == nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: THD indexer loss requires physical rows instead of topk lengths",
                       kDSAThdAttentionIndices);
        FTRAIN_REQUIRE(physical_rows_->data_type == FTRAIN_DATA_TYPE_INT32 && physical_rows_->num_dims == 2 &&
                           static_cast<std::int64_t>(physical_rows_->dims[0]) == local_rows &&
                           static_cast<std::int64_t>(physical_rows_->dims[1]) == compressed_width_,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: physical_rows must be rank 2 with dimensions (%lld, %lld) in INT32, got %s",
                       kDSAThdAttentionIndices,
                       static_cast<long long>(local_rows),
                       static_cast<long long>(compressed_width_),
                       (*physical_rows_));
        FTRAIN_REQUIRE(reinterpret_cast<std::uintptr_t>((*physical_rows_).memory) %
                               ftrain::elementBytes((*physical_rows_).data_type) ==
                           0,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: physical_rows must be aligned to its element size, got memory %p",
                       kDSAThdAttentionIndices,
                       (*physical_rows_).memory);
    } else {
        FTRAIN_REQUIRE(topk_length_ != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: topk_length is missing",
                       kDSAThdAttentionIndices);
        FTRAIN_REQUIRE(topk_length_->data_type == FTRAIN_DATA_TYPE_INT32 && topk_length_->num_dims == 1 &&
                           static_cast<std::int64_t>(topk_length_->dims[0]) == local_rows,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: topk_length must be rank 1 with dimensions (%lld) in INT32, got %s",
                       kDSAThdAttentionIndices,
                       static_cast<long long>(local_rows),
                       (*topk_length_));
        FTRAIN_REQUIRE(reinterpret_cast<std::uintptr_t>((*topk_length_).memory) %
                               ftrain::elementBytes((*topk_length_).data_type) ==
                           0,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: topk_length must be aligned to its element size, got memory %p",
                       kDSAThdAttentionIndices,
                       (*topk_length_).memory);
    }
    if (has_unpadded) {
        FTRAIN_REQUIRE(padding_mask_ != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: padding_mask is missing",
                       kDSAThdAttentionIndices);
        FTRAIN_REQUIRE(padding_mask_->data_type == FTRAIN_DATA_TYPE_UINT8 && padding_mask_->num_dims == 1 &&
                           static_cast<std::int64_t>(padding_mask_->dims[0]) == local_rows,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: padding_mask must be rank 1 with dimensions (%lld) in UINT8, got %s",
                       kDSAThdAttentionIndices,
                       static_cast<long long>(local_rows),
                       (*padding_mask_));
        FTRAIN_REQUIRE(reinterpret_cast<std::uintptr_t>((*padding_mask_).memory) %
                               ftrain::elementBytes((*padding_mask_).data_type) ==
                           0,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: padding_mask must be aligned to its element size, got memory %p",
                       kDSAThdAttentionIndices,
                       (*padding_mask_).memory);
    } else {
        FTRAIN_REQUIRE(padding_mask_ == nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: THD padding mask requires an unpadded prefix",
                       kDSAThdAttentionIndices);
    }
}

// The Meta of an implementation of the THD attention indices: the entry points a Plan takes it through.
struct ThdAttentionIndicesPrimMeta final {
    bool (*isApplicable)(const ThdAttentionIndicesProblem& problem);
    std::unique_ptr<Primitive> (*makePrimitive)(const ThdAttentionIndicesProblem& problem);
};

// The Meta of TImpl, an implementation of the THD attention indices: it has a static isApplicable(const
// ThdAttentionIndicesProblem&) and a constructor from const ThdAttentionIndicesProblem&.
template<typename TImpl>
ThdAttentionIndicesPrimMeta makeThdAttentionIndicesPrimMeta() {
    return ThdAttentionIndicesPrimMeta{
        [](const ThdAttentionIndicesProblem& problem) { return TImpl::isApplicable(problem); },
        [](const ThdAttentionIndicesProblem& problem) -> std::unique_ptr<Primitive> {
            return std::make_unique<TImpl>(problem);
        }};
}

namespace {

// Registers TImpl under its name. A name registered twice ends the program as it starts: nothing
// catches during static initialization.
template<typename TImpl>
void registerThdAttentionIndicesPrim(std::map<std::string, ThdAttentionIndicesPrimMeta>& result) {
    const auto insertion = result.try_emplace(TImpl::name(), makeThdAttentionIndicesPrimMeta<TImpl>());
    FTRAIN_REQUIRE(insertion.second,
                   FTRAIN_STATUS_INTERNAL_ERROR,
                   "DSAThdAttentionIndices: implementation %s is registered twice",
                   TImpl::name());
}

// Every implementation of the THD attention indices, in develop's registration order.
std::map<std::string, ThdAttentionIndicesPrimMeta> registerAllPrims() {
    std::map<std::string, ThdAttentionIndicesPrimMeta> result;
    registerThdAttentionIndicesPrim<Int32ThdAttentionIndices>(result);
    registerThdAttentionIndicesPrim<Int64ThdAttentionIndices>(result);
    return result;
}

// Every registered implementation of the THD attention indices by name, in name order, registered as the
// program starts; the generic one is not registered.
const std::map<std::string, ThdAttentionIndicesPrimMeta> all_prims = registerAllPrims();

// develop's ThdAttentionIndicesRegistrationOrderFinder::findCandidates: the registered names of the call's dtype chain,
// its preferred implementation first.
std::vector<std::string> findCandidates(const ThdAttentionIndicesProblem& problem) {
    return {problem.getInt64Prefix() ? "Int64ThdAttentionIndices" : "Int32ThdAttentionIndices"};
}

void findHandSelectedPrims(std::vector<const char*>& names, const ThdAttentionIndicesProblem& problem) {
    // As develop's engine offered them: each applicable candidate, in the finder's order.
    for (const std::string& candidate : findCandidates(problem)) {
        const auto found = all_prims.find(candidate);
        if (found != all_prims.end() && found->second.isApplicable(problem)) { names.push_back(found->first.c_str()); }
    }
}

void findApplicablePrims(std::vector<const char*>& names, const ThdAttentionIndicesProblem& problem) {
    for (const auto& [name, meta] : all_prims) {
        if (meta.isApplicable(problem)) { names.push_back(name.c_str()); }
    }
}

}  // namespace

}  // namespace dsa
}  // namespace ftrain

FTrainDSAThdAttentionIndicesPlanStruct::FTrainDSAThdAttentionIndicesPlanStruct(
    const FTrainDSAThdAttentionIndicesArgs& args) {
    const ftrain::dsa::ThdAttentionIndicesProblem problem{args, ftrain::currentDevice(), ftrain::restrictions()};
    FTRAIN_REQUIRE(ftrain::dsa::GenericThdAttentionIndices::isApplicable(problem),
                   FTRAIN_STATUS_UNSUPPORTED,
                   "DSAThdAttentionIndices: generic implementation %s does not support problem, tell develop to update "
                   "generic implementation",
                   ftrain::dsa::GenericThdAttentionIndices::name());
    std::vector<const char*> names;
    if (!problem.getRestrictions().skip_finds) { ftrain::dsa::findHandSelectedPrims(names, problem); }
    if (names.empty()) { ftrain::dsa::findApplicablePrims(names, problem); }
    primitives.reserve(names.size() + 1);
    primitives.push_back(std::make_unique<ftrain::dsa::GenericThdAttentionIndices>(problem));
    for (const char* name : names) {
        const auto found = ftrain::dsa::all_prims.find(name);
        FTRAIN_REQUIRE(found != ftrain::dsa::all_prims.end(),
                       FTRAIN_STATUS_INTERNAL_ERROR,
                       "DSAThdAttentionIndices: no implementation is named %s",
                       name);
        primitives.push_back(found->second.makePrimitive(problem));
    }
}
