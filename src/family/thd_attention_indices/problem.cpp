// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <limits>
#include <utility>

#include "flash_train/error.hpp"
#include "flash_train/family/thd_attention_indices/problem.hpp"

namespace ftrain {
namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw Exception(FTRAIN_STATUS_INVALID_ARGUMENT, "%s", message); }
}

template<typename T>
T readHostScalar(const StorageView& view) noexcept {
    T value;
    std::memcpy(&value, view.getMemory(), sizeof(value));
    return value;
}

template<typename T>
T hostScalar(const StorageView& view, FTrainNumericType type) {
    require(view.isHostMemory() && view.getDims().empty() && view.getNumericType() == type,
            "THD layout requires a rank-zero host scalar with the declared dtype");
    return readHostScalar<T>(view);
}

std::int64_t elementBytes(FTrainNumericType type) {
    switch (type) {
        case FTRAIN_NUMERIC_TYPE_UINT8: return 1;
        case FTRAIN_NUMERIC_TYPE_BF16:
        case FTRAIN_NUMERIC_TYPE_FP16: return 2;
        case FTRAIN_NUMERIC_TYPE_INT32:
        case FTRAIN_NUMERIC_TYPE_FP32: return 4;
        case FTRAIN_NUMERIC_TYPE_INT64: return 8;
        default: throw Exception(FTRAIN_STATUS_UNSUPPORTED, "unsupported THD layout storage type");
    }
}

std::int64_t bytes(const StorageView& view) {
    auto count       = elementBytes(view.getNumericType());
    const auto& dims = view.getDims();
    for (std::size_t i = 0; i < dims.size(); ++i) {
        if (dims[i] != 0 && count > std::numeric_limits<std::int64_t>::max() / dims[i]) {
            throw Exception(FTRAIN_STATUS_OVERFLOW, "THD layout byte count overflows int64_t");
        }
        count *= dims[i];
    }
    return count;
}

bool absent(const StorageView& view) {
    const auto& dims = view.getDims();
    return view.getMemory() == nullptr && dims.size() == 1 && dims.front() == 0;
}

struct BufferSpan {
    std::uintptr_t address;
    std::uint64_t size;
};

BufferSpan checkedSpan(const StorageView& view) {
    require(!view.isHostMemory() && view.getIndexType() == FTRAIN_INDEX_TYPE_CONTINUOUS,
            "THD layout requires contiguous device buffers");
    const auto address = reinterpret_cast<std::uintptr_t>(view.getMemory());
    const auto size    = static_cast<std::uint64_t>(bytes(view));
    require(address != 0 || size == 0, "THD layout has a null nonempty tensor");
    return {address, size};
}

int extent(std::int64_t dim) {
    require(dim >= 0 && dim <= INT_MAX, "THD layout extent exceeds signed 32-bit range");
    return static_cast<int>(dim);
}

void checkShape(const StorageView& view, FTrainNumericType dtype, std::initializer_list<std::int64_t> shape) {
    const auto& dims = view.getDims();
    require(view.getNumericType() == dtype && dims.size() == shape.size() &&
                std::equal(dims.begin(), dims.end(), shape.begin()),
            "THD layout tensor shape or dtype mismatch");
    require(reinterpret_cast<std::uintptr_t>(view.getMemory()) % elementBytes(dtype) == 0,
            "THD layout metadata address must be aligned");
}

int prefixLength(const StorageView& view, FTrainNumericType dtype) {
    const auto& dims = view.getDims();
    require(dims.size() == 1 && dims.front() >= 1, "THD layout requires a nonempty prefix vector");
    checkShape(view, dtype, {dims.front()});
    return extent(dims.front());
}

template<std::size_t Inputs, std::size_t Outputs>
void checkBuffers(const StorageView* const (&inputs)[Inputs], const StorageView* const (&outputs)[Outputs]) {
    const auto overlaps = [](BufferSpan a, BufferSpan b) {
        return a.size != 0 && b.size != 0 &&
               (a.address <= b.address ? b.address - a.address < a.size : a.address - b.address < b.size);
    };
    std::array<BufferSpan, Inputs> input_spans;
    std::array<BufferSpan, Outputs> output_spans;
    for (std::size_t i = 0; i < Inputs; ++i) input_spans[i] = checkedSpan(*inputs[i]);
    for (std::size_t i = 0; i < Outputs; ++i) {
        const auto out = checkedSpan(*outputs[i]);
        for (auto in : input_spans) { require(!overlaps(out, in), "THD layout input/output buffers overlap"); }
        for (std::size_t j = 0; j < i; ++j) {
            require(!overlaps(out, output_spans[j]), "THD layout output buffers overlap");
        }
        output_spans[i] = out;
    }
}
}  // namespace

ThdAttentionIndicesProblem::ThdAttentionIndicesProblem(
    Tensor cu_seqlens, Tensor cu_unpadded, Tensor cu_compressed, Tensor compressed_topk, Tensor seq_to_rank_row,
    Tensor indices, Tensor topk_length, Tensor physical_rows, Tensor padding_mask, Tensor window_indices,
    Tensor global_start, Tensor window_halo, Tensor window_size, Tensor ratio, Tensor compressed_width,
    Tensor sequence_major_rows, Tensor compressed_rows, Tensor compressed_base, Tensor for_indexer_loss,
    Tensor compressed_is_sequence_major, Tensor compressed_topk_is_physical, Tensor mask_padding_rows,
    ThdAttentionIndicesAttributes)
    : cu_seqlens_(std::move(cu_seqlens)), cu_unpadded_(std::move(cu_unpadded)),
      cu_compressed_(std::move(cu_compressed)), compressed_topk_(std::move(compressed_topk)),
      seq_to_rank_row_(std::move(seq_to_rank_row)), indices_(std::move(indices)), topk_length_(std::move(topk_length)),
      physical_rows_(std::move(physical_rows)), padding_mask_(std::move(padding_mask)),
      window_indices_(std::move(window_indices)), global_start_(std::move(global_start)),
      window_halo_(std::move(window_halo)), window_size_(std::move(window_size)), ratio_(std::move(ratio)),
      compressed_width_(std::move(compressed_width)), sequence_major_rows_(std::move(sequence_major_rows)),
      compressed_rows_(std::move(compressed_rows)), compressed_base_(std::move(compressed_base)),
      for_indexer_loss_(std::move(for_indexer_loss)),
      compressed_is_sequence_major_(std::move(compressed_is_sequence_major)),
      compressed_topk_is_physical_(std::move(compressed_topk_is_physical)),
      mask_padding_rows_(std::move(mask_padding_rows)) {
    const auto global_start_value = hostScalar<std::int64_t>(global_start_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64);
    const auto window_halo_value =
        extent(hostScalar<std::int64_t>(window_halo_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto window_size_value =
        extent(hostScalar<std::int64_t>(window_size_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto ratio_value = extent(hostScalar<std::int64_t>(ratio_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto compressed_width_value =
        extent(hostScalar<std::int64_t>(compressed_width_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto sequence_major_rows_value =
        extent(hostScalar<std::int64_t>(sequence_major_rows_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto compressed_rows_value =
        extent(hostScalar<std::int64_t>(compressed_rows_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto compressed_base_value =
        extent(hostScalar<std::int64_t>(compressed_base_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const bool for_indexer_loss_value =
        hostScalar<std::uint8_t>(for_indexer_loss_.getStorageView(), FTRAIN_NUMERIC_TYPE_UINT8) != 0;
    const bool compressed_is_sequence_major_value =
        hostScalar<std::uint8_t>(compressed_is_sequence_major_.getStorageView(), FTRAIN_NUMERIC_TYPE_UINT8) != 0;
    const bool compressed_topk_is_physical_value =
        hostScalar<std::uint8_t>(compressed_topk_is_physical_.getStorageView(), FTRAIN_NUMERIC_TYPE_UINT8) != 0;
    const bool mask_padding_rows_value =
        hostScalar<std::uint8_t>(mask_padding_rows_.getStorageView(), FTRAIN_NUMERIC_TYPE_UINT8) != 0;

    const auto& cu_seqlens_view      = cu_seqlens_.getStorageView();
    const auto& cu_unpadded_view     = cu_unpadded_.getStorageView();
    const auto& cu_compressed_view   = cu_compressed_.getStorageView();
    const auto& compressed_topk_view = compressed_topk_.getStorageView();
    const auto& seq_to_rank_row_view = seq_to_rank_row_.getStorageView();
    const auto& indices_view         = indices_.getStorageView();
    const auto& topk_length_view     = topk_length_.getStorageView();
    const auto& physical_rows_view   = physical_rows_.getStorageView();
    const auto& padding_mask_view    = padding_mask_.getStorageView();
    const auto& window_indices_view  = window_indices_.getStorageView();

    checkBuffers(
        {&cu_seqlens_view, &cu_unpadded_view, &cu_compressed_view, &compressed_topk_view, &seq_to_rank_row_view},
        {&indices_view, &topk_length_view, &physical_rows_view, &padding_mask_view, &window_indices_view});
    const auto prefix_type = cu_seqlens_view.getNumericType();
    require(prefix_type == FTRAIN_NUMERIC_TYPE_INT32 || prefix_type == FTRAIN_NUMERIC_TYPE_INT64,
            "THD attention prefixes must use int32 or int64");
    const int prefix_length          = prefixLength(cu_seqlens_view, prefix_type);
    const bool has_unpadded          = !absent(cu_unpadded_view);
    const bool has_compressed_prefix = !absent(cu_compressed_view);
    const bool has_topk              = !absent(compressed_topk_view);
    const bool has_rank_map          = !absent(seq_to_rank_row_view);
    if (has_unpadded) checkShape(cu_unpadded_view, prefix_type, {prefix_length});
    if (has_compressed_prefix) checkShape(cu_compressed_view, prefix_type, {prefix_length});
    if (has_rank_map) {
        const auto& shape = seq_to_rank_row_view.getDims();
        require(shape.size() == 1, "THD attention rank map must be rank one");
        checkShape(seq_to_rank_row_view, FTRAIN_NUMERIC_TYPE_INT32, {extent(shape.front())});
    }
    const auto& shape = indices_view.getDims();
    require(shape.size() == 2, "THD attention indices must be rank two");
    const auto local_rows  = extent(shape[0]);
    const auto total_width = extent(shape[1]);
    checkShape(indices_view, FTRAIN_NUMERIC_TYPE_INT32, {local_rows, total_width});
    if (has_topk) checkShape(compressed_topk_view, FTRAIN_NUMERIC_TYPE_INT32, {local_rows, compressed_width_value});
    const auto map_rows = compressed_is_sequence_major_value ? compressed_rows_value
                          : has_rank_map                     ? seq_to_rank_row_view.getDims().front()
                                                             : 0;
    require(global_start_value >= 0 && global_start_value <= INT64_MAX - local_rows && window_halo_value >= 0 &&
                window_halo_value <= INT_MAX - local_rows && window_size_value >= 0 &&
                window_size_value <= total_width && compressed_width_value >= 0 &&
                compressed_width_value <= total_width - window_size_value && ratio_value >= 0 &&
                compressed_base_value >= 0 && compressed_rows_value >= 0 &&
                std::int64_t(compressed_base_value) + compressed_rows_value <= std::int64_t(INT_MAX) + 1 &&
                sequence_major_rows_value >= 0 && sequence_major_rows_value <= map_rows,
            "invalid THD attention geometry");
    require((!for_indexer_loss_value || has_topk) &&
                (!compressed_topk_is_physical_value || compressed_is_sequence_major_value) &&
                (!compressed_topk_is_physical_value || compressed_width_value == 0 ||
                 (ratio_value > 0 && has_compressed_prefix)) &&
                (!mask_padding_rows_value || has_unpadded) &&
                (compressed_is_sequence_major_value || compressed_width_value == 0 || has_rank_map ||
                 sequence_major_rows_value == 0),
            "missing THD attention inputs for the selected mode");
    if (for_indexer_loss_value) {
        require(absent(topk_length_view), "THD indexer loss requires physical rows instead of topk lengths");
        checkShape(physical_rows_view, FTRAIN_NUMERIC_TYPE_INT32, {local_rows, compressed_width_value});
    } else {
        require(absent(physical_rows_view), "THD attention only writes physical rows for indexer loss");
        checkShape(topk_length_view, FTRAIN_NUMERIC_TYPE_INT32, {local_rows});
    }
    if (has_unpadded)
        checkShape(padding_mask_view, FTRAIN_NUMERIC_TYPE_UINT8, {local_rows});
    else
        require(absent(padding_mask_view), "THD padding mask requires an unpadded prefix");
    if (!absent(window_indices_view)) {
        checkShape(window_indices_view, FTRAIN_NUMERIC_TYPE_INT32, {local_rows, window_size_value});
    }
}

const void* ThdAttentionIndicesProblem::getCuCompressed() const noexcept {
    const auto& view = cu_compressed_.getStorageView();
    return absent(view) ? getCuSeqlens() : view.getMemory();
}

std::int64_t ThdAttentionIndicesProblem::getGlobalStart() const noexcept {
    return readHostScalar<std::int64_t>(global_start_.getStorageView());
}

int ThdAttentionIndicesProblem::getWindowHalo() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(window_halo_.getStorageView()));
}

int ThdAttentionIndicesProblem::getWindowSize() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(window_size_.getStorageView()));
}

int ThdAttentionIndicesProblem::getRatio() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(ratio_.getStorageView()));
}

int ThdAttentionIndicesProblem::getCompressedWidth() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(compressed_width_.getStorageView()));
}

int ThdAttentionIndicesProblem::getSequenceMajorRows() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(sequence_major_rows_.getStorageView()));
}

int ThdAttentionIndicesProblem::getCompressedRows() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(compressed_rows_.getStorageView()));
}

int ThdAttentionIndicesProblem::getCompressedBase() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(compressed_base_.getStorageView()));
}

bool ThdAttentionIndicesProblem::getForIndexerLoss() const noexcept {
    return readHostScalar<std::uint8_t>(for_indexer_loss_.getStorageView()) != 0;
}

bool ThdAttentionIndicesProblem::getCompressedIsSequenceMajor() const noexcept {
    return readHostScalar<std::uint8_t>(compressed_is_sequence_major_.getStorageView()) != 0;
}

bool ThdAttentionIndicesProblem::getCompressedTopkIsPhysical() const noexcept {
    return readHostScalar<std::uint8_t>(compressed_topk_is_physical_.getStorageView()) != 0;
}

bool ThdAttentionIndicesProblem::getMaskPaddingRows() const noexcept {
    return readHostScalar<std::uint8_t>(mask_padding_rows_.getStorageView()) != 0;
}

std::vector<std::uint64_t> ThdAttentionIndicesProblem::getProblemKey() const {
    return {static_cast<std::uint64_t>(getInt64Prefix())};
}

}  // namespace ftrain
