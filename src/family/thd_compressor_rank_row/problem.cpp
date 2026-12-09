// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <limits>
#include <utility>

#include "flash_train/error.hpp"
#include "flash_train/family/thd_compressor_rank_row/problem.hpp"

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

ThdCompressorRankRowProblem::ThdCompressorRankRowProblem(Tensor cu_seqlens, Tensor cu_seqlens_comp, Tensor rank_rows,
                                                         Tensor local_rows, Tensor cp_size, Tensor ratio,
                                                         Tensor compressor_halo, Tensor capacity,
                                                         ThdCompressorRankRowAttributes)
    : cu_seqlens_(std::move(cu_seqlens)), cu_seqlens_comp_(std::move(cu_seqlens_comp)),
      rank_rows_(std::move(rank_rows)), local_rows_(std::move(local_rows)), cp_size_(std::move(cp_size)),
      ratio_(std::move(ratio)), compressor_halo_(std::move(compressor_halo)), capacity_(std::move(capacity)) {
    const auto local_rows_value =
        extent(hostScalar<std::int64_t>(local_rows_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto cp_size_value = extent(hostScalar<std::int64_t>(cp_size_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto ratio_value   = extent(hostScalar<std::int64_t>(ratio_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto compressor_halo_value =
        extent(hostScalar<std::int64_t>(compressor_halo_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto capacity_value = extent(hostScalar<std::int64_t>(capacity_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));

    const auto& cu_seqlens_view      = cu_seqlens_.getStorageView();
    const auto& cu_seqlens_comp_view = cu_seqlens_comp_.getStorageView();
    const auto& rank_rows_view       = rank_rows_.getStorageView();

    checkBuffers({&cu_seqlens_view, &cu_seqlens_comp_view}, {&rank_rows_view});
    const int prefix_length = prefixLength(cu_seqlens_view, FTRAIN_NUMERIC_TYPE_INT32);
    checkShape(cu_seqlens_comp_view, FTRAIN_NUMERIC_TYPE_INT32, {prefix_length});
    const auto& map_shape = rank_rows_view.getDims();
    require(map_shape.size() == 1, "THD compressor rank map must be rank one");
    const auto mapped_rows = extent(map_shape.front());
    checkShape(rank_rows_view, FTRAIN_NUMERIC_TYPE_INT32, {mapped_rows});
    require(cp_size_value > 0 && capacity_value > 0 && cp_size_value <= INT_MAX / capacity_value &&
                local_rows_value >= 0 && local_rows_value <= INT_MAX / cp_size_value && ratio_value > 0 &&
                compressor_halo_value >= 0 && (mapped_rows == 0 || local_rows_value > 0),
            "invalid THD compressor rank-row geometry");
}

int ThdCompressorRankRowProblem::getLocalRows() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(local_rows_.getStorageView()));
}

int ThdCompressorRankRowProblem::getCpSize() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(cp_size_.getStorageView()));
}

int ThdCompressorRankRowProblem::getRatio() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(ratio_.getStorageView()));
}

int ThdCompressorRankRowProblem::getCompressorHalo() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(compressor_halo_.getStorageView()));
}

int ThdCompressorRankRowProblem::getCapacity() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(capacity_.getStorageView()));
}

std::vector<std::uint64_t> ThdCompressorRankRowProblem::getProblemKey() const { return {}; }

}  // namespace ftrain
