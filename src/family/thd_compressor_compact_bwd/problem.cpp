// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <limits>
#include <utility>

#include "flash_train/error.hpp"
#include "flash_train/family/thd_compressor_compact_bwd/problem.hpp"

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

std::int64_t bytes(const StorageView& view, std::size_t first = 0) {
    auto count       = elementBytes(view.getNumericType());
    const auto& dims = view.getDims();
    for (std::size_t i = first; i < dims.size(); ++i) {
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

int rows(const StorageView& view, const StorageView& reference) {
    const auto& dims     = view.getDims();
    const auto& expected = reference.getDims();
    const auto dtype     = view.getNumericType();
    require(!dims.empty() && !expected.empty() && dtype == reference.getNumericType() &&
                (dtype == FTRAIN_NUMERIC_TYPE_FP32 || dtype == FTRAIN_NUMERIC_TYPE_FP16 ||
                 dtype == FTRAIN_NUMERIC_TYPE_BF16) &&
                dims.size() == expected.size() && std::equal(dims.begin() + 1, dims.end(), expected.begin() + 1),
            "THD compressor rows must have the same shape and floating dtype");
    return extent(dims.front());
}

void checkCompressorGeometry(std::int64_t start, int local_rows, int halo_rows, int compact_rows, int ratio,
                             int compressor_halo) {
    require(start >= 0 && start <= INT_MAX - local_rows && halo_rows <= INT_MAX - local_rows && compressor_halo >= 0 &&
                compressor_halo <= halo_rows && ratio > 0 && compact_rows > 0 && compact_rows % ratio == 0,
            "invalid THD compressor geometry");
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

ThdCompressorCompactBwdProblem::ThdCompressorCompactBwdProblem(Tensor grad_compact, Tensor cu_seqlens,
                                                               Tensor grad_hidden, Tensor grad_halo,
                                                               Tensor global_start, Tensor ratio,
                                                               Tensor compressor_halo,
                                                               ThdCompressorCompactBwdAttributes)
    : grad_compact_(std::move(grad_compact)), cu_seqlens_(std::move(cu_seqlens)), grad_hidden_(std::move(grad_hidden)),
      grad_halo_(std::move(grad_halo)), global_start_(std::move(global_start)), ratio_(std::move(ratio)),
      compressor_halo_(std::move(compressor_halo)) {
    const auto global_start_value = hostScalar<std::int64_t>(global_start_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64);
    const auto ratio_value = extent(hostScalar<std::int64_t>(ratio_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));
    const auto compressor_halo_value =
        extent(hostScalar<std::int64_t>(compressor_halo_.getStorageView(), FTRAIN_NUMERIC_TYPE_INT64));

    const auto& grad_compact_view = grad_compact_.getStorageView();
    const auto& cu_seqlens_view   = cu_seqlens_.getStorageView();
    const auto& grad_hidden_view  = grad_hidden_.getStorageView();
    const auto& grad_halo_view    = grad_halo_.getStorageView();

    checkBuffers({&grad_compact_view, &cu_seqlens_view}, {&grad_hidden_view, &grad_halo_view});
    const auto local_rows   = rows(grad_hidden_view, grad_compact_view);
    const auto halo_rows    = rows(grad_halo_view, grad_compact_view);
    const auto compact_rows = rows(grad_compact_view, grad_compact_view);
    checkCompressorGeometry(global_start_value, local_rows, halo_rows, compact_rows, ratio_value,
                            compressor_halo_value);
    (void)bytes(grad_compact_view, 1);
    (void)prefixLength(cu_seqlens_view, FTRAIN_NUMERIC_TYPE_INT32);
}

int64_t ThdCompressorCompactBwdProblem::getRowBytes() const { return bytes(grad_compact_.getStorageView(), 1); }

std::int64_t ThdCompressorCompactBwdProblem::getGlobalStart() const noexcept {
    return readHostScalar<std::int64_t>(global_start_.getStorageView());
}

int ThdCompressorCompactBwdProblem::getRatio() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(ratio_.getStorageView()));
}

int ThdCompressorCompactBwdProblem::getCompressorHalo() const noexcept {
    return static_cast<int>(readHostScalar<std::int64_t>(compressor_halo_.getStorageView()));
}

std::vector<std::uint64_t> ThdCompressorCompactBwdProblem::getProblemKey() const {
    return {static_cast<std::uint64_t>(getNumericType())};
}

}  // namespace ftrain
