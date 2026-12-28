// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TESTS_DEVICE_HPP_
#define FLASH_TRAIN_TESTS_DEVICE_HPP_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <flash_train/common.h>

#include "numerics.hpp"

namespace ftrain_test {

// A device allocation. A failed one is a test failure and leaves get() null; the tests go on through it.
class DeviceBuffer final {
  public:
    explicit DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
        const hipError_t rc = hipMalloc(&memory_, std::max<std::size_t>(bytes, 1));
        if (rc != hipSuccess) {
            ADD_FAILURE() << "hipMalloc of " << bytes << " bytes failed: " << hipGetErrorString(rc);
            memory_ = nullptr;
            return;
        }
        if (bytes) { EXPECT_EQ(hipMemset(memory_, 0, bytes), hipSuccess); }
    }
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() {
        if (memory_ != nullptr) { EXPECT_EQ(hipFree(memory_), hipSuccess); }
    }

    void* get() const { return memory_; }
    std::size_t bytes() const { return bytes_; }

    void upload(const Bytes& host) const {
        ASSERT_EQ(host.size(), bytes_);
        if (memory_ != nullptr) {
            ASSERT_EQ(hipMemcpy(memory_, host.data(), bytes_, hipMemcpyHostToDevice), hipSuccess);
        }
    }
    Bytes download() const {
        Bytes host(bytes_);
        if (memory_ != nullptr) {
            EXPECT_EQ(hipMemcpy(host.data(), memory_, bytes_, hipMemcpyDeviceToHost), hipSuccess);
        }
        return host;
    }

  private:
    void* memory_ = nullptr;
    std::size_t bytes_;
};

// A workspace as a Plan asks for it, every byte 0xA5, with a guard past its end: a Primitive keeping to the
// bytes it asked for leaves the guard intact, and broken() tells whether it did.
class Workspace final {
  public:
    static constexpr std::size_t npos = static_cast<std::size_t>(-1);

    explicit Workspace(std::uint64_t bytes) : bytes_(bytes), buffer_(bytes ? bytes + kGuard : 0) {
        if (bytes) {
            EXPECT_EQ(hipMemset(static_cast<std::uint8_t*>(buffer_.get()) + bytes, 0x5A, kGuard), hipSuccess);
        }
    }
    // Blanks the bytes the Plan asked for: a Primitive reads nothing a former one left.
    void blank() const {
        if (bytes_) { ASSERT_EQ(hipMemset(buffer_.get(), 0xA5, bytes_), hipSuccess); }
    }
    void* get() const { return bytes_ ? buffer_.get() : nullptr; }
    std::uint64_t bytes() const { return bytes_; }
    // The first byte of the guard that changed, npos when it is intact.
    std::size_t broken() const {
        if (!bytes_) { return npos; }
        Bytes guard = buffer_.download();
        for (std::size_t i = 0; i < kGuard; ++i) {
            if (guard[bytes_ + i] != 0x5A) { return i; }
        }
        return npos;
    }

  private:
    static constexpr std::size_t kGuard = 4096;
    std::uint64_t bytes_;
    DeviceBuffer buffer_;
};

// One Tensor of a call on the device, in its dtype: the memory, the shape, and the host bytes an upload sends.
// The copies are blocking on the default stream, which every Plan execution here runs on.
class DeviceTensor final {
  public:
    DeviceTensor(std::vector<std::uint32_t> dims, FTrainDataType type)
        : dims_(std::move(dims)), type_(type), buffer_(count(dims_) * elementSize(type_)) {}

    FTrainTensor view() const {
        FTrainTensor tensor{};
        tensor.memory = const_cast<void*>(buffer_.get());
        std::copy(dims_.begin(), dims_.end(), tensor.dims);
        tensor.data_type = type_;
        tensor.num_dims  = static_cast<std::uint8_t>(dims_.size());
        return tensor;
    }
    void* get() const { return buffer_.get(); }
    const std::vector<std::uint32_t>& dims() const { return dims_; }
    FTrainDataType type() const { return type_; }
    std::size_t count() const { return count(dims_); }

    // The host bytes: the input an upload sends, or the reference an output is judged against.
    Bytes& host() { return host_; }
    const Bytes& host() const { return host_; }
    void setHost(Bytes bytes) {
        EXPECT_EQ(bytes.size(), buffer_.bytes());
        host_ = std::move(bytes);
    }
    // Floats as the storage holds them.
    void setHost(const std::vector<float>& values) { setHost(encode(values, type_)); }
    // Integers of any width the dtype holds.
    template<typename T>
    void setHost(const std::vector<T>& values) {
        static_assert(std::is_integral<T>::value, "an integer tensor's values");
        Bytes bytes(values.size() * sizeof(T));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        setHost(std::move(bytes));
    }

    void upload() const { buffer_.upload(host_); }
    // The blank every output starts a run from: the sentinel of its dtype.
    void blank() const { buffer_.upload(sentinelBytes(count(), type_)); }
    Bytes download() const { return buffer_.download(); }

  private:
    static std::size_t count(const std::vector<std::uint32_t>& dims) {
        std::size_t elements = 1;
        for (const std::uint32_t dim : dims) { elements *= dim; }
        return elements;
    }

    std::vector<std::uint32_t> dims_;
    FTrainDataType type_;
    DeviceBuffer buffer_;
    Bytes host_;
};

}  // namespace ftrain_test

#endif  // FLASH_TRAIN_TESTS_DEVICE_HPP_
