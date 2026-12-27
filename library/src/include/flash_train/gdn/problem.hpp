// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_GDN_PROBLEM_HPP_
#define FTRAIN_GDN_PROBLEM_HPP_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/gdn.h"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace gdn {

// The four operations over one Problem, develop's GdnProblem<Kind>: its constructor's checks as the SDK's
// requirements. The ports are the C header's fields in order; an optional state port the call leaves out is a
// Tensor without memory.
enum class Kind : std::uint8_t { kGdnForward, kGdnBackward, kGdn2Forward, kGdn2Backward };

// Each kind's C parameters and the prefix of its messages.
template<Kind K>
struct GdnArgs;
template<>
struct GdnArgs<Kind::kGdnForward> {
    using Type                         = FTrainGDNGdnForwardArgs;
    static constexpr const char* kName = "GDNForward";
};
template<>
struct GdnArgs<Kind::kGdnBackward> {
    using Type                         = FTrainGDNGdnBackwardArgs;
    static constexpr const char* kName = "GDNBackward";
};
template<>
struct GdnArgs<Kind::kGdn2Forward> {
    using Type                         = FTrainGDNGdn2ForwardArgs;
    static constexpr const char* kName = "GDN2Forward";
};
template<>
struct GdnArgs<Kind::kGdn2Backward> {
    using Type                         = FTrainGDNGdn2BackwardArgs;
    static constexpr const char* kName = "GDN2Backward";
};

template<Kind K>
constexpr std::size_t kPorts = K == Kind::kGdnForward    ? 8
                               : K == Kind::kGdnBackward ? 14
                               : K == Kind::kGdn2Forward ? 7
                                                         : 13;

// The state ports of each kind, (B,HV,K,V) in FP32 when present: the forward's h0 and ht, the backward's
// h0, dht and dh0; GDN2 has none.
template<Kind K>
constexpr bool isStatePort(std::size_t index) noexcept {
    if constexpr (K == Kind::kGdnForward) {
        return index == 5 || index == 7;
    } else if constexpr (K == Kind::kGdnBackward) {
        return index == 6 || index == 7 || index == 13;
    } else {
        return false;
    }
}

// One call's parameters as a support checklist: walking the getters is the whole list of properties an
// implementation needs to decide whether it supports the call. q and k are (B,S,H,K), v (B,S,HV,V) with
// HV a multiple of H: each of the H heads of q and k serves HV / H heads of v. The GDN gates are per
// token, g (B,S,HV) the log decay and beta (B,S,HV) the write weight, both FP32; the GDN2 gates are per
// channel, g and b (B,S,HV,K) FP32, with w (B,S,HV,V) FP32. The state ports are (B,HV,K,V) FP32. The
// tensors are args' own: args must outlive the Problem. Throws Exception with FTRAIN_STATUS_INVALID_ARGUMENT
// when args are inconsistent, such as a Tensor whose memory is null, and with FTRAIN_STATUS_OVERFLOW when a
// tensor's byte size does not fit in uint64_t.
template<Kind K>
class GdnProblem final {
  public:
    using Args = typename GdnArgs<K>::Type;

    explicit GdnProblem(const Args& args, const Device& device, const Restrictions& restrictions)
        : device_(device), restrictions_(restrictions) {
        constexpr const char* kName = GdnArgs<K>::kName;
        // The ports in the header's order; the optional ones come by their pointers.
        const FTrainTensor* sources[kPorts<K>] = {};
        if constexpr (K == Kind::kGdnForward) {
            sources[0] = &args.q;
            sources[1] = &args.k;
            sources[2] = &args.v;
            sources[3] = &args.g;
            sources[4] = &args.beta;
            sources[5] = args.h0;
            sources[6] = &args.out;
            sources[7] = args.ht;
        } else if constexpr (K == Kind::kGdnBackward) {
            sources[0]  = &args.q;
            sources[1]  = &args.k;
            sources[2]  = &args.v;
            sources[3]  = &args.g;
            sources[4]  = &args.beta;
            sources[5]  = &args.grad_output;
            sources[6]  = args.h0;
            sources[7]  = args.dht;
            sources[8]  = &args.dq;
            sources[9]  = &args.dk;
            sources[10] = &args.dv;
            sources[11] = &args.dg;
            sources[12] = &args.dbeta;
            sources[13] = args.dh0;
        } else if constexpr (K == Kind::kGdn2Forward) {
            sources[0] = &args.q;
            sources[1] = &args.k;
            sources[2] = &args.v;
            sources[3] = &args.g;
            sources[4] = &args.b;
            sources[5] = &args.w;
            sources[6] = &args.out;
        } else {
            sources[0]  = &args.q;
            sources[1]  = &args.k;
            sources[2]  = &args.v;
            sources[3]  = &args.g;
            sources[4]  = &args.b;
            sources[5]  = &args.w;
            sources[6]  = &args.grad_output;
            sources[7]  = &args.dq;
            sources[8]  = &args.dk;
            sources[9]  = &args.dv;
            sources[10] = &args.dg;
            sources[11] = &args.db;
            sources[12] = &args.dw;
        }
        for (std::size_t index = 0; index < kPorts<K>; ++index) {
            if (sources[index] != nullptr) { ports_[index] = *sources[index]; }
        }
        scale_ = args.scale;

        // Every port the call names: memory, a data type and a byte size that fits. A state port the call
        // leaves out is absent; one it names is (B,HV,K,V) in FP32.
        for (std::size_t index = 0; index < kPorts<K>; ++index) {
            if (isStatePort<K>(index) && sources[index] == nullptr) { continue; }
            const FTrainTensor& tensor = ports_[index];
            FTRAIN_REQUIRE(tensor.memory != nullptr,
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: %s memory is null",
                           kName,
                           portName(index));
            FTRAIN_REQUIRE(tensor.data_type != FTRAIN_DATA_TYPE_INVALID && tensor.data_type < FTRAIN_DATA_TYPE_COUNT,
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: %s has an invalid data type %u",
                           kName,
                           portName(index),
                           static_cast<unsigned>(tensor.data_type));
            requireBytesFit(tensor, portName(index));
        }

        // The shape off q and v; every other port against it.
        const FTrainTensor& q = ports_[0];
        const FTrainTensor& v = ports_[2];
        FTRAIN_REQUIRE(q.num_dims == 4, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: q must have rank four, got %s", kName, q);
        FTRAIN_REQUIRE(v.num_dims == 4, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: v must have rank four, got %s", kName, v);
        for (std::uint32_t index = 0; index < 4; ++index) {
            FTRAIN_REQUIRE(q.dims[index] > 0,
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: q dimensions must be positive, got %s",
                           kName,
                           q);
            FTRAIN_REQUIRE(v.dims[index] > 0,
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: v dimensions must be positive, got %s",
                           kName,
                           v);
        }
        const std::uint32_t batch = q.dims[0], sequence = q.dims[1], heads = q.dims[2], key = q.dims[3];
        const std::uint32_t value_heads = v.dims[2], value = v.dims[3];
        FTRAIN_REQUIRE(v.dims[0] == batch && v.dims[1] == sequence && value_heads % heads == 0,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: GDN batch, sequence or head dimensions disagree: q is %s and v is %s",
                       kName,
                       q,
                       v);
        const std::uint32_t qdims[4] = {batch, sequence, heads, key};
        const std::uint32_t vdims[4] = {batch, sequence, value_heads, value};
        const std::uint32_t state[4] = {batch, value_heads, key, value};
        // The gates are per token for GDN, (B,S,HV), and per channel for GDN2, (B,S,HV,K).
        const std::uint32_t gates[4]  = {batch, sequence, value_heads, key};
        const std::uint32_t gate_rank = (K == Kind::kGdn2Forward || K == Kind::kGdn2Backward) ? 4U : 3U;
        const auto port               = [&](std::size_t index) -> const FTrainTensor& { return ports_[index]; };
        if constexpr (K == Kind::kGdnForward) {
            requireShape(port(1), qdims, 4);
            requireShape(port(2), vdims, 4);
            requireShape(port(3), gates, gate_rank);
            requireShape(port(4), gates, gate_rank);
            requireState(port(5), state);
            requireShape(port(6), vdims, 4);
            requireState(port(7), state);
            requireOutputType(port(6), port(0));
        } else if constexpr (K == Kind::kGdnBackward) {
            requireShape(port(1), qdims, 4);
            requireShape(port(2), vdims, 4);
            requireShape(port(3), gates, gate_rank);
            requireShape(port(4), gates, gate_rank);
            requireShape(port(5), vdims, 4);
            requireState(port(6), state);
            requireState(port(7), state);
            requireShape(port(8), qdims, 4);
            requireShape(port(9), qdims, 4);
            requireShape(port(10), vdims, 4);
            requireShape(port(11), gates, gate_rank);
            requireShape(port(12), gates, gate_rank);
            requireState(port(13), state);
        } else if constexpr (K == Kind::kGdn2Forward) {
            requireShape(port(1), qdims, 4);
            requireShape(port(2), vdims, 4);
            requireShape(port(3), gates, gate_rank);
            requireShape(port(4), gates, gate_rank);
            requireShape(port(5), vdims, 4);
            requireShape(port(6), vdims, 4);
            requireOutputType(port(6), port(0));
        } else {
            requireShape(port(1), qdims, 4);
            requireShape(port(2), vdims, 4);
            requireShape(port(3), gates, gate_rank);
            requireShape(port(4), gates, gate_rank);
            requireShape(port(5), vdims, 4);
            requireShape(port(6), vdims, 4);
            requireShape(port(7), qdims, 4);
            requireShape(port(8), qdims, 4);
            requireShape(port(9), vdims, 4);
            requireShape(port(10), gates, gate_rank);
            requireShape(port(11), gates, gate_rank);
            requireShape(port(12), vdims, 4);
        }
        FTRAIN_REQUIRE(std::isfinite(scale_) && scale_ > 0.0F,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: scale must be finite and positive, got %g",
                       kName,
                       static_cast<double>(scale_));
    }

    // The shape.
    std::uint32_t getB() const noexcept { return ports_[0].dims[0]; }
    std::uint32_t getS() const noexcept { return ports_[0].dims[1]; }
    std::uint32_t getH() const noexcept { return ports_[0].dims[2]; }
    std::uint32_t getK() const noexcept { return ports_[0].dims[3]; }
    std::uint32_t getHV() const noexcept { return ports_[2].dims[2]; }
    std::uint32_t getV() const noexcept { return ports_[2].dims[3]; }
    float getScale() const noexcept { return scale_; }
    // Whether the heads of q and k serve several heads of v each.
    bool isGqa() const noexcept { return getHV() != getH(); }
    // The public chunk length of both families.
    static constexpr std::uint32_t getChunkSize() noexcept { return 64; }

    // The port at index in the header's order; an absent optional state is a Tensor without memory, whose
    // data type is INVALID.
    const FTrainTensor& getPort(std::size_t index) const noexcept { return ports_[index]; }
    void* getMemory(std::size_t index) const noexcept { return ports_[index].memory; }
    FTrainDataType getDataType(std::size_t index) const noexcept { return ports_[index].data_type; }
    // Whether the state port at index is present.
    bool hasState(std::size_t index) const noexcept { return ports_[index].memory != nullptr; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

    // Whether a kernel can index every operand with signed 32-bit integers: each dimension and each
    // operand's element count fit an int32_t.
    bool hasInt32Indexing() const noexcept {
        constexpr std::uint32_t limit = static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max());
        for (std::size_t index = 0; index < kPorts<K>; ++index) {
            const FTrainTensor& tensor = ports_[index];
            std::uint64_t count        = 1;
            for (std::uint32_t dim = 0; dim < tensor.num_dims; ++dim) {
                if (tensor.dims[dim] > limit) { return false; }
                count *= tensor.dims[dim];
            }
            if (count > limit) { return false; }
        }
        return true;
    }

  private:
    std::array<FTrainTensor, kPorts<K>> ports_{};
    float scale_ = 0.0F;
    Device device_;
    Restrictions restrictions_;

    static constexpr const char* portName(std::size_t index) noexcept {
        if constexpr (K == Kind::kGdnForward) {
            constexpr const char* names[] = {"q", "k", "v", "g", "beta", "h0", "out", "ht"};
            return names[index];
        } else if constexpr (K == Kind::kGdnBackward) {
            constexpr const char* names[] = {
                "q", "k", "v", "g", "beta", "grad_output", "h0", "dht", "dq", "dk", "dv", "dg", "dbeta", "dh0"};
            return names[index];
        } else if constexpr (K == Kind::kGdn2Forward) {
            constexpr const char* names[] = {"q", "k", "v", "g", "b", "w", "out"};
            return names[index];
        } else {
            constexpr const char* names[] = {
                "q", "k", "v", "g", "b", "w", "grad_output", "dq", "dk", "dv", "dg", "db", "dw"};
            return names[index];
        }
    }

    // FTRAIN_STATUS_OVERFLOW when name's elements take more bytes than a uint64_t counts.
    static void requireBytesFit(const FTrainTensor& tensor, const char* name) {
        constexpr const char* kName = GdnArgs<K>::kName;
        std::uint64_t bytes         = elementBytes(tensor.data_type);
        for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
            const std::uint32_t dim = tensor.dims[index];
            if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
                FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kName, name);
            }
            bytes *= dim;
        }
    }

    // The port is of the rank and the dimensions named.
    static void requireShape(const FTrainTensor& tensor, const std::uint32_t* dims, std::uint32_t rank) {
        constexpr const char* kName = GdnArgs<K>::kName;
        FTRAIN_REQUIRE(tensor.num_dims == rank && sameDims(tensor, dims, rank),
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: port shape is inconsistent: a port is %s where the shape off q and v asks for rank %u",
                       kName,
                       tensor,
                       static_cast<unsigned>(rank));
    }

    // A present state port is (B,HV,K,V) in FP32; an absent one is left alone.
    static void requireState(const FTrainTensor& tensor, const std::uint32_t* dims) {
        constexpr const char* kName = GdnArgs<K>::kName;
        if (tensor.memory == nullptr) { return; }
        FTRAIN_REQUIRE(
            tensor.num_dims == 4 && sameDims(tensor, dims, 4),
            FTRAIN_STATUS_INVALID_ARGUMENT,
            "%s: port shape is inconsistent: the state port is %s where the shape off q and v asks for " "rank 4",
            kName,
            tensor);
        FTRAIN_REQUIRE(tensor.data_type == FTRAIN_DATA_TYPE_FP32,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: present state must be FP32, got %s",
                       kName,
                       tensor);
    }

    static void requireOutputType(const FTrainTensor& output, const FTrainTensor& q) {
        constexpr const char* kName = GdnArgs<K>::kName;
        FTRAIN_REQUIRE(output.data_type == q.data_type,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: output dtype must match q: out is %s and q is %s",
                       kName,
                       output,
                       q);
    }

    static bool sameDims(const FTrainTensor& tensor, const std::uint32_t* dims, std::uint32_t rank) noexcept {
        for (std::uint32_t index = 0; index < rank; ++index) {
            if (tensor.dims[index] != dims[index]) { return false; }
        }
        return true;
    }
};

using GdnForwardProblem   = GdnProblem<Kind::kGdnForward>;
using GdnBackwardProblem  = GdnProblem<Kind::kGdnBackward>;
using Gdn2ForwardProblem  = GdnProblem<Kind::kGdn2Forward>;
using Gdn2BackwardProblem = GdnProblem<Kind::kGdn2Backward>;

}  // namespace gdn
}  // namespace ftrain

#endif
