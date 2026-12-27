// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_KDA_PROBLEM_HPP_
#define FTRAIN_KDA_PROBLEM_HPP_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "flash_train/common.hpp"
#include "flash_train/device.hpp"
#include "flash_train/error.hpp"
#include "flash_train/plan/kda.h"
#include "flash_train/restrict.hpp"

namespace ftrain {
namespace kda {

// Kimi Delta Attention parameters shared by the forward and backward: develop's KdaAttributes, the C header's
// attributes behind their getters.
class KdaAttributes final {
  public:
    explicit KdaAttributes(const FTrainKDAAttributes& attributes) noexcept : attributes_(attributes) {}

    float getScale() const noexcept { return attributes_.scale; }
    float getLowerBound() const noexcept { return attributes_.lower_bound; }
    bool isGateInKernel() const noexcept { return attributes_.gate_in_kernel != 0; }
    bool isL2NormQk() const noexcept { return attributes_.l2norm_qk != 0; }
    int getCpPhase() const noexcept { return attributes_.cp_phase; }

  private:
    FTrainKDAAttributes attributes_;
};

// The KDA problem dimensions: T packed tokens, H heads, K = key head dim, V = value head dim, N sequences
// (1 without cu_seqlens).
struct KdaShape {
    std::int64_t tokens    = 0;
    std::int64_t heads     = 0;
    std::int64_t key_dim   = 0;
    std::int64_t value_dim = 0;
    std::int64_t seqs      = 1;
};

// Chunks of the packed layout: T / 64 for one sequence of T % 64 == 0 rows, else ceil(T / 64) + N. Every
// sequence starts on a chunk of its own; a sequence's chunks follow one another from its own first.
inline std::int64_t kdaChunks(const KdaShape& s, bool has_cu) noexcept {
    return (!has_cu && s.tokens % 64 == 0) ? s.tokens / 64 : (s.tokens + 63) / 64 + (has_cu ? s.seqs : 1);
}

// Elements of the optional state port: H * chunks * 32768.
inline std::int64_t kdaStateElements(const KdaShape& s, bool has_cu) noexcept {
    return s.heads * kdaChunks(s, has_cu) * 32768;
}

// Elements of the optional saved-h port: H * chunks * 16384.
inline std::int64_t kdaSavedHElements(const KdaShape& s, bool has_cu) noexcept {
    return s.heads * kdaChunks(s, has_cu) * 16384;
}

namespace detail {

// The port is of the rank and the dimensions named.
inline bool shaped(const FTrainTensor& tensor, const std::int64_t* dims, std::uint32_t rank) noexcept {
    if (tensor.num_dims != rank) { return false; }
    for (std::uint32_t index = 0; index < rank; ++index) {
        if (static_cast<std::int64_t>(tensor.dims[index]) != dims[index]) { return false; }
    }
    return true;
}

// The port's element count; the constructor has checked that it fits a uint64_t.
inline std::uint64_t elements(const FTrainTensor& tensor) noexcept {
    std::uint64_t count = 1;
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        count *= tensor.dims[index];
    }
    return count;
}

// A port the call names has memory, a data type and a byte size that fits a uint64_t. An absent optional
// port is a Tensor without memory and is left alone.
inline void requirePresent(const char* kName, const FTrainTensor& tensor, const char* name) {
    if (tensor.memory == nullptr) {
        FTRAIN_THROW(FTRAIN_STATUS_INVALID_ARGUMENT, "%s: %s memory is null", kName, name);
    }
    FTRAIN_REQUIRE(tensor.data_type != FTRAIN_DATA_TYPE_INVALID && tensor.data_type < FTRAIN_DATA_TYPE_COUNT,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: %s has an invalid data type %u",
                   kName,
                   name,
                   static_cast<unsigned>(tensor.data_type));
    std::uint64_t bytes = elementBytes(tensor.data_type);
    for (std::uint32_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        const std::uint32_t dim = tensor.dims[index];
        if (dim != 0 && bytes > std::numeric_limits<std::uint64_t>::max() / dim) {
            FTRAIN_THROW(FTRAIN_STATUS_OVERFLOW, "%s: %s's byte size does not fit in uint64_t", kName, name);
        }
        bytes *= dim;
    }
}

// A present port is of the rank and the dimensions named; an absent one is left alone.
inline void requireShape(const char* kName, const FTrainTensor& tensor, const std::int64_t* dims, std::uint32_t rank,
                         const char* name) {
    FTRAIN_REQUIRE(tensor.memory == nullptr || shaped(tensor, dims, rank),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: port %s has the wrong shape: %s, where rank %u is asked for",
                   kName,
                   name,
                   tensor,
                   static_cast<unsigned>(rank));
}

// A present port holds exactly count elements, whatever its rank.
inline void requireElements(const char* kName, const FTrainTensor& tensor, std::int64_t count, const char* name) {
    FTRAIN_REQUIRE(tensor.memory == nullptr || elements(tensor) == static_cast<std::uint64_t>(count),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: port %s must hold %lld elements, got %s",
                   kName,
                   name,
                   static_cast<long long>(count),
                   tensor);
}

// A present state port is in FP32, as the C header documents the states; an absent one is left alone.
inline void requireFp32(const char* kName, const FTrainTensor& tensor, const char* name) {
    FTRAIN_REQUIRE(tensor.memory == nullptr || tensor.data_type == FTRAIN_DATA_TYPE_FP32,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: port %s must be FP32, got %s",
                   kName,
                   name,
                   tensor);
}

// A present output port is in the dtype of the port it mirrors; an absent one is left alone.
inline void requireSameType(const char* kName, const FTrainTensor& output, const FTrainTensor& model, const char* name,
                            const char* model_name) {
    FTRAIN_REQUIRE(output.memory == nullptr || output.data_type == model.data_type,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: port %s must be in the dtype of %s: %s where it is %s",
                   kName,
                   name,
                   model_name,
                   output,
                   model);
}

// The optional recurrent-state ports: h absent or exactly kdaSavedHElements elements, state absent or
// exactly kdaStateElements elements; at most one of them is given. Both hold a [128, 128] state per chunk
// and head, so they ask for K = V = 128.
inline void requireStates(const char* kName, const FTrainTensor* h, const FTrainTensor* state, const KdaShape& shape,
                          bool has_cu) {
    const bool has_h = h != nullptr && h->memory != nullptr, has_state = state != nullptr && state->memory != nullptr;
    if (has_h) { requireElements(kName, *h, kdaSavedHElements(shape, has_cu), "h"); }
    if (has_state) { requireElements(kName, *state, kdaStateElements(shape, has_cu), "state"); }
    FTRAIN_REQUIRE(!(has_h && has_state), FTRAIN_STATUS_INVALID_ARGUMENT, "%s: h and state are exclusive", kName);
    FTRAIN_REQUIRE((!has_h && !has_state) || (shape.key_dim == 128 && shape.value_dim == 128),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: h and state hold [128, 128] states and ask for K = V = 128, got K %lld and V %lld",
                   kName,
                   static_cast<long long>(shape.key_dim),
                   static_cast<long long>(shape.value_dim));
}

// The optional saved qn / kn: both or neither, only with l2norm_qk, shaped like the queries.
inline void requireQkn(const char* kName, const FTrainTensor& qn, const FTrainTensor& kn, const std::int64_t* qd,
                       const KdaAttributes& attributes) {
    const bool has_qn = qn.memory != nullptr;
    FTRAIN_REQUIRE(has_qn == (kn.memory != nullptr),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: qn and kn are given together or not at all",
                   kName);
    if (!has_qn) { return; }
    FTRAIN_REQUIRE(attributes.isL2NormQk(), FTRAIN_STATUS_INVALID_ARGUMENT, "%s: qn and kn require l2norm_qk", kName);
    requireShape(kName, qn, qd, 3, "qn");
    requireShape(kName, kn, qd, 3, "kn");
}

// The attributes of either call: develop's API checks, and the phases the operations define.
inline void requireAttributes(const char* kName, const KdaAttributes& attributes, bool backward) {
    const float scale = attributes.getScale();
    FTRAIN_REQUIRE(scale > 0.0F && scale == scale && scale <= 3.0e38F,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: scale must be finite and positive, got %g",
                   kName,
                   static_cast<double>(scale));
    FTRAIN_REQUIRE(!attributes.isGateInKernel() || attributes.getLowerBound() < 0.0F,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: lower_bound must be negative with gate_in_kernel, got %g",
                   kName,
                   static_cast<double>(attributes.getLowerBound()));
    // The forward's phases are 0 to 4 and 6; the backward's 0, 1, 3 and 4. The transition matrix of phases
    // 2 and 6 is K x K in a final_state of [N, H, K, V], and the backward's phases 2 and 6 do not exist.
    const int phase = attributes.getCpPhase();
    FTRAIN_REQUIRE(phase == 0 || phase == 1 || phase == 3 || phase == 4 || (!backward && (phase == 2 || phase == 6)),
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: cp_phase %d is not one of %s",
                   kName,
                   phase,
                   backward ? "0, 1, 3 and 4" : "0 to 4 and 6");
}

// The checks the forward and backward share: the THD q / k / v / g / beta block, the gate parameters,
// cu_seqlens and the saved tensors. q / k name the ports that carry the [T, H, K] queries and keys, which
// the backward takes from qn / kn when it has no q / k. Returns the shape.
inline KdaShape validateCommon(const char* kName, const FTrainTensor* ports, std::size_t q, std::size_t k,
                               std::size_t v, std::size_t g, std::size_t beta, std::size_t a_log, std::size_t dt_bias,
                               std::size_t cu, std::size_t q_rstd, std::size_t k_rstd, std::size_t aqk, std::size_t akk,
                               const KdaAttributes& attributes) {
    FTRAIN_REQUIRE(ports[q].num_dims == 3,
                   FTRAIN_STATUS_INVALID_ARGUMENT,
                   "%s: q must be rank three [T, H, K], got %s",
                   kName,
                   ports[q]);
    FTRAIN_REQUIRE(
        ports[v].num_dims == 3 && ports[v].dims[0] == ports[q].dims[0] && ports[v].dims[1] == ports[q].dims[1],
        FTRAIN_STATUS_INVALID_ARGUMENT,
        "%s: v must be [T, H, V] with q's T and H: q is %s and v is %s",
        kName,
        ports[q],
        ports[v]);
    KdaShape shape{};
    shape.tokens              = ports[q].dims[0];
    shape.heads               = ports[q].dims[1];
    shape.key_dim             = ports[q].dims[2];
    shape.value_dim           = ports[v].dims[2];
    const std::int64_t qd[3]  = {shape.tokens, shape.heads, shape.key_dim};
    const std::int64_t th[2]  = {shape.tokens, shape.heads};
    const std::int64_t a64[3] = {shape.tokens, shape.heads, 64};
    requireShape(kName, ports[k], qd, 3, "k");
    requireShape(kName, ports[g], qd, 3, "g");
    requireShape(kName, ports[beta], th, 2, "beta");
    requireShape(kName, ports[aqk], a64, 3, "aqk");
    requireShape(kName, ports[akk], a64, 3, "akk");
    if (attributes.isGateInKernel()) {
        FTRAIN_REQUIRE(ports[a_log].memory != nullptr && ports[dt_bias].memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: gate_in_kernel requires a_log and dt_bias",
                       kName);
        const std::int64_t h[1] = {shape.heads};
        requireShape(kName, ports[a_log], h, 1, "a_log");
        requireElements(kName, ports[dt_bias], shape.heads * shape.key_dim, "dt_bias");
    }
    const bool has_cu = ports[cu].memory != nullptr;
    if (has_cu) {
        FTRAIN_REQUIRE(ports[cu].num_dims == 1 && ports[cu].dims[0] >= 2,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: cu_seqlens must be rank one [N + 1] with N >= 1, got %s",
                       kName,
                       ports[cu]);
        shape.seqs = ports[cu].dims[0] - 1;
    }
    if (attributes.isL2NormQk()) {
        FTRAIN_REQUIRE(ports[q_rstd].memory != nullptr && ports[k_rstd].memory != nullptr,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: l2norm_qk requires q_rstd and k_rstd",
                       kName);
        requireShape(kName, ports[q_rstd], th, 2, "q_rstd");
        requireShape(kName, ports[k_rstd], th, 2, "k_rstd");
    }
    return shape;
}

}  // namespace detail

// One KDA forward call's ports in packed THD layout, structurally validated by the constructor: develop's
// KdaForwardProblem. q, k, g, qn and kn are [T, H, K], v and o [T, H, V], beta [T, H], a_log [H],
// dt_bias H * K elements, cu_seqlens [N + 1], q_rstd and k_rstd [T, H], aqk and akk [T, H, 64], h
// kdaSavedHElements and state kdaStateElements elements, and initial_state and final_state [N, H, K, V]
// (final_state [2N, H, K, V] with cp_phase 6). Optional ports carry null memory when unused: a_log and
// dt_bias without gate_in_kernel, cu_seqlens for one sequence, q_rstd and k_rstd without l2norm_qk, and
// qn, kn, h, state, initial_state and final_state when the call neither saves nor takes them. The states are
// in FP32 and o in q's dtype; the other dtypes are the Primitives' isApplicable concern. The tensors are args' own: args must outlive the Problem. Throws
// Exception with FTRAIN_STATUS_INVALID_ARGUMENT on a structural violation and with FTRAIN_STATUS_OVERFLOW
// when a tensor's byte size does not fit in uint64_t.
class KdaForwardProblem final {
  public:
    // The prefix of the constructor's messages, the C header's operator name.
    static constexpr const char* kOpName = "KDAForward";
    enum Port : std::size_t {
        kQ,
        kK,
        kV,
        kG,
        kBeta,
        kALog,
        kDtBias,
        kCuSeqlens,
        kO,
        kQRstd,
        kKRstd,
        kAqk,
        kAkk,
        kQn,
        kKn,
        kH,
        kState,
        kInitialState,
        kFinalState,
        kCount
    };

    KdaForwardProblem(const FTrainKDAKdaForwardArgs& args, const Device& device, const Restrictions& restrictions)
        : attributes_(args.attributes), device_(device), restrictions_(restrictions) {
        const FTrainTensor* sources[kCount] = {&args.q,
                                               &args.k,
                                               &args.v,
                                               &args.g,
                                               &args.beta,
                                               args.a_log,
                                               args.dt_bias,
                                               args.cu_seqlens,
                                               &args.o,
                                               args.q_rstd,
                                               args.k_rstd,
                                               &args.aqk,
                                               &args.akk,
                                               args.qn,
                                               args.kn,
                                               args.h,
                                               args.state,
                                               args.initial_state,
                                               args.final_state};
        for (std::size_t index = 0; index < kCount; ++index) {
            if (sources[index] != nullptr) { ports_[index] = *sources[index]; }
        }
        for (std::size_t index = 0; index < kCount; ++index) {
            if (sources[index] != nullptr) { detail::requirePresent(kOpName, ports_[index], portName(index)); }
        }
        detail::requireAttributes(kOpName, attributes_, false);
        shape_                   = detail::validateCommon(kOpName,
                                        ports_.data(),
                                        kQ,
                                        kK,
                                        kV,
                                        kG,
                                        kBeta,
                                        kALog,
                                        kDtBias,
                                        kCuSeqlens,
                                        kQRstd,
                                        kKRstd,
                                        kAqk,
                                        kAkk,
                                        attributes_);
        const std::int64_t vd[3] = {shape_.tokens, shape_.heads, shape_.value_dim};
        detail::requireShape(kOpName, ports_[kO], vd, 3, "o");
        detail::requireSameType(kOpName, ports_[kO], ports_[kQ], "o", "q");
        const std::int64_t qd[3] = {shape_.tokens, shape_.heads, shape_.key_dim};
        detail::requireQkn(kOpName, ports_[kQn], ports_[kKn], qd, attributes_);
        const bool has_cu = hasMemory(kCuSeqlens);
        detail::requireStates(kOpName, &ports_[kH], &ports_[kState], shape_, has_cu);
        const std::int64_t recurrent[4] = {shape_.seqs, shape_.heads, shape_.key_dim, shape_.value_dim};
        detail::requireShape(kOpName, ports_[kInitialState], recurrent, 4, "initial_state");
        detail::requireFp32(kOpName, ports_[kInitialState], "initial_state");
        // The transition matrix of phase 6 is K x K in the second half of final_state.
        FTRAIN_REQUIRE(attributes_.getCpPhase() != 6 || shape_.key_dim == shape_.value_dim,
                       FTRAIN_STATUS_INVALID_ARGUMENT,
                       "%s: cp_phase 6 carries a K x K transition matrix and asks for K == V, got K %lld and V %lld",
                       kOpName,
                       static_cast<long long>(shape_.key_dim),
                       static_cast<long long>(shape_.value_dim));
        // CP phase 6 returns [S_loc; M] as two states per sequence.
        const std::int64_t finals[4] = {
            shape_.seqs * (attributes_.getCpPhase() == 6 ? 2 : 1), shape_.heads, shape_.key_dim, shape_.value_dim};
        detail::requireShape(kOpName, ports_[kFinalState], finals, 4, "final_state");
        detail::requireFp32(kOpName, ports_[kFinalState], "final_state");
    }

    const KdaShape& getShape() const noexcept { return shape_; }
    const KdaAttributes& getAttributes() const noexcept { return attributes_; }
    std::size_t size() const noexcept { return kCount; }

    // The port at index in the header's order; an absent optional port is a Tensor without memory, whose
    // data type is INVALID.
    const FTrainTensor& getPort(std::size_t index) const noexcept { return ports_[index]; }
    void* getMemory(std::size_t index) const noexcept { return ports_[index].memory; }
    FTrainDataType getDataType(std::size_t index) const noexcept { return ports_[index].data_type; }
    bool hasMemory(std::size_t index) const noexcept { return ports_[index].memory != nullptr; }

    // The device the call runs on and what the support rules read of it.
    const Device& getDevice() const noexcept { return device_; }

    // The process's Restrictions, which the selection and the implementations read.
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

  private:
    std::array<FTrainTensor, kCount> ports_{};
    KdaShape shape_{};
    KdaAttributes attributes_;
    Device device_;
    Restrictions restrictions_;

    static const char* portName(std::size_t index) noexcept {
        constexpr const char* names[] = {"q",
                                         "k",
                                         "v",
                                         "g",
                                         "beta",
                                         "a_log",
                                         "dt_bias",
                                         "cu_seqlens",
                                         "o",
                                         "q_rstd",
                                         "k_rstd",
                                         "aqk",
                                         "akk",
                                         "qn",
                                         "kn",
                                         "h",
                                         "state",
                                         "initial_state",
                                         "final_state"};
        return names[index];
    }
};

// One KDA backward call's ports, develop's KdaBackwardProblem: the forward's inputs and saved tensors and
// the gradients, d_o, dq, dk and dv in the dtype of q (of qn when the forward saved it), dg in g's, the
// states in FP32. q and k may be left out when the forward saved qn and kn. dq, dk and dg also serve as
// scratch and must not alias any input, which no constructor can see.
class KdaBackwardProblem final {
  public:
    static constexpr const char* kOpName = "KDABackward";
    enum Port : std::size_t {
        kDO,
        kQ,
        kK,
        kV,
        kG,
        kBeta,
        kALog,
        kDtBias,
        kCuSeqlens,
        kQRstd,
        kKRstd,
        kAqk,
        kAkk,
        kQn,
        kKn,
        kDq,
        kDk,
        kDv,
        kDg,
        kDBeta,
        kDALog,
        kDDtBias,
        kH,
        kState,
        kInitialState,
        kDht,
        kDh0,
        kCount
    };

    KdaBackwardProblem(const FTrainKDAKdaBackwardArgs& args, const Device& device, const Restrictions& restrictions)
        : attributes_(args.attributes), device_(device), restrictions_(restrictions) {
        const FTrainTensor* sources[kCount] = {
            &args.grad_output,  args.q,       args.k,          &args.v,       &args.g,     &args.beta,
            args.a_log,         args.dt_bias, args.cu_seqlens, args.q_rstd,   args.k_rstd, &args.aqk,
            &args.akk,          args.qn,      args.kn,         &args.dq,      &args.dk,    &args.dv,
            &args.dg,           &args.dbeta,  args.da_log,     args.ddt_bias, args.h,      args.state,
            args.initial_state, args.dht,     args.dh0};
        for (std::size_t index = 0; index < kCount; ++index) {
            if (sources[index] != nullptr) { ports_[index] = *sources[index]; }
        }
        for (std::size_t index = 0; index < kCount; ++index) {
            if (sources[index] != nullptr) { detail::requirePresent(kOpName, ports_[index], portName(index)); }
        }
        detail::requireAttributes(kOpName, attributes_, true);
        // q / k may be left out when the forward saved qn / kn: the queries and keys are then qn / kn.
        const bool has_q = hasMemory(kQ), has_k = hasMemory(kK);
        FTRAIN_REQUIRE(
            has_q == has_k, FTRAIN_STATUS_INVALID_ARGUMENT, "%s: q and k are given together or not at all", kOpName);
        FTRAIN_REQUIRE(
            has_q || hasMemory(kQn), FTRAIN_STATUS_INVALID_ARGUMENT, "%s: needs q and k, or qn and kn", kOpName);
        const bool has_qk   = has_q;
        const std::size_t q = has_qk ? kQ : kQn, k = has_qk ? kK : kKn;
        shape_                   = detail::validateCommon(kOpName,
                                        ports_.data(),
                                        q,
                                        k,
                                        kV,
                                        kG,
                                        kBeta,
                                        kALog,
                                        kDtBias,
                                        kCuSeqlens,
                                        kQRstd,
                                        kKRstd,
                                        kAqk,
                                        kAkk,
                                        attributes_);
        const std::int64_t qd[3] = {shape_.tokens, shape_.heads, shape_.key_dim};
        const std::int64_t vd[3] = {shape_.tokens, shape_.heads, shape_.value_dim};
        const std::int64_t th[2] = {shape_.tokens, shape_.heads};
        detail::requireQkn(kOpName, ports_[kQn], ports_[kKn], qd, attributes_);
        detail::requireShape(kOpName, ports_[kDO], vd, 3, "d_o");
        detail::requireShape(kOpName, ports_[kDq], qd, 3, "dq");
        detail::requireShape(kOpName, ports_[kDk], qd, 3, "dk");
        detail::requireShape(kOpName, ports_[kDv], vd, 3, "dv");
        detail::requireShape(kOpName, ports_[kDg], qd, 3, "dg");
        // d_o and the gradients of the rows are in the dtype of the rows they mirror: q's, or qn's when the
        // forward saved the normalized rows; dg in g's.
        const FTrainTensor& rows = ports_[has_qk ? kQ : kQn];
        detail::requireSameType(kOpName, ports_[kDO], rows, "d_o", has_qk ? "q" : "qn");
        detail::requireSameType(kOpName, ports_[kDq], rows, "dq", has_qk ? "q" : "qn");
        detail::requireSameType(kOpName, ports_[kDk], rows, "dk", has_qk ? "q" : "qn");
        detail::requireSameType(kOpName, ports_[kDv], rows, "dv", has_qk ? "q" : "qn");
        detail::requireSameType(kOpName, ports_[kDg], ports_[kG], "dg", "g");
        detail::requireShape(kOpName, ports_[kDBeta], th, 2, "dbeta");
        if (attributes_.isGateInKernel()) {
            FTRAIN_REQUIRE(hasMemory(kDALog) && hasMemory(kDDtBias),
                           FTRAIN_STATUS_INVALID_ARGUMENT,
                           "%s: gate_in_kernel backward requires da_log and ddt_bias",
                           kOpName);
            const std::int64_t h[1] = {shape_.heads};
            detail::requireShape(kOpName, ports_[kDALog], h, 1, "da_log");
            detail::requireElements(kOpName, ports_[kDDtBias], shape_.heads * shape_.key_dim, "ddt_bias");
        }
        const bool has_cu = hasMemory(kCuSeqlens);
        detail::requireStates(kOpName, &ports_[kH], &ports_[kState], shape_, has_cu);
        const std::int64_t recurrent[4] = {shape_.seqs, shape_.heads, shape_.key_dim, shape_.value_dim};
        detail::requireShape(kOpName, ports_[kInitialState], recurrent, 4, "initial_state");
        detail::requireShape(kOpName, ports_[kDht], recurrent, 4, "dht");
        detail::requireShape(kOpName, ports_[kDh0], recurrent, 4, "dh0");
        detail::requireFp32(kOpName, ports_[kInitialState], "initial_state");
        detail::requireFp32(kOpName, ports_[kDht], "dht");
        detail::requireFp32(kOpName, ports_[kDh0], "dh0");
    }

    const KdaShape& getShape() const noexcept { return shape_; }
    const KdaAttributes& getAttributes() const noexcept { return attributes_; }
    std::size_t size() const noexcept { return kCount; }

    const FTrainTensor& getPort(std::size_t index) const noexcept { return ports_[index]; }
    void* getMemory(std::size_t index) const noexcept { return ports_[index].memory; }
    FTrainDataType getDataType(std::size_t index) const noexcept { return ports_[index].data_type; }
    bool hasMemory(std::size_t index) const noexcept { return ports_[index].memory != nullptr; }

    const Device& getDevice() const noexcept { return device_; }
    const Restrictions& getRestrictions() const noexcept { return restrictions_; }

  private:
    std::array<FTrainTensor, kCount> ports_{};
    KdaShape shape_{};
    KdaAttributes attributes_;
    Device device_;
    Restrictions restrictions_;

    static const char* portName(std::size_t index) noexcept {
        constexpr const char* names[] = {"d_o",    "q",        "k",       "v",          "g",
                                         "beta",   "a_log",    "dt_bias", "cu_seqlens", "q_rstd",
                                         "k_rstd", "aqk",      "akk",     "qn",         "kn",
                                         "dq",     "dk",       "dv",      "dg",         "dbeta",
                                         "da_log", "ddt_bias", "h",       "state",      "initial_state",
                                         "dht",    "dh0"};
        return names[index];
    }
};

}  // namespace kda
}  // namespace ftrain

#endif
