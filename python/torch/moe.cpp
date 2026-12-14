// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/native_enum.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/flash_train.h>

// The SDK header does not declare the MoE operators of the refactor yet; remove this block once it does.
extern "C" {

typedef enum {
    FTRAIN_MOE_WEIGHT_LAYOUT_EKN = 0,
    FTRAIN_MOE_WEIGHT_LAYOUT_ENK = 1,
} FTrainMoEWeightLayout;
typedef enum {
    FTRAIN_MOE_INPUT_LAYOUT_MK = 0,
    FTRAIN_MOE_INPUT_LAYOUT_KM = 1,
} FTrainMoEInputLayout;
typedef enum {
    FTRAIN_MOE_OUTPUT_LAYOUT_MN = 0,
    FTRAIN_MOE_OUTPUT_LAYOUT_NM = 1,
} FTrainMoEOutputLayout;

/**
 * @brief Collectives over host bytes that an MoE operator runs on the ranks of a process group.
 *
 * Both run on the thread that entered the operator. Every rank calls them in the same order, and
 * neither is called outside an operator's creation or call.
 */
typedef FTrainStatus (*FTrainMoEAllGather)(void* group, const void* send, void* receive, uint64_t bytes);
typedef FTrainStatus (*FTrainMoEBarrier)(void* group);

/**
 * @brief The process group an MoE operator runs on.
 *
 * The SDK keeps the buffers of the operators per group and device, so group must belong to one process group
 * for as long as the process runs.
 */
typedef struct {
    int32_t rank;          /**< This rank's index in the group. */
    int32_t world_size;    /**< The rank count of the group. */
    FTrainDeviceId device; /**< The device the operator's buffers live on. */
    void* group;           /**< Identifies the group and is handed back to the callbacks. */
    FTrainMoEAllGather allgather;
    FTrainMoEBarrier barrier;
} FTrainMoECollective;

/**
 * @brief What an MoE operator is made for. Every member is definite.
 */
typedef struct {
    int32_t num_experts; /**< E. */
    int32_t topk;
    int32_t k_dim;
    int32_t n_dim;
    int32_t capacity_m; /**< The token capacity of the buffer the operator takes. */
} FTrainMoEConfig;

/**
 * @brief What one call of an MoE operator works on. Every member is definite.
 */
typedef struct {
    FTrainMoEWeightLayout weight_layout;
    FTrainMoEInputLayout input_layout;
    FTrainMoEOutputLayout output_layout;
    const int64_t* rank_m_sizes; /**< The token count of every rank in rank order, the same on every rank. */
    uint32_t num_rank_m_sizes;
} FTrainMoECall;

typedef struct FTrainMoEAGGroupGemmStruct* FTrainMoEAGGroupGemm;
typedef struct FTrainMoEGroupGemmCombineRSStruct* FTrainMoEGroupGemmCombineRS;

/**
 * @brief Makes an AllGather + grouped GEMM operator: the first GEMM of every expert on the tokens of the whole
 * group.
 *
 * Every rank of collective calls it with the same config, in the same order. The buffers live on collective's
 * device and are shared by the operators of a group and device: the operator takes the smallest one that holds
 * capacity_m tokens, and when there is none, a new one is added and the buffers no rank uses any more are
 * released; one that a call still runs on or a captured graph still holds counts as in use, and a new one is not
 * added while stream is capturing. The operator holds no buffer of its own. Its call needs a buffer for the
 * tokens of the whole group.
 */
FTRAIN_API FTrainStatus ftrainMoEAGGroupGemmCreate(FTrainMoEAGGroupGemm* operation,
                                                   const FTrainMoECollective* collective, const FTrainMoEConfig* config,
                                                   FTrainStream stream);

/**
 * @brief Runs one call of an AllGather + grouped GEMM operator.
 *
 * input is this rank's tokens [rows,K], routing its [rows,topk] expert ids and weight the first GEMM of every
 * expert, EKN [E,K,N_local] or ENK [E,N_local,K], all with the config's dimensions. output is [M*topk,N_local], whose
 * row t*topk+c is token t's c-th choice, t counted over the whole group in rank order. routing is gathered through
 * the collective; -1 in it is a dropped choice.
 *
 * One thread at a time uses the buffers of a group and device: a call that finds them in use fails at once, before
 * its first collective. A later call on another stream waits on the device for the work an earlier call left running.
 */
FTRAIN_API FTrainStatus ftrainMoEAGGroupGemmExecute(FTrainMoEAGGroupGemm operation, const FTrainMoECall* call,
                                                    FTrainStorageView input, FTrainStorageView weight,
                                                    FTrainStorageView routing, FTrainStorageView output,
                                                    FTrainStream stream);

/**
 * @brief Releases an AllGather + grouped GEMM operator. The buffers stay: they belong to the group and device.
 */
FTRAIN_API FTrainStatus ftrainMoEAGGroupGemmDestroy(FTrainMoEAGGroupGemm operation);

/**
 * @brief Makes a grouped GEMM + weighted combine + ReduceScatter operator: the second GEMM of every expert, combined
 * and scattered back to the rank that holds the token.
 *
 * Every rank of collective calls it with the same config, in the same order. The buffers live on collective's
 * device and are shared by the operators of a group and device: the operator takes the smallest one that holds
 * capacity_m tokens, and when there is none, a new one is added and the buffers no rank uses any more are
 * released; one that a call still runs on or a captured graph still holds counts as in use, and a new one is not
 * added while stream is capturing. The operator holds no buffer of its own. Its call needs a buffer for the rank
 * count times the largest token count of a rank.
 */
FTRAIN_API FTrainStatus ftrainMoEGroupGemmCombineRSCreate(FTrainMoEGroupGemmCombineRS* operation,
                                                          const FTrainMoECollective* collective,
                                                          const FTrainMoEConfig* config, FTrainStream stream);

/**
 * @brief Runs one call of a grouped GEMM + weighted combine + ReduceScatter operator.
 *
 * input is [M*topk,K_local] in the row order of ftrainMoEAGGroupGemmExecute and weight the second GEMM of every
 * expert, EKN [E,K_local,N] or ENK [E,N,K_local], all with the config's dimensions. routing and expert_weight are
 * this rank's [rows,topk], both gathered through the collective. output is this rank's [rows,N].
 *
 * One thread at a time uses the buffers of a group and device: a call that finds them in use fails at once, before
 * its first collective. A later call on another stream waits on the device for the work an earlier call left running.
 */
FTRAIN_API FTrainStatus ftrainMoEGroupGemmCombineRSExecute(FTrainMoEGroupGemmCombineRS operation,
                                                           const FTrainMoECall* call, FTrainStorageView input,
                                                           FTrainStorageView weight, FTrainStorageView routing,
                                                           FTrainStorageView expert_weight, FTrainStorageView output,
                                                           FTrainStream stream);

/**
 * @brief Releases a grouped GEMM + weighted combine + ReduceScatter operator. The buffers stay: they belong to the
 * group and device.
 */
FTRAIN_API FTrainStatus ftrainMoEGroupGemmCombineRSDestroy(FTrainMoEGroupGemmCombineRS operation);

}  // extern "C"

namespace py = pybind11;

namespace {

// Keeps an imported module alive for the process lifetime: static destruction can run after the interpreter is gone.
template<typename Make>
const py::object& imported(Make make) {
    static const py::object* const module = new py::object(make());
    return *module;
}

const py::object& distributedModule() {
    return imported([] { return py::module_::import("torch.distributed"); });
}

class HipDeviceGuard final {
  public:
    explicit HipDeviceGuard(int device) {
        if (hipGetDevice(&previous_) != hipSuccess || hipSetDevice(device) != hipSuccess) {
            throw std::runtime_error("Cannot select the MoE HIP device");
        }
    }
    ~HipDeviceGuard() { static_cast<void>(hipSetDevice(previous_)); }

  private:
    int previous_ = 0;
};

int64_t checkInteger(int64_t value, const char* name, int64_t minimum = 1) {
    const int64_t maximum = std::numeric_limits<int32_t>::max();
    if (value < minimum || value > maximum) {
        throw py::value_error(std::string(name) + " must be in [" + std::to_string(minimum) + ", " +
                              std::to_string(maximum) + "]");
    }
    return value;
}

std::string shapeString(at::IntArrayRef shape) {
    std::string result = "(";
    for (size_t index = 0; index < shape.size(); ++index) {
        result += (index == 0 ? "" : ", ") + std::to_string(shape[index]);
    }
    return result + (shape.size() == 1 ? ",)" : ")");
}

FTrainStorageView describe(const at::Tensor& tensor, const std::vector<int64_t>& dimensions) {
    const at::ScalarType type     = tensor.scalar_type();
    const FTrainNumericType dtype = type == at::kBFloat16 ? FTRAIN_NUMERIC_TYPE_BF16
                                    : type == at::kInt    ? FTRAIN_NUMERIC_TYPE_INT32
                                                          : FTRAIN_NUMERIC_TYPE_INT64;
    return {tensor.data_ptr(),
            dimensions.data(),
            nullptr,
            static_cast<uint8_t>(dimensions.size()),
            dtype,
            FTRAIN_INDEX_TYPE_CONTINUOUS,
            false};
}

at::Tensor checkTensor(const at::Tensor& tensor, const char* name, at::IntArrayRef shape,
                       at::ArrayRef<at::ScalarType> dtypes, at::Device device) {
    if (tensor.device() != device) { throw py::value_error(std::string(name) + " must be on " + device.str()); }
    if (std::find(dtypes.begin(), dtypes.end(), tensor.scalar_type()) == dtypes.end()) {
        throw py::value_error(std::string(name) + " has an unsupported dtype");
    }
    if (tensor.layout() != at::kStrided || !tensor.is_contiguous() || !tensor.sizes().equals(shape)) {
        throw py::value_error(std::string(name) + " must be a contiguous tensor with shape " + shapeString(shape));
    }
    return tensor;
}

void checkNoGrad(const std::vector<at::Tensor>& values) {
    if (at::GradMode::is_enabled() &&
        std::any_of(values.begin(), values.end(), [](const at::Tensor& value) { return value.requires_grad(); })) {
        throw std::runtime_error("MoE bindings are forward-only; autograd is not implemented (use torch.no_grad())");
    }
}

at::Tensor checkOutput(const at::Tensor& out, at::IntArrayRef shape, const std::vector<at::Tensor>& values,
                       at::Device device) {
    const at::Tensor output = checkTensor(out, "out", shape, {at::kBFloat16}, device);
    if (output.requires_grad()) { throw py::value_error("out must not require gradients"); }
    const uintptr_t output_begin = reinterpret_cast<uintptr_t>(output.data_ptr());
    const uintptr_t output_end   = output_begin + output.numel() * output.element_size();
    for (const at::Tensor& value : values) {
        const uintptr_t begin = reinterpret_cast<uintptr_t>(value.data_ptr());
        if (begin < output_end && output_begin < begin + value.numel() * value.element_size()) {
            throw py::value_error("out must not overlap any input tensor");
        }
    }
    return output;
}

c10::Stream selectStream(std::optional<c10::Stream> stream, at::Device device) {
    const c10::Stream selected = stream ? *stream : c10::cuda::getCurrentCUDAStream(device.index()).unwrap();
    if (selected.device() != device) { throw py::value_error("stream must belong to the device of input"); }
    return selected;
}

FTrainStream nativeStream(c10::Stream stream) {
    return reinterpret_cast<FTrainStream>(c10::cuda::CUDAStream(stream).stream());
}

// Describes the tensors for the C API and owns the shape arrays the descriptions point into.
template<size_t Count>
class DescribedTensors final {
  public:
    DescribedTensors(const std::array<at::Tensor, Count>& tensors, c10::Stream stream) {
        for (size_t index = 0; index < Count; ++index) {
            tensors[index].record_stream(stream);
            dimensions_[index].assign(tensors[index].sizes().begin(), tensors[index].sizes().end());
            native[index] = describe(tensors[index], dimensions_[index]);
        }
    }

    std::array<FTrainStorageView, Count> native{};

  private:
    std::array<std::vector<int64_t>, Count> dimensions_{};
};

std::string layoutName(FTrainMoEWeightLayout layout) { return layout == FTRAIN_MOE_WEIGHT_LAYOUT_EKN ? "EKN" : "ENK"; }

struct MoeDims {
    int64_t num_experts                 = 0;
    int64_t topk                        = 0;
    int64_t k_dim                       = 0;
    int64_t n_dim                       = 0;
    FTrainMoEWeightLayout weight_layout = FTRAIN_MOE_WEIGHT_LAYOUT_EKN;
};

// The experts, the layout and N of a weight [E,K,N] (EKN) or [E,N,K] (ENK) for the GEMM whose K is the width
// of input.
MoeDims weightDims(const at::Tensor& weight, int64_t k_dim, const std::optional<FTrainMoEWeightLayout>& weight_layout) {
    MoeDims dims;
    dims.num_experts     = checkInteger(weight.size(0), "the expert count, weight.shape[0]");
    dims.k_dim           = k_dim;
    const int64_t second = weight.size(1);
    const int64_t third  = weight.size(2);
    if (weight_layout) {
        dims.weight_layout     = *weight_layout;
        dims.n_dim             = *weight_layout == FTRAIN_MOE_WEIGHT_LAYOUT_EKN ? third : second;
        const int64_t weight_k = *weight_layout == FTRAIN_MOE_WEIGHT_LAYOUT_EKN ? second : third;
        if (weight_k != k_dim) {
            throw py::value_error(
                "weight_layout is WeightLayout." + layoutName(*weight_layout) + ", which puts K at weight.shape[" +
                (*weight_layout == FTRAIN_MOE_WEIGHT_LAYOUT_EKN ? "1" : "2") + "] = " + std::to_string(weight_k) +
                ", but input has " + std::to_string(k_dim) + " columns");
        }
    } else if (second == k_dim && third == k_dim) {
        throw py::value_error(
            "a square weight needs weight_layout: WeightLayout.EKN for [E,K,N] or WeightLayout.ENK for [E,N,K]");
    } else if (second == k_dim) {
        dims.weight_layout = FTRAIN_MOE_WEIGHT_LAYOUT_EKN;
        dims.n_dim         = third;
    } else if (third == k_dim) {
        dims.weight_layout = FTRAIN_MOE_WEIGHT_LAYOUT_ENK;
        dims.n_dim         = second;
    } else {
        throw py::value_error("neither weight.shape[1] nor weight.shape[2] is the " + std::to_string(k_dim) +
                              " columns of input, for an EKN [E,K,N] or an ENK [E,N,K] weight; got shape " +
                              shapeString(weight.sizes()));
    }
    checkInteger(dims.n_dim, "the output width of weight");
    return dims;
}

std::vector<int64_t> tokenCounts(int64_t local_rows, const char* name,
                                 const std::optional<std::vector<int64_t>>& rank_m_sizes, int64_t rank,
                                 int64_t world_size) {
    checkInteger(local_rows, name);
    if (!rank_m_sizes) { return std::vector<int64_t>(static_cast<size_t>(world_size), local_rows); }
    std::vector<int64_t> sizes;
    for (const int64_t size : *rank_m_sizes) { sizes.push_back(checkInteger(size, "rank_m_sizes entry")); }
    if (sizes.size() != static_cast<size_t>(world_size)) {
        throw py::value_error("rank_m_sizes must list the token count of every rank in the group");
    }
    if (sizes[static_cast<size_t>(rank)] != local_rows) {
        throw py::value_error("rank_m_sizes gives this rank " + std::to_string(sizes[static_cast<size_t>(rank)]) +
                              " tokens but " + name + " has " + std::to_string(local_rows) + " rows");
    }
    return sizes;
}

void checkSquareInput(int64_t rows, int64_t k_dim, const std::optional<FTrainMoEInputLayout>& input_layout) {
    if (rows == k_dim && !input_layout) {
        throw py::value_error(
            "a square input needs input_layout: InputLayout.MK for [rows,K] or InputLayout.KM for [K,rows]");
    }
}

void checkSquareOut(int64_t rows, int64_t n_dim, const std::optional<FTrainMoEOutputLayout>& output_layout) {
    if (rows == n_dim && !output_layout) {
        throw py::value_error(
            "a square out needs output_layout: OutputLayout.MN for [rows,N] or OutputLayout.NM for [N,rows]");
    }
}

// What a callback of the SDK failed with on this thread, if one did.
thread_local std::string callback_error;

py::object borrowed(void* group) {
    return py::reinterpret_borrow<py::object>(py::handle(reinterpret_cast<PyObject*>(group)));
}

// The SDK moves host bytes; Gloo takes them as CPU byte tensors.
FTrainStatus allGather(void* group, const void* send, void* receive, uint64_t bytes) {
    py::gil_scoped_acquire acquire;
    try {
        const py::object process_group = borrowed(group);
        at::Tensor source              = at::from_blob(const_cast<void*>(send), {static_cast<int64_t>(bytes)},
                                                       at::TensorOptions().device(at::kCPU).dtype(at::kByte));
        const int64_t world_size =
            py::cast<int64_t>(distributedModule().attr("get_world_size")(py::arg("group") = process_group));
        std::vector<at::Tensor> destinations;
        destinations.reserve(static_cast<size_t>(world_size));
        for (int64_t peer = 0; peer < world_size; ++peer) { destinations.push_back(at::empty_like(source)); }
        distributedModule().attr("all_gather")(py::cast(destinations), source, py::arg("group") = process_group);
        for (int64_t peer = 0; peer < world_size; ++peer) {
            std::memcpy(static_cast<char*>(receive) + peer * static_cast<int64_t>(bytes),
                        destinations[static_cast<size_t>(peer)].data_ptr(), bytes);
        }
        return FTRAIN_STATUS_SUCCESS;
    }
    catch (const std::exception& error) {
        callback_error = error.what();
        return FTRAIN_STATUS_INTERNAL_ERROR;
    }
}

FTrainStatus barrier(void* group) {
    py::gil_scoped_acquire acquire;
    try {
        distributedModule().attr("barrier")(py::arg("group") = borrowed(group));
        return FTRAIN_STATUS_SUCCESS;
    }
    catch (const std::exception& error) {
        callback_error = error.what();
        return FTRAIN_STATUS_INTERNAL_ERROR;
    }
}

// The SDK keeps the operators' buffers under the identity of their process group, so a group once handed to it
// stays alive for the rest of the process: its address must not be given to a later group.
void* groupId(const py::object& group) {
    static std::mutex mutex;
    static std::vector<py::object>* const groups = new std::vector<py::object>();
    const std::lock_guard<std::mutex> lock(mutex);
    if (std::none_of(groups->begin(), groups->end(), [&](const py::object& known) { return known.is(group); })) {
        groups->push_back(group);
    }
    return group.ptr();
}

// The process group as the SDK sees it: every collective of an operator runs through torch.distributed on the host.
FTrainMoECollective collectiveFor(py::object group) {
    const py::object& distributed = distributedModule();
    const bool available          = py::cast<bool>(distributed.attr("is_available")());
    const bool initialized        = py::cast<bool>(distributed.attr("is_initialized")());
    if (!available || !initialized) {
        throw std::runtime_error(
            "initialize torch.distributed with a Gloo process group before calling the MoE operators");
    }
    if (py::cast<std::string>(distributed.attr("get_backend")(py::arg("group") = group)) != "gloo") {
        throw py::value_error("etp_group must use Gloo for CPU bootstrap metadata");
    }
    const int64_t rank       = py::cast<int64_t>(distributed.attr("get_rank")(py::arg("group") = group));
    const int64_t world_size = py::cast<int64_t>(distributed.attr("get_world_size")(py::arg("group") = group));
    FTrainMoECollective collective{};
    collective.rank       = static_cast<int32_t>(rank);
    collective.world_size = static_cast<int32_t>(world_size);
    collective.group      = groupId(group);
    collective.allgather  = allGather;
    collective.barrier    = barrier;
    return collective;
}

void check(FTrainStatus status) {
    if (status != FTRAIN_STATUS_SUCCESS) {
        throw std::runtime_error("MoE C API failed (status " + std::to_string(status) + "): " + ftrainGetLastMessage() +
                                 (callback_error.empty() ? "" : "; collective: " + callback_error));
    }
}

int64_t capacityOf(int64_t needed, const std::optional<int64_t>& capacity_m) {
    return std::max(needed, capacity_m ? checkInteger(*capacity_m, "capacity_m") : 0);
}

FTrainMoEConfig configOf(const MoeDims& dims, int64_t capacity) {
    return {static_cast<int32_t>(dims.num_experts), static_cast<int32_t>(dims.topk), static_cast<int32_t>(dims.k_dim),
            static_cast<int32_t>(dims.n_dim), static_cast<int32_t>(capacity)};
}

// One call's AllGather + grouped GEMM operator: made for the call and released with it. The buffers stay with the
// group and device.
class AGGroupGemmOp final {
  public:
    AGGroupGemmOp(const FTrainMoECollective& collective, const FTrainMoEConfig& config, FTrainStream stream)
        : device_(collective.device) {
        FTrainStatus status = FTRAIN_STATUS_INTERNAL_ERROR;
        callback_error.clear();
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_);
            status = ftrainMoEAGGroupGemmCreate(&operation_, &collective, &config, stream);
        }
        check(status);
    }
    AGGroupGemmOp(const AGGroupGemmOp&)            = delete;
    AGGroupGemmOp& operator=(const AGGroupGemmOp&) = delete;
    ~AGGroupGemmOp() { static_cast<void>(ftrainMoEAGGroupGemmDestroy(operation_)); }

    void run(const FTrainMoECall& call, const std::array<FTrainStorageView, 4>& tensors, FTrainStream stream) const {
        FTrainStatus status = FTRAIN_STATUS_INTERNAL_ERROR;
        callback_error.clear();
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_);
            status =
                ftrainMoEAGGroupGemmExecute(operation_, &call, tensors[0], tensors[1], tensors[2], tensors[3], stream);
        }
        check(status);
    }

  private:
    FTrainMoEAGGroupGemm operation_ = nullptr;
    FTrainDeviceId device_          = 0;
};

// One call's grouped GEMM + weighted combine + ReduceScatter operator: made for the call and released with it. The
// buffers stay with the group and device.
class GroupGemmCombineRSOp final {
  public:
    GroupGemmCombineRSOp(const FTrainMoECollective& collective, const FTrainMoEConfig& config, FTrainStream stream)
        : device_(collective.device) {
        FTrainStatus status = FTRAIN_STATUS_INTERNAL_ERROR;
        callback_error.clear();
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_);
            status = ftrainMoEGroupGemmCombineRSCreate(&operation_, &collective, &config, stream);
        }
        check(status);
    }
    GroupGemmCombineRSOp(const GroupGemmCombineRSOp&)            = delete;
    GroupGemmCombineRSOp& operator=(const GroupGemmCombineRSOp&) = delete;
    ~GroupGemmCombineRSOp() { static_cast<void>(ftrainMoEGroupGemmCombineRSDestroy(operation_)); }

    void run(const FTrainMoECall& call, const std::array<FTrainStorageView, 5>& tensors, FTrainStream stream) const {
        FTrainStatus status = FTRAIN_STATUS_INTERNAL_ERROR;
        callback_error.clear();
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_);
            status = ftrainMoEGroupGemmCombineRSExecute(operation_, &call, tensors[0], tensors[1], tensors[2],
                                                        tensors[3], tensors[4], stream);
        }
        check(status);
    }

  private:
    FTrainMoEGroupGemmCombineRS operation_ = nullptr;
    FTrainDeviceId device_                 = 0;
};

at::Tensor agGroupGemm(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& routing,
                       py::object etp_group, const std::optional<int64_t>& capacity_m,
                       const std::optional<FTrainMoEWeightLayout>& weight_layout,
                       const std::optional<FTrainMoEInputLayout>& input_layout,
                       const std::optional<FTrainMoEOutputLayout>& output_layout,
                       const std::optional<std::vector<int64_t>>& rank_m_sizes, const std::optional<at::Tensor>& out,
                       std::optional<c10::Stream> stream) {
    FTrainMoECollective collective = collectiveFor(std::move(etp_group));
    // The operator and its buffers live on the device of input, whatever the calling thread's current device is.
    const at::Device device = input.device();
    if (!device.is_cuda()) { throw py::value_error("input must be on a cuda device"); }
    if (input_layout == FTRAIN_MOE_INPUT_LAYOUT_KM) {
        throw py::value_error("a KM input (a [K, rows] tensor) is not supported; pass an MK input, [rows, K]");
    }
    if (output_layout == FTRAIN_MOE_OUTPUT_LAYOUT_NM) {
        throw py::value_error("an NM output (an [N, rows] tensor) is not supported");
    }
    if (input.dim() != 2) { throw py::value_error("input must be a 2-D tensor"); }
    if (weight.dim() != 3) { throw py::value_error("weight must be a 3-D tensor"); }
    if (routing.dim() != 2) { throw py::value_error("routing must be a 2-D tensor"); }
    // Everything that can fail on this rank alone is checked before the SDK's collectives.
    const int64_t rows = checkInteger(input.size(0), "input rows");
    const int64_t k    = checkInteger(input.size(1), "the input width, input.shape[1]");
    if (routing.size(0) != rows) {
        throw py::value_error("routing must hold one row per input row: input has " + std::to_string(rows) +
                              " rows and routing has " + std::to_string(routing.size(0)));
    }
    checkSquareInput(rows, k, input_layout);
    MoeDims dims = weightDims(weight, k, weight_layout);
    dims.topk    = checkInteger(routing.size(1), "topk, routing.shape[1]");
    if (dims.topk > dims.num_experts) { throw py::value_error("topk must not exceed num_experts"); }
    const std::vector<int64_t> sizes = tokenCounts(rows, "input", rank_m_sizes, collective.rank, collective.world_size);
    const int64_t m                  = checkInteger(std::accumulate(sizes.begin(), sizes.end(), int64_t{0}), "M");
    std::vector<at::Tensor> values;
    values.push_back(checkTensor(input, "input", {rows, k}, {at::kBFloat16}, device));
    values.push_back(checkTensor(weight, "weight", weight.sizes(), {at::kBFloat16}, device));
    values.push_back(checkTensor(routing, "routing", {rows, dims.topk}, {at::kInt, at::kLong}, device));
    checkNoGrad(values);
    at::Tensor output =
        out ? *out : at::empty({m * dims.topk, dims.n_dim}, at::TensorOptions().dtype(at::kBFloat16).device(device));
    if (out) {
        checkSquareOut(m * dims.topk, dims.n_dim, output_layout);
        checkOutput(output, {m * dims.topk, dims.n_dim}, values, device);
    }
    const c10::Stream selected   = selectStream(stream, device);
    collective.device            = static_cast<FTrainDeviceId>(device.index());
    const FTrainMoEConfig config = configOf(dims, capacityOf(m, capacity_m));
    const FTrainMoECall call{dims.weight_layout, FTRAIN_MOE_INPUT_LAYOUT_MK, FTRAIN_MOE_OUTPUT_LAYOUT_MN, sizes.data(),
                             static_cast<uint32_t>(sizes.size())};
    const std::array<at::Tensor, 4> tensors{input, weight, routing, output};
    const DescribedTensors<4> described(tensors, selected);
    const FTrainStream native = nativeStream(selected);
    AGGroupGemmOp operation(collective, config, native);
    operation.run(call, described.native, native);
    if (!output.is_inference()) { output.unsafeGetTensorImpl()->bump_version(); }
    return output;
}

at::Tensor groupGemmCombineRS(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& routing,
                              const at::Tensor& expert_weight, py::object etp_group,
                              const std::optional<int64_t>& capacity_m,
                              const std::optional<FTrainMoEWeightLayout>& weight_layout,
                              const std::optional<FTrainMoEInputLayout>& input_layout,
                              const std::optional<FTrainMoEOutputLayout>& output_layout,
                              const std::optional<std::vector<int64_t>>& rank_m_sizes,
                              const std::optional<at::Tensor>& out, std::optional<c10::Stream> stream) {
    FTrainMoECollective collective = collectiveFor(std::move(etp_group));
    // The operator and its buffers live on the device of input, whatever the calling thread's current device is.
    const at::Device device = input.device();
    if (!device.is_cuda()) { throw py::value_error("input must be on a cuda device"); }
    if (input_layout == FTRAIN_MOE_INPUT_LAYOUT_KM) {
        throw py::value_error("a KM input (a [K, rows] tensor) is not supported; pass an MK input, [rows, K]");
    }
    if (output_layout == FTRAIN_MOE_OUTPUT_LAYOUT_NM) {
        throw py::value_error("an NM output (an [N, rows] tensor) is not supported");
    }
    if (input.dim() != 2) { throw py::value_error("input must be a 2-D tensor"); }
    if (weight.dim() != 3) { throw py::value_error("weight must be a 3-D tensor"); }
    if (routing.dim() != 2) { throw py::value_error("routing must be a 2-D tensor"); }
    if (expert_weight.dim() != 2) { throw py::value_error("expert_weight must be a 2-D tensor"); }
    // Everything that can fail on this rank alone is checked before the SDK's collectives.
    const int64_t rows = checkInteger(routing.size(0), "routing rows");
    const int64_t k    = checkInteger(input.size(1), "the input width, input.shape[1]");
    MoeDims dims       = weightDims(weight, k, weight_layout);
    dims.topk          = checkInteger(routing.size(1), "topk, routing.shape[1]");
    if (dims.topk > dims.num_experts) { throw py::value_error("topk must not exceed num_experts"); }
    const std::vector<int64_t> sizes =
        tokenCounts(rows, "routing", rank_m_sizes, collective.rank, collective.world_size);
    const int64_t m = checkInteger(std::accumulate(sizes.begin(), sizes.end(), int64_t{0}), "M");
    checkSquareInput(m * dims.topk, k, input_layout);
    std::vector<at::Tensor> values;
    values.push_back(checkTensor(input, "input", {m * dims.topk, k}, {at::kBFloat16}, device));
    values.push_back(checkTensor(weight, "weight", weight.sizes(), {at::kBFloat16}, device));
    values.push_back(checkTensor(routing, "routing", {rows, dims.topk}, {at::kInt, at::kLong}, device));
    values.push_back(checkTensor(expert_weight, "expert_weight", {rows, dims.topk}, {at::kBFloat16}, device));
    checkNoGrad(values);
    at::Tensor output =
        out ? *out : at::empty({rows, dims.n_dim}, at::TensorOptions().dtype(at::kBFloat16).device(device));
    if (out) {
        checkSquareOut(rows, dims.n_dim, output_layout);
        checkOutput(output, {rows, dims.n_dim}, values, device);
    }
    const c10::Stream selected = selectStream(stream, device);
    collective.device          = static_cast<FTrainDeviceId>(device.index());
    // Every rank's tokens are padded to the largest count, so the buffer holds that many tokens on every rank.
    const int64_t widest = static_cast<int64_t>(collective.world_size) * *std::max_element(sizes.begin(), sizes.end());
    const FTrainMoEConfig config = configOf(dims, capacityOf(widest, capacity_m));
    const FTrainMoECall call{dims.weight_layout, FTRAIN_MOE_INPUT_LAYOUT_MK, FTRAIN_MOE_OUTPUT_LAYOUT_MN, sizes.data(),
                             static_cast<uint32_t>(sizes.size())};
    const std::array<at::Tensor, 5> tensors{input, weight, routing, expert_weight, output};
    const DescribedTensors<5> described(tensors, selected);
    const FTrainStream native = nativeStream(selected);
    GroupGemmCombineRSOp operation(collective, config, native);
    operation.run(call, described.native, native);
    if (!output.is_inference()) { output.unsafeGetTensorImpl()->bump_version(); }
    return output;
}

}  // namespace

void bindMoE(py::module_& module) {
    py::module_ moe = module.def_submodule("moe", "MoE experts");
    py::native_enum<FTrainMoEWeightLayout>(moe, "WeightLayout", "enum.Enum",
                                           "Dimension order of an expert weight, outermost first.")
        .value("EKN", FTRAIN_MOE_WEIGHT_LAYOUT_EKN)
        .value("ENK", FTRAIN_MOE_WEIGHT_LAYOUT_ENK)
        .finalize();
    py::native_enum<FTrainMoEInputLayout>(moe, "InputLayout", "enum.Enum",
                                          "Dimension order of an input, outermost first.")
        .value("MK", FTRAIN_MOE_INPUT_LAYOUT_MK)
        .value("KM", FTRAIN_MOE_INPUT_LAYOUT_KM)
        .finalize();
    py::native_enum<FTrainMoEOutputLayout>(moe, "OutputLayout", "enum.Enum",
                                           "Dimension order of an output, outermost first.")
        .value("MN", FTRAIN_MOE_OUTPUT_LAYOUT_MN)
        .value("NM", FTRAIN_MOE_OUTPUT_LAYOUT_NM)
        .finalize();
    moe.def("ag_group_gemm", &agGroupGemm, py::arg("input"), py::arg("weight"), py::arg("routing"), py::kw_only(),
            py::arg("etp_group") = py::none(), py::arg("capacity_m") = py::none(),
            py::arg("weight_layout") = py::none(), py::arg("input_layout") = py::none(),
            py::arg("output_layout") = py::none(), py::arg("rank_m_sizes") = py::none(), py::arg("out") = py::none(),
            py::arg("stream") = py::none(),
            "Collective on every rank: AllGather + grouped GEMM.\n\n"
            "input is this rank's tokens [rows,K] and routing is its [rows,topk] expert ids, -1 for a dropped choice. "
            "weight is the first GEMM of every expert, EKN [E,K,N_local] or ENK [E,N_local,K]. Returns "
            "[M*topk,N_local] whose row t*topk+c is token t's c-th choice, t counted over the whole group in rank "
            "order. rank_m_sizes lists each rank's token count, the same on every rank; omitted means an equal count "
            "on every rank.\n\n"
            "Every layout is derived from the shapes and must be given only where they are ambiguous, a square weight "
            "or a square activation. etp_group is the default process group when omitted and must use Gloo. The calls "
            "on one ETP group share buffers on the device of input: a call uses the smallest one that holds it, "
            "otherwise a new one is made for capacity_m tokens, or for the call's own size when omitted, and the "
            "buffers no rank uses any more are released.\n\n"
            "One thread at a time uses the buffers of an ETP group and device: a call that finds them in use fails at "
            "once, before its first collective. A later call on another stream waits on the device for the work an "
            "earlier call left running.");
    moe.def("group_gemm_combine_rs", &groupGemmCombineRS, py::arg("input"), py::arg("weight"), py::arg("routing"),
            py::arg("expert_weight"), py::kw_only(), py::arg("etp_group") = py::none(),
            py::arg("capacity_m") = py::none(), py::arg("weight_layout") = py::none(),
            py::arg("input_layout") = py::none(), py::arg("output_layout") = py::none(),
            py::arg("rank_m_sizes") = py::none(), py::arg("out") = py::none(), py::arg("stream") = py::none(),
            "Collective on every rank: grouped GEMM + weighted combine + ReduceScatter.\n\n"
            "input is [M*topk,K_local] in the row order of ag_group_gemm and weight is the second GEMM of every "
            "expert, EKN [E,K_local,N] or ENK [E,N,K_local]; routing and expert_weight are this rank's [rows,topk]. "
            "Returns this rank's [rows,N]. rank_m_sizes lists each rank's token count, the same on every rank; omitted "
            "means an equal count on every rank.\n\n"
            "Every layout is derived from the shapes and must be given only where they are ambiguous, a square weight "
            "or a square activation. etp_group is the default process group when omitted and must use Gloo. The calls "
            "on one ETP group share buffers on the device of input: a call uses the smallest one that holds it, "
            "otherwise a new one is made, for capacity_m tokens or else for the rank count times the largest token "
            "count of the group, and the buffers no rank uses any more are released.\n\n"
            "One thread at a time uses the buffers of an ETP group and device: a call that finds them in use fails at "
            "once, before its first collective. A later call on another stream waits on the device for the work an "
            "earlier call left running.");
}
