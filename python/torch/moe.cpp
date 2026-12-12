// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <pybind11/native_enum.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

#include <flash_train/flash_train.h>

namespace py = pybind11;

namespace {

// Keeps an imported module alive for the process lifetime: static destruction can run after the
// interpreter is gone.
template<typename Make>
const py::object& imported(Make make) {
    static const py::object* const module = new py::object(make());
    return *module;
}

const py::object& distributedModule() {
    return imported([] { return py::module_::import("torch.distributed"); });
}

const py::object& cudaModule() {
    return imported([] { return py::module_::import("torch.cuda"); });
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

class HipStreamGuard final {
  public:
    explicit HipStreamGuard(c10::cuda::CUDAStream stream)
        : previous_(c10::cuda::getCurrentCUDAStream(stream.device_index())) {
        c10::cuda::setCurrentCUDAStream(stream);
    }
    ~HipStreamGuard() { c10::cuda::setCurrentCUDAStream(previous_); }

  private:
    c10::cuda::CUDAStream previous_;
};

class OperatorLock final {
  public:
    explicit OperatorLock(std::mutex& mutex) : lock_(mutex, std::try_to_lock) {
        if (!lock_.owns_lock()) { throw std::runtime_error("concurrent access to one MoE operator is not supported"); }
    }

  private:
    std::unique_lock<std::mutex> lock_;
};

int64_t checkInteger(int64_t value, const char* name, int64_t minimum = 1) {
    const int64_t maximum = std::numeric_limits<int32_t>::max();
    if (value < minimum || value > maximum) {
        throw py::value_error(std::string(name) + " must be in [" + std::to_string(minimum) + ", " +
                              std::to_string(maximum) + "]");
    }
    return value;
}

// pybind11 declares no builtin exception for Python's NotImplementedError.
[[noreturn]] void notImplemented(const std::string& message) {
    PyErr_SetString(PyExc_NotImplementedError, message.c_str());
    throw py::error_already_set();
}

std::vector<int64_t> balanced(int64_t total, int64_t world_size) {
    std::vector<int64_t> sizes(static_cast<size_t>(world_size), total / world_size);
    for (int64_t rank = 0; rank < total % world_size; ++rank) { ++sizes[static_cast<size_t>(rank)]; }
    return sizes;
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

std::string shapeString(at::IntArrayRef shape) {
    std::string result = "(";
    for (size_t index = 0; index < shape.size(); ++index) {
        result += (index == 0 ? "" : ", ") + std::to_string(shape[index]);
    }
    return result + (shape.size() == 1 ? ",)" : ")");
}

FTrainMoeTensor describe(const at::Tensor& tensor, const std::vector<int64_t>& dimensions, uint64_t version) {
    const at::ScalarType type     = tensor.scalar_type();
    const FTrainNumericType dtype = type == at::kBFloat16 ? FTRAIN_NUMERIC_TYPE_BF16
                                    : type == at::kInt    ? FTRAIN_NUMERIC_TYPE_INT32
                                                          : FTRAIN_NUMERIC_TYPE_INT64;
    return {
        {tensor.data_ptr(), dimensions.data(), nullptr, static_cast<uint8_t>(dimensions.size()), dtype,
         FTRAIN_INDEX_TYPE_CONTINUOUS, false},
        reinterpret_cast<const void*>(tensor.unsafeGetTensorImpl()),
        version
    };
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

uint64_t tensorVersion(const at::Tensor& tensor) {
    if (!tensor.is_inference()) { return tensor.unsafeGetTensorImpl()->version_counter().current_version(); }
    // An inference tensor has no version counter, so it gets a new one every call: the SDK's
    // metadata and packed-weight caches then never reuse what an earlier call prepared.
    static std::atomic<uint64_t> unversioned{1};
    return unversioned.fetch_add(1);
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

FTrainStream nativeStream(c10::cuda::CUDAStream stream) { return reinterpret_cast<FTrainStream>(stream.stream()); }

template<typename Call>
FTrainStatus runNative(FTrainDeviceId device, Call&& call) {
    py::gil_scoped_release release;
    HipDeviceGuard guard(device);
    return call();
}

struct Binding {
    at::Tensor tensor;
    uint64_t version;
};

// Describes the bindings for the C API and owns the shape arrays the descriptions point into.
template<size_t Count>
class DescribedTensors final {
  public:
    DescribedTensors(const std::array<Binding, Count>& bindings, c10::Stream stream) {
        for (size_t index = 0; index < Count; ++index) {
            bindings[index].tensor.record_stream(stream);
            dimensions_[index].assign(bindings[index].tensor.sizes().begin(), bindings[index].tensor.sizes().end());
            native[index] = describe(bindings[index].tensor, dimensions_[index], bindings[index].version);
        }
    }

    std::array<FTrainMoeTensor, Count> native{};

  private:
    std::array<std::vector<int64_t>, Count> dimensions_{};
};

// The SDK header does not declare these three yet; remove them here once it does.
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

std::string layoutName(FTrainMoEWeightLayout layout) { return layout == FTRAIN_MOE_WEIGHT_LAYOUT_EKN ? "EKN" : "ENK"; }

struct MoeDims {
    int64_t num_experts                 = 0;
    int64_t topk                        = 0;
    int64_t k_dim                       = 0;
    int64_t n_dim                       = 0;
    FTrainMoEWeightLayout weight_layout = FTRAIN_MOE_WEIGHT_LAYOUT_EKN;

    bool operator==(const MoeDims& other) const {
        return std::tie(num_experts, topk, k_dim, n_dim, weight_layout) ==
               std::tie(other.num_experts, other.topk, other.k_dim, other.n_dim, other.weight_layout);
    }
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

class MoeContext final {
  public:
    explicit MoeContext(py::object process_group) : process_group_(std::move(process_group)) {
        const py::object& distributed = distributedModule();
        const bool available          = py::cast<bool>(distributed.attr("is_available")());
        const bool initialized        = py::cast<bool>(distributed.attr("is_initialized")());
        if (!available || !initialized) {
            throw std::runtime_error(
                "initialize torch.distributed with a Gloo process group before calling the MoE operators");
        }
        if (py::cast<std::string>(distributed.attr("get_backend")(py::arg("group") = process_group_)) != "gloo") {
            throw py::value_error("etp_group must use Gloo for CPU bootstrap metadata");
        }
        rank_       = py::cast<int64_t>(distributed.attr("get_rank")(py::arg("group") = process_group_));
        world_size_ = py::cast<int64_t>(distributed.attr("get_world_size")(py::arg("group") = process_group_));
        if (world_size_ < 2 || world_size_ > 8 || rank_ < 0 || rank_ >= world_size_) {
            throw py::value_error("MoE requires 2 to 8 participating ranks on one node");
        }
    }

    int64_t rank() const { return rank_; }
    int64_t worldSize() const { return world_size_; }
    const py::object& processGroup() const { return process_group_; }

    // Every rank hands in a CPU tensor of one shape and gets all of them back, in rank order.
    std::vector<at::Tensor> gather(const at::Tensor& source) const {
        std::vector<at::Tensor> destinations;
        destinations.reserve(static_cast<size_t>(world_size_));
        for (int64_t peer = 0; peer < world_size_; ++peer) { destinations.push_back(at::empty_like(source)); }
        distributedModule().attr("all_gather")(py::cast(destinations), source, py::arg("group") = process_group_);
        return destinations;
    }

    // No rank may release buffers that a peer is still writing into.
    void quiesce(FTrainDeviceId device) {
        cudaModule().attr("synchronize")(device);
        distributedModule().attr("barrier")(py::arg("group") = process_group_);
    }

    using CollectiveContext = std::unique_ptr<FTrainCollectiveContextStruct, decltype(&ftrainCollectiveContextDestroy)>;

    CollectiveContext createCollective(FTrainDeviceId device) {
        FTrainCollectiveContext created = nullptr;
        check(ftrainCollectiveContextCreate(&created, static_cast<int32_t>(rank_), static_cast<int32_t>(world_size_),
                                            device, allGather, this));
        return CollectiveContext(created, ftrainCollectiveContextDestroy);
    }

    void check(FTrainStatus status) const {
        if (status != FTRAIN_STATUS_SUCCESS) {
            throw std::runtime_error("MoE C API failed (status " + std::to_string(status) +
                                     "): " + ftrainGetLastMessage() +
                                     (callback_error_.empty() ? "" : "; bootstrap: " + callback_error_));
        }
    }

  private:
    // The bootstrap collective moves host bytes; Gloo takes them as CPU byte tensors.
    static FTrainStatus allGather(void* state, const void* send, void* receive, uint64_t bytes) {
        auto& self = *static_cast<MoeContext*>(state);
        py::gil_scoped_acquire acquire;
        try {
            at::Tensor source = at::from_blob(const_cast<void*>(send), {static_cast<int64_t>(bytes)},
                                              at::TensorOptions().device(at::kCPU).dtype(at::kByte));
            std::vector<at::Tensor> destinations;
            destinations.reserve(static_cast<size_t>(self.world_size_));
            for (int64_t peer = 0; peer < self.world_size_; ++peer) { destinations.push_back(at::empty_like(source)); }
            distributedModule().attr("all_gather")(py::cast(destinations), source,
                                                   py::arg("group") = self.process_group_);
            for (int64_t peer = 0; peer < self.world_size_; ++peer) {
                std::memcpy(static_cast<char*>(receive) + peer * static_cast<int64_t>(bytes),
                            destinations[peer].data_ptr(), bytes);
            }
            return FTRAIN_STATUS_SUCCESS;
        }
        catch (const std::exception& error) {
            self.callback_error_ = error.what();
            return FTRAIN_STATUS_INTERNAL_ERROR;
        }
    }

    int64_t rank_       = 0;
    int64_t world_size_ = 0;
    py::object process_group_;
    std::string callback_error_;
};

// The SDK and every peer run with this rank's rank_m_sizes, so the ranks must agree on the tokens held.
void checkTokenCounts(const MoeContext& context, const std::vector<int64_t>& sizes) {
    const at::TensorOptions options      = at::TensorOptions().device(at::kCPU).dtype(at::kLong);
    const at::Tensor mine                = at::full({1}, sizes[static_cast<size_t>(context.rank())], options);
    const std::vector<at::Tensor> theirs = context.gather(mine);
    for (int64_t peer = 0; peer < context.worldSize(); ++peer) {
        if (theirs[static_cast<size_t>(peer)].item<int64_t>() != sizes[static_cast<size_t>(peer)]) {
            throw py::value_error(
                "a rank holds another token count than rank_m_sizes says; pass the same rank_m_sizes on every rank");
        }
    }
}

// The rows of every rank, in rank order, on the host. The SDK consumes the routing and expert weights of
// the whole group while the caller hands in this rank's; they go through the host until the SDK gathers
// them itself.
at::Tensor gatherGroupRows(const MoeContext& context, const at::Tensor& mine, const std::vector<int64_t>& sizes) {
    const int64_t padded_rows = *std::max_element(sizes.begin(), sizes.end());
    at::Tensor padded         = at::zeros({padded_rows, mine.size(1)}, mine.options());
    padded.narrow(0, 0, mine.size(0)).copy_(mine);
    const std::vector<at::Tensor> gathered = context.gather(padded);
    std::vector<at::Tensor> parts;
    parts.reserve(sizes.size());
    for (size_t peer = 0; peer < sizes.size(); ++peer) { parts.push_back(gathered[peer].narrow(0, 0, sizes[peer])); }
    return at::cat(parts, 0);
}

void checkRouting(const at::Tensor& routing, int64_t num_experts) {
    const int64_t lowest = routing.min().item<int64_t>();
    if (lowest == -1) { notImplemented("a dropped choice (-1 in routing) is not implemented yet"); }
    if (lowest < -1 || routing.max().item<int64_t>() >= num_experts) {
        throw py::value_error("routing must hold expert ids in [0, " + std::to_string(num_experts) + ")");
    }
}

at::Tensor toDevice(const at::Tensor& host, at::Device device) {
    at::Tensor result = at::empty(host.sizes(), host.options().device(device));
    result.copy_(host);
    return result;
}

// One operator per process group, device and shapes.
struct OperatorKey {
    bool operator==(const OperatorKey& other) const {
        return group.is(other.group) && device == other.device && dims == other.dims;
    }

    py::object group;
    at::DeviceIndex device = 0;
    MoeDims dims;
};

// The operators of one function in a process, from the first call that needs each of them to the end of the
// process. The calls hold no object, so none is destroyed: only a larger capacity replaces an operator's
// buffers.
template<typename Operator>
class OperatorRegistry final {
  public:
    OperatorRegistry()                                   = default;
    OperatorRegistry(const OperatorRegistry&)            = delete;
    OperatorRegistry& operator=(const OperatorRegistry&) = delete;

    // The operator of the key. make() builds it on this rank and its peers when this is the call that needs it
    // first; a thread that needs the same operator while it is being built is turned away.
    template<typename Make>
    Operator& get(const OperatorKey& key, Make&& make) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (const Entry* entry = find(key)) {
                if (!entry->instance) {
                    throw std::runtime_error("concurrent access to one MoE operator is not supported");
                }
                return *entry->instance;
            }
            entries_.push_back(Entry{key, nullptr});
        }
        // Building is a collective, so it runs without the lock: a thread waiting for its peers must not hold
        // back the threads that build this process's other operators.
        try {
            std::unique_ptr<Operator> built = make();
            const std::lock_guard<std::mutex> lock(mutex_);
            Entry* entry    = find(key);  // the entries may have moved while the lock was released
            entry->instance = std::move(built);
            return *entry->instance;
        }
        catch (...) {
            const std::lock_guard<std::mutex> lock(mutex_);
            entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                          [&](const Entry& entry) { return entry.key == key && !entry.instance; }),
                           entries_.end());
            throw;
        }
    }

  private:
    struct Entry {
        OperatorKey key;
        std::unique_ptr<Operator> instance;
    };

    Entry* find(const OperatorKey& key) {
        const auto found =
            std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) { return entry.key == key; });
        return found == entries_.end() ? nullptr : &*found;
    }

    std::mutex mutex_;
    std::vector<Entry> entries_;
};

// Created on first use and never destroyed, like an imported module: its destructor must not run after the
// interpreter is gone.
template<typename Operator>
OperatorRegistry<Operator>& operators() {
    static OperatorRegistry<Operator>* const registry = new OperatorRegistry<Operator>();
    return *registry;
}

class AGGroupGemm final {
  public:
    AGGroupGemm(const MoeContext& context, const MoeDims& dims, FTrainDeviceId device, int64_t capacity_m,
                FTrainStream stream)
        : context_(context), dims_(dims), device_(device) {
        create(capacity_m, balanced(capacity_m, context_.worldSize()), stream);
    }

    // A call holds it from its first collective to its last SDK call: one thread at a time.
    std::mutex& mutex() { return mutex_; }

    // A gathered tensor is new on every call, so its own version and even its address can repeat.
    uint64_t freshVersion() { return ++gather_version_; }

    // The SDK calls of one call, under mutex(): sizes and m_dim are this call's tokens over the whole group,
    // required_m is the capacity it asks for, and tensors are input, weight, routing and output.
    void forward(const std::vector<int64_t>& sizes, int64_t m_dim, int64_t required_m,
                 const std::array<FTrainMoeTensor, 4>& tensors, FTrainStream stream) {
        if (required_m > capacity_m_) {
            context_.quiesce(device_);
            destroy();
            create(required_m, balanced(required_m, context_.worldSize()), stream);
        }
        if (sizes != rank_m_sizes_) {
            context_.check(runNative(device_, [&] {
                return ftrainAGGroupGemmSetRankMSizes(op_, static_cast<int32_t>(m_dim), sizes.data(),
                                                      static_cast<uint32_t>(sizes.size()));
            }));
            rank_m_sizes_ = sizes;
        }
        context_.check(runNative(device_, [&] {
            return ftrainAGGroupGemmExecute(op_, tensors[0], tensors[1], tensors[2], tensors[3], stream);
        }));
    }

    // The SDK takes a tensor for the one it prepared data for when identity, address and version match, and a freed
    // tensor hands all three to a later one: the tensors of the last call stay alive here.
    void keepAlive(const at::Tensor& weight, const at::Tensor& routing) { cached_bindings_ = {weight, routing}; }

  private:
    // Every AG route of the existing SDK takes operator topk == 1, and the NT chunk routes need 8 ranks.
    static std::string routeFor(const MoeDims& dims, int64_t world_size) {
        if (dims.weight_layout == FTRAIN_MOE_WEIGHT_LAYOUT_EKN) { return "ag_nn_ring_chunk"; }
        return world_size == 8 ? "ag_nt_ring_chunk" : "ag_nt_a2a";
    }

    void create(int64_t capacity_m, const std::vector<int64_t>& sizes, FTrainStream stream) {
        const std::string sdk_route = routeFor(dims_, context_.worldSize());
        FTrainAGGroupGemmConfig config{};
        context_.check(ftrainAGGroupGemmConfigInit(&config));
        config.m_dim            = static_cast<int32_t>(capacity_m);
        config.capacity_m       = static_cast<int32_t>(capacity_m);
        config.n_dim            = static_cast<int32_t>(dims_.n_dim);
        config.k_dim            = static_cast<int32_t>(dims_.k_dim);
        config.num_experts      = static_cast<int32_t>(dims_.num_experts);
        config.topk             = static_cast<int32_t>(dims_.topk);
        config.rank_m_sizes     = sizes.data();
        config.num_rank_m_sizes = static_cast<uint32_t>(sizes.size());
        config.route            = sdk_route.c_str();
        auto collective         = context_.createCollective(device_);
        context_.check(
            runNative(device_, [&] { return ftrainAGGroupGemmCreate(&op_, collective.get(), &config, stream); }));
        capacity_m_   = capacity_m;
        rank_m_sizes_ = sizes;
    }

    void destroy() {
        if (!op_) { return; }
        HipDeviceGuard guard(device_);
        context_.check(ftrainAGGroupGemmDestroy(op_));
        op_              = nullptr;
        cached_bindings_ = {};
    }

    MoeContext context_;
    int64_t capacity_m_ = 0;
    MoeDims dims_;
    FTrainDeviceId device_ = 0;
    std::vector<int64_t> rank_m_sizes_;
    uint64_t gather_version_ = 0;
    std::mutex mutex_;
    std::array<at::Tensor, 2> cached_bindings_{};
    FTrainAGGroupGemm op_ = nullptr;
};

class GroupGemmCombineRS final {
  public:
    GroupGemmCombineRS(const MoeContext& context, const MoeDims& dims, FTrainDeviceId device, int64_t capacity_m,
                       FTrainStream stream)
        : context_(context), dims_(dims), device_(device) {
        create(capacity_m, balanced(capacity_m, context_.worldSize()), stream);
    }

    // A call holds it from its first collective to its last SDK call: one thread at a time.
    std::mutex& mutex() { return mutex_; }

    // A gathered tensor is new on every call, so its own version and even its address can repeat.
    uint64_t freshVersion() { return ++gather_version_; }

    // The SDK calls of one call, under mutex(): sizes and m_dim are this call's tokens over the whole group,
    // required_m is the capacity it asks for, and tensors are input, weight, routing, expert weight and output.
    void forward(const std::vector<int64_t>& sizes, int64_t m_dim, int64_t required_m,
                 const std::array<FTrainMoeTensor, 5>& tensors, FTrainStream stream) {
        if (required_m > capacity_m_) {
            context_.quiesce(device_);
            destroy();
            create(required_m, balanced(required_m, context_.worldSize()), stream);
        }
        if (sizes != rank_m_sizes_) {
            context_.check(runNative(device_, [&] {
                return ftrainMoEReduceRSSetRankMSizes(op_, static_cast<int32_t>(m_dim), sizes.data(),
                                                      static_cast<uint32_t>(sizes.size()));
            }));
            rank_m_sizes_ = sizes;
        }
        context_.check(runNative(device_, [&] {
            return ftrainMoEReduceRSExecute(op_, tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], stream);
        }));
    }

    // The SDK takes a tensor for the one it prepared data for when identity, address and version match, and a freed
    // tensor hands all three to a later one: the tensors of the last call stay alive here.
    void keepAlive(const at::Tensor& weight, const at::Tensor& routing, const at::Tensor& expert_weight) {
        cached_bindings_ = {weight, routing, expert_weight};
    }

  private:
    void create(int64_t capacity_m, const std::vector<int64_t>& sizes, FTrainStream stream) {
        const std::string sdk_route = dims_.weight_layout == FTRAIN_MOE_WEIGHT_LAYOUT_EKN ? "rs_nn" : "rs_nt";
        FTrainMoEReduceRSConfig config{};
        context_.check(ftrainMoEReduceRSConfigInit(&config));
        config.m_dim            = static_cast<int32_t>(capacity_m);
        config.capacity_m       = static_cast<int32_t>(capacity_m);
        config.n_dim            = static_cast<int32_t>(dims_.n_dim);
        config.k_dim            = static_cast<int32_t>(dims_.k_dim);
        config.num_experts      = static_cast<int32_t>(dims_.num_experts);
        config.topk             = static_cast<int32_t>(dims_.topk);
        config.rank_m_sizes     = sizes.data();
        config.num_rank_m_sizes = static_cast<uint32_t>(sizes.size());
        config.route            = sdk_route.c_str();
        config.n_chunks         = 0;
        auto collective         = context_.createCollective(device_);
        context_.check(
            runNative(device_, [&] { return ftrainMoEReduceRSCreate(&op_, collective.get(), &config, stream); }));
        capacity_m_   = capacity_m;
        rank_m_sizes_ = sizes;
    }

    void destroy() {
        if (!op_) { return; }
        HipDeviceGuard guard(device_);
        context_.check(ftrainMoEReduceRSDestroy(op_));
        op_              = nullptr;
        cached_bindings_ = {};
    }

    MoeContext context_;
    int64_t capacity_m_ = 0;
    MoeDims dims_;
    FTrainDeviceId device_ = 0;
    std::vector<int64_t> rank_m_sizes_;
    uint64_t gather_version_ = 0;
    std::mutex mutex_;
    std::array<at::Tensor, 3> cached_bindings_{};
    FTrainMoEReduceRS op_ = nullptr;
};

at::Tensor agGroupGemm(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& routing,
                       py::object etp_group, const std::optional<int64_t>& capacity_m,
                       const std::optional<FTrainMoEWeightLayout>& weight_layout,
                       const std::optional<FTrainMoEInputLayout>& input_layout,
                       const std::optional<FTrainMoEOutputLayout>& output_layout,
                       const std::optional<std::vector<int64_t>>& rank_m_sizes, const std::optional<at::Tensor>& out,
                       std::optional<c10::Stream> stream) {
    MoeContext context(std::move(etp_group));
    // The operator and its buffer live on the device of input, whatever the calling thread's current device is.
    const at::Device device = input.device();
    if (!device.is_cuda()) { throw py::value_error("input must be on cuda"); }
    if (input_layout == FTRAIN_MOE_INPUT_LAYOUT_KM) {
        throw py::value_error("a KM input (a [K, rows] tensor) is not supported; pass an MK input, [rows, K]");
    }
    if (output_layout == FTRAIN_MOE_OUTPUT_LAYOUT_NM) {
        throw py::value_error("an NM output (an [N, rows] tensor) is not supported");
    }
    if (input.dim() != 2) { throw py::value_error("input must be a 2-D tensor"); }
    if (weight.dim() != 3) { throw py::value_error("weight must be a 3-D tensor"); }
    if (routing.dim() != 2) { throw py::value_error("routing must be a 2-D tensor"); }
    // Everything that can fail on this rank alone is checked before the collective steps below.
    const int64_t rows  = checkInteger(input.size(0), "input rows");
    const int64_t k_dim = checkInteger(input.size(1), "the input width, input.shape[1]");
    if (routing.size(0) != rows) {
        throw py::value_error("routing must hold one row per input row: input has " + std::to_string(rows) +
                              " rows and routing has " + std::to_string(routing.size(0)));
    }
    if (rows == k_dim && !input_layout) {
        throw py::value_error(
            "a square input needs input_layout: InputLayout.MK for [rows,K] or InputLayout.KM for [K,rows]");
    }
    MoeDims dims = weightDims(weight, k_dim, weight_layout);
    dims.topk    = checkInteger(routing.size(1), "topk, routing.shape[1]");
    if (dims.topk > dims.num_experts) { throw py::value_error("topk must not exceed num_experts"); }
    const std::vector<int64_t> sizes = tokenCounts(rows, "input", rank_m_sizes, context.rank(), context.worldSize());
    const int64_t m_dim              = checkInteger(std::accumulate(sizes.begin(), sizes.end(), int64_t{0}), "M");
    std::vector<at::Tensor> values;
    values.push_back(checkTensor(input, "input", {rows, k_dim}, {at::kBFloat16}, device));
    values.push_back(checkTensor(weight, "weight", weight.sizes(), {at::kBFloat16}, device));
    values.push_back(checkTensor(routing, "routing", {rows, dims.topk}, {at::kInt, at::kLong}, device));
    checkNoGrad(values);
    at::Tensor output =
        out ? *out
            : at::empty({m_dim * dims.topk, dims.n_dim}, at::TensorOptions().dtype(at::kBFloat16).device(device));
    if (out) {
        if (m_dim * dims.topk == dims.n_dim && !output_layout) {
            throw py::value_error(
                "a square out needs output_layout: OutputLayout.MN for [rows,N] or OutputLayout.NM for [N,rows]");
        }
        checkOutput(output, {m_dim * dims.topk, dims.n_dim}, values, device);
    }
    const c10::Stream selected = selectStream(stream, device);
    const int64_t required_m   = std::max(m_dim, capacity_m ? checkInteger(*capacity_m, "capacity_m") : 0);
    AGGroupGemm& group_gemm =
        operators<AGGroupGemm>().get(OperatorKey{context.processGroup(), device.index(), dims}, [&] {
            return std::make_unique<AGGroupGemm>(context, dims, device.index(), required_m,
                                                 nativeStream(c10::cuda::getCurrentCUDAStream(device.index())));
        });
    OperatorLock lock(group_gemm.mutex());
    HipStreamGuard stream_guard{c10::cuda::CUDAStream(selected)};
    const at::Tensor local = routing.to(at::kCPU);
    checkTokenCounts(context, sizes);
    const at::Tensor group = gatherGroupRows(context, local, sizes);
    checkRouting(group, dims.num_experts);
    const at::Tensor ids = toDevice(group, device);
    const std::array<Binding, 4> bindings{
        {{input, 0}, {weight, tensorVersion(weight)}, {ids, group_gemm.freshVersion()}, {output, 0}}
    };
    const DescribedTensors<4> described(bindings, selected);
    group_gemm.forward(sizes, m_dim, required_m, described.native, nativeStream(c10::cuda::CUDAStream(selected)));
    if (!output.is_inference()) { output.unsafeGetTensorImpl()->bump_version(); }
    group_gemm.keepAlive(weight, ids);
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
    MoeContext context(std::move(etp_group));
    // The operator and its buffer live on the device of input, whatever the calling thread's current device is.
    const at::Device device = input.device();
    if (!device.is_cuda()) { throw py::value_error("input must be on cuda"); }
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
    // Everything that can fail on this rank alone is checked before the collective steps below.
    const int64_t rows  = checkInteger(routing.size(0), "routing rows");
    const int64_t k_dim = checkInteger(input.size(1), "the input width, input.shape[1]");
    MoeDims dims        = weightDims(weight, k_dim, weight_layout);
    dims.topk           = checkInteger(routing.size(1), "topk, routing.shape[1]");
    if (dims.topk > dims.num_experts) { throw py::value_error("topk must not exceed num_experts"); }
    const std::vector<int64_t> sizes = tokenCounts(rows, "routing", rank_m_sizes, context.rank(), context.worldSize());
    const int64_t m_dim              = checkInteger(std::accumulate(sizes.begin(), sizes.end(), int64_t{0}), "M");
    if (m_dim * dims.topk == k_dim && !input_layout) {
        throw py::value_error(
            "a square input needs input_layout: InputLayout.MK for [rows,K] or InputLayout.KM for [K,rows]");
    }
    std::vector<at::Tensor> values;
    values.push_back(checkTensor(input, "input", {m_dim * dims.topk, k_dim}, {at::kBFloat16}, device));
    values.push_back(checkTensor(weight, "weight", weight.sizes(), {at::kBFloat16}, device));
    values.push_back(checkTensor(routing, "routing", {rows, dims.topk}, {at::kInt, at::kLong}, device));
    values.push_back(checkTensor(expert_weight, "expert_weight", {rows, dims.topk}, {at::kBFloat16}, device));
    checkNoGrad(values);
    at::Tensor output =
        out ? *out : at::empty({rows, dims.n_dim}, at::TensorOptions().dtype(at::kBFloat16).device(device));
    if (out) {
        if (rows == dims.n_dim && !output_layout) {
            throw py::value_error(
                "a square out needs output_layout: OutputLayout.MN for [rows,N] or OutputLayout.NM for [N,rows]");
        }
        checkOutput(output, {rows, dims.n_dim}, values, device);
    }
    const c10::Stream selected = selectStream(stream, device);
    const int64_t required_m   = std::max(m_dim, capacity_m ? checkInteger(*capacity_m, "capacity_m") : 0);
    GroupGemmCombineRS& reduce =
        operators<GroupGemmCombineRS>().get(OperatorKey{context.processGroup(), device.index(), dims}, [&] {
            return std::make_unique<GroupGemmCombineRS>(context, dims, device.index(), required_m,
                                                        nativeStream(c10::cuda::getCurrentCUDAStream(device.index())));
        });
    OperatorLock lock(reduce.mutex());
    HipStreamGuard stream_guard{c10::cuda::CUDAStream(selected)};
    const at::Tensor local_ids     = routing.to(at::kCPU);
    const at::Tensor local_weights = expert_weight.to(at::kCPU);
    checkTokenCounts(context, sizes);
    const at::Tensor group_ids     = gatherGroupRows(context, local_ids, sizes);
    const at::Tensor group_weights = gatherGroupRows(context, local_weights, sizes);
    checkRouting(group_ids, dims.num_experts);
    const at::Tensor ids     = toDevice(group_ids, device);
    const at::Tensor weights = toDevice(group_weights, device);
    const std::array<Binding, 5> bindings{
        {{input, 0},
         {weight, tensorVersion(weight)},
         {ids, reduce.freshVersion()},
         {weights, reduce.freshVersion()},
         {output, 0}}
    };
    const DescribedTensors<5> described(bindings, selected);
    reduce.forward(sizes, m_dim, required_m, described.native, nativeStream(c10::cuda::CUDAStream(selected)));
    if (!output.is_inference()) { output.unsafeGetTensorImpl()->bump_version(); }
    reduce.keepAlive(weight, ids, weights);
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
            "or a square activation. etp_group is the default process group when omitted. The calls on one ETP group "
            "share a buffer on the device of input; capacity_m is its initial token capacity, taken from the first "
            "call when omitted, and it grows when a call exceeds it.");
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
            "or a square activation. etp_group is the default process group when omitted. The calls on one ETP group "
            "share a buffer on the device of input; capacity_m is its initial token capacity, taken from the first "
            "call when omitted, and it grows when a call exceeds it.");
}
