// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <das_train_ops/das_train_ops.h>

#include <pybind11/native_enum.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <c10/hip/HIPStream.h>
#include <torch/extension.h>

namespace py = pybind11;

namespace {

constexpr int64_t kInt32Max = 2147483647;

constexpr const char* kInputKM  = "a KM input (a [K, rows] tensor) is not supported; pass an MK input, [rows, K]";
constexpr const char* kOutputNM = "an NM output (an [N, rows] tensor) is not supported";
constexpr const char* kCreateDoc =
    "Collective on every rank: allocates the buffer on the current device.\n\n"
    "capacity_m bounds the token count of the whole group and grows when a call exceeds it. This rank computes "
    "num_local_experts experts starting at first_local_expert, all of them by default.";
constexpr const char* kAGForwardDoc =
    "Collective on every rank: a changed M updates the partition, a larger M grows the buffer.\n\n"
    "input is this rank's tokens [rows,K] and routing is its [rows,topk] expert ids, -1 for a dropped choice. "
    "Returns [M*topk,N] whose row t*topk+c is token t's c-th choice, t counted over the whole group in rank "
    "order. rank_m_sizes lists each rank's token count, the same on every rank; omitted means an equal count "
    "on every rank.";
constexpr const char* kRSForwardDoc =
    "Collective on every rank: a changed M updates the partition, a larger M grows the buffer.\n\n"
    "input is [M*topk,K_local] in the row order of AGDispatchGroupGemm; routing and expert_weight are this "
    "rank's [rows,topk]. Returns this rank's [rows,N].";
constexpr const char* kAGClassDoc =
    "AllGather + dispatch + grouped GEMM over the process group; EKN weights [E_local,K,N], ENK weights "
    "[E_local,N,K].";
constexpr const char* kRSClassDoc =
    "Grouped GEMM + weighted combine + ReduceScatter over the process group; EKN [E_local,K_local,N], ENK "
    "[E_local,N,K_local].";
constexpr const char* kA2ADispatchClassDoc =
    "All-to-All dispatch + grouped GEMM: a token goes to every rank that holds its expert.\n\n"
    "Group ranks r // etp_size form a position and share the num_experts // (world_size // etp_size) experts "
    "starting at that position's index. EKN weights [E_local,K,N], ENK weights [E_local,N,K].";
constexpr const char* kA2ADispatchForwardDoc =
    "Not implemented yet. Collective on every rank: input is this rank's tokens [rows,K] and routing is its "
    "[rows,topk] expert ids. Returns the received rows [rows,N], a count that depends on routing.";
constexpr const char* kA2ACombineClassDoc =
    "Grouped GEMM + weighted combine + ReduceScatter within a position + All-to-All back to the ranks that "
    "hold the tokens; EKN [E_local,K_local,N], ENK [E_local,N,K_local].";
constexpr const char* kA2ACombineForwardDoc =
    "Not implemented yet. Collective on every rank: returns this rank's [rows,N].";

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
    if (value < minimum || value > kInt32Max) {
        throw py::value_error(std::string(name) + " must be in [" + std::to_string(minimum) + ", 2147483647]");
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

DasTopsMoeTensor describe(const at::Tensor& tensor, const std::vector<int64_t>& dimensions, uint64_t version) {
    const at::ScalarType type      = tensor.scalar_type();
    const DasTopsNumericType dtype = type == at::kBFloat16 ? DASTOPS_NUMERIC_TYPE_BF16
                                     : type == at::kInt    ? DASTOPS_NUMERIC_TYPE_INT32
                                                           : DASTOPS_NUMERIC_TYPE_INT64;
    return {
        {tensor.data_ptr(), dimensions.data(), nullptr, static_cast<uint8_t>(dimensions.size()), dtype,
         DASTOPS_INDEX_TYPE_CONTINUOUS, false},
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
    if (selected.device() != device) { throw py::value_error("stream must belong to the operator's device"); }
    return selected;
}

template<typename Call>
DasTopsStatus runNative(at::Device device, Call&& call) {
    py::gil_scoped_release release;
    HipDeviceGuard guard(device.index());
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

    std::array<DasTopsMoeTensor, Count> native{};

  private:
    std::array<std::vector<int64_t>, Count> dimensions_{};
};

// Dimension order of a tensor, outermost first: E experts, M tokens, K input features, N output features.
enum class DasTopsTensorLayout { EKN, ENK, MK, KM, MN, NM };

std::string layoutName(DasTopsTensorLayout layout) {
    switch (layout) {
        case DasTopsTensorLayout::EKN: return "EKN";
        case DasTopsTensorLayout::ENK: return "ENK";
        case DasTopsTensorLayout::MK: return "MK";
        case DasTopsTensorLayout::KM: return "KM";
        case DasTopsTensorLayout::MN: return "MN";
        case DasTopsTensorLayout::NM: return "NM";
    }
    return "";
}

void checkLayout(const std::optional<DasTopsTensorLayout>& layout, const char* name, DasTopsTensorLayout first,
                 DasTopsTensorLayout second) {
    if (layout && *layout != first && *layout != second) {
        throw py::value_error(std::string(name) + " must be TensorLayout." + layoutName(first) + " or TensorLayout." +
                              layoutName(second) + ", got TensorLayout." + layoutName(*layout));
    }
}

struct MoeDims {
    int64_t num_experts               = 0;
    int64_t topk                      = 0;
    int64_t k_dim                     = 0;
    int64_t n_dim                     = 0;
    DasTopsTensorLayout weight_layout = DasTopsTensorLayout::EKN;

    std::vector<int64_t> weightShape() const {
        return weight_layout == DasTopsTensorLayout::EKN ? std::vector<int64_t>{num_experts, k_dim, n_dim}
                                                         : std::vector<int64_t>{num_experts, n_dim, k_dim};
    }
};

MoeDims checkDims(int64_t num_experts, int64_t topk, int64_t k_dim, int64_t n_dim, DasTopsTensorLayout weight_layout) {
    checkLayout(weight_layout, "weight_layout", DasTopsTensorLayout::EKN, DasTopsTensorLayout::ENK);
    MoeDims dims;
    dims.num_experts   = checkInteger(num_experts, "num_experts");
    dims.topk          = checkInteger(topk, "topk");
    dims.k_dim         = checkInteger(k_dim, "k_dim");
    dims.n_dim         = checkInteger(n_dim, "n_dim");
    dims.weight_layout = weight_layout;
    if (dims.topk > dims.num_experts) { throw py::value_error("topk must not exceed num_experts"); }
    return dims;
}

int64_t checkLocalExperts(int64_t num_experts, const std::optional<int64_t>& num_local_experts,
                          int64_t first_local_expert) {
    checkInteger(first_local_expert, "first_local_expert", 0);
    if (!num_local_experts) {
        if (first_local_expert != 0) { throw py::value_error("first_local_expert requires num_local_experts"); }
        return num_experts;
    }
    const int64_t count = checkInteger(*num_local_experts, "num_local_experts");
    if (first_local_expert + count > num_experts) {
        throw py::value_error("first_local_expert + num_local_experts must not exceed num_experts");
    }
    if (count != num_experts) {
        notImplemented("computing part of the experts is not implemented yet; leave num_local_experts unset");
    }
    return count;
}

void checkEtpSize(int64_t etp_size, int64_t world_size, int64_t num_experts) {
    checkInteger(etp_size, "etp_size");
    if (world_size % etp_size != 0) { throw py::value_error("etp_size must divide the world size"); }
    if (num_experts % (world_size / etp_size) != 0) {
        throw py::value_error("num_experts must be divisible by the number of expert positions");
    }
}

class MoeContext final {
  public:
    explicit MoeContext(py::object process_group) : process_group_(std::move(process_group)) {
        const py::object& distributed = distributedModule();
        const bool available          = py::cast<bool>(distributed.attr("is_available")());
        const bool initialized        = py::cast<bool>(distributed.attr("is_initialized")());
        if (!available || !initialized) {
            throw std::runtime_error(
                "initialize torch.distributed with a Gloo process group before creating MoE operators");
        }
        if (py::cast<std::string>(distributed.attr("get_backend")(py::arg("group") = process_group_)) != "gloo") {
            throw py::value_error("process_group must use Gloo for CPU bootstrap metadata");
        }
        rank_       = py::cast<int64_t>(distributed.attr("get_rank")(py::arg("group") = process_group_));
        world_size_ = py::cast<int64_t>(distributed.attr("get_world_size")(py::arg("group") = process_group_));
        if (world_size_ < 2 || world_size_ > 8 || rank_ < 0 || rank_ >= world_size_) {
            throw py::value_error("MoE requires 2 to 8 participating ranks on one node");
        }
    }

    int64_t rank() const { return rank_; }
    int64_t worldSize() const { return world_size_; }

    // Every rank hands in a CPU tensor of one shape and gets all of them back, in rank order.
    std::vector<at::Tensor> gather(const at::Tensor& source) const {
        std::vector<at::Tensor> destinations;
        destinations.reserve(static_cast<size_t>(world_size_));
        for (int64_t peer = 0; peer < world_size_; ++peer) { destinations.push_back(at::empty_like(source)); }
        distributedModule().attr("all_gather")(py::cast(destinations), source, py::arg("group") = process_group_);
        return destinations;
    }

    // No rank may release buffers that a peer is still writing into.
    void quiesce(at::Device device) {
        cudaModule().attr("synchronize")(device.index());
        distributedModule().attr("barrier")(py::arg("group") = process_group_);
    }

    using CollectiveContext =
        std::unique_ptr<DasTopsCollectiveContextStruct, decltype(&dastopsCollectiveContextDestroy)>;

    CollectiveContext createCollective(at::Device device) {
        DasTopsCollectiveContext created = nullptr;
        check(dastopsCollectiveContextCreate(&created, static_cast<int32_t>(rank_), static_cast<int32_t>(world_size_),
                                             static_cast<int32_t>(device.index()), allGather, this));
        return CollectiveContext(created, dastopsCollectiveContextDestroy);
    }

    void check(DasTopsStatus status) const {
        if (status != DASTOPS_STATUS_SUCCESS) {
            throw std::runtime_error("MoE C API failed (status " + std::to_string(status) +
                                     "): " + dastopsGetLastMessage() +
                                     (callback_error_.empty() ? "" : "; bootstrap: " + callback_error_));
        }
    }

  private:
    // The bootstrap collective moves host bytes; Gloo takes them as CPU byte tensors.
    static DasTopsStatus allGather(void* state, const void* send, void* receive, uint64_t bytes) {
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
            return DASTOPS_STATUS_SUCCESS;
        }
        catch (const std::exception& error) {
            self.callback_error_ = error.what();
            return DASTOPS_STATUS_INTERNAL_ERROR;
        }
    }

    int64_t rank_       = 0;
    int64_t world_size_ = 0;
    py::object process_group_;
    std::string callback_error_;
};

at::Device currentDevice() {
    return at::Device(at::kCUDA,
                      static_cast<at::DeviceIndex>(py::cast<int64_t>(cudaModule().attr("current_device")())));
}

// The SDK and every peer run with this rank's rank_m_sizes, so the ranks must agree on the tokens held.
void checkTokenCounts(const MoeContext& context, const std::vector<int64_t>& sizes) {
    const at::TensorOptions options      = at::TensorOptions().device(at::kCPU).dtype(at::kLong);
    const at::Tensor mine                = at::full({1}, sizes[static_cast<size_t>(context.rank())], options);
    const std::vector<at::Tensor> theirs = context.gather(mine);
    for (int64_t peer = 0; peer < context.worldSize(); ++peer) {
        if (theirs[static_cast<size_t>(peer)].item<int64_t>() != sizes[static_cast<size_t>(peer)]) {
            throw py::value_error(
                "a rank holds another token count than rank_m_sizes says; pass the same " "rank_m_sizes on every rank");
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

class AGDispatchGroupGemm final {
  public:
    AGDispatchGroupGemm(py::object process_group, int64_t capacity_m, int64_t num_experts, int64_t topk, int64_t k_dim,
                        int64_t n_dim, DasTopsTensorLayout weight_layout, std::optional<int64_t> num_local_experts,
                        int64_t first_local_expert)
        : context_(std::move(process_group)), capacity_m_(checkInteger(capacity_m, "capacity_m")),
          dims_(checkDims(num_experts, topk, k_dim, n_dim, weight_layout)),
          local_experts_(checkLocalExperts(dims_.num_experts, num_local_experts, first_local_expert)) {
        if (capacity_m_ < context_.worldSize()) { throw py::value_error("capacity_m must be at least the world size"); }
        device_ = currentDevice();
        create(capacity_m_, balanced(capacity_m_, context_.worldSize()));
    }

    ~AGDispatchGroupGemm() {
        try {
            destroy();
        }
        catch (...) {
        }
    }

    int64_t capacityM() const { return capacity_m_; }

    at::Tensor forward(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& routing,
                       const std::optional<DasTopsTensorLayout>& input_layout,
                       const std::optional<DasTopsTensorLayout>& output_layout,
                       const std::optional<std::vector<int64_t>>& rank_m_sizes, std::optional<at::Tensor> out,
                       std::optional<c10::Stream> stream) {
        OperatorLock lock(mutex_);
        checkLayout(input_layout, "input_layout", DasTopsTensorLayout::MK, DasTopsTensorLayout::KM);
        checkLayout(output_layout, "output_layout", DasTopsTensorLayout::MN, DasTopsTensorLayout::NM);
        if (input_layout == DasTopsTensorLayout::KM) { throw py::value_error(kInputKM); }
        if (output_layout == DasTopsTensorLayout::NM) { throw py::value_error(kOutputNM); }
        if (input.dim() != 2) { throw py::value_error("input must be a 2-D tensor"); }
        if (weight.dim() != 3) { throw py::value_error("weight must be a 3-D tensor"); }
        if (routing.dim() != 2) { throw py::value_error("routing must be a 2-D tensor"); }
        // A [K, rows] input where [rows, K] is due.
        if (input.size(0) == dims_.k_dim && input.size(1) != dims_.k_dim) { throw py::value_error(kInputKM); }
        // Everything that can fail on this rank alone is checked before the collective steps below.
        const int64_t rows = checkInteger(input.size(0), "input rows");
        const std::vector<int64_t> sizes =
            tokenCounts(rows, "input", rank_m_sizes, context_.rank(), context_.worldSize());
        const int64_t m_dim = checkInteger(std::accumulate(sizes.begin(), sizes.end(), int64_t{0}), "M");
        std::vector<at::Tensor> values;
        values.push_back(checkTensor(input, "input", {rows, dims_.k_dim}, {at::kBFloat16}, device_));
        values.push_back(checkTensor(weight, "weight", dims_.weightShape(), {at::kBFloat16}, device_));
        values.push_back(checkTensor(routing, "routing", {rows, dims_.topk}, {at::kInt, at::kLong}, device_));
        checkNoGrad(values);
        at::Tensor output;
        if (out) { output = checkOutput(*out, {m_dim * dims_.topk, dims_.n_dim}, values, device_); }
        const c10::Stream selected = selectStream(stream, device_);
        const auto handle          = reinterpret_cast<DasTopsStream>(c10::cuda::CUDAStream(selected).stream());
        HipStreamGuard stream_guard{c10::cuda::CUDAStream(selected)};
        const at::Tensor local = routing.to(at::kCPU);
        checkTokenCounts(context_, sizes);
        const at::Tensor group = gatherGroupRows(context_, local, sizes);
        checkRouting(group, dims_.num_experts);
        const at::Tensor ids = toDevice(group, device_);
        if (m_dim > capacity_m_) {
            context_.quiesce(device_);
            destroy();
            create(m_dim, sizes);
        } else if (sizes != rank_m_sizes_) {
            context_.check(runNative(device_, [&] {
                return dastopsAGGroupGemmSetRankMSizes(op_, static_cast<int32_t>(m_dim), sizes.data(),
                                                       static_cast<uint32_t>(sizes.size()));
            }));
            rank_m_sizes_ = sizes;
        }
        if (!out) {
            output =
                at::empty({m_dim * dims_.topk, dims_.n_dim}, at::TensorOptions().dtype(at::kBFloat16).device(device_));
        }
        const std::array<Binding, 4> bindings{
            {{input, 0}, {weight, tensorVersion(weight)}, {ids, ++gather_version_}, {output, 0}}
        };
        const DescribedTensors described(bindings, selected);
        const DasTopsStatus status = runNative(device_, [&] {
            return dastopsAGGroupGemmExecute(op_, described.native[0], described.native[1], described.native[2],
                                             described.native[3], handle);
        });
        context_.check(status);
        if (!output.is_inference()) { output.unsafeGetTensorImpl()->bump_version(); }
        cached_bindings_ = {weight, ids};
        return output;
    }

  private:
    // Every AG route of the existing SDK takes operator topk == 1, and the NT chunk routes need 8 ranks.
    static std::string routeFor(const MoeDims& dims, int64_t world_size) {
        if (dims.weight_layout == DasTopsTensorLayout::EKN) { return "ag_nn_ring_chunk"; }
        return world_size == 8 ? "ag_nt_ring_chunk" : "ag_nt_a2a";
    }

    void create(int64_t capacity_m, const std::vector<int64_t>& sizes) {
        const auto handle = reinterpret_cast<DasTopsStream>(c10::cuda::getCurrentCUDAStream(device_.index()).stream());
        const std::string sdk_route = routeFor(dims_, context_.worldSize());
        DasTopsAGGroupGemmConfig config{};
        context_.check(dastopsAGGroupGemmConfigInit(&config));
        config.m_dim            = static_cast<int32_t>(capacity_m);
        config.capacity_m       = static_cast<int32_t>(capacity_m);
        config.n_dim            = static_cast<int32_t>(dims_.n_dim);
        config.k_dim            = static_cast<int32_t>(dims_.k_dim);
        config.num_experts      = static_cast<int32_t>(local_experts_);
        config.topk             = static_cast<int32_t>(dims_.topk);
        config.rank_m_sizes     = sizes.data();
        config.num_rank_m_sizes = static_cast<uint32_t>(sizes.size());
        config.route            = sdk_route.c_str();
        auto collective         = context_.createCollective(device_);
        context_.check(
            runNative(device_, [&] { return dastopsAGGroupGemmCreate(&op_, collective.get(), &config, handle); }));
        capacity_m_   = capacity_m;
        rank_m_sizes_ = sizes;
    }

    void destroy() {
        if (!op_) { return; }
        HipDeviceGuard guard(device_.index());
        context_.check(dastopsAGGroupGemmDestroy(op_));
        op_              = nullptr;
        cached_bindings_ = {};
    }

    MoeContext context_;
    int64_t capacity_m_ = 0;
    MoeDims dims_;
    int64_t local_experts_ = 0;
    at::Device device_{at::kCUDA, 0};
    std::vector<int64_t> rank_m_sizes_;
    // A gathered tensor is new on every call, so its own version and even its address can repeat.
    uint64_t gather_version_ = 0;
    std::mutex mutex_;
    std::array<at::Tensor, 2> cached_bindings_{};
    DasTopsAGGroupGemm op_ = nullptr;
};

class GroupGemmCombineRS final {
  public:
    GroupGemmCombineRS(py::object process_group, int64_t capacity_m, int64_t num_experts, int64_t topk, int64_t k_dim,
                       int64_t n_dim, DasTopsTensorLayout weight_layout, std::optional<int64_t> num_local_experts,
                       int64_t first_local_expert)
        : context_(std::move(process_group)), capacity_m_(checkInteger(capacity_m, "capacity_m")),
          dims_(checkDims(num_experts, topk, k_dim, n_dim, weight_layout)),
          local_experts_(checkLocalExperts(dims_.num_experts, num_local_experts, first_local_expert)) {
        if (capacity_m_ < context_.worldSize()) { throw py::value_error("capacity_m must be at least the world size"); }
        device_ = currentDevice();
        create(capacity_m_, balanced(capacity_m_, context_.worldSize()));
    }

    ~GroupGemmCombineRS() {
        try {
            destroy();
        }
        catch (...) {
        }
    }

    int64_t capacityM() const { return capacity_m_; }

    at::Tensor forward(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& routing,
                       const at::Tensor& expert_weight, const std::optional<DasTopsTensorLayout>& input_layout,
                       const std::optional<DasTopsTensorLayout>& output_layout,
                       const std::optional<std::vector<int64_t>>& rank_m_sizes, std::optional<at::Tensor> out,
                       std::optional<c10::Stream> stream) {
        OperatorLock lock(mutex_);
        checkLayout(input_layout, "input_layout", DasTopsTensorLayout::MK, DasTopsTensorLayout::KM);
        checkLayout(output_layout, "output_layout", DasTopsTensorLayout::MN, DasTopsTensorLayout::NM);
        if (input_layout == DasTopsTensorLayout::KM) { throw py::value_error(kInputKM); }
        if (output_layout == DasTopsTensorLayout::NM) { throw py::value_error(kOutputNM); }
        if (input.dim() != 2) { throw py::value_error("input must be a 2-D tensor"); }
        if (weight.dim() != 3) { throw py::value_error("weight must be a 3-D tensor"); }
        if (routing.dim() != 2) { throw py::value_error("routing must be a 2-D tensor"); }
        if (expert_weight.dim() != 2) { throw py::value_error("expert_weight must be a 2-D tensor"); }
        // A [K, rows] input where [rows, K] is due.
        if (input.size(0) == dims_.k_dim && input.size(1) != dims_.k_dim) { throw py::value_error(kInputKM); }
        // Everything that can fail on this rank alone is checked before the collective steps below.
        const int64_t rows = checkInteger(routing.size(0), "routing rows");
        const std::vector<int64_t> sizes =
            tokenCounts(rows, "routing", rank_m_sizes, context_.rank(), context_.worldSize());
        const int64_t m_dim = checkInteger(std::accumulate(sizes.begin(), sizes.end(), int64_t{0}), "M");
        std::vector<at::Tensor> values;
        values.push_back(checkTensor(input, "input", {m_dim * dims_.topk, dims_.k_dim}, {at::kBFloat16}, device_));
        values.push_back(checkTensor(weight, "weight", dims_.weightShape(), {at::kBFloat16}, device_));
        values.push_back(checkTensor(routing, "routing", {rows, dims_.topk}, {at::kInt, at::kLong}, device_));
        values.push_back(checkTensor(expert_weight, "expert_weight", {rows, dims_.topk}, {at::kBFloat16}, device_));
        checkNoGrad(values);
        at::Tensor output;
        if (out) { output = checkOutput(*out, {rows, dims_.n_dim}, values, device_); }
        const c10::Stream selected = selectStream(stream, device_);
        const auto handle          = reinterpret_cast<DasTopsStream>(c10::cuda::CUDAStream(selected).stream());
        HipStreamGuard stream_guard{c10::cuda::CUDAStream(selected)};
        const at::Tensor local_ids     = routing.to(at::kCPU);
        const at::Tensor local_weights = expert_weight.to(at::kCPU);
        checkTokenCounts(context_, sizes);
        const at::Tensor group_ids     = gatherGroupRows(context_, local_ids, sizes);
        const at::Tensor group_weights = gatherGroupRows(context_, local_weights, sizes);
        checkRouting(group_ids, dims_.num_experts);
        const at::Tensor ids     = toDevice(group_ids, device_);
        const at::Tensor weights = toDevice(group_weights, device_);
        if (m_dim > capacity_m_) {
            context_.quiesce(device_);
            destroy();
            create(m_dim, sizes);
        } else if (sizes != rank_m_sizes_) {
            context_.check(runNative(device_, [&] {
                return dastopsMoEReduceRSSetRankMSizes(op_, static_cast<int32_t>(m_dim), sizes.data(),
                                                       static_cast<uint32_t>(sizes.size()));
            }));
            rank_m_sizes_ = sizes;
        }
        if (!out) { output = at::empty({rows, dims_.n_dim}, at::TensorOptions().dtype(at::kBFloat16).device(device_)); }
        const std::array<Binding, 5> bindings{
            {{input, 0},
             {weight, tensorVersion(weight)},
             {ids, ++gather_version_},
             {weights, ++gather_version_},
             {output, 0}}
        };
        const DescribedTensors described(bindings, selected);
        const DasTopsStatus status = runNative(device_, [&] {
            return dastopsMoEReduceRSExecute(op_, described.native[0], described.native[1], described.native[2],
                                             described.native[3], described.native[4], handle);
        });
        context_.check(status);
        if (!output.is_inference()) { output.unsafeGetTensorImpl()->bump_version(); }
        cached_bindings_ = {weight, ids, weights};
        return output;
    }

  private:
    void create(int64_t capacity_m, const std::vector<int64_t>& sizes) {
        const auto handle = reinterpret_cast<DasTopsStream>(c10::cuda::getCurrentCUDAStream(device_.index()).stream());
        const std::string sdk_route = dims_.weight_layout == DasTopsTensorLayout::EKN ? "rs_nn" : "rs_nt";
        DasTopsMoEReduceRSConfig config{};
        context_.check(dastopsMoEReduceRSConfigInit(&config));
        config.m_dim            = static_cast<int32_t>(capacity_m);
        config.capacity_m       = static_cast<int32_t>(capacity_m);
        config.n_dim            = static_cast<int32_t>(dims_.n_dim);
        config.k_dim            = static_cast<int32_t>(dims_.k_dim);
        config.num_experts      = static_cast<int32_t>(local_experts_);
        config.topk             = static_cast<int32_t>(dims_.topk);
        config.rank_m_sizes     = sizes.data();
        config.num_rank_m_sizes = static_cast<uint32_t>(sizes.size());
        config.route            = sdk_route.c_str();
        config.n_chunks         = 0;
        auto collective         = context_.createCollective(device_);
        context_.check(
            runNative(device_, [&] { return dastopsMoEReduceRSCreate(&op_, collective.get(), &config, handle); }));
        capacity_m_   = capacity_m;
        rank_m_sizes_ = sizes;
    }

    void destroy() {
        if (!op_) { return; }
        HipDeviceGuard guard(device_.index());
        context_.check(dastopsMoEReduceRSDestroy(op_));
        op_              = nullptr;
        cached_bindings_ = {};
    }

    MoeContext context_;
    int64_t capacity_m_ = 0;
    MoeDims dims_;
    int64_t local_experts_ = 0;
    at::Device device_{at::kCUDA, 0};
    std::vector<int64_t> rank_m_sizes_;
    uint64_t gather_version_ = 0;
    std::mutex mutex_;
    std::array<at::Tensor, 3> cached_bindings_{};
    DasTopsMoEReduceRS op_ = nullptr;
};

class A2ADispatchGroupGemm final {
  public:
    A2ADispatchGroupGemm(py::object process_group, int64_t capacity_m, int64_t etp_size, int64_t num_experts,
                         int64_t topk, int64_t k_dim, int64_t n_dim, DasTopsTensorLayout weight_layout)
        : context_(std::move(process_group)), capacity_m_(checkInteger(capacity_m, "capacity_m")) {
        const int64_t experts = checkDims(num_experts, topk, k_dim, n_dim, weight_layout).num_experts;
        checkEtpSize(etp_size, context_.worldSize(), experts);
    }

    int64_t capacityM() const { return capacity_m_; }

    at::Tensor forward(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::optional<at::Tensor>,
                       std::optional<c10::Stream>) {
        notImplemented("A2ADispatchGroupGemm is not implemented yet");
    }

  private:
    MoeContext context_;
    int64_t capacity_m_ = 0;
};

class GroupGemmCombineRSA2A final {
  public:
    GroupGemmCombineRSA2A(py::object process_group, int64_t capacity_m, int64_t etp_size, int64_t num_experts,
                          int64_t topk, int64_t k_dim, int64_t n_dim, DasTopsTensorLayout weight_layout)
        : context_(std::move(process_group)), capacity_m_(checkInteger(capacity_m, "capacity_m")) {
        const int64_t experts = checkDims(num_experts, topk, k_dim, n_dim, weight_layout).num_experts;
        checkEtpSize(etp_size, context_.worldSize(), experts);
    }

    int64_t capacityM() const { return capacity_m_; }

    at::Tensor forward(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                       std::optional<at::Tensor>, std::optional<c10::Stream>) {
        notImplemented("GroupGemmCombineRSA2A is not implemented yet");
    }

  private:
    MoeContext context_;
    int64_t capacity_m_ = 0;
};

template<typename Operator, typename Function, typename... Extra>
void bindForward(py::class_<Operator>& cls, Function function, const Extra&... extra) {
    cls.def("forward", function, extra...);
    cls.def("__call__", function, extra...);
}

template<typename Operator>
void bindAGRSOperator(py::class_<Operator>& cls) {
    cls.def(py::init<py::object, int64_t, int64_t, int64_t, int64_t, int64_t, DasTopsTensorLayout,
                     std::optional<int64_t>, int64_t>(),
            py::kw_only(), py::arg("process_group") = py::none(), py::arg("capacity_m"), py::arg("num_experts"),
            py::arg("topk"), py::arg("k_dim"), py::arg("n_dim"), py::arg("weight_layout"),
            py::arg("num_local_experts") = py::none(), py::arg("first_local_expert") = int64_t(0), kCreateDoc)
        .def_property_readonly("capacity_m", &Operator::capacityM);
}

template<typename Operator>
void bindA2AOperator(py::class_<Operator>& cls) {
    cls.def(py::init<py::object, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, DasTopsTensorLayout>(),
            py::kw_only(), py::arg("process_group") = py::none(), py::arg("capacity_m"), py::arg("etp_size"),
            py::arg("num_experts"), py::arg("topk"), py::arg("k_dim"), py::arg("n_dim"), py::arg("weight_layout"))
        .def_property_readonly("capacity_m", &Operator::capacityM);
}

}  // namespace

void bindMoe(py::module_& module) {
    py::native_enum<DasTopsTensorLayout>(module, "TensorLayout", "enum.Enum",
                                         "Dimension order of a tensor, outermost first.")
        .value("EKN", DasTopsTensorLayout::EKN)
        .value("ENK", DasTopsTensorLayout::ENK)
        .value("MK", DasTopsTensorLayout::MK)
        .value("KM", DasTopsTensorLayout::KM)
        .value("MN", DasTopsTensorLayout::MN)
        .value("NM", DasTopsTensorLayout::NM)
        .finalize();
    py::class_<AGDispatchGroupGemm> ag(module, "AGDispatchGroupGemm", kAGClassDoc);
    py::class_<GroupGemmCombineRS> rs(module, "GroupGemmCombineRS", kRSClassDoc);
    py::class_<A2ADispatchGroupGemm> a2a(module, "A2ADispatchGroupGemm", kA2ADispatchClassDoc);
    py::class_<GroupGemmCombineRSA2A> a2a_rs(module, "GroupGemmCombineRSA2A", kA2ACombineClassDoc);
    bindAGRSOperator(ag);
    bindAGRSOperator(rs);
    bindA2AOperator(a2a);
    bindA2AOperator(a2a_rs);
    bindForward(ag, &AGDispatchGroupGemm::forward, py::arg("input"), py::arg("weight"), py::arg("routing"),
                py::kw_only(), py::arg("input_layout") = py::none(), py::arg("output_layout") = py::none(),
                py::arg("rank_m_sizes") = py::none(), py::arg("out") = py::none(), py::arg("stream") = py::none(),
                kAGForwardDoc);
    bindForward(rs, &GroupGemmCombineRS::forward, py::arg("input"), py::arg("weight"), py::arg("routing"),
                py::arg("expert_weight"), py::kw_only(), py::arg("input_layout") = py::none(),
                py::arg("output_layout") = py::none(), py::arg("rank_m_sizes") = py::none(),
                py::arg("out") = py::none(), py::arg("stream") = py::none(), kRSForwardDoc);
    bindForward(a2a, &A2ADispatchGroupGemm::forward, py::arg("input"), py::arg("weight"), py::arg("routing"),
                py::kw_only(), py::arg("out") = py::none(), py::arg("stream") = py::none(), kA2ADispatchForwardDoc);
    bindForward(a2a_rs, &GroupGemmCombineRSA2A::forward, py::arg("input"), py::arg("weight"), py::arg("routing"),
                py::arg("expert_weight"), py::kw_only(), py::arg("out") = py::none(), py::arg("stream") = py::none(),
                kA2ACombineForwardDoc);
}
