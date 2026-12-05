// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include <das_train_ops/das_train_ops.h>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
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

// Keeps an imported module alive for the process lifetime: static destruction can run after the
// interpreter is gone.
template <typename Make>
const py::object& imported(Make make) {
    static const py::object* const module = new py::object(make());
    return *module;
}

const py::object& torchModule() { return imported([] { return py::module_::import("torch"); }); }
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
        if (!lock_.owns_lock()) {
            throw std::runtime_error("concurrent access to one MoE operator is not supported");
        }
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

std::vector<int64_t> partition(int64_t m_dim, const std::optional<std::vector<int64_t>>& sizes, int64_t world_size) {
    if (!sizes) {
        if (m_dim % world_size != 0) { throw py::value_error("uniform M must be divisible by world_size"); }
        return std::vector<int64_t>(static_cast<size_t>(world_size), m_dim / world_size);
    }
    std::vector<int64_t> result;
    int64_t total = 0;
    for (const int64_t size : *sizes) {
        result.push_back(checkInteger(size, "rank_m_sizes entry"));
        total += size;
    }
    if (result.size() != static_cast<size_t>(world_size) || total != m_dim) {
        throw py::value_error("rank_m_sizes must contain world_size positive entries summing to M");
    }
    return result;
}

std::string shapeString(at::IntArrayRef shape) {
    std::string result = "(";
    for (size_t index = 0; index < shape.size(); ++index) {
        result += (index == 0 ? "" : ", ") + std::to_string(shape[index]);
    }
    return result + (shape.size() == 1 ? ",)" : ")");
}

DasTopsMoeTensor describe(const at::Tensor& tensor, const std::vector<int64_t>& dimensions, uint64_t version) {
    const at::ScalarType type = tensor.scalar_type();
    const DasTopsNumericType dtype = type == at::kBFloat16 ? DASTOPS_NUMERIC_TYPE_BF16
                                          : type == at::kInt    ? DASTOPS_NUMERIC_TYPE_INT32
                                                                : DASTOPS_NUMERIC_TYPE_INT64;
    return {
        {tensor.data_ptr(), dimensions.data(), nullptr, static_cast<uint8_t>(dimensions.size()), dtype,
         DASTOPS_INDEX_TYPE_CONTINUOUS, false},
        reinterpret_cast<const void*>(tensor.unsafeGetTensorImpl()),
        version};
}

at::Device resolveDevice(const py::object& device) {
    at::Device resolved = at::Device(at::kCUDA, c10::cuda::current_device());
    if (!device.is_none()) { resolved = py::cast<at::Device>(torchModule().attr("device")(device)); }
    if (resolved.type() != at::kCUDA) { throw py::value_error("device must be a CUDA/HIP device"); }
    if (resolved.index() < 0) { return at::Device(at::kCUDA, c10::cuda::current_device()); }
    return resolved;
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

uint64_t tensorVersion(const at::Tensor& tensor, std::optional<int64_t> explicit_version, const char* name) {
    if (!explicit_version) {
        if (tensor.is_inference()) {
            throw py::value_error(std::string(name) + "_version is required for inference tensors");
        }
        return tensor.unsafeGetTensorImpl()->version_counter().current_version();
    }
    if (*explicit_version < 0) { throw py::value_error(std::string(name) + "_version must be a uint64 integer"); }
    return static_cast<uint64_t>(*explicit_version);
}

void checkNoGrad(const std::vector<at::Tensor>& values) {
    if (at::GradMode::is_enabled() &&
        std::any_of(values.begin(), values.end(), [](const at::Tensor& value) { return value.requires_grad(); })) {
        throw std::runtime_error(
            "MoE bindings are forward-only; autograd is not implemented (use torch.no_grad())");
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

template <typename Call>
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
template <size_t Count>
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

class MoeContext final {
  public:
    MoeContext(int64_t m_dim, int64_t num_experts, int64_t topk, int64_t capacity_m,
               std::optional<std::vector<int64_t>> rank_m_sizes, py::object process_group, const py::object& device)
        : process_group_(std::move(process_group)) {
        m_dim_       = checkInteger(m_dim, "m_dim");
        num_experts_ = checkInteger(num_experts, "num_experts");
        topk_        = checkInteger(topk, "topk");
        capacity_m_  = capacity_m == 0 ? m_dim_ : checkInteger(capacity_m, "capacity_m", 0);
        if (capacity_m_ < m_dim_ || topk_ > num_experts_) {
            throw py::value_error("capacity_m must be at least M and topk must not exceed num_experts");
        }
        const py::object& distributed = distributedModule();
        const bool available  = py::cast<bool>(distributed.attr("is_available")());
        const bool initialized = py::cast<bool>(distributed.attr("is_initialized")());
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
        rank_m_sizes_ = partition(m_dim_, rank_m_sizes, world_size_);
        device_       = resolveDevice(device);
    }

    int64_t mDim() const { return m_dim_; }
    int64_t numExperts() const { return num_experts_; }
    int64_t topk() const { return topk_; }
    int64_t capacityM() const { return capacity_m_; }
    int64_t rank() const { return rank_; }
    int64_t worldSize() const { return world_size_; }
    int64_t localM() const { return rank_m_sizes_[rank_]; }
    const std::vector<int64_t>& rankMSizes() const { return rank_m_sizes_; }
    at::Device device() const { return device_; }

    std::vector<int64_t> validateRankMSizes(int64_t m_dim,
                                            const std::optional<std::vector<int64_t>>& rank_m_sizes) const {
        const int64_t checked = checkInteger(m_dim, "m_dim");
        std::vector<int64_t> sizes = partition(checked, rank_m_sizes, world_size_);
        if (checked > capacity_m_) { throw py::value_error("M exceeds the operator's capacity_m"); }
        return sizes;
    }

    void adoptRankMSizes(int64_t m_dim, std::vector<int64_t> sizes) {
        m_dim_        = m_dim;
        rank_m_sizes_ = std::move(sizes);
    }

    using CollectiveContext =
        std::unique_ptr<DasTopsCollectiveContextStruct, decltype(&dastopsCollectiveContextDestroy)>;

    CollectiveContext createCollective() {
        DasTopsCollectiveContext created = nullptr;
        check(dastopsCollectiveContextCreate(&created, static_cast<int32_t>(rank_), static_cast<int32_t>(world_size_),
                                             static_cast<int32_t>(device_.index()), allGather, this));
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
            at::Tensor source =
                at::from_blob(const_cast<void*>(send), {static_cast<int64_t>(bytes)},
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

    int64_t m_dim_ = 0;
    int64_t num_experts_ = 0;
    int64_t topk_ = 0;
    int64_t capacity_m_ = 0;
    int64_t rank_ = 0;
    int64_t world_size_ = 0;
    std::vector<int64_t> rank_m_sizes_;
    at::Device device_ = at::Device(at::kCUDA, 0);
    py::object process_group_;
    std::string callback_error_;
};

class AGDispatchGroupGemm final {
  public:
    AGDispatchGroupGemm(int64_t m_dim, int64_t n_dim, int64_t k_dim, int64_t num_experts, int64_t topk,
                        int64_t capacity_m, std::string route, std::optional<std::vector<int64_t>> rank_m_sizes,
                        py::object process_group, const py::object& device)
        : context_(m_dim, num_experts, topk, capacity_m, rank_m_sizes, std::move(process_group), device),
          n_dim_(checkInteger(n_dim, "n_dim")), k_dim_(checkInteger(k_dim, "k_dim")), route_(std::move(route)),
          is_nt_(route_.rfind("ag_nt_", 0) == 0) {
        const at::Device resolved_device = context_.device();
        HipDeviceGuard guard(resolved_device.index());
        const auto stream =
            reinterpret_cast<DasTopsStream>(c10::cuda::getCurrentCUDAStream(resolved_device.index()).stream());
        auto collective = context_.createCollective();
        DasTopsAGGroupGemmConfig config{};
        context_.check(dastopsAGGroupGemmConfigInit(&config));
        config.m_dim            = static_cast<int32_t>(context_.mDim());
        config.capacity_m       = static_cast<int32_t>(context_.capacityM());
        config.n_dim            = static_cast<int32_t>(n_dim_);
        config.k_dim            = static_cast<int32_t>(k_dim_);
        config.num_experts      = static_cast<int32_t>(context_.numExperts());
        config.topk             = static_cast<int32_t>(context_.topk());
        config.rank_m_sizes     = context_.rankMSizes().data();
        config.num_rank_m_sizes = static_cast<uint32_t>(context_.rankMSizes().size());
        config.route            = route_.c_str();
        context_.check(runNative(
            resolved_device, [&] { return dastopsAGGroupGemmCreate(&op_, collective.get(), &config, stream); }));
    }

    ~AGDispatchGroupGemm() {
        try {
            destroy();
        }
        catch (...) {
        }
    }

    bool closed() const { return op_ == nullptr; }
    int64_t nDim() const { return n_dim_; }
    int64_t kDim() const { return k_dim_; }
    const std::string& route() const { return route_; }
    const MoeContext& context() const { return context_; }

    at::Tensor execute(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& routing,
                       std::optional<at::Tensor> out, std::optional<c10::Stream> stream,
                       std::optional<int64_t> weight_version, std::optional<int64_t> routing_version) {
        OperatorLock lock(mutex_);
        requireOpen();
        const at::Device device = context_.device();
        std::vector<at::Tensor> values;
        values.push_back(checkTensor(input, "input", {context_.localM(), k_dim_}, {at::kBFloat16}, device));
        values.push_back(checkTensor(weight, "weight", weightShape(), {at::kBFloat16}, device));
        values.push_back(
            checkTensor(routing, "routing", {context_.mDim(), context_.topk()}, {at::kInt, at::kLong}, device));
        checkNoGrad(values);
        const std::vector<int64_t> output_shape{context_.mDim() * context_.topk(), n_dim_};
        at::Tensor output;
        if (out) { output = checkOutput(*out, output_shape, values, device); }
        const uint64_t weight_version_value  = tensorVersion(weight, weight_version, "weight");
        const uint64_t routing_version_value = tensorVersion(routing, routing_version, "routing");
        const c10::Stream selected = selectStream(stream, device);
        const auto handle = reinterpret_cast<DasTopsStream>(c10::cuda::CUDAStream(selected).stream());
        HipStreamGuard stream_guard(c10::cuda::CUDAStream(selected));
        if (!out) { output = at::empty(output_shape, at::TensorOptions().dtype(at::kBFloat16).device(device)); }
        const std::array<Binding, 4> bindings{{{input, 0},
                                              {weight, weight_version_value},
                                              {routing, routing_version_value},
                                              {output, 0}}};
        const DescribedTensors described(bindings, selected);
        const DasTopsStatus status = runNative(device, [&] {
            return dastopsAGGroupGemmExecute(op_, described.native[0], described.native[1], described.native[2],
                                             described.native[3], handle);
        });
        context_.check(status);
        if (!output.is_inference()) { output.unsafeGetTensorImpl()->bump_version(); }
        cached_bindings_ = {weight, routing};
        return output;
    }

    void setRankMSizes(int64_t m_dim, std::optional<std::vector<int64_t>> rank_m_sizes) {
        OperatorLock lock(mutex_);
        requireOpen();
        std::vector<int64_t> sizes = context_.validateRankMSizes(m_dim, rank_m_sizes);
        context_.check(runNative(context_.device(), [&] {
            return dastopsAGGroupGemmSetRankMSizes(op_, static_cast<int32_t>(m_dim), sizes.data(),
                                                   static_cast<uint32_t>(sizes.size()));
        }));
        context_.adoptRankMSizes(m_dim, std::move(sizes));
    }

    void synchronize() {
        OperatorLock lock(mutex_);
        requireOpen();
        context_.check(runNative(context_.device(), [this] { return dastopsAGGroupGemmSynchronize(op_); }));
    }

    void close() {
        OperatorLock lock(mutex_);
        destroy();
    }

    void requireOpen() const {
        if (closed()) { throw std::runtime_error("MoE operator is closed"); }
    }

  private:
    std::vector<int64_t> weightShape() const {
        return is_nt_ ? std::vector<int64_t>{context_.numExperts(), n_dim_, k_dim_}
                      : std::vector<int64_t>{context_.numExperts(), k_dim_, n_dim_};
    }

    void destroy() {
        if (closed()) { return; }
        HipDeviceGuard guard(context_.device().index());
        context_.check(dastopsAGGroupGemmDestroy(op_));
        op_              = nullptr;
        cached_bindings_ = {};
    }

    MoeContext context_;
    int64_t n_dim_ = 0;
    int64_t k_dim_ = 0;
    std::string route_;
    bool is_nt_ = false;
    std::mutex mutex_;
    std::array<at::Tensor, 2> cached_bindings_{};
    DasTopsAGGroupGemm op_ = nullptr;
};

class GroupGemmCombineRS final {
  public:
    GroupGemmCombineRS(int64_t m_dim, int64_t n_dim, int64_t k_dim, int64_t num_experts, int64_t topk,
                       int64_t capacity_m, std::string route, std::optional<std::vector<int64_t>> rank_m_sizes,
                       py::object process_group, const py::object& device, int64_t n_chunks)
        : context_(m_dim, num_experts, topk, capacity_m, rank_m_sizes, std::move(process_group), device),
          n_dim_(checkInteger(n_dim, "n_dim")), k_dim_(checkInteger(k_dim, "k_dim")),
          n_chunks_(checkInteger(n_chunks, "n_chunks", 0)), route_(std::move(route)), is_nt_(route_ == "rs_nt") {
        const at::Device resolved_device = context_.device();
        HipDeviceGuard guard(resolved_device.index());
        const auto stream =
            reinterpret_cast<DasTopsStream>(c10::cuda::getCurrentCUDAStream(resolved_device.index()).stream());
        auto collective = context_.createCollective();
        DasTopsMoEReduceRSConfig config{};
        context_.check(dastopsMoEReduceRSConfigInit(&config));
        config.m_dim            = static_cast<int32_t>(context_.mDim());
        config.capacity_m       = static_cast<int32_t>(context_.capacityM());
        config.n_dim            = static_cast<int32_t>(n_dim_);
        config.k_dim            = static_cast<int32_t>(k_dim_);
        config.num_experts      = static_cast<int32_t>(context_.numExperts());
        config.topk             = static_cast<int32_t>(context_.topk());
        config.rank_m_sizes     = context_.rankMSizes().data();
        config.num_rank_m_sizes = static_cast<uint32_t>(context_.rankMSizes().size());
        config.route            = route_.c_str();
        config.n_chunks         = static_cast<int32_t>(n_chunks_);
        context_.check(runNative(
            resolved_device, [&] { return dastopsMoEReduceRSCreate(&op_, collective.get(), &config, stream); }));
    }

    ~GroupGemmCombineRS() {
        try {
            destroy();
        }
        catch (...) {
        }
    }

    bool closed() const { return op_ == nullptr; }
    int64_t nDim() const { return n_dim_; }
    int64_t kDim() const { return k_dim_; }
    const std::string& route() const { return route_; }
    const MoeContext& context() const { return context_; }

    at::Tensor execute(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& routing,
                       const at::Tensor& expert_weight, std::optional<at::Tensor> out,
                       std::optional<c10::Stream> stream, std::optional<int64_t> weight_version,
                       std::optional<int64_t> routing_version) {
        OperatorLock lock(mutex_);
        requireOpen();
        const at::Device device = context_.device();
        std::vector<at::Tensor> values;
        values.push_back(
            checkTensor(input, "input", {context_.mDim() * context_.topk(), k_dim_}, {at::kBFloat16}, device));
        values.push_back(checkTensor(weight, "weight", weightShape(), {at::kBFloat16}, device));
        values.push_back(
            checkTensor(routing, "routing", {context_.mDim(), context_.topk()}, {at::kInt, at::kLong}, device));
        values.push_back(checkTensor(expert_weight, "expert_weight", {context_.mDim(), context_.topk()},
                                     {at::kBFloat16}, device));
        checkNoGrad(values);
        const std::vector<int64_t> output_shape{context_.localM(), n_dim_};
        at::Tensor output;
        if (out) { output = checkOutput(*out, output_shape, values, device); }
        const uint64_t weight_version_value  = tensorVersion(weight, weight_version, "weight");
        const uint64_t routing_version_value = tensorVersion(routing, routing_version, "routing");
        const c10::Stream selected = selectStream(stream, device);
        const auto handle = reinterpret_cast<DasTopsStream>(c10::cuda::CUDAStream(selected).stream());
        HipStreamGuard stream_guard(c10::cuda::CUDAStream(selected));
        if (!out) { output = at::empty(output_shape, at::TensorOptions().dtype(at::kBFloat16).device(device)); }
        const std::array<Binding, 5> bindings{{{input, 0},
                                              {weight, weight_version_value},
                                              {routing, routing_version_value},
                                              {expert_weight, 0},
                                              {output, 0}}};
        const DescribedTensors described(bindings, selected);
        const DasTopsStatus status = runNative(device, [&] {
            return dastopsMoEReduceRSExecute(op_, described.native[0], described.native[1], described.native[2],
                                             described.native[3], described.native[4], handle);
        });
        context_.check(status);
        if (!output.is_inference()) { output.unsafeGetTensorImpl()->bump_version(); }
        cached_bindings_ = {weight, routing};
        return output;
    }

    void setRankMSizes(int64_t m_dim, std::optional<std::vector<int64_t>> rank_m_sizes) {
        OperatorLock lock(mutex_);
        requireOpen();
        std::vector<int64_t> sizes = context_.validateRankMSizes(m_dim, rank_m_sizes);
        context_.check(runNative(context_.device(), [&] {
            return dastopsMoEReduceRSSetRankMSizes(op_, static_cast<int32_t>(m_dim), sizes.data(),
                                                   static_cast<uint32_t>(sizes.size()));
        }));
        context_.adoptRankMSizes(m_dim, std::move(sizes));
    }

    void synchronize() {
        OperatorLock lock(mutex_);
        requireOpen();
        context_.check(runNative(context_.device(), [this] { return dastopsMoEReduceRSSynchronize(op_); }));
    }

    void close() {
        OperatorLock lock(mutex_);
        destroy();
    }

    void requireOpen() const {
        if (closed()) { throw std::runtime_error("MoE operator is closed"); }
    }

  private:
    std::vector<int64_t> weightShape() const {
        return is_nt_ ? std::vector<int64_t>{context_.numExperts(), n_dim_, k_dim_}
                      : std::vector<int64_t>{context_.numExperts(), k_dim_, n_dim_};
    }

    void destroy() {
        if (closed()) { return; }
        HipDeviceGuard guard(context_.device().index());
        context_.check(dastopsMoEReduceRSDestroy(op_));
        op_              = nullptr;
        cached_bindings_ = {};
    }

    MoeContext context_;
    int64_t n_dim_ = 0;
    int64_t k_dim_ = 0;
    int64_t n_chunks_ = 0;
    std::string route_;
    bool is_nt_ = false;
    std::mutex mutex_;
    std::array<at::Tensor, 2> cached_bindings_{};
    DasTopsMoEReduceRS op_ = nullptr;
};

template <typename Operator>
void bindMoeOperator(py::class_<Operator>& cls) {
    cls.def_property_readonly("closed", &Operator::closed)
        .def_property_readonly("m_dim", [](const Operator& self) { return self.context().mDim(); })
        .def_property_readonly("n_dim", &Operator::nDim)
        .def_property_readonly("k_dim", &Operator::kDim)
        .def_property_readonly("num_experts", [](const Operator& self) { return self.context().numExperts(); })
        .def_property_readonly("topk", [](const Operator& self) { return self.context().topk(); })
        .def_property_readonly("capacity_m", [](const Operator& self) { return self.context().capacityM(); })
        .def_property_readonly("rank", [](const Operator& self) { return self.context().rank(); })
        .def_property_readonly("world_size", [](const Operator& self) { return self.context().worldSize(); })
        .def_property_readonly("rank_m_sizes", [](const Operator& self) {
            const std::vector<int64_t>& sizes = self.context().rankMSizes();
            py::tuple result(sizes.size());
            for (size_t index = 0; index < sizes.size(); ++index) { result[index] = sizes[index]; }
            return result;
        })
        .def_property_readonly("device", [](const Operator& self) { return self.context().device(); })
        .def_property_readonly("route", &Operator::route)
        .def("set_rank_m_sizes", &Operator::setRankMSizes, py::arg("m_dim"), py::arg("rank_m_sizes") = py::none())
        .def("synchronize", &Operator::synchronize)
        .def("close", &Operator::close)
        .def("__enter__", [](Operator& self) -> Operator& {
            self.requireOpen();
            return self;
        })
        .def("__exit__",
             [](Operator& self, const py::object&, const py::object&, const py::object&) { self.close(); });
}

}  // namespace

void bindMoe(py::module_& module) {
    py::class_<AGDispatchGroupGemm> ag(module, "_AGDispatchGroupGemm");
    py::class_<GroupGemmCombineRS> rs(module, "_GroupGemmCombineRS");
    bindMoeOperator(ag);
    bindMoeOperator(rs);

    ag.def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, std::string,
                      std::optional<std::vector<int64_t>>, py::object, py::object>(),
           py::arg("m_dim"), py::arg("n_dim"), py::arg("k_dim"), py::arg("num_experts"), py::kw_only(),
           py::arg("topk"), py::arg("capacity_m"), py::arg("route"), py::arg("rank_m_sizes") = py::none(),
           py::arg("process_group") = py::none(), py::arg("device") = py::none())
        .def("execute", &AGDispatchGroupGemm::execute, py::arg("input"), py::arg("weight"), py::arg("routing"),
             py::kw_only(), py::arg("out") = py::none(), py::arg("stream") = py::none(),
             py::arg("weight_version") = py::none(), py::arg("routing_version") = py::none());
    rs.def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, std::string,
                      std::optional<std::vector<int64_t>>, py::object, py::object, int64_t>(),
           py::arg("m_dim"), py::arg("n_dim"), py::arg("k_dim"), py::arg("num_experts"), py::kw_only(),
           py::arg("topk"), py::arg("capacity_m"), py::arg("route"), py::arg("rank_m_sizes") = py::none(),
           py::arg("process_group") = py::none(), py::arg("device") = py::none(), py::arg("n_chunks") = 0)
        .def("execute", &GroupGemmCombineRS::execute, py::arg("input"), py::arg("weight"), py::arg("routing"),
             py::arg("expert_weight"), py::kw_only(), py::arg("out") = py::none(), py::arg("stream") = py::none(),
             py::arg("weight_version") = py::none(), py::arg("routing_version") = py::none());
}
