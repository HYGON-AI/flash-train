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

class MoeOperator final {
  public:
    MoeOperator(bool is_ag, int64_t m_dim, int64_t n_dim, int64_t k_dim, int64_t num_experts, int64_t topk,
                int64_t capacity_m, std::string route, std::optional<std::vector<int64_t>> rank_m_sizes,
                py::object process_group, const py::object& device, int64_t n_chunks)
        : is_ag_(is_ag), route_(std::move(route)), process_group_(std::move(process_group)) {
        m_dim_       = checkInteger(m_dim, "m_dim");
        n_dim_       = checkInteger(n_dim, "n_dim");
        k_dim_       = checkInteger(k_dim, "k_dim");
        num_experts_ = checkInteger(num_experts, "num_experts");
        topk_        = checkInteger(topk, "topk");
        capacity_m_  = capacity_m == 0 ? m_dim_ : checkInteger(capacity_m, "capacity_m", 0);
        n_chunks_    = checkInteger(n_chunks, "n_chunks", 0);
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
        is_nt_        = route_.rfind("ag_nt_", 0) == 0 || route_ == "rs_nt";

        HipDeviceGuard guard(device_.index());
        create(reinterpret_cast<DasTopsStream>(c10::cuda::getCurrentCUDAStream(device_.index()).stream()));
    }

    ~MoeOperator() {
        try {
            destroy();
        }
        catch (...) {
        }
    }

    bool closed() const { return ag_ == nullptr && rs_ == nullptr; }
    int64_t mDim() const { return m_dim_; }
    int64_t nDim() const { return n_dim_; }
    int64_t kDim() const { return k_dim_; }
    int64_t numExperts() const { return num_experts_; }
    int64_t topk() const { return topk_; }
    int64_t capacityM() const { return capacity_m_; }
    int64_t rank() const { return rank_; }
    int64_t worldSize() const { return world_size_; }
    const std::string& route() const { return route_; }
    at::Device device() const { return device_; }

    py::tuple rankMSizes() const {
        py::tuple result(rank_m_sizes_.size());
        for (size_t index = 0; index < rank_m_sizes_.size(); ++index) { result[index] = rank_m_sizes_[index]; }
        return result;
    }

    at::Tensor execute(const at::Tensor& input, const at::Tensor& weight, const at::Tensor& routing,
                       std::optional<at::Tensor> expert_weight, std::optional<at::Tensor> out,
                       std::optional<c10::Stream> stream, std::optional<int64_t> weight_version,
                       std::optional<int64_t> routing_version) {
        OperatorLock lock(mutex_);
        requireOpen();
        const int64_t local_m = rank_m_sizes_[rank_];
        std::vector<at::Tensor> values;
        values.reserve(5);
        values.push_back(checkTensor(input, "input", {is_ag_ ? local_m : m_dim_ * topk_, k_dim_}, {at::kBFloat16}));
        values.push_back(checkTensor(
            weight, "weight",
            is_nt_ ? std::vector<int64_t>{num_experts_, n_dim_, k_dim_}
                   : std::vector<int64_t>{num_experts_, k_dim_, n_dim_},
            {at::kBFloat16}));
        values.push_back(checkTensor(routing, "routing", {m_dim_, topk_}, {at::kInt, at::kLong}));
        if (is_ag_) {
            if (expert_weight) { throw py::type_error("AGDispatchGroupGemm takes no expert_weight"); }
        } else {
            if (!expert_weight) { throw py::type_error("expert_weight must be a torch.Tensor"); }
            values.push_back(checkTensor(*expert_weight, "expert_weight", {m_dim_, topk_}, {at::kBFloat16}));
        }
        if (at::GradMode::is_enabled() &&
            std::any_of(values.begin(), values.end(), [](const at::Tensor& value) { return value.requires_grad(); })) {
            throw std::runtime_error(
                "MoE bindings are forward-only; autograd is not implemented (use torch.no_grad())");
        }

        at::Tensor output;
        const std::vector<int64_t> output_shape{is_ag_ ? m_dim_ * topk_ : local_m, n_dim_};
        if (out) {
            output = checkTensor(*out, "out", output_shape, {at::kBFloat16});
            if (output.requires_grad()) { throw py::value_error("out must not require gradients"); }
            const uintptr_t output_begin = reinterpret_cast<uintptr_t>(output.data_ptr());
            const uintptr_t output_end   = output_begin + output.numel() * output.element_size();
            for (const at::Tensor& value : values) {
                const uintptr_t begin = reinterpret_cast<uintptr_t>(value.data_ptr());
                if (begin < output_end && output_begin < begin + value.numel() * value.element_size()) {
                    throw py::value_error("out must not overlap any input tensor");
                }
            }
        }
        const uint64_t weight_version_value  = version(weight, weight_version, "weight");
        const uint64_t routing_version_value = version(routing, routing_version, "routing");
        const c10::Stream selected =
            stream ? *stream : c10::cuda::getCurrentCUDAStream(device_.index()).unwrap();
        if (selected.device() != device_) { throw py::value_error("stream must belong to the operator's device"); }
        const auto handle = reinterpret_cast<DasTopsStream>(c10::cuda::CUDAStream(selected).stream());

        HipStreamGuard stream_guard(c10::cuda::CUDAStream(selected));
        if (!out) { output = at::empty(output_shape, at::TensorOptions().dtype(at::kBFloat16).device(device_)); }
        std::array<Binding, 5> bindings = {
            {{input, 0}, {weight, weight_version_value}, {routing, routing_version_value}, {output, 0}}};
        if (!is_ag_) {
            bindings[4] = bindings[3];
            bindings[3] = {*expert_weight, 0};
        }
        std::array<DasTopsMoeTensor, 5> native{};
        std::array<std::vector<int64_t>, 5> dimensions{};
        const size_t count = is_ag_ ? 4U : 5U;
        for (size_t index = 0; index < count; ++index) {
            bindings[index].tensor.record_stream(selected);
            dimensions[index].assign(bindings[index].tensor.sizes().begin(), bindings[index].tensor.sizes().end());
            native[index] = describe(bindings[index].tensor, dimensions[index], bindings[index].version);
        }

        DasTopsStatus status = DASTOPS_STATUS_SUCCESS;
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            if (is_ag_) {
                status = dastopsAGGroupGemmExecute(ag_, native[0], native[1], native[2], native[3], handle);
            } else {
                status = dastopsMoEReduceRSExecute(rs_, native[0], native[1], native[2], native[3], native[4], handle);
            }
        }
        check(status);
        if (!output.is_inference()) { output.unsafeGetTensorImpl()->bump_version(); }
        cached_bindings_ = {weight, routing};
        return output;
    }

    void setRankMSizes(int64_t m_dim, std::optional<std::vector<int64_t>> rank_m_sizes) {
        OperatorLock lock(mutex_);
        requireOpen();
        m_dim = checkInteger(m_dim, "m_dim");
        std::vector<int64_t> sizes = partition(m_dim, rank_m_sizes, world_size_);
        if (m_dim > capacity_m_) { throw py::value_error("M exceeds the operator's capacity_m"); }

        DasTopsStatus status = DASTOPS_STATUS_SUCCESS;
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            if (is_ag_) {
                status = dastopsAGGroupGemmSetRankMSizes(ag_, static_cast<int32_t>(m_dim), sizes.data(),
                                                         static_cast<uint32_t>(sizes.size()));
            } else {
                status = dastopsMoEReduceRSSetRankMSizes(rs_, static_cast<int32_t>(m_dim), sizes.data(),
                                                         static_cast<uint32_t>(sizes.size()));
            }
        }
        check(status);
        m_dim_        = m_dim;
        rank_m_sizes_ = std::move(sizes);
    }

    void synchronize() {
        OperatorLock lock(mutex_);
        requireOpen();
        DasTopsStatus status = DASTOPS_STATUS_SUCCESS;
        {
            py::gil_scoped_release release;
            HipDeviceGuard guard(device_.index());
            status = is_ag_ ? dastopsAGGroupGemmSynchronize(ag_) : dastopsMoEReduceRSSynchronize(rs_);
        }
        check(status);
    }

    void close() {
        OperatorLock lock(mutex_);
        destroy();
    }

    void requireOpen() const {
        if (closed()) { throw std::runtime_error("MoE operator is closed"); }
    }

  private:
    struct Binding {
        at::Tensor tensor;
        uint64_t version;
    };

    static at::Device resolveDevice(const py::object& device) {
        at::Device resolved = at::Device(at::kCUDA, c10::cuda::current_device());
        if (!device.is_none()) { resolved = py::cast<at::Device>(torchModule().attr("device")(device)); }
        if (resolved.type() != at::kCUDA) { throw py::value_error("device must be a CUDA/HIP device"); }
        if (resolved.index() < 0) { return at::Device(at::kCUDA, c10::cuda::current_device()); }
        return resolved;
    }

    at::Tensor checkTensor(const at::Tensor& tensor, const char* name, at::IntArrayRef shape,
                           at::ArrayRef<at::ScalarType> dtypes) const {
        if (tensor.device() != device_) { throw py::value_error(std::string(name) + " must be on " + device_.str()); }
        if (std::find(dtypes.begin(), dtypes.end(), tensor.scalar_type()) == dtypes.end()) {
            throw py::value_error(std::string(name) + " has an unsupported dtype");
        }
        if (tensor.layout() != at::kStrided || !tensor.is_contiguous() || !tensor.sizes().equals(shape)) {
            throw py::value_error(std::string(name) + " must be a contiguous tensor with shape " + shapeString(shape));
        }
        return tensor;
    }

    static uint64_t version(const at::Tensor& tensor, std::optional<int64_t> explicit_version, const char* name) {
        if (!explicit_version) {
            if (tensor.is_inference()) {
                throw py::value_error(std::string(name) + "_version is required for inference tensors");
            }
            return tensor.unsafeGetTensorImpl()->version_counter().current_version();
        }
        if (*explicit_version < 0) { throw py::value_error(std::string(name) + "_version must be a uint64 integer"); }
        return static_cast<uint64_t>(*explicit_version);
    }

    void create(DasTopsStream stream) {
        DasTopsCollectiveContext created = nullptr;
        check(dastopsCollectiveContextCreate(&created, static_cast<int32_t>(rank_), static_cast<int32_t>(world_size_),
                                             static_cast<int32_t>(device_.index()), allGather, this));
        std::unique_ptr<DasTopsCollectiveContextStruct, decltype(&dastopsCollectiveContextDestroy)> context(
            created, dastopsCollectiveContextDestroy);
        DasTopsStatus status = DASTOPS_STATUS_SUCCESS;
        {
            py::gil_scoped_release release;
            if (is_ag_) {
                DasTopsAGGroupGemmConfig config{};
                check(dastopsAGGroupGemmConfigInit(&config));
                config.m_dim            = static_cast<int32_t>(m_dim_);
                config.capacity_m       = static_cast<int32_t>(capacity_m_);
                config.n_dim            = static_cast<int32_t>(n_dim_);
                config.k_dim            = static_cast<int32_t>(k_dim_);
                config.num_experts      = static_cast<int32_t>(num_experts_);
                config.topk             = static_cast<int32_t>(topk_);
                config.rank_m_sizes     = rank_m_sizes_.data();
                config.num_rank_m_sizes = static_cast<uint32_t>(rank_m_sizes_.size());
                config.route            = route_.c_str();
                status                  = dastopsAGGroupGemmCreate(&ag_, context.get(), &config, stream);
            } else {
                DasTopsMoEReduceRSConfig config{};
                check(dastopsMoEReduceRSConfigInit(&config));
                config.m_dim            = static_cast<int32_t>(m_dim_);
                config.capacity_m       = static_cast<int32_t>(capacity_m_);
                config.n_dim            = static_cast<int32_t>(n_dim_);
                config.k_dim            = static_cast<int32_t>(k_dim_);
                config.num_experts      = static_cast<int32_t>(num_experts_);
                config.topk             = static_cast<int32_t>(topk_);
                config.rank_m_sizes     = rank_m_sizes_.data();
                config.num_rank_m_sizes = static_cast<uint32_t>(rank_m_sizes_.size());
                config.route            = route_.c_str();
                config.n_chunks         = static_cast<int32_t>(n_chunks_);
                status                  = dastopsMoEReduceRSCreate(&rs_, context.get(), &config, stream);
            }
        }
        check(status);
    }

    // The bootstrap collective moves host bytes; Gloo takes them as CPU byte tensors.
    static DasTopsStatus allGather(void* state, const void* send, void* receive, uint64_t bytes) {
        auto& self = *static_cast<MoeOperator*>(state);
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

    void check(DasTopsStatus status) const {
        if (status != DASTOPS_STATUS_SUCCESS) {
            throw std::runtime_error("MoE C API failed (status " + std::to_string(status) +
                                     "): " + dastopsGetLastMessage() +
                                     (callback_error_.empty() ? "" : "; bootstrap: " + callback_error_));
        }
    }

    void destroy() {
        if (closed()) { return; }
        HipDeviceGuard guard(device_.index());
        const DasTopsStatus status = is_ag_ ? dastopsAGGroupGemmDestroy(ag_) : dastopsMoEReduceRSDestroy(rs_);
        check(status);
        ag_ = nullptr;
        rs_ = nullptr;
        cached_bindings_ = {};
    }

    bool is_ag_;
    int64_t m_dim_ = 0;
    int64_t n_dim_ = 0;
    int64_t k_dim_ = 0;
    int64_t num_experts_ = 0;
    int64_t topk_ = 0;
    int64_t capacity_m_ = 0;
    int64_t n_chunks_ = 0;
    int64_t rank_ = 0;
    int64_t world_size_ = 0;
    std::vector<int64_t> rank_m_sizes_;
    at::Device device_ = at::Device(at::kCUDA, 0);
    std::string route_;
    bool is_nt_ = false;
    py::object process_group_;
    std::string callback_error_;
    std::mutex mutex_;
    std::array<at::Tensor, 2> cached_bindings_{};
    DasTopsAGGroupGemm ag_ = nullptr;
    DasTopsMoEReduceRS rs_ = nullptr;
};

}  // namespace

void bindMoe(py::module_& module) {
    py::class_<MoeOperator>(module, "_MoeOperator")
        .def(py::init<bool, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, std::string,
                      std::optional<std::vector<int64_t>>, py::object, py::object, int64_t>(),
             py::arg("is_ag"), py::arg("m_dim"), py::arg("n_dim"), py::arg("k_dim"), py::arg("num_experts"),
             py::kw_only(), py::arg("topk"), py::arg("capacity_m"), py::arg("route"), py::arg("rank_m_sizes"),
             py::arg("process_group"), py::arg("device"), py::arg("n_chunks") = 0)
        .def_property_readonly("closed", &MoeOperator::closed)
        .def_property_readonly("m_dim", &MoeOperator::mDim)
        .def_property_readonly("n_dim", &MoeOperator::nDim)
        .def_property_readonly("k_dim", &MoeOperator::kDim)
        .def_property_readonly("num_experts", &MoeOperator::numExperts)
        .def_property_readonly("topk", &MoeOperator::topk)
        .def_property_readonly("capacity_m", &MoeOperator::capacityM)
        .def_property_readonly("rank", &MoeOperator::rank)
        .def_property_readonly("world_size", &MoeOperator::worldSize)
        .def_property_readonly("rank_m_sizes", &MoeOperator::rankMSizes)
        .def_property_readonly("device", &MoeOperator::device)
        .def_property_readonly("route", &MoeOperator::route)
        .def("execute", &MoeOperator::execute, py::arg("input"), py::arg("weight"), py::arg("routing"),
             py::arg("expert_weight"), py::kw_only(), py::arg("out") = py::none(),
             py::arg("stream") = py::none(), py::arg("weight_version") = py::none(),
             py::arg("routing_version") = py::none())
        .def("set_rank_m_sizes", &MoeOperator::setRankMSizes, py::arg("m_dim"), py::arg("rank_m_sizes") = py::none())
        .def("synchronize", &MoeOperator::synchronize)
        .def("close", &MoeOperator::close)
        .def("__enter__", [](MoeOperator& self) -> MoeOperator& {
            self.requireOpen();
            return self;
        })
        .def("__exit__",
             [](MoeOperator& self, const py::object&, const py::object&, const py::object&) { self.close(); });
}
