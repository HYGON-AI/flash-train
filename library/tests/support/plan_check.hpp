// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TESTS_PLAN_CHECK_HPP_
#define FLASH_TRAIN_TESTS_PLAN_CHECK_HPP_

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <flash_train/common.h>

#include "device.hpp"
#include "numerics.hpp"

namespace ftrain_test {

// The Plan API of one operator, by its prefix in the C header: ftrain<Prefix>PlanCreate and the rest.
#define FTRAIN_TEST_PLAN_API(Prefix)                                                          \
    struct PlanApi final {                                                                    \
        using Plan                                       = FTrain##Prefix##Plan;              \
        using Args                                       = FTrain##Prefix##Args;              \
        [[maybe_unused]] static constexpr auto create    = ftrain##Prefix##PlanCreate;        \
        [[maybe_unused]] static constexpr auto destroy   = ftrain##Prefix##PlanDestroy;       \
        [[maybe_unused]] static constexpr auto count     = ftrain##Prefix##PlanGetPrimsCount; \
        [[maybe_unused]] static constexpr auto name      = ftrain##Prefix##PlanGetPrimName;   \
        [[maybe_unused]] static constexpr auto workspace = ftrain##Prefix##PlanGetPrimWs;     \
        [[maybe_unused]] static constexpr auto execute   = ftrain##Prefix##PlanExecutePrim;   \
    }

// One output a case judges: the device tensor and its reference in its dtype, with its budgets.
struct Expected final {
    DeviceTensor* tensor;
    Bytes reference;
    const char* what;
    // The generic Primitive, at index 0, against the host reference.
    Tolerance againstReference;
    // Every other Primitive against the generic one's output. A budget left at zero is the reference's.
    Tolerance againstGeneric;
    // An output only the generic Primitive lays out as the reference does, KDA's opaque saved h and
    // state: every other Primitive writes it its own way, and is not judged on it.
    bool generic_only = false;
};

// One call: what a run uploads and blanks, the parameters over the device tensors, and what is judged.
template<typename Args>
struct PlanCase final {
    const char* title;
    std::vector<DeviceTensor*> inputs;   // uploaded before every Primitive's run
    std::vector<DeviceTensor*> outputs;  // blanked before every Primitive's run
    // Runs before a Primitive's inputs go up, with the case and the Primitive's index: a call whose inputs are
    // another call's outputs makes them here, with the Primitive of the same index in that call's Plan, a
    // saved tensor being read only by the implementation that wrote it. The generic Primitive's run is the
    // one to fill the references.
    std::function<void(PlanCase&, std::uint32_t)> prepare;
    std::function<Args()> args;
    std::vector<Expected> expected;
};

// Runs every Primitive of the call's Plan in turn, on the default stream: the generic one first, judged
// against the host references; then each other one against the generic one's outputs, which spares the
// references the cost of a second judgment. Every run blanks the outputs, runs the case's prepare step when
// it has one, uploads the inputs and blanks the workspace, and no Primitive may write past the bytes of
// workspace it asked for.
template<typename Api>
void checkPlan(PlanCase<typename Api::Args>& c) {
    SCOPED_TRACE(c.title);
    const typename Api::Args args = c.args();
    typename Api::Plan plan       = nullptr;
    ASSERT_EQ(Api::create(&plan, &args), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    if (plan == nullptr) { return; }
    std::uint32_t count = 0;
    ASSERT_EQ(Api::count(plan, &count), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
    ASSERT_GT(count, 0u);
    std::vector<const char*> names(count, nullptr);
    std::vector<std::uint64_t> bytes(count, 0);
    std::string listing;
    for (std::uint32_t index = 0; index < count; ++index) {
        ASSERT_EQ(Api::name(plan, index, &names[index]), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
        ASSERT_NE(names[index], nullptr);
        ASSERT_EQ(Api::workspace(plan, index, &bytes[index]), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
        listing += std::string(index ? " " : "") + names[index];
    }
    testing::Test::RecordProperty("primitives", listing);
    Workspace workspace(*std::max_element(bytes.begin(), bytes.end()));
    std::vector<Bytes> generic;  // the generic one's outputs: the budget of every other Primitive
    for (std::uint32_t index = 0; index < count; ++index) {
        SCOPED_TRACE(names[index]);
        for (const DeviceTensor* output : c.outputs) { output->blank(); }
        if (c.prepare) { c.prepare(c, index); }
        for (const DeviceTensor* input : c.inputs) { input->upload(); }
        workspace.blank();
        ASSERT_EQ(Api::execute(plan, index, workspace.get(), workspace.bytes(), nullptr), FTRAIN_STATUS_SUCCESS)
            << ftrainGetLastMessage();
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        const std::size_t past = workspace.broken();
        EXPECT_EQ(past, Workspace::npos) << names[index] << " wrote past its workspace, the guard at +" << past;
        std::vector<Bytes> actual;
        for (const Expected& expected : c.expected) { actual.push_back(expected.tensor->download()); }
        if (index == 0) { generic = actual; }
        for (std::size_t output = 0; output < c.expected.size(); ++output) {
            const Expected& expected = c.expected[output];
            const std::string what   = std::string(names[index]) + ": " + expected.what;
            if (index == 0) {
                compareBytes(
                    actual[output], expected.reference, expected.tensor->type(), expected.againstReference, what);
                continue;
            }
            if (expected.generic_only) { continue; }
            Tolerance budget = expected.againstGeneric;
            if (budget.rel == 0.0 && budget.abs == 0.0) { budget = expected.againstReference; }
            compareBytes(actual[output], generic[output], expected.tensor->type(), budget, what);
        }
    }
    EXPECT_EQ(Api::destroy(plan), FTRAIN_STATUS_SUCCESS) << ftrainGetLastMessage();
}

}  // namespace ftrain_test

#endif  // FLASH_TRAIN_TESTS_PLAN_CHECK_HPP_
