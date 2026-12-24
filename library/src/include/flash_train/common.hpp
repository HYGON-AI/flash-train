// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_COMMON_HPP_
#define FTRAIN_COMMON_HPP_

#include <exception>
#include <new>
#include <type_traits>
#include <utility>

#include "flash_train/common.h"
#include "flash_train/error.hpp"
#include "flash_train/logging.hpp"

namespace ftrain {

// The data type's name as its constant spells it, without the FTRAIN_DATA_TYPE_ prefix. Throws Exception
// with FTRAIN_STATUS_INVALID_ARGUMENT for any other value.
inline const char* dataTypeToText(FTrainDataType type) {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP64: return "FP64";
        case FTRAIN_DATA_TYPE_INT64: return "INT64";
        case FTRAIN_DATA_TYPE_UINT64: return "UINT64";
        case FTRAIN_DATA_TYPE_FP32: return "FP32";
        case FTRAIN_DATA_TYPE_INT32: return "INT32";
        case FTRAIN_DATA_TYPE_UINT32: return "UINT32";
        case FTRAIN_DATA_TYPE_FP16: return "FP16";
        case FTRAIN_DATA_TYPE_BF16: return "BF16";
        case FTRAIN_DATA_TYPE_INT16: return "INT16";
        case FTRAIN_DATA_TYPE_UINT16: return "UINT16";
        case FTRAIN_DATA_TYPE_FP8_E4M3FN: return "FP8_E4M3FN";
        case FTRAIN_DATA_TYPE_FP8_E5M2: return "FP8_E5M2";
        case FTRAIN_DATA_TYPE_UFP8_E8M0: return "UFP8_E8M0";
        case FTRAIN_DATA_TYPE_UFP8_E5M3: return "UFP8_E5M3";
        case FTRAIN_DATA_TYPE_UFP8_E6M2: return "UFP8_E6M2";
        case FTRAIN_DATA_TYPE_INT8: return "INT8";
        case FTRAIN_DATA_TYPE_UINT8: return "UINT8";
        case FTRAIN_DATA_TYPE_FP4_E2M1: return "FP4_E2M1";
        case FTRAIN_DATA_TYPE_FP4_S1P2: return "FP4_S1P2";
        case FTRAIN_DATA_TYPE_INT4: return "INT4";
        case FTRAIN_DATA_TYPE_UINT4: return "UINT4";
        case FTRAIN_DATA_TYPE_UFP1_E1M0: return "UFP1_E1M0";
        case FTRAIN_DATA_TYPE_UINT1: return "UINT1";
        default:
            FTRAIN_THROW(
                FTRAIN_STATUS_INVALID_ARGUMENT, "dataTypeToText: %u is not a data type", static_cast<unsigned>(type));
    }
}

// The bytes one element of a data type takes; 1 for any value that is not a data type.
inline uint64_t elementBytes(FTrainDataType type) {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP64:
        case FTRAIN_DATA_TYPE_INT64:
        case FTRAIN_DATA_TYPE_UINT64: return 8;
        case FTRAIN_DATA_TYPE_FP32:
        case FTRAIN_DATA_TYPE_INT32:
        case FTRAIN_DATA_TYPE_UINT32: return 4;
        case FTRAIN_DATA_TYPE_FP16:
        case FTRAIN_DATA_TYPE_BF16:
        case FTRAIN_DATA_TYPE_INT16:
        case FTRAIN_DATA_TYPE_UINT16: return 2;
        default: return 1;
    }
}

// Returns the calling thread's API result. Initially success with an empty
// message. The reference stays valid until thread exit.
const Result& getLastResult() noexcept;

// Resets the calling thread's API result to success with an empty message.
void clearLastResult() noexcept;

// Stores status and message into the calling thread's API result, using
// Result::set() semantics.
void setLastResult(FTrainStatus status, const char* message) noexcept;

// Runs a void callable at a C API exception boundary and converts exceptions
// to a status: ftrain::error::detail::Exception maps to its own Result, std::bad_alloc maps
// to FTRAIN_STATUS_OUT_OF_MEMORY, other std::exception map to
// FTRAIN_STATUS_INTERNAL_ERROR with what(), and anything else maps to
// FTRAIN_STATUS_INTERNAL_ERROR with a fixed message. Normal completion resets
// the thread's API result. Never throws.
template<typename Function>
FTrainStatus invokeApi(Function&& function) noexcept {
    static_assert(std::is_void_v<std::invoke_result_t<Function&&>>, "invokeApi callable must return void");

    try {
        std::forward<Function>(function)();
        clearLastResult();
        return FTRAIN_STATUS_SUCCESS;
    }
    catch (const error::detail::Exception& exception) {
        const Result& result = exception.getResult();
        setLastResult(result.getStatus(), result.getMessage());
        return result.getStatus();
    }
    catch (const std::bad_alloc& exception) {
        setLastResult(FTRAIN_STATUS_OUT_OF_MEMORY, exception.what());
        return FTRAIN_STATUS_OUT_OF_MEMORY;
    }
    catch (const std::exception& exception) {
        setLastResult(FTRAIN_STATUS_INTERNAL_ERROR, exception.what());
        return FTRAIN_STATUS_INTERNAL_ERROR;
    }
    catch (...) {
        setLastResult(FTRAIN_STATUS_INTERNAL_ERROR, "Unknown exception caught at C API boundary");
        return FTRAIN_STATUS_INTERNAL_ERROR;
    }
}

}  // namespace ftrain

// FTrainTensor lives in the global namespace, so does its overload: that is where FTRAIN_LOG
// looks for it.
inline void toErrorText(ftrain::ErrorBuffer& out, const FTrainTensor& tensor) {
    out.appendFormat("memory=%p num_dims=%u dims=(", tensor.memory, static_cast<unsigned>(tensor.num_dims));
    for (uint8_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        out.appendFormat(index == 0 ? "%u" : ", %u", static_cast<unsigned>(tensor.dims[index]));
    }
    out.appendStr(") dtype=");
    out.appendStr(ftrain::dataTypeToText(tensor.data_type));
}

#endif
