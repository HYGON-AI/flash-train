// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_TENSOR_HPP_
#define FTRAIN_TENSOR_HPP_

#include "flash_train/common.h"
#include "flash_train/logging.hpp"

namespace ftrain {

// The data type's name as its constant spells it, without the
// FTRAIN_DATA_TYPE_ prefix; nullptr for any other value.
inline const char* dataTypeToText(FTrainDataType type) noexcept {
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
        default: return nullptr;
    }
}

}  // namespace ftrain

// FTrainTensor lives in the global namespace, so does its overload: that is where FTRAIN_LOG
// looks for it.
inline void toErrorText(ftrain::ErrorBuffer& out, const FTrainTensor& tensor) noexcept {
    out.appendFormat("memory=%p num_dims=%u dims=(", tensor.memory, static_cast<unsigned>(tensor.num_dims));
    for (uint8_t index = 0; index < tensor.num_dims && index < FTRAIN_TENSOR_MAX_DIMS; ++index) {
        out.appendFormat(index == 0 ? "%u" : ", %u", static_cast<unsigned>(tensor.dims[index]));
    }
    out.appendStr(") dtype=");
    if (const char* text = ftrain::dataTypeToText(tensor.data_type); text != nullptr) {
        out.appendStr(text);
    } else {
        out.appendFormat("%u", static_cast<unsigned>(tensor.data_type));
    }
}

#endif
