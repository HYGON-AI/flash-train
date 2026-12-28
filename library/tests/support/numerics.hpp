// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FLASH_TRAIN_TESTS_NUMERICS_HPP_
#define FLASH_TRAIN_TESTS_NUMERICS_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_fp16.h>

#include <flash_train/common.h>

namespace ftrain_test {

// The bytes of a tensor on the host, in its dtype: what every upload sends and every download brings.
using Bytes = std::vector<std::uint8_t>;

// The size of one element of a dtype the tests handle.
inline std::size_t elementSize(FTrainDataType type) {
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32:
        case FTRAIN_DATA_TYPE_INT32:
        case FTRAIN_DATA_TYPE_UINT32: return 4;
        case FTRAIN_DATA_TYPE_FP16:
        case FTRAIN_DATA_TYPE_BF16:
        case FTRAIN_DATA_TYPE_INT16:
        case FTRAIN_DATA_TYPE_UINT16: return 2;
        case FTRAIN_DATA_TYPE_FP64:
        case FTRAIN_DATA_TYPE_INT64:
        case FTRAIN_DATA_TYPE_UINT64: return 8;
        case FTRAIN_DATA_TYPE_INT8:
        case FTRAIN_DATA_TYPE_UINT8: return 1;
        default: ADD_FAILURE() << "no element size for data type " << static_cast<int>(type); return 0;
    }
}

inline bool isFloating(FTrainDataType type) {
    return type == FTRAIN_DATA_TYPE_FP32 || type == FTRAIN_DATA_TYPE_FP16 || type == FTRAIN_DATA_TYPE_BF16 ||
           type == FTRAIN_DATA_TYPE_FP64;
}

// One float as a 16-bit storage holds it, FP16 or BF16 rounded to nearest even: the value the device reads.
inline std::uint16_t encode16(float value, FTrainDataType type) {
    if (type == FTRAIN_DATA_TYPE_FP16) {
        const __half half = __float2half(value);
        std::uint16_t bits;
        std::memcpy(&bits, &half, sizeof(bits));
        return bits;
    }
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

// The float a 16-bit storage holds.
inline float decode16(std::uint16_t bits, FTrainDataType type) {
    if (type == FTRAIN_DATA_TYPE_FP16) {
        __half half;
        std::memcpy(&half, &bits, sizeof(bits));
        return __half2float(half);
    }
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

// The value as the dtype stores it: itself in FP32, rounded in FP16 and BF16. A host reference consumes the
// same rounded values as the device.
inline float roundToStorage(float value, FTrainDataType type) {
    if (type == FTRAIN_DATA_TYPE_FP32) { return value; }
    return decode16(encode16(value, type), type);
}

inline void roundToStorage(std::vector<float>& values, FTrainDataType type) {
    if (type == FTRAIN_DATA_TYPE_FP32) { return; }
    for (float& value : values) { value = roundToStorage(value, type); }
}

// Floats as the bytes of their storage: FP32, FP16 or BF16.
inline Bytes encode(const std::vector<float>& values, FTrainDataType type) {
    Bytes bytes(values.size() * elementSize(type));
    if (type == FTRAIN_DATA_TYPE_FP32) {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    } else {
        for (std::size_t i = 0; i < values.size(); ++i) {
            const std::uint16_t bits = encode16(values[i], type);
            std::memcpy(bytes.data() + i * sizeof(bits), &bits, sizeof(bits));
        }
    }
    return bytes;
}

// The bytes of a floating storage as floats.
inline std::vector<float> decode(const Bytes& bytes, FTrainDataType type) {
    const std::size_t size = elementSize(type);
    std::vector<float> values(size ? bytes.size() / size : 0);
    if (type == FTRAIN_DATA_TYPE_FP32) {
        std::memcpy(values.data(), bytes.data(), bytes.size());
    } else {
        for (std::size_t i = 0; i < values.size(); ++i) {
            std::uint16_t bits;
            std::memcpy(&bits, bytes.data() + i * sizeof(bits), sizeof(bits));
            values[i] = decode16(bits, type);
        }
    }
    return values;
}

// Integers of any width as their bytes, and back.
template<typename T>
inline Bytes toBytes(const std::vector<T>& values) {
    static_assert(std::is_integral<T>::value, "integers");
    Bytes bytes(values.size() * sizeof(T));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

template<typename T>
inline std::vector<T> fromBytes(const Bytes& bytes) {
    static_assert(std::is_integral<T>::value, "integers");
    std::vector<T> values(sizeof(T) ? bytes.size() / sizeof(T) : 0);
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

// A deterministic bounded input, the same on every run: (linear * 2654435761) % 199 on [-0.1, 0.1).
inline float elementValue(std::uint64_t linear) {
    return static_cast<float>((linear * 2654435761ULL) % 199ULL) / 995.0F - 0.1F;
}

// The blank an output starts from, which no result of these shapes comes to: a NaN in a floating storage, a
// pattern of 0xA5 bytes in an integer one.
inline Bytes sentinelBytes(std::size_t count, FTrainDataType type) {
    Bytes bytes(count * elementSize(type));
    if (isFloating(type)) {
        // A quiet NaN with a payload, in every width; 0x7fa5 is one in FP16 and in BF16.
        const std::uint64_t pattern = elementSize(type) == 2   ? 0x7fa5ULL
                                      : elementSize(type) == 8 ? 0x7ff8000000a5a5a5ULL
                                                               : 0x7fc0a5a5ULL;
        for (std::size_t i = 0; i < count; ++i) {
            std::memcpy(bytes.data() + i * elementSize(type), &pattern, elementSize(type));
        }
    } else {
        for (std::uint8_t& byte : bytes) { byte = 0xa5; }
    }
    return bytes;
}

// A floating output's budget against its reference: an element passes when |actual - reference| <=
// abs + rel * |reference|. Normalized takes the worst error of the whole output instead, against its
// largest magnitude: max |actual - reference| <= abs + rel * max |reference|: the GDN budgets
// and KDA's G2 one against the generic Primitive.
struct Tolerance final {
    double rel      = 0.0;
    double abs      = 0.0;
    bool normalized = false;
};

// One element of a tensor's bytes as a double, whatever its dtype.
inline double elementAt(const Bytes& bytes, FTrainDataType type, std::size_t index) {
    const std::uint8_t* at = bytes.data() + index * elementSize(type);
    switch (type) {
        case FTRAIN_DATA_TYPE_FP32: {
            float value;
            std::memcpy(&value, at, sizeof(value));
            return value;
        }
        case FTRAIN_DATA_TYPE_FP16:
        case FTRAIN_DATA_TYPE_BF16: {
            std::uint16_t bits;
            std::memcpy(&bits, at, sizeof(bits));
            return decode16(bits, type);
        }
        case FTRAIN_DATA_TYPE_FP64: {
            double value;
            std::memcpy(&value, at, sizeof(value));
            return value;
        }
        case FTRAIN_DATA_TYPE_INT8: return static_cast<signed char>(*at);
        case FTRAIN_DATA_TYPE_UINT8: return *at;
        case FTRAIN_DATA_TYPE_INT16: {
            std::int16_t value;
            std::memcpy(&value, at, sizeof(value));
            return value;
        }
        case FTRAIN_DATA_TYPE_UINT16: {
            std::uint16_t value;
            std::memcpy(&value, at, sizeof(value));
            return value;
        }
        case FTRAIN_DATA_TYPE_INT32: {
            std::int32_t value;
            std::memcpy(&value, at, sizeof(value));
            return value;
        }
        case FTRAIN_DATA_TYPE_UINT32: {
            std::uint32_t value;
            std::memcpy(&value, at, sizeof(value));
            return value;
        }
        case FTRAIN_DATA_TYPE_INT64: {
            std::int64_t value;
            std::memcpy(&value, at, sizeof(value));
            return static_cast<double>(value);
        }
        case FTRAIN_DATA_TYPE_UINT64: {
            std::uint64_t value;
            std::memcpy(&value, at, sizeof(value));
            return static_cast<double>(value);
        }
        default: return 0.0;
    }
}

// Compares a downloaded output against its reference, both in the dtype: the floats by the tolerance, the
// integers exactly. Returns the worst ratio of a deviation to its budget, 1.0 the limit; a value above 1.0
// has produced a failure naming the worst element.
inline double compareBytes(const Bytes& actual, const Bytes& reference, FTrainDataType type, Tolerance tolerance,
                           const std::string& what) {
    EXPECT_EQ(actual.size(), reference.size()) << what;
    if (actual.size() != reference.size() || elementSize(type) == 0) { return std::numeric_limits<double>::infinity(); }
    const std::size_t count = reference.size() / elementSize(type);
    if (!isFloating(type)) {
        for (std::size_t i = 0; i < count; ++i) {
            if (std::memcmp(actual.data() + i * elementSize(type),
                            reference.data() + i * elementSize(type),
                            elementSize(type)) != 0) {
                ADD_FAILURE() << what << ": element " << i << ": actual " << elementAt(actual, type, i)
                              << ", reference " << elementAt(reference, type, i);
                return 2.0;
            }
        }
        return 0.0;
    }
    if (tolerance.normalized) {
        double error = 0.0, magnitude = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            error     = std::max(error, std::fabs(elementAt(actual, type, i) - elementAt(reference, type, i)));
            magnitude = std::max(magnitude, std::fabs(elementAt(reference, type, i)));
        }
        const double allowed = tolerance.rel * magnitude + tolerance.abs;
        const double ratio   = error / std::max(allowed, 1e-30);
        if (ratio > 1.0) {
            ADD_FAILURE() << what << ": error " << error << " over the budget " << allowed << ", " << tolerance.rel
                          << " of the reference's magnitude " << magnitude << " and " << tolerance.abs;
        }
        return ratio;
    }
    bool ok      = true;
    double worst = 0.0, worst_abs = 0.0, worst_rel = 0.0;
    std::size_t worst_index = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double reference_value = elementAt(reference, type, i);
        const double actual_value    = elementAt(actual, type, i);
        if (!std::isfinite(reference_value)) {
            // An infinity or a NaN of the reference must match exactly: tolerance arithmetic cannot check it.
            if (std::memcmp(actual.data() + i * elementSize(type),
                            reference.data() + i * elementSize(type),
                            elementSize(type)) != 0) {
                ADD_FAILURE() << what << ": element " << i << ": actual " << actual_value << ", reference "
                              << reference_value << " must match exactly";
                ok = false;
            }
            continue;
        }
        const double diff    = std::fabs(actual_value - reference_value);
        const double allowed = tolerance.abs + tolerance.rel * std::fabs(reference_value);
        const double ratio   = diff / std::max(allowed, 1e-30);
        if (ratio > worst) {
            worst       = ratio;
            worst_abs   = diff;
            worst_rel   = diff / std::max(std::fabs(reference_value), 1e-30);
            worst_index = i;
        }
        if (ratio > 1.0) { ok = false; }
    }
    if (!ok) {
        ADD_FAILURE() << what << ": element " << worst_index << ": actual " << elementAt(actual, type, worst_index)
                      << ", reference " << elementAt(reference, type, worst_index) << ": deviation abs=" << worst_abs
                      << " rel=" << worst_rel << " (tolerance rel=" << tolerance.rel << " abs=" << tolerance.abs
                      << "), worst ratio " << worst;
    }
    return worst;
}

}  // namespace ftrain_test

#endif  // FLASH_TRAIN_TESTS_NUMERICS_HPP_
