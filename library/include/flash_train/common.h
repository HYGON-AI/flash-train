// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_COMMON_H_
#define FTRAIN_COMMON_H_

#include <stdint.h>

#include <hip/hip_runtime_api.h>

#include <flash_train/control.h>
#include <flash_train/version.h>

#if defined(FTRAIN_STATIC)
#    define FTRAIN_API
#elif defined(__GNUC__) || defined(__clang__)
#    define FTRAIN_API __attribute__((visibility("default")))
#else
#    error "Only support GCC/Clang compiler on non-Windows target."
#endif

#define FTRAIN_TENSOR_MAX_DIMS 8

#ifdef __cplusplus
extern "C" {
#endif

typedef uint8_t FTrainStatus;
enum {
    FTRAIN_STATUS_SUCCESS          = 0,
    FTRAIN_STATUS_INVALID_ARGUMENT = 1,
    FTRAIN_STATUS_OUT_OF_MEMORY    = 2,
    FTRAIN_STATUS_OVERFLOW         = 3,
    FTRAIN_STATUS_UNSUPPORTED      = 4,
    FTRAIN_STATUS_INTERNAL_ERROR   = 50,
};

typedef uint8_t FTrainDataType;
enum {
    FTRAIN_DATA_TYPE_INVALID    = 0,
    FTRAIN_DATA_TYPE_FP64       = 1,
    FTRAIN_DATA_TYPE_INT64      = 2,
    FTRAIN_DATA_TYPE_UINT64     = 3,
    FTRAIN_DATA_TYPE_FP32       = 4,
    FTRAIN_DATA_TYPE_INT32      = 5,
    FTRAIN_DATA_TYPE_UINT32     = 6,
    FTRAIN_DATA_TYPE_FP16       = 7,
    FTRAIN_DATA_TYPE_BF16       = 8,
    FTRAIN_DATA_TYPE_INT16      = 9,
    FTRAIN_DATA_TYPE_UINT16     = 10,
    FTRAIN_DATA_TYPE_FP8_E4M3FN = 11,
    FTRAIN_DATA_TYPE_FP8_E5M2   = 12,
    FTRAIN_DATA_TYPE_UFP8_E8M0  = 13,
    FTRAIN_DATA_TYPE_UFP8_E5M3  = 14,
    FTRAIN_DATA_TYPE_UFP8_E6M2  = 15,
    FTRAIN_DATA_TYPE_INT8       = 16,
    FTRAIN_DATA_TYPE_UINT8      = 17,
    FTRAIN_DATA_TYPE_FP4_E2M1   = 18,
    FTRAIN_DATA_TYPE_FP4_S1P2   = 19,
    FTRAIN_DATA_TYPE_INT4       = 20,
    FTRAIN_DATA_TYPE_UINT4      = 21,
    FTRAIN_DATA_TYPE_UFP1_E1M0  = 22,
    FTRAIN_DATA_TYPE_UINT1      = 23,
    FTRAIN_DATA_TYPE_COUNT,
};

/**
 * @brief Describes one tensor: its memory, dimension sizes and data type.
 *
 * The first num_dims entries of dims hold the dimension sizes in elements,
 * and num_dims is at most FTRAIN_TENSOR_MAX_DIMS. The library reads the
 * fields but neither copies nor owns the memory, which stays with the caller.
 * The layout of the elements is stated with the parameters of each operator.
 */
typedef struct {
    /** Address of the tensor storage. */
    void* memory;
    /** Dimension sizes in elements; entries past num_dims are ignored. */
    uint32_t dims[FTRAIN_TENSOR_MAX_DIMS];
    /** Data type of each element. INVALID and COUNT are not valid types. */
    FTrainDataType data_type;
    /** Number of dimensions. */
    uint8_t num_dims;
} FTrainTensor;

/** Version of a library release: its major, minor and patch numbers. */
typedef struct {
    uint32_t major;
    uint32_t minor;
    uint32_t patch;
} FTrainVersion;

/**
 * @brief Returns the version of the library.
 *
 * major, minor and patch are the components of the library's release version,
 * major.minor.patch. This query leaves the calling thread's last status and
 * message unchanged.
 *
 * @return The library's version.
 */
FTRAIN_API FTrainVersion ftrainGetVersion(void);

/* Thread-local error queries. */

/**
 * @brief Returns the last API status recorded for the calling thread.
 *
 * A thread initially reports FTRAIN_STATUS_SUCCESS. Each non-query Flash Train
 * C API call replaces this status, while calls to ftrainGetLastStatus() and
 * ftrainGetLastMessage() leave it unchanged. Threads maintain independent
 * status values.
 *
 * @return The calling thread's last API status.
 */
FTRAIN_API FTrainStatus ftrainGetLastStatus(void);

/**
 * @brief Returns the last API diagnostic message recorded for the calling thread.
 *
 * The returned string is initially empty and is owned by Flash Train. The
 * caller must not modify or free it. The pointer remains valid until the same
 * thread makes another non-query Flash Train C API call or exits. Calls to
 * ftrainGetLastStatus() and ftrainGetLastMessage() do not invalidate it.
 * Threads maintain independent messages.
 *
 * @return A non-null pointer to a null-terminated diagnostic string.
 */
FTRAIN_API const char* ftrainGetLastMessage(void);

#ifdef __cplusplus
}
#endif

#endif
