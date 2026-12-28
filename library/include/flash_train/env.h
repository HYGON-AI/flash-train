// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_ENV_H_
#define FTRAIN_ENV_H_

/**
 * @brief Diagnostic level: OFF, ERROR, WARNING (default), INFO, DEBUG or TRACE.
 *
 * Case-insensitive, surrounding whitespace ignored. Empty means WARNING;
 * invalid values use WARNING with one warning attempt. Read once at first
 * logger use. Output goes to stderr; no files, device queries or synchronization.
 *
 * Levels are assigned by record frequency. ERROR/WARNING: rare failures and
 * recoveries. INFO: lifecycle decisions such as plan selection results.
 * DEBUG: occasional diagnostics such as cache hits or rejected candidates.
 * TRACE: exhaustive per-invocation records such as kernel names, shapes and
 * timings; expect high volume and a noticeable slowdown.
 */
#define FTRAIN_LOG_LEVEL "FTRAIN_LOG_LEVEL"

/**
 * @brief Forces deterministic implementations only.
 *
 * A switch, read once at first use: on when the value, trimmed of spaces
 * and tabs, is neither empty nor "0".
 */
#define FTRAIN_FORCE_DETERMINISTIC "FTRAIN_FORCE_DETERMINISTIC"

/**
 * @brief Skips the finds that select a call's implementations.
 *
 * A switch, read once at first use: on when the value, trimmed of spaces
 * and tabs, is neither empty nor "0".
 */
#define FTRAIN_SKIP_FINDS "FTRAIN_SKIP_FINDS"

/**
 * @brief Asks the implementations that can to take less workspace.
 *
 * A switch for memory-tight processes, read once at first use: on when the
 * value, trimmed of spaces and tabs, is neither empty nor "0". An
 * implementation with a schedule of a smaller workspace takes it, at its
 * speed's cost; the others are unchanged.
 */
#define FTRAIN_LOW_MEMORY_WORKSPACE "FTRAIN_LOW_MEMORY_WORKSPACE"

/**
 * @brief KDA: switch enabling the G2 kernels' tuning knobs (KDA_G2_*, G2_*_STOP, inherited from
 * the hip_kda research tree). Unset, every knob takes its default whatever the environment holds.
 * Read once, at first use.
 */
#define FTRAIN_KDA_DEV "FTRAIN_KDA_DEV"

#endif
