// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#ifndef FTRAIN_FAMILY_PROJ_RMS_COMPUTE_H_FWD_FINDER_HPP_
#define FTRAIN_FAMILY_PROJ_RMS_COMPUTE_H_FWD_FINDER_HPP_

#include <string>
#include <vector>

#include "flash_train/family/proj_rms_compute_h_fwd/problem.hpp"
#include "flash_train/constraints.hpp"

namespace ftrain {

namespace proj_rms_compute_h_fwd {
bool isAiccBuild() noexcept;
}  // namespace proj_rms_compute_h_fwd

// Rank fixed primitives within the input precision chain; isApplicable checks shape and device support.
// The historical Finder name remains stable for environment controls.
struct ProjRmsComputeHFwdRegistrationOrderFinder final {
    static const char* getName() { return "ProjRmsComputeHFwdRegistrationOrder"; }
    static std::vector<std::string> findCandidates(const ProjRmsComputeHFwdProblem& problem, const Constraints& constraints) {
        const char* base = nullptr;
        switch (problem.getComputeType()) {
            case FTRAIN_NUMERIC_TYPE_BF16: base = "Bf16ProjRmsComputeHFwd"; break;
            case FTRAIN_NUMERIC_TYPE_FP16: base = "Fp16ProjRmsComputeHFwd"; break;
            case FTRAIN_NUMERIC_TYPE_FP32:
                base = (problem.getXNumericType() != problem.getWeightNumericType()) ? "MixedFp32ProjRmsComputeHFwd"
                                                                                     : "Fp32ProjRmsComputeHFwd";
                break;
            default: return {};
        }
        const auto preferred = [&] {
            const auto m = problem.getRows(), n = problem.getOutputs(), k = problem.getReduction();
            const bool fp32_offset =
                problem.getXNumericType() == FTRAIN_NUMERIC_TYPE_FP32 &&
                problem.getWeightNumericType() == FTRAIN_NUMERIC_TYPE_FP32 &&
                ((reinterpret_cast<std::uintptr_t>(problem.getXAddress()) |
                  reinterpret_cast<std::uintptr_t>(problem.getWeightAddress())) & 15) != 0 &&
                proj_rms_compute_h_fwd::isDeviceArch(constraints.getDeviceId(), {"gfx938"});
            if (fp32_offset && n == 24) {
                if (k == 8192 && ((m > 512 && m <= 640) || m == 1025)) return std::string("Split8");
                if (m == 2048 && k == 16384) return std::string("Split2");
                if (m == 2048 && k == 28672) return std::string("Split4");
            }
            const bool offset_inputs = ((reinterpret_cast<std::uintptr_t>(problem.getXAddress()) |
                reinterpret_cast<std::uintptr_t>(problem.getWeightAddress())) & 15) != 0;
            const auto device = constraints.getDeviceId();
            if (problem.supportsAllOutputSplit() ||
                (problem.supportsAllOutputSplit(true) &&
                 (proj_rms_compute_h_fwd::isDeviceArch(device, {"gfx938"}) || (offset_inputs && proj_rms_compute_h_fwd::isDeviceArch(device, {"gfx936", "gfx938"}))))) {
                // The shorter producer tiles improve gfx936 AICC throughput for V4.1 Flash geometry.
                if (m == 4096 && n == 24 && k == 20480 && !offset_inputs &&
                    proj_rms_compute_h_fwd::isDeviceArch(device, {"gfx936"}) &&
                    proj_rms_compute_h_fwd::isAiccBuild()) {
                    return std::string("AllOutputSplit16");
                }
                if (n == 24 && k == 16384 && m >= 8192 && proj_rms_compute_h_fwd::isDeviceArch(constraints.getDeviceId(), {"gfx938"}))
                    return std::string(m >= 16384 ? "AllOutputSplit2" : "AllOutputSplit4");
                const bool row_tail = k == 8192 && m > 2048 && m <= 2160 && m % 64 != 0;
                const bool reduction_tail = k == 8208 && m > 2048 && m <= 2176;
                const bool gfx938_tail = n == 24 && (row_tail || reduction_tail) &&
                                         proj_rms_compute_h_fwd::isDeviceArch(constraints.getDeviceId(), {"gfx938"});
                return std::string(m <= 640 || gfx938_tail ? "AllOutputSplit16" : "AllOutputSplit8");
            }
            const auto tiles    = (n + 15) / 16;
            const auto fragment = 8;
            int split           = 1;
            if (((m + 63) / 64) * tiles * 4 < 64 && k >= 4096) {
                for (int s : {8, 4, 2}) {
                    if (k % s == 0 && (k / s) % fragment == 0) {
                        split = s;
                        break;
                    }
                }
            }
            if (m <= 1024 && tiles <= 2 && k >= 4096) {
                const int first = fragment == 8 && m > 512 ? 4 : 8;
                for (int s = first; s > 1; s /= 2) {
                    if (k % s == 0 && (k / s) % fragment == 0) {
                        split = s;
                        break;
                    }
                }
            }
            if (split == 1 && tiles <= 2) {
                const bool gfx938 = proj_rms_compute_h_fwd::isDeviceArch(constraints.getDeviceId(), {"gfx938"});
                const bool bf16 = problem.getComputeType() == FTRAIN_NUMERIC_TYPE_BF16;
                const bool native_fp16 = problem.getComputeType() == FTRAIN_NUMERIC_TYPE_FP16 && gfx938;
                // The gfx936 BF16 tail has its own measured cutoff.
                if (bf16 && !gfx938 && proj_rms_compute_h_fwd::isDeviceArch(constraints.getDeviceId(), {"gfx936", "gfx938"}) &&
                    m > 4096 && n == 24 && k >= 4096 && k % 16 == 0 && k % 128 != 0 &&
                    problem.getNumStreams() == 4 &&
                    problem.getXNumericType() == problem.getWeightNumericType() &&
                    problem.getProjNumericType() == FTRAIN_NUMERIC_TYPE_FP32) {
                    return std::string("V2");
                }
                // On gfx938 near K=8192, BF16 tails with full operand
                // fragments favor the classic V2 LDS layout above M=2048.
                // The two-output-tile schedule wins at smaller row counts
                // and when a half fragment requires FP32 staging.
                if (bf16 && gfx938 && problem.supportsWideOffsetTail()) {
                    return k % 16 == 0 && m > 2048 ? std::string("V2") : std::string();
                }
                if ((bf16 || native_fp16) && k % 128 == 0) return std::string("V2FullK");
                // A whole low-precision MMAC fragment can stay in 16-bit LDS
                // even when the last staging tile is partial. The classic
                // native path uses 16-byte stores. FullK would widen a K=64
                // modulo 128 tail to FP32 to fill its staging tile.
                if (gfx938 && (bf16 || native_fp16) && k % 16 == 0) return std::string("V2");
                return k % 64 == 0 ? std::string("V2ConflictFreeFullK") : std::string("V2ConflictFree");
            }
            switch (split) {
                case 8: return std::string("Split8");
                case 4: return std::string("Split4");
                case 2: return std::string("Split2");
                default: return std::string("");
            }
        }();
        std::vector<std::string> candidates{std::string(base) + preferred};
        // Preserve fixed schedules for precision and tail-specific fallbacks.
        if (std::string(base) == "MixedFp32ProjRmsComputeHFwd") {
            for (const char* suffix : {"AllOutputSplit8", "AllOutputSplit4", "AllOutputSplit2", "AllOutputSplit16"}) {
                if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
            }
        }
        for (const char* suffix :
             {"V2FullK", "V2ConflictFreeFullK", "", "Split2", "Split4", "Split8", "V2", "V2ConflictFree"}) {
            if (preferred != suffix) candidates.emplace_back(std::string(base) + suffix);
        }
        return candidates;
    }
};

}  // namespace ftrain

#endif
