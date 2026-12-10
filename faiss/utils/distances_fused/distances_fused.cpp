/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/utils/distances_fused/distances_fused.h>

#include <faiss/impl/simd_dispatch.h>

#include <limits>

namespace faiss {

// Scalar fallback: no fused kernel available.
template <>
bool exhaustive_L2sqr_fused_cmax<SIMDLevel::NONE>(
        const float*,
        const float*,
        size_t,
        size_t,
        size_t,
        Top1BlockResultHandler<CMax<float, int64_t>>&,
        const float*) {
    return false;
}

#ifdef COMPILE_SIMD_RISCV_RVV
template <>
bool exhaustive_L2sqr_fused_cmax<SIMDLevel::RISCV_RVV>(
        const float*,
        const float*,
        size_t,
        size_t,
        size_t,
        Top1BlockResultHandler<CMax<float, int64_t>>&,
        const float*) {
    return false;
}
#endif // COMPILE_SIMD_RISCV_RVV

bool exhaustive_L2sqr_fused_cmax(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms) {
    if (nx == 0 || ny == 0) {
        // nothing to do
        return true;
    }

    return with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE>(
            [&]<SIMDLevel SL>() {
                return exhaustive_L2sqr_fused_cmax<SL>(
                        x, y, d, nx, ny, res, y_norms);
            });
}

template <>
bool exhaustive_L2sqr_query_blocks_cmax<SIMDLevel::NONE>(
        const float*,
        const float*,
        size_t,
        size_t,
        size_t,
        Top1BlockResultHandler<CMax<float, int64_t>>&) {
    return false;
}

bool exhaustive_L2sqr_query_blocks_cmax(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res) {
    if (nx < 8 || ny == 0 || ny > std::numeric_limits<uint32_t>::max()) {
        return false;
    }

    return with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_AVX2_NEON>(
            [&]<SIMDLevel SL>() {
                return exhaustive_L2sqr_query_blocks_cmax<SL>(
                        x, y, d, nx, ny, res);
            });
}

} // namespace faiss
