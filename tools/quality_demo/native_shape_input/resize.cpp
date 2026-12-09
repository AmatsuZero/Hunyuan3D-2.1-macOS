/*M///////////////////////////////////////////////////////////////////////////////////////
//
//  IMPORTANT: READ BEFORE DOWNLOADING, COPYING, INSTALLING OR USING.
//
//  By downloading, copying, installing or using the software you agree to this license.
//  If you do not agree to this license, do not download, install,
//  copy or use the software.
//
//
//                           License Agreement
//                For Open Source Computer Vision Library
//
// Copyright (C) 2000-2008, 2017, Intel Corporation, all rights reserved.
// Copyright (C) 2009, Willow Garage Inc., all rights reserved.
// Copyright (C) 2014-2015, Itseez Inc., all rights reserved.
// Third party copyrights are property of their respective owners.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
//   * Redistribution's of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//
//   * Redistribution's in binary form must reproduce the above copyright notice,
//     this list of conditions and the following disclaimer in the documentation
//     and/or other materials provided with the distribution.
//
//   * The name of the copyright holders may not be used to endorse or promote products
//     derived from this software without specific prior written permission.
//
// This software is provided by the copyright holders and contributors "as is" and
// any express or implied warranties, including, but not limited to, the implied
// warranties of merchantability and fitness for a particular purpose are disclaimed.
// In no event shall the Intel Corporation or contributors be liable for any direct,
// indirect, incidental, special, exemplary, or consequential damages
// (including, but not limited to, procurement of substitute goods or services;
// loss of use, data, or profits; or business interruption) however caused
// and on any theory of liability, whether in contract, strict liability,
// or tort (including negligence or otherwise) arising in any way out of
// the use of this software, even if advised of the possibility of such damage.
//
//M*/

// Validation-only standalone C++17 adaptation of OpenCV 4.11 CPU resize
// (modules/imgproc/src/resize.cpp; original notice above) for macOS ARM64.
// Fixed formats only: RGBA8 INTER_AREA, RGB8 INTER_CUBIC, RGB32F INTER_LINEAR.
// No OpenCV headers or linkage; standard C++17 library (+ ARM64 NEON intrinsics
// when compiling on AArch64) only.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr int kMaxDim = 8192;
constexpr int kCoefBits = 11;
constexpr int kCoefScale = 1 << kCoefBits; // 2048

inline int cv_floor(double v) noexcept {
    const int i = static_cast<int>(v);
    return i - (i > v);
}

inline int cv_floor(float v) noexcept {
    const int i = static_cast<int>(v);
    return i - (i > v);
}

inline int cv_ceil(double v) noexcept {
    const int i = static_cast<int>(v);
    return i + (i < v);
}

inline int cv_round_even(double v) noexcept {
    return static_cast<int>(std::lrint(v));
}

inline int cv_round_even(float v) noexcept {
    return static_cast<int>(std::lrintf(v));
}

inline unsigned char saturate_u8(int v) noexcept {
    return static_cast<unsigned char>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

inline unsigned char saturate_u8(float v) noexcept {
    return saturate_u8(cv_round_even(v));
}

inline short saturate_s16(float v) noexcept {
    const int iv = cv_round_even(v);
    return static_cast<short>(iv < -32768 ? -32768 : (iv > 32767 ? 32767 : iv));
}

inline int clip_index(int v, int limit) noexcept {
    return v < 0 ? 0 : (v >= limit ? limit - 1 : v);
}

bool validate_args(const void* src, int sw, int sh,
                   const void* dst, int dw, int dh,
                   std::size_t pixel_bytes) noexcept {
    if (!src || !dst) return false;
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return false;
    if (sw > kMaxDim || sh > kMaxDim || dw > kMaxDim || dh > kMaxDim) return false;

    const std::size_t s_bytes = static_cast<std::size_t>(sw) * static_cast<std::size_t>(sh) * pixel_bytes;
    const std::size_t d_bytes = static_cast<std::size_t>(dw) * static_cast<std::size_t>(dh) * pixel_bytes;
    const std::uintptr_t s_begin = reinterpret_cast<std::uintptr_t>(src);
    const std::uintptr_t d_begin = reinterpret_cast<std::uintptr_t>(dst);
    const std::uintptr_t s_end = s_begin + s_bytes;
    const std::uintptr_t d_end = d_begin + d_bytes;
    if (s_end < s_begin || d_end < d_begin) return false;
    if (s_begin < d_end && d_begin < s_end) return false;
    return true;
}

// -----------------------------------------------------------------------------
// INTER_AREA (RGBA8, cn = 4)
// -----------------------------------------------------------------------------

struct DecimateAlpha {
    int si;
    int di;
    float alpha;
};

int compute_resize_area_tab(int ssize, int dsize, int cn, double scale, DecimateAlpha* tab) noexcept {
    int k = 0;
    for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1 = dx * scale;
        const double fsx2 = fsx1 + scale;
        const double cell_width = std::min(scale, ssize - fsx1);

        int sx1 = cv_ceil(fsx1);
        int sx2 = cv_floor(fsx2);

        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);

        if (sx1 - fsx1 > 1e-3) {
            tab[k].di = dx * cn;
            tab[k].si = (sx1 - 1) * cn;
            tab[k++].alpha = static_cast<float>((sx1 - fsx1) / cell_width);
        }

        for (int sx = sx1; sx < sx2; ++sx) {
            tab[k].di = dx * cn;
            tab[k].si = sx * cn;
            tab[k++].alpha = static_cast<float>(1.0 / cell_width);
        }

        if (fsx2 - sx2 > 1e-3) {
            tab[k].di = dx * cn;
            tab[k].si = sx2 * cn;
            tab[k++].alpha = static_cast<float>(
                std::min(std::min(fsx2 - sx2, 1.0), cell_width) / cell_width);
        }
    }
    return k;
}

void area_fast_2x2_rgba8(const unsigned char* src, int sw,
                         unsigned char* dst, int dw, int dh) noexcept {
    const std::size_t sstride = static_cast<std::size_t>(sw) * 4;
    const std::size_t dstride = static_cast<std::size_t>(dw) * 4;
    for (int dy = 0; dy < dh; ++dy) {
        const unsigned char* S0 = src + static_cast<std::size_t>(dy * 2) * sstride;
        const unsigned char* S1 = S0 + sstride;
        unsigned char* D = dst + static_cast<std::size_t>(dy) * dstride;
        for (int dx = 0; dx < dw; ++dx) {
            const int sx = dx * 8;
            const int d = dx * 4;
            for (int c = 0; c < 4; ++c) {
                const int sum = S0[sx + c] + S0[sx + 4 + c] + S1[sx + c] + S1[sx + 4 + c];
                D[d + c] = static_cast<unsigned char>((sum + 2) >> 2); // half-up
            }
        }
    }
}

void area_fast_int_rgba8(const unsigned char* src, int sw, int sh,
                         unsigned char* dst, int dw, int dh,
                         int iscale_x, int iscale_y) noexcept {
    const int area = iscale_x * iscale_y;
    const float scale = 1.f / static_cast<float>(area);
    const std::size_t sstride = static_cast<std::size_t>(sw) * 4;
    const std::size_t dstride = static_cast<std::size_t>(dw) * 4;

    for (int dy = 0; dy < dh; ++dy) {
        const int sy0 = dy * iscale_y;
        unsigned char* D = dst + static_cast<std::size_t>(dy) * dstride;
        for (int dx = 0; dx < dw; ++dx) {
            const int sx0 = dx * iscale_x;
            if (sy0 + iscale_y <= sh && sx0 + iscale_x <= sw) {
                std::int64_t sum[4] = {0, 0, 0, 0};
                for (int sy = 0; sy < iscale_y; ++sy) {
                    const unsigned char* S = src + static_cast<std::size_t>(sy0 + sy) * sstride +
                                             static_cast<std::size_t>(sx0) * 4;
                    for (int sx = 0; sx < iscale_x; ++sx) {
                        const int off = sx * 4;
                        sum[0] += S[off + 0];
                        sum[1] += S[off + 1];
                        sum[2] += S[off + 2];
                        sum[3] += S[off + 3];
                    }
                }
                const int d = dx * 4;
                D[d + 0] = saturate_u8(static_cast<float>(sum[0]) * scale);
                D[d + 1] = saturate_u8(static_cast<float>(sum[1]) * scale);
                D[d + 2] = saturate_u8(static_cast<float>(sum[2]) * scale);
                D[d + 3] = saturate_u8(static_cast<float>(sum[3]) * scale);
            } else {
                std::int64_t sum[4] = {0, 0, 0, 0};
                int count = 0;
                for (int sy = 0; sy < iscale_y && sy0 + sy < sh; ++sy) {
                    const unsigned char* S = src + static_cast<std::size_t>(sy0 + sy) * sstride;
                    for (int sx = 0; sx < iscale_x && sx0 + sx < sw; ++sx) {
                        const int off = (sx0 + sx) * 4;
                        sum[0] += S[off + 0];
                        sum[1] += S[off + 1];
                        sum[2] += S[off + 2];
                        sum[3] += S[off + 3];
                        ++count;
                    }
                }
                const int d = dx * 4;
                if (count > 0) {
                    const float inv_c = static_cast<float>(count);
                    D[d + 0] = saturate_u8(static_cast<float>(sum[0]) / inv_c);
                    D[d + 1] = saturate_u8(static_cast<float>(sum[1]) / inv_c);
                    D[d + 2] = saturate_u8(static_cast<float>(sum[2]) / inv_c);
                    D[d + 3] = saturate_u8(static_cast<float>(sum[3]) / inv_c);
                } else {
                    D[d + 0] = D[d + 1] = D[d + 2] = D[d + 3] = 0;
                }
            }
        }
    }
}

inline float muladd_unfused(float sum, float beta, float buf) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#else
#pragma STDC FP_CONTRACT OFF
#endif
    return sum + (beta * buf);
}

void area_generic_rgba8(const unsigned char* src, int sw, int sh,
                        unsigned char* dst, int dw, int dh,
                        double scale_x, double scale_y) {
    constexpr int cn = 4;
    const int dwidth = dw * cn;
    const std::size_t sstride = static_cast<std::size_t>(sw) * cn;
    const std::size_t dstride = static_cast<std::size_t>(dwidth);

    std::vector<DecimateAlpha> xtab(static_cast<std::size_t>(sw) * 2 + 2);
    std::vector<DecimateAlpha> ytab(static_cast<std::size_t>(sh) * 2 + 2);
    const int xtab_size = compute_resize_area_tab(sw, dw, cn, scale_x, xtab.data());
    const int ytab_size = compute_resize_area_tab(sh, dh, 1, scale_y, ytab.data());
    if (ytab_size == 0) return;

    std::vector<float> buf(static_cast<std::size_t>(dwidth), 0.f);
    std::vector<float> sum(static_cast<std::size_t>(dwidth), 0.f);

    int prev_dy = ytab[0].di;
    for (int j = 0; j < ytab_size; ++j) {
        const float beta = ytab[j].alpha;
        const int dy = ytab[j].di;
        const int sy = ytab[j].si;
        const unsigned char* S = src + static_cast<std::size_t>(sy) * sstride;

        std::fill(buf.begin(), buf.end(), 0.f);
        for (int k = 0; k < xtab_size; ++k) {
            const int sxn = xtab[k].si;
            const int dxn = xtab[k].di;
            const float alpha = xtab[k].alpha;
            buf[dxn + 0] = std::fmaf(static_cast<float>(S[sxn + 0]), alpha, buf[dxn + 0]);
            buf[dxn + 1] = std::fmaf(static_cast<float>(S[sxn + 1]), alpha, buf[dxn + 1]);
            buf[dxn + 2] = std::fmaf(static_cast<float>(S[sxn + 2]), alpha, buf[dxn + 2]);
            buf[dxn + 3] = std::fmaf(static_cast<float>(S[sxn + 3]), alpha, buf[dxn + 3]);
        }

        if (dy != prev_dy) {
            unsigned char* D = dst + static_cast<std::size_t>(prev_dy) * dstride;
            for (int dx = 0; dx < dwidth; ++dx) {
                D[dx] = saturate_u8(sum[dx]);
                sum[dx] = beta * buf[dx];
            }
            prev_dy = dy;
        } else {
            int dx = 0;
            for (; dx + 4 < dwidth; dx += 4) {
                sum[dx + 0] = muladd_unfused(sum[dx + 0], beta, buf[dx + 0]);
                sum[dx + 1] = muladd_unfused(sum[dx + 1], beta, buf[dx + 1]);
                sum[dx + 2] = muladd_unfused(sum[dx + 2], beta, buf[dx + 2]);
                sum[dx + 3] = muladd_unfused(sum[dx + 3], beta, buf[dx + 3]);
            }
            for (; dx < dwidth; ++dx) {
                sum[dx] = std::fmaf(beta, buf[dx], sum[dx]);
            }
        }
    }

    unsigned char* D = dst + static_cast<std::size_t>(prev_dy) * dstride;
    for (int dx = 0; dx < dwidth; ++dx) {
        D[dx] = saturate_u8(sum[dx]);
    }
}

void area_enlarge_rgba8(const unsigned char* src, int sw, int sh,
                        unsigned char* dst, int dw, int dh,
                        double inv_scale_x, double inv_scale_y,
                        double scale_x, double scale_y) {
    constexpr int cn = 4;
    const int dwidth = dw * cn;
    const std::size_t sstride = static_cast<std::size_t>(sw) * cn;
    const std::size_t dstride = static_cast<std::size_t>(dwidth);

    std::vector<int> xofs(static_cast<std::size_t>(dwidth));
    std::vector<short> ialpha(static_cast<std::size_t>(dwidth) * 2);
    int xmax = dw;

    for (int dx = 0; dx < dw; ++dx) {
        int sx = cv_floor(dx * scale_x);
        float fx = static_cast<float>((dx + 1) - (sx + 1) * inv_scale_x);
        fx = fx <= 0.f ? 0.f : fx - cv_floor(fx);

        if (sx < 0) {
            fx = 0.f;
            sx = 0;
        }
        if (sx + 1 >= sw) {
            xmax = std::min(xmax, dx);
            if (sx >= sw - 1) {
                fx = 0.f;
                sx = sw - 1;
            }
        }

        for (int k = 0; k < cn; ++k) {
            xofs[dx * cn + k] = sx * cn + k;
        }

        const short a0 = saturate_s16((1.f - fx) * kCoefScale);
        const short a1 = saturate_s16(fx * kCoefScale);
        for (int k = 0; k < cn; ++k) {
            ialpha[(dx * cn + k) * 2 + 0] = a0;
            ialpha[(dx * cn + k) * 2 + 1] = a1;
        }
    }
    xmax *= cn;

    std::vector<int> yofs(static_cast<std::size_t>(dh));
    std::vector<short> ibeta(static_cast<std::size_t>(dh) * 2);
    for (int dy = 0; dy < dh; ++dy) {
        const int sy = cv_floor(dy * scale_y);
        float fy = static_cast<float>((dy + 1) - (sy + 1) * inv_scale_y);
        fy = fy <= 0.f ? 0.f : fy - cv_floor(fy);

        yofs[dy] = sy;
        ibeta[dy * 2 + 0] = saturate_s16((1.f - fy) * kCoefScale);
        ibeta[dy * 2 + 1] = saturate_s16(fy * kCoefScale);
    }

    auto hresize_row = [&](const unsigned char* S, int* D) noexcept {
        int dx = 0;
        for (; dx < xmax; ++dx) {
            const int sx = xofs[dx];
            D[dx] = S[sx] * ialpha[dx * 2] + S[sx + cn] * ialpha[dx * 2 + 1];
        }
        for (; dx < dwidth; ++dx) {
            D[dx] = S[xofs[dx]] * kCoefScale;
        }
    };

    std::vector<int> rows[2] = {
        std::vector<int>(static_cast<std::size_t>(dwidth)),
        std::vector<int>(static_cast<std::size_t>(dwidth))
    };
    int prev_sy[2] = {-1, -1};

    for (int dy = 0; dy < dh; ++dy) {
        const int sy[2] = {
            clip_index(yofs[dy], sh),
            clip_index(yofs[dy] + 1, sh)
        };
        const int* row_ptrs[2] = {nullptr, nullptr};

        for (int k = 0; k < 2; ++k) {
            int slot = -1;
            for (int s = 0; s < 2; ++s) {
                if (prev_sy[s] == sy[k]) {
                    slot = s;
                    break;
                }
            }
            if (slot < 0) {
                slot = (prev_sy[0] != sy[0] && prev_sy[0] != sy[1]) ? 0 : 1;
                hresize_row(src + static_cast<std::size_t>(sy[k]) * sstride, rows[slot].data());
                prev_sy[slot] = sy[k];
            }
            row_ptrs[k] = rows[slot].data();
        }

        const int* S0 = row_ptrs[0];
        const int* S1 = row_ptrs[1];
        const short b0 = ibeta[dy * 2 + 0];
        const short b1 = ibeta[dy * 2 + 1];
        unsigned char* D = dst + static_cast<std::size_t>(dy) * dstride;

        // Matches VResizeLinearVec_32s8u and scalar VResizeLinear<uchar, int, short>
        for (int x = 0; x < dwidth; ++x) {
            const int t0 = (b0 * (S0[x] >> 4)) >> 16;
            const int t1 = (b1 * (S1[x] >> 4)) >> 16;
            D[x] = saturate_u8((t0 + t1 + 2) >> 2);
        }
    }
}

// -----------------------------------------------------------------------------
// INTER_CUBIC (RGB8, cn = 3)
// -----------------------------------------------------------------------------

inline void interpolate_cubic(float x, float* coeffs) noexcept {
    constexpr float A = -0.75f;
    coeffs[0] = ((A * (x + 1.f) - 5.f * A) * (x + 1.f) + 8.f * A) * (x + 1.f) - 4.f * A;
    coeffs[1] = ((A + 2.f) * x - (A + 3.f)) * x * x + 1.f;
    coeffs[2] = ((A + 2.f) * (1.f - x) - (A + 3.f)) * (1.f - x) * (1.f - x) + 1.f;
    coeffs[3] = 1.f - coeffs[0] - coeffs[1] - coeffs[2];
}

void cubic_generic_rgb8(const unsigned char* src, int sw, int sh,
                        unsigned char* dst, int dw, int dh,
                        double scale_x, double scale_y) {
    constexpr int cn = 3;
    const int swidth = sw * cn;
    const int dwidth = dw * cn;
    const std::size_t sstride = static_cast<std::size_t>(swidth);
    const std::size_t dstride = static_cast<std::size_t>(dwidth);

    std::vector<int> xofs(static_cast<std::size_t>(dwidth));
    std::vector<short> ialpha(static_cast<std::size_t>(dwidth) * 4);
    int xmin = 0;
    int xmax = dw;

    for (int dx = 0; dx < dw; ++dx) {
        float fx = static_cast<float>((dx + 0.5) * scale_x - 0.5);
        const int sx = cv_floor(fx);
        fx -= sx;

        if (sx < 1) {
            xmin = dx + 1;
        }
        if (sx + 2 >= sw) {
            xmax = std::min(xmax, dx);
        }

        for (int k = 0; k < cn; ++k) {
            xofs[dx * cn + k] = sx * cn + k;
        }

        float cbuf[4];
        interpolate_cubic(fx, cbuf);
        short ia[4];
        for (int k = 0; k < 4; ++k) {
            ia[k] = saturate_s16(cbuf[k] * kCoefScale);
        }
        for (int c = 0; c < cn; ++c) {
            for (int k = 0; k < 4; ++k) {
                ialpha[(dx * cn + c) * 4 + k] = ia[k];
            }
        }
    }
    xmin *= cn;
    xmax *= cn;

    std::vector<int> yofs(static_cast<std::size_t>(dh));
    std::vector<short> ibeta(static_cast<std::size_t>(dh) * 4);
    for (int dy = 0; dy < dh; ++dy) {
        float fy = static_cast<float>((dy + 0.5) * scale_y - 0.5);
        const int sy = cv_floor(fy);
        fy -= sy;

        yofs[dy] = sy;
        float cbuf[4];
        interpolate_cubic(fy, cbuf);
        for (int k = 0; k < 4; ++k) {
            ibeta[dy * 4 + k] = saturate_s16(cbuf[k] * kCoefScale);
        }
    }

    auto hresize_row = [&](const unsigned char* S, int* D) noexcept {
        const short* alpha = ialpha.data();
        int dx = 0;
        int limit = xmin;
        for (;;) {
            for (; dx < limit; ++dx, alpha += 4) {
                const int sx = xofs[dx] - cn;
                int v = 0;
                for (int j = 0; j < 4; ++j) {
                    int sxj = sx + j * cn;
                    if (static_cast<unsigned>(sxj) >= static_cast<unsigned>(swidth)) {
                        while (sxj < 0) sxj += cn;
                        while (sxj >= swidth) sxj -= cn;
                    }
                    v += S[sxj] * alpha[j];
                }
                D[dx] = v;
            }
            if (limit == dwidth) break;
            for (; dx < xmax; ++dx, alpha += 4) {
                const int sx = xofs[dx];
                D[dx] = S[sx - cn] * alpha[0] + S[sx] * alpha[1] +
                        S[sx + cn] * alpha[2] + S[sx + cn * 2] * alpha[3];
            }
            limit = dwidth;
        }
    };

    std::vector<int> rows[4] = {
        std::vector<int>(static_cast<std::size_t>(dwidth)),
        std::vector<int>(static_cast<std::size_t>(dwidth)),
        std::vector<int>(static_cast<std::size_t>(dwidth)),
        std::vector<int>(static_cast<std::size_t>(dwidth))
    };
    int prev_sy[4] = {-1, -1, -1, -1};

    constexpr float kInvQ22 = 1.f / static_cast<float>(kCoefScale * kCoefScale);
    const int simd_end = dwidth & ~7; // complete groups of 8 (VTraits<v_int16>::vlanes())

    for (int dy = 0; dy < dh; ++dy) {
        const int sy0 = yofs[dy] - 1;
        const int sy[4] = {
            clip_index(sy0 + 0, sh),
            clip_index(sy0 + 1, sh),
            clip_index(sy0 + 2, sh),
            clip_index(sy0 + 3, sh)
        };
        const int* row_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};

        for (int k = 0; k < 4; ++k) {
            int slot = -1;
            for (int s = 0; s < 4; ++s) {
                if (prev_sy[s] == sy[k]) {
                    slot = s;
                    break;
                }
            }
            if (slot < 0) {
                for (int s = 0; s < 4; ++s) {
                    if (prev_sy[s] != sy[0] && prev_sy[s] != sy[1] &&
                        prev_sy[s] != sy[2] && prev_sy[s] != sy[3]) {
                        slot = s;
                        break;
                    }
                }
                hresize_row(src + static_cast<std::size_t>(sy[k]) * sstride, rows[slot].data());
                prev_sy[slot] = sy[k];
            }
            row_ptrs[k] = rows[slot].data();
        }

        const int* S0 = row_ptrs[0];
        const int* S1 = row_ptrs[1];
        const int* S2 = row_ptrs[2];
        const int* S3 = row_ptrs[3];
        const short* beta = &ibeta[dy * 4];
        unsigned char* D = dst + static_cast<std::size_t>(dy) * dstride;

        // ARM64 VResizeCubicVec_32s8u: reverse nested float FMA + nearest-even
        const float fb0 = beta[0] * kInvQ22;
        const float fb1 = beta[1] * kInvQ22;
        const float fb2 = beta[2] * kInvQ22;
        const float fb3 = beta[3] * kInvQ22;

        int x = 0;
        for (; x < simd_end; ++x) {
            float v = static_cast<float>(S3[x]) * fb3;
            v = std::fmaf(static_cast<float>(S2[x]), fb2, v);
            v = std::fmaf(static_cast<float>(S1[x]), fb1, v);
            v = std::fmaf(static_cast<float>(S0[x]), fb0, v);
            D[x] = saturate_u8(cv_round_even(v));
        }

        // Scalar tail: FixedPtCast<int, uchar, 22> (half-up)
        const int ib0 = beta[0];
        const int ib1 = beta[1];
        const int ib2 = beta[2];
        const int ib3 = beta[3];
        for (; x < dwidth; ++x) {
            const int v = S0[x] * ib0 + S1[x] * ib1 + S2[x] * ib2 + S3[x] * ib3;
            D[x] = saturate_u8((v + (1 << 21)) >> 22);
        }
    }
}

// -----------------------------------------------------------------------------
// INTER_LINEAR (RGB32F, cn = 3)
// -----------------------------------------------------------------------------

void linear_fast_2x2_rgb32(const float* src, int sw,
                           float* dst, int dw, int dh) noexcept {
    const std::size_t sstride = static_cast<std::size_t>(sw) * 3;
    const std::size_t dstride = static_cast<std::size_t>(dw) * 3;
    for (int dy = 0; dy < dh; ++dy) {
        const float* S0 = src + static_cast<std::size_t>(dy * 2) * sstride;
        const float* S1 = S0 + sstride;
        float* D = dst + static_cast<std::size_t>(dy) * dstride;
        for (int dx = 0; dx < dw; ++dx) {
            const int sx = dx * 6;
            const int d = dx * 3;
            for (int c = 0; c < 3; ++c) {
                D[d + c] = (S0[sx + c] + S0[sx + 3 + c] + S1[sx + c] + S1[sx + 3 + c]) * 0.25f;
            }
        }
    }
}

void linear_generic_rgb32(const float* src, int sw, int sh,
                          float* dst, int dw, int dh,
                          double scale_x, double scale_y) {
    constexpr int cn = 3;
    const int dwidth = dw * cn;
    const std::size_t sstride = static_cast<std::size_t>(sw) * cn;
    const std::size_t dstride = static_cast<std::size_t>(dwidth);

    std::vector<int> xofs(static_cast<std::size_t>(dwidth));
    std::vector<float> alpha(static_cast<std::size_t>(dwidth) * 2);
    int xmax = dw;

    for (int dx = 0; dx < dw; ++dx) {
        float fx = static_cast<float>((dx + 0.5) * scale_x - 0.5);
        int sx = cv_floor(fx);
        fx -= sx;

        if (sx < 0) {
            fx = 0.f;
            sx = 0;
        }
        if (sx + 1 >= sw) {
            xmax = std::min(xmax, dx);
            if (sx >= sw - 1) {
                fx = 0.f;
                sx = sw - 1;
            }
        }

        for (int k = 0; k < cn; ++k) {
            xofs[dx * cn + k] = sx * cn + k;
        }

        const float a0 = 1.f - fx;
        const float a1 = fx;
        for (int k = 0; k < cn; ++k) {
            alpha[(dx * cn + k) * 2 + 0] = a0;
            alpha[(dx * cn + k) * 2 + 1] = a1;
        }
    }
    xmax *= cn;

    std::vector<int> yofs(static_cast<std::size_t>(dh));
    std::vector<float> beta(static_cast<std::size_t>(dh) * 2);
    for (int dy = 0; dy < dh; ++dy) {
        float fy = static_cast<float>((dy + 0.5) * scale_y - 0.5);
        const int sy = cv_floor(fy);
        fy -= sy;

        yofs[dy] = sy;
        beta[dy * 2 + 0] = 1.f - fy;
        beta[dy * 2 + 1] = fy;
    }

    auto hresize_row = [&](const float* S, float* D) noexcept {
        int dx = 0;
#if defined(__aarch64__)
        // Matches HResizeLinearVec_X4<float, float, float, v_float32>
        const int len0 = xmax & ~3;
        for (; dx < len0; dx += 4) {
            const int sx0 = xofs[dx + 0];
            const int sx1 = xofs[dx + 1];
            const int sx2 = xofs[dx + 2];
            const int sx3 = xofs[dx + 3];
            const float32x4x2_t a = vld2q_f32(&alpha[dx * 2]);
            const float s0_arr[4] = {S[sx0], S[sx1], S[sx2], S[sx3]};
            const float s1_arr[4] = {S[sx0 + cn], S[sx1 + cn], S[sx2 + cn], S[sx3 + cn]};
            const float32x4_t s0 = vld1q_f32(s0_arr);
            const float32x4_t s1 = vld1q_f32(s1_arr);
            vst1q_f32(&D[dx], vaddq_f32(vmulq_f32(s0, a.val[0]), vmulq_f32(s1, a.val[1])));
        }
#endif
        for (; dx < xmax; ++dx) {
            const int sx = xofs[dx];
            D[dx] = S[sx] * alpha[dx * 2] + S[sx + cn] * alpha[dx * 2 + 1];
        }
        for (; dx < dwidth; ++dx) {
            D[dx] = S[xofs[dx]];
        }
    };

    std::vector<float> rows[2] = {
        std::vector<float>(static_cast<std::size_t>(dwidth)),
        std::vector<float>(static_cast<std::size_t>(dwidth))
    };
    int prev_sy[2] = {-1, -1};
    const int v_simd_end = dwidth & ~3; // VTraits<v_float32>::vlanes() == 4

    for (int dy = 0; dy < dh; ++dy) {
        const int sy[2] = {
            clip_index(yofs[dy], sh),
            clip_index(yofs[dy] + 1, sh)
        };
        const float* row_ptrs[2] = {nullptr, nullptr};

        for (int k = 0; k < 2; ++k) {
            int slot = -1;
            for (int s = 0; s < 2; ++s) {
                if (prev_sy[s] == sy[k]) {
                    slot = s;
                    break;
                }
            }
            if (slot < 0) {
                slot = (prev_sy[0] != sy[0] && prev_sy[0] != sy[1]) ? 0 : 1;
                hresize_row(src + static_cast<std::size_t>(sy[k]) * sstride, rows[slot].data());
                prev_sy[slot] = sy[k];
            }
            row_ptrs[k] = rows[slot].data();
        }

        const float* S0 = row_ptrs[0];
        const float* S1 = row_ptrs[1];
        const float b0 = beta[dy * 2 + 0];
        const float b1 = beta[dy * 2 + 1];
        float* D = dst + static_cast<std::size_t>(dy) * dstride;

        // Matches VResizeLinearVec_32f: v_muladd(S0, b0, v_mul(S1, b1))
        int x = 0;
        for (; x < v_simd_end; ++x) {
            D[x] = std::fmaf(S0[x], b0, S1[x] * b1);
        }
        // Scalar tail of VResizeLinear<float, float, float>
        for (; x < dwidth; ++x) {
            D[x] = S0[x] * b0 + S1[x] * b1;
        }
    }
}

} // namespace

extern "C" {

int area_rgba8(const unsigned char* src, int sw, int sh,
               unsigned char* dst, int dw, int dh) {
    if (!validate_args(src, sw, sh, dst, dw, dh, 4)) return -1;
    try {
        if (sw == dw && sh == dh) {
            std::memcpy(dst, src, static_cast<std::size_t>(sw) * static_cast<std::size_t>(sh) * 4);
            return 0;
        }

        const double inv_scale_x = static_cast<double>(dw) / sw;
        const double inv_scale_y = static_cast<double>(dh) / sh;
        const double scale_x = 1.0 / inv_scale_x;
        const double scale_y = 1.0 / inv_scale_y;
        const int iscale_x = cv_round_even(scale_x);
        const int iscale_y = cv_round_even(scale_y);
        const bool is_area_fast = std::abs(scale_x - iscale_x) < DBL_EPSILON &&
                                  std::abs(scale_y - iscale_y) < DBL_EPSILON;

        if (scale_x >= 1.0 && scale_y >= 1.0) {
            if (is_area_fast) {
                if (iscale_x == 2 && iscale_y == 2) {
                    area_fast_2x2_rgba8(src, sw, dst, dw, dh);
                } else {
                    area_fast_int_rgba8(src, sw, sh, dst, dw, dh, iscale_x, iscale_y);
                }
            } else {
                area_generic_rgba8(src, sw, sh, dst, dw, dh, scale_x, scale_y);
            }
        } else {
            area_enlarge_rgba8(src, sw, sh, dst, dw, dh, inv_scale_x, inv_scale_y, scale_x, scale_y);
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

int cubic_rgb8(const unsigned char* src, int sw, int sh,
               unsigned char* dst, int dw, int dh) {
    if (!validate_args(src, sw, sh, dst, dw, dh, 3)) return -1;
    try {
        if (sw == dw && sh == dh) {
            std::memcpy(dst, src, static_cast<std::size_t>(sw) * static_cast<std::size_t>(sh) * 3);
            return 0;
        }

        const double inv_scale_x = static_cast<double>(dw) / sw;
        const double inv_scale_y = static_cast<double>(dh) / sh;
        const double scale_x = 1.0 / inv_scale_x;
        const double scale_y = 1.0 / inv_scale_y;

        cubic_generic_rgb8(src, sw, sh, dst, dw, dh, scale_x, scale_y);
        return 0;
    } catch (...) {
        return -2;
    }
}

int linear_rgb32(const float* src, int sw, int sh,
                 float* dst, int dw, int dh) {
    if (!validate_args(src, sw, sh, dst, dw, dh, 3 * sizeof(float))) return -1;
    try {
        if (sw == dw && sh == dh) {
            std::memcpy(dst, src, static_cast<std::size_t>(sw) * static_cast<std::size_t>(sh) * 3 * sizeof(float));
            return 0;
        }

        const double inv_scale_x = static_cast<double>(dw) / sw;
        const double inv_scale_y = static_cast<double>(dh) / sh;
        const double scale_x = 1.0 / inv_scale_x;
        const double scale_y = 1.0 / inv_scale_y;
        const int iscale_x = cv_round_even(scale_x);
        const int iscale_y = cv_round_even(scale_y);
        const bool is_area_fast = std::abs(scale_x - iscale_x) < DBL_EPSILON &&
                                  std::abs(scale_y - iscale_y) < DBL_EPSILON;

        if (is_area_fast && iscale_x == 2 && iscale_y == 2) {
            linear_fast_2x2_rgb32(src, sw, dst, dw, dh);
        } else {
            linear_generic_rgb32(src, sw, sh, dst, dw, dh, scale_x, scale_y);
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

} // extern "C"
