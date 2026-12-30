// Adapted from MLX 0.32.4. Copyright © 2023 Apple Inc.
// Copyright (c) 2015-2023 Norbert Juffa. All rights reserved.
// See ReferenceGelu-LICENSE.txt for the MIT and BSD notices and provenance.
#include <metal_stdlib>
using namespace metal;

// Only the negative tail of erf uses expm1. The Quality capture uses the
// high part of ln(2) alone for range reduction. A second correction changes
// the FP32 gate before the attention caches are rounded to FP16.
static inline float negativeExpm1(float argument) {
    float exponent = fma(1.442695f, argument, 12582912.0f) - 12582912.0f;
    float reduced = fma(exponent, -6.93145752e-1f, argument);
    float poly = fma(1.97350979e-4f, reduced, 1.39309070e-3f);
    poly = fma(poly, reduced, 8.33343994e-3f);
    poly = fma(poly, reduced, 4.16668020e-2f);
    poly = fma(poly, reduced, 1.66666716e-1f);
    poly = fma(poly, reduced, 4.99999970e-1f);
    float residual = fma(poly, reduced * reduced, reduced);
    float scale = ldexp(0.5f, int(exponent));
    float offset = scale - 0.5f;
    float correction = (scale - offset) - 0.5f;
    return 2.0f * (fma(residual, scale, correction) + offset);
}

static inline float referenceErf(float value) {
    float magnitude = abs(value);
    if (magnitude >= 6.0f) return copysign(1.0f, value);
    float square = value * value;
    if (magnitude <= 0.927734375f) {
        float poly = fma(-5.96761703e-4f, square, 4.99119423e-3f);
        poly = fma(poly, square, -2.67681349e-2f);
        poly = fma(poly, square, 1.12819925e-1f);
        poly = fma(poly, square, -3.76125336e-1f);
        poly = fma(poly, square, 1.28379166e-1f);
        return fma(poly, value, value);
    }
    float high = fma(-1.72853470e-5f, magnitude, 3.83197126e-4f);
    float low = fma(-3.88396438e-3f, magnitude, 2.42546219e-2f);
    float poly = fma(high, square, low);
    poly = fma(poly, magnitude, -1.06777877e-1f);
    poly = fma(poly, magnitude, -6.34846687e-1f);
    poly = fma(poly, magnitude, -1.28717512e-1f);
    float tail = fma(poly, magnitude, -magnitude);
    return copysign(-negativeExpm1(tail), value);
}

kernel void referenceGelu(device const float *projection [[buffer(0)]],
                          device float *output [[buffer(1)]],
                          constant uint &width [[buffer(2)]],
                          uint index [[thread_position_in_grid]]) {
    // The gate occupies the second half of each projected row.
    uint row = index / width;
    float gate = projection[index + (row + 1) * width];
    float scaled = gate / 0x1.6a09e6p+0f;
    output[index] = gate * (1.0f + referenceErf(scaled)) / 2.0f;
}
