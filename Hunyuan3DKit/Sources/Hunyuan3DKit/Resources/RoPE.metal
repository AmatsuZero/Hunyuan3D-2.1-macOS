#include <metal_stdlib>
using namespace metal;

kernel void rotaryFrequencies(constant float &base [[buffer(0)]],
                              device float *output [[buffer(1)]],
                              constant uint &count [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    output[i] = 1.0f / metal::pow(base, float(i) / float(count));
}
