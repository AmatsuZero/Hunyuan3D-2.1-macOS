#include <metal_stdlib>
using namespace metal;

// Keep the exponent as a run-time operand as it is in MLX's Power binary kernel.
kernel void normPow(device const float *input [[buffer(0)]],
                    device float *squared [[buffer(1)]],
                    constant float &exponent [[buffer(2)]],
                    uint index [[thread_position_in_grid]]) {
    squared[index] = metal::pow(input[index], exponent);
}
