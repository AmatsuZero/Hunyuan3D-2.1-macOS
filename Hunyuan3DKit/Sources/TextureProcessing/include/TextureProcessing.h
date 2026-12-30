#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

int area_rgba8(const unsigned char *src, int sw, int sh, unsigned char *dst, int dw, int dh);
int cubic_rgb8(const unsigned char *src, int sw, int sh, unsigned char *dst, int dw, int dh);
int linear_rgb32(const float *src, int sw, int sh, float *dst, int dw, int dh);
int depth_canny_u8(const unsigned char *input, int width, int height, unsigned char *output);
int uv_inpaint_ns3_u8(const unsigned char *rgb, const unsigned char *hole, int width, int height, unsigned char *out);
int maximum8(const void *input, size_t width, size_t height, void *output, size_t kernel_size);

#ifdef __cplusplus
}
#endif
