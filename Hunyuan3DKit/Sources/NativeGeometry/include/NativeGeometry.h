#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Packed RGB32 and uint8 mask. Outputs must be separate, caller-owned buffers. */
int h3d_mesh_inpaint_smooth(
    const float *texture, const uint8_t *mask, int width, int height,
    const float *positions, int position_count, const float *uvs, int uv_count,
    const int *pos_indices, const int *uv_indices, int face_count,
    float *result_texture, uint8_t *result_mask
);

#ifdef __cplusplus
}
#endif
