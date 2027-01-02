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

/* Output buffers allocated by h3d_uv_unwrap; release with h3d_uv_unwrap_free. */
typedef struct h3d_uv_unwrap_result {
    uint32_t *vertex_mapping; /* out_vertex_count entries: index into input positions */
    uint32_t *indices;        /* out_index_count entries: triangle indices */
    float *uvs;               /* out_vertex_count * 2 normalized [0, 1] UV pairs */
    uint32_t out_vertex_count;
    uint32_t out_index_count;
    uint32_t atlas_width;
    uint32_t atlas_height;
    uint32_t chart_count;
} h3d_uv_unwrap_result;

/* Parameterize a triangle mesh using MIT-licensed xatlas.
 * Returns 0 on success, non-zero on invalid input or parameterization failure. */
int h3d_uv_unwrap(
    const float *positions, uint32_t vertex_count,
    const uint32_t *indices, uint32_t index_count,
    h3d_uv_unwrap_result *out_result
);

void h3d_uv_unwrap_free(h3d_uv_unwrap_result *result);

/* Output buffers allocated by h3d_mesh_simplify; release with h3d_mesh_simplify_free. */
typedef struct h3d_mesh_simplify_result {
    float *positions;          /* out_vertex_count * 3 XYZ floats */
    uint32_t *indices;         /* out_index_count triangle indices */
    uint32_t out_vertex_count;
    uint32_t out_index_count;
} h3d_mesh_simplify_result;

/* Weld duplicate vertices, simplify to target_index_count (if smaller than input),
 * and compact unused vertices using MIT-licensed meshoptimizer (zero GPL).
 * Returns 0 on success, non-zero on invalid input or failure. */
int h3d_mesh_simplify(
    const float *positions, uint32_t vertex_count,
    const uint32_t *indices, uint32_t index_count,
    uint32_t target_index_count,
    float target_error,
    h3d_mesh_simplify_result *out_result
);

void h3d_mesh_simplify_free(h3d_mesh_simplify_result *result);

#ifdef __cplusplus
}
#endif
