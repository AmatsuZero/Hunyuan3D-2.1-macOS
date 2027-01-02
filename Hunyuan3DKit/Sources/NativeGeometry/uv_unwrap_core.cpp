#include "NativeGeometry.h"
#include "third_party/xatlas/xatlas.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

bool validate_inputs(
    const float *positions, uint32_t vertex_count,
    const uint32_t *indices, uint32_t index_count,
    const h3d_uv_unwrap_result *out_result
) {
    if (!positions || !indices || !out_result) {
        return false;
    }
    if (vertex_count == 0 || index_count == 0 || (index_count % 3) != 0) {
        return false;
    }
    const uint64_t pos_count = static_cast<uint64_t>(vertex_count) * 3ULL;
    for (uint64_t i = 0; i < pos_count; ++i) {
        if (!std::isfinite(positions[i])) {
            return false;
        }
    }
    for (uint32_t i = 0; i < index_count; ++i) {
        if (indices[i] >= vertex_count) {
            return false;
        }
    }
    return true;
}

} // namespace

extern "C" int h3d_uv_unwrap(
    const float *positions, uint32_t vertex_count,
    const uint32_t *indices, uint32_t index_count,
    h3d_uv_unwrap_result *out_result
) {
    if (out_result) {
        std::memset(out_result, 0, sizeof(*out_result));
    }
    if (!validate_inputs(positions, vertex_count, indices, index_count, out_result)) {
        return 1;
    }

    xatlas::Atlas *atlas = xatlas::Create();
    if (!atlas) {
        return 2;
    }

    xatlas::MeshDecl decl;
    decl.vertexCount = vertex_count;
    decl.vertexPositionData = positions;
    decl.vertexPositionStride = sizeof(float) * 3;
    decl.indexCount = index_count;
    decl.indexData = indices;
    decl.indexFormat = xatlas::IndexFormat::UInt32;

    if (xatlas::AddMesh(atlas, decl, 1) != xatlas::AddMeshError::Success) {
        xatlas::Destroy(atlas);
        return 3;
    }

    xatlas::Generate(atlas);

    if (atlas->meshCount != 1 || atlas->width == 0 || atlas->height == 0) {
        xatlas::Destroy(atlas);
        return 4;
    }

    const xatlas::Mesh &mesh = atlas->meshes[0];
    if (mesh.vertexCount == 0 || mesh.indexCount == 0 || (mesh.indexCount % 3) != 0) {
        xatlas::Destroy(atlas);
        return 5;
    }

    uint32_t *vmapping = static_cast<uint32_t *>(std::malloc(sizeof(uint32_t) * mesh.vertexCount));
    uint32_t *out_indices = static_cast<uint32_t *>(std::malloc(sizeof(uint32_t) * mesh.indexCount));
    float *out_uvs = static_cast<float *>(std::malloc(sizeof(float) * 2 * mesh.vertexCount));
    if (!vmapping || !out_indices || !out_uvs) {
        std::free(vmapping);
        std::free(out_indices);
        std::free(out_uvs);
        xatlas::Destroy(atlas);
        return 6;
    }

    const float inv_w = 1.0f / static_cast<float>(atlas->width);
    const float inv_h = 1.0f / static_cast<float>(atlas->height);
    for (uint32_t i = 0; i < mesh.vertexCount; ++i) {
        const xatlas::Vertex &v = mesh.vertexArray[i];
        if (v.xref >= vertex_count) {
            std::free(vmapping);
            std::free(out_indices);
            std::free(out_uvs);
            xatlas::Destroy(atlas);
            return 7;
        }
        vmapping[i] = v.xref;
        float u = v.uv[0] * inv_w;
        float w = v.uv[1] * inv_h;
        if (!std::isfinite(u) || !std::isfinite(w)) {
            std::free(vmapping);
            std::free(out_indices);
            std::free(out_uvs);
            xatlas::Destroy(atlas);
            return 8;
        }
        if (u < 0.0f) u = 0.0f;
        if (u > 1.0f) u = 1.0f;
        if (w < 0.0f) w = 0.0f;
        if (w > 1.0f) w = 1.0f;
        out_uvs[i * 2 + 0] = u;
        out_uvs[i * 2 + 1] = w;
    }
    std::memcpy(out_indices, mesh.indexArray, sizeof(uint32_t) * mesh.indexCount);

    out_result->vertex_mapping = vmapping;
    out_result->indices = out_indices;
    out_result->uvs = out_uvs;
    out_result->out_vertex_count = mesh.vertexCount;
    out_result->out_index_count = mesh.indexCount;
    out_result->atlas_width = atlas->width;
    out_result->atlas_height = atlas->height;
    out_result->chart_count = atlas->chartCount;

    xatlas::Destroy(atlas);
    return 0;
}

extern "C" void h3d_uv_unwrap_free(h3d_uv_unwrap_result *result) {
    if (!result) {
        return;
    }
    std::free(result->vertex_mapping);
    std::free(result->indices);
    std::free(result->uvs);
    std::memset(result, 0, sizeof(*result));
}
