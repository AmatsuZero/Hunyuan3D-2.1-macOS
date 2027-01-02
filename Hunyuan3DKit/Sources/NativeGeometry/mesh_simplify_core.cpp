#include "NativeGeometry.h"
#include "third_party/meshoptimizer/meshoptimizer.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr uint32_t kMaxVertices = 2'000'000;
constexpr uint32_t kMaxIndices = 12'000'000;
} // namespace

extern "C" int h3d_mesh_simplify(
    const float *positions, uint32_t vertex_count,
    const uint32_t *indices, uint32_t index_count,
    uint32_t target_index_count,
    float target_error,
    h3d_mesh_simplify_result *out_result
) {
    if (!out_result) {
        return -1;
    }
    std::memset(out_result, 0, sizeof(*out_result));

    if (!positions || !indices || vertex_count == 0 || index_count == 0 ||
        (index_count % 3) != 0 || vertex_count > kMaxVertices || index_count > kMaxIndices) {
        return -2;
    }
    if (!std::isfinite(target_error) || target_error < 0.0f) {
        return -3;
    }
    for (uint32_t i = 0; i < vertex_count * 3; ++i) {
        if (!std::isfinite(positions[i])) {
            return -4;
        }
    }
    for (uint32_t i = 0; i < index_count; ++i) {
        if (indices[i] >= vertex_count) {
            return -5;
        }
    }

    // 1. Weld duplicate positions and compact indices.
    std::vector<uint32_t> remap(vertex_count);
    size_t unique_vertices = meshopt_generateVertexRemap(
        remap.data(), indices, index_count, positions, vertex_count, sizeof(float) * 3
    );
    std::vector<uint32_t> work_indices(index_count);
    meshopt_remapIndexBuffer(work_indices.data(), indices, index_count, remap.data());
    std::vector<float> work_positions(unique_vertices * 3);
    meshopt_remapVertexBuffer(
        work_positions.data(), positions, vertex_count, sizeof(float) * 3, remap.data()
    );

    // 2. Simplify when caller requests fewer indices than currently present.
    std::vector<uint32_t> simplified_indices;
    const uint32_t clamped_target = (target_index_count / 3) * 3;
    if (clamped_target > 0 && clamped_target < index_count) {
        simplified_indices.resize(index_count);
        size_t lod_count = meshopt_simplify(
            simplified_indices.data(),
            work_indices.data(),
            index_count,
            work_positions.data(),
            unique_vertices,
            sizeof(float) * 3,
            clamped_target,
            target_error,
            0,
            nullptr
        );
        if (lod_count == 0 || (lod_count % 3) != 0) {
            return -6;
        }
        simplified_indices.resize(lod_count);
    } else {
        simplified_indices = std::move(work_indices);
    }

    // 3. Compact away unused vertices after simplification.
    std::vector<float> final_positions(unique_vertices * 3);
    std::vector<uint32_t> final_indices(simplified_indices.size());
    std::vector<uint32_t> compact_remap(unique_vertices, ~0u);
    uint32_t final_vertex_count = 0;
    for (size_t i = 0; i < simplified_indices.size(); ++i) {
        uint32_t old_idx = simplified_indices[i];
        if (compact_remap[old_idx] == ~0u) {
            compact_remap[old_idx] = final_vertex_count;
            std::memcpy(
                final_positions.data() + static_cast<size_t>(final_vertex_count) * 3,
                work_positions.data() + static_cast<size_t>(old_idx) * 3,
                sizeof(float) * 3
            );
            ++final_vertex_count;
        }
        final_indices[i] = compact_remap[old_idx];
    }
    if (final_vertex_count == 0 || final_indices.empty()) {
        return -7;
    }

    float *out_pos = static_cast<float *>(std::malloc(sizeof(float) * static_cast<size_t>(final_vertex_count) * 3));
    uint32_t *out_idx = static_cast<uint32_t *>(std::malloc(sizeof(uint32_t) * final_indices.size()));
    if (!out_pos || !out_idx) {
        std::free(out_pos);
        std::free(out_idx);
        return -8;
    }
    std::memcpy(out_pos, final_positions.data(), sizeof(float) * static_cast<size_t>(final_vertex_count) * 3);
    std::memcpy(out_idx, final_indices.data(), sizeof(uint32_t) * final_indices.size());

    out_result->positions = out_pos;
    out_result->indices = out_idx;
    out_result->out_vertex_count = final_vertex_count;
    out_result->out_index_count = static_cast<uint32_t>(final_indices.size());
    return 0;
}

extern "C" void h3d_mesh_simplify_free(h3d_mesh_simplify_result *result) {
    if (!result) {
        return;
    }
    std::free(result->positions);
    std::free(result->indices);
    std::memset(result, 0, sizeof(*result));
}
