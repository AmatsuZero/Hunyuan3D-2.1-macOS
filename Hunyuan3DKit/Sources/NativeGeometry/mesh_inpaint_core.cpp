#include "NativeGeometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

// Extracted from hy3dpaint/DifferentiableRenderer/mesh_inpaint_processor.cpp.
using namespace std;
namespace {
struct MeshData {
    int texture_height, texture_width, texture_channel, vtx_num, face_count;
    const float *texture_ptr;
    const uint8_t *mask_ptr;
    const float *vtx_pos_ptr, *vtx_uv_ptr;
    const int *pos_idx_ptr, *uv_idx_ptr;
};

pair<int, int> calculateUVCoordinates(int vtx_uv_idx, const MeshData& data) {
    int uv_v = round(data.vtx_uv_ptr[vtx_uv_idx * 2] * (data.texture_width - 1));
    int uv_u = round((1.0 - data.vtx_uv_ptr[vtx_uv_idx * 2 + 1]) * (data.texture_height - 1));
    return make_pair(uv_u, uv_v);
}

// 公共函数：计算距离权重
float calculateDistanceWeight(const array<float, 3>& vtx_0, const array<float, 3>& vtx1) {
    float dist_weight = 1.0f / max(
        sqrt(
            pow(vtx_0[0] - vtx1[0], 2) +
            pow(vtx_0[1] - vtx1[1], 2) +
            pow(vtx_0[2] - vtx1[2], 2)
        ), 1E-4);
    return dist_weight * dist_weight;
}

// 公共函数：获取顶点位置
array<float, 3> getVertexPosition(int vtx_idx, const MeshData& data) {
    return {data.vtx_pos_ptr[vtx_idx * 3],
            data.vtx_pos_ptr[vtx_idx * 3 + 1],
            data.vtx_pos_ptr[vtx_idx * 3 + 2]};
}

// 公共函数：构建图结构
void buildGraph(vector<vector<int>>& G, const MeshData& data) {
    G.resize(data.vtx_num);
    for(int i = 0; i < data.face_count; ++i) {
        for(int k = 0; k < 3; ++k) {
            G[data.pos_idx_ptr[i * 3 + k]].push_back(data.pos_idx_ptr[i * 3 + (k + 1) % 3]);
        }
    }
}

// 通用初始化函数：处理两种掩码类型（float和int）
template<typename MaskType>
void initializeVertexDataGeneric(const MeshData& data, vector<MaskType>& vtx_mask,
                                vector<vector<float>>& vtx_color, vector<int>* uncolored_vtxs = nullptr,
                                MaskType mask_value = static_cast<MaskType>(1)) {
    vtx_mask.assign(data.vtx_num, static_cast<MaskType>(0));
    vtx_color.assign(data.vtx_num, vector<float>(data.texture_channel, 0.0f));

    if(uncolored_vtxs) {
        uncolored_vtxs->clear();
    }

    for(int i = 0; i < data.face_count; ++i) {
        for(int k = 0; k < 3; ++k) {
            int vtx_uv_idx = data.uv_idx_ptr[i * 3 + k];
            int vtx_idx = data.pos_idx_ptr[i * 3 + k];
            auto uv_coords = calculateUVCoordinates(vtx_uv_idx, data);

            if(data.mask_ptr[uv_coords.first * data.texture_width + uv_coords.second] > 0) {
                vtx_mask[vtx_idx] = mask_value;
                for(int c = 0; c < data.texture_channel; ++c) {
                    vtx_color[vtx_idx][c] = data.texture_ptr[(uv_coords.first * data.texture_width +
                                                            uv_coords.second) * data.texture_channel + c];
                }
            } else if(uncolored_vtxs) {
                uncolored_vtxs->push_back(vtx_idx);
            }
        }
    }
}

// 通用平滑算法：支持不同的掩码类型和检查函数
template<typename MaskType>
void performSmoothingAlgorithm(const MeshData& data, const vector<vector<int>>& G,
                              vector<MaskType>& vtx_mask, vector<vector<float>>& vtx_color,
                              const vector<int>& uncolored_vtxs,
                              function<bool(MaskType)> is_colored_func,
                              function<void(MaskType&)> set_colored_func) {
    int smooth_count = 2;
    int last_uncolored_vtx_count = 0;

    while(smooth_count > 0) {
        int uncolored_vtx_count = 0;

        for(int vtx_idx : uncolored_vtxs) {
            vector<float> sum_color(data.texture_channel, 0.0f);
            float total_weight = 0.0f;

            array<float, 3> vtx_0 = getVertexPosition(vtx_idx, data);

            for(int connected_idx : G[vtx_idx]) {
                if(is_colored_func(vtx_mask[connected_idx])) {
                    array<float, 3> vtx1 = getVertexPosition(connected_idx, data);
                    float dist_weight = calculateDistanceWeight(vtx_0, vtx1);

                    for(int c = 0; c < data.texture_channel; ++c) {
                        sum_color[c] += vtx_color[connected_idx][c] * dist_weight;
                    }
                    total_weight += dist_weight;
                }
            }

            if(total_weight > 0.0f) {
                for(int c = 0; c < data.texture_channel; ++c) {
                    vtx_color[vtx_idx][c] = sum_color[c] / total_weight;
                }
                set_colored_func(vtx_mask[vtx_idx]);
            } else {
                uncolored_vtx_count++;
            }
        }

        if(last_uncolored_vtx_count == uncolored_vtx_count) {
            smooth_count--;
        } else {
            smooth_count++;
        }
        last_uncolored_vtx_count = uncolored_vtx_count;
    }
}

// 前向传播算法的通用实现
void performForwardPropagation(const MeshData& data, const vector<vector<int>>& G,
                              vector<float>& vtx_mask, vector<vector<float>>& vtx_color,
                              queue<int>& active_vtxs) {
    while(!active_vtxs.empty()) {
        queue<int> pending_active_vtxs;

        while(!active_vtxs.empty()) {
            int vtx_idx = active_vtxs.front();
            active_vtxs.pop();
            array<float, 3> vtx_0 = getVertexPosition(vtx_idx, data);

            for(int connected_idx : G[vtx_idx]) {
                if(vtx_mask[connected_idx] > 0) continue;

                array<float, 3> vtx1 = getVertexPosition(connected_idx, data);
                float dist_weight = calculateDistanceWeight(vtx_0, vtx1);

                for(int c = 0; c < data.texture_channel; ++c) {
                    vtx_color[connected_idx][c] += vtx_color[vtx_idx][c] * dist_weight;
                }

                if(vtx_mask[connected_idx] == 0) {
                    pending_active_vtxs.push(connected_idx);
                }
                vtx_mask[connected_idx] -= dist_weight;
            }
        }

        while(!pending_active_vtxs.empty()) {
            int vtx_idx = pending_active_vtxs.front();
            pending_active_vtxs.pop();

            for(int c = 0; c < data.texture_channel; ++c) {
                vtx_color[vtx_idx][c] /= -vtx_mask[vtx_idx];
            }
            vtx_mask[vtx_idx] = 1.0f;
            active_vtxs.push(vtx_idx);
        }
    }
}


} // namespace

int h3d_mesh_inpaint_smooth(
    const float *texture, const uint8_t *mask, int width, int height,
    const float *positions, int position_count, const float *uvs, int uv_count,
    const int *pos_indices, const int *uv_indices, int face_count,
    float *result_texture, uint8_t *result_mask
) {
    if (!texture || !mask || !positions || !uvs || !pos_indices || !uv_indices ||
        !result_texture || !result_mask || width <= 0 || height <= 0 ||
        position_count <= 0 || uv_count <= 0 || face_count <= 0 ||
        width > numeric_limits<int>::max() / height / 3 ||
        position_count > numeric_limits<int>::max() / 3 ||
        uv_count > numeric_limits<int>::max() / 2 ||
        face_count > numeric_limits<int>::max() / 3) {
        return 1;
    }
    for (int i = 0; i < face_count * 3; ++i) {
        if (pos_indices[i] < 0 || pos_indices[i] >= position_count ||
            uv_indices[i] < 0 || uv_indices[i] >= uv_count) {
            return 1;
        }
    }
    for (int i = 0; i < uv_count * 2; ++i) {
        if (!(uvs[i] >= 0.0f && uvs[i] <= 1.0f)) return 1;
    }
    for (int i = 0; i < position_count * 3; ++i) {
        if (!isfinite(positions[i])) return 1;
    }

    const MeshData data{height, width, 3, position_count, face_count,
                        texture, mask, positions, uvs, pos_indices, uv_indices};
    try {
        vector<float> vertex_mask;
        vector<vector<float>> vertex_color;
        vector<int> missing;
        vector<vector<int>> graph;
        initializeVertexDataGeneric(data, vertex_mask, vertex_color, &missing, 1.0f);
        buildGraph(graph, data);
        performSmoothingAlgorithm<float>(data, graph, vertex_mask, vertex_color, missing,
            [](float value) { return value > 0; }, [](float &value) { value = 1.0f; });
        copy_n(texture, width * height * 3, result_texture);
        copy_n(mask, width * height, result_mask);
        for (int i = 0; i < face_count * 3; ++i) {
            const int vertex = pos_indices[i];
            if (vertex_mask[vertex] == 1.0f) {
                const auto [row, col] = calculateUVCoordinates(uv_indices[i], data);
                const int pixel = row * width + col;
                copy_n(vertex_color[vertex].data(), 3, result_texture + pixel * 3);
                result_mask[pixel] = 255;
            }
        }
        return 0;
    } catch (...) {
        return 2;
    }
}
