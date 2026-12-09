// Isolated CPU C++17 Canny edge detector candidate (cv2.Canny parity probe).
// Parameters: uint8 single-channel input, low=30, high=80, 3x3 Sobel
// (BORDER_REPLICATE, +x right, +y down), L1 magnitude, 8-connected hysteresis.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr std::int32_t kLowThreshold = 30;
constexpr std::int32_t kHighThreshold = 80;
constexpr int kCannyShift = 15;
// round(tan(22.5 deg) * 2^15) = round(0.4142135623730950488 * 32768) = 13573.
constexpr std::int32_t kTan225Fixed = 13573;

constexpr std::uint8_t kEdgeNone = 0;
constexpr std::uint8_t kEdgeWeak = 1;
constexpr std::uint8_t kEdgeStrong = 2;

inline std::int32_t abs_i32(std::int32_t v) noexcept {
    return v < 0 ? -v : v;
}

inline void sobel_pixel(
    const unsigned char* r0,
    const unsigned char* r1,
    const unsigned char* r2,
    std::size_t c0,
    std::size_t c1,
    std::size_t c2,
    std::int16_t& out_dx,
    std::int16_t& out_dy,
    std::int32_t& out_mag) noexcept {
    // 3x3 Sobel: +x points right, +y points down.
    const std::int32_t tl = r0[c0];
    const std::int32_t tc = r0[c1];
    const std::int32_t tr = r0[c2];
    const std::int32_t ml = r1[c0];
    const std::int32_t mr = r1[c2];
    const std::int32_t bl = r2[c0];
    const std::int32_t bc = r2[c1];
    const std::int32_t br = r2[c2];

    const std::int32_t gx = (tr + (mr << 1) + br) - (tl + (ml << 1) + bl);
    const std::int32_t gy = (bl + (bc << 1) + br) - (tl + (tc << 1) + tr);

    out_dx = static_cast<std::int16_t>(gx);
    out_dy = static_cast<std::int16_t>(gy);
    out_mag = abs_i32(gx) + abs_i32(gy);
}

void compute_sobel_row(
    const unsigned char* input,
    std::size_t width,
    std::size_t height,
    std::size_t y,
    std::int16_t* dx_row,
    std::int16_t* dy_row,
    std::int32_t* mag_padded_row) noexcept {
    const std::size_t y0 = (y > 0) ? (y - 1) : 0;
    const std::size_t y2 = (y + 1 < height) ? (y + 1) : (height - 1);

    const unsigned char* r0 = input + y0 * width;
    const unsigned char* r1 = input + y * width;
    const unsigned char* r2 = input + y2 * width;

    // 1-pixel zero border around magnitude row for NMS.
    mag_padded_row[0] = 0;
    mag_padded_row[width + 1] = 0;

    if (width == 1) {
        sobel_pixel(r0, r1, r2, 0, 0, 0, dx_row[0], dy_row[0], mag_padded_row[1]);
        return;
    }

    // Left border (replicated x = -1 -> 0).
    sobel_pixel(r0, r1, r2, 0, 0, 1, dx_row[0], dy_row[0], mag_padded_row[1]);

    // Interior columns.
    for (std::size_t x = 1; x + 1 < width; ++x) {
        sobel_pixel(
            r0, r1, r2, x - 1, x, x + 1, dx_row[x], dy_row[x], mag_padded_row[x + 1]);
    }

    // Right border (replicated x = width -> width - 1).
    const std::size_t last = width - 1;
    sobel_pixel(
        r0, r1, r2, last - 1, last, last, dx_row[last], dy_row[last], mag_padded_row[width]);
}

int depth_canny_u8_impl(
    const unsigned char* input,
    int width,
    int height,
    unsigned char* output) {
    if (input == nullptr || output == nullptr || width < 1 || height < 1) {
        return -1;
    }

    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();

    if (w > kMaxSize - 2 || h > kMaxSize - 2) {
        return -1;
    }
    const std::size_t stride = w + 2;
    const std::size_t padded_h = h + 2;
    if (stride > kMaxSize / padded_h) {
        return -1;
    }
    const std::size_t map_size = stride * padded_h;

    // Rolling 3-row padded magnitude buffers and 2-row gradient buffers.
    std::vector<std::int32_t> mag_prev(stride, 0);
    std::vector<std::int32_t> mag_curr(stride, 0);
    std::vector<std::int32_t> mag_next(stride, 0);
    std::vector<std::int16_t> dx_curr(w, 0);
    std::vector<std::int16_t> dy_curr(w, 0);
    std::vector<std::int16_t> dx_next(w, 0);
    std::vector<std::int16_t> dy_next(w, 0);

    // Padded edge-state map; 1-pixel outer ring remains kEdgeNone as a sentinel.
    std::vector<std::uint8_t> edge_map(map_size, kEdgeNone);
    std::vector<std::size_t> stack;

    compute_sobel_row(input, w, h, 0, dx_curr.data(), dy_curr.data(), mag_curr.data());

    for (std::size_t y = 0; y < h; ++y) {
        if (y + 1 < h) {
            compute_sobel_row(
                input, w, h, y + 1, dx_next.data(), dy_next.data(), mag_next.data());
        } else {
            std::fill(mag_next.begin(), mag_next.end(), 0);
        }

        const std::size_t map_row_offset = (y + 1) * stride;
        const std::int32_t* mp = mag_prev.data();
        const std::int32_t* mc = mag_curr.data();
        const std::int32_t* mn = mag_next.data();
        const std::int16_t* dxc = dx_curr.data();
        const std::int16_t* dyc = dy_curr.data();

        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t col = x + 1;
            const std::int32_t m = mc[col];
            if (m <= kLowThreshold) {
                continue;
            }

            const std::int32_t xs = dxc[x];
            const std::int32_t ys = dyc[x];
            const std::int32_t ax = abs_i32(xs);
            const std::int32_t ay_shifted = abs_i32(ys) << kCannyShift;
            const std::int32_t tg22x = ax * kTan225Fixed;

            bool is_max = false;
            if (ay_shifted < tg22x) {
                // Horizontal gradient: strict vs previous (left), >= vs next (right).
                is_max = (m > mc[col - 1]) && (m >= mc[col + 1]);
            } else {
                const std::int32_t tg67x = tg22x + (ax << (kCannyShift + 1));
                if (ay_shifted > tg67x) {
                    // Vertical gradient: strict vs previous (up), >= vs next (down).
                    is_max = (m > mp[col]) && (m >= mn[col]);
                } else {
                    // Diagonal gradient: strict on both neighbors along sign(dx * dy).
                    if ((xs ^ ys) < 0) {
                        is_max = (m > mp[col + 1]) && (m > mn[col - 1]);
                    } else {
                        is_max = (m > mp[col - 1]) && (m > mn[col + 1]);
                    }
                }
            }

            if (is_max) {
                const std::size_t idx = map_row_offset + col;
                if (m > kHighThreshold) {
                    edge_map[idx] = kEdgeStrong;
                    stack.push_back(idx);
                } else {
                    edge_map[idx] = kEdgeWeak;
                }
            }
        }

        if (y + 1 < h) {
            std::swap(mag_prev, mag_curr);
            std::swap(mag_curr, mag_next);
            std::swap(dx_curr, dx_next);
            std::swap(dy_curr, dy_next);
        }
    }

    // Iterative 8-connected hysteresis from all strong edge seeds.
    while (!stack.empty()) {
        const std::size_t idx = stack.back();
        stack.pop_back();

        const std::size_t neighbors[8] = {
            idx - stride - 1,
            idx - stride,
            idx - stride + 1,
            idx - 1,
            idx + 1,
            idx + stride - 1,
            idx + stride,
            idx + stride + 1,
        };

        for (std::size_t n : neighbors) {
            if (edge_map[n] == kEdgeWeak) {
                edge_map[n] = kEdgeStrong;
                stack.push_back(n);
            }
        }
    }

    // Write packed 0/255 output after input reads have completed.
    for (std::size_t y = 0; y < h; ++y) {
        const std::uint8_t* src_row = edge_map.data() + (y + 1) * stride + 1;
        unsigned char* dst_row = output + y * w;
        for (std::size_t x = 0; x < w; ++x) {
            dst_row[x] = (src_row[x] == kEdgeStrong) ? 255u : 0u;
        }
    }

    return 0;
}

}  // namespace

extern "C" int depth_canny_u8(
    const unsigned char* input,
    int width,
    int height,
    unsigned char* output) {
    try {
        return depth_canny_u8_impl(input, width, height, output);
    } catch (...) {
        return -2;
    }
}
