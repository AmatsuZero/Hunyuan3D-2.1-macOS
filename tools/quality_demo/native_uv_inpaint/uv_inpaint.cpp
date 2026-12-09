// Standalone C++17 adaptation of OpenCV 4.11.0 Navier-Stokes inpainting
// (modules/photo/src/inpaint.cpp, CV_8UC3, radius=3, INPAINT_NS).
// See accompanying UPSTREAM-NOTICE for original copyright and license terms.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <vector>

namespace {

constexpr unsigned char kKnown = 0;
constexpr unsigned char kBand = 1;
constexpr unsigned char kInside = 2;
constexpr int kRange = 3;

struct Point2f {
    float x;
    float y;
};

struct HeapElem {
    float T;
    int i;
    int j;
    std::uint64_t order;

    bool operator>(const HeapElem& rhs) const noexcept {
        if (T > rhs.T) {
            return true;
        }
        if (T < rhs.T) {
            return false;
        }
        return order > rhs.order;
    }
};

class PriorityQueueFloat {
public:
    PriorityQueueFloat() = default;
    PriorityQueueFloat(const PriorityQueueFloat&) = delete;
    PriorityQueueFloat& operator=(const PriorityQueueFloat&) = delete;

    void push(int i, int j, float T) {
        queue_.push(HeapElem{T, i, j, next_order_});
        ++next_order_;
    }

    bool pop(int& i, int& j) noexcept {
        if (queue_.empty()) {
            return false;
        }
        const HeapElem top = queue_.top();
        i = top.i;
        j = top.j;
        queue_.pop();
        return true;
    }

    bool empty() const noexcept {
        return queue_.empty();
    }

private:
    std::priority_queue<HeapElem, std::vector<HeapElem>, std::greater<HeapElem>> queue_;
    std::uint64_t next_order_ = 0;
};

inline float min4(float a, float b, float c, float d) noexcept {
    a = (a > b) ? b : a;
    c = (c > d) ? d : c;
    return (a > c) ? c : a;
}

inline float vec_scal_mult(const Point2f& v1, const Point2f& v2) noexcept {
    return v1.x * v2.x + v1.y * v2.y;
}

inline float vec_length_sq(const Point2f& v) noexcept {
    return v.x * v.x + v.y * v.y;
}

inline unsigned char saturate_cast_u8(double v) noexcept {
    if (!(v > 0.0)) {
        return 0u;
    }
    if (v >= 255.0) {
        return 255u;
    }
    const double fl = std::floor(v);
    const double frac = v - fl;
    int iv = static_cast<int>(fl);
    if (frac > 0.5 || (frac == 0.5 && (iv & 1) != 0)) {
        ++iv;
    }
    return static_cast<unsigned char>(iv);
}

inline std::size_t grid_idx(int row, int col, std::size_t stride) noexcept {
    return static_cast<std::size_t>(row) * stride + static_cast<std::size_t>(col);
}

inline std::size_t rgb_idx(int row, int col, std::size_t width) noexcept {
    return (static_cast<std::size_t>(row) * width + static_cast<std::size_t>(col)) * 3u;
}

float fast_marching_solve(int i1, int j1, int i2, int j2,
                          const unsigned char* f, const float* t,
                          std::size_t ecols) noexcept {
    const std::size_t p1 = grid_idx(i1, j1, ecols);
    const std::size_t p2 = grid_idx(i2, j2, ecols);
    const double a11 = static_cast<double>(t[p1]);
    const double a22 = static_cast<double>(t[p2]);
    const double m12 = (a11 > a22) ? a22 : a11;

    double sol;
    if (f[p1] != kInside) {
        if (f[p2] != kInside) {
            const double diff = a11 - a22;
            if (std::fabs(diff) >= 1.0) {
                sol = 1.0 + m12;
            } else {
                sol = (a11 + a22 + std::sqrt(static_cast<double>(2.0 - diff * diff))) * 0.5;
            }
        } else {
            sol = 1.0 + a11;
        }
    } else if (f[p2] != kInside) {
        sol = 1.0 + a22;
    } else {
        sol = 1.0 + m12;
    }

    return static_cast<float>(sol);
}

void ns_inpaint_fmm_rgb8(unsigned char* f, float* t, unsigned char* out,
                         int width, int height, PriorityQueueFloat& heap) {
    const int erows = height + 2;
    const int ecols = width + 2;
    const std::size_t uwidth = static_cast<std::size_t>(width);
    const std::size_t uecols = static_cast<std::size_t>(ecols);

    int ii = 0;
    int jj = 0;
    while (heap.pop(ii, jj)) {
        f[grid_idx(ii, jj, uecols)] = kKnown;
        for (int q = 0; q < 4; ++q) {
            int i = ii;
            int j = jj;
            if (q == 0) {
                i = ii - 1;
            } else if (q == 1) {
                j = jj - 1;
            } else if (q == 2) {
                i = ii + 1;
            } else {
                j = jj + 1;
            }

            if (i <= 0 || j <= 0 || i > erows - 1 || j > ecols - 1) {
                continue;
            }

            const std::size_t ij_idx = grid_idx(i, j, uecols);
            if (f[ij_idx] == kInside) {
                const float dist = min4(
                    fast_marching_solve(i - 1, j, i, j - 1, f, t, uecols),
                    fast_marching_solve(i + 1, j, i, j - 1, f, t, uecols),
                    fast_marching_solve(i - 1, j, i, j + 1, f, t, uecols),
                    fast_marching_solve(i + 1, j, i, j + 1, f, t, uecols));
                t[ij_idx] = dist;

                float Ia[3] = {0.0f, 0.0f, 0.0f};
                float s[3] = {1.0e-20f, 1.0e-20f, 1.0e-20f};

                for (int k = i - kRange; k <= i + kRange; ++k) {
                    const int km = k - 1 + (k == 1 ? 1 : 0);
                    const int kp = k - 1 - (k == erows - 2 ? 1 : 0);
                    for (int l = j - kRange; l <= j + kRange; ++l) {
                        const int lm = l - 1 + (l == 1 ? 1 : 0);
                        const int lp = l - 1 - (l == ecols - 2 ? 1 : 0);
                        if (k > 0 && l > 0 && k < erows - 1 && l < ecols - 1) {
                            const int dk = k - i;
                            const int dl = l - j;
                            if (f[grid_idx(k, l, uecols)] != kInside &&
                                dl * dl + dk * dk <= kRange * kRange) {
                                const bool has_kp1 = (f[grid_idx(k + 1, l, uecols)] != kInside);
                                const bool has_km1 = (f[grid_idx(k - 1, l, uecols)] != kInside);
                                const bool has_lp1 = (f[grid_idx(k, l + 1, uecols)] != kInside);
                                const bool has_lm1 = (f[grid_idx(k, l - 1, uecols)] != kInside);

                                const unsigned char* p_kp1_lm = out + rgb_idx(kp + 1, lm, uwidth);
                                const unsigned char* p_kp_lm = out + rgb_idx(kp, lm, uwidth);
                                const unsigned char* p_km1_lm = out + rgb_idx(km - 1, lm, uwidth);
                                const unsigned char* p_km_lp1 = out + rgb_idx(km, lp + 1, uwidth);
                                const unsigned char* p_km_lm = out + rgb_idx(km, lm, uwidth);
                                const unsigned char* p_km_lm1 = out + rgb_idx(km, lm - 1, uwidth);
                                const unsigned char* p_kl = out + rgb_idx(k - 1, l - 1, uwidth);

                                const Point2f r{static_cast<float>(dl), static_cast<float>(dk)};
                                const float r_len_sq = vec_length_sq(r);
                                const float dst = 1.0f / (r_len_sq * r_len_sq + 1.0f);

                                for (int color = 0; color < 3; ++color) {
                                    Point2f gradI{0.0f, 0.0f};
                                    if (has_kp1) {
                                        if (has_km1) {
                                            gradI.x = static_cast<float>(
                                                std::abs(static_cast<int>(p_kp1_lm[color]) - static_cast<int>(p_kp_lm[color])) +
                                                std::abs(static_cast<int>(p_kp_lm[color]) - static_cast<int>(p_km1_lm[color])));
                                        } else {
                                            gradI.x = static_cast<float>(
                                                std::abs(static_cast<int>(p_kp1_lm[color]) - static_cast<int>(p_kp_lm[color]))) * 2.0f;
                                        }
                                    } else if (has_km1) {
                                        gradI.x = static_cast<float>(
                                            std::abs(static_cast<int>(p_kp_lm[color]) - static_cast<int>(p_km1_lm[color]))) * 2.0f;
                                    }

                                    if (has_lp1) {
                                        if (has_lm1) {
                                            gradI.y = static_cast<float>(
                                                std::abs(static_cast<int>(p_km_lp1[color]) - static_cast<int>(p_km_lm[color])) +
                                                std::abs(static_cast<int>(p_km_lm[color]) - static_cast<int>(p_km_lm1[color])));
                                        } else {
                                            gradI.y = static_cast<float>(
                                                std::abs(static_cast<int>(p_km_lp1[color]) - static_cast<int>(p_km_lm[color]))) * 2.0f;
                                        }
                                    } else if (has_lm1) {
                                        gradI.y = static_cast<float>(
                                            std::abs(static_cast<int>(p_km_lm[color]) - static_cast<int>(p_km_lm1[color]))) * 2.0f;
                                    }

                                    gradI.x = -gradI.x;
                                    float dir = vec_scal_mult(r, gradI);
                                    if (std::fabs(dir) <= 0.01) {
                                        dir = 0.000001f;
                                    } else {
                                        dir = std::fabs(vec_scal_mult(r, gradI) /
                                                        std::sqrt(vec_length_sq(r) * vec_length_sq(gradI)));
                                    }

                                    const float w = dst * dir;
                                    Ia[color] += w * static_cast<float>(p_kl[color]);
                                    s[color] += w;
                                }
                            }
                        }
                    }
                }

                unsigned char* dst_px = out + rgb_idx(i - 1, j - 1, uwidth);
                for (int color = 0; color < 3; ++color) {
                    dst_px[color] = saturate_cast_u8(static_cast<double>(Ia[color]) / s[color]);
                }

                f[ij_idx] = kBand;
                heap.push(i, j, dist);
            }
        }
    }
}

bool ranges_overlap(const unsigned char* a, std::size_t a_len,
                    const unsigned char* b, std::size_t b_len) noexcept {
    if (a_len == 0 || b_len == 0) {
        return false;
    }
    const std::less<const unsigned char*> lt{};
    return lt(a, b + b_len) && lt(b, a + a_len);
}

}  // namespace

extern "C" int uv_inpaint_ns3_u8(const unsigned char* rgb,
                                 const unsigned char* hole,
                                 int width,
                                 int height,
                                 unsigned char* out) {
    if (rgb == nullptr || hole == nullptr || out == nullptr) {
        return 1;
    }
    if (width < 2 || height < 2) {
        return 1;
    }
    if (width > std::numeric_limits<int>::max() - (kRange + 1) ||
        height > std::numeric_limits<int>::max() - (kRange + 1)) {
        return 2;
    }

    const std::size_t uwidth = static_cast<std::size_t>(width);
    const std::size_t uheight = static_cast<std::size_t>(height);
    const std::size_t uecols = uwidth + 2u;
    const std::size_t uerows = uheight + 2u;

    if (uwidth > std::numeric_limits<std::size_t>::max() / uheight) {
        return 2;
    }
    const std::size_t npix = uwidth * uheight;
    if (npix > std::numeric_limits<std::size_t>::max() / 3u) {
        return 2;
    }
    const std::size_t rgb_bytes = npix * 3u;

    if (uecols > std::numeric_limits<std::size_t>::max() / uerows) {
        return 2;
    }
    const std::size_t enpix = uecols * uerows;
    if (enpix > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        return 2;
    }

    if (ranges_overlap(out, rgb_bytes, rgb, rgb_bytes) ||
        ranges_overlap(out, rgb_bytes, hole, npix)) {
        return 1;
    }

    try {
        std::memcpy(out, rgb, rgb_bytes);

        std::vector<unsigned char> mask(enpix, kKnown);
        for (int i = 0; i < height; ++i) {
            const unsigned char* hole_row = hole + static_cast<std::size_t>(i) * uwidth;
            unsigned char* mask_row = mask.data() + grid_idx(i + 1, 1, uecols);
            for (int j = 0; j < width; ++j) {
                if (hole_row[j] != 0) {
                    mask_row[j] = kInside;
                }
            }
        }

        std::vector<float> t(enpix, 1.0e6f);
        PriorityQueueFloat heap;

        // Seed only interior KNOWN pixels 4-adjacent to an INSIDE pixel.
        // The padded outer ring stays KNOWN with t=1e6 and never seeds the heap.
        for (int i = 1; i <= height; ++i) {
            for (int j = 1; j <= width; ++j) {
                const std::size_t idx = grid_idx(i, j, uecols);
                if (mask[idx] == kKnown &&
                    (mask[idx - uecols] == kInside ||
                     mask[idx + uecols] == kInside ||
                     mask[idx - 1u] == kInside ||
                     mask[idx + 1u] == kInside)) {
                    t[idx] = 0.0f;
                    heap.push(i, j, 0.0f);
                }
            }
        }

        if (heap.empty()) {
            return 0;
        }

        // Match OpenCV icvInpaint: pass initial 'mask' (not 'f') to the NS driver.
        ns_inpaint_fmm_rgb8(mask.data(), t.data(), out, width, height, heap);
        return 0;
    } catch (...) {
        return 3;
    }
}
