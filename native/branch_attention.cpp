// Single-threaded row-blocked grouped-query attention for small decode trees.
// No BLAS, no third-party headers and no dynamic allocation inside the kernel.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#ifdef __AVX2__
#include <immintrin.h>
#endif

#if defined(_WIN32)
#define CS_PUBLIC extern "C" __declspec(dllexport)
#else
#define CS_PUBLIC extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int stripe = 64;
constexpr int max_width = 256;

inline float dot(const float* x, const float* y, int d) noexcept {
    int i = 0;
    float value = 0;
#ifdef __AVX2__
    __m256 a = _mm256_setzero_ps(), b = a;
    for (; i + 15 < d; i += 16) {
        a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_loadu_ps(x+i), _mm256_loadu_ps(y+i)));
        b = _mm256_add_ps(b, _mm256_mul_ps(_mm256_loadu_ps(x+i+8), _mm256_loadu_ps(y+i+8)));
    }
    alignas(32) float lane[8];
    _mm256_store_ps(lane, _mm256_add_ps(a, b));
    for (float v : lane) value += v;
#endif
    for (; i < d; ++i) value += x[i] * y[i];
    return value;
}

inline void weighted_add(float* dest, const float* src, float p, int d) noexcept {
    int i = 0;
#ifdef __AVX2__
    const __m256 weight = _mm256_set1_ps(p);
    for (; i + 7 < d; i += 8) {
        __m256 u = _mm256_loadu_ps(dest+i);
        __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src+i), weight);
        _mm256_storeu_ps(dest+i, _mm256_add_ps(u, v));
    }
#endif
    for (; i < d; ++i) dest[i] += p * src[i];
}
} // namespace

// q and out [Hq,R,D] packed. k,v [Hkv,T,D] with arbitrary head stride.
// visible is null (all visible) or a packed uint8_t mask [R,T].
// Return codes: 1 invalid geometry, 2 empty or non-finite normalizer.
CS_PUBLIC int cairn_gqa_v1(const float* q, const float* k, const float* v,
                           const std::uint8_t* visible, float* out,
                           int hq, int hk, int rows, int steps, int d,
                           std::int64_t key_stride, std::int64_t value_stride) noexcept {
    if (!q || !k || !v || !out || hk < 1 || hq < 1 || hq % hk || hq > 4096 ||
        rows < 1 || rows > 64 || steps < 1 || steps > (1 << 20) ||
        d < 1 || d > max_width || key_stride < steps * d || value_stride < steps * d) return 1;
    const float inv = 1.f / std::sqrt(static_cast<float>(d));
    const float empty = -std::numeric_limits<float>::infinity();
    for (int h = 0; h < hq; ++h) {
        const int source = h / (hq / hk);
        const float* keys = k + source * key_stride;
        const float* values = v + source * value_stride;
        for (int r = 0; r < rows; ++r) {
            const float* query = q + (h * rows + r) * d;
            float* dst = out + (h * rows + r) * d;
            alignas(32) float accum[max_width] = {};
            alignas(32) float scores[stripe];
            float peak = empty, normalizer = 0;
            for (int first = 0; first < steps; first += stripe) {
                const int count = std::min(steps - first, stripe);
                float local = empty;
                for (int i = 0; i < count; ++i) {
                    const int t = first+i;
                    const bool use = !visible || visible[r*steps+t];
                    scores[i] = use ? inv * dot(query, keys+t*d, d) : empty;
                    local = std::max(local, scores[i]);
                }
                if (local == empty) continue;
                if (local > peak) {
                    const float rescale = std::exp(peak - local);
                    normalizer *= rescale;
                    for (int j = 0; j < d; ++j) accum[j] *= rescale;
                    peak = local;
                }
                for (int i = 0; i < count; ++i) {
                    if (scores[i] == empty) continue;
                    const float p = std::exp(scores[i]-peak);
                    normalizer += p;
                    weighted_add(accum, values+(first+i)*d, p, d);
                }
            }
            if (!(normalizer>0) || !std::isfinite(normalizer)) return 2;
            for (int j = 0; j < d; ++j) dst[j] = accum[j] / normalizer;
        }
    }
    return 0;
}
