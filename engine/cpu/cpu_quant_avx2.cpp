#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include <vector>
#include <string>
#include <algorithm>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>

#define GGML_Q2_K 10
#define GGML_Q3_K 11
#define GGML_Q4_K 12
#define GGML_Q5_K 13
#define GGML_Q6_K 14

static inline float fp16_to_f32(uint16_t h) {
    __m128i v = _mm_cvtsi32_si128((int)h);
    return _mm_cvtss_f32(_mm_cvtph_ps(v));
}

static inline uint16_t f32_to_fp16(float f) {
    __m128 v = _mm_set_ss(f);
    return (uint16_t)_mm_cvtsi128_si32(_mm_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}

static inline float load_f16_unaligned(const uint8_t* ptr) {
    uint16_t bits = (uint16_t)ptr[0] | ((uint16_t)ptr[1] << 8);
    return fp16_to_f32(bits);
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

static inline size_t kquant_row_bytes(int ttype, int cols) {
    int nb = cols >> 8;
    switch (ttype) {
        case GGML_Q2_K: return (size_t)nb * 84;
        case GGML_Q3_K: return (size_t)nb * 110;
        case GGML_Q4_K: return (size_t)nb * 144;
        case GGML_Q5_K: return (size_t)nb * 176;
        case GGML_Q6_K: return (size_t)nb * 210;
        default: return 0;
    }
}

static inline void get_scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// AVX2 dot product for 8 consecutive bytes expanded to float32
static inline __m256 u8_8_to_f32(const uint8_t* p) {
    __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    __m256i i32 = _mm256_cvtepu8_epi32(b8);
    return _mm256_cvtepi32_ps(i32);
}

static float dot_q2k_avx2(const uint8_t* row_ptr, const float* x, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i mask2 = _mm256_set1_epi32(3);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + b * 84;
        float d = load_f16_unaligned(blk + 80);
        float dmin = load_f16_unaligned(blk + 82);

        for (int h = 0; h < 2; ++h) {
            const uint8_t* sc = blk + h * 8;
            const uint8_t* qptr = blk + 16 + h * 32;
            const float* xh = x + b * 256 + h * 128;

            for (int step = 0; step < 4; ++step) {
                int shift = step * 2;
                const float* xs = xh + step * 32;

                // 2 halves of 16 elements each (is_off = 0 and 1)
                for (int is_off = 0; is_off < 2; ++is_off) {
                    uint8_t sb = sc[step * 2 + is_off];
                    float dl = d * (float)(sb & 0x0F);
                    float ml = dmin * (float)(sb >> 4);
                    const uint8_t* qp = qptr + is_off * 16;
                    const float* xp = xs + is_off * 16;

                    __m256 sum_qx = _mm256_setzero_ps();
                    __m256 sum_x = _mm256_setzero_ps();
                    for (int k = 0; k < 2; ++k) {
                        __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp + k * 8));
                        __m256i q32 = _mm256_and_si256(_mm256_srli_epi32(_mm256_cvtepu8_epi32(b8), shift), mask2);
                        __m256 qf = _mm256_cvtepi32_ps(q32);
                        __m256 xv = _mm256_loadu_ps(xp + k * 8);
                        sum_qx = _mm256_fmadd_ps(qf, xv, sum_qx);
                        sum_x = _mm256_add_ps(sum_x, xv);
                    }
                    total += dl * hsum256_ps(sum_qx) - ml * hsum256_ps(sum_x);
                }
            }
        }
    }
    return total;
}

static float dot_q3k_avx2(const uint8_t* row_ptr, const float* x, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i mask2 = _mm256_set1_epi32(3);
    const __m256i four = _mm256_set1_epi32(4);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + b * 110;
        const uint8_t* hmask = blk;
        const uint8_t* scales = blk + 96;
        float d = load_f16_unaligned(blk + 108);

        int sc[16];
        for (int j = 0; j < 4; ++j) {
            uint8_t s0 = scales[j];
            uint8_t s1 = scales[4 + j];
            uint8_t s2 = scales[8 + j];
            sc[j]      = (int)((s0 & 0x0F) | (((s2 >> 0) & 3) << 4)) - 32;
            sc[4 + j]  = (int)((s1 & 0x0F) | (((s2 >> 2) & 3) << 4)) - 32;
            sc[8 + j]  = (int)((s0 >> 4)   | (((s2 >> 4) & 3) << 4)) - 32;
            sc[12 + j] = (int)((s1 >> 4)   | (((s2 >> 6) & 3) << 4)) - 32;
        }

        for (int h = 0; h < 2; ++h) {
            const uint8_t* qptr = blk + 32 + h * 32;
            const float* xh = x + b * 256 + h * 128;

            for (int step = 0; step < 4; ++step) {
                int shift = step * 2;
                int bit_mask = 1 << (h * 4 + step);
                __m256i hm_mask = _mm256_set1_epi32(bit_mask);
                const float* xs = xh + step * 32;

                for (int is_off = 0; is_off < 2; ++is_off) {
                    float scale_f = d * (float)sc[h * 8 + step * 2 + is_off];
                    const uint8_t* qp = qptr + is_off * 16;
                    const uint8_t* hp = hmask + is_off * 16;
                    const float* xp = xs + is_off * 16;

                    __m256 acc = _mm256_setzero_ps();
                    for (int k = 0; k < 2; ++k) {
                        __m128i qb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp + k * 8));
                        __m128i hb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(hp + k * 8));
                        __m256i q32 = _mm256_and_si256(_mm256_srli_epi32(_mm256_cvtepu8_epi32(qb8), shift), mask2);
                        __m256i hbits = _mm256_and_si256(_mm256_cvtepu8_epi32(hb8), hm_mask);
                        // sub = 4 when bit == 0 else 0
                        __m256i is_zero = _mm256_cmpeq_epi32(hbits, _mm256_setzero_si256());
                        __m256i sub = _mm256_and_si256(is_zero, four);
                        __m256i w32 = _mm256_sub_epi32(q32, sub);
                        __m256 wf = _mm256_cvtepi32_ps(w32);
                        __m256 xv = _mm256_loadu_ps(xp + k * 8);
                        acc = _mm256_fmadd_ps(wf, xv, acc);
                    }
                    total += scale_f * hsum256_ps(acc);
                }
            }
        }
    }
    return total;
}

static float dot_q4k_avx2(const uint8_t* row_ptr, const float* x, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i mask4 = _mm256_set1_epi32(0x0F);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + b * 144;
        float d = load_f16_unaligned(blk);
        float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x + b * 256;

        for (int il = 0; il < 4; ++il) {
            int sc0, m0, sc1, m1;
            get_scale_min_k4(2 * il, scales, sc0, m0);
            get_scale_min_k4(2 * il + 1, scales, sc1, m1);

            const uint8_t* qp = qs + il * 32;
            const float* xp0 = xb + il * 64;
            const float* xp1 = xp0 + 32;

            __m256 sum_q0x = _mm256_setzero_ps();
            __m256 sum_x0  = _mm256_setzero_ps();
            __m256 sum_q1x = _mm256_setzero_ps();
            __m256 sum_x1  = _mm256_setzero_ps();

            for (int k = 0; k < 4; ++k) {
                __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp + k * 8));
                __m256i raw32 = _mm256_cvtepu8_epi32(b8);
                __m256 q0f = _mm256_cvtepi32_ps(_mm256_and_si256(raw32, mask4));
                __m256 q1f = _mm256_cvtepi32_ps(_mm256_srli_epi32(raw32, 4));

                __m256 xv0 = _mm256_loadu_ps(xp0 + k * 8);
                __m256 xv1 = _mm256_loadu_ps(xp1 + k * 8);

                sum_q0x = _mm256_fmadd_ps(q0f, xv0, sum_q0x);
                sum_x0  = _mm256_add_ps(sum_x0, xv0);
                sum_q1x = _mm256_fmadd_ps(q1f, xv1, sum_q1x);
                sum_x1  = _mm256_add_ps(sum_x1, xv1);
            }
            total += d * (float)sc0 * hsum256_ps(sum_q0x) - dmin * (float)m0 * hsum256_ps(sum_x0);
            total += d * (float)sc1 * hsum256_ps(sum_q1x) - dmin * (float)m1 * hsum256_ps(sum_x1);
        }
    }
    return total;
}

static float dot_q5k_avx2(const uint8_t* row_ptr, const float* x, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i mask4 = _mm256_set1_epi32(0x0F);
    const __m256i sixteen = _mm256_set1_epi32(16);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + b * 176;
        float d = load_f16_unaligned(blk);
        float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        const float* xb = x + b * 256;

        for (int il = 0; il < 4; ++il) {
            int sc0, m0, sc1, m1;
            get_scale_min_k4(2 * il, scales, sc0, m0);
            get_scale_min_k4(2 * il + 1, scales, sc1, m1);

            const uint8_t* qp = qs + il * 32;
            const float* xp0 = xb + il * 64;
            const float* xp1 = xp0 + 32;
            __m256i mask_u1 = _mm256_set1_epi32(1 << (2 * il));
            __m256i mask_u2 = _mm256_set1_epi32(1 << (2 * il + 1));

            __m256 sum_q0x = _mm256_setzero_ps();
            __m256 sum_x0  = _mm256_setzero_ps();
            __m256 sum_q1x = _mm256_setzero_ps();
            __m256 sum_x1  = _mm256_setzero_ps();

            for (int k = 0; k < 4; ++k) {
                __m128i qb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qp + k * 8));
                __m128i hb8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + k * 8));
                __m256i raw32 = _mm256_cvtepu8_epi32(qb8);
                __m256i h32   = _mm256_cvtepu8_epi32(hb8);

                __m256i add1 = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(h32, mask_u1), _mm256_setzero_si256()), sixteen);
                __m256i add2 = _mm256_andnot_si256(_mm256_cmpeq_epi32(_mm256_and_si256(h32, mask_u2), _mm256_setzero_si256()), sixteen);

                __m256 q0f = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_and_si256(raw32, mask4), add1));
                __m256 q1f = _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_srli_epi32(raw32, 4), add2));

                __m256 xv0 = _mm256_loadu_ps(xp0 + k * 8);
                __m256 xv1 = _mm256_loadu_ps(xp1 + k * 8);

                sum_q0x = _mm256_fmadd_ps(q0f, xv0, sum_q0x);
                sum_x0  = _mm256_add_ps(sum_x0, xv0);
                sum_q1x = _mm256_fmadd_ps(q1f, xv1, sum_q1x);
                sum_x1  = _mm256_add_ps(sum_x1, xv1);
            }
            total += d * (float)sc0 * hsum256_ps(sum_q0x) - dmin * (float)m0 * hsum256_ps(sum_x0);
            total += d * (float)sc1 * hsum256_ps(sum_q1x) - dmin * (float)m1 * hsum256_ps(sum_x1);
        }
    }
    return total;
}

static float dot_q6k_avx2(const uint8_t* row_ptr, const float* x, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i mask4 = _mm256_set1_epi32(0x0F);
    const __m256i mask2 = _mm256_set1_epi32(3);
    const __m256i thirty2 = _mm256_set1_epi32(32);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + b * 210;
        float d = load_f16_unaligned(blk + 208);

        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = blk + h * 64;
            const uint8_t* qh = blk + 128 + h * 32;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + h * 8);
            const float*   xh = x + b * 256 + h * 128;

            // Process in two 16-element sub-groups (is = 0 and is = 1)
            for (int is = 0; is < 2; ++is) {
                int base = is * 16;
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                __m256 a4 = _mm256_setzero_ps();

                for (int k = 0; k < 2; ++k) {
                    int off = base + k * 8;
                    __m256i ql0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + off)));
                    __m256i ql1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + 32 + off)));
                    __m256i qh0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + off)));

                    __m256i q1 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql0, mask4), _mm256_slli_epi32(_mm256_and_si256(qh0, mask2), 4)), thirty2);
                    __m256i q2 = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql1, mask4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 2), mask2), 4)), thirty2);
                    __m256i q3 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql0, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 4), mask2), 4)), thirty2);
                    __m256i q4 = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql1, 4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 6), mask2), 4)), thirty2);

                    a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), _mm256_loadu_ps(xh + off), a1);
                    a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q2), _mm256_loadu_ps(xh + 32 + off), a2);
                    a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q3), _mm256_loadu_ps(xh + 64 + off), a3);
                    a4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q4), _mm256_loadu_ps(xh + 96 + off), a4);
                }

                total += d * (
                    (float)sc[is + 0] * hsum256_ps(a1) +
                    (float)sc[is + 2] * hsum256_ps(a2) +
                    (float)sc[is + 4] * hsum256_ps(a3) +
                    (float)sc[is + 6] * hsum256_ps(a4)
                );
            }
        }
    }
    return total;
}

static inline int hsum128_i32(__m128i v) {
    __m128i hi64 = _mm_unpackhi_epi64(v, v);
    __m128i sum64 = _mm_add_epi32(v, hi64);
    __m128i hi32 = _mm_shuffle_epi32(sum64, _MM_SHUFFLE(1, 1, 1, 1));
    return _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32));
}

struct CpuQ8Vec {
    std::vector<int8_t> qs;     // [cols]
    std::vector<float> dx;      // [cols / 32]
    std::vector<float> sum16;   // [cols / 16]

    void ensure(int cols) {
        if ((int)qs.size() < cols) qs.resize(cols);
        if ((int)dx.size() < (cols >> 5)) dx.resize(cols >> 5);
        if ((int)sum16.size() < (cols >> 4)) sum16.resize(cols >> 4);
    }
};

static inline float hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehdup_ps(m));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    return _mm_cvtss_f32(m);
}

static inline void quantize_sub32_avx2(__m256 v0, __m256 v1, __m256 v2, __m256 v3, int sb, CpuQ8Vec& out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i min_i8 = _mm256_set1_epi8(-127);

    // Zero out non-finite lanes (Inf / NaN)
    v0 = _mm256_andnot_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v0), exp_mask), exp_mask)), v0);
    v1 = _mm256_andnot_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v1), exp_mask), exp_mask)), v1);
    v2 = _mm256_andnot_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v2), exp_mask), exp_mask)), v2);
    v3 = _mm256_andnot_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v3), exp_mask), exp_mask)), v3);

    __m256 a0 = _mm256_andnot_ps(sign_mask, v0);
    __m256 a1 = _mm256_andnot_ps(sign_mask, v1);
    __m256 a2 = _mm256_andnot_ps(sign_mask, v2);
    __m256 a3 = _mm256_andnot_ps(sign_mask, v3);

    float amax = hmax256_ps(_mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3)));
    float s0 = hsum256_ps(_mm256_add_ps(v0, v1));
    float s1 = hsum256_ps(_mm256_add_ps(v2, v3));

    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    out.dx[sb] = d;
    out.sum16[sb * 2] = s0;
    out.sum16[sb * 2 + 1] = s1;

    __m256 vinv = _mm256_set1_ps(inv_d);
    constexpr int rnd = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    __m256i q0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vinv), rnd));
    __m256i q1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vinv), rnd));
    __m256i q2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vinv), rnd));
    __m256i q3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vinv), rnd));

    __m256i p01 = _mm256_packs_epi32(q0, q1);
    __m256i p23 = _mm256_packs_epi32(q2, q3);
    __m256i packed = _mm256_packs_epi16(p01, p23);
    packed = _mm256_permutevar8x32_epi32(packed, perm);
    packed = _mm256_max_epi8(packed, min_i8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.qs.data() + sb * 32), packed);
}

static void quantize_f16_to_q8(const uint16_t* x_f16, int cols, CpuQ8Vec& out) {
    out.ensure(cols);
    int n_sub = cols >> 5;
    for (int sb = 0; sb < n_sub; ++sb) {
        const uint16_t* xp = x_f16 + sb * 32;
        __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 0)));
        __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 8)));
        __m256 v2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 16)));
        __m256 v3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + 24)));
        quantize_sub32_avx2(v0, v1, v2, v3, sb, out);
    }
}

static void quantize_f32_to_q8(const float* x_f32, int cols, CpuQ8Vec& out) {
    out.ensure(cols);
    int n_sub = cols >> 5;
    for (int sb = 0; sb < n_sub; ++sb) {
        const float* xp = x_f32 + sb * 32;
        __m256 v0 = _mm256_loadu_ps(xp + 0);
        __m256 v1 = _mm256_loadu_ps(xp + 8);
        __m256 v2 = _mm256_loadu_ps(xp + 16);
        __m256 v3 = _mm256_loadu_ps(xp + 24);
        quantize_sub32_avx2(v0, v1, v2, v3, sb, out);
    }
}

static inline void dot32_u8_i8_halves(__m256i w_u8, __m256i x_i8, int& d0, int& d1) {
    const __m128i ones = _mm_set1_epi16(1);
    __m256i p16 = _mm256_maddubs_epi16(w_u8, x_i8);
    __m128i lo = _mm256_castsi256_si128(p16);
    __m128i hi = _mm256_extracti128_si256(p16, 1);
    d0 = hsum128_i32(_mm_madd_epi16(lo, ones));
    d1 = hsum128_i32(_mm_madd_epi16(hi, ones));
}

static inline int dot32_u8_i8_full(__m256i w_u8, __m256i x_i8) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u8, x_i8), ones);
    __m128i lo = _mm256_castsi256_si128(p32);
    __m128i hi = _mm256_extracti128_si256(p32, 1);
    return hsum128_i32(_mm_add_epi32(lo, hi));
}

static float dot_q2k_q8_avx2(const uint8_t* row_ptr, const CpuQ8Vec& q8, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i m3 = _mm256_set1_epi8(3);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 84;
        float d = load_f16_unaligned(blk + 80);
        float dmin = load_f16_unaligned(blk + 82);
        for (int h = 0; h < 2; ++h) {
            const uint8_t* sc = blk + h * 8;
            __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16 + h * 32));
            for (int step = 0; step < 4; ++step) {
                int sb = b * 8 + h * 4 + step;
                __m256i w_u8 = _mm256_and_si256(_mm256_srli_epi16(q32, step * 2), m3);
                __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs.data() + sb * 32));
                int id0, id1;
                dot32_u8_i8_halves(w_u8, xv, id0, id1);
                uint8_t sb0 = sc[step * 2];
                uint8_t sb1 = sc[step * 2 + 1];
                float dx = q8.dx[sb];
                total += d * (float)(sb0 & 0x0F) * dx * (float)id0 - dmin * (float)(sb0 >> 4) * q8.sum16[sb * 2];
                total += d * (float)(sb1 & 0x0F) * dx * (float)id1 - dmin * (float)(sb1 >> 4) * q8.sum16[sb * 2 + 1];
            }
        }
    }
    return total;
}

static float dot_q3k_q8_avx2(const uint8_t* row_ptr, const CpuQ8Vec& q8, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i four = _mm256_set1_epi8(4);

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 110;
        __m256i hm32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
        const uint8_t* scales = blk + 96;
        float d = load_f16_unaligned(blk + 108);

        int sc[16];
        for (int j = 0; j < 4; ++j) {
            uint8_t s0 = scales[j], s1 = scales[4 + j], s2 = scales[8 + j];
            sc[j]      = (int)((s0 & 0x0F) | (((s2 >> 0) & 3) << 4)) - 32;
            sc[4 + j]  = (int)((s1 & 0x0F) | (((s2 >> 2) & 3) << 4)) - 32;
            sc[8 + j]  = (int)((s0 >> 4)   | (((s2 >> 4) & 3) << 4)) - 32;
            sc[12 + j] = (int)((s1 >> 4)   | (((s2 >> 6) & 3) << 4)) - 32;
        }

        for (int h = 0; h < 2; ++h) {
            __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 32 + h * 32));
            for (int step = 0; step < 4; ++step) {
                int sb = b * 8 + h * 4 + step;
                __m256i qlo = _mm256_and_si256(_mm256_srli_epi16(q32, step * 2), m3);
                __m256i bit_v = _mm256_set1_epi8((char)(1 << (h * 4 + step)));
                __m256i has_bit = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, bit_v), bit_v);
                __m256i w_u8 = _mm256_or_si256(qlo, _mm256_and_si256(has_bit, four));
                __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs.data() + sb * 32));
                int id0, id1;
                dot32_u8_i8_halves(w_u8, xv, id0, id1);
                float dx = q8.dx[sb];
                int sc0 = sc[h * 8 + step * 2];
                int sc1 = sc[h * 8 + step * 2 + 1];
                total += d * (
                    (float)sc0 * (dx * (float)id0 - 4.0f * q8.sum16[sb * 2]) +
                    (float)sc1 * (dx * (float)id1 - 4.0f * q8.sum16[sb * 2 + 1])
                );
            }
        }
    }
    return total;
}

static float dot_q4k_q8_avx2(const uint8_t* row_ptr, const CpuQ8Vec& q8, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 144;
        float d = load_f16_unaligned(blk);
        float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        for (int il = 0; il < 4; ++il) {
            int sc0, m0, sc1, m1;
            get_scale_min_k4(2 * il, scales, sc0, m0);
            get_scale_min_k4(2 * il + 1, scales, sc1, m1);
            __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + il * 32));
            __m256i w0 = _mm256_and_si256(q32, m4);
            __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), m4);
            int sb0 = b * 8 + 2 * il;
            int sb1 = sb0 + 1;
            int id0 = dot32_u8_i8_full(w0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs.data() + sb0 * 32)));
            int id1 = dot32_u8_i8_full(w1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs.data() + sb1 * 32)));
            total += d * (float)sc0 * q8.dx[sb0] * (float)id0 - dmin * (float)m0 * (q8.sum16[sb0 * 2] + q8.sum16[sb0 * 2 + 1]);
            total += d * (float)sc1 * q8.dx[sb1] * (float)id1 - dmin * (float)m1 * (q8.sum16[sb1 * 2] + q8.sum16[sb1 * 2 + 1]);
        }
    }
    return total;
}

static float dot_q5k_q8_avx2(const uint8_t* row_ptr, const CpuQ8Vec& q8, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(16);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 176;
        float d = load_f16_unaligned(blk);
        float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        __m256i qh32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 16));
        const uint8_t* qs = blk + 48;
        for (int il = 0; il < 4; ++il) {
            int sc0, m0, sc1, m1;
            get_scale_min_k4(2 * il, scales, sc0, m0);
            get_scale_min_k4(2 * il + 1, scales, sc1, m1);
            __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs + il * 32));
            __m256i b0 = _mm256_set1_epi8((char)(1 << (2 * il)));
            __m256i b1 = _mm256_set1_epi8((char)(1 << (2 * il + 1)));
            __m256i h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh32, b0), b0), bit16);
            __m256i h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh32, b1), b1), bit16);
            __m256i w0 = _mm256_or_si256(_mm256_and_si256(q32, m4), h0);
            __m256i w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q32, 4), m4), h1);
            int sb0 = b * 8 + 2 * il;
            int sb1 = sb0 + 1;
            int id0 = dot32_u8_i8_full(w0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs.data() + sb0 * 32)));
            int id1 = dot32_u8_i8_full(w1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs.data() + sb1 * 32)));
            total += d * (float)sc0 * q8.dx[sb0] * (float)id0 - dmin * (float)m0 * (q8.sum16[sb0 * 2] + q8.sum16[sb0 * 2 + 1]);
            total += d * (float)sc1 * q8.dx[sb1] * (float)id1 - dmin * (float)m1 * (q8.sum16[sb1 * 2] + q8.sum16[sb1 * 2 + 1]);
        }
    }
    return total;
}

static float dot_q6k_q8_avx2(const uint8_t* row_ptr, const CpuQ8Vec& q8, int cols) {
    int nb = cols >> 8;
    float total = 0.0f;
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 210;
        float d = load_f16_unaligned(blk + 208);
        for (int h = 0; h < 2; ++h) {
            __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + h * 64));
            __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + h * 64 + 32));
            __m256i qh  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 128 + h * 32));
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + h * 8);

            __m256i w_arr[4] = {
                _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30)),
                _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4), _mm256_and_si256(qh, m30)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30)),
            };
            for (int step = 0; step < 4; ++step) {
                int sb = b * 8 + h * 4 + step;
                int id0, id1;
                dot32_u8_i8_halves(w_arr[step], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q8.qs.data() + sb * 32)), id0, id1);
                float dx = q8.dx[sb];
                total += d * (
                    (float)sc[step * 2]     * (dx * (float)id0 - 32.0f * q8.sum16[sb * 2]) +
                    (float)sc[step * 2 + 1] * (dx * (float)id1 - 32.0f * q8.sum16[sb * 2 + 1])
                );
            }
        }
    }
    return total;
}

static inline float dot_kquant_q8_avx2(int ttype, const uint8_t* row_ptr, const CpuQ8Vec& q8, int cols) {
    switch (ttype) {
        case GGML_Q2_K: return dot_q2k_q8_avx2(row_ptr, q8, cols);
        case GGML_Q3_K: return dot_q3k_q8_avx2(row_ptr, q8, cols);
        case GGML_Q4_K: return dot_q4k_q8_avx2(row_ptr, q8, cols);
        case GGML_Q5_K: return dot_q5k_q8_avx2(row_ptr, q8, cols);
        case GGML_Q6_K: return dot_q6k_q8_avx2(row_ptr, q8, cols);
        default: return 0.0f;
    }
}

static inline float dot_kquant_avx2(int ttype, const uint8_t* row_ptr, const float* x, int cols) {
    switch (ttype) {
        case GGML_Q2_K: return dot_q2k_avx2(row_ptr, x, cols);
        case GGML_Q3_K: return dot_q3k_avx2(row_ptr, x, cols);
        case GGML_Q4_K: return dot_q4k_avx2(row_ptr, x, cols);
        case GGML_Q5_K: return dot_q5k_avx2(row_ptr, x, cols);
        case GGML_Q6_K: return dot_q6k_avx2(row_ptr, x, cols);
        default: return 0.0f;
    }
}

static std::vector<float> g_x_f32;
static std::vector<float> g_act_f32;
static CpuQ8Vec g_x_q8;
static CpuQ8Vec g_act_q8[8];

static inline float fast_expf_clamped(float x) {
    // Valid for x in [-80, 80]; max relative error < 3e-6 via range-reduced degree-5 Taylor.
    const float t = x * 1.4426950408889634f;
    const float r = _mm_cvtss_f32(_mm_round_ss(
        _mm_setzero_ps(), _mm_set_ss(t), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    const int n = (int)r;
    const float u = (t - r) * 0.6931471805599453f;
    const float p = 1.0f + u * (1.0f + u * (0.5f + u * (0.16666667f + u * (0.041666668f + u * 0.0083333338f))));
    uint32_t bits = (uint32_t)(n + 127) << 23;
    float pow2n;
    memcpy(&pow2n, &bits, sizeof(pow2n));
    return pow2n * p;
}

static inline float safe_silu(float g_val) {
    if (g_val < -80.0f) return 0.0f;
    if (g_val > 80.0f) return g_val;
    return g_val / (1.0f + fast_expf_clamped(-g_val));
}

extern "C" {

// Computes one weighted batch of missing MoE experts in-place on CPU RAM via AVX2+Q8+OpenMP!
// Input x is FP16 [hidden_dim], output out_y is FP16 [hidden_dim] accumulated across n_exp CPU experts.
__declspec(dllexport) void cpu_moe_batch_f16(
    const uint64_t* g_ptrs,
    const uint64_t* u_ptrs,
    const uint64_t* d_ptrs,
    const float* router_w,
    const uint16_t* x_f16,
    uint16_t* out_f16,
    int n_exp,
    int hidden_dim,
    int inter_dim,
    int gate_type,
    int up_type,
    int down_type,
    int num_threads
) {
    if (n_exp <= 0 || n_exp > 8) return;

    if ((int)g_act_f32.size() < n_exp * inter_dim) g_act_f32.resize((size_t)n_exp * inter_dim);
    float* act_ptr = g_act_f32.data();

    const bool use_q8 = ((hidden_dim & 255) == 0) && ((inter_dim & 255) == 0);
    if (use_q8) {
        quantize_f16_to_q8(x_f16, hidden_dim, g_x_q8);
        for (int e = 0; e < n_exp; ++e) {
            g_act_q8[e].ensure(inter_dim);
        }
    } else {
        if ((int)g_x_f32.size() < hidden_dim) g_x_f32.resize(hidden_dim);
        float* x_ptr = g_x_f32.data();
        int i = 0;
        for (; i + 8 <= hidden_dim; i += 8) {
            __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_f16 + i));
            _mm256_storeu_ps(x_ptr + i, _mm256_cvtph_ps(h8));
        }
        for (; i < hidden_dim; ++i) {
            x_ptr[i] = fp16_to_f32(x_f16[i]);
        }
    }

    size_t g_rb = kquant_row_bytes(gate_type, hidden_dim);
    size_t u_rb = kquant_row_bytes(up_type, hidden_dim);
    size_t d_rb = kquant_row_bytes(down_type, inter_dim);

    int use_threads = (num_threads > 0) ? num_threads : std::min(12, omp_get_max_threads());

    if (use_q8) {
        #pragma omp parallel num_threads(use_threads)
        {
            int total_gate_rows = n_exp * inter_dim;
            #pragma omp for schedule(static)
            for (int idx = 0; idx < total_gate_rows; ++idx) {
                if (idx + 1 < total_gate_rows) {
                    int ne = (idx + 1) / inter_dim;
                    int nr = (idx + 1) - ne * inter_dim;
                    _mm_prefetch(reinterpret_cast<const char*>((uintptr_t)g_ptrs[ne]) + (size_t)nr * g_rb, _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>((uintptr_t)u_ptrs[ne]) + (size_t)nr * u_rb, _MM_HINT_T0);
                }
                int e = idx / inter_dim;
                int r = idx - e * inter_dim;
                const uint8_t* gp = reinterpret_cast<const uint8_t*>((uintptr_t)g_ptrs[e]) + (size_t)r * g_rb;
                const uint8_t* up = reinterpret_cast<const uint8_t*>((uintptr_t)u_ptrs[e]) + (size_t)r * u_rb;
                float g_val = dot_kquant_q8_avx2(gate_type, gp, g_x_q8, hidden_dim);
                float u_val = dot_kquant_q8_avx2(up_type,   up, g_x_q8, hidden_dim);
                act_ptr[(size_t)e * inter_dim + r] = safe_silu(g_val) * u_val;
            }

            #pragma omp for schedule(static)
            for (int e = 0; e < n_exp; ++e) {
                quantize_f32_to_q8(act_ptr + (size_t)e * inter_dim, inter_dim, g_act_q8[e]);
            }

            #pragma omp for schedule(static)
            for (int r = 0; r < hidden_dim; ++r) {
                if (r + 1 < hidden_dim) {
                    for (int e = 0; e < n_exp; ++e) {
                        _mm_prefetch(reinterpret_cast<const char*>((uintptr_t)d_ptrs[e]) + (size_t)(r + 1) * d_rb, _MM_HINT_T0);
                    }
                }
                float acc = 0.0f;
                for (int e = 0; e < n_exp; ++e) {
                    const uint8_t* dp = reinterpret_cast<const uint8_t*>((uintptr_t)d_ptrs[e]) + (size_t)r * d_rb;
                    acc += router_w[e] * dot_kquant_q8_avx2(down_type, dp, g_act_q8[e], inter_dim);
                }
                out_f16[r] = f32_to_fp16(acc);
            }
        }
    } else {
        float* x_ptr = g_x_f32.data();
        #pragma omp parallel num_threads(use_threads)
        {
            int total_gate_rows = n_exp * inter_dim;
            #pragma omp for schedule(static)
            for (int idx = 0; idx < total_gate_rows; ++idx) {
                if (idx + 1 < total_gate_rows) {
                    int ne = (idx + 1) / inter_dim;
                    int nr = (idx + 1) - ne * inter_dim;
                    _mm_prefetch(reinterpret_cast<const char*>((uintptr_t)g_ptrs[ne]) + (size_t)nr * g_rb, _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>((uintptr_t)u_ptrs[ne]) + (size_t)nr * u_rb, _MM_HINT_T0);
                }
                int e = idx / inter_dim;
                int r = idx - e * inter_dim;
                const uint8_t* gp = reinterpret_cast<const uint8_t*>((uintptr_t)g_ptrs[e]) + (size_t)r * g_rb;
                const uint8_t* up = reinterpret_cast<const uint8_t*>((uintptr_t)u_ptrs[e]) + (size_t)r * u_rb;
                float g_val = dot_kquant_avx2(gate_type, gp, x_ptr, hidden_dim);
                float u_val = dot_kquant_avx2(up_type,   up, x_ptr, hidden_dim);
                act_ptr[(size_t)e * inter_dim + r] = safe_silu(g_val) * u_val;
            }

            #pragma omp for schedule(static)
            for (int r = 0; r < hidden_dim; ++r) {
                if (r + 1 < hidden_dim) {
                    for (int e = 0; e < n_exp; ++e) {
                        _mm_prefetch(reinterpret_cast<const char*>((uintptr_t)d_ptrs[e]) + (size_t)(r + 1) * d_rb, _MM_HINT_T0);
                    }
                }
                float acc = 0.0f;
                for (int e = 0; e < n_exp; ++e) {
                    const uint8_t* dp = reinterpret_cast<const uint8_t*>((uintptr_t)d_ptrs[e]) + (size_t)r * d_rb;
                    acc += router_w[e] * dot_kquant_avx2(down_type, dp, act_ptr + (size_t)e * inter_dim, inter_dim);
                }
                out_f16[r] = f32_to_fp16(acc);
            }
        }
    }
}

// Persistent lock-free 6-worker Win32 HANDLE-per-thread parallel pread pool (0 OpenMP contention!)
namespace {
constexpr int IO_POOL_WORKERS = 6;
struct IOPool {
    std::thread workers[IO_POOL_WORKERS];
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::once_flag init_flag;
    bool stop = false;

    const wchar_t* cur_path = nullptr;
    int cur_n = 0;
    const uint64_t* cur_off = nullptr;
    const uint32_t* cur_sz = nullptr;
    const uint64_t* cur_dst = nullptr;
    std::atomic<int> next_idx{0};
    std::atomic<int> active_done{0};
    std::atomic<int> ok_all{1};
    uint64_t epoch = 0;

    static void read_one(HANDLE& h, std::wstring& h_path, const wchar_t* path, uint64_t off, uint32_t sz, uint64_t dst_p, std::atomic<int>& ok_flag) {
        if (h == INVALID_HANDLE_VALUE || h_path != path) {
            if (h != INVALID_HANDLE_VALUE) { CloseHandle(h); h = INVALID_HANDLE_VALUE; }
            h = CreateFileW(
                path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr
            );
            if (h != INVALID_HANDLE_VALUE) h_path = path;
        }
        if (h == INVALID_HANDLE_VALUE) { ok_flag.store(0, std::memory_order_relaxed); return; }
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG)off;
        if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) { ok_flag.store(0, std::memory_order_relaxed); return; }
        uint8_t* dst = reinterpret_cast<uint8_t*>((uintptr_t)dst_p);
        DWORD rem = (DWORD)sz;
        DWORD done = 0;
        while (rem > 0) {
            DWORD nr = 0;
            if (!ReadFile(h, dst + done, rem, &nr, nullptr) || nr == 0) {
                ok_flag.store(0, std::memory_order_relaxed);
                return;
            }
            done += nr;
            rem -= nr;
        }
    }

    void worker_loop(int wid) {
        (void)wid;
        HANDLE h = INVALID_HANDLE_VALUE;
        std::wstring h_path;
        uint64_t seen_epoch = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&] { return stop || epoch != seen_epoch; });
                if (stop) break;
                seen_epoch = epoch;
            }
            for (;;) {
                int idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= cur_n) break;
                read_one(h, h_path, cur_path, cur_off[idx], cur_sz[idx], cur_dst[idx], ok_all);
            }
            if (active_done.fetch_add(1, std::memory_order_acq_rel) + 1 == IO_POOL_WORKERS) {
                std::lock_guard<std::mutex> lk(mu);
                cv_done.notify_one();
            }
        }
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }

    void ensure_init() {
        std::call_once(init_flag, [this]() {
            for (int w = 0; w < IO_POOL_WORKERS; ++w) {
                workers[w] = std::thread(&IOPool::worker_loop, this, w);
                workers[w].detach();
            }
        });
    }

    int run(const wchar_t* path, int n_reads, const uint64_t* offsets, const uint32_t* sizes, const uint64_t* dst_ptrs) {
        ensure_init();
        ok_all.store(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_path = path;
            cur_n = n_reads;
            cur_off = offsets;
            cur_sz = sizes;
            cur_dst = dst_ptrs;
            next_idx.store(0, std::memory_order_relaxed);
            active_done.store(0, std::memory_order_relaxed);
            ++epoch;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return active_done.load(std::memory_order_acquire) >= IO_POOL_WORKERS; });
        return ok_all.load(std::memory_order_relaxed) ? 0 : -1;
    }
};
IOPool g_io_pool;
HANDLE g_single_handle = INVALID_HANDLE_VALUE;
std::wstring g_single_path;
} // namespace

__declspec(dllexport) int cpu_quant_abi_version() {
    return 201;
}

__declspec(dllexport) int cpu_parallel_pread_batch(
    const wchar_t* path,
    int n_reads,
    const uint64_t* offsets,
    const uint32_t* sizes,
    const uint64_t* dst_ptrs,
    int num_threads
) {
    (void)num_threads;
    if (n_reads <= 0 || path == nullptr) return 0;
    if (n_reads == 1) {
        const uint32_t total_sz = sizes[0];
        if (total_sz >= 1048576u) {
            constexpr int kChunks = 3;
            uint64_t sub_off[kChunks];
            uint32_t sub_sz[kChunks];
            uint64_t sub_dst[kChunks];
            const uint32_t chunk_sz = (total_sz / kChunks) & ~4095u;
            uint32_t pos = 0;
            for (int c = 0; c < kChunks; ++c) {
                uint32_t len = (c == kChunks - 1) ? (total_sz - pos) : chunk_sz;
                sub_off[c] = offsets[0] + (uint64_t)pos;
                sub_sz[c]  = len;
                sub_dst[c] = dst_ptrs[0] + (uint64_t)pos;
                pos += len;
            }
            return g_io_pool.run(path, kChunks, sub_off, sub_sz, sub_dst);
        }
        std::atomic<int> ok1{1};
        IOPool::read_one(g_single_handle, g_single_path, path, offsets[0], sizes[0], dst_ptrs[0], ok1);
        return ok1.load() ? 0 : -1;
    }
    return g_io_pool.run(path, n_reads, offsets, sizes, dst_ptrs);
}

}
