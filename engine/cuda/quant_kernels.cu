#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define GGML_Q2_K 10
#define GGML_Q3_K 11
#define GGML_Q4_K 12
#define GGML_Q5_K 13
#define GGML_Q6_K 14

struct Ptr8 {
    const uint8_t* p[8];
};

// Shared-memory Q8_1 quantized activation tile (supports cols <= 4096)
struct Q8Shared {
    int32_t q4[1024];    // 4096 int8 activations packed as int32x4
    float dx[128];       // 1 scale per 32 activations
    float sum16[256];    // exact FP32 sum per 16 activations (for dmin * m subtraction)
};

static __device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    uintptr_t addr = (uintptr_t)p;
    if ((addr & 3) == 0) {
        return *reinterpret_cast<const uint32_t*>(p);
    }
    if ((addr & 1) == 0) {
        // addr % 4 == 2: two 4-byte-aligned uint32 loads + single-cycle SHF.R
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p - 2);
        return __funnelshift_r(p4[0], p4[1], 16);
    }
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static __device__ __forceinline__ float load_f16_unaligned(const uint8_t* ptr) {
    uint16_t bits = (((uintptr_t)ptr & 1) == 0)
        ? *reinterpret_cast<const uint16_t*>(ptr)
        : ((uint16_t)ptr[0] | ((uint16_t)ptr[1] << 8));
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

static __device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

static __device__ __forceinline__ void quantize_x_q8_shared(
    const __half* __restrict__ x,
    int cols,
    Q8Shared& s_q8
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_sub = cols >> 5;
    int8_t* q_bytes = reinterpret_cast<int8_t*>(s_q8.q4);

    for (int sb = warp_id; sb < n_sub; sb += 4) {
        float v = __half2float(x[(size_t)sb * 32 + lane]);
        float amax = fabsf(v);
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, m));
        }
        float d = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        q_bytes[sb * 32 + lane] = (int8_t)q;
        if (lane == 0) {
            s_q8.dx[sb] = d;
        }

        float s16 = v;
        #pragma unroll
        for (int m = 8; m > 0; m >>= 1) {
            s16 += __shfl_xor_sync(0xFFFFFFFF, s16, m);
        }
        if ((lane & 15) == 0) {
            s_q8.sum16[sb * 2 + (lane >> 4)] = s16;
        }
    }
    __syncthreads();
}

static __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

static __device__ __forceinline__ size_t kquant_row_bytes(int ttype, int cols) {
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

// ============================================================================
// Templated Per-Lane Multi-Vector Dot-Product Helpers (TM in {1..8})
// ============================================================================

template<int TM>
static __device__ __forceinline__ void lane_gemm_q2k(
    const uint8_t* row_ptr,
    const __half* __restrict__ X,
    const float* __restrict__ s_x,
    int cols,
    int lane,
    float acc[TM]
) {
    int n_blocks = cols >> 8;
    int is_off = lane >> 4;
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + b * 84;
        float d = load_f16_unaligned(blk + 80);
        float dmin = load_f16_unaligned(blk + 82);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* sc = blk + h * 8;
            uint8_t qbyte = blk[16 + h * 32 + lane];
            int base_col = b * 256 + h * 128 + lane;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                uint8_t sb = sc[step * 2 + is_off];
                float dl = d * (float)(sb & 0x0F);
                float ml = dmin * (float)(sb >> 4);
                float q = (float)((qbyte >> (step * 2)) & 3);
                float w = dl * q - ml;
                int c_idx = base_col + step * 32;
                if (TM == 1 && s_x != nullptr) {
                    acc[0] += w * s_x[c_idx];
                } else {
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        acc[m] += w * __half2float(X[(size_t)m * cols + c_idx]);
                    }
                }
            }
        }
    }
}

template<int TM>
static __device__ __forceinline__ void lane_gemm_q3k(
    const uint8_t* row_ptr,
    const __half* __restrict__ X,
    const float* __restrict__ s_x,
    int cols,
    int lane,
    float acc[TM]
) {
    int n_blocks = cols >> 8;
    int is_off = lane >> 4;
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + b * 110;
        const uint8_t* hmask = blk;
        const uint8_t* scales = blk + 96;
        float d = load_f16_unaligned(blk + 108);

        int sc[16];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t s0 = scales[j];
            uint8_t s1 = scales[4 + j];
            uint8_t s2 = scales[8 + j];
            sc[j]      = (int)((s0 & 0x0F) | (((s2 >> 0) & 3) << 4)) - 32;
            sc[4 + j]  = (int)((s1 & 0x0F) | (((s2 >> 2) & 3) << 4)) - 32;
            sc[8 + j]  = (int)((s0 >> 4)   | (((s2 >> 4) & 3) << 4)) - 32;
            sc[12 + j] = (int)((s1 >> 4)   | (((s2 >> 6) & 3) << 4)) - 32;
        }
        uint8_t hm = hmask[lane];

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint8_t qbyte = blk[32 + h * 32 + lane];
            int base_col = b * 256 + h * 128 + lane;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int bit_mask = 1 << (h * 4 + step);
                int low2 = (qbyte >> (step * 2)) & 3;
                int w_int = low2 - ((hm & bit_mask) ? 0 : 4);
                int is = h * 8 + step * 2 + is_off;
                float w = d * (float)sc[is] * (float)w_int;
                int c_idx = base_col + step * 32;
                if (TM == 1 && s_x != nullptr) {
                    acc[0] += w * s_x[c_idx];
                } else {
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        acc[m] += w * __half2float(X[(size_t)m * cols + c_idx]);
                    }
                }
            }
        }
    }
}

template<int TM>
static __device__ __forceinline__ void lane_gemm_q4k(
    const uint8_t* row_ptr,
    const __half* __restrict__ X,
    const float* __restrict__ s_x,
    int cols,
    int lane,
    float acc[TM]
) {
    int n_blocks = cols >> 8;
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + b * 144;
        float d = load_f16_unaligned(blk);
        float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        int base_col = b * 256;
        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            int sc0, m0, sc1, m1;
            get_scale_min_k4(2 * il, scales, sc0, m0);
            get_scale_min_k4(2 * il + 1, scales, sc1, m1);
            uint8_t qbyte = qs[il * 32 + lane];
            float w0 = d * (float)sc0 * (float)(qbyte & 0x0F) - dmin * (float)m0;
            float w1 = d * (float)sc1 * (float)(qbyte >> 4)   - dmin * (float)m1;
            int c0 = base_col + il * 64 + lane;
            int c1 = c0 + 32;
            if (TM == 1 && s_x != nullptr) {
                acc[0] += w0 * s_x[c0] + w1 * s_x[c1];
            } else {
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    acc[m] += w0 * __half2float(X[(size_t)m * cols + c0]);
                    acc[m] += w1 * __half2float(X[(size_t)m * cols + c1]);
                }
            }
        }
    }
}

template<int TM>
static __device__ __forceinline__ void lane_gemm_q5k(
    const uint8_t* row_ptr,
    const __half* __restrict__ X,
    const float* __restrict__ s_x,
    int cols,
    int lane,
    float acc[TM]
) {
    int n_blocks = cols >> 8;
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + b * 176;
        float d = load_f16_unaligned(blk);
        float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        uint8_t qh_byte = blk[16 + lane];
        const uint8_t* qs = blk + 48;
        int base_col = b * 256;
        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            int sc0, m0, sc1, m1;
            get_scale_min_k4(2 * il, scales, sc0, m0);
            get_scale_min_k4(2 * il + 1, scales, sc1, m1);
            uint8_t qbyte = qs[il * 32 + lane];
            int q_lo = (qbyte & 0x0F) + ((qh_byte & (1 << (2 * il))) ? 16 : 0);
            int q_hi = (qbyte >> 4)   + ((qh_byte & (1 << (2 * il + 1))) ? 16 : 0);
            float w0 = d * (float)sc0 * (float)q_lo - dmin * (float)m0;
            float w1 = d * (float)sc1 * (float)q_hi - dmin * (float)m1;
            int c0 = base_col + il * 64 + lane;
            int c1 = c0 + 32;
            if (TM == 1 && s_x != nullptr) {
                acc[0] += w0 * s_x[c0] + w1 * s_x[c1];
            } else {
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    acc[m] += w0 * __half2float(X[(size_t)m * cols + c0]);
                    acc[m] += w1 * __half2float(X[(size_t)m * cols + c1]);
                }
            }
        }
    }
}

template<int TM>
static __device__ __forceinline__ void lane_gemm_q6k(
    const uint8_t* row_ptr,
    const __half* __restrict__ X,
    const float* __restrict__ s_x,
    int cols,
    int lane,
    float acc[TM]
) {
    int n_blocks = cols >> 8;
    int is = lane >> 4;
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + b * 210;
        float d = load_f16_unaligned(blk + 208);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = blk + h * 64;
            const uint8_t* qh = blk + 128 + h * 32;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + h * 8);
            int base_col = b * 256 + h * 128 + lane;

            uint8_t ql0 = ql[lane];
            uint8_t ql1 = ql[lane + 32];
            uint8_t qh0 = qh[lane];

            int q1 = (int)((ql0 & 0x0F) | (((qh0 >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0F) | (((qh0 >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql0 >> 4)   | (((qh0 >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql1 >> 4)   | (((qh0 >> 6) & 3) << 4)) - 32;

            float w1 = d * (float)sc[is + 0] * (float)q1;
            float w2 = d * (float)sc[is + 2] * (float)q2;
            float w3 = d * (float)sc[is + 4] * (float)q3;
            float w4 = d * (float)sc[is + 6] * (float)q4;

            if (TM == 1 && s_x != nullptr) {
                acc[0] += w1 * s_x[base_col]
                        + w2 * s_x[base_col + 32]
                        + w3 * s_x[base_col + 64]
                        + w4 * s_x[base_col + 96];
            } else {
                #pragma unroll
                for (int m = 0; m < TM; ++m) {
                    const __half* xm = X + (size_t)m * cols + base_col;
                    acc[m] += w1 * __half2float(xm[0])
                            + w2 * __half2float(xm[32])
                            + w3 * __half2float(xm[64])
                            + w4 * __half2float(xm[96]);
                }
            }
        }
    }
}

template<int TM>
static __device__ __forceinline__ void lane_gemm_dispatch(
    int ttype, const uint8_t* row_ptr, const __half* X, const float* s_x, int cols, int lane, float acc[TM]
) {
    switch (ttype) {
        case GGML_Q2_K: lane_gemm_q2k<TM>(row_ptr, X, s_x, cols, lane, acc); break;
        case GGML_Q3_K: lane_gemm_q3k<TM>(row_ptr, X, s_x, cols, lane, acc); break;
        case GGML_Q4_K: lane_gemm_q4k<TM>(row_ptr, X, s_x, cols, lane, acc); break;
        case GGML_Q5_K: lane_gemm_q5k<TM>(row_ptr, X, s_x, cols, lane, acc); break;
        case GGML_Q6_K: lane_gemm_q6k<TM>(row_ptr, X, s_x, cols, lane, acc); break;
        default:
            #pragma unroll
            for (int m = 0; m < TM; ++m) acc[m] = 0.0f;
            break;
    }
}

static __device__ __forceinline__ float lane_dot_dispatch(
    int ttype, const uint8_t* row_ptr, const __half* x, const float* s_x, int cols, int lane
) {
    float acc[1];
    lane_gemm_dispatch<1>(ttype, row_ptr, x, s_x, cols, lane, acc);
    return acc[0];
}

// ============================================================================
// Vectorized uint32 + __dp4a Q8_1 Per-Lane Dot Products (cols <= 4096)
// ============================================================================

static __device__ __forceinline__ float dp4a_dot_q2k(
    const uint8_t* row_ptr, const Q8Shared& s_q8, int cols, int lane
) {
    int n_blocks = cols >> 8;
    int r = lane & 7;
    int step = lane >> 3;
    int is_off = r >> 2;
    float acc = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 84;
        float d = load_f16_unaligned(blk + 80);
        float dmin = load_f16_unaligned(blk + 82);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t q4 = load_u32_unaligned(blk + 16 + h * 32 + r * 4);
            uint8_t sb_byte = blk[h * 8 + step * 2 + is_off];
            float dl = d * (float)(sb_byte & 0x0F);
            float ml = dmin * (float)(sb_byte >> 4);
            uint32_t w4 = (q4 >> (step * 2)) & 0x03030303u;
            int sb_idx = b * 8 + h * 4 + step;
            int dot = __dp4a((int)w4, s_q8.q4[sb_idx * 8 + r], 0);
            acc += dl * s_q8.dx[sb_idx] * (float)dot;
            if ((r & 3) == 0) {
                acc -= ml * s_q8.sum16[sb_idx * 2 + is_off];
            }
        }
    }
    return acc;
}

static __device__ __forceinline__ float dp4a_dot_q3k(
    const uint8_t* row_ptr, const Q8Shared& s_q8, int cols, int lane
) {
    int n_blocks = cols >> 8;
    int r = lane & 7;
    int step = lane >> 3;
    int is_off = r >> 2;
    int is0 = step * 2 + is_off;
    int j = is0 & 3;
    int half_flag = is0 >> 2;
    int s_idx = j + (half_flag << 2);
    int sh0 = half_flag * 2;
    int sh1 = 4 + sh0;
    float acc = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 110;
        const uint8_t* scales = blk + 96;
        float d = load_f16_unaligned(blk + 108);

        uint8_t s_ab = scales[s_idx];
        uint8_t s_hi = scales[8 + j];
        int sc_h0 = (int)((s_ab & 0x0F) | (((s_hi >> sh0) & 3) << 4)) - 32;
        int sc_h1 = (int)((s_ab >> 4)   | (((s_hi >> sh1) & 3) << 4)) - 32;

        uint32_t hm4 = load_u32_unaligned(blk + r * 4);
        uint32_t q4_0 = load_u32_unaligned(blk + 32 + r * 4);
        uint32_t q4_1 = load_u32_unaligned(blk + 64 + r * 4);

        uint32_t lo0 = (q4_0 >> (step * 2)) & 0x03030303u;
        uint32_t absent0 = ((~hm4) >> step) & 0x01010101u;
        uint32_t w4_0 = lo0 | (absent0 * 0xFCu);
        int sb0 = b * 8 + step;
        int dot0 = __dp4a((int)w4_0, s_q8.q4[sb0 * 8 + r], 0);

        uint32_t lo1 = (q4_1 >> (step * 2)) & 0x03030303u;
        uint32_t absent1 = ((~hm4) >> (4 + step)) & 0x01010101u;
        uint32_t w4_1 = lo1 | (absent1 * 0xFCu);
        int sb1 = sb0 + 4;
        int dot1 = __dp4a((int)w4_1, s_q8.q4[sb1 * 8 + r], 0);

        acc += d * ((float)sc_h0 * s_q8.dx[sb0] * (float)dot0 + (float)sc_h1 * s_q8.dx[sb1] * (float)dot1);
    }
    return acc;
}

static __device__ __forceinline__ float dp4a_dot_q4k(
    const uint8_t* row_ptr, const Q8Shared& s_q8, int cols, int lane
) {
    int n_blocks = cols >> 8;
    int r = lane & 7;
    int il = lane >> 3;
    float acc = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 144;
        float d = load_f16_unaligned(blk);
        float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        uint32_t q4 = load_u32_unaligned(blk + 16 + il * 32 + r * 4);

        int sc0, m0, sc1, m1;
        get_scale_min_k4(2 * il, scales, sc0, m0);
        get_scale_min_k4(2 * il + 1, scales, sc1, m1);

        int sb0 = b * 8 + 2 * il;
        int sb1 = sb0 + 1;
        int dot0 = __dp4a((int)(q4 & 0x0F0F0F0Fu), s_q8.q4[sb0 * 8 + r], 0);
        int dot1 = __dp4a((int)((q4 >> 4) & 0x0F0F0F0Fu), s_q8.q4[sb1 * 8 + r], 0);
        acc += d * ((float)sc0 * s_q8.dx[sb0] * (float)dot0 + (float)sc1 * s_q8.dx[sb1] * (float)dot1);
        if (r == 0) {
            acc -= dmin * ((float)m0 * (s_q8.sum16[sb0 * 2] + s_q8.sum16[sb0 * 2 + 1]) +
                           (float)m1 * (s_q8.sum16[sb1 * 2] + s_q8.sum16[sb1 * 2 + 1]));
        }
    }
    return acc;
}

static __device__ __forceinline__ float dp4a_dot_q5k(
    const uint8_t* row_ptr, const Q8Shared& s_q8, int cols, int lane
) {
    int n_blocks = cols >> 8;
    int r = lane & 7;
    int il = lane >> 3;
    float acc = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 176;
        float d = load_f16_unaligned(blk);
        float dmin = load_f16_unaligned(blk + 2);
        const uint8_t* scales = blk + 4;
        uint32_t qh4 = load_u32_unaligned(blk + 16 + r * 4);
        uint32_t q4 = load_u32_unaligned(blk + 48 + il * 32 + r * 4);

        int sc0, m0, sc1, m1;
        get_scale_min_k4(2 * il, scales, sc0, m0);
        get_scale_min_k4(2 * il + 1, scales, sc1, m1);

        uint32_t w0 = (q4 & 0x0F0F0F0Fu) | (((qh4 >> (2 * il)) & 0x01010101u) << 4);
        uint32_t w1 = ((q4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> (2 * il + 1)) & 0x01010101u) << 4);

        int sb0 = b * 8 + 2 * il;
        int sb1 = sb0 + 1;
        int dot0 = __dp4a((int)w0, s_q8.q4[sb0 * 8 + r], 0);
        int dot1 = __dp4a((int)w1, s_q8.q4[sb1 * 8 + r], 0);
        acc += d * ((float)sc0 * s_q8.dx[sb0] * (float)dot0 + (float)sc1 * s_q8.dx[sb1] * (float)dot1);
        if (r == 0) {
            acc -= dmin * ((float)m0 * (s_q8.sum16[sb0 * 2] + s_q8.sum16[sb0 * 2 + 1]) +
                           (float)m1 * (s_q8.sum16[sb1 * 2] + s_q8.sum16[sb1 * 2 + 1]));
        }
    }
    return acc;
}

static __device__ __forceinline__ float dp4a_dot_q6k(
    const uint8_t* row_ptr, const Q8Shared& s_q8, int cols, int lane
) {
    int n_blocks = cols >> 8;
    int r = lane & 7;
    int step = lane >> 3;
    int ql_off = ((step & 1) << 5) + r * 4;
    int is = step * 2 + (r >> 2);
    float acc = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + (size_t)b * 210;
        float d = load_f16_unaligned(blk + 208);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint8_t* ql = blk + h * 64;
            const uint8_t* qh = blk + 128 + h * 32;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + h * 8);
            uint32_t ql4 = load_u32_unaligned(ql + ql_off);
            uint32_t qh4 = load_u32_unaligned(qh + r * 4);
            uint32_t low4 = ((step & 2) ? (ql4 >> 4) : ql4) & 0x0F0F0F0Fu;
            uint32_t hi2 = ((qh4 >> (step * 2)) & 0x03030303u) << 4;
            uint32_t u6 = low4 | hi2;
            uint32_t w4 = (u6 & 0x1F1F1F1Fu) | ((((~u6) >> 5) & 0x01010101u) * 0xE0u);
            int sb_idx = b * 8 + h * 4 + step;
            int dot = __dp4a((int)w4, s_q8.q4[sb_idx * 8 + r], 0);
            acc += d * (float)sc[is] * s_q8.dx[sb_idx] * (float)dot;
        }
    }
    return acc;
}

template<int TTYPE>
static __device__ __forceinline__ float dp4a_dot_t(
    const uint8_t* row_ptr, const Q8Shared& s_q8, int cols, int lane
) {
    if constexpr (TTYPE == GGML_Q2_K) return dp4a_dot_q2k(row_ptr, s_q8, cols, lane);
    if constexpr (TTYPE == GGML_Q3_K) return dp4a_dot_q3k(row_ptr, s_q8, cols, lane);
    if constexpr (TTYPE == GGML_Q4_K) return dp4a_dot_q4k(row_ptr, s_q8, cols, lane);
    if constexpr (TTYPE == GGML_Q5_K) return dp4a_dot_q5k(row_ptr, s_q8, cols, lane);
    if constexpr (TTYPE == GGML_Q6_K) return dp4a_dot_q6k(row_ptr, s_q8, cols, lane);
    return 0.0f;
}

static __device__ __forceinline__ float dp4a_dot_dispatch(
    int ttype, const uint8_t* row_ptr, const Q8Shared& s_q8, int cols, int lane
) {
    switch (ttype) {
        case GGML_Q2_K: return dp4a_dot_q2k(row_ptr, s_q8, cols, lane);
        case GGML_Q3_K: return dp4a_dot_q3k(row_ptr, s_q8, cols, lane);
        case GGML_Q4_K: return dp4a_dot_q4k(row_ptr, s_q8, cols, lane);
        case GGML_Q5_K: return dp4a_dot_q5k(row_ptr, s_q8, cols, lane);
        case GGML_Q6_K: return dp4a_dot_q6k(row_ptr, s_q8, cols, lane);
        default: return 0.0f;
    }
}

__global__ void quantize_q8_global_kernel(
    const __half* __restrict__ X,
    int cols,
    int n_vecs,
    Q8Shared* __restrict__ out_q8
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int global_warp = blockIdx.x * 4 + warp_id;
    int n_sub = cols >> 5;
    int total_sub = n_vecs * n_sub;
    if (global_warp >= total_sub) return;

    int v_idx = global_warp / n_sub;
    int sb = global_warp - v_idx * n_sub;
    const __half* xv = X + (size_t)v_idx * cols + (size_t)sb * 32;

    float v = __half2float(xv[lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, m));
    }
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    reinterpret_cast<int8_t*>(out_q8[v_idx].q4)[sb * 32 + lane] = (int8_t)q;
    if (lane == 0) {
        out_q8[v_idx].dx[sb] = d;
    }
    float s16 = v;
    #pragma unroll
    for (int m = 8; m > 0; m >>= 1) {
        s16 += __shfl_xor_sync(0xFFFFFFFF, s16, m);
    }
    if ((lane & 15) == 0) {
        out_q8[v_idx].sum16[sb * 2 + (lane >> 4)] = s16;
    }
}

static Q8Shared* d_q8_pool = nullptr;
static inline Q8Shared* get_q8_pool() {
    if (d_q8_pool == nullptr) {
        Q8Shared* tmp = nullptr;
        cudaError_t err = cudaMalloc((void**)&tmp, 8 * sizeof(Q8Shared));
        if (err == cudaSuccess && tmp != nullptr) {
            d_q8_pool = tmp;
        } else {
            if (tmp != nullptr) cudaFree(tmp);
            return nullptr;
        }
    }
    return d_q8_pool;
}

static inline bool is_supported_kquant(int t) {
    return t >= GGML_Q2_K && t <= GGML_Q6_K;
}

static inline void launch_quant_q8_vecs(const __half* x, int cols, int n_vecs, Q8Shared* dst, cudaStream_t s) {
    int n_sub = (cols >> 5) * n_vecs;
    quantize_q8_global_kernel<<<(n_sub + 3) / 4, 128, 0, s>>>(x, cols, n_vecs, dst);
}

// ============================================================================
// Single-Matrix GEMV Kernels (M == 1, Global L2-Cached Q8_1 + __dp4a, 0 Shmem)
// ============================================================================

template<int TTYPE>
__global__ void generic_gemv_q8_kernel(
    const uint8_t* __restrict__ W,
    const Q8Shared* __restrict__ d_q8,
    __half* __restrict__ y,
    int rows,
    int cols
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;
    const uint8_t* row_ptr = W + (size_t)row * kquant_row_bytes(TTYPE, cols);
    float acc = warp_reduce_sum(dp4a_dot_t<TTYPE>(row_ptr, d_q8[0], cols, lane));
    if (lane == 0) y[row] = __float2half(acc);
}

template<int TTYPE>
__global__ void generic_gemv_f16_kernel(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ x,
    __half* __restrict__ y,
    int rows,
    int cols
) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;
    const uint8_t* row_ptr = W + (size_t)row * kquant_row_bytes(TTYPE, cols);
    float acc = warp_reduce_sum(lane_dot_dispatch(TTYPE, row_ptr, x, nullptr, cols, lane));
    if (lane == 0) y[row] = __float2half(acc);
}

// ============================================================================
// Small-Batch Quantized GEMM Kernel (2 <= M <= 8, zero FP16 weight materialization!)
// ============================================================================

template<int TM>
__global__ void small_m_gemm_f16_kernel(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ X,
    __half* __restrict__ Y,
    int M_actual,
    int rows,
    int cols,
    int ttype
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const uint8_t* row_ptr = W + (size_t)row * kquant_row_bytes(ttype, cols);
    float acc[TM];
    lane_gemm_dispatch<TM>(ttype, row_ptr, X, nullptr, cols, lane, acc);

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0 && m < M_actual) {
            Y[(size_t)m * rows + row] = __float2half(s);
        }
    }
}

// ============================================================================
// Fused Single-Launch QKV GEMV Kernel (0 shmem, Global L2 Q8_1 + __dp4a!)
// ============================================================================

__global__ void qkv_fused_gemv_q8_kernel(
    const uint8_t* __restrict__ Wq, int tq, int rq, int gq, __half* __restrict__ yq,
    const uint8_t* __restrict__ Wk, int tk, int rk, int gk, __half* __restrict__ yk,
    const uint8_t* __restrict__ Wv, int tv, int rv,       __half* __restrict__ yv,
    const Q8Shared* __restrict__ d_q8,
    int cols
) {
    int bid = blockIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const uint8_t* W;
    int tt, row, max_r;
    __half* y;

    if (bid < gq) {
        W = Wq; tt = tq; y = yq; max_r = rq; row = bid * 4 + warp_id;
    } else if (bid < gq + gk) {
        W = Wk; tt = tk; y = yk; max_r = rk; row = (bid - gq) * 4 + warp_id;
    } else {
        W = Wv; tt = tv; y = yv; max_r = rv; row = (bid - gq - gk) * 4 + warp_id;
    }

    if (row >= max_r) return;
    const uint8_t* row_ptr = W + (size_t)row * kquant_row_bytes(tt, cols);
    float acc = warp_reduce_sum(dp4a_dot_dispatch(tt, row_ptr, d_q8[0], cols, lane));
    if (lane == 0) y[row] = __float2half(acc);
}

template<int TQ>
__global__ void qkv_fused_gemv_q8_same_kernel(
    const uint8_t* __restrict__ Wq, int rq, int gq, __half* __restrict__ yq,
    const uint8_t* __restrict__ Wk, int rk, int gk, __half* __restrict__ yk,
    const uint8_t* __restrict__ Wv, int rv,         __half* __restrict__ yv,
    const Q8Shared* __restrict__ d_q8,
    int cols
) {
    int bid = blockIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const uint8_t* W;
    int row, max_r;
    __half* y;

    if (bid < gq) {
        W = Wq; y = yq; max_r = rq; row = bid * 4 + warp_id;
    } else if (bid < gq + gk) {
        W = Wk; y = yk; max_r = rk; row = (bid - gq) * 4 + warp_id;
    } else {
        W = Wv; y = yv; max_r = rv; row = (bid - gq - gk) * 4 + warp_id;
    }

    if (row >= max_r) return;
    const uint8_t* row_ptr = W + (size_t)row * kquant_row_bytes(TQ, cols);
    float acc = warp_reduce_sum(dp4a_dot_t<TQ>(row_ptr, d_q8[0], cols, lane));
    if (lane == 0) y[row] = __float2half(acc);
}

__global__ void qkv_fused_gemv_f16_kernel(
    const uint8_t* __restrict__ Wq, int tq, int rq, int gq, __half* __restrict__ yq,
    const uint8_t* __restrict__ Wk, int tk, int rk, int gk, __half* __restrict__ yk,
    const uint8_t* __restrict__ Wv, int tv, int rv,       __half* __restrict__ yv,
    const __half* __restrict__ x,
    int cols
) {
    int bid = blockIdx.x;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const uint8_t* W;
    int tt, row, max_r;
    __half* y;

    if (bid < gq) {
        W = Wq; tt = tq; y = yq; max_r = rq; row = bid * 4 + warp_id;
    } else if (bid < gq + gk) {
        W = Wk; tt = tk; y = yk; max_r = rk; row = (bid - gq) * 4 + warp_id;
    } else {
        W = Wv; tt = tv; y = yv; max_r = rv; row = (bid - gq - gk) * 4 + warp_id;
    }

    if (row >= max_r) return;
    const uint8_t* row_ptr = W + (size_t)row * kquant_row_bytes(tt, cols);
    float acc = warp_reduce_sum(lane_dot_dispatch(tt, row_ptr, x, nullptr, cols, lane));
    if (lane == 0) y[row] = __float2half(acc);
}

// ============================================================================
// Fused Batched K-Expert MoE Kernels (Zero-Shmem L2 Q8_1 + Templated __dp4a)
// ============================================================================

template<int GT, int UT>
__global__ void moe_batched_gate_up_silu_q8_t_kernel(
    Ptr8 G, Ptr8 U,
    const Q8Shared* __restrict__ d_q8,
    __half* __restrict__ out_act,
    int inter_dim, int hidden_dim
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int e = blockIdx.y;
    if (row >= inter_dim) return;

    size_t g_rb = kquant_row_bytes(GT, hidden_dim);
    size_t u_rb = kquant_row_bytes(UT, hidden_dim);
    float g_acc = warp_reduce_sum(dp4a_dot_t<GT>(G.p[e] + (size_t)row * g_rb, d_q8[0], hidden_dim, lane));
    float u_acc = warp_reduce_sum(dp4a_dot_t<UT>(U.p[e] + (size_t)row * u_rb, d_q8[0], hidden_dim, lane));
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + __expf(-g_acc));
        out_act[(size_t)e * inter_dim + row] = __float2half(silu_g * u_acc);
    }
}

__global__ void moe_batched_gate_up_silu_q8_kernel(
    Ptr8 G, Ptr8 U,
    const Q8Shared* __restrict__ d_q8,
    __half* __restrict__ out_act,
    int inter_dim, int hidden_dim,
    int gate_type, int up_type
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int e = blockIdx.y;
    if (row >= inter_dim) return;

    size_t g_rb = kquant_row_bytes(gate_type, hidden_dim);
    size_t u_rb = kquant_row_bytes(up_type, hidden_dim);
    float g_acc = warp_reduce_sum(dp4a_dot_dispatch(gate_type, G.p[e] + (size_t)row * g_rb, d_q8[0], hidden_dim, lane));
    float u_acc = warp_reduce_sum(dp4a_dot_dispatch(up_type,   U.p[e] + (size_t)row * u_rb, d_q8[0], hidden_dim, lane));
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + __expf(-g_acc));
        out_act[(size_t)e * inter_dim + row] = __float2half(silu_g * u_acc);
    }
}

__global__ void moe_batched_gate_up_silu_kernel(
    Ptr8 G, Ptr8 U,
    const __half* __restrict__ x,
    __half* __restrict__ out_act,
    int inter_dim, int hidden_dim,
    int gate_type, int up_type
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int e = blockIdx.y;
    if (row >= inter_dim) return;

    size_t g_rb = kquant_row_bytes(gate_type, hidden_dim);
    size_t u_rb = kquant_row_bytes(up_type, hidden_dim);
    float g_acc = warp_reduce_sum(lane_dot_dispatch(gate_type, G.p[e] + (size_t)row * g_rb, x, nullptr, hidden_dim, lane));
    float u_acc = warp_reduce_sum(lane_dot_dispatch(up_type,   U.p[e] + (size_t)row * u_rb, x, nullptr, hidden_dim, lane));
    if (lane == 0) {
        float silu_g = g_acc / (1.0f + __expf(-g_acc));
        out_act[(size_t)e * inter_dim + row] = __float2half(silu_g * u_acc);
    }
}

template<int DT>
__global__ void moe_batched_down_accum_q8_t_kernel(
    Ptr8 D,
    const float* __restrict__ router_w_gpu,
    const Q8Shared* __restrict__ d_q8,
    __half* __restrict__ out_y,
    int hidden_dim, int inter_dim, int n_exp, uint32_t slot_map
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= hidden_dim) return;

    size_t d_rb = kquant_row_bytes(DT, inter_dim);
    float lane_total = 0.0f;
    for (int e = 0; e < n_exp; ++e) {
        float d_part = dp4a_dot_t<DT>(D.p[e] + (size_t)row * d_rb, d_q8[e], inter_dim, lane);
        int rw_idx = (slot_map >> (e * 4)) & 0xF;
        lane_total += router_w_gpu[rw_idx] * d_part;
    }
    float sum = warp_reduce_sum(lane_total);
    if (lane == 0) {
        out_y[row] = __float2half(sum);
    }
}

__global__ void moe_batched_down_accum_q8_kernel(
    Ptr8 D,
    const float* __restrict__ router_w_gpu,
    const Q8Shared* __restrict__ d_q8,
    __half* __restrict__ out_y,
    int hidden_dim, int inter_dim,
    int down_type, int n_exp, uint32_t slot_map
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= hidden_dim) return;

    size_t d_rb = kquant_row_bytes(down_type, inter_dim);
    float lane_total = 0.0f;
    for (int e = 0; e < n_exp; ++e) {
        float d_part = dp4a_dot_dispatch(down_type, D.p[e] + (size_t)row * d_rb, d_q8[e], inter_dim, lane);
        int rw_idx = (slot_map >> (e * 4)) & 0xF;
        lane_total += router_w_gpu[rw_idx] * d_part;
    }
    float sum = warp_reduce_sum(lane_total);
    if (lane == 0) {
        out_y[row] = __float2half(sum);
    }
}

__global__ void moe_batched_down_accum_kernel(
    Ptr8 D,
    const float* __restrict__ router_w_gpu,
    const __half* __restrict__ act,
    __half* __restrict__ out_y,
    int hidden_dim, int inter_dim,
    int down_type, int n_exp, uint32_t slot_map
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= hidden_dim) return;

    size_t d_rb = kquant_row_bytes(down_type, inter_dim);
    float lane_total = 0.0f;
    for (int e = 0; e < n_exp; ++e) {
        float d_part = lane_dot_dispatch(down_type, D.p[e] + (size_t)row * d_rb, act + (size_t)e * inter_dim, nullptr, inter_dim, lane);
        int rw_idx = (slot_map >> (e * 4)) & 0xF;
        lane_total += router_w_gpu[rw_idx] * d_part;
    }
    float sum = warp_reduce_sum(lane_total);
    if (lane == 0) {
        out_y[row] = __float2half(sum);
    }
}

// ============================================================================
// Fast Dequantization Kernels (Prefill M > 8)
// ============================================================================

__global__ void dequant_q2k_f16_kernel(const uint8_t* __restrict__ W, __half* __restrict__ out, int n_blocks) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, b = blockIdx.x * 4 + warp_id;
    if (b >= n_blocks) return;
    const uint8_t* blk = W + (size_t)b * 84;
    float d = load_f16_unaligned(blk + 80), dmin = load_f16_unaligned(blk + 82);
    int is_off = lane >> 4;
    __half* ob = out + (size_t)b * 256;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* sc = blk + h * 8;
        uint8_t qbyte = blk[16 + h * 32 + lane];
        __half* oh = ob + h * 128;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            uint8_t sb = sc[step * 2 + is_off];
            oh[step * 32 + lane] = __float2half(d * (float)(sb & 0x0F) * (float)((qbyte >> (step * 2)) & 3) - dmin * (float)(sb >> 4));
        }
    }
}

__global__ void dequant_q3k_f16_kernel(const uint8_t* __restrict__ W, __half* __restrict__ out, int n_blocks) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, b = blockIdx.x * 4 + warp_id;
    if (b >= n_blocks) return;
    const uint8_t* blk = W + (size_t)b * 110;
    const uint8_t* scales = blk + 96;
    float d = load_f16_unaligned(blk + 108);
    int is_off = lane >> 4;
    int sc[16];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t s0 = scales[j], s1 = scales[4 + j], s2 = scales[8 + j];
        sc[j]      = (int)((s0 & 0x0F) | (((s2 >> 0) & 3) << 4)) - 32;
        sc[4 + j]  = (int)((s1 & 0x0F) | (((s2 >> 2) & 3) << 4)) - 32;
        sc[8 + j]  = (int)((s0 >> 4)   | (((s2 >> 4) & 3) << 4)) - 32;
        sc[12 + j] = (int)((s1 >> 4)   | (((s2 >> 6) & 3) << 4)) - 32;
    }
    uint8_t hm = blk[lane];
    __half* ob = out + (size_t)b * 256;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint8_t qbyte = blk[32 + h * 32 + lane];
        __half* oh = ob + h * 128;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int bit_mask = 1 << (h * 4 + step);
            int w_int = ((qbyte >> (step * 2)) & 3) - ((hm & bit_mask) ? 0 : 4);
            oh[step * 32 + lane] = __float2half(d * (float)sc[h * 8 + step * 2 + is_off] * (float)w_int);
        }
    }
}

__global__ void dequant_q4k_f16_kernel(const uint8_t* __restrict__ W, __half* __restrict__ out, int n_blocks) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, b = blockIdx.x * 4 + warp_id;
    if (b >= n_blocks) return;
    const uint8_t* blk = W + (size_t)b * 144;
    float d = load_f16_unaligned(blk);
    float dmin = load_f16_unaligned(blk + 2);
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;
    __half* ob = out + (size_t)b * 256;
    #pragma unroll
    for (int il = 0; il < 4; ++il) {
        int sc0, m0, sc1, m1;
        get_scale_min_k4(2 * il, scales, sc0, m0);
        get_scale_min_k4(2 * il + 1, scales, sc1, m1);
        uint8_t qbyte = qs[il * 32 + lane];
        ob[il * 64 + lane]      = __float2half(d * (float)sc0 * (float)(qbyte & 0x0F) - dmin * (float)m0);
        ob[il * 64 + 32 + lane] = __float2half(d * (float)sc1 * (float)(qbyte >> 4)   - dmin * (float)m1);
    }
}

__global__ void dequant_q5k_f16_kernel(const uint8_t* __restrict__ W, __half* __restrict__ out, int n_blocks) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, b = blockIdx.x * 4 + warp_id;
    if (b >= n_blocks) return;
    const uint8_t* blk = W + (size_t)b * 176;
    float d = load_f16_unaligned(blk), dmin = load_f16_unaligned(blk + 2);
    const uint8_t* scales = blk + 4;
    uint8_t qh_byte = blk[16 + lane];
    const uint8_t* qs = blk + 48;
    __half* ob = out + (size_t)b * 256;
    #pragma unroll
    for (int il = 0; il < 4; ++il) {
        int sc0, m0, sc1, m1;
        get_scale_min_k4(2 * il, scales, sc0, m0);
        get_scale_min_k4(2 * il + 1, scales, sc1, m1);
        uint8_t qbyte = qs[il * 32 + lane];
        int q_lo = (qbyte & 0x0F) + ((qh_byte & (1 << (2 * il))) ? 16 : 0);
        int q_hi = (qbyte >> 4)   + ((qh_byte & (1 << (2 * il + 1))) ? 16 : 0);
        ob[il * 64 + lane]      = __float2half(d * (float)sc0 * (float)q_lo - dmin * (float)m0);
        ob[il * 64 + 32 + lane] = __float2half(d * (float)sc1 * (float)q_hi - dmin * (float)m1);
    }
}

__global__ void dequant_q6k_f16_kernel(const uint8_t* __restrict__ W, __half* __restrict__ out, int n_blocks) {
    int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31, b = blockIdx.x * 4 + warp_id;
    if (b >= n_blocks) return;
    const uint8_t* blk = W + (size_t)b * 210;
    float d = load_f16_unaligned(blk + 208);
    int is = lane >> 4;
    __half* ob = out + (size_t)b * 256;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint8_t* ql = blk + h * 64;
        const uint8_t* qh = blk + 128 + h * 32;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + h * 8);
        __half* oh = ob + h * 128;
        uint8_t ql0 = ql[lane], ql1 = ql[lane + 32], qh0 = qh[lane];
        int q1 = (int)((ql0 & 0x0F) | (((qh0 >> 0) & 3) << 4)) - 32;
        int q2 = (int)((ql1 & 0x0F) | (((qh0 >> 2) & 3) << 4)) - 32;
        int q3 = (int)((ql0 >> 4)   | (((qh0 >> 4) & 3) << 4)) - 32;
        int q4 = (int)((ql1 >> 4)   | (((qh0 >> 6) & 3) << 4)) - 32;
        oh[lane]      = __float2half(d * (float)sc[is + 0] * (float)q1);
        oh[lane + 32] = __float2half(d * (float)sc[is + 2] * (float)q2);
        oh[lane + 64] = __float2half(d * (float)sc[is + 4] * (float)q3);
        oh[lane + 96] = __float2half(d * (float)sc[is + 6] * (float)q4);
    }
}

// ============================================================================
// Fused RMSNorm & QK-Norm + NEOX RoPE Kernels
// ============================================================================

__global__ void rms_norm_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const __half* xr = x + (size_t)r * dim;
    __half* yr = out + (size_t)r * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += 128) {
        float v = __half2float(xr[i]);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);

    __shared__ float s_warps[4];
    __shared__ float s_inv;
    if (lane == 0) s_warps[warp_id] = ss;
    __syncthreads();

    if (tid == 0) {
        float tot = s_warps[0] + s_warps[1] + s_warps[2] + s_warps[3];
        s_inv = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();

    float inv = s_inv;
    for (int i = tid; i < dim; i += 128) {
        yr[i] = __float2half(__half2float(xr[i]) * inv * __half2float(w[i]));
    }
}

__global__ void qk_norm_rope_neox_f16_kernel(
    __half* __restrict__ q,
    __half* __restrict__ k,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const __half* __restrict__ cos_ptr,
    const __half* __restrict__ sin_ptr,
    int num_q_heads,
    float eps
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    int warp_id = d >> 5;
    int lane = d & 31;

    __half* ptr = (b < num_q_heads) ? (q + b * 128) : (k + (b - num_q_heads) * 128);
    const __half* nw = (b < num_q_heads) ? q_norm_w : k_norm_w;

    float val = __half2float(ptr[d]);
    float ss = warp_reduce_sum(val * val);

    __shared__ float s_warps[4];
    __shared__ float s_inv;
    __shared__ float s_norm[128];
    if (lane == 0) s_warps[warp_id] = ss;
    __syncthreads();

    if (d == 0) {
        float tot = s_warps[0] + s_warps[1] + s_warps[2] + s_warps[3];
        s_inv = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    s_norm[d] = val * s_inv * __half2float(nw[d]);
    __syncthreads();

    int half_d = d & 63;
    float c = __half2float(cos_ptr[half_d]);
    float s = __half2float(sin_ptr[half_d]);
    float res = (d < 64) ? (s_norm[d] * c - s_norm[d + 64] * s) : (s_norm[d] * c + s_norm[d - 64] * s);
    ptr[d] = __float2half(res);
}

static inline size_t gemv_shmem_bytes(int cols) {
    (void)cols;
    return 0;
}

template<int TTYPE>
static inline void dispatch_gemv_type(const void* W, const void* x, void* y, int rows, int cols, void* stream) {
    cudaStream_t s = (cudaStream_t)stream;
    Q8Shared* q8 = (cols <= 4096 && ((cols & 255) == 0)) ? get_q8_pool() : nullptr;
    if (q8 != nullptr) {
        launch_quant_q8_vecs((const __half*)x, cols, 1, q8, s);
        generic_gemv_q8_kernel<TTYPE><<<(rows + 3) / 4, 128, 0, s>>>((const uint8_t*)W, q8, (__half*)y, rows, cols);
    } else {
        generic_gemv_f16_kernel<TTYPE><<<(rows + 3) / 4, 128, 0, s>>>((const uint8_t*)W, (const __half*)x, (__half*)y, rows, cols);
    }
}

extern "C" {

__declspec(dllexport) void launch_q2k_gemv_f16(const void* W, const void* x, void* y, int rows, int cols, void* stream) {
    dispatch_gemv_type<GGML_Q2_K>(W, x, y, rows, cols, stream);
}
__declspec(dllexport) void launch_q3k_gemv_f16(const void* W, const void* x, void* y, int rows, int cols, void* stream) {
    dispatch_gemv_type<GGML_Q3_K>(W, x, y, rows, cols, stream);
}
__declspec(dllexport) void launch_q4k_gemv_f16(const void* W, const void* x, void* y, int rows, int cols, void* stream) {
    dispatch_gemv_type<GGML_Q4_K>(W, x, y, rows, cols, stream);
}
__declspec(dllexport) void launch_q5k_gemv_f16(const void* W, const void* x, void* y, int rows, int cols, void* stream) {
    dispatch_gemv_type<GGML_Q5_K>(W, x, y, rows, cols, stream);
}
__declspec(dllexport) void launch_q6k_gemv_f16(const void* W, const void* x, void* y, int rows, int cols, void* stream) {
    dispatch_gemv_type<GGML_Q6_K>(W, x, y, rows, cols, stream);
}

// Small-batch quantized GEMM (2 <= M <= 8, zero FP16 weight materialization!)
__declspec(dllexport) void launch_kquant_small_m_f16(
    const void* W, const void* X, void* Y, int M, int rows, int cols, int ttype, void* stream
) {
    int g = (rows + 3) / 4;
    cudaStream_t s = (cudaStream_t)stream;
    if (M <= 2) {
        small_m_gemm_f16_kernel<2><<<g, 128, 0, s>>>((const uint8_t*)W, (const __half*)X, (__half*)Y, M, rows, cols, ttype);
    } else if (M <= 4) {
        small_m_gemm_f16_kernel<4><<<g, 128, 0, s>>>((const uint8_t*)W, (const __half*)X, (__half*)Y, M, rows, cols, ttype);
    } else {
        small_m_gemm_f16_kernel<8><<<g, 128, 0, s>>>((const uint8_t*)W, (const __half*)X, (__half*)Y, M, rows, cols, ttype);
    }
}

// Fused Batched K-Expert MoE Dispatch (1 <= n_exp <= 8, reads router_w directly via slot_map on GPU!)
__declspec(dllexport) void launch_moe_k_experts_mapped_f16(
    const uint64_t* g_ptrs, const uint64_t* u_ptrs, const uint64_t* d_ptrs, const void* router_w_gpu,
    const void* x, void* scratch_act, void* out_y,
    int hidden_dim, int inter_dim,
    int gate_type, int up_type, int down_type,
    int n_exp,
    uint32_t slot_map,
    void* stream
) {
    if (n_exp <= 0 || n_exp > 8) return;
    Ptr8 G, U, D;
    for (int i = 0; i < n_exp; ++i) {
        G.p[i] = (const uint8_t*)(uintptr_t)g_ptrs[i];
        U.p[i] = (const uint8_t*)(uintptr_t)u_ptrs[i];
        D.p[i] = (const uint8_t*)(uintptr_t)d_ptrs[i];
    }
    cudaStream_t s = (cudaStream_t)stream;
    dim3 grid1((inter_dim + 3) / 4, n_exp);
    int grid2 = (hidden_dim + 3) / 4;

    Q8Shared* q8_g = (hidden_dim <= 4096 && ((hidden_dim & 255) == 0)) ? get_q8_pool() : nullptr;
    if (q8_g != nullptr) {
        launch_quant_q8_vecs((const __half*)x, hidden_dim, 1, q8_g, s);
        if (gate_type == GGML_Q3_K && up_type == GGML_Q3_K) {
            moe_batched_gate_up_silu_q8_t_kernel<GGML_Q3_K, GGML_Q3_K><<<grid1, 128, 0, s>>>(G, U, q8_g, (__half*)scratch_act, inter_dim, hidden_dim);
        } else if (gate_type == GGML_Q2_K && up_type == GGML_Q2_K) {
            moe_batched_gate_up_silu_q8_t_kernel<GGML_Q2_K, GGML_Q2_K><<<grid1, 128, 0, s>>>(G, U, q8_g, (__half*)scratch_act, inter_dim, hidden_dim);
        } else if (gate_type == GGML_Q4_K && up_type == GGML_Q4_K) {
            moe_batched_gate_up_silu_q8_t_kernel<GGML_Q4_K, GGML_Q4_K><<<grid1, 128, 0, s>>>(G, U, q8_g, (__half*)scratch_act, inter_dim, hidden_dim);
        } else {
            moe_batched_gate_up_silu_q8_kernel<<<grid1, 128, 0, s>>>(G, U, q8_g, (__half*)scratch_act, inter_dim, hidden_dim, gate_type, up_type);
        }
    } else {
        moe_batched_gate_up_silu_kernel<<<grid1, 128, 0, s>>>(
            G, U, (const __half*)x, (__half*)scratch_act, inter_dim, hidden_dim, gate_type, up_type
        );
    }

    Q8Shared* q8_d = (inter_dim <= 4096 && ((inter_dim & 255) == 0)) ? get_q8_pool() : nullptr;
    if (q8_d != nullptr) {
        launch_quant_q8_vecs((const __half*)scratch_act, inter_dim, n_exp, q8_d, s);
        switch (down_type) {
            case GGML_Q2_K: moe_batched_down_accum_q8_t_kernel<GGML_Q2_K><<<grid2, 128, 0, s>>>(D, (const float*)router_w_gpu, q8_d, (__half*)out_y, hidden_dim, inter_dim, n_exp, slot_map); break;
            case GGML_Q3_K: moe_batched_down_accum_q8_t_kernel<GGML_Q3_K><<<grid2, 128, 0, s>>>(D, (const float*)router_w_gpu, q8_d, (__half*)out_y, hidden_dim, inter_dim, n_exp, slot_map); break;
            case GGML_Q4_K: moe_batched_down_accum_q8_t_kernel<GGML_Q4_K><<<grid2, 128, 0, s>>>(D, (const float*)router_w_gpu, q8_d, (__half*)out_y, hidden_dim, inter_dim, n_exp, slot_map); break;
            case GGML_Q5_K: moe_batched_down_accum_q8_t_kernel<GGML_Q5_K><<<grid2, 128, 0, s>>>(D, (const float*)router_w_gpu, q8_d, (__half*)out_y, hidden_dim, inter_dim, n_exp, slot_map); break;
            case GGML_Q6_K: moe_batched_down_accum_q8_t_kernel<GGML_Q6_K><<<grid2, 128, 0, s>>>(D, (const float*)router_w_gpu, q8_d, (__half*)out_y, hidden_dim, inter_dim, n_exp, slot_map); break;
            default: moe_batched_down_accum_q8_kernel<<<grid2, 128, 0, s>>>(D, (const float*)router_w_gpu, q8_d, (__half*)out_y, hidden_dim, inter_dim, down_type, n_exp, slot_map); break;
        }
    } else {
        moe_batched_down_accum_kernel<<<grid2, 128, 0, s>>>(
            D, (const float*)router_w_gpu, (const __half*)scratch_act, (__half*)out_y, hidden_dim, inter_dim, down_type, n_exp, slot_map
        );
    }
}

__declspec(dllexport) void launch_moe_k_experts_f16(
    const uint64_t* g_ptrs, const uint64_t* u_ptrs, const uint64_t* d_ptrs, const void* router_w_gpu,
    const void* x, void* scratch_act, void* out_y,
    int hidden_dim, int inter_dim,
    int gate_type, int up_type, int down_type,
    int n_exp,
    void* stream
) {
    launch_moe_k_experts_mapped_f16(
        g_ptrs, u_ptrs, d_ptrs, router_w_gpu, x, scratch_act, out_y,
        hidden_dim, inter_dim, gate_type, up_type, down_type, n_exp, 0x76543210u, stream
    );
}

// Single-Launch Fused QKV GEMV (0 shmem L2 Q8_1 + __dp4a!)
__declspec(dllexport) void launch_qkv_gemv_f16(
    const void* Wq, int tq, int rq, void* yq,
    const void* Wk, int tk, int rk, void* yk,
    const void* Wv, int tv, int rv, void* yv,
    const void* x, int cols, void* stream
) {
    int gq = (rq + 3) / 4;
    int gk = (rk + 3) / 4;
    int gv = (rv + 3) / 4;
    int total_g = gq + gk + gv;
    cudaStream_t s = (cudaStream_t)stream;

    Q8Shared* q8 = (cols <= 4096 && ((cols & 255) == 0)) ? get_q8_pool() : nullptr;
    if (q8 != nullptr) {
        launch_quant_q8_vecs((const __half*)x, cols, 1, q8, s);
        if (tq == GGML_Q3_K && tk == GGML_Q3_K && tv == GGML_Q3_K) {
            qkv_fused_gemv_q8_same_kernel<GGML_Q3_K><<<total_g, 128, 0, s>>>(
                (const uint8_t*)Wq, rq, gq, (__half*)yq,
                (const uint8_t*)Wk, rk, gk, (__half*)yk,
                (const uint8_t*)Wv, rv,     (__half*)yv,
                q8, cols
            );
        } else {
            qkv_fused_gemv_q8_kernel<<<total_g, 128, 0, s>>>(
                (const uint8_t*)Wq, tq, rq, gq, (__half*)yq,
                (const uint8_t*)Wk, tk, rk, gk, (__half*)yk,
                (const uint8_t*)Wv, tv, rv,     (__half*)yv,
                q8, cols
            );
        }
    } else {
        qkv_fused_gemv_f16_kernel<<<total_g, 128, 0, s>>>(
            (const uint8_t*)Wq, tq, rq, gq, (__half*)yq,
            (const uint8_t*)Wk, tk, rk, gk, (__half*)yk,
            (const uint8_t*)Wv, tv, rv,     (__half*)yv,
            (const __half*)x, cols
        );
    }
}

__declspec(dllexport) void launch_rms_norm_f16(const void* x, const void* w, void* out, int rows, int dim, float eps, void* stream) {
    rms_norm_f16_kernel<<<rows, 128, 0, (cudaStream_t)stream>>>((const __half*)x, (const __half*)w, (__half*)out, rows, dim, eps);
}

__declspec(dllexport) void launch_qk_norm_rope_neox_f16(
    void* q, void* k, const void* q_nw, const void* k_nw,
    const void* cos_p, const void* sin_p, int num_q_heads, int num_kv_heads, float eps, void* stream
) {
    qk_norm_rope_neox_f16_kernel<<<num_q_heads + num_kv_heads, 128, 0, (cudaStream_t)stream>>>(
        (__half*)q, (__half*)k, (const __half*)q_nw, (const __half*)k_nw, (const __half*)cos_p, (const __half*)sin_p, num_q_heads, eps
    );
}

__global__ void kv_append_gqa_decode_f16_kernel(
    const __half* __restrict__ q,      // [num_q_heads * 128]
    const __half* __restrict__ k_new,  // [num_kv_heads * 128]
    const __half* __restrict__ v_new,  // [num_kv_heads * 128]
    __half* __restrict__ K_buf,        // [num_kv_heads, cap, 128]
    __half* __restrict__ V_buf,        // [num_kv_heads, cap, 128]
    __half* __restrict__ out,          // [num_q_heads * 128]
    int num_q_heads,
    int num_kv_heads,
    int cap,
    int cur_len,
    float inv_sqrt_d
) {
    // 1 warp per Q head (0 __syncthreads() in loop). Each lane handles 4 contiguous dims (uint2 = 4 halfs).
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int h = blockIdx.x * (blockDim.x >> 5) + warp_id;
    if (h >= num_q_heads) return;

    int n_kv_rep = num_q_heads / num_kv_heads;
    int kv_h = h / n_kv_rep;
    int base_d = lane * 4;

    uint2 kn_u2 = __ldg(reinterpret_cast<const uint2*>(k_new + kv_h * 128 + base_d));
    uint2 vn_u2 = __ldg(reinterpret_cast<const uint2*>(v_new + kv_h * 128 + base_d));
    if (h == kv_h * n_kv_rep) {
        size_t dst_off = (size_t)kv_h * cap * 128 + (size_t)cur_len * 128 + base_d;
        *reinterpret_cast<uint2*>(K_buf + dst_off) = kn_u2;
        *reinterpret_cast<uint2*>(V_buf + dst_off) = vn_u2;
    }

    float2 kn0 = __half22float2(*reinterpret_cast<const __half2*>(&kn_u2.x));
    float2 kn1 = __half22float2(*reinterpret_cast<const __half2*>(&kn_u2.y));
    float2 vn0 = __half22float2(*reinterpret_cast<const __half2*>(&vn_u2.x));
    float2 vn1 = __half22float2(*reinterpret_cast<const __half2*>(&vn_u2.y));

    uint2 q_u2 = __ldg(reinterpret_cast<const uint2*>(q + h * 128 + base_d));
    float2 q0f = __half22float2(*reinterpret_cast<const __half2*>(&q_u2.x));
    float2 q1f = __half22float2(*reinterpret_cast<const __half2*>(&q_u2.y));
    float q0 = q0f.x * inv_sqrt_d;
    float q1 = q0f.y * inv_sqrt_d;
    float q2 = q1f.x * inv_sqrt_d;
    float q3 = q1f.y * inv_sqrt_d;

    const __half* K_head = K_buf + (size_t)kv_h * cap * 128 + base_d;
    const __half* V_head = V_buf + (size_t)kv_h * cap * 128 + base_d;

    float m_i = -1e20f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = 0; t < cur_len; ++t) {
        size_t off = (size_t)t * 128;
        uint2 kv = __ldg(reinterpret_cast<const uint2*>(K_head + off));
        uint2 vv = __ldg(reinterpret_cast<const uint2*>(V_head + off));
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));

        float p = fmaf(q0, k0.x, fmaf(q1, k0.y, fmaf(q2, k1.x, q3 * k1.y)));
        float score = __shfl_sync(0xFFFFFFFF, warp_reduce_sum(p), 0);

        float new_m = fmaxf(m_i, score);
        float alpha = __expf(m_i - new_m);
        float pw = __expf(score - new_m);
        l_i = fmaf(l_i, alpha, pw);
        o0 = fmaf(o0, alpha, pw * v0.x);
        o1 = fmaf(o1, alpha, pw * v0.y);
        o2 = fmaf(o2, alpha, pw * v1.x);
        o3 = fmaf(o3, alpha, pw * v1.y);
        m_i = new_m;
    }

    // Current token (t == cur_len) directly from registers, avoiding branch inside loop
    {
        float p = fmaf(q0, kn0.x, fmaf(q1, kn0.y, fmaf(q2, kn1.x, q3 * kn1.y)));
        float score = __shfl_sync(0xFFFFFFFF, warp_reduce_sum(p), 0);

        float new_m = fmaxf(m_i, score);
        float alpha = __expf(m_i - new_m);
        float pw = __expf(score - new_m);
        l_i = fmaf(l_i, alpha, pw);
        o0 = fmaf(o0, alpha, pw * vn0.x);
        o1 = fmaf(o1, alpha, pw * vn0.y);
        o2 = fmaf(o2, alpha, pw * vn1.x);
        o3 = fmaf(o3, alpha, pw * vn1.y);
    }

    float inv_l = 1.0f / l_i;
    uint2 out_u2;
    *reinterpret_cast<__half2*>(&out_u2.x) = __floats2half2_rn(o0 * inv_l, o1 * inv_l);
    *reinterpret_cast<__half2*>(&out_u2.y) = __floats2half2_rn(o2 * inv_l, o3 * inv_l);
    *reinterpret_cast<uint2*>(out + h * 128 + base_d) = out_u2;
}

__global__ void router_logits_f16_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ W_router,
    float* __restrict__ out_logits,
    int num_experts,
    int hidden_dim
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int e = blockIdx.x * 4 + warp_id;
    if (e >= num_experts) return;

    const __half* row = W_router + (size_t)e * hidden_dim;
    float acc = 0.0f;
    if (((hidden_dim & 1) == 0) && ((((uintptr_t)x | (uintptr_t)row) & 3) == 0)) {
        int n2 = hidden_dim >> 1;
        const __half2* x2 = reinterpret_cast<const __half2*>(x);
        const __half2* r2 = reinterpret_cast<const __half2*>(row);
        for (int i = lane; i < n2; i += 32) {
            float2 xf = __half22float2(__ldg(&x2[i]));
            float2 wf = __half22float2(__ldg(&r2[i]));
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    } else {
        for (int i = lane; i < hidden_dim; i += 32) {
            acc = fmaf(__half2float(__ldg(&row[i])), __half2float(__ldg(&x[i])), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out_logits[e] = acc;
}

__global__ void softmax_topk_norm_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_w,
    int num_experts,
    int top_k
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float v = -1e30f;
    if (tid < num_experts) {
        float raw = logits[tid];
        v = isfinite(raw) ? raw : -1e30f;
    }

    // 1. Softmax max
    float max_v = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_v = fmaxf(max_v, __shfl_xor_sync(0xFFFFFFFF, max_v, off));
    }
    __shared__ float s_warps[4];
    __shared__ int s_widx[4];
    __shared__ float s_topk_w[8];
    __shared__ int s_topk_idx[8];
    __shared__ int s_chosen;

    if (lane == 0) s_warps[warp_id] = max_v;
    __syncthreads();
    max_v = fmaxf(fmaxf(s_warps[0], s_warps[1]), fmaxf(s_warps[2], s_warps[3]));
    __syncthreads();

    // 2. Exponentials and sum
    float p = (tid < num_experts) ? __expf(v - max_v) : 0.0f;
    float sum_p = p;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_p += __shfl_xor_sync(0xFFFFFFFF, sum_p, off);
    }
    if (lane == 0) s_warps[warp_id] = sum_p;
    __syncthreads();
    sum_p = s_warps[0] + s_warps[1] + s_warps[2] + s_warps[3];
    __syncthreads();

    float cur_p = -1.0f;
    if (tid < num_experts) {
        cur_p = (sum_p > 0.0f && isfinite(sum_p)) ? (p / sum_p) : 0.0f;
    }

    // 3. Iterative top-k selection
    for (int k = 0; k < top_k; ++k) {
        float bv = cur_p;
        int bi = (tid < num_experts) ? tid : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFF, bv, off);
            int oi = __shfl_xor_sync(0xFFFFFFFF, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_warps[warp_id] = bv;
            s_widx[warp_id] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = s_warps[0];
            int fi = s_widx[0];
            for (int w = 1; w < 4; ++w) {
                float ov = s_warps[w];
                int oi = s_widx[w];
                if (ov > fv || (ov == fv && oi >= 0 && (fi < 0 || oi < fi))) {
                    fv = ov;
                    fi = oi;
                }
            }
            s_topk_w[k] = fv;
            s_topk_idx[k] = fi;
            s_chosen = fi;
        }
        __syncthreads();
        if (tid == s_chosen) {
            cur_p = -1.0f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) wsum += s_topk_w[k];
        float inv_ws = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = s_topk_idx[k];
            out_w[k] = s_topk_w[k] * inv_ws;
        }
    }
}

__global__ void add_rms_norm_f16_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    const __half* __restrict__ w,
    __half* __restrict__ out_sum,
    __half* __restrict__ out_norm,
    int dim,
    float eps
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float reg_v[16];
    bool use_regs = (dim <= 2048);
    float ss = 0.0f;
    if (use_regs) {
        int k = 0;
        for (int i = tid; i < dim; i += 128) {
            float v = __half2float(a[i]) + __half2float(b[i]);
            reg_v[k++] = v;
            out_sum[i] = __float2half(v);
            ss = fmaf(v, v, ss);
        }
    } else {
        for (int i = tid; i < dim; i += 128) {
            float v = __half2float(a[i]) + __half2float(b[i]);
            out_sum[i] = __float2half(v);
            ss = fmaf(v, v, ss);
        }
    }
    ss = warp_reduce_sum(ss);

    __shared__ float s_warps[4];
    __shared__ float s_inv;
    if (lane == 0) s_warps[warp_id] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = s_warps[0] + s_warps[1] + s_warps[2] + s_warps[3];
        s_inv = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();

    float inv = s_inv;
    if (use_regs) {
        int k = 0;
        for (int i = tid; i < dim; i += 128) {
            out_norm[i] = __float2half(reg_v[k++] * inv * __half2float(w[i]));
        }
    } else {
        for (int i = tid; i < dim; i += 128) {
            out_norm[i] = __float2half(__half2float(out_sum[i]) * inv * __half2float(w[i]));
        }
    }
}

struct LayerAttnRouterArgs {
    const void* hidden;
    const void* attn_norm_w;
    const void* Wq;
    const void* Wk;
    const void* Wv;
    const void* q_norm_w;
    const void* k_norm_w;
    const void* cos_ptr;
    const void* sin_ptr;
    void* K_buf;
    void* V_buf;
    const void* Wo;
    const void* ffn_norm_w;
    const void* W_router;
    void* norm_buf;
    void* yq;
    void* yk;
    void* yv;
    void* attn_out;
    void* o_out;
    void* res_buf;
    void* router_logits;
    void* out_idx_gpu;
    void* out_w_gpu;
    void* out_idx_host;
    void* out_w_host;
    void* x_host;
    void* stream;
    int hidden_dim;
    int q_dim;
    int kv_dim;
    int num_q_heads;
    int num_kv_heads;
    int cap;
    int cur_len;
    int num_experts;
    int top_k;
    int tq;
    int tk;
    int tv;
    int to;
    float eps;
    float inv_sqrt_d;
};

__declspec(dllexport) void launch_kv_append_gqa_decode_f16(
    const void* q, const void* k_new, const void* v_new,
    void* K_buf, void* V_buf, void* out,
    int num_q_heads, int num_kv_heads, int cap, int cur_len, float inv_sqrt_d, void* stream
) {
    int warps_per_blk = (num_q_heads <= 48) ? 1 : 4;
    int blocks = (num_q_heads + warps_per_blk - 1) / warps_per_blk;
    kv_append_gqa_decode_f16_kernel<<<blocks, warps_per_blk * 32, 0, (cudaStream_t)stream>>>(
        (const __half*)q, (const __half*)k_new, (const __half*)v_new,
        (__half*)K_buf, (__half*)V_buf, (__half*)out,
        num_q_heads, num_kv_heads, cap, cur_len, inv_sqrt_d
    );
}

__declspec(dllexport) void launch_router_topk_f16(
    const void* x, const void* W_router, void* logits_buf,
    void* out_idx_gpu, void* out_w_gpu,
    void* out_idx_host, void* out_w_host,
    int num_experts, int hidden_dim, int top_k, int sync, void* stream
) {
    cudaStream_t s = (cudaStream_t)stream;
    router_logits_f16_kernel<<<(num_experts + 3) / 4, 128, 0, s>>>(
        (const __half*)x, (const __half*)W_router, (float*)logits_buf, num_experts, hidden_dim
    );
    softmax_topk_norm_kernel<<<1, 128, 0, s>>>(
        (const float*)logits_buf, (int32_t*)out_idx_gpu, (float*)out_w_gpu, num_experts, top_k
    );
    if (out_idx_host != nullptr && out_w_host != nullptr) {
        cudaMemcpyAsync(out_idx_host, out_idx_gpu, (size_t)top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(out_w_host, out_w_gpu, (size_t)top_k * sizeof(float), cudaMemcpyDeviceToHost, s);
        if (sync) {
            cudaStreamSynchronize(s);
        }
    }
}

__declspec(dllexport) int get_quant_kernels_abi_version() {
    return 501;
}

__declspec(dllexport) int get_layer_attn_args_size() {
    return (int)sizeof(LayerAttnRouterArgs);
}

__declspec(dllexport) int check_cuda_last_error() {
    return (int)cudaGetLastError();
}

__declspec(dllexport) int launch_layer_attn_and_router_f16(const LayerAttnRouterArgs* a) {
    if (a == nullptr || !is_supported_kquant(a->tq) || !is_supported_kquant(a->tk) ||
        !is_supported_kquant(a->tv) || !is_supported_kquant(a->to)) {
        return -1;
    }
    cudaStream_t s = (cudaStream_t)a->stream;
    int hdim = a->hidden_dim;
    int qdim = a->q_dim;
    int kvdim = a->kv_dim;

    // 1. Attn RMSNorm
    rms_norm_f16_kernel<<<1, 128, 0, s>>>(
        (const __half*)a->hidden, (const __half*)a->attn_norm_w, (__half*)a->norm_buf, 1, hdim, a->eps
    );

    // 2. Fused QKV GEMV
    launch_qkv_gemv_f16(
        a->Wq, a->tq, qdim, a->yq,
        a->Wk, a->tk, kvdim, a->yk,
        a->Wv, a->tv, kvdim, a->yv,
        a->norm_buf, hdim, a->stream
    );

    // 3. Per-head QK-Norm + NEOX RoPE
    qk_norm_rope_neox_f16_kernel<<<a->num_q_heads + a->num_kv_heads, 128, 0, s>>>(
        (__half*)a->yq, (__half*)a->yk,
        (const __half*)a->q_norm_w, (const __half*)a->k_norm_w,
        (const __half*)a->cos_ptr, (const __half*)a->sin_ptr,
        a->num_q_heads, a->eps
    );

    // 4. KV Append + Online-Softmax GQA Decode Attention (1 warp/head, 0 __syncthreads)
    {
        int warps_per_blk = (a->num_q_heads <= 48) ? 1 : 4;
        int blocks = (a->num_q_heads + warps_per_blk - 1) / warps_per_blk;
        kv_append_gqa_decode_f16_kernel<<<blocks, warps_per_blk * 32, 0, s>>>(
            (const __half*)a->yq, (const __half*)a->yk, (const __half*)a->yv,
            (__half*)a->K_buf, (__half*)a->V_buf, (__half*)a->attn_out,
            a->num_q_heads, a->num_kv_heads, a->cap, a->cur_len, a->inv_sqrt_d
        );
    }

    // 5. O Projection
    switch (a->to) {
        case GGML_Q2_K: launch_q2k_gemv_f16(a->Wo, a->attn_out, a->o_out, hdim, qdim, a->stream); break;
        case GGML_Q3_K: launch_q3k_gemv_f16(a->Wo, a->attn_out, a->o_out, hdim, qdim, a->stream); break;
        case GGML_Q4_K: launch_q4k_gemv_f16(a->Wo, a->attn_out, a->o_out, hdim, qdim, a->stream); break;
        case GGML_Q5_K: launch_q5k_gemv_f16(a->Wo, a->attn_out, a->o_out, hdim, qdim, a->stream); break;
        case GGML_Q6_K: launch_q6k_gemv_f16(a->Wo, a->attn_out, a->o_out, hdim, qdim, a->stream); break;
        default: return -1;
    }

    // 6. Fused Residual Add + FFN RMSNorm
    add_rms_norm_f16_kernel<<<1, 128, 0, s>>>(
        (const __half*)a->hidden, (const __half*)a->o_out, (const __half*)a->ffn_norm_w,
        (__half*)a->res_buf, (__half*)a->norm_buf, hdim, a->eps
    );

    // 7. True CE/SM overlap: kick off 4 KB x_host D2H on a side stream right after norm_buf
    // is produced so it does NOT serialize ahead of router_logits_f16_kernel on stream s.
    static cudaStream_t d2h_stream = nullptr;
    static cudaEvent_t norm_done_event = nullptr;
    bool d2h_on_side = false;
    if (a->x_host != nullptr) {
        if (d2h_stream == nullptr) {
            cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking);
        }
        if (norm_done_event == nullptr) {
            cudaEventCreateWithFlags(&norm_done_event, cudaEventDisableTiming);
        }
        if (d2h_stream != nullptr && norm_done_event != nullptr) {
            cudaEventRecord(norm_done_event, s);
            cudaStreamWaitEvent(d2h_stream, norm_done_event, 0);
            cudaMemcpyAsync(a->x_host, a->norm_buf, (size_t)hdim * sizeof(__half), cudaMemcpyDeviceToHost, d2h_stream);
            d2h_on_side = true;
        }
    }
    router_logits_f16_kernel<<<(a->num_experts + 3) / 4, 128, 0, s>>>(
        (const __half*)a->norm_buf, (const __half*)a->W_router, (float*)a->router_logits, a->num_experts, hdim
    );
    softmax_topk_norm_kernel<<<1, 128, 0, s>>>(
        (const float*)a->router_logits, (int32_t*)a->out_idx_gpu, (float*)a->out_w_gpu, a->num_experts, a->top_k
    );
    if (a->x_host != nullptr && !d2h_on_side) {
        cudaMemcpyAsync(a->x_host, a->norm_buf, (size_t)hdim * sizeof(__half), cudaMemcpyDeviceToHost, s);
    }
    cudaMemcpyAsync(a->out_idx_host, a->out_idx_gpu, (size_t)a->top_k * sizeof(int32_t), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(a->out_w_host, a->out_w_gpu, (size_t)a->top_k * sizeof(float), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    if (d2h_on_side) {
        cudaStreamSynchronize(d2h_stream);
    }
    return 0;
}

__declspec(dllexport) void launch_dequant_q2k_f16(const void* W, void* out, int n_blocks, void* stream) {
    dequant_q2k_f16_kernel<<<(n_blocks + 3) / 4, 128, 0, (cudaStream_t)stream>>>((const uint8_t*)W, (__half*)out, n_blocks);
}
__declspec(dllexport) void launch_dequant_q3k_f16(const void* W, void* out, int n_blocks, void* stream) {
    dequant_q3k_f16_kernel<<<(n_blocks + 3) / 4, 128, 0, (cudaStream_t)stream>>>((const uint8_t*)W, (__half*)out, n_blocks);
}
__declspec(dllexport) void launch_dequant_q4k_f16(const void* W, void* out, int n_blocks, void* stream) {
    dequant_q4k_f16_kernel<<<(n_blocks + 3) / 4, 128, 0, (cudaStream_t)stream>>>((const uint8_t*)W, (__half*)out, n_blocks);
}
__declspec(dllexport) void launch_dequant_q5k_f16(const void* W, void* out, int n_blocks, void* stream) {
    dequant_q5k_f16_kernel<<<(n_blocks + 3) / 4, 128, 0, (cudaStream_t)stream>>>((const uint8_t*)W, (__half*)out, n_blocks);
}
__declspec(dllexport) void launch_dequant_q6k_f16(const void* W, void* out, int n_blocks, void* stream) {
    dequant_q6k_f16_kernel<<<(n_blocks + 3) / 4, 128, 0, (cudaStream_t)stream>>>((const uint8_t*)W, (__half*)out, n_blocks);
}

}
