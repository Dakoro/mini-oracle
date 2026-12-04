#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

// Quantization formats. Q4_0 and Q8_0 are implemented with block_size = 32
// (exact 18 B / 34 B per 32 weights, planarized into 16B-aligned qs + contiguous fp16 scales
// so every GPU load is a legal, coalesced 128-bit int4/uint4 transaction).
// Enum is extensible to Q4_K / FP8 / NVFP4 on Blackwell (sm_120 / sm_121).
enum class QuantType {
    Q4_0 = 0,
    Q8_0 = 1,
    // Reserved for future sm_120 / sm_121 extensions:
    // Q4_K, FP8, NVFP4
};

constexpr int QK_BLK = 32;

inline size_t quant_bytes_per_block(QuantType q) {
    return (q == QuantType::Q4_0) ? 18 : 34;  // 16B qs + 2B scale | 32B qs + 2B scale
}

inline size_t quant_qs_bytes(QuantType q, size_t n_blocks) {
    return n_blocks * ((q == QuantType::Q4_0) ? 16ULL : 32ULL);
}

struct QuantMatrix {
    void*   qs     = nullptr;  // Q4_0: uint4[N * nb] | Q8_0: uint4[N * 2 * nb]
    __half* scales = nullptr;  // __half[N * nb]
    int rows = 0;              // N (out_features)
    int cols = 0;              // K (in_features, multiple of 32)
    QuantType qtype = QuantType::Q4_0;
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// ============================================================================
// 1. Streaming read-only memory ceiling micro-benchmark (--sol-memcpy)
// ============================================================================
__global__ void oracle_sol_memcpy_read(
    const uint4* __restrict__ data, size_t n_vec4, float* __restrict__ sink) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n_vec4; i += stride) {
        uint4 v = __ldg(&data[i]);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    // Prevent dead-code elimination with a single write per block
    if (threadIdx.x == 0 && acc == 0xDEADBEEFu) {
        sink[blockIdx.x] = static_cast<float>(acc);
    }
}

// ============================================================================
// 2. Fused RMSNorm: out[m, i] = x[m, i] * rsqrt(mean(x^2) + eps) * gamma[i]
// ============================================================================
__global__ void oracle_rmsnorm(
    const __half* __restrict__ x,
    const float*  __restrict__ gamma,
    __half*       __restrict__ out,
    int d_model,
    float eps) {
    const int m = blockIdx.x;
    const __half* xm = x + (size_t)m * d_model;
    __half* om = out + (size_t)m * d_model;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        float v = __half2float(xm[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(d_model) + eps);
    }
    __syncthreads();

    const float inv_rms = smem[0];
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        float v = __half2float(xm[i]) * inv_rms * gamma[i];
        om[i] = __float2half(v);
    }
}

// ============================================================================
// 3. GEMV (regime n1): 128-bit vectorized warp-reduced Q4_0 & Q8_0
//    1 warp per output row, 4 warps (128 threads) per block.
//    Coalesced 512B/warp uint4 reads on qs, optional fused residual add.
// ============================================================================
template <bool InjectBug>
__device__ __forceinline__ float dot_q4_word_fp16(
    uint32_t word, const __half2* __restrict__ x_lo, const __half2* __restrict__ x_hi) {
    constexpr int kBias = InjectBug ? 7 : 8;
    float2 xl0 = __half22float2(__ldg(&x_lo[0]));
    float2 xl1 = __half22float2(__ldg(&x_lo[1]));
    float2 xh0 = __half22float2(__ldg(&x_hi[0]));
    float2 xh1 = __half22float2(__ldg(&x_hi[1]));

    float acc = 0.0f;
    acc = fmaf(static_cast<float>(static_cast<int>((word >>  0) & 0xFu) - kBias), xl0.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int>((word >>  4) & 0xFu) - kBias), xh0.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int>((word >>  8) & 0xFu) - kBias), xl0.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int>((word >> 12) & 0xFu) - kBias), xh0.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int>((word >> 16) & 0xFu) - kBias), xl1.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int>((word >> 20) & 0xFu) - kBias), xh1.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int>((word >> 24) & 0xFu) - kBias), xl1.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int>((word >> 28) & 0xFu) - kBias), xh1.y, acc);
    return acc;
}

template <bool InjectBug = false>
__global__ void oracle_gemv_q4(
    const uint4*  __restrict__ qs,
    const __half* __restrict__ scales,
    const __half* __restrict__ x,
    const __half* __restrict__ residual,
    __half*       __restrict__ y,
    int N,
    int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;

    const int nb = K >> 5;
    const uint4*  row_qs = qs     + (size_t)row * nb;
    const __half* row_sc = scales + (size_t)row * nb;
    const __half2* x2    = reinterpret_cast<const __half2*>(x);

    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        uint4 w = __ldg(&row_qs[b]);
        float s = __half2float(__ldg(&row_sc[b]));
        const __half2* xb_lo = x2 + (b << 4);
        const __half2* xb_hi = xb_lo + 8;

        float blk = dot_q4_word_fp16<InjectBug>(w.x, xb_lo + 0, xb_hi + 0)
                  + dot_q4_word_fp16<InjectBug>(w.y, xb_lo + 2, xb_hi + 2)
                  + dot_q4_word_fp16<InjectBug>(w.z, xb_lo + 4, xb_hi + 4)
                  + dot_q4_word_fp16<InjectBug>(w.w, xb_lo + 6, xb_hi + 6);
        acc = fmaf(blk, s, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (residual != nullptr) acc += __half2float(residual[row]);
        y[row] = __float2half(acc);
    }
}

template <bool InjectBug>
__device__ __forceinline__ float dot_q8_word_fp16(
    uint32_t word, const __half2* __restrict__ x2) {
    float2 x0 = __half22float2(__ldg(&x2[0]));
    float2 x1 = __half22float2(__ldg(&x2[1]));
    int b0 = static_cast<int>(static_cast<int8_t>((word >>  0) & 0xFFu));
    int b1 = static_cast<int>(static_cast<int8_t>((word >>  8) & 0xFFu));
    int b2 = static_cast<int>(static_cast<int8_t>((word >> 16) & 0xFFu));
    int b3 = static_cast<int>(static_cast<int8_t>((word >> 24) & 0xFFu));
    if constexpr (InjectBug) { b0 = -b0; b2 += 12; }
    float acc = 0.0f;
    acc = fmaf(static_cast<float>(b0), x0.x, acc);
    acc = fmaf(static_cast<float>(b1), x0.y, acc);
    acc = fmaf(static_cast<float>(b2), x1.x, acc);
    acc = fmaf(static_cast<float>(b3), x1.y, acc);
    return acc;
}

template <bool InjectBug = false>
__global__ void oracle_gemv_q8(
    const uint4*  __restrict__ qs,
    const __half* __restrict__ scales,
    const __half* __restrict__ x,
    const __half* __restrict__ residual,
    __half*       __restrict__ y,
    int N,
    int K) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;

    const int nb = K >> 5;
    const uint4*  row_qs = qs     + (size_t)row * (2 * nb);
    const __half* row_sc = scales + (size_t)row * nb;
    const __half2* x2    = reinterpret_cast<const __half2*>(x);

    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        uint4 w0 = __ldg(&row_qs[2 * b + 0]);
        uint4 w1 = __ldg(&row_qs[2 * b + 1]);
        float s  = __half2float(__ldg(&row_sc[b]));
        const __half2* xb = x2 + (b << 4);

        float blk = dot_q8_word_fp16<InjectBug>(w0.x, xb +  0)
                  + dot_q8_word_fp16<InjectBug>(w0.y, xb +  2)
                  + dot_q8_word_fp16<InjectBug>(w0.z, xb +  4)
                  + dot_q8_word_fp16<InjectBug>(w0.w, xb +  6)
                  + dot_q8_word_fp16<InjectBug>(w1.x, xb +  8)
                  + dot_q8_word_fp16<InjectBug>(w1.y, xb + 10)
                  + dot_q8_word_fp16<InjectBug>(w1.z, xb + 12)
                  + dot_q8_word_fp16<InjectBug>(w1.w, xb + 14);
        acc = fmaf(blk, s, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (residual != nullptr) acc += __half2float(residual[row]);
        y[row] = __float2half(acc);
    }
}

// ============================================================================
// 4. Tiled dp4a GEMM (regime n16 + fallback pp2048):
//    On-the-fly Q8_1 activation quantizer + shared-memory tiled __dp4a GEMM.
// ============================================================================
__global__ void oracle_quantize_x_q8(
    const __half* __restrict__ x,
    int8_t*       __restrict__ x_q8,
    float*        __restrict__ x_scales,
    int32_t*      __restrict__ x_sums,
    int M,
    int K) {
    const int nb  = K >> 5;
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;  // 1 warp per block of 32
    const int m   = blockIdx.y;
    if (m >= M || blk >= nb) return;

    const int lane = threadIdx.x;
    const int idx  = (m * K) + (blk << 5) + lane;
    float v = __half2float(x[idx]);

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float d  = amax / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    x_q8[idx] = static_cast<int8_t>(q);

    int qsum = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
    }
    if (lane == 0) {
        x_scales[(size_t)m * nb + blk] = d;
        x_sums[(size_t)m * nb + blk]   = qsum;
    }
}

template <bool InjectBug = false>
__global__ void oracle_gemm_q4(
    const uint4*   __restrict__ qs,
    const __half*  __restrict__ scales,
    const int32_t* __restrict__ x_q8_i32,
    const float*   __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    const __half*  __restrict__ residual,
    __half*        __restrict__ y,
    int M,
    int N,
    int K) {
    constexpr int BM = 16;
    constexpr int WARPS = 8;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int row  = blockIdx.x * WARPS + warp;
    const int m0   = blockIdx.y * BM;
    const int m_cnt = min(BM, M - m0);
    const int nb   = K >> 5;

    // Padded inner stride (9 instead of 8) removes shared-memory bank conflicts
    __shared__ int32_t s_xq8[BM][32][9];
    __shared__ float   s_xsc[BM][32];
    __shared__ int32_t s_xsum[BM][32];

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += 32) {
        // Cooperatively load up to 16 x 32 blocks of quantized activations
        for (int idx = tid; idx < BM * 32; idx += WARPS * 32) {
            int lm = idx >> 5;
            int lb = idx & 31;
            int gm = m0 + lm;
            int gb = kb + lb;
            if (lm < m_cnt && gb < nb) {
                const int4* src = reinterpret_cast<const int4*>(
                    x_q8_i32 + ((size_t)gm * nb + gb) * 8);
                int4 v0 = src[0];
                int4 v1 = src[1];
                s_xq8[lm][lb][0] = v0.x; s_xq8[lm][lb][1] = v0.y;
                s_xq8[lm][lb][2] = v0.z; s_xq8[lm][lb][3] = v0.w;
                s_xq8[lm][lb][4] = v1.x; s_xq8[lm][lb][5] = v1.y;
                s_xq8[lm][lb][6] = v1.z; s_xq8[lm][lb][7] = v1.w;
                s_xsc[lm][lb]  = x_scales[(size_t)gm * nb + gb];
                s_xsum[lm][lb] = x_sums[(size_t)gm * nb + gb];
            }
        }
        __syncthreads();

        if (row < N && (kb + lane) < nb) {
            uint4 wq = __ldg(&qs[(size_t)row * nb + kb + lane]);
            float ws = __half2float(__ldg(&scales[(size_t)row * nb + kb + lane]));

            int w0 = static_cast<int>(wq.x & 0x0F0F0F0Fu);
            int w1 = static_cast<int>(wq.y & 0x0F0F0F0Fu);
            int w2 = static_cast<int>(wq.z & 0x0F0F0F0Fu);
            int w3 = static_cast<int>(wq.w & 0x0F0F0F0Fu);
            int w4 = static_cast<int>((wq.x >> 4) & 0x0F0F0F0Fu);
            int w5 = static_cast<int>((wq.y >> 4) & 0x0F0F0F0Fu);
            int w6 = static_cast<int>((wq.z >> 4) & 0x0F0F0F0Fu);
            int w7 = static_cast<int>((wq.w >> 4) & 0x0F0F0F0Fu);
            constexpr int kBias = InjectBug ? 7 : 8;

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const int32_t* xw = &s_xq8[m][lane][0];
                    int isum = 0;
                    isum = __dp4a(w0, xw[0], isum);
                    isum = __dp4a(w1, xw[1], isum);
                    isum = __dp4a(w2, xw[2], isum);
                    isum = __dp4a(w3, xw[3], isum);
                    isum = __dp4a(w4, xw[4], isum);
                    isum = __dp4a(w5, xw[5], isum);
                    isum = __dp4a(w6, xw[6], isum);
                    isum = __dp4a(w7, xw[7], isum);
                    isum -= kBias * s_xsum[m][lane];
                    acc[m] = fmaf(static_cast<float>(isum), ws * s_xsc[m][lane], acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        for (int m = 0; m < m_cnt; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                size_t out_idx = (size_t)(m0 + m) * N + row;
                if (residual != nullptr) v += __half2float(residual[out_idx]);
                y[out_idx] = __float2half(v);
            }
        }
    }
}

template <bool InjectBug = false>
__global__ void oracle_gemm_q8(
    const uint4*   __restrict__ qs,
    const __half*  __restrict__ scales,
    const int32_t* __restrict__ x_q8_i32,
    const float*   __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    const __half*  __restrict__ residual,
    __half*        __restrict__ y,
    int M,
    int N,
    int K) {
    constexpr int BM = 16;
    constexpr int WARPS = 8;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * 32 + lane;
    const int row  = blockIdx.x * WARPS + warp;
    const int m0   = blockIdx.y * BM;
    const int m_cnt = min(BM, M - m0);
    const int nb   = K >> 5;

    __shared__ int32_t s_xq8[BM][32][9];
    __shared__ float   s_xsc[BM][32];

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int kb = 0; kb < nb; kb += 32) {
        for (int idx = tid; idx < BM * 32; idx += WARPS * 32) {
            int lm = idx >> 5;
            int lb = idx & 31;
            int gm = m0 + lm;
            int gb = kb + lb;
            if (lm < m_cnt && gb < nb) {
                const int4* src = reinterpret_cast<const int4*>(
                    x_q8_i32 + ((size_t)gm * nb + gb) * 8);
                int4 v0 = src[0];
                int4 v1 = src[1];
                s_xq8[lm][lb][0] = v0.x; s_xq8[lm][lb][1] = v0.y;
                s_xq8[lm][lb][2] = v0.z; s_xq8[lm][lb][3] = v0.w;
                s_xq8[lm][lb][4] = v1.x; s_xq8[lm][lb][5] = v1.y;
                s_xq8[lm][lb][6] = v1.z; s_xq8[lm][lb][7] = v1.w;
                s_xsc[lm][lb] = x_scales[(size_t)gm * nb + gb];
            }
        }
        __syncthreads();

        if (row < N && (kb + lane) < nb) {
            size_t b_idx = (size_t)row * nb + kb + lane;
            uint4 w0 = __ldg(&qs[2 * b_idx + 0]);
            uint4 w1 = __ldg(&qs[2 * b_idx + 1]);
            float ws = __half2float(__ldg(&scales[b_idx]));
            if constexpr (InjectBug) ws = -ws;

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                    const int32_t* xw = &s_xq8[m][lane][0];
                    int isum = 0;
                    isum = __dp4a(static_cast<int>(w0.x), xw[0], isum);
                    isum = __dp4a(static_cast<int>(w0.y), xw[1], isum);
                    isum = __dp4a(static_cast<int>(w0.z), xw[2], isum);
                    isum = __dp4a(static_cast<int>(w0.w), xw[3], isum);
                    isum = __dp4a(static_cast<int>(w1.x), xw[4], isum);
                    isum = __dp4a(static_cast<int>(w1.y), xw[5], isum);
                    isum = __dp4a(static_cast<int>(w1.z), xw[6], isum);
                    isum = __dp4a(static_cast<int>(w1.w), xw[7], isum);
                    acc[m] = fmaf(static_cast<float>(isum), ws * s_xsc[m][lane], acc[m]);
                }
            }
        }
        __syncthreads();
    }

    (void)x_sums;
    if (row < N) {
        for (int m = 0; m < m_cnt; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                size_t out_idx = (size_t)(m0 + m) * N + row;
                if (residual != nullptr) v += __half2float(residual[out_idx]);
                y[out_idx] = __float2half(v);
            }
        }
    }
}

// ============================================================================
// 5. Dequantize Q4_0 / Q8_0 -> FP16 scratch (for cuBLASLt Tensor Core pp2048)
// ============================================================================
template <bool InjectBug = false>
__global__ void oracle_dequant_gemm_q4(
    const uint4*  __restrict__ qs,
    const __half* __restrict__ scales,
    __half*       __restrict__ out_fp16,
    size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;

    constexpr int kBias = InjectBug ? 7 : 8;
    uint4 w = qs[b];
    float s = __half2float(scales[b]);
    __half* dst = out_fp16 + (b << 5);

    uint32_t words[4] = {w.x, w.y, w.z, w.w};
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t wd = words[wi];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int lo = static_cast<int>((wd >> (8 * j)) & 0xFu) - kBias;
            int hi = static_cast<int>((wd >> (8 * j + 4)) & 0xFu) - kBias;
            dst[wi * 4 + j]      = __float2half(static_cast<float>(lo) * s);
            dst[16 + wi * 4 + j] = __float2half(static_cast<float>(hi) * s);
        }
    }
}

template <bool InjectBug = false>
__global__ void oracle_dequant_gemm_q8(
    const uint4*  __restrict__ qs,
    const __half* __restrict__ scales,
    __half*       __restrict__ out_fp16,
    size_t total_blocks) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;

    uint4 w0 = qs[2 * b + 0];
    uint4 w1 = qs[2 * b + 1];
    float s  = __half2float(scales[b]);
    if constexpr (InjectBug) s = -s;
    __half* dst = out_fp16 + (b << 5);

    uint32_t words[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    #pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        uint32_t wd = words[wi];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = static_cast<int>(static_cast<int8_t>((wd >> (8 * j)) & 0xFFu));
            dst[wi * 4 + j] = __float2half(static_cast<float>(q) * s);
        }
    }
}

// ============================================================================
// 6. Split-Half NeoX RoPE + Contiguous FP16 KV-Cache Update
//    KV layout per layer: [batch, n_kv_heads, max_seq, head_dim]
// ============================================================================
__global__ void oracle_rope_kv_cache(
    const __half* __restrict__ qkv,
    __half*       __restrict__ q_out,
    __half*       __restrict__ k_cache,
    __half*       __restrict__ v_cache,
    const int*    __restrict__ d_pos,
    int batch,
    int T_step,
    int max_seq,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float rope_theta) {
    const int h_idx = blockIdx.x;  // 0..n_heads-1 -> Q, n_heads..n_heads+n_kv_heads-1 -> K,V
    const int tok   = blockIdx.y;  // 0..batch*T_step-1
    const int i     = threadIdx.x; // 0..head_dim/2 - 1
    const int half_d = head_dim >> 1;
    if (i >= half_d) return;

    const int b   = tok / T_step;
    const int t   = tok - b * T_step;
    const int pos = (d_pos != nullptr ? *d_pos : 0) + t;

    const int q_dim   = n_heads * head_dim;
    const int kv_dim  = n_kv_heads * head_dim;
    const int qkv_dim = q_dim + 2 * kv_dim;

    float freq  = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float c = cosf(angle);
    float s = sinf(angle);

    const __half* src_tok = qkv + (size_t)tok * qkv_dim;
    if (h_idx < n_heads) {
        const __half* q_in = src_tok + h_idx * head_dim;
        __half* q_dst      = q_out + (size_t)tok * q_dim + h_idx * head_dim;
        float x0 = __half2float(q_in[i]);
        float x1 = __half2float(q_in[i + half_d]);
        q_dst[i]          = __float2half(x0 * c - x1 * s);
        q_dst[i + half_d] = __float2half(x0 * s + x1 * c);
    } else {
        const int kvh = h_idx - n_heads;
        const __half* k_in = src_tok + q_dim + kvh * head_dim;
        const __half* v_in = src_tok + q_dim + kv_dim + kvh * head_dim;
        size_t kv_off = (((size_t)b * n_kv_heads + kvh) * max_seq + pos) * head_dim;

        float x0 = __half2float(k_in[i]);
        float x1 = __half2float(k_in[i + half_d]);
        k_cache[kv_off + i]          = __float2half(x0 * c - x1 * s);
        k_cache[kv_off + i + half_d] = __float2half(x0 * s + x1 * c);
        v_cache[kv_off + i]          = v_in[i];
        v_cache[kv_off + i + half_d] = v_in[i + half_d];
    }
}

// ============================================================================
// 7. GQA Decode Attention (online softmax split across 4 warps per head)
// ============================================================================
__global__ void oracle_attn_decode(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half*       __restrict__ out,
    const int*    __restrict__ d_pos,
    int max_seq,
    int n_heads,
    int n_kv_heads,
    int head_dim) {
    constexpr int WARPS = 4;
    constexpr int MAX_E = 8;  // supports head_dim up to 256

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int q_head = blockIdx.x;
    const int b      = blockIdx.y;
    const int kv_head = q_head / (n_heads / n_kv_heads);
    const int kv_len  = (*d_pos) + 1;
    const int E       = head_dim >> 5;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    const __half* q_ptr = q + ((size_t)b * n_heads + q_head) * head_dim;
    const __half* k_base = k_cache + ((size_t)b * n_kv_heads + kv_head) * max_seq * head_dim;
    const __half* v_base = v_cache + ((size_t)b * n_kv_heads + kv_head) * max_seq * head_dim;

    float q_reg[MAX_E];
    float o_reg[MAX_E];
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        if (e < E) q_reg[e] = __half2float(q_ptr[lane + (e << 5)]);
        o_reg[e] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int t = warp; t < kv_len; t += WARPS) {
        const __half* kt = k_base + (size_t)t * head_dim;
        const __half* vt = v_base + (size_t)t * head_dim;

        float dot = 0.0f;
        for (int e = 0; e < E; ++e) {
            dot = fmaf(q_reg[e], __half2float(__ldg(&kt[lane + (e << 5)])), dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float score = dot * inv_sqrt_d;
        float m_new = fmaxf(m_val, score);
        float exp_old = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float exp_cur = expf(score - m_new);

        l_val = l_val * exp_old + exp_cur;
        for (int e = 0; e < E; ++e) {
            o_reg[e] = fmaf(exp_cur, __half2float(__ldg(&vt[lane + (e << 5)])), o_reg[e] * exp_old);
        }
        m_val = m_new;
    }

    extern __shared__ float smem_f[];
    float* s_m = smem_f;
    float* s_l = s_m + WARPS;
    float* s_o = s_l + WARPS;

    if (lane == 0) {
        s_m[warp] = m_val;
        s_l[warp] = l_val;
    }
    for (int e = 0; e < E; ++e) {
        s_o[warp * head_dim + lane + (e << 5)] = o_reg[e];
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = -INFINITY;
        for (int w = 0; w < WARPS; ++w) m_all = fmaxf(m_all, s_m[w]);

        float l_all = 0.0f;
        float w_scale[WARPS];
        for (int w = 0; w < WARPS; ++w) {
            w_scale[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - m_all) : 0.0f;
            l_all += s_l[w] * w_scale[w];
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        __half* o_dst = out + ((size_t)b * n_heads + q_head) * head_dim;
        for (int e = 0; e < E; ++e) {
            int d = lane + (e << 5);
            float sum = 0.0f;
            for (int w = 0; w < WARPS; ++w) sum = fmaf(s_o[w * head_dim + d], w_scale[w], sum);
            o_dst[d] = __float2half(sum * inv_l);
        }
    }
}

// ============================================================================
// 8. Causal GQA Prefill Attention (regime pp2048, shared-memory KV tiling)
// ============================================================================
__global__ void oracle_attn_prefill(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half*       __restrict__ out,
    int T,
    int max_seq,
    int n_heads,
    int n_kv_heads,
    int head_dim) {
    constexpr int WARPS = 4;
    constexpr int TK    = 16;
    constexpr int MAX_E = 8;

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int tid    = warp * 32 + lane;
    const int q_head = blockIdx.x;
    const int kv_head = q_head / (n_heads / n_kv_heads);
    const int q_base = blockIdx.y * WARPS;
    const int q_pos  = q_base + warp;
    const int E      = head_dim >> 5;
    const int q_dim  = n_heads * head_dim;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    extern __shared__ __half smem_h[];
    __half* s_k = smem_h;
    __half* s_v = s_k + TK * head_dim;

    const __half* k_base = k_cache + (size_t)kv_head * max_seq * head_dim;
    const __half* v_base = v_cache + (size_t)kv_head * max_seq * head_dim;

    float q_reg[MAX_E];
    float o_reg[MAX_E];
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        if (e < E && q_pos < T) {
            q_reg[e] = __half2float(q[(size_t)q_pos * q_dim + q_head * head_dim + lane + (e << 5)]);
        } else {
            q_reg[e] = 0.0f;
        }
        o_reg[e] = 0.0f;
    }

    float m_val = -INFINITY;
    float l_val = 0.0f;
    const int max_k = min(q_base + WARPS - 1, T - 1);

    for (int k0 = 0; k0 <= max_k; k0 += TK) {
        int tile_len = min(TK, max_k + 1 - k0);
        int total_h  = tile_len * head_dim;
        for (int idx = tid; idx < total_h; idx += WARPS * 32) {
            int kt = idx / head_dim;
            int kd = idx - kt * head_dim;
            s_k[idx] = k_base[(size_t)(k0 + kt) * head_dim + kd];
            s_v[idx] = v_base[(size_t)(k0 + kt) * head_dim + kd];
        }
        __syncthreads();

        if (q_pos < T) {
            for (int kt = 0; kt < tile_len; ++kt) {
                int k_pos = k0 + kt;
                if (k_pos > q_pos) break;

                const __half* sk = s_k + kt * head_dim;
                const __half* sv = s_v + kt * head_dim;
                float dot = 0.0f;
                for (int e = 0; e < E; ++e) {
                    dot = fmaf(q_reg[e], __half2float(sk[lane + (e << 5)]), dot);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                float score = dot * inv_sqrt_d;
                float m_new = fmaxf(m_val, score);
                float exp_old = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float exp_cur = expf(score - m_new);
                l_val = l_val * exp_old + exp_cur;
                for (int e = 0; e < E; ++e) {
                    o_reg[e] = fmaf(exp_cur, __half2float(sv[lane + (e << 5)]), o_reg[e] * exp_old);
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (q_pos < T) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        __half* o_dst = out + (size_t)q_pos * q_dim + q_head * head_dim;
        for (int e = 0; e < E; ++e) {
            o_dst[lane + (e << 5)] = __float2half(o_reg[e] * inv_l);
        }
    }
}

// ============================================================================
// 9. Fused SwiGLU activation: out[m, i] = silu(gate_up[m, i]) * gate_up[m, d_ff + i]
// ============================================================================
__global__ void oracle_swiglu(
    const __half* __restrict__ gate_up,
    __half*       __restrict__ out,
    int M,
    int d_ff) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * d_ff;
    if (idx >= total) return;

    int m = idx / d_ff;
    int i = idx - m * d_ff;
    float g = __half2float(gate_up[(size_t)m * (2 * d_ff) + i]);
    float u = __half2float(gate_up[(size_t)m * (2 * d_ff) + d_ff + i]);
    float silu = g / (1.0f + expf(-g));
    out[idx] = __float2half(silu * u);
}

// ============================================================================
// 10. Device-side position stepper (for CUDA Graph replay) & Checksum sink
// ============================================================================
__global__ void oracle_step_pos(int* d_pos, int base_pos, int max_steps) {
    int p = *d_pos + 1;
    if (p >= base_pos + max_steps) p = base_pos;
    *d_pos = p;
}

__global__ void oracle_checksum(
    const __half* __restrict__ x, size_t n, double* __restrict__ out_sum, int* __restrict__ bad_flag) {
    double acc = 0.0;
    int bad = 0;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = __half2float(x[i]);
        if (!isfinite(v)) bad = 1;
        else acc += static_cast<double>(v);
    }
    __shared__ double s_acc[256];
    __shared__ int    s_bad[256];
    s_acc[threadIdx.x] = acc;
    s_bad[threadIdx.x] = bad;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_acc[threadIdx.x] += s_acc[threadIdx.x + stride];
            s_bad[threadIdx.x] |= s_bad[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *out_sum  = s_acc[0];
        *bad_flag = s_bad[0];
    }
}
