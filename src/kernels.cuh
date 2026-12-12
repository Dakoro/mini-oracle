#pragma once

#include "phase_trace.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <cmath>

// Quantization formats (block_size = 32; extensible to Q4_K / FP8 / NVFP4 on sm_120/sm_121).
enum class QuantType {
    Q4_0 = 0,
    Q8_0 = 1,
};

constexpr int QK_BLK = 32;
constexpr int ATTN_MAX_SPLITS = 32;

inline size_t quant_bytes_per_block(QuantType q) {
    return (q == QuantType::Q4_0) ? 18 : 34;
}

inline size_t quant_qs_bytes(QuantType q, size_t n_blocks) {
    return n_blocks * ((q == QuantType::Q4_0) ? 16ULL : 32ULL);
}

struct QuantMatrix {
    void*   qs     = nullptr;
    __half* scales = nullptr;
    int rows = 0;
    int cols = 0;
    QuantType qtype = QuantType::Q4_0;

    // Zero-copy row slice view (used by --multistream 1 for Q/KV and Gate/Up splits)
    QuantMatrix slice_rows(int row_offset, int num_rows) const {
        const size_t nb_per_row = static_cast<size_t>(cols / QK_BLK);
        const size_t blk_off    = static_cast<size_t>(row_offset) * nb_per_row;
        const size_t qs_off     = quant_qs_bytes(qtype, blk_off);
        QuantMatrix sub{};
        sub.qs     = static_cast<uint8_t*>(qs) + qs_off;
        sub.scales = scales + blk_off;
        sub.rows   = num_rows;
        sub.cols   = cols;
        sub.qtype  = qtype;
        return sub;
    }
};

// Programmatic Dependent Launch (PDL) device helpers:
// Active only when EnablePDL=true AND compiled for Hopper/Blackwell (__CUDA_ARCH__ >= 900)
// on CUDA >= 12.0. Compiles cleanly to a no-op on sm_89 and when EnablePDL=false.
template <bool EnablePDL>
__device__ __forceinline__ void pdl_trigger_launch_completion() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if constexpr (EnablePDL) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

template <bool EnablePDL>
__device__ __forceinline__ void pdl_grid_dependency_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if constexpr (EnablePDL) {
        cudaGridDependencySynchronize();
    }
#endif
}

template <bool EnablePDL>
__device__ __forceinline__ void pdl_prefetch_l1(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
    if constexpr (EnablePDL) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
    }
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off, 16);
    }
    return v;
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

// 1. Streaming read-only memory ceiling micro-benchmark (--sol-memcpy)
__global__ void oracle_sol_memcpy_read(
    const uint4* __restrict__ data, size_t n_vec4, float* __restrict__ sink) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n_vec4; i += stride) {
        uint4 v = __ldg(&data[i]);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (threadIdx.x == 0 && acc == 0xDEADBEEFu) {
        sink[blockIdx.x] = static_cast<float>(acc);
    }
}

// 2. Fused RMSNorm
template <bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_rmsnorm(
    const __half* __restrict__ x,
    const float*  __restrict__ gamma,
    __half*       __restrict__ out,
    int d_model,
    float eps,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    const int m = blockIdx.x;
    const __half* xm = x + (size_t)m * d_model;
    __half* om = out + (size_t)m * d_model;

    // Independent weight prefetch before syncing on upstream activations (x)
    float g0 = 0.0f;
    if constexpr (EnablePDL) {
        if (threadIdx.x < d_model) g0 = __ldg(&gamma[threadIdx.x]);
        pdl_grid_dependency_sync<EnablePDL>();
        tracer.mark_wait_done();
    }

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

    // Release dependent kernel launch so downstream GEMV/Quant can prefetch weights during stores
    tracer.mark_compute_done();
    pdl_trigger_launch_completion<EnablePDL>();

    const float inv_rms = smem[0];
    if constexpr (EnablePDL) {
        if (threadIdx.x < d_model) {
            om[threadIdx.x] = __float2half(__half2float(xm[threadIdx.x]) * inv_rms * g0);
        }
        for (int i = threadIdx.x + blockDim.x; i < d_model; i += blockDim.x) {
            float v = __half2float(xm[i]) * inv_rms * gamma[i];
            om[i] = __float2half(v);
        }
    } else {
        for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
            float v = __half2float(xm[i]) * inv_rms * gamma[i];
            om[i] = __float2half(v);
        }
    }
    tracer.finish();
}

// 3. GEMV (regime n1): half-warp (16 lanes), adaptive 1 or 2 rows/half-warp, 128-bit uint4 x loads
template <bool InjectBug>
__device__ __forceinline__ __half2 dot_q4_word_h2(
    uint32_t wd, uint32_t xlo0, uint32_t xlo1, uint32_t xhi0, uint32_t xhi1, __half2 acc) {
    constexpr uint32_t kZeroBits = InjectBug ? 0x64076407u : 0x64086408u;
    const __half2 kZero = u32_to_h2(kZeroBits);

    uint32_t u_lo0 = ((wd & 0x000Fu) | ((wd & 0x0F00u) << 8)) | 0x64006400u;
    uint32_t u_lo1 = (((wd >> 16) & 0x000Fu) | ((wd >> 8) & 0x000F0000u)) | 0x64006400u;
    uint32_t u_hi0 = (((wd >> 4) & 0x000Fu) | ((wd << 4) & 0x000F0000u)) | 0x64006400u;
    uint32_t u_hi1 = (((wd >> 20) & 0x000Fu) | ((wd >> 12) & 0x000F0000u)) | 0x64006400u;

    acc = __hfma2(__hsub2(u32_to_h2(u_lo0), kZero), u32_to_h2(xlo0), acc);
    acc = __hfma2(__hsub2(u32_to_h2(u_lo1), kZero), u32_to_h2(xlo1), acc);
    acc = __hfma2(__hsub2(u32_to_h2(u_hi0), kZero), u32_to_h2(xhi0), acc);
    acc = __hfma2(__hsub2(u32_to_h2(u_hi1), kZero), u32_to_h2(xhi1), acc);
    return acc;
}

template <bool InjectBug = false, int RowsPerHW = 2, bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_gemv_q4(
    const uint4*  __restrict__ qs,
    const __half* __restrict__ scales,
    const __half* __restrict__ x,
    const __half* __restrict__ residual,
    __half*       __restrict__ y,
    int N,
    int K,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    const int hlane = threadIdx.x & 15;
    const int hw    = threadIdx.x >> 4;
    const int nb    = K >> 5;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    if constexpr (RowsPerHW == 1) {
        const int row = blockIdx.x * (blockDim.x >> 4) + hw;
        if (row < N) {

        const uint4*  qs0 = qs     + (size_t)row * nb;
        const __half* sc0 = scales + (size_t)row * nb;

        uint4  pre_w0a{};
        __half pre_s0a = __float2half(0.0f);
        uint4  pre_w0b{};
        __half pre_s0b = __float2half(0.0f);
        if constexpr (EnablePDL) {
            if (hlane < nb) {
                pre_w0a = __ldg(&qs0[hlane]);
                pre_s0a = __ldg(&sc0[hlane]);
            }
            if (hlane + 16 < nb) {
                pre_w0b = __ldg(&qs0[hlane + 16]);
                pre_s0b = __ldg(&sc0[hlane + 16]);
            }
            pdl_grid_dependency_sync<EnablePDL>();
            tracer.mark_wait_done();
        }

        float acc = 0.0f;
        int b = hlane;
        for (; b + 16 < nb; b += 32) {
            uint4  w0a;
            __half s0a;
            uint4  w0b;
            __half s0b;
            if constexpr (EnablePDL) {
                if (b == hlane) {
                    w0a = pre_w0a; s0a = pre_s0a;
                    w0b = pre_w0b; s0b = pre_s0b;
                } else {
                    w0a = __ldg(&qs0[b]);
                    s0a = __ldg(&sc0[b]);
                    w0b = __ldg(&qs0[b + 16]);
                    s0b = __ldg(&sc0[b + 16]);
                }
            } else {
                w0a = __ldg(&qs0[b]);
                s0a = __ldg(&sc0[b]);
                w0b = __ldg(&qs0[b + 16]);
                s0b = __ldg(&sc0[b + 16]);
            }

            uint4 xl0 = __ldg(&x4[(b << 2) + 0]);
            uint4 xl1 = __ldg(&x4[(b << 2) + 1]);
            uint4 xh0 = __ldg(&x4[(b << 2) + 2]);
            uint4 xh1 = __ldg(&x4[(b << 2) + 3]);

            __half2 a0 = __float2half2_rn(0.0f);
            a0 = dot_q4_word_h2<InjectBug>(w0a.x, xl0.x, xl0.y, xh0.x, xh0.y, a0);
            a0 = dot_q4_word_h2<InjectBug>(w0a.y, xl0.z, xl0.w, xh0.z, xh0.w, a0);
            a0 = dot_q4_word_h2<InjectBug>(w0a.z, xl1.x, xl1.y, xh1.x, xh1.y, a0);
            a0 = dot_q4_word_h2<InjectBug>(w0a.w, xl1.z, xl1.w, xh1.z, xh1.w, a0);
            float2 f0 = __half22float2(a0);
            acc = fmaf(f0.x + f0.y, __half2float(s0a), acc);

            int b2 = b + 16;
            xl0 = __ldg(&x4[(b2 << 2) + 0]);
            xl1 = __ldg(&x4[(b2 << 2) + 1]);
            xh0 = __ldg(&x4[(b2 << 2) + 2]);
            xh1 = __ldg(&x4[(b2 << 2) + 3]);

            __half2 a1 = __float2half2_rn(0.0f);
            a1 = dot_q4_word_h2<InjectBug>(w0b.x, xl0.x, xl0.y, xh0.x, xh0.y, a1);
            a1 = dot_q4_word_h2<InjectBug>(w0b.y, xl0.z, xl0.w, xh0.z, xh0.w, a1);
            a1 = dot_q4_word_h2<InjectBug>(w0b.z, xl1.x, xl1.y, xh1.x, xh1.y, a1);
            a1 = dot_q4_word_h2<InjectBug>(w0b.w, xl1.z, xl1.w, xh1.z, xh1.w, a1);
            float2 f1 = __half22float2(a1);
            acc = fmaf(f1.x + f1.y, __half2float(s0b), acc);
        }
        if (b < nb) {
            uint4 xl0 = __ldg(&x4[(b << 2) + 0]);
            uint4 xl1 = __ldg(&x4[(b << 2) + 1]);
            uint4 xh0 = __ldg(&x4[(b << 2) + 2]);
            uint4 xh1 = __ldg(&x4[(b << 2) + 3]);

            uint4 w0;
            float s0;
            if constexpr (EnablePDL) {
                w0 = (b == hlane) ? pre_w0a : __ldg(&qs0[b]);
                s0 = __half2float((b == hlane) ? pre_s0a : __ldg(&sc0[b]));
            } else {
                w0 = __ldg(&qs0[b]);
                s0 = __half2float(__ldg(&sc0[b]));
            }

            __half2 a0 = __float2half2_rn(0.0f);
            a0 = dot_q4_word_h2<InjectBug>(w0.x, xl0.x, xl0.y, xh0.x, xh0.y, a0);
            a0 = dot_q4_word_h2<InjectBug>(w0.y, xl0.z, xl0.w, xh0.z, xh0.w, a0);
            a0 = dot_q4_word_h2<InjectBug>(w0.z, xl1.x, xl1.y, xh1.x, xh1.y, a0);
            a0 = dot_q4_word_h2<InjectBug>(w0.w, xl1.z, xl1.w, xh1.z, xh1.w, a0);
            float2 f0 = __half22float2(a0);
            acc = fmaf(f0.x + f0.y, s0, acc);
        }

        tracer.mark_compute_done();
        pdl_trigger_launch_completion<EnablePDL>();
        acc = halfwarp_reduce_sum(acc);
        if (hlane == 0) {
            if (residual != nullptr) acc += __half2float(residual[row]);
            y[row] = __float2half(acc);
        }
        }
    } else {
        const int row0 = (blockIdx.x * (blockDim.x >> 4) + hw) * 2;
        const int row1 = row0 + 1;
        const bool v0  = (row0 < N);
        const bool v1  = (row1 < N);

        const uint4*  qs0 = qs     + (size_t)row0 * nb;
        const __half* sc0 = scales + (size_t)row0 * nb;
        const uint4*  qs1 = qs     + (size_t)row1 * nb;
        const __half* sc1 = scales + (size_t)row1 * nb;

        uint4  pre_w0a{}, pre_w1a{};
        __half pre_s0a = __float2half(0.0f), pre_s1a = __float2half(0.0f);
        if constexpr (EnablePDL) {
            if (v0 && hlane < nb) {
                pre_w0a = __ldg(&qs0[hlane]);
                pre_s0a = __ldg(&sc0[hlane]);
                if (v1) {
                    pre_w1a = __ldg(&qs1[hlane]);
                    pre_s1a = __ldg(&sc1[hlane]);
                }
            }
            pdl_grid_dependency_sync<EnablePDL>();
            tracer.mark_wait_done();
        }

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (v0) {
            int b = hlane;
            for (; b + 16 < nb; b += 32) {
                uint4  w0a;
                __half s0a;
                uint4  w1a{};
                __half s1a = __float2half(0.0f);
                if constexpr (EnablePDL) {
                    if (b == hlane) {
                        w0a = pre_w0a; s0a = pre_s0a;
                        w1a = pre_w1a; s1a = pre_s1a;
                    } else {
                        w0a = __ldg(&qs0[b]);
                        s0a = __ldg(&sc0[b]);
                        if (v1) {
                            w1a = __ldg(&qs1[b]);
                            s1a = __ldg(&sc1[b]);
                        }
                    }
                } else {
                    w0a = __ldg(&qs0[b]);
                    s0a = __ldg(&sc0[b]);
                    if (v1) {
                        w1a = __ldg(&qs1[b]);
                        s1a = __ldg(&sc1[b]);
                    }
                }
                int b2 = b + 16;
                uint4  w0b = __ldg(&qs0[b2]);
                __half s0b = __ldg(&sc0[b2]);
                uint4  w1b{};
                __half s1b = __float2half(0.0f);
                if (v1) {
                    w1b = __ldg(&qs1[b2]);
                    s1b = __ldg(&sc1[b2]);
                }

                uint4 xl0 = __ldg(&x4[(b << 2) + 0]);
                uint4 xl1 = __ldg(&x4[(b << 2) + 1]);
                uint4 xh0 = __ldg(&x4[(b << 2) + 2]);
                uint4 xh1 = __ldg(&x4[(b << 2) + 3]);

                __half2 a0 = __float2half2_rn(0.0f);
                a0 = dot_q4_word_h2<InjectBug>(w0a.x, xl0.x, xl0.y, xh0.x, xh0.y, a0);
                a0 = dot_q4_word_h2<InjectBug>(w0a.y, xl0.z, xl0.w, xh0.z, xh0.w, a0);
                a0 = dot_q4_word_h2<InjectBug>(w0a.z, xl1.x, xl1.y, xh1.x, xh1.y, a0);
                a0 = dot_q4_word_h2<InjectBug>(w0a.w, xl1.z, xl1.w, xh1.z, xh1.w, a0);
                float2 f0 = __half22float2(a0);
                acc0 = fmaf(f0.x + f0.y, __half2float(s0a), acc0);

                if (v1) {
                    __half2 a1 = __float2half2_rn(0.0f);
                    a1 = dot_q4_word_h2<InjectBug>(w1a.x, xl0.x, xl0.y, xh0.x, xh0.y, a1);
                    a1 = dot_q4_word_h2<InjectBug>(w1a.y, xl0.z, xl0.w, xh0.z, xh0.w, a1);
                    a1 = dot_q4_word_h2<InjectBug>(w1a.z, xl1.x, xl1.y, xh1.x, xh1.y, a1);
                    a1 = dot_q4_word_h2<InjectBug>(w1a.w, xl1.z, xl1.w, xh1.z, xh1.w, a1);
                    float2 f1 = __half22float2(a1);
                    acc1 = fmaf(f1.x + f1.y, __half2float(s1a), acc1);
                }

                xl0 = __ldg(&x4[(b2 << 2) + 0]);
                xl1 = __ldg(&x4[(b2 << 2) + 1]);
                xh0 = __ldg(&x4[(b2 << 2) + 2]);
                xh1 = __ldg(&x4[(b2 << 2) + 3]);

                a0 = __float2half2_rn(0.0f);
                a0 = dot_q4_word_h2<InjectBug>(w0b.x, xl0.x, xl0.y, xh0.x, xh0.y, a0);
                a0 = dot_q4_word_h2<InjectBug>(w0b.y, xl0.z, xl0.w, xh0.z, xh0.w, a0);
                a0 = dot_q4_word_h2<InjectBug>(w0b.z, xl1.x, xl1.y, xh1.x, xh1.y, a0);
                a0 = dot_q4_word_h2<InjectBug>(w0b.w, xl1.z, xl1.w, xh1.z, xh1.w, a0);
                f0 = __half22float2(a0);
                acc0 = fmaf(f0.x + f0.y, __half2float(s0b), acc0);

                if (v1) {
                    __half2 a1 = __float2half2_rn(0.0f);
                    a1 = dot_q4_word_h2<InjectBug>(w1b.x, xl0.x, xl0.y, xh0.x, xh0.y, a1);
                    a1 = dot_q4_word_h2<InjectBug>(w1b.y, xl0.z, xl0.w, xh0.z, xh0.w, a1);
                    a1 = dot_q4_word_h2<InjectBug>(w1b.z, xl1.x, xl1.y, xh1.x, xh1.y, a1);
                    a1 = dot_q4_word_h2<InjectBug>(w1b.w, xl1.z, xl1.w, xh1.z, xh1.w, a1);
                    float2 f1 = __half22float2(a1);
                    acc1 = fmaf(f1.x + f1.y, __half2float(s1b), acc1);
                }
            }
            if (b < nb) {
                uint4 xl0 = __ldg(&x4[(b << 2) + 0]);
                uint4 xl1 = __ldg(&x4[(b << 2) + 1]);
                uint4 xh0 = __ldg(&x4[(b << 2) + 2]);
                uint4 xh1 = __ldg(&x4[(b << 2) + 3]);

                uint4 w0;
                float s0;
                uint4 w1{};
                float s1 = 0.0f;
                if constexpr (EnablePDL) {
                    if (b == hlane) {
                        w0 = pre_w0a; s0 = __half2float(pre_s0a);
                        w1 = pre_w1a; s1 = __half2float(pre_s1a);
                    } else {
                        w0 = __ldg(&qs0[b]);
                        s0 = __half2float(__ldg(&sc0[b]));
                        if (v1) {
                            w1 = __ldg(&qs1[b]);
                            s1 = __half2float(__ldg(&sc1[b]));
                        }
                    }
                } else {
                    w0 = __ldg(&qs0[b]);
                    s0 = __half2float(__ldg(&sc0[b]));
                    if (v1) {
                        w1 = __ldg(&qs1[b]);
                        s1 = __half2float(__ldg(&sc1[b]));
                    }
                }

                __half2 a0 = __float2half2_rn(0.0f);
                a0 = dot_q4_word_h2<InjectBug>(w0.x, xl0.x, xl0.y, xh0.x, xh0.y, a0);
                a0 = dot_q4_word_h2<InjectBug>(w0.y, xl0.z, xl0.w, xh0.z, xh0.w, a0);
                a0 = dot_q4_word_h2<InjectBug>(w0.z, xl1.x, xl1.y, xh1.x, xh1.y, a0);
                a0 = dot_q4_word_h2<InjectBug>(w0.w, xl1.z, xl1.w, xh1.z, xh1.w, a0);
                float2 f0 = __half22float2(a0);
                acc0 = fmaf(f0.x + f0.y, s0, acc0);

                if (v1) {
                    __half2 a1 = __float2half2_rn(0.0f);
                    a1 = dot_q4_word_h2<InjectBug>(w1.x, xl0.x, xl0.y, xh0.x, xh0.y, a1);
                    a1 = dot_q4_word_h2<InjectBug>(w1.y, xl0.z, xl0.w, xh0.z, xh0.w, a1);
                    a1 = dot_q4_word_h2<InjectBug>(w1.z, xl1.x, xl1.y, xh1.x, xh1.y, a1);
                    a1 = dot_q4_word_h2<InjectBug>(w1.w, xl1.z, xl1.w, xh1.z, xh1.w, a1);
                    float2 f1 = __half22float2(a1);
                    acc1 = fmaf(f1.x + f1.y, s1, acc1);
                }
            }
        }

        tracer.mark_compute_done();
        pdl_trigger_launch_completion<EnablePDL>();
        acc0 = halfwarp_reduce_sum(acc0);
        acc1 = halfwarp_reduce_sum(acc1);
        if (hlane == 0) {
            if (v0) {
                if (residual != nullptr) acc0 += __half2float(residual[row0]);
                y[row0] = __float2half(acc0);
            }
            if (v1) {
                if (residual != nullptr) acc1 += __half2float(residual[row1]);
                y[row1] = __float2half(acc1);
            }
        }
    }
    tracer.finish();
}

template <bool InjectBug>
__device__ __forceinline__ float dot_q8_word_h2(
    uint32_t word, uint32_t x0_bits, uint32_t x1_bits) {
    float2 x0 = __half22float2(u32_to_h2(x0_bits));
    float2 x1 = __half22float2(u32_to_h2(x1_bits));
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

template <bool InjectBug = false, bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_gemv_q8(
    const uint4*  __restrict__ qs,
    const __half* __restrict__ scales,
    const __half* __restrict__ x,
    const __half* __restrict__ residual,
    __half*       __restrict__ y,
    int N,
    int K,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    const int hlane = threadIdx.x & 15;
    const int hw    = threadIdx.x >> 4;
    const int row0  = (blockIdx.x * (blockDim.x >> 4) + hw) * 2;
    const int row1  = row0 + 1;
    const bool v0   = (row0 < N);
    const bool v1   = (row1 < N);

    const int nb = K >> 5;
    const uint4*  qs0 = qs     + (size_t)row0 * (2 * nb);
    const __half* sc0 = scales + (size_t)row0 * nb;
    const uint4*  qs1 = qs     + (size_t)row1 * (2 * nb);
    const __half* sc1 = scales + (size_t)row1 * nb;
    const uint4*  x4  = reinterpret_cast<const uint4*>(x);

    uint4 pre_w0a{}, pre_w0b{};
    float pre_s0 = 0.0f;
    if constexpr (EnablePDL) {
        if (v0 && hlane < nb) {
            pre_w0a = __ldg(&qs0[2 * hlane + 0]);
            pre_w0b = __ldg(&qs0[2 * hlane + 1]);
            pre_s0  = __half2float(__ldg(&sc0[hlane]));
        }
        pdl_grid_dependency_sync<EnablePDL>();
        tracer.mark_wait_done();
    }

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (v0) {
        for (int b = hlane; b < nb; b += 16) {
            uint4 xl0 = __ldg(&x4[(b << 2) + 0]);
            uint4 xl1 = __ldg(&x4[(b << 2) + 1]);
            uint4 xh0 = __ldg(&x4[(b << 2) + 2]);
            uint4 xh1 = __ldg(&x4[(b << 2) + 3]);

            uint4 w0a, w0b;
            float s0;
            if constexpr (EnablePDL) {
                if (b == hlane) {
                    w0a = pre_w0a; w0b = pre_w0b; s0 = pre_s0;
                } else {
                    w0a = __ldg(&qs0[2 * b + 0]);
                    w0b = __ldg(&qs0[2 * b + 1]);
                    s0  = __half2float(__ldg(&sc0[b]));
                }
            } else {
                w0a = __ldg(&qs0[2 * b + 0]);
                w0b = __ldg(&qs0[2 * b + 1]);
                s0  = __half2float(__ldg(&sc0[b]));
            }

            float blk0 = dot_q8_word_h2<InjectBug>(w0a.x, xl0.x, xl0.y)
                       + dot_q8_word_h2<InjectBug>(w0a.y, xl0.z, xl0.w)
                       + dot_q8_word_h2<InjectBug>(w0a.z, xl1.x, xl1.y)
                       + dot_q8_word_h2<InjectBug>(w0a.w, xl1.z, xl1.w)
                       + dot_q8_word_h2<InjectBug>(w0b.x, xh0.x, xh0.y)
                       + dot_q8_word_h2<InjectBug>(w0b.y, xh0.z, xh0.w)
                       + dot_q8_word_h2<InjectBug>(w0b.z, xh1.x, xh1.y)
                       + dot_q8_word_h2<InjectBug>(w0b.w, xh1.z, xh1.w);
            acc0 = fmaf(blk0, s0, acc0);

            if (v1) {
                uint4 w1a = __ldg(&qs1[2 * b + 0]);
                uint4 w1b = __ldg(&qs1[2 * b + 1]);
                float s1  = __half2float(__ldg(&sc1[b]));
                float blk1 = dot_q8_word_h2<InjectBug>(w1a.x, xl0.x, xl0.y)
                           + dot_q8_word_h2<InjectBug>(w1a.y, xl0.z, xl0.w)
                           + dot_q8_word_h2<InjectBug>(w1a.z, xl1.x, xl1.y)
                           + dot_q8_word_h2<InjectBug>(w1a.w, xl1.z, xl1.w)
                           + dot_q8_word_h2<InjectBug>(w1b.x, xh0.x, xh0.y)
                           + dot_q8_word_h2<InjectBug>(w1b.y, xh0.z, xh0.w)
                           + dot_q8_word_h2<InjectBug>(w1b.z, xh1.x, xh1.y)
                           + dot_q8_word_h2<InjectBug>(w1b.w, xh1.z, xh1.w);
                acc1 = fmaf(blk1, s1, acc1);
            }
        }
    }

    tracer.mark_compute_done();
    pdl_trigger_launch_completion<EnablePDL>();
    acc0 = halfwarp_reduce_sum(acc0);
    acc1 = halfwarp_reduce_sum(acc1);
    if (hlane == 0) {
        if (v0) {
            if (residual != nullptr) acc0 += __half2float(residual[row0]);
            y[row0] = __float2half(acc0);
        }
        if (v1) {
            if (residual != nullptr) acc1 += __half2float(residual[row1]);
            y[row1] = __float2half(acc1);
        }
    }
    tracer.finish();
}

template <bool InjectBug>
inline void oracle_launch_gemv(
    const QuantMatrix& W,
    const __half* x,
    const __half* residual,
    __half* y,
    cudaStream_t stream) {
    constexpr int THREADS = 64;
    if (W.qtype == QuantType::Q4_0) {
        if (W.rows <= 6144) {
            // 4 rows/block: doubles wave count on o/down (N=2560) and removes 1.07-wave tail on qkv
            constexpr int ROWS_PER_BLK = THREADS / 16;
            dim3 grid((W.rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
            oracle_gemv_q4<InjectBug, 1><<<grid, dim3(THREADS), 0, stream>>>(
                static_cast<const uint4*>(W.qs), W.scales, x, residual, y, W.rows, W.cols);
        } else {
            // 8 rows/block: max x reuse on wide gate_up projections
            constexpr int ROWS_PER_BLK = (THREADS / 16) * 2;
            dim3 grid((W.rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
            oracle_gemv_q4<InjectBug, 2><<<grid, dim3(THREADS), 0, stream>>>(
                static_cast<const uint4*>(W.qs), W.scales, x, residual, y, W.rows, W.cols);
        }
    } else {
        constexpr int ROWS_PER_BLK = (THREADS / 16) * 2;
        dim3 grid((W.rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
        oracle_gemv_q8<InjectBug><<<grid, dim3(THREADS), 0, stream>>>(
            static_cast<const uint4*>(W.qs), W.scales, x, residual, y, W.rows, W.cols);
    }
}

// 4. Tiled dp4a GEMM (regime n16 + fallback pp2048):
//    SoA int4 shared memory (zero bank conflicts, 10.24 KB/block) + 2 rows/half-warp (6.7x fewer MIO loads)
template <bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_quantize_x_q8(
    const __half* __restrict__ x,
    int8_t*       __restrict__ x_q8,
    float*        __restrict__ x_scales,
    int32_t*      __restrict__ x_sums,
    int M,
    int K,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    const int nb  = K >> 5;
    const int blk = blockIdx.x * blockDim.y + threadIdx.y;
    const int m   = blockIdx.y;
    if (m < M && blk < nb) {
        const int lane = threadIdx.x;
        const int idx  = (m * K) + (blk << 5) + lane;

        if constexpr (EnablePDL) {
            pdl_grid_dependency_sync<EnablePDL>();
            tracer.mark_wait_done();
        }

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

        // Let downstream GEMM launch and prefetch first Q4/Q8 weight tile while qsum finishes
        tracer.mark_compute_done();
        pdl_trigger_launch_completion<EnablePDL>();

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
    tracer.finish();
}

template <bool InjectBug = false, bool EnablePDL = false, bool EnableTrace = false>
__global__ __launch_bounds__(128, EnableTrace ? 4 : 6)
void oracle_gemm_q4(
    const uint4*   __restrict__ qs,
    const __half*  __restrict__ scales,
    const int32_t* __restrict__ x_q8_i32,
    const float*   __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    const __half*  __restrict__ residual,
    __half*        __restrict__ y,
    int M,
    int N,
    int K,
    int ld_y,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    constexpr int BM = 16;
    constexpr int KT = 16;
    constexpr int kBias = InjectBug ? 7 : 8;

    const int tid   = threadIdx.x;
    const int hlane = tid & 15;
    const int hw    = tid >> 4;  // 8 half-warps -> 16 output rows/block
    const int row0  = (blockIdx.x * 8 + hw) * 2;
    const int row1  = row0 + 1;
    const bool v0   = (row0 < N);
    const bool v1   = (row1 < N);
    const int m0    = blockIdx.y * BM;
    const int m_cnt = min(BM, M - m0);
    const int nb    = K >> 5;

    // SoA layout: each int4 load across hlane=0..15 hits 32 distinct banks (0 bank conflicts)
    __shared__ int4  s_xq8_0[BM][KT];
    __shared__ int4  s_xq8_1[BM][KT];
    __shared__ uint2 s_xmeta[BM][KT];  // {float_as_uint(scale), (uint32_t)qsum}

    float acc0[BM];
    float acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if constexpr (EnablePDL) {
        if (v0 && hlane < nb) {
            pdl_prefetch_l1<EnablePDL>(&qs[(size_t)row0 * nb + hlane]);
            pdl_prefetch_l1<EnablePDL>(&scales[(size_t)row0 * nb + hlane]);
            if (v1) {
                pdl_prefetch_l1<EnablePDL>(&qs[(size_t)row1 * nb + hlane]);
                pdl_prefetch_l1<EnablePDL>(&scales[(size_t)row1 * nb + hlane]);
            }
        }
        pdl_grid_dependency_sync<EnablePDL>();
        tracer.mark_wait_done();
    }

    for (int kb = 0; kb < nb; kb += KT) {
        #pragma unroll
        for (int idx = tid; idx < BM * KT; idx += 128) {
            int lm = idx >> 4;
            int lb = idx & 15;
            int gm = m0 + lm;
            int gb = kb + lb;
            if (lm < m_cnt && gb < nb) {
                const int4* src = reinterpret_cast<const int4*>(
                    x_q8_i32 + ((size_t)gm * nb + gb) * 8);
                s_xq8_0[lm][lb] = __ldg(&src[0]);
                s_xq8_1[lm][lb] = __ldg(&src[1]);
                float sc   = __ldg(&x_scales[(size_t)gm * nb + gb]);
                int32_t sm = -kBias * __ldg(&x_sums[(size_t)gm * nb + gb]);
                s_xmeta[lm][lb] = make_uint2(__float_as_uint(sc), static_cast<uint32_t>(sm));
            }
        }
        __syncthreads();
        if (kb == 0) tracer.mark_load_done();

        const int gb = kb + hlane;
        if (v0 && gb < nb) {
            uint4 wq0 = __ldg(&qs[(size_t)row0 * nb + gb]);
            float ws0 = __half2float(__ldg(&scales[(size_t)row0 * nb + gb]));
            int a0 = static_cast<int>(wq0.x & 0x0F0F0F0Fu);
            int a1 = static_cast<int>(wq0.y & 0x0F0F0F0Fu);
            int a2 = static_cast<int>(wq0.z & 0x0F0F0F0Fu);
            int a3 = static_cast<int>(wq0.w & 0x0F0F0F0Fu);
            int a4 = static_cast<int>((wq0.x >> 4) & 0x0F0F0F0Fu);
            int a5 = static_cast<int>((wq0.y >> 4) & 0x0F0F0F0Fu);
            int a6 = static_cast<int>((wq0.z >> 4) & 0x0F0F0F0Fu);
            int a7 = static_cast<int>((wq0.w >> 4) & 0x0F0F0F0Fu);

            uint4 wq1{};
            float ws1 = 0.0f;
            int b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
            if (v1) {
                wq1 = __ldg(&qs[(size_t)row1 * nb + gb]);
                ws1 = __half2float(__ldg(&scales[(size_t)row1 * nb + gb]));
                b0 = static_cast<int>(wq1.x & 0x0F0F0F0Fu);
                b1 = static_cast<int>(wq1.y & 0x0F0F0F0Fu);
                b2 = static_cast<int>(wq1.z & 0x0F0F0F0Fu);
                b3 = static_cast<int>(wq1.w & 0x0F0F0F0Fu);
                b4 = static_cast<int>((wq1.x >> 4) & 0x0F0F0F0Fu);
                b5 = static_cast<int>((wq1.y >> 4) & 0x0F0F0F0Fu);
                b6 = static_cast<int>((wq1.z >> 4) & 0x0F0F0F0Fu);
                b7 = static_cast<int>((wq1.w >> 4) & 0x0F0F0F0Fu);
            }

            if (m_cnt == BM) {
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    uint2 xm = s_xmeta[m][hlane];
                    float   xsc  = __uint_as_float(xm.x);
                    int32_t init = static_cast<int32_t>(xm.y);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
                    int4 x0 = s_xq8_0[m][hlane];
                    int4 x1 = s_xq8_1[m][hlane];
                    int s0 = init;
                    s0 = __dp4a(a0, x0.x, s0); s0 = __dp4a(a1, x0.y, s0);
                    s0 = __dp4a(a2, x0.z, s0); s0 = __dp4a(a3, x0.w, s0);
                    s0 = __dp4a(a4, x1.x, s0); s0 = __dp4a(a5, x1.y, s0);
                    s0 = __dp4a(a6, x1.z, s0); s0 = __dp4a(a7, x1.w, s0);
                    acc0[m] = fmaf(static_cast<float>(s0), ws0 * xsc, acc0[m]);
                    if (v1) {
                        int s1 = init;
                        s1 = __dp4a(b0, x0.x, s1); s1 = __dp4a(b1, x0.y, s1);
                        s1 = __dp4a(b2, x0.z, s1); s1 = __dp4a(b3, x0.w, s1);
                        s1 = __dp4a(b4, x1.x, s1); s1 = __dp4a(b5, x1.y, s1);
                        s1 = __dp4a(b6, x1.z, s1); s1 = __dp4a(b7, x1.w, s1);
                        acc1[m] = fmaf(static_cast<float>(s1), ws1 * xsc, acc1[m]);
                    }
#else
                    int4 x0 = s_xq8_0[m][hlane];
                    int s0 = init;
                    s0 = __dp4a(a0, x0.x, s0); s0 = __dp4a(a1, x0.y, s0);
                    s0 = __dp4a(a2, x0.z, s0); s0 = __dp4a(a3, x0.w, s0);
                    int s1 = init;
                    if (v1) {
                        s1 = __dp4a(b0, x0.x, s1); s1 = __dp4a(b1, x0.y, s1);
                        s1 = __dp4a(b2, x0.z, s1); s1 = __dp4a(b3, x0.w, s1);
                    }

                    int4 x1 = s_xq8_1[m][hlane];
                    s0 = __dp4a(a4, x1.x, s0); s0 = __dp4a(a5, x1.y, s0);
                    s0 = __dp4a(a6, x1.z, s0); s0 = __dp4a(a7, x1.w, s0);
                    acc0[m] = fmaf(static_cast<float>(s0), ws0 * xsc, acc0[m]);
                    if (v1) {
                        s1 = __dp4a(b4, x1.x, s1); s1 = __dp4a(b5, x1.y, s1);
                        s1 = __dp4a(b6, x1.z, s1); s1 = __dp4a(b7, x1.w, s1);
                        acc1[m] = fmaf(static_cast<float>(s1), ws1 * xsc, acc1[m]);
                    }
#endif
                }
            } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
                for (int m = 0; m < m_cnt; ++m) {
                    uint2 xm = s_xmeta[m][hlane];
                    float   xsc  = __uint_as_float(xm.x);
                    int32_t init = static_cast<int32_t>(xm.y);

                    int4 x0 = s_xq8_0[m][hlane];
                    int4 x1 = s_xq8_1[m][hlane];
                    int s0 = init;
                    s0 = __dp4a(a0, x0.x, s0); s0 = __dp4a(a1, x0.y, s0);
                    s0 = __dp4a(a2, x0.z, s0); s0 = __dp4a(a3, x0.w, s0);
                    s0 = __dp4a(a4, x1.x, s0); s0 = __dp4a(a5, x1.y, s0);
                    s0 = __dp4a(a6, x1.z, s0); s0 = __dp4a(a7, x1.w, s0);
                    acc0[m] = fmaf(static_cast<float>(s0), ws0 * xsc, acc0[m]);
                    if (v1) {
                        int s1 = init;
                        s1 = __dp4a(b0, x0.x, s1); s1 = __dp4a(b1, x0.y, s1);
                        s1 = __dp4a(b2, x0.z, s1); s1 = __dp4a(b3, x0.w, s1);
                        s1 = __dp4a(b4, x1.x, s1); s1 = __dp4a(b5, x1.y, s1);
                        s1 = __dp4a(b6, x1.z, s1); s1 = __dp4a(b7, x1.w, s1);
                        acc1[m] = fmaf(static_cast<float>(s1), ws1 * xsc, acc1[m]);
                    }
                }
#else
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_cnt) {
                        uint2 xm = s_xmeta[m][hlane];
                        float   xsc  = __uint_as_float(xm.x);
                        int32_t init = static_cast<int32_t>(xm.y);

                        int4 x0 = s_xq8_0[m][hlane];
                        int s0 = init;
                        s0 = __dp4a(a0, x0.x, s0); s0 = __dp4a(a1, x0.y, s0);
                        s0 = __dp4a(a2, x0.z, s0); s0 = __dp4a(a3, x0.w, s0);
                        int s1 = init;
                        if (v1) {
                            s1 = __dp4a(b0, x0.x, s1); s1 = __dp4a(b1, x0.y, s1);
                            s1 = __dp4a(b2, x0.z, s1); s1 = __dp4a(b3, x0.w, s1);
                        }

                        int4 x1 = s_xq8_1[m][hlane];
                        s0 = __dp4a(a4, x1.x, s0); s0 = __dp4a(a5, x1.y, s0);
                        s0 = __dp4a(a6, x1.z, s0); s0 = __dp4a(a7, x1.w, s0);
                        acc0[m] = fmaf(static_cast<float>(s0), ws0 * xsc, acc0[m]);
                        if (v1) {
                            s1 = __dp4a(b4, x1.x, s1); s1 = __dp4a(b5, x1.y, s1);
                            s1 = __dp4a(b6, x1.z, s1); s1 = __dp4a(b7, x1.w, s1);
                            acc1[m] = fmaf(static_cast<float>(s1), ws1 * xsc, acc1[m]);
                        }
                    }
                }
#endif
            }
        }
        __syncthreads();
    }

    tracer.mark_compute_done();
    pdl_trigger_launch_completion<EnablePDL>();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
    for (int m = 0; m < m_cnt; ++m) {
        float r0 = halfwarp_reduce_sum(acc0[m]);
        float r1 = halfwarp_reduce_sum(acc1[m]);
        if (hlane == 0) {
            if (v0) {
                size_t idx0 = (size_t)(m0 + m) * ld_y + row0;
                if (residual != nullptr) r0 += __half2float(residual[idx0]);
                y[idx0] = __float2half(r0);
            }
            if (v1) {
                size_t idx1 = (size_t)(m0 + m) * ld_y + row1;
                if (residual != nullptr) r1 += __half2float(residual[idx1]);
                y[idx1] = __float2half(r1);
            }
        }
    }
#else
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            float r0 = halfwarp_reduce_sum(acc0[m]);
            float r1 = halfwarp_reduce_sum(acc1[m]);
            if (hlane == 0) {
                if (v0) {
                    size_t idx0 = (size_t)(m0 + m) * ld_y + row0;
                    if (residual != nullptr) r0 += __half2float(residual[idx0]);
                    y[idx0] = __float2half(r0);
                }
                if (v1) {
                    size_t idx1 = (size_t)(m0 + m) * ld_y + row1;
                    if (residual != nullptr) r1 += __half2float(residual[idx1]);
                    y[idx1] = __float2half(r1);
                }
            }
        }
    }
#endif
    tracer.finish();
}

template <bool InjectBug = false, bool EnablePDL = false, bool EnableTrace = false>
__global__ __launch_bounds__(128, EnableTrace ? 4 : 6)
void oracle_gemm_q8(
    const uint4*   __restrict__ qs,
    const __half*  __restrict__ scales,
    const int32_t* __restrict__ x_q8_i32,
    const float*   __restrict__ x_scales,
    const int32_t* __restrict__ x_sums,
    const __half*  __restrict__ residual,
    __half*        __restrict__ y,
    int M,
    int N,
    int K,
    int ld_y,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    constexpr int BM = 16;
    constexpr int KT = 16;

    const int tid   = threadIdx.x;
    const int hlane = tid & 15;
    const int hw    = tid >> 4;
    const int row0  = (blockIdx.x * 8 + hw) * 2;
    const int row1  = row0 + 1;
    const bool v0   = (row0 < N);
    const bool v1   = (row1 < N);
    const int m0    = blockIdx.y * BM;
    const int m_cnt = min(BM, M - m0);
    const int nb    = K >> 5;

    __shared__ int4  s_xq8_0[BM][KT];
    __shared__ int4  s_xq8_1[BM][KT];
    __shared__ float s_xsc[BM][KT];

    float acc0[BM];
    float acc1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if constexpr (EnablePDL) {
        if (v0 && hlane < nb) {
            size_t b0_idx = (size_t)row0 * nb + hlane;
            pdl_prefetch_l1<EnablePDL>(&qs[2 * b0_idx + 0]);
            pdl_prefetch_l1<EnablePDL>(&qs[2 * b0_idx + 1]);
            pdl_prefetch_l1<EnablePDL>(&scales[b0_idx]);
            if (v1) {
                size_t b1_idx = (size_t)row1 * nb + hlane;
                pdl_prefetch_l1<EnablePDL>(&qs[2 * b1_idx + 0]);
                pdl_prefetch_l1<EnablePDL>(&qs[2 * b1_idx + 1]);
                pdl_prefetch_l1<EnablePDL>(&scales[b1_idx]);
            }
        }
        pdl_grid_dependency_sync<EnablePDL>();
        tracer.mark_wait_done();
    }

    for (int kb = 0; kb < nb; kb += KT) {
        #pragma unroll 1
        for (int idx = tid; idx < BM * KT; idx += 128) {
            int lm = idx >> 4;
            int lb = idx & 15;
            int gm = m0 + lm;
            int gb = kb + lb;
            if (lm < m_cnt && gb < nb) {
                const int4* src = reinterpret_cast<const int4*>(
                    x_q8_i32 + ((size_t)gm * nb + gb) * 8);
                s_xq8_0[lm][lb] = __ldg(&src[0]);
                s_xq8_1[lm][lb] = __ldg(&src[1]);
                s_xsc[lm][lb]   = __ldg(&x_scales[(size_t)gm * nb + gb]);
            }
        }
        __syncthreads();
        if (kb == 0) tracer.mark_load_done();

        const int gb = kb + hlane;
        if (v0 && gb < nb) {
            size_t b0_idx = (size_t)row0 * nb + gb;
            uint4 w0a = __ldg(&qs[2 * b0_idx + 0]);
            uint4 w0b = __ldg(&qs[2 * b0_idx + 1]);
            float ws0 = __half2float(__ldg(&scales[b0_idx]));
            if constexpr (InjectBug) ws0 = -ws0;

            uint4 w1a{}, w1b{};
            float ws1 = 0.0f;
            if (v1) {
                size_t b1_idx = (size_t)row1 * nb + gb;
                w1a = __ldg(&qs[2 * b1_idx + 0]);
                w1b = __ldg(&qs[2 * b1_idx + 1]);
                ws1 = __half2float(__ldg(&scales[b1_idx]));
                if constexpr (InjectBug) ws1 = -ws1;
            }

            if (m_cnt == BM) {
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    float xsc = s_xsc[m][hlane];
                    int4 x0 = s_xq8_0[m][hlane];
                    int s0 = 0;
                    s0 = __dp4a(static_cast<int>(w0a.x), x0.x, s0);
                    s0 = __dp4a(static_cast<int>(w0a.y), x0.y, s0);
                    s0 = __dp4a(static_cast<int>(w0a.z), x0.z, s0);
                    s0 = __dp4a(static_cast<int>(w0a.w), x0.w, s0);
                    int s1 = 0;
                    if (v1) {
                        s1 = __dp4a(static_cast<int>(w1a.x), x0.x, s1);
                        s1 = __dp4a(static_cast<int>(w1a.y), x0.y, s1);
                        s1 = __dp4a(static_cast<int>(w1a.z), x0.z, s1);
                        s1 = __dp4a(static_cast<int>(w1a.w), x0.w, s1);
                    }

                    int4 x1 = s_xq8_1[m][hlane];
                    s0 = __dp4a(static_cast<int>(w0b.x), x1.x, s0);
                    s0 = __dp4a(static_cast<int>(w0b.y), x1.y, s0);
                    s0 = __dp4a(static_cast<int>(w0b.z), x1.z, s0);
                    s0 = __dp4a(static_cast<int>(w0b.w), x1.w, s0);
                    acc0[m] = fmaf(static_cast<float>(s0), ws0 * xsc, acc0[m]);
                    if (v1) {
                        s1 = __dp4a(static_cast<int>(w1b.x), x1.x, s1);
                        s1 = __dp4a(static_cast<int>(w1b.y), x1.y, s1);
                        s1 = __dp4a(static_cast<int>(w1b.z), x1.z, s1);
                        s1 = __dp4a(static_cast<int>(w1b.w), x1.w, s1);
                        acc1[m] = fmaf(static_cast<float>(s1), ws1 * xsc, acc1[m]);
                    }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_cnt) {
                        float xsc = s_xsc[m][hlane];
                        int4 x0 = s_xq8_0[m][hlane];
                        int s0 = 0;
                        s0 = __dp4a(static_cast<int>(w0a.x), x0.x, s0);
                        s0 = __dp4a(static_cast<int>(w0a.y), x0.y, s0);
                        s0 = __dp4a(static_cast<int>(w0a.z), x0.z, s0);
                        s0 = __dp4a(static_cast<int>(w0a.w), x0.w, s0);
                        int s1 = 0;
                        if (v1) {
                            s1 = __dp4a(static_cast<int>(w1a.x), x0.x, s1);
                            s1 = __dp4a(static_cast<int>(w1a.y), x0.y, s1);
                            s1 = __dp4a(static_cast<int>(w1a.z), x0.z, s1);
                            s1 = __dp4a(static_cast<int>(w1a.w), x0.w, s1);
                        }

                        int4 x1 = s_xq8_1[m][hlane];
                        s0 = __dp4a(static_cast<int>(w0b.x), x1.x, s0);
                        s0 = __dp4a(static_cast<int>(w0b.y), x1.y, s0);
                        s0 = __dp4a(static_cast<int>(w0b.z), x1.z, s0);
                        s0 = __dp4a(static_cast<int>(w0b.w), x1.w, s0);
                        acc0[m] = fmaf(static_cast<float>(s0), ws0 * xsc, acc0[m]);
                        if (v1) {
                            s1 = __dp4a(static_cast<int>(w1b.x), x1.x, s1);
                            s1 = __dp4a(static_cast<int>(w1b.y), x1.y, s1);
                            s1 = __dp4a(static_cast<int>(w1b.z), x1.z, s1);
                            s1 = __dp4a(static_cast<int>(w1b.w), x1.w, s1);
                            acc1[m] = fmaf(static_cast<float>(s1), ws1 * xsc, acc1[m]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    (void)x_sums;
    tracer.mark_compute_done();
    pdl_trigger_launch_completion<EnablePDL>();

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
            float r0 = halfwarp_reduce_sum(acc0[m]);
            float r1 = halfwarp_reduce_sum(acc1[m]);
            if (hlane == 0) {
                if (v0) {
                    size_t idx0 = (size_t)(m0 + m) * ld_y + row0;
                    if (residual != nullptr) r0 += __half2float(residual[idx0]);
                    y[idx0] = __float2half(r0);
                }
                if (v1) {
                    size_t idx1 = (size_t)(m0 + m) * ld_y + row1;
                    if (residual != nullptr) r1 += __half2float(residual[idx1]);
                    y[idx1] = __float2half(r1);
                }
            }
        }
    }
    tracer.finish();
}

template <bool InjectBug>
inline void oracle_launch_gemm(
    const QuantMatrix& W,
    const __half* x,
    int8_t* x_q8,
    float* x_scales,
    int32_t* x_sums,
    const __half* residual,
    __half* y,
    int M,
    cudaStream_t stream) {
    const int nb = W.cols >> 5;
    dim3 q_block(32, 4);
    dim3 q_grid((nb + 3) / 4, M);
    oracle_quantize_x_q8<false><<<q_grid, q_block, 0, stream>>>(x, x_q8, x_scales, x_sums, M, W.cols);

    dim3 g_block(128);
    dim3 g_grid((W.rows + 15) / 16, (M + 15) / 16);
    const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(x_q8);
    if (W.qtype == QuantType::Q4_0) {
        oracle_gemm_q4<InjectBug, false><<<g_grid, g_block, 0, stream>>>(
            static_cast<const uint4*>(W.qs), W.scales, xq_i32, x_scales, x_sums,
            residual, y, M, W.rows, W.cols, W.rows);
    } else {
        oracle_gemm_q8<InjectBug, false><<<g_grid, g_block, 0, stream>>>(
            static_cast<const uint4*>(W.qs), W.scales, xq_i32, x_scales, x_sums,
            residual, y, M, W.rows, W.cols, W.rows);
    }
}

// 5. Dequantize Q4_0 / Q8_0 -> FP16 scratch (for cuBLASLt Tensor Core pp2048)
template <bool InjectBug = false, bool EnableTrace = false>
__global__ void oracle_dequant_gemm_q4(
    const uint4*  __restrict__ qs,
    const __half* __restrict__ scales,
    __half*       __restrict__ out_fp16,
    size_t total_blocks,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b < total_blocks) {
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
    tracer.mark_compute_done();
    tracer.finish();
}

template <bool InjectBug = false, bool EnableTrace = false>
__global__ void oracle_dequant_gemm_q8(
    const uint4*  __restrict__ qs,
    const __half* __restrict__ scales,
    __half*       __restrict__ out_fp16,
    size_t total_blocks,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b < total_blocks) {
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
    tracer.mark_compute_done();
    tracer.finish();
}

// 6. Split-Half NeoX RoPE + Contiguous FP16 KV-Cache Update
template <bool EnablePDL = false, bool EnableTrace = false>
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
    float rope_theta,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    const int h_idx  = blockIdx.x;
    const int tok    = blockIdx.y;
    const int i      = threadIdx.x;
    const int half_d = head_dim >> 1;
    const int b      = tok / T_step;
    if (i < half_d && b < batch) {
        const int t   = tok - b * T_step;
        const int pos = (d_pos != nullptr ? *d_pos : 0) + t;

        const int q_dim   = n_heads * head_dim;
        const int kv_dim  = n_kv_heads * head_dim;
        const int qkv_dim = q_dim + 2 * kv_dim;

        // Independent transcendental math executes before syncing on upstream QKV output
        float freq  = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        if constexpr (EnablePDL) {
            pdl_grid_dependency_sync<EnablePDL>();
            tracer.mark_wait_done();
        }

        const __half* src_tok = qkv + (size_t)tok * qkv_dim;
        if (h_idx < n_heads) {
            const __half* q_in = src_tok + h_idx * head_dim;
            __half* q_dst      = q_out + (size_t)tok * q_dim + h_idx * head_dim;
            float x0 = __half2float(q_in[i]);
            float x1 = __half2float(q_in[i + half_d]);
            tracer.mark_compute_done();
            pdl_trigger_launch_completion<EnablePDL>();
            q_dst[i]          = __float2half(x0 * c - x1 * s);
            q_dst[i + half_d] = __float2half(x0 * s + x1 * c);
        } else {
            const int kvh = h_idx - n_heads;
            const __half* k_in = src_tok + q_dim + kvh * head_dim;
            const __half* v_in = src_tok + q_dim + kv_dim + kvh * head_dim;
            size_t kv_off = (((size_t)b * n_kv_heads + kvh) * max_seq + pos) * head_dim;

            float x0 = __half2float(k_in[i]);
            float x1 = __half2float(k_in[i + half_d]);
            __half v0 = v_in[i];
            __half v1 = v_in[i + half_d];
            tracer.mark_compute_done();
            pdl_trigger_launch_completion<EnablePDL>();
            k_cache[kv_off + i]          = __float2half(x0 * c - x1 * s);
            k_cache[kv_off + i + half_d] = __float2half(x0 * s + x1 * c);
            v_cache[kv_off + i]          = v0;
            v_cache[kv_off + i + half_d] = v1;
        }
    }
    tracer.finish();
}

// 6b. Decoupled Q-only and KV-only RoPE kernels for --multistream 1 fork-join branches
template <bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_rope_q(
    const __half* __restrict__ qkv,
    __half*       __restrict__ q_out,
    const int*    __restrict__ d_pos,
    int batch,
    int T_step,
    int n_heads,
    int qkv_dim,
    int head_dim,
    float rope_theta,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    const int qh     = blockIdx.x;
    const int tok    = blockIdx.y;
    const int i      = threadIdx.x;
    const int half_d = head_dim >> 1;
    const int b      = tok / T_step;
    if (i < half_d && qh < n_heads && b < batch) {
        const int t   = tok - b * T_step;
        const int pos = (d_pos != nullptr ? *d_pos : 0) + t;
        const int q_dim = n_heads * head_dim;

        float freq  = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        if constexpr (EnablePDL) {
            pdl_grid_dependency_sync<EnablePDL>();
            tracer.mark_wait_done();
        }

        const __half* q_in = qkv + (size_t)tok * qkv_dim + qh * head_dim;
        __half* q_dst      = q_out + (size_t)tok * q_dim + qh * head_dim;
        float x0 = __half2float(q_in[i]);
        float x1 = __half2float(q_in[i + half_d]);
        tracer.mark_compute_done();
        pdl_trigger_launch_completion<EnablePDL>();
        q_dst[i]          = __float2half(x0 * c - x1 * s);
        q_dst[i + half_d] = __float2half(x0 * s + x1 * c);
    }
    tracer.finish();
}

template <bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_rope_kv_write(
    const __half* __restrict__ qkv,
    __half*       __restrict__ k_cache,
    __half*       __restrict__ v_cache,
    const int*    __restrict__ d_pos,
    int batch,
    int T_step,
    int max_seq,
    int q_dim,
    int n_kv_heads,
    int head_dim,
    float rope_theta,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    const int kvh    = blockIdx.x;
    const int tok    = blockIdx.y;
    const int i      = threadIdx.x;
    const int half_d = head_dim >> 1;
    const int b      = tok / T_step;
    if (i < half_d && kvh < n_kv_heads && b < batch) {
        const int t   = tok - b * T_step;
        const int pos = (d_pos != nullptr ? *d_pos : 0) + t;

        const int kv_dim  = n_kv_heads * head_dim;
        const int qkv_dim = q_dim + 2 * kv_dim;

        float freq  = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        if constexpr (EnablePDL) {
            pdl_grid_dependency_sync<EnablePDL>();
            tracer.mark_wait_done();
        }

        const __half* src_tok = qkv + (size_t)tok * qkv_dim;
        const __half* k_in    = src_tok + q_dim + kvh * head_dim;
        const __half* v_in    = src_tok + q_dim + kv_dim + kvh * head_dim;
        size_t kv_off = (((size_t)b * n_kv_heads + kvh) * max_seq + pos) * head_dim;

        float x0 = __half2float(k_in[i]);
        float x1 = __half2float(k_in[i + half_d]);
        __half v0 = v_in[i];
        __half v1 = v_in[i + half_d];
        tracer.mark_compute_done();
        pdl_trigger_launch_completion<EnablePDL>();
        k_cache[kv_off + i]          = __float2half(x0 * c - x1 * s);
        k_cache[kv_off + i + half_d] = __float2half(x0 * s + x1 * c);
        v_cache[kv_off + i]          = v0;
        v_cache[kv_off + i + half_d] = v1;
    }
    tracer.finish();
}

// 7. Register-Resident GQA FlashDecoding Split-KV Attention
__device__ __forceinline__ void load_vec_fp16(
    const __half* __restrict__ ptr, int lane, int E, float* out) {
    if (E == 4) {
        uint2 v = __ldg(reinterpret_cast<const uint2*>(ptr) + lane);
        float2 f0 = __half22float2(u32_to_h2(v.x));
        float2 f1 = __half22float2(u32_to_h2(v.y));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    } else if (E == 8) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr) + lane);
        float2 f0 = __half22float2(u32_to_h2(v.x));
        float2 f1 = __half22float2(u32_to_h2(v.y));
        float2 f2 = __half22float2(u32_to_h2(v.z));
        float2 f3 = __half22float2(u32_to_h2(v.w));
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    } else if (E == 2) {
        uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(ptr) + lane);
        float2 f0 = __half22float2(u32_to_h2(v));
        out[0] = f0.x; out[1] = f0.y;
    } else {
        for (int e = 0; e < E; ++e) out[e] = __half2float(__ldg(&ptr[lane * E + e]));
    }
}

template <bool EnablePDL = false, bool EnableTrace = false>
__global__ __launch_bounds__(128, 8)
void oracle_attn_decode_gqa128(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float*        __restrict__ split_m,
    float*        __restrict__ split_l,
    float*        __restrict__ split_o,
    __half*       __restrict__ out_direct,
    const int*    __restrict__ d_pos,
    int max_seq,
    int n_heads,
    int n_kv_heads,
    int num_splits,
    int q_groups,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    constexpr int WARPS = 4;
    constexpr int QPW   = 4;
    constexpr int HD    = 128;

    const int lane    = threadIdx.x;
    const int warp    = threadIdx.y;
    const int gqa     = n_heads / n_kv_heads;
    const int kv_head = blockIdx.x / q_groups;
    const int q_grp   = blockIdx.x - kv_head * q_groups;
    const int b       = blockIdx.y;
    const int sp      = blockIdx.z;

    const int kv_len = (*d_pos) + 1;
    const int chunk  = (kv_len + num_splits - 1) / num_splits;
    const int t0     = sp * chunk;
    const int t1     = min(kv_len, t0 + chunk);

    const __half2 h_scale = __float2half2_rn(rsqrtf(static_cast<float>(HD)));

    const uint2* k_base = reinterpret_cast<const uint2*>(
        k_cache + ((size_t)b * n_kv_heads + kv_head) * max_seq * HD);
    const uint2* v_base = reinterpret_cast<const uint2*>(
        v_cache + ((size_t)b * n_kv_heads + kv_head) * max_seq * HD);

    // Wait for upstream RoPE + KV-cache write before reading q and newest KV entry
    if constexpr (EnablePDL) {
        pdl_grid_dependency_sync<EnablePDL>();
        tracer.mark_wait_done();
    }

    __half2 q0[QPW], q1[QPW];
    float o0[QPW], o1[QPW], o2[QPW], o3[QPW];
    float m_val[QPW], l_val[QPW];

    #pragma unroll
    for (int qi = 0; qi < QPW; ++qi) {
        int q_local = q_grp * QPW + qi;
        if (q_local < gqa) {
            int q_head = kv_head * gqa + q_local;
            const __half* qp = q + ((size_t)b * n_heads + q_head) * HD;
            uint2 qv = __ldg(reinterpret_cast<const uint2*>(qp) + lane);
            q0[qi] = __hmul2(u32_to_h2(qv.x), h_scale);
            q1[qi] = __hmul2(u32_to_h2(qv.y), h_scale);
        } else {
            q0[qi] = __float2half2_rn(0.0f);
            q1[qi] = __float2half2_rn(0.0f);
        }
        o0[qi] = o1[qi] = o2[qi] = o3[qi] = 0.0f;
        m_val[qi] = -INFINITY;
        l_val[qi] = 0.0f;
    }

    for (int t = t0 + warp; t < t1; t += WARPS) {
        uint2 kv = __ldg(&k_base[(size_t)t * 32 + lane]);
        __half2 k0 = u32_to_h2(kv.x);
        __half2 k1 = u32_to_h2(kv.y);

        float scores[QPW];
        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            __half2 p = __hfma2(q0[qi], k0, __hmul2(q1[qi], k1));
            float2 pf = __half22float2(p);
            float dot = pf.x + pf.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            scores[qi] = dot;
        }

        uint2 vv = __ldg(&v_base[(size_t)t * 32 + lane]);
        float2 vf0 = __half22float2(u32_to_h2(vv.x));
        float2 vf1 = __half22float2(u32_to_h2(vv.y));

        #pragma unroll
        for (int qi = 0; qi < QPW; ++qi) {
            float m_new   = fmaxf(m_val[qi], scores[qi]);
            float exp_old = (l_val[qi] > 0.0f) ? __expf(m_val[qi] - m_new) : 0.0f;
            float exp_cur = __expf(scores[qi] - m_new);
            l_val[qi] = fmaf(l_val[qi], exp_old, exp_cur);
            o0[qi] = fmaf(exp_cur, vf0.x, o0[qi] * exp_old);
            o1[qi] = fmaf(exp_cur, vf0.y, o1[qi] * exp_old);
            o2[qi] = fmaf(exp_cur, vf1.x, o2[qi] * exp_old);
            o3[qi] = fmaf(exp_cur, vf1.y, o3[qi] * exp_old);
            m_val[qi] = m_new;
        }
    }

    __shared__ float  s_m[WARPS][QPW];
    __shared__ float  s_l[WARPS][QPW];
    __shared__ float4 s_o[WARPS][QPW][32];

    #pragma unroll
    for (int qi = 0; qi < QPW; ++qi) {
        if (lane == 0) {
            s_m[warp][qi] = m_val[qi];
            s_l[warp][qi] = l_val[qi];
        }
        s_o[warp][qi][lane] = make_float4(o0[qi], o1[qi], o2[qi], o3[qi]);
    }
    __syncthreads();

    tracer.mark_compute_done();
    pdl_trigger_launch_completion<EnablePDL>();

    const int qi      = warp;
    const int q_local = q_grp * QPW + qi;
    if (q_local < gqa) {
        const int q_head  = kv_head * gqa + q_local;

        float m_all = -INFINITY;
        #pragma unroll
        for (int p = 0; p < WARPS; ++p) m_all = fmaxf(m_all, s_m[p][qi]);

        float l_all = 0.0f;
        float w_sc[WARPS];
        #pragma unroll
        for (int p = 0; p < WARPS; ++p) {
            w_sc[p] = (s_l[p][qi] > 0.0f) ? __expf(s_m[p][qi] - m_all) : 0.0f;
            l_all += s_l[p][qi] * w_sc[p];
        }

        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int p = 0; p < WARPS; ++p) {
            float4 vp = s_o[p][qi][lane];
            acc.x = fmaf(vp.x, w_sc[p], acc.x);
            acc.y = fmaf(vp.y, w_sc[p], acc.y);
            acc.z = fmaf(vp.z, w_sc[p], acc.z);
            acc.w = fmaf(vp.w, w_sc[p], acc.w);
        }

        if (num_splits == 1) {
            float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            __half2 h0 = __floats2half2_rn(acc.x * inv_l, acc.y * inv_l);
            __half2 h1 = __floats2half2_rn(acc.z * inv_l, acc.w * inv_l);
            uint2 packed;
            memcpy(&packed.x, &h0, sizeof(uint32_t));
            memcpy(&packed.y, &h1, sizeof(uint32_t));
            uint2* o_dst = reinterpret_cast<uint2*>(out_direct + ((size_t)b * n_heads + q_head) * HD);
            o_dst[lane] = packed;
        } else {
            const size_t sp_idx = ((size_t)b * n_heads + q_head) * num_splits + sp;
            if (lane == 0) {
                split_m[sp_idx] = m_all;
                split_l[sp_idx] = l_all;
            }
            reinterpret_cast<float4*>(split_o + sp_idx * HD)[lane] = acc;
        }
    }
    tracer.finish();
}

template <bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_attn_decode_split(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float*        __restrict__ split_m,
    float*        __restrict__ split_l,
    float*        __restrict__ split_o,
    const int*    __restrict__ d_pos,
    int max_seq,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int num_splits,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    constexpr int WARPS = 4;
    constexpr int MAX_E = 8;

    const int lane   = threadIdx.x;
    const int warp   = threadIdx.y;
    const int q_head = blockIdx.x;
    const int b      = blockIdx.y;
    const int sp     = blockIdx.z;
    const int kv_head = q_head / (n_heads / n_kv_heads);
    const int kv_len  = (*d_pos) + 1;
    const int E       = head_dim >> 5;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    const int chunk = (kv_len + num_splits - 1) / num_splits;
    const int t0    = sp * chunk;
    const int t1    = min(kv_len, t0 + chunk);

    const __half* q_ptr  = q + ((size_t)b * n_heads + q_head) * head_dim;
    const __half* k_base = k_cache + ((size_t)b * n_kv_heads + kv_head) * max_seq * head_dim;
    const __half* v_base = v_cache + ((size_t)b * n_kv_heads + kv_head) * max_seq * head_dim;

    if constexpr (EnablePDL) {
        pdl_grid_dependency_sync<EnablePDL>();
        tracer.mark_wait_done();
    }

    float q_reg[MAX_E];
    float o_reg[MAX_E];
    load_vec_fp16(q_ptr, lane, E, q_reg);
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) o_reg[e] = 0.0f;

    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (int t = t0 + warp; t < t1; t += WARPS) {
        float k_reg[MAX_E];
        float v_reg[MAX_E];
        load_vec_fp16(k_base + (size_t)t * head_dim, lane, E, k_reg);
        load_vec_fp16(v_base + (size_t)t * head_dim, lane, E, v_reg);

        float dot = 0.0f;
        for (int e = 0; e < E; ++e) dot = fmaf(q_reg[e], k_reg[e], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        float score = dot * inv_sqrt_d;
        float m_new = fmaxf(m_val, score);
        float exp_old = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
        float exp_cur = __expf(score - m_new);

        l_val = l_val * exp_old + exp_cur;
        for (int e = 0; e < E; ++e) {
            o_reg[e] = fmaf(exp_cur, v_reg[e], o_reg[e] * exp_old);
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
        s_o[warp * head_dim + lane * E + e] = o_reg[e];
    }
    __syncthreads();

    tracer.mark_compute_done();
    pdl_trigger_launch_completion<EnablePDL>();

    if (warp == 0) {
        const size_t sp_idx = ((size_t)b * n_heads + q_head) * num_splits + sp;
        float m_all = -INFINITY;
        for (int w = 0; w < WARPS; ++w) m_all = fmaxf(m_all, s_m[w]);

        float l_all = 0.0f;
        float w_scale[WARPS];
        for (int w = 0; w < WARPS; ++w) {
            w_scale[w] = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_all) : 0.0f;
            l_all += s_l[w] * w_scale[w];
        }
        if (lane == 0) {
            split_m[sp_idx] = m_all;
            split_l[sp_idx] = l_all;
        }
        float* o_dst = split_o + sp_idx * head_dim;
        for (int e = 0; e < E; ++e) {
            int d = lane * E + e;
            float sum = 0.0f;
            for (int w = 0; w < WARPS; ++w) sum = fmaf(s_o[w * head_dim + d], w_scale[w], sum);
            o_dst[d] = sum;
        }
    }
    tracer.finish();
}

template <bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_attn_decode_reduce(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    __half*      __restrict__ out,
    int n_heads,
    int head_dim,
    int num_splits,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    const int q_head = blockIdx.x;
    const int b      = blockIdx.y;
    const int d      = threadIdx.x;
    const size_t base = ((size_t)b * n_heads + q_head) * num_splits;

    if constexpr (EnablePDL) {
        pdl_grid_dependency_sync<EnablePDL>();
        tracer.mark_wait_done();
    }

    __shared__ float s_w[ATTN_MAX_SPLITS];
    if (d < 32) {
        float ls = (d < num_splits) ? split_l[base + d] : 0.0f;
        float ms = (ls > 0.0f) ? split_m[base + d] : -INFINITY;

        float m_all = ms;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m_all = fmaxf(m_all, __shfl_xor_sync(0xFFFFFFFFu, m_all, off));
        }
        float ws = (ls > 0.0f) ? __expf(ms - m_all) : 0.0f;
        float l_all = ls * ws;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            l_all += __shfl_xor_sync(0xFFFFFFFFu, l_all, off);
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        if (d < num_splits) s_w[d] = ws * inv_l;
    }
    __syncthreads();

    tracer.mark_compute_done();
    pdl_trigger_launch_completion<EnablePDL>();

    if (d < head_dim) {
        float o_val = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float w = s_w[s];
            if (w > 0.0f) {
                o_val = fmaf(split_o[(base + s) * head_dim + d], w, o_val);
            }
        }
        out[((size_t)b * n_heads + q_head) * head_dim + d] = __float2half(o_val);
    }
    tracer.finish();
}

inline void oracle_launch_attn_decode(
    const __half* q,
    const __half* k_cache,
    const __half* v_cache,
    __half* out,
    float* split_m,
    float* split_l,
    float* split_o,
    const int* d_pos,
    int batch,
    int max_seq,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    cudaStream_t stream) {
    const int gqa = n_heads / n_kv_heads;
    int num_splits = 1;

    if (head_dim == 128 && gqa >= 4) {
        const int q_groups  = (gqa + 3) / 4;
        const int blocks_xy = batch * n_kv_heads * q_groups;
        num_splits = (blocks_xy <= 8) ? 16 : ((blocks_xy <= 16) ? 8 : ((blocks_xy <= 32) ? 4 : ((blocks_xy <= 128) ? 2 : 1)));
        if (num_splits > ATTN_MAX_SPLITS) num_splits = ATTN_MAX_SPLITS;

        dim3 sp_grid(n_kv_heads * q_groups, batch, num_splits);
        dim3 sp_block(32, 4);
        oracle_attn_decode_gqa128<false><<<sp_grid, sp_block, 0, stream>>>(
            q, k_cache, v_cache, split_m, split_l, split_o, out, d_pos,
            max_seq, n_heads, n_kv_heads, num_splits, q_groups);
    } else {
        const int bh = batch * n_heads;
        num_splits = (bh <= 32) ? 8 : ((bh <= 64) ? 4 : ((bh <= 128) ? 2 : 1));
        if (num_splits > ATTN_MAX_SPLITS) num_splits = ATTN_MAX_SPLITS;

        dim3 sp_grid(n_heads, batch, num_splits);
        dim3 sp_block(32, 4);
        size_t smem = (8 + 4 * head_dim) * sizeof(float);
        oracle_attn_decode_split<false><<<sp_grid, sp_block, smem, stream>>>(
            q, k_cache, v_cache, split_m, split_l, split_o, d_pos,
            max_seq, n_heads, n_kv_heads, head_dim, num_splits);
    }

    if (num_splits > 1) {
        dim3 rd_grid(n_heads, batch);
        dim3 rd_block(head_dim);
        oracle_attn_decode_reduce<false><<<rd_grid, rd_block, 0, stream>>>(
            split_m, split_l, split_o, out, n_heads, head_dim, num_splits);
    }
}

// 8. Causal GQA Prefill Attention (regime pp2048)
template <bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_attn_prefill(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half*       __restrict__ out,
    int T,
    int max_seq,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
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

    if constexpr (EnablePDL) {
        pdl_grid_dependency_sync<EnablePDL>();
        tracer.mark_wait_done();
    }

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

    tracer.mark_compute_done();
    pdl_trigger_launch_completion<EnablePDL>();

    if (q_pos < T) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        __half* o_dst = out + (size_t)q_pos * q_dim + q_head * head_dim;
        for (int e = 0; e < E; ++e) {
            o_dst[lane + (e << 5)] = __float2half(o_reg[e] * inv_l);
        }
    }
    tracer.finish();
}

// 9. Fused SwiGLU
template <bool EnablePDL = false, bool EnableTrace = false>
__global__ void oracle_swiglu(
    const __half* __restrict__ gate_up,
    __half*       __restrict__ out,
    int M,
    int d_ff,
    PhaseTraceRecord* trace_out = nullptr) {
    CtaTracer<EnableTrace> tracer(trace_out);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * d_ff;
    if (idx < total) {
        int m = idx / d_ff;
        int i = idx - m * d_ff;

        if constexpr (EnablePDL) {
            pdl_grid_dependency_sync<EnablePDL>();
            tracer.mark_wait_done();
        }

        float g = __half2float(gate_up[(size_t)m * (2 * d_ff) + i]);
        float u = __half2float(gate_up[(size_t)m * (2 * d_ff) + d_ff + i]);
        float silu = g / (1.0f + expf(-g));
        tracer.mark_compute_done();
        pdl_trigger_launch_completion<EnablePDL>();
        out[idx] = __float2half(silu * u);
    }
    tracer.finish();
}

// 10. Device-side position stepper & Checksum sink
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
