#include "gguf_header.hpp"
#include "kernels.cuh"
#include "parity.cuh"

#if USE_CUBLASLT
#include <cublasLt.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                           \
    do {                                                                           \
        cudaError_t _err = (expr);                                                 \
        if (_err != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                         cudaGetErrorString(_err));                                \
            std::exit(2);                                                          \
        }                                                                          \
    } while (0)

#if USE_CUBLASLT
#define CUBLAS_CHECK(expr)                                                         \
    do {                                                                           \
        cublasStatus_t _st = (expr);                                               \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                        \
            std::fprintf(stderr, "cuBLASLt error %s:%d: status=%d\n",              \
                         __FILE__, __LINE__, static_cast<int>(_st));               \
            std::exit(2);                                                          \
        }                                                                          \
    } while (0)
#endif

enum class Regime { N1, N16, PP2048 };

struct CliOpts {
    std::string profile    = "qwen3-4b";
    std::string gguf_path  = "";
    QuantType   qtype      = QuantType::Q4_0;
    Regime      regime     = Regime::N1;
    int         batch      = -1;
    int         ctx        = 512;
    int         steps      = -1;
    int         prompt_len = 2048;
    int         warmup     = -1;
    double      peak_bw    = 0.0;
    bool        use_graph  = true;
    bool        sol_only   = false;
    bool        skip_sol   = false;
    bool        skip_parity = false;
    bool        inject_bug = false;
    std::string json_out   = "";
};

static inline size_t align256(size_t n) { return (n + 255ULL) & ~255ULL; }

struct StaticArena {
    uint8_t* base  = nullptr;
    size_t   cap   = 0;
    size_t   used  = 0;

    void allocate(size_t total_bytes) {
        cap = align256(total_bytes);
        CUDA_CHECK(cudaMalloc(&base, cap));
        used = 0;
    }

    template <typename T>
    T* take(size_t count) {
        size_t bytes = align256(count * sizeof(T));
        if (used + bytes > cap) {
            std::fprintf(stderr, "Arena overflow (%zu + %zu > %zu)\n", used, bytes, cap);
            std::exit(2);
        }
        T* ptr = reinterpret_cast<T*>(base + used);
        used += bytes;
        return ptr;
    }

    void free_all() {
        if (base) cudaFree(base);
        base = nullptr;
        cap = used = 0;
    }
};

struct LayerWeights {
    float*      gamma1 = nullptr;
    float*      gamma2 = nullptr;
    QuantMatrix w_qkv;
    QuantMatrix w_o;
    QuantMatrix w_gate_up;
    QuantMatrix w_down;
    __half*     k_cache = nullptr;
    __half*     v_cache = nullptr;
};

#if USE_CUBLASLT
struct LtPlan {
    cublasLtMatmulDesc_t   op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc  = nullptr;
    cublasLtMatrixLayout_t b_desc  = nullptr;
    cublasLtMatrixLayout_t c_desc  = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    bool valid = false;

    void init(cublasLtHandle_t h, int M, int N, int K, size_t ws_bytes) {
        destroy();
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        // Row-major Y[M,N] = X[M,K] @ W[N,K]^T  <=>  Col-major Y[N,M] = W[K,N]^T @ X[K,M]
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16F, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16F, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16F, N, M, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            h, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS && heur.workspaceSize <= ws_bytes) {
            algo = heur.algo;
            valid = true;
        }
    }

    void run(cublasLtHandle_t h, const __half* w_fp16, const __half* x_fp16,
             const __half* res_fp16, __half* y_fp16, void* ws, size_t ws_bytes, cudaStream_t stream) const {
        float alpha = 1.0f;
        float beta  = (res_fp16 != nullptr) ? 1.0f : 0.0f;
        const void* c_ptr = (res_fp16 != nullptr) ? static_cast<const void*>(res_fp16)
                                                  : static_cast<const void*>(y_fp16);
        CUBLAS_CHECK(cublasLtMatmul(
            h, op_desc, &alpha, w_fp16, a_desc, x_fp16, b_desc, &beta,
            c_ptr, c_desc, y_fp16, c_desc, &algo, ws, ws_bytes, stream));
    }

    void destroy() {
        if (a_desc)  cublasLtMatrixLayoutDestroy(a_desc);
        if (b_desc)  cublasLtMatrixLayoutDestroy(b_desc);
        if (c_desc)  cublasLtMatrixLayoutDestroy(c_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
        a_desc = b_desc = c_desc = nullptr;
        op_desc = nullptr;
        valid = false;
    }
};
#endif

struct Workspace {
    __half*  x        = nullptr;  // [M, d_model]
    __half*  h        = nullptr;  // [M, d_model]
    __half*  qkv      = nullptr;  // [M, qkv_dim]
    __half*  q_buf    = nullptr;  // [M, q_dim]
    __half*  attn_out = nullptr;  // [M, q_dim]
    __half*  gate_up  = nullptr;  // [M, 2 * d_ff]
    __half*  ffn_act  = nullptr;  // [M, d_ff]
    int8_t*  x_q8     = nullptr;  // [M, max_K]
    float*   x_scales = nullptr;  // [M, max_K / 32]
    int32_t* x_sums   = nullptr;  // [M, max_K / 32]
    __half*  dequant_w = nullptr; // [max_N * max_K] (pp2048 cuBLASLt only)
    void*    lt_ws    = nullptr;
    size_t   lt_ws_bytes = 0;
    float*   attn_split_m = nullptr;
    float*   attn_split_l = nullptr;
    float*   attn_split_o = nullptr;
    int*     d_pos    = nullptr;
    double*  d_chk    = nullptr;
    int*     d_bad    = nullptr;
#if USE_CUBLASLT
    cublasLtHandle_t lt_handle = nullptr;
    LtPlan plan_qkv, plan_o, plan_gu, plan_down;
#endif
};

// Streaming read-only memory ceiling benchmark (buffer > L2 cache, freed right after)
__global__ void oracle_init_q_bytes(uint32_t* dst, size_t n_words, uint32_t seed, bool is_q4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_words; i += stride) {
        uint32_t h = static_cast<uint32_t>(i) * 0x9E3779B9u ^ seed;
        h = (h ^ (h >> 16)) * 0x7FEB352Du;
        h = (h ^ (h >> 15)) * 0x846CA68Bu;
        h = h ^ (h >> 16);
        if (is_q4) {
            uint32_t w = 0;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                uint32_t nib = (h >> (4 * b)) & 0xFu;
                if (nib == 0u) nib = 8u;  // symétrique [-7..+7], moyenne nulle
                w |= (nib << (4 * b));
            }
            dst[i] = w;
        } else {
            uint32_t w = 0;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t v = (h >> (8 * b)) & 0xFFu;
                if (v == 0x80u) v = 0u;   // symétrique [-127..+127], moyenne nulle
                w |= (v << (8 * b));
            }
            dst[i] = w;
        }
    }
}

static double run_sol_memcpy_bench(cudaStream_t stream) {
    const size_t bytes  = 256ULL * 1024 * 1024;  // 256 MiB (> 128 MiB L2 of GB202)
    const size_t n_vec4 = bytes / sizeof(uint4);
    uint4* d_buf  = nullptr;
    float* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, bytes));
    CUDA_CHECK(cudaMalloc(&d_sink, 1024 * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_buf, 0x5A, bytes, stream));

    const int threads = 256;
    const int blocks  = 1024;
    for (int i = 0; i < 3; ++i) {
        oracle_sol_memcpy_read<<<blocks, threads, 0, stream>>>(d_buf, n_vec4, d_sink);
    }
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int iters = 20;
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) {
        oracle_sol_memcpy_read<<<blocks, threads, 0, stream>>>(d_buf, n_vec4, d_sink);
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_buf));
    CUDA_CHECK(cudaFree(d_sink));
    return (static_cast<double>(bytes) * iters) / (static_cast<double>(ms) * 1e6);
}

template <bool InjectBug>
static void dispatch_linear(
    const QuantMatrix& W,
    const __half* x,
    const __half* residual,
    __half* y,
    int M,
    Workspace& ws,
#if USE_CUBLASLT
    const LtPlan* lt_plan,
#endif
    cudaStream_t stream) {
    const int N = W.rows;
    const int K = W.cols;
    if (M == 1) {
        oracle_launch_gemv<InjectBug>(W, x, residual, y, stream);
        return;
    }

#if USE_CUBLASLT
    if (lt_plan != nullptr && lt_plan->valid && ws.dequant_w != nullptr) {
        size_t total_blks = (size_t)N * (K >> 5);
        int threads = 256;
        int blocks  = static_cast<int>((total_blks + threads - 1) / threads);
        if (W.qtype == QuantType::Q4_0) {
            oracle_dequant_gemm_q4<InjectBug><<<blocks, threads, 0, stream>>>(
                static_cast<const uint4*>(W.qs), W.scales, ws.dequant_w, total_blks);
        } else {
            oracle_dequant_gemm_q8<InjectBug><<<blocks, threads, 0, stream>>>(
                static_cast<const uint4*>(W.qs), W.scales, ws.dequant_w, total_blks);
        }
        lt_plan->run(ws.lt_handle, ws.dequant_w, x, residual, y, ws.lt_ws, ws.lt_ws_bytes, stream);
        return;
    }
#endif

    // Tiled dp4a GEMM path (n16 and pure-CUDA pp2048 fallback)
    const int nb = K >> 5;
    dim3 q_block(32, 4);
    dim3 q_grid((nb + 3) / 4, M);
    oracle_quantize_x_q8<<<q_grid, q_block, 0, stream>>>(x, ws.x_q8, ws.x_scales, ws.x_sums, M, K);

    dim3 g_block(32, 8);
    dim3 g_grid((N + 7) / 8, (M + 15) / 16);
    const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(ws.x_q8);
    if (W.qtype == QuantType::Q4_0) {
        oracle_gemm_q4<InjectBug><<<g_grid, g_block, 0, stream>>>(
            static_cast<const uint4*>(W.qs), W.scales, xq_i32, ws.x_scales, ws.x_sums,
            residual, y, M, N, K);
    } else {
        oracle_gemm_q8<InjectBug><<<g_grid, g_block, 0, stream>>>(
            static_cast<const uint4*>(W.qs), W.scales, xq_i32, ws.x_scales, ws.x_sums,
            residual, y, M, N, K);
    }
}

template <bool InjectBug>
static void launch_layer(
    const ModelConfig& cfg,
    const LayerWeights& lw,
    Workspace& ws,
    int batch,
    int T_step,
    int max_seq,
    bool is_prefill,
    cudaStream_t stream) {
    const int M = batch * T_step;

    // 1. Pre-attention RMSNorm
    oracle_rmsnorm<<<M, 256, 0, stream>>>(ws.x, lw.gamma1, ws.h, cfg.d_model, cfg.rms_eps);

    // 2. QKV projection
    dispatch_linear<InjectBug>(lw.w_qkv, ws.h, nullptr, ws.qkv, M, ws,
#if USE_CUBLASLT
        is_prefill ? &ws.plan_qkv : nullptr,
#endif
        stream);

    // 3. Split-half NeoX RoPE + KV-cache update
    dim3 rope_grid(cfg.n_heads + cfg.n_kv_heads, M);
    dim3 rope_block(cfg.head_dim >> 1);
    oracle_rope_kv_cache<<<rope_grid, rope_block, 0, stream>>>(
        ws.qkv, ws.q_buf, lw.k_cache, lw.v_cache,
        is_prefill ? nullptr : ws.d_pos,
        batch, T_step, max_seq, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta);

    // 4. GQA Attention
    if (!is_prefill) {
        oracle_launch_attn_decode(
            ws.q_buf, lw.k_cache, lw.v_cache, ws.attn_out,
            ws.attn_split_m, ws.attn_split_l, ws.attn_split_o, ws.d_pos,
            batch, max_seq, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, stream);
    } else {
        dim3 attn_grid(cfg.n_heads, (T_step + 3) / 4);
        dim3 attn_block(32, 4);
        size_t smem = 2 * 16 * cfg.head_dim * sizeof(__half);
        oracle_attn_prefill<<<attn_grid, attn_block, smem, stream>>>(
            ws.q_buf, lw.k_cache, lw.v_cache, ws.attn_out,
            T_step, max_seq, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
    }

    // 5. Output projection + fused residual
    dispatch_linear<InjectBug>(lw.w_o, ws.attn_out, ws.x, ws.x, M, ws,
#if USE_CUBLASLT
        is_prefill ? &ws.plan_o : nullptr,
#endif
        stream);

    // 6. Post-attention RMSNorm
    oracle_rmsnorm<<<M, 256, 0, stream>>>(ws.x, lw.gamma2, ws.h, cfg.d_model, cfg.rms_eps);

    // 7. Fused gate + up projection + SwiGLU
    dispatch_linear<InjectBug>(lw.w_gate_up, ws.h, nullptr, ws.gate_up, M, ws,
#if USE_CUBLASLT
        is_prefill ? &ws.plan_gu : nullptr,
#endif
        stream);

    int total_ff = M * cfg.d_ff;
    oracle_swiglu<<<(total_ff + 255) / 256, 256, 0, stream>>>(ws.gate_up, ws.ffn_act, M, cfg.d_ff);

    // 8. Down projection + fused residual
    dispatch_linear<InjectBug>(lw.w_down, ws.ffn_act, ws.x, ws.x, M, ws,
#if USE_CUBLASLT
        is_prefill ? &ws.plan_down : nullptr,
#endif
        stream);
}

static ParityResult run_parity_gate(
    const ModelConfig& cfg,
    QuantType qtype,
    Regime regime,
    int batch,
    bool inject_bug,
    cudaStream_t stream) {
    const bool is_prefill = (regime == Regime::PP2048);
    const int p_batch   = is_prefill ? 1 : std::min(batch, 4);
    const int p_T       = is_prefill ? 16 : 1;
    const int p_basepos = is_prefill ? 0 : 16;  // pre-fill 16 KV tokens so GQA softmax is non-trivial
    const int p_max_seq = p_basepos + p_T + 4;
    const int M         = p_batch * p_T;
    const int d         = cfg.d_model;
    const int q_dim     = cfg.q_dim();
    const int kv_dim    = cfg.kv_dim();
    const int qkv_dim   = cfg.qkv_dim();

    DetRng rng(0xC0FFEE123456789ULL);
    auto make_vec = [&](size_t n, float bound) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rng.uniform(bound);
        return v;
    };

    const float s3 = 1.7320508f;
    auto x_in      = make_vec((size_t)M * d, 1.0f);
    auto gamma1    = make_vec(d, 0.25f);
    auto gamma2    = make_vec(d, 0.25f);
    for (int i = 0; i < d; ++i) { gamma1[i] += 1.0f; gamma2[i] += 1.0f; }

    auto w_qkv_f = make_vec((size_t)qkv_dim * d,       s3 / std::sqrt(static_cast<float>(d)));
    auto w_o_f   = make_vec((size_t)d * q_dim,         s3 / std::sqrt(static_cast<float>(q_dim)));
    auto w_gu_f  = make_vec((size_t)2 * cfg.d_ff * d,  s3 / std::sqrt(static_cast<float>(d)));
    auto w_dn_f  = make_vec((size_t)d * cfg.d_ff,      s3 / std::sqrt(static_cast<float>(cfg.d_ff)));

    size_t kv_elems = (size_t)p_batch * cfg.n_kv_heads * p_max_seq * cfg.head_dim;
    auto k_init = make_vec(kv_elems, 0.5f);
    auto v_init = make_vec(kv_elems, 0.5f);

    // 1. CPU FP32 reference
    auto quant_and_deq = [&](const std::vector<float>& wf, int rows, int cols,
                             std::vector<uint8_t>& h_qs, std::vector<__half>& h_sc) {
        quantize_matrix_host(wf, rows, cols, qtype, h_qs, h_sc);
        return dequantize_matrix_host(h_qs, h_sc, rows, cols, qtype);
    };
    std::vector<uint8_t> qs_qkv, qs_o, qs_gu, qs_dn;
    std::vector<__half>  sc_qkv, sc_o, sc_gu, sc_dn;
    auto w_qkv_ref = quant_and_deq(w_qkv_f, qkv_dim,      d,        qs_qkv, sc_qkv);
    auto w_o_ref   = quant_and_deq(w_o_f,   d,            q_dim,    qs_o,   sc_o);
    auto w_gu_ref  = quant_and_deq(w_gu_f,  2 * cfg.d_ff, d,        qs_gu,  sc_gu);
    auto w_dn_ref  = quant_and_deq(w_dn_f,  d,            cfg.d_ff, qs_dn,  sc_dn);

    auto ref_out = cpu_reference_layer(
        cfg, p_batch, p_T, p_basepos, p_max_seq,
        x_in, gamma1, gamma2, w_qkv_ref, w_o_ref, w_gu_ref, w_dn_ref, k_init, v_init);

    auto upload_qmat = [&](const std::vector<uint8_t>& h_qs, const std::vector<__half>& h_sc,
                           int rows, int cols, StaticArena& arena) -> QuantMatrix {
        QuantMatrix qm{};
        qm.rows = rows; qm.cols = cols; qm.qtype = qtype;
        qm.qs     = arena.take<uint8_t>(h_qs.size());
        qm.scales = arena.take<__half>(h_sc.size());
        CUDA_CHECK(cudaMemcpyAsync(qm.qs, h_qs.data(), h_qs.size(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(qm.scales, h_sc.data(), h_sc.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));
        return qm;
    };

    const int max_K = std::max({d, q_dim, cfg.d_ff});
    const size_t max_w_elems = std::max({
        (size_t)qkv_dim * d, (size_t)d * q_dim, (size_t)2 * cfg.d_ff * d, (size_t)d * cfg.d_ff});

    size_t need = 64ULL * 1024 * 1024
        + quant_bytes_per_block(qtype) * ((size_t)qkv_dim * d + (size_t)d * q_dim
          + (size_t)2 * cfg.d_ff * d + (size_t)d * cfg.d_ff) / QK_BLK
        + 2 * kv_elems * sizeof(__half)
        + (is_prefill ? max_w_elems * sizeof(__half) : 0ULL);

    StaticArena arena;
    arena.allocate(need);

    LayerWeights lw{};
    lw.gamma1    = arena.take<float>(d);
    lw.gamma2    = arena.take<float>(d);
    lw.w_qkv     = upload_qmat(qs_qkv, sc_qkv, qkv_dim, d, arena);
    lw.w_o       = upload_qmat(qs_o,   sc_o,   d, q_dim, arena);
    lw.w_gate_up = upload_qmat(qs_gu,  sc_gu,  2 * cfg.d_ff, d, arena);
    lw.w_down    = upload_qmat(qs_dn,  sc_dn,  d, cfg.d_ff, arena);
    lw.k_cache   = arena.take<__half>(kv_elems);
    lw.v_cache   = arena.take<__half>(kv_elems);

    Workspace ws{};
    ws.x        = arena.take<__half>((size_t)M * d);
    ws.h        = arena.take<__half>((size_t)M * d);
    ws.qkv      = arena.take<__half>((size_t)M * qkv_dim);
    ws.q_buf    = arena.take<__half>((size_t)M * q_dim);
    ws.attn_out = arena.take<__half>((size_t)M * q_dim);
    ws.gate_up  = arena.take<__half>((size_t)M * 2 * cfg.d_ff);
    ws.ffn_act  = arena.take<__half>((size_t)M * cfg.d_ff);
    ws.x_q8     = arena.take<int8_t>((size_t)M * max_K);
    ws.x_scales = arena.take<float>((size_t)M * (max_K / QK_BLK));
    ws.x_sums   = arena.take<int32_t>((size_t)M * (max_K / QK_BLK));
    {
        size_t sp_n = (size_t)p_batch * cfg.n_heads * ATTN_MAX_SPLITS;
        ws.attn_split_m = arena.take<float>(sp_n);
        ws.attn_split_l = arena.take<float>(sp_n);
        ws.attn_split_o = arena.take<float>(sp_n * cfg.head_dim);
    }
    ws.d_pos    = arena.take<int>(1);

#if USE_CUBLASLT
    if (is_prefill) {
        ws.dequant_w   = arena.take<__half>(max_w_elems);
        ws.lt_ws_bytes = 16ULL * 1024 * 1024;
        ws.lt_ws       = arena.take<uint8_t>(ws.lt_ws_bytes);
        CUBLAS_CHECK(cublasLtCreate(&ws.lt_handle));
        ws.plan_qkv.init(ws.lt_handle, M, qkv_dim, d, ws.lt_ws_bytes);
        ws.plan_o.init(ws.lt_handle, M, d, q_dim, ws.lt_ws_bytes);
        ws.plan_gu.init(ws.lt_handle, M, 2 * cfg.d_ff, d, ws.lt_ws_bytes);
        ws.plan_down.init(ws.lt_handle, M, d, cfg.d_ff, ws.lt_ws_bytes);
    }
#endif

    std::vector<__half> x_h(M * d), k_h(kv_elems), v_h(kv_elems);
    for (size_t i = 0; i < x_in.size(); ++i) x_h[i] = __float2half(x_in[i]);
    for (size_t i = 0; i < kv_elems; ++i) {
        k_h[i] = __float2half(k_init[i]);
        v_h[i] = __float2half(v_init[i]);
    }
    CUDA_CHECK(cudaMemcpyAsync(lw.gamma1, gamma1.data(), d * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(lw.gamma2, gamma2.data(), d * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.x, x_h.data(), x_h.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(lw.k_cache, k_h.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(lw.v_cache, v_h.data(), kv_elems * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.d_pos, &p_basepos, sizeof(int), cudaMemcpyHostToDevice, stream));

    if (inject_bug) {
        launch_layer<true>(cfg, lw, ws, p_batch, p_T, p_max_seq, is_prefill, stream);
    } else {
        launch_layer<false>(cfg, lw, ws, p_batch, p_T, p_max_seq, is_prefill, stream);
    }

    std::vector<__half> gpu_out(M * d);
    CUDA_CHECK(cudaMemcpyAsync(gpu_out.data(), ws.x, gpu_out.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

#if USE_CUBLASLT
    if (is_prefill) {
        ws.plan_qkv.destroy(); ws.plan_o.destroy();
        ws.plan_gu.destroy();  ws.plan_down.destroy();
        cublasLtDestroy(ws.lt_handle);
    }
#endif
    arena.free_all();
    return compare_parity(ref_out, gpu_out, qtype);
}

static void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --profile <qwen3-4b|qwen3-8b|qwen3-32b>  Built-in model profile (default: qwen3-4b)\n"
        "  --gguf <path>                            Load dimensions from GGUF header\n"
        "  --quant <q4_0|q8_0>                      Weight quantization (default: q4_0)\n"
        "  --regime <n1|n16|pp2048>                 Benchmark regime (default: n1)\n"
        "  --batch <N>                              Override batch size\n"
        "  --ctx <N>                                Decode KV context length (default: 512)\n"
        "  --steps <N>                              Decode steps or prefill repeats\n"
        "  --prompt-len <N>                         Prefill prompt length (default: 2048)\n"
        "  --warmup <N>                             Warmup iterations\n"
        "  --peak-bw-gbs <float>                    Datasheet memory bandwidth (GB/s)\n"
        "  --no-graph                               Disable CUDA Graph capture\n"
        "  --sol-memcpy                             Run streaming memory benchmark only\n"
        "  --skip-sol                               Skip startup streaming memory benchmark\n"
        "  --skip-parity                            Skip parity gate (for ncu profiling)\n"
        "  --inject-bug                             Corrupt dequantization (negative test)\n"
        "  --json-out <path>                        Write structured JSON report\n",
        prog);
}

static CliOpts parse_cli(int argc, char** argv) {
    CliOpts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); std::exit(0); }
        else if (a == "--profile")     o.profile = need_val();
        else if (a == "--gguf")        o.gguf_path = need_val();
        else if (a == "--quant") {
            std::string q = need_val();
            if (q == "q4_0")      o.qtype = QuantType::Q4_0;
            else if (q == "q8_0") o.qtype = QuantType::Q8_0;
            else { std::fprintf(stderr, "Unsupported --quant %s\n", q.c_str()); std::exit(1); }
        } else if (a == "--regime") {
            std::string r = need_val();
            if (r == "n1")          o.regime = Regime::N1;
            else if (r == "n16")    o.regime = Regime::N16;
            else if (r == "pp2048") o.regime = Regime::PP2048;
            else { std::fprintf(stderr, "Unsupported --regime %s\n", r.c_str()); std::exit(1); }
        } else if (a == "--batch")       o.batch = std::atoi(need_val().c_str());
        else if (a == "--ctx")           o.ctx = std::atoi(need_val().c_str());
        else if (a == "--steps")         o.steps = std::atoi(need_val().c_str());
        else if (a == "--prompt-len")    o.prompt_len = std::atoi(need_val().c_str());
        else if (a == "--warmup")        o.warmup = std::atoi(need_val().c_str());
        else if (a == "--peak-bw-gbs")   o.peak_bw = std::atof(need_val().c_str());
        else if (a == "--no-graph")      o.use_graph = false;
        else if (a == "--sol-memcpy")    o.sol_only = true;
        else if (a == "--skip-sol")      o.skip_sol = true;
        else if (a == "--skip-parity")   o.skip_parity = true;
        else if (a == "--inject-bug")    o.inject_bug = true;
        else if (a == "--json-out")      o.json_out = need_val();
        else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); std::exit(1); }
    }
    if (o.batch <= 0)  o.batch = (o.regime == Regime::N16) ? 16 : 1;
    if (o.steps <= 0)  o.steps = (o.regime == Regime::PP2048) ? 8 : 256;
    if (o.warmup < 0)  o.warmup = (o.regime == Regime::PP2048) ? std::min(3, o.steps)
                                                               : std::min(16, o.steps);
    return o;
}

int main(int argc, char** argv) {
    CliOpts opts = parse_cli(argc, argv);

    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    char arch_str[16];
    std::snprintf(arch_str, sizeof(arch_str), "sm_%d%d", prop.major, prop.minor);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // 1. Streaming memory ceiling micro-benchmark
    double sol_memcpy_gbs = 0.0;
    if (!opts.skip_sol || opts.sol_only) {
        sol_memcpy_gbs = run_sol_memcpy_bench(stream);
    }
    if (opts.sol_only) {
        std::printf("METRIC_ARCH:            %s (%s)\n", arch_str, prop.name);
        std::printf("METRIC_SOL_MEMCPY_GBS:  %.2f\n", sol_memcpy_gbs);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }

    // 2. Load model dimensions (profile or GGUF header)
    ModelConfig cfg{};
    if (!opts.gguf_path.empty()) {
        cfg = load_gguf_header(opts.gguf_path);
    } else if (!load_builtin_profile(opts.profile, cfg)) {
        std::fprintf(stderr, "Unknown profile: %s\n", opts.profile.c_str());
        return 1;
    }

    const char* quant_str  = (opts.qtype == QuantType::Q4_0) ? "q4_0" : "q8_0";
    const char* regime_str = (opts.regime == Regime::N1) ? "n1"
                           : (opts.regime == Regime::N16) ? "n16" : "pp2048";

    // 3. Mandatory numerical parity gate (anti-reward-hacking)
    ParityResult parity{};
    parity.pass = true;
    if (!opts.skip_parity) {
        parity = run_parity_gate(cfg, opts.qtype, opts.regime, opts.batch, opts.inject_bug, stream);
        if (!parity.pass) {
            std::printf("METRIC_ARCH:            %s (%s)\n", arch_str, prop.name);
            std::printf("METRIC_PARITY:          FAIL (cos=%.6f, max_abs_diff=%.6f, nonfinite=%d)\n",
                        parity.cosine, parity.max_abs_diff, parity.has_nonfinite ? 1 : 0);
            CUDA_CHECK(cudaStreamDestroy(stream));
            return 3;
        }
    }

    // 4. Static arena allocation for full L-layer Transformer (128B aligned, zero dynamic alloc)
    const bool is_prefill = (opts.regime == Regime::PP2048);
    const int  T_step     = is_prefill ? opts.prompt_len : 1;
    const int  M          = opts.batch * T_step;
    const int  max_seq    = is_prefill ? opts.prompt_len : (opts.ctx + opts.steps);
    const int  d          = cfg.d_model;
    const int  q_dim      = cfg.q_dim();
    const int  kv_dim     = cfg.kv_dim();
    const int  qkv_dim    = cfg.qkv_dim();
    const int  max_K      = std::max({d, q_dim, cfg.d_ff});

    const size_t n_blk_qkv  = (size_t)qkv_dim * (d / QK_BLK);
    const size_t n_blk_o    = (size_t)d * (q_dim / QK_BLK);
    const size_t n_blk_gu   = (size_t)2 * cfg.d_ff * (d / QK_BLK);
    const size_t n_blk_down = (size_t)d * (cfg.d_ff / QK_BLK);
    const size_t blks_layer = n_blk_qkv + n_blk_o + n_blk_gu + n_blk_down;

    const size_t kv_elems_layer = (size_t)opts.batch * cfg.n_kv_heads * max_seq * cfg.head_dim;
    const size_t max_w_elems    = std::max({
        (size_t)qkv_dim * d, (size_t)d * q_dim, (size_t)2 * cfg.d_ff * d, (size_t)d * cfg.d_ff});

    auto qmat_arena_bytes = [&](size_t nb) {
        return align256(quant_qs_bytes(opts.qtype, nb)) + align256(nb * sizeof(__half));
    };
    const size_t layer_arena_bytes =
        2 * align256(d * sizeof(float))
        + qmat_arena_bytes(n_blk_qkv) + qmat_arena_bytes(n_blk_o)
        + qmat_arena_bytes(n_blk_gu)  + qmat_arena_bytes(n_blk_down)
        + 2 * align256(kv_elems_layer * sizeof(__half));

    size_t ws_arena_bytes =
        2 * align256((size_t)M * d * sizeof(__half))
        + align256((size_t)M * qkv_dim * sizeof(__half))
        + 2 * align256((size_t)M * q_dim * sizeof(__half))
        + align256((size_t)M * 2 * cfg.d_ff * sizeof(__half))
        + align256((size_t)M * cfg.d_ff * sizeof(__half))
        + align256((size_t)M * max_K * sizeof(int8_t))
        + align256((size_t)M * (max_K / QK_BLK) * sizeof(float))
        + align256((size_t)M * (max_K / QK_BLK) * sizeof(int32_t))
        + 2 * align256((size_t)opts.batch * cfg.n_heads * ATTN_MAX_SPLITS * sizeof(float))
        + align256((size_t)opts.batch * cfg.n_heads * ATTN_MAX_SPLITS * cfg.head_dim * sizeof(float))
        + 3 * 256ULL;

#if USE_CUBLASLT
    const size_t lt_ws_bytes = 32ULL * 1024 * 1024;
    if (is_prefill) {
        ws_arena_bytes += align256(max_w_elems * sizeof(__half)) + align256(lt_ws_bytes);
    }
#endif

    StaticArena arena;
    arena.allocate(cfg.n_layers * layer_arena_bytes + ws_arena_bytes + 4096ULL);
    CUDA_CHECK(cudaMemsetAsync(arena.base, 0, arena.cap, stream));

    std::vector<LayerWeights> layers(cfg.n_layers);
    uint32_t init_seed = 0x12345678u;
    auto alloc_qmat = [&](int rows, int cols) -> QuantMatrix {
        size_t nb = (size_t)rows * (cols / QK_BLK);
        size_t qs_bytes = quant_qs_bytes(opts.qtype, nb);
        QuantMatrix qm{};
        qm.rows = rows; qm.cols = cols; qm.qtype = opts.qtype;
        qm.qs     = arena.take<uint8_t>(qs_bytes);
        qm.scales = arena.take<__half>(nb);
        size_t n_words = qs_bytes / sizeof(uint32_t);
        int blocks = static_cast<int>(std::min<size_t>((n_words + 255) / 256, 4096));
        oracle_init_q_bytes<<<blocks, 256, 0, stream>>>(
            static_cast<uint32_t*>(qm.qs), n_words, init_seed, opts.qtype == QuantType::Q4_0);
        init_seed += 0x9E3779B9u;
        return qm;
    };

    std::vector<float> h_gamma(d, 1.0f);
    const size_t max_nb = std::max({n_blk_qkv, n_blk_o, n_blk_gu, n_blk_down});
    float base_scale = ((opts.qtype == QuantType::Q4_0) ? 0.09f : 0.005f) / std::sqrt(static_cast<float>(d));
    std::vector<__half> h_scales(max_nb, __float2half(base_scale));

    for (int l = 0; l < cfg.n_layers; ++l) {
        auto& lw = layers[l];
        lw.gamma1    = arena.take<float>(d);
        lw.gamma2    = arena.take<float>(d);
        lw.w_qkv     = alloc_qmat(qkv_dim, d);
        lw.w_o       = alloc_qmat(d, q_dim);
        lw.w_gate_up = alloc_qmat(2 * cfg.d_ff, d);
        lw.w_down    = alloc_qmat(d, cfg.d_ff);
        lw.k_cache   = arena.take<__half>(kv_elems_layer);
        lw.v_cache   = arena.take<__half>(kv_elems_layer);

        CUDA_CHECK(cudaMemcpyAsync(lw.gamma1, h_gamma.data(), d * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(lw.gamma2, h_gamma.data(), d * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(lw.w_qkv.scales,     h_scales.data(), n_blk_qkv  * sizeof(__half), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(lw.w_o.scales,       h_scales.data(), n_blk_o    * sizeof(__half), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(lw.w_gate_up.scales, h_scales.data(), n_blk_gu   * sizeof(__half), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(lw.w_down.scales,    h_scales.data(), n_blk_down * sizeof(__half), cudaMemcpyHostToDevice, stream));
    }

    Workspace ws{};
    ws.x        = arena.take<__half>((size_t)M * d);
    ws.h        = arena.take<__half>((size_t)M * d);
    ws.qkv      = arena.take<__half>((size_t)M * qkv_dim);
    ws.q_buf    = arena.take<__half>((size_t)M * q_dim);
    ws.attn_out = arena.take<__half>((size_t)M * q_dim);
    ws.gate_up  = arena.take<__half>((size_t)M * 2 * cfg.d_ff);
    ws.ffn_act  = arena.take<__half>((size_t)M * cfg.d_ff);
    ws.x_q8     = arena.take<int8_t>((size_t)M * max_K);
    ws.x_scales = arena.take<float>((size_t)M * (max_K / QK_BLK));
    ws.x_sums   = arena.take<int32_t>((size_t)M * (max_K / QK_BLK));
    {
        size_t sp_n = (size_t)opts.batch * cfg.n_heads * ATTN_MAX_SPLITS;
        ws.attn_split_m = arena.take<float>(sp_n);
        ws.attn_split_l = arena.take<float>(sp_n);
        ws.attn_split_o = arena.take<float>(sp_n * cfg.head_dim);
    }
    ws.d_pos    = arena.take<int>(1);
    ws.d_chk    = arena.take<double>(1);
    ws.d_bad    = arena.take<int>(1);

#if USE_CUBLASLT
    if (is_prefill) {
        ws.dequant_w   = arena.take<__half>(max_w_elems);
        ws.lt_ws_bytes = lt_ws_bytes;
        ws.lt_ws       = arena.take<uint8_t>(lt_ws_bytes);
        CUBLAS_CHECK(cublasLtCreate(&ws.lt_handle));
        ws.plan_qkv.init(ws.lt_handle, M, qkv_dim, d, lt_ws_bytes);
        ws.plan_o.init(ws.lt_handle, M, d, q_dim, lt_ws_bytes);
        ws.plan_gu.init(ws.lt_handle, M, 2 * cfg.d_ff, d, lt_ws_bytes);
        ws.plan_down.init(ws.lt_handle, M, d, cfg.d_ff, lt_ws_bytes);
    }
#endif

    // Initialize input activation x with small bounded values
    DetRng x_rng(0xABCDEF0123456789ULL);
    std::vector<__half> h_x((size_t)M * d);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2half(x_rng.uniform(0.5f));
    CUDA_CHECK(cudaMemcpyAsync(ws.x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));
    int init_pos = is_prefill ? 0 : opts.ctx;
    CUDA_CHECK(cudaMemcpyAsync(ws.d_pos, &init_pos, sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto run_full_pass = [&]() {
        for (int l = 0; l < cfg.n_layers; ++l) {
            launch_layer<false>(cfg, layers[l], ws, opts.batch, T_step, max_seq, is_prefill, stream);
        }
        if (!is_prefill) {
            oracle_step_pos<<<1, 1, 0, stream>>>(ws.d_pos, opts.ctx, opts.steps);
        }
    };

    // 5. Capture full L-layer pass in a CUDA Graph (unless --no-graph)
    cudaGraph_t     graph      = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (opts.use_graph) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        run_full_pass();
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
    }

    // Warmup
    for (int i = 0; i < opts.warmup; ++i) {
        if (opts.use_graph) CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        else run_full_pass();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Reset d_pos before timed window so decode traverses ctx..ctx+steps-1 deterministically
    CUDA_CHECK(cudaMemcpyAsync(ws.d_pos, &init_pos, sizeof(int), cudaMemcpyHostToDevice, stream));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int s = 0; s < opts.steps; ++s) {
        if (opts.use_graph) CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        else run_full_pass();
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev0, ev1));

    // 6. Lightweight checksum consumption lock (anti dead-code elimination)
    double checksum = 0.0;
    int bad_flag = 0;
    oracle_checksum<<<1, 256, 0, stream>>>(ws.x, (size_t)M * d, ws.d_chk, ws.d_bad);
    CUDA_CHECK(cudaMemcpyAsync(&checksum, ws.d_chk, sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&bad_flag, ws.d_bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (bad_flag != 0) {
        std::fprintf(stderr, "ERROR: non-finite values detected in final activation checksum!\n");
        return 4;
    }

    // 7. Exact physical byte accounting & metrics
    const double elapsed_s = static_cast<double>(elapsed_ms) * 1e-3;
    const double weight_bytes_all =
        static_cast<double>(cfg.n_layers) * (
            static_cast<double>(blks_layer) * quant_bytes_per_block(opts.qtype)
            + 2.0 * d * sizeof(float));

    double bytes_per_pass = weight_bytes_all;
    double tokens_per_pass = 1.0;
    if (!is_prefill) {
        double mean_kv_len = static_cast<double>(opts.ctx) + 0.5 * static_cast<double>(opts.steps + 1);
        double kv_bytes = static_cast<double>(cfg.n_layers) * opts.batch
                        * (mean_kv_len + 1.0) * 2.0 * kv_dim * sizeof(__half);
        bytes_per_pass += kv_bytes;
        tokens_per_pass = static_cast<double>(opts.batch);
    } else {
        double kv_write = static_cast<double>(cfg.n_layers) * opts.prompt_len * 2.0 * kv_dim * sizeof(__half);
        bytes_per_pass += kv_write;
        tokens_per_pass = static_cast<double>(opts.prompt_len);
    }

    const double total_tokens    = tokens_per_pass * opts.steps;
    const double tok_s           = total_tokens / elapsed_s;
    const double ms_per_tok      = (elapsed_ms) / total_tokens;
    const double bytes_per_tok   = bytes_per_pass / tokens_per_pass;
    const double eff_bw_gbs      = (bytes_per_pass * opts.steps / elapsed_s) / 1e9;
    const double ref_bw_gbs      = (opts.peak_bw > 0.0) ? opts.peak_bw : sol_memcpy_gbs;
    const double mbu_pct         = (ref_bw_gbs > 0.0) ? (100.0 * eff_bw_gbs / ref_bw_gbs) : 0.0;
    const double vs_memcpy_pct   = (sol_memcpy_gbs > 0.0) ? (100.0 * eff_bw_gbs / sol_memcpy_gbs) : 0.0;
    const double vram_mb         = static_cast<double>(arena.used) / (1024.0 * 1024.0);

    // Structured stdout block for infer-gpu / autoresearch
    std::printf("METRIC_ARCH:            %s (%s)\n", arch_str, prop.name);
    std::printf("METRIC_MODEL:           %s (L=%d, d=%d, h=%d/%d, hd=%d, ff=%d, quant=%s)\n",
                cfg.name.c_str(), cfg.n_layers, d, cfg.n_heads, cfg.n_kv_heads,
                cfg.head_dim, cfg.d_ff, quant_str);
    if (opts.skip_parity) {
        std::printf("METRIC_PARITY:          SKIPPED\n");
    } else {
        std::printf("METRIC_PARITY:          PASS (cos=%.6f, max_abs_diff=%.6f)\n",
                    parity.cosine, parity.max_abs_diff);
    }
    std::printf("METRIC_SOL_MEMCPY_GBS:  %.2f\n", sol_memcpy_gbs);
    std::printf("METRIC_REGIME:          %s (batch=%d, ctx=%d, steps=%d, graph=%s)\n",
                regime_str, opts.batch, is_prefill ? opts.prompt_len : opts.ctx,
                opts.steps, opts.use_graph ? "on" : "off");
    std::printf("METRIC_TOK_S:           %.2f\n", tok_s);
    std::printf("METRIC_MS_PER_TOKEN:    %.4f\n", ms_per_tok);
    std::printf("METRIC_BYTES_PER_TOKEN: %.0f\n", bytes_per_tok);
    std::printf("METRIC_EFF_BW_GBS:      %.2f\n", eff_bw_gbs);
    std::printf("METRIC_MBU_PCT:         %.2f (ref=%s, vs_memcpy=%.2f%%)\n",
                mbu_pct, (opts.peak_bw > 0.0) ? "peak_bw" : "sol_memcpy", vs_memcpy_pct);
    std::printf("METRIC_VRAM_MB:         %.1f\n", vram_mb);
    std::printf("METRIC_CHECKSUM:        %.6f\n", checksum);

    if (!opts.json_out.empty()) {
        std::ofstream jf(opts.json_out);
        if (!jf) {
            std::fprintf(stderr, "Cannot write JSON output: %s\n", opts.json_out.c_str());
            return 2;
        }
        jf << "{\n"
           << "  \"arch\": \"" << arch_str << "\",\n"
           << "  \"gpu_name\": \"" << prop.name << "\",\n"
           << "  \"model\": \"" << cfg.name << "\",\n"
           << "  \"quant\": \"" << quant_str << "\",\n"
           << "  \"regime\": \"" << regime_str << "\",\n"
           << "  \"batch\": " << opts.batch << ",\n"
           << "  \"ctx\": " << (is_prefill ? opts.prompt_len : opts.ctx) << ",\n"
           << "  \"steps\": " << opts.steps << ",\n"
           << "  \"cuda_graph\": " << (opts.use_graph ? "true" : "false") << ",\n"
           << "  \"parity_status\": \"" << (opts.skip_parity ? "SKIPPED" : "PASS") << "\",\n"
           << "  \"parity_cos\": " << parity.cosine << ",\n"
           << "  \"parity_max_abs_diff\": " << parity.max_abs_diff << ",\n"
           << "  \"peak_bw_gbs\": " << opts.peak_bw << ",\n"
           << "  \"sol_memcpy_gbs\": " << sol_memcpy_gbs << ",\n"
           << "  \"tok_s\": " << tok_s << ",\n"
           << "  \"ms_per_token\": " << ms_per_tok << ",\n"
           << "  \"bytes_per_token\": " << bytes_per_tok << ",\n"
           << "  \"eff_bw_gbs\": " << eff_bw_gbs << ",\n"
           << "  \"mbu_pct\": " << mbu_pct << ",\n"
           << "  \"eff_vs_memcpy_pct\": " << vs_memcpy_pct << ",\n"
           << "  \"vram_mb\": " << vram_mb << ",\n"
           << "  \"checksum\": " << checksum << "\n"
           << "}\n";
    }

    // Cleanup
    if (graph_exec) CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    if (graph)      CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
#if USE_CUBLASLT
    if (is_prefill) {
        ws.plan_qkv.destroy(); ws.plan_o.destroy();
        ws.plan_gu.destroy();  ws.plan_down.destroy();
        cublasLtDestroy(ws.lt_handle);
    }
#endif
    arena.free_all();
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
