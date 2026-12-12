#pragma once

#include "gguf_header.hpp"
#include "kernels.cuh"

#if USE_CUBLASLT
#include <cublasLt.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifndef CUDA_CHECK
#define CUDA_CHECK(expr)                                                           \
    do {                                                                           \
        cudaError_t _err = (expr);                                                 \
        if (_err != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                         cudaGetErrorString(_err));                                \
            std::exit(2);                                                          \
        }                                                                          \
    } while (0)
#endif

#if USE_CUBLASLT
#ifndef CUBLAS_CHECK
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
#endif

enum class GraphMode { Capture, Explicit };

struct GraphOptions {
    GraphMode   mode        = GraphMode::Capture;
    bool        pdl_request = false;
    bool        pdl_active  = false;
    bool        multistream = false;
    std::string pdl_reason  = "";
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

// Resolve runtime & compile-time PDL support (Blackwell/Hopper SM >= 9.0 + CUDA >= 12.3).
inline void resolve_graph_options(const cudaDeviceProp& prop, bool use_graph, GraphOptions& gopts) {
    gopts.pdl_active = false;
    gopts.pdl_reason.clear();

    if (!use_graph || gopts.mode != GraphMode::Explicit) {
        if (gopts.pdl_request) gopts.pdl_reason = "requires_explicit";
        gopts.multistream = false;
        return;
    }

    if (!gopts.pdl_request) {
        return;
    }

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12030)
    cudaFuncAttributes attr{};
    cudaError_t attr_err = cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(oracle_rmsnorm<true>));
    const bool compiled_sm90 = (attr_err == cudaSuccess) && (attr.binaryVersion >= 90 || attr.ptxVersion >= 90);
    if (prop.major >= 9 && compiled_sm90) {
        gopts.pdl_active = true;
    } else {
        gopts.pdl_active = false;
        gopts.pdl_reason = "fallback_arch";
    }
#else
    (void)prop;
    gopts.pdl_active = false;
    gopts.pdl_reason = "fallback_arch";
#endif
}

// ---------------------------------------------------------------------------
// 1. Linear stream launch path (used by --graph-mode capture and --no-graph)
// ---------------------------------------------------------------------------
template <bool InjectBug>
inline void dispatch_linear(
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
    if (M == 1) {
        oracle_launch_gemv<InjectBug>(W, x, residual, y, stream);
        return;
    }

#if USE_CUBLASLT
    if (lt_plan != nullptr && lt_plan->valid && ws.dequant_w != nullptr) {
        const int N = W.rows;
        const int K = W.cols;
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
    oracle_launch_gemm<InjectBug>(
        W, x, ws.x_q8, ws.x_scales, ws.x_sums, residual, y, M, stream);
}

template <bool InjectBug>
inline void launch_layer(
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
    oracle_rmsnorm<false><<<M, 256, 0, stream>>>(ws.x, lw.gamma1, ws.h, cfg.d_model, cfg.rms_eps);

    // 2. QKV projection
    dispatch_linear<InjectBug>(lw.w_qkv, ws.h, nullptr, ws.qkv, M, ws,
#if USE_CUBLASLT
        is_prefill ? &ws.plan_qkv : nullptr,
#endif
        stream);

    // 3. Split-half NeoX RoPE + KV-cache update
    dim3 rope_grid(cfg.n_heads + cfg.n_kv_heads, M);
    dim3 rope_block(cfg.head_dim >> 1);
    oracle_rope_kv_cache<false><<<rope_grid, rope_block, 0, stream>>>(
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
        oracle_attn_prefill<false><<<attn_grid, attn_block, smem, stream>>>(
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
    oracle_rmsnorm<false><<<M, 256, 0, stream>>>(ws.x, lw.gamma2, ws.h, cfg.d_model, cfg.rms_eps);

    // 7. Fused gate + up projection + SwiGLU
    dispatch_linear<InjectBug>(lw.w_gate_up, ws.h, nullptr, ws.gate_up, M, ws,
#if USE_CUBLASLT
        is_prefill ? &ws.plan_gu : nullptr,
#endif
        stream);

    int total_ff = M * cfg.d_ff;
    oracle_swiglu<false><<<(total_ff + 255) / 256, 256, 0, stream>>>(ws.gate_up, ws.ffn_act, M, cfg.d_ff);

    // 8. Down projection + fused residual
    dispatch_linear<InjectBug>(lw.w_down, ws.ffn_act, ws.x, ws.x, M, ws,
#if USE_CUBLASLT
        is_prefill ? &ws.plan_down : nullptr,
#endif
        stream);
}

// ---------------------------------------------------------------------------
// 2. Explicit CUDA Graph DAG builder (PDL + Declarative Multi-Stream)
// ---------------------------------------------------------------------------
namespace layer_graph_detail {

struct NodeRef {
    cudaGraphNode_t node      = nullptr;
    bool            is_kernel = true;
};

inline void add_edge(cudaGraph_t graph, NodeRef from, NodeRef to, bool use_pdl) {
    if (from.node == nullptr || to.node == nullptr) return;
    const bool pdl_ok = use_pdl && from.is_kernel && to.is_kernel;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12030)
    if (pdl_ok) {
        cudaGraphEdgeData ed{};
        ed.from_port = cudaGraphKernelNodePortProgrammatic;
        ed.to_port   = 0;
        ed.type      = cudaGraphDependencyTypeProgrammatic;
        CUDA_CHECK(cudaGraphAddDependencies(graph, &from.node, &to.node, &ed, 1));
        return;
    }
    CUDA_CHECK(cudaGraphAddDependencies(graph, &from.node, &to.node, nullptr, 1));
#else
    (void)pdl_ok;
    CUDA_CHECK(cudaGraphAddDependencies(graph, &from.node, &to.node, 1));
#endif
}

inline NodeRef add_kernel_node(
    cudaGraph_t graph,
    void* func,
    dim3 grid,
    dim3 block,
    unsigned int smem_bytes,
    void** kernel_args,
    int& kernel_counter) {
    cudaKernelNodeParams params{};
    params.func           = func;
    params.gridDim        = grid;
    params.blockDim       = block;
    params.sharedMemBytes = smem_bytes;
    params.kernelParams   = kernel_args;
    params.extra          = nullptr;
    cudaGraphNode_t node  = nullptr;
    CUDA_CHECK(cudaGraphAddKernelNode(&node, graph, nullptr, 0, &params));
    ++kernel_counter;
    return NodeRef{node, true};
}

template <bool EnablePDL>
inline NodeRef add_rmsnorm_node(
    cudaGraph_t graph,
    const __half* x,
    const float* gamma,
    __half* out,
    int M,
    int d_model,
    float eps,
    int& kernel_counter) {
    void* args[] = {&x, &gamma, &out, &d_model, &eps};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_rmsnorm<EnablePDL>),
        dim3(M), dim3(256), 0, args, kernel_counter);
}

template <bool InjectBug, bool EnablePDL>
inline NodeRef add_gemv_node(
    cudaGraph_t graph,
    const QuantMatrix& W,
    const __half* x,
    const __half* residual,
    __half* y,
    int& kernel_counter) {
    constexpr int THREADS = 64;
    const uint4*  qs_ptr = static_cast<const uint4*>(W.qs);
    const __half* sc_ptr = W.scales;
    int N = W.rows;
    int K = W.cols;
    void* args[] = {&qs_ptr, &sc_ptr, &x, &residual, &y, &N, &K};

    if (W.qtype == QuantType::Q4_0) {
        if (W.rows <= 6144) {
            constexpr int ROWS_PER_BLK = THREADS / 16;
            dim3 grid((W.rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
            return add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_gemv_q4<InjectBug, 1, EnablePDL>),
                grid, dim3(THREADS), 0, args, kernel_counter);
        } else {
            constexpr int ROWS_PER_BLK = (THREADS / 16) * 2;
            dim3 grid((W.rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
            return add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_gemv_q4<InjectBug, 2, EnablePDL>),
                grid, dim3(THREADS), 0, args, kernel_counter);
        }
    } else {
        constexpr int ROWS_PER_BLK = (THREADS / 16) * 2;
        dim3 grid((W.rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
        return add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_gemv_q8<InjectBug, EnablePDL>),
            grid, dim3(THREADS), 0, args, kernel_counter);
    }
}

template <bool EnablePDL>
inline NodeRef add_quant_x_node(
    cudaGraph_t graph,
    const __half* x,
    int8_t* x_q8,
    float* x_scales,
    int32_t* x_sums,
    int M,
    int K,
    int& kernel_counter) {
    const int nb = K >> 5;
    dim3 q_block(32, 4);
    dim3 q_grid((nb + 3) / 4, M);
    void* args[] = {&x, &x_q8, &x_scales, &x_sums, &M, &K};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_quantize_x_q8<EnablePDL>),
        q_grid, q_block, 0, args, kernel_counter);
}

template <bool InjectBug, bool EnablePDL>
inline NodeRef add_gemm_only_node(
    cudaGraph_t graph,
    const QuantMatrix& W,
    const int8_t* x_q8,
    const float* x_scales,
    const int32_t* x_sums,
    const __half* residual,
    __half* y,
    int M,
    int ld_y,
    int& kernel_counter) {
    const uint4*   qs_ptr = static_cast<const uint4*>(W.qs);
    const __half*  sc_ptr = W.scales;
    const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(x_q8);
    int N = W.rows;
    int K = W.cols;
    dim3 g_block(128);
    dim3 g_grid((N + 15) / 16, (M + 15) / 16);
    void* args[] = {&qs_ptr, &sc_ptr, &xq_i32, &x_scales, &x_sums, &residual, &y, &M, &N, &K, &ld_y};
    if (W.qtype == QuantType::Q4_0) {
        return add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_gemm_q4<InjectBug, EnablePDL>),
            g_grid, g_block, 0, args, kernel_counter);
    } else {
        return add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_gemm_q8<InjectBug, EnablePDL>),
            g_grid, g_block, 0, args, kernel_counter);
    }
}

#if USE_CUBLASLT
template <bool InjectBug>
inline NodeRef add_dequant_node(
    cudaGraph_t graph,
    const QuantMatrix& W,
    __half* dequant_w,
    int& kernel_counter) {
    const uint4*  qs_ptr     = static_cast<const uint4*>(W.qs);
    const __half* sc_ptr     = W.scales;
    size_t        total_blks = static_cast<size_t>(W.rows) * (W.cols >> 5);
    int threads = 256;
    int blocks  = static_cast<int>((total_blks + threads - 1) / threads);
    void* args[] = {&qs_ptr, &sc_ptr, &dequant_w, &total_blks};
    if (W.qtype == QuantType::Q4_0) {
        return add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_dequant_gemm_q4<InjectBug>),
            dim3(blocks), dim3(threads), 0, args, kernel_counter);
    } else {
        return add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_dequant_gemm_q8<InjectBug>),
            dim3(blocks), dim3(threads), 0, args, kernel_counter);
    }
}

inline NodeRef add_cublaslt_child_node(
    cudaGraph_t graph,
    cudaStream_t aux_stream,
    const LtPlan& plan,
    cublasLtHandle_t handle,
    const __half* w_fp16,
    const __half* x_fp16,
    const __half* res_fp16,
    __half* y_fp16,
    void* lt_ws,
    size_t lt_ws_bytes,
    int& kernel_counter) {
    cudaGraph_t child_graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeThreadLocal));
    plan.run(handle, w_fp16, x_fp16, res_fp16, y_fp16, lt_ws, lt_ws_bytes, aux_stream);
    CUDA_CHECK(cudaStreamEndCapture(aux_stream, &child_graph));

    size_t num_child_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(child_graph, nullptr, &num_child_nodes));
    kernel_counter += static_cast<int>(num_child_nodes);

    cudaGraphNode_t child_node = nullptr;
    CUDA_CHECK(cudaGraphAddChildGraphNode(&child_node, graph, nullptr, 0, child_graph));
    CUDA_CHECK(cudaGraphDestroy(child_graph));
    return NodeRef{child_node, false};
}
#endif

template <bool EnablePDL>
inline NodeRef add_rope_kv_fused_node(
    cudaGraph_t graph,
    const __half* qkv,
    __half* q_out,
    __half* k_cache,
    __half* v_cache,
    const int* d_pos,
    int batch,
    int T_step,
    int max_seq,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    float rope_theta,
    int& kernel_counter) {
    const int M = batch * T_step;
    dim3 rope_grid(n_heads + n_kv_heads, M);
    dim3 rope_block(head_dim >> 1);
    void* args[] = {&qkv, &q_out, &k_cache, &v_cache, &d_pos,
                    &batch, &T_step, &max_seq, &n_heads, &n_kv_heads, &head_dim, &rope_theta};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_rope_kv_cache<EnablePDL>),
        rope_grid, rope_block, 0, args, kernel_counter);
}

template <bool EnablePDL>
inline NodeRef add_rope_q_node(
    cudaGraph_t graph,
    const __half* qkv,
    __half* q_out,
    const int* d_pos,
    int batch,
    int T_step,
    int n_heads,
    int qkv_dim,
    int head_dim,
    float rope_theta,
    int& kernel_counter) {
    const int M = batch * T_step;
    dim3 grid(n_heads, M);
    dim3 block(head_dim >> 1);
    void* args[] = {&qkv, &q_out, &d_pos, &batch, &T_step, &n_heads, &qkv_dim, &head_dim, &rope_theta};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_rope_q<EnablePDL>),
        grid, block, 0, args, kernel_counter);
}

template <bool EnablePDL>
inline NodeRef add_rope_kv_write_node(
    cudaGraph_t graph,
    const __half* qkv,
    __half* k_cache,
    __half* v_cache,
    const int* d_pos,
    int batch,
    int T_step,
    int max_seq,
    int q_dim,
    int n_kv_heads,
    int head_dim,
    float rope_theta,
    int& kernel_counter) {
    const int M = batch * T_step;
    dim3 grid(n_kv_heads, M);
    dim3 block(head_dim >> 1);
    void* args[] = {&qkv, &k_cache, &v_cache, &d_pos,
                    &batch, &T_step, &max_seq, &q_dim, &n_kv_heads, &head_dim, &rope_theta};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_rope_kv_write<EnablePDL>),
        grid, block, 0, args, kernel_counter);
}

template <bool EnablePDL>
inline NodeRef add_swiglu_node(
    cudaGraph_t graph,
    const __half* gate_up,
    __half* out,
    int M,
    int d_ff,
    int& kernel_counter) {
    int total_ff = M * d_ff;
    dim3 grid((total_ff + 255) / 256);
    dim3 block(256);
    void* args[] = {&gate_up, &out, &M, &d_ff};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_swiglu<EnablePDL>),
        grid, block, 0, args, kernel_counter);
}

struct LayerGraphOutput {
    NodeRef tail;
    NodeRef attn_dpos_done;
    int     kernel_count = 0;
};

template <bool InjectBug, bool EnablePDL>
inline LayerGraphOutput build_layer_graph_nodes(
    cudaGraph_t graph,
    cudaStream_t aux_stream,
    const ModelConfig& cfg,
    const LayerWeights& lw,
    Workspace& ws,
    int batch,
    int T_step,
    int max_seq,
    bool is_prefill,
    bool multistream,
    NodeRef prev_tail) {
    LayerGraphOutput out{};
    int& kc = out.kernel_count;
    const int M       = batch * T_step;
    const int q_dim   = cfg.q_dim();
    const int kv_dim  = cfg.kv_dim();
    const int qkv_dim = cfg.qkv_dim();

    bool use_cublaslt_prefill = false;
#if USE_CUBLASLT
    use_cublaslt_prefill = is_prefill && (ws.dequant_w != nullptr)
                        && ws.plan_qkv.valid && ws.plan_o.valid
                        && ws.plan_gu.valid  && ws.plan_down.valid;
#else
    (void)aux_stream;
#endif

    // Helper for standard (non-split) linear projection
    auto emit_linear_seq = [&](NodeRef dep,
                               const QuantMatrix& W,
                               const __half* x,
                               const __half* residual,
                               __half* y
#if USE_CUBLASLT
                               , const LtPlan* lt_plan,
                               NodeRef dequant_dep
#endif
                               ) -> NodeRef {
        if (M == 1) {
            NodeRef n = add_gemv_node<InjectBug, EnablePDL>(graph, W, x, residual, y, kc);
            add_edge(graph, dep, n, EnablePDL);
            return n;
        }
#if USE_CUBLASLT
        if (use_cublaslt_prefill && lt_plan != nullptr && lt_plan->valid) {
            NodeRef dq = add_dequant_node<InjectBug>(graph, W, ws.dequant_w, kc);
            if (multistream) {
                // dequant_w only depends on the previous cuBLASLt user finishing with ws.dequant_w,
                // so weight dequantization overlaps with RMSNorm / Attention / SwiGLU!
                add_edge(graph, dequant_dep, dq, false);
            } else {
                add_edge(graph, dep, dq, false);
            }
            NodeRef lt = add_cublaslt_child_node(
                graph, aux_stream, *lt_plan, ws.lt_handle,
                ws.dequant_w, x, residual, y, ws.lt_ws, ws.lt_ws_bytes, kc);
            add_edge(graph, dq, lt, false);
            if (multistream) {
                add_edge(graph, dep, lt, false);
            }
            return lt;
        }
#endif
        NodeRef qn = add_quant_x_node<EnablePDL>(graph, x, ws.x_q8, ws.x_scales, ws.x_sums, M, W.cols, kc);
        add_edge(graph, dep, qn, EnablePDL);
        NodeRef gm = add_gemm_only_node<InjectBug, EnablePDL>(
            graph, W, ws.x_q8, ws.x_scales, ws.x_sums, residual, y, M, W.rows, kc);
        add_edge(graph, qn, gm, EnablePDL);
        return gm;
    };

    // 1. Pre-attention RMSNorm
    NodeRef rms1 = add_rmsnorm_node<EnablePDL>(
        graph, ws.x, lw.gamma1, ws.h, M, cfg.d_model, cfg.rms_eps, kc);
    add_edge(graph, prev_tail, rms1, EnablePDL);

    // 2 & 3. QKV projection + RoPE + KV-cache update
    std::vector<NodeRef> attn_inputs;
    NodeRef lt_qkv_node{};
    (void)lt_qkv_node;
    if (!multistream) {
        NodeRef qkv_node = emit_linear_seq(
            rms1, lw.w_qkv, ws.h, nullptr, ws.qkv
#if USE_CUBLASLT
            , is_prefill ? &ws.plan_qkv : nullptr, prev_tail
#endif
        );
        lt_qkv_node = qkv_node;
        NodeRef rope = add_rope_kv_fused_node<EnablePDL>(
            graph, ws.qkv, ws.q_buf, lw.k_cache, lw.v_cache,
            is_prefill ? nullptr : ws.d_pos,
            batch, T_step, max_seq, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, kc);
        add_edge(graph, qkv_node, rope, EnablePDL);
        attn_inputs.push_back(rope);
    } else if (!use_cublaslt_prefill) {
        // Multi-stream Fork 1 (decode n1/n16 & pure-CUDA prefill):
        //   Branch A: q_proj  -> rope_q         (writes ws.q_buf)
        //   Branch B: kv_proj -> rope_kv_write  (writes k_cache, v_cache)
        // Zero dependency edge between Branch A and Branch B.
        QuantMatrix w_q  = lw.w_qkv.slice_rows(0, q_dim);
        QuantMatrix w_kv = lw.w_qkv.slice_rows(q_dim, 2 * kv_dim);

        NodeRef q_proj{};
        NodeRef kv_proj{};
        if (M == 1) {
            q_proj  = add_gemv_node<InjectBug, EnablePDL>(graph, w_q,  ws.h, nullptr, ws.qkv, kc);
            kv_proj = add_gemv_node<InjectBug, EnablePDL>(graph, w_kv, ws.h, nullptr, ws.qkv + q_dim, kc);
            add_edge(graph, rms1, q_proj, EnablePDL);
            add_edge(graph, rms1, kv_proj, EnablePDL);
        } else {
            // Single shared activation quantization before forking Q and KV GEMMs
            NodeRef qx = add_quant_x_node<EnablePDL>(
                graph, ws.h, ws.x_q8, ws.x_scales, ws.x_sums, M, cfg.d_model, kc);
            add_edge(graph, rms1, qx, EnablePDL);
            q_proj = add_gemm_only_node<InjectBug, EnablePDL>(
                graph, w_q, ws.x_q8, ws.x_scales, ws.x_sums, nullptr, ws.qkv, M, qkv_dim, kc);
            kv_proj = add_gemm_only_node<InjectBug, EnablePDL>(
                graph, w_kv, ws.x_q8, ws.x_scales, ws.x_sums, nullptr, ws.qkv + q_dim, M, qkv_dim, kc);
            add_edge(graph, qx, q_proj, EnablePDL);
            add_edge(graph, qx, kv_proj, EnablePDL);
        }

        NodeRef rope_q = add_rope_q_node<EnablePDL>(
            graph, ws.qkv, ws.q_buf, is_prefill ? nullptr : ws.d_pos,
            batch, T_step, cfg.n_heads, qkv_dim, cfg.head_dim, cfg.rope_theta, kc);
        NodeRef rope_kv = add_rope_kv_write_node<EnablePDL>(
            graph, ws.qkv, lw.k_cache, lw.v_cache, is_prefill ? nullptr : ws.d_pos,
            batch, T_step, max_seq, q_dim, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, kc);
        add_edge(graph, q_proj,  rope_q,  EnablePDL);
        add_edge(graph, kv_proj, rope_kv, EnablePDL);

        attn_inputs.push_back(rope_q);
        attn_inputs.push_back(rope_kv);
    } else {
        // Multi-stream cuBLASLt prefill:
        //   - dequant_qkv overlaps with rmsnorm1 (disjoint buffers)
        //   - rope_q || rope_kv_write run concurrently after lt_qkv
        NodeRef qkv_node = emit_linear_seq(
            rms1, lw.w_qkv, ws.h, nullptr, ws.qkv
#if USE_CUBLASLT
            , &ws.plan_qkv, prev_tail
#endif
        );
        lt_qkv_node = qkv_node;
        NodeRef rope_q = add_rope_q_node<EnablePDL>(
            graph, ws.qkv, ws.q_buf, nullptr,
            batch, T_step, cfg.n_heads, qkv_dim, cfg.head_dim, cfg.rope_theta, kc);
        NodeRef rope_kv = add_rope_kv_write_node<EnablePDL>(
            graph, ws.qkv, lw.k_cache, lw.v_cache, nullptr,
            batch, T_step, max_seq, q_dim, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, kc);
        add_edge(graph, qkv_node, rope_q,  EnablePDL);
        add_edge(graph, qkv_node, rope_kv, EnablePDL);

        attn_inputs.push_back(rope_q);
        attn_inputs.push_back(rope_kv);
    }

    // 4. GQA Attention (joins attn_inputs)
    NodeRef attn_tail{};
    if (!is_prefill) {
        const int gqa = cfg.n_heads / cfg.n_kv_heads;
        int num_splits = 1;
        NodeRef attn_split{};
        if (cfg.head_dim == 128 && gqa >= 4) {
            int q_groups  = (gqa + 3) / 4;
            int blocks_xy = batch * cfg.n_kv_heads * q_groups;
            num_splits = (blocks_xy <= 8) ? 16 : ((blocks_xy <= 16) ? 8 : ((blocks_xy <= 32) ? 4 : ((blocks_xy <= 128) ? 2 : 1)));
            if (num_splits > ATTN_MAX_SPLITS) num_splits = ATTN_MAX_SPLITS;

            dim3 sp_grid(cfg.n_kv_heads * q_groups, batch, num_splits);
            dim3 sp_block(32, 4);
            const __half* q_p  = ws.q_buf;
            const __half* k_p  = lw.k_cache;
            const __half* v_p  = lw.v_cache;
            float*        sm_p = ws.attn_split_m;
            float*        sl_p = ws.attn_split_l;
            float*        so_p = ws.attn_split_o;
            __half*       od_p = ws.attn_out;
            const int*    dp_p = ws.d_pos;
            int nh = cfg.n_heads, nkvh = cfg.n_kv_heads;
            void* args[] = {&q_p, &k_p, &v_p, &sm_p, &sl_p, &so_p, &od_p, &dp_p,
                            &max_seq, &nh, &nkvh, &num_splits, &q_groups};
            attn_split = add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_attn_decode_gqa128<EnablePDL>),
                sp_grid, sp_block, 0, args, kc);
        } else {
            int bh = batch * cfg.n_heads;
            num_splits = (bh <= 32) ? 8 : ((bh <= 64) ? 4 : ((bh <= 128) ? 2 : 1));
            if (num_splits > ATTN_MAX_SPLITS) num_splits = ATTN_MAX_SPLITS;

            dim3 sp_grid(cfg.n_heads, batch, num_splits);
            dim3 sp_block(32, 4);
            unsigned int smem = static_cast<unsigned int>((8 + 4 * cfg.head_dim) * sizeof(float));
            const __half* q_p  = ws.q_buf;
            const __half* k_p  = lw.k_cache;
            const __half* v_p  = lw.v_cache;
            float*        sm_p = ws.attn_split_m;
            float*        sl_p = ws.attn_split_l;
            float*        so_p = ws.attn_split_o;
            const int*    dp_p = ws.d_pos;
            int nh = cfg.n_heads, nkvh = cfg.n_kv_heads, hd = cfg.head_dim;
            void* args[] = {&q_p, &k_p, &v_p, &sm_p, &sl_p, &so_p, &dp_p,
                            &max_seq, &nh, &nkvh, &hd, &num_splits};
            attn_split = add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_attn_decode_split<EnablePDL>),
                sp_grid, sp_block, smem, args, kc);
        }
        for (const auto& dep : attn_inputs) {
            add_edge(graph, dep, attn_split, EnablePDL);
        }
        out.attn_dpos_done = attn_split;

        if (num_splits > 1) {
            dim3 rd_grid(cfg.n_heads, batch);
            dim3 rd_block(cfg.head_dim);
            const float* sm_p = ws.attn_split_m;
            const float* sl_p = ws.attn_split_l;
            const float* so_p = ws.attn_split_o;
            __half*      o_p  = ws.attn_out;
            int nh = cfg.n_heads, hd = cfg.head_dim;
            void* args[] = {&sm_p, &sl_p, &so_p, &o_p, &nh, &hd, &num_splits};
            NodeRef attn_red = add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_attn_decode_reduce<EnablePDL>),
                rd_grid, rd_block, 0, args, kc);
            add_edge(graph, attn_split, attn_red, EnablePDL);
            attn_tail = attn_red;
        } else {
            attn_tail = attn_split;
        }
    } else {
        dim3 attn_grid(cfg.n_heads, (T_step + 3) / 4);
        dim3 attn_block(32, 4);
        unsigned int smem = static_cast<unsigned int>(2 * 16 * cfg.head_dim * sizeof(__half));
        const __half* q_p = ws.q_buf;
        const __half* k_p = lw.k_cache;
        const __half* v_p = lw.v_cache;
        __half*       o_p = ws.attn_out;
        int nh = cfg.n_heads, nkvh = cfg.n_kv_heads, hd = cfg.head_dim;
        void* args[] = {&q_p, &k_p, &v_p, &o_p, &T_step, &max_seq, &nh, &nkvh, &hd};
        NodeRef attn_pre = add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_attn_prefill<EnablePDL>),
            attn_grid, attn_block, smem, args, kc);
        for (const auto& dep : attn_inputs) {
            add_edge(graph, dep, attn_pre, EnablePDL);
        }
        out.attn_dpos_done = attn_pre;
        attn_tail = attn_pre;
    }

    // 5. Output projection + fused residual
    NodeRef o_node = emit_linear_seq(
        attn_tail, lw.w_o, ws.attn_out, ws.x, ws.x
#if USE_CUBLASLT
        , is_prefill ? &ws.plan_o : nullptr, lt_qkv_node
#endif
    );

    // 6. Post-attention RMSNorm
    NodeRef rms2 = add_rmsnorm_node<EnablePDL>(
        graph, ws.x, lw.gamma2, ws.h, M, cfg.d_model, cfg.rms_eps, kc);
    add_edge(graph, o_node, rms2, EnablePDL);

    // 7. FFN Gate + Up + SwiGLU
    NodeRef swiglu_node{};
    NodeRef lt_gu_node{};
    (void)lt_gu_node;
    if (!multistream || use_cublaslt_prefill) {
        NodeRef gu_node = emit_linear_seq(
            rms2, lw.w_gate_up, ws.h, nullptr, ws.gate_up
#if USE_CUBLASLT
            , is_prefill ? &ws.plan_gu : nullptr, o_node
#endif
        );
        lt_gu_node = gu_node;
        swiglu_node = add_swiglu_node<EnablePDL>(graph, ws.gate_up, ws.ffn_act, M, cfg.d_ff, kc);
        add_edge(graph, gu_node, swiglu_node, EnablePDL);
    } else {
        // Multi-stream Fork 2 (decode n1/n16 & pure-CUDA prefill):
        //   Branch A: gate_proj -> ws.gate_up[:, 0 : d_ff]
        //   Branch B: up_proj   -> ws.gate_up[:, d_ff : 2*d_ff]
        // Zero dependency edge between Gate and Up; joined by SwiGLU.
        QuantMatrix w_gate = lw.w_gate_up.slice_rows(0, cfg.d_ff);
        QuantMatrix w_up   = lw.w_gate_up.slice_rows(cfg.d_ff, cfg.d_ff);

        NodeRef gate_node{};
        NodeRef up_node{};
        if (M == 1) {
            gate_node = add_gemv_node<InjectBug, EnablePDL>(graph, w_gate, ws.h, nullptr, ws.gate_up, kc);
            up_node   = add_gemv_node<InjectBug, EnablePDL>(graph, w_up,   ws.h, nullptr, ws.gate_up + cfg.d_ff, kc);
            add_edge(graph, rms2, gate_node, EnablePDL);
            add_edge(graph, rms2, up_node,   EnablePDL);
        } else {
            NodeRef qx = add_quant_x_node<EnablePDL>(
                graph, ws.h, ws.x_q8, ws.x_scales, ws.x_sums, M, cfg.d_model, kc);
            add_edge(graph, rms2, qx, EnablePDL);
            gate_node = add_gemm_only_node<InjectBug, EnablePDL>(
                graph, w_gate, ws.x_q8, ws.x_scales, ws.x_sums, nullptr, ws.gate_up, M, 2 * cfg.d_ff, kc);
            up_node = add_gemm_only_node<InjectBug, EnablePDL>(
                graph, w_up, ws.x_q8, ws.x_scales, ws.x_sums, nullptr, ws.gate_up + cfg.d_ff, M, 2 * cfg.d_ff, kc);
            add_edge(graph, qx, gate_node, EnablePDL);
            add_edge(graph, qx, up_node,   EnablePDL);
        }
        swiglu_node = add_swiglu_node<EnablePDL>(graph, ws.gate_up, ws.ffn_act, M, cfg.d_ff, kc);
        add_edge(graph, gate_node, swiglu_node, EnablePDL);
        add_edge(graph, up_node,   swiglu_node, EnablePDL);
    }

    // 8. Down projection + fused residual
    NodeRef down_node = emit_linear_seq(
        swiglu_node, lw.w_down, ws.ffn_act, ws.x, ws.x
#if USE_CUBLASLT
        , is_prefill ? &ws.plan_down : nullptr, lt_gu_node
#endif
    );

    out.tail = down_node;
    return out;
}

}  // namespace layer_graph_detail

struct ExplicitGraphResult {
    cudaGraph_t graph             = nullptr;
    int         kernels_per_layer = 0;
};

template <bool InjectBug, bool EnablePDL>
inline ExplicitGraphResult build_explicit_pass_graph_impl(
    const ModelConfig& cfg,
    const LayerWeights* layers,
    int n_layers,
    Workspace& ws,
    int batch,
    int T_step,
    int max_seq,
    int ctx,
    int steps,
    bool is_prefill,
    bool multistream,
    bool include_step_pos,
    cudaStream_t aux_stream) {
    using namespace layer_graph_detail;

    ExplicitGraphResult res{};
    CUDA_CHECK(cudaGraphCreate(&res.graph, 0));

    NodeRef prev_tail{};
    NodeRef last_attn_dpos_done{};
    int total_layer_kernels = 0;

    for (int l = 0; l < n_layers; ++l) {
        LayerGraphOutput lo = build_layer_graph_nodes<InjectBug, EnablePDL>(
            res.graph, aux_stream, cfg, layers[l], ws,
            batch, T_step, max_seq, is_prefill, multistream, prev_tail);
        prev_tail = lo.tail;
        last_attn_dpos_done = lo.attn_dpos_done;
        total_layer_kernels += lo.kernel_count;
    }

    if (include_step_pos && !is_prefill) {
        int* d_pos_ptr = ws.d_pos;
        void* args[] = {&d_pos_ptr, &ctx, &steps};
        int dummy_kc = 0;
        NodeRef step_node = add_kernel_node(
            res.graph, reinterpret_cast<void*>(oracle_step_pos),
            dim3(1), dim3(1), 0, args, dummy_kc);
        // In multistream mode, d_pos is no longer read after the last layer's attn_split,
        // so oracle_step_pos runs in parallel with the last layer's O-proj + FFN tail.
        NodeRef step_dep = (multistream && last_attn_dpos_done.node != nullptr)
                         ? last_attn_dpos_done
                         : prev_tail;
        add_edge(res.graph, step_dep, step_node, false);
    }

    res.kernels_per_layer = (n_layers > 0) ? (total_layer_kernels / n_layers) : 0;
    return res;
}

template <bool InjectBug>
inline ExplicitGraphResult build_explicit_pass_graph(
    const ModelConfig& cfg,
    const LayerWeights* layers,
    int n_layers,
    Workspace& ws,
    int batch,
    int T_step,
    int max_seq,
    int ctx,
    int steps,
    bool is_prefill,
    const GraphOptions& gopts,
    bool include_step_pos,
    cudaStream_t aux_stream) {
    if (gopts.pdl_active) {
        return build_explicit_pass_graph_impl<InjectBug, true>(
            cfg, layers, n_layers, ws, batch, T_step, max_seq,
            ctx, steps, is_prefill, gopts.multistream, include_step_pos, aux_stream);
    } else {
        return build_explicit_pass_graph_impl<InjectBug, false>(
            cfg, layers, n_layers, ws, batch, T_step, max_seq,
            ctx, steps, is_prefill, gopts.multistream, include_step_pos, aux_stream);
    }
}

// Helper to compute exact kernels/layer for --no-graph mode
inline int estimate_capture_kernels_per_layer(
    const ModelConfig& cfg, int batch, int T_step, bool is_prefill) {
    const int M = batch * T_step;
    if (is_prefill) {
        // rms1 + (dequant+lt or quant+gemm)*4 + rope + attn_prefill + rms2 + swiglu = 13
        return 13;
    }
    const int gqa = cfg.n_heads / cfg.n_kv_heads;
    int num_splits = 1;
    if (cfg.head_dim == 128 && gqa >= 4) {
        int q_groups  = (gqa + 3) / 4;
        int blocks_xy = batch * cfg.n_kv_heads * q_groups;
        num_splits = (blocks_xy <= 8) ? 16 : ((blocks_xy <= 16) ? 8 : ((blocks_xy <= 32) ? 4 : ((blocks_xy <= 128) ? 2 : 1)));
    } else {
        int bh = batch * cfg.n_heads;
        num_splits = (bh <= 32) ? 8 : ((bh <= 64) ? 4 : ((bh <= 128) ? 2 : 1));
    }
    int attn_k = (num_splits > 1) ? 2 : 1;
    int lin_k  = (M == 1) ? 4 : 8;
    return 2 + lin_k + 1 + attn_k + 1;  // 2*rmsnorm + 4*linear + rope + attn + swiglu
}
