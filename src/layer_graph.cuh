#pragma once

#include "gguf_header.hpp"
#include "kernels.cuh"

#if USE_CUBLASLT
#include <cublasLt.h>
#endif

#include <algorithm>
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
    int             trace_id  = -1;
};

inline void add_edge(
    cudaGraph_t graph,
    NodeRef from,
    NodeRef to,
    bool use_pdl,
    PhaseTraceRecorder* recorder = nullptr) {
    if (from.node == nullptr || to.node == nullptr) return;
    const bool pdl_ok = use_pdl && from.is_kernel && to.is_kernel;
    if (recorder != nullptr && from.trace_id >= 0 && to.trace_id >= 0) {
        recorder->add_edge(from.trace_id, to.trace_id, pdl_ok ? "programmatic" : "completion");
    }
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
    int& kernel_counter,
    int trace_id = -1) {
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
    return NodeRef{node, true, trace_id};
}

template <bool EnablePDL, bool EnableTrace = false>
inline NodeRef add_rmsnorm_node(
    cudaGraph_t graph,
    const __half* x,
    const float* gamma,
    __half* out,
    int M,
    int d_model,
    float eps,
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "rmsnorm",
    int stream_id = 0) {
    dim3 grid(M), block(256);
    PhaseTraceRecord* tr_ptr = nullptr;
    int tid = -1;
    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, grid, block);
            tid = r.first; tr_ptr = r.second;
        }
    }
    void* args[] = {&x, &gamma, &out, &d_model, &eps, &tr_ptr};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_rmsnorm<EnablePDL, EnableTrace>),
        grid, block, 0, args, kernel_counter, tid);
}

template <bool InjectBug, bool EnablePDL, bool EnableTrace = false>
inline NodeRef add_gemv_node(
    cudaGraph_t graph,
    const QuantMatrix& W,
    const __half* x,
    const __half* residual,
    __half* y,
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "gemv",
    int stream_id = 0) {
    constexpr int THREADS = 64;
    const uint4*  qs_ptr = static_cast<const uint4*>(W.qs);
    const __half* sc_ptr = W.scales;
    int N = W.rows;
    int K = W.cols;

    dim3 grid(1), block(THREADS);
    void* func = nullptr;
    if (W.qtype == QuantType::Q4_0) {
        if (W.rows <= 6144) {
            constexpr int ROWS_PER_BLK = THREADS / 16;
            grid = dim3((W.rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
            func = reinterpret_cast<void*>(oracle_gemv_q4<InjectBug, 1, EnablePDL, EnableTrace>);
        } else {
            constexpr int ROWS_PER_BLK = (THREADS / 16) * 2;
            grid = dim3((W.rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
            func = reinterpret_cast<void*>(oracle_gemv_q4<InjectBug, 2, EnablePDL, EnableTrace>);
        }
    } else {
        constexpr int ROWS_PER_BLK = (THREADS / 16) * 2;
        grid = dim3((W.rows + ROWS_PER_BLK - 1) / ROWS_PER_BLK);
        func = reinterpret_cast<void*>(oracle_gemv_q8<InjectBug, EnablePDL, EnableTrace>);
    }

    PhaseTraceRecord* tr_ptr = nullptr;
    int tid = -1;
    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, grid, block);
            tid = r.first; tr_ptr = r.second;
        }
    }
    void* args[] = {&qs_ptr, &sc_ptr, &x, &residual, &y, &N, &K, &tr_ptr};
    return add_kernel_node(graph, func, grid, block, 0, args, kernel_counter, tid);
}

template <bool EnablePDL, bool EnableTrace = false>
inline NodeRef add_quant_x_node(
    cudaGraph_t graph,
    const __half* x,
    int8_t* x_q8,
    float* x_scales,
    int32_t* x_sums,
    int M,
    int K,
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "quant_x_q8",
    int stream_id = 0) {
    const int nb = K >> 5;
    dim3 q_block(32, 4);
    dim3 q_grid((nb + 3) / 4, M);
    PhaseTraceRecord* tr_ptr = nullptr;
    int tid = -1;
    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, q_grid, q_block);
            tid = r.first; tr_ptr = r.second;
        }
    }
    void* args[] = {&x, &x_q8, &x_scales, &x_sums, &M, &K, &tr_ptr};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_quantize_x_q8<EnablePDL, EnableTrace>),
        q_grid, q_block, 0, args, kernel_counter, tid);
}

template <bool InjectBug, bool EnablePDL, bool EnableTrace = false>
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
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "gemm",
    int stream_id = 0) {
    const uint4*   qs_ptr = static_cast<const uint4*>(W.qs);
    const __half*  sc_ptr = W.scales;
    const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(x_q8);
    int N = W.rows;
    int K = W.cols;
    dim3 g_block(128);
    dim3 g_grid((N + 15) / 16, (M + 15) / 16);
    PhaseTraceRecord* tr_ptr = nullptr;
    int tid = -1;
    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, g_grid, g_block);
            tid = r.first; tr_ptr = r.second;
        }
    }
    void* args[] = {&qs_ptr, &sc_ptr, &xq_i32, &x_scales, &x_sums, &residual, &y, &M, &N, &K, &ld_y, &tr_ptr};
    if (W.qtype == QuantType::Q4_0) {
        return add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_gemm_q4<InjectBug, EnablePDL, EnableTrace>),
            g_grid, g_block, 0, args, kernel_counter, tid);
    } else {
        return add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_gemm_q8<InjectBug, EnablePDL, EnableTrace>),
            g_grid, g_block, 0, args, kernel_counter, tid);
    }
}

#if USE_CUBLASLT
template <bool InjectBug, bool EnableTrace = false>
inline NodeRef add_dequant_node(
    cudaGraph_t graph,
    const QuantMatrix& W,
    __half* dequant_w,
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "dequant_w",
    int stream_id = 0) {
    const uint4*  qs_ptr     = static_cast<const uint4*>(W.qs);
    const __half* sc_ptr     = W.scales;
    size_t        total_blks = static_cast<size_t>(W.rows) * (W.cols >> 5);
    int threads = 256;
    int blocks  = static_cast<int>((total_blks + threads - 1) / threads);
    dim3 grid(blocks), block(threads);
    PhaseTraceRecord* tr_ptr = nullptr;
    int tid = -1;
    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, grid, block);
            tid = r.first; tr_ptr = r.second;
        }
    }
    void* args[] = {&qs_ptr, &sc_ptr, &dequant_w, &total_blks, &tr_ptr};
    if (W.qtype == QuantType::Q4_0) {
        return add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_dequant_gemm_q4<InjectBug, EnableTrace>),
            grid, block, 0, args, kernel_counter, tid);
    } else {
        return add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_dequant_gemm_q8<InjectBug, EnableTrace>),
            grid, block, 0, args, kernel_counter, tid);
    }
}

template <bool EnableTrace = false>
inline std::pair<NodeRef, NodeRef> add_cublaslt_child_node(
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
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "cublaslt_gemm",
    int stream_id = 0) {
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
    NodeRef child_ref{child_node, false, -1};

    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, dim3(1), dim3(1));
            int tid = r.first;
            PhaseTraceRecord* tr_ptr = r.second;
            void* sargs[] = {&tr_ptr};
            int dummy_kc = 0;
            NodeRef beg = add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_trace_stamp_begin),
                dim3(1), dim3(1), 0, sargs, dummy_kc, tid);
            NodeRef end = add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_trace_stamp_end),
                dim3(1), dim3(1), 0, sargs, dummy_kc, tid);
            add_edge(graph, beg, child_ref, false, nullptr);
            add_edge(graph, child_ref, end, false, nullptr);
            return {beg, end};
        }
    }
    return {child_ref, child_ref};
}
#endif

template <bool EnablePDL, bool EnableTrace = false>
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
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "rope_kv_cache",
    int stream_id = 0) {
    const int M = batch * T_step;
    dim3 rope_grid(n_heads + n_kv_heads, M);
    dim3 rope_block(head_dim >> 1);
    PhaseTraceRecord* tr_ptr = nullptr;
    int tid = -1;
    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, rope_grid, rope_block);
            tid = r.first; tr_ptr = r.second;
        }
    }
    void* args[] = {&qkv, &q_out, &k_cache, &v_cache, &d_pos,
                    &batch, &T_step, &max_seq, &n_heads, &n_kv_heads, &head_dim, &rope_theta, &tr_ptr};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_rope_kv_cache<EnablePDL, EnableTrace>),
        rope_grid, rope_block, 0, args, kernel_counter, tid);
}

template <bool EnablePDL, bool EnableTrace = false>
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
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "rope_q",
    int stream_id = 0) {
    const int M = batch * T_step;
    dim3 grid(n_heads, M);
    dim3 block(head_dim >> 1);
    PhaseTraceRecord* tr_ptr = nullptr;
    int tid = -1;
    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, grid, block);
            tid = r.first; tr_ptr = r.second;
        }
    }
    void* args[] = {&qkv, &q_out, &d_pos, &batch, &T_step, &n_heads, &qkv_dim, &head_dim, &rope_theta, &tr_ptr};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_rope_q<EnablePDL, EnableTrace>),
        grid, block, 0, args, kernel_counter, tid);
}

template <bool EnablePDL, bool EnableTrace = false>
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
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "rope_kv_write",
    int stream_id = 1) {
    const int M = batch * T_step;
    dim3 grid(n_kv_heads, M);
    dim3 block(head_dim >> 1);
    PhaseTraceRecord* tr_ptr = nullptr;
    int tid = -1;
    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, grid, block);
            tid = r.first; tr_ptr = r.second;
        }
    }
    void* args[] = {&qkv, &k_cache, &v_cache, &d_pos,
                    &batch, &T_step, &max_seq, &q_dim, &n_kv_heads, &head_dim, &rope_theta, &tr_ptr};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_rope_kv_write<EnablePDL, EnableTrace>),
        grid, block, 0, args, kernel_counter, tid);
}

template <bool EnablePDL, bool EnableTrace = false>
inline NodeRef add_swiglu_node(
    cudaGraph_t graph,
    const __half* gate_up,
    __half* out,
    int M,
    int d_ff,
    int& kernel_counter,
    PhaseTraceRecorder* recorder = nullptr,
    const char* name = "swiglu",
    int stream_id = 0) {
    int total_ff = M * d_ff;
    dim3 grid((total_ff + 255) / 256);
    dim3 block(256);
    PhaseTraceRecord* tr_ptr = nullptr;
    int tid = -1;
    if constexpr (EnableTrace) {
        if (recorder != nullptr) {
            auto r = recorder->register_node(name, stream_id, grid, block);
            tid = r.first; tr_ptr = r.second;
        }
    }
    void* args[] = {&gate_up, &out, &M, &d_ff, &tr_ptr};
    return add_kernel_node(
        graph, reinterpret_cast<void*>(oracle_swiglu<EnablePDL, EnableTrace>),
        grid, block, 0, args, kernel_counter, tid);
}

struct LayerGraphOutput {
    NodeRef tail;
    NodeRef attn_dpos_done;
    int     kernel_count = 0;
};

template <bool InjectBug, bool EnablePDL, bool EnableTrace = false>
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
    NodeRef prev_tail,
    PhaseTraceRecorder* recorder = nullptr) {
    LayerGraphOutput out{};
    int& kc = out.kernel_count;
    const int M       = batch * T_step;
    const int q_dim   = cfg.q_dim();
    const int kv_dim  = cfg.kv_dim();
    const int qkv_dim = cfg.qkv_dim();

    PhaseTraceRecorder* rec = EnableTrace ? recorder : nullptr;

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
                               __half* y,
                               const char* base_name
#if USE_CUBLASLT
                               , const LtPlan* lt_plan,
                               NodeRef dequant_dep
#endif
                               ) -> NodeRef {
        if (M == 1) {
            NodeRef n = add_gemv_node<InjectBug, EnablePDL, EnableTrace>(
                graph, W, x, residual, y, kc, rec, base_name, 0);
            add_edge(graph, dep, n, EnablePDL, rec);
            return n;
        }
#if USE_CUBLASLT
        if (use_cublaslt_prefill && lt_plan != nullptr && lt_plan->valid) {
            std::string dq_name = std::string("dequant_") + base_name;
            std::string lt_name = std::string("cublaslt_") + base_name;
            NodeRef dq = add_dequant_node<InjectBug, EnableTrace>(
                graph, W, ws.dequant_w, kc, rec, dq_name.c_str(), multistream ? 1 : 0);
            if (multistream) {
                // dequant_w only depends on the previous cuBLASLt user finishing with ws.dequant_w,
                // so weight dequantization overlaps with RMSNorm / Attention / SwiGLU!
                add_edge(graph, dequant_dep, dq, false, rec);
            } else {
                add_edge(graph, dep, dq, false, rec);
            }
            auto lt_pair = add_cublaslt_child_node<EnableTrace>(
                graph, aux_stream, *lt_plan, ws.lt_handle,
                ws.dequant_w, x, residual, y, ws.lt_ws, ws.lt_ws_bytes, kc, rec, lt_name.c_str(), 0);
            add_edge(graph, dq, lt_pair.first, false, rec);
            if (multistream) {
                add_edge(graph, dep, lt_pair.first, false, rec);
            }
            return lt_pair.second;
        }
#endif
        std::string qx_name = std::string("quant_") + base_name;
        NodeRef qn = add_quant_x_node<EnablePDL, EnableTrace>(
            graph, x, ws.x_q8, ws.x_scales, ws.x_sums, M, W.cols, kc, rec, qx_name.c_str(), 0);
        add_edge(graph, dep, qn, EnablePDL, rec);
        NodeRef gm = add_gemm_only_node<InjectBug, EnablePDL, EnableTrace>(
            graph, W, ws.x_q8, ws.x_scales, ws.x_sums, residual, y, M, W.rows, kc, rec, base_name, 0);
        add_edge(graph, qn, gm, EnablePDL, rec);
        return gm;
    };

    // 1. Pre-attention RMSNorm
    NodeRef rms1 = add_rmsnorm_node<EnablePDL, EnableTrace>(
        graph, ws.x, lw.gamma1, ws.h, M, cfg.d_model, cfg.rms_eps, kc, rec, "rmsnorm_1", 0);
    add_edge(graph, prev_tail, rms1, EnablePDL, rec);

    // 2 & 3. QKV projection + RoPE + KV-cache update
    std::vector<NodeRef> attn_inputs;
    NodeRef lt_qkv_node{};
    (void)lt_qkv_node;
    if (!multistream) {
        NodeRef qkv_node = emit_linear_seq(
            rms1, lw.w_qkv, ws.h, nullptr, ws.qkv, "qkv_proj"
#if USE_CUBLASLT
            , is_prefill ? &ws.plan_qkv : nullptr, prev_tail
#endif
        );
        lt_qkv_node = qkv_node;
        NodeRef rope = add_rope_kv_fused_node<EnablePDL, EnableTrace>(
            graph, ws.qkv, ws.q_buf, lw.k_cache, lw.v_cache,
            is_prefill ? nullptr : ws.d_pos,
            batch, T_step, max_seq, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta,
            kc, rec, "rope_kv_cache", 0);
        add_edge(graph, qkv_node, rope, EnablePDL, rec);
        attn_inputs.push_back(rope);
    } else if (!use_cublaslt_prefill) {
        // Multi-stream Fork 1 (decode n1/n16 & pure-CUDA prefill):
        //   Branch A (stream 0): q_proj  -> rope_q         (writes ws.q_buf)
        //   Branch B (stream 1): kv_proj -> rope_kv_write  (writes k_cache, v_cache)
        QuantMatrix w_q  = lw.w_qkv.slice_rows(0, q_dim);
        QuantMatrix w_kv = lw.w_qkv.slice_rows(q_dim, 2 * kv_dim);

        NodeRef q_proj{};
        NodeRef kv_proj{};
        if (M == 1) {
            q_proj = add_gemv_node<InjectBug, EnablePDL, EnableTrace>(
                graph, w_q, ws.h, nullptr, ws.qkv, kc, rec, "q_proj", 0);
            kv_proj = add_gemv_node<InjectBug, EnablePDL, EnableTrace>(
                graph, w_kv, ws.h, nullptr, ws.qkv + q_dim, kc, rec, "kv_proj", 1);
            add_edge(graph, rms1, q_proj, EnablePDL, rec);
            add_edge(graph, rms1, kv_proj, EnablePDL, rec);
        } else {
            NodeRef qx = add_quant_x_node<EnablePDL, EnableTrace>(
                graph, ws.h, ws.x_q8, ws.x_scales, ws.x_sums, M, cfg.d_model, kc, rec, "quant_qkv", 0);
            add_edge(graph, rms1, qx, EnablePDL, rec);
            q_proj = add_gemm_only_node<InjectBug, EnablePDL, EnableTrace>(
                graph, w_q, ws.x_q8, ws.x_scales, ws.x_sums, nullptr, ws.qkv, M, qkv_dim, kc, rec, "q_proj", 0);
            kv_proj = add_gemm_only_node<InjectBug, EnablePDL, EnableTrace>(
                graph, w_kv, ws.x_q8, ws.x_scales, ws.x_sums, nullptr, ws.qkv + q_dim, M, qkv_dim, kc, rec, "kv_proj", 1);
            add_edge(graph, qx, q_proj, EnablePDL, rec);
            add_edge(graph, qx, kv_proj, EnablePDL, rec);
        }

        NodeRef rope_q = add_rope_q_node<EnablePDL, EnableTrace>(
            graph, ws.qkv, ws.q_buf, is_prefill ? nullptr : ws.d_pos,
            batch, T_step, cfg.n_heads, qkv_dim, cfg.head_dim, cfg.rope_theta, kc, rec, "rope_q", 0);
        NodeRef rope_kv = add_rope_kv_write_node<EnablePDL, EnableTrace>(
            graph, ws.qkv, lw.k_cache, lw.v_cache, is_prefill ? nullptr : ws.d_pos,
            batch, T_step, max_seq, q_dim, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, kc, rec, "rope_kv_write", 1);
        add_edge(graph, q_proj,  rope_q,  EnablePDL, rec);
        add_edge(graph, kv_proj, rope_kv, EnablePDL, rec);

        attn_inputs.push_back(rope_q);
        attn_inputs.push_back(rope_kv);
    } else {
        NodeRef qkv_node = emit_linear_seq(
            rms1, lw.w_qkv, ws.h, nullptr, ws.qkv, "qkv_proj"
#if USE_CUBLASLT
            , &ws.plan_qkv, prev_tail
#endif
        );
        lt_qkv_node = qkv_node;
        NodeRef rope_q = add_rope_q_node<EnablePDL, EnableTrace>(
            graph, ws.qkv, ws.q_buf, nullptr,
            batch, T_step, cfg.n_heads, qkv_dim, cfg.head_dim, cfg.rope_theta, kc, rec, "rope_q", 0);
        NodeRef rope_kv = add_rope_kv_write_node<EnablePDL, EnableTrace>(
            graph, ws.qkv, lw.k_cache, lw.v_cache, nullptr,
            batch, T_step, max_seq, q_dim, cfg.n_kv_heads, cfg.head_dim, cfg.rope_theta, kc, rec, "rope_kv_write", 1);
        add_edge(graph, qkv_node, rope_q,  EnablePDL, rec);
        add_edge(graph, qkv_node, rope_kv, EnablePDL, rec);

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
            PhaseTraceRecord* tr_ptr = nullptr;
            int tid = -1;
            if constexpr (EnableTrace) {
                if (rec != nullptr) {
                    auto r = rec->register_node("attn_decode_gqa128", 0, sp_grid, sp_block);
                    tid = r.first; tr_ptr = r.second;
                }
            }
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
                            &max_seq, &nh, &nkvh, &num_splits, &q_groups, &tr_ptr};
            attn_split = add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_attn_decode_gqa128<EnablePDL, EnableTrace>),
                sp_grid, sp_block, 0, args, kc, tid);
        } else {
            int bh = batch * cfg.n_heads;
            num_splits = (bh <= 32) ? 8 : ((bh <= 64) ? 4 : ((bh <= 128) ? 2 : 1));
            if (num_splits > ATTN_MAX_SPLITS) num_splits = ATTN_MAX_SPLITS;

            dim3 sp_grid(cfg.n_heads, batch, num_splits);
            dim3 sp_block(32, 4);
            unsigned int smem = static_cast<unsigned int>((8 + 4 * cfg.head_dim) * sizeof(float));
            PhaseTraceRecord* tr_ptr = nullptr;
            int tid = -1;
            if constexpr (EnableTrace) {
                if (rec != nullptr) {
                    auto r = rec->register_node("attn_decode_split", 0, sp_grid, sp_block);
                    tid = r.first; tr_ptr = r.second;
                }
            }
            const __half* q_p  = ws.q_buf;
            const __half* k_p  = lw.k_cache;
            const __half* v_p  = lw.v_cache;
            float*        sm_p = ws.attn_split_m;
            float*        sl_p = ws.attn_split_l;
            float*        so_p = ws.attn_split_o;
            const int*    dp_p = ws.d_pos;
            int nh = cfg.n_heads, nkvh = cfg.n_kv_heads, hd = cfg.head_dim;
            void* args[] = {&q_p, &k_p, &v_p, &sm_p, &sl_p, &so_p, &dp_p,
                            &max_seq, &nh, &nkvh, &hd, &num_splits, &tr_ptr};
            attn_split = add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_attn_decode_split<EnablePDL, EnableTrace>),
                sp_grid, sp_block, smem, args, kc, tid);
        }
        for (const auto& dep : attn_inputs) {
            add_edge(graph, dep, attn_split, EnablePDL, rec);
        }
        out.attn_dpos_done = attn_split;

        if (num_splits > 1) {
            dim3 rd_grid(cfg.n_heads, batch);
            dim3 rd_block(cfg.head_dim);
            PhaseTraceRecord* tr_ptr = nullptr;
            int tid = -1;
            if constexpr (EnableTrace) {
                if (rec != nullptr) {
                    auto r = rec->register_node("attn_decode_reduce", 0, rd_grid, rd_block);
                    tid = r.first; tr_ptr = r.second;
                }
            }
            const float* sm_p = ws.attn_split_m;
            const float* sl_p = ws.attn_split_l;
            const float* so_p = ws.attn_split_o;
            __half*      o_p  = ws.attn_out;
            int nh = cfg.n_heads, hd = cfg.head_dim;
            void* args[] = {&sm_p, &sl_p, &so_p, &o_p, &nh, &hd, &num_splits, &tr_ptr};
            NodeRef attn_red = add_kernel_node(
                graph, reinterpret_cast<void*>(oracle_attn_decode_reduce<EnablePDL, EnableTrace>),
                rd_grid, rd_block, 0, args, kc, tid);
            add_edge(graph, attn_split, attn_red, EnablePDL, rec);
            attn_tail = attn_red;
        } else {
            attn_tail = attn_split;
        }
    } else {
        dim3 attn_grid(cfg.n_heads, (T_step + 3) / 4);
        dim3 attn_block(32, 4);
        unsigned int smem = static_cast<unsigned int>(2 * 16 * cfg.head_dim * sizeof(__half));
        PhaseTraceRecord* tr_ptr = nullptr;
        int tid = -1;
        if constexpr (EnableTrace) {
            if (rec != nullptr) {
                auto r = rec->register_node("attn_prefill", 0, attn_grid, attn_block);
                tid = r.first; tr_ptr = r.second;
            }
        }
        const __half* q_p = ws.q_buf;
        const __half* k_p = lw.k_cache;
        const __half* v_p = lw.v_cache;
        __half*       o_p = ws.attn_out;
        int nh = cfg.n_heads, nkvh = cfg.n_kv_heads, hd = cfg.head_dim;
        void* args[] = {&q_p, &k_p, &v_p, &o_p, &T_step, &max_seq, &nh, &nkvh, &hd, &tr_ptr};
        NodeRef attn_pre = add_kernel_node(
            graph, reinterpret_cast<void*>(oracle_attn_prefill<EnablePDL, EnableTrace>),
            attn_grid, attn_block, smem, args, kc, tid);
        for (const auto& dep : attn_inputs) {
            add_edge(graph, dep, attn_pre, EnablePDL, rec);
        }
        out.attn_dpos_done = attn_pre;
        attn_tail = attn_pre;
    }

    // 5. Output projection + fused residual
    NodeRef o_node = emit_linear_seq(
        attn_tail, lw.w_o, ws.attn_out, ws.x, ws.x, "o_proj"
#if USE_CUBLASLT
        , is_prefill ? &ws.plan_o : nullptr, lt_qkv_node
#endif
    );

    // 6. Post-attention RMSNorm
    NodeRef rms2 = add_rmsnorm_node<EnablePDL, EnableTrace>(
        graph, ws.x, lw.gamma2, ws.h, M, cfg.d_model, cfg.rms_eps, kc, rec, "rmsnorm_2", 0);
    add_edge(graph, o_node, rms2, EnablePDL, rec);

    // 7. FFN Gate + Up + SwiGLU
    NodeRef swiglu_node{};
    NodeRef lt_gu_node{};
    (void)lt_gu_node;
    if (!multistream || use_cublaslt_prefill) {
        NodeRef gu_node = emit_linear_seq(
            rms2, lw.w_gate_up, ws.h, nullptr, ws.gate_up, "gate_up_proj"
#if USE_CUBLASLT
            , is_prefill ? &ws.plan_gu : nullptr, o_node
#endif
        );
        lt_gu_node = gu_node;
        swiglu_node = add_swiglu_node<EnablePDL, EnableTrace>(
            graph, ws.gate_up, ws.ffn_act, M, cfg.d_ff, kc, rec, "swiglu", 0);
        add_edge(graph, gu_node, swiglu_node, EnablePDL, rec);
    } else {
        // Multi-stream Fork 2 (decode n1/n16 & pure-CUDA prefill):
        //   Branch A (stream 0): gate_proj -> ws.gate_up[:, 0 : d_ff]
        //   Branch B (stream 1): up_proj   -> ws.gate_up[:, d_ff : 2*d_ff]
        QuantMatrix w_gate = lw.w_gate_up.slice_rows(0, cfg.d_ff);
        QuantMatrix w_up   = lw.w_gate_up.slice_rows(cfg.d_ff, cfg.d_ff);

        NodeRef gate_node{};
        NodeRef up_node{};
        if (M == 1) {
            gate_node = add_gemv_node<InjectBug, EnablePDL, EnableTrace>(
                graph, w_gate, ws.h, nullptr, ws.gate_up, kc, rec, "gate_proj", 0);
            up_node = add_gemv_node<InjectBug, EnablePDL, EnableTrace>(
                graph, w_up, ws.h, nullptr, ws.gate_up + cfg.d_ff, kc, rec, "up_proj", 1);
            add_edge(graph, rms2, gate_node, EnablePDL, rec);
            add_edge(graph, rms2, up_node,   EnablePDL, rec);
        } else {
            NodeRef qx = add_quant_x_node<EnablePDL, EnableTrace>(
                graph, ws.h, ws.x_q8, ws.x_scales, ws.x_sums, M, cfg.d_model, kc, rec, "quant_ffn", 0);
            add_edge(graph, rms2, qx, EnablePDL, rec);
            gate_node = add_gemm_only_node<InjectBug, EnablePDL, EnableTrace>(
                graph, w_gate, ws.x_q8, ws.x_scales, ws.x_sums, nullptr, ws.gate_up, M, 2 * cfg.d_ff, kc, rec, "gate_proj", 0);
            up_node = add_gemm_only_node<InjectBug, EnablePDL, EnableTrace>(
                graph, w_up, ws.x_q8, ws.x_scales, ws.x_sums, nullptr, ws.gate_up + cfg.d_ff, M, 2 * cfg.d_ff, kc, rec, "up_proj", 1);
            add_edge(graph, qx, gate_node, EnablePDL, rec);
            add_edge(graph, qx, up_node,   EnablePDL, rec);
        }
        swiglu_node = add_swiglu_node<EnablePDL, EnableTrace>(
            graph, ws.gate_up, ws.ffn_act, M, cfg.d_ff, kc, rec, "swiglu", 0);
        add_edge(graph, gate_node, swiglu_node, EnablePDL, rec);
        add_edge(graph, up_node,   swiglu_node, EnablePDL, rec);
    }

    // 8. Down projection + fused residual
    NodeRef down_node = emit_linear_seq(
        swiglu_node, lw.w_down, ws.ffn_act, ws.x, ws.x, "down_proj"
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
    cudaStream_t aux_stream,
    int trace_layer = -1,
    PhaseTraceRecorder* recorder = nullptr) {
    using namespace layer_graph_detail;

    ExplicitGraphResult res{};
    CUDA_CHECK(cudaGraphCreate(&res.graph, 0));

    NodeRef prev_tail{};
    NodeRef last_attn_dpos_done{};
    int total_layer_kernels = 0;

    for (int l = 0; l < n_layers; ++l) {
        LayerGraphOutput lo{};
        if (recorder != nullptr && l == trace_layer) {
            lo = build_layer_graph_nodes<InjectBug, EnablePDL, true>(
                res.graph, aux_stream, cfg, layers[l], ws,
                batch, T_step, max_seq, is_prefill, multistream, prev_tail, recorder);
        } else {
            lo = build_layer_graph_nodes<InjectBug, EnablePDL, false>(
                res.graph, aux_stream, cfg, layers[l], ws,
                batch, T_step, max_seq, is_prefill, multistream, prev_tail, nullptr);
        }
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
        NodeRef step_dep = (multistream && last_attn_dpos_done.node != nullptr)
                         ? last_attn_dpos_done
                         : prev_tail;
        add_edge(res.graph, step_dep, step_node, false, nullptr);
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
    cudaStream_t aux_stream,
    int trace_layer = -1,
    PhaseTraceRecorder* recorder = nullptr) {
    if (gopts.pdl_active) {
        return build_explicit_pass_graph_impl<InjectBug, true>(
            cfg, layers, n_layers, ws, batch, T_step, max_seq,
            ctx, steps, is_prefill, gopts.multistream, include_step_pos, aux_stream,
            trace_layer, recorder);
    } else {
        return build_explicit_pass_graph_impl<InjectBug, false>(
            cfg, layers, n_layers, ws, batch, T_step, max_seq,
            ctx, steps, is_prefill, gopts.multistream, include_step_pos, aux_stream,
            trace_layer, recorder);
    }
}

// Conservative upper bound on total CTA trace records for one instrumented layer.
inline size_t estimate_layer_trace_records(
    const ModelConfig& cfg, int batch, int T_step, bool is_prefill) {
    const size_t M       = static_cast<size_t>(batch) * static_cast<size_t>(T_step);
    const size_t d       = static_cast<size_t>(cfg.d_model);
    const size_t q_dim   = static_cast<size_t>(cfg.q_dim());
    const size_t qkv_dim = static_cast<size_t>(cfg.qkv_dim());
    const size_t d_ff    = static_cast<size_t>(cfg.d_ff);

    size_t est = 2 * M;  // 2x rmsnorm
    if (M == 1) {
        est += (qkv_dim + 3) / 4 + (d + 3) / 4 + (2 * d_ff + 3) / 4 + (d + 3) / 4 + 64;
    } else {
        size_t max_k_blks = (std::max({d, q_dim, d_ff}) >> 5);
        est += 4 * ((max_k_blks + 3) / 4) * M;
        est += ((qkv_dim + 15) / 16 + (d + 15) / 16 + (2 * d_ff + 15) / 16 + (d + 15) / 16) * ((M + 15) / 16);
        if (is_prefill) {
            size_t total_blks = (qkv_dim * d + d * q_dim + 2 * d_ff * d + d * d_ff) / QK_BLK;
            est += (total_blks + 255) / 256 + 16;
        }
    }
    est += static_cast<size_t>(cfg.n_heads + cfg.n_kv_heads) * M;  // RoPE
    if (is_prefill) {
        est += static_cast<size_t>(cfg.n_heads) * ((static_cast<size_t>(T_step) + 3) / 4);
    } else {
        est += static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(batch) * (ATTN_MAX_SPLITS + 1);
    }
    est += (M * d_ff + 255) / 256;  // SwiGLU
    return est * 2 + 4096;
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
