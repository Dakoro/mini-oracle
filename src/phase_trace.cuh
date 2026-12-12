#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

// Per-CTA GPU timestamp record collected via PTX %globaltimer (ns, cross-SM synchronized).
struct alignas(8) PhaseTraceRecord {
    int32_t  cta_id;
    int32_t  sm_id;
    uint64_t t_enter_ns;
    uint64_t t_wait_done_ns;     // 0 when kernel has no PDL wait phase
    uint64_t t_load_done_ns;     // 0 when load phase is not separated
    uint64_t t_compute_done_ns;  // 0 when compute phase is not separated
    uint64_t t_exit_ns;
};

__device__ __forceinline__ uint64_t phase_read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t phase_read_smid() {
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// Compile-time zero-overhead CTA phase tracer.
// When EnableTrace == false, every method compiles away completely (0 regs, 0 PTX, 0 barriers).
template <bool EnableTrace>
struct CtaTracer {
    PhaseTraceRecord* slot   = nullptr;
    uint64_t t_enter         = 0;
    uint64_t t_wait_done     = 0;
    uint64_t t_load_done     = 0;
    uint64_t t_compute_done  = 0;
    uint32_t cta_id          = 0;
    uint32_t sm_id           = 0;
    bool     is_leader       = false;

    __device__ __forceinline__ explicit CtaTracer(PhaseTraceRecord* base) {
        if constexpr (EnableTrace) {
            is_leader = (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0);
            if (is_leader && base != nullptr) {
                cta_id  = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
                slot    = base + cta_id;
                sm_id   = phase_read_smid();
                t_enter = phase_read_globaltimer_ns();
            }
        } else {
            (void)base;
        }
    }

    __device__ __forceinline__ void mark_wait_done() {
        if constexpr (EnableTrace) {
            if (is_leader && slot != nullptr) {
                t_wait_done = phase_read_globaltimer_ns();
            }
        }
    }

    __device__ __forceinline__ void mark_load_done() {
        if constexpr (EnableTrace) {
            if (is_leader && slot != nullptr) {
                t_load_done = phase_read_globaltimer_ns();
            }
        }
    }

    __device__ __forceinline__ void mark_compute_done() {
        if constexpr (EnableTrace) {
            if (is_leader && slot != nullptr) {
                t_compute_done = phase_read_globaltimer_ns();
            }
        }
    }

    __device__ __forceinline__ void finish() {
        if constexpr (EnableTrace) {
            __syncthreads();
            if (is_leader && slot != nullptr) {
                uint64_t t_exit = phase_read_globaltimer_ns();
                PhaseTraceRecord rec{};
                rec.cta_id            = static_cast<int32_t>(cta_id);
                rec.sm_id             = static_cast<int32_t>(sm_id);
                rec.t_enter_ns        = t_enter;
                rec.t_wait_done_ns    = t_wait_done;
                rec.t_load_done_ns    = t_load_done;
                rec.t_compute_done_ns = t_compute_done;
                rec.t_exit_ns         = t_exit;
                *slot = rec;
            }
        }
    }
};

// Lightweight 1-CTA marker kernels to bracket opaque library child-graph nodes (e.g., cuBLASLt).
__global__ void oracle_trace_stamp_begin(PhaseTraceRecord* slot) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && slot != nullptr) {
        PhaseTraceRecord rec{};
        rec.cta_id     = 0;
        rec.sm_id      = static_cast<int32_t>(phase_read_smid());
        rec.t_enter_ns = phase_read_globaltimer_ns();
        *slot = rec;
    }
}

__global__ void oracle_trace_stamp_end(PhaseTraceRecord* slot) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && slot != nullptr) {
        uint64_t t = phase_read_globaltimer_ns();
        slot->t_compute_done_ns = t;
        slot->t_exit_ns         = t;
    }
}

struct TraceNodeDesc {
    int         node_id      = -1;
    std::string kernel_name;
    int         stream_id    = 0;
    dim3        grid{1, 1, 1};
    dim3        block{1, 1, 1};
    size_t      trace_offset = 0;
    size_t      num_ctas     = 0;
};

struct TraceEdgeDesc {
    int         producer_id = -1;
    int         consumer_id = -1;
    std::string edge_type   = "completion";  // "completion" | "programmatic" | "collective"
};

struct PhaseTraceMeta {
    std::string arch;
    std::string gpu_name;
    std::string profile;
    std::string quant;
    std::string regime;
    std::string graph_mode;
    bool        pdl_active         = false;
    bool        multistream_active = false;
    int         layer_idx          = 0;
    int         num_sms            = 0;
    double      step_wall_us       = 0.0;
    int         rank               = 0;
};

struct PhaseTraceRecorder {
    PhaseTraceRecord*          d_buf     = nullptr;
    size_t                     capacity  = 0;
    size_t                     used      = 0;
    std::vector<TraceNodeDesc> nodes;
    std::vector<TraceEdgeDesc> edges;

    void allocate(size_t max_records) {
        free_device();
        capacity = max_records;
        used     = 0;
        nodes.clear();
        edges.clear();
        cudaError_t err = cudaMalloc(&d_buf, capacity * sizeof(PhaseTraceRecord));
        if (err != cudaSuccess) {
            std::fprintf(stderr, "CUDA error allocating phase trace buffer (%zu records): %s\n",
                         capacity, cudaGetErrorString(err));
            std::exit(2);
        }
        err = cudaMemset(d_buf, 0, capacity * sizeof(PhaseTraceRecord));
        if (err != cudaSuccess) {
            std::fprintf(stderr, "CUDA error zeroing phase trace buffer: %s\n",
                         cudaGetErrorString(err));
            std::exit(2);
        }
    }

    void reset_device(cudaStream_t stream) {
        if (d_buf && used > 0) {
            cudaMemsetAsync(d_buf, 0, used * sizeof(PhaseTraceRecord), stream);
        }
    }

    void free_device() {
        if (d_buf) {
            cudaFree(d_buf);
            d_buf = nullptr;
        }
        capacity = 0;
    }

    // Reserve CTA slots for one kernel node and return (node_id, device slice pointer).
    std::pair<int, PhaseTraceRecord*> register_node(
        const std::string& kernel_name,
        int stream_id,
        dim3 grid,
        dim3 block) {
        size_t n_ctas = static_cast<size_t>(grid.x) * static_cast<size_t>(grid.y) * static_cast<size_t>(grid.z);
        if (used + n_ctas > capacity) {
            std::fprintf(stderr,
                         "PhaseTraceRecorder overflow on node '%s' (%zu + %zu > %zu)\n",
                         kernel_name.c_str(), used, n_ctas, capacity);
            std::exit(2);
        }
        int id = static_cast<int>(nodes.size());
        TraceNodeDesc desc{};
        desc.node_id      = id;
        desc.kernel_name  = kernel_name;
        desc.stream_id    = stream_id;
        desc.grid         = grid;
        desc.block        = block;
        desc.trace_offset = used;
        desc.num_ctas     = n_ctas;
        nodes.push_back(desc);
        PhaseTraceRecord* slice = d_buf + used;
        used += n_ctas;
        return {id, slice};
    }

    void add_edge(int producer_id, int consumer_id, const char* edge_type) {
        if (producer_id < 0 || consumer_id < 0) return;
        edges.push_back(TraceEdgeDesc{producer_id, consumer_id, std::string(edge_type)});
    }
};

inline std::string phase_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    return out;
}

inline bool write_phase_trace_json(
    const std::string& path,
    const PhaseTraceMeta& meta,
    const PhaseTraceRecorder& rec,
    const std::vector<PhaseTraceRecord>& host_recs) {
    std::ofstream f(path);
    if (!f) {
        std::fprintf(stderr, "Cannot open phase trace JSON for writing: %s\n", path.c_str());
        return false;
    }

    f << "{\n";
    f << "  \"meta\": {\n"
      << "    \"arch\": \"" << phase_json_escape(meta.arch) << "\",\n"
      << "    \"gpu_name\": \"" << phase_json_escape(meta.gpu_name) << "\",\n"
      << "    \"profile\": \"" << phase_json_escape(meta.profile) << "\",\n"
      << "    \"quant\": \"" << phase_json_escape(meta.quant) << "\",\n"
      << "    \"regime\": \"" << phase_json_escape(meta.regime) << "\",\n"
      << "    \"graph_mode\": \"" << phase_json_escape(meta.graph_mode) << "\",\n"
      << "    \"pdl_active\": " << (meta.pdl_active ? "true" : "false") << ",\n"
      << "    \"multistream_active\": " << (meta.multistream_active ? "true" : "false") << ",\n"
      << "    \"layer_idx\": " << meta.layer_idx << ",\n"
      << "    \"num_sms\": " << meta.num_sms << ",\n"
      << "    \"step_wall_us\": " << meta.step_wall_us << ",\n"
      << "    \"rank\": " << meta.rank << "\n"
      << "  },\n";

    f << "  \"nodes\": [\n";
    for (size_t i = 0; i < rec.nodes.size(); ++i) {
        const auto& n = rec.nodes[i];
        f << "    {\"node_id\": " << n.node_id
          << ", \"kernel_name\": \"" << phase_json_escape(n.kernel_name) << "\""
          << ", \"stream_id\": " << n.stream_id
          << ", \"grid_dim\": [" << n.grid.x << ", " << n.grid.y << ", " << n.grid.z << "]"
          << ", \"block_dim\": [" << n.block.x << ", " << n.block.y << ", " << n.block.z << "]}"
          << (i + 1 < rec.nodes.size() ? "," : "") << "\n";
    }
    f << "  ],\n";

    f << "  \"edges\": [\n";
    for (size_t i = 0; i < rec.edges.size(); ++i) {
        const auto& e = rec.edges[i];
        f << "    {\"producer_id\": " << e.producer_id
          << ", \"consumer_id\": " << e.consumer_id
          << ", \"edge_type\": \"" << phase_json_escape(e.edge_type) << "\"}"
          << (i + 1 < rec.edges.size() ? "," : "") << "\n";
    }
    f << "  ],\n";

    f << "  \"events\": [\n";
    bool first_ev = true;
    for (const auto& n : rec.nodes) {
        for (size_t c = 0; c < n.num_ctas; ++c) {
            const auto& r = host_recs[n.trace_offset + c];
            if (r.t_enter_ns == 0 && r.t_exit_ns == 0) continue;
            if (!first_ev) f << ",\n";
            first_ev = false;
            f << "    {\"node_id\": " << n.node_id
              << ", \"cta_id\": " << r.cta_id
              << ", \"sm_id\": " << r.sm_id
              << ", \"rank\": " << meta.rank
              << ", \"t_enter_ns\": " << r.t_enter_ns;
            if (r.t_wait_done_ns > 0) {
                f << ", \"t_wait_done_ns\": " << r.t_wait_done_ns;
            }
            if (r.t_load_done_ns > 0) {
                f << ", \"t_load_done_ns\": " << r.t_load_done_ns;
            }
            if (r.t_compute_done_ns > 0) {
                f << ", \"t_compute_done_ns\": " << r.t_compute_done_ns;
            }
            f << ", \"t_exit_ns\": " << r.t_exit_ns << "}";
        }
    }
    f << "\n  ]\n";
    f << "}\n";
    return f.good();
}
