#pragma once

#include "gguf_header.hpp"
#include "kernels.cuh"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct ParityResult {
    bool   pass         = false;
    double cosine       = 0.0;
    double max_abs_diff = 0.0;
    bool   has_nonfinite = false;
};

// Deterministic splitmix64 PRNG -> centered uniform [-bound, +bound]
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    float uniform(float bound) {
        double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>((2.0 * u - 1.0) * bound);
    }
};

// Pack FP32 matrix [rows, cols] into Q4_0 or Q8_0 planar block-32 format
inline void quantize_matrix_host(
    const std::vector<float>& src,
    int rows,
    int cols,
    QuantType qtype,
    std::vector<uint8_t>& dst_qs,
    std::vector<__half>&  dst_scales) {
    const size_t nb = static_cast<size_t>(rows) * (cols / QK_BLK);
    dst_scales.resize(nb);
    dst_qs.resize(quant_qs_bytes(qtype, nb));

    for (size_t b = 0; b < nb; ++b) {
        const float* w = src.data() + b * QK_BLK;
        float amax = 0.0f;
        for (int i = 0; i < QK_BLK; ++i) amax = std::fmax(amax, std::fabs(w[i]));

        if (qtype == QuantType::Q4_0) {
            float d  = amax / 7.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst_scales[b] = __float2half(d);
            uint8_t* q = dst_qs.data() + b * 16;
            for (int j = 0; j < 16; ++j) {
                int q0 = static_cast<int>(std::lrintf(w[j] * id));
                int q1 = static_cast<int>(std::lrintf(w[j + 16] * id));
                q0 = (q0 < -8) ? -8 : (q0 > 7 ? 7 : q0);
                q1 = (q1 < -8) ? -8 : (q1 > 7 ? 7 : q1);
                q[j] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
            }
        } else {
            float d  = amax / 127.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            dst_scales[b] = __float2half(d);
            int8_t* q = reinterpret_cast<int8_t*>(dst_qs.data() + b * 32);
            for (int i = 0; i < QK_BLK; ++i) {
                int qi = static_cast<int>(std::lrintf(w[i] * id));
                qi = (qi < -127) ? -127 : (qi > 127 ? 127 : qi);
                q[i] = static_cast<int8_t>(qi);
            }
        }
    }
}

inline std::vector<float> dequantize_matrix_host(
    const std::vector<uint8_t>& qs,
    const std::vector<__half>&  scales,
    int rows,
    int cols,
    QuantType qtype) {
    const size_t nb = static_cast<size_t>(rows) * (cols / QK_BLK);
    std::vector<float> out(nb * QK_BLK);
    for (size_t b = 0; b < nb; ++b) {
        float s = __half2float(scales[b]);
        float* dst = out.data() + b * QK_BLK;
        if (qtype == QuantType::Q4_0) {
            const uint8_t* q = qs.data() + b * 16;
            for (int j = 0; j < 16; ++j) {
                dst[j]      = static_cast<float>(static_cast<int>(q[j] & 0xFu) - 8) * s;
                dst[j + 16] = static_cast<float>(static_cast<int>(q[j] >> 4) - 8) * s;
            }
        } else {
            const int8_t* q = reinterpret_cast<const int8_t*>(qs.data() + b * 32);
            for (int i = 0; i < QK_BLK; ++i) {
                dst[i] = static_cast<float>(q[i]) * s;
            }
        }
    }
    return out;
}

inline void cpu_rmsnorm(
    const float* x, const float* gamma, float* out, int M, int d_model, float eps) {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + (size_t)m * d_model;
        float* om = out + (size_t)m * d_model;
        double sq = 0.0;
        for (int i = 0; i < d_model; ++i) sq += (double)xm[i] * xm[i];
        float inv = 1.0f / std::sqrt(static_cast<float>(sq / d_model) + eps);
        for (int i = 0; i < d_model; ++i) om[i] = xm[i] * inv * gamma[i];
    }
}

inline void cpu_matmul(
    const float* x, const float* w, const float* res, float* y, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + (size_t)m * K;
        float* ym = y + (size_t)m * N;
        const float* rm = res ? (res + (size_t)m * N) : nullptr;
        for (int n = 0; n < N; ++n) {
            const float* wn = w + (size_t)n * K;
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += xm[k] * wn[k];
            ym[n] = rm ? (acc + rm[n]) : acc;
        }
    }
}

inline void cpu_rope_vec(float* v, int head_dim, int pos, float rope_theta) {
    int half_d = head_dim / 2;
    for (int i = 0; i < half_d; ++i) {
        float freq = std::pow(rope_theta, -2.0f * i / static_cast<float>(head_dim));
        float ang  = static_cast<float>(pos) * freq;
        float c = std::cos(ang), s = std::sin(ang);
        float x0 = v[i], x1 = v[i + half_d];
        v[i]          = x0 * c - x1 * s;
        v[i + half_d] = x0 * s + x1 * c;
    }
}

// Reference FP32 single Transformer layer (supports decode with pre-filled KV or causal prefill)
inline std::vector<float> cpu_reference_layer(
    const ModelConfig& cfg,
    int batch,
    int T_step,
    int base_pos,
    int max_seq,
    const std::vector<float>& x_in,
    const std::vector<float>& gamma1,
    const std::vector<float>& gamma2,
    const std::vector<float>& w_qkv,
    const std::vector<float>& w_o,
    const std::vector<float>& w_gate_up,
    const std::vector<float>& w_down,
    std::vector<float> k_cache,
    std::vector<float> v_cache) {
    const int M = batch * T_step;
    const int d = cfg.d_model;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();
    const int qkv_dim = cfg.qkv_dim();
    const int hd = cfg.head_dim;
    const int gqa = cfg.n_heads / cfg.n_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::vector<float> h(M * d), qkv(M * qkv_dim), attn_out(M * q_dim, 0.0f);
    cpu_rmsnorm(x_in.data(), gamma1.data(), h.data(), M, d, cfg.rms_eps);
    cpu_matmul(h.data(), w_qkv.data(), nullptr, qkv.data(), M, qkv_dim, d);

    // RoPE + KV cache update
    std::vector<float> q_buf(M * q_dim);
    for (int b = 0; b < batch; ++b) {
        for (int t = 0; t < T_step; ++t) {
            int tok = b * T_step + t;
            int pos = base_pos + t;
            const float* src = qkv.data() + (size_t)tok * qkv_dim;
            for (int qh = 0; qh < cfg.n_heads; ++qh) {
                float* qd = q_buf.data() + (size_t)tok * q_dim + qh * hd;
                std::memcpy(qd, src + qh * hd, hd * sizeof(float));
                cpu_rope_vec(qd, hd, pos, cfg.rope_theta);
            }
            for (int kvh = 0; kvh < cfg.n_kv_heads; ++kvh) {
                size_t off = (((size_t)b * cfg.n_kv_heads + kvh) * max_seq + pos) * hd;
                std::memcpy(k_cache.data() + off, src + q_dim + kvh * hd, hd * sizeof(float));
                cpu_rope_vec(k_cache.data() + off, hd, pos, cfg.rope_theta);
                std::memcpy(v_cache.data() + off, src + q_dim + kv_dim + kvh * hd, hd * sizeof(float));
            }
        }
    }

    // GQA Attention (causal for prefill, full 0..base_pos for decode)
    for (int b = 0; b < batch; ++b) {
        for (int t = 0; t < T_step; ++t) {
            int tok = b * T_step + t;
            int kv_len = base_pos + t + 1;
            for (int qh = 0; qh < cfg.n_heads; ++qh) {
                int kvh = qh / gqa;
                const float* qv = q_buf.data() + (size_t)tok * q_dim + qh * hd;
                const float* kb = k_cache.data() + ((size_t)b * cfg.n_kv_heads + kvh) * max_seq * hd;
                const float* vb = v_cache.data() + ((size_t)b * cfg.n_kv_heads + kvh) * max_seq * hd;

                std::vector<float> scores(kv_len);
                float mmax = -1e30f;
                for (int s = 0; s < kv_len; ++s) {
                    float dot = 0.0f;
                    for (int i = 0; i < hd; ++i) dot += qv[i] * kb[(size_t)s * hd + i];
                    scores[s] = dot * scale;
                    if (scores[s] > mmax) mmax = scores[s];
                }
                double lsum = 0.0;
                for (int s = 0; s < kv_len; ++s) {
                    scores[s] = std::exp(scores[s] - mmax);
                    lsum += scores[s];
                }
                float* od = attn_out.data() + (size_t)tok * q_dim + qh * hd;
                for (int s = 0; s < kv_len; ++s) {
                    float p = static_cast<float>(scores[s] / lsum);
                    for (int i = 0; i < hd; ++i) od[i] += p * vb[(size_t)s * hd + i];
                }
            }
        }
    }

    // O projection + residual
    std::vector<float> x1(M * d);
    cpu_matmul(attn_out.data(), w_o.data(), x_in.data(), x1.data(), M, d, q_dim);

    // RMSNorm + SwiGLU + Down + residual
    std::vector<float> h2(M * d), gu(M * 2 * cfg.d_ff), act(M * cfg.d_ff), out(M * d);
    cpu_rmsnorm(x1.data(), gamma2.data(), h2.data(), M, d, cfg.rms_eps);
    cpu_matmul(h2.data(), w_gate_up.data(), nullptr, gu.data(), M, 2 * cfg.d_ff, d);
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < cfg.d_ff; ++i) {
            float g = gu[(size_t)m * 2 * cfg.d_ff + i];
            float u = gu[(size_t)m * 2 * cfg.d_ff + cfg.d_ff + i];
            act[(size_t)m * cfg.d_ff + i] = (g / (1.0f + std::exp(-g))) * u;
        }
    }
    cpu_matmul(act.data(), w_down.data(), x1.data(), out.data(), M, d, cfg.d_ff);
    return out;
}

inline ParityResult compare_parity(
    const std::vector<float>& ref, const std::vector<__half>& gpu_out, QuantType qtype) {
    ParityResult r{};
    double dot = 0.0, n_ref = 0.0, n_gpu = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float a = ref[i];
        float b = __half2float(gpu_out[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            r.has_nonfinite = true;
            r.pass = false;
            return r;
        }
        double diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        if (diff > r.max_abs_diff) r.max_abs_diff = diff;
        dot   += (double)a * b;
        n_ref += (double)a * a;
        n_gpu += (double)b * b;
    }
    r.cosine = (n_ref > 0.0 && n_gpu > 0.0) ? (dot / (std::sqrt(n_ref) * std::sqrt(n_gpu))) : 0.0;
    double thresh = (qtype == QuantType::Q8_0) ? 0.9995 : 0.995;
    r.pass = (!r.has_nonfinite) && (r.cosine >= thresh);
    return r;
}
