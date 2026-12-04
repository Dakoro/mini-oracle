#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

struct ModelConfig {
    std::string name;
    int n_layers   = 36;
    int d_model    = 2560;
    int n_heads    = 32;
    int n_kv_heads = 8;
    int head_dim   = 128;
    int d_ff       = 9728;
    int vocab_size = 151936;
    float rope_theta = 1000000.0f;
    float rms_eps    = 1e-6f;

    int q_dim() const { return n_heads * head_dim; }
    int kv_dim() const { return n_kv_heads * head_dim; }
    int qkv_dim() const { return q_dim() + 2 * kv_dim(); }
};

inline bool load_builtin_profile(const std::string& profile, ModelConfig& cfg) {
    if (profile == "qwen3-4b") {
        cfg = {"qwen3-4b", 36, 2560, 32, 8, 128, 9728, 151936, 1000000.0f, 1e-6f};
        return true;
    }
    if (profile == "qwen3-8b") {
        cfg = {"qwen3-8b", 36, 4096, 32, 8, 128, 12288, 151936, 1000000.0f, 1e-6f};
        return true;
    }
    if (profile == "qwen3-32b") {
        cfg = {"qwen3-32b", 64, 5120, 64, 8, 128, 25600, 151936, 1000000.0f, 1e-6f};
        return true;
    }
    return false;
}

namespace gguf_detail {

enum GgufType : uint32_t {
    GGUF_UINT8   = 0, GGUF_INT8    = 1,
    GGUF_UINT16  = 2, GGUF_INT16   = 3,
    GGUF_UINT32  = 4, GGUF_INT32   = 5,
    GGUF_FLOAT32 = 6, GGUF_BOOL    = 7,
    GGUF_STRING  = 8, GGUF_ARRAY   = 9,
    GGUF_UINT64  = 10, GGUF_INT64  = 11,
    GGUF_FLOAT64 = 12
};

template <typename T>
inline T read_pod(std::ifstream& f) {
    T val{};
    if (!f.read(reinterpret_cast<char*>(&val), sizeof(T))) {
        throw std::runtime_error("GGUF: unexpected EOF");
    }
    return val;
}

inline std::string read_str(std::ifstream& f) {
    uint64_t len = read_pod<uint64_t>(f);
    if (len > (1ULL << 26)) throw std::runtime_error("GGUF: implausible string length");
    std::string s(static_cast<size_t>(len), '\0');
    if (len > 0 && !f.read(&s[0], static_cast<std::streamsize>(len))) {
        throw std::runtime_error("GGUF: unexpected EOF reading string");
    }
    return s;
}

inline size_t scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: return 1;
        case GGUF_UINT16: case GGUF_INT16:               return 2;
        case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: return 4;
        case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: return 8;
        default: return 0;
    }
}

inline void skip_value(std::ifstream& f, uint32_t type) {
    if (type == GGUF_STRING) {
        uint64_t len = read_pod<uint64_t>(f);
        f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
        return;
    }
    if (type == GGUF_ARRAY) {
        uint32_t elem_type = read_pod<uint32_t>(f);
        uint64_t count = read_pod<uint64_t>(f);
        size_t sz = scalar_size(elem_type);
        if (sz > 0) {
            f.seekg(static_cast<std::streamoff>(sz * count), std::ios::cur);
        } else {
            for (uint64_t i = 0; i < count; ++i) skip_value(f, elem_type);
        }
        return;
    }
    size_t sz = scalar_size(type);
    if (sz == 0) throw std::runtime_error("GGUF: unsupported value type");
    f.seekg(static_cast<std::streamoff>(sz), std::ios::cur);
}

inline int64_t read_int_any(std::ifstream& f, uint32_t type) {
    switch (type) {
        case GGUF_UINT8:  return read_pod<uint8_t>(f);
        case GGUF_INT8:   return read_pod<int8_t>(f);
        case GGUF_UINT16: return read_pod<uint16_t>(f);
        case GGUF_INT16:  return read_pod<int16_t>(f);
        case GGUF_UINT32: return read_pod<uint32_t>(f);
        case GGUF_INT32:  return read_pod<int32_t>(f);
        case GGUF_UINT64: return static_cast<int64_t>(read_pod<uint64_t>(f));
        case GGUF_INT64:  return read_pod<int64_t>(f);
        default: skip_value(f, type); return -1;
    }
}

inline double read_float_any(std::ifstream& f, uint32_t type) {
    if (type == GGUF_FLOAT32) return static_cast<double>(read_pod<float>(f));
    if (type == GGUF_FLOAT64) return read_pod<double>(f);
    skip_value(f, type);
    return -1.0;
}

inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace gguf_detail

inline ModelConfig load_gguf_header(const std::string& path) {
    using namespace gguf_detail;
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open GGUF file: " + path);

    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Invalid GGUF magic in: " + path);
    }
    uint32_t version = read_pod<uint32_t>(f);
    if (version < 2 || version > 3) {
        throw std::runtime_error("Unsupported GGUF version (expected 2 or 3)");
    }
    (void)read_pod<uint64_t>(f);  // tensor_count
    uint64_t kv_count = read_pod<uint64_t>(f);

    ModelConfig cfg{};
    cfg.name = path;
    cfg.n_layers = cfg.d_model = cfg.n_heads = cfg.n_kv_heads = cfg.head_dim = cfg.d_ff = 0;
    cfg.vocab_size = 0;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5f;

    std::string arch;
    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key = read_str(f);
        uint32_t type = read_pod<uint32_t>(f);

        if (key == "general.architecture" && type == GGUF_STRING) {
            arch = read_str(f);
        } else if (key == "general.name" && type == GGUF_STRING) {
            cfg.name = read_str(f);
        } else if (ends_with(key, ".block_count")) {
            cfg.n_layers = static_cast<int>(read_int_any(f, type));
        } else if (ends_with(key, ".embedding_length")) {
            cfg.d_model = static_cast<int>(read_int_any(f, type));
        } else if (ends_with(key, ".attention.head_count")) {
            cfg.n_heads = static_cast<int>(read_int_any(f, type));
        } else if (ends_with(key, ".attention.head_count_kv")) {
            cfg.n_kv_heads = static_cast<int>(read_int_any(f, type));
        } else if (ends_with(key, ".attention.key_length")) {
            cfg.head_dim = static_cast<int>(read_int_any(f, type));
        } else if (ends_with(key, ".feed_forward_length")) {
            cfg.d_ff = static_cast<int>(read_int_any(f, type));
        } else if (ends_with(key, ".vocab_size")) {
            cfg.vocab_size = static_cast<int>(read_int_any(f, type));
        } else if (key == "tokenizer.ggml.tokens" && type == GGUF_ARRAY) {
            uint32_t elem_type = read_pod<uint32_t>(f);
            uint64_t count = read_pod<uint64_t>(f);
            if (cfg.vocab_size == 0) cfg.vocab_size = static_cast<int>(count);
            size_t sz = scalar_size(elem_type);
            if (sz > 0) {
                f.seekg(static_cast<std::streamoff>(sz * count), std::ios::cur);
            } else {
                for (uint64_t j = 0; j < count; ++j) skip_value(f, elem_type);
            }
        } else if (ends_with(key, ".rope.freq_base")) {
            double v = read_float_any(f, type);
            if (v > 0.0) cfg.rope_theta = static_cast<float>(v);
        } else if (ends_with(key, ".attention.layer_norm_rms_epsilon")) {
            double v = read_float_any(f, type);
            if (v > 0.0) cfg.rms_eps = static_cast<float>(v);
        } else {
            skip_value(f, type);
        }
    }

    if (cfg.n_kv_heads == 0) cfg.n_kv_heads = cfg.n_heads;
    if (cfg.head_dim == 0 && cfg.n_heads > 0) cfg.head_dim = cfg.d_model / cfg.n_heads;
    if (cfg.vocab_size == 0) cfg.vocab_size = 32000;
    if (cfg.n_layers <= 0 || cfg.d_model <= 0 || cfg.n_heads <= 0 || cfg.d_ff <= 0) {
        throw std::runtime_error("GGUF header missing required Transformer dimensions");
    }
    if ((cfg.d_model % 32) != 0 || (cfg.d_ff % 32) != 0 || (cfg.head_dim % 32) != 0) {
        throw std::runtime_error("Model dimensions must be multiples of 32 for Q4_0/Q8_0 blocks");
    }
    return cfg;
}
