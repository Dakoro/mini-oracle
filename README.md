# mini-oracle

Étalon matériel autonome (*Speed-of-Light target*) C++/CUDA pour décodeurs Transformer quantifiés (`Q4_0`, `Q8_0`), sans dépendance externe hors CUDA Toolkit. Conçu pour calibrer des boucles `autoresearch` et s'intégrer nativement à `infer-gpu`.

## Structure

- `src/kernels.cuh` — **seul fichier mutable** (noyaux `oracle_gemv_q4/q8`, `oracle_gemm_q4/q8`, `oracle_attn_decode/prefill`, `oracle_rope_kv_cache`, `oracle_rmsnorm`, `oracle_swiglu`).
- `src/parity.cuh` — référence CPU FP32 sur 1 couche complète (gate anti-reward-hacking).
- `src/gguf_header.hpp` — profils intégrés (`qwen3-4b`, `qwen3-8b`, `qwen3-32b`) + lecture directe d'en-tête `.gguf`.
- `src/main.cu` — arène statique alignée 128 B, micro-benchmark `--sol-memcpy`, capture CUDA Graph, sortie `METRIC_*` + JSON.

## Build par plateforme

```bash
# RTX 4070 Laptop (Ada AD104, x86-64, 8 Go GDDR6, 256 Go/s)
make ARCH=sm_89

# DGX Spark (Blackwell GB10, ARM64, 128 Go LPDDR5X unifiée, 273 Go/s, CUDA 13.0)
make ARCH=sm_121

# RTX PRO 6000 (Blackwell GB202, x86-64, 96 Go GDDR7 ECC, ~1792 Go/s)
make ARCH=sm_120

# Sans cuBLASLt (fallback 100% noyaux CUDA dp4a pour pp2048)
make ARCH=sm_89 USE_CUBLASLT=0
