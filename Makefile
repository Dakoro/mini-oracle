NVCC         ?= nvcc
USE_CUBLASLT ?= 1

# Auto-detect SM arch via nvidia-smi if ARCH is not explicitly passed
ifndef ARCH
  DETECTED_CAP := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')
  ifneq ($(DETECTED_CAP),)
    ARCH := sm_$(DETECTED_CAP)
  else
    ARCH := sm_89
  endif
endif

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/mini-oracle

NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo --use_fast_math \
             -Xcompiler "-Wall -Wextra -Wno-unused-function" \
             -DUSE_CUBLASLT=$(USE_CUBLASLT)

LDFLAGS :=
ifeq ($(USE_CUBLASLT),1)
  LDFLAGS += -lcublasLt
endif

SRCS := src/main.cu
HDRS := src/gguf_header.hpp src/phase_trace.cuh src/kernels.cuh src/layer_graph.cuh src/parity.cuh

.PHONY: all clean test-parity

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

test-parity: $(TARGET)
	./$(TARGET) --profile qwen3-4b --quant q4_0 --regime n1 --steps 4 --skip-sol
	./$(TARGET) --profile qwen3-4b --quant q4_0 --regime n1 --steps 4 --skip-sol --graph-mode explicit --pdl 1 --multistream 1
	@if ./$(TARGET) --profile qwen3-4b --quant q4_0 --regime n1 --steps 4 --skip-sol --inject-bug; then \
		echo "ERROR: --inject-bug unexpectedly passed parity (capture)!"; exit 1; \
	else \
		echo "OK: parity gate rejected injected dequantization bug (capture)."; \
	fi
	@if ./$(TARGET) --profile qwen3-4b --quant q4_0 --regime n1 --steps 4 --skip-sol --graph-mode explicit --inject-bug; then \
		echo "ERROR: --inject-bug unexpectedly passed parity (explicit)!"; exit 1; \
	else \
		echo "OK: parity gate rejected injected dequantization bug (explicit)."; \
	fi

clean:
	rm -rf $(BUILD_DIR)
