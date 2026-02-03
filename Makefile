# Build GEMM playground using runtime kernel selection from src/main.cu (no KernelNum switches)
CONFIG ?= config.env
-include $(CONFIG)

NVCC    ?= /usr/local/cuda-12.8/bin/nvcc
ARCH    ?= -arch=sm_120
TARGET  ?= gemm
INCLUDE := -Iinclude

SRC := \
	$(wildcard src/*.cu) \
	$(wildcard src/kernels/*.cu)

# Matrix sizes (A: MM x MK, B: MK x MN, C: MM x MN)
MM    ?= 1024
MN    ?= 1024
MK    ?= 1024

# Thread/block tiling
BlockX ?= 32
BlockY ?= 32
BM     ?= 64
BK     ?= 8
BN     ?= 128
TM     ?= 8
TN     ?= 8
WM     ?= 8
WN     ?= 8
WMITER ?= 2

# Default kernel name passed to the executable
DEFAULT_KERNEL ?= gemm7

# Scalars
ALPHA ?= 0.4
BETA  ?= 0.6

DEBUG ?= 0

DEFS := \
	-DMM=$(MM) \
	-DMN=$(MN) \
	-DMK=$(MK) \
	-DBlockX=$(BlockX) \
	-DWM=$(WM) \
	-DWN=$(WN) \
	-DWMITER=$(WMITER) \
	-DBlockY=$(BlockY) \
	-DBM=$(BM) \
	-DBK=$(BK) \
	-DBN=$(BN) \
	-DTM=$(TM) \
	-DTN=$(TN) \
	-DDEFAULT_KERNEL=\"$(DEFAULT_KERNEL)\" \
	-DALPHA=$(ALPHA) \
	-DBETA=$(BETA) \
	-DDEBUG=$(DEBUG)

NVCCFLAGS := \
	$(ARCH) \
	$(INCLUDE) \
	$(DEFS) \
	-O3 \
# 	-lineinfo

LIBS := -lcublas

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCCFLAGS) -o $@ $^ $(LIBS)

clean:
	rm -f $(TARGET)

print:
	@echo "==== Build configuration ====\n" \
		"NVCC     = $(NVCC)\n" \
		"ARCH     = $(ARCH)\n" \
		"MM       = $(MM)\n" \
		"MN       = $(MN)\n" \
		"MK       = $(MK)\n" \
		"BlockX   = $(BlockX)\n" \
		"BlockY   = $(BlockY)\n" \
		"BM       = $(BM)\n" \
		"BK       = $(BK)\n" \
		"BN       = $(BN)\n" \
		"TM       = $(TM)\n" \
		"TN       = $(TN)\n" \
		"DEFAULT_KERNEL = $(DEFAULT_KERNEL)\n" \
		"ALPHA    = $(ALPHA)\n" \
		"BETA     = $(BETA)\n" \
		"DEBUG    = $(DEBUG)\n" \
		"TARGET   = $(TARGET)" \
		"\n============================="

.PHONY: all clean print
