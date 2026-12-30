NVCC ?= /usr/local/cuda-12.4/bin/nvcc
FLAGS ?= -O3 -std=c++17 -arch=sm_90 -lineinfo
OUT ?= build
DRIVER_STUBS ?= $(dir $(NVCC))../lib64/stubs
CXX ?= c++
CYCLE_FLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic

.PHONY: all cycle
all: $(OUT)/transport.so $(OUT)/latency $(OUT)/multicast $(OUT)/stripe.so \
     $(OUT)/async_copy $(OUT)/hotspot $(OUT)/window.so cycle

# CPU only: no CUDA toolkit, driver, Python extension or external simulator.
cycle: $(OUT)/nvl-cycle

$(OUT)/nvl-cycle: cycle/engine.cpp cycle/network.hpp | $(OUT)
	$(CXX) $(CYCLE_FLAGS) $< -o $@

$(OUT):
	mkdir -p $@

$(OUT)/transport.so: transport.cu | $(OUT)
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC $< -o $@

$(OUT)/stripe.so $(OUT)/window.so: $(OUT)/%.so: %.cu | $(OUT)
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC $< -L$(DRIVER_STUBS) -lcuda -o $@

$(OUT)/%: %.cu | $(OUT)
	$(NVCC) $(FLAGS) $< -o $@
