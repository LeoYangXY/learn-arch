NVCC ?= /usr/local/cuda-12.4/bin/nvcc
FLAGS ?= -O3 -std=c++17 -arch=sm_90 -lineinfo
OUT ?= build
DRIVER_STUBS ?= $(dir $(NVCC))../lib64/stubs

.PHONY: all
all: $(OUT)/transport.so $(OUT)/latency $(OUT)/multicast $(OUT)/stripe.so \
     $(OUT)/async_copy $(OUT)/hotspot

$(OUT):
	mkdir -p $@

$(OUT)/transport.so: transport.cu | $(OUT)
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC $< -o $@

$(OUT)/stripe.so: stripe.cu | $(OUT)
	$(NVCC) $(FLAGS) --shared -Xcompiler=-fPIC $< -L$(DRIVER_STUBS) -lcuda -o $@

$(OUT)/%: %.cu | $(OUT)
	$(NVCC) $(FLAGS) $< -o $@
