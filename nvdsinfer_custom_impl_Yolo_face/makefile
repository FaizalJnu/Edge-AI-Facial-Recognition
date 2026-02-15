################################################################################
# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: MIT
################################################################################

CROSS_COMPILE ?= 0
CUDA_VER ?= 12.6
PLATFORM ?= $(shell uname -m)
DEEPSTREAM_SDK ?= /opt/nvidia/deepstream/deepstream-7.1

ifeq ($(CROSS_COMPILE), 1)
    CC := aarch64-linux-gnu-g++
    NVCC := /usr/local/cuda/bin/nvcc
    CUDA_PATH := /usr/local/cuda
    NVCC_ARCH := -gencode arch=compute_87,code=[sm_87,compute_87]
    TENSORRT_INC := $(TARGET_ROOTFS)/usr/include/aarch64-linux-gnu
    CUDA_TARGET_LIB := $(TARGET_ROOTFS)/usr/local/cuda/lib64
else
    CC := g++
    NVCC := /usr/local/cuda-$(CUDA_VER)/bin/nvcc
    CUDA_PATH := /usr/local/cuda-$(CUDA_VER)
    NVCC_ARCH :=
    CUDA_TARGET_LIB := $(CUDA_PATH)/lib64
endif

DS_INC := $(DEEPSTREAM_SDK)/sources/includes
CUDA_INC := $(CUDA_PATH)/include

# TensorRT headers - use already-set value for cross-compile, otherwise auto-detect
ifndef TENSORRT_INC
    TENSORRT_INC := $(patsubst %/,%,$(dir $(firstword $(wildcard \
        /usr/include/NvInfer.h \
        /usr/include/*-linux-gnu/NvInfer.h \
        /usr/src/tensorrt/include/NvInfer.h \
    ))))
endif

ifeq ($(strip $(TENSORRT_INC)),)
$(error TensorRT headers not found (NvInfer.h). Set TENSORRT_INC=/path/to/tensorrt/include)
endif

CFLAGS := -Wall -std=c++11 -shared -fPIC -Wno-error=deprecated-declarations
CFLAGS += -I$(DS_INC) -I$(CUDA_INC) -I$(TENSORRT_INC)

CUFLAGS := -std=c++14 $(NVCC_ARCH)
CUFLAGS += -I$(DS_INC) -I$(CUDA_INC) -I$(TENSORRT_INC)

ifeq ($(CROSS_COMPILE), 1)
    CUFLAGS += -ccbin $(CC)
endif

# When cross-compiling, we can't link against host libraries.
# The .so will resolve symbols at runtime on the Jetson.
ifeq ($(CROSS_COMPILE), 1)
    LIBS := -lstdc++fs
    LFLAGS := -shared -Wl,--no-undefined-version
else
    LIBS := -lnvinfer_plugin -lnvinfer -L$(CUDA_TARGET_LIB) -lcudart -lcublas -lstdc++fs
    LFLAGS := -shared -Wl,--start-group $(LIBS) -Wl,--end-group
endif

INCS := $(wildcard *.h)
SRCFILES := nvdsparseface_Yolo.cpp

TARGET_LIB := libnvdsinfer_custom_impl_Yolo_face.so
TARGET_OBJS := $(SRCFILES:.cpp=.o)

.PHONY: all clean info

all: info $(TARGET_LIB)

info:
	@echo "============================================"
	@echo "Building: $(TARGET_LIB)"
	@echo "Cross-compile: $(CROSS_COMPILE)"
	@echo "CUDA Version: $(CUDA_VER)"
	@echo "Platform: $(PLATFORM)"
	@echo "CC: $(CC)"
	@echo "NVCC: $(NVCC)"
	@echo "DeepStream: $(DS_INC)"
	@echo "TensorRT: $(TENSORRT_INC)"
	@echo "============================================"

%.o: %.cpp $(INCS) Makefile
	$(CC) -c -o $@ $(CFLAGS) $<

%.o: %.cu $(INCS) Makefile
	$(NVCC) -c -o $@ --compiler-options '-fPIC' $(CUFLAGS) $<

$(TARGET_LIB): $(TARGET_OBJS)
	$(CC) -o $@ $(TARGET_OBJS) $(LFLAGS)
	@echo "Built: $(TARGET_LIB)"
	@file $(TARGET_LIB)

clean:
	rm -rf $(TARGET_LIB) *.o