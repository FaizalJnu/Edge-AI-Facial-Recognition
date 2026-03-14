CUDA_VER=12.6
ifeq ($(CUDA_VER),)
    $(error "CUDA_VER is not set")
endif

CXX:= g++
TARGET:= register_face

# 1. Include Paths
CFLAGS:= -Wall -std=c++17 \
         -I/opt/nvidia/deepstream/deepstream/sources/includes \
         -I/usr/local/cuda-$(CUDA_VER)/include \
         `pkg-config --cflags gstreamer-1.0`

# 2. Library Paths (CRITICAL FIX: Added DeepStream lib path)
LIB_PATHS:= -L/usr/local/cuda-$(CUDA_VER)/lib64 \
            -L/opt/nvidia/deepstream/deepstream/lib

# 3. Libraries (CRITICAL FIX: Added nvdsgst_meta and nvds_meta)
LIBS:= `pkg-config --libs gstreamer-1.0` \
       -lcudart \
       -lnvinfer \
       -lnvdsgst_meta \
       -lnvds_meta \
       -ldl -lpthread

SRCS:= register_face.cpp

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) -o $@ $(SRCS) $(CFLAGS) $(LIB_PATHS) $(LIBS)

clean:
	rm -rf $(TARGET)