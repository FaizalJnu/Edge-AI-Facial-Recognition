CUDA_VER=12.6


CXX:= g++

TARGET_LIB:= libnvdsinfer_custom_impl_Yolo_face.so
CFLAGS:= -Wall -std=c++17 -shared -fPIC -Wno-error=deprecated-declarations


CFLAGS+= -I/opt/nvidia/deepstream/deepstream/sources/includes \
         -I/usr/local/cuda-$(CUDA_VER)/include


LIBS+= -lnvinfer -L/usr/local/cuda-$(CUDA_VER)/lib64 -lcudart

# Linker flags
LFLAGS:= -shared -Wl,--start-group $(LIBS) -Wl,--end-group

# Source files
SRCS:= $(wildcard *.cpp)
OBJS:= $(addsuffix .o, $(basename $(SRCS)))

all: $(TARGET_LIB)

%.o: %.cpp Makefile
	$(CXX) -c -o $@ $(CFLAGS) $<

$(TARGET_LIB) : $(OBJS)
	$(CXX) -o $@ $(OBJS) $(LFLAGS)

clean:
	rm -rf $(OBJS) $(TARGET_LIB)