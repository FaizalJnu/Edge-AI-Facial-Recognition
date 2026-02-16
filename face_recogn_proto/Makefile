# Application name
APP := face-detection-app

# Directories
SRC_DIR := src
INC_DIR := include
OBJ_DIR := obj
BIN_DIR := bin

# DeepStream SDK paths
DEEPSTREAM_DIR := /opt/nvidia/deepstream/deepstream-7.1
CUDA_DIR := /usr/local/cuda

# Compiler and flags
CXX := g++
NVCC := nvcc

# Include paths
INCLUDES := -I$(INC_DIR) \
            -I$(DEEPSTREAM_DIR)/sources/includes \
            -I$(CUDA_DIR)/include \
            -I/usr/include/gstreamer-1.0 \
            -I/usr/include/glib-2.0 \
            -I/usr/lib/aarch64-linux-gnu/glib-2.0/include

# Library paths
LIB_PATHS := -L$(CUDA_DIR)/lib64 \
             -L$(DEEPSTREAM_DIR)/lib

# Libraries
LIBS := -lgstreamer-1.0 \
        -lgstbase-1.0 \
        -lglib-2.0 \
        -lgobject-2.0 \
        -lnvdsgst_meta \
        -lnvds_meta \
        -lnvdsgst_helper \
        -lnvbufsurface \
        -lcudart \
        -lpthread

# Compiler flags
CXXFLAGS := -std=c++14 -Wall -Wextra -O2 $(INCLUDES)

# Source files
SOURCES := $(SRC_DIR)/main.cpp \
           $(SRC_DIR)/pipeline_builder.cpp \
           $(SRC_DIR)/face_recognizer.cpp \
           $(SRC_DIR)/probe_handler.cpp
OBJECTS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(SOURCES))

# Default target
all: directories $(BIN_DIR)/$(APP)

# Create necessary directories
directories:
	@mkdir -p $(OBJ_DIR) $(BIN_DIR) configs

# Link the application
$(BIN_DIR)/$(APP): $(OBJECTS)
	@echo "Linking $@..."
	$(CXX) $(OBJECTS) -o $@ $(LIB_PATHS) $(LIBS)
	@echo "Build complete: $@"

# Compile source files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	@echo "Compiling $<..."
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Clean build artifacts
clean:
	@echo "Cleaning build artifacts..."
	rm -rf $(OBJ_DIR) $(BIN_DIR)

# Run the application
run: all
	@echo "Running $(APP)..."
	cd $(BIN_DIR) && ./$(APP)

# Install (copy to system path)
install: all
	@echo "Installing $(APP) to /usr/local/bin..."
	sudo cp $(BIN_DIR)/$(APP) /usr/local/bin/

# Print build configuration
info:
	@echo "=== Build Configuration ==="
	@echo "Application: $(APP)"
	@echo "DeepStream:  $(DEEPSTREAM_DIR)"
	@echo "CUDA:        $(CUDA_DIR)"
	@echo "Sources:     $(SOURCES)"
	@echo "Objects:     $(OBJECTS)"
	@echo "=========================="

.PHONY: all directories clean run install info