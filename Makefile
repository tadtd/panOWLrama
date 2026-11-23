CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic -Iinclude -isystem third_party
COMMON_SRCS := $(wildcard src/common/*.cpp)
V0_SRCS := $(wildcard src/v0_sequential/*.cpp)
APP_SRCS := src/main.cpp $(COMMON_SRCS) $(V0_SRCS)
TEST_SRCS := tests/test_common.cpp $(COMMON_SRCS) $(V0_SRCS)
SYNTH_SRCS := src/tools/synth_check.cpp $(COMMON_SRCS) $(V0_SRCS)

# `make cuda` builds ./stitch and ./synth_check with every version. Plain `make` builds the same
# two programs with g++ and V0 only, so run `make clean` first when switching back from cuda.
NVCC ?= nvcc
CUDA_ARCH ?= sm_75
CUDAFLAGS ?= -O3 -std=c++17 -arch=$(CUDA_ARCH) -fmad=false -lineinfo -DPAN_WITH_CUDA -Iinclude -isystem third_party
BUILD := build/cuda
CUDA_SRCS := $(wildcard src/common/*.cu src/v1_cuda/*.cu src/v2_cuda/*.cu src/v3_cuda/*.cu)
CUDA_LIB_OBJS := $(patsubst %,$(BUILD)/%.o,$(COMMON_SRCS) $(V0_SRCS) $(CUDA_SRCS))

.PHONY: all clean test cuda

all: stitch synth_check

stitch: $(APP_SRCS) include/*.h
	$(CXX) $(CXXFLAGS) -o $@ $(APP_SRCS)

synth_check: $(SYNTH_SRCS) include/*.h
	$(CXX) $(CXXFLAGS) -o $@ $(SYNTH_SRCS)

tests/test_common: $(TEST_SRCS) include/*.h
	$(CXX) $(CXXFLAGS) -o $@ $(TEST_SRCS)

test: tests/test_common
	./tests/test_common

$(BUILD)/%.o: % include/*.h
	@mkdir -p $(dir $@)
	$(NVCC) $(CUDAFLAGS) -c $< -o $@

cuda: $(CUDA_LIB_OBJS) $(BUILD)/src/main.cpp.o $(BUILD)/src/tools/synth_check.cpp.o $(BUILD)/tests/test_cuda.cu.o
	$(NVCC) $(CUDAFLAGS) -o stitch $(BUILD)/src/main.cpp.o $(CUDA_LIB_OBJS)
	$(NVCC) $(CUDAFLAGS) -o synth_check $(BUILD)/src/tools/synth_check.cpp.o $(CUDA_LIB_OBJS)
	$(NVCC) $(CUDAFLAGS) -o tests/test_cuda $(BUILD)/tests/test_cuda.cu.o $(CUDA_LIB_OBJS)

clean:
	rm -rf build
	rm -f stitch stitch.exe synth_check synth_check.exe tests/test_common tests/test_common.exe tests/test_cuda tests/test_cuda.exe
