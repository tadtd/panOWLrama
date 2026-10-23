CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic -Iinclude -isystem third_party
COMMON_SRCS := $(wildcard src/common/*.cpp)
V0_SRCS := $(wildcard src/v0_sequential/*.cpp)
APP_SRCS := src/main.cpp $(COMMON_SRCS) $(V0_SRCS)
TEST_SRCS := tests/test_common.cpp $(COMMON_SRCS) $(V0_SRCS)
SYNTH_SRCS := src/tools/synth_check.cpp $(COMMON_SRCS) $(V0_SRCS)

.PHONY: all clean test

all: stitch synth_check

stitch: $(APP_SRCS) include/*.h
	$(CXX) $(CXXFLAGS) -o $@ $(APP_SRCS)

synth_check: $(SYNTH_SRCS) include/*.h
	$(CXX) $(CXXFLAGS) -o $@ $(SYNTH_SRCS)

tests/test_common: $(TEST_SRCS) include/*.h
	$(CXX) $(CXXFLAGS) -o $@ $(TEST_SRCS)

test: tests/test_common
	./tests/test_common

clean:
	rm -f stitch stitch.exe synth_check synth_check.exe tests/test_common tests/test_common.exe


