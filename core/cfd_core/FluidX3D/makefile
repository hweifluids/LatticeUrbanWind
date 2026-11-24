MAKEFLAGS = -j$(nproc)
CXX ?= g++
CXXFLAGS = -std=c++17 -pthread -O2 -Wno-comment

CORE_SRCS := $(wildcard src/*.cpp)
LUW_SRCS := $(wildcard src/luw/*.cpp)
CORE_OBJS := $(patsubst src/%.cpp,temp/%.o,$(CORE_SRCS))
LUW_OBJS := $(patsubst src/luw/%.cpp,temp/luw_%.o,$(LUW_SRCS))
ALL_OBJS := $(CORE_OBJS) $(LUW_OBJS)
HEADERS := $(wildcard src/*.hpp) $(wildcard src/luw/*.hpp)

.PHONY: no-target clean
no-target:
	@echo "\033[91mError\033[0m: Please select one of these targets: make Linux, make macOS, make Android"

Linux macOS Android: LDFLAGS_OPENCL = -I./src/OpenCL/include

Linux: LDLIBS_OPENCL = -L./src/OpenCL/lib -lOpenCL
macOS: LDLIBS_OPENCL = -framework OpenCL
Android: LDLIBS_OPENCL = -L/system/vendor/lib64 -lOpenCL

Linux macOS Android: bin/FluidX3D

bin/FluidX3D: $(ALL_OBJS) make.sh
	@mkdir -p bin
	$(CXX) $(ALL_OBJS) -o bin/FluidX3D $(CXXFLAGS) $(LDFLAGS_OPENCL) $(LDLIBS_OPENCL)

temp/%.o: src/%.cpp $(HEADERS) make.sh
	@mkdir -p temp
	$(CXX) -c $< -o $@ $(CXXFLAGS) $(LDFLAGS_OPENCL)

temp/luw_%.o: src/luw/%.cpp $(HEADERS) make.sh
	@mkdir -p temp
	$(CXX) -c $< -o $@ $(CXXFLAGS) $(LDFLAGS_OPENCL)

clean:
	@rm -rf temp bin/FluidX3D
