#!/usr/bin/env bash
# command line argument(s) for make.sh: optional FluidX3D arguments / deck path

case "$(uname -a)" in # automatically detect operating system
	 Darwin*) target=macOS   ;;
	*Android) target=Android ;;
	 Linux* ) target=Linux   ;;
	*       ) target=Linux   ;;
esac

#target=Linux   # manually set to compile on Linux
#target=macOS   # manually set to compile on macOS
#target=Android # manually set to compile on Android

echo -e "\033[92mInfo\033[0m: Detected Operating System: "${target}
echo_and_execute() { echo "$@"; "$@"; }
if command -v make &>/dev/null; then # if make is available, compile FluidX3D with multiple CPU cores
	CORES=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)
	echo -e "\033[92mInfo\033[0m: Compiling with "${CORES}" CPU cores."
	make ${target} -j${CORES} # compile FluidX3D with makefile
else # else (make is not installed), compile FluidX3D with a single CPU core
	echo -e "\033[92mInfo\033[0m: Compiling with 1 CPU core. For faster multi-core compiling, install make with \"sudo apt install make\"."
	mkdir -p bin # create directory for executable
	rm -rf temp bin/FluidX3D # prevent execution of old executable if compiling fails
	case "${target}" in
		Linux  ) echo_and_execute g++ src/*.cpp src/luw/*.cpp -o bin/FluidX3D -std=c++17 -pthread -O2 -Wno-comment -I./src/OpenCL/include -L./src/OpenCL/lib -lOpenCL ;;
		macOS  ) echo_and_execute g++ src/*.cpp src/luw/*.cpp -o bin/FluidX3D -std=c++17 -pthread -O2 -Wno-comment -I./src/OpenCL/include -framework OpenCL           ;;
		Android) echo_and_execute g++ src/*.cpp src/luw/*.cpp -o bin/FluidX3D -std=c++17 -pthread -O2 -Wno-comment -I./src/OpenCL/include -L/system/vendor/lib64 -lOpenCL ;;
	esac
fi

if [[ $? == 0 && $# -gt 0 ]]; then bin/FluidX3D "$@"; fi # run FluidX3D only if compilation succeeded and arguments were supplied
