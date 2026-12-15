#!/usr/bin/env bash
# Optional exact 2 m radius lookup for the outdoor profile.
set -euo pipefail
cd "$(dirname "$0")/.."
nvcc -O3 --fmad=false -arch="${CERA_CUDA_ARCH:-native}" -Xcompiler=-fPIC --shared \
    geotransformer/extensions/outdoor.cu -o geotransformer/outdoor_cuda.so
"${CXX:-c++}" -O3 -ffp-contract=off -std=c++17 -shared -fopenmp -fPIC \
    geotransformer/extensions/outdoor.cpp -o geotransformer/outdoor_cpu.so
