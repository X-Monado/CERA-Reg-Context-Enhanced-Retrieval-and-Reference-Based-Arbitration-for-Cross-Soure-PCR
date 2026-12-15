#!/usr/bin/env bash
# Optional FP64 search and descriptor lookup for indoor inference.
set -euo pipefail
cd "$(dirname "$0")/.."
nvcc -O3 --fmad=false -arch="${CERA_CUDA_ARCH:-native}" -Xcompiler=-fPIC --shared \
    geotransformer/extensions/indoor.cu -o geotransformer/indoor_cuda.so
"${CXX:-c++}" -O3 -ffp-contract=off -std=c++17 -shared -fPIC geotransformer/extensions/indoor.cpp -o geotransformer/indoor_cpu.so
"${CXX:-c++}" -O3 -std=c++17 -fopenmp -shared -fPIC -I. geotransformer/extensions/bounded_radius.cpp -o geotransformer/bounded_radius.so
