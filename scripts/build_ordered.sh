#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
nvcc -O3 -arch="${CERA_CUDA_ARCH:-native}" -Xcompiler=-fPIC --shared \
    geotransformer/extensions/ordered_members.cu -o geotransformer/ordered_members.so
