#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
nvcc -O3 --fmad=false -arch="${CERA_CUDA_ARCH:-native}" -Xcompiler=-fPIC --shared \
    geotransformer/extensions/radius_topk.cu -o geotransformer/radius_topk.so
