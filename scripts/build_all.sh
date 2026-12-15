#!/usr/bin/env bash
# Full build for a machine with a matching CUDA toolkit and OpenMP.
set -euo pipefail
cd "$(dirname "$0")/.."
for target in build build_indoor build_outdoor_cuda build_radius_topk build_ordered; do
    bash "scripts/$target.sh"
done
